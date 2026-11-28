//! Input: the `GameInput` API (`gameinput.dll`, ordinal 1 `GameInputCreate`).
//!
//! **The console's contract.** `GameInputCreate` hands out the
//! `IGameInput` object. Devices (pads, keyboards) produce *readings*:
//! reference-counted snapshots with a per-device sequence number and a
//! timestamp in microseconds. `GetCurrentReading(kind, device)` gives the
//! newest reading of a kind (of any device when none is named),
//! `GetNextReading` and `GetPreviousReading` walk readings in time order
//! from a reference reading, `GetTemporalReading` finds the reading at a
//! time. `RegisterDeviceCallback` reports devices connecting and
//! disconnecting, and with enumeration also the devices already present:
//! blocking enumeration (2) before it returns, asynchronous (1) later.
//! `UnregisterCallback(token, timeout)` waits up to `timeout` microseconds
//! for a callback that is running and fails if it is the caller's own.
//!
//! **What we do.** Four `XInput` slots are the console's pads; a fifth pad
//! is the keyboard as a pad ([`KEY_PAD`]), present while no real pad is;
//! the sixth device is the keyboard itself. The host is polled every
//! [`POLL_MS`] milliseconds on one thread of ours, which delivers device
//! callbacks; a new reading is made when a device's state changes, and
//! each device keeps its last [`HISTORY`] readings. A pad counts as
//! connected once it has reported input, so an idle receiver is not a pad.
//! The keyboard is read only while the process has the foreground window.
//! With `PVI_INPUT_SCRIPT` naming a file, pad 0 is a virtual pad that
//! presses what the file says, when it says ([`script`]).
//! Rumble reaches `XInput`'s two motors; trigger motors are dropped.
//!
//! **What is unknown.** The other callbacks (readings, system buttons,
//! keyboard layout) are accepted and never called; dispatchers and
//! aggregate devices fail with `E_NOTIMPL`; mice, touch, motion, arcade
//! sticks, flight sticks, wheels and UI navigation have no readings.

pub(crate) mod host;
pub(crate) mod objects;
pub mod script;

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use crate::com::{E_INVALIDARG, HRESULT, hresult};

pub use host::{HostInput, InputSource};
pub use objects::{DeviceInfo, KeyState, PadState};

/// Milliseconds between two polls of the host.
pub const POLL_MS: u64 = 8;
/// Readings kept per device.
pub const HISTORY: usize = 32;
/// The most keys one reading holds.
pub const MAX_KEYS: usize = 16;
/// The most callbacks registered at once.
pub const MAX_CALLBACKS: usize = 64;
/// `XInput` slots.
pub const PADS: usize = 4;
/// The keyboard as a pad.
pub const KEY_PAD: usize = 4;
/// The keyboard.
pub const KEYBOARD: usize = 5;
/// Every device.
pub const DEVICES: usize = 6;

/// `GameInputKindKeyboard`.
pub const KIND_KEYBOARD: u32 = 0x10;
/// `GameInputKindGamepad`.
pub const KIND_GAMEPAD: u32 = 0x4_0000;
/// Connected and input enabled.
pub const STATUS_CONNECTED: u32 = 0x3;
/// Enumeration delivered later, on the polling thread.
pub const ASYNC_ENUMERATION: u32 = 1;

/// The device is not connected.
pub const DEVICE_DISCONNECTED: HRESULT = hresult(0x838A_0001);
/// No such device.
pub const DEVICE_NOT_FOUND: HRESULT = hresult(0x838A_0002);
/// No such reading.
pub const READING_NOT_FOUND: HRESULT = hresult(0x838A_0003);
/// The reference reading is older than the history.
pub const REFERENCE_TOO_OLD: HRESULT = hresult(0x838A_0004);

/// Gamepad buttons.
pub mod buttons {
    /// Menu.
    pub const MENU: u32 = 0x1;
    /// View.
    pub const VIEW: u32 = 0x2;
    /// A.
    pub const A: u32 = 0x4;
    /// B.
    pub const B: u32 = 0x8;
    /// X.
    pub const X: u32 = 0x10;
    /// Y.
    pub const Y: u32 = 0x20;
    /// D-pad up.
    pub const UP: u32 = 0x40;
    /// D-pad down.
    pub const DOWN: u32 = 0x80;
    /// D-pad left.
    pub const LEFT: u32 = 0x100;
    /// D-pad right.
    pub const RIGHT: u32 = 0x200;
    /// Left shoulder.
    pub const LEFT_SHOULDER: u32 = 0x400;
    /// Right shoulder.
    pub const RIGHT_SHOULDER: u32 = 0x800;
    /// Left stick press.
    pub const LEFT_STICK: u32 = 0x1000;
    /// Right stick press.
    pub const RIGHT_STICK: u32 = 0x2000;
}

/// The keys held, at most [`MAX_KEYS`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KeyList {
    keys: [KeyState; MAX_KEYS],
    count: usize,
}

impl KeyList {
    /// Adds a key; false when full.
    pub fn push(&mut self, key: KeyState) -> bool {
        if self.count == MAX_KEYS {
            return false;
        }
        self.keys[self.count] = key;
        self.count += 1;
        true
    }

    /// The keys.
    #[must_use]
    pub fn keys(&self) -> &[KeyState] {
        &self.keys[..self.count]
    }

    /// Whether virtual key `vk` is held.
    #[must_use]
    pub fn holds(&self, vk: u8) -> bool {
        self.keys().iter().any(|key| key.virtual_key == vk)
    }
}

/// What a reading holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Value {
    Pad(PadState),
    Keys(KeyList),
}

impl Value {
    const fn kind(&self) -> u32 {
        match self {
            Self::Pad(_) => KIND_GAMEPAD,
            Self::Keys(_) => KIND_KEYBOARD,
        }
    }
}

/// The kinds of input device `index` gives.
pub(crate) const fn device_kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KIND_KEYBOARD
    } else {
        KIND_GAMEPAD
    }
}

/// One reference to a reading; released when dropped.
#[derive(Debug)]
pub(crate) struct ReadingRef(NonNull<objects::Reading>);

// SAFETY: a reading is immutable after it is made, and its count atomic.
unsafe impl Send for ReadingRef {}
// SAFETY: as above.
unsafe impl Sync for ReadingRef {}

impl ReadingRef {
    fn new(device: usize, sequence: u64, timestamp: u64, value: Value) -> Self {
        Self(objects::Reading::create(device, sequence, timestamp, value))
    }

    fn get(&self) -> &objects::Reading {
        // SAFETY: this reference keeps the reading alive.
        unsafe { self.0.as_ref() }
    }

    /// A further reference, for the title: the raw pointer, counted.
    pub(crate) fn share(&self) -> *const objects::Reading {
        self.get().add_ref();
        self.0.as_ptr()
    }
}

impl Drop for ReadingRef {
    fn drop(&mut self) {
        // SAFETY: this reference is given back once.
        unsafe { objects::Reading::release(self.0.as_ptr()) };
    }
}

/// Orders readings across devices: time, then device, then sequence.
fn order_key(reading: &objects::Reading) -> (u64, usize, u64) {
    (reading.timestamp, reading.device, reading.sequence)
}

/// One device's readings.
#[derive(Debug, Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<ReadingRef>,
}

/// A device callback as the title registers it.
pub(crate) type DeviceCallback = unsafe extern "system" fn(
    token: u64,
    context: *mut c_void,
    device: *const objects::Device,
    timestamp: u64,
    current: u32,
    previous: u32,
);

#[derive(Debug, Clone, Copy)]
struct Registration {
    token: u64,
    device: Option<usize>,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, index: usize) -> bool {
        device_kind(index) & self.kind != 0 && self.device.is_none_or(|device| device == index)
    }
}

#[derive(Debug, Clone, Copy)]
struct Event {
    token: u64,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Debug, Default)]
struct HubState {
    slots: [Slot; DEVICES],
    seen_input: [bool; PADS],
    callbacks: Vec<Registration>,
    pending: Vec<Event>,
    running: Vec<(u64, ThreadId)>,
    next_token: u64,
}

/// The input devices, their readings and the callbacks registered.
pub struct InputHub {
    source: Mutex<Box<dyn InputSource>>,
    state: Mutex<HubState>,
    returned: Condvar,
    start: Instant,
}

impl std::fmt::Debug for InputHub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InputHub { .. }")
    }
}

impl InputHub {
    /// A hub over `source`, not yet polled.
    #[must_use]
    pub fn new(source: Box<dyn InputSource>) -> Self {
        Self {
            source: Mutex::new(source),
            state: Mutex::new(HubState {
                next_token: 1,
                ..HubState::default()
            }),
            returned: Condvar::new(),
            start: Instant::now(),
        }
    }

    /// The process's hub over the host's devices, under the input script
    /// when one is named ([`script::from_env`]), polled once and then every
    /// [`POLL_MS`] by a thread of ours until the runtime shuts down.
    pub(crate) fn start() -> Arc<Self> {
        let source = script::from_env(Box::new(HostInput::new()));
        let hub = Arc::new(Self::new(source));
        hub.poll();
        let weak = Arc::downgrade(&hub);
        let spawned = std::thread::Builder::new()
            .name("vi input".into())
            .spawn(move || poll_until_shutdown(&weak));
        if spawned.is_err() {
            tracing::warn!("the input thread did not start; input is read once");
        }
        hub
    }

    fn lock(&self) -> MutexGuard<'_, HubState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Microseconds since the hub was made: the clock of readings.
    #[must_use]
    pub fn now(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_micros()).unwrap_or(u64::MAX)
    }

    /// Reads the host's devices, makes readings of what changed and
    /// delivers device callbacks.
    pub fn poll(&self) {
        let mut pads = [None; PADS];
        let mut present = [false; PADS];
        let mut keys = KeyList::default();
        {
            let mut source = self.source.lock().unwrap_or_else(PoisonError::into_inner);
            for (slot, pad) in pads.iter_mut().enumerate() {
                *pad = source.pad(slot);
                present[slot] = source.present(slot);
            }
            source.keys(&mut keys);
        }
        let events = {
            let mut state = self.lock();
            let now = self.now();
            let mut events = std::mem::take(&mut state.pending);
            gate_pads(&mut state, &mut pads, present);
            let any_pad = pads.iter().any(Option::is_some);
            for (index, pad) in pads.into_iter().enumerate() {
                update(&mut state, index, pad.map(Value::Pad), now, &mut events);
            }
            let key_pad = (!any_pad).then(|| Value::Pad(key_pad(&keys)));
            update(&mut state, KEY_PAD, key_pad, now, &mut events);
            update(
                &mut state,
                KEYBOARD,
                Some(Value::Keys(keys)),
                now,
                &mut events,
            );
            events
        };
        self.deliver(&events);
    }

    /// Runs `events`' callbacks, without the lock, skipping those whose
    /// registration has gone.
    fn deliver(&self, events: &[Event]) {
        let current = std::thread::current().id();
        for event in events {
            let registration = {
                let mut state = self.lock();
                let found = state
                    .callbacks
                    .iter()
                    .find(|r| r.token == event.token)
                    .copied();
                if found.is_some() {
                    state.running.push((event.token, current));
                }
                found
            };
            let Some(registration) = registration else {
                continue;
            };
            let device = objects::device(event.device);
            // SAFETY: the title's callback, called as GameInput calls it.
            unsafe {
                (registration.callback)(
                    event.token,
                    registration.context as *mut c_void,
                    device,
                    event.timestamp,
                    event.current,
                    event.previous,
                );
            }
            let mut state = self.lock();
            if let Some(at) = state
                .running
                .iter()
                .position(|&r| r == (event.token, current))
            {
                state.running.swap_remove(at);
            }
            drop(state);
            self.returned.notify_all();
        }
    }

    /// `GetDeviceStatus` of device `index`.
    #[must_use]
    pub fn status(&self, index: usize) -> u32 {
        let state = self.lock();
        match state.slots.get(index) {
            Some(slot) if slot.connected => STATUS_CONNECTED,
            _ => 0,
        }
    }

    /// `GetCurrentReading(kind, device)`.
    pub(crate) fn current(
        &self,
        kind: u32,
        device: Option<usize>,
    ) -> Result<*const objects::Reading, HRESULT> {
        let state = self.lock();
        let newest = |index: usize| state.slots[index].history.back();
        let found = match device {
            None => (0..DEVICES)
                .filter(|&index| state.slots[index].connected)
                .filter_map(newest)
                .filter(|r| r.get().value.kind() & kind != 0)
                .max_by_key(|r| r.get().timestamp),
            Some(index) => {
                if !state.slots[index].connected {
                    return Err(DEVICE_DISCONNECTED);
                }
                newest(index).filter(|r| r.get().value.kind() & kind != 0)
            }
        };
        found.map(ReadingRef::share).ok_or(READING_NOT_FOUND)
    }

    /// `GetNextReading` (`forward`) and `GetPreviousReading`.
    pub(crate) fn relative(
        &self,
        reference: &objects::Reading,
        kind: u32,
        device: Option<usize>,
        forward: bool,
    ) -> Result<*const objects::Reading, HRESULT> {
        if device.is_some_and(|device| device != reference.device) {
            return Err(E_INVALIDARG);
        }
        let state = self.lock();
        let own = &state.slots[reference.device].history;
        if own
            .front()
            .is_none_or(|oldest| reference.sequence < oldest.get().sequence)
        {
            return Err(REFERENCE_TOO_OLD);
        }
        let key = order_key(reference);
        let candidates = (0..DEVICES)
            .filter(|&index| device.is_none_or(|device| device == index))
            .flat_map(|index| state.slots[index].history.iter())
            .filter(|r| r.get().value.kind() & kind != 0);
        let found = if forward {
            candidates
                .filter(|r| order_key(r.get()) > key)
                .min_by_key(|r| order_key(r.get()))
        } else {
            candidates
                .filter(|r| order_key(r.get()) < key)
                .max_by_key(|r| order_key(r.get()))
        };
        found.map(ReadingRef::share).ok_or(READING_NOT_FOUND)
    }

    /// `GetTemporalReading(time, device)`.
    pub(crate) fn temporal(
        &self,
        time: u64,
        device: usize,
    ) -> Result<*const objects::Reading, HRESULT> {
        let state = self.lock();
        let history = &state.slots.get(device).ok_or(E_INVALIDARG)?.history;
        let found = history.iter().rev().find(|r| r.get().timestamp <= time);
        found.map(ReadingRef::share).ok_or(READING_NOT_FOUND)
    }

    /// `RegisterDeviceCallback`: its token, which `on_token` gets before
    /// blocking enumeration calls back.
    #[expect(clippy::too_many_arguments, reason = "the console method's arguments")]
    pub(crate) fn register_device(
        &self,
        device: Option<usize>,
        kind: u32,
        status: u32,
        enumeration: u32,
        context: usize,
        callback: DeviceCallback,
        on_token: impl FnOnce(u64),
    ) -> Result<u64, HRESULT> {
        let (token, found) = {
            let mut state = self.lock();
            if state.callbacks.len() >= MAX_CALLBACKS {
                return Err(E_INVALIDARG);
            }
            let token = state.next_token;
            state.next_token += 1;
            let registration = Registration {
                token,
                device,
                kind,
                status,
                context,
                callback,
            };
            let mut found = Vec::new();
            if enumeration != 0 && status & STATUS_CONNECTED != 0 {
                let now = self.now();
                for index in (0..DEVICES).filter(|&i| state.slots[i].connected) {
                    if registration.matches(index) {
                        found.push(Event {
                            token,
                            device: index,
                            timestamp: now,
                            current: STATUS_CONNECTED,
                            previous: 0,
                        });
                    }
                }
            }
            state.callbacks.push(registration);
            if enumeration == ASYNC_ENUMERATION {
                state.pending.append(&mut found);
            }
            (token, found)
        };
        on_token(token);
        // The title may register while holding a lock its callback takes:
        // blocking enumeration runs on its thread, outside ours.
        self.deliver(&found);
        Ok(token)
    }

    /// A token for a callback that is never called.
    pub(crate) fn token(&self) -> u64 {
        let mut state = self.lock();
        let token = state.next_token;
        state.next_token += 1;
        token
    }

    /// `StopCallback`: no further calls; does not wait.
    pub(crate) fn forget(&self, token: u64) {
        let mut state = self.lock();
        state.callbacks.retain(|r| r.token != token);
        state.pending.retain(|e| e.token != token);
    }

    /// `UnregisterCallback(token, timeout)`: true once no call of it runs,
    /// false at the timeout or when the caller is that call.
    pub(crate) fn unregister(&self, token: u64, timeout_us: u64) -> bool {
        self.forget(token);
        let deadline = Instant::now().checked_add(Duration::from_micros(timeout_us));
        let current = std::thread::current().id();
        let mut state = self.lock();
        loop {
            if state.running.contains(&(token, current)) {
                return false;
            }
            if !state.running.iter().any(|&(t, _)| t == token) {
                return true;
            }
            let wait = match deadline {
                None => Duration::from_millis(100),
                Some(deadline) => match deadline.checked_duration_since(Instant::now()) {
                    Some(left) if !left.is_zero() => left,
                    _ => return false,
                },
            };
            state = self
                .returned
                .wait_timeout(state, wait)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// `SetRumbleState` of device `index`: `XInput` pads only.
    pub fn rumble(&self, index: usize, levels: [f32; 4]) {
        if index >= PADS {
            return;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to 0..=65535"
        )]
        let speed = |level: f32| (level.clamp(0.0, 1.0) * 65535.0) as u16;
        let mut source = self.source.lock().unwrap_or_else(PoisonError::into_inner);
        source.rumble(index, speed(levels[0]), speed(levels[1]));
    }

    /// Readings the hub holds, over every device.
    #[must_use]
    pub fn held_readings(&self) -> usize {
        self.lock()
            .slots
            .iter()
            .map(|slot| slot.history.len())
            .sum()
    }
}

/// The polling thread's body: ends when the hub is gone or the runtime
/// shuts down. The wait between polls is [`POLL_MS`].
fn poll_until_shutdown(hub: &Weak<InputHub>) {
    loop {
        std::thread::sleep(Duration::from_millis(POLL_MS));
        if crate::runtime::runtime().is_shutting_down() {
            return;
        }
        let Some(hub) = hub.upgrade() else {
            return;
        };
        hub.poll();
    }
}

/// A pad counts once it has reported input, or from the start when its
/// source says it is `present`; an idle receiver does not.
fn gate_pads(state: &mut HubState, pads: &mut [Option<PadState>; PADS], present: [bool; PADS]) {
    for (slot, pad) in pads.iter_mut().enumerate() {
        match pad {
            None => state.seen_input[slot] = false,
            Some(value) => {
                if present[slot] || *value != PadState::default() {
                    state.seen_input[slot] = true;
                }
                if !state.seen_input[slot] {
                    *pad = None;
                }
            }
        }
    }
}

/// Records device `index`'s value now: a new reading if it changed, and
/// events for a connection change.
fn update(
    state: &mut HubState,
    index: usize,
    value: Option<Value>,
    now: u64,
    events: &mut Vec<Event>,
) {
    let slot = &mut state.slots[index];
    let connected = value.is_some();
    let was = slot.connected;
    if let Some(value) = value {
        let changed = !was || slot.history.back().is_none_or(|r| r.get().value != value);
        if changed {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history
                .push_back(ReadingRef::new(index, slot.sequence, now, value));
        }
    }
    slot.connected = connected;
    if connected == was {
        return;
    }
    tracing::info!(device = index, connected, "input device");
    let (current, previous) = if connected {
        (STATUS_CONNECTED, 0)
    } else {
        (0, STATUS_CONNECTED)
    };
    for registration in state
        .callbacks
        .iter()
        .filter(|r| r.matches(index) && r.status & STATUS_CONNECTED != 0)
    {
        events.push(Event {
            token: registration.token,
            device: index,
            timestamp: now,
            current,
            previous,
        });
    }
}

/// The keyboard as a pad.
#[must_use]
pub fn key_pad(keys: &KeyList) -> PadState {
    use buttons::{
        A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP,
        VIEW, X, Y,
    };
    const BUTTONS: [(u8, u32); 14] = [
        (0x1B, MENU),
        (0x09, VIEW),
        (0x0D, A),
        (0x08, B),
        (b'X', X),
        (b'Y', Y),
        (0x26, UP),
        (0x28, DOWN),
        (0x25, LEFT),
        (0x27, RIGHT),
        (b'Q', LEFT_SHOULDER),
        (b'E', RIGHT_SHOULDER),
        (b'F', LEFT_STICK),
        (b'H', RIGHT_STICK),
    ];
    let on = |vk: u8| if keys.holds(vk) { 1.0 } else { 0.0 };
    PadState {
        buttons: BUTTONS
            .iter()
            .filter(|(vk, _)| keys.holds(*vk))
            .fold(0, |all, (_, b)| all | b),
        left_trigger: on(b'Z'),
        right_trigger: on(b'C'),
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
