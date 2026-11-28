use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard};

use super::objects::{GameInput, INPUTS, READINGS, Reading, slots::method};
use super::*;
use crate::com::{C_TRUE, S_OK};

/// What the fake host reports and records.
#[derive(Debug, Default)]
struct Fake {
    pads: [Option<PadState>; PADS],
    keys: Vec<u8>,
    rumbles: Vec<(usize, u16, u16)>,
}

#[derive(Debug, Clone, Default)]
struct FakeSource(Arc<StdMutex<Fake>>);

impl InputSource for FakeSource {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        self.0.lock().unwrap().pads[slot]
    }

    fn keys(&mut self, keys: &mut KeyList) {
        for &vk in &self.0.lock().unwrap().keys {
            let key = KeyState {
                scan_code: u32::from(vk) + 0x100,
                code_point: 0,
                virtual_key: vk,
                dead_key: false,
            };
            keys.push(key);
        }
    }

    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        self.0.lock().unwrap().rumbles.push((slot, low, high));
    }
}

/// Tests that make hubs hold this for reading; the tests that count live
/// readings or input objects hold it for writing, so no other test's hub
/// is made or dropped while they count.
static CENSUS: RwLock<()> = RwLock::new(());

/// A hub and its fake host, with the census held for reading. The guard
/// comes first so that it drops last, after the hub.
fn hub() -> (RwLockReadGuard<'static, ()>, Arc<InputHub>, FakeSource) {
    let census = CENSUS.read().unwrap_or_else(PoisonError::into_inner);
    let (hub, fake) = new_hub();
    (census, hub, fake)
}

/// A hub and its fake host, for a test that holds the census itself.
fn new_hub() -> (Arc<InputHub>, FakeSource) {
    let fake = FakeSource::default();
    let hub = Arc::new(InputHub::new(Box::new(fake.clone())));
    hub.poll();
    (hub, fake)
}

/// A reading the test holds, released when dropped.
struct Held(*const Reading);

impl Held {
    fn get(&self) -> &Reading {
        // SAFETY: held.
        unsafe { &*self.0 }
    }

    fn pad(&self) -> PadState {
        match self.get().value {
            Value::Pad(pad) => pad,
            Value::Keys(_) => panic!("not a pad"),
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: the reference the hub gave the test.
        unsafe { Reading::release(self.0.cast_mut()) };
    }
}

fn held(found: Result<*const Reading, HRESULT>) -> Result<Held, HRESULT> {
    found.map(Held)
}

/// What the callbacks saw: (device, current, previous).
static LOG: StdMutex<Vec<(usize, u32, u32)>> = StdMutex::new(Vec::new());
/// Tests that use `LOG` run one at a time.
static SERIAL: StdMutex<()> = StdMutex::new(());

unsafe extern "system" fn record(
    _token: u64,
    _context: *mut c_void,
    device: *const objects::Device,
    _time: u64,
    current: u32,
    previous: u32,
) {
    let index = objects::device_index(device).unwrap().unwrap();
    LOG.lock().unwrap().push((index, current, previous));
}

fn log() -> Vec<(usize, u32, u32)> {
    LOG.lock().unwrap().clone()
}

fn register(hub: &InputHub, kind: u32, enumeration: u32) -> u64 {
    hub.register_device(None, kind, 1, enumeration, 0, record, |_| {})
        .unwrap()
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the fake host's slots hold options"
)]
fn pad(buttons: u32, left_x: f32) -> Option<PadState> {
    Some(PadState {
        buttons,
        left_x,
        ..PadState::default()
    })
}

#[test]
fn pads_connect_report_and_disconnect() {
    let _serial = SERIAL.lock().unwrap();
    LOG.lock().unwrap().clear();
    let (_census, hub, fake) = hub();
    register(&hub, KIND_GAMEPAD, 2);
    assert_eq!(log(), [(KEY_PAD, 3, 0)]);
    fake.0.lock().unwrap().pads[1] = pad(buttons::A, 0.5);
    hub.poll();
    assert_eq!(log()[1..], [(1, 3, 0), (KEY_PAD, 0, 3)]);
    let first = held(hub.current(KIND_GAMEPAD, Some(1))).unwrap();
    assert_eq!(first.pad(), pad(buttons::A, 0.5).unwrap());
    hub.poll();
    let again = held(hub.current(KIND_GAMEPAD, Some(1))).unwrap();
    assert_eq!(again.0, first.0, "no change, no new reading");
    std::thread::sleep(Duration::from_millis(2));
    fake.0.lock().unwrap().pads[1] = pad(buttons::B, 0.5);
    hub.poll();
    let second = held(hub.current(KIND_GAMEPAD, Some(1))).unwrap();
    assert!(second.get().timestamp > first.get().timestamp);
    assert_eq!(second.get().sequence, first.get().sequence + 1);
    assert!(second.get().timestamp <= hub.now());
    let back = held(hub.relative(second.get(), KIND_GAMEPAD, Some(1), false)).unwrap();
    assert_eq!(back.0, first.0);
    let on = held(hub.relative(first.get(), KIND_GAMEPAD, Some(1), true)).unwrap();
    assert_eq!(on.0, second.0);
    assert_eq!(
        hub.relative(second.get(), KIND_GAMEPAD, Some(1), true)
            .err(),
        Some(READING_NOT_FOUND)
    );
    fake.0.lock().unwrap().pads[1] = None;
    hub.poll();
    assert_eq!(log()[3..], [(1, 0, 3), (KEY_PAD, 3, 0)]);
    assert_eq!(
        hub.current(KIND_GAMEPAD, Some(1)).err(),
        Some(DEVICE_DISCONNECTED)
    );
    let rest = held(hub.current(KIND_GAMEPAD, Some(KEY_PAD))).unwrap();
    assert_eq!(rest.pad(), PadState::default());
}

#[test]
fn keys_feed_the_keyboard_and_the_key_pad() {
    let (_census, hub, fake) = hub();
    fake.0.lock().unwrap().keys = vec![b'W', 0x0D, b'L', b'C'];
    hub.poll();
    let keys = held(hub.current(KIND_KEYBOARD, None)).unwrap();
    let Value::Keys(list) = keys.get().value else {
        panic!("keys")
    };
    assert_eq!(list.keys().len(), 4);
    assert_eq!(list.keys()[1].virtual_key, 0x0D);
    let pad = held(hub.current(KIND_GAMEPAD, Some(KEY_PAD)))
        .unwrap()
        .pad();
    let expected = PadState {
        buttons: buttons::A,
        left_y: 1.0,
        right_x: 1.0,
        right_trigger: 1.0,
        ..PadState::default()
    };
    assert_eq!(pad, expected);
    assert_eq!(
        hub.current(KIND_GAMEPAD, Some(KEYBOARD)).err(),
        Some(READING_NOT_FOUND)
    );
}

#[test]
fn an_idle_receiver_is_not_a_pad_until_it_reports_input() {
    let (_census, hub, fake) = hub();
    fake.0.lock().unwrap().pads[0] = Some(PadState::default());
    hub.poll();
    assert_eq!(hub.status(0), 0);
    assert_eq!(hub.status(KEY_PAD), STATUS_CONNECTED);
    fake.0.lock().unwrap().pads[0] = pad(buttons::B, 0.0);
    hub.poll();
    assert_eq!((hub.status(0), hub.status(KEY_PAD)), (STATUS_CONNECTED, 0));
    fake.0.lock().unwrap().pads[0] = Some(PadState::default());
    hub.poll();
    assert_eq!(hub.status(0), STATUS_CONNECTED, "at rest, still connected");
    fake.0.lock().unwrap().pads[0] = None;
    hub.poll();
    assert_eq!(hub.status(0), 0);
}

#[test]
fn readings_are_walked_across_devices_in_time_order() {
    let (_census, hub, fake) = hub();
    let key_pad = held(hub.current(KIND_GAMEPAD, Some(KEY_PAD))).unwrap();
    let no_keys = held(hub.current(KIND_KEYBOARD, Some(KEYBOARD))).unwrap();
    std::thread::sleep(Duration::from_millis(2));
    fake.0.lock().unwrap().pads[2] = pad(buttons::X, 0.0);
    hub.poll();
    let pad = held(hub.current(KIND_GAMEPAD, Some(2))).unwrap();
    let all = KIND_GAMEPAD | KIND_KEYBOARD;
    let next = held(hub.relative(key_pad.get(), all, None, true)).unwrap();
    assert_eq!(next.0, no_keys.0, "same time, later device");
    let next = held(hub.relative(no_keys.get(), all, None, true)).unwrap();
    assert_eq!(next.0, pad.0);
    let back = held(hub.relative(pad.get(), KIND_GAMEPAD, None, false)).unwrap();
    assert_eq!(back.0, key_pad.0);
    assert_eq!(
        hub.relative(pad.get(), KIND_GAMEPAD, Some(2), false).err(),
        Some(READING_NOT_FOUND)
    );
    assert_eq!(
        hub.relative(pad.get(), KIND_GAMEPAD, Some(1), false).err(),
        Some(E_INVALIDARG)
    );
    let at = held(hub.temporal(pad.get().timestamp, 2)).unwrap();
    assert_eq!(at.0, pad.0);
    assert_eq!(hub.temporal(0, 2).err(), Some(READING_NOT_FOUND));
}

#[test]
fn history_is_bounded_and_old_references_are_refused() {
    let (_census, hub, fake) = hub();
    fake.0.lock().unwrap().pads[0] = pad(1, 0.0);
    hub.poll();
    let oldest = held(hub.current(KIND_GAMEPAD, Some(0))).unwrap();
    for step in 0..HISTORY {
        fake.0.lock().unwrap().pads[0] =
            pad(1, f32::from(u8::try_from(step).unwrap()) / 64.0 + 0.01);
        hub.poll();
    }
    assert_eq!(
        hub.relative(oldest.get(), KIND_GAMEPAD, None, true).err(),
        Some(REFERENCE_TOO_OLD)
    );
    assert!(hub.held_readings() <= DEVICES * HISTORY);
}

#[test]
fn asynchronous_enumeration_waits_for_a_poll_and_unregistering_stops_callbacks() {
    let _serial = SERIAL.lock().unwrap();
    LOG.lock().unwrap().clear();
    let (_census, hub, fake) = hub();
    let token = register(&hub, KIND_GAMEPAD, ASYNC_ENUMERATION);
    assert!(log().is_empty());
    hub.poll();
    assert_eq!(log(), [(KEY_PAD, 3, 0)]);
    assert!(hub.unregister(token, 5000));
    fake.0.lock().unwrap().pads[0] = pad(buttons::A, 0.0);
    hub.poll();
    assert_eq!(log().len(), 1);
}

#[test]
fn rumble_reaches_xinput_pads_only() {
    let (_census, hub, fake) = hub();
    hub.rumble(2, [0.5, 1.0, 1.0, 1.0]);
    hub.rumble(KEY_PAD, [1.0; 4]);
    hub.rumble(2, [0.0; 4]);
    assert_eq!(
        fake.0.lock().unwrap().rumbles,
        [(2, 32767, 65535), (2, 0, 0)]
    );
}

#[test]
fn readings_are_released_with_the_hub() {
    let _census = CENSUS.write().unwrap_or_else(PoisonError::into_inner);
    let before = READINGS.alive();
    {
        let (hub, fake) = new_hub();
        fake.0.lock().unwrap().keys = vec![b'A'];
        hub.poll();
        assert!(READINGS.alive() >= before + 3);
    }
    // Other tests' hubs may hold readings; ours are gone.
    assert!(READINGS.alive() <= before + DEVICES * HISTORY);
}

#[test]
fn the_game_input_object_hands_out_readings_through_its_methods() {
    type Current = unsafe extern "system" fn(
        *const GameInput,
        u32,
        *const objects::Device,
        *mut *const Reading,
    ) -> HRESULT;
    type Release = unsafe extern "system" fn(*mut GameInput) -> u32;
    type Pad = unsafe extern "system" fn(*const Reading, *mut PadState) -> u8;
    type ReadingRelease = unsafe extern "system" fn(*mut Reading) -> u32;
    let _census = CENSUS.write().unwrap_or_else(PoisonError::into_inner);
    let (hub, _fake) = new_hub();
    let before = INPUTS.alive();
    let object = GameInput::create(Arc::clone(&hub));
    assert_eq!(INPUTS.alive(), before + 1);
    let current: Current = method::<_, 22>(object.cast(), 4);
    let mut reading = std::ptr::null();
    // SAFETY: a live object and a local.
    let got = unsafe { current(object, KIND_GAMEPAD, std::ptr::null(), &raw mut reading) };
    assert_eq!(got, S_OK);
    let state: Pad = method::<_, 25>(reading.cast(), 22);
    let mut pad = PadState {
        buttons: 9,
        ..PadState::default()
    };
    // SAFETY: a reading we hold and a local.
    assert_eq!(unsafe { state(reading, &raw mut pad) }, C_TRUE);
    assert_eq!(pad, PadState::default());
    let release_reading: ReadingRelease = method::<_, 25>(reading.cast(), 2);
    // SAFETY: the reference we were given; the hub holds another.
    assert_eq!(unsafe { release_reading(reading.cast_mut()) }, 1);
    let release: Release = method::<_, 22>(object.cast(), 2);
    // SAFETY: the reference made above.
    assert_eq!(unsafe { release(object) }, 0);
    assert_eq!(INPUTS.alive(), before);
}

#[test]
fn devices_are_found_by_id() {
    type Release = unsafe extern "system" fn(*mut GameInput) -> u32;
    type Find = unsafe extern "system" fn(
        *const GameInput,
        *const [u8; 32],
        *mut *const objects::Device,
    ) -> HRESULT;
    let (_census, hub, _fake) = hub();
    let object = GameInput::create(hub);
    let find: Find = method::<_, 22>(object.cast(), 16);
    let mut id = [0_u8; 32];
    id[0] = b'v';
    id[1] = b'i';
    id[31] = 3;
    let mut found = std::ptr::null();
    // SAFETY: a live object and locals.
    assert_eq!(unsafe { find(object, &raw const id, &raw mut found) }, S_OK);
    assert_eq!(objects::device_index(found), Ok(Some(2)));
    let unknown = [1_u8; 32];
    // SAFETY: as above.
    let got = unsafe { find(object, &raw const unknown, &raw mut found) };
    assert_eq!(got, DEVICE_NOT_FOUND);
    assert!(found.is_null());
    let release: Release = method::<_, 22>(object.cast(), 2);
    // SAFETY: the reference made above.
    assert_eq!(unsafe { release(object) }, 0);
}

#[test]
fn the_key_pad_maps_keys_to_buttons_and_sticks() {
    let mut keys = KeyList::default();
    for vk in [0x1B, b'Q', b'A', b'K', b'Z'] {
        assert!(keys.push(KeyState {
            virtual_key: vk,
            ..KeyState::default()
        }));
    }
    let pad = key_pad(&keys);
    assert_eq!(pad.buttons, buttons::MENU | buttons::LEFT_SHOULDER);
    assert_eq!(
        (pad.left_x, pad.right_y, pad.left_trigger),
        (-1.0, -1.0, 1.0)
    );
    let mut full = KeyList::default();
    for vk in 0..MAX_KEYS {
        assert!(full.push(KeyState {
            virtual_key: u8::try_from(vk).unwrap(),
            ..KeyState::default()
        }));
    }
    assert!(!full.push(KeyState::default()));
}

/// A hub whose pad 0 plays `text` on a clock the test sets, over the fake
/// host.
fn scripted_hub(text: &str) -> (Arc<InputHub>, FakeSource, Arc<AtomicU64>) {
    let fake = FakeSource::default();
    let clock = Arc::new(AtomicU64::new(0));
    let parsed = script::Script::parse(text).unwrap();
    let source = script::ScriptedInput::with_clock(parsed, Box::new(fake.clone()), clock.clone());
    let hub = Arc::new(InputHub::new(Box::new(source)));
    hub.poll();
    (hub, fake, clock)
}

#[test]
fn a_scripted_pad_is_connected_from_the_start_and_presses_on_schedule() {
    let _census = CENSUS.read().unwrap_or_else(PoisonError::into_inner);
    let (hub, fake, clock) = scripted_hub("0.5 A 100\n0.55 LDOWN 200\n2 MENU\n");
    assert_eq!(hub.status(0), STATUS_CONNECTED, "pad 0 before any press");
    assert_eq!(hub.status(KEY_PAD), 0, "no key pad beside a pad");
    let at = |ms: u64| {
        clock.store(ms, Ordering::Relaxed);
        hub.poll();
        held(hub.current(KIND_GAMEPAD, None)).unwrap().pad()
    };
    assert_eq!(at(100), PadState::default());
    assert_eq!(at(500).buttons, buttons::A);
    let both = at(560);
    assert_eq!((both.buttons, both.left_y), (buttons::A, -1.0));
    let stick = at(610);
    assert_eq!((stick.buttons, stick.left_y), (0, -1.0));
    assert_eq!(at(760), PadState::default());
    assert_eq!(at(2_000).buttons, buttons::MENU);
    assert_eq!(at(2_000 + script::DEFAULT_HOLD_MS), PadState::default());
    assert_eq!(hub.status(0), STATUS_CONNECTED, "at rest, still connected");
    let presses = held(hub.current(KIND_GAMEPAD, Some(0))).unwrap();
    assert_eq!(presses.get().sequence, 7, "one reading per change");
    fake.0.lock().unwrap().pads[1] = pad(buttons::Y, 0.0);
    hub.poll();
    let other = held(hub.current(KIND_GAMEPAD, Some(1))).unwrap().pad();
    assert_eq!(
        other.buttons,
        buttons::Y,
        "the host's other slots pass through"
    );
}

#[test]
fn a_scripted_pad_takes_no_rumble_and_the_host_keeps_its_own() {
    let _census = CENSUS.read().unwrap_or_else(PoisonError::into_inner);
    let (hub, fake, _clock) = scripted_hub("1 A\n");
    hub.rumble(0, [1.0; 4]);
    hub.rumble(1, [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(fake.0.lock().unwrap().rumbles, [(1, 65535, 0)]);
}
