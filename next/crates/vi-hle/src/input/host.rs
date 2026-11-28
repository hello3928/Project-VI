//! The host's input devices: `XInput` pads and the keyboard.
//!
//! `XInput` (`xinput1_4.dll`) and the keyboard state (`user32.dll`) are
//! looked up once, from System32; a host without them has no pads or no
//! keyboard. An empty `XInput` slot is asked again after
//! [`EMPTY_SLOT_RECHECK`], as asking an empty slot is slow. Sticks map
//! -32768..32767 to -1..1 without a dead zone (the title applies its own),
//! triggers 0..255 to 0..1.

use std::time::{Duration, Instant};

use crate::host;
use crate::input::objects::KeyState;
use crate::input::{KeyList, PADS, PadState, buttons};

/// How long an empty `XInput` slot is left alone.
pub const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

/// Where pads and keys come from: the host, or a test's script.
pub trait InputSource: Send {
    /// The pad in `XInput` slot `slot`, if one is there.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Whether slot `slot`'s pad counts as connected before it reports
    /// input; a host pad does not (an idle receiver is not a pad).
    fn present(&self, slot: usize) -> bool {
        let _ = slot;
        false
    }
    /// The keys held now, into `keys`.
    fn keys(&mut self, keys: &mut KeyList);
    /// Sets slot `slot`'s low- and high-frequency motors.
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
}

/// `XINPUT_GAMEPAD`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct XInputGamepad {
    pub(crate) buttons: u16,
    pub(crate) left_trigger: u8,
    pub(crate) right_trigger: u8,
    pub(crate) left_x: i16,
    pub(crate) left_y: i16,
    pub(crate) right_x: i16,
    pub(crate) right_y: i16,
}

/// `XINPUT_STATE`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct XInputState {
    packet: u32,
    gamepad: XInputGamepad,
}

/// `XINPUT_VIBRATION`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct XInputVibration {
    left: u16,
    right: u16,
}

type GetState = unsafe extern "system" fn(u32, *mut XInputState) -> u32;
type SetState = unsafe extern "system" fn(u32, *mut XInputVibration) -> u32;
type GetAsyncKeyState = unsafe extern "system" fn(i32) -> i16;
type MapVirtualKeyW = unsafe extern "system" fn(u32, u32) -> u32;
type GetForegroundWindow = unsafe extern "system" fn() -> *mut core::ffi::c_void;
type GetWindowThreadProcessId = unsafe extern "system" fn(*mut core::ffi::c_void, *mut u32) -> u32;

/// `MAPVK_VK_TO_VSC_EX`.
const VK_TO_SCAN_EXTENDED: u32 = 4;

/// The host's devices.
#[derive(Debug)]
pub struct HostInput {
    get_state: Option<GetState>,
    set_state: Option<SetState>,
    key_state: Option<GetAsyncKeyState>,
    map_key: Option<MapVirtualKeyW>,
    foreground: Option<GetForegroundWindow>,
    window_process: Option<GetWindowThreadProcessId>,
    empty_until: [Option<Instant>; PADS],
}

impl Default for HostInput {
    fn default() -> Self {
        Self::new()
    }
}

/// The `XInput` export `name`.
///
/// # Safety
///
/// `F` is the export's function pointer type.
unsafe fn xinput<F: Copy>(name: &str) -> Option<F> {
    // SAFETY: the caller's promise.
    unsafe { host::function("xinput1_4.dll", name) }
}

/// The `user32` export `name`.
///
/// # Safety
///
/// As [`xinput`].
unsafe fn user32<F: Copy>(name: &str) -> Option<F> {
    // SAFETY: the caller's promise.
    unsafe { host::function("user32.dll", name) }
}

impl HostInput {
    /// The host's devices, their functions looked up now.
    #[must_use]
    pub fn new() -> Self {
        Self {
            // SAFETY: each field's type is its export's documented signature.
            get_state: unsafe { xinput("XInputGetState") },
            // SAFETY: as above.
            set_state: unsafe { xinput("XInputSetState") },
            // SAFETY: as above.
            key_state: unsafe { user32("GetAsyncKeyState") },
            // SAFETY: as above.
            map_key: unsafe { user32("MapVirtualKeyW") },
            // SAFETY: as above.
            foreground: unsafe { user32("GetForegroundWindow") },
            // SAFETY: as above.
            window_process: unsafe { user32("GetWindowThreadProcessId") },
            empty_until: [None; PADS],
        }
    }

    /// Whether the process owns the foreground window.
    fn focused(&self) -> bool {
        let (Some(foreground), Some(window_process)) = (self.foreground, self.window_process)
        else {
            return false;
        };
        // SAFETY: no arguments.
        let window = unsafe { foreground() };
        if window.is_null() {
            return false;
        }
        let mut process = 0;
        // SAFETY: a window handle and a local.
        unsafe { window_process(window, &raw mut process) };
        process == std::process::id()
    }
}

impl InputSource for HostInput {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        let get_state = self.get_state?;
        let now = Instant::now();
        if self.empty_until[slot].is_some_and(|until| now < until) {
            return None;
        }
        let mut state = XInputState::default();
        let index = u32::try_from(slot).ok()?;
        // SAFETY: a slot number and a local.
        if unsafe { get_state(index, &raw mut state) } != 0 {
            self.empty_until[slot] = Some(now + EMPTY_SLOT_RECHECK);
            return None;
        }
        self.empty_until[slot] = None;
        Some(convert(&state.gamepad))
    }

    fn keys(&mut self, keys: &mut KeyList) {
        let Some(key_state) = self.key_state else {
            return;
        };
        if !self.focused() {
            return;
        }
        // Virtual keys 8 to 254, without the generic Shift, Ctrl and Alt
        // (their left and right keys are reported).
        for vk in (0x08_u8..=0xFE).filter(|vk| !(0x10..=0x12).contains(vk)) {
            // SAFETY: a virtual key code.
            if unsafe { key_state(i32::from(vk)) } >= 0 {
                continue;
            }
            // SAFETY: a virtual key code and a mapping type.
            let scan_code = self
                .map_key
                .map_or(0, |map| unsafe { map(u32::from(vk), VK_TO_SCAN_EXTENDED) });
            let key = KeyState {
                scan_code,
                code_point: 0,
                virtual_key: vk,
                dead_key: false,
            };
            if !keys.push(key) {
                return;
            }
        }
    }

    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        let (Some(set_state), Ok(index)) = (self.set_state, u32::try_from(slot)) else {
            return;
        };
        let mut vibration = XInputVibration {
            left: low,
            right: high,
        };
        // SAFETY: a slot number and a local. A failure leaves the pad still.
        unsafe { set_state(index, &raw mut vibration) };
    }
}

/// An `XInput` pad as the console's.
pub(crate) fn convert(pad: &XInputGamepad) -> PadState {
    use buttons::{
        A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP,
        VIEW, X, Y,
    };
    const MAP: [(u16, u32); 14] = [
        (0x0010, MENU),
        (0x0020, VIEW),
        (0x1000, A),
        (0x2000, B),
        (0x4000, X),
        (0x8000, Y),
        (0x0001, UP),
        (0x0002, DOWN),
        (0x0004, LEFT),
        (0x0008, RIGHT),
        (0x0100, LEFT_SHOULDER),
        (0x0200, RIGHT_SHOULDER),
        (0x0040, LEFT_STICK),
        (0x0080, RIGHT_STICK),
    ];
    let stick = |value: i16| (f32::from(value) / 32767.0).max(-1.0);
    let trigger = |value: u8| f32::from(value) / 255.0;
    PadState {
        buttons: MAP
            .iter()
            .filter(|(x, _)| pad.buttons & x != 0)
            .fold(0, |all, (_, b)| all | b),
        left_trigger: trigger(pad.left_trigger),
        right_trigger: trigger(pad.right_trigger),
        left_x: stick(pad.left_x),
        left_y: stick(pad.left_y),
        right_x: stick(pad.right_x),
        right_y: stick(pad.right_y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xinput_pads_convert_to_console_pads() {
        let pad = XInputGamepad {
            buttons: 0x1000 | 0x0010 | 0x0004,
            left_trigger: 255,
            right_trigger: 0,
            left_x: -32768,
            left_y: 32767,
            right_x: 0,
            right_y: 0,
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, buttons::A | buttons::MENU | buttons::LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }

    #[test]
    fn the_host_source_can_be_asked_without_failing() {
        let mut host = HostInput::new();
        let _ = host.pad(0);
        let mut keys = KeyList::default();
        host.keys(&mut keys);
        assert!(keys.keys().len() <= crate::input::MAX_KEYS);
    }
}
