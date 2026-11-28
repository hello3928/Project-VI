//! The `GameInput` objects the title holds: `IGameInput`, the devices and
//! the readings, with their method tables in the console's slot order.
//!
//! `IGameInput` objects are counted and freed at their last release; each
//! reaches its hub. Devices are static and live for the process (their
//! `AddRef` and `Release` count nothing), and reach the process's hub.
//! Readings are counted; the hub's history holds one reference, and every
//! reading handed to the title one more.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use vi_core::RateLimited;

use crate::boundary::guard;
use crate::com::{
    C_FALSE, C_TRUE, CBool, Census, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, HRESULT,
    Methods, S_OK, c_bool, write_out,
};
use crate::input::{
    DEVICE_NOT_FOUND, DEVICES, DeviceCallback, InputHub, KEYBOARD, PADS, Value, device_kind,
};
use crate::runtime::runtime;

/// A gamepad's state.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PadState {
    /// Buttons held ([`crate::input::buttons`]).
    pub buttons: u32,
    /// 0 to 1.
    pub left_trigger: f32,
    /// 0 to 1.
    pub right_trigger: f32,
    /// -1 to 1, right positive.
    pub left_x: f32,
    /// -1 to 1, up positive.
    pub left_y: f32,
    /// -1 to 1.
    pub right_x: f32,
    /// -1 to 1.
    pub right_y: f32,
}

/// One key held.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeyState {
    /// The scan code; 0xE0xx for extended keys.
    pub scan_code: u32,
    /// The character, if any.
    pub code_point: u32,
    /// The Windows virtual key.
    pub virtual_key: u8,
    /// Whether it is a dead key.
    pub dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// What `GetDeviceInfo` returns.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DeviceInfo {
    /// The struct's size.
    pub size: u32,
    /// USB vendor.
    pub vendor: u16,
    /// USB product.
    pub product: u16,
    /// Revision.
    pub revision: u16,
    /// Interface number.
    pub interface: u8,
    /// Collection number.
    pub collection: u8,
    /// HID usage page and usage.
    pub usage: [u16; 2],
    /// Hardware and firmware versions.
    pub versions: [u16; 8],
    /// The device's id.
    pub id: [u8; 32],
    /// The root device's id.
    pub root_id: [u8; 32],
    /// The device family.
    pub family: i32,
    /// Capabilities.
    pub capabilities: u32,
    /// The kinds of input it gives.
    pub supported_input: u32,
    /// Rumble motors.
    pub rumble_motors: u32,
    /// Counts and detail pointers, all zero.
    pub rest: [u64; 26],
}

const _: () = assert!(size_of::<DeviceInfo>() == 0x140);
const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

impl DeviceInfo {
    const fn new(index: usize) -> Self {
        let mut id = [0; 32];
        id[0] = b'v';
        id[1] = b'i';
        #[expect(clippy::cast_possible_truncation, reason = "fewer than 7 devices")]
        let number = index as u8 + 1;
        id[31] = number;
        Self {
            size: 0x140,
            vendor: 0,
            product: 0,
            revision: 0,
            interface: 0,
            collection: 0,
            usage: [0; 2],
            versions: [0; 8],
            id,
            root_id: id,
            family: 0,
            capabilities: 0,
            supported_input: device_kind(index),
            rumble_motors: if index < PADS { 0x3 } else { 0 },
            rest: [0; 26],
        }
    }
}

/// A device object.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct Device {
    methods: &'static Methods<21>,
    index: usize,
    info: DeviceInfo,
}

impl Device {
    const fn new(index: usize) -> Self {
        Self {
            methods: &DEVICE_METHODS,
            index,
            info: DeviceInfo::new(index),
        }
    }
}

/// The process's devices.
static DEVICE_OBJECTS: [Device; DEVICES] = [
    Device::new(0),
    Device::new(1),
    Device::new(2),
    Device::new(3),
    Device::new(4),
    Device::new(KEYBOARD),
];

/// The device object of index `index`.
pub(crate) fn device(index: usize) -> *const Device {
    &raw const DEVICE_OBJECTS[index]
}

/// The index of device `pointer`: `Ok(None)` for null, `Err` for a pointer
/// that is not one of ours.
pub(crate) fn device_index(pointer: *const Device) -> Result<Option<usize>, HRESULT> {
    if pointer.is_null() {
        return Ok(None);
    }
    (0..DEVICES)
        .find(|&index| std::ptr::eq(device(index), pointer))
        .map(Some)
        .ok_or(E_INVALIDARG)
}

/// Live readings in the process.
pub(crate) static READINGS: Census = Census::new();

/// A reading.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct Reading {
    methods: &'static Methods<25>,
    refs: AtomicU32,
    pub(crate) device: usize,
    pub(crate) sequence: u64,
    pub(crate) timestamp: u64,
    pub(crate) value: Value,
}

impl Reading {
    /// A new reading with one reference.
    pub(crate) fn create(
        device: usize,
        sequence: u64,
        timestamp: u64,
        value: Value,
    ) -> NonNull<Self> {
        READINGS.born();
        let raw = Box::into_raw(Box::new(Self {
            methods: &READING_METHODS,
            refs: AtomicU32::new(1),
            device,
            sequence,
            timestamp,
            value,
        }));
        // SAFETY: `Box::into_raw` never returns null. The box is freed by
        // `release` with the last reference.
        unsafe { NonNull::new_unchecked(raw) }
    }

    /// One more reference.
    pub(crate) fn add_ref(&self) -> u32 {
        self.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Gives back one reference; the reading is freed with the last.
    ///
    /// # Safety
    ///
    /// `this` is a reading the caller holds a reference to, given back once.
    pub(crate) unsafe fn release(this: *mut Self) -> u32 {
        // SAFETY: the caller holds a reference.
        let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: made by `create` as a box; the last reference is gone.
            drop(unsafe { Box::from_raw(this) });
            READINGS.died();
        }
        left
    }
}

/// An `IGameInput` object.
#[repr(C)]
pub(crate) struct GameInput {
    methods: &'static Methods<22>,
    refs: AtomicU32,
    hub: Arc<InputHub>,
}

/// Live `IGameInput` objects.
pub(crate) static INPUTS: Census = Census::new();

impl GameInput {
    /// A new object over `hub`, with one reference.
    pub(crate) fn create(hub: Arc<InputHub>) -> *mut Self {
        INPUTS.born();
        Box::into_raw(Box::new(Self {
            methods: &INPUT_METHODS,
            refs: AtomicU32::new(1),
            hub,
        }))
    }
}

/// `GameInputCreate(out)`, ordinal 1: a new `IGameInput` over the
/// process's hub.
///
/// # Safety
///
/// `out` is null or writable.
pub(crate) unsafe extern "system" fn game_input_create(out: *mut *mut GameInput) -> HRESULT {
    guard("GameInputCreate", E_FAIL, || {
        if out.is_null() {
            return E_INVALIDARG;
        }
        let object = GameInput::create(Arc::clone(runtime().input()));
        // SAFETY: the export's contract.
        unsafe { write_out(out, object) };
        S_OK
    })
}

/// The object behind `this`.
///
/// # Safety
///
/// `this` is an object of ours the title holds a reference to.
unsafe fn object<'a, T>(this: *const T) -> &'a T {
    // SAFETY: the caller's promise.
    unsafe { &*this }
}

/// A method that is not implemented, logged rate-limited.
static UNSUPPORTED: RateLimited = RateLimited::new("a GameInput method is not implemented");

static INPUT_METHODS: Methods<22> = Methods([
    no_interface as *const (),
    input_add_ref as *const (),
    input_release as *const (),
    timestamp as *const (),
    current_reading as *const (),
    next_reading as *const (),
    previous_reading as *const (),
    temporal_reading as *const (),
    register_reading_callback as *const (),
    register_device_callback as *const (),
    register_other_callback as *const (),
    register_other_callback as *const (),
    stop_callback as *const (),
    unregister_callback as *const (),
    create_dispatcher as *const (),
    create_aggregate_device as *const (),
    find_device_from_id as *const (),
    find_device_from_other as *const (),
    find_device_from_other as *const (),
    find_device_from_other as *const (),
    enable_oem_device_support as *const (),
    set_focus_policy as *const (),
]);

static DEVICE_METHODS: Methods<21> = Methods([
    no_interface as *const (),
    static_ref as *const (),
    static_ref as *const (),
    device_info as *const (),
    device_status as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    set_rumble_state as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
    unsupported as *const (),
]);

static READING_METHODS: Methods<25> = Methods([
    no_interface as *const (),
    reading_add_ref as *const (),
    reading_release as *const (),
    input_kind as *const (),
    sequence_number as *const (),
    reading_timestamp as *const (),
    reading_device as *const (),
    nothing as *const (),
    nothing as *const (),
    nothing as *const (),
    nothing as *const (),
    nothing as *const (),
    nothing as *const (),
    nothing as *const (),
    key_count as *const (),
    key_state as *const (),
    nothing as *const (),
    nothing as *const (),
    nothing as *const (),
    nothing as *const (),
    nothing as *const (),
    nothing as *const (),
    gamepad_state as *const (),
    nothing as *const (),
    nothing as *const (),
]);

/// `QueryInterface`: no further interfaces.
unsafe extern "system" fn no_interface(
    _this: *const c_void,
    _iid: *const c_void,
    out: *mut *const c_void,
) -> HRESULT {
    guard("GameInput::QueryInterface", E_FAIL, || {
        // SAFETY: the title passes room for a pointer, or null.
        unsafe { write_out(out, std::ptr::null()) };
        E_NOINTERFACE
    })
}

/// `AddRef` and `Release` of a static object.
extern "system" fn static_ref(_this: *const c_void) -> u32 {
    1
}

unsafe extern "system" fn input_add_ref(this: *const GameInput) -> u32 {
    guard("IGameInput::AddRef", 0, || {
        // SAFETY: the title holds a reference.
        unsafe { object(this) }.refs.fetch_add(1, Ordering::Relaxed) + 1
    })
}

unsafe extern "system" fn input_release(this: *mut GameInput) -> u32 {
    guard("IGameInput::Release", 0, || {
        // SAFETY: the title holds a reference.
        let left = unsafe { object(this) }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: made by `create` as a box; the last reference is gone.
            drop(unsafe { Box::from_raw(this) });
            INPUTS.died();
        }
        left
    })
}

/// The hub of `this`.
///
/// # Safety
///
/// As [`object`].
unsafe fn hub<'a>(this: *const GameInput) -> &'a InputHub {
    // SAFETY: the caller's promise.
    &unsafe { object(this) }.hub
}

unsafe extern "system" fn timestamp(this: *const GameInput) -> u64 {
    guard("IGameInput::GetCurrentTimestamp", 0, || {
        // SAFETY: the title holds a reference.
        unsafe { hub(this) }.now()
    })
}

/// Hands a reading (or its absence) to the title's `out`.
///
/// # Safety
///
/// `out` is null or writable.
unsafe fn hand(out: *mut *const Reading, found: Result<*const Reading, HRESULT>) -> HRESULT {
    let (reading, result) = match found {
        Ok(reading) => (reading, S_OK),
        Err(error) => (std::ptr::null(), error),
    };
    // SAFETY: the caller's promise.
    if unsafe { write_out(out, reading) } {
        result
    } else {
        if !reading.is_null() {
            // SAFETY: the reference just taken for the title, given back.
            unsafe { Reading::release(reading.cast_mut()) };
        }
        E_INVALIDARG
    }
}

unsafe extern "system" fn current_reading(
    this: *const GameInput,
    kind: u32,
    device: *const Device,
    out: *mut *const Reading,
) -> HRESULT {
    guard("IGameInput::GetCurrentReading", E_FAIL, || {
        let found = device_index(device).and_then(|device| {
            // SAFETY: the title holds a reference.
            unsafe { hub(this) }.current(kind, device)
        });
        // SAFETY: the title passes room for a pointer, or null.
        unsafe { hand(out, found) }
    })
}

/// `GetNextReading` and `GetPreviousReading`.
///
/// # Safety
///
/// `this` as [`object`]; `reference` null or a reading the title holds;
/// `out` null or writable.
unsafe fn relative(
    this: *const GameInput,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: *mut *const Reading,
    forward: bool,
) -> HRESULT {
    let found = if reference.is_null() {
        Err(E_INVALIDARG)
    } else {
        // SAFETY: a reading the title holds a reference to.
        let reference = unsafe { object(reference) };
        device_index(device).and_then(|device| {
            // SAFETY: the title holds a reference.
            unsafe { hub(this) }.relative(reference, kind, device, forward)
        })
    };
    // SAFETY: the caller's promise.
    unsafe { hand(out, found) }
}

unsafe extern "system" fn next_reading(
    this: *const GameInput,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: *mut *const Reading,
) -> HRESULT {
    // SAFETY: the method's contract, passed on.
    guard("IGameInput::GetNextReading", E_FAIL, || unsafe {
        relative(this, reference, kind, device, out, true)
    })
}

unsafe extern "system" fn previous_reading(
    this: *const GameInput,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: *mut *const Reading,
) -> HRESULT {
    // SAFETY: the method's contract, passed on.
    guard("IGameInput::GetPreviousReading", E_FAIL, || unsafe {
        relative(this, reference, kind, device, out, false)
    })
}

unsafe extern "system" fn temporal_reading(
    this: *const GameInput,
    time: u64,
    device: *const Device,
    out: *mut *const Reading,
) -> HRESULT {
    guard("IGameInput::GetTemporalReading", E_FAIL, || {
        let found = match device_index(device) {
            Ok(Some(index)) => {
                // SAFETY: the title holds a reference.
                unsafe { hub(this) }.temporal(time, index)
            }
            _ => Err(E_INVALIDARG),
        };
        // SAFETY: the title passes room for a pointer, or null.
        unsafe { hand(out, found) }
    })
}

unsafe extern "system" fn register_reading_callback(
    this: *const GameInput,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    guard("IGameInput::RegisterReadingCallback", E_FAIL, || {
        tracing::debug!("a reading callback is registered and never called");
        // SAFETY: the title holds a reference.
        let token = unsafe { hub(this) }.token();
        // SAFETY: `out` is null or writable.
        unsafe { write_out(out, token) };
        S_OK
    })
}

unsafe extern "system" fn register_device_callback(
    this: *const GameInput,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    guard("IGameInput::RegisterDeviceCallback", E_FAIL, || {
        let Some(callback) = callback else {
            return E_INVALIDARG;
        };
        let device = match device_index(device) {
            Ok(device) => device,
            Err(error) => return error,
        };
        // SAFETY: the title holds a reference.
        let hub = unsafe { hub(this) };
        let registered = hub.register_device(
            device,
            kind,
            status,
            enumeration,
            context as usize,
            callback,
            |token| {
                // SAFETY: `out` is null or writable; written before blocking
                // enumeration calls back, as the console does.
                unsafe { write_out(out, token) };
            },
        );
        match registered {
            Ok(_) => S_OK,
            Err(error) => error,
        }
    })
}

/// The system button and keyboard layout callbacks: accepted, never called.
unsafe extern "system" fn register_other_callback(
    this: *const GameInput,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    guard("IGameInput::RegisterCallback", E_FAIL, || {
        // SAFETY: the title holds a reference.
        let token = unsafe { hub(this) }.token();
        // SAFETY: `out` is null or writable.
        unsafe { write_out(out, token) };
        S_OK
    })
}

unsafe extern "system" fn stop_callback(this: *const GameInput, token: u64) {
    guard("IGameInput::StopCallback", (), || {
        // SAFETY: the title holds a reference.
        unsafe { hub(this) }.forget(token);
    });
}

unsafe extern "system" fn unregister_callback(
    this: *const GameInput,
    token: u64,
    timeout: u64,
) -> CBool {
    guard("IGameInput::UnregisterCallback", C_FALSE, || {
        // SAFETY: the title holds a reference.
        c_bool(unsafe { hub(this) }.unregister(token, timeout))
    })
}

unsafe extern "system" fn create_dispatcher(
    _this: *const GameInput,
    out: *mut *const c_void,
) -> HRESULT {
    guard("IGameInput::CreateDispatcher", E_FAIL, || {
        UNSUPPORTED.hit();
        // SAFETY: null or room for a pointer.
        unsafe { write_out(out, std::ptr::null()) };
        E_NOTIMPL
    })
}

unsafe extern "system" fn create_aggregate_device(
    _this: *const GameInput,
    _kind: u32,
    out: *mut *const c_void,
) -> HRESULT {
    guard("IGameInput::CreateAggregateDevice", E_FAIL, || {
        UNSUPPORTED.hit();
        // SAFETY: null or room for a pointer.
        unsafe { write_out(out, std::ptr::null()) };
        E_NOTIMPL
    })
}

unsafe extern "system" fn find_device_from_id(
    _this: *const GameInput,
    id: *const [u8; 32],
    out: *mut *const Device,
) -> HRESULT {
    guard("IGameInput::FindDeviceFromId", E_FAIL, || {
        // SAFETY: the title passes a device id, or null.
        let Some(id) = (unsafe { crate::com::read_in(id) }) else {
            return E_INVALIDARG;
        };
        let found = (0..DEVICES).find(|&index| DEVICE_OBJECTS[index].info.id == id);
        let pointer = found.map_or(std::ptr::null(), device);
        // SAFETY: null or room for a pointer.
        if !unsafe { write_out(out, pointer) } {
            return E_INVALIDARG;
        }
        if found.is_some() {
            S_OK
        } else {
            DEVICE_NOT_FOUND
        }
    })
}

unsafe extern "system" fn find_device_from_other(
    _this: *const GameInput,
    _value: *const c_void,
    out: *mut *const Device,
) -> HRESULT {
    guard("IGameInput::FindDevice", E_FAIL, || {
        // SAFETY: null or room for a pointer.
        unsafe { write_out(out, std::ptr::null()) };
        DEVICE_NOT_FOUND
    })
}

extern "system" fn enable_oem_device_support(
    _this: *const GameInput,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}

extern "system" fn set_focus_policy(_this: *const GameInput, _policy: u32) {}

unsafe extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    guard("IGameInputDevice::GetDeviceInfo", std::ptr::null(), || {
        // SAFETY: one of our static devices.
        &raw const unsafe { object(this) }.info
    })
}

unsafe extern "system" fn device_status(this: *const Device) -> u32 {
    guard("IGameInputDevice::GetDeviceStatus", 0, || {
        // SAFETY: one of our static devices.
        runtime().input().status(unsafe { object(this) }.index)
    })
}

unsafe extern "system" fn set_rumble_state(this: *const Device, params: *const [f32; 4]) {
    guard("IGameInputDevice::SetRumbleState", (), || {
        // SAFETY: the title passes four levels, or null for none.
        let levels = unsafe { crate::com::read_in(params) }.unwrap_or_default();
        // SAFETY: one of our static devices.
        runtime()
            .input()
            .rumble(unsafe { object(this) }.index, levels);
    });
}

extern "system" fn unsupported(_this: *const c_void) -> HRESULT {
    UNSUPPORTED.hit();
    E_NOTIMPL
}

unsafe extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    guard("IGameInputReading::AddRef", 0, || {
        // SAFETY: the title holds a reference.
        unsafe { object(this) }.add_ref()
    })
}

unsafe extern "system" fn reading_release(this: *mut Reading) -> u32 {
    // SAFETY: the title gives back a reference it holds.
    guard("IGameInputReading::Release", 0, || unsafe {
        Reading::release(this)
    })
}

unsafe extern "system" fn input_kind(this: *const Reading) -> u32 {
    guard("IGameInputReading::GetInputKind", 0, || {
        // SAFETY: the title holds a reference.
        unsafe { object(this) }.value.kind()
    })
}

unsafe extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    guard("IGameInputReading::GetSequenceNumber", 0, || {
        // SAFETY: the title holds a reference.
        let reading = unsafe { object(this) };
        if reading.value.kind() & kind != 0 {
            reading.sequence
        } else {
            0
        }
    })
}

unsafe extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    // SAFETY: the title holds a reference.
    guard(
        "IGameInputReading::GetTimestamp",
        0,
        || unsafe { object(this) }.timestamp,
    )
}

unsafe extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    guard("IGameInputReading::GetDevice", (), || {
        // SAFETY: the title holds a reference.
        let index = unsafe { object(this) }.device;
        // SAFETY: null or room for a pointer.
        unsafe { write_out(out, device(index)) };
    });
}

/// The readings of kinds we have no input for.
extern "system" fn nothing(_this: *const c_void) -> usize {
    0
}

unsafe extern "system" fn key_count(this: *const Reading) -> u32 {
    guard("IGameInputReading::GetKeyCount", 0, || {
        // SAFETY: the title holds a reference.
        match &unsafe { object(this) }.value {
            Value::Keys(keys) => u32::try_from(keys.keys().len()).unwrap_or(0),
            Value::Pad(_) => 0,
        }
    })
}

unsafe extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    guard("IGameInputReading::GetKeyState", 0, || {
        // SAFETY: the title holds a reference.
        let (Value::Keys(keys), false) = (&unsafe { object(this) }.value, out.is_null()) else {
            return 0;
        };
        let keys = keys.keys();
        let copied = keys.len().min(count as usize);
        // SAFETY: the title passes room for `count` keys.
        unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, copied) };
        u32::try_from(copied).unwrap_or(0)
    })
}

unsafe extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> CBool {
    guard("IGameInputReading::GetGamepadState", C_FALSE, || {
        // SAFETY: the title holds a reference.
        let Value::Pad(pad) = unsafe { object(this) }.value else {
            return C_FALSE;
        };
        // SAFETY: null or room for a state.
        if unsafe { write_out(out, pad) } {
            C_TRUE
        } else {
            C_FALSE
        }
    })
}

#[cfg(test)]
pub(crate) mod slots {
    //! Typed access to the methods, as the title calls them.
    use super::*;

    /// Method `slot` of an object whose first field is its method table.
    pub(crate) fn method<F: Copy, const N: usize>(object: *const c_void, slot: usize) -> F {
        // SAFETY: a live object of ours; `F` is the slot's type.
        let table = unsafe { *object.cast::<&'static Methods<N>>() };
        // SAFETY: as above.
        unsafe { std::mem::transmute_copy(&table.0[slot]) }
    }
}
