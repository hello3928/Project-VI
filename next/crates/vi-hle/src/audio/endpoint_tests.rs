//! Endpoint objects with our tables: fake host objects of our own, whose
//! methods record what they are given, and the host's device enumerator
//! (skipped where the host has no audio device).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::Foundation::{FALSE, TRUE};

use super::*;

/// One fake test at a time: they share the fakes' statics.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Fake method tables that live as long as the process, as host tables
/// do: the hooks remember each table they copied by its address.
struct FakeTables {
    enumerator: Vec<usize>,
    device: Vec<usize>,
    client: Vec<usize>,
}

/// The fake device the fake enumerator hands out.
static DEVICE: AtomicUsize = AtomicUsize::new(0);
/// The fake client the fake device activates.
static CLIENT: AtomicUsize = AtomicUsize::new(0);
/// The event the fake client's stream or `SetEventHandle` was given.
static GIVEN: AtomicUsize = AtomicUsize::new(0);

/// A COM object: its method table.
#[repr(C)]
struct Fake {
    table: *const usize,
}

/// A method table of [`SLOTS`] entries, `methods` at their slots.
fn table(methods: &[(usize, usize)]) -> Vec<usize> {
    let mut table = vec![0; SLOTS];
    for &(slot, method) in methods {
        table[slot] = method;
    }
    table
}

unsafe extern "system" fn fake_default_endpoint(
    _this: *mut c_void,
    _flow: u32,
    _role: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    let device: *mut c_void = core::ptr::with_exposed_provenance_mut(DEVICE.load(Ordering::SeqCst));
    // SAFETY: the test passes room for a pointer.
    unsafe { out.write(device) };
    0
}

unsafe extern "system" fn fake_activate(
    _this: *mut c_void,
    _iid: *const Guid,
    _context: u32,
    _parameters: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let client: *mut c_void = core::ptr::with_exposed_provenance_mut(CLIENT.load(Ordering::SeqCst));
    // SAFETY: the test passes room for a pointer.
    unsafe { out.write(client) };
    0
}

unsafe extern "system" fn fake_stream(
    _this: *mut c_void,
    parameters: *const BlobVariant,
    _iid: *const Guid,
    _out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the parameters our method passes.
    let variant = unsafe { parameters.read() };
    let at = variant.data.wrapping_add(EVENT_OFFSET).cast::<[u8; 8]>();
    // SAFETY: a blob of at least EVENT_OFFSET + 8 bytes.
    let event = usize::from_le_bytes(unsafe { at.read() });
    GIVEN.store(event, Ordering::SeqCst);
    0
}

unsafe extern "system" fn fake_set_event(_this: *mut c_void, event: HANDLE) -> HRESULT {
    GIVEN.store(event.expose_provenance(), Ordering::SeqCst);
    0
}

/// Slot `slot` of `object`'s (current) table, as `F`.
fn method<F: Copy>(object: *mut c_void, slot: usize) -> F {
    // SAFETY: the test's objects start with a table of SLOTS entries.
    let table = unsafe { object.cast::<*const usize>().read() };
    // SAFETY: as above.
    let entry = unsafe { table.wrapping_add(slot).read() };
    assert_ne!(entry, 0, "slot {slot}");
    // SAFETY: the test names each slot's signature.
    unsafe { core::mem::transmute_copy(&entry) }
}

type DefaultEndpoint =
    unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HRESULT;
type Activate = unsafe extern "system" fn(
    *mut c_void,
    *const Guid,
    u32,
    *const c_void,
    *mut *mut c_void,
) -> HRESULT;
type Stream = unsafe extern "system" fn(
    *mut c_void,
    *const BlobVariant,
    *const Guid,
    *mut *mut c_void,
) -> HRESULT;
type SetEvent = unsafe extern "system" fn(*mut c_void, HANDLE) -> HRESULT;

/// Spatial activation parameters naming `event`, as the title lays them
/// out.
fn parameters(event: HANDLE) -> [u8; 40] {
    let mut bytes = [0u8; 40];
    bytes[EVENT_OFFSET..EVENT_OFFSET + 8].copy_from_slice(&event.expose_provenance().to_le_bytes());
    bytes
}

/// Activates a client of `iid` through `enumerator`'s default device.
fn client_through(enumerator: *mut c_void, iid: &Guid) -> *mut c_void {
    let mut device = core::ptr::null_mut();
    // SAFETY: a patched fake enumerator and room for a pointer.
    let hr = unsafe {
        method::<DefaultEndpoint>(enumerator, ENUMERATOR_SLOTS[1])(
            enumerator,
            0,
            0,
            &raw mut device,
        )
    };
    assert_eq!(hr, 0);
    let mut client = core::ptr::null_mut();
    let null = core::ptr::null();
    // SAFETY: the patched fake device and room for a pointer.
    let hr =
        unsafe { method::<Activate>(device, ACTIVATE_SLOT)(device, iid, 1, null, &raw mut client) };
    assert_eq!(hr, 0);
    client
}

/// Fake tables whose client has `client_method` in `client_slot`.
fn fake_tables(client_slot: usize, client_method: usize) -> FakeTables {
    FakeTables {
        enumerator: table(&[(
            ENUMERATOR_SLOTS[1],
            (fake_default_endpoint as *const ()).addr(),
        )]),
        device: table(&[(ACTIVATE_SLOT, (fake_activate as *const ()).addr())]),
        client: table(&[(client_slot, client_method)]),
    }
}

#[test]
fn a_title_event_reaches_the_host_stream_as_the_host_event() {
    static TABLES: OnceLock<FakeTables> = OnceLock::new();
    let _serial = serial();
    let tables = TABLES.get_or_init(|| fake_tables(STREAM_SLOT, (fake_stream as *const ()).addr()));
    let mut enumerator = Fake {
        table: tables.enumerator.as_ptr(),
    };
    let mut device = Fake {
        table: tables.device.as_ptr(),
    };
    let mut client = Fake {
        table: tables.client.as_ptr(),
    };
    DEVICE.store((&raw mut device).expose_provenance(), Ordering::SeqCst);
    CLIENT.store((&raw mut client).expose_provenance(), Ordering::SeqCst);
    let hooks = &runtime().audio().endpoints;
    let enumerator = (&raw mut enumerator).cast::<c_void>();
    // SAFETY: a fake enumerator with SLOTS entries nothing else calls.
    unsafe { hooks.patch(enumerator, Interface::Enumerator) };
    // SAFETY: as above; a second patch leaves it as it is.
    unsafe { hooks.patch(enumerator, Interface::Enumerator) };
    let client = client_through(enumerator, &IID_ISPATIAL_AUDIO_CLIENT);
    // SAFETY: plain arguments; the title's kind of event.
    let event =
        unsafe { crate::sync::create_event_w(core::ptr::null(), TRUE, FALSE, core::ptr::null()) };
    assert!(!event.is_null());
    let host = runtime()
        .host_ref(event, Kinds::one(ObjectKind::Event))
        .unwrap()
        .raw();
    assert_ne!(host, event, "a title handle stands for the host event");
    let bytes = parameters(event);
    let variant = BlobVariant {
        vt: VT_BLOB,
        reserved: [0; 3],
        size: 40,
        data: bytes.as_ptr(),
    };
    let mut stream = core::ptr::null_mut();
    // SAFETY: the patched fake client and parameters that outlive the call.
    let hr = unsafe {
        method::<Stream>(client, STREAM_SLOT)(
            client,
            &raw const variant,
            &IID_ISPATIAL_AUDIO_CLIENT,
            &raw mut stream,
        )
    };
    assert_eq!(hr, 0);
    assert_eq!(GIVEN.load(Ordering::SeqCst), host.expose_provenance());
    assert_eq!(
        bytes,
        parameters(event),
        "the title's parameters are not written"
    );
    // SAFETY: a title handle of the test's.
    assert_ne!(unsafe { crate::sync::close_handle(event) }, FALSE);
}

#[test]
fn an_audio_client_is_given_the_host_event() {
    static TABLES: OnceLock<FakeTables> = OnceLock::new();
    let _serial = serial();
    let tables =
        TABLES.get_or_init(|| fake_tables(EVENT_SLOT, (fake_set_event as *const ()).addr()));
    let mut enumerator = Fake {
        table: tables.enumerator.as_ptr(),
    };
    let mut device = Fake {
        table: tables.device.as_ptr(),
    };
    let mut client = Fake {
        table: tables.client.as_ptr(),
    };
    DEVICE.store((&raw mut device).expose_provenance(), Ordering::SeqCst);
    CLIENT.store((&raw mut client).expose_provenance(), Ordering::SeqCst);
    let enumerator = (&raw mut enumerator).cast::<c_void>();
    let hooks = &runtime().audio().endpoints;
    // SAFETY: a fake enumerator with SLOTS entries nothing else calls.
    unsafe { hooks.patch(enumerator, Interface::Enumerator) };
    let client = client_through(enumerator, &IID_IAUDIO_CLIENTS[0]);
    // SAFETY: plain arguments.
    let event =
        unsafe { crate::sync::create_event_w(core::ptr::null(), FALSE, FALSE, core::ptr::null()) };
    let host = runtime()
        .host_ref(event, Kinds::one(ObjectKind::Event))
        .unwrap()
        .raw();
    let set_event = method::<SetEvent>(client, EVENT_SLOT);
    // SAFETY: the patched fake client.
    let given = unsafe { set_event(client, event) };
    assert_eq!(given, 0);
    assert_eq!(GIVEN.load(Ordering::SeqCst), host.expose_provenance());
    let other: HANDLE = core::ptr::with_exposed_provenance_mut(0x1234);
    // SAFETY: as above; a value that is no title handle passes as it is.
    let given = unsafe { set_event(client, other) };
    assert_eq!(given, 0);
    assert_eq!(GIVEN.load(Ordering::SeqCst), 0x1234);
    // SAFETY: a title handle of the test's.
    assert_ne!(unsafe { crate::sync::close_handle(event) }, FALSE);
}

#[test]
fn the_hosts_enumerator_still_hands_out_devices_that_activate() {
    use windows_sys::Win32::System::Com::{CLSCTX_ALL, COINIT_MULTITHREADED, CoInitializeEx};
    // SAFETY: joins this thread to the multithreaded apartment.
    let joined = unsafe { CoInitializeEx(core::ptr::null(), COINIT_MULTITHREADED.cast_unsigned()) };
    assert!(joined >= 0, "{joined:#x}");
    let mut enumerator = core::ptr::null_mut();
    // SAFETY: the ids and room for a pointer.
    let hr = unsafe {
        co_create_instance(
            &CLSID_MM_DEVICE_ENUMERATOR,
            core::ptr::null_mut(),
            CLSCTX_ALL,
            &IID_IMM_DEVICE_ENUMERATOR,
            &raw mut enumerator,
        )
    };
    if hr < 0 {
        eprintln!("skipped: no host device enumerator ({hr:#x})");
        return;
    }
    let mut device = core::ptr::null_mut();
    // SAFETY: the patched host enumerator; render, console role.
    let hr = unsafe {
        method::<DefaultEndpoint>(enumerator, ENUMERATOR_SLOTS[1])(
            enumerator,
            0,
            0,
            &raw mut device,
        )
    };
    if hr < 0 {
        eprintln!("skipped: no host audio device ({hr:#x})");
        release(enumerator);
        return;
    }
    let mut client = core::ptr::null_mut();
    let null = core::ptr::null();
    // SAFETY: the patched host device and room for a pointer.
    let hr = unsafe {
        method::<Activate>(device, ACTIVATE_SLOT)(
            device,
            &IID_IAUDIO_CLIENTS[0],
            CLSCTX_ALL,
            null,
            &raw mut client,
        )
    };
    assert!(hr >= 0, "{hr:#x}");
    assert!(runtime().audio().endpoints.tables() >= 3);
    for object in [client, device, enumerator] {
        release(object);
    }
}

/// `IUnknown::Release` of `object`.
fn release(object: *mut c_void) {
    type Release = unsafe extern "system" fn(*mut c_void) -> u32;
    // SAFETY: a live COM object of the test's.
    unsafe { method::<Release>(object, 2)(object) };
}
