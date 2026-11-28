//! Audio endpoints: the host's WASAPI and spatial audio, with the title's
//! events given to the host as the host's.
//!
//! **The console's contract.** Mixed audio leaves through the platform's
//! endpoint API: `CoCreateInstance(MMDeviceEnumerator)`, a device from
//! it, `IMMDevice::Activate` for `IAudioClient` or `ISpatialAudioClient`,
//! and a stream that signals an event of the title's each time it wants
//! more audio: `ISpatialAudioClient::ActivateSpatialAudioStream` takes it
//! in its activation parameters, `IAudioClient::SetEventHandle` as an
//! argument. Grand Theft Auto VI renders through a spatial audio stream,
//! and its audio thread does nothing until that stream exists.
//!
//! **What we do.** The objects are the host's, but the title's events are
//! title handles ([`crate::handles`]), which the host does not know: it
//! refuses the stream. So `CoCreateInstance` of the device enumerator is
//! ours: it makes the host's and gives it a copy of its method table in
//! which the methods that hand out devices (`EnumAudioEndpoints`,
//! `GetDefaultAudioEndpoint`, `GetDevice`, the collection's `Item`) and a
//! device's `Activate` are ours. Each calls the host's method and gives
//! what it returns the same treatment, down to the two methods that take
//! an event, which pass the host event the title handle stands for. Every
//! other method is the host's own. A table is copied once for each host
//! table it stands in for, at most [`MAX_TABLES`], and lives as long as
//! the audio hardware (the process); past the ceiling an object keeps
//! the host's table, logged.
//!
//! **Unknown.** The stream signals the event while the title keeps its
//! handle open, as the title does for the stream's life; a title that
//! closed it first would leave the host signalling a closed handle, which
//! fails harmlessly.

use core::ffi::c_void;
use std::sync::{Mutex, PoisonError};

use windows_sys::Win32::Foundation::HANDLE;

use crate::com::{Guid, HRESULT};
use crate::objects::{Kinds, ObjectKind};
use crate::runtime::runtime;

/// Slots copied of a host method table: more than any interface here has
/// with the interfaces that extend it (`IAudioClient3`, 21).
pub const SLOTS: usize = 24;

/// The most host method tables stood in for.
pub const MAX_TABLES: usize = 16;

/// `CLSID_MMDeviceEnumerator`.
pub(crate) const CLSID_MM_DEVICE_ENUMERATOR: Guid = guid(
    0xbcde_0395,
    0xe52f,
    0x467c,
    [0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e],
);
/// `IID_IMMDeviceEnumerator`.
pub(crate) const IID_IMM_DEVICE_ENUMERATOR: Guid = guid(
    0xa956_64d2,
    0x9614,
    0x4f35,
    [0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6],
);
/// `IID_ISpatialAudioClient`.
pub(crate) const IID_ISPATIAL_AUDIO_CLIENT: Guid = guid(
    0xbbf8_e066,
    0xaaaa,
    0x49be,
    [0x9a, 0x4d, 0xfd, 0x2a, 0x85, 0x8e, 0xa2, 0x7f],
);
/// `IID_IAudioClient`, `IID_IAudioClient2` and `IID_IAudioClient3`, which
/// share `SetEventHandle`'s slot.
pub(crate) const IID_IAUDIO_CLIENTS: [Guid; 3] = [
    guid(
        0x1cb9_ad4c,
        0xdbfa,
        0x4c32,
        [0xb1, 0x78, 0xc2, 0xf5, 0x68, 0xa7, 0x03, 0xb2],
    ),
    guid(
        0x726c_f147,
        0x72e6,
        0x4b7f,
        [0xb9, 0x6f, 0x76, 0x7d, 0x1d, 0x42, 0x3a, 0xb3],
    ),
    guid(
        0x7ed4_ee07,
        0x8e67,
        0x4cd4,
        [0x8c, 0x1a, 0x2b, 0x7a, 0x59, 0x87, 0xad, 0x42],
    ),
];

const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Guid {
    Guid {
        data1,
        data2,
        data3,
        data4,
    }
}

/// The interfaces whose tables are stood in for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Interface {
    /// `IMMDeviceEnumerator`.
    Enumerator,
    /// `IMMDeviceCollection`.
    Collection,
    /// `IMMDevice`.
    Device,
    /// `ISpatialAudioClient`.
    SpatialClient,
    /// `IAudioClient` and the interfaces that extend it.
    AudioClient,
}

/// `EnumAudioEndpoints`, `GetDefaultAudioEndpoint`, `GetDevice`.
const ENUMERATOR_SLOTS: [usize; 3] = [3, 4, 5];
/// `IMMDeviceCollection::Item`.
const ITEM_SLOT: usize = 4;
/// `IMMDevice::Activate`.
const ACTIVATE_SLOT: usize = 3;
/// `ISpatialAudioClient::ActivateSpatialAudioStream`.
const STREAM_SLOT: usize = 10;
/// `IAudioClient::SetEventHandle`.
const EVENT_SLOT: usize = 13;

/// A copy of a host method table with some slots ours, and the host's
/// methods it stands in for. An object's table pointer is set to
/// `methods`, so our methods find the host's through it.
#[repr(C)]
struct Patched {
    methods: [usize; SLOTS],
    original: [usize; SLOTS],
}

/// The tables stood in for: each host table's address and its copy.
#[derive(Debug, Default)]
pub struct EndpointHooks {
    tables: Mutex<Vec<(usize, Box<PatchedBox>)>>,
}

/// [`Patched`], debug-printable.
struct PatchedBox(Patched);

impl core::fmt::Debug for PatchedBox {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Patched")
    }
}

impl EndpointHooks {
    /// How many host tables are stood in for.
    #[must_use]
    pub fn tables(&self) -> usize {
        self.tables
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Gives host object `object`, an `interface`, our copy of its method
    /// table (made on first sight of the table). Null, and an object that
    /// already has one of ours, are left as they are.
    ///
    /// # Safety
    ///
    /// `object` is null or a live COM object of `interface`, whose method
    /// table has at least [`SLOTS`] readable entries, and which nothing
    /// else is calling yet.
    pub(crate) unsafe fn patch(&self, object: *mut c_void, interface: Interface) {
        if object.is_null() {
            return;
        }
        let at = object.cast::<*const usize>();
        // SAFETY: a COM object starts with its method table's address.
        let table = unsafe { at.read() };
        let mut tables = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
        let ours = |(_, copy): &(usize, Box<PatchedBox>)| copy.0.methods.as_ptr();
        if tables.iter().any(|t| ours(t) == table) {
            return;
        }
        let copy = if let Some(found) = tables.iter().find(|(host, _)| *host == table.addr()) {
            ours(found)
        } else if tables.len() >= MAX_TABLES {
            tracing::warn!(
                ?interface,
                "an audio endpoint object keeps the host's table"
            );
            return;
        } else {
            // SAFETY: the caller promises SLOTS readable entries.
            let original = unsafe { core::ptr::read(table.cast::<[usize; SLOTS]>()) };
            let mut methods = original;
            for (slot, method) in our_methods(interface) {
                methods[slot] = method;
            }
            let copy = Box::new(PatchedBox(Patched { methods, original }));
            let pointer = copy.0.methods.as_ptr();
            tables.push((table.addr(), copy));
            pointer
        };
        // SAFETY: the object's table pointer, which only this thread uses
        // yet; the copy lives as long as `self` and is never moved (boxed).
        unsafe { at.write(copy) };
    }
}

/// Our methods for `interface`'s table, by slot.
fn our_methods(interface: Interface) -> Vec<(usize, usize)> {
    match interface {
        Interface::Enumerator => vec![
            (
                ENUMERATOR_SLOTS[0],
                (enum_audio_endpoints as *const ()).addr(),
            ),
            (
                ENUMERATOR_SLOTS[1],
                (get_default_audio_endpoint as *const ()).addr(),
            ),
            (ENUMERATOR_SLOTS[2], (get_device as *const ()).addr()),
        ],
        Interface::Collection => vec![(ITEM_SLOT, (item as *const ()).addr())],
        Interface::Device => vec![(ACTIVATE_SLOT, (activate as *const ()).addr())],
        Interface::SpatialClient => vec![(
            STREAM_SLOT,
            (activate_spatial_audio_stream as *const ()).addr(),
        )],
        Interface::AudioClient => vec![(EVENT_SLOT, (set_event_handle as *const ()).addr())],
    }
}

/// The host's method in slot `slot` of `this`'s table, one of ours.
///
/// # Safety
///
/// `this` is a live object [`EndpointHooks::patch`] gave a table.
unsafe fn original(this: *mut c_void, slot: usize) -> usize {
    // SAFETY: the object's table is the `methods` of a live `Patched`.
    let table = unsafe { this.cast::<*const Patched>().read() };
    // SAFETY: as above.
    unsafe { (*table).original[slot] }
}

/// The host's method in slot `slot` of `this`'s table, as the function
/// type `F` it has.
///
/// # Safety
///
/// As [`original`]; `F` is the slot's function pointer type.
unsafe fn host_method<F: Copy>(this: *mut c_void, slot: usize) -> F {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: the caller's promise.
    let method = unsafe { original(this, slot) };
    // SAFETY: a function address of the caller's type, of pointer size.
    unsafe { core::mem::transmute_copy(&method) }
}

/// Gives what `out` holds, if `hr` succeeded, our table for `interface`.
///
/// # Safety
///
/// `out` is null or holds null or a new object of `interface`.
unsafe fn patch_out(hr: HRESULT, out: *mut *mut c_void, interface: Interface) {
    if hr < 0 || out.is_null() {
        return;
    }
    // SAFETY: the caller's promise.
    let object = unsafe { out.read() };
    // SAFETY: a new host object only the title holds, not yet used.
    unsafe { runtime().audio().endpoints.patch(object, interface) };
}

/// The host event the title's `event` stands for: a title handle's host
/// event, anything else as it is (logged when it is a stale title handle).
pub(crate) fn host_event(event: HANDLE) -> HANDLE {
    match runtime().host_ref(event, Kinds::one(ObjectKind::Event)) {
        Ok(host) => host.raw(),
        Err(error) => {
            tracing::debug!(%error, "an audio stream's event is not one of the title's events");
            event
        }
    }
}

/// `IMMDeviceEnumerator::EnumAudioEndpoints(flow, mask, collection)`.
unsafe extern "system" fn enum_audio_endpoints(
    this: *mut c_void,
    flow: u32,
    mask: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    type Host = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HRESULT;
    // SAFETY: the slot holds the host's method of this signature.
    let host: Host = unsafe { host_method(this, ENUMERATOR_SLOTS[0]) };
    // SAFETY: the title's arguments, as the host's method takes them.
    let hr = unsafe { host(this, flow, mask, out) };
    // SAFETY: on success `out` holds a new collection.
    unsafe { patch_out(hr, out, Interface::Collection) };
    hr
}

/// `IMMDeviceEnumerator::GetDefaultAudioEndpoint(flow, role, device)`.
unsafe extern "system" fn get_default_audio_endpoint(
    this: *mut c_void,
    flow: u32,
    role: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    type Host = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HRESULT;
    // SAFETY: the slot holds the host's method of this signature.
    let host: Host = unsafe { host_method(this, ENUMERATOR_SLOTS[1]) };
    // SAFETY: the title's arguments, as the host's method takes them.
    let hr = unsafe { host(this, flow, role, out) };
    // SAFETY: on success `out` holds a new device.
    unsafe { patch_out(hr, out, Interface::Device) };
    hr
}

/// `IMMDeviceEnumerator::GetDevice(id, device)`.
unsafe extern "system" fn get_device(
    this: *mut c_void,
    id: *const u16,
    out: *mut *mut c_void,
) -> HRESULT {
    type Host = unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> HRESULT;
    // SAFETY: the slot holds the host's method of this signature.
    let host: Host = unsafe { host_method(this, ENUMERATOR_SLOTS[2]) };
    // SAFETY: the title's arguments, as the host's method takes them.
    let hr = unsafe { host(this, id, out) };
    // SAFETY: on success `out` holds a new device.
    unsafe { patch_out(hr, out, Interface::Device) };
    hr
}

/// `IMMDeviceCollection::Item(index, device)`.
unsafe extern "system" fn item(this: *mut c_void, index: u32, out: *mut *mut c_void) -> HRESULT {
    type Host = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT;
    // SAFETY: the slot holds the host's method of this signature.
    let host: Host = unsafe { host_method(this, ITEM_SLOT) };
    // SAFETY: the title's arguments, as the host's method takes them.
    let hr = unsafe { host(this, index, out) };
    // SAFETY: on success `out` holds a new device.
    unsafe { patch_out(hr, out, Interface::Device) };
    hr
}

/// `IMMDevice::Activate(iid, context, parameters, interface)`.
unsafe extern "system" fn activate(
    this: *mut c_void,
    iid: *const Guid,
    context: u32,
    parameters: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    type Host = unsafe extern "system" fn(
        *mut c_void,
        *const Guid,
        u32,
        *const c_void,
        *mut *mut c_void,
    ) -> HRESULT;
    // SAFETY: the slot holds the host's method of this signature.
    let host: Host = unsafe { host_method(this, ACTIVATE_SLOT) };
    // SAFETY: the title's arguments, as the host's method takes them.
    let hr = unsafe { host(this, iid, context, parameters, out) };
    // SAFETY: the title's interface id, or null.
    let wanted = unsafe { crate::com::read_in(iid) };
    let interface = match wanted {
        Some(id) if id == IID_ISPATIAL_AUDIO_CLIENT => Interface::SpatialClient,
        Some(id) if IID_IAUDIO_CLIENTS.contains(&id) => Interface::AudioClient,
        _ => return hr,
    };
    // SAFETY: on success `out` holds a new object of the interface asked.
    unsafe { patch_out(hr, out, interface) };
    hr
}

/// A `PROPVARIANT` holding a blob (`VT_BLOB`), as the activation
/// parameters come.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlobVariant {
    /// The variant type.
    pub(crate) vt: u16,
    reserved: [u16; 3],
    /// The blob's bytes.
    pub(crate) size: u32,
    /// The blob.
    pub(crate) data: *const u8,
}

const _: () = assert!(size_of::<BlobVariant>() == 24);

/// `VT_BLOB`.
pub(crate) const VT_BLOB: u16 = 0x41;

/// Where `SpatialAudioObjectRenderStreamActivationParams` (and its second
/// form, which adds a field at its end) holds its event.
pub(crate) const EVENT_OFFSET: usize = 24;

/// The largest activation parameters copied (the second form's 48 bytes,
/// with room).
const MAX_PARAMETERS: usize = 64;

/// `ISpatialAudioClient::ActivateSpatialAudioStream(parameters, iid,
/// stream)`: the parameters with the host's event.
unsafe extern "system" fn activate_spatial_audio_stream(
    this: *mut c_void,
    parameters: *const BlobVariant,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    type Host = unsafe extern "system" fn(
        *mut c_void,
        *const BlobVariant,
        *const Guid,
        *mut *mut c_void,
    ) -> HRESULT;
    // SAFETY: the slot holds the host's method of this signature.
    let host: Host = unsafe { host_method(this, STREAM_SLOT) };
    let mut bytes = [0u8; MAX_PARAMETERS];
    // SAFETY: the title's parameters, or null.
    let given = unsafe { crate::com::read_in(parameters) };
    let Some(mut variant) = given.filter(|v| {
        let size = usize::try_from(v.size).unwrap_or(usize::MAX);
        v.vt == VT_BLOB && !v.data.is_null() && (EVENT_OFFSET + 8..=MAX_PARAMETERS).contains(&size)
    }) else {
        // SAFETY: the title's arguments, as the host's method takes them.
        return unsafe { host(this, parameters, iid, out) };
    };
    let size = usize::try_from(variant.size).unwrap_or(0);
    // SAFETY: the title's blob of `size` bytes, checked above.
    unsafe { core::ptr::copy_nonoverlapping(variant.data, bytes.as_mut_ptr(), size) };
    let mut event = [0u8; 8];
    event.copy_from_slice(&bytes[EVENT_OFFSET..EVENT_OFFSET + 8]);
    let event: HANDLE = core::ptr::with_exposed_provenance_mut(usize::from_le_bytes(event));
    if !event.is_null() {
        let host_event = host_event(event).expose_provenance();
        bytes[EVENT_OFFSET..EVENT_OFFSET + 8].copy_from_slice(&host_event.to_le_bytes());
    }
    variant.data = bytes.as_ptr();
    // SAFETY: the title's arguments with our copy of its parameters,
    // which outlives the call (the host copies what it keeps).
    unsafe { host(this, &raw const variant, iid, out) }
}

/// `IAudioClient::SetEventHandle(event)`: the host's event.
unsafe extern "system" fn set_event_handle(this: *mut c_void, event: HANDLE) -> HRESULT {
    type Host = unsafe extern "system" fn(*mut c_void, HANDLE) -> HRESULT;
    // SAFETY: the slot holds the host's method of this signature.
    let host: Host = unsafe { host_method(this, EVENT_SLOT) };
    // SAFETY: the host's event, as the host's method takes it.
    unsafe { host(this, host_event(event)) }
}

/// `CoCreateInstance(class, outer, context, iid, object)`: the host's
/// object; the device enumerator with our table.
///
/// # Safety
///
/// As the host's function: `class` and `iid` readable, `object` writable.
pub(crate) unsafe extern "system" fn co_create_instance(
    class: *const Guid,
    outer: *mut c_void,
    context: u32,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    crate::boundary::guard("CoCreateInstance", crate::com::E_FAIL, || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let hr = unsafe {
            windows_sys::Win32::System::Com::CoCreateInstance(
                class.cast(),
                outer,
                context,
                iid.cast(),
                out,
            )
        };
        // SAFETY: the title's class id, or null.
        let class = unsafe { crate::com::read_in(class) };
        // SAFETY: the title's interface id, or null.
        let iid = unsafe { crate::com::read_in(iid) };
        tracing::debug!(
            class = %class.map_or_else(String::new, |class| class.to_string()),
            iid = %iid.map_or_else(String::new, |iid| iid.to_string()),
            hr,
            "CoCreateInstance"
        );
        if class == Some(CLSID_MM_DEVICE_ENUMERATOR) && iid == Some(IID_IMM_DEVICE_ENUMERATOR) {
            // SAFETY: on success `out` holds a new enumerator.
            unsafe { patch_out(hr, out, Interface::Enumerator) };
        }
        hr
    })
}

#[cfg(test)]
#[path = "endpoint_tests.rs"]
mod tests;
