//! The D3D12.X device the title creates, and `d3d12_xs.dll`'s device
//! entry points.
//!
//! **The console's contract.** `D3D12XboxCreateDevice(adapter,
//! parameters, iid, out)` makes the process's one graphics device; its
//! parameters start with the interface version the title was built
//! against. The device is laid out as the title's inlined code expects:
//! the object header, a null constant buffer address at 0x10, and at 0x18
//! a byte that, when non-zero, sends calls the title would inline to the
//! table instead. Its table is the PC device's (in PC order) with the
//! console's methods after. `D3D12ConfigureVirtualMemoryX` is called
//! before any graphics allocation and returns the range GPU addresses
//! fall in.
//!
//! **What we do.** The device object owns the [`HostDevice`]. It lives
//! while the title holds a reference; a second creation while it lives
//! returns it again, and children (fences) hold a reference to it, so it
//! outlives them. GPU addresses are CPU addresses (title memory is shared
//! by both), so the virtual memory range is all of user space. The
//! interface levels answered are those whose layouts the old runtime
//! (`crates/pvi-gpu`) checked against Grand Theft Auto VI: `ID3D12Device`
//! to `ID3D12Device7`, the console's `ID3D12Device8`, and
//! `ID3D12Device11`.
//!
//! **Unknown.** The parameters past the version (ring and scratch sizes)
//! are logged and not used. Feature queries (slot 0x68) are not written
//! yet and fail.

use core::ffi::c_void;
use std::sync::{MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12Device1, ID3D12Device2, ID3D12Device3, ID3D12Device4, ID3D12Device5,
    ID3D12Device6, ID3D12Device7, ID3D12Device11,
};
use windows::core::{GUID, Interface};

use crate::device::{AdapterChoice, HostDevice};
use crate::xbox::gpu::Gpu;
use crate::xbox::object::{
    self, E_INVALIDARG, E_UNEXPECTED, Hresult, Kind, Object, S_FALSE, S_OK, Table, This, guard,
};
use crate::xbox::{
    CONSOLE, descriptor_heap, dxgi, fence, frame, indirect, list, native_pipeline, page_pool,
    pipeline, query, queue, resource,
};

/// What device creation returns when no host device can be made.
const DXGI_ERROR_UNSUPPORTED: Hresult = i32::from_ne_bytes(0x887A_0004_u32.to_ne_bytes());

/// The interface version the layouts were checked against (2.4).
pub const CHECKED_VERSION: u32 = 0x0002_0004;

/// The console's `ID3D12Device8`, whose id differs from the PC's (as the
/// old runtime found it, `crates/pvi-gpu/src/device.rs`).
const CONSOLE_DEVICE8: GUID = GUID::from_u128(0x728f1fa2_ea11_4a9f_9b52_9b42a484d5c9);

/// Every interface the device answers to.
const DEVICE_IIDS: [GUID; 10] = [
    ID3D12Device::IID,
    ID3D12Device1::IID,
    ID3D12Device2::IID,
    ID3D12Device3::IID,
    ID3D12Device4::IID,
    ID3D12Device5::IID,
    ID3D12Device6::IID,
    ID3D12Device7::IID,
    CONSOLE_DEVICE8,
    ID3D12Device11::IID,
];

/// `ID3D12Device`'s id, which the title imports as data.
pub(crate) static DEVICE_IID: GUID = ID3D12Device::IID;

/// The device's body, after the header.
#[repr(C)]
pub(crate) struct DeviceBody {
    /// The GPU address of a null constant buffer; none.
    null_constant_buffer: u64,
    /// Byte 0 non-zero: calls the title would inline come to the table.
    out_of_line: [u32; 16],
    /// The host device.
    pub(crate) host: HostDevice,
    /// What the device's children share on the host; it holds its own
    /// references to the host device's objects.
    pub(crate) gpu: Gpu,
}

const _: () = assert!(core::mem::offset_of!(Object<DeviceBody>, body) == 0x10);
const _: () = assert!(core::mem::offset_of!(DeviceBody, out_of_line) == 0x08);

/// Whether `iid` names the device at a level we answer.
pub(crate) fn is_device(iid: *const GUID) -> bool {
    object::is(iid, &DEVICE_IIDS)
}

/// A reference to the device that a child holds; dropping it releases
/// the reference.
pub(crate) struct DeviceRef(This);

// SAFETY: the device's reference count is atomic and its body is only
// read through `&`; a reference may be taken and dropped on any thread.
unsafe impl Send for DeviceRef {}
// SAFETY: as above.
unsafe impl Sync for DeviceRef {}

impl DeviceRef {
    /// A new reference to the live device at `this`.
    pub(crate) fn new(this: This) -> Self {
        object::add_ref(this);
        Self(this)
    }

    /// The device object.
    pub(crate) fn this(&self) -> This {
        self.0
    }

    /// The host device.
    pub(crate) fn host(&self) -> &HostDevice {
        &self.body().host
    }

    /// The host state the device's children share.
    pub(crate) fn gpu(&self) -> &Gpu {
        &self.body().gpu
    }

    fn body(&self) -> &DeviceBody {
        // SAFETY: this reference keeps the device alive.
        &unsafe { Object::<DeviceBody>::get(self.0) }.body
    }
}

/// `ID3D12DeviceChild::GetDevice` for a child holding `device`: the
/// device, at any level it answers.
pub(crate) fn answer_device(device: &DeviceRef, iid: *const GUID, out: *mut This) -> Hresult {
    object::answer(
        Kind::Device,
        iid,
        is_device(iid).then_some(device.this()),
        out,
    )
}

impl Drop for DeviceRef {
    fn drop(&mut self) {
        release(self.0);
    }
}

/// The live device, if any.
fn device_slot() -> MutexGuard<'static, usize> {
    CONSOLE
        .device
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// A reference to the live device, if there is one.
pub(crate) fn live_device() -> Option<DeviceRef> {
    let slot = device_slot();
    if *slot == 0 {
        return None;
    }
    // A reference taken under the lock: a last release clears the slot
    // under it before the device is freed.
    let this: This = core::ptr::with_exposed_provenance_mut(*slot);
    Some(DeviceRef::new(this))
}

/// Forgets the live device, if any, without destroying it: the next
/// creation makes a new one, and the old one is never freed (its last
/// release finds the slot no longer naming it). True when there was one.
/// For tests, after one failed holding references it never released.
#[cfg(test)]
pub(crate) fn forget_live_device() -> bool {
    core::mem::take(&mut *device_slot()) != 0
}

/// `d3d12_xs!D3D12XboxCreateDevice`.
pub(crate) extern "system" fn create_device(
    _adapter: *const c_void,
    parameters: *const u32,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        if parameters.is_null() || iid.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: the title passes its parameters, which start with the
        // version.
        let version = unsafe { parameters.read_unaligned() };
        if version != CHECKED_VERSION {
            tracing::warn!(
                version = format_args!("{version:#x}"),
                "device layouts were checked against 2.4 only"
            );
        }
        if !is_device(iid) {
            return object::answer(Kind::Device, iid, None, out);
        }
        if out.is_null() {
            return S_FALSE;
        }
        match the_device() {
            Ok(device) => {
                // SAFETY: checked non-null; `the_device` took the reference
                // the title now holds.
                unsafe { out.write(device) };
                S_OK
            }
            Err(error) => {
                tracing::error!(%error, "no host D3D12 device");
                DXGI_ERROR_UNSUPPORTED
            }
        }
    })
}

/// The live device with a new reference, made if there is none. The host
/// device is made outside the lock.
fn the_device() -> crate::Result<This> {
    {
        let slot = device_slot();
        if *slot != 0 {
            let this: This = core::ptr::with_exposed_provenance_mut(*slot);
            object::add_ref(this);
            return Ok(this);
        }
    }
    // Host writes into title memory (file reads) mark the textures over
    // them; a runner that installed its own observer keeps it.
    if vi_hle::runtime()
        .set_write_observer(crate::xbox::title_written)
        .is_err()
    {
        tracing::debug!("a write observer is installed already; textures rely on hashes");
    }
    let host = HostDevice::new(AdapterChoice::Hardware)?;
    let gpu = Gpu::new(&host)?;
    tracing::info!(adapter = host.adapter_name(), "D3D12.X device made");
    let made = Object::hand_out(
        &FUNCTIONS,
        DeviceBody {
            null_constant_buffer: 0,
            out_of_line: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            host,
            gpu,
        },
    );
    let mut slot = device_slot();
    if *slot == 0 {
        *slot = made.expose_provenance();
        return Ok(made);
    }
    // Another thread made one meanwhile: use it, drop ours.
    let theirs: This = core::ptr::with_exposed_provenance_mut(*slot);
    object::add_ref(theirs);
    drop(slot);
    // SAFETY: `made` was never handed to the title.
    unsafe { Object::<DeviceBody>::destroy(made) };
    Ok(theirs)
}

/// `IUnknown::Release` for the device: the last reference destroys it
/// and clears the process's device.
extern "system" fn release(this: This) -> u32 {
    guard(0, || {
        if this.is_null() {
            return 0;
        }
        // SAFETY: the title passes the live device.
        let (left, last) = unsafe { object::drop_ref(this) };
        if last {
            let mut slot = device_slot();
            // A creation may have found it and taken a new reference
            // meanwhile; and a release racing this one may have freed it
            // already, in which case the slot no longer names it.
            // SAFETY: the slot names the device, so it is still allocated
            // (it is cleared under this lock before the device is freed).
            if *slot == this.expose_provenance() && unsafe { object::ref_count(this) } == 0 {
                *slot = 0;
                drop(slot);
                // SAFETY: the last reference is gone and no creation can
                // find the device any more.
                unsafe { Object::<DeviceBody>::destroy(this) };
            }
        }
        left
    })
}

/// `IUnknown::QueryInterface`: the device at any level it answers, or a
/// new DXGI device of it (`IDXGIDevice` and its versions).
extern "system" fn query_interface(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        if object::is(iid, &dxgi::DEVICE_IIDS) && !is_device(iid) {
            return dxgi::answer_device(this, out);
        }
        object::answer(Kind::Device, iid, is_device(iid).then_some(this), out)
    })
}

/// The host state of the device at `this`, for the device's own methods.
///
/// # Safety
/// `this` is the live device (the title calls its methods on it).
pub(crate) unsafe fn gpu_of<'a>(this: This) -> &'a Gpu {
    // SAFETY: promised by the caller.
    &unsafe { Object::<DeviceBody>::get(this) }.body.gpu
}

/// `ID3D12Device::GetNodeCount`: one GPU.
extern "system" fn node_count(_this: This) -> u32 {
    1
}

/// `ID3D12Device::GetDeviceRemovedReason`: the host device's.
extern "system" fn removed_reason(this: This) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes the live device.
        let device = unsafe { Object::<DeviceBody>::get(this) };
        device
            .body
            .host
            .removed_reason()
            .map_or(S_OK, |bits| i32::from_ne_bytes(bits.to_ne_bytes()))
    })
}

/// What `D3D12ConfigureVirtualMemoryX` takes and fills in.
#[repr(C)]
pub(crate) struct VirtualMemory {
    flags: u32,
    /// GPU page table size in 4 MiB pages.
    page_table_pages: u32,
    /// Memory kept across title processes for the frame buffer.
    preserved_bytes: u32,
    /// Out: the range GPU addresses fall in.
    lowest: u64,
    highest: u64,
}

const _: () = assert!(size_of::<VirtualMemory>() == 0x20);

/// `d3d12_xs!D3D12ConfigureVirtualMemoryX`.
pub(crate) extern "system" fn configure_virtual_memory(config: *mut VirtualMemory) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes its configuration or null.
        let Some(config) = (unsafe { config.as_mut() }) else {
            return E_INVALIDARG;
        };
        tracing::info!(
            flags = config.flags,
            page_table_pages = config.page_table_pages,
            preserved_bytes = config.preserved_bytes,
            "graphics virtual memory"
        );
        (config.lowest, config.highest) = user_space();
        S_OK
    })
}

/// The lowest and highest user-space addresses.
fn user_space() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    let mut info = SYSTEM_INFO::default();
    // SAFETY: fills `info`, which outlives the call.
    unsafe { GetSystemInfo(&raw mut info) };
    let address = |p: *mut c_void| u64::try_from(p.addr()).unwrap_or(0);
    (
        address(info.lpMinimumApplicationAddress),
        address(info.lpMaximumApplicationAddress),
    )
}

/// The device's table: `IUnknown` 0-2, `ID3D12Object` 3-6, then the
/// device methods in PC order (slot = offset / 8).
static FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Device as usize }>();
    f[0] = query_interface as *const ();
    f[2] = release as *const ();
    f[7] = node_count as *const (); // 0x38
    f[8] = queue::create as *const (); // 0x40
    f[9] = list::create_allocator as *const (); // 0x48
    f[10] = pipeline::create_graphics as *const (); // 0x50
    f[11] = pipeline::create_compute as *const (); // 0x58
    f[12] = list::create_list as *const (); // 0x60
    f[14] = descriptor_heap::create_heap as *const (); // 0x70
    f[15] = descriptor_heap::increment_size as *const (); // 0x78
    f[16] = pipeline::create_root_signature as *const (); // 0x80
    f[17] = descriptor_heap::create_cbv as *const (); // 0x88
    f[18] = descriptor_heap::create_srv as *const (); // 0x90
    f[19] = descriptor_heap::create_uav as *const (); // 0x98
    f[20] = descriptor_heap::create_rtv as *const (); // 0xa0
    f[21] = descriptor_heap::create_dsv as *const (); // 0xa8
    f[22] = descriptor_heap::create_sampler as *const (); // 0xb0
    f[23] = descriptor_heap::copy as *const (); // 0xb8
    f[24] = descriptor_heap::copy_simple as *const (); // 0xc0
    f[25] = resource::allocation_info as *const (); // 0xc8
    f[26] = resource::custom_heap_properties as *const (); // 0xd0
    f[27] = resource::create_committed as *const (); // 0xd8
    f[28] = resource::create_heap as *const (); // 0xe0
    f[29] = resource::create_placed as *const (); // 0xe8
    f[36] = fence::create as *const (); // 0x120
    f[37] = removed_reason as *const (); // 0x128
    f[39] = query::create as *const (); // 0x138
    f[41] = indirect::create as *const (); // 0x148
    f[48] = queue::create_x as *const (); // 0x180
    f[57] = native_pipeline::create_graphics as *const (); // 0x1c8
    f[61] = descriptor_heap::create_sampler_x as *const (); // 0x1e8
    f[62] = pipeline::create_compute_x as *const (); // 0x1f0
    f[67] = native_pipeline::create_compute as *const (); // 0x218
    f[70] = descriptor_heap::create_placed_srv as *const (); // 0x230
    f[71] = descriptor_heap::create_placed_uav as *const (); // 0x238
    f[73] = list::create_list_x as *const (); // 0x248
    f[74] = page_pool::register as *const (); // 0x250
    f[75] = page_pool::unregister as *const (); // 0x258
    // CreateCommittedResourceX: PC's description plus compression
    // options, which the host has no use for.
    f[76] = resource::create_committed as *const (); // 0x260
    f[78] = frame::set_interval as *const (); // 0x270
    f[79] = frame::schedule as *const (); // 0x278
    f[80] = frame::wait as *const (); // 0x280
    f[81] = frame::statistics as *const (); // 0x288
    f[86] = pipeline::create_stream as *const (); // 0x2b0
    f[108] = resource::allocation_info2 as *const (); // 0x360
    f[127] = resource::create_committed3 as *const (); // 0x3f8
    f[133] = resource::create_at_address as *const (); // 0x428
    Table(f)
};

#[cfg(test)]
#[path = "device_tests.rs"]
mod tests;
