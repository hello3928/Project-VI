//! D3D12.X fences: a 64-bit value that queues and the CPU move forward.
//!
//! **The console's contract.** `ID3D12Device::CreateFence(initial, flags,
//! iid, out)` makes a fence; `GetCompletedValue` reads its value,
//! `Signal` sets it from the CPU, `SetEventOnCompletion` sets an event
//! when it reaches a value. The value sits at 0x10 in the object.
//!
//! **What we do.** A title fence is a host fence (`docs/architecture.md`,
//! "Submission"): queues will signal and wait on it on the GPU. The value
//! at 0x10 mirrors the host fence's whenever we read or set it. The fence
//! holds a reference to its device, so the device outlives it; the last
//! `Release` drops the host fence.
//!
//! **Unknown.** Whether the title reads 0x10 directly rather than calling
//! `GetCompletedValue`: the mirror is kept for that case.
//! `SetEventOnCompletion` takes a title event handle, which is `vi-hle`'s:
//! the device's fence event thread sets it through `vi-hle`
//! (`crate::xbox::fence_watch`). A null event blocks the caller until the
//! fence gets there, at most [`BLOCK_LIMIT_MS`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAGS, ID3D12DeviceChild, ID3D12Fence, ID3D12Fence1, ID3D12Object, ID3D12Pageable,
};
use windows::core::{GUID, Interface};

use crate::os::Event;
use crate::xbox::device::{DeviceRef, answer_device};
use crate::xbox::fence_watch::Mirror;
use crate::xbox::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, E_UNEXPECTED, Hresult, Kind, Object, S_FALSE, S_OK, Table,
    This, guard,
};

/// The longest `SetEventOnCompletion` with a null event blocks.
pub(crate) const BLOCK_LIMIT_MS: u32 = 30_000;

/// What a blocking `SetEventOnCompletion` returns when the fence did not
/// get there in time (`DXGI_ERROR_WAIT_TIMEOUT`).
const WAIT_TIMEOUT: Hresult = i32::from_ne_bytes(0x887A_0027_u32.to_ne_bytes());

/// Every interface a fence answers to.
const FENCE_IIDS: [GUID; 5] = [
    ID3D12Fence::IID,
    ID3D12Fence1::IID,
    ID3D12Pageable::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

/// A fence's body, after the header.
#[repr(C)]
pub(crate) struct FenceBody {
    /// The value, mirrored from the host fence.
    value: AtomicU64,
    flags: u32,
    host: ID3D12Fence,
    /// What keeps `value` up to date, once the fence is boxed.
    mirror: OnceLock<Arc<Mirror>>,
    device: DeviceRef,
}

impl Drop for FenceBody {
    fn drop(&mut self) {
        if let Some(mirror) = self.mirror.get() {
            self.device.gpu().fences().unmirror(mirror);
        }
    }
}

const _: () = assert!(core::mem::offset_of!(Object<FenceBody>, body) == 0x10);

/// The fence at `this`.
fn fence<'a>(this: This) -> &'a FenceBody {
    // SAFETY: called from the fence's own methods, with the live fence
    // the title passes.
    &unsafe { Object::<FenceBody>::get(this) }.body
}

/// `ID3D12Device::CreateFence`.
pub(crate) extern "system" fn create(
    device: This,
    initial: u64,
    flags: u32,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        if device.is_null() {
            return E_INVALIDARG;
        }
        if !object::is(iid, &FENCE_IIDS) {
            return object::answer(Kind::Fence, iid, None, out);
        }
        if out.is_null() {
            return S_FALSE;
        }
        let device = DeviceRef::new(device);
        let host_device = device.host().device();
        // SAFETY: creates a fence on the live host device.
        let made = unsafe {
            host_device.CreateFence::<ID3D12Fence>(initial, D3D12_FENCE_FLAGS(flags.cast_signed()))
        };
        let Ok(host) = made else {
            tracing::warn!(initial, flags, "the host refused a fence");
            return E_OUTOFMEMORY;
        };
        let body = FenceBody {
            value: AtomicU64::new(initial),
            flags,
            host,
            mirror: OnceLock::new(),
            device,
        };
        let made = Object::hand_out(&FUNCTIONS, body);
        start_mirror(fence(made));
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(made) };
        S_OK
    })
}

/// Starts keeping `fence`'s value at 0x10 up to date, which the title
/// reads itself.
fn start_mirror(fence: &FenceBody) {
    // SAFETY: the value is in the boxed object, which stays where it is
    // until the body's drop ends the mirror.
    let mirror = Arc::new(unsafe { Mirror::new(fence.host.clone(), &fence.value) });
    if fence.device.gpu().fences().mirror(&mirror) {
        let _ = fence.mirror.set(mirror);
    } else {
        tracing::warn!("too many fences to mirror; this one moves when its methods are called");
    }
}

/// The host fence of the title fence at `this`, for queues.
///
/// # Safety
/// `this` is a live fence of ours.
pub(crate) unsafe fn host_fence<'a>(this: This) -> &'a ID3D12Fence {
    &fence(this).host
}

extern "system" fn query_interface(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        object::answer(
            Kind::Fence,
            iid,
            object::is(iid, &FENCE_IIDS).then_some(this),
            out,
        )
    })
}

/// `ID3D12DeviceChild::GetDevice`: the device, at any level it answers.
extern "system" fn get_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        answer_device(&fence(this).device, iid, out)
    })
}

/// `SetEventOnCompletion(value, event)`: sets title event `event` once
/// the fence reaches `value`; a null event blocks until then.
extern "system" fn set_event_on_completion(this: This, value: u64, event: usize) -> Hresult {
    guard(E_UNEXPECTED, || {
        let fence = fence(this);
        if event == 0 {
            return block_until(&fence.host, value);
        }
        match fence.device.gpu().fences().add(&fence.host, value, event) {
            Ok(()) => S_OK,
            Err(error) => {
                tracing::warn!(%error, value, "a fence event could not be set up");
                E_OUTOFMEMORY
            }
        }
    })
}

/// Waits, at most [`BLOCK_LIMIT_MS`], for `host` to reach `value`.
fn block_until(host: &ID3D12Fence, value: u64) -> Hresult {
    let Ok(event) = Event::new() else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: asks a live fence to set our live event at `value`.
    if let Err(e) = unsafe { host.SetEventOnCompletion(value, event.handle()) } {
        return e.code().0;
    }
    match event.wait(BLOCK_LIMIT_MS) {
        Ok(true) => S_OK,
        Ok(false) => {
            tracing::warn!(value, "a blocking fence wait ran out");
            WAIT_TIMEOUT
        }
        Err(error) => {
            tracing::warn!(%error, "a blocking fence wait failed");
            E_UNEXPECTED
        }
    }
}

extern "system" fn completed_value(this: This) -> u64 {
    guard(0, || {
        let fence = fence(this);
        // SAFETY: reads a live host fence.
        let value = unsafe { fence.host.GetCompletedValue() };
        fence.value.store(value, Ordering::Release);
        value
    })
}

extern "system" fn signal(this: This, value: u64) -> Hresult {
    guard(E_UNEXPECTED, || {
        let fence = fence(this);
        // SAFETY: sets a live host fence from the CPU.
        match unsafe { fence.host.Signal(value) } {
            Ok(()) => {
                fence.value.store(value, Ordering::Release);
                S_OK
            }
            Err(e) => e.code().0,
        }
    })
}

extern "system" fn creation_flags(this: This) -> u32 {
    guard(0, || fence(this).flags)
}

/// The console's `GetGpuAddress()` (0x60): where the value lives (GPU
/// addresses are CPU addresses), the mirror at 0x10.
extern "system" fn gpu_address(this: This) -> u64 {
    guard(0, || {
        (&raw const fence(this).value).expose_provenance() as u64
    })
}

/// The fence's table: `IUnknown` 0-2, `ID3D12Object` 3-6,
/// `ID3D12DeviceChild` 7, then `ID3D12Fence` 8-10, `ID3D12Fence1` 11 and
/// the console's 12.
static FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Fence as usize }>();
    f[0] = query_interface as *const ();
    f[2] = object::release::<FenceBody> as *const ();
    f[7] = get_device as *const (); // 0x38
    f[8] = completed_value as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};
