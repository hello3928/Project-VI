//! What the D3D12.X object tests share: one test at a time (they share
//! the process's one device and its live object count), the device made
//! as the title makes it, and calls through tables as the title calls.

use std::sync::{Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::ID3D12Device11;
use windows::core::{GUID, Interface};

use crate::xbox::device::{CHECKED_VERSION, create_device};
use crate::xbox::object::{Hresult, S_OK, This, slot};

/// One test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// `IUnknown::QueryInterface` and every create-style call's tail.
pub(crate) type Query = extern "system" fn(This, *const GUID, *mut This) -> Hresult;
/// `AddRef`, `Release` and other calls of `this` that return a count.
pub(crate) type Count = extern "system" fn(This) -> u32;
/// Calls of `this` that return an `HRESULT`.
pub(crate) type Status = extern "system" fn(This) -> Hresult;

/// The lock that keeps other object tests out.
pub(crate) fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The device as `ID3D12Device11` (as Grand Theft Auto VI makes it), or
/// `None` (skip) when no adapter makes one.
pub(crate) fn device_as(iid: &GUID) -> Option<This> {
    let version = CHECKED_VERSION;
    let mut device = core::ptr::null_mut();
    match create_device(core::ptr::null(), &raw const version, iid, &raw mut device) {
        S_OK => Some(device),
        hr => {
            eprintln!("skipped: no device ({hr:#x})");
            None
        }
    }
}

/// The device, as [`device_as`] with `ID3D12Device11`.
pub(crate) fn device() -> Option<This> {
    device_as(&ID3D12Device11::IID)
}

/// Calls `this`'s `Release` `references` times.
pub(crate) fn release(this: This, references: u32) {
    for _ in 0..references {
        // SAFETY: every object's release slot.
        let release = unsafe { slot::<Count>(this, 0x10) };
        release(this);
    }
}

/// Slot `offset / 8` of `this`'s table as `F`.
///
/// Tests pass their own live objects and name each slot's signature; a
/// wrong one fails the test that names it.
pub(crate) fn method<F: Copy>(this: This, offset: usize) -> F {
    // SAFETY: as the function says: a live object of ours, and the slot's
    // signature.
    unsafe { slot::<F>(this, offset) }
}

/// The interface id of `T`.
pub(crate) fn iid<T: Interface>() -> GUID {
    T::IID
}
