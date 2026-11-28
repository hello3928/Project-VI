//! `VirtualAlloc` and `VirtualFree` where they reach console memory.
//!
//! The title commits and frees memory `XMemVirtualAlloc` reserved with
//! the kernel's calls. That memory is placeholders and section views,
//! which the host's calls cannot commit or release, so on an address in
//! console memory's arenas these do it through `vi_memory::console`; on
//! any other address they are the host's calls.

use core::ffi::c_void;
use std::ptr::null_mut;

use vi_memory::{PAGE_SIZE, TitleAddress};
use windows_sys::Win32::Foundation::{ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER};
use windows_sys::Win32::System::Memory::{
    MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, VirtualAlloc, VirtualFree,
};
use windows_sys::core::BOOL;

use super::xmem::virtual_alloc_in;
use super::{TitleMemory, refused};
use crate::boundary::{FALSE, TRUE, fail, guard};
use crate::runtime::runtime;

/// `VirtualAlloc(LPVOID, SIZE_T, DWORD, DWORD)`.
///
/// # Safety
///
/// As the host's `VirtualAlloc`.
pub(crate) unsafe extern "system" fn virtual_alloc(
    address: *mut c_void,
    size: usize,
    kind: u32,
    protect: u32,
) -> *mut c_void {
    guard("VirtualAlloc", null_mut(), || {
        let memory = runtime().memory();
        if address.is_null() || !memory.contains(address as usize) {
            // SAFETY: the title's own arguments, for the host to judge.
            return unsafe { VirtualAlloc(address, size, kind, protect) };
        }
        match virtual_alloc_in(memory, address as usize, size, kind, 0) {
            Ok(at) => at as *mut c_void,
            Err(code) => fail(code, null_mut()),
        }
    })
}

/// `VirtualFree(LPVOID, SIZE_T, DWORD)`.
///
/// # Safety
///
/// As the host's `VirtualFree`.
pub(crate) unsafe extern "system" fn virtual_free(
    address: *mut c_void,
    size: usize,
    kind: u32,
) -> BOOL {
    guard("VirtualFree", FALSE, || {
        let memory = runtime().memory();
        if !memory.contains(address as usize) {
            // SAFETY: the title's own arguments, for the host to judge.
            return unsafe { VirtualFree(address, size, kind) };
        }
        match free_in(memory, address as usize, size, kind) {
            Ok(()) => TRUE,
            Err(code) => fail(code, FALSE),
        }
    })
}

/// [`virtual_free`] on an address in console memory:
///
/// - `MEM_RELEASE` with size 0 releases the reservation starting there;
/// - `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER` (splitting a placeholder)
///   changes nothing, since console memory splits placeholders itself;
/// - `MEM_DECOMMIT` unmaps the pages of the range (with size 0, from the
///   address to the end of its reservation).
pub(super) fn free_in(
    memory: &TitleMemory,
    address: usize,
    size: usize,
    kind: u32,
) -> Result<(), u32> {
    let at = TitleAddress::new(address as u64);
    let result = memory.with(|c| {
        let Some(reservation) = c.reservation(at) else {
            return Ok(Err(ERROR_INVALID_ADDRESS));
        };
        let reservation_end = reservation.at.get() + reservation.len;
        if kind == MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER {
            return Ok(Ok(()));
        }
        if kind == MEM_RELEASE {
            if size != 0 {
                return Ok(Err(ERROR_INVALID_PARAMETER));
            }
            return c.release(at).map(|_| Ok(()));
        }
        if kind != MEM_DECOMMIT {
            return Ok(Err(ERROR_INVALID_PARAMETER));
        }
        let start = at.get() / PAGE_SIZE * PAGE_SIZE;
        let end = match size {
            0 => reservation_end,
            _ => at
                .get()
                .checked_add(size as u64)
                .and_then(|e| e.checked_next_multiple_of(PAGE_SIZE))
                .unwrap_or(u64::MAX),
        };
        if end > reservation_end {
            return Ok(Err(ERROR_INVALID_ADDRESS));
        }
        c.unmap(TitleAddress::new(start), end - start).map(Ok)
    });
    result.map_err(|e| refused("VirtualFree", &e))?
}
