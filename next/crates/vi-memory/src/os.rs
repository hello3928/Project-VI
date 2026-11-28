//! The Win32 memory calls this crate makes, one small function each: the
//! only place in the crate (with `gpu`) that holds `unsafe`. Addresses are
//! plain `usize` here; the types above check alignment, ranges and
//! ownership before calling in, and own every handle, placeholder and view
//! these functions hand out.
//!
//! Placeholders (`VirtualAlloc2` with `MEM_RESERVE_PLACEHOLDER`) are
//! reserved address ranges that a view can replace exactly
//! (`MapViewOfFile3` with `MEM_REPLACE_PLACEHOLDER`) and that a view turns
//! back into when unmapped with `MEM_PRESERVE_PLACEHOLDER`. A placeholder
//! is split by freeing part of it with `MEM_PRESERVE_PLACEHOLDER` and
//! joined with neighbours by freeing their union with
//! `MEM_COALESCE_PLACEHOLDERS`.
//!
//! The fault handler of [`crate::console::gaps`] is registered here too,
//! and unpacks the exception record; deciding is the module's.

use core::ffi::c_void;

use windows_sys::Win32::Foundation::{
    CloseHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOPY, SEC_COMMIT, SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2,
    VirtualFree, VirtualQuery,
};
use windows_sys::Win32::System::Threading::{CreateEventW, GetCurrentProcess, WaitForSingleObject};

use crate::error::{MemoryError, Result};

/// `VirtualFree`'s flag joining adjacent placeholders (winnt.h; not in
/// `windows-sys` under a `VirtualFree` type).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// `WaitForSingleObject`'s timeout result.
const WAIT_TIMEOUT: u32 = 0x102;

/// The pseudo-handle of this process.
fn current_process() -> HANDLE {
    // SAFETY: returns a constant pseudo-handle; no preconditions.
    unsafe { GetCurrentProcess() }
}

/// A pagefile-backed section of `size` bytes, its pages committed at once
/// (`commit`) or when a view commits them.
pub(crate) fn create_section(size: u64, commit: bool) -> Result<HANDLE> {
    let high = u32::try_from(size >> 32).map_err(|_| MemoryError::BadSize {
        what: "section size",
        value: size,
        ceiling: u64::MAX,
    })?;
    let low = u32::try_from(size & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    let kind = if commit { SEC_COMMIT } else { SEC_RESERVE };
    // SAFETY: an anonymous section with no name and default security; no
    // pointer arguments other than nulls.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            core::ptr::null(),
            PAGE_READWRITE | kind,
            high,
            low,
            core::ptr::null(),
        )
    };
    if handle.is_null() {
        Err(MemoryError::last_os("CreateFileMappingW"))
    } else {
        Ok(handle)
    }
}

/// Closes a handle this crate owns; failures are logged (a handle that
/// will not close cannot be recovered).
pub(crate) fn close_handle(handle: HANDLE) {
    // SAFETY: the caller owns `handle` and gives it up here.
    if unsafe { CloseHandle(handle) } == 0 {
        tracing::warn!(error = %MemoryError::last_os("CloseHandle"), "closing a handle failed");
    }
}

/// Reserves `len` bytes as one placeholder, at `at` when given.
pub(crate) fn reserve_placeholder(at: Option<usize>, len: usize) -> Result<usize> {
    let want = at.unwrap_or(0) as *const c_void;
    // SAFETY: reserves address space only; `want` is a hint the system
    // checks, null meaning anywhere.
    let got = unsafe {
        VirtualAlloc2(
            current_process(),
            want,
            len,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            core::ptr::null_mut(),
            0,
        )
    };
    if got.is_null() {
        return Err(MemoryError::last_os("VirtualAlloc2"));
    }
    Ok(got as usize)
}

/// Reserves `len` bytes as one placeholder lying in `[lowest, highest]`
/// (`highest` is the last byte allowed, one below a 64 KiB boundary).
pub(crate) fn reserve_placeholder_within(
    lowest: usize,
    highest: usize,
    len: usize,
) -> Result<usize> {
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: reserves address space only; the one extended parameter
    // points at `requirements`, which outlives the call.
    let got = unsafe {
        VirtualAlloc2(
            current_process(),
            core::ptr::null(),
            len,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            &raw mut parameter,
            1,
        )
    };
    if got.is_null() {
        return Err(MemoryError::last_os("VirtualAlloc2(within)"));
    }
    Ok(got as usize)
}

/// Splits the placeholder holding `[at, at + len)` so that range is a
/// placeholder of its own.
pub(crate) fn split_placeholder(at: usize, len: usize) -> Result<()> {
    // SAFETY: acts only on a placeholder this crate reserved; the caller
    // has checked `[at, at + len)` lies inside one.
    let ok = unsafe {
        VirtualFree(
            at as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    };
    if ok == 0 {
        return Err(MemoryError::last_os("VirtualFree(split)"));
    }
    Ok(())
}

/// Joins the adjacent placeholders exactly covering `[at, at + len)`.
pub(crate) fn coalesce_placeholders(at: usize, len: usize) -> Result<()> {
    // SAFETY: acts only on placeholders this crate reserved; the caller
    // passes the exact union of adjacent ones.
    let ok = unsafe {
        VirtualFree(
            at as *mut c_void,
            len,
            MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
        )
    };
    if ok == 0 {
        return Err(MemoryError::last_os("VirtualFree(coalesce)"));
    }
    Ok(())
}

/// Releases the placeholder starting at `at`.
pub(crate) fn release_placeholder(at: usize) -> Result<()> {
    // SAFETY: the caller owns the placeholder at `at` and gives it up.
    let ok = unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
    if ok == 0 {
        return Err(MemoryError::last_os("VirtualFree(release)"));
    }
    Ok(())
}

/// Maps `len` bytes of `section` from `offset` at `at`, replacing the
/// placeholder that is exactly `[at, at + len)`.
pub(crate) fn map_view(section: HANDLE, at: usize, offset: u64, len: usize) -> Result<()> {
    // SAFETY: `section` is a live section handle; `[at, at + len)` is a
    // placeholder the caller owns, which the view replaces.
    let view = unsafe {
        MapViewOfFile3(
            section,
            current_process(),
            at as *const c_void,
            offset,
            len,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            core::ptr::null_mut(),
            0,
        )
    };
    if view.Value as usize != at {
        return Err(MemoryError::last_os("MapViewOfFile3"));
    }
    Ok(())
}

/// Maps `len` bytes of `section` from `offset` (a multiple of 64 KiB)
/// wherever the system finds room, and returns the view's address. The
/// caller owns the view and unmaps it with [`unmap_view`].
pub(crate) fn map_view_anywhere(section: HANDLE, offset: u64, len: usize) -> Result<usize> {
    // SAFETY: `section` is a live section handle; with no base address and
    // no placeholder flags the system picks free address space, so no
    // memory anyone owns is replaced.
    let view = unsafe {
        MapViewOfFile3(
            section,
            current_process(),
            core::ptr::null(),
            offset,
            len,
            0,
            PAGE_READWRITE,
            core::ptr::null_mut(),
            0,
        )
    };
    if view.Value.is_null() {
        return Err(MemoryError::last_os("MapViewOfFile3(anywhere)"));
    }
    Ok(view.Value as usize)
}

/// Unmaps the view at `at`, back to a placeholder (`preserve`) or freeing
/// its range.
pub(crate) fn unmap_view(at: usize, preserve: bool) -> Result<()> {
    let flags = if preserve {
        MEM_PRESERVE_PLACEHOLDER
    } else {
        0
    };
    let view = MEMORY_MAPPED_VIEW_ADDRESS {
        Value: at as *mut c_void,
    };
    // SAFETY: `at` is the base of a view this crate mapped and owns.
    let ok = unsafe { UnmapViewOfFile2(current_process(), view, flags) };
    if ok == 0 {
        return Err(MemoryError::last_os("UnmapViewOfFile2"));
    }
    Ok(())
}

/// Commits the section pages a view at `[at, at + len)` shows.
pub(crate) fn commit(at: usize, len: usize) -> Result<()> {
    // SAFETY: `[at, at + len)` is a view of a reserved section that the
    // caller owns; committing changes no mapping.
    let got = unsafe { VirtualAlloc(at as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) };
    if got.is_null() {
        return Err(MemoryError::last_os("VirtualAlloc(commit)"));
    }
    Ok(())
}

/// Copies `src` to the mapped memory at `at`.
///
/// # Safety
/// `[at, at + src.len())` is mapped read-write and is not Rust-owned
/// memory that `src` could overlap.
pub(crate) unsafe fn copy_in(at: usize, src: &[u8]) {
    // SAFETY: the caller guarantees the destination is mapped, writable
    // and disjoint from `src`.
    unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), at as *mut u8, src.len()) };
}

/// Copies the mapped memory at `at` into `dst`.
///
/// # Safety
/// `[at, at + dst.len())` is mapped readable and disjoint from `dst`.
pub(crate) unsafe fn copy_out(at: usize, dst: &mut [u8]) {
    // SAFETY: the caller guarantees the source is mapped, readable and
    // disjoint from `dst`.
    unsafe { core::ptr::copy_nonoverlapping(at as *const u8, dst.as_mut_ptr(), dst.len()) };
}

/// Sets `len` bytes of mapped memory at `at` to `byte`.
///
/// # Safety
/// `[at, at + len)` is mapped read-write.
pub(crate) unsafe fn fill(at: usize, len: usize, byte: u8) {
    // SAFETY: the caller guarantees the range is mapped and writable.
    unsafe { core::ptr::write_bytes(at as *mut u8, byte, len) };
}

/// An auto-reset event, unsignalled.
pub(crate) fn create_event() -> Result<HANDLE> {
    // SAFETY: an unnamed event with default security.
    let handle = unsafe { CreateEventW(core::ptr::null(), 0, 0, core::ptr::null()) };
    if handle.is_null() {
        return Err(MemoryError::last_os("CreateEventW"));
    }
    Ok(handle)
}

/// `EXCEPTION_CONTINUE_SEARCH`.
const CONTINUE_SEARCH: i32 = 0;
/// `EXCEPTION_CONTINUE_EXECUTION`.
const CONTINUE_EXECUTION: i32 = -1;

/// Registers [`on_fault`] as the first vectored exception handler and
/// returns its registration, for [`remove_fault_handler`].
pub(crate) fn add_fault_handler() -> Result<usize> {
    // SAFETY: registers a handler that reads only the record it is given
    // and the gap table (atomics), and asks the system about one address.
    let handle = unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
    if handle.is_null() {
        return Err(MemoryError::last_os("AddVectoredExceptionHandler"));
    }
    Ok(handle as usize)
}

/// Removes the handler [`add_fault_handler`] registered.
pub(crate) fn remove_fault_handler(handle: usize) {
    // SAFETY: `handle` is a registration `add_fault_handler` made, removed
    // once.
    let removed = unsafe { RemoveVectoredExceptionHandler(handle as *mut c_void) };
    if removed == 0 {
        tracing::warn!("removing the console memory fault handler failed");
    }
}

/// The vectored handler: an access violation reading or writing an
/// address goes to [`crate::console::gaps::should_retry`], which says
/// whether the instruction runs again; everything else goes on.
unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes valid exception pointers to the handler.
    let pointers = unsafe { &*info };
    // SAFETY: as above; the record lives while the handler runs.
    let record = unsafe { &*pointers.ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
        return CONTINUE_SEARCH;
    }
    let write = match record.ExceptionInformation[0] {
        0 => false,
        1 => true,
        // An execute fault: console memory is never executable.
        _ => return CONTINUE_SEARCH,
    };
    let address = record.ExceptionInformation[1] as u64;
    if crate::console::gaps::should_retry(address, write) {
        CONTINUE_EXECUTION
    } else {
        CONTINUE_SEARCH
    }
}

/// Whether the page holding `at` is committed now and allows the access
/// (a write when `write`).
pub(crate) fn accessible(at: usize, write: bool) -> bool {
    // SAFETY: all zeroes is a valid MEMORY_BASIC_INFORMATION.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
    let size = core::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: queries one address of this process into a local buffer of
    // the size passed.
    let got = unsafe { VirtualQuery(at as *const c_void, &raw mut info, size) };
    if got == 0 || info.State != MEM_COMMIT || info.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
        return false;
    }
    let writable =
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    let readable = writable | PAGE_READONLY | PAGE_EXECUTE_READ;
    info.Protect & if write { writable } else { readable } != 0
}

/// Waits up to `ms` for `event`: true when signalled, false on timeout.
pub(crate) fn wait_event(event: HANDLE, ms: u32) -> Result<bool> {
    // SAFETY: `event` is a live event handle the caller owns.
    let got = unsafe { WaitForSingleObject(event, ms) };
    match got {
        WAIT_OBJECT_0 => Ok(true),
        WAIT_TIMEOUT => Ok(false),
        _ => Err(MemoryError::last_os("WaitForSingleObject")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = 64 << 10;

    /// Why each physical page a title maps is a view of its own
    /// (`crate::console`): Windows joins placeholders, never views, and a
    /// view is never replaced in place, so pages mapped side by side as
    /// views become one view (or show another page) only by going back
    /// to placeholders first, and they show nothing in between.
    #[test]
    fn views_side_by_side_are_never_joined_or_replaced_in_place() {
        let section = create_section(2 * PAGE as u64, true).unwrap();
        let at = reserve_placeholder(None, 2 * PAGE).unwrap();
        split_placeholder(at, PAGE).unwrap();
        map_view(section, at, 0, PAGE).unwrap();
        map_view(section, at + PAGE, PAGE as u64, PAGE).unwrap();
        assert!(coalesce_placeholders(at, 2 * PAGE).is_err(), "views");
        assert!(map_view(section, at, PAGE as u64, PAGE).is_err(), "a view");
        assert!(accessible(at, true) && accessible(at + PAGE, true));
        unmap_view(at, true).unwrap();
        assert!(!accessible(at, false), "a placeholder shows nothing");
        unmap_view(at + PAGE, true).unwrap();
        coalesce_placeholders(at, 2 * PAGE).unwrap();
        map_view(section, at, 0, 2 * PAGE).unwrap();
        assert!(accessible(at + PAGE, true), "one view of both pages");
        unmap_view(at, false).unwrap();
        close_handle(section);
    }
}
