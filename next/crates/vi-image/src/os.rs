//! Owning wrappers over the Win32 calls the mapper needs: committed memory
//! regions, page protections, a registered function table, a TLS slot and a
//! thread's TLS block. Each type releases what it holds in `Drop`, and each
//! `unsafe` block wraps one system call.
//!
//! Nothing here knows about PE images; `map`, `tls` and `stubs` build on it.

use std::alloc::Layout;
use std::ffi::c_void;
use std::ptr::NonNull;

use std::sync::atomic::{AtomicPtr, Ordering};
use windows_sys::Win32::System::Diagnostics::Debug::{
    FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, RtlAddFunctionTable,
    RtlDeleteFunctionTable,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    VirtualProtect,
};

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, TlsAlloc, TlsFree, TlsGetValue, TlsSetValue,
};

use crate::ImageError;

/// Page size on x64 Windows.
pub(crate) const PAGE_SIZE: usize = 0x1000;
/// Granularity of `VirtualAlloc` reservations.
pub(crate) const ALLOCATION_GRANULARITY: usize = 0x1_0000;
/// Most candidate addresses tried on each side when looking for memory
/// near an image: 8192 granules of 64 KiB, 512 MiB each way.
const MAX_NEAR_PROBES: usize = 8192;
/// `TlsAlloc`'s failure value.
const TLS_OUT_OF_INDEXES: u32 = u32::MAX;

/// Page protections, named for what they allow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Protection {
    NoAccess,
    ReadOnly,
    ReadWrite,
    Execute,
    ExecuteRead,
    ExecuteReadWrite,
}

impl Protection {
    /// The protection a section's `IMAGE_SCN_MEM_*` flags ask for.
    pub(crate) fn of(read: bool, write: bool, execute: bool) -> Self {
        match (execute, write, read) {
            (true, true, _) => Self::ExecuteReadWrite,
            (true, false, true) => Self::ExecuteRead,
            (true, false, false) => Self::Execute,
            (false, true, _) => Self::ReadWrite,
            (false, false, true) => Self::ReadOnly,
            (false, false, false) => Self::NoAccess,
        }
    }

    fn flags(self) -> PAGE_PROTECTION_FLAGS {
        match self {
            Self::NoAccess => PAGE_NOACCESS,
            Self::ReadOnly => PAGE_READONLY,
            Self::ReadWrite => PAGE_READWRITE,
            Self::Execute => PAGE_EXECUTE,
            Self::ExecuteRead => PAGE_EXECUTE_READ,
            Self::ExecuteReadWrite => PAGE_EXECUTE_READWRITE,
        }
    }
}

/// Committed memory owned by this value, released on drop. It starts
/// read-write; [`Region::protect`] seals it, after which only
/// [`Region::write`] may change it.
#[derive(Debug)]
pub(crate) struct Region {
    base: NonNull<u8>,
    len: usize,
    sealed: bool,
}

// SAFETY: a `Region` owns its pages exclusively; process memory may be
// used and released from any thread.
unsafe impl Send for Region {}
// SAFETY: shared references only read the base and length.
unsafe impl Sync for Region {}

impl Region {
    /// Commits `len` read-write bytes exactly at `address`, or `None` when
    /// any of that range is in use.
    pub(crate) fn commit_at(address: usize, len: usize) -> Option<Self> {
        debug_assert!(address.is_multiple_of(ALLOCATION_GRANULARITY));
        let base = Self::commit_raw(address, len)?;
        if base.as_ptr() as usize == address {
            return Some(Self {
                base,
                len,
                sealed: false,
            });
        }
        // A different address means the request was rounded; give it back.
        drop(Self {
            base,
            len,
            sealed: false,
        });
        None
    }

    /// Commits `len` read-write bytes wherever the system chooses.
    pub(crate) fn commit(len: usize) -> Result<Self, ImageError> {
        let base = Self::commit_raw(0, len).ok_or(ImageError::last_os("VirtualAlloc"))?;
        Ok(Self {
            base,
            len,
            sealed: false,
        })
    }

    /// Commits `len` bytes (at most one allocation granule) within 512 MiB
    /// below `low` or above `high`, as close to them as possible, so that
    /// `rel32` reaches across.
    pub(crate) fn commit_near(low: usize, high: usize, len: usize) -> Result<Self, ImageError> {
        assert!(
            len <= ALLOCATION_GRANULARITY,
            "a near region fits one granule"
        );
        let below = low - low % ALLOCATION_GRANULARITY;
        let above = high.next_multiple_of(ALLOCATION_GRANULARITY);
        for step in 0..MAX_NEAR_PROBES {
            let offset = step * ALLOCATION_GRANULARITY;
            let candidates = [
                below.checked_sub(offset + ALLOCATION_GRANULARITY),
                above.checked_add(offset),
            ];
            for address in candidates.into_iter().flatten() {
                if let Some(region) = Self::commit_at(address, len) {
                    return Ok(region);
                }
            }
        }
        Err(ImageError::NoRoomNearImage)
    }

    fn commit_raw(address: usize, len: usize) -> Option<NonNull<u8>> {
        assert!(len > 0, "a region has at least one byte");
        // SAFETY: asks for fresh memory; no existing memory is touched.
        let base = unsafe {
            VirtualAlloc(
                address as *const c_void,
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        NonNull::new(base.cast::<u8>())
    }

    /// The first address.
    pub(crate) fn base(&self) -> usize {
        self.base.as_ptr() as usize
    }

    /// Its size in bytes.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The whole region, while it is still read-write.
    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(!self.sealed, "a sealed region is not writable");
        // SAFETY: the region owns `len` committed read-write bytes, and
        // `&mut self` makes this the only reference to them.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr(), self.len) }
    }

    /// Sets the protection of the pages covering `offset..offset + len`.
    pub(crate) fn protect(
        &mut self,
        offset: usize,
        len: usize,
        protection: Protection,
    ) -> Result<(), ImageError> {
        self.check_range(offset, len);
        self.sealed = true;
        let mut old = 0;
        let start = self.base.as_ptr().wrapping_add(offset);
        // SAFETY: the range lies inside memory this region owns.
        let ok = unsafe { VirtualProtect(start.cast(), len, protection.flags(), &raw mut old) };
        if ok == 0 {
            return Err(ImageError::last_os("VirtualProtect"));
        }
        Ok(())
    }

    /// Writes `bytes` at `offset` in a sealed region: the pages there are
    /// made writable, written, and given `restore` again.
    pub(crate) fn write(
        &mut self,
        offset: usize,
        bytes: &[u8],
        restore: Protection,
    ) -> Result<(), ImageError> {
        self.check_range(offset, bytes.len());
        self.protect(offset, bytes.len(), Protection::ReadWrite)?;
        let target = self.base.as_ptr().wrapping_add(offset);
        // SAFETY: the range is inside the region and now writable; `bytes`
        // is not part of it (`&mut self` excludes that).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), target, bytes.len()) };
        self.protect(offset, bytes.len(), restore)
    }

    /// Makes the processor see code written into the region.
    pub(crate) fn flush_instructions(&self) {
        // SAFETY: no preconditions; the pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: flushes this process's cache for memory it owns.
        unsafe { FlushInstructionCache(process, self.base.as_ptr().cast(), self.len) };
    }

    fn check_range(&self, offset: usize, len: usize) {
        let end = offset.checked_add(len);
        assert!(
            len > 0 && end.is_some_and(|end| end <= self.len),
            "range inside the region"
        );
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: releases the reservation this region made; nothing of
        // ours points into it once its owner is gone.
        let ok = unsafe { VirtualFree(self.base.as_ptr().cast(), 0, MEM_RELEASE) };
        debug_assert!(ok != 0, "VirtualFree of an owned region");
    }
}

/// An exception table registered with `RtlAddFunctionTable`, removed on drop.
#[derive(Debug)]
pub(crate) struct FunctionTable {
    entries: NonNull<IMAGE_RUNTIME_FUNCTION_ENTRY>,
}

// SAFETY: the registration is process-wide and may be removed from any thread.
unsafe impl Send for FunctionTable {}
// SAFETY: shared references do nothing with the pointer.
unsafe impl Sync for FunctionTable {}

impl FunctionTable {
    /// Registers `count` entries at `entries`, whose RVAs are relative to `base`.
    ///
    /// # Safety
    /// `entries` points at `count` valid, sorted entries that stay readable
    /// until this value is dropped.
    pub(crate) unsafe fn register(
        entries: NonNull<IMAGE_RUNTIME_FUNCTION_ENTRY>,
        count: u32,
        base: usize,
    ) -> Result<Self, ImageError> {
        // SAFETY: the caller guarantees the table outlives the registration.
        let ok = unsafe { RtlAddFunctionTable(entries.as_ptr(), count, base as u64) };
        if !ok {
            return Err(ImageError::last_os("RtlAddFunctionTable"));
        }
        Ok(Self { entries })
    }
}

impl Drop for FunctionTable {
    fn drop(&mut self) {
        // SAFETY: removes the registration `register` made.
        let ok = unsafe { RtlDeleteFunctionTable(self.entries.as_ptr()) };
        debug_assert!(ok, "RtlDeleteFunctionTable of a registered table");
    }
}

/// A Win32 TLS slot (`TlsAlloc`), freed on drop.
#[derive(Debug)]
pub(crate) struct TlsSlot {
    index: u32,
}

impl TlsSlot {
    pub(crate) fn allocate() -> Result<Self, ImageError> {
        // SAFETY: no preconditions.
        let index = unsafe { TlsAlloc() };
        if index == TLS_OUT_OF_INDEXES {
            return Err(ImageError::last_os("TlsAlloc"));
        }
        Ok(Self { index })
    }

    pub(crate) fn index(&self) -> u32 {
        self.index
    }

    /// The calling thread's value.
    #[cfg_attr(not(test), expect(dead_code, reason = "read by the thunk tests only"))]
    pub(crate) fn get(&self) -> *mut c_void {
        // SAFETY: `index` is a slot this value owns.
        unsafe { TlsGetValue(self.index) }
    }

    /// Sets the calling thread's value.
    pub(crate) fn set(&self, value: *const c_void) -> Result<(), ImageError> {
        // SAFETY: `index` is a slot this value owns.
        if unsafe { TlsSetValue(self.index, value) } == 0 {
            return Err(ImageError::last_os("TlsSetValue"));
        }
        Ok(())
    }

    /// Sets the value of another running thread, `thread`: the slot's entry
    /// in that thread's TEB is written, as the OS loader fills the slots of
    /// the threads that already run when it loads a DLL. A slot past the
    /// 64 inline ones needs the thread's expansion array, which exists only
    /// once that thread has used one; without it this fails.
    pub(crate) fn set_for(&self, thread: HANDLE, value: *const c_void) -> Result<(), ImageError> {
        let teb = teb_of(thread)?;
        let index = usize::try_from(self.index).map_err(|_| ImageError::last_os("TlsAlloc"))?;
        let entry = if index < INLINE_SLOTS {
            teb.wrapping_add(TEB_TLS_SLOTS / 8 + index)
        } else {
            let pointer = teb.wrapping_add(TEB_TLS_EXPANSION / 8);
            // SAFETY: the TEB of a live thread of this process: its
            // expansion pointer is a readable, aligned word.
            let expansion = unsafe { AtomicPtr::from_ptr(pointer) }.load(Ordering::Acquire);
            if expansion.is_null() {
                return Err(ImageError::Os {
                    call: "TlsExpansionSlots",
                    code: 0,
                });
            }
            expansion
                .cast::<*mut c_void>()
                .wrapping_add(index - INLINE_SLOTS)
        };
        // SAFETY: the slot's entry for that thread: an aligned word of its
        // TEB (or expansion array), which only the slot's owner writes.
        let entry = unsafe { AtomicPtr::from_ptr(entry) };
        entry.store(value.cast_mut(), Ordering::Release);
        Ok(())
    }
}

/// TLS slots held inline in a TEB.
const INLINE_SLOTS: usize = 64;
/// `TEB.TlsSlots` on x64.
const TEB_TLS_SLOTS: usize = 0x1480;
/// `TEB.TlsExpansionSlots` on x64.
const TEB_TLS_EXPANSION: usize = 0x1780;

/// `THREAD_BASIC_INFORMATION`.
#[repr(C)]
struct ThreadBasicInformation {
    exit_status: i32,
    /// The TEB, as words.
    teb: *mut *mut c_void,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

/// The TEB of thread `thread` of this process, as words.
fn teb_of(thread: HANDLE) -> Result<*mut *mut c_void, ImageError> {
    type Query = unsafe extern "system" fn(HANDLE, i32, *mut c_void, u32, *mut u32) -> i32;
    // SAFETY: ntdll is loaded in every process; a NUL-terminated name.
    let ntdll = unsafe { GetModuleHandleA(c"ntdll.dll".as_ptr().cast()) };
    // SAFETY: as above.
    let query = unsafe { GetProcAddress(ntdll, c"NtQueryInformationThread".as_ptr().cast()) };
    let query = query.ok_or(ImageError::last_os("GetProcAddress"))?;
    // SAFETY: the export's documented signature.
    let query =
        unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, Query>(query) };
    let mut info = ThreadBasicInformation {
        exit_status: 0,
        teb: std::ptr::null_mut(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    let size = u32::try_from(size_of::<ThreadBasicInformation>()).unwrap_or(0);
    // SAFETY: `ThreadBasicInformation` (class 0) into a local of its size.
    let status = unsafe {
        query(
            thread,
            0,
            (&raw mut info).cast(),
            size,
            std::ptr::null_mut(),
        )
    };
    if status < 0 || info.teb.is_null() {
        return Err(ImageError::Os {
            call: "NtQueryInformationThread",
            code: status.cast_unsigned(),
        });
    }
    Ok(info.teb)
}

impl Drop for TlsSlot {
    fn drop(&mut self) {
        // SAFETY: frees the slot `allocate` took.
        let ok = unsafe { TlsFree(self.index) };
        debug_assert!(ok != 0, "TlsFree of an owned slot");
    }
}

/// Zeroed heap memory of a given size and alignment, freed on drop.
#[derive(Debug)]
pub(crate) struct AlignedBlock {
    base: NonNull<u8>,
    layout: Layout,
}

// SAFETY: the block is plain heap memory owned by this value.
unsafe impl Send for AlignedBlock {}

impl AlignedBlock {
    /// A zeroed block of `len` bytes (at least 1) aligned to `align`.
    pub(crate) fn zeroed(len: usize, align: usize) -> Result<Self, ImageError> {
        let layout =
            Layout::from_size_align(len.max(1), align).map_err(|_| ImageError::TooMany {
                what: "TLS block size",
                max: isize::MAX.unsigned_abs(),
            })?;
        // SAFETY: `layout` has a non-zero size.
        let base = unsafe { std::alloc::alloc_zeroed(layout) };
        let base = NonNull::new(base).ok_or(ImageError::Os {
            call: "alloc_zeroed",
            code: 0,
        })?;
        Ok(Self { base, layout })
    }

    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.base.as_ptr()
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: the block owns `layout.size()` initialised bytes, and
        // `&mut self` makes this the only reference to them.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr(), self.layout.size()) }
    }
}

impl Drop for AlignedBlock {
    fn drop(&mut self) {
        // SAFETY: frees the allocation `zeroed` made, with its layout.
        unsafe { std::alloc::dealloc(self.base.as_ptr(), self.layout) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_region_at_a_taken_address_is_refused() {
        let first = Region::commit(ALLOCATION_GRANULARITY).unwrap();
        assert!(Region::commit_at(first.base(), ALLOCATION_GRANULARITY).is_none());
    }

    #[test]
    fn a_near_region_is_within_rel32_reach() {
        let anchor = Region::commit(ALLOCATION_GRANULARITY).unwrap();
        let end = anchor.base() + anchor.len();
        let near = Region::commit_near(anchor.base(), end, PAGE_SIZE).unwrap();
        let distance = near.base().abs_diff(anchor.base());
        assert!(distance < 1 << 30, "{distance:#x}");
    }

    #[test]
    fn a_sealed_region_is_written_through_its_protection() {
        let mut region = Region::commit(PAGE_SIZE).unwrap();
        region.bytes_mut()[0] = 1;
        region.protect(0, PAGE_SIZE, Protection::ReadOnly).unwrap();
        region.write(8, &[7, 8], Protection::ReadOnly).unwrap();
        // SAFETY: the page is committed and readable.
        let bytes = unsafe { std::slice::from_raw_parts(region.base() as *const u8, 10) };
        assert_eq!(bytes, [1, 0, 0, 0, 0, 0, 0, 0, 7, 8]);
    }

    #[test]
    fn a_tls_slot_holds_one_value_per_thread() {
        let slot = TlsSlot::allocate().unwrap();
        slot.set(std::ptr::dangling::<c_void>()).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| assert!(slot.get().is_null()));
        });
        assert!(!slot.get().is_null());
        slot.set(std::ptr::null()).unwrap();
    }

    #[test]
    fn an_aligned_block_is_zeroed_and_aligned() {
        let mut block = AlignedBlock::zeroed(100, 64).unwrap();
        assert_eq!(block.as_ptr() as usize % 64, 0);
        assert!(block.bytes_mut().iter().all(|&b| b == 0));
    }

    #[test]
    fn section_flags_choose_the_protection() {
        assert_eq!(Protection::of(true, false, true), Protection::ExecuteRead);
        assert_eq!(Protection::of(true, true, false), Protection::ReadWrite);
        assert_eq!(Protection::of(false, false, false), Protection::NoAccess);
    }
}
