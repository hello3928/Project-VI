//! The `xmem.dll` exports. Each is the panic guard around a function of
//! the same name that takes the [`TitleMemory`] it works on, so tests run
//! them on memory of their own.

use core::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::Ordering;

use vi_core::RateLimited;
use vi_memory::console::{Limits, PageNumber, Placement};
use vi_memory::{MemoryError, PAGE_SIZE, TitleAddress};
use windows_sys::Win32::Foundation::{
    ERROR_INVALID_PARAMETER, ERROR_NOACCESS, ERROR_NOT_ENOUGH_MEMORY, ERROR_NOT_SUPPORTED, HANDLE,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_REPLACE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, VirtualQuery,
};
use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use super::heap::HeapRefusal;
use super::{Attributes, TITLE_GPU_OPTIMAL_BYTES, TITLE_STANDARD_BYTES, TitleMemory, refused};
use crate::boundary::{FALSE, TRUE, fail, guard, last_error};
use crate::runtime::runtime;

/// `XMemVirtualAlloc` flags: memory both processors reach. All console
/// memory is.
pub(crate) const GRAPHICS: u64 = 3;

/// `XMemVirtualAlloc` flag: the address fits in 32 bits.
pub(crate) const ADDRESS_32BIT: u64 = 4;

/// Allocation type bit: 2 MiB pages (the host's `MEM_LARGE_PAGES`).
pub(crate) const PAGES_2M: u32 = 0x2000_0000;

/// Allocation type bit, with [`PAGES_2M`]: 64 KiB pages (the host's
/// `MEM_PHYSICAL`).
pub(crate) const PAGES_64K_BIT: u32 = 0x40_0000;

/// A 64 KiB page, as a host size.
const PAGE: usize = 64 << 10;

/// A 2 MiB page.
const LARGE_PAGE: u64 = 2 << 20;

/// The most page numbers or addresses one call may pass: every physical
/// page the title can hold.
pub(crate) const MAX_PAGES_PER_CALL: usize = Limits::CONSOLE.physical_pages;

/// `XMemTransferMemory` kind: title memory to the system.
const TITLE_TO_SYSTEM: u32 = 0;

/// Transfers move whole 2 MiB pages.
const TRANSFER_GRANULE: u64 = 2 << 20;

// Page numbers are read and written in the title's `ULONG_PTR` arrays.
const _: () = assert!(size_of::<PageNumber>() == size_of::<usize>());
const _: () = assert!(align_of::<PageNumber>() == align_of::<usize>());

/// A free of memory that is no allocation.
static BAD_FREE: RateLimited =
    RateLimited::new("XMemFree of an address that is no allocation; ignored");

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the memory's `XMemVirtualAlloc` flags and its tag.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BasicInformation {
    pub(crate) host: MEMORY_BASIC_INFORMATION,
    pub(crate) flags: u64,
    pub(crate) tag_code: u32,
    pub(crate) tag: [u8; 4],
}

/// The working set statistics, in the oldest layout known; newer titles
/// pass other `which` values and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct WorkingSet {
    pub(crate) title_limit: usize,
    pub(crate) title_used: usize,
    pub(crate) tools_limit: usize,
    pub(crate) tools_used: usize,
    pub(crate) stack_used: u32,
    pub(crate) physical_pages: u32,
    pub(crate) gpu_optimal_limit: usize,
    pub(crate) gpu_optimal_used: usize,
    pub(crate) tools_gpu_optimal_limit: usize,
    pub(crate) tools_gpu_optimal_used: usize,
    pub(crate) kernel_pool_used: u32,
    pub(crate) kernel_pool_limit: u32,
}

/// `XMemAlloc(SIZE_T, ULONGLONG)`: the title's hook if it has one, else
/// [`xmem_alloc_default`].
pub(crate) extern "system" fn xmem_alloc(size: usize, attributes: u64) -> *mut c_void {
    guard("XMemAlloc", null_mut(), || {
        alloc(runtime().memory(), size, attributes)
    })
}

/// `XMemFree(PVOID, ULONGLONG)`: the title's hook if it has one, else
/// [`xmem_free_default`].
pub(crate) extern "system" fn xmem_free(address: *mut c_void, attributes: u64) {
    guard("XMemFree", (), || {
        free(runtime().memory(), address, attributes);
    });
}

/// `XMemAllocDefault(SIZE_T, ULONGLONG)`.
pub(crate) extern "system" fn xmem_alloc_default(size: usize, attributes: u64) -> *mut c_void {
    guard("XMemAllocDefault", null_mut(), || {
        to_pointer(alloc_default(runtime().memory(), size, attributes))
    })
}

/// `XMemFreeDefault(PVOID, ULONGLONG)`: frees by address, whatever the
/// attributes say.
pub(crate) extern "system" fn xmem_free_default(address: *mut c_void, _attributes: u64) {
    guard("XMemFreeDefault", (), || {
        free_default(runtime().memory(), address as usize);
    });
}

/// `XMemIsToolsMemAvailable()`: a retail console has no tools memory.
pub(crate) extern "system" fn xmem_is_tools_mem_available() -> BOOL {
    guard("XMemIsToolsMemAvailable", FALSE, || FALSE)
}

/// `XMemAllocatePhysicalPages(ULONG64, PULONG_PTR, PULONG_PTR)`: all or
/// nothing; `count` is the pages wanted, and the pages given after.
///
/// # Safety
///
/// `count` is null or readable and writable; `pages` is null or writable
/// for `*count` page numbers.
pub(crate) unsafe extern "system" fn xmem_allocate_physical_pages(
    _flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    guard("XMemAllocatePhysicalPages", FALSE, || {
        // SAFETY: as the caller promises.
        let result = unsafe { allocate_physical_pages(runtime().memory(), count, pages) };
        to_bool(result)
    })
}

/// `XMemFreePhysicalPages(ULONG_PTR, PULONG_PTR)`: all or nothing.
///
/// # Safety
///
/// `pages` is null or readable for `count` page numbers.
pub(crate) unsafe extern "system" fn xmem_free_physical_pages(
    count: usize,
    pages: *const usize,
) -> BOOL {
    guard("XMemFreePhysicalPages", FALSE, || {
        // SAFETY: as the caller promises.
        let result = unsafe { free_physical_pages(runtime().memory(), count, pages) };
        to_bool(result)
    })
}

/// `XMemMapPhysicalPages(PVOID, ULONG_PTR, PULONG_PTR)`: maps `count`
/// pages at `address` in place of what is there; null `pages` unmaps.
/// Returns `address`, or null.
///
/// # Safety
///
/// `pages` is null or readable for `count` page numbers.
pub(crate) unsafe extern "system" fn xmem_map_physical_pages(
    address: *mut c_void,
    count: usize,
    pages: *const usize,
) -> *mut c_void {
    guard("XMemMapPhysicalPages", null_mut(), || {
        // SAFETY: as the caller promises.
        let result =
            unsafe { map_physical_pages(runtime().memory(), address as usize, count, pages) };
        match result {
            Ok(()) => address,
            Err(code) => fail(code, null_mut()),
        }
    })
}

/// `XMemMapPhysicalPagesScatter(PVOID*, ULONG_PTR, PULONG_PTR)`: one page
/// at each address; null `pages`, or a page number 0, unmaps.
///
/// # Safety
///
/// `addresses` is null or readable for `count` addresses; `pages` is null
/// or readable for `count` page numbers.
pub(crate) unsafe extern "system" fn xmem_map_physical_pages_scatter(
    addresses: *const *mut c_void,
    count: usize,
    pages: *const usize,
) -> BOOL {
    guard("XMemMapPhysicalPagesScatter", FALSE, || {
        // SAFETY: as the caller promises.
        let result = unsafe { map_scatter(runtime().memory(), addresses.cast(), count, pages) };
        to_bool(result)
    })
}

/// `XMemVirtualAlloc(PVOID, SIZE_T, DWORD, ULONG64, DWORD)`: reserves
/// and commits console memory. The protection is not applied: console
/// memory is read-write.
pub(crate) extern "system" fn xmem_virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    _protect: u32,
) -> *mut c_void {
    guard("XMemVirtualAlloc", null_mut(), || {
        to_pointer(virtual_alloc_in(
            runtime().memory(),
            base as usize,
            size,
            kind,
            flags,
        ))
    })
}

/// `XMemVirtualQuery(HANDLE, LPCVOID, XMEM_BASIC_INFORMATION*)`: the
/// host's answer for the calling process (the console has one), and the
/// memory's flags: its reservation's, with [`GRAPHICS`], for committed
/// console memory; none for other memory.
///
/// # Safety
///
/// `out` is null or writable for a [`BasicInformation`].
pub(crate) unsafe extern "system" fn xmem_virtual_query(
    _process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    guard("XMemVirtualQuery", FALSE, || {
        // SAFETY: as the caller promises.
        to_bool(unsafe { virtual_query(runtime().memory(), address, out) })
    })
}

/// `XMemGetWorkingSetStatistics(DWORD, XMEM_WORKING_SET*)`: the title's
/// budget, and as its use this process's private commit plus console
/// memory's sections (which private commit does not count). No tools
/// memory: a retail console.
///
/// # Safety
///
/// `out` is null or writable for a [`WorkingSet`].
pub(crate) unsafe extern "system" fn xmem_get_working_set_statistics(
    _which: u32,
    out: *mut WorkingSet,
) -> BOOL {
    guard("XMemGetWorkingSetStatistics", FALSE, || {
        if out.is_null() {
            return fail(ERROR_NOACCESS, FALSE);
        }
        let statistics = working_set(runtime().memory());
        // SAFETY: checked non-null; the caller promises room.
        unsafe { out.write(statistics) };
        TRUE
    })
}

/// `XMemTransferMemory(DWORD, SIZE_T)`: hands title standard memory, in
/// whole 2 MiB pages, to the system. The other kinds involve tools
/// memory, which a retail console has none of.
pub(crate) extern "system" fn xmem_transfer_memory(kind: u32, size: usize) -> BOOL {
    guard("XMemTransferMemory", FALSE, || {
        to_bool(transfer(runtime().memory(), kind, size))
    })
}

/// A null pointer with the error as the last error, or the address.
fn to_pointer(result: Result<usize, u32>) -> *mut c_void {
    match result {
        Ok(address) => address as *mut c_void,
        Err(code) => fail(code, null_mut()),
    }
}

/// `FALSE` with the error as the last error, or `TRUE`.
fn to_bool(result: Result<(), u32>) -> BOOL {
    match result {
        Ok(()) => TRUE,
        Err(code) => fail(code, FALSE),
    }
}

/// A title address as a host one.
fn host(at: TitleAddress) -> usize {
    usize::try_from(at.get()).unwrap_or(0)
}

/// A host address as a title one.
fn title(address: usize) -> TitleAddress {
    TitleAddress::new(address as u64)
}

/// [`xmem_alloc`].
pub(super) fn alloc(memory: &TitleMemory, size: usize, attributes: u64) -> *mut c_void {
    match memory.hooks() {
        // SAFETY: the title's own allocation routine, called as the console
        // calls it.
        Some(hooks) => unsafe { (hooks.alloc)(size, attributes) },
        None => to_pointer(alloc_default(memory, size, attributes)),
    }
}

/// [`xmem_free`].
pub(super) fn free(memory: &TitleMemory, address: *mut c_void, attributes: u64) {
    match memory.hooks() {
        // SAFETY: the title's own free routine, called as the console
        // calls it.
        Some(hooks) => unsafe { (hooks.free)(address, attributes) },
        None => free_default(memory, address as usize),
    }
}

/// [`xmem_alloc_default`]: CPU heap memory from the host heap, graphics
/// memory from console memory.
pub(super) fn alloc_default(memory: &TitleMemory, size: usize, raw: u64) -> Result<usize, u32> {
    let attributes = Attributes::of(raw);
    let size = size.max(1);
    if attributes.on_heap() {
        let alignment =
            usize::try_from(attributes.alignment).map_err(|_| ERROR_INVALID_PARAMETER)?;
        return memory
            .heap()
            .allocate(size, alignment)
            .map_err(|refusal| match refusal {
                HeapRefusal::BadLayout => ERROR_INVALID_PARAMETER,
                HeapRefusal::Full | HeapRefusal::OutOfMemory => ERROR_NOT_ENOUGH_MEMORY,
            });
    }
    let len = (size as u64)
        .checked_next_multiple_of(PAGE_SIZE)
        .ok_or(ERROR_INVALID_PARAMETER)?;
    let flags = GRAPHICS
        | if attributes.below_4gib {
            ADDRESS_32BIT
        } else {
            0
        };
    memory
        .with(|c| c.allocate(len, attributes.alignment, attributes.placement(), flags))
        .map(host)
        .map_err(|e| refused("XMemAllocDefault", &e))
}

/// [`xmem_free_default`]: by where `address` lies.
pub(super) fn free_default(memory: &TitleMemory, address: usize) {
    if address == 0 {
        return;
    }
    let freed = if memory.contains(address) {
        memory.with(|c| c.release(title(address))).is_ok()
    } else {
        memory.heap().free(address)
    };
    if !freed {
        BAD_FREE.hit();
    }
}

/// [`xmem_allocate_physical_pages`].
///
/// # Safety
///
/// As [`xmem_allocate_physical_pages`].
pub(super) unsafe fn allocate_physical_pages(
    memory: &TitleMemory,
    count: *mut usize,
    pages: *mut usize,
) -> Result<(), u32> {
    if count.is_null() || pages.is_null() {
        return Err(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller's readable count.
    let wanted = unsafe { count.read() };
    let result = if wanted == 0 || wanted > MAX_PAGES_PER_CALL {
        Err(ERROR_INVALID_PARAMETER)
    } else {
        // SAFETY: the caller's room for `wanted` page numbers, which have
        // the layout of `usize` (checked above); bounded by the ceiling.
        let out = unsafe { std::slice::from_raw_parts_mut(pages.cast::<PageNumber>(), wanted) };
        memory
            .with(|c| c.allocate_pages(out))
            .map_err(|e| refused("XMemAllocatePhysicalPages", &e))
    };
    if result.is_err() {
        // SAFETY: the caller's writable count.
        unsafe { count.write(0) };
    }
    result
}

/// [`xmem_free_physical_pages`].
///
/// # Safety
///
/// As [`xmem_free_physical_pages`].
pub(super) unsafe fn free_physical_pages(
    memory: &TitleMemory,
    count: usize,
    pages: *const usize,
) -> Result<(), u32> {
    // SAFETY: as the caller promises.
    let Some(pages) = (unsafe { page_slice(pages, count) })? else {
        return Err(ERROR_INVALID_PARAMETER);
    };
    memory
        .with(|c| c.free_pages(pages))
        .map_err(|e| refused("XMemFreePhysicalPages", &e))
}

/// [`xmem_map_physical_pages`].
///
/// # Safety
///
/// As [`xmem_map_physical_pages`].
pub(super) unsafe fn map_physical_pages(
    memory: &TitleMemory,
    address: usize,
    count: usize,
    pages: *const usize,
) -> Result<(), u32> {
    // SAFETY: as the caller promises.
    let pages = unsafe { page_slice(pages, count) }?;
    let len = (count as u64) * PAGE_SIZE;
    let at = title(address);
    if count == 0 {
        return Ok(());
    }
    memory
        .with(|c| match pages {
            Some(pages) => c.map_pages(at, pages),
            None => c.unmap(at, len),
        })
        .map_err(|e| refused("XMemMapPhysicalPages", &e))
}

/// [`xmem_map_physical_pages_scatter`], with the addresses as integers.
///
/// # Safety
///
/// As [`xmem_map_physical_pages_scatter`].
pub(super) unsafe fn map_scatter(
    memory: &TitleMemory,
    addresses: *const usize,
    count: usize,
    pages: *const usize,
) -> Result<(), u32> {
    if addresses.is_null() || count > MAX_PAGES_PER_CALL {
        return Err(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller's `count` readable addresses; bounded above.
    let addresses = unsafe { std::slice::from_raw_parts(addresses, count) };
    // SAFETY: as the caller promises.
    let pages = unsafe { page_slice(pages, count) }?;
    memory
        .with(|c| {
            let mut index = 0;
            // Each pass handles a run of at least one address.
            while index < count {
                index += scatter_run(c, addresses, pages, index)?;
            }
            Ok(())
        })
        .map_err(|e| refused("XMemMapPhysicalPagesScatter", &e))
}

/// Maps or unmaps the run of consecutive addresses from `index` that
/// all map a page or all unmap; returns its length.
fn scatter_run(
    console: &mut vi_memory::console::ConsoleMemory,
    addresses: &[usize],
    pages: Option<&[PageNumber]>,
    index: usize,
) -> Result<usize, MemoryError> {
    let maps = |i: usize| pages.is_some_and(|p| p[i].get() != 0);
    let first = addresses[index];
    let run = 1
        + (index + 1..addresses.len())
            .zip(1_usize..)
            .take_while(|&(i, k)| {
                maps(i) == maps(index)
                    && first
                        .checked_add(k.saturating_mul(PAGE))
                        .is_some_and(|a| a == addresses[i])
            })
            .count();
    let at = title(first);
    match pages {
        Some(pages) if maps(index) => console.map_pages(at, &pages[index..index + run])?,
        _ => console.unmap(at, run as u64 * PAGE_SIZE)?,
    }
    Ok(run)
}

/// The title's `count` page numbers at `pages`; `None` for null.
///
/// # Safety
///
/// `pages` is null or readable for `count` page numbers that do not
/// change while the slice lives.
unsafe fn page_slice<'a>(
    pages: *const usize,
    count: usize,
) -> Result<Option<&'a [PageNumber]>, u32> {
    if count > MAX_PAGES_PER_CALL {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if pages.is_null() {
        return Ok(None);
    }
    // SAFETY: the caller's readable numbers, which have the layout of
    // `usize` (checked above); bounded by the ceiling.
    Ok(Some(unsafe {
        std::slice::from_raw_parts(pages.cast::<PageNumber>(), count)
    }))
}

/// [`xmem_virtual_alloc`], and `VirtualAlloc` on an address in console
/// memory, with `flags` 0.
pub(super) fn virtual_alloc_in(
    memory: &TitleMemory,
    base: usize,
    size: usize,
    kind: u32,
    flags: u64,
) -> Result<usize, u32> {
    if size == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let size = size as u64;
    let commit = kind & MEM_COMMIT != 0;
    if base == 0 {
        let large = kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M;
        let alignment = if large { LARGE_PAGE } else { PAGE_SIZE };
        let placement = if flags & ADDRESS_32BIT == 0 {
            Placement::Anywhere
        } else {
            Placement::Below4GiB
        };
        let len = size
            .checked_next_multiple_of(alignment)
            .ok_or(ERROR_INVALID_PARAMETER)?;
        let at = memory.with(|c| {
            if commit {
                c.allocate(len, alignment, placement, flags)
            } else {
                c.reserve(None, len, alignment, placement, flags)
            }
        });
        return at.map(host).map_err(|e| refused("XMemVirtualAlloc", &e));
    }
    let start = base as u64 / PAGE_SIZE * PAGE_SIZE;
    let end = (base as u64)
        .checked_add(size)
        .and_then(|e| e.checked_next_multiple_of(PAGE_SIZE))
        .ok_or(ERROR_INVALID_PARAMETER)?;
    let replace = kind & MEM_REPLACE_PLACEHOLDER != 0;
    let at = TitleAddress::new(start);
    memory
        .with(|c| at_address(c, at, end - start, commit, replace, flags))
        .map(|()| host(at))
        .map_err(|e| refused("XMemVirtualAlloc", &e))
}

/// A reservation or commit at `[at, at + len)`: inside a reservation,
/// committing commits and replacing a placeholder (part of one the title
/// split) leaves it as it is; elsewhere in an arena, a new reservation,
/// committed if asked.
fn at_address(
    console: &mut vi_memory::console::ConsoleMemory,
    at: TitleAddress,
    len: u64,
    commit: bool,
    replace: bool,
    flags: u64,
) -> Result<(), MemoryError> {
    let inside = console
        .reservation(at)
        .is_some_and(|r| at.get() + len <= r.at.get() + r.len);
    if inside && commit {
        return console.commit(at, len);
    }
    if inside && replace {
        return Ok(());
    }
    console.reserve(Some(at), len, PAGE_SIZE, Placement::Anywhere, flags)?;
    if commit && let Err(error) = console.commit(at, len) {
        if let Err(again) = console.release(at) {
            tracing::warn!(%again, %at, "releasing a failed reservation failed");
        }
        return Err(error);
    }
    Ok(())
}

/// [`xmem_virtual_query`].
///
/// # Safety
///
/// As [`xmem_virtual_query`].
pub(super) unsafe fn virtual_query(
    memory: &TitleMemory,
    address: *const c_void,
    out: *mut BasicInformation,
) -> Result<(), u32> {
    if out.is_null() {
        return Err(ERROR_NOACCESS);
    }
    // SAFETY: a plain struct of integers and pointers; zero is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: queries an address; `info` is as large as said.
    if unsafe { VirtualQuery(address, &raw mut info, size) } == 0 {
        return Err(last_error());
    }
    let flags = if info.State == MEM_COMMIT {
        console_flags(memory, address as usize)
    } else {
        0
    };
    let answer = BasicInformation {
        host: info,
        flags,
        tag_code: 0,
        tag: [0; 4],
    };
    // SAFETY: checked non-null; the caller promises room.
    unsafe { out.write(answer) };
    Ok(())
}

/// The flags of committed memory at `address`: its reservation's with
/// [`GRAPHICS`] in console memory, none elsewhere.
fn console_flags(memory: &TitleMemory, address: usize) -> u64 {
    if !memory.contains(address) {
        return 0;
    }
    memory
        .with(|c| {
            Ok(c.reservation(title(address))
                .map_or(0, |r| r.flags | GRAPHICS))
        })
        .unwrap_or(0)
}

/// [`xmem_get_working_set_statistics`]'s answer.
pub(super) fn working_set(memory: &TitleMemory) -> WorkingSet {
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS>()).unwrap_or(0),
        ..Default::default()
    };
    // SAFETY: returns a constant pseudo-handle; no preconditions.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: this process, and a structure of the size given; on failure
    // the counters stay zero.
    unsafe { K32GetProcessMemoryInfo(process, &raw mut counters, counters.cb) };
    let stats = memory.stats();
    let budget = TITLE_GPU_OPTIMAL_BYTES + TITLE_STANDARD_BYTES;
    let limit = budget.saturating_sub(stats.transferred);
    let used = (counters.PagefileUsage as u64).saturating_add(stats.console.section_bytes);
    WorkingSet {
        title_limit: usize::try_from(limit).unwrap_or(usize::MAX),
        title_used: usize::try_from(used).unwrap_or(usize::MAX),
        physical_pages: u32::try_from(stats.console.physical_pages).unwrap_or(u32::MAX),
        gpu_optimal_limit: usize::try_from(TITLE_GPU_OPTIMAL_BYTES).unwrap_or(usize::MAX),
        ..WorkingSet::default()
    }
}

/// [`xmem_transfer_memory`].
pub(super) fn transfer(memory: &TitleMemory, kind: u32, size: usize) -> Result<(), u32> {
    tracing::debug!(kind, size, "XMemTransferMemory");
    if kind != TITLE_TO_SYSTEM {
        return Err(ERROR_NOT_SUPPORTED);
    }
    if size == 0 {
        return Ok(());
    }
    let size = (size as u64)
        .checked_next_multiple_of(TRANSFER_GRANULE)
        .ok_or(ERROR_INVALID_PARAMETER)?;
    memory
        .transferred()
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |done| {
            done.checked_add(size)
                .filter(|&t| t <= TITLE_STANDARD_BYTES)
        })
        .map(|_| ())
        .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)
}
