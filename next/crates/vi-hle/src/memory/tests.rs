//! Console memory through the exports: the functions behind them on memory
//! of each test's own (whose counts must return to zero), and the extern
//! functions themselves, as the title calls them, on the process's.

use core::ffi::c_void;
use std::sync::atomic::AtomicUsize;

use vi_memory::console::Limits;
use windows_sys::Win32::Foundation::{ERROR_INVALID_ADDRESS, ERROR_NOACCESS};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
    MEM_RESERVE,
};

use super::kernel::free_in;
use super::xmem::{
    ADDRESS_32BIT, BasicInformation, GRAPHICS, PAGES_2M, PAGES_64K_BIT, WorkingSet, alloc,
    alloc_default, allocate_physical_pages, free, free_default, free_physical_pages,
    map_physical_pages, map_scatter, transfer, virtual_alloc_in, virtual_query, working_set,
};
use super::*;
use crate::boundary::{FALSE, TRUE, last_error};
use crate::registry::{Class, Resolution, Symbol, resolve};

const PAGE: usize = 64 << 10;

/// The memory type field of a graphics `XMemAlloc` type.
const GRAPHICS_TYPE: u64 = 1 << 29;

fn memory() -> TitleMemory {
    TitleMemory::new(Limits {
        high_bytes: 256 << 20,
        low_bytes: 64 << 20,
        physical_pages: 16,
        views: 64,
    })
}

fn assert_empty(memory: &TitleMemory) {
    let stats = memory.stats();
    let console = stats.console;
    assert_eq!(
        (console.sections, console.views, console.reservations),
        (0, 0, 0),
        "{stats:?}"
    );
    assert_eq!((console.physical_pages, stats.heap_blocks), (0, 0));
}

/// Reserves `pages` pages of 64 KiB for physical pages, as titles do.
fn reserve(memory: &TitleMemory, pages: usize) -> usize {
    let kind = MEM_RESERVE | PAGES_2M | PAGES_64K_BIT;
    virtual_alloc_in(memory, 0, pages * PAGE, kind, 0).unwrap()
}

fn allocate(memory: &TitleMemory, count: usize) -> Vec<usize> {
    let mut pages = vec![0; count];
    let mut given = count;
    // SAFETY: our own count and room for `count` numbers.
    unsafe { allocate_physical_pages(memory, &raw mut given, pages.as_mut_ptr()) }.unwrap();
    assert_eq!(given, count);
    pages
}

/// Writes `value` at `address`, which is mapped read-write.
fn poke(address: usize, value: u8) {
    // SAFETY: the tests pass only addresses console memory mapped.
    unsafe { (address as *mut u8).write(value) };
}

fn peek(address: usize) -> u8 {
    // SAFETY: as in `poke`.
    unsafe { (address as *const u8).read() }
}

fn release(memory: &TitleMemory, address: usize) {
    free_in(memory, address, 0, MEM_RELEASE).unwrap();
}

#[test]
fn attributes_give_alignment_type_and_address_width() {
    let attributes = Attributes::of(0xc << 24 | GRAPHICS_TYPE | 1 << 33);
    assert_eq!(attributes.alignment, 4096);
    assert_eq!(attributes.memory_type, 1);
    assert!(attributes.below_4gib && !attributes.on_heap());
    let heap = Attributes::of(0);
    assert_eq!(heap.alignment, 16, "at least 16");
    assert!(heap.on_heap());
}

#[test]
fn graphics_allocations_are_console_memory_and_free_by_address() {
    let memory = memory();
    let at = alloc_default(&memory, 100, 0x10 << 24 | GRAPHICS_TYPE).unwrap();
    assert_eq!(at % PAGE, 0);
    assert!(memory.contains(at));
    poke(at + 99, 5);
    assert_eq!(peek(at + 99), 5);
    let stats = memory.stats().console;
    assert_eq!((stats.sections, stats.section_bytes), (1, PAGE as u64));
    let low = alloc_default(&memory, 4096, 1 << 33).unwrap();
    assert!(low < 1 << 32, "{low:#x}");
    free_default(&memory, at);
    free_default(&memory, low);
    assert_empty(&memory);
}

#[test]
fn heap_allocations_are_host_heap_blocks() {
    let memory = memory();
    for (field, alignment) in [(0, 16), (0xc, 4096), (0x10, PAGE)] {
        let at = alloc_default(&memory, 100, field << 24).unwrap();
        assert_eq!(at % alignment, 0, "field {field:#x}");
        assert!(!memory.contains(at));
        poke(at + 99, 1);
        free_default(&memory, at);
    }
    free_default(&memory, 0);
    free_default(&memory, 16);
    assert_empty(&memory);
}

/// Counts calls to the test's allocation hooks.
static HOOKED: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn hooked_alloc(_size: usize, _attributes: u64) -> *mut c_void {
    HOOKED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    std::ptr::without_provenance_mut(0x1234_0000)
}

unsafe extern "system" fn hooked_free(_address: *mut c_void, _attributes: u64) {
    HOOKED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

#[test]
fn the_titles_hooks_take_xmem_alloc_and_free_once_installed() {
    let memory = memory();
    let at = alloc(&memory, 64, 0);
    assert!(!at.is_null());
    free(&memory, at, 0);
    assert_empty(&memory);
    let hooks = AllocationHooks {
        alloc: hooked_alloc,
        free: hooked_free,
    };
    memory.set_allocation_hooks(hooks).unwrap();
    assert!(memory.set_allocation_hooks(hooks).is_err());
    assert_eq!(alloc(&memory, 64, 0) as usize, 0x1234_0000);
    free(&memory, std::ptr::null_mut(), 0);
    assert_eq!(HOOKED.load(std::sync::atomic::Ordering::SeqCst), 2);
    assert_empty(&memory);
}

/// Counts calls to the hook table test's routines.
static TABLE_HOOKED: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn table_alloc(_size: usize, _attributes: u64) -> *mut c_void {
    TABLE_HOOKED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    std::ptr::without_provenance_mut(0x1234_0000)
}

unsafe extern "system" fn table_free(_address: *mut c_void, _attributes: u64) {
    TABLE_HOOKED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

#[test]
fn a_hook_table_is_read_at_each_call_once_both_routines_are_set() {
    let memory = memory();
    let table = [AtomicUsize::new(0), AtomicUsize::new(0)];
    // SAFETY: our table, which outlives its installation below.
    let hooks = unsafe { HookTable::new(table.as_ptr() as usize) };
    memory.set_allocation_hook_table(hooks).unwrap();
    assert!(memory.set_allocation_hook_table(hooks).is_err());

    let at = alloc(&memory, 64, 0);
    assert_ne!(
        at as usize, 0x1234_0000,
        "an empty table: the system allocator"
    );
    free(&memory, at, 0);
    let routines = [
        table_alloc as AllocRoutine as usize,
        table_free as FreeRoutine as usize,
    ];
    for (slot, routine) in table.iter().zip(routines) {
        slot.store(routine, std::sync::atomic::Ordering::SeqCst);
    }
    assert_eq!(alloc(&memory, 64, 0) as usize, 0x1234_0000);
    free(&memory, std::ptr::null_mut(), 0);
    assert_eq!(TABLE_HOOKED.load(std::sync::atomic::Ordering::SeqCst), 2);
    memory.clear_allocation_hook_table();
    let at = alloc(&memory, 64, 0);
    assert_ne!(at as usize, 0x1234_0000);
    free(&memory, at, 0);
    assert_empty(&memory);
}

#[test]
fn physical_pages_map_alias_unmap_and_free() {
    let memory = memory();
    let pages = allocate(&memory, 3);
    let (a, b) = (reserve(&memory, 3), reserve(&memory, 2));
    // SAFETY: our own page numbers.
    unsafe { map_physical_pages(&memory, a, 3, pages.as_ptr()) }.unwrap();
    // SAFETY: as above.
    unsafe { map_physical_pages(&memory, b + PAGE, 1, pages[2..].as_ptr()) }.unwrap();
    poke(a + 2 * PAGE + 7, 42);
    assert_eq!(peek(b + PAGE + 7), 42, "one page at two addresses");
    // SAFETY: null pages unmap.
    unsafe { map_physical_pages(&memory, a + PAGE, 1, std::ptr::null()) }.unwrap();
    assert_eq!(memory.stats().console.views, 3);
    assert_eq!(peek(a + 2 * PAGE + 7), 42);
    // SAFETY: our own page numbers.
    unsafe { free_physical_pages(&memory, 3, pages.as_ptr()) }.unwrap();
    assert_eq!(peek(b + PAGE + 7), 42, "mapped pages stay readable");
    release(&memory, a);
    release(&memory, b);
    assert_empty(&memory);
}

#[test]
fn console_memory_is_inspected_once_made_and_shows_where_pages_lie() {
    let memory = memory();
    assert!(memory.inspect(|_| ()).is_none(), "not made yet");
    let pages = allocate(&memory, 2);
    let at = reserve(&memory, 2);
    // SAFETY: our own page numbers.
    unsafe { map_physical_pages(&memory, at, 2, pages.as_ptr()) }.unwrap();
    let mut runs = [vi_memory::console::SectionRun {
        at: vi_memory::TitleAddress::new(0),
        len: 0,
        section: vi_memory::SectionId::from_raw(1).unwrap(),
        offset: vi_memory::SectionOffset::new(0),
    }; 2];
    let start = vi_memory::TitleAddress::new(at as u64);
    let found = memory.inspect(|c| c.runs(start, 2 * PAGE as u64, &mut runs));
    assert_eq!(found, Some(Ok(1)), "pages in allocation order: one run");
    // SAFETY: our own page numbers.
    unsafe { free_physical_pages(&memory, 2, pages.as_ptr()) }.unwrap();
    release(&memory, at);
    assert_empty(&memory);
}

#[test]
fn the_page_writer_writes_the_titles_page_numbers_mapped_or_not() {
    let memory = memory();
    let writer = memory.page_writer();
    assert!(
        writer.write(&[0x10_0000], 0, &[1]).is_err(),
        "no console memory yet"
    );
    let pages = allocate(&memory, 3);
    let numbers: Vec<u64> = pages.iter().map(|&p| p as u64).collect();
    // Two of the pages mapped, in reverse order; the third not at all.
    let at = reserve(&memory, 2);
    let reversed = [pages[1], pages[0]];
    // SAFETY: our own page numbers.
    unsafe { map_physical_pages(&memory, at, 2, reversed.as_ptr()) }.unwrap();
    let data: Vec<u8> = (0..2 * PAGE + 10)
        .map(|i| u8::try_from(i % 253).unwrap() + 1)
        .collect();
    writer.write(&numbers, 5, &data).unwrap();
    assert_eq!(peek(at + PAGE + 5), data[0], "page 0 is mapped second");
    assert_eq!(
        peek(at + PAGE - 1),
        data[2 * PAGE - 6],
        "page 1's last byte"
    );
    assert_eq!(peek(at + PAGE + 4), 0, "before the offset");
    // The third page, mapped now, holds the tail.
    let tail = reserve(&memory, 1);
    // SAFETY: our own page number.
    unsafe { map_physical_pages(&memory, tail, 1, pages[2..].as_ptr()) }.unwrap();
    assert_eq!(peek(tail + 14), data[2 * PAGE + 9]);
    assert_eq!(peek(tail + 15), 0);
    assert!(
        writer.write(&numbers[..1], 0, &vec![0; PAGE + 1]).is_err(),
        "past the list"
    );
    assert!(writer.write(&[16], 0, &[0]).is_err(), "an unknown number");
    // SAFETY: our own page numbers.
    unsafe { free_physical_pages(&memory, 3, pages.as_ptr()) }.unwrap();
    release(&memory, at);
    release(&memory, tail);
    assert_empty(&memory);
}

#[test]
fn scattered_mappings_group_consecutive_addresses_and_unmap_on_page_0() {
    let memory = memory();
    let pages = allocate(&memory, 4);
    let at = reserve(&memory, 6);
    let addresses = [at, at + PAGE, at + 4 * PAGE, at + 5 * PAGE];
    // SAFETY: our own arrays of four.
    unsafe { map_scatter(&memory, addresses.as_ptr(), 4, pages.as_ptr()) }.unwrap();
    assert_eq!(memory.stats().console.views, 4, "one view per page");
    poke(at + 5 * PAGE, 9);
    let clear = [0, pages[1], 0, 0];
    // SAFETY: as above.
    unsafe { map_scatter(&memory, addresses.as_ptr(), 4, clear.as_ptr()) }.unwrap();
    assert_eq!(memory.stats().console.views, 1);
    // SAFETY: null pages unmap every address.
    unsafe { map_scatter(&memory, addresses.as_ptr(), 4, std::ptr::null()) }.unwrap();
    assert_eq!(memory.stats().console.views, 0);
    // SAFETY: our own page numbers.
    unsafe { free_physical_pages(&memory, 4, pages.as_ptr()) }.unwrap();
    release(&memory, at);
    assert_empty(&memory);
}

#[test]
fn a_refused_page_allocation_gives_none_and_says_so() {
    let memory = memory();
    let mut pages = vec![0; 17];
    let mut count = 17;
    // SAFETY: our own count and room.
    let refused = unsafe { allocate_physical_pages(&memory, &raw mut count, pages.as_mut_ptr()) };
    assert_eq!(refused, Err(ERROR_NOT_ENOUGH_MEMORY));
    assert_eq!(count, 0);
    // SAFETY: null pointers are the case under test.
    let null = unsafe { allocate_physical_pages(&memory, &raw mut count, std::ptr::null_mut()) };
    assert_eq!(null, Err(ERROR_INVALID_PARAMETER));
    let unknown = [0x10_0001_usize];
    // SAFETY: our own array of one.
    let bad = unsafe { free_physical_pages(&memory, 1, unknown.as_ptr()) };
    assert_eq!(bad, Err(ERROR_INVALID_PARAMETER));
    assert_empty(&memory);
}

#[test]
fn virtual_alloc_reserves_commits_and_honours_large_pages_and_32_bits() {
    let memory = memory();
    let kind = MEM_RESERVE | MEM_COMMIT | PAGES_2M;
    let large = virtual_alloc_in(&memory, 0, 3 << 20, kind, GRAPHICS).unwrap();
    assert_eq!(large % (2 << 20), 0);
    assert!(((4 << 30)..1 << 40).contains(&large), "{large:#x}");
    poke(large + (3 << 20) + 1, 1);
    assert_eq!(
        memory.stats().console.section_bytes,
        4 << 20,
        "whole 2 MiB pages"
    );
    let reserved = virtual_alloc_in(&memory, 0, 4 * PAGE, MEM_RESERVE, 0).unwrap();
    let committed = virtual_alloc_in(&memory, reserved + PAGE + 5, 10, MEM_COMMIT, 0).unwrap();
    assert_eq!(committed, reserved + PAGE);
    poke(committed, 3);
    let kind = MEM_RESERVE | PAGES_2M | PAGES_64K_BIT | MEM_REPLACE_PLACEHOLDER;
    assert_eq!(
        virtual_alloc_in(&memory, reserved, PAGE, kind, 0),
        Ok(reserved)
    );
    let low = virtual_alloc_in(&memory, 0, PAGE, MEM_COMMIT, ADDRESS_32BIT).unwrap();
    assert!(low < 1 << 32);
    assert_eq!(
        virtual_alloc_in(&memory, 0x10_0000, PAGE, MEM_RESERVE, 0),
        Err(ERROR_INVALID_ADDRESS),
        "outside console memory"
    );
    for at in [large, reserved, low] {
        release(&memory, at);
    }
    assert_empty(&memory);
}

#[test]
fn virtual_free_releases_decommits_and_lets_placeholders_split() {
    let memory = memory();
    let at = virtual_alloc_in(&memory, 0, 4 * PAGE, MEM_RESERVE | MEM_COMMIT, 0).unwrap();
    let split = MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER;
    assert_eq!(free_in(&memory, at + PAGE, PAGE, split), Ok(()));
    assert_eq!(
        free_in(&memory, at, PAGE, MEM_RELEASE),
        Err(ERROR_INVALID_PARAMETER)
    );
    assert_eq!(free_in(&memory, at + PAGE, PAGE, MEM_DECOMMIT), Ok(()));
    assert_eq!(memory.stats().console.views, 2);
    assert_eq!(free_in(&memory, at + 2 * PAGE, 0, MEM_DECOMMIT), Ok(()));
    assert_eq!(memory.stats().console.views, 1);
    assert_eq!(
        free_in(&memory, at + PAGE, 0, MEM_RELEASE),
        Err(ERROR_INVALID_ADDRESS)
    );
    release(&memory, at);
    assert_eq!(
        free_in(&memory, at, 0, MEM_RELEASE),
        Err(ERROR_INVALID_ADDRESS)
    );
    assert_empty(&memory);
}

#[test]
fn virtual_free_decommits_whole_pages_and_keeps_partial_ones() {
    let memory = memory();
    let at = virtual_alloc_in(&memory, 0, 3 * PAGE, MEM_RESERVE | MEM_COMMIT, 0).unwrap();
    poke(at, 1);
    poke(at + 2 * PAGE, 3);
    // 4 KiB into page 0 to 4 KiB into page 2: only page 1 is whole.
    assert_eq!(
        free_in(&memory, at + 0x1000, 2 * PAGE, MEM_DECOMMIT),
        Ok(())
    );
    assert_eq!((peek(at), peek(at + 2 * PAGE)), (1, 3));
    assert_eq!(memory.stats().console.views, 2);
    assert_eq!(free_in(&memory, at + 0x1000, 0x1000, MEM_DECOMMIT), Ok(()));
    assert_eq!(
        memory.stats().console.views,
        2,
        "part of a page decommits nothing"
    );
    release(&memory, at);
    assert_empty(&memory);
}

#[test]
fn queries_report_graphics_flags_for_committed_console_memory_only() {
    let memory = memory();
    let at = virtual_alloc_in(&memory, 0, PAGE, MEM_RESERVE | MEM_COMMIT, GRAPHICS).unwrap();
    // SAFETY: plain data; zero is a valid value.
    let mut info: BasicInformation = unsafe { core::mem::zeroed() };
    // SAFETY: our own writable answer.
    unsafe { virtual_query(&memory, at as *const c_void, &raw mut info) }.unwrap();
    assert_eq!(info.host.State, MEM_COMMIT);
    assert_eq!(info.flags & GRAPHICS, GRAPHICS);
    let local = 0_u64;
    // SAFETY: as above.
    unsafe { virtual_query(&memory, (&raw const local).cast(), &raw mut info) }.unwrap();
    assert_eq!(info.flags, 0, "a stack variable is no graphics memory");
    // SAFETY: null is the case under test.
    let null = unsafe { virtual_query(&memory, at as *const c_void, std::ptr::null_mut()) };
    assert_eq!(null, Err(ERROR_NOACCESS));
    release(&memory, at);
    assert_empty(&memory);
}

#[test]
fn transfers_shrink_the_budget_in_2_mib_pages() {
    let memory = memory();
    let before = working_set(&memory);
    assert!(before.title_used > 0);
    assert_eq!(transfer(&memory, 0, (128 << 20) - 1), Ok(()));
    assert_eq!(transfer(&memory, 0, 0), Ok(()));
    assert!(transfer(&memory, 2, 1 << 20).is_err(), "no tools memory");
    let all = usize::try_from(TITLE_STANDARD_BYTES).unwrap();
    assert_eq!(transfer(&memory, 0, all), Err(ERROR_NOT_ENOUGH_MEMORY));
    let after = working_set(&memory);
    assert_eq!(before.title_limit - after.title_limit, 128 << 20);
    assert_eq!(after.gpu_optimal_limit, 10 << 30);
}

#[test]
fn structures_have_the_console_layout() {
    assert_eq!(size_of::<WorkingSet>(), 0x50);
    assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    assert_eq!(size_of::<BasicInformation>(), 0x40);
    assert_eq!(std::mem::offset_of!(BasicInformation, flags), 0x30);
}

#[test]
fn every_xmem_import_of_the_title_resolves_to_ours() {
    let names = [
        "XMemAlloc",
        "XMemAllocDefault",
        "XMemAllocatePhysicalPages",
        "XMemFree",
        "XMemFreeDefault",
        "XMemFreePhysicalPages",
        "XMemGetWorkingSetStatistics",
        "XMemIsToolsMemAvailable",
        "XMemMapPhysicalPages",
        "XMemMapPhysicalPagesScatter",
        "XMemTransferMemory",
        "XMemVirtualAlloc",
        "XMemVirtualQuery",
    ];
    for dll in MEMORY_DLLS {
        assert!(is_memory_dll(dll));
        for name in names {
            let resolution = resolve(dll, Symbol::Name(name));
            assert!(
                matches!(
                    resolution,
                    Resolution::Found {
                        class: Class::Implemented,
                        ..
                    }
                ),
                "{name}: {resolution:?}"
            );
        }
        assert_eq!(
            resolve(dll, Symbol::Name("XMemNoSuch")),
            Resolution::Missing
        );
    }
    assert!(!is_memory_dll("kernel32.dll"));
}

#[test]
fn the_extern_functions_work_as_the_title_calls_them() {
    let graphics = xmem::xmem_alloc_default(PAGE, GRAPHICS_TYPE);
    assert!(!graphics.is_null());
    poke(graphics as usize, 1);
    xmem::xmem_free_default(graphics, GRAPHICS_TYPE);
    let heap = xmem::xmem_alloc(32, 0);
    assert!(!heap.is_null());
    xmem::xmem_free(heap, 0);
    assert_eq!(xmem::xmem_is_tools_mem_available(), FALSE);

    let (mut pages, mut count) = ([0_usize; 2], 2);
    // SAFETY: our own count and room for two.
    let given =
        unsafe { xmem::xmem_allocate_physical_pages(0, &raw mut count, pages.as_mut_ptr()) };
    assert_eq!((given, count), (TRUE, 2));
    let kind = MEM_RESERVE | PAGES_2M | PAGES_64K_BIT;
    let at = xmem::xmem_virtual_alloc(std::ptr::null_mut(), 2 * PAGE, kind, 0, 0);
    assert!(!at.is_null());
    // SAFETY: our own page numbers.
    let mapped = unsafe { xmem::xmem_map_physical_pages(at, 2, pages.as_ptr()) };
    assert_eq!(mapped, at);
    poke(at as usize + PAGE, 2);
    let addresses = [at];
    // SAFETY: our own arrays of one.
    let scattered = unsafe {
        xmem::xmem_map_physical_pages_scatter(addresses.as_ptr(), 1, pages[1..].as_ptr())
    };
    assert_eq!(scattered, TRUE);
    assert_eq!(peek(at as usize), 2, "page 1 now shows at both");
    // SAFETY: our own page numbers.
    let freed = unsafe { xmem::xmem_free_physical_pages(2, pages.as_ptr()) };
    assert_eq!(freed, TRUE);
    // SAFETY: a reservation `xmem_virtual_alloc` made.
    assert_eq!(unsafe { virtual_free(at, 0, MEM_RELEASE) }, TRUE);
}

#[test]
fn the_extern_functions_fail_on_bad_arguments_with_the_last_error_set() {
    // SAFETY: null pointers are the case under test.
    let none = unsafe {
        xmem::xmem_allocate_physical_pages(0, std::ptr::null_mut(), std::ptr::null_mut())
    };
    assert_eq!((none, last_error()), (FALSE, ERROR_INVALID_PARAMETER));
    // SAFETY: as above.
    let none = unsafe { xmem::xmem_get_working_set_statistics(0, std::ptr::null_mut()) };
    assert_eq!((none, last_error()), (FALSE, ERROR_NOACCESS));
    let mut statistics = WorkingSet::default();
    // SAFETY: our own writable statistics.
    let some = unsafe { xmem::xmem_get_working_set_statistics(0x2000_0001, &raw mut statistics) };
    assert_eq!(some, TRUE);
    assert!(statistics.title_limit > 0);
    let unaligned = 0x1_2345_usize as *mut c_void;
    // SAFETY: null pages unmap; the address is refused first.
    let refused = unsafe { xmem::xmem_map_physical_pages(unaligned, 1, std::ptr::null()) };
    assert!(refused.is_null());
    assert_eq!(
        xmem::xmem_virtual_alloc(std::ptr::null_mut(), 0, MEM_RESERVE, 0, 0),
        std::ptr::null_mut()
    );
    assert_eq!(last_error(), ERROR_INVALID_PARAMETER);
}

#[test]
fn win32_errors_follow_the_kind_of_failure() {
    use vi_memory::TitleAddress;
    let at = TitleAddress::new(0);
    assert_eq!(
        win32_of(&MemoryError::Os {
            call: "x",
            code: 1455
        }),
        1455
    );
    assert_eq!(
        win32_of(&MemoryError::PagesExhausted { asked: 1, free: 0 }),
        ERROR_NOT_ENOUGH_MEMORY
    );
    assert_eq!(
        win32_of(&MemoryError::UnknownPage { page: 1 }),
        ERROR_INVALID_PARAMETER
    );
    assert_eq!(
        win32_of(&MemoryError::NotReserved { at, len: 0 }),
        ERROR_INVALID_ADDRESS
    );
    assert_eq!(win32_of(&MemoryError::NoDevice), ERROR_INTERNAL_ERROR);
}
