//! Console memory on the real platform: allocation, physical pages mapped
//! and aliased, unmapping, freeing, the ceilings, and that every count
//! returns to zero.

use std::sync::{PoisonError, RwLock, RwLockReadGuard};

use super::*;

/// Held for reading by every test that makes console memory, and for
/// writing by the one that checks its address space is free after a drop,
/// which another test's arena could otherwise take in between.
static ARENAS: RwLock<()> = RwLock::new(());

fn shared() -> RwLockReadGuard<'static, ()> {
    ARENAS.read().unwrap_or_else(PoisonError::into_inner)
}

/// Small limits, so tests reserve little and commit less.
const SMALL: Limits = Limits {
    high_bytes: 256 << 20,
    low_bytes: 64 << 20,
    physical_pages: 8,
    views: 6,
};

fn memory() -> (ConsoleMemory, RwLockReadGuard<'static, ()>) {
    let guard = shared();
    (ConsoleMemory::new(SMALL).unwrap(), guard)
}

fn page(at: TitleAddress, index: u64) -> TitleAddress {
    TitleAddress::new(at.get() + index * PAGE_SIZE)
}

fn byte_at(memory: &ConsoleMemory, at: TitleAddress) -> u8 {
    let mut out = [0];
    memory.read(at, &mut out).unwrap();
    out[0]
}

fn pages(memory: &mut ConsoleMemory, count: usize) -> Vec<PageNumber> {
    let mut out = vec![PageNumber::new(0); count];
    memory.allocate_pages(&mut out).unwrap();
    out
}

fn reserve(memory: &mut ConsoleMemory, count: u64) -> TitleAddress {
    memory
        .reserve(None, count * PAGE_SIZE, 0, Placement::Anywhere, 0)
        .unwrap()
}

fn assert_empty(memory: &ConsoleMemory) {
    let stats = memory.stats();
    assert_eq!(
        (stats.sections, stats.section_bytes, stats.views),
        (0, 0, 0),
        "{stats:?}"
    );
    assert_eq!((stats.reservations, stats.physical_pages), (0, 0));
}

#[test]
fn an_allocation_is_committed_memory_in_the_arena_and_its_release_returns_everything() {
    let (mut memory, _arenas) = memory();
    let at = memory
        .allocate(3 * PAGE_SIZE, 2 << 20, Placement::Anywhere, 7)
        .unwrap();
    assert!(at.get() >= HIGH_ARENA_LOWEST && at.get() < HIGH_ARENA_END);
    assert_eq!(at.get() % (2 << 20), 0, "aligned as asked");
    memory.write(page(at, 2), b"gpu").unwrap();
    assert_eq!(byte_at(&memory, page(at, 2)), b'g');
    let stats = memory.stats();
    assert_eq!((stats.sections, stats.views, stats.reservations), (1, 1, 1));
    assert_eq!(stats.section_bytes, 3 * PAGE_SIZE);
    assert_eq!(memory.reservation(page(at, 1)).map(|r| r.flags), Some(7));
    let released = memory.release(at).unwrap();
    assert_eq!((released.at, released.len), (at, 3 * PAGE_SIZE));
    assert_empty(&memory);
    assert!(memory.lookup(at).is_none());
}

#[test]
fn a_physical_page_mapped_at_two_addresses_shows_one_write_at_both() {
    let (mut memory, _arenas) = memory();
    let numbers = pages(&mut memory, 3);
    let (a, b) = (reserve(&mut memory, 3), reserve(&mut memory, 2));
    memory.map_pages(a, &numbers).unwrap();
    memory.map_pages(page(b, 1), &numbers[2..]).unwrap();
    memory
        .write(TitleAddress::new(page(a, 2).get() + 5), &[42])
        .unwrap();
    assert_eq!(
        byte_at(&memory, TitleAddress::new(page(b, 1).get() + 5)),
        42
    );
    assert_eq!(memory.lookup(page(a, 2)), memory.lookup(page(b, 1)));
    let stats = memory.stats();
    assert_eq!(stats.views, 4, "one view per page");
    assert_eq!((stats.sections, stats.physical_pages), (1, 3));
    memory.free_pages(&numbers).unwrap();
    memory.release(a).unwrap();
    memory.release(b).unwrap();
    assert_empty(&memory);
}

/// What two pool pages show is mapped in a tiled range, one of them twice
/// and in reverse order; a source that shows nothing is refused with the
/// range as it was.
#[test]
fn a_range_shows_what_other_addresses_show_page_by_page() {
    let (mut memory, _arenas) = memory();
    let numbers = pages(&mut memory, 2);
    let (pool, tiled) = (reserve(&mut memory, 2), reserve(&mut memory, 3));
    memory.map_pages(pool, &numbers).unwrap();
    memory.write(page(pool, 0), &[10]).unwrap();
    memory.write(page(pool, 1), &[11]).unwrap();
    memory
        .map_shown(tiled, &[page(pool, 1), page(pool, 0), page(pool, 1)])
        .unwrap();
    let bytes: Vec<u8> = (0..3).map(|k| byte_at(&memory, page(tiled, k))).collect();
    assert_eq!(bytes, [11, 10, 11]);
    memory.write(page(tiled, 2), &[12]).unwrap();
    assert_eq!(byte_at(&memory, page(pool, 1)), 12, "aliased, not copied");
    assert_eq!(memory.stats().views, 5, "one view per page");
    let empty = page(reserve(&mut memory, 1), 0);
    assert_eq!(
        memory.map_shown(tiled, &[page(pool, 0), empty]),
        Err(MemoryError::NotMapped { at: empty })
    );
    assert_eq!(byte_at(&memory, page(tiled, 0)), 12, "nothing changed");
    assert!(matches!(
        memory.map_shown(TitleAddress::new(tiled.get() + 4), &[pool]),
        Err(MemoryError::Unaligned { .. })
    ));
    memory.free_pages(&numbers).unwrap();
    for at in [pool, tiled, empty] {
        memory.release(at).unwrap();
    }
    assert_empty(&memory);
}

#[test]
fn unmapping_the_middle_of_a_view_keeps_its_ends() {
    let (mut memory, _arenas) = memory();
    let at = memory
        .allocate(4 * PAGE_SIZE, 0, Placement::Anywhere, 0)
        .unwrap();
    for (index, marker) in (0..4).zip(10_u8..) {
        memory.write(page(at, index), &[marker]).unwrap();
    }
    memory.unmap(page(at, 1), 2 * PAGE_SIZE).unwrap();
    assert!(memory.lookup(page(at, 1)).is_none());
    assert!(memory.lookup(page(at, 2)).is_none());
    assert_eq!(byte_at(&memory, at), 10);
    assert_eq!(byte_at(&memory, page(at, 3)), 13);
    let (first, _) = memory.lookup(at).unwrap();
    let (last, offset) = memory.lookup(page(at, 3)).unwrap();
    assert_eq!((first, offset.get()), (last, 3 * PAGE_SIZE));
    assert_eq!((memory.stats().views, memory.stats().sections), (2, 1));
    let made = ViewsMade {
        committed: 1,
        cut: 2,
        ..ViewsMade::default()
    };
    assert_eq!(memory.stats().views_made, made, "both ends mapped again");
    memory.release(at).unwrap();
    assert_empty(&memory);
}

#[test]
fn physical_pages_are_one_view_each_and_change_alone() {
    let (mut memory, _arenas) = memory();
    let numbers = pages(&mut memory, 4);
    let at = reserve(&mut memory, 3);
    memory.map_pages(at, &numbers[..3]).unwrap();
    memory.write(page(at, 0), &[1]).unwrap();
    memory.write(page(at, 2), &[3]).unwrap();
    // The same pages again keep their views.
    memory.map_pages(at, &numbers[..3]).unwrap();
    // Another page in the middle: that view alone goes and comes.
    memory.map_pages(page(at, 1), &numbers[3..]).unwrap();
    let stats = memory.stats();
    assert_eq!((stats.views, stats.peak_views), (3, 3), "no view cut");
    let made = ViewsMade {
        pages: 4,
        pages_kept: 3,
        ..ViewsMade::default()
    };
    assert_eq!(stats.views_made, made);
    write_physical(&resolve(&memory, &numbers[3..]), 0, &[9]).unwrap();
    assert_eq!(byte_at(&memory, page(at, 1)), 9, "the new page shows");
    memory.unmap(page(at, 1), PAGE_SIZE).unwrap();
    assert_eq!(
        (byte_at(&memory, at), byte_at(&memory, page(at, 2))),
        (1, 3)
    );
    assert_eq!((memory.stats().views, memory.stats().peak_views), (2, 3));
    memory.release(at).unwrap();
    memory.free_pages(&numbers).unwrap();
    assert_empty(&memory);
}

#[test]
fn physical_pages_over_a_whole_committed_view_replace_it_without_a_cut() {
    let (mut memory, _arenas) = memory();
    let at = reserve(&mut memory, 4);
    memory.commit(page(at, 1), 2 * PAGE_SIZE).unwrap();
    let numbers = pages(&mut memory, 4);
    memory.map_pages(at, &numbers).unwrap();
    let stats = memory.stats();
    assert_eq!((stats.views, stats.peak_views, stats.sections), (4, 4, 1));
    memory.release(at).unwrap();
    memory.free_pages(&numbers).unwrap();
    assert_empty(&memory);
}

#[test]
fn freed_pages_stay_readable_until_unmapped() {
    let (mut memory, _arenas) = memory();
    let numbers = pages(&mut memory, 2);
    let at = reserve(&mut memory, 2);
    memory.map_pages(at, &numbers).unwrap();
    memory.write(page(at, 1), &[9]).unwrap();
    memory.free_pages(&numbers).unwrap();
    assert_eq!(memory.stats().physical_pages, 0);
    assert_eq!(memory.stats().sections, 1, "the views keep it");
    assert_eq!(byte_at(&memory, page(at, 1)), 9);
    assert!(matches!(
        memory.map_pages(at, &numbers[..1]),
        Err(MemoryError::UnknownPage { .. })
    ));
    memory.unmap(at, 2 * PAGE_SIZE).unwrap();
    assert_eq!(memory.stats().sections, 0);
    memory.release(at).unwrap();
    assert_empty(&memory);
}

#[test]
fn physical_pages_stop_at_the_ceiling_and_a_refusal_changes_nothing() {
    let (mut memory, _arenas) = memory();
    let mut too_many = vec![PageNumber::new(0); 9];
    assert_eq!(
        memory.allocate_pages(&mut too_many),
        Err(MemoryError::PagesExhausted { asked: 9, free: 8 })
    );
    assert_empty(&memory);
    let all = pages(&mut memory, 8);
    let mut one = [PageNumber::new(0)];
    assert!(matches!(
        memory.allocate_pages(&mut one),
        Err(MemoryError::PagesExhausted { .. })
    ));
    assert!(memory.allocate_pages(&mut []).is_err());
    assert_eq!(memory.stats().physical_pages, 8);
    memory.free_pages(&all[..4]).unwrap();
    let again = pages(&mut memory, 4);
    memory.free_pages(&all[4..]).unwrap();
    memory.free_pages(&again).unwrap();
    assert_empty(&memory);
}

#[test]
fn views_stop_at_the_ceiling_but_a_cut_keeps_what_the_title_keeps() {
    let (mut memory, _arenas) = memory();
    let numbers = pages(&mut memory, 5);
    let at = reserve(&mut memory, 10);
    let committed = memory
        .allocate(3 * PAGE_SIZE, 0, Placement::Anywhere, 0)
        .unwrap();
    for (k, number) in (0..).zip(&numbers) {
        memory.map_pages(page(at, 2 * k), &[*number]).unwrap();
    }
    let full = memory.stats();
    assert_eq!(
        (full.views, full.view_ceiling, full.refused_views),
        (6, 6, 0)
    );
    let refused = memory.commit(page(at, 1), PAGE_SIZE);
    assert_eq!(refused, Err(MemoryError::ViewsFull { ceiling: 6 }));
    assert!(memory.lookup(page(at, 1)).is_none(), "nothing mapped");
    assert_eq!(memory.stats().refused_views, 1);
    // A cut maps the parts the title keeps again, past the ceiling.
    memory.write(page(committed, 2), &[7]).unwrap();
    memory.unmap(page(committed, 1), PAGE_SIZE).unwrap();
    assert_eq!(byte_at(&memory, page(committed, 2)), 7);
    let stats = memory.stats();
    assert_eq!((stats.views, stats.peak_views), (7, 7));
    memory.release(committed).unwrap();
    memory.release(at).unwrap();
    memory.free_pages(&numbers).unwrap();
    assert_empty(&memory);
    assert_eq!(memory.stats().peak_views, 7, "the peak stays");
}

#[test]
fn freeing_an_unknown_page_frees_nothing() {
    let (mut memory, _arenas) = memory();
    let numbers = pages(&mut memory, 2);
    let mixed = [numbers[0], PageNumber::new(3)];
    assert!(matches!(
        memory.free_pages(&mixed),
        Err(MemoryError::UnknownPage { page: 3 })
    ));
    assert_eq!(memory.stats().physical_pages, 2);
    memory.free_pages(&numbers).unwrap();
    assert_empty(&memory);
}

#[test]
fn mapping_pages_replaces_what_the_range_showed() {
    let (mut memory, _arenas) = memory();
    let at = memory
        .allocate(2 * PAGE_SIZE, 0, Placement::Anywhere, 0)
        .unwrap();
    memory.write(at, &[1]).unwrap();
    let numbers = pages(&mut memory, 1);
    memory.map_pages(at, &numbers).unwrap();
    assert_eq!(byte_at(&memory, at), 0, "a fresh page");
    let stats = memory.stats();
    assert_eq!((stats.sections, stats.views), (2, 2));
    memory.release(at).unwrap();
    memory.free_pages(&numbers).unwrap();
    assert_empty(&memory);
}

#[test]
fn unmapped_pages_leave_one_placeholder_per_run_and_a_replaced_page_its_own() {
    let (mut memory, _arenas) = memory();
    let regions = |memory: &ConsoleMemory| memory.high.space().region_count();
    let empty = regions(&memory);
    let numbers = pages(&mut memory, 7);
    let at = reserve(&mut memory, 6);
    assert_eq!(at, memory.high.space().base(), "the arena's first range");
    memory.map_pages(at, &numbers[..6]).unwrap();
    // Six page views and the rest of the arena.
    assert_eq!(regions(&memory), 7);
    memory.map_pages(page(at, 2), &numbers[6..]).unwrap();
    assert_eq!(regions(&memory), 7, "the new page took the old one's place");
    memory.unmap(page(at, 1), 4 * PAGE_SIZE).unwrap();
    assert_eq!(
        regions(&memory),
        4,
        "a view, one placeholder, a view, the rest"
    );
    assert_eq!((byte_at(&memory, at), memory.stats().views), (0, 2));
    memory.unmap(at, 6 * PAGE_SIZE).unwrap();
    assert_eq!(regions(&memory), empty);
    memory.release(at).unwrap();
    memory.free_pages(&numbers).unwrap();
    assert_empty(&memory);
}

#[test]
fn a_decommit_unmaps_only_the_whole_pages_in_its_range() {
    let (mut memory, _arenas) = memory();
    let at = memory
        .allocate(4 * PAGE_SIZE, 0, Placement::Anywhere, 0)
        .unwrap();
    for (index, marker) in (0..4).zip(10_u8..) {
        memory.write(page(at, index), &[marker]).unwrap();
    }
    // From 4 KiB into page 0 to 4 KiB into page 3: pages 1 and 2 go, the
    // partial pages at both ends stay.
    let from = TitleAddress::new(at.get() + 0x1000);
    memory.decommit(from, 3 * PAGE_SIZE).unwrap();
    assert!(memory.lookup(page(at, 1)).is_none());
    assert!(memory.lookup(page(at, 2)).is_none());
    assert_eq!(
        (byte_at(&memory, at), byte_at(&memory, page(at, 3))),
        (10, 13)
    );
    // Less than a page, inside one: nothing goes.
    memory
        .decommit(TitleAddress::new(at.get() + 0x2000), 0x1000)
        .unwrap();
    assert_eq!(byte_at(&memory, at), 10);
    // Size 0 runs to the reservation's end, from the next whole page on.
    memory
        .decommit(TitleAddress::new(page(at, 3).get() + 8), 0)
        .unwrap();
    assert_eq!(byte_at(&memory, page(at, 3)), 13, "page 3 is only in part");
    memory.decommit(page(at, 3), 0).unwrap();
    assert!(memory.lookup(page(at, 3)).is_none());
    assert!(matches!(
        memory.decommit(page(at, 3), 2 * PAGE_SIZE),
        Err(MemoryError::NotReserved { .. })
    ));
    memory.release(at).unwrap();
    assert_empty(&memory);
}

#[test]
fn committing_part_of_a_reservation_then_all_keeps_what_was_there() {
    let (mut memory, _arenas) = memory();
    let at = reserve(&mut memory, 4);
    memory.commit(page(at, 1), 2 * PAGE_SIZE).unwrap();
    memory.write(page(at, 2), &[5]).unwrap();
    assert_eq!((memory.stats().sections, memory.stats().views), (1, 1));
    memory.commit(at, 4 * PAGE_SIZE).unwrap();
    assert_eq!(byte_at(&memory, page(at, 2)), 5);
    assert_eq!((memory.stats().sections, memory.stats().views), (3, 3));
    memory.release(at).unwrap();
    assert_empty(&memory);
}

#[test]
fn ranges_outside_a_reservation_are_refused() {
    let (mut memory, _arenas) = memory();
    let at = reserve(&mut memory, 2);
    let numbers = pages(&mut memory, 3);
    assert!(matches!(
        memory.map_pages(at, &numbers),
        Err(MemoryError::NotReserved { .. })
    ));
    assert!(matches!(
        memory.commit(page(at, 1), 2 * PAGE_SIZE),
        Err(MemoryError::NotReserved { .. })
    ));
    assert!(matches!(
        memory.release(page(at, 1)),
        Err(MemoryError::NotReserved { .. })
    ));
    assert!(matches!(
        memory.map_pages(TitleAddress::new(PAGE_SIZE), &numbers[..1]),
        Err(MemoryError::NotReserved { .. })
    ));
    assert_eq!(memory.stats().views, 0);
    memory.free_pages(&numbers).unwrap();
    memory.release(at).unwrap();
    assert_empty(&memory);
}

#[test]
fn reservations_go_where_asked_when_free_and_stop_when_the_arena_is_full() {
    let (mut memory, _arenas) = memory();
    let first = reserve(&mut memory, 1);
    let wanted = page(first, 8);
    let got = memory
        .reserve(Some(wanted), PAGE_SIZE, 0, Placement::Anywhere, 0)
        .unwrap();
    assert_eq!(got, wanted);
    assert!(matches!(
        memory.reserve(Some(wanted), PAGE_SIZE, 0, Placement::Anywhere, 0),
        Err(MemoryError::Overlaps { .. })
    ));
    let next = reserve(&mut memory, 1);
    assert_eq!(next, page(first, 1), "first fit");
    let rest = SMALL.high_bytes - 3 * PAGE_SIZE;
    assert!(matches!(
        memory.reserve(None, rest, 0, Placement::Anywhere, 0),
        Err(MemoryError::NoRoom { .. })
    ));
    for at in [first, wanted, next] {
        memory.release(at).unwrap();
    }
    assert_empty(&memory);
}

#[test]
fn memory_asked_below_4_gib_is_below_4_gib() {
    let (mut memory, _arenas) = memory();
    let at = memory
        .allocate(PAGE_SIZE, 0, Placement::Below4GiB, 0)
        .unwrap();
    assert!(at.get() + PAGE_SIZE <= LOW_ARENA_END, "{at}");
    memory.write(at, &[3]).unwrap();
    assert_eq!(byte_at(&memory, at), 3);
    assert!(memory.contains(at));
    memory.release(at).unwrap();
    assert_empty(&memory);
}

#[test]
fn bad_sizes_and_alignments_are_refused() {
    let (mut memory, _arenas) = memory();
    assert!(memory.reserve(None, 0, 0, Placement::Anywhere, 0).is_err());
    assert!(
        memory
            .reserve(None, 4096, 0, Placement::Anywhere, 0)
            .is_err()
    );
    assert!(
        memory
            .reserve(None, PAGE_SIZE, 3 * PAGE_SIZE, Placement::Anywhere, 0)
            .is_err()
    );
    assert_empty(&memory);
}

#[test]
fn dropping_console_memory_returns_its_address_space() {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let _alone = ARENAS.write().unwrap_or_else(PoisonError::into_inner);
    let mut memory = ConsoleMemory::new(SMALL).unwrap();
    let at = memory
        .allocate(PAGE_SIZE, 0, Placement::Anywhere, 0)
        .unwrap();
    let numbers = pages(&mut memory, 1);
    let other = reserve(&mut memory, 1);
    memory.map_pages(other, &numbers).unwrap();
    drop(memory);
    for address in [at, other] {
        // SAFETY: a plain struct of integers and pointers; zero is valid.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        let raw = usize::try_from(address.get()).unwrap() as *const core::ffi::c_void;
        // SAFETY: queries an address; `info` is large enough.
        let n = unsafe { VirtualQuery(raw, &raw mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        assert_ne!(n, 0);
        assert_eq!(info.State, MEM_FREE, "{address}");
    }
}

fn resolve(memory: &ConsoleMemory, numbers: &[PageNumber]) -> Vec<PhysicalPage> {
    numbers
        .iter()
        .map(|&n| memory.physical_page(n).unwrap())
        .collect()
}

#[test]
fn writes_by_page_number_land_in_the_pages_where_they_are_mapped() {
    let (mut memory, _guard) = memory();
    let numbers = pages(&mut memory, 3);
    let at = reserve(&mut memory, 3);
    // Mapped out of order, so the write crosses runs of different pages.
    memory
        .map_pages(at, &[numbers[2], numbers[0], numbers[1]])
        .unwrap();
    let data: Vec<u8> = (0..PAGE_SIZE + 300)
        .map(|i| u8::try_from(i % 251).unwrap() + 1)
        .collect();
    let views = memory.stats().views;
    write_physical(&resolve(&memory, &numbers), 100, &data).unwrap();
    assert_eq!(memory.stats().views, views, "the write's views are gone");
    // Page 0 is mapped one page in, page 1 two pages in.
    let mut back = vec![0; data.len()];
    memory
        .read(TitleAddress::new(page(at, 1).get() + 100), &mut back)
        .unwrap();
    assert_eq!(back, data);
    assert_eq!(byte_at(&memory, page(at, 1)), 0, "before the offset");
    assert_eq!(byte_at(&memory, at), 0, "page 2 is untouched");
}

#[test]
fn pages_written_before_they_are_mapped_show_the_bytes_once_mapped() {
    let (mut memory, _guard) = memory();
    let numbers = pages(&mut memory, 2);
    write_physical(&resolve(&memory, &numbers[1..]), 0, &[7; 64]).unwrap();
    let at = reserve(&mut memory, 1);
    memory.map_pages(at, &numbers[1..]).unwrap();
    assert_eq!(byte_at(&memory, at), 7);
    assert_eq!(byte_at(&memory, TitleAddress::new(at.get() + 63)), 7);
    assert_eq!(byte_at(&memory, TitleAddress::new(at.get() + 64)), 0);
}

#[test]
fn page_writes_past_the_pages_or_to_unknown_numbers_are_refused() {
    let (mut memory, _guard) = memory();
    let numbers = pages(&mut memory, 1);
    let one = resolve(&memory, &numbers);
    let page_bytes = usize::try_from(PAGE_SIZE).unwrap();
    assert!(matches!(
        write_physical(&one, 1, &vec![0; page_bytes]),
        Err(MemoryError::OutOfRange { .. })
    ));
    assert!(write_physical(&one, page_bytes - 1, &[1]).is_ok());
    assert!(write_physical(&Vec::<PhysicalPage>::new(), 0, &[]).is_ok());
    assert!(matches!(
        memory.physical_page(PageNumber::new(16)),
        Err(MemoryError::UnknownPage { .. })
    ));
    // A page freed after it was resolved still takes the write.
    memory.free_pages(&numbers).unwrap();
    assert!(write_physical(&one, 0, &[1; 8]).is_ok());
    drop(one);
    assert_empty(&memory);
}

#[test]
fn a_fault_in_a_cut_is_retried_where_memory_stays_and_passed_on_where_it_went() {
    // Alone: other tests' gaps would push this one out of the ring.
    let _alone = ARENAS.write().unwrap_or_else(PoisonError::into_inner);
    let mut memory = ConsoleMemory::new(SMALL).unwrap();
    let at = memory
        .allocate(3 * PAGE_SIZE, 0, Placement::Anywhere, 0)
        .unwrap();
    // One view cut in its middle: a gap over all of it.
    memory.unmap(page(at, 1), PAGE_SIZE).unwrap();
    let retried = retried_faults();
    assert!(gaps::should_retry(at.get(), true), "an end that stays");
    assert!(
        gaps::should_retry(page(at, 2).get() + 8, false),
        "the other end"
    );
    assert!(
        !gaps::should_retry(page(at, 1).get(), true),
        "the unmapped middle"
    );
    assert_eq!(retried_faults(), retried + 2);
    assert!(memory.stats().retried_faults >= retried + 2);
    memory.release(at).unwrap();
    assert!(!gaps::should_retry(at.get(), false), "released");
    assert_empty(&memory);
}

/// Pages mapped in the order they were allocated are one run of their
/// section; a page remapped under the range is counted as a view change
/// and splits it, and a view of that part of the section shows the bytes
/// the title's views show.
#[test]
fn pages_in_allocation_order_are_one_run_until_one_is_remapped() {
    let (mut memory, _arenas) = memory();
    let numbers = pages(&mut memory, 3);
    let at = reserve(&mut memory, 3);
    memory.map_pages(at, &numbers).unwrap();
    let mut runs = [SectionRun {
        at,
        len: 0,
        section: SectionId::from_raw(1).unwrap(),
        offset: SectionOffset::new(0),
    }; 4];
    let inside = TitleAddress::new(at.get() + 10);
    assert_eq!(memory.runs(inside, 3 * PAGE_SIZE - 20, &mut runs), Ok(1));
    let (section, offset) = memory.lookup(at).unwrap();
    assert_eq!((runs[0].at, runs[0].len), (at, 3 * PAGE_SIZE));
    assert_eq!((runs[0].section, runs[0].offset), (section, offset));
    memory.write(page(at, 1), &[77]).unwrap();
    let part = memory.section(section).unwrap();
    let view = part
        .view(SectionOffset::new(offset.get() + PAGE_SIZE), PAGE_SIZE)
        .unwrap();
    let first: *const u8 = core::ptr::with_exposed_provenance(view.address());
    // SAFETY: the view is a page of readable memory, alive here.
    assert_eq!(unsafe { first.read() }, 77, "the same memory");
    drop(view);
    let changes = memory.view_changes();
    let before = changes.count();
    memory.map_shown(page(at, 1), &[page(at, 0)]).unwrap();
    assert!(changes.count() > before, "the page's view was unmapped");
    assert_eq!(memory.runs(at, 3 * PAGE_SIZE, &mut runs), Ok(3));
    assert_eq!(runs[1].offset, offset, "page 1 shows page 0 now");
    memory.free_pages(&numbers).unwrap();
    memory.release(at).unwrap();
    assert_empty(&memory);
}

#[test]
fn a_section_view_is_refused_off_the_page_grid_or_past_the_end() {
    let section = Section::new(2 * PAGE_SIZE, Backing::Committed).unwrap();
    assert!(matches!(
        section.view(SectionOffset::new(4096), PAGE_SIZE),
        Err(MemoryError::Unaligned { .. })
    ));
    assert!(matches!(
        section.view(SectionOffset::new(PAGE_SIZE), 2 * PAGE_SIZE),
        Err(MemoryError::OutOfRange { .. })
    ));
    assert!(matches!(
        section.view(SectionOffset::new(0), 0),
        Err(MemoryError::OutOfRange { .. })
    ));
    let view = section
        .view(SectionOffset::new(PAGE_SIZE), PAGE_SIZE)
        .unwrap();
    assert_eq!((view.len(), view.is_empty()), (PAGE_SIZE, false));
}
