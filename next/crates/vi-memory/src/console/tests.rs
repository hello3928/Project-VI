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
    assert_eq!(stats.views, 2, "consecutive pages map as one view");
    assert_eq!((stats.sections, stats.physical_pages), (1, 3));
    memory.free_pages(&numbers).unwrap();
    memory.release(a).unwrap();
    memory.release(b).unwrap();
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
    memory.release(at).unwrap();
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
