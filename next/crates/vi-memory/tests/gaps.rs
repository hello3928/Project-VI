//! A title thread keeps using its pages while another thread changes the
//! mappings next to them (unmapping them one at a time or a run at once,
//! mapping other pages there, or the same pages again, by number or as
//! what other addresses show, as a tiled resource's mapping does): on the console
//! that thread never notices. Here every physical page is a view of its
//! own, so none of these changes touches the writer's page, and no fault
//! handler is registered to hide it if one did.
//!
//! This test is its own process: a fault of the writer's ends the
//! process, and with it the test.

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use vi_memory::console::{
    ConsoleMemory, Limits, PageNumber, Placement, fault_handler_registered, retried_faults,
};
use vi_memory::{PAGE_SIZE, TitleAddress};

/// Pages the threads share, mapped one after another.
const PAGES: usize = 16;
/// The page the writer uses; the others are remapped under it.
const USED: usize = 12;
/// A page the changer maps, unmaps and replaces.
const CUT: usize = 2;
/// The page beside the one the writer uses, replaced in turn.
const BESIDE: usize = USED + 1;
/// Pages mapped in place of `CUT` and `BESIDE` for a moment.
const SPARE: usize = 2;
/// Rounds of changes.
const ROUNDS: usize = 1_000;

const LIMITS: Limits = Limits {
    high_bytes: 64 << 20,
    low_bytes: 64 << 20,
    physical_pages: PAGES + SPARE,
    views: 4 * PAGES,
};

/// Page `k` of the range at `base`.
fn shown(base: TitleAddress, k: usize) -> TitleAddress {
    TitleAddress::new(base.get() + k as u64 * PAGE_SIZE)
}

/// One round of changes by page number around the writer's page.
fn by_number(
    memory: &mut ConsoleMemory,
    at: TitleAddress,
    pages: &[PageNumber],
    spare: &[PageNumber],
) {
    let (cut, beside) = (shown(at, CUT), shown(at, BESIDE));
    // The same pages over the whole range.
    memory.map_pages(at, pages).expect("the range is remapped");
    // One page of it again.
    memory
        .map_pages(cut, &pages[CUT..=CUT])
        .expect("the range is remapped");
    // One page unmapped, another mapped there, then its own again.
    memory.unmap(cut, PAGE_SIZE).expect("the range is remapped");
    memory
        .map_pages(cut, &spare[..1])
        .expect("the range is remapped");
    memory
        .map_pages(cut, &pages[CUT..=CUT])
        .expect("the range is remapped");
    // The page beside the writer's replaced, and put back.
    memory
        .map_pages(beside, &spare[1..])
        .expect("the range is remapped");
    memory
        .map_pages(beside, &pages[BESIDE..=BESIDE])
        .expect("the range is remapped");
    // The pages up to the writer's unmapped in one call, their
    // placeholders joined next to its view, and mapped again.
    memory
        .unmap(at, USED as u64 * PAGE_SIZE)
        .expect("the range is remapped");
    memory
        .map_pages(at, &pages[..USED])
        .expect("the range is remapped");
}

/// One round of changes as what other addresses show, as a tiled
/// resource's page mapping makes them: the page beside the writer's
/// replaced by a spare and put back, the cut page by itself, the run up
/// to the writer's from the mirror, and the run around it with the
/// writer's own page among them.
fn as_shown(
    memory: &mut ConsoleMemory,
    at: TitleAddress,
    mirror: TitleAddress,
    spares: TitleAddress,
) {
    let (cut, beside) = (shown(at, CUT), shown(at, BESIDE));
    memory
        .map_shown(beside, &[shown(spares, 0)])
        .expect("the range is remapped");
    memory
        .map_shown(beside, &[shown(mirror, BESIDE)])
        .expect("the range is remapped");
    memory
        .map_shown(cut, &[shown(mirror, CUT)])
        .expect("the range is remapped");
    let run: [TitleAddress; USED] = core::array::from_fn(|k| shown(mirror, k));
    memory.map_shown(at, &run).expect("the range is remapped");
    let around: [TitleAddress; 3] = core::array::from_fn(|k| shown(mirror, USED - 1 + k));
    memory
        .map_shown(shown(at, USED - 1), &around)
        .expect("the range is remapped");
}

#[test]
fn a_thread_using_its_pages_never_sees_them_go_while_the_pages_around_them_are_remapped() {
    let mut memory = ConsoleMemory::new(LIMITS).unwrap();
    let mut pages = [PageNumber::new(0); PAGES];
    memory.allocate_pages(&mut pages).unwrap();
    let mut spare = [PageNumber::new(0); SPARE];
    memory.allocate_pages(&mut spare).unwrap();
    let len = PAGES as u64 * PAGE_SIZE;
    let at = memory
        .reserve(None, len, 0, Placement::Anywhere, 0)
        .unwrap();
    memory.map_pages(at, &pages).unwrap();
    // The same pages again elsewhere, and the spare ones: sources for
    // mapping what they show.
    let mirror = memory
        .reserve(None, len, 0, Placement::Anywhere, 0)
        .unwrap();
    memory.map_pages(mirror, &pages).unwrap();
    let spares = memory
        .reserve(None, SPARE as u64 * PAGE_SIZE, 0, Placement::Anywhere, 0)
        .unwrap();
    memory.map_pages(spares, &spare).unwrap();
    let used = usize::try_from(shown(at, USED).get()).unwrap();
    let (stop, writes) = (AtomicBool::new(false), AtomicU64::new(0));
    let start = Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            let mut value = 0_u64;
            while !stop.load(Ordering::Relaxed) {
                value += 1;
                // SAFETY: the page stays mapped for the title for the whole
                // test (only the mappings around it, and its own mapping by
                // the same page, change), and nothing else touches it.
                unsafe { (used as *mut u64).write_volatile(value) };
                writes.fetch_add(1, Ordering::Relaxed);
            }
        });
        start.wait();
        for _ in 0..ROUNDS {
            by_number(&mut memory, at, &pages, &spare);
            as_shown(&mut memory, at, mirror, spares);
        }
        stop.store(true, Ordering::Relaxed);
    });
    assert!(writes.load(Ordering::Relaxed) > 0);
    let mut out = [0_u8; 8];
    memory
        .read(TitleAddress::new(used as u64), &mut out)
        .unwrap();
    assert_ne!(u64::from_le_bytes(out), 0, "the writes landed in the page");
    assert!(!fault_handler_registered(), "no view was cut");
    assert_eq!(retried_faults(), 0);
    memory.release(at).unwrap();
    memory.release(mirror).unwrap();
    memory.release(spares).unwrap();
    memory.free_pages(&pages).unwrap();
    memory.free_pages(&spare).unwrap();
}
