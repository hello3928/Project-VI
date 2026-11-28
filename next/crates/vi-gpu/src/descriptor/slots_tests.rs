//! The slot book's rules, on the CPU: create, reuse, evict, release, and
//! every count back to zero.

use super::*;

/// Distinct descriptor words for `n`.
fn words(n: u32) -> ViewWords {
    [n, n ^ 0x55, 1, 2, 3, 4, 5, n]
}

/// References entry `index` of `heap`: a hit, or a miss committed into a
/// claimed slot viewing `resource`.
fn reference(
    book: &mut SlotBook,
    heap: TitleHeapId,
    index: u32,
    w: &ViewWords,
    resource: Option<ResourceId>,
    use_at: u64,
) -> Result<(HostSlot, bool)> {
    match book.lookup(heap, index, w, use_at)? {
        Lookup::Hit(slot) => Ok((slot, true)),
        Lookup::Miss => {
            let slot = book.claim()?;
            book.commit(slot, heap, index, w, resource, use_at)?;
            Ok((slot, false))
        }
    }
}

#[test]
fn a_first_reference_makes_a_slot_and_the_second_reuses_it() {
    let mut book = SlotBook::new(4, 16).unwrap();
    let heap = book.add_title_heap(1000).unwrap();
    let (slot, hit) = reference(&mut book, heap, 999, &words(1), None, 1).unwrap();
    assert!(!hit);
    let (again, hit) = reference(&mut book, heap, 999, &words(1), None, 2).unwrap();
    assert!(hit);
    assert_eq!(slot, again);
    assert_eq!(book.title_entry(heap, 999).unwrap(), slot.index());
    let counts = book.counts();
    assert_eq!(
        (counts.live, counts.free, counts.hits, counts.misses),
        (1, 3, 1, 1)
    );
    book.check();
}

#[test]
fn the_least_recently_used_completed_slot_is_evicted_when_full() {
    let mut book = SlotBook::new(2, 16).unwrap();
    let heap = book.add_title_heap(8).unwrap();
    let (a, _) = reference(&mut book, heap, 0, &words(0), None, 1).unwrap();
    let (b, _) = reference(&mut book, heap, 1, &words(1), None, 2).unwrap();
    // Entry 0 is used again, so entry 1 is now the least recent.
    reference(&mut book, heap, 0, &words(0), None, 3).unwrap();
    // Nothing has completed: every slot may be in use by the GPU.
    assert!(matches!(
        reference(&mut book, heap, 2, &words(2), None, 4),
        Err(GpuError::Full { .. })
    ));
    assert_eq!(book.counts().refused, 1);
    book.set_completed(3);
    let (c, hit) = reference(&mut book, heap, 2, &words(2), None, 4).unwrap();
    assert!(!hit);
    assert_eq!(c, b, "entry 1's slot was the least recently used");
    assert_eq!(book.title_entry(heap, 1).unwrap(), u32::MAX);
    assert_eq!(book.title_entry(heap, 0).unwrap(), a.index());
    assert_eq!(book.counts().evictions, 1);
    book.check();
}

#[test]
fn a_rewritten_descriptor_gets_a_new_slot_and_the_old_one_retires() {
    let mut book = SlotBook::new(4, 16).unwrap();
    let heap = book.add_title_heap(8).unwrap();
    let (old, _) = reference(&mut book, heap, 3, &words(1), None, 5).unwrap();
    let (new, hit) = reference(&mut book, heap, 3, &words(2), None, 6).unwrap();
    assert!(!hit);
    assert_ne!(old, new, "the GPU may still read the old slot");
    let counts = book.counts();
    assert_eq!((counts.stale, counts.live, counts.retiring), (1, 1, 1));
    book.set_completed(5);
    assert_eq!(book.counts().retiring, 0);
    book.check();
}

#[test]
fn a_dying_resource_releases_every_slot_that_views_it() {
    let mut book = SlotBook::new(8, 16).unwrap();
    let heap = book.add_title_heap(8).unwrap();
    let texture = ResourceId(7);
    for index in 0..3u32 {
        reference(&mut book, heap, index, &words(index), Some(texture), 1).unwrap();
    }
    reference(&mut book, heap, 5, &words(5), Some(ResourceId(2)), 1).unwrap();
    book.release_resource(texture);
    let counts = book.counts();
    assert_eq!((counts.released, counts.live, counts.retiring), (3, 1, 3));
    for index in 0..3u32 {
        assert_eq!(book.title_entry(heap, index).unwrap(), u32::MAX);
    }
    // A reference after the release makes a fresh slot: nothing names the
    // dead resource's views.
    let (_, hit) = reference(&mut book, heap, 0, &words(0), Some(ResourceId(3)), 2).unwrap();
    assert!(!hit);
    book.check();
}

#[test]
fn every_count_returns_to_zero_when_the_title_heap_goes() {
    let mut book = SlotBook::new(16, 16).unwrap();
    let heap = book.add_title_heap(64).unwrap();
    for index in 0..10 {
        reference(
            &mut book,
            heap,
            index * 6,
            &words(index),
            Some(ResourceId(index)),
            9,
        )
        .unwrap();
    }
    book.remove_title_heap(heap).unwrap();
    assert_eq!(book.counts().live, 0);
    assert_eq!(book.counts().retiring, 10, "the GPU has not passed 9");
    book.set_completed(9);
    let counts = book.counts();
    assert_eq!((counts.live, counts.retiring, counts.free), (0, 0, 16));
    assert_eq!(counts.title_heaps, 0);
    assert!(book.resources.iter().all(|&head| head == NONE));
    book.check();
}

#[test]
fn indices_and_heaps_outside_the_tables_are_errors() {
    let mut book = SlotBook::new(2, 4).unwrap();
    let heap = book.add_title_heap(4).unwrap();
    assert!(book.lookup(heap, 4, &words(0), 1).is_err());
    assert!(book.lookup(TitleHeapId(9), 0, &words(0), 1).is_err());
    let slot = book.claim().unwrap();
    assert!(
        book.commit(slot, heap, 0, &words(0), Some(ResourceId(4)), 1)
            .is_err()
    );
    book.unclaim(slot);
    assert!(book.add_title_heap(MAX_TITLE_HEAP_DESCRIPTORS + 1).is_err());
    assert!(SlotBook::new(2, MAX_TRACKED_RESOURCES + 1).is_err());
    book.check();
}

#[test]
fn the_title_heap_table_has_a_ceiling() {
    let mut book = SlotBook::new(1, 1).unwrap();
    for _ in 0..MAX_TITLE_HEAPS {
        book.add_title_heap(1).unwrap();
    }
    assert!(matches!(book.add_title_heap(1), Err(GpuError::Full { .. })));
}

#[test]
fn a_slot_retired_behind_a_later_use_is_still_found_when_slots_run_out() {
    let mut book = SlotBook::new(2, 4).unwrap();
    let heap = book.add_title_heap(4).unwrap();
    let (late, _) = reference(&mut book, heap, 0, &words(0), Some(ResourceId(0)), 9).unwrap();
    let (early, _) = reference(&mut book, heap, 1, &words(1), Some(ResourceId(1)), 2).unwrap();
    book.release_resource(ResourceId(0));
    book.release_resource(ResourceId(1));
    book.set_completed(5);
    assert_eq!(
        book.counts().retiring,
        2,
        "the late slot heads the retire list"
    );
    let (reused, _) = reference(&mut book, heap, 3, &words(3), None, 6).unwrap();
    assert_eq!(reused, early);
    assert_ne!(reused, late);
    book.set_completed(9);
    assert_eq!(book.counts().retiring, 0);
    book.check();
}
