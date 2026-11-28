use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

/// Counts its live instances, to show the table releases what it holds.
#[derive(Debug)]
struct Counted(Arc<AtomicUsize>);

impl Counted {
    fn new(live: &Arc<AtomicUsize>) -> Self {
        live.fetch_add(1, Ordering::SeqCst);
        Self(Arc::clone(live))
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[test]
fn a_handle_finds_its_object_until_it_is_closed() {
    let table = HandleTable::with_capacity(4);
    let handle = table.insert(7_u32).unwrap();
    assert_eq!(*table.get(handle).unwrap(), 7);
    assert_eq!(table.open_count(), 1);
    assert_eq!(*table.close(handle).unwrap(), 7);
    assert_eq!(table.get(handle), Err(HandleError::Stale));
    assert_eq!(table.close(handle), Err(HandleError::Stale));
    assert_eq!(table.open_count(), 0);
}

#[test]
fn closing_releases_the_object_at_once() {
    let live = Arc::new(AtomicUsize::new(0));
    let table = HandleTable::with_capacity(8);
    let handles: Vec<_> = (0..8)
        .map(|_| table.insert(Counted::new(&live)).unwrap())
        .collect();
    assert_eq!(live.load(Ordering::SeqCst), 8);
    for handle in handles {
        drop(table.close(handle).unwrap());
    }
    assert_eq!(live.load(Ordering::SeqCst), 0);
    assert_eq!((table.open_count(), table.peak()), (0, 8));
}

#[test]
fn an_object_in_use_outlives_its_closed_handle_until_the_use_ends() {
    let live = Arc::new(AtomicUsize::new(0));
    let table = HandleTable::with_capacity(2);
    let handle = table.insert(Counted::new(&live)).unwrap();
    let in_use = table.get(handle).unwrap();
    drop(table.close(handle).unwrap());
    assert_eq!(live.load(Ordering::SeqCst), 1);
    drop(in_use);
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[test]
fn a_full_table_refuses_and_accepts_again_after_a_close() {
    let table = HandleTable::with_capacity(2);
    let first = table.insert(1_u8).unwrap();
    table.insert(2_u8).unwrap();
    assert_eq!(table.insert(3_u8), Err(HandleError::Full));
    table.close(first).unwrap();
    assert!(table.insert(4_u8).is_ok());
    assert_eq!(table.open_count(), 2);
}

#[test]
fn a_reused_slot_does_not_answer_to_its_old_handle() {
    let table = HandleTable::with_capacity(1);
    let old = table.insert('a').unwrap();
    table.close(old).unwrap();
    let new = table.insert('b').unwrap();
    assert_eq!(old.index(), new.index());
    assert_ne!(old, new);
    assert_eq!(table.get(old), Err(HandleError::Stale));
    assert_eq!(*table.get(new).unwrap(), 'b');
}

#[test]
fn freed_slots_are_reused_oldest_first() {
    let table = HandleTable::with_capacity(3);
    let a = table.insert(0).unwrap();
    let b = table.insert(1).unwrap();
    table.close(a).unwrap();
    table.close(b).unwrap();
    // Slot 2 was never used, so it comes before the two just freed.
    assert_eq!(table.insert(2).unwrap().index(), 2);
    assert_eq!(table.insert(3).unwrap().index(), a.index());
}

#[test]
fn a_dropped_reservation_returns_its_slot() {
    let table: HandleTable<u8> = HandleTable::with_capacity(1);
    let reservation = table.reserve().unwrap();
    assert_eq!(table.open_count(), 1);
    assert!(matches!(table.reserve(), Err(HandleError::Full)));
    drop(reservation);
    assert_eq!(table.open_count(), 0);
    let handle = table.reserve().unwrap().fill(9);
    assert_eq!(*table.get(handle).unwrap(), 9);
}

#[test]
fn a_duplicate_shares_the_object_and_closes_on_its_own() {
    let live = Arc::new(AtomicUsize::new(0));
    let table = HandleTable::with_capacity(4);
    let first = table.insert(Counted::new(&live)).unwrap();
    let second = table.duplicate(first).unwrap();
    assert_ne!(first, second);
    assert!(Arc::ptr_eq(
        &table.get(first).unwrap(),
        &table.get(second).unwrap()
    ));
    drop(table.close(first).unwrap());
    assert_eq!(live.load(Ordering::SeqCst), 1);
    drop(table.close(second).unwrap());
    assert_eq!(live.load(Ordering::SeqCst), 0);
    assert_eq!(table.open_count(), 0);
}

#[test]
fn close_if_leaves_a_refused_object_open() {
    let table = HandleTable::with_capacity(1);
    let handle = table.insert(5_u32).unwrap();
    assert_eq!(table.close_if(handle, |&value| value == 6), Ok(None));
    assert_eq!(table.open_count(), 1);
    assert!(
        table
            .close_if(handle, |&value| value == 5)
            .unwrap()
            .is_some()
    );
}

#[test]
fn title_handles_are_tagged_32_bit_values_and_host_values_are_not_ours() {
    let table = HandleTable::with_capacity(MAX_TITLE_HANDLES);
    let handle = table.insert(()).unwrap();
    let raw = handle.raw();
    assert_eq!(raw & 3, 0);
    assert_ne!(raw & TAG as usize, 0);
    assert!(raw < 1 << 31);
    assert_eq!(TitleHandle::from_raw(raw), Some(handle));
    // Windows ignores the two low bits; so do we.
    assert_eq!(TitleHandle::from_raw(raw | 1), Some(handle));
    // Host handles, pseudo handles and INVALID_HANDLE_VALUE are the host's.
    for host in [0_usize, 4, 0x1F4, 0x03FF_FFFC, usize::MAX, usize::MAX - 1] {
        assert_eq!(TitleHandle::from_raw(host), None, "{host:#x}");
    }
    assert_eq!(TitleHandle::from_raw(raw | 1 << 40), None);
}

#[test]
fn an_index_past_the_capacity_is_out_of_range() {
    let big = HandleTable::with_capacity(8);
    let small: HandleTable<u8> = HandleTable::with_capacity(1);
    let mut last = None;
    for value in 0..8_u8 {
        last = Some(big.insert(value).unwrap());
    }
    let last = last.unwrap();
    assert_eq!(small.get(last), Err(HandleError::OutOfRange));
}

#[test]
fn threads_open_and_close_handles_without_losing_count() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 500;
    let live = Arc::new(AtomicUsize::new(0));
    let table = Arc::new(HandleTable::with_capacity(THREADS * 2));
    let workers: Vec<_> = (0..THREADS)
        .map(|_| {
            let (table, live) = (Arc::clone(&table), Arc::clone(&live));
            std::thread::spawn(move || {
                for _ in 0..ROUNDS {
                    let handle = table.insert(Counted::new(&live)).unwrap();
                    let copy = table.duplicate(handle).unwrap();
                    drop(table.close(handle).unwrap());
                    drop(table.close(copy).unwrap());
                }
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(table.open_count(), 0);
    assert_eq!(live.load(Ordering::SeqCst), 0);
}
