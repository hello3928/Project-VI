//! The upload pools on the real GPU (WARP when there is none): leases
//! are disjoint runs of whole chunks, a dropped lease frees its chunks at
//! once, a held one once its recording has run, and a full pool puts
//! uploads off rather than growing.

use std::time::Duration;

use super::*;
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

/// A device, its pool of lists and the upload pools; `None` (skip)
/// without a device.
fn setup() -> Option<(HostDevice, CommandPool, UploadPools)> {
    let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
        eprintln!("skipped: no D3D12 device");
        return None;
    };
    let lists = CommandPool::new(&host, 2).unwrap();
    let pools = UploadPools::new(host.device()).unwrap();
    Some((host, lists, pools))
}

#[test]
fn leases_are_disjoint_runs_of_whole_chunks_and_a_dropped_one_frees_its_chunks() {
    let Some((_host, _lists, pools)) = setup() else {
        return;
    };
    let mut a = pools.take(UploadKind::Staging, 1).unwrap();
    let b = pools.take(UploadKind::Staging, CHUNK_BYTES + 1).unwrap();
    assert_eq!((a.offset(), a.bytes()), (0, CHUNK_BYTES));
    assert_eq!((b.offset(), b.bytes()), (CHUNK_BYTES, 2 * CHUNK_BYTES));
    assert_eq!(b.gpu_address() - a.gpu_address(), CHUNK_BYTES);
    let bytes = a.mapped().unwrap();
    bytes.fill(0xab);
    assert_eq!(bytes.len() as u64, CHUNK_BYTES);
    assert_eq!(pools.counts(UploadKind::Staging).in_use, 3);
    drop(a);
    assert_eq!(pools.counts(UploadKind::Staging).in_use, 2);
    let again = pools.take(UploadKind::Staging, 10).unwrap();
    assert_eq!(again.offset(), 0, "the freed chunk is taken first");
    let mut rows = pools.take(UploadKind::Rows, 1).unwrap();
    assert!(rows.mapped().is_none(), "video memory is not mapped");
    drop((b, again, rows));
    let counts = pools.counts(UploadKind::Staging);
    assert_eq!((counts.in_use, counts.peak), (0, 3));
}

#[test]
fn a_full_pool_puts_uploads_off_and_one_larger_than_a_pool_is_refused() {
    let Some((_host, _lists, pools)) = setup() else {
        return;
    };
    assert!(pools.take(UploadKind::Rows, POOL_BYTES + 1).is_none());
    let all = pools.take(UploadKind::Rows, POOL_BYTES).unwrap();
    assert!(pools.take(UploadKind::Rows, 1).is_none(), "nothing is free");
    let counts = pools.counts(UploadKind::Rows);
    assert_eq!(
        (counts.in_use, counts.put_off, counts.too_large),
        (POOL_CHUNKS, 1, 1)
    );
    drop(all);
    assert!(pools.take(UploadKind::Rows, POOL_BYTES).is_some());
}

#[test]
fn a_held_lease_is_free_once_its_recording_has_run() {
    let Some((host, lists, pools)) = setup() else {
        return;
    };
    let mut queue = Queue::new(&host, &lists).unwrap();
    let recording = lists.acquire().unwrap();
    pools
        .take(UploadKind::Staging, 3 * CHUNK_BYTES)
        .unwrap()
        .hold(recording.stamp());
    pools.release(&lists.holders());
    assert_eq!(
        pools.counts(UploadKind::Staging).in_use,
        3,
        "held while recording"
    );
    let ticket = queue.submit([recording]).unwrap();
    queue.wait(ticket, Duration::from_secs(10)).unwrap();
    pools.release(&lists.holders());
    assert_eq!(pools.counts(UploadKind::Staging).in_use, 0, "free once run");
}
