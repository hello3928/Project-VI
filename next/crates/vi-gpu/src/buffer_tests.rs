//! Copied homes: what a copy in writes, what a change sample counts, and
//! how a repeat in one frame is told apart. On the real GPU, or WARP;
//! skipped when neither makes a device.

use super::*;
use crate::{AdapterChoice, HostDevice};

/// `len` bytes of noise of our own, from `seed`.
fn noise(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect()
}

/// A device on the GPU, else WARP, else `None` (skip).
fn device() -> Option<HostDevice> {
    HostDevice::new(AdapterChoice::Hardware)
        .or_else(|_| HostDevice::new(AdapterChoice::Warp))
        .ok()
}

/// A host buffer standing for `title`, which outlives it.
fn home_of(device: &HostDevice, title: &[u8]) -> HostBuffer {
    let bytes = u64::try_from(title.len()).expect("a length fits a u64");
    // SAFETY: every test drops the home before its title memory.
    unsafe { HostBuffer::new(device.device(), title.as_ptr().addr(), bytes) }
        .expect("a host buffer")
}

/// What the host buffer holds now.
fn held(host: &HostBuffer) -> &[u8] {
    let at: *const u8 = core::ptr::with_exposed_provenance(host.mapped);
    // SAFETY: the mapping is `bytes` long and lives as long as `host`.
    unsafe { core::slice::from_raw_parts(at, host.bytes) }
}

#[test]
fn a_copy_in_writes_the_title_bytes_of_its_range_and_stops_at_the_buffer_end() {
    let Some(device) = device() else {
        return;
    };
    let title = noise(256 << 10, 1);
    let home = home_of(&device, &title);
    assert!(held(&home).iter().all(|&b| b == 0), "zero before a copy");
    // SAFETY: `title` lives.
    assert_eq!(unsafe { home.copy_in(4096, 100) }, 100);
    assert_eq!(&held(&home)[4096..4196], &title[4096..4196]);
    assert!(
        held(&home)[..4096].iter().all(|&b| b == 0),
        "only the range"
    );
    // SAFETY: as above.
    let clipped = unsafe { home.copy_in(250 << 10, 1 << 20) };
    assert_eq!(clipped, 6 << 10, "clipped at the end");
    // SAFETY: as above.
    assert_eq!(unsafe { home.copy_in(256 << 10, 1) }, 0, "past the end");
    // SAFETY: as above.
    assert_eq!(unsafe { home.copy_in(0, home.bytes()) }, home.bytes());
    assert_eq!(held(&home), title.as_slice());
}

#[test]
fn a_change_sample_counts_the_pages_that_differ_and_moves_on_round_the_buffer() {
    let Some(device) = device() else {
        return;
    };
    let mut title = noise(64 << 10, 2);
    let home = home_of(&device, &title);
    // SAFETY: `title` lives, here and below.
    let _ = unsafe { home.copy_in(0, home.bytes()) };
    title[3 * CHANGE_CHUNK + 5] ^= 1;
    title[3 * CHANGE_CHUNK + 9] ^= 1;
    title[13 * CHANGE_CHUNK] ^= 1;
    let chunk = CHANGE_CHUNK as u64;
    // SAFETY: as above.
    assert_eq!(unsafe { home.sample_changes(16 << 10) }, (16 << 10, chunk));
    // SAFETY: as above.
    assert_eq!(unsafe { home.sample_changes(16 << 10) }, (16 << 10, 0));
    // SAFETY: as above.
    let to_end = unsafe { home.sample_changes(48 << 10) };
    assert_eq!(to_end, (32 << 10, chunk), "a sample stops at the end");
    // SAFETY: as above.
    let again = unsafe { home.sample_changes(1) };
    assert_eq!(
        again,
        (chunk, 0),
        "and the next starts again at 0, a page at least"
    );
    // SAFETY: as above.
    let _ = unsafe { home.copy_in(0, home.bytes()) };
    // SAFETY: as above.
    let after = unsafe { home.sample_changes(64 << 10) };
    assert_eq!(
        after,
        (60 << 10, 0),
        "from 4 KiB to the end, copied: none differ"
    );
}

#[test]
fn a_second_copy_in_one_frame_is_a_repeat() {
    let Some(device) = device() else {
        return;
    };
    let title = noise(64 << 10, 3);
    let home = home_of(&device, &title);
    assert!(!home.note_copied(0), "the first copy ever");
    assert!(home.note_copied(0), "again in frame 0");
    assert!(!home.note_copied(1), "frame 1");
    assert!(home.note_copied(1));
    assert!(!home.note_copied(u64::MAX - 1));
}
