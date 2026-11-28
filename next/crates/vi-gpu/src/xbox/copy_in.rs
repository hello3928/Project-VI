//! What copying title bytes into copied homes costs (`crate::buffer`,
//! [`crate::xbox::gpu::Gpu::copy_in`]): per frame, the copies made, the
//! buffers they were of, their bytes by size class, the copies of a
//! buffer already copied that frame, and, while `PVI_FRAME_TIMING` is on,
//! how much of a sample of the bytes copied differed from what the home
//! held. One line every [`COPY_LINE_INTERVAL_MS`], at a present, so a run
//! shows where the copy-in time goes and what a smaller copy could save.
//!
//! Comparing all of a buffer costs as much as copying it (both read at
//! the memory's bandwidth), so the change is sampled: each copy compares
//! [`SAMPLE_BYTES`] from where the buffer's last sample ended, and a
//! buffer copied every frame is compared whole over `bytes / SAMPLE_BYTES`
//! frames.
//!
//! Nothing here allocates or locks: every count is an atomic, swapped to
//! zero when the line is logged.

use std::sync::atomic::{AtomicU64, Ordering};

use vi_core::RateLimited;

/// How often the line is logged.
pub(crate) const COPY_LINE_INTERVAL_MS: u64 = 10_000;

/// The bytes of a copy compared with the home before it, while timing.
pub(crate) const SAMPLE_BYTES: usize = 1 << 20;

/// The upper bounds of the size classes but the last, in bytes: below
/// 64 KiB, 1 MiB, 16 MiB, 64 MiB, and the rest.
const CLASS_BOUNDS: [u64; 4] = [64 << 10, 1 << 20, 16 << 20, 64 << 20];

/// Size classes.
const CLASSES: usize = CLASS_BOUNDS.len() + 1;

/// One copy in, as [`CopyInCounts::add`] counts it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopyNote {
    /// The buffer's size.
    pub(crate) bytes: u64,
    /// The bytes written into the home.
    pub(crate) copied: u64,
    /// The bytes compared with the home before the copy.
    pub(crate) sampled: u64,
    /// Of those, the bytes in runs that differed.
    pub(crate) changed: u64,
    /// Whether the buffer was copied in already this frame.
    pub(crate) repeat: bool,
}

/// The size class of a buffer of `bytes`.
fn class_of(bytes: u64) -> usize {
    CLASS_BOUNDS
        .iter()
        .position(|&bound| bytes < bound)
        .unwrap_or(CLASS_BOUNDS.len())
}

/// The counts since the last line, and the line.
#[derive(Debug)]
pub(crate) struct CopyInCounts {
    /// Copies of a buffer looked at (copied or found unchanged).
    copies: AtomicU64,
    /// Of those, copies of a buffer copied already in the same frame.
    repeats: AtomicU64,
    /// The looked-at buffers' bytes together.
    bytes: AtomicU64,
    /// The bytes written into homes.
    copied: AtomicU64,
    /// The bytes compared with their home before a copy.
    sampled: AtomicU64,
    /// Of those, the bytes in runs that differed.
    changed: AtomicU64,
    /// Copies per size class.
    class_copies: [AtomicU64; CLASSES],
    /// Bytes per size class.
    class_bytes: [AtomicU64; CLASSES],
    line: RateLimited,
}

impl Default for CopyInCounts {
    fn default() -> Self {
        Self {
            copies: AtomicU64::new(0),
            repeats: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            copied: AtomicU64::new(0),
            sampled: AtomicU64::new(0),
            changed: AtomicU64::new(0),
            class_copies: [const { AtomicU64::new(0) }; CLASSES],
            class_bytes: [const { AtomicU64::new(0) }; CLASSES],
            line: RateLimited::with_interval_ms(
                "copied homes copied in, per frame",
                COPY_LINE_INTERVAL_MS,
            ),
        }
    }
}

/// What [`CopyInCounts::take`] gives: totals since the last take.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopyInTally {
    pub(crate) copies: u64,
    pub(crate) repeats: u64,
    pub(crate) bytes: u64,
    pub(crate) copied: u64,
    pub(crate) sampled: u64,
    pub(crate) changed: u64,
    pub(crate) class_copies: [u64; CLASSES],
    pub(crate) class_bytes: [u64; CLASSES],
}

impl CopyInCounts {
    /// Counts one copy in.
    pub(crate) fn add(&self, note: CopyNote) {
        self.copies.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(note.bytes, Ordering::Relaxed);
        self.copied.fetch_add(note.copied, Ordering::Relaxed);
        self.sampled.fetch_add(note.sampled, Ordering::Relaxed);
        self.changed.fetch_add(note.changed, Ordering::Relaxed);
        if note.repeat {
            self.repeats.fetch_add(1, Ordering::Relaxed);
        }
        let class = class_of(note.bytes);
        self.class_copies[class].fetch_add(1, Ordering::Relaxed);
        self.class_bytes[class].fetch_add(note.bytes, Ordering::Relaxed);
    }

    /// The totals since the last take; every count starts again.
    pub(crate) fn take(&self) -> CopyInTally {
        let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
        CopyInTally {
            copies: take(&self.copies),
            repeats: take(&self.repeats),
            bytes: take(&self.bytes),
            copied: take(&self.copied),
            sampled: take(&self.sampled),
            changed: take(&self.changed),
            class_copies: self.class_copies.each_ref().map(take),
            class_bytes: self.class_bytes.each_ref().map(take),
        }
    }

    /// A frame was presented: logs the line when one is due, with the
    /// counts since the last one per frame.
    pub(crate) fn presented(&self) {
        let Some(frames) = self.line.tick() else {
            return;
        };
        let t = self.take();
        let per_frame = |n: u64| n / frames.max(1);
        let kib = |n: u64| per_frame(n) >> 10;
        let [c0, c1, c2, c3, c4] = t.class_copies.map(per_frame);
        let [b0, b1, b2, b3, b4] = t.class_bytes.map(kib);
        tracing::info!(
            frames,
            copies = per_frame(t.copies),
            buffers = per_frame(t.copies - t.repeats),
            repeats = per_frame(t.repeats),
            kib = kib(t.bytes),
            copied_kib = kib(t.copied),
            sampled_kib = kib(t.sampled),
            changed_kib = kib(t.changed),
            classes = format_args!(
                "<64K {c0}/{b0} <1M {c1}/{b1} <16M {c2}/{b2} <64M {c3}/{b3} more {c4}/{b4}"
            ),
            "{}",
            self.line.message()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_are_counted_by_size_class_and_repeats_apart() {
        let counts = CopyInCounts::default();
        counts.add(CopyNote {
            bytes: 4 << 10,
            copied: 4 << 10,
            ..CopyNote::default()
        });
        counts.add(CopyNote {
            bytes: 32 << 20,
            copied: 32 << 20,
            sampled: 1 << 20,
            changed: 8 << 10,
            repeat: false,
        });
        counts.add(CopyNote {
            bytes: 32 << 20,
            copied: 4 << 10,
            sampled: 1 << 20,
            changed: 4 << 10,
            repeat: true,
        });
        let t = counts.take();
        assert_eq!((t.copies, t.repeats), (3, 1));
        assert_eq!(t.bytes, (4 << 10) + (64 << 20));
        assert_eq!(t.copied, (4 << 10) + (32 << 20) + (4 << 10));
        assert_eq!((t.sampled, t.changed), (2 << 20, 12 << 10));
        assert_eq!(t.class_copies, [1, 0, 0, 2, 0]);
        assert_eq!(t.class_bytes[3], 64 << 20);
        assert_eq!(counts.take(), CopyInTally::default(), "a take starts again");
    }

    #[test]
    fn size_classes_end_below_their_bounds() {
        assert_eq!(class_of(0), 0);
        assert_eq!(class_of((64 << 10) - 1), 0);
        assert_eq!(class_of(64 << 10), 1);
        assert_eq!(class_of(64 << 20), 4);
        assert_eq!(class_of(u64::MAX), 4);
    }
}
