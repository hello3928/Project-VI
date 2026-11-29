//! The memory graphics user data is read from: each stage's 32 dwords of
//! `b0` for one draw, written by the CPU when the draw is recorded and
//! bound as a root CBV (`crate::binding::root`).
//!
//! One mapped buffer of [`RING_BYTES`] is split into blocks of
//! [`BLOCK_BYTES`]. A recording takes a whole block when it needs room
//! ([`UserDataRing::push`]) and stamps it with its epoch; it fills the
//! block itself, 256 bytes a stage (a CBV's alignment), with no lock. A
//! block is free again once the recording of its stamp no longer holds
//! it: its list has completed, or it was discarded. That is the pool's
//! retired epoch reaching the stamp, or, when no block is that old, the
//! stamp missing from the epochs the pool still holds
//! ([`Recordings::held`]): a recording the title keeps open never holds
//! back the blocks of the ones after it. When every block is held, a draw
//! is skipped and counted, never waited for. The blocks and their stamps
//! ([`Blocks`]) serve other per-recording rings the same way.

use std::sync::{Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::ID3D12Device;

use crate::binding::interface::MAX_USER_DATA;
use crate::binding::mapped::MappedBuffer;
use crate::error::{GpuError, Result};
use crate::submit::{CommandPool, MAX_COMMAND_LISTS};

/// The most recordings held at once: one per list.
pub const MAX_HELD: usize = MAX_COMMAND_LISTS as usize;

/// What the ring asks of the recordings that stamp its blocks.
pub trait Recordings {
    /// The highest epoch at or below which no recording is held.
    fn retired(&self) -> u64;
    /// The epochs of the recordings still held, written into `out`.
    fn held<'a>(&self, out: &'a mut [u64; MAX_HELD]) -> &'a [u64];
}

impl Recordings for CommandPool {
    fn retired(&self) -> u64 {
        self.retired_epoch()
    }

    fn held<'a>(&self, out: &'a mut [u64; MAX_HELD]) -> &'a [u64] {
        self.held_epochs(out)
    }
}

/// The ring's size: 1,024 blocks, two for each list the pool holds.
pub const RING_BYTES: usize = 64 << 20;

/// One block: 256 stages' user data.
pub const BLOCK_BYTES: usize = 64 << 10;

/// The room one stage's user data takes: a CBV's alignment.
pub const ENTRY_BYTES: usize = 256;

/// How many blocks there are.
const BLOCKS: usize = RING_BYTES / BLOCK_BYTES;

/// The user-data ring.
#[derive(Debug)]
pub struct UserDataRing {
    buffer: MappedBuffer,
    blocks: Blocks<BLOCKS>,
}

/// The `N` blocks of a ring, each stamped with the epoch of the recording
/// that took it last, and handed out to recordings as they need room.
#[derive(Debug)]
pub struct Blocks<const N: usize> {
    stamps: Mutex<[u64; N]>,
}

/// Where in the ring a recording writes next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    /// The recording's epoch the block was taken for (0: none).
    epoch: u64,
    block: usize,
    used: usize,
}

impl<const N: usize> Default for Blocks<N> {
    fn default() -> Self {
        Self {
            stamps: Mutex::new([0; N]),
        }
    }
}

impl<const N: usize> Blocks<N> {
    fn stamps(&self) -> MutexGuard<'_, [u64; N]> {
        self.stamps.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A free block for the recording of `epoch`, stamped: one whose stamp
    /// is at or below the retired epoch of `recordings`, else one whose
    /// stamp's recording is no longer held.
    fn claim(&self, epoch: u64, recordings: &impl Recordings) -> Option<usize> {
        let retired = recordings.retired();
        let mut stamps = self.stamps();
        let at = stamps.iter().position(|&s| s <= retired).or_else(|| {
            let mut out = [0; MAX_HELD];
            let held = recordings.held(&mut out);
            stamps.iter().position(|s| !held.contains(s))
        })?;
        stamps[at] = epoch;
        Some(at)
    }

    /// Where the recording of `epoch` writes `bytes` next at `cursor`, in
    /// blocks of `block_bytes` (at least `bytes`), taking a block when it
    /// needs one (free as `recordings` say): the byte offset in the ring.
    ///
    /// # Errors
    /// [`GpuError::Full`] (naming the ring `what`) when no block is free.
    ///
    /// # Panics
    /// When `bytes` exceeds `block_bytes`: the caller's entries fit.
    pub fn take(
        &self,
        cursor: &mut Cursor,
        (epoch, recordings): (u64, &impl Recordings),
        (bytes, block_bytes): (usize, usize),
        what: &'static str,
    ) -> Result<usize> {
        debug_assert!(epoch > 0, "recordings have epochs from 1");
        assert!(bytes <= block_bytes, "an entry fits in a block");
        if cursor.epoch != epoch || cursor.used + bytes > block_bytes {
            let block = self.claim(epoch, recordings).ok_or(GpuError::Full {
                what,
                ceiling: N as u64,
            })?;
            *cursor = Cursor {
                epoch,
                block,
                used: 0,
            };
        }
        let offset = cursor.block * block_bytes + cursor.used;
        cursor.used += bytes;
        Ok(offset)
    }

    /// Blocks held by recordings `recordings` still holds, and how many
    /// there are.
    #[must_use]
    pub fn counts(&self, recordings: &impl Recordings) -> (usize, usize) {
        let retired = recordings.retired();
        let mut out = [0; MAX_HELD];
        let held = recordings.held(&mut out);
        let stamps = self.stamps();
        let taken = stamps
            .iter()
            .filter(|&s| *s > retired && held.contains(s))
            .count();
        (taken, N)
    }
}

impl UserDataRing {
    /// The ring on `device`.
    ///
    /// # Errors
    /// What [`MappedBuffer::new`] fails with.
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        Ok(Self {
            buffer: MappedBuffer::new(device, RING_BYTES / 4, 0)?,
            blocks: Blocks::default(),
        })
    }

    /// Writes `data` as one stage's user data for the recording of `epoch`
    /// at `cursor`, taking a block when it needs one (free as
    /// `recordings` say); the GPU address to bind.
    ///
    /// # Errors
    /// [`GpuError::Full`] when no block is free.
    pub fn push(
        &self,
        cursor: &mut Cursor,
        epoch: u64,
        recordings: &impl Recordings,
        data: &[u32; MAX_USER_DATA],
    ) -> Result<u64> {
        let offset = self.blocks.take(
            cursor,
            (epoch, recordings),
            (ENTRY_BYTES, BLOCK_BYTES),
            "the user-data ring",
        )?;
        self.buffer.write(offset / 4, data);
        Ok(self.buffer.gpu_address() + offset as u64)
    }

    /// Blocks held by recordings `recordings` still holds, and how many
    /// there are.
    #[must_use]
    pub fn counts(&self, recordings: &impl Recordings) -> (usize, usize) {
        self.blocks.counts(recordings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Recordings of the epochs in `held`, the lowest held back by none
    /// but itself.
    struct Held(Vec<u64>);

    impl Recordings for Held {
        fn retired(&self) -> u64 {
            self.0.iter().min().map_or(u64::MAX, |e| e - 1)
        }

        fn held<'a>(&self, out: &'a mut [u64; MAX_HELD]) -> &'a [u64] {
            out[..self.0.len()].copy_from_slice(&self.0);
            &out[..self.0.len()]
        }
    }

    #[test]
    fn a_recording_kept_open_holds_its_own_blocks_only() {
        let Ok(host) = crate::HostDevice::new(crate::AdapterChoice::Hardware) else {
            return;
        };
        let ring = UserDataRing::new(host.device()).unwrap();
        let data = [7u32; MAX_USER_DATA];
        // Epoch 2 stays open; every recording after it takes a block and
        // completes, many times the ring's size.
        let mut open = Cursor::default();
        ring.push(&mut open, 2, &Held(vec![2]), &data).unwrap();
        for epoch in 3..(3 + 4 * BLOCKS as u64) {
            let mut cursor = Cursor::default();
            let held = Held(vec![2, epoch]);
            ring.push(&mut cursor, epoch, &held, &data)
                .unwrap_or_else(|e| panic!("epoch {epoch}: {e}"));
        }
        assert_eq!(ring.counts(&Held(vec![2])), (1, BLOCKS), "the open one's");
        // While every block is held by a recording, none is free: each of
        // as many recordings as there are lists takes two.
        let all: Vec<u64> = (2..2 + MAX_HELD as u64).collect();
        let ring = UserDataRing::new(host.device()).unwrap();
        let per_block = BLOCK_BYTES / ENTRY_BYTES;
        for &epoch in &all {
            let mut cursor = Cursor::default();
            for _ in 0..=per_block {
                ring.push(&mut cursor, epoch, &Held(vec![2]), &data)
                    .unwrap();
            }
        }
        assert_eq!(MAX_HELD * 2, BLOCKS);
        let mut late = Cursor::default();
        let held = Held(all.clone());
        assert!(ring.push(&mut late, 999, &held, &data).is_err());
    }
}
