//! The memory graphics user data is read from: each stage's 32 dwords of
//! `b0` for one draw, written by the CPU when the draw is recorded and
//! bound as a root CBV (`crate::binding::root`).
//!
//! One mapped buffer of [`RING_BYTES`] is split into blocks of
//! [`BLOCK_BYTES`]. A recording takes a whole block when it needs room
//! ([`UserDataRing::claim`]) and stamps it with its epoch; it fills the
//! block itself, 256 bytes a stage (a CBV's alignment), with no lock. A
//! block is free again once the pool's retired epoch reaches its stamp:
//! every list that read it has completed. When every block is held, a
//! draw is skipped and counted, never waited for.

use std::sync::{Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::ID3D12Device;

use crate::binding::interface::MAX_USER_DATA;
use crate::binding::mapped::MappedBuffer;
use crate::error::{GpuError, Result};

/// The ring's size: 128 blocks.
pub const RING_BYTES: usize = 8 << 20;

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
    /// Each block's stamp: the epoch of the recording that took it last.
    stamps: Mutex<[u64; BLOCKS]>,
}

/// Where in the ring a recording writes next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    /// The recording's epoch the block was taken for (0: none).
    epoch: u64,
    block: usize,
    used: usize,
}

impl UserDataRing {
    /// The ring on `device`.
    ///
    /// # Errors
    /// What [`MappedBuffer::new`] fails with.
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        Ok(Self {
            buffer: MappedBuffer::new(device, RING_BYTES / 4, 0)?,
            stamps: Mutex::new([0; BLOCKS]),
        })
    }

    fn stamps(&self) -> MutexGuard<'_, [u64; BLOCKS]> {
        self.stamps.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A free block for the recording of `epoch`, stamped; `retired` is the
    /// pool's retired epoch.
    fn claim(&self, epoch: u64, retired: u64) -> Option<usize> {
        let mut stamps = self.stamps();
        let at = stamps.iter().position(|&s| s <= retired)?;
        stamps[at] = epoch;
        Some(at)
    }

    /// Writes `data` as one stage's user data for the recording of `epoch`
    /// at `cursor`, taking a block when it needs one; the GPU address to
    /// bind, or `None` when every block is held.
    ///
    /// # Errors
    /// [`GpuError::Full`] when no block is free.
    pub fn push(
        &self,
        cursor: &mut Cursor,
        epoch: u64,
        retired: u64,
        data: &[u32; MAX_USER_DATA],
    ) -> Result<u64> {
        debug_assert!(epoch > 0, "recordings have epochs from 1");
        if cursor.epoch != epoch || cursor.used + ENTRY_BYTES > BLOCK_BYTES {
            let block = self.claim(epoch, retired).ok_or(GpuError::Full {
                what: "the user-data ring",
                ceiling: BLOCKS as u64,
            })?;
            *cursor = Cursor {
                epoch,
                block,
                used: 0,
            };
        }
        let offset = cursor.block * BLOCK_BYTES + cursor.used;
        self.buffer.write(offset / 4, data);
        cursor.used += ENTRY_BYTES;
        Ok(self.buffer.gpu_address() + offset as u64)
    }

    /// Blocks held by recordings past `retired`, and how many there are.
    #[must_use]
    pub fn counts(&self, retired: u64) -> (usize, usize) {
        let held = self.stamps().iter().filter(|&&s| s > retired).count();
        (held, BLOCKS)
    }
}
