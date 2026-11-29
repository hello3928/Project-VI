//! Where the vertex buffer tables of draws are written
//! (`crate::binding::vertex_table`): title memory the page table maps, so
//! a vertex program loads its entries at the address the host passes as
//! the console would.
//!
//! **What we do.** The device takes [`POOL_BYTES`] of graphics memory
//! (`XMemAllocDefault`) when its first raw vertex program is made, and
//! opens it as a heap, which maps its pages in the page table; memory
//! that does not open as one is let go, and no table is written. The pool
//! is split into [`TABLE_BLOCKS`] blocks, which recordings take and stamp
//! as they do the user-data ring's (`crate::binding::ring::Blocks`): a
//! block is free again once the recording that took it no longer holds
//! it. The CPU writes each table when its draw is recorded; the GPU reads
//! it when the list runs. A table's address keeps below 2^40, as programs
//! keep only 8 bits of its high dword; a pool past that is not used.
//! When every block is held, the draw is skipped and counted.

use crate::binding::ring::{Blocks, Cursor, Recordings};
use crate::binding::vertex_table::MAX_TABLE_BYTES;
use crate::buffer::BufferHome;
use crate::error::Result;
use crate::xbox::gpu::Gpu;
use crate::xbox::hle::{Allocator, TitleAllocation};
use crate::xbox::layout::KIB_64;

/// One block: eight of the largest tables.
pub(crate) const TABLE_BLOCK_BYTES: usize = 4 << 10;

/// How many blocks there are: two for each list the pool holds.
pub(crate) const TABLE_BLOCKS: usize = 1024;

/// The pool's size.
pub(crate) const POOL_BYTES: usize = TABLE_BLOCK_BYTES * TABLE_BLOCKS;

/// Every table starts on this many bytes.
const TABLE_ALIGNMENT: usize = 16;

/// The addresses a vertex program's table address can hold: it keeps 8
/// bits of its high dword.
pub(crate) const TABLE_ADDRESS_LIMIT: u64 = 1 << 40;

const _: () = assert!(MAX_TABLE_BYTES <= TABLE_BLOCK_BYTES);

/// The pool of vertex buffer tables.
#[derive(Debug)]
pub(crate) struct VertexTables {
    /// The memory opened as a heap, held so its pages stay mapped;
    /// dropped before the memory.
    _home: BufferHome,
    memory: TitleAllocation,
    blocks: Blocks<TABLE_BLOCKS>,
}

impl VertexTables {
    /// The pool, in graphics memory `gpu` opens as a heap; `None` (logged)
    /// when the memory cannot be had, does not open as one, or lies where
    /// a program cannot address it.
    pub(crate) fn new(gpu: &Gpu) -> Option<Self> {
        let bytes = POOL_BYTES as u64;
        let Some(memory) = TitleAllocation::new(Allocator::System, bytes, KIB_64) else {
            tracing::warn!("no memory for vertex buffer tables; vertex table draws are skipped");
            return None;
        };
        if memory.address() + bytes > TABLE_ADDRESS_LIMIT {
            tracing::warn!(
                address = memory.address(),
                "vertex buffer table memory lies past 2^40; vertex table draws are skipped"
            );
            return None;
        }
        let home = gpu.make_buffer_home(memory.address(), bytes)?;
        if !matches!(home, BufferHome::Section { .. }) {
            tracing::warn!(
                "vertex buffer table memory does not open as a heap; vertex table draws are skipped"
            );
            return None;
        }
        Some(Self {
            _home: home,
            memory,
            blocks: Blocks::default(),
        })
    }

    /// Writes `words` as one draw's table for the recording of `epoch` at
    /// `cursor`, taking a block when it needs one (free as `recordings`
    /// say): the table's title GPU address.
    ///
    /// # Errors
    /// [`crate::GpuError::Full`] when no block is free.
    pub(crate) fn push(
        &self,
        cursor: &mut Cursor,
        (epoch, recordings): (u64, &impl Recordings),
        words: &[u32],
    ) -> Result<u64> {
        let bytes = (4 * words.len()).next_multiple_of(TABLE_ALIGNMENT);
        assert!(bytes <= MAX_TABLE_BYTES, "a table has at most 32 entries");
        let offset = self.blocks.take(
            cursor,
            (epoch, recordings),
            (bytes, TABLE_BLOCK_BYTES),
            "the vertex buffer table pool",
        )?;
        debug_assert!(offset + bytes <= POOL_BYTES, "blocks lie in the pool");
        let at = usize::try_from(self.memory.address()).unwrap_or(0) + offset;
        // SAFETY: `at` and the `bytes` after it lie in the pool's memory,
        // which it owns and which stays allocated while it lives (`take`
        // hands out whole entries within its blocks); the block is this
        // recording's, which nothing else writes and which the GPU reads
        // only once the recording runs; the address is 16-byte aligned.
        unsafe {
            core::ptr::with_exposed_provenance_mut::<u32>(at)
                .copy_from_nonoverlapping(words.as_ptr(), words.len());
        }
        Ok(self.memory.address() + offset as u64)
    }

    /// The pool's first byte's title GPU address.
    #[cfg(test)]
    pub(crate) fn address(&self) -> u64 {
        self.memory.address()
    }

    /// Blocks held by recordings `recordings` still holds, and how many
    /// there are.
    pub(crate) fn counts(&self, recordings: &impl Recordings) -> (usize, usize) {
        self.blocks.counts(recordings)
    }
}
