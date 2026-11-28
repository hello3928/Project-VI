//! The page table translated programs reach title memory through (`t2,
//! space1`, `next/docs/shader-abi.md`): per 64 KiB title page, the host
//! heap slot of a raw view of the memory holding it and the page's byte
//! offset in that view, or "unmapped".
//!
//! **Which pages.** The table covers [`PAGE_WINDOW_BYTES`] of title
//! addresses from its base, which is fixed when the first title memory is
//! opened as a heap (16 GiB below that memory's 1 GiB boundary, so the
//! console arena around it fits). Programs find a page as
//! `(address - base) >> 16`, the base given in the host constants
//! (`HostConstant::PageBaseLow` and `High`). Memory outside the window is
//! not mapped, counted.
//!
//! **Which views.** Each mapping opened as a heap (`crate::section`) gets
//! raw views of [`VIEW_WINDOW_BYTES`] each (a raw view holds at most 2^27
//! dwords), in fixed slots of the view cache; a page's entry names the
//! view holding it and its offset there. The `y` of an entry is thus the
//! page's offset in its view, which equals its offset in the section for
//! sections up to one view long.
//!
//! The table is a mapped buffer the CPU writes as mappings come and go;
//! it holds 2 words a page, 8 MiB in all.

use std::sync::{Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::ID3D12Device;

use crate::binding::mapped::MappedBuffer;
use crate::descriptor::HostSlot;
use crate::error::Result;

/// The bytes of title memory a page holds.
pub const PAGE_BYTES: u64 = 64 << 10;

/// The title addresses the table covers.
pub const PAGE_WINDOW_BYTES: u64 = 64 << 30;

/// The bytes one raw view of title memory covers.
pub const VIEW_WINDOW_BYTES: u64 = 256 << 20;

/// The most views one mapping takes (4 GiB of views).
pub const MAX_VIEWS_PER_MAPPING: usize = 16;

/// An unmapped page's slot.
pub const UNMAPPED: u32 = u32::MAX;

/// How far below the first memory opened the window starts.
const WINDOW_LEAD: u64 = 16 << 30;

/// The page table.
#[derive(Debug)]
pub struct PageTable {
    buffer: MappedBuffer,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    base: Option<u64>,
    /// Pages refused for lying outside the window.
    outside: u64,
}

impl PageTable {
    /// An empty table on `device`.
    ///
    /// # Errors
    /// What [`MappedBuffer::new`] fails with.
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        let words = usize::try_from(PAGE_WINDOW_BYTES / PAGE_BYTES * 2).unwrap_or(0);
        Ok(Self {
            buffer: MappedBuffer::new(device, words, UNMAPPED)?,
            state: Mutex::new(State::default()),
        })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Its GPU address, for `t2, space1`.
    #[must_use]
    pub fn gpu_address(&self) -> u64 {
        self.buffer.gpu_address()
    }

    /// The title address of its first page, once one was mapped.
    #[must_use]
    pub fn base(&self) -> Option<u64> {
        self.state().base
    }

    /// Pages refused for lying outside the window so far.
    #[must_use]
    pub fn outside(&self) -> u64 {
        self.state().outside
    }

    /// The page index of title address `at`, fixing the base on first use.
    fn page(state: &mut State, at: u64) -> Option<usize> {
        let base = *state
            .base
            .get_or_insert_with(|| (at & !((1 << 30) - 1)).saturating_sub(WINDOW_LEAD));
        let offset = at.checked_sub(base)?;
        (offset < PAGE_WINDOW_BYTES)
            .then(|| usize::try_from(offset / PAGE_BYTES).ok())
            .flatten()
    }

    /// Maps the title memory at `base`, `bytes` long, whose raw views are
    /// `views` (view `i` covering bytes `i * VIEW_WINDOW_BYTES` on).
    pub fn map(&self, base: u64, bytes: u64, views: &[HostSlot]) {
        let pages = bytes.div_ceil(PAGE_BYTES);
        let mut state = self.state();
        for page in 0..pages {
            let offset = page * PAGE_BYTES;
            let view = usize::try_from(offset / VIEW_WINDOW_BYTES).unwrap_or(usize::MAX);
            let (Some(at), Some(slot)) = (Self::page(&mut state, base + offset), views.get(view))
            else {
                state.outside += 1;
                continue;
            };
            let within = u32::try_from(offset % VIEW_WINDOW_BYTES).unwrap_or(0);
            self.buffer.write(at * 2, &[slot.index(), within]);
        }
    }

    /// Unmaps the title memory at `base`, `bytes` long.
    pub fn unmap(&self, base: u64, bytes: u64) {
        let pages = bytes.div_ceil(PAGE_BYTES);
        let mut state = self.state();
        for page in 0..pages {
            if let Some(at) = Self::page(&mut state, base + page * PAGE_BYTES) {
                self.buffer.write(at * 2, &[UNMAPPED, 0]);
            }
        }
    }

    /// The entry of the page holding title address `at`: its view's slot
    /// and offset there, or `None` unmapped.
    #[must_use]
    pub fn entry(&self, at: u64) -> Option<(u32, u32)> {
        let mut state = self.state();
        state.base?;
        let page = Self::page(&mut state, at)?;
        let slot = self.buffer.get(page * 2)?;
        (slot != UNMAPPED).then(|| (slot, self.buffer.get(page * 2 + 1).unwrap_or(0)))
    }
}
