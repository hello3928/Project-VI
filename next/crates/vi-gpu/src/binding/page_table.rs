//! The page table translated programs reach title memory through (`t2,
//! space1`, `next/docs/shader-abi.md`): per 64 KiB title page, the host
//! heap slot of a raw view of the memory holding it and the page's byte
//! offset in that view, or "unmapped".
//!
//! **Which pages.** Console memory has two arenas: one below 4 GiB, for
//! 32-bit addresses, and a large one above. The table's first
//! [`LOW_PAGES`] entries are the pages below [`LOW_BYTES`], found as
//! `address >> 16`. The entries after them cover [`PAGE_WINDOW_BYTES`] of
//! the addresses above from a base, which is fixed when the first memory
//! above [`LOW_BYTES`] is opened as a heap (64 GiB below that memory's
//! 1 GiB boundary, so the 64 GiB arena fits wherever in it that memory
//! lies), found as `(address - base) >> 16` past [`LOW_PAGES`], the base
//! given in the host constants (`HostConstant::PageBaseLow` and `High`).
//! Memory above the window, or below it and not below [`LOW_BYTES`], is
//! not mapped: it reads as 0, is counted, and is logged at most once a
//! second.
//!
//! **Which views.** Each mapping opened as a heap (`crate::section`) gets
//! raw views of [`VIEW_WINDOW_BYTES`] each (a raw view holds at most 2^27
//! dwords), in fixed slots of the view cache; a page's entry names the
//! view holding it and its offset there. The `y` of an entry is thus the
//! page's offset in its view, which equals its offset in the section for
//! sections up to one view long.
//!
//! The table is a mapped buffer the CPU writes as mappings come and go;
//! it holds 2 words a page, 17 MiB in all.

use std::sync::{Mutex, MutexGuard, PoisonError};

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

use crate::binding::mapped::MappedBuffer;
use crate::descriptor::HostSlot;
use crate::error::Result;

/// The bytes of title memory a page holds.
pub const PAGE_BYTES: u64 = 64 << 10;

/// The end of the addresses the table's low entries cover: the console's
/// arena for 32-bit addresses lies below it.
pub const LOW_BYTES: u64 = 4 << 30;

/// The table's low entries, at its start.
pub const LOW_PAGES: u64 = LOW_BYTES / PAGE_BYTES;

/// The title addresses above [`LOW_BYTES`] the table covers.
pub const PAGE_WINDOW_BYTES: u64 = 132 << 30;

/// The base programs are given before any memory above [`LOW_BYTES`] is
/// mapped: past every title address, so none is in its window.
pub const NO_BASE: u64 = 1 << 40;

/// The bytes one raw view of title memory covers.
pub const VIEW_WINDOW_BYTES: u64 = 256 << 20;

/// The most views one mapping takes (4 GiB of views).
pub const MAX_VIEWS_PER_MAPPING: usize = 16;

/// An unmapped page's slot.
pub const UNMAPPED: u32 = u32::MAX;

/// How far below the first memory opened the window starts.
const WINDOW_LEAD: u64 = 64 << 30;

/// The large arena's size: whichever part of it is mapped first, the rest
/// is in the window.
const ARENA_BYTES: u64 = 64 << 30;
const _: () = assert!(
    WINDOW_LEAD >= ARENA_BYTES && PAGE_WINDOW_BYTES >= WINDOW_LEAD + ARENA_BYTES + (1 << 30)
);

/// Memory whose pages fall outside the table.
static OUTSIDE: RateLimited =
    RateLimited::new("title memory lies outside the page table; programs read it as 0");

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
        let pages = LOW_PAGES + PAGE_WINDOW_BYTES / PAGE_BYTES;
        let words = usize::try_from(pages * 2).unwrap_or(0);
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

    /// The title address the entries past the low ones start at;
    /// [`NO_BASE`] until memory above [`LOW_BYTES`] is mapped.
    #[must_use]
    pub fn base(&self) -> u64 {
        self.state().base.unwrap_or(NO_BASE)
    }

    /// Pages refused for lying outside the window so far.
    #[must_use]
    pub fn outside(&self) -> u64 {
        self.state().outside
    }

    /// The page index of title address `at`, above [`LOW_BYTES`] from
    /// `base`.
    fn page(base: Option<u64>, at: u64) -> Option<usize> {
        let page = if at < LOW_BYTES {
            at / PAGE_BYTES
        } else {
            let offset = at.checked_sub(base?)?;
            (offset < PAGE_WINDOW_BYTES).then_some(LOW_PAGES + offset / PAGE_BYTES)?
        };
        usize::try_from(page).ok()
    }

    /// The base of the window that holds `at`, fixed by the first address
    /// above [`LOW_BYTES`] asked for.
    fn fix_base(state: &mut State, at: u64) -> Option<u64> {
        if at >= LOW_BYTES && state.base.is_none() {
            state.base = Some((at & !((1 << 30) - 1)).saturating_sub(WINDOW_LEAD));
        }
        state.base
    }

    /// Maps the title memory at `base`, `bytes` long, whose raw views are
    /// `views` (view `i` covering bytes `i * VIEW_WINDOW_BYTES` on).
    pub fn map(&self, base: u64, bytes: u64, views: &[HostSlot]) {
        let pages = bytes.div_ceil(PAGE_BYTES);
        let mut outside = 0;
        let (window, total) = {
            let mut state = self.state();
            for page in 0..pages {
                let offset = page * PAGE_BYTES;
                let view = usize::try_from(offset / VIEW_WINDOW_BYTES).unwrap_or(usize::MAX);
                let window = Self::fix_base(&mut state, base + offset);
                let (Some(at), Some(slot)) = (Self::page(window, base + offset), views.get(view))
                else {
                    outside += 1;
                    continue;
                };
                let within = u32::try_from(offset % VIEW_WINDOW_BYTES).unwrap_or(0);
                self.buffer.write(at * 2, &[slot.index(), within]);
            }
            state.outside += outside;
            (state.base, state.outside)
        };
        if outside > 0
            && let Some(count) = OUTSIDE.tick()
        {
            tracing::warn!(
                count,
                base = format_args!("{base:#x}"),
                bytes,
                outside,
                total,
                window = format_args!("{:#x}", window.unwrap_or(NO_BASE)),
                "{}",
                OUTSIDE.message()
            );
        }
    }

    /// Unmaps the title memory at `base`, `bytes` long.
    pub fn unmap(&self, base: u64, bytes: u64) {
        let pages = bytes.div_ceil(PAGE_BYTES);
        let state = self.state();
        for page in 0..pages {
            if let Some(at) = Self::page(state.base, base + page * PAGE_BYTES) {
                self.buffer.write(at * 2, &[UNMAPPED, 0]);
            }
        }
    }

    /// The entry of the page holding title address `at`: its view's slot
    /// and offset there, or `None` unmapped.
    #[must_use]
    pub fn entry(&self, at: u64) -> Option<(u32, u32)> {
        let page = Self::page(self.state().base, at)?;
        let slot = self.buffer.get(page * 2)?;
        (slot != UNMAPPED).then(|| (slot, self.buffer.get(page * 2 + 1).unwrap_or(0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AdapterChoice, HostDevice};

    /// An address of the 32-bit arena, and one of the large arena.
    const LOW: u64 = 0x1EF9_0000;
    const HIGH: u64 = 0x10_2660_0000;

    fn table() -> Option<PageTable> {
        let host = HostDevice::new(AdapterChoice::Hardware)
            .or_else(|_| HostDevice::new(AdapterChoice::Warp));
        let Ok(host) = host else {
            eprintln!("skipped: no D3D12 device");
            return None;
        };
        Some(PageTable::new(host.device()).expect("a page table"))
    }

    #[test]
    fn both_arenas_are_in_the_table_whichever_is_mapped_first() {
        for order in [[HIGH, LOW], [LOW, HIGH]] {
            let Some(table) = table() else {
                return;
            };
            for (slot, at) in (7..).zip(order) {
                table.map(at, 2 * PAGE_BYTES, &[HostSlot::from_index(slot)]);
            }
            for (slot, at) in (7..).zip(order) {
                assert_eq!(table.entry(at), Some((slot, 0)), "{order:x?}: {at:#x}");
                assert_eq!(
                    table.entry(at + PAGE_BYTES + 5),
                    Some((slot, 0x1_0000)),
                    "{order:x?}: {at:#x}"
                );
                assert_eq!(table.entry(at + 2 * PAGE_BYTES), None, "{at:#x}");
            }
            assert_eq!(table.outside(), 0, "{order:x?}");
            table.unmap(LOW, 2 * PAGE_BYTES);
            assert_eq!(table.entry(LOW), None, "unmapped");
            assert!(table.entry(HIGH).is_some(), "and the other arena not");
        }
    }

    #[test]
    fn the_whole_large_arena_is_in_the_table_whichever_part_is_mapped_first() {
        let start = 0x7_1234_0000;
        let end = start + ARENA_BYTES - PAGE_BYTES;
        for order in [[start, end], [end, start]] {
            let Some(table) = table() else {
                return;
            };
            for (slot, at) in (1..).zip(order) {
                table.map(at, PAGE_BYTES, &[HostSlot::from_index(slot)]);
            }
            for (slot, at) in (1..).zip(order) {
                assert_eq!(table.entry(at), Some((slot, 0)), "{order:x?}: {at:#x}");
            }
            assert_eq!(table.outside(), 0);
        }
    }

    #[test]
    fn memory_past_the_window_is_counted_and_not_mapped() {
        let Some(table) = table() else {
            return;
        };
        table.map(HIGH, PAGE_BYTES, &[HostSlot::from_index(1)]);
        let past = HIGH + 2 * PAGE_WINDOW_BYTES;
        table.map(past, 3 * PAGE_BYTES, &[HostSlot::from_index(2)]);
        assert_eq!(table.outside(), 3);
        assert_eq!(table.entry(past), None);
        assert!(table.entry(HIGH).is_some());
    }
}
