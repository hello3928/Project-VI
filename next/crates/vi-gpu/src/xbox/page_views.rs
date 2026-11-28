//! The page table's views: each mapping of title memory opened as a heap
//! (`crate::section`) gets raw views of itself in fixed slots of the
//! device's view cache, and its pages in the page table
//! (`crate::binding::page_table`), for as long as it is open. So does a
//! title buffer with a copied home (`crate::buffer`) that starts on a
//! page, for as long as it lives: a program that reads its memory through
//! the page table reads the copy, which the lists that read it copy in
//! when they are submitted. One that starts inside a page is not mapped
//! (a page's view would begin before the buffer).
//!
//! When a mapping is forgotten its pages are unmapped at once and its
//! slots are kept for the lists in flight then, until each has passed the
//! epoch it was forgotten at (`crate::submit::reclaim`): they may have
//! read the page table before the unmap. No other list can name them: a
//! recording reaches them only through the page table, which the GPU
//! reads when it runs the list, and which no longer names them. No D3D12
//! call is made with a lock held: slots are claimed under the cache's
//! lock, the views written after.

use std::sync::{Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BUFFER_UAV, D3D12_BUFFER_UAV_FLAG_RAW, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

use crate::binding::page_table::{MAX_VIEWS_PER_MAPPING, PageTable, VIEW_WINDOW_BYTES};
use crate::descriptor::{CacheKind, HostSlot};
use crate::error::Result;
use crate::section::{MAX_SECTION_HEAPS, SectionBuffer};
use crate::submit::{CommandPool, Holders, Stamp};
use crate::xbox::gpu::Gpu;

/// One mapping's views.
#[derive(Clone, Copy, Debug)]
struct Views {
    base: u64,
    slots: [Option<HostSlot>; MAX_VIEWS_PER_MAPPING],
}

/// The page table and the views its entries name.
#[derive(Debug)]
pub(crate) struct PageViews {
    table: PageTable,
    open: Mutex<Vec<Views>>,
    /// Forgotten mappings' views, stamped with the epoch they were
    /// forgotten at and the lists in flight then.
    dying: Mutex<Vec<(Stamp, Views)>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl PageViews {
    /// An empty table on `device`.
    ///
    /// # Errors
    /// What [`PageTable::new`] fails with.
    pub(crate) fn new(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Result<Self> {
        Ok(Self {
            table: PageTable::new(device)?,
            open: Mutex::new(Vec::with_capacity(MAX_SECTION_HEAPS)),
            dying: Mutex::new(Vec::with_capacity(MAX_SECTION_HEAPS)),
        })
    }

    /// The page table.
    pub(crate) fn table(&self) -> &PageTable {
        &self.table
    }

    /// Views and maps the newly opened `buffer`.
    pub(crate) fn opened(&self, gpu: &Gpu, buffer: &SectionBuffer) {
        self.map(gpu, buffer.resource(), buffer.base(), buffer.bytes());
    }

    /// Views and maps `resource`, which holds the title memory at `base`,
    /// `bytes` long, from its first byte.
    pub(crate) fn map(&self, gpu: &Gpu, resource: &ID3D12Resource, base: u64, bytes: u64) {
        let count = usize::try_from(bytes.div_ceil(VIEW_WINDOW_BYTES)).unwrap_or(0);
        let mut views = Views {
            base,
            slots: [None; MAX_VIEWS_PER_MAPPING],
        };
        {
            let mut cache = gpu.cache(CacheKind::Views);
            for slot in views.slots.iter_mut().take(count) {
                *slot = cache.claim_fixed();
            }
        }
        if count > MAX_VIEWS_PER_MAPPING || views.slots[..count].iter().any(Option::is_none) {
            tracing::warn!(base, "no room to view title memory; not mapped");
            free(gpu, &views);
            return;
        }
        let mut slots = [HostSlot::from_index(0); MAX_VIEWS_PER_MAPPING];
        for (i, slot) in views.slots[..count].iter().flatten().enumerate() {
            write_view(gpu, resource, bytes, i, *slot);
            slots[i] = *slot;
        }
        self.table.map(base, bytes, &slots[..count]);
        let mut open = lock(&self.open);
        if open.len() < open.capacity() {
            open.push(views);
        }
    }

    /// Unmaps the forgotten `buffer`; its views go once the lists of
    /// `pool` in flight now pass `epoch`.
    pub(crate) fn forgotten(&self, buffer: &SectionBuffer, epoch: u64, pool: &CommandPool) {
        self.unmap(buffer.base(), buffer.bytes(), epoch, pool);
    }

    /// Unmaps the title memory at `base`, `bytes` long, mapped by
    /// [`PageViews::map`]; its views go once the lists of `pool` in flight
    /// now pass `epoch`.
    pub(crate) fn unmap(&self, base: u64, bytes: u64, epoch: u64, pool: &CommandPool) {
        self.table.unmap(base, bytes);
        // Read after the unmap: a list submitted later reads the new table.
        let stamp = Stamp::new(epoch, pool.in_flight());
        let views = {
            let mut open = lock(&self.open);
            let at = open.iter().position(|v| v.base == base);
            at.map(|at| open.swap_remove(at))
        };
        if let Some(views) = views {
            let mut dying = lock(&self.dying);
            if dying.len() < dying.capacity() {
                dying.push((stamp, views));
            }
        }
    }

    /// Mappings viewed, and forgotten ones whose views are kept.
    pub(crate) fn counts(&self) -> (usize, usize) {
        (lock(&self.open).len(), lock(&self.dying).len())
    }

    /// Frees the views of forgotten mappings `holders` frees.
    pub(crate) fn retire(&self, gpu: &Gpu, holders: &Holders) {
        let mut done = [None; 16];
        let mut n = 0;
        {
            let mut dying = lock(&self.dying);
            let mut at = 0;
            while at < dying.len() && n < done.len() {
                if holders.frees(dying[at].0) {
                    done[n] = Some(dying.swap_remove(at).1);
                    n += 1;
                } else {
                    at += 1;
                }
            }
        }
        for views in done.iter().flatten() {
            free(gpu, views);
        }
    }
}

/// Gives back `views`' slots.
fn free(gpu: &Gpu, views: &Views) {
    let mut cache = gpu.cache(CacheKind::Views);
    for slot in views.slots.iter().flatten() {
        cache.free_fixed(*slot);
    }
}

/// Writes raw view `window` of `resource` (`bytes` long) at fixed `slot`.
fn write_view(gpu: &Gpu, resource: &ID3D12Resource, bytes: u64, window: usize, slot: HostSlot) {
    let first = window as u64 * VIEW_WINDOW_BYTES;
    let words = (bytes - first).min(VIEW_WINDOW_BYTES) / 4;
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: first / 4,
                NumElements: u32::try_from(words).unwrap_or(0),
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    };
    let at = gpu.cache(CacheKind::Views).cpu_handle(slot);
    // SAFETY: a raw view inside a live buffer that allows unordered
    // access, into a fixed slot this mapping holds and no list reads yet.
    unsafe {
        gpu.device().CreateUnorderedAccessView(
            resource,
            None::<&ID3D12Resource>,
            Some(&raw const desc),
            at,
        );
    }
}
