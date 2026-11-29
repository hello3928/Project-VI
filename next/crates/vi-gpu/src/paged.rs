//! The zero-copy home of a title buffer that lies in physical pages
//! ([`PagedBuffer`]): the buffer is a few runs of pages, each showing
//! consecutive pages of one section (`vi_memory::console::SectionRun`),
//! and each run is a heap of its own, opened from a view of that part of
//! its section (`vi_memory::Section::view`, `OpenExistingHeapFromAddress`)
//! with a buffer placed over it. The GPU reads and writes the title's
//! bytes through them, as through a mapping opened as a heap
//! (`crate::section`).
//!
//! Why runs and not one host resource: a buffer in physical pages is one
//! view per page of `vi-memory`'s sections, so it opens as no heap, and
//! the host refuses to map a reserved resource's tiles onto heaps opened
//! from title memory (cross-adapter shared heaps: the device is removed,
//! `section_tiles_tests.rs`). A range inside one run is one host buffer at
//! an offset; a range across two runs is not one host resource.
//!
//! So the home keeps a copy as well ([`HostBuffer`]), which nothing fills
//! until something needs it: what reads the buffer asks for a range
//! ([`PagedBuffer::place`]) and gets its run, or, for a range across runs,
//! the copy, which from then on is copied in before every submission that
//! uses the buffer, as a copied home is. The page table maps each run's
//! pages to the run (`crate::xbox::page_views`), so programs reading by
//! address read the title's pages wherever they lie.
//!
//! **Remaps.** The runs hold while what the buffer's pages show does not
//! change; console memory counts the views it unmaps
//! (`vi_memory::console::ViewChanges`), and before each submission a
//! changed count has the runs of every paged home looked up again
//! (`crate::xbox::gpu::Gpu::copy_in`). A home whose pages moved is stale:
//! from then on it is its copy, as a copied home, and its views are made
//! again. Commands recorded before the remap was seen still read the runs
//! as they were.
//!
//! What this does not do: open more than [`MAX_RUNS`] runs (such a
//! buffer is a copied home), or copy GPU writes into the copy back to
//! title memory.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use vi_memory::console::SectionRun;
use vi_memory::{Section, SectionView};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Device3,
    ID3D12Heap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use crate::buffer::HostBuffer;
use crate::error::{GpuError, Result};
use crate::xbox::resources::ResourceKey;

/// The most runs a paged home opens; a buffer in more is a copied home.
pub const MAX_RUNS: usize = 16;

/// One run: a view of part of a section, the heap opened from it, and
/// the buffer placed over all of it.
#[derive(Debug)]
pub struct RunHeap {
    // Released in this order: the buffer, the heap it is placed in, the
    // view the heap was opened from.
    buffer: ID3D12Resource,
    heap: ID3D12Heap,
    view: SectionView,
    /// The title address of its first byte, on a page.
    first: u64,
    gpu: u64,
}

// SAFETY: free-threaded COM objects, a view this value owns, and plain
// numbers.
unsafe impl Send for RunHeap {}
// SAFETY: as above; nothing mutates it.
unsafe impl Sync for RunHeap {}

impl RunHeap {
    /// The heap over `run`, part of `section`, with a buffer over all of
    /// it.
    ///
    /// # Errors
    /// [`GpuError::Memory`] when the view cannot be mapped;
    /// [`GpuError::Call`] when D3D12 refuses the heap or the buffer.
    pub fn new(device: &ID3D12Device, section: &Section, run: &SectionRun) -> Result<Self> {
        let view = section.view(run.offset, run.len)?;
        let device3 = device
            .cast::<ID3D12Device3>()
            .map_err(|e| GpuError::call("QueryInterface(ID3D12Device3)", &e))?;
        let address: *const core::ffi::c_void = core::ptr::with_exposed_provenance(view.address());
        // SAFETY: the base of a live view of committed section memory,
        // which this value keeps mapped until the heap is released.
        let heap: ID3D12Heap = unsafe { device3.OpenExistingHeapFromAddress(address) }
            .map_err(|e| GpuError::call("OpenExistingHeapFromAddress", &e))?;
        let buffer = place(device, &heap, run.len)?;
        // SAFETY: a plain query of a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Ok(Self {
            buffer,
            heap,
            view,
            first: run.at.get(),
            gpu,
        })
    }

    /// The buffer over the run.
    #[must_use]
    pub fn resource(&self) -> &ID3D12Resource {
        &self.buffer
    }

    /// The title address of its first byte.
    #[must_use]
    pub fn first(&self) -> u64 {
        self.first
    }

    /// Its length in bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.view.len()
    }

    /// The offset of title memory `at..at + len` in it, if it lies in it.
    fn offset_of(&self, at: u64, len: u64) -> Option<u64> {
        let offset = at.checked_sub(self.first)?;
        (offset.checked_add(len)? <= self.bytes()).then_some(offset)
    }

    /// The heap opened from the run's view.
    #[must_use]
    pub fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }
}

/// A buffer of `bytes` placed at the start of `heap`, which may be a
/// cross-adapter shared heap.
fn place(device: &ID3D12Device, heap: &ID3D12Heap, bytes: u64) -> Result<ID3D12Resource> {
    // SAFETY: reads the description of a live heap.
    let heap_flags = unsafe { heap.GetDesc() }.Flags.0;
    let mut flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if heap_flags & D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0 != 0 {
        flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: places a buffer at the start of a live heap, no larger than
    // it; `desc` and `buffer` outlive the call. Buffers start in COMMON
    // and are promoted on use.
    unsafe {
        device.CreatePlacedResource(
            heap,
            0,
            &raw const desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &raw mut buffer,
        )
    }
    .map_err(|e| GpuError::call("CreatePlacedResource", &e))?;
    buffer.ok_or(GpuError::Call {
        call: "CreatePlacedResource",
        hresult: 0,
    })
}

/// Where a range of a title buffer is on the host: a resource and the
/// range's first byte in it.
#[derive(Clone, Copy, Debug)]
pub struct Placed<'a> {
    /// The host resource.
    pub resource: &'a ID3D12Resource,
    /// The range's first byte in it.
    pub offset: u64,
    /// The host GPU address of that byte.
    pub gpu: u64,
    /// Whether it is the title's memory (no copy in).
    pub zero_copy: bool,
}

/// The home of a title buffer in physical pages: its runs, and its copy.
#[derive(Debug)]
pub struct PagedBuffer {
    runs: Vec<RunHeap>,
    copy: Arc<HostBuffer>,
    /// The title address of the buffer's first byte.
    title: u64,
    bytes: u64,
    /// Something reads the copy: it is copied in before each submission
    /// that uses the buffer.
    copy_used: AtomicBool,
    /// The runs no longer show the buffer's pages: only the copy is used.
    stale: AtomicBool,
    /// The title resource it is the home of, once it is in the table.
    key: OnceLock<ResourceKey>,
}

impl PagedBuffer {
    /// The home of the title buffer of `bytes` at `title`, whose pages lie
    /// in `runs` (in address order, covering it, each with the section it
    /// shows), with `copy` as its copy.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] when `runs` do not cover the buffer one
    /// after another, or past [`MAX_RUNS`]; what [`RunHeap::new`] fails
    /// with.
    pub fn new(
        device: &ID3D12Device,
        title: u64,
        bytes: u64,
        runs: &[(SectionRun, Arc<Section>)],
        copy: Arc<HostBuffer>,
    ) -> Result<Self> {
        check_cover(title, bytes, runs)?;
        let mut heaps = Vec::with_capacity(runs.len());
        for (run, section) in runs {
            heaps.push(RunHeap::new(device, section, run)?);
        }
        Ok(Self {
            runs: heaps,
            copy,
            title,
            bytes,
            copy_used: AtomicBool::new(false),
            stale: AtomicBool::new(false),
            key: OnceLock::new(),
        })
    }

    /// Its size in bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The title address of its first byte.
    #[must_use]
    pub fn title_address(&self) -> u64 {
        self.title
    }

    /// Its runs.
    #[must_use]
    pub fn runs(&self) -> &[RunHeap] {
        &self.runs
    }

    /// Where its bytes `offset..offset + len` are on the host: in a run
    /// when one holds them all and the runs are not stale, else in the
    /// copy, which is then used from now on.
    #[must_use]
    pub fn place(&self, offset: u64, len: u64) -> Placed<'_> {
        let at = self.title.saturating_add(offset);
        if !self.is_stale() {
            let found = self
                .runs
                .iter()
                .find_map(|r| r.offset_of(at, len).map(|o| (r, o)));
            if let Some((run, within)) = found {
                return Placed {
                    resource: &run.buffer,
                    offset: within,
                    gpu: run.gpu + within,
                    zero_copy: true,
                };
            }
        }
        let copy = self.copy();
        Placed {
            resource: copy.resource(),
            offset,
            gpu: copy.gpu_address(offset),
            zero_copy: false,
        }
    }

    /// The copy, which is used from now on.
    #[must_use]
    pub fn copy(&self) -> &Arc<HostBuffer> {
        if !self.copy_used.swap(true, Ordering::AcqRel) {
            tracing::debug!(
                title = self.title,
                bytes = self.bytes,
                "a paged buffer's copy is used"
            );
        }
        &self.copy
    }

    /// The copy, if something uses it: what a submission copies in.
    #[must_use]
    pub fn used_copy(&self) -> Option<&Arc<HostBuffer>> {
        self.copy_used.load(Ordering::Acquire).then_some(&self.copy)
    }

    /// Whether the copy is used.
    #[must_use]
    pub fn copy_is_used(&self) -> bool {
        self.copy_used.load(Ordering::Acquire)
    }

    /// Whether the runs no longer show its pages.
    #[must_use]
    pub fn is_stale(&self) -> bool {
        self.stale.load(Ordering::Acquire)
    }

    /// Whether `runs` (in address order, as console memory gives them for
    /// the buffer now) are the runs it was made with.
    #[must_use]
    pub fn shows(&self, runs: &[SectionRun]) -> bool {
        runs.len() == self.runs.len()
            && runs
                .iter()
                .zip(&self.runs)
                .all(|(now, made)| now.at.get() == made.first && now.len == made.bytes())
    }

    /// Marks the runs stale (the buffer's pages moved): only the copy is
    /// used from now on. True the first time.
    pub fn make_stale(&self) -> bool {
        let first = !self.stale.swap(true, Ordering::AcqRel);
        self.copy_used.store(true, Ordering::Release);
        first
    }

    /// Notes the title resource it is the home of.
    pub(crate) fn set_key(&self, key: ResourceKey) {
        let _ = self.key.set(key);
    }

    /// The title resource it is the home of, once noted.
    pub(crate) fn key(&self) -> Option<ResourceKey> {
        self.key.get().copied()
    }
}

/// Checks that `runs` cover `title..title + bytes` one after another, at
/// most [`MAX_RUNS`] of them.
fn check_cover(title: u64, bytes: u64, runs: &[(SectionRun, Arc<Section>)]) -> Result<()> {
    let refused = GpuError::OutOfRange {
        what: "runs of a paged buffer",
        value: runs.len() as u64,
        bound: MAX_RUNS as u64 + 1,
    };
    let end = title.checked_add(bytes).ok_or(refused.clone())?;
    let (Some(first), Some(last)) = (runs.first(), runs.last()) else {
        return Err(refused);
    };
    let joined = runs
        .windows(2)
        .all(|w| w[0].0.at.get() + w[0].0.len == w[1].0.at.get());
    let last_end = last.0.at.get().saturating_add(last.0.len);
    if runs.len() > MAX_RUNS || !joined || first.0.at.get() > title || last_end < end {
        return Err(refused);
    }
    Ok(())
}

#[cfg(test)]
#[path = "paged_tests.rs"]
mod tests;
