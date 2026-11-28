//! A host shader-visible descriptor heap used as a cache of the title's
//! descriptors (`docs/architecture.md`, "Descriptors: sized to what is
//! used"): a draw references title descriptor `index` of a title heap,
//! and gets the host slot that holds the same view, made from the
//! console words the first time and reused while the words stay the same.
//!
//! The host heap is sized to the working set, under a named ceiling
//! ([`MAX_HOST_VIEW_SLOTS`], a quarter of NVIDIA's 1,000,000;
//! [`MAX_HOST_SAMPLER_SLOTS`], D3D12's sampler heap limit), not to the
//! title's heaps, which may hold more than a million descriptors. Which
//! slot holds what, eviction and release are the [`SlotBook`]'s; this
//! module adds the D3D12 heap and the making of host descriptors.
//!
//! A view's memory is a host resource someone else owns (title buffers
//! and textures), so making a view is the caller's [`ViewMaker`], which
//! resolves the console view's address. A sampler needs nothing else and
//! is made here.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_GPU_DESCRIPTOR_HANDLE, ID3D12DescriptorHeap, ID3D12Device,
};

use crate::descriptor::decode::{
    ConsoleView, SamplerWords, ViewWords, decode_sampler, decode_view,
};
use crate::descriptor::host::sampler_desc;
use crate::descriptor::slots::{HostSlot, Lookup, ResourceId, SlotBook, SlotCounts, TitleHeapId};
use crate::device::HostDevice;
use crate::error::{GpuError, Result};

/// The most view slots a host heap has: a quarter of the 1,000,000 NVIDIA
/// allows, far above what a frame references.
pub const MAX_HOST_VIEW_SLOTS: u32 = 262_144;

/// The most sampler slots: D3D12's limit for a shader-visible sampler
/// heap.
pub const MAX_HOST_SAMPLER_SLOTS: u32 = 2_048;

/// Makes the host descriptor for a console view.
pub trait ViewMaker {
    /// Writes the host descriptor for `view` at `dest` on `device` (a null
    /// descriptor for [`ConsoleView::Null`] or memory it cannot resolve),
    /// and returns the resource the descriptor reads, if any, so that the
    /// slot is released when that resource dies.
    ///
    /// # Errors
    /// Whatever stops it from writing a descriptor; the slot stays free.
    fn make_view(
        &mut self,
        device: &ID3D12Device,
        view: &ConsoleView,
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<Option<ResourceId>>;
}

/// What a cache holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheKind {
    /// Shader resource, unordered access and constant buffer views.
    Views,
    /// Samplers.
    Samplers,
}

/// A host shader-visible heap caching title descriptors of one kind.
#[derive(Debug)]
pub struct DescriptorCache {
    device: ID3D12Device,
    heap: ID3D12DescriptorHeap,
    cpu_start: usize,
    gpu_start: u64,
    increment: u32,
    kind: CacheKind,
    book: SlotBook,
}

impl DescriptorCache {
    /// A cache of `capacity` slots of `kind`, tracking resources below
    /// `max_resources`.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for a capacity of 0 or above the kind's
    /// ceiling (or the device's view cap); [`GpuError::Call`] when D3D12
    /// refuses the heap.
    pub fn new(
        device: &HostDevice,
        kind: CacheKind,
        capacity: u32,
        max_resources: u32,
    ) -> Result<Self> {
        let ceiling = match kind {
            CacheKind::Views => MAX_HOST_VIEW_SLOTS.min(device.caps().max_view_descriptors),
            CacheKind::Samplers => MAX_HOST_SAMPLER_SLOTS,
        };
        if capacity == 0 || capacity > ceiling {
            return Err(GpuError::OutOfRange {
                what: "host descriptor slots",
                value: u64::from(capacity),
                bound: u64::from(ceiling) + 1,
            });
        }
        let book = SlotBook::new(capacity, max_resources)?;
        let heap_type = heap_type(kind);
        let heap = create_heap(device.device(), heap_type, capacity)?;
        // SAFETY: reads the start handles of a live heap.
        let cpu_start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        // SAFETY: as above; the heap is shader-visible, so it has one.
        let gpu_start = unsafe { heap.GetGPUDescriptorHandleForHeapStart() }.ptr;
        // SAFETY: a plain query on a live device.
        let increment = unsafe { device.device().GetDescriptorHandleIncrementSize(heap_type) };
        Ok(Self {
            device: device.device().clone(),
            heap,
            cpu_start,
            gpu_start,
            increment,
            kind,
            book,
        })
    }

    /// The host heap, for `SetDescriptorHeaps`.
    #[must_use]
    pub fn heap(&self) -> &ID3D12DescriptorHeap {
        &self.heap
    }

    /// The GPU handle of `slot`.
    #[must_use]
    pub fn gpu_handle(&self, slot: HostSlot) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_start + u64::from(slot.index()) * u64::from(self.increment),
        }
    }

    /// The CPU handle of `slot`.
    #[must_use]
    pub fn cpu_handle(&self, slot: HostSlot) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let offset = usize::try_from(slot.index()).unwrap_or(0)
            * usize::try_from(self.increment).unwrap_or(0);
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_start + offset,
        }
    }

    /// What it holds and has done.
    #[must_use]
    pub fn counts(&self) -> SlotCounts {
        self.book.counts()
    }

    /// Registers a title heap of `count` descriptors.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] past the title heap size ceiling;
    /// [`GpuError::Full`] when the title heap table is.
    pub fn add_title_heap(&mut self, count: u32) -> Result<TitleHeapId> {
        self.book.add_title_heap(count)
    }

    /// Forgets a title heap; its slots are freed once the GPU is past
    /// them.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for a heap that is not registered.
    pub fn remove_title_heap(&mut self, heap: TitleHeapId) -> Result<()> {
        self.book.remove_title_heap(heap)
    }

    /// The host slot of each descriptor of `heap` (`u32::MAX`: none).
    #[must_use]
    pub fn title_table(&self, heap: TitleHeapId) -> Option<&[u32]> {
        self.book.title_table(heap)
    }

    /// The resource `resource` died: the slots that view it are named by
    /// nothing from now on.
    pub fn release_resource(&mut self, resource: ResourceId) {
        self.book.release_resource(resource);
    }

    /// The GPU has finished every submission up to fence value
    /// `completed`.
    pub fn set_completed(&mut self, completed: u64) {
        self.book.set_completed(completed);
    }

    /// The host slot for view descriptor `index` of `heap`, whose words
    /// are `words`, used by the submission with fence value `use_at`.
    ///
    /// # Errors
    /// [`GpuError::Descriptor`] for words that are no view;
    /// [`GpuError::Full`] when every slot may still be read by the GPU;
    /// [`GpuError::OutOfRange`] for an index outside the heap; what the
    /// maker fails with.
    pub fn reference_view(
        &mut self,
        heap: TitleHeapId,
        index: u32,
        words: &ViewWords,
        use_at: u64,
        maker: &mut impl ViewMaker,
    ) -> Result<HostSlot> {
        debug_assert_eq!(self.kind, CacheKind::Views, "a view heap");
        if let Lookup::Hit(slot) = self.book.lookup(heap, index, words, use_at)? {
            return Ok(slot);
        }
        let view = decode_view(words).inspect_err(|_| self.book.note_decode_error())?;
        let slot = self.book.claim()?;
        match maker.make_view(&self.device, &view, self.cpu_handle(slot)) {
            Ok(resource) => {
                self.book
                    .commit(slot, heap, index, words, resource, use_at)?;
                Ok(slot)
            }
            Err(error) => {
                self.book.unclaim(slot);
                Err(error)
            }
        }
    }

    /// The host slot for sampler descriptor `index` of `heap`, as
    /// [`DescriptorCache::reference_view`] for views.
    ///
    /// # Errors
    /// As [`DescriptorCache::reference_view`], except that every word
    /// pattern is a sampler.
    pub fn reference_sampler(
        &mut self,
        heap: TitleHeapId,
        index: u32,
        words: &SamplerWords,
        use_at: u64,
    ) -> Result<HostSlot> {
        debug_assert_eq!(self.kind, CacheKind::Samplers, "a sampler heap");
        let key = [words[0], words[1], words[2], words[3], 0, 0, 0, 0];
        if let Lookup::Hit(slot) = self.book.lookup(heap, index, &key, use_at)? {
            return Ok(slot);
        }
        let desc = sampler_desc(&decode_sampler(words));
        let slot = self.book.claim()?;
        // SAFETY: writes a sampler into a slot of our live sampler heap,
        // which the GPU no longer reads (claimed slots are free or past
        // their last use).
        unsafe {
            self.device
                .CreateSampler(&raw const desc, self.cpu_handle(slot));
        }
        self.book.commit(slot, heap, index, &key, None, use_at)?;
        Ok(slot)
    }
}

/// D3D12's heap type for `kind`.
fn heap_type(kind: CacheKind) -> D3D12_DESCRIPTOR_HEAP_TYPE {
    match kind {
        CacheKind::Views => D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        CacheKind::Samplers => D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    }
}

/// A shader-visible heap of `count` descriptors.
fn create_heap(
    device: &ID3D12Device,
    heap_type: D3D12_DESCRIPTOR_HEAP_TYPE,
    count: u32,
) -> Result<ID3D12DescriptorHeap> {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: heap_type,
        NumDescriptors: count,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    // SAFETY: creates a heap on a live device from a valid description.
    unsafe { device.CreateDescriptorHeap(&raw const desc) }
        .map_err(|e| GpuError::call("CreateDescriptorHeap", &e))
}
