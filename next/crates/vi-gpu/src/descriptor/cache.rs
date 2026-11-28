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
//! **Slot tables.** Each title heap's entries (title index to host slot)
//! can live in a buffer shaders read (`next/docs/shader-abi.md`, the view
//! and sampler slot tables): [`table_memory`] makes one, and the book
//! writes the buffer itself as slots come and go. A view heap's unordered
//! access views can have a table of their own, the written-view slot table
//! ([`DescriptorCache::add_written_table`]), a second title heap of the
//! book: a descriptor read and written then has both views live, each
//! named by its table, so a draw recorded before the title switches
//! between them reads the kind it was made for. A removed title heap's
//! buffers are kept until the GPU is past their last use
//! ([`DescriptorCache::collect_tables`]).
//!
//! **Fixed slots.** Past the cache's slots the heap has a few of its own
//! that are never evicted ([`DescriptorCache::claim_fixed`]), for views
//! the binding keeps for as long as it likes (the page table's views of
//! title memory).
//!
//! **No D3D12 under a lock.** Callers keep the cache behind a lock, so
//! making a descriptor is split in two: [`DescriptorCache::begin_view`]
//! finds the slot or claims one, the caller writes the descriptor with
//! the lock released, and [`DescriptorCache::finish`] records it.
//! A claimed slot is on no list, so nothing else touches it in between.
//! [`DescriptorCache::reference_view`] does all three, for callers that
//! hold no lock.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_SAMPLER_DESC, ID3D12DescriptorHeap, ID3D12Device,
};

use crate::binding::mapped::MappedBuffer;
use crate::descriptor::decode::{
    ConsoleView, SamplerWords, ViewWords, decode_sampler, decode_view,
};
use crate::descriptor::host::sampler_desc;
use crate::descriptor::slots::{
    ACCESS_BITS, HostSlot, Lookup, MAX_TITLE_HEAPS, ResourceId, SlotBook, SlotCounts, TableMemory,
    TitleHeapId,
};
use crate::device::HostDevice;
use crate::error::{GpuError, Result};
use crate::submit::reclaim::{Holders, Lists, Stamp};

/// The most view slots a host heap has: a quarter of the 1,000,000 NVIDIA
/// allows, far above what a frame references.
pub const MAX_HOST_VIEW_SLOTS: u32 = 262_144;

/// The most sampler slots: D3D12's limit for a shader-visible sampler
/// heap.
pub const MAX_HOST_SAMPLER_SLOTS: u32 = 2_048;

/// The most fixed slots a cache has.
pub const MAX_FIXED_SLOTS: u32 = 16_384;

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

/// What [`DescriptorCache::begin_view`] found.
#[derive(Clone, Copy, Debug)]
pub enum ViewRef {
    /// A live slot holds the view.
    Hit(HostSlot),
    /// Nothing does: write the descriptor for `view` at `dest`, then
    /// [`DescriptorCache::finish`] (or [`DescriptorCache::abandon`]) the
    /// claim.
    Make {
        /// The claimed slot and what it is for.
        claim: Claim,
        /// The decoded view.
        view: ConsoleView,
        /// Where its descriptor goes.
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    },
}

/// What [`DescriptorCache::begin_sampler`] found.
#[derive(Clone, Copy, Debug)]
pub enum SamplerRef {
    /// A live slot holds the sampler.
    Hit(HostSlot),
    /// Nothing does: write `sampler` at `at` ([`write_sampler`]), then
    /// [`DescriptorCache::finish`] the claim.
    Make {
        /// The claimed slot and what it is for.
        claim: Claim,
        /// The host sampler.
        sampler: D3D12_SAMPLER_DESC,
        /// Where it goes.
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    },
}

/// A slot claimed for one title descriptor, to be finished or abandoned.
#[derive(Clone, Copy, Debug)]
pub struct Claim {
    slot: HostSlot,
    heap: TitleHeapId,
    index: u32,
    key: ViewWords,
}

impl Claim {
    /// The claimed slot.
    #[must_use]
    pub fn slot(&self) -> HostSlot {
        self.slot
    }
}

/// A removed title heap's slot table, kept until the reclamation rule
/// frees `stamp` (`crate::submit::reclaim`).
#[derive(Debug)]
struct Dying {
    stamp: Stamp,
    memory: Box<dyn TableMemory>,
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
    capacity: u32,
    /// Fixed slots not handed out, as indices past `capacity`.
    fixed_free: Vec<u32>,
    fixed: u32,
    /// Each title heap's slot table address on the GPU (0: none).
    table_addresses: [u64; MAX_TITLE_HEAPS],
    /// The lists that bound each title heap's slot table.
    table_users: [Lists; MAX_TITLE_HEAPS],
    /// Each title heap's written-view slot table, as a title heap of the
    /// book's own (`None`: its unordered access views are in its slot
    /// table with the rest).
    written: [Option<TitleHeapId>; MAX_TITLE_HEAPS],
    dying: Vec<Dying>,
}

/// A slot table for a title heap of `count` descriptors in a buffer
/// shaders read, every entry "none".
///
/// # Errors
/// What [`MappedBuffer::new`] fails with.
pub fn table_memory(device: &ID3D12Device, count: u32) -> Result<Box<dyn TableMemory>> {
    let words = usize::try_from(count.max(1)).unwrap_or(usize::MAX);
    Ok(Box::new(MappedBuffer::new(device, words, u32::MAX)?))
}

impl TableMemory for MappedBuffer {
    fn len(&self) -> usize {
        self.words()
    }

    fn get(&self, at: usize) -> u32 {
        MappedBuffer::get(self, at).unwrap_or(u32::MAX)
    }

    fn set(&mut self, at: usize, slot: u32) {
        MappedBuffer::set(self, at, slot);
    }

    fn gpu_address(&self) -> u64 {
        MappedBuffer::gpu_address(self)
    }
}

impl DescriptorCache {
    /// A cache of `capacity` slots of `kind`, tracking resources below
    /// `max_resources`, with no fixed slots.
    ///
    /// # Errors
    /// As [`DescriptorCache::with_fixed`].
    pub fn new(
        device: &HostDevice,
        kind: CacheKind,
        capacity: u32,
        max_resources: u32,
    ) -> Result<Self> {
        Self::with_fixed(device, kind, capacity, max_resources, 0)
    }

    /// A cache of `capacity` slots of `kind`, tracking resources below
    /// `max_resources`, and `fixed` slots past them.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for a capacity of 0 or above the kind's
    /// ceiling (or the device's view cap), or more than
    /// [`MAX_FIXED_SLOTS`]; [`GpuError::Call`] when D3D12 refuses the heap.
    pub fn with_fixed(
        device: &HostDevice,
        kind: CacheKind,
        capacity: u32,
        max_resources: u32,
        fixed: u32,
    ) -> Result<Self> {
        let ceiling = match kind {
            CacheKind::Views => MAX_HOST_VIEW_SLOTS.min(device.caps().max_view_descriptors),
            CacheKind::Samplers => MAX_HOST_SAMPLER_SLOTS,
        };
        let total = capacity.saturating_add(fixed);
        if capacity == 0 || total > ceiling || fixed > MAX_FIXED_SLOTS {
            return Err(GpuError::OutOfRange {
                what: "host descriptor slots",
                value: u64::from(total),
                bound: u64::from(ceiling) + 1,
            });
        }
        let book = SlotBook::new(capacity, max_resources)?;
        let heap_type = heap_type(kind);
        let heap = create_heap(device.device(), heap_type, total)?;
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
            capacity,
            fixed_free: (capacity..total).rev().collect(),
            fixed,
            table_addresses: [0; MAX_TITLE_HEAPS],
            table_users: [Lists::NONE; MAX_TITLE_HEAPS],
            written: [None; MAX_TITLE_HEAPS],
            dying: Vec::with_capacity(MAX_TITLE_HEAPS),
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
        // A written-view slot table is part of its title heap.
        let written = self.written.iter().filter(|w| w.is_some()).count();
        let mut counts = self.book.counts();
        counts.title_heaps = counts
            .title_heaps
            .saturating_sub(u32::try_from(written).unwrap_or(u32::MAX));
        counts
    }

    /// The resource the live slot `slot` views, if any.
    #[must_use]
    pub fn slot_resource(&self, slot: HostSlot) -> Option<ResourceId> {
        self.book.resource_of(slot)
    }

    /// Fixed slots handed out, and how many there are.
    #[must_use]
    pub fn fixed_counts(&self) -> (u32, u32) {
        let free = u32::try_from(self.fixed_free.len()).unwrap_or(0);
        (self.fixed - free, self.fixed)
    }

    /// Registers a title heap of `count` descriptors, its slot table in
    /// memory of the cache's own (no shader reads it).
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] past the title heap size ceiling;
    /// [`GpuError::Full`] when the title heap table is.
    pub fn add_title_heap(&mut self, count: u32) -> Result<TitleHeapId> {
        self.book.add_title_heap(count)
    }

    /// Registers a title heap whose slot table is `memory` (made with
    /// [`table_memory`], with no lock held).
    ///
    /// # Errors
    /// As [`DescriptorCache::add_title_heap`].
    pub fn add_title_heap_in(&mut self, memory: Box<dyn TableMemory>) -> Result<TitleHeapId> {
        let address = memory.gpu_address();
        let heap = self.book.add_title_heap_in(memory)?;
        self.table_addresses[heap.index()] = address;
        self.table_users[heap.index()] = Lists::NONE;
        self.written[heap.index()] = None;
        Ok(heap)
    }

    /// Gives title heap `heap` a written-view slot table in `memory` (made
    /// with [`table_memory`], of the heap's size): its unordered access
    /// views ([`Access::writes`]) are entries there from now on, its
    /// shader resource views in its slot table, so a descriptor read here
    /// and written there has both, each named by its own table
    /// (`next/docs/shader-abi.md`, the written-view slot table).
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for a heap that is not registered, or one
    /// that has a written table already; as
    /// [`DescriptorCache::add_title_heap`].
    pub fn add_written_table(
        &mut self,
        heap: TitleHeapId,
        memory: Box<dyn TableMemory>,
    ) -> Result<()> {
        let unregistered = GpuError::OutOfRange {
            what: "title heap without a written table",
            value: u64::try_from(heap.index()).unwrap_or(u64::MAX),
            bound: MAX_TITLE_HEAPS as u64,
        };
        if self.book.title_entry(heap, 0).is_none()
            || self.written.get(heap.index()).is_none_or(Option::is_some)
        {
            return Err(unregistered);
        }
        let address = memory.gpu_address();
        let written = self.book.add_title_heap_in(memory)?;
        self.table_addresses[written.index()] = address;
        self.table_users[written.index()] = Lists::NONE;
        self.written[written.index()] = None;
        self.written[heap.index()] = Some(written);
        Ok(())
    }

    /// The book's title heap whose table names `heap`'s views of `access`.
    fn table_of(&self, heap: TitleHeapId, access: Access) -> TitleHeapId {
        match self.written.get(heap.index()).copied().flatten() {
            Some(written) if access.writes() => written,
            _ => heap,
        }
    }

    /// Forgets a title heap released as `released` says (the pool's
    /// epoch, and the lists in flight then); its slots are freed as their
    /// own stamps allow, and its slot table let go of once the lists that
    /// bound it, and those of `released`, are past the epoch.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for a heap that is not registered.
    pub fn remove_title_heap(
        &mut self,
        heap: TitleHeapId,
        released: impl Into<Stamp>,
    ) -> Result<()> {
        let released = released.into();
        let written = self.written.get_mut(heap.index()).and_then(Option::take);
        self.remove_table(heap, released)?;
        if let Some(written) = written {
            self.remove_table(written, released)?;
        }
        Ok(())
    }

    /// Forgets one of the book's title heaps, as
    /// [`DescriptorCache::remove_title_heap`] says.
    fn remove_table(&mut self, heap: TitleHeapId, released: Stamp) -> Result<()> {
        let memory = self.book.remove_title_heap(heap)?;
        self.table_addresses[heap.index()] = 0;
        let users = core::mem::take(&mut self.table_users[heap.index()]);
        let stamp = released.merge(Stamp::new(0, users));
        if self.dying.len() < self.dying.capacity() {
            self.dying.push(Dying { stamp, memory });
        } else {
            tracing::warn!("too many slot tables wait for the GPU; one is let go early");
        }
        Ok(())
    }

    /// Moves the slot tables of removed heaps that `holders` frees into
    /// `out`, for the caller to drop with no lock held; how many.
    pub fn collect_tables(
        &mut self,
        holders: &Holders,
        out: &mut [Option<Box<dyn TableMemory>>],
    ) -> usize {
        let mut count = 0;
        let mut at = 0;
        while at < self.dying.len() && count < out.len() {
            if holders.frees(self.dying[at].stamp) {
                out[count] = Some(self.dying.swap_remove(at).memory);
                count += 1;
            } else {
                at += 1;
            }
        }
        count
    }

    /// The GPU address of `heap`'s slot table, if shaders can read it.
    #[must_use]
    pub fn table_address(&self, heap: TitleHeapId) -> Option<u64> {
        let address = *self.table_addresses.get(heap.index())?;
        (address != 0).then_some(address)
    }

    /// The GPU address of `heap`'s slot table, as
    /// [`DescriptorCache::table_address`], for a recording of `lists` to
    /// bind: once the heap is removed, the table is kept for them.
    pub fn bind_table(&mut self, heap: TitleHeapId, lists: Lists) -> Option<u64> {
        let address = self.table_address(heap)?;
        self.table_users[heap.index()] |= lists;
        Some(address)
    }

    /// The GPU address of `heap`'s written-view slot table, if it has one
    /// shaders can read, for a recording of `lists` to bind, as
    /// [`DescriptorCache::bind_table`].
    pub fn bind_written_table(&mut self, heap: TitleHeapId, lists: Lists) -> Option<u64> {
        let written = self.written.get(heap.index()).copied().flatten()?;
        self.bind_table(written, lists)
    }

    /// The host slot of the unordered access view of descriptor `index` of
    /// `heap` (`u32::MAX`: none), as shaders find it in its written-view
    /// slot table; `None` for a heap without one.
    #[must_use]
    pub fn written_entry(&self, heap: TitleHeapId, index: u32) -> Option<u32> {
        let written = self.written.get(heap.index()).copied().flatten()?;
        self.book.title_entry(written, index)
    }

    /// Removed title heaps' slot tables kept for the GPU.
    #[must_use]
    pub fn dying_tables(&self) -> usize {
        self.dying.len()
    }

    /// The host slot of descriptor `index` of `heap` (`u32::MAX`: none).
    #[must_use]
    pub fn title_entry(&self, heap: TitleHeapId, index: u32) -> Option<u32> {
        self.book.title_entry(heap, index)
    }

    /// A fixed slot, never evicted, until [`DescriptorCache::free_fixed`];
    /// `None` when every one is handed out.
    pub fn claim_fixed(&mut self) -> Option<HostSlot> {
        self.fixed_free.pop().map(HostSlot::from_index)
    }

    /// Gives back a fixed slot the GPU no longer reads.
    pub fn free_fixed(&mut self, slot: HostSlot) {
        debug_assert!(slot.index() >= self.capacity, "a fixed slot");
        if slot.index() >= self.capacity && self.fixed_free.len() < self.fixed_free.capacity() {
            self.fixed_free.push(slot.index());
        }
    }

    /// The resource `resource` died: the slots that view it are named by
    /// nothing from now on. Returns the lists that used them, which the
    /// resource's host object waits for as well.
    pub fn release_resource(&mut self, resource: ResourceId) -> Lists {
        self.book.release_resource(resource)
    }

    /// Every recording up to epoch `completed` has completed, and nothing
    /// later is known ([`Holders::through`]).
    pub fn set_completed(&mut self, completed: u64) {
        self.book.set_completed(completed);
    }

    /// Which lists hold which recordings now: the slots no recording may
    /// read any more are freed (`crate::submit::reclaim`).
    pub fn set_holders(&mut self, holders: &Holders) {
        self.book.set_holders(holders);
    }

    /// Finds the host slot for view descriptor `index` of `heap`, whose
    /// words are `words`, used by the recording `use_at`; or claims one
    /// for the caller to fill.
    ///
    /// # Errors
    /// [`GpuError::Descriptor`] for words that are no view;
    /// [`GpuError::Full`] when every slot may still be read by the GPU;
    /// [`GpuError::OutOfRange`] for an index outside the heap.
    pub fn begin_view(
        &mut self,
        heap: TitleHeapId,
        index: u32,
        words: &ViewWords,
        access: Access,
        use_at: impl Into<Stamp>,
    ) -> Result<ViewRef> {
        debug_assert_eq!(self.kind, CacheKind::Views, "a view heap");
        let heap = self.table_of(heap, access);
        let key = view_key(words, access);
        if let Lookup::Hit(slot) = self.book.lookup(heap, index, &key, use_at)? {
            return Ok(ViewRef::Hit(slot));
        }
        let view = decode_view(words).inspect_err(|_| self.book.note_decode_error())?;
        let slot = self.book.claim()?;
        Ok(ViewRef::Make {
            claim: Claim {
                slot,
                heap,
                index,
                key,
            },
            view,
            dest: self.cpu_handle(slot),
        })
    }

    /// Records a slot [`DescriptorCache::begin_view`] or
    /// [`DescriptorCache::begin_sampler`] claimed, whose descriptor is now
    /// written, viewing `resource`, used by the recording `use_at`.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for an index outside the heap or a
    /// resource past the book's limit (the slot is given back).
    pub fn finish(
        &mut self,
        claim: &Claim,
        resource: Option<ResourceId>,
        use_at: impl Into<Stamp>,
    ) -> Result<HostSlot> {
        let committed = self.book.commit(
            claim.slot,
            claim.heap,
            claim.index,
            &claim.key,
            resource,
            use_at,
        );
        if committed.is_err() {
            self.book.unclaim(claim.slot);
        }
        committed.map(|()| claim.slot)
    }

    /// Gives back a claimed slot whose descriptor was not written.
    pub fn abandon(&mut self, claim: &Claim) {
        self.book.unclaim(claim.slot);
    }

    /// The host slot for view descriptor `index` of `heap`, made with
    /// `maker` if need be: [`DescriptorCache::begin_view`], the maker and
    /// [`DescriptorCache::finish`] in one, for a caller holding no lock.
    ///
    /// # Errors
    /// As [`DescriptorCache::begin_view`]; what the maker fails with.
    pub fn reference_view(
        &mut self,
        heap: TitleHeapId,
        index: u32,
        words: &ViewWords,
        use_at: impl Into<Stamp>,
        maker: &mut impl ViewMaker,
    ) -> Result<HostSlot> {
        let use_at = use_at.into();
        match self.begin_view(heap, index, words, Access::Read, use_at)? {
            ViewRef::Hit(slot) => Ok(slot),
            ViewRef::Make { claim, view, dest } => {
                match maker.make_view(&self.device, &view, dest) {
                    Ok(resource) => self.finish(&claim, resource, use_at),
                    Err(error) => {
                        self.abandon(&claim);
                        Err(error)
                    }
                }
            }
        }
    }

    /// Finds the host slot for sampler descriptor `index` of `heap`, or
    /// claims one for the caller to fill and [`DescriptorCache::finish`],
    /// as [`DescriptorCache::begin_view`].
    ///
    /// # Errors
    /// As [`DescriptorCache::begin_view`], except that every word pattern
    /// is a sampler.
    pub fn begin_sampler(
        &mut self,
        heap: TitleHeapId,
        index: u32,
        words: &SamplerWords,
        use_at: impl Into<Stamp>,
    ) -> Result<SamplerRef> {
        debug_assert_eq!(self.kind, CacheKind::Samplers, "a sampler heap");
        let key = sampler_key(words);
        if let Lookup::Hit(slot) = self.book.lookup(heap, index, &key, use_at)? {
            return Ok(SamplerRef::Hit(slot));
        }
        let sampler = sampler_desc(&decode_sampler(words));
        let slot = self.book.claim()?;
        Ok(SamplerRef::Make {
            claim: Claim {
                slot,
                heap,
                index,
                key,
            },
            sampler,
            at: self.cpu_handle(slot),
        })
    }

    /// The host slot for sampler descriptor `index` of `heap`, made if
    /// need be, for a caller holding no lock.
    ///
    /// # Errors
    /// As [`DescriptorCache::begin_sampler`].
    pub fn reference_sampler(
        &mut self,
        heap: TitleHeapId,
        index: u32,
        words: &SamplerWords,
        use_at: impl Into<Stamp>,
    ) -> Result<HostSlot> {
        let use_at = use_at.into();
        match self.begin_sampler(heap, index, words, use_at)? {
            SamplerRef::Hit(slot) => Ok(slot),
            SamplerRef::Make { claim, sampler, at } => {
                write_sampler(&self.device, &sampler, at);
                self.finish(&claim, None, use_at)
            }
        }
    }

    /// The device descriptors are written on.
    #[must_use]
    pub fn device(&self) -> &ID3D12Device {
        &self.device
    }
}

/// Writes `sampler` at `at`, a slot claimed from a sampler cache.
pub fn write_sampler(
    device: &ID3D12Device,
    sampler: &D3D12_SAMPLER_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: writes a sampler into a claimed slot of a live sampler heap,
    // which the GPU no longer reads (claimed slots are free or past their
    // last use).
    unsafe { device.CreateSampler(&raw const *sampler, at) };
}

/// How a program uses a view, which decides the host descriptor: for the
/// same console words, one reads, another writes, and a typed view of a
/// buffer is of its format where the others are raw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// A shader resource view: a texture, or a raw or structured buffer.
    Read,
    /// An unordered access view: a texture, or a raw or structured buffer.
    Write,
    /// A typed shader resource view of a buffer, of its descriptor's
    /// format (`Buffer<float4>`).
    TypedRead,
    /// A typed unordered access view of a buffer, of its descriptor's
    /// format (`RWBuffer<float4>`).
    TypedWrite,
}

impl Access {
    /// Whether it is an unordered access view.
    #[must_use]
    pub fn writes(self) -> bool {
        matches!(self, Self::Write | Self::TypedWrite)
    }

    /// Whether it is a typed buffer view.
    #[must_use]
    pub fn typed(self) -> bool {
        matches!(self, Self::TypedRead | Self::TypedWrite)
    }

    /// The bits of word 7 its key flips, of the book's [`ACCESS_BITS`].
    fn key_bits(self) -> u32 {
        ACCESS_BITS
            & match self {
                Self::Read => 0,
                Self::Write => 1 << 31,
                Self::TypedRead => 1 << 30,
                Self::TypedWrite => 3 << 30,
            }
    }
}

/// A view's words as the book keys them: word 7's two top bits flipped
/// by the access ([`Access::key_bits`]), so a slot made for one access is
/// never taken for another; the book keeps the two slots of one
/// descriptor's two accesses as twins (`crate::descriptor::slots`).
fn view_key(words: &ViewWords, access: Access) -> ViewWords {
    let mut key = *words;
    key[7] ^= access.key_bits();
    key
}

/// A sampler's words as the book keys them.
fn sampler_key(words: &SamplerWords) -> ViewWords {
    [words[0], words[1], words[2], words[3], 0, 0, 0, 0]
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
