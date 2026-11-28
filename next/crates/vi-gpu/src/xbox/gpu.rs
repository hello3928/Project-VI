//! What the device's children share on the host: the command list pool
//! every title list records into, the thread that sets title events for
//! fences, the table of title resources and the title memory opened as
//! heaps, the host descriptor caches of the title's shader-visible heaps,
//! the fixed root signatures, the user-data ring and the page table. The
//! device object owns one [`Gpu`], made with its host device; children
//! reach it through their device reference.
//!
//! Locks are taken one at a time, never nested, and never held across a
//! D3D12 call; the pool takes none.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{ID3D12DescriptorHeap, ID3D12Device};

use crate::binding::RootSignatures;
use crate::binding::page_table::PageTable;
use crate::binding::ring::UserDataRing;
use crate::breadcrumbs::ShaderHashes;
use crate::buffer::{BufferHome, HostBuffer};
use crate::descriptor::{
    CacheKind, DescriptorCache, MAX_HOST_SAMPLER_SLOTS, SlotCounts, TableMemory,
};
use crate::device::HostDevice;
use crate::error::Result;
use crate::section::{SectionBuffer, SectionCounts, SectionHeaps};
use crate::submit::{CommandPool, MAX_COMMAND_LISTS, PoolCounts, Recording};
use crate::xbox::fence_watch::FenceWatch;
use crate::xbox::frame::FrameClock;
use crate::xbox::page_views::PageViews;
use crate::xbox::pipeline::Shaders;
use crate::xbox::pipeline_build::Builder;
use crate::xbox::resources::{Home, MAX_RESOURCES, ResourceKey, Resources};

/// Host view slots: well above what a frame references, and a sixteenth
/// of NVIDIA's cap.
pub(crate) const DEVICE_VIEW_SLOTS: u32 = 65_536;

/// Fixed view slots for the page table's views of title memory: 16 per
/// open mapping at most, and most mappings need one.
pub(crate) const PAGE_VIEW_SLOTS: u32 = 8_192;

/// The most released host objects one submission lets go of.
const BURY_BATCH: usize = 256;

/// What the device's host state holds, for the diagnostics line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDiagnostics {
    /// The command list pool.
    pub lists: PoolCounts,
    /// Title resources alive.
    pub resources: usize,
    /// Host objects of released resources kept for the GPU.
    pub kept_for_gpu: usize,
    /// Title memory opened as heaps.
    pub sections: SectionCounts,
    /// Shader containers alive.
    pub shaders: usize,
    /// Title events waiting for fences.
    pub fence_waits: usize,
    /// Draws and dispatches skipped so far for want of a host pipeline.
    pub skipped_draws: u64,
    /// The view descriptor cache.
    pub views: SlotCounts,
    /// The sampler descriptor cache.
    pub samplers: SlotCounts,
}

/// The device-wide host state.
#[derive(Debug)]
pub(crate) struct Gpu {
    device: ID3D12Device,
    pool: CommandPool,
    fences: FenceWatch,
    resources: Mutex<Resources>,
    sections: SectionHeaps,
    views: Mutex<DescriptorCache>,
    samplers: Mutex<DescriptorCache>,
    /// The two caches' host heaps, for `SetDescriptorHeaps` with no lock.
    host_heaps: [ID3D12DescriptorHeap; 2],
    roots: Arc<RootSignatures>,
    ring: UserDataRing,
    pages: PageViews,
    frames: FrameClock,
    shaders: Mutex<Shaders>,
    builder: Builder,
    /// A list's commands were dropped: the pool was full.
    pool_full: RateLimited,
    /// Draws and dispatches skipped for want of a host pipeline.
    skipped: AtomicU64,
    skipped_log: RateLimited,
    /// A host buffer could not be made.
    no_buffer: RateLimited,
    /// A title buffer got a copied home.
    copied: RateLimited,
    /// User data whose root argument was not set or not in a heap.
    unresolved: RateLimited,
    /// A view or sampler a program declares could not be made.
    unmade: RateLimited,
    /// A draw's programs could not be bound.
    unbound: RateLimited,
}

impl Gpu {
    /// The state for `host`, with a pool of up to [`MAX_COMMAND_LISTS`]
    /// lists.
    ///
    /// # Errors
    /// What the pool, the caches, the root signatures or the threads fail
    /// with.
    pub(crate) fn new(host: &HostDevice) -> Result<Self> {
        let views = DescriptorCache::with_fixed(
            host,
            CacheKind::Views,
            DEVICE_VIEW_SLOTS,
            MAX_RESOURCES,
            PAGE_VIEW_SLOTS,
        )?;
        let samplers = DescriptorCache::new(host, CacheKind::Samplers, MAX_HOST_SAMPLER_SLOTS, 1)?;
        let host_heaps = [views.heap().clone(), samplers.heap().clone()];
        let roots = Arc::new(RootSignatures::new(host.device())?);
        Ok(Self {
            device: host.device().clone(),
            pool: CommandPool::new(host, MAX_COMMAND_LISTS)?,
            fences: FenceWatch::new()?,
            resources: Mutex::new(Resources::default()),
            sections: SectionHeaps::new(host.device())?,
            views: Mutex::new(views),
            samplers: Mutex::new(samplers),
            host_heaps,
            builder: Builder::new(host.device(), Arc::clone(&roots))?,
            roots,
            ring: UserDataRing::new(host.device())?,
            pages: PageViews::new(host.device())?,
            frames: FrameClock::default(),
            shaders: Mutex::new(Shaders::default()),
            pool_full: RateLimited::new(
                "every host command list is recording or in flight; a title list's commands were dropped",
            ),
            skipped: AtomicU64::new(0),
            skipped_log: RateLimited::new(
                "draws and dispatches skipped: their pipelines have no host pipeline (yet)",
            ),
            no_buffer: RateLimited::new(
                "a title buffer got no host buffer; its commands were dropped",
            ),
            copied: RateLimited::new(
                "a title buffer is not in memory that opens as a heap; it is copied in",
            ),
            unresolved: RateLimited::new(
                "user data whose root argument the title did not set, or not in its heap, read as 0",
            ),
            unmade: RateLimited::new("a view or sampler a program reads could not be made"),
            unbound: RateLimited::new("a draw's programs could not be bound; it was skipped"),
        })
    }

    /// The host device.
    pub(crate) fn device(&self) -> &ID3D12Device {
        &self.device
    }

    /// The host heap of the cache of `kind`.
    pub(crate) fn host_heap(&self, kind: CacheKind) -> &ID3D12DescriptorHeap {
        match kind {
            CacheKind::Views => &self.host_heaps[0],
            CacheKind::Samplers => &self.host_heaps[1],
        }
    }

    /// The fixed root signatures.
    pub(crate) fn roots(&self) -> &RootSignatures {
        &self.roots
    }

    /// The user-data ring.
    pub(crate) fn ring(&self) -> &UserDataRing {
        &self.ring
    }

    /// The page table.
    pub(crate) fn page_table(&self) -> &PageTable {
        self.pages.table()
    }

    /// The frame clock.
    pub(crate) fn frames(&self) -> &FrameClock {
        &self.frames
    }

    /// Counts `count` user-data dwords that read as 0 for want of their
    /// root argument; logged at most once a second.
    pub(crate) fn note_unresolved(&self, count: u32) {
        if let Some(draws) = self.unresolved.tick() {
            tracing::debug!(draws, last = count, "{}", self.unresolved.message());
        }
    }

    /// Counts a draw whose programs could not be bound (it is skipped as
    /// well); logged at most once a second.
    pub(crate) fn note_unbound(&self, why: &crate::xbox::bind::Unbound) {
        if let Some(count) = self.unbound.tick() {
            tracing::debug!(%why, count, "{}", self.unbound.message());
        }
    }

    /// Counts a view or sampler that could not be made; logged at most
    /// once a second.
    pub(crate) fn note_unmade(&self, error: &crate::GpuError) {
        if let Some(count) = self.unmade.tick() {
            tracing::debug!(%error, count, "{}", self.unmade.message());
        }
    }

    /// The title memory opened as heaps.
    #[cfg(test)]
    pub(crate) fn sections(&self) -> &SectionHeaps {
        &self.sections
    }

    /// The pool, which takes no lock of its own.
    pub(crate) fn pool(&self) -> &CommandPool {
        &self.pool
    }

    /// A recording for a title list, or `None` (counted, logged at most
    /// once a second) when the pool has none to give.
    pub(crate) fn recording(&self) -> Option<Recording> {
        match self.pool().acquire() {
            Ok(recording) => Some(recording),
            Err(error) => {
                if let Some(count) = self.pool_full.tick() {
                    tracing::warn!(%error, count, "{}", self.pool_full.message());
                }
                None
            }
        }
    }

    /// The resource table, locked.
    pub(crate) fn resources(&self) -> MutexGuard<'_, Resources> {
        self.resources
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The descriptor cache of `kind`, locked.
    pub(crate) fn cache(&self, kind: CacheKind) -> MutexGuard<'_, DescriptorCache> {
        let cache = match kind {
            CacheKind::Views => &self.views,
            CacheKind::Samplers => &self.samplers,
        };
        cache.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The title released the resource `key` while lists up to `epoch`
    /// may read it: its host home is kept for them, and the host views of
    /// it are named by nothing from now on.
    pub(crate) fn forget_resource(&self, key: ResourceKey, epoch: u64) {
        let home = self.resources().remove(key, epoch);
        self.cache(CacheKind::Views).release_resource(key.id);
        if let Some(Home::Buffer(BufferHome::Section { buffer, .. })) = &home {
            self.release_section(buffer, epoch);
        }
        // The graveyard holds its own reference; this one goes unlocked.
        drop(home);
    }

    /// One title buffer less uses `buffer`'s mapping; the last one unmaps
    /// its pages (its views kept until the GPU passes `epoch`).
    pub(crate) fn release_section(&self, buffer: &Arc<SectionBuffer>, epoch: u64) {
        if let Some(forgotten) = self.sections.release(buffer) {
            self.pages.forgotten(&forgotten, epoch);
        }
    }

    /// Lets go of host objects and descriptor slots no list reads any
    /// more; called with each submission.
    pub(crate) fn retire(&self) {
        let retired = self.pool().retired_epoch();
        let mut buried: [Option<Home>; BURY_BATCH] = [const { None }; BURY_BATCH];
        let count = self.resources().bury(retired, &mut buried);
        // Released after the table's lock: the last reference releases
        // D3D12 objects.
        drop(buried);
        if count == BURY_BATCH {
            tracing::trace!("more released resources wait for the next submission");
        }
        for kind in [CacheKind::Views, CacheKind::Samplers] {
            let mut tables: [Option<Box<dyn TableMemory>>; 8] = Default::default();
            {
                let mut cache = self.cache(kind);
                cache.set_completed(retired);
                cache.collect_tables(retired, &mut tables);
            }
            drop(tables);
        }
        self.pages.retire(self, retired);
    }

    /// Counts a skipped draw or dispatch whose pipeline has `shaders`;
    /// logged at most once a second with the count.
    pub(crate) fn note_skipped(&self, shaders: ShaderHashes) {
        let total = self.skipped.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(count) = self.skipped_log.tick() {
            let [a, b] = shaders.0;
            tracing::info!(
                count,
                total,
                last = format_args!("{a:016x} {b:016x}"),
                "{}",
                self.skipped_log.message()
            );
        }
    }

    /// Draws and dispatches skipped so far.
    pub(crate) fn skipped(&self) -> u64 {
        self.skipped.load(Ordering::Relaxed)
    }

    /// The host home of a new title buffer of `bytes` at title address
    /// `start`: the title's own memory opened as a heap, else a copied
    /// buffer; `None` (logged) when neither can be made. Called when the
    /// resource is made, with no lock held: it calls D3D12.
    pub(crate) fn make_buffer_home(&self, start: u64, bytes: u64) -> Option<BufferHome> {
        match self.sections.open(start, bytes) {
            Ok((buffer, fresh)) => {
                if fresh {
                    self.pages.opened(self, &buffer);
                }
                let offset = start - buffer.base();
                return Some(BufferHome::Section {
                    buffer,
                    offset,
                    bytes,
                });
            }
            Err(error) => {
                if let Some(count) = self.copied.tick() {
                    tracing::debug!(%error, start, count, "{}", self.copied.message());
                }
            }
        }
        let made = usize::try_from(start).map_err(|_| crate::GpuError::OutOfRange {
            what: "title address",
            value: start,
            bound: u64::MAX,
        });
        // SAFETY: the resource being made keeps its title memory alive
        // while its table entry is live, and copies in only then.
        let made = made.and_then(|at| unsafe { HostBuffer::new(self.pool.device(), at, bytes) });
        match made {
            Ok(host) => Some(BufferHome::Copied(Arc::new(host))),
            Err(error) => {
                if let Some(count) = self.no_buffer.tick() {
                    tracing::warn!(%error, count, "{}", self.no_buffer.message());
                }
                None
            }
        }
    }

    /// The host home of live buffer `key`; `None` for a stale key, a
    /// texture, or a buffer that got none.
    pub(crate) fn buffer(&self, key: ResourceKey) -> Option<BufferHome> {
        self.resources().buffer(key)
    }

    /// Copies the title's bytes of `keys` into their homes, for those that
    /// are copies, before a submission that reads them.
    pub(crate) fn copy_in(&self, keys: &[ResourceKey]) {
        let resources = self.resources();
        for &key in keys {
            resources.copy_in(key);
        }
    }

    /// What it holds now, for the diagnostics line.
    pub(crate) fn diagnostics(&self) -> GpuDiagnostics {
        let (resources, kept) = self.resources().counts();
        GpuDiagnostics {
            lists: self.pool().counts(),
            resources,
            kept_for_gpu: kept,
            sections: self.sections.counts(),
            shaders: self.shaders().count(),
            fence_waits: self.fences.waiting(),
            skipped_draws: self.skipped(),
            views: self.cache(CacheKind::Views).counts(),
            samplers: self.cache(CacheKind::Samplers).counts(),
        }
    }

    /// The shader containers, locked.
    pub(crate) fn shaders(&self) -> MutexGuard<'_, Shaders> {
        self.shaders.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The thread that makes host pipelines.
    pub(crate) fn builder(&self) -> &Builder {
        &self.builder
    }

    /// The title events waiting for fences.
    pub(crate) fn fences(&self) -> &FenceWatch {
        &self.fences
    }
}
