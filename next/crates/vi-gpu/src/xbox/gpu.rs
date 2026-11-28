//! What the device's children share on the host: the command list pool
//! every title list records into, the thread that sets title events for
//! fences, the table of title resources, and the host descriptor caches
//! of the title's shader-visible heaps. The device object owns one
//! [`Gpu`], made with its host device; children reach it through their
//! device reference.
//!
//! Locks are taken one at a time, never nested; the pool takes none.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use vi_core::RateLimited;

use crate::breadcrumbs::ShaderHashes;
use crate::buffer::{BufferHome, HostBuffer};
use crate::descriptor::{CacheKind, DescriptorCache, MAX_HOST_SAMPLER_SLOTS, SlotCounts};
use crate::device::HostDevice;
use crate::error::Result;
use crate::section::{SectionCounts, SectionHeaps};
use crate::submit::{CommandPool, MAX_COMMAND_LISTS, PoolCounts, Recording};
use crate::xbox::fence_watch::FenceWatch;
use crate::xbox::pipeline::{Builder, Shaders};
use crate::xbox::resources::{Home, MAX_RESOURCES, ResourceKey, Resources};

/// Host view slots: well above what a frame references, and a sixteenth
/// of NVIDIA's cap.
pub(crate) const DEVICE_VIEW_SLOTS: u32 = 65_536;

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
    pool: CommandPool,
    fences: FenceWatch,
    resources: Mutex<Resources>,
    sections: SectionHeaps,
    views: Mutex<DescriptorCache>,
    samplers: Mutex<DescriptorCache>,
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
}

impl Gpu {
    /// The state for `host`, with a pool of up to [`MAX_COMMAND_LISTS`]
    /// lists.
    ///
    /// # Errors
    /// What the pool or the fence event thread fail with.
    pub(crate) fn new(host: &HostDevice) -> Result<Self> {
        Ok(Self {
            pool: CommandPool::new(host, MAX_COMMAND_LISTS)?,
            fences: FenceWatch::new()?,
            resources: Mutex::new(Resources::default()),
            sections: SectionHeaps::new(host.device())?,
            views: Mutex::new(DescriptorCache::new(
                host,
                CacheKind::Views,
                DEVICE_VIEW_SLOTS,
                MAX_RESOURCES,
            )?),
            samplers: Mutex::new(DescriptorCache::new(
                host,
                CacheKind::Samplers,
                MAX_HOST_SAMPLER_SLOTS,
                1,
            )?),
            shaders: Mutex::new(Shaders::default()),
            builder: Builder::new(host.device())?,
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
        })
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
            self.sections.release(buffer);
        }
        // The graveyard holds its own reference; this one goes unlocked.
        drop(home);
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
        self.cache(CacheKind::Views).set_completed(retired);
        self.cache(CacheKind::Samplers).set_completed(retired);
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
            Ok(buffer) => {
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

    /// The title memory opened as heaps.
    pub(crate) fn sections(&self) -> &SectionHeaps {
        &self.sections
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
