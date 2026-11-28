//! What the device's children share on the host: the command list pool
//! every title list records into, the thread that sets title events for
//! fences, the table of title resources, and the host descriptor caches
//! of the title's shader-visible heaps. The device object owns one
//! [`Gpu`], made with its host device; children reach it through their
//! device reference.
//!
//! Locks are taken one at a time, never nested, except that the pool's
//! may be taken before the resource table's.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use vi_core::RateLimited;

use crate::breadcrumbs::ShaderHashes;
use crate::buffer::HostBuffer;
use crate::descriptor::{CacheKind, DescriptorCache, MAX_HOST_SAMPLER_SLOTS, SlotCounts};
use crate::device::HostDevice;
use crate::error::Result;
use crate::submit::{CommandPool, MAX_COMMAND_LISTS, PoolCounts, Recording};
use crate::xbox::fence_watch::FenceWatch;
use crate::xbox::pipeline::{Builder, Shaders};
use crate::xbox::resources::{MAX_RESOURCES, ResourceKey, Resources};

/// Host view slots: well above what a frame references, and a sixteenth
/// of NVIDIA's cap.
pub(crate) const DEVICE_VIEW_SLOTS: u32 = 65_536;

/// What the device's host state holds, for the diagnostics line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDiagnostics {
    /// The command list pool.
    pub lists: PoolCounts,
    /// Title resources alive.
    pub resources: usize,
    /// Host objects of released resources kept for the GPU.
    pub kept_for_gpu: usize,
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
    pool: Mutex<CommandPool>,
    fences: FenceWatch,
    resources: Mutex<Resources>,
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
}

impl Gpu {
    /// The state for `host`, with a pool of up to [`MAX_COMMAND_LISTS`]
    /// lists.
    ///
    /// # Errors
    /// What the pool or the fence event thread fail with.
    pub(crate) fn new(host: &HostDevice) -> Result<Self> {
        Ok(Self {
            pool: Mutex::new(CommandPool::new(host, MAX_COMMAND_LISTS)?),
            fences: FenceWatch::new()?,
            resources: Mutex::new(Resources::default()),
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
        })
    }

    /// The pool, locked (also after a panic elsewhere: its state changes
    /// in single steps).
    pub(crate) fn pool(&self) -> MutexGuard<'_, CommandPool> {
        self.pool.lock().unwrap_or_else(PoisonError::into_inner)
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
        self.resources().remove(key, epoch);
        self.cache(CacheKind::Views).release_resource(key.id);
    }

    /// Lets go of host objects and descriptor slots no list reads any
    /// more; called with each submission.
    pub(crate) fn retire(&self) {
        let retired = self.pool().retired_epoch();
        self.resources().bury(retired);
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

    /// The host home of buffer `key`, made the first time; `None` (logged)
    /// for a stale key, a texture, or a buffer the host refuses.
    pub(crate) fn host_buffer(&self, key: ResourceKey) -> Option<Arc<HostBuffer>> {
        let device = self.pool().device().clone();
        let made = self.resources().host_buffer(key, |start, bytes| {
            let start = usize::try_from(start).unwrap_or(0);
            // SAFETY: the table keeps the resource's title memory alive
            // while its entry is live, and copies in only then.
            unsafe { HostBuffer::new(&device, start, bytes) }
        });
        match made {
            Ok(host) => Some(host),
            Err(error) => {
                if let Some(count) = self.no_buffer.tick() {
                    tracing::warn!(%error, count, "{}", self.no_buffer.message());
                }
                None
            }
        }
    }

    /// Copies the title's bytes of `keys` into their host homes, before a
    /// submission that reads them.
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
