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
//!
//! **Reclamation.** What lists read and the device keeps for the GPU
//! (descriptor slots, released resources' host objects, the page table's
//! views, removed slot tables, staging buffers) is stamped with an epoch
//! and the lists that may read it, and let go of with each submission
//! ([`Gpu::retire`]) once the pool's holders free the stamp
//! (`crate::submit::reclaim`): a recording the title keeps open holds
//! back only what it references. The user-data ring follows the same
//! rule by the epochs the pool holds (`crate::binding::ring`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock};

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12DescriptorHeap, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::binding::page_table::PageTable;
use crate::binding::ring::UserDataRing;
use crate::binding::{RootSignatures, StageSet};
use crate::breadcrumbs::{CommandKind, ShaderHashes};
use crate::buffer::{BufferHome, HostBuffer};
use crate::descriptor::{
    CacheKind, DescriptorCache, MAX_HOST_SAMPLER_SLOTS, SlotCounts, TableMemory,
};
use crate::detile::Detiler;
use crate::device::{Caps, HostDevice};
use crate::error::Result;
use crate::section::{SectionBuffer, SectionCounts, SectionHeaps};
use crate::submit::{CommandPool, Holders, Lists, MAX_COMMAND_LISTS, PoolCounts, Recording, Stamp};
use crate::texture::upload_pool::UploadCounts;
use crate::texture::{GpuPass, Hasher, HostTexture, UploadKind, UploadPools};
use crate::xbox::capture;
use crate::xbox::copy_in::{CopyInCounts, CopyNote, SAMPLE_BYTES};
use crate::xbox::counters::CounterLine;
use crate::xbox::fence_watch::FenceWatch;
use crate::xbox::fixed_samplers::{FixedSamplers, MAX_DISTINCT_FIXED_SAMPLERS};
use crate::xbox::frame::FrameClock;
use crate::xbox::indirect_draws::IndirectDraws;
use crate::xbox::indirect_mesh::MeshCounts;
use crate::xbox::page_pool::PagePools;
use crate::xbox::page_views::PageViews;
use crate::xbox::pipeline::Shaders;
use crate::xbox::pipeline_build::Builder;
use crate::xbox::present_trace::PresentTrace;
use crate::xbox::resources::{Home, MAX_RESOURCES, ResourceKey, Resources};
use crate::xbox::targets::TargetHeaps;
use crate::xbox::textures::{TextureCounts, TextureTally};
use crate::xbox::vertex_tables::VertexTables;
use paged_homes::PagedHomes;

/// Host view slots: well above what a frame references, and a sixteenth
/// of NVIDIA's cap.
pub(crate) const DEVICE_VIEW_SLOTS: u32 = 65_536;

/// Fixed view slots for the page table's views of title memory: 16 per
/// open mapping at most, and most mappings need one.
pub(crate) const PAGE_VIEW_SLOTS: u32 = 8_192;

/// The most released host objects one submission lets go of.
const BURY_BATCH: usize = 256;

/// Title texture bytes hashed per frame to find CPU stores into textures.
pub(crate) const HASH_BUDGET: u64 = 32 << 20;

/// The most objects kept for the recordings that read them (the placed
/// buffers of the GPU detiling pass's sources) waiting for the GPU.
pub(crate) const MAX_KEPT: usize = 4_096;

/// The most copied buffers whose homes one look at the resource table
/// takes for a copy in.
const COPY_BATCH: usize = 64;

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
    /// The view cache's fixed slots handed out (the page table's views).
    pub fixed_views: u32,
    /// Removed title heaps' slot tables kept for the GPU.
    pub dying_tables: usize,
    /// Mappings of title memory viewed by the page table, and forgotten
    /// ones whose views are kept for the GPU.
    pub page_views: (usize, usize),
    /// Objects kept for the recordings that read them.
    pub staging: usize,
    /// The upload pools, staging then rows (zeros before the first
    /// upload makes them).
    pub uploads: [UploadCounts; 2],
    /// Title buffers in physical pages read in place (`crate::paged`).
    pub paged_homes: usize,
    /// What became of title textures' host textures so far.
    pub textures: TextureTally,
    /// User-data ring blocks held by recordings, and the ring's blocks.
    pub ring_blocks: (usize, usize),
    /// Vertex buffer table blocks held by recordings, and the pool's
    /// blocks (0 before the pool is made).
    pub vertex_table_blocks: (usize, usize),
    /// Indirect draw record blocks held by recordings, and the pool's
    /// blocks (0 before the program is made).
    pub indirect_draw_blocks: (usize, usize),
}

/// What the frame line counts: draws, dispatches and mesh dispatches
/// recorded, and mesh dispatches skipped.
const RECORDED_KINDS: usize = 4;

/// Where [`Recorded`] counts mesh dispatches skipped.
const MESH_SKIPPED: usize = 3;

/// Draws, dispatches and mesh dispatches recorded since the last frame
/// line, the mesh dispatches skipped, and the line.
#[derive(Debug)]
struct Recorded {
    counts: [AtomicU64; RECORDED_KINDS],
    /// Draws, dispatches and mesh dispatches per frame at the last line,
    /// for the performance panel.
    per_frame: [AtomicU64; 3],
    line: RateLimited,
}

impl Default for Recorded {
    fn default() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; RECORDED_KINDS],
            per_frame: [const { AtomicU64::new(0) }; 3],
            line: RateLimited::new("draws and dispatches recorded"),
        }
    }
}

impl Recorded {
    /// Where a command of `kind` is counted: a draw of any kind, a
    /// dispatch, a mesh dispatch.
    fn slot(kind: CommandKind) -> usize {
        match kind {
            CommandKind::Dispatch => 1,
            CommandKind::Mesh => 2,
            _ => 0,
        }
    }

    /// A frame was presented: logs the line once a second, with the
    /// counts since the last one and per frame.
    fn presented(&self) {
        let Some(frames) = self.line.tick() else {
            return;
        };
        let [draws, dispatches, mesh, mesh_skipped] =
            [0, 1, 2, MESH_SKIPPED].map(|k| self.counts[k].swap(0, Ordering::Relaxed));
        let per_frame = |n: u64| n / frames.max(1);
        for (slot, n) in self.per_frame.iter().zip([draws, dispatches, mesh]) {
            slot.store(per_frame(n), Ordering::Relaxed);
        }
        tracing::info!(
            frames,
            draws,
            dispatches,
            mesh,
            mesh_skipped,
            draws_per_frame = per_frame(draws),
            dispatches_per_frame = per_frame(dispatches),
            mesh_per_frame = per_frame(mesh),
            mesh_skipped_per_frame = per_frame(mesh_skipped),
            "{}",
            self.line.message()
        );
    }
}

/// Whether copied home `host` starts on a 64 KiB page of title memory, so
/// that the page table can map its pages (`crate::xbox::page_views`).
fn starts_a_page(host: &HostBuffer) -> bool {
    host.title_address()
        .is_multiple_of(crate::xbox::layout::KIB_64)
}

/// What texture uploads share: the hash budget, upload memory and the
/// thread that hashes title textures.
#[derive(Debug)]
struct Uploading {
    /// Title texture bytes still to hash this frame.
    hash_budget: AtomicU64,
    /// Texture upload memory, made at the first upload (`None`: D3D12
    /// refused it, and textures are not uploaded).
    pools: OnceLock<Option<UploadPools>>,
    /// The thread that hashes title textures.
    hasher: Hasher,
}

impl Uploading {
    /// The budget full, no upload memory yet, and the thread started.
    ///
    /// # Errors
    /// [`crate::GpuError::Thread`] when the thread cannot start.
    fn new() -> Result<Self> {
        Ok(Self {
            hash_budget: AtomicU64::new(HASH_BUDGET),
            pools: OnceLock::new(),
            hasher: Hasher::new()?,
        })
    }

    /// The upload memory, if the first upload made it.
    fn made(&self) -> Option<&UploadPools> {
        self.pools.get().and_then(Option::as_ref)
    }
}

/// The device-wide host state.
#[derive(Debug)]
pub(crate) struct Gpu {
    device: ID3D12Device,
    caps: Caps,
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
    targets: TargetHeaps,
    page_pools: Mutex<PagePools>,
    fixed_samplers: FixedSamplers,
    /// What the binding of draws counts.
    notes: BindNotes,
    /// Frames presented.
    presents: AtomicU64,
    /// Draws and dispatches recorded, for the frame line.
    recorded: Recorded,
    /// What the pools hold, every ten seconds.
    counters: CounterLine,
    /// What texture uploads share.
    uploading: Uploading,
    /// Objects recordings read, with their stamps.
    kept: Mutex<VecDeque<(Stamp, ID3D12Resource)>>,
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
    /// What became of title textures' host textures.
    texture_counts: TextureCounts,
    /// What watches the presented frame, as the environment asks.
    watchers: Watchers,
    /// Programs of ours, each compiled at its first use.
    own: OwnPrograms,
    /// Textures uploaded by the detiling pass so far.
    detiles: AtomicU64,
    /// Copies in: the lock they hold, what they cost, and the paged homes
    /// they look at.
    copies: Copies,
}

/// What copies in share.
#[derive(Debug, Default)]
struct Copies {
    /// Held shared while copied buffers' bytes are copied in, which is
    /// done with the resource table's lock let go; taken whole before
    /// title memory is freed ([`Gpu::free_title_memory`]), so no copy
    /// reads memory freed under it.
    gate: RwLock<()>,
    /// What copies in cost, for their line.
    counts: CopyInCounts,
    /// Title buffers in physical pages read in place (`crate::paged`),
    /// whose copies are copied in only once something reads them, and
    /// whose runs are looked at again before a submission.
    paged: PagedHomes,
}

/// What watches the presented frame: `PVI_CAPTURE`'s worker
/// (`crate::xbox::capture`) and the present trace
/// (`crate::xbox::present_trace`), each when the environment turns it on.
#[derive(Debug)]
struct Watchers {
    capture: Option<capture::Worker>,
    trace: Option<PresentTrace>,
}

impl Watchers {
    fn from_env() -> Self {
        Self {
            capture: capture::Worker::from_env(),
            trace: PresentTrace::from_env(),
        }
    }
}

/// Programs of ours the device records on title lists, each compiled at
/// its first use, and the memory of the vertex buffer tables it writes
/// for them; `None` when one could not be made (logged).
#[derive(Debug, Default)]
struct OwnPrograms {
    /// The GPU detiling pass (without it textures are detiled on the
    /// CPU).
    detiler: OnceLock<Option<Detiler>>,
    /// The check of indirect mesh dispatches' group counts (without it
    /// they are skipped).
    mesh_counts: OnceLock<Option<MeshCounts>>,
    /// The copy of indirect draw records behind their base vertices
    /// (without it such executions are skipped).
    indirect_draws: OnceLock<Option<IndirectDraws>>,
    /// The memory vertex buffer tables are written in, made with the
    /// first raw vertex program (without it vertex table draws are
    /// skipped).
    vertex_tables: OnceLock<Option<VertexTables>>,
}

/// What the binding of draws counts, each logged at most once a second.
#[derive(Debug)]
struct BindNotes {
    /// Views programs index by computed indices are not made by the
    /// binding.
    computed: RateLimited,
    /// User data whose root argument was not set or not in a heap.
    unresolved: RateLimited,
    /// A view or sampler a program declares could not be made.
    unmade: RateLimited,
    /// A draw's programs could not be bound.
    unbound: RateLimited,
}

impl Default for BindNotes {
    fn default() -> Self {
        Self {
            computed: RateLimited::new(
                "views read at computed indices are bound as the slot table holds them",
            ),
            unresolved: RateLimited::new(
                "user data whose root argument the title did not set, or not in its heap, read as 0",
            ),
            unmade: RateLimited::new("a view or sampler a program reads could not be made"),
            unbound: RateLimited::new("a draw's programs could not be bound; it was skipped"),
        }
    }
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
        let samplers = DescriptorCache::with_fixed(
            host,
            CacheKind::Samplers,
            MAX_HOST_SAMPLER_SLOTS - MAX_DISTINCT_FIXED_SAMPLERS,
            1,
            MAX_DISTINCT_FIXED_SAMPLERS,
        )?;
        let host_heaps = [views.heap().clone(), samplers.heap().clone()];
        let roots = Arc::new(RootSignatures::new(host.device())?);
        Ok(Self {
            device: host.device().clone(),
            caps: host.caps(),
            pool: CommandPool::new(host, MAX_COMMAND_LISTS)?,
            fences: FenceWatch::new()?,
            resources: Mutex::new(Resources::default()),
            sections: SectionHeaps::new(host.device())?,
            views: Mutex::new(views),
            samplers: Mutex::new(samplers),
            host_heaps,
            builder: Builder::new(host.device(), host.caps(), &roots)?,
            roots,
            ring: UserDataRing::new(host.device())?,
            pages: PageViews::new(host.device())?,
            frames: FrameClock::default(),
            targets: TargetHeaps::new(host.device())?,
            page_pools: Mutex::new(PagePools::default()),
            fixed_samplers: FixedSamplers::new(host.device())?,
            notes: BindNotes::default(),
            presents: AtomicU64::new(0),
            recorded: Recorded::default(),
            counters: CounterLine::new(host.device()),
            uploading: Uploading::new()?,
            kept: Mutex::new(VecDeque::with_capacity(MAX_KEPT)),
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
            texture_counts: TextureCounts::default(),
            watchers: Watchers::from_env(),
            own: OwnPrograms::default(),
            detiles: AtomicU64::new(0),
            copies: Copies::default(),
        })
    }

    /// The indirect draw program, compiled at its first use; `None`
    /// (logged once) when it cannot be.
    pub(crate) fn indirect_draws(&self) -> Option<&IndirectDraws> {
        self.own
            .indirect_draws
            .get_or_init(|| {
                IndirectDraws::new(&self.device)
                    .inspect_err(|error| {
                        tracing::warn!(%error, "indirect draws of a base vertex are skipped");
                    })
                    .ok()
            })
            .as_ref()
    }

    /// The check of indirect mesh dispatches' group counts
    /// (`crate::xbox::indirect_mesh`), compiled the first time; `None`
    /// when it cannot be (logged once).
    pub(crate) fn mesh_counts(&self) -> Option<&MeshCounts> {
        self.own
            .mesh_counts
            .get_or_init(|| {
                MeshCounts::new(&self.device)
                    .inspect_err(|error| {
                        tracing::warn!(%error, "indirect mesh dispatches are skipped");
                    })
                    .ok()
            })
            .as_ref()
    }

    /// The present trace, when `PVI_TRACE_PRESENT` turns it on.
    pub(crate) fn trace(&self) -> Option<&PresentTrace> {
        self.watchers.trace.as_ref()
    }

    /// The frame capture worker, when `PVI_CAPTURE` turns it on.
    pub(crate) fn capture(&self) -> Option<&capture::Worker> {
        self.watchers.capture.as_ref()
    }

    /// The host device.
    pub(crate) fn device(&self) -> &ID3D12Device {
        &self.device
    }

    /// What became of title textures' host textures.
    pub(crate) fn texture_counts(&self) -> &TextureCounts {
        &self.texture_counts
    }

    /// What the host device can do.
    pub(crate) fn caps(&self) -> Caps {
        self.caps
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

    /// Makes the pool of vertex buffer tables if it is not made: called
    /// where no lock is held, as opening its memory as a heap calls
    /// D3D12.
    pub(crate) fn make_vertex_tables(&self) {
        self.own
            .vertex_tables
            .get_or_init(|| VertexTables::new(self));
    }

    /// The pool of vertex buffer tables, if it is made.
    pub(crate) fn vertex_tables(&self) -> Option<&VertexTables> {
        self.own.vertex_tables.get().and_then(Option::as_ref)
    }

    /// The registered page pools, locked; nothing else is done under it.
    pub(crate) fn page_pools(&self) -> MutexGuard<'_, PagePools> {
        self.page_pools
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The samplers programs fix.
    pub(crate) fn fixed_samplers(&self) -> &FixedSamplers {
        &self.fixed_samplers
    }

    /// Counts a draw whose programs read views at computed indices, which
    /// the binding does not make; logged at most once a second.
    pub(crate) fn note_computed(&self, views: usize) {
        if let Some(draws) = self.notes.computed.tick() {
            tracing::debug!(draws, views, "{}", self.notes.computed.message());
        }
    }

    /// The rings of host target views.
    pub(crate) fn targets(&self) -> &TargetHeaps {
        &self.targets
    }

    /// The frame clock.
    pub(crate) fn frames(&self) -> &FrameClock {
        &self.frames
    }

    /// Frames presented so far: the frame texture checks are counted in.
    pub(crate) fn frame(&self) -> u64 {
        self.presents.load(Ordering::Acquire)
    }

    /// The title texture bytes still to hash this frame.
    pub(crate) fn hash_budget(&self) -> &AtomicU64 {
        &self.uploading.hash_budget
    }

    /// A frame was presented: the hash budget starts again. Once a
    /// second, the draws and dispatches recorded since the last line are
    /// logged, with their count per frame.
    pub(crate) fn presented(&self) {
        self.presents.fetch_add(1, Ordering::AcqRel);
        self.uploading
            .hash_budget
            .store(HASH_BUDGET, Ordering::Release);
        self.recorded.presented();
        self.copies.counts.presented();
    }

    /// Draws, dispatches and mesh dispatches per frame, as of the last
    /// frame line (once a second).
    pub(crate) fn recorded_per_frame(&self) -> [u64; 3] {
        self.recorded
            .per_frame
            .each_ref()
            .map(|n| n.load(Ordering::Relaxed))
    }

    /// Counts a draw, dispatch or mesh dispatch (`kind`) recorded with
    /// its pipeline bound, for the frame line.
    pub(crate) fn note_recorded(&self, kind: CommandKind) {
        self.recorded.counts[Recorded::slot(kind)].fetch_add(1, Ordering::Relaxed);
    }

    /// Counts a mesh dispatch skipped, for the frame line (it is counted
    /// with every skipped command too, [`Gpu::note_skipped`]).
    pub(crate) fn note_mesh_skipped(&self) {
        self.recorded.counts[MESH_SKIPPED].fetch_add(1, Ordering::Relaxed);
    }

    /// Keeps `object` for the recording of `stamp`, which reads it, until
    /// the rule frees the stamp. Past [`MAX_KEPT`] the oldest is let go
    /// early (logged).
    pub(crate) fn keep(&self, stamp: Stamp, object: ID3D12Resource) {
        let early = {
            let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
            let early = (kept.len() >= MAX_KEPT).then(|| kept.pop_front()).flatten();
            kept.push_back((stamp, object));
            early
        };
        if early.is_some() {
            tracing::warn!("too many staging buffers wait for the GPU; the oldest was let go");
        }
        drop(early);
    }

    /// The thread that hashes title textures.
    pub(crate) fn hasher(&self) -> &Hasher {
        &self.uploading.hasher
    }

    /// Texture upload memory, made now if it is not yet; `None` (logged
    /// once) when D3D12 refused it.
    fn uploads(&self) -> Option<&UploadPools> {
        self.uploading
            .pools
            .get_or_init(|| {
                UploadPools::new(&self.device)
                    .inspect_err(|error| {
                        tracing::warn!(%error, "no texture upload memory; textures are not uploaded");
                    })
                    .ok()
            })
            .as_ref()
    }

    /// Records the upload of `texture` into `list`, the list of the
    /// recording `stamp` names, detiled on the CPU; whether it did
    /// (`crate::texture::HostTexture::upload`).
    pub(crate) fn upload_on_cpu(
        &self,
        list: &ID3D12GraphicsCommandList,
        stamp: Stamp,
        texture: &HostTexture,
    ) -> bool {
        self.uploads()
            .is_some_and(|pools| texture.upload(&self.device, list, pools, stamp))
    }

    /// Lets go of the objects `holders` frees, after the lock:
    /// [`BURY_BATCH`] at most, of as many looked at; those still read go
    /// to the back.
    fn release_kept(&self, holders: &Holders) {
        let mut done: [Option<ID3D12Resource>; BURY_BATCH] = [const { None }; BURY_BATCH];
        {
            let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
            let mut n = 0;
            let looks = kept.len().min(MAX_KEPT);
            for _ in 0..looks {
                if n == done.len() {
                    break;
                }
                let Some((stamp, object)) = kept.pop_front() else {
                    break;
                };
                if holders.frees(stamp) {
                    done[n] = Some(object);
                    n += 1;
                } else {
                    kept.push_back((stamp, object));
                }
            }
        }
        drop(done);
    }

    /// Objects kept for the GPU.
    fn kept_count(&self) -> usize {
        self.kept
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// The host write of `len` bytes at title address `at` (a file read)
    /// changes the textures over it: they are uploaded at their next use.
    pub(crate) fn note_title_write(&self, at: u64, len: u64) {
        let mut changed: [Option<Arc<HostTexture>>; 64] = [const { None }; 64];
        self.resources().textures_over(at, len, &mut changed);
        for texture in changed.iter().flatten() {
            texture.mark_changed();
        }
    }

    /// Counts `count` user-data dwords that read as 0 for want of their
    /// root argument; logged at most once a second.
    pub(crate) fn note_unresolved(&self, count: u32) {
        if let Some(draws) = self.notes.unresolved.tick() {
            tracing::debug!(draws, last = count, "{}", self.notes.unresolved.message());
        }
    }

    /// Counts a draw whose programs could not be bound (it is skipped as
    /// well); logged at most once a second.
    pub(crate) fn note_unbound(&self, why: &crate::xbox::bind::Unbound) {
        if let Some(count) = self.notes.unbound.tick() {
            tracing::debug!(%why, count, "{}", self.notes.unbound.message());
        }
    }

    /// Counts a view or sampler that could not be made; logged at most
    /// once a second.
    pub(crate) fn note_unmade(&self, error: &crate::GpuError) {
        if let Some(count) = self.notes.unmade.tick() {
            tracing::debug!(%error, count, "{}", self.notes.unmade.message());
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

    /// The title released the resource `key` when the pool's epoch was
    /// `epoch`: the host views of it are named by nothing from now on,
    /// and its host home is kept for the lists that may read it (those
    /// that used it, directly or through its views, and those in flight).
    pub(crate) fn forget_resource(&self, key: ResourceKey, epoch: u64) {
        let removed = self.resources().remove(key);
        let viewers = self.cache(CacheKind::Views).release_resource(key.id);
        let Some((home, users)) = removed else {
            return;
        };
        if let Home::Texture(texture) = &home {
            texture.mark_released();
            self.uploading.hasher.close_gate();
        }
        match &home {
            Home::Buffer(BufferHome::Section { buffer, .. }) => self.release_section(buffer, epoch),
            Home::Buffer(BufferHome::Copied(host)) => self.unmap_copy(host, epoch),
            Home::Buffer(BufferHome::Paged(paged)) => self.release_paged(paged, epoch),
            Home::Texture(_) => {}
        }
        let lists = users | viewers | self.pool().in_flight();
        self.resources().entomb(Stamp::new(epoch, lists), home);
    }

    /// Records the upload of `texture` into `list`, the list of the
    /// recording `stamp` names, by the GPU detiling pass (`crate::detile`)
    /// from the section its title memory lies in; whether it did (if not,
    /// the texture is uploaded on the CPU).
    ///
    /// Only a section a title buffer has opened already is used, counted
    /// once more for the upload and released at once after; its placed
    /// buffer, which keeps the heap and the memory, is kept until the list
    /// has run, as the rows' lease is held. A section is not opened for a
    /// texture alone yet (`docs/textures.md`); title memory freed under an
    /// open heap waits for it ([`Gpu::free_title_memory`]), so one could
    /// be.
    ///
    /// # Errors
    /// What the pass's upload fails with.
    pub(crate) fn upload_on_gpu(
        &self,
        list: &ID3D12GraphicsCommandList,
        stamp: Stamp,
        texture: &HostTexture,
    ) -> Result<bool> {
        if !texture.detiles_on_gpu() {
            return Ok(false);
        }
        let _timed = crate::timing::UPLOAD_GPU.start();
        let detiler = self.own.detiler.get_or_init(|| {
            Detiler::new(&self.device)
                .inspect_err(|error| tracing::warn!(%error, "textures are detiled on the CPU"))
                .ok()
        });
        let (Some(detiler), Some(pools)) = (detiler.as_ref(), self.uploads()) else {
            return Ok(false);
        };
        let (at, bytes) = texture.title();
        let Some(section) = self.sections.use_existing(at, bytes) else {
            return Ok(false);
        };
        // The compute root signature restored after the pass indexes the
        // host heaps directly, so they are set first (D3D12 asks for
        // them before such a root signature); setting the same heaps
        // again changes nothing a draw bound.
        crate::xbox::bind::set_host_heaps(self, list);
        let pass = GpuPass {
            detiler,
            restore: Some(self.roots.get(StageSet::Compute)),
            pools,
            stamp,
        };
        let uploaded = texture.upload_on_gpu(&self.device, list, &pass, &section);
        let placed = section.resource().clone();
        self.release_section(&section, stamp.epoch);
        drop(section);
        let done = uploaded?;
        if done {
            self.keep(stamp, placed);
            if self.detiles.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::info!("a title texture was detiled on the GPU");
            }
        }
        Ok(done)
    }

    /// The host GPU address of title memory `at..at + bytes` in a mapping
    /// a title buffer has opened as a heap, and the mapping's placed
    /// buffer, for a recording to read where no title resource holds the
    /// memory (the console reads any GPU address; Grand Theft Auto VI
    /// draws its menus from vertex and index data in such memory). The
    /// open table is looked up and nothing more, so a draw may ask (no
    /// system call, no count); the caller keeps the placed buffer, which
    /// keeps the heap and the memory, until the recording has run
    /// ([`Gpu::keep`]). `None` when no open mapping holds all of it: a
    /// mapping is not opened for this alone.
    pub(crate) fn mapped_memory(&self, at: u64, bytes: u64) -> Option<(u64, ID3D12Resource)> {
        let section = self.sections.holding(at, bytes)?;
        let address = section.gpu_address(at)?;
        Some((address, section.resource().clone()))
    }

    /// Textures uploaded by the GPU detiling pass so far.
    #[cfg(test)]
    pub(crate) fn detiled_on_gpu(&self) -> u64 {
        self.detiles.load(Ordering::Relaxed)
    }

    /// Frees title memory `memory` of a released resource or heap once no
    /// heap is open on it (`SectionHeaps::free_when_closed`): a released
    /// buffer's home keeps its mapping's heap open for the GPU after the
    /// title lets go of it.
    pub(crate) fn free_title_memory(&self, memory: crate::xbox::hle::TitleAllocation) {
        // Copies in under way end first; later ones no longer find the
        // released resource in the table.
        drop(
            self.copies
                .gate
                .write()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let (at, bytes) = (memory.address(), memory.bytes());
        self.sections.free_when_closed(at, bytes, Box::new(memory));
    }

    /// The copied home `host` of a released buffer leaves the page table,
    /// if it was in it; its views are kept for the lists in flight until
    /// they pass `epoch`.
    pub(crate) fn unmap_copy(&self, host: &HostBuffer, epoch: u64) {
        if starts_a_page(host) {
            self.pages
                .unmap(host.title_address(), host.bytes(), epoch, self.pool());
        }
    }

    /// One title buffer less uses `buffer`'s mapping; the last one unmaps
    /// its pages (its views kept for the lists in flight then, until they
    /// pass `epoch`).
    pub(crate) fn release_section(&self, buffer: &Arc<SectionBuffer>, epoch: u64) {
        if let Some(forgotten) = self.sections.release(buffer) {
            self.pages.forgotten(&forgotten, epoch, self.pool());
        }
    }

    /// The host home of live buffer `key` for the recording of `lists` to
    /// use directly (a copy, a vertex buffer, a write): once the buffer is
    /// released, the home is kept for them.
    pub(crate) fn use_buffer(&self, key: ResourceKey, lists: Lists) -> Option<BufferHome> {
        self.resources().use_buffer(key, lists)
    }

    /// Lets go of host objects and descriptor slots no list reads any
    /// more, as the pool's holders say now; called with each submission.
    /// Every ten seconds, logs what the pools hold, with the process's
    /// commit and the adapter's memory (`crate::xbox::counters`).
    pub(crate) fn retire(&self) {
        let _timed = crate::timing::RETIRE.start();
        let holders = self.pool().holders();
        let mut buried: [Option<Home>; BURY_BATCH] = [const { None }; BURY_BATCH];
        let count = self.resources().bury(&holders, &mut buried);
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
                cache.set_holders(&holders);
                cache.collect_tables(&holders, &mut tables);
            }
            drop(tables);
        }
        self.pages.retire(self, &holders);
        self.release_kept(&holders);
        if let Some(pools) = self.uploading.made() {
            pools.release(&holders);
        }
        // Here rather than at a present: a title that submits without
        // presenting (a loading screen that hangs) still gets the line.
        if self.counters.due() {
            self.counters.log(&self.diagnostics());
            crate::xbox::native_census::log_line();
            self.builder.mesh_tally().log_line();
        }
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
                    let held = usize::try_from(start)
                        .ok()
                        .and_then(crate::os::allocation_of)
                        .unwrap_or_default();
                    tracing::debug!(
                        %error,
                        start,
                        bytes,
                        count,
                        allocation = held.base,
                        kind = format_args!("{:#x}", held.kind),
                        committed = held.committed,
                        other = held.other,
                        regions = held.regions,
                        "{}",
                        self.copied.message()
                    );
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
        match made.map(Arc::new) {
            Ok(host) => {
                if let Some(paged) = self.make_paged(start, bytes, &host) {
                    return Some(BufferHome::Paged(paged));
                }
                if starts_a_page(&host) {
                    self.pages
                        .map(self, host.resource(), host.title_address(), host.bytes());
                }
                Some(BufferHome::Copied(host))
            }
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
    /// are copies, before a submission that reads them. The homes are
    /// taken from the resource table [`COPY_BATCH`] at a time and copied
    /// with its lock let go, so the lists being recorded meanwhile do not
    /// wait for the copy.
    pub(crate) fn copy_in(&self, keys: &[ResourceKey]) {
        let _timed = crate::timing::COPY_IN.start();
        let _copying = self
            .copies
            .gate
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        self.check_paged();
        for batch in keys.chunks(COPY_BATCH) {
            let mut homes: [Option<Arc<HostBuffer>>; COPY_BATCH] = [const { None }; COPY_BATCH];
            {
                let resources = self.resources();
                for (home, &key) in homes.iter_mut().zip(batch) {
                    *home = resources.copied_home(key);
                }
            }
            let frame = self.presents.load(Ordering::Acquire);
            for home in homes.iter().flatten() {
                // SAFETY: the resource was live in the table just now, and
                // its title memory is freed only once the gate is taken
                // whole (`free_title_memory`), which this hold keeps out.
                unsafe { self.copy_home(home, frame) };
            }
        }
    }

    /// Copies `home` in during frame `frame`, and counts it.
    ///
    /// # Safety
    /// As [`HostBuffer::copy_in`].
    unsafe fn copy_home(&self, home: &HostBuffer, frame: u64) {
        let repeat = home.note_copied(frame);
        let (sampled, changed) = if vi_core::timing::enabled() {
            // SAFETY: promised by the caller.
            unsafe { home.sample_changes(SAMPLE_BYTES) }
        } else {
            (0, 0)
        };
        // SAFETY: promised by the caller.
        let copied = unsafe { home.copy_in(0, home.bytes()) };
        self.copies.counts.add(CopyNote {
            bytes: home.bytes(),
            copied,
            sampled,
            changed,
            repeat,
        });
    }

    /// What it holds now, for the diagnostics line.
    pub(crate) fn diagnostics(&self) -> GpuDiagnostics {
        let (resources, kept) = self.resources().counts();
        let (fixed_views, dying_tables) = {
            let views = self.cache(CacheKind::Views);
            (views.fixed_counts().0, views.dying_tables())
        };
        let dying_tables = dying_tables + self.cache(CacheKind::Samplers).dying_tables();
        GpuDiagnostics {
            fixed_views,
            dying_tables,
            page_views: self.pages.counts(),
            staging: self.kept_count(),
            uploads: self
                .uploading
                .made()
                .map_or_else(Default::default, |pools| {
                    [UploadKind::Staging, UploadKind::Rows].map(|k| pools.counts(k))
                }),
            paged_homes: self.copies.paged.count(),
            textures: self.texture_counts.tally(),
            ring_blocks: self.ring.counts(self.pool()),
            vertex_table_blocks: self
                .vertex_tables()
                .map_or((0, 0), |t| t.counts(self.pool())),
            indirect_draw_blocks: self
                .own
                .indirect_draws
                .get()
                .and_then(Option::as_ref)
                .map_or((0, 0), |t| t.counts(self.pool())),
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

#[path = "paged_homes.rs"]
pub(crate) mod paged_homes;

#[cfg(test)]
#[path = "reclaim_tests.rs"]
mod reclaim_tests;
