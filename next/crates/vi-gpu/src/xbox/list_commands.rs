//! The commands of D3D12.X command lists, recorded into host lists as the
//! title calls them.
//!
//! **The console's contract.** The list methods are PC's
//! `ID3D12GraphicsCommandList` in PC order up to the clears (0x1a0), then
//! the console's; Grand Theft Auto VI's newer layout inserts two methods
//! before `ExecuteIndirect`, so everything from 0x1d8 on is two slots
//! later (as the old runtime found it, `crates/pvi-gpu/src/list.rs`).
//!
//! **What we do.** State the host takes as it is (viewports, scissors,
//! blend factor, stencil reference) goes straight to the host list; the
//! topology goes as the host numbers it ([`crate::xbox::topology`]). Root arguments are kept per bind point
//! ([`crate::xbox::list_root`]); inputs, targets and clears are
//! [`crate::xbox::list_output`], indirect execution
//! [`crate::xbox::indirect`]. A draw or dispatch runs only when its
//! pipeline has a host pipeline ([`crate::xbox::pipeline::request`]) and
//! its programs bind ([`crate::xbox::bind`]); otherwise it is skipped and
//! counted, never waited for. A command runs only a pipeline of its kind
//! (a dispatch a compute pipeline, a mesh dispatch a mesh pipeline, a draw
//! a graphics pipeline). Mesh dispatches (0x408, the console's 0x3f8 two
//! slots later, and the console's direct `DispatchMeshX`) are recorded on
//! the host list's `ID3D12GraphicsCommandList6`, which the pool keeps for
//! each list; one of more groups than the host takes is skipped, counted,
//! and the frame line counts mesh dispatches recorded and skipped. A command that runs is
//! recorded between breadcrumbs that carry its pipeline's shader hashes. Unordered access
//! and aliasing barriers become host barriers on every resource; the
//! title's transitions are not followed: buffers stay in the common state
//! and are promoted on use, except that copies, resolves and indirect
//! executions move theirs by the list's buffer states and every draw or
//! dispatch moves those back to common first
//! (`crate::xbox::buffer_states`), and textures are moved by the list's
//! own state table (`crate::xbox::textures`). A buffer copy copies between the buffers' host
//! homes; a buffer with a copied home is copied in from title memory when
//! the list is submitted ([`DrawState::touch`]).

use std::sync::Arc;

use vi_core::RateLimited;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_TYPE,
    D3D12_RESOURCE_BARRIER_TYPE_ALIASING, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_UAV_BARRIER,
    D3D12_VIEWPORT, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList6, ID3D12Resource,
};
use windows::core::Interface;

use crate::binding::StageSet;
use crate::binding::ring::Cursor;
use crate::binding::user_data::RootArgs;
use crate::binding::vertex_table::{VertexView, VertexViews};
use crate::breadcrumbs::{CommandKind, ShaderHashes};
use crate::buffer::BufferHome;
use crate::submit::Recording;
use crate::xbox::bind::{self, DrawValues, SamplerTables};
use crate::xbox::buffer_states::{AfterUse, BufferStates};
use crate::xbox::fence_watch::Mirror;
use crate::xbox::gpu::Gpu;
use crate::xbox::list::with_recording;
use crate::xbox::object::{Held, This, guard};
use crate::xbox::pipeline;
use crate::xbox::pipeline_build::Build;
use crate::xbox::present_trace::{DrawTargets, DrawViews, Outcome};
use crate::xbox::resource;
use crate::xbox::resources::ResourceKey;
use crate::xbox::textures::TextureStates;

/// The most distinct resources one list uses before more are not copied
/// in (logged).
pub(crate) const MAX_TOUCHED: usize = 4_096;

/// The most fence signals one list's bottom-of-pipe writes ask for.
pub(crate) const MAX_LIST_SIGNALS: usize = 8;

/// The most mappings one recording notes as kept for it; past them, each
/// further use keeps its mapping again.
pub(crate) const MAX_LIST_MAPPINGS: usize = 8;

/// The fence signals a list asks for, made by its queue after it.
pub(crate) type Signals = [Option<(Arc<Mirror>, u64)>; MAX_LIST_SIGNALS];

/// What a list has set that later commands use.
#[derive(Debug, Default)]
pub(crate) struct DrawState {
    /// The pipeline set, held while the list may use it.
    pipeline: Option<Held>,
    /// The descriptor heaps set (views, samplers).
    pub(crate) heaps: [Option<Held>; 2],
    /// The compute bind point's root arguments.
    pub(crate) compute_args: Box<RootArgs>,
    /// The graphics bind point's root arguments.
    pub(crate) graphics_args: Box<RootArgs>,
    /// Where the next draw's user data goes in the ring.
    pub(crate) cursor: Cursor,
    /// Whether the host heaps are set on this recording.
    pub(crate) host_heaps_set: bool,
    /// The states the list put textures in.
    pub(crate) textures: TextureStates,
    /// The root signature set on this recording.
    pub(crate) bound_set: Option<StageSet>,
    /// The resources the list uses, each once.
    touched: Vec<ResourceKey>,
    /// Resources not recorded: `touched` was full.
    untouched: u32,
    /// Fence values the list's bottom-of-pipe writes set.
    signals: Signals,
    /// The placed buffers of mappings this recording reads outside any
    /// title resource, kept for it already (as addresses; 0 is free).
    mappings: [usize; MAX_LIST_MAPPINGS],
    /// The sampler tables read at computed indices this recording has
    /// made whole.
    pub(crate) sampler_tables: SamplerTables,
    /// The vertex buffers the list set, for vertex buffer tables.
    pub(crate) vertex_views: VertexViews,
    /// Where the recording writes its next vertex buffer table.
    pub(crate) table_cursor: Cursor,
    /// The table of the buffers set now, if this recording wrote one.
    pub(crate) vertex_table: Option<u64>,
    /// Where the recording writes its next indirect draw records
    /// (`crate::xbox::indirect_draws`).
    pub(crate) draws_cursor: Cursor,
    /// The buffers copies, resolves and indirect executions moved out of
    /// common since the last draw.
    pub(crate) buffers: BufferStates,
    /// The targets bound, as the present trace names them.
    pub(crate) targets: DrawTargets,
    /// What the command being bound reads and writes through views, as
    /// the present trace names them.
    pub(crate) views: DrawViews,
}

impl DrawState {
    /// A state with room for [`MAX_TOUCHED`] resources.
    pub(crate) fn new() -> Self {
        Self {
            touched: Vec::with_capacity(MAX_TOUCHED),
            textures: TextureStates::new(),
            ..Self::default()
        }
    }

    /// Forgets everything for a `Reset`; the storage stays.
    pub(crate) fn clear(&mut self) {
        self.pipeline = None;
        self.heaps = [None, None];
        self.compute_args.clear();
        self.graphics_args.clear();
        self.cursor = Cursor::default();
        self.host_heaps_set = false;
        self.bound_set = None;
        self.touched.clear();
        self.textures.clear();
        self.untouched = 0;
        self.signals = Signals::default();
        self.mappings = [0; MAX_LIST_MAPPINGS];
        self.sampler_tables.clear();
        self.vertex_views.clear();
        self.table_cursor = Cursor::default();
        self.vertex_table = None;
        self.draws_cursor = Cursor::default();
        self.buffers.clear();
        self.targets = DrawTargets::default();
        self.views.clear();
    }

    /// Whether the mapping whose placed buffer is at `placed` must be kept
    /// for this recording: true the first time (it is noted), false after;
    /// true every time once [`MAX_LIST_MAPPINGS`] are noted.
    pub(crate) fn keeps_mapping(&mut self, placed: usize) -> bool {
        debug_assert!(placed != 0, "a placed buffer has an address");
        if self.mappings.contains(&placed) {
            return false;
        }
        if let Some(free) = self.mappings.iter_mut().find(|m| **m == 0) {
            *free = placed;
        }
        true
    }

    /// Asks for `mirror`'s fence to reach `value` after the list; false
    /// when [`MAX_LIST_SIGNALS`] are asked for already.
    pub(crate) fn signal_after(&mut self, mirror: Arc<Mirror>, value: u64) -> bool {
        let Some(free) = self.signals.iter_mut().find(|s| s.is_none()) else {
            return false;
        };
        *free = Some((mirror, value));
        true
    }

    /// The fence signals asked for, taken for the list's submission.
    pub(crate) fn take_signals(&mut self) -> Signals {
        core::mem::take(&mut self.signals)
    }

    /// The host list has new state its next draw must set again: a new
    /// recording.
    pub(crate) fn new_recording(&mut self) {
        self.cursor = Cursor::default();
        self.host_heaps_set = false;
        self.bound_set = None;
        self.mappings = [0; MAX_LIST_MAPPINGS];
        self.buffers.clear();
        self.table_cursor = Cursor::default();
        self.vertex_table = None;
        self.draws_cursor = Cursor::default();
    }

    /// The pipeline the list set, or null.
    pub(crate) fn pipeline(&self) -> This {
        self.pipeline
            .as_ref()
            .map_or(core::ptr::null_mut(), Held::this)
    }

    /// Sets vertex buffer slots `start` on to `views`; the next draw that
    /// reads them writes a new table.
    pub(crate) fn set_vertex_views(&mut self, start: u32, views: &[VertexView]) {
        self.vertex_views.set(start, views);
        self.vertex_table = None;
    }

    /// Notes that the list uses buffer `key`, whose home is `home`: a
    /// copied home is copied in when the list is submitted; a section home
    /// needs nothing.
    pub(crate) fn touch_copied(&mut self, key: ResourceKey, home: &BufferHome) {
        if !home.is_zero_copy() {
            self.touch(key);
        }
    }

    /// Notes that the list uses resource `key`.
    pub(crate) fn touch(&mut self, key: ResourceKey) {
        if self.touched.contains(&key) {
            return;
        }
        if self.touched.len() < MAX_TOUCHED {
            self.touched.push(key);
        } else {
            self.untouched += 1;
        }
    }

    /// The resources the list uses, for its submission.
    pub(crate) fn touched(&self) -> &[ResourceKey] {
        &self.touched
    }

    /// How many resources were not recorded.
    pub(crate) fn untouched(&self) -> u32 {
        self.untouched
    }
}

/// `count` items at `items`, or none.
fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
    match usize::try_from(count) {
        Ok(n) if n > 0 && !items.is_null() => {
            // SAFETY: the title passes `count` items.
            unsafe { core::slice::from_raw_parts(items, n) }
        }
        _ => &[],
    }
}

/// Runs `record` on the host list of `this`, with no breadcrumb (state).
fn state(this: This, record: impl FnOnce(&Recording)) {
    guard((), || {
        with_recording(this, |recording, _| record(recording));
    });
}

/// `IASetPrimitiveTopology(topology)`: never a number the host does not
/// define, which stops the GPU ([`crate::xbox::topology`]).
extern "system" fn topology(this: This, topology: u32) {
    let host = crate::xbox::topology::host_topology(topology);
    // SAFETY: sets a topology the host defines on an open host list.
    state(this, |r| unsafe { r.list().IASetPrimitiveTopology(host) });
}

/// `RSSetViewports(count, viewports)`.
extern "system" fn viewports(this: This, count: u32, viewports: *const D3D12_VIEWPORT) {
    let viewports = items(viewports, count.min(16));
    // SAFETY: sets state on an open host list from the title's viewports.
    state(this, |r| unsafe { r.list().RSSetViewports(viewports) });
}

/// `RSSetScissorRects(count, rects)`.
extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
    let rects = items(rects, count.min(16));
    // SAFETY: sets state on an open host list from the title's rectangles.
    state(this, |r| unsafe { r.list().RSSetScissorRects(rects) });
}

/// `OMSetBlendFactor(factor)`.
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    // SAFETY: the title passes four floats or null.
    let factor = unsafe { factor.as_ref() }.copied();
    // SAFETY: sets state on an open host list.
    state(this, |r| unsafe {
        r.list().OMSetBlendFactor(factor.as_ref());
    });
}

/// `OMSetStencilRef(reference)`.
extern "system" fn stencil_ref(this: This, reference: u32) {
    // SAFETY: sets state on an open host list.
    state(this, |r| unsafe { r.list().OMSetStencilRef(reference) });
}

/// `SetPipelineState(pipeline)`.
extern "system" fn set_pipeline(this: This, pipeline: This) {
    guard((), || {
        with_recording(this, |_, draw| {
            draw.pipeline = (!pipeline.is_null()).then(|| Held::new(pipeline));
        });
    });
}

/// `SetDescriptorHeaps(count, heaps)`: views and samplers, in any order.
extern "system" fn set_heaps(this: This, count: u32, heaps: *const This) {
    let heaps = items(heaps, count.min(2));
    guard((), || {
        with_recording(this, |_, draw| {
            draw.heaps = [None, None];
            for (slot, &heap) in draw.heaps.iter_mut().zip(heaps) {
                *slot = (!heap.is_null()).then(|| Held::new(heap));
            }
        });
    });
}

/// Runs a draw or dispatch of `kind` with `record` when the list's
/// pipeline is ready; skips and counts it otherwise. Whether it was
/// recorded.
pub(crate) fn run(
    this: This,
    kind: CommandKind,
    values: DrawValues,
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) -> bool {
    run_on(this, kind, values, |list, _| record(list))
}

/// Whether a command of `kind` runs a pipeline of `set`: a dispatch a
/// compute pipeline, a mesh dispatch a mesh pipeline, any draw a graphics
/// pipeline.
fn runs(kind: CommandKind, set: StageSet) -> bool {
    match kind {
        CommandKind::Dispatch => set == StageSet::Compute,
        CommandKind::Mesh => set == StageSet::Mesh,
        _ => set == StageSet::Graphics,
    }
}

/// As [`run`], with `record` given the list's mesh interface too (for a
/// mesh dispatch, which is skipped where the list has none).
pub(crate) fn run_on(
    this: This,
    kind: CommandKind,
    values: DrawValues,
    record: impl FnOnce(&ID3D12GraphicsCommandList, Option<&ID3D12GraphicsCommandList6>),
) -> bool {
    guard(false, || {
        // SAFETY: called from list methods with the live list the title
        // passes.
        let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
        let outcome = with_recording(this, |recording, draw| {
            draw.views.clear();
            draw.views.groups = values.groups;
            let (outcome, build) = record_command(gpu, recording, draw, kind, values, record);
            if let Some(trace) = gpu.trace() {
                trace.command(kind, outcome, &draw.targets, &draw.views, build.as_ref());
            }
            outcome
        });
        let recorded = outcome == Some(Outcome::Recorded);
        if !recorded {
            skipped(this, kind);
        }
        recorded
    })
}

/// Records a command of `kind` on `recording` with `record` when the
/// list's pipeline is ready and binds: what became of it, and the
/// pipeline's build.
fn record_command(
    gpu: &Gpu,
    recording: &mut Recording,
    draw: &mut DrawState,
    kind: CommandKind,
    values: DrawValues,
    record: impl FnOnce(&ID3D12GraphicsCommandList, Option<&ID3D12GraphicsCommandList6>),
) -> (Outcome, Option<Arc<Build>>) {
    let pipeline = draw
        .pipeline
        .as_ref()
        .map_or(core::ptr::null_mut(), Held::this);
    if pipeline.is_null() {
        return (Outcome::NoPipeline, None);
    }
    let requested = crate::timing::PIPELINE_REQUEST.start();
    // SAFETY: the list holds the pipeline it set.
    let build = unsafe { pipeline::request(pipeline) };
    drop(requested);
    let build = match build {
        Ok(build) => build,
        Err(status) => {
            // SAFETY: the list holds the pipeline it set.
            let build = unsafe { pipeline::build_of(pipeline) };
            return (Outcome::of_status(status), Some(build));
        }
    };
    let Some(host) = build.host().filter(|_| runs(kind, build.stage_set())) else {
        return (Outcome::OtherKind, Some(build));
    };
    let mesh = (kind == CommandKind::Mesh).then(|| recording.mesh_list().cloned());
    if mesh == Some(None) {
        return (Outcome::NoMeshList, Some(build));
    }
    let mesh = mesh.flatten();
    draw.buffers.settle(recording.list());
    let bound = crate::timing::BIND.start();
    let binding = bind::bind(gpu, recording, draw, &build, values);
    drop(bound);
    if let Err(why) = binding {
        gpu.note_unbound(&why);
        return (Outcome::Unbound, Some(build));
    }
    recording.command(kind, build.hashes(), |list| {
        // SAFETY: binds a live host pipeline on an open host list.
        unsafe { list.SetPipelineState(host) };
        record(list, mesh.as_ref());
    });
    gpu.note_recorded(kind);
    (Outcome::Recorded, Some(build))
}

/// Counts a skipped command of `kind` on the device of list `this`.
pub(crate) fn skipped(this: This, kind: CommandKind) {
    // SAFETY: called from list methods with the live list the title passes.
    let list = unsafe { crate::xbox::list::body(this) };
    let gpu = list.device().gpu();
    if kind == CommandKind::Mesh {
        gpu.note_mesh_skipped();
    }
    gpu.note_skipped(list_hashes(this));
}

/// Counts a command of `kind` skipped for `outcome` before its pipeline
/// was asked for, and notes it for the present trace with what the list
/// has bound.
pub(crate) fn skipped_for(this: This, kind: CommandKind, outcome: Outcome) {
    // SAFETY: called from list methods with the live list the title passes.
    let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
    if let Some(trace) = gpu.trace() {
        with_recording(this, |_, draw| {
            let build = draw.pipeline.as_ref().map(|held| {
                // SAFETY: the list holds the pipeline it set.
                unsafe { pipeline::build_of(held.this()) }
            });
            draw.views.clear();
            trace.command(kind, outcome, &draw.targets, &draw.views, build.as_ref());
        });
    }
    skipped(this, kind);
}

/// The shader hashes of the pipeline list `this` has set.
fn list_hashes(this: This) -> ShaderHashes {
    with_recording(this, |_, draw| {
        let pipeline = draw
            .pipeline
            .as_ref()
            .map_or(core::ptr::null_mut(), Held::this);
        // SAFETY: the list holds the pipeline it set.
        unsafe { pipeline::hashes(pipeline) }
    })
    .unwrap_or_default()
}

/// `DrawInstanced(vertices, instances, first vertex, first instance)`.
extern "system" fn draw(
    this: This,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    // The host's vertex id of a non-indexed draw counts from 0, not from
    // the first vertex (D3D12's `SV_VertexID`, as the GPU gives it). A
    // program that adds the base vertex itself gets the first vertex.
    let values = DrawValues {
        vertex_base: 0,
        instance_base: first_instance,
        base_vertex: first,
        groups: [0; 3],
    };
    run(this, CommandKind::Draw, values, |list| {
        // SAFETY: a draw on an open host list with a pipeline bound.
        unsafe { list.DrawInstanced(vertices, instances, first, first_instance) };
    });
}

/// `DrawIndexedInstanced(indices, instances, first, base, first instance)`.
extern "system" fn draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    let values = DrawValues {
        vertex_base: base.cast_unsigned(),
        instance_base: first_instance,
        base_vertex: base.cast_unsigned(),
        groups: [0; 3],
    };
    run(this, CommandKind::DrawIndexed, values, |list| {
        // SAFETY: a draw on an open host list with a pipeline bound.
        unsafe { list.DrawIndexedInstanced(indices, instances, first, base, first_instance) };
    });
}

/// `Dispatch(x, y, z)`.
extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    let values = DrawValues {
        groups: [x, y, z],
        ..DrawValues::default()
    };
    run(this, CommandKind::Dispatch, values, |list| {
        // SAFETY: a dispatch on an open host list with a pipeline bound.
        unsafe { list.Dispatch(x, y, z) };
    });
}

/// The console's `DispatchX(x, y, z, flags)`.
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, _flags: u32) {
    dispatch(this, x, y, z);
}

/// The most groups a host mesh dispatch takes in one dimension.
pub(crate) const MAX_MESH_GROUPS: u32 = 65_535;

/// The most groups a host mesh dispatch takes in all.
pub(crate) const MAX_MESH_GROUPS_TOTAL: u64 = 1 << 22;

/// Whether the host dispatches `x` by `y` by `z` mesh groups: none past
/// [`MAX_MESH_GROUPS`] in a dimension or [`MAX_MESH_GROUPS_TOTAL`] in all,
/// which D3D12 leaves undefined.
pub(crate) fn mesh_groups_fit(x: u32, y: u32, z: u32) -> bool {
    let total = u64::from(x)
        .saturating_mul(u64::from(y))
        .saturating_mul(u64::from(z));
    x.max(y).max(z) <= MAX_MESH_GROUPS && total <= MAX_MESH_GROUPS_TOTAL
}

/// A mesh dispatch of more groups than the host takes was skipped.
static MESH_TOO_LARGE: RateLimited =
    RateLimited::new("a mesh dispatch of more groups than the host takes was skipped");

/// `DispatchMesh(x, y, z)` (0x408 in the newer layout, PC's method of
/// `ID3D12GraphicsCommandList6` at 0x3f8 two slots later, as the old
/// runtime found it): recorded on the host list's mesh interface. A
/// dispatch of no group is nothing; one of more groups than the host
/// takes is skipped (counted, logged).
extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    if x == 0 || y == 0 || z == 0 {
        return;
    }
    if !mesh_groups_fit(x, y, z) {
        if let Some(count) = MESH_TOO_LARGE.tick() {
            tracing::debug!(x, y, z, count, "{}", MESH_TOO_LARGE.message());
        }
        guard((), || {
            skipped_for(this, CommandKind::Mesh, Outcome::TooManyGroups);
        });
        return;
    }
    let values = DrawValues {
        groups: [x, y, z],
        ..DrawValues::default()
    };
    run_on(this, CommandKind::Mesh, values, |_, mesh| {
        if let Some(mesh) = mesh {
            // SAFETY: a mesh dispatch the host takes, on an open host
            // list with a mesh pipeline bound.
            unsafe { mesh.DispatchMesh(x, y, z) };
        }
    });
}

/// A mesh dispatch whose group count is in GPU memory was skipped.
static MESH_INDIRECT: RateLimited =
    RateLimited::new("a console mesh dispatch whose group count is in GPU memory was skipped");

/// The console's `DispatchMeshX(x, flags, indirect arguments, payload)`
/// (0x320 in the newer layout, as the old runtime found it): a direct one
/// is [`dispatch_mesh`] of `x` groups; one whose count the GPU reads
/// (`indirect` not 0) is skipped, counted.
extern "system" fn dispatch_mesh_x(this: This, x: u32, _flags: u64, indirect: u64, _payload: u64) {
    if indirect != 0 {
        if let Some(count) = MESH_INDIRECT.tick() {
            tracing::debug!(count, "{}", MESH_INDIRECT.message());
        }
        guard((), || {
            skipped_for(this, CommandKind::Mesh, Outcome::CountInMemory);
        });
        return;
    }
    dispatch_mesh(this, x, 1, 1);
}

/// A barrier as the title passes it: type, flags, then the type's fields.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: u64,
    second: u64,
    last: u64,
}

/// A host barrier of `kind` on every resource.
pub(crate) fn every_resource(kind: D3D12_RESOURCE_BARRIER_TYPE) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: kind,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: core::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: core::mem::ManuallyDrop::new(None),
            }),
        },
        ..Default::default()
    }
}

/// The console's pipeline syncs at the top and bottom of the pipe
/// `(flags, control, address, size)` (0x418, 0x420): they wait for
/// earlier work and flush caches, which an unordered access barrier on
/// every resource does on the host.
extern "system" fn pipe_sync(this: This, _flags: u32, _control: u32, _address: u64, _size: u64) {
    state(this, |r| {
        let host = [every_resource(D3D12_RESOURCE_BARRIER_TYPE_UAV)];
        // SAFETY: a barrier on every resource, on an open host list.
        unsafe { r.list().ResourceBarrier(&host) };
    });
}

/// `ResourceBarrier(count, barriers)`: returns the console's barrier
/// "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let barriers = items(barriers, count);
    let uav = barriers.iter().any(|b| b.kind == 2);
    let aliasing = barriers.iter().any(|b| b.kind == 1);
    state(this, |r| {
        let mut host = [
            every_resource(D3D12_RESOURCE_BARRIER_TYPE_UAV),
            every_resource(D3D12_RESOURCE_BARRIER_TYPE_ALIASING),
        ];
        let n = match (uav, aliasing) {
            (true, true) => 2,
            (true, false) => 1,
            (false, true) => {
                host.swap(0, 1);
                1
            }
            (false, false) => 0,
        };
        if n > 0 {
            // SAFETY: barriers on every resource, on an open host list.
            unsafe { r.list().ResourceBarrier(&host[..n]) };
        }
    });
    0
}

/// `CopyBufferRegion(dst, dst offset, src, src offset, bytes)`.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    bytes: u64,
) {
    copy_buffers(this, dst, dst_offset, src, src_offset, bytes);
}

/// Records the copy of `bytes` from buffer `src` at `src_offset` to
/// buffer `dst` at `dst_offset` on list `this`, between their homes;
/// nothing for a copy past either buffer (logged at `debug`).
pub(crate) fn copy_buffers(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    bytes: u64,
) {
    guard((), || {
        if dst.is_null() || src.is_null() || bytes == 0 {
            return;
        }
        // SAFETY: the title passes live resources of ours.
        let to = unsafe { resource::resource(dst) }.key();
        // SAFETY: as above.
        let from = unsafe { resource::resource(src) }.key();
        // SAFETY: as above.
        let list = unsafe { crate::xbox::list::body(this) };
        let gpu = list.device().gpu();
        let lists = crate::xbox::list::recording_lists(this);
        let (Some(to_host), Some(from_host)) =
            (gpu.use_buffer(to, lists), gpu.use_buffer(from, lists))
        else {
            return;
        };
        let fits = |home: &BufferHome, offset: u64| {
            offset
                .checked_add(bytes)
                .is_some_and(|end| end <= home.bytes())
        };
        if !fits(&to_host, dst_offset) || !fits(&from_host, src_offset) {
            tracing::debug!(bytes, "a buffer copy past its buffers was dropped");
            return;
        }
        with_recording(this, |recording, draw| {
            draw.touch_copied(to, &to_host);
            draw.touch_copied(from, &from_host);
            let (to, from) = (
                to_host.place(dst_offset, bytes),
                from_host.place(src_offset, bytes),
            );
            let afters = copy_states(recording.list(), draw, to.resource, from.resource);
            recording.command(CommandKind::Copy, ShaderHashes::default(), |l| {
                // SAFETY: a copy between live host buffers, inside both
                // title buffers (checked above), each range where its
                // home holds it.
                unsafe {
                    l.CopyBufferRegion(to.resource, to.offset, from.resource, from.offset, bytes);
                }
            });
            for after in afters {
                after.record(recording.list());
            }
        });
    });
}

/// Puts buffer `to` in the copy destination state and `from` in the
/// copy source state for a copy on `list` (`crate::xbox::buffer_states`);
/// one resource holding both ends is put in the destination state alone,
/// the state its promotion by the copy would take. What each needs after
/// the copy is returned.
pub(crate) fn copy_states(
    list: &ID3D12GraphicsCommandList,
    draw: &mut DrawState,
    to: &ID3D12Resource,
    from: &ID3D12Resource,
) -> [AfterUse; 2] {
    let written = draw
        .buffers
        .require(list, to, D3D12_RESOURCE_STATE_COPY_DEST);
    if to.as_raw() == from.as_raw() {
        return [written, AfterUse::none()];
    }
    let read = draw
        .buffers
        .require(list, from, D3D12_RESOURCE_STATE_COPY_SOURCE);
    [written, read]
}

/// Fills `table` with the list methods of this module (newer layout).
pub(crate) const fn fill(table: &mut [*const (); crate::xbox::object::TABLE_SLOTS]) {
    table[12] = draw as *const (); // 0x60
    table[13] = draw_indexed as *const (); // 0x68
    table[14] = dispatch as *const (); // 0x70
    table[15] = copy_buffer_region as *const (); // 0x78
    table[20] = topology as *const (); // 0xa0
    table[21] = viewports as *const (); // 0xa8
    table[22] = scissors as *const (); // 0xb0
    table[23] = blend_factor as *const (); // 0xb8
    table[24] = stencil_ref as *const (); // 0xc0
    table[25] = set_pipeline as *const (); // 0xc8
    table[26] = barrier as *const (); // 0xd0
    table[32] = set_heaps as *const (); // 0x100
    table[80] = dispatch_x as *const (); // 0x280 (0x270 + 2 slots)
    table[100] = dispatch_mesh_x as *const (); // 0x320 (0x310 + 2 slots)
    table[129] = dispatch_mesh as *const (); // 0x408 (0x3f8 + 2 slots)
    table[131] = pipe_sync as *const (); // 0x418 top of pipe (0x408 + 2)
    table[132] = pipe_sync as *const (); // 0x420 bottom of pipe (0x410 + 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_dispatches_fit_the_hosts_limits_per_dimension_and_in_all() {
        assert!(mesh_groups_fit(1, 1, 1));
        assert!(mesh_groups_fit(MAX_MESH_GROUPS, 64, 1));
        assert!(!mesh_groups_fit(MAX_MESH_GROUPS + 1, 1, 1));
        assert!(!mesh_groups_fit(1, 1, MAX_MESH_GROUPS + 1));
        assert!(
            !mesh_groups_fit(MAX_MESH_GROUPS, MAX_MESH_GROUPS, 1),
            "in all"
        );
        assert!(!mesh_groups_fit(u32::MAX, u32::MAX, u32::MAX));
    }

    #[test]
    fn commands_run_only_pipelines_of_their_kind() {
        assert!(runs(CommandKind::Mesh, StageSet::Mesh));
        assert!(!runs(CommandKind::Mesh, StageSet::Graphics));
        assert!(!runs(CommandKind::Draw, StageSet::Mesh));
        assert!(!runs(CommandKind::DrawIndexed, StageSet::Compute));
        assert!(runs(CommandKind::Dispatch, StageSet::Compute));
        assert!(!runs(CommandKind::Dispatch, StageSet::Mesh));
    }

    #[test]
    fn a_recording_keeps_each_mapping_once_until_its_notes_are_full() {
        let mut draw = DrawState::new();
        assert!(draw.keeps_mapping(0x1000), "first use");
        assert!(!draw.keeps_mapping(0x1000), "kept already");
        for placed in 1..MAX_LIST_MAPPINGS {
            assert!(draw.keeps_mapping(0x1000 + placed * 0x100));
        }
        let past = 0x9000;
        assert!(draw.keeps_mapping(past), "past the notes");
        assert!(draw.keeps_mapping(past), "and again: it is not noted");
        draw.new_recording();
        assert!(draw.keeps_mapping(0x1000), "a new recording keeps it again");
        draw.clear();
        assert!(draw.keeps_mapping(0x1000), "and so does a reset list");
    }
}
