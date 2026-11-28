//! The commands of D3D12.X command lists, recorded into host lists as the
//! title calls them.
//!
//! **The console's contract.** The list methods are PC's
//! `ID3D12GraphicsCommandList` in PC order up to the clears (0x1a0), then
//! the console's; Grand Theft Auto VI's newer layout inserts two methods
//! before `ExecuteIndirect`, so everything from 0x1d8 on is two slots
//! later (as the old runtime found it, `crates/pvi-gpu/src/list.rs`).
//!
//! **What we do.** State the host takes as it is (topology, viewports,
//! scissors, blend factor, stencil reference) goes straight to the host
//! list. A draw or dispatch runs only when its pipeline has a host
//! pipeline ([`crate::xbox::pipeline::request`]); otherwise it is skipped
//! and counted, never waited for. A command that runs is recorded between
//! breadcrumbs that carry its pipeline's shader hashes. Unordered access
//! and aliasing barriers become host barriers on every resource; buffer
//! transitions need none (host buffers stay in the common state and are
//! promoted on use). A buffer copy copies between the buffers' host homes,
//! and every buffer a list uses is copied in from title memory when the
//! list is submitted ([`DrawState::touch`]).
//!
//! **Not done yet.** Binding the title's root arguments and descriptor
//! tables to translated programs (it needs the translator's binding
//! plan), texture transitions and host textures, render targets, clears,
//! indirect execution and the rest of the console's methods: they log
//! once, as every unwritten slot does.

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_TYPE,
    D3D12_RESOURCE_BARRIER_TYPE_ALIASING, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_UAV_BARRIER, D3D12_VIEWPORT, ID3D12GraphicsCommandList,
};

use crate::breadcrumbs::{CommandKind, ShaderHashes};
use crate::buffer::BufferHome;
use crate::submit::Recording;
use crate::xbox::list::with_recording;
use crate::xbox::object::{Held, This, guard};
use crate::xbox::pipeline;
use crate::xbox::resource;
use crate::xbox::resources::ResourceKey;

/// The most distinct resources one list uses before more are not copied
/// in (logged).
pub(crate) const MAX_TOUCHED: usize = 4_096;

/// What a list has set that later commands use.
#[derive(Debug, Default)]
pub(crate) struct DrawState {
    /// The pipeline set, held while the list may use it.
    pipeline: Option<Held>,
    /// The descriptor heaps set (views, samplers).
    heaps: [Option<Held>; 2],
    /// The resources the list uses, each once.
    touched: Vec<ResourceKey>,
    /// Resources not recorded: `touched` was full.
    untouched: u32,
}

impl DrawState {
    /// A state with room for [`MAX_TOUCHED`] resources.
    pub(crate) fn new() -> Self {
        Self {
            touched: Vec::with_capacity(MAX_TOUCHED),
            ..Self::default()
        }
    }

    /// Forgets everything for a `Reset`; the storage stays.
    pub(crate) fn clear(&mut self) {
        self.pipeline = None;
        self.heaps = [None, None];
        self.touched.clear();
        self.untouched = 0;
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

/// `IASetPrimitiveTopology(topology)`.
extern "system" fn topology(this: This, topology: u32) {
    // SAFETY: sets state on an open host list.
    state(this, |r| unsafe {
        r.list()
            .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(topology.cast_signed()));
    });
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
/// pipeline is ready; skips and counts it otherwise.
fn run(this: This, kind: CommandKind, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    guard((), || {
        let ran = with_recording(this, |recording, draw| {
            let pipeline = draw
                .pipeline
                .as_ref()
                .map_or(core::ptr::null_mut(), Held::this);
            // SAFETY: the list holds the pipeline it set.
            let ready = unsafe { pipeline::request(pipeline) };
            let Ok((host, root, hashes)) = ready else {
                return false;
            };
            let compute = kind == CommandKind::Dispatch;
            recording.command(kind, hashes, |list| {
                // SAFETY: binds a live host pipeline on an open host list.
                unsafe { list.SetPipelineState(&host) };
                if compute {
                    // SAFETY: binds its live root signature.
                    unsafe { list.SetComputeRootSignature(&root) };
                } else {
                    // SAFETY: as above.
                    unsafe { list.SetGraphicsRootSignature(&root) };
                }
                record(list);
            });
            true
        });
        if ran != Some(true) {
            skipped(this);
        }
    });
}

/// Counts a skipped draw or dispatch on the device of list `this`.
fn skipped(this: This) {
    // SAFETY: called from list methods with the live list the title passes.
    let list = unsafe { crate::xbox::list::body(this) };
    list.device().gpu().note_skipped(list_hashes(this));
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
    run(this, CommandKind::Draw, |list| {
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
    run(this, CommandKind::DrawIndexed, |list| {
        // SAFETY: a draw on an open host list with a pipeline bound.
        unsafe { list.DrawIndexedInstanced(indices, instances, first, base, first_instance) };
    });
}

/// `Dispatch(x, y, z)`.
extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    run(this, CommandKind::Dispatch, |list| {
        // SAFETY: a dispatch on an open host list with a pipeline bound.
        unsafe { list.Dispatch(x, y, z) };
    });
}

/// The console's `DispatchX(x, y, z, flags)`.
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, _flags: u32) {
    dispatch(this, x, y, z);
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
fn every_resource(kind: D3D12_RESOURCE_BARRIER_TYPE) -> D3D12_RESOURCE_BARRIER {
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
        let (Some(to_host), Some(from_host)) = (gpu.buffer(to), gpu.buffer(from)) else {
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
            recording.command(CommandKind::Copy, ShaderHashes::default(), |l| {
                // SAFETY: a copy between live host buffers, inside both
                // title buffers (checked above).
                unsafe {
                    l.CopyBufferRegion(
                        to_host.resource(),
                        to_host.offset() + dst_offset,
                        from_host.resource(),
                        from_host.offset() + src_offset,
                        bytes,
                    );
                }
            });
        });
    });
}

/// Root signatures are the translator's: the title's are kept by the
/// pipeline objects, not bound.
extern "system" fn set_root_signature(_this: This, _root: This) {}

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
    table[33] = set_root_signature as *const (); // 0x108 compute
    table[34] = set_root_signature as *const (); // 0x110 graphics
    table[80] = dispatch_x as *const (); // 0x280 (0x270 + 2 slots)
}
