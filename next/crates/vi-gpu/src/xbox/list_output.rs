//! What a list draws from and into: index and vertex buffers, render
//! targets and depth, and clears.
//!
//! **The console's contract.** PC's methods at PC's slots (both layouts):
//! `IASetIndexBuffer(view)` 0x178, the view `{address, size, format}`;
//! `IASetVertexBuffers(start, count, views)` 0x180, each `{address, size,
//! stride}`; `OMSetRenderTargets(count, handles, one_range, depth)` 0x190,
//! the handles title addresses of target view slots (with `one_range`,
//! handle `i` is the first plus 128 × `i`); `ClearDepthStencilView(handle,
//! flags, depth, stencil, count, rects)` 0x198 and
//! `ClearRenderTargetView(handle, colour, count, rects)` 0x1a0 (as the old
//! runtime found them, `crates/pvi-gpu/src/list.rs` and `draw.rs`).
//!
//! **What we do.** Buffer addresses are title GPU addresses: each is found
//! in the resource table and becomes its home's host address (a copied
//! home is copied in at submission). The console reads any address, and
//! the title draws from memory no resource of its holds (its menus' vertex
//! and index data lie in a heap's memory beside its buffers): such an
//! address becomes one in the mapping a title buffer has opened as a heap
//! around it, whose placed buffer the recording keeps. Target handles name the title's
//! target records, whose textures are moved to the target state in the
//! list (`crate::xbox::textures`) and viewed through the ring of host
//! target views (`crate::xbox::targets`); a target the GPU draws into is
//! from then on newer than its title memory. A buffer or target that is
//! not found is left out, logged once a second. The vertex buffers' title
//! views are kept too, for the vertex buffer tables of programs that
//! fetch their own vertices (`crate::binding::vertex_table`).

use vi_core::RateLimited;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CLEAR_FLAGS, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_INDEX_BUFFER_VIEW,
    D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATES,
    D3D12_VERTEX_BUFFER_VIEW,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::binding::vertex_table::{MAX_VERTEX_BUFFERS, VertexView as TitleVertexView};
use crate::breadcrumbs::{CommandKind, ShaderHashes};
use crate::submit::Recording;
use crate::xbox::gpu::Gpu;
use crate::xbox::list::{self, with_recording};
use crate::xbox::list_commands::DrawState;
use crate::xbox::object::{TABLE_SLOTS, This, guard};
use crate::xbox::present_trace::{DrawTargets, Tex};
use crate::xbox::targets::{self, Target};

/// The most render targets.
const MAX_TARGETS: usize = 8;

/// The bytes between target view slots.
const TARGET_STRIDE: u64 = 128;

/// A buffer or target the title named was not found.
static NOT_FOUND: RateLimited =
    RateLimited::new("a draw input or target names memory no resource of ours holds; left out");

fn not_found(what: &'static str, address: u64) {
    if let Some(count) = NOT_FOUND.tick() {
        tracing::debug!(what, address, count, "{}", NOT_FOUND.message());
    }
}

/// An index buffer view as the title passes it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// A vertex buffer view as the title passes it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

/// The device's host state, for the list at `this`.
fn gpu_of<'a>(this: This) -> &'a Gpu {
    // SAFETY: called from list methods with the live list the title passes.
    unsafe { list::body(this) }.device().gpu()
}

/// The host GPU address of title GPU address `address`, `bytes` long, for
/// `recording` to read: in the title buffer that holds it (a copied home
/// noted for submission), else in the open mapping that holds it
/// ([`mapped_address`]).
fn host_address(
    gpu: &Gpu,
    recording: &Recording,
    draw: &mut DrawState,
    address: u64,
    bytes: u64,
) -> Option<u64> {
    // The table's lock is let go of before the buffer's home is taken.
    let found = gpu.resources().at_address(address);
    let in_buffer = found.and_then(|(key, offset)| {
        let home = gpu.use_buffer(key, recording.stamp().lists)?;
        if offset.checked_add(bytes)? > home.bytes() {
            return None;
        }
        draw.touch_copied(key, &home);
        Some(home.place(offset, bytes).gpu)
    });
    in_buffer.or_else(|| mapped_address(gpu, recording, draw, address, bytes))
}

/// The host GPU address of title memory no title buffer holds, in a
/// mapping a title buffer has opened as a heap
/// (`crate::xbox::gpu::Gpu::mapped_memory`); the mapping's placed buffer
/// is kept for `recording` once.
fn mapped_address(
    gpu: &Gpu,
    recording: &Recording,
    draw: &mut DrawState,
    address: u64,
    bytes: u64,
) -> Option<u64> {
    let stamp = recording.stamp();
    let (at, placed) = gpu.mapped_memory(address, bytes.max(1))?;
    if draw.keeps_mapping(placed.as_raw().addr()) {
        gpu.keep(stamp, placed);
    }
    Some(at)
}

/// `IASetIndexBuffer(view)`.
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    guard((), || {
        // SAFETY: the title passes a view or null.
        let view = unsafe { view.as_ref() }.copied();
        let gpu = gpu_of(this);
        with_recording(this, |recording, draw| {
            let host = view.and_then(|v| {
                let at = host_address(gpu, recording, draw, v.address, u64::from(v.size));
                if at.is_none() {
                    not_found("index buffer", v.address);
                }
                at.map(|a| D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: a,
                    SizeInBytes: v.size,
                    Format: DXGI_FORMAT(v.format.cast_signed()),
                })
            });
            // SAFETY: an index buffer view of a live buffer, or none.
            unsafe {
                recording
                    .list()
                    .IASetIndexBuffer(host.as_ref().map(|h| &raw const *h));
            }
        });
    });
}

/// `IASetVertexBuffers(start, count, views)`.
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    guard((), || {
        let n = usize::try_from(count).unwrap_or(0).min(MAX_VERTEX_BUFFERS);
        let views: &[VertexView] = if views.is_null() || n == 0 {
            &[]
        } else {
            // SAFETY: the title passes `count` views.
            unsafe { core::slice::from_raw_parts(views, n) }
        };
        let gpu = gpu_of(this);
        with_recording(this, |recording, draw| {
            let mut title = [TitleVertexView::default(); MAX_VERTEX_BUFFERS];
            for (to, from) in title.iter_mut().zip(views) {
                *to = TitleVertexView {
                    address: from.address,
                    size: from.size,
                    stride: from.stride,
                };
            }
            draw.set_vertex_views(start, &title[..n]);
            let mut host = [D3D12_VERTEX_BUFFER_VIEW::default(); MAX_VERTEX_BUFFERS];
            for (to, from) in host.iter_mut().zip(views) {
                let at = host_address(gpu, recording, draw, from.address, u64::from(from.size));
                if at.is_none() && from.address != 0 {
                    not_found("vertex buffer", from.address);
                }
                *to = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: at.unwrap_or(0),
                    SizeInBytes: if at.is_some() { from.size } else { 0 },
                    StrideInBytes: from.stride,
                };
            }
            // SAFETY: views of live buffers (or empty ones), from the
            // title's first slot.
            unsafe { recording.list().IASetVertexBuffers(start, Some(&host[..n])) };
        });
    });
}

/// Moves `target` to `state` in the list and writes its host view.
fn target_view(
    gpu: &Gpu,
    recording: &Recording,
    draw: &mut DrawState,
    target: &Target,
    state: D3D12_RESOURCE_STATES,
) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    let moved = draw.textures.require(
        gpu,
        recording.list(),
        recording.stamp(),
        &target.texture,
        state,
    );
    if let Err(error) = moved {
        gpu.note_unmade(&error);
        return None;
    }
    target.texture.mark_gpu_written();
    Some(targets::write(gpu, target))
}

/// The target at title view `handle`, logged when none.
fn named(gpu: &Gpu, handle: u64) -> Option<Target> {
    let target = targets::resolve(gpu, handle);
    if target.is_none() && handle != 0 {
        not_found("render target", handle);
        if let Some(trace) = gpu.trace() {
            trace.unresolved_target();
        }
    }
    target
}

/// `OMSetRenderTargets(count, handles, one_range, depth)`.
extern "system" fn render_targets(
    this: This,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) {
    guard((), || {
        let n = usize::try_from(count).unwrap_or(0).min(MAX_TARGETS);
        let handle = |i: usize| -> u64 {
            if handles.is_null() {
                return 0;
            }
            if one_range != 0 {
                // SAFETY: the title passes the first handle.
                return unsafe { handles.read() } + TARGET_STRIDE * i as u64;
            }
            // SAFETY: the title passes `count` handles.
            unsafe { handles.wrapping_add(i).read() }
        };
        // SAFETY: the title passes a depth handle or null.
        let depth = unsafe { depth.as_ref() }.copied();
        let gpu = gpu_of(this);
        with_recording(this, |recording, draw| {
            let mut host = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); MAX_TARGETS];
            let mut bound = 0;
            draw.targets = DrawTargets::default();
            for i in 0..n {
                let state = D3D12_RESOURCE_STATE_RENDER_TARGET;
                let target = named(gpu, handle(i)).filter(|t| !t.depth);
                let view = target
                    .as_ref()
                    .and_then(|t| target_view(gpu, recording, draw, t, state));
                if let (Some(view), Some(target)) = (view, target) {
                    host[bound] = view;
                    draw.targets.colour[bound] = Tex::of(&target.texture);
                    bound += 1;
                }
            }
            let state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
            let depth_target = depth.and_then(|h| named(gpu, h)).filter(|t| t.depth);
            let depth_view = depth_target
                .as_ref()
                .and_then(|t| target_view(gpu, recording, draw, t, state));
            if let (Some(_), Some(target)) = (depth_view, depth_target) {
                draw.targets.depth = Tex::of(&target.texture);
            }
            let count = u32::try_from(bound).unwrap_or(0);
            // SAFETY: views just written into our rings, read now.
            unsafe {
                recording.list().OMSetRenderTargets(
                    count,
                    Some(host.as_ptr()),
                    false,
                    depth_view.as_ref().map(|d| &raw const *d),
                );
            }
        });
    });
}

/// `count` rectangles at `rects`, or none.
fn rects<'a>(count: u32, rects: *const RECT) -> &'a [RECT] {
    let n = usize::try_from(count).unwrap_or(0).min(64);
    if rects.is_null() || n == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` rectangles.
    unsafe { core::slice::from_raw_parts(rects, n) }
}

/// `ClearRenderTargetView(handle, colour, count, rects)`.
extern "system" fn clear_target(
    this: This,
    handle: u64,
    colour: *const [f32; 4],
    count: u32,
    areas: *const RECT,
) {
    guard((), || {
        // SAFETY: the title passes four floats or null.
        let colour = unsafe { colour.as_ref() }.copied().unwrap_or_default();
        let areas = rects(count, areas);
        let gpu = gpu_of(this);
        with_recording(this, |recording, draw| {
            let state = D3D12_RESOURCE_STATE_RENDER_TARGET;
            let Some(target) = named(gpu, handle).filter(|t| !t.depth) else {
                return;
            };
            let Some(view) = target_view(gpu, recording, draw, &target, state) else {
                return;
            };
            let none = ShaderHashes::default();
            recording.command(CommandKind::Other, none, |list| {
                // SAFETY: clears a view just written, of a texture in the
                // target state.
                unsafe { list.ClearRenderTargetView(view, &colour, Some(areas)) };
            });
            if let Some(trace) = gpu.trace() {
                trace.clear(Tex::of(&target.texture));
            }
        });
    });
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`.
extern "system" fn clear_depth(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    areas: *const RECT,
) {
    guard((), || {
        let areas = rects(count, areas);
        let gpu = gpu_of(this);
        with_recording(this, |recording, draw| {
            let state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
            let Some(target) = named(gpu, handle).filter(|t| t.depth) else {
                return;
            };
            let Some(view) = target_view(gpu, recording, draw, &target, state) else {
                return;
            };
            if let Some(trace) = gpu.trace() {
                trace.clear(Tex::of(&target.texture));
            }
            let flags = D3D12_CLEAR_FLAGS((flags & 3).cast_signed());
            let none = ShaderHashes::default();
            recording.command(CommandKind::Other, none, |list| {
                // SAFETY: clears a view just written, of a texture in the
                // depth-write state.
                unsafe { list.ClearDepthStencilView(view, flags, depth, stencil, Some(areas)) };
            });
        });
    });
}

/// Fills `table` with this module's methods (both layouts).
pub(crate) const fn fill(table: &mut [*const (); TABLE_SLOTS]) {
    table[47] = index_buffer as *const (); // 0x178
    table[48] = vertex_buffers as *const (); // 0x180
    table[50] = render_targets as *const (); // 0x190
    table[51] = clear_depth as *const (); // 0x198
    table[52] = clear_target as *const (); // 0x1a0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xbox::layout::KIB_64;
    use crate::xbox::object::S_OK;
    use crate::xbox::resource::tests::{heap_of_two_pages, place};
    use crate::xbox::testing::{device, method, release, serial};

    type Address = extern "system" fn(This) -> u64;

    /// A draw's input in a title buffer reaches its home; one beside it,
    /// in memory no buffer holds, reaches the mapping the buffer opened,
    /// at the same distance.
    #[test]
    fn inputs_in_and_beside_title_buffers_get_host_addresses() {
        let _serial = serial();
        let Some(device) = device() else {
            return;
        };
        let heap = heap_of_two_pages(device);
        let (made, buffer) = place(device, heap, 0);
        assert_eq!(made, S_OK);
        let first = method::<Address>(buffer, 0x58)(buffer);
        let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
        let gpu = gpu_of(list);
        let (inside, beside) = with_recording(list, |recording, draw| {
            (
                host_address(gpu, recording, draw, first + 16, 64),
                host_address(gpu, recording, draw, first + KIB_64 + 16, 64),
            )
        })
        .expect("an open list records");
        let inside = inside.expect("in the buffer");
        let beside = beside.expect("beside it");
        assert_eq!(beside - inside, KIB_64, "the title's layout");
        let past = with_recording(list, |r, d| host_address(gpu, r, d, first + 2 * KIB_64, 64));
        assert_eq!(past, Some(None), "past the mapping");
        for object in [list, allocator, queue, fence, buffer, heap] {
            release(object, 1);
        }
        release(device, 1);
    }
}
