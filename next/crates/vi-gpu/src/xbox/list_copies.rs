//! Texture copies on a list: `CopyTextureRegion` (0x80), `CopyResource`
//! (0x88) and the console's `CopyTextureRegionX` (0x2a8) and
//! `CopyResourceX` (0x2b0), which add flags.
//!
//! **The console's contract.** As on PC: a copy location is a resource
//! and either a subresource index (type 0, a texture) or a placed
//! footprint (type 1, linear rows in a buffer: offset, format, width,
//! height, depth, row pitch); `CopyResource` copies a whole resource to
//! one of the same shape. The console's own methods take the same
//! arguments and then flags (at the newer layout's slots, as the old
//! runtime found them, `crates/pvi-gpu/src/list.rs`).
//!
//! **What we do.** Between host homes: a texture is its host texture
//! (moved to the copy state by the list's own state table, uploaded first
//! when its memory changed, and marked written by the GPU when it is the
//! destination); a buffer is its home, at the buffer's offset in it. A
//! buffer whose home is a copy is copied in for the list as any buffer a
//! list reads; a copy into one is dropped (its writes would not reach the
//! title's memory). Copies D3D12 refuses, which remove the device, are
//! dropped and counted instead: a footprint not aligned as D3D12 asks
//! (offsets to 512 bytes, rows to 256), past its buffer, in another
//! format family than its texture (or of a texture held wider), a
//! subresource the texture lacks, two buffers, or a whole-texture copy
//! between textures of other shapes or typeless format groups (their
//! uses may differ: a render target is copied to a texture written
//! through views, an sRGB texture held typeless to a UNORM one).
//!
//! The console's memory copy (0x1f0) copies between the homes of the
//! title buffers holding both ranges; its driver hint (0x328) does
//! nothing.
//!
//! **Unknown.** The flags; they are ignored.

use std::sync::Arc;

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BOX, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::breadcrumbs::{CommandKind, ShaderHashes};
use crate::buffer::BufferHome;
use crate::submit::Recording;
use crate::texture::HostTexture;
use crate::xbox::buffer_states::AfterUse;
use crate::xbox::formats;
use crate::xbox::gpu::Gpu;
use crate::xbox::list::with_recording;
use crate::xbox::list_commands::{DrawState, copy_states};
use crate::xbox::object::{This, guard};
use crate::xbox::present_trace::{Outcome, Tex};
use crate::xbox::resource;
use crate::xbox::resources::ResourceKey;

/// D3D12's alignment of a placed footprint's offset.
const PLACEMENT_ALIGNMENT: u64 = 512;
/// D3D12's alignment of a placed footprint's row pitch.
const PITCH_ALIGNMENT: u32 = 256;
/// A placed footprint, as the title's copy location holds it.
const FOOTPRINT: u32 = 1;

/// A copy D3D12 would refuse was dropped.
static DROPPED: RateLimited = RateLimited::new("a texture copy the host refuses was dropped");

/// A copy location as the title passes it, laid out as the host's: a
/// resource, its type, then a subresource index or a placed footprint.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}

const _: () = assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());

/// One end of a copy, on the host.
#[derive(Clone)]
enum End {
    /// A host texture and one of its subresources.
    Texture(Arc<HostTexture>, u32),
    /// A buffer's home, the title buffer's key, and the footprint, its
    /// offset in the home's resource.
    Buffer(BufferHome, ResourceKey, D3D12_PLACED_SUBRESOURCE_FOOTPRINT),
}

/// Why a copy was dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dropped {
    /// A resource that is not live, or has no home.
    NoHome,
    /// A subresource the texture lacks.
    Subresource,
    /// A footprint D3D12 refuses: misaligned or past its buffer.
    Footprint,
    /// A footprint of a format the texture does not take.
    Format,
    /// Two buffers, or a texture copied into a buffer with a copied home.
    Kinds,
}

/// Logs a dropped copy.
fn drop_copy(why: Dropped) {
    if let Some(count) = DROPPED.tick() {
        tracing::warn!(?why, count, "{}", DROPPED.message());
    }
}

/// The present trace's name for title resource `this`: its texture's,
/// none for a buffer.
fn tex_of(gpu: &Gpu, this: This) -> Tex {
    if this.is_null() {
        return Tex::default();
    }
    // SAFETY: the title passes live resources of ours.
    let key = unsafe { resource::resource(this) }.key();
    let texture = gpu.resources().texture(key);
    texture.map_or_else(Tex::default, |t| Tex::of(&t))
}

/// The present trace's name for `end`.
fn end_tex(end: &End) -> Tex {
    match end {
        End::Texture(texture, _) => Tex::of(texture),
        End::Buffer(..) => Tex::default(),
    }
}

/// Notes a copy from `from` to `to` for the present trace, when it is on.
fn trace_copy(gpu: &Gpu, to: Tex, from: Tex, outcome: Outcome) {
    if let Some(trace) = gpu.trace() {
        trace.copy(to, from, outcome);
    }
}

/// Whether placed `footprint` is one D3D12 takes in a buffer of `bytes`.
pub(crate) fn footprint_fits(footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, bytes: u64) -> bool {
    let rows = &footprint.Footprint;
    let rows_bytes = u64::from(rows.RowPitch)
        .checked_mul(u64::from(rows.Height.max(1)))
        .and_then(|b| b.checked_mul(u64::from(rows.Depth.max(1))));
    let end = rows_bytes.and_then(|b| footprint.Offset.checked_add(b));
    footprint.Offset.is_multiple_of(PLACEMENT_ALIGNMENT)
        && rows.RowPitch.is_multiple_of(PITCH_ALIGNMENT)
        && rows.RowPitch > 0
        && end.is_some_and(|end| end <= bytes)
}

/// Whether a footprint of `format` can be copied to or from a host
/// texture of `texture`'s formats: the same format, or one its views take
/// (a typeless texture's).
pub(crate) fn format_matches(format: u32, resource: u32, read: u32, write: u32) -> bool {
    let host = formats::host_format(format);
    host == resource || host == read || host == write
}

/// The host end of title copy location `at`.
fn end(gpu: &Gpu, at: &CopyLocation) -> Result<End, Dropped> {
    if at.resource.is_null() {
        return Err(Dropped::NoHome);
    }
    // SAFETY: the title passes live resources of ours.
    let key = unsafe { resource::resource(at.resource) }.key();
    if at.kind != FOOTPRINT {
        // A subresource index lies where the footprint's offset begins.
        let index = u32::try_from(at.footprint.Offset & 0xFFFF_FFFF).unwrap_or(u32::MAX);
        let texture = gpu.resources().texture(key).ok_or(Dropped::NoHome)?;
        let desc = texture.desc();
        let count = u32::from(desc.MipLevels.max(1)) * u32::from(desc.DepthOrArraySize.max(1));
        return if index < count {
            Ok(End::Texture(texture, index))
        } else {
            Err(Dropped::Subresource)
        };
    }
    let home = gpu.resources().buffer(key).ok_or(Dropped::NoHome)?;
    if !footprint_fits(&at.footprint, home.bytes()) {
        return Err(Dropped::Footprint);
    }
    let mut footprint = at.footprint;
    footprint.Offset += home.offset();
    let format = u32::try_from(footprint.Footprint.Format.0).unwrap_or(0);
    footprint.Footprint.Format = DXGI_FORMAT(formats::host_format(format).cast_signed());
    Ok(End::Buffer(home, key, footprint))
}

/// The host copy location of `end`, holding a reference to its resource.
fn location(end: &End) -> D3D12_TEXTURE_COPY_LOCATION {
    match end {
        End::Texture(texture, index) => D3D12_TEXTURE_COPY_LOCATION {
            pResource: core::mem::ManuallyDrop::new(Some(texture.resource().clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: *index,
            },
        },
        End::Buffer(home, _, footprint) => D3D12_TEXTURE_COPY_LOCATION {
            pResource: core::mem::ManuallyDrop::new(Some(home.resource().clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        },
    }
}

/// Whether a copy from `from` to `to` is one the host takes.
fn check(to: &End, from: &End) -> Result<(), Dropped> {
    match (to, from) {
        (End::Buffer(..), End::Buffer(..)) => Err(Dropped::Kinds),
        (End::Buffer(home, ..), End::Texture(..)) if !home.is_zero_copy() => Err(Dropped::Kinds),
        (End::Texture(texture, _), End::Buffer(_, _, footprint))
        | (End::Buffer(_, _, footprint), End::Texture(texture, _)) => {
            texture_takes(texture, footprint)
        }
        _ => Ok(()),
    }
}

/// Whether `texture` takes rows of `footprint`'s format: not held wider,
/// and of one of its formats.
fn texture_takes(
    texture: &HostTexture,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> Result<(), Dropped> {
    let format = u32::try_from(footprint.Footprint.Format.0).unwrap_or(0);
    let resource = u32::try_from(texture.desc().Format.0).unwrap_or(0);
    let matches = format_matches(
        format,
        resource,
        texture.read_format(),
        texture.write_format(),
    );
    if texture.is_wider() || !matches {
        return Err(Dropped::Format);
    }
    Ok(())
}

/// Moves `end`'s texture to `state` in the list, or notes its buffer as
/// used and puts it in `state` (`crate::xbox::buffer_states`): what the
/// buffer needs after the copy; `None` when the texture cannot be moved
/// (counted).
fn prepare(
    gpu: &Gpu,
    recording: &Recording,
    draw: &mut DrawState,
    end: &End,
    state: D3D12_RESOURCE_STATES,
) -> Option<AfterUse> {
    match end {
        End::Texture(texture, _) => {
            let moved =
                draw.textures
                    .require(gpu, recording.list(), recording.stamp(), texture, state);
            if let Err(error) = moved {
                gpu.note_unmade(&error);
                return None;
            }
            Some(AfterUse::none())
        }
        End::Buffer(home, key, _) => {
            draw.touch_copied(*key, home);
            Some(
                draw.buffers
                    .require(recording.list(), home.resource(), state),
            )
        }
    }
}

/// Records the copy of `source_box` of `from` to `to` at `(x, y, z)`.
fn record_copy(this: This, to: &End, at: [u32; 3], from: &End, source_box: Option<D3D12_BOX>) {
    // SAFETY: called from list methods with the live list the title passes.
    let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
    with_recording(this, |recording, draw| {
        let Some(read) = prepare(gpu, recording, draw, from, D3D12_RESOURCE_STATE_COPY_SOURCE)
        else {
            return;
        };
        let Some(written) = prepare(gpu, recording, draw, to, D3D12_RESOURCE_STATE_COPY_DEST)
        else {
            read.record(recording.list());
            return;
        };
        let (to_at, from_at) = (location(to), location(from));
        let boxed = source_box.as_ref().map(|b| &raw const *b);
        recording.command(CommandKind::Copy, ShaderHashes::default(), |list| {
            // SAFETY: a copy between live host resources in the copy
            // states, of a shape checked above, on an open list.
            unsafe {
                list.CopyTextureRegion(
                    &raw const to_at,
                    at[0],
                    at[1],
                    at[2],
                    &raw const from_at,
                    boxed,
                );
            };
        });
        drop(core::mem::ManuallyDrop::into_inner(to_at.pResource));
        drop(core::mem::ManuallyDrop::into_inner(from_at.pResource));
        read.record(recording.list());
        written.record(recording.list());
        trace_copy(gpu, end_tex(to), end_tex(from), Outcome::Recorded);
        if let End::Texture(texture, _) = to {
            texture.mark_gpu_written();
        }
    });
}

/// `CopyTextureRegion(dst, x, y, z, src, box)`.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const D3D12_BOX,
) {
    guard((), || {
        // SAFETY: the title passes its destination location, or null.
        let to = unsafe { dst.as_ref() };
        // SAFETY: as above, its source.
        let from = unsafe { src.as_ref() };
        // SAFETY: as above, its source box.
        let boxed = unsafe { source_box.as_ref() };
        let (Some(to), Some(from)) = (to, from) else {
            return;
        };
        // SAFETY: called from list methods with the live list the title
        // passes.
        let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
        let ends = end(gpu, to).and_then(|to| Ok((to, end(gpu, from)?)));
        match ends.and_then(|(to, from)| check(&to, &from).map(|()| (to, from))) {
            Ok((to, from)) => record_copy(this, &to, [x, y, z], &from, boxed.copied()),
            Err(why) => {
                drop_copy(why);
                let ends = (tex_of(gpu, to.resource), tex_of(gpu, from.resource));
                trace_copy(gpu, ends.0, ends.1, Outcome::Dropped);
            }
        }
    });
}

/// The console's `CopyTextureRegionX(dst, x, y, z, src, box, flags)`.
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const D3D12_BOX,
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// `CopyResource(dst, src)`: texture to texture of the same shape, or a
/// buffer to a buffer (as much as both hold).
extern "system" fn copy_resource(this: This, dst: This, src: This) {
    guard((), || {
        if dst.is_null() || src.is_null() {
            return;
        }
        // SAFETY: called from list methods with the live list the title
        // passes.
        let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
        // SAFETY: the title passes live resources of ours.
        let to = unsafe { resource::resource(dst) }.key();
        // SAFETY: as above.
        let from = unsafe { resource::resource(src) }.key();
        // One lookup at a time: the table's guard lives to the end of the
        // statement that takes it.
        let to_texture = gpu.resources().texture(to);
        let from_texture = gpu.resources().texture(from);
        if let (Some(to), Some(from)) = (to_texture, from_texture) {
            copy_textures(this, &to, &from);
            return;
        }
        let whole = |key| {
            let home: BufferHome = gpu.resources().buffer(key)?;
            let bytes = home.bytes();
            Some(bytes)
        };
        if let (Some(a), Some(b)) = (whole(to), whole(from)) {
            crate::xbox::list_commands::copy_buffers(this, dst, 0, src, 0, a.min(b));
            return;
        }
        drop_copy(Dropped::Kinds);
        trace_copy(gpu, tex_of(gpu, dst), tex_of(gpu, src), Outcome::Dropped);
    });
}

/// Records the copy of texture `from` to texture `to`, whole.
fn copy_textures(this: This, to: &Arc<HostTexture>, from: &Arc<HostTexture>) {
    // SAFETY: called from list methods with the live list the title passes.
    let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
    if !whole_copy_takes(to.desc(), from.desc()) {
        if let Some(count) = DROPPED.tick() {
            let (a, b) = (to.desc(), from.desc());
            tracing::warn!(
                count,
                to = ?(a.Width, a.Height, a.Format.0, a.Flags.0),
                from = ?(b.Width, b.Height, b.Format.0, b.Flags.0),
                "a whole-texture copy between textures of other shapes or format groups was dropped"
            );
        }
        trace_copy(gpu, Tex::of(to), Tex::of(from), Outcome::Dropped);
        return;
    }
    with_recording(this, |recording, draw| {
        let ends = [
            (from, D3D12_RESOURCE_STATE_COPY_SOURCE),
            (to, D3D12_RESOURCE_STATE_COPY_DEST),
        ];
        for (texture, state) in ends {
            let moved =
                draw.textures
                    .require(gpu, recording.list(), recording.stamp(), texture, state);
            if let Err(error) = moved {
                gpu.note_unmade(&error);
                return;
            }
        }
        let (dst, src): (&ID3D12Resource, &ID3D12Resource) = (to.resource(), from.resource());
        recording.command(CommandKind::Copy, ShaderHashes::default(), |list| {
            // SAFETY: a copy between live host textures of one description,
            // in the copy states, on an open list.
            unsafe { list.CopyResource(dst, src) };
        });
        trace_copy(gpu, Tex::of(to), Tex::of(from), Outcome::Recorded);
        to.mark_gpu_written();
    });
}

/// The first format of the typeless group DXGI casts `format` within
/// (the formats a copy may change between), or `format` itself: groups
/// as `(first, last)`, the typeless format first.
fn copy_group(format: i32) -> i32 {
    const GROUPS: [(i32, i32); 23] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (94, 96),
        (97, 99),
        (90, 91),
        (92, 93),
        (65, 65),
    ];
    match format {
        87 => 90,
        88 => 92,
        _ => GROUPS
            .iter()
            .find(|(first, last)| (*first..=*last).contains(&format))
            .map_or(format, |g| g.0),
    }
}

/// Whether D3D12's `CopyResource` copies a texture of `from` to one of
/// `to` whole: the same dimension, size, mips, samples and layout, and
/// formats of one typeless group. Their uses (render target, unordered
/// access) may differ.
pub(crate) fn whole_copy_takes(to: &D3D12_RESOURCE_DESC, from: &D3D12_RESOURCE_DESC) -> bool {
    to.Dimension == from.Dimension
        && to.Width == from.Width
        && to.Height == from.Height
        && to.DepthOrArraySize == from.DepthOrArraySize
        && to.MipLevels == from.MipLevels
        && to.SampleDesc.Count == from.SampleDesc.Count
        && to.SampleDesc.Quality == from.SampleDesc.Quality
        && to.Layout == from.Layout
        && copy_group(to.Format.0) == copy_group(from.Format.0)
}

/// The console's `CopyResourceX(dst, src, flags)`.
extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// The home of the title buffer holding `address..address + bytes`, the
/// buffer's key and `address`'s offset in the home's resource.
fn buffer_at(gpu: &Gpu, address: u64, bytes: u64) -> Option<(BufferHome, ResourceKey, u64)> {
    let (key, offset) = gpu.resources().at_address(address)?;
    let home = gpu.resources().buffer(key)?;
    let end = offset.checked_add(bytes)?;
    (end <= home.bytes()).then(|| {
        let at = home.offset() + offset;
        (home, key, at)
    })
}

/// The console's `CopyMemoryX(dst, src, bytes, flags)` (0x1f0, the PC's
/// 0x1e0 two slots later): `bytes` of title memory from GPU address `src`
/// to `dst`, in order with the list's other work. Both must lie in title
/// buffers, the destination one whose home is the title's memory; any
/// other copy is dropped and counted.
extern "system" fn copy_memory(this: This, dst: u64, src: u64, bytes: u64, _flags: u32) {
    guard((), || {
        // SAFETY: called from list methods with the live list the title
        // passes.
        let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
        let ends = (buffer_at(gpu, dst, bytes), buffer_at(gpu, src, bytes));
        let (Some((to, _, to_at)), Some((from, from_key, from_at))) = ends else {
            drop_copy(Dropped::NoHome);
            return;
        };
        if bytes == 0 || !to.is_zero_copy() {
            drop_copy(Dropped::Kinds);
            return;
        }
        with_recording(this, |recording, draw| {
            draw.touch_copied(from_key, &from);
            let afters = copy_states(recording.list(), draw, to.resource(), from.resource());
            recording.command(CommandKind::Copy, ShaderHashes::default(), |list| {
                // SAFETY: a copy between live host buffers, inside both
                // title buffers (checked above), on an open list.
                unsafe {
                    list.CopyBufferRegion(to.resource(), to_at, from.resource(), from_at, bytes);
                }
            });
            for after in afters {
                after.record(recording.list());
            }
        });
    });
}

/// The console's `DriverHintX(feature, value)` (0x328): nothing for the
/// host; 0.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// Fills `table` with the list methods of this module (newer layout).
pub(crate) const fn fill(table: &mut [*const (); crate::xbox::object::TABLE_SLOTS]) {
    table[16] = copy_texture_region as *const (); // 0x80
    table[17] = copy_resource as *const (); // 0x88
    table[62] = copy_memory as *const (); // 0x1f0 (0x1e0 + 2 slots)
    table[85] = copy_texture_region_x as *const (); // 0x2a8 (0x298 + 2 slots)
    table[86] = copy_resource_x as *const (); // 0x2b0 (0x2a0 + 2 slots)
    table[101] = driver_hint as *const (); // 0x328 (0x318 + 2 slots)
}

/// A footprint for tests: `rows` rows of `pitch` bytes of `format` at
/// `offset`.
#[cfg(test)]
pub(crate) fn footprint(
    offset: u64,
    format: u32,
    width: u32,
    rows: u32,
    pitch: u32,
) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: offset,
        Footprint: windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(format.cast_signed()),
            Width: width,
            Height: rows,
            Depth: 1,
            RowPitch: pitch,
        },
    }
}

#[cfg(test)]
#[path = "list_copies_tests.rs"]
mod tests;
