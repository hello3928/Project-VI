//! XG, the console's texture layout library (`xg_xs.dll`).
//!
//! **The console's contract.** `XGSuggestSwizzleMode(desc, flags, out)`
//! picks the swizzle mode for a D3D12 resource description, whose layout
//! field then carries `0x100 | mode` (1 is row major, 0 "pick one").
//! `XGCreateTextureComputer(desc, out)` makes an object (not a COM one:
//! slot 0 is `AddRef`, 1 `Release`) that answers for one texture: its
//! layout (slot 2: size, alignment, and per plane and mip the offset,
//! pitch, padded extent and mode), an element's byte offset (6), copies of
//! a subresource into tiled memory (8) and out of it (9), and its tiling in
//! 64 KiB tiles (10).
//!
//! **What we do.** Layouts are `vi-formats`' [`Layout`]: one plane, or for
//! the depth-stencil formats a depth plane and a one-byte stencil plane
//! after it. The suggestion is linear for 1D, the XOR depth mode for depth
//! targets, the XOR render mode for render targets, and 4 KiB standard
//! otherwise. Copies and element offsets work where `vi-formats` has an
//! address equation (linear, the plain modes and the pipe and bank XOR
//! modes); elsewhere (`4KB_R_X`, multisampled surfaces) they fail with
//! `E_NOTIMPL`, logged rate-limited.
//!
//! **What is unknown.** Compression metadata planes (HTILE, CMASK, FMASK,
//! DCC) are not made, so render targets and depth buffers are smaller than
//! on the console. `XGSuggestSwizzleMode`'s own rules may differ from the
//! older library's optimal-mode rule followed here. The computer's other
//! slots (sizes, alignment, mip offsets, coordinates, view descriptors)
//! fail with `E_NOTIMPL`; titles are not known to call them.

use std::sync::atomic::{AtomicU32, Ordering};

use vi_core::RateLimited;
use vi_formats::{
    AccessError, Dimension, ElementBytes, ElementTexels, Layout, LinearPitch, Samples, Subresource,
    SurfaceDesc, SwizzleMode,
};

use crate::boundary::guard;
use crate::com::{
    Census, E_FAIL, E_INVALIDARG, E_NOTIMPL, HRESULT, Methods, S_OK, read_in, write_out,
};

/// `D3D12_RESOURCE_DESC` with the console's layout field.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ResourceDesc {
    /// 2 1D, 3 2D, 4 3D.
    pub dimension: u32,
    /// Alignment asked for.
    pub alignment: u64,
    /// In texels.
    pub width: u64,
    /// In texels.
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u16,
    /// Mips; 0 for the full chain.
    pub mips: u16,
    /// DXGI format.
    pub format: u32,
    /// Samples.
    pub samples: u32,
    /// Sample quality.
    pub quality: u32,
    /// `0x100 | mode`, 1 row major, 0 "pick one".
    pub layout: u32,
    /// `D3D12_RESOURCE_FLAGS`.
    pub flags: u32,
}

const _: () = assert!(size_of::<ResourceDesc>() == 0x38);

const SWIZZLED: u32 = 0x100;
const ROW_MAJOR: u32 = 1;
const ALLOW_RENDER_TARGET: u32 = 1;
const ALLOW_DEPTH_STENCIL: u32 = 2;
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;
/// Mips the layout struct has room for.
pub const MAX_LAYOUT_MIPS: usize = 15;
/// Bytes of a 64 KiB tile.
const TILE: u64 = 64 << 10;

static UNADDRESSABLE: RateLimited =
    RateLimited::new("an XG copy or offset in a layout without an address equation");
static UNUSED: RateLimited = RateLimited::new("an XG texture computer method is not implemented");

/// The mode the library picks for `desc`.
fn suggested(desc: &ResourceDesc) -> SwizzleMode {
    if desc.dimension == TEXTURE_1D {
        SwizzleMode::Linear
    } else if desc.flags & ALLOW_DEPTH_STENCIL != 0 {
        SwizzleMode::Sw64kbZX
    } else if desc.flags & ALLOW_RENDER_TARGET != 0 {
        SwizzleMode::Sw64kbRX
    } else {
        SwizzleMode::Sw4kbS
    }
}

/// `XGSuggestSwizzleMode(desc, flags, out)`.
///
/// # Safety
///
/// `desc` is null or readable; `out` null or writable.
pub(crate) unsafe extern "system" fn xg_suggest_swizzle_mode(
    desc: *const ResourceDesc,
    _flags: u32,
    out: *mut u32,
) -> HRESULT {
    guard("XGSuggestSwizzleMode", E_FAIL, || {
        // SAFETY: the export's contract.
        let Some(desc) = (unsafe { read_in(desc) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: the export's contract.
        if unsafe { write_out(out, SWIZZLED | suggested(&desc).hw()) } {
            S_OK
        } else {
            E_INVALIDARG
        }
    })
}

/// What a DXGI format stores per element: bytes, texels per element side,
/// and whether its stencil is a plane of its own. `None` for 96-bit, 1-bit,
/// packed 4:2:2 and video formats.
#[must_use]
pub fn format(dxgi: u32) -> Option<(u32, u32, bool)> {
    Some(match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    })
}

/// One plane: where it starts and its layout.
#[derive(Debug, Clone)]
pub struct Plane {
    /// From the texture's start.
    pub offset: u64,
    /// Whether it is a stencil plane.
    pub stencil: bool,
    /// Its layout.
    pub layout: Layout,
}

/// A texture's planes, size and alignment.
#[derive(Debug, Clone)]
pub struct Texture {
    /// Depth, then stencil.
    pub planes: Vec<Plane>,
    /// Bytes.
    pub size: u64,
    /// Bytes.
    pub alignment: u64,
    /// Mips.
    pub mips: u32,
}

/// The dimension, mode, width and mip count of `desc` (the full chain for
/// 0 mips).
fn shape(desc: &ResourceDesc) -> Option<(Dimension, SwizzleMode, u32, u32)> {
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::D1,
        TEXTURE_2D => Dimension::D2,
        TEXTURE_3D => Dimension::D3,
        _ => return None,
    };
    let mode = match desc.layout {
        0 => suggested(desc),
        ROW_MAJOR => SwizzleMode::Linear,
        layout if layout & !0xff == SWIZZLED => SwizzleMode::from_hw(layout & 0xff).ok()?,
        _ => return None,
    };
    let width = u32::try_from(desc.width).ok()?;
    let depth = if dimension == Dimension::D3 {
        u32::from(desc.depth_or_array)
    } else {
        1
    };
    let mips = match desc.mips {
        0 => 32 - width.max(desc.height).max(depth).max(1).leading_zeros(),
        mips => u32::from(mips),
    };
    Some((dimension, mode, width, mips))
}

/// The texture `desc` describes; `None` if it makes none.
#[must_use]
pub fn texture(desc: &ResourceDesc) -> Option<Texture> {
    let (dimension, mode, width, mips) = shape(desc)?;
    let (bytes, side, stencil) = format(desc.format)?;
    let plane = |bytes: u32| -> Option<Layout> {
        Layout::new(&SurfaceDesc {
            dimension,
            width,
            height: desc.height,
            depth_or_array: u32::from(desc.depth_or_array).max(1),
            mips,
            element: ElementBytes::from_bytes(bytes).ok()?,
            texels: ElementTexels::from_side(side).ok()?,
            samples: Samples::from_count(desc.samples.max(1)).ok()?,
            mode,
        })
        .ok()
    };
    let mut planes = vec![Plane {
        offset: 0,
        stencil: false,
        layout: plane(bytes)?,
    }];
    if stencil {
        let layout = plane(1)?;
        let offset = planes[0].layout.size().next_multiple_of(layout.alignment());
        planes.push(Plane {
            offset,
            stencil: true,
            layout,
        });
    }
    let final_plane = planes.last()?;
    let total = final_plane.offset + final_plane.layout.size();
    let alignment = planes
        .iter()
        .map(|p| p.layout.alignment())
        .max()
        .unwrap_or(256);
    (mips as usize <= MAX_LAYOUT_MIPS).then_some(Texture {
        planes,
        size: total,
        alignment,
        mips,
    })
}

/// One mip as the title reads it.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct MipOut {
    /// Bytes.
    pub size: u64,
    /// From the plane's slice start.
    pub offset: u64,
    /// Bytes of one slice.
    pub slice_size: u64,
    /// Pitch in texels.
    pub pitch_texels: u32,
    /// Pitch in bytes.
    pub pitch_bytes: u32,
    /// Alignment.
    pub alignment: u32,
    /// Padded width and height in elements, depth or array size.
    pub padded: [u32; 3],
    /// Width and height in elements.
    pub elements: [u32; 2],
    /// Width and height in texels.
    pub texels: [u32; 2],
    /// Depth or array size.
    pub depth_or_array: u32,
    /// Samples.
    pub samples: u32,
    /// Swizzle mode.
    pub swizzle: u32,
    /// Unused.
    pub bank_rotation: [u64; 2],
    /// Depth slices per block.
    pub slice_depth: u32,
    /// Whether it is in the mip tail.
    pub in_tail: u32,
    /// A thick tail mip's position: x bits 0-10, y 11-21.
    pub tail_position: u32,
}

/// One plane as the title reads it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlaneOut {
    /// 1 data, 7 depth, 8 stencil.
    pub usage: u32,
    /// Bytes.
    pub size: u64,
    /// Bytes of one slice.
    pub slice_size: u64,
    /// From the texture's start.
    pub offset: u64,
    /// Alignment.
    pub alignment: u64,
    /// Bytes per element.
    pub element_bytes: u32,
    /// Mips before the tail.
    pub standard_mips: u32,
    /// Mips in the tail.
    pub tail_mips: u32,
    /// Every mip.
    pub mips: [MipOut; MAX_LAYOUT_MIPS],
}

/// The layout as the title reads it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LayoutOut {
    /// Bytes.
    pub size: u64,
    /// Alignment.
    pub alignment: u64,
    /// Mips.
    pub mips: u32,
    /// Planes.
    pub planes: u32,
    /// Every plane.
    pub plane: [PlaneOut; 4],
    /// The D3D12 dimension.
    pub dimension: u32,
}

const _: () = assert!(size_of::<MipOut>() == 0x70);
const _: () = assert!(size_of::<PlaneOut>() == 0x6c8);
const _: () = assert!(size_of::<LayoutOut>() == 0x1b40);

/// The mode a tail mip is reported in: the 256-byte one of its kind (3 for
/// the render kind), or the depth mode itself.
fn tail_swizzle(mode: SwizzleMode) -> u32 {
    match mode.hw() {
        2 | 6 | 10 | 18 | 22 | 26 => SwizzleMode::Sw256bD.hw(),
        23 | 27 => 3,
        24 => 24,
        _ => SwizzleMode::Sw256bS.hw(),
    }
}

fn mip_out(desc: &ResourceDesc, layout: &Layout, mip: usize) -> MipOut {
    let m = layout.mips()[mip];
    let surface = layout.desc();
    let (bpe, side, samples) = (
        surface.element.bytes(),
        surface.texels.side(),
        surface.samples.count(),
    );
    let three_d = desc.dimension == TEXTURE_3D;
    let array = u32::from(desc.depth_or_array).max(1);
    let shift = u32::try_from(mip).unwrap_or(31);
    let mut out = MipOut {
        pitch_texels: m.pitch * side,
        pitch_bytes: m.pitch * bpe,
        padded: [m.pitch, m.rows, if three_d { m.depth_pitch } else { array }],
        elements: [m.width, m.height],
        texels: [
            u32::try_from(desc.width >> shift)
                .unwrap_or(u32::MAX)
                .max(1),
            (desc.height >> shift).max(1),
        ],
        depth_or_array: if three_d { m.depth } else { array },
        samples,
        slice_depth: layout.block()[2],
        ..MipOut::default()
    };
    let slice = u64::from(m.pitch) * u64::from(m.rows) * u64::from(bpe);
    let depth = u64::from(if three_d { m.depth_pitch } else { 1 });
    match m.tail {
        None => {
            out.offset = m.offset;
            out.slice_size = slice * u64::from(samples);
            out.size = out.slice_size * depth;
            out.alignment = u32::try_from(layout.alignment()).unwrap_or(u32::MAX);
            out.swizzle = surface.mode.hw();
        }
        Some(tail) => {
            out.in_tail = 1;
            out.alignment = 256;
            out.swizzle = tail_swizzle(surface.mode);
            if layout.is_thick() {
                out.slice_size = layout.alignment() / u64::from(layout.block()[2]);
                out.tail_position = tail.x | tail.y << 11;
            } else {
                out.offset = u64::from(tail.offset);
                out.slice_size = slice;
            }
            out.size = out.slice_size * depth;
        }
    }
    out
}

/// A texture computer.
#[repr(C)]
pub(crate) struct Computer {
    methods: &'static Methods<13>,
    refs: AtomicU32,
    desc: ResourceDesc,
    texture: Texture,
}

/// Live computers.
pub(crate) static COMPUTERS: Census = Census::new();

static METHODS: Methods<13> = Methods([
    add_ref as *const (),
    release as *const (),
    layout as *const (),
    unused as *const (),
    unused as *const (),
    unused as *const (),
    element_offset as *const (),
    unused as *const (),
    copy_into as *const (),
    copy_from as *const (),
    tiling as *const (),
    unused as *const (),
    unused as *const (),
]);

/// `XGCreateTextureComputer(desc, out)`.
///
/// # Safety
///
/// `desc` is null or readable; `out` null or writable.
pub(crate) unsafe extern "system" fn xg_create_texture_computer(
    desc: *const ResourceDesc,
    out: *mut *mut Computer,
) -> HRESULT {
    guard("XGCreateTextureComputer", E_FAIL, || {
        // SAFETY: the export's contract.
        let Some(desc) = (unsafe { read_in(desc) }) else {
            return E_INVALIDARG;
        };
        if out.is_null() {
            return E_INVALIDARG;
        }
        let Some(texture) = texture(&desc) else {
            tracing::debug!(?desc, "XG: no layout for this texture");
            return E_INVALIDARG;
        };
        COMPUTERS.born();
        let computer = Box::into_raw(Box::new(Computer {
            methods: &METHODS,
            refs: AtomicU32::new(1),
            desc,
            texture,
        }));
        // SAFETY: checked non-null.
        unsafe { write_out(out, computer) };
        S_OK
    })
}

/// The computer behind `this`.
///
/// # Safety
///
/// `this` is a computer the title holds a reference to.
unsafe fn computer<'a>(this: *const Computer) -> &'a Computer {
    // SAFETY: the caller's promise.
    unsafe { &*this }
}

unsafe extern "system" fn add_ref(this: *const Computer) -> u32 {
    guard("XGTextureAddressComputer::AddRef", 0, || {
        // SAFETY: the title holds a reference.
        unsafe { computer(this) }
            .refs
            .fetch_add(1, Ordering::Relaxed)
            + 1
    })
}

unsafe extern "system" fn release(this: *mut Computer) -> u32 {
    guard("XGTextureAddressComputer::Release", 0, || {
        // SAFETY: the title gives back a reference it holds.
        let left = unsafe { computer(this) }
            .refs
            .fetch_sub(1, Ordering::AcqRel)
            - 1;
        if left == 0 {
            // SAFETY: made by `xg_create_texture_computer` as a box; the
            // last reference is gone.
            drop(unsafe { Box::from_raw(this) });
            COMPUTERS.died();
        }
        left
    })
}

/// The layout the title reads, for `computer`.
fn layout_of(c: &Computer) -> LayoutOut {
    // SAFETY: plain integers; all zeroes is a valid value.
    let mut out: LayoutOut = unsafe { std::mem::zeroed() };
    out.size = c.texture.size;
    out.alignment = c.texture.alignment;
    out.mips = c.texture.mips;
    out.planes = u32::try_from(c.texture.planes.len()).unwrap_or(0);
    out.dimension = c.desc.dimension;
    // The library calls a depth plane "depth" only beside stencil or
    // without mips.
    let depth = c.desc.flags & ALLOW_DEPTH_STENCIL != 0
        && (c.texture.planes.len() > 1 || c.texture.mips == 1);
    for (plane, p) in out.plane.iter_mut().zip(&c.texture.planes) {
        let l = &p.layout;
        plane.usage = match (p.stencil, depth) {
            (true, _) => 8,
            (false, true) => 7,
            (false, false) => 1,
        };
        plane.size = l.size();
        plane.slice_size = l.slice_size();
        plane.offset = p.offset;
        plane.alignment = l.alignment();
        plane.element_bytes = l.desc().element.bytes();
        plane.standard_mips = l.first_tail_mip();
        plane.tail_mips = c.texture.mips - l.first_tail_mip();
        for (mip, out) in plane.mips.iter_mut().take(l.mips().len()).enumerate() {
            *out = mip_out(&c.desc, l, mip);
        }
    }
    out
}

unsafe extern "system" fn layout(this: *const Computer, out: *mut LayoutOut) -> HRESULT {
    guard(
        "XGTextureAddressComputer::GetResourceLayout",
        E_FAIL,
        || {
            // SAFETY: the title holds a reference.
            let layout = layout_of(unsafe { computer(this) });
            // SAFETY: the title passes room for the layout, or null.
            if unsafe { write_out(out, layout) } {
                S_OK
            } else {
                E_INVALIDARG
            }
        },
    )
}

extern "system" fn unused(_this: *const Computer) -> HRESULT {
    UNUSED.hit();
    E_NOTIMPL
}

/// `(plane, mip, x, y, z or slice, sample, bit)`: an element's byte offset
/// from the texture's start; 0 outside it.
unsafe extern "system" fn element_offset(
    this: *const Computer,
    plane: u32,
    mip: u32,
    x: u64,
    y: u32,
    z: u32,
    _sample: u32,
    bit: *mut u32,
) -> u64 {
    guard(
        "XGTextureAddressComputer::GetTexelElementOffsetBytes",
        0,
        || {
            // SAFETY: null or room for the bit position.
            unsafe { write_out(bit, 0) };
            // SAFETY: the title holds a reference.
            let Some(p) = unsafe { computer(this) }.texture.planes.get(plane as usize) else {
                return 0;
            };
            let x = u32::try_from(x).unwrap_or(u32::MAX);
            match p.layout.element_offset(mip, x, y, z) {
                Ok(at) => p.offset + at,
                Err(AccessError::Unaddressable(_)) => {
                    UNADDRESSABLE.hit();
                    0
                }
                Err(_) => 0,
            }
        },
    )
}

/// A subresource's plane, the tiled bytes it spans and the linear bytes a
/// copy touches.
struct CopyPlan<'a> {
    plane: &'a Plane,
    sub: Subresource,
    pitch: LinearPitch,
    tiled: usize,
    linear: usize,
}

fn copy_plan(
    c: &Computer,
    plane: u32,
    subresource: u32,
    row: u32,
    depth: u32,
) -> Option<CopyPlan<'_>> {
    let p = c.texture.planes.get(plane as usize)?;
    let mips = c.texture.mips.max(1);
    let sub = Subresource {
        mip: subresource % mips,
        slice: subresource / mips,
    };
    let m = p.layout.mip(sub.mip).ok()?;
    let bytes = u64::from(m.width) * u64::from(p.layout.desc().element.bytes());
    let linear = u64::from(m.depth - 1) * u64::from(depth)
        + u64::from(m.height - 1) * u64::from(row)
        + bytes;
    Some(CopyPlan {
        plane: p,
        sub,
        pitch: LinearPitch {
            row: u64::from(row),
            depth: u64::from(depth),
        },
        tiled: usize::try_from(p.layout.size()).ok()?,
        linear: usize::try_from(linear).ok()?,
    })
}

fn copy_result(result: Result<(), AccessError>) -> HRESULT {
    match result {
        Ok(()) => S_OK,
        Err(AccessError::Unaddressable(_)) => {
            UNADDRESSABLE.hit();
            E_NOTIMPL
        }
        Err(_) => E_INVALIDARG,
    }
}

/// `(tiled base, plane, subresource, linear, row pitch, depth pitch)`.
unsafe extern "system" fn copy_into(
    this: *const Computer,
    tiled: *mut u8,
    plane: u32,
    subresource: u32,
    linear: *const u8,
    row: u32,
    depth: u32,
) -> HRESULT {
    guard(
        "XGTextureAddressComputer::CopyIntoSubresource",
        E_FAIL,
        || {
            // SAFETY: the title holds a reference.
            let c = unsafe { computer(this) };
            let (Some(plan), false, false) = (
                copy_plan(c, plane, subresource, row, depth),
                tiled.is_null(),
                linear.is_null(),
            ) else {
                return E_INVALIDARG;
            };
            let start = usize::try_from(plan.plane.offset).unwrap_or(usize::MAX);
            // SAFETY: the title's memory holds the whole texture.
            let tiled =
                unsafe { std::slice::from_raw_parts_mut(tiled.wrapping_add(start), plan.tiled) };
            // SAFETY: the title's rows hold what the copy reads.
            let linear = unsafe { std::slice::from_raw_parts(linear, plan.linear) };
            copy_result(
                plan.plane
                    .layout
                    .tile_subresource(tiled, plan.sub, linear, plan.pitch),
            )
        },
    )
}

/// `(linear, plane, subresource, sample, tiled base, row pitch, depth
/// pitch)`.
unsafe extern "system" fn copy_from(
    this: *const Computer,
    linear: *mut u8,
    plane: u32,
    subresource: u32,
    _sample: u32,
    tiled: *const u8,
    row: u32,
    depth: u32,
) -> HRESULT {
    guard(
        "XGTextureAddressComputer::CopyFromSubresource",
        E_FAIL,
        || {
            // SAFETY: the title holds a reference.
            let c = unsafe { computer(this) };
            let (Some(plan), false, false) = (
                copy_plan(c, plane, subresource, row, depth),
                tiled.is_null(),
                linear.is_null(),
            ) else {
                return E_INVALIDARG;
            };
            let start = usize::try_from(plan.plane.offset).unwrap_or(usize::MAX);
            // SAFETY: the title's memory holds the whole texture.
            let tiled =
                unsafe { std::slice::from_raw_parts(tiled.wrapping_add(start), plan.tiled) };
            // SAFETY: the title's rows hold what the copy writes.
            let linear = unsafe { std::slice::from_raw_parts_mut(linear, plan.linear) };
            copy_result(
                plan.plane
                    .layout
                    .detile_subresource(tiled, plan.sub, linear, plan.pitch),
            )
        },
    )
}

/// The packed mips of a 64 KiB tiling.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PackedMips {
    /// Mips before the tail.
    pub standard: u8,
    /// Mips in the tail.
    pub packed: u8,
    /// Tiles of the tail.
    pub tiles: u32,
    /// The tail's first tile.
    pub start: u32,
}

/// One subresource of a 64 KiB tiling.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SubresourceTiling {
    /// Width in tiles.
    pub width: u32,
    /// Height in tiles.
    pub height: u16,
    /// Depth in tiles.
    pub depth: u16,
    /// Its first tile.
    pub start: u32,
}

/// The 64 KiB tiling of a 2D texture's first plane.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Tiling {
    tiles: u32,
    packed: (u8, u8, u32),
    shape: [u32; 3],
}

fn tiling_of(c: &Computer) -> Result<Tiling, HRESULT> {
    let l = &c.texture.planes[0].layout;
    if l.alignment() != TILE {
        return Err(E_FAIL);
    }
    if l.is_thick() {
        return Err(E_NOTIMPL);
    }
    let standard = l.first_tail_mip();
    let tail_tiles = match standard {
        0 => l.slice_size() / TILE,
        s if s < c.texture.mips => l.mips()[s as usize - 1].offset / TILE,
        _ => 0,
    };
    let (block, side) = (l.block(), l.desc().texels.side());
    let narrow = |v: u32| u8::try_from(v).unwrap_or(u8::MAX);
    Ok(Tiling {
        tiles: u32::try_from(l.size() / TILE).unwrap_or(u32::MAX),
        packed: (
            narrow(standard),
            narrow(c.texture.mips - standard),
            u32::try_from(tail_tiles).unwrap_or(0),
        ),
        shape: [block[0] * side, block[1] * side, block[2]],
    })
}

/// Subresource tilings from `first`, at most `room`: the standard mips of
/// every slice in turn; with a tail, two slices at most, all but the first
/// zeroed, as the console's library lists them.
fn subresource_tilings(c: &Computer, first: u32, room: u32, out: &mut [SubresourceTiling]) -> u32 {
    let l = &c.texture.planes[0].layout;
    let standard = l.first_tail_mip();
    let tail = standard < c.texture.mips;
    let slices = if tail { l.slices().min(2) } else { l.slices() };
    let wanted = (standard * slices)
        .saturating_sub(first)
        .min(room)
        .min(u32::try_from(out.len()).unwrap_or(0));
    let block = l.block();
    for i in 0..wanted {
        let (slice, mip) = ((first + i) / standard, (first + i) % standard);
        let m = l.mips()[mip as usize];
        out[i as usize] = if tail && slice > 0 {
            SubresourceTiling::default()
        } else {
            SubresourceTiling {
                width: m.pitch / block[0],
                height: u16::try_from(m.rows / block[1]).unwrap_or(u16::MAX),
                depth: 1,
                start: u32::try_from((u64::from(slice) * l.slice_size() + m.offset) / TILE)
                    .unwrap_or(0),
            }
        };
    }
    wanted
}

/// `(tiles, packed mips, tile shape, in: room / out: count, first,
/// subresource tilings)`.
unsafe extern "system" fn tiling(
    this: *const Computer,
    tiles: *mut u32,
    packed: *mut PackedMips,
    shape: *mut [u32; 3],
    count: *mut u32,
    first: u32,
    out: *mut SubresourceTiling,
) -> HRESULT {
    guard(
        "XGTextureAddressComputer::GetResourceTiling",
        E_FAIL,
        || {
            // SAFETY: the title holds a reference.
            let c = unsafe { computer(this) };
            let tiling = match tiling_of(c) {
                Ok(tiling) => tiling,
                Err(error) => return error,
            };
            let (standard, packed_mips, tail_tiles) = tiling.packed;
            // SAFETY: each output is null or room for its value.
            unsafe { write_out(tiles, tiling.tiles) };
            // SAFETY: as above.
            unsafe {
                write_out(
                    packed,
                    PackedMips {
                        standard,
                        packed: packed_mips,
                        tiles: tail_tiles,
                        start: 0,
                    },
                )
            };
            // SAFETY: as above.
            unsafe { write_out(shape, tiling.shape) };
            // SAFETY: as above.
            if let (Some(room), false) = (unsafe { read_in(count) }, out.is_null()) {
                // SAFETY: the title passes room for `room` tilings at `out`.
                let entries = unsafe { std::slice::from_raw_parts_mut(out, room as usize) };
                let written = subresource_tilings(c, first, room, entries);
                // SAFETY: as above.
                unsafe { write_out(count, written) };
            }
            S_OK
        },
    )
}

#[cfg(test)]
#[path = "xg_tests.rs"]
mod tests;
