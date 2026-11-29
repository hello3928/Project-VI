//! What a D3D12 resource description takes in console memory: its size,
//! alignment and, for a texture, its tiled layout (`vi-formats`).
//!
//! **The console's contract.** Resource descriptions are laid out as on
//! PC. A buffer takes its width, 64 KiB aligned. A texture takes what the
//! console's layout library gives for it: the description's layout field
//! is `0x100 | swizzle mode`, 1 for linear, or 0 for the library's pick.
//! Grand Theft Auto VI keeps these sizes in its texture tables, and its
//! streaming asserts when they disagree with the streamed layout.
//!
//! **What we do.** The library's pick (layout 0) is the old runtime's
//! (`crates/pvi-gpu/src/resource.rs`): linear for 1D, `64KB_Z_X` for depth
//! targets, `64KB_R_X` for render targets, `4KB_S` otherwise. The size is
//! the layout's, aligned to the layout's alignment unless the description
//! asks for more. A texture whose format or shape `vi-formats` does not
//! lay out (video formats) is packed: every mip of every slice and
//! sample, 64 KiB aligned.
//!
//! **Depth with stencil.** The console's GPU keeps depth and stencil
//! apart, as every GFX10 part does: a depth format with stencil (32-bit
//! float depth 19 to 22, 24-bit depth 44 to 47, the console's 16-bit
//! depth 118 to 120) is two planes, its depth in elements of 4 bytes (2
//! for 16-bit depth) and its stencil in a plane of one-byte elements in
//! the same mode, which starts at the depth plane's end, aligned to its
//! own alignment ([`texture_element`], [`Footprint::stencil`]). This is
//! `vi-hle`'s XG rule too, so the sizes the title gets from either agree.
//! The X8X24 padding of PC's `D32_FLOAT_S8X24` is a host packing, never
//! the console's: those textures take 5 bytes a texel, not 8.
//!
//! **Unknown.** Whether the library picks differently for small or
//! multisampled textures; the old runtime's pick was enough for the title
//! to boot.

use vi_formats::{
    Dimension, ElementBytes, ElementTexels, Layout, Samples, SurfaceDesc, SwizzleMode,
};

/// 64 KiB, the smallest alignment of a resource.
pub(crate) const KIB_64: u64 = 64 << 10;

/// 4 MiB, the smallest alignment of a multisampled resource.
const MIB_4: u64 = 4 << 20;

/// `D3D12_RESOURCE_DIMENSION_BUFFER`.
pub(crate) const BUFFER: u32 = 1;
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
/// `D3D12_RESOURCE_DIMENSION_TEXTURE3D`.
pub(crate) const TEXTURE_3D: u32 = 4;

/// `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET`.
pub(crate) const FLAG_RENDER_TARGET: u32 = 1;
/// `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`.
pub(crate) const FLAG_DEPTH: u32 = 2;

/// A resource description, laid out as D3D12's.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResourceDesc {
    pub(crate) dimension: u32,
    pub(crate) alignment: u64,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) depth_or_array_size: u16,
    pub(crate) mip_levels: u16,
    pub(crate) format: u32,
    pub(crate) sample_count: u32,
    pub(crate) sample_quality: u32,
    pub(crate) layout: u32,
    pub(crate) flags: u32,
}

const _: () = assert!(size_of::<ResourceDesc>() == 56);

/// What a resource takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Footprint {
    /// Bytes, a multiple of the alignment.
    pub(crate) size: u64,
    /// A power of two.
    pub(crate) alignment: u64,
    /// The tiled layout of a texture `vi-formats` lays out: its first
    /// plane (the depth plane of a depth format with stencil).
    pub(crate) surface: Option<SurfaceDesc>,
    /// The stencil plane of a depth format with stencil.
    pub(crate) stencil: Option<StencilPlane>,
}

/// The stencil plane of a texture: where it starts in the texture's
/// memory, and its layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StencilPlane {
    /// Bytes from the texture's start, a multiple of the plane's
    /// alignment.
    pub(crate) offset: u64,
    /// One-byte elements, in the depth plane's shape and mode.
    pub(crate) surface: SurfaceDesc,
}

/// Bytes per element and texels per element side of DXGI format
/// `format`, by its number; `None` for 1-bit, video and unknown formats.
/// The console adds 116 and 117 (10-bit float colour), 118 to 120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes a texel), 189 (signed
/// 10-bit colour), 190 (two 4-bit channels) and 191 (24/8 colour).
#[must_use]
pub(crate) fn element(format: u32) -> Option<(u32, u32)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// Bytes and texels per element side of the first plane of a texture of
/// DXGI format `format`, and whether a one-byte stencil plane follows it
/// (module comment, "Depth with stencil"); `None` as for [`element`].
#[must_use]
pub(crate) fn texture_element(format: u32) -> Option<(u32, u32, bool)> {
    match format {
        19..=22 | 44..=47 => Some((4, 1, true)),
        118..=120 => Some((2, 1, true)),
        other => element(other).map(|(bytes, side)| (bytes, side, false)),
    }
}

/// The swizzle mode a texture is laid out in, or `None` for a layout field
/// that names none.
#[must_use]
pub(crate) fn mode_of(desc: &ResourceDesc) -> Option<SwizzleMode> {
    match desc.layout {
        0 if desc.dimension == TEXTURE_1D => Some(SwizzleMode::Linear),
        0 if desc.flags & FLAG_DEPTH != 0 => Some(SwizzleMode::Sw64kbZX),
        0 if desc.flags & FLAG_RENDER_TARGET != 0 => Some(SwizzleMode::Sw64kbRX),
        0 => Some(SwizzleMode::Sw4kbS),
        1 => Some(SwizzleMode::Linear),
        layout if layout & !0xff == 0x100 => SwizzleMode::from_hw(layout & 0xff).ok(),
        _ => None,
    }
}

/// The mip levels of `desc`: the full chain for 0.
#[must_use]
pub(crate) fn mip_count(desc: &ResourceDesc) -> u32 {
    if desc.mip_levels != 0 {
        return u32::from(desc.mip_levels);
    }
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    let largest = desc.width.max(u64::from(desc.height)).max(depth).max(1);
    64 - largest.leading_zeros()
}

/// The console surface of texture `desc`, if `vi-formats` lays it out:
/// its first plane (the depth plane of a depth format with stencil).
#[must_use]
pub(crate) fn surface(desc: &ResourceDesc) -> Option<SurfaceDesc> {
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::D1,
        TEXTURE_2D => Dimension::D2,
        TEXTURE_3D => Dimension::D3,
        _ => return None,
    };
    let (bytes, side, _) = texture_element(desc.format)?;
    let surface = SurfaceDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size).max(1),
        mips: mip_count(desc),
        element: ElementBytes::from_bytes(bytes).ok()?,
        texels: ElementTexels::from_side(side).ok()?,
        samples: Samples::from_count(desc.sample_count.max(1)).ok()?,
        mode: mode_of(desc)?,
    };
    surface.validate().ok()?;
    Some(surface)
}

/// What `desc` takes in console memory; `None` for a description with no
/// size (an unknown dimension or format, a zero size, an alignment that is
/// not a power of two).
#[must_use]
pub(crate) fn footprint(desc: &ResourceDesc) -> Option<Footprint> {
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return None;
    }
    if desc.dimension != BUFFER
        && let Some(surface) = surface(desc)
        && let Ok(layout) = Layout::new(&surface)
    {
        let (_, _, has_stencil) = texture_element(desc.format)?;
        let stencil = if has_stencil {
            Some(stencil_plane(&surface, &layout)?)
        } else {
            None
        };
        let end = stencil.as_ref().map_or(Some(layout.size()), |(plane, l)| {
            plane.offset.checked_add(l.size())
        })?;
        let planes = stencil
            .as_ref()
            .map_or(layout.alignment(), |(_, l)| l.alignment());
        let alignment = desc.alignment.max(layout.alignment()).max(planes);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(Footprint {
            size: end.checked_next_multiple_of(alignment)?,
            alignment,
            surface: Some(surface),
            stencil: stencil.map(|(plane, _)| plane),
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        packed_bytes(desc)?
    };
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if bytes == 0 || !alignment.is_power_of_two() {
        return None;
    }
    Some(Footprint {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
        surface: None,
        stencil: None,
    })
}

/// The stencil plane of a texture whose depth plane is `depth`, laid out
/// as `layout`, and the stencil plane's layout; `None` when it has none.
fn stencil_plane(depth: &SurfaceDesc, layout: &Layout) -> Option<(StencilPlane, Layout)> {
    let surface = SurfaceDesc {
        element: ElementBytes::B1,
        texels: ElementTexels::One,
        ..*depth
    };
    let plane = Layout::new(&surface).ok()?;
    let offset = layout.size().checked_next_multiple_of(plane.alignment())?;
    Some((StencilPlane { offset, surface }, plane))
}

/// Every mip of every slice and sample of texture `desc`, packed.
fn packed_bytes(desc: &ResourceDesc) -> Option<u64> {
    if !matches!(desc.dimension, TEXTURE_1D | TEXTURE_2D | TEXTURE_3D) {
        return None;
    }
    let (element, block) = element(desc.format)?;
    let (element, block) = (u64::from(element), u64::from(block));
    let (depth, slices) = if desc.dimension == TEXTURE_3D {
        (u64::from(desc.depth_or_array_size), 1)
    } else {
        (1, u64::from(desc.depth_or_array_size).max(1))
    };
    let mut chain = 0u64;
    for mip in 0..mip_count(desc).min(vi_formats::MAX_MIPS) {
        let w = (desc.width >> mip).max(1).div_ceil(block);
        let h = (u64::from(desc.height) >> mip).max(1).div_ceil(block);
        let d = (depth >> mip).max(1);
        chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
    }
    chain
        .checked_mul(slices)?
        .checked_mul(u64::from(desc.sample_count.max(1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(width: u64, height: u32, format: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: TEXTURE_2D,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            ..ResourceDesc::default()
        }
    }

    #[test]
    fn a_buffer_takes_its_width_in_64_kib_pages() {
        let desc = ResourceDesc {
            dimension: BUFFER,
            width: 100,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count: 1,
            ..ResourceDesc::default()
        };
        let f = footprint(&desc).unwrap();
        assert_eq!((f.size, f.alignment, f.surface), (KIB_64, KIB_64, None));
        assert!(footprint(&ResourceDesc { width: 0, ..desc }).is_none());
        assert!(
            footprint(&ResourceDesc {
                alignment: 3,
                ..desc
            })
            .is_none()
        );
    }

    #[test]
    fn a_texture_takes_its_console_layout() {
        // 256x256 RGBA8 (DXGI 28), the library's pick: 4KB_S.
        let desc = texture(256, 256, 28);
        let f = footprint(&desc).unwrap();
        let surface = f.surface.unwrap();
        assert_eq!(surface.mode, SwizzleMode::Sw4kbS);
        let layout = Layout::new(&surface).unwrap();
        assert!(f.size >= 256 * 256 * 4 && f.size >= layout.size());
        assert_eq!(f.size % f.alignment, 0);
        let target = ResourceDesc {
            flags: FLAG_RENDER_TARGET,
            ..desc
        };
        assert_eq!(mode_of(&target), Some(SwizzleMode::Sw64kbRX));
        let named = ResourceDesc {
            layout: 0x100 | 0x1b,
            ..desc
        };
        assert_eq!(mode_of(&named), Some(SwizzleMode::Sw64kbRX));
        assert_eq!(mode_of(&ResourceDesc { layout: 7, ..desc }), None);
    }

    #[test]
    fn textures_without_a_layout_are_packed_and_mips_default_to_the_chain() {
        // A layout field that names no mode.
        let desc = ResourceDesc {
            layout: 7,
            ..texture(64, 64, 28)
        };
        let f = footprint(&desc).unwrap();
        assert_eq!((f.size, f.surface, f.stencil), (KIB_64, None, None));
        assert_eq!(
            mip_count(&ResourceDesc {
                mip_levels: 0,
                ..desc
            }),
            7
        );
        assert!(element(0).is_none() && element(130).is_none());
        assert_eq!(element(71), Some((8, 4)), "BC1");
    }

    fn depth_target(width: u64, height: u32, format: u32) -> ResourceDesc {
        ResourceDesc {
            flags: FLAG_DEPTH,
            ..texture(width, height, format)
        }
    }

    #[test]
    fn a_depth_format_with_stencil_is_a_depth_plane_and_a_stencil_plane_after_it() {
        // 32-bit float depth with stencil, the library's pick: 64KB_Z_X,
        // 4-byte depth in 128x128 blocks, 1-byte stencil in 256x256.
        let f = footprint(&depth_target(1920, 1080, 20)).unwrap();
        let depth = f.surface.unwrap();
        assert_eq!(depth.mode, SwizzleMode::Sw64kbZX);
        assert_eq!(depth.element, ElementBytes::B4);
        let stencil = f.stencil.unwrap();
        assert_eq!(stencil.surface.element, ElementBytes::B1);
        assert_eq!(stencil.offset, 1920 * 1152 * 4);
        assert_eq!(f.size, stencil.offset + 2048 * 1280);
        assert_eq!(f.alignment, KIB_64);
        // A 3840x2160 target takes 4 + 1 bytes a texel, not PC's 8.
        let f = footprint(&depth_target(3840, 2160, 20)).unwrap();
        assert_eq!(f.stencil.unwrap().offset, 3840 * 2176 * 4);
        assert_eq!(f.size, 3840 * 2176 * 4 + 3840 * 2304);
        // The console's 16-bit depth: 2-byte depth, then stencil.
        let f = footprint(&depth_target(1920, 1080, 118)).unwrap();
        assert_eq!(f.surface.unwrap().element, ElementBytes::B2);
        assert!(f.stencil.is_some());
        assert!(
            footprint(&depth_target(1920, 1080, 40))
                .unwrap()
                .stencil
                .is_none()
        );
    }

    #[test]
    fn depth_planes_agree_with_the_xg_library() {
        for format in [19, 20, 21, 22, 40, 44, 45, 46, 47, 55, 118, 119, 120] {
            for (width, height, mips) in [(1920, 1080, 1), (3840, 2160, 1), (512, 512, 10)] {
                let desc = ResourceDesc {
                    mip_levels: mips,
                    ..depth_target(width, height, format)
                };
                let ours = footprint(&desc).unwrap();
                let xg = vi_hle::xg::texture(&vi_hle::xg::ResourceDesc {
                    dimension: desc.dimension,
                    alignment: desc.alignment,
                    width: desc.width,
                    height: desc.height,
                    depth_or_array: desc.depth_or_array_size,
                    mips: desc.mip_levels,
                    format: desc.format,
                    samples: desc.sample_count,
                    quality: desc.sample_quality,
                    layout: desc.layout,
                    flags: desc.flags,
                })
                .unwrap();
                let what = format!("format {format}, {width}x{height}, {mips} mips");
                let planes: Vec<u64> = xg.planes.iter().map(|p| p.offset).collect();
                let ours_planes: Vec<u64> = core::iter::once(0)
                    .chain(ours.stencil.map(|s| s.offset))
                    .collect();
                assert_eq!(ours_planes, planes, "{what}");
                assert_eq!(ours.size, xg.size.next_multiple_of(xg.alignment), "{what}");
                assert_eq!(ours.alignment, xg.alignment, "{what}");
            }
        }
    }
}
