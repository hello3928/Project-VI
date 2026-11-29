//! The console's `DXGI_FORMAT` numbers as the host takes them.
//!
//! The console numbers its formats as PC does, and adds a few: 116 and
//! 117 (10-bit float colour), 118 to 120 (16-bit depth with 8-bit stencil
//! in two planes), 189 to 191 (as the old runtime found them,
//! `crates/pvi-gpu/src/resource.rs`). The depth formats become PC's
//! 32-bit float depth with stencil (20, 21, 22), which hold at least as
//! much: their 16-bit depth plane widens to 32-bit floats
//! ([`Widening::Depth16`]), their stencil plane is PC's. The others pass
//! unchanged, so D3D12 refuses what uses them, and that is logged where
//! it happens, except as follows.
//!
//! **Depth with stencil** is two planes on the console as on PC (depth
//! 4 bytes an element, 2 for the console's 16-bit depth, then a one-byte
//! stencil plane, `crate::xbox::layout`), so a host texture of PC's
//! two-plane formats holds the title's planes one for one. PC's `X8X24`
//! padding of 32-bit depth with stencil is never in title memory.
//!
//! **Wider formats.** The console renders to and writes every format; a
//! PC may not (an RTX 3060 makes `B5G5R5A1` render targets but cannot
//! write them through unordered access views, and cannot render to
//! `B4G4R4A4` at all), and has no 10-bit float colour formats. A texture
//! of such a format is held in a wider host format that holds every value
//! of the title's ([`WIDER`], `crate::widen`): when the host cannot make
//! the format at all, or, for a texture the GPU renders to or writes,
//! cannot both render to it and write it. The rule depends on the format
//! alone, never on one texture's uses, so render target views and
//! pipelines name the same wider format ([`target_format`]). Views read
//! textures in the texture's own format (`crate::xbox::image_views`), so
//! they follow. Values the title's format would round are kept more
//! finely, and an alpha of one bit keeps its fraction.

use crate::device::TextureFormats;
use crate::widen::Widening;

/// Console formats a host texture may hold wider: the console's (as the
/// host numbers it), the wider host format, and how texels widen.
const WIDER: [(u32, u32, Widening); 5] = [
    (85, 28, Widening::B5G6R5),
    (86, 28, Widening::B5G5R5A1),
    (115, 28, Widening::B4G4R4A4),
    (116, 10, Widening::Float7e3),
    (117, 10, Widening::Float6e4),
];

/// The wider format host format `format` is held in, and how its texels
/// widen, on a host whose textures can be `textures`: when the host cannot
/// make it, or, for a texture rendered to or written (`target`), cannot
/// both render to it and write it.
fn wider(format: u32, target: bool, textures: &TextureFormats) -> Option<(u32, Widening)> {
    let &(_, wide, widening) = WIDER.iter().find(|w| w.0 == format)?;
    let short = !textures.made(format)
        || (target && !(textures.rendered(format) && textures.written(format)));
    short.then_some((wide, widening))
}

/// The format a host texture of console `format` is made in, on a host
/// whose textures can be `textures`, and how its texels widen if wider: a
/// depth texture is typeless ([`resource_format`]); the console's 16-bit
/// depth widens to 32-bit float depth; a texture the GPU renders to or
/// writes (`target`) is wider when [`target_format`] is.
#[must_use]
pub(crate) fn texture_format(
    format: u32,
    depth: bool,
    target: bool,
    textures: &TextureFormats,
) -> (u32, Option<Widening>) {
    let depth16 = CONSOLE_DEPTH16
        .contains(&format)
        .then_some(Widening::Depth16);
    if depth {
        return (resource_format(format, true), depth16);
    }
    if depth16.is_some() {
        return (host_format(format), depth16);
    }
    let host = host_format(format);
    wider(host, target, textures).map_or((host, None), |(wide, how)| (wide, Some(how)))
}

/// The format a render target view, or a pipeline's render target, of
/// console `format` takes on a host whose textures can be `textures`: the
/// wider format the textures it renders to are held in, if any.
#[must_use]
pub(crate) fn target_format(format: u32, textures: &TextureFormats) -> u32 {
    let host = host_format(format);
    wider(host, true, textures).map_or(host, |(wide, _)| wide)
}

/// The console's 16-bit depth formats with stencil.
const CONSOLE_DEPTH16: [u32; 3] = [118, 119, 120];

/// The host format number for the console's `format`.
#[must_use]
pub(crate) fn host_format(format: u32) -> u32 {
    match format {
        118 => 20,
        119 => 21,
        120 => 22,
        other => other,
    }
}

/// Depth formats, their typeless resource formats, and the formats
/// shaders read them as: depth 32 with stencil, 32, 24 with stencil, 16.
const DEPTH: [(u32, u32, u32); 4] = [(20, 19, 21), (40, 39, 41), (45, 44, 46), (55, 53, 56)];

/// The format a host texture of console `format` is made in: a depth
/// texture is typeless, so that it can be both a depth target and read.
#[must_use]
pub(crate) fn resource_format(format: u32, depth: bool) -> u32 {
    let host = host_format(format);
    if !depth {
        return host;
    }
    DEPTH.iter().find(|d| d.0 == host).map_or(host, |d| d.1)
}

/// The format a depth target view of a resource of `format` takes.
#[must_use]
pub(crate) fn depth_view_format(format: u32) -> u32 {
    let host = host_format(format);
    DEPTH.iter().find(|d| d.1 == host).map_or(host, |d| d.0)
}

/// The format a shader view of a resource of `format` takes.
#[must_use]
pub(crate) fn read_view_format(format: u32) -> u32 {
    DEPTH
        .iter()
        .find(|d| d.1 == format || d.0 == format)
        .map_or(format, |d| d.2)
}

/// sRGB colour formats a texture written through unordered access views
/// may have: the format, the typeless format of its group, and the UNORM
/// format of the group.
const SRGB: [(u32, u32, u32); 2] = [(29, 27, 28), (91, 90, 87)];

/// For a texture of host `format` the GPU writes through unordered access
/// views: the typeless format it is made in, the format its other views
/// read it in and the format its unordered access views write it in,
/// when `format` is sRGB, which D3D12 refuses unordered access views of
/// (the device is removed). The writes are taken as UNORM: values are
/// stored as the program writes them, with no sRGB encoding.
#[must_use]
pub(crate) fn written_srgb(format: u32) -> Option<(u32, u32, u32)> {
    SRGB.iter()
        .find(|s| s.0 == format)
        .map(|&(srgb, typeless, unorm)| (typeless, srgb, unorm))
}

/// The integer formats (unsigned and signed), which D3D12 does not blend.
const INTEGER: [u32; 21] = [
    3, 4, 7, 8, 12, 14, 17, 18, 25, 30, 32, 36, 38, 42, 43, 50, 52, 57, 59, 62, 64,
];

/// Whether `format` is an integer format, which D3D12 does not blend.
#[must_use]
pub(crate) fn is_integer(format: u32) -> bool {
    INTEGER.contains(&format)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_depth_formats_become_pc_float_depth_and_the_rest_pass() {
        assert_eq!(host_format(118), 20);
        assert_eq!(host_format(120), 22);
        assert_eq!(host_format(28), 28);
        assert!(is_integer(30) && !is_integer(28));
    }

    #[test]
    fn srgb_textures_written_through_views_are_typeless_and_written_as_unorm() {
        assert_eq!(written_srgb(29), Some((27, 29, 28)));
        assert_eq!(written_srgb(91), Some((90, 91, 87)));
        assert_eq!(written_srgb(28), None);
    }

    /// What an RTX 3060 (driver 616.92) reports of the formats this
    /// module widens: `B5G6R5` and `B5G5R5A1` are made and rendered to,
    /// not written; `B4G4R4A4` is only made; the 10-bit floats are not
    /// formats at all. Everything else, every way.
    fn like_an_rtx_3060() -> TextureFormats {
        TextureFormats::ALL
            .without(85, false, false, true)
            .without(86, false, false, true)
            .without(115, false, true, true)
            .without(116, true, true, true)
            .without(117, true, true, true)
    }

    #[test]
    fn targets_of_formats_the_host_cannot_render_to_and_write_are_wider() {
        let host = like_an_rtx_3060();
        assert_eq!(
            texture_format(86, false, true, &host),
            (28, Some(Widening::B5G5R5A1))
        );
        assert_eq!(
            texture_format(115, false, true, &host),
            (28, Some(Widening::B4G4R4A4))
        );
        assert_eq!(
            texture_format(86, false, false, &host),
            (86, None),
            "only sampled"
        );
        assert_eq!(
            texture_format(116, false, false, &host),
            (10, Some(Widening::Float7e3))
        );
        assert_eq!(
            texture_format(117, false, true, &host),
            (10, Some(Widening::Float6e4))
        );
        assert_eq!(texture_format(28, false, true, &host), (28, None));
        assert_eq!(
            texture_format(20, true, true, &host),
            (19, None),
            "depth: typeless"
        );
        assert_eq!(
            texture_format(118, true, true, &host),
            (19, Some(Widening::Depth16)),
            "16-bit depth: typeless 32-bit float depth"
        );
        assert_eq!(
            texture_format(120, false, false, &host).1,
            Some(Widening::Depth16)
        );
        let ideal = TextureFormats::ALL;
        assert_eq!(texture_format(86, false, true, &ideal), (86, None));
    }

    #[test]
    fn render_target_views_and_pipelines_name_the_textures_format() {
        let host = like_an_rtx_3060();
        for format in [85, 86, 115, 116, 117, 28, 10] {
            let texture = texture_format(format, false, true, &host).0;
            assert_eq!(target_format(format, &host), texture, "format {format}");
        }
        assert_eq!(target_format(86, &TextureFormats::ALL), 86);
    }
}
