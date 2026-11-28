//! The title's view and sampler descriptions as the console's descriptor
//! words (GFX10 `V#`, `T#`, `S#`), which `Create*View` and `CreateSampler`
//! write into descriptor heaps in title memory.
//!
//! **The console's contract.** A descriptor is the hardware's own words:
//! the title copies them as bytes and shaders load them as data. Views
//! are described as on PC (`D3D12_*_VIEW_DESC`, `D3D12_SAMPLER_DESC`),
//! of a resource whose GPU address is its memory.
//!
//! **What we do.** Each description becomes a [`ConsoleView`] or
//! [`Sampler`] and is encoded with `encode_view` / `encode_sampler`, so
//! the words in the heap are exactly what `crate::descriptor` decodes on
//! use. A buffer view's base is the resource's address plus its first
//! element; raw and typed views count bytes (stride 0), structured views
//! elements. A constant buffer view is a structured view of 16-byte rows:
//! the title's programs read a constant buffer's rows by index through
//! the descriptor's stride (its menu's vertex program reads a matrix row
//! per vertex that way), which a stride of 0 would turn into row 0 for
//! every index. An image view's swizzle mode is the resource's layout
//! ([`crate::xbox::layout`]), its mip range and slices the view's.
//!
//! **Unknown, and what happens.** DXGI formats with no GFX10 unified
//! number in `crate::descriptor::host`'s table (sRGB, block-compressed,
//! depth and typeless formats) encode as format 0, which means "the
//! resource's own format" to the view maker. Border colours other than
//! the three fixed ones become border type 3 (the console's table), which
//! the host reads as transparent black. Multisampled image views keep
//! their sample count in the resource only.

use crate::descriptor::host::dxgi_format;
use crate::descriptor::{
    BufferView, Channel, ConsoleView, DecodeError, Format, ImageKind, ImageView, Sampler,
    SamplerWords, Swizzle, ViewWords, Wrap, decode_sampler, encode_sampler, encode_view,
};
use crate::xbox::layout::{self, ResourceDesc};

/// `D3D12_SHADER_RESOURCE_VIEW_DESC`, as words: format, dimension,
/// component mapping, padding, then the dimension's fields from word 4.
pub(crate) type SrvDesc = [u32; 10];
/// `D3D12_UNORDERED_ACCESS_VIEW_DESC`, as words: format, dimension, then
/// the dimension's fields from word 2.
pub(crate) type UavDesc = [u32; 10];
/// `D3D12_SAMPLER_DESC`, as words.
pub(crate) type SamplerDesc = [u32; 13];

/// `D3D12_BUFFER_SRV_FLAG_RAW` and `D3D12_BUFFER_UAV_FLAG_RAW`.
const RAW: u32 = 1;

/// The identity component mapping.
const IDENTITY_MAPPING: u32 = 0x1688;

/// What a view is of: a resource's address and description.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Viewed {
    /// The resource's first byte.
    pub(crate) address: u64,
    /// Its description.
    pub(crate) desc: ResourceDesc,
}

/// The GFX10 unified format of DXGI format `dxgi`, or 0 ("the resource's
/// own") when the table has none.
#[must_use]
pub(crate) fn unified_format(dxgi: u32) -> Format {
    let found = (1u16..128).find(|&n| {
        dxgi_format(Format(n)).is_some_and(|f| u32::try_from(f.0).is_ok_and(|f| f == dxgi))
    });
    Format(found.unwrap_or(0))
}

/// D3D12 component mapping `mapping` as destination selects.
#[must_use]
pub(crate) fn swizzle_of(mapping: u32) -> Swizzle {
    let channel = |at: u32| match mapping >> (at * 3) & 7 {
        0 => Channel::X,
        1 => Channel::Y,
        2 => Channel::Z,
        3 => Channel::W,
        5 => Channel::One,
        _ => Channel::Zero,
    };
    Swizzle([channel(0), channel(1), channel(2), channel(3)])
}

/// A buffer view's words: `first` elements of `stride` bytes in, `count`
/// of them, raw (stride 0, `format` 0), typed (stride 0, a format) or
/// structured.
fn buffer(
    address: u64,
    first: u64,
    count: u32,
    stride: u32,
    format: u32,
    raw: bool,
) -> ConsoleView {
    let (element, records_stride, format) = if raw {
        (4, 0, Format(20))
    } else if stride != 0 {
        (stride, stride, Format(22))
    } else {
        let bytes = layout::element(format).map_or(4, |(b, _)| b);
        (bytes, 0, unified_format(format))
    };
    let base = address.saturating_add(first.saturating_mul(u64::from(element)));
    let records = if records_stride == 0 {
        count.saturating_mul(element)
    } else {
        count
    };
    ConsoleView::Buffer(BufferView {
        base,
        stride: records_stride,
        records,
        format,
        swizzle: Swizzle::IDENTITY,
        swizzle_bits: 0,
        index_stride: 0,
        add_tid: false,
        oob_select: if records_stride == 0 { 3 } else { 0 },
    })
}

/// The bytes of one constant buffer row, the element a constant buffer
/// view counts in.
const CONSTANT_ROW_BYTES: u32 = 16;

/// A constant buffer view's words: `size` bytes at `address`, as rows of
/// [`CONSTANT_ROW_BYTES`] (a structured view of that stride), so that a
/// program reading a row by index (`buffer_load_dwordx4 ... idxen`, which
/// multiplies the index by the descriptor's stride) reads that row.
///
/// # Errors
/// [`DecodeError::FieldOverflow`] for an address past 48 bits.
pub(crate) fn constant_buffer(address: u64, size: u32) -> Result<ViewWords, DecodeError> {
    if address == 0 && size == 0 {
        return Ok([0; 8]);
    }
    let rows = size.div_ceil(CONSTANT_ROW_BYTES);
    encode_view(&buffer(address, 0, rows, CONSTANT_ROW_BYTES, 0, false))
}

/// An image view's mip range, slices and kind.
#[derive(Clone, Copy, Debug)]
struct Range {
    kind: ImageKind,
    first_mip: u32,
    mips: u32,
    first_slice: u32,
    slices: u32,
}

/// An image view's words of `of`, viewing `range` in `dxgi` (0: the
/// resource's format) with `mapping`.
fn image(of: &Viewed, dxgi: u32, mapping: u32, range: Range) -> Option<ConsoleView> {
    let desc = &of.desc;
    let total = layout::mip_count(desc);
    let last = range
        .first_mip
        .saturating_add(range.mips.min(total).max(1) - 1)
        .min(total.saturating_sub(1));
    let depth = if desc.dimension == layout::TEXTURE_3D {
        u32::from(desc.depth_or_array_size).max(1)
    } else {
        range.first_slice.saturating_add(range.slices.max(1))
    };
    let format = if dxgi == 0 { desc.format } else { dxgi };
    Some(ConsoleView::Image(ImageView {
        base: of.address,
        format: unified_format(format),
        width: u32::try_from(desc.width).ok()?.max(1),
        height: desc.height.max(1),
        depth,
        kind: range.kind,
        base_level: u8::try_from(range.first_mip).ok()?,
        last_level: u8::try_from(last).ok()?,
        swizzle: swizzle_of(mapping),
        tiling: layout::mode_of(desc)?,
        base_array: range.first_slice,
        min_lod: 0,
        max_mip: u8::try_from(total.saturating_sub(1)).ok()?,
        extra: [0; 3],
    }))
}

/// The view a resource has without a description: all of it.
fn whole(of: &Viewed) -> Option<ConsoleView> {
    let desc = &of.desc;
    if desc.dimension == layout::BUFFER {
        let count = u32::try_from(desc.width / 4).ok()?;
        return Some(buffer(of.address, 0, count, 0, 0, true));
    }
    let arrayed = u32::from(desc.depth_or_array_size).max(1);
    let kind = match (desc.dimension, arrayed > 1) {
        (2, false) => ImageKind::Tex1d,
        (2, true) => ImageKind::Tex1dArray,
        (3, false) => ImageKind::Tex2d,
        (3, true) => ImageKind::Tex2dArray,
        _ => ImageKind::Tex3d,
    };
    let slices = if kind == ImageKind::Tex3d { 1 } else { arrayed };
    let range = Range {
        kind,
        first_mip: 0,
        mips: u32::MAX,
        first_slice: 0,
        slices,
    };
    image(of, 0, IDENTITY_MAPPING, range)
}

/// The image range of an SRV of dimension `dimension`, whose fields start
/// at `f` (word 4 of the description).
fn srv_range(dimension: u32, f: &[u32]) -> Option<Range> {
    let range = |kind, first_mip, mips, first_slice, slices| Range {
        kind,
        first_mip,
        mips,
        first_slice,
        slices,
    };
    Some(match dimension {
        2 => range(ImageKind::Tex1d, f[0], f[1], 0, 1),
        3 => range(ImageKind::Tex1dArray, f[0], f[1], f[2], f[3]),
        4 => range(ImageKind::Tex2d, f[0], f[1], 0, 1),
        5 => range(ImageKind::Tex2dArray, f[0], f[1], f[2], f[3]),
        6 => range(ImageKind::Tex2dMsaa, 0, 1, 0, 1),
        7 => range(ImageKind::Tex2dMsaaArray, 0, 1, f[0], f[1]),
        8 => range(ImageKind::Tex3d, f[0], f[1], 0, 1),
        9 => range(ImageKind::Cube, f[0], f[1], 0, 6),
        10 => range(ImageKind::Cube, f[0], f[1], f[2], f[3].saturating_mul(6)),
        _ => return None,
    })
}

/// The words of a shader resource view of `of` (none: a null view)
/// described by `desc` (none: the whole resource).
///
/// # Errors
/// [`DecodeError::FieldOverflow`] for a view that does not fit the words.
pub(crate) fn shader_resource(
    of: Option<&Viewed>,
    desc: Option<&SrvDesc>,
) -> Result<ViewWords, DecodeError> {
    let Some(of) = of else {
        return Ok([0; 8]);
    };
    let view = match desc {
        None => whole(of),
        Some(d) if d[1] == 1 => {
            let first = u64::from(d[4]) | u64::from(d[5]) << 32;
            Some(buffer(of.address, first, d[6], d[7], d[0], d[8] & RAW != 0))
        }
        Some(d) => srv_range(d[1], &d[4..]).and_then(|r| image(of, d[0], d[2], r)),
    };
    encode_view(&view.unwrap_or(ConsoleView::Null))
}

/// The image range of a UAV of dimension `dimension`, whose fields start
/// at `f` (word 2 of the description).
fn uav_range(dimension: u32, f: &[u32]) -> Option<Range> {
    let at_mip = |kind, mip, first_slice, slices| Range {
        kind,
        first_mip: mip,
        mips: 1,
        first_slice,
        slices,
    };
    Some(match dimension {
        2 => at_mip(ImageKind::Tex1d, f[0], 0, 1),
        3 => at_mip(ImageKind::Tex1dArray, f[0], f[1], f[2]),
        4 => at_mip(ImageKind::Tex2d, f[0], 0, 1),
        5 => at_mip(ImageKind::Tex2dArray, f[0], f[1], f[2]),
        8 => at_mip(ImageKind::Tex3d, f[0], 0, 1),
        _ => return None,
    })
}

/// The words of an unordered access view of `of` (none: a null view)
/// described by `desc` (none: the whole resource).
///
/// # Errors
/// As [`shader_resource`].
pub(crate) fn unordered_access(
    of: Option<&Viewed>,
    desc: Option<&UavDesc>,
) -> Result<ViewWords, DecodeError> {
    let Some(of) = of else {
        return Ok([0; 8]);
    };
    let view = match desc {
        None => whole(of),
        Some(d) if d[1] == 1 => {
            let first = u64::from(d[2]) | u64::from(d[3]) << 32;
            Some(buffer(of.address, first, d[4], d[5], d[0], d[8] & RAW != 0))
        }
        Some(d) => uav_range(d[1], &d[2..]).and_then(|r| image(of, d[0], IDENTITY_MAPPING, r)),
    };
    encode_view(&view.unwrap_or(ConsoleView::Null))
}

/// D3D12's addressing mode `mode` as GFX10's.
fn wrap(mode: u32) -> Wrap {
    match mode {
        2 => Wrap::Mirror,
        3 => Wrap::ClampToEdge,
        4 => Wrap::ClampToBorder,
        5 => Wrap::MirrorOnceToEdge,
        _ => Wrap::Repeat,
    }
}

/// `value` in unsigned 4.8 fixed point, clamped to 12 bits.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the clamp keeps the value in 0..=4095"
)]
fn lod(value: f32) -> u16 {
    ((value.clamp(0.0, 15.996) * 256.0).round() as u16).min(0xFFF)
}

/// `value` in signed 5.8 fixed point, clamped to 14 bits.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the clamp keeps the value within 14 signed bits"
)]
fn bias(value: f32) -> i16 {
    (value.clamp(-16.0, 15.996) * 256.0).round() as i16
}

/// The words of D3D12 sampler `desc`.
///
/// # Errors
/// [`DecodeError::FieldOverflow`] never for values clamped here; kept for
/// the encoder's contract.
pub(crate) fn sampler(desc: &SamplerDesc) -> Result<SamplerWords, DecodeError> {
    let filter = desc[0];
    let float = |at: usize| f32::from_bits(desc[at]);
    let mut s: Sampler = decode_sampler(&[0; 4]);
    let anisotropic = filter & 0x40 != 0;
    let linear = |bit: u32| u8::from(filter >> bit & 1 != 0);
    (s.min_filter, s.mag_filter) = if anisotropic {
        (2, 2)
    } else {
        (linear(4), linear(2))
    };
    s.mip_filter = 1 + linear(0);
    let reduction = filter >> 7 & 3;
    s.compare = if reduction == 1 {
        u8::try_from(desc[6].clamp(1, 8) - 1).unwrap_or(0)
    } else {
        0
    };
    s.filter_mode = match reduction {
        2 => 1,
        3 => 2,
        _ => 0,
    };
    s.wrap = [wrap(desc[1]), wrap(desc[2]), wrap(desc[3])];
    s.max_aniso_log2 = u8::try_from(desc[5].clamp(1, 16).ilog2()).unwrap_or(0);
    s.lod_bias = bias(float(4));
    s.min_lod = lod(float(11));
    s.max_lod = lod(float(12));
    let border = [float(7), float(8), float(9), float(10)];
    s.border_type = match border {
        [0.0, 0.0, 0.0, 0.0] => 0,
        [0.0, 0.0, 0.0, 1.0] => 1,
        [1.0, 1.0, 1.0, 1.0] => 2,
        _ => 3,
    };
    encode_sampler(&s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::decode_view;
    use vi_formats::SwizzleMode;

    fn texture(width: u64, height: u32, mips: u16, format: u32) -> Viewed {
        Viewed {
            address: 0x2_0000_0000,
            desc: ResourceDesc {
                dimension: 3,
                width,
                height,
                depth_or_array_size: 1,
                mip_levels: mips,
                format,
                sample_count: 1,
                ..ResourceDesc::default()
            },
        }
    }

    #[test]
    fn a_structured_buffer_view_starts_at_its_first_element() {
        let of = Viewed {
            address: 0x1_0000_0000,
            desc: ResourceDesc {
                dimension: 1,
                width: 4096,
                ..ResourceDesc::default()
            },
        };
        let desc: SrvDesc = [0, 1, IDENTITY_MAPPING, 0, 4, 0, 10, 16, 0, 0];
        let words = shader_resource(Some(&of), Some(&desc)).unwrap();
        let ConsoleView::Buffer(b) = decode_view(&words).unwrap() else {
            panic!("a buffer view");
        };
        assert_eq!((b.base, b.stride, b.records), (0x1_0000_0040, 16, 10));
        let raw: SrvDesc = [0, 1, IDENTITY_MAPPING, 0, 2, 0, 8, 0, RAW, 0];
        let words = shader_resource(Some(&of), Some(&raw)).unwrap();
        let ConsoleView::Buffer(b) = decode_view(&words).unwrap() else {
            panic!("a buffer view");
        };
        assert_eq!((b.base, b.stride, b.records), (0x1_0000_0008, 0, 32));
    }

    #[test]
    fn a_texture_view_keeps_its_mips_swizzle_and_layout() {
        // 2D, mips 1 to 2 of 4, BGRA-like mapping (Z Y X 1).
        let of = texture(256, 128, 4, 28);
        let mapping = 2 | 1 << 3 | 5 << 9 | 1 << 12;
        let desc: SrvDesc = [28, 4, mapping, 0, 1, 2, 0, 0, 0, 0];
        let words = shader_resource(Some(&of), Some(&desc)).unwrap();
        let ConsoleView::Image(i) = decode_view(&words).unwrap() else {
            panic!("an image view");
        };
        assert_eq!(
            (i.width, i.height, i.base_level, i.last_level),
            (256, 128, 1, 2)
        );
        assert_eq!(i.max_mip, 3);
        assert_eq!(i.tiling, SwizzleMode::Sw4kbS);
        assert_eq!(i.kind, ImageKind::Tex2d);
        assert_eq!(i.swizzle.0[0], Channel::Z);
        assert_eq!(i.swizzle.0[3], Channel::One);
        assert_eq!(i.format, Format(56), "RGBA8 unorm");
    }

    #[test]
    fn formats_without_a_unified_number_mean_the_resources_own() {
        assert_eq!(unified_format(2), Format(77), "RGBA32 float");
        assert_eq!(unified_format(71), Format(0), "BC1: none");
        let of = texture(64, 64, 1, 71);
        let words = unordered_access(Some(&of), None).unwrap();
        let ConsoleView::Image(i) = decode_view(&words).unwrap() else {
            panic!("an image view");
        };
        assert_eq!(i.format, Format(0));
    }

    #[test]
    fn null_resources_and_constant_buffers_encode_as_the_console_does() {
        assert_eq!(shader_resource(None, None).unwrap(), [0; 8]);
        assert_eq!(constant_buffer(0, 0).unwrap(), [0; 8]);
        let words = constant_buffer(0x3_0000_0100, 256).unwrap();
        let ConsoleView::Buffer(b) = decode_view(&words).unwrap() else {
            panic!("a buffer view");
        };
        assert_eq!(
            (b.base, b.records, b.stride),
            (0x3_0000_0100, 16, 16),
            "16-byte rows, counted"
        );
        let odd = constant_buffer(0x3_0000_0100, 40).unwrap();
        let ConsoleView::Buffer(b) = decode_view(&odd).unwrap() else {
            panic!("a buffer view");
        };
        assert_eq!(b.records, 3, "a part row is a row");
    }

    #[test]
    fn samplers_keep_filters_addressing_lods_and_comparison() {
        let mut desc: SamplerDesc = [0; 13];
        desc[0] = 0x95; // comparison, min/mag/mip linear
        desc[1..4].copy_from_slice(&[1, 3, 4]);
        desc[5] = 16;
        desc[6] = 3; // less-equal... D3D12_COMPARISON_FUNC_EQUAL
        desc[10] = 1.0f32.to_bits();
        desc[11] = 0.5f32.to_bits();
        desc[12] = f32::MAX.to_bits();
        let s = decode_sampler(&sampler(&desc).unwrap());
        assert_eq!((s.min_filter, s.mag_filter, s.mip_filter), (1, 1, 2));
        assert_eq!(
            s.wrap,
            [Wrap::Repeat, Wrap::ClampToEdge, Wrap::ClampToBorder]
        );
        assert_eq!((s.compare, s.max_aniso_log2), (2, 4));
        assert_eq!((s.min_lod, s.max_lod, s.border_type), (128, 0xFFF, 1));
    }
}
