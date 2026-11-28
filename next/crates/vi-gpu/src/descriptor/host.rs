//! Decoded console descriptors as host D3D12 descriptions: formats,
//! component mappings, samplers, and buffer views of a host buffer.
//!
//! A sampler needs nothing but its words, so it converts whole here. A
//! view also needs the host resource that holds its memory, which the
//! caller resolves (`crate::descriptor::slots::ViewMaker`); this module
//! gives the description for it.
//!
//! What is not exact, and what happens then:
//! - Formats: the GFX10 numbers 1 to 77 (the unified formats buffers and
//!   images share, numbered as LLVM's `UfmtGFX10` and the old runtime's
//!   shader translator, `crates/pvi-shader`, have them) map to DXGI where
//!   DXGI has the format. Image-only formats (sRGB, block-compressed,
//!   depth) are not mapped yet: [`dxgi_format`] says `None` and the slot
//!   gets a null view.
//! - Half-border and mirror-once-to-border addressing have no D3D12 mode:
//!   they become clamp and mirror once, the nearest behaviour.
//! - A border colour from the console's border colour table reads as
//!   transparent black until that table is implemented.
//! - A sampler with a comparison function other than "never" is a
//!   comparison sampler: GFX10 compares only in `sample_c`, which
//!   translated shaders emit as `SampleCmp`, the one place D3D12 uses it.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BUFFER_SRV, D3D12_BUFFER_SRV_FLAG_NONE, D3D12_BUFFER_SRV_FLAG_RAW, D3D12_BUFFER_UAV,
    D3D12_BUFFER_UAV_FLAG_NONE, D3D12_BUFFER_UAV_FLAG_RAW, D3D12_COMPARISON_FUNC, D3D12_FILTER,
    D3D12_SAMPLER_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
    D3D12_SRV_DIMENSION_BUFFER, D3D12_TEXTURE_ADDRESS_MODE, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8_SINT, DXGI_FORMAT_R8_SNORM, DXGI_FORMAT_R8_UINT,
    DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_SINT, DXGI_FORMAT_R8G8_SNORM, DXGI_FORMAT_R8G8_UINT,
    DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8B8A8_SINT, DXGI_FORMAT_R8G8B8A8_SNORM,
    DXGI_FORMAT_R8G8B8A8_UINT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UINT,
    DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16_FLOAT,
    DXGI_FORMAT_R16_SINT, DXGI_FORMAT_R16_SNORM, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16_UNORM,
    DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16_SINT, DXGI_FORMAT_R16G16_SNORM,
    DXGI_FORMAT_R16G16_UINT, DXGI_FORMAT_R16G16_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_FORMAT_R16G16B16A16_SINT, DXGI_FORMAT_R16G16B16A16_SNORM, DXGI_FORMAT_R16G16B16A16_UINT,
    DXGI_FORMAT_R16G16B16A16_UNORM, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_SINT,
    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_FLOAT,
    DXGI_FORMAT_R32G32_SINT, DXGI_FORMAT_R32G32_UINT, DXGI_FORMAT_R32G32B32_FLOAT,
    DXGI_FORMAT_R32G32B32_SINT, DXGI_FORMAT_R32G32B32_UINT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    DXGI_FORMAT_R32G32B32A32_SINT, DXGI_FORMAT_R32G32B32A32_UINT, DXGI_FORMAT_UNKNOWN,
};

use crate::descriptor::decode::{BufferView, Channel, Format, Sampler, Swizzle, Wrap};

/// GFX10 unified format numbers and their DXGI formats, sorted by number.
/// Scaled formats (integers read as floats) have no DXGI format.
const FORMATS: [(u16, DXGI_FORMAT); 42] = [
    (1, DXGI_FORMAT_R8_UNORM),
    (2, DXGI_FORMAT_R8_SNORM),
    (5, DXGI_FORMAT_R8_UINT),
    (6, DXGI_FORMAT_R8_SINT),
    (7, DXGI_FORMAT_R16_UNORM),
    (8, DXGI_FORMAT_R16_SNORM),
    (11, DXGI_FORMAT_R16_UINT),
    (12, DXGI_FORMAT_R16_SINT),
    (13, DXGI_FORMAT_R16_FLOAT),
    (14, DXGI_FORMAT_R8G8_UNORM),
    (15, DXGI_FORMAT_R8G8_SNORM),
    (18, DXGI_FORMAT_R8G8_UINT),
    (19, DXGI_FORMAT_R8G8_SINT),
    (20, DXGI_FORMAT_R32_UINT),
    (21, DXGI_FORMAT_R32_SINT),
    (22, DXGI_FORMAT_R32_FLOAT),
    (23, DXGI_FORMAT_R16G16_UNORM),
    (24, DXGI_FORMAT_R16G16_SNORM),
    (27, DXGI_FORMAT_R16G16_UINT),
    (28, DXGI_FORMAT_R16G16_SINT),
    (29, DXGI_FORMAT_R16G16_FLOAT),
    // 10_11_11: 11, 11 and 10 bits from the lowest up.
    (36, DXGI_FORMAT_R11G11B10_FLOAT),
    // 2_10_10_10: 10, 10, 10 and 2 bits from the lowest up.
    (50, DXGI_FORMAT_R10G10B10A2_UNORM),
    (54, DXGI_FORMAT_R10G10B10A2_UINT),
    (56, DXGI_FORMAT_R8G8B8A8_UNORM),
    (57, DXGI_FORMAT_R8G8B8A8_SNORM),
    (60, DXGI_FORMAT_R8G8B8A8_UINT),
    (61, DXGI_FORMAT_R8G8B8A8_SINT),
    (62, DXGI_FORMAT_R32G32_UINT),
    (63, DXGI_FORMAT_R32G32_SINT),
    (64, DXGI_FORMAT_R32G32_FLOAT),
    (65, DXGI_FORMAT_R16G16B16A16_UNORM),
    (66, DXGI_FORMAT_R16G16B16A16_SNORM),
    (69, DXGI_FORMAT_R16G16B16A16_UINT),
    (70, DXGI_FORMAT_R16G16B16A16_SINT),
    (71, DXGI_FORMAT_R16G16B16A16_FLOAT),
    (72, DXGI_FORMAT_R32G32B32_UINT),
    (73, DXGI_FORMAT_R32G32B32_SINT),
    (74, DXGI_FORMAT_R32G32B32_FLOAT),
    (75, DXGI_FORMAT_R32G32B32A32_UINT),
    (76, DXGI_FORMAT_R32G32B32A32_SINT),
    (77, DXGI_FORMAT_R32G32B32A32_FLOAT),
];

/// The DXGI format of a GFX10 format number, if this crate maps it.
#[must_use]
pub fn dxgi_format(format: Format) -> Option<DXGI_FORMAT> {
    FORMATS
        .binary_search_by_key(&format.0, |&(n, _)| n)
        .ok()
        .map(|at| FORMATS[at].1)
}

/// Every GFX10 format number this crate maps, with its DXGI format.
pub fn mapped_formats() -> impl Iterator<Item = (Format, DXGI_FORMAT)> {
    FORMATS.iter().map(|&(n, f)| (Format(n), f))
}

/// The bytes of one element of a mapped GFX10 format, and its channels.
#[must_use]
pub fn format_shape(format: Format) -> Option<(u32, usize)> {
    dxgi_format(format)?;
    Some(match format.0 {
        1..=6 => (1, 1),
        7..=13 => (2, 1),
        14..=19 => (2, 2),
        20..=22 => (4, 1),
        23..=29 => (4, 2),
        36 => (4, 3),
        50..=61 => (4, 4),
        62..=64 => (8, 2),
        65..=71 => (8, 4),
        72..=74 => (12, 3),
        _ => (16, 4),
    })
}

/// Whether `swizzle` reads a format of `channels` channels as it is: each
/// of its channels from itself, each missing one as itself or the value a
/// load gives it anyway (0, and 1 for alpha). An unordered access view
/// has no component mapping, so only such views can be written.
#[must_use]
pub fn plain_swizzle(swizzle: Swizzle, channels: usize) -> bool {
    let own = [Channel::X, Channel::Y, Channel::Z, Channel::W];
    let missing = [Channel::Zero, Channel::Zero, Channel::Zero, Channel::One];
    (0..4).all(|at| {
        let c = swizzle.0[at];
        c == own[at] || (at >= channels && c == missing[at])
    })
}

/// The elements of a typed view of `view` whose elements are `element`
/// bytes: records of that size when the stride is 0 (records count
/// bytes), else the records, whose stride must be the element's size.
/// `None` for an empty view or another stride.
#[must_use]
pub fn typed_elements(view: &BufferView, element: u32) -> Option<u32> {
    let elements = match view.stride {
        0 => view.records / element.max(1),
        s if s == element => view.records,
        _ => return None,
    };
    (elements > 0).then_some(elements)
}

/// A typed shader resource view of `elements` elements of `format` from
/// element 0, read through `swizzle`.
#[must_use]
pub fn typed_srv_desc(
    format: DXGI_FORMAT,
    elements: u32,
    swizzle: Swizzle,
) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: component_mapping(swizzle),
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: elements,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
            },
        },
    }
}

/// A typed unordered access view of `elements` elements of `format` from
/// element 0.
#[must_use]
pub fn typed_uav_desc(format: DXGI_FORMAT, elements: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: elements,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    }
}

/// D3D12's `Shader4ComponentMapping` for console destination selects.
#[must_use]
pub fn component_mapping(swizzle: Swizzle) -> u32 {
    let select = |c: Channel| match c {
        Channel::X => 0,
        Channel::Y => 1,
        Channel::Z => 2,
        Channel::W => 3,
        Channel::Zero => 4,
        Channel::One => 5,
    };
    // D3D12_SHADER_COMPONENT_MAPPING_ALWAYS_SET_BIT_AVOIDING_ZEROMEM_MISTAKES.
    let always = 1 << 12;
    (0u32..)
        .zip(swizzle.0)
        .fold(always, |m, (at, c)| m | select(c) << (at * 3))
}

/// A shader resource view of `view` on a host buffer that holds the
/// view's bytes from offset 0: raw (as 32-bit words) when its stride is
/// 0, structured otherwise. `None` for an empty view or a structured view
/// whose records exceed D3D12's 32-bit element count.
#[must_use]
pub fn buffer_srv_desc(view: &BufferView) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    if view.records == 0 {
        return None;
    }
    let (format, elements, stride, flags) = if view.stride == 0 {
        let words = view.records.div_ceil(4);
        (
            DXGI_FORMAT_R32_TYPELESS,
            words,
            0,
            D3D12_BUFFER_SRV_FLAG_RAW,
        )
    } else {
        let stride = view.stride;
        (
            DXGI_FORMAT_UNKNOWN,
            view.records,
            stride,
            D3D12_BUFFER_SRV_FLAG_NONE,
        )
    };
    Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: component_mapping(Swizzle::IDENTITY),
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: elements,
                StructureByteStride: stride,
                Flags: flags,
            },
        },
    })
}

/// A raw unordered access view of `view`'s bytes (as [`buffer_bytes`]
/// counts them) on a host buffer that holds them from offset 0: 32-bit
/// words, whatever the view's stride, since programs read every raw
/// buffer view as an `RWByteAddressBuffer` (`next/docs/shader-abi.md`),
/// which only a raw view (`R32_TYPELESS`, `D3D12_BUFFER_UAV_FLAG_RAW`)
/// can back.
#[must_use]
pub fn buffer_uav_desc(view: &BufferView) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    if view.records == 0 {
        return None;
    }
    let words = u32::try_from(buffer_bytes(view).div_ceil(4)).ok()?;
    Some(D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: words,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    })
}

/// The bytes a buffer view covers: records times stride, or records
/// bytes when the stride is 0.
#[must_use]
pub fn buffer_bytes(view: &BufferView) -> u64 {
    let stride = if view.stride == 0 { 1 } else { view.stride };
    u64::from(view.records) * u64::from(stride)
}

/// The host sampler for a console sampler.
#[must_use]
pub fn sampler_desc(s: &Sampler) -> D3D12_SAMPLER_DESC {
    let min_lod = f32::from(s.min_lod) / 256.0;
    let max_lod = if s.mip_filter == 0 {
        min_lod
    } else {
        f32::from(s.max_lod) / 256.0
    };
    D3D12_SAMPLER_DESC {
        Filter: filter(s),
        AddressU: address(s.wrap[0]),
        AddressV: address(s.wrap[1]),
        AddressW: address(s.wrap[2]),
        MipLODBias: (f32::from(s.lod_bias) / 256.0).clamp(-16.0, 15.99),
        MaxAnisotropy: 1 << s.max_aniso_log2.min(4),
        ComparisonFunc: D3D12_COMPARISON_FUNC(i32::from(s.compare) + 1),
        BorderColor: border(s.border_type),
        MinLOD: min_lod,
        MaxLOD: max_lod,
    }
}

/// D3D12's filter encoding: `min << 4 | mag << 2 | mip`, the reduction in
/// bits 7-8, and bit 6 for anisotropy.
fn filter(s: &Sampler) -> D3D12_FILTER {
    let reduction = match (s.compare, s.filter_mode) {
        (1.., _) => 1,
        (0, 1) => 2,
        (0, 2) => 3,
        _ => 0,
    };
    let anisotropic = s.mag_filter >= 2 || s.min_filter >= 2;
    let basic = if anisotropic {
        0x55
    } else {
        let linear = |f: u8| i32::from(f == 1);
        linear(s.min_filter) << 4 | linear(s.mag_filter) << 2 | i32::from(s.mip_filter == 2)
    };
    D3D12_FILTER(basic | reduction << 7)
}

/// The nearest D3D12 addressing mode.
fn address(wrap: Wrap) -> D3D12_TEXTURE_ADDRESS_MODE {
    D3D12_TEXTURE_ADDRESS_MODE(match wrap {
        Wrap::Repeat => 1,
        Wrap::Mirror => 2,
        Wrap::ClampToEdge | Wrap::ClampHalfBorder => 3,
        Wrap::ClampToBorder => 4,
        Wrap::MirrorOnceToEdge | Wrap::MirrorOnceHalfBorder | Wrap::MirrorOnceToBorder => 5,
    })
}

/// The border colour of a border type.
fn border(kind: u8) -> [f32; 4] {
    match kind {
        1 => [0.0, 0.0, 0.0, 1.0],
        2 => [1.0, 1.0, 1.0, 1.0],
        _ => [0.0; 4],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::decode::Format;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FILTER_ANISOTROPIC, D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
        D3D12_FILTER_MAXIMUM_MIN_MAG_MIP_LINEAR, D3D12_FILTER_MIN_MAG_MIP_POINT,
    };

    fn plain_sampler() -> Sampler {
        crate::descriptor::decode::decode_sampler(&[0; 4])
    }

    #[test]
    fn the_format_table_is_sorted_and_covers_the_common_formats() {
        assert!(FORMATS.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(dxgi_format(Format(56)), Some(DXGI_FORMAT_R8G8B8A8_UNORM));
        assert_eq!(
            dxgi_format(Format(77)),
            Some(DXGI_FORMAT_R32G32B32A32_FLOAT)
        );
        assert_eq!(dxgi_format(Format(3)), None, "scaled: no DXGI format");
        assert_eq!(dxgi_format(Format(0)), None);
        assert_eq!(dxgi_format(Format(200)), None);
    }

    #[test]
    fn an_identity_swizzle_is_d3d12s_default_mapping() {
        // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING.
        assert_eq!(component_mapping(Swizzle::IDENTITY), 0x1688);
        let bgra = Swizzle([Channel::Z, Channel::Y, Channel::X, Channel::One]);
        assert_eq!(component_mapping(bgra), 2 | 1 << 3 | 5 << 9 | 1 << 12);
    }

    #[test]
    fn filters_encode_as_d3d12_numbers_them() {
        let mut s = plain_sampler();
        assert_eq!(filter(&s), D3D12_FILTER_MIN_MAG_MIP_POINT);
        (s.min_filter, s.mag_filter) = (3, 3);
        assert_eq!(filter(&s), D3D12_FILTER_ANISOTROPIC);
        (s.min_filter, s.mag_filter, s.compare) = (1, 1, 3);
        assert_eq!(filter(&s), D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT);
        (s.compare, s.filter_mode, s.mip_filter) = (0, 2, 2);
        assert_eq!(filter(&s), D3D12_FILTER_MAXIMUM_MIN_MAG_MIP_LINEAR);
    }

    #[test]
    fn lods_are_fixed_point_and_no_mip_filter_pins_the_top_level() {
        let mut s = plain_sampler();
        (s.min_lod, s.max_lod, s.lod_bias, s.mip_filter) = (0x180, 0xA00, -0x80, 2);
        let d = sampler_desc(&s);
        assert!((d.MinLOD - 1.5).abs() < f32::EPSILON);
        assert!((d.MaxLOD - 10.0).abs() < f32::EPSILON);
        assert!((d.MipLODBias + 0.5).abs() < f32::EPSILON);
        s.mip_filter = 0;
        let d = sampler_desc(&s);
        assert!((d.MaxLOD - d.MinLOD).abs() < f32::EPSILON);
    }

    #[test]
    fn every_mapped_format_has_a_shape_of_its_dxgi_formats_size() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16_FLOAT;
        for (number, _) in mapped_formats() {
            let (bytes, channels) = format_shape(number).unwrap();
            assert!(bytes.is_power_of_two() || bytes == 12, "{number:?}");
            assert!((1..=4).contains(&channels));
        }
        assert_eq!(format_shape(Format(29)), Some((4, 2)));
        assert_eq!(dxgi_format(Format(29)), Some(DXGI_FORMAT_R16G16_FLOAT));
        assert_eq!(format_shape(Format(77)), Some((16, 4)));
        assert_eq!(format_shape(Format(3)), None, "a scaled format");
    }

    #[test]
    fn a_written_typed_view_needs_a_swizzle_that_reads_it_as_it_is() {
        use Channel::{One, W, X, Y, Z, Zero};
        assert!(plain_swizzle(Swizzle::IDENTITY, 4));
        assert!(plain_swizzle(Swizzle([X, Zero, Zero, One]), 1));
        assert!(plain_swizzle(Swizzle([X, Y, Z, W]), 2));
        assert!(!plain_swizzle(Swizzle([X, Zero, Zero, One]), 4));
        assert!(!plain_swizzle(Swizzle([Z, Y, X, W]), 4), "a channel order");
        assert!(!plain_swizzle(Swizzle([X, One, Zero, One]), 1));
    }

    #[test]
    fn typed_views_count_elements_of_their_format() {
        let mut view = BufferView {
            base: 0x1000,
            stride: 0,
            records: 64,
            format: Format(77),
            swizzle: Swizzle::IDENTITY,
            swizzle_bits: 0,
            index_stride: 0,
            add_tid: false,
            oob_select: 3,
        };
        assert_eq!(typed_elements(&view, 16), Some(4), "bytes, when unstrided");
        view.stride = 16;
        view.records = 5;
        assert_eq!(typed_elements(&view, 16), Some(5), "records of the element");
        view.stride = 32;
        assert_eq!(
            typed_elements(&view, 16),
            None,
            "a stride no typed view has"
        );
        view.stride = 0;
        view.records = 8;
        assert_eq!(typed_elements(&view, 16), None, "empty");
        let uav = typed_uav_desc(DXGI_FORMAT_R32G32B32A32_FLOAT, 4);
        // SAFETY: the union holds a buffer view.
        assert_eq!(unsafe { uav.Anonymous.Buffer.NumElements }, 4);
        assert_eq!(uav.Format, DXGI_FORMAT_R32G32B32A32_FLOAT);
    }

    #[test]
    fn raw_and_structured_buffer_views_have_their_elements() {
        let mut view = BufferView {
            base: 0x1000,
            stride: 0,
            records: 10,
            format: Format(0),
            swizzle: Swizzle::IDENTITY,
            swizzle_bits: 0,
            index_stride: 0,
            add_tid: false,
            oob_select: 0,
        };
        let raw = buffer_srv_desc(&view).unwrap();
        // SAFETY: a buffer view's union member.
        assert_eq!(unsafe { raw.Anonymous.Buffer.NumElements }, 3);
        assert_eq!(buffer_bytes(&view), 10);
        view.stride = 16;
        let structured = buffer_srv_desc(&view).unwrap();
        // SAFETY: a buffer view's union member.
        let stride = unsafe { structured.Anonymous.Buffer.StructureByteStride };
        assert_eq!(stride, 16);
        assert_eq!(buffer_bytes(&view), 160);
        view.records = 0;
        assert!(buffer_srv_desc(&view).is_none());
    }

    #[test]
    fn a_written_buffer_view_is_raw_whatever_its_stride() {
        let mut view = BufferView {
            base: 0x1000,
            stride: 16,
            records: 5,
            format: Format(0),
            swizzle: Swizzle::IDENTITY,
            swizzle_bits: 0,
            index_stride: 0,
            add_tid: false,
            oob_select: 0,
        };
        for (stride, records, words) in [(16, 5, 20), (12, 3, 9), (0, 10, 3)] {
            (view.stride, view.records) = (stride, records);
            let uav = buffer_uav_desc(&view).unwrap();
            // SAFETY: a buffer view's union member.
            let buffer = unsafe { uav.Anonymous.Buffer };
            assert_eq!(uav.Format, DXGI_FORMAT_R32_TYPELESS, "stride {stride}");
            assert_eq!(buffer.Flags, D3D12_BUFFER_UAV_FLAG_RAW);
            assert_eq!(buffer.StructureByteStride, 0);
            assert_eq!(buffer.NumElements, words, "32-bit words of the view");
        }
        view.records = 0;
        assert!(buffer_uav_desc(&view).is_none());
    }
}
