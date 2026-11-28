//! Console descriptor words built by our own encoder and by hand, decoded
//! back.

use super::*;

fn buffer() -> BufferView {
    BufferView {
        base: 0x7FFF_1234_5678,
        stride: 48,
        records: 1000,
        format: Format(77),
        swizzle: Swizzle::IDENTITY,
        swizzle_bits: 0,
        index_stride: 3,
        add_tid: true,
        oob_select: 3,
    }
}

fn image() -> ImageView {
    ImageView {
        base: 0x12_3456_7800,
        format: Format(56),
        width: 1920,
        height: 1080,
        depth: 6,
        kind: ImageKind::Tex2dArray,
        base_level: 1,
        last_level: 10,
        swizzle: Swizzle([Channel::Z, Channel::Y, Channel::X, Channel::One]),
        tiling: SwizzleMode::Sw64kbRX,
        base_array: 2,
        min_lod: 0x180,
        max_mip: 10,
        extra: [0x3, 0xAB00_0000, 0x0000_0012],
    }
}

fn sampler() -> Sampler {
    Sampler {
        wrap: [Wrap::Repeat, Wrap::ClampToEdge, Wrap::MirrorOnceToBorder],
        max_aniso_log2: 4,
        compare: 3,
        unnormalized: false,
        filter_mode: 2,
        min_lod: 0,
        max_lod: 15 << 8,
        lod_bias: -256,
        mag_filter: 1,
        min_filter: 3,
        mip_filter: 2,
        z_filter: 1,
        border_type: 3,
        border_index: 0x7F,
        tuning: [1 << 20, 0x5 << 24, 1 << 31, 0x1 << 12],
    }
}

#[test]
fn all_zero_words_are_the_null_view() {
    assert_eq!(decode_view(&[0; 8]), Ok(ConsoleView::Null));
    assert_eq!(encode_view(&ConsoleView::Null), Ok([0; 8]));
}

#[test]
fn a_buffer_view_round_trips() {
    let view = ConsoleView::Buffer(buffer());
    let words = encode_view(&view).unwrap();
    assert_eq!(decode_view(&words), Ok(view));
}

#[test]
fn buffer_fields_sit_where_the_hardware_reads_them() {
    let words = encode_view(&ConsoleView::Buffer(buffer())).unwrap();
    assert_eq!(words[0], 0x1234_5678, "base low");
    assert_eq!(words[1] & 0xFFFF, 0x7FFF, "base high");
    assert_eq!(words[1] >> 16 & 0x3FFF, 48, "stride");
    assert_eq!(words[2], 1000, "records");
    assert_eq!(words[3] & 0xFFF, 0xFAC, "identity selects");
    assert_eq!(words[3] >> 12 & 0x7F, 77, "format");
    assert_eq!(words[3] >> 30, 0, "type: buffer");
}

#[test]
fn an_image_view_round_trips() {
    let view = ConsoleView::Image(image());
    let words = encode_view(&view).unwrap();
    assert_eq!(decode_view(&words), Ok(view));
}

#[test]
fn image_fields_sit_where_the_hardware_reads_them() {
    // Built by hand from the GFX10 field positions: a 1920x1080 2D array
    // of 6 slices at 0x12_3456_7800, format 56, mips 1 to 10, linear.
    let words = [
        0x1234_5678,
        0x38 << 20 | (0x77F & 3) << 30,
        (0x77F >> 2) | 0x437 << 14,
        0xFAC | 1 << 12 | 10 << 16 | 13 << 28,
        5,
        0,
        0,
        0,
    ];
    let ConsoleView::Image(view) = decode_view(&words).unwrap() else {
        panic!("not an image");
    };
    assert_eq!(view.base, 0x12_3456_7800);
    assert_eq!((view.width, view.height, view.depth), (1920, 1080, 6));
    assert_eq!(view.kind, ImageKind::Tex2dArray);
    assert_eq!((view.base_level, view.last_level), (1, 10));
    assert_eq!(view.format, Format(56));
    assert_eq!(view.tiling, SwizzleMode::Linear);
    assert_eq!(view.swizzle, Swizzle::IDENTITY);
}

#[test]
fn a_type_that_is_neither_buffer_nor_image_is_refused() {
    let mut words = [0; 8];
    words[0] = 1;
    words[3] = 5 << 28;
    assert_eq!(decode_view(&words), Err(DecodeError::UnknownType(5)));
}

#[test]
fn reserved_channels_and_unknown_tiling_are_refused() {
    let mut words = encode_view(&ConsoleView::Image(image())).unwrap();
    words[3] = words[3] & !0x7 | 2;
    assert_eq!(decode_view(&words), Err(DecodeError::ReservedChannel(2)));
    let mut words = encode_view(&ConsoleView::Image(image())).unwrap();
    words[3] = words[3] & !(0x1F << 20) | 3 << 20;
    assert_eq!(decode_view(&words), Err(DecodeError::UnknownTiling(3)));
}

#[test]
fn values_too_wide_for_their_fields_are_refused() {
    let mut wide = image();
    wide.width = 16_385 * 4;
    assert!(matches!(
        encode_view(&ConsoleView::Image(wide)),
        Err(DecodeError::FieldOverflow { .. })
    ));
    let mut unaligned = image();
    unaligned.base += 0x40;
    assert!(encode_view(&ConsoleView::Image(unaligned)).is_err());
    let mut far = buffer();
    far.base = 1 << 48;
    assert!(encode_view(&ConsoleView::Buffer(far)).is_err());
}

#[test]
fn a_sampler_round_trips_bit_for_bit() {
    let s = sampler();
    let words = encode_sampler(&s).unwrap();
    assert_eq!(decode_sampler(&words), s);
    for pattern in [0u32, 0xFFFF_FFFF, 0xA5A5_5A5A, 0x1234_5678] {
        let words = [pattern, pattern.rotate_left(7), !pattern, pattern ^ 0x0F0F];
        assert_eq!(encode_sampler(&decode_sampler(&words)), Ok(words));
    }
}

#[test]
fn a_negative_lod_bias_is_sign_extended() {
    let words = encode_sampler(&sampler()).unwrap();
    assert_eq!(words[2] & 0x3FFF, 0x3F00, "-1.0 in signed 5.8");
    assert_eq!(decode_sampler(&words).lod_bias, -256);
}

#[test]
fn tuning_bits_may_not_overlap_named_fields() {
    let mut s = sampler();
    s.tuning[0] = 1;
    assert!(encode_sampler(&s).is_err());
}
