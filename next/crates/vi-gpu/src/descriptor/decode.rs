//! The console's descriptors, as the GPU reads them: GFX10 buffer
//! (`V#`, 16 bytes), image (`T#`, 32 bytes) and sampler (`S#`, 16 bytes)
//! resource words, decoded into plain values and encoded back.
//!
//! On the console a descriptor heap is title memory, and a descriptor is
//! the hardware's own words: a view slot is 32 bytes (an image
//! descriptor, or a buffer descriptor in its first 16), a sampler slot 16.
//! The title copies them as bytes and shaders load them as data, so the
//! words are the descriptor; nothing else names what a slot holds.
//!
//! Field positions follow AMD's public GFX10 register definitions
//! (`SQ_BUF_RSRC_WORD*`, `SQ_IMG_RSRC_WORD*`, `SQ_IMG_SAMP_WORD*`, as in
//! the RDNA 2 ISA guide and Mesa's `sid.h`). Fields the host has no use
//! for yet are kept raw (`ImageView::extra`, `Sampler::tuning`). A
//! sampler round-trips bit for bit; an image or buffer round-trips except
//! for bits GFX10 reserves or the host never reads (image word 1 bit 29,
//! word 2 bits 30-31, word 3 bits 25-27, word 4 bits 13-15 and 29-31;
//! buffer word 3 bits 19-20 and 24-27, words 4-7), which encode as zero. The slot table compares raw words, so
//! those bits still tell two descriptors apart.
//!
//! This module is pure: words in, values out, no D3D12. Encoding checks
//! that every field fits, because the values come from the title's view
//! descriptions.

use vi_formats::SwizzleMode;

/// Bytes of one view descriptor slot.
pub const VIEW_DESCRIPTOR_BYTES: usize = 32;
/// Bytes of one sampler descriptor slot.
pub const SAMPLER_DESCRIPTOR_BYTES: usize = 16;

/// The words of one view slot.
pub type ViewWords = [u32; 8];
/// The words of one sampler slot.
pub type SamplerWords = [u32; 4];

/// Why words are not a descriptor, or a value does not fit one.
#[derive(Debug, thiserror::Error, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The type field names neither a buffer nor an image.
    #[error("resource type {0} is neither a buffer (0-3) nor an image (8-15)")]
    UnknownType(u32),
    /// A destination select names a reserved channel (2 or 3).
    #[error("channel select {0} is reserved")]
    ReservedChannel(u32),
    /// The image's swizzle mode is not one GFX10 textures use.
    #[error("swizzle mode {0} is not a texture mode")]
    UnknownTiling(u32),
    /// A value is too wide for its field.
    #[error("{field} {value:#x} does not fit its field")]
    FieldOverflow {
        /// Which field.
        field: &'static str,
        /// The value.
        value: u64,
    },
}

/// What a destination channel reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Channel {
    /// Constant 0.
    Zero,
    /// Constant 1.
    One,
    /// The element's first component.
    X,
    /// Its second.
    Y,
    /// Its third.
    Z,
    /// Its fourth.
    W,
}

impl Channel {
    fn from_bits(bits: u32) -> Result<Self, DecodeError> {
        Ok(match bits {
            0 => Self::Zero,
            1 => Self::One,
            4 => Self::X,
            5 => Self::Y,
            6 => Self::Z,
            7 => Self::W,
            other => return Err(DecodeError::ReservedChannel(other)),
        })
    }

    const fn bits(self) -> u32 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
            Self::X => 4,
            Self::Y => 5,
            Self::Z => 6,
            Self::W => 7,
        }
    }
}

/// The four destination selects, X Y Z W.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub [Channel; 4]);

impl Swizzle {
    /// Each channel reads its own component.
    pub const IDENTITY: Self = Self([Channel::X, Channel::Y, Channel::Z, Channel::W]);

    /// The selects in bits 0-11 of a resource's fourth word.
    fn from_word(word: u32) -> Result<Self, DecodeError> {
        let mut out = [Channel::Zero; 4];
        for (at, channel) in (0u32..).zip(out.iter_mut()) {
            *channel = Channel::from_bits(field(word, at * 3, 3))?;
        }
        Ok(Self(out))
    }

    fn to_word(self) -> u32 {
        (0u32..)
            .zip(self.0)
            .fold(0, |word, (at, c)| word | c.bits() << (at * 3))
    }
}

/// A GFX10 unified data format number (buffer and image formats share the
/// numbering; `crate::descriptor::host` maps them to DXGI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Format(pub u16);

/// An image's type field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageKind {
    /// 8.
    Tex1d,
    /// 9.
    Tex2d,
    /// 10.
    Tex3d,
    /// 11.
    Cube,
    /// 12.
    Tex1dArray,
    /// 13.
    Tex2dArray,
    /// 14.
    Tex2dMsaa,
    /// 15.
    Tex2dMsaaArray,
}

impl ImageKind {
    const ALL: [Self; 8] = [
        Self::Tex1d,
        Self::Tex2d,
        Self::Tex3d,
        Self::Cube,
        Self::Tex1dArray,
        Self::Tex2dArray,
        Self::Tex2dMsaa,
        Self::Tex2dMsaaArray,
    ];

    fn bits(self) -> u32 {
        8 + self as u32
    }
}

/// A buffer view (`V#`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferView {
    /// The GPU address of the first byte (48 bits).
    pub base: u64,
    /// Bytes between elements (14 bits; 0 for raw and typed views).
    pub stride: u32,
    /// Records: elements, or bytes when the stride is 0.
    pub records: u32,
    /// The element format of typed loads.
    pub format: Format,
    /// The destination selects.
    pub swizzle: Swizzle,
    /// The swizzle-enable and cache-swizzle bits (word 1, 30-31), raw.
    pub swizzle_bits: u8,
    /// Index stride code for swizzled buffers (2 bits).
    pub index_stride: u8,
    /// Whether the lane index is added to the index.
    pub add_tid: bool,
    /// Out-of-bounds checking mode (2 bits).
    pub oob_select: u8,
}

/// An image view (`T#`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageView {
    /// The GPU address of the image (40 bits, 256-byte aligned).
    pub base: u64,
    /// The texel format.
    pub format: Format,
    /// Width of the top level in texels (1 to 16,384).
    pub width: u32,
    /// Height of the top level (1 to 16,384).
    pub height: u32,
    /// Depth for 3D images, the last array slice + 1 for arrays (1 to
    /// 8,192).
    pub depth: u32,
    /// The image type.
    pub kind: ImageKind,
    /// The first mip level the view shows.
    pub base_level: u8,
    /// The last mip level the view shows.
    pub last_level: u8,
    /// The destination selects.
    pub swizzle: Swizzle,
    /// How the texels are laid out in memory.
    pub tiling: SwizzleMode,
    /// The first array slice the view shows.
    pub base_array: u32,
    /// The minimum LOD clamp, unsigned 4.8 fixed point (12 bits).
    pub min_lod: u16,
    /// The resource's last mip level (4 bits, word 5 bits 8-11).
    pub max_mip: u8,
    /// Words 5 (without the max mip), 6 and 7 as they are: array pitch,
    /// metadata (DCC) address and tuning bits.
    pub extra: [u32; 3],
}

/// What a view slot holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConsoleView {
    /// Nothing: all zero words, or a buffer of no records at address 0.
    Null,
    /// A buffer view.
    Buffer(BufferView),
    /// An image view.
    Image(ImageView),
}

/// A sampler's addressing mode per axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Wrap {
    /// 0.
    Repeat,
    /// 1.
    Mirror,
    /// 2.
    ClampToEdge,
    /// 3.
    MirrorOnceToEdge,
    /// 4: clamp half way into the border.
    ClampHalfBorder,
    /// 5.
    MirrorOnceHalfBorder,
    /// 6.
    ClampToBorder,
    /// 7.
    MirrorOnceToBorder,
}

impl Wrap {
    const ALL: [Self; 8] = [
        Self::Repeat,
        Self::Mirror,
        Self::ClampToEdge,
        Self::MirrorOnceToEdge,
        Self::ClampHalfBorder,
        Self::MirrorOnceHalfBorder,
        Self::ClampToBorder,
        Self::MirrorOnceToBorder,
    ];
}

/// A sampler (`S#`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sampler {
    /// Addressing for U, V and W.
    pub wrap: [Wrap; 3],
    /// log2 of the maximum anisotropy (0 to 4: 1x to 16x).
    pub max_aniso_log2: u8,
    /// Depth comparison function (0 never to 7 always; 0 also when no
    /// comparison is made).
    pub compare: u8,
    /// Whether coordinates are in texels rather than 0 to 1.
    pub unnormalized: bool,
    /// Reduction: 0 blend, 1 minimum, 2 maximum.
    pub filter_mode: u8,
    /// Minimum LOD, unsigned 4.8 fixed point.
    pub min_lod: u16,
    /// Maximum LOD, unsigned 4.8 fixed point.
    pub max_lod: u16,
    /// LOD bias, signed 5.8 fixed point (14 bits).
    pub lod_bias: i16,
    /// Magnification: 0 point, 1 bilinear, 2 and 3 anisotropic.
    pub mag_filter: u8,
    /// Minification, as `mag_filter`.
    pub min_filter: u8,
    /// Between mips: 0 none, 1 point, 2 linear.
    pub mip_filter: u8,
    /// Between 3D slices: 0 none, 1 point, 2 linear.
    pub z_filter: u8,
    /// Border colour: 0 transparent black, 1 opaque black, 2 opaque
    /// white, 3 from the border colour table.
    pub border_type: u8,
    /// The border colour table index, for type 3 (12 bits).
    pub border_index: u16,
    /// Every other bit, kept as it is: word 0's anisotropy tuning,
    /// word 1's performance fields, word 2's secondary bias and flags,
    /// word 3's border and reserved bits.
    pub tuning: [u32; 4],
}

/// The `width` bits of `word` from bit `lo`.
const fn field(word: u32, lo: u32, width: u32) -> u32 {
    (word >> lo) & ((1 << width) - 1)
}

/// `value` placed at bit `lo`, checked to fit `width` bits.
fn put(value: u64, lo: u32, width: u32, name: &'static str) -> Result<u32, DecodeError> {
    let overflow = DecodeError::FieldOverflow { field: name, value };
    if value >> width != 0 {
        return Err(overflow);
    }
    u32::try_from(value << lo).map_err(|_| overflow)
}

/// The view a slot's words describe.
///
/// # Errors
/// [`DecodeError`] for words that are neither a buffer nor an image.
pub fn decode_view(words: &ViewWords) -> Result<ConsoleView, DecodeError> {
    if words.iter().all(|&w| w == 0) {
        return Ok(ConsoleView::Null);
    }
    let kind = field(words[3], 28, 4);
    match kind {
        0..=3 => {
            let buffer = decode_buffer(words)?;
            if buffer.base == 0 && buffer.records == 0 {
                Ok(ConsoleView::Null)
            } else {
                Ok(ConsoleView::Buffer(buffer))
            }
        }
        8..=15 => decode_image(words).map(ConsoleView::Image),
        other => Err(DecodeError::UnknownType(other)),
    }
}

fn decode_buffer(w: &ViewWords) -> Result<BufferView, DecodeError> {
    Ok(BufferView {
        base: u64::from(w[0]) | u64::from(field(w[1], 0, 16)) << 32,
        stride: field(w[1], 16, 14),
        records: w[2],
        format: Format(narrow(field(w[3], 12, 7))),
        swizzle: Swizzle::from_word(w[3])?,
        swizzle_bits: narrow8(field(w[1], 30, 2)),
        index_stride: narrow8(field(w[3], 21, 2)),
        add_tid: field(w[3], 23, 1) != 0,
        oob_select: narrow8(field(w[3], 28, 2)),
    })
}

fn decode_image(w: &ViewWords) -> Result<ImageView, DecodeError> {
    let tiling_bits = field(w[3], 20, 5);
    let tiling =
        SwizzleMode::from_hw(tiling_bits).map_err(|_| DecodeError::UnknownTiling(tiling_bits))?;
    let width_minus_one = field(w[1], 30, 2) | field(w[2], 0, 14) << 2;
    let kind_bits = field(w[3], 28, 4);
    let kind = ImageKind::ALL[usize::try_from(kind_bits - 8).unwrap_or(0)];
    Ok(ImageView {
        base: (u64::from(w[0]) | u64::from(field(w[1], 0, 8)) << 32) << 8,
        format: Format(narrow(field(w[1], 20, 9))),
        width: width_minus_one + 1,
        height: field(w[2], 14, 16) + 1,
        depth: field(w[4], 0, 13) + 1,
        kind,
        base_level: narrow8(field(w[3], 12, 4)),
        last_level: narrow8(field(w[3], 16, 4)),
        swizzle: Swizzle::from_word(w[3])?,
        tiling,
        base_array: field(w[4], 16, 13),
        min_lod: narrow(field(w[1], 8, 12)),
        max_mip: narrow8(field(w[5], 8, 4)),
        extra: [w[5] & !(0xF << 8), w[6], w[7]],
    })
}

/// The words of `view`.
///
/// # Errors
/// [`DecodeError::FieldOverflow`] for a value its field cannot hold, as
/// a base address that is not 256-byte aligned for an image.
pub fn encode_view(view: &ConsoleView) -> Result<ViewWords, DecodeError> {
    match view {
        ConsoleView::Null => Ok([0; 8]),
        ConsoleView::Buffer(b) => encode_buffer(b),
        ConsoleView::Image(i) => encode_image(i),
    }
}

fn encode_buffer(b: &BufferView) -> Result<ViewWords, DecodeError> {
    let word1 = put(b.base >> 32, 0, 16, "buffer base")?
        | put(u64::from(b.stride), 16, 14, "buffer stride")?
        | put(u64::from(b.swizzle_bits), 30, 2, "buffer swizzle bits")?;
    let word3 = b.swizzle.to_word()
        | put(u64::from(b.format.0), 12, 7, "buffer format")?
        | put(u64::from(b.index_stride), 21, 2, "buffer index stride")?
        | u32::from(b.add_tid) << 23
        | put(u64::from(b.oob_select), 28, 2, "buffer out-of-bounds mode")?;
    let low = u32::try_from(b.base & 0xFFFF_FFFF).unwrap_or(0);
    Ok([low, word1, b.records, word3, 0, 0, 0, 0])
}

fn encode_image(i: &ImageView) -> Result<ViewWords, DecodeError> {
    if i.base & 0xFF != 0 {
        return Err(DecodeError::FieldOverflow {
            field: "image base alignment",
            value: i.base,
        });
    }
    let base = i.base >> 8;
    let width = u64::from(i.width.wrapping_sub(1));
    put(width, 0, 16, "image width")?;
    let word1 = put(base >> 32, 0, 8, "image base")?
        | put(u64::from(i.min_lod), 8, 12, "image min LOD")?
        | put(u64::from(i.format.0), 20, 9, "image format")?
        | put(width & 3, 30, 2, "image width")?;
    let word2 = put(width >> 2, 0, 14, "image width")?
        | put(u64::from(i.height.wrapping_sub(1)), 14, 16, "image height")?;
    let word3 = i.swizzle.to_word()
        | put(u64::from(i.base_level), 12, 4, "image base level")?
        | put(u64::from(i.last_level), 16, 4, "image last level")?
        | put(u64::from(i.tiling.hw()), 20, 5, "image swizzle mode")?
        | i.kind.bits() << 28;
    let word4 = put(u64::from(i.depth.wrapping_sub(1)), 0, 13, "image depth")?
        | put(u64::from(i.base_array), 16, 13, "image base array")?;
    if i.extra[0] & (0xF << 8) != 0 {
        return Err(DecodeError::FieldOverflow {
            field: "image word 5",
            value: u64::from(i.extra[0]),
        });
    }
    let word5 = i.extra[0] | put(u64::from(i.max_mip), 8, 4, "image max mip")?;
    let low = u32::try_from(base & 0xFFFF_FFFF).unwrap_or(0);
    Ok([
        low, word1, word2, word3, word4, word5, i.extra[1], i.extra[2],
    ])
}

/// The bits of each sampler word that [`Sampler`] names as fields; the
/// rest is [`Sampler::tuning`].
const SAMPLER_FIELDS: [u32; 4] = [
    0x3F | 0x7 << 6 | 0x7 << 9 | 0x7 << 12 | 1 << 15 | 0x3 << 29,
    0xFF_FFFF,
    0x3FFF | 0xFF << 20,
    0xFFF | 0x3 << 30,
];

/// The sampler a slot's words describe. Every bit pattern is a sampler,
/// and [`encode_sampler`] gives the same words back.
#[must_use]
pub fn decode_sampler(w: &SamplerWords) -> Sampler {
    let wrap = |at: u32| Wrap::ALL[usize::try_from(field(w[0], at, 3)).unwrap_or(0)];
    let bias_bits = field(w[2], 0, 14);
    // Sign-extend the 14-bit bias.
    let lod_bias = i16::try_from(bias_bits).unwrap_or(0) << 2 >> 2;
    Sampler {
        wrap: [wrap(0), wrap(3), wrap(6)],
        max_aniso_log2: narrow8(field(w[0], 9, 3)),
        compare: narrow8(field(w[0], 12, 3)),
        unnormalized: field(w[0], 15, 1) != 0,
        filter_mode: narrow8(field(w[0], 29, 2)),
        min_lod: narrow(field(w[1], 0, 12)),
        max_lod: narrow(field(w[1], 12, 12)),
        lod_bias,
        mag_filter: narrow8(field(w[2], 20, 2)),
        min_filter: narrow8(field(w[2], 22, 2)),
        z_filter: narrow8(field(w[2], 24, 2)),
        mip_filter: narrow8(field(w[2], 26, 2)),
        border_type: narrow8(field(w[3], 30, 2)),
        border_index: narrow(field(w[3], 0, 12)),
        tuning: [
            w[0] & !SAMPLER_FIELDS[0],
            w[1] & !SAMPLER_FIELDS[1],
            w[2] & !SAMPLER_FIELDS[2],
            w[3] & !SAMPLER_FIELDS[3],
        ],
    }
}

/// The words of `s`.
///
/// # Errors
/// [`DecodeError::FieldOverflow`] for a value its field cannot hold, or
/// tuning bits that overlap a named field.
pub fn encode_sampler(s: &Sampler) -> Result<SamplerWords, DecodeError> {
    for (tuning, fields) in s.tuning.iter().zip(SAMPLER_FIELDS) {
        if tuning & fields != 0 {
            let value = u64::from(*tuning);
            return Err(DecodeError::FieldOverflow {
                field: "sampler tuning bits",
                value,
            });
        }
    }
    let wrap = |at: usize| s.wrap[at] as u32;
    let word0 = s.tuning[0]
        | wrap(0)
        | wrap(1) << 3
        | wrap(2) << 6
        | put(u64::from(s.max_aniso_log2), 9, 3, "sampler anisotropy")?
        | put(u64::from(s.compare), 12, 3, "sampler compare")?
        | u32::from(s.unnormalized) << 15
        | put(u64::from(s.filter_mode), 29, 2, "sampler filter mode")?;
    let word1 = s.tuning[1]
        | put(u64::from(s.min_lod), 0, 12, "sampler min LOD")?
        | put(u64::from(s.max_lod), 12, 12, "sampler max LOD")?;
    let bias = i32::from(s.lod_bias);
    if !(-(1 << 13)..(1 << 13)).contains(&bias) {
        return Err(DecodeError::FieldOverflow {
            field: "sampler LOD bias",
            value: u64::from(bias.unsigned_abs()),
        });
    }
    let word2 = s.tuning[2]
        | (bias.cast_unsigned() & 0x3FFF)
        | put(u64::from(s.mag_filter), 20, 2, "sampler mag filter")?
        | put(u64::from(s.min_filter), 22, 2, "sampler min filter")?
        | put(u64::from(s.z_filter), 24, 2, "sampler z filter")?
        | put(u64::from(s.mip_filter), 26, 2, "sampler mip filter")?;
    let word3 = s.tuning[3]
        | put(u64::from(s.border_index), 0, 12, "sampler border index")?
        | put(u64::from(s.border_type), 30, 2, "sampler border type")?;
    Ok([word0, word1, word2, word3])
}

/// A field of at most 16 bits as `u16`.
fn narrow(value: u32) -> u16 {
    debug_assert!(value <= 0xFFFF, "callers extract at most 16 bits");
    u16::try_from(value).unwrap_or(u16::MAX)
}

/// A field of at most 8 bits as `u8`.
fn narrow8(value: u32) -> u8 {
    debug_assert!(value <= 0xFF, "callers extract at most 8 bits");
    u8::try_from(value).unwrap_or(u8::MAX)
}

#[cfg(test)]
#[path = "decode_tests.rs"]
mod tests;
