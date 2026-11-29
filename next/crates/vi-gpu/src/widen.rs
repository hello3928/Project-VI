//! Texels widened into a host format of twice their size: the host
//! texture of a title texture whose format the host cannot make, render
//! to or write, in a format that holds every value of the title's
//! (`crate::xbox::formats`). Rows are widened in place, after they are
//! detiled into the upload buffer at the wider format's row pitch.
//!
//! **Formats.** The 16-bit packed `UNORM` formats (`B5G6R5`, `B5G5R5A1`,
//! `B4G4R4A4`; channels named from the low bits up) widen to
//! `R8G8B8A8_UNORM`, each channel scaled exactly (a `B5G6R5` texel's alpha
//! reads 1). The console's 10-bit float colour formats widen to
//! `R16G16B16A16_FLOAT`, which holds each of their values exactly: red in
//! bits 0 to 9, green 10 to 19, blue 20 to 29, a 2-bit `UNORM` alpha in 30
//! and 31; each colour an unsigned float with no infinities. The
//! console's 16-bit depth (of its depth formats with stencil, 118 to 120)
//! widens to 32-bit float depth, the depth plane of PC's
//! `D32_FLOAT_S8X24`, each value `d / 65535` rounded to the nearest float
//! (`crate::xbox::formats`); stencil planes are copied as they are.
//!
//! **Unknown.** The exponent biases of the console's float formats: 3 for
//! the 3-bit exponent (the largest value 31.875) and 7 for the 4-bit one
//! (the largest 508), as such small floats are usually made. A wrong bias
//! scales the title's bytes as uploaded, never what the GPU renders.

/// How a title texture's texels widen into its host texture's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Widening {
    /// `B5G6R5_UNORM` to `R8G8B8A8_UNORM`.
    B5G6R5,
    /// `B5G5R5A1_UNORM` to `R8G8B8A8_UNORM`.
    B5G5R5A1,
    /// `B4G4R4A4_UNORM` to `R8G8B8A8_UNORM`.
    B4G4R4A4,
    /// The console's 10-bit floats of a 3-bit exponent, with 2-bit alpha,
    /// to `R16G16B16A16_FLOAT`.
    Float7e3,
    /// The console's 10-bit floats of a 4-bit exponent, with 2-bit alpha,
    /// to `R16G16B16A16_FLOAT`.
    Float6e4,
    /// 16-bit `UNORM` depth to 32-bit float depth.
    Depth16,
}

/// Half-float bits of a 2-bit `UNORM` alpha: 0, 1/3, 2/3, 1.
const ALPHA_HALF: [u16; 4] = [0x0000, 0x3555, 0x3955, 0x3C00];

impl Widening {
    /// Bytes of one title texel.
    #[must_use]
    pub const fn narrow_bytes(self) -> usize {
        match self {
            Self::B5G6R5 | Self::B5G5R5A1 | Self::B4G4R4A4 | Self::Depth16 => 2,
            Self::Float7e3 | Self::Float6e4 => 4,
        }
    }

    /// Bytes of one host texel: twice the title's.
    #[must_use]
    pub const fn wide_bytes(self) -> usize {
        2 * self.narrow_bytes()
    }

    /// Widens, in place, the first `texels` texels of `row`, which holds
    /// them packed at the title's size and has room for them at the
    /// host's; texels past the room are left as they are.
    pub fn widen_row(self, row: &mut [u8], texels: usize) {
        let (narrow, wide) = (self.narrow_bytes(), self.wide_bytes());
        let texels = texels.min(row.len() / wide);
        // From the last texel back: each wide texel lands at or after the
        // narrow one it comes from, past every narrow texel still unread.
        for at in (0..texels).rev() {
            let mut word = [0u8; 4];
            word[..narrow].copy_from_slice(&row[at * narrow..at * narrow + narrow]);
            let out = self.widen(u32::from_le_bytes(word));
            row[at * wide..at * wide + wide].copy_from_slice(&out.to_le_bytes()[..wide]);
        }
    }

    /// The host texel of title texel `texel`, little-endian in the low
    /// [`Widening::wide_bytes`] of the result.
    fn widen(self, texel: u32) -> u64 {
        let rgba8 = |r: u32, g: u32, b: u32, a: u32| u64::from(r | g << 8 | b << 16 | a << 24);
        let unorm = |value: u32, bits: u32| {
            let most = (1 << bits) - 1;
            (value * 255 + most / 2) / most
        };
        let field = |shift: u32, bits: u32| (texel >> shift) & ((1 << bits) - 1);
        match self {
            Self::B5G6R5 => rgba8(
                unorm(field(11, 5), 5),
                unorm(field(5, 6), 6),
                unorm(field(0, 5), 5),
                255,
            ),
            Self::B5G5R5A1 => rgba8(
                unorm(field(10, 5), 5),
                unorm(field(5, 5), 5),
                unorm(field(0, 5), 5),
                unorm(field(15, 1), 1),
            ),
            Self::B4G4R4A4 => rgba8(
                unorm(field(8, 4), 4),
                unorm(field(4, 4), 4),
                unorm(field(0, 4), 4),
                unorm(field(12, 4), 4),
            ),
            Self::Float7e3 | Self::Float6e4 => {
                let exponent_bits = if self == Self::Float7e3 { 3 } else { 4 };
                let half = |shift| u64::from(small_float_to_half(field(shift, 10), exponent_bits));
                let alpha = u64::from(ALPHA_HALF[field(30, 2) as usize]);
                half(0) | half(10) << 16 | half(20) << 32 | alpha << 48
            }
            Self::Depth16 => u64::from(unorm16_to_float(texel).to_bits()),
        }
    }
}

/// The 32-bit float nearest the value of 16-bit `UNORM` `value` (its low
/// 16 bits): `value / 65535`, 0 and 1 exactly.
fn unorm16_to_float(value: u32) -> f32 {
    let value = value & 0xffff;
    // Both are exact in f64, and the quotient rounds once to f32.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the nearest f32 of a value in 0..=1 is what is wanted"
    )]
    let nearest = (f64::from(value) / 65535.0) as f32;
    nearest
}

/// The half-float bits of an unsigned 10-bit float `value` with an
/// `exponent_bits`-bit exponent (3 or 4) and the rest mantissa, biased by
/// `2^(exponent_bits - 1) - 1`. Every such value is a normal half float.
fn small_float_to_half(value: u32, exponent_bits: u32) -> u16 {
    debug_assert!(exponent_bits == 3 || exponent_bits == 4);
    let mantissa_bits = 10 - exponent_bits;
    let bias = (1 << (exponent_bits - 1)) - 1;
    let exponent = value >> mantissa_bits;
    let mantissa = value & ((1 << mantissa_bits) - 1);
    let (exponent, mantissa) = if exponent != 0 {
        (exponent + 15 - bias, mantissa << (10 - mantissa_bits))
    } else if mantissa == 0 {
        return 0;
    } else {
        // A denormal: mantissa * 2^(1 - bias - mantissa_bits), made
        // normal at its leading bit.
        let lead = mantissa.ilog2();
        let exponent = lead + 16 - bias - mantissa_bits;
        (exponent, (mantissa ^ (1 << lead)) << (10 - lead))
    };
    u16::try_from(exponent << 10 | mantissa).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of half-float bits `h` (normal or zero).
    fn half_value(h: u16) -> f64 {
        let exponent = i32::from(h >> 10 & 0x1f);
        let mantissa = f64::from(h & 0x3ff);
        if exponent == 0 {
            return mantissa * 2f64.powi(-24);
        }
        (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15)
    }

    /// The value of an unsigned 10-bit float, worked out directly.
    fn small_value(value: u32, exponent_bits: u32) -> f64 {
        let mantissa_bits = 10 - exponent_bits;
        let bias = (1i32 << (exponent_bits - 1)) - 1;
        let exponent = i32::try_from(value >> mantissa_bits).unwrap();
        let fraction =
            f64::from(value & ((1 << mantissa_bits) - 1)) / f64::from(1 << mantissa_bits);
        if exponent == 0 {
            return fraction * 2f64.powi(1 - bias);
        }
        (1.0 + fraction) * 2f64.powi(exponent - bias)
    }

    #[test]
    fn every_small_float_becomes_the_same_half_float() {
        for exponent_bits in [3, 4] {
            for value in 0..1024 {
                let half = small_float_to_half(value, exponent_bits);
                assert_eq!(
                    half_value(half).to_bits(),
                    small_value(value, exponent_bits).to_bits(),
                    "{value:#x} with {exponent_bits} exponent bits"
                );
            }
        }
        assert_eq!(
            half_value(small_float_to_half(0x3ff, 3)).to_bits(),
            31.875f64.to_bits()
        );
        assert_eq!(
            half_value(small_float_to_half(0x3ff, 4)).to_bits(),
            508f64.to_bits()
        );
    }

    #[test]
    fn packed_unorm_texels_widen_to_their_channels_scaled_exactly() {
        let mut row = [0u8; 16];
        // B5G5R5A1: red 31, green 0, blue 16, alpha 1; then all zero.
        row[..2].copy_from_slice(&(31u16 << 10 | 16 | 1 << 15).to_le_bytes());
        // Then blue 1 alone.
        row[2..4].copy_from_slice(&1u16.to_le_bytes());
        Widening::B5G5R5A1.widen_row(&mut row, 2);
        assert_eq!(row[..4], [255, 0, 132, 255]);
        assert_eq!(row[4..8], [0, 0, 8, 0]);
        let mut row = [0u8; 8];
        row[..2].copy_from_slice(&0xF0A5u16.to_le_bytes());
        Widening::B4G4R4A4.widen_row(&mut row, 1);
        assert_eq!(row[..4], [0, 0xAA, 0x55, 0xFF], "b 5, g a, r 0, a f");
        let mut row = [0u8; 8];
        row[..2].copy_from_slice(&(0x3fu16 << 5).to_le_bytes());
        Widening::B5G6R5.widen_row(&mut row, 1);
        assert_eq!(row[..4], [0, 255, 0, 255], "no alpha reads as 1");
    }

    #[test]
    fn float_texels_widen_to_four_halves_and_a_row_widens_in_place() {
        let one_7e3 = 3 << 7; // exponent 3 at bias 3, mantissa 0
        let texel: u32 = one_7e3 | (one_7e3 + 64) << 10 | 2 << 30;
        let mut row = [0u8; 32];
        for at in 0..4 {
            row[at * 4..at * 4 + 4]
                .copy_from_slice(&(texel + u32::try_from(at).unwrap()).to_le_bytes());
        }
        Widening::Float7e3.widen_row(&mut row, 4);
        for at in 0..4 {
            let half =
                |i: usize| u16::from_le_bytes([row[at * 8 + 2 * i], row[at * 8 + 2 * i + 1]]);
            let red = 1.0 + f64::from(u32::try_from(at).unwrap()) / 128.0;
            assert_eq!(half_value(half(0)).to_bits(), red.to_bits());
            assert_eq!(half_value(half(1)).to_bits(), 1.5f64.to_bits());
            assert_eq!(half(2), 0);
            assert_eq!(half(3), 0x3955, "alpha 2/3");
        }
    }

    #[test]
    fn sixteen_bit_depth_widens_to_its_value_as_a_float() {
        let mut row = [0u8; 16];
        for (at, value) in [0u16, 65535, 32768, 1].iter().enumerate() {
            row[at * 2..at * 2 + 2].copy_from_slice(&value.to_le_bytes());
        }
        Widening::Depth16.widen_row(&mut row, 4);
        let float = |at: usize| f32::from_le_bytes(row[at * 4..at * 4 + 4].try_into().unwrap());
        assert_eq!(float(0).to_bits(), 0f32.to_bits());
        assert_eq!(float(1).to_bits(), 1f32.to_bits());
        assert!((f64::from(float(2)) - 32768.0 / 65535.0).abs() < 1e-7);
        assert!((f64::from(float(3)) - 1.0 / 65535.0).abs() < 1e-12);
        for value in 0..=u16::MAX {
            let f = unorm16_to_float(u32::from(value));
            let back = (f64::from(f) * 65535.0).round();
            assert_eq!(back.to_bits(), f64::from(value).to_bits(), "{value}");
        }
    }

    #[test]
    fn a_row_too_short_for_its_wide_texels_widens_only_what_fits() {
        let mut row = [0xFFu8; 6];
        Widening::B5G6R5.widen_row(&mut row, 3);
        assert_eq!(row[..4], [255, 255, 255, 255]);
        assert_eq!(row[4..], [0xFF, 0xFF], "past the room, untouched");
    }
}
