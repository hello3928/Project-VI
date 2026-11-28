//! What a frame capture writes (`crate::xbox::capture`): the presented
//! frame's pixels as 8-bit RGB rows, and those rows as a PNG file.
//!
//! **Pixels.** A presented frame is in one of the formats a swap chain
//! takes (`crate::xbox::present`): 8-bit RGBA or BGRA, 10-bit RGB with
//! 2-bit alpha, or 16-bit RGBA (float, as a swap chain shows it: linear,
//! encoded to sRGB here; or unorm). Alpha is dropped, as the swap chain
//! ignores it.
//!
//! **PNG.** Rows are filtered with PNG's `Sub` filter, compressed with
//! `miniz_oxide`'s DEFLATE into IDAT chunks as it hands its output out,
//! and framed with the signature, IHDR and IEND (PNG 1.2, RGB, 8 bits a
//! channel, no interlace). Both buffers are the caller's and are reused:
//! encoding allocates only when a frame is larger than any before.

use miniz_oxide::deflate::core::{
    CompressorOxide, TDEFLFlush, TDEFLStatus, compress_to_output, create_comp_flags_from_zip_params,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// The widest and tallest frame encoded.
pub(crate) const MAX_SIDE: u32 = 16_384;

/// DEFLATE level: fast, as captures are for looking at, not keeping.
const LEVEL: i32 = 2;

/// zlib's window bits: a zlib stream, as IDAT holds.
const ZLIB_WINDOW_BITS: i32 = 15;

/// PNG's file signature.
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

/// PNG filter type `Sub`: each byte less the byte one pixel to its left.
const FILTER_SUB: u8 = 1;

/// Bytes of an RGB pixel.
const RGB: usize = 3;

/// How a frame's pixels are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pixels {
    /// 8-bit R, G, B, A.
    Rgba8,
    /// 8-bit B, G, R, A.
    Bgra8,
    /// 10-bit R, G, B and 2-bit A in a little-endian word.
    Rgb10A2,
    /// 16-bit unorm R, G, B, A.
    Rgba16Unorm,
    /// 16-bit float R, G, B, A, linear.
    Rgba16Float,
}

impl Pixels {
    /// The pixels of a frame in `format`; `None` for a format a swap
    /// chain does not take.
    pub(crate) fn of(format: DXGI_FORMAT) -> Option<Self> {
        Some(match format.0 {
            27..=32 => Self::Rgba8,
            87 | 88 | 90 | 91 => Self::Bgra8,
            23..=25 => Self::Rgb10A2,
            11 => Self::Rgba16Unorm,
            9 | 10 | 12..=14 => Self::Rgba16Float,
            _ => return None,
        })
    }

    /// Bytes of one pixel.
    pub(crate) fn bytes(self) -> usize {
        match self {
            Self::Rgba8 | Self::Bgra8 | Self::Rgb10A2 => 4,
            Self::Rgba16Unorm | Self::Rgba16Float => 8,
        }
    }

    /// The 8-bit RGB of the pixel at the front of `p`.
    fn rgb(self, p: &[u8]) -> [u8; 3] {
        let u16_at = |i: usize| u16::from_le_bytes([p[2 * i], p[2 * i + 1]]);
        match self {
            Self::Rgba8 => [p[0], p[1], p[2]],
            Self::Bgra8 => [p[2], p[1], p[0]],
            Self::Rgb10A2 => {
                let word = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                let channel = |shift: u32| (word >> (shift + 2)).to_le_bytes()[0];
                [channel(0), channel(10), channel(20)]
            }
            Self::Rgba16Unorm => [0, 1, 2].map(|i| u16_at(i).to_be_bytes()[0]),
            Self::Rgba16Float => [0, 1, 2].map(|i| srgb_byte(half(u16_at(i)))),
        }
    }
}

/// An IEEE half-precision value.
fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        0x1f if mantissa == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        e => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
}

/// Linear `value` as an 8-bit sRGB channel, clamped to 0..=1 (NaN is 0).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped to 0..=255 before the conversion"
)]
fn srgb_byte(value: f32) -> u8 {
    let linear = if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    };
    let encoded = if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// A frame's rows as PNG's filtered scanlines.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rows<'a> {
    /// The frame's bytes, `pitch` apart.
    pub(crate) bytes: &'a [u8],
    /// Bytes from one row to the next.
    pub(crate) pitch: usize,
    /// Pixels a row.
    pub(crate) width: u32,
    /// Rows.
    pub(crate) height: u32,
    /// How pixels are stored.
    pub(crate) pixels: Pixels,
}

/// Why a frame was not encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum PngError {
    /// The frame is empty, too large, or its bytes are shorter than its
    /// rows.
    #[error("a {width} x {height} frame does not fit its {len} bytes or the encoder's limits")]
    Shape {
        /// Pixels a row.
        width: u32,
        /// Rows.
        height: u32,
        /// Bytes given.
        len: usize,
    },
    /// The compressor failed.
    #[error("DEFLATE failed: {0}")]
    Deflate(&'static str),
}

/// Writes `rows` as filtered 8-bit RGB scanlines into `out`, replacing
/// what it held.
///
/// # Errors
/// [`PngError::Shape`] for an empty or oversized frame, or bytes shorter
/// than its rows.
pub(crate) fn filter(rows: &Rows<'_>, out: &mut Vec<u8>) -> Result<(), PngError> {
    let shape = PngError::Shape {
        width: rows.width,
        height: rows.height,
        len: rows.bytes.len(),
    };
    let (width, height) = (rows.width as usize, rows.height as usize);
    let row_bytes = width * rows.pixels.bytes();
    let fits = (1..=MAX_SIDE).contains(&rows.width)
        && (1..=MAX_SIDE).contains(&rows.height)
        && rows.pitch >= row_bytes
        && rows.bytes.len() >= rows.pitch * (height - 1) + row_bytes;
    if !fits {
        return Err(shape);
    }
    out.clear();
    out.reserve(height * (1 + RGB * width));
    for y in 0..height {
        let row = &rows.bytes[y * rows.pitch..y * rows.pitch + row_bytes];
        out.push(FILTER_SUB);
        let mut left = [0u8; 3];
        for pixel in row.chunks_exact(rows.pixels.bytes()) {
            let rgb = rows.pixels.rgb(pixel);
            out.extend((0..RGB).map(|c| rgb[c].wrapping_sub(left[c])));
            left = rgb;
        }
    }
    Ok(())
}

/// A compressor for [`encode`], made once and reused.
pub(crate) fn compressor() -> Box<CompressorOxide> {
    let flags = create_comp_flags_from_zip_params(LEVEL, ZLIB_WINDOW_BITS, 0);
    Box::new(CompressorOxide::new(flags))
}

/// Encodes the filtered scanlines `scanlines` of a `width` x `height`
/// frame as a PNG file into `out`, replacing what it held.
///
/// # Errors
/// [`PngError::Shape`] when `scanlines` is not the frame's size;
/// [`PngError::Deflate`] when the compressor fails.
pub(crate) fn encode(
    compressor: &mut CompressorOxide,
    width: u32,
    height: u32,
    scanlines: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), PngError> {
    let expected = height as usize * (1 + RGB * width as usize);
    if !(1..=MAX_SIDE).contains(&width)
        || !(1..=MAX_SIDE).contains(&height)
        || scanlines.len() != expected
    {
        return Err(PngError::Shape {
            width,
            height,
            len: scanlines.len(),
        });
    }
    out.clear();
    out.extend_from_slice(&SIGNATURE);
    let mut header = [0u8; 13];
    header[..4].copy_from_slice(&width.to_be_bytes());
    header[4..8].copy_from_slice(&height.to_be_bytes());
    // 8 bits a channel, RGB, DEFLATE, adaptive filters, no interlace.
    header[8..].copy_from_slice(&[8, 2, 0, 0, 0]);
    chunk(out, *b"IHDR", &header);
    compressor.reset();
    let (status, _) = compress_to_output(compressor, scanlines, TDEFLFlush::Finish, |data| {
        chunk(out, *b"IDAT", data);
        true
    });
    if status != TDEFLStatus::Done {
        return Err(PngError::Deflate("the stream did not finish"));
    }
    chunk(out, *b"IEND", &[]);
    Ok(())
}

/// Appends a chunk of `kind` holding `data` (at most `u32::MAX` bytes:
/// the compressor hands out far less at a time).
fn chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// CRC-32 (ISO 3309, as PNG uses it) of every byte value.
const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut n = 0u32;
    while n < 256 {
        let mut c = n;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 == 0 {
                c >> 1
            } else {
                0xedb8_8320 ^ (c >> 1)
            };
            k += 1;
        }
        table[n as usize] = c;
        n += 1;
    }
    table
};

/// The CRC-32 of `data`.
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in data {
        crc = CRC_TABLE[usize::from((crc.to_le_bytes()[0]) ^ byte)] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The width, height and 8-bit RGB of PNG file `png` as [`encode`]
    /// writes it.
    pub(crate) fn decode(png: &[u8]) -> (u32, u32, Vec<u8>) {
        let found = chunks(png);
        let header = &found.first().unwrap().1;
        let width = u32::from_be_bytes(header[..4].try_into().unwrap());
        let height = u32::from_be_bytes(header[4..8].try_into().unwrap());
        let stream: Vec<u8> = found
            .iter()
            .filter(|(kind, _)| kind == b"IDAT")
            .flat_map(|(_, data)| data.iter().copied())
            .collect();
        let mut inflated = vec![0u8; height as usize * (1 + RGB * width as usize)];
        let n = vi_formats::zlib::inflate_zlib(&stream, &mut inflated).unwrap();
        assert_eq!(n, inflated.len());
        (width, height, unfilter(&inflated, width as usize))
    }

    /// The chunks of PNG file `png`, each CRC checked: kind and data.
    fn chunks(png: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
        assert_eq!(png[..8], SIGNATURE);
        let mut at = 8;
        let mut found = Vec::new();
        while at < png.len() {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            let body = &png[at + 4..at + 8 + len];
            let crc = u32::from_be_bytes(png[at + 8 + len..at + 12 + len].try_into().unwrap());
            assert_eq!(crc32(body), crc, "chunk CRC");
            found.push((body[..4].try_into().unwrap(), body[4..].to_vec()));
            at += 12 + len;
        }
        found
    }

    /// Undoes the `Sub` filter of `scanlines` of `width` pixels.
    fn unfilter(scanlines: &[u8], width: usize) -> Vec<u8> {
        let stride = 1 + RGB * width;
        let mut rgb = Vec::new();
        for line in scanlines.chunks(stride) {
            assert_eq!(line[0], FILTER_SUB);
            let start = rgb.len();
            for (i, &b) in line[1..].iter().enumerate() {
                let left = if i >= RGB { rgb[start + i - RGB] } else { 0 };
                rgb.push(b.wrapping_add(left));
            }
        }
        rgb
    }

    #[test]
    fn the_crc_is_png_s() {
        assert_eq!(crc32(b"IEND"), 0xae42_6082);
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn a_frame_round_trips_through_its_png() {
        let (width, height, pitch) = (7u32, 5u32, 7 * 4 + 4);
        let mut bytes = vec![0u8; pitch * height as usize];
        let mut expected = Vec::new();
        for y in 0..height as usize {
            for x in 0..width as usize {
                let byte = |v: usize| u8::try_from(v % 256).unwrap();
                let p = [byte(x * 37), byte(y * 51), byte(x * y), 0xff];
                bytes[y * pitch + x * 4..][..4].copy_from_slice(&p);
                expected.extend_from_slice(&p[..3]);
            }
        }
        let rows = Rows {
            bytes: &bytes,
            pitch,
            width,
            height,
            pixels: Pixels::Rgba8,
        };
        let (mut scanlines, mut png) = (Vec::new(), Vec::new());
        filter(&rows, &mut scanlines).unwrap();
        encode(&mut compressor(), width, height, &scanlines, &mut png).unwrap();
        let found = chunks(&png);
        assert_eq!(found.first().unwrap().0, *b"IHDR");
        assert_eq!(found.last().unwrap().0, *b"IEND");
        assert_eq!(decode(&png), (7, 5, expected));
    }

    #[test]
    fn every_presented_format_becomes_8_bit_rgb() {
        assert_eq!(Pixels::Bgra8.rgb(&[1, 2, 3, 4]), [3, 2, 1]);
        let word: u32 = 1023 | (512 << 10) | (4 << 20) | (3 << 30);
        assert_eq!(Pixels::Rgb10A2.rgb(&word.to_le_bytes()), [255, 128, 1]);
        let unorm = [0xffffu16, 0x8000, 0x00ff, 0]
            .map(u16::to_le_bytes)
            .concat();
        assert_eq!(Pixels::Rgba16Unorm.rgb(&unorm), [255, 128, 0]);
        // 1.0, 0.5, -2.0 and 0 as halves: sRGB 255, 188, 0.
        let float = [0x3c00u16, 0x3800, 0xc000, 0]
            .map(u16::to_le_bytes)
            .concat();
        assert_eq!(Pixels::Rgba16Float.rgb(&float), [255, 188, 0]);
        assert_eq!(half(0x0001).to_bits(), 2f32.powi(-24).to_bits());
        assert!(half(0x7e00).is_nan() && srgb_byte(f32::NAN) == 0);
        assert_eq!(Pixels::of(DXGI_FORMAT(28)), Some(Pixels::Rgba8));
        assert_eq!(Pixels::of(DXGI_FORMAT(87)), Some(Pixels::Bgra8));
        assert_eq!(Pixels::of(DXGI_FORMAT(71)), None);
    }

    #[test]
    fn frames_that_do_not_fit_their_bytes_are_refused() {
        let bytes = [0u8; 16];
        let rows = |width, height, pitch| Rows {
            bytes: &bytes,
            pitch,
            width,
            height,
            pixels: Pixels::Rgba8,
        };
        let mut out = Vec::new();
        assert!(filter(&rows(2, 2, 8), &mut out).is_ok());
        assert!(filter(&rows(2, 3, 8), &mut out).is_err(), "too few bytes");
        assert!(
            filter(&rows(3, 1, 8), &mut out).is_err(),
            "pitch below a row"
        );
        assert!(filter(&rows(0, 1, 8), &mut out).is_err(), "empty");
        assert!(encode(&mut compressor(), 2, 2, &[0; 3], &mut out).is_err());
    }
}
