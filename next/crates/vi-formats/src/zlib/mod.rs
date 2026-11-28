//! zlib (RFC 1950) and DEFLATE (RFC 1951) decoding, as `DirectStorage`'s
//! hardware decompressor does it: a whole stream into a caller's buffer.
//!
//! Every block kind is decoded: stored, fixed Huffman and dynamic Huffman.
//! Huffman codes are read through a table of the first [`huffman::FAST_BITS`]
//! bits and, for longer codes, a canonical walk ([`huffman`]); the output
//! buffer is the window, so back references reach anywhere before them.
//!
//! What it relies on: nothing but the input and the output slice. It
//! allocates nothing; its tables live on the stack for the call. Every
//! loop is bounded by the input, the output or a constant of the format,
//! and malformed input is an [`InflateError`], never a panic.
//!
//! What it does not do: streaming (input and output arrive whole), preset
//! dictionaries (zlib's `FDICT`, which `DirectStorage` does not use), or
//! compression.

mod bits;
mod huffman;
mod inflate;

#[cfg(test)]
mod encoder;
#[cfg(test)]
mod tests;

/// Why a stream does not decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum InflateError {
    /// The input ends inside the stream.
    #[error("the stream is truncated")]
    Truncated,
    /// The stream is malformed.
    #[error("the stream is malformed: {0}")]
    Malformed(&'static str),
    /// The stream decodes to more bytes than the output holds.
    #[error("the stream decodes past the end of the output")]
    OutputFull,
    /// The zlib checksum does not match the output.
    #[error("the zlib checksum does not match")]
    Checksum,
}

/// What a raw DEFLATE stream decoded to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inflated {
    /// Bytes written to the front of the output.
    pub written: usize,
    /// Bytes of input the stream took, up to the byte its last block ends
    /// in.
    pub consumed: usize,
}

/// zlib's method field for DEFLATE.
const METHOD_DEFLATE: u8 = 8;
/// The largest window size field (32 KiB).
const MAX_WINDOW_INFO: u8 = 7;
/// zlib's preset dictionary flag.
const FLAG_DICTIONARY: u8 = 0x20;

/// Decodes the zlib stream `input` into `out` and returns the bytes
/// written. A stream that ends short of `out` leaves the rest of it as it
/// was.
///
/// # Errors
///
/// [`InflateError`]: a bad header, a malformed or truncated stream, output
/// past `out`'s end, or a checksum that does not match.
pub fn inflate_zlib(input: &[u8], out: &mut [u8]) -> Result<usize, InflateError> {
    let (Some(&cmf), Some(&flg)) = (input.first(), input.get(1)) else {
        return Err(InflateError::Truncated);
    };
    let check = u16::from(cmf) << 8 | u16::from(flg);
    if cmf & 0x0F != METHOD_DEFLATE || cmf >> 4 > MAX_WINDOW_INFO || check % 31 != 0 {
        return Err(InflateError::Malformed("not a zlib header"));
    }
    if flg & FLAG_DICTIONARY != 0 {
        return Err(InflateError::Malformed("a preset dictionary"));
    }
    let body = input.get(2..).ok_or(InflateError::Truncated)?;
    let done = inflate_raw(body, out)?;
    let at = done.consumed;
    let tail = body.get(at..at + 4).ok_or(InflateError::Truncated)?;
    let stored = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]);
    let written = out.get(..done.written).ok_or(InflateError::OutputFull)?;
    if stored != adler32(written) {
        return Err(InflateError::Checksum);
    }
    Ok(done.written)
}

/// Decodes the raw DEFLATE stream `input` into `out`.
///
/// # Errors
///
/// [`InflateError`]: a malformed or truncated stream, or output past
/// `out`'s end.
pub fn inflate_raw(input: &[u8], out: &mut [u8]) -> Result<Inflated, InflateError> {
    inflate::inflate(input, out)
}

/// The Adler-32 checksum of `data` (RFC 1950, section 9).
#[must_use]
pub fn adler32(data: &[u8]) -> u32 {
    /// The largest prime below 2^16.
    const MOD: u32 = 65_521;
    /// The most bytes summed before the sums must be reduced to stay below
    /// 2^32.
    const NMAX: usize = 5_552;
    let (mut a, mut b) = (1_u32, 0_u32);
    for chunk in data.chunks(NMAX) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    b << 16 | a
}
