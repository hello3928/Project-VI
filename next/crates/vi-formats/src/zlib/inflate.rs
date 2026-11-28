//! DEFLATE's blocks (RFC 1951, section 3.2): stored, fixed Huffman and
//! dynamic Huffman, decoded into the caller's output, which is also the
//! window back references copy from.

use super::bits::Bits;
use super::huffman::{Completeness, Huffman};
use super::{InflateError, Inflated};

/// Literal/length symbols, with the two the fixed code defines but data
/// never uses.
const LITLEN_SYMBOLS: usize = 288;
/// Distance symbols, with the two the fixed code defines but data never
/// uses.
const DIST_SYMBOLS: usize = 32;
/// The most literal/length codes a dynamic block may define.
const MAX_LITLEN_CODES: usize = 286;
/// The most distance codes a dynamic block may define.
const MAX_DIST_CODES: usize = 30;
/// Symbols of the code length code.
const CODE_LENGTH_SYMBOLS: usize = 19;
/// The symbol that ends a block.
const END_OF_BLOCK: u16 = 256;
/// The first length symbol.
const FIRST_LENGTH: u16 = 257;
/// The fewest bits a block takes (its header), which bounds the blocks of
/// an input.
const MIN_BLOCK_BITS: usize = 3;

/// Base lengths and extra bits of length symbols 257-285.
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// Base distances and extra bits of distance symbols 0-29.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// The order code length code lengths are stored in.
const CL_ORDER: [usize; CODE_LENGTH_SYMBOLS] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

type LitLen = Huffman<LITLEN_SYMBOLS>;
type Dist = Huffman<DIST_SYMBOLS>;

/// Decodes the blocks of `input` into `out`.
pub(super) fn inflate(input: &[u8], out: &mut [u8]) -> Result<Inflated, InflateError> {
    let mut bits = Bits::new(input);
    let mut written = 0;
    let mut fixed: Option<(LitLen, Dist)> = None;
    let max_blocks = input.len().saturating_mul(8) / MIN_BLOCK_BITS + 1;
    for _ in 0..max_blocks {
        let last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => stored(&mut bits, out, &mut written)?,
            1 => {
                if fixed.is_none() {
                    fixed = Some(fixed_codes()?);
                }
                if let Some((lit, dist)) = &fixed {
                    codes(&mut bits, out, &mut written, lit, dist)?;
                }
            }
            2 => {
                let (lit, dist) = dynamic_codes(&mut bits)?;
                codes(&mut bits, out, &mut written, &lit, &dist)?;
            }
            _ => return Err(InflateError::Malformed("a reserved block type")),
        }
        if last {
            return Ok(Inflated {
                written,
                consumed: bits.consumed(),
            });
        }
    }
    Err(InflateError::Malformed("no final block"))
}

/// A stored block: its bytes, as they are.
fn stored(bits: &mut Bits<'_>, out: &mut [u8], written: &mut usize) -> Result<(), InflateError> {
    bits.align();
    let header = bits.bytes(4)?;
    let len = u16::from_le_bytes([header[0], header[1]]);
    let nlen = u16::from_le_bytes([header[2], header[3]]);
    if len != !nlen {
        return Err(InflateError::Malformed(
            "a stored length and its complement differ",
        ));
    }
    let body = bits.bytes(usize::from(len))?;
    let end = *written + body.len();
    let target = out.get_mut(*written..end).ok_or(InflateError::OutputFull)?;
    target.copy_from_slice(body);
    *written = end;
    Ok(())
}

/// The fixed codes of block type 1.
fn fixed_codes() -> Result<(LitLen, Dist), InflateError> {
    let mut lengths = [0_u8; LITLEN_SYMBOLS];
    for (symbol, len) in lengths.iter_mut().enumerate() {
        *len = match symbol {
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    Ok((
        Huffman::new(&lengths, Completeness::Complete)?,
        Huffman::new(&[5; DIST_SYMBOLS - 2], Completeness::Any)?,
    ))
}

/// The codes a dynamic block's header defines.
fn dynamic_codes(bits: &mut Bits<'_>) -> Result<(LitLen, Dist), InflateError> {
    let nlen = bits.take(5)? as usize + 257;
    let ndist = bits.take(5)? as usize + 1;
    let ncode = bits.take(4)? as usize + 4;
    if nlen > MAX_LITLEN_CODES || ndist > MAX_DIST_CODES {
        return Err(InflateError::Malformed("too many length or distance codes"));
    }
    let mut cl = [0_u8; CODE_LENGTH_SYMBOLS];
    for &at in CL_ORDER.iter().take(ncode) {
        cl[at] = u8::try_from(bits.take(3)?).unwrap_or(0);
    }
    let cl_code: Huffman<CODE_LENGTH_SYMBOLS> = Huffman::new(&cl, Completeness::Complete)?;
    let mut lengths = [0_u8; MAX_LITLEN_CODES + MAX_DIST_CODES];
    let lengths = &mut lengths[..nlen + ndist];
    read_lengths(bits, &cl_code, lengths)?;
    if lengths[usize::from(END_OF_BLOCK)] == 0 {
        return Err(InflateError::Malformed("no end-of-block code"));
    }
    let (lit, dist) = lengths.split_at(nlen);
    Ok((
        Huffman::new(lit, Completeness::SingleAllowed)?,
        Huffman::new(dist, Completeness::SingleAllowed)?,
    ))
}

/// Reads the code lengths of a dynamic block, with their run-length codes.
fn read_lengths(
    bits: &mut Bits<'_>,
    cl_code: &Huffman<CODE_LENGTH_SYMBOLS>,
    lengths: &mut [u8],
) -> Result<(), InflateError> {
    let mut at = 0;
    // Each step writes at least one length.
    for _ in 0..lengths.len() {
        if at == lengths.len() {
            return Ok(());
        }
        let symbol = cl_code.decode(bits)?;
        let (value, repeat) = match symbol {
            0..=15 => (u8::try_from(symbol).unwrap_or(0), 1),
            16 => match at.checked_sub(1) {
                Some(previous) => (lengths[previous], 3 + bits.take(2)?),
                None => return Err(InflateError::Malformed("a repeat with no length before it")),
            },
            17 => (0, 3 + bits.take(3)?),
            _ => (0, 11 + bits.take(7)?),
        };
        let end = at + repeat as usize;
        let run = lengths
            .get_mut(at..end)
            .ok_or(InflateError::Malformed("code lengths overrun"))?;
        run.fill(value);
        at = end;
    }
    if at == lengths.len() {
        Ok(())
    } else {
        Err(InflateError::Malformed("code lengths underrun"))
    }
}

/// The symbols of a Huffman block, up to its end.
fn codes(
    bits: &mut Bits<'_>,
    out: &mut [u8],
    written: &mut usize,
    lit: &LitLen,
    dist: &Dist,
) -> Result<(), InflateError> {
    // Each symbol but the block's end writes at least one byte, and output
    // stops at the end of `out`.
    let max_symbols = out.len() - *written + 1;
    for _ in 0..max_symbols {
        let symbol = lit.decode(bits)?;
        match symbol.cmp(&END_OF_BLOCK) {
            std::cmp::Ordering::Less => {
                let slot = out.get_mut(*written).ok_or(InflateError::OutputFull)?;
                *slot = u8::try_from(symbol).unwrap_or(0);
                *written += 1;
            }
            std::cmp::Ordering::Equal => return Ok(()),
            std::cmp::Ordering::Greater => copy(bits, out, written, symbol, dist)?,
        }
    }
    Err(InflateError::OutputFull)
}

/// A length/distance pair: copies earlier output.
fn copy(
    bits: &mut Bits<'_>,
    out: &mut [u8],
    written: &mut usize,
    symbol: u16,
    dist: &Dist,
) -> Result<(), InflateError> {
    let i = usize::from(symbol - FIRST_LENGTH);
    let (&base, &extra) = LEN_BASE
        .get(i)
        .zip(LEN_EXTRA.get(i))
        .ok_or(InflateError::Malformed("a bad length symbol"))?;
    let len = usize::from(base) + bits.take(u32::from(extra))? as usize;
    let d = usize::from(dist.decode(bits)?);
    let (&base, &extra) = DIST_BASE
        .get(d)
        .zip(DIST_EXTRA.get(d))
        .ok_or(InflateError::Malformed("a bad distance symbol"))?;
    let back = usize::from(base) + bits.take(u32::from(extra))? as usize;
    let at = *written;
    if back > at {
        return Err(InflateError::Malformed("a distance before the start"));
    }
    let end = at + len;
    if end > out.len() {
        return Err(InflateError::OutputFull);
    }
    let from = at - back;
    if back >= len {
        out.copy_within(from..from + len, at);
    } else {
        repeat(out, from, at, len);
    }
    *written = end;
    Ok(())
}

/// An overlapping copy of `len` bytes from `from` to `at`: the last
/// `at - from` bytes repeated. Each step copies everything written so far
/// from `from` on, a whole number of periods, so the span doubles and the
/// steps are at most `log2(len) + 1`.
fn repeat(out: &mut [u8], from: usize, at: usize, len: usize) {
    debug_assert!(from < at && at + len <= out.len(), "the caller checked");
    let mut done = 0;
    let mut span = at - from;
    for _ in 0..usize::BITS {
        if done == len {
            return;
        }
        let n = span.min(len - done);
        out.copy_within(from..from + n, at + done);
        done += n;
        span += n;
    }
}
