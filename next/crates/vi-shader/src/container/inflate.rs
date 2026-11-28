//! DEFLATE (RFC 1951) and its zlib wrapper (RFC 1950), for the packed
//! native programs inside shader containers.
//!
//! A small, bounded decoder in the manner of zlib's `puff`: Huffman codes
//! are decoded a bit at a time from canonical code counts, so the tables
//! are tiny and every step is checked. Output never grows past the caller's
//! limit, and every loop ends with the input or the limit.

/// Why a stream does not inflate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum InflateError {
    /// The input ends inside the stream.
    #[error("the stream is truncated")]
    Truncated,
    /// The stream is malformed.
    #[error("the stream is malformed: {0}")]
    Malformed(&'static str),
    /// The output would exceed its limit.
    #[error("the stream inflates past its limit")]
    TooLarge,
    /// The zlib checksum does not match the output.
    #[error("the zlib checksum does not match")]
    Checksum,
}

const MAX_BITS: usize = 15;
const MAX_LITLEN: usize = 288;
const MAX_DIST: usize = 30;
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
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Inflates a zlib stream of at most `limit` bytes of output.
pub(crate) fn zlib(data: &[u8], limit: usize) -> Result<Vec<u8>, InflateError> {
    let (&cmf, &flg) = (
        data.first().ok_or(InflateError::Truncated)?,
        data.get(1).ok_or(InflateError::Truncated)?,
    );
    if cmf & 0x0F != 8 || cmf >> 4 > 7 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 {
        return Err(InflateError::Malformed("not a zlib header"));
    }
    if flg & 0x20 != 0 {
        return Err(InflateError::Malformed("a preset dictionary"));
    }
    let (out, used) = inflate(&data[2..], limit)?;
    let tail = data
        .get(2 + used..2 + used + 4)
        .ok_or(InflateError::Truncated)?;
    let stored = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]);
    if stored != adler32(&out) {
        return Err(InflateError::Checksum);
    }
    Ok(out)
}

/// Inflates a raw DEFLATE stream of at most `limit` bytes of output (the
/// shader pack's records, read by tests).
#[cfg(test)]
pub(crate) fn raw(data: &[u8], limit: usize) -> Result<Vec<u8>, InflateError> {
    inflate(data, limit).map(|(out, _)| out)
}

/// The Adler-32 checksum.
pub(crate) fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut a, mut b) = (1u32, 0u32);
    // 5552 bytes keep the sums below 2^32 before the reduction.
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    b << 16 | a
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    count: u32,
}

impl Bits<'_> {
    /// The next `need` bits (at most 16), least significant first.
    fn take(&mut self, need: u32) -> Result<u32, InflateError> {
        debug_assert!(need <= 16);
        while self.count < need {
            let byte = *self.data.get(self.pos).ok_or(InflateError::Truncated)?;
            self.pos += 1;
            self.buf |= u32::from(byte) << self.count;
            self.count += 8;
        }
        let value = self.buf & ((1 << need) - 1);
        self.buf >>= need;
        self.count -= need;
        Ok(value)
    }

    /// Drops the bits left in the current byte.
    fn align(&mut self) {
        self.buf = 0;
        self.count = 0;
    }
}

/// A canonical Huffman code: how many codes of each length, and the
/// symbols in code order.
struct Huffman<const N: usize> {
    count: [u16; MAX_BITS + 1],
    symbol: [u16; N],
}

impl<const N: usize> Huffman<N> {
    fn new(lengths: &[u8]) -> Result<Self, InflateError> {
        let mut h = Huffman {
            count: [0; MAX_BITS + 1],
            symbol: [0; N],
        };
        for &len in lengths {
            h.count[usize::from(len)] += 1;
        }
        // An over-subscribed set of lengths is no prefix code.
        let mut left: i32 = 1;
        for len in 1..=MAX_BITS {
            left = 2 * left - i32::from(h.count[len]);
            if left < 0 {
                return Err(InflateError::Malformed("an over-subscribed code"));
            }
        }
        let mut offs = [0u16; MAX_BITS + 2];
        for len in 1..=MAX_BITS {
            offs[len + 1] = offs[len] + h.count[len];
        }
        for (sym, &len) in lengths.iter().enumerate() {
            if len != 0 {
                let slot = &mut offs[usize::from(len)];
                h.symbol[usize::from(*slot)] = u16::try_from(sym).unwrap_or(0);
                *slot += 1;
            }
        }
        Ok(h)
    }

    fn decode(&self, bits: &mut Bits<'_>) -> Result<u16, InflateError> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..=MAX_BITS {
            code |= i32::try_from(bits.take(1)?).unwrap_or(0);
            let count = i32::from(self.count[len]);
            if code - count < first {
                let at = usize::try_from(index + (code - first)).unwrap_or(usize::MAX);
                return self
                    .symbol
                    .get(at)
                    .copied()
                    .ok_or(InflateError::Malformed("a bad code"));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(InflateError::Malformed("an incomplete code"))
    }
}

/// Inflates `data`; returns the output and the input bytes used.
fn inflate(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize), InflateError> {
    let mut bits = Bits {
        data,
        pos: 0,
        buf: 0,
        count: 0,
    };
    let mut out = Vec::new();
    // Every block takes at least 3 bits, so there are at most this many.
    let max_blocks = data.len().saturating_mul(8) / 3 + 1;
    for _ in 0..max_blocks {
        let last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => stored(&mut bits, &mut out, limit)?,
            1 => {
                let (lit, dist) = fixed_codes()?;
                codes(&mut bits, &mut out, limit, &lit, &dist)?;
            }
            2 => {
                let (lit, dist) = dynamic_codes(&mut bits)?;
                codes(&mut bits, &mut out, limit, &lit, &dist)?;
            }
            _ => return Err(InflateError::Malformed("a reserved block type")),
        }
        if last {
            return Ok((out, bits.pos));
        }
    }
    Err(InflateError::Malformed("no final block"))
}

fn stored(bits: &mut Bits<'_>, out: &mut Vec<u8>, limit: usize) -> Result<(), InflateError> {
    bits.align();
    let header = bits
        .data
        .get(bits.pos..bits.pos + 4)
        .ok_or(InflateError::Truncated)?;
    let len = u16::from_le_bytes([header[0], header[1]]);
    let nlen = u16::from_le_bytes([header[2], header[3]]);
    if len != !nlen {
        return Err(InflateError::Malformed(
            "a stored length and its complement differ",
        ));
    }
    bits.pos += 4;
    let len = usize::from(len);
    let body = bits
        .data
        .get(bits.pos..bits.pos + len)
        .ok_or(InflateError::Truncated)?;
    if out.len() + len > limit {
        return Err(InflateError::TooLarge);
    }
    out.extend_from_slice(body);
    bits.pos += len;
    Ok(())
}

fn fixed_codes() -> Result<(Huffman<MAX_LITLEN>, Huffman<MAX_DIST>), InflateError> {
    let mut lengths = [0u8; MAX_LITLEN];
    for (sym, len) in lengths.iter_mut().enumerate() {
        *len = match sym {
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    Ok((Huffman::new(&lengths)?, Huffman::new(&[5; MAX_DIST])?))
}

fn dynamic_codes(
    bits: &mut Bits<'_>,
) -> Result<(Huffman<MAX_LITLEN>, Huffman<MAX_DIST>), InflateError> {
    let nlen = usize::try_from(bits.take(5)?).unwrap_or(0) + 257;
    let ndist = usize::try_from(bits.take(5)?).unwrap_or(0) + 1;
    let ncode = usize::try_from(bits.take(4)?).unwrap_or(0) + 4;
    if nlen > 286 || ndist > MAX_DIST {
        return Err(InflateError::Malformed("too many codes"));
    }
    let mut cl = [0u8; 19];
    for &at in &CL_ORDER[..ncode] {
        cl[at] = u8::try_from(bits.take(3)?).unwrap_or(0);
    }
    let cl_code: Huffman<19> = Huffman::new(&cl)?;
    let mut lengths = [0u8; MAX_LITLEN + MAX_DIST];
    let mut at = 0;
    // Each step writes at least one length.
    while at < nlen + ndist {
        let sym = cl_code.decode(bits)?;
        let (value, repeat) = match sym {
            0..=15 => (u8::try_from(sym).unwrap_or(0), 1),
            16 if at > 0 => (lengths[at - 1], 3 + bits.take(2)?),
            16 => return Err(InflateError::Malformed("a repeat with no length before it")),
            17 => (0, 3 + bits.take(3)?),
            _ => (0, 11 + bits.take(7)?),
        };
        let repeat = usize::try_from(repeat).unwrap_or(usize::MAX);
        if at + repeat > nlen + ndist {
            return Err(InflateError::Malformed("code lengths overrun"));
        }
        lengths[at..at + repeat].fill(value);
        at += repeat;
    }
    if lengths[256] == 0 {
        return Err(InflateError::Malformed("no end-of-block code"));
    }
    Ok((
        Huffman::new(&lengths[..nlen])?,
        Huffman::new(&lengths[nlen..nlen + ndist])?,
    ))
}

fn codes(
    bits: &mut Bits<'_>,
    out: &mut Vec<u8>,
    limit: usize,
    lit: &Huffman<MAX_LITLEN>,
    dist: &Huffman<MAX_DIST>,
) -> Result<(), InflateError> {
    // Each symbol but the last writes at least one byte, and output stops
    // at `limit`, so a block has at most `limit + 1` symbols.
    for _ in 0..=limit {
        let sym = lit.decode(bits)?;
        match sym {
            0..=255 => {
                if out.len() >= limit {
                    return Err(InflateError::TooLarge);
                }
                out.push(u8::try_from(sym).unwrap_or(0));
            }
            256 => return Ok(()),
            _ => copy(bits, out, limit, sym, dist)?,
        }
    }
    Err(InflateError::TooLarge)
}

/// A length/distance pair: copies earlier output.
fn copy(
    bits: &mut Bits<'_>,
    out: &mut Vec<u8>,
    limit: usize,
    sym: u16,
    dist: &Huffman<MAX_DIST>,
) -> Result<(), InflateError> {
    let i = usize::from(sym - 257);
    let (base, extra) = LEN_BASE
        .get(i)
        .zip(LEN_EXTRA.get(i))
        .ok_or(InflateError::Malformed("a bad length"))?;
    let len = usize::from(*base) + usize::try_from(bits.take(u32::from(*extra))?).unwrap_or(0);
    let d = usize::from(dist.decode(bits)?);
    let (base, extra) = DIST_BASE
        .get(d)
        .zip(DIST_EXTRA.get(d))
        .ok_or(InflateError::Malformed("a bad distance"))?;
    let back = usize::from(*base) + usize::try_from(bits.take(u32::from(*extra))?).unwrap_or(0);
    if back > out.len() {
        return Err(InflateError::Malformed("a distance before the start"));
    }
    if out.len() + len > limit {
        return Err(InflateError::TooLarge);
    }
    let from = out.len() - back;
    // Overlapping copies repeat the bytes just written, so copy one at a time.
    for k in 0..len {
        let byte = out[from + k];
        out.push(byte);
    }
    Ok(())
}

/// A zlib stream of stored blocks (for tests that build containers).
#[cfg(test)]
pub(crate) fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut chunks = data.chunks(0xFFFF).peekable();
    if chunks.peek().is_none() {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    while let Some(chunk) = chunks.next() {
        out.push(u8::from(chunks.peek().is_none()));
        let len = u16::try_from(chunk.len()).unwrap();
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same pseudo-random text as the dynamic-Huffman vector was made from.
    fn skewed_text(n: usize) -> Vec<u8> {
        let alphabet = b"aaaaaaaabbbbccdefghij  ";
        let mut x: u32 = 12345;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7FFF_FFFF;
                alphabet[(x >> 16) as usize % alphabet.len()]
            })
            .collect()
    }

    /// zlib at level 9 of `skewed_text(200)`: one dynamic-Huffman block.
    const DYNAMIC: [u8; 113] = [
        0x78, 0xda, 0x1d, 0x8e, 0xdb, 0x11, 0x00, 0x21, 0x08, 0xc4, 0x5a, 0xa1, 0xb5, 0x2c, 0x3e,
        0x80, 0xfe, 0x0b, 0xb8, 0xf5, 0xfc, 0xd1, 0x49, 0x32, 0xa0, 0x58, 0xc4, 0x82, 0x8d, 0x4f,
        0x43, 0x6a, 0x7c, 0x4b, 0xd7, 0x0c, 0xc5, 0x81, 0xfa, 0x8d, 0x88, 0x4b, 0xd9, 0x8d, 0x7e,
        0x80, 0x64, 0x93, 0xa3, 0x74, 0x25, 0xee, 0x70, 0xd2, 0x90, 0x15, 0xf6, 0xb2, 0x1d, 0x3a,
        0x4e, 0x78, 0x60, 0x54, 0x32, 0x9b, 0xdb, 0x9e, 0xa5, 0x5d, 0x57, 0x07, 0xc7, 0xc5, 0xa4,
        0x81, 0xb7, 0xbf, 0x9a, 0xac, 0x74, 0x4b, 0xbc, 0x8f, 0x64, 0x3f, 0x9c, 0x21, 0x6d, 0x9b,
        0x7f, 0x93, 0xcd, 0xaa, 0x28, 0x4d, 0x53, 0x67, 0x57, 0xdc, 0xbd, 0x94, 0xab, 0x51, 0xb7,
        0x1f, 0x4e, 0xd6, 0x07, 0x16, 0x84, 0x4a, 0x02,
    ];

    #[test]
    fn a_dynamic_huffman_stream_inflates_to_its_text() {
        assert_eq!(zlib(&DYNAMIC, 200).unwrap(), skewed_text(200));
        assert_eq!(zlib(&DYNAMIC, 199), Err(InflateError::TooLarge));
    }

    #[test]
    fn fixed_huffman_streams_with_overlapping_copies_inflate() {
        let hello = [
            0x78, 0xda, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0x01, 0x68, 0x03,
            0x08, 0xb1,
        ];
        assert_eq!(zlib(&hello, 64).unwrap(), b"hello hello hello hello");
        let raw_abc = [0x4b, 0x4c, 0x4a, 0x4e, 0xc4, 0x40, 0x8a, 0x00];
        assert_eq!(raw(&raw_abc, 64).unwrap(), b"abcabcabcabcabcabcabc!");
    }

    #[test]
    fn stored_streams_round_trip() {
        let data: Vec<u8> = (0..70_000u32).map(|i| (i * 7).to_le_bytes()[0]).collect();
        assert_eq!(zlib(&zlib_stored(&data), data.len()).unwrap(), data);
        assert_eq!(zlib(&zlib_stored(&[]), 0).unwrap(), b"");
    }

    #[test]
    fn corrupt_streams_are_errors() {
        let mut bad = DYNAMIC;
        bad[112] ^= 1;
        assert_eq!(zlib(&bad, 200), Err(InflateError::Checksum));
        assert_eq!(zlib(&DYNAMIC[..60], 200), Err(InflateError::Truncated));
        assert!(
            zlib(&[0x78, 0x9c, 0x07], 10).is_err(),
            "reserved block type"
        );
        assert!(zlib(&[0x79, 0x9c], 10).is_err(), "header check");
        // A copy before the start of the output.
        assert!(raw(&[0x03, 0x02, 0x00], 10).is_err());
    }

    #[test]
    fn adler32_matches_known_values() {
        assert_eq!(adler32(b""), 1);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }
}
