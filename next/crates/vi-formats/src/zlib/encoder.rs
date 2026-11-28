//! A small DEFLATE encoder for tests: stored blocks, and fixed-Huffman
//! blocks with greedy LZ77 matching, so tests build their own streams.

use super::adler32;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Writes bits least significant first.
#[derive(Default)]
pub(crate) struct BitWriter {
    pub(crate) out: Vec<u8>,
    acc: u64,
    count: u32,
}

impl BitWriter {
    /// `n` bits of `value`, least significant first.
    pub(crate) fn bits(&mut self, value: u32, n: u32) {
        self.acc |= u64::from(value) << self.count;
        self.count += n;
        while self.count >= 8 {
            self.out.push(self.acc.to_le_bytes()[0]);
            self.acc >>= 8;
            self.count -= 8;
        }
    }

    /// A Huffman code of `len` bits, most significant bit first.
    pub(crate) fn code(&mut self, code: u32, len: u32) {
        self.bits(code.reverse_bits() >> (32 - len), len);
    }

    /// Pads to a byte boundary with zeros.
    pub(crate) fn align(&mut self) {
        if self.count > 0 {
            self.bits(0, 8 - self.count);
        }
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.align();
        self.out
    }
}

/// The zlib header we write: 32 KiB window, default level.
const ZLIB_HEADER: [u8; 2] = [0x78, 0x9c];

/// Wraps a raw DEFLATE stream of `data` as zlib.
pub(crate) fn zlib_wrap(raw: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = ZLIB_HEADER.to_vec();
    out.extend_from_slice(raw);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Stored blocks of at most `chunk` bytes (at most 65535).
pub(crate) fn raw_stored(data: &[u8], chunk: usize) -> Vec<u8> {
    let mut w = BitWriter::default();
    let mut pieces = data.chunks(chunk.clamp(1, 0xFFFF)).peekable();
    if pieces.peek().is_none() {
        w.bits(1, 3);
        w.align();
        w.out.extend_from_slice(&[0, 0, 0xFF, 0xFF]);
    }
    while let Some(piece) = pieces.next() {
        w.bits(u32::from(pieces.peek().is_none()), 3);
        w.align();
        let len = u16::try_from(piece.len()).unwrap();
        w.out.extend_from_slice(&len.to_le_bytes());
        w.out.extend_from_slice(&(!len).to_le_bytes());
        w.out.extend_from_slice(piece);
    }
    w.finish()
}

/// The fixed literal/length code of `symbol`: code and length.
fn fixed_litlen(symbol: u32) -> (u32, u32) {
    match symbol {
        0..=143 => (0x30 + symbol, 8),
        144..=255 => (0x190 + symbol - 144, 9),
        256..=279 => (symbol - 256, 7),
        _ => (0xC0 + symbol - 280, 8),
    }
}

/// Writes a length/distance pair with the fixed codes.
fn fixed_pair(w: &mut BitWriter, len: usize, back: usize) {
    let i = LEN_BASE
        .iter()
        .rposition(|&b| usize::from(b) <= len)
        .unwrap();
    let (code, bits) = fixed_litlen(257 + u32::try_from(i).unwrap());
    w.code(code, bits);
    w.bits(
        u32::try_from(len - usize::from(LEN_BASE[i])).unwrap(),
        u32::from(LEN_EXTRA[i]),
    );
    let d = DIST_BASE
        .iter()
        .rposition(|&b| usize::from(b) <= back)
        .unwrap();
    w.code(u32::try_from(d).unwrap(), 5);
    w.bits(
        u32::try_from(back - usize::from(DIST_BASE[d])).unwrap(),
        u32::from(DIST_EXTRA[d]),
    );
}

/// One fixed-Huffman block of all of `data`, matched greedily against the
/// last `window` bytes (at most 32768) with matches up to 258 bytes.
pub(crate) fn raw_fixed(data: &[u8], window: usize) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.bits(1 | 1 << 1, 3);
    let mut at = 0;
    while at < data.len() {
        let (len, back) = longest_match(data, at, window.min(32_768));
        if len >= 3 {
            fixed_pair(&mut w, len, back);
            at += len;
        } else {
            let (code, bits) = fixed_litlen(u32::from(data[at]));
            w.code(code, bits);
            at += 1;
        }
    }
    let (code, bits) = fixed_litlen(256);
    w.code(code, bits);
    w.finish()
}

/// The longest match for `data[at..]` within `window` bytes back: its
/// length and distance. Brute force: tests use short inputs.
fn longest_match(data: &[u8], at: usize, window: usize) -> (usize, usize) {
    let mut best = (0, 0);
    for back in 1..=window.min(at) {
        let len = (0..258.min(data.len() - at))
            .take_while(|&k| data[at + k] == data[at - back + k])
            .count();
        if len > best.0 {
            best = (len, back);
        }
    }
    best
}
