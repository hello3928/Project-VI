//! What a record decodes to, and what every format shares: the two back
//! references of a record, the residual codes, and the block bit writer.
//!
//! A record names two references, one for the endpoints and one for the
//! indices: 0 for none, `r` for the block `r` back, and before the first
//! block an entry of the format's dictionary. Its other symbols are the
//! residuals against them.

/// Blocks a reference can reach back.
pub(super) const HISTORY: usize = 256;

/// Endpoints and indices of BC1, BC3, BC4 and BC5: small unsigned values,
/// summed per element modulo the element's width.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Plain {
    pub(super) ep: [u8; 8],
    pub(super) ix: [u8; 32],
}

/// BC6H endpoints: endpoint 0 R G B, then endpoints 1-3, left-aligned and
/// biased.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Bc6Ep {
    pub(super) e: [[u16; 3]; 4],
}

/// BC6H indices and the mode that sets their width.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Bc6Ix {
    pub(super) mode: u8,
    pub(super) ix: [i16; 16],
}

/// BC7 endpoints: the control word, and per subset R0 R1 G0 G1 B0 B1 A0
/// A1, left-aligned.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Bc7Ep {
    pub(super) ctrl: u16,
    pub(super) rows: [[u16; 8]; 3],
}

/// BC7 indices: the primary and secondary sets and their widths.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Bc7Ix {
    pub(super) bits: [u8; 2],
    pub(super) ix: [[i16; 16]; 2],
}

/// `N` copies of `v` on the heap, never on the stack.
pub(super) fn boxed_array<T: Clone, const N: usize>(v: T) -> Box<[T; N]> {
    vec![v; N]
        .into_boxed_slice()
        .try_into()
        .ok()
        .expect("a vector of N elements is an array of N")
}

/// Two 4-bit symbols, the first on the even bits.
pub(super) fn interleave(a: u8, b: u8) -> u8 {
    let mut v = 0;
    for k in 0..4 {
        v |= ((a >> k) & 1) << (2 * k);
        v |= ((b >> k) & 1) << (2 * k + 1);
    }
    v
}

/// The record's endpoint and index references. A paired record spreads
/// each over two 4-bit symbols.
pub(super) fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (interleave(s[0], s[1]), interleave(s[2], s[3]))
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Block `i`'s reference `r` (below 256): `zero` for none, else the block
/// `r` back, or before the first block the dictionary.
pub(super) fn pick<'a, T>(
    i: usize,
    r: usize,
    history: &'a [T; HISTORY],
    dictionary: &'a [T; 255],
    zero: &'a T,
) -> &'a T {
    debug_assert!(r < HISTORY);
    match r {
        0 => zero,
        r if r <= i => &history[(i - r) % HISTORY],
        r => &dictionary[(r - i - 1) % dictionary.len()],
    }
}

/// Zigzag residual (0, -1, 1, -2, ...) modulo 2^`bits`.
pub(super) fn zigzag(v: u8, bits: u32) -> u8 {
    let mask = u8::MAX.checked_shr(8 - bits.min(8)).unwrap_or(0);
    ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
}

/// A byte's even and odd bits as two zigzag-coded 4-bit residuals.
pub(super) fn nibbles(b: u8, odd_first: bool) -> [i16; 2] {
    let half = |v: u8| {
        let mut h = 0u8;
        for k in 0..4 {
            h |= ((v >> (2 * k)) & 1) << k;
        }
        h
    };
    let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
    let (even, odd) = (z(half(b)), z(half(b >> 1)));
    if odd_first { [odd, even] } else { [even, odd] }
}

/// Index residual plus reference, both left-aligned to 16 bits at their
/// own widths, back to `bits` bits (signed).
pub(super) fn add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    let up = |v: i16, b: u8| {
        if b == 0 || b > 16 {
            0
        } else {
            v.cast_unsigned() << (16 - b)
        }
    };
    let sum = up(cur, bits).wrapping_add(up(refv, ref_bits)).cast_signed();
    if bits == 0 || bits > 16 {
        0
    } else {
        sum >> (16 - bits)
    }
}

/// Little-endian bit writer for one 128-bit block; bits past the end are
/// dropped.
#[derive(Debug, Default)]
pub(super) struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    /// Appends the low `n` bits of `value` (`n` at most 64).
    pub(super) fn put(&mut self, value: u64, n: u32) {
        debug_assert!(n <= 64);
        if n > 0 && self.at < 128 {
            let mask = (1u128 << n) - 1;
            self.v |= (u128::from(value) & mask) << self.at;
        }
        self.at = self.at.saturating_add(n);
    }

    /// The block's 16 bytes.
    pub(super) fn bytes(&self) -> [u8; 16] {
        self.v.to_le_bytes()
    }
}

/// Public BC7 and BC6H anchor indices: second subset of two.
pub(super) const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];

/// Public BC7 anchor indices: second subset of three.
pub(super) const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];

/// Public BC7 anchor indices: third subset of three.
pub(super) const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_codes() {
        assert_eq!([0, 1, 2, 3, 4].map(|v| zigzag(v, 8)), [0, 255, 1, 254, 2]);
        assert_eq!(zigzag(3, 5), 30);
        assert_eq!(interleave(0b1111, 0), 0b0101_0101);
        assert_eq!(references(&[0, 1], false), (1, 1));
        assert_eq!(references(&[1, 3], false), (2, 3));
        assert_eq!(nibbles(0b10, false), [0, -1]);
        assert_eq!(add_index(-1, 3, 2, 3), 1);
        assert_eq!(add_index(5, 0, 2, 3), 0);
    }

    #[test]
    fn the_bit_writer_drops_bits_past_the_block() {
        let mut w = Bits::default();
        w.put(0b101, 3);
        w.put(u64::MAX, 64);
        w.put(u64::MAX, 64);
        w.put(1, 1);
        let v = u128::from_le_bytes(w.bytes());
        assert_eq!(v & 7, 0b101);
        assert_eq!(v >> 3, u128::MAX >> 3);
    }
}
