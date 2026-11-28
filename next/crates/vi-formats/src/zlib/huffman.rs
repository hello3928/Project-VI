//! DEFLATE's canonical Huffman codes (RFC 1951, section 3.2.2), built from
//! code lengths and decoded through a table of their first
//! [`FAST_BITS`] bits; codes longer than that are found by a canonical walk
//! from the code counts, as zlib's `puff` does.

use super::InflateError;
use super::bits::Bits;

/// The longest code DEFLATE allows.
pub(super) const MAX_BITS: usize = 15;
/// Bits the lookup table covers.
pub(super) const FAST_BITS: u32 = 10;
/// Entries of the lookup table.
const FAST_SIZE: usize = 1 << FAST_BITS;
/// [`MAX_BITS`] as a bit count.
const LONGEST: u32 = 15;
/// Bits of a table entry that hold the code length.
const LENGTH_BITS: u32 = 4;

/// Which sets of code lengths are accepted besides complete codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Completeness {
    /// Only a complete code (the code length code).
    Complete,
    /// A complete code, no code at all, or a single code of one bit
    /// (literal/length and distance codes, as zlib accepts them).
    SingleAllowed,
    /// Any code that is not over-subscribed (the fixed distance code,
    /// which leaves two codes unused).
    Any,
}

/// A canonical Huffman code over symbols below `N`.
pub(super) struct Huffman<const N: usize> {
    /// For each value of the next [`FAST_BITS`] bits: the symbol shifted
    /// left by [`LENGTH_BITS`] and its code's length, or 0 when the code is
    /// longer.
    fast: [u16; FAST_SIZE],
    /// Codes of each length.
    count: [u16; MAX_BITS + 1],
    /// The symbols in code order.
    symbol: [u16; N],
}

impl<const N: usize> Huffman<N> {
    /// The code `lengths` (one per symbol, 0 for an unused symbol) give.
    ///
    /// # Errors
    ///
    /// [`InflateError::Malformed`] for more lengths than symbols, a length
    /// above [`MAX_BITS`], an over-subscribed set, or an incomplete one
    /// `completeness` does not accept.
    pub(super) fn new(lengths: &[u8], completeness: Completeness) -> Result<Self, InflateError> {
        if lengths.len() > N {
            return Err(InflateError::Malformed("too many code lengths"));
        }
        let mut count = [0_u16; MAX_BITS + 1];
        for &len in lengths {
            let slot = count
                .get_mut(usize::from(len))
                .ok_or(InflateError::Malformed("a code longer than 15 bits"))?;
            *slot += 1;
        }
        check_counts(&count, completeness)?;
        let mut code = Self {
            fast: [0; FAST_SIZE],
            count,
            symbol: [0; N],
        };
        code.order_symbols(lengths);
        code.fill_fast(lengths);
        Ok(code)
    }

    /// Puts the symbols in code order: by length, then by symbol.
    fn order_symbols(&mut self, lengths: &[u8]) {
        let mut next = [0_u16; MAX_BITS + 2];
        for len in 1..=MAX_BITS {
            next[len + 1] = next[len] + self.count[len];
        }
        for (symbol, &len) in (0_u16..).zip(lengths) {
            if len != 0 {
                let slot = &mut next[usize::from(len)];
                self.symbol[usize::from(*slot)] = symbol;
                *slot += 1;
            }
        }
    }

    /// Fills the lookup table with every code of at most [`FAST_BITS`].
    fn fill_fast(&mut self, lengths: &[u8]) {
        let mut next_code = [0_u32; MAX_BITS + 1];
        let mut code = 0_u32;
        // Unused symbols (length 0) take no codes.
        let mut shorter = 0_u16;
        for (next, &count) in next_code.iter_mut().zip(&self.count).skip(1) {
            code = (code + u32::from(shorter)) << 1;
            *next = code;
            shorter = count;
        }
        for (symbol, &len) in (0_u16..).zip(lengths) {
            let len32 = u32::from(len);
            if len == 0 || len32 > FAST_BITS {
                continue;
            }
            let code = next_code[usize::from(len)];
            next_code[usize::from(len)] += 1;
            let reversed = (code.reverse_bits() >> (32 - len32)) as usize;
            let entry = symbol << LENGTH_BITS | u16::from(len);
            let stride = 1_usize << len32;
            for slot in self.fast.iter_mut().skip(reversed).step_by(stride) {
                *slot = entry;
            }
        }
    }

    /// Decodes the next symbol.
    ///
    /// # Errors
    ///
    /// [`InflateError::Truncated`] when the input ends inside the code;
    /// [`InflateError::Malformed`] for bits that are no code.
    #[inline]
    pub(super) fn decode(&self, bits: &mut Bits<'_>) -> Result<u16, InflateError> {
        let (mut buf, mut have) = bits.peek();
        if have < LONGEST {
            bits.refill();
            (buf, have) = bits.peek();
        }
        let index = usize::try_from(buf & (FAST_SIZE as u64 - 1)).unwrap_or(0);
        let entry = self.fast[index];
        if entry != 0 {
            let len = u32::from(entry & ((1 << LENGTH_BITS) - 1));
            if len > have {
                return Err(InflateError::Truncated);
            }
            bits.consume(len);
            return Ok(entry >> LENGTH_BITS);
        }
        self.decode_long(bits, buf, have)
    }

    /// The canonical walk, for codes the table does not hold.
    fn decode_long(&self, bits: &mut Bits<'_>, buf: u64, have: u32) -> Result<u16, InflateError> {
        let (mut code, mut first, mut index) = (0_i32, 0_i32, 0_i32);
        for len in 1..=MAX_BITS {
            let len32 = u32::try_from(len).unwrap_or(u32::MAX);
            if len32 > have {
                return Err(InflateError::Truncated);
            }
            code |= i32::from((buf >> (len - 1)) & 1 == 1);
            let count = i32::from(self.count[len]);
            if code - count < first {
                bits.consume(len32);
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
        Err(InflateError::Malformed("bits that are no code"))
    }
}

/// Checks that the counts of each code length make a prefix code that
/// `completeness` accepts.
fn check_counts(
    count: &[u16; MAX_BITS + 1],
    completeness: Completeness,
) -> Result<(), InflateError> {
    let mut left = 1_i32;
    for &codes in &count[1..] {
        left = 2 * left - i32::from(codes);
        if left < 0 {
            return Err(InflateError::Malformed("an over-subscribed code"));
        }
    }
    let used: u16 = count[1..].iter().sum();
    let accepted = match completeness {
        Completeness::Complete => left == 0,
        Completeness::SingleAllowed => left == 0 || used == 0 || (used == 1 && count[1] == 1),
        Completeness::Any => true,
    };
    if accepted {
        Ok(())
    } else {
        Err(InflateError::Malformed("an incomplete code"))
    }
}
