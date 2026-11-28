//! DEFLATE's bit order: bits are taken from the least significant end of
//! each byte, and multi-bit fields are least significant bit first.
//!
//! The reader keeps up to 64 bits buffered, refilled a byte at a time;
//! past the end of the input it simply has fewer bits, and a read of more
//! than it has is [`InflateError::Truncated`].

use super::InflateError;

/// Bytes one refill takes at most.
const REFILL_BYTES: usize = 7;

/// A bit reader over a whole input.
pub(super) struct Bits<'a> {
    data: &'a [u8],
    /// The next byte not yet in the buffer.
    pos: usize,
    buf: u64,
    /// Bits in `buf`.
    count: u32,
}

impl<'a> Bits<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            count: 0,
        }
    }

    /// Tops the buffer up to at least 57 bits, or to the end of the input.
    #[inline]
    pub(super) fn refill(&mut self) {
        if let Some(word) = self.data.get(self.pos..self.pos + 8) {
            // Eight bytes at once. The bits of the bytes not counted land
            // where those bytes belong, so ORing them in again on the next
            // refill changes nothing; no read looks past `count`.
            let word = u64::from_le_bytes([
                word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
            ]);
            self.buf |= word << self.count;
            let take = (63 - self.count) / 8;
            self.pos += take as usize;
            self.count += take * 8;
            return;
        }
        for _ in 0..REFILL_BYTES {
            if self.count > 56 {
                return;
            }
            let Some(&byte) = self.data.get(self.pos) else {
                return;
            };
            self.buf |= u64::from(byte) << self.count;
            self.count += 8;
            self.pos += 1;
        }
    }

    /// The buffered bits, least significant first, and how many there are
    /// (after a refill: at least 57, unless the input has ended).
    #[inline]
    pub(super) fn peek(&self) -> (u64, u32) {
        (self.buf, self.count)
    }

    /// Drops `n` buffered bits; `n` is at most what [`Bits::peek`] gave.
    #[inline]
    pub(super) fn consume(&mut self, n: u32) {
        debug_assert!(n <= self.count, "consumes only bits it has");
        self.buf = self.buf.checked_shr(n).unwrap_or(0);
        self.count -= n.min(self.count);
    }

    /// The next `n` bits (at most 32) as a number.
    #[inline]
    pub(super) fn take(&mut self, n: u32) -> Result<u32, InflateError> {
        debug_assert!(n <= 32, "fields are at most 32 bits");
        if self.count < n {
            self.refill();
            if self.count < n {
                return Err(InflateError::Truncated);
            }
        }
        let mask = (1_u64 << n) - 1;
        let value = u32::try_from(self.buf & mask).unwrap_or(0);
        self.consume(n);
        Ok(value)
    }

    /// Drops the bits left in the byte being read and gives the buffered
    /// whole bytes back to the input, so the input is read by bytes next.
    pub(super) fn align(&mut self) {
        let partial = self.count % 8;
        self.consume(partial);
        self.pos -= (self.count / 8) as usize;
        self.buf = 0;
        self.count = 0;
    }

    /// The next `n` bytes, after [`Bits::align`].
    pub(super) fn bytes(&mut self, n: usize) -> Result<&'a [u8], InflateError> {
        debug_assert!(self.count == 0, "byte reads follow an align");
        let end = self.pos.checked_add(n).ok_or(InflateError::Truncated)?;
        let bytes = self
            .data
            .get(self.pos..end)
            .ok_or(InflateError::Truncated)?;
        self.pos = end;
        Ok(bytes)
    }

    /// Input bytes taken so far, counting a byte partly read as taken.
    pub(super) fn consumed(&self) -> usize {
        self.pos - (self.count / 8) as usize
    }
}
