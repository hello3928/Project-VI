//! Reading a frame's bits, most significant first. Past the end of the
//! data every bit reads as 0; [`Bits::overread`] says whether a read went
//! past the frame's declared end, which the decoder checks at each step.

/// A bit reader over one frame.
pub(super) struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> Bits<'a> {
    /// A reader of `data`, whose frame is `end` bits long.
    pub(super) fn new(data: &'a [u8], end: usize) -> Self {
        Self { data, pos: 0, end }
    }

    /// The next 32 bits, without taking them.
    pub(super) fn peek32(&self) -> u32 {
        let byte = self.pos / 8;
        let mut v = 0_u64;
        for i in 0..5 {
            let next = byte.checked_add(i).and_then(|at| self.data.get(at));
            v = v << 8 | u64::from(next.copied().unwrap_or(0));
        }
        let shift = 24 + u32::try_from(self.pos % 8).unwrap_or(0);
        u32::try_from((v << shift) >> 32 & u64::from(u32::MAX)).unwrap_or(0)
    }

    /// Takes `n` bits (at most 32) as a number.
    pub(super) fn read(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 32, "fields are at most 32 bits");
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.skip(n as usize);
        v
    }

    /// Takes one bit.
    pub(super) fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    /// Takes `n` bits (at most 32) as a two's complement number.
    pub(super) fn signed(&mut self, n: u32) -> i32 {
        debug_assert!((1..=32).contains(&n), "a signed field has 1 to 32 bits");
        let raw = self.read(n) << (32 - n);
        i32::from_ne_bytes(raw.to_ne_bytes()) >> (32 - n)
    }

    /// Moves on `n` bits.
    pub(super) fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n);
    }

    /// Bits taken so far.
    pub(super) fn pos(&self) -> usize {
        self.pos
    }

    /// The frame's end, in bits.
    pub(super) fn end(&self) -> usize {
        self.end
    }

    /// Whether reads went past the frame's end.
    pub(super) fn overread(&self) -> bool {
        self.pos > self.end
    }
}
