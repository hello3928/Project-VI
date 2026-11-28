//! The bitstream's prefix codes, built at compile time from (symbol, code
//! length) lists in code order, the way the reference decoder builds them
//! from lengths: each symbol takes the next free code of its length.

use super::bits::Bits;
use super::tables::{
    COEF0_LENS, COEF0_SYMS, COEF1, SCALE, SCALE_RL, VEC1, VEC2, VEC4_LENS, VEC4_SYMS,
};

/// A prefix code: per symbol its code (left-aligned in 32 bits), length
/// and value, sorted by code.
pub(super) struct Vlc<const N: usize> {
    codes: [(u32, u8, i32); N],
}

impl<const N: usize> Vlc<N> {
    /// The code of `symbols[i] + offset` with length `lengths[i]`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "`From` is not callable in a const fn; `code` stays below 2^32 \
                  before the last code, since the lists are prefix codes"
    )]
    const fn build(symbols: &[u16; N], lengths: &[u8; N], offset: i32) -> Self {
        let mut codes = [(0_u32, 0_u8, 0_i32); N];
        let mut code = 0_u64;
        let mut i = 0;
        while i < N {
            let len = lengths[i];
            assert!(len >= 1 && len <= 32, "a code is 1 to 32 bits");
            codes[i] = (code as u32, len, symbols[i] as i32 + offset);
            code += 1 << (32 - len as u32);
            i += 1;
        }
        Self { codes }
    }

    /// The code of `pairs[i].0 + offset` with length `pairs[i].1`.
    const fn from_pairs(pairs: &[(u16, u8); N], offset: i32) -> Self {
        let mut symbols = [0_u16; N];
        let mut lengths = [0_u8; N];
        let mut i = 0;
        while i < N {
            symbols[i] = pairs[i].0;
            lengths[i] = pairs[i].1;
            i += 1;
        }
        Self::build(&symbols, &lengths, offset)
    }

    /// Reads one symbol. Bits that start no code (past a list's last
    /// code) read as its last symbol.
    pub(super) fn read(&self, bits: &mut Bits<'_>) -> i32 {
        let v = bits.peek32();
        let i = self.codes.partition_point(|c| c.0 <= v).saturating_sub(1);
        let (_, len, symbol) = self.codes[i];
        bits.skip(usize::from(len));
        symbol
    }

    /// The code of `symbol`, left-aligned, and its length, for the tests'
    /// encoder.
    #[cfg(test)]
    pub(super) fn code_of(&self, symbol: i32) -> Option<(u32, u8)> {
        self.codes
            .iter()
            .find(|c| c.2 == symbol)
            .map(|&(code, len, _)| (code, len))
    }
}

/// Scale factor deltas, -60 to 60.
pub(super) static SCALE_CODE: Vlc<121> = Vlc::from_pairs(&SCALE, -60);
/// Run-level scale factor codes.
pub(super) static SCALE_RL_CODE: Vlc<120> = Vlc::from_pairs(&SCALE_RL, 0);
/// Run-level coefficient codes of table 0.
pub(super) static COEF0_CODE: Vlc<272> = Vlc::build(&COEF0_SYMS, &COEF0_LENS, 0);
/// Run-level coefficient codes of table 1.
pub(super) static COEF1_CODE: Vlc<244> = Vlc::from_pairs(&COEF1, 0);
/// Four coefficients of up to 15 each, packed in nibbles; -1 escapes.
pub(super) static VEC4_CODE: Vlc<127> = Vlc::build(&VEC4_SYMS, &VEC4_LENS, -1);
/// Two coefficients of up to 15 each; -1 escapes.
pub(super) static VEC2_CODE: Vlc<137> = Vlc::from_pairs(&VEC2, -1);
/// One coefficient; the last symbol escapes to a large value.
pub(super) static VEC1_CODE: Vlc<101> = Vlc::from_pairs(&VEC1, 0);

#[cfg(test)]
mod tests {
    use super::super::tables::{VEC2, VEC4_SYMS};
    use super::*;

    /// Lengths handed out in table order make a complete prefix code:
    /// every code starts where the last one ended, on its own boundary,
    /// and the blocks tile the 32-bit space. A gap would leave patterns
    /// that decode to nothing; an overlap would make two symbols share a
    /// prefix.
    fn check_complete<const N: usize>(name: &str, vlc: &Vlc<N>) {
        assert_eq!(vlc.codes[0].0, 0, "{name}: the first code is not zero");
        let mut next = 0_u64;
        for (i, &(code, len, _)) in vlc.codes.iter().enumerate() {
            assert!((1..=32).contains(&len), "{name}[{i}]: length {len}");
            assert_eq!(u64::from(code), next, "{name}[{i}]: not canonical");
            assert_eq!(next & ((1 << (32 - len)) - 1), 0, "{name}[{i}]: unaligned");
            next += 1 << (32 - len);
        }
        assert_eq!(next, 1 << 32, "{name}: incomplete or over-subscribed");
    }

    /// Every code decodes at its first word and at the last word of its
    /// block, taking its length in bits.
    fn check_decodes<const N: usize>(name: &str, vlc: &Vlc<N>) {
        let read = |word: u32| {
            let bytes = word.to_be_bytes();
            let mut bits = Bits::new(&bytes, 32);
            (vlc.read(&mut bits), bits.pos())
        };
        for (i, &(code, len, symbol)) in vlc.codes.iter().enumerate() {
            let expected = (symbol, usize::from(len));
            assert_eq!(read(code), expected, "{name}[{i}]: at its code");
            let top = vlc
                .codes
                .get(i + 1)
                .map_or(u32::MAX, |&(next, ..)| next - 1);
            assert_eq!(read(top), expected, "{name}[{i}]: last word of its block");
        }
    }

    fn symbols<const N: usize>(vlc: &Vlc<N>) -> Vec<i32> {
        let mut v: Vec<i32> = vlc.codes.iter().map(|c| c.2).collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn every_code_is_complete_and_decodes_across_its_block() {
        check_complete("scale", &SCALE_CODE);
        check_complete("scale_rl", &SCALE_RL_CODE);
        check_complete("coef0", &COEF0_CODE);
        check_complete("coef1", &COEF1_CODE);
        check_complete("vec4", &VEC4_CODE);
        check_complete("vec2", &VEC2_CODE);
        check_complete("vec1", &VEC1_CODE);
        check_decodes("scale", &SCALE_CODE);
        check_decodes("scale_rl", &SCALE_RL_CODE);
        check_decodes("coef0", &COEF0_CODE);
        check_decodes("coef1", &COEF1_CODE);
        check_decodes("vec4", &VEC4_CODE);
        check_decodes("vec2", &VEC2_CODE);
        check_decodes("vec1", &VEC1_CODE);
    }

    /// The offsets: scale factors by -60, packed vectors by -1 (so the raw
    /// zero is their escape), the rest as they are.
    #[test]
    fn symbols_carry_their_offsets() {
        assert_eq!(symbols(&SCALE_CODE), (-60..=60).collect::<Vec<_>>());
        assert_eq!(symbols(&SCALE_RL_CODE), (0..=119).collect::<Vec<_>>());
        assert_eq!(symbols(&COEF0_CODE), (0..=271).collect::<Vec<_>>());
        assert_eq!(symbols(&COEF1_CODE), (0..=243).collect::<Vec<_>>());
        assert_eq!(symbols(&VEC1_CODE), (0..=100).collect::<Vec<_>>());
        let mut want: Vec<i32> = VEC4_SYMS.iter().map(|&s| i32::from(s) - 1).collect();
        want.sort_unstable();
        assert_eq!(symbols(&VEC4_CODE), want);
        let mut want: Vec<i32> = VEC2.iter().map(|&(s, _)| i32::from(s) - 1).collect();
        want.sort_unstable();
        assert_eq!(symbols(&VEC2_CODE), want);
    }
}
