//! Swizzle patterns as the hardware states them, address bit by address
//! bit: `"0 0 X0 X1 Y0 Y1 Y2 X2"` is the 256-byte standard micro tile of
//! 4-byte elements, address bits 0 to 7. A word is `0` (no coordinate bit:
//! a byte inside an element) or the coordinate bits whose XOR that
//! address bit is, `X`, `Y` or `Z` and the bit's index, joined by `^`
//! (`Z1^Y5^X6`). Patterns are parsed at compile time: a malformed one does
//! not build.
//!
//! The micro tiles here are those of addrlib's RB+ tables
//! (`gfx10SwizzlePattern.h`, `GFX10_SW_PATTERN_NIBBLE01`): hardware
//! constants, written out because there is no rule that gives them.

/// One address bit of a pattern: the X, Y and Z coordinate bits whose XOR
/// it is, as masks.
pub(crate) type Pattern = [u16; 3];

/// The coordinate axis a pattern letter names.
const fn axis(letter: u8) -> usize {
    assert!(
        letter == b'X' || letter == b'Y' || letter == b'Z',
        "a pattern term is X, Y or Z and an index"
    );
    (letter - b'X') as usize
}

/// Parses one term at `at` (`X12`); returns its axis, its index and where
/// the term ends.
const fn term(text: &[u8], at: usize) -> (usize, u32, usize) {
    let axis = axis(text[at]);
    let mut i = at + 1;
    let mut index = 0u32;
    while i < text.len() && text[i].is_ascii_digit() {
        index = index * 10 + (text[i] - b'0') as u32;
        i += 1;
    }
    assert!(i > at + 1, "a pattern term has an index");
    assert!(index < 16, "a pattern term names a coordinate bit below 16");
    (axis, index, i)
}

/// Parses `N` address bits (see the module comment).
pub(super) const fn bits<const N: usize>(text: &str) -> [Pattern; N] {
    let s = text.as_bytes();
    let mut out = [[0u16; 3]; N];
    let mut bit = 0;
    let mut i = 0;
    while i < s.len() {
        if s[i] == b' ' {
            i += 1;
            continue;
        }
        assert!(bit < N, "more address bits than the pattern holds");
        if s[i] == b'0' {
            i += 1;
            assert!(i == s.len() || s[i] == b' ', "0 stands alone");
        } else {
            loop {
                let (a, index, end) = term(s, i);
                assert!(out[bit][a] & (1 << index) == 0, "a coordinate bit twice");
                out[bit][a] |= 1 << index;
                i = end;
                if i < s.len() && s[i] == b'^' {
                    i += 1;
                } else {
                    break;
                }
            }
            assert!(i == s.len() || s[i] == b' ', "words are apart");
        }
        bit += 1;
    }
    assert!(bit == N, "fewer address bits than the pattern holds");
    out
}

/// A 256-byte micro tile: address bits 0 to 7.
pub(super) type Micro = [Pattern; 8];

/// Thin standard (`_S`) micro tiles by log2 element size.
pub(super) const MICRO_S: [Micro; 5] = [
    bits("X0 X1 X2 X3 Y0 Y1 Y2 Y3"),
    bits("0  X0 X1 X2 Y0 Y1 Y2 X3"),
    bits("0  0  X0 X1 Y0 Y1 Y2 X2"),
    bits("0  0  0  X0 Y0 Y1 X1 X2"),
    bits("0  0  0  0  Y0 Y1 X0 X1"),
];

/// Thin display (`_D`) micro tiles by log2 element size.
pub(super) const MICRO_D: [Micro; 5] = [
    bits("X0 X1 X2 Y1 Y0 Y2 X3 Y3"),
    bits("0  X0 X1 X2 Y0 Y1 Y2 X3"),
    bits("0  0  X0 X1 Y0 Y1 X2 Y2"),
    bits("0  0  0  X0 Y0 X1 X2 Y1"),
    bits("0  0  0  0  X0 Y0 X1 Y1"),
];

/// Thin render (`_R`) micro tiles by log2 element size: standard for 1-
/// and 2-byte elements, display for the rest.
pub(super) const MICRO_R: [Micro; 5] = [MICRO_S[0], MICRO_S[1], MICRO_D[2], MICRO_D[3], MICRO_D[4]];

/// Thin depth (`_Z`) micro tiles by log2 element size: X and Y in turn.
pub(super) const MICRO_Z: [Micro; 5] = [
    bits("X0 Y0 X1 Y1 X2 Y2 X3 Y3"),
    bits("0  X0 Y0 X1 Y1 X2 Y2 X3"),
    bits("0  0  X0 Y0 X1 Y1 X2 Y2"),
    bits("0  0  0  X0 Y0 X1 Y1 X2"),
    bits("0  0  0  0  X0 Y0 X1 Y1"),
];

/// Thick (3D) standard micro tiles by log2 element size.
pub(super) const MICRO_THICK: [Micro; 5] = [
    bits("X0 X1 Z0 Y0 Z1 Y1 X2 Z2"),
    bits("0  X0 Z0 Y0 Z1 Y1 X1 Z2"),
    bits("0  0  X0 Y0 Z0 Y1 X1 Z1"),
    bits("0  0  0  X0 Z0 Y0 X1 Z1"),
    bits("0  0  0  0  Z0 Y0 X0 Z1"),
];

/// Thick (3D) display micro tiles by log2 element size (`64KB_D_X` on a
/// volume).
pub(super) const MICRO_THICK_D: [Micro; 5] = [
    bits("X0 X1 Z0 Y0 Y1 Z1 X2 Z2"),
    bits("0  X0 Z0 Y0 X1 Z1 Y1 Z2"),
    bits("0  0  X0 Y0 X1 Z0 Y1 Z1"),
    bits("0  0  0  X0 Y0 Z0 X1 Z1"),
    bits("0  0  0  0  X0 Z0 Y0 Z1"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_notation_reads_terms_and_xors() {
        let p: [Pattern; 4] = bits("0 X3 Z1^Y5^X6 Y12");
        assert_eq!(p, [[0, 0, 0], [8, 0, 0], [64, 32, 2], [0, 4096, 0]]);
    }

    /// Every micro tile holds 256 bytes once: the element's own bytes and
    /// one coordinate bit on each other address bit, the bits of each axis
    /// used from 0 up.
    #[test]
    fn every_micro_tile_covers_256_bytes_once() {
        let all = [
            &MICRO_S,
            &MICRO_D,
            &MICRO_R,
            &MICRO_Z,
            &MICRO_THICK,
            &MICRO_THICK_D,
        ];
        for tables in all {
            for (e, micro) in tables.iter().enumerate() {
                for (bit, term) in micro.iter().enumerate() {
                    let ones: u32 = term.iter().map(|m| m.count_ones()).sum();
                    assert_eq!(ones, u32::from(bit >= e), "element log2 {e} bit {bit}");
                }
                for axis in 0..3 {
                    let used = micro.iter().fold(0u16, |all, t| all | t[axis]);
                    assert_eq!(used & used.wrapping_add(1), 0, "{e} axis {axis}");
                }
            }
        }
    }
}
