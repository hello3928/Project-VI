//! The GFX10 swizzle modes the console uses, and the address equation of
//! each mode that has one: for every coordinate bit, the address bits
//! inside a block it toggles.
//!
//! The equations are data, written as the hardware's swizzle patterns are
//! ([`pattern`]): address bit by address bit, the coordinate bits whose
//! XOR it is. The 256-byte micro tile patterns are those of addrlib's RB+
//! tables (`gfx10SwizzlePattern.h`: `GFX10_SW_256_S_RBPLUS`,
//! `GFX10_SW_256_D_RBPLUS`, `GFX10_SW_4K_S3_RBPLUS`), and a 4 KiB or
//! 64 KiB block continues the pattern from address bit 8 with Y, X (thin)
//! or Y, X, Z (thick) bits in turn. addrlib (in Mesa, `src/amd/addrlib`,
//! and AMD's PAL) is Copyright (C) 2007-2026 Advanced Micro Devices, Inc.,
//! MIT licence; it is the interoperability reference here, not a source
//! of code.
//!
//! The pipe and bank XOR modes (`_X`, `_T`) take their patterns from the
//! GPU's pipe and packer configuration (`swizzle/xor.rs`, [`AddrConfig`]). Every
//! single-sampled mode has an equation but `4KB_R_X`, for which addrlib
//! has no GFX10 pattern.

mod pattern;
mod xor;

use crate::DescError;
pub(crate) use pattern::Pattern;
use pattern::{MICRO_D, MICRO_S, MICRO_THICK};
pub use xor::{AddrConfig, PIPE_INTERLEAVE_LOG2};

/// A GFX10 swizzle mode, as the hardware numbers it (addrlib's `ADDR_SW_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwizzleMode {
    /// `ADDR_SW_LINEAR` (0): rows of 256-byte aligned pitch.
    Linear,
    /// `ADDR_SW_256B_S` (1).
    Sw256bS,
    /// `ADDR_SW_256B_D` (2).
    Sw256bD,
    /// `ADDR_SW_4KB_S` (5).
    Sw4kbS,
    /// `ADDR_SW_4KB_D` (6).
    Sw4kbD,
    /// `ADDR_SW_64KB_S` (9).
    Sw64kbS,
    /// `ADDR_SW_64KB_D` (10).
    Sw64kbD,
    /// `ADDR_SW_64KB_S_T` (17).
    Sw64kbST,
    /// `ADDR_SW_64KB_D_T` (18).
    Sw64kbDT,
    /// `ADDR_SW_4KB_S_X` (21).
    Sw4kbSX,
    /// `ADDR_SW_4KB_D_X` (22).
    Sw4kbDX,
    /// `ADDR_SW_4KB_R_X` (23).
    Sw4kbRX,
    /// `ADDR_SW_64KB_Z_X` (24).
    Sw64kbZX,
    /// `ADDR_SW_64KB_S_X` (25).
    Sw64kbSX,
    /// `ADDR_SW_64KB_D_X` (26).
    Sw64kbDX,
    /// `ADDR_SW_64KB_R_X` (27).
    Sw64kbRX,
}

/// How a mode orders the elements of its 256-byte micro tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MicroOrder {
    /// No micro tiles: linear rows.
    Linear,
    /// `_S`: standard.
    Standard,
    /// `_D`: display.
    Display,
    /// `_R`: render.
    Render,
    /// `_Z`: depth.
    Depth,
}

/// What the layout code needs to know about one mode.
#[derive(Debug, Clone, Copy)]
struct ModeInfo {
    mode: SwizzleMode,
    hw: u32,
    /// log2 of the block size in bytes; 0 for linear.
    block_log2: u32,
    order: MicroOrder,
    xor: bool,
    /// Whether a 3D surface may use the mode.
    volume: bool,
}

const fn info(
    mode: SwizzleMode,
    hw: u32,
    block_log2: u32,
    order: MicroOrder,
    xor: bool,
    volume: bool,
) -> ModeInfo {
    ModeInfo {
        mode,
        hw,
        block_log2,
        order,
        xor,
        volume,
    }
}

use MicroOrder::{Depth, Display, Render, Standard};

/// Every mode, in hardware order.
const MODES: [ModeInfo; 16] = [
    info(SwizzleMode::Linear, 0, 0, MicroOrder::Linear, false, true),
    info(SwizzleMode::Sw256bS, 1, 8, Standard, false, false),
    info(SwizzleMode::Sw256bD, 2, 8, Display, false, false),
    info(SwizzleMode::Sw4kbS, 5, 12, Standard, false, true),
    info(SwizzleMode::Sw4kbD, 6, 12, Display, false, false),
    info(SwizzleMode::Sw64kbS, 9, 16, Standard, false, true),
    info(SwizzleMode::Sw64kbD, 10, 16, Display, false, false),
    info(SwizzleMode::Sw64kbST, 17, 16, Standard, true, true),
    info(SwizzleMode::Sw64kbDT, 18, 16, Display, true, false),
    info(SwizzleMode::Sw4kbSX, 21, 12, Standard, true, true),
    info(SwizzleMode::Sw4kbDX, 22, 12, Display, true, false),
    info(SwizzleMode::Sw4kbRX, 23, 12, Render, true, false),
    info(SwizzleMode::Sw64kbZX, 24, 16, Depth, true, true),
    info(SwizzleMode::Sw64kbSX, 25, 16, Standard, true, true),
    info(SwizzleMode::Sw64kbDX, 26, 16, Display, true, true),
    info(SwizzleMode::Sw64kbRX, 27, 16, Render, true, true),
];

impl SwizzleMode {
    /// Every mode this crate knows, in hardware order.
    pub const ALL: [SwizzleMode; 16] = {
        let mut all = [SwizzleMode::Linear; 16];
        let mut i = 0;
        while i < MODES.len() {
            all[i] = MODES[i].mode;
            i += 1;
        }
        all
    };

    /// The mode with hardware number `hw`.
    ///
    /// # Errors
    ///
    /// [`DescError::UnknownSwizzleMode`] for a number GFX10 does not use
    /// for textures (the 256-byte `_R`, 4 KiB and 64 KiB `_Z` and `_R`
    /// without XOR, the variable modes and reserved numbers).
    pub fn from_hw(hw: u32) -> Result<SwizzleMode, DescError> {
        MODES
            .iter()
            .find(|m| m.hw == hw)
            .map(|m| m.mode)
            .ok_or(DescError::UnknownSwizzleMode(hw))
    }

    fn info(self) -> &'static ModeInfo {
        // `MODES` lists the variants in declaration order.
        let info = &MODES[self as usize];
        debug_assert_eq!(info.mode, self);
        info
    }

    /// The hardware number.
    #[must_use]
    pub fn hw(self) -> u32 {
        self.info().hw
    }

    /// log2 of the block size in bytes (8, 12 or 16); 0 for linear.
    #[must_use]
    pub fn block_log2(self) -> u32 {
        self.info().block_log2
    }

    /// The micro tile order.
    #[must_use]
    pub fn micro_order(self) -> MicroOrder {
        self.info().order
    }

    /// Whether addresses XOR in pipe and bank bits (`_X`, `_T`).
    #[must_use]
    pub fn is_xor(self) -> bool {
        self.info().xor
    }

    /// Whether a 3D surface may use this mode.
    #[must_use]
    pub fn allows_volume(self) -> bool {
        self.info().volume
    }
}

/// Coordinate bits an equation reads per axis: every coordinate of a
/// surface (16384 elements at most, plus a mip's place in a tail block)
/// fits in 16.
pub const COORDINATE_BITS: usize = 16;

/// What the bits of one coordinate do: bit `i` of the coordinate toggles
/// the address bits inside a block that `masks()[i]` holds. In the modes
/// without XOR only the bits inside the block's extent toggle anything,
/// one address bit each; in the XOR modes bits past it toggle pipe and
/// bank bits too.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AxisBits {
    masks: [u16; COORDINATE_BITS],
}

impl AxisBits {
    /// The address bits each coordinate bit toggles.
    #[must_use]
    pub fn masks(&self) -> &[u16; COORDINATE_BITS] {
        &self.masks
    }

    /// The bits inside a block that coordinate `c` toggles: the XOR of the
    /// masks of its set bits (bits past [`COORDINATE_BITS`] are ignored).
    #[must_use]
    pub fn deposit(&self, c: u32) -> u32 {
        let mut rest = c & 0xffff;
        let mut offset = 0;
        // One set bit is cleared a turn: at most `COORDINATE_BITS` turns.
        for _ in 0..COORDINATE_BITS {
            if rest == 0 {
                break;
            }
            offset ^= u32::from(self.masks[rest.trailing_zeros() as usize]);
            rest &= rest - 1;
        }
        offset
    }
}

/// The address equation of a block: for every X, Y and Z coordinate bit,
/// the address bits inside the block it toggles. The byte offset of an
/// element inside its block is the XOR of what its coordinate bits toggle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Equation {
    /// X, Y, Z.
    pub axes: [AxisBits; 3],
}

impl Equation {
    /// The equation of a pattern: address bit `i` is the XOR of the
    /// coordinate bits `terms[i]` names.
    fn from_pattern(terms: &[Pattern]) -> Equation {
        let mut eq = Equation::default();
        for (bit, term) in terms.iter().enumerate() {
            for (axis, &coords) in eq.axes.iter_mut().zip(term) {
                for (c, mask) in axis.masks.iter_mut().enumerate() {
                    if (coords >> c) & 1 != 0 {
                        *mask |= 1 << bit;
                    }
                }
            }
        }
        eq
    }

    /// The byte offset inside a block of element (`x`, `y`, `z`): the
    /// coordinates are whole, not taken modulo the block (the XOR modes
    /// read the bits past it).
    #[must_use]
    pub fn offset(&self, x: u32, y: u32, z: u32) -> u32 {
        self.axes[0].deposit(x) ^ self.axes[1].deposit(y) ^ self.axes[2].deposit(z)
    }

    /// The X, Y and Z coordinate bits address bit `bit` is the XOR of, as
    /// masks.
    #[must_use]
    pub fn address_bit(&self, bit: u32) -> [u16; 3] {
        self.axes.map(|axis| {
            let mut coords = 0;
            for (c, &mask) in axis.masks.iter().enumerate() {
                if (u32::from(mask) >> bit) & 1 != 0 {
                    coords |= 1 << c;
                }
            }
            coords
        })
    }

    /// log2 of how many elements in a row are contiguous in memory for
    /// elements of 2^`element_log2` bytes: the low X bits that land, one
    /// each, on the address bits right after the element's own bytes, where
    /// no other coordinate bit lands. Runs that far apart (aligned) are
    /// copied whole.
    #[must_use]
    pub fn contiguous_log2(&self, element_log2: u32) -> u32 {
        let x = &self.axes[0].masks;
        let mut n = 0;
        // At most `COORDINATE_BITS` X bits.
        for (i, &mask) in (0u32..).zip(x) {
            let Some(bit) = element_log2.checked_add(i).filter(|&b| b < 16) else {
                break;
            };
            if u32::from(mask) != 1 << bit {
                break;
            }
            n += 1;
        }
        let run = ((1u32 << n) - 1) << element_log2;
        let others = self.axes.iter().enumerate().flat_map(|(a, axis)| {
            let skip = if a == 0 { n as usize } else { 0 };
            axis.masks.iter().skip(skip)
        });
        let touched = others.fold(0u32, |all, &m| all | u32::from(m));
        // The run shrinks to the bits no other coordinate bit touches.
        let shared = (touched & run) >> element_log2;
        if shared == 0 {
            n
        } else {
            shared.trailing_zeros()
        }
    }
}

/// The axes that take address bits 8 and up, in turn.
const THIN_ORDER: [usize; 2] = [1, 0];
const THICK_ORDER: [usize; 3] = [1, 0, 2];

/// The equation of tiled mode `mode` for elements of 2^`element_log2`
/// bytes, thin or thick, under `config` (which only the XOR modes read);
/// `None` for linear, `4KB_R_X`, and element sizes past 16 bytes.
#[must_use]
pub fn equation(
    mode: SwizzleMode,
    element_log2: u32,
    thick: bool,
    config: AddrConfig,
) -> Option<Equation> {
    Some(Equation::from_pattern(&pattern_of(
        mode,
        element_log2,
        thick,
        config,
    )?))
}

/// The pattern [`equation`] is made from: address bit `i` is the XOR of
/// the coordinate bits `pattern[i]` names (the bits past the block are
/// empty).
pub(crate) fn pattern_of(
    mode: SwizzleMode,
    element_log2: u32,
    thick: bool,
    config: AddrConfig,
) -> Option<[Pattern; 16]> {
    if mode.is_xor() {
        xor::pattern(mode, element_log2, thick, config)
    } else {
        plain_pattern(mode, element_log2, thick)
    }
}

/// The pattern of a tiled mode without XOR: its micro tile, then Y, X (and
/// Z) bits in turn up to the block's size.
fn plain_pattern(mode: SwizzleMode, element_log2: u32, thick: bool) -> Option<[Pattern; 16]> {
    let info = mode.info();
    if info.xor || info.block_log2 == 0 {
        return None;
    }
    let tables = match (thick, info.order) {
        (true, _) => &MICRO_THICK,
        (false, MicroOrder::Display) => &MICRO_D,
        (false, _) => &MICRO_S,
    };
    let micro = tables.get(usize::try_from(element_log2).ok()?)?;
    let mut terms = [[0u16; 3]; 16];
    terms[..8].copy_from_slice(micro);
    // The next coordinate bit of each axis: as many as the micro tile uses.
    let mut next = [0u32; 3];
    for (n, axis) in next.iter_mut().zip(0..) {
        *n = micro.iter().fold(0u16, |all, t| all | t[axis]).count_ones();
    }
    let order: &[usize] = if thick { &THICK_ORDER } else { &THIN_ORDER };
    let block_log2 = usize::try_from(info.block_log2).ok()?;
    for (term, &axis) in terms[8..block_log2].iter_mut().zip(order.iter().cycle()) {
        term[axis] = 1 << next[axis];
        next[axis] += 1;
    }
    Some(terms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_numbers_round_trip_and_unknown_ones_are_refused() {
        for mode in SwizzleMode::ALL {
            assert_eq!(SwizzleMode::from_hw(mode.hw()), Ok(mode));
        }
        for hw in [
            3,
            4,
            7,
            8,
            11,
            12,
            13,
            14,
            15,
            16,
            19,
            20,
            28,
            31,
            32,
            u32::MAX,
        ] {
            assert_eq!(
                SwizzleMode::from_hw(hw),
                Err(DescError::UnknownSwizzleMode(hw))
            );
        }
    }

    /// In a 64 KiB `D` block of 4-byte elements, x bits go to address bits
    /// 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12, 14.
    #[test]
    fn a_64k_display_equation_spot_check() {
        let eq = equation(SwizzleMode::Sw64kbD, 2, false, AddrConfig::SERIES_X).unwrap();
        let bits = |axis: &AxisBits| -> Vec<u32> {
            let used = axis.masks().iter().take_while(|&&m| m != 0);
            used.map(|m| m.trailing_zeros()).collect()
        };
        assert_eq!(bits(&eq.axes[0]), [2, 3, 6, 9, 11, 13, 15]);
        assert_eq!(bits(&eq.axes[1]), [4, 5, 7, 8, 10, 12, 14]);
        assert_eq!(eq.offset(1, 0, 0), 1 << 2);
        assert_eq!(eq.offset(4, 0, 0), 1 << 6);
        assert_eq!(eq.offset(0, 8, 0), 1 << 8);
        assert_eq!(eq.offset(64, 64, 0), (1 << 15) | (1 << 14));
        assert_eq!(eq.offset(128, 128, 3), 0, "bits past the block");
        assert_eq!(eq.contiguous_log2(2), 2);
        assert_eq!(eq.address_bit(6), [1 << 2, 0, 0]);
        assert_eq!(eq.address_bit(1), [0; 3], "a byte inside the element");
    }

    #[test]
    fn a_run_stops_where_another_coordinate_bit_lands() {
        // X0 and X1 on bits 2 and 3, but Y5 also toggles bit 3.
        let mut terms = [[0u16; 3]; 8];
        terms[2] = [1, 0, 0];
        terms[3] = [2, 1 << 5, 0];
        terms[4] = [0, 1, 0];
        let eq = Equation::from_pattern(&terms);
        assert_eq!(eq.contiguous_log2(2), 1);
        assert_eq!(eq.offset(3, 1 << 5, 0), 1 << 2);
    }

    #[test]
    fn every_tiled_mode_but_4k_render_has_an_equation() {
        for config in [AddrConfig::SERIES_X, AddrConfig::SERIES_S] {
            for mode in SwizzleMode::ALL {
                let has = equation(mode, 2, false, config).is_some();
                let none = [SwizzleMode::Linear, SwizzleMode::Sw4kbRX];
                assert_eq!(has, !none.contains(&mode), "{mode:?}");
            }
            assert!(equation(SwizzleMode::Sw4kbS, 5, false, config).is_none());
            assert!(equation(SwizzleMode::Sw64kbRX, 5, false, config).is_none());
        }
    }

    /// A 128x128 block of 4-byte elements in `64KB_R_X` on Series X: X7
    /// (the next block's first column) toggles address bits 8 and 15
    /// (`Y4^X7^Y7`, `Y6^X7`), and an array slice's Z0 toggles bit 11
    /// (`Z0^X5^Y6`).
    #[test]
    fn a_64k_render_xor_spot_check() {
        let eq = equation(SwizzleMode::Sw64kbRX, 2, false, AddrConfig::SERIES_X).unwrap();
        assert_eq!(eq.offset(128, 0, 0), (1 << 8) | (1 << 15));
        assert_eq!(eq.offset(0, 0, 1), 1 << 11);
        assert_eq!(eq.offset(1, 0, 0), 1 << 2);
        assert_eq!(eq.address_bit(8), [1 << 7, (1 << 4) | (1 << 7), 0]);
        assert_eq!(eq.contiguous_log2(2), 2);
        // Series S XORs other bits.
        let s = equation(SwizzleMode::Sw64kbRX, 2, false, AddrConfig::SERIES_S).unwrap();
        assert_eq!(s.offset(128, 0, 0), (1 << 11) | (1 << 15));
    }
}
