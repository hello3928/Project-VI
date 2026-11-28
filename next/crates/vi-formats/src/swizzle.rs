//! The GFX10 swizzle modes the console uses, and the address equation of
//! each mode that has one: for every coordinate bit inside a block, the
//! address bit it lands on.
//!
//! The equations are data. The 256-byte micro tile patterns come from
//! addrlib's RB+ tables in Mesa (`src/amd/addrlib`, `gfx10SwizzlePattern.h`:
//! `GFX10_SW_256_S_RBPLUS`, `GFX10_SW_256_D_RBPLUS`, `GFX10_SW_4K_S3_RBPLUS`),
//! and a 4 KiB or 64 KiB block continues the pattern from address bit 8 with
//! Y, X (thin) or Y, X, Z (thick) bits in turn. addrlib is
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc., MIT licence.
//!
//! The pipe and bank XOR modes (`_X`, `_T`) have a layout here but no
//! equation: their addresses depend on the GPU's pipe and bank
//! configuration, which differs between Series X and Series S.

use crate::DescError;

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

/// Where the bits of one coordinate go: bit `i` of the coordinate inside a
/// block lands on address bit `bits[i]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AxisBits {
    bits: [u8; 16],
    len: u8,
}

impl AxisBits {
    const fn from(bits: &[u8]) -> AxisBits {
        let mut axis = AxisBits {
            bits: [0; 16],
            len: 0,
        };
        let mut i = 0;
        while i < bits.len() {
            axis = axis.push(bits[i]);
            i += 1;
        }
        axis
    }

    const fn push(self, bit: u8) -> AxisBits {
        assert!(
            (self.len as usize) < 16,
            "a block has at most 16 address bits"
        );
        let mut next = self;
        next.bits[self.len as usize] = bit;
        next.len += 1;
        next
    }

    /// The address bit of each coordinate bit.
    #[must_use]
    pub fn bits(&self) -> &[u8] {
        &self.bits[..usize::from(self.len)]
    }

    /// The block's extent along this axis: 2 to the number of bits.
    #[must_use]
    pub fn extent(&self) -> u32 {
        1 << self.len
    }

    /// The byte offset inside a block of coordinate `c` (taken modulo the
    /// extent).
    #[must_use]
    pub fn deposit(&self, c: u32) -> u32 {
        let mut offset = 0;
        for (i, &to) in self.bits().iter().enumerate() {
            offset |= ((c >> i) & 1) << to;
        }
        offset
    }

    /// How many of the low coordinate bits land on consecutive address
    /// bits from `first` up: elements that far apart are contiguous.
    #[must_use]
    pub fn contiguous_from(&self, first: u32) -> u32 {
        let mut n = 0;
        for (i, &to) in (0u32..).zip(self.bits()) {
            if u32::from(to) != first + i {
                break;
            }
            n += 1;
        }
        n
    }
}

/// The address equation of a block: where each X, Y and Z coordinate bit
/// lands in the byte offset inside the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Equation {
    /// X, Y, Z.
    pub axes: [AxisBits; 3],
}

impl Equation {
    /// The byte offset inside a block of element (`x`, `y`, `z`), each
    /// taken modulo the block's extent.
    #[must_use]
    pub fn offset(&self, x: u32, y: u32, z: u32) -> u32 {
        self.axes[0].deposit(x) | self.axes[1].deposit(y) | self.axes[2].deposit(z)
    }
}

/// One micro tile pattern: for X, Y and Z, the address bits of the
/// coordinate bits in order.
type Micro = [&'static [u8]; 3];

/// Thin standard micro tiles by log2 element size.
const MICRO_S: [Micro; 5] = [
    [&[0, 1, 2, 3], &[4, 5, 6, 7], &[]],
    [&[1, 2, 3, 7], &[4, 5, 6], &[]],
    [&[2, 3, 7], &[4, 5, 6], &[]],
    [&[3, 6, 7], &[4, 5], &[]],
    [&[6, 7], &[4, 5], &[]],
];

/// Thin display micro tiles by log2 element size.
const MICRO_D: [Micro; 5] = [
    [&[0, 1, 2, 6], &[4, 3, 5, 7], &[]],
    [&[1, 2, 3, 7], &[4, 5, 6], &[]],
    [&[2, 3, 6], &[4, 5, 7], &[]],
    [&[3, 5, 6], &[4, 7], &[]],
    [&[4, 6], &[5, 7], &[]],
];

/// Thick (3D) micro tiles by log2 element size, for the 3D `_S` and `_D`
/// modes.
const MICRO_THICK: [Micro; 5] = [
    [&[0, 1, 6], &[3, 5], &[2, 4, 7]],
    [&[1, 6], &[3, 5], &[2, 4, 7]],
    [&[2, 6], &[3, 5], &[4, 7]],
    [&[3, 6], &[5], &[4, 7]],
    [&[6], &[5], &[4, 7]],
];

/// The axes that take address bits 8 and up, in turn.
const THIN_ORDER: [usize; 2] = [1, 0];
const THICK_ORDER: [usize; 3] = [1, 0, 2];

/// The equation of a non-XOR tiled mode for elements of 2^`element_log2`
/// bytes, thin or thick; `None` for linear and the XOR modes.
#[must_use]
pub fn equation(mode: SwizzleMode, element_log2: u32, thick: bool) -> Option<Equation> {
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
    let mut eq = Equation::default();
    for (axis, bits) in eq.axes.iter_mut().zip(micro) {
        *axis = AxisBits::from(bits);
    }
    let order: &[usize] = if thick { &THICK_ORDER } else { &THIN_ORDER };
    for (bit, &axis) in (8..info.block_log2).zip(order.iter().cycle()) {
        let bit = u8::try_from(bit).ok()?;
        eq.axes[axis] = eq.axes[axis].push(bit);
    }
    Some(eq)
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

    #[test]
    fn every_micro_tile_covers_256_bytes_once() {
        for tables in [&MICRO_S, &MICRO_D, &MICRO_THICK] {
            for (e, micro) in tables.iter().enumerate() {
                let mut used: Vec<u8> = micro.iter().flat_map(|a| a.iter().copied()).collect();
                used.extend((0..e).map(|b| u8::try_from(b).unwrap()));
                used.sort_unstable();
                assert_eq!(used, (0..8).collect::<Vec<u8>>(), "element log2 {e}");
            }
        }
    }

    /// In a 64 KiB `D` block of 4-byte elements, x bits go to address bits
    /// 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12, 14.
    #[test]
    fn a_64k_display_equation_spot_check() {
        let eq = equation(SwizzleMode::Sw64kbD, 2, false).unwrap();
        assert_eq!(eq.axes[0].bits(), &[2, 3, 6, 9, 11, 13, 15]);
        assert_eq!(eq.axes[1].bits(), &[4, 5, 7, 8, 10, 12, 14]);
        assert_eq!(eq.offset(1, 0, 0), 1 << 2);
        assert_eq!(eq.offset(4, 0, 0), 1 << 6);
        assert_eq!(eq.offset(0, 8, 0), 1 << 8);
        assert_eq!(eq.offset(64, 64, 0), (1 << 15) | (1 << 14));
        assert_eq!(eq.axes[0].contiguous_from(2), 2);
    }

    #[test]
    fn xor_and_linear_modes_have_no_equation() {
        for mode in SwizzleMode::ALL {
            let has = equation(mode, 2, false).is_some();
            assert_eq!(
                has,
                !mode.is_xor() && mode != SwizzleMode::Linear,
                "{mode:?}"
            );
        }
        assert!(equation(SwizzleMode::Sw4kbS, 5, false).is_none());
    }
}
