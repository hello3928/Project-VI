//! The pipe and bank XOR modes (`_X`, `_T`): the console GPU's address
//! configuration, stated here and nowhere else, and the swizzle pattern
//! it gives each mode.
//!
//! In these modes the address bits from the pipe interleave (bit 8) up
//! are XORs of coordinate bits, some of them past the block (higher X and
//! Y bits, the array slice or depth slice), so that neighbouring blocks,
//! rows and slices spread over the GPU's memory pipes and banks. Which
//! bits depends on how many pipes and packers the GPU has. AMD's addrlib
//! is the interoperability reference (`gfx10addrlib.cpp`:
//! `HwlInitGlobalParams`, `GetSwizzlePatternInfo`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`, `HwlComputePipeBankXor`;
//! `gfx10SwizzlePattern.h`: the `GFX10_SW_*_RBPLUS_PATINFO` rows and the
//! `GFX10_SW_PATTERN_NIBBLE2` and `3` entries they name; in Mesa,
//! `src/amd/addrlib`, and AMD's PAL; Copyright (C) 2007-2026 Advanced
//! Micro Devices, Inc., MIT licence). The patterns below are its rows for
//! the two configurations here, address bits 8 to 15, written out because
//! they are hardware constants that no rule gives; bits 0 to 7 are the
//! micro tiles of [`super::pattern`], the same in every configuration.
//!
//! An address is made as `ComputeSurfaceAddrFromCoordMacroTiled` makes
//! it: slice, mip and block offsets add; inside the block the pattern is
//! evaluated on the whole coordinates (a tail mip's place in the tail
//! block added, the array slice or depth slice as Z), XOR the surface's
//! pipe and bank XOR from bit 8 up.
//!
//! Not here: `4KB_R_X` (addrlib has no GFX10 pattern for it), and
//! multisampled surfaces.

use super::pattern::{
    MICRO_D, MICRO_R, MICRO_S, MICRO_THICK, MICRO_THICK_D, MICRO_Z, Micro, Pattern, bits,
};
use crate::SwizzleMode;

/// log2 of the pipe interleave in bytes: the address bit the pipe and
/// bank bits start at. addrlib asserts 256 bytes for every GFX10 part and
/// has no patterns for any other (`HwlInitGlobalParams`); certain.
pub const PIPE_INTERLEAVE_LOG2: u32 = 8;

/// Address bits between the pipe bits and the bank bits of the pipe and
/// bank XOR (addrlib's `ColumnBits`).
const COLUMN_BITS: u32 = 2;

/// The most bank bits a surface's pipe and bank XOR has (`BankBits`).
const BANK_BITS: u32 = 4;

/// The console GPU's address configuration: the fields of `GB_ADDR_CONFIG`
/// that choose an XOR mode's pattern. Only the configurations below
/// exist.
///
/// Both use the RB+ patterns (addrlib's `supportRbPlus`), which addrlib
/// gives every GFX10.3 (RDNA 2) part it knows (Navi 21 to 24 and the APUs
/// after them); the console GPUs are RDNA 2. Confidence: high.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AddrConfig {
    name: &'static str,
    pipes_log2: u32,
    packers_log2: u32,
}

impl AddrConfig {
    /// Xbox Series X, the configuration [`crate::Layout::new`] uses.
    ///
    /// - **16 pipes.** Not published for the console. Every GFX10.3 part
    ///   whose `GB_ADDR_CONFIG` Mesa records has 16 (Navi 21 `0x444`,
    ///   Navi 22 `0x344`, `ac_surface_test`), so this is the family's
    ///   documented value. Confidence: medium.
    /// - **8 packers.** addrlib counts two packers a shader array
    ///   (`m_numSaLog2 = m_numPkrLog2 - 1`; Navi 21's 8 arrays have 16,
    ///   Navi 22's 4 have 8), and the Series X GPU has 4 shader arrays
    ///   (2 shader engines of 2, 56 compute units of which 52 are on).
    ///   Confidence: medium.
    pub const SERIES_X: AddrConfig = AddrConfig {
        name: "Xbox Series X: 16 pipes, 8 packers",
        pipes_log2: 4,
        packers_log2: 3,
    };

    /// Xbox Series S: 16 pipes as above (confidence: low), 4 packers for
    /// its 2 shader arrays (one shader engine; confidence: low).
    pub const SERIES_S: AddrConfig = AddrConfig {
        name: "Xbox Series S: 16 pipes, 4 packers",
        pipes_log2: 4,
        packers_log2: 2,
    };

    /// What the configuration is and where its values come from, for logs.
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// log2 of the number of memory pipes.
    #[must_use]
    pub fn pipes_log2(&self) -> u32 {
        self.pipes_log2
    }

    /// log2 of the number of packers.
    #[must_use]
    pub fn packers_log2(&self) -> u32 {
        self.packers_log2
    }

    fn patterns(&self) -> &'static XorPatterns {
        if self.packers_log2 == 3 {
            &PIPES_16_PACKERS_8
        } else {
            &PIPES_16_PACKERS_4
        }
    }

    /// The bits of a surface's pipe and bank XOR that a block of
    /// 2^`block_log2` bytes keeps, as addrlib masks them
    /// (`ComputeSurfaceAddrFromCoordMacroTiled`): the pipe bits, and bank
    /// bits above two column bits when the block is large enough.
    #[must_use]
    pub fn pipe_bank_mask(&self, block_log2: u32) -> u32 {
        let pipes = (1 << self.pipes_log2) - 1;
        let below = PIPE_INTERLEAVE_LOG2 + self.pipes_log2 + COLUMN_BITS;
        let banks = block_log2.saturating_sub(below).min(BANK_BITS);
        pipes | (((1 << banks) - 1) << (self.pipes_log2 + COLUMN_BITS))
    }
}

/// Address bits 8 to 15 of a pattern.
type High = [Pattern; 8];

/// One configuration's patterns, by family and log2 element size.
struct XorPatterns {
    /// `_S_X` and `_D_X` (4 KiB blocks take the first four bits).
    sx: [High; 5],
    /// `64KB_R_X`, 2D and thin 3D.
    rx: [High; 5],
    /// `64KB_Z_X`, 2D and thin 3D.
    zx: [High; 5],
    /// Thick `_S_X` (4 KiB blocks take the first four bits).
    s3x: [High; 5],
    /// Thick `64KB_D_X`. addrlib's equation table leaves out its 8- and
    /// 16-byte rows (one bit XORs four coordinate bits, more than its
    /// equations hold); the pattern is still the hardware's.
    d3x: [High; 5],
}

/// `_S_T` and `_D_T`: the same rows in both configurations here.
const PRT: [High; 5] = [
    bits("Y4^X7 X4^Y7 Y5^X6 X5^Y6 Y6 X6 Y7 X7"),
    bits("Y3^X7 X4^Y6 Y4^X6 X5^Y5 Y5 X6 Y6 X7"),
    bits("Y3^X6 X3^Y6 Y4^X5 X4^Y5 Y5 X5 Y6 X6"),
    bits("Y2^X6 X3^Y5 Y3^X5 X4^Y4 Y4 X5 Y5 X6"),
    bits("Y2^X5 X2^Y5 Y3^X4 X3^Y4 Y4 X4 Y5 X5"),
];

/// Thick `64KB_S_T`: the same rows in both configurations here.
const PRT_THICK: [High; 5] = [
    bits("Y2 X3 Z3^Y4^X5 Y3^X4^Z4 X4 Z4 Y4 X5"),
    bits("Y2 X2 Z3^X4^Y4 X3^Y3^Z4 X3 Z4 Y4 X4"),
    bits("Y2 X2 Z2^X4^Y4 X3^Y3^Z3 X3 Z3 Y4 X4"),
    bits("Y1 X2 Z2^Y3^X4 Y2^X3^Z3 X3 Z3 Y3 X4"),
    bits("Y1 X1 Z2^X3^Y3 X2^Y2^Z3 X2 Z3 Y3 X3"),
];

/// 16 pipes, 8 packers (addrlib's "16 pipes (8 PKRs)" rows).
const PIPES_16_PACKERS_8: XorPatterns = XorPatterns {
    sx: [
        bits("Y4^X7 Z2^X4^Y7 Z1^Y5^X6 Z0^X5^Y6 Y6 X6 Y7 X7"),
        bits("Y3^X7 Z2^X4^Y6 Z1^Y4^X6 Z0^X5^Y5 Y5 X6 Y6 X7"),
        bits("Y3^X6 Z2^X3^Y6 Z1^Y4^X5 Z0^X4^Y5 Y5 X5 Y6 X6"),
        bits("Y2^X6 Z2^X3^Y5 Z1^Y3^X5 Z0^X4^Y4 Y4 X5 Y5 X6"),
        bits("Y2^X5 X2^Z2^Y5 Z1^Y3^X4 Z0^X3^Y4 Y4 X4 Y5 X5"),
    ],
    rx: [
        bits("Y4^X7^Y7 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6 X6 Y6 X7^Y8 Y7^X8"),
        bits("Y4^X7^Y7 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6 Y3 X6 X7^Y7 Y6^X8"),
        bits("Y4^X7^Y7 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6 X3 Y3 X6^Y7 Y6^X7"),
        bits("Y4^X7^Y7 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6 Y2 X3 Y3^X7 X6^Y6"),
        bits("Y4^X7^Y7 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6 X2 Y2 Y3^X6 X3^Y6"),
    ],
    zx: [
        bits("Y4^X7^Y7 Z1^X4^Y4 Z0^Y5^X6 X5^Y6 X6 Y6 X7^Y8 Y7^X8"),
        bits("Y4^X7^Y7 Z1^X4^Y4 Z0^Y5^X6 X5^Y6 Y3 X6 X7^Y7 Y6^X8"),
        bits("Y4^X7^Y7 Z1^X4^Y4 Z0^Y5^X6 X5^Y6 X3 Y3 X6^Y7 Y6^X7"),
        bits("Y4^X7^Y7 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6 Y2 X3 Y3^X7 X6^Y6"),
        bits("Y4^X7^Y7 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6 X2 Y2 Y3^X6 X3^Y6"),
    ],
    s3x: [
        bits("Y2^X6^Z6 X3^Y5^Z5 Z3^Y4^X5 Y3^X4^Z4 X4 Z4 Y4 X5"),
        bits("Y2^X5^Z6 X2^Y5^Z5 Z3^X4^Y4 X3^Y3^Z4 X3 Z4 Y4 X4"),
        bits("Y2^X5^Z5 X2^Z4^Y5 Z2^X4^Y4 X3^Y3^Z3 X3 Z3 Y4 X4"),
        bits("Y1^X5^Z5 X2^Y4^Z4 Z2^Y3^X4 Y2^X3^Z3 X3 Z3 Y3 X4"),
        bits("Y1^X4^Z5 X1^Y4^Z4 Z2^X3^Y3 X2^Y2^Z3 X2 Z3 Y3 X3"),
    ],
    d3x: [
        bits("Y4^X7^Y7 X4^Y4 Y2^Y5^X6 X5^Y6 Y3 Z3 X3 Z4"),
        bits("Y4^X7^Y7 X4^Y4 Y2^Y5^X6 Z3^X5^Y6 Y3 X2 Z4 X3"),
        bits("Y4^X7^Y7 X4^Y4 Y2^Y5^X6 Z2^X5^Y6 Y3 X2 Z3 X3"),
        bits("Z3^Y4^X7^Y7 X4^Y4 Y1^Y5^X6 Z2^X5^Y6 Y2 X2 Y3 X3"),
        bits("Z3^Y4^X7^Y7 Y1^X4^Y4 X1^Y5^X6 Z2^X5^Y6 Y2 X2 Y3 X3"),
    ],
};

/// 16 pipes, 4 packers (addrlib's "16 pipes (4 PKRs)" rows).
const PIPES_16_PACKERS_4: XorPatterns = XorPatterns {
    sx: [
        bits("Y4^X7 X4^Y7 Z1^Y5^X6 Z0^X5^Y6 Y6 X6 Y7 X7"),
        bits("Y3^X7 X4^Y6 Z1^Y4^X6 Z0^X5^Y5 Y5 X6 Y6 X7"),
        bits("Y3^X6 X3^Y6 Z1^Y4^X5 Z0^X4^Y5 Y5 X5 Y6 X6"),
        bits("Y2^X6 X3^Y5 Z1^Y3^X5 Z0^X4^Y4 Y4 X5 Y5 X6"),
        bits("Y2^X5 X2^Y5 Z1^Y3^X4 Z0^X3^Y4 Y4 X4 Y5 X5"),
    ],
    rx: [
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^X7^Y7 X6 Y6 X7^Y8 Y7^X8"),
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^X7^Y7 Y3 X6 Y6^X8 X7^Y7"),
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^X7^Y7 X3 Y3 X6^Y7 Y6^X7"),
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^X7^Y7 Y2 X3 Y3^X7 X6^Y6"),
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^X7^Y7 X2 Y2 X3^Y6 Y3^X6"),
    ],
    zx: [
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^Y6 X6 Y6 X7^Y8 Y7^X8"),
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^Y6 Y3 X6 Y6^X8 X7^Y7"),
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^Y6 X3 Y3 X6^Y7 Y6^X7"),
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^Y6 Y2 X3 Y3^X7 X6^Y6"),
        bits("Y4^X6^Y6 Z1^X4^Y4 Z0^X5^Y5 X5^Y6 X2 Y2 X3^Y6 Y3^X6"),
    ],
    s3x: [
        bits("Y2^X6^Z6 X3^Y5^Z5 Z3^Y4^X5 Y3^X4^Z4 X4 Z4 Y4 X5"),
        bits("Y2^X5^Z6 X2^Y5^Z5 Z3^X4^Y4 X3^Y3^Z4 X3 Z4 Y4 X4"),
        bits("Y2^X5^Z5 X2^Z4^Y5 Z2^X4^Y4 X3^Y3^Z3 X3 Z3 Y4 X4"),
        bits("Y1^X5^Z5 X2^Y4^Z4 Z2^Y3^X4 Y2^X3^Z3 X3 Z3 Y3 X4"),
        bits("Y1^X4^Z5 X1^Y4^Z4 Z2^X3^Y3 X2^Y2^Z3 X2 Z3 Y3 X3"),
    ],
    d3x: [
        bits("Y4^X6^Y6 X4^Y4 X5^Y5 Z3^X6 Y2 Y3 X3 Z4"),
        bits("Y4^X6^Y6 X4^Y4 Y2^X5^Y5 Z3^X6 Y3 X2 Z4 X3"),
        bits("Y4^X6^Y6 X4^Y4 Y2^X5^Y5 Z2^X6 Y3 X2 Z3 X3"),
        bits("Z3^Y4^X6^Y6 X4^Y4 Y1^X5^Y5 Z2^X6 Y2 X2 Y3 X3"),
        bits("Z3^Y4^X6^Y6 Y1^X4^Y4 X1^X5^Y5 Z2^X6 Y2 X2 Y3 X3"),
    ],
};

/// The micro tiles and the rows above them of an XOR mode, thin or thick,
/// under `config`; `None` for a mode without XOR, `4KB_R_X`, and a mode
/// that holds no volume.
fn family(
    mode: SwizzleMode,
    thick: bool,
    config: AddrConfig,
) -> Option<(&'static [Micro; 5], &'static [High; 5])> {
    use SwizzleMode::{
        Sw4kbDX, Sw4kbSX, Sw64kbDT, Sw64kbDX, Sw64kbRX, Sw64kbST, Sw64kbSX, Sw64kbZX,
    };
    let p = config.patterns();
    Some(match (mode, thick) {
        (Sw4kbSX | Sw64kbSX, false) => (&MICRO_S, &p.sx),
        (Sw4kbDX | Sw64kbDX, false) => (&MICRO_D, &p.sx),
        (Sw64kbST, false) => (&MICRO_S, &PRT),
        (Sw64kbDT, false) => (&MICRO_D, &PRT),
        // A volume in `_R` or `_Z` is thin: each depth slice its own.
        (Sw64kbRX, false) => (&MICRO_R, &p.rx),
        (Sw64kbZX, false) => (&MICRO_Z, &p.zx),
        (Sw4kbSX | Sw64kbSX, true) => (&MICRO_THICK, &p.s3x),
        (Sw64kbST, true) => (&MICRO_THICK, &PRT_THICK),
        (Sw64kbDX, true) => (&MICRO_THICK_D, &p.d3x),
        _ => return None,
    })
}

/// The pattern of XOR mode `mode` for elements of 2^`element_log2` bytes,
/// thin or thick, under `config`: address bit `i` is the XOR of the
/// coordinate bits `pattern[i]` names, for the block's bits (the rest are
/// empty); `None` where [`family`] has none.
pub(crate) fn pattern(
    mode: SwizzleMode,
    element_log2: u32,
    thick: bool,
    config: AddrConfig,
) -> Option<[Pattern; 16]> {
    let (micro, high) = family(mode, thick, config)?;
    let e = usize::try_from(element_log2).ok()?;
    let block_log2 = usize::try_from(mode.block_log2()).ok()?;
    let mut out = [[0u16; 3]; 16];
    out[..8].copy_from_slice(micro.get(e)?);
    out[8..block_log2].copy_from_slice(high.get(e)?.get(..block_log2 - 8)?);
    Some(out)
}
