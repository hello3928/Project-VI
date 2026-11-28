//! Instruction operands: registers, inline constants, literals and the
//! read-only special sources, from the operand codes of the encodings.
//!
//! Scalar operand codes (7 bits for destinations, 8 for scalar sources, 9
//! for vector sources, where 256-511 are VGPRs):
//!
//! ```text
//! 0-105 s0-s105   106/107 vcc_lo/hi   108-123 ttmp0-15   124 m0   125 null
//! 126/127 exec_lo/hi   128-192 0..64   193-208 -1..-16   235-239 sources
//! 240-248 0.5 -0.5 1.0 -1.0 2.0 -2.0 4.0 -4.0 1/(2pi)   251-254 vccz execz
//! scc lds_direct   255 literal   (233/234 DPP8, 249 SDWA, 250 DPP16)
//! ```

/// A register range: the first register and the number of dwords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegRange {
    /// First register number within its file.
    pub first: u8,
    /// Dwords covered (at least 1).
    pub count: u8,
}

/// The named scalar registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NamedReg {
    /// `vcc_lo` (with 2 dwords: `vcc`).
    VccLo,
    /// `vcc_hi`.
    VccHi,
    /// `m0`.
    M0,
    /// `null`: reads 0, writes are dropped.
    Null,
    /// `exec_lo` (with 2 dwords: `exec`).
    ExecLo,
    /// `exec_hi`.
    ExecHi,
}

/// The inline floating-point constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InlineFloat {
    /// 0.5
    Half,
    /// -0.5
    NegHalf,
    /// 1.0
    One,
    /// -1.0
    NegOne,
    /// 2.0
    Two,
    /// -2.0
    NegTwo,
    /// 4.0
    Four,
    /// -4.0
    NegFour,
    /// 1 / (2 pi)
    InvTwoPi,
}

impl InlineFloat {
    /// The constant as an `f32`.
    #[must_use]
    pub fn value(self) -> f32 {
        match self {
            InlineFloat::Half => 0.5,
            InlineFloat::NegHalf => -0.5,
            InlineFloat::One => 1.0,
            InlineFloat::NegOne => -1.0,
            InlineFloat::Two => 2.0,
            InlineFloat::NegTwo => -2.0,
            InlineFloat::Four => 4.0,
            InlineFloat::NegFour => -4.0,
            InlineFloat::InvTwoPi => 0.159_154_94,
        }
    }
}

const FLOATS: [InlineFloat; 9] = [
    InlineFloat::Half,
    InlineFloat::NegHalf,
    InlineFloat::One,
    InlineFloat::NegOne,
    InlineFloat::Two,
    InlineFloat::NegTwo,
    InlineFloat::Four,
    InlineFloat::NegFour,
    InlineFloat::InvTwoPi,
];

/// Read-only special sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecialSource {
    /// `src_shared_base` (235).
    SharedBase,
    /// `src_shared_limit` (236).
    SharedLimit,
    /// `src_private_base` (237).
    PrivateBase,
    /// `src_private_limit` (238).
    PrivateLimit,
    /// `src_pops_exiting_wave_id` (239).
    PopsExitingWaveId,
    /// `src_vccz` (251).
    Vccz,
    /// `src_execz` (252).
    Execz,
    /// `src_scc` (253).
    Scc,
    /// `src_lds_direct` (254).
    LdsDirect,
}

/// One operand of an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    /// SGPRs `s0`-`s105`.
    Sgpr(RegRange),
    /// Trap temporaries `ttmp0`-`ttmp15`.
    Ttmp(RegRange),
    /// A named scalar register; `count` 2 for `vcc` and `exec`.
    Named {
        /// The register.
        reg: NamedReg,
        /// Dwords covered.
        count: u8,
    },
    /// VGPRs `v0`-`v255`.
    Vgpr(RegRange),
    /// An inline integer, -16 to 64.
    Int(i8),
    /// An inline floating-point constant.
    Float(InlineFloat),
    /// A read-only special source.
    Special(SpecialSource),
    /// The 32-bit literal that follows the instruction.
    Literal(u32),
    /// An interpolation attribute and channel (0-3 = x-w); `high` selects
    /// the upper 16-bit half.
    Attr {
        /// Attribute index (0-63).
        index: u8,
        /// Channel (0-3).
        chan: u8,
        /// The upper half of a 16-bit pair.
        high: bool,
    },
    /// The parameter `v_interp_mov_f32` reads: 0 `p10`, 1 `p20`, 2 `p0`.
    InterpParam(u8),
    /// A small immediate in a register field (`s_atc_probe`).
    Imm(u8),
}

/// Operand code of `null`.
pub const NULL: u8 = 125;
/// Operand code of `vcc_lo`.
pub const VCC_LO: u8 = 106;
/// Operand code of `exec_lo`.
pub const EXEC_LO: u8 = 126;
/// Operand code of a literal.
pub const LITERAL: u16 = 255;

/// Why an operand code is not an operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CodeError {
    /// A reserved code (209-234, 249, 250 outside their encodings).
    Reserved(u16),
    /// A literal where no literal may be.
    NoLiteral,
}

/// The scalar register for a 7-bit code (destinations, SGPR fields).
#[must_use]
pub fn scalar(code: u8, count: u8) -> Operand {
    debug_assert!(code < 128, "scalar register codes are 7 bits");
    let count = count.max(1);
    match code {
        0..=105 => Operand::Sgpr(RegRange { first: code, count }),
        106 => named(NamedReg::VccLo, count),
        107 => named(NamedReg::VccHi, count),
        108..=123 => Operand::Ttmp(RegRange {
            first: code - 108,
            count,
        }),
        124 => named(NamedReg::M0, count),
        125 => named(NamedReg::Null, count),
        126 => named(NamedReg::ExecLo, count),
        _ => named(NamedReg::ExecHi, count),
    }
}

fn named(reg: NamedReg, count: u8) -> Operand {
    Operand::Named { reg, count }
}

/// The VGPR range at `first`.
#[must_use]
pub fn vgpr(first: u8, count: u8) -> Operand {
    Operand::Vgpr(RegRange {
        first,
        count: count.max(1),
    })
}

/// The operand for a source code: 8-bit scalar or 9-bit vector. `literal`
/// is the instruction's literal dword, if it may have one.
pub(crate) fn source(code: u16, count: u8, literal: Option<u32>) -> Result<Operand, CodeError> {
    debug_assert!(code < 512, "source codes are 9 bits");
    let low = u8::try_from(code & 0xFF).unwrap_or(0);
    Ok(match code {
        0..=127 => scalar(low, count),
        128..=192 => Operand::Int(i8::try_from(code - 128).unwrap_or(0)),
        193..=208 => Operand::Int(-i8::try_from(code - 192).unwrap_or(0)),
        235..=239 => Operand::Special(SPECIALS[usize::from(code - 235)]),
        240..=248 => Operand::Float(FLOATS[usize::from(code - 240)]),
        251..=254 => Operand::Special(SPECIALS[usize::from(code - 251) + 5]),
        LITERAL => Operand::Literal(literal.ok_or(CodeError::NoLiteral)?),
        256..=511 => vgpr(low, count),
        _ => return Err(CodeError::Reserved(code)),
    })
}

const SPECIALS: [SpecialSource; 9] = [
    SpecialSource::SharedBase,
    SpecialSource::SharedLimit,
    SpecialSource::PrivateBase,
    SpecialSource::PrivateLimit,
    SpecialSource::PopsExitingWaveId,
    SpecialSource::Vccz,
    SpecialSource::Execz,
    SpecialSource::Scc,
    SpecialSource::LdsDirect,
];

impl Operand {
    /// The source code of the operand, as an encoder writes it; `None` for
    /// operands that are not sources (attributes, immediates).
    #[must_use]
    pub fn code(&self) -> Option<u16> {
        Some(match *self {
            Operand::Sgpr(r) => u16::from(r.first),
            Operand::Ttmp(r) => 108 + u16::from(r.first),
            Operand::Named { reg, .. } => u16::from(named_code(reg)),
            Operand::Vgpr(r) => 256 + u16::from(r.first),
            Operand::Int(n) if n >= 0 => 128 + u16::from(n.unsigned_abs()),
            Operand::Int(n) => 192 + u16::from(n.unsigned_abs()),
            Operand::Float(f) => 240 + index_of(&FLOATS, &f),
            Operand::Special(s) => {
                let i = index_of(&SPECIALS, &s);
                if i < 5 { 235 + i } else { 246 + i }
            }
            Operand::Literal(_) => LITERAL,
            Operand::Attr { .. } | Operand::InterpParam(_) | Operand::Imm(_) => return None,
        })
    }

    /// Dwords a register operand covers; 1 for everything else.
    #[must_use]
    pub fn count(&self) -> u8 {
        match *self {
            Operand::Sgpr(r) | Operand::Ttmp(r) | Operand::Vgpr(r) => r.count,
            Operand::Named { count, .. } => count,
            _ => 1,
        }
    }

    /// Whether the operand is a VGPR range.
    #[must_use]
    pub fn is_vgpr(&self) -> bool {
        matches!(self, Operand::Vgpr(_))
    }
}

fn named_code(reg: NamedReg) -> u8 {
    match reg {
        NamedReg::VccLo => 106,
        NamedReg::VccHi => 107,
        NamedReg::M0 => 124,
        NamedReg::Null => 125,
        NamedReg::ExecLo => 126,
        NamedReg::ExecHi => 127,
    }
}

fn index_of<T: PartialEq>(list: &[T], item: &T) -> u16 {
    let i = list.iter().position(|x| x == item).unwrap_or(0);
    u16::try_from(i).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_source_code_decodes_to_an_operand_with_the_same_code() {
        for code in 0..512u16 {
            match source(code, 1, Some(7)) {
                Ok(op) => assert_eq!(op.code(), Some(code), "{op:?}"),
                Err(e) => assert_eq!(e, CodeError::Reserved(code)),
            }
        }
    }

    #[test]
    fn inline_integers_and_floats_have_their_values() {
        assert_eq!(source(128, 1, None), Ok(Operand::Int(0)));
        assert_eq!(source(192, 1, None), Ok(Operand::Int(64)));
        assert_eq!(source(193, 1, None), Ok(Operand::Int(-1)));
        assert_eq!(source(208, 1, None), Ok(Operand::Int(-16)));
        assert_eq!(source(242, 1, None), Ok(Operand::Float(InlineFloat::One)));
        assert!((InlineFloat::InvTwoPi.value() - 0.159_154_94).abs() < 1e-7);
    }

    #[test]
    fn scalar_codes_name_their_register_files() {
        let r = |first, count| RegRange { first, count };
        assert_eq!(scalar(4, 2), Operand::Sgpr(r(4, 2)));
        assert_eq!(scalar(110, 1), Operand::Ttmp(r(2, 1)));
        assert_eq!(
            scalar(VCC_LO, 2),
            Operand::Named {
                reg: NamedReg::VccLo,
                count: 2
            }
        );
        assert_eq!(scalar(EXEC_LO, 0).count(), 1);
        assert_eq!(source(300, 4, None), Ok(vgpr(44, 4)));
    }

    #[test]
    fn a_literal_needs_a_literal_dword() {
        assert_eq!(source(LITERAL, 1, None), Err(CodeError::NoLiteral));
        assert_eq!(source(LITERAL, 1, Some(9)), Ok(Operand::Literal(9)));
    }
}
