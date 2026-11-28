//! Vector ALU operand fields: VOP1, VOP2 and VOPC with their SDWA, DPP16
//! and DPP8 extension dwords, VOP3 (with VOP3B's scalar destination) and
//! VOP3P.
//!
//! The 32-bit and the VOP3 form of an opcode decode to the same operand
//! list: VOP2's implicit VCC carry and compare destination appear as
//! operands of the 32-bit form.

use super::decode::Context;
use super::fields::{Dpp8, Dpp16, Sdwa, Valu, ValuExt, ValuMods};
use super::operand::{EXEC_LO, Operand, VCC_LO, scalar, vgpr};
use super::shape::valu_flags::{AK, CARRY_IN, INTERP, MK, NO_OPERANDS, SDST};
use super::shape::{OpInfo, ValuDst, ValuShape};
use super::{DecodeError, Encoding, bit, bits, bits8, bits16};

/// SRC0 codes that announce an extension dword.
const SDWA: u32 = 0xF9;
const DPP16: u32 = 0xFA;
const DPP8: u32 = 0xE9;
const DPP8_FI: u32 = 0xEA;
const LITERAL: u32 = 0xFF;

/// Dwords of a VOP1, VOP2 or VOPC instruction.
pub(crate) fn e32_length(op: &OpInfo, w0: u32) -> usize {
    let ext = matches!(bits(w0, 0, 9), SDWA | DPP16 | DPP8 | DPP8_FI | LITERAL);
    let mk_ak = matches!(op.shape, super::Shape::Valu(s) if s.has(MK) || s.has(AK));
    1 + usize::from(ext || mk_ak)
}

/// The operands of a vector ALU instruction.
pub(crate) fn fields(
    cx: &Context<'_>,
    encoding: Encoding,
    s: ValuShape,
) -> Result<Valu, DecodeError> {
    let empty = Valu {
        dst: None,
        sdst: None,
        src: [None; 3],
        mods: ValuMods::default(),
        ext: None,
    };
    if s.has(NO_OPERANDS) {
        return Ok(empty);
    }
    match encoding {
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc => e32(cx, encoding, s, empty),
        Encoding::Vop3 if s.has(MK) || s.has(AK) => Err(cx.invalid("a VOP2-only opcode in VOP3")),
        Encoding::Vop3 => vop3(cx, s),
        _ => vop3p(cx, s),
    }
}

/// The lane mask register `code` (VCC or EXEC) in this wave size.
fn mask(cx: &Context<'_>, code: u8) -> Operand {
    scalar(code, cx.wave.mask_dwords())
}

/// The destination operand from an 8-bit destination field.
fn dst(
    cx: &Context<'_>,
    s: ValuShape,
    field: u8,
    vop3: bool,
) -> Result<Option<Operand>, DecodeError> {
    Ok(match s.dst {
        ValuDst::None => None,
        ValuDst::Vgpr(n) => Some(vgpr(field, n)),
        ValuDst::Sgpr if field < 128 => Some(scalar(field, 1)),
        ValuDst::Sgpr => {
            return Err(DecodeError::ReservedOperand {
                offset: cx.offset,
                code: u16::from(field),
            });
        }
        ValuDst::Mask if vop3 && field < 128 => Some(mask(cx, field)),
        ValuDst::Mask if vop3 => return Err(cx.invalid("a compare result outside the SGPRs")),
        ValuDst::Mask => Some(mask(cx, VCC_LO)),
        ValuDst::Exec => Some(mask(cx, EXEC_LO)),
    })
}

fn width(cx: &Context<'_>, s: ValuShape, i: usize) -> u8 {
    s.src[i].dwords(cx.wave.mask_dwords())
}

fn e32(
    cx: &Context<'_>,
    encoding: Encoding,
    s: ValuShape,
    mut v: Valu,
) -> Result<Valu, DecodeError> {
    let w0 = cx.word(0)?;
    let src0 = bits(w0, 0, 9);
    let vsrc1 = 256 + bits16(w0, 9, 8);
    let (mut c0, mut c1) = (bits16(w0, 0, 9), vsrc1);
    if matches!(src0, SDWA | DPP16 | DPP8 | DPP8_FI) && (s.has(MK) || s.has(AK)) {
        return Err(cx.invalid("an extension dword on an opcode with a literal"));
    }
    let ext = cx.word(1).unwrap_or(0);
    match src0 {
        SDWA => (c0, c1) = sdwa(&mut v, encoding, ext, vsrc1),
        DPP16 => {
            c0 = 256 + bits16(ext, 0, 8);
            v.mods.neg = u8::from(bit(ext, 20)) | u8::from(bit(ext, 22)) << 1;
            v.mods.abs = u8::from(bit(ext, 21)) | u8::from(bit(ext, 23)) << 1;
            v.ext = Some(ValuExt::Dpp16(Dpp16 {
                ctrl: bits16(ext, 8, 9),
                row_mask: bits8(ext, 28, 4),
                bank_mask: bits8(ext, 24, 4),
                bound_ctrl: bit(ext, 19),
                fi: bit(ext, 18),
            }));
        }
        DPP8 | DPP8_FI => {
            c0 = 256 + bits16(ext, 0, 8);
            v.ext = Some(ValuExt::Dpp8(Dpp8 {
                sel: ext >> 8,
                fi: src0 == DPP8_FI,
            }));
        }
        _ => {}
    }
    let sdwa_dst = match v.ext {
        Some(ValuExt::Sdwa(_)) if encoding == Encoding::Vopc && bit(ext, 15) => {
            Some(bits8(ext, 8, 7))
        }
        _ => None,
    };
    e32_operands(cx, encoding, s, v, [c0, c1], sdwa_dst)
}

/// The operands of a 32-bit form, from the source codes after any
/// extension dword has been applied.
fn e32_operands(
    cx: &Context<'_>,
    encoding: Encoding,
    s: ValuShape,
    mut v: Valu,
    codes: [u16; 2],
    sdwa_dst: Option<u8>,
) -> Result<Valu, DecodeError> {
    let w0 = cx.word(0)?;
    // The second dword is a literal only when no extension dword is there.
    let literal = v.ext.is_none().then_some(1);
    let src0 = cx.source(codes[0], width(cx, s, 0), literal)?;
    let k = || cx.word(1).map(Operand::Literal);
    v.dst = match (encoding, sdwa_dst) {
        (Encoding::Vopc, Some(code)) if s.dst == ValuDst::Mask => Some(mask(cx, code)),
        (Encoding::Vopc, _) => dst(cx, s, 0, false)?,
        _ => dst(cx, s, bits8(w0, 17, 8), false)?,
    };
    v.src = if encoding == Encoding::Vop1 {
        [Some(src0), None, None]
    } else {
        let src1 = cx.source(codes[1], width(cx, s, 1), None)?;
        if s.has(MK) {
            [Some(src0), Some(k()?), Some(src1)]
        } else if s.has(AK) {
            [Some(src0), Some(src1), Some(k()?)]
        } else if s.has(CARRY_IN) {
            [Some(src0), Some(src1), Some(mask(cx, VCC_LO))]
        } else {
            [Some(src0), Some(src1), None]
        }
    };
    if s.has(SDST) {
        v.sdst = Some(mask(cx, VCC_LO));
    }
    Ok(v)
}

/// Applies an SDWA dword: selects, modifiers, and the S0/S1 bits that make
/// a source an SGPR or constant. Returns the source codes.
fn sdwa(v: &mut Valu, encoding: Encoding, ext: u32, vsrc1: u16) -> (u16, u16) {
    let sel = Sdwa {
        dst_sel: if encoding == Encoding::Vopc {
            6
        } else {
            bits8(ext, 8, 3)
        },
        dst_unused: if encoding == Encoding::Vopc {
            0
        } else {
            bits8(ext, 11, 2)
        },
        src_sel: [bits8(ext, 16, 3), bits8(ext, 24, 3)],
        sext: u8::from(bit(ext, 19)) | u8::from(bit(ext, 27)) << 1,
    };
    v.mods.neg = u8::from(bit(ext, 20)) | u8::from(bit(ext, 28)) << 1;
    v.mods.abs = u8::from(bit(ext, 21)) | u8::from(bit(ext, 29)) << 1;
    if encoding != Encoding::Vopc {
        v.mods.clamp = bit(ext, 13);
        v.mods.omod = bits8(ext, 14, 2);
    }
    v.ext = Some(ValuExt::Sdwa(sel));
    let c0 = bits16(ext, 0, 8) | if bit(ext, 23) { 0 } else { 256 };
    let c1 = if bit(ext, 31) { vsrc1 - 256 } else { vsrc1 };
    (c0, c1)
}

fn vop3(cx: &Context<'_>, s: ValuShape) -> Result<Valu, DecodeError> {
    let (w0, w1) = (cx.word(0)?, cx.word(1)?);
    let mut v = Valu {
        dst: dst(cx, s, bits8(w0, 0, 8), true)?,
        sdst: None,
        src: vop3_sources(cx, s, w1)?,
        mods: ValuMods {
            neg: bits8(w1, 29, 3),
            clamp: bit(w0, 15),
            omod: bits8(w1, 27, 2),
            ..ValuMods::default()
        },
        ext: None,
    };
    if s.has(SDST) {
        let code = bits8(w0, 8, 7);
        v.sdst = Some(mask(cx, code));
    } else {
        v.mods.abs = bits8(w0, 8, 3);
        v.mods.opsel = bits8(w0, 11, 4);
    }
    Ok(v)
}

fn vop3_sources(
    cx: &Context<'_>,
    s: ValuShape,
    w1: u32,
) -> Result<[Option<Operand>; 3], DecodeError> {
    let mut out = [None; 3];
    for (i, slot) in out.iter_mut().enumerate().take(usize::from(s.sources)) {
        let shift = u32::try_from(9 * i).unwrap_or(0);
        let code = bits16(w1, shift, 9);
        *slot = Some(if i == 0 && s.has(INTERP) {
            Operand::Attr {
                index: bits8(u32::from(code), 0, 6),
                chan: bits8(u32::from(code), 6, 2),
                high: bit(u32::from(code), 8),
            }
        } else {
            cx.source(code, width(cx, s, i), Some(2))?
        });
    }
    Ok(out)
}

fn vop3p(cx: &Context<'_>, s: ValuShape) -> Result<Valu, DecodeError> {
    let (w0, w1) = (cx.word(0)?, cx.word(1)?);
    Ok(Valu {
        dst: dst(cx, s, bits8(w0, 0, 8), true)?,
        sdst: None,
        src: vop3_sources(cx, s, w1)?,
        mods: ValuMods {
            neg: bits8(w1, 29, 3),
            abs: 0,
            neg_hi: bits8(w0, 8, 3),
            opsel: bits8(w0, 11, 3),
            opsel_hi: bits8(w1, 27, 2) | bits8(w0, 14, 1) << 2,
            clamp: bit(w0, 15),
            omod: 0,
        },
        ext: None,
    })
}
