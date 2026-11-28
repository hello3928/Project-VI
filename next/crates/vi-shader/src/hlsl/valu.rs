//! Vector ALU ops: sources read with their modifiers (SDWA selects, DPP
//! lane reads, `abs`/`neg`, `op_sel` halves), the op's expression from
//! [`super::valu_ops`], and the result written back with `clamp`, `omod`,
//! SDWA destination selects or a 16-bit half (GFX10 keeps the other half
//! of a 16-bit result's VGPR). Compares and carries write no data: their
//! lane result is the atom the structuring stage made of the mask.

use super::emit::{Cx, OpOut, op_reg};
use super::text::{float_bits, hex};
use super::valu_ops::{self, Rule, Ty};
use super::{Refusal, bools, lanes};
use crate::ir::{Op, OpRef, Reg, ValueId};
use crate::isa::shape::{Shape, ValuDst, valu_flags};
use crate::isa::{Fields, InlineFloat, Instruction, Operand, Sdwa, Valu, ValuExt};

/// One VALU op being lowered.
pub(super) struct V<'i> {
    pub at: OpRef,
    pub op: &'i Op,
    pub inst: &'i Instruction,
    pub fields: Valu,
    pub name: &'static str,
}

impl V<'_> {
    fn sdwa(&self) -> Option<Sdwa> {
        match self.fields.ext {
            Some(ValuExt::Sdwa(s)) => Some(s),
            _ => None,
        }
    }

    fn operand(&self, k: usize) -> Result<Operand, Refusal> {
        self.fields
            .src
            .get(k)
            .copied()
            .flatten()
            .ok_or(Refusal::Inconsistent("a missing VALU source"))
    }
}

pub(super) fn lower(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    inst: &Instruction,
) -> Result<OpOut, Refusal> {
    let Fields::Valu(v) = inst.fields else {
        return Err(Refusal::Inconsistent("a VALU op without VALU fields"));
    };
    let x = V {
        at,
        op,
        inst,
        fields: v,
        name: inst.name(),
    };
    if let Some(out) = lanes::valu(cx, &x)? {
        return Ok(out);
    }
    if x.name == "v_nop" {
        return Ok(OpOut::default());
    }
    if x.name.starts_with("v_cmp") {
        return compare(cx, &x);
    }
    if let Some(out) = valu_ops::special(cx, &x)? {
        return Ok(out);
    }
    let rule = valu_ops::rule(x.name).ok_or(Refusal::Opcode(x.name))?;
    apply(cx, &x, &rule)
}

/// Evaluates `rule` and writes its result.
fn apply(cx: &mut Cx<'_>, x: &V<'_>, rule: &Rule) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let mut srcs: Vec<String> = Vec::new();
    for (k, &ty) in rule.src.iter().enumerate() {
        srcs.push(source(cx, x, k, ty, &mut out)?);
    }
    let mut e = rule.expr.to_owned();
    for (k, s) in srcs.iter().enumerate() {
        e = e.replace(&format!("{{{k}}}"), s);
    }
    write(cx, x, rule.res, &e, &mut out)?;
    Ok(out)
}

/// The value read for source `k` as `ty`.
pub(super) fn source(
    cx: &mut Cx<'_>,
    x: &V<'_>,
    k: usize,
    ty: Ty,
    out: &mut OpOut,
) -> Result<String, Refusal> {
    if k == 2 && is_accumulator(x) {
        return accumulator(cx, x, ty);
    }
    let o = x.operand(k)?;
    let raw = raw_source(cx, x, k, o, 0, out)?;
    Ok(match ty {
        Ty::U32 => raw,
        Ty::I32 => format!("asint({raw})"),
        Ty::F32 => float_mods(x, k, float_operand(o, &raw, Half::No)),
        Ty::F16 => {
            let high = x.fields.mods.opsel >> k & 1 != 0 || sdwa_word1(x, k);
            float_mods(x, k, float_operand(o, &raw, Half::Yes(high)))
        }
        Ty::U16 | Ty::I16 => {
            let high = x.fields.mods.opsel >> k & 1 != 0;
            let h = if high {
                format!("({raw} >> 16)")
            } else {
                format!("({raw} & 0xFFFFu)")
            };
            if ty == Ty::I16 {
                format!("((asint({h}) << 16) >> 16)")
            } else {
                h
            }
        }
        Ty::U64 | Ty::F64 => {
            let hi = raw_source(cx, x, k, o, 1, out)?;
            let e = format!("(((uint64_t){hi} << 32) | {raw})");
            if ty == Ty::F64 {
                float_mods(x, k, double_operand(o, &raw, &hi))
            } else {
                e
            }
        }
    })
}

fn is_accumulator(x: &V<'_>) -> bool {
    matches!(
        x.name,
        "v_mac_f32"
            | "v_fmac_f32"
            | "v_mac_legacy_f32"
            | "v_fmac_legacy_f32"
            | "v_fmac_f16"
            | "v_mac_f16"
    )
}

/// `v_mac`'s third operand: the destination's previous value.
fn accumulator(cx: &mut Cx<'_>, x: &V<'_>, ty: Ty) -> Result<String, Refusal> {
    let d = x
        .fields
        .dst
        .ok_or(Refusal::Inconsistent("v_mac without a destination"))?;
    let reg = op_reg(d, 0).ok_or(Refusal::Inconsistent("v_mac destination"))?;
    let old =
        cx.p.ir
            .read(x.op, reg)
            .or_else(|| {
                cx.p.ir
                    .keeps(x.op)
                    .iter()
                    .find(|u| u.reg == reg)
                    .map(|u| u.value)
            })
            .ok_or(Refusal::Inconsistent("v_mac accumulator"))?;
    let raw = cx.val(old)?;
    Ok(match ty {
        Ty::F16 => format!("f16tof32({raw})"),
        _ => format!("asfloat({raw})"),
    })
}

enum Half {
    No,
    Yes(bool),
}

/// A float operand: inline float constants are values of the op's type.
fn float_operand(o: Operand, raw: &str, half: Half) -> String {
    match (o, half) {
        (Operand::Float(f), _) => float_literal(f),
        (_, Half::No) => format!("asfloat({raw})"),
        (Operand::Literal(_) | Operand::Int(_), Half::Yes(_)) => format!("f16tof32({raw})"),
        (_, Half::Yes(h)) => format!("f16tof32({raw} >> {}u)", if h { 16 } else { 0 }),
    }
}

fn double_operand(o: Operand, lo: &str, hi: &str) -> String {
    match o {
        Operand::Float(f) => format!("(double){}", float_literal(f)),
        Operand::Literal(_) => format!("asdouble(0u, {lo})"),
        _ => format!("asdouble({lo}, {hi})"),
    }
}

fn float_literal(f: InlineFloat) -> String {
    float_bits(f.value().to_bits())
}

/// `abs` and `neg` of source `k`.
fn float_mods(x: &V<'_>, k: usize, e: String) -> String {
    let m = x.fields.mods;
    let (abs, neg) = (m.abs >> k & 1 != 0, m.neg >> k & 1 != 0);
    let e = if abs { format!("abs({e})") } else { e };
    if neg { format!("(-{e})") } else { e }
}

fn sdwa_word1(x: &V<'_>, k: usize) -> bool {
    x.sdwa().is_some_and(|s| s.src_sel.get(k) == Some(&5))
}

/// Dword `dword` of source `k` as a `uint`, with SDWA selects and DPP.
#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
pub(super) fn raw_source(
    cx: &mut Cx<'_>,
    x: &V<'_>,
    k: usize,
    o: Operand,
    dword: u8,
    out: &mut OpOut,
) -> Result<String, Refusal> {
    if k == 0 && matches!(x.fields.ext, Some(ValuExt::Dpp16(_) | ValuExt::Dpp8(_))) {
        let own = cx.operand(x.op, o, dword)?;
        return lanes::dpp_source(cx, x, &own, out);
    }
    let e = cx.operand(x.op, o, dword)?;
    let Some(s) = x.sdwa() else {
        return Ok(e);
    };
    let sel = s.src_sel.get(k).copied().unwrap_or(6);
    let sext = s.sext >> k & 1 != 0;
    Ok(select(&e, sel, sext))
}

/// An SDWA source select: a byte, a word or the dword.
fn select(e: &str, sel: u8, sext: bool) -> String {
    let (shift, bits) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        _ => return e.to_owned(),
    };
    if sext {
        format!(
            "asuint((asint({e}) << {}) >> {})",
            32 - shift - bits,
            32 - bits
        )
    } else {
        format!("(({e} >> {shift}u) & {})", hex((1u32 << bits) - 1))
    }
}

/// The value the op writes to dword `dword` of its VGPR destination.
pub(super) fn dst_value(cx: &Cx<'_>, x: &V<'_>, dword: u8) -> Result<Option<ValueId>, Refusal> {
    match x.fields.dst {
        Some(d) => cx.dst(x.op, d, dword),
        None => Ok(None),
    }
}

/// The previous value of the register `v` is written to.
fn old_value(cx: &mut Cx<'_>, op: &Op, v: ValueId) -> Result<String, Refusal> {
    let reg = cx.reg(v)?;
    let old =
        cx.p.ir
            .keeps(op)
            .iter()
            .find(|u| u.reg == reg)
            .map(|u| u.value)
            .or_else(|| cx.p.ir.read(op, reg));
    match old {
        Some(o) => cx.val(o),
        None => Ok("0u".into()),
    }
}

/// A 16-bit result `half` merged into the low (or high) half of `v`'s
/// register, the other half kept.
pub(super) fn merge_half(
    cx: &mut Cx<'_>,
    op: &Op,
    v: ValueId,
    half: &str,
    high: bool,
) -> Result<String, Refusal> {
    let old = old_value(cx, op, v)?;
    Ok(if high {
        format!("(({old} & 0xFFFFu) | (({half}) << 16))")
    } else {
        format!("(({old} & 0xFFFF0000u) | (({half}) & 0xFFFFu))")
    })
}

/// `clamp` and `omod` of a float result.
fn float_result(x: &V<'_>, e: &str) -> String {
    let m = x.fields.mods;
    let e = match m.omod {
        1 => format!("(({e}) * 2.0f)"),
        2 => format!("(({e}) * 4.0f)"),
        3 => format!("(({e}) * 0.5f)"),
        _ => format!("({e})"),
    };
    if m.clamp { format!("saturate({e})") } else { e }
}

/// Writes `e`, of type `ty`, to the destination.
pub(super) fn write(
    cx: &mut Cx<'_>,
    x: &V<'_>,
    ty: Ty,
    e: &str,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let Some(v) = dst_value(cx, x, 0)? else {
        return Ok(());
    };
    match ty {
        Ty::U32 => sdwa_write(cx, x, v, e.to_owned(), out),
        Ty::I32 => sdwa_write(cx, x, v, format!("asuint({e})"), out),
        Ty::F32 => sdwa_write(cx, x, v, format!("asuint({})", float_result(x, e)), out),
        Ty::F16 | Ty::U16 | Ty::I16 => {
            let half = if ty == Ty::F16 {
                format!("f32tof16({})", float_result(x, e))
            } else {
                format!("(uint)({e})")
            };
            let high = x.fields.mods.opsel & 8 != 0 || x.sdwa().is_some_and(|s| s.dst_sel == 5);
            let merged = merge_half(cx, x.op, v, &half, high)?;
            out.def(v, merged);
            Ok(())
        }
        Ty::U64 | Ty::F64 => {
            let t = cx.out.temp();
            let wide = if ty == Ty::F64 {
                format!("vi_double_bits({})", float_result(x, e))
            } else {
                format!("(uint64_t)({e})")
            };
            out.pure.push(format!("uint64_t {t} = {wide};"));
            out.def(v, format!("(uint){t}"));
            if let Some(h) = dst_value(cx, x, 1)? {
                out.def(h, format!("(uint)({t} >> 32)"));
            }
            Ok(())
        }
    }
}

/// A 32-bit result through an SDWA destination select.
fn sdwa_write(
    cx: &mut Cx<'_>,
    x: &V<'_>,
    v: ValueId,
    e: String,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let Some(s) = x.sdwa() else {
        out.def(v, e);
        return Ok(());
    };
    let (shift, bits) = match s.dst_sel {
        0..=3 => (8 * u32::from(s.dst_sel), 8u32),
        4 | 5 => (16 * u32::from(s.dst_sel - 4), 16),
        _ => {
            out.def(v, e);
            return Ok(());
        }
    };
    let field = format!("(({e}) & {})", hex((1u32 << bits) - 1));
    let placed = format!("({field} << {shift}u)");
    let merged = match s.dst_unused {
        2 => {
            let old = old_value(cx, x.op, v)?;
            let keep = !(((1u32 << bits) - 1) << shift);
            format!("(({old} & {}) | {placed})", hex(keep))
        }
        1 if shift + bits < 32 => {
            let up = 32 - shift - bits;
            format!("asuint((asint({placed} << {up}u)) >> {up})")
        }
        _ => placed,
    };
    out.def(v, merged);
    Ok(())
}

/// The lane bit of the mask in source `k` (a carry-in or select).
pub(super) fn mask_source(cx: &mut Cx<'_>, x: &V<'_>, k: usize) -> Result<String, Refusal> {
    let o = x.operand(k)?;
    let reg = op_reg(o, 0).ok_or(Refusal::Form {
        op: x.name,
        what: "a constant lane mask",
    })?;
    let lo =
        cx.p.ir
            .read(x.op, reg)
            .ok_or(Refusal::Inconsistent("a lane mask read"))?;
    match cx.masks.get(&lo).copied() {
        Some((_, _, bits)) => bools::expr(cx, bits),
        None => Ok(format!("({} != 0u)", bools::data_bit(cx, lo)?)),
    }
}

/// The low dword of the mask an op writes: its destination or SDST.
pub(super) fn mask_written(cx: &Cx<'_>, x: &V<'_>, o: Option<Operand>) -> Option<ValueId> {
    let reg = o.and_then(|o| op_reg(o, 0))?;
    cx.p.ir.write(x.op, reg)
}

#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn compare(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let (cond, ty0, ty1) = valu_ops::compare_rule(x.name).ok_or(Refusal::Opcode(x.name))?;
    let mut out = OpOut::default();
    let a = source(cx, x, 0, ty0, &mut out)?;
    let b = source(cx, x, 1, ty1, &mut out)?;
    let e = cond.replace("{0}", &a).replace("{1}", &b);
    let dst = match x.inst.op.shape {
        Shape::Valu(s) if s.dst == ValuDst::Exec => Some(Operand::Named {
            reg: crate::isa::NamedReg::ExecLo,
            count: 1,
        }),
        _ => x.fields.dst,
    };
    let Some(lo) = mask_written(cx, x, dst) else {
        return Ok(out);
    };
    if let Some(s) = bools::capture_lane(cx, lo, &format!("({e})")) {
        out.pure.push(s);
        return Ok(out);
    }
    if cx.is_read(lo) && !cx.is_mask(lo) {
        return Err(Refusal::Mask("a compare result that is not a lane mask"));
    }
    Ok(out)
}

/// Writes a carry-out lane result to the SDST mask's atom.
pub(super) fn carry_out(
    cx: &Cx<'_>,
    x: &V<'_>,
    cond: &str,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let has_sdst = matches!(x.inst.op.shape, Shape::Valu(s) if s.has(valu_flags::SDST));
    if !has_sdst {
        return Ok(());
    }
    let Some(lo) = mask_written(cx, x, x.fields.sdst) else {
        return Ok(());
    };
    match bools::capture_lane(cx, lo, &format!("({cond})")) {
        Some(s) => out.pure.push(s),
        None if cx.is_read(lo) && !cx.is_mask(lo) => {
            return Err(Refusal::Mask("a carry read as data"));
        }
        None => {}
    }
    Ok(())
}

/// The register a VGPR operand names.
pub(super) fn vgpr_reg(o: Operand) -> Option<Reg> {
    match o {
        Operand::Vgpr(r) => Some(Reg::vgpr(r.first)),
        _ => None,
    }
}
