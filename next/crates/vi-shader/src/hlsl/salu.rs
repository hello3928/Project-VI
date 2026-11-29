//! Scalar ALU ops. Most are one expression of their sources (`{a}`, `{b}`,
//! the old destination `{d}`, SCC `{c}`) and an SCC rule, from the tables
//! below; 64-bit ops work on `uint64_t`. Mask operations of the wave's
//! width on derived masks have no data form: the structuring stage made
//! them lane booleans, so only the SCC they set is written when something
//! reads it as data (a wave test).

use super::Refusal;
use super::emit::{Cx, OpOut, Reader};
use super::text::hex;
use crate::ir::{Op, OpRef, Reg, ValueId};
use crate::isa::{Fields, Instruction, Operand};
use crate::structure::{Atom, LaneOpKind};

/// How an op sets SCC from its result `r` and sources.
#[derive(Clone, Copy)]
enum Scc {
    /// It does not.
    None,
    /// The result is not zero.
    NonZero,
    /// An expression.
    Expr(&'static str),
}

/// 32-bit ops: name, result, SCC.
const OPS32: &[(&str, &str, Scc)] = &[
    ("s_mov_b32", "{a}", Scc::None),
    ("s_add_u32", "{a} + {b}", Scc::Expr("{r} < {a}")),
    ("s_sub_u32", "{a} - {b}", Scc::Expr("{b} > {a}")),
    (
        "s_addc_u32",
        "{a} + {b} + {c}",
        Scc::Expr("((uint64_t){a} + {b} + {c}) >> 32 != 0"),
    ),
    (
        "s_subb_u32",
        "{a} - {b} - {c}",
        Scc::Expr("(uint64_t){a} < (uint64_t){b} + {c}"),
    ),
    (
        "s_add_i32",
        "{a} + {b}",
        Scc::Expr("((~({a} ^ {b}) & ({a} ^ {r})) >> 31) != 0"),
    ),
    (
        "s_sub_i32",
        "{a} - {b}",
        Scc::Expr("((({a} ^ {b}) & ({a} ^ {r})) >> 31) != 0"),
    ),
    ("s_min_u32", "min({a}, {b})", Scc::Expr("{a} < {b}")),
    ("s_max_u32", "max({a}, {b})", Scc::Expr("{a} > {b}")),
    (
        "s_min_i32",
        "asuint(min(asint({a}), asint({b})))",
        Scc::Expr("asint({a}) < asint({b})"),
    ),
    (
        "s_max_i32",
        "asuint(max(asint({a}), asint({b})))",
        Scc::Expr("asint({a}) > asint({b})"),
    ),
    ("s_cselect_b32", "({c} != 0u ? {a} : {b})", Scc::None),
    ("s_and_b32", "{a} & {b}", Scc::NonZero),
    ("s_or_b32", "{a} | {b}", Scc::NonZero),
    ("s_xor_b32", "{a} ^ {b}", Scc::NonZero),
    ("s_andn2_b32", "{a} & ~{b}", Scc::NonZero),
    ("s_orn2_b32", "{a} | ~{b}", Scc::NonZero),
    ("s_nand_b32", "~({a} & {b})", Scc::NonZero),
    ("s_nor_b32", "~({a} | {b})", Scc::NonZero),
    ("s_xnor_b32", "~({a} ^ {b})", Scc::NonZero),
    ("s_lshl_b32", "{a} << ({b} & 31u)", Scc::NonZero),
    ("s_lshr_b32", "{a} >> ({b} & 31u)", Scc::NonZero),
    (
        "s_ashr_i32",
        "asuint(asint({a}) >> ({b} & 31u))",
        Scc::NonZero,
    ),
    (
        "s_lshl1_add_u32",
        "({a} << 1) + {b}",
        Scc::Expr("(((uint64_t){a} << 1) + {b}) >> 32 != 0"),
    ),
    (
        "s_lshl2_add_u32",
        "({a} << 2) + {b}",
        Scc::Expr("(((uint64_t){a} << 2) + {b}) >> 32 != 0"),
    ),
    (
        "s_lshl3_add_u32",
        "({a} << 3) + {b}",
        Scc::Expr("(((uint64_t){a} << 3) + {b}) >> 32 != 0"),
    ),
    (
        "s_lshl4_add_u32",
        "({a} << 4) + {b}",
        Scc::Expr("(((uint64_t){a} << 4) + {b}) >> 32 != 0"),
    ),
    ("s_mul_i32", "{a} * {b}", Scc::None),
    (
        "s_mul_hi_u32",
        "(uint)(((uint64_t){a} * {b}) >> 32)",
        Scc::None,
    ),
    (
        "s_mul_hi_i32",
        "(uint)((uint64_t)((int64_t)asint({a}) * asint({b})) >> 32)",
        Scc::None,
    ),
    (
        "s_bfe_u32",
        "vi_bfe_u32({a}, {b} & 31u, ({b} >> 16) & 127u)",
        Scc::NonZero,
    ),
    (
        "s_bfe_i32",
        "vi_bfe_i32({a}, {b} & 31u, ({b} >> 16) & 127u)",
        Scc::NonZero,
    ),
    (
        "s_bfm_b32",
        "((1u << ({a} & 31u)) - 1u) << ({b} & 31u)",
        Scc::None,
    ),
    (
        "s_absdiff_i32",
        "asuint(abs(asint({a}) - asint({b})))",
        Scc::NonZero,
    ),
    (
        "s_pack_ll_b32_b16",
        "({a} & 0xFFFFu) | ({b} << 16)",
        Scc::None,
    ),
    (
        "s_pack_lh_b32_b16",
        "({a} & 0xFFFFu) | ({b} & 0xFFFF0000u)",
        Scc::None,
    ),
    (
        "s_pack_hh_b32_b16",
        "({a} >> 16) | ({b} & 0xFFFF0000u)",
        Scc::None,
    ),
    ("s_not_b32", "~{a}", Scc::NonZero),
    // Quads of a value held as data: bit arithmetic, the same in every
    // lane (a derived mask's result has no data form; `mask_op`).
    ("s_wqm_b32", "vi_wqm32({a})", Scc::NonZero),
    ("s_quadmask_b32", "vi_quadmask32({a})", Scc::NonZero),
    ("s_brev_b32", "reversebits({a})", Scc::None),
    ("s_bcnt0_i32_b32", "32u - countbits({a})", Scc::NonZero),
    ("s_bcnt1_i32_b32", "countbits({a})", Scc::NonZero),
    ("s_ff0_i32_b32", "firstbitlow(~{a})", Scc::None),
    ("s_ff1_i32_b32", "firstbitlow({a})", Scc::None),
    ("s_flbit_i32_b32", "vi_clz({a})", Scc::None),
    ("s_flbit_i32", "vi_cls({a})", Scc::None),
    (
        "s_sext_i32_i8",
        "asuint((asint({a}) << 24) >> 24)",
        Scc::None,
    ),
    (
        "s_sext_i32_i16",
        "asuint((asint({a}) << 16) >> 16)",
        Scc::None,
    ),
    ("s_abs_i32", "asuint(abs(asint({a})))", Scc::NonZero),
    ("s_bitset0_b32", "{d} & ~(1u << ({a} & 31u))", Scc::None),
    ("s_bitset1_b32", "{d} | (1u << ({a} & 31u))", Scc::None),
    ("s_cmov_b32", "({c} != 0u ? {a} : {d})", Scc::None),
    ("s_movk_i32", "{k}", Scc::None),
    ("s_cmovk_i32", "({c} != 0u ? {k} : {d})", Scc::None),
    (
        "s_addk_i32",
        "{d} + {k}",
        Scc::Expr("((~({d} ^ {k}) & ({d} ^ {r})) >> 31) != 0"),
    ),
    ("s_mulk_i32", "{d} * {k}", Scc::None),
];

/// 64-bit ops (`uint64_t` `{A}`, `{B}`, `{D}`): name, result, SCC.
const OPS64: &[(&str, &str, Scc)] = &[
    ("s_mov_b64", "{A}", Scc::None),
    ("s_cselect_b64", "({c} != 0u ? {A} : {B})", Scc::None),
    ("s_cmov_b64", "({c} != 0u ? {A} : {D})", Scc::None),
    ("s_and_b64", "{A} & {B}", Scc::NonZero),
    ("s_or_b64", "{A} | {B}", Scc::NonZero),
    ("s_xor_b64", "{A} ^ {B}", Scc::NonZero),
    ("s_andn2_b64", "{A} & ~{B}", Scc::NonZero),
    ("s_orn2_b64", "{A} | ~{B}", Scc::NonZero),
    ("s_nand_b64", "~({A} & {B})", Scc::NonZero),
    ("s_nor_b64", "~({A} | {B})", Scc::NonZero),
    ("s_xnor_b64", "~({A} ^ {B})", Scc::NonZero),
    ("s_not_b64", "~{A}", Scc::NonZero),
    (
        "s_wqm_b64",
        "((uint64_t)vi_wqm32((uint)({A} >> 32)) << 32) | vi_wqm32((uint){A})",
        Scc::NonZero,
    ),
    (
        "s_quadmask_b64",
        "(uint64_t)(vi_quadmask32((uint){A}) | (vi_quadmask32((uint)({A} >> 32)) << 8))",
        Scc::NonZero,
    ),
    ("s_lshl_b64", "{A} << ({b} & 63u)", Scc::NonZero),
    ("s_lshr_b64", "{A} >> ({b} & 63u)", Scc::NonZero),
    (
        "s_ashr_i64",
        "(uint64_t)((int64_t){A} >> ({b} & 63u))",
        Scc::NonZero,
    ),
    (
        "s_bfm_b64",
        "((1ull << ({a} & 63u)) - 1ull) << ({b} & 63u)",
        Scc::None,
    ),
    (
        "s_brev_b64",
        "(((uint64_t)reversebits((uint){A})) << 32) | reversebits((uint)({A} >> 32))",
        Scc::None,
    ),
    ("s_bitset0_b64", "{D} & ~(1ull << ({a} & 63u))", Scc::None),
    ("s_bitset1_b64", "{D} | (1ull << ({a} & 63u))", Scc::None),
];

/// 64-bit sources to a 32-bit result: name, result, SCC.
const OPS64_32: &[(&str, &str, Scc)] = &[
    (
        "s_bcnt1_i32_b64",
        "countbits((uint){A}) + countbits((uint)({A} >> 32))",
        Scc::NonZero,
    ),
    (
        "s_bcnt0_i32_b64",
        "64u - countbits((uint){A}) - countbits((uint)({A} >> 32))",
        Scc::NonZero,
    ),
    ("s_ff1_i32_b64", "vi_ff1_64({A})", Scc::None),
    ("s_ff0_i32_b64", "vi_ff1_64(~{A})", Scc::None),
    ("s_flbit_i32_b64", "vi_clz64({A})", Scc::None),
];

/// Scalar compares: name, condition.
const COMPARES: &[(&str, &str)] = &[
    ("s_cmp_eq_i32", "{a} == {b}"),
    ("s_cmp_lg_i32", "{a} != {b}"),
    ("s_cmp_gt_i32", "asint({a}) > asint({b})"),
    ("s_cmp_ge_i32", "asint({a}) >= asint({b})"),
    ("s_cmp_lt_i32", "asint({a}) < asint({b})"),
    ("s_cmp_le_i32", "asint({a}) <= asint({b})"),
    ("s_cmp_eq_u32", "{a} == {b}"),
    ("s_cmp_lg_u32", "{a} != {b}"),
    ("s_cmp_gt_u32", "{a} > {b}"),
    ("s_cmp_ge_u32", "{a} >= {b}"),
    ("s_cmp_lt_u32", "{a} < {b}"),
    ("s_cmp_le_u32", "{a} <= {b}"),
    ("s_bitcmp0_b32", "(({a} >> ({b} & 31u)) & 1u) == 0u"),
    ("s_bitcmp1_b32", "(({a} >> ({b} & 31u)) & 1u) != 0u"),
    ("s_cmp_eq_u64", "{A} == {B}"),
    ("s_cmp_lg_u64", "{A} != {B}"),
    ("s_bitcmp0_b64", "(({A} >> ({b} & 63u)) & 1ull) == 0ull"),
    ("s_bitcmp1_b64", "(({A} >> ({b} & 63u)) & 1ull) != 0ull"),
    ("s_cmpk_eq_i32", "{a} == {k}"),
    ("s_cmpk_lg_i32", "{a} != {k}"),
    ("s_cmpk_gt_i32", "asint({a}) > asint({k})"),
    ("s_cmpk_ge_i32", "asint({a}) >= asint({k})"),
    ("s_cmpk_lt_i32", "asint({a}) < asint({k})"),
    ("s_cmpk_le_i32", "asint({a}) <= asint({k})"),
    ("s_cmpk_eq_u32", "{a} == {u}"),
    ("s_cmpk_lg_u32", "{a} != {u}"),
    ("s_cmpk_gt_u32", "{a} > {u}"),
    ("s_cmpk_ge_u32", "{a} >= {u}"),
    ("s_cmpk_lt_u32", "{a} < {u}"),
    ("s_cmpk_le_u32", "{a} <= {u}"),
];

/// The sources an op's template names.
#[derive(Default)]
struct Sources {
    a: String,
    b: String,
    hi_a: String,
    hi_b: String,
    c: String,
    d: String,
    hi_d: String,
    k: String,
    u: String,
}

fn fill(t: &str, s: &Sources, r: &str) -> String {
    let a64 = format!("(((uint64_t){} << 32) | {})", s.hi_a, s.a);
    let b64 = format!("(((uint64_t){} << 32) | {})", s.hi_b, s.b);
    let d64 = format!("(((uint64_t){} << 32) | {})", s.hi_d, s.d);
    t.replace("{A}", &a64)
        .replace("{B}", &b64)
        .replace("{D}", &d64)
        .replace("{a}", &s.a)
        .replace("{b}", &s.b)
        .replace("{c}", &s.c)
        .replace("{d}", &s.d)
        .replace("{k}", &s.k)
        .replace("{u}", &s.u)
        .replace("{r}", r)
}

pub(super) fn lower(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    inst: &Instruction,
) -> Result<OpOut, Refusal> {
    let name = inst.name();
    if let Some(out) = mask_op(cx, at, op)? {
        return Ok(out);
    }
    if name == "s_getpc_b64" {
        return getpc(cx, op, inst);
    }
    let (dst, src) = fields(inst)?;
    let s = sources(cx, op, inst, src)?;
    if let Some((_, cond)) = COMPARES.iter().find(|(n, _)| *n == name) {
        let mut out = OpOut::default();
        set_scc(
            cx,
            op,
            &mut out,
            &format!("(({}) ? 1u : 0u)", fill(cond, &s, "")),
        );
        return Ok(out);
    }
    let table = [(OPS32, 1u8), (OPS64, 2), (OPS64_32, 1)];
    for (ops, dwords) in table {
        if let Some(&(_, expr, scc)) = ops.iter().find(|(n, ..)| *n == name) {
            return arith(cx, op, dst, &s, (expr, scc, dwords));
        }
    }
    Err(Refusal::Opcode(name))
}

fn arith(
    cx: &mut Cx<'_>,
    op: &Op,
    dst: Option<Operand>,
    s: &Sources,
    (expr, scc, dwords): (&str, Scc, u8),
) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let t = cx.out.temp();
    let ty = if dwords == 2 { "uint64_t" } else { "uint" };
    out.pure.push(format!("{ty} {t} = {};", fill(expr, s, "")));
    if let Some(d) = dst {
        if let Some(v) = cx.dst(op, d, 0)? {
            out.def(v, format!("(uint){t}"));
        }
        if dwords == 2
            && let Some(v) = cx.dst(op, d, 1)?
        {
            out.def(v, format!("(uint)({t} >> 32)"));
        }
    }
    let r = t.clone();
    let cond = match scc {
        Scc::None => return Ok(out),
        Scc::NonZero => format!("{r} != 0"),
        Scc::Expr(e) => fill(e, s, &r),
    };
    set_scc(cx, op, &mut out, &format!("(({cond}) ? 1u : 0u)"));
    Ok(out)
}

fn set_scc(cx: &Cx<'_>, op: &Op, out: &mut OpOut, e: &str) {
    if let Some(v) = cx.p.ir.write(op, Reg::SCC)
        && cx.is_read(v)
    {
        out.def(v, e);
    }
}

fn fields(inst: &Instruction) -> Result<(Option<Operand>, [Option<Operand>; 2]), Refusal> {
    match inst.fields {
        Fields::Salu(s) => Ok((s.dst, s.src)),
        Fields::Sopk(k) => Ok((k.reg, [k.reg, None])),
        _ => Err(Refusal::Inconsistent("a scalar op without scalar fields")),
    }
}

fn sources(
    cx: &mut Cx<'_>,
    op: &Op,
    inst: &Instruction,
    src: [Option<Operand>; 2],
) -> Result<Sources, Refusal> {
    let mut s = Sources::default();
    let read = |cx: &mut Cx<'_>, o: Option<Operand>, d: u8| -> Result<String, Refusal> {
        let Some(o) = o else {
            return Ok("0u".into());
        };
        // SOPK names its register in one field, read or written.
        let unread = super::emit::op_reg(o, d).is_some_and(|r| cx.p.ir.read(op, r).is_none());
        if unread {
            Ok("0u".into())
        } else {
            cx.operand(op, o, d)
        }
    };
    s.a = read(cx, src[0], 0)?;
    s.b = read(cx, src[1], 0)?;
    let widths = match inst.op.shape {
        crate::isa::Shape::Salu(sh) => sh.src,
        _ => [1, 1],
    };
    s.hi_a = if widths[0] == 2 {
        read(cx, src[0], 1)?
    } else {
        "0u".into()
    };
    s.hi_b = if widths[1] == 2 {
        read(cx, src[1], 1)?
    } else {
        "0u".into()
    };
    s.c = match cx.p.ir.read(op, Reg::SCC) {
        Some(v) => cx.val(v)?,
        None => "0u".into(),
    };
    old_destination(cx, op, inst, &mut s)?;
    if let Fields::Sopk(k) = inst.fields {
        let sext = u32::from(k.imm).wrapping_sub(if k.imm & 0x8000 != 0 { 0x1_0000 } else { 0 });
        s.k = hex(sext);
        s.u = hex(u32::from(k.imm));
    }
    Ok(s)
}

/// The destination's previous value, for ops that may keep it.
/// Whether the expression (or SCC rule) of scalar op `name` reads its old
/// destination (`{d}`, `{D}`).
fn uses_old_destination(name: &str) -> bool {
    let reads = |e: &str| e.contains("{d}") || e.contains("{D}");
    [OPS32, OPS64, OPS64_32]
        .iter()
        .flat_map(|t| t.iter())
        .filter(|(n, ..)| *n == name)
        .any(|(_, e, scc)| reads(e) || matches!(scc, Scc::Expr(x) if reads(x)))
}

fn old_destination(
    cx: &mut Cx<'_>,
    op: &Op,
    inst: &Instruction,
    s: &mut Sources,
) -> Result<(), Refusal> {
    "0u".clone_into(&mut s.d);
    "0u".clone_into(&mut s.hi_d);
    // Only the ops that keep part of their destination read it: for the
    // rest the register is a source at most (`s_ff1_i32_b32 s0, s0` of a
    // lane mask reads it as a ballot, as a source).
    if !uses_old_destination(inst.name()) {
        return Ok(());
    }
    let dst = match inst.fields {
        Fields::Salu(f) => f.dst,
        Fields::Sopk(k) => k.reg,
        _ => None,
    };
    let Some(d) = dst else {
        return Ok(());
    };
    for (dword, slot) in [(0u8, &mut s.d), (1, &mut s.hi_d)] {
        if let Some(reg) = super::emit::op_reg(d, dword)
            && let Some(v) = cx.p.ir.read(op, reg)
        {
            *slot = cx.val(v)?;
        }
    }
    Ok(())
}

/// `s_getpc_b64`: the code offset of the next instruction, and a high
/// dword that marks the code (constant tables read through it).
fn getpc(cx: &mut Cx<'_>, op: &Op, inst: &Instruction) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let Fields::Salu(s) = inst.fields else {
        return Err(Refusal::Inconsistent("s_getpc_b64 fields"));
    };
    let d = s
        .dst
        .ok_or(Refusal::Inconsistent("s_getpc_b64 destination"))?;
    if let Some(v) = cx.dst(op, d, 0)? {
        out.def(v, hex(inst.next_offset()));
    }
    if let Some(v) = cx.dst(op, d, 1)? {
        out.def(v, hex(super::memory::CODE_HIGH));
    }
    Ok(out)
}

/// The `s_wqm` quads of the masks `op` writes, assigned to their atoms
/// ([`crate::structure::Atom::Helper`]): whether a lane's quad holds a
/// lane of the source mask.
fn wqm_quads(cx: &mut Cx<'_>, op: &Op, out: &mut OpOut) -> Result<(), Refusal> {
    let writes = cx.p.ir.writes(op);
    let Some(i) = writes
        .iter()
        .find_map(|w| super::bools::helper_atom(cx, w.value))
    else {
        return Ok(());
    };
    let inst = cx.inst(op)?;
    let (_, [src, _]) = fields(inst)?;
    let source = src
        .and_then(|o| super::emit::op_reg(o, 0))
        .and_then(|r| cx.p.ir.read(op, r))
        .ok_or(Refusal::Inconsistent("s_wqm without a source"))?;
    let Some(&(_, _, bits)) = cx.masks.get(&source) else {
        return Err(Refusal::Form {
            op: cx.cur_name(),
            what: "of a mask held as data",
        });
    };
    let quads = super::lanes::quad_any(cx, bits)?;
    out.pure.push(format!("a{i} = {quads};"));
    Ok(())
}

/// Whether the SCC `v` of a mask operation is read as data: by an op or
/// a phi, or by a branch that decides on it as a value ([`Atom::Scc`]). A
/// branch on a mask test decides on the structuring stage's condition
/// (the lane's own bit, a wave-wide test of its own, or, for a discard,
/// nothing), which reads no SCC.
fn read_as_data(cx: &Cx<'_>, v: ValueId) -> bool {
    cx.readers_of(v)
        .iter()
        .any(|r| !matches!(r, Reader::Branch(_)))
        || cx.atom_index.contains_key(&Atom::Scc(v))
}

/// A mask operation on derived masks: no data, only a wave test of its
/// result where SCC is read, and the quads of an `s_wqm`.
fn mask_op(cx: &mut Cx<'_>, at: OpRef, op: &Op) -> Result<Option<OpOut>, Refusal> {
    let writes = cx.p.ir.writes(op);
    let mask_writes: Vec<_> = writes
        .iter()
        .filter(|w| cx.is_mask(w.value))
        .copied()
        .collect();
    if mask_writes.is_empty() {
        return Ok(None);
    }
    let mut out = OpOut::default();
    wqm_quads(cx, op, &mut out)?;
    for w in writes {
        if w.reg == Reg::SCC || cx.is_mask(w.value) || !cx.is_read(w.value) {
            continue;
        }
        // `s_*_saveexec` of an EXEC held as data: the saved copy is that
        // data.
        let saved = cx.cur_name().contains("_saveexec_") && !w.reg.is_exec();
        let exec_reg = if !cx.wave64 || w.reg.index() % 2 == 0 {
            Reg::EXEC_LO
        } else {
            Reg::EXEC_HI
        };
        match cx
            .p
            .ir
            .read(op, exec_reg)
            .filter(|v| saved && !cx.is_mask(*v))
        {
            Some(old) => {
                let e = cx.val(old)?;
                out.def(w.value, e);
            }
            None => {
                return Err(Refusal::Form {
                    op: cx.cur_name(),
                    what: "writes a lane mask and data",
                });
            }
        }
    }
    wave_test(cx, at, op, &mask_writes, &mut out)?;
    Ok(Some(out))
}

/// The SCC of a mask operation, where it is read as data: whether some
/// lane of its result (EXEC where it writes EXEC) is set.
fn wave_test(
    cx: &mut Cx<'_>,
    _at: OpRef,
    op: &Op,
    mask_writes: &[crate::ir::Use],
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let scc = cx.p.ir.write(op, Reg::SCC);
    let Some(scc) = scc.filter(|&v| read_as_data(cx, v)) else {
        return Ok(());
    };
    let result = mask_writes
        .iter()
        .find(|w| w.reg == Reg::EXEC_LO)
        .or_else(|| mask_writes.first())
        .map(|w| w.value)
        .ok_or(Refusal::Inconsistent("a mask op without a result"))?;
    let bits = cx
        .masks
        .get(&result)
        .map(|m| m.2)
        .ok_or(Refusal::Inconsistent("a mask"))?;
    let any = super::lanes::wave_any(cx, result, bits, LaneOpKind::WaveTest)?;
    out.def(scc, format!("({any} ? 1u : 0u)"));
    Ok(())
}
