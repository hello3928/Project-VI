//! Ops whose result depends on how lanes are laid out in a wave: what a
//! 32-lane host must lower differently from a 64-lane console wave. Most
//! are known by opcode; a ballot is any read of a lane mask that is not
//! mask arithmetic (EXEC under a vector op, a carry-in, a scalar mask
//! operation), and a wave test is a read of SCC from a mask operation, or
//! a compare of a mask with 0, as data.

use std::collections::HashSet;

use super::analysis::block_id;
use super::masks::is_mask_op;
use super::{LaneOp, LaneOpKind, StructureError};
use crate::ir::{Def, Ir, Op, OpRef, Reg, ValueId};
use crate::isa::shape::{Shape, valu_flags};
use crate::isa::{Fields, Instruction, Operand, Program, SpecialSource, ValuExt, WaveSize};

/// Lane-layout ops known by name.
const BY_NAME: &[(&str, LaneOpKind)] = &[
    ("v_readfirstlane_b32", LaneOpKind::ReadFirstLane),
    ("v_readlane_b32", LaneOpKind::ReadLane),
    ("v_writelane_b32", LaneOpKind::WriteLane),
    ("v_permlane16_b32", LaneOpKind::Permute),
    ("v_permlanex16_b32", LaneOpKind::Permute),
    ("ds_swizzle_b32", LaneOpKind::Permute),
    ("ds_permute_b32", LaneOpKind::Permute),
    ("ds_bpermute_b32", LaneOpKind::Permute),
    ("v_mbcnt_lo_u32_b32", LaneOpKind::LaneIndex),
    ("v_mbcnt_hi_u32_b32", LaneOpKind::LaneIndex),
    ("s_wqm_b32", LaneOpKind::Quad),
    ("s_wqm_b64", LaneOpKind::Quad),
    ("s_quadmask_b32", LaneOpKind::Quad),
    ("s_quadmask_b64", LaneOpKind::Quad),
];

pub(super) fn find(
    program: &Program,
    ir: &Ir,
    derived: &HashSet<ValueId>,
) -> Result<Vec<LaneOp>, StructureError> {
    let wave64 = ir.wave() == WaveSize::Wave64;
    let mut out = Vec::new();
    for (b, block) in ir.blocks().iter().enumerate() {
        for (i, op) in block.ops.iter().enumerate() {
            let at = OpRef {
                block: block_id(b),
                op: u32::try_from(i).map_err(|_| StructureError::TooComplex)?,
            };
            let inst = program
                .instructions()
                .get(usize::try_from(op.inst).unwrap_or(usize::MAX))
                .ok_or(StructureError::Inconsistent)?;
            let mut kinds = by_opcode(inst);
            kinds.extend(mask_reads(program, ir, op, inst, derived, wave64));
            kinds.sort_unstable();
            kinds.dedup();
            out.extend(kinds.into_iter().map(|kind| LaneOp { at, kind }));
        }
    }
    Ok(out)
}

fn by_opcode(inst: &Instruction) -> Vec<LaneOpKind> {
    let mut kinds: Vec<LaneOpKind> = BY_NAME
        .iter()
        .filter(|(n, _)| *n == inst.name())
        .map(|(_, k)| *k)
        .collect();
    match inst.fields {
        Fields::Valu(v) => {
            if matches!(v.ext, Some(ValuExt::Dpp16(_) | ValuExt::Dpp8(_))) {
                kinds.push(LaneOpKind::Dpp);
            }
            if v.src
                .contains(&Some(Operand::Special(SpecialSource::LdsDirect)))
            {
                kinds.push(LaneOpKind::Lds);
            }
        }
        Fields::Ds(d) if !d.gds && kinds.is_empty() => kinds.push(LaneOpKind::Lds),
        _ => {}
    }
    kinds
}

/// The registers an op reads as a lane mask.
fn mask_role(ir: &Ir, op: &Op, inst: &Instruction, wave64: bool) -> Vec<Reg> {
    if is_mask_op(inst.name(), wave64) {
        return ir
            .reads(op)
            .iter()
            .map(|u| u.reg)
            .filter(|&r| r != Reg::SCC)
            .collect();
    }
    let mut regs: Vec<Reg> = Vec::new();
    if op.class.is_vector() {
        regs.extend([Reg::EXEC_LO, Reg::EXEC_HI]);
    }
    if let (Fields::Valu(v), Shape::Valu(s)) = (inst.fields, inst.op.shape)
        && s.has(valu_flags::CARRY_IN)
    {
        let last = usize::from(s.sources).saturating_sub(1);
        if let Some(Some(o)) = v.src.get(last)
            && let Some(r) = o.code().and_then(Reg::scalar_code)
        {
            regs.push(r);
            regs.extend(r.next().filter(|_| wave64));
        }
    }
    regs
}

/// Whether `inst` compares a lane mask with 0 (`s_cmp_eq_u64 s[0:1], 0`).
fn compares_mask(inst: &Instruction, wave64: bool) -> bool {
    let width = if wave64 { "_u64" } else { "_u32" };
    let name = inst.name();
    (name == format!("s_cmp_eq{width}") || name == format!("s_cmp_lg{width}"))
        && matches!(inst.fields, Fields::Salu(s)
            if s.src.iter().any(|o| matches!(o, Some(Operand::Int(0) | Operand::Literal(0)))))
}

fn mask_reads(
    program: &Program,
    ir: &Ir,
    op: &Op,
    inst: &Instruction,
    derived: &HashSet<ValueId>,
    wave64: bool,
) -> Vec<LaneOpKind> {
    let role = mask_role(ir, op, inst, wave64);
    let mut kinds = Vec::new();
    for u in ir.reads(op) {
        if u.reg == Reg::SCC {
            if scc_of_mask(program, ir, u.value, derived, wave64) {
                kinds.push(LaneOpKind::WaveTest);
            }
            continue;
        }
        if !derived.contains(&u.value) || role.contains(&u.reg) {
            continue;
        }
        kinds.push(if compares_mask(inst, wave64) {
            LaneOpKind::WaveTest
        } else {
            LaneOpKind::Ballot
        });
    }
    kinds
}

/// Whether SCC value `scc` says whether a derived mask is zero.
fn scc_of_mask(
    program: &Program,
    ir: &Ir,
    scc: ValueId,
    derived: &HashSet<ValueId>,
    wave64: bool,
) -> bool {
    let Some(Def::Op(at)) = ir.value(scc).map(|v| v.def) else {
        return false;
    };
    let Some(op) = ir.op(at) else {
        return false;
    };
    let Some(inst) = usize::try_from(op.inst)
        .ok()
        .and_then(|i| program.instructions().get(i))
    else {
        return false;
    };
    let mask_op =
        is_mask_op(inst.name(), wave64) && ir.writes(op).iter().any(|w| derived.contains(&w.value));
    let mask_cmp =
        compares_mask(inst, wave64) && ir.reads(op).iter().any(|r| derived.contains(&r.value));
    mask_op || mask_cmp
}
