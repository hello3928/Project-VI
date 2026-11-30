//! Reads within a pixel's quad, in whole-quad code. The console runs such
//! a read (DPP `quad_perm`) in every lane of the quad, helper lanes
//! included. The host's helper lanes are no part of its wave operations
//! (`helper_tests`), so a ballot of the running lanes says a helper is not
//! running and the read takes its fallback: at a triangle's edge, where a
//! quad has helpers, a derivative is lost. The host's quad operations read
//! helper lanes, where all four lanes of the quad run the read together.
//!
//! That is known here ([`whole`]) where the op's EXEC is one an `s_wqm`
//! made, through the copies that save and restore it, and the lanes of the
//! wave are together: the way to the block is decided on values that are
//! the same in every lane, and no loop around it is left by its lanes at
//! different iterations. A condition computed from a wave operation is not
//! taken, as its result in a helper lane is not defined. Elsewhere a quad
//! read is a lane read with a running test, as in other stages.

use std::collections::HashSet;

use super::emit::{Cx, OpOut};
use super::interface::Stage;
use super::valu::V;
use super::{Refusal, lanes};
use crate::ir::{Def, Op, OpRef, Reg, ValueId};
use crate::structure::{Atom, Bool};

/// Whether `control` is a permutation within the quad.
pub(super) fn permutes(control: u32) -> bool {
    control <= 0xFF
}

/// Whether the quads of a pixel wave run the current op whole: every lane
/// of a quad with a lane in it.
pub(super) fn whole(cx: &mut Cx<'_>, x: &V<'_>) -> Result<bool, Refusal> {
    if cx.stage != Stage::Pixel {
        return Ok(false);
    }
    let Some(exec) = cx.p.ir.read(x.op, Reg::EXEC_LO) else {
        return Ok(false);
    };
    let active = lanes::active(cx)?;
    Ok(made_by_wqm(cx, exec) && loops_together(cx) && decided_alike(cx, active))
}

/// The name of op `at`.
fn name(cx: &Cx<'_>, op: &Op) -> &'static str {
    usize::try_from(op.inst)
        .ok()
        .and_then(|i| cx.p.program.instructions().get(i))
        .map_or("", |i| i.name())
}

/// The op that defines `v`, if one does.
fn op_of<'a>(cx: &Cx<'a>, at: OpRef) -> Option<&'a Op> {
    cx.p.ir.op(at)
}

/// Whether the mask `v` is an EXEC an `s_wqm` made: it, a copy of it (a
/// move, the old EXEC a `saveexec` saves), the union of it with another
/// mask, or a phi of such. Anything else (an intersection, above all with
/// the live mask, which drops the helpers) is not known to be.
fn made_by_wqm(cx: &Cx<'_>, v: ValueId) -> bool {
    let ir = cx.p.ir;
    let mut work = vec![v];
    let mut seen: HashSet<ValueId> = HashSet::new();
    // Each value is taken up once. A phi is one if each argument is, taking
    // the values on a cycle to be until an argument shows otherwise.
    for _ in 0..=ir.values().len() {
        let Some(v) = work.pop() else {
            return true;
        };
        if !seen.insert(v) {
            continue;
        }
        let Some(info) = ir.value(v) else {
            return false;
        };
        match info.def {
            Def::Entry => return false,
            Def::Phi { block, index } => {
                let phi = ir
                    .block(block)
                    .and_then(|b| b.phis.get(usize::try_from(index).unwrap_or(usize::MAX)));
                let Some(phi) = phi else {
                    return false;
                };
                work.extend(ir.args(phi).iter().map(|a| a.value));
            }
            Def::Op(at) => {
                let Some(op) = op_of(cx, at) else {
                    return false;
                };
                match source(cx, op, info.reg.is_exec()) {
                    Wqm::Is => {}
                    Wqm::From(from) => work.push(from),
                    Wqm::No => return false,
                }
            }
        }
    }
    false
}

/// What an op's mask result is, for [`made_by_wqm`].
enum Wqm {
    /// Whole quads.
    Is,
    /// Whole quads if this value is.
    From(ValueId),
    No,
}

/// What the result of `op` is, EXEC's (`exec`) or another register's.
fn source(cx: &Cx<'_>, op: &Op, exec: bool) -> Wqm {
    let name = name(cx, op);
    let old = cx.p.ir.read(op, Reg::EXEC_LO);
    if name.starts_with("s_wqm") {
        return Wqm::Is;
    }
    if name.contains("_saveexec") && !exec {
        return old.map_or(Wqm::No, Wqm::From);
    }
    if name.starts_with("s_mov_b") {
        let from = cx.p.ir.reads(op).first().map(|u| u.value);
        return from.map_or(Wqm::No, Wqm::From);
    }
    // A union holds each of its masks: the one that is not EXEC is the
    // saved EXEC where an `if` ends.
    if name.starts_with("s_or_saveexec") || name.starts_with("s_or_b") {
        let reads = cx.p.ir.reads(op);
        let saved = reads.iter().find(|u| !u.reg.is_exec()).map(|u| u.value);
        return saved.or(old).map_or(Wqm::No, Wqm::From);
    }
    Wqm::No
}

/// Whether the lanes of every loop around the current block leave it
/// together.
fn loops_together(cx: &Cx<'_>) -> bool {
    cx.p.structured
        .loops()
        .iter()
        .filter(|l| l.blocks.binary_search(&cx.block).is_ok())
        .all(|l| !l.divergent_exit)
}

/// Whether `b` tests only values that are the same in every lane of the
/// wave, helpers included, and that no wave operation computes.
fn decided_alike(cx: &Cx<'_>, b: Bool) -> bool {
    let mut stack = vec![b];
    let mut seen: HashSet<Bool> = HashSet::new();
    // Each node is visited once; there are at most `len`.
    for _ in 0..=2 * cx.bools.len() + 1 {
        let Some(n) = stack.pop() else {
            return true;
        };
        let Some(node) = cx.bools.node(n) else {
            continue;
        };
        if !seen.insert(n) {
            continue;
        }
        let atom = usize::try_from(node.var)
            .ok()
            .and_then(|i| cx.bools.atoms().get(i));
        let alike = match atom {
            Some(
                Atom::Scc(v)
                | Atom::Zero(v)
                | Atom::Equal {
                    value: v,
                    uniform: true,
                    ..
                },
            ) => scalar_only(cx, *v),
            _ => false,
        };
        if !alike {
            return false;
        }
        stack.push(node.lo);
        stack.push(node.hi);
    }
    false
}

/// Whether `v` is computed by scalar ops alone, none of which reads EXEC
/// or a mask a vector op wrote (the results of wave operations).
fn scalar_only(cx: &Cx<'_>, v: ValueId) -> bool {
    let ir = cx.p.ir;
    let mut work = vec![v];
    let mut seen: HashSet<ValueId> = HashSet::new();
    // Each value is taken up once.
    for _ in 0..=ir.values().len() {
        let Some(v) = work.pop() else {
            return true;
        };
        if !seen.insert(v) {
            continue;
        }
        let Some(info) = ir.value(v) else {
            return false;
        };
        if info.reg.is_exec() || cx.is_mask(v) {
            return false;
        }
        match info.def {
            Def::Entry => {}
            Def::Phi { block, index } => {
                let phi = ir
                    .block(block)
                    .and_then(|b| b.phis.get(usize::try_from(index).unwrap_or(usize::MAX)));
                let Some(phi) = phi else {
                    return false;
                };
                work.extend(ir.args(phi).iter().map(|a| a.value));
            }
            Def::Op(at) => {
                let Some(op) = op_of(cx, at).filter(|op| !op.class.is_vector()) else {
                    return false;
                };
                work.extend(ir.reads(op).iter().map(|u| u.value));
            }
        }
    }
    false
}

/// `own` of the lane of the quad that `control` picks for each, where the
/// quads run the op whole ([`whole`]).
pub(super) fn read(cx: &mut Cx<'_>, own: &str, control: u32, out: &mut OpOut) -> String {
    let t = cx.out.temp();
    let call = match control {
        0xB1 => Some(format!("QuadReadAcrossX({own})")),
        0x4E => Some(format!("QuadReadAcrossY({own})")),
        0x1B => Some(format!("QuadReadAcrossDiagonal({own})")),
        0x00 | 0x55 | 0xAA | 0xFF => Some(format!("QuadReadLaneAt({own}, {}u)", control & 3)),
        _ => None,
    };
    if let Some(call) = call {
        out.pure.push(format!("uint {t} = {call};"));
        return t;
    }
    // Each lane finds its place in the quad from its lane index, then picks
    // among the four lanes' values.
    let place = cx.out.temp();
    let mut four = Vec::new();
    for k in 0..4 {
        let q = cx.out.temp();
        out.pure
            .push(format!("uint {q} = QuadReadLaneAt({own}, {k}u);"));
        four.push(q);
    }
    let mut at = String::from("3u");
    for k in (0..3).rev() {
        let q = cx.out.temp();
        out.pure.push(format!(
            "uint {q} = QuadReadLaneAt(WaveGetLaneIndex(), {k}u);"
        ));
        at = format!("({q} == WaveGetLaneIndex() ? {k}u : {at})");
    }
    out.pure
        .push(format!("uint {place} = ({control}u >> (2u * {at})) & 3u;"));
    out.pure.push(format!(
        "uint {t} = {place} == 0u ? {} : {place} == 1u ? {} : {place} == 2u ? {} : {};",
        four[0], four[1], four[2], four[3]
    ));
    t
}
