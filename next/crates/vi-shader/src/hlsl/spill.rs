//! VGPRs a program keeps scalars in, one per lane, as spilled SGPRs are
//! kept: `v_writelane_b32` writes a scalar into one lane whatever EXEC
//! holds, and `v_readlane_b32` reads it back. On the host a lane's VGPR
//! is its thread's, so a write to a lane whose thread does not run there
//! (outside the lane branch the write is in) is lost.
//!
//! Each write at a constant lane keeps its scalar per thread as well
//! (`wl<block>_<op>`, at the write, in every thread that runs it), and a
//! read at a constant lane takes the scalar of the latest write to that
//! lane before it, found back along the register's values, where every
//! lane at the read ran that write in the same iteration; a read of a
//! lane none of them wrote reads the register before them. A write to a
//! lane that may not run is lowered only where every read of the values
//! after it is such a read or such a write; elsewhere it is refused.

use super::Refusal;
use super::emit::{Cx, Reader, op_reg};
use crate::cfg::BlockId;
use crate::ir::{Def, Op, OpRef, RegFile, ValueId};
use crate::isa::{Fields, Operand};
use crate::structure::Bool;

/// Values a register's chain of lane writes and reads is followed for.
const MAX_CHAIN: usize = 4096;

/// What a refused lane write or read is refused as.
const LOST_WRITE: &str = "a lane write to a lane that may not run, read as a vector";
const UNSEEN_WRITE: &str = "a lane write to a lane that may not run";

/// The lane a source names, where it is a constant: an inline integer,
/// a literal, or a scalar a move of a constant defines; masked to the
/// wave's lanes.
pub(super) fn constant_lane(cx: &Cx<'_>, op: &Op, o: Operand) -> Option<u32> {
    let mask = if cx.wave64 { 63 } else { 31 };
    let n = match o {
        Operand::Int(n) => i32::from(n).cast_unsigned(),
        Operand::Literal(l) => l,
        o => cx.constant_of(cx.p.ir.read(op, op_reg(o, 0)?)?)?,
    };
    Some(n & mask)
}

/// The name of the scalar the lane write at `at` keeps per thread.
pub(super) fn kept(at: OpRef) -> String {
    format!("wl{}_{}", at.block.0, at.op)
}

/// Declares [`kept`]'s variable once, at file scope (`static`), so it
/// stays in scope wherever the write's block is written.
pub(super) fn declare(cx: &mut Cx<'_>, at: OpRef) {
    let decl = format!("static uint {};", kept(at));
    if !cx.globals.contains(&decl) {
        cx.globals.push(decl);
    }
}

/// The lane write defining `v`: where it is, the register's value before
/// it, and its constant lane.
fn written(cx: &Cx<'_>, v: ValueId) -> Option<(OpRef, ValueId, u32)> {
    let ir = cx.p.ir;
    let Some(Def::Op(at)) = ir.value(v).map(|i| i.def) else {
        return None;
    };
    let op = ir.op(at)?;
    let inst = cx.inst(op).ok()?;
    if inst.name() != "v_writelane_b32" {
        return None;
    }
    let Fields::Valu(f) = inst.fields else {
        return None;
    };
    let lane = constant_lane(cx, op, f.src.get(1).copied().flatten()?)?;
    let reg = ir.value(v)?.reg;
    let old = ir
        .keeps(op)
        .iter()
        .find(|u| u.reg == reg)
        .map(|u| u.value)
        .or_else(|| ir.read(op, reg))?;
    Some((at, old, lane))
}

/// The lanes that reach block `b`.
fn reach_of(cx: &Cx<'_>, b: BlockId) -> Bool {
    cx.p.structured
        .blocks()
        .get(b.index())
        .map_or(Bool::FALSE, |l| l.reach)
}

/// Whether every lane of the wave runs the block being lowered whenever
/// one does: a lane write there reaches its lane's thread.
pub(super) fn every_lane_here(cx: &mut Cx<'_>) -> Result<bool, Refusal> {
    let too = |_| Refusal::Flow("a lane condition too large");
    let reach = cx.reach();
    let here = cx.bools.exists_lane(reach).map_err(too)?;
    cx.bools.implies(here, reach).map_err(too)
}

/// Fails unless the lane write `dst` (at constant lane `lane`, `None`
/// for a computed one) reaches its lane's thread, or every later read of
/// the register is a lane read at a constant lane ([`closed`]).
pub(super) fn check_write(cx: &mut Cx<'_>, dst: ValueId, lane: Option<u32>) -> Result<(), Refusal> {
    if every_lane_here(cx)? {
        return Ok(());
    }
    let what = match lane {
        None => UNSEEN_WRITE,
        Some(_) if closed(cx, dst)? => return Ok(()),
        Some(_) => LOST_WRITE,
    };
    Err(Refusal::Form {
        op: "v_writelane_b32",
        what,
    })
}

/// Whether every read of `v`, and of the values lane writes make of it,
/// is a lane write (of the register before it) or a lane read that
/// takes a kept scalar or the register before the writes ([`resolve`]),
/// each at a constant lane.
fn closed(cx: &mut Cx<'_>, v: ValueId) -> Result<bool, Refusal> {
    let ir = cx.p.ir;
    let mut stack = vec![v];
    for _ in 0..MAX_CHAIN {
        let Some(cur) = stack.pop() else {
            return Ok(true);
        };
        let readers = cx.readers_of(cur).to_vec();
        for r in readers {
            let Reader::Op(at) = r else {
                return Ok(false);
            };
            let op = cx.op_at(at)?;
            let inst = cx.inst(op)?;
            let Fields::Valu(f) = inst.fields else {
                return Ok(false);
            };
            let Some(lane) = f
                .src
                .get(1)
                .copied()
                .flatten()
                .and_then(|o| constant_lane(cx, op, o))
            else {
                return Ok(false);
            };
            let next = ir
                .writes(op)
                .iter()
                .find(|w| w.reg.file() == RegFile::Vector)
                .map(|w| w.value);
            match (inst.name(), next) {
                ("v_writelane_b32", Some(n)) if written(cx, n).is_some_and(|w| w.1 == cur) => {
                    stack.push(n);
                }
                ("v_readlane_b32", _) => {
                    if matches!(resolve(cx, cur, lane, at.block)?, Resolved::Unseen) {
                        return Ok(false);
                    }
                }
                _ => return Ok(false),
            }
        }
    }
    Err(Refusal::Flow("a lane write chain past its bound"))
}

/// What a lane read of a register at a constant lane reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Resolved {
    /// The scalar the latest write to that lane before it kept
    /// ([`kept`]), which every lane at the read took.
    Kept(String),
    /// No write to that lane is found: the register's value before the
    /// writes, read as usual.
    Before(ValueId),
    /// The latest write to that lane ran where some lane at the read did
    /// not: the read is lowered as usual, from the register itself.
    Unseen,
}

/// [`Resolved`] for a lane read in block `at` of `v` at `lane`.
pub(super) fn resolve(
    cx: &mut Cx<'_>,
    v: ValueId,
    lane: u32,
    at: BlockId,
) -> Result<Resolved, Refusal> {
    let too = |_| Refusal::Flow("a lane condition too large");
    let mut cur = v;
    for _ in 0..MAX_CHAIN {
        let Some((w, old, l)) = written(cx, cur) else {
            return Ok(Resolved::Before(cur));
        };
        if l != lane {
            cur = old;
            continue;
        }
        let (here, there) = (reach_of(cx, at), reach_of(cx, w.block));
        let seen = super::outside::loops_within(cx, w.block, at)
            && cx.bools.implies(here, there).map_err(too)?;
        return Ok(if seen {
            Resolved::Kept(kept(w))
        } else {
            Resolved::Unseen
        });
    }
    Err(Refusal::Flow("a lane write chain past its bound"))
}
