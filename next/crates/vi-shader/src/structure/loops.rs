//! Natural loops: one per header, the union of its back edges' bodies.
//! A loop that lanes leave at different iterations must not hand a scalar
//! it changes to code after it, since each lane would see the value of its
//! own last iteration and the wave that of the last lane's. Waterfall
//! loops are recognised by their `v_readfirstlane_b32` and compare.

use std::collections::HashSet;

use super::analysis::block_id;
use super::{LoopInfo, StructureError, Waterfall};
use crate::cfg::{BlockId, Cfg};
use crate::ir::{Def, Ir, OpRef, RegFile, Terminator, ValueId};
use crate::isa::Program;

/// The most loops one program may have.
pub const MAX_LOOPS: usize = 1 << 12;

/// The natural loops of the reachable blocks, by header.
pub(super) fn find(cfg: &Cfg, ir: &Ir) -> Result<Vec<LoopInfo>, StructureError> {
    let n = cfg.blocks().len();
    let mut out: Vec<LoopInfo> = Vec::new();
    for &h in cfg.reverse_post_order() {
        let block = ir.block(h).ok_or(StructureError::Inconsistent)?;
        let latches: Vec<BlockId> = block
            .preds
            .iter()
            .copied()
            .filter(|&p| cfg.dominates(h, p))
            .collect();
        if latches.is_empty() {
            continue;
        }
        if out.len() >= MAX_LOOPS {
            return Err(StructureError::TooComplex);
        }
        let mut inside = vec![false; n];
        inside[h.index()] = true;
        let mut work = latches;
        // Each block enters the worklist at most once.
        while let Some(b) = work.pop() {
            if std::mem::replace(&mut inside[b.index()], true) {
                continue;
            }
            let preds = &ir.block(b).ok_or(StructureError::Inconsistent)?.preds;
            work.extend(preds.iter().filter(|p| !inside[p.index()]));
        }
        let blocks = (0..n).filter(|&b| inside[b]).map(block_id).collect();
        out.push(LoopInfo {
            header: h,
            blocks,
            divergent_exit: false,
        });
    }
    Ok(out)
}

/// The block where a use of a value happens, for every use: ops and
/// terminators in their block, phi arguments at the end of their
/// predecessor.
fn uses(ir: &Ir) -> Vec<(BlockId, ValueId)> {
    let mut out = Vec::new();
    for (b, block) in ir.blocks().iter().enumerate() {
        let id = block_id(b);
        for op in &block.ops {
            out.extend(ir.reads(op).iter().map(|u| (id, u.value)));
            out.extend(ir.keeps(op).iter().map(|u| (id, u.value)));
        }
        if let Terminator::Branch { cond, exec, .. } = block.terminator {
            out.extend(cond.iter().chain(&exec).map(|&v| (id, v)));
        }
        for phi in &block.phis {
            for (a, &p) in ir.args(phi).iter().zip(&block.preds) {
                out.push((p, a.value));
            }
        }
    }
    out
}

fn def_block(ir: &Ir, v: ValueId) -> Option<BlockId> {
    match ir.value(v)?.def {
        Def::Entry => None,
        Def::Phi { block, .. } => Some(block),
        Def::Op(at) => Some(at.block),
    }
}

/// Whether `v`, defined in `l`, can differ between iterations: a phi of
/// the header, or an op reading a value the loop defines.
fn varies(ir: &Ir, l: &LoopInfo, v: ValueId) -> bool {
    let inside = |x: ValueId| def_block(ir, x).is_some_and(|b| l.blocks.binary_search(&b).is_ok());
    match ir.value(v).map(|i| i.def) {
        Some(Def::Phi { .. }) => true,
        Some(Def::Op(at)) => ir
            .op(at)
            .is_some_and(|op| ir.reads(op).iter().any(|u| inside(u.value))),
        _ => false,
    }
}

/// Refuses scalars a loop with a divergent exit changes and code after it
/// uses; masks (`derived`) are per lane and exempt.
pub(super) fn check_temporal(
    ir: &Ir,
    loops: &[LoopInfo],
    derived: &HashSet<ValueId>,
) -> Result<(), StructureError> {
    if !loops.iter().any(|l| l.divergent_exit) {
        return Ok(());
    }
    for (at, v) in uses(ir) {
        let Some(info) = ir.value(v) else {
            continue;
        };
        if info.reg.file() == RegFile::Vector || derived.contains(&v) {
            continue;
        }
        let Some(d) = def_block(ir, v) else {
            continue;
        };
        for l in loops.iter().filter(|l| l.divergent_exit) {
            let defined_in = l.blocks.binary_search(&d).is_ok();
            let used_in = l.blocks.binary_search(&at).is_ok();
            if defined_in && !used_in && varies(ir, l, v) {
                return Err(StructureError::TemporalDivergence {
                    header: l.header,
                    reg: info.reg,
                });
            }
        }
    }
    Ok(())
}

/// Waterfall loops: a `v_readfirstlane_b32` in the loop whose result a
/// vector `v_cmp*_eq_*` in the loop compares with the value it read.
pub(super) fn waterfalls(program: &Program, ir: &Ir, loops: &[LoopInfo]) -> Vec<Waterfall> {
    let name = |inst: u32| {
        usize::try_from(inst)
            .ok()
            .and_then(|i| program.instructions().get(i))
            .map_or("", |i| i.name())
    };
    let mut out = Vec::new();
    for l in loops {
        let ops = || {
            l.blocks.iter().flat_map(|&b| {
                ir.block(b).into_iter().flat_map(move |blk| {
                    blk.ops.iter().enumerate().map(move |(i, op)| {
                        let at = OpRef {
                            block: b,
                            op: u32::try_from(i).unwrap_or(u32::MAX),
                        };
                        (at, op)
                    })
                })
            })
        };
        // (read op, its result, the value it read)
        let reads: Vec<(OpRef, ValueId, ValueId)> = ops()
            .filter(|(_, op)| name(op.inst) == "v_readfirstlane_b32")
            .filter_map(|(at, op)| {
                let src = ir
                    .reads(op)
                    .iter()
                    .find(|u| u.reg.file() == RegFile::Vector)?;
                Some((at, ir.writes(op).first()?.value, src.value))
            })
            .collect();
        let compares: Vec<OpRef> = ops()
            .filter(|(_, op)| {
                let n = name(op.inst);
                (n.starts_with("v_cmp_eq_") || n.starts_with("v_cmpx_eq_"))
                    && reads.iter().any(|&(_, s, v)| {
                        let r = ir.reads(op);
                        r.iter().any(|u| u.value == s) && r.iter().any(|u| u.value == v)
                    })
            })
            .map(|(at, _)| at)
            .collect();
        if !compares.is_empty() {
            out.push(Waterfall {
                header: l.header,
                reads: reads.iter().map(|r| r.0).collect(),
                compares,
            });
        }
    }
    out
}
