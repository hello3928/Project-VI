//! Natural loops: one per header, the union of its back edges' bodies.
//! A loop that lanes leave at different iterations hands code after it the
//! scalars of the wave's last iteration, while each lane has its own last
//! iteration's: [`varying`] finds the scalars that can differ between
//! iterations, which [`super::stale`] follows to their reads. Waterfall
//! loops are recognised by their `v_readfirstlane_b32` and compare.

use std::collections::{HashMap, HashSet};

use super::analysis::block_id;
use super::{LoopInfo, StructureError, Waterfall};
use crate::cfg::{BlockId, Cfg};
use crate::ir::{Def, Ir, OpClass, OpRef, RegFile, ValueId};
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

/// The block that defines `v`; `None` for entry values.
pub(super) fn def_block(ir: &Ir, v: ValueId) -> Option<BlockId> {
    match ir.value(v)?.def {
        Def::Entry => None,
        Def::Phi { block, .. } => Some(block),
        Def::Op(at) => Some(at.block),
    }
}

/// Whether an op of a loop writes memory a scalar load could read.
fn writes_memory(program: &Program, ir: &Ir, l: &LoopInfo) -> bool {
    l.blocks.iter().filter_map(|&b| ir.block(b)).any(|block| {
        block.ops.iter().any(|op| {
            let memory = matches!(op.class, OpClass::VectorMemory | OpClass::ScalarMemory);
            let name = name_of(program, op.inst);
            memory && (name.contains("store") || name.contains("atomic"))
        })
    })
}

fn name_of(program: &Program, inst: u32) -> &'static str {
    usize::try_from(inst)
        .ok()
        .and_then(|i| program.instructions().get(i))
        .map_or("", |i| i.name())
}

/// Phis of the loop that always equal one value: every argument is that
/// value or the phi itself (after the same is resolved for the arguments).
fn phi_aliases(ir: &Ir, l: &LoopInfo) -> HashMap<ValueId, ValueId> {
    let phis: Vec<_> = l
        .blocks
        .iter()
        .filter_map(|&b| ir.block(b))
        .flat_map(|block| block.phis.iter())
        .filter(|p| p.reg.file() != RegFile::Vector)
        .collect();
    let mut alias: HashMap<ValueId, ValueId> = HashMap::new();
    // Each productive round resolves at least one more phi.
    for _ in 0..=phis.len() {
        let mut changed = false;
        for p in &phis {
            let resolve = |v: ValueId| alias.get(&v).copied().unwrap_or(v);
            let mut others = ir
                .args(p)
                .iter()
                .map(|a| resolve(a.value))
                .filter(|&v| v != p.value);
            let Some(first) = others.next() else {
                continue;
            };
            if others.all(|v| v == first) && alias.get(&p.value) != Some(&first) {
                alias.insert(p.value, first);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    alias
}

/// Whether an op of the loop gives a different result in some iteration,
/// given the values already known to vary.
fn op_varies(
    program: &Program,
    ir: &Ir,
    op: &crate::ir::Op,
    vary: &HashSet<ValueId>,
    memory: bool,
) -> bool {
    let reads = ir.reads(op).iter().any(|u| vary.contains(&u.value));
    let name = name_of(program, op.inst);
    reads
        || match op.class {
            OpClass::Scalar => false,
            OpClass::ScalarMemory => memory || name.contains("memtime") || name.contains("atomic"),
            // Lane reads and compares depend on EXEC, and the rest on state
            // outside the program.
            _ => true,
        }
}

/// The scalar values a loop defines that can differ between iterations:
/// phis that do not always equal one value that does not vary, and ops
/// reading a varying value (or lanes, or memory the loop writes). Every
/// other value the loop defines is the same in each iteration that
/// computes it, so a lane's last iteration and its wave's agree on it.
pub(super) fn varying(
    program: &Program,
    ir: &Ir,
    l: &LoopInfo,
) -> Result<HashSet<ValueId>, StructureError> {
    let memory = writes_memory(program, ir, l);
    let alias = phi_aliases(ir, l);
    let mut vary = HashSet::new();
    let defined: usize = l
        .blocks
        .iter()
        .filter_map(|&b| ir.block(b))
        .map(|b| b.phis.len() + b.ops.len())
        .sum();
    // Each productive round adds at least one value.
    for _ in 0..=defined {
        let mut changed = false;
        for block in l.blocks.iter().filter_map(|&b| ir.block(b)) {
            for p in block
                .phis
                .iter()
                .filter(|p| p.reg.file() != RegFile::Vector)
            {
                let varies = alias.get(&p.value).is_none_or(|a| vary.contains(a));
                if varies && vary.insert(p.value) {
                    changed = true;
                }
            }
            for op in &block.ops {
                if !op_varies(program, ir, op, &vary, memory) {
                    continue;
                }
                for u in ir
                    .writes(op)
                    .iter()
                    .filter(|u| u.reg.file() != RegFile::Vector)
                {
                    changed |= vary.insert(u.value);
                }
            }
        }
        if !changed {
            return Ok(vary);
        }
    }
    Err(StructureError::TooComplex)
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
