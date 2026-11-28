//! A pixel program's discard: `s_andn2_b64 live, live, kill` takes lanes
//! out of the live mask, and "no lane is left" (SCC clear) jumps to an
//! exit that only ends the program. On the console a discarded lane stays
//! in the wave as a helper of its quad's derivatives (EXEC is `s_wqm` of
//! the live mask), and no lane takes the exit while its wave has a live
//! lane. Here a discarded lane runs on as a live lane and is discarded at
//! that op ([`super::Discard`]): the host's `discard` keeps it as a helper
//! and drops its outputs and stores. So the live mask keeps the lane, and
//! the exit is never taken.

use std::collections::HashSet;

use super::analysis::block_id;
use crate::cfg::BlockId;
use crate::ir::{BranchOn, Def, Ir, OpClass, OpRef, Terminator};
use crate::isa::{Fields, Program, WaveSize};

/// Whether `b` only ends the program: no per-lane work but exports.
fn kill_exit(ir: &Ir, b: BlockId) -> bool {
    ir.block(b).is_some_and(|block| {
        block.terminator == Terminator::Stop
            && block.ops.iter().all(|op| {
                matches!(
                    op.class,
                    OpClass::Scalar | OpClass::Export | OpClass::Message | OpClass::State
                )
            })
    })
}

/// The ops that discard lanes: each is `s_andn2 live, live, x` whose SCC
/// decides a branch to a kill exit.
pub(super) fn find(program: &Program, ir: &Ir) -> HashSet<OpRef> {
    let name = match ir.wave() {
        WaveSize::Wave32 => "s_andn2_b32",
        WaveSize::Wave64 => "s_andn2_b64",
    };
    let mut out = HashSet::new();
    for (b, block) in ir.blocks().iter().enumerate() {
        let Terminator::Branch {
            on,
            cond,
            taken,
            not_taken,
            ..
        } = block.terminator
        else {
            continue;
        };
        let exit = match on {
            BranchOn::Scc0 => taken,
            BranchOn::Scc1 => not_taken,
            _ => continue,
        };
        let Some(Def::Op(at)) = ir.value(cond[0]).map(|v| v.def) else {
            continue;
        };
        if at.block != block_id(b) || !kill_exit(ir, exit) {
            continue;
        }
        let Some(inst) = ir
            .op(at)
            .and_then(|op| usize::try_from(op.inst).ok())
            .and_then(|i| program.instructions().get(i))
        else {
            continue;
        };
        let same_pair =
            matches!(inst.fields, Fields::Salu(s) if s.dst.is_some() && s.dst == s.src[0]);
        if inst.name() == name && same_pair {
            out.insert(at);
        }
    }
    out
}
