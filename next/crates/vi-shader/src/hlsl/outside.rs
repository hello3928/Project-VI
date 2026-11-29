//! Ballots of lanes not running where the mask is read. A lane mask read
//! as data (a ballot, or a wave test of it) where some lane with its bit
//! set runs elsewhere (outside the lane branch the read is in, a saved
//! EXEC's other lanes) has no ballot there: the host runs only the lanes
//! at the read. It is taken earlier instead, at the end of a block that
//! dominates the read, where every lane with its bit set runs and every
//! atom of its lane condition is defined ([`point`]); the read takes the
//! ballot kept there (`vb<n>`, a `uint2` of the thread's own). The console
//! wave's register holds the same bits from that block on, as the mask is
//! one value. The block is in no loop the read is outside of, so a thread
//! at the read took the ballot in the same iteration, with the lanes of
//! its wave that were there.
//!
//! The translation finds such blocks where a read is refused, and is
//! written again with the ballots taken there ([`Early`]). On a split
//! 64-lane wave the ballot is the halves' exchange, where the group gets
//! to that block together ([`super::lanes`]); elsewhere the read stays
//! refused.

use std::collections::{HashMap, HashSet};

use super::Refusal;
use super::emit::Cx;
use super::lanes;
use crate::cfg::BlockId;
use crate::ir::ValueId;
use crate::structure::{Atom, Bool};

/// A ballot of the mask whose low dword is `mask`, taken at the end of
/// block `at`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Early {
    pub mask: ValueId,
    pub at: BlockId,
}

/// The ballots taken early in one writing of the program.
#[derive(Debug, Default)]
pub(super) struct State {
    /// Masks (low dwords) by the index of their `vb<n>`.
    taken: HashMap<ValueId, usize>,
    /// Masks whose ballot could not be taken where it was planned.
    failed: HashSet<ValueId>,
    /// Ballots the next writing should take, for reads refused in this one.
    wanted: Vec<Early>,
    /// The first read refused for want of one.
    refused: Option<Refusal>,
}

impl State {
    /// The ballots to take in the next writing; empty if none would help.
    pub fn wanted(&mut self) -> Vec<Early> {
        std::mem::take(&mut self.wanted)
    }
}

/// The ballot of the mask `v` (either dword) read where some lane with
/// its bit set is not running, which the read is otherwise refused as
/// `refused`: the name of its `uint2`. Where no ballot was planned but one
/// can be taken earlier, it is wanted for the next writing, and the read
/// is written as 0 in this one, which then fails with `refused`.
pub(super) fn read(cx: &mut Cx<'_>, v: ValueId, refused: Refusal) -> Result<String, Refusal> {
    let (lo, _, bits) = *cx
        .masks
        .get(&v)
        .ok_or(Refusal::Inconsistent("a ballot of data"))?;
    if let Some(n) = cx.outside.taken.get(&lo) {
        return Ok(format!("vb{n}"));
    }
    if seen_by_ballots(cx, bits)? && covers(cx, bits, cx.block)? {
        // The op's own EXEC holds fewer lanes than its block, whose lanes
        // all run the ballot: it is written before the op's guard.
        let guard = cx.guard.take();
        let pair = lanes::ballot_pair(cx, bits);
        cx.guard = guard;
        let (x, y) = pair?;
        return Ok(format!("uint2({x}, {y})"));
    }
    let planned = cx.p.early.iter().any(|e| e.mask == lo);
    let wanted = cx.outside.wanted.iter().any(|e| e.mask == lo);
    if planned || cx.outside.failed.contains(&lo) {
        return Err(refused);
    }
    if !wanted {
        let Some(at) = point(cx, bits, cx.block)? else {
            return Err(refused);
        };
        cx.outside.wanted.push(Early { mask: lo, at });
    }
    cx.outside.refused.get_or_insert(refused);
    Ok("uint2(0u, 0u)".into())
}

/// Fails if a read wanted a ballot this writing did not take.
pub(super) fn check(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    match cx.outside.refused.take() {
        Some(r) => Err(r),
        None => Ok(()),
    }
}

/// Takes the ballots planned at the end of block `b`, in every thread
/// that runs it: the block's EXEC is the lanes reaching it, which hold
/// every lane of the mask ([`point`]). A ballot that cannot be taken
/// leaves its reads refused; one taken in an earlier copy of the block
/// fails the writing.
pub(super) fn take_at_end(cx: &mut Cx<'_>, b: BlockId) -> Result<(), Refusal> {
    let here: Vec<ValueId> =
        cx.p.early
            .iter()
            .filter(|e| e.at == b)
            .map(|e| e.mask)
            .collect();
    for lo in here {
        let Some(&(_, _, bits)) = cx.masks.get(&lo) else {
            continue;
        };
        let guard = cx.guard.take();
        let pair = lanes::ballot_pair(cx, bits);
        cx.guard = guard;
        match pair {
            Ok((x, y)) => {
                let next = cx.outside.taken.len();
                let n = *cx.outside.taken.entry(lo).or_insert(next);
                if n == next {
                    cx.globals.push(format!("static uint2 vb{n};"));
                }
                cx.out.line(&format!("vb{n} = uint2({x}, {y});"))?;
            }
            Err(e) if cx.outside.taken.contains_key(&lo) => return Err(e),
            Err(_) => {
                cx.outside.failed.insert(lo);
            }
        }
    }
    Ok(())
}

/// The nearest block that strictly dominates `from`, in no loop `from` is
/// outside of, by whose end every atom `bits` tests is defined, and where
/// every lane with `bits` set is running whenever the block runs.
fn point(cx: &mut Cx<'_>, bits: Bool, from: BlockId) -> Result<Option<BlockId>, Refusal> {
    if !seen_by_ballots(cx, bits)? {
        return Ok(None);
    }
    let atoms = atoms_of(cx, bits)?;
    let cfg = cx.p.cfg;
    let mut d = from;
    // The dominator chain is at most one step per block.
    for _ in 0..cfg.blocks().len() {
        let Some(p) = cfg.idom(d).filter(|&p| p != d) else {
            return Ok(None);
        };
        d = p;
        let held = atoms.iter().all(|a| held_at(cx, *a, p));
        if held && loops_within(cx, p, from) && covers(cx, bits, p)? {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

/// Whether the host's ballots see every lane `bits` may hold: shader
/// model 6.6's wave ops do not see a pixel's helper lanes, which a mask
/// of `s_wqm` of the live mask on entry holds (`IsHelperLane()`).
fn seen_by_ballots(cx: &Cx<'_>, bits: Bool) -> Result<bool, Refusal> {
    Ok(!atoms_of(cx, bits)?
        .iter()
        .any(|a| matches!(*a, Atom::Helper(v) if super::bools::live_helpers(cx, v))))
}

/// Whether every loop around `p` is around `from` too.
pub(super) fn loops_within(cx: &Cx<'_>, p: BlockId, from: BlockId) -> bool {
    cx.p.structured
        .loops()
        .iter()
        .filter(|l| l.blocks.binary_search(&p).is_ok())
        .all(|l| l.blocks.binary_search(&from).is_ok())
}

/// Whether every lane with `bits` set reaches `p` in a wave that runs it.
fn covers(cx: &mut Cx<'_>, bits: Bool, p: BlockId) -> Result<bool, Refusal> {
    let too = |_| Refusal::Flow("a lane condition too large");
    let reach =
        cx.p.structured
            .blocks()
            .get(p.index())
            .map_or(Bool::FALSE, |l| l.reach);
    let here = cx.bools.exists_lane(reach).map_err(too)?;
    let within = cx.bools.and(bits, here).map_err(too)?;
    cx.bools.implies(within, reach).map_err(too)
}

/// Whether a thread at the end of block `p` holds what `atom` tests.
fn held_at(cx: &Cx<'_>, atom: Atom, p: BlockId) -> bool {
    match atom {
        Atom::LoopPhi(v) | Atom::Helper(v) => lanes::defined_by(cx, v, p),
        Atom::Unseen(_) => false,
        a => lanes::atom_defined(cx, &a, p),
    }
}

/// The atoms `b`'s diagram tests.
fn atoms_of(cx: &Cx<'_>, b: Bool) -> Result<Vec<Atom>, Refusal> {
    let mut out = Vec::new();
    let mut stack = vec![b];
    let mut seen = HashSet::new();
    // Each node is visited once and pushes two; the diagrams hold at most
    // `len` nodes.
    for _ in 0..=2 * cx.bools.len() + 1 {
        let Some(n) = stack.pop() else {
            return Ok(out);
        };
        let Some(node) = cx.bools.node(n) else {
            continue;
        };
        if !seen.insert(n) {
            continue;
        }
        let atom = *cx
            .bools
            .atoms()
            .get(usize::try_from(node.var).unwrap_or(usize::MAX))
            .ok_or(Refusal::Inconsistent("unknown atom"))?;
        if !out.contains(&atom) {
            out.push(atom);
        }
        stack.push(node.lo);
        stack.push(node.hi);
    }
    Err(Refusal::Flow("a lane condition too large"))
}
