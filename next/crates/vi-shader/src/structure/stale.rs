//! Values a lane sees differently from its wave, and proof that no read
//! that matters sees the difference.
//!
//! A wave runs both sides of a divergent branch, so where its lanes meet
//! again each scalar register holds what the side it ran last (in reverse
//! post-order) left there, while a lane that came by an earlier side has,
//! in the per-lane form, the value of its own path. Such a value is
//! *stale* in the lanes where the two can differ (a [`Bool`]; for a mask,
//! per bit). A loop whose lanes leave at different iterations leaves the
//! wave with its last iteration's scalars, while each lane has its own
//! last iteration's: a scalar the same in every iteration is exact; any
//! other is handed on as the copy of a lane that ran its block when the
//! wave last did ([`LoopExit`]), unless it is stale or a waterfall loop
//! lies around the loop, where it is stale in every lane after the loop.
//!
//! Staleness flows forward through the values computed from a stale one:
//! scalar ops (each lane computes its copy from its own inputs), phis (in
//! the lanes that take the edge; every lane after a back edge) and the
//! scalar results of vector ops that read across lanes. It is refused
//! where a read observes it ([`StaleRead`]): a vector op in a lane that
//! runs it, EXEC where the wave could run an op the lane does not or skip
//! one it does, a branch in a lane at it, or an op with an effect. A value
//! stale only where nothing reads it is exact for every read. A scalar
//! join that a read refuses is taken from the wave instead ([`JoinCopy`])
//! where the lanes that meet there can read the wave's copy, and the walk
//! runs again.
//!
//! The walk is a worklist over SSA uses. A value's lanes only grow; after
//! [`MAX_WIDEN`] growths they become every lane, so the walk ends.

use std::collections::{HashMap, HashSet};

use super::analysis::{Analysis, block_id};
use super::bools::{Bool, Bools, TooComplex};
use super::masks::is_mask_op;
use super::{JoinCopy, LoopExit, LoopInfo, StaleRead, StructureError, Waterfall, loops};
use crate::cfg::BlockId;
use crate::ir::{BranchOn, Ir, OpClass, OpRef, Reg, RegFile, Terminator, ValueId};

/// Growths of one value's stale lanes before they become every lane.
const MAX_WIDEN: u32 = 8;
/// Scalar joins one program may take from the wave.
const MAX_JOIN_COPIES: usize = 256;

/// Edges into a join the wave's order of which is not known.
#[derive(Debug, Clone, Copy)]
struct Unordered;

/// A program's natural loops and, of them, its waterfall loops.
pub(super) type Loops<'a> = (&'a [LoopInfo], &'a [Waterfall]);

/// Where a stale value comes from: what a refusal names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    MaskJoin(BlockId),
    ScalarJoin { block: BlockId, reg: Reg },
    Loop { header: BlockId, reg: Reg },
}

impl Origin {
    fn refuse(self, read: StaleRead) -> StructureError {
        match self {
            Origin::MaskJoin(block) => StructureError::DivergentMaskJoin { block, read },
            Origin::ScalarJoin { block, reg } => {
                StructureError::DivergentScalarJoin { block, reg, read }
            }
            Origin::Loop { header, reg } => {
                StructureError::TemporalDivergence { header, reg, read }
            }
        }
    }
}

/// A read of a scalar or SCC value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Site {
    /// An op reads it from `reg`.
    Op { at: OpRef, reg: Reg },
    /// The phi `phi` of `block` takes it from the predecessor `pred`.
    Phi {
        block: BlockId,
        phi: usize,
        pred: usize,
    },
    /// The branch ending the block tests it.
    Cond(BlockId),
    /// The branch ending the block reads it as EXEC.
    Exec(BlockId),
}

impl Site {
    fn block(self) -> BlockId {
        match self {
            Site::Op { at, .. } => at.block,
            Site::Phi { block, .. } | Site::Cond(block) | Site::Exec(block) => block,
        }
    }
}

/// A stale value: its lanes, where they come from, how often they grew.
#[derive(Debug, Clone, Copy)]
struct Taint {
    lanes: Bool,
    origin: Origin,
    growths: u32,
    /// The lanes are those whose own bit differs (a mask joined, then
    /// mask arithmetic and phis only), not those whose copy differs.
    bitwise: bool,
}

/// The walk's state.
#[derive(Default)]
struct Walk {
    taint: HashMap<ValueId, Taint>,
    work: Vec<ValueId>,
    /// Every read of a scalar or SCC value, sorted by value.
    sites: Vec<(ValueId, Site)>,
}

fn scalar(ir: &Ir, v: ValueId) -> bool {
    ir.value(v).is_some_and(|i| i.reg.file() != RegFile::Vector)
}

/// Every read of a scalar or SCC value, sorted by value.
fn sites(ir: &Ir) -> Result<Vec<(ValueId, Site)>, StructureError> {
    let mut out = Vec::new();
    for (b, block) in ir.blocks().iter().enumerate() {
        let id = block_id(b);
        for (i, op) in block.ops.iter().enumerate() {
            let at = OpRef {
                block: id,
                op: u32::try_from(i).map_err(|_| StructureError::TooComplex)?,
            };
            let reads = ir.reads(op).iter().filter(|u| scalar(ir, u.value));
            out.extend(reads.map(|u| (u.value, Site::Op { at, reg: u.reg })));
        }
        for (phi, p) in block.phis.iter().enumerate() {
            for (pred, a) in ir.args(p).iter().enumerate() {
                if scalar(ir, a.value) {
                    out.push((
                        a.value,
                        Site::Phi {
                            block: id,
                            phi,
                            pred,
                        },
                    ));
                }
            }
        }
        if let Terminator::Branch { on, cond, exec, .. } = block.terminator {
            out.push((cond[0], Site::Cond(id)));
            if cond[1] != cond[0] {
                out.push((cond[1], Site::Cond(id)));
            }
            if !matches!(on, BranchOn::Execz | BranchOn::Execnz) {
                out.push((exec[0], Site::Exec(id)));
                if exec[1] != exec[0] {
                    out.push((exec[1], Site::Exec(id)));
                }
            }
        }
    }
    out.sort_by_key(|s| s.0);
    Ok(out)
}

impl Analysis<'_> {
    /// Per edge of `edges` (predecessor, lane condition) into one block:
    /// the condition, the same in every lane, that it is the last of them
    /// the wave runs. The wave runs the forward blocks its lanes need along
    /// one path, so in reverse post-order: it arrives by the latest edge
    /// some lane takes, and its registers hold what that path left.
    pub fn last_edges(&mut self, edges: &[(BlockId, Bool)]) -> Result<Vec<Bool>, StructureError> {
        let mut taken = Vec::with_capacity(edges.len());
        for &(_, c) in edges {
            taken.push(self.b.exists_lane(c)?);
        }
        let mut last = Vec::with_capacity(edges.len());
        for (i, &(p, _)) in edges.iter().enumerate() {
            let mut later = Bool::FALSE;
            for (k, &(q, _)) in edges.iter().enumerate() {
                if self.order[q.index()] > self.order[p.index()] {
                    later = self.b.or(later, taken[k])?;
                }
            }
            let none_later = self.b.not(later)?;
            last.push(self.b.and(taken[i], none_later)?);
        }
        Ok(last)
    }

    /// The lanes that arrive at a join by edge `i` of `edges` while the
    /// wave arrives by a later edge `f` (`last[f]`) whose value differs
    /// where `differs(i, f)`: in them a lane's value is not its wave's.
    pub fn stale_at_join(
        &mut self,
        edges: &[(BlockId, Bool)],
        last: &[Bool],
        differs: &mut dyn FnMut(&mut Bools, usize, usize) -> Result<Bool, TooComplex>,
    ) -> Result<Bool, StructureError> {
        let mut out = Bool::FALSE;
        for (i, &(p, c)) in edges.iter().enumerate() {
            let mut d = Bool::FALSE;
            for (f, &(q, _)) in edges.iter().enumerate() {
                let lf = last.get(f).copied().unwrap_or(Bool::TRUE);
                if self.order[q.index()] <= self.order[p.index()] || lf == Bool::FALSE {
                    continue;
                }
                let x = differs(&mut self.b, i, f)?;
                let x = self.b.and(lf, x)?;
                d = self.b.or(d, x)?;
            }
            let x = self.b.and(c, d)?;
            out = self.b.or(out, x)?;
        }
        Ok(out)
    }

    /// Refuses the program if a read observes a stale value; returns the
    /// values loops hand on from their last iteration, and the scalars
    /// joins take from the wave. A scalar join a read refuses becomes a
    /// [`JoinCopy`] where it can ([`Analysis::copyable`]), and the walk
    /// runs again, at most [`MAX_JOIN_COPIES`] times.
    pub(super) fn check_stale(
        &mut self,
        derived: &HashSet<ValueId>,
        all: Loops<'_>,
        wave: &[JoinCopy],
    ) -> Result<(Vec<LoopExit>, Vec<JoinCopy>), StructureError> {
        let sites = sites(self.ir)?;
        let mut copies: Vec<JoinCopy> = wave.to_vec();
        for _ in 0..=MAX_JOIN_COPIES {
            match self.check_stale_once(derived, all, &sites, &copies) {
                Err(StructureError::DivergentScalarJoin { block, reg, read })
                    if copies.len() < MAX_JOIN_COPIES =>
                {
                    let Some(copy) = self.copyable(block, reg, all) else {
                        return Err(StructureError::DivergentScalarJoin { block, reg, read });
                    };
                    if copies.iter().any(|c| c.value == copy.value) {
                        return Err(StructureError::DivergentScalarJoin { block, reg, read });
                    }
                    copies.push(copy);
                }
                r => {
                    copies.sort_unstable_by_key(|c| (c.block, c.value));
                    return r.map(|exits| (exits, copies));
                }
            }
        }
        Err(StructureError::TooComplex)
    }

    /// The copy of the phi of `reg` at `block`, if every lane can take
    /// the wave's copy of it on entry: the block is entered by forward
    /// edges only, which leave no loop or one ([`Analysis::left_loop`]),
    /// and lies in no waterfall loop (whose single pass on the host meets
    /// the lanes of every group at once, where the console meets each
    /// group's apart).
    fn copyable(
        &self,
        block: BlockId,
        reg: Reg,
        (loops, waterfalls): Loops<'_>,
    ) -> Option<JoinCopy> {
        let blk = self.ir.block(block)?;
        let forward = blk.preds.iter().all(|&p| self.forward(p, block));
        let waterfall = |l: &LoopInfo| waterfalls.iter().any(|w| w.header == l.header);
        let in_waterfall = loops.iter().any(|l| inside(l, block) && waterfall(l));
        if !forward || in_waterfall {
            return None;
        }
        let leaves = self.left_loop(block, (loops, waterfalls)).ok()?;
        let value = blk.phis.iter().find(|p| p.reg == reg)?.value;
        Some(JoinCopy {
            block,
            value,
            leaves,
        })
    }

    /// The loop the edges into `block` leave, if they can be ordered as
    /// the wave runs them (else [`Unordered`]): none where no edge leaves
    /// a loop; else every edge that does leaves the same one, no waterfall
    /// loop, and only it, every edge out of it enters `block`, and every
    /// other edge comes from a block before its header or after all its
    /// blocks in reverse post-order (so before or after it).
    fn left_loop(
        &self,
        block: BlockId,
        (loops, waterfalls): Loops<'_>,
    ) -> Result<Option<BlockId>, Unordered> {
        let blk = self.ir.block(block).ok_or(Unordered)?;
        let mut left: Option<&LoopInfo> = None;
        for &p in &blk.preds {
            let mut out = loops.iter().filter(|l| inside(l, p) && !inside(l, block));
            let Some(l) = out.next() else {
                continue;
            };
            let enters = loops.iter().any(|l| !inside(l, p) && inside(l, block));
            if out.next().is_some() || enters || left.is_some_and(|m| m.header != l.header) {
                return Err(Unordered);
            }
            left = Some(l);
        }
        let Some(l) = left else {
            return Ok(None);
        };
        let waterfall = waterfalls.iter().any(|w| w.header == l.header);
        let exits_here = l.blocks.iter().all(|&x| {
            self.cfg
                .block(x)
                .is_none_or(|c| c.succs.iter().all(|s| inside(l, *s) || *s == block))
        });
        let order = |b: BlockId| self.order.get(b.index()).copied().unwrap_or(usize::MAX);
        let last = l.blocks.iter().map(|&b| order(b)).max().unwrap_or(0);
        let apart = blk
            .preds
            .iter()
            .filter(|&&p| !inside(l, p))
            .all(|&p| order(p) < order(l.header) || order(p) > last);
        if waterfall || !exits_here || !apart {
            return Err(Unordered);
        }
        Ok(Some(l.header))
    }

    /// One walk of [`Analysis::check_stale`], with the joins `copies`
    /// taken from the wave.
    fn check_stale_once(
        &mut self,
        derived: &HashSet<ValueId>,
        loops: Loops<'_>,
        sites: &[(ValueId, Site)],
        copies: &[JoinCopy],
    ) -> Result<Vec<LoopExit>, StructureError> {
        let mut w = Walk {
            sites: sites.to_vec(),
            ..Walk::default()
        };
        for (block, key, lanes) in self.stale_masks.clone() {
            let origin = Origin::MaskJoin(block);
            self.taint(&mut w, key.0, lanes, origin, true)?;
            self.taint(&mut w, key.1, lanes, origin, true)?;
        }
        self.scalar_joins(&mut w, derived, copies)?;
        self.drain(&mut w, derived)?;
        // A copy must not be stale through its arguments: the lane it
        // copies could hold a value that differs from the wave's.
        for c in copies {
            if let Some(t) = w.taint.get(&c.value) {
                return Err(t.origin.refuse(StaleRead::Copy));
            }
        }
        let exits = self.loop_exits(&mut w, derived, loops, copies)?;
        self.drain(&mut w, derived)?;
        // A value handed on must not have become stale since: its last
        // lane's copy could be one that differs.
        for e in &exits {
            if w.taint.contains_key(&e.value) {
                let reg = self
                    .ir
                    .value(e.value)
                    .ok_or(StructureError::Inconsistent)?
                    .reg;
                return Err(StructureError::TemporalDivergence {
                    header: e.header,
                    reg,
                    read: StaleRead::Exit,
                });
            }
        }
        Ok(exits)
    }

    /// Adds `lanes` to the stale lanes of `v`; `bitwise` as
    /// [`Taint::bitwise`].
    fn taint(
        &mut self,
        w: &mut Walk,
        v: ValueId,
        lanes: Bool,
        origin: Origin,
        bitwise: bool,
    ) -> Result<(), StructureError> {
        if lanes == Bool::FALSE {
            return Ok(());
        }
        let old = w.taint.get(&v).copied();
        let before = old.map_or(Bool::FALSE, |t| t.lanes);
        let was_bitwise = old.is_none_or(|t| t.bitwise);
        let mut after = self.b.or(before, lanes)?;
        if after == before && (was_bitwise == bitwise || !was_bitwise) {
            return Ok(());
        }
        let growths = old.map_or(0, |t| t.growths + 1);
        if growths >= MAX_WIDEN {
            after = Bool::TRUE;
        }
        let taint = Taint {
            lanes: after,
            origin: old.map_or(origin, |t| t.origin),
            growths,
            bitwise: was_bitwise && bitwise,
        };
        w.taint.insert(v, taint);
        w.work.push(v);
        Ok(())
    }

    /// Follows stale values to their reads.
    fn drain(&mut self, w: &mut Walk, derived: &HashSet<ValueId>) -> Result<(), StructureError> {
        let bound = (MAX_WIDEN as usize + 2) * (self.ir.values().len() + 1);
        for _ in 0..bound {
            let Some(v) = w.work.pop() else {
                return Ok(());
            };
            let Some(&t) = w.taint.get(&v) else {
                continue;
            };
            let first = w.sites.partition_point(|s| s.0 < v);
            let reads: Vec<Site> = w.sites[first..]
                .iter()
                .take_while(|s| s.0 == v)
                .map(|s| s.1)
                .collect();
            for site in reads {
                self.read(w, site, v, t, derived)?;
            }
        }
        Err(StructureError::TooComplex)
    }

    /// What a read of `v`, stale in `t`, does.
    fn read(
        &mut self,
        w: &mut Walk,
        site: Site,
        v: ValueId,
        t: Taint,
        derived: &HashSet<ValueId>,
    ) -> Result<(), StructureError> {
        match site {
            Site::Op { at, reg } => self.read_by_op(w, at, reg, v, t, derived),
            Site::Phi { block, phi, pred } => self.read_by_phi(w, block, phi, pred, t),
            Site::Cond(b) => self.read_by_branch(b, t),
            Site::Exec(b) => {
                let decided = matches!(self.when[b.index()], Some((_, super::BranchKind::Uniform)));
                if decided {
                    Ok(())
                } else {
                    self.observed(b, t, StaleRead::Branch)
                }
            }
        }
    }

    /// Refuses if a lane at `b` has `t` stale.
    fn observed(&mut self, b: BlockId, t: Taint, read: StaleRead) -> Result<(), StructureError> {
        let r = self.reach[b.index()];
        if self.b.and(r, t.lanes)? == Bool::FALSE {
            Ok(())
        } else {
            Err(t.origin.refuse(read))
        }
    }

    fn read_by_branch(&mut self, b: BlockId, t: Taint) -> Result<(), StructureError> {
        let block = self.ir.block(b).ok_or(StructureError::Inconsistent)?;
        let Terminator::Branch {
            cond,
            taken,
            not_taken,
            ..
        } = block.terminator
        else {
            return Ok(());
        };
        // A discard's exit is never taken; a branch to one block decides
        // nothing.
        if taken == not_taken || self.discards_at(cond[0]) {
            return Ok(());
        }
        self.observed(b, t, StaleRead::Branch)
    }

    fn read_by_phi(
        &mut self,
        w: &mut Walk,
        block: BlockId,
        phi: usize,
        pred: usize,
        t: Taint,
    ) -> Result<(), StructureError> {
        let ir = self.ir;
        let blk = ir.block(block).ok_or(StructureError::Inconsistent)?;
        let p = *blk.preds.get(pred).ok_or(StructureError::Inconsistent)?;
        let value = blk.phis.get(phi).ok_or(StructureError::Inconsistent)?.value;
        // After a back edge the lane conditions name the next iteration's
        // values: every lane is taken to differ.
        let lanes = if self.forward(p, block) {
            let c = self.edge(p, block)?;
            self.b.and(c, t.lanes)?
        } else {
            Bool::TRUE
        };
        self.taint(w, value, lanes, t.origin, t.bitwise)
    }

    fn read_by_op(
        &mut self,
        w: &mut Walk,
        at: OpRef,
        reg: Reg,
        v: ValueId,
        t: Taint,
        derived: &HashSet<ValueId>,
    ) -> Result<(), StructureError> {
        let ir = self.ir;
        let op = ir.op(at).ok_or(StructureError::Inconsistent)?;
        let b = at.block;
        if op.class.is_vector() {
            return self.read_by_vector(w, at, reg, t, derived);
        }
        let name = self.op_name(op.inst)?;
        let bitwise = t.bitwise && is_mask_op(name, self.wave64);
        let lanes = match op.class {
            OpClass::Scalar if self.kills.contains(&at) => {
                self.observed(b, t, StaleRead::Effect)?;
                t.lanes
            }
            // A mask read as data (a count, a compare with zero) is every
            // lane's bit: every lane's copy can differ.
            OpClass::Scalar
                if derived.contains(&v) && reg != Reg::SCC && !is_mask_op(name, self.wave64) =>
            {
                Bool::TRUE
            }
            OpClass::Scalar => t.lanes,
            OpClass::ScalarMemory if ir.writes(op).iter().any(|u| scalar(ir, u.value)) => t.lanes,
            _ => {
                self.observed(b, t, StaleRead::Effect)?;
                t.lanes
            }
        };
        for u in ir.writes(op) {
            if scalar(ir, u.value) {
                self.taint(w, u.value, lanes, t.origin, bitwise)?;
            }
        }
        Ok(())
    }

    /// A vector op runs in the lanes at its block that its EXEC holds in;
    /// it must not read a stale value in one of them. A stale EXEC must
    /// agree in those lanes, and must not hold where the lane's own does
    /// not (the wave would run the op in a lane that is elsewhere): where
    /// its lanes are those whose own bit differs, a lane elsewhere with its
    /// bit set has it clear in the wave, and in any other lane it is
    /// refused.
    fn read_by_vector(
        &mut self,
        w: &mut Walk,
        at: OpRef,
        reg: Reg,
        t: Taint,
        derived: &HashSet<ValueId>,
    ) -> Result<(), StructureError> {
        let ir = self.ir;
        let op = ir.op(at).ok_or(StructureError::Inconsistent)?;
        let reach = self.reach[at.block.index()];
        if reg.is_exec() {
            let lo = ir
                .read(op, Reg::EXEC_LO)
                .ok_or(StructureError::Inconsistent)?;
            let key = self.exec_key(lo, ir.read(op, Reg::EXEC_HI));
            let seen = if t.bitwise {
                let bits = self.mask(key)?.bits;
                let off = self.b.not(bits)?;
                self.b.or(reach, off)?
            } else {
                Bool::TRUE
            };
            if self.b.and(seen, t.lanes)? != Bool::FALSE {
                return Err(t.origin.refuse(StaleRead::Exec));
            }
            return Ok(());
        }
        let guard = self
            .guards
            .get(at.block.index())
            .and_then(|g| g.get(usize::try_from(at.op).unwrap_or(usize::MAX)))
            .copied()
            .flatten();
        let active = match guard {
            Some(g) => self.b.and(reach, g)?,
            None => reach,
        };
        if self.b.and(active, t.lanes)? != Bool::FALSE {
            return Err(t.origin.refuse(StaleRead::Vector));
        }
        // A scalar result that is not a lane mask (a lane read) is one
        // value for the wave, computed from the stale operand.
        for u in ir.writes(op) {
            if scalar(ir, u.value) && !derived.contains(&u.value) {
                self.taint(w, u.value, t.lanes, t.origin, false)?;
            }
        }
        Ok(())
    }

    fn op_name(&self, inst: u32) -> Result<&'static str, StructureError> {
        self.program
            .instructions()
            .get(usize::try_from(inst).unwrap_or(usize::MAX))
            .map(crate::isa::Instruction::name)
            .ok_or(StructureError::Inconsistent)
    }

    /// Scalar phis (not masks) at divergent joins: stale in the lanes that
    /// come by an edge when the wave also ran a later one with another
    /// value; the wave's own value in every lane where it is copied.
    fn scalar_joins(
        &mut self,
        w: &mut Walk,
        derived: &HashSet<ValueId>,
        copies: &[JoinCopy],
    ) -> Result<(), StructureError> {
        let ir = self.ir;
        for (b, block) in ir.blocks().iter().enumerate() {
            if !self.divergent[b] {
                continue;
            }
            let id = block_id(b);
            for phi in &block.phis {
                if phi.reg.file() == RegFile::Vector
                    || derived.contains(&phi.value)
                    || copies.iter().any(|c| c.value == phi.value)
                {
                    continue;
                }
                let mut edges = Vec::new();
                let mut args = Vec::new();
                for (a, &p) in ir.args(phi).iter().zip(&block.preds) {
                    if self.forward(p, id) {
                        edges.push((p, self.edge(p, id)?));
                        args.push(a.value);
                    }
                }
                let last = self.last_edges(&edges)?;
                let lanes = self.stale_at_join(&edges, &last, &mut |_, i, k| {
                    Ok(if args[i] == args[k] {
                        Bool::FALSE
                    } else {
                        Bool::TRUE
                    })
                })?;
                let origin = Origin::ScalarJoin {
                    block: id,
                    reg: phi.reg,
                };
                self.taint(w, phi.value, lanes, origin, false)?;
            }
        }
        Ok(())
    }

    /// Scalars (not masks) that a loop lanes leave at different iterations
    /// can change between iterations: code after the loop reads what the
    /// wave computed the last time it ran the value's block, the copy of a
    /// lane that ran it then ([`LoopExit`], [`Analysis::hands_on`]); where
    /// no such lane can be told, the value is stale in every lane there. A
    /// read after a divergent loop around this one is that loop's to hand
    /// on, where the value varies in it too; a join that takes the wave's
    /// copy where it is entered from the loop ([`JoinCopy::leaves`]) takes
    /// a lane's that left last by those edges, which is exact.
    fn loop_exits(
        &mut self,
        w: &mut Walk,
        derived: &HashSet<ValueId>,
        (list, waterfalls): Loops<'_>,
        copies: &[JoinCopy],
    ) -> Result<Vec<LoopExit>, StructureError> {
        let mut varying: HashMap<BlockId, HashSet<ValueId>> = HashMap::new();
        for l in list.iter().filter(|l| l.divergent_exit) {
            varying.insert(l.header, loops::varying(self.program, self.ir, l)?);
        }
        let mut out = Vec::new();
        for l in list.iter().filter(|l| l.divergent_exit) {
            let mut values: Vec<ValueId> = varying
                .get(&l.header)
                .into_iter()
                .flatten()
                .copied()
                .filter(|v| scalar(self.ir, *v) && !derived.contains(v))
                .collect();
            values.sort_unstable();
            for v in values {
                // Reads after a divergent loop around `l` in which the
                // value varies are that loop's.
                let outer = |s: &Site| {
                    list.iter().any(|o| {
                        o.divergent_exit
                            && o.header != l.header
                            && inside(o, l.header)
                            && !inside(o, s.block())
                            && varying.get(&o.header).is_some_and(|x| x.contains(&v))
                    })
                };
                let taken_at_join = |s: &Site| {
                    let Site::Phi { block, phi, pred } = *s else {
                        return false;
                    };
                    let Some(b) = self.ir.block(block) else {
                        return false;
                    };
                    let from_l = b.preds.get(pred).is_some_and(|&p| inside(l, p));
                    from_l
                        && copies.iter().any(|c| {
                            c.block == block
                                && c.leaves == Some(l.header)
                                && b.phis.get(phi).is_some_and(|p| p.value == c.value)
                        })
                };
                let outside: Vec<Site> = reads_of(w, v)
                    .filter(|s| !inside(l, s.block()) && !outer(s) && !taken_at_join(s))
                    .collect();
                if outside.is_empty() {
                    continue;
                }
                if let Some(e) = self.hands_on(w, l, (list, waterfalls), v) {
                    out.push(e);
                    continue;
                }
                self.stale_after(w, l, v, &outside, derived)?;
            }
        }
        Ok(out)
    }

    /// Follows the reads `outside` loop `l` of a value `v` it does not
    /// hand on: stale in every lane there.
    fn stale_after(
        &mut self,
        w: &mut Walk,
        l: &LoopInfo,
        v: ValueId,
        outside: &[Site],
        derived: &HashSet<ValueId>,
    ) -> Result<(), StructureError> {
        let reg = self.ir.value(v).ok_or(StructureError::Inconsistent)?.reg;
        let t = Taint {
            lanes: Bool::TRUE,
            origin: Origin::Loop {
                header: l.header,
                reg,
            },
            growths: MAX_WIDEN,
            bitwise: false,
        };
        for &site in outside {
            self.read(w, site, v, t, derived)?;
        }
        Ok(())
    }

    /// How loop `l` hands on `v`, if it can ([`LoopExit::at`]): `v` is not stale, and no waterfall loop lies
    /// around `l` (on the host its single pass runs together the groups
    /// the console runs apart). Where `v`'s block lies directly in `l`, a
    /// loop that is no waterfall, and dominates every block `l` is left
    /// from, a lane that left last ran it last (`None`); otherwise the
    /// lanes record when they run it.
    fn hands_on(
        &self,
        w: &Walk,
        l: &LoopInfo,
        (list, waterfalls): Loops<'_>,
        v: ValueId,
    ) -> Option<LoopExit> {
        let d = loops::def_block(self.ir, v)?;
        if w.taint.contains_key(&v) {
            return None;
        }
        let waterfall = |o: &LoopInfo| waterfalls.iter().any(|f| f.header == o.header);
        let around = list
            .iter()
            .any(|o| o.header != l.header && inside(o, l.header) && waterfall(o));
        if around {
            return None;
        }
        let nested = list
            .iter()
            .any(|o| o.header != l.header && inside(l, o.header) && inside(o, d));
        let exits_after_d = l.blocks.iter().all(|&x| {
            let leaves = self
                .cfg
                .block(x)
                .is_some_and(|c| c.succs.iter().any(|s| !inside(l, *s)));
            !leaves || self.cfg.dominates(d, x)
        });
        let at = (!exits_after_d || nested || waterfall(l)).then_some(d);
        Some(LoopExit {
            header: l.header,
            value: v,
            at,
        })
    }
}

/// Whether loop `l` holds block `b`.
fn inside(l: &LoopInfo, b: BlockId) -> bool {
    l.blocks.binary_search(&b).is_ok()
}

/// The reads of `v`.
fn reads_of(w: &Walk, v: ValueId) -> impl Iterator<Item = Site> + '_ {
    let first = w.sites.partition_point(|s| s.0 < v);
    w.sites[first..]
        .iter()
        .take_while(move |s| s.0 == v)
        .map(|s| s.1)
}
