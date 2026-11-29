//! The analysis driver: per round, one walk in reverse post-order computing
//! what holds on entry to each block, the guard of each vector op and the
//! lane condition of each branch; then the loop-mask hypotheses are
//! checked, and a round that disproves one runs again with that mask as an
//! atom of its own.

use std::collections::{HashMap, HashSet};

use super::bools::{Atom, Bool, Bools, Order};
use super::{
    BranchKind, Discard, JoinCopy, LaneBlock, LaneExit, MAX_ROUNDS, StructureError, Structured,
    discard, lanes, loops, stale,
};
use crate::cfg::{BlockId, Cfg};
use crate::ir::{BranchOn, Ir, OpClass, OpRef, Reg, Terminator, ValueId};
use crate::isa::{Program, WaveSize};

/// A lane mask by the values of its low and high dword (the low one twice
/// in wave32).
pub(super) type Key = (ValueId, ValueId);

/// A mask's lane bit, and whether it derives from EXEC or a compare (as
/// opposed to data the program loaded or computed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MaskVal {
    pub bits: Bool,
    pub derived: bool,
}

impl MaskVal {
    /// Whether the value is data: not derived, and no constant mask
    /// (every lane or none).
    pub fn data(self) -> bool {
        !self.derived && self.bits != Bool::TRUE && self.bits != Bool::FALSE
    }
}

/// A mask merged at a loop header, taken to be `bits` (what enters the
/// loop) until the back edges are checked; `derived` as the
/// [`MaskVal`]'s, `masks` whether every value entering is a mask or a
/// constant one. A loop counter ([`Forced::Counter`]) has one too, with
/// `counter` set: its back edges are checked only for a derived mask.
pub(super) struct Hypothesis {
    pub block: BlockId,
    pub key: Key,
    pub bits: Bool,
    pub derived: bool,
    pub masks: bool,
    pub counter: bool,
}

/// What a loop header's value is taken to be once its back edges showed
/// that it changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Forced {
    /// A lane mask of its own ([`Atom::LoopPhi`]): a mask entering the
    /// loop or coming back on a back edge is derived.
    Mask,
    /// Data while no derived mask comes back: what enters the loop is a
    /// constant mask, and what comes back is not a mask (a loop counter
    /// that starts at 0).
    Counter,
    /// Data for good: a derived mask merged with data ([`MaskVal::data`])
    /// that a read needs as the register the wave holds, or a mask joined
    /// where lanes that took different paths meet, taken from the wave
    /// ([`JoinCopy`]).
    Data,
}

pub(super) struct Analysis<'a> {
    pub program: &'a Program,
    pub cfg: &'a Cfg,
    pub ir: &'a Ir,
    pub wave64: bool,
    pub b: Bools,
    pub memo: HashMap<Key, MaskVal>,
    /// Loop header values (low dwords) known to change: masks with atoms
    /// of their own, or data.
    pub forced: HashMap<ValueId, Forced>,
    pub hypotheses: Vec<Hypothesis>,
    /// Reverse post-order index per block; `usize::MAX` if unreachable.
    pub order: Vec<usize>,
    pub reach: Vec<Bool>,
    /// Per block ending in a branch: the lane condition and its kind.
    pub when: Vec<Option<(Bool, BranchKind)>>,
    /// Per block: lanes that took different paths meet there.
    pub divergent: Vec<bool>,
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Ops that discard lanes ([`super::discard`]).
    pub kills: HashSet<OpRef>,
    /// Masks merged at divergent joins, with the lanes where a lane's own
    /// value can differ from its wave's ([`super::stale`]).
    pub stale_masks: Vec<(BlockId, Key, Bool)>,
    /// Phis (low dwords) that merge a derived mask with data.
    pub mixed: HashSet<ValueId>,
    /// Phis to take as data in the next round, where a refusal names them.
    pub retry: Vec<ValueId>,
}

pub(super) fn block_id(i: usize) -> BlockId {
    BlockId(u32::try_from(i).unwrap_or(u32::MAX))
}

/// The analysis with the diagrams' variables in `order`.
pub(super) fn run(
    program: &Program,
    cfg: &Cfg,
    ir: &Ir,
    order: Order,
) -> Result<Structured, StructureError> {
    check_reducible(cfg)?;
    let kills = discard::find(program, ir);
    let mut forced = HashMap::new();
    // Each round starts again from the program, but keeps the diagrams
    // and their caches: a node is the same function in every round, so
    // what a round recomputes is mostly found in the caches.
    let mut bools = Bools::with_order(order);
    let mut wave_joins: Vec<JoinCopy> = Vec::new();
    let mut mixed = HashSet::new();
    for round in 1..=MAX_ROUNDS {
        let mut a = Analysis::new(program, cfg, ir, forced.clone(), bools);
        a.kills.clone_from(&kills);
        a.mixed.clone_from(&mixed);
        let passed = a.pass();
        mixed.extend(a.mixed.iter().copied());
        if let Err(e) = passed {
            let again = |v: &ValueId| forced.get(v) == Some(&Forced::Data);
            if a.retry.is_empty() || a.retry.iter().any(again) {
                return Err(e);
            }
            forced.extend(a.retry.iter().map(|&v| (v, Forced::Data)));
            bools = a.b;
            continue;
        }
        let changed = a.verify()?;
        mixed.extend(a.mixed.iter().copied());
        if changed.is_empty() {
            let mut stale = Vec::new();
            match a.finish(round, &wave_joins, &mut stale) {
                Err(StructureError::DivergentMaskJoin { block, read }) => {
                    let joins = wave_masks(program, (cfg, ir), &stale, block, &forced)?
                        .ok_or(StructureError::DivergentMaskJoin { block, read })?;
                    for (k, j) in joins {
                        forced.insert(k, Forced::Data);
                        wave_joins.push(j);
                    }
                    bools = Bools::with_order(order);
                    continue;
                }
                r => return r,
            }
        }
        // A counter may become a mask or data later; the others stay.
        for (v, f) in changed {
            if forced.get(&v).is_none_or(|&f| f == Forced::Counter) {
                forced.insert(v, f);
            }
        }
        bools = a.b;
    }
    Err(StructureError::NoConvergence)
}

/// The masks joined at `block` whose lanes can differ from the wave's
/// ([`Analysis::stale_masks`]), to take from the wave as data instead: the
/// low dword to force to data, and the copies of both dwords. `None`
/// where one is EXEC, is taken already, or the lanes meeting at `block`
/// cannot read the wave's copy (an edge into it goes back, or leaves
/// loops the wave's order of which is not known, [`stale::left_loop`],
/// or the block lies in a waterfall loop).
fn wave_masks(
    program: &Program,
    (cfg, ir): (&Cfg, &Ir),
    stale: &[(BlockId, Key, Bool)],
    block: BlockId,
    forced: &HashMap<ValueId, Forced>,
) -> Result<Option<Vec<(ValueId, JoinCopy)>>, StructureError> {
    let mut order = vec![usize::MAX; cfg.blocks().len()];
    for (i, b) in cfg.reverse_post_order().iter().enumerate() {
        order[b.index()] = i;
    }
    let loops = loops::find(cfg, ir)?;
    let waterfalls = loops::waterfalls(program, ir, &loops);
    let blk = ir.block(block).ok_or(StructureError::Inconsistent)?;
    let forward = blk
        .preds
        .iter()
        .all(|&p| order.get(p.index()) < order.get(block.index()));
    let in_waterfall = loops
        .iter()
        .any(|l| stale::inside(l, block) && waterfalls.iter().any(|w| w.header == l.header));
    let Ok(leaves) = stale::left_loop(cfg, ir, &order, block, (&loops, &waterfalls)) else {
        return Ok(None);
    };
    if !forward || in_waterfall {
        return Ok(None);
    }
    let mut out = Vec::new();
    for &(_, key, _) in stale.iter().filter(|s| s.0 == block) {
        let exec = [key.0, key.1]
            .iter()
            .any(|&v| ir.value(v).is_none_or(|i| i.reg.is_exec()));
        if exec || forced.contains_key(&key.0) {
            return Ok(None);
        }
        out.push((
            key.0,
            JoinCopy {
                block,
                value: key.0,
                leaves,
            },
        ));
        if key.1 != key.0 {
            out.push((
                key.1,
                JoinCopy {
                    block,
                    value: key.1,
                    leaves,
                },
            ));
        }
    }
    Ok((!out.is_empty()).then_some(out))
}

/// Every edge to a block no later in reverse post-order must go to a
/// block that dominates its source (a loop's single header).
fn check_reducible(cfg: &Cfg) -> Result<(), StructureError> {
    let mut order = vec![usize::MAX; cfg.blocks().len()];
    for (i, b) in cfg.reverse_post_order().iter().enumerate() {
        order[b.index()] = i;
    }
    for &p in cfg.reverse_post_order() {
        let block = cfg.block(p).ok_or(StructureError::Inconsistent)?;
        for &s in &block.succs {
            if order[s.index()] <= order[p.index()] && !cfg.dominates(s, p) {
                return Err(StructureError::Irreducible(s));
            }
        }
    }
    Ok(())
}

impl<'a> Analysis<'a> {
    fn new(
        program: &'a Program,
        cfg: &'a Cfg,
        ir: &'a Ir,
        forced: HashMap<ValueId, Forced>,
        b: Bools,
    ) -> Self {
        let n = cfg.blocks().len();
        let mut order = vec![usize::MAX; n];
        for (i, b) in cfg.reverse_post_order().iter().enumerate() {
            order[b.index()] = i;
        }
        Analysis {
            program,
            cfg,
            ir,
            wave64: ir.wave() == WaveSize::Wave64,
            b,
            memo: HashMap::new(),
            forced,
            hypotheses: Vec::new(),
            order,
            reach: vec![Bool::FALSE; n],
            when: vec![None; n],
            divergent: vec![false; n],
            guards: vec![Vec::new(); n],
            kills: HashSet::new(),
            stale_masks: Vec::new(),
            mixed: HashSet::new(),
            retry: Vec::new(),
        }
    }

    /// Whether the edge `p -> s` goes forward (not back to a loop header).
    pub fn forward(&self, p: BlockId, s: BlockId) -> bool {
        self.order.get(p.index()) < self.order.get(s.index())
    }

    /// What holds in a lane that takes the edge `p -> s`.
    pub fn edge(&mut self, p: BlockId, s: BlockId) -> Result<Bool, StructureError> {
        let r = self.reach[p.index()];
        let block = self.ir.block(p).ok_or(StructureError::Inconsistent)?;
        match (block.terminator, self.when[p.index()]) {
            (
                Terminator::Branch {
                    taken, not_taken, ..
                },
                Some((w, _)),
            ) if taken != not_taken => {
                let w = if s == taken { w } else { self.b.not(w)? };
                Ok(self.b.and(r, w)?)
            }
            _ => Ok(r),
        }
    }

    fn pass(&mut self) -> Result<(), StructureError> {
        let rpo = self.cfg.reverse_post_order().to_vec();
        let known = self.equality_constraint()?;
        for (i, &b) in rpo.iter().enumerate() {
            let block = self.ir.block(b).ok_or(StructureError::Inconsistent)?;
            let mut reach = if i == 0 { known } else { Bool::FALSE };
            let preds = block.preds.clone();
            for &p in &preds {
                if self.forward(p, b) {
                    let e = self.edge(p, b)?;
                    reach = self.b.or(reach, e)?;
                }
            }
            self.reach[b.index()] = reach;
            self.divergent[b.index()] = self.is_divergent(b, &preds)?;
            self.guard_ops(b)?;
            self.when[b.index()] = self.classify(b)?;
        }
        Ok(())
    }

    /// Whether lanes of one wave can arrive by two different forward edges.
    fn is_divergent(&mut self, b: BlockId, preds: &[BlockId]) -> Result<bool, StructureError> {
        let mut conds = Vec::new();
        for &p in preds {
            if self.forward(p, b) {
                let e = self.edge(p, b)?;
                conds.push(self.b.exists_lane(e)?);
            }
        }
        for (i, &x) in conds.iter().enumerate() {
            for &y in &conds[i + 1..] {
                if self.b.and(x, y)? != Bool::FALSE {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The EXEC mask an op or terminator reads, by its two dwords.
    pub fn exec_key(&self, lo: ValueId, hi: Option<ValueId>) -> Key {
        if self.wave64 {
            (lo, hi.unwrap_or(lo))
        } else {
            (lo, lo)
        }
    }

    fn guard_ops(&mut self, b: BlockId) -> Result<(), StructureError> {
        let ir = self.ir;
        let block = ir.block(b).ok_or(StructureError::Inconsistent)?;
        let reach = self.reach[b.index()];
        let mut guards = Vec::with_capacity(block.ops.len());
        let mut last: Option<(Bool, Option<Bool>)> = None;
        for op in &block.ops {
            let exec = ir.read(op, Reg::EXEC_LO).filter(|_| op.class.is_vector());
            let Some(lo) = exec else {
                guards.push(None);
                continue;
            };
            let key = self.exec_key(lo, ir.read(op, Reg::EXEC_HI));
            let bits = self.mask(key)?.bits;
            let guard = match last {
                Some((prev, g)) if prev == bits => g,
                _ => (!self.b.implies(reach, bits)?).then_some(bits),
            };
            last = Some((bits, guard));
            guards.push(guard);
        }
        self.guards[b.index()] = guards;
        Ok(())
    }

    /// The lane condition of the branch ending `b`.
    fn classify(&mut self, b: BlockId) -> Result<Option<(Bool, BranchKind)>, StructureError> {
        let block = self.ir.block(b).ok_or(StructureError::Inconsistent)?;
        let Terminator::Branch {
            on,
            cond,
            exec,
            taken,
            not_taken,
        } = block.terminator
        else {
            return Ok(None);
        };
        if taken == not_taken {
            return Ok(Some((Bool::TRUE, BranchKind::Uniform)));
        }
        let key = self.exec_key(cond[0], Some(cond[1]));
        let exec = self.exec_key(exec[0], Some(exec[1]));
        let out = match on {
            BranchOn::Execz | BranchOn::Execnz => {
                let m = self.mask(key)?.bits;
                let when = if on == BranchOn::Execnz {
                    m
                } else {
                    self.b.not(m)?
                };
                (when, self.kind_of(when))
            }
            BranchOn::Vccz | BranchOn::Vccnz => {
                let any = on == BranchOn::Vccnz;
                let m = self.mask(key)?;
                if m.derived {
                    self.any_branch(b, (m.bits, key), any, exec)?
                } else {
                    let zero = self.b.atom(Atom::Zero(cond[0]))?;
                    let when = if any { self.b.not(zero)? } else { zero };
                    (when, BranchKind::Uniform)
                }
            }
            BranchOn::Scc0 | BranchOn::Scc1 if self.discards_at(cond[0]) => {
                // No lane takes a discard's exit: discarded lanes run on.
                let when = if on == BranchOn::Scc0 {
                    Bool::FALSE
                } else {
                    Bool::TRUE
                };
                (when, BranchKind::Uniform)
            }
            BranchOn::Scc0 | BranchOn::Scc1 => {
                let set = on == BranchOn::Scc1;
                if let Some((m, means_any, k)) = self.scc_mask(cond[0])? {
                    self.any_branch(b, (m, k), set == means_any, exec)?
                } else {
                    let scc = self.scc_atom(cond[0])?;
                    let when = if set { scc } else { self.b.not(scc)? };
                    (when, BranchKind::Uniform)
                }
            }
        };
        Ok(Some(out))
    }

    /// Whether SCC value `scc` is set by a discard.
    pub fn discards_at(&self, scc: ValueId) -> bool {
        matches!(self.ir.value(scc).map(|v| v.def), Some(crate::ir::Def::Op(at)) if self.kills.contains(&at))
    }

    fn kind_of(&self, when: Bool) -> BranchKind {
        if self.b.is_uniform(when) {
            BranchKind::Uniform
        } else {
            BranchKind::Lane
        }
    }

    /// A branch taken when some lane has `m` set (`any`) or none has: on
    /// the lane's own bit if every active lane would decide alike, else
    /// wave-wide.
    fn any_branch(
        &mut self,
        block: BlockId,
        (mask, tested): (Bool, Key),
        any: bool,
        exec: Key,
    ) -> Result<(Bool, BranchKind), StructureError> {
        let pick = |s: &mut Self, x: Bool| if any { Ok(x) } else { s.b.not(x) };
        if self.b.is_uniform(mask) {
            return Ok((pick(self, mask)?, BranchKind::Uniform));
        }
        let exec_bits = self.mask(exec)?.bits;
        let active = self.b.and(exec_bits, self.reach[block.index()])?;
        let set = self.b.and(active, mask)?;
        let unset = self.b.not(mask)?;
        let clear = self.b.and(active, unset)?;
        // A mask within the EXEC the branch reads (a compare under it)
        // holds no lane that is not running. Any other may hold lanes
        // outside EXEC, or of the wave's lanes elsewhere; a wave running
        // here meets the uniform conditions of getting here.
        let within = self.b.implies(mask, exec_bits)?;
        let here = self.b.exists_lane(active)?;
        let idle = self.b.not(active)?;
        let idle = self.b.and(idle, here)?;
        let outside = self.b.and(mask, idle)?;
        if !within && outside != Bool::FALSE && clear != Bool::FALSE {
            // Lanes not running here can hold the mask's lanes, so the
            // wave can take the path of some lane set with lanes running
            // whose own bit is clear. Each lane going by its own bit is
            // exact only if that path drops those lanes from EXEC before
            // anything runs in them.
            if self.drops_first(block, any, clear)? {
                return Ok((pick(self, mask)?, BranchKind::Lane));
            }
            // A mask merged with data is tested as the register the wave
            // holds: data, a uniform test.
            if self.mixed.contains(&tested.0) {
                self.retry.push(tested.0);
            }
            return Err(StructureError::MaskTestOutside(block));
        }
        let some_set = self.b.exists_lane(set)?;
        let some_clear = self.b.exists_lane(clear)?;
        if self.b.and(some_set, some_clear)? == Bool::FALSE {
            return Ok((pick(self, mask)?, BranchKind::Lane));
        }
        let wave = self.b.atom(Atom::WaveAny(block))?;
        Ok((pick(self, wave)?, BranchKind::WaveAny { mask }))
    }

    /// Whether the successor of `block` the wave takes where some lane of
    /// the tested mask is set (the branch's target if `any`, else its
    /// fall-through) writes EXEC without the lanes `lanes` before
    /// anything reads EXEC there: only scalar ops that do not read it come
    /// first, and the write saves no copy of it.
    fn drops_first(
        &mut self,
        block: BlockId,
        any: bool,
        lanes: Bool,
    ) -> Result<bool, StructureError> {
        let ir = self.ir;
        let b = ir.block(block).ok_or(StructureError::Inconsistent)?;
        let Terminator::Branch {
            taken, not_taken, ..
        } = b.terminator
        else {
            return Ok(false);
        };
        let path = if any { taken } else { not_taken };
        let ops = &ir.block(path).ok_or(StructureError::Inconsistent)?.ops;
        for op in ops {
            let reads = ir.reads(op).iter().any(|u| u.reg.is_exec());
            let Some(lo) = ir.write(op, Reg::EXEC_LO) else {
                let scalar = matches!(op.class, OpClass::Scalar | OpClass::ScalarMemory);
                if reads || !scalar {
                    return Ok(false);
                }
                continue;
            };
            let saves = ir
                .writes(op)
                .iter()
                .any(|w| !w.reg.is_exec() && w.reg != Reg::SCC);
            if saves && reads {
                return Ok(false);
            }
            let key = self.exec_key(lo, ir.write(op, Reg::EXEC_HI));
            let bits = self.mask(key)?.bits;
            return Ok(self.b.and(bits, lanes)? == Bool::FALSE);
        }
        Ok(false)
    }

    /// Checks each loop-mask hypothesis on its back edges; returns the
    /// masks (low dwords) that change.
    fn verify(&mut self) -> Result<Vec<(ValueId, Forced)>, StructureError> {
        let mut changed = Vec::new();
        let mut i = 0;
        // Checking a back edge can evaluate masks at other headers, which
        // add hypotheses; each key is evaluated once, so the list is
        // bounded by the number of phis.
        while i < self.hypotheses.len() {
            let h = &self.hypotheses[i];
            let (block, key, bits) = (h.block, h.key, h.bits);
            let (derived, masks, counter) = (h.derived, h.masks, h.counter);
            i += 1;
            let preds = self
                .ir
                .block(block)
                .ok_or(StructureError::Inconsistent)?
                .preds
                .clone();
            for (k, &p) in preds.iter().enumerate() {
                if self.forward(p, block) {
                    continue;
                }
                let arg = self.phi_arg_key(block, key, k)?;
                let value = self.mask(arg)?;
                if counter {
                    if value.derived {
                        changed.push((key.0, Forced::Mask));
                        break;
                    }
                    continue;
                }
                let cond = self.edge(p, block)?;
                let same = self.b.iff(value.bits, bits)?;
                if !self.b.implies(cond, same)? {
                    let f = if derived || value.derived {
                        let exec = self.ir.value(key.0).map(|v| v.reg) == Some(Reg::EXEC_LO);
                        if !exec && (!masks || value.data()) {
                            self.mixed.insert(key.0);
                        }
                        Forced::Mask
                    } else {
                        Forced::Counter
                    };
                    changed.push((key.0, f));
                    break;
                }
            }
        }
        Ok(changed)
    }

    /// Evaluates every mask a vector op writes, so reads of it as data are
    /// known as ballots even where no branch or EXEC uses it.
    fn evaluate_vector_masks(&mut self) -> Result<(), StructureError> {
        let ir = self.ir;
        for block in ir.blocks() {
            for op in block.ops.iter().filter(|o| o.class.is_vector()) {
                let mut scalar = ir
                    .writes(op)
                    .iter()
                    .filter(|u| u.reg.file() == crate::ir::RegFile::Scalar);
                let Some(lo) = scalar.next() else {
                    continue;
                };
                let hi = scalar.next().map(|u| u.value);
                let key = self.exec_key(lo.value, hi);
                self.mask(key)?;
            }
        }
        Ok(())
    }

    fn derived(&self) -> HashSet<ValueId> {
        self.memo
            .iter()
            .filter(|(_, v)| v.derived)
            .flat_map(|(k, _)| [k.0, k.1])
            .collect()
    }

    /// Evaluates the scalar phis of divergent joins that merge masks, so
    /// they are checked as masks rather than refused as scalars.
    fn evaluate_join_masks(&mut self, derived: &HashSet<ValueId>) -> Result<(), StructureError> {
        let ir = self.ir;
        for (b, block) in ir.blocks().iter().enumerate() {
            if !self.divergent[b] {
                continue;
            }
            for phi in &block.phis {
                let merges_mask =
                    phi.reg.is_exec() || ir.args(phi).iter().any(|a| derived.contains(&a.value));
                if phi.reg.file() != crate::ir::RegFile::Scalar || !merges_mask {
                    continue;
                }
                if let Some(key) = self.join_key(block_id(b), block, phi) {
                    self.mask(key)?;
                }
            }
        }
        Ok(())
    }

    /// The mask a scalar phi of a join is a dword of, if some edge brings
    /// a mask in that pair: in wave64 its other dword is a phi of the same
    /// block, or, where the edges agree on it, the value one of them pairs
    /// with the phi's argument.
    fn join_key(
        &self,
        j: BlockId,
        block: &crate::ir::IrBlock,
        phi: &crate::ir::Phi,
    ) -> Option<Key> {
        let ir = self.ir;
        if !self.wave64 {
            let derived = ir.args(phi).iter().any(|a| {
                self.memo
                    .get(&(a.value, a.value))
                    .is_some_and(|m| m.derived)
            });
            return (phi.reg.is_exec() || derived).then_some((phi.value, phi.value));
        }
        let low = phi.reg.index().is_multiple_of(2);
        let other = if low {
            phi.reg.next()?
        } else {
            Reg::from_index(phi.reg.index().checked_sub(1)?)?
        };
        let order = |a: ValueId, b: ValueId| if low { (a, b) } else { (b, a) };
        let derived = |k: &Key| self.memo.get(k).is_some_and(|m| m.derived);
        if let Some(p) = block.phis.iter().find(|p| p.reg == other) {
            let pairs = ir.args(phi).iter().zip(ir.args(p));
            let paired = phi.reg.is_exec()
                || pairs
                    .into_iter()
                    .any(|(a, b)| derived(&order(a.value, b.value)));
            return paired.then_some(order(phi.value, p.value));
        }
        // Without a phi of its own the other dword holds one value on every
        // edge: one defined where it reaches the join from every side.
        let mine = |k: &Key| if low { k.0 } else { k.1 };
        let theirs = |k: &Key| if low { k.1 } else { k.0 };
        let reaches = |v: ValueId| match ir.value(v).map(|i| i.def) {
            Some(crate::ir::Def::Entry) => true,
            Some(crate::ir::Def::Op(at)) => at.block != j && self.cfg.dominates(at.block, j),
            Some(crate::ir::Def::Phi { block, .. }) => block != j && self.cfg.dominates(block, j),
            None => false,
        };
        ir.args(phi).iter().find_map(|a| {
            let k = self
                .memo
                .keys()
                .filter(|k| mine(k) == a.value && derived(k) && reaches(theirs(k)))
                .min()?;
            Some(order(phi.value, theirs(k)))
        })
    }

    /// The structured form, with the masks joins take from the wave
    /// (`wave`); `stale` gets the masks joined where lanes that took
    /// different paths meet, for a refusal to name.
    fn finish(
        mut self,
        rounds: usize,
        wave: &[JoinCopy],
        stale: &mut Vec<(BlockId, Key, Bool)>,
    ) -> Result<Structured, StructureError> {
        self.evaluate_vector_masks()?;
        let first = self.derived();
        self.evaluate_join_masks(&first)?;
        let derived = self.derived();
        let loops = loops::find(self.cfg, self.ir)?;
        let loops = self.mark_divergent_loops(loops)?;
        stale.clone_from(&self.stale_masks);
        let waterfalls = loops::waterfalls(self.program, self.ir, &loops);
        let (mut loop_exits, join_copies) =
            self.check_stale(&derived, (&loops, &waterfalls), wave)?;
        loop_exits.sort_unstable_by_key(|e| (e.header, e.value));
        let lane_ops = lanes::find(self.program, self.ir, &derived)?;
        let blocks = self.lane_blocks()?;
        let mut discards = Vec::new();
        let mut kills: Vec<OpRef> = self.kills.iter().copied().collect();
        kills.sort_unstable();
        for at in kills {
            if let Some(lanes) = self.kill_lanes(at)? {
                discards.push(Discard { at, lanes });
            }
        }
        let mut masks: Vec<(ValueId, ValueId, Bool)> = self
            .memo
            .iter()
            .filter(|(_, v)| v.derived)
            .map(|(k, v)| (k.0, k.1, v.bits))
            .collect();
        masks.sort_unstable_by_key(|m| (m.0, m.1));
        masks.dedup_by_key(|m| m.0);
        Ok(Structured {
            bools: self.b,
            blocks,
            masks,
            lane_ops,
            loops,
            waterfalls,
            discards,
            loop_exits,
            join_copies,
            rounds,
        })
    }

    /// A loop is left at different iterations when a wave can have lanes
    /// that take an exit edge and lanes that stay
    /// ([`Analysis::leave_together`]): a branch on the lane's own bit, or an
    /// exit from a block only some of the loop's lanes reach. A branch that
    /// every lane of a wave decides alike, on lane conditions, is left
    /// together.
    fn mark_divergent_loops(
        &mut self,
        mut list: Vec<super::LoopInfo>,
    ) -> Result<Vec<super::LoopInfo>, StructureError> {
        for l in &mut list {
            let head = self.reach[l.header.index()];
            for &x in &l.blocks {
                let succs = self
                    .cfg
                    .block(x)
                    .map(|c| c.succs.clone())
                    .unwrap_or_default();
                for s in succs {
                    if l.blocks.binary_search(&s).is_err() && !self.leave_together(head, x, s)? {
                        l.divergent_exit = true;
                    }
                }
            }
        }
        Ok(list)
    }

    /// Whether the lanes of a wave in a loop whose header holds `head`
    /// take its exit edge `x -> s` all at once or not at all: no wave has
    /// a lane that takes it and a lane in the loop that does not. While
    /// that holds of every exit, every lane that enters the loop is in each
    /// iteration, and the lane conditions hold of any one iteration's
    /// values.
    fn leave_together(
        &mut self,
        head: Bool,
        x: BlockId,
        s: BlockId,
    ) -> Result<bool, StructureError> {
        let leave = self.edge(x, s)?;
        let stay = self.b.not(leave)?;
        let stay = self.b.and(head, stay)?;
        let some_leave = self.b.exists_lane(leave)?;
        let some_stay = self.b.exists_lane(stay)?;
        Ok(self.b.and(some_leave, some_stay)? == Bool::FALSE)
    }

    fn lane_blocks(&self) -> Result<Vec<LaneBlock>, StructureError> {
        let mut out = Vec::with_capacity(self.ir.blocks().len());
        for (b, block) in self.ir.blocks().iter().enumerate() {
            let exit = match (block.terminator, self.when[b]) {
                (Terminator::Goto(t), _) => LaneExit::Goto(t),
                (Terminator::Stop, _) => LaneExit::Stop,
                (
                    Terminator::Branch {
                        taken, not_taken, ..
                    },
                    Some((when, kind)),
                ) => LaneExit::Branch {
                    when,
                    kind,
                    taken,
                    not_taken,
                },
                (Terminator::Branch { .. }, None) if !block.reachable => LaneExit::Stop,
                (Terminator::Branch { .. }, None) => return Err(StructureError::Inconsistent),
            };
            out.push(LaneBlock {
                reach: self.reach[b],
                exit,
                guards: self.guards[b].clone(),
            });
        }
        Ok(out)
    }
}
