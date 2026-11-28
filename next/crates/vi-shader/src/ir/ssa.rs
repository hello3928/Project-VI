//! SSA construction: register effects per instruction, liveness, phis at
//! the iterated dominance frontier where the register is live, and
//! renaming by a walk over the dominator tree with an explicit stack.

use super::effects::{self, Effects, Kind};
use super::types::OpType;
use super::{
    BranchOn, Def, Ir, IrBlock, IrError, IrOptions, MAX_USES, MAX_VALUES, Op, OpClass, OpRef, Phi,
    Reg, Span, Terminator, Use, ValueId, ValueInfo,
};
use crate::cfg::{BlockId, Cfg, Exit};
use crate::isa::{Program, WaveSize};

/// A set of registers, one bit per [`Reg::index`].
type RegSet = [u64; Reg::COUNT / 64];

const EMPTY: RegSet = [0; Reg::COUNT / 64];
/// No value yet.
const NONE: u32 = u32::MAX;

fn insert(set: &mut RegSet, r: Reg) {
    set[r.index() / 64] |= 1 << (r.index() % 64);
}

fn contains(set: &RegSet, r: Reg) -> bool {
    set[r.index() / 64] & (1 << (r.index() % 64)) != 0
}

fn members(set: &RegSet) -> impl Iterator<Item = Reg> + '_ {
    set.iter().enumerate().flat_map(|(w, &bits)| {
        (0..64)
            .filter(move |b| bits & (1u64 << b) != 0)
            .filter_map(move |b| Reg::from_index(w * 64 + b))
    })
}

fn block_id(i: usize) -> BlockId {
    BlockId(u32::try_from(i).unwrap_or(u32::MAX))
}

/// An op before renaming: its registers are a range of [`Pending::regs`].
struct PendingOp {
    inst: u32,
    class: OpClass,
    reads: (usize, usize),
    writes: (usize, usize),
}

/// Every block's ops and terminator, with registers but no values yet.
struct Pending {
    regs: Vec<Reg>,
    ops: Vec<Vec<PendingOp>>,
    /// Per block: the branch condition, if it ends in a conditional branch.
    branch: Vec<Option<BranchOn>>,
    /// Per block: registers the terminator reads (a range of `regs`).
    term_reads: Vec<(usize, usize)>,
}

pub(super) fn build(program: &Program, cfg: &Cfg, options: IrOptions) -> Result<Ir, IrError> {
    let n = cfg.blocks().len();
    let mut reachable = vec![false; n];
    for b in cfg.reverse_post_order() {
        reachable[b.index()] = true;
    }
    if cfg.blocks().first().is_some_and(|b| !b.preds.is_empty()) {
        return Err(IrError::EntryLoop);
    }
    let pending = collect(program, cfg, &reachable, options.vgprs)?;
    let preds: Vec<Vec<BlockId>> = cfg
        .blocks()
        .iter()
        .map(|b| {
            b.preds
                .iter()
                .copied()
                .filter(|p| reachable[p.index()])
                .collect()
        })
        .collect();
    let (ue, defs) = local_sets(&pending, n);
    let live_in = liveness(cfg, &reachable, &ue, &defs)?;
    let frontier = frontiers(cfg, &reachable, &preds);
    let phi_regs = place_phis(cfg, &reachable, &defs, &live_in, &frontier);
    let mut r = Renamer::new(n);
    r.create_phis(&phi_regs, &preds)?;
    r.walk(cfg, &reachable, &preds, &pending, program)?;
    r.finish(program.wave(), &reachable, preds, cfg, &pending.branch)
}

/// Each block's ops with their register effects.
fn collect(
    program: &Program,
    cfg: &Cfg,
    reachable: &[bool],
    vgprs: u16,
) -> Result<Pending, IrError> {
    let wave = program.wave();
    let mut p = Pending {
        regs: Vec::new(),
        ops: Vec::with_capacity(cfg.blocks().len()),
        branch: vec![None; cfg.blocks().len()],
        term_reads: vec![(0, 0); cfg.blocks().len()],
    };
    let mut fx = Effects::default();
    for (b, block) in cfg.blocks().iter().enumerate() {
        let mut ops = Vec::new();
        if reachable[b] {
            for i in block.start..block.end {
                let inst = program.instructions().get(i).ok_or(IrError::Inconsistent)?;
                match effects::effects(inst, wave, vgprs, &mut fx)? {
                    Kind::Drop => {}
                    Kind::Branch(on) => p.branch[b] = Some(on),
                    Kind::Op(class) => {
                        let reads = push(&mut p.regs, &fx.reads);
                        let writes = push(&mut p.regs, &fx.writes);
                        let inst = u32::try_from(i).map_err(|_| IrError::TooLarge)?;
                        ops.push(PendingOp {
                            inst,
                            class,
                            reads,
                            writes,
                        });
                    }
                }
            }
            if let Some(on) = p.branch[b] {
                let regs = branch_reads(on, wave);
                p.term_reads[b] = push(&mut p.regs, &regs);
            }
        }
        p.ops.push(ops);
    }
    if p.regs.len() > MAX_USES {
        return Err(IrError::TooLarge);
    }
    Ok(p)
}

fn push(regs: &mut Vec<Reg>, list: &[Reg]) -> (usize, usize) {
    let start = regs.len();
    regs.extend_from_slice(list);
    (start, list.len())
}

/// What a branch reads: its condition (two slots, the low dword twice in
/// wave32 or for SCC), then EXEC (two slots likewise).
fn branch_reads(on: BranchOn, wave: WaveSize) -> Vec<Reg> {
    let pair = |lo: Reg| match (wave, lo.next()) {
        (WaveSize::Wave64, Some(hi)) => [lo, hi],
        _ => [lo, lo],
    };
    let cond = match on {
        BranchOn::Scc0 | BranchOn::Scc1 => [Reg::SCC, Reg::SCC],
        BranchOn::Vccz | BranchOn::Vccnz => pair(Reg::VCC_LO),
        BranchOn::Execz | BranchOn::Execnz => pair(Reg::EXEC_LO),
    };
    let exec = pair(Reg::EXEC_LO);
    vec![cond[0], cond[1], exec[0], exec[1]]
}

/// Per block: registers read before written (upward exposed), and written.
fn local_sets(p: &Pending, n: usize) -> (Vec<RegSet>, Vec<RegSet>) {
    let mut ue = vec![EMPTY; n];
    let mut defs = vec![EMPTY; n];
    for b in 0..n {
        let (u, d) = (&mut ue[b], &mut defs[b]);
        for op in &p.ops[b] {
            for &r in &p.regs[op.reads.0..op.reads.0 + op.reads.1] {
                if !contains(d, r) {
                    insert(u, r);
                }
            }
            for &r in &p.regs[op.writes.0..op.writes.0 + op.writes.1] {
                // A vector write keeps the old value in lanes outside EXEC.
                if op.class.is_vector() && r.file() == super::RegFile::Vector && !contains(d, r) {
                    insert(u, r);
                }
                insert(d, r);
            }
        }
        let (start, len) = p.term_reads[b];
        for &r in &p.regs[start..start + len] {
            if !contains(d, r) {
                insert(u, r);
            }
        }
    }
    (ue, defs)
}

/// Registers live into each block, by backward iteration to a fixed point.
fn liveness(
    cfg: &Cfg,
    reachable: &[bool],
    ue: &[RegSet],
    defs: &[RegSet],
) -> Result<Vec<RegSet>, IrError> {
    let n = cfg.blocks().len();
    let mut live_in = ue.to_vec();
    // Each pass in post-order settles at least one more level of loop
    // nesting; there are fewer levels than blocks.
    for _ in 0..n + 2 {
        let mut changed = false;
        for &b in cfg.reverse_post_order().iter().rev() {
            let mut out = EMPTY;
            for s in &cfg.blocks()[b.index()].succs {
                if reachable[s.index()] {
                    for (o, i) in out.iter_mut().zip(&live_in[s.index()]) {
                        *o |= i;
                    }
                }
            }
            let mut new = ue[b.index()];
            for ((x, o), d) in new.iter_mut().zip(&out).zip(&defs[b.index()]) {
                *x |= o & !d;
            }
            if new != live_in[b.index()] {
                live_in[b.index()] = new;
                changed = true;
            }
        }
        if !changed {
            return Ok(live_in);
        }
    }
    Err(IrError::NoConvergence)
}

/// Dominance frontiers (Cooper, Harvey and Kennedy).
fn frontiers(cfg: &Cfg, reachable: &[bool], preds: &[Vec<BlockId>]) -> Vec<Vec<BlockId>> {
    let n = cfg.blocks().len();
    let mut df: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for b in (0..n).filter(|&b| reachable[b] && preds[b].len() >= 2) {
        let Some(idom) = cfg.idom(block_id(b)) else {
            continue;
        };
        for &p in &preds[b] {
            let mut runner = p;
            // The dominator chain has at most one step per block.
            for _ in 0..n {
                if runner == idom {
                    break;
                }
                let list = &mut df[runner.index()];
                if !list.contains(&block_id(b)) {
                    list.push(block_id(b));
                }
                match cfg.idom(runner) {
                    Some(up) if up != runner => runner = up,
                    _ => break,
                }
            }
        }
    }
    df
}

/// Per block, the registers that get a phi: the iterated dominance
/// frontier of each register's definitions, where it is live.
fn place_phis(
    cfg: &Cfg,
    reachable: &[bool],
    defs: &[RegSet],
    live_in: &[RegSet],
    frontier: &[Vec<BlockId>],
) -> Vec<Vec<Reg>> {
    let n = cfg.blocks().len();
    let mut def_blocks: Vec<Vec<usize>> = vec![Vec::new(); Reg::COUNT];
    for (b, set) in defs.iter().enumerate().filter(|(b, _)| reachable[*b]) {
        for r in members(set) {
            def_blocks[r.index()].push(b);
        }
    }
    let mut phis: Vec<Vec<Reg>> = vec![Vec::new(); n];
    // Stamps instead of clearing: the register's index plus one.
    let mut has_phi = vec![0usize; n];
    let mut queued = vec![0usize; n];
    let mut work: Vec<usize> = Vec::with_capacity(n);
    for (ri, blocks) in def_blocks.iter().enumerate() {
        let Some(reg) = Reg::from_index(ri) else {
            continue;
        };
        let stamp = ri + 1;
        work.clear();
        for &b in blocks {
            queued[b] = stamp;
            work.push(b);
        }
        // Each block is queued at most once per register.
        while let Some(b) = work.pop() {
            for d in &frontier[b] {
                let d = d.index();
                if has_phi[d] == stamp || !contains(&live_in[d], reg) {
                    continue;
                }
                has_phi[d] = stamp;
                phis[d].push(reg);
                if queued[d] != stamp {
                    queued[d] = stamp;
                    work.push(d);
                }
            }
        }
    }
    phis
}

/// A renamed block: its phis, its ops and its terminator's values.
type RenamedBlock = (Vec<Phi>, Vec<Op>, Option<[ValueId; 4]>);

/// Renaming state.
struct Renamer {
    values: Vec<ValueInfo>,
    uses: Vec<Use>,
    blocks: Vec<RenamedBlock>,
    cur: Vec<u32>,
    entry: Vec<u32>,
    undo: Vec<(usize, u32)>,
}

impl Renamer {
    fn new(n: usize) -> Self {
        Renamer {
            values: Vec::new(),
            uses: Vec::new(),
            blocks: (0..n).map(|_| (Vec::new(), Vec::new(), None)).collect(),
            cur: vec![NONE; Reg::COUNT],
            entry: vec![NONE; Reg::COUNT],
            undo: Vec::new(),
        }
    }

    fn new_value(&mut self, reg: Reg, def: Def) -> Result<ValueId, IrError> {
        if self.values.len() >= MAX_VALUES {
            return Err(IrError::TooLarge);
        }
        let id = ValueId(u32::try_from(self.values.len()).map_err(|_| IrError::TooLarge)?);
        self.values.push(ValueInfo { reg, def });
        Ok(id)
    }

    fn span(&mut self, list: &[Use]) -> Result<Span, IrError> {
        if self.uses.len() + list.len() > MAX_USES {
            return Err(IrError::TooLarge);
        }
        let start = u32::try_from(self.uses.len()).map_err(|_| IrError::TooLarge)?;
        self.uses.extend_from_slice(list);
        let len = u32::try_from(list.len()).map_err(|_| IrError::TooLarge)?;
        Ok(Span { start, len })
    }

    fn create_phis(&mut self, regs: &[Vec<Reg>], preds: &[Vec<BlockId>]) -> Result<(), IrError> {
        for (b, list) in regs.iter().enumerate() {
            let mut sorted = list.clone();
            sorted.sort_unstable();
            for (i, &reg) in sorted.iter().enumerate() {
                let index = u32::try_from(i).map_err(|_| IrError::TooLarge)?;
                let value = self.new_value(
                    reg,
                    Def::Phi {
                        block: block_id(b),
                        index,
                    },
                )?;
                let blank = Use {
                    reg,
                    value: ValueId(NONE),
                };
                let args = self.span(&vec![blank; preds[b].len()])?;
                self.blocks[b].0.push(Phi { reg, value, args });
            }
        }
        Ok(())
    }

    /// The value `reg` holds now; its entry value if nothing wrote it.
    fn lookup(&mut self, reg: Reg) -> Result<ValueId, IrError> {
        let cur = self.cur[reg.index()];
        if cur != NONE {
            return Ok(ValueId(cur));
        }
        let entry = self.entry[reg.index()];
        if entry != NONE {
            return Ok(ValueId(entry));
        }
        let v = self.new_value(reg, Def::Entry)?;
        self.entry[reg.index()] = v.0;
        Ok(v)
    }

    fn set(&mut self, reg: Reg, v: ValueId) {
        self.undo.push((reg.index(), self.cur[reg.index()]));
        self.cur[reg.index()] = v.0;
    }

    /// Renames every reachable block in dominator-tree pre-order.
    fn walk(
        &mut self,
        cfg: &Cfg,
        reachable: &[bool],
        preds: &[Vec<BlockId>],
        p: &Pending,
        program: &Program,
    ) -> Result<(), IrError> {
        let n = cfg.blocks().len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in (1..n).filter(|&b| reachable[b]) {
            let idom = cfg.idom(block_id(b)).ok_or(IrError::Inconsistent)?;
            children[idom.index()].push(b);
        }
        // (block, undo length on entry); `None` marks a block's exit.
        let mut stack: Vec<(usize, Option<usize>)> = vec![(0, None)];
        // Each block is entered once and left once.
        for _ in 0..=2 * n {
            let Some((b, mark)) = stack.pop() else {
                return Ok(());
            };
            if let Some(len) = mark {
                for (r, old) in self.undo.drain(len..).rev() {
                    self.cur[r] = old;
                }
                continue;
            }
            stack.push((b, Some(self.undo.len())));
            self.block(b, p, program)?;
            self.fill_successor_args(cfg, b, preds, reachable)?;
            stack.extend(children[b].iter().rev().map(|&c| (c, None)));
        }
        Err(IrError::Inconsistent)
    }

    fn block(&mut self, b: usize, p: &Pending, program: &Program) -> Result<(), IrError> {
        let phis: Vec<(Reg, ValueId)> = self.blocks[b].0.iter().map(|x| (x.reg, x.value)).collect();
        for (reg, v) in phis {
            self.set(reg, v);
        }
        let mut list = Vec::new();
        for (index, op) in p.ops[b].iter().enumerate() {
            let at = OpRef {
                block: block_id(b),
                op: u32::try_from(index).map_err(|_| IrError::TooLarge)?,
            };
            let built = self.op(op, at, p, program)?;
            list.push(built);
        }
        self.blocks[b].1 = list;
        let (start, len) = p.term_reads[b];
        if len == 4 {
            let mut t = [ValueId(NONE); 4];
            for (slot, &r) in t.iter_mut().zip(&p.regs[start..start + len]) {
                *slot = self.lookup(r)?;
            }
            self.blocks[b].2 = Some(t);
        }
        Ok(())
    }

    fn op(
        &mut self,
        op: &PendingOp,
        at: OpRef,
        p: &Pending,
        program: &Program,
    ) -> Result<Op, IrError> {
        let regs = |(s, l): (usize, usize)| &p.regs[s..s + l];
        let mut reads = Vec::with_capacity(op.reads.1);
        for &reg in regs(op.reads) {
            reads.push(Use {
                reg,
                value: self.lookup(reg)?,
            });
        }
        let mut keeps = Vec::new();
        if op.class.is_vector() {
            for &reg in regs(op.writes) {
                if reg.file() == super::RegFile::Vector {
                    keeps.push(Use {
                        reg,
                        value: self.lookup(reg)?,
                    });
                }
            }
        }
        let mut writes = Vec::with_capacity(op.writes.1);
        for &reg in regs(op.writes) {
            let value = self.new_value(reg, Def::Op(at))?;
            writes.push(Use { reg, value });
        }
        for w in &writes {
            self.set(w.reg, w.value);
        }
        let inst = program
            .instructions()
            .get(usize::try_from(op.inst).map_err(|_| IrError::Inconsistent)?)
            .ok_or(IrError::Inconsistent)?;
        Ok(Op {
            inst: op.inst,
            class: op.class,
            ty: OpType::of(inst),
            reads: self.span(&reads)?,
            writes: self.span(&writes)?,
            keeps: self.span(&keeps)?,
        })
    }

    fn fill_successor_args(
        &mut self,
        cfg: &Cfg,
        b: usize,
        preds: &[Vec<BlockId>],
        reachable: &[bool],
    ) -> Result<(), IrError> {
        let mut done: Vec<BlockId> = Vec::new();
        for &s in &cfg.blocks()[b].succs {
            if done.contains(&s) || !reachable[s.index()] {
                continue;
            }
            done.push(s);
            let k = preds[s.index()]
                .iter()
                .position(|&q| q == block_id(b))
                .ok_or(IrError::Inconsistent)?;
            let phis: Vec<(Reg, Span)> = self.blocks[s.index()]
                .0
                .iter()
                .map(|x| (x.reg, x.args))
                .collect();
            for (reg, args) in phis {
                let v = self.lookup(reg)?;
                let slot = args.range().nth(k).ok_or(IrError::Inconsistent)?;
                self.uses[slot].value = v;
            }
        }
        Ok(())
    }

    fn finish(
        self,
        wave: WaveSize,
        reachable: &[bool],
        preds: Vec<Vec<BlockId>>,
        cfg: &Cfg,
        branch: &[Option<BranchOn>],
    ) -> Result<Ir, IrError> {
        let mut blocks = Vec::with_capacity(preds.len());
        for (b, ((phis, ops, term), preds)) in self.blocks.into_iter().zip(preds).enumerate() {
            let terminator = terminator(cfg, b, branch[b], term)?;
            blocks.push(IrBlock {
                reachable: reachable[b],
                preds,
                phis,
                ops,
                terminator,
            });
        }
        let mut inputs: Vec<Use> = self
            .entry
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != NONE)
            .filter_map(|(i, &v)| {
                Some(Use {
                    reg: Reg::from_index(i)?,
                    value: ValueId(v),
                })
            })
            .collect();
        inputs.sort_unstable_by_key(|u| u.reg);
        debug_assert!(self.uses.iter().all(|u| u.value.0 != NONE || !reachable[0]));
        Ok(Ir {
            wave,
            blocks,
            values: self.values,
            uses: self.uses,
            inputs,
        })
    }
}

fn terminator(
    cfg: &Cfg,
    b: usize,
    on: Option<BranchOn>,
    term: Option<[ValueId; 4]>,
) -> Result<Terminator, IrError> {
    let block = &cfg.blocks()[b];
    let succ = |i: usize| block.succs.get(i).copied().ok_or(IrError::Inconsistent);
    Ok(match block.exit {
        Exit::Stop => Terminator::Stop,
        Exit::Fall if block.succs.is_empty() => Terminator::Stop,
        Exit::Fall | Exit::Jump => Terminator::Goto(succ(0)?),
        Exit::Branch => match (on, term) {
            // A conditional branch always has a fall-through: decoding
            // follows it, so code continues after the branch.
            (Some(on), Some([c0, c1, e0, e1])) => Terminator::Branch {
                on,
                cond: [c0, c1],
                exec: [e0, e1],
                taken: succ(0)?,
                not_taken: succ(1)?,
            },
            _ => return Err(IrError::Inconsistent),
        },
    })
}
