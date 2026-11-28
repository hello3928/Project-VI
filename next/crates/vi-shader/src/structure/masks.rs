//! The lane bit of each mask value, from its definition: EXEC on entry is
//! every lane; a vector compare is EXEC and the lane's own result; scalar
//! mask operations are bitwise, so each lane computes its bit with the
//! same operation; a phi is the value of the edge the lane came by. Masks
//! are evaluated on demand, by an explicit stack over their definitions.
//!
//! What the definitions mean (GFX10): `s_and_saveexec_b64 d, s` sets
//! `d = exec; exec = s & exec`, and likewise for the other operations
//! (`andn2`: `s & ~exec`, `andn1`: `~s & exec`); `s_andn{1,2}_wrexec` also
//! write the new EXEC to `d`. A compare writes 0 in lanes outside EXEC.

use std::collections::HashSet;

use super::StructureError;
use super::analysis::{Analysis, Forced, Hypothesis, Key, MaskVal};
use super::bools::{Atom, Bool};
use crate::cfg::BlockId;
use crate::ir::{Def, Op, OpRef, Reg, RegFile, ValueId};
use crate::isa::shape::{Shape, ValuDst};
use crate::isa::{Fields, Operand};

/// Steps one mask evaluation may take: a few per value.
const STEPS_PER_VALUE: usize = 4;

/// A two-operand bitwise operation, `a` the first source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bin {
    And,
    Or,
    Xor,
    /// `a & ~b`.
    AndN2,
    /// `a | ~b`.
    OrN2,
    Nand,
    Nor,
    Xnor,
    /// `~a & b`.
    AndN1,
    /// `~a | b`.
    OrN1,
}

/// The stems of scalar mask operations, after `s_`.
const BINS: [(&str, Bin); 10] = [
    ("and", Bin::And),
    ("or", Bin::Or),
    ("xor", Bin::Xor),
    ("andn2", Bin::AndN2),
    ("orn2", Bin::OrN2),
    ("nand", Bin::Nand),
    ("nor", Bin::Nor),
    ("xnor", Bin::Xnor),
    ("andn1", Bin::AndN1),
    ("orn1", Bin::OrN1),
];

/// How a scalar op computes a mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rule {
    Copy,
    Not,
    Wqm,
    Bin(Bin),
    /// `s_cselect`: SCC ? first : second.
    Select,
    /// `s_cmov`: SCC ? source : the old destination.
    Cmov,
    /// `s_*_saveexec`: the destination gets the old EXEC, EXEC the result.
    SaveExec(Bin),
    /// `s_*_wrexec`: both get the result.
    WrExec(Bin),
}

/// A mask operand: a constant, or a register pair's values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Input {
    Const(Bool),
    Mask(Key),
    Unknown,
}

/// What evaluating a mask needs.
enum Step {
    Done(MaskVal),
    Need(Vec<Key>),
}

/// The mask rule of a scalar opcode, for a mask of `wave64` width.
/// Whether a scalar opcode is a lane-mask operation for this wave size.
pub(super) fn is_mask_op(name: &str, wave64: bool) -> bool {
    rule_of(name, wave64).is_some()
}

fn rule_of(name: &str, wave64: bool) -> Option<Rule> {
    let width = if wave64 { "_b64" } else { "_b32" };
    let body = name.strip_prefix("s_")?.strip_suffix(width)?;
    let bin = |stem: &str| BINS.iter().find(|(s, _)| *s == stem).map(|(_, b)| *b);
    if let Some(stem) = body.strip_suffix("_saveexec") {
        return bin(stem).map(Rule::SaveExec);
    }
    if let Some(stem) = body.strip_suffix("_wrexec") {
        return bin(stem).map(Rule::WrExec);
    }
    Some(match body {
        "mov" => Rule::Copy,
        "not" => Rule::Not,
        "wqm" => Rule::Wqm,
        "cselect" => Rule::Select,
        "cmov" => Rule::Cmov,
        _ => Rule::Bin(bin(body)?),
    })
}

impl Analysis<'_> {
    /// The lane bit of the mask `key`.
    pub fn mask(&mut self, key: Key) -> Result<MaskVal, StructureError> {
        if let Some(&v) = self.memo.get(&key) {
            return Ok(v);
        }
        let mut stack = vec![key];
        // The keys being evaluated: each waits for the ones above it. A
        // key only pushed (a sibling of the one on top) is not on the path.
        let mut path: HashSet<Key> = HashSet::new();
        let bound = STEPS_PER_VALUE * self.ir.values().len() + 16;
        for _ in 0..bound {
            let Some(&top) = stack.last() else {
                break;
            };
            if self.memo.contains_key(&top) {
                stack.pop();
                path.remove(&top);
                continue;
            }
            path.insert(top);
            match self.step(top)? {
                Step::Done(v) => {
                    self.memo.insert(top, v);
                    stack.pop();
                    path.remove(&top);
                }
                Step::Need(keys) => {
                    for k in keys {
                        if path.contains(&k) {
                            // A cycle through phis: the mask is unknown.
                            let v = self.opaque(k.0)?;
                            self.memo.insert(k, v);
                        } else {
                            stack.push(k);
                        }
                    }
                }
            }
        }
        self.memo
            .get(&key)
            .copied()
            .ok_or(StructureError::TooComplex)
    }

    fn opaque(&mut self, lo: ValueId) -> Result<MaskVal, StructureError> {
        Ok(MaskVal {
            bits: self.b.atom(Atom::Opaque(lo))?,
            derived: false,
        })
    }

    fn reg_of(&self, v: ValueId) -> Option<Reg> {
        self.ir.value(v).map(|i| i.reg)
    }

    fn def_of(&self, v: ValueId) -> Option<Def> {
        self.ir.value(v).map(|i| i.def)
    }

    /// Whether `key`'s dwords are a register pair (or one dword in wave32).
    fn paired(&self, key: Key) -> bool {
        let (Some(lo), Some(hi)) = (self.reg_of(key.0), self.reg_of(key.1)) else {
            return false;
        };
        if self.wave64 {
            lo.next() == Some(hi) && lo.file() == RegFile::Scalar
        } else {
            key.0 == key.1 && lo.file() == RegFile::Scalar
        }
    }

    fn step(&mut self, key: Key) -> Result<Step, StructureError> {
        if !self.paired(key) {
            return Ok(Step::Done(self.opaque(key.0)?));
        }
        match (self.def_of(key.0), self.def_of(key.1)) {
            (Some(Def::Entry), Some(Def::Entry)) => {
                if self.reg_of(key.0) == Some(Reg::EXEC_LO) {
                    Ok(Step::Done(MaskVal {
                        bits: Bool::TRUE,
                        derived: true,
                    }))
                } else {
                    Ok(Step::Done(self.opaque(key.0)?))
                }
            }
            (Some(Def::Op(a)), Some(Def::Op(b))) if a == b => self.op_step(a, key),
            // Dwords merged at different joins: at the later one, the
            // other dword is the same on every edge.
            (Some(Def::Phi { block: x, .. }), Some(Def::Phi { block: y, .. })) if x != y => {
                if self.cfg.dominates(y, x) {
                    self.phi_step(x, key)
                } else if self.cfg.dominates(x, y) {
                    self.phi_step(y, key)
                } else {
                    Ok(Step::Done(self.opaque(key.0)?))
                }
            }
            (Some(Def::Phi { block, .. }), other) | (other, Some(Def::Phi { block, .. })) if !matches!(other, Some(Def::Phi { block: o, .. }) if o != block) => {
                self.phi_step(block, key)
            }
            _ => Ok(Step::Done(self.opaque(key.0)?)),
        }
    }

    fn op_step(&mut self, at: OpRef, key: Key) -> Result<Step, StructureError> {
        let ir = self.ir;
        let op = ir.op(at).ok_or(StructureError::Inconsistent)?;
        let inst = self
            .program
            .instructions()
            .get(usize::try_from(op.inst).unwrap_or(usize::MAX))
            .ok_or(StructureError::Inconsistent)?;
        match inst.fields {
            Fields::Valu(v) => {
                let Shape::Valu(shape) = inst.op.shape else {
                    return Err(StructureError::Inconsistent);
                };
                let mask_dst = matches!(shape.dst, ValuDst::Mask | ValuDst::Exec);
                if !(mask_dst || v.sdst.is_some()) {
                    return Ok(Step::Done(self.opaque(key.0)?));
                }
                self.compare_step(op, key)
            }
            Fields::Salu(s) => match rule_of(inst.name(), self.wave64) {
                // A discard keeps its lanes in the live mask.
                Some(_) if self.kills.contains(&at) => {
                    self.salu_step(op, Rule::Copy, s.dst, s.src, key)
                }
                Some(rule) => self.salu_step(op, rule, s.dst, s.src, key),
                None => Ok(Step::Done(self.opaque(key.0)?)),
            },
            _ => Ok(Step::Done(self.opaque(key.0)?)),
        }
    }

    /// A vector compare or carry: EXEC (before the op) and the lane's result.
    fn compare_step(&mut self, op: &Op, key: Key) -> Result<Step, StructureError> {
        let ir = self.ir;
        let Some(lo) = ir.read(op, Reg::EXEC_LO) else {
            return Ok(Step::Done(self.opaque(key.0)?));
        };
        let exec = self.exec_key(lo, ir.read(op, Reg::EXEC_HI));
        let Some(&e) = self.memo.get(&exec) else {
            return Ok(Step::Need(vec![exec]));
        };
        let uniform = ir
            .reads(op)
            .iter()
            .filter(|u| !u.reg.is_exec())
            .all(|u| u.reg.file() != RegFile::Vector);
        let raw = match self.equality(op) {
            Some(e) => self.equality_bool(e)?,
            None if uniform => self.b.atom(Atom::UniformLane(key.0))?,
            None => self.b.atom(Atom::Lane(key.0))?,
        };
        Ok(Step::Done(MaskVal {
            bits: self.b.and(e.bits, raw)?,
            derived: true,
        }))
    }

    /// The mask a scalar operand holds.
    fn input(&self, op: &Op, operand: Option<Operand>) -> Input {
        let t = Input::Const(Bool::TRUE);
        let f = Input::Const(Bool::FALSE);
        match operand {
            Some(Operand::Int(0) | Operand::Literal(0)) | None => f,
            Some(Operand::Int(-1)) => t,
            Some(Operand::Literal(u32::MAX)) if !self.wave64 => t,
            Some(o @ (Operand::Sgpr(_) | Operand::Named { .. } | Operand::Ttmp(_))) => {
                let Some(r) = o.code().and_then(Reg::scalar_code) else {
                    return f;
                };
                let lo = self.ir.read(op, r);
                let hi = if self.wave64 {
                    r.next().and_then(|h| self.ir.read(op, h))
                } else {
                    lo
                };
                match (lo, hi) {
                    (Some(lo), Some(hi)) => Input::Mask((lo, hi)),
                    _ => Input::Unknown,
                }
            }
            _ => Input::Unknown,
        }
    }

    fn salu_step(
        &mut self,
        op: &Op,
        rule: Rule,
        dst: Option<Operand>,
        src: [Option<Operand>; 2],
        key: Key,
    ) -> Result<Step, StructureError> {
        let ir = self.ir;
        let writes_exec = ir.write(op, Reg::EXEC_LO) == Some(key.0);
        let old_exec = ir
            .read(op, Reg::EXEC_LO)
            .map(|lo| Input::Mask(self.exec_key(lo, ir.read(op, Reg::EXEC_HI))));
        let inputs: Vec<Input> = match rule {
            Rule::SaveExec(_) if !writes_exec => old_exec.into_iter().collect(),
            Rule::SaveExec(_) | Rule::WrExec(_) => {
                vec![self.input(op, src[0]), old_exec.unwrap_or(Input::Unknown)]
            }
            Rule::Cmov => vec![self.input(op, src[0]), self.input(op, dst)],
            Rule::Copy | Rule::Not | Rule::Wqm => vec![self.input(op, src[0])],
            Rule::Bin(_) | Rule::Select => vec![self.input(op, src[0]), self.input(op, src[1])],
        };
        let need: Vec<Key> = inputs
            .iter()
            .filter_map(|i| match i {
                Input::Mask(k) if !self.memo.contains_key(k) => Some(*k),
                _ => None,
            })
            .collect();
        if !need.is_empty() {
            return Ok(Step::Need(need));
        }
        if inputs.contains(&Input::Unknown) {
            return Ok(Step::Done(self.opaque(key.0)?));
        }
        let vals: Vec<MaskVal> = inputs
            .iter()
            .map(|i| match *i {
                Input::Const(bits) => MaskVal {
                    bits,
                    derived: false,
                },
                // Every mask input was evaluated above.
                Input::Mask(k) => self.memo.get(&k).copied().unwrap_or(MaskVal {
                    bits: Bool::FALSE,
                    derived: false,
                }),
                Input::Unknown => MaskVal {
                    bits: Bool::FALSE,
                    derived: false,
                },
            })
            .collect();
        let bits = self.combine(rule, writes_exec, op, &vals, key)?;
        Ok(Step::Done(MaskVal {
            bits,
            derived: vals.iter().any(|v| v.derived),
        }))
    }

    fn combine(
        &mut self,
        rule: Rule,
        writes_exec: bool,
        op: &Op,
        v: &[MaskVal],
        key: Key,
    ) -> Result<Bool, StructureError> {
        let at = |i: usize| v.get(i).map_or(Bool::FALSE, |m| m.bits);
        Ok(match rule {
            Rule::Copy => at(0),
            Rule::SaveExec(_) if !writes_exec => at(0),
            Rule::Not => self.b.not(at(0))?,
            Rule::Wqm => {
                if at(0) == Bool::TRUE || at(0) == Bool::FALSE {
                    at(0)
                } else {
                    let helper = self.b.atom(Atom::Helper(key.0))?;
                    self.b.or(at(0), helper)?
                }
            }
            Rule::Bin(f) | Rule::SaveExec(f) | Rule::WrExec(f) => self.bin(f, at(0), at(1))?,
            Rule::Select | Rule::Cmov => {
                let scc = match self.ir.read(op, Reg::SCC) {
                    Some(s) => self.scc_atom(s)?,
                    None => return Ok(self.opaque(key.0)?.bits),
                };
                self.b.select(scc, at(0), at(1))?
            }
        })
    }

    fn bin(&mut self, f: Bin, a: Bool, b: Bool) -> Result<Bool, StructureError> {
        let b2 = &mut self.b;
        Ok(match f {
            Bin::And => b2.and(a, b)?,
            Bin::Or => b2.or(a, b)?,
            Bin::Xor => b2.xor(a, b)?,
            Bin::AndN2 => {
                let nb = b2.not(b)?;
                b2.and(a, nb)?
            }
            Bin::OrN2 => {
                let nb = b2.not(b)?;
                b2.or(a, nb)?
            }
            Bin::Nand => {
                let x = b2.and(a, b)?;
                b2.not(x)?
            }
            Bin::Nor => {
                let x = b2.or(a, b)?;
                b2.not(x)?
            }
            Bin::Xnor => b2.iff(a, b)?,
            Bin::AndN1 => {
                let na = b2.not(a)?;
                b2.and(na, b)?
            }
            Bin::OrN1 => {
                let na = b2.not(a)?;
                b2.or(na, b)?
            }
        })
    }

    /// An SCC value as a lane condition: a mask test is the same in every
    /// lane of the wave but needs them all, so it is a wave-wide atom.
    pub fn scc_atom(&mut self, scc: ValueId) -> Result<Bool, StructureError> {
        let ir = self.ir;
        if let Some(Def::Op(at)) = self.def_of(scc)
            && let Some(e) = ir.op(at).and_then(|op| self.equality(op))
        {
            return self.equality_bool(e);
        }
        Ok(self.b.atom(Atom::Scc(scc))?)
    }

    /// The key of the phi arguments of `key` at block `j` from its `k`th
    /// predecessor.
    pub fn phi_arg_key(&self, j: BlockId, key: Key, k: usize) -> Result<Key, StructureError> {
        let block = self.ir.block(j).ok_or(StructureError::Inconsistent)?;
        let arg = |v: ValueId| -> Result<ValueId, StructureError> {
            match block.phis.iter().find(|p| p.value == v) {
                Some(p) => self
                    .ir
                    .args(p)
                    .get(k)
                    .map(|u| u.value)
                    .ok_or(StructureError::Inconsistent),
                None => Ok(v),
            }
        };
        Ok((arg(key.0)?, arg(key.1)?))
    }

    /// The value of a phi an earlier round forced ([`Forced`]), if it was.
    fn forced_step(&mut self, j: BlockId, key: Key) -> Result<Option<MaskVal>, StructureError> {
        Ok(Some(match self.forced.get(&key.0) {
            Some(Forced::Mask) => MaskVal {
                bits: self.b.atom(Atom::LoopPhi(key.0))?,
                derived: true,
            },
            Some(Forced::Counter) => {
                let v = self.opaque(key.0)?;
                self.hypotheses.push(Hypothesis {
                    block: j,
                    key,
                    bits: v.bits,
                    derived: false,
                    masks: true,
                    counter: true,
                });
                v
            }
            Some(Forced::Data) => self.opaque(key.0)?,
            None => return Ok(None),
        }))
    }

    fn phi_step(&mut self, j: BlockId, key: Key) -> Result<Step, StructureError> {
        if let Some(v) = self.forced_step(j, key)? {
            return Ok(Step::Done(v));
        }
        let preds = self
            .ir
            .block(j)
            .ok_or(StructureError::Inconsistent)?
            .preds
            .clone();
        let mut args = Vec::new();
        let mut header = false;
        for (k, &p) in preds.iter().enumerate() {
            if self.forward(p, j) {
                args.push((p, self.phi_arg_key(j, key, k)?));
            } else {
                header = true;
            }
        }
        let need: Vec<Key> = args
            .iter()
            .map(|a| a.1)
            .filter(|k| !self.memo.contains_key(k))
            .collect();
        if !need.is_empty() {
            return Ok(Step::Need(need));
        }
        let vals: Vec<(BlockId, MaskVal)> = args
            .iter()
            .filter_map(|&(p, k)| self.memo.get(&k).map(|&v| (p, v)))
            .collect();
        let derived = vals.iter().any(|v| v.1.derived);
        let masks = vals.iter().all(|v| !v.1.data());
        let exec = self.reg_of(key.0) == Some(Reg::EXEC_LO);
        if derived && !masks && !exec {
            // A mask merged with data: lane bits, of the lane's own path,
            // unless a read needs the register as the wave holds it.
            self.mixed.insert(key.0);
        }
        let bits = self.join(j, key, &vals, header)?;
        if header {
            self.hypotheses.push(Hypothesis {
                block: j,
                key,
                bits,
                derived,
                masks,
                counter: false,
            });
        }
        Ok(Step::Done(MaskVal { bits, derived }))
    }

    /// A mask joined at `j` from its forward edges: in a lane that arrives,
    /// the value of the edge it takes; in the others, what the wave holds:
    /// the value of the last edge it runs (or, at a loop header, an atom of
    /// its own, since later iterations change it; EXEC stays clear there).
    /// Where lanes of one wave arrive by different edges, a lane may come by
    /// an edge that skips code its wave ran, and see a mask its wave does
    /// not: those lanes are recorded with the mask ([`super::stale`]),
    /// which proves no read sees the difference.
    fn join(
        &mut self,
        j: BlockId,
        key: Key,
        vals: &[(BlockId, MaskVal)],
        header: bool,
    ) -> Result<Bool, StructureError> {
        let first = vals.first().map_or(Bool::FALSE, |v| v.1.bits);
        if vals.iter().all(|v| v.1.bits == first) {
            return Ok(first);
        }
        let mut edges = Vec::with_capacity(vals.len());
        let mut inside = Bool::FALSE;
        for &(p, v) in vals {
            let c = self.edge(p, j)?;
            let x = self.b.and(c, v.bits)?;
            inside = self.b.or(inside, x)?;
            edges.push((p, c));
        }
        let last = self.last_edges(&edges)?;
        let outside = if header {
            if self.reg_of(key.0) == Some(Reg::EXEC_LO) {
                Bool::FALSE
            } else {
                self.b.atom(Atom::Unseen(key.0))?
            }
        } else {
            let mut w = Bool::FALSE;
            for (&l, v) in last.iter().zip(vals) {
                let x = self.b.and(l, v.1.bits)?;
                w = self.b.or(w, x)?;
            }
            w
        };
        if !header && self.divergent[j.index()] {
            let stale = self.stale_at_join(&edges, &last, &mut |b, i, k| {
                b.xor(vals[i].1.bits, vals[k].1.bits)
            })?;
            if stale != Bool::FALSE {
                self.stale_masks.push((j, key, stale));
            }
        }
        let away = self.b.not(self.reach[j.index()])?;
        let away = self.b.and(away, outside)?;
        Ok(self.b.or(inside, away)?)
    }

    /// The lanes the discard `at` discards: live and in its kill mask.
    pub fn kill_lanes(&mut self, at: OpRef) -> Result<Option<Bool>, StructureError> {
        let ir = self.ir;
        let op = ir.op(at).ok_or(StructureError::Inconsistent)?;
        let inst = self
            .program
            .instructions()
            .get(usize::try_from(op.inst).unwrap_or(usize::MAX))
            .ok_or(StructureError::Inconsistent)?;
        let Fields::Salu(s) = inst.fields else {
            return Ok(None);
        };
        let (Input::Mask(live), Input::Mask(kill)) =
            (self.input(op, s.src[0]), self.input(op, s.src[1]))
        else {
            return Ok(None);
        };
        let live = self.mask(live)?.bits;
        let kill = self.mask(kill)?.bits;
        Ok(Some(self.b.and(live, kill)?))
    }

    /// For an SCC value that tests a mask: the mask's lane bit, whether
    /// SCC set means some lane is set (`true`) or none is (`false`), and
    /// the mask.
    pub fn scc_mask(&mut self, scc: ValueId) -> Result<Option<(Bool, bool, Key)>, StructureError> {
        let Some(Def::Op(at)) = self.def_of(scc) else {
            return Ok(None);
        };
        let ir = self.ir;
        let op = ir.op(at).ok_or(StructureError::Inconsistent)?;
        let inst = self
            .program
            .instructions()
            .get(usize::try_from(op.inst).unwrap_or(usize::MAX))
            .ok_or(StructureError::Inconsistent)?;
        let Fields::Salu(s) = inst.fields else {
            return Ok(None);
        };
        let name = inst.name();
        if let Some(rule) = rule_of(name, self.wave64) {
            let result = match rule {
                Rule::SaveExec(_) | Rule::WrExec(_) => Some(Reg::EXEC_LO),
                Rule::Bin(_) | Rule::Not | Rule::Wqm => {
                    s.dst.and_then(|d| d.code()).and_then(Reg::scalar_code)
                }
                _ => None,
            };
            return self.tested(op, result, true);
        }
        let width = if self.wave64 { "_u64" } else { "_u32" };
        let means_any = if name == format!("s_cmp_lg{width}") {
            true
        } else if name == format!("s_cmp_eq{width}") {
            false
        } else {
            return Ok(None);
        };
        let zero = |o: Option<Operand>| matches!(o, Some(Operand::Int(0) | Operand::Literal(0)));
        let other = match (zero(s.src[0]), zero(s.src[1])) {
            (false, true) => s.src[0],
            (true, false) => s.src[1],
            _ => return Ok(None),
        };
        match self.input(op, other) {
            Input::Mask(k) => {
                let m = self.mask(k)?;
                Ok(m.derived.then_some((m.bits, means_any, k)))
            }
            _ => Ok(None),
        }
    }

    /// The derived mask an op writes to `result` (a pair's low register),
    /// as tested by its SCC.
    fn tested(
        &mut self,
        op: &Op,
        result: Option<Reg>,
        means_any: bool,
    ) -> Result<Option<(Bool, bool, Key)>, StructureError> {
        let Some(r) = result else {
            return Ok(None);
        };
        let ir = self.ir;
        let lo = ir.write(op, r);
        let hi = if self.wave64 {
            r.next().and_then(|h| ir.write(op, h))
        } else {
            lo
        };
        let (Some(lo), Some(hi)) = (lo, hi) else {
            return Ok(None);
        };
        let m = self.mask((lo, hi))?;
        Ok(m.derived.then_some((m.bits, means_any, (lo, hi))))
    }
}
