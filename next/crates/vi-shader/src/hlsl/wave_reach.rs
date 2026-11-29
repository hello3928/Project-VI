//! Which console waves of a group run a block, where its lanes reach it
//! on a lane condition: for an op the console runs once per wave (a
//! barrier) wherever one of the wave's lanes is at it.
//!
//! A block's reach is a lane condition ([`Bool`]). Where every atom of it
//! that differs between lanes is an equality of a value with a constant,
//! or a compare of two operands ([`super::lane_test`]), and each value is
//! a function of the lane's place in the group alone (its thread id, or
//! the lane index and the wave index: `v_mbcnt` of all lanes, the mesh
//! program's s3, and integer arithmetic on them and on constants), the
//! value is evaluated for every lane of every console wave. Each wave then
//! runs the block where some lane's reach holds with those atoms fixed: a
//! condition over the atoms the same in every lane ([`of`]), which every
//! thread of the wave can decide alike. One compare per reach may test a
//! scalar the program computes against the lanes' values; the wave then
//! has a lane there where the scalar passes the test for some lane's value
//! ([`super::lane_test::LaneTest`]), decided at run time.
//!
//! Relies on the structuring stage's reach and guards: a vector op is
//! evaluated only where every lane that reaches its block runs it. Does
//! not evaluate phis, memory or anything else.

use std::collections::{HashMap, HashSet};

use super::emit::{Cx, op_reg};
use super::lane_test::{self, InLane, LaneAtom, LaneTest};
use super::{Refusal, Stage, lanes};
use crate::cfg::BlockId;
use crate::container::StageIo;
use crate::ir::{Def, OpRef, Reg, ValueId};
use crate::isa::{Fields, Operand, ValuMods};
use crate::structure::{Atom, Bool};

/// Values one evaluation may follow.
const MAX_STEPS: usize = 64;
/// Atoms that differ between lanes one reach may have.
const MAX_LANE_ATOMS: usize = 8;
/// Nodes of one reach walked to find its atoms.
const MAX_WALK: usize = 1 << 16;

/// One term of a wave's condition: a condition over atoms the same in
/// every lane, and where set a test of a scalar some lane of the wave must
/// pass ([`LaneTest`]).
pub(super) type Term = (Bool, Option<LaneTest>);

/// Per console wave of the group, the terms (any of which holds) under
/// which the wave has a lane at block `b`; `None` where it cannot be told.
pub(super) fn of(cx: &mut Cx<'_>, b: BlockId) -> Result<Option<Vec<Vec<Term>>>, Refusal> {
    let Some(reach) = cx.p.structured.blocks().get(b.index()).map(|l| l.reach) else {
        return Ok(None);
    };
    let Some(atoms) = lane_atoms(cx, reach, b) else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for w in 0..lanes::console_waves(cx) {
        let Some(groups) = lane_groups(cx, &atoms, w) else {
            return Ok(None);
        };
        let mut terms = Vec::new();
        for (known, tests) in groups {
            wave_terms(cx, reach, &atoms, (&known, &tests), &mut terms)?;
        }
        out.push(terms);
    }
    Ok(Some(out))
}

/// The lanes of wave `w` grouped by what they know of `atoms`: per group
/// the known atoms (`None` for the one tested at run time) and the tests
/// its lanes make. `None` where a lane cannot tell, or more than one atom
/// needs a run-time test.
#[allow(
    clippy::type_complexity,
    reason = "a group's key and its lanes' tests, spelled where they are built"
)]
fn lane_groups(
    cx: &Cx<'_>,
    atoms: &[LaneAtom],
    w: u32,
) -> Option<Vec<(Vec<Option<bool>>, Vec<InLane>)>> {
    let width: u32 = if cx.wave64 { 64 } else { 32 };
    let threads = group_threads(cx);
    let mut groups: Vec<(Vec<Option<bool>>, Vec<InLane>)> = Vec::new();
    for l in (0..width).take_while(|l| w * width + l < threads) {
        let mut key = Vec::with_capacity(atoms.len());
        let mut test = None;
        for a in atoms {
            match lane_test::in_lane(cx, a, w, l)? {
                InLane::Known(k) => key.push(Some(k)),
                t @ InLane::Test { .. } => {
                    key.push(None);
                    test = Some(t);
                }
            }
        }
        if key.iter().filter(|k| k.is_none()).count() > 1 {
            return None;
        }
        match groups.iter_mut().find(|g| g.0 == key) {
            Some(g) => g.1.extend(test),
            None => groups.push((key, test.into_iter().collect())),
        }
    }
    Some(groups)
}

/// The terms of one group of lanes: the reach with the atoms they know
/// fixed and, for the atom they test, each outcome some lane may have.
fn wave_terms(
    cx: &mut Cx<'_>,
    reach: Bool,
    atoms: &[LaneAtom],
    (known, tests): (&[Option<bool>], &[InLane]),
    out: &mut Vec<Term>,
) -> Result<(), Refusal> {
    let too = |_| Refusal::Flow("a lane condition too large");
    let mut at = reach;
    let mut tested = None;
    for (a, k) in atoms.iter().zip(known) {
        let x = cx.bools.atom(a.atom).map_err(too)?;
        match k {
            Some(true) => at = cx.bools.and(at, x).map_err(too)?,
            Some(false) => {
                let nx = cx.bools.not(x).map_err(too)?;
                at = cx.bools.and(at, nx).map_err(too)?;
            }
            None => tested = Some(x),
        }
    }
    let (Some(x), Some(&first)) = (tested, tests.first()) else {
        let c = cx
            .bools
            .exists_atoms(at, &|a| atoms.iter().any(|x| x.atom == *a))
            .map_err(too)?;
        if c != Bool::FALSE && !out.contains(&(c, None)) {
            out.push((c, None));
        }
        return Ok(());
    };
    let mut values: Vec<u32> = tests
        .iter()
        .filter_map(|t| match t {
            InLane::Test { value, .. } => Some(*value),
            InLane::Known(_) => None,
        })
        .collect();
    values.sort_unstable();
    values.dedup();
    for want in [true, false] {
        let lit = if want {
            x
        } else {
            cx.bools.not(x).map_err(too)?
        };
        let with = cx.bools.and(at, lit).map_err(too)?;
        let c = cx
            .bools
            .exists_atoms(with, &|a| atoms.iter().any(|x| x.atom == *a))
            .map_err(too)?;
        if c != Bool::FALSE {
            out.push((c, LaneTest::new(first, values.clone(), want)));
        }
    }
    Ok(())
}

/// `c` as a thread at the end of block `b` can decide it. Where `c` tests
/// a value not defined there (a lane that did not come by its block holds
/// no copy) only through the exclusions every lane knows (a scalar equals
/// at most one of the constants it is compared with, which the entry's
/// reach carries), any value the thread holds satisfies them: `c` with
/// that value's atoms quantified away is the same condition. `None` where
/// `c` tests such a value otherwise.
pub(super) fn decidable_at(cx: &mut Cx<'_>, c: Bool, b: BlockId) -> Result<Option<Bool>, Refusal> {
    let too = |_| Refusal::Flow("a lane condition too large");
    let Some(missing) = undefined_atoms(cx, c, b) else {
        return Ok(None);
    };
    if missing.is_empty() {
        return Ok(Some(c));
    }
    let values: HashSet<ValueId> = missing.iter().map(|m| m.0).collect();
    let quantified = cx
        .bools
        .exists_atoms(
            c,
            &|a| matches!(a, Atom::Equal { value, .. } if values.contains(value)),
        )
        .map_err(too)?;
    let known = exclusions(cx, &missing)?;
    let back = cx.bools.and(quantified, known).map_err(too)?;
    Ok((back == c).then_some(quantified))
}

/// The atoms `c` tests that a thread at the end of block `b` cannot
/// decide, each an equality of a value with a constant; `None` where one
/// is not.
fn undefined_atoms(cx: &Cx<'_>, c: Bool, b: BlockId) -> Option<Vec<(ValueId, Atom)>> {
    let mut missing: Vec<(ValueId, Atom)> = Vec::new();
    let mut stack = vec![c];
    let mut seen = HashSet::new();
    for _ in 0..MAX_WALK {
        let Some(n) = stack.pop() else {
            return Some(missing);
        };
        let Some(node) = cx.bools.node(n) else {
            continue;
        };
        if !seen.insert(n) {
            continue;
        }
        stack.push(node.lo);
        stack.push(node.hi);
        let atom = *cx.bools.atoms().get(usize::try_from(node.var).ok()?)?;
        if lanes::atom_defined(cx, &atom, b) || missing.iter().any(|m| m.1 == atom) {
            continue;
        }
        let Atom::Equal { value, .. } = atom else {
            return None;
        };
        missing.push((value, atom));
    }
    None
}

/// That each value of `atoms` equals at most one of its constants there.
fn exclusions(cx: &mut Cx<'_>, atoms: &[(ValueId, Atom)]) -> Result<Bool, Refusal> {
    let too = |_| Refusal::Flow("a lane condition too large");
    let mut known = Bool::TRUE;
    for (i, &(v, a)) in atoms.iter().enumerate() {
        for &(w, other) in atoms.get(i + 1..).unwrap_or(&[]) {
            if v != w {
                continue;
            }
            let x = cx.bools.atom(a).map_err(too)?;
            let y = cx.bools.atom(other).map_err(too)?;
            let both = cx.bools.and(x, y).map_err(too)?;
            let neither = cx.bools.not(both).map_err(too)?;
            known = cx.bools.and(known, neither).map_err(too)?;
        }
    }
    Ok(known)
}

/// Threads in the group.
fn group_threads(cx: &Cx<'_>) -> u32 {
    match &cx.p.native.io {
        StageIo::Cs(c) => c.threads.iter().product(),
        StageIo::Ms(m) => m.threads,
        _ => 0,
    }
}

/// The atoms of `reach` that differ between lanes, as lane atoms
/// ([`lane_test::classify`]); `None` where one is not, or there are too
/// many.
fn lane_atoms(cx: &Cx<'_>, reach: Bool, b: BlockId) -> Option<Vec<LaneAtom>> {
    let mut out: Vec<LaneAtom> = Vec::new();
    let mut stack = vec![reach];
    let mut seen = HashSet::new();
    for _ in 0..MAX_WALK {
        let Some(n) = stack.pop() else {
            return Some(out);
        };
        let Some(node) = cx.bools.node(n) else {
            continue;
        };
        if !seen.insert(n) {
            continue;
        }
        stack.push(node.lo);
        stack.push(node.hi);
        let atom = *cx.bools.atoms().get(usize::try_from(node.var).ok()?)?;
        if atom.is_uniform()
            || lane_test::wave_alike(cx, atom)
            || out.iter().any(|a| a.atom == atom)
        {
            continue;
        }
        if out.len() >= MAX_LANE_ATOMS {
            return None;
        }
        out.push(lane_test::classify(cx, atom, b)?);
    }
    None
}

/// Whether `v` is defined on entry or in a block dominating `b`.
pub(super) fn dominates_def(cx: &Cx<'_>, v: ValueId, b: BlockId) -> bool {
    match cx.p.ir.value(v).map(|i| i.def) {
        Some(Def::Entry) => true,
        Some(Def::Op(at)) => cx.p.cfg.dominates(at.block, b),
        _ => false,
    }
}

/// `v` in lane `l` of console wave `w`, where it is a function of the
/// lane's place alone.
pub(super) fn lane_value(cx: &Cx<'_>, v: ValueId, w: u32, l: u32) -> Option<u32> {
    let mut known: HashMap<ValueId, u32> = HashMap::new();
    let mut stack = vec![v];
    for _ in 0..MAX_STEPS {
        let Some(&top) = stack.last() else {
            break;
        };
        if known.contains_key(&top) {
            stack.pop();
            continue;
        }
        let (name, inputs) = step(cx, top, w, l)?;
        let missing: Vec<ValueId> = inputs
            .iter()
            .filter_map(|i| match i {
                Err(x) if !known.contains_key(x) => Some(*x),
                _ => None,
            })
            .collect();
        if missing.is_empty() {
            let vals: Vec<u32> = inputs
                .iter()
                .map(|i| match i {
                    Ok(c) => *c,
                    Err(x) => known.get(x).copied().unwrap_or(0),
                })
                .collect();
            known.insert(top, apply(name, &vals, l)?);
            stack.pop();
        } else {
            stack.extend(missing);
        }
    }
    known.get(&v).copied()
}

/// What defines `v`: an op [`apply`] computes and its sources (constants,
/// or values to evaluate first), or an entry value, as a `mov`.
fn step(
    cx: &Cx<'_>,
    v: ValueId,
    w: u32,
    l: u32,
) -> Option<(&'static str, Vec<Result<u32, ValueId>>)> {
    let ir = cx.p.ir;
    let info = ir.value(v)?;
    let at = match info.def {
        Def::Entry => return entry(cx, info.reg, w, l).map(|x| ("s_mov_b32", vec![Ok(x)])),
        Def::Op(at) => at,
        Def::Phi { .. } => return None,
    };
    let op = ir.op(at)?;
    let inst =
        cx.p.program
            .instructions()
            .get(usize::try_from(op.inst).ok()?)?;
    let srcs: Vec<Operand> = match inst.fields {
        Fields::Salu(x) => x.src.iter().flatten().copied().collect(),
        Fields::Valu(x) if x.ext.is_none() && x.mods == ValuMods::default() => {
            if !runs_everywhere(cx, at) || ir.writes(op).len() != 1 {
                return None;
            }
            x.src.iter().flatten().copied().collect()
        }
        _ => return None,
    };
    let inputs = srcs
        .iter()
        .map(|o| match *o {
            Operand::Literal(c) => Some(Ok(c)),
            Operand::Int(n) => Some(Ok(i32::from(n).cast_unsigned())),
            o => op_reg(o, 0).and_then(|r| ir.read(op, r)).map(Err),
        })
        .collect::<Option<Vec<_>>>()?;
    Some((inst.name(), inputs))
}

/// Whether every lane that reaches the op's block runs it.
fn runs_everywhere(cx: &Cx<'_>, at: OpRef) -> bool {
    let i = usize::try_from(at.op).unwrap_or(usize::MAX);
    cx.p.structured
        .blocks()
        .get(at.block.index())
        .and_then(|b| b.guards.get(i))
        .is_some_and(Option::is_none)
}

/// A register's value on entry, where it is a function of the lane's
/// place: the mesh program's s3 (the wave index in bits 24-27), a
/// one-dimensional compute group's thread id.
fn entry(cx: &Cx<'_>, reg: Reg, w: u32, l: u32) -> Option<u32> {
    let width = if cx.wave64 { 64 } else { 32 };
    match (&cx.p.native.io, cx.stage) {
        (StageIo::Ms(_), Stage::Mesh) if Some(reg) == Reg::sgpr(3) => Some(w << 24),
        (StageIo::Cs(c), Stage::Compute)
            if reg == Reg::vgpr(0) && c.threads[1] == 1 && c.threads[2] == 1 =>
        {
            Some(w * width + l)
        }
        _ => None,
    }
}

/// The ops [`lane_value`] evaluates, in lane `lane`.
fn apply(name: &str, srcs: &[u32], lane: u32) -> Option<u32> {
    let a = *srcs.first()?;
    let b = srcs.get(1).copied().unwrap_or(0);
    let c = srcs.get(2).copied().unwrap_or(0);
    let below = |mask: u32, n: u32| {
        (mask & (1u32.checked_shl(n).unwrap_or(0).wrapping_sub(1))).count_ones()
    };
    Some(match name {
        "s_mov_b32" | "v_mov_b32" | "s_movk_i32" => a,
        "s_and_b32" | "v_and_b32" => a & b,
        "s_or_b32" | "v_or_b32" => a | b,
        "s_xor_b32" | "v_xor_b32" => a ^ b,
        "s_lshl_b32" => a << (b & 31),
        "s_lshr_b32" => a >> (b & 31),
        "v_lshlrev_b32" => b << (a & 31),
        "v_lshrrev_b32" => b >> (a & 31),
        "s_add_u32" | "s_add_i32" | "v_add_nc_u32" | "v_add_u32" => a.wrapping_add(b),
        "s_sub_u32" | "s_sub_i32" | "v_sub_nc_u32" => a.wrapping_sub(b),
        "v_subrev_nc_u32" => b.wrapping_sub(a),
        "s_mul_i32" | "v_mul_lo_u32" => a.wrapping_mul(b),
        "s_bfe_u32" => {
            let width = (b >> 16) & 0x7F;
            let x = a >> (b & 31);
            if width >= 32 {
                x
            } else {
                x & ((1u32 << width) - 1)
            }
        }
        "v_lshl_add_u32" => (a << (b & 31)).wrapping_add(c),
        "v_add_lshl_u32" => a.wrapping_add(b) << (c & 31),
        "v_mbcnt_lo_u32_b32" => below(a, lane.min(32)).wrapping_add(b),
        "v_mbcnt_hi_u32_b32" => below(a, lane.saturating_sub(32)).wrapping_add(b),
        _ => return None,
    })
}
