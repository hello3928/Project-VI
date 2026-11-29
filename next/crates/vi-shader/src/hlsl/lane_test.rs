//! The lane atoms [`super::wave_reach`] can evaluate per lane: an
//! equality of a lane's own value with a constant, and a vector compare
//! (`v_cmp*_{lt,le,gt,ge,eq,ne}_{u32,i32}`) of two operands. Each operand
//! is a constant or a value [`super::wave_reach::lane_value`] evaluates
//! from the lane's place in the group, and the compare is then known per
//! lane; or one of them is a scalar the program computes, and the compare
//! is a test of that scalar against the other side's value in each lane
//! ([`LaneTest`]), decided at run time, the same in every lane of the
//! wave.

use super::emit::{Cx, op_reg};
use super::wave_reach;
use crate::cfg::BlockId;
use crate::ir::{Def, RegFile, ValueId};
use crate::isa::{Fields, Operand, ValuMods};
use crate::structure::Atom;

/// A lane atom and how a lane decides it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LaneAtom {
    /// The atom.
    pub atom: Atom,
    kind: Kind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `value == constant`.
    Equal { value: ValueId, constant: u32 },
    /// `a op b`, `op` an HLSL operator.
    Compare {
        op: &'static str,
        signed: bool,
        a: Side,
        b: Side,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Constant(u32),
    Value(ValueId),
}

/// What a lane makes of a [`LaneAtom`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InLane {
    /// It is known: true or false.
    Known(bool),
    /// It compares the scalar `scalar` (on the left of `op`) with the lane's
    /// value `value`.
    Test {
        scalar: ValueId,
        op: &'static str,
        signed: bool,
        value: u32,
    },
}

/// That some lane of a wave has `scalar op v` come out `want`, for `v`
/// among `values` (the lanes' own values): a test of the scalar alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LaneTest {
    /// The scalar.
    pub scalar: ValueId,
    op: &'static str,
    signed: bool,
    /// The lanes' values, distinct.
    values: Vec<u32>,
    want: bool,
}

impl LaneTest {
    /// The test of `scalar op v` for `values`, wanting `want`.
    pub fn new(test: InLane, values: Vec<u32>, want: bool) -> Option<LaneTest> {
        let InLane::Test {
            scalar, op, signed, ..
        } = test
        else {
            return None;
        };
        Some(LaneTest {
            scalar,
            op,
            signed,
            values,
            want,
        })
    }

    /// The test as an HLSL `bool` expression over the scalar named `s`.
    #[must_use]
    pub fn render(&self, s: &str) -> String {
        let op = if self.want { self.op } else { negate(self.op) };
        let key = |v: &u32| {
            if self.signed {
                i64::from(v.cast_signed())
            } else {
                i64::from(*v)
            }
        };
        let lo = self.values.iter().copied().min_by_key(key);
        let hi = self.values.iter().copied().max_by_key(key);
        let (Some(lo), Some(hi)) = (lo, hi) else {
            return "false".into();
        };
        let (s, c) = if self.signed {
            (
                format!("asint({s})"),
                Box::new(|v: u32| format!("({})", v.cast_signed())) as Box<dyn Fn(u32) -> String>,
            )
        } else {
            (
                s.to_owned(),
                Box::new(|v: u32| format!("{v}u")) as Box<dyn Fn(u32) -> String>,
            )
        };
        // Some lane holds `s op v`: the ordering tests at the value that
        // holds it most easily, equality at any.
        match op {
            "<" | "<=" => format!("({s} {op} {})", c(hi)),
            ">" | ">=" => format!("({s} {op} {})", c(lo)),
            "!=" if self.values.len() > 1 => "true".into(),
            "!=" => format!("({s} != {})", c(lo)),
            _ => {
                let any: Vec<String> = self
                    .values
                    .iter()
                    .map(|&v| format!("{s} == {}", c(v)))
                    .collect();
                format!("({})", any.join(" || "))
            }
        }
    }
}

/// The operator of the negated compare.
fn negate(op: &'static str) -> &'static str {
    match op {
        "<" => ">=",
        "<=" => ">",
        ">" => "<=",
        ">=" => "<",
        "==" => "!=",
        _ => "==",
    }
}

/// The operator with its sides swapped.
fn mirror(op: &'static str) -> &'static str {
    match op {
        "<" => ">",
        "<=" => ">=",
        ">" => "<",
        ">=" => "<=",
        other => other,
    }
}

/// `atom` as a lane atom [`super::wave_reach`] can evaluate, where its
/// values are defined in a block dominating `b`.
pub(super) fn classify(cx: &Cx<'_>, atom: Atom, b: BlockId) -> Option<LaneAtom> {
    let kind = match atom {
        Atom::Equal {
            value, constant, ..
        } => Kind::Equal { value, constant },
        Atom::Lane(v) => compare(cx, v)?,
        _ => return None,
    };
    let values = match kind {
        Kind::Equal { value, .. } => vec![value],
        Kind::Compare { a, b: other, .. } => [a, other]
            .iter()
            .filter_map(|s| match s {
                Side::Value(v) => Some(*v),
                Side::Constant(_) => None,
            })
            .collect(),
    };
    values
        .iter()
        .all(|&v| wave_reach::dominates_def(cx, v, b))
        .then_some(LaneAtom { atom, kind })
}

/// The compare writing mask `v`, where it is one this module reads.
fn compare(cx: &Cx<'_>, v: ValueId) -> Option<Kind> {
    let ir = cx.p.ir;
    let Some(Def::Op(at)) = ir.value(v).map(|i| i.def) else {
        return None;
    };
    let cmp_op = ir.op(at)?;
    let inst =
        cx.p.program
            .instructions()
            .get(usize::try_from(cmp_op.inst).ok()?)?;
    let Fields::Valu(x) = inst.fields else {
        return None;
    };
    if x.ext.is_some() || x.mods != ValuMods::default() {
        return None;
    }
    let name = inst.name();
    let rest = name
        .strip_prefix("v_cmpx_")
        .or_else(|| name.strip_prefix("v_cmp_"))?;
    let (cmp, ty) = rest.split_once('_')?;
    let signed = match ty {
        "u32" => false,
        "i32" => true,
        _ => return None,
    };
    let op = match cmp {
        "lt" => "<",
        "le" => "<=",
        "gt" => ">",
        "ge" => ">=",
        "eq" => "==",
        "ne" => "!=",
        _ => return None,
    };
    let side = |o: Option<Operand>| -> Option<Side> {
        match o? {
            Operand::Literal(c) => Some(Side::Constant(c)),
            Operand::Int(n) => Some(Side::Constant(i32::from(n).cast_unsigned())),
            o => op_reg(o, 0)
                .and_then(|r| ir.read(cmp_op, r))
                .map(Side::Value),
        }
    };
    Some(Kind::Compare {
        op,
        signed,
        a: side(x.src[0])?,
        b: side(x.src[1])?,
    })
}

/// `side` in lane `lane` of wave `wave`: a constant, a value the lane's
/// place gives, or (`Err`) a scalar it does not.
fn side_in_lane(cx: &Cx<'_>, side: Side, wave: u32, lane: u32) -> Option<Result<u32, ValueId>> {
    match side {
        Side::Constant(c) => Some(Ok(c)),
        Side::Value(v) => {
            if let Some(known) = wave_reach::lane_value(cx, v, wave, lane) {
                return Some(Ok(known));
            }
            let scalar =
                cx.p.ir
                    .value(v)
                    .is_some_and(|i| i.reg.file() == RegFile::Scalar);
            (scalar || wave_uniform(cx, v)).then_some(Err(v))
        }
    }
}

/// Whether `v` is the same in every lane of the console wave.
fn wave_uniform(cx: &Cx<'_>, v: ValueId) -> bool {
    cx.uniform.get(v.index()) == Some(&true)
}

/// Whether `atom` is a compare every lane of a console wave makes alike:
/// one that reads only values the same in every lane of the wave, run by
/// every lane that reaches its block.
pub(super) fn wave_alike(cx: &Cx<'_>, atom: Atom) -> bool {
    let Atom::Lane(v) = atom else {
        return false;
    };
    let ir = cx.p.ir;
    let Some(Def::Op(at)) = ir.value(v).map(|i| i.def) else {
        return false;
    };
    let runs =
        cx.p.structured
            .blocks()
            .get(at.block.index())
            .and_then(|b| b.guards.get(usize::try_from(at.op).unwrap_or(usize::MAX)))
            .is_some_and(Option::is_none);
    runs && ir.op(at).is_some_and(|op| {
        ir.reads(op)
            .iter()
            .filter(|u| !u.reg.is_exec())
            .all(|u| wave_uniform(cx, u.value))
    })
}

/// Whether every lane of a console wave decides `c` alike: it tests only
/// atoms the same in every lane, or compares [`wave_alike`].
pub(super) fn decided_alike(cx: &Cx<'_>, c: crate::structure::Bool) -> bool {
    let mut stack = vec![c];
    let mut seen = std::collections::HashSet::new();
    // Each node is visited once; the diagrams hold at most `len` nodes.
    for _ in 0..=cx.bools.len() {
        let Some(n) = stack.pop() else {
            return true;
        };
        let Some(node) = cx.bools.node(n) else {
            continue;
        };
        if !seen.insert(n) {
            continue;
        }
        let atom = cx
            .bools
            .atoms()
            .get(usize::try_from(node.var).unwrap_or(usize::MAX));
        if !atom.is_some_and(|&a| a.is_uniform() || wave_alike(cx, a)) {
            return false;
        }
        stack.push(node.lo);
        stack.push(node.hi);
    }
    false
}

/// What lane `lane` of wave `wave` makes of `atom`; `None` where it cannot
/// tell.
pub(super) fn in_lane(cx: &Cx<'_>, atom: &LaneAtom, wave: u32, lane: u32) -> Option<InLane> {
    match atom.kind {
        Kind::Equal { value, constant } => Some(InLane::Known(
            wave_reach::lane_value(cx, value, wave, lane)? == constant,
        )),
        Kind::Compare {
            op,
            signed,
            a: left,
            b: right,
        } => match (
            side_in_lane(cx, left, wave, lane)?,
            side_in_lane(cx, right, wave, lane)?,
        ) {
            (Ok(lv), Ok(rv)) => Some(InLane::Known(holds(op, signed, lv, rv))),
            (Err(scalar), Ok(value)) => Some(InLane::Test {
                scalar,
                op,
                signed,
                value,
            }),
            (Ok(value), Err(scalar)) => Some(InLane::Test {
                scalar,
                op: mirror(op),
                signed,
                value,
            }),
            (Err(_), Err(_)) => None,
        },
    }
}

/// `x op y`.
fn holds(op: &str, signed: bool, x: u32, y: u32) -> bool {
    let (x, y) = if signed {
        (i64::from(x.cast_signed()), i64::from(y.cast_signed()))
    } else {
        (i64::from(x), i64::from(y))
    };
    match op {
        "<" => x < y,
        "<=" => x <= y,
        ">" => x > y,
        ">=" => x >= y,
        "==" => x == y,
        _ => x != y,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test(op: &'static str, signed: bool, values: Vec<u32>, want: bool) -> LaneTest {
        LaneTest {
            scalar: ValueId(1),
            op,
            signed,
            values,
            want,
        }
    }

    #[test]
    fn a_lane_test_checks_the_scalar_where_some_lane_passes_most_easily() {
        let lanes: Vec<u32> = (32..64).collect();
        assert_eq!(
            test(">", false, lanes.clone(), true).render("s"),
            "(s > 32u)"
        );
        assert_eq!(
            test(">", false, lanes.clone(), false).render("s"),
            "(s <= 63u)"
        );
        assert_eq!(
            test("<", true, vec![0xFFFF_FFFF, 3], true).render("s"),
            "(asint(s) < (3))"
        );
        assert_eq!(test("!=", false, lanes, true).render("s"), "true");
        assert_eq!(
            test("==", false, vec![4, 5], true).render("s"),
            "(s == 4u || s == 5u)"
        );
        assert_eq!(test("<", false, Vec::new(), true).render("s"), "false");
        assert!(holds("<", true, 0xFFFF_FFFF, 0) && !holds("<", false, 0xFFFF_FFFF, 0));
    }
}
