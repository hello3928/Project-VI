//! Lane booleans as HLSL: each atom is an expression over values (an SCC
//! value, a data mask's bit, a value compared with a constant) or a `bool`
//! assigned where it arises (a compare's lane result, a wave-wide test at
//! the end of its block, a loop mask on the edges into its header). A
//! [`Bool`] is written from its decision diagram, nodes shared through
//! temporaries when they grow long.

use std::collections::HashMap;

use super::Refusal;
use super::emit::Cx;
use super::interface::Stage;
use crate::cfg::BlockId;
use crate::ir::{Def, Reg, ValueId};
use crate::structure::{Atom, Bool};

/// Diagram nodes one expression may visit.
const MAX_EXPR_NODES: usize = 1 << 16;
/// An expression longer than this becomes a temporary.
const MAX_INLINE: usize = 160;

/// Decides which atoms are `bool` variables.
pub(super) fn plan_atoms(cx: &mut Cx<'_>) {
    let atoms = cx.bools.atoms().to_vec();
    cx.atom_index = atoms.iter().enumerate().map(|(i, a)| (*a, i)).collect();
    cx.stored = atoms
        .iter()
        .map(|a| match a {
            Atom::Lane(_) | Atom::UniformLane(_) | Atom::WaveAny(_) | Atom::LoopPhi(_) => true,
            Atom::Helper(v) => !live_helpers(cx, *v),
            _ => false,
        })
        .collect();
}

/// The atom of `s_wqm`'s quads, kept as a `bool` assigned at the op,
/// whose result's low dword is `lo`.
pub(super) fn helper_atom(cx: &Cx<'_>, lo: ValueId) -> Option<usize> {
    index_of(cx, Atom::Helper(lo)).filter(|&i| cx.stored.get(i) == Some(&true))
}

/// Scalar mask operations the structuring stage left unevaluated, of
/// derived masks, constants and SCC (`s_cselect_b64 s[0:1], exec, 0`):
/// their lane booleans, so they are masks too.
pub(super) fn more_masks(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    // Twice: a loop's phis see their back edges' masks the second time.
    for _ in 0..2 {
        more_masks_once(cx)?;
    }
    Ok(())
}

/// A phi whose arguments are all masks (or constant masks) is a mask: its
/// lane bit is a `bool` assigned on each edge into its block, like a loop
/// mask's ([`Atom::LoopPhi`]); unless the lanes take it from the wave
/// ([`crate::structure::JoinCopy`]), as data.
fn phi_masks(cx: &mut Cx<'_>, b: crate::cfg::BlockId) -> Result<(), Refusal> {
    let ir = cx.p.ir;
    let block = ir.block(b).ok_or(Refusal::Inconsistent("a block"))?;
    let copies = cx.p.structured.join_copies();
    for phi in &block.phis {
        if cx.is_mask(phi.value)
            || phi.reg.file() != crate::ir::RegFile::Scalar
            || phi.reg == Reg::SCC
            || copies.iter().any(|c| c.value == phi.value)
        {
            continue;
        }
        let args = ir.args(phi);
        if args.is_empty() || !args.iter().all(|a| cx.is_mask(a.value)) {
            continue;
        }
        let lo = phi.value;
        let is_lo = cx
            .masks
            .get(&args[0].value)
            .is_some_and(|m| m.0 == args[0].value);
        if !is_lo {
            continue;
        }
        let hi = if cx.wave64 { pair_high(cx, lo)? } else { lo };
        let atom = Atom::LoopPhi(lo);
        let bit = cx
            .bools
            .atom(atom)
            .map_err(|_| Refusal::Flow("a lane condition too large"))?;
        cx.masks.insert(lo, (lo, hi, bit));
        cx.masks.insert(hi, (lo, hi, bit));
    }
    Ok(())
}

fn more_masks_once(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    let width = if cx.wave64 { "_b64" } else { "_b32" };
    let ir = cx.p.ir;
    for &b in cx.p.cfg.reverse_post_order() {
        phi_masks(cx, b)?;
        let block = ir.block(b).ok_or(Refusal::Inconsistent("a block"))?;
        for op in &block.ops {
            let inst = cx.inst(op)?;
            let Some(stem) = inst
                .name()
                .strip_prefix("s_")
                .and_then(|n| n.strip_suffix(width))
            else {
                continue;
            };
            if stem.ends_with("_saveexec") || stem.ends_with("_wrexec") {
                save_exec(cx, op, stem.ends_with("_wrexec"))?;
                continue;
            }
            if let Some(bits) = mask_rule(cx, op, inst, stem)? {
                let lo = ir
                    .writes(op)
                    .iter()
                    .find(|w| w.reg != Reg::SCC)
                    .map(|w| w.value);
                let Some(lo) = lo.filter(|v| !cx.is_mask(*v)) else {
                    continue;
                };
                let hi = if cx.wave64 { pair_high(cx, lo)? } else { lo };
                cx.masks.insert(lo, (lo, hi, bits));
                cx.masks.insert(hi, (lo, hi, bits));
            }
        }
    }
    Ok(())
}

/// `s_*_saveexec`'s destination is the EXEC it read; `s_*_wrexec`'s the
/// EXEC it writes: masks wherever those are.
fn save_exec(cx: &mut Cx<'_>, op: &crate::ir::Op, wrexec: bool) -> Result<(), Refusal> {
    let ir = cx.p.ir;
    let exec = if wrexec {
        ir.write(op, Reg::EXEC_LO)
    } else {
        ir.read(op, Reg::EXEC_LO)
    };
    let Some(bits) = exec.and_then(|v| cx.masks.get(&v)).map(|m| m.2) else {
        return Ok(());
    };
    let lo = ir
        .writes(op)
        .iter()
        .find(|w| w.reg != Reg::SCC && !w.reg.is_exec())
        .map(|w| w.value);
    let Some(lo) = lo.filter(|v| !cx.is_mask(*v)) else {
        return Ok(());
    };
    let hi = if cx.wave64 { pair_high(cx, lo)? } else { lo };
    cx.masks.insert(lo, (lo, hi, bits));
    cx.masks.insert(hi, (lo, hi, bits));
    Ok(())
}

/// The lane boolean of a source of a scalar mask op: a derived mask, all
/// lanes or none; `None` for data.
fn mask_input(
    cx: &Cx<'_>,
    op: &crate::ir::Op,
    o: Option<crate::isa::Operand>,
) -> Option<(Bool, bool)> {
    use crate::isa::Operand;
    match o? {
        Operand::Int(0) | Operand::Literal(0) => Some((Bool::FALSE, false)),
        Operand::Int(-1) | Operand::Literal(0xFFFF_FFFF) => Some((Bool::TRUE, false)),
        o => {
            let reg = super::emit::op_reg(o, 0)?;
            let v = cx.p.ir.read(op, reg)?;
            cx.masks.get(&v).map(|m| (m.2, true))
        }
    }
}

#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn mask_rule(
    cx: &mut Cx<'_>,
    op: &crate::ir::Op,
    inst: &crate::isa::Instruction,
    stem: &str,
) -> Result<Option<Bool>, Refusal> {
    let crate::isa::Fields::Salu(s) = inst.fields else {
        return Ok(None);
    };
    let a = mask_input(cx, op, s.src[0]);
    let b = mask_input(cx, op, s.src[1]);
    let derived = a.is_some_and(|x| x.1) || b.is_some_and(|x| x.1);
    if !derived {
        return Ok(None);
    }
    let too = |_| Refusal::Flow("a lane condition too large");
    let r = match (stem, a, b) {
        ("mov", Some((x, _)), _) => x,
        ("not", Some((x, _)), _) => cx.bools.not(x).map_err(too)?,
        ("cselect", Some((x, _)), Some((y, _))) => {
            let Some(scc) = cx.p.ir.read(op, Reg::SCC) else {
                return Ok(None);
            };
            let c = cx.bools.atom(Atom::Scc(scc)).map_err(too)?;
            register_atom(cx, Atom::Scc(scc));
            cx.bools.select(c, x, y).map_err(too)?
        }
        ("and", Some((x, _)), Some((y, _))) => cx.bools.and(x, y).map_err(too)?,
        ("or", Some((x, _)), Some((y, _))) => cx.bools.or(x, y).map_err(too)?,
        ("xor", Some((x, _)), Some((y, _))) => cx.bools.xor(x, y).map_err(too)?,
        ("andn2", Some((x, _)), Some((y, _))) => {
            let ny = cx.bools.not(y).map_err(too)?;
            cx.bools.and(x, ny).map_err(too)?
        }
        ("orn2", Some((x, _)), Some((y, _))) => {
            let ny = cx.bools.not(y).map_err(too)?;
            cx.bools.or(x, ny).map_err(too)?
        }
        _ => return Ok(None),
    };
    Ok(Some(r))
}

/// Records an atom made after planning (an expression atom).
fn register_atom(cx: &mut Cx<'_>, atom: Atom) {
    if let Some(i) = cx.bools.atoms().iter().position(|a| *a == atom) {
        cx.atom_index.insert(atom, i);
        if cx.stored.len() <= i {
            cx.stored.resize(i + 1, false);
        }
    }
}

/// The atom index of `atom`, if the program has it.
fn index_of(cx: &Cx<'_>, atom: Atom) -> Option<usize> {
    cx.atom_index.get(&atom).copied()
}

/// The statement that captures a compare's (or carry's) lane result
/// `cond` for the mask whose low dword is `lo`, if an atom needs it.
pub(super) fn capture_lane(cx: &Cx<'_>, lo: ValueId, cond: &str) -> Option<String> {
    let i = index_of(cx, Atom::Lane(lo)).or_else(|| index_of(cx, Atom::UniformLane(lo)))?;
    Some(format!("a{i} = {cond};"))
}

/// The atom of the wave-wide branch test ending `block`.
pub(super) fn wave_any_atom(cx: &Cx<'_>, block: BlockId) -> Option<usize> {
    index_of(cx, Atom::WaveAny(block))
}

/// The atom of a loop mask merged by the phi whose low dword is `lo`.
pub(super) fn loop_phi_atom(cx: &Cx<'_>, lo: ValueId) -> Option<usize> {
    index_of(cx, Atom::LoopPhi(lo))
}

/// The high dword of the register pair whose low dword is `lo`.
pub(super) fn pair_high(cx: &Cx<'_>, lo: ValueId) -> Result<ValueId, Refusal> {
    let info =
        cx.p.ir
            .value(lo)
            .ok_or(Refusal::Inconsistent("unknown value"))?;
    let hi_reg = info
        .reg
        .next()
        .ok_or(Refusal::Inconsistent("a mask pair past its file"))?;
    let ir = cx.p.ir;
    let found = match info.def {
        Def::Entry => ir.input(hi_reg),
        Def::Phi { block, .. } => ir
            .block(block)
            .and_then(|b| b.phis.iter().find(|p| p.reg == hi_reg))
            .map(|p| p.value),
        Def::Op(at) => ir.op(at).and_then(|op| ir.write(op, hi_reg)),
    };
    found.ok_or(Refusal::Mask("a mask whose high dword has no value"))
}

/// The lane's bit of a mask held as data, low dword `lo` (or of a mask
/// with lane booleans, as 0 or 1).
pub(super) fn data_bit(cx: &mut Cx<'_>, lo: ValueId) -> Result<String, Refusal> {
    if let Some((_, _, bits)) = cx.masks.get(&lo).copied() {
        return Ok(format!("({} ? 1u : 0u)", expr(cx, bits)?));
    }
    let l = cx.val(lo)?;
    if !cx.wave64 {
        return Ok(format!("vi_bit32({l})"));
    }
    let hi = pair_high(cx, lo)?;
    let h = cx.val(hi)?;
    Ok(format!("vi_bit64({l}, {h})"))
}

fn atom_expr(cx: &mut Cx<'_>, i: usize) -> Result<String, Refusal> {
    if cx.stored.get(i).copied().unwrap_or(false) {
        return Ok(format!("a{i}"));
    }
    let atom = *cx
        .bools
        .atoms()
        .get(i)
        .ok_or(Refusal::Inconsistent("unknown atom"))?;
    match atom {
        Atom::Scc(v) => Ok(format!("({} != 0u)", cx.val(v)?)),
        Atom::Zero(v) => {
            let l = cx.val(v)?;
            if !cx.wave64 {
                return Ok(format!("({l} == 0u)"));
            }
            let hi = pair_high(cx, v)?;
            Ok(format!("(({l} | {}) == 0u)", cx.val(hi)?))
        }
        Atom::Opaque(v) => Ok(format!("({} != 0u)", data_bit(cx, v)?)),
        Atom::Equal {
            value, constant, ..
        } => Ok(format!(
            "({} == {})",
            cx.val(value)?,
            super::text::hex(constant)
        )),
        Atom::Helper(v) => helper(cx, v),
        Atom::Unseen(_) => Err(Refusal::Mask(
            "a loop mask in a lane that does not enter the loop",
        )),
        Atom::Lane(_) | Atom::UniformLane(_) | Atom::WaveAny(_) | Atom::LoopPhi(_) => {
            Err(Refusal::Inconsistent("a stored atom without a variable"))
        }
    }
}

/// Whether the `s_wqm` whose result is `v` is a pixel program's of the
/// live mask on entry: its helpers are the host's helper lanes.
pub(super) fn live_helpers(cx: &Cx<'_>, v: ValueId) -> bool {
    let ir = cx.p.ir;
    let source = match ir.value(v).map(|i| i.def) {
        Some(Def::Op(at)) => ir.op(at).and_then(|op| ir.read(op, Reg::EXEC_LO)),
        _ => None,
    };
    let from_entry = source.is_some_and(|s| ir.value(s).is_some_and(|i| i.def == Def::Entry));
    cx.stage == Stage::Pixel && from_entry
}

/// `s_wqm` of the live mask on entry: the host's helper lanes. Any other
/// `s_wqm` is a `bool` assigned at the op ([`helper_atom`]).
fn helper(cx: &Cx<'_>, v: ValueId) -> Result<String, Refusal> {
    if live_helpers(cx, v) {
        Ok("IsHelperLane()".into())
    } else {
        Err(Refusal::Inconsistent("a stored atom without a variable"))
    }
}

/// `b` as an HLSL `bool` expression; long parts become temporaries
/// written to the current position.
pub(super) fn expr(cx: &mut Cx<'_>, b: Bool) -> Result<String, Refusal> {
    if b == Bool::TRUE {
        return Ok("true".into());
    }
    if b == Bool::FALSE {
        return Ok("false".into());
    }
    let mut memo: HashMap<Bool, String> = HashMap::new();
    memo.insert(Bool::TRUE, "true".into());
    memo.insert(Bool::FALSE, "false".into());
    let mut stack = vec![(b, false)];
    for _ in 0..MAX_EXPR_NODES {
        let Some((n, ready)) = stack.pop() else {
            return memo
                .remove(&b)
                .ok_or(Refusal::Inconsistent("a lane condition without a form"));
        };
        if memo.contains_key(&n) {
            continue;
        }
        let node = cx
            .bools
            .node(n)
            .ok_or(Refusal::Inconsistent("unknown lane condition"))?;
        if !ready {
            stack.push((n, true));
            stack.push((node.hi, false));
            stack.push((node.lo, false));
            continue;
        }
        let atom = atom_expr(cx, usize::try_from(node.var).unwrap_or(usize::MAX))?;
        let lo = memo.get(&node.lo).cloned().unwrap_or_default();
        let hi = memo.get(&node.hi).cloned().unwrap_or_default();
        let mut e = combine(&atom, &lo, &hi);
        if e.len() > MAX_INLINE {
            let t = cx.out.temp();
            cx.out.line(&format!("bool {t} = {e};"))?;
            e = t;
        }
        memo.insert(n, e);
    }
    Err(Refusal::Flow("a lane condition too large"))
}

/// `atom ? hi : lo`, simplified where a side is a constant.
fn combine(atom: &str, lo: &str, hi: &str) -> String {
    match (lo, hi) {
        ("false", "true") => atom.to_owned(),
        ("true", "false") => format!("!{atom}"),
        ("false", h) => format!("({atom} && {h})"),
        (l, "false") => format!("(!{atom} && {l})"),
        ("true", h) => format!("(!{atom} || {h})"),
        (l, "true") => format!("({atom} || {l})"),
        (l, h) => format!("({atom} ? {h} : {l})"),
    }
}

#[cfg(test)]
mod tests {
    use super::combine;

    #[test]
    fn constant_sides_simplify() {
        assert_eq!(combine("a", "false", "true"), "a");
        assert_eq!(combine("a", "true", "false"), "!a");
        assert_eq!(combine("a", "false", "b"), "(a && b)");
        assert_eq!(combine("a", "b", "true"), "(a || b)");
        assert_eq!(combine("a", "b", "c"), "(a ? c : b)");
    }
}
