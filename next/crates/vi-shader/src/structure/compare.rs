//! Equality compares with a constant, as shared atoms: `s_cmp_eq_u32 s4, 3`
//! and `s_cmp_lg_u32 s4, 3` test one atom (`s4 == 3`), and `s4 == 1`
//! excludes `s4 == 3`. Switch-like code tests one value against several
//! constants on several paths; with these atoms the analysis knows the
//! paths exclude each other. The exclusions, for scalar values, are a
//! constraint every lane satisfies, which the entry block's condition
//! carries; vector compares only share their atoms.

use std::collections::HashMap;

use super::StructureError;
use super::analysis::Analysis;
use super::bools::{Atom, Bool};
use crate::ir::{Op, Reg, RegFile, ValueId};
use crate::isa::{Fields, Operand};

/// Opcodes comparing for equality (`true`) or inequality (`false`).
const EQUALITY: &[(&str, bool)] = &[
    ("s_cmp_eq_u32", true),
    ("s_cmp_eq_i32", true),
    ("s_cmp_lg_u32", false),
    ("s_cmp_lg_i32", false),
    ("s_cmpk_eq_u32", true),
    ("s_cmpk_eq_i32", true),
    ("s_cmpk_lg_u32", false),
    ("s_cmpk_lg_i32", false),
    ("v_cmp_eq_u32", true),
    ("v_cmp_eq_i32", true),
    ("v_cmp_ne_u32", false),
    ("v_cmp_ne_i32", false),
    ("v_cmpx_eq_u32", true),
    ("v_cmpx_eq_i32", true),
    ("v_cmpx_ne_u32", false),
    ("v_cmpx_ne_i32", false),
];

/// `value == constant`, or its negation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Equality {
    pub value: ValueId,
    pub constant: u32,
    pub equal: bool,
}

fn constant(o: Option<Operand>) -> Option<u32> {
    match o? {
        Operand::Int(n) => Some(u32::from_ne_bytes(i32::from(n).to_ne_bytes())),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

impl Analysis<'_> {
    /// The equality `op` tests, if it compares a register with a constant.
    pub fn equality(&self, op: &Op) -> Option<Equality> {
        let inst = usize::try_from(op.inst)
            .ok()
            .and_then(|i| self.program.instructions().get(i))?;
        let &(_, equal) = EQUALITY.iter().find(|(n, _)| *n == inst.name())?;
        let (reg, c) = match inst.fields {
            Fields::Salu(s) => match (constant(s.src[0]), constant(s.src[1])) {
                (None, Some(c)) => (s.src[0]?, c),
                (Some(c), None) => (s.src[1]?, c),
                _ => return None,
            },
            Fields::Sopk(k) => {
                let c = if inst.name().ends_with("_i32") {
                    u32::from_ne_bytes(i32::from(k.imm.cast_signed()).to_ne_bytes())
                } else {
                    u32::from(k.imm)
                };
                (k.reg?, c)
            }
            Fields::Valu(v) if v.ext.is_none() => match (constant(v.src[0]), constant(v.src[1])) {
                (None, Some(c)) => (v.src[0]?, c),
                (Some(c), None) => (v.src[1]?, c),
                _ => return None,
            },
            _ => return None,
        };
        let r = match reg {
            Operand::Vgpr(r) => Reg::vgpr(r.first),
            o => o.code().and_then(Reg::scalar_code)?,
        };
        Some(Equality {
            value: self.ir.read(op, r)?,
            constant: c,
            equal,
        })
    }

    /// The atom of `value == constant`.
    pub fn equal_atom(&mut self, value: ValueId, constant: u32) -> Result<Bool, StructureError> {
        let uniform = self
            .ir
            .value(value)
            .is_some_and(|v| v.reg.file() != RegFile::Vector);
        Ok(self.b.atom(Atom::Equal {
            value,
            constant,
            uniform,
        })?)
    }

    /// The lane condition of an equality.
    pub fn equality_bool(&mut self, e: Equality) -> Result<Bool, StructureError> {
        let a = self.equal_atom(e.value, e.constant)?;
        if e.equal { Ok(a) } else { Ok(self.b.not(a)?) }
    }

    /// Names the equality atoms of scalar values compared with several
    /// constants, and returns what every lane knows: such a value equals at
    /// most one of them.
    pub fn equality_constraint(&mut self) -> Result<Bool, StructureError> {
        let ir = self.ir;
        let mut seen: HashMap<ValueId, Vec<u32>> = HashMap::new();
        for block in ir.blocks() {
            for op in &block.ops {
                // Lane values are left out: their constraint would join
                // every lane condition and grow the diagrams.
                let scalar =
                    |v: ValueId| ir.value(v).is_some_and(|i| i.reg.file() != RegFile::Vector);
                if let Some(e) = self.equality(op).filter(|e| scalar(e.value)) {
                    let list = seen.entry(e.value).or_default();
                    if !list.contains(&e.constant) {
                        list.push(e.constant);
                    }
                }
            }
        }
        let mut values: Vec<(ValueId, Vec<u32>)> = seen.into_iter().collect();
        values.sort_unstable_by_key(|v| v.0);
        let mut constraint = Bool::TRUE;
        for (value, constants) in values.into_iter().filter(|v| v.1.len() > 1) {
            let mut atoms = Vec::with_capacity(constants.len());
            for c in constants {
                atoms.push(self.equal_atom(value, c)?);
            }
            for (i, &a) in atoms.iter().enumerate() {
                for &b in &atoms[i + 1..] {
                    let both = self.b.and(a, b)?;
                    let neither = self.b.not(both)?;
                    constraint = self.b.and(constraint, neither)?;
                }
            }
        }
        Ok(constraint)
    }
}
