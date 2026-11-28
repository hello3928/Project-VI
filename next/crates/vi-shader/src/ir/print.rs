//! The SSA form as text, for tests and debugging:
//!
//! ```text
//! b1: <- b0
//!   %7 = phi s4 [%3, %6]
//!   %8:v0 = v_add_f32 [f32] %2:v1, %7:s4 ; exec %0:exec_lo ; keeps %1:v0
//!   branch scc1 %9 -> b2, b3
//! ```

use std::fmt::{self, Write};

use super::{Ir, Reg, RegFile, Terminator, Use};
use crate::isa::Program;

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let i = self.index();
        match (self.file(), i) {
            (RegFile::Scc, _) => f.write_str("scc"),
            (RegFile::Vector, _) => write!(f, "v{}", i - 256),
            (_, 0..=105) => write!(f, "s{i}"),
            (_, 106) => f.write_str("vcc_lo"),
            (_, 107) => f.write_str("vcc_hi"),
            (_, 108..=123) => write!(f, "ttmp{}", i - 108),
            (_, 124) => f.write_str("m0"),
            (_, 126) => f.write_str("exec_lo"),
            _ => f.write_str("exec_hi"),
        }
    }
}

fn uses(out: &mut String, list: &[Use]) -> fmt::Result {
    for (i, u) in list.iter().enumerate() {
        let sep = if i == 0 { "" } else { ", " };
        write!(out, "{sep}%{}:{}", u.value.0, u.reg)?;
    }
    Ok(())
}

pub(super) fn text(ir: &Ir, program: &Program) -> String {
    let mut out = String::new();
    // Writing to a String does not fail.
    let _ = write_ir(&mut out, ir, program);
    out
}

fn write_ir(out: &mut String, ir: &Ir, program: &Program) -> fmt::Result {
    for (b, block) in ir.blocks().iter().enumerate() {
        if !block.reachable {
            continue;
        }
        write!(out, "b{b}:")?;
        if !block.preds.is_empty() {
            out.push_str(" <-");
            for p in &block.preds {
                write!(out, " b{}", p.0)?;
            }
        }
        out.push('\n');
        for phi in &block.phis {
            write!(out, "  %{} = phi {} [", phi.value.0, phi.reg)?;
            for (i, a) in ir.args(phi).iter().enumerate() {
                let sep = if i == 0 { "" } else { ", " };
                write!(out, "{sep}%{}", a.value.0)?;
            }
            out.push_str("]\n");
        }
        for op in &block.ops {
            let name = usize::try_from(op.inst)
                .ok()
                .and_then(|i| program.instructions().get(i))
                .map_or("?", |i| i.name());
            out.push_str("  ");
            if !ir.writes(op).is_empty() {
                uses(out, ir.writes(op))?;
                out.push_str(" = ");
            }
            write!(out, "{name} [{:?}]", op.ty.result)?;
            let (exec, other): (Vec<Use>, Vec<Use>) = ir
                .reads(op)
                .iter()
                .partition(|u| u.reg.is_exec() && op.class.is_vector());
            if !other.is_empty() {
                out.push(' ');
                uses(out, &other)?;
            }
            if !exec.is_empty() {
                out.push_str(" ; exec ");
                uses(out, &exec)?;
            }
            if !ir.keeps(op).is_empty() {
                out.push_str(" ; keeps ");
                uses(out, ir.keeps(op))?;
            }
            out.push('\n');
        }
        terminator(out, &block.terminator)?;
    }
    Ok(())
}

fn terminator(out: &mut String, t: &Terminator) -> fmt::Result {
    match *t {
        Terminator::Goto(b) => writeln!(out, "  goto b{}", b.0),
        Terminator::Stop => writeln!(out, "  stop"),
        Terminator::Branch {
            on,
            cond,
            taken,
            not_taken,
            ..
        } => writeln!(
            out,
            "  branch {on:?} %{} -> b{}, b{}",
            cond[0].0, taken.0, not_taken.0
        ),
    }
}
