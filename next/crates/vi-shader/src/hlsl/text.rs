//! The source being written: lines at an indentation depth, with a size
//! limit, and numbered temporaries. Each open block is known: an arm of
//! a branch whose condition sits in its own variable can be closed and
//! opened again around a statement every thread of the group runs
//! ([`Text::split`]).

use std::fmt::Write as _;

use super::{MAX_SOURCE_BYTES, Refusal};
use crate::cfg::BlockId;
use crate::structure::Bool;

/// An open arm of a branch on the `bool` variable `var` (its `else` arm
/// where `negated`), the branch ending `block`, whose lanes satisfy
/// `outer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Arm {
    pub var: String,
    pub negated: bool,
    pub block: BlockId,
    pub outer: Bool,
}

/// HLSL text under construction.
#[derive(Debug, Default)]
pub(super) struct Text {
    buf: String,
    depth: usize,
    temps: u32,
    /// Per open block, the arm it is, if it is one that can be closed and
    /// opened again.
    scopes: Vec<Option<Arm>>,
}

impl Text {
    /// Appends one line at the current depth.
    pub fn line(&mut self, s: &str) -> Result<(), Refusal> {
        if self.buf.len().saturating_add(s.len()) > MAX_SOURCE_BYTES {
            return Err(Refusal::TooLarge);
        }
        for _ in 0..self.depth {
            self.buf.push_str("  ");
        }
        self.buf.push_str(s);
        self.buf.push('\n');
        Ok(())
    }

    /// Appends a line ending in `{` and indents.
    pub fn open(&mut self, s: &str) -> Result<(), Refusal> {
        self.open_scope(s, None)
    }

    /// Opens `arm`'s block: `if (var) {`, after `attr`.
    pub fn open_arm(&mut self, attr: &str, arm: Arm) -> Result<(), Refusal> {
        let not = if arm.negated { "!" } else { "" };
        let line = format!("{attr}if ({not}{}) {{", arm.var);
        self.open_scope(&line, Some(arm))
    }

    fn open_scope(&mut self, s: &str, arm: Option<Arm>) -> Result<(), Refusal> {
        self.line(s)?;
        self.depth += 1;
        self.scopes.push(arm);
        Ok(())
    }

    /// Unindents and appends `s` (a line starting with `}`).
    pub fn close(&mut self, s: &str) -> Result<(), Refusal> {
        self.depth = self.depth.saturating_sub(1);
        self.scopes.pop();
        self.line(s)
    }

    /// Unindents, appends `s` (`} else {`) and indents again: an arm's
    /// block becomes its `else` arm's.
    pub fn reopen(&mut self, s: &str) -> Result<(), Refusal> {
        self.depth = self.depth.saturating_sub(1);
        self.line(s)?;
        self.depth += 1;
        if let Some(Some(arm)) = self.scopes.last_mut() {
            arm.negated = !arm.negated;
        }
        Ok(())
    }

    /// Unindents and appends `s` (`} else if (...) {`): a block that is
    /// no arm of a branch on one variable.
    pub fn reopen_other(&mut self, s: &str) -> Result<(), Refusal> {
        self.reopen(s)?;
        if let Some(top) = self.scopes.last_mut() {
            *top = None;
        }
        Ok(())
    }

    /// The open blocks, outermost first: the arms among them.
    pub fn scopes(&self) -> &[Option<Arm>] {
        &self.scopes
    }

    /// Closes the open blocks from the `from`th on, which must all be
    /// arms, and returns them for [`Text::rejoin`].
    pub fn split(&mut self, from: usize) -> Result<Vec<Arm>, Refusal> {
        let arms: Option<Vec<Arm>> = self
            .scopes
            .get(from..)
            .map_or(Some(Vec::new()), |s| s.iter().cloned().collect());
        let arms = arms.ok_or(Refusal::Inconsistent("a block split that is no arm"))?;
        for _ in 0..arms.len() {
            self.close("}")?;
        }
        Ok(arms)
    }

    /// Opens again the arms [`Text::split`] closed.
    pub fn rejoin(&mut self, arms: Vec<Arm>) -> Result<(), Refusal> {
        for arm in arms {
            self.open_arm("", arm)?;
        }
        Ok(())
    }

    /// A new temporary's name.
    pub fn temp(&mut self) -> String {
        self.temps += 1;
        let mut s = String::from("t");
        let _ = write!(s, "{}", self.temps);
        s
    }

    /// The text written.
    #[cfg(test)]
    pub fn as_str(&self) -> &str {
        &self.buf
    }

    /// Takes the text, leaving it empty (the temporary count stays).
    pub fn take(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

/// A `uint` literal.
pub(super) fn hex(v: u32) -> String {
    format!("0x{v:08X}u")
}

/// A `float` literal with exactly the bits `v`.
pub(super) fn float_bits(v: u32) -> String {
    format!("asfloat(0x{v:08X}u)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_indent_inside_blocks() {
        let mut t = Text::default();
        t.open("if (a) {").unwrap();
        t.line("x = 1;").unwrap();
        t.close("}").unwrap();
        assert_eq!(t.as_str(), "if (a) {\n  x = 1;\n}\n");
        assert_eq!(t.temp(), "t1");
        assert_eq!(hex(10), "0x0000000Au");
    }

    #[test]
    fn arms_close_and_open_again_around_a_split() {
        let mut t = Text::default();
        t.open("for (;;) {").unwrap();
        let arm = |v: &str| Arm {
            var: v.into(),
            negated: false,
            block: BlockId(0),
            outer: Bool::TRUE,
        };
        t.open_arm("", arm("c0")).unwrap();
        t.reopen("} else {").unwrap();
        t.open_arm("", arm("c1")).unwrap();
        assert!(t.split(0).is_err(), "the loop is no arm");
        let arms = t.split(1).unwrap();
        t.line("s;").unwrap();
        t.rejoin(arms).unwrap();
        t.line("x;").unwrap();
        assert_eq!(
            t.as_str(),
            "for (;;) {\n  if (c0) {\n  } else {\n    if (c1) {\n    }\n  }\n  s;\n  \
             if (!c0) {\n    if (c1) {\n      x;\n"
        );
    }
}
