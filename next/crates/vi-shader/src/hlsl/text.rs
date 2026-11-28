//! The source being written: lines at an indentation depth, with a size
//! limit, and numbered temporaries.

use std::fmt::Write as _;

use super::{MAX_SOURCE_BYTES, Refusal};

/// HLSL text under construction.
#[derive(Debug, Default)]
pub(super) struct Text {
    buf: String,
    depth: usize,
    temps: u32,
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
        self.line(s)?;
        self.depth += 1;
        Ok(())
    }

    /// Unindents and appends `s` (a line starting with `}`).
    pub fn close(&mut self, s: &str) -> Result<(), Refusal> {
        self.depth = self.depth.saturating_sub(1);
        self.line(s)
    }

    /// Unindents, appends `s` (`} else {`) and indents again.
    pub fn reopen(&mut self, s: &str) -> Result<(), Refusal> {
        self.depth = self.depth.saturating_sub(1);
        self.line(s)?;
        self.depth += 1;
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
}
