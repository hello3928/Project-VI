//! Why a program has no HLSL translation: typed, with a short reason
//! for counts ([`Refusal::reason`]).

use crate::cfg::CfgError;
use crate::container::HwStage;
use crate::ir::{IrError, Reg};
use crate::isa::DecodeError;
use crate::resource::ResourceError;
use crate::structure::{LaneOpKind, StructureError};

/// Why a program is not translated.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    /// The code does not decode.
    #[error("decode: {0}")]
    Decode(#[from] DecodeError),
    /// The graph does not build.
    #[error("cfg: {0}")]
    Cfg(#[from] CfgError),
    /// No SSA form.
    #[error("ir: {0}")]
    Ir(#[from] IrError),
    /// Not structured.
    #[error("structure: {0}")]
    Structure(#[from] StructureError),
    /// Resources not traced.
    #[error("resource: {0}")]
    Resource(#[from] ResourceError),
    /// A hardware stage the host has no counterpart for (merged stages).
    #[error("the {0:?} stage is not translated")]
    Stage(HwStage),
    /// An opcode with no lowering.
    #[error("{0} has no lowering")]
    Opcode(&'static str),
    /// A form of an opcode with no lowering (a modifier, a select...).
    #[error("{op}: {what}")]
    Form {
        /// The opcode.
        op: &'static str,
        /// The form.
        what: &'static str,
    },
    /// Control flow HLSL's structured statements do not express.
    #[error("control flow: {0}")]
    Flow(&'static str),
    /// A lane mask read as data where the lanes that hold it are not all
    /// running.
    #[error("a lane mask is read as data: {0}")]
    Mask(&'static str),
    /// A 64-lane operation that exchanges values across the two 32-lane
    /// halves a 32-lane host runs it as (and no approximation is allowed).
    #[error("{0:?} across the halves of a 64-lane wave")]
    CrossHalf(LaneOpKind),
    /// A descriptor the ABI does not bind.
    #[error("descriptor: {0}")]
    Descriptor(&'static str),
    /// A register on entry with no host source.
    #[error("input: {0}")]
    Input(&'static str),
    /// A register the program reads on entry that the stage does not set.
    #[error("{0} is read on entry")]
    Entry(Reg),
    /// An export or stage output with no host counterpart.
    #[error("output: {0}")]
    Output(&'static str),
    /// The source grew past its limit.
    #[error("the HLSL source is above the limit")]
    TooLarge,
    /// The front end's results disagree; a bug.
    #[error("inconsistent front-end results: {0}")]
    Inconsistent(&'static str),
}

impl Refusal {
    /// A short reason, for counts: the kind and its detail, never data.
    #[must_use]
    pub fn reason(&self) -> String {
        match self {
            Refusal::Decode(_) => "decode".into(),
            Refusal::Cfg(_) => "cfg".into(),
            Refusal::Ir(IrError::Unsupported { what, .. }) => format!("ir: {what}"),
            Refusal::Ir(e) => format!("ir: {}", first_word(&format!("{e:?}"))),
            Refusal::Structure(e) => format!("structure: {}", first_word(&format!("{e:?}"))),
            Refusal::Resource(e) => format!("resource: {}", first_word(&format!("{e:?}"))),
            Refusal::Stage(s) => format!("stage {s:?}"),
            Refusal::Opcode(op) => format!("opcode {op}"),
            Refusal::Form { op, what } => format!("form {op}: {what}"),
            Refusal::Flow(w) => format!("flow: {w}"),
            Refusal::Mask(w) => format!("mask: {w}"),
            Refusal::CrossHalf(k) => format!("cross-half {k:?}"),
            Refusal::Descriptor(w) => format!("descriptor: {w}"),
            Refusal::Input(w) => format!("input: {w}"),
            Refusal::Entry(r) => format!("input: {r} on entry"),
            Refusal::Output(w) => format!("output: {w}"),
            Refusal::TooLarge => "too large".into(),
            Refusal::Inconsistent(w) => format!("inconsistent: {w}"),
        }
    }
}

fn first_word(debug: &str) -> String {
    debug.split([' ', '{', '(']).next().unwrap_or("").to_owned()
}
