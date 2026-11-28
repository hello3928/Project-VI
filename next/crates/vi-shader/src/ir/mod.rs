//! SSA form of a decoded program over its control-flow graph.
//!
//! Every register dword (SGPRs, VCC, trap temporaries, M0, EXEC, SCC and
//! VGPRs) is a variable. An [`Op`] is one machine instruction with every
//! register dword it reads and writes, each named by the [`ValueId`] it
//! sees or defines; [`Phi`]s merge values where control flow joins. Phis
//! are placed at the iterated dominance frontier of each register's
//! definitions, only where the register is live (pruned SSA).
//!
//! Implicit operands are explicit: SCC, M0, VCC as a carry, and EXEC, which
//! every vector instruction reads. A vector instruction's write to a VGPR
//! also names the register's previous value ([`Op::keeps`]), because lanes
//! outside EXEC keep it. Scheduling-only instructions (`s_nop`,
//! `s_waitcnt`...) are dropped; branches become the block's [`Terminator`].
//!
//! Nothing is raised: an op keeps its instruction index, so its exact
//! semantics stay with the decoded instruction. Each op has a [`OpClass`]
//! and an [`OpType`] read from its opcode's name. The module does not
//! interpret lane masks; that is the structuring stage's job.
//!
//! Relies on [`crate::cfg::Cfg`] for blocks, reverse post-order and
//! dominators. All walks use explicit stacks with bounds; the program is
//! untrusted input.

mod effects;
mod print;
mod ssa;
mod types;

#[cfg(test)]
mod tests;

pub use types::{DataType, OpType};

use crate::cfg::{BlockId, Cfg};
use crate::isa::{Program, WaveSize};

/// The most SSA values one program may define.
pub const MAX_VALUES: usize = 1 << 23;
/// The most register uses (reads, writes, kept values, phi arguments).
pub const MAX_USES: usize = 1 << 25;

/// One register dword, numbered as the scalar operand codes number them:
/// 0-105 SGPRs, 106/107 VCC, 108-123 trap temporaries, 124 M0, 126/127
/// EXEC; then 128 SCC and 256-511 VGPRs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Reg(u16);

impl Reg {
    /// `vcc_lo`.
    pub const VCC_LO: Reg = Reg(106);
    /// `vcc_hi`.
    pub const VCC_HI: Reg = Reg(107);
    /// `m0`.
    pub const M0: Reg = Reg(124);
    /// `exec_lo`.
    pub const EXEC_LO: Reg = Reg(126);
    /// `exec_hi`.
    pub const EXEC_HI: Reg = Reg(127);
    /// The scalar condition code.
    pub const SCC: Reg = Reg(128);
    /// Register slots, as dense indices.
    pub const COUNT: usize = 512;

    /// SGPR `n` (0-105).
    #[must_use]
    pub fn sgpr(n: u8) -> Option<Reg> {
        (n < 106).then_some(Reg(u16::from(n)))
    }

    /// VGPR `n`.
    #[must_use]
    pub fn vgpr(n: u8) -> Reg {
        Reg(256 + u16::from(n))
    }

    /// The register of scalar operand code `code`; `None` for `null` and
    /// codes past EXEC.
    #[must_use]
    pub fn scalar_code(code: u16) -> Option<Reg> {
        (code < 128 && code != 125).then_some(Reg(code))
    }

    /// The dense index (below [`Reg::COUNT`]).
    #[must_use]
    pub fn index(self) -> usize {
        usize::from(self.0)
    }

    /// The register at dense index `i`.
    #[must_use]
    pub fn from_index(i: usize) -> Option<Reg> {
        let n = u16::try_from(i).ok()?;
        let valid = n < 128 && n != 125 || n == 128 || (256..512).contains(&n);
        valid.then_some(Reg(n))
    }

    /// Which file the register is in.
    #[must_use]
    pub fn file(self) -> RegFile {
        match self.0 {
            128 => RegFile::Scc,
            256.. => RegFile::Vector,
            _ => RegFile::Scalar,
        }
    }

    /// The number of an SGPR (`Some(n)` for `sN`).
    #[must_use]
    pub fn sgpr_number(self) -> Option<u8> {
        u8::try_from(self.0).ok().filter(|&n| n < 106)
    }

    /// The number of a VGPR.
    #[must_use]
    pub fn vgpr_number(self) -> Option<u8> {
        self.0.checked_sub(256).and_then(|n| u8::try_from(n).ok())
    }

    /// Whether this is `exec_lo` or `exec_hi`.
    #[must_use]
    pub fn is_exec(self) -> bool {
        self == Reg::EXEC_LO || self == Reg::EXEC_HI
    }

    /// The next register dword (the high half of a pair).
    #[must_use]
    pub fn next(self) -> Option<Reg> {
        Reg::from_index(self.index() + 1)
    }
}

/// The register files, which give a value its kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegFile {
    /// A scalar dword: the same in every lane of the wave.
    Scalar,
    /// The scalar condition code: one bit for the wave.
    Scc,
    /// A vector dword: one per lane.
    Vector,
}

/// An SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

impl ValueId {
    /// The index as a `usize`.
    #[must_use]
    pub fn index(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// An op: its block and its index in [`IrBlock::ops`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OpRef {
    /// The block.
    pub block: BlockId,
    /// The op's index within the block.
    pub op: u32,
}

/// Where a value is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Def {
    /// The register's content when the program starts: what the hardware
    /// or the driver set up (user SGPRs, system values, vertex inputs).
    Entry,
    /// A phi of `block`, by index in [`IrBlock::phis`].
    Phi {
        /// The block.
        block: BlockId,
        /// The phi's index.
        index: u32,
    },
    /// Written by an op.
    Op(OpRef),
}

/// A value: the register dword it lives in and where it is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueInfo {
    /// The register dword.
    pub reg: Reg,
    /// Its definition.
    pub def: Def,
}

/// One register dword an op or phi names, with the value it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Use {
    /// The register dword.
    pub reg: Reg,
    /// The value.
    pub value: ValueId,
}

/// A range of [`Ir::uses`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Span {
    start: u32,
    len: u32,
}

impl Span {
    fn range(self) -> std::ops::Range<usize> {
        let start = usize::try_from(self.start).unwrap_or(usize::MAX);
        start..start.saturating_add(usize::try_from(self.len).unwrap_or(0))
    }
}

/// What kind of work an op does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OpClass {
    /// Scalar ALU.
    Scalar,
    /// Scalar memory.
    ScalarMemory,
    /// Vector ALU.
    Vector,
    /// Vector memory: buffer, image, flat, global, scratch.
    VectorMemory,
    /// LDS and GDS.
    Lds,
    /// Attribute interpolation.
    Interp,
    /// Export.
    Export,
    /// A jump to an address in registers (`s_setpc_b64`), ending its block.
    IndirectJump,
    /// `s_swappc_b64`: the call to the vertex fetch routine, which returns
    /// to the next instruction with the vertex inputs in the VGPRs the
    /// stage data lists; those reads are entry values here.
    FetchCall,
    /// A workgroup barrier.
    Barrier,
    /// A message to the hardware (`s_sendmsg`).
    Message,
    /// A hardware mode or state change (`s_setreg_b32`, `s_round_mode`...).
    State,
}

impl OpClass {
    /// Whether the op runs per lane, under EXEC.
    #[must_use]
    pub fn is_vector(self) -> bool {
        matches!(
            self,
            OpClass::Vector
                | OpClass::VectorMemory
                | OpClass::Lds
                | OpClass::Interp
                | OpClass::Export
        )
    }
}

/// One machine instruction in SSA form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Op {
    /// The instruction's index in [`Program::instructions`].
    pub inst: u32,
    /// What kind of work it does.
    pub class: OpClass,
    /// Its data types, from the opcode's name.
    pub ty: OpType,
    reads: Span,
    writes: Span,
    keeps: Span,
}

/// A phi: `value` is `args[k]` when control arrives from the block's `k`th
/// predecessor ([`IrBlock::preds`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Phi {
    /// The register dword merged.
    pub reg: Reg,
    /// The value defined.
    pub value: ValueId,
    args: Span,
}

/// The wave-level condition of a conditional branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BranchOn {
    /// SCC is 0.
    Scc0,
    /// SCC is 1.
    Scc1,
    /// VCC is zero in every lane.
    Vccz,
    /// VCC is set in some lane.
    Vccnz,
    /// EXEC is zero in every lane.
    Execz,
    /// EXEC is set in some lane.
    Execnz,
}

/// How a block ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminator {
    /// To one block (a jump, or falling through).
    Goto(BlockId),
    /// To `taken` when the condition holds, else to `not_taken`.
    Branch {
        /// The condition.
        on: BranchOn,
        /// The values tested: SCC twice, or a mask's low and high dword
        /// (the low one twice in wave32).
        cond: [ValueId; 2],
        /// EXEC at the branch, low and high dword.
        exec: [ValueId; 2],
        /// The target.
        taken: BlockId,
        /// The fall-through.
        not_taken: BlockId,
    },
    /// The program ends, or jumps to an address in registers.
    Stop,
}

/// A block in SSA form; the same index as in the [`Cfg`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrBlock {
    /// Whether control reaches the block from the entry; an unreachable
    /// block has no phis and no ops.
    pub reachable: bool,
    /// Reachable predecessors, in the graph's order; phi arguments follow it.
    pub preds: Vec<BlockId>,
    /// The phis.
    pub phis: Vec<Phi>,
    /// The ops, in program order.
    pub ops: Vec<Op>,
    /// How the block ends.
    pub terminator: Terminator,
}

/// Why a program has no SSA form.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IrError {
    /// The instruction is valid but the IR does not express it.
    #[error("{what} at {offset:#x} is not supported")]
    Unsupported {
        /// Byte offset of the instruction.
        offset: u32,
        /// The opcode or construct.
        what: &'static str,
    },
    /// A register operand runs past the end of its file.
    #[error("a register operand at {offset:#x} runs past its register file")]
    RegisterRange {
        /// Byte offset of the instruction.
        offset: u32,
    },
    /// A loop returns to the program's first block, which then needs a phi
    /// with no edge for the program's start.
    #[error("the entry block is a loop header")]
    EntryLoop,
    /// More values or uses than the limits.
    #[error("the program needs more than {MAX_VALUES} values or {MAX_USES} uses")]
    TooLarge,
    /// The graph's blocks and the program disagree; a bug.
    #[error("the graph does not match the program")]
    Inconsistent,
    /// A dataflow iteration did not settle within its bound; a bug.
    #[error("liveness did not converge")]
    NoConvergence,
}

/// A program in SSA form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ir {
    wave: WaveSize,
    blocks: Vec<IrBlock>,
    values: Vec<ValueInfo>,
    uses: Vec<Use>,
    /// Entry values by register, sorted by register.
    inputs: Vec<Use>,
}

/// Options for [`Ir::build`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrOptions {
    /// VGPRs the program has (`v0` up to this); bounds M0-relative moves.
    pub vgprs: u16,
}

impl Default for IrOptions {
    fn default() -> Self {
        IrOptions { vgprs: 256 }
    }
}

impl Ir {
    /// Builds the SSA form of `program` over its graph `cfg`.
    ///
    /// # Errors
    ///
    /// [`IrError`] for instructions the IR does not express, register
    /// operands outside their file, a loop to the entry block, or a program
    /// above the limits.
    pub fn build(program: &Program, cfg: &Cfg, options: IrOptions) -> Result<Ir, IrError> {
        ssa::build(program, cfg, options)
    }

    /// The wave size.
    #[must_use]
    pub fn wave(&self) -> WaveSize {
        self.wave
    }

    /// The blocks, indexed by [`BlockId`].
    #[must_use]
    pub fn blocks(&self) -> &[IrBlock] {
        &self.blocks
    }

    /// The block `id`.
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&IrBlock> {
        self.blocks.get(id.index())
    }

    /// The op at `at`.
    #[must_use]
    pub fn op(&self, at: OpRef) -> Option<&Op> {
        let i = usize::try_from(at.op).ok()?;
        self.block(at.block)?.ops.get(i)
    }

    /// Every value, indexed by [`ValueId`].
    #[must_use]
    pub fn values(&self) -> &[ValueInfo] {
        &self.values
    }

    /// The value `id`.
    #[must_use]
    pub fn value(&self, id: ValueId) -> Option<&ValueInfo> {
        self.values.get(id.index())
    }

    /// Registers read before any write, with their entry values, by register.
    #[must_use]
    pub fn inputs(&self) -> &[Use] {
        &self.inputs
    }

    /// The entry value of `reg`, if the program reads it.
    #[must_use]
    pub fn input(&self, reg: Reg) -> Option<ValueId> {
        self.inputs
            .binary_search_by_key(&reg, |u| u.reg)
            .ok()
            .and_then(|i| self.inputs.get(i))
            .map(|u| u.value)
    }

    /// Register dwords `op` reads, with the values it sees (EXEC included
    /// for vector ops).
    #[must_use]
    pub fn reads(&self, op: &Op) -> &[Use] {
        self.span(op.reads)
    }

    /// Register dwords `op` writes, with the values it defines.
    #[must_use]
    pub fn writes(&self, op: &Op) -> &[Use] {
        self.span(op.writes)
    }

    /// The previous values of the VGPRs a vector op writes, which lanes
    /// outside EXEC keep.
    #[must_use]
    pub fn keeps(&self, op: &Op) -> &[Use] {
        self.span(op.keeps)
    }

    /// The arguments of `phi`, one per predecessor.
    #[must_use]
    pub fn args(&self, phi: &Phi) -> &[Use] {
        self.span(phi.args)
    }

    /// The value `op` sees in `reg`, if it reads it.
    #[must_use]
    pub fn read(&self, op: &Op, reg: Reg) -> Option<ValueId> {
        self.reads(op)
            .iter()
            .find(|u| u.reg == reg)
            .map(|u| u.value)
    }

    /// The value `op` writes to `reg`, if it writes it.
    #[must_use]
    pub fn write(&self, op: &Op, reg: Reg) -> Option<ValueId> {
        self.writes(op)
            .iter()
            .find(|u| u.reg == reg)
            .map(|u| u.value)
    }

    fn span(&self, s: Span) -> &[Use] {
        self.uses.get(s.range()).unwrap_or(&[])
    }

    /// The SSA form as text, one line per phi and op, for tests and
    /// debugging.
    #[must_use]
    pub fn text(&self, program: &Program) -> String {
        print::text(self, program)
    }
}
