//! A whole program: every instruction reachable from offset 0.
//!
//! Instructions are found by following control flow, not by a linear sweep,
//! because compilers place data after the end of the program. The walk uses
//! an explicit worklist and one mark per code dword, so it visits each dword
//! at most once and its work is bounded by the code size.
//!
//! The far jump compilers emit beyond the reach of a 16-bit branch offset
//! (`s_getpc_b64`, `s_add_u32`/`s_sub_u32` of a literal, the carry,
//! `s_setpc_b64`) is resolved; any other `s_setpc_b64` ends its path.

use super::fields::{Fields, Salu, Sopk, Sopp};
use super::operand::Operand;
use super::shape::{Shape, SopkForm, SoppForm};
use super::{DecodeError, Encoding, Instruction, WaveSize, decode_at};

/// The largest program decoded: 4 MiB of code.
pub const MAX_CODE_BYTES: usize = 4 << 20;
/// Instructions a far jump's pattern spans before `s_setpc_b64`.
const FAR_JUMP_WINDOW: usize = 4;
/// SOP1 opcodes of the far-jump pattern.
const SOP1_GETPC: u16 = 0x1F;
const SOP1_SETPC: u16 = 0x20;
const SOP1_RFE: u16 = 0x22;
/// SOP2 opcodes of the far-jump pattern.
const SOP2_ADD_U32: u16 = 0x00;
const SOP2_SUB_U32: u16 = 0x01;
/// A dword no instruction has reached.
const UNSEEN: u32 = u32::MAX;
/// A dword inside an instruction, after its first.
const INSIDE: u32 = u32::MAX - 1;

/// Where execution goes after an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    /// To the next instruction.
    Next,
    /// Nowhere: the end of the program, or an indirect jump.
    Stop,
    /// To the byte offset, unconditionally.
    Jump(u32),
    /// To the byte offset or to the next instruction.
    Branch(u32),
}

/// The decoded instructions of a program, sorted by offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    instructions: Vec<Instruction>,
    /// Resolved far jumps: the `s_setpc_b64` offset and its target, sorted.
    far_jumps: Vec<(u32, u32)>,
    code_bytes: u32,
    wave: WaveSize,
}

impl Program {
    /// Decodes every instruction reachable from offset 0 of `code`.
    ///
    /// # Errors
    ///
    /// [`DecodeError`] for code larger than [`MAX_CODE_BYTES`], an
    /// instruction that does not decode, or control flow that leaves the
    /// code or lands inside an instruction.
    pub fn decode(code: &[u32], wave: WaveSize) -> Result<Program, DecodeError> {
        let bytes = code.len().saturating_mul(4);
        if code.is_empty() || bytes > MAX_CODE_BYTES {
            return Err(DecodeError::CodeSize { bytes });
        }
        let mut walk = Walk {
            code,
            wave,
            marks: vec![UNSEEN; code.len()],
            found: Vec::new(),
            far_jumps: Vec::new(),
        };
        walk.run()?;
        let mut instructions = walk.found;
        instructions.sort_unstable_by_key(|i| i.offset);
        walk.far_jumps.sort_unstable();
        Ok(Program {
            instructions,
            far_jumps: walk.far_jumps,
            code_bytes: u32::try_from(bytes).map_err(|_| DecodeError::CodeSize { bytes })?,
            wave,
        })
    }

    /// The instructions, sorted by offset.
    #[must_use]
    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }

    /// The index of the instruction at byte `offset`.
    #[must_use]
    pub fn index_of(&self, offset: u32) -> Option<usize> {
        self.instructions
            .binary_search_by_key(&offset, |i| i.offset)
            .ok()
    }

    /// Where execution goes after instruction `index`.
    #[must_use]
    pub fn flow(&self, index: usize) -> Flow {
        let Some(inst) = self.instructions.get(index) else {
            return Flow::Stop;
        };
        if is_setpc(inst) {
            return self
                .far_jumps
                .binary_search_by_key(&inst.offset, |&(at, _)| at)
                .ok()
                .and_then(|i| self.far_jumps.get(i))
                .map_or(Flow::Stop, |&(_, target)| Flow::Jump(target));
        }
        // Decoding checked every target against the code size.
        local_flow(inst)
            .checked(
                inst.offset,
                usize::try_from(self.code_bytes).unwrap_or(usize::MAX),
            )
            .unwrap_or(Flow::Stop)
    }

    /// Code size in bytes, including data after the program.
    #[must_use]
    pub fn code_bytes(&self) -> u32 {
        self.code_bytes
    }

    /// The wave size the program was decoded for.
    #[must_use]
    pub fn wave(&self) -> WaveSize {
        self.wave
    }
}

struct Walk<'a> {
    code: &'a [u32],
    wave: WaveSize,
    /// Per dword: [`UNSEEN`], [`INSIDE`], or the index in `found` of the
    /// instruction starting there.
    marks: Vec<u32>,
    found: Vec<Instruction>,
    far_jumps: Vec<(u32, u32)>,
}

impl Walk<'_> {
    fn run(&mut self) -> Result<(), DecodeError> {
        let mut pending = vec![0u32];
        // A step either decodes a new instruction (at most one per dword) or
        // ends a path; paths start at offset 0 and at the target of a
        // decoded branch (at most one per dword). So the walk takes at most
        // two steps per dword, and running out of steps is a bug.
        let mut budget = 2 * self.code.len() + 1;
        while let Some(start) = pending.pop() {
            let mut at = start;
            loop {
                budget = budget.checked_sub(1).ok_or(DecodeError::WalkLimit)?;
                if !self.visit(at)? {
                    break;
                }
                let inst = self
                    .found
                    .last()
                    .ok_or(DecodeError::CodeSize { bytes: 0 })?;
                let next = inst.next_offset();
                match self.flow_of_last()? {
                    Flow::Next => at = next,
                    Flow::Stop => break,
                    Flow::Jump(target) => at = target,
                    Flow::Branch(target) => {
                        pending.push(target);
                        at = next;
                    }
                }
            }
        }
        Ok(())
    }

    /// Decodes the instruction at byte `at`; `false` if it was decoded before.
    fn visit(&mut self, at: u32) -> Result<bool, DecodeError> {
        let dword = usize::try_from(at / 4).unwrap_or(usize::MAX);
        match self.marks.get(dword).copied() {
            None => return Err(DecodeError::Truncated { offset: at }),
            Some(UNSEEN) => {}
            Some(INSIDE) => return Err(DecodeError::IntoInstruction { offset: at }),
            Some(_) => return Ok(false),
        }
        let inst = decode_at(&self.code[dword..], at, self.wave)?;
        let len = inst.words().len();
        if self.marks[dword..dword + len].iter().any(|&m| m != UNSEEN) {
            return Err(DecodeError::IntoInstruction { offset: at });
        }
        self.marks[dword] = u32::try_from(self.found.len()).unwrap_or(INSIDE);
        self.marks[dword + 1..dword + len].fill(INSIDE);
        self.found.push(inst);
        Ok(true)
    }

    /// The flow after the instruction just decoded, resolving far jumps.
    fn flow_of_last(&mut self) -> Result<Flow, DecodeError> {
        let inst = self
            .found
            .last()
            .ok_or(DecodeError::CodeSize { bytes: 0 })?;
        let raw = match local_flow(inst) {
            RawFlow::Stop if is_setpc(inst) => {
                self.far_jump(inst).map_or(RawFlow::Stop, RawFlow::Jump)
            }
            raw => raw,
        };
        let flow = raw.checked(inst.offset, self.code.len() * 4)?;
        if let (Flow::Jump(target), true) = (flow, is_setpc(inst)) {
            let at = inst.offset;
            self.far_jumps.push((at, target));
        }
        Ok(flow)
    }

    /// The decoded instruction that ends at byte `at`, if any.
    fn ending_at(&self, at: u32) -> Option<&Instruction> {
        let dword = usize::try_from(at / 4).ok()?;
        (1..=super::MAX_WORDS.min(dword)).find_map(|back| {
            let mark = *self.marks.get(dword - back)?;
            let inst = self.found.get(usize::try_from(mark).ok()?)?;
            (inst.next_offset() == at).then_some(inst)
        })
    }

    /// The target of a far jump ending in `setpc`, as a byte offset.
    fn far_jump(&self, setpc: &Instruction) -> Option<i64> {
        let pair = match setpc.fields {
            Fields::Salu(Salu {
                src: [Some(Operand::Sgpr(r)), _],
                ..
            }) => r.first,
            _ => return None,
        };
        let mut delta = None;
        let mut at = setpc.offset;
        for _ in 0..FAR_JUMP_WINDOW {
            let prev = self.ending_at(at)?;
            at = prev.offset;
            // Other instructions may sit between the pattern's parts.
            let Fields::Salu(s) = prev.fields else {
                continue;
            };
            let dst = match s.dst {
                Some(Operand::Sgpr(r)) => Some(r.first),
                _ => None,
            };
            let code = (prev.encoding, prev.op.code);
            let add_sub = prev.encoding == Encoding::Sop2
                && matches!(prev.op.code, SOP2_ADD_U32 | SOP2_SUB_U32);
            if add_sub && delta.is_none() && dst == Some(pair) && is_add_literal(&s, pair) {
                // The low dword of a signed 64-bit offset: a backward jump
                // adds a negative one (its high dword is -1).
                let Some(Operand::Literal(lit)) = s.src[1] else {
                    return None;
                };
                let lit = i64::from(i32::from_ne_bytes(lit.to_ne_bytes()));
                delta = Some(if code.1 == SOP2_ADD_U32 { lit } else { -lit });
            } else if code == (Encoding::Sop1, SOP1_GETPC) && dst == Some(pair) {
                // s_getpc_b64 yields the address of the instruction after it.
                return Some(i64::from(prev.next_offset()) + delta?);
            }
        }
        None
    }
}

/// `s_add_u32 sN, sN, literal` or `s_sub_u32 sN, sN, literal`.
fn is_add_literal(s: &Salu, pair: u8) -> bool {
    matches!(s.src, [Some(Operand::Sgpr(r)), Some(Operand::Literal(_))] if r.first == pair)
}

fn is_setpc(inst: &Instruction) -> bool {
    inst.encoding == Encoding::Sop1 && inst.op.code == SOP1_SETPC
}

/// [`Flow`] with targets as signed byte offsets, before they are checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawFlow {
    Next,
    Stop,
    Jump(i64),
    Branch(i64),
}

impl RawFlow {
    /// The flow, with every target inside the `bytes` of code.
    fn checked(self, offset: u32, bytes: usize) -> Result<Flow, DecodeError> {
        let check = |target: i64| {
            u32::try_from(target)
                .ok()
                .filter(|&t| usize::try_from(t).is_ok_and(|t| t < bytes))
                .ok_or(DecodeError::BranchOutside { offset, target })
        };
        Ok(match self {
            RawFlow::Next => Flow::Next,
            RawFlow::Stop => Flow::Stop,
            RawFlow::Jump(t) => Flow::Jump(check(t)?),
            RawFlow::Branch(t) => Flow::Branch(check(t)?),
        })
    }
}

/// Control flow from the instruction alone (far jumps end their path).
fn local_flow(inst: &Instruction) -> RawFlow {
    let target = |imm: u16| {
        let delta = 4 * i64::from(i16::from_ne_bytes(imm.to_ne_bytes()));
        i64::from(inst.next_offset()) + delta
    };
    match (inst.op.shape, inst.fields) {
        (Shape::Sopp(SoppForm::End), _) => RawFlow::Stop,
        (Shape::Sopp(SoppForm::Branch), Fields::Sopp(Sopp { imm })) => RawFlow::Jump(target(imm)),
        (Shape::Sopp(SoppForm::CondBranch), Fields::Sopp(Sopp { imm }))
        | (Shape::Sopk(SopkForm::Call | SopkForm::LoopBranch), Fields::Sopk(Sopk { imm, .. })) => {
            RawFlow::Branch(target(imm))
        }
        _ if inst.encoding == Encoding::Sop1 && matches!(inst.op.code, SOP1_SETPC | SOP1_RFE) => {
            RawFlow::Stop
        }
        _ => RawFlow::Next,
    }
}
