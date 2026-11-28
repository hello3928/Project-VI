//! GFX10 (RDNA 2) machine code: instruction words to typed instructions.
//!
//! [`decode_at`] decodes one instruction; [`Program::decode`] decodes every
//! instruction reachable from offset 0 by following control flow, because
//! the console compiler stores data (constant tables, hashes) in the code
//! region after the program's end. [`Instruction::text`] prints LLVM-style
//! assembly. Encodings by the top bits of the first dword:
//!
//! ```text
//! 0xxxxxxx  VOP2; 0111111 VOP1; 0111110 VOPC
//! 10        SOP2; 1011 SOPK; 101111101 SOP1; 101111110 SOPC; 101111111 SOPP
//! 110010 VINTRP  110011000 VOP3P  110101 VOP3  110110 DS  110111 FLAT
//! 111000 MUBUF   111010 MTBUF  111100 MIMG  111101 SMEM  111110 EXP
//! ```
//!
//! The decoder relies only on the opcode tables (`shape`); it does not
//! interpret what an instruction computes.

mod decode;
mod fields;
pub mod operand;
mod program;
pub mod shape;
mod table_memory;
mod table_scalar;
mod table_vector;
mod text;
mod valu;

#[cfg(test)]
pub(crate) mod encode;
#[cfg(test)]
mod tests;

pub use decode::decode_at;
pub use fields::{
    Buffer, Cache, Dpp8, Dpp16, Ds, Exp, Fields, Flat, Image, ImageAddress, Salu, Sdwa, Smem, Sopk,
    Sopp, Valu, ValuExt, ValuMods, Vintrp,
};
pub use operand::{InlineFloat, NamedReg, Operand, RegRange, SpecialSource};
pub use program::{Flow, MAX_CODE_BYTES, Program};
pub use shape::{OpInfo, Shape};

/// The instruction encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Encoding {
    /// Scalar ALU, two sources.
    Sop2,
    /// Scalar ALU with a 16-bit immediate.
    Sopk,
    /// Scalar ALU, one source.
    Sop1,
    /// Scalar compare.
    Sopc,
    /// Scalar program control.
    Sopp,
    /// Scalar memory.
    Smem,
    /// Vector ALU, two sources (32-bit form).
    Vop2,
    /// Vector ALU, one source (32-bit form).
    Vop1,
    /// Vector compare (32-bit form).
    Vopc,
    /// Vector ALU, 64-bit form.
    Vop3,
    /// Packed vector ALU.
    Vop3p,
    /// Vector interpolation.
    Vintrp,
    /// LDS and GDS.
    Ds,
    /// Untyped buffer memory.
    Mubuf,
    /// Typed buffer memory.
    Mtbuf,
    /// Image memory.
    Mimg,
    /// Flat memory.
    Flat,
    /// Global memory (the FLAT encoding, global segment).
    Global,
    /// Scratch memory (the FLAT encoding, scratch segment).
    Scratch,
    /// Export.
    Exp,
}

/// Lanes per wave; sizes lane masks (VCC, EXEC, compare results).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaveSize {
    /// 32 lanes: masks are one dword.
    Wave32,
    /// 64 lanes: masks are two dwords.
    Wave64,
}

impl WaveSize {
    /// Dwords of a lane mask.
    #[must_use]
    pub const fn mask_dwords(self) -> u8 {
        match self {
            WaveSize::Wave32 => 1,
            WaveSize::Wave64 => 2,
        }
    }
}

/// The most dwords one instruction takes (MIMG with three NSA dwords).
pub const MAX_WORDS: usize = 5;

/// One decoded instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    /// Byte offset in the program.
    pub offset: u32,
    /// The encoding the instruction uses.
    pub encoding: Encoding,
    /// The opcode's table entry. For VOP3 forms of VOP1, VOP2 and VOPC
    /// opcodes, the entry of the 32-bit table.
    pub op: &'static OpInfo,
    /// The operands.
    pub fields: Fields,
    words: [u32; MAX_WORDS],
    len: u8,
}

impl Instruction {
    /// Every dword of the instruction, including literals and extra dwords.
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words[..usize::from(self.len)]
    }

    /// Size in bytes.
    #[must_use]
    pub fn size(&self) -> u32 {
        4 * u32::from(self.len)
    }

    /// Byte offset of the next instruction.
    #[must_use]
    pub fn next_offset(&self) -> u32 {
        self.offset + self.size()
    }

    /// The opcode's name (`v_add_f32`).
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.op.name
    }
}

/// Why code does not decode.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DecodeError {
    /// The instruction runs past the end of the code.
    #[error("instruction at {offset:#x} runs past the end of the code")]
    Truncated {
        /// Byte offset of the instruction.
        offset: u32,
    },
    /// The first dword matches no encoding.
    #[error("unknown encoding {word:#010x} at {offset:#x}")]
    UnknownEncoding {
        /// Byte offset of the instruction.
        offset: u32,
        /// Its first dword.
        word: u32,
    },
    /// The opcode is not in the encoding's table.
    #[error("unknown {encoding:?} opcode {opcode:#x} at {offset:#x}")]
    UnknownOpcode {
        /// Byte offset of the instruction.
        offset: u32,
        /// The encoding.
        encoding: Encoding,
        /// The opcode field.
        opcode: u16,
    },
    /// An operand field holds a reserved code.
    #[error("reserved operand code {code} at {offset:#x}")]
    ReservedOperand {
        /// Byte offset of the instruction.
        offset: u32,
        /// The code.
        code: u16,
    },
    /// The fields are not a valid form of the opcode.
    #[error("invalid form at {offset:#x}: {what}")]
    InvalidForm {
        /// Byte offset of the instruction.
        offset: u32,
        /// What is wrong.
        what: &'static str,
    },
    /// The code is not a whole number of dwords, or larger than [`MAX_CODE_BYTES`].
    #[error("code of {bytes} bytes is not a whole number of dwords up to the limit")]
    CodeSize {
        /// Code size in bytes.
        bytes: usize,
    },
    /// A branch leaves the code.
    #[error("branch at {offset:#x} targets {target:#x}, outside the code")]
    BranchOutside {
        /// Byte offset of the branch.
        offset: u32,
        /// The target, as a signed byte offset.
        target: i64,
    },
    /// The walk over the program took more steps than its bound (two per
    /// code dword); it cannot, so this is a decoder bug.
    #[error("the walk over the program exceeded its step bound")]
    WalkLimit,
    /// Control flow reaches the middle of an instruction.
    #[error("control flow reaches {offset:#x}, inside an instruction")]
    IntoInstruction {
        /// The byte offset reached.
        offset: u32,
    },
}

/// The table entry of `opcode` in `encoding`; `None` if it has none.
#[must_use]
pub fn lookup(encoding: Encoding, opcode: u16) -> Option<&'static OpInfo> {
    let (table, code) = table_for(encoding, opcode)?;
    table
        .binary_search_by_key(&code, |o| o.code)
        .ok()
        .and_then(|i| table.get(i))
}

/// The table holding `opcode` of `encoding`, and the opcode within it.
fn table_for(encoding: Encoding, opcode: u16) -> Option<(&'static [OpInfo], u16)> {
    use {table_memory as m, table_scalar as s, table_vector as v};
    Some(match encoding {
        Encoding::Sop2 => (s::SOP2, opcode),
        Encoding::Sopk => (s::SOPK, opcode),
        Encoding::Sop1 => (s::SOP1, opcode),
        Encoding::Sopc => (s::SOPC, opcode),
        Encoding::Sopp => (s::SOPP, opcode),
        Encoding::Smem => (s::SMEM, opcode),
        Encoding::Vop2 => (v::VOP2, opcode),
        Encoding::Vop1 => (v::VOP1, opcode),
        Encoding::Vopc => (v::VOPC, opcode),
        // VOP3 also encodes the VOPC, VOP2 and VOP1 opcodes at fixed bases.
        Encoding::Vop3 => match opcode {
            0x000..0x100 => (v::VOPC, opcode),
            0x100..0x140 => (v::VOP2, opcode - 0x100),
            0x180..0x200 => (v::VOP1, opcode - 0x180),
            _ => (v::VOP3, opcode),
        },
        Encoding::Vop3p => (v::VOP3P, opcode),
        Encoding::Vintrp => (v::VINTRP, opcode),
        Encoding::Ds => (m::DS, opcode),
        Encoding::Mubuf => (m::MUBUF, opcode),
        Encoding::Mtbuf => (m::MTBUF, opcode),
        Encoding::Mimg => (m::MIMG, opcode),
        Encoding::Flat => (m::FLAT, opcode),
        Encoding::Global => (m::GLOBAL, opcode),
        Encoding::Scratch => (m::SCRATCH, opcode),
        Encoding::Exp => return None,
    })
}

/// Every table, with the encoding whose opcodes it lists (VOP3 lists only
/// its own opcodes; it also takes the VOP1, VOP2 and VOPC ones).
#[must_use]
pub fn tables() -> [(Encoding, &'static [OpInfo]); 19] {
    use {table_memory as m, table_scalar as s, table_vector as v};
    [
        (Encoding::Sop2, s::SOP2),
        (Encoding::Sopk, s::SOPK),
        (Encoding::Sop1, s::SOP1),
        (Encoding::Sopc, s::SOPC),
        (Encoding::Sopp, s::SOPP),
        (Encoding::Smem, s::SMEM),
        (Encoding::Vop2, v::VOP2),
        (Encoding::Vop1, v::VOP1),
        (Encoding::Vopc, v::VOPC),
        (Encoding::Vop3, v::VOP3),
        (Encoding::Vop3p, v::VOP3P),
        (Encoding::Vintrp, v::VINTRP),
        (Encoding::Ds, m::DS),
        (Encoding::Mubuf, m::MUBUF),
        (Encoding::Mtbuf, m::MTBUF),
        (Encoding::Mimg, m::MIMG),
        (Encoding::Flat, m::FLAT),
        (Encoding::Global, m::GLOBAL),
        (Encoding::Scratch, m::SCRATCH),
    ]
}

/// Bits `lo..lo + width` of `word`.
pub(crate) const fn bits(word: u32, lo: u32, width: u32) -> u32 {
    (word >> lo) & ((1 << width) - 1)
}

/// Bits `lo..lo + width` (at most 8) of `word`, as a byte.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the value is masked to at most 8 bits"
)]
pub(crate) const fn bits8(word: u32, lo: u32, width: u32) -> u8 {
    debug_assert!(width <= 8);
    bits(word, lo, width) as u8
}

/// Bits `lo..lo + width` (at most 16) of `word`, as a u16.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the value is masked to at most 16 bits"
)]
pub(crate) const fn bits16(word: u32, lo: u32, width: u32) -> u16 {
    debug_assert!(width <= 16);
    bits(word, lo, width) as u16
}

/// Bit `n` of `word`.
pub(crate) const fn bit(word: u32, n: u32) -> bool {
    (word >> n) & 1 != 0
}
