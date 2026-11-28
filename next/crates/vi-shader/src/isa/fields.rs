//! The decoded operand fields of each encoding family.
//!
//! Register operands carry their size in dwords, from the opcode's shape and,
//! for lane masks, the wave size. Implicit operands that the 32-bit vector
//! forms read or write (VCC as a carry or a compare result, EXEC for
//! `v_cmpx`) appear as operands too, so the VOP2 and VOP3 forms of an opcode
//! decode to the same operands.

use super::Operand;

/// Cache policy bits of memory instructions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Cache {
    /// Globally coherent (atomics: return the old value).
    pub glc: bool,
    /// System level coherent.
    pub slc: bool,
    /// Device level coherent.
    pub dlc: bool,
}

/// The operands of an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fields {
    /// SOP1, SOP2, SOPC.
    Salu(Salu),
    /// SOPK.
    Sopk(Sopk),
    /// SOPP.
    Sopp(Sopp),
    /// SMEM.
    Smem(Smem),
    /// VOP1, VOP2, VOPC, VOP3, VOP3P.
    Valu(Valu),
    /// VINTRP.
    Vintrp(Vintrp),
    /// DS.
    Ds(Ds),
    /// MUBUF, MTBUF.
    Buffer(Buffer),
    /// MIMG.
    Image(Image),
    /// FLAT, GLOBAL, SCRATCH.
    Flat(Flat),
    /// EXP.
    Exp(Exp),
}

/// Scalar ALU operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Salu {
    /// SDST, if the opcode writes one.
    pub dst: Option<Operand>,
    /// SSRC0 and SSRC1, as the opcode reads them.
    pub src: [Option<Operand>; 2],
}

/// SOPK operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sopk {
    /// The SDST field as a register, written or read (see the opcode's form).
    pub reg: Option<Operand>,
    /// SIMM16.
    pub imm: u16,
    /// The literal of `s_setreg_imm32_b32`.
    pub literal: Option<u32>,
}

/// SOPP operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sopp {
    /// SIMM16: a branch offset in dwords, wait counts, a message...
    pub imm: u16,
}

/// SMEM operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smem {
    /// SDATA: loaded, stored or the atomic operand; an immediate for probes.
    pub data: Option<Operand>,
    /// SBASE: an address pair or a buffer resource.
    pub base: Option<Operand>,
    /// The signed 21-bit byte offset.
    pub offset: i32,
    /// SOFFSET, added to `offset`; `None` when it is `null`.
    pub soffset: Option<Operand>,
    /// GLC and DLC (SMEM has no SLC).
    pub cache: Cache,
}

/// Source modifiers and output controls of vector ALU instructions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ValuMods {
    /// Bit i negates source i (VOP3P: the low half).
    pub neg: u8,
    /// Bit i takes the absolute value of source i.
    pub abs: u8,
    /// VOP3P: bit i negates the high half of source i.
    pub neg_hi: u8,
    /// VOP3: bits 0-2 pick the high half of a 16-bit source, bit 3 of the
    /// destination. VOP3P: the half each source's low result lane reads.
    pub opsel: u8,
    /// VOP3P: the half each source's high result lane reads.
    pub opsel_hi: u8,
    /// Clamp the result.
    pub clamp: bool,
    /// Output modifier: 0 none, 1 ×2, 2 ×4, 3 ÷2.
    pub omod: u8,
}

/// SDWA controls: sub-dword selects of the sources and destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sdwa {
    /// Destination select: 0-3 a byte, 4-5 a word, 6 the dword.
    pub dst_sel: u8,
    /// The rest of the destination: 0 zeros, 1 sign extension, 2 preserved.
    pub dst_unused: u8,
    /// Source selects, as `dst_sel`.
    pub src_sel: [u8; 2],
    /// Bit i sign-extends source i.
    pub sext: u8,
}

/// DPP16 controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dpp16 {
    /// The 9-bit lane permutation (`quad_perm`, row shifts, ...).
    pub ctrl: u16,
    /// Rows written.
    pub row_mask: u8,
    /// Banks written.
    pub bank_mask: u8,
    /// Out-of-range lanes read 0 instead of disabling the write.
    pub bound_ctrl: bool,
    /// Fetch inactive lanes.
    pub fi: bool,
}

/// DPP8 controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dpp8 {
    /// Eight 3-bit lane selects, lane 0 in the low bits.
    pub sel: u32,
    /// Fetch inactive lanes.
    pub fi: bool,
}

/// The extension dword of a 32-bit vector form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValuExt {
    /// Sub-dword addressing.
    Sdwa(Sdwa),
    /// Data-parallel primitives within rows of 16 lanes.
    Dpp16(Dpp16),
    /// Data-parallel primitives within groups of 8 lanes.
    Dpp8(Dpp8),
}

/// Vector ALU operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Valu {
    /// The destination: VGPRs, an SGPR or a lane mask.
    pub dst: Option<Operand>,
    /// The scalar destination of VOP3B (carry-out, `v_div_scale` flags);
    /// VCC in the VOP2 form.
    pub sdst: Option<Operand>,
    /// Sources in operand order, including implicit VCC and a VOP2 literal.
    pub src: [Option<Operand>; 3],
    /// Modifiers.
    pub mods: ValuMods,
    /// SDWA or DPP, for 32-bit forms.
    pub ext: Option<ValuExt>,
}

/// VINTRP operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vintrp {
    /// VDST.
    pub dst: Operand,
    /// The i or j VGPR, or the parameter of `v_interp_mov_f32`.
    pub src: Operand,
    /// The attribute and channel.
    pub attr: Operand,
}

/// DS operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ds {
    /// VDST, for opcodes that return data.
    pub dst: Option<Operand>,
    /// ADDR.
    pub addr: Option<Operand>,
    /// DATA0, DATA1.
    pub data: [Option<Operand>; 2],
    /// OFFSET0 (with OFFSET1, one 16-bit offset unless the opcode has two addresses).
    pub offset0: u8,
    /// OFFSET1.
    pub offset1: u8,
    /// GDS instead of LDS.
    pub gds: bool,
}

/// MUBUF and MTBUF operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag is one bit of the encoding"
)]
pub struct Buffer {
    /// VDATA: loaded, stored or the atomic operand.
    pub data: Option<Operand>,
    /// VADDR: an index, an offset, or both (`idxen` and `offen`).
    pub addr: Option<Operand>,
    /// SRSRC, the buffer resource.
    pub rsrc: Operand,
    /// SOFFSET.
    pub soffset: Operand,
    /// The 12-bit unsigned byte offset.
    pub offset: u16,
    /// VADDR holds a byte offset.
    pub offen: bool,
    /// VADDR holds an index.
    pub idxen: bool,
    /// MTBUF: the 7-bit data format.
    pub format: Option<u8>,
    /// MUBUF: the load goes to LDS.
    pub lds: bool,
    /// A status dword follows the data.
    pub tfe: bool,
    /// Cache policy.
    pub cache: Cache,
}

/// Up to this many address VGPRs in the NSA form.
pub const MAX_NSA_ADDRESSES: usize = 13;

/// The address of an image instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageAddress {
    /// One VGPR range.
    Range(Operand),
    /// One VGPR per address dword (non-sequential addresses).
    Nsa {
        /// The VGPRs, in address order.
        regs: [u8; MAX_NSA_ADDRESSES],
        /// How many are used.
        len: u8,
    },
}

/// MIMG operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag is one bit of the encoding"
)]
pub struct Image {
    /// VDATA: loaded, stored or the atomic operand.
    pub data: Operand,
    /// VADDR.
    pub addr: ImageAddress,
    /// SRSRC: the image resource (8 dwords, 4 with `r128`).
    pub rsrc: Operand,
    /// SSAMP, for opcodes that sample.
    pub sampler: Option<Operand>,
    /// Channels read or written.
    pub dmask: u8,
    /// Dimension: 0 1D, 1 2D, 2 3D, 3 cube, 4 1D array, 5 2D array, 6 2D
    /// MSAA, 7 2D MSAA array.
    pub dim: u8,
    /// Unnormalized coordinates.
    pub unorm: bool,
    /// A 128-bit resource.
    pub r128: bool,
    /// 16-bit addresses.
    pub a16: bool,
    /// 16-bit data.
    pub d16: bool,
    /// A status dword follows the data.
    pub tfe: bool,
    /// LOD warning enable (a status dword follows the data).
    pub lwe: bool,
    /// Cache policy.
    pub cache: Cache,
}

/// FLAT, GLOBAL and SCRATCH operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Flat {
    /// VDST: loaded, or an atomic's result with GLC.
    pub dst: Option<Operand>,
    /// VADDR: a 64-bit address, or a 32-bit offset from SADDR.
    pub addr: Option<Operand>,
    /// DATA: stored, or the atomic operand.
    pub data: Option<Operand>,
    /// SADDR (GLOBAL, SCRATCH); `None` when it is `off`.
    pub saddr: Option<Operand>,
    /// The byte offset: 12-bit signed (GLOBAL, SCRATCH), 11-bit unsigned (FLAT).
    pub offset: i16,
    /// The load goes to LDS.
    pub lds: bool,
    /// Cache policy.
    pub cache: Cache,
}

/// EXP operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exp {
    /// Target: 0-7 MRT, 8 depth, 9 null, 12-16 positions, 20 primitive,
    /// 32-63 parameters.
    pub target: u8,
    /// The enable mask (one bit per channel; with `compr`, bits 0 and 2
    /// enable the two packed dwords).
    pub en: u8,
    /// The four source VGPRs, `None` when disabled.
    pub src: [Option<Operand>; 4],
    /// Two 16-bit values per dword.
    pub compr: bool,
    /// The last export of its kind.
    pub done: bool,
    /// Valid mask (pixel exports).
    pub vm: bool,
}
