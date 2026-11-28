//! What each opcode's operands are: the data the decoder reads fields by.
//!
//! Every opcode of every encoding family has one [`OpInfo`] in the tables
//! (`table_*.rs`): its number, its name and its [`Shape`], which says which
//! fields hold operands and how many dwords each register operand covers.
//! The decoder never looks at an opcode's name; everything it needs is here.

/// The size of a register operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Width {
    /// A fixed number of dwords.
    Dwords(u8),
    /// A lane mask: one dword in wave32, two in wave64.
    LaneMask,
}

impl Width {
    /// Dwords the operand covers when a lane mask is `mask_dwords` dwords.
    #[must_use]
    pub const fn dwords(self, mask_dwords: u8) -> u8 {
        match self {
            Width::Dwords(n) => n,
            Width::LaneMask => mask_dwords,
        }
    }
}

/// One dword.
pub const D1: Width = Width::Dwords(1);
/// Two dwords.
pub const D2: Width = Width::Dwords(2);
/// Four dwords.
pub const D4: Width = Width::Dwords(4);
/// A lane mask.
pub const LM: Width = Width::LaneMask;

/// One opcode of one encoding family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpInfo {
    /// The opcode field's value.
    pub code: u16,
    /// AMD's name, lower case (`v_add_f32`).
    pub name: &'static str,
    /// Its operands.
    pub shape: Shape,
}

/// The operands of an opcode, by encoding family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// SOP1, SOP2, SOPC.
    Salu(SaluShape),
    /// SOPK.
    Sopk(SopkForm),
    /// SOPP.
    Sopp(SoppForm),
    /// SMEM.
    Smem(SmemShape),
    /// VOP1, VOP2, VOPC, VOP3, VOP3P.
    Valu(ValuShape),
    /// VINTRP.
    Vintrp(VintrpForm),
    /// DS.
    Ds(DsShape),
    /// MUBUF, MTBUF.
    Buffer(BufferShape),
    /// MIMG.
    Image(ImageShape),
    /// FLAT, GLOBAL, SCRATCH.
    Flat(FlatShape),
    /// EXP.
    Exp,
}

/// The one EXP opcode.
pub(crate) static EXP: OpInfo = op(0, "exp", Shape::Exp);

/// Scalar ALU operand sizes in dwords; 0: the operand is absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SaluShape {
    /// SDST.
    pub dst: u8,
    /// SSRC0, SSRC1.
    pub src: [u8; 2],
}

/// What the SDST and SIMM16 fields of a SOPK opcode are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SopkForm {
    /// `s_movk_i32 sdst, imm`: SDST written.
    DstImm,
    /// `s_cmpk_eq_i32 ssrc, imm`, `s_waitcnt_vscnt ssrc, imm`: SDST read.
    SrcImm,
    /// `s_getreg_b32 sdst, hwreg(...)`.
    GetReg,
    /// `s_setreg_b32 hwreg(...), ssrc`.
    SetReg,
    /// `s_setreg_imm32_b32 hwreg(...), literal`: a literal dword follows.
    SetRegImm32,
    /// `s_version imm`: no register.
    Imm,
    /// `s_call_b64 sdst[2], target`: a branch that saves the return address.
    Call,
    /// `s_subvector_loop_begin sdst, target`: a conditional branch.
    LoopBranch,
}

/// What the SIMM16 field of a SOPP opcode is, and how control flows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoppForm {
    /// No operand (`s_barrier`).
    None,
    /// A plain 16-bit immediate (`s_nop`, `s_sleep`, `s_clause`...).
    Imm,
    /// `s_waitcnt` counters.
    Waitcnt,
    /// `s_sendmsg` message.
    Sendmsg,
    /// Unconditional relative branch.
    Branch,
    /// Conditional relative branch.
    CondBranch,
    /// The end of the program.
    End,
}

/// What an SMEM opcode does with its fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmemKind {
    /// SDATA is loaded from SBASE + offsets.
    Load,
    /// SDATA is stored.
    Store,
    /// SDATA is the operand, and the result with GLC.
    Atomic,
    /// No operand (`s_dcache_inv`).
    NoOperand,
    /// SDATA only: a 64-bit time (`s_memtime`) or the wave id.
    DataOnly,
    /// SDATA is a 7-bit immediate (`s_atc_probe`).
    Probe,
    /// SBASE and offsets only (`s_dcache_discard`).
    AddressOnly,
}

/// SMEM operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmemShape {
    /// What the opcode does.
    pub kind: SmemKind,
    /// SDATA dwords.
    pub data: u8,
    /// SBASE dwords: 2 (an address) or 4 (a buffer resource).
    pub base: u8,
}

/// What the destination of a vector ALU opcode is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValuDst {
    /// No destination (`v_nop`).
    None,
    /// VGPRs.
    Vgpr(u8),
    /// One SGPR (`v_readlane_b32`).
    Sgpr,
    /// A lane mask: VCC in VOPC, SDST in VOP3 (compares).
    Mask,
    /// EXEC (`v_cmpx_*`).
    Exec,
}

/// Flags of a vector ALU opcode ([`ValuShape::flags`]).
pub mod valu_flags {
    /// VOP3B: bits 14:8 are a scalar destination (carry-out, `v_div_scale`
    /// flags); in VOP2 that destination is VCC.
    pub const SDST: u16 = 1 << 0;
    /// The last source is a lane mask: VCC in VOP2, SRC2 in VOP3.
    pub const CARRY_IN: u16 = 1 << 1;
    /// VOP2 only: the literal is the second source (`v_fmamk_f32`).
    pub const MK: u16 = 1 << 2;
    /// VOP2 only: the literal is the third source (`v_fmaak_f32`).
    pub const AK: u16 = 1 << 3;
    /// VOP3 interpolation: SRC0 holds an attribute.
    pub const INTERP: u16 = 1 << 4;
    /// VOP3P with two 16-bit halves (`v_pk_*`): `op_sel_hi` defaults to all set.
    pub const PACKED: u16 = 1 << 5;
    /// No operands (`v_nop`); the fields are ignored.
    pub const NO_OPERANDS: u16 = 1 << 6;
    /// The opcode has a 32-bit form (VOP1, VOP2, VOPC) as well as VOP3.
    pub const HAS_E32: u16 = 1 << 7;
}

/// Vector ALU operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValuShape {
    /// The destination.
    pub dst: ValuDst,
    /// Source widths, in operand order.
    pub src: [Width; 3],
    /// Sources used, including implicit VCC and a VOP2 literal.
    pub sources: u8,
    /// [`valu_flags`].
    pub flags: u16,
}

impl ValuShape {
    /// Whether `flag` ([`valu_flags`]) is set.
    #[must_use]
    pub const fn has(&self, flag: u16) -> bool {
        self.flags & flag != 0
    }
}

/// VINTRP opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VintrpForm {
    /// `v_interp_p1_f32 vdst, vi, attr`.
    P1,
    /// `v_interp_p2_f32 vdst, vj, attr` (VDST is also read).
    P2,
    /// `v_interp_mov_f32 vdst, p10|p20|p0, attr`.
    Mov,
}

/// DS operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsShape {
    /// ADDR is used.
    pub addr: bool,
    /// DATA0, DATA1 used (0 to 2).
    pub data: u8,
    /// Dwords of each data operand.
    pub data_dwords: u8,
    /// Dwords returned in VDST; 0: no return.
    pub ret: u8,
    /// Two addresses: `offset0` and `offset1` apply separately.
    pub pair: bool,
}

/// What a buffer opcode does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferKind {
    /// VDATA is loaded.
    Load,
    /// VDATA is stored.
    Store,
    /// VDATA is the operand, and the result with GLC.
    Atomic,
    /// No data (`buffer_gl0_inv`).
    Invalidate,
}

/// MUBUF and MTBUF operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferShape {
    /// What the opcode does.
    pub kind: BufferKind,
    /// VDATA dwords (without TFE's status dword).
    pub data: u8,
    /// Dwords an atomic returns with GLC.
    pub ret: u8,
}

/// What an image opcode does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageKind {
    /// `image_load*`.
    Load,
    /// `image_store*`.
    Store,
    /// `image_atomic_*`.
    Atomic,
    /// `image_sample*`.
    Sample,
    /// `image_gather4*`: four texels of one channel.
    Gather,
    /// `image_get_lod`.
    GetLod,
    /// `image_get_resinfo`.
    ResInfo,
    /// `image_msaa_load`: four samples of one channel.
    MsaaLoad,
    /// `image_bvh_intersect_ray`.
    Bvh,
    /// `image_bvh64_intersect_ray`.
    Bvh64,
}

/// Extra address operands of an image opcode ([`ImageShape::extras`]).
pub mod image_extras {
    /// `_o`: texel offsets.
    pub const OFFSET: u8 = 1 << 0;
    /// `_b`: LOD bias.
    pub const BIAS: u8 = 1 << 1;
    /// `_c`: depth compare value.
    pub const COMPARE: u8 = 1 << 2;
    /// `_d`, `_cd`: derivatives.
    pub const DERIV: u8 = 1 << 3;
    /// `_l`: explicit LOD.
    pub const LOD: u8 = 1 << 4;
    /// `_cl`: LOD clamp.
    pub const CLAMP: u8 = 1 << 5;
    /// `_mip`: mip level.
    pub const MIP: u8 = 1 << 6;
    /// `_g16`: 16-bit derivatives.
    pub const G16: u8 = 1 << 7;
}

/// MIMG operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageShape {
    /// What the opcode does.
    pub kind: ImageKind,
    /// [`image_extras`].
    pub extras: u8,
}

/// What a FLAT, GLOBAL or SCRATCH opcode does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlatKind {
    /// Loads into VDST.
    Load,
    /// Stores DATA.
    Store,
    /// DATA is the operand, VDST the result with GLC.
    Atomic,
    /// `global_load_dword_addtid`: no VADDR.
    LoadAddtid,
    /// `global_store_dword_addtid`: no VADDR.
    StoreAddtid,
}

/// FLAT operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlatShape {
    /// What the opcode does.
    pub kind: FlatKind,
    /// DATA dwords (loads: VDST dwords).
    pub data: u8,
    /// Dwords an atomic returns with GLC.
    pub ret: u8,
}

/// A table entry.
#[must_use]
pub const fn op(code: u16, name: &'static str, shape: Shape) -> OpInfo {
    OpInfo { code, name, shape }
}

/// A scalar ALU shape.
#[must_use]
pub const fn salu(dst: u8, src0: u8, src1: u8) -> Shape {
    Shape::Salu(SaluShape {
        dst,
        src: [src0, src1],
    })
}

/// An SMEM shape.
#[must_use]
pub const fn smem(kind: SmemKind, data: u8, base: u8) -> Shape {
    Shape::Smem(SmemShape { kind, data, base })
}

/// A vector ALU shape.
#[must_use]
pub const fn valu(dst: ValuDst, src: [Width; 3], sources: u8, flags: u16) -> Shape {
    Shape::Valu(ValuShape {
        dst,
        src,
        sources,
        flags,
    })
}

/// A DS shape.
#[must_use]
pub const fn ds(addr: bool, data: u8, data_dwords: u8, ret: u8, pair: bool) -> Shape {
    Shape::Ds(DsShape {
        addr,
        data,
        data_dwords,
        ret,
        pair,
    })
}

/// A buffer shape.
#[must_use]
pub const fn buffer(kind: BufferKind, data: u8, ret: u8) -> Shape {
    Shape::Buffer(BufferShape { kind, data, ret })
}

/// An image shape.
#[must_use]
pub const fn image(kind: ImageKind, extras: u8) -> Shape {
    Shape::Image(ImageShape { kind, extras })
}

/// A FLAT shape.
#[must_use]
pub const fn flat(kind: FlatKind, data: u8, ret: u8) -> Shape {
    Shape::Flat(FlatShape { kind, data, ret })
}
