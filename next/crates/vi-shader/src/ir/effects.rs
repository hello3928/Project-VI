//! The register dwords each instruction reads and writes, implicit ones
//! included, and what kind of op it is.
//!
//! Operands come from the decoded fields; what the fields do not show is
//! data here: which scalar opcodes read or write SCC, which read their own
//! destination, which read M0, and which are only scheduling hints. Every
//! vector instruction reads EXEC, except `v_readlane_b32` and
//! `v_writelane_b32`, which ignore it.

use super::{BranchOn, IrError, OpClass, Reg};
use crate::isa::shape::{
    BufferKind, FlatKind, ImageKind, Shape, SmemKind, SopkForm, SoppForm, valu_flags,
};
use crate::isa::{
    Buffer, Ds, Fields, Flat, Image, ImageAddress, Instruction, Operand, Salu, SpecialSource, Valu,
    WaveSize,
};

/// Scheduling hints, performance counters and tracing: no effect on results.
const DROPPED: &[&str] = &[
    "s_nop",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_depctr",
    "s_wait_idle",
    "s_inst_prefetch",
    "s_clause",
    "s_setprio",
    "s_sleep",
    "s_ttracedata",
    "s_ttracedata_imm",
    "s_incperflevel",
    "s_decperflevel",
    "s_version",
    "s_code_end",
];

/// Instructions the IR does not express: calls, returns, register-relative
/// scalar moves, sub-vector loops and debugger branches.
const UNSUPPORTED: &[&str] = &[
    "s_rfe_b64",
    "s_call_b64",
    "s_movrels_b32",
    "s_movrels_b64",
    "s_movreld_b32",
    "s_movreld_b64",
    "s_movrelsd_2_b32",
    "s_subvector_loop_begin",
    "s_subvector_loop_end",
    "s_cbranch_cdbgsys",
    "s_cbranch_cdbguser",
    "s_cbranch_cdbgsys_or_user",
    "s_cbranch_cdbgsys_and_user",
];

/// Scalar opcodes that read SCC.
const READS_SCC: &[&str] = &[
    "s_addc_u32",
    "s_subb_u32",
    "s_cselect_b32",
    "s_cselect_b64",
    "s_cmov_b32",
    "s_cmov_b64",
    "s_cmovk_i32",
];

/// Scalar opcodes that read their destination (they may keep it).
const READS_DST: &[&str] = &[
    "s_cmov_b32",
    "s_cmov_b64",
    "s_cmovk_i32",
    "s_bitset0_b32",
    "s_bitset0_b64",
    "s_bitset1_b32",
    "s_bitset1_b64",
    "s_addk_i32",
    "s_mulk_i32",
];

/// The second token of SOP1/SOP2 names that set SCC (a carry, an overflow,
/// or "the result is not zero").
const SCC_STEMS: &[&str] = &[
    "add", "sub", "addc", "subb", "min", "max", "and", "or", "xor", "andn1", "andn2", "orn1",
    "orn2", "nand", "nor", "xnor", "lshl", "lshr", "ashr", "bfe", "absdiff", "lshl1", "lshl2",
    "lshl3", "lshl4", "not", "wqm", "bcnt0", "bcnt1", "quadmask", "abs",
];

/// What an instruction becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// An op of this class.
    Op(OpClass),
    /// A conditional branch: the block's terminator.
    Branch(BranchOn),
    /// Nothing: a hint, an unconditional branch or the program's end.
    Drop,
}

/// An instruction's effects; reused from one instruction to the next.
#[derive(Debug, Default)]
pub(crate) struct Effects {
    pub reads: Vec<Reg>,
    pub writes: Vec<Reg>,
}

/// Fills `out` with the registers `inst` reads and writes, and returns
/// what it becomes. `vgprs` bounds M0-relative moves.
pub(crate) fn effects(
    inst: &Instruction,
    wave: WaveSize,
    vgprs: u16,
    out: &mut Effects,
) -> Result<Kind, IrError> {
    out.reads.clear();
    out.writes.clear();
    let name = inst.name();
    if DROPPED.contains(&name) {
        return Ok(Kind::Drop);
    }
    if UNSUPPORTED.contains(&name) {
        return Err(IrError::Unsupported {
            offset: inst.offset,
            what: name,
        });
    }
    let mut cx = Cx {
        inst,
        wave,
        vgprs,
        out,
    };
    let kind = match inst.fields {
        Fields::Salu(s) => cx.salu(&s)?,
        Fields::Sopk(k) => cx.sopk(k.reg)?,
        Fields::Sopp(_) => cx.sopp()?,
        Fields::Smem(s) => cx.smem(s.data, s.base, s.soffset)?,
        Fields::Valu(v) => cx.valu(&v)?,
        Fields::Vintrp(v) => cx.vintrp(v.dst, v.src)?,
        Fields::Ds(d) => cx.ds(&d)?,
        Fields::Buffer(b) => cx.buffer(&b)?,
        Fields::Image(i) => cx.image(&i)?,
        Fields::Flat(f) => cx.flat(&f)?,
        Fields::Exp(e) => {
            cx.read_all(&e.src)?;
            cx.vector(OpClass::Export)
        }
    };
    dedup(&mut out.reads);
    dedup(&mut out.writes);
    Ok(kind)
}

fn dedup(list: &mut Vec<Reg>) {
    let mut i = 0;
    while i < list.len() {
        if list[..i].contains(&list[i]) {
            list.remove(i);
        } else {
            i += 1;
        }
    }
}

/// The registers of the lane mask starting at `lo` (one in wave32).
pub(crate) fn mask_regs(lo: Reg, wave: WaveSize) -> impl Iterator<Item = Reg> {
    let hi = match wave {
        WaveSize::Wave32 => None,
        WaveSize::Wave64 => lo.next(),
    };
    std::iter::once(lo).chain(hi)
}

struct Cx<'a> {
    inst: &'a Instruction,
    wave: WaveSize,
    vgprs: u16,
    out: &'a mut Effects,
}

impl Cx<'_> {
    fn range_error(&self) -> IrError {
        IrError::RegisterRange {
            offset: self.inst.offset,
        }
    }

    /// Appends the register dwords `op` names to `reads` or `writes`.
    fn regs(&mut self, op: Operand, write: bool) -> Result<(), IrError> {
        let add = |out: &mut Effects, r: Reg| {
            if write {
                out.writes.push(r);
            } else {
                out.reads.push(r);
            }
        };
        match op {
            Operand::Sgpr(_) | Operand::Ttmp(_) | Operand::Named { .. } => {
                let code = op.code().ok_or_else(|| self.range_error())?;
                if code == 125 {
                    return Ok(());
                }
                for i in 0..u16::from(op.count()) {
                    let r = Reg::scalar_code(code + i).ok_or_else(|| self.range_error())?;
                    add(self.out, r);
                }
            }
            Operand::Vgpr(r) => {
                if usize::from(r.first) + usize::from(r.count) > 256 {
                    return Err(self.range_error());
                }
                for i in 0..r.count {
                    add(self.out, Reg::vgpr(r.first + i));
                }
            }
            Operand::Special(s) => {
                let regs: &[Reg] = match s {
                    SpecialSource::Vccz => &[Reg::VCC_LO, Reg::VCC_HI],
                    SpecialSource::Execz => &[Reg::EXEC_LO, Reg::EXEC_HI],
                    SpecialSource::Scc => &[Reg::SCC],
                    SpecialSource::LdsDirect => &[Reg::M0],
                    _ => &[],
                };
                let n = if regs.len() == 2 {
                    usize::from(self.wave.mask_dwords())
                } else {
                    regs.len()
                };
                for &r in regs.iter().take(n) {
                    add(self.out, r);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn read(&mut self, op: Option<Operand>) -> Result<(), IrError> {
        op.map_or(Ok(()), |o| self.regs(o, false))
    }

    fn write(&mut self, op: Option<Operand>) -> Result<(), IrError> {
        op.map_or(Ok(()), |o| self.regs(o, true))
    }

    fn read_all(&mut self, ops: &[Option<Operand>]) -> Result<(), IrError> {
        ops.iter().try_for_each(|&o| self.read(o))
    }

    fn read_exec(&mut self) {
        self.out.reads.extend(mask_regs(Reg::EXEC_LO, self.wave));
    }

    fn write_exec(&mut self) {
        self.out.writes.extend(mask_regs(Reg::EXEC_LO, self.wave));
    }

    /// A vector op: it reads EXEC.
    fn vector(&mut self, class: OpClass) -> Kind {
        self.read_exec();
        Kind::Op(class)
    }

    fn salu(&mut self, s: &Salu) -> Result<Kind, IrError> {
        let name = self.inst.name();
        self.read_all(&s.src)?;
        self.write(s.dst)?;
        if READS_DST.contains(&name) {
            self.read(s.dst)?;
        }
        if READS_SCC.contains(&name) {
            self.out.reads.push(Reg::SCC);
        }
        if name.contains("saveexec") || name.contains("wrexec") {
            self.read_exec();
            self.write_exec();
        }
        if writes_scc(self.inst) {
            self.out.writes.push(Reg::SCC);
        }
        Ok(Kind::Op(match name {
            "s_setpc_b64" => OpClass::IndirectJump,
            "s_swappc_b64" => OpClass::FetchCall,
            _ => OpClass::Scalar,
        }))
    }

    fn sopk(&mut self, reg: Option<Operand>) -> Result<Kind, IrError> {
        let name = self.inst.name();
        let Shape::Sopk(form) = self.inst.op.shape else {
            return Err(IrError::Inconsistent);
        };
        let class = match form {
            SopkForm::DstImm => {
                self.write(reg)?;
                OpClass::Scalar
            }
            SopkForm::SrcImm => {
                self.read(reg)?;
                OpClass::Scalar
            }
            SopkForm::GetReg => {
                self.write(reg)?;
                OpClass::State
            }
            SopkForm::SetReg => {
                self.read(reg)?;
                OpClass::State
            }
            SopkForm::SetRegImm32 | SopkForm::Imm => OpClass::State,
            SopkForm::Call | SopkForm::LoopBranch => {
                return Err(IrError::Unsupported {
                    offset: self.inst.offset,
                    what: name,
                });
            }
        };
        if READS_DST.contains(&name) {
            self.read(reg)?;
        }
        if READS_SCC.contains(&name) {
            self.out.reads.push(Reg::SCC);
        }
        if writes_scc(self.inst) {
            self.out.writes.push(Reg::SCC);
        }
        Ok(Kind::Op(class))
    }

    fn sopp(&mut self) -> Result<Kind, IrError> {
        let name = self.inst.name();
        let Shape::Sopp(form) = self.inst.op.shape else {
            return Err(IrError::Inconsistent);
        };
        let on = match name {
            "s_cbranch_scc0" => BranchOn::Scc0,
            "s_cbranch_scc1" => BranchOn::Scc1,
            "s_cbranch_vccz" => BranchOn::Vccz,
            "s_cbranch_vccnz" => BranchOn::Vccnz,
            "s_cbranch_execz" => BranchOn::Execz,
            "s_cbranch_execnz" => BranchOn::Execnz,
            "s_sendmsg" | "s_sendmsghalt" => {
                self.out.reads.push(Reg::M0);
                return Ok(Kind::Op(OpClass::Message));
            }
            "s_barrier" => return Ok(Kind::Op(OpClass::Barrier)),
            _ => {
                return Ok(match form {
                    SoppForm::End | SoppForm::Branch => Kind::Drop,
                    SoppForm::CondBranch => {
                        return Err(IrError::Unsupported {
                            offset: self.inst.offset,
                            what: name,
                        });
                    }
                    _ => Kind::Op(OpClass::State),
                });
            }
        };
        Ok(Kind::Branch(on))
    }

    fn smem(
        &mut self,
        data: Option<Operand>,
        base: Option<Operand>,
        soffset: Option<Operand>,
    ) -> Result<Kind, IrError> {
        let Shape::Smem(s) = self.inst.op.shape else {
            return Err(IrError::Inconsistent);
        };
        self.read(base)?;
        self.read(soffset)?;
        match s.kind {
            SmemKind::Load | SmemKind::DataOnly => self.write(data)?,
            SmemKind::Store => self.read(data)?,
            SmemKind::Atomic => {
                self.read(data)?;
                if smem_glc(self.inst) {
                    self.write(data.map(|d| atomic_return(d, self.inst.name())))?;
                }
            }
            SmemKind::NoOperand | SmemKind::Probe | SmemKind::AddressOnly => {}
        }
        Ok(Kind::Op(OpClass::ScalarMemory))
    }

    fn valu(&mut self, v: &Valu) -> Result<Kind, IrError> {
        let Shape::Valu(shape) = self.inst.op.shape else {
            return Err(IrError::Inconsistent);
        };
        if shape.has(valu_flags::NO_OPERANDS) {
            return Ok(Kind::Drop);
        }
        let name = self.inst.name();
        let (src_rel, dst_rel) = match name {
            "v_movrels_b32" => (true, false),
            "v_movreld_b32" => (false, true),
            "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => (true, true),
            _ => (false, false),
        };
        for (i, &s) in v.src.iter().enumerate() {
            if i == 0 && src_rel {
                self.relative(s, false)?;
            } else {
                self.read(s)?;
            }
        }
        if dst_rel {
            self.relative(v.dst, true)?;
        } else {
            self.write(v.dst)?;
        }
        self.write(v.sdst)?;
        match name {
            "v_swap_b32" => {
                self.write(v.src[0])?;
                self.read(v.dst)?;
            }
            "v_swaprel_b32" => {
                self.relative(v.src[0], true)?;
                self.relative(v.dst, false)?;
            }
            _ => {}
        }
        let interp = shape.has(valu_flags::INTERP);
        if interp || src_rel || dst_rel {
            self.out.reads.push(Reg::M0);
        }
        if matches!(name, "v_readlane_b32" | "v_writelane_b32") {
            return Ok(Kind::Op(OpClass::Vector));
        }
        Ok(self.vector(if interp {
            OpClass::Interp
        } else {
            OpClass::Vector
        }))
    }

    /// `v[base + m0]` for any M0 that stays inside the program's VGPRs.
    fn relative(&mut self, op: Option<Operand>, write: bool) -> Result<(), IrError> {
        let Some(Operand::Vgpr(r)) = op else {
            return Err(self.range_error());
        };
        let end = self.vgprs.min(256);
        if u16::from(r.first) >= end {
            return Err(self.range_error());
        }
        for n in u16::from(r.first)..end {
            let reg = Reg::vgpr(u8::try_from(n).map_err(|_| self.range_error())?);
            if write {
                self.out.writes.push(reg);
            } else {
                self.out.reads.push(reg);
            }
        }
        Ok(())
    }

    fn vintrp(&mut self, dst: Operand, src: Operand) -> Result<Kind, IrError> {
        self.regs(src, false)?;
        if self.inst.name().starts_with("v_interp_p2") {
            self.regs(dst, false)?;
        }
        self.regs(dst, true)?;
        self.out.reads.push(Reg::M0);
        Ok(self.vector(OpClass::Interp))
    }

    fn ds(&mut self, d: &Ds) -> Result<Kind, IrError> {
        let name = self.inst.name();
        self.read(d.addr)?;
        self.read_all(&d.data)?;
        self.write(d.dst)?;
        if d.gds
            || name.starts_with("ds_gws")
            || name.contains("addtid")
            || matches!(name, "ds_ordered_count" | "ds_append" | "ds_consume")
        {
            self.out.reads.push(Reg::M0);
        }
        Ok(self.vector(OpClass::Lds))
    }

    fn buffer(&mut self, b: &Buffer) -> Result<Kind, IrError> {
        let Shape::Buffer(s) = self.inst.op.shape else {
            return Err(IrError::Inconsistent);
        };
        if b.offen || b.idxen {
            self.read(b.addr)?;
        }
        self.regs(b.rsrc, false)?;
        self.regs(b.soffset, false)?;
        if b.lds {
            self.out.reads.push(Reg::M0);
        }
        match s.kind {
            BufferKind::Load if !b.lds => self.write(b.data)?,
            BufferKind::Store => self.read(b.data)?,
            BufferKind::Atomic => {
                self.read(b.data)?;
                if b.cache.glc {
                    self.write(b.data.map(|d| first_dwords(d, s.ret)))?;
                }
            }
            BufferKind::Load | BufferKind::Invalidate => {}
        }
        Ok(self.vector(OpClass::VectorMemory))
    }

    fn image(&mut self, i: &Image) -> Result<Kind, IrError> {
        let Shape::Image(s) = self.inst.op.shape else {
            return Err(IrError::Inconsistent);
        };
        match i.addr {
            ImageAddress::Range(a) => self.regs(a, false)?,
            ImageAddress::Nsa { regs, len } => {
                for &r in regs.get(..usize::from(len)).unwrap_or(&[]) {
                    self.out.reads.push(Reg::vgpr(r));
                }
            }
        }
        self.regs(i.rsrc, false)?;
        self.read(i.sampler)?;
        match s.kind {
            ImageKind::Store => self.regs(i.data, false)?,
            ImageKind::Atomic => {
                self.regs(i.data, false)?;
                if i.cache.glc {
                    self.regs(atomic_return(i.data, self.inst.name()), true)?;
                }
            }
            _ => self.regs(i.data, true)?,
        }
        Ok(self.vector(OpClass::VectorMemory))
    }

    fn flat(&mut self, f: &Flat) -> Result<Kind, IrError> {
        let Shape::Flat(s) = self.inst.op.shape else {
            return Err(IrError::Inconsistent);
        };
        self.read(f.addr)?;
        self.read(f.saddr)?;
        if matches!(
            s.kind,
            FlatKind::Store | FlatKind::StoreAddtid | FlatKind::Atomic
        ) {
            self.read(f.data)?;
        }
        self.write(f.dst)?;
        if f.lds || matches!(s.kind, FlatKind::LoadAddtid | FlatKind::StoreAddtid) {
            self.out.reads.push(Reg::M0);
        }
        Ok(self.vector(OpClass::VectorMemory))
    }
}

/// Whether an SMEM instruction has GLC set.
fn smem_glc(inst: &Instruction) -> bool {
    matches!(inst.fields, Fields::Smem(s) if s.cache.glc)
}

/// What an atomic returns with GLC: the old value, which for a
/// compare-and-swap is half the data operand.
fn atomic_return(data: Operand, name: &str) -> Operand {
    if name.contains("cmpswap") {
        first_dwords(data, (data.count() / 2).max(1))
    } else {
        data
    }
}

/// The first `n` dwords of a register range.
fn first_dwords(op: Operand, n: u8) -> Operand {
    let n = n.max(1).min(op.count());
    match op {
        Operand::Sgpr(mut r) => {
            r.count = n;
            Operand::Sgpr(r)
        }
        Operand::Vgpr(mut r) => {
            r.count = n;
            Operand::Vgpr(r)
        }
        Operand::Ttmp(mut r) => {
            r.count = n;
            Operand::Ttmp(r)
        }
        other => other,
    }
}

/// Whether a scalar instruction sets SCC.
pub(crate) fn writes_scc(inst: &Instruction) -> bool {
    use crate::isa::Encoding;
    let name = inst.name();
    match inst.encoding {
        Encoding::Sopc => true,
        Encoding::Sopk => name.starts_with("s_cmpk_") || name == "s_addk_i32",
        Encoding::Sop1 | Encoding::Sop2 => {
            let stem = name.split('_').nth(1).unwrap_or("");
            name.contains("saveexec") || name.contains("wrexec") || SCC_STEMS.contains(&stem)
        }
        _ => false,
    }
}
