//! A test-only encoder: decoded fields back to instruction words, and a
//! generator of instruction words for any opcode. Tests round-trip words
//! through the decoder and this encoder, and build instructions with it.

use super::fields::{
    Buffer, Cache, Dpp16, Ds, Exp, Fields, Flat, Image, ImageAddress, Salu, Sdwa, Smem, Sopk, Valu,
    ValuExt, Vintrp,
};
use super::operand::{NULL, NamedReg, Operand};
use super::shape::{OpInfo, Shape, ValuDst};
use super::{Encoding, Instruction, table_vector};

/// The words of an instruction with these fields.
pub(crate) fn encode(inst: &Instruction) -> Vec<u32> {
    let op = u32::from(inst.op.code);
    match inst.fields {
        Fields::Salu(s) => salu(inst.encoding, op, &s),
        Fields::Sopk(k) => sopk(op, &k),
        Fields::Sopp(p) => vec![0x17F << 23 | op << 16 | u32::from(p.imm)],
        Fields::Smem(s) => smem(op, &s),
        Fields::Valu(v) => valu(inst, &v),
        Fields::Vintrp(v) => vec![vintrp(op, &v)],
        Fields::Ds(d) => ds(op, &d),
        Fields::Buffer(b) => buffer(inst.encoding, op, &b),
        Fields::Image(i) => image(op, &i),
        Fields::Flat(f) => flat(inst.encoding, op, &f),
        Fields::Exp(e) => exp(&e),
    }
}

/// The register number or source code of an operand.
pub(crate) fn code(op: Option<Operand>) -> u32 {
    match op {
        Some(Operand::Attr { index, chan, high }) => {
            u32::from(index) | u32::from(chan) << 6 | u32::from(high) << 8
        }
        Some(Operand::InterpParam(v) | Operand::Imm(v)) => u32::from(v),
        Some(o) => u32::from(o.code().unwrap_or(0)),
        None => 0,
    }
}

/// The register number within its file (VGPR fields).
fn reg(op: Option<Operand>) -> u32 {
    code(op) & 0xFF
}

fn literal(ops: &[Option<Operand>]) -> Option<u32> {
    ops.iter().find_map(|o| match o {
        Some(Operand::Literal(v)) => Some(*v),
        _ => None,
    })
}

fn with_literal(mut words: Vec<u32>, ops: &[Option<Operand>]) -> Vec<u32> {
    words.extend(literal(ops));
    words
}

fn salu(encoding: Encoding, op: u32, s: &Salu) -> Vec<u32> {
    let (dst, src0, src1) = (code(s.dst), code(s.src[0]), code(s.src[1]));
    let w = match encoding {
        Encoding::Sop1 => 0x17D << 23 | dst << 16 | op << 8 | src0,
        Encoding::Sopc => 0x17E << 23 | op << 16 | src1 << 8 | src0,
        _ => 0b10 << 30 | op << 23 | dst << 16 | src1 << 8 | src0,
    };
    with_literal(vec![w], &s.src)
}

fn sopk(op: u32, k: &Sopk) -> Vec<u32> {
    let mut words = vec![0xB << 28 | op << 23 | code(k.reg) << 16 | u32::from(k.imm)];
    words.extend(k.literal);
    words
}

fn smem(op: u32, s: &Smem) -> Vec<u32> {
    let cache = u32::from(s.cache.glc) << 16 | u32::from(s.cache.dlc) << 14;
    let w0 = 0x3D << 26 | op << 18 | cache | code(s.data) << 6 | code(s.base) >> 1;
    let soffset = s.soffset.map_or(u32::from(NULL), |o| code(Some(o)));
    let offset = u32::from_ne_bytes(s.offset.to_ne_bytes()) & 0x1F_FFFF;
    vec![w0, soffset << 25 | offset]
}

/// The VOP3 opcode of a table entry: VOPC, VOP2 and VOP1 opcodes sit at
/// fixed bases.
fn vop3_opcode(op: &'static OpInfo) -> u32 {
    let within = |table: &'static [OpInfo]| table.iter().any(|t| std::ptr::eq(t, op));
    let base = if within(table_vector::VOP2) {
        0x100
    } else if within(table_vector::VOP1) {
        0x180
    } else {
        0
    };
    base + u32::from(op.code)
}

fn mods_bits(v: &Valu, i: u32) -> (u32, u32) {
    (
        u32::from(v.mods.neg >> i & 1),
        u32::from(v.mods.abs >> i & 1),
    )
}

fn valu(inst: &Instruction, v: &Valu) -> Vec<u32> {
    let Shape::Valu(s) = inst.op.shape else {
        return Vec::new();
    };
    if s.has(super::shape::valu_flags::NO_OPERANDS) {
        // The fields are not decoded; keep the words as they were.
        return inst.words().to_vec();
    }
    match inst.encoding {
        Encoding::Vop3 => vop3(inst.op, s.dst, v),
        Encoding::Vop3p => vop3p(u32::from(inst.op.code), v),
        _ => e32(inst.encoding, u32::from(inst.op.code), s, v),
    }
}

fn e32(encoding: Encoding, op: u32, s: super::shape::ValuShape, v: &Valu) -> Vec<u32> {
    use super::shape::valu_flags::{AK, MK};
    let src1 = if s.has(MK) { v.src[2] } else { v.src[1] };
    let (mut src0, mut vsrc1) = (code(v.src[0]), reg(src1));
    let ext = match v.ext {
        Some(ValuExt::Sdwa(sd)) => {
            let word = sdwa_dword(encoding, v, sd, src0, src1);
            vsrc1 = code(src1) & 0xFF;
            src0 = 0xF9;
            Some(word)
        }
        Some(ValuExt::Dpp16(d)) => {
            let word = dpp16_dword(v, d, src0);
            src0 = 0xFA;
            Some(word)
        }
        Some(ValuExt::Dpp8(d)) => {
            let word = (src0 & 0xFF) | d.sel << 8;
            src0 = if d.fi { 0xEA } else { 0xE9 };
            Some(word)
        }
        None => None,
    };
    let vdst = reg(v.dst);
    let w0 = match encoding {
        Encoding::Vop1 => 0x3F << 25 | vdst << 17 | op << 9 | src0,
        Encoding::Vopc => 0x3E << 25 | op << 17 | vsrc1 << 9 | src0,
        _ => op << 25 | vdst << 17 | vsrc1 << 9 | src0,
    };
    let mut words = vec![w0];
    words.extend(ext);
    if ext.is_none() && (s.has(MK) || s.has(AK) || src0 == 0xFF) {
        words.extend(literal(&v.src));
    }
    words
}

fn sdwa_dword(encoding: Encoding, v: &Valu, sd: Sdwa, src0: u32, src1: Option<Operand>) -> u32 {
    let (n0, a0) = mods_bits(v, 0);
    let (n1, a1) = mods_bits(v, 1);
    let s0 = u32::from(!v.src[0].is_some_and(|o| o.is_vgpr()));
    let s1 = u32::from(!src1.is_some_and(|o| o.is_vgpr()));
    let vcc = matches!(
        v.dst,
        Some(Operand::Named {
            reg: NamedReg::VccLo,
            ..
        })
    );
    let dst_bits = match (encoding, vcc) {
        (Encoding::Vopc, true) => 0,
        (Encoding::Vopc, false) => code(v.dst) << 8 | 1 << 15,
        _ => {
            let omod = u32::from(v.mods.omod) << 14 | u32::from(v.mods.clamp) << 13;
            u32::from(sd.dst_sel) << 8 | u32::from(sd.dst_unused) << 11 | omod
        }
    };
    (src0 & 0xFF)
        | dst_bits
        | u32::from(sd.src_sel[0]) << 16
        | u32::from(sd.sext & 1) << 19
        | n0 << 20
        | a0 << 21
        | s0 << 23
        | u32::from(sd.src_sel[1]) << 24
        | u32::from(sd.sext >> 1 & 1) << 27
        | n1 << 28
        | a1 << 29
        | s1 << 31
}

fn dpp16_dword(v: &Valu, d: Dpp16, src0: u32) -> u32 {
    let (n0, a0) = mods_bits(v, 0);
    let (n1, a1) = mods_bits(v, 1);
    (src0 & 0xFF)
        | u32::from(d.ctrl) << 8
        | u32::from(d.fi) << 18
        | u32::from(d.bound_ctrl) << 19
        | n0 << 20
        | a0 << 21
        | n1 << 22
        | a1 << 23
        | u32::from(d.bank_mask) << 24
        | u32::from(d.row_mask) << 28
}

fn vop3(op: &'static OpInfo, dst: ValuDst, v: &Valu) -> Vec<u32> {
    let vdst = match dst {
        ValuDst::Exec => 126,
        _ => code(v.dst) & 0xFF,
    };
    let mid = match v.sdst {
        Some(sdst) => code(Some(sdst)) << 8,
        None => u32::from(v.mods.abs) << 8 | u32::from(v.mods.opsel) << 11,
    };
    let w0 = 0x35 << 26 | vop3_opcode(op) << 16 | u32::from(v.mods.clamp) << 15 | mid | vdst;
    let w1 = code(v.src[0])
        | code(v.src[1]) << 9
        | code(v.src[2]) << 18
        | u32::from(v.mods.omod) << 27
        | u32::from(v.mods.neg) << 29;
    with_literal(vec![w0, w1], &v.src)
}

fn vop3p(op: u32, v: &Valu) -> Vec<u32> {
    let m = v.mods;
    let w0 = 0x198 << 23
        | op << 16
        | u32::from(m.clamp) << 15
        | u32::from(m.opsel_hi >> 2 & 1) << 14
        | u32::from(m.opsel) << 11
        | u32::from(m.neg_hi) << 8
        | reg(v.dst);
    let w1 = code(v.src[0])
        | code(v.src[1]) << 9
        | code(v.src[2]) << 18
        | u32::from(m.opsel_hi & 3) << 27
        | u32::from(m.neg) << 29;
    with_literal(vec![w0, w1], &v.src)
}

fn vintrp(op: u32, v: &Vintrp) -> u32 {
    let (attr, chan) = match v.attr {
        Operand::Attr { index, chan, .. } => (u32::from(index), u32::from(chan)),
        _ => (0, 0),
    };
    0x32 << 26
        | reg(Some(v.dst)) << 18
        | op << 16
        | attr << 10
        | chan << 8
        | code(Some(v.src)) & 0xFF
}

fn ds(op: u32, d: &Ds) -> Vec<u32> {
    let w0 = 0x36 << 26
        | op << 18
        | u32::from(d.gds) << 17
        | u32::from(d.offset1) << 8
        | u32::from(d.offset0);
    let w1 = reg(d.dst) << 24 | reg(d.data[1]) << 16 | reg(d.data[0]) << 8 | reg(d.addr);
    vec![w0, w1]
}

fn cache_bits(c: Cache, glc: u32, slc: u32, dlc: u32) -> u32 {
    u32::from(c.glc) << glc | u32::from(c.slc) << slc | u32::from(c.dlc) << dlc
}

fn buffer(encoding: Encoding, op: u32, b: &Buffer) -> Vec<u32> {
    let common = u32::from(b.idxen) << 13 | u32::from(b.offen) << 12 | u32::from(b.offset);
    let c0 = u32::from(b.cache.glc) << 14 | u32::from(b.cache.dlc) << 15;
    let mut w1 = code(Some(b.soffset)) << 24
        | u32::from(b.tfe) << 23
        | u32::from(b.cache.slc) << 22
        | code(Some(b.rsrc)) >> 2 << 16
        | reg(b.data) << 8
        | reg(b.addr);
    let w0 = if encoding == Encoding::Mtbuf {
        w1 |= (op >> 3) << 21;
        0x3A << 26 | u32::from(b.format.unwrap_or(0)) << 19 | (op & 7) << 16 | c0 | common
    } else {
        0x38 << 26 | (op >> 7) << 25 | (op & 0x7F) << 18 | u32::from(b.lds) << 16 | c0 | common
    };
    vec![w0, w1]
}

fn image(op: u32, i: &Image) -> Vec<u32> {
    let (first, extra) = match i.addr {
        ImageAddress::Range(a) => (reg(Some(a)), Vec::new()),
        ImageAddress::Nsa { regs, len } => {
            let rest = &regs[1..usize::from(len).max(1)];
            let mut words: Vec<u32> = rest
                .chunks(4)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .fold(0, |w, (k, &r)| w | u32::from(r) << (8 * k))
                })
                .collect();
            // The NSA form has at least one extra dword.
            if words.is_empty() {
                words.push(0);
            }
            (u32::from(regs[0]), words)
        }
    };
    let nsa = u32::try_from(extra.len()).unwrap_or(0);
    let w0 = 0x3C << 26
        | u32::from(i.cache.slc) << 25
        | (op & 0x7F) << 18
        | u32::from(i.lwe) << 17
        | u32::from(i.tfe) << 16
        | u32::from(i.r128) << 15
        | u32::from(i.cache.glc) << 13
        | u32::from(i.unorm) << 12
        | u32::from(i.dmask) << 8
        | u32::from(i.cache.dlc) << 7
        | u32::from(i.dim) << 3
        | nsa << 1
        | op >> 7;
    let w1 = u32::from(i.d16) << 31
        | u32::from(i.a16) << 30
        | code(i.sampler) >> 2 << 21
        | code(Some(i.rsrc)) >> 2 << 16
        | reg(Some(i.data)) << 8
        | first;
    let mut words = vec![w0, w1];
    words.extend(extra);
    words
}

fn flat(encoding: Encoding, op: u32, f: &Flat) -> Vec<u32> {
    let seg = match encoding {
        Encoding::Scratch => 1,
        Encoding::Global => 2,
        _ => 0,
    };
    let offset = u32::from(u16::from_ne_bytes(f.offset.to_ne_bytes())) & 0xFFF;
    let w0 = 0x37 << 26
        | op << 18
        | cache_bits(f.cache, 16, 17, 12)
        | seg << 14
        | u32::from(f.lds) << 13
        | offset;
    let saddr = f.saddr.map_or(u32::from(NULL), |s| code(Some(s)));
    let w1 = reg(f.dst) << 24 | saddr << 16 | reg(f.data) << 8 | reg(f.addr);
    vec![w0, w1]
}

fn exp(e: &Exp) -> Vec<u32> {
    let w0 = 0x3E << 26
        | u32::from(e.vm) << 12
        | u32::from(e.done) << 11
        | u32::from(e.compr) << 10
        | u32::from(e.target) << 4
        | u32::from(e.en);
    let mut w1 = 0;
    for (i, src) in e.src.iter().enumerate() {
        let slot = if e.compr { i / 2 } else { i };
        w1 |= reg(*src) << (8 * slot);
    }
    vec![w0, w1]
}

/// Every (encoding, opcode as the encoding numbers it, entry) the decoder
/// accepts: each table's opcodes, and the VOP3 forms of VOP1, VOP2 and VOPC.
pub(crate) fn all_opcodes() -> Vec<(Encoding, u16, &'static OpInfo)> {
    use super::shape::valu_flags::{AK, MK};
    let mut out = Vec::new();
    for (encoding, table) in super::tables() {
        for op in table {
            out.push((encoding, op.code, op));
            let vop3 = match encoding {
                Encoding::Vopc => Some(op.code),
                Encoding::Vop2 => Some(0x100 + op.code),
                Encoding::Vop1 => Some(0x180 + op.code),
                _ => None,
            };
            let e32_only = matches!(op.shape, Shape::Valu(s) if s.has(MK) || s.has(AK));
            if let (Some(code), false) = (vop3, e32_only) {
                out.push((Encoding::Vop3, code, op));
            }
        }
    }
    out.push((Encoding::Exp, 0, &super::shape::EXP));
    out
}

/// A deterministic pseudo-random sequence (xorshift).
pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        u32::try_from(self.0 >> 32).unwrap()
    }
}

/// Five words whose first two carry `encoding` and `opcode` (VOP3 opcodes
/// as VOP3 numbers them), the other bits from `rng`.
pub(crate) fn words_for(encoding: Encoding, opcode: u16, rng: &mut Rng) -> [u32; 5] {
    let op = u32::from(opcode);
    let mut w = [rng.next(), rng.next(), rng.next(), rng.next(), rng.next()];
    let set = |w: u32, keep: u32, bits: u32| w & keep | bits;
    w[0] = match encoding {
        Encoding::Sop2 => set(w[0], 0x007F_FFFF, 0b10 << 30 | op << 23),
        Encoding::Sopk => set(w[0], 0x007F_FFFF, 0xB << 28 | op << 23),
        Encoding::Sop1 => set(w[0], 0x007F_00FF, 0x17D << 23 | op << 8),
        Encoding::Sopc => set(w[0], 0x0000_FFFF, 0x17E << 23 | op << 16),
        Encoding::Sopp => set(w[0], 0x0000_FFFF, 0x17F << 23 | op << 16),
        Encoding::Smem => set(w[0], 0x0003_FFFF, 0x3D << 26 | op << 18),
        Encoding::Vop2 => set(w[0], 0x01FF_FFFF, op << 25),
        Encoding::Vop1 => set(w[0], 0x01FE_01FF, 0x3F << 25 | op << 9),
        Encoding::Vopc => set(w[0], 0x0001_FFFF, 0x3E << 25 | op << 17),
        Encoding::Vop3 => set(w[0], 0x0000_FFFF, 0x35 << 26 | op << 16),
        Encoding::Vop3p => set(w[0], 0x0000_FFFF, 0x198 << 23 | op << 16),
        Encoding::Vintrp => set(w[0], 0x03FC_FFFF, 0x32 << 26 | op << 16),
        Encoding::Ds => set(w[0], 0x0003_FFFF, 0x36 << 26 | op << 18),
        Encoding::Flat => set(w[0], 0x0003_3FFF, 0x37 << 26 | op << 18),
        Encoding::Scratch => set(w[0], 0x0003_3FFF, 0x37 << 26 | op << 18 | 1 << 14),
        Encoding::Global => set(w[0], 0x0003_3FFF, 0x37 << 26 | op << 18 | 2 << 14),
        Encoding::Mubuf => set(
            w[0],
            0x0003_FFFF,
            0x38 << 26 | (op >> 7) << 25 | (op & 0x7F) << 18,
        ),
        Encoding::Mtbuf => set(w[0], 0x03F8_FFFF, 0x3A << 26 | (op & 7) << 16),
        Encoding::Mimg => set(w[0], 0x0203_FFFE, 0x3C << 26 | (op & 0x7F) << 18 | op >> 7),
        Encoding::Exp => set(w[0], 0x0000_1FFF, 0x3E << 26),
    };
    if encoding == Encoding::Mtbuf {
        w[1] = set(w[1], !(1 << 21), (op >> 3) << 21);
    }
    w
}
