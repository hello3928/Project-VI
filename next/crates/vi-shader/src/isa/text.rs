//! Instruction text in the style of LLVM's AMDGPU assembler, for tests and
//! debugging: `v_add_f32_e32 v1, 0.5, v8`, `s_load_dwordx4 s[0:3], s[4:5],
//! 0x10`. Branch targets are written `label_<byte offset>`. Hardware
//! registers, messages and formats print as numbers.

use std::fmt::{self, Display, Write};

use super::fields::{Buffer, Cache, Ds, Exp, Fields, Flat, Image, ImageAddress, Smem, Valu};
use super::fields::{ValuExt, Vintrp};
use super::operand::{NamedReg, Operand, SpecialSource};
use super::shape::valu_flags::{HAS_E32, INTERP, PACKED};
use super::shape::{ImageKind, Shape, SopkForm, SoppForm, ValuDst, ValuShape};
use super::{Encoding, Instruction, bits};

impl Instruction {
    /// The instruction as assembly text.
    #[must_use]
    pub fn text(&self) -> String {
        let mut out = String::new();
        // Writing to a String does not fail.
        let _ = write_instruction(&mut out, self);
        out
    }
}

impl Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Operand::Sgpr(r) => range(f, "s", r.first, r.count),
            Operand::Ttmp(r) => range(f, "ttmp", r.first, r.count),
            Operand::Vgpr(r) => range(f, "v", r.first, r.count),
            Operand::Named { reg, count } => f.write_str(named(reg, count)),
            Operand::Int(n) => write!(f, "{n}"),
            Operand::Float(x) => write!(f, "{:?}", x.value()),
            Operand::Special(s) => f.write_str(special(s)),
            Operand::Literal(v) => write!(f, "{v:#x}"),
            Operand::Attr { index, chan, high } => {
                let c = ['x', 'y', 'z', 'w'][usize::from(chan & 3)];
                write!(f, "attr{index}.{c}{}", if high { " high" } else { "" })
            }
            Operand::InterpParam(p) => match p {
                0 => f.write_str("p10"),
                1 => f.write_str("p20"),
                2 => f.write_str("p0"),
                n => write!(f, "param{n}"),
            },
            Operand::Imm(v) => write!(f, "{v:#x}"),
        }
    }
}

fn range(f: &mut fmt::Formatter<'_>, file: &str, first: u8, count: u8) -> fmt::Result {
    if count <= 1 {
        write!(f, "{file}{first}")
    } else {
        let last = u32::from(first) + u32::from(count) - 1;
        write!(f, "{file}[{first}:{last}]")
    }
}

fn named(reg: NamedReg, count: u8) -> &'static str {
    match (reg, count) {
        (NamedReg::VccLo, 2) => "vcc",
        (NamedReg::VccLo, _) => "vcc_lo",
        (NamedReg::VccHi, _) => "vcc_hi",
        (NamedReg::M0, _) => "m0",
        (NamedReg::Null, _) => "null",
        (NamedReg::ExecLo, 2) => "exec",
        (NamedReg::ExecLo, _) => "exec_lo",
        (NamedReg::ExecHi, _) => "exec_hi",
    }
}

fn special(s: SpecialSource) -> &'static str {
    match s {
        SpecialSource::SharedBase => "src_shared_base",
        SpecialSource::SharedLimit => "src_shared_limit",
        SpecialSource::PrivateBase => "src_private_base",
        SpecialSource::PrivateLimit => "src_private_limit",
        SpecialSource::PopsExitingWaveId => "src_pops_exiting_wave_id",
        SpecialSource::Vccz => "src_vccz",
        SpecialSource::Execz => "src_execz",
        SpecialSource::Scc => "src_scc",
        SpecialSource::LdsDirect => "src_lds_direct",
    }
}

/// Operands separated by commas.
struct List<'a>(&'a mut String, bool);

impl List<'_> {
    fn push(&mut self, item: impl Display) -> fmt::Result {
        self.0.write_str(if self.1 { ", " } else { " " })?;
        self.1 = true;
        write!(self.0, "{item}")
    }

    fn push_opt(&mut self, item: Option<Operand>) -> fmt::Result {
        item.map_or(Ok(()), |op| self.push(op))
    }
}

fn write_instruction(out: &mut String, inst: &Instruction) -> fmt::Result {
    out.write_str(inst.name())?;
    match inst.fields {
        Fields::Salu(s) => {
            let mut l = List(out, false);
            l.push_opt(s.dst)?;
            s.src.iter().try_for_each(|&o| l.push_opt(o))
        }
        Fields::Sopk(k) => sopk(out, inst, k),
        Fields::Sopp(p) => sopp(out, inst, p.imm),
        Fields::Smem(s) => smem(out, &s),
        Fields::Valu(v) => valu(out, inst, &v),
        Fields::Vintrp(v) => vintrp(out, &v),
        Fields::Ds(d) => ds(out, inst, &d),
        Fields::Buffer(b) => buffer(out, &b),
        Fields::Image(i) => image(out, inst, &i),
        Fields::Flat(fl) => flat(out, inst.encoding, &fl),
        Fields::Exp(e) => exp(out, &e),
    }
}

fn label(inst: &Instruction, imm: u16) -> String {
    let delta = 4 * i64::from(i16::from_ne_bytes(imm.to_ne_bytes()));
    let target = i64::from(inst.next_offset()) + delta;
    format!("label_{target:04x}")
}

fn hwreg(imm: u16) -> String {
    let imm = u32::from(imm);
    format!(
        "hwreg({}, {}, {})",
        bits(imm, 0, 6),
        bits(imm, 6, 5),
        bits(imm, 11, 5) + 1
    )
}

fn sopk(out: &mut String, inst: &Instruction, k: super::Sopk) -> fmt::Result {
    let Shape::Sopk(form) = inst.op.shape else {
        return Ok(());
    };
    let mut l = List(out, false);
    match form {
        SopkForm::GetReg => {
            l.push_opt(k.reg)?;
            l.push(hwreg(k.imm))
        }
        SopkForm::SetReg => {
            l.push(hwreg(k.imm))?;
            l.push_opt(k.reg)
        }
        SopkForm::SetRegImm32 => {
            l.push(hwreg(k.imm))?;
            l.push(format!("{:#x}", k.literal.unwrap_or(0)))
        }
        SopkForm::Imm => l.push(format!("{:#x}", k.imm)),
        SopkForm::Call | SopkForm::LoopBranch => {
            l.push_opt(k.reg)?;
            l.push(label(inst, k.imm))
        }
        SopkForm::DstImm | SopkForm::SrcImm => {
            l.push_opt(k.reg)?;
            l.push(format!("{:#x}", k.imm))
        }
    }
}

fn sopp(out: &mut String, inst: &Instruction, imm: u16) -> fmt::Result {
    let Shape::Sopp(form) = inst.op.shape else {
        return Ok(());
    };
    match form {
        SoppForm::None | SoppForm::End => Ok(()),
        SoppForm::Imm => write!(out, " {imm:#x}"),
        SoppForm::Branch | SoppForm::CondBranch => write!(out, " {}", label(inst, imm)),
        SoppForm::Sendmsg => {
            let v = u32::from(imm);
            write!(
                out,
                " sendmsg({}, {}, {})",
                bits(v, 0, 4),
                bits(v, 4, 3),
                bits(v, 8, 2)
            )
        }
        SoppForm::Waitcnt => waitcnt(out, imm),
    }
}

/// `s_waitcnt`: the counters below their maximum, as LLVM prints them.
fn waitcnt(out: &mut String, imm: u16) -> fmt::Result {
    let v = u32::from(imm);
    let vm = bits(v, 0, 4) | bits(v, 14, 2) << 4;
    let counters = [
        ("vmcnt", vm, 63),
        ("expcnt", bits(v, 4, 3), 7),
        ("lgkmcnt", bits(v, 8, 6), 63),
    ];
    let mut any = false;
    for (name, value, max) in counters {
        if value != max {
            write!(out, " {name}({value})")?;
            any = true;
        }
    }
    if !any {
        write!(out, " {imm:#x}")?;
    }
    Ok(())
}

fn cache(out: &mut String, c: Cache) -> fmt::Result {
    for (on, name) in [(c.glc, " glc"), (c.slc, " slc"), (c.dlc, " dlc")] {
        if on {
            out.write_str(name)?;
        }
    }
    Ok(())
}

fn smem(out: &mut String, s: &Smem) -> fmt::Result {
    let mut l = List(out, false);
    l.push_opt(s.data)?;
    if let Some(base) = s.base {
        l.push(base)?;
        match s.soffset {
            Some(so) if s.offset != 0 => write!(l.0, ", {so} offset:{:#x}", s.offset)?,
            Some(so) => l.push(so)?,
            None => l.push(format!("{:#x}", s.offset))?,
        }
    }
    cache(out, s.cache)
}

fn vintrp(out: &mut String, v: &Vintrp) -> fmt::Result {
    let mut l = List(out, false);
    l.push(v.dst)?;
    l.push(v.src)?;
    l.push(v.attr)
}

/// The name suffix LLVM gives the form: `_e32`, `_e64`, `_sdwa`, `_dpp`.
fn valu_suffix(inst: &Instruction, v: &Valu, s: ValuShape) -> &'static str {
    match (inst.encoding, v.ext) {
        (_, Some(ValuExt::Sdwa(_))) => "_sdwa",
        (_, Some(_)) => "_dpp",
        (Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc, None) => "_e32",
        (Encoding::Vop3, None) if s.has(HAS_E32) => "_e64",
        _ => "",
    }
}

/// A source with its modifiers.
fn source(v: &Valu, i: usize, op: Operand) -> String {
    let (neg, abs) = (v.mods.neg >> i & 1 != 0, v.mods.abs >> i & 1 != 0);
    let sext = matches!(v.ext, Some(ValuExt::Sdwa(s)) if s.sext >> i & 1 != 0);
    let mut text = op.to_string();
    if abs {
        text = format!("|{text}|");
    }
    if neg {
        text = format!("-{text}");
    }
    if sext {
        text = format!("sext({text})");
    }
    text
}

fn valu(out: &mut String, inst: &Instruction, v: &Valu) -> fmt::Result {
    let Shape::Valu(s) = inst.op.shape else {
        return Ok(());
    };
    out.write_str(valu_suffix(inst, v, s))?;
    let mut l = List(out, false);
    // As in LLVM, implicit VCC operands are printed, the EXEC of `v_cmpx` is not.
    if s.dst != ValuDst::Exec {
        l.push_opt(v.dst)?;
    }
    l.push_opt(v.sdst)?;
    let order: [usize; 3] = if s.has(INTERP) { [1, 0, 2] } else { [0, 1, 2] };
    for i in order {
        if let Some(op) = v.src[i] {
            l.push(source(v, i, op))?;
        }
    }
    valu_controls(out, inst, v, s)
}

fn valu_controls(out: &mut String, inst: &Instruction, v: &Valu, s: ValuShape) -> fmt::Result {
    let n = usize::from(s.sources.min(3));
    if inst.encoding == Encoding::Vop3p {
        let default_hi = if s.has(PACKED) { (1 << n) - 1 } else { 0 };
        flags(out, "op_sel", v.mods.opsel, n, 0)?;
        flags(out, "op_sel_hi", v.mods.opsel_hi, n, default_hi)?;
        flags(out, "neg_lo", v.mods.neg, n, 0)?;
        flags(out, "neg_hi", v.mods.neg_hi, n, 0)?;
    } else if inst.encoding == Encoding::Vop3 {
        flags(out, "op_sel", v.mods.opsel, 4, 0)?;
    }
    if v.mods.clamp {
        out.write_str(" clamp")?;
    }
    match v.mods.omod {
        1 => out.write_str(" mul:2")?,
        2 => out.write_str(" mul:4")?,
        3 => out.write_str(" div:2")?,
        _ => {}
    }
    match v.ext {
        Some(ValuExt::Sdwa(sd)) => sdwa(out, inst.encoding, sd),
        Some(ValuExt::Dpp16(d)) => dpp16(out, d),
        Some(ValuExt::Dpp8(d)) => {
            let lanes: Vec<String> = (0..8).map(|i| bits(d.sel, 3 * i, 3).to_string()).collect();
            write!(out, " dpp8:[{}]", lanes.join(","))?;
            if d.fi { out.write_str(" fi:1") } else { Ok(()) }
        }
        None => Ok(()),
    }
}

/// `name:[b0,b1,...]` for the low `n` bits of `value`, unless it is `default`.
fn flags(out: &mut String, name: &str, value: u8, n: usize, default: u8) -> fmt::Result {
    if value == default {
        return Ok(());
    }
    let list: Vec<String> = (0..n).map(|i| (value >> i & 1).to_string()).collect();
    write!(out, " {name}:[{}]", list.join(","))
}

fn sel(s: u8) -> &'static str {
    [
        "BYTE_0", "BYTE_1", "BYTE_2", "BYTE_3", "WORD_0", "WORD_1", "DWORD", "SEL_7",
    ][usize::from(s & 7)]
}

fn sdwa(out: &mut String, encoding: Encoding, s: super::Sdwa) -> fmt::Result {
    if encoding != Encoding::Vopc {
        let unused = ["UNUSED_PAD", "UNUSED_SEXT", "UNUSED_PRESERVE", "UNUSED_3"];
        write!(
            out,
            " dst_sel:{} dst_unused:{}",
            sel(s.dst_sel),
            unused[usize::from(s.dst_unused & 3)]
        )?;
    }
    write!(out, " src0_sel:{}", sel(s.src_sel[0]))?;
    if encoding != Encoding::Vop1 {
        write!(out, " src1_sel:{}", sel(s.src_sel[1]))?;
    }
    Ok(())
}

fn dpp16(out: &mut String, d: super::Dpp16) -> fmt::Result {
    let c = u32::from(d.ctrl);
    match c {
        0x000..=0x0FF => write!(
            out,
            " quad_perm:[{},{},{},{}]",
            bits(c, 0, 2),
            bits(c, 2, 2),
            bits(c, 4, 2),
            bits(c, 6, 2)
        )?,
        0x101..=0x10F => write!(out, " row_shl:{}", c & 0xF)?,
        0x111..=0x11F => write!(out, " row_shr:{}", c & 0xF)?,
        0x121..=0x12F => write!(out, " row_ror:{}", c & 0xF)?,
        0x140 => out.write_str(" row_mirror")?,
        0x141 => out.write_str(" row_half_mirror")?,
        0x150..=0x15F => write!(out, " row_share:{}", c & 0xF)?,
        0x160..=0x16F => write!(out, " row_xmask:{}", c & 0xF)?,
        _ => write!(out, " dpp_ctrl:{c:#x}")?,
    }
    write!(
        out,
        " row_mask:{:#x} bank_mask:{:#x}",
        d.row_mask, d.bank_mask
    )?;
    if d.bound_ctrl {
        out.write_str(" bound_ctrl:1")?;
    }
    if d.fi {
        out.write_str(" fi:1")?;
    }
    Ok(())
}

fn ds(out: &mut String, inst: &Instruction, d: &Ds) -> fmt::Result {
    let mut l = List(out, false);
    l.push_opt(d.dst)?;
    l.push_opt(d.addr)?;
    d.data.iter().try_for_each(|&o| l.push_opt(o))?;
    let pair = matches!(inst.op.shape, Shape::Ds(s) if s.pair);
    if pair {
        if d.offset0 != 0 {
            write!(out, " offset0:{}", d.offset0)?;
        }
        if d.offset1 != 0 {
            write!(out, " offset1:{}", d.offset1)?;
        }
    } else {
        let offset = u16::from(d.offset1) << 8 | u16::from(d.offset0);
        if offset != 0 {
            write!(out, " offset:{offset}")?;
        }
    }
    if d.gds {
        out.write_str(" gds")?;
    }
    Ok(())
}

fn buffer(out: &mut String, b: &Buffer) -> fmt::Result {
    let mut l = List(out, false);
    l.push_opt(b.data)?;
    match b.addr {
        Some(a) => l.push(a)?,
        None => l.push("off")?,
    }
    l.push(b.rsrc)?;
    l.push(b.soffset)?;
    if let Some(format) = b.format {
        write!(out, " format:{format}")?;
    }
    for (on, name) in [(b.idxen, " idxen"), (b.offen, " offen")] {
        if on {
            out.write_str(name)?;
        }
    }
    if b.offset != 0 {
        write!(out, " offset:{}", b.offset)?;
    }
    cache(out, b.cache)?;
    for (on, name) in [(b.lds, " lds"), (b.tfe, " tfe")] {
        if on {
            out.write_str(name)?;
        }
    }
    Ok(())
}

fn image(out: &mut String, inst: &Instruction, i: &Image) -> fmt::Result {
    let mut l = List(out, false);
    l.push(i.data)?;
    match i.addr {
        ImageAddress::Range(a) => l.push(a)?,
        ImageAddress::Nsa { regs, len } => {
            let list: Vec<String> = regs[..usize::from(len)]
                .iter()
                .map(|r| format!("v{r}"))
                .collect();
            l.push(format!("[{}]", list.join(", ")))?;
        }
    }
    l.push(i.rsrc)?;
    l.push_opt(i.sampler)?;
    let dims = [
        "1D",
        "2D",
        "3D",
        "CUBE",
        "1D_ARRAY",
        "2D_ARRAY",
        "2D_MSAA",
        "2D_MSAA_ARRAY",
    ];
    let bvh = matches!(inst.op.shape, Shape::Image(s) if matches!(s.kind, ImageKind::Bvh | ImageKind::Bvh64));
    if !bvh {
        write!(
            out,
            " dmask:{:#x} dim:SQ_RSRC_IMG_{}",
            i.dmask,
            dims[usize::from(i.dim & 7)]
        )?;
    }
    if i.unorm {
        out.write_str(" unorm")?;
    }
    cache(out, i.cache)?;
    let tail = [
        (i.r128, " r128"),
        (i.a16, " a16"),
        (i.d16, " d16"),
        (i.tfe, " tfe"),
        (i.lwe, " lwe"),
    ];
    for (on, name) in tail {
        if on {
            out.write_str(name)?;
        }
    }
    Ok(())
}

fn flat(out: &mut String, encoding: Encoding, f: &Flat) -> fmt::Result {
    let mut l = List(out, false);
    l.push_opt(f.dst)?;
    match f.addr {
        Some(a) => l.push(a)?,
        None if encoding == Encoding::Scratch => l.push("off")?,
        None => {}
    }
    l.push_opt(f.data)?;
    if encoding != Encoding::Flat {
        match f.saddr {
            Some(s) => l.push(s)?,
            None => l.push("off")?,
        }
    }
    if f.offset != 0 {
        write!(out, " offset:{}", f.offset)?;
    }
    cache(out, f.cache)?;
    if f.lds {
        out.write_str(" lds")?;
    }
    Ok(())
}

fn exp_target(target: u8) -> String {
    match target {
        0..=7 => format!("mrt{target}"),
        8 => "mrtz".to_owned(),
        9 => "null".to_owned(),
        12..=16 => format!("pos{}", target - 12),
        20 => "prim".to_owned(),
        32..=63 => format!("param{}", target - 32),
        n => format!("invalid_target_{n}"),
    }
}

fn exp(out: &mut String, e: &Exp) -> fmt::Result {
    write!(out, " {}", exp_target(e.target))?;
    let mut l = List(out, false);
    for src in e.src {
        match src {
            Some(op) => l.push(op)?,
            None => l.push("off")?,
        }
    }
    for (on, name) in [(e.done, " done"), (e.compr, " compr"), (e.vm, " vm")] {
        if on {
            out.write_str(name)?;
        }
    }
    Ok(())
}
