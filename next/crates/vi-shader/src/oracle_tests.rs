//! The old translator's decoder (`crates/pvi-shader`) as an oracle: both
//! decode the same synthetic words for every opcode, and their operands
//! must agree, apart from the differences listed in [`Divergence`], where
//! this decoder deliberately reads the hardware differently.

use std::collections::BTreeMap;

use pvi_shader::gfx10 as old;

use crate::isa::encode::{Rng, all_opcodes, words_for};
use crate::isa::shape::{FlatKind, ImageKind, Shape, ValuDst, image_extras};
use crate::isa::{self, Encoding, Fields, ImageAddress, Instruction, Operand, WaveSize};

/// Random words tried per opcode and wave size.
const SAMPLES: usize = 48;
const S_ENDPGM: u32 = 0xBF81_0000;

/// One operand in a form both decoders share.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum N {
    S(u16, u8),
    V(u8, u8),
    C(u16),
    L(u32),
    A(u8, u8, bool),
}

/// A decoded instruction as (field, value) pairs.
type Norm = BTreeMap<&'static str, String>;

/// Differences this decoder makes on purpose, by what they concern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Divergence {
    /// `v_cmpx_*` writes EXEC only; the old decoder reads a VOP3 VDST or an
    /// SDWA SDST as a destination too.
    CmpxDst,
    /// MUBUF/MTBUF with neither OFFEN nor IDXEN read no VADDR.
    BufferWithoutVaddr,
    /// TFE adds a status dword to loads only.
    BufferTfeOnStore,
    /// `image_msaa_load` and BVH opcodes return four dwords whatever DMASK says.
    ImageFixedData,
    /// `_g16` opcodes pack 16-bit derivatives.
    ImageG16Address,
    /// `global_*_addtid` opcodes have no VADDR.
    FlatAddtid,
    /// `ds_wrap_rtn_b32` reads DATA1.
    DsWrapData1,
}

fn n_new(op: Operand) -> N {
    match op {
        Operand::Sgpr(_) | Operand::Ttmp(_) | Operand::Named { .. } => {
            N::S(op.code().unwrap(), op.count())
        }
        Operand::Vgpr(r) => N::V(r.first, r.count),
        Operand::Literal(v) => N::L(v),
        Operand::Imm(v) => N::L(u32::from(v)),
        Operand::InterpParam(p) => N::C(u16::from(p)),
        Operand::Attr { index, chan, high } => N::A(index, chan, high),
        _ => N::C(op.code().unwrap()),
    }
}

fn n_old(op: old::Operand) -> N {
    match op {
        old::Operand::Scalar { code, dwords } => N::S(u16::from(code), dwords.max(1)),
        old::Operand::Vector { reg, dwords } => N::V(reg, dwords.max(1)),
        old::Operand::Const(c) => N::C(u16::from(c)),
        old::Operand::Literal(v) => N::L(v),
        old::Operand::Attr { index, chan, high } => N::A(index, chan, high),
    }
}

fn put(n: &mut Norm, key: &'static str, value: impl std::fmt::Debug) {
    n.insert(key, format!("{value:?}"));
}

fn new_norm(inst: &Instruction) -> Norm {
    let mut n = Norm::new();
    match inst.fields {
        Fields::Valu(v) => valu_new(&mut n, &v),
        Fields::Image(i) => image_new(&mut n, &i),
        Fields::Buffer(b) => buffer_new(&mut n, &b),
        Fields::Salu(_) | Fields::Sopk(_) | Fields::Sopp(_) | Fields::Smem(_) => {
            scalar_new(&mut n, &inst.fields);
        }
        _ => memory_new(&mut n, &inst.fields),
    }
    n
}

fn new_ops(ops: &[Option<Operand>]) -> Vec<N> {
    ops.iter().filter_map(|&x| x.map(n_new)).collect()
}

fn scalar_new(n: &mut Norm, fields: &Fields) {
    let o = |op: Option<Operand>| op.map(n_new);
    match *fields {
        Fields::Salu(s) => {
            put(n, "dst", o(s.dst));
            put(n, "src", new_ops(&s.src));
        }
        Fields::Sopk(k) => {
            put(n, "reg", o(k.reg));
            put(n, "imm", k.imm);
            put(n, "literal", k.literal);
        }
        Fields::Sopp(p) => put(n, "imm", p.imm),
        Fields::Smem(s) => {
            put(n, "data", o(s.data));
            if s.base.is_some() {
                put(n, "base", o(s.base));
            }
            put(n, "offset", s.offset);
            put(n, "soffset", o(s.soffset));
            put(n, "cache", (s.cache.glc, s.cache.dlc));
        }
        _ => {}
    }
}

fn memory_new(n: &mut Norm, fields: &Fields) {
    let o = |op: Option<Operand>| op.map(n_new);
    match *fields {
        Fields::Vintrp(v) => put(n, "ops", [n_new(v.dst), n_new(v.src), n_new(v.attr)]),
        Fields::Ds(d) => {
            put(n, "dst", o(d.dst));
            put(n, "addr", o(d.addr));
            put(n, "data", new_ops(&d.data));
            put(n, "offsets", (d.offset0, d.offset1, d.gds));
        }
        Fields::Flat(f) => {
            put(n, "dst", o(f.dst));
            put(n, "addr", o(f.addr));
            put(n, "data", o(f.data));
            put(n, "saddr", o(f.saddr));
            let c = f.cache;
            put(n, "bits", (f.offset, f.lds, c.glc, c.slc, c.dlc));
        }
        Fields::Exp(e) => {
            put(n, "src", e.src.map(o));
            put(n, "bits", (e.target, e.compr, e.done, e.vm));
        }
        _ => {}
    }
}

fn buffer_new(n: &mut Norm, b: &isa::Buffer) {
    put(n, "data", b.data.map(n_new));
    if b.addr.is_some() {
        put(n, "addr", b.addr.map(n_new));
    }
    put(n, "rsrc", n_new(b.rsrc));
    put(n, "soffset", n_new(b.soffset));
    put(
        n,
        "bits",
        (b.offset, b.offen, b.idxen, b.format, b.lds, b.tfe),
    );
    put(n, "cache", (b.cache.glc, b.cache.slc, b.cache.dlc));
}

fn valu_new(n: &mut Norm, v: &isa::Valu) {
    put(n, "dst", v.dst.map(n_new));
    put(n, "carry", v.sdst.map(n_new));
    put(n, "src", new_ops(&v.src));
    let mods = v.mods;
    let (neg, abs, neg_hi) = (mods.neg, mods.abs, mods.neg_hi);
    put(
        n,
        "mods",
        (
            neg,
            abs,
            neg_hi,
            mods.opsel,
            mods.opsel_hi,
            mods.clamp,
            mods.omod,
        ),
    );
    let ext = match v.ext {
        Some(isa::ValuExt::Sdwa(s)) => {
            format!("sdwa {:?}", (s.dst_sel, s.dst_unused, s.src_sel, s.sext))
        }
        Some(isa::ValuExt::Dpp16(d)) => {
            format!(
                "dpp {:?}",
                (d.ctrl, d.row_mask, d.bank_mask, d.bound_ctrl, d.fi)
            )
        }
        Some(isa::ValuExt::Dpp8(d)) => format!("dpp8 {:?}", (d.sel, d.fi)),
        None => String::new(),
    };
    n.insert("ext", ext);
}

fn image_new(n: &mut Norm, i: &isa::Image) {
    put(n, "data", n_new(i.data));
    let addr: Vec<N> = match i.addr {
        ImageAddress::Range(a) => vec![n_new(a)],
        ImageAddress::Nsa { regs, len } => regs[..usize::from(len)]
            .iter()
            .map(|&r| N::V(r, 1))
            .collect(),
    };
    put(n, "addr", addr);
    put(n, "rsrc", n_new(i.rsrc));
    put(n, "sampler", i.sampler.map(n_new));
    put(
        n,
        "bits",
        (i.dmask, i.dim, i.unorm, i.r128, i.a16, i.d16, i.tfe, i.lwe),
    );
    put(n, "cache", (i.cache.glc, i.cache.slc, i.cache.dlc));
}

fn old_norm(fields: &old::Fields) -> Norm {
    let mut n = Norm::new();
    match fields {
        old::Fields::Valu(v) => valu_old(&mut n, v),
        old::Fields::Image { .. } => image_old(&mut n, fields),
        old::Fields::Buffer { .. } => buffer_old(&mut n, fields),
        old::Fields::Flat { .. } => flat_old(&mut n, fields),
        old::Fields::Sop { .. } | old::Fields::Sopp { .. } | old::Fields::Smem { .. } => {
            scalar_old(&mut n, fields);
        }
        _ => memory_old(&mut n, fields),
    }
    n
}

fn old_ops(ops: &[old::Operand]) -> Vec<N> {
    ops.iter().map(|&x| n_old(x)).collect()
}

fn is_null(op: old::Operand) -> bool {
    matches!(
        op,
        old::Operand::Scalar {
            code: old::NULL,
            ..
        }
    )
}

fn scalar_old(n: &mut Norm, fields: &old::Fields) {
    let o = |op: Option<old::Operand>| op.map(n_old);
    match fields {
        old::Fields::Sop {
            dst,
            src,
            imm: None,
        } => {
            put(n, "dst", o(*dst));
            put(n, "src", old_ops(src));
        }
        old::Fields::Sop {
            dst,
            src,
            imm: Some(imm),
        } => {
            let literal = src.iter().find_map(|s| match s {
                old::Operand::Literal(v) => Some(*v),
                _ => None,
            });
            let not_literal = |s: &&old::Operand| !matches!(s, old::Operand::Literal(_));
            let reg = dst.or(src.iter().find(not_literal).copied());
            put(n, "reg", o(reg));
            put(n, "imm", imm);
            put(n, "literal", literal);
        }
        old::Fields::Sopp { imm } => put(n, "imm", imm),
        old::Fields::Smem {
            data,
            base,
            offset,
            soffset,
            cache,
        } => {
            put(n, "data", o(*data));
            put(n, "base", Some(n_old(*base)));
            put(n, "offset", offset);
            put(
                n,
                "soffset",
                Some(*soffset).filter(|&s| !is_null(s)).map(n_old),
            );
            put(n, "cache", (cache.glc, cache.dlc));
        }
        _ => {}
    }
}

fn memory_old(n: &mut Norm, fields: &old::Fields) {
    let o = |op: Option<old::Operand>| op.map(n_old);
    match fields {
        old::Fields::Vintrp { dst, src, attr } => {
            put(n, "ops", [n_old(*dst), n_old(*src), n_old(*attr)]);
        }
        old::Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } => {
            put(n, "dst", o(*dst));
            put(n, "addr", o(*addr));
            put(n, "data", old_ops(data));
            put(n, "offsets", (offset0, offset1, gds));
        }
        old::Fields::Exp {
            target,
            src,
            compr,
            done,
            vm,
        } => {
            put(n, "src", src.map(o));
            put(n, "bits", (target, compr, done, vm));
        }
        _ => {}
    }
}

fn buffer_old(n: &mut Norm, fields: &old::Fields) {
    let old::Fields::Buffer {
        data,
        addr,
        rsrc,
        soffset,
        offset,
        offen,
        idxen,
        format,
        lds,
        tfe,
        cache,
    } = fields
    else {
        return;
    };
    put(n, "data", data.map(n_old));
    put(n, "addr", Some(n_old(*addr)));
    put(n, "rsrc", n_old(*rsrc));
    put(n, "soffset", n_old(*soffset));
    put(n, "bits", (offset, offen, idxen, format, lds, tfe));
    put(n, "cache", (cache.glc, cache.slc, cache.dlc));
}

fn flat_old(n: &mut Norm, fields: &old::Fields) {
    let old::Fields::Flat {
        dst,
        addr,
        data,
        saddr,
        offset,
        lds,
        cache,
    } = fields
    else {
        return;
    };
    put(n, "dst", dst.map(n_old));
    put(n, "addr", addr.map(n_old));
    put(n, "data", data.map(n_old));
    put(n, "saddr", saddr.filter(|&s| !is_null(s)).map(n_old));
    put(n, "bits", (offset, lds, cache.glc, cache.slc, cache.dlc));
}

fn valu_old(n: &mut Norm, v: &old::Valu) {
    put(n, "dst", v.dst.map(n_old));
    put(n, "carry", v.carry.map(n_old));
    put(n, "src", old_ops(&v.src));
    put(
        n,
        "mods",
        (v.neg, v.abs, v.neg_hi, v.opsel, v.opsel_hi, v.clamp, v.omod),
    );
    let ext = match (v.sdwa, v.dpp) {
        (Some(s), _) => format!("sdwa {:?}", (s.dst_sel, s.dst_unused, s.src_sel, s.sext)),
        (
            _,
            Some(old::Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
            }),
        ) => {
            format!("dpp {:?}", (ctrl, row_mask, bank_mask, bound_ctrl, fi))
        }
        (_, Some(old::Dpp::Lanes { sel, fi })) => format!("dpp8 {:?}", (sel, fi)),
        _ => String::new(),
    };
    n.insert("ext", ext);
}

fn image_old(n: &mut Norm, fields: &old::Fields) {
    let old::Fields::Image {
        data,
        addr,
        rsrc,
        sampler,
        dmask,
        dim,
        unorm,
        r128,
        a16,
        d16,
        tfe,
        lwe,
        cache,
    } = fields
    else {
        return;
    };
    put(n, "data", n_old(*data));
    put(
        n,
        "addr",
        addr.iter().map(|&a| n_old(a)).collect::<Vec<_>>(),
    );
    put(n, "rsrc", n_old(*rsrc));
    put(n, "sampler", sampler.map(n_old));
    put(n, "bits", (dmask, dim, unorm, r128, a16, d16, tfe, lwe));
    put(n, "cache", (cache.glc, cache.slc, cache.dlc));
}

/// The known divergence that explains a difference in field `key`, if any.
fn divergence(inst: &Instruction, key: &str) -> Option<Divergence> {
    let shape = inst.op.shape;
    match (shape, inst.fields, key) {
        (Shape::Valu(s), _, "dst") if s.dst == ValuDst::Exec => Some(Divergence::CmpxDst),
        (Shape::Buffer(_), Fields::Buffer(b), "addr") if b.addr.is_none() => {
            Some(Divergence::BufferWithoutVaddr)
        }
        (Shape::Buffer(s), Fields::Buffer(b), "data")
            if b.tfe && s.kind != crate::isa::shape::BufferKind::Load =>
        {
            Some(Divergence::BufferTfeOnStore)
        }
        (Shape::Image(s), _, "data")
            if matches!(
                s.kind,
                ImageKind::MsaaLoad | ImageKind::Bvh | ImageKind::Bvh64
            ) =>
        {
            Some(Divergence::ImageFixedData)
        }
        (Shape::Image(s), _, "addr") if s.extras & image_extras::G16 != 0 => {
            Some(Divergence::ImageG16Address)
        }
        (Shape::Flat(s), _, "addr")
            if matches!(s.kind, FlatKind::LoadAddtid | FlatKind::StoreAddtid) =>
        {
            Some(Divergence::FlatAddtid)
        }
        (Shape::Ds(_), _, "data") if inst.op.name == "ds_wrap_rtn_b32" => {
            Some(Divergence::DsWrapData1)
        }
        _ => None,
    }
}

/// Words for one instruction, with branch offsets zeroed so the old
/// decoder, which follows branches, stays inside the code.
fn sample(encoding: Encoding, opcode: u16, rng: &mut Rng) -> [u32; 5] {
    let mut w = words_for(encoding, opcode, rng);
    if matches!(encoding, Encoding::Sopp | Encoding::Sopk) {
        w[0] &= 0xFFFF_0000;
    }
    w
}

#[derive(Default)]
struct Tally {
    agree: usize,
    known: BTreeMap<Divergence, usize>,
    unexpected: Vec<String>,
    only_new: usize,
    only_old: BTreeMap<String, usize>,
    neither: usize,
    opcodes: usize,
}

/// The old decoder's reading of the instruction at the start of `words`:
/// it decodes whole programs, so the instruction is followed by `s_endpgm`
/// at each length it may have until one decodes to that length.
fn old_decode(words: &[u32; 5], len: Option<usize>) -> Option<Vec<old::Instruction>> {
    let lengths = len.map_or(1..=5, |n| n..=n);
    lengths.into_iter().find_map(|n| {
        let bytes: Vec<u8> = words[..n]
            .iter()
            .chain([&S_ENDPGM])
            .flat_map(|w| w.to_le_bytes())
            .collect();
        old::decode(&bytes)
            .ok()
            .filter(|t| len.is_some() || t[0].words.len() == n)
    })
}

fn compare(tally: &mut Tally, words: &[u32; 5], wave: WaveSize) {
    let mine = isa::decode_at(words, 0, wave);
    let theirs = old_decode(words, mine.as_ref().ok().map(|i| i.words().len())).ok_or(());
    let (mine, theirs) = match (mine, theirs) {
        (Ok(m), Ok(t)) => (m, t),
        (Ok(_), Err(())) => return tally.only_new += 1,
        (Err(e), Ok(_)) => {
            let kind = match e {
                isa::DecodeError::InvalidForm { what, .. } => what.to_owned(),
                isa::DecodeError::ReservedOperand { .. } => "a reserved operand code".to_owned(),
                e => format!("{e:?}"),
            };
            return *tally.only_old.entry(kind).or_default() += 1;
        }
        (Err(_), Err(())) => return tally.neither += 1,
    };
    match judge(&mine, &theirs[0], wave) {
        Verdict::Agree => tally.agree += 1,
        Verdict::Known(d) => *tally.known.entry(d).or_default() += 1,
        Verdict::Unexpected(what) => tally.unexpected.push(format!("{what} {words:08x?}")),
    }
}

/// How the two decoders' readings of one instruction compare.
pub(crate) enum Verdict {
    /// The same.
    Agree,
    /// Different only where this decoder differs on purpose.
    Known(Divergence),
    /// Different: a bug in one of them.
    Unexpected(String),
}

/// Compares this decoder's `mine` with the old decoder's `theirs`.
pub(crate) fn judge(mine: &Instruction, theirs: &old::Instruction, wave: WaveSize) -> Verdict {
    if theirs.name() != Some(mine.name()) || theirs.words.len() != mine.words().len() {
        return Verdict::Unexpected(format!(
            "{} vs {:?}: length {} vs {}",
            mine.name(),
            theirs.name(),
            mine.words().len(),
            theirs.words.len()
        ));
    }
    let (a, b) = (
        new_norm(mine),
        old_norm(&theirs.fields(wave == WaveSize::Wave64)),
    );
    let mut known = None;
    for (key, value) in &a {
        if b.get(key) == Some(value) {
            continue;
        }
        let Some(d) = divergence(mine, key) else {
            let what = format!("{} {key}: {value} vs {:?}", mine.name(), b.get(key));
            return Verdict::Unexpected(what);
        };
        known = Some(d);
    }
    known.map_or(Verdict::Agree, Verdict::Known)
}

#[test]
fn the_old_decoder_agrees_on_every_opcode_both_know() {
    let mut tally = Tally::default();
    for wave in [WaveSize::Wave32, WaveSize::Wave64] {
        for (seed, (encoding, opcode, _)) in (7u64..).zip(all_opcodes()) {
            tally.opcodes += 1;
            let mut rng = Rng(seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
            for _ in 0..SAMPLES {
                compare(&mut tally, &sample(encoding, opcode, &mut rng), wave);
            }
        }
    }
    eprintln!(
        "oracle: {} opcode forms x2 waves, {} agree, known divergences {:?}, only this decoder {}, \
         only the old one {:?}, neither {}, unexpected {}",
        tally.opcodes / 2,
        tally.agree,
        tally.known,
        tally.only_new,
        tally.only_old,
        tally.neither,
        tally.unexpected.len()
    );
    for u in tally.unexpected.iter().take(20) {
        eprintln!("  {u}");
    }
    assert!(tally.unexpected.is_empty());
    assert!(tally.agree > 100_000);
}
