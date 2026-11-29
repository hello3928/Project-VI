//! Image ops (MIMG) and typed buffer accesses.
//!
//! An image's descriptor is a table entry ([`super::memory::Desc::Table`]):
//! `ResourceDescriptorHeap[ViewSlots[i]]` as the texture type the
//! instruction's dimension names, sampled with
//! `SamplerDescriptorHeap[SamplerSlots[j]]` or, for a sampler the code
//! fixes, the host slot in host constants. A slot of `0xFFFFFFFF` reads
//! zeros and writes nothing. Address dwords come in the hardware's order:
//! offset, bias, compare value, derivatives, coordinates, then LOD or
//! clamp. Cube coordinates arrive as the console's face coordinates
//! (`v_cube*` and the face id) and are turned back into a direction.
//! With `A16` the coordinates, LOD and clamp are 16-bit halves, two per
//! dword, while offset, bias (a half in its own dword) and compare value
//! keep a dword each. `TFE` adds a residency code after the data, 0 since
//! every host texture is resident.
//!
//! Typed buffer loads and stores read raw dwords and convert them as the
//! format says: the instruction's (`tbuffer_*`), or the descriptor's word 3
//! when the descriptor is in registers; through a typed view when it is a
//! table entry.

use std::collections::HashMap;

use super::Refusal;
use super::emit::{Cx, OpOut, op_reg};
use super::interface::{HostConstant, TextureDim, ViewKind};
use super::memory::{BufferAccess, Desc, descriptor, linear, view_index};
use super::stage::shader_has_derivatives;
use super::text::hex;
use crate::ir::{Op, OpRef, ValueId};
use crate::isa::shape::{ImageKind, Shape, image_extras as ex};
use crate::isa::{Buffer, Fields, Image, ImageAddress, Instruction, Operand};
use crate::resource::Role;

/// Texture dimensions by the instruction's `dim` field.
const DIMS: [TextureDim; 8] = [
    TextureDim::D1,
    TextureDim::D2,
    TextureDim::D3,
    TextureDim::Cube,
    TextureDim::D1Array,
    TextureDim::D2Array,
    TextureDim::D2Ms,
    TextureDim::D2MsArray,
];

/// The HLSL type name, coordinate count and derivative count of a dimension.
fn dim_info(d: TextureDim) -> (&'static str, usize, usize) {
    match d {
        TextureDim::D1 => ("Texture1D", 1, 1),
        TextureDim::D2 => ("Texture2D", 2, 2),
        TextureDim::D3 => ("Texture3D", 3, 3),
        TextureDim::Cube => ("TextureCube", 3, 2),
        TextureDim::D1Array => ("Texture1DArray", 2, 1),
        TextureDim::D2Array => ("Texture2DArray", 3, 2),
        TextureDim::D2Ms => ("Texture2DMS", 3, 2),
        TextureDim::D2MsArray => ("Texture2DMSArray", 4, 2),
        TextureDim::CubeArray => ("TextureCubeArray", 3, 2),
    }
}

/// The address dwords of an image op.
fn address_values(cx: &mut Cx<'_>, op: &Op, i: &Image) -> Result<Vec<String>, Refusal> {
    let regs: Vec<crate::ir::Reg> = match i.addr {
        ImageAddress::Range(o) => (0..o.count()).filter_map(|d| op_reg(o, d)).collect(),
        ImageAddress::Nsa { regs, len } => regs
            .iter()
            .take(usize::from(len))
            .map(|&r| crate::ir::Reg::vgpr(r))
            .collect(),
    };
    let mut out = Vec::new();
    for r in regs {
        let v =
            cx.p.ir
                .read(op, r)
                .ok_or(Refusal::Inconsistent("an image address read"))?;
        out.push(cx.val(v)?);
    }
    Ok(out)
}

/// Address dwords in order, taken one part at a time.
struct Addr {
    words: Vec<String>,
    next: usize,
}

impl Addr {
    fn take(&mut self, n: usize) -> Result<Vec<String>, Refusal> {
        let end = self.next + n;
        let part = self.words.get(self.next..end).ok_or(Refusal::Form {
            op: "image",
            what: "fewer address dwords than the op needs",
        })?;
        self.next = end;
        Ok(part.to_vec())
    }

    /// The dwords from here on as 16-bit components, two per dword, low
    /// half first (`A16`): floats widened to 32 bits, or integers sign
    /// extended.
    fn halves(&mut self, float: bool) {
        let rest = self.words.split_off(self.next);
        for w in rest {
            if float {
                self.words.push(format!("asuint(f16tof32({w}))"));
                self.words.push(format!("asuint(f16tof32({w} >> 16))"));
            } else {
                self.words.push(format!("asuint((asint({w}) << 16) >> 16)"));
                self.words.push(format!("asuint(asint({w}) >> 16)"));
            }
        }
    }

    /// The next `n` dwords where `present`.
    fn take_if(&mut self, present: bool, n: usize) -> Result<Option<Vec<String>>, Refusal> {
        if present {
            self.take(n).map(Some)
        } else {
            Ok(None)
        }
    }
}

fn floats(v: &[String]) -> String {
    let parts: Vec<String> = v.iter().map(|s| format!("asfloat({s})")).collect();
    if parts.len() == 1 {
        parts[0].clone()
    } else {
        format!("float{}({})", parts.len(), parts.join(", "))
    }
}

fn ints(v: &[String]) -> String {
    let parts: Vec<String> = v.iter().map(|s| format!("asint({s})")).collect();
    if parts.len() == 1 {
        parts[0].clone()
    } else {
        format!("int{}({})", parts.len(), parts.join(", "))
    }
}

/// The sampler's heap slot expression and whether it is fixed.
fn sampler_slot(cx: &mut Cx<'_>, at: OpRef) -> Result<String, Refusal> {
    match descriptor(cx, at, Role::Sampler)? {
        Desc::Table {
            address,
            table,
            offset,
        } => {
            let (i, fixed) = view_index(cx, &address, table, offset, true)?;
            cx.iface.add_sampler(table, fixed);
            Ok(format!("vi_sampler_slot({i})"))
        }
        Desc::Constant(words) => fixed_sampler_slot(cx, words),
        Desc::Words(words) => {
            if let Some(&(first, table)) = cx.table_phis.descriptors.get(&(at, Role::Sampler)) {
                let address = cx.val(first)?;
                let (i, fixed) = view_index(cx, &address, table, None, true)?;
                cx.iface.add_sampler(table, fixed);
                return Ok(format!("vi_sampler_slot({i})"));
            }
            chosen_sampler(cx, &words)?.ok_or(Refusal::Descriptor("a sampler built in code"))
        }
    }
}

/// A fixed sampler takes a free host constant, else an entry of the
/// fixed-sampler table (always, where the constants are needed for other
/// values).
fn fixed_sampler_slot(cx: &mut Cx<'_>, words: [u32; 4]) -> Result<String, Refusal> {
    let constant = if cx.p.samplers_in_table {
        None
    } else {
        cx.iface
            .host_constant(HostConstant::ImmediateSampler(words))
    };
    if let Some(k) = constant {
        return Ok(format!("vi_hc({k})"));
    }
    let k = cx.iface.fixed_sampler(words).ok_or(Refusal::Descriptor(
        "more fixed samplers than the table holds",
    ))?;
    Ok(format!("vi_fixed_samplers[{k}]"))
}

/// Descriptors a path takes from one of several table entries.
#[derive(Debug, Default)]
pub(super) struct TablePhis {
    /// Phis of their dwords, assigned on each edge (by predecessor) the
    /// heap address of the dword the edge brings, not its value.
    pub addresses: HashMap<ValueId, Vec<String>>,
    /// The descriptors, by access and role: the phi of the first dword,
    /// and the table.
    pub descriptors: HashMap<(OpRef, Role), (ValueId, u8)>,
}

/// A table, and per phi of a descriptor's dwords the address each edge
/// brings.
type PhiAddresses = (u8, Vec<Vec<String>>);

/// The dwords of a table entry of `role`: 4 for samplers, 8 for views.
fn entry_dwords(role: Role) -> u32 {
    if role == Role::Sampler { 4 } else { 8 }
}

/// Samplers and image descriptors the code takes from one of several
/// table entries by path: each dword merged by a phi of one block, whose
/// argument on each edge is the same dword of a descriptor loaded from
/// one table (consecutive dwords of one load, from the start of an
/// entry: a multiple of 4 dwords for samplers, 8 for views). The phis
/// then carry the heap address of the dword each edge brings, and the
/// descriptor is the table's at the first's ([`TablePhis`]), as one
/// loaded on one path is. The phis are scalars, the same in the lanes
/// that read them (the structuring stage sees to that).
pub(super) fn find_table_phis(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    let res = cx.p.resources;
    for u in res.uses() {
        let sizes: &[usize] = match u.role {
            Role::Sampler => &[4],
            Role::Image => &[4, 8],
            _ => continue,
        };
        if u.source != crate::resource::Source::Mixed {
            continue;
        }
        let phis: Option<Vec<ValueId>> = u
            .words
            .iter()
            .map(|&w| match res.origin(w) {
                Some(crate::resource::Origin::Joined { value }) => Some(value),
                _ => None,
            })
            .collect();
        let Some(phis) = phis.filter(|p| sizes.contains(&p.len())) else {
            continue;
        };
        if let Some((table, addresses)) = phi_addresses(cx, &phis, entry_dwords(u.role))? {
            for (p, a) in phis.iter().zip(addresses) {
                cx.table_phis.addresses.insert(*p, a);
            }
            cx.table_phis
                .descriptors
                .insert((u.at, u.role), (phis[0], table));
        }
    }
    Ok(())
}

/// For [`find_table_phis`]: the table, and per phi the address of the
/// dword each edge brings; `None` where the phis do not merge table
/// entries of `entry` dwords so.
fn phi_addresses(
    cx: &Cx<'_>,
    phis: &[ValueId],
    entry: u32,
) -> Result<Option<PhiAddresses>, Refusal> {
    let ir = cx.p.ir;
    let mut args: Vec<Vec<ValueId>> = Vec::new();
    let mut block = None;
    for &p in phis {
        let Some(crate::ir::Def::Phi { block: b, index }) = ir.value(p).map(|i| i.def) else {
            return Ok(None);
        };
        let phi = ir
            .block(b)
            .and_then(|x| x.phis.get(usize::try_from(index).ok()?))
            .ok_or(Refusal::Inconsistent("a phi"))?;
        if block.is_some_and(|x| x != b) {
            return Ok(None);
        }
        block = Some(b);
        args.push(ir.args(phi).iter().map(|a| a.value).collect());
    }
    let edges = args.first().map_or(0, Vec::len);
    let mut table = None;
    let mut out = vec![Vec::with_capacity(edges); phis.len()];
    for e in 0..edges {
        let Some((t, base, first)) = loaded_dword(cx, args[0][e])? else {
            return Ok(None);
        };
        if first % entry != 0 || table.is_some_and(|x| x != t) {
            return Ok(None);
        }
        table = Some(t);
        for (k, list) in args.iter().enumerate() {
            let at = loaded_dword(cx, list[e])?;
            if at
                != Some((
                    t,
                    base,
                    first + u32::try_from(k).map_err(|_| Refusal::TooLarge)?,
                ))
            {
                return Ok(None);
            }
            out[k].push(format!(
                "(d{} + {}u)",
                base.0,
                4 * (first + u32::try_from(k).map_err(|_| Refusal::TooLarge)?)
            ));
        }
    }
    Ok(table.map(|t| (t, out)))
}

/// Where `v` is dword `n` of a descriptor load from a table: the table,
/// the load's dword 0 (which names its address variable) and `n`.
fn loaded_dword(cx: &Cx<'_>, v: ValueId) -> Result<Option<(u8, ValueId, u32)>, Refusal> {
    let Some(crate::ir::Def::Op(at)) = cx.p.ir.value(v).map(|i| i.def) else {
        return Ok(None);
    };
    let Some(&table) = cx.desc_loads.get(&at) else {
        return Ok(None);
    };
    if cx.desc_data.contains(&at) {
        return Ok(None);
    }
    let op = cx.op_at(at)?;
    let Fields::Smem(s) = cx.inst(op)?.fields else {
        return Ok(None);
    };
    let Some(data) = s.data else {
        return Ok(None);
    };
    let Some(base) = cx.dst(op, data, 0)? else {
        return Ok(None);
    };
    for n in 0..data.count() {
        if cx.dst(op, data, n)? == Some(v) {
            return Ok(Some((table, base, u32::from(n))));
        }
    }
    Ok(None)
}

/// The fixed samplers one sampler's code chooses from.
const MAX_CHOSEN_SAMPLERS: usize = 4;

/// A sampler the code picks from a few fixed ones: its first dword merged
/// by a phi from constants (a filter chosen on each path), the others
/// constants. Each choice is a fixed sampler, and the slot is that of the
/// one whose first dword the phi holds; the phi is a scalar, the same in
/// the lanes that read it (the structuring stage sees to that). `None`
/// for any other sampler built in code.
fn chosen_sampler(cx: &mut Cx<'_>, words: &[ValueId]) -> Result<Option<String>, Refusal> {
    let [first, rest @ ..] = words else {
        return Ok(None);
    };
    let rest: Option<Vec<u32>> = rest.iter().map(|&w| cx.constant_of(w)).collect();
    let (Some(&[w1, w2, w3]), Some(choices)) = (rest.as_deref(), phi_constants(cx, *first)) else {
        return Ok(None);
    };
    let x = cx.val(*first)?;
    let mut slot: Option<String> = None;
    for &c in choices.iter().rev() {
        let s = fixed_sampler_slot(cx, [c, w1, w2, w3])?;
        slot = Some(match slot {
            None => s,
            Some(other) => format!("({x} == {} ? {s} : {other})", hex(c)),
        });
    }
    Ok(slot)
}

/// The distinct constants a phi `v` merges, if it merges only constants,
/// and at most [`MAX_CHOSEN_SAMPLERS`].
fn phi_constants(cx: &Cx<'_>, v: ValueId) -> Option<Vec<u32>> {
    let ir = cx.p.ir;
    let crate::ir::Def::Phi { block, index } = ir.value(v)?.def else {
        return None;
    };
    let phi = ir.block(block)?.phis.get(usize::try_from(index).ok()?)?;
    let mut out = Vec::new();
    for a in ir.args(phi) {
        let c = cx.constant_of(a.value)?;
        if !out.contains(&c) {
            out.push(c);
        }
    }
    (out.len() > 1 && out.len() <= MAX_CHOSEN_SAMPLERS).then_some(out)
}

fn texture_slot(
    cx: &mut Cx<'_>,
    at: OpRef,
    kind: ViewKind,
    writes: bool,
) -> Result<String, Refusal> {
    match descriptor(cx, at, Role::Image)? {
        Desc::Table {
            address,
            table,
            offset,
        } => {
            let (i, fixed) = view_index(cx, &address, table, offset, false)?;
            Ok(view_slot(cx, &i, (table, fixed), kind, writes))
        }
        Desc::Words(_) => {
            let Some(&(first, table)) = cx.table_phis.descriptors.get(&(at, Role::Image)) else {
                return Err(Refusal::Descriptor("an image descriptor built in code"));
            };
            let address = cx.val(first)?;
            let (i, fixed) = view_index(cx, &address, table, None, false)?;
            Ok(view_slot(cx, &i, (table, fixed), kind, writes))
        }
        Desc::Constant(_) => Err(Refusal::Descriptor("an image descriptor built in code")),
    }
}

/// The host slot of view `i` of the table at user-data dword `table`
/// (with the index where the code fixes it), declared as `kind`.
fn view_slot(
    cx: &mut Cx<'_>,
    i: &str,
    (table, fixed): (u8, Option<u32>),
    kind: ViewKind,
    writes: bool,
) -> String {
    cx.iface.add_view(table, fixed, kind, writes);
    if writes {
        format!("vi_written_slot({i})")
    } else {
        format!("vi_view_slot({i})")
    }
}

/// The data VGPR values written per channel of `dmask`.
fn data_dsts(cx: &Cx<'_>, op: &Op, i: &Image, n: usize) -> Vec<Option<ValueId>> {
    (0..n)
        .map(|k| {
            op_reg(i.data, u8::try_from(k).unwrap_or(u8::MAX)).and_then(|r| cx.p.ir.write(op, r))
        })
        .collect()
}

pub(super) fn lower(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    inst: &Instruction,
) -> Result<OpOut, Refusal> {
    let (Fields::Image(i), Shape::Image(shape)) = (inst.fields, inst.op.shape) else {
        return Err(Refusal::Inconsistent("an image op without image fields"));
    };
    let name = inst.name();
    check_modes(name, &i, shape.kind, shape.extras)?;
    let mut dim = DIMS[usize::from(i.dim & 7)];
    if dim == TextureDim::Cube && name.contains("array") {
        dim = TextureDim::CubeArray;
    }
    let words = address_values(cx, op, &i)?;
    let mut addr = Addr { words, next: 0 };
    // Samples take their 32-bit extras (offset, bias, compare) first.
    if i.a16 && !matches!(shape.kind, ImageKind::Sample | ImageKind::Gather) {
        addr.halves(shape.kind == ImageKind::GetLod);
    }
    let mut out = match shape.kind {
        ImageKind::Sample | ImageKind::Gather => sample(
            cx,
            at,
            op,
            &i,
            (name, shape.extras, shape.kind),
            dim,
            &mut addr,
        ),
        ImageKind::Load => load(cx, at, op, &i, name, dim, &mut addr),
        ImageKind::Store => store(cx, at, op, &i, name, dim, &mut addr),
        ImageKind::Atomic => atomic(cx, at, op, &i, name, dim, &mut addr),
        ImageKind::ResInfo => resinfo(cx, at, op, &i, dim, &mut addr),
        ImageKind::GetLod => get_lod(cx, at, op, &i, dim, &mut addr),
        _ => Err(Refusal::Opcode(name)),
    }?;
    if i.tfe {
        residency(cx, op, &i, shape.kind, &mut out);
    }
    Ok(out)
}

/// The modes an image op may use: TFE on reads, 16-bit addresses where no
/// derivatives come with them; not LWE or 16-bit derivatives.
fn check_modes(name: &'static str, i: &Image, kind: ImageKind, extras: u8) -> Result<(), Refusal> {
    let refuse = |what| Err(Refusal::Form { op: name, what });
    if i.lwe {
        return refuse("LWE (a LOD warning)");
    }
    if extras & ex::G16 != 0 || (i.a16 && extras & ex::DERIV != 0) {
        return refuse("16-bit derivatives");
    }
    let reads = matches!(
        kind,
        ImageKind::Sample | ImageKind::Gather | ImageKind::Load
    );
    if i.tfe && !reads {
        return refuse("TFE on an op that returns no texels");
    }
    Ok(())
}

/// `TFE`: the dword after the data is the texel's residency code, 0 for a
/// resident texel, which every host texture is.
fn residency(cx: &Cx<'_>, op: &Op, i: &Image, kind: ImageKind, out: &mut OpOut) {
    let texels = if kind == ImageKind::Gather {
        4
    } else {
        i.dmask.count_ones()
    };
    let dwords = if i.d16 { texels.div_ceil(2) } else { texels };
    let status = u8::try_from(dwords).unwrap_or(u8::MAX);
    if let Some(v) = op_reg(i.data, status).and_then(|r| cx.p.ir.write(op, r)) {
        out.def(v, "0u");
    }
}

/// Coordinates as the sampling call takes them.
fn sample_coords(dim: TextureDim, c: &[String]) -> String {
    match dim {
        TextureDim::Cube => format!(
            "vi_cube_dir(asfloat({}), asfloat({}), asfloat({}))",
            c[0], c[1], c[2]
        ),
        TextureDim::CubeArray => format!(
            "float4(vi_cube_dir(asfloat({0}), asfloat({1}), asfloat({2})), floor(asfloat({2}) / 8.0f))",
            c[0], c[1], c[2]
        ),
        _ => floats(c),
    }
}

/// A constant offset dword as `int2`/`int3`, if the value is a constant.
fn offset_arg(cx: &Cx<'_>, op: &Op, i: &Image, dim: TextureDim) -> Result<String, Refusal> {
    let first = match i.addr {
        ImageAddress::Range(o) => op_reg(o, 0),
        ImageAddress::Nsa { regs, .. } => Some(crate::ir::Reg::vgpr(regs[0])),
    };
    let v = first
        .and_then(|r| cx.p.ir.read(op, r))
        .ok_or(Refusal::Inconsistent("an offset read"))?;
    let c = cx.constant_of(v).ok_or(Refusal::Form {
        op: "image_sample_o",
        what: "an offset computed in code",
    })?;
    let f = |s: u32| {
        let b = (c >> s) & 0x3F;
        i32::try_from(b).unwrap_or(0) - if b & 0x20 != 0 { 64 } else { 0 }
    };
    Ok(match dim_info(dim).1 {
        1 => format!("{}", f(0)),
        3 if dim == TextureDim::D3 => format!("int3({}, {}, {})", f(0), f(8), f(16)),
        _ => format!("int2({}, {})", f(0), f(8)),
    })
}

/// The address parts of a sampling op, as HLSL expressions.
struct SampleParts<'s> {
    uv: &'s str,
    off: &'s str,
    bias: Option<&'s Vec<String>>,
    cmp: Option<&'s Vec<String>>,
    deriv: Option<&'s (Vec<String>, Vec<String>)>,
    lod: Option<&'s Vec<String>>,
}

/// The sampling method call for an op's kind and address parts.
fn sample_call(
    cx: &Cx<'_>,
    i: &Image,
    (name, extras, kind): (&'static str, u8, ImageKind),
    p: &SampleParts<'_>,
) -> Result<String, Refusal> {
    let (uv, off, bias, cmp, deriv, lod) = (p.uv, p.off, p.bias, p.cmp, p.deriv, p.lod);
    let lz = name.contains("_lz");
    let call = match (kind, cmp) {
        (ImageKind::Gather, None) => {
            let c = ["Red", "Green", "Blue", "Alpha"]
                [usize::try_from(i.dmask.trailing_zeros().min(3)).unwrap_or(0)];
            format!("Gather{c}(S, {uv}{off})")
        }
        (ImageKind::Gather, Some(z)) => format!("GatherCmpRed(S, {uv}, asfloat({}){off})", z[0]),
        (_, Some(z)) if lz => format!("SampleCmpLevelZero(S, {uv}, asfloat({}){off}).xxxx", z[0]),
        (_, Some(z))
            if lod.is_none() && deriv.is_none() && bias.is_none() && shader_has_derivatives(cx) =>
        {
            format!("SampleCmp(S, {uv}, asfloat({}){off}).xxxx", z[0])
        }
        (_, Some(_)) => {
            return Err(Refusal::Form {
                op: name,
                what: "a compare with LOD, bias or gradients",
            });
        }
        _ if lz => format!("SampleLevel(S, {uv}, 0.0f{off})"),
        _ if extras & ex::LOD != 0 => {
            let l = lod.map_or("0u".to_owned(), |l| l[0].clone());
            format!("SampleLevel(S, {uv}, asfloat({l}){off})")
        }
        _ if deriv.is_some() => {
            let (dx, dy) = deriv
                .map(|(x, y)| (floats(x), floats(y)))
                .unwrap_or_default();
            format!("SampleGrad(S, {uv}, {dx}, {dy}{off})")
        }
        _ if bias.is_some() && shader_has_derivatives(cx) => {
            let b = bias.map_or("0u".to_owned(), |b| b[0].clone());
            format!("SampleBias(S, {uv}, asfloat({b}){off})")
        }
        _ if shader_has_derivatives(cx) => format!("Sample(S, {uv}{off})"),
        _ => format!("SampleLevel(S, {uv}, 0.0f{off})"),
    };
    Ok(call)
}

/// What a sample takes before its derivatives: the offset (as the
/// call's argument), bias and compare value, a dword each; with `A16` the
/// bias is a half, and the address from there on is unpacked.
type Extras = (Option<String>, Option<Vec<String>>, Option<Vec<String>>);

fn sample_extras(
    cx: &mut Cx<'_>,
    op: &Op,
    i: &Image,
    (extras, dim): (u8, TextureDim),
    a: &mut Addr,
) -> Result<Extras, Refusal> {
    let offset = if extras & ex::OFFSET != 0 {
        a.take(1)?;
        Some(offset_arg(cx, op, i, dim)?)
    } else {
        None
    };
    let mut bias = a.take_if(extras & ex::BIAS != 0, 1)?;
    let cmp = a.take_if(extras & ex::COMPARE != 0, 1)?;
    if i.a16 {
        if let Some(b) = bias.as_mut() {
            b[0] = format!("asuint(f16tof32({}))", b[0]);
        }
        a.halves(true);
    }
    Ok((offset, bias, cmp))
}

fn sample(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    i: &Image,
    (name, extras, kind): (&'static str, u8, ImageKind),
    dim: TextureDim,
    a: &mut Addr,
) -> Result<OpOut, Refusal> {
    let (ty, ncoords, nderiv) = dim_info(dim);
    if matches!(dim, TextureDim::D2Ms | TextureDim::D2MsArray) {
        return Err(Refusal::Form {
            op: name,
            what: "sampling a multisampled image",
        });
    }
    let (offset, bias, cmp) = sample_extras(cx, op, i, (extras, dim), a)?;
    let deriv = match a.take_if(extras & ex::DERIV != 0, nderiv)? {
        Some(dx) => Some((dx, a.take(nderiv)?)),
        None => None,
    };
    let coords = a.take(ncoords)?;
    let lod = a.take_if(extras & (ex::LOD | ex::CLAMP) != 0, 1)?;
    let uv = sample_coords(dim, &coords);
    let off = offset.map(|o| format!(", {o}")).unwrap_or_default();
    let parts = SampleParts {
        uv: &uv,
        off: &off,
        bias: bias.as_ref(),
        cmp: cmp.as_ref(),
        deriv: deriv.as_ref(),
        lod: lod.as_ref(),
    };
    let call = sample_call(cx, i, (name, extras, kind), &parts)?;
    if extras & ex::CLAMP != 0 && extras & ex::LOD == 0 {
        return Err(Refusal::Form {
            op: name,
            what: "a LOD clamp",
        });
    }
    let comparison = cmp.is_some();
    let tex = texture_slot(cx, at, ViewKind::Texture(dim), false)?;
    let smp = sampler_slot(cx, at)?;
    let sampler_ty = if comparison {
        "SamplerComparisonState"
    } else {
        "SamplerState"
    };
    let mut out = OpOut::default();
    let r = cx.out.temp();
    out.pure.push(format!("float4 {r} = 0.0f;"));
    out.pure
        .push(format!("{{ uint ts = {tex}; uint ss = {smp};"));
    out.pure.push(format!(
        "[branch] if (ts != 0xFFFFFFFFu && ss != 0xFFFFFFFFu) {{ {ty}<float4> T = ResourceDescriptorHeap[NonUniformResourceIndex(ts)]; {sampler_ty} S = SamplerDescriptorHeap[NonUniformResourceIndex(ss)]; {r} = T.{call}; }} }}"
    ));
    if kind == ImageKind::Gather {
        write_gather(cx, op, i, &r, &mut out);
    } else {
        write_channels(cx, op, i, &r, &mut out);
    }
    Ok(out)
}

/// Writes the channels of `dmask` from the `float4` `r` (or `uint4` bits).
fn write_channels(cx: &Cx<'_>, op: &Op, i: &Image, r: &str, out: &mut OpOut) {
    let chans: Vec<usize> = (0..4).filter(|c| i.dmask >> c & 1 != 0).collect();
    write_these(cx, op, i, r, &chans, out);
}

/// The four texels of a gather: its mask picks the channel gathered, and
/// all four values are written.
fn write_gather(cx: &Cx<'_>, op: &Op, i: &Image, r: &str, out: &mut OpOut) {
    write_these(cx, op, i, r, &[0, 1, 2, 3], out);
}

/// Writes components `chans` of the `float4` `r` to the data VGPRs.
fn write_these(cx: &Cx<'_>, op: &Op, i: &Image, r: &str, chans: &[usize], out: &mut OpOut) {
    let comp = ["x", "y", "z", "w"];
    if i.d16 {
        let dsts = data_dsts(cx, op, i, chans.len().div_ceil(2));
        for (k, pair) in chans.chunks(2).enumerate() {
            let lo = format!("f32tof16({r}.{})", comp[pair[0]]);
            let hi = pair
                .get(1)
                .map_or("0u".to_owned(), |&c| format!("f32tof16({r}.{})", comp[c]));
            if let Some(Some(v)) = dsts.get(k) {
                out.def(*v, format!("({lo} | ({hi} << 16))"));
            }
        }
        return;
    }
    let dsts = data_dsts(cx, op, i, chans.len());
    for (k, &c) in chans.iter().enumerate() {
        if let Some(Some(v)) = dsts.get(k) {
            out.def(*v, format!("asuint({r}.{})", comp[c]));
        }
    }
}

/// Integer coordinates for loads and stores, with the mip level last.
fn load_coords(dim: TextureDim, c: &[String], mip: Option<&String>) -> String {
    let mut parts: Vec<String> = c.iter().map(|s| format!("asint({s})")).collect();
    if matches!(dim, TextureDim::Cube | TextureDim::CubeArray) {
        parts.truncate(3);
    }
    if !matches!(dim, TextureDim::D2Ms | TextureDim::D2MsArray) {
        parts.push(mip.map_or("0".to_owned(), |m| format!("asint({m})")));
    }
    if parts.len() == 1 {
        parts[0].clone()
    } else {
        format!("int{}({})", parts.len(), parts.join(", "))
    }
}

fn load(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    i: &Image,
    name: &'static str,
    dim: TextureDim,
    a: &mut Addr,
) -> Result<OpOut, Refusal> {
    let (ty, ncoords, _) = dim_info(dim);
    let coords = a.take(ncoords)?;
    let mip = if name.contains("_mip") {
        Some(a.take(1)?[0].clone())
    } else {
        None
    };
    let (ty, call) = match dim {
        TextureDim::Cube | TextureDim::CubeArray => (
            "Texture2DArray",
            format!("Load({})", load_coords(dim, &coords, mip.as_ref())),
        ),
        TextureDim::D2Ms | TextureDim::D2MsArray => {
            let (c, s) = coords.split_at(ncoords - 1);
            (ty, format!("Load({}, asint({}))", ints(c), s[0]))
        }
        _ => (
            ty,
            format!("Load({})", load_coords(dim, &coords, mip.as_ref())),
        ),
    };
    let tex = texture_slot(cx, at, ViewKind::Texture(dim), false)?;
    let mut out = OpOut::default();
    let r = cx.out.temp();
    out.pure.push(format!("float4 {r} = 0.0f;"));
    out.pure.push(format!(
        "{{ uint ts = {tex}; [branch] if (ts != 0xFFFFFFFFu) {{ {ty}<float4> T = ResourceDescriptorHeap[NonUniformResourceIndex(ts)]; {r} = T.{call}; }} }}"
    ));
    write_channels(cx, op, i, &r, &mut out);
    Ok(out)
}

/// The texture type and coordinate of a writable view.
fn rw_access(dim: TextureDim, c: &[String]) -> Result<(&'static str, String), Refusal> {
    Ok(match dim {
        TextureDim::D1 => ("RWTexture1D", format!("asuint({})", c[0])),
        TextureDim::D2 => (
            "RWTexture2D",
            format!("uint2(asuint({}), asuint({}))", c[0], c[1]),
        ),
        TextureDim::D3 | TextureDim::D2Array | TextureDim::Cube => {
            let t = if dim == TextureDim::D3 {
                "RWTexture3D"
            } else {
                "RWTexture2DArray"
            };
            (
                t,
                format!(
                    "uint3(asuint({}), asuint({}), asuint({}))",
                    c[0], c[1], c[2]
                ),
            )
        }
        TextureDim::D1Array => (
            "RWTexture1DArray",
            format!("uint2(asuint({}), asuint({}))", c[0], c[1]),
        ),
        _ => {
            return Err(Refusal::Form {
                op: "image_store",
                what: "a multisampled or cube array image",
            });
        }
    })
}

fn store(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    i: &Image,
    name: &'static str,
    dim: TextureDim,
    a: &mut Addr,
) -> Result<OpOut, Refusal> {
    if i.d16 || name.contains("_mip") {
        return Err(Refusal::Form {
            op: name,
            what: "16-bit data or a mip level",
        });
    }
    let (_, ncoords, _) = dim_info(dim);
    let coords = a.take(ncoords)?;
    let (ty, c) = rw_access(dim, &coords)?;
    let mut chans = Vec::new();
    let mut k = 0u8;
    for ch in 0..4 {
        if i.dmask >> ch & 1 != 0 {
            chans.push(format!("asfloat({})", cx.operand(op, i.data, k)?));
            k += 1;
        } else {
            chans.push("0.0f".into());
        }
    }
    let tex = texture_slot(cx, at, ViewKind::Texture(dim), true)?;
    let mut out = OpOut::default();
    out.effects.push(format!(
        "{{ uint ts = {tex}; if (ts != 0xFFFFFFFFu) {{ {ty}<float4> T = ResourceDescriptorHeap[NonUniformResourceIndex(ts)]; T[{c}] = float4({}); }} }}",
        chans.join(", ")
    ));
    Ok(out)
}

#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn atomic(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    i: &Image,
    name: &'static str,
    dim: TextureDim,
    a: &mut Addr,
) -> Result<OpOut, Refusal> {
    let stem = name.strip_prefix("image_atomic_").unwrap_or(name);
    let f = match stem {
        "add" => "InterlockedAdd",
        "umin" | "smin" => "InterlockedMin",
        "umax" | "smax" => "InterlockedMax",
        "and" => "InterlockedAnd",
        "or" => "InterlockedOr",
        "xor" => "InterlockedXor",
        "swap" => "InterlockedExchange",
        _ => return Err(Refusal::Opcode(name)),
    };
    let (_, ncoords, _) = dim_info(dim);
    let coords = a.take(ncoords)?;
    let (ty, c) = rw_access(dim, &coords)?;
    let signed = stem.starts_with('s') && stem != "swap";
    let elem = if signed { "int" } else { "uint" };
    let v = cx.operand(op, i.data, 0)?;
    let v = if signed { format!("asint({v})") } else { v };
    let tex = texture_slot(cx, at, ViewKind::TextureUint(dim), true)?;
    let mut out = OpOut::default();
    let ret = if i.cache.glc {
        op_reg(i.data, 0).and_then(|r| cx.p.ir.write(op, r))
    } else {
        None
    };
    let r = cx.out.temp();
    let assign = match ret {
        Some(rv) => {
            let n = cx.name_def(rv)?;
            out.effect_defs.push(rv);
            format!(" {n} = asuint({r});")
        }
        None => String::new(),
    };
    out.effects.push(format!(
        "{{ uint ts = {tex}; {elem} {r} = 0; if (ts != 0xFFFFFFFFu) {{ {ty}<{elem}> T = ResourceDescriptorHeap[NonUniformResourceIndex(ts)]; {f}(T[{c}], {v}, {r}); }}{assign} }}"
    ));
    Ok(out)
}

fn resinfo(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    i: &Image,
    dim: TextureDim,
    a: &mut Addr,
) -> Result<OpOut, Refusal> {
    let mip = a.take(1)?[0].clone();
    let (ty, _, _) = dim_info(dim);
    let tex = texture_slot(cx, at, ViewKind::Texture(dim), false)?;
    let r = cx.out.temp();
    let call = match dim {
        TextureDim::D1 => format!("T.GetDimensions({mip}, {r}.x, {r}.w);"),
        TextureDim::D2 | TextureDim::Cube => {
            format!("T.GetDimensions({mip}, {r}.x, {r}.y, {r}.w);")
        }
        TextureDim::D3 | TextureDim::D2Array | TextureDim::CubeArray | TextureDim::D1Array => {
            format!("T.GetDimensions({mip}, {r}.x, {r}.y, {r}.z, {r}.w);")
        }
        _ => {
            return Err(Refusal::Form {
                op: "image_get_resinfo",
                what: "a multisampled image",
            });
        }
    };
    let mut out = OpOut::default();
    out.pure.push(format!("uint4 {r} = 0u;"));
    out.pure.push(format!(
        "{{ uint ts = {tex}; [branch] if (ts != 0xFFFFFFFFu) {{ {ty}<float4> T = ResourceDescriptorHeap[NonUniformResourceIndex(ts)]; {call} }} }}"
    ));
    let f = cx.out.temp();
    out.pure.push(format!("float4 {f} = asfloat({r});"));
    write_channels(cx, op, i, &f, &mut out);
    Ok(out)
}

fn get_lod(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    i: &Image,
    dim: TextureDim,
    a: &mut Addr,
) -> Result<OpOut, Refusal> {
    if !shader_has_derivatives(cx) {
        return Err(Refusal::Form {
            op: "image_get_lod",
            what: "outside a program with derivatives",
        });
    }
    let (ty, ncoords, _) = dim_info(dim);
    let coords = a.take(ncoords.min(if dim == TextureDim::Cube { 3 } else { ncoords }))?;
    let uv = sample_coords(dim, &coords);
    let tex = texture_slot(cx, at, ViewKind::Texture(dim), false)?;
    let smp = sampler_slot(cx, at)?;
    let r = cx.out.temp();
    let mut out = OpOut::default();
    out.pure.push(format!("float4 {r} = 0.0f;"));
    out.pure.push(format!(
        "{{ uint ts = {tex}; uint ss = {smp}; [branch] if (ts != 0xFFFFFFFFu && ss != 0xFFFFFFFFu) {{ {ty}<float4> T = ResourceDescriptorHeap[NonUniformResourceIndex(ts)]; SamplerState S = SamplerDescriptorHeap[NonUniformResourceIndex(ss)]; {r}.x = T.CalculateLevelOfDetail(S, {uv}); {r}.y = T.CalculateLevelOfDetailUnclamped(S, {uv}); }} }}"
    ));
    write_channels(cx, op, i, &r, &mut out);
    Ok(out)
}

/// `buffer_*_format_*` and `tbuffer_*`: typed buffer accesses.
/// `buffer_store_format_*` (and `_d16_`) through a typed view of a
/// table: the channels as floats, which the view converts to its format
/// (16-bit data as halves). Fewer than four leave the format's others as
/// they are: the element is loaded and the others written back (a store
/// of another wave to those channels of the same element in between is
/// lost; the console writes only the channels' bytes). A typed store to
/// memory would need the format's encoding, and is refused.
fn typed_store(
    cx: &mut Cx<'_>,
    op: &Op,
    (name, chans, d16): (&'static str, usize, bool),
    b: &Buffer,
    desc: &Desc,
    (index, offset): (&str, &str),
) -> Result<OpOut, Refusal> {
    let refuse = |what| Err(Refusal::Form { op: name, what });
    if !(1..=4).contains(&chans) {
        return refuse("a typed store of no channel");
    }
    // The host view is of the descriptor's format, not the op's own.
    if b.format.is_some() {
        return refuse("a typed store in a format of its own");
    }
    let Desc::Table {
        address,
        table,
        offset: fixed_at,
    } = desc
    else {
        return refuse("a typed store to memory");
    };
    let data = b
        .data
        .ok_or(Refusal::Inconsistent("a typed store without data"))?;
    let (i, fixed) = view_index(cx, address, *table, *fixed_at, false)?;
    cx.iface.add_view(*table, fixed, ViewKind::Typed, true);
    let element = typed_element(cx, address, &i, (index, offset))?;
    let mut out = OpOut::default();
    let kept = cx.out.temp();
    if chans < 4 {
        out.effects
            .push(format!("float4 {kept} = vi_typed_load({i}, {element});"));
    }
    let mut values = Vec::new();
    for k in 0..4u8 {
        if usize::from(k) >= chans {
            values.push(format!("{kept}.{}", ["x", "y", "z", "w"][usize::from(k)]));
            continue;
        }
        let v = if d16 {
            let word = cx.operand(op, data, k / 2)?;
            format!("f16tof32({word} >> {}u)", 16 * (k % 2))
        } else {
            format!("asfloat({})", cx.operand(op, data, k)?)
        };
        values.push(v);
    }
    out.effects.push(format!(
        "vi_typed_store({i}, {element}, float4({}));",
        values.join(", ")
    ));
    Ok(out)
}

/// The element of a typed view at record `index` and byte `offset`: the
/// host views a typed buffer in elements of its descriptor's format, so
/// the record's byte address (`index` times the descriptor's stride, plus
/// `offset`) over the format's size, which the program reads from the
/// descriptor's dword 3. A format of no known size is past the view's end:
/// a load reads 0 and a store is dropped.
fn typed_element(
    cx: &mut Cx<'_>,
    address: &str,
    view: &str,
    (index, offset): (&str, &str),
) -> Result<String, Refusal> {
    cx.iface.view_strides = true;
    let word3 = super::memory::heap_word(cx, false, address, 3)?;
    Ok(format!(
        "vi_typed_element({index}, vi_view_stride({view}), {offset}, {word3})"
    ))
}

pub(super) fn buffer_format(
    cx: &mut Cx<'_>,
    op: &Op,
    inst: &Instruction,
    b: &Buffer,
    desc: &Desc,
    (index, offset): (&str, &str),
) -> Result<OpOut, Refusal> {
    let name = inst.name();
    let chans = name.rsplit('_').next().map_or(0, str::len);
    let d16 = name.contains("_d16_");
    let store = name.contains("store");
    let mut out = OpOut::default();
    if store {
        return typed_store(cx, op, (name, chans, d16), b, desc, (index, offset));
    }
    let fmt = match (b.format, desc) {
        (Some(f), _) => hex(u32::from(f)),
        (None, Desc::Words(w)) if w.len() >= 4 => format!("(({} >> 12) & 0x7Fu)", cx.val(w[3])?),
        (
            None,
            Desc::Table {
                address,
                table,
                offset: fixed_at,
            },
        ) => {
            let (i, fixed) = view_index(cx, address, *table, *fixed_at, false)?;
            cx.iface.add_view(*table, fixed, ViewKind::Typed, false);
            let element = typed_element(cx, address, &i, (index, offset))?;
            let r = cx.out.temp();
            out.pure
                .push(format!("float4 {r} = vi_typed_load({i}, {element});"));
            write_typed(cx, op, b, &format!("asuint({r})"), chans, d16, &mut out)?;
            return Ok(out);
        }
        _ => {
            return Err(Refusal::Descriptor(
                "a typed buffer descriptor of this kind",
            ));
        }
    };
    let mem = BufferAccess::of(cx, desc, false)?;
    let (addr, bound) = linear(cx, &mem, index, offset, b.idxen);
    let r = cx.out.temp();
    let window: Vec<String> = (0..5)
        .map(|k| mem.load(&format!("(({addr} & ~3u) + {}u)", 4 * k), &bound))
        .collect();
    out.pure.push(format!(
        "uint4 {r} = vi_format_decode(vi_window(uint4({}, {}, {}, {}), {}, {addr} & 3u), {fmt});",
        window[0], window[1], window[2], window[3], window[4]
    ));
    let swz = match (b.format, desc) {
        (None, Desc::Words(w)) => format!("vi_swizzle({r}, {}, {fmt})", cx.val(w[3])?),
        _ => r.clone(),
    };
    write_typed(cx, op, b, &swz, chans, d16, &mut out)?;
    Ok(out)
}

/// Writes `chans` channels of the `uint4` `r` (float bits or integers).
fn write_typed(
    cx: &mut Cx<'_>,
    op: &Op,
    b: &Buffer,
    r: &str,
    chans: usize,
    d16: bool,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let data = b
        .data
        .ok_or(Refusal::Inconsistent("a typed load without data"))?;
    let comp = ["x", "y", "z", "w"];
    if d16 {
        for k in 0..chans.div_ceil(2) {
            if let Some(v) = cx.dst(op, data, u8::try_from(k).unwrap_or(0))? {
                let lo = format!("f32tof16(asfloat({r}.{}))", comp[2 * k]);
                let hi = if 2 * k + 1 < chans {
                    format!("f32tof16(asfloat({r}.{}))", comp[2 * k + 1])
                } else {
                    "0u".into()
                };
                out.def(v, format!("({lo} | ({hi} << 16))"));
            }
        }
        return Ok(());
    }
    for (k, c) in comp.iter().enumerate().take(chans) {
        if let Some(v) = cx.dst(op, data, u8::try_from(k).unwrap_or(0))? {
            out.def(v, format!("{r}.{c}"));
        }
    }
    Ok(())
}

#[allow(dead_code, reason = "the operand form is checked by the decoder")]
fn _operand_is_vgpr(o: Operand) -> bool {
    o.is_vgpr()
}
