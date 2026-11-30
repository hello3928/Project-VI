//! Memory: scalar loads, buffer and global accesses, LDS, and where each
//! descriptor comes from.
//!
//! A descriptor loaded from a table (`s_load` at a table base plus a
//! constant or computed offset) is not loaded: each dword the load would
//! write holds its own byte address instead, and an access through it
//! reads `ResourceDescriptorHeap[ViewSlots[address / 32]]` (samplers:
//! `/ 16`). Those dwords may be copied but never read as data
//! ([`check_descriptor_values`]); a descriptor whose bits the code patches
//! is refused, since the host binds the table entry as it is. A buffer
//! descriptor in
//! registers (built around a root descriptor's address, or loaded as data)
//! is decoded where it is used: base, stride and records, and the access
//! goes through the page table to the section holding the address. Loads
//! from the program's own code (constant tables after it, through
//! `s_getpc_b64`) read a copy of the code. LDS is group-shared memory,
//! bounds checked as the console does (reads 0, writes dropped).

use std::collections::{HashMap, HashSet};

use super::Refusal;
use super::emit::{Cx, OpOut, Reader, op_reg};
use super::interface::{HostConstant, UserSource, ViewKind};
use super::text::hex;
use crate::container::RootKind;
use crate::ir::{Op, OpClass, OpRef, Reg, ValueId};
use crate::isa::shape::{BufferKind, FlatKind, Shape, SmemKind};
use crate::isa::{Buffer, Fields, Flat, Instruction, Operand};
use crate::resource::{Base, Role, Source};

/// The high dword `s_getpc_b64` gives: no title address has it, so an
/// address with it is in the program's code.
pub(super) const CODE_HIGH: u32 = 0xC0DE_0000;

/// Where an access's descriptor comes from.
#[derive(Debug, Clone)]
pub(super) enum Desc {
    /// In a table: the expression of its byte address, the user-data
    /// dword of the table base, and its constant byte offset in the table
    /// where the code fixes it.
    Table {
        address: String,
        table: u8,
        offset: Option<i64>,
    },
    /// In registers: the values of its dwords.
    Words(Vec<ValueId>),
    /// Constants in the code.
    Constant([u32; 4]),
}

/// The descriptor loads, by op, and the table each reads: every scalar
/// load at a table's or heap's base, whether an access names it as its
/// descriptor or the code builds one from its dwords (a heap holds
/// descriptors only), except one that gives a global access its base.
fn descriptor_loads(cx: &Cx<'_>) -> HashMap<OpRef, u8> {
    let res = cx.p.resources;
    let mut out = HashMap::new();
    let named = loaded_descriptors(cx);
    let only_global = |load: OpRef| {
        let roles = || named.iter().filter(move |(l, _)| *l == load);
        roles().next().is_some() && roles().all(|&(_, role)| role == Role::GlobalBase)
    };
    for l in res.scalar_loads() {
        if only_global(l.at) {
            continue;
        }
        let load = l.at;
        if let Base::UserData {
            sgpr,
            param: Some(p),
        } = l.base
            && matches!(
                p.kind,
                RootKind::Table | RootKind::ResourceHeap | RootKind::SamplerHeap
            )
            && let Some(d) = user_dword(cx, sgpr)
        {
            out.insert(load, d);
        }
    }
    out
}

/// The loads descriptors come from, with what each is for: a use's own
/// load, and the loads a sampler's or image's dwords are merged from by phis
/// ([`super::image::find_table_phis`]).
fn loaded_descriptors(cx: &Cx<'_>) -> Vec<(OpRef, Role)> {
    let res = cx.p.resources;
    let ir = cx.p.ir;
    let mut out = Vec::new();
    for u in res.uses() {
        match u.source {
            Source::Loaded { load, .. } => out.push((load, u.role)),
            Source::Mixed if matches!(u.role, Role::Sampler | Role::Image) => {
                for &w in &u.words {
                    let Some(crate::resource::Origin::Joined { value }) = res.origin(w) else {
                        continue;
                    };
                    let Some(crate::ir::Def::Phi { block, index }) = ir.value(value).map(|i| i.def)
                    else {
                        continue;
                    };
                    let phi = ir
                        .block(block)
                        .and_then(|b| b.phis.get(usize::try_from(index).ok()?));
                    for a in phi.map(|p| ir.args(p)).unwrap_or_default() {
                        if let Some(crate::ir::Def::Op(at)) = ir.value(a.value).map(|i| i.def)
                            && cx
                                .op_at(at)
                                .is_ok_and(|op| op.class == OpClass::ScalarMemory)
                        {
                            out.push((at, u.role));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// The user-data dword SGPR `sgpr` holds.
fn user_dword(cx: &Cx<'_>, sgpr: u8) -> Option<u8> {
    let first = cx.p.native.stage.user_sgpr(0);
    u8::try_from(u16::from(sgpr).checked_sub(first)?).ok()
}

/// Finds the descriptor loads whose dwords some op reads as data (a
/// texture's size, a null test): those dwords are loaded from the title's
/// heap through the page table, at the heap address the host passes.
pub(super) fn check_descriptor_values(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    cx.desc_loads = descriptor_loads(cx);
    let ir = cx.p.ir;
    let loads: Vec<OpRef> = cx.desc_loads.keys().copied().collect();
    for at in loads {
        let op = cx.op_at(at)?;
        let mut work: Vec<ValueId> = ir.writes(op).iter().map(|w| w.value).collect();
        let mut seen: HashSet<ValueId> = work.iter().copied().collect();
        let bound = ir.values().len() + 1;
        for _ in 0..bound {
            let Some(v) = work.pop() else {
                break;
            };
            let mut data = false;
            for r in cx.readers_of(v).to_vec() {
                let next = match r {
                    Reader::Phi(p) => vec![p],
                    Reader::Branch(_) => {
                        data = true;
                        Vec::new()
                    }
                    Reader::Op(r) => {
                        let next = descriptor_reader(cx, r, v)?;
                        data |= next.is_none();
                        next.unwrap_or_default()
                    }
                };
                work.extend(next.into_iter().filter(|n| seen.insert(*n)));
            }
            if data {
                cx.desc_data.insert(at);
                break;
            }
        }
    }
    Ok(())
}

/// What a reader of descriptor dword `v` passes it on to; `None` when it
/// reads it as data. A memory op reads it as a descriptor, except where
/// `v` is a word of a buffer descriptor the code builds of words of other
/// origins ([`Desc::Words`]), which reads its words as data, or is no word
/// of a descriptor at all (a pointer the op loads through, an offset).
fn descriptor_reader(cx: &Cx<'_>, at: OpRef, v: ValueId) -> Result<Option<Vec<ValueId>>, Refusal> {
    let ir = cx.p.ir;
    let op = cx.op_at(at)?;
    match op.class {
        OpClass::VectorMemory | OpClass::ScalarMemory => {
            let uses = || cx.p.resources.uses().iter().filter(|u| u.at == at);
            let word = |role| register_words(cx, at, role).is_ok_and(|w| w.contains(&v));
            let built = uses().any(|u| {
                matches!(u.role, Role::Buffer | Role::ScalarBuffer)
                    && !matches!(u.source, Source::Loaded { .. } | Source::Constant)
                    && word(u.role)
            });
            let descriptor = uses().any(|u| u.role != Role::GlobalBase && word(u.role));
            Ok((descriptor && !built).then(Vec::new))
        }
        OpClass::Scalar => {
            // An op other than a copy computes with the dwords: a
            // descriptor built from them in registers is decoded from
            // their values, which the heap then has to give.
            let copy = matches!(
                cx.inst(op)?.name(),
                "s_mov_b32" | "s_mov_b64" | "s_cselect_b32" | "s_cselect_b64"
            );
            if !copy {
                return Ok(None);
            }
            let mut next = Vec::new();
            for w in ir.writes(op) {
                if w.reg == Reg::SCC && cx.is_read(w.value) {
                    return Ok(None);
                }
                next.push(w.value);
            }
            Ok(Some(next))
        }
        _ => Ok(None),
    }
}

/// The descriptor of `role` at `at`.
pub(super) fn descriptor(cx: &mut Cx<'_>, at: OpRef, role: Role) -> Result<Desc, Refusal> {
    let res = cx.p.resources;
    let u = res
        .uses()
        .iter()
        .find(|u| u.at == at && u.role == role)
        .ok_or(Refusal::Inconsistent(
            "an access without a traced descriptor",
        ))?;
    match u.source {
        Source::Loaded { patched: true, .. } => Err(patched(role)),
        Source::Loaded { load, first, .. } => {
            let Some(&table) = cx.desc_loads.get(&load) else {
                return vertex_table_entry(cx, (at, role), load);
            };
            // The load keeps its address in `d<dword 0>` ([`descriptor_load`]);
            // a descriptor from dword `first` lies `4 * first` bytes on.
            let lop = cx.op_at(load)?;
            let data = match cx.inst(lop)?.fields {
                Fields::Smem(s) => s.data,
                _ => None,
            };
            let w = data
                .map(|d| cx.dst(lop, d, 0))
                .transpose()?
                .flatten()
                .ok_or(Refusal::Inconsistent("a descriptor load without dword 0"))?;
            let address = format!("(d{} + {}u)", w.0, 4 * u32::from(first));
            let offset = res
                .scalar_loads()
                .iter()
                .find(|l| l.at == load)
                .and_then(|l| match l.offset {
                    crate::resource::Offset::Constant(c) => Some(c + 4 * i64::from(first)),
                    crate::resource::Offset::Dynamic { .. } => None,
                });
            Ok(Desc::Table {
                address,
                table,
                offset,
            })
        }
        Source::Constant => {
            let mut words = [0u32; 4];
            for (slot, o) in words.iter_mut().zip(&u.words) {
                if let Some(crate::resource::Origin::Constant(c)) = res.origin(*o) {
                    *slot = c;
                }
            }
            Ok(Desc::Constant(words))
        }
        _ => {
            let words = register_words(cx, at, role)?;
            let constants: Vec<u32> = words.iter().filter_map(|&w| cx.constant_of(w)).collect();
            match <[u32; 4]>::try_from(constants.as_slice()) {
                Ok(c) if role == Role::Sampler => Ok(Desc::Constant(c)),
                _ => Ok(Desc::Words(words)),
            }
        }
    }
}

/// The descriptor of `role` at `at` that scalar load `load` read from
/// memory, not from a table: a vertex buffer table entry
/// ([`from_vertex_table`]) is the dwords the load read, through the page
/// table like any other load from title memory ([`smem`]); any other is
/// refused. The host's table carries no format, so a fetch that takes
/// its format from the descriptor is refused too.
fn vertex_table_entry(
    cx: &mut Cx<'_>,
    (at, role): (OpRef, Role),
    load: OpRef,
) -> Result<Desc, Refusal> {
    if !(from_vertex_table(cx, load) && role == Role::Buffer) {
        return Err(Refusal::Descriptor("a descriptor loaded from memory"));
    }
    let name = cx.inst(cx.op_at(at)?)?.name();
    if name.starts_with("buffer_") && name.contains("_format_") {
        return Err(Refusal::Descriptor(
            "a vertex fetch that takes its format from the vertex buffer table",
        ));
    }
    Ok(Desc::Words(register_words(cx, at, role)?))
}

/// Copies an address is followed through to the vertex buffer table.
const MAX_TABLE_COPIES: usize = 8;

/// Whether scalar load `load` reads a vertex program's vertex buffer
/// table: its address's low dword is user-data dword 0 on entry, which
/// no root parameter covers (`UserSource::VertexTable`), or a copy of it
/// (`s_mov_b32`, `s_mov_b64`).
fn from_vertex_table(cx: &Cx<'_>, load: OpRef) -> bool {
    if cx.stage != super::interface::Stage::Vertex
        || cx.p.native.user_data.iter().any(|r| r.user_data == 0)
    {
        return false;
    }
    let ir = cx.p.ir;
    let table = u8::try_from(cx.p.native.stage.user_sgpr(0))
        .ok()
        .and_then(Reg::sgpr);
    let base = |op: &Op| match cx.inst(op).ok()?.fields {
        Fields::Smem(s) => ir.read(op, op_reg(s.base?, 0)?),
        _ => None,
    };
    let Some(mut value) = cx.op_at(load).ok().and_then(base) else {
        return false;
    };
    for _ in 0..MAX_TABLE_COPIES {
        let Some(info) = ir.value(value) else {
            return false;
        };
        let at = match info.def {
            crate::ir::Def::Entry => return Some(info.reg) == table,
            crate::ir::Def::Op(at) => at,
            crate::ir::Def::Phi { .. } => return false,
        };
        let Some(next) = copied_from(cx, at, info.reg) else {
            return false;
        };
        value = next;
    }
    false
}

/// What the scalar copy at `at` copied into `reg`.
fn copied_from(cx: &Cx<'_>, at: OpRef, reg: Reg) -> Option<ValueId> {
    let op = cx.op_at(at).ok()?;
    let inst = cx.inst(op).ok()?;
    let Fields::Salu(s) = inst.fields else {
        return None;
    };
    if !matches!(inst.name(), "s_mov_b32" | "s_mov_b64") {
        return None;
    }
    let (dst, src) = (s.dst?, s.src[0]?);
    let dword = (0..dst.count()).find(|&k| op_reg(dst, k) == Some(reg))?;
    cx.p.ir.read(op, op_reg(src, dword)?)
}

/// The refusal of a table descriptor of `role` the code patches: the host
/// binds the table entry as it is.
fn patched(role: Role) -> Refusal {
    Refusal::Descriptor(match role {
        Role::Sampler => "a sampler loaded from a table and patched by the code",
        Role::Image => "an image descriptor loaded from a table and patched by the code",
        _ => "a buffer descriptor loaded from a table and patched by the code",
    })
}

/// The values of a descriptor operand's registers.
fn register_words(cx: &Cx<'_>, at: OpRef, role: Role) -> Result<Vec<ValueId>, Refusal> {
    let op = cx.op_at(at)?;
    let inst = cx.inst(op)?;
    let operand = rsrc_operand(inst, role).ok_or(Refusal::Inconsistent("a descriptor operand"))?;
    let mut words = Vec::new();
    for d in 0..operand.count() {
        let reg = op_reg(operand, d).ok_or(Refusal::Inconsistent("a descriptor register"))?;
        words.push(
            cx.p.ir
                .read(op, reg)
                .ok_or(Refusal::Inconsistent("a descriptor read"))?,
        );
    }
    Ok(words)
}

fn rsrc_operand(inst: &Instruction, role: Role) -> Option<Operand> {
    match (inst.fields, role) {
        (Fields::Buffer(b), _) => Some(b.rsrc),
        (Fields::Image(i), Role::Sampler) => i.sampler,
        (Fields::Image(i), _) => Some(i.rsrc),
        (Fields::Smem(s), _) => s.base,
        (Fields::Flat(f), _) => f.saddr,
        _ => None,
    }
}

/// The view index of a table descriptor: its address over the entry size.
/// The table index of a view (or sampler) table descriptor, its address
/// over the entry size, and the index within the table where it is fixed.
pub(super) fn view_index(
    cx: &mut Cx<'_>,
    address: &str,
    table: u8,
    offset: Option<i64>,
    samplers: bool,
) -> Result<(String, Option<u32>), Refusal> {
    let source = cx
        .iface
        .user_data
        .iter()
        .find(|u| u.dword == table)
        .map(|u| u.source);
    if !matches!(source, Some(UserSource::TableBase { samplers: s, .. }) if s == samplers) {
        return Err(Refusal::Descriptor("a table read as views and samplers"));
    }
    let shift = if samplers { 4 } else { 5 };
    let index = offset.and_then(|o| u32::try_from(o >> shift).ok());
    Ok((format!("({address} >> {shift})"), index))
}

/// A 64-bit address as `(lo, hi)` plus a byte offset, with the carry.
fn offset_address(lo: &str, hi: &str, add: &str) -> (String, String) {
    (
        format!("({lo} + {add})"),
        format!("({hi} + (({lo} + {add}) < {lo} ? 1u : 0u))"),
    )
}

/// The byte offset an SMEM op adds: its immediate and SOFFSET.
fn smem_offset(cx: &mut Cx<'_>, op: &Op, s: &crate::isa::Smem) -> Result<String, Refusal> {
    let imm = hex(s.offset.cast_unsigned());
    Ok(match s.soffset {
        Some(o) => format!("({imm} + {})", cx.operand(op, o, 0)?),
        None => imm,
    })
}

pub(super) fn smem(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    inst: &Instruction,
) -> Result<OpOut, Refusal> {
    let (Fields::Smem(s), Shape::Smem(shape)) = (inst.fields, inst.op.shape) else {
        return Err(Refusal::Inconsistent("an SMEM op without SMEM fields"));
    };
    let mut out = OpOut::default();
    match shape.kind {
        SmemKind::Load => {}
        SmemKind::NoOperand | SmemKind::Probe | SmemKind::AddressOnly => return Ok(out),
        _ => return Err(Refusal::Opcode(inst.name())),
    }
    let data = s
        .data
        .ok_or(Refusal::Inconsistent("an SMEM load without data"))?;
    let base = s
        .base
        .ok_or(Refusal::Inconsistent("an SMEM load without a base"))?;
    let off = smem_offset(cx, op, &s)?;
    let dwords = data.count();
    if shape.base == 4 {
        return scalar_buffer(cx, at, op, data, &off);
    }
    if let Some(first) = spill_table_dword(cx, at)? {
        return spill_load(cx, op, data, first);
    }
    let lo = cx.operand(op, base, 0)?;
    let hi = cx.operand(op, base, 1)?;
    let from_code =
        cx.p.resources
            .scalar_loads()
            .iter()
            .any(|l| l.at == at && l.base == Base::Code);
    if cx.desc_loads.contains_key(&at) {
        return descriptor_load(cx, at, op, data, &format!("({lo} + {off})"));
    }
    for k in 0..dwords {
        let Some(v) = cx.dst(op, data, k)? else {
            continue;
        };
        let add = format!("({off} + {}u)", 4 * u32::from(k));
        let e = if from_code {
            cx.st.code = true;
            format!("vi_code_word((({lo} + {add}) & ~3u) >> 2)")
        } else {
            cx.iface.page_table = true;
            let (l, h) = offset_address(&lo, &hi, &format!("({add} & ~3u)"));
            format!("vi_mem_load({l} & ~3u, {h})")
        };
        out.def(v, e);
    }
    Ok(out)
}

/// A scalar load of `data` from a compute program's spill table, from
/// its dword `first`: the root arguments those user-data dwords hold.
fn spill_load(cx: &mut Cx<'_>, op: &Op, data: Operand, first: u32) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    for k in 0..data.count() {
        let Some(v) = cx.dst(op, data, k)? else {
            continue;
        };
        let e = match super::stage::spilled_user_dword(cx, first + u32::from(k)) {
            Some(e) => e,
            None if !cx.is_read(v) => "0u".into(),
            None => {
                return Err(Refusal::Input(
                    "a spilled user-data dword no root parameter covers",
                ));
            }
        };
        out.def(v, e);
    }
    Ok(out)
}

/// For a scalar load from a compute program's spill table
/// ([`super::stage::spills_user_data`]): the first table dword it reads.
fn spill_table_dword(cx: &Cx<'_>, at: OpRef) -> Result<Option<u32>, Refusal> {
    if !super::stage::spills_user_data(cx) {
        return Ok(None);
    }
    let op = cx.op_at(at)?;
    let Some(base) = (match cx.inst(op)?.fields {
        Fields::Smem(s) => s.base,
        _ => None,
    }) else {
        return Ok(None);
    };
    let first = cx.p.native.stage.user_sgpr(0);
    for (dword, sgpr) in [(0, first), (1, first + 1)] {
        let v = op_reg(base, dword).and_then(|r| cx.p.ir.read(op, r));
        if v.and_then(|v| entry_sgpr_of(cx, v)) != Some(sgpr) {
            return Ok(None);
        }
    }
    let offset =
        cx.p.resources
            .scalar_loads()
            .iter()
            .find(|l| l.at == at)
            .map(|l| l.offset);
    match offset {
        Some(crate::resource::Offset::Constant(c)) if c >= 0 && c % 4 == 0 => {
            Ok(Some(u32::try_from(c / 4).map_err(|_| Refusal::TooLarge)?))
        }
        _ => Err(Refusal::Input(
            "a spilled user-data dword at a computed or unaligned offset",
        )),
    }
}

/// Copies and masks (`s_mov_b32`, `s_and_b32` with a constant) a spill
/// table's address goes through, at most.
const MAX_ADDRESS_STEPS: usize = 8;

/// The SGPR whose value on entry `v` is, through copies and masks with a
/// constant (the 40-bit address's high dword masked to 8 bits).
fn entry_sgpr_of(cx: &Cx<'_>, mut v: ValueId) -> Option<u16> {
    let ir = cx.p.ir;
    for _ in 0..MAX_ADDRESS_STEPS {
        let info = ir.value(v)?;
        let at = match info.def {
            crate::ir::Def::Entry => return info.reg.sgpr_number().map(u16::from),
            crate::ir::Def::Op(at) => at,
            crate::ir::Def::Phi { .. } => return None,
        };
        let op = ir.op(at)?;
        let inst = cx.inst(op).ok()?;
        let Fields::Salu(x) = inst.fields else {
            return None;
        };
        let regs: Vec<ValueId> = x
            .src
            .iter()
            .flatten()
            .filter_map(|&o| op_reg(o, 0).and_then(|r| ir.read(op, r)))
            .collect();
        let constants = x
            .src
            .iter()
            .flatten()
            .filter(|o| op_reg(**o, 0).is_none())
            .count();
        v = match (inst.name(), regs.as_slice(), constants) {
            ("s_mov_b32", [s], 0) | ("s_and_b32", [s], 1) => *s,
            _ => return None,
        };
    }
    None
}

/// A descriptor load from a table: its byte address in the heap, kept in
/// `d<first value>`, and the dwords themselves only where something reads
/// them as data.
fn descriptor_load(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    data: Operand,
    addr: &str,
) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let first = cx
        .dst(op, data, 0)?
        .ok_or(Refusal::Inconsistent("a descriptor load without dword 0"))?;
    out.pure.push(format!("d{} = {addr};", first.0));
    cx.addr_vars.push(first.0);
    if !cx.desc_data.contains(&at) {
        // A dword the code copies (to other SGPRs, or through a phi) holds
        // its own heap address there: only descriptor operands read it.
        for k in 0..data.count() {
            let Some(v) = cx.dst(op, data, k)? else {
                continue;
            };
            let copied = cx.readers_of(v).iter().any(|r| match r {
                Reader::Op(r) => cx.op_at(*r).is_ok_and(|o| {
                    !matches!(o.class, OpClass::VectorMemory | OpClass::ScalarMemory)
                        && !cx.dead.contains(r)
                }),
                Reader::Phi(_) | Reader::Branch(_) => true,
            });
            if copied {
                out.def(v, format!("(d{} + {}u)", first.0, 4 * u32::from(k)));
            }
        }
        return Ok(out);
    }
    let table = cx.desc_loads.get(&at).copied().unwrap_or(0);
    let sampler = cx.iface.user_data.iter().any(|u| {
        u.dword == table && matches!(u.source, UserSource::TableBase { samplers: true, .. })
    });
    for k in 0..data.count() {
        if let Some(v) = cx.dst(op, data, k)? {
            let word = heap_word(cx, sampler, &format!("d{}", first.0), u32::from(k))?;
            out.def(v, word);
        }
    }
    Ok(out)
}

/// Dword `dword` of the descriptor at byte `address` of the title's view
/// (or sampler) heap, read through the page table at the heap's address,
/// which the host constants give the program.
pub(super) fn heap_word(
    cx: &mut Cx<'_>,
    samplers: bool,
    address: &str,
    dword: u32,
) -> Result<String, Refusal> {
    let constant = |high| HostConstant::HeapAddress { samplers, high };
    let klo = cx
        .iface
        .host_constant(constant(false))
        .ok_or(super::HOST_CONSTANTS_FULL)?;
    let khi = cx
        .iface
        .host_constant(constant(true))
        .ok_or(super::HOST_CONSTANTS_FULL)?;
    cx.iface.page_table = true;
    let (l, h) = offset_address(
        &format!("vi_hc({klo})"),
        &format!("vi_hc({khi})"),
        &format!("({address} + {}u)", 4 * dword),
    );
    Ok(format!("vi_mem_load({l}, {h})"))
}

/// The bytes the base of the raw view whose descriptor is at heap byte
/// `address` lies past a 16-byte boundary, as a temporary: the low four
/// bits of the descriptor's dword 0 (its base's low dword), read through
/// the page table at the view heap's address. D3D12 starts a raw view on
/// a 16-byte boundary only, so the host makes the view from the base
/// rounded down to one (`next/docs/shader-abi.md`).
fn raw_lead(cx: &mut Cx<'_>, address: &str) -> Result<String, Refusal> {
    let word = heap_word(cx, false, address, 0)?;
    let t = cx.out.temp();
    cx.out.line(&format!("uint {t} = {word} & 0xFu;"))?;
    Ok(t)
}

/// `s_buffer_load_*`: a constant buffer read.
fn scalar_buffer(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    data: Operand,
    off: &str,
) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let desc = descriptor(cx, at, Role::ScalarBuffer)?;
    let mem = BufferAccess::of(cx, &desc, false)?;
    for k in 0..data.count() {
        let Some(v) = cx.dst(op, data, k)? else {
            continue;
        };
        let addr = format!("((({off}) & ~3u) + {}u)", 4 * u32::from(k));
        out.def(v, mem.load(&addr, &addr));
    }
    Ok(out)
}

/// How a buffer access reaches memory.
pub(super) enum BufferAccess {
    /// A raw view: the view index, and the bytes its descriptor's base
    /// lies past a 16-byte boundary ([`raw_lead`]), which every byte
    /// offset into the host view adds.
    View { index: String, lead: String },
    /// Title memory: base address, stride and records of the descriptor.
    Memory {
        lo: String,
        hi: String,
        stride: String,
        records: String,
    },
}

impl BufferAccess {
    pub fn of(cx: &mut Cx<'_>, desc: &Desc, writes: bool) -> Result<BufferAccess, Refusal> {
        match desc {
            Desc::Table {
                address,
                table,
                offset,
            } => {
                let (index, fixed) = view_index(cx, address, *table, *offset, false)?;
                cx.iface.add_view(*table, fixed, ViewKind::Raw, writes);
                let lead = raw_lead(cx, address)?;
                Ok(BufferAccess::View { index, lead })
            }
            Desc::Words(w) if w.len() >= 4 => {
                cx.iface.page_table = true;
                cx.iface.page_writes |= writes;
                let (w0, w1, w2) = (cx.val(w[0])?, cx.val(w[1])?, cx.val(w[2])?);
                Ok(BufferAccess::Memory {
                    lo: w0,
                    hi: format!("({w1} & 0xFFFFu)"),
                    stride: format!("(({w1} >> 16) & 0x3FFFu)"),
                    records: w2,
                })
            }
            _ => Err(Refusal::Descriptor("a buffer descriptor of this kind")),
        }
    }

    /// The dword at byte `addr`; `bound` is what the records limit.
    pub fn load(&self, addr: &str, bound: &str) -> String {
        match self {
            BufferAccess::View { index, lead } => {
                format!("vi_view_load({index}, {addr} + {lead})")
            }
            BufferAccess::Memory {
                lo, hi, records, ..
            } => {
                let (l, h) = offset_address(lo, hi, addr);
                format!("({bound} < {records} ? vi_mem_load({l}, {h}) : 0u)")
            }
        }
    }

    /// Stores `v` at byte `addr` (bytes `mask` of the dword).
    pub fn store(&self, addr: &str, bound: &str, v: &str, mask: &str) -> String {
        match self {
            BufferAccess::View { index, lead } => {
                format!("vi_view_store({index}, {addr} + {lead}, {v}, {mask});")
            }
            BufferAccess::Memory {
                lo, hi, records, ..
            } => {
                let (l, h) = offset_address(lo, hi, addr);
                format!("if ({bound} < {records}) vi_mem_store({l}, {h}, {v}, {mask});")
            }
        }
    }

    /// An atomic `op` at byte `addr`, returning the old value.
    pub fn atomic(&self, op: u32, addr: &str, bound: &str, v: &str, cmp: &str) -> String {
        match self {
            BufferAccess::View { index, lead } => {
                format!("vi_view_atomic({op}u, {index}, {addr} + {lead}, {v}, {cmp})")
            }
            BufferAccess::Memory {
                lo, hi, records, ..
            } => {
                let (l, h) = offset_address(lo, hi, addr);
                format!("({bound} < {records} ? vi_mem_atomic({op}u, {l}, {h}, {v}, {cmp}) : 0u)")
            }
        }
    }
}

/// Atomic operations, as the prelude's `vi_*_atomic` number them.
///
/// The float minimum and maximum (12, 13) have no host atomic: they are
/// a compare-and-swap loop (`vi_atomic_float`) on the value the console
/// computes (`vi_float_minmax`), its IEEE `minNum`/`maxNum`: a NaN
/// operand gives the other, two NaNs a quiet NaN, and -0 is below +0.
/// Whether the console flushes denormals here is not documented; they
/// compare as their values. The loop writes only where the value
/// changes, and a pass fails only when another lane's write came first,
/// so it ends.
const ATOMICS: &[(&str, u32)] = &[
    ("add", 0),
    ("sub", 1),
    ("smin", 2),
    ("umin", 3),
    ("smax", 4),
    ("umax", 5),
    ("and", 6),
    ("or", 7),
    ("xor", 8),
    ("swap", 9),
    ("cmpswap", 10),
    ("fmin", 12),
    ("fmax", 13),
    ("min_i32", 2),
    ("min_u32", 3),
    ("max_i32", 4),
    ("max_u32", 5),
    ("add_u32", 0),
    ("sub_u32", 1),
    ("and_b32", 6),
    ("or_b32", 7),
    ("xor_b32", 8),
    ("wrxchg_rtn_b32", 9),
];

fn atomic_code(stem: &str) -> Option<u32> {
    ATOMICS.iter().find(|(n, _)| *n == stem).map(|(_, c)| *c)
}

/// The buffer address parts of a MUBUF/MTBUF access: index and offset.
fn buffer_address(cx: &mut Cx<'_>, op: &Op, b: &Buffer) -> Result<(String, String), Refusal> {
    let mut next = 0u8;
    let mut take = |cx: &mut Cx<'_>| -> Result<String, Refusal> {
        let a = b.addr.ok_or(Refusal::Inconsistent("a buffer address"))?;
        let e = cx.operand(op, a, next)?;
        next += 1;
        Ok(e)
    };
    let index = if b.idxen { take(cx)? } else { "0u".into() };
    let voff = if b.offen { take(cx)? } else { "0u".into() };
    let soff = cx.operand(op, b.soffset, 0)?;
    Ok((index, format!("({voff} + {soff} + {}u)", b.offset)))
}

pub(super) fn buffer(
    cx: &mut Cx<'_>,
    at: OpRef,
    op: &Op,
    inst: &Instruction,
) -> Result<OpOut, Refusal> {
    let (Fields::Buffer(b), Shape::Buffer(shape)) = (inst.fields, inst.op.shape) else {
        return Err(Refusal::Inconsistent("a buffer op without buffer fields"));
    };
    if shape.kind == BufferKind::Invalidate {
        return Ok(OpOut::default());
    }
    if b.lds || b.tfe {
        return Err(Refusal::Form {
            op: inst.name(),
            what: "LDS or TFE",
        });
    }
    let name = inst.name();
    let writes = shape.kind != BufferKind::Load;
    let desc = descriptor(cx, at, Role::Buffer)?;
    let (index, offset) = buffer_address(cx, op, &b)?;
    if name.contains("_format_") {
        return super::image::buffer_format(cx, op, inst, &b, &desc, (&index, &offset));
    }
    let mem = BufferAccess::of(cx, &desc, writes)?;
    let (addr, bound) = linear(cx, &mem, &index, &offset, b.idxen);
    match shape.kind {
        BufferKind::Load => buffer_load(cx, op, name, b.data, &mem, (&addr, &bound, !b.idxen)),
        BufferKind::Store => buffer_store(cx, op, name, b.data, &mem, (&addr, &bound, !b.idxen)),
        _ => buffer_atomic(cx, op, name, b, &mem, (&addr, &bound)),
    }
}

/// The byte address in the buffer, and the value the records bound.
pub(super) fn linear(
    cx: &mut Cx<'_>,
    mem: &BufferAccess,
    index: &str,
    offset: &str,
    idxen: bool,
) -> (String, String) {
    match mem {
        BufferAccess::View { index: view, .. } => {
            if !idxen {
                return (offset.to_owned(), offset.to_owned());
            }
            cx.iface.view_strides = true;
            (
                format!("({index} * vi_view_stride({view}) + {offset})"),
                "0u".into(),
            )
        }
        BufferAccess::Memory { stride, .. } => {
            let addr = format!("({index} * {stride} + {offset})");
            let bound = if idxen {
                index.to_owned()
            } else {
                offset.to_owned()
            };
            (addr, bound)
        }
    }
}

fn data_dst(
    cx: &Cx<'_>,
    op: &Op,
    data: Option<Operand>,
    k: u8,
) -> Result<Option<ValueId>, Refusal> {
    match data {
        Some(d) => cx.dst(op, d, k),
        None => Ok(None),
    }
}

/// Bytes and sign of a sub-dword access.
fn sub_dword(name: &str) -> Option<(u32, bool)> {
    [
        ("ubyte", 1, false),
        ("sbyte", 1, true),
        ("ushort", 2, false),
        ("sshort", 2, true),
        ("byte", 1, false),
        ("short", 2, false),
    ]
    .iter()
    .find(|(n, ..)| name.ends_with(n) || name.contains(&format!("_{n}_")))
    .map(|&(_, b, s)| (b, s))
}

fn buffer_load(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    data: Option<Operand>,
    mem: &BufferAccess,
    (addr, bound, steps): (&str, &str, bool),
) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    if name.contains("d16") {
        return Err(Refusal::Form {
            op: "buffer_load",
            what: "a 16-bit load",
        });
    }
    if let Some((bytes, signed)) = sub_dword(name) {
        let v = data_dst(cx, op, data, 0)?.ok_or(Refusal::Inconsistent("a load destination"))?;
        let word = mem.load(&format!("({addr} & ~3u)"), bound);
        out.def(v, extract(&word, addr, bytes, signed));
        return Ok(out);
    }
    let n = data.map_or(0, |d| d.count());
    for k in 0..n {
        if let Some(v) = data_dst(cx, op, data, k)? {
            let a = format!("({addr} + {}u)", 4 * u32::from(k));
            out.def(v, mem.load(&a, &dword_bound(bound, steps, k)));
        }
    }
    Ok(out)
}

/// What the records limit for dword `k` of a multi-dword access whose
/// first dword's bound is `bound`: a byte offset (`steps`) moves with the
/// dword, an index (`idxen`) names the whole record, as the hardware
/// checks it once.
fn dword_bound(bound: &str, steps: bool, k: u8) -> String {
    if bound == "0u" || !steps {
        bound.to_owned()
    } else {
        format!("({bound} + {}u)", 4 * u32::from(k))
    }
}

/// A byte or short from the dword `word` at byte address `addr`.
fn extract(word: &str, addr: &str, bytes: u32, signed: bool) -> String {
    let bits = bytes * 8;
    let shift = format!("(({addr} & 3u) * 8u)");
    if signed {
        format!(
            "asuint((asint({word} >> {shift}) << {}) >> {})",
            32 - bits,
            32 - bits
        )
    } else {
        format!("(({word} >> {shift}) & {})", hex((1u32 << bits) - 1))
    }
}

fn buffer_store(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    data: Option<Operand>,
    mem: &BufferAccess,
    (addr, bound, steps): (&str, &str, bool),
) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let d = data.ok_or(Refusal::Inconsistent("a store without data"))?;
    if let Some((bytes, _)) = sub_dword(name) {
        let v = cx.operand(op, d, 0)?;
        let mask = hex((1u32 << (bytes * 8)) - 1);
        let shift = format!("(({addr} & 3u) * 8u)");
        out.effects.push(mem.store(
            &format!("({addr} & ~3u)"),
            bound,
            &format!("(({v} & {mask}) << {shift})"),
            &format!("({mask} << {shift})"),
        ));
        return Ok(out);
    }
    for k in 0..d.count() {
        let v = cx.operand(op, d, k)?;
        let a = format!("({addr} + {}u)", 4 * u32::from(k));
        let b = dword_bound(bound, steps, k);
        out.effects.push(mem.store(&a, &b, &v, "0xFFFFFFFFu"));
    }
    Ok(out)
}

#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn buffer_atomic(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    b: Buffer,
    mem: &BufferAccess,
    (addr, bound): (&str, &str),
) -> Result<OpOut, Refusal> {
    let stem = name.strip_prefix("buffer_atomic_").unwrap_or(name);
    let d = b
        .data
        .ok_or(Refusal::Inconsistent("an atomic without data"))?;
    // MUBUF returns the old value in the data registers.
    let ret = if b.cache.glc { cx.dst(op, d, 0)? } else { None };
    memory_atomic(cx, op, (name, stem), d, ret, mem, (addr, bound))
}

/// The atomic `stem` of `name` on `mem` at byte `addr`: `data` holds the
/// operand (a compare-and-swap's compare value in its second dword), and
/// `ret`, where the op returns it, takes the old value.
fn memory_atomic(
    cx: &mut Cx<'_>,
    op: &Op,
    (name, stem): (&'static str, &str),
    data: Operand,
    ret: Option<ValueId>,
    mem: &BufferAccess,
    (addr, bound): (&str, &str),
) -> Result<OpOut, Refusal> {
    let code = atomic_code(stem).ok_or(Refusal::Opcode(name))?;
    let v = cx.operand(op, data, 0)?;
    let cmp = if code == 10 {
        cx.operand(op, data, 1)?
    } else {
        "0u".into()
    };
    let mut out = OpOut::default();
    let e = mem.atomic(code, addr, bound, &v, &cmp);
    match ret {
        Some(r) => {
            let name = cx.name_def(r)?;
            out.effects.push(format!("{name} = {e};"));
            out.effect_defs.push(r);
        }
        None => out.effects.push(format!("{e};")),
    }
    Ok(out)
}

/// A global atomic on title memory: the old value returns in VDST,
/// which the op has where GLC asks for it.
fn global_atomic(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    f: &Flat,
    mem: &BufferAccess,
) -> Result<OpOut, Refusal> {
    let stem = name.strip_prefix("global_atomic_").unwrap_or(name);
    let d = f
        .data
        .ok_or(Refusal::Inconsistent("an atomic without data"))?;
    let ret = match f.dst {
        Some(o) => cx.dst(op, o, 0)?,
        None => None,
    };
    cx.iface.page_writes = true;
    memory_atomic(cx, op, (name, stem), d, ret, mem, ("0u", "0u"))
}

pub(super) fn flat(
    cx: &mut Cx<'_>,
    _at: OpRef,
    op: &Op,
    inst: &Instruction,
) -> Result<OpOut, Refusal> {
    let (Fields::Flat(f), Shape::Flat(shape)) = (inst.fields, inst.op.shape) else {
        return Err(Refusal::Inconsistent("a flat op without flat fields"));
    };
    if inst.encoding != crate::isa::Encoding::Global || f.lds {
        return Err(Refusal::Form {
            op: inst.name(),
            what: "flat or scratch memory",
        });
    }
    let (lo, hi) = global_address(cx, op, &f)?;
    cx.iface.page_table = true;
    let words = BufferAccess::Memory {
        lo,
        hi,
        stride: "0u".into(),
        records: "0xFFFFFFFFu".into(),
    };
    let name = inst.name();
    match shape.kind {
        FlatKind::Load => buffer_load(cx, op, name, f.dst, &words, ("0u", "0u", false)),
        FlatKind::Store => {
            cx.iface.page_writes = true;
            buffer_store(cx, op, name, f.data, &words, ("0u", "0u", false))
        }
        FlatKind::Atomic => global_atomic(cx, op, name, &f, &words),
        _ => Err(Refusal::Opcode(name)),
    }
}

/// A global access's 64-bit address: SADDR plus VADDR, or VADDR, plus
/// the offset.
fn global_address(cx: &mut Cx<'_>, op: &Op, f: &Flat) -> Result<(String, String), Refusal> {
    let a = f.addr.ok_or(Refusal::Inconsistent("a global address"))?;
    let off = hex(i32::from(f.offset).cast_unsigned());
    let (lo, hi) = match f.saddr {
        Some(s) => {
            let (slo, shi) = (cx.operand(op, s, 0)?, cx.operand(op, s, 1)?);
            offset_address(&slo, &shi, &cx.operand(op, a, 0)?)
        }
        None => (cx.operand(op, a, 0)?, cx.operand(op, a, 1)?),
    };
    Ok(offset_address(&lo, &hi, &off))
}

/// LDS: reads, writes and atomics on group-shared memory.
pub(super) fn lds(
    cx: &mut Cx<'_>,
    _at: OpRef,
    op: &Op,
    inst: &Instruction,
) -> Result<OpOut, Refusal> {
    let (Fields::Ds(d), Shape::Ds(shape)) = (inst.fields, inst.op.shape) else {
        return Err(Refusal::Inconsistent("a DS op without DS fields"));
    };
    let name = inst.name();
    if d.gds || cx.st.lds_dwords == 0 {
        return Err(Refusal::Form {
            op: name,
            what: "GDS, or LDS the program does not allocate",
        });
    }
    cx.lds_used = true;
    let addr = match d.addr {
        Some(a) => cx.operand(op, a, 0)?,
        None => "0u".into(),
    };
    let mut out = OpOut::default();
    let unit = 4 * u32::from(shape.data_dwords.max(1));
    if shape.pair {
        let scale = if name.contains("st64") {
            64 * unit
        } else {
            unit
        };
        let offs = [u32::from(d.offset0) * scale, u32::from(d.offset1) * scale];
        lds_pair(cx, op, name, &d, &addr, offs, shape.data_dwords, &mut out)?;
        return Ok(out);
    }
    let off = u32::from(d.offset0) | u32::from(d.offset1) << 8;
    let a = format!("({addr} + {off}u)");
    lds_single(cx, op, name, &d, &a, shape, &mut out)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments, reason = "the parts of one DS access")]
fn lds_pair(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    d: &crate::isa::Ds,
    addr: &str,
    offs: [u32; 2],
    dwords: u8,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let read = name.starts_with("ds_read2");
    for (i, off) in offs.iter().enumerate() {
        for k in 0..dwords {
            let a = format!("({addr} + {}u)", off + 4 * u32::from(k));
            let idx = u8::try_from(i).unwrap_or(0) * dwords + k;
            if read {
                let dst = d.dst.ok_or(Refusal::Inconsistent("ds_read2 destination"))?;
                if let Some(v) = cx.dst(op, dst, idx)? {
                    out.def(v, format!("vi_lds_load({a})"));
                }
            } else if name.starts_with("ds_write2") {
                let data = d.data[i].ok_or(Refusal::Inconsistent("ds_write2 data"))?;
                let v = cx.operand(op, data, k)?;
                out.effects
                    .push(format!("vi_lds_store({a}, {v}, 0xFFFFFFFFu);"));
            } else {
                return Err(Refusal::Opcode(name));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, reason = "the parts of one DS access")]
fn lds_read(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    d: &crate::isa::Ds,
    a: &str,
    shape: crate::isa::shape::DsShape,
    out: &mut OpOut,
    rest: &str,
) -> Result<(), Refusal> {
    let dst = d.dst.ok_or(Refusal::Inconsistent("ds_read destination"))?;
    if rest.contains("d16") {
        return lds_read_half(cx, op, name, dst, a, rest, out);
    }
    let sub = [
        ("_u8", 1, false),
        ("_i8", 1, true),
        ("_u16", 2, false),
        ("_i16", 2, true),
    ]
    .iter()
    .find(|(s, ..)| rest == *s)
    .copied();
    if let Some((_, bytes, signed)) = sub {
        let v = cx
            .dst(op, dst, 0)?
            .ok_or(Refusal::Inconsistent("ds_read destination"))?;
        out.def(
            v,
            extract(&format!("vi_lds_load({a} & ~3u)"), a, bytes, signed),
        );
        return Ok(());
    }
    for k in 0..shape.ret {
        if let Some(v) = cx.dst(op, dst, k)? {
            out.def(v, format!("vi_lds_load({a} + {}u)", 4 * u32::from(k)));
        }
    }
    Ok(())
}

/// `ds_read_{u8,i8,u16}_d16[_hi]`: a byte (zero or sign extended to 16
/// bits) or a short read into the low half of the destination, or the
/// high half with `_hi`; the other half keeps its value.
fn lds_read_half(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    dst: Operand,
    a: &str,
    rest: &str,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let (form, high) = match rest.strip_suffix("_hi") {
        Some(f) => (f, true),
        None => (rest, false),
    };
    let (bytes, signed) = match form {
        "_u8_d16" => (1, false),
        "_i8_d16" => (1, true),
        "_u16_d16" => (2, false),
        _ => return Err(Refusal::Opcode(name)),
    };
    let v = cx
        .dst(op, dst, 0)?
        .ok_or(Refusal::Inconsistent("ds_read destination"))?;
    let value = extract(&format!("vi_lds_load({a} & ~3u)"), a, bytes, signed);
    let half = format!("({value} & 0xFFFFu)");
    let merged = super::valu::merge_half(cx, op, v, &half, high)?;
    out.def(v, merged);
    Ok(())
}

#[allow(clippy::too_many_arguments, reason = "the parts of one DS access")]
fn lds_write(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    d: &crate::isa::Ds,
    a: &str,
    shape: crate::isa::shape::DsShape,
    out: &mut OpOut,
    rest: &str,
) -> Result<(), Refusal> {
    let data = d.data[0].ok_or(Refusal::Inconsistent("ds_write data"))?;
    // `_d16_hi`: the byte or short is the data's high half.
    let (bytes, high) = match rest {
        "_b8" => (Some(1u32), false),
        "_b16" => (Some(2), false),
        "_b8_d16_hi" => (Some(1), true),
        "_b16_d16_hi" => (Some(2), true),
        _ if rest.contains("d16") => return Err(Refusal::Opcode(name)),
        _ => (None, false),
    };
    if let Some(bytes) = bytes {
        let v = cx.operand(op, data, 0)?;
        let v = if high { format!("({v} >> 16)") } else { v };
        let mask = hex((1u32 << (bytes * 8)) - 1);
        let shift = format!("(({a} & 3u) * 8u)");
        out.effects.push(format!(
            "vi_lds_store({a} & ~3u, ({v} & {mask}) << {shift}, {mask} << {shift});"
        ));
        return Ok(());
    }
    for k in 0..shape.data_dwords {
        let v = cx.operand(op, data, k)?;
        out.effects.push(format!(
            "vi_lds_store({a} + {}u, {v}, 0xFFFFFFFFu);",
            4 * u32::from(k)
        ));
    }
    Ok(())
}

fn lds_single(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    d: &crate::isa::Ds,
    a: &str,
    shape: crate::isa::shape::DsShape,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    if let Some(rest) = name.strip_prefix("ds_read") {
        return lds_read(cx, op, name, d, a, shape, out, rest);
    }
    if let Some(rest) = name.strip_prefix("ds_write") {
        return lds_write(cx, op, name, d, a, shape, out, rest);
    }
    lds_atomic(cx, op, name, d, a, out)
}

#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn lds_atomic(
    cx: &mut Cx<'_>,
    op: &Op,
    name: &'static str,
    d: &crate::isa::Ds,
    a: &str,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let body = name.strip_prefix("ds_").unwrap_or(name);
    let (stem, rtn) = match body
        .strip_suffix("_rtn_b32")
        .or_else(|| body.strip_suffix("_rtn_u32"))
        .or_else(|| body.strip_suffix("_rtn_i32"))
    {
        Some(s) => (s.to_owned(), true),
        None => (
            body.trim_end_matches("_u32")
                .trim_end_matches("_i32")
                .trim_end_matches("_b32")
                .to_owned(),
            false,
        ),
    };
    let rtn = rtn || stem == "wrxchg";
    let signed = name.ends_with("_i32");
    let code = match (stem.as_str(), signed) {
        ("add", _) => 0,
        ("sub", _) => 1,
        ("min", true) => 2,
        ("min", false) => 3,
        ("max", true) => 4,
        ("max", false) => 5,
        ("and", _) => 6,
        ("or", _) => 7,
        ("xor", _) => 8,
        ("wrxchg", _) => 9,
        ("cmpst", _) => 11,
        _ => return Err(Refusal::Opcode(name)),
    };
    let v0 = match d.data[0] {
        Some(o) => cx.operand(op, o, 0)?,
        None => "0u".into(),
    };
    let v1 = match d.data[1] {
        Some(o) => cx.operand(op, o, 0)?,
        None => "0u".into(),
    };
    let e = format!("vi_lds_atomic({code}u, {a}, {v0}, {v1})");
    let dst = d.dst.map(|o| cx.dst(op, o, 0)).transpose()?.flatten();
    match (rtn, dst) {
        (true, Some(r)) => {
            let n = cx.name_def(r)?;
            out.effects.push(format!("{n} = {e};"));
            out.effect_defs.push(r);
        }
        _ => out.effects.push(format!("{e};")),
    }
    Ok(())
}
