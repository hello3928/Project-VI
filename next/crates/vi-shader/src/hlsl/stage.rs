//! Stage inputs and outputs: what each register holds on entry, the
//! exports, interpolation, the mesh output counts, and the entry point.
//!
//! - User SGPRs are user-data dwords (`b0`). A table base arrives as a
//!   title heap index and is turned back into the byte address the code
//!   computes with (index × 32 for views, × 16 for samplers), so the
//!   program's own arithmetic finds the entry; [`super::memory`] divides
//!   again.
//! - Compute: thread ids in v0-v2, group ids in the SGPRs after the user
//!   data as `COMPUTE_PGM_RSRC2` enables them.
//! - Pixel: the VGPRs `SPI_PS_INPUT_ADDR` enables, in hardware order.
//!   Positions and `POS_FIXED_PT` (the integer position, x and y in 16
//!   bits each) come from `SV_Position`, the front face from
//!   `SV_IsFrontFace`. Barycentrics come from `SV_Barycentrics` (i, j =
//!   its y, z) and every attribute is a `nointerpolation uint4 :
//!   ATTR<row>` read per vertex (`GetAttributeAtVertex`), so `v_interp_*`
//!   computes `P0 + i·P10 + j·P20` as the console does, 16-bit halves
//!   included.
//! - Vertex: v0 the vertex id, v3 the instance id, fetched attributes
//!   where the stage data puts them; `exp pos0` is `SV_Position`, `exp
//!   param<n>` the `ATTR<row>` its output row names, raw dwords.
//! - Mesh: v5 the group id times the group size, s3 the wave index in
//!   bits 24-27; lane n exports vertex n and primitive n. The output
//!   counts are the program's maxima from the start, every primitive
//!   degenerate and culled until exported, so the console's own request
//!   (`GS_ALLOC_REQ`, `m0 = vertices | primitives << 12`) adds nothing.

use std::collections::{BTreeMap, BTreeSet};

use super::emit::{Cx, OpOut, Reader};
use super::interface::{HostConstant, MeshLimits, PixelOutput, Stage, UserSource, VertexInput};
use super::link::{self, Components, Link, MAX_MESH_OUTPUT_BYTES};
use super::text::hex;
use super::{MAX_USER_DWORDS, Refusal, bools, valu};
use crate::container::{HwStage, ResourceClass, RootKind, StageIo};
use crate::ir::{Op, Reg, RegFile, ValueId};
use crate::isa::{Fields, Instruction, Operand, Valu, WaveSize};
use crate::structure::Bool;

/// `s_sendmsg` id of the output allocation request.
const GS_ALLOC_REQ: u16 = 9;

/// The barycentric inputs, in `SPI_PS_INPUT_ADDR` order, with the HLSL
/// interpolation modifiers of each.
const BARYCENTRICS: [&str; 7] = [
    "sample",
    "",
    "centroid",
    "",
    "noperspective sample",
    "noperspective",
    "noperspective centroid",
];

/// What the stage's entry point needs, found while lowering.
#[derive(Debug, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag says whether one input is used"
)]
pub(super) struct StageState {
    pub barycentrics: [bool; 7],
    pub position: bool,
    pub front_face: bool,
    pub vertex_id: bool,
    pub instance_id: bool,
    pub group_id: bool,
    pub attrs: BTreeSet<u32>,
    pub prim_attrs: BTreeSet<u32>,
    /// The parameter components a pixel program reads or a mesh program's
    /// vertices export.
    pub components: Components,
    pub targets: BTreeMap<u8, u32>,
    pub depth: bool,
    pub out_position: bool,
    pub inputs: BTreeMap<u32, (String, u32, u32)>,
    pub lds_dwords: u32,
    pub code: bool,
    /// Components of the mesh vertex's clip and cull distance vectors 0
    /// and 1 (`SV_ClipDistance<d>`, `SV_CullDistance<d>`), as
    /// `PA_CL_VS_OUT_CNTL` enables them; 0 where it enables none.
    pub clip: [u8; 2],
    pub cull: [u8; 2],
}

/// `PA_CL_VS_OUT_CNTL`: the misc vector (point size, edge flag, layer,
/// viewport) and the two distance vectors are position exports 1-3, in
/// that order, as these bits enable them.
const VS_OUT_MISC_VEC_ENA: u32 = 1 << 21;
const VS_OUT_CCDIST0_VEC_ENA: u32 = 1 << 22;
const VS_OUT_CCDIST1_VEC_ENA: u32 = 1 << 23;
/// Distances a vertex may carry, clip and cull together (D3D12).
const MAX_DISTANCES: u32 = 8;

/// The components each distance vector needs, from the enabled clip
/// distances (bits 0-7) or cull distances (bits 8-15) of `cntl`.
fn distance_sizes(cntl: u32, first_bit: u32) -> [u8; 2] {
    [0, 1].map(|d| {
        let vec_on = cntl & [VS_OUT_CCDIST0_VEC_ENA, VS_OUT_CCDIST1_VEC_ENA][d] != 0;
        let bits = (cntl >> (first_bit + 4 * u32::try_from(d).unwrap_or(0))) & 0xF;
        if vec_on {
            u8::try_from(u32::BITS - bits.leading_zeros()).unwrap_or(0)
        } else {
            0
        }
    })
}

pub(super) fn prepare(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    let native = cx.p.native;
    match &native.io {
        StageIo::Cs(c) => {
            cx.iface.threads = c.threads;
            cx.iface.lds_bytes = c.lds_bytes().max(native.lds_bytes.unwrap_or(0));
        }
        StageIo::Ms(m) => {
            cx.iface.threads = [m.threads.max(1), 1, 1];
            cx.iface.lds_bytes = native.lds_bytes.unwrap_or(0);
            cx.iface.mesh = Some(MeshLimits {
                vertices: m.max_vertices,
                primitives: m.max_primitives,
                topology: m.topology,
            });
            if m.topology != 2 && m.topology != 1 {
                return Err(Refusal::Output(
                    "a mesh topology other than lines or triangles",
                ));
            }
            cx.st.clip = distance_sizes(m.clip_cntl, 0);
            cx.st.cull = distance_sizes(m.clip_cntl, 8);
            let total: u32 = cx
                .st
                .clip
                .iter()
                .chain(&cx.st.cull)
                .map(|&n| u32::from(n))
                .sum();
            if total > MAX_DISTANCES {
                return Err(Refusal::Output("more clip and cull distances than eight"));
            }
        }
        _ => {}
    }
    // Shader model 6.6 lets only compute programs choose a wave size: a
    // mesh program is written for whichever the host picks (see
    // `emit::halves`).
    if cx.stage == Stage::Compute {
        let lanes = if cx.halves == super::Halves::Whole {
            if cx.wave64 { 64 } else { 32 }
        } else {
            32
        };
        cx.iface.wave_size = Some(lanes);
    }
    let bytes = cx.iface.lds_bytes.min(64 << 10);
    cx.st.lds_dwords = bytes.div_ceil(4);
    Ok(())
}

/// How many user-data dwords the stage has, and the SGPR of dword 0.
fn user_range(cx: &Cx<'_>) -> (u16, u16) {
    let native = cx.p.native;
    let first = native.stage.user_sgpr(0);
    let count = match &native.io {
        StageIo::Cs(c) => u16::from(c.user_sgprs()),
        _ => native
            .user_data
            .iter()
            .map(|r| u16::from(r.user_data) + u16::try_from(r.sgprs).unwrap_or(0))
            .max()
            .unwrap_or(0),
    };
    (first, count)
}

/// The root argument user-data dword `dword` holds; `None` where no root
/// parameter covers it.
fn user_source(cx: &Cx<'_>, dword: u8) -> Option<UserSource> {
    let native = cx.p.native;
    let r = native
        .user_data
        .iter()
        .find(|r| dword >= r.user_data && u32::from(dword - r.user_data) < r.sgprs.max(1))?;
    let sampler = native
        .resources
        .iter()
        .any(|u| u.user_data == dword && u.class == ResourceClass::Sampler);
    let parameter = r.slot;
    let offset = dword - r.user_data;
    Some(match r.kind {
        RootKind::Table => UserSource::TableBase {
            parameter,
            samplers: sampler,
        },
        RootKind::ResourceHeap => UserSource::TableBase {
            parameter,
            samplers: false,
        },
        RootKind::SamplerHeap => UserSource::TableBase {
            parameter,
            samplers: true,
        },
        RootKind::Descriptor => UserSource::Address {
            parameter,
            high: offset == 1,
        },
        _ => UserSource::Constant { parameter, offset },
    })
}

/// What the console itself passes in a vertex program's user-data dword
/// `dword`, which no root parameter covers: the vertex buffer table's
/// address in dwords 0 and 1 (user data), the base vertex in dword 2 (a
/// host constant, [`HostConstant::BaseVertex`], which an indirect draw
/// sets per record). Every one of the title's raw vertex programs that
/// reads them fetches its vertices through descriptors loaded from that
/// table at 16 bytes an input slot, at the vertex index plus dword 2.
fn console_source(cx: &Cx<'_>, dword: u8) -> Option<UserSource> {
    if cx.stage != Stage::Vertex {
        return None;
    }
    match dword {
        0 | 1 => Some(UserSource::VertexTable { high: dword == 1 }),
        _ => None,
    }
}

/// Whether user-data dword `dword` is one the console passes a vertex
/// program itself ([`console_source`], or the base vertex).
fn is_console_dword(cx: &Cx<'_>, dword: u8) -> bool {
    cx.stage == Stage::Vertex && dword <= VS_BASE_VERTEX && user_source(cx, dword).is_none()
}

/// The user-data dword of a vertex program's base vertex.
const VS_BASE_VERTEX: u8 = 2;

fn user_dword(cx: &mut Cx<'_>, dword: u8) -> Option<String> {
    if dword >= MAX_USER_DWORDS {
        return None;
    }
    let source = user_source(cx, dword).or_else(|| console_source(cx, dword))?;
    cx.iface.add_user(dword, source);
    Some(user_expr(dword, source))
}

/// What the program computes with from `b0` dword `dword` holding
/// `source`: a table base back as a byte address, the rest as they are.
fn user_expr(dword: u8, source: UserSource) -> String {
    let raw = format!("vi_ud({dword})");
    match source {
        UserSource::TableBase {
            samplers: false, ..
        } => format!("({raw} << 5)"),
        UserSource::TableBase { samplers: true, .. } => format!("({raw} << 4)"),
        UserSource::Constant { .. }
        | UserSource::Address { .. }
        | UserSource::VertexTable { .. } => raw,
    }
}

/// The first user-data dword of a compute program's spill table.
const SPILL_FIRST: u8 = 16;

/// Whether the compute program reads root arguments from a spill table:
/// some lie at user-data dword [`SPILL_FIRST`] or past it, and no root
/// parameter covers SGPRs 0 and 1, which hold the table's address.
///
/// GFX10 gives a compute program at most 16 user SGPRs. In the title's
/// programs whose root parameters lie past them (each from dword 16), the
/// code loads them with `s_load` from the 40-bit address in s[0:1] (the
/// high dword masked to 8 bits): byte `4k` of the table is user-data
/// dword `16 + k`. The host has no such table: such a load reads the
/// dwords from `b0` instead ([`spilled_user_dword`]), and s[0:1] itself
/// is 0, an unmapped title address, wherever else the code uses it.
pub(super) fn spills_user_data(cx: &Cx<'_>) -> bool {
    let native = cx.p.native;
    let StageIo::Cs(c) = &native.io else {
        return false;
    };
    c.user_sgprs() >= 2
        && native.user_data.iter().any(|r| r.user_data >= SPILL_FIRST)
        && user_source(cx, 0).is_none()
        && user_source(cx, 1).is_none()
}

/// User-data dword `16 + k` of a compute program's spill table
/// ([`spills_user_data`]): the root argument it holds, in a `b0` dword of
/// its own, past those of the program's user SGPRs. `None` where no root
/// parameter covers it, or `b0` has no free dword.
pub(super) fn spilled_user_dword(cx: &mut Cx<'_>, k: u32) -> Option<String> {
    let dword = u8::try_from(u32::from(SPILL_FIRST).checked_add(k)?).ok()?;
    let source = user_source(cx, dword)?;
    let (_, sgprs) = user_range(cx);
    let taken = |cx: &Cx<'_>, d: u8| cx.iface.user_data.iter().any(|u| u.dword == d);
    let index = match cx.iface.user_data.iter().find(|u| u.source == source) {
        Some(u) => u.dword,
        None => (u8::try_from(sgprs).ok()?..MAX_USER_DWORDS).find(|&d| !taken(cx, d))?,
    };
    cx.iface.add_user(index, source);
    Some(user_expr(index, source))
}

/// Whether the program reads its base vertex from user data on entry
/// ([`is_console_dword`]): then its v0 is the vertex index without it.
fn reads_base_vertex(cx: &Cx<'_>) -> bool {
    let sgpr = cx.p.native.stage.user_sgpr(VS_BASE_VERTEX);
    cx.stage == Stage::Vertex
        && user_source(cx, VS_BASE_VERTEX).is_none()
        && cx.p.ir.inputs().iter().any(|u| {
            u.reg.sgpr_number().map(u16::from) == Some(sgpr)
                && !cx.is_mask(u.value)
                && cx.is_read(u.value)
        })
}

/// The expression an SGPR holds on entry.
fn sgpr_entry(cx: &mut Cx<'_>, n: u16) -> Option<String> {
    let (first, count) = user_range(cx);
    let console = n
        .checked_sub(first)
        .and_then(|d| u8::try_from(d).ok())
        .filter(|&d| is_console_dword(cx, d));
    if let Some(dword) = console {
        if dword == VS_BASE_VERTEX {
            let k = cx.iface.host_constant(HostConstant::BaseVertex)?;
            return Some(format!("vi_hc({k})"));
        }
        return user_dword(cx, dword);
    }
    if n >= first && n - first < count {
        let dword = u8::try_from(n - first).ok()?;
        if dword < 2 && spills_user_data(cx) {
            return Some("0u".into());
        }
        return user_dword(cx, dword);
    }
    match (&cx.p.native.io, cx.stage) {
        (StageIo::Cs(c), _) => {
            let mut next = u16::from(c.user_sgprs());
            for (bit, comp) in [(7, "x"), (8, "y"), (9, "z")] {
                if c.rsrc2 >> bit & 1 != 0 {
                    if n == next {
                        cx.st.group_id = true;
                        return Some(format!("vi_gid.{comp}"));
                    }
                    next += 1;
                }
            }
            None
        }
        (_, Stage::Pixel) => Some("0u".into()),
        (_, Stage::Mesh) if n == 3 => {
            let shift = if cx.wave64 { 6 } else { 5 };
            Some(format!("((vi_gi >> {shift}) << 24)"))
        }
        _ => None,
    }
}

/// The expression a VGPR holds on entry.
fn vgpr_entry(cx: &mut Cx<'_>, n: u8) -> Option<String> {
    match &cx.p.native.io {
        StageIo::Cs(c) => (n < c.thread_id_vgprs())
            .then(|| ["vi_tid.x", "vi_tid.y", "vi_tid.z"][usize::from(n.min(2))].to_owned()),
        StageIo::Ps { input_addr, .. } => ps_vgpr(cx, *input_addr, n),
        StageIo::Vs { inputs, .. } => {
            let inputs = inputs.clone();
            vs_vgpr(cx, &inputs, n)
        }
        StageIo::Ms(m) if n == 5 => {
            cx.st.group_id = true;
            Some(format!("(vi_gid.x * {}u)", m.threads))
        }
        _ => None,
    }
}

fn ps_vgpr(cx: &mut Cx<'_>, addr: u32, n: u8) -> Option<String> {
    const SIZES: [u8; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    let mut at = 0u8;
    for (bit, &size) in SIZES.iter().enumerate() {
        if addr >> bit & 1 == 0 {
            continue;
        }
        if n < at + size {
            let k = n - at;
            return ps_system(cx, bit, k);
        }
        at += size;
    }
    None
}

fn ps_system(cx: &mut Cx<'_>, bit: usize, k: u8) -> Option<String> {
    match bit {
        0..=2 | 4..=6 => {
            cx.st.barycentrics[bit] = true;
            let c = if k == 0 { "y" } else { "z" };
            Some(format!("asuint(vi_bary{bit}.{c})"))
        }
        8..=11 => {
            cx.st.position = true;
            Some(format!("asuint(vi_pos.{})", ["x", "y", "z", "w"][bit - 8]))
        }
        12 => {
            cx.st.front_face = true;
            Some("(vi_front ? 1u : 0u)".into())
        }
        POS_FIXED_PT => {
            cx.st.position = true;
            Some(POS_FIXED_PT_VALUE.into())
        }
        _ => None,
    }
}

/// `SPI_PS_INPUT_ENA`'s bit of `POS_FIXED_PT`: the pixel's integer
/// position, x in bits 0-15 and y in bits 16-31, after every other
/// system value. The title's programs read it as such: each half
/// converted to a float and 0.5 added (the pixel's centre), masked to a
/// tile, or as a packed 16-bit image address.
const POS_FIXED_PT: usize = 15;

/// `POS_FIXED_PT` from `SV_Position`, whose x and y are the pixel's
/// centre (or a sample's position in it), so their integer parts are the
/// pixel's.
const POS_FIXED_PT_VALUE: &str = "((uint(vi_pos.x) & 0xFFFFu) | (uint(vi_pos.y) << 16))";

fn vs_vgpr(cx: &mut Cx<'_>, inputs: &[crate::container::VsInput], n: u8) -> Option<String> {
    if n == 0 {
        cx.st.vertex_id = true;
        // A program that adds the base vertex from its user data has the
        // index without it; otherwise the console's includes it.
        if reads_base_vertex(cx) {
            return Some("vi_vid".into());
        }
        let k = cx.iface.host_constant(HostConstant::VertexBase)?;
        return Some(format!("(vi_vid + vi_hc({k}))"));
    }
    if n == 3 {
        cx.st.instance_id = true;
        return Some("vi_iid".into());
    }
    let i = inputs
        .iter()
        .find(|i| n >= i.vgpr && n - i.vgpr < 4 && i.mask >> (n - i.vgpr) & 1 != 0)?;
    let row = u32::from(i.row);
    let el = cx.p.signatures.inputs.iter().find(|e| e.register == row)?;
    let entry = (el.name.clone(), el.index, el.component_type);
    cx.st.inputs.insert(row, entry);
    Some(format!(
        "asuint(vi_in{row}.{})",
        ["x", "y", "z", "w"][usize::from(n - i.vgpr)]
    ))
}

/// Assigns every value read on entry from its host source.
///
/// A VGPR with no host source that only reaches code as an old value
/// (what a guarded write keeps in the lanes it skips, or a phi argument)
/// is one the compiler merely carries along: in those lanes the register
/// was never written, the console leaves it undefined, and it reads as 0.
/// One an op reads as a source is a system value the stage would have to
/// supply; it stays unassigned, and [`Refusal::Entry`] names it.
pub(super) fn entry_values(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    let inputs = cx.p.ir.inputs().to_vec();
    for u in inputs {
        if cx.is_mask(u.value) || !cx.is_read(u.value) {
            continue;
        }
        let expr = match u.reg.file() {
            RegFile::Scc => Some("0u".to_owned()),
            RegFile::Scalar => u
                .reg
                .sgpr_number()
                .and_then(|n| sgpr_entry(cx, u16::from(n))),
            RegFile::Vector => u
                .reg
                .vgpr_number()
                .and_then(|n| vgpr_entry(cx, n))
                .or_else(|| (!read_as_source(cx, u.value)).then(|| "0u".to_owned())),
        };
        if let Some(e) = expr {
            let name = cx.name_def(u.value)?;
            cx.out.line(&format!("{name} = {e};"))?;
        }
    }
    Ok(())
}

/// Whether an op reads `v` as a source, or a branch decides on it (rather
/// than only keeping it or merging it in a phi).
fn read_as_source(cx: &Cx<'_>, v: ValueId) -> bool {
    let ir = cx.p.ir;
    cx.readers_of(v).iter().any(|r| match *r {
        Reader::Op(at) => ir
            .op(at)
            .is_some_and(|op| ir.reads(op).iter().any(|u| u.value == v)),
        Reader::Branch(_) => true,
        Reader::Phi(_) => false,
    })
}

/// The attribute row an interpolation attribute index reads.
fn attr_row(cx: &mut Cx<'_>, attr: u8) -> Result<u32, Refusal> {
    let StageIo::Ps { inputs, .. } = &cx.p.native.io else {
        return Err(Refusal::Input("interpolation outside a pixel program"));
    };
    let row = inputs
        .iter()
        .find(|i| i.attr == attr)
        .map(|i| u32::from(i.row))
        .ok_or(Refusal::Input("an attribute the stage data does not list"))?;
    cx.st.attrs.insert(row);
    Ok(row)
}

/// What an interpolation op reads of an attribute: its row, channel and,
/// for 16-bit values, which half. Records the component as read.
#[derive(Clone, Copy)]
struct Channel {
    row: u32,
    chan: u8,
    high: Option<bool>,
    packed: bool,
}

/// The channel `chan` of attribute `attr`.
fn channel(cx: &mut Cx<'_>, attr: u8, chan: u8, high: Option<bool>) -> Result<Channel, Refusal> {
    let row = attr_row(cx, attr)?;
    let chan = chan & 3;
    let packed = cx.p.options.link == Link::Packed;
    if !cx.st.components.add(row, 1 << chan) && packed {
        return Err(Refusal::Input("an attribute row past the host's registers"));
    }
    Ok(Channel {
        row,
        chan,
        high,
        packed,
    })
}

/// Vertex `k`'s dword of a channel, as a float (or the 16-bit half).
fn vertex_value(ch: Channel, k: u8) -> String {
    let Channel {
        row, chan, high, ..
    } = ch;
    let raw = if ch.packed {
        format!("GetAttributeAtVertex(vi_l{row}_{chan}, {k})")
    } else {
        let c = ["x", "y", "z", "w"][usize::from(chan)];
        format!("GetAttributeAtVertex(vi_a{row}, {k}).{c}")
    };
    match high {
        None => format!("asfloat({raw})"),
        Some(h) => format!("f16tof32({raw} >> {}u)", if h { 16 } else { 0 }),
    }
}

/// `P0`, `P10` or `P20` of an attribute channel.
fn param(ch: Channel, which: u8) -> String {
    let p0 = vertex_value(ch, 0);
    match which {
        0 => p0,
        k => format!("({} - {p0})", vertex_value(ch, k)),
    }
}

pub(super) fn interp(cx: &mut Cx<'_>, op: &Op, inst: &Instruction) -> Result<OpOut, Refusal> {
    match inst.fields {
        Fields::Vintrp(v) => interp32(cx, op, inst, v),
        Fields::Valu(v) => interp16(cx, op, inst, &v),
        _ => Err(Refusal::Opcode(inst.name())),
    }
}

fn attr_of(o: Operand) -> Result<(u8, u8, bool), Refusal> {
    match o {
        Operand::Attr { index, chan, high } => Ok((index, chan, high)),
        _ => Err(Refusal::Form {
            op: "v_interp",
            what: "an operand that is not an attribute",
        }),
    }
}

fn vgpr_value(cx: &mut Cx<'_>, op: &Op, o: Operand) -> Result<String, Refusal> {
    let Operand::Vgpr(r) = o else {
        return Err(Refusal::Form {
            op: "v_interp",
            what: "a barycentric outside a VGPR",
        });
    };
    let v =
        cx.p.ir
            .read(op, Reg::vgpr(r.first))
            .ok_or(Refusal::Inconsistent("an interpolation read"))?;
    cx.val(v)
}

fn dst_value(cx: &Cx<'_>, op: &Op, o: Operand) -> Result<ValueId, Refusal> {
    let Operand::Vgpr(r) = o else {
        return Err(Refusal::Inconsistent(
            "an interpolation without a VGPR destination",
        ));
    };
    cx.p.ir
        .write(op, Reg::vgpr(r.first))
        .ok_or(Refusal::Inconsistent("an interpolation write"))
}

fn interp32(
    cx: &mut Cx<'_>,
    op: &Op,
    inst: &Instruction,
    v: crate::isa::Vintrp,
) -> Result<OpOut, Refusal> {
    let (attr, chan, _) = attr_of(v.attr)?;
    let ch = channel(cx, attr, chan, None)?;
    let dst = dst_value(cx, op, v.dst)?;
    let mut out = OpOut::default();
    let e = match inst.name() {
        "v_interp_p1_f32" => {
            let i = vgpr_value(cx, op, v.src)?;
            format!("mad(asfloat({i}), {}, {})", param(ch, 1), param(ch, 0))
        }
        "v_interp_p2_f32" => {
            let j = vgpr_value(cx, op, v.src)?;
            let d = vgpr_value(cx, op, v.dst)?;
            format!("mad(asfloat({j}), {}, asfloat({d}))", param(ch, 2))
        }
        "v_interp_mov_f32" => match v.src {
            Operand::InterpParam(p) if p <= 2 => param(ch, [1, 2, 0][usize::from(p)]),
            _ => {
                return Err(Refusal::Form {
                    op: "v_interp_mov_f32",
                    what: "a parameter",
                });
            }
        },
        name => return Err(Refusal::Opcode(name)),
    };
    out.def(dst, format!("asuint({e})"));
    Ok(out)
}

fn interp16(cx: &mut Cx<'_>, op: &Op, inst: &Instruction, v: &Valu) -> Result<OpOut, Refusal> {
    let (attr, chan, high) = attr_of(v.src[0].ok_or(Refusal::Inconsistent("v_interp source"))?)?;
    let high = high || v.mods.opsel & 1 != 0;
    let ch = channel(cx, attr, chan, Some(high))?;
    let dst = v.dst.ok_or(Refusal::Inconsistent("v_interp destination"))?;
    let dst = dst_value(cx, op, dst)?;
    let bary = vgpr_value(
        cx,
        op,
        v.src[1].ok_or(Refusal::Inconsistent("v_interp source"))?,
    )?;
    let mut out = OpOut::default();
    match inst.name() {
        "v_interp_p1ll_f16" => {
            let e = format!("mad(asfloat({bary}), {}, {})", param(ch, 1), param(ch, 0));
            out.def(dst, format!("asuint({e})"));
        }
        "v_interp_p2_f16" => {
            let s2 = v.src[2].ok_or(Refusal::Inconsistent("v_interp source"))?;
            let d = vgpr_value(cx, op, s2)?;
            let e = format!("mad(asfloat({bary}), {}, asfloat({d}))", param(ch, 2));
            let half = format!("f32tof16({e})");
            let merged = valu::merge_half(cx, op, dst, &half, v.mods.opsel & 8 != 0)?;
            out.def(dst, merged);
        }
        name => return Err(Refusal::Opcode(name)),
    }
    Ok(out)
}

fn export_value(cx: &mut Cx<'_>, op: &Op, o: Option<Operand>) -> Result<String, Refusal> {
    match o {
        Some(Operand::Vgpr(r)) => {
            let v =
                cx.p.ir
                    .read(op, Reg::vgpr(r.first))
                    .ok_or(Refusal::Inconsistent("an export read"))?;
            cx.val(v)
        }
        _ => Ok("0u".into()),
    }
}

/// The four channels of an export as `uint` expressions.
fn channels(cx: &mut Cx<'_>, op: &Op, e: &crate::isa::Exp) -> Result<[String; 4], Refusal> {
    let mut out: [String; 4] = Default::default();
    for (c, slot) in out.iter_mut().enumerate() {
        if e.en >> c & 1 == 0 {
            "0u".clone_into(slot);
            continue;
        }
        let v = export_value(cx, op, e.src[c])?;
        *slot = if e.compr {
            format!(
                "asuint(f16tof32({v} >> {}u))",
                if c & 1 == 1 { 16 } else { 0 }
            )
        } else {
            v
        };
    }
    Ok(out)
}

pub(super) fn export(cx: &mut Cx<'_>, op: &Op, inst: &Instruction) -> Result<OpOut, Refusal> {
    let Fields::Exp(e) = inst.fields else {
        return Err(Refusal::Inconsistent("an export without export fields"));
    };
    let ch = channels(cx, op, &e)?;
    let mut out = OpOut::default();
    // The channels hold the exported bits; a float output takes them as a
    // float (`asfloat`), never as a converted integer.
    let assign = |name: &str, bits: &str, ch: &[String; 4], en: u8| -> Vec<String> {
        (0..4)
            .filter(|c| en >> c & 1 != 0)
            .map(|c| format!("{name}.{} = {bits}({});", ["x", "y", "z", "w"][c], ch[c]))
            .collect()
    };
    match (cx.stage, e.target) {
        (Stage::Pixel, t @ 0..=7) => {
            let ty =
                cx.p.signatures
                    .outputs
                    .iter()
                    .find(|s| s.system_value == 64 && s.index == u32::from(t))
                    .map_or(3, |s| s.component_type);
            cx.st.targets.insert(t, ty);
            out.effects
                .extend(assign(&format!("vi_o{t}"), bits_as(ty), &ch, e.en));
        }
        (Stage::Pixel, 8) => {
            if e.en & !1 != 0 {
                return Err(Refusal::Output("stencil or sample-mask export"));
            }
            cx.st.depth = true;
            out.effects.push(format!("vi_depth = asfloat({});", ch[0]));
        }
        (_, 9) => {}
        (Stage::Vertex | Stage::Mesh, 12) => {
            cx.st.out_position = true;
            let name = if cx.stage == Stage::Mesh {
                "vi_verts[vi_gi].pos"
            } else {
                "vi_opos"
            };
            out.effects.extend(assign(name, "asfloat", &ch, e.en));
            if cx.stage == Stage::Mesh {
                wrap_vertex(cx, &mut out.effects);
            }
        }
        (Stage::Vertex | Stage::Mesh, 13..=15) if e.en == 0 => {}
        (Stage::Mesh, t @ 13..=15) => {
            distance_export(cx, t - 12, &ch, e.en, &mut out)?;
            wrap_vertex(cx, &mut out.effects);
        }
        (Stage::Vertex | Stage::Mesh, 32..=63) => {
            param_export(cx, e.target - 32, &ch, e.en, &mut out)?;
        }
        (Stage::Mesh, 20) => prim_export(cx, &ch[0], &mut out),
        _ => return Err(Refusal::Output("an export target of this stage")),
    }
    Ok(out)
}

/// `exp pos<slot>` (1-3) of a mesh program: the misc vector or a
/// distance vector, in the order `PA_CL_VS_OUT_CNTL` enables them. A
/// distance the register enables as a clip (or cull) distance is that
/// component of `SV_ClipDistance<d>` (`SV_CullDistance<d>`); the other
/// components of the vector are 0, which neither clips nor culls. The
/// misc vector's point size has no host counterpart and is dropped.
fn distance_export(
    cx: &mut Cx<'_>,
    slot: u8,
    ch: &[String; 4],
    en: u8,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let StageIo::Ms(m) = &cx.p.native.io else {
        return Err(Refusal::Inconsistent("a mesh program without mesh data"));
    };
    let cntl = m.clip_cntl;
    let vectors: Vec<Option<usize>> = [
        (VS_OUT_MISC_VEC_ENA, None),
        (VS_OUT_CCDIST0_VEC_ENA, Some(0)),
        (VS_OUT_CCDIST1_VEC_ENA, Some(1)),
    ]
    .iter()
    .filter(|(bit, _)| cntl & bit != 0)
    .map(|&(_, v)| v)
    .collect();
    let which = vectors.get(usize::from(slot) - 1).ok_or(Refusal::Output(
        "a position export the stage does not enable",
    ))?;
    let Some(d) = *which else {
        if en & !1 != 0 {
            return Err(Refusal::Output("an edge flag, layer or viewport export"));
        }
        return Ok(());
    };
    for (kind, sizes, first_bit) in [("clip", cx.st.clip, 0), ("cull", cx.st.cull, 8)] {
        for (c, chan) in ch.iter().enumerate().take(usize::from(sizes[d])) {
            let bit = first_bit + 4 * d + c;
            let on = en >> c & 1 != 0 && cntl >> bit & 1 != 0;
            let value = if on {
                format!("asfloat({chan})")
            } else {
                "0.0f".to_owned()
            };
            out.effects.push(format!(
                "vi_verts[vi_gi].{kind}{d}{} = {value};",
                swizzle(sizes[d], c)
            ));
        }
    }
    Ok(())
}

/// The component `c` of a vector of `n` floats (none for a scalar).
fn swizzle(n: u8, c: usize) -> &'static str {
    if n == 1 {
        ""
    } else {
        [".x", ".y", ".z", ".w"][c & 3]
    }
}

fn wrap_vertex(cx: &Cx<'_>, effects: &mut Vec<String>) {
    let max = cx.iface.mesh.map_or(0, |m| m.vertices);
    let body = std::mem::take(effects);
    effects.push(format!("if (vi_gi < {max}u) {{"));
    effects.extend(body);
    effects.push("}".into());
}

fn param_export(
    cx: &mut Cx<'_>,
    param: u8,
    ch: &[String; 4],
    en: u8,
    out: &mut OpOut,
) -> Result<(), Refusal> {
    let outputs = match &cx.p.native.io {
        StageIo::Vs { outputs, .. } => outputs.clone(),
        StageIo::Ms(m) => m.outputs.clone(),
        _ => Vec::new(),
    };
    let o = outputs
        .iter()
        .find(|o| o.param == param || o.param == param | 0x80)
        .ok_or(Refusal::Output("a parameter the stage data does not list"))?;
    let row = u32::from(o.row);
    let per_prim = o.param & 0x80 != 0;
    if let (Stage::Mesh, Link::Reads(reads)) = (cx.stage, cx.p.options.link) {
        return packed_export(cx, (row, per_prim), ch, (en, &reads), out);
    }
    let name = match (cx.stage, per_prim) {
        (Stage::Mesh, true) => format!("vi_prims[vi_gi].a{row}"),
        (Stage::Mesh, false) => format!("vi_verts[vi_gi].a{row}"),
        _ => format!("vi_oa{row}"),
    };
    if per_prim {
        cx.st.prim_attrs.insert(row);
    } else {
        cx.st.attrs.insert(row);
        let _ = cx.st.components.add(row, en);
    }
    for c in (0..4).filter(|c| en >> c & 1 != 0) {
        out.effects
            .push(format!("{name}.{} = {};", ["x", "y", "z", "w"][c], ch[c]));
    }
    if cx.stage == Stage::Mesh {
        let max = cx
            .iface
            .mesh
            .map_or(0, |m| if per_prim { m.primitives } else { m.vertices });
        let body = std::mem::take(&mut out.effects);
        out.effects.push(format!("if (vi_gi < {max}u) {{"));
        out.effects.extend(body);
        out.effects.push("}".into());
    }
    Ok(())
}

/// A mesh program's parameter export in a packed layout: the components
/// its pipeline's pixel program declares, each its own output; the others
/// nothing reads.
fn packed_export(
    cx: &mut Cx<'_>,
    (row, per_prim): (u32, bool),
    ch: &[String; 4],
    (en, reads): (u8, &Components),
    out: &mut OpOut,
) -> Result<(), Refusal> {
    if per_prim {
        return Err(Refusal::Output(
            "a parameter per primitive in a packed layout",
        ));
    }
    let max = cx.iface.mesh.map_or(0, |m| m.vertices);
    let mut kept = Vec::new();
    for (c, value) in (0u8..4).zip(ch) {
        if en >> c & 1 != 0 && reads.has(row, c) {
            let _ = cx.st.components.add(row, 1 << c);
            kept.push(format!("vi_verts[vi_gi].l{row}_{c} = {value};"));
        }
    }
    if !kept.is_empty() {
        cx.st.attrs.insert(row);
        out.effects.push(format!("if (vi_gi < {max}u) {{"));
        out.effects.extend(kept);
        out.effects.push("}".into());
    }
    Ok(())
}

fn prim_export(cx: &mut Cx<'_>, data: &str, out: &mut OpOut) {
    let m = cx.iface.mesh.unwrap_or(MeshLimits {
        vertices: 0,
        primitives: 0,
        topology: 2,
    });
    let (ty, idx) = if m.topology == 1 {
        (
            "uint2",
            format!("uint2({data} & 0x1FFu, ({data} >> 10) & 0x1FFu)"),
        )
    } else {
        (
            "uint3",
            format!("uint3({data} & 0x1FFu, ({data} >> 10) & 0x1FFu, ({data} >> 20) & 0x1FFu)"),
        )
    };
    // An index past the vertices output is undefined on the console and
    // stops the host's GPU: such a primitive is culled, its indices 0.
    let vertices = m.vertices.max(1);
    out.effects
        .push(format!("if (vi_gi < {}u) {{", m.primitives));
    out.effects.push(format!("{ty} vi_pi = {idx};"));
    out.effects
        .push(format!("bool vi_past = any(vi_pi >= {vertices}u);"));
    out.effects
        .push(format!("vi_tris[vi_gi] = vi_past ? ({ty})0 : vi_pi;"));
    out.effects.push(format!(
        "vi_prims[vi_gi].cull = vi_past || ({data} >> 31) != 0u;"
    ));
    out.effects.push("}".into());
}

pub(super) fn message(cx: &mut Cx<'_>, _op: &Op, inst: &Instruction) -> Result<OpOut, Refusal> {
    let Fields::Sopp(s) = inst.fields else {
        return Ok(OpOut::default());
    };
    let out = OpOut::default();
    if inst.name() != "s_sendmsg" || s.imm & 0xF != GS_ALLOC_REQ {
        return Ok(out);
    }
    if cx.stage != Stage::Mesh {
        return Err(Refusal::Output(
            "an output allocation outside a mesh program",
        ));
    }
    // The counts are set once at entry to the program's maxima, with every
    // primitive degenerate and culled until the program exports it
    // ([`mesh_prologue`]): what the console allocates below the maxima
    // draws the same. The host's call must dominate every output write,
    // which the console's request (sent from one lane, after a branch)
    // need not.
    Ok(out)
}

/// The mesh program's first statements: `SetMeshOutputCounts` at its
/// maxima, and every primitive degenerate (`(0, 0, 0)`) and culled.
fn mesh_prologue(cx: &Cx<'_>, lines: &mut Vec<String>) {
    let Some(m) = cx.iface.mesh else {
        return;
    };
    let (v, p) = (m.vertices.max(1), m.primitives.max(1));
    let threads = cx.iface.threads[0].max(1);
    let zero = if m.topology == 1 {
        "uint2(0u, 0u)"
    } else {
        "uint3(0u, 0u, 0u)"
    };
    lines.push(format!("SetMeshOutputCounts({v}u, {p}u);"));
    lines.push(format!(
        "for (uint k = vi_gi; k < {p}u; k += {threads}u) {{ vi_tris[k] = {zero}; vi_prims[k].cull = true; }}"
    ));
    // What the pixel program reads and no export writes is 0.
    if let Link::Reads(reads) = cx.p.options.link {
        let unwritten: Vec<String> = reads
            .iter()
            .filter(|&(row, c)| !cx.st.components.has(row, c))
            .map(|(row, c)| format!("vi_verts[k].l{row}_{c} = 0u;"))
            .collect();
        if !unwritten.is_empty() {
            lines.push(format!(
                "for (uint k = vi_gi; k < {v}u; k += {threads}u) {{ {} }}",
                unwritten.join(" ")
            ));
        }
    }
}

pub(super) fn discard(cx: &mut Cx<'_>, lanes: Bool) -> Result<(), Refusal> {
    if cx.stage != Stage::Pixel {
        return Err(Refusal::Output("a discard outside a pixel program"));
    }
    let c = bools::expr(cx, lanes)?;
    cx.out.line(&format!("if ({c}) discard;"))
}

fn type_of(component_type: u32) -> &'static str {
    match component_type {
        1 => "uint4",
        2 => "int4",
        _ => "float4",
    }
}

/// The cast that takes exported bits as a component of [`type_of`]'s
/// vector for `component_type`.
fn bits_as(component_type: u32) -> &'static str {
    match component_type {
        1 => "asuint",
        2 => "asint",
        _ => "asfloat",
    }
}

/// The attribute lines before the entry point and its signature.
pub(super) fn entry_open(cx: &mut Cx<'_>) -> Result<Vec<String>, Refusal> {
    let mut lines = Vec::new();
    let mut params: Vec<String> = Vec::new();
    match cx.stage {
        Stage::Compute => {
            let [x, y, z] = cx.iface.threads;
            lines.push(format!("[numthreads({x}, {y}, {z})]"));
            if let Some(w) = cx.iface.wave_size {
                lines.push(format!("[WaveSize({w})]"));
            }
            params.push("uint3 vi_tid : SV_GroupThreadID".into());
            params.push("uint3 vi_gid : SV_GroupID".into());
            params.push("uint vi_gi : SV_GroupIndex".into());
        }
        Stage::Mesh => mesh_open(cx, &mut lines, &mut params)?,
        Stage::Pixel => pixel_params(cx, &mut params),
        Stage::Vertex => vertex_params(cx, &mut params),
    }
    lines.push(format!("void main({}) {{", params.join(", ")));
    Ok(lines)
}

/// The fields of a mesh program's vertex: the position, the linked rows
/// right after it as the pixel program declares them ([`linked_rows`]),
/// then the distances.
fn mesh_vertex_fields(cx: &Cx<'_>) -> Vec<String> {
    let mut vert = vec!["float4 pos : SV_Position;".to_owned()];
    match cx.p.options.link {
        Link::Reads(reads) => vert.extend(
            reads
                .iter()
                .map(|(r, c)| format!("uint l{r}_{c} : ATTR{};", link::semantic(r, c))),
        ),
        Link::Rows | Link::Packed => vert.extend(
            linked_rows(cx)
                .iter()
                .map(|r| format!("uint4 a{r} : ATTR{r};")),
        ),
    }
    for (kind, semantic, sizes) in [
        ("clip", "SV_ClipDistance", cx.st.clip),
        ("cull", "SV_CullDistance", cx.st.cull),
    ] {
        for (d, &n) in sizes.iter().enumerate().filter(|(_, n)| **n > 0) {
            let ty = if n == 1 {
                "float".to_owned()
            } else {
                format!("float{n}")
            };
            vert.push(format!("{ty} {kind}{d} : {semantic}{d};"));
        }
    }
    vert
}

/// Refuses a mesh program whose outputs the validator would refuse: each
/// output's dwords times the vertex (or primitive) count rounded up to
/// 32, at most [`MAX_MESH_OUTPUT_BYTES`]. Every row up to the highest is
/// declared whole, written or not, since D3D12 links the pixel program's
/// inputs by register and DXC packs narrower rows together; a program
/// that writes few of many rows can then be over the limit, and fit in a
/// packed layout ([`Link::Reads`]), counted by its components.
fn check_mesh_output_size(cx: &Cx<'_>, m: super::MeshLimits) -> Result<(), Refusal> {
    let rows = u32::try_from(linked_rows(cx).len()).map_err(|_| Refusal::TooLarge)?;
    let parameters = match cx.p.options.link {
        Link::Reads(reads) => reads.count(),
        Link::Rows | Link::Packed => 4 * rows,
    };
    let prim_rows = u32::try_from(cx.st.prim_attrs.len()).map_err(|_| Refusal::TooLarge)?;
    let distances: u32 = cx
        .st
        .clip
        .iter()
        .chain(&cx.st.cull)
        .map(|&n| u32::from(n))
        .sum();
    let vertex_dwords = 4 + parameters + distances;
    let prim_dwords = 1 + 4 * prim_rows;
    let align = |n: u32| n.max(1).div_ceil(32) * 32;
    let bytes = 4 * (vertex_dwords * align(m.vertices) + prim_dwords * align(m.primitives));
    if bytes > MAX_MESH_OUTPUT_BYTES {
        return Err(super::MESH_OUTPUTS_OVER);
    }
    Ok(())
}

fn mesh_open(
    cx: &mut Cx<'_>,
    lines: &mut Vec<String>,
    params: &mut Vec<String>,
) -> Result<(), Refusal> {
    let m = cx
        .iface
        .mesh
        .ok_or(Refusal::Inconsistent("a mesh program without limits"))?;
    check_mesh_output_size(cx, m)?;
    let vert = mesh_vertex_fields(cx);
    let mut prim = vec!["bool cull : SV_CullPrimitive;".to_owned()];
    prim.extend(
        cx.st
            .prim_attrs
            .iter()
            .map(|r| format!("uint4 a{r} : ATTR{r};")),
    );
    cx.globals
        .push(format!("struct VIVertex {{ {} }};", vert.join(" ")));
    cx.globals
        .push(format!("struct VIPrimitive {{ {} }};", prim.join(" ")));
    cx.iface.parameters = cx
        .st
        .attrs
        .iter()
        .chain(&cx.st.prim_attrs)
        .copied()
        .collect();
    if let Link::Reads(reads) = cx.p.options.link {
        cx.iface.packed = Some(reads);
    }
    let topo = if m.topology == 1 { "line" } else { "triangle" };
    lines.push(format!("[numthreads({}, 1, 1)]", cx.iface.threads[0]));
    lines.push(format!("[outputtopology(\"{topo}\")]"));
    if let Some(w) = cx.iface.wave_size {
        lines.push(format!("[WaveSize({w})]"));
    }
    params.push("uint3 vi_tid : SV_GroupThreadID".into());
    params.push("uint3 vi_gid : SV_GroupID".into());
    params.push("uint vi_gi : SV_GroupIndex".into());
    params.push(format!(
        "out vertices VIVertex vi_verts[{}]",
        m.vertices.max(1)
    ));
    let idx = if m.topology == 1 { "uint2" } else { "uint3" };
    params.push(format!(
        "out indices {idx} vi_tris[{}]",
        m.primitives.max(1)
    ));
    params.push(format!(
        "out primitives VIPrimitive vi_prims[{}]",
        m.primitives.max(1)
    ));
    Ok(())
}

fn pixel_params(cx: &mut Cx<'_>, params: &mut Vec<String>) {
    // The linked inputs first, as the vertex or mesh program declares its
    // outputs ([`linked_rows`]); the system values after them.
    params.push("float4 vi_pos : SV_Position".into());
    if cx.p.options.link == Link::Packed {
        params.extend(cx.st.components.iter().map(|(r, c)| {
            format!(
                "nointerpolation uint vi_l{r}_{c} : ATTR{}",
                link::semantic(r, c)
            )
        }));
        cx.iface.packed = Some(cx.st.components);
    } else {
        for r in linked_rows(cx) {
            params.push(format!("nointerpolation uint4 vi_a{r} : ATTR{r}"));
        }
    }
    for (bit, used) in cx.st.barycentrics.iter().enumerate() {
        if *used {
            let m = BARYCENTRICS[bit];
            params.push(
                format!("{m} float3 vi_bary{bit} : SV_Barycentrics{bit}")
                    .trim()
                    .to_owned(),
            );
        }
    }
    if cx.st.front_face {
        params.push("bool vi_front : SV_IsFrontFace".into());
    }
    cx.iface.parameters = cx.st.attrs.iter().copied().collect();
    for (&t, &ty) in &cx.st.targets {
        params.push(format!("out {} vi_o{t} : SV_Target{t}", type_of(ty)));
        cx.iface.pixel_outputs.push(PixelOutput::Target {
            index: t,
            component_type: ty,
        });
    }
    if cx.st.depth {
        params.push("out float vi_depth : SV_Depth".into());
        cx.iface.pixel_outputs.push(PixelOutput::Depth);
    }
}

/// The parameter rows a program declares, so that a vertex (or mesh)
/// program's outputs and a pixel program's inputs land in the same
/// registers whatever rows each uses: right after `SV_Position`, `ATTR0`
/// up to the highest row it writes or reads, every one, in ascending
/// order (a vertex program writes the rows it does not export as 0).
fn linked_rows(cx: &Cx<'_>) -> Vec<u32> {
    cx.st
        .attrs
        .last()
        .map_or_else(Vec::new, |&max| (0..=max).collect())
}

fn vertex_params(cx: &mut Cx<'_>, params: &mut Vec<String>) {
    if cx.st.vertex_id {
        params.push("uint vi_vid : SV_VertexID".into());
    }
    if cx.st.instance_id {
        params.push("uint vi_iid : SV_InstanceID".into());
    }
    for (row, (name, index, ty)) in &cx.st.inputs {
        params.push(format!("{} vi_in{row} : {name}{index}", type_of(*ty)));
        cx.iface.vertex_inputs.push(VertexInput {
            register: *row,
            semantic: name.clone(),
            index: *index,
            component_type: *ty,
        });
    }
    params.push("out float4 vi_opos : SV_Position".into());
    for r in linked_rows(cx) {
        params.push(format!("out uint4 vi_oa{r} : ATTR{r}"));
    }
    cx.iface.parameters = cx.st.attrs.iter().copied().collect();
}

/// Lines at the top of the entry point: outputs cleared, the console
/// lane index.
pub(super) fn entry_init(cx: &Cx<'_>) -> Vec<String> {
    let mut lines = Vec::new();
    if cx.stage == Stage::Mesh {
        mesh_prologue(cx, &mut lines);
    }
    for (&t, &ty) in &cx.st.targets {
        lines.push(format!("vi_o{t} = ({})0;", type_of(ty)));
    }
    if cx.st.depth {
        lines.push("vi_depth = 0.0f;".into());
    }
    if cx.stage == Stage::Vertex {
        lines.push("vi_opos = (float4)0;".into());
        for r in linked_rows(cx) {
            lines.push(format!("vi_oa{r} = (uint4)0;"));
        }
    }
    let lane = match (cx.stage, cx.p.native.wave) {
        (Stage::Compute | Stage::Mesh, WaveSize::Wave64) => "vi_gi & 63u",
        (Stage::Compute | Stage::Mesh, WaveSize::Wave32) => "vi_gi & 31u",
        _ => "WaveGetLaneIndex()",
    };
    lines.push(format!("vi_lane = {lane};"));
    if cx.wave_share {
        lines.push("vi_gidx = vi_gi;".into());
    }
    lines.extend(super::barrier::init(cx));
    let _ = (HwStage::Cs, hex(0));
    lines
}

/// Whether implicit derivatives exist: pixel programs, and compute
/// groups whose threads form quads.
pub(super) fn shader_has_derivatives(cx: &Cx<'_>) -> bool {
    match cx.stage {
        Stage::Pixel => true,
        Stage::Compute => {
            let [x, y, _] = cx.iface.threads;
            x % 4 == 0 || (x * y) % 4 == 0
        }
        _ => false,
    }
}
