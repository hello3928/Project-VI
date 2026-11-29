//! Programs the title hands the device as GFX10 machine code with the
//! console's register and resource blobs, not in shader containers
//! (device slots 0x1c8 and 0x218), turned into the [`NativeProgram`]s the
//! translator takes.
//!
//! What a description passes, as observed in Grand Theft Auto VI (counts
//! and layouts only; offsets in bytes):
//!
//! - a **state blob**: the register values the pipeline sets
//!   ([`state::Registers`]). A compute one is 7 dwords: two of a header,
//!   0, the thread-group size (x in bits 0-15, y in 16-31), z in bits 0-15
//!   of the next with bit 20 set for a 32-lane program, then
//!   `COMPUTE_PGM_RSRC1` and `COMPUTE_PGM_RSRC2`.
//! - a **layout blob**: for graphics, the formats, sample description,
//!   topology type and input layout of PC's description ([`state::Layout`]);
//!   for compute, 20 bytes not read.
//! - per program, its **code** and its **resource blob**: a header (4
//!   dwords for a graphics program, the first 2; 6 for a compute program,
//!   the first `0x403`), then 32-byte records, each a kind dword and seven
//!   more. Kind `0x41` is a descriptor range or root value the program
//!   reads: the container's used-resource entry ([`UsedResource`]: u8
//!   class, u8 root kind, u16, table offset in dwords, shader register,
//!   stride, then u8 descriptor dwords, u8 first user-data dword, u8 root
//!   parameter, u8) followed by two dwords not read. Kind `0x42` is a
//!   resource the program declares and kind `0x43` its hash; neither is
//!   read.
//!
//! **User data.** A program's root parameters arrive in user SGPRs from
//! dword [`GRAPHICS_USER_DATA`] (vertex, pixel and mesh programs) or
//! [`COMPUTE_USER_DATA`] (compute), in root signature order, each taking
//! its size (a table 1 dword, a root descriptor 2, root constants their
//! count); after them the address of the view heap, where the root
//! signature lets programs index it, then that of the sampler heap
//! ([`root_layout`]). Every record of the title's first boot (27,690
//! pipelines) agrees, and so do the stages' user SGPR counts. The dwords
//! before are the console's own, which no root parameter covers. A
//! vertex program's dwords 0 and 1 hold its vertex buffer table's
//! address and dword 2 its base vertex: 730 of the 732 distinct raw
//! vertex programs of the title's first boot that read the table load
//! entry `k`, at 16 bytes an entry, for exactly the input slots `k` of
//! their pipeline's input layout (the other two for fewer slots than it
//! lists), and every one fetches at v0 plus dword 2. The translator binds
//! them as such (`hlsl::UserSource::VertexTable`, and the host constant
//! `hlsl::HostConstant::BaseVertex`); a program that reads any other is
//! refused, as any system value it does not supply.
//!
//! **Mesh programs** (slot 2 of a graphics description) are read as the
//! container's are: their group from the subgroup registers
//! ([`state::MeshGroup`]: a lane per vertex and per primitive, the larger
//! count), their clip and cull distances from `PA_CL_VS_OUT_CNTL`, their
//! LDS from `RSRC2_GS`, and their outputs, as a vertex program's, from the
//! parameters their code exports, each in the row of its number. In every
//! one of the title's 12,062 raw mesh pipelines the exports are
//! parameters 0 up to `SPI_VS_OUT_CONFIG`'s count, none of them per
//! primitive, so they link to the pixel program as a vertex program's do.
//!
//! **Pixel inputs of no known kind.** Some of the title's mesh pipelines'
//! pixel programs have an input whose `SPI_PS_INPUT_CNTL` sets bits 12-14
//! ([`SPECIAL_INPUT`]), always the last, reading parameter 6 whatever the
//! mesh program exports. What it holds is not known: a program that reads
//! it is refused ([`UNREAD_PIXEL_INPUT`]); one that does not is taken
//! without it.
//!
//! **Unknown.** Which bit, if any, makes a vertex or mesh program 32 lanes
//! wide: none of the title's vertex programs uses an instruction that
//! tells, so they are taken as 64-lane programs; every one of its mesh
//! programs counts its lanes as a 64-lane program does (`v_mbcnt_hi`, the
//! wave index times 64), so they are too.

pub mod record;
pub mod state;

use super::dxbc::{Dxbc, FourCc};
use super::native::{
    ComputeIo, HwStage, MAX_ROOT_ENTRIES, MeshIo, NativeProgram, PsInput, ResourceClass, RootKind,
    RootParam, StageIo, Usage, UsedResource,
};
use super::{Bytes, ContainerError, code_words, limit};
use crate::isa::{Fields, Operand, Program, WaveSize};

pub use record::{RawProgram, Record};
pub use state::{Layout, LayoutElement, MeshGroup, Registers, StateKind};

/// The first user-data dword of a vertex or pixel program's root
/// parameters.
pub const GRAPHICS_USER_DATA: u8 = 8;
/// The first user-data dword of a compute program's root parameters.
pub const COMPUTE_USER_DATA: u8 = 4;
/// The most root parameters read from a root signature.
pub const MAX_ROOT_PARAMETERS: u32 = 64;
/// The resource blob's record size.
pub const RECORD_BYTES: usize = 32;
/// A record of a range or root value the program reads.
pub const RECORD_USED: u32 = 0x41;
/// A record of a resource the program declares.
pub const RECORD_DECLARED: u32 = 0x42;
/// A record of the program's hash.
pub const RECORD_HASH: u32 = 0x43;
/// A graphics resource blob's first dword.
pub const GRAPHICS_BLOB: u32 = 2;
/// A compute resource blob's first dword.
pub const COMPUTE_BLOB: u32 = 0x403;

/// Root signature flag: programs index the view heap directly.
pub const VIEW_HEAP_INDEXED: u32 = 0x400;
/// Root signature flag: programs index the sampler heap directly.
pub const SAMPLER_HEAP_INDEXED: u32 = 0x800;

/// The `SPI_PS_INPUT_CNTL` bits of a pixel input of no known kind.
pub const SPECIAL_INPUT: u32 = 0x7000;
/// The most lanes a host mesh program's group has.
pub const MAX_MESH_LANES: u32 = 128;
/// The most vertices or primitives a host mesh program outputs.
pub const MAX_MESH_OUTPUTS: u32 = 256;

/// Why a program was not taken.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RawError {
    /// A blob does not parse.
    #[error("{0}")]
    Malformed(#[from] ContainerError),
    /// The program is of a kind not read yet, or its pipeline has none
    /// of its stage; one of [`UNREAD`].
    #[error("{0}")]
    Unread(&'static str),
}

/// A mesh program whose group the host does not run.
pub const UNREAD_MESH_GROUP: &str =
    "a mesh program of no vertices or primitives, or more lanes than a host group has";
/// A pixel program that reads an input of no known kind.
pub const UNREAD_PIXEL_INPUT: &str = "a pixel program that reads an input of no known kind";
/// A mesh pipeline's state has no vertex program.
pub const UNREAD_NO_VERTEX: &str = "a mesh pipeline's state has no vertex program";
/// A vertex pipeline's state has no mesh program.
pub const UNREAD_NO_MESH: &str = "a vertex pipeline's state has no mesh program";
/// A program whose blobs do not parse.
pub const UNREAD_MALFORMED: &str = "a raw program whose blobs do not parse";
/// Every reason [`RawError::Unread`] and [`Record::Unread`] carry, in
/// their record numbers' order.
pub const UNREAD: [&str; 5] = [
    UNREAD_MESH_GROUP,
    UNREAD_PIXEL_INPUT,
    UNREAD_NO_VERTEX,
    UNREAD_NO_MESH,
    UNREAD_MALFORMED,
];

/// The root parameters of the serialized root signature `blob` (a DXBC
/// container with an `RTS0` part), each with the user-data dwords it takes
/// from `first`, followed by the heap addresses its flags give programs.
///
/// # Errors
/// [`ContainerError`] when the blob does not parse.
pub fn root_layout(blob: &[u8], first: u8) -> Result<Vec<RootParam>, ContainerError> {
    let dxbc = Dxbc::parse(blob)?;
    let part = dxbc
        .part(FourCc::RTS0)
        .ok_or(ContainerError::Malformed("a root signature without RTS0"))?;
    let rts = Bytes::new(part.data, "RTS0");
    let count = rts.u32(4)?;
    limit(
        "root parameters",
        u64::from(count),
        u64::from(MAX_ROOT_PARAMETERS),
    )?;
    let table = usize::try_from(rts.u32(8)?).unwrap_or(usize::MAX);
    let flags = rts.u32(20)?;
    let mut out = Vec::new();
    let mut next = first;
    for slot in 0..count {
        let at = table.saturating_add(12 * usize::try_from(slot).unwrap_or(usize::MAX));
        let body = usize::try_from(rts.u32(at.saturating_add(8))?).unwrap_or(usize::MAX);
        let (kind, sgprs, register) = match rts.u32(at)? {
            0 => (RootKind::Table, 1, 0),
            1 => (
                RootKind::Constants,
                rts.u32(body.saturating_add(8))?,
                rts.u32(body)?,
            ),
            2..=4 => (RootKind::Descriptor, 2, rts.u32(body)?),
            _ => {
                return Err(ContainerError::Malformed(
                    "a root parameter of unknown type",
                ));
            }
        };
        out.push(param(kind, sgprs, register, next, slot)?);
        next = advance(next, sgprs)?;
    }
    for (flag, kind) in [
        (VIEW_HEAP_INDEXED, RootKind::ResourceHeap),
        (SAMPLER_HEAP_INDEXED, RootKind::SamplerHeap),
    ] {
        if flags & flag != 0 {
            // A heap is no root parameter: its slot names none.
            out.push(param(kind, 1, 0, next, u32::from(u8::MAX))?);
            next = advance(next, 1)?;
        }
    }
    Ok(out)
}

fn param(
    kind: RootKind,
    sgprs: u32,
    register: u32,
    user_data: u8,
    slot: u32,
) -> Result<RootParam, ContainerError> {
    Ok(RootParam {
        kind,
        table_offset_dwords: 0,
        sgprs,
        base_register: register,
        user_data,
        slot: u8::try_from(slot).map_err(|_| ContainerError::Malformed("a root slot past 255"))?,
    })
}

/// `at` past `sgprs` dwords, within the 255 dwords user data can name.
fn advance(at: u8, sgprs: u32) -> Result<u8, ContainerError> {
    u32::from(at)
        .checked_add(sgprs)
        .and_then(|n| u8::try_from(n).ok())
        .ok_or(ContainerError::Malformed(
            "root parameters past 255 user-data dwords",
        ))
}

/// The ranges and root values a resource blob says its program reads.
///
/// # Errors
/// [`ContainerError`] when the blob does not parse.
pub fn resources(blob: &[u8]) -> Result<Vec<UsedResource>, ContainerError> {
    let data = Bytes::new(blob, "resource blob");
    let header = match data.u32(0)? {
        GRAPHICS_BLOB => 16,
        COMPUTE_BLOB => 24,
        found => {
            return Err(ContainerError::Version {
                what: "resource blob",
                found,
            });
        }
    };
    let records = data.rest(header)?;
    limit(
        "resource records",
        (records.len() / RECORD_BYTES) as u64,
        u64::from(MAX_ROOT_ENTRIES),
    )?;
    let mut out = Vec::new();
    for r in records.as_chunks::<RECORD_BYTES>().0 {
        let rec = Bytes::new(r, "resource record");
        match rec.u32(0)? {
            RECORD_USED => out.push(UsedResource {
                class: ResourceClass::from_raw(rec.u8(4)?),
                root: RootKind::from_raw(rec.u8(5)?.into()),
                table_offset_dwords: rec.u32(8)?,
                lower_bound: rec.u32(12)?,
                stride: rec.u32(16)?,
                dwords: rec.u8(20)?,
                user_data: rec.u8(21)?,
                slot: rec.u8(22)?,
            }),
            RECORD_DECLARED | RECORD_HASH => {}
            _ => {
                return Err(ContainerError::Malformed(
                    "a resource record of unknown kind",
                ));
            }
        }
    }
    Ok(out)
}

/// A program's code, its resource blob and its root signature, as a
/// description names them.
#[derive(Debug, Clone, Copy)]
pub struct Parts<'a> {
    /// The machine code (data may follow the program's end).
    pub code: &'a [u8],
    /// The resource blob.
    pub resources: &'a [u8],
    /// The serialized root signature.
    pub root: &'a [u8],
}

/// VGPRs a program of `wave` lanes allocates by its `RSRC1` (granules of
/// 8 for 32 lanes, 4 for 64), at most 256.
fn vgprs(rsrc1: u32, wave: WaveSize) -> u16 {
    let granule = match wave {
        WaveSize::Wave32 => 8,
        WaveSize::Wave64 => 4,
    };
    u16::try_from(((rsrc1 & 0x3F) + 1) * granule)
        .unwrap_or(256)
        .min(256)
}

fn program(
    stage: HwStage,
    wave: WaveSize,
    rsrc1: u32,
    parts: Parts<'_>,
    io: StageIo,
) -> Result<NativeProgram, ContainerError> {
    let first = match stage {
        HwStage::Cs => COMPUTE_USER_DATA,
        _ => GRAPHICS_USER_DATA,
    };
    Ok(NativeProgram {
        stage,
        wave,
        code: code_words(parts.code)?,
        vgprs: vgprs(rsrc1, wave),
        sgprs: None,
        lds_bytes: match &io {
            StageIo::Cs(c) => Some(c.lds_bytes()),
            _ => None,
        },
        user_data: root_layout(parts.root, first)?,
        resources: resources(parts.resources)?,
        io,
    })
}

/// The compute program of `state` (the 7-dword compute state blob) and
/// `parts`.
///
/// # Errors
/// [`RawError::Malformed`] when a blob does not parse.
pub fn compute(state: &[u8], parts: Parts<'_>) -> Result<NativeProgram, RawError> {
    let s = Bytes::new(state, "compute state");
    let (size, depth) = (s.u32(12)?, s.u32(16)?);
    let wave = if depth >> 20 & 1 != 0 {
        WaveSize::Wave32
    } else {
        WaveSize::Wave64
    };
    let io = StageIo::Cs(ComputeIo {
        rsrc2: s.u32(24)?,
        threads: [size & 0xFFFF, size >> 16, depth & 0xFFFF],
    });
    Ok(program(HwStage::Cs, wave, s.u32(20)?, parts, io)?)
}

/// The vertex program of a graphics pipeline whose registers are
/// `registers`. Its outputs are the parameters its code exports, each in
/// the row of its number ([`record`] lists them when it is translated).
///
/// # Errors
/// [`RawError::Malformed`] when a blob does not parse;
/// [`RawError::Unread`] for a mesh pipeline's registers.
pub fn vertex(registers: &Registers, parts: Parts<'_>) -> Result<NativeProgram, RawError> {
    let rsrc1 = registers.vs_rsrc1()?;
    let io = StageIo::Vs {
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    Ok(program(HwStage::Vs, WaveSize::Wave64, rsrc1, parts, io)?)
}

/// The mesh program of a mesh pipeline whose registers are `registers`.
/// Its outputs are the parameters its code exports, each in the row of
/// its number, as a vertex program's.
///
/// # Errors
/// [`RawError::Malformed`] when a blob does not parse;
/// [`RawError::Unread`] for a vertex pipeline's registers, or a group the
/// host does not run ([`UNREAD_MESH_GROUP`]).
pub fn mesh(registers: &Registers, parts: Parts<'_>) -> Result<NativeProgram, RawError> {
    let [rsrc1, rsrc2] = registers.mesh_rsrc()?;
    let group = registers.mesh_group()?;
    let outputs = |n: u32| (1..=MAX_MESH_OUTPUTS).contains(&n);
    if !outputs(group.vertices) || !outputs(group.primitives) || group.lanes() > MAX_MESH_LANES {
        return Err(RawError::Unread(UNREAD_MESH_GROUP));
    }
    let io = StageIo::Ms(MeshIo {
        outputs: Vec::new(),
        clip_cntl: registers.vs_out_cntl()?,
        threads: group.lanes(),
        max_vertices: group.vertices,
        max_primitives: group.primitives,
        topology: u8::try_from(group.topology).unwrap_or(u8::MAX),
    });
    let mut program = program(HwStage::Ms, WaveSize::Wave64, rsrc1, parts, io)?;
    program.lds_bytes = Some((rsrc2 >> 19 & 0xFF) * 512);
    Ok(program)
}

/// Whether `code` reads interpolation attribute `attr` (`v_interp_*`);
/// code that does not decode is taken to.
fn reads_attribute(code: &[u32], wave: WaveSize, attr: u8) -> bool {
    let Ok(program) = Program::decode(code, wave) else {
        return true;
    };
    program.instructions().iter().any(|i| {
        matches!(i.fields, Fields::Vintrp(v)
            if matches!(v.attr, Operand::Attr { index, .. } if index == attr))
    })
}

/// The pixel program of a graphics pipeline whose registers are
/// `registers`: input `k` reads the vertex or mesh parameter
/// `SPI_PS_INPUT_CNTL_k` names, which is its row. An input of no known
/// kind ([`SPECIAL_INPUT`]) is left out where the code does not read it.
///
/// # Errors
/// As [`vertex`]; [`RawError::Unread`] for a program that reads an input
/// of no known kind ([`UNREAD_PIXEL_INPUT`]).
pub fn pixel(registers: &Registers, parts: Parts<'_>) -> Result<NativeProgram, RawError> {
    let wave = if registers.ps_in_control()? >> 15 & 1 != 0 {
        WaveSize::Wave32
    } else {
        WaveSize::Wave64
    };
    let cntls = registers.ps_inputs()?;
    let special = |cntl: u32| cntl & SPECIAL_INPUT != 0;
    if cntls.iter().any(|&c| special(c)) {
        let code = code_words(parts.code)?;
        let read = (0u8..)
            .zip(&cntls)
            .any(|(attr, &c)| special(c) && reads_attribute(&code, wave, attr));
        if read {
            return Err(RawError::Unread(UNREAD_PIXEL_INPUT));
        }
    }
    let inputs = cntls
        .iter()
        .zip(0u8..)
        .filter(|&(&cntl, _)| !special(cntl))
        .map(|(&cntl, attr)| PsInput {
            usage: Usage::Generic,
            row: u8::try_from(cntl & 0x3F).unwrap_or(0),
            mask: 0xF,
            attr,
            flat: cntl >> 10 & 1 != 0,
            fp16: cntl >> 19 & 1 != 0,
            pack2: cntl >> 25 & 1 != 0,
            row2: u8::try_from(cntl & 0x3F).unwrap_or(0),
        })
        .collect();
    let io = StageIo::Ps {
        inputs,
        // One register says both which system values arrive and where.
        input_addr: registers.ps_input_ena()?,
        db_shader_control: registers.db_shader_control()?,
        patches: Vec::new(),
    };
    Ok(program(
        HwStage::Ps,
        wave,
        registers.ps_rsrc1()?,
        parts,
        io,
    )?)
}

#[cfg(test)]
mod tests;
