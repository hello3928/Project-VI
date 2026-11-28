//! Native GFX10 programs in a console `DXIL` part, and what they are.
//!
//! Layout as observed (index offsets relative to the part data):
//!
//! ```text
//! +0x18 "XDAT"  u32 entry count, u32, then per entry: u32 kind, u32 offset,
//!               u32 size
//! kind 0x0d     "XBCH" u32 version (3), u64 packed size, u64 unpacked size,
//!               zlib stream
//! unpacked      "FSSM" u32 version (0x101), u64 payload size, payload
//! payload +0x00 u64 graphics slot count (6)
//!         +0x08 u64 record offsets: LS HS ES GS VS PS (0x08..0x30), mesh
//!               0x48, compute 0x60; unused ones are 0xDEADBEEF_DEADBEEF
//! record  +0x00 u64 code offset, +0x08 u64 code size (payload-relative),
//!         +0x14 u32 flags: bit 5 wave32 (else wave64)
//!         +0x28 u64 root layout table, +0x30 u64 used-resource table
//!               (payload-relative), +0x38 u32 and +0x3c u32 their counts
//!         +0x4c u32 LDS bytes, +0x50 u32 bits 0-9 VGPRs, bits 20-27 SGPRs
//! layout  20 B: u32 root kind, u32 table offset (dwords), u32 user SGPRs,
//!               u32 base register, u8 first user-data dword, u8 root slot
//! used    20 B: u8 resource class, u8 root kind, u16, u32 table offset
//!               (dwords), u32 lower bound, u32 stride, u8 descriptor
//!               dwords, u8 first user-data dword, u8 root slot
//! ```
//!
//! Stage data follows each 0x54-byte record (`stage_data` for its layout).
//! Merged stages (LS, HS, ES, GS) keep theirs in a layout not read here.

use super::{Bytes, ContainerError, code_words, inflate, limit, stage_data};
use crate::isa::WaveSize;

/// The most XDAT entries a part may have.
pub const MAX_XDAT_ENTRIES: usize = 64;
/// The largest unpacked FSSM blob: 16 MiB.
pub const MAX_UNPACKED: u64 = 16 << 20;
/// The most root parameters or used resources of one program.
pub const MAX_ROOT_ENTRIES: u32 = 4096;
/// The most inputs or outputs in stage data.
pub const MAX_SEMANTICS: u32 = 32;

pub(super) const XDAT_OFFSET: usize = 0x18;
pub(super) const KIND_NATIVE: u32 = 0x0d;
pub(super) const XBCH_VERSION: u32 = 3;
pub(super) const XBCH_HEADER: u64 = 0x18;
pub(super) const FSSM_VERSION: u32 = 0x101;
pub(super) const FSSM_HEADER: usize = 0x10;
pub(super) const GRAPHICS_SLOT_COUNT: u64 = 6;
pub(super) const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
pub(super) const RECORD_SIZE: u64 = 0x54;
pub(super) const ENTRY_SIZE: usize = 20;
pub(super) const FLAG_WAVE32: u32 = 1 << 5;
/// Where each stage's record offset sits in the FSSM payload.
pub(super) const SLOTS: [(HwStage, usize); 8] = [
    (HwStage::Ls, 0x08),
    (HwStage::Hs, 0x10),
    (HwStage::Es, 0x18),
    (HwStage::Gs, 0x20),
    (HwStage::Vs, 0x28),
    (HwStage::Ps, 0x30),
    (HwStage::Ms, 0x48),
    (HwStage::Cs, 0x60),
];

/// The hardware stage a native program runs as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HwStage {
    /// Local (vertex before tessellation).
    Ls,
    /// Hull.
    Hs,
    /// Export (vertex before geometry).
    Es,
    /// Geometry.
    Gs,
    /// Vertex.
    Vs,
    /// Pixel.
    Ps,
    /// Mesh (one NGG stage).
    Ms,
    /// Compute.
    Cs,
}

impl HwStage {
    /// The SGPR holding user-data dword `index`: merged stages, and mesh
    /// programs, which run as one, have 8 system SGPRs first.
    #[must_use]
    pub fn user_sgpr(self, index: u8) -> u16 {
        match self {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Ms => {
                u16::from(index) + 8
            }
            HwStage::Vs | HwStage::Ps | HwStage::Cs => u16::from(index),
        }
    }
}

/// What a root parameter is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootKind {
    /// Root constants.
    Constants,
    /// A 64-bit buffer address.
    Descriptor,
    /// The 32-bit heap address of a descriptor table range.
    Table,
    /// A sampler the root signature fixes (its words are in the code).
    ImmediateSampler,
    /// The 32-bit address of the CBV/SRV/UAV heap (dynamic resources).
    ResourceHeap,
    /// The 32-bit address of the sampler heap.
    SamplerHeap,
    /// Another value.
    Other(u32),
}

impl RootKind {
    pub(crate) fn from_raw(raw: u32) -> Self {
        match raw {
            0 => RootKind::Constants,
            1 => RootKind::Descriptor,
            3 => RootKind::Table,
            4 => RootKind::ImmediateSampler,
            5 => RootKind::ResourceHeap,
            6 => RootKind::SamplerHeap,
            n => RootKind::Other(n),
        }
    }
}

/// One root parameter (or table range) and the user SGPRs holding it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootParam {
    /// What it is.
    pub kind: RootKind,
    /// The range's offset within its table, in dwords.
    pub table_offset_dwords: u32,
    /// User SGPRs it takes.
    pub sgprs: u32,
    /// Shader register of the first descriptor (`b`/`t`/`u`/`s` number).
    pub base_register: u32,
    /// First user-data dword ([`HwStage::user_sgpr`]).
    pub user_data: u8,
    /// The parameter's index in the root signature.
    pub slot: u8,
}

/// The class of a descriptor range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceClass {
    /// Shader resource view.
    Srv,
    /// Sampler.
    Sampler,
    /// Constant buffer view.
    Cbv,
    /// Unordered access view.
    Uav,
    /// Another value.
    Other(u8),
}

impl ResourceClass {
    pub(crate) fn from_raw(raw: u8) -> Self {
        match raw {
            0 => ResourceClass::Srv,
            1 => ResourceClass::Sampler,
            2 => ResourceClass::Cbv,
            3 => ResourceClass::Uav,
            n => ResourceClass::Other(n),
        }
    }
}

/// A descriptor range the program reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsedResource {
    /// Its class.
    pub class: ResourceClass,
    /// The root parameter kind it comes through.
    pub root: RootKind,
    /// The range's offset within its table, in dwords.
    pub table_offset_dwords: u32,
    /// Shader register of the first descriptor read.
    pub lower_bound: u32,
    /// Stride between descriptors, in bytes (0 if not given).
    pub stride: u32,
    /// Descriptor size in dwords (4 or 8).
    pub dwords: u8,
    /// First user-data dword.
    pub user_data: u8,
    /// Root parameter index.
    pub slot: u8,
}

/// What a semantic is, as the stage data names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    /// An arbitrary attribute.
    Generic,
    /// A clip distance.
    ClipDistance,
    /// Another value.
    Other(u8),
}

impl Usage {
    pub(crate) fn from_raw(raw: u8) -> Self {
        match raw {
            6 => Usage::Generic,
            7 => Usage::ClipDistance,
            n => Usage::Other(n),
        }
    }
}

/// A pixel shader input: what `v_interp` of attribute `attr` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsInput {
    /// What it is.
    pub usage: Usage,
    /// Register in the input signature.
    pub row: u8,
    /// Channels.
    pub mask: u8,
    /// The interpolation attribute.
    pub attr: u8,
    /// Not interpolated.
    pub flat: bool,
    /// 16-bit values.
    pub fp16: bool,
    /// Two 16-bit values per dword; `row2` is the second's register.
    pub pack2: bool,
    /// The second register of a packed pair.
    pub row2: u8,
}

/// A vertex attribute the fetch code loads: channel k into VGPR `vgpr + k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsInput {
    /// What it is.
    pub usage: Usage,
    /// Register in the input signature.
    pub row: u8,
    /// Channels.
    pub mask: u8,
    /// VGPR of channel 0.
    pub vgpr: u8,
}

/// What `exp param<param>` of a vertex or mesh program writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsOutput {
    /// What it is.
    pub usage: Usage,
    /// Register in the output signature (mesh, per-primitive: `PSG1`).
    pub row: u8,
    /// The export parameter; for mesh programs bit 7 marks per-primitive.
    pub param: u8,
    /// 16-bit values.
    pub fp16: bool,
    /// Two 16-bit values per dword.
    pub pack2: bool,
}

/// The export code of one render target for its full 32-bit format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPatch {
    /// The render target.
    pub mrt: u8,
    /// Where it goes in the code, in dwords.
    pub offset: u32,
    /// The code.
    pub code: Vec<u32>,
}

/// A compute program's dispatch settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeIo {
    /// `COMPUTE_PGM_RSRC2`: user SGPRs, system SGPRs and VGPRs, LDS size.
    pub rsrc2: u32,
    /// Thread-group size.
    pub threads: [u32; 3],
}

impl ComputeIo {
    /// User SGPRs before the system ones.
    #[must_use]
    pub fn user_sgprs(&self) -> u8 {
        u8::try_from(self.rsrc2 >> 1 & 0x1F).unwrap_or(0)
    }

    /// Thread id components in v0, v1, v2 (1 to 3).
    #[must_use]
    pub fn thread_id_vgprs(&self) -> u8 {
        u8::try_from(self.rsrc2 >> 11 & 3).unwrap_or(0) + 1
    }

    /// LDS bytes per thread group (512-byte granules).
    #[must_use]
    pub fn lds_bytes(&self) -> u32 {
        (self.rsrc2 >> 15 & 0x1FF) * 512
    }
}

/// A mesh program's outputs and limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshIo {
    /// `exp param<n>` targets.
    pub outputs: Vec<VsOutput>,
    /// `PA_CL_VS_OUT_CNTL`: which clip and cull distances `pos1+` carry.
    pub clip_cntl: u32,
    /// Thread-group size in lanes.
    pub threads: u32,
    /// Most vertices.
    pub max_vertices: u32,
    /// Most primitives.
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// Inputs and outputs, for the stages whose stage data is read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum StageIo {
    /// Not read (merged stages).
    #[default]
    None,
    /// A vertex program.
    Vs {
        /// Fetched attributes.
        inputs: Vec<VsInput>,
        /// Exported parameters.
        outputs: Vec<VsOutput>,
    },
    /// A pixel program.
    Ps {
        /// Interpolated inputs.
        inputs: Vec<PsInput>,
        /// `SPI_PS_INPUT_ADDR`: which system values arrive in VGPRs.
        input_addr: u32,
        /// `DB_SHADER_CONTROL`: depth export, kill.
        db_shader_control: u32,
        /// Export code per render target for full 32-bit formats.
        patches: Vec<ExportPatch>,
    },
    /// A compute program.
    Cs(ComputeIo),
    /// A mesh program.
    Ms(MeshIo),
}

/// A native program and what the container says about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProgram {
    /// The hardware stage.
    pub stage: HwStage,
    /// Lanes per wave.
    pub wave: WaveSize,
    /// The machine code, as stored (data may follow the program's end).
    pub code: Vec<u32>,
    /// VGPRs the program uses (v0 up to this).
    pub vgprs: u16,
    /// SGPRs the program uses, where the record says.
    pub sgprs: Option<u16>,
    /// LDS bytes, where the record says.
    pub lds_bytes: Option<u32>,
    /// Where the root signature's parameters arrive (user SGPRs).
    pub user_data: Vec<RootParam>,
    /// The descriptor ranges the program reads.
    pub resources: Vec<UsedResource>,
    /// Inputs and outputs.
    pub io: StageIo,
}

impl NativeProgram {
    /// The code with each render target's export patched for its full
    /// 32-bit format, as the console does at pipeline creation for that
    /// format. Patches were checked to lie inside the code.
    #[must_use]
    pub fn patched_code(&self) -> Vec<u32> {
        let mut code = self.code.clone();
        if let StageIo::Ps { patches, .. } = &self.io {
            for p in patches {
                let at = usize::try_from(p.offset).unwrap_or(usize::MAX);
                if let Some(dst) = code.get_mut(at..at.saturating_add(p.code.len())) {
                    dst.copy_from_slice(&p.code);
                }
            }
        }
        code
    }
}

/// The native programs of a `DXIL` part; none for the PC layout.
pub(crate) fn programs(part: &[u8]) -> Result<Vec<NativeProgram>, ContainerError> {
    let data = Bytes::new(part, "DXIL part");
    if part.get(XDAT_OFFSET..XDAT_OFFSET + 4) != Some(b"XDAT") {
        return Ok(Vec::new());
    }
    let count = data.u32(XDAT_OFFSET + 4)?;
    limit("XDAT entries", u64::from(count), MAX_XDAT_ENTRIES as u64)?;
    let mut out = Vec::new();
    for i in 0..usize::try_from(count).unwrap_or(0) {
        let at = XDAT_OFFSET + 12 + 12 * i;
        if data.u32(at)? != KIND_NATIVE {
            continue;
        }
        let blob = data.slice(data.u32(at + 4)?.into(), data.u32(at + 8)?.into())?;
        out.extend(fssm_programs(&unpack(blob)?)?);
    }
    Ok(out)
}

fn unpack(blob: &[u8]) -> Result<Vec<u8>, ContainerError> {
    let data = Bytes::new(blob, "XBCH blob");
    if !blob.starts_with(b"XBCH") {
        return Err(ContainerError::Malformed(
            "a native blob without XBCH magic",
        ));
    }
    let version = data.u32(4)?;
    if version != XBCH_VERSION {
        return Err(ContainerError::Version {
            what: "XBCH",
            found: version,
        });
    }
    let (packed, unpacked) = (data.u64(8)?, data.u64(16)?);
    limit("unpacked native bytes", unpacked, MAX_UNPACKED)?;
    let stream = data.slice(XBCH_HEADER, packed)?;
    let size = usize::try_from(unpacked).map_err(|_| ContainerError::Malformed("XBCH size"))?;
    let out = inflate::zlib(stream, size)?;
    if out.len() != size {
        return Err(ContainerError::Malformed(
            "XBCH stream does not inflate to its stated size",
        ));
    }
    Ok(out)
}

fn fssm_programs(fssm: &[u8]) -> Result<Vec<NativeProgram>, ContainerError> {
    let head = Bytes::new(fssm, "FSSM header");
    if !fssm.starts_with(b"FSSM") {
        return Err(ContainerError::Malformed(
            "a native blob without FSSM magic",
        ));
    }
    let version = head.u32(4)?;
    if version != FSSM_VERSION {
        return Err(ContainerError::Version {
            what: "FSSM",
            found: version,
        });
    }
    let payload = Bytes::new(head.rest(FSSM_HEADER)?, "FSSM payload");
    if head.u64(8)? != payload.len() as u64 {
        return Err(ContainerError::Malformed("the FSSM payload size disagrees"));
    }
    if payload.u64(0)? != GRAPHICS_SLOT_COUNT {
        return Err(ContainerError::Malformed("an unexpected FSSM slot count"));
    }
    let mut out = Vec::new();
    for (stage, at) in SLOTS {
        let start = payload.u64(at)?;
        if start != ABSENT {
            out.push(record(payload, stage, start)?);
        }
    }
    Ok(out)
}

/// The program whose record is at `start` of the payload.
fn record(payload: Bytes<'_>, stage: HwStage, start: u64) -> Result<NativeProgram, ContainerError> {
    let rec = Bytes::new(payload.slice(start, RECORD_SIZE)?, "FSSM record");
    let code = payload.slice(rec.u64(0)?, rec.u64(8)?)?;
    let regs = rec.u32(0x50)?;
    let vgprs = u16::try_from(regs & 0x3FF).unwrap_or(u16::MAX);
    limit("VGPRs", u64::from(vgprs), 256)?;
    let table = |at: usize, count_at: usize| -> Result<&[u8], ContainerError> {
        let count = rec.u32(count_at)?;
        limit(
            "root entries",
            u64::from(count),
            u64::from(MAX_ROOT_ENTRIES),
        )?;
        if count == 0 {
            return Ok(&[]);
        }
        payload.slice(rec.u64(at)?, ENTRY_SIZE as u64 * u64::from(count))
    };
    let user_data = table(0x28, 0x38)?
        .as_chunks::<ENTRY_SIZE>()
        .0
        .iter()
        .map(root_param)
        .collect();
    let resources = table(0x30, 0x3C)?
        .as_chunks::<ENTRY_SIZE>()
        .0
        .iter()
        .map(used_resource)
        .collect();
    // The record is in bounds, so its end is too.
    let stage_data = Bytes::new(
        payload.rest(usize::try_from(start + RECORD_SIZE).unwrap_or(usize::MAX))?,
        "stage data",
    );
    let io = stage_io(stage, stage_data, code.len())?;
    Ok(NativeProgram {
        stage,
        wave: if rec.u32(0x14)? & FLAG_WAVE32 != 0 {
            WaveSize::Wave32
        } else {
            WaveSize::Wave64
        },
        code: code_words(code)?,
        vgprs,
        sgprs: Some(u16::try_from(regs >> 20 & 0xFF).unwrap_or(0)),
        lds_bytes: Some(rec.u32(0x4C)?),
        user_data,
        resources,
        io,
    })
}

fn le32(e: &[u8; ENTRY_SIZE], at: usize) -> u32 {
    u32::from_le_bytes([e[at], e[at + 1], e[at + 2], e[at + 3]])
}

fn root_param(e: &[u8; ENTRY_SIZE]) -> RootParam {
    RootParam {
        kind: RootKind::from_raw(le32(e, 0)),
        table_offset_dwords: le32(e, 4),
        sgprs: le32(e, 8),
        base_register: le32(e, 12),
        user_data: e[16],
        slot: e[17],
    }
}

fn used_resource(e: &[u8; ENTRY_SIZE]) -> UsedResource {
    UsedResource {
        class: ResourceClass::from_raw(e[0]),
        root: RootKind::from_raw(e[1].into()),
        table_offset_dwords: le32(e, 4),
        lower_bound: le32(e, 8),
        stride: le32(e, 12),
        dwords: e[16],
        user_data: e[17],
        slot: e[18],
    }
}

fn stage_io(stage: HwStage, data: Bytes<'_>, code_bytes: usize) -> Result<StageIo, ContainerError> {
    Ok(match stage {
        HwStage::Ps => stage_data::ps(data, code_bytes)?,
        HwStage::Vs => stage_data::vs(data)?,
        HwStage::Cs => stage_data::cs(data)?,
        HwStage::Ms => stage_data::ms(data)?,
        HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs => StageIo::None,
    })
}
