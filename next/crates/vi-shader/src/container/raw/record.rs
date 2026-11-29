//! The record of one raw program, as the GPU side hands it to the
//! translator in place of a shader container: our own format, made from
//! the title's blobs when the pipeline is made ([`Record::encode`]) and
//! read on the translator's thread ([`Record::decode`]).
//!
//! It holds what translating the program needs and nothing else, so
//! pipelines whose programs agree share one record (and one
//! translation) whatever their other state. All values are u32,
//! little-endian:
//!
//! ```text
//! "PVIR" version stage wave vgprs lds(or u32::MAX)
//! io: 0 vertex | 1 pixel: input_addr db_shader_control count,
//!     then per input row attr flags | 2 compute: rsrc2 x y z
//!     | 3 mesh: clip_cntl lanes vertices primitives topology
//! 8 target component types (bytes, 0 none) as 2 dwords
//! user-data count, then per parameter kind table_offset sgprs register
//!     user_data slot
//! resource count, then per range class root table_offset lower_bound
//!     stride dwords user_data slot
//! code dword count, code
//! ```
//!
//! A program the intake could not take is a record of its stage and the
//! reason ([`Record::Unread`]), so its pipeline is made and its draws are
//! skipped with that reason, as for a container the translator refuses.
//!
//! A vertex or mesh program's outputs are not in the record: they are the
//! parameters its code exports, each in the row of its number, listed
//! when the record is read.

use super::super::native::{
    ComputeIo, HwStage, MeshIo, NativeProgram, PsInput, ResourceClass, RootKind, RootParam,
    StageIo, Usage, UsedResource, VsOutput,
};
use super::super::{ContainerError, SignatureElement, limit};
use super::{RawError, UNREAD};
use crate::isa::{Fields, MAX_CODE_BYTES, Program, WaveSize};

/// The first bytes of every record.
pub const MAGIC: [u8; 4] = *b"PVIR";
/// The record format's version.
pub const VERSION: u32 = 1;
/// The most user-data, range or input entries a record holds.
pub const MAX_ENTRIES: u32 = 4096;
/// `SV_Target`'s system value.
const SV_TARGET: u32 = 64;

/// A raw program and its render targets' component types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawProgram {
    /// The program.
    pub program: NativeProgram,
    /// Per render target: 1 unsigned, 2 signed, 3 float, 0 none (pixel
    /// programs).
    pub targets: [u8; 8],
}

impl RawProgram {
    /// The output signature a pixel program's exports are typed by: one
    /// `SV_Target` row per render target.
    #[must_use]
    pub fn outputs(&self) -> Vec<SignatureElement> {
        (0u32..)
            .zip(self.targets)
            .filter(|&(_, t)| t != 0)
            .map(|(k, t)| SignatureElement {
                name: "SV_Target".into(),
                index: k,
                system_value: SV_TARGET,
                component_type: u32::from(t),
                register: k,
                mask: 0xF,
                rw_mask: 0xF,
                stream: 0,
                min_precision: 0,
            })
            .collect()
    }
}

/// What a record holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Record {
    /// A program.
    Program(RawProgram),
    /// A program of `stage` the intake did not take, and why.
    Unread {
        /// Its stage.
        stage: HwStage,
        /// Why.
        reason: &'static str,
    },
}

/// The component type a render target of DXGI format `format` exports:
/// 1 for the unsigned integer formats, 2 for the signed, else 3 (float);
/// 0 for none.
#[must_use]
pub fn component_type(format: u8) -> u8 {
    match format {
        0 => 0,
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 52 | 57 | 62 => 1,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 54 | 59 | 64 => 2,
        _ => 3,
    }
}

fn stage_number(stage: HwStage) -> u32 {
    stage as u32
}

fn stage_of(n: u32) -> Result<HwStage, ContainerError> {
    const STAGES: [HwStage; 8] = [
        HwStage::Ls,
        HwStage::Hs,
        HwStage::Es,
        HwStage::Gs,
        HwStage::Vs,
        HwStage::Ps,
        HwStage::Ms,
        HwStage::Cs,
    ];
    STAGES
        .get(usize::try_from(n).unwrap_or(usize::MAX))
        .copied()
        .ok_or(ContainerError::Malformed("a record of an unknown stage"))
}

fn kind_number(kind: RootKind) -> u32 {
    match kind {
        RootKind::Constants => 0,
        RootKind::Descriptor => 1,
        RootKind::Table => 3,
        RootKind::ImmediateSampler => 4,
        RootKind::ResourceHeap => 5,
        RootKind::SamplerHeap => 6,
        RootKind::Other(n) => n,
    }
}

fn class_number(class: ResourceClass) -> u32 {
    match class {
        ResourceClass::Srv => 0,
        ResourceClass::Sampler => 1,
        ResourceClass::Cbv => 2,
        ResourceClass::Uav => 3,
        ResourceClass::Other(n) => n.into(),
    }
}

impl Record {
    /// Whether `bytes` are a record rather than a shader container.
    #[must_use]
    pub fn is_record(bytes: &[u8]) -> bool {
        bytes.starts_with(&MAGIC)
    }

    /// The record's bytes.
    ///
    /// # Errors
    /// [`ContainerError::Malformed`] for a program of a stage or with
    /// inputs and outputs a record does not hold.
    pub fn encode(&self) -> Result<Vec<u8>, ContainerError> {
        let mut w = Writer(MAGIC.to_vec());
        w.put(VERSION);
        match self {
            Record::Unread { stage, reason } => {
                let n =
                    UNREAD
                        .iter()
                        .position(|r| r == reason)
                        .ok_or(ContainerError::Malformed(
                            "a reason a record does not carry",
                        ))?;
                w.put(stage_number(*stage));
                w.put(u32::MAX);
                w.put(u32::try_from(n).unwrap_or(0));
            }
            Record::Program(raw) => encode_program(&mut w, raw)?,
        }
        Ok(w.0)
    }

    /// The record in `bytes`.
    ///
    /// # Errors
    /// [`ContainerError`] for bytes that are not a whole record.
    pub fn decode(bytes: &[u8]) -> Result<Record, ContainerError> {
        let mut r = Reader { bytes, at: 0 };
        if !Record::is_record(bytes) {
            return Err(ContainerError::Malformed("not a raw program record"));
        }
        r.at = MAGIC.len();
        let version = r.get()?;
        if version != VERSION {
            return Err(ContainerError::Version {
                what: "raw program record",
                found: version,
            });
        }
        let stage = stage_of(r.get()?)?;
        let wave = r.get()?;
        if wave == u32::MAX {
            let reason = UNREAD
                .get(usize::try_from(r.get()?).unwrap_or(usize::MAX))
                .ok_or(ContainerError::Malformed("a record of an unknown reason"))?;
            return Ok(Record::Unread { stage, reason });
        }
        decode_program(&mut r, stage, wave).map(Record::Program)
    }

    /// The program the record holds.
    ///
    /// # Errors
    /// [`RawError::Unread`] for a program the intake did not take.
    pub fn into_program(self) -> Result<RawProgram, RawError> {
        match self {
            Record::Program(p) => Ok(p),
            Record::Unread { reason, .. } => Err(RawError::Unread(reason)),
        }
    }
}

struct Writer(Vec<u8>);

impl Writer {
    fn put(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn count(&mut self, n: usize) -> Result<(), ContainerError> {
        let n = u32::try_from(n).map_err(|_| ContainerError::Malformed("a count past u32"))?;
        limit("record entries", u64::from(n), u64::from(MAX_ENTRIES))?;
        self.put(n);
        Ok(())
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn get(&mut self) -> Result<u32, ContainerError> {
        let word = self
            .bytes
            .get(self.at..self.at + 4)
            .ok_or(ContainerError::Truncated("raw program record"))?;
        self.at += 4;
        Ok(u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
    }

    fn byte(&mut self) -> Result<u8, ContainerError> {
        u8::try_from(self.get()?).map_err(|_| ContainerError::Malformed("a record byte past 255"))
    }

    fn count(&mut self, max: u32) -> Result<usize, ContainerError> {
        let n = self.get()?;
        limit("record entries", u64::from(n), u64::from(max))?;
        Ok(usize::try_from(n).unwrap_or(0))
    }
}

fn encode_program(w: &mut Writer, raw: &RawProgram) -> Result<(), ContainerError> {
    let p = &raw.program;
    w.put(stage_number(p.stage));
    w.put(match p.wave {
        WaveSize::Wave32 => 32,
        WaveSize::Wave64 => 64,
    });
    w.put(p.vgprs.into());
    w.put(p.lds_bytes.unwrap_or(u32::MAX));
    encode_io(w, &p.io)?;
    for half in raw.targets.as_chunks::<4>().0 {
        w.put(u32::from_le_bytes(*half));
    }
    w.count(p.user_data.len())?;
    for u in &p.user_data {
        for v in [
            kind_number(u.kind),
            u.table_offset_dwords,
            u.sgprs,
            u.base_register,
            u.user_data.into(),
            u.slot.into(),
        ] {
            w.put(v);
        }
    }
    w.count(p.resources.len())?;
    for u in &p.resources {
        for v in [
            class_number(u.class),
            kind_number(u.root),
            u.table_offset_dwords,
            u.lower_bound,
            u.stride,
            u.dwords.into(),
            u.user_data.into(),
            u.slot.into(),
        ] {
            w.put(v);
        }
    }
    limit(
        "record code bytes",
        (p.code.len() * 4) as u64,
        MAX_CODE_BYTES as u64,
    )?;
    w.put(u32::try_from(p.code.len()).unwrap_or(0));
    for &word in &p.code {
        w.put(word);
    }
    Ok(())
}

fn encode_io(w: &mut Writer, io: &StageIo) -> Result<(), ContainerError> {
    match io {
        StageIo::Vs { inputs, .. } if inputs.is_empty() => w.put(0),
        StageIo::Ps {
            inputs,
            input_addr,
            db_shader_control,
            patches,
        } if patches.is_empty() => {
            w.put(1);
            w.put(*input_addr);
            w.put(*db_shader_control);
            w.count(inputs.len())?;
            for i in inputs {
                w.put(i.row.into());
                w.put(i.attr.into());
                w.put(u32::from(i.flat) | u32::from(i.fp16) << 1 | u32::from(i.pack2) << 2);
            }
        }
        StageIo::Cs(c) => {
            w.put(2);
            w.put(c.rsrc2);
            for t in c.threads {
                w.put(t);
            }
        }
        StageIo::Ms(m) if m.outputs.is_empty() => {
            w.put(3);
            for v in [m.clip_cntl, m.threads, m.max_vertices, m.max_primitives] {
                w.put(v);
            }
            w.put(m.topology.into());
        }
        _ => return Err(ContainerError::Malformed("inputs a record does not hold")),
    }
    Ok(())
}

fn decode_program(
    r: &mut Reader<'_>,
    stage: HwStage,
    wave: u32,
) -> Result<RawProgram, ContainerError> {
    let wave = match wave {
        32 => WaveSize::Wave32,
        64 => WaveSize::Wave64,
        _ => {
            return Err(ContainerError::Malformed(
                "a record of an unknown wave size",
            ));
        }
    };
    let vgprs = u16::try_from(r.get()?.min(256)).unwrap_or(256);
    let lds_bytes = Some(r.get()?).filter(|&l| l != u32::MAX);
    let mut io = decode_io(r)?;
    let mut targets = [0; 8];
    for half in targets.as_chunks_mut::<4>().0 {
        half.copy_from_slice(&r.get()?.to_le_bytes());
    }
    let user_data = (0..r.count(MAX_ENTRIES)?)
        .map(|_| {
            Ok(RootParam {
                kind: RootKind::from_raw(r.get()?),
                table_offset_dwords: r.get()?,
                sgprs: r.get()?,
                base_register: r.get()?,
                user_data: r.byte()?,
                slot: r.byte()?,
            })
        })
        .collect::<Result<_, ContainerError>>()?;
    let resources = (0..r.count(MAX_ENTRIES)?)
        .map(|_| {
            Ok(UsedResource {
                class: ResourceClass::from_raw(r.byte()?),
                root: RootKind::from_raw(r.get()?),
                table_offset_dwords: r.get()?,
                lower_bound: r.get()?,
                stride: r.get()?,
                dwords: r.byte()?,
                user_data: r.byte()?,
                slot: r.byte()?,
            })
        })
        .collect::<Result<_, ContainerError>>()?;
    let words = r.count(u32::try_from(MAX_CODE_BYTES / 4).unwrap_or(u32::MAX))?;
    let code = (0..words).map(|_| r.get()).collect::<Result<Vec<_>, _>>()?;
    list_outputs(&mut io, &code, wave);
    let program = NativeProgram {
        stage,
        wave,
        code,
        vgprs,
        sgprs: None,
        lds_bytes,
        user_data,
        resources,
        io,
    };
    Ok(RawProgram { program, targets })
}

fn decode_io(r: &mut Reader<'_>) -> Result<StageIo, ContainerError> {
    Ok(match r.get()? {
        0 => StageIo::Vs {
            inputs: Vec::new(),
            outputs: Vec::new(),
        },
        1 => {
            let (input_addr, db_shader_control) = (r.get()?, r.get()?);
            let inputs = (0..r.count(MAX_ENTRIES)?)
                .map(|_| {
                    let (row, attr, flags) = (r.byte()?, r.byte()?, r.get()?);
                    Ok(PsInput {
                        usage: Usage::Generic,
                        row,
                        mask: 0xF,
                        attr,
                        flat: flags & 1 != 0,
                        fp16: flags & 2 != 0,
                        pack2: flags & 4 != 0,
                        row2: row,
                    })
                })
                .collect::<Result<_, ContainerError>>()?;
            StageIo::Ps {
                inputs,
                input_addr,
                db_shader_control,
                patches: Vec::new(),
            }
        }
        2 => StageIo::Cs(ComputeIo {
            rsrc2: r.get()?,
            threads: [r.get()?, r.get()?, r.get()?],
        }),
        3 => StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: r.get()?,
            threads: r.get()?,
            max_vertices: r.get()?,
            max_primitives: r.get()?,
            topology: r.byte()?,
        }),
        _ => return Err(ContainerError::Malformed("a record of unknown inputs")),
    })
}

/// Fills in a vertex or mesh program's outputs: the parameters its `code`
/// exports.
fn list_outputs(io: &mut StageIo, code: &[u32], wave: WaveSize) {
    match io {
        StageIo::Vs { outputs, .. } => *outputs = exported_parameters(code, wave),
        StageIo::Ms(m) => m.outputs = exported_parameters(code, wave),
        _ => {}
    }
}

/// The parameters `code` exports (`exp param<n>`), each as its own row,
/// in ascending order. Code that does not decode exports none here; the
/// translator reports why.
fn exported_parameters(code: &[u32], wave: WaveSize) -> Vec<VsOutput> {
    let Ok(program) = Program::decode(code, wave) else {
        return Vec::new();
    };
    let mut params: Vec<u8> = program
        .instructions()
        .iter()
        .filter_map(|i| match i.fields {
            Fields::Exp(e) if (32..64).contains(&e.target) => Some(e.target - 32),
            _ => None,
        })
        .collect();
    params.sort_unstable();
    params.dedup();
    params
        .into_iter()
        .map(|param| VsOutput {
            usage: Usage::Generic,
            row: param,
            param,
            fp16: false,
            pack2: false,
        })
        .collect()
}
