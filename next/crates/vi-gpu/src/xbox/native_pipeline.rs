//! The device methods that make pipelines of raw programs: GFX10 machine
//! code with the console's register and resource blobs, not shader
//! containers (`vi_shader::container::raw`).
//!
//! **The console's contract.** Both take `(desc, iid, out)` like PC's
//! pipeline methods, and hand out an `ID3D12PipelineState`. A description
//! is the root signature followed by (pointer, size) pairs:
//!
//! - slot 0x218, compute ([`ComputeDescX`], 0x48 bytes): the state blob
//!   (28 bytes), a layout blob (20 bytes), then the program's code and
//!   resource blob;
//! - slot 0x1c8, graphics ([`GraphicsDescX`]): the state blob, the layout
//!   blob, then a code and resource blob pair per stage: pixel, vertex,
//!   mesh. A pipeline has a vertex and a pixel program, a vertex program
//!   alone, a mesh and a pixel program, or a mesh program alone.
//!
//! Grand Theft Auto VI makes about 25,000 graphics and 2,700 compute
//! pipelines this way at boot, from its own pipeline cache (the blobs of
//! many pipelines lie side by side), and draws none of them on its first
//! menu screen.
//!
//! **What we do.** Each program becomes a record of what translating it
//! takes (`raw::Record`), which the pipeline keeps as other pipelines keep
//! their containers, so pipelines with the same program share its
//! translation; a graphics pipeline's registers become its fixed-function
//! state (`crate::xbox::native_state`). The host pipeline is then made as
//! for any other ([`pipeline::hand_out`]): at its first draw, on the
//! builder's threads, a mesh pipeline as a pipeline state stream
//! (`crate::xbox::pipeline_mesh`). A program the intake does not take
//! (`raw::UNREAD`) is a record of why, so its pipeline is made and its
//! draws are skipped and counted, as for a container the translator
//! refuses (`crate::xbox::native_census`). The first pipeline with a
//! vertex program makes the memory draws write vertex buffer tables in
//! (`crate::xbox::vertex_tables`), here, where no lock is held.
//!
//! **Unknown.** Whether the graphics description has stage pairs past the
//! third: none of the title's had a fourth, and it is not read.

use std::time::Instant;
use vi_shader::container::raw::{
    self, Layout, Parts, RawError, RawProgram, Record, Registers, StateKind, UNREAD_MALFORMED,
    record::component_type,
};

use vi_shader::container::HwStage;
use windows::core::GUID;

use crate::shader::Stage;
use crate::xbox::native_census::{self, Intake};
use crate::xbox::native_state;
use crate::xbox::object::{E_INVALIDARG, E_UNEXPECTED, Hresult, S_OK, This, guard};
use crate::xbox::pipeline::{self, MAX_SHADER_BYTES};
use crate::xbox::pipeline_state::GraphicsState;

/// A blob as a description names it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blob {
    data: *const u8,
    size: usize,
}

impl Blob {
    /// A blob naming `bytes`, as a title passes it.
    #[cfg(test)]
    pub(crate) fn of(bytes: &[u8]) -> Self {
        Self {
            data: bytes.as_ptr(),
            size: bytes.len(),
        }
    }

    /// No blob.
    #[cfg(test)]
    pub(crate) const NONE: Blob = Blob {
        data: core::ptr::null(),
        size: 0,
    };

    /// The bytes it names, if any (at most [`MAX_SHADER_BYTES`]).
    fn bytes<'a>(self) -> Option<&'a [u8]> {
        if self.data.is_null() || self.size == 0 || self.size > MAX_SHADER_BYTES {
            return None;
        }
        // SAFETY: the title passes `size` bytes.
        Some(unsafe { core::slice::from_raw_parts(self.data, self.size) })
    }
}

/// A program's code and resource blob.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProgramBlobs {
    pub(crate) code: Blob,
    pub(crate) resources: Blob,
}

/// A raw compute description (slot 0x218).
#[repr(C)]
pub(crate) struct ComputeDescX {
    pub(crate) root: This,
    pub(crate) state: Blob,
    pub(crate) layout: Blob,
    pub(crate) program: ProgramBlobs,
}

const _: () = assert!(size_of::<ComputeDescX>() == 0x48);

/// A raw graphics description (slot 0x1c8): its stages in the order
/// pixel, vertex, mesh.
#[repr(C)]
pub(crate) struct GraphicsDescX {
    pub(crate) root: This,
    pub(crate) state: Blob,
    pub(crate) layout: Blob,
    pub(crate) stages: [ProgramBlobs; 3],
}

/// The stages of [`GraphicsDescX::stages`], in its order.
const GRAPHICS_STAGES: [Stage; 3] = [Stage::Pixel, Stage::Vertex, Stage::Mesh];

/// The bytes of `record`, or of a record saying it does not encode.
fn bytes_of(record: &Record, stage: HwStage) -> Vec<u8> {
    record.encode().unwrap_or_else(|_| {
        Record::Unread {
            stage,
            reason: UNREAD_MALFORMED,
        }
        .encode()
        // Every stage with a reason of the list encodes.
        .unwrap_or_default()
    })
}

/// The record of `taken`, a program of `stage` (`hw` on the console), and
/// its count.
fn record_of(stage: Stage, hw: HwStage, taken: Result<RawProgram, RawError>) -> Vec<u8> {
    let record = match taken {
        Ok(program) => Record::Program(program),
        Err(RawError::Unread(reason)) => Record::Unread { stage: hw, reason },
        Err(RawError::Malformed(error)) => {
            tracing::debug!(%error, ?stage, "a raw program's blobs do not parse");
            Record::Unread {
                stage: hw,
                reason: UNREAD_MALFORMED,
            }
        }
    };
    let intake = match record {
        Record::Program(_) => Intake::Taken,
        Record::Unread { .. } => Intake::Unread,
    };
    native_census::note_program(stage, intake);
    bytes_of(&record, hw)
}

/// The serialized root signature of the root signature object `root`.
fn root_of<'a>(root: This) -> Option<&'a [u8]> {
    if root.is_null() {
        return None;
    }
    // SAFETY: the title passes one of its live root signatures, which it
    // holds while it makes the pipeline.
    Some(unsafe { pipeline::root_blob(root) })
}

/// `CreateComputePipelineStateX` of raw code (slot 0x218): `(desc, iid,
/// out)`.
pub(crate) extern "system" fn create_compute(
    device: This,
    desc: *const ComputeDescX,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    let start = Instant::now();
    let hr = guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        let (Some(root), Some(state), Some(code), Some(resources)) = (
            root_of(desc.root),
            desc.state.bytes(),
            desc.program.code.bytes(),
            desc.program.resources.bytes(),
        ) else {
            native_census::note_refused();
            return E_INVALIDARG;
        };
        let parts = Parts {
            code,
            resources,
            root,
        };
        let taken = raw::compute(state, parts).map(|program| RawProgram {
            program,
            targets: [0; 8],
        });
        let record = record_of(Stage::Compute, HwStage::Cs, taken);
        made(device, &[(Stage::Compute, &record)], None, iid, out)
    });
    native_census::note_time(start.elapsed());
    hr
}

/// Hands out the pipeline and counts it.
fn made(
    device: This,
    stages: &[(Stage, &[u8])],
    state: Option<GraphicsState>,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    let compute = state.is_none();
    let hr = pipeline::hand_out(device, stages, state, iid, out);
    if hr != S_OK {
        return hr;
    }
    // SAFETY: on success the title's `out` holds the pipeline just made.
    if let Some(&made) = unsafe { out.as_ref() } {
        // SAFETY: a live pipeline of ours.
        native_census::note_pipeline(unsafe { pipeline::build_of(made) }, compute);
    }
    hr
}

/// The record of the graphics program of `stage` in `blobs`.
fn graphics_record(
    stage: Stage,
    blobs: ProgramBlobs,
    registers: &Registers<'_>,
    layout: &Layout,
    root: &[u8],
) -> Option<Vec<u8>> {
    let code = blobs.code.bytes()?;
    let resources = blobs.resources.bytes().unwrap_or_default();
    let parts = Parts {
        code,
        resources,
        root,
    };
    let targets = layout.targets.map(component_type);
    let program = |p| RawProgram {
        program: p,
        targets,
    };
    Some(match stage {
        Stage::Pixel => record_of(
            stage,
            HwStage::Ps,
            raw::pixel(registers, parts).map(program),
        ),
        Stage::Vertex => record_of(
            stage,
            HwStage::Vs,
            raw::vertex(registers, parts).map(program),
        ),
        _ => record_of(stage, HwStage::Ms, raw::mesh(registers, parts).map(program)),
    })
}

/// `CreateGraphicsPipelineStateX` of raw code (slot 0x1c8): `(desc, iid,
/// out)`.
pub(crate) extern "system" fn create_graphics(
    device: This,
    desc: *const GraphicsDescX,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    let start = Instant::now();
    let hr = guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        let parsed = (|| {
            let root = root_of(desc.root)?;
            let registers = Registers::parse(desc.state.bytes()?).ok()?;
            let layout = Layout::parse(desc.layout.bytes()?).ok()?;
            let state = native_state::graphics_state(&registers, &layout).ok()?;
            Some((root, registers, layout, state))
        })();
        let Some((root, registers, layout, state)) = parsed else {
            native_census::note_refused();
            return E_INVALIDARG;
        };
        // Vertex or mesh first, as other pipelines name their stages.
        let mut records: Vec<(Stage, Vec<u8>)> = GRAPHICS_STAGES
            .iter()
            .zip(desc.stages)
            .filter_map(|(&stage, blobs)| {
                Some((
                    stage,
                    graphics_record(stage, blobs, &registers, &layout, root)?,
                ))
            })
            .collect();
        records.sort_by_key(|(stage, _)| *stage == Stage::Pixel);
        if has(&records, Stage::Vertex) {
            // SAFETY: the title calls the device's methods on the device.
            unsafe { crate::xbox::device::gpu_of(device) }.make_vertex_tables();
        }
        if records.is_empty() || (registers.kind() == StateKind::Mesh) != has(&records, Stage::Mesh)
        {
            native_census::note_refused();
            return E_INVALIDARG;
        }
        let stages: Vec<(Stage, &[u8])> = records.iter().map(|(s, r)| (*s, r.as_slice())).collect();
        made(device, &stages, Some(state), iid, out)
    });
    native_census::note_time(start.elapsed());
    hr
}

fn has(records: &[(Stage, Vec<u8>)], stage: Stage) -> bool {
    records.iter().any(|(s, _)| *s == stage)
}

#[cfg(test)]
#[path = "native_pipeline_tests.rs"]
mod tests;
