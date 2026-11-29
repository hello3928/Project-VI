//! The host pipeline of a mesh pipeline: a pipeline state stream
//! (`ID3D12Device2::CreatePipelineState`) of the mesh program, the
//! amplification program where the pipeline has one, the pixel program
//! where it has one, and the fixed-function state a graphics pipeline
//! takes (`crate::xbox::pipeline_state`), made the same way: blend, sample
//! mask, rasterizer, depth and stencil, render target and depth formats,
//! and the sample description. A mesh pipeline has no input layout, strip
//! cut value or topology type; the console's are not read.
//!
//! **What it relies on.** The device runs mesh shaders (`Caps::mesh_shaders`);
//! the builder refuses a mesh pipeline on one that does not
//! ([`NO_MESH_SHADERS`]) before translating anything.
//!
//! **Wave size.** Shader model 6.6 lets a mesh program choose none: the
//! translated program runs on whatever the host's waves are, which the
//! translator writes it for (`next/docs/shader-abi.md`, "Wave size").

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BLEND_DESC, D3D12_DEPTH_STENCIL_DESC, D3D12_PIPELINE_STATE_STREAM_DESC,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, D3D12_RASTERIZER_DESC, D3D12_RT_FORMAT_ARRAY,
    D3D12_SHADER_BYTECODE, ID3D12Device2, ID3D12PipelineState, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use crate::device::TextureFormats;
use crate::error::GpuError;
use crate::shader::{Stage, Translated};
use crate::xbox::pipeline_build::NotMade;
use crate::xbox::pipeline_state::{self, GraphicsState};

/// Why a mesh pipeline is not made on a host without mesh shaders.
pub(crate) const NO_MESH_SHADERS: &str = "the host device has no mesh shaders";

/// One subobject of a stream: its type, then its value at the value's own
/// alignment, the whole aligned to a pointer, as D3D12 reads a stream.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Subobject<T> {
    kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    value: T,
}

impl<T> Subobject<T> {
    const fn new(kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, value: T) -> Self {
        Self { kind, value }
    }
}

/// The stream of a host mesh pipeline. An amplification or pixel program
/// the pipeline does not have is empty bytecode, which D3D12 takes as
/// none.
#[repr(C)]
struct MeshStream {
    root: Subobject<*mut core::ffi::c_void>,
    amplification: Subobject<D3D12_SHADER_BYTECODE>,
    mesh: Subobject<D3D12_SHADER_BYTECODE>,
    pixel: Subobject<D3D12_SHADER_BYTECODE>,
    blend: Subobject<D3D12_BLEND_DESC>,
    sample_mask: Subobject<u32>,
    rasterizer: Subobject<D3D12_RASTERIZER_DESC>,
    depth: Subobject<D3D12_DEPTH_STENCIL_DESC>,
    targets: Subobject<D3D12_RT_FORMAT_ARRAY>,
    depth_format: Subobject<DXGI_FORMAT>,
    samples: Subobject<DXGI_SAMPLE_DESC>,
}

/// The stream of `state` and the programs `program` finds by stage,
/// bound with `root`, on a device whose textures can be `textures`; it
/// names `root` and the programs, which must outlive its use.
fn stream<'a>(
    textures: &TextureFormats,
    root: &ID3D12RootSignature,
    state: &GraphicsState,
    mesh: &Translated,
    program: &dyn Fn(Stage) -> Option<&'a Translated>,
) -> MeshStream {
    let shader = |kind, program| Subobject::new(kind, pipeline_state::bytecode(program));
    MeshStream {
        root: Subobject::new(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root.as_raw(),
        ),
        amplification: shader(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
            program(Stage::Amplification),
        ),
        mesh: shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, Some(mesh)),
        pixel: shader(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            program(Stage::Pixel),
        ),
        blend: Subobject::new(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
            pipeline_state::host_blend(state.blend, &state.targets, state.target_count),
        ),
        sample_mask: Subobject::new(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
            state.sample_mask,
        ),
        rasterizer: Subobject::new(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            state.rasterizer,
        ),
        depth: Subobject::new(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
            state.depth,
        ),
        targets: Subobject::new(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_RT_FORMAT_ARRAY {
                RTFormats: pipeline_state::host_targets(state, textures),
                NumRenderTargets: state.target_count,
            },
        ),
        depth_format: Subobject::new(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            pipeline_state::host_depth_format(state),
        ),
        samples: Subobject::new(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            pipeline_state::host_samples(state),
        ),
    }
}

/// The host mesh pipeline of `state` and the programs `program` finds by
/// stage, bound with `root`, on `device` (whose textures can be
/// `textures`).
///
/// # Errors
/// [`NotMade::Unbindable`] without a mesh program; [`NotMade::Host`] when
/// D3D12 refuses the stream.
pub(crate) fn make<'a>(
    device: &ID3D12Device2,
    textures: &TextureFormats,
    root: &ID3D12RootSignature,
    state: &GraphicsState,
    program: &dyn Fn(Stage) -> Option<&'a Translated>,
) -> Result<ID3D12PipelineState, NotMade> {
    let mesh = program(Stage::Mesh).ok_or(NotMade::Unbindable("no mesh program"))?;
    let mut stream = stream(textures, root, state, mesh, program);
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<MeshStream>(),
        pPipelineStateSubobjectStream: (&raw mut stream).cast(),
    };
    // SAFETY: a stream of whole subobjects laid out as D3D12 reads them,
    // whose root signature and programs (held by the caller and `stream`)
    // outlive the call; D3D12 takes its own reference to the root.
    let made = unsafe { device.CreatePipelineState::<ID3D12PipelineState>(&raw const desc) };
    made.map_err(|e| NotMade::Host(GpuError::call("CreatePipelineState(mesh)", &e)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subobjects_sit_where_d3d12_reads_them() {
        // A pointer's subobject holds it at +8, a word's at +4, and every
        // subobject starts on a pointer's alignment.
        assert_eq!(core::mem::offset_of!(Subobject<*mut u8>, value), 8);
        assert_eq!(core::mem::offset_of!(Subobject<u32>, value), 4);
        assert_eq!(size_of::<Subobject<u32>>(), 8);
        assert_eq!(
            core::mem::offset_of!(Subobject<D3D12_SHADER_BYTECODE>, value),
            8
        );
        assert_eq!(core::mem::offset_of!(MeshStream, amplification), 16);
        assert_eq!(core::mem::offset_of!(MeshStream, mesh), 40);
        assert!(core::mem::offset_of!(MeshStream, samples).is_multiple_of(8));
        assert!(size_of::<MeshStream>().is_multiple_of(8));
    }
}

#[cfg(test)]
#[path = "mesh_tests.rs"]
mod gpu_tests;
