//! The GPU detiling pass (`docs/architecture.md`, "The central decision"):
//! `vi-formats`' detiling program, compiled with DXC once per device,
//! and recorded per subresource on a title's list.
//!
//! The program reads the title's texture memory where it lies (a section
//! opened as a heap, `crate::section`) through a root SRV, and writes
//! linear rows through a root UAV into a buffer laid out as D3D12's
//! copyable footprints say; the caller then copies those rows into the
//! host texture. The CPU never touches the texture's bytes to detile them.
//!
//! The pass sets its own compute root signature and pipeline: a caller
//! recording it in the middle of binding a dispatch restores the compute
//! root signature ([`Detiler::record`] takes the one to restore). The
//! graphics root signature, root arguments and descriptor heaps are not
//! touched.

use vi_formats::detile::{DETILE_CONSTANTS, DETILE_HLSL, DetileConstants};
use vi_shader::dxc::{Dxc, Job};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12RootSignature,
};

use crate::error::{GpuError, Result};

/// The profile the program is compiled for.
const PROFILE: &str = "cs_6_0";

/// The program's root parameters: constants, source, destination.
const ROOT_CONSTANTS: u32 = 0;
const ROOT_SOURCE: u32 = 1;
const ROOT_DESTINATION: u32 = 2;
/// [`DETILE_CONSTANTS`], as D3D12 counts them.
const CONSTANT_COUNT: u32 = 44;
const _: () = assert!(CONSTANT_COUNT as usize == DETILE_CONSTANTS);

/// The compiled pass: its root signature and pipeline.
#[derive(Debug)]
pub struct Detiler {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

// SAFETY: free-threaded COM objects.
unsafe impl Send for Detiler {}
// SAFETY: as above.
unsafe impl Sync for Detiler {}

impl Detiler {
    /// Compiles the program and makes its pipeline on `device`.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] when DXC cannot be loaded or refuses the
    /// program; [`GpuError::Call`] when D3D12 refuses the root signature
    /// or the pipeline.
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        let unsupported = |_| GpuError::Unsupported {
            what: "compiler for the detiling program",
            value: 0,
        };
        let dxc = Dxc::shared().map_err(unsupported)?;
        let job = Job {
            source: DETILE_HLSL,
            entry: "main",
            profile: PROFILE,
            arguments: &[],
        };
        let compiled = dxc.compile(&job).map_err(unsupported)?;
        // SAFETY: the container holds the root signature the program
        // declares; the bytes outlive the call.
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &compiled.dxil) }
            .map_err(|e| GpuError::call("CreateRootSignature(detile)", &e))?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: core::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: compiled.dxil.as_ptr().cast(),
                BytecodeLength: compiled.dxil.len(),
            },
            ..Default::default()
        };
        // SAFETY: a description whose pointers outlive the call.
        let made =
            unsafe { device.CreateComputePipelineState::<ID3D12PipelineState>(&raw const desc) };
        drop(core::mem::ManuallyDrop::into_inner(desc.pRootSignature));
        let pipeline =
            made.map_err(|e| GpuError::call("CreateComputePipelineState(detile)", &e))?;
        tracing::debug!(
            ms = compiled.compile_time.as_millis(),
            "the detiling program is compiled"
        );
        Ok(Self { root, pipeline })
    }

    /// Records one subresource's detile on `list`: the surface at GPU
    /// address `source`, the rows into the buffer at `destination` (in
    /// the unordered-access state), as `constants` say. `restore` is the
    /// compute root signature to set again after, if any.
    pub fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        source: u64,
        destination: u64,
        constants: &DetileConstants,
        restore: Option<&ID3D12RootSignature>,
    ) {
        let words = constants.words();
        let [x, y, z] = constants.groups();
        // SAFETY: binds this pass's own live root signature on an open
        // list.
        unsafe { list.SetComputeRootSignature(&self.root) };
        // SAFETY: as above, its pipeline.
        unsafe { list.SetPipelineState(&self.pipeline) };
        // SAFETY: a local array of the constant count the root signature
        // declares, read during the call.
        unsafe {
            list.SetComputeRoot32BitConstants(
                ROOT_CONSTANTS,
                CONSTANT_COUNT,
                words.as_ptr().cast(),
                0,
            );
        };
        // SAFETY: a GPU address the caller vouches for, as the root SRV.
        unsafe { list.SetComputeRootShaderResourceView(ROOT_SOURCE, source) };
        // SAFETY: as above, the root UAV.
        unsafe { list.SetComputeRootUnorderedAccessView(ROOT_DESTINATION, destination) };
        // SAFETY: every root parameter the program reads is bound.
        unsafe { list.Dispatch(x, y, z) };
        if let Some(root) = restore {
            // SAFETY: a live root signature the caller had bound.
            unsafe { list.SetComputeRootSignature(root) };
        }
    }
}

#[cfg(test)]
#[path = "detile_tests.rs"]
mod tests;
