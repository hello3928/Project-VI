//! Indirect mesh dispatches: the program of ours that keeps their group
//! counts within the host's limits.
//!
//! **Why.** A mesh dispatch of more groups than D3D12 takes (65,535 in a
//! dimension, 2^22 in all) is undefined, and an indirect one's counts are
//! the GPU's to read: the title's programs write them, and a program the
//! host does not run yet leaves whatever its buffer held. A direct one is
//! checked on the CPU (`crate::xbox::list_commands::mesh_groups_fit`).
//!
//! **What we do.** Before an indirect execution of mesh dispatches, a
//! compute program ([`SOURCE`]) reads each record the execution may read
//! (as many as the title's maximum, and as the buffer holds from the
//! arguments' offset) and zeroes one that does not fit, so the host skips
//! that dispatch; a record that fits is not written. The records are the
//! title's own memory (the arguments' home), so a zeroed one stays zeroed
//! for the title too; it was undefined on the console as well.
//!
//! The program sets its own compute root signature and pipeline; the
//! caller binds the list's own again before its next dispatch.

use vi_shader::dxc::{Dxc, Job};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12RootSignature,
};

use crate::error::{GpuError, Result};

/// The program: one thread a record, zeroing a record whose groups do
/// not fit.
pub(crate) const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0)"
cbuffer Records : register(b0) { uint count; uint stride; };
RWByteAddressBuffer records : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= count) return;
  uint at = id.x * stride;
  uint3 g = records.Load3(at);
  uint xy = g.x * g.y;
  bool dims = max(g.x, max(g.y, g.z)) <= 65535u;
  bool total = xy <= 4194304u && (g.z == 0u || xy <= 4194304u / g.z);
  if (!(dims && total)) records.Store3(at, uint3(0u, 0u, 0u));
}
"#;

/// Threads a group of the program.
const GROUP: u32 = 64;

/// The most records one pass checks: as many groups as a dispatch takes
/// in one dimension.
pub(crate) const MAX_RECORDS: u32 = 65_535 * GROUP;

/// The bytes of one mesh dispatch's arguments.
pub(crate) const RECORD_BYTES: u32 = 12;

/// The compiled program: its root signature and pipeline.
#[derive(Debug)]
pub(crate) struct MeshCounts {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

// SAFETY: free-threaded COM objects.
unsafe impl Send for MeshCounts {}
// SAFETY: as above.
unsafe impl Sync for MeshCounts {}

/// How many records a pass over `bytes` of buffer from the arguments'
/// offset checks for an execution of at most `max` records `stride`
/// apart: none for a stride that cannot hold a record.
pub(crate) fn records(max: u32, stride: u32, bytes: u64) -> u32 {
    if stride < RECORD_BYTES || !stride.is_multiple_of(4) {
        return 0;
    }
    let held = bytes
        .checked_sub(u64::from(RECORD_BYTES))
        .map_or(0, |rest| rest / u64::from(stride) + 1);
    let held = u32::try_from(held).unwrap_or(u32::MAX);
    max.min(held).min(MAX_RECORDS)
}

impl MeshCounts {
    /// Compiles the program and makes its pipeline on `device`.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] when DXC cannot be loaded or refuses the
    /// program; [`GpuError::Call`] when D3D12 refuses the root signature
    /// or the pipeline.
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        let unsupported = |_| GpuError::Unsupported {
            what: "compiler for the mesh count program",
            value: 0,
        };
        let dxc = Dxc::shared().map_err(unsupported)?;
        let job = Job {
            source: SOURCE,
            entry: "main",
            profile: "cs_6_0",
            arguments: &[],
        };
        let compiled = dxc.compile(&job).map_err(unsupported)?;
        // SAFETY: the container holds the root signature the program
        // declares; the bytes outlive the call.
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &compiled.dxil) }
            .map_err(|e| GpuError::call("CreateRootSignature(mesh counts)", &e))?;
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
            made.map_err(|e| GpuError::call("CreateComputePipelineState(mesh counts)", &e))?;
        Ok(Self { root, pipeline })
    }

    /// Records the pass over `count` records `stride` bytes apart from
    /// GPU address `address` on `list`, then an unordered access barrier
    /// on every resource. The caller vouches that the records lie in one
    /// buffer that takes unordered access, and that `count` of them fit
    /// in it ([`records`]); the list's compute root signature is this
    /// program's afterwards.
    pub(crate) fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        address: u64,
        count: u32,
        stride: u32,
    ) {
        debug_assert!(count <= MAX_RECORDS && stride >= RECORD_BYTES);
        if count == 0 {
            return;
        }
        let constants = [count, stride];
        // SAFETY: binds this pass's own live root signature on an open
        // list.
        unsafe { list.SetComputeRootSignature(&self.root) };
        // SAFETY: as above, its pipeline.
        unsafe { list.SetPipelineState(&self.pipeline) };
        // SAFETY: a local array of the two constants the root signature
        // declares, read during the call.
        unsafe { list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0) };
        // SAFETY: the records' GPU address, as the caller vouches.
        unsafe { list.SetComputeRootUnorderedAccessView(1, address) };
        // SAFETY: every root parameter the program reads is bound.
        unsafe { list.Dispatch(count.div_ceil(GROUP), 1, 1) };
        let barrier = [crate::xbox::list_commands::every_resource(
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER_TYPE_UAV,
        )];
        // SAFETY: an unordered access barrier on every resource.
        unsafe { list.ResourceBarrier(&barrier) };
    }
}

#[cfg(test)]
#[path = "indirect_mesh_tests.rs"]
mod tests;
