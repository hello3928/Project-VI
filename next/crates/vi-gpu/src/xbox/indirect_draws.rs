//! Indirect draws whose vertex program takes its base vertex from a host
//! constant: the program of ours that gives every record its own.
//!
//! **Why.** A raw vertex program adds the base vertex the console passes
//! (an indexed draw's base vertex, a non-indexed draw's first vertex) to
//! its vertex index itself, and a container program's vertex index adds
//! an indexed draw's base vertex (`HostConstant::VertexBase`), since
//! `SV_VertexID` counts neither. For a direct draw the binding sets them
//! (`crate::xbox::bind`); an indirect draw's are in its argument records,
//! which the GPU reads.
//!
//! **What we do.** Before such an execution, a compute program
//! ([`SOURCE`]) copies each record the execution may read into a record
//! of ours with one dword in front: the record's base vertex (dword 3 of
//! an indexed draw's arguments) or first vertex (dword 2 of a draw's).
//! The execution then runs over our records with a host command
//! signature that sets that dword as the vertex program's host constant
//! before each draw ([`signature`]). Our records live in one buffer of
//! write-back system memory split into [`BLOCKS`] blocks, which
//! recordings take as they take the user-data ring's
//! (`crate::binding::ring::Blocks`); an execution of more records than a
//! block holds, or with every block held, is skipped and counted.
//!
//! The program sets its own compute root signature and pipeline; the
//! caller binds the list's own again before its next dispatch.

use vi_shader::dxc::{Dxc, Job};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_INDIRECT_ARGUMENT_DESC,
    D3D12_INDIRECT_ARGUMENT_DESC_0, D3D12_INDIRECT_ARGUMENT_DESC_0_1,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, D3D12_SHADER_BYTECODE, ID3D12CommandSignature,
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12Resource,
    ID3D12RootSignature,
};

use crate::binding::ring::{Blocks, Cursor, Recordings};
use crate::error::{GpuError, Result};

/// The program: one thread a record, copying it behind its base vertex.
pub(crate) const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"
cbuffer Records : register(b0) { uint count; uint stride; uint words; uint word; };
ByteAddressBuffer title : register(t0);
RWByteAddressBuffer host : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= count) return;
  uint from = id.x * stride;
  uint to = id.x * (words + 1u) * 4u;
  host.Store(to, title.Load(from + word * 4u));
  for (uint k = 0u; k < words; k++) {
    host.Store(to + 4u + 4u * k, title.Load(from + 4u * k));
  }
}
"#;

/// Threads a group of the program.
const GROUP: u32 = 64;

/// One block of our records.
pub(crate) const BLOCK_BYTES: usize = 256 << 10;

/// How many blocks there are.
pub(crate) const BLOCKS: usize = 256;

/// What a record of the title's carries, and which of its dwords is the
/// base vertex a vertex program's host constant takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Patch {
    /// Dwords of the title's record: 4 for a draw, 5 for an indexed draw.
    pub(crate) words: u32,
    /// The dword of it the constant takes.
    pub(crate) word: u32,
    /// The host constant (`b1, space1`) of the vertex program it sets.
    pub(crate) dword: u8,
}

impl Patch {
    /// The bytes of one of our records.
    #[must_use]
    pub(crate) fn stride(self) -> u32 {
        4 * (self.words + 1)
    }
}

/// How many of an execution's at most `max` records `stride` bytes apart
/// the `bytes` of buffer from its offset hold, each of `words` dwords.
#[must_use]
pub(crate) fn records(max: u32, stride: u32, words: u32, bytes: u64) -> u32 {
    let record = u64::from(4 * words);
    if stride == 0 || u64::from(stride) < record || !stride.is_multiple_of(4) {
        return 0;
    }
    let held = bytes
        .checked_sub(record)
        .map_or(0, |rest| rest / u64::from(stride) + 1);
    max.min(u32::try_from(held).unwrap_or(u32::MAX))
}

/// The host command signature of `patch`'s records, setting its constant
/// in `parameter` (the vertex program's host constants) of `root`, the
/// graphics root signature, then drawing.
///
/// # Errors
/// [`GpuError::Call`] when D3D12 refuses it.
pub(crate) fn signature(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    parameter: u32,
    patch: Patch,
) -> Result<ID3D12CommandSignature> {
    let draw = if patch.words == 5 {
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED
    } else {
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW
    };
    let arguments = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: parameter,
                    DestOffsetIn32BitValues: u32::from(patch.dword),
                    Num32BitValuesToSet: 1,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: draw,
            ..Default::default()
        },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: patch.stride(),
        NumArgumentDescs: 2,
        pArgumentDescs: arguments.as_ptr(),
        NodeMask: 0,
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    // SAFETY: a signature that sets a root constant of the live root
    // signature it names; the description outlives the call.
    unsafe { device.CreateCommandSignature(&raw const desc, root, &raw mut made) }
        .map_err(|e| GpuError::call("CreateCommandSignature(base vertex)", &e))?;
    made.ok_or(GpuError::Call {
        call: "CreateCommandSignature(base vertex)",
        hresult: 0,
    })
}

/// The compiled program, and the buffer of our records.
#[derive(Debug)]
pub(crate) struct IndirectDraws {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    records: ID3D12Resource,
    blocks: Blocks<BLOCKS>,
}

// SAFETY: free-threaded COM objects, and blocks behind their own lock.
unsafe impl Send for IndirectDraws {}
// SAFETY: as above.
unsafe impl Sync for IndirectDraws {}

impl IndirectDraws {
    /// Compiles the program, makes its pipeline and the records' buffer
    /// on `device`.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] when DXC cannot be loaded or refuses the
    /// program; [`GpuError::Call`] when D3D12 refuses the root signature,
    /// the pipeline or the buffer.
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        let unsupported = |_| GpuError::Unsupported {
            what: "compiler for the indirect draw program",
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
            .map_err(|e| GpuError::call("CreateRootSignature(indirect draws)", &e))?;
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
            made.map_err(|e| GpuError::call("CreateComputePipelineState(indirect draws)", &e))?;
        let records = crate::buffer::make(device, (BLOCK_BYTES * BLOCKS) as u64)?;
        Ok(Self {
            root,
            pipeline,
            records,
            blocks: Blocks::default(),
        })
    }

    /// The buffer of our records.
    pub(crate) fn buffer(&self) -> &ID3D12Resource {
        &self.records
    }

    /// Room for `count` of `patch`'s records for the recording of `epoch`
    /// at `cursor` (blocks free as `recordings` say): the byte offset in
    /// [`IndirectDraws::buffer`]; `None` when they do not fit in a block
    /// or no block is free.
    pub(crate) fn take(
        &self,
        cursor: &mut Cursor,
        at: (u64, &impl Recordings),
        count: u32,
        patch: Patch,
    ) -> Option<u64> {
        let bytes = usize::try_from(u64::from(count) * u64::from(patch.stride())).ok()?;
        if bytes == 0 || bytes > BLOCK_BYTES {
            return None;
        }
        let offset = self
            .blocks
            .take(
                cursor,
                at,
                (bytes, BLOCK_BYTES),
                "the indirect draw records",
            )
            .ok()?;
        u64::try_from(offset).ok()
    }

    /// Blocks held by recordings `recordings` still holds, and how many
    /// there are.
    pub(crate) fn counts(&self, recordings: &impl Recordings) -> (usize, usize) {
        self.blocks.counts(recordings)
    }

    /// Records the copy of `count` title records `stride` bytes apart
    /// from GPU address `from` into ours at byte `to` of
    /// [`IndirectDraws::buffer`] on `list`, then an unordered access
    /// barrier on every resource. The caller vouches that the title's
    /// records lie in one buffer the list reads as a shader resource, that
    /// `count` of them fit in it ([`records`]) and ours at `to`
    /// ([`IndirectDraws::take`]); the list's compute root signature is
    /// this program's afterwards.
    pub(crate) fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        (from, stride): (u64, u32),
        (to, count): (u64, u32),
        patch: Patch,
    ) {
        if count == 0 {
            return;
        }
        let constants = [count, stride, patch.words, patch.word];
        // SAFETY: a plain query of the live buffer.
        let ours = unsafe { self.records.GetGPUVirtualAddress() } + to;
        // SAFETY: binds this pass's own live root signature on an open
        // list.
        unsafe { list.SetComputeRootSignature(&self.root) };
        // SAFETY: as above, its pipeline.
        unsafe { list.SetPipelineState(&self.pipeline) };
        // SAFETY: a local array of the four constants the root signature
        // declares, read during the call.
        unsafe { list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0) };
        // SAFETY: the title's records, as the caller vouches.
        unsafe { list.SetComputeRootShaderResourceView(1, from) };
        // SAFETY: room of ours the caller took.
        unsafe { list.SetComputeRootUnorderedAccessView(2, ours) };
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
mod tests {
    use super::*;

    #[test]
    fn records_are_as_many_as_the_execution_asks_and_the_buffer_holds() {
        assert_eq!(records(10, 20, 5, 1000), 10);
        assert_eq!(records(100, 20, 5, 100), 5, "the fifth ends at 100");
        assert_eq!(records(100, 20, 5, 99), 4);
        assert_eq!(
            records(100, 16, 5, 1000),
            0,
            "a stride shorter than a record"
        );
        assert_eq!(records(100, 18, 4, 1000), 0, "a stride off a dword");
        assert_eq!(records(100, 16, 4, 15), 0);
        let indexed = Patch {
            words: 5,
            word: 3,
            dword: 4,
        };
        assert_eq!(indexed.stride(), 24);
    }
}
