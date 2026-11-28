//! The stage data after an FSSM record: inputs, outputs and the registers
//! the console sets for the stage. Offsets from the record's end:
//!
//! ```text
//! PS  +0x24  32 inputs of 8 B: u8 usage, u8 row, u8 channel mask, u8
//!            attribute, u8 default, u8 second row, u8 parameter slot, u8
//!            flags (bit 0 flat, 3 fp16, 4 two fp16 per dword); +0x124 count
//!     +0x134 SPI_PS_INPUT_ADDR, +0x138 DB_SHADER_CONTROL
//!     +0x148 export patch size (dwords), +0x14c 8 patches, one per MRT:
//!            u32 code offset (dwords, -1 none), then export code for 10
//!            color formats of 10 dwords each; the last is full 32-bit ABGR
//! VS  +0x24  32 inputs of 5 B: u8 usage, u8 row, u8 channel mask, u8 VGPR
//!            of channel 0, u8 highest channel; +0xc4 count
//!     +0xc8  32 outputs of 6 B: u8 usage, u8 row, u8 parameter, u8 row,
//!            u8 slot, u8 flags (bit 0 fp16, 1 two per dword); +0x188 count
//! CS  +0x24  COMPUTE_PGM_RSRC2, +0x28 u32 x3 thread-group size
//! MS  +0xc8  outputs as VS, +0x188 count; +0x194 PA_CL_VS_OUT_CNTL;
//!     +0x448 u16 lanes, u16 most vertices, u16 most primitives, u8 user
//!            SGPRs, u8 topology
//! ```

use super::native::{ComputeIo, ExportPatch, MAX_SEMANTICS, MeshIo, PsInput, StageIo, Usage};
use super::native::{VsInput, VsOutput};
use super::{Bytes, ContainerError, limit};

pub(super) const PS_INPUTS: usize = 0x24;
pub(super) const PS_INPUT_COUNT: usize = 0x124;
pub(super) const PS_INPUT_ADDR: usize = 0x134;
pub(super) const PS_DB_SHADER_CONTROL: usize = 0x138;
pub(super) const PS_PATCH_SIZE: usize = 0x148;
pub(super) const PS_PATCHES: usize = 0x14c;
pub(super) const PATCH_SLOT_DWORDS: usize = 10;
/// The variant that exports every channel as a raw 32-bit value.
pub(super) const PATCH_FULL: usize = 9;
pub(super) const PATCH_BYTES: usize = 4 + 10 * PATCH_SLOT_DWORDS * 4;
pub(super) const MRTS: usize = 8;
pub(super) const VS_INPUTS: usize = 0x24;
pub(super) const VS_INPUT_COUNT: usize = 0xc4;
pub(super) const VS_OUTPUTS: usize = 0xc8;
pub(super) const VS_OUTPUT_COUNT: usize = 0x188;
pub(super) const CS_RSRC2: usize = 0x24;
pub(super) const CS_THREADS: usize = 0x28;
pub(super) const MS_CLIP_CNTL: usize = 0x194;
pub(super) const MS_INFO: usize = 0x448;

/// The `size`-byte entries at `at`, with their count at `count_at`.
fn entries(
    data: Bytes<'_>,
    at: usize,
    size: usize,
    count_at: usize,
) -> Result<&[u8], ContainerError> {
    let count = data.u32(count_at)?;
    limit(
        "stage semantics",
        u64::from(count),
        u64::from(MAX_SEMANTICS),
    )?;
    data.slice(at as u64, size as u64 * u64::from(count))
}

pub(crate) fn ps(data: Bytes<'_>, code_bytes: usize) -> Result<StageIo, ContainerError> {
    let inputs = entries(data, PS_INPUTS, 8, PS_INPUT_COUNT)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| PsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xF,
            attr: e[3],
            flat: e[7] & 1 != 0,
            fp16: e[7] & 8 != 0,
            pack2: e[7] & 0x10 != 0,
            row2: e[5],
        })
        .collect();
    Ok(StageIo::Ps {
        inputs,
        input_addr: data.u32(PS_INPUT_ADDR)?,
        db_shader_control: data.u32(PS_DB_SHADER_CONTROL)?,
        patches: patches(data, code_bytes)?,
    })
}

fn patches(data: Bytes<'_>, code_bytes: usize) -> Result<Vec<ExportPatch>, ContainerError> {
    let size = usize::try_from(data.u32(PS_PATCH_SIZE)?).unwrap_or(usize::MAX);
    limit("export patch dwords", size as u64, PATCH_SLOT_DWORDS as u64)?;
    let mut out = Vec::new();
    for mrt in 0..MRTS {
        let at = PS_PATCHES + mrt * PATCH_BYTES;
        let offset = data.u32(at)?;
        if offset == u32::MAX {
            continue;
        }
        let end = (u64::from(offset) + size as u64) * 4;
        if end > code_bytes as u64 {
            return Err(ContainerError::Malformed(
                "an export patch outside the code",
            ));
        }
        let full = at + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        let code = (0..size)
            .map(|i| data.u32(full + 4 * i))
            .collect::<Result<_, _>>()?;
        out.push(ExportPatch {
            mrt: u8::try_from(mrt).unwrap_or(0),
            offset,
            code,
        });
    }
    Ok(out)
}

fn outputs(data: Bytes<'_>) -> Result<Vec<VsOutput>, ContainerError> {
    Ok(entries(data, VS_OUTPUTS, 6, VS_OUTPUT_COUNT)?
        .as_chunks::<6>()
        .0
        .iter()
        .map(|e| VsOutput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            param: e[2],
            fp16: e[5] & 1 != 0,
            pack2: e[5] & 2 != 0,
        })
        .collect())
}

pub(crate) fn vs(data: Bytes<'_>) -> Result<StageIo, ContainerError> {
    let inputs = entries(data, VS_INPUTS, 5, VS_INPUT_COUNT)?
        .as_chunks::<5>()
        .0
        .iter()
        .map(|e| VsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xF,
            vgpr: e[3],
        })
        .collect();
    Ok(StageIo::Vs {
        inputs,
        outputs: outputs(data)?,
    })
}

pub(crate) fn cs(data: Bytes<'_>) -> Result<StageIo, ContainerError> {
    Ok(StageIo::Cs(ComputeIo {
        rsrc2: data.u32(CS_RSRC2)?,
        threads: [
            data.u32(CS_THREADS)?,
            data.u32(CS_THREADS + 4)?,
            data.u32(CS_THREADS + 8)?,
        ],
    }))
}

pub(crate) fn ms(data: Bytes<'_>) -> Result<StageIo, ContainerError> {
    let half = |at: usize| data.u16(MS_INFO + at).map(u32::from);
    Ok(StageIo::Ms(MeshIo {
        outputs: outputs(data)?,
        clip_cntl: data.u32(MS_CLIP_CNTL)?,
        threads: half(0)?,
        max_vertices: half(2)?,
        max_primitives: half(4)?,
        topology: data.u8(MS_INFO + 7)?,
    }))
}
