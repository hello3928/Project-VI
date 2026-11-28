//! The compute program of an `ACCC` part, which a container carries in place
//! of `DXIL` when another compiler made the native code. Layout as observed
//! (offsets from "FSPX"):
//!
//! ```text
//! +0x00 "FSPX" u32 version (1), u32 entry count, u32 size; entries of 16 B
//!       from +0x10: u32 kind, u32 offset, u32 size, u32
//! kind 0  pipeline registers: +0x0c u16 x3 thread-group size, +0x12 u16
//!         flags (bit 4 wave32), +0x14 COMPUTE_PGM_RSRC1, +0x18 RSRC2
//! kind 6  the GFX10 code
//! kind 7  program metadata: u32, u32, u32 code dwords, ...; 32-byte records
//!         from +0x18, each starting with a u8 tag:
//!   0x41  a resource the code reads: +4 u8 class, +5 u8 root kind, +8 u32
//!         table offset (dwords), +12 u32 register, +20 u8 descriptor
//!         dwords, +21 u8 user-data dword, +22 u8 root slot
//!   0x42  a view declaration (not read)
//!   0x43  the shader hash; the last record
//! ```

use super::native::{
    ComputeIo, HwStage, NativeProgram, ResourceClass, RootKind, RootParam, StageIo, UsedResource,
};
use super::{Bytes, ContainerError, code_words, limit};
use crate::isa::WaveSize;

/// The most FSPX entries.
pub const MAX_ENTRIES: u32 = 64;
pub(super) const VERSION: u32 = 1;
pub(super) const HEADER: usize = 0x10;
pub(super) const KIND_PACKET: u32 = 0;
pub(super) const KIND_CODE: u32 = 6;
pub(super) const KIND_METADATA: u32 = 7;
pub(super) const PACKET_THREADS: usize = 0x0c;
pub(super) const PACKET_FLAGS: usize = 0x12;
pub(super) const PACKET_WAVE32: u16 = 1 << 4;
pub(super) const PACKET_RSRC1: usize = 0x14;
pub(super) const PACKET_RSRC2: usize = 0x18;
pub(super) const RECORDS: usize = 0x18;
pub(super) const RECORD: usize = 32;
pub(super) const TAG_RESOURCE: u8 = 0x41;
pub(super) const TAG_VIEW: u8 = 0x42;
pub(super) const TAG_HASH: u8 = 0x43;

/// The program of an `ACCC` part's data.
pub(crate) fn program(part: &[u8]) -> Result<NativeProgram, ContainerError> {
    let data = Bytes::new(part, "FSPX part");
    if !part.starts_with(b"FSPX") {
        return Err(ContainerError::Malformed("an ACCC part without FSPX magic"));
    }
    let version = data.u32(4)?;
    if version != VERSION {
        return Err(ContainerError::Version {
            what: "FSPX",
            found: version,
        });
    }
    let count = data.u32(8)?;
    limit("FSPX entries", u64::from(count), u64::from(MAX_ENTRIES))?;
    let entry = |kind: u32| -> Result<&[u8], ContainerError> {
        for i in 0..usize::try_from(count).unwrap_or(0) {
            let at = HEADER + 16 * i;
            if data.u32(at)? == kind {
                return data.slice(data.u32(at + 4)?.into(), data.u32(at + 8)?.into());
            }
        }
        Err(ContainerError::Malformed("an FSPX entry is missing"))
    };
    let packet = Bytes::new(entry(KIND_PACKET)?, "FSPX registers");
    let code = entry(KIND_CODE)?;
    let meta = Bytes::new(entry(KIND_METADATA)?, "FSPX metadata");
    if u64::from(meta.u32(8)?) * 4 != code.len() as u64 {
        return Err(ContainerError::Malformed("the FSPX code size disagrees"));
    }
    let wave = if packet.u16(PACKET_FLAGS)? & PACKET_WAVE32 == 0 {
        WaveSize::Wave64
    } else {
        WaveSize::Wave32
    };
    // VGPRs in granules of 4 (wave64) or 8 (wave32).
    let granules = (packet.u32(PACKET_RSRC1)? & 0x3F) + 1;
    let per = if wave == WaveSize::Wave64 { 4 } else { 8 };
    let vgprs = u16::try_from((granules * per).min(256)).unwrap_or(256);
    let (user_data, resources) = resources(meta)?;
    let threads = |i: usize| packet.u16(PACKET_THREADS + 2 * i).map(u32::from);
    Ok(NativeProgram {
        stage: HwStage::Cs,
        wave,
        code: code_words(code)?,
        vgprs,
        sgprs: None,
        lds_bytes: None,
        user_data,
        resources,
        io: StageIo::Cs(ComputeIo {
            rsrc2: packet.u32(PACKET_RSRC2)?,
            threads: [threads(0)?, threads(1)?, threads(2)?],
        }),
    })
}

/// The resources the metadata lists, and the root parameters they arrive in.
fn resources(meta: Bytes<'_>) -> Result<(Vec<RootParam>, Vec<UsedResource>), ContainerError> {
    let mut layout: Vec<RootParam> = Vec::new();
    let mut used = Vec::new();
    let records = meta.rest(RECORDS.min(meta.len()))?;
    for e in records.as_chunks::<RECORD>().0 {
        match e[0] {
            TAG_RESOURCE => {}
            TAG_VIEW => continue,
            TAG_HASH => break,
            _ => return Err(ContainerError::Malformed("an unknown FSPX metadata record")),
        }
        let u = resource(e);
        let sgprs = match u.root {
            RootKind::Table => 1,
            RootKind::Descriptor => 2,
            // The code holds the sampler's words; no user data.
            RootKind::ImmediateSampler => 0,
            _ => {
                return Err(ContainerError::Malformed(
                    "an FSPX resource of an unknown root kind",
                ));
            }
        };
        if sgprs > 0 && !layout.iter().any(|p| p.slot == u.slot) {
            layout.push(RootParam {
                kind: u.root,
                table_offset_dwords: 0,
                sgprs,
                base_register: u.lower_bound,
                user_data: u.user_data,
                slot: u.slot,
            });
        }
        used.push(u);
    }
    Ok((layout, used))
}

fn resource(e: &[u8; RECORD]) -> UsedResource {
    let le32 = |at: usize| u32::from_le_bytes([e[at], e[at + 1], e[at + 2], e[at + 3]]);
    UsedResource {
        class: ResourceClass::from_raw(e[4]),
        root: RootKind::from_raw(e[5].into()),
        table_offset_dwords: le32(8),
        lower_bound: le32(12),
        stride: 0,
        dwords: e[20],
        user_data: e[21],
        slot: e[22],
    }
}
