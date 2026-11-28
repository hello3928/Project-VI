//! The DXBC container: a header, then a table of FourCC-tagged parts.
//!
//! ```text
//! 0x00  "DXBC"
//! 0x04  digest[16]
//! 0x14  version major u16, minor u16
//! 0x18  total size u32
//! 0x1C  part count u32
//! 0x20  part offsets u32[count]
//! part: fourcc[4], size u32, data[size]
//! ```

use super::{Bytes, ContainerError, limit};

/// The most parts a container may have.
pub const MAX_PARTS: usize = 64;
/// The largest container: 64 MiB.
pub const MAX_CONTAINER_BYTES: usize = 64 << 20;
const HEADER: usize = 0x20;

/// A part tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FourCc(pub [u8; 4]);

impl FourCc {
    /// The program: bitcode, and on the console the native code around it.
    pub const DXIL: FourCc = FourCc(*b"DXIL");
    /// Native code from another compiler, in place of `DXIL`.
    pub const ACCC: FourCc = FourCc(*b"ACCC");
    /// The input signature.
    pub const ISG1: FourCc = FourCc(*b"ISG1");
    /// The output signature.
    pub const OSG1: FourCc = FourCc(*b"OSG1");
    /// The per-primitive output signature.
    pub const PSG1: FourCc = FourCc(*b"PSG1");
    /// Pipeline state validation.
    pub const PSV0: FourCc = FourCc(*b"PSV0");
    /// The root signature.
    pub const RTS0: FourCc = FourCc(*b"RTS0");
    /// Feature flags.
    pub const SFI0: FourCc = FourCc(*b"SFI0");
    /// The shader hash.
    pub const HASH: FourCc = FourCc(*b"HASH");
}

/// One part of a container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Part<'a> {
    /// The tag.
    pub fourcc: FourCc,
    /// Offset of the part's header in the container.
    pub offset: usize,
    /// The part's data.
    pub data: &'a [u8],
}

/// A parsed container, borrowing its data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dxbc<'a> {
    /// The header's digest.
    pub digest: [u8; 16],
    /// The header's version.
    pub version: (u16, u16),
    /// The parts, in table order.
    pub parts: Vec<Part<'a>>,
    /// The container's size from its header; data after it is not read.
    pub size: usize,
}

impl<'a> Dxbc<'a> {
    /// Parses the header and part table of a container at the start of `data`.
    ///
    /// # Errors
    ///
    /// [`ContainerError`] if the header or a part is out of bounds.
    pub fn parse(data: &'a [u8]) -> Result<Dxbc<'a>, ContainerError> {
        if data.len() < HEADER || !data.starts_with(b"DXBC") {
            return Err(ContainerError::NotDxbc);
        }
        let header = Bytes::new(data, "DXBC header");
        let size = usize::try_from(header.u32(0x18)?).map_err(|_| ContainerError::NotDxbc)?;
        limit("container bytes", size as u64, MAX_CONTAINER_BYTES as u64)?;
        if size < HEADER || size > data.len() {
            return Err(ContainerError::Malformed(
                "the container size disagrees with the data",
            ));
        }
        let body = Bytes::new(&data[..size], "DXBC part");
        let count = header.u32(0x1C)?;
        limit("DXBC parts", u64::from(count), MAX_PARTS as u64)?;
        let mut parts = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
        for i in 0..usize::try_from(count).unwrap_or(0) {
            let offset = usize::try_from(body.u32(HEADER + 4 * i)?).unwrap_or(usize::MAX);
            let fourcc = FourCc(
                body.slice(offset as u64, 4)?
                    .try_into()
                    .map_err(|_| ContainerError::Truncated("DXBC part"))?,
            );
            let len = body.u32(offset.saturating_add(4))?;
            let data = body.slice(offset as u64 + 8, u64::from(len))?;
            parts.push(Part {
                fourcc,
                offset,
                data,
            });
        }
        let mut digest = [0; 16];
        digest.copy_from_slice(&data[4..20]);
        Ok(Dxbc {
            digest,
            version: (header.u16(0x14)?, header.u16(0x16)?),
            parts,
            size,
        })
    }

    /// The first part tagged `fourcc`.
    #[must_use]
    pub fn part(&self, fourcc: FourCc) -> Option<&Part<'a>> {
        self.parts.iter().find(|p| p.fourcc == fourcc)
    }
}

/// Builds a container from parts (for tests).
#[cfg(test)]
pub(crate) fn build(parts: &[(FourCc, &[u8])]) -> Vec<u8> {
    let table = HEADER + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0xA5; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&u32::try_from(total).unwrap().to_le_bytes());
    out.extend_from_slice(&u32::try_from(parts.len()).unwrap().to_le_bytes());
    let mut offset = table;
    for (_, d) in parts {
        out.extend_from_slice(&u32::try_from(offset).unwrap().to_le_bytes());
        offset += 8 + d.len();
    }
    for (fourcc, d) in parts {
        out.extend_from_slice(&fourcc.0);
        out.extend_from_slice(&u32::try_from(d.len()).unwrap().to_le_bytes());
        out.extend_from_slice(d);
    }
    out
}
