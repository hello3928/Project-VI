//! Signature parts (`ISG1`, `OSG1`, `PSG1`): the rows the stage data's
//! inputs and outputs refer to. The standard D3D12 layout:
//!
//! ```text
//! +0 u32 element count, +4 u32 offset of the first element (8)
//! element (32 B): u32 stream, u32 name offset (from the part start),
//!   u32 semantic index, u32 system value, u32 component type, u32 register,
//!   u8 mask, u8 read/write mask, u16, u32 minimum precision
//! ```

use super::{Bytes, ContainerError, limit};

/// The most elements of one signature.
pub const MAX_ELEMENTS: u32 = 128;
/// The longest semantic name.
pub const MAX_NAME: usize = 256;
const ELEMENT: usize = 32;

/// One signature element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignatureElement {
    /// The semantic name.
    pub name: String,
    /// The semantic index.
    pub index: u32,
    /// The system value (0 none).
    pub system_value: u32,
    /// The component type (1 u32, 2 i32, 3 f32).
    pub component_type: u32,
    /// The register (row).
    pub register: u32,
    /// Channels declared.
    pub mask: u8,
    /// Channels read (inputs) or never written (outputs).
    pub rw_mask: u8,
    /// The geometry stream.
    pub stream: u32,
    /// The minimum precision (0 default).
    pub min_precision: u32,
}

/// Parses a signature part.
pub(crate) fn parse(part: &[u8]) -> Result<Vec<SignatureElement>, ContainerError> {
    let data = Bytes::new(part, "signature");
    let count = data.u32(0)?;
    limit(
        "signature elements",
        u64::from(count),
        u64::from(MAX_ELEMENTS),
    )?;
    let first = usize::try_from(data.u32(4)?).unwrap_or(usize::MAX);
    (0..usize::try_from(count).unwrap_or(0))
        .map(|i| element(data, first.saturating_add(i * ELEMENT)))
        .collect()
}

fn element(data: Bytes<'_>, at: usize) -> Result<SignatureElement, ContainerError> {
    let name_at = usize::try_from(data.u32(at + 4)?).unwrap_or(usize::MAX);
    Ok(SignatureElement {
        name: name(data, name_at)?,
        index: data.u32(at + 8)?,
        system_value: data.u32(at + 12)?,
        component_type: data.u32(at + 16)?,
        register: data.u32(at + 20)?,
        mask: data.u8(at + 24)?,
        rw_mask: data.u8(at + 25)?,
        stream: data.u32(at)?,
        min_precision: data.u32(at + 28)?,
    })
}

/// The NUL-terminated ASCII name at `at`.
fn name(data: Bytes<'_>, at: usize) -> Result<String, ContainerError> {
    let rest = data.rest(at)?;
    let len = rest
        .iter()
        .take(MAX_NAME + 1)
        .position(|&b| b == 0)
        .ok_or(ContainerError::Malformed("a semantic name without its end"))?;
    let bytes = &rest[..len];
    if !bytes.is_ascii() {
        return Err(ContainerError::Malformed(
            "a semantic name that is not ASCII",
        ));
    }
    Ok(bytes.iter().map(|&b| char::from(b)).collect())
}

/// Builds a signature part from (name, index, register, mask) rows (for tests).
#[cfg(test)]
pub(crate) fn build(rows: &[(&str, u32, u32, u8)]) -> Vec<u8> {
    let names_at = 8 + ELEMENT * rows.len();
    let mut out = Vec::new();
    out.extend_from_slice(&u32::try_from(rows.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    let mut names = Vec::new();
    for &(name, index, register, mask) in rows {
        let offset = u32::try_from(names_at + names.len()).unwrap();
        for v in [0, offset, index, 0, 3, register] {
            out.extend_from_slice(&u32::to_le_bytes(v));
        }
        out.extend_from_slice(&[mask, mask, 0, 0, 0, 0, 0, 0]);
        names.extend_from_slice(name.as_bytes());
        names.push(0);
    }
    out.extend_from_slice(&names);
    out
}
