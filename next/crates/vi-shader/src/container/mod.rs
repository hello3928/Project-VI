//! The console shader container and the native GFX10 programs it carries.
//!
//! The title passes standard DXBC containers ([`dxbc`]): a header and
//! FourCC-tagged parts. A console container's `DXIL` part holds an `XDAT`
//! index of blobs around the (possibly stripped) bitcode; blobs of kind
//! 0x0d are zlib-packed `FSSM` tables of native programs, one per hardware
//! stage ([`native`]). Containers made by another compiler carry an `ACCC`
//! part instead, holding one `FSPX` compute program ([`fspx`]). The `ISG1`,
//! `OSG1` and `PSG1` parts are the signatures the stage data's rows refer
//! to ([`signature`]). Programs the title passes as bare machine code with
//! register blobs, outside any container, are read by [`raw`].
//!
//! The layouts are as observed in shipped titles, written down in the old
//! translator (`crates/pvi-shader/src/native.rs`); fields not established
//! there are not read. Unknown versions are errors, so a format change
//! shows up as one. Everything is bounded: part counts, entry counts,
//! unpacked sizes and code sizes have named limits.

pub mod dxbc;
pub mod fspx;
mod inflate;
pub mod native;
pub mod raw;
pub mod signature;
mod stage_data;

pub use dxbc::{Dxbc, FourCc, Part};
pub use native::{
    ComputeIo, ExportPatch, HwStage, MeshIo, NativeProgram, PsInput, ResourceClass, RootKind,
    RootParam, StageIo, Usage, UsedResource, VsInput, VsOutput,
};
pub use signature::SignatureElement;

#[cfg(test)]
pub(crate) use inflate::raw as inflate_raw;

use crate::isa::MAX_CODE_BYTES;

/// Why a container does not parse.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ContainerError {
    /// The data does not start with a DXBC header.
    #[error("not a DXBC container")]
    NotDxbc,
    /// A structure runs past the end of its data.
    #[error("truncated: {0}")]
    Truncated(&'static str),
    /// A structure is inconsistent.
    #[error("malformed: {0}")]
    Malformed(&'static str),
    /// A count or size is above its limit.
    #[error("{what} of {value} is above the limit of {max}")]
    Limit {
        /// What is counted.
        what: &'static str,
        /// Its value.
        value: u64,
        /// The limit.
        max: u64,
    },
    /// A format version this parser does not know.
    #[error("unknown {what} version {found:#x}")]
    Version {
        /// The structure.
        what: &'static str,
        /// The version found.
        found: u32,
    },
    /// A packed blob does not inflate.
    #[error("a packed program does not inflate: {0}")]
    Inflate(#[from] inflate::InflateError),
}

/// A parsed shader container: its native programs and signatures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderContainer {
    /// The container's digest (the header's 16 bytes).
    pub digest: [u8; 16],
    /// The native programs, in blob order, then stage order.
    pub programs: Vec<NativeProgram>,
    /// `ISG1`: the input signature.
    pub inputs: Vec<SignatureElement>,
    /// `OSG1`: the output signature.
    pub outputs: Vec<SignatureElement>,
    /// `PSG1`: the per-primitive output signature (mesh shaders).
    pub primitive_outputs: Vec<SignatureElement>,
}

impl ShaderContainer {
    /// Parses a container and every native program in it. A container with
    /// neither a console `DXIL` part nor an `ACCC` part has no programs.
    ///
    /// # Errors
    ///
    /// [`ContainerError`] if the container or a program record is malformed.
    pub fn parse(data: &[u8]) -> Result<ShaderContainer, ContainerError> {
        let dxbc = Dxbc::parse(data)?;
        let mut programs = Vec::new();
        if let Some(part) = dxbc.part(FourCc::ACCC) {
            programs.push(fspx::program(part.data)?);
        } else if let Some(part) = dxbc.part(FourCc::DXIL) {
            programs = native::programs(part.data)?;
        }
        let sig = |fourcc| {
            dxbc.part(fourcc)
                .map_or(Ok(Vec::new()), |p| signature::parse(p.data))
        };
        Ok(ShaderContainer {
            digest: dxbc.digest,
            programs,
            inputs: sig(FourCc::ISG1)?,
            outputs: sig(FourCc::OSG1)?,
            primitive_outputs: sig(FourCc::PSG1)?,
        })
    }
}

/// Bounds-checked little-endian reads of untrusted data.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Bytes<'a> {
    data: &'a [u8],
    /// What the data is, for errors.
    what: &'static str,
}

impl<'a> Bytes<'a> {
    pub fn new(data: &'a [u8], what: &'static str) -> Self {
        Bytes { data, what }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// `len` bytes at `offset`, with offsets from the data itself.
    pub fn slice(&self, offset: u64, len: u64) -> Result<&'a [u8], ContainerError> {
        let start = usize::try_from(offset).map_err(|_| ContainerError::Truncated(self.what))?;
        let len = usize::try_from(len).map_err(|_| ContainerError::Truncated(self.what))?;
        let end = start
            .checked_add(len)
            .ok_or(ContainerError::Truncated(self.what))?;
        self.data
            .get(start..end)
            .ok_or(ContainerError::Truncated(self.what))
    }

    /// The bytes from `offset` to the end.
    pub fn rest(&self, offset: usize) -> Result<&'a [u8], ContainerError> {
        self.data
            .get(offset..)
            .ok_or(ContainerError::Truncated(self.what))
    }

    fn array<const N: usize>(&self, at: usize) -> Result<[u8; N], ContainerError> {
        let bytes = self.slice(at as u64, N as u64)?;
        let mut out = [0; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    pub fn u8(&self, at: usize) -> Result<u8, ContainerError> {
        self.data
            .get(at)
            .copied()
            .ok_or(ContainerError::Truncated(self.what))
    }

    pub fn u16(&self, at: usize) -> Result<u16, ContainerError> {
        self.array(at).map(u16::from_le_bytes)
    }

    pub fn u32(&self, at: usize) -> Result<u32, ContainerError> {
        self.array(at).map(u32::from_le_bytes)
    }

    pub fn u64(&self, at: usize) -> Result<u64, ContainerError> {
        self.array(at).map(u64::from_le_bytes)
    }
}

/// Fails with [`ContainerError::Limit`] if `value` is above `max`.
pub(crate) fn limit(what: &'static str, value: u64, max: u64) -> Result<(), ContainerError> {
    if value > max {
        return Err(ContainerError::Limit { what, value, max });
    }
    Ok(())
}

/// Native code bytes as dwords, checked against the decoder's limit.
pub(crate) fn code_words(code: &[u8]) -> Result<Vec<u32>, ContainerError> {
    limit(
        "native code bytes",
        code.len() as u64,
        MAX_CODE_BYTES as u64,
    )?;
    if code.is_empty() || !code.len().is_multiple_of(4) {
        return Err(ContainerError::Malformed(
            "native code is not a whole number of dwords",
        ));
    }
    let (words, _) = code.as_chunks::<4>();
    Ok(words.iter().map(|w| u32::from_le_bytes(*w)).collect())
}

#[cfg(test)]
mod tests;
