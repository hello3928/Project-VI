//! The seam between pipelines and the shader translator: what a title
//! shader is ([`ShaderCode`]), what translating it gives ([`Translated`]),
//! and the [`ShaderTranslator`] that does it.
//!
//! `vi-shader` translates GFX10 programs to HLSL and compiles them with
//! DXC (`docs/architecture.md`, "Shaders"); this crate does not depend on
//! it. Whoever starts the runtime installs a translator
//! (`crate::xbox::install_translator`); until then [`RefuseAll`] answers,
//! and every draw whose pipeline has no host pipeline is skipped and
//! counted, never waited for.
//!
//! A shader is named by [`shader_hash`] of its container bytes: the hash
//! breadcrumbs carry and the translator's cache is keyed by.

pub use crate::binding::Interface;
pub use vi_shader::hlsl::Link;

/// A pipeline stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Vertex.
    Vertex,
    /// Pixel.
    Pixel,
    /// Domain.
    Domain,
    /// Hull.
    Hull,
    /// Geometry.
    Geometry,
    /// Compute.
    Compute,
    /// Amplification.
    Amplification,
    /// Mesh.
    Mesh,
}

/// A title shader: its stage, its container as the title passed it, and
/// its hash.
#[derive(Clone, Copy, Debug)]
pub struct ShaderCode<'a> {
    /// Its stage.
    pub stage: Stage,
    /// The container's bytes.
    pub bytes: &'a [u8],
    /// [`shader_hash`] of the bytes.
    pub hash: u64,
    /// How its stage-to-stage parameters are laid out.
    pub link: Link,
}

/// A translated shader: a program bound with the fixed root signature of
/// its stage set (`crate::binding::root`), never one of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translated {
    /// The host program (DXIL, signed).
    pub dxil: Vec<u8>,
    /// What it reads, which is all a draw binds for it.
    pub interface: Interface,
}

/// Why a shader was not translated.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    /// No translator is installed, or it does not translate this stage.
    #[error("no translator for this shader")]
    NoTranslator,
    /// The translator does not handle something in the program.
    #[error("the translator does not handle {0}")]
    Unsupported(String),
    /// A mesh program whose outputs are over what a host mesh group may
    /// output, its parameters laid out by rows.
    #[error("the translator does not handle output: mesh outputs above the host's 32 KiB")]
    MeshOutputs,
    /// The host compiler rejected the translation.
    #[error("the host compiler failed: {0}")]
    Compile(String),
}

/// Translates title shaders to host programs. Called on worker threads,
/// never on the title's: a translation may take tens of milliseconds.
pub trait ShaderTranslator: Send + Sync {
    /// The host program for `code`.
    ///
    /// # Errors
    /// [`Refusal`] when there is none.
    fn translate(&self, code: &ShaderCode<'_>) -> Result<Translated, Refusal>;
}

/// The translator in use until one is installed: refuses every shader.
#[derive(Clone, Copy, Debug, Default)]
pub struct RefuseAll;

impl ShaderTranslator for RefuseAll {
    fn translate(&self, _code: &ShaderCode<'_>) -> Result<Translated, Refusal> {
        Err(Refusal::NoTranslator)
    }
}

/// A 64-bit hash of `bytes`, 8 bytes at a time (FNV-1a's offset and prime
/// over words, then a final mix). Not cryptographic: it names shaders in
/// logs, breadcrumbs and caches.
#[must_use]
pub fn shader_hash(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET ^ bytes.len() as u64;
    let (words, rest) = bytes.as_chunks::<8>();
    for word in words {
        hash = (hash ^ u64::from_le_bytes(*word)).wrapping_mul(PRIME);
    }
    for &byte in rest {
        hash = (hash ^ u64::from(byte)).wrapping_mul(PRIME);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^ hash >> 33
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_tell_containers_apart_and_are_stable() {
        let a = shader_hash(b"a shader container of some bytes");
        assert_eq!(a, shader_hash(b"a shader container of some bytes"));
        assert_ne!(a, shader_hash(b"a shader container of some bytez"));
        assert_ne!(shader_hash(b""), shader_hash(&[0]));
        assert_ne!(shader_hash(&[0; 8]), shader_hash(&[0; 16]));
    }

    #[test]
    fn the_default_translator_refuses() {
        let code = ShaderCode {
            stage: Stage::Pixel,
            bytes: &[1, 2, 3],
            hash: 7,
            link: Link::Rows,
        };
        assert_eq!(RefuseAll.translate(&code), Err(Refusal::NoTranslator));
    }
}
