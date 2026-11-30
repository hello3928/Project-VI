//! The shader translator runners install ([`HlslTranslator`]):
//! `vi_shader`'s GFX10-to-HLSL translation, compiled and signed by DXC
//! (`vi_shader::dxc`).
//!
//! A title shader container holds native programs for several hardware
//! stages; the one translated is the program of the hardware stage the
//! pipeline stage runs as (vertex as VS, pixel as PS, compute as CS, mesh
//! as the mesh stage). A container with none, merged stages (LS, HS, ES,
//! GS) and the stages `vi_shader` does not translate are refused with the
//! reason. The host's wave size is the live device's: 64-lane programs run
//! whole on a host whose waves reach 64 lanes, and as two exact halves (or
//! refused) on a 32-lane host.
//!
//! A raw program the title passed as machine code with register blobs
//! (`crate::xbox::native_pipeline`) arrives as its record
//! (`vi_shader::container::raw::Record`) instead of a container, and is
//! translated the same way, its render targets typing its pixel exports.
//!
//! Translations run on the pipeline builder's threads
//! (`crate::xbox::pipeline_build`), and each container's result is kept
//! with the container (`crate::xbox::pipeline`), so a container shared by
//! many pipelines is translated once.

use vi_shader::container::raw::Record;
use vi_shader::container::{HwStage, ShaderContainer};
use vi_shader::dxc::{Dxc, Job};
use vi_shader::hlsl::{
    HostWave, Link, MESH_OUTPUTS_OVER, Options, Signatures, Translation, translate,
};

use crate::shader::{Refusal, ShaderCode, ShaderTranslator, Stage, Translated};

/// Translates title shaders with `vi_shader` and compiles them with DXC.
#[derive(Clone, Copy, Debug, Default)]
pub struct HlslTranslator;

/// The hardware stage a pipeline stage's program runs as, if `vi_shader`
/// translates it.
fn hardware_stage(stage: Stage) -> Option<HwStage> {
    match stage {
        Stage::Vertex => Some(HwStage::Vs),
        Stage::Pixel => Some(HwStage::Ps),
        Stage::Compute => Some(HwStage::Cs),
        Stage::Mesh => Some(HwStage::Ms),
        Stage::Domain | Stage::Hull | Stage::Geometry | Stage::Amplification => None,
    }
}

/// The translation options for the live device's waves (32 lanes when
/// there is none), with the parameters laid out as `link` says.
fn options(link: Link) -> Options {
    let lanes = crate::xbox::device::live_device().map_or(32, |d| d.host().caps().wave_lanes_max);
    Options {
        host_wave: if lanes >= 64 {
            HostWave::Lanes64
        } else {
            HostWave::Lanes32
        },
        approximate_halves: false,
        link,
    }
}

/// The refusal the pipeline builder sees for the translator's `e`.
fn refused(e: &vi_shader::hlsl::Refusal) -> Refusal {
    if *e == MESH_OUTPUTS_OVER {
        Refusal::MeshOutputs
    } else {
        Refusal::Unsupported(e.to_string())
    }
}

impl HlslTranslator {
    /// The HLSL translation of `code`, not compiled.
    ///
    /// # Errors
    /// [`Refusal::NoTranslator`] for a stage `vi_shader` does not
    /// translate; [`Refusal::Unsupported`] for a container that does not
    /// parse, holds no program of the stage, or one with no translation.
    pub fn hlsl(code: &ShaderCode<'_>, options: &Options) -> Result<Translation, Refusal> {
        let wanted = hardware_stage(code.stage).ok_or(Refusal::NoTranslator)?;
        if Record::is_record(code.bytes) {
            return Self::raw(code.bytes, wanted, *options);
        }
        let container = ShaderContainer::parse(code.bytes)
            .map_err(|e| Refusal::Unsupported(format!("the container: {e}")))?;
        let program = container
            .programs
            .iter()
            .find(|p| p.stage == wanted)
            .ok_or_else(|| {
                Refusal::Unsupported(format!("a container with no {wanted:?} program"))
            })?;
        translate(program, Signatures::of(&container), options).map_err(|e| refused(&e))
    }
}

impl HlslTranslator {
    /// The HLSL translation of the raw program record `bytes`, of
    /// hardware stage `wanted`.
    fn raw(bytes: &[u8], wanted: HwStage, options: Options) -> Result<Translation, Refusal> {
        let raw = Record::decode(bytes)
            .map_err(|e| Refusal::Unsupported(format!("the raw program record: {e}")))?
            .into_program()
            .map_err(|e| Refusal::Unsupported(format!("a raw program ({e})")))?;
        if raw.program.stage != wanted {
            return Err(Refusal::Unsupported(format!(
                "a raw {:?} program as {wanted:?}",
                raw.program.stage
            )));
        }
        let outputs = raw.outputs();
        let signatures = Signatures {
            outputs: &outputs,
            ..Signatures::default()
        };
        translate(&raw.program, signatures, &options).map_err(|e| refused(&e))
    }
}

impl ShaderTranslator for HlslTranslator {
    fn translate(&self, code: &ShaderCode<'_>) -> Result<Translated, Refusal> {
        let translation = Self::hlsl(code, &options(code.link))?;
        let dxc = Dxc::shared().map_err(|e| Refusal::Compile(e.to_string()))?;
        let job = Job {
            source: &translation.source,
            entry: translation.interface.entry,
            profile: translation.interface.profile,
            arguments: Translation::compile_arguments(),
        };
        let compiled = dxc
            .compile(&job)
            .map_err(|e| Refusal::Compile(e.to_string()))?;
        Ok(Translated {
            dxil: compiled.dxil,
            interface: translation.interface,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::shader_hash;

    fn code(stage: Stage, bytes: &[u8]) -> ShaderCode<'_> {
        ShaderCode {
            stage,
            bytes,
            hash: shader_hash(bytes),
            link: Link::Rows,
        }
    }

    #[test]
    fn stages_with_no_translation_and_bad_containers_are_refused() {
        let options = Options::default();
        let bytes = b"not a shader container";
        assert_eq!(
            HlslTranslator::hlsl(&code(Stage::Geometry, bytes), &options),
            Err(Refusal::NoTranslator)
        );
        let refused = HlslTranslator::hlsl(&code(Stage::Pixel, bytes), &options);
        assert!(
            matches!(&refused, Err(Refusal::Unsupported(why)) if why.starts_with("the container")),
            "{refused:?}"
        );
        assert!(
            HlslTranslator
                .translate(&code(Stage::Compute, bytes))
                .is_err()
        );
    }

    #[test]
    fn the_hardware_stage_is_the_pipeline_stage_s() {
        assert_eq!(hardware_stage(Stage::Vertex), Some(HwStage::Vs));
        assert_eq!(hardware_stage(Stage::Mesh), Some(HwStage::Ms));
        assert_eq!(hardware_stage(Stage::Hull), None);
    }
}
