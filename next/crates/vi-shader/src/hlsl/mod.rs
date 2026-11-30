//! HLSL output: a structured, resource-traced program as HLSL source for
//! a vertex, pixel, compute or mesh shader, following the binding
//! contract (`docs/shader-abi.md`), and the [`Interface`] it declares.
//!
//! The program stays in SSA form: every value is a `uint` named after its
//! [`ValueId`] (`x12`), assigned where it is defined; phis are copies on
//! the edges into their block. Lane masks have no data form: a mask is the
//! lane's own bit ([`crate::structure::Bool`]), built from atoms that are
//! either expressions over values or `bool`s assigned where they arise
//! (`a3`). A vector op runs in every lane that reaches it; its guard picks
//! the new or the kept value, and only side effects (stores, atomics,
//! exports) sit under an `if`. Control flow is rebuilt as `if`/`else` and
//! `for (;;)` with `break` and `continue` ([`flow`]).
//!
//! Lanes: a 64-lane program on a 32-lane host runs as two 32-lane halves
//! ([`Halves`]), and a 64-lane mesh program on any host (it cannot choose
//! its wave size). Operations within a row, a quad or a half are exact;
//! those that exchange across the halves go through group-shared memory
//! where every thread of the group reaches them together, and are refused
//! elsewhere ([`Refusal::CrossHalf`]) unless
//! [`Options::approximate_halves`] lets each half act as if the other
//! were inactive. Graphics stages, and groups of at most 32 threads, use
//! one half only, which the console itself can run (a wave with half its
//! lanes), so they are exact.
//!
//! Relies on the front end ([`crate::ir`], [`crate::structure`],
//! [`crate::resource`]); does not compile (see [`crate::dxc`]).

mod barrier;
mod bools;
mod emit;
mod exits;
mod flow;
mod image;
mod interface;
mod lane_test;
mod lanes;
mod link;
mod memory;
mod outside;
mod prelude;
mod quads;
mod refusal;
mod salu;
mod spill;
mod stage;
mod text;
mod valu;
mod valu_ops;
mod wave_reach;

#[cfg(all(test, feature = "dxc"))]
mod census_tests;
#[cfg(all(test, feature = "dxc"))]
#[allow(unsafe_code, reason = "the D3D12 test host calls D3D12")]
mod gpu_host;
#[cfg(all(test, feature = "dxc"))]
mod gpu_tests;
#[cfg(all(test, feature = "dxc"))]
mod helper_tests;
#[cfg(all(test, feature = "dxc"))]
mod page_table_tests;
#[cfg(all(test, feature = "dxc"))]
mod raw_view_tests;

#[cfg(test)]
mod table_tests;
#[cfg(test)]
mod tests;

pub use interface::{
    ABI_VERSION, FIRST_PROGRAM_CONSTANT, HOST_CONSTANT_DWORDS, HostConstant, Interface,
    MAX_FIXED_SAMPLERS, MAX_USER_DATA, MeshLimits, PixelOutput, SamplerUse, Stage, TextureDim,
    UserData, UserSource, VertexInput, ViewKind, ViewUse, program_hash,
};
pub use link::{Components, Link, MAX_MESH_OUTPUT_BYTES};
pub use refusal::Refusal;

use crate::cfg::Cfg;
use crate::container::{NativeProgram, ShaderContainer, SignatureElement};
use crate::ir::{Ir, IrOptions};
use crate::isa::Program;
use crate::resource;
use crate::structure::Structured;

/// The largest HLSL source written.
pub const MAX_SOURCE_BYTES: usize = 16 << 20;
/// Host constants (`b1, space1`): eight dwords.
pub const MAX_HOST_CONSTANTS: usize = 8;
/// User-data dwords (`b0`): 32 root constants.
pub const MAX_USER_DWORDS: u8 = 32;

/// Lanes per wave on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostWave {
    /// 32 lanes (NVIDIA, Intel; AMD in wave32 mode).
    Lanes32,
    /// 64 lanes (AMD in wave64 mode).
    Lanes64,
}

/// How a 64-lane program runs on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Halves {
    /// The host has the program's wave size.
    Whole,
    /// A 32-lane host runs the console wave's lanes 0-31 only: graphics
    /// stages, and groups of at most 32 threads.
    Single,
    /// A 32-lane host runs the console wave as two halves.
    Split,
}

/// Translation options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Options {
    /// The host's wave size.
    pub host_wave: HostWave,
    /// Lets a half of a split 64-lane wave act as if the other half were
    /// inactive, instead of refusing ops that exchange across the halves.
    pub approximate_halves: bool,
    /// How the stage-to-stage parameters are laid out.
    pub link: Link,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            host_wave: HostWave::Lanes32,
            approximate_halves: false,
            link: Link::Rows,
        }
    }
}

/// The signatures of the container a program came from.
#[derive(Debug, Clone, Copy, Default)]
pub struct Signatures<'a> {
    /// `ISG1`.
    pub inputs: &'a [SignatureElement],
    /// `OSG1`.
    pub outputs: &'a [SignatureElement],
    /// `PSG1`.
    pub primitive_outputs: &'a [SignatureElement],
}

impl<'a> Signatures<'a> {
    /// The signatures of `c`.
    #[must_use]
    pub fn of(c: &'a ShaderContainer) -> Self {
        Signatures {
            inputs: &c.inputs,
            outputs: &c.outputs,
            primitive_outputs: &c.primitive_outputs,
        }
    }
}

/// A translated program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Translation {
    /// The HLSL source.
    pub source: String,
    /// What it declares.
    pub interface: Interface,
}

impl Translation {
    /// The arguments DXC compiles the source with (beside entry point and
    /// profile): HLSL 2021, f32 denormals flushed as the console's float
    /// mode does, 64-bit integers and full optimisation.
    #[must_use]
    pub fn compile_arguments() -> &'static [&'static str] {
        &["-HV", "2021", "-denorm", "ftz", "-O3", "-Qstrip_reflect"]
    }
}

/// Translates `program` (with its container's signatures) to HLSL.
///
/// # Errors
///
/// [`Refusal`] with the reason when the program, or something in it, has
/// no translation.
pub fn translate(
    program: &NativeProgram,
    signatures: Signatures<'_>,
    options: &Options,
) -> Result<Translation, Refusal> {
    let code = program.patched_code();
    let decoded = Program::decode(&code, program.wave)?;
    let cfg = Cfg::build(&decoded)?;
    let ir = Ir::build(
        &decoded,
        &cfg,
        IrOptions {
            vgprs: program.vgprs.max(1),
        },
    )?;
    let resources = resource::trace(&decoded, &ir, program.stage, &program.user_data)?;
    // Fixed samplers take free host constants first; where the program
    // then needs one they hold (a heap address), it is written again with
    // every fixed sampler in the fixed-sampler table. Where a ballot's
    // read is refused for lanes not running there, it is written again
    // with the ballot taken earlier (`outside`).
    let mut samplers_in_table = false;
    let mut early: Vec<outside::Early> = Vec::new();
    let mut last = HOST_CONSTANTS_FULL;
    for _ in 0..MAX_WRITINGS {
        let mut structured = Structured::build(&decoded, &cfg, &ir)?;
        // The emitter extends the diagrams; moving them saves copying them.
        let bools = structured.take_bools();
        let parts = emit::Parts {
            native: program,
            code: &code,
            program: &decoded,
            cfg: &cfg,
            ir: &ir,
            structured: &structured,
            resources: &resources,
            signatures,
            options: *options,
            samplers_in_table,
            early: &early,
        };
        let mut wanted = Vec::new();
        match emit::emit(&parts, bools, &mut wanted) {
            Err(e) if e == HOST_CONSTANTS_FULL && !samplers_in_table => {
                samplers_in_table = true;
                last = e;
            }
            Err(e) if !wanted.is_empty() => {
                early.extend(wanted);
                last = e;
            }
            r => return r,
        }
    }
    Err(last)
}

/// Writings of one program: each one after the first moves the fixed
/// samplers to their table, or takes more ballots early; a ballot wanted
/// once is planned from then on, so a third set of them is rarely asked.
const MAX_WRITINGS: usize = 4;

/// The refusal of a mesh program whose outputs are over
/// [`MAX_MESH_OUTPUT_BYTES`]; by rows ([`Link::Rows`]) it may fit packed for
/// its pipeline's pixel program ([`Link::Reads`]).
pub const MESH_OUTPUTS_OVER: Refusal = Refusal::Output("mesh outputs above the host's 32 KiB");

/// The refusal of a program whose host constants do not fit in dwords
/// 4-7.
pub(crate) const HOST_CONSTANTS_FULL: Refusal =
    Refusal::Descriptor("more host constants than eight");
