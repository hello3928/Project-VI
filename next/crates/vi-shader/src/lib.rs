//! Console GPU (RDNA 2, GFX10) shader code to HLSL: decode, SSA IR,
//! structuring, resource tracing and HLSL output, one stage per module.
//!
//! The front end so far:
//!
//! - [`container`]: the console shader container and the native programs
//!   it carries ([`container::NativeProgram`]);
//! - [`isa`]: GFX10 instruction words to typed instructions, and their
//!   text;
//! - [`cfg`]: basic blocks, reverse post-order and dominators;
//! - [`ir`]: SSA form over the graph, every register dword a value;
//! - [`structure`]: EXEC made explicit, the program as one lane runs it;
//! - [`resource`]: where each descriptor and scalar address comes from.
//!
//! Everything here reads untrusted input: sizes and counts are checked
//! against named limits, and malformed data is an error, never a panic.

// Unsafe code is forbidden, except in the DXC wrapper (`dxc`), which
// loads Microsoft's compiler DLLs and calls their COM interfaces. With
// the `dxc` feature off, the crate forbids it outright.
#![cfg_attr(not(feature = "dxc"), forbid(unsafe_code))]
#![cfg_attr(feature = "dxc", deny(unsafe_code))]

pub mod cfg;
pub mod container;
#[cfg(feature = "dxc")]
#[allow(
    unsafe_code,
    reason = "loads the DXC DLLs and calls their COM interfaces"
)]
pub mod dxc;
pub mod hlsl;
pub mod ir;
pub mod isa;
pub mod resource;
pub mod structure;

#[cfg(test)]
mod asm;

#[cfg(test)]
mod oracle_tests;
#[cfg(test)]
mod pack_tests;
#[cfg(test)]
mod stage_census_tests;
