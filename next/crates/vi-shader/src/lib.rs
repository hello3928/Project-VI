//! Console GPU (RDNA 2, GFX10) shader code to HLSL: decode, SSA IR,
//! structuring, resource tracing and HLSL output, one stage per module.
//!
//! The front end so far:
//!
//! - [`container`]: the console shader container and the native programs
//!   it carries ([`container::NativeProgram`]);
//! - [`isa`]: GFX10 instruction words to typed instructions, and their
//!   text;
//! - [`cfg`]: basic blocks, reverse post-order and dominators.
//!
//! Everything here reads untrusted input: sizes and counts are checked
//! against named limits, and malformed data is an error, never a panic.

#![forbid(unsafe_code)]

pub mod cfg;
pub mod container;
pub mod isa;

#[cfg(test)]
mod oracle_tests;
#[cfg(test)]
mod pack_tests;
