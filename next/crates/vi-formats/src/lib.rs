//! The console's data formats: texture layouts and tiling, `BCPack`
//! compression, and audio codec framing.
//!
//! Every module is pure: bytes in, bytes out, no I/O (but `debug` logs of
//! what is assumed), and no allocation where a caller-provided buffer will
//! do.
//!
//! - [`desc`] and [`layout`]: what the console allocates for a texture
//!   (sizes, alignment, where each mip and slice starts, element addresses).
//! - [`swizzle`]: the GFX10 swizzle modes, their address equations, and the
//!   console GPU's configuration the pipe and bank XOR modes follow.
//! - [`copy`]: the CPU reference detiler and tiler.
//! - [`detile`]: the GPU detiling program, its constants, and its CPU
//!   model.
//! - [`bcpack`]: the `BCPack` decoder for block-compressed textures.
//! - [`zlib`]: zlib and DEFLATE decoding, as `DirectStorage` inflates.
//! - [`xma`]: the XMA2 audio frame decoder.
//! - [`opus`]: Opus packets and their decoder.

#![forbid(unsafe_code)]

pub mod bcpack;
pub mod copy;
pub mod desc;
pub mod detile;
pub mod layout;
pub mod opus;
pub mod swizzle;
pub mod xma;
pub mod zlib;

pub use copy::{LinearPitch, Subresource};
pub use desc::{
    DescError, Dimension, ElementBytes, ElementTexels, MAX_EXTENT, MAX_MIPS, Samples, SurfaceDesc,
};
pub use layout::{AccessError, Layout, MipLayout, MipTail};
pub use swizzle::{AddrConfig, MicroOrder, SwizzleMode};
