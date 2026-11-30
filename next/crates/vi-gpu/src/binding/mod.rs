//! The GPU side of the shader binding contract
//! (`next/docs/shader-abi.md`): what a translated program declares, the
//! fixed root signatures it is bound with, and the tables and memory a
//! draw binds.
//!
//! - [`interface`]: `vi_shader::Interface`, which both sides use, and
//!   what this crate needs of it.
//! - [`root`]: the fixed root signatures, one per stage set.
//! - [`user_data`]: the title's root arguments, and the user data (`b0`)
//!   assembled from them.
//! - [`ring`]: where graphics user data is written for each draw.
//! - [`vertex_table`]: the vertex buffer table vertex programs fetch
//!   through, from the buffers a list sets.
//! - [`page_table`]: title pages to raw views of the memory holding them.
//! - [`mapped`]: the CPU-written buffers the GPU reads these from.
//!
//! The per-draw binding itself, which needs the title's objects, is
//! `crate::xbox::bind`.

pub mod interface;
pub mod mapped;
pub mod page_table;
pub mod ring;
pub mod root;
pub mod user_data;
pub mod vertex_table;

pub use interface::{
    ABI_VERSION, Components, HOST_CONSTANT_DWORDS, HostConstant, Interface, MAX_USER_DATA,
    ProgramStage, SamplerUse, UserData, UserSource, VertexInput, ViewKind, ViewUse,
};
pub use root::{RootSignatures, StageSet};
