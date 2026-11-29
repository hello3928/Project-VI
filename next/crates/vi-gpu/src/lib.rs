//! D3D12.X objects and command lists translated to host D3D12: descriptors
//! on use, submission without waiting, breadcrumbs for every command
//! (`docs/architecture.md`).
//!
//! - [`device`]: the host device, its adapter and capabilities, DRED;
//!   [`debug_layer`] the D3D12 debug layer and GPU-based validation, and
//!   their messages in our log.
//! - [`descriptor`]: the console's descriptor words, and the host heap
//!   that caches the ones draws reference.
//! - [`submit`]: pooled command lists and a queue that never waits.
//! - [`breadcrumbs`]: per-command markers that survive a device removal,
//!   and [`dred`] what D3D12 itself says then.
//! - [`section`]: title memory opened as heaps, where title buffers live
//!   with no copy; [`buffer`]: the seam that names a buffer's home, and
//!   the copied home where a section cannot be opened.
//! - [`texture`]: host textures, detiled from title memory and again when
//!   it changes: by [`detile`], the GPU pass, where the memory is a
//!   section open for a title buffer, else on the CPU; [`widen`] the
//!   texels of the ones the host holds in a wider format.
//! - [`shader`]: the translator seam pipelines are built through, and
//!   [`hlsl_translator`] the translator runners install (`vi_shader` and
//!   DXC); and
//!   [`binding`]: the binding contract's GPU side (the interface a
//!   translation declares, the fixed root signatures, user data, slot and
//!   page tables).
//! - `window`: the window frames are presented to; [`timing`] the GPU side
//!   of the frame breakdown `PVI_FRAME_TIMING` turns on.
//! - [`xbox`]: the D3D12.X objects the title holds (`d3d12_xs.dll`):
//!   device and its DXGI side, fences, queues and presents, allocators,
//!   lists, descriptor heaps in title memory, heaps and resources, root
//!   signatures, pipelines, command signatures, the frame clock; and its
//!   export table.
//!
//! What this crate does not do yet: page mapping batches, mesh pipelines,
//! overlay planes, queries, wait-on-memory and bottom-of-pipe writes,
//! copies between textures, GPU detiling of textures in memory no title
//! buffer has opened, and copying GPU writes of textures back to title
//! memory (`docs/textures.md`).

pub mod binding;
pub mod breadcrumbs;
pub mod buffer;
pub mod debug_layer;
pub mod descriptor;
pub mod detile;
pub mod device;
pub mod dred;
mod error;
pub mod hlsl_translator;
mod os;
pub mod paged;
pub mod section;
pub mod shader;
pub mod submit;
pub mod texture;
pub mod timing;
pub mod widen;
mod window;
pub mod xbox;

pub use breadcrumbs::{CommandKind, ListProgress, Marker, ShaderHashes};
pub use debug_layer::{DebugCounts, DebugOptions};
pub use device::{
    AdapterChoice, Caps, DXGI_FORMATS, HostDevice, PORTABLE_VIEW_DESCRIPTORS, TextureFormats,
};
pub use error::{GpuError, Result};
pub use hlsl_translator::HlslTranslator;
pub use submit::{CommandPool, DeviceLostReport, Queue, Recording, Ticket};
