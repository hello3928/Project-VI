//! D3D12.X objects and command lists translated to host D3D12: descriptors
//! on use, submission without waiting, breadcrumbs for every command
//! (`docs/architecture.md`).
//!
//! - [`device`]: the host device, its adapter and capabilities, DRED.
//! - [`descriptor`]: the console's descriptor words, and the host heap
//!   that caches the ones draws reference.
//! - [`submit`]: pooled command lists and a queue that never waits.
//! - [`breadcrumbs`]: per-command markers that survive a device removal,
//!   and [`dred`] what D3D12 itself says then.
//! - [`section`]: title memory opened as heaps, where title buffers live
//!   with no copy; [`buffer`]: the seam that names a buffer's home, and
//!   the copied home where a section cannot be opened.
//! - [`shader`]: the translator seam pipelines are built through.
//! - [`xbox`]: the D3D12.X objects the title holds (`d3d12_xs.dll`):
//!   device, fences, queues, allocators, lists, descriptor heaps in title
//!   memory, heaps and resources, root signatures, pipelines; and its
//!   export table.
//!
//! What this crate does not do yet: bind the title's root arguments and
//! descriptor tables to translated programs, graphics host pipelines,
//! host textures (detiling), render targets and clears, indirect
//! execution, page mappings, or present.

pub mod binding;
pub mod breadcrumbs;
pub mod buffer;
pub mod descriptor;
pub mod device;
pub mod dred;
mod error;
mod os;
pub mod section;
pub mod shader;
pub mod submit;
pub mod xbox;

pub use breadcrumbs::{CommandKind, ListProgress, Marker, ShaderHashes};
pub use device::{AdapterChoice, Caps, HostDevice, PORTABLE_VIEW_DESCRIPTORS};
pub use error::{GpuError, Result};
pub use submit::{CommandPool, DeviceLostReport, Queue, Recording, Ticket};
