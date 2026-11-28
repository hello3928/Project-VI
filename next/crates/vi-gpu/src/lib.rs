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
//! - [`xbox`]: the D3D12.X objects the title holds (`d3d12_xs.dll`), as
//!   far as device creation and object lifetimes go, and its export table.
//!
//! What this crate does not do yet: pipelines, shaders, draws, resources
//! placed in title memory, or present.

pub mod breadcrumbs;
pub mod descriptor;
pub mod device;
pub mod dred;
mod error;
mod os;
pub mod submit;
pub mod xbox;

pub use breadcrumbs::{CommandKind, ListProgress, Marker, ShaderHashes};
pub use device::{AdapterChoice, Caps, HostDevice, PORTABLE_VIEW_DESCRIPTORS};
pub use error::{GpuError, Result};
pub use submit::{CommandPool, DeviceLostReport, Queue, Recording, Ticket};
