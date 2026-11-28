//! The D3D12.X objects the title holds, as far as device creation and
//! object lifetimes go, and `d3d12_xs.dll`'s exports.
//!
//! - `object`: the object header, reference counting, and tables whose
//!   unwritten slots log and fail.
//! - `device`: `D3D12XboxCreateDevice`, `D3D12ConfigureVirtualMemoryX`
//!   and the device object, which owns the host device.
//! - `fence`: fences, the first device children.
//! - [`exports`]: the export table the resolver chain consults.
//!
//! What is not here yet: queues, allocators, lists, heaps, resources,
//! descriptor creation, pipelines, root signatures, feature queries and
//! the rest of the device's methods.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use vi_core::RateLimited;

pub(crate) mod device;
pub mod exports;
pub(crate) mod fence;
pub(crate) mod object;

pub use device::CHECKED_VERSION;
pub use exports::{DLL, EXPORTS, ExportKind, GpuExport, lookup};

use object::{KINDS, TABLE_SLOTS};

/// What the title's graphics objects share across the process.
pub(crate) struct Console {
    /// The live device object's address, 0 for none.
    pub(crate) device: Mutex<usize>,
    /// Objects handed to the title and not yet destroyed.
    pub(crate) live_objects: AtomicU32,
    /// Which unwritten slots have been logged, per kind.
    pub(crate) reported: [[AtomicBool; TABLE_SLOTS]; KINDS],
    /// A method that panicked.
    pub(crate) panicked: RateLimited,
}

/// The crate's one process-wide value: the console has one graphics
/// device per process, and title code calls our methods with no context
/// of ours but the object.
pub(crate) static CONSOLE: Console = Console {
    device: Mutex::new(0),
    live_objects: AtomicU32::new(0),
    reported: [const { [const { AtomicBool::new(false) }; TABLE_SLOTS] }; KINDS],
    panicked: RateLimited::new("a D3D12.X method panicked; the title got its failure value"),
};

/// How many D3D12.X objects the title holds now; zero once it has
/// released them all.
#[must_use]
pub fn live_objects() -> u32 {
    CONSOLE.live_objects.load(Ordering::Relaxed)
}
