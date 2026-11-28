//! The D3D12.X objects the title holds, as far as device creation and
//! object lifetimes go, and `d3d12_xs.dll`'s exports.
//!
//! - `object`: the object header, reference counting, and tables whose
//!   unwritten slots log and fail.
//! - `device`: `D3D12XboxCreateDevice`, `D3D12ConfigureVirtualMemoryX`
//!   and the device object, which owns the host device.
//! - `fence`: fences; `fence_watch`: the thread that sets title events
//!   for them.
//! - `queue`: command queues and submission; `list`: command allocators
//!   and lists.
//! - `descriptor_heap`: descriptor heaps in title memory and the device
//!   methods that write descriptors; `views`: view descriptions as GFX10
//!   words.
//! - `resource`: heaps and resources over title memory; `layout`: what a
//!   resource takes; `resources`: the device's table of them.
//! - `pipeline`: root signatures, pipeline states and the thread that
//!   makes host pipelines with the installed translator
//!   ([`install_translator`]).
//! - `gpu`: what the device's children share on the host.
//! - `hle`: the console APIs of `vi-hle` the objects call.
//! - [`exports`]: the export table the resolver chain consults.
//!
//! What is not here yet: pipelines, root signatures, feature queries,
//! draws and the rest of the device's and lists' methods.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use vi_core::RateLimited;

pub(crate) mod descriptor_heap;
pub(crate) mod device;
pub mod exports;
pub(crate) mod fence;
pub(crate) mod fence_watch;
pub(crate) mod gpu;
pub(crate) mod hle;
pub(crate) mod layout;
pub(crate) mod list;
pub(crate) mod list_commands;
pub(crate) mod object;
pub(crate) mod pipeline;
pub(crate) mod queue;
pub(crate) mod resource;
pub(crate) mod resources;
#[cfg(test)]
pub(crate) mod testing;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the draw path calls it once translated programs bind descriptor tables"
    )
)]
pub(crate) mod view_maker;
pub(crate) mod views;

pub use device::CHECKED_VERSION;
pub use exports::{DLL, EXPORTS, ExportKind, GpuExport, lookup};
pub use gpu::GpuDiagnostics;

use object::{KINDS, TABLE_SLOTS};

use crate::shader::{RefuseAll, ShaderTranslator};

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
    /// The shader translator, once installed.
    translator: OnceLock<Box<dyn ShaderTranslator>>,
}

/// The crate's one process-wide value: the console has one graphics
/// device per process, and title code calls our methods with no context
/// of ours but the object.
pub(crate) static CONSOLE: Console = Console {
    device: Mutex::new(0),
    live_objects: AtomicU32::new(0),
    reported: [const { [const { AtomicBool::new(false) }; TABLE_SLOTS] }; KINDS],
    panicked: RateLimited::new("a D3D12.X method panicked; the title got its failure value"),
    translator: OnceLock::new(),
};

/// A translator was installed a second time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a shader translator is already installed")]
pub struct TranslatorInstalled;

/// Installs the translator host pipelines are made with from now on;
/// until then every shader is refused (`crate::shader::RefuseAll`).
///
/// # Errors
/// [`TranslatorInstalled`] on a second call; the first stays.
pub fn install_translator(
    translator: Box<dyn ShaderTranslator>,
) -> Result<(), TranslatorInstalled> {
    CONSOLE
        .translator
        .set(translator)
        .map_err(|_| TranslatorInstalled)
}

/// The translator in use.
pub(crate) fn translator() -> &'static dyn ShaderTranslator {
    static REFUSE: RefuseAll = RefuseAll;
    CONSOLE.translator.get().map_or(&REFUSE, |t| t.as_ref())
}

/// What the live device's host state holds, for the diagnostics line;
/// `None` while there is no device.
#[must_use]
pub fn diagnostics() -> Option<GpuDiagnostics> {
    device::live_device().map(|device| device.gpu().diagnostics())
}

/// How many D3D12.X objects the title holds now; zero once it has
/// released them all.
#[must_use]
pub fn live_objects() -> u32 {
    CONSOLE.live_objects.load(Ordering::Relaxed)
}
