//! The D3D12.X objects the title holds and `d3d12_xs.dll`'s exports.
//!
//! - `object`: the object header, reference counting, and tables whose
//!   unwritten slots log and fail.
//! - `device`: `D3D12XboxCreateDevice`, `D3D12ConfigureVirtualMemoryX`
//!   and the device object, which owns the host device.
//! - `fence`: fences; `fence_watch`: the thread that sets title events
//!   for them.
//! - `query`: query heaps.
//! - `queue`: command queues and submission; `list`: command allocators
//!   and lists; `list_commands`: what lists record; `buffer_states`:
//!   the states copies, resolves and indirect executions put buffers in;
//!   `topology`: the
//!   console's primitive topologies as the host numbers them;
//!   `rectangles`: the program that draws rectangle lists whole;
//!   `list_memory`: memory writes, waits and barrier groups; `list_hints`:
//!   state no host pipeline reads and hardware hints; `bind`: what a draw
//!   binds for its programs (`crate::binding`).
//! - `descriptor_heap`: descriptor heaps in title memory and the device
//!   methods that write descriptors; `views`: view descriptions as GFX10
//!   words; `view_maker`: host views of them.
//! - `resource`: heaps and resources over title memory; `layout`: what a
//!   resource takes; `resources`: the device's table of them;
//!   `page_pool`: the pages tiled resources map onto; `page_mapping`: a
//!   queue's mappings of them into tiled memory; `page_views`: the page table's views of title memory; `formats`: the
//!   console's format numbers on the host.
//! - `root_serialize`: `D3D12SerializeVersionedRootSignature`.
//! - `pipeline`: root signatures and pipeline states; `pipeline_state`:
//!   a graphics pipeline's fixed-function state; `pipeline_build`: the
//!   thread that makes host pipelines with the installed translator
//!   ([`install_translator`]); `native_pipeline`: pipelines of raw
//!   programs (machine code with register blobs), `native_state` their
//!   fixed-function state and `native_census` what becomes of them.
//! - `gpu`: what the device's children share on the host; `counters`:
//!   the ten-second line of what its pools hold; `copy_in`: the line of
//!   what copying title bytes into copied homes costs;
//!   `fixed_samplers`: the samplers programs' code fixes.
//! - [`present_trace`]: `PVI_TRACE_PRESENT`, what wrote the presented
//!   frame and why commands that would have were skipped, summed by
//!   `present_report`.
//! - [`capture`]: `PVI_CAPTURE`, the presented frame written as a PNG
//!   now and then (`capture_png`), outside the repository.
//! - `hle`: the console APIs of `vi-hle` the objects call.
//! - [`exports`]: the export table the resolver chain consults.
//!
//! What is not here yet: feature queries and the rest of the device's and
//! lists' methods (each unwritten slot logs once).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use vi_core::RateLimited;

pub(crate) mod bind;
pub(crate) mod buffer_states;
pub mod capture;
pub(crate) mod capture_png;
pub(crate) mod copy_in;
pub(crate) mod counters;
pub(crate) mod descriptor_heap;
pub(crate) mod device;
pub(crate) mod dxgi;
pub mod exports;
pub(crate) mod fence;
pub(crate) mod fence_watch;
pub(crate) mod fixed_samplers;
pub(crate) mod formats;
pub(crate) mod frame;
pub(crate) mod gpu;
pub(crate) mod hle;
pub(crate) mod image_views;
pub(crate) mod indirect;
pub(crate) mod indirect_draws;
pub(crate) mod indirect_mesh;
pub(crate) mod layout;
pub(crate) mod list;
pub(crate) mod list_commands;
pub(crate) mod list_copies;
pub(crate) mod list_hints;
pub(crate) mod list_memory;
pub(crate) mod list_output;
pub(crate) mod list_queries;
pub(crate) mod list_root;
pub(crate) mod list_upload;
pub(crate) mod native_census;
pub(crate) mod native_pipeline;
pub(crate) mod native_state;
pub(crate) mod object;
pub(crate) mod overlay;
pub(crate) mod overlay_panel;
pub(crate) mod overlay_stats;
pub(crate) mod page_mapping;
pub(crate) mod page_pool;
pub(crate) mod page_views;
pub(crate) mod pipeline;
pub(crate) mod pipeline_build;
pub(crate) mod pipeline_mesh;
pub(crate) mod pipeline_state;
pub(crate) mod present;
pub(crate) mod present_report;
pub mod present_trace;
pub(crate) mod query;
pub(crate) mod queue;
pub(crate) mod rectangles;
pub(crate) mod resource;
pub(crate) mod resources;
pub(crate) mod root_serialize;
pub(crate) mod targets;
#[cfg(test)]
pub(crate) mod test_programs;
#[cfg(test)]
pub(crate) mod testing;
pub(crate) mod textures;
pub(crate) mod topology;
pub(crate) mod vertex_tables;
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
    /// What became of the raw pipelines the title made.
    pub(crate) native: native_census::NativeCounts,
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
    native: native_census::NativeCounts::new(),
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

/// `vi-hle`'s write observer (`vi_hle::WriteObserver`): the host is about
/// to write `len` bytes of title memory at `address` for the title (a
/// file read), so the textures over it are uploaded again at their next
/// use. Installed when the device is made, unless one is installed
/// already; a runner that installs its own calls this from it.
pub fn title_written(address: usize, len: usize) {
    if let Some(device) = device::live_device() {
        device.gpu().note_title_write(address as u64, len as u64);
    }
}

/// Writes the last frame read back for [`capture`] (when it is on) as
/// `exit.png`, waiting up to [`capture::EXIT_WAIT`]; whether it was
/// written. A runner calls it when the title has ended.
#[must_use]
pub fn write_exit_capture() -> bool {
    device::live_device()
        .and_then(|device| {
            device
                .gpu()
                .capture()
                .map(|c| c.write_last(capture::EXIT_WAIT))
        })
        .unwrap_or(false)
}

/// How many D3D12.X objects the title holds now; zero once it has
/// released them all.
#[must_use]
pub fn live_objects() -> u32 {
    CONSOLE.live_objects.load(Ordering::Relaxed)
}
