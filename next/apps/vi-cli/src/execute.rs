//! `pvi-next run --execute`: runs the mapped and bound title until it ends
//! (milestone M3).
//!
//! Before any title code runs, the process is set up as the console sets
//! up a title's: the crash reporter (`crashes.log` in the title's data
//! folder) knows every image, the virtual drives are mounted, the title's
//! allocation hooks (`__XMemAllocationHooks__`) and its command line are
//! installed, timers are fine-grained, the shader translator
//! (`vi_gpu::HlslTranslator`) is installed, and the images are the runtime's
//! title thread setup, so every thread the title makes gets their TLS.
//! The title's main thread then starts with the executable's stack size:
//! TLS callbacks and `DllMain`s for process attach, then the entry point
//! (`vi_hle::TitleImages`). A DLL the title loads at run time is bound as
//! the startup ones are ([`RunnerBinding`]): `vi-hle`, our D3D12.X, then
//! the title's DLLs, and the crash reporter learns of it.
//!
//! This thread waits for the title to end, which only it or the user
//! decides: the title by ending its process (`exit`, `ExitProcess`, its
//! entry point returning), the user with Ctrl+C. Then it tears down in
//! order: waits are ended, the title's threads get [`THREADS_DEADLINE`] to
//! finish, and if all have, the hooks are removed and the images unmapped
//! (newest first), with counts. Title threads still running keep the
//! images mapped: the process ends with them, as a process does.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use vi_image::{Resolution, UnresolvedHandler};

use anyhow::{Context, Result};
use vi_hle::memory::HookTable;
use vi_hle::time::ConsoleTimers;
use vi_hle::{CommandLine, Runtime, TitleImages};
use vi_image::pe::ImportSymbol;
use vi_image::{CrashReporter, ExportAddress, MappedImage, UnresolvedImport};

use crate::run::Bound;

/// The export through which the title routes its allocations.
const ALLOCATION_HOOKS: &str = "__XMemAllocationHooks__";

/// How long the title's threads get to end once the title has.
pub const THREADS_DEADLINE: Duration = Duration::from_secs(5);

/// How often the waiting runner logs the title's counts.
const STATUS_INTERVAL: Duration = Duration::from_secs(10);

/// The least and most stack the main thread gets.
const MIN_STACK: usize = 1 << 20;
const MAX_STACK: usize = 1 << 30;

/// `STATUS_CONTROL_C_EXIT`: the user ended the title.
pub const INTERRUPTED_EXIT_CODE: u32 = 0xC000_013A;

/// `STATUS_NOT_IMPLEMENTED`: the title called an unresolved import under
/// `--unimplemented trap`.
pub const TRAPPED_EXIT_CODE: u32 = 0xC000_0002;

/// How the title's process ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ending {
    /// The title's exit code.
    pub code: u32,
    /// Whether every title thread had ended and everything was released.
    pub clean: bool,
}

/// What DLLs the title loads at run time are bound with: our D3D12.X
/// after `vi-hle`, the runner's unresolved-import handler, and the crash
/// reporter, which learns of each.
#[derive(Debug)]
struct RunnerBinding {
    crash: Arc<CrashReporter>,
    handler: UnresolvedHandler,
}

impl vi_hle::LateBinding for RunnerBinding {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        crate::run::gpu_export(dll, symbol)
    }

    fn unresolved(&self) -> UnresolvedHandler {
        self.handler
    }

    fn mapped(&self, image: &MappedImage) {
        if let Err(error) = self.crash.add_image(image) {
            tracing::warn!(image = image.name(), %error, "the crash reporter cannot name this DLL");
        }
    }

    fn unmapped(&self, base: usize) {
        self.crash.remove_module(base);
    }
}

/// Runs the bound title until it ends; returns how it ended. `handler` is
/// what a call to an import nobody provides runs, in DLLs loaded later
/// too.
///
/// # Errors
/// When the configuration, the crash log, the drives or the main thread
/// cannot be set up; then no title code has run.
pub fn execute(
    bound: Bound,
    arguments: &[std::ffi::OsString],
    handler: UnresolvedHandler,
) -> Result<Ending> {
    let exe_path = std::path::absolute(&bound.exe.1).context("the executable's path")?;
    let title = title_folder(&exe_path)?;
    let config = vi_core::Config::load()?;
    let data = config.data_subdir(&title)?;
    let crash_log = data.join("crashes.log");
    let crash = CrashReporter::install(&crash_log)
        .with_context(|| format!("crash log {}", crash_log.display()))?;
    let crash = Arc::new(crash);
    println!("crash log      {}", crash_log.display());
    let images = title_images(bound, &exe_path, &crash)?;
    images.late().set_binding(Arc::new(RunnerBinding {
        crash: Arc::clone(&crash),
        handler,
    }));
    vi_hle::install_drives(&config, &title)?;
    let rt = vi_hle::runtime();
    install_hooks(rt, images.exe())?;
    rt.set_command_line(CommandLine::new(&exe_path, arguments))?;
    let timers = ConsoleTimers::start();
    let stack = stack_size(images.exe());
    rt.set_title_images(Arc::clone(&images))?;
    crate::interrupt::install()?;
    if vi_gpu::xbox::install_translator(Box::new(vi_gpu::HlslTranslator)).is_err() {
        tracing::debug!("a shader translator is installed already");
    }
    let main = rt.start_main_thread(stack)?;
    println!("started        main thread, {} KiB of stack", stack >> 10);
    let profiler = crate::profile::Profiler::start();
    let code = wait_for_end(rt);
    drop(profiler);
    println!("title ended    code {code:#x}");
    crash.note(&format!(
        "title ended with code {code:#x}; teardown follows"
    ));
    if vi_gpu::xbox::write_exit_capture() {
        println!("captured       the last frame read back");
    }
    let clean = tear_down(rt, images, &crash);
    drop((main, timers, crash));
    Ok(Ending { code, clean })
}

/// The name of the title's folders under the data directory: its
/// executable's file stem.
fn title_folder(exe: &Path) -> Result<String> {
    exe.file_stem()
        .and_then(|stem| stem.to_str())
        .map(str::to_owned)
        .context("an executable name that is not Unicode")
}

/// The bound images as the runtime's [`TitleImages`], each named to the
/// crash reporter.
fn title_images(bound: Bound, exe: &Path, crash: &CrashReporter) -> Result<Arc<TitleImages>> {
    let Bound {
        exe: (image, _),
        dlls,
    } = bound;
    for module in dlls.iter().map(|(image, _)| image).chain([&image]) {
        crash.add_image(module)?;
    }
    // SAFETY: every image is bound (`map_and_bind`), and running it is
    // what `--execute` asks for.
    let images = unsafe { TitleImages::new((image, PathBuf::from(exe)), dlls) };
    Ok(Arc::new(images))
}

/// Installs the executable's allocation hook table, if it exports one.
fn install_hooks(rt: &Runtime, exe: &MappedImage) -> Result<()> {
    let symbol = ImportSymbol::Name {
        hint: 0,
        name: ALLOCATION_HOOKS.into(),
    };
    let Some(ExportAddress::Address(address)) = exe.export(&symbol) else {
        println!("alloc hooks    none");
        return Ok(());
    };
    anyhow::ensure!(
        address % 8 == 0 && exe.contains(address + 15),
        "{ALLOCATION_HOOKS} is not two pointers inside the executable"
    );
    // SAFETY: two aligned pointers inside the executable, which stays
    // mapped until `tear_down` clears the table.
    let table = unsafe { HookTable::new(address) };
    rt.memory().set_allocation_hook_table(table)?;
    println!("alloc hooks    {}+{:#x}", exe.name(), address - exe.base());
    Ok(())
}

/// The main thread's stack: what the executable asks for, within bounds.
fn stack_size(exe: &MappedImage) -> usize {
    usize::try_from(exe.info().stack_reserve)
        .unwrap_or(MAX_STACK)
        .clamp(MIN_STACK, MAX_STACK)
}

/// Waits until the title ends, logging its counts now and then. Only the
/// title or the user ends the wait.
fn wait_for_end(rt: &Runtime) -> u32 {
    loop {
        if let Some(code) = rt.exit_signal().wait(STATUS_INTERVAL) {
            return code;
        }
        log_status(rt);
    }
}

/// One line of the title's counts.
fn log_status(rt: &Runtime) {
    let handles = rt.stats();
    let memory = rt.memory().stats();
    let threads = rt.live_threads().reap();
    tracing::info!(
        threads,
        handles = handles.open_handles,
        peak_handles = handles.peak_handles,
        heap_blocks = memory.heap_blocks,
        heap_mib = memory.heap_bytes >> 20,
        views = memory.console.views,
        peak_views = memory.console.peak_views,
        refused_views = memory.console.refused_views,
        retried_faults = memory.console.retried_faults,
        unresolved_calls = unresolved_calls(rt),
        "title running"
    );
    if vi_core::timing::enabled() {
        log_timing();
    }
}

/// How many console API exports the timing line names.
const TOP_EXPORTS: usize = 16;

/// The frame breakdown `PVI_FRAME_TIMING` turns on: the GPU side's lines
/// (`vi_gpu::timing`), then the console API exports that took longest
/// since the last line.
fn log_timing() {
    vi_gpu::timing::report();
    let exports = vi_hle::EXPORT_TIMES.take_top::<TOP_EXPORTS>(0);
    tracing::info!(
        calls = exports.all().count,
        ms = format_args!("{:.1}", exports.all().millis()),
        "console exports (count/ms/longest ms): {exports}"
    );
}

/// Calls the title made to unresolved imports so far.
fn unresolved_calls(rt: &Runtime) -> u64 {
    rt.title_images().map_or(0, |images| {
        images
            .images()
            .iter()
            .flat_map(MappedImage::unresolved_calls)
            .map(|(_, calls)| calls)
            .sum()
    })
}

/// Ends waits, gives the title's threads [`THREADS_DEADLINE`] to end, and
/// if they all have, removes the hooks and unmaps the images; returns
/// whether it got that far.
fn tear_down(rt: &Runtime, images: Arc<TitleImages>, crash: &CrashReporter) -> bool {
    rt.shut_down();
    report_unresolved(&images);
    let alive = rt.live_threads().wait_for_none(THREADS_DEADLINE);
    if alive > 0 {
        println!("teardown       {alive} title threads still run: the images stay mapped");
        log_counts(rt, crash);
        return false;
    }
    if let Err(alive) = rt.clear_title() {
        println!("teardown       {alive} title threads started late: the images stay mapped");
        return false;
    }
    rt.memory().clear_allocation_hook_table();
    rt.gdk().release();
    let Some(images) = Arc::into_inner(images) else {
        println!("teardown       the images are still referenced: they stay mapped");
        return false;
    };
    let mut images = images.into_images();
    let (count, tls) = (
        images.len(),
        images.iter().map(MappedImage::tls_threads).sum::<usize>(),
    );
    while let Some(image) = images.pop() {
        crash.remove_module(image.base());
        drop(image);
    }
    println!("unmapped       {count} images, {tls} TLS blocks with them");
    log_counts(rt, crash);
    true
}

/// The unresolved imports the title called, with their call counts.
fn report_unresolved(images: &TitleImages) {
    for image in images.images() {
        for (import, calls) in image.unresolved_calls().filter(|(_, calls)| *calls > 0) {
            println!(
                "unresolved     {}: {}!{} called {calls} times",
                image.name(),
                import.dll,
                import.symbol
            );
        }
    }
}

/// What the runtime and the crash reporter hold now.
fn log_counts(rt: &Runtime, crash: &CrashReporter) {
    let handles = rt.stats();
    let memory = rt.memory().stats();
    let (reports, unreported) = crash.counts();
    let gdk = rt.gdk().stats();
    println!(
        "gdk            {} task queues, {} callbacks waiting ({} delayed), {} async calls, \
         {} async work scheduled",
        gdk.queues,
        gdk.pending_callbacks,
        gdk.delayed_callbacks,
        gdk.async_calls,
        gdk.scheduled_work,
    );
    println!(
        "counts         {} title handles open (peak {}), {} heap blocks ({} bytes), \
         {} at-exit functions, {reports} crash reports ({unreported} more not written)",
        handles.open_handles,
        handles.peak_handles,
        memory.heap_blocks,
        memory.heap_bytes,
        rt.at_exit().len(),
    );
}

/// The `--unimplemented trap` handler: logs the import and ends the title
/// with [`TRAPPED_EXIT_CODE`].
pub fn trap(import: &UnresolvedImport, _previous_calls: u64) -> u64 {
    tracing::error!(
        dll = %import.dll,
        symbol = %import.symbol,
        "unresolved import called: the title stops (--unimplemented trap)"
    );
    vi_hle::end_title(vi_hle::runtime(), TRAPPED_EXIT_CODE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_is_known_by_its_executable_stem() {
        let exe = Path::new(r"C:\games\title folder\game_main.exe");
        assert_eq!(title_folder(exe).unwrap(), "game_main");
    }
}
