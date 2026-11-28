//! The title's process: its images as the loader would know them, its
//! main thread, its command line, and how it ends.
//!
//! **The console's contract.** The system starts a title as a process: it
//! loads the executable and its DLLs, gives the first thread each image's
//! static TLS, runs each image's TLS callbacks and each DLL's `DllMain`
//! with `DLL_PROCESS_ATTACH` (dependencies first), then the executable's
//! entry point, whose C runtime calls `exit` with what `main` returns.
//!
//! **What we do.** `vi-image` maps and binds the images; [`TitleImages`]
//! owns them, in initialisation order, with the files they came from, and
//! is the title thread setup ([`crate::TitleThreads`]):
//!
//! * its main thread ([`crate::Runtime::start_main_thread`]) attaches every
//!   image's TLS with [`TlsAttach::Process`], calls each `DllMain` with
//!   `DLL_PROCESS_ATTACH`, then the entry point; if that returns, the
//!   `DllMain`s hear `DLL_PROCESS_DETACH` (newest first) and its code is
//!   the title's exit code;
//! * every other title thread attaches through [`crate::AttachImages`].
//!
//! The loader calls (`modules`) answer from it, the command line is
//! `command_line`'s, and the ways a title ends are `exit`'s: they all end
//! in the runtime's [`ExitSignal`], which the runner waits on.
//!
//! **What is unknown.** Whether the console's main thread hears anything
//! of DLLs that fail to initialise beyond the failed start; here a
//! `DllMain` that refuses ends the title with `STATUS_DLL_INIT_FAILED`.

pub mod command_line;
pub mod exit;
pub mod late;
pub(crate) mod modules;

use std::path::{Path, PathBuf};

use vi_image::{DllReason, MappedImage, ThreadTls, TlsAttach};

use crate::threads::{AttachImages, TitleThreads};

pub use command_line::CommandLine;
pub use exit::{ABORT_EXIT_CODE, AtExit, ExitSignal, MAX_AT_EXIT, end_title};
pub use late::{LateBinding, LateDll, LateDlls, MAX_LATE_DLLS};

/// `STATUS_DLL_INIT_FAILED`: a DLL refused to initialise.
pub const DLL_INIT_FAILED: u32 = 0xC000_0142;

/// `DllMain`'s third argument when the process is ending.
const PROCESS_ENDING: usize = 1;

/// The title's images, in initialisation order (DLLs, dependencies first,
/// then the executable), and the files they came from.
#[derive(Debug)]
pub struct TitleImages {
    attach: AttachImages<Vec<MappedImage>>,
    paths: Vec<PathBuf>,
    folder: PathBuf,
    late: LateDlls,
}

impl TitleImages {
    /// The title's images: `dlls` in initialisation order and then `exe`,
    /// each with the file it was mapped from.
    ///
    /// # Safety
    ///
    /// Every image is bound, and its code may run: installing this as the
    /// title thread setup runs it.
    #[must_use]
    pub unsafe fn new(exe: (MappedImage, PathBuf), dlls: Vec<(MappedImage, PathBuf)>) -> Self {
        let folder = exe.1.parent().map(Path::to_path_buf).unwrap_or_default();
        let (mut images, mut paths): (Vec<_>, Vec<_>) = dlls.into_iter().unzip();
        images.push(exe.0);
        paths.push(exe.1);
        Self {
            attach: AttachImages::new(images),
            paths,
            folder,
            late: LateDlls::default(),
        }
    }

    /// Every image, in initialisation order.
    #[must_use]
    pub fn images(&self) -> &[MappedImage] {
        self.attach.images()
    }

    /// The executable.
    ///
    /// # Panics
    ///
    /// Never: [`Self::new`] always holds the executable, last.
    #[must_use]
    pub fn exe(&self) -> &MappedImage {
        self.images()
            .last()
            .expect("TitleImages::new puts the executable last")
    }

    /// The folder the executable came from.
    #[must_use]
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// The image whose file is called `file` (case ignored).
    #[must_use]
    pub fn find_file(&self, file: &str) -> Option<&MappedImage> {
        self.images()
            .iter()
            .zip(&self.paths)
            .find(|(image, path)| {
                modules::names_file(path, file) || image.name().eq_ignore_ascii_case(file)
            })
            .map(|(image, _)| image)
    }

    /// The image mapped at `base`, and its file.
    #[must_use]
    pub fn at_base(&self, base: usize) -> Option<(&MappedImage, &Path)> {
        self.images()
            .iter()
            .zip(&self.paths)
            .find(|(image, _)| image.base() == base)
            .map(|(image, path)| (image, path.as_path()))
    }

    /// The image `address` is in.
    #[must_use]
    pub fn containing(&self, address: usize) -> Option<&MappedImage> {
        self.images().iter().find(|image| image.contains(address))
    }

    /// The startup images, in initialisation order, for the runner to
    /// drop. The DLLs loaded at run time still loaded are unmapped first,
    /// newest first.
    #[must_use]
    pub fn into_images(self) -> Vec<MappedImage> {
        let late = self.late.take_all();
        for dll in late {
            drop(dll);
        }
        self.attach.into_inner()
    }

    /// The base of the image whose file is `file`, startup or late.
    pub(crate) fn base_of_file(&self, file: &str) -> Option<usize> {
        self.find_file(file)
            .map(MappedImage::base)
            .or_else(|| self.late.find_file(file).map(|dll| dll.image().base()))
    }

    /// Whether an image, startup or late, is mapped at `base`.
    pub(crate) fn has_base(&self, base: usize) -> bool {
        self.at_base(base).is_some() || self.late.at_base(base).is_some()
    }

    /// The file of the image at `base`, startup or late.
    pub(crate) fn path_at(&self, base: usize) -> Option<PathBuf> {
        match self.at_base(base) {
            Some((_, path)) => Some(path.to_path_buf()),
            None => self.late.at_base(base).map(|dll| dll.path().to_path_buf()),
        }
    }

    /// The name and base of the image, startup or late, `address` is in.
    pub(crate) fn name_containing(&self, address: usize) -> Option<(String, usize)> {
        match self.containing(address) {
            Some(image) => Some((image.name().to_owned(), image.base())),
            None => self
                .late
                .containing(address)
                .map(|dll| (dll.image().name().to_owned(), dll.image().base())),
        }
    }

    /// Calls `with` on the image at `base`, startup or late.
    pub(crate) fn with_image<R>(
        &self,
        base: usize,
        with: impl FnOnce(&MappedImage) -> R,
    ) -> Option<R> {
        if let Some((image, _)) = self.at_base(base) {
            return Some(with(image));
        }
        self.late.at_base(base).map(|dll| with(dll.image()))
    }

    /// Calls each DLL's `DllMain` with `DLL_PROCESS_ATTACH`, in order;
    /// on a refusal the ones before it hear `DLL_PROCESS_DETACH` and the
    /// refusing image's name is returned.
    ///
    /// # Safety
    ///
    /// The calling thread is attached to every image's TLS.
    unsafe fn attach_dlls(&self) -> Result<(), &str> {
        let images = self.images();
        for (index, image) in images.iter().enumerate() {
            // SAFETY: the caller's promise; the images are bound (`new`).
            if unsafe { image.call_dll_main(DllReason::ProcessAttach, 0) } == Some(false) {
                let before = images.get(..index).unwrap_or(&[]);
                // SAFETY: as above.
                unsafe { detach_dlls(before, 0) };
                return Err(image.name());
            }
        }
        Ok(())
    }
}

/// Calls each DLL's `DllMain` in `images` with `DLL_PROCESS_DETACH`,
/// newest first.
///
/// # Safety
///
/// As [`TitleImages::attach_dlls`].
unsafe fn detach_dlls(images: &[MappedImage], reserved: usize) {
    for image in images.iter().rev() {
        // SAFETY: the caller's promise.
        unsafe { image.call_dll_main(DllReason::ProcessDetach, reserved) };
    }
}

/// Attaches the calling thread to every image's TLS as the process's
/// first thread; `None` (logged) if one fails.
fn attach_process(images: &[MappedImage]) -> Option<Vec<ThreadTls<'_>>> {
    let mut guards = Vec::with_capacity(images.len());
    for image in images {
        // SAFETY: the images are bound (`TitleImages::new`) and outlive the
        // guards, which drop on this thread.
        match unsafe { image.attach_thread(TlsAttach::Process) } {
            Ok(guard) => guards.push(guard),
            Err(error) => {
                tracing::error!(image = image.name(), %error, "TLS attach of the main thread failed");
                return None;
            }
        }
    }
    Some(guards)
}

/// Attaches the calling new thread to each of `late` (TLS, then
/// `DLL_THREAD_ATTACH`), runs `body`, and detaches newest first.
fn run_with_late(late: &[std::sync::Arc<LateDll>], body: &mut dyn FnMut() -> u32) -> u32 {
    let mut guards = Vec::with_capacity(late.len());
    for dll in late {
        // SAFETY: the DLL is bound and initialised, and the `Arc`s keep it
        // mapped past the guards, which drop on this thread below.
        match unsafe { dll.image().attach_thread(TlsAttach::Thread) } {
            Ok(guard) => guards.push(guard),
            Err(error) => tracing::error!(image = dll.image().name(), %error, "TLS attach failed"),
        }
    }
    for dll in late {
        // SAFETY: as above; the thread is attached.
        unsafe { dll.image().call_dll_main(DllReason::ThreadAttach, 0) };
    }
    let code = body();
    for dll in late.iter().rev() {
        // SAFETY: as above.
        unsafe { dll.image().call_dll_main(DllReason::ThreadDetach, 0) };
    }
    while let Some(guard) = guards.pop() {
        drop(guard);
    }
    code
}

impl TitleThreads for TitleImages {
    fn run(&self, body: &mut dyn FnMut() -> u32) -> u32 {
        // The late DLLs loaded when the thread starts; the thread holds
        // them mapped until it ends.
        let late = self.late.snapshot();
        if late.is_empty() {
            return self.attach.run(body);
        }
        self.attach.run(&mut || run_with_late(&late, body))
    }

    fn start(&self) -> u32 {
        let code = self.run_process();
        // However the main thread got here (the entry point returned, or the
        // title could not start), the title has ended.
        if crate::runtime().exit_signal().request(code) {
            tracing::info!(
                code = format_args!("{code:#x}"),
                "the title's main thread returned"
            );
        }
        code
    }
}

impl TitleImages {
    /// The main thread's work: process attach, the entry point and, if it
    /// returns, process detach; returns the exit code.
    fn run_process(&self) -> u32 {
        let Some(mut guards) = attach_process(self.images()) else {
            return DLL_INIT_FAILED;
        };
        // SAFETY: attached above.
        if let Err(image) = unsafe { self.attach_dlls() } {
            tracing::error!(image, "DllMain refused DLL_PROCESS_ATTACH");
            return DLL_INIT_FAILED;
        }
        tracing::info!(image = self.exe().name(), "the title starts");
        // SAFETY: attached, and every DLL initialised; the title runs.
        let code = unsafe { self.exe().call_entry_point() };
        let code = code.unwrap_or_else(|| {
            tracing::error!("the executable has no entry point");
            DLL_INIT_FAILED
        });
        // The entry point returned rather than calling `exit`: the process
        // ends as the loader ends one.
        // SAFETY: still attached.
        unsafe { detach_dlls(self.images(), PROCESS_ENDING) };
        while let Some(guard) = guards.pop() {
            drop(guard);
        }
        code
    }
}
