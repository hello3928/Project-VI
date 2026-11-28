//! The state the exports share: the title's handle table, its virtual
//! drives, its images and threads, the hooks other crates install, the
//! signal the title ends with, and the shutdown signal.
//!
//! The process has one [`Runtime`], made on first use ([`runtime`]); it is
//! the crate's only global. Every export reads it and passes it on, and
//! everything below the exports takes a `&Runtime`, so tests make their own
//! and count what they open without seeing other tests' handles.

use std::os::windows::io::OwnedHandle;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use vi_core::RateLimited;
use windows_sys::Win32::Foundation::{HANDLE, INVALID_HANDLE_VALUE};

use crate::audio::AudioHw;
use crate::error::HleError;
use crate::files::crt::Crt;
use crate::files::drives::DriveMap;
use crate::gdk::Gdk;
use crate::handles::{HandleTable, MAX_TITLE_HANDLES, TitleHandle};
use crate::input::InputHub;
use crate::memory::TitleMemory;
use crate::net::Network;
use crate::objects::{KernelObject, Kinds, ObjectKind};
use crate::process::{AtExit, CommandLine, ExitSignal, TitleImages};
use crate::storage::{Codecs, Storage, TablesSource};
use crate::threads::{CoreMap, LiveThreads, TitleThreads};

/// Called with a title buffer's address and length before the host writes
/// into it on the title's behalf (a file read), so memory the GPU caches
/// (textures) can be marked as changed.
pub type WriteObserver = fn(address: usize, len: usize);

/// A hook was installed a second time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the {0} hook is already installed")]
pub struct AlreadyInstalled(pub &'static str);

/// How full the handle table is, for the diagnostics line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    /// Title handles open now.
    pub open_handles: usize,
    /// The most open at once.
    pub peak_handles: usize,
    /// The ceiling.
    pub max_handles: usize,
}

/// A title handle could not be made because the table is full.
static TABLE_FULL: RateLimited =
    RateLimited::new("the title handle table is full; a create failed");

/// The state the exports share.
#[derive(Debug)]
pub struct Runtime {
    handles: HandleTable<KernelObject>,
    drives: RwLock<Arc<DriveMap>>,
    title_threads: RwLock<Option<Arc<dyn TitleThreads>>>,
    title_images: RwLock<Option<Arc<TitleImages>>>,
    live_threads: Arc<LiveThreads>,
    exit: ExitSignal,
    at_exit: AtExit,
    command_line: OnceLock<CommandLine>,
    write_observer: OnceLock<WriteObserver>,
    shutdown: AtomicBool,
    cores: CoreMap,
    crt: OnceLock<Option<Crt>>,
    memory: TitleMemory,
    audio: OnceLock<Arc<AudioHw>>,
    input: OnceLock<Arc<InputHub>>,
    net: OnceLock<Network>,
    storage: OnceLock<Arc<Storage>>,
    gdk: OnceLock<Gdk>,
}

/// The process's runtime, made on first use with no drives mounted.
pub fn runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(Runtime::new)
}

impl Default for Runtime {
    fn default() -> Self {
        Self::new()
    }
}

impl Runtime {
    /// A runtime with [`MAX_TITLE_HANDLES`] handle slots and no drives.
    #[must_use]
    pub fn new() -> Self {
        Self::with_handle_capacity(MAX_TITLE_HANDLES)
    }

    /// A runtime with `capacity` handle slots (at most
    /// [`MAX_TITLE_HANDLES`]) and no drives.
    #[must_use]
    pub fn with_handle_capacity(capacity: usize) -> Self {
        Self {
            handles: HandleTable::with_capacity(capacity),
            drives: RwLock::new(Arc::new(DriveMap::empty())),
            title_threads: RwLock::new(None),
            title_images: RwLock::new(None),
            live_threads: Arc::new(LiveThreads::default()),
            exit: ExitSignal::default(),
            at_exit: AtExit::default(),
            command_line: OnceLock::new(),
            write_observer: OnceLock::new(),
            shutdown: AtomicBool::new(false),
            cores: CoreMap::for_host(),
            crt: OnceLock::new(),
            memory: TitleMemory::default(),
            audio: OnceLock::new(),
            input: OnceLock::new(),
            net: OnceLock::new(),
            storage: OnceLock::new(),
            gdk: OnceLock::new(),
        }
    }

    /// Replaces the virtual drives; calls already translating a path finish
    /// with the old ones.
    pub fn set_drives(&self, drives: DriveMap) {
        let mut current = self.drives.write().unwrap_or_else(PoisonError::into_inner);
        *current = Arc::new(drives);
    }

    /// The virtual drives now.
    #[must_use]
    pub fn drives(&self) -> Arc<DriveMap> {
        let current = self.drives.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(&current)
    }

    /// Installs what every title thread created from now on runs around
    /// the title's code (its static TLS, through [`crate::AttachImages`]).
    ///
    /// # Errors
    ///
    /// [`AlreadyInstalled`] on a second call; the first stays.
    pub fn set_title_threads(&self, setup: Arc<dyn TitleThreads>) -> Result<(), AlreadyInstalled> {
        let mut current = self
            .title_threads
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if current.is_some() {
            return Err(AlreadyInstalled("title thread"));
        }
        *current = Some(setup);
        Ok(())
    }

    /// The title thread setup, if installed.
    #[must_use]
    pub fn title_threads(&self) -> Option<Arc<dyn TitleThreads>> {
        let current = self
            .title_threads
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        current.clone()
    }

    /// Installs the title's images: the title thread setup, and what the
    /// loader calls (`GetModuleHandle`, `GetProcAddress`, ...) answer from.
    ///
    /// # Errors
    ///
    /// [`AlreadyInstalled`] if a title thread setup or images are installed.
    pub fn set_title_images(&self, images: Arc<TitleImages>) -> Result<(), AlreadyInstalled> {
        self.set_title_threads(Arc::clone(&images) as Arc<dyn TitleThreads>)?;
        let mut current = self
            .title_images
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        *current = Some(images);
        Ok(())
    }

    /// The title's images, if installed.
    #[must_use]
    pub fn title_images(&self) -> Option<Arc<TitleImages>> {
        let current = self
            .title_images
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        current.clone()
    }

    /// Removes the title thread setup and the images, once no title thread
    /// runs: threads made from now on run without them, and the title's
    /// `atexit` registrations are forgotten.
    ///
    /// # Errors
    ///
    /// The number of title threads still alive, which keep them installed.
    pub fn clear_title(&self) -> Result<(), usize> {
        let alive = self.live_threads.reap();
        if alive > 0 {
            return Err(alive);
        }
        let setup = self
            .title_threads
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let images = self
            .title_images
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        drop((setup, images));
        let forgotten = self.at_exit.forget();
        if forgotten > 0 {
            tracing::info!(forgotten, "at-exit functions not run");
        }
        Ok(())
    }

    /// Starts the title's main thread with `stack_size` bytes of stack
    /// reserved: it runs the installed setup's [`TitleThreads::start`].
    /// Returns a handle that waits for it.
    ///
    /// # Errors
    ///
    /// [`HleError`] if the host cannot make the thread or the live list is
    /// full.
    pub fn start_main_thread(&self, stack_size: usize) -> Result<OwnedHandle, HleError> {
        crate::threads::spawn_main(self, stack_size)
    }

    /// The title threads that are alive.
    #[must_use]
    pub fn live_threads(&self) -> &Arc<LiveThreads> {
        &self.live_threads
    }

    /// The signal the title ends with.
    #[must_use]
    pub const fn exit_signal(&self) -> &ExitSignal {
        &self.exit
    }

    /// What the C runtime's `exit` runs.
    #[must_use]
    pub const fn at_exit(&self) -> &AtExit {
        &self.at_exit
    }

    /// Sets the title's command line.
    ///
    /// # Errors
    ///
    /// [`AlreadyInstalled`] once one is set, or read (which sets our own
    /// process's).
    pub fn set_command_line(&self, line: CommandLine) -> Result<(), AlreadyInstalled> {
        self.command_line
            .set(line)
            .map_err(|_| AlreadyInstalled("command line"))
    }

    /// The title's command line; our process's if none was set.
    pub fn command_line(&self) -> &CommandLine {
        self.command_line.get_or_init(CommandLine::of_this_process)
    }

    /// Installs the observer of host writes into title memory.
    ///
    /// # Errors
    ///
    /// [`AlreadyInstalled`] on a second call; the first observer stays.
    pub fn set_write_observer(&self, observer: WriteObserver) -> Result<(), AlreadyInstalled> {
        self.write_observer
            .set(observer)
            .map_err(|_| AlreadyInstalled("write observer"))
    }

    /// Tells the observer, if any, that the host is about to write `len`
    /// bytes at `address` for the title.
    pub(crate) fn will_write(&self, address: usize, len: usize) {
        if let Some(observer) = self.write_observer.get() {
            observer(address, len);
        }
    }

    /// Ends every title wait in progress or to come with
    /// `ERROR_SHUTDOWN_IN_PROGRESS`.
    pub fn shut_down(&self) {
        self.shutdown.store(true, Ordering::Release);
    }

    /// Whether [`Runtime::shut_down`] was called.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    /// The map from console processors to host processors.
    #[must_use]
    pub const fn cores(&self) -> &CoreMap {
        &self.cores
    }

    /// The audio hardware ([`crate::audio`]), made on first use.
    pub fn audio(&self) -> &Arc<AudioHw> {
        self.audio.get_or_init(|| Arc::new(AudioHw::new()))
    }

    /// The `GameInput` hub ([`crate::input`]), made on first use; polling the
    /// host's devices starts with it.
    pub fn input(&self) -> &Arc<InputHub> {
        self.input.get_or_init(InputHub::start)
    }

    /// The offline network ([`crate::net`]), made on first use.
    pub fn net(&self) -> &Network {
        self.net.get_or_init(Network::new)
    }

    /// `DirectStorage` ([`crate::storage`]), made on first use with its
    /// seams installed: `vi-formats`' zlib and `BCPack` (the tables read
    /// from the user's files at the first `BCPack` request) and this
    /// runtime's physical pages.
    pub fn storage(&self) -> &Arc<Storage> {
        self.storage.get_or_init(|| {
            let codecs = Arc::new(Codecs::new(TablesSource::UserFiles));
            Arc::new(Storage::with_seams(codecs, self.memory.page_writer()))
        })
    }

    /// The GDK runtime ([`crate::gdk`]), made on first use.
    pub fn gdk(&self) -> &Gdk {
        self.gdk.get_or_init(Gdk::default)
    }

    /// The handle table's counters.
    #[must_use]
    pub fn stats(&self) -> Stats {
        Stats {
            open_handles: self.handles.open_count(),
            peak_handles: self.handles.peak(),
            max_handles: self.handles.capacity(),
        }
    }

    /// The title's memory.
    #[must_use]
    pub const fn memory(&self) -> &TitleMemory {
        &self.memory
    }

    /// The handle table.
    pub(crate) const fn handles(&self) -> &HandleTable<KernelObject> {
        &self.handles
    }

    /// The host C runtime's functions, resolved on first use.
    pub(crate) fn crt(&self) -> Option<&Crt> {
        self.crt.get_or_init(Crt::resolve).as_ref()
    }

    /// Gives `object` a title handle. On failure the object, and the host
    /// handle it owns, is released.
    pub(crate) fn adopt(&self, object: KernelObject) -> Result<HANDLE, HleError> {
        match self.handles.insert(object) {
            Ok(handle) => Ok(handle.raw() as HANDLE),
            Err(error) => {
                TABLE_FULL.hit();
                Err(error.into())
            }
        }
    }

    /// The host handle `handle` stands for: a title handle of one of
    /// `kinds`, or a host value, passed through.
    pub(crate) fn host_ref(&self, handle: HANDLE, kinds: Kinds) -> Result<HostRef, HleError> {
        let Some(title) = TitleHandle::from_raw(handle as usize) else {
            return Ok(HostRef::Host(handle));
        };
        let object = self.handles.get(title)?;
        if !kinds.contains(object.kind()) {
            return Err(HleError::WrongKind {
                found: object.kind(),
            });
        }
        Ok(HostRef::Title(object))
    }

    /// Calls `call` with the host handle `handle` stands for, kept alive for
    /// the call; `failure`, with the error as the last error, if `handle`
    /// is a title handle that is stale or not one of `kinds`.
    pub(crate) fn with_host<R>(
        &self,
        handle: HANDLE,
        kinds: Kinds,
        failure: R,
        call: impl FnOnce(HANDLE) -> R,
    ) -> R {
        match self.host_ref(handle, kinds) {
            Ok(host) => call(host.raw()),
            Err(error) => crate::boundary::fail(error.win32(), failure),
        }
    }

    /// Gives the host handle `raw`, just made by a create call, a title
    /// handle of `kind`, keeping the create call's last error
    /// (`ERROR_ALREADY_EXISTS` for a named object that existed). A null or
    /// `INVALID_HANDLE_VALUE` `raw` (the create failed) is returned as is.
    pub(crate) fn adopt_created(&self, kind: ObjectKind, raw: HANDLE) -> HANDLE {
        if raw.is_null() || raw == INVALID_HANDLE_VALUE {
            return raw;
        }
        let created = crate::boundary::last_error();
        // SAFETY: a handle the host just made for this call, owned by no one
        // else.
        let object = unsafe { KernelObject::adopt(kind, raw) };
        match self.adopt(object) {
            Ok(handle) => {
                crate::boundary::set_last_error(created);
                handle
            }
            Err(error) => {
                let failed = if kind == ObjectKind::File {
                    INVALID_HANDLE_VALUE
                } else {
                    std::ptr::null_mut()
                };
                crate::boundary::fail(error.win32(), failed)
            }
        }
    }

    /// Closes title handle `title` if it is one of `kinds`; the host object
    /// is released when no call in progress still uses it.
    pub(crate) fn close(&self, title: TitleHandle, kinds: Kinds) -> Result<(), HleError> {
        let mut found = None;
        let closed = self.handles.close_if(title, |object| {
            found = Some(object.kind());
            kinds.contains(object.kind())
        })?;
        match (closed, found) {
            (Some(object), _) => {
                drop(object);
                Ok(())
            }
            (None, Some(found)) => Err(HleError::WrongKind { found }),
            (None, None) => Err(HleError::InvalidParameter),
        }
    }
}

/// A host handle for the length of one call: either a title object, kept
/// alive by the reference, or a host value passed through.
#[derive(Debug)]
pub(crate) enum HostRef {
    /// A title handle's object.
    Title(Arc<KernelObject>),
    /// A value that is not a title handle, for the host to judge.
    Host(HANDLE),
}

impl HostRef {
    /// The host handle.
    pub(crate) fn raw(&self) -> HANDLE {
        match self {
            Self::Title(object) => object.raw(),
            Self::Host(raw) => *raw,
        }
    }
}
