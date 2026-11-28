//! Title DLLs loaded at run time: those the title ships beside its
//! executable that nothing imports, which it loads itself
//! (`LoadLibrary`) and lets go of (`FreeLibrary`).
//!
//! **The console's contract.** `LoadLibrary` of a DLL not loaded yet maps
//! it and the DLLs it needs, binds their imports, gives them static TLS
//! (on the loading thread with its TLS callbacks; on the threads that
//! already run as a fresh copy of the template, without callbacks; on
//! threads made later as usual) and calls each `DllMain` with
//! `DLL_PROCESS_ATTACH`, dependencies first, under the loader lock, which
//! another thread loading waits for and the same thread may take again.
//! Each load adds a reference; the last `FreeLibrary` calls `DllMain` with
//! `DLL_PROCESS_DETACH` and unloads.
//!
//! **What we do.** The same, through `vi-image`, as the startup DLLs are
//! loaded: a DLL is the title's when its file is in the executable's
//! folder and `vi-hle` serves none of the imports naming it. Imports
//! resolve against our table and the allowed host DLLs, then what the
//! runner installs ([`LateBinding`]: `vi-gpu`'s D3D12.X, the crash
//! reporter), then the exports of the title's images, startup and late.
//! At most [`MAX_LATE_DLLS`] are loaded at once. A DLL unloaded while a
//! thread made after its load still runs stays mapped until that thread
//! ends (the thread holds it); the others are unmapped at once.
//!
//! **What is unknown.** Delay-load imports of a late DLL are bound as
//! startup DLLs' are. A thread that was running when a DLL loaded and
//! whose TLS slot is past the 64 inline ones, without an expansion array,
//! gets no block (logged); it faults on its first TLS access to that DLL.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use vi_core::RateLimited;
use vi_image::pe::{ImportSymbol, PeImage};
use vi_image::{
    DllReason, ExportAddress, MappedImage, Provider, Resolution, Resolver, TlsAttach,
    UnresolvedHandler,
};
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_DLL_INIT_FAILED, ERROR_MOD_NOT_FOUND, ERROR_NOT_ENOUGH_MEMORY,
    ERROR_TIMEOUT, HANDLE,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentThreadId, GetProcessIdOfThread, OpenThread, THREAD_QUERY_INFORMATION,
    THREAD_SYNCHRONIZE,
};

use crate::binding::HleResolver;
use crate::host::HostPolicy;

/// Most title DLLs loaded at run time at once.
pub const MAX_LATE_DLLS: usize = 16;
/// Most bytes of one DLL file read.
const MAX_DLL_FILE: u64 = 1 << 30;
/// How long a load waits for another thread's.
const LOADER_WAIT: Duration = Duration::from_secs(30);
/// The slice that wait is taken in.
const WAIT_SLICE: Duration = Duration::from_millis(100);

/// A running thread could not be given a late DLL's TLS.
static NO_TLS: RateLimited =
    RateLimited::new("a running thread got no TLS block of a DLL loaded at run time");

/// What the runner provides for DLLs loaded at run time.
pub trait LateBinding: Send + Sync + std::fmt::Debug {
    /// An import `vi-hle` does not serve, before the title's own DLLs are
    /// asked (`vi-gpu`'s D3D12.X).
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution;
    /// What a call to an import nobody provides runs.
    fn unresolved(&self) -> UnresolvedHandler;
    /// A DLL was mapped (for the crash reporter).
    fn mapped(&self, image: &MappedImage);
    /// A DLL is about to be unmapped.
    fn unmapped(&self, base: usize);
}

/// The binding without a runner: nothing beyond our table, unresolved
/// imports return zero.
#[derive(Debug)]
struct NoBinding;

impl LateBinding for NoBinding {
    fn resolve(&self, _: &str, _: &ImportSymbol) -> Resolution {
        Resolution::Unresolved
    }
    fn unresolved(&self) -> UnresolvedHandler {
        vi_image::report_and_return_zero
    }
    fn mapped(&self, _: &MappedImage) {}
    fn unmapped(&self, _: usize) {}
}

/// A DLL loaded at run time and the file it came from.
#[derive(Debug)]
pub struct LateDll {
    image: MappedImage,
    path: PathBuf,
}

impl LateDll {
    /// The image.
    #[must_use]
    pub const fn image(&self) -> &MappedImage {
        &self.image
    }

    /// Its file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// A loaded DLL and the title's references to it.
#[derive(Debug)]
struct Loaded {
    dll: Arc<LateDll>,
    references: usize,
}

/// The loader lock: one thread loads or unloads at a time, and that
/// thread may take it again (a `DllMain` that loads a DLL).
#[derive(Debug, Default)]
struct LoaderLock {
    /// The owning thread and how many times it holds the lock.
    owner: Mutex<(u32, usize)>,
    free: Condvar,
}

/// The loader lock, held.
struct LoaderGuard<'a>(&'a LoaderLock);

impl LoaderLock {
    /// Takes the lock, waiting up to [`LOADER_WAIT`] for another thread.
    fn enter(&self) -> Option<LoaderGuard<'_>> {
        // SAFETY: no arguments.
        let me = unsafe { GetCurrentThreadId() };
        let deadline = Instant::now() + LOADER_WAIT;
        let mut owner = self.owner.lock().unwrap_or_else(PoisonError::into_inner);
        while owner.1 > 0 && owner.0 != me {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            owner = self
                .free
                .wait_timeout(owner, left.min(WAIT_SLICE))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        *owner = (me, owner.1 + 1);
        Some(LoaderGuard(self))
    }
}

impl Drop for LoaderGuard<'_> {
    fn drop(&mut self) {
        let mut owner = self.0.owner.lock().unwrap_or_else(PoisonError::into_inner);
        owner.1 -= 1;
        if owner.1 == 0 {
            drop(owner);
            self.0.free.notify_one();
        }
    }
}

/// The title's DLLs loaded at run time.
#[derive(Debug, Default)]
pub struct LateDlls {
    loaded: Mutex<Vec<Loaded>>,
    lock: LoaderLock,
    binding: OnceLock<Arc<dyn LateBinding>>,
}

impl LateDlls {
    fn list(&self) -> MutexGuard<'_, Vec<Loaded>> {
        self.loaded.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn binding(&self) -> &dyn LateBinding {
        self.binding
            .get()
            .map_or(&NoBinding, |binding| binding.as_ref())
    }

    /// Installs the runner's binding; a second one is ignored (logged).
    pub fn set_binding(&self, binding: Arc<dyn LateBinding>) {
        if self.binding.set(binding).is_err() {
            tracing::warn!("a second late DLL binding was ignored");
        }
    }

    /// The loaded DLLs now, oldest first.
    #[must_use]
    pub fn snapshot(&self) -> Vec<Arc<LateDll>> {
        self.list()
            .iter()
            .map(|loaded| Arc::clone(&loaded.dll))
            .collect()
    }

    /// How many are loaded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.list().len()
    }

    /// Whether none is loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The loaded DLL `matches` picks.
    fn find(&self, matches: impl Fn(&LateDll) -> bool) -> Option<Arc<LateDll>> {
        self.list()
            .iter()
            .find(|loaded| matches(&loaded.dll))
            .map(|loaded| Arc::clone(&loaded.dll))
    }

    /// The loaded DLL whose file is `file` (case ignored).
    #[must_use]
    pub fn find_file(&self, file: &str) -> Option<Arc<LateDll>> {
        self.find(|dll| super::modules::names_file(&dll.path, file))
    }

    /// The loaded DLL mapped at `base`.
    #[must_use]
    pub fn at_base(&self, base: usize) -> Option<Arc<LateDll>> {
        self.find(|dll| dll.image.base() == base)
    }

    /// The loaded DLL `address` is in.
    #[must_use]
    pub fn containing(&self, address: usize) -> Option<Arc<LateDll>> {
        self.find(|dll| dll.image.contains(address))
    }

    /// Takes every loaded DLL, newest first, for the runner to unmap.
    pub(crate) fn take_all(&self) -> Vec<Arc<LateDll>> {
        let mut taken: Vec<Arc<LateDll>> = self.list().drain(..).map(|loaded| loaded.dll).collect();
        taken.reverse();
        for dll in &taken {
            self.binding().unmapped(dll.image.base());
        }
        taken
    }
}

/// Resolves a late DLL's imports: our table and the allowed host DLLs, the
/// runner's binding, then the title's images by name.
struct LateResolver<'a> {
    hle: HleResolver,
    binding: &'a dyn LateBinding,
    startup: &'a [MappedImage],
    late: &'a [Arc<LateDll>],
    batch: &'a [(MappedImage, PathBuf)],
}

impl LateResolver<'_> {
    fn title_export(&self, dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        let image = self
            .startup
            .iter()
            .chain(self.late.iter().map(|late| &late.image))
            .chain(self.batch.iter().map(|(image, _)| image))
            .find(|image| image.name().eq_ignore_ascii_case(dll))?;
        match image.export(symbol)? {
            ExportAddress::Address(address) => Some(address),
            // Forwarders are not chased: the import gets a stub.
            ExportAddress::Forward(_) => None,
        }
    }
}

impl Resolver for LateResolver<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        if let found @ Resolution::Found { .. } = self.hle.resolve(dll, symbol) {
            return found;
        }
        if let found @ Resolution::Found { .. } = self.binding.resolve(dll, symbol) {
            return found;
        }
        match self.title_export(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provider: Provider::Title,
            },
            None => Resolution::Unresolved,
        }
    }
}

/// Whether `module` names a title DLL in `folder`: its file is there and
/// `vi-hle` serves none of the imports naming it.
fn is_title_dll(folder: &Path, module: &vi_image::pe::ImportModule) -> bool {
    let hle = HleResolver::new(HostPolicy::DEFAULT);
    folder.join(&module.dll).is_file()
        && module.imports.iter().all(|import| {
            matches!(
                hle.resolve(&module.dll, &import.symbol),
                Resolution::Unresolved
            )
        })
}

/// Maps the DLL file `path`, named by its file name.
fn map_file(path: &Path) -> Result<MappedImage, u32> {
    use std::io::Read as _;
    let mut bytes = Vec::new();
    let read =
        std::fs::File::open(path).and_then(|file| file.take(MAX_DLL_FILE).read_to_end(&mut bytes));
    if let Err(error) = read {
        tracing::warn!(path = %path.display(), %error, "a title DLL could not be read");
        return Err(ERROR_MOD_NOT_FOUND);
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or(ERROR_MOD_NOT_FOUND)?;
    let pe = PeImage::parse(&bytes).map_err(|error| {
        tracing::warn!(path = %path.display(), %error, "a title DLL does not parse");
        windows_sys::Win32::Foundation::ERROR_BAD_EXE_FORMAT
    })?;
    MappedImage::map(&pe, name).map_err(|error| {
        tracing::warn!(path = %path.display(), %error, "a title DLL could not be mapped");
        ERROR_NOT_ENOUGH_MEMORY
    })
}

/// A handle to title thread `id` of this process, for giving it TLS.
fn open_title_thread(id: u32) -> Option<HANDLE> {
    // SAFETY: plain arguments; a failure is a null handle.
    let handle = unsafe { OpenThread(THREAD_QUERY_INFORMATION | THREAD_SYNCHRONIZE, 0, id) };
    if handle.is_null() {
        return None;
    }
    // A thread id may have been reused by another process's thread since
    // it was listed: only a thread of ours is given anything.
    // SAFETY: the handle just opened.
    if unsafe { GetProcessIdOfThread(handle) } == std::process::id() {
        return Some(handle);
    }
    // SAFETY: the handle just opened, not handed out.
    unsafe { CloseHandle(handle) };
    None
}

/// Gives every other running title thread a block of `image`'s static TLS.
fn give_running_threads(image: &MappedImage) {
    if image.tls_report().is_none() {
        return;
    }
    // SAFETY: no arguments.
    let me = unsafe { GetCurrentThreadId() };
    let ids = crate::runtime::runtime().live_threads().ids();
    for id in ids.into_iter().filter(|&id| id != me) {
        let Some(handle) = open_title_thread(id) else {
            continue;
        };
        if let Err(error) = image.give_thread_tls(id, handle)
            && let Some(count) = NO_TLS.tick()
        {
            tracing::warn!(image = image.name(), thread = id, %error, count, "{}", NO_TLS.message());
        }
        // SAFETY: the handle `open_title_thread` opened; the image keeps a
        // duplicate of its own.
        unsafe { CloseHandle(handle) };
    }
}

impl super::TitleImages {
    /// The title DLLs loaded at run time.
    #[must_use]
    pub fn late(&self) -> &LateDlls {
        &self.late
    }

    /// `LoadLibrary` of a title DLL in the executable's folder that is not
    /// loaded: maps, binds and initialises it (and the title DLLs it needs
    /// first), or adds a reference to a late DLL loaded already. Returns
    /// its base, `None` if `file` is not a title DLL, or the Win32 error.
    pub(crate) fn load_late(&self, file: &str) -> Option<Result<usize, u32>> {
        let late = &self.late;
        if let Some(base) = self.add_reference(file) {
            return Some(Ok(base));
        }
        if !self.folder().join(file).is_file() {
            return None;
        }
        let Some(_lock) = late.lock.enter() else {
            return Some(Err(ERROR_TIMEOUT));
        };
        // Another thread may have loaded it while this one waited.
        if let Some(base) = self.add_reference(file) {
            return Some(Ok(base));
        }
        Some(self.load_locked(file))
    }

    /// One more reference to the late DLL `file`, if loaded; its base.
    pub(crate) fn add_reference(&self, file: &str) -> Option<usize> {
        let mut list = self.late.list();
        let loaded = list
            .iter_mut()
            .find(|loaded| super::modules::names_file(&loaded.dll.path, file))?;
        loaded.references += 1;
        Some(loaded.dll.image.base())
    }

    /// Loads `file` and what it needs, under the loader lock.
    fn load_locked(&self, file: &str) -> Result<usize, u32> {
        let mut batch = self.map_closure(file)?;
        let late = self.late.snapshot();
        if late.len() + batch.len() > MAX_LATE_DLLS {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        let binding = self.late.binding();
        for index in 0..batch.len() {
            let (before, rest) = batch.split_at_mut(index);
            let Some((image, _)) = rest.first_mut() else {
                break;
            };
            let resolver = LateResolver {
                hle: HleResolver::new(HostPolicy::DEFAULT),
                binding,
                startup: self.images(),
                late: &late,
                batch: before,
            };
            if let Err(error) = image.bind_imports(&resolver, binding.unresolved()) {
                tracing::warn!(image = image.name(), %error, "a title DLL could not be bound");
                return Err(ERROR_DLL_INIT_FAILED);
            }
        }
        let mut base = None;
        for (image, path) in batch {
            let name = image.name().to_owned();
            base = Some(self.initialise(LateDll { image, path })?);
            tracing::info!(dll = name, "title DLL loaded at run time");
        }
        base.ok_or(ERROR_MOD_NOT_FOUND)
    }

    /// Maps `file` and the title DLLs it needs that are not loaded,
    /// dependencies first.
    fn map_closure(&self, file: &str) -> Result<Vec<(MappedImage, PathBuf)>, u32> {
        let folder = self.folder();
        let mut mapped: Vec<(MappedImage, PathBuf)> = Vec::new();
        let mut queue = vec![file.to_owned()];
        // Each pass maps one DLL or skips a name; the bound holds the walk.
        for _ in 0..MAX_LATE_DLLS * 8 {
            let Some(name) = queue.pop() else {
                mapped.reverse();
                return Ok(mapped);
            };
            let known = mapped
                .iter()
                .any(|(image, _)| image.name().eq_ignore_ascii_case(&name))
                || self.find_file(&name).is_some()
                || self.late.find_file(&name).is_some();
            if known {
                continue;
            }
            if mapped.len() == MAX_LATE_DLLS {
                return Err(ERROR_NOT_ENOUGH_MEMORY);
            }
            let path = folder.join(&name);
            let image = map_file(&path)?;
            queue.extend(
                image
                    .imports()
                    .iter()
                    .filter(|module| is_title_dll(folder, module))
                    .map(|module| module.dll.clone()),
            );
            mapped.push((image, path));
        }
        Err(ERROR_NOT_ENOUGH_MEMORY)
    }

    /// Lists `dll`, gives the threads its TLS and calls its `DllMain`; its
    /// base, or `ERROR_DLL_INIT_FAILED` (it is unloaded) if it refuses.
    fn initialise(&self, dll: LateDll) -> Result<usize, u32> {
        let dll = Arc::new(dll);
        let base = dll.image.base();
        self.late.binding().mapped(&dll.image);
        // Listed first: threads made from now on attach to it themselves.
        self.late.list().push(Loaded {
            dll: Arc::clone(&dll),
            references: 1,
        });
        give_running_threads(&dll.image);
        // SAFETY: the image is bound and stays mapped while listed; the
        // loading thread attaches for the rest of its life.
        let attached = unsafe { dll.image.attach_thread_for_life(TlsAttach::Process) };
        if let Err(error) = attached {
            tracing::warn!(image = dll.image.name(), %error, "TLS attach of the loading thread failed");
        }
        // SAFETY: as above; the thread is attached to every image's TLS.
        if unsafe { dll.image.call_dll_main(DllReason::ProcessAttach, 0) } == Some(false) {
            tracing::warn!(
                image = dll.image.name(),
                "DllMain refused DLL_PROCESS_ATTACH"
            );
            self.unlist(base);
            return Err(ERROR_DLL_INIT_FAILED);
        }
        Ok(base)
    }

    /// Takes the late DLL at `base` off the list; the runner hears of it.
    fn unlist(&self, base: usize) -> Option<Arc<LateDll>> {
        let removed = {
            let mut list = self.late.list();
            let at = list
                .iter()
                .position(|loaded| loaded.dll.image.base() == base)?;
            list.remove(at).dll
        };
        self.late.binding().unmapped(base);
        Some(removed)
    }

    /// `FreeLibrary` of the late DLL at `base`: drops a reference; the
    /// last one detaches and unloads it. `None` if `base` is not one.
    pub(crate) fn free_late(&self, base: usize) -> Option<bool> {
        self.late.at_base(base)?;
        let Some(_lock) = self.late.lock.enter() else {
            return Some(false);
        };
        let last = {
            let mut list = self.late.list();
            let loaded = list
                .iter_mut()
                .find(|loaded| loaded.dll.image.base() == base)?;
            loaded.references -= 1;
            loaded.references == 0
        };
        if !last {
            return Some(true);
        }
        let dll = self.late.at_base(base)?;
        // SAFETY: the DLL is bound and initialised, and this thread is
        // attached to it (it loaded it, or was given its TLS, or was made
        // after).
        unsafe { dll.image.call_dll_main(DllReason::ProcessDetach, 0) };
        let unlisted = self.unlist(base);
        tracing::info!(dll = dll.image.name(), "title DLL unloaded");
        // Unmapped here, unless a thread made after the load still holds it.
        drop((unlisted, dll));
        Some(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_loader_lock_is_taken_again_by_its_owner_and_waited_for_by_others() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let lock = LoaderLock::default();
        let outer = lock.enter().unwrap();
        let inner = lock.enter().unwrap();
        // Set just before the owner's last release: a thread that gets the
        // lock sees it set unless it got the lock while it was held. This
        // does not depend on when the other thread starts running.
        let released = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let other = scope.spawn(|| {
                let held = lock.enter().unwrap();
                let saw = released.load(Ordering::SeqCst);
                drop(held);
                saw
            });
            std::thread::sleep(Duration::from_millis(50));
            drop(inner);
            std::thread::sleep(Duration::from_millis(20));
            released.store(true, Ordering::SeqCst);
            drop(outer);
            assert!(
                other.join().unwrap(),
                "the other thread got the lock while its owner held it"
            );
        });
        assert_eq!(lock.owner.lock().unwrap().1, 0);
    }

    #[test]
    fn a_folder_file_is_a_title_dll_only_when_we_serve_none_of_its_imports() {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(folder.path().join("shipped.dll"), b"MZ").unwrap();
        std::fs::write(folder.path().join("kernel32.dll"), b"MZ").unwrap();
        let module = |dll: &str, name: &str| vi_image::pe::ImportModule {
            dll: dll.into(),
            imports: vec![vi_image::pe::Import {
                symbol: ImportSymbol::Name {
                    hint: 0,
                    name: name.into(),
                },
                iat_slot: vi_image::pe::Rva(0),
            }],
            delayed: false,
        };
        assert!(is_title_dll(
            folder.path(),
            &module("shipped.dll", "Anything")
        ));
        assert!(!is_title_dll(
            folder.path(),
            &module("kernel32.dll", "GetTickCount")
        ));
        assert!(!is_title_dll(
            folder.path(),
            &module("absent.dll", "Anything")
        ));
    }
}
