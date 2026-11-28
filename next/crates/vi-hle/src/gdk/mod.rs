//! The GDK runtime, `xgameruntime.dll`: its entry points and its areas.
//!
//! **The console's contract.** Titles do not import the runtime. A stub
//! linked into the title loads `xgameruntime.dll` (`LoadLibraryEx`), finds
//! `InitializeApiImpl*`, `QueryApiImpl`, `UninitializeApiImpl` and
//! `XErrorReport` (`GetProcAddress`) and initialises it. Every runtime call
//! (task queues, users, packages, saves, ...) then asks `QueryApiImpl` for
//! a COM-style object of its area, named by a provider and an interface
//! GUID, calls one method and releases it. A failed query fails the call
//! with that error. An area's interface id changes when its method table
//! does, so each object answers only the ids whose slots we know.
//!
//! **What we do.** The DLL is a pseudo module ([`crate::process`]'s
//! loader calls), and these are its exports. Initialisation succeeds.
//! The areas are those of an offline retail console with one local user
//! signed in, one module each:
//!
//! * [`task_api`]: task queues ([`queue`], on [`pool`]) and async calls
//!   ([`async_call`]);
//! * [`user`]: the user;
//! * [`network`]: networking, initialised and offline;
//! * [`package`]: the title's own installation, complete;
//! * [`local_storage`]: persistent local storage, a drive of its own;
//! * [`game_save`]: the user's game saves, kept on the host
//!   ([`saves`]);
//! * [`store`]: the game's licence, full and active, and a store that is
//!   offline;
//! * [`features`]: which of these areas there are;
//! * [`display`]: HDR, which is off;
//! * [`system`]: the console's identity, a retail sandbox, and the
//!   title's id.
//!
//! What the title's manifest says about it is [`manifest`]'s. Any other
//! (provider, interface) pair fails with
//! `HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)`, leaves the out pointer alone
//! and is logged once with the title code that asked, so a run lists the
//! areas the title needs in the order it needs them.
//!
//! **What is unknown.** The meaning of the stub's version arguments; they
//! are logged, not checked.

pub(crate) mod async_call;
pub(crate) mod display;
pub(crate) mod features;
pub(crate) mod game_save;
pub(crate) mod local_storage;
pub(crate) mod manifest;
pub(crate) mod network;
pub(crate) mod object;
pub(crate) mod package;
pub(crate) mod pool;
pub(crate) mod queue;
pub(crate) mod saves;
pub(crate) mod store;
pub(crate) mod system;
pub(crate) mod task_api;
pub(crate) mod user;

use std::ffi::c_void;
use std::sync::{Mutex, PoisonError};

use vi_core::RateLimited;
use windows_sys::core::{GUID, HRESULT};

use crate::boundary::{TitleStr, guard};
use crate::runtime::runtime;

use async_call::Tasks;
use object::{Interface, key};

/// `S_OK`.
const S_OK: HRESULT = 0;

/// `HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)`.
pub const NOT_SUPPORTED: HRESULT = crate::com::hresult(0x8007_0032);

/// Distinct area queries logged one by one; later ones are counted.
const MAX_LOGGED_AREAS: usize = 256;

/// Area queries past [`MAX_LOGGED_AREAS`].
static MORE_AREAS: RateLimited = RateLimited::new("more GDK runtime areas asked for");

/// The (provider, interface) pairs logged so far.
static LOGGED: Mutex<Vec<(u128, u128)>> = Mutex::new(Vec::new());

/// The GDK runtime's state: the task runtime and the title's manifest.
#[derive(Debug, Default)]
pub struct Gdk {
    tasks: Tasks,
    manifest: std::sync::OnceLock<manifest::Manifest>,
    package_bytes: std::sync::OnceLock<u64>,
}

impl Gdk {
    /// The task queues and async calls.
    pub(crate) const fn tasks(&self) -> &Tasks {
        &self.tasks
    }

    /// The title's manifest, read on first use from the folder of its
    /// executable (empty if there is none).
    pub(crate) fn manifest(&self) -> &manifest::Manifest {
        self.manifest.get_or_init(|| {
            runtime()
                .title_images()
                .map(|images| manifest::Manifest::read(images.folder()))
                .unwrap_or_default()
        })
    }

    /// The bytes of the title's package (its executable's folder), counted
    /// on first use.
    pub(crate) fn package_bytes(&self) -> u64 {
        *self.package_bytes.get_or_init(|| {
            runtime()
                .title_images()
                .map_or(0, |images| package::folder_bytes(images.folder()))
        })
    }

    /// The counts of what the GDK runtime holds, for the diagnostics line
    /// and tests.
    #[must_use]
    pub fn stats(&self) -> GdkStats {
        let queues = self.tasks.queues().stats();
        GdkStats {
            queues: queues.queues,
            pending_callbacks: queues.pending,
            delayed_callbacks: queues.delayed,
            async_calls: self.tasks.len(),
            scheduled_work: self.tasks.scheduled(),
        }
    }

    /// Lets go of what the runtime holds for itself (its process queue),
    /// as the title ends.
    pub fn release(&self) {
        self.tasks.queues().release_process_queue();
    }
}

/// What the GDK runtime holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdkStats {
    /// Task queue handles open, the runtime's own included.
    pub queues: usize,
    /// Callbacks waiting on queue ports.
    pub pending_callbacks: usize,
    /// Delayed callbacks not yet due.
    pub delayed_callbacks: usize,
    /// Async calls filed.
    pub async_calls: usize,
    /// Async work scheduled and not yet run.
    pub scheduled_work: usize,
}

/// The process's GDK runtime.
pub(crate) fn gdk() -> &'static Gdk {
    runtime().gdk()
}

/// Every area interface we serve.
fn interfaces() -> impl Iterator<Item = &'static Interface> {
    task_api::INTERFACES
        .iter()
        .chain(&user::INTERFACES)
        .chain(&network::INTERFACES)
        .chain(&package::INTERFACES)
        .chain(&local_storage::INTERFACES)
        .chain(&store::INTERFACES)
        .chain(&game_save::INTERFACES)
        .chain(&features::INTERFACES)
        .chain(&display::INTERFACES)
        .chain(&system::INTERFACES)
}

/// Our object for `(provider, interface)`, if we serve it.
pub(crate) fn find(provider: &GUID, interface: &GUID) -> Option<&'static Interface> {
    interfaces().find(|served| served.matches(provider, interface))
}

/// A GUID in its usual text form.
fn text(guid: &GUID) -> String {
    let d = guid.data4;
    format!(
        "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        guid.data1, guid.data2, guid.data3, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
    )
}

/// Logs a query of an area we lack, once per pair.
fn log_missing(provider: &GUID, interface: &GUID) {
    let pair = (key(provider), key(interface));
    let mut logged = LOGGED.lock().unwrap_or_else(PoisonError::into_inner);
    if logged.contains(&pair) {
        return;
    }
    if logged.len() >= MAX_LOGGED_AREAS {
        drop(logged);
        if let Some(count) = MORE_AREAS.tick() {
            tracing::warn!(count, "{}", MORE_AREAS.message());
        }
        return;
    }
    logged.push(pair);
    drop(logged);
    tracing::warn!(
        provider = %text(provider),
        interface = %text(interface),
        from = %crate::process::modules::callers(),
        "GDK runtime area not implemented"
    );
}

/// `XGameRuntimeInitialize()`.
pub(crate) extern "system" fn xgame_runtime_initialize() -> HRESULT {
    tracing::info!("XGameRuntimeInitialize");
    S_OK
}

/// `XGameRuntimeUninitialize()`.
pub(crate) extern "system" fn xgame_runtime_uninitialize() {
    tracing::info!("XGameRuntimeUninitialize");
}

/// `InitializeApiImpl(version, build)`.
pub(crate) extern "system" fn initialize_api_impl(version: u64, build: u64) -> HRESULT {
    tracing::info!(version, build, "InitializeApiImpl");
    S_OK
}

/// `InitializeApiImplEx(version, build, flags)`.
pub(crate) extern "system" fn initialize_api_impl_ex(
    version: u64,
    build: u64,
    flags: u64,
) -> HRESULT {
    tracing::info!(version, build, flags, "InitializeApiImplEx");
    S_OK
}

/// `InitializeApiImplEx2(version, build, flags, options)`: the stub's
/// choice when present; `options` is null unless the title initialises
/// with options.
pub(crate) extern "system" fn initialize_api_impl_ex2(
    version: u64,
    build: u64,
    flags: u64,
    options: *const c_void,
) -> HRESULT {
    tracing::info!(version, build, flags, ?options, "InitializeApiImplEx2");
    S_OK
}

/// `UninitializeApiImpl()`.
pub(crate) extern "system" fn uninitialize_api_impl() {
    tracing::info!("UninitializeApiImpl");
}

/// `QueryApiImpl(provider, interface, out)`: the area's object.
///
/// # Safety
///
/// `provider` and `interface` are null or point at GUIDs; `out` is null or
/// room for a pointer.
pub(crate) unsafe extern "system" fn query_api_impl(
    provider: *const GUID,
    interface: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    guard("QueryApiImpl", NOT_SUPPORTED, || {
        // SAFETY: the caller's promise.
        let provider = unsafe { provider.as_ref() };
        // SAFETY: as above.
        let interface = unsafe { interface.as_ref() };
        let (Some(provider), Some(interface)) = (provider, interface) else {
            return NOT_SUPPORTED;
        };
        match find(provider, interface) {
            Some(served) if !out.is_null() => {
                // SAFETY: checked non-null; room for a pointer.
                unsafe { out.write(served.object.address()) };
                S_OK
            }
            Some(_) => crate::com::E_POINTER,
            None => {
                log_missing(provider, interface);
                NOT_SUPPORTED
            }
        }
    })
}

/// `XErrorReport(hr, message)`: logged.
///
/// # Safety
///
/// `message` is null or a NUL-terminated string.
pub(crate) unsafe extern "system" fn x_error_report(result: HRESULT, message: *const u8) {
    guard("XErrorReport", (), || {
        // SAFETY: the caller's promise.
        let message = unsafe { TitleStr::narrow(message) };
        let message = message
            .read()
            .ok()
            .flatten()
            .map(String::from_utf8_lossy)
            .unwrap_or_default();
        tracing::warn!(
            result = format_args!("{:#010x}", result.cast_unsigned()),
            %message,
            "XErrorReport"
        );
    });
}

#[cfg(test)]
#[path = "areas_tests.rs"]
mod areas_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_area_fails_and_leaves_the_out_pointer() {
        let guid = GUID::from_u128(0x0000_0001_0002_0003_0404_0404_0404_0404);
        let untouched = std::ptr::without_provenance_mut(0x1234);
        let mut out = untouched;
        // SAFETY: our GUIDs and out pointer.
        let result = unsafe { query_api_impl(&raw const guid, &raw const guid, &raw mut out) };
        assert_eq!(result, NOT_SUPPORTED);
        assert_eq!(out, untouched);
        // SAFETY: null GUIDs are tolerated.
        let result = unsafe { query_api_impl(std::ptr::null(), std::ptr::null(), &raw mut out) };
        assert_eq!(result, NOT_SUPPORTED);
        assert_eq!(initialize_api_impl_ex2(1, 2, 3, std::ptr::null()), S_OK);
        assert_eq!(text(&guid), "00000001-0002-0003-0404-040404040404");
    }

    #[test]
    fn every_served_area_is_found_with_its_object() {
        for served in interfaces() {
            let mut out = std::ptr::null_mut();
            let provider = GUID::from_u128(served.provider);
            let interface = GUID::from_u128(served.iid);
            // SAFETY: GUIDs of ours and a local.
            let hr =
                unsafe { query_api_impl(&raw const provider, &raw const interface, &raw mut out) };
            assert_eq!(hr, S_OK, "{}", served.object.area());
            assert_eq!(out, served.object.address());
        }
        let task = GUID::from_u128(task_api::PROVIDER);
        // SAFETY: our GUIDs; a null out pointer is refused.
        let hr = unsafe { query_api_impl(&raw const task, &raw const task, std::ptr::null_mut()) };
        assert_eq!(hr, crate::com::E_POINTER);
    }
}
