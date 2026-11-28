//! The GDK runtime, `xgameruntime.dll`: its entry points.
//!
//! **The console's contract.** Titles do not import the runtime. A stub
//! linked into the title loads `xgameruntime.dll` (`LoadLibraryEx`), finds
//! `InitializeApiImpl*`, `QueryApiImpl`, `UninitializeApiImpl` and
//! `XErrorReport` (`GetProcAddress`) and initialises it. Every runtime call
//! (task queues, users, packages, saves, ...) then asks `QueryApiImpl` for
//! a COM-style object of its area, named by a provider and an interface
//! GUID, calls one method and releases it. A failed query fails the call
//! with that error.
//!
//! **What we do.** The DLL is a pseudo module ([`crate::process`]'s
//! loader calls), and these are its exports. Initialisation succeeds.
//! No area is implemented yet: every query fails with
//! `HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)` and leaves the out pointer
//! alone, and each (provider, interface) pair is logged once, so a run
//! lists the areas the title needs in the order it needs them.
//!
//! **What is unknown.** The meaning of the stub's version arguments; they
//! are logged, not checked.

use std::ffi::c_void;
use std::sync::{Mutex, PoisonError};

use vi_core::RateLimited;
use windows_sys::core::{GUID, HRESULT};

use crate::boundary::{TitleStr, guard};

/// `S_OK`.
const S_OK: HRESULT = 0;

/// `HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)`.
#[expect(clippy::cast_possible_wrap, reason = "an HRESULT is a bit pattern")]
pub const NOT_SUPPORTED: HRESULT = 0x8007_0032_u32 as HRESULT;

/// Distinct area queries logged one by one; later ones are counted.
const MAX_LOGGED_AREAS: usize = 256;

/// Area queries past [`MAX_LOGGED_AREAS`].
static MORE_AREAS: RateLimited = RateLimited::new("more GDK runtime areas asked for");

/// The (provider, interface) pairs logged so far.
static LOGGED: Mutex<Vec<(u128, u128)>> = Mutex::new(Vec::new());

/// A GUID as one number, for comparison.
fn key(guid: &GUID) -> u128 {
    u128::from(guid.data1) << 96
        | u128::from(guid.data2) << 80
        | u128::from(guid.data3) << 64
        | u128::from(u64::from_be_bytes(guid.data4))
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
        from = %crate::process::modules::caller(),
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

/// `QueryApiImpl(provider, interface, out)`: no area is ours yet.
///
/// # Safety
///
/// `provider` and `interface` are null or point at GUIDs.
pub(crate) unsafe extern "system" fn query_api_impl(
    provider: *const GUID,
    interface: *const GUID,
    _out: *mut *mut c_void,
) -> HRESULT {
    guard("QueryApiImpl", NOT_SUPPORTED, || {
        // SAFETY: the caller's promise.
        let provider = unsafe { provider.as_ref() };
        // SAFETY: as above.
        let interface = unsafe { interface.as_ref() };
        if let (Some(provider), Some(interface)) = (provider, interface) {
            log_missing(provider, interface);
        }
        NOT_SUPPORTED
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
mod tests {
    use super::*;

    #[test]
    fn every_area_query_fails_and_leaves_the_out_pointer() {
        let guid = GUID {
            data1: 1,
            data2: 2,
            data3: 3,
            data4: [4; 8],
        };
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
}
