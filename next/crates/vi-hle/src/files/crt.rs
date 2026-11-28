//! The C and C++ runtimes' calls that take a path, and `_open_osfhandle`.
//!
//! The title's runtime imports bind to the host's universal CRT
//! (`ucrtbase.dll`), whose `FILE*` and descriptors stay its own objects:
//! these wrappers rewrite the path (see [`super`]) and call the same CRT
//! instance the title's other CRT imports reach, looked up at run time in
//! `ucrtbase.dll` rather than linked, so the two never differ. A write to
//! a read-only drive fails with `errno` `EACCES`, as a read-only medium
//! makes it fail. The C++ library's `std::basic_filebuf::open` goes through
//! `_Fiopen` in `msvcp140.dll`, which is wrapped the same way.

use std::ffi::{c_char, c_void};

use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::{Narrow, NarrowPath, Wide, WidePath, narrow_path, wide_path};
use crate::boundary::{TitleStr, guard};
use crate::error::HleError;
use crate::handles::TitleHandle;
use crate::host;
use crate::objects::{Kinds, ObjectKind};
use crate::runtime::{Runtime, runtime};

/// A C runtime `FILE*`.
type File = *mut c_void;

/// `errno` for a write to a read-only drive.
const EACCES: i32 = 13;
/// `errno` for a path too long.
const ENAMETOOLONG: i32 = 38;
/// `errno` for an argument out of range.
const EINVAL: i32 = 22;
/// `errno` for a bad handle.
const EBADF: i32 = 9;

/// `_open` flags that write.
const OPEN_WRITES: i32 = 0x0001 | 0x0002 | 0x0008 | 0x0100 | 0x0200;
/// `std::ios_base::openmode` bits that write: `out`, `app`, `trunc`.
const IOS_WRITES: i32 = 0x02 | 0x08 | 0x10;

/// The MSVC name of `std::_Fiopen(const char*, ios_base::openmode, int)`.
pub const FIOPEN: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z";
/// The MSVC name of `std::_Fiopen(const wchar_t*, ios_base::openmode, int)`.
pub const FIOPEN_WIDE: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z";

/// The host CRT functions the wrappers call.
#[derive(Debug, Clone, Copy)]
pub struct Crt {
    errno: unsafe extern "C" fn() -> *mut i32,
    fopen: unsafe extern "C" fn(*const c_char, *const c_char) -> File,
    fopen_s: unsafe extern "C" fn(*mut File, *const c_char, *const c_char) -> i32,
    wfopen: unsafe extern "C" fn(*const u16, *const u16) -> File,
    wfopen_s: unsafe extern "C" fn(*mut File, *const u16, *const u16) -> i32,
    wfsopen: unsafe extern "C" fn(*const u16, *const u16, i32) -> File,
    open: unsafe extern "C" fn(*const c_char, i32, i32) -> i32,
    wopen: unsafe extern "C" fn(*const u16, i32, i32) -> i32,
    stat64i32: unsafe extern "C" fn(*const c_char, *mut c_void) -> i32,
    wstat64i32: unsafe extern "C" fn(*const u16, *mut c_void) -> i32,
    wstat64: unsafe extern "C" fn(*const u16, *mut c_void) -> i32,
    remove: unsafe extern "C" fn(*const c_char) -> i32,
    wremove: unsafe extern "C" fn(*const u16) -> i32,
    wchmod: unsafe extern "C" fn(*const u16, i32) -> i32,
    wutime64: unsafe extern "C" fn(*const u16, *mut c_void) -> i32,
    open_osfhandle: unsafe extern "C" fn(isize, i32) -> i32,
    fiopen: Option<unsafe extern "C" fn(*const c_char, i32, i32) -> File>,
    fiopen_wide: Option<unsafe extern "C" fn(*const u16, i32, i32) -> File>,
}

impl Crt {
    /// Looks the functions up in the host's `ucrtbase.dll` (all needed)
    /// and `msvcp140.dll` (if present).
    #[expect(
        clippy::multiple_unsafe_ops_per_block,
        reason = "one lookup per field, all with the same justification"
    )]
    pub(crate) fn resolve() -> Option<Self> {
        const UCRT: &str = "ucrtbase.dll";
        // SAFETY: each type is the documented signature of its export.
        unsafe {
            Some(Self {
                errno: host::function(UCRT, "_errno")?,
                fopen: host::function(UCRT, "fopen")?,
                fopen_s: host::function(UCRT, "fopen_s")?,
                wfopen: host::function(UCRT, "_wfopen")?,
                wfopen_s: host::function(UCRT, "_wfopen_s")?,
                wfsopen: host::function(UCRT, "_wfsopen")?,
                open: host::function(UCRT, "_open")?,
                wopen: host::function(UCRT, "_wopen")?,
                stat64i32: host::function(UCRT, "_stat64i32")?,
                wstat64i32: host::function(UCRT, "_wstat64i32")?,
                wstat64: host::function(UCRT, "_wstat64")?,
                remove: host::function(UCRT, "remove")?,
                wremove: host::function(UCRT, "_wremove")?,
                wchmod: host::function(UCRT, "_wchmod")?,
                wutime64: host::function(UCRT, "_wutime64")?,
                open_osfhandle: host::function(UCRT, "_open_osfhandle")?,
                fiopen: host::function("msvcp140.dll", FIOPEN),
                fiopen_wide: host::function("msvcp140.dll", FIOPEN_WIDE),
            })
        }
    }

    /// Sets the calling thread's `errno`.
    fn set_errno(&self, value: i32) {
        // SAFETY: `_errno` returns the calling thread's errno slot.
        let slot = unsafe { (self.errno)() };
        if !slot.is_null() {
            // SAFETY: a valid, thread-local int.
            unsafe { slot.write(value) };
        }
    }

    /// Reports `error` through `errno` and returns `failure`.
    fn fail<R>(&self, error: HleError, failure: R) -> R {
        self.set_errno(errno_of(error));
        crate::boundary::fail(error.win32(), failure)
    }
}

/// The `errno` for `error`.
const fn errno_of(error: HleError) -> i32 {
    match error {
        HleError::ReadOnly => EACCES,
        HleError::PathTooLong => ENAMETOOLONG,
        HleError::Handle(_) | HleError::WrongKind { .. } => EBADF,
        _ => EINVAL,
    }
}

/// Whether a `fopen` mode string writes (`w`, `a` or `+` before any `,`
/// that starts its `ccs=` part).
#[must_use]
pub fn mode_writes(mode: &[u8]) -> bool {
    mode.iter()
        .take_while(|&&c| c != b',')
        .any(|c| matches!(c, b'w' | b'a' | b'+'))
}

/// Runs `call` with the host CRT; without one (no `ucrtbase.dll`), there
/// is no `errno` to set, so `failure` with `ERROR_PROC_NOT_FOUND`.
fn with_crt<R>(failure: R, call: impl FnOnce(&Runtime, &Crt) -> R) -> R {
    let rt = runtime();
    match rt.crt() {
        Some(crt) => call(rt, crt),
        None => crate::boundary::fail(
            windows_sys::Win32::Foundation::ERROR_PROC_NOT_FOUND,
            failure,
        ),
    }
}

/// A narrow `fopen` mode as the wide string a wide call takes.
fn widen_mode(mode: TitleStr<u8>) -> Result<Vec<u16>, HleError> {
    let bytes = mode.read().map_err(|_| HleError::InvalidParameter)?;
    let bytes = bytes.ok_or(HleError::InvalidParameter)?;
    Ok(bytes.iter().map(|&b| u16::from(b)).chain([0]).collect())
}

/// Whether a wide `fopen` mode writes.
fn wide_mode_writes(mode: Wide) -> Result<bool, HleError> {
    let units = mode.read().map_err(|_| HleError::InvalidParameter)?;
    Ok(units.is_some_and(|units| {
        let narrow: Vec<u8> = units.iter().map_while(|&u| u8::try_from(u).ok()).collect();
        mode_writes(&narrow)
    }))
}

/// `fopen`.
///
/// # Safety
///
/// `path` and `mode` are NUL-terminated.
pub(crate) unsafe extern "C" fn fopen(path: *const c_char, mode: *const c_char) -> File {
    guard("fopen", std::ptr::null_mut(), || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path.cast()) };
        // SAFETY: the export's contract.
        let mode = unsafe { Narrow::narrow(mode.cast()) };
        with_crt(std::ptr::null_mut(), |rt, crt| {
            let opened = narrow_open(rt, path, mode).map(|target| match target {
                // SAFETY: the title's terminated strings.
                Target::Title(p) => unsafe { (crt.fopen)(p.cast(), mode.ptr().cast()) },
                // SAFETY: a terminated host path and mode.
                Target::Host(host, wide) => unsafe { (crt.wfopen)(host.as_ptr(), wide.as_ptr()) },
            });
            opened.unwrap_or_else(|error| crt.fail(error, std::ptr::null_mut()))
        })
    })
}

/// `fopen_s`.
///
/// # Safety
///
/// `out` is writable, `path` and `mode` NUL-terminated.
pub(crate) unsafe extern "C" fn fopen_s(
    out: *mut File,
    path: *const c_char,
    mode: *const c_char,
) -> i32 {
    guard("fopen_s", EINVAL, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path.cast()) };
        // SAFETY: the export's contract.
        let mode = unsafe { Narrow::narrow(mode.cast()) };
        with_crt(EINVAL, |rt, crt| {
            let opened = narrow_open(rt, path, mode).map(|target| match target {
                // SAFETY: the title's output and terminated strings.
                Target::Title(p) => unsafe { (crt.fopen_s)(out, p.cast(), mode.ptr().cast()) },
                // SAFETY: the title's output, a terminated host path and mode.
                Target::Host(host, wide) => unsafe {
                    (crt.wfopen_s)(out, host.as_ptr(), wide.as_ptr())
                },
            });
            opened.unwrap_or_else(|error| crt.fail(error, errno_of(error)))
        })
    })
}

/// Where a narrow open goes: the title's path to the narrow function, or
/// the host path and widened mode to the wide one.
enum Target {
    Title(*const u8),
    Host(WidePath, Vec<u16>),
}

/// The target of a narrow `fopen`-style call.
fn narrow_open(rt: &Runtime, path: Narrow, mode: Narrow) -> Result<Target, HleError> {
    let writes = mode
        .read()
        .map_err(|_| HleError::InvalidParameter)?
        .is_some_and(mode_writes);
    match narrow_path(rt, path, writes)? {
        NarrowPath::Title(p) => Ok(Target::Title(p)),
        NarrowPath::Rewritten(host) => {
            Ok(Target::Host(WidePath::Rewritten(host), widen_mode(mode)?))
        }
    }
}

/// `_wfopen`.
///
/// # Safety
///
/// `path` and `mode` are NUL-terminated.
pub(crate) unsafe extern "C" fn wfopen(path: *const u16, mode: *const u16) -> File {
    guard("_wfopen", std::ptr::null_mut(), || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: the export's contract.
        let mode = unsafe { Wide::wide(mode) };
        with_crt(std::ptr::null_mut(), |rt, crt| {
            let host = wide_mode_writes(mode).and_then(|writes| wide_path(rt, path, writes));
            match host {
                // SAFETY: a terminated path and the title's mode.
                Ok(host) => unsafe { (crt.wfopen)(host.as_ptr(), mode.ptr()) },
                Err(error) => crt.fail(error, std::ptr::null_mut()),
            }
        })
    })
}

/// `_wfopen_s`.
///
/// # Safety
///
/// `out` is writable, `path` and `mode` NUL-terminated.
pub(crate) unsafe extern "C" fn wfopen_s(
    out: *mut File,
    path: *const u16,
    mode: *const u16,
) -> i32 {
    guard("_wfopen_s", EINVAL, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: the export's contract.
        let mode = unsafe { Wide::wide(mode) };
        with_crt(EINVAL, |rt, crt| {
            let host = wide_mode_writes(mode).and_then(|writes| wide_path(rt, path, writes));
            match host {
                // SAFETY: the title's output, a terminated path and its mode.
                Ok(host) => unsafe { (crt.wfopen_s)(out, host.as_ptr(), mode.ptr()) },
                Err(error) => crt.fail(error, errno_of(error)),
            }
        })
    })
}

/// `_wfsopen`.
///
/// # Safety
///
/// `path` and `mode` are NUL-terminated.
pub(crate) unsafe extern "C" fn wfsopen(path: *const u16, mode: *const u16, share: i32) -> File {
    guard("_wfsopen", std::ptr::null_mut(), || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: the export's contract.
        let mode = unsafe { Wide::wide(mode) };
        with_crt(std::ptr::null_mut(), |rt, crt| {
            let host = wide_mode_writes(mode).and_then(|writes| wide_path(rt, path, writes));
            match host {
                // SAFETY: a terminated path and the title's mode.
                Ok(host) => unsafe { (crt.wfsopen)(host.as_ptr(), mode.ptr(), share) },
                Err(error) => crt.fail(error, std::ptr::null_mut()),
            }
        })
    })
}

/// `_open(path, flags[, mode])`. It is variadic; on x64 the optional
/// integer travels in the same register either way, so it is passed on.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "C" fn open(path: *const c_char, flags: i32, mode: i32) -> i32 {
    guard("_open", -1, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path.cast()) };
        with_crt(-1, |rt, crt| {
            match narrow_path(rt, path, flags & OPEN_WRITES != 0) {
                // SAFETY: the title's terminated path.
                Ok(NarrowPath::Title(p)) => unsafe { (crt.open)(p.cast(), flags, mode) },
                // SAFETY: a terminated host path.
                Ok(NarrowPath::Rewritten(host)) => unsafe {
                    (crt.wopen)(host.as_ptr(), flags, mode)
                },
                Err(error) => crt.fail(error, -1),
            }
        })
    })
}

/// `_wopen`, variadic as [`open`].
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "C" fn wopen(path: *const u16, flags: i32, mode: i32) -> i32 {
    guard("_wopen", -1, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        with_crt(-1, |rt, crt| {
            match wide_path(rt, path, flags & OPEN_WRITES != 0) {
                // SAFETY: a terminated path.
                Ok(host) => unsafe { (crt.wopen)(host.as_ptr(), flags, mode) },
                Err(error) => crt.fail(error, -1),
            }
        })
    })
}

/// `_wstat64`.
///
/// # Safety
///
/// `path` is NUL-terminated and `stat` writable.
pub(crate) unsafe extern "C" fn wstat64(path: *const u16, stat: *mut c_void) -> i32 {
    guard("_wstat64", -1, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        with_crt(-1, |rt, crt| match wide_path(rt, path, false) {
            // SAFETY: a terminated path and the title's output.
            Ok(host) => unsafe { (crt.wstat64)(host.as_ptr(), stat) },
            Err(error) => crt.fail(error, -1),
        })
    })
}

/// `_stat64i32`.
///
/// # Safety
///
/// `path` is NUL-terminated and `stat` writable.
pub(crate) unsafe extern "C" fn stat64i32(path: *const c_char, stat: *mut c_void) -> i32 {
    guard("_stat64i32", -1, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path.cast()) };
        with_crt(-1, |rt, crt| match narrow_path(rt, path, false) {
            // SAFETY: the title's terminated path and output.
            Ok(NarrowPath::Title(p)) => unsafe { (crt.stat64i32)(p.cast(), stat) },
            // SAFETY: a terminated host path and the title's output.
            Ok(NarrowPath::Rewritten(host)) => unsafe { (crt.wstat64i32)(host.as_ptr(), stat) },
            Err(error) => crt.fail(error, -1),
        })
    })
}

/// `remove`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "C" fn remove(path: *const c_char) -> i32 {
    guard("remove", -1, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path.cast()) };
        with_crt(-1, |rt, crt| match narrow_path(rt, path, true) {
            // SAFETY: the title's terminated path.
            Ok(NarrowPath::Title(p)) => unsafe { (crt.remove)(p.cast()) },
            // SAFETY: a terminated host path.
            Ok(NarrowPath::Rewritten(host)) => unsafe { (crt.wremove)(host.as_ptr()) },
            Err(error) => crt.fail(error, -1),
        })
    })
}

/// `_wremove`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "C" fn wremove(path: *const u16) -> i32 {
    guard("_wremove", -1, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        with_crt(-1, |rt, crt| match wide_path(rt, path, true) {
            // SAFETY: a terminated path.
            Ok(host) => unsafe { (crt.wremove)(host.as_ptr()) },
            Err(error) => crt.fail(error, -1),
        })
    })
}

/// `_wchmod`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "C" fn wchmod(path: *const u16, mode: i32) -> i32 {
    guard("_wchmod", -1, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        with_crt(-1, |rt, crt| match wide_path(rt, path, true) {
            // SAFETY: a terminated path.
            Ok(host) => unsafe { (crt.wchmod)(host.as_ptr(), mode) },
            Err(error) => crt.fail(error, -1),
        })
    })
}

/// `_wutime64`.
///
/// # Safety
///
/// `path` is NUL-terminated and `times` null or readable.
pub(crate) unsafe extern "C" fn wutime64(path: *const u16, times: *mut c_void) -> i32 {
    guard("_wutime64", -1, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        with_crt(-1, |rt, crt| match wide_path(rt, path, true) {
            // SAFETY: a terminated path and the title's times.
            Ok(host) => unsafe { (crt.wutime64)(host.as_ptr(), times) },
            Err(error) => crt.fail(error, -1),
        })
    })
}

/// `_open_osfhandle`: the descriptor owns what it is given, so a title
/// file handle is given as a host duplicate, and the title handle is
/// closed once the descriptor holds it (as the handle passes to the
/// descriptor on the console).
///
/// # Safety
///
/// None beyond the CRT's.
pub(crate) unsafe extern "C" fn open_osfhandle(handle: isize, flags: i32) -> i32 {
    guard("_open_osfhandle", -1, || {
        with_crt(-1, |rt, crt| {
            let raw = handle as HANDLE;
            let Some(title) = TitleHandle::from_raw(raw as usize) else {
                // SAFETY: a host handle, judged by the CRT.
                return unsafe { (crt.open_osfhandle)(handle, flags) };
            };
            match descriptor_for(rt, crt, raw, flags) {
                Ok(fd) => {
                    if let Err(error) = rt.close(title, Kinds::CLOSABLE) {
                        tracing::warn!(%error, "a title handle given to a descriptor did not close");
                    }
                    fd
                }
                Err(error) => crt.fail(error, -1),
            }
        })
    })
}

/// A descriptor over a host duplicate of title file `raw`.
fn descriptor_for(rt: &Runtime, crt: &Crt, raw: HANDLE, flags: i32) -> Result<i32, HleError> {
    let host = rt.host_ref(raw, Kinds::one(ObjectKind::File))?;
    let mut copy: HANDLE = std::ptr::null_mut();
    // SAFETY: no arguments.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: a host handle kept open for the call, duplicated in this
    // process into our local.
    let duplicated = unsafe {
        DuplicateHandle(
            process,
            host.raw(),
            process,
            &raw mut copy,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if duplicated == 0 {
        return Err(HleError::Host(crate::boundary::last_error()));
    }
    // SAFETY: the duplicate, which the descriptor takes on success.
    let fd = unsafe { (crt.open_osfhandle)(copy as isize, flags) };
    if fd == -1 {
        // SAFETY: the CRT did not take the duplicate; it is still ours.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(copy) };
        return Err(HleError::InvalidParameter);
    }
    Ok(fd)
}

/// `std::_Fiopen(const char*, ios_base::openmode, int)`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "C" fn fiopen(path: *const c_char, mode: i32, protection: i32) -> File {
    guard("_Fiopen", std::ptr::null_mut(), || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path.cast()) };
        with_crt(std::ptr::null_mut(), |rt, crt| {
            let (Some(narrow), Some(wide)) = (crt.fiopen, crt.fiopen_wide) else {
                return crt.fail(HleError::InvalidParameter, std::ptr::null_mut());
            };
            match narrow_path(rt, path, mode & IOS_WRITES != 0) {
                // SAFETY: the title's terminated path.
                Ok(NarrowPath::Title(p)) => unsafe { narrow(p.cast(), mode, protection) },
                // SAFETY: a terminated host path.
                Ok(NarrowPath::Rewritten(host)) => unsafe { wide(host.as_ptr(), mode, protection) },
                Err(error) => crt.fail(error, std::ptr::null_mut()),
            }
        })
    })
}

/// `std::_Fiopen(const wchar_t*, ios_base::openmode, int)`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "C" fn fiopen_wide(path: *const u16, mode: i32, protection: i32) -> File {
    guard("_Fiopen", std::ptr::null_mut(), || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        with_crt(std::ptr::null_mut(), |rt, crt| {
            let Some(wide) = crt.fiopen_wide else {
                return crt.fail(HleError::InvalidParameter, std::ptr::null_mut());
            };
            match wide_path(rt, path, mode & IOS_WRITES != 0) {
                // SAFETY: a terminated path.
                Ok(host) => unsafe { wide(host.as_ptr(), mode, protection) },
                Err(error) => crt.fail(error, std::ptr::null_mut()),
            }
        })
    })
}

#[cfg(test)]
#[path = "crt_tests.rs"]
mod tests;
