//! Files: title paths on virtual drives, file handles, and the C runtime's
//! file calls.
//!
//! **The console's contract.** The Win32 file API and the C runtime's, on
//! drives of the title's own: the package read-only on `G:`, scratch space
//! on `T:`, persistent local storage on the drive the runtime reports
//! ([`drives`]).
//!
//! **What we do.** Every import that takes a path is ours. A path on a
//! virtual drive is rewritten to the host folder behind it ([`drives`]) and
//! handed to the host's own function; a narrow path on a drive goes to the
//! host's wide twin, so host folders outside the ANSI code page work. Any
//! other path reaches the host unchanged. A write to a read-only drive
//! (opening for write, creating, deleting, renaming, changing attributes)
//! fails with `ERROR_ACCESS_DENIED` before the host sees it; `OPEN_ALWAYS`
//! on a read-only drive opens an existing file only.
//!
//! File and find handles are title handles ([`crate::handles`]), so every
//! Win32 call that takes one is ours too ([`io`]): it passes the host
//! handle to the host's function. An `OVERLAPPED` whose event is a title
//! event gets the host event for the length of the call, so the host
//! signals the right object, and its own value back afterwards. The C
//! runtime's `FILE*` and descriptors are the host CRT's own objects and
//! stay so ([`crt`]); `_open_osfhandle` gets a host duplicate of a title
//! file handle, since the descriptor takes ownership of what it is given.
//!
//! **What is unknown.** `GetFinalPathNameByHandleW` returns the host path,
//! not the title's; a title that builds paths from it reaches the host
//! folder directly (it still works, without the read-only check). The
//! current directory set on a virtual drive is the host folder, and
//! `GetCurrentDirectory` reports it so. `CreateFile2`'s template handle in
//! its extended parameters is passed as is; titles are not known to use it.
//! Trailing dots and spaces in a component are kept, where Win32 would
//! drop them.

pub mod crt;
pub mod drives;
pub(crate) mod io;

use std::ffi::c_void;

use windows_sys::Win32::Foundation::{GENERIC_ALL, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Globalization::{CP_ACP, MultiByteToWideChar};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::Storage::FileSystem::{
    CREATE_ALWAYS, CREATE_NEW, CREATEFILE2_EXTENDED_PARAMETERS, CopyFileW, CreateDirectoryA,
    CreateDirectoryW, CreateFile2, CreateFileA, CreateFileW, DELETE, DeleteFileA, DeleteFileW,
    FILE_APPEND_DATA, FILE_FLAG_DELETE_ON_CLOSE, FILE_WRITE_ATTRIBUTES, FILE_WRITE_DATA,
    FILE_WRITE_EA, FIND_FIRST_EX_FLAGS, FINDEX_INFO_LEVELS, FINDEX_SEARCH_OPS, FindFirstFileExW,
    FindFirstFileW, GET_FILEEX_INFO_LEVELS, GetDiskFreeSpaceExW, GetDiskFreeSpaceW,
    GetFileAttributesA, GetFileAttributesExA, GetFileAttributesExW, GetFileAttributesW,
    INVALID_FILE_ATTRIBUTES, MOVE_FILE_FLAGS, MoveFileExW, MoveFileW, OPEN_ALWAYS, OPEN_EXISTING,
    RemoveDirectoryA, RemoveDirectoryW, SetFileAttributesW, TRUNCATE_EXISTING, WIN32_FIND_DATAW,
    WRITE_DAC, WRITE_OWNER,
};
use windows_sys::Win32::System::Environment::{SetCurrentDirectoryA, SetCurrentDirectoryW};
use windows_sys::core::{BOOL, PCSTR, PCWSTR};

use crate::boundary::{FALSE, TitleStr, fail, guard};
use crate::error::HleError;
use crate::files::drives::{Access, Translated};
use crate::objects::{KernelObject, Kinds, ObjectKind};
use crate::runtime::{Runtime, runtime};

/// A wide string from the title.
pub(crate) type Wide = TitleStr<u16>;
/// A narrow string from the title.
pub(crate) type Narrow = TitleStr<u8>;

/// The call only reads.
const READ: bool = false;
/// The call writes: refused on a read-only drive.
const WRITE: bool = true;

/// A wide title path made ready for the host.
#[derive(Debug)]
pub(crate) enum WidePath {
    /// Not on a drive: the title's own pointer.
    Title(*const u16),
    /// On a drive: the host path.
    Rewritten(Translated),
}

impl WidePath {
    /// The NUL-terminated path for the host call (null if the title's was).
    pub(crate) fn as_ptr(&self) -> *const u16 {
        match self {
            Self::Title(path) => *path,
            Self::Rewritten(host) => host.as_ptr(),
        }
    }

    /// The drive's access, for a rewritten path.
    pub(crate) const fn drive_access(&self) -> Option<Access> {
        match self {
            Self::Title(_) => None,
            Self::Rewritten(host) => Some(host.access()),
        }
    }
}

/// A narrow title path made ready for the host.
#[derive(Debug)]
pub(crate) enum NarrowPath {
    /// Not on a drive: the title's own pointer, for the narrow function.
    Title(*const u8),
    /// On a drive: the host path, for the wide function.
    Rewritten(Translated),
}

/// The host form of the wide title path `path`; with `write`, a path on a
/// read-only drive is refused.
pub(crate) fn wide_path(rt: &Runtime, path: Wide, write: bool) -> Result<WidePath, HleError> {
    let Some(text) = path.read().map_err(|_| HleError::PathTooLong)? else {
        return Ok(WidePath::Title(path.ptr()));
    };
    match checked(rt.drives().translate(text)?, write)? {
        Some(host) => Ok(WidePath::Rewritten(host)),
        None => Ok(WidePath::Title(path.ptr())),
    }
}

/// The host form of the narrow title path `path`, decoded from the ANSI
/// code page as the host would decode it; with `write`, a path on a
/// read-only drive is refused.
pub(crate) fn narrow_path(rt: &Runtime, path: Narrow, write: bool) -> Result<NarrowPath, HleError> {
    let Some(bytes) = path.read().map_err(|_| HleError::PathTooLong)? else {
        return Ok(NarrowPath::Title(path.ptr()));
    };
    let drives = rt.drives();
    if !drives.is_on_drive(bytes) {
        return Ok(NarrowPath::Title(path.ptr()));
    }
    let wide = ansi_to_wide(bytes)?;
    match checked(drives.translate(&wide)?, write)? {
        Some(host) => Ok(NarrowPath::Rewritten(host)),
        None => Ok(NarrowPath::Title(path.ptr())),
    }
}

/// `translated`, unless it is on a read-only drive and the call writes.
fn checked(translated: Option<Translated>, write: bool) -> Result<Option<Translated>, HleError> {
    match translated {
        Some(host) if write && host.access() == Access::ReadOnly => Err(HleError::ReadOnly),
        other => Ok(other),
    }
}

/// `bytes` in the ANSI code page, as UTF-16.
fn ansi_to_wide(bytes: &[u8]) -> Result<Vec<u16>, HleError> {
    let len = i32::try_from(bytes.len()).map_err(|_| HleError::PathTooLong)?;
    // SAFETY: a sizing call over our slice.
    let units =
        unsafe { MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), len, std::ptr::null_mut(), 0) };
    let count = usize::try_from(units).map_err(|_| HleError::InvalidParameter)?;
    let mut wide = vec![0_u16; count];
    // SAFETY: `wide` has room for the `units` units the sizing call reported.
    let written =
        unsafe { MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), len, wide.as_mut_ptr(), units) };
    if written != units {
        return Err(HleError::InvalidParameter);
    }
    Ok(wide)
}

/// Runs `call` with the host form of wide `path`; `failure` with the error
/// as the last error if it cannot be used.
fn on_wide<R>(path: Wide, write: bool, failure: R, call: impl FnOnce(*const u16) -> R) -> R {
    match wide_path(runtime(), path, write) {
        Ok(host) => call(host.as_ptr()),
        Err(error) => fail(error.win32(), failure),
    }
}

/// Runs `narrow` with the title's narrow `path` when it is not on a drive,
/// else `wide` with the host path; `failure` with the error as the last
/// error if it cannot be used.
fn on_narrow<R>(
    path: Narrow,
    write: bool,
    failure: R,
    narrow: impl FnOnce(*const u8) -> R,
    wide: impl FnOnce(*const u16) -> R,
) -> R {
    match narrow_path(runtime(), path, write) {
        Ok(NarrowPath::Title(path)) => narrow(path),
        Ok(NarrowPath::Rewritten(host)) => wide(host.as_ptr()),
        Err(error) => fail(error.win32(), failure),
    }
}

/// Whether a `CreateFile` with this access, disposition and flags writes.
#[must_use]
pub const fn create_writes(access: u32, disposition: u32, flags: u32) -> bool {
    const WRITE_ACCESS: u32 = GENERIC_WRITE
        | GENERIC_ALL
        | FILE_WRITE_DATA
        | FILE_APPEND_DATA
        | FILE_WRITE_ATTRIBUTES
        | FILE_WRITE_EA
        | DELETE
        | WRITE_DAC
        | WRITE_OWNER;
    access & WRITE_ACCESS != 0
        || matches!(disposition, CREATE_NEW | CREATE_ALWAYS | TRUNCATE_EXISTING)
        || flags & FILE_FLAG_DELETE_ON_CLOSE != 0
}

/// The disposition a `CreateFile` passes to the host for a file on a drive
/// with `drive` access (`None`: on no drive). Read-only drives refuse
/// writes and open with `OPEN_ALWAYS` only what exists.
///
/// # Errors
///
/// [`HleError::ReadOnly`] for a write on a read-only drive.
pub const fn host_disposition(
    access: u32,
    disposition: u32,
    flags: u32,
    drive: Option<Access>,
) -> Result<u32, HleError> {
    if !matches!(drive, Some(Access::ReadOnly)) {
        return Ok(disposition);
    }
    if create_writes(access, disposition, flags) {
        return Err(HleError::ReadOnly);
    }
    Ok(if disposition == OPEN_ALWAYS {
        OPEN_EXISTING
    } else {
        disposition
    })
}

/// The arguments of `CreateFileW` and `CreateFileA` beyond the path.
struct Create {
    access: u32,
    share: u32,
    security: *const SECURITY_ATTRIBUTES,
    disposition: u32,
    flags: u32,
    template: HANDLE,
}

/// `CreateFileW`.
///
/// # Safety
///
/// As the host's: `path` is NUL-terminated, `security` null or valid.
pub(crate) unsafe extern "system" fn create_file_w(
    path: PCWSTR,
    access: u32,
    share: u32,
    security: *const SECURITY_ATTRIBUTES,
    disposition: u32,
    flags: u32,
    template: HANDLE,
) -> HANDLE {
    guard("CreateFileW", INVALID_HANDLE_VALUE, || {
        let create = Create {
            access,
            share,
            security,
            disposition,
            flags,
            template,
        };
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        let rt = runtime();
        wide_path(rt, path, READ)
            .and_then(|host| create_file(rt, &host, &create))
            .unwrap_or_else(|error| fail(error.win32(), INVALID_HANDLE_VALUE))
    })
}

/// `CreateFileA`: a path on a drive opens through the wide function.
///
/// # Safety
///
/// As [`create_file_w`].
pub(crate) unsafe extern "system" fn create_file_a(
    path: PCSTR,
    access: u32,
    share: u32,
    security: *const SECURITY_ATTRIBUTES,
    disposition: u32,
    flags: u32,
    template: HANDLE,
) -> HANDLE {
    guard("CreateFileA", INVALID_HANDLE_VALUE, || {
        let create = Create {
            access,
            share,
            security,
            disposition,
            flags,
            template,
        };
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path) };
        let rt = runtime();
        let opened = match narrow_path(rt, path, READ) {
            Ok(NarrowPath::Rewritten(host)) => create_file(rt, &WidePath::Rewritten(host), &create),
            Ok(NarrowPath::Title(path)) => create_file_narrow(rt, path, &create),
            Err(error) => Err(error),
        };
        opened.unwrap_or_else(|error| fail(error.win32(), INVALID_HANDLE_VALUE))
    })
}

/// The host's `CreateFileW` on `host`, adopted as a title file handle.
fn create_file(rt: &Runtime, host: &WidePath, create: &Create) -> Result<HANDLE, HleError> {
    let disposition = host_disposition(
        create.access,
        create.disposition,
        create.flags,
        host.drive_access(),
    )?;
    let template = template_ref(rt, create.template)?;
    // SAFETY: a NUL-terminated host path, the title's other arguments and a
    // host template handle kept open for the call.
    let raw = unsafe {
        CreateFileW(
            host.as_ptr(),
            create.access,
            create.share,
            create.security,
            disposition,
            create.flags,
            template
                .as_ref()
                .map_or(std::ptr::null_mut(), crate::runtime::HostRef::raw),
        )
    };
    Ok(rt.adopt_created(ObjectKind::File, raw))
}

/// The host's `CreateFileA` for a path on no drive.
fn create_file_narrow(rt: &Runtime, path: PCSTR, create: &Create) -> Result<HANDLE, HleError> {
    let template = template_ref(rt, create.template)?;
    // SAFETY: the title's arguments, with a host template handle kept open
    // for the call.
    let raw = unsafe {
        CreateFileA(
            path,
            create.access,
            create.share,
            create.security,
            create.disposition,
            create.flags,
            template
                .as_ref()
                .map_or(std::ptr::null_mut(), crate::runtime::HostRef::raw),
        )
    };
    Ok(rt.adopt_created(ObjectKind::File, raw))
}

/// The host side of a `CreateFile` template handle, if one is given.
fn template_ref(
    rt: &Runtime,
    template: HANDLE,
) -> Result<Option<crate::runtime::HostRef>, HleError> {
    if template.is_null() {
        return Ok(None);
    }
    rt.host_ref(template, Kinds::one(ObjectKind::File))
        .map(Some)
}

/// `CreateFile2`.
///
/// # Safety
///
/// As [`create_file_w`]; `parameters` is null or valid.
pub(crate) unsafe extern "system" fn create_file_2(
    path: PCWSTR,
    access: u32,
    share: u32,
    disposition: u32,
    parameters: *const CREATEFILE2_EXTENDED_PARAMETERS,
) -> HANDLE {
    guard("CreateFile2", INVALID_HANDLE_VALUE, || {
        let flags = if parameters.is_null() {
            0
        } else {
            // SAFETY: the title's readable parameters.
            unsafe { (*parameters).dwFileFlags }
        };
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        let rt = runtime();
        let opened = wide_path(rt, path, READ).and_then(|host| {
            let disposition = host_disposition(access, disposition, flags, host.drive_access())?;
            // SAFETY: a NUL-terminated host path and the title's arguments.
            let raw = unsafe { CreateFile2(host.as_ptr(), access, share, disposition, parameters) };
            Ok(rt.adopt_created(ObjectKind::File, raw))
        });
        opened.unwrap_or_else(|error| fail(error.win32(), INVALID_HANDLE_VALUE))
    })
}

/// `DeleteFileW`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "system" fn delete_file_w(path: PCWSTR) -> BOOL {
    guard("DeleteFileW", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: a NUL-terminated host path.
        on_wide(path, WRITE, FALSE, |host| unsafe { DeleteFileW(host) })
    })
}

/// `DeleteFileA`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "system" fn delete_file_a(path: PCSTR) -> BOOL {
    guard("DeleteFileA", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path) };
        on_narrow(
            path,
            WRITE,
            FALSE,
            // SAFETY: the title's terminated path.
            |p| unsafe { DeleteFileA(p) },
            // SAFETY: a NUL-terminated host path.
            |host| unsafe { DeleteFileW(host) },
        )
    })
}

/// `CreateDirectoryW`.
///
/// # Safety
///
/// `path` is NUL-terminated, `security` null or valid.
pub(crate) unsafe extern "system" fn create_directory_w(
    path: PCWSTR,
    security: *const SECURITY_ATTRIBUTES,
) -> BOOL {
    guard("CreateDirectoryW", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: a NUL-terminated host path and the title's attributes.
        on_wide(path, WRITE, FALSE, |host| unsafe {
            CreateDirectoryW(host, security)
        })
    })
}

/// `CreateDirectoryA`.
///
/// # Safety
///
/// As [`create_directory_w`].
pub(crate) unsafe extern "system" fn create_directory_a(
    path: PCSTR,
    security: *const SECURITY_ATTRIBUTES,
) -> BOOL {
    guard("CreateDirectoryA", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path) };
        on_narrow(
            path,
            WRITE,
            FALSE,
            // SAFETY: the title's terminated path and attributes.
            |p| unsafe { CreateDirectoryA(p, security) },
            // SAFETY: a NUL-terminated host path and the title's attributes.
            |host| unsafe { CreateDirectoryW(host, security) },
        )
    })
}

/// `RemoveDirectoryW`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "system" fn remove_directory_w(path: PCWSTR) -> BOOL {
    guard("RemoveDirectoryW", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: a NUL-terminated host path.
        on_wide(path, WRITE, FALSE, |host| unsafe { RemoveDirectoryW(host) })
    })
}

/// `RemoveDirectoryA`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "system" fn remove_directory_a(path: PCSTR) -> BOOL {
    guard("RemoveDirectoryA", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path) };
        on_narrow(
            path,
            WRITE,
            FALSE,
            // SAFETY: the title's terminated path.
            |p| unsafe { RemoveDirectoryA(p) },
            // SAFETY: a NUL-terminated host path.
            |host| unsafe { RemoveDirectoryW(host) },
        )
    })
}

/// `GetFileAttributesW`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "system" fn get_file_attributes_w(path: PCWSTR) -> u32 {
    let failed = INVALID_FILE_ATTRIBUTES;
    guard("GetFileAttributesW", failed, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: a NUL-terminated host path.
        on_wide(path, READ, failed, |host| unsafe {
            GetFileAttributesW(host)
        })
    })
}

/// `GetFileAttributesA`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "system" fn get_file_attributes_a(path: PCSTR) -> u32 {
    let failed = INVALID_FILE_ATTRIBUTES;
    guard("GetFileAttributesA", failed, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path) };
        on_narrow(
            path,
            READ,
            failed,
            // SAFETY: the title's terminated path.
            |p| unsafe { GetFileAttributesA(p) },
            // SAFETY: a NUL-terminated host path.
            |host| unsafe { GetFileAttributesW(host) },
        )
    })
}

/// `GetFileAttributesExW`.
///
/// # Safety
///
/// `path` is NUL-terminated and `info` writable for `level`'s structure.
pub(crate) unsafe extern "system" fn get_file_attributes_ex_w(
    path: PCWSTR,
    level: GET_FILEEX_INFO_LEVELS,
    info: *mut c_void,
) -> BOOL {
    guard("GetFileAttributesExW", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: a NUL-terminated host path and the title's output.
        on_wide(path, READ, FALSE, |host| unsafe {
            GetFileAttributesExW(host, level, info)
        })
    })
}

/// `GetFileAttributesExA`. The structure it fills has no names, so a path
/// on a drive is served by the wide function.
///
/// # Safety
///
/// As [`get_file_attributes_ex_w`].
pub(crate) unsafe extern "system" fn get_file_attributes_ex_a(
    path: PCSTR,
    level: GET_FILEEX_INFO_LEVELS,
    info: *mut c_void,
) -> BOOL {
    guard("GetFileAttributesExA", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path) };
        on_narrow(
            path,
            READ,
            FALSE,
            // SAFETY: the title's terminated path and output.
            |p| unsafe { GetFileAttributesExA(p, level, info) },
            // SAFETY: a NUL-terminated host path and the title's output.
            |host| unsafe { GetFileAttributesExW(host, level, info) },
        )
    })
}

/// `SetFileAttributesW`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "system" fn set_file_attributes_w(path: PCWSTR, attributes: u32) -> BOOL {
    guard("SetFileAttributesW", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: a NUL-terminated host path.
        on_wide(path, WRITE, FALSE, |host| unsafe {
            SetFileAttributesW(host, attributes)
        })
    })
}

/// `FindFirstFileW`: the find handle is a title handle.
///
/// # Safety
///
/// `path` is NUL-terminated and `data` writable.
pub(crate) unsafe extern "system" fn find_first_file_w(
    path: PCWSTR,
    data: *mut WIN32_FIND_DATAW,
) -> HANDLE {
    let failed = INVALID_HANDLE_VALUE;
    guard("FindFirstFileW", failed, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: a NUL-terminated host path and the title's output.
        let raw = on_wide(path, READ, failed, |host| unsafe {
            FindFirstFileW(host, data)
        });
        adopt_find(runtime(), raw)
    })
}

/// `FindFirstFileExW`: the find handle is a title handle.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn find_first_file_ex_w(
    path: PCWSTR,
    level: FINDEX_INFO_LEVELS,
    data: *mut c_void,
    search: FINDEX_SEARCH_OPS,
    filter: *const c_void,
    flags: FIND_FIRST_EX_FLAGS,
) -> HANDLE {
    let failed = INVALID_HANDLE_VALUE;
    guard("FindFirstFileExW", failed, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        let raw = on_wide(path, READ, failed, |host| {
            // SAFETY: a NUL-terminated host path and the title's arguments.
            unsafe { FindFirstFileExW(host, level, data, search, filter, flags) }
        });
        adopt_find(runtime(), raw)
    })
}

/// A title handle for the host find handle `raw`.
pub(crate) fn adopt_find(rt: &Runtime, raw: HANDLE) -> HANDLE {
    if raw == INVALID_HANDLE_VALUE || raw.is_null() {
        return INVALID_HANDLE_VALUE;
    }
    // SAFETY: a find handle the host just made for this call.
    let object = unsafe { KernelObject::adopt_find(raw) };
    rt.adopt(object)
        .unwrap_or_else(|error| fail(error.win32(), INVALID_HANDLE_VALUE))
}

/// `MoveFileExW`: both paths are rewritten, and both must be writable.
///
/// # Safety
///
/// `from` is NUL-terminated, `to` null or NUL-terminated.
pub(crate) unsafe extern "system" fn move_file_ex_w(
    from: PCWSTR,
    to: PCWSTR,
    flags: MOVE_FILE_FLAGS,
) -> BOOL {
    guard("MoveFileExW", FALSE, || {
        // SAFETY: the export's contract.
        let from = unsafe { Wide::wide(from) };
        // SAFETY: the export's contract.
        let to = unsafe { Wide::wide(to) };
        // SAFETY: NUL-terminated host paths.
        on_two_paths(from, to, WRITE, |a, b| unsafe { MoveFileExW(a, b, flags) })
    })
}

/// `MoveFileW`.
///
/// # Safety
///
/// Both paths are NUL-terminated.
pub(crate) unsafe extern "system" fn move_file_w(from: PCWSTR, to: PCWSTR) -> BOOL {
    guard("MoveFileW", FALSE, || {
        // SAFETY: the export's contract.
        let from = unsafe { Wide::wide(from) };
        // SAFETY: the export's contract.
        let to = unsafe { Wide::wide(to) };
        // SAFETY: NUL-terminated host paths.
        on_two_paths(from, to, WRITE, |a, b| unsafe { MoveFileW(a, b) })
    })
}

/// `CopyFileW`: the source may be read-only, the target may not.
///
/// # Safety
///
/// Both paths are NUL-terminated.
pub(crate) unsafe extern "system" fn copy_file_w(
    from: PCWSTR,
    to: PCWSTR,
    fail_if_exists: BOOL,
) -> BOOL {
    guard("CopyFileW", FALSE, || {
        // SAFETY: the export's contract.
        let from = unsafe { Wide::wide(from) };
        // SAFETY: the export's contract.
        let to = unsafe { Wide::wide(to) };
        // SAFETY: NUL-terminated host paths.
        on_two_paths(from, to, READ, |a, b| unsafe {
            CopyFileW(a, b, fail_if_exists)
        })
    })
}

/// Runs `call` with both paths' host forms; the target is always written,
/// the source with `source_write`.
fn on_two_paths(
    from: Wide,
    to: Wide,
    source_write: bool,
    call: impl FnOnce(PCWSTR, PCWSTR) -> BOOL,
) -> BOOL {
    let rt = runtime();
    let paths =
        wide_path(rt, from, source_write).and_then(|from| Ok((from, wide_path(rt, to, WRITE)?)));
    match paths {
        Ok((from, to)) => call(from.as_ptr(), to.as_ptr()),
        Err(error) => fail(error.win32(), FALSE),
    }
}

/// `GetDiskFreeSpaceExW`: a drive answers for the host volume its folder
/// is on.
///
/// # Safety
///
/// `path` null or NUL-terminated; the outputs null or writable.
pub(crate) unsafe extern "system" fn get_disk_free_space_ex_w(
    path: PCWSTR,
    available: *mut u64,
    total: *mut u64,
    free: *mut u64,
) -> BOOL {
    guard("GetDiskFreeSpaceExW", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        on_wide(path, READ, FALSE, |host| {
            // SAFETY: a NUL-terminated host path and the title's outputs.
            unsafe { GetDiskFreeSpaceExW(host, available, total, free) }
        })
    })
}

/// `GetDiskFreeSpaceW`: wants a volume root, so a drive answers for the
/// root of the host volume its folder is on.
///
/// # Safety
///
/// As [`get_disk_free_space_ex_w`].
pub(crate) unsafe extern "system" fn get_disk_free_space_w(
    root: PCWSTR,
    sectors_per_cluster: *mut u32,
    bytes_per_sector: *mut u32,
    free_clusters: *mut u32,
    clusters: *mut u32,
) -> BOOL {
    guard("GetDiskFreeSpaceW", FALSE, || {
        // SAFETY: the export's contract.
        let root = unsafe { Wide::wide(root) };
        let host = match wide_path(runtime(), root, READ) {
            Ok(host) => host,
            Err(error) => return fail(error.win32(), FALSE),
        };
        let volume = match &host {
            WidePath::Rewritten(path) => drives::volume_root(path.wide()),
            WidePath::Title(_) => None,
        };
        let root = volume.as_ref().map_or(host.as_ptr(), Vec::as_ptr);
        // SAFETY: a NUL-terminated root and the title's outputs.
        unsafe {
            GetDiskFreeSpaceW(
                root,
                sectors_per_cluster,
                bytes_per_sector,
                free_clusters,
                clusters,
            )
        }
    })
}

/// `SetCurrentDirectoryW`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "system" fn set_current_directory_w(path: PCWSTR) -> BOOL {
    guard("SetCurrentDirectoryW", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Wide::wide(path) };
        // SAFETY: a NUL-terminated host path.
        on_wide(path, READ, FALSE, |host| unsafe {
            SetCurrentDirectoryW(host)
        })
    })
}

/// `SetCurrentDirectoryA`.
///
/// # Safety
///
/// `path` is NUL-terminated.
pub(crate) unsafe extern "system" fn set_current_directory_a(path: PCSTR) -> BOOL {
    guard("SetCurrentDirectoryA", FALSE, || {
        // SAFETY: the export's contract.
        let path = unsafe { Narrow::narrow(path) };
        on_narrow(
            path,
            READ,
            FALSE,
            // SAFETY: the title's terminated path.
            |p| unsafe { SetCurrentDirectoryA(p) },
            // SAFETY: a NUL-terminated host path.
            |host| unsafe { SetCurrentDirectoryW(host) },
        )
    })
}

#[cfg(test)]
#[path = "files_tests.rs"]
mod tests;
