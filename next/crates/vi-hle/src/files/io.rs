//! The Win32 calls that take a file or find handle: each passes the host
//! handle behind a title handle (or a host handle as it is) to the host's
//! own function. See [`super`] for the contract.

use std::ffi::c_void;

use windows_sys::Win32::Foundation::{FILETIME, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_INFO_BY_HANDLE_CLASS, FILE_TYPE_UNKNOWN, FindClose,
    FindNextFileW, FlushFileBuffers, GETFINALPATHNAMEBYHANDLE_FLAGS, GetFileInformationByHandle,
    GetFileInformationByHandleEx, GetFileSize, GetFileSizeEx, GetFileTime, GetFileType,
    GetFinalPathNameByHandleW, INVALID_FILE_SIZE, INVALID_SET_FILE_POINTER, LOCK_FILE_FLAGS,
    LockFileEx, ReadFile, SET_FILE_POINTER_MOVE_METHOD, SetEndOfFile,
    SetFileCompletionNotificationModes, SetFileInformationByHandle, SetFilePointer,
    SetFilePointerEx, SetFileTime, UnlockFileEx, WIN32_FIND_DATAW, WriteFile,
};
use windows_sys::Win32::System::IO::{
    CancelIo, CancelIoEx, CreateIoCompletionPort, DeviceIoControl, GetOverlappedResult,
    GetOverlappedResultEx, OVERLAPPED,
};
use windows_sys::core::{BOOL, PWSTR};

use crate::boundary::{FALSE, TRUE, fail, guard};
use crate::error::HleError;
use crate::handles::TitleHandle;
use crate::objects::{Kinds, ObjectKind};
use crate::runtime::{HostRef, Runtime, runtime};

const FILES: Kinds = Kinds::one(ObjectKind::File);
const FINDS: Kinds = Kinds::one(ObjectKind::Find);

/// An `OVERLAPPED` whose event, if a title event, holds the host event for
/// as long as this lives, and its own value again afterwards. The two low
/// bits of the event (bit 0 keeps a completion off the port) are kept.
pub(crate) struct OverlappedEvent {
    overlapped: *mut OVERLAPPED,
    title: HANDLE,
    host: Option<HostRef>,
}

/// An `OVERLAPPED` pointer from the title, vouched for when wrapped.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TitleOverlapped(*mut OVERLAPPED);

impl TitleOverlapped {
    /// Wraps `overlapped`.
    ///
    /// # Safety
    ///
    /// `overlapped` is null or a writable `OVERLAPPED` that no other thread
    /// writes while the call it is for lasts, as the title must leave the
    /// `OVERLAPPED` of an I/O call in progress alone.
    pub(crate) const unsafe fn new(overlapped: *mut OVERLAPPED) -> Self {
        Self(overlapped)
    }
}

impl OverlappedEvent {
    /// Swaps in the host event of `overlapped` (null for none).
    pub(crate) fn swap(rt: &Runtime, overlapped: TitleOverlapped) -> Result<Self, HleError> {
        let overlapped = overlapped.0;
        let mut swapped = Self {
            overlapped,
            title: std::ptr::null_mut(),
            host: None,
        };
        if overlapped.is_null() {
            return Ok(swapped);
        }
        // SAFETY: a readable OVERLAPPED, vouched for when wrapped.
        let event = unsafe { (*overlapped).hEvent };
        if TitleHandle::from_raw(event as usize).is_none() {
            return Ok(swapped);
        }
        let host = rt.host_ref(event, Kinds::one(ObjectKind::Event))?;
        let low = event as usize & 3;
        // SAFETY: a writable OVERLAPPED, vouched for when wrapped.
        unsafe { (*overlapped).hEvent = (host.raw() as usize | low) as HANDLE };
        swapped.title = event;
        swapped.host = Some(host);
        Ok(swapped)
    }
}

impl Drop for OverlappedEvent {
    fn drop(&mut self) {
        if self.host.is_some() {
            // SAFETY: the OVERLAPPED `swap` wrote, still the caller's.
            unsafe { (*self.overlapped).hEvent = self.title };
        }
    }
}

/// Runs `call` with the host file handle and the `OVERLAPPED` holding its
/// host event; `FALSE` with the error as the last error if either cannot
/// be used.
fn with_overlapped(
    file: HANDLE,
    overlapped: TitleOverlapped,
    call: impl FnOnce(HANDLE, *mut OVERLAPPED) -> BOOL,
) -> BOOL {
    let rt = runtime();
    let host = match rt.host_ref(file, FILES) {
        Ok(host) => host,
        Err(error) => return fail(error.win32(), FALSE),
    };
    match OverlappedEvent::swap(rt, overlapped) {
        Ok(_event) => call(host.raw(), overlapped.0),
        Err(error) => fail(error.win32(), FALSE),
    }
}

/// `ReadFile`. The write observer hears of the buffer first.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn read_file(
    file: HANDLE,
    buffer: *mut u8,
    len: u32,
    read: *mut u32,
    overlapped: *mut OVERLAPPED,
) -> BOOL {
    guard("ReadFile", FALSE, || {
        if let Ok(bytes) = usize::try_from(len) {
            runtime().will_write(buffer as usize, bytes);
        }
        // SAFETY: the export's contract.
        let overlapped = unsafe { TitleOverlapped::new(overlapped) };
        with_overlapped(file, overlapped, |raw, overlapped| {
            // SAFETY: a host handle and OVERLAPPED ready for the call, and
            // the title's other arguments.
            unsafe { ReadFile(raw, buffer, len, read, overlapped) }
        })
    })
}

/// `WriteFile`.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn write_file(
    file: HANDLE,
    buffer: *const u8,
    len: u32,
    written: *mut u32,
    overlapped: *mut OVERLAPPED,
) -> BOOL {
    guard("WriteFile", FALSE, || {
        // SAFETY: the export's contract.
        let overlapped = unsafe { TitleOverlapped::new(overlapped) };
        with_overlapped(file, overlapped, |raw, overlapped| {
            // SAFETY: a host handle and OVERLAPPED ready for the call, and
            // the title's other arguments.
            unsafe { WriteFile(raw, buffer, len, written, overlapped) }
        })
    })
}

/// `GetOverlappedResult`: the host waits on the host event.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn get_overlapped_result(
    file: HANDLE,
    overlapped: *const OVERLAPPED,
    transferred: *mut u32,
    wait: BOOL,
) -> BOOL {
    guard("GetOverlappedResult", FALSE, || {
        // SAFETY: the export's contract.
        let overlapped = unsafe { TitleOverlapped::new(overlapped.cast_mut()) };
        with_overlapped(file, overlapped, |raw, overlapped| {
            // SAFETY: a host handle and OVERLAPPED ready for the call, and
            // the title's other arguments.
            unsafe { GetOverlappedResult(raw, overlapped, transferred, wait) }
        })
    })
}

/// `GetOverlappedResultEx`.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn get_overlapped_result_ex(
    file: HANDLE,
    overlapped: *const OVERLAPPED,
    transferred: *mut u32,
    ms: u32,
    alertable: BOOL,
) -> BOOL {
    guard("GetOverlappedResultEx", FALSE, || {
        // SAFETY: the export's contract.
        let overlapped = unsafe { TitleOverlapped::new(overlapped.cast_mut()) };
        with_overlapped(file, overlapped, |raw, overlapped| {
            // SAFETY: a host handle and OVERLAPPED ready for the call, and
            // the title's other arguments.
            unsafe { GetOverlappedResultEx(raw, overlapped, transferred, ms, alertable) }
        })
    })
}

/// `DeviceIoControl`.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn device_io_control(
    device: HANDLE,
    code: u32,
    input: *const c_void,
    input_len: u32,
    output: *mut c_void,
    output_len: u32,
    returned: *mut u32,
    overlapped: *mut OVERLAPPED,
) -> BOOL {
    guard("DeviceIoControl", FALSE, || {
        // SAFETY: the export's contract.
        let overlapped = unsafe { TitleOverlapped::new(overlapped) };
        with_overlapped(device, overlapped, |raw, overlapped| {
            // SAFETY: a host handle and OVERLAPPED ready for the call, and
            // the title's other arguments.
            unsafe {
                DeviceIoControl(
                    raw, code, input, input_len, output, output_len, returned, overlapped,
                )
            }
        })
    })
}

/// `LockFileEx`.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn lock_file_ex(
    file: HANDLE,
    flags: LOCK_FILE_FLAGS,
    reserved: u32,
    low: u32,
    high: u32,
    overlapped: *mut OVERLAPPED,
) -> BOOL {
    guard("LockFileEx", FALSE, || {
        // SAFETY: the export's contract.
        let overlapped = unsafe { TitleOverlapped::new(overlapped) };
        with_overlapped(file, overlapped, |raw, overlapped| {
            // SAFETY: a host handle and OVERLAPPED ready for the call, and
            // the title's other arguments.
            unsafe { LockFileEx(raw, flags, reserved, low, high, overlapped) }
        })
    })
}

/// `UnlockFileEx`.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn unlock_file_ex(
    file: HANDLE,
    reserved: u32,
    low: u32,
    high: u32,
    overlapped: *mut OVERLAPPED,
) -> BOOL {
    guard("UnlockFileEx", FALSE, || {
        // SAFETY: the export's contract.
        let overlapped = unsafe { TitleOverlapped::new(overlapped) };
        with_overlapped(file, overlapped, |raw, overlapped| {
            // SAFETY: a host handle and OVERLAPPED ready for the call, and
            // the title's other arguments.
            unsafe { UnlockFileEx(raw, reserved, low, high, overlapped) }
        })
    })
}

/// `SetFilePointer`.
///
/// # Safety
///
/// `high` is null or a readable and writable `LONG`.
pub(crate) unsafe extern "system" fn set_file_pointer(
    file: HANDLE,
    low: i32,
    high: *mut i32,
    method: SET_FILE_POINTER_MOVE_METHOD,
) -> u32 {
    let failed = INVALID_SET_FILE_POINTER;
    guard("SetFilePointer", failed, || {
        runtime().with_host(file, FILES, failed, |raw| {
            // SAFETY: a host handle kept open for the call; the title's pointer.
            unsafe { SetFilePointer(raw, low, high, method) }
        })
    })
}

/// `SetFilePointerEx`.
///
/// # Safety
///
/// `position` is null or writable.
pub(crate) unsafe extern "system" fn set_file_pointer_ex(
    file: HANDLE,
    distance: i64,
    position: *mut i64,
    method: SET_FILE_POINTER_MOVE_METHOD,
) -> BOOL {
    guard("SetFilePointerEx", FALSE, || {
        runtime().with_host(file, FILES, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call; the title's pointer.
            unsafe { SetFilePointerEx(raw, distance, position, method) }
        })
    })
}

/// `GetFileSize`.
///
/// # Safety
///
/// `high` is null or writable.
pub(crate) unsafe extern "system" fn get_file_size(file: HANDLE, high: *mut u32) -> u32 {
    guard("GetFileSize", INVALID_FILE_SIZE, || {
        runtime().with_host(file, FILES, INVALID_FILE_SIZE, |raw| {
            // SAFETY: a host handle kept open for the call; the title's pointer.
            unsafe { GetFileSize(raw, high) }
        })
    })
}

/// `GetFileSizeEx`.
///
/// # Safety
///
/// `size` is writable.
pub(crate) unsafe extern "system" fn get_file_size_ex(file: HANDLE, size: *mut i64) -> BOOL {
    guard("GetFileSizeEx", FALSE, || {
        // SAFETY: a host handle kept open for the call; the title's pointer.
        runtime().with_host(file, FILES, FALSE, |raw| unsafe {
            GetFileSizeEx(raw, size)
        })
    })
}

/// `GetFileType`.
///
/// # Safety
///
/// None beyond the host's.
pub(crate) unsafe extern "system" fn get_file_type(file: HANDLE) -> u32 {
    guard("GetFileType", FILE_TYPE_UNKNOWN, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(file, FILES, FILE_TYPE_UNKNOWN, |raw| unsafe {
            GetFileType(raw)
        })
    })
}

/// `GetFileTime`.
///
/// # Safety
///
/// The three pointers are null or writable.
pub(crate) unsafe extern "system" fn get_file_time(
    file: HANDLE,
    creation: *mut FILETIME,
    access: *mut FILETIME,
    write: *mut FILETIME,
) -> BOOL {
    guard("GetFileTime", FALSE, || {
        runtime().with_host(file, FILES, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call; the title's pointers.
            unsafe { GetFileTime(raw, creation, access, write) }
        })
    })
}

/// `SetFileTime`.
///
/// # Safety
///
/// The three pointers are null or readable.
pub(crate) unsafe extern "system" fn set_file_time(
    file: HANDLE,
    creation: *const FILETIME,
    access: *const FILETIME,
    write: *const FILETIME,
) -> BOOL {
    guard("SetFileTime", FALSE, || {
        runtime().with_host(file, FILES, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call; the title's pointers.
            unsafe { SetFileTime(raw, creation, access, write) }
        })
    })
}

/// `FlushFileBuffers`.
///
/// # Safety
///
/// None beyond the host's.
pub(crate) unsafe extern "system" fn flush_file_buffers(file: HANDLE) -> BOOL {
    guard("FlushFileBuffers", FALSE, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(file, FILES, FALSE, |raw| unsafe { FlushFileBuffers(raw) })
    })
}

/// `SetEndOfFile`.
///
/// # Safety
///
/// None beyond the host's.
pub(crate) unsafe extern "system" fn set_end_of_file(file: HANDLE) -> BOOL {
    guard("SetEndOfFile", FALSE, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(file, FILES, FALSE, |raw| unsafe { SetEndOfFile(raw) })
    })
}

/// `GetFileInformationByHandle`.
///
/// # Safety
///
/// `info` is writable.
pub(crate) unsafe extern "system" fn get_file_information_by_handle(
    file: HANDLE,
    info: *mut BY_HANDLE_FILE_INFORMATION,
) -> BOOL {
    guard("GetFileInformationByHandle", FALSE, || {
        runtime().with_host(file, FILES, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call; the title's output.
            unsafe { GetFileInformationByHandle(raw, info) }
        })
    })
}

/// `GetFileInformationByHandleEx`.
///
/// # Safety
///
/// `info` is writable for `size` bytes.
pub(crate) unsafe extern "system" fn get_file_information_by_handle_ex(
    file: HANDLE,
    class: FILE_INFO_BY_HANDLE_CLASS,
    info: *mut c_void,
    size: u32,
) -> BOOL {
    guard("GetFileInformationByHandleEx", FALSE, || {
        runtime().with_host(file, FILES, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call; the title's output.
            unsafe { GetFileInformationByHandleEx(raw, class, info, size) }
        })
    })
}

/// `SetFileInformationByHandle`. A rename through it (`FileRenameInfo`)
/// carries a path the host takes as is.
///
/// # Safety
///
/// `info` is readable for `size` bytes.
pub(crate) unsafe extern "system" fn set_file_information_by_handle(
    file: HANDLE,
    class: FILE_INFO_BY_HANDLE_CLASS,
    info: *const c_void,
    size: u32,
) -> BOOL {
    guard("SetFileInformationByHandle", FALSE, || {
        runtime().with_host(file, FILES, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call; the title's input.
            unsafe { SetFileInformationByHandle(raw, class, info, size) }
        })
    })
}

/// `GetFinalPathNameByHandleW`: the host path (see [`super`]).
///
/// # Safety
///
/// `path` is writable for `len` units.
pub(crate) unsafe extern "system" fn get_final_path_name_by_handle_w(
    file: HANDLE,
    path: PWSTR,
    len: u32,
    flags: GETFINALPATHNAMEBYHANDLE_FLAGS,
) -> u32 {
    guard("GetFinalPathNameByHandleW", 0, || {
        runtime().with_host(file, FILES, 0, |raw| {
            // SAFETY: a host handle kept open for the call; the title's buffer.
            unsafe { GetFinalPathNameByHandleW(raw, path, len, flags) }
        })
    })
}

/// `CancelIo`.
///
/// # Safety
///
/// None beyond the host's.
pub(crate) unsafe extern "system" fn cancel_io(file: HANDLE) -> BOOL {
    guard("CancelIo", FALSE, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(file, FILES, FALSE, |raw| unsafe { CancelIo(raw) })
    })
}

/// `CancelIoEx`. The `OVERLAPPED` only identifies the request, so its
/// event stays as it is.
///
/// # Safety
///
/// None beyond the host's.
pub(crate) unsafe extern "system" fn cancel_io_ex(
    file: HANDLE,
    overlapped: *const OVERLAPPED,
) -> BOOL {
    guard("CancelIoEx", FALSE, || {
        // SAFETY: a host handle kept open for the call; the title's request.
        runtime().with_host(file, FILES, FALSE, |raw| unsafe {
            CancelIoEx(raw, overlapped)
        })
    })
}

/// `CreateIoCompletionPort`: a title file joins a host port. The port is a
/// host handle (its calls pass through).
///
/// # Safety
///
/// None beyond the host's.
pub(crate) unsafe extern "system" fn create_io_completion_port(
    file: HANDLE,
    port: HANDLE,
    key: usize,
    threads: u32,
) -> HANDLE {
    guard("CreateIoCompletionPort", std::ptr::null_mut(), || {
        if file == INVALID_HANDLE_VALUE {
            // SAFETY: a new port, as the title asked.
            return unsafe { CreateIoCompletionPort(file, port, key, threads) };
        }
        runtime().with_host(file, FILES, std::ptr::null_mut(), |raw| {
            // SAFETY: a host file handle kept open for the call and the
            // title's host port.
            unsafe { CreateIoCompletionPort(raw, port, key, threads) }
        })
    })
}

/// `SetFileCompletionNotificationModes`.
///
/// # Safety
///
/// None beyond the host's.
pub(crate) unsafe extern "system" fn set_file_completion_notification_modes(
    file: HANDLE,
    flags: u8,
) -> BOOL {
    guard("SetFileCompletionNotificationModes", FALSE, || {
        runtime().with_host(file, FILES, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call.
            unsafe { SetFileCompletionNotificationModes(raw, flags) }
        })
    })
}

/// `SetFileIoOverlappedRange`, a stub: on the console it pins the title's
/// `OVERLAPPED` memory to speed up completions; the host needs a privilege
/// titles do not have for it, and nothing depends on it, so it reports
/// success after checking the handle.
///
/// # Safety
///
/// None: the range is not touched.
pub(crate) unsafe extern "system" fn set_file_io_overlapped_range(
    file: HANDLE,
    _start: *const u8,
    _len: u32,
) -> BOOL {
    guard("SetFileIoOverlappedRange", FALSE, || {
        runtime().with_host(file, FILES, FALSE, |_| TRUE)
    })
}

/// `FindNextFileW`.
///
/// # Safety
///
/// `data` is writable.
pub(crate) unsafe extern "system" fn find_next_file_w(
    find: HANDLE,
    data: *mut WIN32_FIND_DATAW,
) -> BOOL {
    guard("FindNextFileW", FALSE, || {
        // SAFETY: a host find handle kept open for the call; the title's output.
        runtime().with_host(find, FINDS, FALSE, |raw| unsafe {
            FindNextFileW(raw, data)
        })
    })
}

/// `FindClose`: closes a title find handle, or a host one on the host.
///
/// # Safety
///
/// None beyond the host's.
pub(crate) unsafe extern "system" fn find_close(find: HANDLE) -> BOOL {
    guard("FindClose", FALSE, || {
        let Some(title) = TitleHandle::from_raw(find as usize) else {
            // SAFETY: not a title handle: the host judges it.
            return unsafe { FindClose(find) };
        };
        match runtime().close(title, FINDS) {
            Ok(()) => TRUE,
            Err(error) => fail(error.win32(), FALSE),
        }
    })
}
