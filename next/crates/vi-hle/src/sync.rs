//! Synchronisation: events, semaphores, mutexes, waits, and closing and
//! duplicating handles.
//!
//! **The console's contract.** The kernel objects and calls of Windows:
//! `CreateEvent*`, `CreateSemaphore*` and `CreateMutex*` make objects a
//! thread waits on with `WaitForSingleObject(Ex)`,
//! `WaitForMultipleObjects(Ex)` (at most 64 handles, any or all) and
//! `SignalObjectAndWait`, with a timeout in milliseconds or `INFINITE`, and
//! alertably (an APC ends the wait with `WAIT_IO_COMPLETION`).
//! `CloseHandle` closes any kernel handle; `DuplicateHandle` makes a
//! second one. Critical sections, slim reader/writer locks, condition
//! variables, `WaitOnAddress` and one-time initialisation are user-mode
//! structures in the title's memory.
//!
//! **What we do.** Each object is the host's own kernel object behind a
//! title handle ([`crate::handles`]), so a wait is one host wait on the
//! host handles, and waits on title and host handles (a title's file, a
//! host completion port) mix freely. A wait is cut into slices of at most
//! [`WAIT_SLICE_MS`]: between slices it checks the runtime's shutdown
//! signal, so no thread waits past [`Runtime::shut_down`]. A title thread
//! whose wait the shutdown ends ends there, as every thread of a title
//! that is ended does on the console, and runs none of its code again
//! (`crate::threads::end_if_shutting_down`): a wait that failed instead
//! would send it down error paths the title never expects to take (an
//! assertion on the result, a job taken from an empty queue). Any other
//! thread gets `WAIT_FAILED` with `ERROR_SHUTDOWN_IN_PROGRESS`. A slice
//! that times out consumes nothing, so slicing changes no result. `DuplicateHandle` of a
//! title handle within the process is a second title handle to the same
//! object, which stays open until both are closed. The user-mode
//! primitives work on the title's memory exactly as the host's do, so
//! they pass through.
//!
//! **What is unknown.** Whether titles rely on named objects being shared
//! with other processes; names are passed to the host as they are. The
//! access mask of a duplicate is ignored (it shares the original's).
//! `DuplicateHandle` of a title handle to or from another process fails
//! with `ERROR_NOT_SUPPORTED`.
//!
//! A wait allocates nothing: the handles it waits on are gathered on the
//! stack, and no lock is held during the host wait.

use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    CloseHandle, DUPLICATE_CLOSE_SOURCE, DUPLICATE_HANDLE_OPTIONS, DuplicateHandle,
    ERROR_INVALID_PARAMETER, ERROR_NOACCESS, ERROR_NOT_SUPPORTED, HANDLE, WAIT_EVENT, WAIT_FAILED,
    WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::System::Threading::{
    CREATE_EVENT, CreateEventA, CreateEventExA, CreateEventExW, CreateEventW, CreateMutexA,
    CreateMutexExW, CreateMutexW, CreateSemaphoreExW, CreateSemaphoreW, GetCurrentProcessId,
    GetProcessId, INFINITE, PulseEvent, ReleaseMutex, ReleaseSemaphore, ResetEvent, SetEvent,
    SignalObjectAndWait, WaitForMultipleObjectsEx, WaitForSingleObjectEx,
};
use windows_sys::core::{BOOL, PCSTR, PCWSTR};

use crate::boundary::{FALSE, TRUE, fail, guard};
use crate::error::HleError;
use crate::handles::TitleHandle;
use crate::objects::{Kinds, ObjectKind};
use crate::runtime::{HostRef, Runtime, runtime};

/// The longest single host wait, in milliseconds: the most a waiting title
/// thread takes to notice the shutdown signal.
pub const WAIT_SLICE_MS: u32 = 100;

/// The most handles one wait takes, as on Windows.
pub const MAXIMUM_WAIT_OBJECTS: usize = 64;

const EVENTS: Kinds = Kinds::one(ObjectKind::Event);
const SEMAPHORES: Kinds = Kinds::one(ObjectKind::Semaphore);
const MUTEXES: Kinds = Kinds::one(ObjectKind::Mutex);

// Creating objects.

/// `CreateEventW`.
///
/// # Safety
///
/// `attributes` and `name` are null or valid, as for the host's function.
pub(crate) unsafe extern "system" fn create_event_w(
    attributes: *const SECURITY_ATTRIBUTES,
    manual_reset: BOOL,
    initial_state: BOOL,
    name: PCWSTR,
) -> HANDLE {
    guard("CreateEventW", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let raw = unsafe { CreateEventW(attributes, manual_reset, initial_state, name) };
        runtime().adopt_created(ObjectKind::Event, raw)
    })
}

/// `CreateEventA`.
///
/// # Safety
///
/// As [`create_event_w`].
pub(crate) unsafe extern "system" fn create_event_a(
    attributes: *const SECURITY_ATTRIBUTES,
    manual_reset: BOOL,
    initial_state: BOOL,
    name: PCSTR,
) -> HANDLE {
    guard("CreateEventA", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let raw = unsafe { CreateEventA(attributes, manual_reset, initial_state, name) };
        runtime().adopt_created(ObjectKind::Event, raw)
    })
}

/// `CreateEventExW`.
///
/// # Safety
///
/// As [`create_event_w`].
pub(crate) unsafe extern "system" fn create_event_ex_w(
    attributes: *const SECURITY_ATTRIBUTES,
    name: PCWSTR,
    flags: CREATE_EVENT,
    access: u32,
) -> HANDLE {
    guard("CreateEventExW", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let raw = unsafe { CreateEventExW(attributes, name, flags, access) };
        runtime().adopt_created(ObjectKind::Event, raw)
    })
}

/// `CreateEventExA`.
///
/// # Safety
///
/// As [`create_event_w`].
pub(crate) unsafe extern "system" fn create_event_ex_a(
    attributes: *const SECURITY_ATTRIBUTES,
    name: PCSTR,
    flags: CREATE_EVENT,
    access: u32,
) -> HANDLE {
    guard("CreateEventExA", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let raw = unsafe { CreateEventExA(attributes, name, flags, access) };
        runtime().adopt_created(ObjectKind::Event, raw)
    })
}

/// `CreateSemaphoreW`.
///
/// # Safety
///
/// As [`create_event_w`].
pub(crate) unsafe extern "system" fn create_semaphore_w(
    attributes: *const SECURITY_ATTRIBUTES,
    initial: i32,
    maximum: i32,
    name: PCWSTR,
) -> HANDLE {
    guard("CreateSemaphoreW", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let raw = unsafe { CreateSemaphoreW(attributes, initial, maximum, name) };
        runtime().adopt_created(ObjectKind::Semaphore, raw)
    })
}

/// `CreateSemaphoreExW`.
///
/// # Safety
///
/// As [`create_event_w`].
pub(crate) unsafe extern "system" fn create_semaphore_ex_w(
    attributes: *const SECURITY_ATTRIBUTES,
    initial: i32,
    maximum: i32,
    name: PCWSTR,
    flags: u32,
    access: u32,
) -> HANDLE {
    guard("CreateSemaphoreExW", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let raw = unsafe { CreateSemaphoreExW(attributes, initial, maximum, name, flags, access) };
        runtime().adopt_created(ObjectKind::Semaphore, raw)
    })
}

/// `CreateMutexW`.
///
/// # Safety
///
/// As [`create_event_w`].
pub(crate) unsafe extern "system" fn create_mutex_w(
    attributes: *const SECURITY_ATTRIBUTES,
    initial_owner: BOOL,
    name: PCWSTR,
) -> HANDLE {
    guard("CreateMutexW", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let raw = unsafe { CreateMutexW(attributes, initial_owner, name) };
        runtime().adopt_created(ObjectKind::Mutex, raw)
    })
}

/// `CreateMutexA`.
///
/// # Safety
///
/// As [`create_event_w`].
pub(crate) unsafe extern "system" fn create_mutex_a(
    attributes: *const SECURITY_ATTRIBUTES,
    initial_owner: BOOL,
    name: PCSTR,
) -> HANDLE {
    guard("CreateMutexA", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let raw = unsafe { CreateMutexA(attributes, initial_owner, name) };
        runtime().adopt_created(ObjectKind::Mutex, raw)
    })
}

/// `CreateMutexExW`.
///
/// # Safety
///
/// As [`create_event_w`].
pub(crate) unsafe extern "system" fn create_mutex_ex_w(
    attributes: *const SECURITY_ATTRIBUTES,
    name: PCWSTR,
    flags: u32,
    access: u32,
) -> HANDLE {
    guard("CreateMutexExW", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments, as the host's function takes them.
        let raw = unsafe { CreateMutexExW(attributes, name, flags, access) };
        runtime().adopt_created(ObjectKind::Mutex, raw)
    })
}

// Signalling.

/// `SetEvent`.
///
/// # Safety
///
/// None beyond the host's: any handle value is checked.
pub(crate) unsafe extern "system" fn set_event(event: HANDLE) -> BOOL {
    guard("SetEvent", FALSE, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(event, EVENTS, FALSE, |raw| unsafe { SetEvent(raw) })
    })
}

/// `ResetEvent`.
///
/// # Safety
///
/// As [`set_event`].
pub(crate) unsafe extern "system" fn reset_event(event: HANDLE) -> BOOL {
    guard("ResetEvent", FALSE, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(event, EVENTS, FALSE, |raw| unsafe { ResetEvent(raw) })
    })
}

/// `PulseEvent`.
///
/// # Safety
///
/// As [`set_event`].
pub(crate) unsafe extern "system" fn pulse_event(event: HANDLE) -> BOOL {
    guard("PulseEvent", FALSE, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(event, EVENTS, FALSE, |raw| unsafe { PulseEvent(raw) })
    })
}

/// `ReleaseSemaphore`.
///
/// # Safety
///
/// `previous` is null or writable for 4 bytes.
pub(crate) unsafe extern "system" fn release_semaphore(
    semaphore: HANDLE,
    count: i32,
    previous: *mut i32,
) -> BOOL {
    guard("ReleaseSemaphore", FALSE, || {
        runtime().with_host(semaphore, SEMAPHORES, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call; the title's pointer.
            unsafe { ReleaseSemaphore(raw, count, previous) }
        })
    })
}

/// `ReleaseMutex`.
///
/// # Safety
///
/// As [`set_event`].
pub(crate) unsafe extern "system" fn release_mutex(mutex: HANDLE) -> BOOL {
    guard("ReleaseMutex", FALSE, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(mutex, MUTEXES, FALSE, |raw| unsafe { ReleaseMutex(raw) })
    })
}

// Waiting.

/// `WaitForSingleObject`.
///
/// # Safety
///
/// As [`set_event`].
pub(crate) unsafe extern "system" fn wait_for_single_object(object: HANDLE, ms: u32) -> WAIT_EVENT {
    guard("WaitForSingleObject", WAIT_FAILED, || {
        wait_export(runtime(), &[object], false, ms, false)
    })
}

/// `WaitForSingleObjectEx`.
///
/// # Safety
///
/// As [`set_event`].
pub(crate) unsafe extern "system" fn wait_for_single_object_ex(
    object: HANDLE,
    ms: u32,
    alertable: BOOL,
) -> WAIT_EVENT {
    guard("WaitForSingleObjectEx", WAIT_FAILED, || {
        wait_export(runtime(), &[object], false, ms, alertable != FALSE)
    })
}

/// `WaitForMultipleObjects`.
///
/// # Safety
///
/// `handles` is readable for `count` handles.
pub(crate) unsafe extern "system" fn wait_for_multiple_objects(
    count: u32,
    handles: *const HANDLE,
    wait_all: BOOL,
    ms: u32,
) -> WAIT_EVENT {
    guard("WaitForMultipleObjects", WAIT_FAILED, || {
        // SAFETY: the title's array of `count` handles.
        unsafe { wait_many_export(count, handles, wait_all, ms, FALSE) }
    })
}

/// `WaitForMultipleObjectsEx`.
///
/// # Safety
///
/// As [`wait_for_multiple_objects`].
pub(crate) unsafe extern "system" fn wait_for_multiple_objects_ex(
    count: u32,
    handles: *const HANDLE,
    wait_all: BOOL,
    ms: u32,
    alertable: BOOL,
) -> WAIT_EVENT {
    guard("WaitForMultipleObjectsEx", WAIT_FAILED, || {
        // SAFETY: the title's array of `count` handles.
        unsafe { wait_many_export(count, handles, wait_all, ms, alertable) }
    })
}

/// `SignalObjectAndWait`.
///
/// # Safety
///
/// As [`set_event`].
pub(crate) unsafe extern "system" fn signal_object_and_wait(
    signal: HANDLE,
    object: HANDLE,
    ms: u32,
    alertable: BOOL,
) -> WAIT_EVENT {
    guard("SignalObjectAndWait", WAIT_FAILED, || {
        let signalled = Kinds::of(&[ObjectKind::Event, ObjectKind::Semaphore, ObjectKind::Mutex]);
        let rt = runtime();
        let result = signal_and_wait(rt, signal, signalled, object, ms, alertable != FALSE);
        wait_result(rt, result)
    })
}

/// The array form of the waits.
///
/// # Safety
///
/// As [`wait_for_multiple_objects`].
unsafe fn wait_many_export(
    count: u32,
    handles: *const HANDLE,
    wait_all: BOOL,
    ms: u32,
    alertable: BOOL,
) -> WAIT_EVENT {
    let Ok(count) = usize::try_from(count) else {
        return fail(ERROR_INVALID_PARAMETER, WAIT_FAILED);
    };
    if count == 0 || count > MAXIMUM_WAIT_OBJECTS {
        return fail(ERROR_INVALID_PARAMETER, WAIT_FAILED);
    }
    if handles.is_null() {
        return fail(ERROR_NOACCESS, WAIT_FAILED);
    }
    // SAFETY: the caller's `count` readable handles.
    let handles = unsafe { std::slice::from_raw_parts(handles, count) };
    wait_export(
        runtime(),
        handles,
        wait_all != FALSE,
        ms,
        alertable != FALSE,
    )
}

/// [`wait`], with an error as `WAIT_FAILED` and the last error; a title
/// thread whose wait the shutdown ended does not return.
pub(crate) fn wait_export(
    rt: &Runtime,
    handles: &[HANDLE],
    all: bool,
    ms: u32,
    alertable: bool,
) -> u32 {
    wait_result(rt, wait(rt, handles, all, ms, alertable))
}

/// A wait's result for the title: an error is `WAIT_FAILED` and the last
/// error, and a title thread whose wait the shutdown ended ends instead.
fn wait_result(rt: &Runtime, result: Result<u32, HleError>) -> u32 {
    result.unwrap_or_else(|error| {
        if matches!(error, HleError::ShuttingDown) {
            crate::threads::end_if_shutting_down(rt);
        }
        fail(error.win32(), WAIT_FAILED)
    })
}

/// Waits for any or all of `handles` (title or host handles), for at most
/// `ms` milliseconds or until `rt` shuts down. Returns the host's
/// `WAIT_*` result, `WAIT_FAILED` included (its error is the last error).
///
/// # Errors
///
/// [`HleError::InvalidParameter`] for no handles or more than
/// [`MAXIMUM_WAIT_OBJECTS`], a handle error for a stale title handle or one
/// that cannot be waited on, and [`HleError::ShuttingDown`].
pub(crate) fn wait(
    rt: &Runtime,
    handles: &[HANDLE],
    all: bool,
    ms: u32,
    alertable: bool,
) -> Result<u32, HleError> {
    if handles.is_empty() || handles.len() > MAXIMUM_WAIT_OBJECTS {
        return Err(HleError::InvalidParameter);
    }
    let mut held: [Option<HostRef>; MAXIMUM_WAIT_OBJECTS] = [const { None }; MAXIMUM_WAIT_OBJECTS];
    let mut raw: [HANDLE; MAXIMUM_WAIT_OBJECTS] = [std::ptr::null_mut(); MAXIMUM_WAIT_OBJECTS];
    for ((handle, held), raw) in handles.iter().zip(&mut held).zip(&mut raw) {
        let host = rt.host_ref(*handle, Kinds::WAITABLE)?;
        *raw = host.raw();
        *held = Some(host);
    }
    let raw = &raw[..handles.len()];
    // `handles.len()` is at most 64.
    let count = u32::try_from(raw.len()).map_err(|_| HleError::InvalidParameter)?;
    let (all, alertable) = (
        crate::boundary::win32_bool(all),
        crate::boundary::win32_bool(alertable),
    );
    sliced(rt, ms, |slice| {
        // SAFETY: `count` host handles, kept open by `held` for the wait.
        unsafe { WaitForMultipleObjectsEx(count, raw.as_ptr(), all, slice, alertable) }
    })
}

/// Signals `signal` (one of `signalled`) and waits for `object`, as
/// `SignalObjectAndWait`: the signal and the start of the wait are one
/// host call; later slices only wait.
fn signal_and_wait(
    rt: &Runtime,
    signal: HANDLE,
    signalled: Kinds,
    object: HANDLE,
    ms: u32,
    alertable: bool,
) -> Result<u32, HleError> {
    let signal = rt.host_ref(signal, signalled)?;
    let object = rt.host_ref(object, Kinds::WAITABLE)?;
    let alertable = crate::boundary::win32_bool(alertable);
    let mut first = true;
    sliced(rt, ms, |slice| {
        if std::mem::take(&mut first) {
            // SAFETY: host handles kept open for the call.
            unsafe { SignalObjectAndWait(signal.raw(), object.raw(), slice, alertable) }
        } else {
            // SAFETY: as above.
            unsafe { WaitForSingleObjectEx(object.raw(), slice, alertable) }
        }
    })
}

/// Runs `wait_once` with timeouts of at most [`WAIT_SLICE_MS`] until it
/// returns anything but `WAIT_TIMEOUT`, `ms` milliseconds pass (never, for
/// `INFINITE`), or `rt` shuts down.
fn sliced(rt: &Runtime, ms: u32, mut wait_once: impl FnMut(u32) -> u32) -> Result<u32, HleError> {
    let deadline = (ms != INFINITE).then(|| Instant::now() + Duration::from_millis(ms.into()));
    // Bounded by the deadline, or for INFINITE by the shutdown signal.
    loop {
        if rt.is_shutting_down() {
            return Err(HleError::ShuttingDown);
        }
        let slice = deadline.map_or(WAIT_SLICE_MS, |at| ms_until(at).min(WAIT_SLICE_MS));
        let result = wait_once(slice);
        if result != WAIT_TIMEOUT || deadline.is_some_and(|at| Instant::now() >= at) {
            return Ok(result);
        }
    }
}

/// Whole milliseconds until `at`, rounded up, so a slice never ends early.
fn ms_until(at: Instant) -> u32 {
    let left = at.saturating_duration_since(Instant::now());
    let ms = left.as_micros().div_ceil(1_000);
    u32::try_from(ms).unwrap_or(u32::MAX)
}

// Closing and duplicating.

/// `CloseHandle`.
///
/// # Safety
///
/// As [`set_event`].
pub(crate) unsafe extern "system" fn close_handle(object: HANDLE) -> BOOL {
    guard("CloseHandle", FALSE, || close(runtime(), object))
}

/// Closes a title handle in `rt`, or a host handle on the host.
pub(crate) fn close(rt: &Runtime, object: HANDLE) -> BOOL {
    let Some(title) = TitleHandle::from_raw(object as usize) else {
        // SAFETY: not a title handle: the host judges it, as it would have.
        return unsafe { CloseHandle(object) };
    };
    match rt.close(title, Kinds::CLOSABLE) {
        Ok(()) => TRUE,
        Err(error) => fail(error.win32(), FALSE),
    }
}

/// `DuplicateHandle`.
///
/// # Safety
///
/// `target` is null or writable for a handle.
pub(crate) unsafe extern "system" fn duplicate_handle(
    source_process: HANDLE,
    source: HANDLE,
    target_process: HANDLE,
    target: *mut HANDLE,
    access: u32,
    inherit: BOOL,
    options: DUPLICATE_HANDLE_OPTIONS,
) -> BOOL {
    guard("DuplicateHandle", FALSE, || {
        let Some(title) = TitleHandle::from_raw(source as usize) else {
            // SAFETY: not a title handle: the host's call with the title's
            // arguments.
            return unsafe {
                DuplicateHandle(
                    source_process,
                    source,
                    target_process,
                    target,
                    access,
                    inherit,
                    options,
                )
            };
        };
        if !is_this_process(source_process) || !is_this_process(target_process) {
            return fail(ERROR_NOT_SUPPORTED, FALSE);
        }
        // SAFETY: the caller's target pointer.
        let result = unsafe { duplicate(runtime(), title, target, options) };
        result.map_or_else(|error| fail(error.win32(), FALSE), |()| TRUE)
    })
}

/// Duplicates title handle `title` into `*target` (if not null), closing
/// it if `options` says so.
///
/// # Safety
///
/// `target` is null or writable for a handle.
pub(crate) unsafe fn duplicate(
    rt: &Runtime,
    title: TitleHandle,
    target: *mut HANDLE,
    options: DUPLICATE_HANDLE_OPTIONS,
) -> Result<(), HleError> {
    if !target.is_null() {
        let copy = rt.handles().duplicate(title)?;
        // SAFETY: the caller's writable handle.
        unsafe { target.write(copy.raw() as HANDLE) };
    }
    if options & DUPLICATE_CLOSE_SOURCE != 0 {
        rt.close(title, Kinds::CLOSABLE)?;
    }
    Ok(())
}

/// Whether `process` is this process: its pseudo handle or a real handle
/// to it.
fn is_this_process(process: HANDLE) -> bool {
    const CURRENT_PROCESS: isize = -1;
    if process as isize == CURRENT_PROCESS {
        return true;
    }
    // SAFETY: a process handle of the title's, or anything, which the host
    // checks; no other effect.
    let id = unsafe { GetProcessId(process) };
    // SAFETY: no arguments.
    id != 0 && id == unsafe { GetCurrentProcessId() }
}

#[cfg(test)]
#[path = "sync_tests.rs"]
mod tests;
