use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    ERROR_INVALID_HANDLE, ERROR_SHUTDOWN_IN_PROGRESS, GetHandleInformation, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Threading::{CreateEventW as HostCreateEvent, SetEvent as HostSet};

use super::*;
use crate::boundary::last_error;

const NULL: *const SECURITY_ATTRIBUTES = std::ptr::null();

/// A host event made outside the table, as a title's host handle would be.
fn host_event() -> HANDLE {
    // SAFETY: no pointers.
    let event = unsafe { HostCreateEvent(NULL, 1, 0, std::ptr::null()) };
    assert!(!event.is_null());
    event
}

/// An event in `rt`'s table.
fn title_event(rt: &Runtime, manual: bool) -> HANDLE {
    let event = host_event();
    if !manual {
        // SAFETY: closing our own host event.
        unsafe { CloseHandle(event) };
        // SAFETY: no pointers.
        let auto = unsafe { HostCreateEvent(NULL, 0, 0, std::ptr::null()) };
        return rt.adopt_created(ObjectKind::Event, auto);
    }
    rt.adopt_created(ObjectKind::Event, event)
}

/// Whether host handle `raw` is still open.
fn is_open(raw: HANDLE) -> bool {
    let mut flags = 0;
    // SAFETY: a query; a closed handle fails.
    unsafe { GetHandleInformation(raw, &raw mut flags) != 0 }
}

/// The host handle behind title handle `handle` in `rt`.
fn host_of(rt: &Runtime, handle: HANDLE) -> HANDLE {
    rt.host_ref(handle, Kinds::WAITABLE).unwrap().raw()
}

#[test]
fn an_event_wakes_a_waiter_and_closing_it_releases_the_host_event() {
    let rt = Runtime::with_handle_capacity(8);
    let event = title_event(&rt, true);
    assert!(TitleHandle::from_raw(event as usize).is_some());
    assert_eq!(wait(&rt, &[event], false, 0, false), Ok(WAIT_TIMEOUT));
    // SAFETY: a host handle kept alive by the table.
    assert_ne!(unsafe { HostSet(host_of(&rt, event)) }, FALSE);
    assert_eq!(wait(&rt, &[event], false, 1_000, false), Ok(WAIT_OBJECT_0));
    let raw = host_of(&rt, event);
    assert_eq!(close(&rt, event), TRUE);
    assert!(!is_open(raw));
    assert_eq!(rt.stats().open_handles, 0);
}

#[test]
fn a_closed_handle_is_stale_for_waits_and_closes() {
    let rt = Runtime::with_handle_capacity(8);
    let event = title_event(&rt, true);
    assert_eq!(close(&rt, event), TRUE);
    assert_eq!(close(&rt, event), FALSE);
    assert_eq!(last_error(), ERROR_INVALID_HANDLE);
    let waited = wait(&rt, &[event], false, 0, false);
    assert_eq!(waited.map_err(HleError::win32), Err(ERROR_INVALID_HANDLE));
}

#[test]
fn a_timed_wait_lasts_its_timeout_across_slices() {
    let rt = Runtime::with_handle_capacity(4);
    let event = title_event(&rt, false);
    let start = Instant::now();
    let ms = WAIT_SLICE_MS * 2 + 50;
    assert_eq!(wait(&rt, &[event], false, ms, false), Ok(WAIT_TIMEOUT));
    let elapsed = start.elapsed();
    assert!(elapsed >= Duration::from_millis(ms.into()), "{elapsed:?}");
    assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
    assert_eq!(close(&rt, event), TRUE);
}

#[test]
fn shutting_down_ends_an_infinite_wait() {
    let rt = std::sync::Arc::new(Runtime::with_handle_capacity(4));
    let event = title_event(&rt, true) as usize;
    let waiter = {
        let rt = std::sync::Arc::clone(&rt);
        std::thread::spawn(move || wait(&rt, &[event as HANDLE], false, INFINITE, false))
    };
    std::thread::sleep(Duration::from_millis(50));
    rt.shut_down();
    let result = waiter.join().unwrap();
    assert_eq!(
        result.map_err(HleError::win32),
        Err(ERROR_SHUTDOWN_IN_PROGRESS)
    );
    assert_eq!(close(&rt, event as HANDLE), TRUE);
}

#[test]
fn title_and_host_handles_mix_in_one_wait() {
    let rt = Runtime::with_handle_capacity(4);
    let (title, host) = (title_event(&rt, true), host_event());
    // SAFETY: our own host event.
    assert_ne!(unsafe { HostSet(host) }, FALSE);
    assert_eq!(
        wait(&rt, &[title, host], false, 0, false),
        Ok(WAIT_OBJECT_0 + 1)
    );
    assert_eq!(wait(&rt, &[title, host], true, 0, false), Ok(WAIT_TIMEOUT));
    // SAFETY: a host handle kept alive by the table.
    assert_ne!(unsafe { HostSet(host_of(&rt, title)) }, FALSE);
    assert_eq!(wait(&rt, &[title, host], true, 0, false), Ok(WAIT_OBJECT_0));
    assert_eq!(close(&rt, host), TRUE);
    assert_eq!(close(&rt, title), TRUE);
}

#[test]
fn waits_take_one_to_sixty_four_handles() {
    let rt = Runtime::with_handle_capacity(4);
    assert_eq!(
        wait(&rt, &[], false, 0, false),
        Err(HleError::InvalidParameter)
    );
    let event = title_event(&rt, true);
    let many = [event; MAXIMUM_WAIT_OBJECTS + 1];
    assert_eq!(
        wait(&rt, &many, false, 0, false),
        Err(HleError::InvalidParameter)
    );
    assert_eq!(close(&rt, event), TRUE);
}

#[test]
fn a_find_handle_cannot_be_waited_on_or_closed_by_close_handle() {
    let rt = Runtime::with_handle_capacity(4);
    let dir = tempfile::tempdir().unwrap();
    let pattern: Vec<u16> = format!("{}\\*\0", dir.path().display())
        .encode_utf16()
        .collect();
    // SAFETY: zeroed is a valid find data block.
    let mut data = unsafe { std::mem::zeroed() };
    // SAFETY: a terminated pattern and our writable block.
    let raw = unsafe {
        windows_sys::Win32::Storage::FileSystem::FindFirstFileW(pattern.as_ptr(), &raw mut data)
    };
    let find = crate::files::adopt_find(&rt, raw);
    let refused = wait(&rt, &[find], false, 0, false);
    assert!(matches!(
        refused,
        Err(HleError::WrongKind {
            found: ObjectKind::Find
        })
    ));
    assert_eq!(close(&rt, find), FALSE);
    assert_eq!(rt.stats().open_handles, 1);
    let title = TitleHandle::from_raw(find as usize).unwrap();
    rt.close(title, Kinds::one(ObjectKind::Find)).unwrap();
    assert_eq!(rt.stats().open_handles, 0);
}

#[test]
fn a_duplicate_keeps_the_object_open_until_both_close() {
    let rt = Runtime::with_handle_capacity(4);
    let event = title_event(&rt, true);
    let raw = host_of(&rt, event);
    let title = TitleHandle::from_raw(event as usize).unwrap();
    let mut copy: HANDLE = std::ptr::null_mut();
    // SAFETY: our writable local.
    unsafe { duplicate(&rt, title, &raw mut copy, 0) }.unwrap();
    assert_ne!(copy, event);
    assert_eq!(close(&rt, event), TRUE);
    assert!(is_open(raw));
    assert_eq!(close(&rt, copy), TRUE);
    assert!(!is_open(raw));
    assert_eq!(rt.stats().open_handles, 0);
}

#[test]
fn duplicate_close_source_moves_the_handle() {
    let rt = Runtime::with_handle_capacity(4);
    let event = title_event(&rt, true);
    let title = TitleHandle::from_raw(event as usize).unwrap();
    let mut copy: HANDLE = std::ptr::null_mut();
    // SAFETY: our writable local.
    unsafe { duplicate(&rt, title, &raw mut copy, DUPLICATE_CLOSE_SOURCE) }.unwrap();
    assert_eq!(rt.stats().open_handles, 1);
    assert_eq!(close(&rt, event), FALSE);
    assert_eq!(close(&rt, copy), TRUE);
}

#[test]
fn a_full_table_fails_a_create_and_closes_the_host_object() {
    let rt = Runtime::with_handle_capacity(1);
    let first = title_event(&rt, true);
    let event = host_event();
    let refused = rt.adopt_created(ObjectKind::Event, event);
    assert!(refused.is_null());
    assert!(!is_open(event));
    assert_eq!(close(&rt, first), TRUE);
}

#[test]
fn the_exports_create_signal_and_wait_on_title_objects() {
    // SAFETY: null attributes and name.
    let event = unsafe { create_event_w(NULL, FALSE, FALSE, std::ptr::null()) };
    assert!(TitleHandle::from_raw(event as usize).is_some());
    // SAFETY: a plain handle call.
    assert_ne!(unsafe { set_event(event) }, FALSE);
    // SAFETY: as above.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { wait_for_single_object(event, 1_000) },
        WAIT_OBJECT_0
    );
    // An auto-reset event resets as the wait ends.
    // SAFETY: as above.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { wait_for_single_object_ex(event, 0, FALSE) },
        WAIT_TIMEOUT
    );
    // SAFETY: as above.
    assert_eq!(unsafe { close_handle(event) }, TRUE);
}

#[test]
fn a_semaphore_counts_and_a_mutex_is_owned() {
    // SAFETY: null attributes and name.
    let semaphore = unsafe { create_semaphore_w(NULL, 0, 2, std::ptr::null()) };
    let mut previous = -1;
    // SAFETY: our writable local.
    assert_ne!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { release_semaphore(semaphore, 2, &raw mut previous) },
        FALSE
    );
    assert_eq!(previous, 0);
    let handles = [semaphore];
    // SAFETY: our array of one handle.
    let waited = unsafe { wait_for_multiple_objects(1, handles.as_ptr(), FALSE, 0) };
    assert_eq!(waited, WAIT_OBJECT_0);
    // Over the maximum: the host refuses.
    // SAFETY: as above.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { release_semaphore(semaphore, 2, std::ptr::null_mut()) },
        FALSE
    );
    // SAFETY: null attributes and name.
    let mutex = unsafe { create_mutex_w(NULL, TRUE, std::ptr::null()) };
    // SAFETY: plain handle calls.
    assert_ne!(unsafe { release_mutex(mutex) }, FALSE);
    // SAFETY: as above.
    assert_eq!(unsafe { release_mutex(mutex) }, FALSE);
    // A semaphore is not an event.
    // SAFETY: as above.
    assert_eq!(unsafe { set_event(semaphore) }, FALSE);
    assert_eq!(last_error(), ERROR_INVALID_HANDLE);
    // SAFETY: as above.
    assert_eq!(unsafe { close_handle(semaphore) }, TRUE);
    // SAFETY: as above.
    assert_eq!(unsafe { close_handle(mutex) }, TRUE);
}

#[test]
fn signal_object_and_wait_signals_then_waits() {
    // SAFETY: null attributes and name.
    let signal = unsafe { create_event_w(NULL, TRUE, FALSE, std::ptr::null()) };
    // SAFETY: as above.
    let other = unsafe { create_event_w(NULL, TRUE, FALSE, std::ptr::null()) };
    // SAFETY: plain handle calls.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { signal_object_and_wait(signal, other, 10, FALSE) },
        WAIT_TIMEOUT
    );
    // SAFETY: as above.
    assert_eq!(unsafe { wait_for_single_object(signal, 0) }, WAIT_OBJECT_0);
    // SAFETY: as above.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { signal_object_and_wait(other, other, 0, FALSE) },
        WAIT_OBJECT_0
    );
    for handle in [signal, other] {
        // SAFETY: as above.
        assert_eq!(unsafe { close_handle(handle) }, TRUE);
    }
}

#[test]
fn a_named_event_that_exists_reports_already_exists() {
    let name: Vec<u16> = format!("vi-hle-test-{}\0", std::process::id())
        .encode_utf16()
        .collect();
    // SAFETY: a terminated name.
    let first = unsafe { create_event_w(NULL, TRUE, FALSE, name.as_ptr()) };
    // SAFETY: as above.
    let second = unsafe { create_event_w(NULL, TRUE, FALSE, name.as_ptr()) };
    assert_eq!(
        last_error(),
        windows_sys::Win32::Foundation::ERROR_ALREADY_EXISTS
    );
    // SAFETY: plain handle calls.
    assert_ne!(unsafe { set_event(first) }, FALSE);
    // SAFETY: as above.
    assert_eq!(unsafe { wait_for_single_object(second, 0) }, WAIT_OBJECT_0);
    for handle in [first, second] {
        // SAFETY: as above.
        assert_eq!(unsafe { close_handle(handle) }, TRUE);
    }
}

#[test]
fn the_object_behind_a_handle_has_its_kind() {
    let rt = Runtime::with_handle_capacity(2);
    let event = title_event(&rt, true);
    let object = rt
        .handles()
        .get(TitleHandle::from_raw(event as usize).unwrap())
        .unwrap();
    assert_eq!(object.kind(), ObjectKind::Event);
    drop(object);
    assert_eq!(close(&rt, event), TRUE);
}
