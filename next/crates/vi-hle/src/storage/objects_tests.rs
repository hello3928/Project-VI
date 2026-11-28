use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::time::{Duration, Instant};

use super::*;
use crate::com::C_TRUE;

/// The factory's identifier, in memory.
static FACTORY_IID: Guid = IID_FACTORY;

type OpenFile =
    unsafe extern "system" fn(*const Factory, *const u16, *const Guid, *mut *mut File) -> HRESULT;
type CreateStatus = unsafe extern "system" fn(
    *const Factory,
    u32,
    *const u8,
    *const Guid,
    *mut *mut StatusArray,
) -> HRESULT;
type CreateQueue = unsafe extern "system" fn(
    *const Factory,
    *const QueueDesc,
    *const Guid,
    *mut *mut Queue,
) -> HRESULT;
type Release = unsafe extern "system" fn(*mut c_void) -> u32;
type Enqueue = unsafe extern "system" fn(*const Queue, *const Request);
type EnqueueStatus = unsafe extern "system" fn(*const Queue, *const StatusArray, u32);
type Submit = unsafe extern "system" fn(*const Queue);
type IsComplete = unsafe extern "system" fn(*const StatusArray, u32) -> CBool;
type GetResult = unsafe extern "system" fn(*const StatusArray, u32) -> HRESULT;

/// Method `slot` of an object whose first field is its method table.
fn method<F: Copy, const N: usize>(object: *const c_void, slot: usize) -> F {
    // SAFETY: a live object of ours.
    let table = unsafe { *object.cast::<&'static Methods<N>>() };
    // SAFETY: `F` is the slot's type.
    unsafe { std::mem::transmute_copy(&table.0[slot]) }
}

fn factory() -> *const Factory {
    let mut factory = std::ptr::null();
    // SAFETY: our IID and a local.
    let got = unsafe { d_storage_get_factory(&raw const FACTORY_IID, &raw mut factory) };
    assert_eq!(got, S_OK);
    factory
}

fn release<const N: usize>(object: *mut c_void) -> u32 {
    let release: Release = method::<_, N>(object, 2);
    // SAFETY: a reference the test holds.
    unsafe { release(object) }
}

fn open(path: &[u16]) -> (HRESULT, *mut File) {
    let factory = factory();
    let open: OpenFile = method::<_, 16>(factory.cast(), 4);
    let mut file = std::ptr::null_mut();
    // SAFETY: the factory, a terminated path and a local.
    let result = unsafe { open(factory, path.as_ptr(), std::ptr::null(), &raw mut file) };
    (result, file)
}

fn status_array(entries: u32) -> *mut StatusArray {
    let factory = factory();
    let create: CreateStatus = method::<_, 16>(factory.cast(), 5);
    let mut status = std::ptr::null_mut();
    let none = std::ptr::null();
    // SAFETY: the factory and a local.
    let got = unsafe { create(factory, entries, none, std::ptr::null(), &raw mut status) };
    assert_eq!(got, S_OK);
    status
}

fn queue(capacity: u16) -> *mut Queue {
    let factory = factory();
    let create: CreateQueue = method::<_, 16>(factory.cast(), 10);
    let desc = QueueDesc {
        source_type: 0,
        capacity,
        priority: 0,
        name: std::ptr::null(),
        device: 1,
    };
    let mut queue = std::ptr::null_mut();
    // SAFETY: the factory and locals.
    let got = unsafe { create(factory, &raw const desc, std::ptr::null(), &raw mut queue) };
    assert_eq!(got, S_OK);
    queue
}

/// Waits until entry `index` of `status` completes; its result.
fn wait(status: *mut StatusArray, index: u32) -> HRESULT {
    let is_complete: IsComplete = method::<_, 5>(status.cast(), 3);
    let result: GetResult = method::<_, 5>(status.cast(), 4);
    let deadline = Instant::now() + Duration::from_secs(10);
    // SAFETY: a live status array.
    while unsafe { is_complete(status, index) } != C_TRUE && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    // SAFETY: as above.
    unsafe { result(status, index) }
}

fn file_request(file: *mut File, out: &mut [u8], offset: u64) -> Request {
    Request {
        options: 0,
        destination: out.as_mut_ptr() as u64,
        page_offset: 0,
        destination_size: u32::try_from(out.len()).unwrap(),
        source: file as u64,
        offset,
        source_size: u32::try_from(out.len()).unwrap(),
        intermediate_size: 0,
        tag: 0,
        name: 0,
    }
}

#[test]
fn the_factory_answers_its_own_interface_only() {
    let mut out = std::ptr::dangling();
    let other = Guid {
        data1: 1,
        ..IID_FACTORY
    };
    // SAFETY: locals.
    let got = unsafe { d_storage_get_factory(&raw const other, &raw mut out) };
    assert_eq!(got, E_NOINTERFACE);
    assert!(out.is_null());
    // SAFETY: a null out-parameter is refused.
    let got = unsafe { d_storage_get_factory(&raw const FACTORY_IID, std::ptr::null_mut()) };
    assert_eq!(got, E_INVALIDARG);
    assert!(!factory().is_null());
}

#[test]
fn a_file_read_through_the_objects_completes_its_status() {
    let plain: Vec<u8> = (0..10_000_u32)
        .map(|i| u8::try_from(i % 251).unwrap())
        .collect();
    let mut temp = tempfile::NamedTempFile::new().unwrap();
    temp.write_all(&plain).unwrap();
    // Closed, as a package file is when the title opens it.
    let temp = temp.into_temp_path();
    let path: Vec<u16> = temp.as_os_str().encode_wide().chain(Some(0)).collect();
    let (opened, file) = open(&path);
    assert_eq!(opened, S_OK);
    let (status, queue) = (status_array(2), queue(0x80));
    let mut out = vec![0_u8; 500];
    let request = file_request(file, &mut out, 1234);
    let enqueue: Enqueue = method::<_, 12>(queue.cast(), 3);
    let enqueue_status: EnqueueStatus = method::<_, 12>(queue.cast(), 4);
    let submit: Submit = method::<_, 12>(queue.cast(), 6);
    // SAFETY: our objects and request.
    unsafe { enqueue(queue, &raw const request) };
    // The file may go: the request holds what it reads.
    assert_eq!(release::<8>(file.cast()), 0);
    // SAFETY: as above.
    unsafe { enqueue_status(queue, status, 1) };
    let is_complete: IsComplete = method::<_, 5>(status.cast(), 3);
    // SAFETY: as above.
    assert_eq!(unsafe { is_complete(status, 1) }, C_FALSE);
    // SAFETY: as above.
    unsafe { submit(queue) };
    assert_eq!(wait(status, 1), S_OK);
    assert_eq!(wait(status, 9), E_INVALIDARG);
    assert_eq!(out, plain[1234..1734]);
    assert_eq!(release::<12>(queue.cast()), 0);
    assert_eq!(release::<5>(status.cast()), 0);
}

#[test]
fn a_missing_file_fails_with_its_win32_error() {
    let path: Vec<u16> = "C:\\no\\such\\vi-file.bin\0".encode_utf16().collect();
    let (result, file) = open(&path);
    assert_eq!(result, from_win32(3), "path not found");
    assert!(file.is_null());
}

#[test]
fn a_request_naming_no_file_is_dropped() {
    let queue = queue(8);
    let mut out = vec![0_u8; 16];
    let bogus = Box::new(0_u64);
    let request = file_request(std::ptr::from_ref(&*bogus).cast_mut().cast(), &mut out, 0);
    let enqueue: Enqueue = method::<_, 12>(queue.cast(), 3);
    // SAFETY: our queue; the source is memory of ours, not a file object.
    unsafe { enqueue(queue, &raw const request) };
    assert_eq!(release::<12>(queue.cast()), 0);
    assert!(out.iter().all(|&b| b == 0));
}
