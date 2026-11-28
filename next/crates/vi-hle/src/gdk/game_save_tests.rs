//! The game save area's slots, called as title code calls them, over a
//! provider in a folder of the test's.

use std::ffi::c_void;
use std::sync::Mutex;

use super::slots::{self, BlobInfo, ContainerInfo};
use super::*;
use crate::com::E_INVALIDARG;
use crate::gdk::async_call::AsyncBlock;
use crate::gdk::gdk;

/// The tests that count open handles run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const NONE: *const crate::gdk::object::AreaObject = std::ptr::null();

/// A provider over a fresh folder, as the title holds it.
fn provider(dir: &tempfile::TempDir) -> usize {
    give(open_provider(dir.path(), Some("config")).unwrap())
}

/// `text` NUL-terminated.
fn c(text: &str) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

/// Writes `blobs` to container `name` of `provider` in one update.
fn write(provider: usize, name: &str, blobs: &[(&str, &[u8])]) -> HRESULT {
    let mut container = 0;
    let name = c(name);
    let hr = slots::create_container(NONE, provider, name.as_ptr(), &raw mut container);
    assert_eq!(hr, S_OK);
    let mut update = 0;
    let shown = c("Shown");
    let hr = slots::create_update(NONE, container, shown.as_ptr(), &raw mut update);
    assert_eq!(hr, S_OK);
    for (blob, data) in blobs {
        let blob = c(blob);
        let hr = slots::write_blob(NONE, update, blob.as_ptr(), data.as_ptr(), data.len());
        assert_eq!(hr, S_OK);
    }
    let hr = slots::submit(NONE, update);
    slots::close_update(NONE, update);
    slots::close_container(NONE, container);
    hr
}

unsafe extern "system" fn count_container(info: *const ContainerInfo, context: *mut c_void) -> u8 {
    // SAFETY: the area passes its info.
    let info = unsafe { &*info };
    // SAFETY: our context, a `Vec`.
    let seen = unsafe { &mut *context.cast::<Vec<(String, u32, u64)>>() };
    // SAFETY: the area's NUL-terminated name.
    let name = unsafe { std::ffi::CStr::from_ptr(info.name.cast()) };
    seen.push((
        name.to_string_lossy().into_owned(),
        info.blob_count,
        info.total_size,
    ));
    1
}

unsafe extern "system" fn count_blob(info: *const BlobInfo, context: *mut c_void) -> u8 {
    // SAFETY: the area passes its info.
    let info = unsafe { &*info };
    // SAFETY: our context, a `Vec`.
    let seen = unsafe { &mut *context.cast::<Vec<(String, u32)>>() };
    // SAFETY: as above.
    let name = unsafe { std::ffi::CStr::from_ptr(info.name.cast()) };
    seen.push((name.to_string_lossy().into_owned(), info.size));
    1
}

#[test]
fn a_container_is_written_enumerated_and_read_back() {
    let _serial = SERIAL.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let before = open_handles();
    let provider = provider(&dir);
    assert_eq!(
        write(provider, "profile/slot1", &[("a", b"12345"), ("b", b"xy")]),
        S_OK
    );
    let mut containers: Vec<(String, u32, u64)> = Vec::new();
    let context = (&raw mut containers).cast();
    let hr = slots::enumerate_containers(NONE, provider, context, Some(count_container));
    assert_eq!(hr, S_OK);
    assert_eq!(containers, [("profile/slot1".to_owned(), 2, 7)]);
    let mut container = 0;
    let name = c("profile/slot1");
    assert_eq!(
        slots::create_container(NONE, provider, name.as_ptr(), &raw mut container),
        S_OK
    );
    let mut blobs: Vec<(String, u32)> = Vec::new();
    let context = (&raw mut blobs).cast();
    assert_eq!(
        slots::enumerate_blobs(NONE, container, context, Some(count_blob)),
        S_OK
    );
    assert_eq!(blobs, [("a".to_owned(), 5), ("b".to_owned(), 2)]);
    let mut buffer = [0_u8; 128];
    let mut count = 0;
    let read = slots::read_blobs(
        NONE,
        container,
        std::ptr::null(),
        &raw mut count,
        128,
        buffer.as_mut_ptr(),
    );
    assert_eq!((read, count), (S_OK, 2));
    let data = |entry: usize| {
        let at = entry * BLOB_BYTES;
        let size = u32::from_le_bytes(buffer[at + 8..at + 12].try_into().unwrap());
        let pointer = usize::from_le_bytes(buffer[at + 16..at + 24].try_into().unwrap());
        // SAFETY: the area wrote the pointer into our buffer.
        unsafe { std::slice::from_raw_parts(pointer as *const u8, size as usize) }.to_vec()
    };
    assert_eq!((data(0), data(1)), (b"12345".to_vec(), b"xy".to_vec()));
    let mut small = [0_u8; 8];
    let hr = slots::read_blobs(
        NONE,
        container,
        std::ptr::null(),
        &raw mut count,
        8,
        small.as_mut_ptr(),
    );
    assert_eq!(hr, BUFFER_TOO_SMALL);
    slots::close_container(NONE, container);
    slots::close_provider(NONE, provider);
    assert_eq!(open_handles(), before, "every handle closed");
}

#[test]
fn an_async_read_points_into_the_titles_buffer() {
    let _serial = SERIAL.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let provider = provider(&dir);
    assert_eq!(write(provider, "s", &[("blob", b"hello")]), S_OK);
    let mut container = 0;
    let name = c("s");
    assert_eq!(
        slots::create_container(NONE, provider, name.as_ptr(), &raw mut container),
        S_OK
    );
    let blob = c("blob");
    let names = [blob.as_ptr()];
    let mut block = AsyncBlock::on(0);
    let hr = slots::read_async(NONE, container, names.as_ptr(), 1, &raw mut block);
    assert_eq!(hr, S_OK);
    assert_eq!(gdk().tasks().status(&raw mut block, true), S_OK);
    let mut buffer = [0_u8; 64];
    let mut count = 0;
    let hr = slots::read_result(
        NONE,
        &raw mut block,
        64,
        buffer.as_mut_ptr(),
        &raw mut count,
    );
    assert_eq!((hr, count), (S_OK, 1));
    let name_at = usize::from_le_bytes(buffer[..8].try_into().unwrap());
    assert_eq!(name_at, buffer.as_ptr() as usize + BLOB_BYTES);
    let data_at = usize::from_le_bytes(buffer[16..24].try_into().unwrap());
    let at = data_at - buffer.as_ptr() as usize;
    assert_eq!(&buffer[at..at + 5], b"hello");
    let missing = c("nope");
    let names = [missing.as_ptr()];
    let mut block = AsyncBlock::on(0);
    slots::read_async(NONE, container, names.as_ptr(), 1, &raw mut block);
    assert_eq!(gdk().tasks().status(&raw mut block, true), BLOB_NOT_FOUND);
    slots::close_container(NONE, container);
    slots::close_provider(NONE, provider);
}

#[test]
fn an_update_replaces_and_deletes_blobs_all_at_once() {
    let _serial = SERIAL.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let provider = provider(&dir);
    assert_eq!(write(provider, "s", &[("a", b"1"), ("b", b"2")]), S_OK);
    let mut container = 0;
    let name = c("s");
    assert_eq!(
        slots::create_container(NONE, provider, name.as_ptr(), &raw mut container),
        S_OK
    );
    let mut update = 0;
    assert_eq!(
        slots::create_update(NONE, container, std::ptr::null(), &raw mut update),
        S_OK
    );
    let (a, b) = (c("a"), c("b"));
    assert_eq!(
        slots::write_blob(NONE, update, a.as_ptr(), b"new".as_ptr(), 3),
        S_OK
    );
    assert_eq!(slots::delete_blob(NONE, update, b.as_ptr()), S_OK);
    let mut block = AsyncBlock::on(0);
    assert_eq!(slots::submit_async(NONE, update, &raw mut block), S_OK);
    assert_eq!(gdk().tasks().status(&raw mut block, true), S_OK);
    assert_eq!(slots::submit_result(NONE, &raw mut block), S_OK);
    slots::close_update(NONE, update);
    let Some(found) = get::<Container>(container) else {
        panic!("a container");
    };
    let blobs = read(found, None).unwrap();
    assert_eq!(blobs, [("a".to_owned(), b"new".to_vec())]);
    let version = saves::current(&found.dir).unwrap().unwrap();
    assert_eq!(version.display, "Shown", "the display name is kept");
    slots::close_container(NONE, container);
    slots::close_provider(NONE, provider);
}

#[test]
fn bad_names_and_handles_are_refused_and_deleting_works() {
    let _serial = SERIAL.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let provider = provider(&dir);
    let mut container = 0;
    let bad = c("no spaces");
    let hr = slots::create_container(NONE, provider, bad.as_ptr(), &raw mut container);
    assert_eq!(hr, INVALID_CONTAINER_NAME);
    assert_eq!(
        slots::create_container(NONE, 0, bad.as_ptr(), &raw mut container),
        E_INVALIDARG
    );
    assert_eq!(write(provider, "gone", &[("a", b"1")]), S_OK);
    let name = c("gone");
    assert_eq!(slots::delete(NONE, provider, name.as_ptr()), S_OK);
    let mut containers: Vec<(String, u32, u64)> = Vec::new();
    let context = (&raw mut containers).cast();
    slots::enumerate_containers(NONE, provider, context, Some(count_container));
    assert!(containers.is_empty());
    let mut left = 0;
    assert_eq!(slots::quota(NONE, provider, &raw mut left), S_OK);
    assert!(left > 0 && left <= i64::try_from(saves::QUOTA_BYTES).unwrap());
    slots::close_provider(NONE, provider);
}
