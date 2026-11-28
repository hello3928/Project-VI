use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use tempfile::TempDir;
use windows_sys::Win32::Foundation::{
    ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_IO_PENDING, GENERIC_READ,
};
use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_OVERLAPPED, FILE_SHARE_READ};
use windows_sys::Win32::System::IO::OVERLAPPED;

use super::io::{
    find_close, find_next_file_w, get_file_size_ex, get_overlapped_result, read_file,
    set_file_pointer_ex, write_file,
};
use super::*;
use crate::boundary::{TRUE, last_error};
use crate::files::drives::DriveMap;
use crate::handles::TitleHandle;
use crate::sync::{close_handle, create_event_w};

/// Serialises the tests that mount drives in the process's runtime.
static DRIVES: Mutex<()> = Mutex::new(());

/// `Q:` read-write and `R:` read-only over two new folders, in the
/// process's runtime, while this lives.
pub(crate) struct TestDrives {
    pub(crate) writable: TempDir,
    pub(crate) read_only: TempDir,
    _lock: MutexGuard<'static, ()>,
}

impl Drop for TestDrives {
    fn drop(&mut self) {
        runtime().set_drives(DriveMap::empty());
    }
}

/// Mounts the test drives.
pub(crate) fn test_drives() -> TestDrives {
    let lock = DRIVES.lock().unwrap_or_else(PoisonError::into_inner);
    let (writable, read_only) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut map = DriveMap::empty();
    map.mount('Q', writable.path(), Access::ReadWrite).unwrap();
    map.mount('R', read_only.path(), Access::ReadOnly).unwrap();
    runtime().set_drives(map);
    TestDrives {
        writable,
        read_only,
        _lock: lock,
    }
}

/// `text` as a NUL-terminated wide string.
pub(crate) fn w(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// `text` as a NUL-terminated narrow string.
pub(crate) fn a(text: &str) -> Vec<u8> {
    text.bytes().chain([0]).collect()
}

fn open(path: &str, access: u32, disposition: u32, flags: u32) -> HANDLE {
    let path = w(path);
    // SAFETY: a terminated path and null attributes and template.
    unsafe {
        create_file_w(
            path.as_ptr(),
            access,
            FILE_SHARE_READ,
            std::ptr::null(),
            disposition,
            flags,
            std::ptr::null_mut(),
        )
    }
}

fn close(handle: HANDLE) {
    // SAFETY: a handle of ours.
    assert_eq!(unsafe { close_handle(handle) }, TRUE);
}

#[test]
fn a_file_on_a_drive_is_created_written_and_read_through_a_title_handle() {
    let drives = test_drives();
    let file = open(
        r"Q:\dir\..\data.bin",
        GENERIC_READ | GENERIC_WRITE,
        CREATE_ALWAYS,
        0,
    );
    assert!(TitleHandle::from_raw(file as usize).is_some());
    let mut written = 0;
    // SAFETY: our buffer and output, no OVERLAPPED.
    let ok = unsafe {
        write_file(
            file,
            b"0123456789".as_ptr(),
            10,
            &raw mut written,
            std::ptr::null_mut(),
        )
    };
    assert_eq!((ok, written), (TRUE, 10));
    let mut size = 0;
    // SAFETY: our output.
    assert_eq!(unsafe { get_file_size_ex(file, &raw mut size) }, TRUE);
    assert_eq!(size, 10);
    // SAFETY: a null output is allowed.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { set_file_pointer_ex(file, 2, std::ptr::null_mut(), 0) },
        TRUE
    );
    let (mut buffer, mut read) = ([0_u8; 4], 0);
    // SAFETY: our buffer and output, no OVERLAPPED.
    let ok = unsafe {
        read_file(
            file,
            buffer.as_mut_ptr(),
            4,
            &raw mut read,
            std::ptr::null_mut(),
        )
    };
    assert_eq!((ok, read, &buffer), (TRUE, 4, b"2345"));
    close(file);
    assert_eq!(
        std::fs::read(drives.writable.path().join("data.bin")).unwrap(),
        b"0123456789"
    );
    // SAFETY: a stale handle is checked.
    assert_eq!(unsafe { get_file_size_ex(file, &raw mut size) }, FALSE);
}

#[test]
fn a_read_only_drive_refuses_every_write() {
    let drives = test_drives();
    std::fs::write(drives.read_only.path().join("pack.rpf"), b"rpf").unwrap();
    let denied = open(r"R:\new.bin", GENERIC_WRITE, CREATE_ALWAYS, 0);
    assert_eq!(
        (denied, last_error()),
        (INVALID_HANDLE_VALUE, ERROR_ACCESS_DENIED)
    );
    let denied = open(r"R:\pack.rpf", GENERIC_READ, TRUNCATE_EXISTING, 0);
    assert_eq!(
        (denied, last_error()),
        (INVALID_HANDLE_VALUE, ERROR_ACCESS_DENIED)
    );
    // OPEN_ALWAYS opens what exists and creates nothing.
    let missing = open(r"R:\missing.bin", GENERIC_READ, OPEN_ALWAYS, 0);
    assert_eq!(
        (missing, last_error()),
        (INVALID_HANDLE_VALUE, ERROR_FILE_NOT_FOUND)
    );
    let existing = open(r"R:\pack.rpf", GENERIC_READ, OPEN_ALWAYS, 0);
    assert_ne!(existing, INVALID_HANDLE_VALUE);
    close(existing);
    let (pack, dir) = (w(r"R:\pack.rpf"), w(r"R:\dir"));
    // SAFETY: terminated paths.
    assert_eq!(unsafe { delete_file_w(pack.as_ptr()) }, FALSE);
    // SAFETY: as above.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { create_directory_w(dir.as_ptr(), std::ptr::null()) },
        FALSE
    );
    // SAFETY: as above.
    assert_eq!(unsafe { set_file_attributes_w(pack.as_ptr(), 0x80) }, FALSE);
    assert_eq!(last_error(), ERROR_ACCESS_DENIED);
    let copy = w(r"Q:\copy.rpf");
    // SAFETY: as above.
    assert_eq!(unsafe { move_file_w(pack.as_ptr(), copy.as_ptr()) }, FALSE);
    // A copy reads the read-only drive and writes the other.
    // SAFETY: as above.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { copy_file_w(pack.as_ptr(), copy.as_ptr(), TRUE) },
        TRUE
    );
    // SAFETY: as above.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { copy_file_w(copy.as_ptr(), pack.as_ptr(), FALSE) },
        FALSE
    );
    assert!(drives.writable.path().join("copy.rpf").is_file());
    assert!(drives.read_only.path().join("pack.rpf").is_file());
}

#[test]
fn narrow_paths_on_a_drive_reach_the_host_folder() {
    let drives = test_drives();
    let path = a("Q:/narrow.txt");
    // SAFETY: a terminated path and null attributes and template.
    let file = unsafe {
        create_file_a(
            path.as_ptr(),
            GENERIC_WRITE,
            0,
            std::ptr::null(),
            CREATE_NEW,
            0,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(file, INVALID_HANDLE_VALUE);
    close(file);
    assert!(drives.writable.path().join("narrow.txt").is_file());
    // SAFETY: a terminated path.
    assert_ne!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { get_file_attributes_a(path.as_ptr()) },
        INVALID_FILE_ATTRIBUTES
    );
    let dir = a("Q:/sub");
    // SAFETY: as above.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { create_directory_a(dir.as_ptr(), std::ptr::null()) },
        TRUE
    );
    // SAFETY: as above.
    assert_eq!(unsafe { remove_directory_a(dir.as_ptr()) }, TRUE);
    // SAFETY: as above.
    assert_eq!(unsafe { delete_file_a(path.as_ptr()) }, TRUE);
    assert!(!drives.writable.path().join("narrow.txt").exists());
    let denied = a("R:/x");
    // SAFETY: as above.
    assert_eq!(unsafe { delete_file_a(denied.as_ptr()) }, FALSE);
    assert_eq!(last_error(), ERROR_ACCESS_DENIED);
}

#[test]
fn a_find_handle_lists_a_drive_folder() {
    let drives = test_drives();
    for name in ["a.rpf", "b.rpf"] {
        std::fs::write(drives.read_only.path().join(name), b"").unwrap();
    }
    let pattern = w(r"R:\*.rpf");
    // SAFETY: zeroed is a valid find data block.
    let mut data: WIN32_FIND_DATAW = unsafe { std::mem::zeroed() };
    // SAFETY: a terminated pattern and our block.
    let find = unsafe { find_first_file_w(pattern.as_ptr(), &raw mut data) };
    assert!(TitleHandle::from_raw(find as usize).is_some());
    let mut found = 1;
    // SAFETY: our find handle and block; bounded by the two files.
    while found < 4 && unsafe { find_next_file_w(find, &raw mut data) } == TRUE {
        found += 1;
    }
    assert_eq!(found, 2);
    // SAFETY: a find handle is not closed by CloseHandle.
    assert_eq!(unsafe { close_handle(find) }, FALSE);
    // SAFETY: our find handle.
    assert_eq!(unsafe { find_close(find) }, TRUE);
    // SAFETY: as above, now stale.
    assert_eq!(unsafe { find_close(find) }, FALSE);
}

/// Counts the host writes the observer hears of.
static OBSERVED: AtomicUsize = AtomicUsize::new(0);

fn observe(_address: usize, len: usize) {
    OBSERVED.fetch_add(len, Ordering::SeqCst);
}

#[test]
fn an_overlapped_read_signals_the_title_event_and_keeps_its_value() {
    let drives = test_drives();
    let _ = runtime().set_write_observer(observe);
    std::fs::write(drives.read_only.path().join("big.bin"), vec![7_u8; 4096]).unwrap();
    let file = open(
        r"R:\big.bin",
        GENERIC_READ,
        OPEN_EXISTING,
        FILE_FLAG_OVERLAPPED,
    );
    assert_ne!(file, INVALID_HANDLE_VALUE);
    // SAFETY: null attributes and name.
    let event = unsafe { create_event_w(std::ptr::null(), TRUE, FALSE, std::ptr::null()) };
    // SAFETY: zeroed is a valid OVERLAPPED; the event is set below.
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    overlapped.hEvent = event;
    let mut buffer = vec![0_u8; 4096];
    let before = OBSERVED.load(Ordering::SeqCst);
    // SAFETY: our buffer and OVERLAPPED, which outlive the read.
    let ok = unsafe {
        read_file(
            file,
            buffer.as_mut_ptr(),
            4096,
            std::ptr::null_mut(),
            &raw mut overlapped,
        )
    };
    assert!(ok == TRUE || last_error() == ERROR_IO_PENDING);
    assert_eq!(overlapped.hEvent, event);
    let mut read = 0;
    // SAFETY: as above; waits for the read.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { get_overlapped_result(file, &raw const overlapped, &raw mut read, TRUE) },
        TRUE
    );
    assert_eq!(read, 4096);
    assert_eq!(overlapped.hEvent, event);
    assert!(buffer.iter().all(|&byte| byte == 7));
    assert!(OBSERVED.load(Ordering::SeqCst) >= before + 4096);
    // SAFETY: our event.
    assert_eq!(unsafe { crate::sync::wait_for_single_object(event, 0) }, 0);
    close(event);
    close(file);
}

#[test]
fn paths_off_the_drives_reach_the_host_unchanged() {
    let _drives = test_drives();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain.txt");
    let file = open(&path.display().to_string(), GENERIC_WRITE, CREATE_NEW, 0);
    assert_ne!(file, INVALID_HANDLE_VALUE);
    close(file);
    assert!(path.is_file());
}

#[test]
fn long_title_paths_work_on_the_host() {
    let drives = test_drives();
    let deep = format!("Q:/{}/{}", "a".repeat(200), "b".repeat(100));
    let (first, second) = (w(&deep[..203]), w(&deep));
    // SAFETY: terminated paths.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { create_directory_w(first.as_ptr(), std::ptr::null()) },
        TRUE
    );
    // SAFETY: as above.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { create_directory_w(second.as_ptr(), std::ptr::null()) },
        TRUE
    );
    let file = open(&format!("{deep}/f.txt"), GENERIC_WRITE, CREATE_NEW, 0);
    assert_ne!(file, INVALID_HANDLE_VALUE);
    close(file);
    let name = w(&format!("{deep}/f.txt"));
    // SAFETY: as above.
    assert_eq!(unsafe { delete_file_w(name.as_ptr()) }, TRUE);
    // SAFETY: as above.
    assert_eq!(unsafe { remove_directory_w(second.as_ptr()) }, TRUE);
    assert!(drives.writable.path().join("a".repeat(200)).is_dir());
}

#[test]
fn a_drive_reports_the_free_space_of_its_host_volume() {
    let _drives = test_drives();
    let root = w(r"Q:\");
    let (mut sectors, mut bytes, mut free, mut total) = (0, 0, 0, 0);
    // SAFETY: a terminated root and our outputs.
    let ok = unsafe {
        get_disk_free_space_w(
            root.as_ptr(),
            &raw mut sectors,
            &raw mut bytes,
            &raw mut free,
            &raw mut total,
        )
    };
    assert_eq!(ok, TRUE);
    assert!(bytes > 0 && total > 0);
    let mut available = 0;
    // SAFETY: as above.
    let ok = unsafe {
        get_disk_free_space_ex_w(
            root.as_ptr(),
            &raw mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(ok, TRUE);
}

#[test]
fn write_intent_is_read_from_access_disposition_and_flags() {
    assert!(!create_writes(GENERIC_READ, OPEN_EXISTING, 0));
    assert!(create_writes(GENERIC_WRITE, OPEN_EXISTING, 0));
    assert!(create_writes(GENERIC_READ, CREATE_NEW, 0));
    assert!(create_writes(
        GENERIC_READ,
        OPEN_EXISTING,
        FILE_FLAG_DELETE_ON_CLOSE
    ));
    assert!(create_writes(DELETE, OPEN_EXISTING, 0));
    let read_only = Some(Access::ReadOnly);
    assert_eq!(
        host_disposition(GENERIC_READ, OPEN_ALWAYS, 0, read_only),
        Ok(OPEN_EXISTING)
    );
    assert_eq!(
        host_disposition(GENERIC_WRITE, OPEN_ALWAYS, 0, None),
        Ok(OPEN_ALWAYS)
    );
    assert_eq!(
        host_disposition(GENERIC_WRITE, OPEN_EXISTING, 0, read_only),
        Err(HleError::ReadOnly)
    );
}
