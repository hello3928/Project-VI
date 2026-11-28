use windows_sys::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE};
use windows_sys::Win32::Storage::FileSystem::{CREATE_ALWAYS, FILE_SHARE_READ};

use super::*;
use crate::files::create_file_w;
use crate::files::tests::{a, test_drives, w};

/// The host CRT's `fclose`.
fn fclose(file: File) {
    type Close = unsafe extern "C" fn(File) -> i32;
    // SAFETY: `fclose`'s signature.
    let close = unsafe { host::function::<Close>("ucrtbase.dll", "fclose") }.unwrap();
    // SAFETY: a stream the CRT opened for us.
    assert_eq!(unsafe { close(file) }, 0);
}

/// The host CRT's `_close`.
fn close_fd(fd: i32) {
    type Close = unsafe extern "C" fn(i32) -> i32;
    // SAFETY: `_close`'s signature.
    let close = unsafe { host::function::<Close>("ucrtbase.dll", "_close") }.unwrap();
    // SAFETY: a descriptor the CRT opened for us.
    assert_eq!(unsafe { close(fd) }, 0);
}

/// The calling thread's `errno`.
fn errno() -> i32 {
    let crt = runtime().crt().unwrap();
    // SAFETY: the thread's errno slot.
    let slot = unsafe { (crt.errno)() };
    // SAFETY: a valid thread-local int.
    unsafe { slot.read() }
}

#[test]
fn the_host_crt_resolves() {
    let crt = Crt::resolve().unwrap();
    crt.set_errno(EINVAL);
    assert_eq!(errno(), EINVAL);
}

#[test]
fn streams_on_a_drive_open_in_the_host_folder() {
    let drives = test_drives();
    let (path, mode) = (a("Q:/stream.txt"), a("wb"));
    // SAFETY: terminated strings.
    let file = unsafe { fopen(path.as_ptr().cast(), mode.as_ptr().cast()) };
    assert!(!file.is_null());
    fclose(file);
    assert!(drives.writable.path().join("stream.txt").is_file());
    let mut out: File = std::ptr::null_mut();
    // SAFETY: our output and terminated strings.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { fopen_s(&raw mut out, path.as_ptr().cast(), mode.as_ptr().cast()) },
        0
    );
    fclose(out);
    let (wide, wide_mode) = (w("Q:/wide.txt"), w("w"));
    // SAFETY: terminated strings.
    let file = unsafe { wfopen(wide.as_ptr(), wide_mode.as_ptr()) };
    assert!(!file.is_null());
    fclose(file);
    // SAFETY: terminated strings.
    let file = unsafe { wfsopen(wide.as_ptr(), w("r").as_ptr(), 0x40) };
    assert!(!file.is_null());
    fclose(file);
    // SAFETY: a terminated path.
    assert_eq!(unsafe { wremove(wide.as_ptr()) }, 0);
    // SAFETY: a terminated path.
    assert_eq!(unsafe { remove(path.as_ptr().cast()) }, 0);
    assert!(!drives.writable.path().join("stream.txt").exists());
}

#[test]
fn a_read_only_drive_fails_writes_with_eacces() {
    let drives = test_drives();
    std::fs::write(drives.read_only.path().join("ro.txt"), b"ro").unwrap();
    let path = a("R:/ro.txt");
    // SAFETY: terminated strings.
    let file = unsafe { fopen(path.as_ptr().cast(), a("r+").as_ptr().cast()) };
    assert!(file.is_null());
    assert_eq!(errno(), EACCES);
    // SAFETY: terminated strings.
    let file = unsafe { fopen(path.as_ptr().cast(), a("rb").as_ptr().cast()) };
    assert!(!file.is_null());
    fclose(file);
    // SAFETY: a terminated path.
    assert_eq!(unsafe { remove(path.as_ptr().cast()) }, -1);
    assert_eq!(errno(), EACCES);
    // SAFETY: a terminated path.
    assert_eq!(unsafe { open(path.as_ptr().cast(), 0x0001, 0) }, -1);
    // SAFETY: the arguments are ours and valid for the call.
    let fd = unsafe { open(path.as_ptr().cast(), 0, 0) };
    assert!(fd >= 0);
    close_fd(fd);
    let wide = w("R:/ro.txt");
    // SAFETY: a terminated path.
    assert_eq!(unsafe { wchmod(wide.as_ptr(), 0x80) }, -1);
    // SAFETY: a terminated path.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { fiopen_wide(wide.as_ptr(), 0x02, 0x40) },
        std::ptr::null_mut()
    );
    assert!(drives.read_only.path().join("ro.txt").is_file());
}

#[test]
fn descriptors_and_stat_reach_the_host_folder() {
    let drives = test_drives();
    let path = a("Q:/low.bin");
    // SAFETY: a terminated path; _O_WRONLY | _O_CREAT and _S_IWRITE.
    let fd = unsafe { open(path.as_ptr().cast(), 0x0001 | 0x0100, 0x80) };
    assert!(fd >= 0);
    close_fd(fd);
    assert!(drives.writable.path().join("low.bin").is_file());
    let mut stat = [0_u8; 64];
    // SAFETY: a terminated path and room for `_stat64i32`.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { stat64i32(path.as_ptr().cast(), stat.as_mut_ptr().cast()) },
        0
    );
    let mut stat = [0_u8; 64];
    // SAFETY: a terminated path and room for `_stat64`.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { wstat64(w("Q:/low.bin").as_ptr(), stat.as_mut_ptr().cast()) },
        0
    );
    // SAFETY: a terminated path; the C++ library's `out` mode.
    let stream = unsafe { fiopen(a("Q:/fstream.txt").as_ptr().cast(), 0x02, 0x40) };
    if !stream.is_null() {
        fclose(stream);
        assert!(drives.writable.path().join("fstream.txt").is_file());
    }
}

#[test]
fn a_title_file_handle_becomes_a_descriptor_of_its_own() {
    let drives = test_drives();
    let path = w(r"Q:\fd.bin");
    // SAFETY: a terminated path and null attributes and template.
    let file = unsafe {
        create_file_w(
            path.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ,
            std::ptr::null(),
            CREATE_ALWAYS,
            0,
            std::ptr::null_mut(),
        )
    };
    assert!(TitleHandle::from_raw(file as usize).is_some());
    // SAFETY: a title file handle.
    let fd = unsafe { open_osfhandle(file as isize, 0) };
    assert!(fd >= 0);
    // The descriptor owns a duplicate; the title handle is closed.
    assert!(runtime().host_ref(file, Kinds::CLOSABLE).is_err());
    close_fd(fd);
    assert!(drives.writable.path().join("fd.bin").is_file());
}

#[test]
fn mode_strings_that_write_are_recognised() {
    for mode in ["w", "a", "r+", "wb", "rb+"] {
        assert!(mode_writes(mode.as_bytes()), "{mode}");
    }
    for mode in ["r", "rb", "rt, ccs=UTF-8"] {
        assert!(!mode_writes(mode.as_bytes()), "{mode}");
    }
}
