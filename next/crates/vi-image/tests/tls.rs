//! Static TLS of the synthetic image: its loads are redirected to a slot of
//! our own, each attached thread has its own block, and the callbacks hear
//! attach and detach.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed step is a failed test"
)]

mod common;

use common::*;
use vi_image::pe::PeImage;
use vi_image::{ImageError, MappedImage, TlsAttach};

fn bound(base: u64) -> MappedImage {
    let bytes = synthetic_image(base);
    let mut image = MappedImage::map(&PeImage::parse(&bytes).unwrap(), "synthetic.exe").unwrap();
    image
        .bind_imports(&HostFunctions, vi_image::report_and_return_zero)
        .unwrap();
    image
}

#[test]
fn the_tls_load_is_patched_and_the_index_set_to_zero() {
    let image = bound(base_for(0));
    let report = image.tls_report().unwrap();
    assert_eq!(report.patched_loads, 1);
    assert_eq!(report.block_size, 32);
    assert_eq!(report.callbacks, 1);
    assert_eq!(read_u32(&image, DATA + TLS_INDEX), 0);
    let call = read_u32(&image, TEXT + F_TLS_ADD).to_le_bytes();
    assert_eq!(call[0], 0xE8, "the load became a call");
}

#[test]
fn each_thread_has_its_own_block_and_callbacks_hear_every_change() {
    let image = bound(base_for(1));
    let add = function1(&image, text(F_TLS_ADD));
    let reason = || read_u32(&image, DATA + CALLBACK_REASON);
    let count = || read_u32(&image, DATA + CALLBACK_COUNT);
    // SAFETY: imports are bound, and the callback only writes `.data`.
    let main = unsafe { image.attach_thread(TlsAttach::Process) }.unwrap();
    assert_eq!((reason(), count()), (1, 1), "DLL_PROCESS_ATTACH");
    assert_eq!(add(0), TLS_VALUES[1]);
    assert_eq!(add(5), TLS_VALUES[1] + 5);
    let block = main.block().unwrap();
    assert_eq!(
        block as usize % 16,
        0,
        "the directory asks for 16-byte alignment"
    );
    // SAFETY: the block is this thread's, 32 bytes long.
    let bytes = unsafe { std::slice::from_raw_parts(block, 32) };
    assert_eq!(&bytes[..4], &TLS_VALUES[0].to_le_bytes());
    assert!(bytes[16..].iter().all(|&b| b == 0), "zero fill");
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // SAFETY: as above.
            let thread = unsafe { image.attach_thread(TlsAttach::Thread) }.unwrap();
            assert_eq!((reason(), count()), (2, 2), "DLL_THREAD_ATTACH");
            assert_eq!(add(0), TLS_VALUES[1], "a fresh copy of the template");
            drop(thread);
            assert_eq!((reason(), count()), (3, 3), "DLL_THREAD_DETACH");
        });
    });
    assert_eq!(
        add(0),
        TLS_VALUES[1] + 5,
        "the first thread's block is untouched"
    );
    drop(main);
    assert_eq!((reason(), count()), (0, 4), "DLL_PROCESS_DETACH");
}

#[test]
fn a_thread_attaches_once_and_the_host_tls_is_untouched() {
    thread_local!(static HOST: std::cell::Cell<u32> = const { std::cell::Cell::new(17) });
    let image = bound(base_for(2));
    // SAFETY: as in the test above.
    let first = unsafe { image.attach_thread(TlsAttach::Process) }.unwrap();
    // SAFETY: as above.
    let again = unsafe { image.attach_thread(TlsAttach::Thread) };
    assert!(matches!(again, Err(ImageError::AlreadyAttached)));
    function1(&image, text(F_TLS_ADD))(1);
    assert_eq!(HOST.with(std::cell::Cell::get), 17);
    drop(first);
    // SAFETY: as above.
    let reattached = unsafe { image.attach_thread(TlsAttach::Process) }.unwrap();
    assert_eq!(function1(&image, text(F_TLS_ADD))(0), TLS_VALUES[1]);
    drop(reattached);
}

#[test]
fn two_images_have_separate_slots() {
    let a = bound(base_for(3));
    let b = bound(base_for(4));
    assert_ne!(a.tls_report().unwrap().slot, b.tls_report().unwrap().slot);
    // SAFETY: as above.
    let ta = unsafe { a.attach_thread(TlsAttach::Process) }.unwrap();
    // SAFETY: as above.
    let tb = unsafe { b.attach_thread(TlsAttach::Process) }.unwrap();
    function1(&a, text(F_TLS_ADD))(10);
    assert_eq!(function1(&b, text(F_TLS_ADD))(0), TLS_VALUES[1]);
    drop((ta, tb));
}

#[test]
fn a_detached_thread_still_reads_its_block_until_it_ends() {
    let image = bound(base_for(6));
    let add = function1(&image, text(F_TLS_ADD));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // SAFETY: as above.
            let thread = unsafe { image.attach_thread(TlsAttach::Thread) }.unwrap();
            assert_eq!(add(3), TLS_VALUES[1] + 3);
            drop(thread);
            // What runs as a thread ends (FLS callbacks) reads it after.
            assert_eq!(add(0), TLS_VALUES[1] + 3);
        });
    });
    assert_eq!(image.tls_threads(), 1);
}

#[test]
fn a_thread_that_ends_without_detaching_leaves_its_block_to_the_image() {
    let image = bound(base_for(5));
    assert_eq!(image.tls_threads(), 0);
    std::thread::scope(|scope| {
        let ended = scope.spawn(|| {
            // SAFETY: as above.
            let guard = unsafe { image.attach_thread(TlsAttach::Thread) }.unwrap();
            assert_eq!(image.tls_threads(), 1);
            // A thread that ends in `ExitThread` never drops its guard.
            #[expect(
                clippy::mem_forget,
                reason = "stands for a thread ending in ExitThread"
            )]
            std::mem::forget(guard);
        });
        // Joining the handle waits for the thread itself to end.
        ended.join().unwrap();
    });
    assert_eq!(image.tls_threads(), 1, "the image still holds the block");
    // SAFETY: as above.
    let main = unsafe { image.attach_thread(TlsAttach::Process) }.unwrap();
    assert_eq!(
        image.tls_threads(),
        1,
        "the next attach frees the ended thread's"
    );
    drop(main);
    assert_eq!(
        image.tls_threads(),
        1,
        "a detached thread keeps its block until it ends"
    );
    // Dropping the image frees the rest with it.
    drop(image);
}

#[test]
fn a_thread_attached_for_life_keeps_its_block_without_a_detach() {
    let image = bound(base_for(10));
    let add = function1(&image, text(F_TLS_ADD));
    let reason = || read_u32(&image, DATA + CALLBACK_REASON);
    let count = || read_u32(&image, DATA + CALLBACK_COUNT);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // SAFETY: imports are bound, and the callback only writes `.data`.
            unsafe { image.attach_thread_for_life(TlsAttach::Process) }.unwrap();
            assert_eq!((reason(), count()), (1, 1), "DLL_PROCESS_ATTACH");
            assert_eq!(add(2), TLS_VALUES[1] + 2);
            // SAFETY: as above.
            let again = unsafe { image.attach_thread(TlsAttach::Thread) };
            assert!(matches!(again, Err(ImageError::AlreadyAttached)));
        });
    });
    assert_eq!(count(), 1, "no detach was heard");
    assert_eq!(image.tls_threads(), 1, "the block goes with the image");
}

#[test]
fn a_running_thread_given_a_block_reads_a_fresh_template_and_hears_nothing() {
    use std::os::windows::io::AsRawHandle;
    use std::sync::{Arc, Barrier};
    let image = bound(base_for(11));
    let add = function1(&image, text(F_TLS_ADD));
    let count = || read_u32(&image, DATA + CALLBACK_COUNT);
    let given = Arc::new(Barrier::new(2));
    let read = Arc::new(Barrier::new(2));
    let thread = {
        let (given, read) = (Arc::clone(&given), Arc::clone(&read));
        std::thread::spawn(move || {
            given.wait();
            let value = add(1);
            read.wait();
            value
        })
    };
    let handle = thread.as_raw_handle();
    // SAFETY: a handle to a running thread of ours.
    let id = unsafe { windows_sys::Win32::System::Threading::GetThreadId(handle) };
    assert!(image.give_thread_tls(id, handle).unwrap());
    let twice = image.give_thread_tls(id, handle);
    assert!(matches!(twice, Err(ImageError::AlreadyAttached)));
    given.wait();
    read.wait();
    assert_eq!(thread.join().unwrap(), TLS_VALUES[1] + 1);
    assert_eq!(count(), 0, "no callback runs for a thread given a block");
    assert_eq!(image.tls_threads(), 1);
}
