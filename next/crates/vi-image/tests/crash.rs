//! The crash reporter names a fault in a mapped image as `module+rva`.
//!
//! One test per binary: a process has one crash reporter at a time.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed step is a failed test"
)]

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};

use common::*;
use vi_image::pe::PeImage;
use vi_image::{CrashReporter, ImageError, MappedImage};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
};

/// Where the synthetic image's faulting load is.
static FAULT_AT: AtomicUsize = AtomicUsize::new(0);
/// Length of `mov eax, [0]`.
const FAULT_LEN: u64 = 7;

/// Runs after the reporter (it is registered last): steps over the fault
/// at `FAULT_AT`, so the test goes on.
unsafe extern "system" fn step_over(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes valid exception pointers.
    let pointers = unsafe { &*info };
    // SAFETY: as above; the context is ours to change while we run.
    let context = unsafe { &mut *pointers.ContextRecord };
    if usize::try_from(context.Rip).ok() == Some(FAULT_AT.load(Ordering::Relaxed)) {
        context.Rip += FAULT_LEN;
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    0
}

#[test]
fn a_fault_in_a_mapped_image_is_logged_with_module_rva_and_registers() {
    let folder = tempfile::tempdir().unwrap();
    let log = folder.path().join("crashes.log");
    let bytes = synthetic_image(base_for(0));
    let image = MappedImage::map(&PeImage::parse(&bytes).unwrap(), "synthetic.exe").unwrap();
    let reporter = CrashReporter::install(&log).unwrap();
    assert!(matches!(
        CrashReporter::install(&log),
        Err(ImageError::CrashReporterActive)
    ));
    reporter.add_image(&image).unwrap();
    FAULT_AT.store(image.address_of(text(F_FAULT)).unwrap(), Ordering::Relaxed);
    // SAFETY: registers a handler that only steps over the one fault.
    let fixer = unsafe { AddVectoredExceptionHandler(0, Some(step_over)) };
    assert!(!fixer.is_null());
    function0(&image, text(F_FAULT))();
    // SAFETY: removes the handler registered above.
    unsafe { RemoveVectoredExceptionHandler(fixer) };
    assert_eq!(reporter.counts(), (1, 0));
    drop(reporter);

    let text = std::fs::read_to_string(&log).unwrap();
    let rva = TEXT + F_FAULT;
    assert!(
        text.contains(&format!("at synthetic.exe+{rva:#x} (read of 0x0)")),
        "{text}"
    );
    assert!(text.contains("exception 0xc0000005"), "{text}");
    assert!(
        text.contains(" rip 0x") && text.contains(" r15 0x"),
        "{text}"
    );
    let caller = text.lines().find(|line| line.starts_with("  #0 "));
    let caller = caller.unwrap_or_else(|| panic!("the caller is listed: {text}"));
    assert!(
        caller.contains(".exe+0x") && !caller.contains("synthetic"),
        "the caller is in the test binary: {text}"
    );

    let reporter = CrashReporter::install(&log).unwrap();
    assert_eq!(
        reporter.counts(),
        (0, 0),
        "a new installation starts counting again"
    );
}
