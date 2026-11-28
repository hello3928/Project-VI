//! PE32+ images of the title and its DLLs: parsing, mapping into this
//! process, relocation, import binding, TLS and the crash reporter.
//!
//! The title's x86-64 code runs unchanged in this process, so its images
//! are mapped the way the OS loader would map them, but by hand, so that no
//! title code runs and no import goes to the OS:
//!
//! 1. [`pe::PeImage::parse`] reads and validates the file (no `unsafe`;
//!    any `&[u8]`, malformed input is an `Err`);
//! 2. [`MappedImage::map`] places, relocates and protects it, sets up its
//!    static TLS and registers its exception table;
//! 3. [`MappedImage::bind_imports`] fills the IAT through a [`Resolver`];
//!    imports nobody resolves get a stub that reports which one was called;
//! 4. [`MappedImage::attach_thread`] gives each thread that runs title code
//!    the image's TLS block and runs its TLS callbacks;
//! 5. [`CrashReporter`] names faults in mapped images as `module+rva`.
//!
//! Everything this crate allocates in the process (image memory, stubs,
//! thunks, TLS slots and blocks, the function table registration and the
//! exception handler) is owned by a value whose `Drop` releases it.

#![cfg(all(windows, target_arch = "x86_64"))]

mod bind;
mod crash;
mod error;
mod map;
mod os;
pub mod pe;
mod stubs;
mod tls;

pub use bind::{BindReport, Provider, Resolution, Resolver};
pub use crash::{CrashReporter, MAX_MODULES, MAX_REPORTS};
pub use error::{ImageError, PeError};
pub use map::{DllReason, ExportAddress, MAX_IMAGE_SIZE, MappedImage};
pub use stubs::{
    MAX_UNRESOLVED, UnresolvedHandler, UnresolvedImport, report_and_abort, report_and_return_zero,
};
pub use tls::{MAX_TLS_THREADS, ThreadTls, TlsAttach, TlsReport};
