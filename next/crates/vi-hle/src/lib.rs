//! The console's system APIs (kernel, memory, threads, files, time, audio,
//! input, the GDK runtime), one module per API family.
//!
//! The title's code calls these through its import table. Every function
//! this crate provides is in one sorted static table ([`registry`]) with
//! its status (implemented, host pass-through, stub);
//! [`resolve`] binds an import against it and, for DLLs the
//! [`HostPolicy`] allows, against the host. [`HleResolver`] is that lookup
//! as `vi-image`'s import resolver.
//!
//! * [`time`]: the performance counter, tick counts and the clock.
//! * [`sync`]: events, semaphores, mutexes, waits, closing handles.
//! * [`process`]: the title's images as the loader knows them, its main
//!   thread, its command line and how it ends.
//! * [`threads`]: title threads, their priority and affinity, and the
//!   [`TitleThreads`] extension point through which `vi-image` sets up
//!   each title thread's TLS.
//! * [`files`]: virtual drives, file handles, the C runtime's file calls.
//! * [`memory`]: console memory (`xmem.dll`) on `vi-memory`'s sections.
//! * [`audio`]: the audio hardware (`acphal`, `xapu`, `chad`).
//! * [`input`]: `GameInput`, over `XInput` pads and the keyboard.
//! * [`net`]: Winsock and `WinHTTP`, offline.
//! * [`storage`]: `DirectStorage` (`xcrdapi`).
//! * [`xg`]: the texture layout library (`xg_xs`).
//! * [`rpc`]: the RPC runtime's UUID calls (`rpcrt4`).
//! * [`window`]: the title's window, shown through a stand-in that always
//!   answers.
//!
//! Objects the title holds handles to live in a bounded, generation-checked
//! table ([`handles`]) owned by the process's [`Runtime`], its only global.
//! Every export runs behind a panic guard ([`boundary`]): nothing unwinds
//! into title code.

pub mod audio;
mod binding;
mod boundary;
mod com;
pub mod error;
pub mod files;
pub mod gdk;
pub mod handles;
mod host;
pub mod input;
pub mod memory;
pub mod net;
pub mod objects;
pub mod process;
pub mod registry;
pub mod rpc;
pub mod runtime;
pub mod storage;
pub mod sync;
mod table;
pub mod threads;
pub mod time;
pub mod window;
pub mod xg;

pub use binding::HleResolver;
pub use boundary::{EXPORT_SLOTS, EXPORT_TIMES};
pub use error::HleError;
pub use files::drives::{Access, DriveError, DriveMap};
pub use handles::{HandleError, HandleTable, MAX_TITLE_HANDLES, TitleHandle};
pub use host::HostPolicy;
pub use process::{CommandLine, LateBinding, TitleImages, end_title};
pub use registry::{
    Class, Export, Group, Resolution, Status, Symbol, TABLE, resolve, resolve_with,
};
pub use runtime::{AlreadyInstalled, Runtime, Stats, WriteObserver, runtime};
pub use threads::{AttachImages, CoreMap, LiveThreads, MAX_TITLE_THREADS, TitleThreads};

/// Mounts the title's virtual drives ([`DriveMap::for_title`]) in the
/// process's runtime.
///
/// # Errors
///
/// As [`DriveMap::for_title`]; the drives are unchanged.
pub fn install_drives(config: &vi_core::Config, title_folder: &str) -> Result<(), DriveError> {
    runtime().set_drives(DriveMap::for_title(config, title_folder)?);
    Ok(())
}
