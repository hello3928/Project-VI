//! Threads: creating title threads, their priority and processor affinity,
//! and the hooks every title thread runs as it starts and ends.
//!
//! **The console's contract.** `CreateThread` starts a thread at the
//! title's start routine with its parameter, suspended or not, and returns
//! a handle that waits until the thread ends. Priorities are the Windows
//! `THREAD_PRIORITY_*` values. Affinity masks and ideal processors number
//! the console's processors: [`CONSOLE_PROCESSORS`] cores, and titles pin
//! their threads to them (one worker per core, the render thread alone).
//!
//! **What we do.** A title thread is a host thread. It starts in our
//! trampoline, which runs the title's routine through the installed
//! [`TitleThreads`]; `ExitThread` calls [`TitleThreads::exit`] before the
//! host ends the thread. Its handle is a title handle over the host thread
//! handle. Console processor masks are spread over the host's processors
//! by [`CoreMap`], so the title's one-thread-per-core layout lands on
//! distinct host cores where the host has enough (hosts number SMT
//! siblings next to each other, and spreading skips them). Valid
//! priorities pass through unchanged.
//!
//! **Extension point.** Every thread that runs title code needs each
//! mapped image's static TLS first (`vi-image`). The runner installs a
//! [`TitleThreads`] once ([`crate::Runtime::set_title_threads`]), usually
//! [`AttachImages`] over the mapped images, which attaches every image with
//! `TlsAttach::Thread` and holds the guards across the title's routine.
//! Threads created before it is installed run without it. `exit` also runs
//! for a thread that calls `ExitThread` without starting in our trampoline
//! (the title's main thread, say), so it must accept a thread it never set
//! up.
//!
//! **What is unknown.** How the console numbers processors past its
//! eighth (SMT siblings or not): processor *i* is taken as core
//! *i* mod [`CONSOLE_PROCESSORS`]. Whether priorities above
//! `THREAD_PRIORITY_HIGHEST` mean more on the console than on Windows;
//! they pass through. A thread terminated before it starts leaks its start
//! record (a few bytes), as the title asked for no clean-up.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use windows_sys::Win32::Foundation::{ERROR_INVALID_PARAMETER, FILETIME, HANDLE};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::System::Threading::{
    CreateThread, ExitThread, GetActiveProcessorCount, GetExitCodeThread, GetThreadId,
    GetThreadPriority, GetThreadTimes, LPTHREAD_START_ROUTINE, ResumeThread, SetThreadAffinityMask,
    SetThreadDescription, SetThreadIdealProcessor, SetThreadPriority, SuspendThread,
    THREAD_CREATION_FLAGS, TerminateThread,
};
use windows_sys::core::{BOOL, HRESULT, PCWSTR};

use crate::boundary::{FALSE, fail, guard};
use crate::error::HleError;
use crate::objects::{KernelObject, Kinds, ObjectKind};
use crate::runtime::{Runtime, runtime};

/// The console's CPU cores, as titles number them in affinity masks.
pub const CONSOLE_PROCESSORS: u32 = 8;

/// The most host processors a mask holds: one processor group.
pub const MAX_HOST_PROCESSORS: u32 = usize::BITS;

const THREADS: Kinds = Kinds::one(ObjectKind::Thread);

/// `GetThreadPriority`'s failure value.
const THREAD_PRIORITY_ERROR_RETURN: i32 = 0x7FFF_FFFF;
/// `ResumeThread` and `SuspendThread`'s failure value.
const SUSPEND_FAILED: u32 = u32::MAX;
/// `SetThreadIdealProcessor`'s failure value.
const IDEAL_FAILED: u32 = u32::MAX;
/// `SetThreadIdealProcessor` with this asks for the current one only.
const MAXIMUM_PROCESSORS: u32 = 64;
/// `E_HANDLE`, `SetThreadDescription`'s failure for a bad handle.
#[expect(clippy::cast_possible_wrap, reason = "an HRESULT is a bit pattern")]
const E_HANDLE: HRESULT = 0x8007_0006_u32 as HRESULT;

/// What every title thread runs around the title's code: the extension
/// point through which the images' static TLS is set up.
///
/// [`TitleThreads::run`] is called on each new title thread with the
/// title's start routine as `body`; it sets the thread up, calls `body`
/// once, tears down and returns `body`'s exit code. Anything it holds
/// across `body` (each image's TLS guard) lives on the thread's own stack
/// and is dropped on the thread, as it ends. A thread that ends in
/// `ExitThread` never returns through `run`: [`TitleThreads::exit`] runs
/// first, so an implementation that must tear down there keeps what it
/// needs where `exit` can reach it.
///
/// Implementations must not panic; a panic is caught and logged, and the
/// thread ends with exit code 0 (from `run`) or goes on ending (from
/// `exit`).
pub trait TitleThreads: Send + Sync + std::fmt::Debug {
    /// Runs `body`, the title's start routine, on the calling new thread.
    fn run(&self, body: &mut dyn FnMut() -> u32) -> u32;

    /// The calling title thread is ending in `ExitThread`.
    fn exit(&self) {}
}

/// [`TitleThreads`] over mapped images: each title thread attaches to
/// every image's static TLS ([`vi_image::MappedImage::attach_thread`] with
/// [`vi_image::TlsAttach::Thread`]) before the title's code runs, and
/// detaches when the start routine returns.
///
/// A thread that ends in `ExitThread` skips the detach: its TLS callbacks
/// do not hear `DLL_THREAD_DETACH` and its blocks stay allocated until the
/// images are dropped. An image that fails to attach is logged and
/// skipped; the thread faults on its first access to that image's TLS,
/// which the crash reporter names.
#[derive(Debug)]
pub struct AttachImages<T> {
    images: T,
}

impl<T: AsRef<[vi_image::MappedImage]>> AttachImages<T> {
    /// Attaches title threads to each of `images`, which are bound and
    /// stay mapped while this lives.
    #[must_use]
    pub const fn new(images: T) -> Self {
        Self { images }
    }
}

impl<T> TitleThreads for AttachImages<T>
where
    T: AsRef<[vi_image::MappedImage]> + Send + Sync + std::fmt::Debug,
{
    fn run(&self, body: &mut dyn FnMut() -> u32) -> u32 {
        let images = self.images.as_ref();
        let mut guards = Vec::with_capacity(images.len());
        for image in images {
            // SAFETY: the images are bound and outlive the guards, which
            // drop on this thread before `run` returns.
            match unsafe { image.attach_thread(vi_image::TlsAttach::Thread) } {
                Ok(guard) => guards.push(guard),
                Err(error) => tracing::error!(image = image.name(), %error, "TLS attach failed"),
            }
        }
        let code = body();
        // Detach in the reverse order of attach, as the loader does.
        while let Some(guard) = guards.pop() {
            drop(guard);
        }
        code
    }
}

/// How console processors map to host processors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoreMap {
    host_processors: u32,
}

impl CoreMap {
    /// The map for this host's first processor group.
    #[must_use]
    pub fn for_host() -> Self {
        // SAFETY: no pointers; group 0 always exists.
        let count = unsafe { GetActiveProcessorCount(0) };
        Self::new(count)
    }

    /// The map for a host with `host_processors` logical processors (at
    /// least 1, at most [`MAX_HOST_PROCESSORS`] count).
    #[must_use]
    pub const fn new(host_processors: u32) -> Self {
        let host_processors = if host_processors == 0 {
            1
        } else if host_processors > MAX_HOST_PROCESSORS {
            MAX_HOST_PROCESSORS
        } else {
            host_processors
        };
        Self { host_processors }
    }

    /// The host processor that console processor `console` runs on: cores
    /// spread evenly over the host's processors.
    #[must_use]
    pub const fn processor(&self, console: u32) -> u32 {
        let core = console % CONSOLE_PROCESSORS;
        core * self.host_processors / CONSOLE_PROCESSORS
    }

    /// The host affinity mask for console mask `console`; `None` for an
    /// empty mask.
    #[must_use]
    pub const fn mask(&self, console: u64) -> Option<usize> {
        if console == 0 {
            return None;
        }
        let mut host = 0_usize;
        let mut bit = 0;
        while bit < u64::BITS {
            if console & (1 << bit) != 0 {
                host |= 1 << self.processor(bit);
            }
            bit += 1;
        }
        Some(host)
    }
}

/// What a new title thread needs to start: the title's routine and
/// parameter, and the setup installed when it was created.
struct ThreadStart {
    routine: unsafe extern "system" fn(*mut c_void) -> u32,
    parameter: *mut c_void,
    setup: Option<Arc<dyn TitleThreads>>,
}

/// `CreateThread`.
///
/// # Safety
///
/// `attributes` and `id` are null or valid, and `routine` is title code
/// that takes `parameter`, as for the host's function.
pub(crate) unsafe extern "system" fn create_thread(
    attributes: *const SECURITY_ATTRIBUTES,
    stack_size: usize,
    routine: LPTHREAD_START_ROUTINE,
    parameter: *const c_void,
    flags: THREAD_CREATION_FLAGS,
    id: *mut u32,
) -> HANDLE {
    guard("CreateThread", std::ptr::null_mut(), || {
        let request = ThreadRequest {
            attributes,
            stack_size,
            routine,
            parameter,
            flags,
            id,
        };
        // SAFETY: the caller's arguments.
        unsafe { spawn(runtime(), &request) }
            .unwrap_or_else(|error| fail(error.win32(), std::ptr::null_mut()))
    })
}

/// The arguments of `CreateThread`.
pub(crate) struct ThreadRequest {
    pub(crate) attributes: *const SECURITY_ATTRIBUTES,
    pub(crate) stack_size: usize,
    pub(crate) routine: LPTHREAD_START_ROUTINE,
    pub(crate) parameter: *const c_void,
    pub(crate) flags: THREAD_CREATION_FLAGS,
    pub(crate) id: *mut u32,
}

/// Starts a title thread in `rt` and returns its title handle. A slot is
/// taken first, so a thread never runs without a handle to it.
///
/// # Safety
///
/// As [`create_thread`].
pub(crate) unsafe fn spawn(rt: &Runtime, request: &ThreadRequest) -> Result<HANDLE, HleError> {
    let routine = request.routine.ok_or(HleError::InvalidParameter)?;
    let slot = rt.handles().reserve()?;
    let start = Box::new(ThreadStart {
        routine,
        parameter: request.parameter.cast_mut(),
        setup: rt.title_threads(),
    });
    let context = Box::into_raw(start);
    // SAFETY: the title's arguments; our trampoline takes `context`.
    let raw = unsafe {
        CreateThread(
            request.attributes,
            request.stack_size,
            Some(title_thread_main),
            context.cast_const().cast(),
            request.flags,
            request.id,
        )
    };
    if raw.is_null() {
        let error = HleError::Host(crate::boundary::last_error());
        // SAFETY: the thread was not made, so nothing else owns `context`.
        drop(unsafe { Box::from_raw(context) });
        return Err(error);
    }
    // SAFETY: a thread handle the host just made for us.
    let object = unsafe { KernelObject::adopt(ObjectKind::Thread, raw) };
    Ok(slot.fill(object).raw() as HANDLE)
}

/// Where every title thread starts.
///
/// # Safety
///
/// `context` is a `ThreadStart` from [`spawn`], given to this thread only.
unsafe extern "system" fn title_thread_main(context: *mut c_void) -> u32 {
    // SAFETY: `spawn` made this box and handed it to this thread alone.
    let start = unsafe { Box::from_raw(context.cast::<ThreadStart>()) };
    let ThreadStart {
        routine,
        parameter,
        setup,
    } = *start;
    // SAFETY: the title's routine with its parameter, as CreateThread runs it.
    let mut body = || unsafe { routine(parameter) };
    match setup {
        Some(setup) => run_setup(setup.as_ref(), &mut body),
        None => body(),
    }
}

/// Runs the title's `body` through `setup`; a panic in `setup` is logged
/// and ends the thread with exit code 0, never unwinding into title frames.
pub(crate) fn run_setup(setup: &dyn TitleThreads, body: &mut dyn FnMut() -> u32) -> u32 {
    catch_unwind(AssertUnwindSafe(|| setup.run(body))).unwrap_or_else(|_| {
        tracing::error!("a title thread setup panicked");
        0
    })
}

/// `ExitThread`: the setup's [`TitleThreads::exit`], then the host's
/// `ExitThread`.
///
/// # Safety
///
/// As the host's: the calling thread ends without unwinding.
pub(crate) unsafe extern "system" fn exit_thread(code: u32) -> ! {
    if let Some(setup) = runtime().title_threads()
        && catch_unwind(AssertUnwindSafe(|| setup.exit())).is_err()
    {
        tracing::error!("a title thread exit hook panicked");
    }
    // SAFETY: ends the calling thread, as the title asked.
    unsafe { ExitThread(code) }
}

/// `ResumeThread`.
///
/// # Safety
///
/// None beyond the host's: any handle value is checked.
pub(crate) unsafe extern "system" fn resume_thread(thread: HANDLE) -> u32 {
    guard("ResumeThread", SUSPEND_FAILED, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(thread, THREADS, SUSPEND_FAILED, |raw| unsafe {
            ResumeThread(raw)
        })
    })
}

/// `SuspendThread`.
///
/// # Safety
///
/// As [`resume_thread`].
pub(crate) unsafe extern "system" fn suspend_thread(thread: HANDLE) -> u32 {
    guard("SuspendThread", SUSPEND_FAILED, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(thread, THREADS, SUSPEND_FAILED, |raw| unsafe {
            SuspendThread(raw)
        })
    })
}

/// `GetExitCodeThread`.
///
/// # Safety
///
/// `code` is writable for 4 bytes, as for the host's function.
pub(crate) unsafe extern "system" fn get_exit_code_thread(thread: HANDLE, code: *mut u32) -> BOOL {
    guard("GetExitCodeThread", FALSE, || {
        // SAFETY: a host handle kept open for the call; the title's pointer.
        runtime().with_host(thread, THREADS, FALSE, |raw| unsafe {
            GetExitCodeThread(raw, code)
        })
    })
}

/// `GetThreadId`.
///
/// # Safety
///
/// As [`resume_thread`].
pub(crate) unsafe extern "system" fn get_thread_id(thread: HANDLE) -> u32 {
    guard("GetThreadId", 0, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(thread, THREADS, 0, |raw| unsafe { GetThreadId(raw) })
    })
}

/// `SetThreadPriority`, with the console's values checked.
///
/// # Safety
///
/// As [`resume_thread`].
pub(crate) unsafe extern "system" fn set_thread_priority(thread: HANDLE, priority: i32) -> BOOL {
    guard("SetThreadPriority", FALSE, || {
        let Some(priority) = host_priority(priority) else {
            return fail(ERROR_INVALID_PARAMETER, FALSE);
        };
        runtime().with_host(thread, THREADS, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call.
            unsafe { SetThreadPriority(raw, priority) }
        })
    })
}

/// The host priority for console priority `priority`: the same value, if
/// it is one Windows defines.
#[must_use]
pub const fn host_priority(priority: i32) -> Option<i32> {
    const IDLE: i32 = -15;
    const TIME_CRITICAL: i32 = 15;
    const BACKGROUND_BEGIN: i32 = 0x0001_0000;
    const BACKGROUND_END: i32 = 0x0002_0000;
    match priority {
        IDLE | -2..=2 | TIME_CRITICAL | BACKGROUND_BEGIN | BACKGROUND_END => Some(priority),
        _ => None,
    }
}

/// `GetThreadPriority`.
///
/// # Safety
///
/// As [`resume_thread`].
pub(crate) unsafe extern "system" fn get_thread_priority(thread: HANDLE) -> i32 {
    let failed = THREAD_PRIORITY_ERROR_RETURN;
    guard("GetThreadPriority", failed, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(thread, THREADS, failed, |raw| unsafe {
            GetThreadPriority(raw)
        })
    })
}

/// `SetThreadAffinityMask`, with the console mask mapped to the host's.
/// Returns the host's previous mask (nonzero on success).
///
/// # Safety
///
/// As [`resume_thread`].
pub(crate) unsafe extern "system" fn set_thread_affinity_mask(
    thread: HANDLE,
    mask: usize,
) -> usize {
    guard("SetThreadAffinityMask", 0, || {
        let rt = runtime();
        let Some(host) = rt.cores().mask(mask as u64) else {
            return fail(ERROR_INVALID_PARAMETER, 0);
        };
        rt.with_host(thread, THREADS, 0, |raw| {
            // SAFETY: a host handle kept open for the call.
            unsafe { SetThreadAffinityMask(raw, host) }
        })
    })
}

/// `SetThreadIdealProcessor`, with the console processor mapped to the
/// host's. Returns the host's previous ideal processor.
///
/// # Safety
///
/// As [`resume_thread`].
pub(crate) unsafe extern "system" fn set_thread_ideal_processor(thread: HANDLE, ideal: u32) -> u32 {
    guard("SetThreadIdealProcessor", IDEAL_FAILED, || {
        let rt = runtime();
        let host = if ideal == MAXIMUM_PROCESSORS {
            ideal
        } else {
            rt.cores().processor(ideal)
        };
        rt.with_host(thread, THREADS, IDEAL_FAILED, |raw| {
            // SAFETY: a host handle kept open for the call.
            unsafe { SetThreadIdealProcessor(raw, host) }
        })
    })
}

/// `SetThreadDescription`: the host thread gets the name, for debuggers
/// and crash reports.
///
/// # Safety
///
/// `description` is a NUL-terminated wide string, as for the host's.
pub(crate) unsafe extern "system" fn set_thread_description(
    thread: HANDLE,
    description: PCWSTR,
) -> HRESULT {
    guard("SetThreadDescription", E_HANDLE, || {
        match runtime().host_ref(thread, THREADS) {
            // SAFETY: a host handle kept open for the call; the title's string.
            Ok(host) => unsafe { SetThreadDescription(host.raw(), description) },
            Err(_) => E_HANDLE,
        }
    })
}

/// `GetThreadTimes`.
///
/// # Safety
///
/// The four pointers are writable `FILETIME`s, as for the host's.
pub(crate) unsafe extern "system" fn get_thread_times(
    thread: HANDLE,
    creation: *mut FILETIME,
    exit: *mut FILETIME,
    kernel: *mut FILETIME,
    user: *mut FILETIME,
) -> BOOL {
    guard("GetThreadTimes", FALSE, || {
        runtime().with_host(thread, THREADS, FALSE, |raw| {
            // SAFETY: a host handle kept open for the call; the title's pointers.
            unsafe { GetThreadTimes(raw, creation, exit, kernel, user) }
        })
    })
}

/// `TerminateThread`.
///
/// # Safety
///
/// As the host's: the thread ends wherever it is.
pub(crate) unsafe extern "system" fn terminate_thread(thread: HANDLE, code: u32) -> BOOL {
    guard("TerminateThread", FALSE, || {
        // SAFETY: a host handle kept open for the call.
        runtime().with_host(thread, THREADS, FALSE, |raw| unsafe {
            TerminateThread(raw, code)
        })
    })
}

#[cfg(test)]
#[path = "threads_tests.rs"]
mod tests;
