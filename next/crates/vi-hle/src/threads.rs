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
//! **Which threads are alive.** Every title thread is registered in the
//! runtime's [`LiveThreads`] from before it runs until it ends (see
//! `threads_live`), which is how the runner knows when the title's code
//! has stopped running and what holds the setup. The title's main thread
//! ([`crate::Runtime::start_main_thread`]) is one of them; it runs
//! [`TitleThreads::start`] instead of a title routine.
//!
//! **What is unknown.** How the console numbers processors past its
//! eighth (SMT siblings or not): processor *i* is taken as core
//! *i* mod [`CONSOLE_PROCESSORS`]. Whether priorities above
//! `THREAD_PRIORITY_HIGHEST` mean more on the console than on Windows;
//! they pass through. A thread terminated before it starts leaks its start
//! record (a few bytes), as the title asked for no clean-up; so does one
//! that ends in `ExitThread` (its reference to the live list).

use std::ffi::c_void;
use std::os::windows::io::{FromRawHandle, OwnedHandle};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows_sys::Win32::Foundation::{
    ERROR_INVALID_PARAMETER, ERROR_SHUTDOWN_IN_PROGRESS, FILETIME, HANDLE,
};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::System::Threading::{
    CREATE_SUSPENDED, CreateThread, ExitThread, GetActiveProcessorCount, GetCurrentThreadId,
    GetExitCodeThread, GetThreadId, GetThreadPriority, GetThreadTimes, LPTHREAD_START_ROUTINE,
    ResumeThread, SetThreadAffinityMask, SetThreadDescription, SetThreadIdealProcessor,
    SetThreadPriority, SuspendThread, THREAD_CREATION_FLAGS, TerminateThread, WaitForSingleObject,
};
use windows_sys::core::{BOOL, HRESULT, PCWSTR};

use crate::boundary::{FALSE, fail, guard};
use crate::error::HleError;
use crate::objects::{KernelObject, Kinds, ObjectKind};
use crate::runtime::{Runtime, runtime};

#[path = "threads_live.rs"]
mod live;

use live::SetupRef;
pub use live::{LiveThreads, MAX_TITLE_THREADS};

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
/// How long a thread refused registration is given to end, in ms.
const REFUSED_THREAD_WAIT_MS: u32 = 5_000;
/// `STACK_SIZE_PARAM_IS_A_RESERVATION`: the stack size is the reserve.
const STACK_RESERVATION: THREAD_CREATION_FLAGS = 0x0001_0000;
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

    /// Runs the title's main thread on the calling new thread: what the
    /// OS does to start a process, then the executable's entry point.
    /// Returns its exit code. A setup without a main thread returns 0.
    fn start(&self) -> u32 {
        tracing::error!("the title thread setup has no main thread");
        0
    }
}

/// [`TitleThreads`] over mapped images: each title thread attaches to
/// every image's static TLS ([`vi_image::MappedImage::attach_thread`] with
/// [`vi_image::TlsAttach::Thread`]) and each DLL's `DllMain` hears
/// `DLL_THREAD_ATTACH` before the title's code runs; when the start
/// routine returns they hear `DLL_THREAD_DETACH` and the thread detaches.
///
/// A thread that ends in `ExitThread` skips the detach: its TLS callbacks
/// and `DllMain`s do not hear `DLL_THREAD_DETACH`, and its blocks stay with
/// the images until they are dropped. An image that fails to attach is logged and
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

    /// The images.
    pub fn images(&self) -> &[vi_image::MappedImage] {
        self.images.as_ref()
    }

    /// The images, given back.
    pub fn into_inner(self) -> T {
        self.images
    }
}

/// Tells each DLL in `images` of the calling thread with `reason`, in
/// order (attach) or newest first (detach).
///
/// # Safety
///
/// The images are bound and the thread is attached to their TLS.
unsafe fn notify_dlls(images: &[vi_image::MappedImage], reason: vi_image::DllReason) {
    let notify = |image: &vi_image::MappedImage| {
        // SAFETY: the caller's promise.
        unsafe { image.call_dll_main(reason, 0) };
    };
    if reason == vi_image::DllReason::ThreadAttach {
        images.iter().for_each(notify);
    } else {
        images.iter().rev().for_each(notify);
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
        // SAFETY: as above; the thread is attached now.
        unsafe { notify_dlls(images, vi_image::DllReason::ThreadAttach) };
        let code = body();
        // SAFETY: as above.
        unsafe { notify_dlls(images, vi_image::DllReason::ThreadDetach) };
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

/// What a new title thread runs.
#[derive(Clone, Copy)]
enum Body {
    /// The title's start routine with its parameter.
    Title {
        routine: unsafe extern "system" fn(*mut c_void) -> u32,
        parameter: *mut c_void,
    },
    /// The title's main thread ([`TitleThreads::start`]).
    Main,
}

/// What a new title thread needs to start: what it runs, the setup
/// installed when it was created (pinned by its entry in `live`), and the
/// list it unregisters from as it ends.
struct ThreadStart {
    body: Body,
    setup: Option<SetupRef>,
    live: Arc<LiveThreads>,
}

/// How a title thread is made.
struct Creation {
    attributes: *const SECURITY_ATTRIBUTES,
    stack_size: usize,
    flags: THREAD_CREATION_FLAGS,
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
    let body = Body::Title {
        routine,
        parameter: request.parameter.cast_mut(),
    };
    let creation = Creation {
        attributes: request.attributes,
        stack_size: request.stack_size,
        flags: request.flags,
    };
    // SAFETY: the title's arguments.
    let (raw, id) = unsafe { start_thread(rt, body, &creation) }?;
    if !request.id.is_null() {
        // SAFETY: the caller's pointer, writable as for the host's function.
        unsafe { request.id.write(id) };
    }
    // SAFETY: a thread handle the host just made for us.
    let object = unsafe { KernelObject::adopt(ObjectKind::Thread, raw) };
    Ok(slot.fill(object).raw() as HANDLE)
}

/// Starts the title's main thread in `rt`, with `stack_size` bytes of
/// stack reserved: it runs [`TitleThreads::start`] of the installed setup.
/// Returns a handle that waits for it.
pub(crate) fn spawn_main(rt: &Runtime, stack_size: usize) -> Result<OwnedHandle, HleError> {
    let creation = Creation {
        attributes: std::ptr::null(),
        stack_size,
        flags: STACK_RESERVATION,
    };
    // SAFETY: no title arguments; the body is the installed setup's.
    let (raw, _) = unsafe { start_thread(rt, Body::Main, &creation) }?;
    // SAFETY: a thread handle the host just made for us, owned by nobody else.
    Ok(unsafe { OwnedHandle::from_raw_handle(raw) })
}

/// Starts a thread of ours that runs title callbacks (the GDK runtime's
/// thread pool, say) as a title thread: registered in `rt`'s live list and
/// set up as every title thread is, so title code finds its TLS, running
/// `routine(parameter)` with `stack_size` bytes of stack reserved. Returns
/// a handle that waits for it.
///
/// # Errors
///
/// As [`Runtime::start_main_thread`].
///
/// # Safety
///
/// `routine` takes `parameter`, which it owns from the moment the thread
/// starts; if this fails, `parameter` is still the caller's.
pub(crate) unsafe fn spawn_worker(
    rt: &Runtime,
    routine: unsafe extern "system" fn(*mut c_void) -> u32,
    parameter: *mut c_void,
    stack_size: usize,
) -> Result<OwnedHandle, HleError> {
    let creation = Creation {
        attributes: std::ptr::null(),
        stack_size,
        flags: STACK_RESERVATION,
    };
    let body = Body::Title { routine, parameter };
    // SAFETY: no title attributes; the routine takes its parameter.
    let (raw, _) = unsafe { start_thread(rt, body, &creation) }?;
    // SAFETY: a thread handle the host just made for us, owned by nobody else.
    Ok(unsafe { OwnedHandle::from_raw_handle(raw) })
}

/// Makes a title thread running `body`, registered in `rt`'s live list
/// before it runs; returns its host handle (the caller's) and its id. It
/// stays suspended if `creation` asks for it.
///
/// # Safety
///
/// `creation.attributes` is null or valid, and a title `body` is title
/// code that takes its parameter.
unsafe fn start_thread(
    rt: &Runtime,
    body: Body,
    creation: &Creation,
) -> Result<(HANDLE, u32), HleError> {
    let setup = rt.title_threads();
    let context = Box::into_raw(Box::new(ThreadStart {
        body,
        setup: None,
        live: Arc::clone(rt.live_threads()),
    }));
    let mut id = 0;
    // SAFETY: the caller's attributes; our trampoline takes `context`. The
    // thread starts suspended, so `context` is ours until it is resumed.
    let raw = unsafe {
        CreateThread(
            creation.attributes,
            creation.stack_size,
            Some(title_thread_main),
            context.cast_const().cast(),
            creation.flags | CREATE_SUSPENDED,
            &raw mut id,
        )
    };
    if raw.is_null() {
        let error = HleError::Host(crate::boundary::last_error());
        // SAFETY: the thread was not made, so nothing else owns `context`.
        drop(unsafe { Box::from_raw(context) });
        return Err(error);
    }
    match rt.live_threads().register(id, raw, setup) {
        Ok(pinned) => {
            // SAFETY: the thread has not run, so nothing reads `context` yet;
            // resuming it orders this write before its first read.
            unsafe { (*context).setup = pinned };
            if creation.flags & CREATE_SUSPENDED == 0 {
                // SAFETY: the thread handle just made.
                unsafe { ResumeThread(raw) };
            }
            Ok((raw, id))
        }
        Err(error) => {
            // SAFETY: as above; the thread never ran.
            unsafe { discard(raw, context) };
            Err(error)
        }
    }
}

/// Ends a suspended thread that never ran and frees its start record.
///
/// # Safety
///
/// `raw` is the handle of a thread made suspended with `context`, never
/// resumed.
unsafe fn discard(raw: HANDLE, context: *mut ThreadStart) {
    // SAFETY: the caller's promise: the thread is ours and never ran.
    let terminated = unsafe { TerminateThread(raw, 0) } != 0;
    // SAFETY: the thread's handle.
    let ended =
        terminated && unsafe { WaitForSingleObject(raw, REFUSED_THREAD_WAIT_MS) } == WAIT_OBJECT_0;
    if ended {
        // SAFETY: the thread ended without running, so it never took `context`.
        drop(unsafe { Box::from_raw(context) });
    }
    // SAFETY: the handle CreateThread gave us.
    unsafe { CloseHandle(raw) };
}

/// Where every title thread starts.
///
/// # Safety
///
/// `context` is a `ThreadStart` from [`start_thread`], given to this
/// thread only.
unsafe extern "system" fn title_thread_main(context: *mut c_void) -> u32 {
    // SAFETY: `start_thread` made this box and handed it to this thread alone.
    let start = unsafe { Box::from_raw(context.cast::<ThreadStart>()) };
    let ThreadStart { body, setup, live } = *start;
    // SAFETY: this thread's entry pins the setup until it unregisters below.
    let setup = setup.map(|setup| unsafe { setup.get() });
    let code = match (body, setup) {
        (Body::Title { routine, parameter }, Some(setup)) => {
            // SAFETY: the title's routine with its parameter, as CreateThread runs it.
            run_setup(setup, &mut || unsafe { routine(parameter) })
        }
        // SAFETY: as above.
        (Body::Title { routine, parameter }, None) => unsafe { routine(parameter) },
        (Body::Main, Some(setup)) => run_main(setup),
        (Body::Main, None) => {
            tracing::error!("the title's main thread started without a setup");
            0
        }
    };
    // SAFETY: no arguments.
    live.unregister(unsafe { GetCurrentThreadId() });
    code
}

/// Runs the title's main thread through `setup`; a panic is logged and
/// ends the thread with exit code 0.
fn run_main(setup: &dyn TitleThreads) -> u32 {
    catch_unwind(AssertUnwindSafe(|| setup.start())).unwrap_or_else(|_| {
        tracing::error!("the title's main thread setup panicked");
        0
    })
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
    end_calling_thread(runtime(), code)
}

/// Ends the calling title thread with `code`: the setup's
/// [`TitleThreads::exit`], the thread leaves `rt`'s live list, then the
/// host's `ExitThread`. Nothing of the thread's frames runs again.
pub(crate) fn end_calling_thread(rt: &Runtime, code: u32) -> ! {
    if let Some(setup) = rt.title_threads()
        && catch_unwind(AssertUnwindSafe(|| setup.exit())).is_err()
    {
        tracing::error!("a title thread exit hook panicked");
    }
    // SAFETY: no arguments.
    rt.live_threads()
        .unregister(unsafe { GetCurrentThreadId() });
    // SAFETY: ends the calling thread, as the title asked.
    unsafe { ExitThread(code) }
}

/// The exit code of a title thread that the runtime's shutdown ended in a
/// wait: `ERROR_SHUTDOWN_IN_PROGRESS`.
pub const SHUT_DOWN_EXIT_CODE: u32 = ERROR_SHUTDOWN_IN_PROGRESS;

/// Ends the calling thread with [`SHUT_DOWN_EXIT_CODE`] if `rt` is shutting
/// down and the thread is one of the title's ([`LiveThreads`]); returns
/// otherwise. A wait the shutdown ends calls it: on the console a title
/// that is ended runs none of its code again, so its threads never see
/// such a wait return.
pub(crate) fn end_if_shutting_down(rt: &Runtime) {
    if !rt.is_shutting_down() {
        return;
    }
    // SAFETY: no arguments.
    let id = unsafe { GetCurrentThreadId() };
    if rt.live_threads().contains(id) {
        end_calling_thread(rt, SHUT_DOWN_EXIT_CODE);
    }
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
