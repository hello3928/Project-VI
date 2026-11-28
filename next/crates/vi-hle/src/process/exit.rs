//! How the title ends its process, and the signal the runner waits on.
//!
//! **The console's contract.** A title ends with the C runtime's `exit`
//! (which runs the functions registered with `atexit`, newest first, and
//! the executable's thread-local destructor callback before them), with
//! `_exit`, `ExitProcess` or `TerminateProcess` on itself (which run
//! nothing), or with `abort` and `terminate` (exit code 3). `_cexit` runs
//! what `exit` runs and returns; `_c_exit` runs nothing and returns.
//!
//! **What we do.** The title's process is ours, so none of these end it:
//! the code goes to the runtime's [`ExitSignal`], which the runner waits
//! on, and the calling thread ends (`ExitThread`, through the title
//! thread setup) instead of the process. The runner then decides how the
//! process ends: it waits for the title's other threads and tears down
//! (`vi-cli`). The `atexit` table is ours too (the host's would call into
//! the title's images as our own process ends, after they are unmapped):
//! at most [`MAX_AT_EXIT`] functions, refused past that as the C runtime
//! refuses when it is out of memory.
//!
//! **What is unknown.** Whether the console runs `atexit` functions when
//! a title ends itself some other way (suspended by the system); here only
//! `exit` and `_cexit` run them, as on Windows.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetProcessId, TerminateProcess};
use windows_sys::core::BOOL;

use crate::boundary::guard;
use crate::runtime::{Runtime, runtime};
use crate::threads::end_calling_thread;

/// Most functions the title may register with `atexit`.
pub const MAX_AT_EXIT: usize = 1 << 16;

/// The exit code of `abort` and `terminate`.
pub const ABORT_EXIT_CODE: u32 = 3;

/// `DLL_PROCESS_DETACH`, the reason the thread-local callback is given.
const DLL_PROCESS_DETACH: u32 = 0;

/// The current process's pseudo handle.
const CURRENT_PROCESS: HANDLE = -1_isize as HANDLE;

/// The code the title ended with, once it has; the runner waits on it.
#[derive(Debug, Default)]
pub struct ExitSignal {
    code: Mutex<Option<u32>>,
    ended: Condvar,
}

impl ExitSignal {
    /// Records `code` as the title's exit code and wakes the waiters; the
    /// first code wins. Returns whether this call recorded it.
    pub fn request(&self, code: u32) -> bool {
        let mut current = self.lock();
        if current.is_some() {
            return false;
        }
        *current = Some(code);
        self.ended.notify_all();
        true
    }

    /// The exit code, if the title has ended.
    #[must_use]
    pub fn code(&self) -> Option<u32> {
        *self.lock()
    }

    /// Waits at most `timeout` for the title to end; its code if it has.
    #[must_use]
    pub fn wait(&self, timeout: Duration) -> Option<u32> {
        let current = self.lock();
        let (current, _) = self
            .ended
            .wait_timeout_while(current, timeout, |code| code.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        *current
    }

    fn lock(&self) -> MutexGuard<'_, Option<u32>> {
        self.code.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A function the title registered to run at `exit`.
type ExitFunction = unsafe extern "C" fn();

/// The executable's thread-local destructor callback, a TLS callback.
type ThreadLocalCallback = unsafe extern "system" fn(usize, u32, usize);

/// What `exit` runs: the functions registered with `atexit` and the
/// executable's thread-local destructor callback.
#[derive(Debug, Default)]
pub struct AtExit {
    functions: Mutex<Vec<usize>>,
    thread_local: AtomicUsize,
}

impl AtExit {
    /// Adds `function` to run at `exit`; `false` when the table is full.
    fn push(&self, function: usize) -> bool {
        let mut functions = self.lock();
        if functions.len() >= MAX_AT_EXIT {
            return false;
        }
        functions.push(function);
        true
    }

    /// How many functions are registered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether none are.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Forgets every registration without running it (the title's images
    /// are going); returns how many functions there were.
    pub fn forget(&self) -> usize {
        self.thread_local.store(0, Ordering::Release);
        let mut functions = self.lock();
        let count = functions.len();
        functions.clear();
        count
    }

    /// Runs the thread-local callback, then every registered function,
    /// newest first, each once; a function may register more, which run
    /// too. The lock is not held while title code runs.
    ///
    /// # Safety
    ///
    /// Runs title code: the registered functions are the title's and its
    /// images are mapped.
    unsafe fn run(&self) {
        let callback = self.thread_local.swap(0, Ordering::AcqRel);
        if callback != 0 {
            // SAFETY: the title registered this TLS callback, which takes
            // the loader's arguments.
            let callback = unsafe { std::mem::transmute::<usize, ThreadLocalCallback>(callback) };
            // SAFETY: as above.
            unsafe { callback(0, DLL_PROCESS_DETACH, 0) };
        }
        // Each pass takes one function, so the table's ceiling bounds the
        // walk (twice over, for functions registered while it runs).
        for _ in 0..2 * MAX_AT_EXIT {
            let Some(function) = self.lock().pop() else {
                return;
            };
            // SAFETY: the title registered this function, which takes no
            // arguments.
            let function = unsafe { std::mem::transmute::<usize, ExitFunction>(function) };
            // SAFETY: as above.
            unsafe { function() };
        }
    }

    fn lock(&self) -> MutexGuard<'_, Vec<usize>> {
        self.functions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Ends the title with `code` in `rt`: records it and ends the calling
/// thread. Used by every exit path, and by the runner's unresolved-import
/// trap.
pub fn end_title(rt: &Runtime, code: u32) -> ! {
    if rt.exit_signal().request(code) {
        tracing::info!(code = format_args!("{code:#x}"), "the title ends");
    }
    end_calling_thread(rt, code)
}

/// `exit(int)`.
pub(crate) extern "C" fn exit(code: i32) -> ! {
    let rt = runtime();
    // SAFETY: the title's own registrations, while its images are mapped.
    guard("exit", (), || unsafe { rt.at_exit().run() });
    end_title(rt, code.cast_unsigned())
}

/// `_exit(int)`, `_Exit`, `quick_exit`'s end: no `atexit` functions.
pub(crate) extern "C" fn exit_now(code: i32) -> ! {
    end_title(runtime(), code.cast_unsigned())
}

/// `ExitProcess(UINT)`.
pub(crate) extern "system" fn exit_process(code: u32) -> ! {
    end_title(runtime(), code)
}

/// `_cexit()`: what `exit` runs, without ending.
pub(crate) extern "C" fn cexit() {
    // SAFETY: as in `exit`.
    guard("_cexit", (), || unsafe { runtime().at_exit().run() });
}

/// `_c_exit()`: nothing to run, nothing ends.
pub(crate) extern "C" fn c_exit() {}

/// `abort()`.
pub(crate) extern "C" fn abort() -> ! {
    tracing::error!(from = %super::modules::caller(), "the title aborts");
    end_title(runtime(), ABORT_EXIT_CODE)
}

/// `terminate()`: the C++ runtime's end, as `abort`.
pub(crate) extern "C" fn terminate() -> ! {
    tracing::error!(from = %super::modules::caller(), "the title calls terminate");
    end_title(runtime(), ABORT_EXIT_CODE)
}

/// `_crt_atexit(_PVFV)`: 0 when registered.
pub(crate) extern "C" fn crt_atexit(function: Option<ExitFunction>) -> i32 {
    guard("_crt_atexit", -1, || match function {
        Some(function) if runtime().at_exit().push(function as usize) => 0,
        _ => -1,
    })
}

/// `_register_thread_local_exe_atexit_callback(_tls_callback_type)`.
pub(crate) extern "C" fn register_thread_local_exe_atexit_callback(
    callback: Option<ThreadLocalCallback>,
) {
    if let Some(callback) = callback {
        let at_exit = runtime().at_exit();
        at_exit
            .thread_local
            .store(callback as usize, Ordering::Release);
    }
}

/// `TerminateProcess(HANDLE, UINT)`: the title ending itself ends the
/// title; any other process is the host's.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn terminate_process(process: HANDLE, code: u32) -> BOOL {
    // SAFETY: no arguments.
    let ours = unsafe { GetCurrentProcessId() };
    // SAFETY: a process handle from the title, which the host checks.
    let own = process == CURRENT_PROCESS || unsafe { GetProcessId(process) } == ours;
    if own {
        end_title(runtime(), code);
    }
    // SAFETY: as above.
    unsafe { TerminateProcess(process, code) }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    use super::*;

    #[test]
    fn the_first_exit_code_wins_and_wakes_the_waiter() {
        let signal = Arc::new(ExitSignal::default());
        assert_eq!(signal.wait(Duration::from_millis(1)), None);
        let waiter = {
            let signal = Arc::clone(&signal);
            std::thread::spawn(move || signal.wait(Duration::from_secs(30)))
        };
        assert!(signal.request(7));
        assert!(!signal.request(9));
        assert_eq!(waiter.join().unwrap(), Some(7));
        assert_eq!(signal.code(), Some(7));
    }

    static ORDER: AtomicU32 = AtomicU32::new(0);
    static SEEN_REASON: AtomicU32 = AtomicU32::new(u32::MAX);

    unsafe extern "C" fn first() {
        ORDER.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "C" fn second() {
        // Runs before `first`: the order is newest first.
        assert_eq!(ORDER.fetch_add(10, Ordering::SeqCst), 0);
    }

    unsafe extern "system" fn thread_local(_: usize, reason: u32, _: usize) {
        SEEN_REASON.store(reason, Ordering::SeqCst);
        assert_eq!(
            ORDER.load(Ordering::SeqCst),
            0,
            "before the atexit functions"
        );
    }

    #[test]
    fn exit_functions_run_newest_first_after_the_thread_local_callback() {
        let at_exit = AtExit::default();
        assert!(at_exit.push(first as ExitFunction as usize));
        assert!(at_exit.push(second as ExitFunction as usize));
        let callback = thread_local as ThreadLocalCallback as usize;
        at_exit.thread_local.store(callback, Ordering::SeqCst);
        assert_eq!(at_exit.len(), 2);
        // SAFETY: our own functions.
        unsafe { at_exit.run() };
        assert_eq!(ORDER.load(Ordering::SeqCst), 11);
        assert_eq!(SEEN_REASON.load(Ordering::SeqCst), DLL_PROCESS_DETACH);
        assert!(at_exit.is_empty());
        // SAFETY: nothing is left to run.
        unsafe { at_exit.run() };
        assert_eq!(ORDER.load(Ordering::SeqCst), 11, "each runs once");
    }
}
