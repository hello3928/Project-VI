//! The title threads that are alive.
//!
//! Every thread that runs title code is registered here from the moment it
//! is made (suspended) until it ends: its id, a handle of our own that
//! waits for it, and its pin on the [`TitleThreads`] setup it runs under.
//! The thread itself holds no reference to the setup, only the address the
//! pin keeps valid, so a thread that ends in `ExitThread`, or is ended from
//! outside, leaves nothing behind that keeps the setup (and the images it
//! owns) alive: its entry is dropped when it unregisters on its way out, or
//! by [`LiveThreads::reap`] once its handle says it is gone.
//!
//! At most [`MAX_TITLE_THREADS`] are registered at once; a thread past that
//! is refused before it runs. The list is touched when a thread starts or
//! ends and when the runner counts, never per call.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    DUPLICATE_SAME_ACCESS, DuplicateHandle, ERROR_NO_SYSTEM_RESOURCES, HANDLE, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, WaitForSingleObject};

use super::TitleThreads;
use crate::error::HleError;

/// Most title threads alive at once.
pub const MAX_TITLE_THREADS: usize = 1024;

/// How often [`LiveThreads::wait_for_none`] looks again.
const POLL: Duration = Duration::from_millis(10);

/// One registered thread.
#[derive(Debug)]
struct LiveThread {
    id: u32,
    handle: OwnedHandle,
    /// Keeps the setup the thread runs under alive while it runs; held,
    /// never read.
    _setup: Option<Arc<dyn TitleThreads>>,
}

/// The setup a registered thread runs under, by address: valid while the
/// thread's entry is registered, which is until the thread itself
/// unregisters or has ended.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetupRef(NonNull<dyn TitleThreads>);

impl SetupRef {
    /// The setup.
    ///
    /// # Safety
    ///
    /// Called on the registered thread, before it unregisters: its entry's
    /// pin keeps the setup alive.
    pub(crate) unsafe fn get<'a>(self) -> &'a dyn TitleThreads {
        // SAFETY: the caller's promise; the pin is an `Arc` of this setup.
        unsafe { self.0.as_ref() }
    }
}

/// The title threads that are alive.
#[derive(Debug, Default)]
pub struct LiveThreads {
    entries: Mutex<Vec<LiveThread>>,
}

impl LiveThreads {
    /// Registers thread `id`, whose host handle is `thread`, running under
    /// `setup`; returns the setup's address for the thread to use.
    ///
    /// # Errors
    ///
    /// [`HleError::Host`] with `ERROR_NO_SYSTEM_RESOURCES` past
    /// [`MAX_TITLE_THREADS`], or the host's error if the handle cannot be
    /// duplicated.
    pub(crate) fn register(
        &self,
        id: u32,
        thread: HANDLE,
        setup: Option<Arc<dyn TitleThreads>>,
    ) -> Result<Option<SetupRef>, HleError> {
        let handle = duplicate(thread)?;
        let pinned = setup
            .as_ref()
            .map(|setup| SetupRef(NonNull::from(setup.as_ref())));
        let mut entries = self.lock();
        if entries.len() >= MAX_TITLE_THREADS {
            return Err(HleError::Host(ERROR_NO_SYSTEM_RESOURCES));
        }
        entries.push(LiveThread {
            id,
            handle,
            _setup: setup,
        });
        Ok(pinned)
    }

    /// Forgets thread `id` (the caller, ending); its pin is dropped.
    pub(crate) fn unregister(&self, id: u32) {
        let removed = {
            let mut entries = self.lock();
            entries
                .iter()
                .position(|entry| entry.id == id)
                .map(|at| entries.swap_remove(at))
        };
        drop(removed);
    }

    /// Forgets the threads that have ended without unregistering; returns
    /// how many are alive.
    pub fn reap(&self) -> usize {
        let mut ended = Vec::new();
        let alive = {
            let mut entries = self.lock();
            let mut at = 0;
            while at < entries.len() {
                if has_ended(&entries[at].handle) {
                    ended.push(entries.swap_remove(at));
                } else {
                    at += 1;
                }
            }
            entries.len()
        };
        // Pins are dropped outside the lock: the last one may drop images.
        drop(ended);
        alive
    }

    /// Waits until no title thread is alive, for at most `deadline`;
    /// returns how many still are.
    pub fn wait_for_none(&self, deadline: Duration) -> usize {
        let start = Instant::now();
        loop {
            let alive = self.reap();
            if alive == 0 || start.elapsed() >= deadline {
                return alive;
            }
            std::thread::sleep(POLL);
        }
    }

    /// Whether thread `id` is registered.
    #[must_use]
    pub fn contains(&self, id: u32) -> bool {
        self.lock().iter().any(|entry| entry.id == id)
    }

    /// The ids of the threads registered now.
    #[must_use]
    pub fn ids(&self) -> Vec<u32> {
        self.lock().iter().map(|entry| entry.id).collect()
    }

    fn lock(&self) -> MutexGuard<'_, Vec<LiveThread>> {
        // Every change is one push or one removal: a panic elsewhere leaves
        // the list consistent.
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A handle of our own to `thread`.
fn duplicate(thread: HANDLE) -> Result<OwnedHandle, HleError> {
    let mut copy: HANDLE = std::ptr::null_mut();
    // SAFETY: the current process's pseudo handle, a live thread handle and
    // a writable out value.
    // SAFETY: no arguments.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: see above.
    let ok = unsafe {
        DuplicateHandle(
            process,
            thread,
            process,
            &raw mut copy,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if ok == 0 {
        return Err(HleError::Host(crate::boundary::last_error()));
    }
    // SAFETY: a handle the host just made for us, owned by nobody else.
    Ok(unsafe { OwnedHandle::from_raw_handle(copy) })
}

/// Whether the thread behind `handle` has ended. A zero-timeout wait never
/// blocks, so it may be asked under the list's lock.
fn has_ended(handle: &OwnedHandle) -> bool {
    // SAFETY: a thread handle the entry owns.
    unsafe { WaitForSingleObject(handle.as_raw_handle(), 0) == WAIT_OBJECT_0 }
}
