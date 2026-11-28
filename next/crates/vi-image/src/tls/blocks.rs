//! The TLS blocks of one image's threads, owned by the image.
//!
//! A thread's block must outlive its detach: Windows runs code as a thread
//! ends (FLS callbacks, the C runtime's per-thread clean-up) after the
//! thread's routine has returned, and title code among it reads its TLS.
//! So a detach only marks the thread's entry; the block is freed once the
//! thread has ended, which each attach checks (a zero-timeout wait on a
//! handle the entry holds), or when the thread attaches again, or with the
//! image. A thread that ends without detaching (in `ExitThread`, or ended
//! from outside) is freed the same way.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::{Mutex, MutexGuard, PoisonError};

use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, WAIT_OBJECT_0};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, GetCurrentThreadId, WaitForSingleObject,
};

use super::MAX_TLS_THREADS;
use crate::ImageError;
use crate::os::AlignedBlock;

/// One thread's block.
#[derive(Debug)]
struct Entry {
    thread: u32,
    /// Waits for the thread to end.
    handle: OwnedHandle,
    attached: bool,
    /// Owned for the thread; title code reaches it through the slot.
    _block: AlignedBlock,
}

/// The blocks of one image's threads.
#[derive(Debug, Default)]
pub(super) struct Blocks {
    entries: Mutex<Vec<Entry>>,
}

impl Blocks {
    /// Gives the calling thread `block`, freeing the blocks of threads that
    /// have ended and the calling thread's earlier one; returns its address.
    pub(super) fn attach(&self, block: AlignedBlock) -> Result<*mut u8, ImageError> {
        // SAFETY: no arguments.
        let thread = unsafe { GetCurrentThreadId() };
        let handle = current_thread()?;
        let address = block.as_ptr();
        let mut entries = self.lock();
        if entries.iter().any(|e| e.thread == thread && e.attached) {
            return Err(ImageError::AlreadyAttached);
        }
        entries.retain(|entry| entry.thread != thread && !has_ended(&entry.handle));
        if entries.len() >= MAX_TLS_THREADS {
            return Err(ImageError::TooMany {
                what: "threads holding one image's TLS",
                max: MAX_TLS_THREADS,
            });
        }
        entries.push(Entry {
            thread,
            handle,
            attached: true,
            _block: block,
        });
        Ok(address)
    }

    /// Gives thread `thread` (another one, running), which waits on
    /// `handle`, `block`; returns its address. A thread that has a block
    /// already is refused.
    pub(super) fn adopt(
        &self,
        thread: u32,
        handle: OwnedHandle,
        block: AlignedBlock,
    ) -> Result<*mut u8, ImageError> {
        let address = block.as_ptr();
        let mut entries = self.lock();
        entries.retain(|entry| !has_ended(&entry.handle));
        if entries.iter().any(|e| e.thread == thread) {
            return Err(ImageError::AlreadyAttached);
        }
        if entries.len() >= MAX_TLS_THREADS {
            return Err(ImageError::TooMany {
                what: "threads holding one image's TLS",
                max: MAX_TLS_THREADS,
            });
        }
        // Not attached: no guard detaches it; it goes when the thread ends.
        entries.push(Entry {
            thread,
            handle,
            attached: false,
            _block: block,
        });
        Ok(address)
    }

    /// Whether the calling thread is attached.
    pub(super) fn is_attached(&self) -> bool {
        // SAFETY: no arguments.
        let thread = unsafe { GetCurrentThreadId() };
        self.lock().iter().any(|e| e.thread == thread && e.attached)
    }

    /// Marks thread `thread` detached; its block stays until it has ended.
    pub(super) fn detach(&self, thread: u32) {
        if let Some(entry) = self.lock().iter_mut().find(|e| e.thread == thread) {
            entry.attached = false;
        }
    }

    /// Frees thread `thread`'s block at once (an attach that failed).
    pub(super) fn forget(&self, thread: u32) {
        self.lock().retain(|entry| entry.thread != thread);
    }

    /// Threads with a block now, ended ones not yet freed included.
    pub(super) fn len(&self) -> usize {
        self.lock().len()
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Entry>> {
        // Every change is one push, one removal or one flag: a panic
        // elsewhere leaves the table consistent.
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A handle to the calling thread that waits for it to end.
fn current_thread() -> Result<OwnedHandle, ImageError> {
    // SAFETY: no arguments.
    let thread = unsafe { GetCurrentThread() };
    duplicate(thread)
}

/// A handle of our own to `thread`, which waits for it to end.
pub(super) fn duplicate(
    thread: windows_sys::Win32::Foundation::HANDLE,
) -> Result<OwnedHandle, ImageError> {
    let mut handle = std::ptr::null_mut();
    // SAFETY: no arguments.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: this process's pseudo handle, a thread handle of the caller's,
    // and a writable out value.
    let ok = unsafe {
        DuplicateHandle(
            process,
            thread,
            process,
            &raw mut handle,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if ok == 0 {
        return Err(ImageError::last_os("DuplicateHandle"));
    }
    // SAFETY: a handle the system just made for us, owned by nobody else.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

/// Whether the thread behind `handle` has ended; never blocks.
fn has_ended(handle: &OwnedHandle) -> bool {
    // SAFETY: a thread handle the entry owns.
    unsafe { WaitForSingleObject(handle.as_raw_handle(), 0) == WAIT_OBJECT_0 }
}
