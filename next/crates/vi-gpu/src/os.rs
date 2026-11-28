//! The Win32 calls this crate makes outside D3D12, one small function
//! each: an event that a fence sets, and a bounded wait for it.

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use crate::error::{GpuError, Result};

/// `WaitForSingleObject`'s timeout result.
const WAIT_TIMEOUT: u32 = 0x102;

/// An auto-reset event this crate owns; dropping it closes the handle.
#[derive(Debug)]
pub(crate) struct Event(HANDLE);

// SAFETY: an event handle may be waited on, set and closed from any
// thread; the struct holds nothing else.
unsafe impl Send for Event {}
// SAFETY: as above; no method mutates the struct.
unsafe impl Sync for Event {}

impl Event {
    /// A new unnamed, unset, auto-reset event.
    pub(crate) fn new() -> Result<Self> {
        // SAFETY: an unnamed event with default security; null pointers
        // are what the call takes for both.
        let handle = unsafe { CreateEventW(core::ptr::null(), 0, 0, core::ptr::null()) };
        if handle.is_null() {
            return Err(GpuError::last_os("CreateEventW"));
        }
        Ok(Self(handle))
    }

    /// The handle, for D3D12 to set; it stays owned here.
    pub(crate) fn handle(&self) -> windows::Win32::Foundation::HANDLE {
        windows::Win32::Foundation::HANDLE(self.0)
    }

    /// Waits up to `ms` milliseconds: true when set, false on timeout.
    pub(crate) fn wait(&self, ms: u32) -> Result<bool> {
        // SAFETY: the handle is a live event this value owns.
        match unsafe { WaitForSingleObject(self.0, ms) } {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            _ => Err(GpuError::last_os("WaitForSingleObject")),
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the handle is ours and is given up here.
        if unsafe { CloseHandle(self.0) } == 0 {
            tracing::warn!(error = %GpuError::last_os("CloseHandle"), "closing an event failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unset_event_times_out() {
        let event = Event::new().unwrap();
        assert!(!event.wait(1).unwrap());
    }
}
