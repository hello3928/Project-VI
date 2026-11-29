//! The Win32 calls this crate makes outside D3D12, one small function
//! each: an event that a fence sets, a bounded wait for it, the extent
//! of the mapping an address lies in, and, for logs, what the allocation
//! there is made of.

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
};
use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use crate::error::{GpuError, Result};

/// The most regions one mapping is walked through.
const MAX_REGIONS: usize = 64;

/// What `VirtualQuery` says about the region at `at`, or `None`.
fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: a plain-old-data structure of pointers and integers, for
    // which all zeroes is a valid value.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
    let address: *const core::ffi::c_void = core::ptr::with_exposed_provenance(at);
    // SAFETY: queries any address of this process into `info`, of the size
    // given; an address outside the user range fails and returns 0.
    let written = unsafe { VirtualQuery(address, &raw mut info, size_of_val(&info)) };
    (written != 0).then_some(info)
}

/// What the allocation holding `at` is made of, for logs: its base, its
/// type (`MEM_MAPPED`, `MEM_PRIVATE` or `MEM_IMAGE`), and its committed
/// and other bytes and regions, as far as [`MAX_REGIONS`] go.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Allocation {
    /// Its first byte's address.
    pub(crate) base: usize,
    /// Its type.
    pub(crate) kind: u32,
    /// Its committed bytes.
    pub(crate) committed: usize,
    /// Its reserved bytes.
    pub(crate) other: usize,
    /// Its regions walked.
    pub(crate) regions: usize,
}

/// The allocation that holds `at`, as [`Allocation`] says; `None` for
/// free memory.
pub(crate) fn allocation_of(at: usize) -> Option<Allocation> {
    let first = query(at)?;
    let base = first.AllocationBase.expose_provenance();
    if base == 0 {
        return None;
    }
    let mut found = Allocation {
        base,
        kind: first.Type,
        ..Allocation::default()
    };
    let mut next = base;
    for _ in 0..MAX_REGIONS {
        let Some(region) = query(next).filter(|r| r.AllocationBase.expose_provenance() == base)
        else {
            break;
        };
        if region.State == MEM_COMMIT {
            found.committed += region.RegionSize;
        } else {
            found.other += region.RegionSize;
        }
        found.regions += 1;
        next = next.saturating_add(region.RegionSize);
    }
    Some(found)
}

/// The mapping (a view of a section, or one private allocation) that
/// holds `at`: its first byte's address and its length, when all of it is
/// committed; `None` otherwise.
pub(crate) fn mapping_of(at: usize) -> Option<(usize, usize)> {
    let first = query(at)?;
    let base = first.AllocationBase.expose_provenance();
    if base == 0 || !(first.Type == MEM_MAPPED || first.Type == MEM_PRIVATE) {
        return None;
    }
    let mut len = 0usize;
    for _ in 0..MAX_REGIONS {
        let next = query(base.checked_add(len)?);
        let Some(region) = next.filter(|r| r.AllocationBase.expose_provenance() == base) else {
            // The mapping ends here.
            return (len > 0 && at < base + len).then_some((base, len));
        };
        if region.State != MEM_COMMIT {
            return None;
        }
        len = len.checked_add(region.RegionSize)?;
    }
    // More regions than are walked: not a mapping this crate opens.
    None
}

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
