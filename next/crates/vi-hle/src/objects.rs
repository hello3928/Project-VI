//! The host objects behind title handles.
//!
//! Every title handle names one [`KernelObject`]: a kind and the host
//! object that implements it, owned (RAII), so dropping the last reference
//! closes the host handle. A kind enters the table only when every call
//! that takes such a handle is ours, because a title handle means nothing
//! to the host: events, semaphores, mutexes, threads, files and find
//! handles. Other objects (I/O completion ports, waitable timers, file
//! mappings, the pseudo handles of the current process and thread) stay
//! host handles, which pass through every call of ours unchanged.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::Storage::FileSystem::FindClose;

/// What a title handle names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectKind {
    /// `CreateEvent*`.
    Event,
    /// `CreateSemaphore*`.
    Semaphore,
    /// `CreateMutex*`.
    Mutex,
    /// `CreateThread`.
    Thread,
    /// `CreateFile*`.
    File,
    /// `FindFirstFile*`: closed with `FindClose`, not `CloseHandle`.
    Find,
}

impl ObjectKind {
    const fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// A set of object kinds a call takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kinds(u8);

impl Kinds {
    /// Objects a wait takes.
    pub const WAITABLE: Self = Self::of(&[
        ObjectKind::Event,
        ObjectKind::Semaphore,
        ObjectKind::Mutex,
        ObjectKind::Thread,
        ObjectKind::File,
    ]);
    /// Objects `CloseHandle` closes: all but find handles.
    pub const CLOSABLE: Self = Self::WAITABLE;

    /// The set of `kinds`.
    #[must_use]
    pub const fn of(kinds: &[ObjectKind]) -> Self {
        let mut bits = 0;
        let mut at = 0;
        while at < kinds.len() {
            bits |= kinds[at].bit();
            at += 1;
        }
        Self(bits)
    }

    /// The set of one kind.
    #[must_use]
    pub const fn one(kind: ObjectKind) -> Self {
        Self(kind.bit())
    }

    /// Whether `kind` is in the set.
    #[must_use]
    pub const fn contains(self, kind: ObjectKind) -> bool {
        self.0 & kind.bit() != 0
    }
}

/// The host side of a title handle.
#[derive(Debug)]
enum HostObject {
    /// A kernel handle, closed with `CloseHandle`.
    Handle(OwnedHandle),
    /// A find handle, closed with `FindClose`.
    Find(FindHandle),
}

/// A host object a title handle names.
#[derive(Debug)]
pub struct KernelObject {
    kind: ObjectKind,
    host: HostObject,
}

impl KernelObject {
    /// Takes ownership of the host kernel handle `raw`.
    ///
    /// # Safety
    ///
    /// `raw` is a valid, open kernel handle that nothing else closes, and
    /// `kind` is not [`ObjectKind::Find`].
    pub(crate) unsafe fn adopt(kind: ObjectKind, raw: HANDLE) -> Self {
        debug_assert!(
            kind != ObjectKind::Find,
            "find handles are adopted by adopt_find"
        );
        // SAFETY: the caller hands over a valid handle it owns.
        let owned = unsafe { OwnedHandle::from_raw_handle(raw) };
        Self {
            kind,
            host: HostObject::Handle(owned),
        }
    }

    /// Takes ownership of the host find handle `raw`.
    ///
    /// # Safety
    ///
    /// `raw` is an open find handle from `FindFirstFile*` that nothing else
    /// closes.
    pub(crate) unsafe fn adopt_find(raw: HANDLE) -> Self {
        Self {
            kind: ObjectKind::Find,
            host: HostObject::Find(FindHandle(raw)),
        }
    }

    /// What it is.
    #[must_use]
    pub const fn kind(&self) -> ObjectKind {
        self.kind
    }

    /// The host handle, valid while `self` lives.
    pub(crate) fn raw(&self) -> HANDLE {
        match &self.host {
            HostObject::Handle(owned) => owned.as_raw_handle(),
            HostObject::Find(find) => find.0,
        }
    }
}

/// An owned host find handle.
#[derive(Debug)]
struct FindHandle(HANDLE);

// SAFETY: a find handle is not tied to the thread that opened it; the host
// serialises calls on it.
unsafe impl Send for FindHandle {}
// SAFETY: as above; shared references only read the value.
unsafe impl Sync for FindHandle {}

impl Drop for FindHandle {
    fn drop(&mut self) {
        // SAFETY: an open find handle we own, closed once.
        let closed = unsafe { FindClose(self.0) };
        debug_assert!(closed != 0, "an owned find handle closes");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kind_sets_hold_what_they_list() {
        assert!(Kinds::WAITABLE.contains(ObjectKind::Thread));
        assert!(!Kinds::WAITABLE.contains(ObjectKind::Find));
        assert!(Kinds::one(ObjectKind::Find).contains(ObjectKind::Find));
        assert!(!Kinds::one(ObjectKind::Event).contains(ObjectKind::Mutex));
    }
}
