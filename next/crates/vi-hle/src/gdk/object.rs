//! The objects `QueryApiImpl` hands out: one static object per area
//! interface, laid out as COM lays an object out, and what their methods
//! share.
//!
//! **The console's contract.** A runtime area's object is a pointer whose
//! first word points at a method table: `QueryInterface`, `AddRef` and
//! `Release` in slots 0x00-0x10, then the area's methods from 0x18, each
//! taking the object first and then the public API's arguments. The title
//! queries, calls one method and releases.
//!
//! **What we do.** Each object is a static [`AreaObject`]: reference
//! counting does nothing and `QueryInterface` fails. Slots nobody has
//! needed yet run [`missing`], which logs the area and slot (rate-limited)
//! and returns `E_NOTIMPL`. The helpers write the title's out-parameters
//! and strings the way the runtime's getters do.
//!
//! **What is unknown.** The return type of a slot we have not implemented:
//! [`missing`] returns an `HRESULT`, wrong for a slot that returns a
//! `bool` or a value.

use std::sync::atomic::{AtomicU64, Ordering};

use vi_core::RateLimited;
use windows_sys::core::GUID;

use crate::com::{E_NOT_SUFFICIENT_BUFFER, E_NOTIMPL, HRESULT, Methods, S_OK, write_out};

/// A runtime area's object as title code calls it.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct AreaObject {
    /// The method table; first, as COM lays an object out.
    methods: *const *const (),
    /// Named in the log when a title calls a slot we lack.
    area: &'static str,
}

// SAFETY: the method table is static and holds function addresses only; the
// object is never written.
unsafe impl Sync for AreaObject {}

impl AreaObject {
    /// The object of `area` over `methods`.
    pub(crate) const fn new<const N: usize>(
        area: &'static str,
        methods: &'static Methods<N>,
    ) -> Self {
        Self {
            methods: methods.0.as_ptr(),
            area,
        }
    }

    /// The area's name, for logs.
    pub(crate) const fn area(&self) -> &'static str {
        self.area
    }

    /// The address the title receives.
    pub(crate) fn address(&'static self) -> *mut std::ffi::c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }
}

/// The `this` pointer every method receives.
pub(crate) type This = *const AreaObject;

/// A (provider, interface) pair a title may ask for, and our object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Interface {
    /// The provider GUID, as one number ([`key`]).
    pub provider: u128,
    /// The interface GUID, as one number.
    pub iid: u128,
    /// The object served for the pair.
    pub object: &'static AreaObject,
}

impl Interface {
    /// The pair `(provider, interface)`, served by `object`.
    pub(crate) const fn new(provider: u128, interface: u128, object: &'static AreaObject) -> Self {
        Self {
            provider,
            iid: interface,
            object,
        }
    }

    /// Whether this is the pair the title asked for.
    pub(crate) fn matches(&self, provider: &GUID, interface: &GUID) -> bool {
        self.provider == key(provider) && self.iid == key(interface)
    }
}

/// A GUID as one number, for comparison.
pub(crate) fn key(guid: &GUID) -> u128 {
    u128::from(guid.data1) << 96
        | u128::from(guid.data2) << 80
        | u128::from(guid.data3) << 64
        | u128::from(u64::from_be_bytes(guid.data4))
}

/// `AddRef` and `Release`: the objects are static.
pub(crate) extern "system" fn add_ref(_: This) -> u32 {
    1
}

/// A slot not implemented yet, called.
static MISSING: RateLimited = RateLimited::new("a GDK runtime method is not implemented");

/// A slot nobody has needed yet: logged with its area, `E_NOTIMPL`.
pub(crate) extern "system" fn missing<const SLOT: usize>(this: This) -> HRESULT {
    crate::boundary::guard("GDK runtime method", E_NOTIMPL, || {
        // SAFETY: title code calls methods on objects we handed out, which
        // are static.
        let area = unsafe { this.as_ref() }.map_or("?", AreaObject::area);
        if let Some(count) = MISSING.tick() {
            tracing::warn!(
                area,
                slot = format_args!("{:#x}", SLOT * 8),
                count,
                "{}",
                MISSING.message()
            );
        }
        E_NOTIMPL
    })
}

/// Writes `value` through the title's `out`: `S_OK`, or `E_INVALIDARG` for
/// a null pointer.
///
/// # Safety
///
/// `out` is null or valid for a write of `T`.
pub(crate) unsafe fn put<T>(out: *mut T, value: T) -> HRESULT {
    // SAFETY: the caller's promise.
    if unsafe { write_out(out, value) } {
        S_OK
    } else {
        crate::com::E_INVALIDARG
    }
}

/// Copies `text` and a NUL into the title's `size`-byte `buffer` and
/// writes the bytes used to `used` (if not null), as the runtime's string
/// getters do; `E_NOT_SUFFICIENT_BUFFER` if it does not fit.
///
/// # Safety
///
/// `buffer` is null or writable for `size` bytes; `used` is null or valid
/// for a write.
pub(crate) unsafe fn put_string(
    text: &[u8],
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    let len = text.len() + 1;
    if buffer.is_null() || size < len {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    // SAFETY: `len <= size` bytes, writable by the caller's promise.
    let out = unsafe { std::slice::from_raw_parts_mut(buffer, len) };
    out[..text.len()].copy_from_slice(text);
    out[text.len()] = 0;
    // SAFETY: the caller's promise.
    unsafe { write_out(used, len) };
    S_OK
}

/// A new registration token, for callbacks that are never called offline
/// (events nobody raises).
pub(crate) fn token() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Registers an event callback that never fires: a token, written out.
pub(crate) extern "system" fn register_never(
    _: This,
    _queue: usize,
    _context: usize,
    _callback: usize,
    out: *mut u64,
) -> HRESULT {
    crate::boundary::guard("GDK event registration", E_NOTIMPL, || {
        // SAFETY: the title passes room for its token.
        unsafe { put(out, token()) }
    })
}

/// Unregisters a callback registered with [`register_never`]: done.
pub(crate) extern "system" fn unregister_never(_: This, _token: u64, _wait: u8) -> u8 {
    1
}

/// The method of `object` in slot `offset` (bytes), as title code reads it.
///
/// # Safety
///
/// `F` is the slot's signature and the table has the slot.
#[cfg(test)]
pub(crate) unsafe fn method<F: Copy>(object: &AreaObject, offset: usize) -> F {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: the caller's promise: the slot exists.
    let at = object.methods.wrapping_add(offset / 8);
    // SAFETY: as above.
    let entry = unsafe { at.read() };
    // SAFETY: a code address of ours, typed as the caller vouches.
    unsafe { std::mem::transmute_copy::<*const (), F>(&entry) }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TABLE: Methods<4> = Methods([
        missing::<0> as *const (),
        add_ref as *const (),
        add_ref as *const (),
        missing::<3> as *const (),
    ]);
    static OBJECT: AreaObject = AreaObject::new("test", &TABLE);

    #[test]
    fn a_missing_slot_fails_with_not_implemented() {
        type Slot = extern "system" fn(This) -> HRESULT;
        type Ref = extern "system" fn(This) -> u32;
        // SAFETY: slot 0x18 has this signature.
        let call = unsafe { method::<Slot>(&OBJECT, 0x18) };
        assert_eq!(call(&raw const OBJECT), E_NOTIMPL);
        // SAFETY: slot 0x08 has this signature.
        let reference = unsafe { method::<Ref>(&OBJECT, 0x08) };
        assert_eq!(reference(&raw const OBJECT), 1);
    }

    #[test]
    fn interfaces_match_their_own_pair_only() {
        let pair = Interface::new(1, 2, &OBJECT);
        assert!(pair.matches(&GUID::from_u128(1), &GUID::from_u128(2)));
        assert!(!pair.matches(&GUID::from_u128(2), &GUID::from_u128(1)));
    }

    #[test]
    fn strings_are_terminated_and_refused_when_they_do_not_fit() {
        let (mut buffer, mut used) = ([0xFF_u8; 4], 0);
        // SAFETY: our buffer of 4 bytes and a local.
        let hr = unsafe { put_string(b"abc", 4, buffer.as_mut_ptr(), &raw mut used) };
        assert_eq!((hr, buffer, used), (S_OK, *b"abc\0", 4));
        // SAFETY: as above.
        let hr = unsafe { put_string(b"abcd", 4, buffer.as_mut_ptr(), &raw mut used) };
        assert_eq!(hr, E_NOT_SUFFICIENT_BUFFER);
        assert_ne!(token(), token());
    }
}
