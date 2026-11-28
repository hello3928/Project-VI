//! What the console's COM-style APIs share: `HRESULT` values, GUIDs, the
//! method tables of objects we hand to the title, writing out-parameters,
//! and counting the objects that are alive.
//!
//! An object the title holds is a `#[repr(C)]` value whose first field is a
//! reference to a static method table, as COM lays it out. Objects with a
//! lifetime live in a `Box` whose ownership passes to the title and comes
//! back when the title's last `Release` drops it; each kind counts its live
//! objects ([`Census`]) so tests can check that nothing is left over.

use std::sync::atomic::{AtomicUsize, Ordering};

/// A COM result code.
#[expect(
    clippy::upper_case_acronyms,
    reason = "the platform's name, which the console APIs document"
)]
pub(crate) type HRESULT = i32;

/// The `HRESULT` with bit pattern `bits`.
pub(crate) const fn hresult(bits: u32) -> HRESULT {
    i32::from_ne_bytes(bits.to_ne_bytes())
}

/// Success.
pub(crate) const S_OK: HRESULT = 0;

/// Not implemented.
pub(crate) const E_NOTIMPL: HRESULT = hresult(0x8000_4001);
/// The object does not have the interface asked for.
pub(crate) const E_NOINTERFACE: HRESULT = hresult(0x8000_4002);
/// A required pointer is null.
pub(crate) const E_POINTER: HRESULT = hresult(0x8000_4003);
/// Unspecified failure.
pub(crate) const E_FAIL: HRESULT = hresult(0x8000_4005);
/// The operation has not completed.
pub(crate) const E_PENDING: HRESULT = hresult(0x8000_000A);
/// Out of memory.
pub(crate) const E_OUTOFMEMORY: HRESULT = hresult(0x8007_000E);
/// An argument is invalid.
pub(crate) const E_INVALIDARG: HRESULT = hresult(0x8007_0057);
/// The operation was aborted (canceled).
pub(crate) const E_ABORT: HRESULT = hresult(0x8000_4004);
/// A method was called at a time it may not be.
pub(crate) const E_ILLEGAL_METHOD_CALL: HRESULT = hresult(0x8000_000E);
/// The buffer is too small.
pub(crate) const E_NOT_SUFFICIENT_BUFFER: HRESULT = hresult(0x8007_007A);

/// `HRESULT_FROM_WIN32(code)`.
pub(crate) const fn from_win32(code: u32) -> HRESULT {
    if code == 0 {
        S_OK
    } else {
        hresult(0x8007_0000 | (code & 0xffff))
    }
}

/// A COM interface identifier.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Guid {
    /// The first group.
    pub data1: u32,
    /// The second group.
    pub data2: u16,
    /// The third group.
    pub data3: u16,
    /// The last eight bytes.
    pub data4: [u8; 8],
}

impl std::fmt::Display for Guid {
    /// The registry form, `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let d = self.data4;
        write!(
            f,
            "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            self.data1, self.data2, self.data3, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
        )
    }
}

/// `IUnknown`'s identifier.
pub(crate) const IID_IUNKNOWN: Guid = Guid {
    data1: 0,
    data2: 0,
    data3: 0,
    data4: [0xc0, 0, 0, 0, 0, 0, 0, 0x46],
};

/// A static table of method addresses, in slot order.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct Methods<const N: usize>(pub [*const (); N]);

// SAFETY: the table holds addresses of our functions only; it is never
// written and calling them is equally sound from any thread.
unsafe impl<const N: usize> Sync for Methods<N> {}

/// Writes `value` to the title's out-parameter `out`; false if `out` is
/// null.
///
/// # Safety
///
/// `out` is null or valid for a write of `T` (alignment not required).
pub(crate) unsafe fn write_out<T>(out: *mut T, value: T) -> bool {
    if out.is_null() {
        return false;
    }
    // SAFETY: the caller's promise; unaligned writes are allowed.
    unsafe { out.write_unaligned(value) };
    true
}

/// Reads the title's `value`; `None` if the pointer is null.
///
/// # Safety
///
/// `value` is null or valid for a read of `T` (alignment not required).
pub(crate) unsafe fn read_in<T: Copy>(value: *const T) -> Option<T> {
    if value.is_null() {
        return None;
    }
    // SAFETY: the caller's promise.
    Some(unsafe { value.read_unaligned() })
}

/// Counts the live objects of one kind.
#[derive(Debug)]
pub(crate) struct Census(AtomicUsize);

impl Census {
    /// No objects.
    pub(crate) const fn new() -> Self {
        Self(AtomicUsize::new(0))
    }

    /// One more.
    pub(crate) fn born(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    /// One fewer.
    pub(crate) fn died(&self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }

    /// How many are alive.
    pub(crate) fn alive(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

/// A `bool` for the title, as the console's C++ ABI passes it (one byte).
pub(crate) type CBool = u8;

/// The C++ `true`.
pub(crate) const C_TRUE: CBool = 1;
/// The C++ `false`.
pub(crate) const C_FALSE: CBool = 0;

/// The `CBool` for `value`.
pub(crate) const fn c_bool(value: bool) -> CBool {
    if value { C_TRUE } else { C_FALSE }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hresults_have_the_platform_bit_patterns() {
        assert_eq!(E_INVALIDARG.cast_unsigned(), 0x8007_0057);
        assert_eq!(from_win32(38).cast_unsigned(), 0x8007_0026);
        assert_eq!(from_win32(0), S_OK);
    }

    #[test]
    fn a_guid_shows_in_its_registry_form() {
        assert_eq!(
            IID_IUNKNOWN.to_string(),
            "00000000-0000-0000-c000-000000000046"
        );
    }

    #[test]
    fn null_out_parameters_are_not_written() {
        // SAFETY: null is allowed.
        assert!(!unsafe { write_out(std::ptr::null_mut::<u32>(), 1) });
        let mut value = 0_u32;
        // SAFETY: a local.
        assert!(unsafe { write_out(&raw mut value, 7) });
        assert_eq!(value, 7);
        // SAFETY: a local and null.
        assert_eq!(unsafe { read_in(&raw const value) }, Some(7));
        // SAFETY: null is allowed.
        assert_eq!(unsafe { read_in(std::ptr::null::<u32>()) }, None);
    }

    #[test]
    fn a_census_counts_births_and_deaths() {
        let census = Census::new();
        census.born();
        census.born();
        census.died();
        assert_eq!(census.alive(), 1);
    }
}
