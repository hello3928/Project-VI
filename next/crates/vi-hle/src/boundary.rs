//! The edge between title code and ours.
//!
//! Every function in the export table is called by title code through its
//! import table, with the platform's calling convention and no Rust frames
//! above it. Nothing may unwind into those frames: each function runs its
//! body through [`guard`], which turns a panic into the function's failure
//! value and `ERROR_INTERNAL_ERROR` as the thread's last error, and logs it
//! (rate-limited). Panics are bugs; the guard keeps one from taking the
//! title down with an unwind it cannot handle.
//!
//! The Win32 conventions the exports share live here too: `BOOL` values,
//! the thread's last error, and reading NUL-terminated strings the title
//! passes, bounded so a missing terminator is an error, not a scan of the
//! whole address space.
//!
//! With `PVI_FRAME_TIMING` set (`vi_core::timing`), the guard also times
//! every export by name into [`EXPORT_TIMES`], which the runner reports.

use std::panic::{AssertUnwindSafe, catch_unwind};

use vi_core::RateLimited;
use vi_core::timing::{CallKey, Calls};
use windows_sys::Win32::Foundation::{ERROR_INTERNAL_ERROR, GetLastError, SetLastError};
use windows_sys::core::BOOL;

/// The Win32 `TRUE`.
pub(crate) const TRUE: BOOL = 1;
/// The Win32 `FALSE`.
pub(crate) const FALSE: BOOL = 0;

/// A panic in an export, counted and logged at most once per second.
static PANICKED: RateLimited =
    RateLimited::new("an export panicked; the title got its failure value");

/// Slots of [`EXPORT_TIMES`]: more than the exports that run through the
/// guard.
pub const EXPORT_SLOTS: usize = 1_024;

/// Every guarded export's calls and time, by name, while timing is on.
pub static EXPORT_TIMES: Calls<EXPORT_SLOTS> = Calls::new();

/// Runs an export's `body`; a panic becomes `failure` with
/// `ERROR_INTERNAL_ERROR` as the last error, and never unwinds into the
/// caller. Timed as `name` while timing is on.
pub(crate) fn guard<R>(name: &'static str, failure: R, body: impl FnOnce() -> R) -> R {
    EXPORT_TIMES.time(CallKey { name, line: 0 }, || {
        catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|_| {
            if let Some(count) = PANICKED.tick() {
                tracing::error!(export = name, count, "{}", PANICKED.message());
            }
            set_last_error(ERROR_INTERNAL_ERROR);
            failure
        })
    })
}

/// Sets the calling thread's last error.
pub(crate) fn set_last_error(code: u32) {
    // SAFETY: `SetLastError` writes a thread-local value; any code is valid.
    unsafe { SetLastError(code) }
}

/// The calling thread's last error.
pub(crate) fn last_error() -> u32 {
    // SAFETY: `GetLastError` reads a thread-local value.
    unsafe { GetLastError() }
}

/// Fails with `code` as the last error: returns `failure`.
pub(crate) fn fail<R>(code: u32, failure: R) -> R {
    set_last_error(code);
    failure
}

/// A Win32 `BOOL` for a Rust `bool`.
pub(crate) const fn win32_bool(value: bool) -> BOOL {
    if value { TRUE } else { FALSE }
}

/// The longest string the title may pass, in code units, without its
/// terminator: the longest path Windows accepts.
pub(crate) const MAX_TITLE_STRING: usize = 32_767;

/// A string from the title is longer than [`MAX_TITLE_STRING`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a title string has no terminator within {MAX_TITLE_STRING} code units")]
pub(crate) struct Unterminated;

/// A string pointer from the title, null or NUL-terminated: the promise is
/// made once, when it is wrapped, and reading it is safe afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TitleStr<T>(*const T);

impl TitleStr<u16> {
    /// Wraps a wide string pointer.
    ///
    /// # Safety
    ///
    /// `text` is null, or readable up to its terminator as [`title_wide`]
    /// requires, for as long as the wrapper is used.
    pub(crate) const unsafe fn wide(text: *const u16) -> Self {
        Self(text)
    }

    /// The string without its terminator; `None` for null.
    pub(crate) fn read(&self) -> Result<Option<&[u16]>, Unterminated> {
        if self.0.is_null() {
            return Ok(None);
        }
        // SAFETY: promised when wrapped.
        unsafe { title_wide(self.0) }.map(Some)
    }
}

impl TitleStr<u8> {
    /// Wraps a narrow string pointer.
    ///
    /// # Safety
    ///
    /// As [`TitleStr::wide`], for bytes.
    pub(crate) const unsafe fn narrow(text: *const u8) -> Self {
        Self(text)
    }

    /// The string without its terminator; `None` for null.
    pub(crate) fn read(&self) -> Result<Option<&[u8]>, Unterminated> {
        if self.0.is_null() {
            return Ok(None);
        }
        // SAFETY: promised when wrapped.
        unsafe { title_narrow(self.0) }.map(Some)
    }
}

impl<T> TitleStr<T> {
    /// The title's pointer, for the host.
    pub(crate) const fn ptr(self) -> *const T {
        self.0
    }
}

/// The title's NUL-terminated wide string, without its terminator.
///
/// # Safety
///
/// `text` is non-null and readable up to its terminator or
/// [`MAX_TITLE_STRING`] + 1 units, whichever comes first, and the memory
/// does not change while the slice lives.
pub(crate) unsafe fn title_wide<'a>(text: *const u16) -> Result<&'a [u16], Unterminated> {
    debug_assert!(!text.is_null(), "callers check for null");
    let mut len = 0;
    while len <= MAX_TITLE_STRING {
        // SAFETY: within the readable range the caller guarantees.
        if unsafe { text.wrapping_add(len).read() } == 0 {
            // SAFETY: `len` units before the terminator are readable.
            return Ok(unsafe { std::slice::from_raw_parts(text, len) });
        }
        len += 1;
    }
    Err(Unterminated)
}

/// The title's NUL-terminated narrow string, without its terminator.
///
/// # Safety
///
/// As [`title_wide`], for bytes.
pub(crate) unsafe fn title_narrow<'a>(text: *const u8) -> Result<&'a [u8], Unterminated> {
    debug_assert!(!text.is_null(), "callers check for null");
    let mut len = 0;
    while len <= MAX_TITLE_STRING {
        // SAFETY: within the readable range the caller guarantees.
        if unsafe { text.wrapping_add(len).read() } == 0 {
            // SAFETY: `len` bytes before the terminator are readable.
            return Ok(unsafe { std::slice::from_raw_parts(text, len) });
        }
        len += 1;
    }
    Err(Unterminated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panicking_body_returns_the_failure_value_and_sets_the_last_error() {
        set_last_error(0);
        let value = guard("Test", 7_u32, || panic!("deliberate"));
        assert_eq!(value, 7);
        assert_eq!(last_error(), ERROR_INTERNAL_ERROR);
    }

    #[test]
    fn a_body_that_returns_passes_its_value_through() {
        assert_eq!(guard("Test", 0_u32, || 42), 42);
    }

    #[test]
    fn title_strings_stop_at_their_terminator() {
        let wide: Vec<u16> = "abc\0def".encode_utf16().collect();
        // SAFETY: a terminated buffer of our own.
        let text = unsafe { title_wide(wide.as_ptr()) };
        assert_eq!(text, Ok(&wide[..3]));
        // SAFETY: a terminated buffer of our own.
        let text = unsafe { title_narrow(c"xy".as_ptr().cast()) };
        assert_eq!(text, Ok(&b"xy"[..]));
    }

    #[test]
    fn a_title_string_without_a_terminator_in_range_is_an_error() {
        let long = vec![u16::from(b'a'); MAX_TITLE_STRING + 1];
        // SAFETY: the scan stops at the buffer's end.
        assert_eq!(unsafe { title_wide(long.as_ptr()) }, Err(Unterminated));
        let mut fits = vec![u16::from(b'a'); MAX_TITLE_STRING + 1];
        fits[MAX_TITLE_STRING] = 0;
        // SAFETY: terminated at the last unit the scan reads.
        let text = unsafe { title_wide(fits.as_ptr()) };
        assert_eq!(text.map(<[u16]>::len), Ok(MAX_TITLE_STRING));
    }
}
