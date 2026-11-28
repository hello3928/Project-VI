//! The one error type of this crate. Every failure says which call or
//! check failed and with what value, so a log line is enough to act on.

use crate::units::TitleAddress;

/// What went wrong in title memory or its GPU heaps.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum MemoryError {
    /// A Win32 call failed with this `GetLastError` code.
    #[error("{call} failed: Win32 error {code}")]
    Os {
        /// The failing call.
        call: &'static str,
        /// Its `GetLastError` value.
        code: u32,
    },
    /// A D3D12 or DXGI call failed with this HRESULT.
    #[error("{call} failed: HRESULT {hresult:#010x}")]
    Gpu {
        /// The failing call.
        call: &'static str,
        /// The HRESULT, as its unsigned bit pattern.
        hresult: u32,
    },
    /// A size, address or offset is not a multiple of the 64 KiB page.
    #[error("{what} {value:#x} is not a multiple of 64 KiB")]
    Unaligned {
        /// Which argument.
        what: &'static str,
        /// Its value.
        value: u64,
    },
    /// A size is zero or above its ceiling.
    #[error("{what} {value:#x} is outside 1..={ceiling:#x}")]
    BadSize {
        /// Which size.
        what: &'static str,
        /// Its value.
        value: u64,
        /// The largest accepted.
        ceiling: u64,
    },
    /// A range lies (partly) outside the space, section or buffer it names.
    #[error("range {start:#x}+{len:#x} is outside {what}")]
    OutOfRange {
        /// What the range must lie in.
        what: &'static str,
        /// Its start.
        start: u64,
        /// Its length.
        len: u64,
    },
    /// A view was asked for where the space is not one placeholder.
    #[error("{at} is not inside one placeholder")]
    NotPlaceholder {
        /// Where the view was asked for.
        at: TitleAddress,
    },
    /// No view starts at this address.
    #[error("no view starts at {at}")]
    NoView {
        /// The address given.
        at: TitleAddress,
    },
    /// Some byte of a range is not mapped to a section.
    #[error("{at} is not mapped")]
    NotMapped {
        /// The first unmapped address.
        at: TitleAddress,
    },
    /// Console memory holds as many views as it may.
    #[error("console memory holds {ceiling} views already")]
    ViewsFull {
        /// [`crate::console::Limits::views`].
        ceiling: usize,
    },
    /// Every section identifier has been used.
    #[error("section identifiers are exhausted")]
    SectionIdsExhausted,
    /// Fewer physical pages are left under the ceiling than were asked for.
    #[error("{asked} physical pages asked for, {free} left under the ceiling")]
    PagesExhausted {
        /// Pages asked for.
        asked: u64,
        /// Pages left.
        free: u64,
    },
    /// A physical page number that names no allocated page.
    #[error("physical page {page:#x} is not allocated")]
    UnknownPage {
        /// The number given.
        page: u64,
    },
    /// The section table of console memory is at its ceiling.
    #[error("console memory holds {ceiling} sections already")]
    SectionsFull {
        /// [`crate::console::MAX_SECTIONS`].
        ceiling: usize,
    },
    /// The reservation table of an arena is at its ceiling.
    #[error("an arena holds {ceiling} reservations already")]
    ReservationsFull {
        /// [`crate::console::MAX_RESERVATIONS`].
        ceiling: usize,
    },
    /// No free range of an arena is large enough.
    #[error("no free range of {len:#x} bytes aligned to {alignment:#x}")]
    NoRoom {
        /// The length asked for.
        len: u64,
        /// The alignment asked for.
        alignment: u64,
    },
    /// A range is not inside one reservation of console memory.
    #[error("{at}+{len:#x} is not inside one reservation")]
    NotReserved {
        /// Its start.
        at: TitleAddress,
        /// Its length.
        len: u64,
    },
    /// A reservation was asked for where another one is.
    #[error("{at}+{len:#x} overlaps a reservation")]
    Overlaps {
        /// Its start.
        at: TitleAddress,
        /// Its length.
        len: u64,
    },
    /// No adapter could create a D3D12 device at feature level `12_0`.
    #[error("no D3D12 device at feature level 12_0")]
    NoDevice,
    /// The GPU did not reach a fence value in time.
    #[error("the GPU did not finish within {ms} ms")]
    FenceTimeout {
        /// The time waited.
        ms: u32,
    },
    /// A GPU buffer was used in a way its kind does not allow.
    #[error("a {kind} buffer cannot be {use_}")]
    WrongBufferKind {
        /// The buffer's kind.
        kind: &'static str,
        /// What was attempted.
        use_: &'static str,
    },
    /// More timestamps were asked for than the query heap holds.
    #[error("timestamp {index} is past the query heap's {ceiling}")]
    TimestampsFull {
        /// The index asked for.
        index: u32,
        /// [`crate::gpu::MAX_TIMESTAMPS`].
        ceiling: u32,
    },
}

impl MemoryError {
    /// The error for `call` from the calling thread's last Win32 error.
    pub(crate) fn last_os(call: &'static str) -> Self {
        // SAFETY: reads the thread's last-error value; no preconditions.
        let code = unsafe { windows_sys::Win32::Foundation::GetLastError() };
        Self::Os { call, code }
    }

    /// The error for `call` from a `windows` crate error.
    pub(crate) fn gpu(call: &'static str, error: &windows::core::Error) -> Self {
        Self::Gpu {
            call,
            hresult: u32::from_ne_bytes(error.code().0.to_ne_bytes()),
        }
    }
}

/// This crate's result type.
pub type Result<T> = core::result::Result<T, MemoryError>;
