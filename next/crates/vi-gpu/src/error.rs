//! The one error type of this crate. Every failure says which call or
//! check failed and with what value, so a log line is enough to act on.

use crate::descriptor::DecodeError;

/// What went wrong on the host GPU or in our bookkeeping of it.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum GpuError {
    /// A D3D12 or DXGI call failed with this HRESULT.
    #[error("{call} failed: HRESULT {hresult:#010x}")]
    Call {
        /// The failing call.
        call: &'static str,
        /// The HRESULT, as its unsigned bit pattern.
        hresult: u32,
    },
    /// A Win32 call failed with this `GetLastError` code.
    #[error("{call} failed: Win32 error {code}")]
    Os {
        /// The failing call.
        call: &'static str,
        /// Its `GetLastError` value.
        code: u32,
    },
    /// No adapter makes a feature level `12_0` device, WARP included.
    #[error("no adapter makes a D3D12 feature level 12_0 device")]
    NoDevice,
    /// A pool, table or queue is at its ceiling and nothing in it can be
    /// reused yet.
    #[error("{what} is full at its ceiling of {ceiling}")]
    Full {
        /// Which pool.
        what: &'static str,
        /// Its ceiling.
        ceiling: u64,
    },
    /// An index or size is outside what it must lie in.
    #[error("{what} {value} is outside 0..{bound}")]
    OutOfRange {
        /// Which value.
        what: &'static str,
        /// Its value.
        value: u64,
        /// The first value past the accepted range.
        bound: u64,
    },
    /// A bounded wait for the GPU ran out.
    #[error("the GPU did not reach fence value {value} within {ms} ms")]
    Timeout {
        /// The value waited for.
        value: u64,
        /// How long was waited.
        ms: u64,
    },
    /// The device was removed (a hang, a fault, or a driver reset).
    #[error("the D3D12 device was removed: HRESULT {reason:#010x}")]
    DeviceRemoved {
        /// `GetDeviceRemovedReason`, as its unsigned bit pattern.
        reason: u32,
    },
    /// The host cannot do what is asked: a format or shape it has no view
    /// for.
    #[error("the host has no {what} ({value})")]
    Unsupported {
        /// What it has none of.
        what: &'static str,
        /// The value asked for (a format number, a stride).
        value: u64,
    },
    /// A console descriptor's words do not describe a view or sampler.
    #[error("console descriptor: {0}")]
    Descriptor(#[from] DecodeError),
    /// Title memory refused what was asked of it (a view of a section, or
    /// where a range lies).
    #[error("title memory: {0}")]
    Memory(#[from] vi_memory::MemoryError),
    /// A thread of ours could not be started.
    #[error("starting the {what} thread failed")]
    Thread {
        /// Which thread.
        what: &'static str,
    },
}

impl GpuError {
    /// The error for a failed D3D12 or DXGI `call`.
    #[must_use]
    pub fn call(call: &'static str, error: &windows::core::Error) -> Self {
        Self::Call {
            call,
            hresult: hresult_bits(error.code()),
        }
    }

    /// The error for a failed Win32 `call`, from the thread's last error.
    #[must_use]
    pub(crate) fn last_os(call: &'static str) -> Self {
        // SAFETY: reads the calling thread's last error; no preconditions.
        let code = unsafe { windows_sys::Win32::Foundation::GetLastError() };
        Self::Os { call, code }
    }
}

/// An HRESULT's unsigned bit pattern, as error messages print it.
#[must_use]
pub(crate) fn hresult_bits(code: windows::core::HRESULT) -> u32 {
    u32::from_ne_bytes(code.0.to_ne_bytes())
}

/// The result type of this crate.
pub type Result<T> = core::result::Result<T, GpuError>;
