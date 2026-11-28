//! Why a call failed, and the Win32 error the title sees for it.

use windows_sys::Win32::Foundation::{
    ERROR_ACCESS_DENIED, ERROR_FILENAME_EXCED_RANGE, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_NO_SYSTEM_RESOURCES, ERROR_SHUTDOWN_IN_PROGRESS,
};

use crate::handles::HandleError;
use crate::objects::ObjectKind;

/// Why a call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HleError {
    /// A title handle is stale, out of range, or the table is full.
    #[error(transparent)]
    Handle(#[from] HandleError),
    /// The handle is open but names an object this call does not take.
    #[error("the handle is a {found:?}, which this call does not take")]
    WrongKind {
        /// What the handle names.
        found: ObjectKind,
    },
    /// An argument is out of the API's range.
    #[error("an argument is out of range")]
    InvalidParameter,
    /// A write to a read-only virtual drive.
    #[error("the drive is read-only")]
    ReadOnly,
    /// A path is longer than Windows accepts.
    #[error("the path is too long")]
    PathTooLong,
    /// The host call failed with this Win32 error.
    #[error("the host call failed with Win32 error {0}")]
    Host(u32),
    /// The runtime is shutting down; waits end.
    #[error("the runtime is shutting down")]
    ShuttingDown,
}

impl HleError {
    /// The Win32 error code the title gets as its last error.
    #[must_use]
    pub const fn win32(self) -> u32 {
        match self {
            Self::Handle(HandleError::Full) => ERROR_NO_SYSTEM_RESOURCES,
            Self::Handle(HandleError::Stale | HandleError::OutOfRange) | Self::WrongKind { .. } => {
                ERROR_INVALID_HANDLE
            }
            Self::InvalidParameter => ERROR_INVALID_PARAMETER,
            Self::ReadOnly => ERROR_ACCESS_DENIED,
            Self::PathTooLong => ERROR_FILENAME_EXCED_RANGE,
            Self::Host(code) => code,
            Self::ShuttingDown => ERROR_SHUTDOWN_IN_PROGRESS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_error_has_the_win32_code_titles_test_for() {
        assert_eq!(
            HleError::from(HandleError::Stale).win32(),
            ERROR_INVALID_HANDLE
        );
        assert_eq!(
            HleError::from(HandleError::Full).win32(),
            ERROR_NO_SYSTEM_RESOURCES
        );
        let wrong = HleError::WrongKind {
            found: ObjectKind::Event,
        };
        assert_eq!(wrong.win32(), ERROR_INVALID_HANDLE);
        assert_eq!(HleError::ReadOnly.win32(), ERROR_ACCESS_DENIED);
        assert_eq!(HleError::Host(1234).win32(), 1234);
    }
}
