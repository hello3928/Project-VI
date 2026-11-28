//! The crate's error types: [`PeError`] for a file that does not parse,
//! [`ImageError`] for everything that happens once an image is mapped.
//!
//! Parse errors carry only static descriptions and numbers, so making one
//! never allocates and never copies title data.

/// A PE32+ file that cannot be used: malformed, truncated or unsupported.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PeError {
    /// A structure runs past the end of the bytes it must be read from.
    #[error("{what} is truncated")]
    Truncated {
        /// The structure.
        what: &'static str,
    },
    /// An RVA (with its length) lies outside the image or its file data.
    #[error("{what} at RVA {rva:#x} lies outside the image's file data")]
    OutOfBounds {
        /// The structure the RVA points at.
        what: &'static str,
        /// The offending RVA.
        rva: u32,
    },
    /// A field holds a value the format does not allow.
    #[error("{what} is malformed")]
    Malformed {
        /// The field or structure.
        what: &'static str,
    },
    /// A table walk reached its maximum before its terminator.
    #[error("{what}: more than {max}")]
    TooMany {
        /// The table.
        what: &'static str,
        /// The named maximum that was reached.
        max: usize,
    },
    /// A valid PE file of a kind this crate does not load.
    #[error("unsupported image: {what}")]
    Unsupported {
        /// What is unsupported.
        what: &'static str,
    },
}

/// A failure while mapping, binding or running an image's platform parts.
#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    /// The file does not parse.
    #[error(transparent)]
    Pe(#[from] PeError),
    /// A system call failed.
    #[error("{call} failed with error {code}")]
    Os {
        /// The system call.
        call: &'static str,
        /// `GetLastError` after it.
        code: u32,
    },
    /// The image must load at its preferred base, and that range is taken.
    #[error("preferred base {base:#x} is taken and the image cannot be relocated")]
    PreferredBaseTaken {
        /// The preferred base.
        base: u64,
    },
    /// A base relocation of a kind other than `DIR64` or `ABSOLUTE`.
    #[error("base relocation of type {kind} at RVA {rva:#x} is not supported")]
    UnsupportedRelocation {
        /// Where it applies.
        rva: u32,
        /// Its type (the top 4 bits of the entry).
        kind: u8,
    },
    /// No free memory within `rel32` reach of the image for generated code.
    #[error("no free memory within reach of the image for generated code")]
    NoRoomNearImage,
    /// A fixed-capacity table is full.
    #[error("{what}: more than {max}")]
    TooMany {
        /// The table.
        what: &'static str,
        /// Its capacity.
        max: usize,
    },
    /// `bind_imports` was called on an image that is already bound.
    #[error("imports of this image are already bound")]
    AlreadyBound,
    /// A resolver returned address 0 for an import.
    #[error("the resolver returned a null address for import {index} of {dll}")]
    NullImport {
        /// The DLL the import names.
        dll: String,
        /// Index of the import in the binding order.
        index: usize,
    },
    /// The calling thread already has this image's static TLS.
    #[error("this thread is already attached to the image's static TLS")]
    AlreadyAttached,
    /// Another crash reporter is installed in this process.
    #[error("a crash reporter is already installed")]
    CrashReporterActive,
    /// Opening or writing the crash log failed.
    #[error("crash log: {0}")]
    Io(#[from] std::io::Error),
}

impl ImageError {
    /// An [`ImageError::Os`] for `call`, with the calling thread's last error.
    #[must_use]
    pub(crate) fn last_os(call: &'static str) -> Self {
        let code = std::io::Error::last_os_error()
            .raw_os_error()
            .and_then(|code| u32::try_from(code).ok())
            .unwrap_or(0);
        Self::Os { call, code }
    }
}
