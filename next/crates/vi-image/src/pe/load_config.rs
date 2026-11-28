//! The load configuration (`IMAGE_LOAD_CONFIG_DIRECTORY64`), as far as a
//! hand-mapped image needs it: the security cookie and the Control Flow
//! Guard pointers and flags.
//!
//! The structure grew with each Windows release; its first field says how
//! much of it the image carries, and fields past that are absent.

use super::reader::{u32_at, u64_at, widen};
use super::{DirectoryEntry, PeImage, Va};
use crate::PeError;

/// Largest load configuration read (later fields are ignored).
const MAX_LOAD_CONFIG_SIZE: usize = 0x400;
/// Offsets of the fields read.
const SECURITY_COOKIE: usize = 88;
const GUARD_CF_CHECK: usize = 112;
const GUARD_CF_DISPATCH: usize = 120;
const GUARD_FLAGS: usize = 144;

/// The fields of the load configuration this crate uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadConfig {
    /// The structure's own size field.
    pub size: u32,
    /// Where `__security_cookie` is, if the image has one.
    pub security_cookie: Option<Va>,
    /// Where the CFG check-function pointer is.
    pub guard_cf_check_function: Option<Va>,
    /// Where the CFG dispatch-function pointer is.
    pub guard_cf_dispatch_function: Option<Va>,
    /// `GuardFlags`.
    pub guard_flags: Option<u32>,
}

pub(crate) fn parse(pe: &PeImage<'_>) -> Result<Option<LoadConfig>, PeError> {
    let Some(directory) = pe.directory(DirectoryEntry::LoadConfig) else {
        return Ok(None);
    };
    let size = pe.read_u32(directory.rva, "load configuration")?;
    let length = widen(size).min(MAX_LOAD_CONFIG_SIZE);
    if length < 4 {
        return Err(PeError::Malformed {
            what: "load configuration size",
        });
    }
    let raw = pe.read(directory.rva, length, "load configuration")?;
    let va = |offset: usize| {
        let field = u64_at(raw, offset).filter(|&value| value != 0);
        (offset + 8 <= length).then_some(field).flatten().map(Va)
    };
    let guard_flags = (GUARD_FLAGS + 4 <= length)
        .then(|| u32_at(raw, GUARD_FLAGS))
        .flatten();
    Ok(Some(LoadConfig {
        size,
        security_cookie: va(SECURITY_COOKIE),
        guard_cf_check_function: va(GUARD_CF_CHECK),
        guard_cf_dispatch_function: va(GUARD_CF_DISPATCH),
        guard_flags,
    }))
}
