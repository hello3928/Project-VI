//! The exception table (`.pdata`): one `RUNTIME_FUNCTION` per function with
//! unwind data. The mapper registers it with `RtlAddFunctionTable`, which
//! searches it by binary search, so it must be sorted; every entry is
//! checked to lie inside the image.

use super::reader::{u32_at, widen};
use super::{DirectoryEntry, PeImage, Rva};
use crate::PeError;

/// Most entries one exception table may have.
pub const MAX_RUNTIME_FUNCTIONS: usize = 1 << 22;
/// Size of one `RUNTIME_FUNCTION`.
pub const RUNTIME_FUNCTION_SIZE: usize = 12;
/// Low bit of `UnwindData` marks an entry that points at another entry.
const UNWIND_INDIRECT: u32 = 1;

/// One `RUNTIME_FUNCTION`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFunction {
    /// First byte of the function.
    pub begin: Rva,
    /// One past its last byte.
    pub end: Rva,
    /// Its unwind data.
    pub unwind: Rva,
}

/// A validated exception table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExceptionTable {
    /// Where the table starts.
    pub rva: Rva,
    /// Number of entries.
    pub count: u32,
}

pub(crate) fn parse(pe: &PeImage<'_>) -> Result<Option<ExceptionTable>, PeError> {
    let Some(directory) = pe.directory(DirectoryEntry::Exception) else {
        return Ok(None);
    };
    let count = widen(directory.size) / RUNTIME_FUNCTION_SIZE;
    if count > MAX_RUNTIME_FUNCTIONS {
        return Err(PeError::TooMany {
            what: "runtime functions",
            max: MAX_RUNTIME_FUNCTIONS,
        });
    }
    let table = pe.read(
        directory.rva,
        count * RUNTIME_FUNCTION_SIZE,
        "exception table",
    )?;
    let mut previous = 0;
    for raw in table.as_chunks::<RUNTIME_FUNCTION_SIZE>().0 {
        let entry = decode(raw.as_slice());
        validate(pe, &entry, previous)?;
        previous = entry.begin.0;
    }
    Ok(Some(ExceptionTable {
        rva: directory.rva,
        count: u32::try_from(count).map_err(|_| PeError::Malformed {
            what: "exception table size",
        })?,
    }))
}

/// Decodes one 12-byte entry.
fn decode(raw: &[u8]) -> RuntimeFunction {
    let field = |offset| Rva(u32_at(raw, offset).unwrap_or(0));
    RuntimeFunction {
        begin: field(0),
        end: field(4),
        unwind: field(8),
    }
}

fn validate(pe: &PeImage<'_>, entry: &RuntimeFunction, previous: u32) -> Result<(), PeError> {
    let size = pe.info().size_of_image;
    if entry.begin.0 >= entry.end.0 || entry.end.0 > size {
        return Err(PeError::OutOfBounds {
            what: "runtime function",
            rva: entry.begin.0,
        });
    }
    if entry.unwind.0 & !UNWIND_INDIRECT >= size {
        return Err(PeError::OutOfBounds {
            what: "unwind data",
            rva: entry.unwind.0,
        });
    }
    if entry.begin.0 < previous {
        return Err(PeError::Malformed {
            what: "exception table order",
        });
    }
    Ok(())
}

impl ExceptionTable {
    /// Entry `index` of the table in `pe`.
    #[must_use]
    pub fn get(&self, pe: &PeImage<'_>, index: u32) -> Option<RuntimeFunction> {
        if index >= self.count {
            return None;
        }
        let at = self.rva.checked_add(index.checked_mul(12)?)?;
        pe.read(at, RUNTIME_FUNCTION_SIZE, "runtime function")
            .ok()
            .map(decode)
    }
}
