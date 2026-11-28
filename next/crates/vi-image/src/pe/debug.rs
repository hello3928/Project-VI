//! The debug directory's `CodeView` (`RSDS`) record: the PDB path, GUID and
//! age the linker wrote, which together identify the exact build.
//!
//! The record is found by its file offset (`PointerToRawData`), as debug
//! data need not be mapped.

use super::reader::{array_at, c_string, slice_at, u32_at, widen};
use super::{DirectoryEntry, PeImage};
use crate::PeError;

/// Most debug directory entries walked.
pub const MAX_DEBUG_ENTRIES: usize = 64;
/// Longest PDB path accepted.
pub const MAX_PDB_PATH: usize = 1024;
/// Size of `IMAGE_DEBUG_DIRECTORY`.
const DEBUG_ENTRY_SIZE: usize = 28;
/// `IMAGE_DEBUG_TYPE_CODEVIEW`.
const DEBUG_TYPE_CODEVIEW: u32 = 2;
/// Header of an `RSDS` record: signature, GUID, age.
const RSDS_HEADER: usize = 24;

/// A `CodeView` PDB 7.0 record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeView {
    /// The PDB's GUID, in file byte order.
    pub guid: [u8; 16],
    /// The PDB's age.
    pub age: u32,
    /// The PDB path the linker wrote.
    pub pdb_path: String,
}

impl CodeView {
    /// The key symbol servers file the PDB under: the GUID as Windows
    /// prints it, without dashes, then the age in hex.
    #[must_use]
    pub fn symbol_key(&self) -> String {
        use std::fmt::Write as _;
        let g = &self.guid;
        let mut key = String::with_capacity(41);
        let d1 = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
        let d2 = u16::from_le_bytes([g[4], g[5]]);
        let d3 = u16::from_le_bytes([g[6], g[7]]);
        let _ = write!(key, "{d1:08X}{d2:04X}{d3:04X}");
        for byte in &g[8..] {
            let _ = write!(key, "{byte:02X}");
        }
        let _ = write!(key, "{:X}", self.age);
        key
    }
}

pub(crate) fn parse(pe: &PeImage<'_>) -> Result<Option<CodeView>, PeError> {
    let Some(directory) = pe.directory(DirectoryEntry::Debug) else {
        return Ok(None);
    };
    let count = widen(directory.size) / DEBUG_ENTRY_SIZE;
    if count > MAX_DEBUG_ENTRIES {
        return Err(PeError::TooMany {
            what: "debug directory entries",
            max: MAX_DEBUG_ENTRIES,
        });
    }
    let table = pe.read(directory.rva, count * DEBUG_ENTRY_SIZE, "debug directory")?;
    for entry in table.as_chunks::<DEBUG_ENTRY_SIZE>().0 {
        let field = |offset| u32_at(entry.as_slice(), offset).unwrap_or(0);
        if field(12) == DEBUG_TYPE_CODEVIEW {
            return parse_record(pe.bytes(), widen(field(24)), widen(field(16))).map(Some);
        }
    }
    Ok(None)
}

fn parse_record(data: &[u8], offset: usize, size: usize) -> Result<CodeView, PeError> {
    let truncated = PeError::Truncated {
        what: "CodeView record",
    };
    let record = slice_at(data, offset, size).ok_or(truncated.clone())?;
    if record.get(..4) != Some(b"RSDS".as_slice()) {
        return Err(PeError::Unsupported {
            what: "CodeView record other than RSDS",
        });
    }
    let guid = array_at::<16>(record, 4).ok_or(truncated.clone())?;
    let age = u32_at(record, 20).ok_or(truncated.clone())?;
    let path = record.get(RSDS_HEADER..).ok_or(truncated)?;
    let path = c_string(path, MAX_PDB_PATH + 1).ok_or(PeError::Malformed {
        what: "CodeView PDB path",
    })?;
    Ok(CodeView {
        guid,
        age,
        pdb_path: String::from_utf8_lossy(path).into_owned(),
    })
}
