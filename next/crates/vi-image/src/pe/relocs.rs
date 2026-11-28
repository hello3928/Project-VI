//! Base relocations: the places that hold absolute addresses and must move
//! with the image.
//!
//! The table is a run of blocks, one per 4 KiB page: the page's RVA, the
//! block's size, then 16-bit entries (type in the top 4 bits, offset in the
//! page below). [`Relocations`] walks it lazily, so a title with millions of
//! entries is never copied, and checks each block and each `DIR64` target as
//! it goes. The walk is bounded by the directory's size and by
//! [`MAX_RELOCATIONS`].

use super::reader::{slice_at, u16_at, u32_at};
use super::{DirectoryEntry, PeImage, Rva};
use crate::PeError;

/// Most relocation entries one image may have.
pub const MAX_RELOCATIONS: usize = 1 << 26;

/// `IMAGE_REL_BASED_ABSOLUTE`: padding, no effect.
const REL_ABSOLUTE: u8 = 0;
/// `IMAGE_REL_BASED_DIR64`: a 64-bit address.
const REL_DIR64: u8 = 10;
/// Size of a block's header.
const BLOCK_HEADER: usize = 8;

/// What a relocation entry does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocationKind {
    /// Padding.
    Absolute,
    /// Add the base delta to the 8 bytes at the target.
    Dir64,
    /// Any other type; the mapper refuses it.
    Other(u8),
}

/// One relocation entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Relocation {
    /// What it patches.
    pub rva: Rva,
    /// How.
    pub kind: RelocationKind,
}

/// The entries of the base relocation table, validated as they are read.
/// After the first error the iterator ends.
#[derive(Debug, Clone)]
pub struct Relocations<'a> {
    table: &'a [u8],
    size_of_image: u32,
    /// Offset of the next block in `table`.
    next_block: usize,
    /// The current block's page, and its entries not yet yielded.
    page: u32,
    entries: &'a [u8],
    yielded: usize,
    failed: bool,
}

pub(crate) fn parse<'a>(pe: &PeImage<'a>) -> Result<Relocations<'a>, PeError> {
    let table = match pe.directory(DirectoryEntry::BaseReloc) {
        Some(directory) => pe.read(
            directory.rva,
            super::reader::widen(directory.size),
            "base relocation table",
        )?,
        None => &[],
    };
    Ok(Relocations {
        table,
        size_of_image: pe.info().size_of_image,
        next_block: 0,
        page: 0,
        entries: &[],
        yielded: 0,
        failed: false,
    })
}

impl Relocations<'_> {
    /// Starts the next block; `Ok(false)` at the end of the table.
    fn next_block(&mut self) -> Result<bool, PeError> {
        let rest = self.table.len().saturating_sub(self.next_block);
        if rest == 0 {
            return Ok(false);
        }
        let malformed = PeError::Malformed {
            what: "base relocation block",
        };
        let page = u32_at(self.table, self.next_block).ok_or(malformed.clone())?;
        let size = u32_at(self.table, self.next_block + 4).ok_or(malformed.clone())?;
        let size = usize::try_from(size).map_err(|_| malformed.clone())?;
        if size < BLOCK_HEADER || size % 2 != 0 || size > rest || page >= self.size_of_image {
            return Err(malformed);
        }
        let entries_at = self.next_block + BLOCK_HEADER;
        self.entries = slice_at(self.table, entries_at, size - BLOCK_HEADER).ok_or(malformed)?;
        self.page = page;
        self.next_block += size;
        Ok(true)
    }

    fn decode(&self, entry: u16) -> Result<Relocation, PeError> {
        let kind = match u8::try_from(entry >> 12).unwrap_or(u8::MAX) {
            REL_ABSOLUTE => RelocationKind::Absolute,
            REL_DIR64 => RelocationKind::Dir64,
            other => RelocationKind::Other(other),
        };
        let rva = self.page.checked_add(u32::from(entry & 0xFFF));
        let rva = rva.ok_or(PeError::Malformed {
            what: "base relocation target",
        })?;
        let width = if kind == RelocationKind::Dir64 { 8 } else { 0 };
        if kind != RelocationKind::Absolute
            && rva
                .checked_add(width)
                .is_none_or(|end| end > self.size_of_image)
        {
            return Err(PeError::OutOfBounds {
                what: "base relocation target",
                rva,
            });
        }
        Ok(Relocation {
            rva: Rva(rva),
            kind,
        })
    }

    fn step(&mut self) -> Result<Option<Relocation>, PeError> {
        // Bounded by the table: each new block consumes at least 8 bytes.
        while self.entries.is_empty() {
            if !self.next_block()? {
                return Ok(None);
            }
        }
        if self.yielded >= MAX_RELOCATIONS {
            return Err(PeError::TooMany {
                what: "base relocations",
                max: MAX_RELOCATIONS,
            });
        }
        let entry = u16_at(self.entries, 0).ok_or(PeError::Truncated {
            what: "base relocation entry",
        })?;
        self.entries = self.entries.get(2..).unwrap_or(&[]);
        self.yielded += 1;
        self.decode(entry).map(Some)
    }
}

impl Iterator for Relocations<'_> {
    type Item = Result<Relocation, PeError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        match self.step() {
            Ok(relocation) => relocation.map(Ok),
            Err(error) => {
                self.failed = true;
                Some(Err(error))
            }
        }
    }
}
