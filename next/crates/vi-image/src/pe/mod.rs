//! Parsing PE32+ x86-64 images from their file bytes.
//!
//! [`PeImage::parse`] validates the headers and the section table; every
//! other table (imports, exports, relocations, TLS, exception table, load
//! configuration, debug directory) is parsed on request by its own module and
//! validated as it is read. Every offset and size from the file is checked
//! (checked arithmetic, bounds), and every table walk stops at a named
//! maximum: a malformed image is an `Err`, never a panic. This module has no
//! `unsafe` and works on any `&[u8]`.

#![forbid(unsafe_code)]

mod debug;
mod exception;
mod exports;
mod headers;
mod imports;
mod load_config;
pub(crate) mod reader;
mod relocs;
mod tls;

pub use debug::CodeView;
pub use exception::{ExceptionTable, RUNTIME_FUNCTION_SIZE, RuntimeFunction};
pub use exports::{ExportTarget, Exports, Forward};
pub use headers::{
    DataDirectory, DirectoryEntry, ImageInfo, MACHINE_AMD64, MAX_SECTIONS, SCN_MEM_EXECUTE,
    SCN_MEM_READ, SCN_MEM_WRITE, Section,
};
pub use imports::{Import, ImportModule, ImportSymbol};
pub use load_config::LoadConfig;
pub use relocs::{Relocation, RelocationKind, Relocations};
pub use tls::TlsDirectory;

use crate::PeError;
use reader::widen;

/// An address relative to the image base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Rva(pub u32);

/// An offset from the start of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct FileOffset(pub u32);

/// A virtual address as the file states it: relative to address 0, valid
/// at the preferred image base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Va(pub u64);

impl Rva {
    /// `self + offset`, or `None` on overflow.
    #[must_use]
    pub fn checked_add(self, offset: u32) -> Option<Self> {
        self.0.checked_add(offset).map(Rva)
    }
}

/// Longest name (DLL, symbol, forwarder) the parsers accept, NUL excluded.
pub const MAX_NAME_LEN: usize = 4096;

/// A parsed PE32+ x86-64 image, borrowing its file bytes.
#[derive(Debug, Clone)]
pub struct PeImage<'a> {
    data: &'a [u8],
    headers: headers::Headers,
}

impl<'a> PeImage<'a> {
    /// Parses and validates the headers and section table of `data`.
    ///
    /// # Errors
    /// [`PeError`] when `data` is not a well-formed PE32+ x86-64 image.
    pub fn parse(data: &'a [u8]) -> Result<Self, PeError> {
        Ok(Self {
            data,
            headers: headers::parse(data)?,
        })
    }

    /// The file bytes.
    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        self.data
    }

    /// The NT headers' facts.
    #[must_use]
    pub fn info(&self) -> &ImageInfo {
        &self.headers.info
    }

    /// The section table, sorted by RVA.
    #[must_use]
    pub fn sections(&self) -> &[Section] {
        &self.headers.sections
    }

    /// A data directory, if the image has a non-empty one there.
    #[must_use]
    pub fn directory(&self, entry: DirectoryEntry) -> Option<DataDirectory> {
        let directory = *self.headers.directories.get(entry as usize)?;
        (directory.rva.0 != 0 && directory.size != 0).then_some(directory)
    }

    /// Whether the image can be loaded away from its preferred base.
    #[must_use]
    pub fn is_relocatable(&self) -> bool {
        !self.info().relocations_stripped()
    }

    /// The file offset of `rva`, if a section (or the headers) backs it
    /// with file data.
    #[must_use]
    pub fn rva_to_offset(&self, rva: Rva) -> Option<FileOffset> {
        self.file_range(rva, 1).map(|(offset, _)| offset)
    }

    /// `len` bytes of file data at `rva`; they must all come from one
    /// section's file-backed part (or from the headers).
    ///
    /// # Errors
    /// [`PeError::OutOfBounds`] when they do not.
    pub fn read(&self, rva: Rva, len: usize, what: &'static str) -> Result<&'a [u8], PeError> {
        let out_of_bounds = PeError::OutOfBounds { what, rva: rva.0 };
        let (offset, _) = self.file_range(rva, len).ok_or(out_of_bounds.clone())?;
        reader::slice_at(self.data, widen(offset.0), len).ok_or(out_of_bounds)
    }

    /// All file data from `rva` to the end of the section holding it.
    fn read_rest(&self, rva: Rva, what: &'static str) -> Result<&'a [u8], PeError> {
        let (_, available) = self
            .file_range(rva, 1)
            .ok_or(PeError::OutOfBounds { what, rva: rva.0 })?;
        self.read(rva, available, what)
    }

    /// A NUL-terminated name at `rva`, at most [`MAX_NAME_LEN`] bytes.
    pub(crate) fn read_name(&self, rva: Rva, what: &'static str) -> Result<&'a [u8], PeError> {
        let rest = self.read_rest(rva, what)?;
        reader::c_string(rest, MAX_NAME_LEN + 1).ok_or(PeError::Malformed { what })
    }

    /// A name at `rva` as text: names in PE tables are ASCII in practice,
    /// and anything else is replaced, not refused.
    pub(crate) fn read_text(&self, rva: Rva, what: &'static str) -> Result<String, PeError> {
        Ok(String::from_utf8_lossy(self.read_name(rva, what)?).into_owned())
    }

    /// A `u32` at `rva`.
    pub(crate) fn read_u32(&self, rva: Rva, what: &'static str) -> Result<u32, PeError> {
        reader::u32_at(self.read(rva, 4, what)?, 0).ok_or(PeError::Truncated { what })
    }

    /// A `u64` at `rva`.
    pub(crate) fn read_u64(&self, rva: Rva, what: &'static str) -> Result<u64, PeError> {
        reader::u64_at(self.read(rva, 8, what)?, 0).ok_or(PeError::Truncated { what })
    }

    /// The RVA of `va`, which must lie inside the image.
    pub(crate) fn va_to_rva(&self, va: Va, what: &'static str) -> Result<Rva, PeError> {
        va.0.checked_sub(self.info().image_base.0)
            .and_then(|offset| u32::try_from(offset).ok())
            .filter(|&rva| rva < self.info().size_of_image)
            .map(Rva)
            .ok_or(PeError::Malformed { what })
    }

    /// Whether `[rva, rva + len)` lies inside the image's address range.
    pub(crate) fn in_image(&self, rva: Rva, len: u32) -> bool {
        rva.0
            .checked_add(len)
            .is_some_and(|end| end <= self.info().size_of_image)
    }

    /// The file offset of `rva` and the bytes of file data from there to
    /// the end of its section, if at least `len` of them exist.
    fn file_range(&self, rva: Rva, len: usize) -> Option<(FileOffset, usize)> {
        let info = self.info();
        if rva.0 < info.size_of_headers {
            let available = widen(info.size_of_headers - rva.0);
            return (len <= available).then_some((FileOffset(rva.0), available));
        }
        let sections = self.sections();
        let index = sections.partition_point(|s| s.rva <= rva).checked_sub(1)?;
        let section = sections.get(index)?;
        let delta = rva.0 - section.rva.0;
        let available = widen(section.file_backed_size().checked_sub(delta)?);
        let offset = section.raw_offset.0.checked_add(delta)?;
        (len <= available).then_some((FileOffset(offset), available))
    }

    /// The import table, module by module, in file order.
    ///
    /// # Errors
    /// [`PeError`] when the table is malformed.
    pub fn imports(&self) -> Result<Vec<ImportModule>, PeError> {
        imports::parse_imports(self)
    }

    /// The delay-load import table, module by module, in file order.
    ///
    /// # Errors
    /// [`PeError`] when the table is malformed.
    pub fn delay_imports(&self) -> Result<Vec<ImportModule>, PeError> {
        imports::parse_delay_imports(self)
    }

    /// The export table (empty when the image has none).
    ///
    /// # Errors
    /// [`PeError`] when the table is malformed.
    pub fn exports(&self) -> Result<Exports, PeError> {
        exports::parse(self)
    }

    /// The base relocations, validated as they are iterated.
    ///
    /// # Errors
    /// [`PeError`] when the directory is not file-backed.
    pub fn relocations(&self) -> Result<Relocations<'a>, PeError> {
        relocs::parse(self)
    }

    /// The TLS directory, if the image has one.
    ///
    /// # Errors
    /// [`PeError`] when it is malformed.
    pub fn tls(&self) -> Result<Option<TlsDirectory>, PeError> {
        tls::parse(self)
    }

    /// The exception table (`.pdata`), validated entry by entry.
    ///
    /// # Errors
    /// [`PeError`] when an entry is malformed or the table is unsorted.
    pub fn exception_table(&self) -> Result<Option<ExceptionTable>, PeError> {
        exception::parse(self)
    }

    /// The load configuration, if the image has one.
    ///
    /// # Errors
    /// [`PeError`] when it is malformed.
    pub fn load_config(&self) -> Result<Option<LoadConfig>, PeError> {
        load_config::parse(self)
    }

    /// The `CodeView` record of the debug directory: the PDB the image was
    /// linked with, which identifies the exact build.
    ///
    /// # Errors
    /// [`PeError`] when the debug directory is malformed.
    pub fn codeview(&self) -> Result<Option<CodeView>, PeError> {
        debug::parse(self)
    }
}
