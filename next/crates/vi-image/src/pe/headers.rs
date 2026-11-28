//! DOS header, NT headers (PE32+, x86-64 only), section table and data
//! directories, validated against each other and against the file.
//!
//! What is checked here is what every later step relies on: the headers fit
//! in the file, sections are sorted, do not overlap, lie inside the image and
//! have their raw data inside the file. Tables the directories point at are
//! checked by their own parsers.

use super::reader::{slice_at, u16_at, u32_at, u64_at, widen};
use super::{FileOffset, Rva, Va};
use crate::PeError;

/// `IMAGE_FILE_MACHINE_AMD64`.
pub const MACHINE_AMD64: u16 = 0x8664;
/// `IMAGE_NT_OPTIONAL_HDR64_MAGIC`.
const PE32_PLUS_MAGIC: u16 = 0x20B;
/// `IMAGE_FILE_RELOCS_STRIPPED`.
const FILE_RELOCS_STRIPPED: u16 = 0x0001;
/// `IMAGE_FILE_DLL`.
const FILE_DLL: u16 = 0x2000;
/// `IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE`.
const DLL_DYNAMIC_BASE: u16 = 0x0040;

/// The loader's limit on sections (PE/COFF specification).
pub const MAX_SECTIONS: usize = 96;
/// Data directories in a PE32+ optional header.
pub const DIRECTORY_COUNT: usize = 16;

/// Size of `IMAGE_FILE_HEADER`.
const FILE_HEADER_SIZE: usize = 20;
/// Size of `IMAGE_OPTIONAL_HEADER64` up to its data directories.
const OPTIONAL_FIXED_SIZE: usize = 112;
/// Size of `IMAGE_SECTION_HEADER`.
const SECTION_HEADER_SIZE: usize = 40;

/// `IMAGE_SCN_MEM_EXECUTE`.
pub const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
/// `IMAGE_SCN_MEM_READ`.
pub const SCN_MEM_READ: u32 = 0x4000_0000;
/// `IMAGE_SCN_MEM_WRITE`.
pub const SCN_MEM_WRITE: u32 = 0x8000_0000;

/// The NT headers' facts about an image, in one place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageInfo {
    /// `IMAGE_FILE_HEADER::Machine` (always [`MACHINE_AMD64`]).
    pub machine: u16,
    /// `IMAGE_FILE_HEADER::Characteristics`.
    pub characteristics: u16,
    /// `IMAGE_FILE_HEADER::TimeDateStamp`.
    pub timestamp: u32,
    /// The base the image was linked for.
    pub image_base: Va,
    /// Bytes of address space the image occupies.
    pub size_of_image: u32,
    /// Bytes of headers, mapped at the image base.
    pub size_of_headers: u32,
    /// The entry point, if the image has one.
    pub entry_point: Option<Rva>,
    /// `SectionAlignment`.
    pub section_alignment: u32,
    /// `FileAlignment`.
    pub file_alignment: u32,
    /// `Subsystem`.
    pub subsystem: u16,
    /// `DllCharacteristics`.
    pub dll_characteristics: u16,
    /// `SizeOfStackReserve`.
    pub stack_reserve: u64,
    /// `SizeOfStackCommit`.
    pub stack_commit: u64,
    /// `SizeOfHeapReserve`.
    pub heap_reserve: u64,
    /// `SizeOfHeapCommit`.
    pub heap_commit: u64,
    /// `CheckSum`.
    pub checksum: u32,
}

impl ImageInfo {
    /// Whether the image is a DLL (`IMAGE_FILE_DLL`).
    #[must_use]
    pub fn is_dll(&self) -> bool {
        self.characteristics & FILE_DLL != 0
    }

    /// Whether the linker removed the base relocations, so the image can
    /// only run at its preferred base.
    #[must_use]
    pub fn relocations_stripped(&self) -> bool {
        self.characteristics & FILE_RELOCS_STRIPPED != 0
    }

    /// Whether the image asks to be loaded at a random base (ASLR).
    #[must_use]
    pub fn dynamic_base(&self) -> bool {
        self.dll_characteristics & DLL_DYNAMIC_BASE != 0
    }
}

/// One entry of the section table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    name: [u8; 8],
    /// Where the section starts in the image.
    pub rva: Rva,
    /// Bytes the section occupies in memory (`VirtualSize`, or the raw size
    /// when that is 0, as the loader does).
    pub virtual_size: u32,
    /// Where its raw data starts in the file.
    pub raw_offset: FileOffset,
    /// Bytes of raw data in the file.
    pub raw_size: u32,
    /// `IMAGE_SCN_*` flags.
    pub characteristics: u32,
}

impl Section {
    /// The section's name: its 8 name bytes up to the first NUL, or `"?"`
    /// when they are not UTF-8.
    #[must_use]
    pub fn name(&self) -> &str {
        let end = self.name.iter().position(|&b| b == 0).unwrap_or(8);
        self.name
            .get(..end)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .unwrap_or("?")
    }

    /// Bytes of the section that come from the file: raw data beyond the
    /// virtual size is file alignment padding, not part of the section.
    #[must_use]
    pub fn file_backed_size(&self) -> u32 {
        self.raw_size.min(self.virtual_size)
    }

    /// Whether the section holds code that may run.
    #[must_use]
    pub fn is_executable(&self) -> bool {
        self.characteristics & SCN_MEM_EXECUTE != 0
    }

    /// Whether the section may be read.
    #[must_use]
    pub fn is_readable(&self) -> bool {
        self.characteristics & SCN_MEM_READ != 0
    }

    /// Whether the section may be written.
    #[must_use]
    pub fn is_writable(&self) -> bool {
        self.characteristics & SCN_MEM_WRITE != 0
    }
}

/// One `IMAGE_DATA_DIRECTORY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DataDirectory {
    /// Where the table starts (a file offset for the security directory).
    pub rva: Rva,
    /// Its size in bytes.
    pub size: u32,
}

/// The data directories, by their index in the optional header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum DirectoryEntry {
    /// Export table.
    Export = 0,
    /// Import table.
    Import = 1,
    /// Resources.
    Resource = 2,
    /// Exception table (`.pdata`).
    Exception = 3,
    /// Certificates (a file offset, not an RVA).
    Security = 4,
    /// Base relocations.
    BaseReloc = 5,
    /// Debug directory.
    Debug = 6,
    /// Architecture-specific data (reserved).
    Architecture = 7,
    /// Global pointer (unused on x64).
    GlobalPtr = 8,
    /// Thread-local storage.
    Tls = 9,
    /// Load configuration.
    LoadConfig = 10,
    /// Bound imports.
    BoundImport = 11,
    /// Import address table.
    Iat = 12,
    /// Delay-load imports.
    DelayImport = 13,
    /// CLR runtime header.
    ClrRuntime = 14,
}

/// What [`parse`] yields.
#[derive(Debug, Clone)]
pub(crate) struct Headers {
    pub(crate) info: ImageInfo,
    pub(crate) sections: Vec<Section>,
    pub(crate) directories: [DataDirectory; DIRECTORY_COUNT],
}

fn truncated(what: &'static str) -> PeError {
    PeError::Truncated { what }
}

fn malformed(what: &'static str) -> PeError {
    PeError::Malformed { what }
}

/// Parses and validates the headers of a PE32+ x86-64 image.
pub(crate) fn parse(data: &[u8]) -> Result<Headers, PeError> {
    if data.get(..2) != Some(b"MZ".as_slice()) {
        return Err(malformed("DOS signature"));
    }
    let nt = widen(u32_at(data, 0x3C).ok_or(truncated("DOS header"))?);
    if slice_at(data, nt, 4) != Some(b"PE\0\0".as_slice()) {
        return Err(malformed("NT signature"));
    }
    let file_header = nt.checked_add(4).ok_or(malformed("e_lfanew"))?;
    let fh = slice_at(data, file_header, FILE_HEADER_SIZE).ok_or(truncated("file header"))?;
    let machine = u16_at(fh, 0).ok_or(truncated("file header"))?;
    if machine != MACHINE_AMD64 {
        return Err(PeError::Unsupported {
            what: "machine is not x86-64",
        });
    }
    let section_count = usize::from(u16_at(fh, 2).ok_or(truncated("file header"))?);
    let optional_size = usize::from(u16_at(fh, 16).ok_or(truncated("file header"))?);
    let optional_at = file_header + FILE_HEADER_SIZE;
    let optional =
        slice_at(data, optional_at, optional_size).ok_or(truncated("optional header"))?;
    let info = parse_optional(fh, optional)?;
    let directories = parse_directories(optional)?;
    let sections_at = optional_at
        .checked_add(optional_size)
        .ok_or(malformed("optional header size"))?;
    if section_count > MAX_SECTIONS {
        return Err(PeError::TooMany {
            what: "sections",
            max: MAX_SECTIONS,
        });
    }
    // Alignments and sizes first: section checks divide by them.
    validate_layout(data, &info, sections_at, section_count)?;
    let sections = parse_sections(data, sections_at, section_count, &info)?;
    Ok(Headers {
        info,
        sections,
        directories,
    })
}

fn parse_optional(fh: &[u8], opt: &[u8]) -> Result<ImageInfo, PeError> {
    let field16 = |at| u16_at(opt, at).ok_or(truncated("optional header"));
    let field32 = |at| u32_at(opt, at).ok_or(truncated("optional header"));
    let field64 = |at| u64_at(opt, at).ok_or(truncated("optional header"));
    if field16(0)? != PE32_PLUS_MAGIC {
        return Err(PeError::Unsupported {
            what: "optional header is not PE32+",
        });
    }
    let entry = field32(16)?;
    Ok(ImageInfo {
        machine: MACHINE_AMD64,
        characteristics: u16_at(fh, 18).ok_or(truncated("file header"))?,
        timestamp: u32_at(fh, 4).ok_or(truncated("file header"))?,
        image_base: Va(field64(24)?),
        section_alignment: field32(32)?,
        file_alignment: field32(36)?,
        size_of_image: field32(56)?,
        size_of_headers: field32(60)?,
        checksum: field32(64)?,
        subsystem: field16(68)?,
        dll_characteristics: field16(70)?,
        stack_reserve: field64(72)?,
        stack_commit: field64(80)?,
        heap_reserve: field64(88)?,
        heap_commit: field64(96)?,
        entry_point: (entry != 0).then_some(Rva(entry)),
    })
}

fn parse_directories(opt: &[u8]) -> Result<[DataDirectory; DIRECTORY_COUNT], PeError> {
    let declared = u32_at(opt, 108).ok_or(truncated("optional header"))?;
    // The loader reads at most 16 directories whatever the header claims.
    let count = widen(declared).min(DIRECTORY_COUNT);
    let mut directories = [DataDirectory::default(); DIRECTORY_COUNT];
    for (index, directory) in directories.iter_mut().enumerate().take(count) {
        let at = OPTIONAL_FIXED_SIZE + index * 8;
        let rva = u32_at(opt, at).ok_or(truncated("data directories"))?;
        let size = u32_at(opt, at + 4).ok_or(truncated("data directories"))?;
        if rva.checked_add(size).is_none() {
            return Err(malformed("data directory range"));
        }
        *directory = DataDirectory {
            rva: Rva(rva),
            size,
        };
    }
    Ok(directories)
}

fn parse_sections(
    data: &[u8],
    at: usize,
    count: usize,
    info: &ImageInfo,
) -> Result<Vec<Section>, PeError> {
    debug_assert!(count <= MAX_SECTIONS, "checked by `parse`");
    let table_len = count * SECTION_HEADER_SIZE;
    let table = slice_at(data, at, table_len).ok_or(truncated("section table"))?;
    let mut sections = Vec::with_capacity(count);
    let mut previous_end: u64 = 0;
    for raw in table.as_chunks::<SECTION_HEADER_SIZE>().0 {
        let section = parse_section(raw.as_slice())?;
        let end = validate_section(data, &section, info)?;
        if u64::from(section.rva.0) < previous_end {
            return Err(malformed("section order"));
        }
        previous_end = end;
        sections.push(section);
    }
    Ok(sections)
}

fn parse_section(raw: &[u8]) -> Result<Section, PeError> {
    let field = |at| u32_at(raw, at).ok_or(truncated("section header"));
    let name = super::reader::array_at::<8>(raw, 0).ok_or(truncated("section header"))?;
    let virtual_size = field(8)?;
    let raw_size = field(16)?;
    Ok(Section {
        name,
        rva: Rva(field(12)?),
        virtual_size: if virtual_size == 0 {
            raw_size
        } else {
            virtual_size
        },
        raw_offset: FileOffset(field(20)?),
        raw_size,
        characteristics: field(36)?,
    })
}

/// Checks one section against the file and the image; returns the end of
/// its memory range (aligned to the section alignment).
fn validate_section(data: &[u8], section: &Section, info: &ImageInfo) -> Result<u64, PeError> {
    if section.raw_size != 0 {
        let end = u64::from(section.raw_offset.0) + u64::from(section.raw_size);
        if end > data.len() as u64 {
            return Err(PeError::OutOfBounds {
                what: "section raw data",
                rva: section.rva.0,
            });
        }
    }
    let alignment = u64::from(info.section_alignment);
    let start = u64::from(section.rva.0);
    let end = (start + u64::from(section.virtual_size)).next_multiple_of(alignment);
    if !start.is_multiple_of(alignment) || start < u64::from(info.size_of_headers) {
        return Err(malformed("section address"));
    }
    if end > u64::from(info.size_of_image) {
        return Err(PeError::OutOfBounds {
            what: "section",
            rva: section.rva.0,
        });
    }
    Ok(end)
}

/// Header-level consistency: alignments, sizes and the base.
fn validate_layout(
    data: &[u8],
    info: &ImageInfo,
    sections_at: usize,
    section_count: usize,
) -> Result<(), PeError> {
    let alignments_ok = info.section_alignment.is_power_of_two()
        && info.file_alignment.is_power_of_two()
        && info.file_alignment <= info.section_alignment;
    if !alignments_ok {
        return Err(malformed("section or file alignment"));
    }
    let headers_end = sections_at + section_count * SECTION_HEADER_SIZE;
    let size_of_headers = widen(info.size_of_headers);
    if size_of_headers < headers_end || size_of_headers > data.len() {
        return Err(malformed("SizeOfHeaders"));
    }
    if info.size_of_image == 0 || info.size_of_headers > info.size_of_image {
        return Err(malformed("SizeOfImage"));
    }
    if !info.image_base.0.is_multiple_of(0x1_0000) {
        return Err(malformed("image base alignment"));
    }
    let image_end = info.image_base.0.checked_add(u64::from(info.size_of_image));
    if image_end.is_none() {
        return Err(malformed("image base"));
    }
    if let Some(entry) = info.entry_point
        && entry.0 >= info.size_of_image
    {
        return Err(PeError::OutOfBounds {
            what: "entry point",
            rva: entry.0,
        });
    }
    Ok(())
}
