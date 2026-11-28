//! The import table and the delay-load import table: which DLLs an image
//! imports from, each import by name (with its hint) or by ordinal, and the
//! IAT slot the loader fills in for it.
//!
//! Like the Windows loader, the import walk ends at the all-zero descriptor
//! and ignores the directory's size, which some linkers set without the
//! terminator. Delay-load descriptors must use RVAs (attribute bit 0); the
//! old VA form predates x64 and is refused.

use super::{DirectoryEntry, PeImage, Rva};
use crate::PeError;

/// Most DLLs one table may import from.
pub const MAX_IMPORT_MODULES: usize = 4096;
/// Most imports from one DLL.
pub const MAX_IMPORTS_PER_MODULE: usize = 65_536;

/// Size of `IMAGE_IMPORT_DESCRIPTOR`.
const IMPORT_DESCRIPTOR_SIZE: u32 = 20;
/// Size of `IMAGE_DELAYLOAD_DESCRIPTOR`.
const DELAY_DESCRIPTOR_SIZE: u32 = 32;
/// `IMAGE_ORDINAL_FLAG64`.
const ORDINAL_FLAG: u64 = 1 << 63;
/// Bits of a by-name thunk that hold the RVA; the rest must be zero.
const NAME_RVA_MASK: u64 = 0x7FFF_FFFF;

/// What an import asks for.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ImportSymbol {
    /// By name, with the exporter's name-table index the linker expected.
    Name {
        /// The hint.
        hint: u16,
        /// The name.
        name: String,
    },
    /// By ordinal.
    Ordinal(u16),
}

impl std::fmt::Display for ImportSymbol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Name { name, .. } => f.write_str(name),
            Self::Ordinal(ordinal) => write!(f, "#{ordinal}"),
        }
    }
}

/// One import and its slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Import {
    /// What is imported.
    pub symbol: ImportSymbol,
    /// The 8-byte IAT slot that receives its address.
    pub iat_slot: Rva,
}

/// The imports taken from one DLL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportModule {
    /// The DLL name as the image writes it (case preserved).
    pub dll: String,
    /// Its imports, in IAT order.
    pub imports: Vec<Import>,
    /// Whether these come from the delay-load table.
    pub delayed: bool,
}

pub(crate) fn parse_imports(pe: &PeImage<'_>) -> Result<Vec<ImportModule>, PeError> {
    let Some(directory) = pe.directory(DirectoryEntry::Import) else {
        return Ok(Vec::new());
    };
    let mut modules = Vec::new();
    for index in 0..MAX_IMPORT_MODULES {
        let at = descriptor_rva(directory.rva, index, IMPORT_DESCRIPTOR_SIZE)?;
        let raw = pe.read(at, 20, "import descriptor")?;
        let field = |offset| super::reader::u32_at(raw, offset).unwrap_or(0);
        let (lookup, name, iat) = (field(0), field(12), field(16));
        if lookup == 0 && name == 0 && iat == 0 {
            return Ok(modules);
        }
        if name == 0 || iat == 0 {
            return Err(PeError::Malformed {
                what: "import descriptor",
            });
        }
        // Without a lookup table, the file's IAT holds the same thunks.
        let lookup = if lookup == 0 { iat } else { lookup };
        modules.push(ImportModule {
            dll: pe.read_text(Rva(name), "import DLL name")?,
            imports: parse_thunks(pe, Rva(lookup), Rva(iat))?,
            delayed: false,
        });
    }
    Err(PeError::TooMany {
        what: "import descriptors",
        max: MAX_IMPORT_MODULES,
    })
}

pub(crate) fn parse_delay_imports(pe: &PeImage<'_>) -> Result<Vec<ImportModule>, PeError> {
    let Some(directory) = pe.directory(DirectoryEntry::DelayImport) else {
        return Ok(Vec::new());
    };
    let mut modules = Vec::new();
    for index in 0..MAX_IMPORT_MODULES {
        let at = descriptor_rva(directory.rva, index, DELAY_DESCRIPTOR_SIZE)?;
        let raw = pe.read(at, 32, "delay import descriptor")?;
        let field = |offset| super::reader::u32_at(raw, offset).unwrap_or(0);
        let (attributes, name, iat, lookup) = (field(0), field(4), field(12), field(16));
        if name == 0 {
            return Ok(modules);
        }
        if attributes & 1 == 0 {
            return Err(PeError::Unsupported {
                what: "VA-based delay import descriptor",
            });
        }
        if iat == 0 || lookup == 0 {
            return Err(PeError::Malformed {
                what: "delay import descriptor",
            });
        }
        modules.push(ImportModule {
            dll: pe.read_text(Rva(name), "delay import DLL name")?,
            imports: parse_thunks(pe, Rva(lookup), Rva(iat))?,
            delayed: true,
        });
    }
    Err(PeError::TooMany {
        what: "delay import descriptors",
        max: MAX_IMPORT_MODULES,
    })
}

fn descriptor_rva(table: Rva, index: usize, size: u32) -> Result<Rva, PeError> {
    u32::try_from(index)
        .ok()
        .and_then(|index| index.checked_mul(size))
        .and_then(|offset| table.checked_add(offset))
        .ok_or(PeError::Malformed {
            what: "import table address",
        })
}

/// Pairs each lookup-table thunk with its IAT slot, up to the zero thunk.
fn parse_thunks(pe: &PeImage<'_>, lookup: Rva, iat: Rva) -> Result<Vec<Import>, PeError> {
    let mut imports = Vec::new();
    for index in 0..MAX_IMPORTS_PER_MODULE {
        let offset = u32::try_from(index * 8).map_err(|_| PeError::Malformed {
            what: "import thunk offset",
        })?;
        let thunk_at = lookup.checked_add(offset).ok_or(PeError::Malformed {
            what: "import lookup table address",
        })?;
        let thunk = pe.read_u64(thunk_at, "import lookup table")?;
        if thunk == 0 {
            return Ok(imports);
        }
        let iat_slot = iat
            .checked_add(offset)
            .filter(|&slot| pe.in_image(slot, 8))
            .ok_or(PeError::OutOfBounds {
                what: "IAT slot",
                rva: iat.0,
            })?;
        imports.push(Import {
            symbol: parse_symbol(pe, thunk)?,
            iat_slot,
        });
    }
    Err(PeError::TooMany {
        what: "imports of one DLL",
        max: MAX_IMPORTS_PER_MODULE,
    })
}

fn parse_symbol(pe: &PeImage<'_>, thunk: u64) -> Result<ImportSymbol, PeError> {
    if thunk & ORDINAL_FLAG != 0 {
        let ordinal = u16::try_from(thunk & 0xFFFF).map_err(|_| PeError::Malformed {
            what: "import ordinal",
        })?;
        return Ok(ImportSymbol::Ordinal(ordinal));
    }
    if thunk & !NAME_RVA_MASK != 0 {
        return Err(PeError::Malformed {
            what: "import thunk",
        });
    }
    let rva = Rva(u32::try_from(thunk).map_err(|_| PeError::Malformed {
        what: "import thunk",
    })?);
    let hint_bytes = pe.read(rva, 2, "import hint")?;
    let hint = super::reader::u16_at(hint_bytes, 0).ok_or(PeError::Truncated {
        what: "import hint",
    })?;
    let name_at = rva.checked_add(2).ok_or(PeError::Malformed {
        what: "import name address",
    })?;
    Ok(ImportSymbol::Name {
        hint,
        name: pe.read_text(name_at, "import name")?,
    })
}
