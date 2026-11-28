//! The export table: what an image offers by ordinal and by name, and which
//! of those are forwarded to another DLL.
//!
//! An address-table slot of 0 is not an export (the loader treats it so).
//! A slot whose RVA points inside the export directory is a forwarder,
//! `DLL.Name` or `DLL.#ordinal`. Every name of a shared ordinal is kept.
//! Names are sorted here for lookup; the file's order is not trusted.

use super::reader::{u32_at, widen};
use super::{DirectoryEntry, ImportSymbol, PeImage, Rva};
use crate::PeError;

/// Most address-table slots (ordinals are 16-bit).
pub const MAX_EXPORT_FUNCTIONS: usize = 65_536;
/// Most exported names.
pub const MAX_EXPORT_NAMES: usize = 65_536;

/// Where an export leads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportTarget {
    /// Code or data in this image.
    Rva(Rva),
    /// Another DLL's export.
    Forward(Forward),
}

/// A forwarded export: `dll` (as written, usually without `.dll`) and
/// what to look up there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Forward {
    /// The DLL the export is forwarded to.
    pub dll: String,
    /// The symbol there (a name's hint is 0).
    pub symbol: ImportSymbol,
}

/// The parsed export table.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Exports {
    base: u32,
    /// Indexed by `ordinal - base`; `None` for unused slots.
    functions: Vec<Option<ExportTarget>>,
    /// `(name, index into functions)`, sorted by name.
    names: Vec<(String, u16)>,
}

impl Exports {
    /// The export with ordinal `ordinal`.
    #[must_use]
    pub fn by_ordinal(&self, ordinal: u16) -> Option<&ExportTarget> {
        let index = u32::from(ordinal).checked_sub(self.base)?;
        self.functions.get(widen(index))?.as_ref()
    }

    /// The export named `name` and its ordinal.
    #[must_use]
    pub fn by_name(&self, name: &str) -> Option<(u16, &ExportTarget)> {
        let at = self
            .names
            .binary_search_by(|(candidate, _)| candidate.as_str().cmp(name))
            .ok()?;
        let (_, index) = self.names.get(at)?;
        let target = self.functions.get(usize::from(*index))?.as_ref()?;
        Some((self.ordinal_of(*index)?, target))
    }

    /// The export an import asks for.
    #[must_use]
    pub fn find(&self, symbol: &ImportSymbol) -> Option<&ExportTarget> {
        match symbol {
            ImportSymbol::Name { name, .. } => self.by_name(name).map(|(_, target)| target),
            ImportSymbol::Ordinal(ordinal) => self.by_ordinal(*ordinal),
        }
    }

    /// Every exported name with its ordinal, in name order.
    pub fn names(&self) -> impl Iterator<Item = (&str, u16)> {
        self.names
            .iter()
            .filter_map(|(name, index)| Some((name.as_str(), self.ordinal_of(*index)?)))
    }

    /// Every used address-table slot as `(ordinal, target)`.
    pub fn ordinals(&self) -> impl Iterator<Item = (u16, &ExportTarget)> {
        self.functions
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                let index = u16::try_from(index).ok()?;
                Some((self.ordinal_of(index)?, slot.as_ref()?))
            })
    }

    /// Number of used address-table slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.functions.iter().filter(|slot| slot.is_some()).count()
    }

    /// Whether nothing is exported.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn ordinal_of(&self, index: u16) -> Option<u16> {
        u16::try_from(self.base.checked_add(u32::from(index))?).ok()
    }
}

pub(crate) fn parse(pe: &PeImage<'_>) -> Result<Exports, PeError> {
    let Some(directory) = pe.directory(DirectoryEntry::Export) else {
        return Ok(Exports::default());
    };
    let raw = pe.read(directory.rva, 40, "export directory")?;
    let field = |offset| u32_at(raw, offset).unwrap_or(0);
    let (base, function_count, name_count) = (field(16), field(20), field(24));
    let (functions_at, names_at, ordinals_at) = (field(28), field(32), field(36));
    let function_count = widen(function_count);
    let name_count = widen(name_count);
    if function_count > MAX_EXPORT_FUNCTIONS {
        return Err(PeError::TooMany {
            what: "export functions",
            max: MAX_EXPORT_FUNCTIONS,
        });
    }
    if name_count > MAX_EXPORT_NAMES {
        return Err(PeError::TooMany {
            what: "export names",
            max: MAX_EXPORT_NAMES,
        });
    }
    let range = (
        directory.rva.0,
        directory.rva.0.saturating_add(directory.size),
    );
    let functions = parse_functions(pe, Rva(functions_at), function_count, range)?;
    let names = parse_names(pe, Rva(names_at), Rva(ordinals_at), name_count, &functions)?;
    Ok(Exports {
        base,
        functions,
        names,
    })
}

fn parse_functions(
    pe: &PeImage<'_>,
    at: Rva,
    count: usize,
    directory: (u32, u32),
) -> Result<Vec<Option<ExportTarget>>, PeError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let table = pe.read(at, count * 4, "export address table")?;
    let mut functions = Vec::with_capacity(count);
    for entry in table.as_chunks::<4>().0 {
        let rva = u32::from_le_bytes(*entry);
        let target = if rva == 0 {
            None
        } else if rva >= directory.0 && rva < directory.1 {
            Some(ExportTarget::Forward(parse_forward(pe, Rva(rva))?))
        } else if pe.in_image(Rva(rva), 1) {
            Some(ExportTarget::Rva(Rva(rva)))
        } else {
            return Err(PeError::OutOfBounds {
                what: "export",
                rva,
            });
        };
        functions.push(target);
    }
    Ok(functions)
}

fn parse_forward(pe: &PeImage<'_>, at: Rva) -> Result<Forward, PeError> {
    let malformed = PeError::Malformed { what: "forwarder" };
    let text = pe.read_text(at, "forwarder")?;
    let (dll, symbol) = text.rsplit_once('.').ok_or(malformed.clone())?;
    if dll.is_empty() || symbol.is_empty() {
        return Err(malformed);
    }
    let symbol = match symbol.strip_prefix('#') {
        Some(ordinal) => ImportSymbol::Ordinal(ordinal.parse().map_err(|_| malformed)?),
        None => ImportSymbol::Name {
            hint: 0,
            name: symbol.to_owned(),
        },
    };
    Ok(Forward {
        dll: dll.to_owned(),
        symbol,
    })
}

fn parse_names(
    pe: &PeImage<'_>,
    names_at: Rva,
    ordinals_at: Rva,
    count: usize,
    functions: &[Option<ExportTarget>],
) -> Result<Vec<(String, u16)>, PeError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let pointers = pe.read(names_at, count * 4, "export name table")?;
    let ordinals = pe.read(ordinals_at, count * 2, "export ordinal table")?;
    let mut names = Vec::with_capacity(count);
    for (pointer, ordinal) in pointers
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ordinals.as_chunks::<2>().0)
    {
        let index = u16::from_le_bytes(*ordinal);
        let slot = functions
            .get(usize::from(index))
            .ok_or(PeError::Malformed {
                what: "export ordinal table",
            })?;
        if slot.is_none() {
            continue;
        }
        let name = pe.read_text(Rva(u32::from_le_bytes(*pointer)), "export name")?;
        names.push((name, index));
    }
    names.sort_unstable();
    Ok(names)
}
