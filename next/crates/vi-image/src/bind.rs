//! Import binding: every import, by name or by ordinal, regular or
//! delay-load, goes to a [`Resolver`]; what it resolves is written to the
//! IAT, and what it does not gets a reporting stub (see `stubs`).
//!
//! Delay-load slots are bound at once like the others, so the title's own
//! delay-load helper, which would ask the OS loader, never runs.

use crate::pe::{ImportModule, ImportSymbol, Rva};
use crate::stubs::UnresolvedImport;

/// Who provides a resolved import.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Provider {
    /// Our implementation of a console API.
    Hle,
    /// The host's own implementation.
    Host,
    /// A DLL the title ships, mapped like the executable.
    Title,
}

/// A resolver's answer for one import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    /// The import's address, and who provides it.
    Found {
        /// Where the IAT slot points.
        address: usize,
        /// Who provides it.
        provider: Provider,
    },
    /// Nobody provides it: the binder installs a reporting stub.
    Unresolved,
}

/// Supplies an address for each `dll!symbol` an image imports.
///
/// `dll` is passed as the image writes it; implementations compare it
/// case-insensitively, as Windows does.
pub trait Resolver {
    /// Resolves one import.
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution;
}

/// What binding an image's imports did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BindReport {
    /// Imports resolved to our implementations.
    pub hle: usize,
    /// Imports resolved to the host's.
    pub host: usize,
    /// Imports resolved to the title's own DLLs.
    pub title: usize,
    /// Imports by name.
    pub by_name: usize,
    /// Imports by ordinal.
    pub by_ordinal: usize,
    /// Delay-load imports.
    pub delayed: usize,
    /// Imports that got a stub.
    pub unresolved: Vec<UnresolvedImport>,
}

impl BindReport {
    /// Every import the image has.
    #[must_use]
    pub fn total(&self) -> usize {
        self.by_name + self.by_ordinal
    }

    /// Imports a resolver provided.
    #[must_use]
    pub fn resolved(&self) -> usize {
        self.hle + self.host + self.title
    }
}

/// The value one IAT slot receives: an address, or the stub of the
/// unresolved import with this index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotValue {
    Address(usize),
    Stub(usize),
}

/// Resolves every import of `modules`; returns each slot's value and the report.
pub(crate) fn plan(
    modules: &[ImportModule],
    resolver: &dyn Resolver,
) -> Result<(Vec<(Rva, SlotValue)>, BindReport), crate::ImageError> {
    let mut report = BindReport::default();
    let mut slots = Vec::with_capacity(modules.iter().map(|m| m.imports.len()).sum());
    for module in modules {
        for import in &module.imports {
            count_kind(&mut report, module, &import.symbol);
            let value = match resolver.resolve(&module.dll, &import.symbol) {
                Resolution::Found { address: 0, .. } => {
                    return Err(crate::ImageError::NullImport {
                        dll: module.dll.clone(),
                        index: slots.len(),
                    });
                }
                Resolution::Found { address, provider } => {
                    match provider {
                        Provider::Hle => report.hle += 1,
                        Provider::Host => report.host += 1,
                        Provider::Title => report.title += 1,
                    }
                    SlotValue::Address(address)
                }
                Resolution::Unresolved => {
                    report.unresolved.push(UnresolvedImport {
                        dll: module.dll.clone(),
                        symbol: import.symbol.clone(),
                        delayed: module.delayed,
                        iat_slot: import.iat_slot,
                    });
                    SlotValue::Stub(report.unresolved.len() - 1)
                }
            };
            slots.push((import.iat_slot, value));
        }
    }
    Ok((slots, report))
}

fn count_kind(report: &mut BindReport, module: &ImportModule, symbol: &ImportSymbol) {
    match symbol {
        ImportSymbol::Name { .. } => report.by_name += 1,
        ImportSymbol::Ordinal(_) => report.by_ordinal += 1,
    }
    if module.delayed {
        report.delayed += 1;
    }
}

/// Splits slots, sorted by RVA, into runs of adjacent slots that each lie
/// inside one of `ranges` (sorted, disjoint `[start, end)` RVA ranges).
/// Returns `(first slot index, slot count, range index)` per run.
pub(crate) fn runs(slots: &[(Rva, u64)], ranges: &[(u32, u32)]) -> Vec<(usize, usize, usize)> {
    let range_of = |rva: u32| {
        let index = ranges
            .partition_point(|&(start, _)| start <= rva)
            .checked_sub(1)?;
        let (_, end) = *ranges.get(index)?;
        (rva.checked_add(8)? <= end).then_some(index)
    };
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (index, &(rva, _)) in slots.iter().enumerate() {
        let Some(range) = range_of(rva.0) else {
            continue;
        };
        let extends = runs.last().is_some_and(|&(first, count, last_range)| {
            let previous = slots.get(first + count - 1).map(|&(rva, _)| rva.0);
            last_range == range
                && first + count == index
                && previous.and_then(|p| p.checked_add(8)) == Some(rva.0)
        });
        match runs.last_mut() {
            Some(run) if extends => run.1 += 1,
            _ => runs.push((index, 1, range)),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe::Import;

    struct Half;

    impl Resolver for Half {
        fn resolve(&self, _dll: &str, symbol: &ImportSymbol) -> Resolution {
            match symbol {
                ImportSymbol::Ordinal(n) => Resolution::Found {
                    address: 0x1000 + usize::from(*n),
                    provider: Provider::Host,
                },
                ImportSymbol::Name { .. } => Resolution::Unresolved,
            }
        }
    }

    #[test]
    fn a_plan_counts_every_class_and_lists_the_unresolved() {
        let module = ImportModule {
            dll: "probe.dll".into(),
            imports: vec![
                Import {
                    symbol: ImportSymbol::Ordinal(4),
                    iat_slot: Rva(0x100),
                },
                Import {
                    symbol: ImportSymbol::Name {
                        hint: 1,
                        name: "f".into(),
                    },
                    iat_slot: Rva(0x108),
                },
            ],
            delayed: true,
        };
        let (slots, report) = plan(&[module], &Half).unwrap();
        assert_eq!(
            slots,
            [
                (Rva(0x100), SlotValue::Address(0x1004)),
                (Rva(0x108), SlotValue::Stub(0))
            ]
        );
        assert_eq!(
            (
                report.host,
                report.by_ordinal,
                report.by_name,
                report.delayed
            ),
            (1, 1, 1, 2)
        );
        assert_eq!(report.total(), 2);
        assert_eq!(report.unresolved.len(), 1);
    }

    #[test]
    fn runs_split_at_gaps_and_range_ends() {
        let slots: Vec<(Rva, u64)> = [0x100, 0x108, 0x110, 0x200, 0x1FF8, 0x2000]
            .into_iter()
            .map(|rva| (Rva(rva), 0))
            .collect();
        let ranges = [(0x0, 0x2000), (0x2000, 0x3000)];
        assert_eq!(
            runs(&slots, &ranges),
            [(0, 3, 0), (3, 1, 0), (4, 1, 0), (5, 1, 1)]
        );
    }
}
