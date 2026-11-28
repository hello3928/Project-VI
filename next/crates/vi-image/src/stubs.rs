//! Stubs for imports nobody resolves.
//!
//! Each unresolved import's IAT slot points at 32 bytes of generated code:
//!
//! ```text
//! mov edx, <index>             ; BA imm32
//! mov rcx, <&StubSink>         ; 48 B9 imm64
//! mov rax, <unresolved_called> ; 48 B8 imm64
//! jmp rax                      ; FF E0
//! ```
//!
//! The jump leaves the title's return address on the stack, so the
//! reporting function returns straight to the caller with the value the
//! handler chose. The stubs and the sink they name belong to the mapped
//! image and are freed with it; title code never outlives its image.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::ImageError;
use crate::os::{PAGE_SIZE, Protection, Region};
use crate::pe::{ImportSymbol, Rva};

/// Bytes per stub.
const STUB_SIZE: usize = 32;
/// Most unresolved imports one image may have.
pub const MAX_UNRESOLVED: usize = 1 << 16;

/// An import no resolver provided.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnresolvedImport {
    /// The DLL it names, as written in the image.
    pub dll: String,
    /// What it asks for.
    pub symbol: ImportSymbol,
    /// Whether it is a delay-load import.
    pub delayed: bool,
    /// Its IAT slot.
    pub iat_slot: Rva,
}

/// Decides what a call to an unresolved import does. It is given the
/// import and how many calls it had before this one, and returns the value
/// the title's call returns. It runs on the title's thread, from title code.
pub type UnresolvedHandler = fn(&UnresolvedImport, u64) -> u64;

/// An [`UnresolvedHandler`] that logs the first call of each import and
/// returns 0: bring-up keeps going and shows what to implement next.
#[must_use]
pub fn report_and_return_zero(import: &UnresolvedImport, previous_calls: u64) -> u64 {
    if previous_calls == 0 {
        tracing::warn!(dll = %import.dll, symbol = %import.symbol, "unresolved import called, returning 0");
    }
    0
}

/// An [`UnresolvedHandler`] that logs the call and ends the process: a
/// title that goes on with a made-up result tends to fail far from the
/// cause.
pub fn report_and_abort(import: &UnresolvedImport, _previous_calls: u64) -> u64 {
    tracing::error!(dll = %import.dll, symbol = %import.symbol, "unresolved import called");
    std::process::abort()
}

/// What a stub passes to [`unresolved_called`].
#[derive(Debug)]
struct StubSink {
    imports: Vec<UnresolvedImport>,
    calls: Vec<AtomicU64>,
    handler: UnresolvedHandler,
}

/// The executable stubs of one image and the sink they report to.
#[derive(Debug)]
pub(crate) struct StubTable {
    /// Field order matters: the code goes before the sink it names.
    region: Region,
    sink: Box<StubSink>,
}

impl StubTable {
    /// Writes one stub per import; `None` when there are none.
    pub(crate) fn build(
        imports: Vec<UnresolvedImport>,
        handler: UnresolvedHandler,
    ) -> Result<Option<Self>, ImageError> {
        if imports.is_empty() {
            return Ok(None);
        }
        if imports.len() > MAX_UNRESOLVED {
            return Err(ImageError::TooMany {
                what: "unresolved imports",
                max: MAX_UNRESOLVED,
            });
        }
        let calls = imports.iter().map(|_| AtomicU64::new(0)).collect();
        let sink = Box::new(StubSink {
            imports,
            calls,
            handler,
        });
        let len = (sink.imports.len() * STUB_SIZE).next_multiple_of(PAGE_SIZE);
        let mut region = Region::commit(len)?;
        let sink_address = std::ptr::from_ref::<StubSink>(&sink) as u64;
        let report = unresolved_called as extern "system" fn(*const StubSink, u32) -> u64;
        let bytes = region.bytes_mut();
        for (index, stub) in bytes.as_chunks_mut::<STUB_SIZE>().0.iter_mut().enumerate() {
            let Ok(index) = u32::try_from(index) else {
                break;
            };
            *stub = encode_stub(index, sink_address, report as usize as u64);
        }
        region.protect(0, len, Protection::ExecuteRead)?;
        region.flush_instructions();
        Ok(Some(Self { region, sink }))
    }

    /// The address of stub `index`.
    pub(crate) fn address(&self, index: usize) -> Option<usize> {
        (index < self.sink.imports.len()).then(|| self.region.base() + index * STUB_SIZE)
    }

    /// How many times stub `index` was called.
    pub(crate) fn calls(&self, index: usize) -> u64 {
        self.sink
            .calls
            .get(index)
            .map_or(0, |calls| calls.load(Ordering::Relaxed))
    }

    pub(crate) fn imports(&self) -> &[UnresolvedImport] {
        &self.sink.imports
    }
}

/// Encodes stub `index`, which reports to `sink` through `report`.
fn encode_stub(index: u32, sink: u64, report: u64) -> [u8; STUB_SIZE] {
    let mut code = [0xCC_u8; STUB_SIZE];
    code[0] = 0xBA;
    code[1..5].copy_from_slice(&index.to_le_bytes());
    code[5..7].copy_from_slice(&[0x48, 0xB9]);
    code[7..15].copy_from_slice(&sink.to_le_bytes());
    code[15..17].copy_from_slice(&[0x48, 0xB8]);
    code[17..25].copy_from_slice(&report.to_le_bytes());
    code[25..27].copy_from_slice(&[0xFF, 0xE0]);
    code
}

/// Where every stub jumps.
extern "system" fn unresolved_called(sink: *const StubSink, index: u32) -> u64 {
    // SAFETY: stubs pass the sink of their own table, which lives as long
    // as the stubs; title code does not run after its image is dropped.
    let sink = unsafe { &*sink };
    let index = crate::pe::reader::widen(index);
    let (Some(import), Some(calls)) = (sink.imports.get(index), sink.calls.get(index)) else {
        return 0;
    };
    let previous = calls.fetch_add(1, Ordering::Relaxed);
    (sink.handler)(import, previous)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn import(name: &str) -> UnresolvedImport {
        UnresolvedImport {
            dll: "probe.dll".into(),
            symbol: ImportSymbol::Name {
                hint: 0,
                name: name.into(),
            },
            delayed: false,
            iat_slot: Rva(0x2000),
        }
    }

    fn answer(import: &UnresolvedImport, previous_calls: u64) -> u64 {
        let ImportSymbol::Name { name, .. } = &import.symbol else {
            return 0;
        };
        name.len() as u64 * 1000 + previous_calls
    }

    #[test]
    fn a_stub_reports_its_own_import_and_counts_calls() {
        let table = StubTable::build(vec![import("a"), import("bbb")], answer)
            .unwrap()
            .unwrap();
        // SAFETY: the address is a sealed stub of the live table.
        let stub = unsafe {
            std::mem::transmute::<usize, extern "system" fn() -> u64>(table.address(1).unwrap())
        };
        assert_eq!(stub(), 3000);
        assert_eq!(stub(), 3001);
        assert_eq!(table.calls(1), 2);
        assert_eq!(table.calls(0), 0);
        assert!(table.address(2).is_none());
    }

    #[test]
    fn no_unresolved_imports_need_no_table() {
        assert!(StubTable::build(Vec::new(), answer).unwrap().is_none());
    }

    #[test]
    fn report_and_return_zero_returns_zero() {
        assert_eq!(report_and_return_zero(&import("x"), 0), 0);
        assert_eq!(report_and_return_zero(&import("x"), 5), 0);
    }
}
