//! The parser on the synthetic image, and on malformed versions of it.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed step is a failed test"
)]

mod common;

use common::writer::{OPTIONAL_HEADER, PeWriter, SECTION_TABLE, get32, put16, put32};
use common::*;
use vi_image::PeError;
use vi_image::pe::{DirectoryEntry, ExportTarget, ImportSymbol, PeImage, RelocationKind, Rva, Va};

const BASE: u64 = 0x1_8000_0000;

fn image() -> Vec<u8> {
    synthetic_image(BASE)
}

/// Runs every table parser; returns the first error. Never panics.
fn parse_everything(bytes: &[u8]) -> Result<(), PeError> {
    let pe = PeImage::parse(bytes)?;
    pe.imports()?;
    pe.delay_imports()?;
    pe.exports()?;
    for relocation in pe.relocations()? {
        relocation?;
    }
    pe.tls()?;
    pe.exception_table()?;
    pe.load_config()?;
    pe.codeview()?;
    Ok(())
}

#[test]
fn the_synthetic_image_parses_with_its_headers_and_sections() {
    let bytes = image();
    let pe = PeImage::parse(&bytes).unwrap();
    let info = pe.info();
    assert_eq!(info.image_base, Va(BASE));
    assert_eq!(info.size_of_image, 0x6000);
    assert_eq!(info.entry_point, Some(text(F_CONST)));
    assert!(!info.is_dll());
    assert!(info.dynamic_base());
    assert!(pe.is_relocatable());
    let names: Vec<_> = pe
        .sections()
        .iter()
        .map(vi_image::pe::Section::name)
        .collect();
    assert_eq!(names, [".text", ".rdata", ".data", ".pdata", ".reloc"]);
    assert!(pe.sections()[0].is_executable() && !pe.sections()[0].is_writable());
    assert!(pe.sections()[2].is_writable());
    assert_eq!(pe.rva_to_offset(Rva(RDATA)).map(|o| o.0), Some(0x1400));
    assert_eq!(pe.rva_to_offset(Rva(0x10)).map(|o| o.0), Some(0x10));
    assert_eq!(pe.rva_to_offset(Rva(0x7000)), None);
    assert!(pe.directory(DirectoryEntry::Resource).is_none());
    parse_everything(&bytes).unwrap();
}

#[test]
fn imports_by_name_and_by_ordinal_carry_their_iat_slots() {
    let bytes = image();
    let pe = PeImage::parse(&bytes).unwrap();
    let imports = pe.imports().unwrap();
    assert_eq!(imports.len(), 2);
    assert_eq!(imports[0].dll, DLL_A);
    let symbols: Vec<_> = imports[0]
        .imports
        .iter()
        .map(|i| (&i.symbol, i.iat_slot))
        .collect();
    let named = ImportSymbol::Name {
        hint: 3,
        name: NAMED_IMPORT.into(),
    };
    let ordinal = ImportSymbol::Ordinal(ORDINAL_IMPORT);
    assert_eq!(
        symbols,
        [
            (&named, Rva(RDATA + IAT_A)),
            (&ordinal, Rva(RDATA + IAT_A + 8))
        ]
    );
    assert_eq!(imports[1].dll, DLL_B);
    assert!(!imports[1].delayed);
    let delayed = pe.delay_imports().unwrap();
    assert_eq!(delayed.len(), 1);
    assert_eq!(delayed[0].dll, DLL_DELAYED);
    assert!(delayed[0].delayed);
    assert_eq!(delayed[0].imports[0].iat_slot, Rva(DATA + DELAY_IAT));
    assert_eq!(named.to_string(), NAMED_IMPORT);
    assert_eq!(ordinal.to_string(), "#7");
}

#[test]
fn exports_are_found_by_name_and_ordinal_and_forwarders_are_split() {
    let bytes = image();
    let exports = PeImage::parse(&bytes).unwrap().exports().unwrap();
    assert_eq!(exports.len(), 2);
    assert_eq!(
        exports.by_name("probe_seven"),
        Some((5, &ExportTarget::Rva(text(F_EXPORTED))))
    );
    assert_eq!(
        exports.by_ordinal(5),
        Some(&ExportTarget::Rva(text(F_EXPORTED)))
    );
    assert_eq!(
        exports.by_ordinal(6),
        None,
        "an unused slot is not an export"
    );
    assert_eq!(exports.by_ordinal(4), None);
    let Some((7, ExportTarget::Forward(forward))) = exports.by_name("probe_forward") else {
        panic!("probe_forward forwards");
    };
    assert_eq!(forward.dll, "other");
    assert_eq!(
        forward.symbol,
        ImportSymbol::Name {
            hint: 0,
            name: "target_fn".into()
        }
    );
    let names: Vec<_> = exports.names().collect();
    assert_eq!(names, [("probe_forward", 7), ("probe_seven", 5)]);
    assert_eq!(exports.ordinals().count(), 2);
}

#[test]
fn relocations_decode_dir64_and_absolute_entries() {
    let bytes = image();
    let pe = PeImage::parse(&bytes).unwrap();
    let all: Vec<_> = pe.relocations().unwrap().map(Result::unwrap).collect();
    let dir64: Vec<_> = all
        .iter()
        .filter(|r| r.kind == RelocationKind::Dir64)
        .map(|r| r.rva.0)
        .collect();
    assert_eq!(dir64, DIR64_TARGETS);
    let absolute = all
        .iter()
        .filter(|r| r.kind == RelocationKind::Absolute)
        .count();
    assert_eq!(absolute, 3);
}

#[test]
fn the_tls_directory_yields_template_index_and_callbacks() {
    let bytes = image();
    let tls = PeImage::parse(&bytes).unwrap().tls().unwrap().unwrap();
    assert_eq!(tls.directory, Rva(DATA + TLS_DIRECTORY));
    assert_eq!(tls.template, Rva(DATA + TLS_TEMPLATE));
    assert_eq!(tls.template_size, 16);
    assert_eq!(tls.zero_fill, TLS_ZERO_FILL);
    assert_eq!(tls.block_size(), 32);
    assert_eq!(tls.index, Rva(DATA + TLS_INDEX));
    assert_eq!(tls.alignment, 16);
    assert_eq!(tls.callbacks, [text(F_TLS_CALLBACK)]);
}

#[test]
fn the_exception_table_load_config_and_codeview_are_read() {
    let bytes = image();
    let pe = PeImage::parse(&bytes).unwrap();
    let table = pe.exception_table().unwrap().unwrap();
    assert_eq!((table.rva, table.count), (Rva(PDATA), 10));
    let first = table.get(&pe, 0).unwrap();
    assert_eq!((first.begin, first.end), (text(F_CONST), Rva(TEXT + 6)));
    assert!(table.get(&pe, 10).is_none());
    let config = pe.load_config().unwrap().unwrap();
    assert_eq!(config.size, 148);
    assert_eq!(
        config.security_cookie,
        Some(Va(BASE + u64::from(DATA + COOKIE)))
    );
    assert_eq!(config.guard_flags, Some(0));
    let codeview = pe.codeview().unwrap().unwrap();
    assert_eq!(codeview.pdb_path, PDB_PATH);
    assert_eq!(codeview.guid, PDB_GUID);
    assert_eq!(codeview.age, PDB_AGE);
    assert_eq!(
        codeview.symbol_key(),
        "33323130353437363839616263646566".to_owned() + "3"
    );
}

#[test]
fn files_that_are_not_pe32_plus_x64_are_refused() {
    assert!(matches!(
        PeImage::parse(b""),
        Err(PeError::Malformed { .. })
    ));
    assert!(matches!(
        PeImage::parse(b"MZ"),
        Err(PeError::Truncated { .. })
    ));
    let mut bytes = image();
    put32(&mut bytes, 0x3C, 0xFFFF_FFF0);
    assert!(PeImage::parse(&bytes).is_err(), "e_lfanew past the end");

    let mut writer = PeWriter::new(BASE);
    writer.machine = 0x14C;
    assert!(matches!(
        PeImage::parse(&writer.build()),
        Err(PeError::Unsupported { .. })
    ));
    let mut writer = PeWriter::new(BASE);
    writer.magic = 0x10B;
    assert!(matches!(
        PeImage::parse(&writer.build()),
        Err(PeError::Unsupported { .. })
    ));
}

#[test]
fn a_truncated_file_is_an_error_at_every_length() {
    let bytes = image();
    for len in (0..bytes.len()).step_by(7) {
        assert!(parse_everything(&bytes[..len]).is_err(), "length {len}");
    }
}

#[test]
fn section_tables_that_do_not_fit_are_refused() {
    let mut bytes = image();
    put16(&mut bytes, 0x46, 0xFFFF);
    assert!(matches!(
        PeImage::parse(&bytes),
        Err(PeError::TooMany { .. })
    ));

    let mut bytes = image();
    put32(&mut bytes, SECTION_TABLE + 16, 0x10_0000); // raw size past the end
    assert!(matches!(
        PeImage::parse(&bytes),
        Err(PeError::OutOfBounds { .. })
    ));

    let mut bytes = image();
    put32(&mut bytes, SECTION_TABLE + 20, 0xFFFF_FE00); // raw offset near 4 GiB
    assert!(PeImage::parse(&bytes).is_err());

    let mut bytes = image();
    put32(&mut bytes, SECTION_TABLE + 12, 0xFFFF_F000); // RVA near 4 GiB
    assert!(PeImage::parse(&bytes).is_err());

    let mut bytes = image();
    put32(&mut bytes, SECTION_TABLE + 40 + 12, TEXT); // overlaps .text
    assert!(matches!(
        PeImage::parse(&bytes),
        Err(PeError::Malformed { .. })
    ));

    let mut bytes = image();
    put32(&mut bytes, OPTIONAL_HEADER + 56, 0x3000); // SizeOfImage too small
    assert!(PeImage::parse(&bytes).is_err());
}

/// The file offset of `rva` in the synthetic image.
fn offset(rva: u32) -> usize {
    let bytes = image();
    PeImage::parse(&bytes)
        .unwrap()
        .rva_to_offset(Rva(rva))
        .unwrap()
        .0 as usize
}

#[test]
fn import_tables_with_bad_offsets_or_no_end_are_refused() {
    let mut bytes = image();
    put32(&mut bytes, offset(RDATA) + 12, 0xFFFF_FFFF); // DLL name RVA
    assert!(PeImage::parse(&bytes).unwrap().imports().is_err());

    let mut bytes = image();
    put32(&mut bytes, offset(RDATA) + 16, 0xFFFF_FFF8); // IAT at the 4 GiB edge
    assert!(PeImage::parse(&bytes).unwrap().imports().is_err());

    // A lookup table with no terminating zero runs off its section.
    let mut bytes = image();
    let int = offset(RDATA + 0x100);
    for at in (int..offset(RDATA) + 0x1000).step_by(8) {
        bytes[at..at + 8].copy_from_slice(&(1u64 << 63 | 1).to_le_bytes());
    }
    assert!(PeImage::parse(&bytes).unwrap().imports().is_err());

    let mut bytes = image();
    let thunk = int;
    bytes[thunk..thunk + 8].copy_from_slice(&0x0000_0001_0000_2200u64.to_le_bytes());
    assert!(
        PeImage::parse(&bytes).unwrap().imports().is_err(),
        "reserved thunk bits"
    );
}

#[test]
fn export_and_relocation_tables_with_huge_counts_are_refused() {
    let mut bytes = image();
    put32(&mut bytes, offset(RDATA + 0x400) + 20, 0xFFFF_FFFF); // NumberOfFunctions
    let pe_bytes = bytes.clone();
    assert!(matches!(
        PeImage::parse(&pe_bytes).unwrap().exports(),
        Err(PeError::TooMany { .. })
    ));
    put32(&mut bytes, offset(RDATA + 0x400) + 20, 0x8000); // fits the cap, not the file
    assert!(PeImage::parse(&bytes).unwrap().exports().is_err());

    let mut bytes = image();
    put32(&mut bytes, offset(RELOC) + 4, 0xFFFF_FFF0); // block size
    let pe = PeImage::parse(&bytes).unwrap();
    assert!(pe.relocations().unwrap().any(|r| r.is_err()));
    let mut bytes = image();
    put32(&mut bytes, offset(RELOC) + 4, 0); // a block of size 0 never advances
    let pe = PeImage::parse(&bytes).unwrap();
    assert_eq!(pe.relocations().unwrap().filter(Result::is_err).count(), 1);
}

#[test]
fn tls_and_exception_tables_with_bad_entries_are_refused() {
    let mut bytes = image();
    let callbacks = offset(DATA + TLS_CALLBACKS);
    for at in (callbacks..offset(DATA) + 0x1000).step_by(8) {
        let va = BASE + u64::from(text(F_TLS_CALLBACK).0);
        bytes[at..at + 8].copy_from_slice(&va.to_le_bytes());
    }
    assert!(
        PeImage::parse(&bytes).unwrap().tls().is_err(),
        "no terminator"
    );

    let mut bytes = image();
    let tls = offset(DATA + TLS_DIRECTORY);
    bytes[tls + 8..tls + 16].copy_from_slice(&u64::MAX.to_le_bytes()); // template end
    assert!(PeImage::parse(&bytes).unwrap().tls().is_err());

    let mut bytes = image();
    let pdata = offset(PDATA);
    put32(&mut bytes, pdata + 12, 0); // second entry starts before the first
    put32(&mut bytes, pdata + 16, 0x10);
    assert!(PeImage::parse(&bytes).unwrap().exception_table().is_err());

    let mut bytes = image();
    put32(&mut bytes, OPTIONAL_HEADER + 112 + 3 * 8 + 4, 0xFFFF_FFF0); // .pdata size
    assert!(
        PeImage::parse(&bytes).is_err()
            || PeImage::parse(&bytes).unwrap().exception_table().is_err()
    );
}

#[test]
fn no_single_byte_change_in_headers_or_tables_makes_the_parser_panic() {
    let original = image();
    let regions = [
        (0, 0x400),
        (offset(RDATA), 0x880),
        (offset(DATA), 0x120),
        (offset(PDATA), 0x80),
        (offset(RELOC), 0x30),
    ];
    for (start, len) in regions {
        for at in start..start + len {
            for value in [0x00, 0x01, 0x7F, 0x80, 0xFF] {
                let mut bytes = original.clone();
                bytes[at] = value;
                let _ = parse_everything(&bytes);
            }
        }
    }
    assert_eq!(get32(&original, 0x3C), 0x40);
}
