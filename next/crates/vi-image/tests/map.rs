//! Mapping the synthetic image: placement, relocation, protections, the
//! function table, import binding and what dropping the image releases.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed step is a failed test"
)]

mod common;

use common::writer::{OPTIONAL_HEADER, put16, put32};
use common::*;
use vi_image::pe::{ImportSymbol, PeImage, Rva};
use vi_image::{
    ExportAddress, ImageError, MappedImage, Provider, Resolution, Resolver, UnresolvedImport,
};
use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_READONLY, PAGE_READWRITE,
    VirtualQuery,
};

fn map(bytes: &[u8]) -> Result<MappedImage, ImageError> {
    MappedImage::map(&PeImage::parse(bytes).unwrap(), "synthetic.exe")
}

fn query(address: usize) -> MEMORY_BASIC_INFORMATION {
    // SAFETY: an all-zero MEMORY_BASIC_INFORMATION is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: reads the address space's bookkeeping, not `address` itself.
    let written = unsafe {
        VirtualQuery(
            address as *const _,
            &raw mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    assert_ne!(written, 0);
    info
}

#[test]
fn an_image_maps_at_its_free_preferred_base_and_its_code_runs() {
    let image = map(&synthetic_image(base_for(0))).unwrap();
    assert_eq!(image.base() as u64, base_for(0));
    assert!(!image.is_relocated());
    assert_eq!(image.size(), 0x6000);
    assert_eq!(image.entry_point(), image.address_of(text(F_CONST)));
    assert_eq!(function0(&image, text(F_CONST))() & 0xFFFF_FFFF, 42);
    assert_eq!(
        read_u64(&image, DATA + DATA_POINTER),
        base_for(0) + u64::from(TEXT)
    );
    assert_eq!(
        &read_u32(&image, 0).to_le_bytes()[..2],
        b"MZ",
        "headers are mapped"
    );
}

#[test]
fn a_second_mapping_is_relocated_and_its_pointers_follow() {
    let bytes = synthetic_image(base_for(1));
    let first = map(&bytes).unwrap();
    let second = map(&bytes).unwrap();
    assert!(second.is_relocated());
    assert_ne!(first.base(), second.base());
    let expected = second.base() as u64 + u64::from(TEXT);
    assert_eq!(read_u64(&second, DATA + DATA_POINTER), expected);
    assert_eq!(function0(&second, text(F_READ_POINTER))(), expected);
    let cookie = second.base() as u64 + u64::from(DATA + COOKIE);
    assert_eq!(read_u64(&second, RDATA + LOAD_CONFIG + 88), cookie);
    assert_eq!(function0(&first, text(F_CONST))() & 0xFFFF_FFFF, 42);
}

#[test]
fn sections_get_the_protection_their_flags_ask_for() {
    let image = map(&synthetic_image(base_for(2))).unwrap();
    let protection = |rva: u32| query(image.base() + rva as usize).Protect;
    assert_eq!(protection(0), PAGE_READONLY);
    assert_eq!(protection(TEXT), PAGE_EXECUTE_READ);
    assert_eq!(protection(RDATA), PAGE_READONLY);
    assert_eq!(protection(DATA), PAGE_READWRITE);
    assert_eq!(protection(PDATA), PAGE_READONLY);
}

#[test]
fn the_exception_table_is_registered_until_the_image_is_dropped() {
    let image = map(&synthetic_image(base_for(3))).unwrap();
    let pc = (image.base() + (TEXT + F_FAULT) as usize + 2) as u64;
    let mut base = 0;
    // SAFETY: looks up the function table entry covering `pc`.
    let entry = unsafe { RtlLookupFunctionEntry(pc, &raw mut base, std::ptr::null_mut()) };
    assert!(!entry.is_null());
    assert_eq!(base, image.base() as u64);
    // SAFETY: the entry lies in the mapped image's .pdata.
    assert_eq!(unsafe { (*entry).BeginAddress }, TEXT + F_FAULT);
    let start = image.base();
    drop(image);
    // SAFETY: as above.
    let entry = unsafe { RtlLookupFunctionEntry(pc, &raw mut base, std::ptr::null_mut()) };
    assert!(entry.is_null(), "the registration went with the image");
    assert_eq!(
        query(start).State,
        MEM_FREE,
        "the memory went with the image"
    );
}

#[test]
fn a_stripped_image_whose_base_is_taken_is_refused() {
    let mut bytes = synthetic_image(base_for(4));
    let characteristics = 0x44 + 18;
    put16(&mut bytes, characteristics, 0x0023); // RELOCS_STRIPPED
    let _first = map(&bytes).unwrap();
    assert!(matches!(
        map(&bytes),
        Err(ImageError::PreferredBaseTaken { .. })
    ));
}

#[test]
fn an_unsupported_relocation_type_is_refused_when_it_applies() {
    let mut bytes = synthetic_image(base_for(5));
    let reloc = PeImage::parse(&bytes)
        .unwrap()
        .rva_to_offset(Rva(RELOC))
        .unwrap()
        .0 as usize;
    // First entry becomes IMAGE_REL_BASED_HIGHLOW (3).
    bytes[reloc + 8..reloc + 10].copy_from_slice(&0x3000u16.to_le_bytes());
    let _first = map(&bytes).unwrap();
    assert!(matches!(
        map(&bytes),
        Err(ImageError::UnsupportedRelocation { kind: 3, .. })
    ));
}

#[test]
fn small_section_alignment_is_unsupported_for_mapping() {
    let mut bytes = synthetic_image(base_for(6));
    put32(&mut bytes, OPTIONAL_HEADER + 32, 0x200);
    // The parser accepts or refuses it; the mapper never maps it.
    if let Ok(pe) = PeImage::parse(&bytes) {
        assert!(MappedImage::map(&pe, "x").is_err());
    }
}

#[test]
fn binding_writes_every_iat_slot_and_stubs_what_is_unresolved() {
    fn answer(import: &UnresolvedImport, previous: u64) -> u64 {
        assert_eq!(import.dll, DLL_B);
        900 + previous
    }
    let mut image = map(&synthetic_image(base_for(7))).unwrap();
    let report = image.bind_imports(&HostFunctions, answer).unwrap();
    assert_eq!(
        (report.by_name, report.by_ordinal, report.delayed),
        (3, 1, 1)
    );
    assert_eq!((report.host, report.hle, report.title), (3, 0, 0));
    assert_eq!(report.total(), 4);
    assert_eq!(report.resolved(), 3);
    assert_eq!(report.unresolved.len(), 1);
    assert_eq!(report.unresolved[0].iat_slot, Rva(RDATA + IAT_B));
    assert_eq!(function0(&image, text(F_IMPORT_NAME))(), 101);
    assert_eq!(function0(&image, text(F_IMPORT_ORDINAL))(), 102);
    assert_eq!(function0(&image, text(F_DELAYED))(), 103);
    assert_eq!(function0(&image, text(F_UNRESOLVED))(), 900);
    assert_eq!(function0(&image, text(F_UNRESOLVED))(), 901);
    let calls: Vec<_> = image
        .unresolved_calls()
        .map(|(i, n)| (i.symbol.to_string(), n))
        .collect();
    assert_eq!(calls, [(MISSING_IMPORT.to_owned(), 2)]);
    let rdata = query(image.base() + RDATA as usize).Protect;
    assert_eq!(rdata, PAGE_READONLY, "the IAT's protection is restored");
    assert!(matches!(
        image.bind_imports(&HostFunctions, answer),
        Err(ImageError::AlreadyBound)
    ));
}

#[test]
fn a_resolver_that_returns_null_is_an_error() {
    struct Null;
    impl Resolver for Null {
        fn resolve(&self, _: &str, _: &ImportSymbol) -> Resolution {
            Resolution::Found {
                address: 0,
                provider: Provider::Hle,
            }
        }
    }
    let mut image = map(&synthetic_image(base_for(8))).unwrap();
    let result = image.bind_imports(&Null, vi_image::report_and_return_zero);
    assert!(matches!(result, Err(ImageError::NullImport { .. })));
}

#[test]
fn exports_resolve_to_addresses_in_the_mapped_image() {
    let image = map(&synthetic_image(base_for(9))).unwrap();
    let seven = ImportSymbol::Name {
        hint: 0,
        name: "probe_seven".into(),
    };
    let Some(ExportAddress::Address(address)) = image.export(&seven) else {
        panic!("probe_seven is exported");
    };
    // SAFETY: the export is the synthetic `mov eax, 7; ret`.
    let seven = unsafe { std::mem::transmute::<usize, extern "system" fn() -> u32>(address) };
    assert_eq!(seven(), 7);
    assert_eq!(
        image.export(&ImportSymbol::Ordinal(5)),
        Some(ExportAddress::Address(address))
    );
    assert!(matches!(
        image.export(&ImportSymbol::Ordinal(7)),
        Some(ExportAddress::Forward(forward)) if forward.dll == "other"
    ));
    assert_eq!(image.export(&ImportSymbol::Ordinal(6)), None);
}
