//! Properties of the user's own dump, read from `PVI_GAME_DIR` (skipped
//! when it is unset). Only counts are printed and asserted; no name, byte
//! or string of the title is kept or shown.
//!
//! Every top-level `.exe` and `.dll` must parse with all its tables, map,
//! map a second time relocated, and bind: imports from DLLs the dump ships
//! must all be found in those DLLs' exports (by name or ordinal), and the
//! rest must be well-formed.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed step is a failed test"
)]

use std::path::PathBuf;

use vi_image::pe::{ImportSymbol, PeImage, RelocationKind};
use vi_image::{ExportAddress, MappedImage, Resolution, Resolver, report_and_return_zero};

fn game_files() -> Option<Vec<PathBuf>> {
    let folder = std::env::var_os("PVI_GAME_DIR")?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("exe") || e.eq_ignore_ascii_case("dll"))
        })
        .collect();
    files.sort();
    Some(files)
}

fn file_name(path: &std::path::Path) -> String {
    path.file_name()
        .unwrap()
        .to_string_lossy()
        .to_ascii_lowercase()
}

/// Resolves only against the dump's own DLLs, counting what it finds.
struct TitleDlls<'a> {
    dlls: &'a [(String, MappedImage)],
}

impl TitleDlls<'_> {
    fn find(&self, dll: &str) -> Option<&MappedImage> {
        let dll = dll.to_ascii_lowercase();
        self.dlls
            .iter()
            .find(|(name, _)| *name == dll)
            .map(|(_, image)| image)
    }
}

impl Resolver for TitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match self.find(dll).and_then(|image| image.export(symbol)) {
            Some(ExportAddress::Address(address)) => Resolution::Found {
                address,
                provider: vi_image::Provider::Title,
            },
            // A forwarder is found; a later resolver chases it.
            Some(ExportAddress::Forward(_)) => Resolution::Found {
                address: 1,
                provider: vi_image::Provider::Title,
            },
            None => Resolution::Unresolved,
        }
    }
}

fn check_tables(index: usize, pe: &PeImage<'_>) {
    assert!(!pe.sections().is_empty(), "file {index}: sections");
    let imports = pe.imports().unwrap();
    let delayed = pe.delay_imports().unwrap();
    let exports = pe.exports().unwrap();
    let relocations = pe.relocations().unwrap().map(Result::unwrap).count();
    let tls = pe.tls().unwrap();
    let pdata = pe.exception_table().unwrap().map_or(0, |t| t.count);
    pe.load_config().unwrap();
    let codeview = pe.codeview().unwrap().is_some();
    let count = |modules: &[vi_image::pe::ImportModule]| -> usize {
        modules.iter().map(|m| m.imports.len()).sum()
    };
    eprintln!(
        "file {index}: {} sections, {} imports ({} delayed), {} exports, {relocations} relocations, \
         TLS {}, {pdata} runtime functions, CodeView {codeview}",
        pe.sections().len(),
        count(&imports),
        count(&delayed),
        exports.len(),
        tls.is_some(),
    );
}

/// Checks that every `DIR64` target of `moved` differs from `first` by the
/// distance between the two bases; returns how many were compared.
fn check_relocations(
    index: usize,
    pe: &PeImage<'_>,
    first: &MappedImage,
    moved: &MappedImage,
) -> usize {
    let delta = (moved.base() as u64).wrapping_sub(first.base() as u64);
    let readable = |rva: u32| {
        pe.sections()
            .iter()
            .find(|s| rva >= s.rva.0 && rva - s.rva.0 < s.virtual_size)
            .is_some_and(vi_image::pe::Section::is_readable)
    };
    let mut compared = 0;
    for relocation in pe.relocations().unwrap().map(Result::unwrap) {
        if relocation.kind != RelocationKind::Dir64 || !readable(relocation.rva.0) {
            continue;
        }
        let read = |image: &MappedImage| {
            let address = image.address_of(relocation.rva).unwrap();
            // SAFETY: the target is inside a readable section of the image.
            unsafe { std::ptr::read_unaligned(address as *const u64) }
        };
        assert_eq!(read(moved).wrapping_sub(read(first)), delta, "file {index}");
        compared += 1;
    }
    compared
}

#[test]
fn every_image_of_the_dump_parses_maps_relocates_and_binds() {
    let Some(files) = game_files() else {
        eprintln!("PVI_GAME_DIR is unset; skipped");
        return;
    };
    assert!(!files.is_empty());
    let contents: Vec<(String, Vec<u8>)> = files
        .iter()
        .map(|path| (file_name(path), std::fs::read(path).unwrap()))
        .collect();
    // One set of DLLs answers lookups; every image of the other set is bound.
    let mut exporters = Vec::new();
    let mut images = Vec::new();
    for (index, (name, bytes)) in contents.iter().enumerate() {
        let pe = PeImage::parse(bytes).unwrap_or_else(|e| panic!("file {index}: {e}"));
        check_tables(index, &pe);
        let image = MappedImage::map(&pe, name).unwrap_or_else(|e| panic!("file {index}: {e}"));
        let moved = MappedImage::map(&pe, name).unwrap_or_else(|e| panic!("file {index}: {e}"));
        assert!(
            moved.is_relocated(),
            "file {index}: the second mapping is relocated"
        );
        let compared = check_relocations(index, &pe, &image, &moved);
        eprintln!("file {index}: {compared} relocated pointers moved by the base delta");
        if let Some(tls) = image.tls_report() {
            eprintln!("file {index}: {} TLS loads patched", tls.patched_loads);
        }
        if pe.info().is_dll() {
            exporters.push((name.clone(), moved));
        }
        images.push((index, image));
    }
    let resolver = TitleDlls { dlls: &exporters };
    let shipped = |dll: &str| resolver.find(dll).is_some();
    for (index, image) in &mut images {
        bind_and_check(*index, image, &resolver, &shipped);
    }
    eprintln!("{} images, {} of them DLLs", images.len(), exporters.len());
}

fn bind_and_check(
    index: usize,
    image: &mut MappedImage,
    resolver: &TitleDlls<'_>,
    shipped: &dyn Fn(&str) -> bool,
) {
    let report = image
        .bind_imports(resolver, report_and_return_zero)
        .unwrap();
    let from_shipped = report.unresolved.iter().filter(|u| shipped(&u.dll)).count();
    eprintln!(
        "file {index}: {} imports, {} by ordinal, {} found in shipped DLLs, {} from other DLLs, \
         {from_shipped} missing from shipped DLLs",
        report.total(),
        report.by_ordinal,
        report.title,
        report.unresolved.len() - from_shipped,
    );
    assert_eq!(report.total(), report.resolved() + report.unresolved.len());
    assert_eq!(
        from_shipped, 0,
        "file {index}: imports missing from the shipped DLLs"
    );
}
