//! `pvi-next run`: maps the title executable and the DLLs it ships, and
//! binds every import (milestone M1); with `--execute` the title then runs
//! (`execute`, milestone M3).
//!
//! An import goes, in order, to our implementation or an allowed host
//! function (`vi_hle::HleResolver`), to our D3D12.X (`vi_gpu::xbox`), then
//! to an export of a DLL the title ships beside its executable. A DLL counts as the title's when a file of
//! its name is in the executable's folder and `vi-hle` serves none of the
//! imports naming it. What nobody provides gets a reporting stub, which
//! returns zero or ends the title (`--unimplemented`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use vi_hle::{HleResolver, HostPolicy};
use vi_image::pe::{ImportSymbol, PeImage};
use vi_image::{
    BindReport, ExportAddress, MappedImage, Provider, Resolution, Resolver, UnresolvedHandler,
};

/// Most DLLs a title may ship and use; more is refused.
pub const MAX_TITLE_DLLS: usize = 32;

/// Most entries read from the executable's folder.
pub const MAX_FOLDER_ENTRIES: usize = 4096;

/// Most unresolved DLLs listed in the report.
const LISTED_DLLS: usize = 20;

/// The title's DLLs other than the one being bound: the ones before it
/// and the ones after it in the mapped list.
struct TitleDlls<'a> {
    parts: [&'a [MappedImage]; 2],
}

impl TitleDlls<'_> {
    fn find(&self, dll: &str) -> Option<&MappedImage> {
        self.parts
            .iter()
            .flat_map(|part| part.iter())
            .find(|image| image.name().eq_ignore_ascii_case(dll))
    }
}

impl Resolver for TitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match self.find(dll).and_then(|image| image.export(symbol)) {
            Some(ExportAddress::Address(address)) => Resolution::Found {
                address,
                provider: Provider::Title,
            },
            // Forwarders are not chased yet: the import gets a stub.
            Some(ExportAddress::Forward(_)) | None => Resolution::Unresolved,
        }
    }
}

/// Our D3D12.X exports (`d3d12_xs.dll`), by name.
pub(crate) fn gpu_export(dll: &str, symbol: &ImportSymbol) -> Resolution {
    let ImportSymbol::Name { name, .. } = symbol else {
        return Resolution::Unresolved;
    };
    vi_gpu::xbox::lookup(dll, name).map_or(Resolution::Unresolved, |export| Resolution::Found {
        address: export.address(),
        provider: Provider::Hle,
    })
}

/// `vi-hle` first, then `vi-gpu`'s D3D12.X, then the title's DLLs.
struct Chain<'a> {
    hle: HleResolver,
    title: TitleDlls<'a>,
}

impl Resolver for Chain<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let resolution = match self.hle.resolve(dll, symbol) {
            Resolution::Unresolved => gpu_export(dll, symbol),
            found @ Resolution::Found { .. } => found,
        };
        match resolution {
            Resolution::Unresolved => self.title.resolve(dll, symbol),
            found @ Resolution::Found { .. } => found,
        }
    }
}

/// The title, mapped and bound: the executable, and the DLLs it ships in
/// initialisation order (dependencies first), each with its file.
pub struct Bound {
    /// The executable and its file.
    pub exe: (MappedImage, PathBuf),
    /// The title's DLLs and their files, dependencies first.
    pub dlls: Vec<(MappedImage, PathBuf)>,
}

/// Maps and binds `exe` and its DLLs, unresolved imports to stubs that
/// call `handler`, and prints what binding did.
///
/// # Errors
/// When a file cannot be read, parsed or mapped, or the title ships more
/// than [`MAX_TITLE_DLLS`] DLLs.
pub fn map_and_bind(
    exe: &Path,
    handler: UnresolvedHandler,
    list_unresolved: bool,
) -> Result<Bound> {
    let folder = exe.parent().context("the executable has no folder")?;
    let files = folder_files(folder)?;
    let hle = HleResolver::new(HostPolicy::DEFAULT);
    let mut title = map_file(exe)?;
    let mut dlls = title_dlls(&title, &files, hle)?;
    let mut reports = Vec::with_capacity(dlls.len() + 1);
    let all = TitleDlls {
        parts: [&dlls, &[]],
    };
    let report = bind(&mut title, &Chain { hle, title: all }, handler)?;
    reports.push((title.name().to_owned(), report));
    for index in 0..dlls.len() {
        let (before, rest) = dlls.split_at_mut(index);
        let Some((image, after)) = rest.split_first_mut() else {
            break;
        };
        let others = TitleDlls {
            parts: [before, after],
        };
        let report = bind(image, &Chain { hle, title: others }, handler)?;
        reports.push((image.name().to_owned(), report));
    }
    print_reports(&title, &reports, list_unresolved);
    let dlls = init_order(dlls)
        .into_iter()
        .map(|image| {
            let path = folder.join(image.name());
            (image, path)
        })
        .collect();
    Ok(Bound {
        exe: (title, exe.to_path_buf()),
        dlls,
    })
}

/// `dlls` in initialisation order: each after the title DLLs it imports.
/// A cycle keeps the discovery order for the DLLs in it.
fn init_order(mut dlls: Vec<MappedImage>) -> Vec<MappedImage> {
    let mut ordered: Vec<MappedImage> = Vec::with_capacity(dlls.len());
    // Each pass places at least one DLL, or ends the walk.
    for _ in 0..=MAX_TITLE_DLLS {
        let ready = dlls.iter().position(|image| {
            image.imports().iter().all(|module| {
                let is_pending = |other: &MappedImage| {
                    !std::ptr::eq(other, image) && other.name().eq_ignore_ascii_case(&module.dll)
                };
                !dlls.iter().any(is_pending)
            })
        });
        match ready {
            Some(at) => ordered.push(dlls.remove(at)),
            None => break,
        }
    }
    ordered.extend(dlls);
    ordered
}

/// Binds `image`'s imports through `resolver`.
fn bind(
    image: &mut MappedImage,
    resolver: &dyn Resolver,
    handler: UnresolvedHandler,
) -> Result<BindReport> {
    image
        .bind_imports(resolver, handler)
        .with_context(|| format!("binding {}", image.name()))
}

/// Reads, parses and maps one image file, named by its file name.
fn map_file(path: &Path) -> Result<MappedImage> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let pe = PeImage::parse(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .context("a file name that is not Unicode")?;
    MappedImage::map(&pe, name).with_context(|| format!("mapping {}", path.display()))
}

/// The files in `folder`, by lower-case name.
fn folder_files(folder: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let mut files = BTreeMap::new();
    let entries =
        std::fs::read_dir(folder).with_context(|| format!("reading {}", folder.display()))?;
    for entry in entries.take(MAX_FOLDER_ENTRIES) {
        let path = entry?.path();
        if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
            files.insert(name.to_ascii_lowercase(), path.clone());
        }
    }
    Ok(files)
}

/// The DLLs the title ships and uses, mapped: those `title` or another of
/// them imports, found in `files`, that `hle` serves nothing from.
fn title_dlls(
    title: &MappedImage,
    files: &BTreeMap<String, PathBuf>,
    hle: HleResolver,
) -> Result<Vec<MappedImage>> {
    let mut mapped: Vec<MappedImage> = Vec::new();
    let mut queue = shipped_imports(title, files, hle);
    // Each pass maps one DLL, so the bound holds the walk to the ceiling.
    for _ in 0..=MAX_TITLE_DLLS {
        let Some(name) = queue.pop() else {
            return Ok(mapped);
        };
        if mapped
            .iter()
            .any(|image| image.name().eq_ignore_ascii_case(&name))
        {
            continue;
        }
        if mapped.len() == MAX_TITLE_DLLS {
            bail!("the title ships more than {MAX_TITLE_DLLS} DLLs it uses");
        }
        let path = files.get(&name).context("a shipped DLL left its folder")?;
        let image = map_file(path)?;
        queue.extend(shipped_imports(&image, files, hle));
        mapped.push(image);
    }
    bail!("the title ships more than {MAX_TITLE_DLLS} DLLs it uses")
}

/// The DLL names `image` imports that are files in `files` and that `hle`
/// resolves none of the imports from.
fn shipped_imports(
    image: &MappedImage,
    files: &BTreeMap<String, PathBuf>,
    hle: HleResolver,
) -> Vec<String> {
    image
        .imports()
        .iter()
        .filter(|module| files.contains_key(&module.dll.to_ascii_lowercase()))
        .filter(|module| {
            module.imports.iter().all(|import| {
                matches!(
                    hle.resolve(&module.dll, &import.symbol),
                    Resolution::Unresolved
                )
            })
        })
        .map(|module| module.dll.to_ascii_lowercase())
        .collect()
}

/// Prints one line per image and, with `list`, the unresolved imports by
/// DLL.
fn print_reports(title: &MappedImage, reports: &[(String, BindReport)], list: bool) {
    println!("mapped         {} at {:#x}", title.name(), title.base());
    let mut missing: BTreeMap<String, usize> = BTreeMap::new();
    for (name, report) in reports {
        println!(
            "bound          {name}: {} imports, {} hle, {} host, {} title, {} unresolved",
            report.total(),
            report.hle,
            report.host,
            report.title,
            report.unresolved.len()
        );
        for import in &report.unresolved {
            *missing.entry(import.dll.to_ascii_lowercase()).or_default() += 1;
        }
    }
    let unresolved: usize = missing.values().sum();
    println!(
        "unresolved     {unresolved} imports from {} DLLs",
        missing.len()
    );
    if list {
        let mut by_count: Vec<_> = missing.into_iter().collect();
        by_count.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (dll, count) in by_count.into_iter().take(LISTED_DLLS) {
            println!("  {count:>5}  {dll}");
        }
    }
}
