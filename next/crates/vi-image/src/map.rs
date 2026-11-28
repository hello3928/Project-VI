//! Mapping a parsed image into this process by hand, the way the OS loader
//! would, without running any of it.
//!
//! [`MappedImage::map`] commits the image's address range at its preferred
//! base if that is free (anywhere else if it is relocatable), copies the
//! headers and sections, applies the base relocations (`DIR64` and
//! `ABSOLUTE`; anything else is refused), sets up static TLS (see `tls`),
//! gives each section the protection its flags ask for and registers the
//! exception table with `RtlAddFunctionTable`, so the title's SEH and C++
//! exceptions unwind through it. Every table is parsed before any memory is
//! committed, so a malformed image fails without side effects.
//!
//! The [`MappedImage`] owns all of it: dropping it removes the function
//! table and frees the image, its TLS slot and thunks and its import stubs.
//! Title code must not run, and no pointer into the image may be used,
//! after that.

use std::ptr::NonNull;

use windows_sys::Win32::Foundation::HANDLE;

use crate::bind::{self, BindReport, Resolver, SlotValue};
use crate::os::{FunctionTable, PAGE_SIZE, Protection, Region};
use crate::pe::reader::widen;
use crate::pe::{
    ExceptionTable, ExportTarget, Exports, Forward, ImageInfo, ImportModule, ImportSymbol, PeImage,
    RelocationKind, Rva, Section,
};
use crate::stubs::{StubTable, UnresolvedHandler, UnresolvedImport};
use crate::tls::{StaticTls, ThreadTls, TlsAttach, TlsReport};
use crate::{ImageError, PeError};

/// Largest image mapped. It keeps every site of the image within `rel32`
/// reach of TLS thunks placed up to 512 MiB away.
pub const MAX_IMAGE_SIZE: u32 = 1 << 30;

/// Where an export leads, in this process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportAddress<'a> {
    /// Its address in the mapped image.
    Address(usize),
    /// Forwarded to another DLL, which the caller resolves.
    Forward(&'a Forward),
}

/// A page range of the image with one protection.
#[derive(Debug, Clone, Copy)]
struct Span {
    start: u32,
    end: u32,
    protection: Protection,
}

/// An image mapped into this process. See the module documentation.
#[derive(Debug)]
pub struct MappedImage {
    /// Held for its `Drop`, which removes the registration before the
    /// memory it points into is freed (fields drop in declaration order).
    _function_table: Option<FunctionTable>,
    stubs: Option<StubTable>,
    tls: Option<StaticTls>,
    image: Region,
    name: String,
    info: ImageInfo,
    sections: Vec<Section>,
    imports: Vec<ImportModule>,
    exports: Exports,
    spans: Vec<Span>,
    bound: bool,
}

impl MappedImage {
    /// Maps the image `pe` describes; `name` names it in logs and crash
    /// reports (its file name, say).
    ///
    /// # Errors
    /// [`ImageError`] when the image is malformed, cannot be placed or
    /// relocated, or a system call fails.
    pub fn map(pe: &PeImage<'_>, name: &str) -> Result<Self, ImageError> {
        let info = pe.info().clone();
        check_mappable(&info)?;
        let mut imports = pe.imports()?;
        imports.extend(pe.delay_imports()?);
        let exports = pe.exports()?;
        let tls_directory = pe.tls()?;
        let exception_table = pe.exception_table()?;
        let mut image = reserve(pe)?;
        copy_image(&mut image, pe)?;
        let delta = (image.base() as u64).wrapping_sub(info.image_base.0);
        if delta != 0 {
            relocate(&mut image, pe, delta)?;
        }
        let tls = tls_directory
            .map(|directory| StaticTls::install(&mut image, pe, &directory))
            .transpose()?;
        let spans = spans(pe);
        for span in &spans {
            image.protect(
                widen(span.start),
                widen(span.end - span.start),
                span.protection,
            )?;
        }
        image.flush_instructions();
        let function_table = exception_table
            .filter(|table| table.count > 0)
            .map(|table| register_function_table(&image, table))
            .transpose()?;
        tracing::info!(
            image = name,
            base = format_args!("{:#x}", image.base()),
            preferred = format_args!("{:#x}", info.image_base.0),
            tls_loads = tls.as_ref().map_or(0, |tls| tls.report().patched_loads),
            "image mapped"
        );
        Ok(Self {
            _function_table: function_table,
            stubs: None,
            tls,
            image,
            name: name.to_owned(),
            info,
            sections: pe.sections().to_vec(),
            imports,
            exports,
            spans,
            bound: false,
        })
    }

    /// Where the image starts.
    #[must_use]
    pub fn base(&self) -> usize {
        self.image.base()
    }

    /// Bytes of address space it occupies.
    #[must_use]
    pub fn size(&self) -> usize {
        widen(self.info.size_of_image)
    }

    /// The name given to [`Self::map`].
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The NT headers' facts.
    #[must_use]
    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// The section table.
    #[must_use]
    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    /// Imports, regular then delay-load, module by module.
    #[must_use]
    pub fn imports(&self) -> &[ImportModule] {
        &self.imports
    }

    /// The export table.
    #[must_use]
    pub fn exports(&self) -> &Exports {
        &self.exports
    }

    /// Whether the image is away from its preferred base.
    #[must_use]
    pub fn is_relocated(&self) -> bool {
        self.base() as u64 != self.info.image_base.0
    }

    /// Whether `address` is inside the image.
    #[must_use]
    pub fn contains(&self, address: usize) -> bool {
        address
            .checked_sub(self.base())
            .is_some_and(|offset| offset < self.size())
    }

    /// The address of `rva`, if it is inside the image.
    #[must_use]
    pub fn address_of(&self, rva: Rva) -> Option<usize> {
        (widen(rva.0) < self.size()).then(|| self.base() + widen(rva.0))
    }

    /// The entry point's address, if the image has one.
    #[must_use]
    pub fn entry_point(&self) -> Option<usize> {
        self.info.entry_point.and_then(|rva| self.address_of(rva))
    }

    /// Where the export an import asks for leads.
    #[must_use]
    pub fn export(&self, symbol: &ImportSymbol) -> Option<ExportAddress<'_>> {
        match self.exports.find(symbol)? {
            ExportTarget::Rva(rva) => self.address_of(*rva).map(ExportAddress::Address),
            ExportTarget::Forward(forward) => Some(ExportAddress::Forward(forward)),
        }
    }

    /// What setting up static TLS did, if the image has a TLS directory.
    #[must_use]
    pub fn tls_report(&self) -> Option<TlsReport> {
        self.tls.as_ref().map(StaticTls::report)
    }

    /// Each unresolved import with the number of calls its stub has had.
    pub fn unresolved_calls(&self) -> impl Iterator<Item = (&UnresolvedImport, u64)> {
        self.stubs.iter().flat_map(|stubs| {
            let calls = (0..stubs.imports().len()).map(|index| stubs.calls(index));
            stubs.imports().iter().zip(calls)
        })
    }

    /// Fills every IAT slot through `resolver`; unresolved imports get a
    /// stub that calls `handler`. Binding happens once per image.
    ///
    /// # Errors
    /// [`ImageError::AlreadyBound`] on a second call; [`ImageError`] when a
    /// resolver returns a null address or a system call fails.
    pub fn bind_imports(
        &mut self,
        resolver: &dyn Resolver,
        handler: UnresolvedHandler,
    ) -> Result<BindReport, ImageError> {
        if self.bound {
            return Err(ImageError::AlreadyBound);
        }
        let (plan, report) = bind::plan(&self.imports, resolver)?;
        let stubs = StubTable::build(report.unresolved.clone(), handler)?;
        let mut slots = Vec::with_capacity(plan.len());
        for (rva, value) in plan {
            let address = match value {
                SlotValue::Address(address) => Some(address),
                SlotValue::Stub(index) => stubs.as_ref().and_then(|stubs| stubs.address(index)),
            };
            let address = address.ok_or(ImageError::Pe(PeError::Malformed {
                what: "import stub index",
            }))?;
            slots.push((rva, address as u64));
        }
        slots.sort_unstable_by_key(|&(rva, _)| rva);
        self.write_slots(&slots)?;
        self.stubs = stubs;
        self.bound = true;
        tracing::info!(
            image = self.name,
            hle = report.hle,
            host = report.host,
            title = report.title,
            unresolved = report.unresolved.len(),
            "imports bound"
        );
        Ok(report)
    }

    /// Writes sorted `(slot, value)` pairs, one protection change per run.
    fn write_slots(&mut self, slots: &[(Rva, u64)]) -> Result<(), ImageError> {
        let ranges: Vec<(u32, u32)> = self.spans.iter().map(|s| (s.start, s.end)).collect();
        let runs = bind::runs(slots, &ranges);
        let covered: usize = runs.iter().map(|&(_, count, _)| count).sum();
        if covered != slots.len() {
            return Err(ImageError::Pe(PeError::Malformed {
                what: "IAT slot outside the mapped sections",
            }));
        }
        let mut bytes = Vec::new();
        for (first, count, span) in runs {
            let (Some(run), Some(span)) = (slots.get(first..first + count), self.spans.get(span))
            else {
                continue;
            };
            bytes.clear();
            bytes.extend(run.iter().flat_map(|&(_, value)| value.to_le_bytes()));
            let offset = run.first().map_or(0, |&(rva, _)| widen(rva.0));
            self.image.write(offset, &bytes, span.protection)?;
        }
        Ok(())
    }

    /// Gives the calling thread the image's static TLS and runs its TLS
    /// callbacks with the attach reason; the guard's drop detaches. For an
    /// image without TLS the guard does nothing.
    ///
    /// # Errors
    /// [`ImageError::AlreadyAttached`] when the thread already is.
    ///
    /// # Safety
    /// Runs title code: the image's imports are bound, and whatever its
    /// callbacks rely on is in place.
    pub unsafe fn attach_thread(&self, attach: TlsAttach) -> Result<ThreadTls<'_>, ImageError> {
        match &self.tls {
            // SAFETY: forwarded from the caller.
            Some(tls) => unsafe { tls.attach(attach) },
            None => Ok(ThreadTls::none(attach)),
        }
    }

    /// As [`Self::attach_thread`], for the rest of the calling thread's
    /// life: no guard detaches it, its callbacks never hear the detach and
    /// its block goes once the thread has ended (or with the image). For a
    /// DLL loaded at run time, attached on the thread that loads it. Does
    /// nothing for an image without static TLS.
    ///
    /// # Errors
    /// [`ImageError::AlreadyAttached`] when the thread already is.
    ///
    /// # Safety
    /// As [`Self::attach_thread`], and the image stays mapped while the
    /// thread runs its code.
    pub unsafe fn attach_thread_for_life(&self, attach: TlsAttach) -> Result<(), ImageError> {
        match &self.tls {
            // SAFETY: forwarded from the caller.
            Some(tls) => unsafe { tls.attach_for_life(attach) },
            None => Ok(()),
        }
    }

    /// Gives another running thread of this process (`thread`, its id, and
    /// `handle`, a handle to it) a TLS block copied from the image's
    /// template, without running callbacks: what the OS loader does for the
    /// threads that already run when it loads a DLL at run time. Returns
    /// whether the image has static TLS.
    ///
    /// # Errors
    /// [`ImageError::AlreadyAttached`] if the thread has a block of the
    /// image; [`ImageError::Os`] if its TEB cannot be found or the image's
    /// slot is past the thread's inline slots and it has no expansion
    /// array yet.
    pub fn give_thread_tls(&self, thread: u32, handle: HANDLE) -> Result<bool, ImageError> {
        match &self.tls {
            Some(tls) => tls.give(thread, handle).map(|()| true),
            None => Ok(false),
        }
    }

    /// Threads that hold a block of the image's static TLS now, including
    /// any that ended without detaching; 0 for an image without static TLS.
    #[must_use]
    pub fn tls_threads(&self) -> usize {
        self.tls.as_ref().map_or(0, StaticTls::blocks)
    }

    /// Calls the DLL's entry point (`DllMain`) with `reason`, as the
    /// loader does; `reserved` is its third argument (non-zero for a
    /// process that is ending). `None` for an executable or a DLL without
    /// an entry point, else whether it returned `TRUE`.
    ///
    /// # Safety
    /// Runs title code: the image's imports are bound, the DLLs it depends
    /// on are initialised, and the calling thread is attached to the
    /// static TLS of every image ([`Self::attach_thread`]).
    pub unsafe fn call_dll_main(&self, reason: DllReason, reserved: usize) -> Option<bool> {
        type DllMain = unsafe extern "system" fn(usize, u32, usize) -> i32;
        if !self.info.is_dll() {
            return None;
        }
        let entry = self.entry_point()?;
        // SAFETY: the entry point of a mapped DLL has the `DllMain` signature.
        let main = unsafe { std::mem::transmute::<usize, DllMain>(entry) };
        // SAFETY: forwarded from the caller; arguments as the loader passes them.
        Some(unsafe { main(self.base(), reason as u32, reserved) } != 0)
    }

    /// Calls the executable's entry point on the calling thread, as the OS
    /// starts a process, and returns what it returns. `None` for a DLL or
    /// an image without an entry point.
    ///
    /// # Safety
    /// As [`Self::call_dll_main`]: the title starts running.
    pub unsafe fn call_entry_point(&self) -> Option<u32> {
        type Entry = unsafe extern "system" fn(usize) -> u32;
        if self.info.is_dll() {
            return None;
        }
        let entry = self.entry_point()?;
        // SAFETY: an executable's entry point takes one pointer-sized
        // argument (the PEB, which C runtimes ignore) and returns the exit code.
        let main = unsafe { std::mem::transmute::<usize, Entry>(entry) };
        // SAFETY: forwarded from the caller.
        Some(unsafe { main(0) })
    }
}

/// Why a DLL's entry point is called (`fdwReason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DllReason {
    /// `DLL_PROCESS_DETACH`.
    ProcessDetach = 0,
    /// `DLL_PROCESS_ATTACH`.
    ProcessAttach = 1,
    /// `DLL_THREAD_ATTACH`.
    ThreadAttach = 2,
    /// `DLL_THREAD_DETACH`.
    ThreadDetach = 3,
}

fn check_mappable(info: &ImageInfo) -> Result<(), ImageError> {
    if widen(info.section_alignment) < PAGE_SIZE {
        return Err(ImageError::Pe(PeError::Unsupported {
            what: "section alignment below the page size",
        }));
    }
    if info.size_of_image > MAX_IMAGE_SIZE {
        return Err(ImageError::TooMany {
            what: "image bytes",
            max: widen(MAX_IMAGE_SIZE),
        });
    }
    Ok(())
}

fn reserve(pe: &PeImage<'_>) -> Result<Region, ImageError> {
    let info = pe.info();
    let size = widen(info.size_of_image).next_multiple_of(PAGE_SIZE);
    let preferred = usize::try_from(info.image_base.0).ok();
    if let Some(region) = preferred.and_then(|base| Region::commit_at(base, size)) {
        return Ok(region);
    }
    if !pe.is_relocatable() {
        return Err(ImageError::PreferredBaseTaken {
            base: info.image_base.0,
        });
    }
    Region::commit(size)
}

fn copy_image(image: &mut Region, pe: &PeImage<'_>) -> Result<(), ImageError> {
    let data = pe.bytes();
    let bytes = image.bytes_mut();
    let headers = widen(pe.info().size_of_headers);
    copy(bytes, 0, data, 0, headers, "headers")?;
    for section in pe.sections() {
        let len = widen(section.file_backed_size());
        let from = widen(section.raw_offset.0);
        copy(bytes, widen(section.rva.0), data, from, len, "section")?;
    }
    Ok(())
}

fn copy(
    to: &mut [u8],
    at: usize,
    from: &[u8],
    start: usize,
    len: usize,
    what: &'static str,
) -> Result<(), ImageError> {
    let source = from.get(start..start.saturating_add(len));
    let target = to.get_mut(at..at.saturating_add(len));
    let (Some(source), Some(target)) = (source, target) else {
        return Err(ImageError::Pe(PeError::Truncated { what }));
    };
    target.copy_from_slice(source);
    Ok(())
}

fn relocate(image: &mut Region, pe: &PeImage<'_>, delta: u64) -> Result<(), ImageError> {
    let bytes = image.bytes_mut();
    for relocation in pe.relocations()? {
        let relocation = relocation?;
        match relocation.kind {
            RelocationKind::Absolute => {}
            RelocationKind::Dir64 => {
                let at = widen(relocation.rva.0);
                let target = bytes.get_mut(at..at + 8).ok_or(PeError::OutOfBounds {
                    what: "base relocation target",
                    rva: relocation.rva.0,
                })?;
                let mut value = [0; 8];
                value.copy_from_slice(target);
                let moved = u64::from_le_bytes(value).wrapping_add(delta);
                target.copy_from_slice(&moved.to_le_bytes());
            }
            RelocationKind::Other(kind) => {
                return Err(ImageError::UnsupportedRelocation {
                    rva: relocation.rva.0,
                    kind,
                });
            }
        }
    }
    Ok(())
}

/// The image's pages and their protections: the headers read-only, each
/// section as its flags say, and anything between them read-only.
fn spans(pe: &PeImage<'_>) -> Vec<Span> {
    let info = pe.info();
    let page = |value: u32| value.next_multiple_of(info.section_alignment);
    let mut spans = Vec::with_capacity(pe.sections().len() * 2 + 1);
    let mut covered = 0;
    let mut push = |start: u32, end: u32, protection| {
        if end > start {
            spans.push(Span {
                start,
                end,
                protection,
            });
        }
    };
    push(0, page(info.size_of_headers), Protection::ReadOnly);
    covered = covered.max(page(info.size_of_headers));
    for section in pe.sections() {
        let start = section.rva.0;
        push(covered, start, Protection::ReadOnly);
        let end = page(start + section.virtual_size);
        let protection = Protection::of(
            section.is_readable(),
            section.is_writable(),
            section.is_executable(),
        );
        push(start.max(covered), end, protection);
        covered = covered.max(end);
    }
    push(covered, page(info.size_of_image), Protection::ReadOnly);
    spans
}

fn register_function_table(
    image: &Region,
    table: ExceptionTable,
) -> Result<FunctionTable, ImageError> {
    let address = image.base() + widen(table.rva.0);
    let entries = NonNull::new(address as *mut _).ok_or(ImageError::Os {
        call: "RtlAddFunctionTable",
        code: 0,
    })?;
    // SAFETY: the table lies inside the image (the parser checked its
    // entries), was copied there, is read-only now and stays mapped until
    // after the registration is removed (field order of `MappedImage`).
    unsafe { FunctionTable::register(entries, table.count, image.base()) }
}
