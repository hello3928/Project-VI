//! Modules: the title's own images and the console's DLLs, as the loader
//! calls (`GetModuleHandle`, `GetModuleFileName`, `GetProcAddress`,
//! `LoadLibrary`, `FreeLibrary`) see them.
//!
//! **The console's contract.** `GetModuleHandle(NULL)` is the executable;
//! a module's file name is where it was loaded from; `GetProcAddress`
//! finds a module's export by name or ordinal; `LoadLibrary` gives a
//! loaded module or loads one, and the console's own DLLs are always
//! loaded.
//!
//! **What we do.** The title's images are mapped by hand, so the host's
//! loader knows none of them, and our executable is not the title's.
//! These calls answer from the title's images ([`super::TitleImages`])
//! first: by base, by file name, by export. The console's own DLLs, which
//! our table serves and the host does not have (`xmem`, the audio and
//! input DLLs, ...), are pseudo modules: a handle of ours that
//! `GetProcAddress` answers from the table. Every other module is the
//! host's, but `GetProcAddress` on it still goes through our table first,
//! so the title reaches our functions however it asks. `LoadLibrary` of a
//! host DLL loads from System32 only, as import binding does, and only DLLs
//! the [`HostPolicy`] allows; a title DLL in the executable's folder that
//! nothing imports is mapped then ([`super::late`]), and `FreeLibrary`
//! unloads it after its last reference; anything else fails with
//! `ERROR_MOD_NOT_FOUND`, logged.
//!
//! **What is unknown.** The flags of `LoadLibraryEx`; they are ignored, and
//! every load searches as above.

use std::path::Path;

use vi_core::RateLimited;
use vi_image::ExportAddress;
use vi_image::pe::ImportSymbol;
use windows_sys::Win32::Foundation::{
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, ERROR_MOD_NOT_FOUND, ERROR_PROC_NOT_FOUND,
    ERROR_SUCCESS, FreeLibrary, HMODULE,
};
use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetModuleHandleW, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32,
    LoadLibraryExW,
};
use windows_sys::core::BOOL;

use crate::boundary::{TRUE, TitleStr, fail, guard, set_last_error};
use crate::host::HostPolicy;
use crate::registry::{self, Group, Resolution, Symbol, TABLE};
use crate::runtime::runtime;

/// The console-only groups, which are pseudo modules here.
const PSEUDO_GROUPS: [Group; 9] = [
    Group::AcpHal,
    Group::Chad,
    Group::GameInput,
    Group::Memory,
    Group::Rpcrt4,
    Group::Xapu,
    Group::Xcrdapi,
    Group::Xg,
    Group::XGameRuntime,
];

/// What a pseudo module's handle points at: zeroed memory, so a title that
/// reads its "headers" reads zeros rather than faulting.
static PSEUDO_MODULES: [[u64; 8]; PSEUDO_GROUPS.len()] = [[0; 8]; PSEUDO_GROUPS.len()];

/// A `LoadLibrary` refused.
static REFUSED: RateLimited = RateLimited::new("the title asked to load a DLL it cannot have");

/// A module the title names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Module {
    /// A title image, by base.
    Title(usize),
    /// A console DLL our table serves.
    Pseudo(Group),
    /// The host's.
    Host(HMODULE),
}

/// The pseudo handle of `group`, if it is one.
fn pseudo_handle(group: Group) -> Option<usize> {
    let at = PSEUDO_GROUPS.iter().position(|&g| g == group)?;
    PSEUDO_MODULES.get(at).map(|slot| slot.as_ptr() as usize)
}

/// The group whose pseudo handle `handle` is.
fn pseudo_group(handle: usize) -> Option<Group> {
    PSEUDO_MODULES
        .iter()
        .position(|slot| slot.as_ptr() as usize == handle)
        .and_then(|at| PSEUDO_GROUPS.get(at).copied())
}

/// The file name in `path` (after the last separator), with `.dll` added
/// when it has no extension, as the loader reads module names.
fn module_file(path: &str) -> String {
    let file = path.rsplit(['\\', '/']).next().unwrap_or(path);
    if let Some(stem) = file.strip_suffix('.') {
        stem.to_owned()
    } else if file.contains('.') {
        file.to_owned()
    } else {
        format!("{file}.dll")
    }
}

/// The module called `name` the title can have without loading anything.
fn loaded(name: &str) -> Option<Module> {
    let file = module_file(name);
    if let Some(images) = runtime().title_images()
        && let Some(base) = images.base_of_file(&file)
    {
        return Some(Module::Title(base));
    }
    Group::of(&file)
        .filter(|group| PSEUDO_GROUPS.contains(group))
        .map(Module::Pseudo)
}

/// What a module handle from the title names.
fn of_handle(handle: HMODULE) -> Module {
    let address = handle as usize;
    if let Some(group) = pseudo_group(address) {
        return Module::Pseudo(group);
    }
    match runtime().title_images() {
        Some(images) if address == 0 => Module::Title(images.exe().base()),
        Some(images) if images.has_base(address) => Module::Title(address),
        _ => Module::Host(handle),
    }
}

fn to_handle(module: Module) -> HMODULE {
    match module {
        Module::Title(base) => base as HMODULE,
        Module::Pseudo(group) => pseudo_handle(group).unwrap_or(0) as HMODULE,
        Module::Host(handle) => handle,
    }
}

/// A module name from the title, wide or narrow, as text.
fn name_text(units: Option<Vec<u16>>) -> Option<String> {
    units.map(|units| String::from_utf16_lossy(&units))
}

/// The title's wide string, copied; `Err` for an unterminated one.
///
/// # Safety
///
/// `text` is null or a NUL-terminated wide string.
unsafe fn read_wide(text: *const u16) -> Result<Option<Vec<u16>>, ()> {
    // SAFETY: the caller's promise.
    let text = unsafe { TitleStr::wide(text) };
    text.read().map(|t| t.map(<[u16]>::to_vec)).map_err(|_| ())
}

/// The title's narrow string, widened; `Err` for an unterminated one.
///
/// # Safety
///
/// `text` is null or a NUL-terminated string.
unsafe fn read_narrow(text: *const u8) -> Result<Option<Vec<u16>>, ()> {
    // SAFETY: the caller's promise.
    let text = unsafe { TitleStr::narrow(text) };
    text.read()
        .map(|t| t.map(|bytes| bytes.iter().map(|&b| u16::from(b)).collect()))
        .map_err(|_| ())
}

/// `GetModuleHandle` for a name already read.
fn module_handle(name: Option<Vec<u16>>) -> HMODULE {
    let Some(text) = name_text(name.clone()) else {
        return to_handle(of_handle(std::ptr::null_mut()));
    };
    if let Some(module) = loaded(&text) {
        return to_handle(module);
    }
    let wide: Vec<u16> = name.unwrap_or_default().into_iter().chain([0]).collect();
    // SAFETY: a NUL-terminated copy of the title's name.
    unsafe { GetModuleHandleW(wide.as_ptr()) }
}

/// `GetModuleHandleW(LPCWSTR)`.
///
/// # Safety
///
/// `name` is null or a NUL-terminated wide string.
pub(crate) unsafe extern "system" fn get_module_handle_w(name: *const u16) -> HMODULE {
    guard("GetModuleHandleW", std::ptr::null_mut(), || {
        // SAFETY: the caller's promise.
        match unsafe { read_wide(name) } {
            Ok(name) => module_handle(name),
            Err(()) => fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut()),
        }
    })
}

/// `GetModuleHandleA(LPCSTR)`.
///
/// # Safety
///
/// `name` is null or a NUL-terminated string.
pub(crate) unsafe extern "system" fn get_module_handle_a(name: *const u8) -> HMODULE {
    guard("GetModuleHandleA", std::ptr::null_mut(), || {
        // SAFETY: the caller's promise.
        match unsafe { read_narrow(name) } {
            Ok(name) => module_handle(name),
            Err(()) => fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut()),
        }
    })
}

/// The file `module` was loaded from, wide, without a terminator.
fn module_path(module: HMODULE) -> Option<Vec<u16>> {
    let images = runtime().title_images();
    match of_handle(module) {
        Module::Title(base) => images
            .as_ref()
            .and_then(|images| images.path_at(base))
            .map(|path| path.as_os_str().to_string_lossy().encode_utf16().collect()),
        Module::Pseudo(group) => {
            let system = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".into());
            let path = format!(r"{system}\System32\{}", group.host_dll());
            Some(path.encode_utf16().collect())
        }
        Module::Host(_) => None,
    }
}

/// Copies `path` into the title's buffer of `size` units as
/// `GetModuleFileName` does: cut to fit and terminated, returning `size`
/// with `ERROR_INSUFFICIENT_BUFFER` when it does not fit.
///
/// # Safety
///
/// `buffer` is writable for `size` units of `T`.
unsafe fn copy_path<T: Copy>(path: &[T], buffer: *mut T, size: u32, nul: T) -> u32 {
    let room = usize::try_from(size).unwrap_or(0);
    if room == 0 || buffer.is_null() {
        return fail(ERROR_INSUFFICIENT_BUFFER, 0);
    }
    let fits = path.len() < room;
    let len = path.len().min(room - 1);
    // SAFETY: `len + 1 <= room` units, writable by the caller's promise.
    unsafe { std::ptr::copy_nonoverlapping(path.as_ptr(), buffer, len) };
    // SAFETY: as above: unit `len` is the last of the `room`.
    unsafe { buffer.wrapping_add(len).write(nul) };
    if fits {
        set_last_error(ERROR_SUCCESS);
        u32::try_from(len).unwrap_or(size)
    } else {
        fail(ERROR_INSUFFICIENT_BUFFER, size)
    }
}

/// `GetModuleFileNameW(HMODULE, LPWSTR, DWORD)`.
///
/// # Safety
///
/// `buffer` is writable for `size` units.
pub(crate) unsafe extern "system" fn get_module_file_name_w(
    module: HMODULE,
    buffer: *mut u16,
    size: u32,
) -> u32 {
    guard("GetModuleFileNameW", 0, || match module_path(module) {
        // SAFETY: the caller's buffer.
        Some(path) => unsafe { copy_path(&path, buffer, size, 0) },
        // SAFETY: as above, for the host's module.
        None => unsafe { GetModuleFileNameW(module, buffer, size) },
    })
}

/// `GetModuleFileNameA(HMODULE, LPSTR, DWORD)`: as the wide call, with
/// anything beyond ASCII written as `?`.
///
/// # Safety
///
/// `buffer` is writable for `size` bytes.
pub(crate) unsafe extern "system" fn get_module_file_name_a(
    module: HMODULE,
    buffer: *mut u8,
    size: u32,
) -> u32 {
    guard("GetModuleFileNameA", 0, || {
        let path = module_path(module).or_else(|| host_path(module));
        let Some(path) = path else {
            return 0;
        };
        let narrow: Vec<u8> = path
            .iter()
            .map(|&unit| u8::try_from(unit).ok().filter(u8::is_ascii).unwrap_or(b'?'))
            .collect();
        // SAFETY: the caller's buffer.
        unsafe { copy_path(&narrow, buffer, size, 0) }
    })
}

/// A host module's file, wide; `None` (with the host's error) if unknown.
fn host_path(module: HMODULE) -> Option<Vec<u16>> {
    let mut path = vec![0_u16; 1024];
    let size = u32::try_from(path.len()).unwrap_or(0);
    // SAFETY: our writable buffer of `size` units.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), size) };
    let len = usize::try_from(len)
        .ok()
        .filter(|&len| len > 0 && len < path.len())?;
    path.truncate(len);
    Some(path)
}

/// The symbol `name` names: an ordinal when its high bits are clear.
///
/// # Safety
///
/// A `name` above 0xFFFF is a NUL-terminated string.
unsafe fn proc_symbol(name: *const u8) -> Result<Symbol<'static>, ()> {
    let value = name as usize;
    if value >> 16 == 0 {
        return u16::try_from(value).map(Symbol::Ordinal).map_err(|_| ());
    }
    // SAFETY: the caller's promise; the title's string outlives the call.
    let text = unsafe { crate::boundary::title_narrow(name) }.map_err(|_| ())?;
    std::str::from_utf8(text).map(Symbol::Name).map_err(|_| ())
}

/// `symbol` as an import symbol.
fn import_symbol(symbol: Symbol<'_>) -> ImportSymbol {
    match symbol {
        Symbol::Name(name) => ImportSymbol::Name {
            hint: 0,
            name: name.to_owned(),
        },
        Symbol::Ordinal(ordinal) => ImportSymbol::Ordinal(ordinal),
    }
}

/// An address from a registry resolution.
fn found(resolution: Resolution) -> Option<usize> {
    match resolution {
        Resolution::Found { address, .. } => Some(address),
        Resolution::Missing => None,
    }
}

/// Where `module!symbol` is.
fn proc_address(module: Module, symbol: Symbol<'_>) -> Option<usize> {
    match module {
        Module::Title(base) => {
            let images = runtime().title_images()?;
            let symbol = import_symbol(symbol);
            images
                .with_image(base, |image| match image.export(&symbol)? {
                    ExportAddress::Address(address) => Some(address),
                    ExportAddress::Forward(forward) => {
                        let dll = format!("{}.dll", forward.dll);
                        found(registry::resolve(&dll, forward_symbol(&forward.symbol)))
                    }
                })
                .flatten()
        }
        Module::Pseudo(group) => TABLE
            .find(group, symbol)
            .and_then(registry::Export::address),
        Module::Host(handle) => {
            let file = host_path(handle).map(|path| String::from_utf16_lossy(&path))?;
            found(registry::resolve(&module_file(&file), symbol))
        }
    }
}

/// A forwarder's symbol as a registry symbol.
fn forward_symbol(symbol: &ImportSymbol) -> Symbol<'_> {
    match symbol {
        ImportSymbol::Name { name, .. } => Symbol::Name(name),
        ImportSymbol::Ordinal(ordinal) => Symbol::Ordinal(*ordinal),
    }
}

/// `GetProcAddress(HMODULE, LPCSTR)`.
///
/// # Safety
///
/// `name` is an ordinal (at most 0xFFFF) or a NUL-terminated string.
pub(crate) unsafe extern "system" fn get_proc_address(module: HMODULE, name: *const u8) -> usize {
    guard("GetProcAddress", 0, || {
        // SAFETY: the caller's promise.
        let Ok(symbol) = (unsafe { proc_symbol(name) }) else {
            return fail(ERROR_INVALID_PARAMETER, 0);
        };
        let target = of_handle(module);
        if let Some(address) = proc_address(target, symbol) {
            return address;
        }
        match target {
            Module::Host(handle) => {
                // SAFETY: the title's arguments, for the host's module.
                unsafe { GetProcAddress(handle, name) }.map_or(0, |f| f as usize)
            }
            Module::Title(_) | Module::Pseudo(_) => fail(ERROR_PROC_NOT_FOUND, 0),
        }
    })
}

/// `LoadLibrary` for a name already read.
fn load(name: Option<Vec<u16>>) -> HMODULE {
    let Some(text) = name_text(name) else {
        return fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut());
    };
    let file = module_file(&text);
    // A DLL loaded at run time gains a reference with each load.
    if let Some(base) = runtime()
        .title_images()
        .and_then(|images| images.add_reference(&file))
    {
        return base as HMODULE;
    }
    if let Some(module) = loaded(&text) {
        return to_handle(module);
    }
    if HostPolicy::DEFAULT.allows(&file) {
        let wide: Vec<u16> = file.encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated name; System32 only.
        return unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
    }
    let late = runtime()
        .title_images()
        .and_then(|images| images.load_late(&file));
    match late {
        Some(Ok(base)) => base as HMODULE,
        Some(Err(code)) => {
            tracing::warn!(
                dll = file,
                code,
                "a title DLL could not be loaded at run time"
            );
            fail(code, std::ptr::null_mut())
        }
        None => {
            refuse(&file);
            fail(ERROR_MOD_NOT_FOUND, std::ptr::null_mut())
        }
    }
}

/// Logs a refused load, rate-limited; says when the title ships the DLL.
fn refuse(file: &str) {
    let Some(count) = REFUSED.tick() else {
        return;
    };
    let shipped = runtime()
        .title_images()
        .is_some_and(|images| images.folder().join(file).is_file());
    let hint = if shipped {
        "a title DLL that could not be mapped"
    } else {
        "neither the title's nor a host DLL the policy allows"
    };
    tracing::warn!(dll = file, count, hint, "{}", REFUSED.message());
}

/// `LoadLibraryExW(LPCWSTR, HANDLE, DWORD)`.
///
/// # Safety
///
/// `name` is null or a NUL-terminated wide string.
pub(crate) unsafe extern "system" fn load_library_ex_w(
    name: *const u16,
    _file: isize,
    _flags: u32,
) -> HMODULE {
    // SAFETY: the caller's promise.
    unsafe { load_library_w(name) }
}

/// `LoadLibraryW(LPCWSTR)`.
///
/// # Safety
///
/// As [`load_library_ex_w`].
pub(crate) unsafe extern "system" fn load_library_w(name: *const u16) -> HMODULE {
    guard("LoadLibraryW", std::ptr::null_mut(), || {
        // SAFETY: the caller's promise.
        match unsafe { read_wide(name) } {
            Ok(name) => load(name),
            Err(()) => fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut()),
        }
    })
}

/// `LoadLibraryExA(LPCSTR, HANDLE, DWORD)`.
///
/// # Safety
///
/// `name` is null or a NUL-terminated string.
pub(crate) unsafe extern "system" fn load_library_ex_a(
    name: *const u8,
    _file: isize,
    _flags: u32,
) -> HMODULE {
    // SAFETY: the caller's promise.
    unsafe { load_library_a(name) }
}

/// `LoadLibraryA(LPCSTR)`.
///
/// # Safety
///
/// As [`load_library_ex_a`].
pub(crate) unsafe extern "system" fn load_library_a(name: *const u8) -> HMODULE {
    guard("LoadLibraryA", std::ptr::null_mut(), || {
        // SAFETY: the caller's promise.
        match unsafe { read_narrow(name) } {
            Ok(name) => load(name),
            Err(()) => fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut()),
        }
    })
}

/// `FreeLibrary(HMODULE)`: a title DLL loaded at run time loses a
/// reference; startup images and pseudo modules stay loaded.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn free_library(module: HMODULE) -> BOOL {
    guard("FreeLibrary", 0, || match of_handle(module) {
        Module::Title(base) => {
            let images = runtime().title_images();
            match images.and_then(|images| images.free_late(base)) {
                Some(freed) => crate::boundary::win32_bool(freed),
                None => TRUE,
            }
        }
        Module::Pseudo(_) => TRUE,
        // SAFETY: the title's handle, for the host to judge.
        Module::Host(handle) => unsafe { FreeLibrary(handle) },
    })
}

/// The title code that called the export running this, as `module+rva`
/// (the first return address in a title image), for logs.
pub(crate) fn caller() -> String {
    title_frames(1)
}

/// As [`caller`], with the title frames above it too (up to three, the
/// nearest first): a call through a stub shared by many callers names
/// them.
pub(crate) fn callers() -> String {
    title_frames(3)
}

/// The first `count` return addresses in title images, as `module+rva`,
/// joined by ` < `.
fn title_frames(count: usize) -> String {
    const FRAMES: u32 = 24;
    let mut frames = [std::ptr::null_mut(); FRAMES as usize];
    // SAFETY: our writable array of `FRAMES` entries.
    let captured =
        unsafe { RtlCaptureStackBackTrace(0, FRAMES, frames.as_mut_ptr(), std::ptr::null_mut()) };
    let images = runtime().title_images();
    let captured = frames.get(..usize::from(captured)).unwrap_or(&[]);
    let named: Vec<String> = captured
        .iter()
        .filter_map(|&frame| {
            let address = frame as usize;
            let (name, base) = images.as_ref()?.name_containing(address)?;
            Some(format!("{name}+{:#x}", address - base))
        })
        .take(count)
        .collect();
    if named.is_empty() {
        String::from("(not title code)")
    } else {
        named.join(" < ")
    }
}

/// Whether `path` names `file` (case ignored).
pub(crate) fn names_file(path: &Path, file: &str) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case(file))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn module_names_take_the_file_and_default_to_dll() {
        assert_eq!(module_file(r"C:\a\B.dll"), "B.dll");
        assert_eq!(module_file("xmem"), "xmem.dll");
        assert_eq!(module_file("noext."), "noext");
        assert_eq!(module_file("a/b/c.exe"), "c.exe");
    }

    #[test]
    fn console_dlls_are_pseudo_modules_with_distinct_handles() {
        let memory = pseudo_handle(Group::Memory).unwrap();
        let xg = pseudo_handle(Group::Xg).unwrap();
        assert_ne!(memory, xg);
        assert_eq!(pseudo_group(memory), Some(Group::Memory));
        assert_eq!(pseudo_handle(Group::Kernel), None);
        assert_eq!(loaded("XMEM.DLL"), Some(Module::Pseudo(Group::Memory)));
        assert_eq!(loaded("kernel32.dll"), None);
        let address = proc_address(Module::Pseudo(Group::Memory), Symbol::Name("XMemAlloc"));
        assert!(address.is_some());
    }

    #[test]
    fn the_rpc_runtime_loads_as_a_pseudo_module_with_its_uuid_calls() {
        // SAFETY: a terminated name.
        let module = unsafe { load_library_a(c"RPCRT4.dll".as_ptr().cast()) };
        assert_eq!(of_handle(module), Module::Pseudo(Group::Rpcrt4));
        // SAFETY: a terminated name.
        let create = unsafe { get_proc_address(module, c"UuidCreate".as_ptr().cast()) };
        let ours = crate::rpc::uuid_create as unsafe extern "system" fn(_) -> _;
        assert_eq!(create, ours as usize);
        // SAFETY: a terminated name.
        let absent = unsafe { get_proc_address(module, c"RpcBindingFree".as_ptr().cast()) };
        assert_eq!(absent, 0);
        // SAFETY: our pseudo handle.
        assert_eq!(unsafe { free_library(module) }, TRUE);
    }

    #[test]
    fn a_path_is_cut_and_terminated_to_fit_the_buffer() {
        let path: Vec<u16> = "abcdef".encode_utf16().collect();
        let mut buffer = [0xFFFF_u16; 4];
        // SAFETY: our buffer of 4 units.
        assert_eq!(unsafe { copy_path(&path, buffer.as_mut_ptr(), 4, 0) }, 4);
        assert_eq!(crate::boundary::last_error(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(buffer, [97, 98, 99, 0]);
        let mut wide = [0xFFFF_u16; 8];
        // SAFETY: our buffer of 8 units.
        assert_eq!(unsafe { copy_path(&path, wide.as_mut_ptr(), 8, 0) }, 6);
        assert_eq!(&wide[..7], &[97, 98, 99, 100, 101, 102, 0]);
    }

    #[test]
    fn get_proc_address_on_a_host_module_prefers_our_table() {
        let kernel: Vec<u16> = "kernel32.dll\0".encode_utf16().collect();
        // SAFETY: a terminated name.
        let module = unsafe { GetModuleHandleW(kernel.as_ptr()) };
        assert!(!module.is_null());
        // SAFETY: a terminated name.
        let ours = unsafe { get_proc_address(module, c"CreateThread".as_ptr().cast()) };
        let create =
            crate::threads::create_thread as unsafe extern "system" fn(_, _, _, _, _, _) -> _;
        assert_eq!(ours, create as usize);
        // SAFETY: as above; a host function we pass through.
        let host = unsafe { get_proc_address(module, c"GetTickCount".as_ptr().cast()) };
        assert_ne!(host, 0);
    }
}
