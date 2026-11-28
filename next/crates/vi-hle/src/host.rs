//! The host's own functions: which host DLLs a title may call directly,
//! and finding their exports.
//!
//! Console titles link mostly against Windows API sets that behave the
//! same on a PC. The [`HostPolicy`] lists the DLLs whose functions a title
//! may reach when our table does not have them. Everything that differs on
//! the console is in the table, which always wins over the host.
//!
//! Host DLLs are loaded from System32 only, never from the current
//! directory or `PATH`, and are never unloaded: the title holds the
//! addresses we hand out for as long as it runs. A DLL already loaded is
//! found without taking a reference, so each is loaded at most a few times
//! (two threads may race to the first load; both get the same module).

use std::ffi::CStr;

use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleHandleA, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA,
};

use crate::registry::{MAX_DLL_NAME, Symbol, fold_dll_name};

/// The longest export name looked up on the host, in bytes.
pub const MAX_SYMBOL_NAME: usize = 255;

/// Which host DLLs a title may call into directly.
///
/// Patterns are folded DLL names (lower case, no `.dll`); a trailing `*`
/// matches a prefix, which covers versioned API sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPolicy {
    patterns: &'static [&'static str],
}

impl HostPolicy {
    /// The DLLs whose functions behave on the host as on the console.
    /// Network DLLs (`ws2_32`, `winhttp`) are left out until a module of
    /// ours guards what leaves the machine.
    pub const DEFAULT: Self = Self::new(&[
        "api-ms-win-core-*",
        "api-ms-win-crt-*",
        "api-ms-win-eventing-*",
        "api-ms-win-security-*",
        "api-ms-win-shcore-*",
        "advapi32",
        "avrt",
        "bcrypt",
        "cabinet",
        "crypt32",
        // The title's crash handler writes minidumps with it.
        "dbghelp",
        // Window and message APIs: the host's desktop window stands in for
        // the console's single core window.
        "ext-ms-win-rtcore-ntuser-*",
        "kernel32",
        "kernelbase",
        "mfplat",
        "mfreadwrite",
        "msvcp140*",
        "msvcp_win",
        "ncrypt",
        "ntdll",
        "ole32",
        "sspicli",
        "ucrtbase",
        "vcruntime140*",
        // The same API as the console's (`XAudio2Create` is ordinal 1 on both).
        "xaudio2_9",
    ]);

    /// No host DLL at all: shows the whole surface a title needs.
    pub const NONE: Self = Self::new(&[]);

    /// A policy allowing `patterns`.
    #[must_use]
    pub const fn new(patterns: &'static [&'static str]) -> Self {
        Self { patterns }
    }

    /// Whether a title may call `dll`'s functions directly.
    #[must_use]
    pub fn allows(&self, dll: &str) -> bool {
        let mut buffer = [0; MAX_DLL_NAME];
        let Some(name) = fold_dll_name(dll, &mut buffer) else {
            return false;
        };
        self.patterns
            .iter()
            .any(|pattern| match pattern.strip_suffix('*') {
                Some(prefix) => name.starts_with(prefix),
                None => name == *pattern,
            })
    }
}

impl Default for HostPolicy {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The host's export `symbol` of `dll`, loading `dll` from System32 if it
/// is not loaded yet.
pub(crate) fn proc_address(dll: &str, symbol: Symbol<'_>) -> Option<usize> {
    let mut dll_buffer = [0; MAX_DLL_NAME + 5];
    let module = module(nul_terminated(dll, &mut dll_buffer)?)?;
    match symbol {
        Symbol::Name(name) => {
            let mut name_buffer = [0; MAX_SYMBOL_NAME + 1];
            let name = nul_terminated(name, &mut name_buffer)?;
            // SAFETY: a loaded module and a NUL-terminated name.
            let proc = unsafe { GetProcAddress(module, name.as_ptr().cast()) };
            proc.map(|function| function as usize)
        }
        Symbol::Ordinal(ordinal) => {
            // An ordinal is passed as a pointer value below 0x10000.
            let ordinal = usize::from(ordinal) as *const u8;
            // SAFETY: a loaded module and an ordinal, as MAKEINTRESOURCE makes.
            let proc = unsafe { GetProcAddress(module, ordinal) };
            proc.map(|function| function as usize)
        }
    }
}

/// The host's typed function `name` of `dll`.
///
/// # Safety
///
/// `F` is a function pointer type matching the export's real signature.
pub(crate) unsafe fn function<F: Copy>(dll: &str, name: &str) -> Option<F> {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    let address = proc_address(dll, Symbol::Name(name))?;
    // SAFETY: a non-null code address, reinterpreted as the function
    // pointer type the caller vouches for.
    Some(unsafe { std::mem::transmute_copy::<usize, F>(&address) })
}

/// The loaded module `dll`, loading it from System32 if needed.
fn module(dll: &CStr) -> Option<HMODULE> {
    // SAFETY: a NUL-terminated name; no reference is taken.
    let loaded = unsafe { GetModuleHandleA(dll.as_ptr().cast()) };
    if !loaded.is_null() {
        return Some(loaded);
    }
    // SAFETY: a NUL-terminated name, searched in System32 only; the module
    // stays loaded for the life of the process.
    let module = unsafe {
        LoadLibraryExA(
            dll.as_ptr().cast(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    (!module.is_null()).then_some(module)
}

/// `text` with a NUL, in `buffer`; `None` if it holds a NUL or does not fit.
fn nul_terminated<'b>(text: &str, buffer: &'b mut [u8]) -> Option<&'b CStr> {
    let bytes = text.as_bytes();
    if bytes.contains(&0) || bytes.len() >= buffer.len() {
        return None;
    }
    buffer[..bytes.len()].copy_from_slice(bytes);
    buffer[bytes.len()] = 0;
    CStr::from_bytes_with_nul(&buffer[..=bytes.len()]).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_policy_matches_names_and_api_set_prefixes_in_any_case() {
        let policy = HostPolicy::DEFAULT;
        assert!(policy.allows("KERNEL32.DLL"));
        assert!(policy.allows("api-ms-win-core-synch-l1-2-0.dll"));
        assert!(policy.allows("msvcp140_1.dll"));
        assert!(!policy.allows("ws2_32.dll"));
        assert!(!policy.allows("xmem.dll"));
        assert!(!policy.allows("kernel32x.dll"));
        assert!(!policy.allows(""));
    }

    #[test]
    fn no_policy_allows_nothing() {
        assert!(!HostPolicy::NONE.allows("kernel32.dll"));
    }

    #[test]
    fn host_exports_are_found_by_name_and_by_ordinal() {
        assert!(proc_address("kernel32.dll", Symbol::Name("GetTickCount64")).is_some());
        assert!(proc_address("kernel32.dll", Symbol::Name("NoSuchExport")).is_none());
        assert!(proc_address("no-such-dll.dll", Symbol::Name("GetTickCount64")).is_none());
        // A DLL loaded on demand from System32.
        assert!(proc_address("cabinet.dll", Symbol::Name("FDICreate")).is_some());
        // ws2_32 exports `connect` as ordinal 4 on every Windows since 95.
        let by_ordinal = proc_address("ws2_32.dll", Symbol::Ordinal(4));
        assert_eq!(
            by_ordinal,
            proc_address("ws2_32.dll", Symbol::Name("connect"))
        );
        assert!(by_ordinal.is_some());
    }

    #[test]
    fn names_with_a_nul_or_too_long_are_refused() {
        assert!(proc_address("kernel32.dll", Symbol::Name("Get\0TickCount")).is_none());
        let long = "a".repeat(MAX_SYMBOL_NAME + 1);
        assert!(proc_address("kernel32.dll", Symbol::Name(&long)).is_none());
    }

    #[test]
    fn a_typed_host_function_can_be_called() {
        type TickCount = unsafe extern "system" fn() -> u64;
        // SAFETY: GetTickCount64 has this signature.
        let tick = unsafe { function::<TickCount>("kernel32.dll", "GetTickCount64") }.unwrap();
        // SAFETY: no arguments.
        assert!(unsafe { tick() } > 0);
    }
}
