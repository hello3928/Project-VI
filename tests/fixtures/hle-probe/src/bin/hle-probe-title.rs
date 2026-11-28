//! A stand-in for a title's executable, written by us: it starts the way
//! a title does (the C runtime's entry point, `main`, `exit`), uses the
//! DLL this package builds (`hle_probe.dll`) as a DLL the title ships, and
//! asks the runtime what a title asks. Loaded normally it fails: it imports
//! `xmem.dll`, which only the console (or Project VI) has.
//!
//! It prints what it checks and ends with [`PASSED`], or with 100 plus the
//! number of the first check that failed. Under `--unimplemented trap` it
//! ends at its call to an import nobody provides.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

/// The exit code when every check passed.
const PASSED: u8 = 42;

#[link(name = "hle_probe", kind = "raw-dylib")]
unsafe extern "system" {
    fn probe_thread_starts() -> u64;
    fn probe_missing() -> u64;
}

#[link(name = "xmem", kind = "raw-dylib")]
unsafe extern "system" {
    fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void;
    fn XMemFree(address: *mut c_void, attributes: u64);
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn GetModuleFileNameW(module: *mut c_void, buffer: *mut u16, size: u32) -> u32;
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

/// A DLL the title ships that nothing imports: a copy of `hle_probe.dll`
/// the test puts beside the executable.
const LATE_DLL: &str = "hle_probe_late.dll";

type Counter = unsafe extern "system" fn() -> u32;

/// `module!name` as a counter function.
fn counter(module: *mut c_void, name: &std::ffi::CStr) -> Option<Counter> {
    // SAFETY: a module handle and a terminated name.
    let address = unsafe { GetProcAddress(module, name.as_ptr().cast()) };
    // SAFETY: the probe DLL's counters take nothing and return a u32.
    (!address.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, Counter>(address) })
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

unsafe extern "C" {
    /// The C runtime's `atexit`.
    fn atexit(function: extern "C" fn()) -> i32;
    /// The image's own base, as the linker places it.
    static __ImageBase: u8;
}

/// Calls to the allocation hooks.
static HOOKED: AtomicU32 = AtomicU32::new(0);

/// A block the allocation hook hands out.
static mut BLOCK: [u64; 8] = [0; 8];

extern "system" fn hooked_alloc(_size: usize, _attributes: u64) -> *mut c_void {
    HOOKED.fetch_add(1, Ordering::SeqCst);
    (&raw mut BLOCK).cast()
}

extern "system" fn hooked_free(_address: *mut c_void, _attributes: u64) {
    HOOKED.fetch_add(1, Ordering::SeqCst);
}

/// The table `XMemAlloc` and `XMemFree` go through (exported, see build.rs).
#[repr(C)]
pub struct AllocationHooks {
    alloc: extern "system" fn(usize, u64) -> *mut c_void,
    free: extern "system" fn(*mut c_void, u64),
}

#[used]
#[unsafe(no_mangle)]
pub static __XMemAllocationHooks__: AllocationHooks = AllocationHooks {
    alloc: hooked_alloc,
    free: hooked_free,
};

thread_local! {
    static COUNTER: std::cell::Cell<u32> = const { std::cell::Cell::new(7) };
}

extern "C" fn at_exit() {
    println!("probe: at exit");
}

fn module_is_ours() -> bool {
    // SAFETY: a null name asks for the executable.
    let module = unsafe { GetModuleHandleW(std::ptr::null()) };
    module.cast_const().cast::<u8>() == &raw const __ImageBase
}

fn file_name_is_ours() -> bool {
    let mut path = [0_u16; 1024];
    // SAFETY: our buffer of 1024 units.
    let len = unsafe { GetModuleFileNameW(std::ptr::null_mut(), path.as_mut_ptr(), 1024) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    println!("probe: module file {path}");
    path.to_ascii_lowercase().ends_with("hle-probe-title.exe")
}

fn arguments_are_ours() -> bool {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    println!("probe: arguments {arguments:?}");
    arguments == ["alpha", "two words"]
}

fn allocation_goes_through_the_hooks() -> bool {
    // SAFETY: the console's allocator, with our hooks behind it.
    let block = unsafe { XMemAlloc(64, 0) };
    // SAFETY: as above.
    unsafe { XMemFree(block, 0) };
    block == (&raw mut BLOCK).cast() && HOOKED.load(Ordering::SeqCst) == 2
}

fn threads_get_tls_and_tell_the_dll() -> bool {
    // SAFETY: an export of the DLL beside us.
    let before = unsafe { probe_thread_starts() };
    COUNTER.with(|counter| counter.set(counter.get() + 1));
    let theirs = std::thread::spawn(|| COUNTER.with(std::cell::Cell::get))
        .join()
        .unwrap_or(0);
    // SAFETY: as above.
    let after = unsafe { probe_thread_starts() };
    let mine = COUNTER.with(std::cell::Cell::get);
    println!("probe: thread local {mine} here, {theirs} there; starts {before:#x} -> {after:#x}");
    // High half: the DLL's TLS callback; low half: its DllMain.
    mine == 8 && theirs == 7 && after >> 32 > before >> 32 && after as u32 > before as u32
}

/// Loads a DLL nothing imports, reads its TLS here, on a thread that ran
/// before the load and on one made after, then frees it.
fn a_late_dll_loads_with_tls_and_unloads() -> bool {
    let (go, wait) = std::sync::mpsc::channel::<Counter>();
    let before = std::thread::spawn(move || {
        // SAFETY: the late DLL's bump, which it hands over once loaded.
        wait.recv().map_or(0, |bump| unsafe { bump() })
    });
    let name = wide(LATE_DLL);
    // SAFETY: a terminated name.
    let module = unsafe { LoadLibraryW(name.as_ptr()) };
    let (Some(bump), Some(attaches)) = (
        counter(module, c"probe_tls_bump"),
        counter(module, c"probe_attaches"),
    ) else {
        println!("probe: late DLL {module:?} did not load");
        return false;
    };
    // SAFETY: the late DLL's functions, loaded above.
    let (here, attached) = unsafe { (bump(), attaches()) };
    let after = std::thread::spawn(move || unsafe { bump() }).join().unwrap_or(0);
    let _ = go.send(bump);
    let running = before.join().unwrap_or(0);
    // SAFETY: as above: a second reference to the same module.
    let again = unsafe { LoadLibraryW(name.as_ptr()) };
    // SAFETY: the two references taken above.
    let freed = unsafe { FreeLibrary(again) != 0 && FreeLibrary(module) != 0 };
    // SAFETY: a terminated name.
    let gone = unsafe { GetModuleHandleW(name.as_ptr()) }.is_null();
    println!(
        "probe: late DLL attached {attached}, tls {here} here, {running} running, {after} after; freed {freed}, gone {gone}"
    );
    again == module && attached == 1 && here == 8 && running == 8 && after == 8 && freed && gone
}

fn main() -> std::process::ExitCode {
    // SAFETY: a function of ours that takes nothing.
    let registered = unsafe { atexit(at_exit) } == 0;
    let checks = [
        registered,
        module_is_ours(),
        file_name_is_ours(),
        arguments_are_ours(),
        allocation_goes_through_the_hooks(),
        threads_get_tls_and_tell_the_dll(),
        a_late_dll_loads_with_tls_and_unloads(),
    ];
    // SAFETY: an export of the DLL beside us, whose import nobody provides.
    let missing = unsafe { probe_missing() };
    println!("probe: missing import returned {missing}");
    let code = match checks.iter().position(|passed| !passed) {
        None if missing == 0 => PASSED,
        None => 99,
        Some(failed) => 101 + failed as u8,
    };
    println!("probe: exit {code}");
    std::process::ExitCode::from(code)
}
