//! DXC: HLSL to signed DXIL, with Microsoft's `dxcompiler.dll` and its
//! validator `dxil.dll`.
//!
//! The compiler comes from `PVI_DXC` (the DLL, or the folder holding it)
//! when set, else from the newest Windows SDK's `bin\<version>\x64`. The
//! validator is the `dxil.dll` next to it; it is loaded first, by its full
//! path, so the compiler's own search for it finds that module. Each
//! compile skips the compiler's built-in validation (`-Vd`) and runs the
//! validator explicitly, which checks and signs the container in place, so
//! the two steps report separately.
//!
//! [`Dxc`] is `Send + Sync`: it holds only the two modules and their
//! entry points. Every compile creates its own compiler and validator
//! objects on the calling thread and releases them before it returns, so
//! no COM object crosses threads. Concurrent compiles are bounded by
//! [`MAX_CONCURRENT`]; sources and outputs by [`MAX_SOURCE_BYTES`] and
//! [`MAX_OUTPUT_BYTES`]. Errors carry DXC's own message.
//!
//! This is the crate's only `unsafe` code: loading the modules, calling
//! their exported `DxcCreateInstance`, and the COM calls on what it
//! returns. Each unsafe operation is one small block with its reason.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{FreeLibrary, HMODULE};
use windows::Win32::Graphics::Direct3D::Dxc::{
    CLSID_DxcCompiler, CLSID_DxcValidator, DXC_CP_UTF8, DXC_OUT_ERRORS, DXC_OUT_KIND,
    DXC_OUT_OBJECT, DxcBuffer, DxcValidatorFlags_InPlaceEdit, IDxcBlob, IDxcCompiler3,
    IDxcOperationResult, IDxcResult, IDxcValidator,
};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
};
use windows::core::{GUID, HRESULT, HSTRING, Interface, PCWSTR, s};

/// The largest HLSL source compiled.
pub const MAX_SOURCE_BYTES: usize = 32 << 20;
/// The largest DXIL container accepted from the compiler.
pub const MAX_OUTPUT_BYTES: usize = 64 << 20;
/// The most compiles running at once; more wait for a slot.
pub const MAX_CONCURRENT: usize = 64;
/// The longest DXC message kept in an error.
pub const MAX_MESSAGE_BYTES: usize = 16 << 10;
/// SDK versions looked at when searching for the compiler.
const MAX_SDK_VERSIONS: usize = 256;

/// `DxcCreateInstance` of both modules.
type CreateInstance =
    unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;

/// Why DXC could not be loaded or a program not compiled.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DxcError {
    /// No `dxcompiler.dll` at `PVI_DXC` or in a Windows SDK.
    #[error("no dxcompiler.dll: set PVI_DXC or install a Windows SDK")]
    NotFound,
    /// A module did not load.
    #[error("{path} does not load: {message}")]
    Load {
        /// The module.
        path: String,
        /// The system's message.
        message: String,
    },
    /// A module has no `DxcCreateInstance`.
    #[error("{0} exports no DxcCreateInstance")]
    NoEntryPoint(String),
    /// DXC did not create an object or answer a call.
    #[error("DXC call {call} failed: {message}")]
    Call {
        /// The call.
        call: &'static str,
        /// The system's message.
        message: String,
    },
    /// The source is above [`MAX_SOURCE_BYTES`] or the output above
    /// [`MAX_OUTPUT_BYTES`].
    #[error("{what} of {bytes} bytes is above the limit")]
    TooLarge {
        /// Source or output.
        what: &'static str,
        /// Its size.
        bytes: usize,
    },
    /// The compiler rejected the source.
    #[error("DXC: {0}")]
    Compile(String),
    /// The validator rejected the compiled program.
    #[error("validator: {0}")]
    Validate(String),
}

/// A compiled, validated and signed program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compiled {
    /// The DXIL container.
    pub dxil: Vec<u8>,
    /// The compiler's warnings, if any.
    pub warnings: String,
    /// Time in the compiler.
    pub compile_time: Duration,
    /// Time in the validator.
    pub validate_time: Duration,
}

/// A loaded module, released when dropped.
struct Module(HMODULE);

// SAFETY: a module handle is a process-wide value with no thread affinity.
unsafe impl Send for Module {}
// SAFETY: as above; the handle is only read after loading.
unsafe impl Sync for Module {}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: the handle came from `LoadLibraryExW` and is released
        // once; every object made from the module was released before.
        let freed = unsafe { FreeLibrary(self.0) };
        if let Err(e) = freed {
            tracing::debug!("FreeLibrary: {e}");
        }
    }
}

/// Counts free compile slots.
struct Slots {
    free: Mutex<usize>,
    freed: Condvar,
}

/// A held slot, given back when dropped.
struct Slot<'a>(&'a Slots);

impl Slots {
    fn take(&self) -> Slot<'_> {
        let mut free = self
            .free
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while *free == 0 {
            free = self
                .freed
                .wait(free)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *free -= 1;
        Slot(self)
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        let mut free = self
            .0
            .free
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *free += 1;
        self.0.freed.notify_one();
    }
}

/// The DXC compiler and validator, loaded.
pub struct Dxc {
    // Dropped in field order: the compiler before the validator it uses.
    _compiler: Module,
    _validator: Module,
    create_compiler: CreateInstance,
    create_validator: CreateInstance,
    path: PathBuf,
    slots: Slots,
}

/// The process's compiler, loaded on first use: the crate's one global.
/// A static is never dropped, so the DLLs stay loaded for the process's
/// life; DXC keeps per-thread state, and unloading it after many threads
/// compiled with it can hang the loader.
static SHARED: OnceLock<Result<Dxc, DxcError>> = OnceLock::new();

impl std::fmt::Debug for Dxc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dxc")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

/// The compiler DLL `PVI_DXC` names, or the newest SDK's.
///
/// # Errors
///
/// [`DxcError::NotFound`] when there is none.
pub fn find() -> Result<PathBuf, DxcError> {
    if let Some(p) = std::env::var_os("PVI_DXC") {
        let p = PathBuf::from(p);
        let dll = if p.is_dir() {
            p.join("dxcompiler.dll")
        } else {
            p
        };
        return dll.is_file().then_some(dll).ok_or(DxcError::NotFound);
    }
    newest_sdk_compiler().ok_or(DxcError::NotFound)
}

fn newest_sdk_compiler() -> Option<PathBuf> {
    let root = std::env::var_os("ProgramFiles(x86)")
        .map_or_else(|| PathBuf::from(r"C:\Program Files (x86)"), PathBuf::from)
        .join(r"Windows Kits\10\bin");
    let mut best: Option<(Vec<u32>, PathBuf)> = None;
    for entry in std::fs::read_dir(&root)
        .ok()?
        .take(MAX_SDK_VERSIONS)
        .flatten()
    {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(version) = sdk_version(&name) else {
            continue;
        };
        let dll = entry.path().join(r"x64\dxcompiler.dll");
        if dll.is_file() && best.as_ref().is_none_or(|(v, _)| version > *v) {
            best = Some((version, dll));
        }
    }
    best.map(|(_, p)| p)
}

/// `10.0.26100.0` as numbers; `None` for other folder names.
fn sdk_version(name: &str) -> Option<Vec<u32>> {
    let parts: Option<Vec<u32>> = name.split('.').map(|p| p.parse().ok()).collect();
    parts.filter(|p| p.len() == 4)
}

fn load(path: &Path) -> Result<Module, DxcError> {
    let wide = HSTRING::from(path.as_os_str());
    // SAFETY: `wide` is a NUL-terminated path that outlives the call; the
    // module's initialisation is Microsoft's DXC, which is safe to load.
    let handle = unsafe { LoadLibraryExW(&wide, None, LOAD_WITH_ALTERED_SEARCH_PATH) };
    handle.map(Module).map_err(|e| DxcError::Load {
        path: path.display().to_string(),
        message: e.message(),
    })
}

fn entry_point(module: &Module, path: &Path) -> Result<CreateInstance, DxcError> {
    // SAFETY: the module is loaded and the name is a static C string.
    let proc = unsafe { GetProcAddress(module.0, s!("DxcCreateInstance")) };
    let proc = proc.ok_or_else(|| DxcError::NoEntryPoint(path.display().to_string()))?;
    // SAFETY: `DxcCreateInstance` has this signature in both modules
    // (dxcapi.h); a function pointer of one type is cast to another.
    Ok(
        unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, CreateInstance>(proc)
        },
    )
}

fn call_error(call: &'static str, e: &windows::core::Error) -> DxcError {
    DxcError::Call {
        call,
        message: e.message(),
    }
}

/// An object of class `clsid` from a module's `DxcCreateInstance`.
fn create<T: Interface>(create: CreateInstance, clsid: &GUID) -> Result<T, DxcError> {
    let mut raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: the function is the module's `DxcCreateInstance`; it writes
    // an owned reference of interface `T::IID` to `raw` on success.
    let hr = unsafe { create(clsid, &T::IID, &raw mut raw) };
    hr.ok().map_err(|e| call_error("DxcCreateInstance", &e))?;
    if raw.is_null() {
        return Err(DxcError::Call {
            call: "DxcCreateInstance",
            message: "no object".into(),
        });
    }
    // SAFETY: `raw` is an owned, non-null reference of interface `T`,
    // which the returned value now owns.
    Ok(unsafe { T::from_raw(raw) })
}

/// The bytes of a blob.
fn blob_bytes(blob: &IDxcBlob) -> Vec<u8> {
    // SAFETY: a blob's pointer and size describe its own live buffer.
    let ptr = unsafe { blob.GetBufferPointer() };
    // SAFETY: as above.
    let len = unsafe { blob.GetBufferSize() };
    if ptr.is_null() || len == 0 {
        return Vec::new();
    }
    // SAFETY: `ptr` points at `len` initialised bytes owned by `blob`,
    // which outlives this copy.
    unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) }.to_vec()
}

fn message(bytes: &[u8]) -> String {
    let end = bytes.len().min(MAX_MESSAGE_BYTES);
    let text = String::from_utf8_lossy(bytes.get(..end).unwrap_or(&[]));
    text.trim_end_matches(['\0', '\n', '\r', ' ']).to_owned()
}

/// Output `kind` of a compile result, if it has one.
fn output(result: &IDxcResult, kind: DXC_OUT_KIND) -> Option<IDxcBlob> {
    let mut blob: Option<IDxcBlob> = None;
    // SAFETY: `result` is a live result; DXC writes an owned blob or
    // nothing to `blob`, and the name output is not asked for.
    let got = unsafe { result.GetOutput(kind, std::ptr::null_mut(), &raw mut blob) };
    got.ok().and(blob)
}

fn status(result: &IDxcOperationResult, call: &'static str) -> Result<HRESULT, DxcError> {
    // SAFETY: `result` is a live operation result.
    unsafe { result.GetStatus() }.map_err(|e| call_error(call, &e))
}

/// The wide strings of the compiler's arguments, and pointers to them.
struct Arguments {
    strings: Vec<HSTRING>,
}

impl Arguments {
    fn pointers(&self) -> Vec<PCWSTR> {
        self.strings.iter().map(|s| PCWSTR(s.as_ptr())).collect()
    }
}

/// What to compile: the entry point, the profile and extra arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job<'a> {
    /// The HLSL source.
    pub source: &'a str,
    /// The entry point.
    pub entry: &'a str,
    /// The profile (`cs_6_6`).
    pub profile: &'a str,
    /// More compiler arguments (`-enable-16bit-types`).
    pub arguments: &'a [&'a str],
}

impl Dxc {
    /// Loads the compiler [`find`] finds.
    ///
    /// # Errors
    ///
    /// [`DxcError`] when there is none or it does not load.
    pub fn load() -> Result<Dxc, DxcError> {
        Dxc::load_from(&find()?)
    }

    /// The process's compiler ([`Dxc::load`] once, kept loaded).
    ///
    /// # Errors
    ///
    /// The error of the first load, on every call.
    pub fn shared() -> Result<&'static Dxc, DxcError> {
        SHARED.get_or_init(Dxc::load).as_ref().map_err(Clone::clone)
    }

    /// Loads `dxcompiler.dll` at `path` and the `dxil.dll` beside it.
    ///
    /// # Errors
    ///
    /// [`DxcError`] when a module does not load or has no entry point.
    pub fn load_from(path: &Path) -> Result<Dxc, DxcError> {
        let validator_path = path.with_file_name("dxil.dll");
        let validator = load(&validator_path)?;
        let create_validator = entry_point(&validator, &validator_path)?;
        let compiler = load(path)?;
        let create_compiler = entry_point(&compiler, path)?;
        Ok(Dxc {
            _compiler: compiler,
            _validator: validator,
            create_compiler,
            create_validator,
            path: path.to_owned(),
            slots: Slots {
                free: Mutex::new(MAX_CONCURRENT),
                freed: Condvar::new(),
            },
        })
    }

    /// The compiler's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Compiles `job`, then validates and signs the result.
    ///
    /// # Errors
    ///
    /// [`DxcError::Compile`] or [`DxcError::Validate`] with DXC's message,
    /// [`DxcError::TooLarge`] past the limits, [`DxcError::Call`] when DXC
    /// itself fails.
    pub fn compile(&self, job: &Job<'_>) -> Result<Compiled, DxcError> {
        if job.source.len() > MAX_SOURCE_BYTES {
            return Err(DxcError::TooLarge {
                what: "source",
                bytes: job.source.len(),
            });
        }
        let _slot = self.slots.take();
        let started = Instant::now();
        let (blob, warnings) = self.run_compiler(job)?;
        let compile_time = started.elapsed();
        let started = Instant::now();
        self.run_validator(&blob)?;
        let validate_time = started.elapsed();
        let dxil = blob_bytes(&blob);
        if dxil.len() > MAX_OUTPUT_BYTES {
            return Err(DxcError::TooLarge {
                what: "output",
                bytes: dxil.len(),
            });
        }
        Ok(Compiled {
            dxil,
            warnings,
            compile_time,
            validate_time,
        })
    }

    fn arguments(job: &Job<'_>) -> Arguments {
        let mut strings: Vec<HSTRING> = ["-E", job.entry, "-T", job.profile, "-Vd"]
            .iter()
            .map(|s| HSTRING::from(*s))
            .collect();
        strings.extend(job.arguments.iter().map(|s| HSTRING::from(*s)));
        Arguments { strings }
    }

    fn run_compiler(&self, job: &Job<'_>) -> Result<(IDxcBlob, String), DxcError> {
        let compiler: IDxcCompiler3 = create(self.create_compiler, &CLSID_DxcCompiler)?;
        let arguments = Dxc::arguments(job);
        let pointers = arguments.pointers();
        let buffer = DxcBuffer {
            Ptr: job.source.as_ptr().cast(),
            Size: job.source.len(),
            Encoding: DXC_CP_UTF8.0,
        };
        // SAFETY: `buffer` describes `job.source`, and `pointers` the
        // NUL-terminated strings in `arguments`; both outlive the call.
        // No include handler: the source includes nothing.
        let result: IDxcResult =
            unsafe { compiler.Compile(&raw const buffer, Some(&pointers), None) }
                .map_err(|e| call_error("IDxcCompiler3::Compile", &e))?;
        let text = output(&result, DXC_OUT_ERRORS)
            .map(|b| message(&blob_bytes(&b)))
            .unwrap_or_default();
        if status(&result, "IDxcResult::GetStatus")?.is_err() {
            return Err(DxcError::Compile(text));
        }
        let object = output(&result, DXC_OUT_OBJECT)
            .ok_or_else(|| DxcError::Compile("no object output".into()))?;
        Ok((object, text))
    }

    fn run_validator(&self, blob: &IDxcBlob) -> Result<(), DxcError> {
        let validator: IDxcValidator = create(self.create_validator, &CLSID_DxcValidator)?;
        // SAFETY: `blob` is a live blob the compiler made, which the
        // validator may sign in place (`InPlaceEdit`).
        let result = unsafe { validator.Validate(blob, DxcValidatorFlags_InPlaceEdit) }
            .map_err(|e| call_error("IDxcValidator::Validate", &e))?;
        if status(&result, "IDxcOperationResult::GetStatus")?.is_ok() {
            return Ok(());
        }
        // SAFETY: `result` is a live operation result.
        let errors = unsafe { result.GetErrorBuffer() }
            .map(|b| message(&blob_bytes(&b.into())))
            .unwrap_or_default();
        Err(DxcError::Validate(errors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMPUTE: &str = "RWByteAddressBuffer o : register(u0);\n\
        [numthreads(64, 1, 1)] void main(uint i : SV_DispatchThreadID) { o.Store(i * 4, i * 3); }\n";

    fn dxc() -> Option<Dxc> {
        match Dxc::load() {
            Ok(d) => Some(d),
            Err(DxcError::NotFound) => {
                eprintln!("no DXC on this host; skipped");
                None
            }
            Err(e) => panic!("DXC does not load: {e}"),
        }
    }

    fn job<'a>(source: &'a str, profile: &'a str) -> Job<'a> {
        Job {
            source,
            entry: "main",
            profile,
            arguments: &[],
        }
    }

    #[test]
    fn sdk_folder_names_parse_as_versions() {
        assert_eq!(sdk_version("10.0.26100.0"), Some(vec![10, 0, 26100, 0]));
        assert!(sdk_version("10.0.26100.0") > sdk_version("10.0.22621.0"));
        assert_eq!(sdk_version("x64"), None);
        assert_eq!(sdk_version("arm64"), None);
    }

    #[test]
    fn a_compute_program_compiles_validates_and_is_signed() {
        let Some(dxc) = dxc() else { return };
        let out = dxc.compile(&job(COMPUTE, "cs_6_6")).expect("compiles");
        assert_eq!(out.dxil.get(..4), Some(&b"DXBC"[..]));
        // A signed container has a non-zero digest (bytes 4..20).
        assert!(
            out.dxil[4..20].iter().any(|&b| b != 0),
            "the container is signed"
        );
    }

    #[test]
    fn a_syntax_error_is_a_compile_error_with_dxcs_message() {
        let Some(dxc) = dxc() else { return };
        let e = dxc.compile(&job("void main( {", "cs_6_6")).unwrap_err();
        match e {
            DxcError::Compile(m) => assert!(m.contains("error"), "{m}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn compiles_run_on_many_threads_at_once() {
        let Some(dxc) = dxc() else { return };
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|_| s.spawn(|| dxc.compile(&job(COMPUTE, "cs_6_6")).map(|c| c.dxil.len())))
                .collect();
            for h in handles {
                assert!(h.join().expect("joins").expect("compiles") > 0);
            }
        });
        assert_eq!(*dxc.slots.free.lock().unwrap(), MAX_CONCURRENT);
    }

    #[test]
    fn an_oversized_source_is_refused_before_dxc() {
        let Some(dxc) = dxc() else { return };
        let big = " ".repeat(MAX_SOURCE_BYTES + 1);
        assert!(matches!(
            dxc.compile(&job(&big, "cs_6_6")),
            Err(DxcError::TooLarge { what: "source", .. })
        ));
    }
}
