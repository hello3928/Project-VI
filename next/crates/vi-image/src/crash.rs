//! The crash reporter: a vectored exception handler that names a fault as
//! `module+rva`, with the registers and the return addresses of the
//! faulting thread, and appends it to a log file.
//!
//! A vectored handler sees every exception first, including those the
//! title catches itself, so it reports only the kinds that end a process
//! when nobody handles them (access violations, illegal and privileged
//! instructions, division by zero, stack overflow, breakpoints), always
//! continues the search, and stops after [`MAX_REPORTS`] reports.
//!
//! Several runs may append to one log, so every line the reporter writes
//! starts with the process id and the time since installation, and an
//! installation starts with a line saying when it began.
//!
//! The handler does not allocate: it formats into a buffer made at install
//! time, guarded by a lock it only tries for a bounded time, and writes the
//! report with one append to a file opened at install time. Modules are
//! named from a fixed table the runtime fills ([`CrashReporter::add_image`]),
//! then from the OS's module list. The handler's state is the crate's one
//! process-wide value, as a process has one set of vectored handlers;
//! [`CrashReporter`] is the guard that installs and removes it.

use std::ffi::c_void;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, TryLockError};

use windows_sys::Win32::Foundation::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_STACK_OVERFLOW, HMODULE,
    NTSTATUS,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
    RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows_sys::Win32::System::SystemInformation::{GetLocalTime, GetTickCount64};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, GetCurrentThreadStackLimits,
};

use crate::{ImageError, MappedImage};

/// Reports written per installation; later faults are only counted.
pub const MAX_REPORTS: u64 = 32;
/// Modules the reporter can name from its own table.
pub const MAX_MODULES: usize = 64;
/// Bytes of a module name kept in the table.
const MODULE_NAME_LEN: usize = 64;
/// Bytes of one report; longer reports are cut.
const REPORT_LEN: usize = 4096;
/// Return addresses listed per report.
const MAX_FRAMES: usize = 24;
/// Attempts at the report lock before a report is dropped.
const MAX_LOCK_ATTEMPTS: usize = 10_000;
/// `EXCEPTION_CONTINUE_SEARCH`.
const CONTINUE_SEARCH: i32 = 0;
/// `MAX_PATH`.
const MAX_PATH: usize = 260;
/// `MAX_PATH`, as the API takes it.
const MAX_PATH_U32: u32 = 260;

/// The exceptions that are reported.
const REPORTED: [NTSTATUS; 6] = [
    EXCEPTION_ACCESS_VIOLATION,
    EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_PRIV_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO,
    EXCEPTION_STACK_OVERFLOW,
    EXCEPTION_BREAKPOINT,
];

/// One module the runtime registered: published by a non-zero `base`.
struct ModuleSlot {
    base: AtomicUsize,
    size: AtomicUsize,
    name_len: AtomicUsize,
    name: [AtomicU8; MODULE_NAME_LEN],
}

impl ModuleSlot {
    const fn new() -> Self {
        Self {
            base: AtomicUsize::new(0),
            size: AtomicUsize::new(0),
            name_len: AtomicUsize::new(0),
            name: [const { AtomicU8::new(0) }; MODULE_NAME_LEN],
        }
    }
}

/// What the handler formats into and writes to, under one lock.
struct Writer {
    file: Option<File>,
    report: [u8; REPORT_LEN],
    /// Room for `RtlVirtualUnwind`, which needs a 16-byte aligned context.
    context: Aligned,
}

#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// The process-wide reporter state.
struct State {
    installed: AtomicBool,
    /// `GetTickCount64` at installation.
    started_ms: AtomicU64,
    reports: AtomicU64,
    dropped: AtomicU64,
    modules: [ModuleSlot; MAX_MODULES],
    /// Serialises `add_module` and `remove_module`; the handler only reads.
    registry: Mutex<()>,
    writer: Mutex<Writer>,
}

static STATE: State = State {
    installed: AtomicBool::new(false),
    started_ms: AtomicU64::new(0),
    reports: AtomicU64::new(0),
    dropped: AtomicU64::new(0),
    modules: [const { ModuleSlot::new() }; MAX_MODULES],
    registry: Mutex::new(()),
    writer: Mutex::new(Writer {
        file: None,
        report: [0; REPORT_LEN],
        // SAFETY: CONTEXT is plain data, for which all zeroes is valid.
        context: Aligned(unsafe { std::mem::zeroed() }),
    }),
};

/// The installed crash reporter; dropping it removes the handler and
/// closes the log.
#[derive(Debug)]
pub struct CrashReporter {
    handle: *mut c_void,
}

// SAFETY: the handle is a process-wide registration; removing it from
// another thread is allowed.
unsafe impl Send for CrashReporter {}
// SAFETY: shared references only touch the atomic, locked state.
unsafe impl Sync for CrashReporter {}

impl CrashReporter {
    /// Installs the handler, appending reports to `log` (created if absent).
    ///
    /// # Errors
    /// [`ImageError::CrashReporterActive`] when one is installed already;
    /// [`ImageError::Io`] when the log cannot be opened.
    pub fn install(log: &Path) -> Result<Self, ImageError> {
        if STATE.installed.swap(true, Ordering::AcqRel) {
            return Err(ImageError::CrashReporterActive);
        }
        let file = match File::options().create(true).append(true).open(log) {
            Ok(file) => file,
            Err(error) => {
                STATE.installed.store(false, Ordering::Release);
                return Err(error.into());
            }
        };
        writer().file = Some(file);
        STATE.reports.store(0, Ordering::Relaxed);
        STATE.dropped.store(0, Ordering::Relaxed);
        // SAFETY: no preconditions.
        STATE
            .started_ms
            .store(unsafe { GetTickCount64() }, Ordering::Relaxed);
        write_started();
        // SAFETY: registers a handler that only reads the exception it is given.
        let handle = unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
        if handle.is_null() {
            writer().file = None;
            STATE.installed.store(false, Ordering::Release);
            return Err(ImageError::last_os("AddVectoredExceptionHandler"));
        }
        Ok(Self { handle })
    }

    /// Names addresses in `image` as its name plus an RVA.
    ///
    /// # Errors
    /// [`ImageError::TooMany`] when [`MAX_MODULES`] modules are registered.
    pub fn add_image(&self, image: &MappedImage) -> Result<(), ImageError> {
        self.add_module(image.name(), image.base(), image.size())
    }

    /// Names addresses in `base..base + size` as `name` plus an offset.
    /// Names longer than 64 bytes are cut.
    ///
    /// # Panics
    /// When `base` is 0, which no module has.
    ///
    /// # Errors
    /// [`ImageError::TooMany`] when [`MAX_MODULES`] modules are registered.
    pub fn add_module(&self, name: &str, base: usize, size: usize) -> Result<(), ImageError> {
        assert!(base != 0, "a module has a base");
        let _registry = STATE
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = STATE
            .modules
            .iter()
            .find(|slot| slot.base.load(Ordering::Acquire) == 0)
            .ok_or(ImageError::TooMany {
                what: "crash reporter modules",
                max: MAX_MODULES,
            })?;
        let name = name.as_bytes();
        let len = name.len().min(MODULE_NAME_LEN);
        for (cell, &byte) in slot.name.iter().zip(name) {
            cell.store(byte, Ordering::Relaxed);
        }
        slot.name_len.store(len, Ordering::Relaxed);
        slot.size.store(size, Ordering::Relaxed);
        slot.base.store(base, Ordering::Release);
        Ok(())
    }

    /// Forgets the module that starts at `base`.
    pub fn remove_module(&self, base: usize) {
        let _registry = STATE
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in &STATE.modules {
            if slot.base.load(Ordering::Acquire) == base {
                slot.base.store(0, Ordering::Release);
            }
        }
    }

    /// Appends `event` to the log as one line, with the process id and the
    /// time, so the faults around it can be placed (the title ending, say).
    pub fn note(&self, event: &str) {
        let mut writer = writer();
        let Writer { file, report, .. } = &mut *writer;
        let mut out = Report::new(report);
        write_prefix(&mut out);
        let _ = writeln!(out, "{event}");
        let len = out.len;
        if let (Some(file), Some(bytes)) = (file.as_mut(), report.get(..len)) {
            // A failed write has nowhere to be reported.
            let _ = file.write(bytes);
        }
    }

    /// Reports written so far, and faults seen but not written.
    #[must_use]
    pub fn counts(&self) -> (u64, u64) {
        (
            STATE.reports.load(Ordering::Relaxed),
            STATE.dropped.load(Ordering::Relaxed),
        )
    }
}

impl Drop for CrashReporter {
    fn drop(&mut self) {
        // SAFETY: removes the registration `install` made.
        let removed = unsafe { RemoveVectoredExceptionHandler(self.handle) };
        debug_assert!(removed != 0, "removing our own handler");
        // A handler still running holds the writer; this waits for it.
        writer().file = None;
        let _registry = STATE
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in &STATE.modules {
            slot.base.store(0, Ordering::Release);
        }
        STATE.installed.store(false, Ordering::Release);
    }
}

/// Writes the line that starts an installation: the process and the local
/// time.
fn write_started() {
    // SAFETY: SYSTEMTIME is plain data, for which all zeroes is valid.
    let mut now = unsafe { std::mem::zeroed() };
    // SAFETY: writes the local time into `now`.
    unsafe { GetLocalTime(&raw mut now) };
    let mut writer = writer();
    let Writer { file, report, .. } = &mut *writer;
    let mut out = Report::new(report);
    write_prefix(&mut out);
    let _ = writeln!(
        out,
        "reporting from {:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond
    );
    let len = out.len;
    if let (Some(file), Some(bytes)) = (file.as_mut(), report.get(..len)) {
        // A failed write has nowhere to be reported.
        let _ = file.write(bytes);
    }
}

/// Writes `vi-image: [pid P, S s] `: the process, and the seconds since
/// installation to a tenth.
fn write_prefix(out: &mut Report<'_>) {
    // SAFETY: no preconditions.
    let pid = unsafe { GetCurrentProcessId() };
    // SAFETY: no preconditions.
    let now = unsafe { GetTickCount64() };
    let ms = now.saturating_sub(STATE.started_ms.load(Ordering::Relaxed));
    let _ = write!(
        out,
        "vi-image: [pid {pid}, {}.{} s] ",
        ms / 1000,
        ms % 1000 / 100
    );
}

/// The writer, waiting for it.
fn writer() -> std::sync::MutexGuard<'static, Writer> {
    STATE
        .writer
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The writer, trying at most `attempts` times.
fn lock_writer(attempts: usize) -> Option<std::sync::MutexGuard<'static, Writer>> {
    for _ in 0..attempts {
        match STATE.writer.try_lock() {
            Ok(writer) => return Some(writer),
            Err(TryLockError::Poisoned(poisoned)) => return Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => std::hint::spin_loop(),
        }
    }
    None
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes valid exception pointers to the handler.
    let pointers = unsafe { &*info };
    // SAFETY: as above, the record is valid while the handler runs.
    let record = unsafe { &*pointers.ExceptionRecord };
    // SAFETY: as above, and so is the context.
    let context = unsafe { &*pointers.ContextRecord };
    if !REPORTED.contains(&record.ExceptionCode) {
        return CONTINUE_SEARCH;
    }
    if STATE.reports.fetch_add(1, Ordering::Relaxed) >= MAX_REPORTS {
        STATE.dropped.fetch_add(1, Ordering::Relaxed);
        return CONTINUE_SEARCH;
    }
    let Some(mut writer) = lock_writer(MAX_LOCK_ATTEMPTS) else {
        STATE.dropped.fetch_add(1, Ordering::Relaxed);
        return CONTINUE_SEARCH;
    };
    let Writer {
        file,
        report,
        context: scratch,
    } = &mut *writer;
    let mut out = Report::new(report);
    write_report(&mut out, record, context, scratch);
    let len = out.len;
    if let (Some(file), Some(bytes)) = (file.as_mut(), report.get(..len)) {
        // One append per report keeps concurrent reports apart; a failed
        // write has nowhere to be reported.
        let _ = file.write(bytes);
    }
    CONTINUE_SEARCH
}

fn write_report(
    out: &mut Report<'_>,
    record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD,
    context: &CONTEXT,
    scratch: &mut Aligned,
) {
    let code = record.ExceptionCode;
    let at = record.ExceptionAddress as usize;
    // SAFETY: no preconditions.
    let thread = unsafe { GetCurrentThreadId() };
    write_prefix(out);
    let _ = write!(
        out,
        "exception {:#010x} on thread {thread} at ",
        code.cast_unsigned()
    );
    locate(out, at);
    let information = record.ExceptionInformation;
    if code == EXCEPTION_ACCESS_VIOLATION && record.NumberParameters >= 2 {
        let kind = match information[0] {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        let _ = write!(out, " ({kind} of {:#x})", information[1]);
    }
    let c = context;
    let _ = write!(
        out,
        "\n  rip {:#x} rsp {:#x} rbp {:#x} eflags {:#x}\n  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x}\n  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}\n",
        c.Rip,
        c.Rsp,
        c.Rbp,
        c.EFlags,
        c.Rax,
        c.Rbx,
        c.Rcx,
        c.Rdx,
        c.Rsi,
        c.Rdi,
        c.R8,
        c.R9,
        c.R10,
        c.R11,
        c.R12,
        c.R13,
        c.R14,
        c.R15
    );
    // A stack overflow leaves too little stack to unwind with.
    if code != EXCEPTION_STACK_OVERFLOW {
        scratch.0 = *context;
        write_frames(out, &mut scratch.0);
    }
}

/// Lists the return addresses of the frames above the fault, by the unwind
/// data registered for each image. Code without unwind data is taken to
/// have its return address at `rsp`.
fn write_frames(out: &mut Report<'_>, context: &mut CONTEXT) {
    let (mut low, mut high) = (0, 0);
    // SAFETY: writes the current thread's stack bounds.
    unsafe { GetCurrentThreadStackLimits(&raw mut low, &raw mut high) };
    for frame in 0..MAX_FRAMES {
        let rsp = usize::try_from(context.Rsp).unwrap_or(0);
        if rsp < low || rsp.saturating_add(8) > high || context.Rip == 0 {
            return;
        }
        let mut image_base = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe {
            RtlLookupFunctionEntry(context.Rip, &raw mut image_base, std::ptr::null_mut())
        };
        if entry.is_null() {
            // SAFETY: `rsp` is inside this thread's stack (checked above).
            context.Rip = unsafe { (rsp as *const u64).read() };
            context.Rsp += 8;
        } else {
            let (mut data, mut frame_pointer) = (std::ptr::null_mut(), 0);
            // SAFETY: `entry` belongs to `image_base`; `context` is our
            // aligned copy, not the thread's own.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image_base,
                    context.Rip,
                    entry,
                    context,
                    &raw mut data,
                    &raw mut frame_pointer,
                    std::ptr::null_mut(),
                )
            };
        }
        if context.Rip == 0 {
            return;
        }
        let _ = write!(out, "  #{frame:<2} ");
        locate(out, usize::try_from(context.Rip).unwrap_or(0));
        let _ = out.write_str("\n");
    }
}

/// Writes `module+rva` for `address`, or the bare address.
fn locate(out: &mut Report<'_>, address: usize) {
    for slot in &STATE.modules {
        let base = slot.base.load(Ordering::Acquire);
        let size = slot.size.load(Ordering::Relaxed);
        if base != 0 && address.wrapping_sub(base) < size {
            let len = slot.name_len.load(Ordering::Relaxed).min(MODULE_NAME_LEN);
            for cell in slot.name.iter().take(len) {
                out.push(cell.load(Ordering::Relaxed));
            }
            let _ = write!(out, "+{:#x}", address - base);
            return;
        }
    }
    if !locate_system_module(out, address) {
        let _ = write!(out, "{address:#x}");
    }
}

/// Names `address` from the OS's module list; `false` when it is in none.
fn locate_system_module(out: &mut Report<'_>, address: usize) -> bool {
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &raw mut module,
        )
    };
    if found == 0 {
        return false;
    }
    let mut path = [0u16; MAX_PATH];
    // SAFETY: `module` is loaded; the buffer's length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), MAX_PATH_U32) };
    let path = path.get(..crate::pe::reader::widen(len)).unwrap_or(&[]);
    let start = path
        .iter()
        .rposition(|&c| c == u16::from(b'\\'))
        .map_or(0, |i| i + 1);
    for c in char::decode_utf16(path.get(start..).unwrap_or(&[]).iter().copied()) {
        let _ = out.write_char(c.unwrap_or(char::REPLACEMENT_CHARACTER));
    }
    let _ = write!(out, "+{:#x}", address.wrapping_sub(module as usize));
    true
}

/// A fixed buffer that formatted text is written into; text past its end
/// is dropped.
struct Report<'a> {
    buffer: &'a mut [u8; REPORT_LEN],
    len: usize,
}

impl<'a> Report<'a> {
    fn new(buffer: &'a mut [u8; REPORT_LEN]) -> Self {
        Self { buffer, len: 0 }
    }

    fn push(&mut self, byte: u8) {
        if let Some(cell) = self.buffer.get_mut(self.len) {
            *cell = byte;
            self.len += 1;
        }
    }
}

impl std::fmt::Write for Report<'_> {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        let room = REPORT_LEN - self.len;
        let take = text.len().min(room);
        if let (Some(target), Some(source)) = (
            self.buffer.get_mut(self.len..self.len + take),
            text.as_bytes().get(..take),
        ) {
            target.copy_from_slice(source);
            self.len += take;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_cuts_text_at_its_end() {
        let mut buffer = [0u8; REPORT_LEN];
        let mut report = Report::new(&mut buffer);
        for _ in 0..REPORT_LEN {
            let _ = report.write_str("ab");
        }
        assert_eq!(report.len, REPORT_LEN);
        report.push(b'x');
        assert_eq!(report.len, REPORT_LEN);
    }

    #[test]
    fn host_modules_are_named_from_the_system() {
        let mut buffer = [0u8; REPORT_LEN];
        let mut report = Report::new(&mut buffer);
        let address = a_report_cuts_text_at_its_end as fn() as usize;
        assert!(locate_system_module(&mut report, address));
        let len = report.len;
        let text = std::str::from_utf8(&buffer[..len]).unwrap();
        assert!(text.contains(".exe+0x"), "{text}");
    }
}
