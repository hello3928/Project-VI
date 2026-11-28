//! The runner's part of the frame breakdown `PVI_FRAME_TIMING` turns on
//! (`vi_core::timing`): which threads of the process use the CPU, and in
//! whose code.
//!
//! A thread of ours looks at every thread of the process once a second
//! (`GetThreadTimes`), and samples the ones that used the most CPU in the
//! last second ([`HOT_THREADS`]) every [`SAMPLE_MS`]: each is suspended,
//! its instruction pointer read, and resumed. The pointer is counted
//! against the module it lies in, the title's images (which Windows does
//! not list, as we map them) or a host module, and, in a module's code, by
//! its offset to 16 bytes, so a report names the places that take the
//! time (offsets in our executable resolve with its PDB).
//!
//! Every [`REPORT_INTERVAL`] it logs, for the threads that used the most
//! CPU, their share of a processor and of their samples by module, and
//! the offsets sampled most. Nothing is allocated while a thread is
//! suspended: the sampler only reads the context into a value of its own
//! and looks the pointer up in tables made before. A thread that cannot
//! be opened or suspended is left alone.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    CloseHandle, FILETIME, HANDLE, HMODULE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_CONTROL_AMD64, GetThreadContext,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32EnumProcessModules, K32GetModuleBaseNameA, K32GetModuleInformation, MODULEINFO,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription,
    GetThreadTimes, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT,
    THREAD_QUERY_LIMITED_INFORMATION, THREAD_SUSPEND_RESUME,
};

/// How often the hot threads are sampled.
pub const SAMPLE_MS: u64 = 1;

/// How many threads are sampled: those that used the most CPU in the last
/// second.
pub const HOT_THREADS: usize = 8;

/// The most threads followed.
const MAX_THREADS: usize = 512;

/// The most modules told apart; pointers in others count as unknown.
const MAX_MODULES: usize = 128;

/// Bytes of a module name kept.
const NAME_BYTES: usize = 32;

/// Slots of the offset table (module and offset to 16 bytes).
const OFFSET_SLOTS: usize = 16_384;

/// How often the report is logged.
pub const REPORT_INTERVAL: Duration = Duration::from_secs(10);

/// How many threads and offsets a report names.
const REPORTED_THREADS: usize = 10;
const REPORTED_OFFSETS: usize = 30;

/// A module: its address range and name.
#[derive(Clone, Copy)]
struct Module {
    base: usize,
    end: usize,
    name: [u8; NAME_BYTES],
}

impl Module {
    fn name(&self) -> &str {
        let len = self.name.iter().position(|&b| b == 0).unwrap_or(NAME_BYTES);
        std::str::from_utf8(&self.name[..len]).unwrap_or("?")
    }
}

/// `name`, cut to fit.
fn short_name(name: &[u8]) -> [u8; NAME_BYTES] {
    let mut out = [0; NAME_BYTES];
    let n = name.len().min(NAME_BYTES - 1);
    out[..n].copy_from_slice(&name[..n]);
    out
}

/// The modules of the process and the title's images, each kept at the
/// index it was first seen at (samples are counted by index), and their
/// indices sorted by base for the lookup.
struct Modules {
    list: Vec<Module>,
    by_base: Vec<usize>,
}

impl Modules {
    fn new() -> Self {
        Self {
            list: Vec::with_capacity(MAX_MODULES),
            by_base: Vec::with_capacity(MAX_MODULES),
        }
    }

    /// Adds the modules not seen before.
    fn refresh(&mut self) {
        if let Some(images) = vi_hle::runtime().title_images() {
            for image in images.images() {
                self.push(image.base(), image.size(), image.name().as_bytes());
            }
        }
        let mut handles: [HMODULE; MAX_MODULES] = [core::ptr::null_mut(); MAX_MODULES];
        let mut needed = 0;
        // SAFETY: returns a constant pseudo-handle; no preconditions.
        let process = unsafe { GetCurrentProcess() };
        let bytes = u32::try_from(size_of_val(&handles)).unwrap_or(0);
        // SAFETY: fills at most `bytes` of `handles` with this process's
        // modules.
        if unsafe { K32EnumProcessModules(process, handles.as_mut_ptr(), bytes, &raw mut needed) }
            == 0
        {
            return;
        }
        let count = (needed as usize / size_of::<HMODULE>()).min(MAX_MODULES);
        for &module in &handles[..count] {
            let mut info = MODULEINFO {
                lpBaseOfDll: core::ptr::null_mut(),
                SizeOfImage: 0,
                EntryPoint: core::ptr::null_mut(),
            };
            let size = u32::try_from(size_of::<MODULEINFO>()).unwrap_or(0);
            // SAFETY: a module of this process and a structure of `size`.
            if unsafe { K32GetModuleInformation(process, module, &raw mut info, size) } == 0 {
                continue;
            }
            let mut name = [0_u8; 64];
            // SAFETY: writes at most 64 bytes of the module's name.
            let len = unsafe { K32GetModuleBaseNameA(process, module, name.as_mut_ptr(), 64) };
            let len = (len as usize).min(name.len());
            self.push(
                info.lpBaseOfDll.addr(),
                info.SizeOfImage as usize,
                &name[..len],
            );
        }
        self.by_base.clear();
        self.by_base.extend(0..self.list.len());
        let list = &self.list;
        self.by_base.sort_unstable_by_key(|&i| list[i].base);
    }

    fn push(&mut self, base: usize, size: usize, name: &[u8]) {
        if self.list.len() < MAX_MODULES && !self.list.iter().any(|m| m.base == base) {
            self.list.push(Module {
                base,
                end: base.saturating_add(size),
                name: short_name(name),
            });
        }
    }

    /// The index of the module holding `address`.
    fn find(&self, address: usize) -> Option<usize> {
        let after = self
            .by_base
            .partition_point(|&i| self.list[i].base <= address);
        let at = self.by_base[after.checked_sub(1)?];
        (address < self.list[at].end).then_some(at)
    }
}

/// One thread followed.
struct Followed {
    id: u32,
    handle: HANDLE,
    /// Its CPU time (kernel and user, 100 ns) at the last look.
    last_cpu: u64,
    /// CPU time in the last second and since the last report.
    second: u64,
    interval: u64,
    /// Samples since the last report, by module (the last: unknown).
    samples: [u32; MAX_MODULES + 1],
    seen: bool,
}

impl Followed {
    fn total_samples(&self) -> u32 {
        self.samples.iter().sum()
    }
}

impl Drop for Followed {
    fn drop(&mut self) {
        // SAFETY: a handle this entry opened and owns.
        unsafe { CloseHandle(self.handle) };
    }
}

/// The CPU time of `thread`, in 100 ns units.
fn cpu_time(thread: HANDLE) -> Option<u64> {
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: a thread handle with query rights and four out values.
    let ok = unsafe {
        GetThreadTimes(
            thread,
            &raw mut created,
            &raw mut exited,
            &raw mut kernel,
            &raw mut user,
        )
    };
    let value = |t: FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
    (ok != 0).then(|| value(kernel) + value(user))
}

/// A context with the alignment `GetThreadContext` asks for.
#[repr(C, align(16))]
struct AlignedContext(CONTEXT);

/// The instruction pointer of `thread`, suspended for the read.
fn sample(thread: HANDLE) -> Option<usize> {
    // SAFETY: a thread handle with suspend rights.
    if unsafe { SuspendThread(thread) } == u32::MAX {
        return None;
    }
    // SAFETY: a plain structure, valid zeroed.
    let mut context: AlignedContext = unsafe { core::mem::zeroed() };
    context.0.ContextFlags = CONTEXT_CONTROL_AMD64;
    // SAFETY: a suspended thread with context rights, and an aligned
    // context with its flags set.
    let read = unsafe { GetThreadContext(thread, &raw mut context.0) } != 0;
    // SAFETY: resumes the thread suspended above.
    unsafe { ResumeThread(thread) };
    read.then(|| usize::try_from(context.0.Rip).unwrap_or(0))
}

/// Sampled offsets: (module index, offset / 16) and their counts.
struct Offsets {
    keys: Box<[u64]>,
    counts: Box<[u32]>,
}

impl Offsets {
    fn new() -> Self {
        Self {
            keys: vec![u64::MAX; OFFSET_SLOTS].into_boxed_slice(),
            counts: vec![0; OFFSET_SLOTS].into_boxed_slice(),
        }
    }

    fn add(&mut self, module: usize, offset: usize) {
        let key = (module as u64) << 40 | (offset as u64 >> 4);
        let home = usize::try_from(key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 50).unwrap_or(0);
        for step in 0..OFFSET_SLOTS {
            let at = (home + step) % OFFSET_SLOTS;
            if self.keys[at] == key || self.keys[at] == u64::MAX {
                self.keys[at] = key;
                self.counts[at] += 1;
                return;
            }
        }
    }

    fn clear(&mut self) {
        self.keys.fill(u64::MAX);
        self.counts.fill(0);
    }
}

/// What the sampler thread holds.
struct Sampler {
    process: u32,
    me: u32,
    modules: Modules,
    threads: Vec<Followed>,
    hot: [usize; HOT_THREADS],
    hot_count: usize,
    offsets: Offsets,
    samples: u64,
}

impl Sampler {
    fn new() -> Self {
        Self {
            // SAFETY: no arguments.
            process: unsafe { GetCurrentProcessId() },
            // SAFETY: no arguments.
            me: unsafe { GetCurrentThreadId() },
            modules: Modules::new(),
            threads: Vec::with_capacity(MAX_THREADS),
            hot: [0; HOT_THREADS],
            hot_count: 0,
            offsets: Offsets::new(),
            samples: 0,
        }
    }

    /// Looks at every thread of the process: new ones are followed, gone
    /// ones forgotten, and the hot ones picked.
    fn refresh(&mut self) {
        self.modules.refresh();
        for t in &mut self.threads {
            t.seen = false;
        }
        self.snapshot();
        self.threads.retain(|t| t.seen);
        for t in &mut self.threads {
            let now = cpu_time(t.handle).unwrap_or(t.last_cpu);
            t.second = now.saturating_sub(t.last_cpu);
            t.interval += t.second;
            t.last_cpu = now;
        }
        let mut order: [usize; MAX_THREADS] = core::array::from_fn(|i| i);
        let order = &mut order[..self.threads.len()];
        order.sort_unstable_by_key(|&i| core::cmp::Reverse(self.threads[i].second));
        self.hot_count = order.len().min(HOT_THREADS);
        self.hot[..self.hot_count].copy_from_slice(&order[..self.hot_count]);
    }

    /// Marks the threads of a snapshot as seen, opening new ones.
    fn snapshot(&mut self) {
        // SAFETY: a snapshot of every thread in the system.
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
        if snap == INVALID_HANDLE_VALUE {
            return;
        }
        let mut entry = THREADENTRY32 {
            dwSize: u32::try_from(size_of::<THREADENTRY32>()).unwrap_or(0),
            ..THREADENTRY32::default()
        };
        // SAFETY: a live snapshot and an entry of the size it says.
        let mut more = unsafe { Thread32First(snap, &raw mut entry) } != 0;
        let mut looked = 0;
        while more && looked < 1 << 20 {
            looked += 1;
            if entry.th32OwnerProcessID == self.process && entry.th32ThreadID != self.me {
                self.see(entry.th32ThreadID);
            }
            // SAFETY: as above.
            more = unsafe { Thread32Next(snap, &raw mut entry) } != 0;
        }
        // SAFETY: the snapshot made above.
        unsafe { CloseHandle(snap) };
    }

    fn see(&mut self, id: u32) {
        if let Some(t) = self.threads.iter_mut().find(|t| t.id == id) {
            t.seen = true;
            return;
        }
        if self.threads.len() >= MAX_THREADS {
            return;
        }
        let rights = THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION;
        // SAFETY: opens a thread of this process by id.
        let handle = unsafe { OpenThread(rights, 0, id) };
        if handle.is_null() {
            return;
        }
        self.threads.push(Followed {
            id,
            handle,
            last_cpu: cpu_time(handle).unwrap_or(0),
            second: 0,
            interval: 0,
            samples: [0; MAX_MODULES + 1],
            seen: true,
        });
    }

    /// Samples each hot thread once.
    fn sample_hot(&mut self) {
        for &at in &self.hot[..self.hot_count] {
            let Some(t) = self.threads.get_mut(at) else {
                continue;
            };
            let Some(ip) = sample(t.handle) else {
                continue;
            };
            self.samples += 1;
            match self.modules.find(ip) {
                Some(m) => {
                    t.samples[m] += 1;
                    self.offsets.add(m, ip - self.modules.list[m].base);
                }
                None => t.samples[MAX_MODULES] += 1,
            }
        }
    }
}

/// The sampler thread, while `PVI_FRAME_TIMING` is set.
pub struct Profiler {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Profiler {
    /// Starts the sampler when timing is on.
    #[must_use]
    pub fn start() -> Option<Self> {
        if !vi_core::timing::enabled() {
            return None;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("pvi profiler".into())
            .spawn(move || run(&flag))
            .inspect_err(|error| tracing::warn!(%error, "no profiler"))
            .ok()?;
        Some(Self {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Profiler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The sampler's loop, until `stop`.
fn run(stop: &AtomicBool) {
    let mut sampler = Sampler::new();
    let mut refreshed = Instant::now();
    let mut reported = Instant::now();
    sampler.refresh();
    while !stop.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(SAMPLE_MS));
        sampler.sample_hot();
        if refreshed.elapsed() >= Duration::from_secs(1) {
            sampler.refresh();
            refreshed = Instant::now();
        }
        if reported.elapsed() >= REPORT_INTERVAL {
            report(&mut sampler, reported.elapsed());
            reported = Instant::now();
        }
    }
}

/// Logs the report and starts the counts again.
fn report(s: &mut Sampler, over: Duration) {
    let span = u64::try_from(over.as_nanos() / 100)
        .unwrap_or(u64::MAX)
        .max(1);
    let mut order: Vec<usize> = (0..s.threads.len()).collect();
    order.sort_unstable_by_key(|&i| core::cmp::Reverse(s.threads[i].interval));
    for &i in order.iter().take(REPORTED_THREADS) {
        let t = &s.threads[i];
        let cpu = t.interval * 100 / span;
        tracing::info!(
            thread = t.id,
            name = %thread_name(t.handle),
            cpu_percent = cpu,
            samples = t.total_samples(),
            "thread cpu: {}",
            ModuleShares { t, modules: &s.modules }
        );
    }
    log_offsets(s);
    for t in &mut s.threads {
        t.interval = 0;
        t.samples = [0; MAX_MODULES + 1];
    }
    s.offsets.clear();
    s.samples = 0;
}

/// A thread's samples by module, largest first.
struct ModuleShares<'a> {
    t: &'a Followed,
    modules: &'a Modules,
}

impl core::fmt::Display for ModuleShares<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let total = self.t.total_samples().max(1);
        let mut order: [usize; MAX_MODULES + 1] = core::array::from_fn(|i| i);
        order.sort_unstable_by_key(|&m| core::cmp::Reverse(self.t.samples[m]));
        for &m in order.iter().take(5).filter(|&&m| self.t.samples[m] > 0) {
            let name = self.modules.list.get(m).map_or("unknown", Module::name);
            write!(f, "{name}={}% ", self.t.samples[m] * 100 / total)?;
        }
        Ok(())
    }
}

/// Logs the offsets sampled most.
fn log_offsets(s: &Sampler) {
    let mut top: Vec<(u32, u64)> = s
        .offsets
        .keys
        .iter()
        .zip(s.offsets.counts.iter())
        .filter(|(k, _)| **k != u64::MAX)
        .map(|(&k, &c)| (c, k))
        .collect();
    top.sort_unstable_by_key(|&(c, _)| core::cmp::Reverse(c));
    let mut line = String::new();
    for (count, key) in top.into_iter().take(REPORTED_OFFSETS) {
        let module = usize::try_from(key >> 40).unwrap_or(usize::MAX);
        let name = s.modules.list.get(module).map_or("?", Module::name);
        let offset = (key & ((1 << 40) - 1)) << 4;
        let _ = write!(line, "{name}+{offset:#x}={count} ");
    }
    tracing::info!(samples = s.samples, "hot offsets: {line}");
}

/// The thread's description, or nothing.
fn thread_name(thread: HANDLE) -> String {
    let mut text: windows_sys::core::PWSTR = core::ptr::null_mut();
    // SAFETY: a thread handle with query rights; the string is ours to
    // free.
    if unsafe { GetThreadDescription(thread, &raw mut text) } < 0 || text.is_null() {
        return String::new();
    }
    let mut len = 0;
    // SAFETY: a NUL-terminated string Windows made; the scan stops at its
    // terminator, and at 256 units at most.
    while len < 256 && unsafe { text.wrapping_add(len).read() } != 0 {
        len += 1;
    }
    // SAFETY: `len` units before the terminator are readable.
    let name = String::from_utf16_lossy(unsafe { core::slice::from_raw_parts(text, len) });
    // SAFETY: frees the string `GetThreadDescription` allocated.
    unsafe { windows_sys::Win32::Foundation::LocalFree(text.cast()) };
    name
}
