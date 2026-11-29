//! What the performance panel reads: the title's presents (frames a
//! second, frame times for the graph) and, twice a second, the system's
//! counters: CPU time of this process and of the system, memory in use,
//! and the adapter's video memory and budget.
//!
//! Every query fills a structure on the stack; nothing allocates. A query
//! that fails reads 0.

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Dxgi::{
    DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3,
};
use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};

use crate::xbox::overlay::Line;
use crate::xbox::overlay_panel::{GRAPH_BARS, Reading};

/// Presents remembered: the graph's frames and one more.
const HISTORY: usize = GRAPH_BARS + 1;
/// The window frames a second are counted over.
const WINDOW: Duration = Duration::from_secs(1);

/// The latest presents.
#[derive(Debug)]
pub(crate) struct FrameMeter {
    times: [Option<Instant>; HISTORY],
    /// Where the next present is written.
    next: usize,
}

impl FrameMeter {
    /// A meter that has seen no present.
    pub(crate) const fn new() -> Self {
        Self {
            times: [None; HISTORY],
            next: 0,
        }
    }

    /// Counts a present at `now`.
    pub(crate) fn tick(&mut self, now: Instant) {
        self.times[self.next] = Some(now);
        self.next = (self.next + 1) % HISTORY;
    }

    /// The present `back` presents before the newest (0 is the newest).
    fn back(&self, back: usize) -> Option<Instant> {
        let at = (self.next + HISTORY - 1 - back % HISTORY) % HISTORY;
        self.times[at]
    }

    /// Frames a second and the mean frame time in milliseconds over the
    /// presents within [`WINDOW`] of the newest; zeros before there are
    /// two.
    pub(crate) fn rate(&self) -> (f32, f32) {
        let Some(newest) = self.back(0) else {
            return (0.0, 0.0);
        };
        let mut oldest = newest;
        let mut intervals = 0_u16;
        for back in 1..HISTORY {
            match self.back(back) {
                Some(t) if newest.saturating_duration_since(t) <= WINDOW => {
                    oldest = t;
                    intervals += 1;
                }
                _ => break,
            }
        }
        let span = newest.saturating_duration_since(oldest).as_secs_f32();
        if intervals == 0 || span <= 0.0 {
            return (0.0, 0.0);
        }
        let n = f32::from(intervals);
        (n / span, span * 1000.0 / n)
    }

    /// The frame times in milliseconds, oldest first, into `out`; how
    /// many there are.
    pub(crate) fn bars(&self, out: &mut [f32; GRAPH_BARS]) -> usize {
        let mut count = 0;
        for back in 0..GRAPH_BARS {
            let (Some(later), Some(earlier)) = (self.back(back), self.back(back + 1)) else {
                break;
            };
            out[GRAPH_BARS - 1 - back] =
                later.saturating_duration_since(earlier).as_secs_f32() * 1000.0;
            count += 1;
        }
        out.copy_within(GRAPH_BARS - count.., 0);
        count
    }
}

/// CPU times as one count of 100 ns ticks.
fn ticks(t: FILETIME) -> u64 {
    u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)
}

/// CPU times at one moment: this process's, the system's busy and total.
#[derive(Clone, Copy, Debug, Default)]
struct CpuTimes {
    at: Option<Instant>,
    process: u64,
    busy: u64,
    total: u64,
}

impl CpuTimes {
    /// The times now.
    fn now() -> Self {
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: returns a constant pseudo-handle; no preconditions.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: this process's pseudo-handle and four structures to fill;
        // on failure they stay zero.
        unsafe {
            GetProcessTimes(
                process,
                &raw mut created,
                &raw mut exited,
                &raw mut kernel,
                &raw mut user,
            )
        };
        let process = ticks(kernel) + ticks(user);
        let (mut idle, mut sys_kernel, mut sys_user) = (zero, zero, zero);
        // SAFETY: three structures to fill; on failure they stay zero.
        unsafe { GetSystemTimes(&raw mut idle, &raw mut sys_kernel, &raw mut sys_user) };
        // The system's kernel time includes its idle time.
        let total = ticks(sys_kernel) + ticks(sys_user);
        Self {
            at: Some(Instant::now()),
            process,
            busy: total.saturating_sub(ticks(idle)),
            total,
        }
    }
}

/// The share `part` is of `whole`, in percent.
fn percent(part: u64, whole: u64) -> f32 {
    if whole == 0 {
        return 0.0;
    }
    let tenths = (part.min(whole) * 1000 / whole).min(1000);
    f32::from(u16::try_from(tenths).unwrap_or(1000)) / 10.0
}

/// The system's memory in use and its total, in bytes.
fn system_memory() -> (u64, u64) {
    let mut status = MEMORYSTATUSEX {
        dwLength: u32::try_from(size_of::<MEMORYSTATUSEX>()).unwrap_or(0),
        ..Default::default()
    };
    // SAFETY: a structure of the size it names; on failure it stays zero.
    let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    if ok == 0 {
        return (0, 0);
    }
    (
        status.ullTotalPhys.saturating_sub(status.ullAvailPhys),
        status.ullTotalPhys,
    )
}

/// The system counters the panel reads, and the last CPU times.
#[derive(Debug)]
pub(crate) struct Sampler {
    adapter: Option<IDXGIAdapter3>,
    name: Line,
    cpu: CpuTimes,
}

impl Sampler {
    /// A sampler of `adapter` (video memory reads 0 without one).
    pub(crate) fn new(adapter: Option<IDXGIAdapter3>) -> Self {
        let name = adapter.as_ref().map(adapter_name).unwrap_or_default();
        Self {
            adapter,
            name,
            cpu: CpuTimes::now(),
        }
    }

    /// The counters now, into `reading` (the frame fields are left).
    pub(crate) fn sample(&mut self, reading: &mut Reading) {
        let now = CpuTimes::now();
        let last = core::mem::replace(&mut self.cpu, now);
        let wall = match (now.at, last.at) {
            (Some(a), Some(b)) => a.saturating_duration_since(b),
            _ => Duration::ZERO,
        };
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let wall_ticks = u64::try_from(wall.as_nanos() / 100).unwrap_or(u64::MAX);
        let all_cores = wall_ticks.saturating_mul(u64::try_from(cores).unwrap_or(1));
        reading.cpu = (
            percent(now.process.saturating_sub(last.process), all_cores),
            percent(
                now.busy.saturating_sub(last.busy),
                now.total.saturating_sub(last.total),
            ),
        );
        let (used, total) = system_memory();
        reading.ram = (crate::xbox::counters::private_bytes(), used, total);
        reading.vram = self.adapter.as_ref().map_or((0, 0), video_memory);
        reading.adapter = self.name;
    }
}

/// The adapter's local video memory this process uses, and its budget.
fn video_memory(adapter: &IDXGIAdapter3) -> (u64, u64) {
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: fills `info` for node 0 of a live adapter.
    let queried =
        unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &raw mut info) };
    queried.map_or((0, 0), |()| (info.CurrentUsage, info.Budget))
}

/// The adapter's name, upper case, without a vendor's leading word when
/// it would not fit.
fn adapter_name(adapter: &IDXGIAdapter3) -> Line {
    use core::fmt::Write as _;
    // SAFETY: a plain query of a live adapter.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return Line::new();
    };
    let mut line = Line::new();
    let chars = desc.Description.iter().take_while(|&&c| c != 0);
    for c in char::decode_utf16(chars.copied()).map(|c| c.unwrap_or('?')) {
        let _ = line.write_char(c.to_ascii_uppercase());
    }
    shorten(line)
}

/// `name` without the vendor words that only take room.
pub(crate) fn shorten(name: Line) -> Line {
    use core::fmt::Write as _;
    let text = core::str::from_utf8(name.as_bytes()).unwrap_or("");
    let text = text.strip_prefix("NVIDIA ").unwrap_or(text);
    let text = text.strip_prefix("GEFORCE ").unwrap_or(text);
    let text = text.strip_prefix("AMD ").unwrap_or(text);
    let mut out = Line::new();
    let _ = out.write_str(text);
    out
}

#[cfg(test)]
#[path = "overlay_stats_tests.rs"]
mod tests;
