//! Time: the performance counter, the tick count and the system clock.
//!
//! **The console's contract.** `QueryPerformanceCounter` reads a constant-
//! rate counter that never goes backwards and is the same on every core;
//! `QueryPerformanceFrequency` gives its fixed rate, and titles divide by
//! it rather than assuming one. `GetTickCount(64)` counts milliseconds since
//! boot (the 32-bit one wraps after 49.7 days). `GetSystemTime*AsFileTime`
//! give UTC in 100 ns units since 1601.
//!
//! **What we do.** The host's counters have the same contract, so ours read
//! them: the counter and the frequency are the host's (titles never see a
//! mismatched pair), the tick count is the host's, the clock is the host's
//! UTC. The host's functions crash on a null output pointer; ours fail with
//! `ERROR_NOACCESS` (or, for the functions that return nothing, write
//! nothing), since a bad pointer from the title is input, not an invariant.
//! Calendar conversions and the time zone pass through to the host.
//!
//! **What is unknown.** The console's counter rate. Titles that hard-code
//! it (none are known) would run at the wrong speed; we log nothing, as
//! there is nothing to see at the call.
//!
//! These are called many times per frame: nothing here locks or allocates.

use windows_sys::Win32::Foundation::{ERROR_NOACCESS, FILETIME};
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::SystemInformation::{
    GetSystemTimeAsFileTime, GetSystemTimePreciseAsFileTime, GetTickCount64,
};
use windows_sys::core::BOOL;

use crate::boundary::{FALSE, fail, guard};

/// `QueryPerformanceCounter(LARGE_INTEGER*)`.
///
/// # Safety
///
/// `count` is null or writable for 8 bytes.
pub(crate) unsafe extern "system" fn query_performance_counter(count: *mut i64) -> BOOL {
    guard("QueryPerformanceCounter", FALSE, || {
        if count.is_null() {
            return fail(ERROR_NOACCESS, FALSE);
        }
        // SAFETY: the title's writable 8 bytes.
        unsafe { QueryPerformanceCounter(count) }
    })
}

/// `QueryPerformanceFrequency(LARGE_INTEGER*)`.
///
/// # Safety
///
/// `frequency` is null or writable for 8 bytes.
pub(crate) unsafe extern "system" fn query_performance_frequency(frequency: *mut i64) -> BOOL {
    guard("QueryPerformanceFrequency", FALSE, || {
        if frequency.is_null() {
            return fail(ERROR_NOACCESS, FALSE);
        }
        // SAFETY: the title's writable 8 bytes.
        unsafe { QueryPerformanceFrequency(frequency) }
    })
}

/// `GetTickCount()`: the low 32 bits of [`get_tick_count64`].
pub(crate) extern "system" fn get_tick_count() -> u32 {
    guard("GetTickCount", 0, || low_32_bits(tick_count64()))
}

/// `GetTickCount64()`.
pub(crate) extern "system" fn get_tick_count64() -> u64 {
    guard("GetTickCount64", 0, tick_count64)
}

/// `GetSystemTimeAsFileTime(FILETIME*)`.
///
/// # Safety
///
/// `time` is null or writable for a `FILETIME`.
pub(crate) unsafe extern "system" fn get_system_time_as_file_time(time: *mut FILETIME) {
    guard("GetSystemTimeAsFileTime", (), || {
        if !time.is_null() {
            // SAFETY: the title's writable FILETIME.
            unsafe { GetSystemTimeAsFileTime(time) }
        }
    });
}

/// `GetSystemTimePreciseAsFileTime(FILETIME*)`.
///
/// # Safety
///
/// `time` is null or writable for a `FILETIME`.
pub(crate) unsafe extern "system" fn get_system_time_precise_as_file_time(time: *mut FILETIME) {
    guard("GetSystemTimePreciseAsFileTime", (), || {
        if !time.is_null() {
            // SAFETY: the title's writable FILETIME.
            unsafe { GetSystemTimePreciseAsFileTime(time) }
        }
    });
}

/// Milliseconds since the host booted.
fn tick_count64() -> u64 {
    // SAFETY: no arguments.
    unsafe { GetTickCount64() }
}

/// The low 32 bits of `value`, as `GetTickCount` wraps.
const fn low_32_bits(value: u64) -> u32 {
    let bytes = value.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// The console's timer behaviour for this process, while it lives: waits
/// and sleeps wake within a millisecond, and Windows does not slow the
/// process's threads down (`EcoQoS`) or coarsen its timers when its window
/// is hidden. Titles pace themselves with short waits they cannot tune on
/// the console; a desktop process otherwise waits in 15.6 ms ticks.
/// Dropping it gives the timer resolution back.
#[derive(Debug)]
#[must_use = "dropping it ends the fine timer resolution at once"]
pub struct ConsoleTimers {
    period: bool,
}

/// The timer resolution asked for, in ms.
const TIMER_PERIOD_MS: u32 = 1;

impl ConsoleTimers {
    /// Asks for 1 ms timers and opts the process out of power throttling;
    /// what the host refuses is logged and left as it is.
    pub fn start() -> Self {
        use windows_sys::Win32::Media::{TIMERR_NOERROR, timeBeginPeriod};
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
            ProcessPowerThrottling, SetProcessInformation,
        };
        // A control bit with its state bit clear turns that throttling off.
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED
                | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
            StateMask: 0,
        };
        let size = u32::try_from(size_of_val(&state)).unwrap_or(0);
        // SAFETY: no arguments.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: the current process's pseudo handle and our state, which
        // outlives the call.
        let throttling = unsafe {
            SetProcessInformation(
                process,
                ProcessPowerThrottling,
                (&raw const state).cast(),
                size,
            )
        };
        if throttling == 0 {
            tracing::warn!(
                error = crate::boundary::last_error(),
                "power throttling stays on"
            );
        }
        // SAFETY: no pointers.
        let period = unsafe { timeBeginPeriod(TIMER_PERIOD_MS) } == TIMERR_NOERROR;
        if !period {
            tracing::warn!("the host refused 1 ms timers");
        }
        Self { period }
    }
}

impl Drop for ConsoleTimers {
    fn drop(&mut self) {
        if self.period {
            // SAFETY: ends the period `start` began.
            unsafe { windows_sys::Win32::Media::timeEndPeriod(TIMER_PERIOD_MS) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_counter_moves_forward_at_the_reported_rate() {
        let (mut first, mut second, mut frequency) = (0_i64, 0_i64, 0_i64);
        // SAFETY: our own writable local.
        let known = unsafe { query_performance_frequency(&raw mut frequency) };
        assert_ne!(known, FALSE);
        // SAFETY: as above.
        assert_ne!(unsafe { query_performance_counter(&raw mut first) }, FALSE);
        std::thread::sleep(std::time::Duration::from_millis(20));
        // SAFETY: as above.
        assert_ne!(unsafe { query_performance_counter(&raw mut second) }, FALSE);
        assert!(frequency > 0);
        let elapsed_ms = (second - first) * 1000 / frequency;
        assert!((15..2_000).contains(&elapsed_ms), "{elapsed_ms} ms");
    }

    #[test]
    fn a_null_output_fails_instead_of_crashing() {
        let null = std::ptr::null_mut();
        // SAFETY: null is the case under test; nothing is written.
        assert_eq!(unsafe { query_performance_counter(null) }, FALSE);
        assert_eq!(crate::boundary::last_error(), ERROR_NOACCESS);
        // SAFETY: as above.
        assert_eq!(unsafe { query_performance_frequency(null) }, FALSE);
        // SAFETY: as above.
        unsafe { get_system_time_as_file_time(null.cast()) };
        // SAFETY: as above.
        unsafe { get_system_time_precise_as_file_time(null.cast()) };
    }

    #[test]
    fn the_32_bit_tick_count_is_the_low_half_of_the_64_bit_one() {
        assert_eq!(low_32_bits(0x1_0000_0005), 5);
        let (narrow, wide) = (get_tick_count(), get_tick_count64());
        assert!(u64::from(narrow).abs_diff(wide & u64::from(u32::MAX)) < 1_000);
    }

    #[test]
    fn the_system_clock_is_after_2020() {
        let mut time = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        // SAFETY: our own writable FILETIME.
        unsafe { get_system_time_precise_as_file_time(&raw mut time) };
        let ticks = u64::from(time.dwHighDateTime) << 32 | u64::from(time.dwLowDateTime);
        // 2020-01-01 in 100 ns units since 1601.
        assert!(ticks > 132_223_104_000_000_000);
    }
}
