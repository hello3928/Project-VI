//! Frame pacing: the console's frame interval and frame events.
//!
//! **The console's contract.** Device methods, newer layout:
//! `SetFrameIntervalX(output, length_us, period, flags)` at 0x270 asks for
//! a frame every `length_us` microseconds (`period` is the pipeline depth
//! in intervals); `ScheduleFrameEventX(kind, offset_us, list, flags)` at
//! 0x278 places an event within the interval; `WaitFrameEventX(kind,
//! timeout_ms, list, flags, token)` at 0x280 waits for the next event of
//! `kind` (0 frame origin, 1 vertical blank, 2 flip), `S_FALSE` on time-out,
//! and an origin wait writes the new frame's token (flag 2: write it even
//! on time-out); `GetFrameStatisticsX(token, kinds, count, out)` at 0x288.
//! Grand Theft Auto VI polls the origin with time-out 0 and flag 2, and is
//! paced by a blocking wait for the flip before each present (as the old
//! runtime found it, `crates/pvi-gpu/src/frame.rs`).
//!
//! **What we do.** A clock, started by the first interval set (60 Hz until
//! then), ticks once per interval; every event of every kind happens at
//! the tick, once per tick per kind, so two waits for one kind never end
//! on the same tick. Ticks are absolute (start plus whole intervals), so
//! lateness never accumulates, and a wait begun after its tick passed ends
//! at once. Tokens count frames begun. This is the title's 30 fps: presents
//! are made with vsync (`crate::xbox::present`), and the clock paces them.
//!
//! **Unknown.** Event offsets are ignored (every event is at the tick);
//! statistics are not kept (none are returned). Every wait is bounded by
//! [`MAX_FRAME_WAIT`], whatever time-out the title passes.
//!
//! **The frame-rate setting.** [`ENV_FRAME_INTERVAL`] replaces the interval
//! the title asks for ([`pacing`]): a rate in frames per second, or
//! `uncapped`, where every frame wait ends at once and presents do not wait
//! for the vertical blank. It is for testing: the title's physics follow its
//! frame rate, so at any rate but its own 30 fps the game runs faster or
//! slower.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::xbox::device;
use crate::xbox::object::{E_UNEXPECTED, Hresult, S_FALSE, S_OK, This, guard};

/// The environment variable that replaces the title's frame interval: a
/// rate in frames per second ([`MIN_FPS`] to [`MAX_FPS`]), `uncapped` (or
/// `0`), or unset for the title's own.
pub const ENV_FRAME_INTERVAL: &str = "PVI_FRAME_INTERVAL";

/// The lowest rate [`ENV_FRAME_INTERVAL`] takes.
pub const MIN_FPS: u32 = 10;

/// The highest rate [`ENV_FRAME_INTERVAL`] takes.
pub const MAX_FPS: u32 = 1000;

/// How fast frames come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pacing {
    /// At the interval the title asks for (its 30 fps).
    Title,
    /// At this interval, whatever the title asks for.
    Fixed(Duration),
    /// As fast as the title and the GPU go: frame waits end at once and
    /// presents do not wait for the vertical blank.
    Uncapped,
}

impl Pacing {
    /// The pacing an [`ENV_FRAME_INTERVAL`] value asks for; `None` for a
    /// value that is not one.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        let value = value.trim();
        if value.is_empty() || value.eq_ignore_ascii_case("title") {
            return Some(Self::Title);
        }
        if value == "0" || value.eq_ignore_ascii_case("uncapped") {
            return Some(Self::Uncapped);
        }
        let fps: u32 = value.parse().ok()?;
        (MIN_FPS..=MAX_FPS)
            .contains(&fps)
            .then(|| Self::Fixed(Duration::from_nanos(1_000_000_000 / u64::from(fps))))
    }

    /// The interval frames come at when the title asks for `asked`.
    #[must_use]
    pub fn interval(self, asked: Duration) -> Duration {
        match self {
            Self::Title => asked,
            Self::Fixed(interval) => interval,
            Self::Uncapped => Duration::ZERO,
        }
    }

    /// Whether presents wait for the vertical blank.
    #[must_use]
    pub fn vsync(self) -> bool {
        !matches!(self, Self::Uncapped)
    }
}

/// The pacing [`ENV_FRAME_INTERVAL`] sets for this process, read once; a
/// value that is not one is the title's own, with a warning.
pub fn pacing() -> Pacing {
    static PACING: OnceLock<Pacing> = OnceLock::new();
    *PACING.get_or_init(|| {
        let Some(value) = std::env::var_os(ENV_FRAME_INTERVAL) else {
            return Pacing::Title;
        };
        let value = value.to_string_lossy();
        if let Some(pacing) = Pacing::parse(&value) {
            tracing::info!(?pacing, "{ENV_FRAME_INTERVAL}: frame rate set");
            return pacing;
        }
        tracing::warn!(
            %value,
            "{ENV_FRAME_INTERVAL}: not a rate from {MIN_FPS} to {MAX_FPS} or `uncapped`; the title's own is used"
        );
        Pacing::Title
    })
}

/// The interval before the title sets one.
const SIXTIETH: Duration = Duration::from_micros(16_667);

/// The longest one wait sleeps.
pub(crate) const MAX_FRAME_WAIT: Duration = Duration::from_secs(1);

/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;

/// Make the frame's token even when the wait times out.
const TOKEN_ON_TIMEOUT: u32 = 2;

/// Event kinds tracked apart (origin, vertical blank, flip; later kinds
/// share the last).
const EVENT_KINDS: usize = 3;

#[derive(Debug)]
struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

/// The device's frame clock.
#[derive(Debug)]
pub(crate) struct FrameClock {
    clock: Mutex<Option<Clock>>,
    /// Per event kind: the last tick a wait for it ended on.
    last: [AtomicU64; EVENT_KINDS],
    /// Frames begun.
    frames: AtomicU64,
}

impl Default for FrameClock {
    fn default() -> Self {
        Self {
            clock: Mutex::new(None),
            last: [const { AtomicU64::new(0) }; EVENT_KINDS],
            frames: AtomicU64::new(0),
        }
    }
}

impl FrameClock {
    fn lock(&self) -> MutexGuard<'_, Option<Clock>> {
        self.clock.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn last(&self, kind: u32) -> &AtomicU64 {
        let at = usize::try_from(kind)
            .unwrap_or(usize::MAX)
            .min(EVENT_KINDS - 1);
        &self.last[at]
    }

    /// A frame every `interval` from now on, after the last tick handed
    /// out.
    pub(crate) fn set_interval(&self, interval: Duration) {
        let first = self
            .last
            .iter()
            .map(|t| t.load(Ordering::Relaxed))
            .max()
            .unwrap_or(0);
        *self.lock() = Some(Clock {
            start: Instant::now(),
            interval,
            first,
        });
    }

    /// Frames begun so far.
    #[cfg(test)]
    pub(crate) fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    /// The tick a wait for `kind` ends on and how long until it: the first
    /// after the last one a wait for `kind` took, or the latest passed if
    /// that is later. A wait that comes within `limit` takes the tick here,
    /// under the lock, so two waits for one kind never take the same one.
    fn next_tick(&self, kind: u32, limit: Duration) -> Duration {
        let mut clock = self.lock();
        let c = clock.get_or_insert_with(|| Clock {
            start: Instant::now(),
            interval: SIXTIETH,
            first: 0,
        });
        let elapsed = c.start.elapsed().as_nanos();
        let interval = c.interval.as_nanos().max(1);
        let passed = u64::try_from(elapsed / interval).unwrap_or(u64::MAX);
        let last = self.last(kind);
        let tick = c
            .first
            .saturating_add(passed)
            .max(last.load(Ordering::Relaxed) + 1);
        let at = u128::from(tick - c.first) * interval;
        let wait = Duration::from_nanos(u64::try_from(at.saturating_sub(elapsed)).unwrap_or(0));
        if wait <= limit {
            last.fetch_max(tick, Ordering::Relaxed);
        }
        wait
    }

    /// What a wait for the next event of `kind`, at most `limit`, does:
    /// whether the event comes, and how long the wait sleeps first (to
    /// the tick, or the whole limit when it does not come).
    fn pause(&self, kind: u32, limit: Duration) -> (bool, Duration) {
        let limit = limit.min(MAX_FRAME_WAIT);
        let wait = self.next_tick(kind, limit);
        let came = wait <= limit;
        (came, if came { wait } else { limit })
    }

    /// Waits for the next event of `kind`, at most `limit`; true when it
    /// came. An origin event (or a timed-out origin wait with
    /// `token_on_timeout`) begins a frame: its token.
    ///
    /// A wait whose tick has passed, or a poll (`limit` zero), returns
    /// without sleeping: `std::thread::sleep` of zero still gives up the
    /// thread's time slice (`Sleep(0)`), which on a busy CPU costs a
    /// scheduler quantum per frame wait.
    pub(crate) fn wait(
        &self,
        kind: u32,
        limit: Duration,
        token_on_timeout: bool,
    ) -> (bool, Option<u64>) {
        let (came, sleep) = self.pause(kind, limit);
        if !sleep.is_zero() {
            std::thread::sleep(sleep);
        }
        let token = (kind == ORIGIN && (came || token_on_timeout))
            .then(|| self.frames.fetch_add(1, Ordering::Relaxed) + 1);
        (came, token)
    }
}

/// `SetFrameIntervalX(output, length_us, period, flags)`.
pub(crate) extern "system" fn set_interval(
    this: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        let asked = match length {
            0 => SIXTIETH,
            us => Duration::from_micros(u64::from(us)),
        };
        let interval = pacing().interval(asked);
        tracing::info!(?asked, ?interval, "frame interval");
        // SAFETY: the title calls the method on the live device.
        unsafe { device::gpu_of(this) }
            .frames()
            .set_interval(interval);
        S_OK
    })
}

/// `ScheduleFrameEventX(kind, offset, list, flags)`: every event is at the
/// tick.
pub(crate) extern "system" fn schedule(
    _this: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> Hresult {
    S_OK
}

/// `WaitFrameEventX(kind, timeout_ms, list, flags, token)`.
pub(crate) extern "system" fn wait(
    this: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        let _timed = crate::timing::FRAME_WAIT.start();
        // SAFETY: the title calls the method on the live device.
        let frames = unsafe { device::gpu_of(this) }.frames();
        let limit = Duration::from_millis(u64::from(timeout_ms));
        let (came, made) = frames.wait(kind, limit, flags & TOKEN_ON_TIMEOUT != 0);
        if let Some(frame) = made
            && !token.is_null()
        {
            // SAFETY: checked non-null; the title passes room for its token.
            unsafe { token.write(frame) };
        }
        if came { S_OK } else { S_FALSE }
    })
}

/// `GetFrameStatisticsX(token, kinds, count, out)`: none are kept.
pub(crate) extern "system" fn statistics(
    _this: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        if !count.is_null() {
            // SAFETY: checked non-null; the title passes its count.
            unsafe { count.write(0) };
        }
        S_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frame_rate_setting_reads_rates_uncapped_and_the_titles_own() {
        assert_eq!(Pacing::parse(""), Some(Pacing::Title));
        assert_eq!(Pacing::parse(" title "), Some(Pacing::Title));
        assert_eq!(Pacing::parse("uncapped"), Some(Pacing::Uncapped));
        assert_eq!(Pacing::parse("UNCAPPED"), Some(Pacing::Uncapped));
        assert_eq!(Pacing::parse("0"), Some(Pacing::Uncapped));
        assert_eq!(
            Pacing::parse("60"),
            Some(Pacing::Fixed(Duration::from_nanos(16_666_666)))
        );
        assert_eq!(
            Pacing::parse("30"),
            Some(Pacing::Fixed(Duration::from_nanos(33_333_333)))
        );
        assert_eq!(
            Pacing::parse("1000"),
            Some(Pacing::Fixed(Duration::from_millis(1)))
        );
        for refused in ["9", "1001", "-60", "60fps", "6.5", "fast"] {
            assert_eq!(Pacing::parse(refused), None, "{refused}");
        }
    }

    #[test]
    fn the_pacing_decides_the_interval_and_vsync() {
        let asked = Duration::from_micros(33_333);
        assert_eq!(Pacing::Title.interval(asked), asked);
        let sixty = Duration::from_nanos(16_666_666);
        assert_eq!(Pacing::Fixed(sixty).interval(asked), sixty);
        assert_eq!(Pacing::Uncapped.interval(asked), Duration::ZERO);
        assert!(Pacing::Title.vsync() && Pacing::Fixed(sixty).vsync());
        assert!(!Pacing::Uncapped.vsync());
    }

    #[test]
    fn an_uncapped_clock_ends_every_wait_at_once() {
        // What a wait sleeps, not the wall clock: on a loaded CPU the
        // thread may be descheduled between waits whatever they do.
        let clock = FrameClock::default();
        clock.set_interval(Pacing::Uncapped.interval(Duration::from_micros(33_333)));
        let limit = Duration::from_millis(500);
        for frame in 1..=100 {
            assert_eq!(
                clock.pause(ORIGIN, limit),
                (true, Duration::ZERO),
                "no sleep"
            );
            let (came, token) = clock.wait(ORIGIN, limit, false);
            assert!(came);
            assert_eq!(token, Some(frame));
        }
    }

    #[test]
    fn a_poll_before_the_tick_times_out_without_sleeping() {
        let clock = FrameClock::default();
        clock.set_interval(Duration::from_secs(1));
        assert_eq!(
            clock.pause(ORIGIN, Duration::ZERO),
            (false, Duration::ZERO),
            "a poll"
        );
        assert_eq!(clock.wait(ORIGIN, Duration::ZERO, true), (false, Some(1)));
    }

    #[test]
    fn waits_for_one_kind_take_one_tick_each_and_origins_count_frames() {
        let clock = FrameClock::default();
        clock.set_interval(Duration::from_millis(50));
        let started = Instant::now();
        let (came, token) = clock.wait(ORIGIN, Duration::from_millis(500), false);
        assert!(came);
        assert_eq!(token, Some(1));
        let (came, token) = clock.wait(ORIGIN, Duration::from_millis(500), false);
        assert!(came && token == Some(2));
        assert!(
            started.elapsed() >= Duration::from_millis(45),
            "the second waited a tick"
        );
        // A tick too far off for the thread to be descheduled past it
        // before it polls (a loaded CPU can hold it off for 50 ms).
        clock.set_interval(Duration::from_secs(3600));
        let (came, token) = clock.wait(ORIGIN, Duration::ZERO, true);
        assert!(!came, "polled before the next tick");
        assert_eq!(token, Some(3), "a token even on time-out");
        let (_, token) = clock.wait(2, Duration::from_millis(500), false);
        assert_eq!(token, None, "a flip makes no token");
        assert_eq!(clock.frames(), 3);
    }
}
