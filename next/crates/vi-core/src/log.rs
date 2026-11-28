//! Logging: one `tracing` setup for every binary, and warnings that are
//! counted rather than repeated.
//!
//! [`init`] installs a subscriber that writes to stderr, filtered by
//! `PVI_LOG` (`tracing` filter directives such as `vi_gpu=debug,info`;
//! `info` when unset).
//!
//! A warning that can repeat (a dropped descriptor write, an unknown flag in
//! every call) goes through a [`RateLimited`]: it counts every hit and logs
//! at most once per interval, with the number of hits since the last line.
//! Counting is two atomic additions and a load; nothing allocates or locks
//! until a line is due.
//!
//! The only process-wide state is the time origin of [`MonotonicClock`], set
//! on first use.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use tracing_subscriber::EnvFilter;

/// The environment variable that holds the log filter.
pub const ENV_LOG: &str = "PVI_LOG";
/// The filter used when `PVI_LOG` is unset or empty.
pub const DEFAULT_FILTER: &str = "info";
/// The interval of [`RateLimited::new`], in milliseconds.
pub const DEFAULT_INTERVAL_MS: u64 = 1_000;

/// Why logging could not be set up.
#[derive(Debug, thiserror::Error)]
pub enum LogError {
    /// `PVI_LOG` is not a valid filter.
    #[error("{var}={value:?} is not a valid log filter: {source}", var = ENV_LOG)]
    BadFilter {
        /// The value of `PVI_LOG`.
        value: String,
        /// The parser's error.
        source: tracing_subscriber::filter::ParseError,
    },
    /// `PVI_LOG` is not valid Unicode.
    #[error("{var} is not valid Unicode", var = ENV_LOG)]
    FilterNotUnicode,
    /// A global subscriber is already installed.
    #[error("logging is already initialised in this process")]
    AlreadyInitialised,
}

/// Installs the process's log subscriber: stderr, filtered by `PVI_LOG`.
///
/// # Errors
///
/// [`LogError::BadFilter`] or [`LogError::FilterNotUnicode`] if `PVI_LOG`
/// cannot be used, [`LogError::AlreadyInitialised`] on a second call.
pub fn init() -> Result<(), LogError> {
    let value = match std::env::var(ENV_LOG) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => return Err(LogError::FilterNotUnicode),
    };
    install(filter_for(value.as_deref())?)
}

/// The filter for a `PVI_LOG` value; the default when unset or empty.
fn filter_for(value: Option<&str>) -> Result<EnvFilter, LogError> {
    let directives = value.filter(|v| !v.trim().is_empty());
    let directives = directives.unwrap_or(DEFAULT_FILTER);
    EnvFilter::try_new(directives).map_err(|source| LogError::BadFilter {
        value: directives.to_owned(),
        source,
    })
}

/// Installs a stderr subscriber with `filter` as the global default.
fn install(filter: EnvFilter) -> Result<(), LogError> {
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init()
        .map_err(|_| LogError::AlreadyInitialised)
}

/// A source of monotonic time in milliseconds.
pub trait Clock {
    /// Milliseconds since an origin fixed for this clock. Never decreases.
    fn now_ms(&self) -> u64;
}

/// Milliseconds since the first time any `MonotonicClock` was read in this
/// process.
#[derive(Debug, Clone, Copy, Default)]
pub struct MonotonicClock;

impl Clock for MonotonicClock {
    fn now_ms(&self) -> u64 {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        let elapsed = ORIGIN.get_or_init(Instant::now).elapsed().as_millis();
        u64::try_from(elapsed).unwrap_or(u64::MAX - 1)
    }
}

/// `last_emit_ms` before the first line.
const NEVER: u64 = u64::MAX;

/// A warning that is logged at most once per interval, with a count.
///
/// Usable as a `static`:
///
/// ```
/// use vi_core::RateLimited;
///
/// static DROPPED: RateLimited = RateLimited::new("descriptor write past the heap dropped");
///
/// fn on_drop() {
///     DROPPED.hit();
/// }
/// # on_drop();
/// ```
///
/// Every hit is counted exactly once: in the line it triggers, in a later
/// line, or in [`RateLimited::pending`] until one is due.
#[derive(Debug)]
pub struct RateLimited {
    message: &'static str,
    interval_ms: u64,
    pending: AtomicU64,
    total: AtomicU64,
    last_emit_ms: AtomicU64,
}

impl RateLimited {
    /// A warning logged at most once per [`DEFAULT_INTERVAL_MS`].
    #[must_use]
    pub const fn new(message: &'static str) -> Self {
        Self::with_interval_ms(message, DEFAULT_INTERVAL_MS)
    }

    /// A warning logged at most once per `interval_ms` milliseconds. An
    /// interval of 0 logs every hit.
    #[must_use]
    pub const fn with_interval_ms(message: &'static str, interval_ms: u64) -> Self {
        Self {
            message,
            interval_ms,
            pending: AtomicU64::new(0),
            total: AtomicU64::new(0),
            last_emit_ms: AtomicU64::new(NEVER),
        }
    }

    /// Counts a hit and logs the warning, with the number of hits since the
    /// last line, if a line is due.
    pub fn hit(&self) {
        if let Some(count) = self.tick() {
            self.emit(count);
        }
    }

    /// Counts a hit and returns the number of hits to report if a line is
    /// due, for callers that log with their own level, target or fields.
    #[must_use]
    pub fn tick(&self) -> Option<u64> {
        self.tick_with(&MonotonicClock)
    }

    /// As [`RateLimited::tick`], reading the time from `clock`.
    #[must_use]
    pub fn tick_with(&self, clock: &impl Clock) -> Option<u64> {
        self.total.fetch_add(1, Ordering::Relaxed);
        self.pending.fetch_add(1, Ordering::AcqRel);
        let now = clock.now_ms();
        let last = self.last_emit_ms.load(Ordering::Acquire);
        if last != NEVER && now.saturating_sub(last) < self.interval_ms {
            return None;
        }
        // One thread wins each interval; the others' hits stay pending and
        // are taken by the winner's swap or by the next line.
        self.last_emit_ms
            .compare_exchange(last, now, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        let count = self.pending.swap(0, Ordering::AcqRel);
        (count > 0).then_some(count)
    }

    /// Logs the hits not yet reported, if any, whether or not a line is
    /// due. For shutdown and diagnostics, so no count is lost.
    pub fn flush(&self) {
        let count = self.pending.swap(0, Ordering::AcqRel);
        if count > 0 {
            self.emit(count);
        }
    }

    /// Hits counted but not yet reported.
    #[must_use]
    pub fn pending(&self) -> u64 {
        self.pending.load(Ordering::Acquire)
    }

    /// All hits since this warning was created.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.total.load(Ordering::Relaxed)
    }

    /// The warning's message.
    #[must_use]
    pub const fn message(&self) -> &'static str {
        self.message
    }

    /// The least time between two lines, in milliseconds.
    #[must_use]
    pub const fn interval_ms(&self) -> u64 {
        self.interval_ms
    }

    fn emit(&self, count: u64) {
        tracing::warn!(count, "{}", self.message);
    }
}

#[cfg(test)]
#[path = "log_tests.rs"]
mod tests;
