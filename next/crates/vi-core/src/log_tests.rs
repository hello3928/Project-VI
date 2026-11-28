//! Tests of the log filter and of rate-limited warnings, with a manual
//! clock.

use super::*;
use std::cell::Cell;
use std::sync::Arc;

/// A clock the test moves by hand.
struct ManualClock(Cell<u64>);

impl ManualClock {
    fn at(ms: u64) -> Self {
        Self(Cell::new(ms))
    }

    fn set(&self, ms: u64) {
        self.0.set(ms);
    }
}

impl Clock for ManualClock {
    fn now_ms(&self) -> u64 {
        self.0.get()
    }
}

static AS_A_STATIC: RateLimited = RateLimited::new("a warning held in a static");

#[test]
fn the_first_hit_is_reported_at_once() {
    let warning = RateLimited::new("w");
    let clock = ManualClock::at(0);
    assert_eq!(warning.tick_with(&clock), Some(1));
    assert_eq!(warning.pending(), 0);
}

#[test]
fn hits_within_the_interval_are_counted_not_reported() {
    let warning = RateLimited::with_interval_ms("w", 1_000);
    let clock = ManualClock::at(5_000);
    assert_eq!(warning.tick_with(&clock), Some(1));
    for ms in [5_001, 5_500, 5_999] {
        clock.set(ms);
        assert_eq!(warning.tick_with(&clock), None);
    }
    assert_eq!(warning.pending(), 3);
    assert_eq!(warning.total(), 4);
}

#[test]
fn the_first_hit_after_the_interval_reports_every_hit_since_the_last_line() {
    let warning = RateLimited::with_interval_ms("w", 1_000);
    let clock = ManualClock::at(0);
    assert_eq!(warning.tick_with(&clock), Some(1));
    for _ in 0..9 {
        assert_eq!(warning.tick_with(&clock), None);
    }
    clock.set(1_000);
    assert_eq!(warning.tick_with(&clock), Some(10));
    assert_eq!(warning.pending(), 0);
    clock.set(1_999);
    assert_eq!(warning.tick_with(&clock), None);
    clock.set(2_000);
    assert_eq!(warning.tick_with(&clock), Some(2));
    assert_eq!(warning.total(), 13);
}

#[test]
fn a_long_silence_reports_the_next_hit_alone() {
    let warning = RateLimited::with_interval_ms("w", 1_000);
    let clock = ManualClock::at(0);
    assert_eq!(warning.tick_with(&clock), Some(1));
    clock.set(60_000);
    assert_eq!(warning.tick_with(&clock), Some(1));
}

#[test]
fn a_zero_interval_reports_every_hit() {
    let warning = RateLimited::with_interval_ms("w", 0);
    let clock = ManualClock::at(7);
    for _ in 0..5 {
        assert_eq!(warning.tick_with(&clock), Some(1));
    }
}

#[test]
fn a_clock_that_starts_at_zero_still_reports_the_first_hit() {
    let warning = RateLimited::with_interval_ms("w", u64::MAX);
    let clock = ManualClock::at(0);
    assert_eq!(warning.tick_with(&clock), Some(1));
    clock.set(u64::MAX - 1);
    assert_eq!(warning.tick_with(&clock), None);
}

#[test]
fn flush_takes_the_pending_hits() {
    let warning = RateLimited::with_interval_ms("w", 1_000);
    let clock = ManualClock::at(0);
    assert_eq!(warning.tick_with(&clock), Some(1));
    assert_eq!(warning.tick_with(&clock), None);
    assert_eq!(warning.tick_with(&clock), None);
    assert_eq!(warning.pending(), 2);
    warning.flush();
    assert_eq!(warning.pending(), 0);
    warning.flush();
    assert_eq!(warning.total(), 3);
}

#[test]
fn a_static_warning_counts_hits() {
    let before = AS_A_STATIC.total();
    AS_A_STATIC.hit();
    AS_A_STATIC.hit();
    assert_eq!(AS_A_STATIC.total(), before + 2);
    assert_eq!(AS_A_STATIC.message(), "a warning held in a static");
    assert_eq!(AS_A_STATIC.interval_ms(), DEFAULT_INTERVAL_MS);
}

#[test]
fn hits_from_many_threads_are_each_reported_exactly_once() {
    const THREADS: u64 = 8;
    const HITS: u64 = 10_000;
    let warning = Arc::new(RateLimited::with_interval_ms("w", 1));
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let warning = Arc::clone(&warning);
            std::thread::spawn(move || {
                (0..HITS)
                    .filter_map(|_| warning.tick())
                    .fold((0, 0), |(lines, sum), count| (lines + 1, sum + count))
            })
        })
        .collect();
    let (lines, reported) = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .fold((0, 0), |(l, s), (lines, sum)| (l + lines, s + sum));
    assert!(lines >= 1);
    assert_eq!(reported + warning.pending(), THREADS * HITS);
    assert_eq!(warning.total(), THREADS * HITS);
}

#[test]
fn the_monotonic_clock_never_goes_back() {
    let clock = MonotonicClock;
    let first = clock.now_ms();
    let second = clock.now_ms();
    assert!(second >= first);
}

#[test]
fn an_unset_or_empty_filter_is_the_default() {
    for value in [None, Some(""), Some("  ")] {
        let filter = filter_for(value).unwrap();
        assert_eq!(filter.to_string(), DEFAULT_FILTER);
    }
}

#[test]
fn a_valid_filter_is_taken_as_given() {
    let filter = filter_for(Some("vi_gpu=debug,warn")).unwrap();
    let text = filter.to_string();
    assert!(text.contains("vi_gpu=debug"), "{text}");
}

#[test]
fn an_invalid_filter_is_an_error_naming_the_value() {
    let error = filter_for(Some("vi_gpu=loud")).unwrap_err();
    assert!(matches!(error, LogError::BadFilter { .. }));
    assert!(error.to_string().contains("vi_gpu=loud"), "{error}");
}

#[test]
fn installing_twice_is_an_error() {
    // The only test that installs the global subscriber.
    install(filter_for(None).unwrap()).unwrap();
    assert!(matches!(
        install(filter_for(None).unwrap()),
        Err(LogError::AlreadyInitialised)
    ));
}
