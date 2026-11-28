//! Timing: how long our code takes, for the frame breakdown that
//! [`ENV_TIMING`] turns on.
//!
//! * A [`Span`] is one named stretch of our code (a present, a texture
//!   upload): its count, total and longest time since it was last taken.
//! * A [`Calls`] table times every function that runs through one entry
//!   point (the console API boundary, the D3D12.X methods), keyed by a
//!   `'static` name and a line, in a fixed number of slots.
//! * [`FrameTimes`] keeps the last frames' lengths for their median.
//!
//! With the variable unset nothing is timed: [`enabled`] is one load of a
//! value read once, and a span's guard holds no time. Nothing here
//! allocates or locks; every count is an atomic, and readers swap them to
//! zero, so each report covers the time since the one before.

use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

/// The environment variable that turns timing on (any value but `0`).
pub const ENV_TIMING: &str = "PVI_FRAME_TIMING";

/// Whether [`ENV_TIMING`] turns timing on; read once per process.
#[must_use]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(ENV_TIMING).is_some_and(|v| !v.is_empty() && v != "0"))
}

/// Nanoseconds in `elapsed`, saturated.
fn nanos(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

/// What a span or call counted since it was last taken.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    /// How many times it ran.
    pub count: u64,
    /// Its time together, in nanoseconds.
    pub nanos: u64,
    /// Its longest run, in nanoseconds.
    pub max: u64,
}

impl Totals {
    /// The total in milliseconds.
    #[must_use]
    pub fn millis(&self) -> f64 {
        to_millis(self.nanos)
    }
}

/// Milliseconds in `nanos`, for reports.
#[allow(
    clippy::cast_precision_loss,
    reason = "a report's milliseconds need no more than f64's 52 bits"
)]
fn to_millis(nanos: u64) -> f64 {
    nanos as f64 / 1e6
}

/// Counts, time and longest run, as atomics.
#[derive(Debug)]
struct Counts {
    count: AtomicU64,
    nanos: AtomicU64,
    max: AtomicU64,
}

impl Counts {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            nanos: AtomicU64::new(0),
            max: AtomicU64::new(0),
        }
    }

    fn add(&self, nanos: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.nanos.fetch_add(nanos, Ordering::Relaxed);
        self.max.fetch_max(nanos, Ordering::Relaxed);
    }

    fn take(&self) -> Totals {
        Totals {
            count: self.count.swap(0, Ordering::Relaxed),
            nanos: self.nanos.swap(0, Ordering::Relaxed),
            max: self.max.swap(0, Ordering::Relaxed),
        }
    }
}

/// One named stretch of our code, timed while [`enabled`].
#[derive(Debug)]
pub struct Span {
    name: &'static str,
    counts: Counts,
}

impl Span {
    /// A span called `name` in reports.
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            counts: Counts::new(),
        }
    }

    /// Its name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Times from now until the guard is dropped; nothing while timing is
    /// off.
    #[must_use]
    pub fn start(&self) -> Timed<'_> {
        Timed {
            span: self,
            started: enabled().then(Instant::now),
        }
    }

    /// Adds one run of `nanos`.
    pub fn add(&self, nanos: u64) {
        self.counts.add(nanos);
    }

    /// What it counted since the last take; it starts again from zero.
    pub fn take(&self) -> Totals {
        self.counts.take()
    }
}

/// A [`Span`] being timed; dropping it adds the time.
#[derive(Debug)]
pub struct Timed<'a> {
    span: &'a Span,
    started: Option<Instant>,
}

impl Drop for Timed<'_> {
    fn drop(&mut self) {
        if let Some(started) = self.started {
            self.span.add(nanos(started.elapsed()));
        }
    }
}

/// Spans and their totals over a report, printed as
/// `name=count/total ms/longest ms`, skipping those that did not run.
#[derive(Debug)]
pub struct SpanReport<const N: usize> {
    taken: [(&'static str, Totals); N],
    /// Frames in the report: totals are also given per frame when not 0.
    frames: u64,
}

impl<const N: usize> SpanReport<N> {
    /// Takes every span of `spans`, over `frames` frames.
    #[must_use]
    pub fn take(spans: [&Span; N], frames: u64) -> Self {
        Self {
            taken: spans.map(|s| (s.name, s.take())),
            frames,
        }
    }
}

impl<const N: usize> fmt::Display for SpanReport<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for (name, totals) in self.taken.iter().filter(|(_, t)| t.count > 0) {
            if !first {
                f.write_str(" ")?;
            }
            first = false;
            write_totals(f, name, None, totals, self.frames)?;
        }
        Ok(())
    }
}

/// `name[:line]=count/total ms[/per frame ms]/longest ms`.
fn write_totals(
    f: &mut fmt::Formatter<'_>,
    name: &str,
    line: Option<u32>,
    t: &Totals,
    frames: u64,
) -> fmt::Result {
    f.write_str(name)?;
    if let Some(line) = line {
        write!(f, ":{line}")?;
    }
    write!(f, "={}/{:.1}", t.count, t.millis())?;
    if let Some(per_frame) = t.nanos.checked_div(frames) {
        write!(f, "/{:.2}pf", to_millis(per_frame))?;
    }
    write!(f, "/{:.1}", to_millis(t.max))
}

/// A call's key: a `'static` name and a line (0 for none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallKey {
    /// The function's name, or its file.
    pub name: &'static str,
    /// Its line, when the name is a file.
    pub line: u32,
}

impl CallKey {
    /// The slot a probe for it starts at, of `slots`.
    fn home(self, slots: usize) -> usize {
        let at = self.name.as_ptr().addr() ^ (self.line as usize).wrapping_mul(0x9e37_79b9);
        (at ^ (at >> 17)) % slots
    }
}

/// One slot of a [`Calls`] table.
#[derive(Debug)]
struct CallSlot {
    key: OnceLock<CallKey>,
    counts: Counts,
}

/// Times every function run through one entry point, by [`CallKey`], in
/// `N` slots; calls past them are counted together as `other`.
#[derive(Debug)]
pub struct Calls<const N: usize> {
    slots: [CallSlot; N],
    other: Counts,
}

impl<const N: usize> Default for Calls<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Calls<N> {
    /// An empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [const {
                CallSlot {
                    key: OnceLock::new(),
                    counts: Counts::new(),
                }
            }; N],
            other: Counts::new(),
        }
    }

    /// Runs `body`, timing it as `key` while [`enabled`].
    pub fn time<R>(&self, key: CallKey, body: impl FnOnce() -> R) -> R {
        if !enabled() {
            return body();
        }
        let started = Instant::now();
        let result = body();
        self.add(key, nanos(started.elapsed()));
        result
    }

    /// Adds one call of `key` taking `nanos`.
    pub fn add(&self, key: CallKey, nanos: u64) {
        match self.slot(key) {
            Some(slot) => slot.counts.add(nanos),
            None => self.other.add(nanos),
        }
    }

    /// The slot of `key`, claimed if it has none; `None` when every slot
    /// holds another key. At most `N` slots are looked at.
    fn slot(&self, key: CallKey) -> Option<&CallSlot> {
        if N == 0 {
            return None;
        }
        let home = key.home(N);
        for step in 0..N {
            let slot = &self.slots[(home + step) % N];
            let held = match slot.key.get() {
                Some(held) => *held,
                None => *slot.key.get_or_init(|| key),
            };
            if held == key {
                return Some(slot);
            }
        }
        None
    }

    /// The `K` calls that took longest since the last take, longest
    /// first, and every call's totals together; every count starts again
    /// from zero.
    pub fn take_top<const K: usize>(&self, frames: u64) -> CallReport<K> {
        let mut top: [Option<(CallKey, Totals)>; K] = [None; K];
        let mut all = self.other.take();
        for slot in &self.slots {
            let Some(key) = slot.key.get() else {
                continue;
            };
            let totals = slot.counts.take();
            if totals.count == 0 {
                continue;
            }
            all.count += totals.count;
            all.nanos = all.nanos.saturating_add(totals.nanos);
            all.max = all.max.max(totals.max);
            insert_top(&mut top, *key, totals);
        }
        CallReport { top, all, frames }
    }
}

/// Puts `entry` into `top`, kept longest first, if it is among the longest.
fn insert_top<const K: usize>(top: &mut [Option<(CallKey, Totals)>; K], key: CallKey, t: Totals) {
    let Some(at) = top
        .iter()
        .position(|e| e.is_none_or(|(_, held)| held.nanos < t.nanos))
    else {
        return;
    };
    for i in (at + 1..K).rev() {
        top[i] = top[i - 1];
    }
    top[at] = Some((key, t));
}

/// The longest calls of a report, and all calls together.
#[derive(Debug)]
pub struct CallReport<const K: usize> {
    top: [Option<(CallKey, Totals)>; K],
    all: Totals,
    frames: u64,
}

impl<const K: usize> CallReport<K> {
    /// Every call together.
    #[must_use]
    pub fn all(&self) -> Totals {
        self.all
    }
}

impl<const K: usize> fmt::Display for CallReport<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for (key, totals) in self.top.iter().flatten() {
            if !first {
                f.write_str(" ")?;
            }
            first = false;
            let name = key.name.rsplit(['/', '\\']).next().unwrap_or(key.name);
            let line = (key.line != 0).then_some(key.line);
            write_totals(f, name, line, totals, self.frames)?;
        }
        Ok(())
    }
}

/// The most frames [`FrameTimes`] keeps.
pub const FRAME_RING: usize = 512;

/// The lengths of the last frames, in microseconds, as a ring.
#[derive(Debug)]
pub struct FrameTimes {
    lengths: [AtomicU32; FRAME_RING],
    /// Frames added, ever; the next one goes at this modulo the ring.
    added: AtomicU64,
    /// Frames added at the last take.
    taken: AtomicU64,
    /// When the last frame ended, in nanoseconds since `origin`.
    last: AtomicU64,
    origin: OnceLock<Instant>,
}

impl Default for FrameTimes {
    fn default() -> Self {
        Self::new()
    }
}

/// A frame-length summary: how many, and their median, 90th percentile
/// and longest, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameSummary {
    /// Frames summarised.
    pub frames: u64,
    /// The median length.
    pub median_ms: f64,
    /// The 90th percentile.
    pub p90_ms: f64,
    /// The longest.
    pub max_ms: f64,
}

impl FrameTimes {
    /// An empty ring.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lengths: [const { AtomicU32::new(0) }; FRAME_RING],
            added: AtomicU64::new(0),
            taken: AtomicU64::new(0),
            last: AtomicU64::new(0),
            origin: OnceLock::new(),
        }
    }

    /// A frame ended now: its length is the time since the last one. The
    /// first frame only starts the clock.
    pub fn frame_ended(&self) {
        let origin = *self.origin.get_or_init(Instant::now);
        let now = nanos(origin.elapsed()).max(1);
        let last = self.last.swap(now, Ordering::AcqRel);
        if last == 0 {
            return;
        }
        let micros = u32::try_from(now.saturating_sub(last) / 1_000).unwrap_or(u32::MAX);
        self.add_micros(micros);
    }

    /// Adds a frame of `micros`.
    pub fn add_micros(&self, micros: u32) {
        let at = self.added.fetch_add(1, Ordering::AcqRel);
        let slot = usize::try_from(at % FRAME_RING as u64).unwrap_or(0);
        self.lengths[slot].store(micros, Ordering::Release);
    }

    /// The frames added since the last take (the last [`FRAME_RING`] of
    /// them), summarised.
    pub fn take(&self) -> FrameSummary {
        let added = self.added.load(Ordering::Acquire);
        let since = added - self.taken.swap(added, Ordering::AcqRel).min(added);
        let n = usize::try_from(since.min(FRAME_RING as u64)).unwrap_or(0);
        let mut sorted = [0_u32; FRAME_RING];
        for (i, out) in sorted[..n].iter_mut().enumerate() {
            let at = added - 1 - i as u64;
            let slot = usize::try_from(at % FRAME_RING as u64).unwrap_or(0);
            *out = self.lengths[slot].load(Ordering::Acquire);
        }
        let sorted = &mut sorted[..n];
        sorted.sort_unstable();
        let ms = |micros: u32| f64::from(micros) / 1e3;
        let pick = |permille: usize| sorted.get(n * permille / 1000).copied().map_or(0.0, ms);
        FrameSummary {
            frames: since,
            median_ms: pick(500),
            p90_ms: pick(900),
            max_ms: sorted.last().copied().map_or(0.0, ms),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_span_counts_its_runs_and_starts_again_when_taken() {
        let span = Span::new("upload");
        span.add(2_000_000);
        span.add(5_000_000);
        let t = span.take();
        assert_eq!((t.count, t.nanos, t.max), (2, 7_000_000, 5_000_000));
        assert_eq!(span.take(), Totals::default());
    }

    #[test]
    fn a_span_report_names_the_spans_that_ran() {
        let (a, b) = (Span::new("a"), Span::new("b"));
        a.add(3_000_000);
        let line = SpanReport::take([&a, &b], 3).to_string();
        assert_eq!(line, "a=1/3.0/1.00pf/3.0");
    }

    #[test]
    fn calls_are_kept_by_key_and_reported_longest_first() {
        let calls: Calls<4> = Calls::new();
        let key = |name, line| CallKey { name, line };
        calls.add(key("Sleep", 0), 10);
        calls.add(key("src/list.rs", 12), 3_000_000);
        calls.add(key("Sleep", 0), 20);
        let report = calls.take_top::<2>(0);
        assert_eq!(report.all().count, 3);
        assert_eq!(report.to_string(), "list.rs:12=1/3.0/3.0 Sleep=2/0.0/0.0");
        assert_eq!(calls.take_top::<2>(0).all(), Totals::default());
    }

    #[test]
    fn calls_past_the_slots_are_counted_as_other() {
        let calls: Calls<2> = Calls::new();
        for line in 1..=5 {
            calls.add(CallKey { name: "f", line }, 1);
        }
        let report = calls.take_top::<8>(0);
        assert_eq!(report.all().count, 5, "every call is counted");
        assert_eq!(report.to_string().split(' ').count(), 2, "two have slots");
    }

    #[test]
    fn frame_times_give_the_median_and_the_longest_of_the_frames_since_the_last_take() {
        let frames = FrameTimes::new();
        for micros in [30_000, 40_000, 35_000, 100_000, 33_000] {
            frames.add_micros(micros);
        }
        let s = frames.take();
        assert_eq!(s.frames, 5);
        assert!((s.median_ms - 35.0).abs() < 1e-9);
        assert!((s.max_ms - 100.0).abs() < 1e-9);
        assert_eq!(frames.take().frames, 0);
        for _ in 0..FRAME_RING + 10 {
            frames.add_micros(1_000);
        }
        let s = frames.take();
        assert_eq!(s.frames, FRAME_RING as u64 + 10);
        assert!((s.median_ms - 1.0).abs() < 1e-9, "the last ring's worth");
    }
}
