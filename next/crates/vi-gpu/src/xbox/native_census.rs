//! What becomes of the raw pipelines the title makes
//! (`crate::xbox::native_pipeline`): counts by kind and by what the intake
//! did with each program, and the time the device methods took, logged
//! with the device's counter line when they changed ([`log_line`]); and,
//! with `PVI_NATIVE_CENSUS` set, a census that asks the builder for every
//! one of them at once, in the order they were made, not at its first
//! draw, and counts how many of their distinct programs translate and
//! compile, by stage, how many pipelines are made, and why the rest are
//! not. The builder stops at a pipeline's first refused program; the
//! census translates the others itself, so every program is counted.
//!
//! The census is a diagnostic, not for timing: it holds every raw
//! pipeline's build (at most [`MAX_CENSUS`]) until it ends, fills the
//! builder's queues ahead of the title's own first draws (whose
//! pipelines wait behind it), keeps every builder thread compiling, and
//! ends [`IDLE_END`] after the last build settled with no new one, or at
//! [`CENSUS_DEADLINE`]. Its thread holds no device reference between
//! steps, so a device the title releases ends it. Reasons are the
//! translator's and the builder's own words with numbers dropped, so they
//! group.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use vi_core::RateLimited;

use crate::binding::StageSet;
use crate::shader::Stage;
use crate::xbox::CONSOLE;
use crate::xbox::pipeline::Shader;
use crate::xbox::pipeline_build::{Build, Status};

/// The environment variable that starts the census.
pub const ENV_CENSUS: &str = "PVI_NATIVE_CENSUS";
/// The most builds the census holds.
pub(crate) const MAX_CENSUS: usize = 65_536;
/// How often the census line is logged.
pub(crate) const LINE_INTERVAL_MS: u64 = 10_000;
/// How long the census waits with nothing left to settle.
const IDLE_END: Duration = Duration::from_secs(30);
/// The longest a census runs.
const CENSUS_DEADLINE: Duration = Duration::from_secs(15 * 60);
/// The census's step.
const STEP: Duration = Duration::from_millis(50);
/// The most programs of failed pipelines the census translates a step.
const ORPHANS_PER_STEP: usize = 32;
/// The threads it translates them on.
const ORPHAN_THREADS: usize = 4;
/// The most reasons a census line names.
const LISTED_REASONS: usize = 12;

/// What the intake made of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Intake {
    /// A record of the program.
    Taken,
    /// A record of why not.
    Unread,
}

/// The program kinds counted: compute, vertex, pixel, mesh.
const KINDS: [Stage; 4] = [Stage::Compute, Stage::Vertex, Stage::Pixel, Stage::Mesh];

fn kind_index(stage: Stage) -> usize {
    KINDS.iter().position(|&k| k == stage).unwrap_or(0)
}

/// The counts and the census's pending builds.
pub(crate) struct NativeCounts {
    /// Pipelines made, compute and graphics.
    pipelines: [AtomicU32; 2],
    /// Descriptions refused (no pipeline made).
    refused: AtomicU32,
    /// Programs by kind: taken, unread.
    programs: [[AtomicU32; 2]; 4],
    /// Microseconds the device methods took.
    micros: AtomicU64,
    /// Calls when the intake line was last logged.
    logged: AtomicU32,
    /// The census was asked for, and its thread started.
    started: AtomicBool,
    pending: Mutex<Vec<Arc<Build>>>,
}

impl NativeCounts {
    /// No counts.
    pub(crate) const fn new() -> Self {
        Self {
            pipelines: [const { AtomicU32::new(0) }; 2],
            refused: AtomicU32::new(0),
            programs: [const { [const { AtomicU32::new(0) }; 2] }; 4],
            micros: AtomicU64::new(0),
            logged: AtomicU32::new(0),
            started: AtomicBool::new(false),
            pending: Mutex::new(Vec::new()),
        }
    }
}

/// Counts a program of `stage` the intake made `intake` of.
pub(crate) fn note_program(stage: Stage, intake: Intake) {
    let at = usize::from(intake == Intake::Unread);
    CONSOLE.native.programs[kind_index(stage)][at].fetch_add(1, Ordering::Relaxed);
}

/// Counts a description that made no pipeline.
pub(crate) fn note_refused() {
    CONSOLE.native.refused.fetch_add(1, Ordering::Relaxed);
}

/// Counts the time one call of the device methods took.
pub(crate) fn note_time(spent: Duration) {
    let micros = u64::try_from(spent.as_micros()).unwrap_or(u64::MAX);
    CONSOLE.native.micros.fetch_add(micros, Ordering::Relaxed);
}

/// Counts a pipeline made with `build`, and hands it to the census when
/// one runs.
pub(crate) fn note_pipeline(build: Arc<Build>, compute: bool) {
    let counts = &CONSOLE.native;
    counts.pipelines[usize::from(!compute)].fetch_add(1, Ordering::Relaxed);
    if !census_wanted() {
        return;
    }
    {
        let mut pending = counts
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if pending.len() < MAX_CENSUS {
            pending.push(build);
        }
    }
    if !counts.started.swap(true, Ordering::AcqRel)
        && std::thread::Builder::new()
            .name("vi-gpu raw pipeline census".into())
            .spawn(run_census)
            .is_err()
    {
        tracing::warn!("the raw pipeline census thread did not start");
    }
}

fn census_wanted() -> bool {
    static WANTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WANTED.get_or_init(|| std::env::var_os(ENV_CENSUS).is_some_and(|v| !v.is_empty()))
}

/// The intake line: what the device methods made since the device was
/// made, logged with the device's counter line when it changed.
pub(crate) fn log_line() {
    let counts = &CONSOLE.native;
    let get = |a: &AtomicU32| a.load(Ordering::Relaxed);
    let calls = counts.pipelines.iter().map(get).sum::<u32>() + get(&counts.refused);
    if calls == counts.logged.swap(calls, Ordering::Relaxed) {
        return;
    }
    let p = &counts.programs;
    let taken = |k: usize| get(&p[k][0]);
    let unread = |k: usize| get(&p[k][1]);
    tracing::info!(
        compute = get(&counts.pipelines[0]),
        graphics = get(&counts.pipelines[1]),
        refused = get(&counts.refused),
        cs = taken(0),
        vs = taken(1),
        ps = taken(2),
        cs_unread = unread(0),
        vs_unread = unread(1),
        ps_unread = unread(2),
        ms_unread = unread(3),
        ms = taken(3),
        spent_ms = counts.micros.load(Ordering::Relaxed) / 1000,
        "raw pipelines made, programs taken and not (unread)"
    );
}

/// The census's thread: asks for every build, then counts until it ends.
fn run_census() {
    let start = Instant::now();
    let mut all: Vec<Arc<Build>> = Vec::new();
    let mut waiting: VecDeque<Arc<Build>> = VecDeque::new();
    let mut idle_since = Instant::now();
    let mut unlooked: VecDeque<Arc<Build>> = VecDeque::new();
    let line = RateLimited::with_interval_ms("raw pipeline census", LINE_INTERVAL_MS);
    tracing::info!("raw pipeline census started");
    while start.elapsed() < CENSUS_DEADLINE {
        let new = std::mem::take(
            &mut *CONSOLE
                .native
                .pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        if !new.is_empty() {
            idle_since = Instant::now();
        }
        all.extend(new.iter().cloned());
        unlooked.extend(new.iter().cloned());
        waiting.extend(new);
        if !ask(&mut waiting) {
            break;
        }
        let orphans_left = translate_orphans(&mut unlooked);
        let settled = !orphans_left
            && all
                .iter()
                .all(|b| matches!(b.status(), Status::Ready | Status::Failed));
        if line.tick().is_some() {
            log_line();
            log_census(&all, false);
        }
        if waiting.is_empty() && settled && idle_since.elapsed() > IDLE_END {
            break;
        }
        if !settled || !waiting.is_empty() {
            idle_since = Instant::now();
        }
        std::thread::sleep(STEP);
    }
    log_line();
    log_census(&all, true);
}

/// Translates, on [`ORPHAN_THREADS`] threads of the census's, up to
/// [`ORPHANS_PER_STEP`] programs the builder never reached: those of
/// failed pipelines after the program that failed them (the builder stops
/// at the first). `left` holds the builds not yet looked at, a build not
/// yet settled going to its back; whether any is left.
fn translate_orphans(left: &mut VecDeque<Arc<Build>>) -> bool {
    let mut orphans: Vec<Arc<Shader>> = Vec::with_capacity(ORPHANS_PER_STEP);
    for _ in 0..left.len() {
        let Some(build) = left.pop_front() else {
            break;
        };
        if matches!(build.status(), Status::Unrequested | Status::Queued) {
            left.push_back(build);
            continue;
        }
        let untranslated = build.shaders.iter().filter(|s| s.translated().is_none());
        let room = ORPHANS_PER_STEP - orphans.len();
        orphans.extend(untranslated.take(room).cloned());
        if orphans.len() == ORPHANS_PER_STEP {
            // It may have more; it is looked at again next step.
            left.push_front(build);
            break;
        }
    }
    let translator = crate::xbox::translator();
    let per_thread = orphans.len().div_ceil(ORPHAN_THREADS).max(1);
    std::thread::scope(|scope| {
        for chunk in orphans.chunks(per_thread) {
            scope.spawn(move || {
                for shader in chunk {
                    let _ = shader.translate_with(translator);
                }
            });
        }
    });
    !left.is_empty()
}

/// Queues what `waiting` holds while the builder has room; false when the
/// device is gone.
fn ask(waiting: &mut VecDeque<Arc<Build>>) -> bool {
    let Some(device) = crate::xbox::device::live_device() else {
        return false;
    };
    let builder = device.gpu().builder();
    while let Some(build) = waiting.front() {
        // Not queued here and still unrequested: the builder is full, and
        // it waits; asked for already: it leaves.
        if !build.ask(|build| builder.queue(build)) && build.status() == Status::Unrequested {
            break;
        }
        waiting.pop_front();
    }
    true
}

/// A reason with its numbers dropped, so reasons group.
pub(crate) fn reason_class(reason: &str) -> String {
    let mut out = String::with_capacity(reason.len().min(120));
    let mut last_digit = false;
    for c in reason.chars().take(120) {
        let digit = c.is_ascii_hexdigit() && (c.is_ascii_digit() || last_digit);
        if digit {
            if !last_digit {
                out.push('#');
            }
        } else {
            out.push(c);
        }
        last_digit = digit;
    }
    out
}

/// What the census found, by program kind, pipeline kind and reason.
#[derive(Default)]
struct Tally {
    /// Programs by kind: translated and compiled, refused, compile failed,
    /// not yet translated.
    programs: [[u32; 4]; 4],
    /// Pipelines by stage set (compute, vertex and pixel, mesh): made,
    /// failed, waiting.
    pipelines: [[u32; 3]; 3],
    reasons: BTreeMap<String, u32>,
}

fn tally(all: &[Arc<Build>]) -> Tally {
    let mut t = Tally::default();
    let mut seen = std::collections::HashSet::new();
    for build in all {
        let set = match build.stage_set() {
            StageSet::Compute => 0,
            StageSet::Graphics => 1,
            StageSet::Mesh => 2,
        };
        t.pipelines[set][match build.status() {
            Status::Ready => 0,
            Status::Failed => 1,
            Status::Unrequested | Status::Queued => 2,
        }] += 1;
        for shader in build.running() {
            if !seen.insert(Arc::as_ptr(shader)) {
                continue;
            }
            let row = &mut t.programs[kind_index(shader.stage())];
            match shader.translated() {
                Some(Ok(_)) => row[0] += 1,
                Some(Err(refusal)) => {
                    let compile = matches!(refusal, crate::shader::Refusal::Compile(_));
                    row[if compile { 2 } else { 1 }] += 1;
                    let key = format!(
                        "{:?}: {}",
                        shader.stage(),
                        reason_class(&refusal.to_string())
                    );
                    *t.reasons.entry(key).or_default() += 1;
                }
                None => row[3] += 1,
            }
        }
    }
    t
}

fn log_census(all: &[Arc<Build>], last: bool) {
    let t = tally(all);
    let row = |k: usize| {
        let r = t.programs[k];
        format!(
            "{} translated, {} refused, {} not compiled, {} waiting",
            r[0], r[1], r[2], r[3]
        )
    };
    let set = |k: usize| {
        let p = t.pipelines[k];
        format!("{} made, {} failed, {} waiting", p[0], p[1], p[2])
    };
    tracing::info!(
        pipelines = all.len(),
        compute = %set(0),
        graphics = %set(1),
        mesh = %set(2),
        cs = %row(0),
        vs = %row(1),
        ps = %row(2),
        ms = %row(3),
        last,
        "raw pipeline census (distinct programs by stage)"
    );
    let mut reasons: Vec<_> = t.reasons.iter().collect();
    reasons.sort_by(|a, b| b.1.cmp(a.1));
    for (reason, count) in reasons
        .into_iter()
        .take(if last { usize::MAX } else { LISTED_REASONS })
    {
        tracing::info!(count, %reason, last, "raw pipeline census refusal");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_group_without_their_numbers() {
        assert_eq!(
            reason_class("the translator does not handle s_sendmsg 0x12 at 0x1c0"),
            "the translator does not handle s_sendmsg #x# at #x#"
        );
        assert_eq!(reason_class("a header of 3 words"), "a header of # words");
        assert_eq!(reason_class("faded"), "faded", "words of hex letters stay");
    }
}
