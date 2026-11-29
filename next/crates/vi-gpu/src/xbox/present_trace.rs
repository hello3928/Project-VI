//! `PVI_TRACE_PRESENT`: what wrote the presented frame, and what wrote
//! what that read, back to the first command that did not run.
//!
//! With [`ENV_TRACE_PRESENT`] set to `1`, every draw, dispatch, mesh
//! dispatch, indirect execution, texture copy and clear the title records
//! between two presents is noted ([`PresentTrace::command`]): what became
//! of it ([`Outcome`]: recorded, or why it was skipped), its pipeline's
//! shader hashes, the textures it writes (render and depth targets bound,
//! unordered access views written) and the textures it reads (views
//! read), by their title address and shape ([`Tex`]), and a direct
//! dispatch's group counts. Views a program reads or writes at computed
//! indices are counted, not named: the binding does not see them; nor are
//! a skipped dispatch's writes, since a refused program binds nothing.
//! The frame also counts the target handles that name no texture of ours
//! and, per texture, the views the title writes into its heaps.
//!
//! At a present, at most once every ten seconds, the frame's notes are
//! summed per texture written and walked back from each presented plane's
//! texture through the textures its recorded writers read
//! (`crate::xbox::present_report`), and logged: the chain, every other
//! texture written, the pipelines skipped (those that write the chain
//! first, nearest the presented texture first, then those whose writes
//! are not seen, largest dispatch first), each with the refusal of its
//! program, the recorded commands whose writes are not seen, and the
//! views written of each presented texture. Between summaries the notes
//! are dropped at each present.
//!
//! **Bounds.** At most [`MAX_FRAME_EVENTS`] notes a frame (the rest are
//! counted), [`MAX_VIEW_READS`] reads and [`MAX_VIEW_WRITES`] writes a
//! command, [`MAX_VIEWED`] textures with views written; the storage is
//! taken once, when the trace is turned on. A
//! list's commands are noted when they are recorded, not when they run:
//! a list recorded before a present and submitted after it counts in the
//! frame it was recorded in.
//!
//! Off (the default), nothing is noted and the lock is never taken.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use vi_core::RateLimited;

use crate::breadcrumbs::{CommandKind, ShaderHashes};
use crate::texture::HostTexture;
use crate::xbox::pipeline_build::{Build, Status};
use crate::xbox::present::MAX_PLANES;
use crate::xbox::present_report::Report;

/// The environment variable that turns the trace on (`1`).
pub const ENV_TRACE_PRESENT: &str = "PVI_TRACE_PRESENT";

/// The most commands noted in one frame.
pub(crate) const MAX_FRAME_EVENTS: usize = 16_384;

/// The most textures one command's views read that are noted.
pub(crate) const MAX_VIEW_READS: usize = 16;

/// The most textures one command's views write that are noted.
pub(crate) const MAX_VIEW_WRITES: usize = 8;

/// The most render targets a draw binds.
pub(crate) const MAX_DRAW_TARGETS: usize = 8;

/// The most textures whose title views one frame counts.
pub(crate) const MAX_VIEWED: usize = 256;

/// The views the title wrote into its heaps of one texture in a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Viewed {
    /// The texture.
    pub(crate) tex: Tex,
    /// Shader resource views written.
    pub(crate) read: u32,
    /// Unordered access views written.
    pub(crate) written: u32,
}

/// How often a frame is summed and logged.
const SUMMARY_INTERVAL_MS: u64 = 10_000;

/// A texture as the trace names it: its title address and shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tex {
    /// Its first byte in title memory (0: none).
    pub(crate) address: u64,
    /// Its width.
    pub(crate) width: u32,
    /// Its height.
    pub(crate) height: u32,
    /// Its host format.
    pub(crate) format: u32,
}

impl Tex {
    /// The trace's name for `texture`.
    pub(crate) fn of(texture: &HostTexture) -> Self {
        let desc = texture.desc();
        Self {
            address: texture.title().0,
            width: u32::try_from(desc.Width).unwrap_or(u32::MAX),
            height: desc.Height,
            format: u32::try_from(desc.Format.0).unwrap_or(0),
        }
    }

    /// Whether it names a texture.
    pub(crate) fn is_some(self) -> bool {
        self.address != 0
    }
}

impl core::fmt::Display for Tex {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{:#x} {}x{} f{}",
            self.address, self.width, self.height, self.format
        )
    }
}

/// What became of a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum Outcome {
    /// It was recorded.
    Recorded = 0,
    /// The list set no pipeline.
    NoPipeline,
    /// Its host pipeline is not made yet.
    Pending,
    /// Its host pipeline will never be made (a program refused).
    Refused,
    /// Its pipeline is of another kind than the command.
    OtherKind,
    /// A mesh dispatch on a list without the host's mesh interface.
    NoMeshList,
    /// Its programs could not be bound.
    Unbound,
    /// A mesh dispatch of more groups than the host takes.
    TooManyGroups,
    /// A mesh dispatch whose group count is in GPU memory.
    CountInMemory,
    /// An indirect execution of a signature the host does not run.
    NoSignature,
    /// An indirect execution whose arguments lie in no buffer of ours.
    NoArguments,
    /// A copy the host refuses.
    Dropped,
}

/// How many outcomes there are.
pub(crate) const OUTCOMES: usize = 12;

impl Outcome {
    /// Every outcome, in order.
    pub(crate) const ALL: [Self; OUTCOMES] = [
        Self::Recorded,
        Self::NoPipeline,
        Self::Pending,
        Self::Refused,
        Self::OtherKind,
        Self::NoMeshList,
        Self::Unbound,
        Self::TooManyGroups,
        Self::CountInMemory,
        Self::NoSignature,
        Self::NoArguments,
        Self::Dropped,
    ];

    /// Its short name in the log.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Recorded => "recorded",
            Self::NoPipeline => "no-pipeline",
            Self::Pending => "pending",
            Self::Refused => "refused",
            Self::OtherKind => "other-kind",
            Self::NoMeshList => "no-mesh-list",
            Self::Unbound => "unbound",
            Self::TooManyGroups => "too-many-groups",
            Self::CountInMemory => "count-in-memory",
            Self::NoSignature => "no-signature",
            Self::NoArguments => "no-arguments",
            Self::Dropped => "dropped",
        }
    }

    /// The outcome of a pipeline with no host pipeline, by its status.
    pub(crate) fn of_status(status: Status) -> Self {
        match status {
            Status::Unrequested | Status::Queued => Self::Pending,
            Status::Ready | Status::Failed => Self::Refused,
        }
    }
}

/// The textures one command's views read and write, as the binding
/// referenced them, and how many views it reads or writes at computed
/// indices.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DrawViews {
    reads: [Tex; MAX_VIEW_READS],
    writes: [Tex; MAX_VIEW_WRITES],
    /// Views at computed indices.
    pub(crate) computed: u32,
    /// Of them, views written.
    pub(crate) computed_writes: u32,
    /// A direct dispatch's group counts (0 for anything else).
    pub(crate) groups: [u32; 3],
}

impl DrawViews {
    /// Forgets everything, for the next command.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Notes `tex`, read or written, once each; past the bounds, dropped.
    pub(crate) fn note(&mut self, tex: Tex, writes: bool) {
        let list: &mut [Tex] = if writes {
            &mut self.writes
        } else {
            &mut self.reads
        };
        if !tex.is_some() || list.contains(&tex) {
            return;
        }
        if let Some(free) = list.iter_mut().find(|t| !t.is_some()) {
            *free = tex;
        }
    }

    /// The textures read.
    pub(crate) fn reads(&self) -> impl Iterator<Item = Tex> + '_ {
        self.reads.iter().copied().filter(|t| t.is_some())
    }

    /// The textures written.
    pub(crate) fn writes(&self) -> impl Iterator<Item = Tex> + '_ {
        self.writes.iter().copied().filter(|t| t.is_some())
    }
}

/// The render and depth targets a list has bound.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DrawTargets {
    /// The colour targets (unset ones are none).
    pub(crate) colour: [Tex; MAX_DRAW_TARGETS],
    /// The depth target, or none.
    pub(crate) depth: Tex,
}

impl DrawTargets {
    /// The targets bound.
    pub(crate) fn all(&self) -> impl Iterator<Item = Tex> + '_ {
        self.colour
            .iter()
            .chain(core::iter::once(&self.depth))
            .copied()
            .filter(|t| t.is_some())
    }
}

/// One command noted.
#[derive(Clone, Debug)]
pub(crate) struct Event {
    /// What it is.
    pub(crate) kind: CommandKind,
    /// What became of it.
    pub(crate) outcome: Outcome,
    /// Its pipeline's shader hashes.
    pub(crate) hashes: ShaderHashes,
    /// The targets bound (draws and clears).
    pub(crate) targets: DrawTargets,
    /// What its views read and write (and a copy's ends).
    pub(crate) views: DrawViews,
    /// Its pipeline's build, for a skipped command.
    pub(crate) build: Option<Arc<Build>>,
}

/// What one frame noted.
#[derive(Debug)]
struct Frame {
    events: Vec<Event>,
    /// Commands past [`MAX_FRAME_EVENTS`].
    dropped: u64,
    /// Target handles a list bound that name no texture of ours.
    unresolved: u64,
    /// The textures the title wrote views of, and how many.
    viewed: [Viewed; MAX_VIEWED],
}

/// What a present sums a frame with: the notes taken out of the frame
/// (so that no lock the recording threads take is held while it logs),
/// presents so far and the report.
#[derive(Debug)]
struct Summing {
    events: Vec<Event>,
    viewed: [Viewed; MAX_VIEWED],
    presents: u64,
    report: Report,
}

/// The trace, when it is on.
#[derive(Debug)]
pub(crate) struct PresentTrace {
    frame: Mutex<Frame>,
    summing: Mutex<Summing>,
    due: RateLimited,
}

impl PresentTrace {
    /// The trace [`ENV_TRACE_PRESENT`] asks for, or `None`.
    pub(crate) fn from_env() -> Option<Self> {
        let on = std::env::var(ENV_TRACE_PRESENT).is_ok_and(|v| v.trim() == "1");
        on.then(Self::new)
    }

    /// A trace with its storage taken.
    pub(crate) fn new() -> Self {
        tracing::info!(
            every_ms = SUMMARY_INTERVAL_MS,
            "{ENV_TRACE_PRESENT}: the presented frame's writers are traced"
        );
        Self {
            frame: Mutex::new(Frame {
                events: Vec::with_capacity(MAX_FRAME_EVENTS),
                dropped: 0,
                unresolved: 0,
                viewed: [Viewed::default(); MAX_VIEWED],
            }),
            summing: Mutex::new(Summing {
                events: Vec::with_capacity(MAX_FRAME_EVENTS),
                viewed: [Viewed::default(); MAX_VIEWED],
                presents: 0,
                report: Report::new(),
            }),
            due: RateLimited::with_interval_ms("present trace", SUMMARY_INTERVAL_MS),
        }
    }

    fn frame(&self) -> MutexGuard<'_, Frame> {
        self.frame.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes `event`; past [`MAX_FRAME_EVENTS`] it is counted.
    pub(crate) fn note(&self, event: Event) {
        let mut frame = self.frame();
        if frame.events.len() < MAX_FRAME_EVENTS {
            frame.events.push(event);
        } else {
            frame.dropped += 1;
        }
    }

    /// Notes a draw or dispatch of `kind`, with what the list has bound.
    pub(crate) fn command(
        &self,
        kind: CommandKind,
        outcome: Outcome,
        targets: &DrawTargets,
        views: &DrawViews,
        build: Option<&Arc<Build>>,
    ) {
        let draws = !matches!(kind, CommandKind::Dispatch);
        self.note(Event {
            kind,
            outcome,
            hashes: build.map(|b| b.hashes()).unwrap_or_default(),
            targets: if draws {
                *targets
            } else {
                DrawTargets::default()
            },
            views: *views,
            build: build.filter(|_| outcome != Outcome::Recorded).cloned(),
        });
    }

    /// Notes a copy from `from` (none for a buffer) to `to`.
    pub(crate) fn copy(&self, to: Tex, from: Tex, outcome: Outcome) {
        let mut views = DrawViews::default();
        views.note(to, true);
        views.note(from, false);
        self.note(Event {
            kind: CommandKind::Copy,
            outcome,
            hashes: ShaderHashes::default(),
            targets: DrawTargets::default(),
            views,
            build: None,
        });
    }

    /// Notes a render or depth target handle that names no texture of
    /// ours (the draws after it do not write it).
    pub(crate) fn unresolved_target(&self) {
        self.frame().unresolved += 1;
    }

    /// Notes a view of `tex` the title wrote into one of its heaps
    /// (`Create*View`): an unordered access view when `writes`. Past
    /// [`MAX_VIEWED`] textures a frame, dropped.
    pub(crate) fn view_written(&self, tex: Tex, writes: bool) {
        let mut frame = self.frame();
        let at = frame
            .viewed
            .iter()
            .position(|v| v.tex == tex || !v.tex.is_some());
        let Some(entry) = at.map(|at| &mut frame.viewed[at]) else {
            return;
        };
        entry.tex = tex;
        if writes {
            entry.written += 1;
        } else {
            entry.read += 1;
        }
    }

    /// Notes a clear of `target`.
    pub(crate) fn clear(&self, target: Tex) {
        let mut targets = DrawTargets::default();
        targets.colour[0] = target;
        self.note(Event {
            kind: CommandKind::Other,
            outcome: Outcome::Recorded,
            hashes: ShaderHashes::default(),
            targets,
            views: DrawViews::default(),
            build: None,
        });
    }

    /// A frame of `planes` (each plane's first texture, none past the
    /// planes) was presented: the frame's notes are taken, and summed and
    /// logged when a summary is due.
    pub(crate) fn presented(&self, planes: &[Tex; MAX_PLANES]) {
        let mut guard = self.summing.lock().unwrap_or_else(PoisonError::into_inner);
        let summing = &mut *guard;
        summing.presents += 1;
        let (dropped, unresolved) = {
            let mut frame = self.frame();
            core::mem::swap(&mut frame.events, &mut summing.events);
            summing.viewed = core::mem::replace(&mut frame.viewed, [Viewed::default(); MAX_VIEWED]);
            let dropped = core::mem::take(&mut frame.dropped);
            (dropped, core::mem::take(&mut frame.unresolved))
        };
        if self.due.tick().is_some() {
            summing.report.sum(&summing.events, planes);
            let noted = (summing.events.len(), dropped, unresolved);
            summing.report.log(summing.presents, noted);
            log_views(planes, &summing.viewed);
        }
        summing.events.clear();
    }
}

/// Logs the views the title wrote of each presented texture in the
/// frame: views of a presented texture say how the title writes it.
fn log_views(planes: &[Tex; MAX_PLANES], viewed: &[Viewed; MAX_VIEWED]) {
    for (plane, tex) in planes.iter().enumerate().filter(|(_, t)| t.is_some()) {
        let found = viewed.iter().find(|v| v.tex == *tex).copied();
        let views = found.unwrap_or_default();
        tracing::info!(
            plane,
            texture = %tex,
            read = views.read,
            written = views.written,
            "present trace: views the title wrote of a presented texture"
        );
    }
}

#[cfg(test)]
#[path = "present_trace_tests.rs"]
mod tests;
