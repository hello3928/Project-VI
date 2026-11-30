//! The present trace's summary of one frame (`crate::xbox::present_trace`):
//! its notes summed per texture written, the walk back from the presented
//! texture, and the skipped pipelines in the order they block it.
//!
//! **The walk.** Each texture a note writes (a target bound, a view
//! written, a copy's destination) is a node, with its writers counted by
//! kind (draws of every kind, dispatches, copies, clears) and outcome, and
//! its inputs: the textures its recorded writers read. From the presented
//! texture (depth 0), each node's inputs are the next depth, each node
//! once. An input nothing wrote in the frame is a node with no writers:
//! the title uploaded it, or wrote it in an earlier frame.
//!
//! **Skips.** Skipped notes are grouped by pipeline and outcome, each with
//! the least depth of the nodes it writes: a skip that writes the chain
//! comes first, nearest the presented texture first, then by count; a
//! skip whose writes are unknown (a dispatch whose program was refused
//! binds no views, so none are seen) comes last.
//!
//! **Bounds.** [`MAX_NODES`] nodes, [`MAX_NODE_INPUTS`] inputs a node and
//! [`MAX_SKIPS`] skip groups (past them, counted), taken once; the log
//! names at most [`LOGGED_NODES`] nodes and [`LOGGED_SKIPS`] groups.

use std::sync::Arc;

use crate::binding::interface;
use crate::breadcrumbs::{CommandKind, ShaderHashes};
use crate::xbox::pipeline_build::Build;
use crate::xbox::present::MAX_PLANES;
use crate::xbox::present_trace::{Event, OUTCOMES, Outcome, Tex};

/// The most textures summed.
pub(crate) const MAX_NODES: usize = 1_024;

/// The most inputs a node keeps.
pub(crate) const MAX_NODE_INPUTS: usize = 16;

/// The most skip groups summed.
pub(crate) const MAX_SKIPS: usize = 1_024;

/// The most nodes the log names (the chain first).
pub(crate) const LOGGED_NODES: usize = 48;

/// The most skip groups the log names.
pub(crate) const LOGGED_SKIPS: usize = 48;

/// The kinds of writer counted apart.
const GROUPS: usize = 4;

/// The names of the kinds of writer, in order.
const GROUP_NAMES: [&str; GROUPS] = ["draws", "dispatches", "copies", "clears"];

/// Where a note of `kind` is counted: draws of every kind (indirect ones
/// whose kind is not known too), dispatches, copies, clears.
pub(crate) fn group(kind: CommandKind) -> usize {
    match kind {
        CommandKind::Dispatch => 1,
        CommandKind::Copy => 2,
        CommandKind::Other => 3,
        CommandKind::Draw
        | CommandKind::DrawIndexed
        | CommandKind::Mesh
        | CommandKind::Indirect => 0,
    }
}

/// Counts by kind of writer and outcome.
pub(crate) type Counts = [[u32; OUTCOMES]; GROUPS];

/// A texture the frame wrote or read.
#[derive(Clone, Debug)]
pub(crate) struct Node {
    /// The texture.
    pub(crate) tex: Tex,
    /// Its depth in the walk from the presented texture, if it is on it.
    pub(crate) depth: Option<u8>,
    /// Its writers, by kind and outcome.
    pub(crate) counts: Counts,
    /// The textures its recorded writers read.
    pub(crate) inputs: [Tex; MAX_NODE_INPUTS],
    /// Views its recorded writers read or write at computed indices.
    pub(crate) computed: u32,
}

impl Node {
    fn new(tex: Tex) -> Self {
        Self {
            tex,
            depth: None,
            counts: [[0; OUTCOMES]; GROUPS],
            inputs: [Tex::default(); MAX_NODE_INPUTS],
            computed: 0,
        }
    }

    fn add_input(&mut self, input: Tex) {
        if input == self.tex || self.inputs.contains(&input) {
            return;
        }
        if let Some(free) = self.inputs.iter_mut().find(|t| !t.is_some()) {
            *free = input;
        }
    }
}

/// Skipped notes of one pipeline and outcome.
#[derive(Clone, Debug)]
pub(crate) struct Skip {
    /// The pipeline's shader hashes (0 for a copy).
    pub(crate) hashes: ShaderHashes,
    /// Why they were skipped.
    pub(crate) outcome: Outcome,
    /// The kind of writer, as [`group`] counts it.
    pub(crate) group: usize,
    /// How many.
    pub(crate) count: u32,
    /// The least depth of the chain nodes they write.
    pub(crate) depth: Option<u8>,
    /// Whether any of them names what it writes.
    pub(crate) attributed: bool,
    /// The pipeline's build, for the reason.
    pub(crate) build: Option<Arc<Build>>,
    /// Views written at computed indices, summed over them.
    pub(crate) computed_writes: u32,
    /// The group counts of the largest direct dispatch of them.
    pub(crate) groups: [u32; 3],
}

/// One frame summed.
#[derive(Debug)]
pub(crate) struct Report {
    /// The textures, in the order first seen.
    pub(crate) nodes: Vec<Node>,
    /// The walk: node indices by depth.
    pub(crate) chain: Vec<usize>,
    /// The skip groups, in the order they block the chain.
    pub(crate) skips: Vec<Skip>,
    /// Draws and dispatches recorded with no write the trace sees (they
    /// write through views at computed indices, or buffers only), grouped
    /// by pipeline, most views written at computed indices first.
    pub(crate) blind: Vec<Skip>,
    /// Every note, by kind and outcome.
    pub(crate) totals: Counts,
    /// Textures past [`MAX_NODES`] and skips past [`MAX_SKIPS`].
    pub(crate) overflow: (u32, u32),
    planes: [Tex; MAX_PLANES],
}

/// What `event` writes.
fn writes(event: &Event) -> impl Iterator<Item = Tex> + '_ {
    event.targets.all().chain(event.views.writes())
}

impl Report {
    /// An empty report with its storage taken.
    pub(crate) fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(MAX_NODES),
            chain: Vec::with_capacity(MAX_NODES),
            skips: Vec::with_capacity(MAX_SKIPS),
            blind: Vec::with_capacity(MAX_SKIPS),
            totals: [[0; OUTCOMES]; GROUPS],
            overflow: (0, 0),
            planes: [Tex::default(); MAX_PLANES],
        }
    }

    /// Sums `events`, walking back from the presented `planes` (each
    /// plane's first texture).
    pub(crate) fn sum(&mut self, events: &[Event], planes: &[Tex; MAX_PLANES]) {
        self.nodes.clear();
        self.chain.clear();
        self.skips.clear();
        self.blind.clear();
        self.totals = [[0; OUTCOMES]; GROUPS];
        self.overflow = (0, 0);
        self.planes = *planes;
        // The presented textures' nodes come first, so they are summed
        // however many textures the frame writes.
        for &plane in planes.iter().filter(|t| t.is_some()) {
            let _ = self.node(plane);
        }
        for event in events {
            self.add(event);
        }
        self.walk();
        for event in events {
            self.skip(event);
        }
        // Skips whose writes are not seen go largest dispatch first: a
        // pass over a whole target is a candidate writer of it.
        self.skips.sort_by_key(|s| {
            let unseen = if s.attributed { 0 } else { volume(s.groups) };
            (
                s.depth.is_none(),
                s.depth,
                !s.attributed,
                core::cmp::Reverse(unseen),
                core::cmp::Reverse(s.count),
            )
        });
        self.blind.sort_by_key(|s| {
            (
                core::cmp::Reverse(s.computed_writes),
                core::cmp::Reverse(s.count),
            )
        });
    }

    /// The node of `tex`, added if new; `None` past [`MAX_NODES`].
    fn node(&mut self, tex: Tex) -> Option<usize> {
        if let Some(at) = self.nodes.iter().position(|n| n.tex == tex) {
            return Some(at);
        }
        if self.nodes.len() >= MAX_NODES {
            self.overflow.0 += 1;
            return None;
        }
        self.nodes.push(Node::new(tex));
        Some(self.nodes.len() - 1)
    }

    fn add(&mut self, event: &Event) {
        let (g, o) = (group(event.kind), event.outcome as usize);
        self.totals[g][o] += 1;
        for written in writes(event) {
            let Some(at) = self.node(written) else {
                continue;
            };
            let node = &mut self.nodes[at];
            node.counts[g][o] += 1;
            if event.outcome == Outcome::Recorded {
                node.computed += event.views.computed;
                for read in event.views.reads() {
                    node.add_input(read);
                }
            }
        }
    }

    /// Walks back from the presented textures, each node once.
    fn walk(&mut self) {
        let planes = self.planes;
        for plane in planes.into_iter().filter(|t| t.is_some()) {
            let Some(first) = self.node(plane) else {
                continue;
            };
            if self.nodes[first].depth.is_none() {
                self.nodes[first].depth = Some(0);
                self.chain.push(first);
            }
        }
        let mut at = 0;
        while at < self.chain.len() {
            let from = self.chain[at];
            at += 1;
            let depth = self.nodes[from].depth.unwrap_or(0).saturating_add(1);
            let inputs = self.nodes[from].inputs;
            for input in inputs.into_iter().filter(|t| t.is_some()) {
                let Some(next) = self.node(input) else {
                    continue;
                };
                if self.nodes[next].depth.is_none() {
                    self.nodes[next].depth = Some(depth);
                    self.chain.push(next);
                }
            }
        }
    }

    /// Groups `event` with the skips, or with the recorded commands
    /// whose writes are not seen; anything else is left.
    fn skip(&mut self, event: &Event) {
        let attributed = writes(event).next().is_some();
        let group = group(event.kind);
        let recorded = event.outcome == Outcome::Recorded;
        if recorded && (attributed || group >= 2) {
            return;
        }
        let depth = writes(event)
            .filter_map(|t| self.nodes.iter().find(|n| n.tex == t))
            .filter_map(|n| n.depth)
            .min();
        let list = if recorded {
            &mut self.blind
        } else {
            &mut self.skips
        };
        let found = list
            .iter_mut()
            .find(|s| s.hashes == event.hashes && s.outcome == event.outcome && s.group == group);
        if let Some(skip) = found {
            skip.count += 1;
            skip.depth = match (skip.depth, depth) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            skip.attributed |= attributed;
            skip.computed_writes += event.views.computed_writes;
            if volume(event.views.groups) > volume(skip.groups) {
                skip.groups = event.views.groups;
            }
            return;
        }
        if list.len() >= MAX_SKIPS {
            self.overflow.1 += 1;
            return;
        }
        list.push(Skip {
            hashes: event.hashes,
            outcome: event.outcome,
            group,
            count: 1,
            depth,
            attributed,
            build: event.build.clone(),
            computed_writes: event.views.computed_writes,
            groups: event.views.groups,
        });
    }

    /// Logs the summary: totals, the chain, the other textures written,
    /// the skip groups. `noted` is the frame's notes, those past the
    /// bound, and the target handles that named no texture.
    pub(crate) fn log(&self, presents: u64, noted: (usize, u64, u64)) {
        let (events, dropped, unresolved_targets) = noted;
        tracing::info!(
            presents,
            events,
            dropped,
            unresolved_targets,
            nodes = self.nodes.len(),
            overflow = ?self.overflow,
            planes = %Planes(&self.planes),
            totals = %CountsLine(&self.totals),
            "present trace: frame"
        );
        let others = (0..self.nodes.len()).filter(|&i| self.nodes[i].depth.is_none());
        for at in self.chain.iter().copied().chain(others).take(LOGGED_NODES) {
            let node = &self.nodes[at];
            tracing::info!(
                depth = node.depth.map_or(-1, i32::from),
                texture = %node.tex,
                writers = %CountsLine(&node.counts),
                computed_views = node.computed,
                inputs = %Inputs(&node.inputs),
                "present trace: texture"
            );
        }
        // The chain's skips, then those whose writes are not seen, then
        // the rest: each kind has its share of the lines.
        let chain = self.skips.iter().filter(|s| s.depth.is_some());
        let unseen = self.skips.iter().filter(|s| !s.attributed);
        let rest = self
            .skips
            .iter()
            .filter(|s| s.depth.is_none() && s.attributed);
        let share = LOGGED_SKIPS / 2;
        let logged = chain
            .take(LOGGED_SKIPS)
            .chain(unseen.take(share))
            .chain(rest.take(share));
        for skip in logged {
            let [a, b] = skip.hashes.0;
            tracing::info!(
                pipeline = format_args!("{a:016x} {b:016x}"),
                kind = GROUP_NAMES[skip.group],
                outcome = skip.outcome.name(),
                count = skip.count,
                depth = skip.depth.map_or(-1, i32::from),
                writes_known = skip.attributed,
                groups = ?skip.groups,
                why = %Why(skip.build.as_ref(), skip.outcome),
                "present trace: skipped"
            );
        }
        for blind in self.blind.iter().take(LOGGED_SKIPS) {
            let [a, b] = blind.hashes.0;
            tracing::info!(
                pipeline = format_args!("{a:016x} {b:016x}"),
                kind = GROUP_NAMES[blind.group],
                count = blind.count,
                computed_writes = blind.computed_writes,
                groups = ?blind.groups,
                "present trace: recorded, writes not seen"
            );
        }
    }
}

/// The groups a dispatch of `groups` runs.
fn volume(groups: [u32; 3]) -> u64 {
    groups.iter().map(|&g| u64::from(g)).product()
}

/// The presented planes' first textures.
struct Planes<'a>(&'a [Tex; MAX_PLANES]);

impl core::fmt::Display for Planes<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("[")?;
        for (i, tex) in self.0.iter().enumerate().filter(|(_, t)| t.is_some()) {
            write!(f, " {i}: {tex}")?;
        }
        f.write_str(" ]")
    }
}

/// Counts as `draws=3+2[refused:2]`, each kind with any.
struct CountsLine<'a>(&'a Counts);

impl core::fmt::Display for CountsLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut first = true;
        for (name, counts) in GROUP_NAMES.iter().zip(self.0) {
            let skipped: u32 = counts[1..].iter().sum();
            if counts[0] + skipped == 0 {
                continue;
            }
            if !first {
                f.write_str(" ")?;
            }
            first = false;
            write!(f, "{name}={}", counts[0])?;
            if skipped > 0 {
                write!(f, "+{skipped}[")?;
                let why = Outcome::ALL
                    .iter()
                    .zip(counts)
                    .skip(1)
                    .filter(|(_, n)| **n > 0);
                for (i, (outcome, n)) in why.enumerate() {
                    let sep = if i == 0 { "" } else { "," };
                    write!(f, "{sep}{}:{n}", outcome.name())?;
                }
                f.write_str("]")?;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// A node's inputs, as addresses.
struct Inputs<'a>(&'a [Tex; MAX_NODE_INPUTS]);

impl core::fmt::Display for Inputs<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("[")?;
        for (i, tex) in self.0.iter().filter(|t| t.is_some()).enumerate() {
            let sep = if i == 0 { "" } else { " " };
            write!(f, "{sep}{:#x}", tex.address)?;
        }
        f.write_str("]")
    }
}

/// Why a skip group's pipeline has no host pipeline: the first program
/// refused and the refusal, or the binding's reason.
struct Why<'a>(Option<&'a Arc<Build>>, Outcome);

impl core::fmt::Display for Why<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let Some(build) = self.0.filter(|_| self.1 == Outcome::Refused) else {
            return f.write_str(self.1.name());
        };
        for shader in build.running() {
            match shader.translated() {
                Some(Err(refusal)) => {
                    let stage = shader.stage();
                    return write!(f, "{:016x} {stage:?}: {refusal}", shader.hash());
                }
                Some(Ok(program)) => {
                    if let Some(why) = interface::check(&program.interface) {
                        return write!(f, "{:016x}: {why}", shader.hash());
                    }
                }
                None => return write!(f, "{:016x}: not translated", shader.hash()),
            }
        }
        f.write_str("every program translated; the host did not make the pipeline")
    }
}
