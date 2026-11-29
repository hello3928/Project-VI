//! Group barriers (`s_barrier`) in groups of several console waves.
//!
//! The console's barrier counts waves: each wave waits at its own `n`th
//! barrier, wherever in the code that is, until every wave of the group
//! has reached its `n`th or ended. A wave that ends counts as arrived.
//! The barrier orders nothing itself; the `s_waitcnt` before it makes the
//! wave's own LDS and memory accesses complete first.
//!
//! Where every thread of the group reaches a barrier together (on
//! conditions the same in every thread, outside loops they leave at
//! different iterations), it is the host's group barrier as it stands.
//! Elsewhere the barriers are *counted* ([`Barriers::Counted`]): every
//! host thread meets one host barrier for each its console wave meets,
//! and a thread that ends keeps meeting them, with nothing else to do,
//! until every thread of the group has ended. Each thread's `n`th host
//! barrier is then the `n`th of its console wave, as on the console. A
//! host barrier at a different place in different host waves relies on
//! what every host's barrier does (it counts arrivals, wherever they come
//! from); within one host wave the threads must meet it together, so
//! every thread of a console wave meets a counted barrier alike (both
//! halves of a split 64-lane wave then count alike), outside loops its
//! lanes leave at different iterations. The console runs the barrier once
//! for the wave wherever one of its lanes is at it: a barrier reached on
//! a lane condition (an `if` on EXEC, as the first lane's output request)
//! is run by the whole wave where the lanes' places in the group tell
//! which waves have a lane there ([`wave_reach`]), after the arms around
//! it are closed up to one whole waves enter, and is refused elsewhere.
//! Every end of the program must be reached alike by a wave's lanes. A
//! 32-lane mesh program of more than 32 threads is refused: a 64-lane
//! host may run two of its console waves as one host wave. So is a wave
//! exchange (`vi_share`, which adds host barriers of its own that the
//! other waves would not count) after a barrier the waves reach apart. In
//! a group of one console wave there is nothing to count, but the two
//! host waves of a split 64-lane wave must still meet each barrier
//! together: one they may reach apart is refused.
//!
//! The end of a thread: each window between two host barriers has a
//! flag (`vi_bar_run`, three of them in turn) that every thread still
//! running sets at the window's start; a thread that has ended waits at
//! barriers until the window before has no flag set, which every ended
//! thread reads alike, after the same barrier, so they all stop together.
//! The flag of window `n` is set in window `n`, read in window `n + 1` and
//! cleared in window `n + 2`, each step between barriers.
//!
//! A host barrier orders group-shared memory; where the program writes
//! title memory or views it orders those too.

use std::collections::HashMap;

use super::emit::{Cx, OpOut};
use super::wave_reach::Term;
use super::{Halves, Refusal, Stage, bools, lanes, wave_reach};
use crate::cfg::BlockId;
use crate::ir::OpClass;
use crate::structure::{Bool, LaneExit};

/// Host barriers a thread that has ended meets at most while it waits for
/// the others; past it the thread ends (which hosts count as arrived, as
/// the console does, though no host promises it).
pub const MAX_END_BARRIERS: u32 = 1 << 20;

/// How a program's barriers are lowered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Barriers {
    /// Every barrier is reached by the whole group together, or the group
    /// is one console wave: the host's group barrier.
    #[default]
    Group,
    /// Barriers counted per thread, the ends padded.
    Counted,
}

/// How a program's barriers are lowered, and per barrier block a wave
/// runs on a lane condition the condition per console wave
/// ([`wave_reach::of`]).
#[derive(Debug, Clone, Default)]
pub(super) struct Plan {
    /// How.
    pub mode: Barriers,
    waves: HashMap<BlockId, Vec<Vec<Term>>>,
}

/// The barrier ops' blocks.
fn barrier_blocks(cx: &Cx<'_>) -> Vec<BlockId> {
    let mut out = Vec::new();
    for (i, b) in cx.p.ir.blocks().iter().enumerate() {
        if b.ops.iter().any(|op| op.class == OpClass::Barrier) {
            out.push(BlockId(u32::try_from(i).unwrap_or(u32::MAX)));
        }
    }
    out
}

/// Decides how the program's barriers are lowered ([`Cx::barriers`]),
/// refusing a program whose barriers cannot be counted.
pub(super) fn plan(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    cx.barriers = Plan::default();
    if !matches!(cx.stage, Stage::Compute | Stage::Mesh) {
        return Ok(());
    }
    let blocks = barrier_blocks(cx);
    if blocks.iter().all(|&b| lanes::group_reaches_at(cx, b)) {
        return Ok(());
    }
    if lanes::console_waves(cx) < 2 {
        // One console wave: nothing to count, but the two host waves of a
        // split one must meet the host barrier together.
        if cx.halves == Halves::Split {
            return Err(Refusal::Flow(
                "a group barrier the lanes of a wave the host splits reach apart",
            ));
        }
        return Ok(());
    }
    if !cx.wave64 && cx.stage == Stage::Mesh {
        return Err(Refusal::Flow(
            "a group barrier the waves reach apart, in 32-lane waves a host may run two of",
        ));
    }
    let mut waves = HashMap::new();
    for &b in &blocks {
        if !loops_alike(cx, b) {
            return Err(Refusal::Flow(
                "a group barrier the waves reach apart, in a loop a wave's lanes leave apart",
            ));
        }
        if !reach_alike(cx, b) {
            let per_wave = wave_reach::of(cx, b)?.ok_or(Refusal::Flow(
                "a group barrier the waves reach apart, which a wave's lanes reach apart",
            ))?;
            waves.insert(b, per_wave);
        }
    }
    let ends = cx.p.structured.blocks().iter().enumerate();
    let ends: Vec<BlockId> = ends
        .filter(|(_, l)| l.exit == LaneExit::Stop)
        .map(|(i, _)| BlockId(u32::try_from(i).unwrap_or(u32::MAX)))
        .collect();
    if !ends
        .iter()
        .all(|&b| loops_alike(cx, b) && reach_alike(cx, b))
    {
        return Err(Refusal::Flow(
            "a group barrier the waves reach apart, and an end a wave's lanes reach apart",
        ));
    }
    cx.barriers = Plan {
        mode: Barriers::Counted,
        waves,
    };
    Ok(())
}

/// Whether every loop around block `b` runs as many iterations in every
/// lane of a console wave.
fn loops_alike(cx: &Cx<'_>, b: BlockId) -> bool {
    lanes::loops_alike_at(cx, b, &|w| super::lane_test::decided_alike(cx, w))
}

/// Whether every lane of a console wave reaches block `b` alike.
fn reach_alike(cx: &Cx<'_>, b: BlockId) -> bool {
    let reach = cx.p.structured.blocks().get(b.index()).map(|l| l.reach);
    reach.is_some_and(|r| super::lane_test::decided_alike(cx, r))
}

/// `s_barrier`: the host's group barrier, through [`prelude`]'s
/// `vi_barrier`. A counted barrier a wave runs on a lane condition is run
/// by every thread of the wave where a lane of it is at the barrier: the
/// arms around it are closed up to one that whole waves enter, the
/// barrier is run there on its wave's condition, and the arms are opened
/// again. Graphics stages have one console wave per group on the host,
/// and nothing to wait for.
pub(super) fn lower(cx: &mut Cx<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    if !matches!(cx.stage, Stage::Compute | Stage::Mesh) {
        return Ok(out);
    }
    let Some(per_wave) = cx.barriers.waves.get(&cx.block).cloned() else {
        out.pure.push("vi_barrier();".into());
        return Ok(out);
    };
    let refuse = Refusal::Flow("a group barrier a wave runs on a lane condition, in no closed arm");
    let (from, per_wave) = wave_point(cx, &per_wave)?.ok_or(refuse)?;
    let mut waves = Vec::new();
    let shift = if cx.wave64 { 6 } else { 5 };
    for (w, terms) in per_wave.iter().enumerate() {
        let mut any = Vec::new();
        for (c, test) in terms {
            let mut e = bools::expr(cx, *c)?;
            if let Some(t) = test {
                let s = cx.val(t.scalar)?;
                e = format!("({e} && {})", t.render(&s));
            }
            any.push(e);
        }
        if !any.is_empty() {
            waves.push(format!(
                "((vi_gi >> {shift}u) == {w}u && ({}))",
                any.join(" || ")
            ));
        }
    }
    let cond = if waves.is_empty() {
        "false".to_owned()
    } else {
        waves.join(" || ")
    };
    let arms = cx.out.split(from)?;
    cx.out.line(&format!("if ({cond}) vi_barrier();"))?;
    cx.out.rejoin(arms)?;
    Ok(out)
}

/// Where a wave-run barrier goes: the first arm it closes, and the waves'
/// terms there.
type WavePoint = (usize, Vec<Vec<Term>>);

/// The first of the open arms a wave-run barrier closes, and the waves'
/// terms as a thread there decides them ([`wave_reach::decidable_at`]):
/// the innermost arm whose branch whole console waves reach (on a
/// condition the same in every lane), with only arms inside it, where
/// every term can be decided, its scalar tested defined.
fn wave_point(cx: &mut Cx<'_>, per_wave: &[Vec<Term>]) -> Result<Option<WavePoint>, Refusal> {
    let arms: Vec<Option<(BlockId, Bool)>> = cx
        .out
        .scopes()
        .iter()
        .map(|s| s.as_ref().map(|a| (a.block, a.outer)))
        .collect();
    for (i, arm) in arms.iter().enumerate().rev() {
        let Some((block, outer)) = *arm else {
            return Ok(None);
        };
        if !super::lane_test::decided_alike(cx, outer) {
            continue;
        }
        if let Some(decided) = decide_terms(cx, per_wave, block)? {
            return Ok(Some((i, decided)));
        }
    }
    Ok(None)
}

/// `per_wave` as a thread at the end of `block` decides it; `None` where
/// it cannot.
fn decide_terms(
    cx: &mut Cx<'_>,
    per_wave: &[Vec<Term>],
    block: BlockId,
) -> Result<Option<Vec<Vec<Term>>>, Refusal> {
    let mut decided = Vec::with_capacity(per_wave.len());
    for terms in per_wave {
        let mut wave = Vec::with_capacity(terms.len());
        for (c, test) in terms {
            let Some(d) = wave_reach::decidable_at(cx, *c, block)? else {
                return Ok(None);
            };
            if test
                .as_ref()
                .is_some_and(|t| !super::lanes::defined_by(cx, t.scalar, block))
            {
                return Ok(None);
            }
            wave.push((d, test.clone()));
        }
        decided.push(wave);
    }
    Ok(Some(decided))
}

/// Whether a barrier closes the arms around it: the program has one a
/// wave runs on a lane condition.
pub(super) fn closes_arms(cx: &Cx<'_>) -> bool {
    !cx.barriers.waves.is_empty()
}

/// What ends the program: a counted program waits for the others first.
pub(super) fn end(cx: &Cx<'_>) -> &'static [&'static str] {
    match cx.barriers.mode {
        Barriers::Group => &["return;"],
        Barriers::Counted => &["vi_bar_end();", "return;"],
    }
}

/// Refuses a counted program whose wave exchange adds host barriers where
/// the threads may have met different numbers of barriers: after a
/// barrier the group's waves reach apart. An exchange the group reaches
/// together before any such barrier finds every thread at the same count.
pub(super) fn check(cx: &Cx<'_>) -> Result<(), Refusal> {
    if cx.barriers.mode != Barriers::Counted || cx.share_blocks.is_empty() {
        return Ok(());
    }
    let apart: Vec<BlockId> = barrier_blocks(cx)
        .into_iter()
        .filter(|&b| !lanes::group_reaches_at(cx, b))
        .collect();
    let mut after = reachable(cx, &apart);
    for b in &apart {
        if let Some(s) = after.get_mut(b.index()) {
            *s = true;
        }
    }
    if cx
        .share_blocks
        .iter()
        .any(|b| after.get(b.index()).copied().unwrap_or(true))
    {
        return Err(Refusal::Flow(
            "a group barrier the waves reach apart, before an exchange across halves",
        ));
    }
    Ok(())
}

/// Per block, whether a path leads to it from one of `from`.
fn reachable(cx: &Cx<'_>, from: &[BlockId]) -> Vec<bool> {
    let n = cx.p.cfg.blocks().len();
    let mut seen = vec![false; n];
    let mut stack: Vec<BlockId> = Vec::new();
    for &b in from {
        stack.extend(
            cx.p.cfg
                .block(b)
                .map(|x| x.succs.clone())
                .unwrap_or_default(),
        );
    }
    // Each block is pushed once its first time seen: at most `n` pops
    // past the starts' successors.
    for _ in 0..=n.saturating_mul(2).saturating_add(stack.len()) {
        let Some(b) = stack.pop() else {
            break;
        };
        match seen.get_mut(b.index()) {
            Some(s) if !*s => *s = true,
            _ => continue,
        }
        if let Some(x) = cx.p.cfg.block(b) {
            stack.extend(x.succs.iter().copied());
        }
    }
    seen
}

/// The lines at the top of the entry point: window 0's flag set, the
/// next one's cleared.
pub(super) fn init(cx: &Cx<'_>) -> Vec<String> {
    if cx.barriers.mode != Barriers::Counted {
        return Vec::new();
    }
    vec![
        "vi_bars = 0u;".into(),
        "vi_bar_run[0] = 1u;".into(),
        "vi_bar_run[1] = 0u;".into(),
    ]
}

/// Group-shared dwords the barriers take.
pub(super) fn shared_dwords(cx: &Cx<'_>) -> u32 {
    if cx.barriers.mode == Barriers::Counted {
        3
    } else {
        0
    }
}

/// `vi_barrier`, and for a counted program `vi_bar_end`.
pub(super) fn prelude(cx: &Cx<'_>) -> Vec<String> {
    if !matches!(cx.stage, Stage::Compute | Stage::Mesh) || barrier_blocks(cx).is_empty() {
        return Vec::new();
    }
    let writes = cx.iface.page_writes || cx.iface.views.iter().any(|v| v.writes);
    let sync = if writes {
        "AllMemoryBarrierWithGroupSync();"
    } else {
        "GroupMemoryBarrierWithGroupSync();"
    };
    if cx.barriers.mode == Barriers::Group {
        return vec![format!("void vi_barrier() {{ {sync} }}")];
    }
    vec![
        "static uint vi_bars;".into(),
        "groupshared uint vi_bar_run[3];".into(),
        "void vi_barrier() {".into(),
        format!("  {sync}"),
        "  vi_bars += 1u;".into(),
        "  vi_bar_run[vi_bars % 3u] = 1u;".into(),
        "  vi_bar_run[(vi_bars + 1u) % 3u] = 0u;".into(),
        "}".into(),
        "void vi_bar_end() {".into(),
        format!("  [loop] for (uint k = 0u; k < {MAX_END_BARRIERS}u; k++) {{"),
        format!("    {sync}"),
        "    vi_bars += 1u;".into(),
        "    vi_bar_run[(vi_bars + 1u) % 3u] = 0u;".into(),
        "    if (vi_bar_run[(vi_bars + 2u) % 3u] == 0u) break;".into(),
        "  }".into(),
        "}".into(),
    ]
}
