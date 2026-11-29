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
//! different iterations), or every thread reaches it once whatever its
//! lanes do (outside loops, on every path from the entry to an end, as
//! after a loop the lanes leave apart; written outside every branch),
//! it is the host's group barrier as it stands. Whether lanes reach a
//! block alike is decided on the conditions since the last block every
//! thread reaches, where no loop lies between ([`reach_of`]): the lanes
//! that parted before it all meet again there. Elsewhere the barriers
//! are *counted* ([`Barriers::Counted`]): every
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
//! host may run two of its console waves as one host wave. A wave
//! exchange (`vi_share`) adds host barriers of its own, which every
//! thread of the group runs together: it is refused where the threads
//! may have met different numbers of counted barriers by then
//! ([`check`]), and the arms of a branch the waves take apart are written
//! in the order that lets a consuming wave's exchange follow the
//! producing wave's barrier ([`arms`]). In a group of one console wave
//! there is nothing to count, but the two host waves of a split 64-lane
//! wave must still meet each barrier together: one they may reach apart
//! is refused.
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
    /// The counted barriers the group's waves reach apart, in the order
    /// they are written ([`check`]).
    met: Vec<Met>,
    /// Per block, whether every thread reaches it once
    /// ([`every_thread_meets`]).
    meets: Vec<bool>,
    /// Per block, the condition under which a lane reaches it from the
    /// last block before it that every thread reaches ([`anchored`]).
    from_meet: Vec<Option<Bool>>,
}

/// A counted barrier the group's waves reach apart, as written.
#[derive(Debug, Clone, Copy)]
struct Met {
    /// Its block.
    block: BlockId,
    /// Exchanges (`vi_share`) written before it.
    shares: usize,
    /// The threads that run it, a condition over atoms each thread has
    /// its own copy of; `None` where it is no such condition (a wave-run
    /// barrier whose waves' conditions differ).
    runs: Option<Bool>,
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
    let blocks = barrier_blocks(cx);
    if !matches!(cx.stage, Stage::Compute | Stage::Mesh) || blocks.is_empty() {
        return Ok(());
    }
    let (every, from_meet) = anchored(cx)?;
    cx.barriers.meets = every;
    cx.barriers.from_meet = from_meet;
    if blocks.iter().all(|&b| together(cx, b)) {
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
    let apart: Vec<BlockId> = blocks.into_iter().filter(|&b| !meets(cx, b)).collect();
    for &b in &apart {
        if !loops_alike(cx, b) {
            return Err(Refusal::Flow(
                "a group barrier the waves reach apart, in a loop a wave's lanes leave apart",
            ));
        }
        if !reach_alike(cx, b) {
            let reach = reach_of(cx, b);
            let per_wave = wave_reach::of(cx, b, reach)?.ok_or(Refusal::Flow(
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
    cx.barriers.mode = Barriers::Counted;
    cx.barriers.waves = waves;
    Ok(())
}

/// Whether every thread of the group meets the barriers of block `b`
/// together: it reaches the block on conditions the same in every thread
/// ([`lanes::group_reaches_at`], or from the last block every thread
/// reaches, [`reach_of`]), or every thread does ([`every_thread_meets`]).
fn together(cx: &Cx<'_>, b: BlockId) -> bool {
    lanes::group_reaches_at(cx, b)
        || meets(cx, b)
        || cx
            .barriers
            .from_meet
            .get(b.index())
            .copied()
            .flatten()
            .is_some_and(|r| lanes::group_alike(cx, r))
}

/// [`every_thread_meets`] of block `b`, as [`plan`] found it.
fn meets(cx: &Cx<'_>, b: BlockId) -> bool {
    cx.barriers.meets.get(b.index()).copied().unwrap_or(false)
}

/// The condition under which a lane reaches block `b`: from the last
/// block before it that every thread reaches, where one lies on every
/// path to it outside loops ([`anchored`]), else the structuring stage's
/// reach. Both hold in every lane that reaches `b`; the first is not
/// widened by the branches and loops before that block, whose lanes all
/// meet again there.
pub(super) fn reach_of(cx: &Cx<'_>, b: BlockId) -> Bool {
    let from = cx.barriers.from_meet.get(b.index()).copied().flatten();
    from.unwrap_or_else(|| {
        cx.p.structured
            .blocks()
            .get(b.index())
            .map_or(Bool::FALSE, |l| l.reach)
    })
}

/// Per block, [`every_thread_meets`], and the condition under which a
/// lane reaches it from the last such block, where every path to it from
/// there lies outside loops: the conditions of the branches taken since,
/// with what every lane knows (the entry's reach) at that block. `None`
/// in and after a loop, until the next block every thread reaches.
fn anchored(cx: &mut Cx<'_>) -> Result<(Vec<bool>, Vec<Option<Bool>>), Refusal> {
    let too = |_| Refusal::Flow("a lane condition too large");
    let n = cx.p.cfg.blocks().len();
    let st = cx.p.structured;
    let meets: Vec<bool> = (0..n)
        .map(|i| every_thread_meets(cx, BlockId(u32::try_from(i).unwrap_or(u32::MAX))))
        .collect();
    let known = st.blocks().first().map_or(Bool::TRUE, |b| b.reach);
    let mut from: Vec<Option<Bool>> = vec![None; n];
    for &x in cx.p.cfg.reverse_post_order() {
        let looped = st
            .loops()
            .iter()
            .any(|l| l.blocks.binary_search(&x).is_ok());
        if looped {
            continue;
        }
        if meets.get(x.index()).copied().unwrap_or(false) {
            if let Some(f) = from.get_mut(x.index()) {
                *f = Some(known);
            }
            continue;
        }
        let preds =
            cx.p.ir
                .block(x)
                .map(|b| b.preds.clone())
                .unwrap_or_default();
        let mut reach = Some(Bool::FALSE);
        for p in preds {
            let (Some(r), Some(rp)) = (reach, from.get(p.index()).copied().flatten()) else {
                reach = None;
                break;
            };
            let edge = match st.blocks().get(p.index()).map(|l| l.exit) {
                Some(LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                    ..
                }) if taken != not_taken => {
                    if x == taken {
                        when
                    } else {
                        cx.bools.not(when).map_err(too)?
                    }
                }
                _ => Bool::TRUE,
            };
            let e = cx.bools.and(rp, edge).map_err(too)?;
            reach = Some(cx.bools.or(r, e).map_err(too)?);
        }
        if let Some(f) = from.get_mut(x.index()) {
            *f = reach;
        }
    }
    Ok((meets, from))
}

/// Whether every thread reaches block `b` once, whatever paths its lanes
/// take: `b` lies in no loop and on every path from the entry to an end
/// (the lanes of a wave that parted meet again before it, as after a
/// loop they leave at different iterations, whose only exit leads
/// there). Its barrier is then written where no branch or loop is open
/// around it ([`lower`] refuses it elsewhere), so every thread of the
/// group runs it once, as the console runs it once per wave.
fn every_thread_meets(cx: &Cx<'_>, b: BlockId) -> bool {
    let st = cx.p.structured;
    if st
        .loops()
        .iter()
        .any(|l| l.blocks.binary_search(&b).is_ok())
    {
        return false;
    }
    let n = cx.p.cfg.blocks().len();
    let mut seen = vec![false; n];
    let mut stack = vec![BlockId(0)];
    // Each block is pushed by each of its predecessors at most once.
    for _ in 0..=n.saturating_mul(4) {
        let Some(x) = stack.pop() else {
            return true;
        };
        if x == b {
            continue;
        }
        match seen.get_mut(x.index()) {
            Some(s) if !*s => *s = true,
            _ => continue,
        }
        if st
            .blocks()
            .get(x.index())
            .is_none_or(|l| l.exit == LaneExit::Stop)
        {
            return false;
        }
        if let Some(c) = cx.p.cfg.block(x) {
            stack.extend(c.succs.iter().copied());
        }
    }
    false
}

/// Whether every loop around block `b` runs as many iterations in every
/// lane of a console wave.
fn loops_alike(cx: &Cx<'_>, b: BlockId) -> bool {
    lanes::loops_alike_at(cx, b, &|w| super::lane_test::decided_alike(cx, w))
}

/// Whether every lane of a console wave reaches block `b` alike.
fn reach_alike(cx: &Cx<'_>, b: BlockId) -> bool {
    super::lane_test::decided_alike(cx, reach_of(cx, b))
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
        if !lanes::group_reaches_at(cx, cx.block)
            && meets(cx, cx.block)
            && !cx.out.scopes().is_empty()
        {
            return Err(Refusal::Flow(
                "a group barrier every thread reaches, written in a branch",
            ));
        }
        // Run where the thread's own lane is at the block, which every
        // lane of its console wave decides alike.
        let runs = reach_of(cx, cx.block);
        note_met(cx, Some(runs));
        out.pure.push("vi_barrier();".into());
        return Ok(out);
    };
    let refuse = Refusal::Flow("a group barrier a wave runs on a lane condition, in no closed arm");
    let (from, per_wave) = wave_point(cx, &per_wave)?.ok_or(refuse)?;
    let runs = wave_run_by(cx, from, &per_wave)?;
    note_met(cx, runs);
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

/// The order a branch's arms are written in, as (condition, first arm,
/// second arm), from the branch ending `cur` on `when` to `taken`, else
/// `not_taken`, whose arms meet at `join`. An exchange in one arm closes
/// the arms around it, so the threads of the other arm meet it having
/// met all of that arm's barriers where that arm is written first, and
/// none where it is written second. In a counted program whose exchanges
/// go through group-shared memory, where the group's waves may take the
/// branch apart, one arm holds exchanges and the other none but barriers
/// the waves reach apart: the arm whose exchanges all follow a barrier of
/// its own is written second (a producing wave writes LDS and waits while
/// the consuming one waits, reads and exchanges), the arm whose exchanges
/// all come before its barriers first. Elsewhere the order is kept.
/// Either order runs each lane's arm alike; [`check`] refuses what still
/// miscounts.
pub(super) fn arms(
    cx: &mut Cx<'_>,
    cur: BlockId,
    (when, taken, not_taken): (Bool, BlockId, BlockId),
    join: Option<BlockId>,
) -> Result<(Bool, BlockId, BlockId), Refusal> {
    let kept = (when, taken, not_taken);
    if cx.barriers.mode != Barriers::Counted
        || !lanes::exchanges(cx)
        || lanes::group_alike(cx, when)
    {
        return Ok(kept);
    }
    let t = arm_holds(cx, cur, taken, join);
    let n = arm_holds(cx, cur, not_taken, join);
    let second = |x: &ArmHolds, other: &ArmHolds| {
        other.bars && !other.before && !other.after && x.after && !x.before
    };
    let first = |x: &ArmHolds, other: &ArmHolds| {
        other.bars && !other.before && !other.after && x.before && !x.after
    };
    if second(&t, &n) || first(&n, &t) {
        let not = cx
            .bools
            .not(when)
            .map_err(|_| Refusal::Flow("a lane condition too large"))?;
        return Ok((not, not_taken, taken));
    }
    Ok(kept)
}

/// Lane ops that go through group-shared memory on a split wave.
fn exchanged(k: crate::structure::LaneOpKind) -> bool {
    use crate::structure::LaneOpKind as K;
    matches!(
        k,
        K::Ballot | K::WaveTest | K::ReadFirstLane | K::ReadLane | K::Permute
    )
}

/// What one arm of a branch holds ([`arm_holds`]).
#[derive(Debug, Default)]
struct ArmHolds {
    /// A barrier the group's waves reach apart.
    bars: bool,
    /// A place that may exchange (a lane op, a join's copy of a scalar, a
    /// wave-wide branch) after such a barrier of the arm: in its block
    /// after it, or in a block it dominates.
    after: bool,
    /// One that follows none.
    before: bool,
}

/// Barriers and places that may exchange, as (block, op index): a join's
/// copy before the block's ops, a wave-wide branch after them.
type Places = Vec<(BlockId, u32)>;

/// What the arm from `at` of the branch ending `cur` holds, up to `join`:
/// the blocks `at` dominates.
fn arm_holds(cx: &Cx<'_>, cur: BlockId, at: BlockId, join: Option<BlockId>) -> ArmHolds {
    let n = cx.p.cfg.blocks().len();
    let mut seen = vec![false; n];
    let mut stack = vec![at];
    let (mut bars, mut shares) = (Places::new(), Places::new());
    // Each block is pushed by each of its predecessors at most once.
    for _ in 0..=n.saturating_mul(4) {
        let Some(b) = stack.pop() else {
            break;
        };
        if Some(b) == join || b == cur || !cx.p.cfg.dominates(at, b) {
            continue;
        }
        match seen.get_mut(b.index()) {
            Some(s) if !*s => *s = true,
            _ => continue,
        }
        block_places(cx, b, &mut bars, &mut shares);
        if let Some(x) = cx.p.cfg.block(b) {
            stack.extend(x.succs.iter().copied());
        }
    }
    let follows = |&(sb, si): &(BlockId, u32)| {
        bars.iter().any(|&(bb, bi)| {
            if bb == sb {
                bi < si
            } else {
                cx.p.cfg.dominates(bb, sb)
            }
        })
    };
    ArmHolds {
        bars: !bars.is_empty(),
        after: shares.iter().any(follows),
        before: shares.iter().any(|s| !follows(s)),
    }
}

/// Adds block `b`'s barriers the group's waves reach apart to `bars`, and
/// its places that may exchange to `shares`.
fn block_places(cx: &Cx<'_>, b: BlockId, bars: &mut Places, shares: &mut Places) {
    let Some(block) = cx.p.ir.block(b) else {
        return;
    };
    if cx.p.structured.join_copies().iter().any(|c| c.block == b) {
        shares.push((b, 0));
    }
    for (i, op) in block.ops.iter().enumerate() {
        let i = u32::try_from(i).unwrap_or(u32::MAX);
        if op.class == OpClass::Barrier && !together(cx, b) {
            bars.push((b, i));
        }
        let lane = cx.lane_ops.get(&crate::ir::OpRef { block: b, op: i });
        if lane.is_some_and(|k| k.iter().any(|&k| exchanged(k))) {
            shares.push((b, i));
        }
    }
    let exit = cx.p.structured.blocks().get(b.index()).map(|l| l.exit);
    if let Some(LaneExit::Branch {
        kind: crate::structure::BranchKind::WaveAny { .. },
        ..
    }) = exit
    {
        shares.push((b, u32::MAX));
    }
}

/// Records a counted barrier of the block being lowered that the group's
/// waves reach apart, run by the threads `runs` holds in.
fn note_met(cx: &mut Cx<'_>, runs: Option<Bool>) {
    if cx.barriers.mode != Barriers::Counted || together(cx, cx.block) {
        return;
    }
    cx.barriers.met.push(Met {
        block: cx.block,
        shares: cx.share_blocks.len(),
        runs,
    });
}

/// The threads that run a wave-run barrier written at open arm `from` on
/// the waves' terms `per_wave`, as a condition over atoms the thread
/// holds itself: where every wave has the same terms, none testing a
/// scalar, the threads inside the arms around it (the reach of the block
/// arm `from` branches at) for which the terms hold, since every lane of
/// a wave decides them alike. `None` where the waves' terms differ: which
/// threads run it then depends on the wave's index.
fn wave_run_by(
    cx: &mut Cx<'_>,
    from: usize,
    per_wave: &[Vec<Term>],
) -> Result<Option<Bool>, Refusal> {
    let Some(first) = per_wave.first() else {
        return Ok(None);
    };
    let alike = per_wave.iter().all(|w| w == first) && first.iter().all(|(_, t)| t.is_none());
    let outer = cx
        .out
        .scopes()
        .get(from)
        .and_then(|s| s.as_ref().map(|a| a.outer));
    let (true, Some(outer)) = (alike, outer) else {
        return Ok(None);
    };
    let too = |_| Refusal::Flow("a lane condition too large");
    let mut any = Bool::FALSE;
    for &(c, _) in first {
        any = cx.bools.or(any, c).map_err(too)?;
    }
    Ok(Some(cx.bools.and(outer, any).map_err(too)?))
}

/// The refusal of an exchange where the threads may have met different
/// numbers of counted barriers.
const BEFORE_SHARE: Refusal =
    Refusal::Flow("a group barrier the waves reach apart, before an exchange across halves");

/// Refuses a counted program whose wave exchange adds host barriers where
/// the threads may have met different numbers of barriers. An exchange
/// is run by every thread of the group together (in place, or with the
/// arms around it closed), so its host barriers pair up as the console's
/// would where every thread has met as many counted barriers by then: the
/// barriers the whole group reaches together count alike, and of those
/// the waves reach apart, the ones written before the exchange, each run
/// by the threads a condition over their own atoms gives ([`Met::runs`]),
/// must add up to the same number in every thread whatever the atoms
/// (which the entry's reach constrains): counted as diagrams of "exactly
/// `k` met" for each `k`. Refused too where such a barrier, written
/// before an exchange or in a loop around one, lies in a loop or in a
/// block written twice: a thread would meet it a number of times the
/// conditions do not tell. No thread has ended at an exchange every
/// thread runs, so the end's flags are not involved.
pub(super) fn check(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    if cx.barriers.mode != Barriers::Counted || cx.share_blocks.is_empty() {
        return Ok(());
    }
    let met = cx.barriers.met.clone();
    let shares = cx.share_blocks.clone();
    for m in &met {
        let loops: Vec<&crate::structure::LoopInfo> =
            cx.p.structured
                .loops()
                .iter()
                .filter(|l| l.blocks.binary_search(&m.block).is_ok())
                .collect();
        let around_share = loops
            .iter()
            .any(|l| shares.iter().any(|s| l.blocks.binary_search(s).is_ok()));
        if m.shares >= shares.len() && !around_share {
            continue;
        }
        let twice = met.iter().filter(|x| x.block == m.block).count() > 1;
        let unknown = m.runs.is_none_or(|r| mentions_loop_masks(cx, r));
        if !loops.is_empty() || twice || unknown {
            return Err(BEFORE_SHARE);
        }
    }
    let too = |_| Refusal::Flow("a lane condition too large");
    let known =
        cx.p.structured
            .blocks()
            .first()
            .map_or(Bool::TRUE, |b| b.reach);
    // `exactly[k]`: the threads that have met `k` of them.
    let mut exactly = vec![Bool::TRUE];
    let mut next = met.iter().peekable();
    for share in 0..cx.share_blocks.len() {
        while let Some(m) = next.next_if(|m| m.shares <= share) {
            let runs = m.runs.ok_or(BEFORE_SHARE)?;
            exactly = count_one_more(cx, &exactly, runs).map_err(too)?;
        }
        let mut alike = false;
        for &e in &exactly {
            alike |= cx.bools.implies(known, e).map_err(too)?;
        }
        if !alike {
            return Err(BEFORE_SHARE);
        }
    }
    Ok(())
}

/// `exactly` (per `k`, the threads that have met `k` barriers) after one
/// more barrier, which the threads `runs` holds in meet.
fn count_one_more(
    cx: &mut Cx<'_>,
    exactly: &[Bool],
    runs: Bool,
) -> Result<Vec<Bool>, crate::structure::TooComplex> {
    let skip = cx.bools.not(runs)?;
    let mut out = Vec::with_capacity(exactly.len() + 1);
    let mut below = Bool::FALSE;
    for &e in exactly {
        let stay = cx.bools.and(e, skip)?;
        let moved = cx.bools.and(below, runs)?;
        out.push(cx.bools.or(stay, moved)?);
        below = e;
    }
    out.push(cx.bools.and(below, runs)?);
    Ok(out)
}

/// Whether `c` tests a mask a loop changes, whose atom holds a different
/// value in different iterations.
fn mentions_loop_masks(cx: &Cx<'_>, c: Bool) -> bool {
    use crate::structure::Atom;
    let mut stack = vec![c];
    let mut seen = std::collections::HashSet::new();
    // Each node is visited once; the diagrams hold at most `len` nodes.
    for _ in 0..=cx.bools.len() {
        let Some(n) = stack.pop() else {
            return false;
        };
        let Some(node) = cx.bools.node(n) else {
            continue;
        };
        if !seen.insert(n) {
            continue;
        }
        let atom = cx
            .bools
            .atoms()
            .get(usize::try_from(node.var).unwrap_or(usize::MAX));
        if !matches!(atom, Some(a) if !matches!(a, Atom::LoopPhi(_) | Atom::Unseen(_))) {
            return true;
        }
        stack.push(node.lo);
        stack.push(node.hi);
    }
    true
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
