//! Control flow as HLSL statements: the reducible graph rebuilt as
//! `if`/`else`, `for (;;)`, `break`, `continue` and `return`.
//!
//! A branch's arms meet again at the branch block's immediate
//! post-dominator in the graph without back edges; the code from there
//! follows the `if`. A loop header opens a `for (;;)` whose body runs from
//! the header: an edge back to it is `continue`, an edge to an exit block
//! is `break`. A loop with several exit blocks records which one a lane
//! leaves for (`ex<n>`) before it breaks, and after the loop an `if` per
//! exit runs that exit's code up to where the exits meet again (their
//! nearest common post-dominator). What these statements cannot say is
//! refused: a jump out of more than one loop, a block with wave-wide
//! operations reached twice. Phis are copies on the edges, written in two
//! steps where one could read another. The walk is an explicit task
//! stack; a block is written more than once only within a bound.

use std::collections::HashMap;

use super::emit::{Cx, emit_op};
use super::{Refusal, bools};
use crate::cfg::BlockId;
use crate::ir::{OpClass, OpRef};
use crate::structure::{Bool, BranchKind, LaneExit, LaneOpKind};

/// Tasks per block the walk may take before it is called a bug.
const TASKS_PER_BLOCK: usize = 16;
/// Ops a program may have written twice to rebuild its joins.
const DUPLICATE_OPS: usize = 4096;
/// Exit blocks one loop may have.
const MAX_LOOP_EXITS: usize = 64;

/// A natural loop as the walk needs it.
struct Loop {
    header: BlockId,
    /// Sorted.
    blocks: Vec<BlockId>,
    /// The blocks outside it that its edges lead to, in the order its
    /// blocks reach them.
    exits: Vec<BlockId>,
    /// Where the exits meet again, when there are several.
    join: Option<BlockId>,
}

impl Loop {
    fn contains(&self, b: BlockId) -> bool {
        self.blocks.binary_search(&b).is_ok()
    }
}

enum Task {
    Seq {
        at: BlockId,
        stop: Option<BlockId>,
        fresh: bool,
    },
    Lines(Vec<String>),
    Close,
    Reopen,
    /// `} else if (...) {`.
    ReopenIf(String),
    /// A line that opens a block.
    Open(String),
    PopLoop,
}

struct Walk {
    ipdom: Vec<Option<BlockId>>,
    loops: Vec<Loop>,
    by_header: HashMap<BlockId, usize>,
    ctx: Vec<usize>,
    emitted: Vec<bool>,
    /// Ops written a second time.
    duplicated: usize,
    tasks: Vec<Task>,
}

pub(super) fn emit_body(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    let n = cx.p.cfg.blocks().len();
    let ipdom = post_dominators(cx);
    let loops = loops(cx, &ipdom)?;
    let by_header = loops
        .iter()
        .enumerate()
        .map(|(i, l)| (l.header, i))
        .collect();
    let mut w = Walk {
        ipdom,
        loops,
        by_header,
        ctx: Vec::new(),
        emitted: vec![false; n],
        duplicated: 0,
        tasks: vec![Task::Seq {
            at: BlockId(0),
            stop: None,
            fresh: false,
        }],
    };
    let bound = n.saturating_mul(TASKS_PER_BLOCK).saturating_add(16);
    for _ in 0..bound {
        let Some(task) = w.tasks.pop() else {
            return Ok(());
        };
        run(cx, &mut w, task)?;
    }
    Err(Refusal::Inconsistent("the flow walk did not end"))
}

fn run(cx: &mut Cx<'_>, w: &mut Walk, task: Task) -> Result<(), Refusal> {
    match task {
        Task::Seq { at, stop, fresh } => seq(cx, w, at, stop, fresh),
        Task::Lines(lines) => {
            for l in lines {
                cx.out.line(&l)?;
            }
            Ok(())
        }
        Task::Close => cx.out.close("}"),
        Task::Reopen => cx.out.reopen("} else {"),
        Task::ReopenIf(cond) => cx.out.reopen(&format!("}} else if ({cond}) {{")),
        Task::Open(line) => cx.out.open(&line),
        Task::PopLoop => {
            w.ctx.pop();
            Ok(())
        }
    }
}

/// Where a walk reaching `cur` stops: at the region's end, or at a jump
/// back to the loop's header or out to an exit (which a loop with several
/// records first).
fn stops_at(
    cx: &mut Cx<'_>,
    w: &Walk,
    cur: BlockId,
    stop: Option<BlockId>,
    fresh: bool,
) -> Result<bool, Refusal> {
    if Some(cur) == stop {
        return Ok(true);
    }
    let Some(&l) = w.ctx.last() else {
        return Ok(false);
    };
    let lp = &w.loops[l];
    if cur == lp.header && !fresh {
        cx.out.line("continue;")?;
        return Ok(true);
    }
    if let Some(k) = lp.exits.iter().position(|&e| e == cur) {
        if lp.exits.len() > 1 {
            cx.out.line(&format!("ex{l} = {k}u;"))?;
        }
        cx.out.line("break;")?;
        return Ok(true);
    }
    if !lp.contains(cur) {
        return Err(Refusal::Flow("a jump out of more than one loop"));
    }
    Ok(false)
}

fn seq(
    cx: &mut Cx<'_>,
    w: &mut Walk,
    at: BlockId,
    stop: Option<BlockId>,
    fresh: bool,
) -> Result<(), Refusal> {
    let mut cur = at;
    let mut fresh = fresh;
    for _ in 0..=w.emitted.len() {
        if stops_at(cx, w, cur, stop, fresh)? {
            return Ok(());
        }
        let entering = w
            .by_header
            .get(&cur)
            .copied()
            .filter(|&l| !(fresh && w.ctx.last() == Some(&l)));
        if let Some(l) = entering {
            return open_loop(cx, w, l, stop);
        }
        fresh = false;
        let done = w
            .emitted
            .get_mut(cur.index())
            .ok_or(Refusal::Inconsistent("a block past the graph"))?;
        if std::mem::replace(done, true) {
            duplicate(cx, w, cur)?;
        }
        block(cx, cur)?;
        let exit =
            cx.p.structured
                .blocks()
                .get(cur.index())
                .map(|b| b.exit)
                .ok_or(Refusal::Inconsistent("a block without an exit"))?;
        match exit {
            LaneExit::Stop => return cx.out.line("return;"),
            LaneExit::Goto(t) => {
                for l in copies(cx, cur, t)? {
                    cx.out.line(&l)?;
                }
                cur = t;
            }
            LaneExit::Branch {
                when,
                kind,
                taken,
                not_taken,
            } => return branch(cx, w, cur, (when, kind, taken, not_taken), stop),
        }
    }
    Err(Refusal::Inconsistent("a straight-line walk did not end"))
}

/// Allows writing block `b` again (a join that two arms reach without
/// sharing a post-dominator, as in `if (a) { if (b) goto out; } x; out:`):
/// each lane runs one copy, so a block with nothing wave-wide in it means
/// the same written twice. Per-lane work that only looks like a lane op
/// (LDS accesses, the lane index, a lane write, a discard) is the same in
/// either copy; what reads other lanes, tests the wave, waits for the
/// group or sends a message (the mesh output counts) is not. Bounded by
/// [`DUPLICATE_OPS`].
fn duplicate(cx: &Cx<'_>, w: &mut Walk, b: BlockId) -> Result<(), Refusal> {
    let block = cx.p.ir.block(b);
    let ops = block.map_or(0, |x| x.ops.len());
    let per_lane = |k: &LaneOpKind| {
        matches!(
            k,
            LaneOpKind::Lds | LaneOpKind::LaneIndex | LaneOpKind::WriteLane
        )
    };
    let wave_wide = cx
        .lane_ops
        .iter()
        .any(|(at, kinds)| at.block == b && !kinds.iter().all(per_lane))
        || matches!(
            cx.p.structured.blocks().get(b.index()).map(|l| l.exit),
            Some(LaneExit::Branch {
                kind: BranchKind::WaveAny { .. },
                ..
            })
        )
        || block.is_some_and(|x| {
            x.ops
                .iter()
                .any(|op| matches!(op.class, OpClass::Barrier | OpClass::Message))
        });
    w.duplicated = w.duplicated.saturating_add(ops.max(1));
    if wave_wide {
        return Err(Refusal::Flow("a block with wave-wide ops reached twice"));
    }
    if w.duplicated > DUPLICATE_OPS {
        return Err(Refusal::Flow("more code reached twice than the bound"));
    }
    Ok(())
}

fn open_loop(
    cx: &mut Cx<'_>,
    w: &mut Walk,
    l: usize,
    stop: Option<BlockId>,
) -> Result<(), Refusal> {
    let lp = &w.loops[l];
    let header = lp.header;
    let several = lp.exits.len() > 1;
    match lp.exits.as_slice() {
        [] => {}
        &[exit] => w.tasks.push(Task::Seq {
            at: exit,
            stop,
            fresh: false,
        }),
        _ => dispatch(w, l, stop),
    }
    let exits = loop_exit_values(cx, header, l)?;
    if !exits.is_empty() {
        w.tasks.push(Task::Lines(exits));
    }
    w.tasks.push(Task::PopLoop);
    w.tasks.push(Task::Close);
    w.tasks.push(Task::Seq {
        at: header,
        stop: None,
        fresh: true,
    });
    w.ctx.push(l);
    cx.out.line(&format!("uint it{l} = 0u;"))?;
    if several {
        cx.out.line(&format!("uint ex{l} = 0u;"))?;
    }
    cx.out.open("[loop] for (;;) {")?;
    cx.out.line(&format!("it{l} += 1u;"))
}

/// The code after loop `l` of several exits: an `if` per exit, on the
/// exit the lane recorded, each running its exit's code up to where the
/// exits meet again; then the code from there. A meeting point outside
/// the enclosing loop is never reached that way (each arm leaves that
/// loop first), so the arms run to their own `break` or `continue`.
fn dispatch(w: &mut Walk, l: usize, stop: Option<BlockId>) {
    let lp = &w.loops[l];
    let exits = lp.exits.clone();
    let join = lp
        .join
        .filter(|j| w.ctx.last().is_none_or(|&p| w.loops[p].contains(*j)));
    if let Some(j) = join {
        w.tasks.push(Task::Seq {
            at: j,
            stop,
            fresh: false,
        });
    }
    w.tasks.push(Task::Close);
    let arm_stop = join.or(stop);
    for (k, &e) in exits.iter().enumerate().rev() {
        w.tasks.push(Task::Seq {
            at: e,
            stop: arm_stop,
            fresh: false,
        });
        if k + 1 == exits.len() {
            w.tasks.push(Task::Reopen);
        } else if k > 0 {
            w.tasks.push(Task::ReopenIf(format!("ex{l} == {k}u")));
        }
    }
    w.tasks.push(Task::Open(format!("if (ex{l} == 0u) {{")));
}

/// Scalars the loop at `header` leaves to code after it, where lanes left
/// at different iterations: each becomes the copy of the lane that left
/// last (the most iterations), as the wave's own scalar is. The lines run
/// where the loop's lanes meet again, after it.
fn loop_exit_values(cx: &mut Cx<'_>, header: BlockId, l: usize) -> Result<Vec<String>, Refusal> {
    let values: Vec<_> =
        cx.p.structured
            .loop_exits()
            .iter()
            .filter(|e| e.header == header)
            .map(|e| e.value)
            .collect();
    if values.is_empty() {
        return Ok(Vec::new());
    }
    super::lanes::cross(cx, crate::structure::LaneOpKind::ReadLane)?;
    let mut lines = vec![
        format!("uint itm{l} = WaveActiveMax(it{l});"),
        format!("uint itl{l} = vi_first_lane(WaveActiveBallot(it{l} == itm{l}));"),
    ];
    for v in values {
        if cx.is_mask(v) {
            return Err(Refusal::Mask("a lane mask left by a divergent loop"));
        }
        let name = cx.val(v)?;
        lines.push(format!("{name} = WaveReadLaneAt({name}, itl{l});"));
    }
    Ok(lines)
}

fn branch(
    cx: &mut Cx<'_>,
    w: &mut Walk,
    cur: BlockId,
    (when, kind, taken, not_taken): (Bool, BranchKind, BlockId, BlockId),
    stop: Option<BlockId>,
) -> Result<(), Refusal> {
    // Arms that meet only outside the loop around them each leave it
    // first, with their own `break` or `continue`.
    let join = w
        .ipdom
        .get(cur.index())
        .copied()
        .flatten()
        .filter(|j| w.ctx.last().is_none_or(|&l| w.loops[l].contains(*j)));
    let cond = bools::expr(cx, when)?;
    let attr = if kind == BranchKind::Uniform {
        "[branch] "
    } else {
        ""
    };
    if let Some(j) = join {
        w.tasks.push(Task::Seq {
            at: j,
            stop,
            fresh: false,
        });
    }
    let else_copies = copies(cx, cur, not_taken)?;
    let then_copies = copies(cx, cur, taken)?;
    w.tasks.push(Task::Close);
    w.tasks.push(Task::Seq {
        at: not_taken,
        stop: join,
        fresh: false,
    });
    w.tasks.push(Task::Lines(else_copies));
    w.tasks.push(Task::Reopen);
    w.tasks.push(Task::Seq {
        at: taken,
        stop: join,
        fresh: false,
    });
    w.tasks.push(Task::Lines(then_copies));
    cx.out.open(&format!("{attr}if ({cond}) {{"))
}

/// The ops of `b`, then the wave-wide test its branch needs.
fn block(cx: &mut Cx<'_>, b: BlockId) -> Result<(), Refusal> {
    cx.block = b;
    let lane =
        cx.p.structured
            .blocks()
            .get(b.index())
            .ok_or(Refusal::Inconsistent("a block without lanes"))?;
    let guards = lane.guards.clone();
    let exit = lane.exit;
    let ops = cx.p.ir.block(b).map_or(0, |x| x.ops.len());
    for i in 0..ops {
        let at = OpRef {
            block: b,
            op: u32::try_from(i).map_err(|_| Refusal::TooLarge)?,
        };
        emit_op(cx, at, guards.get(i).copied().flatten())?;
        if let Some(&lanes) = cx.discards.get(&at) {
            super::stage::discard(cx, lanes)?;
        }
    }
    if let LaneExit::Branch {
        kind: BranchKind::WaveAny { mask },
        ..
    } = exit
    {
        let atom = bools::wave_any_atom(cx, b)
            .ok_or(Refusal::Inconsistent("a wave test without an atom"))?;
        let m = bools::expr(cx, mask)?;
        let any = super::lanes::branch_any(cx, &m)?;
        cx.out.line(&format!("a{atom} = {any};"))?;
    }
    Ok(())
}

/// The phi copies (and loop-mask assignments) on the edge `from` → `to`.
fn copies(cx: &mut Cx<'_>, from: BlockId, to: BlockId) -> Result<Vec<String>, Refusal> {
    let ir = cx.p.ir;
    let target = ir
        .block(to)
        .ok_or(Refusal::Inconsistent("an edge to nowhere"))?;
    let Some(k) = target.preds.iter().position(|&p| p == from) else {
        return Ok(Vec::new());
    };
    let mut pairs: Vec<(String, String)> = Vec::new();
    for phi in &target.phis {
        let arg = ir
            .args(phi)
            .get(k)
            .map(|u| u.value)
            .ok_or(Refusal::Inconsistent("a phi without an argument"))?;
        if let Some(atom) = bools::loop_phi_atom(cx, phi.value) {
            let bit = match cx.masks.get(&arg).copied() {
                Some((_, _, bits)) => bools::expr(cx, bits)?,
                None => format!("({} != 0u)", bools::data_bit(cx, arg)?),
            };
            pairs.push((format!("a{atom}"), bit));
        }
        if cx.is_mask(phi.value) || !cx.is_read(phi.value) {
            continue;
        }
        if cx.is_mask(arg) {
            return Err(Refusal::Mask("a mask merged with data"));
        }
        let src = cx.val(arg)?;
        pairs.push((cx.name_def(phi.value)?, src));
    }
    Ok(parallel(cx, pairs))
}

/// Assignments that all read before any writes.
fn parallel(cx: &mut Cx<'_>, pairs: Vec<(String, String)>) -> Vec<String> {
    if pairs.len() < 2 {
        return pairs
            .into_iter()
            .map(|(d, s)| format!("{d} = {s};"))
            .collect();
    }
    let mut lines = Vec::new();
    let mut temps = Vec::new();
    for (dst, src) in pairs {
        let t = cx.out.temp();
        let ty = if dst.starts_with('a') { "bool" } else { "uint" };
        lines.push(format!("{ty} {t} = {src};"));
        temps.push((dst, t));
    }
    lines.extend(temps.into_iter().map(|(d, t)| format!("{d} = {t};")));
    lines
}

fn loops(cx: &Cx<'_>, ipdom: &[Option<BlockId>]) -> Result<Vec<Loop>, Refusal> {
    let cfg = cx.p.cfg;
    let mut out = Vec::new();
    for info in cx.p.structured.loops() {
        let mut exits: Vec<BlockId> = Vec::new();
        for &b in &info.blocks {
            let block = cfg.block(b).ok_or(Refusal::Inconsistent("a loop block"))?;
            for &s in &block.succs {
                if info.blocks.binary_search(&s).is_err() && !exits.contains(&s) {
                    exits.push(s);
                }
            }
        }
        if exits.len() > MAX_LOOP_EXITS {
            return Err(Refusal::Flow("a loop with too many exit blocks"));
        }
        let join = if exits.len() > 1 {
            meeting_point(ipdom, &exits)
        } else {
            None
        };
        out.push(Loop {
            header: info.header,
            blocks: info.blocks.clone(),
            exits,
            join,
        });
    }
    Ok(out)
}

/// The nearest block that post-dominates every one of `blocks` (one of
/// them, possibly), from the immediate post-dominators; `None` where only
/// the virtual exit does.
fn meeting_point(ipdom: &[Option<BlockId>], blocks: &[BlockId]) -> Option<BlockId> {
    // A chain of post-dominators visits each block at most once.
    let chain = |b: BlockId| -> Vec<BlockId> {
        let mut out = vec![b];
        let mut cur = b;
        for _ in 0..ipdom.len() {
            match ipdom.get(cur.index()).copied().flatten() {
                Some(next) => {
                    out.push(next);
                    cur = next;
                }
                None => break,
            }
        }
        out
    };
    let (&first, rest) = blocks.split_first()?;
    let mut common = chain(first);
    for &b in rest {
        let mine = chain(b);
        let at = common.iter().position(|c| mine.contains(c))?;
        common.drain(..at);
    }
    common.first().copied()
}

/// Immediate post-dominators in the graph without back edges; `None`
/// where only the virtual exit post-dominates.
fn post_dominators(cx: &Cx<'_>) -> Vec<Option<BlockId>> {
    let cfg = cx.p.cfg;
    let n = cfg.blocks().len();
    let exit = n;
    let id = |i: usize| BlockId(u32::try_from(i).unwrap_or(u32::MAX));
    // Forward edges without back edges, among reachable blocks.
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for &b in cfg.reverse_post_order() {
        let block = &cfg.blocks()[b.index()];
        for &s in &block.succs {
            if !cfg.dominates(s, b) {
                succs[b.index()].push(s.index());
                preds[s.index()].push(b.index());
            }
        }
        if succs[b.index()].is_empty() {
            succs[b.index()].push(exit);
            preds[exit].push(b.index());
        }
    }
    let order = reverse_order(&preds, exit, n + 1);
    let mut pos = vec![usize::MAX; n + 1];
    for (i, &b) in order.iter().enumerate() {
        pos[b] = i;
    }
    let mut ipdom = vec![usize::MAX; n + 1];
    ipdom[exit] = exit;
    for _ in 0..=n + 1 {
        let mut changed = false;
        for &b in order.iter().skip(1) {
            let mut new = usize::MAX;
            for &s in &succs[b] {
                if ipdom[s] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    s
                } else {
                    intersect(&ipdom, &pos, new, s)
                };
            }
            if new != usize::MAX && ipdom[b] != new {
                ipdom[b] = new;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (0..n)
        .map(|b| match ipdom[b] {
            d if d == exit || d == usize::MAX => None,
            d => Some(id(d)),
        })
        .collect()
}

/// Reverse post-order of the reversed graph from `exit`.
fn reverse_order(preds: &[Vec<usize>], exit: usize, n: usize) -> Vec<usize> {
    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![(exit, 0usize)];
    seen[exit] = true;
    // Each node is pushed once and each edge followed once.
    while let Some(&mut (b, ref mut i)) = stack.last_mut() {
        if let Some(&p) = preds[b].get(*i) {
            *i += 1;
            if !seen[p] {
                seen[p] = true;
                stack.push((p, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

fn intersect(ipdom: &[usize], pos: &[usize], mut a: usize, mut b: usize) -> usize {
    for _ in 0..=ipdom.len() * 2 {
        if a == b {
            return a;
        }
        while pos[a] > pos[b] {
            a = ipdom[a];
        }
        while pos[b] > pos[a] {
            b = ipdom[b];
        }
    }
    a
}
