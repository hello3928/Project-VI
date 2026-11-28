//! Control flow as HLSL statements: the reducible graph rebuilt as
//! `if`/`else`, `for (;;)`, `break`, `continue` and `return`.
//!
//! A branch's arms meet again at the branch block's immediate
//! post-dominator in the graph without back edges; the code from there
//! follows the `if`. A loop header opens a `for (;;)` whose body runs from
//! the header: an edge back to it is `continue`, an edge to the loop's one
//! exit block is `break`. What these statements cannot say is refused: a
//! loop with several exit blocks, a jump out of more than one loop, a
//! block reached twice. Phis are copies on the edges, written in two
//! steps where one could read another. The walk is an explicit task
//! stack; every block is written at most once.

use std::collections::HashMap;

use super::emit::{Cx, emit_op};
use super::{Refusal, bools};
use crate::cfg::BlockId;
use crate::ir::OpRef;
use crate::structure::{Bool, BranchKind, LaneExit};

/// Tasks per block the walk may take before it is called a bug.
const TASKS_PER_BLOCK: usize = 16;
/// Ops a program may have written twice to rebuild its joins.
const DUPLICATE_OPS: usize = 4096;

/// A natural loop as the walk needs it.
struct Loop {
    header: BlockId,
    /// Sorted.
    blocks: Vec<BlockId>,
    exit: Option<BlockId>,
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
    let loops = loops(cx)?;
    let by_header = loops
        .iter()
        .enumerate()
        .map(|(i, l)| (l.header, i))
        .collect();
    let mut w = Walk {
        ipdom: post_dominators(cx),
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
        Task::PopLoop => {
            w.ctx.pop();
            Ok(())
        }
    }
}

/// Where a walk reaching `cur` stops: at the region's end, or at a jump
/// back to the loop's header or out to its exit.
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
    if Some(cur) == lp.exit {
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
/// the same written twice. Bounded by [`DUPLICATE_OPS`].
fn duplicate(cx: &Cx<'_>, w: &mut Walk, b: BlockId) -> Result<(), Refusal> {
    let ops = cx.p.ir.block(b).map_or(0, |x| x.ops.len());
    let wave_wide = cx.lane_ops.keys().any(|at| at.block == b)
        || matches!(
            cx.p.structured.blocks().get(b.index()).map(|l| l.exit),
            Some(LaneExit::Branch {
                kind: BranchKind::WaveAny { .. },
                ..
            })
        )
        || cx.discards.keys().any(|at| at.block == b);
    w.duplicated = w.duplicated.saturating_add(ops.max(1));
    if wave_wide || w.duplicated > DUPLICATE_OPS {
        return Err(Refusal::Flow("a block reached twice"));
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
    if let Some(exit) = lp.exit {
        w.tasks.push(Task::Seq {
            at: exit,
            stop,
            fresh: false,
        });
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
    cx.out.open("[loop] for (;;) {")?;
    cx.out.line(&format!("it{l} += 1u;"))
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
    let join = w.ipdom.get(cur.index()).copied().flatten();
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
        cx.out.line(&format!("a{atom} = WaveActiveAnyTrue({m});"))?;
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

fn loops(cx: &Cx<'_>) -> Result<Vec<Loop>, Refusal> {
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
        if exits.len() > 1 {
            return Err(Refusal::Flow("a loop with several exit blocks"));
        }
        out.push(Loop {
            header: info.header,
            blocks: info.blocks.clone(),
            exit: exits.first().copied(),
        });
    }
    Ok(out)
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
