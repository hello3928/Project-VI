//! Scalars a loop hands on where the lanes record when they run the
//! value's block ([`LoopExit::at`]): the copy of a lane with the latest
//! record, which ran the block when the wave last did.
//!
//! A record is the lane's iteration (`it<n>`) of each loop from the loop
//! that hands the value on in to the block (`lr<h>_<b>_<k>`, the `k`th
//! loop out of loop `h`, at block `b`), all 0 before the loop. A
//! waterfall loop runs once on the host, every group at once, so its
//! count is not the console's: there a lane's iteration is told by the
//! first lane (plus 1) of the lanes with its values of the waterfall's
//! reads and of the waterfalls around it in the record (`wk<n>`), as the
//! console runs the groups in the order of their first lanes. The latest
//! record is found one loop at a time (the largest count, then the
//! largest of the next among the lanes with it) over the lanes that
//! entered the loop, which meet after it. On a split 64-lane wave this is
//! refused: the records of the other half are not exchanged.
//!
//! A join some of whose edges leave a loop ([`JoinCopy::leaves`]) orders
//! its lanes' edges the same way: each lane records the edge it came by
//! as three keys, `o<b>` the edge's place in reverse post-order (the
//! loop's header's for an edge out of the loop), `oi<b>` the loop's
//! iteration it left in (0 for the others) and `on<b>` the edge's own
//! place; the copy is of the first lane with the largest, key by key.
//!
//! [`LoopExit::at`]: crate::structure::LoopExit
//! [`JoinCopy::leaves`]: crate::structure::JoinCopy

use super::Refusal;
use super::emit::Cx;
use crate::cfg::BlockId;
use crate::ir::{RegFile, ValueId};
use crate::structure::{JoinCopy, LaneOpKind, LoopExit};

/// The loops of a record, outermost first: indices into the structured
/// loops of those holding `at`, from the one headed by `header` in.
fn chain(cx: &Cx<'_>, header: BlockId, at: BlockId) -> Result<Vec<usize>, Refusal> {
    let loops = cx.p.structured.loops();
    let holds = |i: usize, b: BlockId| loops[i].blocks.binary_search(&b).is_ok();
    let top = loops
        .iter()
        .position(|l| l.header == header)
        .ok_or(Refusal::Inconsistent("a loop exit without its loop"))?;
    let mut out: Vec<usize> = (0..loops.len())
        .filter(|&i| holds(i, at) && holds(top, loops[i].header))
        .collect();
    // Nested natural loops have fewer blocks than the loops around them.
    out.sort_by_key(|&i| std::cmp::Reverse(loops[i].blocks.len()));
    Ok(out)
}

/// The record-keeping exits, deduplicated by loop and block.
fn records(cx: &Cx<'_>) -> Vec<(BlockId, BlockId)> {
    let mut out: Vec<(BlockId, BlockId)> =
        cx.p.structured
            .loop_exits()
            .iter()
            .filter_map(|e| e.at.map(|at| (e.header, at)))
            .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The index of the loop headed by `header`.
fn index(cx: &Cx<'_>, header: BlockId) -> Result<usize, Refusal> {
    cx.p.structured
        .loops()
        .iter()
        .position(|l| l.header == header)
        .ok_or(Refusal::Inconsistent("a loop exit without its loop"))
}

fn record(h: usize, at: BlockId, k: usize) -> String {
    format!("lr{h}_{}_{k}", at.0)
}

/// Whether loop `i` is a waterfall loop.
fn waterfall(cx: &Cx<'_>, i: usize) -> bool {
    let header = cx.p.structured.loops()[i].header;
    cx.p.structured
        .waterfalls()
        .iter()
        .any(|w| w.header == header)
}

/// The waterfall loops some record counts, with the waterfalls around
/// each in its record (outermost first, itself last).
fn waterfall_keys(cx: &Cx<'_>) -> Result<Vec<Vec<usize>>, Refusal> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (header, at) in records(cx) {
        let c = chain(cx, header, at)?;
        for (k, &i) in c.iter().enumerate() {
            if waterfall(cx, i) && !out.iter().any(|w| w.last() == Some(&i)) {
                out.push(
                    c[..=k]
                        .iter()
                        .copied()
                        .filter(|&j| waterfall(cx, j))
                        .collect(),
                );
            }
        }
    }
    Ok(out)
}

/// Declarations at the top of the body: the records and waterfall keys.
pub(super) fn declare(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    for (header, at) in records(cx) {
        let h = index(cx, header)?;
        for k in 0..chain(cx, header, at)?.len() {
            cx.out.line(&format!("uint {} = 0u;", record(h, at, k)))?;
        }
    }
    for w in waterfall_keys(cx)? {
        if let Some(i) = w.last() {
            cx.out.line(&format!("uint wk{i} = 0u;"))?;
        }
    }
    Ok(())
}

/// The lines that clear the records of loop `l` before it is entered.
pub(super) fn reset(cx: &Cx<'_>, l: usize) -> Result<Vec<String>, Refusal> {
    let mut out = Vec::new();
    for (header, at) in records(cx) {
        if index(cx, header)? == l {
            for k in 0..chain(cx, header, at)?.len() {
                out.push(format!("{} = 0u;", record(l, at, k)));
            }
        }
    }
    Ok(out)
}

/// The values a waterfall loop's own `v_readfirstlane_b32` ops read (not
/// those of loops inside it).
fn waterfall_reads(cx: &Cx<'_>, i: usize) -> Vec<ValueId> {
    let loops = cx.p.structured.loops();
    let header = loops[i].header;
    let holds = |l: usize, b: BlockId| loops[l].blocks.binary_search(&b).is_ok();
    let own = |b: BlockId| (0..loops.len()).all(|j| j == i || !holds(j, b) || holds(j, header));
    let ir = cx.p.ir;
    cx.p.structured
        .waterfalls()
        .iter()
        .filter(|w| w.header == header)
        .flat_map(|w| w.reads.iter())
        .filter(|at| own(at.block))
        .filter_map(|&at| ir.op(at))
        .flat_map(|op| ir.reads(op).iter())
        .filter(|u| u.reg.file() == RegFile::Vector)
        .map(|u| u.value)
        .collect()
}

/// At the start of block `b`: the keys of the waterfall loops it heads,
/// then the records kept there.
pub(super) fn at_block(cx: &mut Cx<'_>, b: BlockId) -> Result<(), Refusal> {
    for w in waterfall_keys(cx)? {
        let Some(&i) = w.last() else {
            continue;
        };
        if cx.p.structured.loops()[i].header != b {
            continue;
        }
        let mut matches = Vec::new();
        for j in w {
            for v in waterfall_reads(cx, j) {
                matches.push(format!("WaveMatch({})", cx.val(v)?));
            }
        }
        if matches.is_empty() {
            return Err(Refusal::Inconsistent("a waterfall loop without reads"));
        }
        let m = matches.join(" & ");
        cx.out.line(&format!("wk{i} = vi_first_lane({m}) + 1u;"))?;
    }
    for (header, at) in records(cx) {
        if at != b {
            continue;
        }
        let h = index(cx, header)?;
        for (k, i) in chain(cx, header, at)?.into_iter().enumerate() {
            let key = if waterfall(cx, i) {
                format!("wk{i}")
            } else {
                format!("it{i}")
            };
            cx.out.line(&format!("{} = {key};", record(h, at, k)))?;
        }
    }
    Ok(())
}

/// After loop `l` (headed by `header`), where the lanes that entered it
/// meet: each recorded value becomes the copy of the first lane with the
/// latest record.
pub(super) fn copies(cx: &mut Cx<'_>, header: BlockId, l: usize) -> Result<Vec<String>, Refusal> {
    let exits: Vec<LoopExit> =
        cx.p.structured
            .loop_exits()
            .iter()
            .filter(|e| e.header == header && e.at.is_some())
            .copied()
            .collect();
    if exits.is_empty() {
        return Ok(Vec::new());
    }
    super::lanes::cross(cx, LaneOpKind::ReadLane)?;
    let mut lines = Vec::new();
    for (h, at) in records(cx).into_iter().filter(|r| r.0 == header) {
        let depth = chain(cx, h, at)?.len();
        let mut held = String::from("true");
        for k in 0..depth {
            let r = record(l, at, k);
            let m = format!("lm{l}_{}_{k}", at.0);
            lines.push(format!("uint {m} = WaveActiveMax({held} ? {r} : 0u);"));
            held = format!("{held} && {r} == {m}");
        }
        let lane = format!("ll{l}_{}", at.0);
        lines.push(format!(
            "uint {lane} = vi_first_lane(WaveActiveBallot({held}));"
        ));
        for e in exits.iter().filter(|e| e.at == Some(at)) {
            if cx.is_mask(e.value) {
                return Err(Refusal::Mask("a lane mask left by a divergent loop"));
            }
            let name = cx.val(e.value)?;
            lines.push(format!("{name} = WaveReadLaneAt({name}, {lane});"));
        }
    }
    Ok(lines)
}

/// The loop the edges into join `b` leave, if its copies are ordered by
/// that loop ([`JoinCopy::leaves`]).
fn left(cx: &Cx<'_>, b: BlockId) -> Option<BlockId> {
    cx.p.structured
        .join_copies()
        .iter()
        .filter(|c| c.block == b)
        .find_map(|c: &JoinCopy| c.leaves)
}

/// The declarations of the extra keys of the joins whose edges leave a
/// loop.
pub(super) fn declare_joins(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    let mut joins: Vec<BlockId> =
        cx.p.structured
            .join_copies()
            .iter()
            .filter(|c| c.leaves.is_some())
            .map(|c| c.block)
            .collect();
    joins.dedup();
    for b in joins {
        let n = b.0;
        cx.out.line(&format!("uint oi{n} = 0u, on{n} = 0u;"))?;
    }
    Ok(())
}

/// The keys a lane records on the edge `from -> to` into a join whose
/// edges leave a loop, `None` for other joins.
pub(super) fn join_keys(
    cx: &Cx<'_>,
    from: BlockId,
    to: BlockId,
) -> Result<Option<Vec<(String, String)>>, Refusal> {
    let Some(header) = left(cx, to) else {
        return Ok(None);
    };
    let rpo = cx.p.cfg.reverse_post_order();
    let place = |b: BlockId| {
        rpo.iter()
            .position(|&x| x == b)
            .ok_or(Refusal::Inconsistent("an edge from an unreached block"))
    };
    let l = index(cx, header)?;
    let out = cx.p.structured.loops()[l]
        .blocks
        .binary_search(&from)
        .is_ok();
    let (major, it, minor) = if out {
        (place(header)?, format!("it{l}"), place(from)?)
    } else {
        (place(from)?, "0u".to_owned(), 0)
    };
    let n = to.0;
    Ok(Some(vec![
        (format!("o{n}"), format!("{major}u")),
        (format!("oi{n}"), it),
        (format!("on{n}"), format!("{minor}u")),
    ]))
}

/// At join `b` whose edges leave a loop: the lines that find the first
/// lane with the latest edge, and its name; `None` for other joins. On a
/// split wave it is refused.
pub(super) fn join_lane(cx: &mut Cx<'_>, b: BlockId) -> Result<Option<String>, Refusal> {
    if left(cx, b).is_none() {
        return Ok(None);
    }
    if super::lanes::exchanges(cx) {
        return Err(Refusal::CrossHalf(LaneOpKind::ReadLane));
    }
    super::lanes::cross(cx, LaneOpKind::ReadLane)?;
    let n = b.0;
    let mut held = String::from("true");
    for key in ["o", "oi", "on"] {
        let m = cx.out.temp();
        cx.out.line(&format!(
            "uint {m} = WaveActiveMax({held} ? {key}{n} : 0u);"
        ))?;
        held = format!("{held} && {key}{n} == {m}");
    }
    let lane = cx.out.temp();
    cx.out.line(&format!(
        "uint {lane} = vi_first_lane(WaveActiveBallot({held}));"
    ))?;
    Ok(Some(lane))
}
