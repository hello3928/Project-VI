//! Ops that depend on how lanes form a wave: ballots, wave tests, lane
//! reads and writes, the lane index (`v_mbcnt`), DPP, `v_permlane16`,
//! `ds_swizzle` and `ds_bpermute`; and which values are the same in every
//! lane.
//!
//! Lane reads use `WaveReadLaneAt` with the host lane: rows of 16 and
//! groups of 32 lie within a host wave of 32 lanes, so DPP, permlanes and
//! swizzles are exact everywhere. A source lane the host is not running
//! (the console's inactive lanes) reads as out of range, from a ballot of
//! the running lanes. What needs the other half of a split 64-lane wave
//! (a ballot's other dword, a lane read across halves, the first active
//! lane where the other half may hold it, a wave test, the wave's copy of
//! a scalar joined from divergent paths) goes through
//! group-shared memory ([`share`]) where every thread of the group gets
//! there together, or gets there once the lane branches around the op
//! are closed; elsewhere it is refused or, with
//! [`super::Options::approximate_halves`], reads as if the other half were
//! inactive. A `v_readfirstlane_b32` of a waterfall loop reads the lane's
//! own value (the loop then runs once), and one of a value that is the
//! same in every lane is that value.

use super::emit::{Cx, OpOut, op_reg};
use super::text::hex;
use super::valu::{self, V};
use super::{Halves, HostWave, Refusal, bools, spill};
use crate::cfg::BlockId;
use crate::ir::{Op, OpClass, OpRef, RegFile, ValueId};
use crate::isa::{Dpp8, Dpp16, Fields, Instruction, ValuExt};
use crate::structure::{Bool, BranchKind, LaneExit, LaneOpKind};

/// Rounds of the uniformity analysis.
const MAX_UNIFORM_ROUNDS: usize = 64;

/// Fails on a split wave unless the approximation is allowed.
pub(super) fn cross(cx: &Cx<'_>, kind: LaneOpKind) -> Result<(), Refusal> {
    if exchanges(cx) {
        return Err(Refusal::CrossHalf(kind));
    }
    Ok(())
}

/// Whether wave-wide values of a split wave go through group-shared
/// memory ([`share`]): a split wave the translation may not approximate.
pub(super) fn exchanges(cx: &Cx<'_>) -> bool {
    cx.halves == Halves::Split && !cx.p.options.approximate_halves
}

/// Every lane's `value` and whether `active` holds in it, exchanged
/// through group-shared memory between the host waves a console wave
/// runs as (`vi_share`): the name of the `uint2` of the console wave's
/// `active` lanes; `vi_wx[vi_wave_base() + n]` is then lane `n`'s value.
/// It waits for the whole group, so every thread of the group must run
/// it together: in place where they all reach the op together
/// ([`group_reaches`]), else after closing the arms around it up to one
/// they all reach together ([`split_point`]), where the threads outside
/// those arms take part with no lane; else `kind` is refused.
fn share(cx: &mut Cx<'_>, value: &str, active: &str, kind: LaneOpKind) -> Result<String, Refusal> {
    if group_reaches(cx) {
        cx.wave_share = true;
        cx.share_blocks.push(cx.block);
        let m = cx.out.temp();
        cx.out
            .line(&format!("uint2 {m} = vi_share({value}, {active});"))?;
        return Ok(m);
    }
    let from = split_point(cx).ok_or(Refusal::CrossHalf(kind))?;
    cx.wave_share = true;
    cx.share_blocks.push(cx.block);
    cx.split_shares += 1;
    cx.out.line(&format!("vi_sv = {value};"))?;
    cx.out.line(&format!("vi_sg = {active};"))?;
    let arms = cx.out.split(from)?;
    let m = cx.out.temp();
    cx.out
        .line(&format!("uint2 {m} = vi_share(vi_sv, vi_sg);"))?;
    cx.out.line("vi_sg = false;")?;
    cx.out.rejoin(arms)?;
    Ok(m)
}

/// [`share`] for a lane read (`v_readlane_b32`), which reads lanes
/// whatever their EXEC: every lane's `value`, the source register's
/// value `source` (`None` for a constant). Split only where `source` is
/// defined where the arms around the op are closed, so that a lane
/// outside them holds it too, in its own register.
fn share_lanes(cx: &mut Cx<'_>, value: &str, source: Option<ValueId>) -> Result<String, Refusal> {
    let kind = LaneOpKind::ReadLane;
    if group_reaches(cx) {
        return share(cx, value, "true", kind);
    }
    let from = split_point(cx).ok_or(Refusal::CrossHalf(kind))?;
    let at = cx
        .out
        .scopes()
        .get(from)
        .and_then(|s| s.as_ref().map(|a| a.block))
        .ok_or(Refusal::Inconsistent("a split without an arm"))?;
    if source.is_some_and(|v| !defined_by(cx, v, at)) {
        return Err(Refusal::CrossHalf(kind));
    }
    cx.wave_share = true;
    cx.share_blocks.push(cx.block);
    let arms = cx.out.split(from)?;
    let m = cx.out.temp();
    cx.out
        .line(&format!("uint2 {m} = vi_share({value}, true);"))?;
    cx.out.rejoin(arms)?;
    Ok(m)
}

/// The wave's copy of each of `names` on a split wave: every thread takes
/// the copy of the first lane of its console wave with the largest `key`
/// among the lanes here (both halves through [`share`]). Each half finds
/// its own largest key and its first lane with it, and the halves pick
/// between them; then each value is exchanged and read at that lane.
pub(super) fn split_wave_copy(cx: &mut Cx<'_>, key: &str, names: &[String]) -> Result<(), Refusal> {
    let kind = LaneOpKind::ReadLane;
    let (m, f) = (global_temp(cx), global_temp(cx));
    cx.out.line(&format!("{m} = WaveActiveMax({key});"))?;
    cx.out.line(&format!(
        "{f} = WaveActiveMin({key} == {m} ? vi_lane : 64u);"
    ))?;
    // Per half, its largest key and its first lane with it, from the
    // first lane of the half here (none: the half has no lane here).
    let (lanes, m_lo, m_hi) = half_firsts(cx, &m)?;
    let (_, f_lo, f_hi) = half_firsts(cx, &f)?;
    let src = global_temp(cx);
    cx.out.line(&format!(
        "{src} = ({lanes}.y != 0u && ({lanes}.x == 0u || {m_hi} > {m_lo})) ? {f_hi} : {f_lo};"
    ))?;
    for name in names {
        share(cx, name, "true", kind)?;
        cx.out
            .line(&format!("{name} = vi_wx[vi_wave_base() + ({src} & 63u)];"))?;
    }
    Ok(())
}

/// The largest of `value` over the lanes here of a split wave's console
/// wave, both halves (each half's largest, exchanged through [`share`]),
/// in a temporary of the thread's own at file scope.
pub(super) fn split_max(cx: &mut Cx<'_>, value: &str) -> Result<String, Refusal> {
    let m = global_temp(cx);
    cx.out.line(&format!("{m} = WaveActiveMax({value});"))?;
    let (_, lo, hi) = half_firsts(cx, &m)?;
    let out = global_temp(cx);
    cx.out.line(&format!("{out} = max({lo}, {hi});"))?;
    Ok(out)
}

/// A new temporary of the thread's own at file scope (`static`), which
/// stays in scope across the arms an exchange closes and opens again.
fn global_temp(cx: &mut Cx<'_>) -> String {
    let t = cx.out.temp();
    cx.globals.push(format!("static uint {t};"));
    t
}

/// `value` exchanged across a split wave, and its copy in the first lane
/// here of each half (0 where the half has none): the exchange's mask of
/// the lanes here, the low half's copy, the high half's.
fn half_firsts(cx: &mut Cx<'_>, value: &str) -> Result<(String, String, String), Refusal> {
    let lanes = share(cx, value, "true", LaneOpKind::ReadLane)?;
    let (lo, hi) = (global_temp(cx), global_temp(cx));
    cx.out.line(&format!(
        "{lo} = {lanes}.x != 0u ? vi_wx[vi_wave_base() + firstbitlow({lanes}.x)] : 0u;"
    ))?;
    cx.out.line(&format!(
        "{hi} = {lanes}.y != 0u ? vi_wx[vi_wave_base() + 32u + firstbitlow({lanes}.y)] : 0u;"
    ))?;
    Ok((lanes, lo, hi))
}

/// Whether value `v` is defined by the end of block `b` on every path
/// to it: on entry, or in a block that dominates `b`.
pub(super) fn defined_by(cx: &Cx<'_>, v: ValueId, b: BlockId) -> bool {
    match cx.p.ir.value(v).map(|i| i.def) {
        Some(crate::ir::Def::Entry) => true,
        Some(crate::ir::Def::Op(at)) => cx.p.cfg.dominates(at.block, b),
        Some(crate::ir::Def::Phi { block, .. }) => cx.p.cfg.dominates(block, b),
        None => false,
    }
}

/// Whether a thread at the end of block `b` holds what `atom` tests, on
/// every path to it.
pub(super) fn atom_defined(cx: &Cx<'_>, atom: &crate::structure::Atom, b: BlockId) -> bool {
    use crate::structure::Atom;
    match atom {
        Atom::Scc(v)
        | Atom::Zero(v)
        | Atom::UniformLane(v)
        | Atom::Lane(v)
        | Atom::Opaque(v)
        | Atom::Equal { value: v, .. } => defined_by(cx, *v, b),
        Atom::WaveAny(at) => cx.p.cfg.dominates(*at, b),
        _ => false,
    }
}

/// The first of the open blocks an exchange closes so that every thread
/// of the group runs it together: the innermost arm entered from a block
/// they all reach together, with only arms inside it, outside any loop
/// the group's threads leave at different iterations.
fn split_point(cx: &Cx<'_>) -> Option<usize> {
    if !loops_alike(cx) {
        return None;
    }
    let outer: Vec<Option<Bool>> = cx
        .out
        .scopes()
        .iter()
        .map(|s| s.as_ref().map(|a| a.outer))
        .collect();
    for (i, s) in outer.iter().enumerate().rev() {
        if group_alike(cx, (*s)?) {
            return Some(i);
        }
    }
    None
}

/// Whether every loop around the op being lowered runs as many
/// iterations in every thread of the group: lanes leave it together, and
/// its exits are decided alike in every thread.
fn loops_alike(cx: &Cx<'_>) -> bool {
    loops_alike_at(cx, cx.block, &|b| group_alike(cx, b))
}

/// Whether every loop around block `b` runs as many iterations in every
/// thread that `alike` says decides a condition alike: no lane leaves it
/// at another iteration than the rest of its wave, and every condition it
/// is left on is `alike`.
pub(super) fn loops_alike_at(cx: &Cx<'_>, b: BlockId, alike: &dyn Fn(Bool) -> bool) -> bool {
    let st = cx.p.structured;
    st.loops()
        .iter()
        .filter(|l| l.blocks.binary_search(&b).is_ok())
        .all(|l| {
            !l.divergent_exit
                && l.blocks.iter().all(|&x| {
                    let leaves = cx.p.cfg.block(x).is_some_and(|c| {
                        c.succs.iter().any(|s| l.blocks.binary_search(s).is_err())
                    });
                    match st.blocks().get(x.index()).map(|lb| lb.exit) {
                        Some(LaneExit::Branch { when, .. }) if leaves => alike(when),
                        _ => true,
                    }
                })
        })
}

/// The current op's EXEC as a `bool` expression.
fn guard_expr(cx: &mut Cx<'_>) -> Result<String, Refusal> {
    match cx.guard.filter(|&g| g != Bool::TRUE) {
        Some(g) => bools::expr(cx, g),
        None => Ok("true".into()),
    }
}

/// Whether every thread of the group runs the op being lowered together:
/// its block is reached on conditions that are the same in every thread,
/// and every loop around it runs as many iterations in every thread
/// ([`loops_alike`]).
fn group_reaches(cx: &Cx<'_>) -> bool {
    group_reaches_at(cx, cx.block)
}

/// [`group_reaches`] for block `b`.
pub(super) fn group_reaches_at(cx: &Cx<'_>, b: BlockId) -> bool {
    let reach =
        cx.p.structured
            .blocks()
            .get(b.index())
            .map_or(Bool::FALSE, |l| l.reach);
    loops_alike_at(cx, b, &|w| group_alike(cx, w)) && group_alike(cx, reach)
}

/// Whether `b` tests only atoms over values the same in every thread of
/// the group.
pub(super) fn group_alike(cx: &Cx<'_>, b: Bool) -> bool {
    use crate::structure::Atom;
    let same = |v: ValueId| cx.group_uniform.get(v.index()) == Some(&true);
    let one_wave = console_waves(cx) == 1;
    let mut stack = vec![b];
    let mut seen = std::collections::HashSet::new();
    // Each node is visited once; the diagrams hold at most `len` nodes.
    for _ in 0..=cx.bools.len() {
        let Some(n) = stack.pop() else {
            return true;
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
        let ok = match atom {
            Some(Atom::Scc(v) | Atom::Zero(v) | Atom::UniformLane(v)) => same(*v),
            Some(Atom::Equal {
                value,
                uniform: true,
                ..
            }) => same(*value),
            // The exchange decides it for the console wave, which is the
            // group when the group is one wave.
            Some(Atom::WaveAny(_)) => one_wave,
            _ => false,
        };
        if !ok {
            return false;
        }
        stack.push(node.lo);
        stack.push(node.hi);
    }
    false
}

/// The lanes running the current op on the host.
pub(super) fn active(cx: &mut Cx<'_>) -> Result<Bool, Refusal> {
    let reach = cx.reach();
    match cx.guard {
        Some(g) => cx
            .bools
            .and(reach, g)
            .map_err(|_| Refusal::Flow("a lane condition too large")),
        _ => Ok(reach),
    }
}

/// Fails unless every lane with `bits` set is running here.
fn all_running(cx: &mut Cx<'_>, bits: Bool, what: &'static str) -> Result<(), Refusal> {
    let too = |_| Refusal::Flow("a lane condition too large");
    let a = active(cx)?;
    // A wave running here meets the uniform conditions of getting here.
    let here = cx.bools.exists_lane(a).map_err(too)?;
    let within = cx.bools.and(bits, here).map_err(too)?;
    let ok = cx.bools.implies(within, a).map_err(too)?;
    if ok {
        Ok(())
    } else {
        Err(Refusal::Form {
            op: cx.cur_name(),
            what,
        })
    }
}

/// Whether some lane of the wave has `bits` (a wave test as data).
/// Where some lane with `bits` set is not running, the test is of the
/// ballot of `mask` (the mask `bits` is) taken earlier
/// ([`super::outside`]).
pub(super) fn wave_any(
    cx: &mut Cx<'_>,
    mask: ValueId,
    bits: Bool,
    kind: LaneOpKind,
) -> Result<String, Refusal> {
    let t = cx.out.temp();
    if let Err(refused) = all_running(cx, bits, "a wave test of lanes not running") {
        let b = super::outside::read(cx, mask, refused)?;
        cx.out.line(&format!("bool {t} = ({b}.x | {b}.y) != 0u;"))?;
        return Ok(t);
    }
    let e = bools::expr(cx, bits)?;
    if exchanges(cx) {
        let m = share(cx, "0u", &e, kind)?;
        cx.out.line(&format!("bool {t} = ({m}.x | {m}.y) != 0u;"))?;
        return Ok(t);
    }
    cx.out
        .line(&format!("bool {t} = WaveActiveAnyTrue({e});"))?;
    Ok(t)
}

/// Whether some lane of the current lane's quad (lanes `4k` to `4k + 3`)
/// has `bits`, as `s_wqm` makes it: from a ballot of the host wave, which
/// holds every quad of a split wave whole. Exact where every lane of the
/// wave reaches the op whenever one does (the console's op turns on
/// lanes of the quad that are elsewhere on the host otherwise), and where
/// every lane with `bits` set runs it.
pub(super) fn quad_any(cx: &mut Cx<'_>, bits: Bool) -> Result<String, Refusal> {
    let too = |_| Refusal::Flow("a lane condition too large");
    let reach = cx.reach();
    let anywhere = cx.bools.exists_lane(reach).map_err(too)?;
    if !cx.bools.implies(anywhere, reach).map_err(too)? {
        return Err(Refusal::Form {
            op: cx.cur_name(),
            what: "where lanes of the wave are elsewhere",
        });
    }
    all_running(cx, bits, "of lanes not running")?;
    let e = bools::expr(cx, bits)?;
    Ok(format!("vi_quad_any({e})"))
}

/// Whether some lane of the wave has `mask` set, for a wave-wide branch
/// at the end of the current block: a wave intrinsic, or on a split wave
/// the exchange (each half alone would decide for itself).
pub(super) fn branch_any(cx: &mut Cx<'_>, mask: &str) -> Result<String, Refusal> {
    if exchanges(cx) {
        let m = share(cx, "0u", mask, LaneOpKind::WaveTest)?;
        return Ok(format!("({m}.x | {m}.y) != 0u"));
    }
    Ok(format!("WaveActiveAnyTrue({mask})"))
}

/// Dword `dword` of a derived mask, as data: a ballot; where some lane
/// with its bit set is not running, the ballot taken earlier
/// ([`super::outside`]).
pub(super) fn ballot(cx: &mut Cx<'_>, v: ValueId) -> Result<String, Refusal> {
    let (lo, hi, bits) = *cx
        .masks
        .get(&v)
        .ok_or(Refusal::Inconsistent("a ballot of data"))?;
    let high = v == hi && v != lo;
    let (x, y) = match all_running(cx, bits, "a ballot of lanes not running") {
        Ok(()) => ballot_pair(cx, bits)?,
        Err(refused) => {
            let b = super::outside::read(cx, v, refused)?;
            (format!("{b}.x"), format!("{b}.y"))
        }
    };
    Ok(if high { y } else { x })
}

/// Both dwords of the ballot of `bits` over the lanes running here, as
/// the console wave holds them: through the exchange on a split wave.
pub(super) fn ballot_pair(cx: &mut Cx<'_>, bits: Bool) -> Result<(String, String), Refusal> {
    let e = bools::expr(cx, bits)?;
    if exchanges(cx) {
        let m = share(cx, "0u", &e, LaneOpKind::Ballot)?;
        return Ok((format!("{m}.x"), format!("{m}.y")));
    }
    let b = cx.out.temp();
    cx.out
        .line(&format!("uint4 {b} = WaveActiveBallot({e});"))?;
    Ok(match cx.halves {
        Halves::Whole => (format!("{b}.x"), format!("{b}.y")),
        Halves::Single => (format!("{b}.x"), "0u".into()),
        Halves::Split => {
            cross(cx, LaneOpKind::Ballot)?;
            (
                format!("(vi_half() == 0u ? {b}.x : 0u)"),
                format!("(vi_half() == 1u ? {b}.x : 0u)"),
            )
        }
    })
}

/// Lanes per host wave the program addresses: 32 unless it runs whole on
/// a 64-lane host.
fn host_lanes(cx: &Cx<'_>) -> u32 {
    if cx.halves == Halves::Whole && cx.wave64 && cx.p.options.host_wave == HostWave::Lanes64 {
        64
    } else {
        32
    }
}

/// `own` read from host lane `src` where `valid` and the lane runs, else
/// `fallback`; and the name of that condition. Wave operations sit in
/// statements of their own: HLSL 2021 does not evaluate the right side of
/// `&&` and `?:` in every lane.
fn read_lane(
    cx: &mut Cx<'_>,
    own: &str,
    src: &str,
    valid: &str,
    fallback: &str,
    out: &mut OpOut,
) -> (String, String) {
    let running = cx.out.temp();
    let t = cx.out.temp();
    let ok = cx.out.temp();
    let r = cx.out.temp();
    out.pure
        .push(format!("uint4 {running} = WaveActiveBallot(true);"));
    out.pure.push(format!("uint {t} = {src};"));
    out.pure
        .push(format!("uint {r} = WaveReadLaneAt({own}, {t});"));
    out.pure
        .push(format!("bool {ok} = ({valid}) && vi_in({running}, {t});"));
    (format!("({ok} ? {r} : {fallback})"), ok)
}

/// Source 0 of a DPP op, read from the lane its control selects; lanes
/// whose source is out of range keep their destination unless
/// `bound_ctrl` reads 0.
pub(super) fn dpp_source(
    cx: &mut Cx<'_>,
    x: &V<'_>,
    own: &str,
    out: &mut OpOut,
) -> Result<String, Refusal> {
    match x.fields.ext {
        Some(ValuExt::Dpp16(d)) => dpp16(cx, x, d, own, out),
        Some(ValuExt::Dpp8(d)) => Ok(dpp8(cx, d, own, out)),
        _ => Ok(own.to_owned()),
    }
}

#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
/// The host lane a DPP16 control reads for lane `l`, and when it is in
/// range; `None` for controls GFX10 does not have.
fn dpp16_lane(c: u32, l: &str) -> Option<(String, String)> {
    Some(match c {
        0x000..=0x0FF => (
            format!("(({l} & ~3u) | (({} >> (2u * ({l} & 3u))) & 3u))", hex(c)),
            "true".to_owned(),
        ),
        0x101..=0x10F => {
            let n = c & 15;
            (
                format!("({l} + {n}u)"),
                format!("(({l} & 15u) + {n}u < 16u)"),
            )
        }
        0x111..=0x11F => {
            let n = c & 15;
            (format!("({l} - {n}u)"), format!("(({l} & 15u) >= {n}u)"))
        }
        0x121..=0x12F => {
            let n = c & 15;
            (
                format!("(({l} & ~15u) | ((({l} & 15u) + 16u - {n}u) & 15u))"),
                "true".into(),
            )
        }
        0x140 => (
            format!("(({l} & ~15u) | (15u - ({l} & 15u)))"),
            "true".into(),
        ),
        0x141 => (format!("(({l} & ~7u) | (7u - ({l} & 7u)))"), "true".into()),
        0x150..=0x15F => (format!("(({l} & ~15u) | {}u)", c & 15), "true".into()),
        0x160..=0x16F => (format!("({l} ^ {}u)", c & 15), "true".into()),
        _ => return None,
    })
}

fn dpp16(
    cx: &mut Cx<'_>,
    x: &V<'_>,
    d: Dpp16,
    own: &str,
    out: &mut OpOut,
) -> Result<String, Refusal> {
    let l = "vi_hlane()";
    let (src, valid) = dpp16_lane(u32::from(d.ctrl), l).ok_or(Refusal::Form {
        op: x.name,
        what: "a DPP control",
    })?;
    let control = u32::from(d.ctrl);
    let mut enable = Vec::new();
    let value = if super::quads::permutes(control) && super::quads::whole(cx, x)? {
        // Every lane of the quad runs the read: none is out of range.
        super::quads::read(cx, own, control, out)
    } else {
        let fallback = if d.bound_ctrl { "0u" } else { own };
        let (value, ok) = read_lane(cx, own, &src, &valid, fallback, out);
        if !d.bound_ctrl {
            enable.push(ok);
        }
        value
    };
    if d.row_mask != 0xF {
        enable.push(format!(
            "((({} >> (({l} >> 4) & 3u)) & 1u) != 0u)",
            d.row_mask
        ));
    }
    if d.bank_mask != 0xF {
        enable.push(format!(
            "((({} >> (({l} >> 2) & 3u)) & 1u) != 0u)",
            d.bank_mask
        ));
    }
    if !enable.is_empty() {
        out.enable = Some(enable.join(" && "));
    }
    Ok(value)
}

fn dpp8(cx: &mut Cx<'_>, d: Dpp8, own: &str, out: &mut OpOut) -> String {
    let l = "vi_hlane()";
    let src = format!(
        "(({l} & ~7u) | (({} >> (3u * ({l} & 7u))) & 7u))",
        hex(d.sel)
    );
    read_lane(cx, own, &src, "true", "0u", out).0
}

/// The lane ops of the vector ALU; `None` for other ops.
pub(super) fn valu(cx: &mut Cx<'_>, x: &V<'_>) -> Result<Option<OpOut>, Refusal> {
    Ok(Some(match x.name {
        "v_readfirstlane_b32" => read_first(cx, x)?,
        "v_readlane_b32" => read_lane_op(cx, x)?,
        "v_writelane_b32" => write_lane(cx, x)?,
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => mbcnt(cx, x)?,
        "v_permlane16_b32" | "v_permlanex16_b32" => permlane(cx, x)?,
        _ => return Ok(None),
    }))
}

fn src_value(cx: &Cx<'_>, x: &V<'_>, k: usize) -> Result<ValueId, Refusal> {
    let o = x
        .fields
        .src
        .get(k)
        .copied()
        .flatten()
        .ok_or(Refusal::Inconsistent("a lane op source"))?;
    let reg = op_reg(o, 0).ok_or(Refusal::Form {
        op: x.name,
        what: "a constant source",
    })?;
    cx.p.ir
        .read(x.op, reg)
        .ok_or(Refusal::Inconsistent("a lane op read"))
}

fn sgpr_dst(cx: &Cx<'_>, x: &V<'_>) -> Result<Option<ValueId>, Refusal> {
    valu::dst_value(cx, x, 0)
}

fn read_first(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut {
        unguarded: true,
        ..OpOut::default()
    };
    let Some(dst) = sgpr_dst(cx, x)? else {
        return Ok(out);
    };
    let o = x.fields.src[0].ok_or(Refusal::Inconsistent("v_readfirstlane source"))?;
    let s = cx.operand(x.op, o, 0)?;
    let uniform = op_reg(o, 0).is_none()
        || src_value(cx, x, 0).is_ok_and(|v| cx.uniform.get(v.index()) == Some(&true));
    if cx.waterfall_reads.contains(&x.at) || uniform {
        out.def(dst, s);
        return Ok(out);
    }
    if exchanges(cx) {
        let exec = guard_expr(cx)?;
        let lanes = share(cx, &s, &exec, LaneOpKind::ReadFirstLane)?;
        out.def(dst, format!("vi_wx[vi_wave_base() + vi_first64({lanes})]"));
        return Ok(out);
    }
    let e = match cx.guard.filter(|&g| g != Bool::TRUE) {
        None => format!("WaveReadLaneFirst({s})"),
        Some(g) => {
            let g = bools::expr(cx, g)?;
            format!("WaveReadLaneAt({s}, vi_first_lane(WaveActiveBallot({g})))")
        }
    };
    out.def(dst, e);
    Ok(out)
}

/// `v_readlane_b32`: a read at a constant lane of a register lane writes
/// made takes the scalar the latest write to that lane kept
/// ([`super::spill`]); any other reads the lane from its thread.
fn read_lane_op(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut {
        unguarded: true,
        ..OpOut::default()
    };
    let Some(dst) = sgpr_dst(cx, x)? else {
        return Ok(out);
    };
    let o = x.fields.src[0].ok_or(Refusal::Inconsistent("v_readlane source"))?;
    let lane_o = x.fields.src[1].ok_or(Refusal::Inconsistent("v_readlane lane"))?;
    let mut source = match op_reg(o, 0) {
        Some(_) => Some(src_value(cx, x, 0)?),
        None => None,
    };
    if let (Some(v), Some(k)) = (source, spill::constant_lane(cx, x.op, lane_o)) {
        match spill::resolve(cx, v, k, cx.block)? {
            spill::Resolved::Kept(name) => {
                out.def(dst, name);
                return Ok(out);
            }
            spill::Resolved::Before(b) => source = Some(b),
            spill::Resolved::Unseen => {}
        }
    }
    let s = match source {
        Some(v) => cx.val(v)?,
        None => cx.operand(x.op, o, 0)?,
    };
    let lane = cx.operand(x.op, lane_o, 0)?;
    if exchanges(cx) {
        let _ = share_lanes(cx, &s, source)?;
        out.def(dst, format!("vi_wx[vi_wave_base() + ({lane} & 63u)]"));
        return Ok(out);
    }
    let mask = host_lanes(cx) - 1;
    out.def(dst, format!("WaveReadLaneAt({s}, {lane} & {mask}u)"));
    Ok(out)
}

/// `v_writelane_b32`: the lane's thread takes the write where it runs;
/// the scalar is kept per thread for lane reads at a constant lane, and a
/// write whose lane may not run is refused unless only such reads see it
/// ([`super::spill`]).
fn write_lane(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut {
        unguarded: true,
        ..OpOut::default()
    };
    let Some(dst) = valu::dst_value(cx, x, 0)? else {
        return Ok(out);
    };
    let s = cx.operand(
        x.op,
        x.fields.src[0].ok_or(Refusal::Inconsistent("v_writelane value"))?,
        0,
    )?;
    let lane_o = x.fields.src[1].ok_or(Refusal::Inconsistent("v_writelane lane"))?;
    let k = spill::constant_lane(cx, x.op, lane_o);
    spill::check_write(cx, dst, k)?;
    let lane = cx.operand(x.op, lane_o, 0)?;
    if k.is_some() {
        spill::declare(cx, x.at);
        out.pure.push(format!("{} = {s};", spill::kept(x.at)));
    }
    let old = valu::merge_half(cx, x.op, dst, "0u", false)
        .map(|_| ())
        .and_then(|()| old_of(cx, x.op, dst))?;
    let mask = if cx.wave64 { 63 } else { 31 };
    out.def(
        dst,
        format!("(vi_lane == ({lane} & {mask}u) ? {s} : {old})"),
    );
    Ok(out)
}

fn old_of(cx: &mut Cx<'_>, op: &Op, v: ValueId) -> Result<String, Refusal> {
    let reg = cx.reg(v)?;
    let old =
        cx.p.ir
            .keeps(op)
            .iter()
            .find(|u| u.reg == reg)
            .map(|u| u.value)
            .or_else(|| cx.p.ir.read(op, reg));
    old.map_or(Ok("0u".into()), |o| cx.val(o))
}

fn mbcnt(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let mask = cx.operand(
        x.op,
        x.fields.src[0].ok_or(Refusal::Inconsistent("v_mbcnt mask"))?,
        0,
    )?;
    let add = valu::source(cx, x, 1, super::valu_ops::Ty::U32, &mut out)?;
    let below = if x.name.contains("_lo_") {
        "(vi_lane < 32u ? (1u << vi_lane) - 1u : 0xFFFFFFFFu)"
    } else {
        "(vi_lane < 32u ? 0u : (1u << (vi_lane - 32u)) - 1u)"
    };
    valu::write(
        cx,
        x,
        super::valu_ops::Ty::U32,
        &format!("countbits({mask} & {below}) + {add}"),
        &mut out,
    )?;
    Ok(out)
}

fn permlane(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let own = cx.operand(
        x.op,
        x.fields.src[0].ok_or(Refusal::Inconsistent("v_permlane source"))?,
        0,
    )?;
    let s1 = cx.operand(
        x.op,
        x.fields.src[1].ok_or(Refusal::Inconsistent("v_permlane select"))?,
        0,
    )?;
    let s2 = cx.operand(
        x.op,
        x.fields.src[2].ok_or(Refusal::Inconsistent("v_permlane select"))?,
        0,
    )?;
    let l = "vi_hlane()";
    let sel = format!(
        "((({l} & 15u) < 8u ? {s1} >> (4u * ({l} & 7u)) : {s2} >> (4u * ({l} & 7u))) & 15u)"
    );
    let row = if x.name == "v_permlanex16_b32" {
        format!("(({l} & ~15u) ^ 16u)")
    } else {
        format!("({l} & ~15u)")
    };
    let bound = x.fields.mods.opsel & 2 != 0;
    let old = match valu::dst_value(cx, x, 0)? {
        Some(d) => old_of(cx, x.op, d)?,
        None => "0u".into(),
    };
    let fallback = if bound { "0u".to_owned() } else { old };
    let (value, _) = read_lane(
        cx,
        &own,
        &format!("({row} | {sel})"),
        "true",
        &fallback,
        &mut out,
    );
    valu::write(cx, x, super::valu_ops::Ty::U32, &value, &mut out)?;
    Ok(out)
}

/// `ds_swizzle_b32` and `ds_bpermute_b32`.
pub(super) fn ds_lanes(
    cx: &mut Cx<'_>,
    _at: OpRef,
    op: &Op,
    inst: &Instruction,
) -> Result<OpOut, Refusal> {
    let Fields::Ds(d) = inst.fields else {
        return Err(Refusal::Inconsistent("a DS op without DS fields"));
    };
    let mut out = OpOut::default();
    let dst = d
        .dst
        .and_then(|o| op_reg(o, 0))
        .and_then(|r| cx.p.ir.write(op, r));
    let Some(dst) = dst else {
        return Ok(out);
    };
    let l = "vi_hlane()";
    let (own, src) = match inst.name() {
        "ds_swizzle_b32" => {
            let own = cx.operand(
                op,
                d.addr.ok_or(Refusal::Inconsistent("ds_swizzle source"))?,
                0,
            )?;
            let offset = u32::from(d.offset0) | u32::from(d.offset1) << 8;
            (own, swizzle_lane(l, offset)?)
        }
        "ds_bpermute_b32" => {
            let addr = cx.operand(
                op,
                d.addr.ok_or(Refusal::Inconsistent("ds_bpermute address"))?,
                0,
            )?;
            let own = cx.operand(
                op,
                d.data[0].ok_or(Refusal::Inconsistent("ds_bpermute data"))?,
                0,
            )?;
            if exchanges(cx) {
                // A source lane outside EXEC reads 0, as on the host path.
                let exec = guard_expr(cx)?;
                let lanes = share(cx, &own, &exec, LaneOpKind::Permute)?;
                let offset = u32::from(d.offset0) | u32::from(d.offset1) << 8;
                let from = cx.out.temp();
                cx.out
                    .line(&format!("uint {from} = (({addr} + {offset}u) >> 2) & 63u;"))?;
                out.def(
                    dst,
                    format!("(vi_bit2({lanes}, {from}) ? vi_wx[vi_wave_base() + {from}] : 0u)"),
                );
                return Ok(out);
            }
            let mask = host_lanes(cx) - 1;
            (
                own,
                format!(
                    "((({addr} + {}u) >> 2) & {mask}u)",
                    u32::from(d.offset0) | u32::from(d.offset1) << 8
                ),
            )
        }
        name => return Err(Refusal::Opcode(name)),
    };
    let (value, _) = read_lane(cx, &own, &src, "true", "0u", &mut out);
    out.def(dst, value);
    Ok(out)
}

fn swizzle_lane(l: &str, offset: u32) -> Result<String, Refusal> {
    if offset >= 0xE000 {
        return Err(Refusal::Form {
            op: "ds_swizzle_b32",
            what: "an FFT or rotate mode",
        });
    }
    if offset & 0x8000 != 0 {
        return Ok(format!(
            "(({l} & ~3u) | (({} >> (2u * ({l} & 3u))) & 3u))",
            hex(offset & 0xFF)
        ));
    }
    let (and, or, xor) = (offset & 0x1F, offset >> 5 & 0x1F, offset >> 10 & 0x1F);
    Ok(format!(
        "(({l} & ~31u) | ((({l} & {and}u) | {or}u) ^ {xor}u))"
    ))
}

/// Which values are the same in every lane, optimistically, refined to a
/// fixed point; and which are the same in every thread of a group of
/// several console waves, however the host lays them out in its waves.
pub(super) fn find_uniform(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    cx.uniform = uniform_values(cx, Same::Wave)?;
    cx.group_uniform = if console_waves(cx) > 1 {
        uniform_values(cx, Same::Group)?
    } else {
        cx.uniform.clone()
    };
    Ok(())
}

/// Over which threads [`uniform_values`] finds values the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Same {
    /// The lanes of a wave: the scalars of a wave are, whatever its lanes
    /// hold.
    Wave,
    /// Every thread of the group: a scalar is only where its sources are
    /// (two waves read their own lanes, and their own wave index).
    Group,
}

/// Console waves in the group of a compute or mesh program.
pub(super) fn console_waves(cx: &Cx<'_>) -> u32 {
    let threads: u32 = match &cx.p.native.io {
        crate::container::StageIo::Cs(c) => c.threads.iter().product(),
        crate::container::StageIo::Ms(m) => m.threads,
        _ => 1,
    };
    let lanes = if cx.wave64 { 64 } else { 32 };
    threads.div_ceil(lanes).max(1)
}

fn uniform_values(cx: &Cx<'_>, same: Same) -> Result<Vec<bool>, Refusal> {
    let ir = cx.p.ir;
    let mut uniform = vec![true; ir.values().len()];
    let mesh = cx.stage == super::Stage::Mesh;
    for u in ir.inputs() {
        // A mesh program's v5 is the group id times the group size; its s3
        // holds the wave's index in the group.
        let group_base = mesh && u.reg == crate::ir::Reg::vgpr(5);
        let wave_index = mesh && same == Same::Group && Some(u.reg) == crate::ir::Reg::sgpr(3);
        if (u.reg.file() == RegFile::Vector && !group_base) || wave_index {
            set(&mut uniform, u.value, false);
        }
    }
    for _ in 0..MAX_UNIFORM_ROUNDS {
        let mut changed = false;
        for &b in cx.p.cfg.reverse_post_order() {
            changed |= uniform_block(cx, b, same, &mut uniform)?;
        }
        if !changed {
            return Ok(uniform);
        }
    }
    Err(Refusal::Inconsistent("uniformity did not settle"))
}

fn set(u: &mut [bool], v: ValueId, to: bool) -> bool {
    match u.get_mut(v.index()) {
        Some(slot) if *slot && !to => {
            *slot = false;
            true
        }
        _ => false,
    }
}

fn divergent_join(cx: &Cx<'_>, b: BlockId) -> bool {
    let Some(block) = cx.p.ir.block(b) else {
        return true;
    };
    block.preds.iter().any(|p| {
        matches!(
            cx.p.structured.blocks().get(p.index()).map(|l| l.exit),
            Some(LaneExit::Branch {
                kind: BranchKind::Lane,
                ..
            })
        )
    })
}

fn uniform_block(
    cx: &Cx<'_>,
    b: BlockId,
    same: Same,
    uniform: &mut [bool],
) -> Result<bool, Refusal> {
    let ir = cx.p.ir;
    let block = ir.block(b).ok_or(Refusal::Inconsistent("a block"))?;
    let mut changed = false;
    let join = divergent_join(cx, b);
    for phi in &block.phis {
        let args_uniform = ir
            .args(phi)
            .iter()
            .all(|a| uniform.get(a.value.index()) == Some(&true));
        if join || !args_uniform {
            changed |= set(uniform, phi.value, false);
        }
    }
    let lanes =
        cx.p.structured
            .blocks()
            .get(b.index())
            .map(|l| l.guards.clone())
            .unwrap_or_default();
    for (i, op) in block.ops.iter().enumerate() {
        let at = OpRef {
            block: b,
            op: u32::try_from(i).unwrap_or(u32::MAX),
        };
        if !op_uniform(cx, (at, op), lanes.get(i).copied().flatten(), same, uniform) {
            for w in ir.writes(op) {
                let scalar_result = w.reg.file() != RegFile::Vector && op.class == OpClass::Vector;
                let keep = same == Same::Wave && scalar_result && !cx.waterfall_reads.contains(&at);
                if !keep {
                    changed |= set(uniform, w.value, false);
                }
            }
        }
    }
    Ok(changed)
}

/// Whether `op` computes the same in every lane, given which values do.
/// A lane mask it reads is: a scalar op sees the wave's mask, a vector op
/// its own lane's bit, which is the same in every lane only where the
/// mask's condition is.
fn op_uniform(
    cx: &Cx<'_>,
    (at, op): (OpRef, &Op),
    guard: Option<Bool>,
    same: Same,
    uniform: &[bool],
) -> bool {
    let ir = cx.p.ir;
    if cx.waterfall_reads.contains(&at) {
        return false;
    }
    let lane_dependent = cx.lane_ops.get(&at).is_some_and(|k| {
        k.iter().any(|k| {
            matches!(
                k,
                LaneOpKind::LaneIndex
                    | LaneOpKind::Permute
                    | LaneOpKind::Dpp
                    | LaneOpKind::WriteLane
            )
        })
    });
    if lane_dependent || matches!(op.class, OpClass::Interp) {
        return false;
    }
    // Over the group, a lane condition is only known alike where it is
    // constant: each wave has its own lanes.
    let alike = |b: Bool| match same {
        Same::Wave => cx.bools.is_uniform(b),
        Same::Group => b == Bool::TRUE || b == Bool::FALSE,
    };
    if let Some(g) = guard
        && !alike(g)
    {
        return false;
    }
    let mask_ok = |v: ValueId| {
        cx.masks
            .get(&v)
            .is_some_and(|m| (same == Same::Wave && op.class != OpClass::Vector) || alike(m.2))
    };
    ir.reads(op)
        .iter()
        .filter(|u| !u.reg.is_exec())
        .all(|u| mask_ok(u.value) || uniform.get(u.value.index()) == Some(&true))
}
