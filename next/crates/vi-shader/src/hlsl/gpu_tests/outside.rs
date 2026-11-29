//! Ballots, counts, first lanes, lane writes and wave tests of a mask
//! with lanes that do not run where it is read (the lanes outside the
//! lane branch the read is in), on the GPU against the console's model:
//! the ballot is taken where the branch is entered ([`super::super::outside`]),
//! on 32-lane waves and on 64-lane waves split over two host waves.

use super::{Model, check, f, ints};
use crate::asm::{self, Asm, EXEC, VCC, int, op};
use crate::hlsl::tests::{compile, compute, lanes_program, ok};
use crate::hlsl::{Options, Refusal, Signatures, translate};
use crate::isa::WaveSize;

const S_ANDN2_B32: u32 = 0x14;
const S_CSELECT_B32: u32 = 0x0a;
const S_BCNT1_I32_B32: u32 = 0x0f;
const S_BCNT1_I32_B64: u32 = 0x10;
const S_FF1_I32_B32: u32 = 0x13;
const S_FF1_I32_B64: u32 = 0x14;
const V_WRITELANE_B32: u32 = 0x361;
const V_CMP_NE_U32: u32 = 0xc5;

/// Lane `i`'s a: 0.0 on every third lane from 0, else 1.0.
pub(super) fn a_of(i: usize) -> u32 {
    if i.is_multiple_of(3) {
        0
    } else {
        1.0f32.to_bits()
    }
}

/// The inputs: [`a_of`], and integers for b and c.
pub(super) fn inputs() -> [Vec<u32>; 3] {
    [(0..64).map(a_of).collect(), ints(201), ints(202)]
}

/// The lanes of `first..first + n` outside the branch (`0.5 < a` does
/// not hold).
fn outside(first: usize, n: usize) -> u64 {
    (0..n)
        .filter(|&k| f(a_of(first + k)) <= 0.5)
        .map(|k| 1u64 << k)
        .sum()
}

/// The low dword of `m`.
pub(super) fn low(m: u64) -> u32 {
    u32::try_from(m & 0xFFFF_FFFF).unwrap_or(0)
}

/// `body` in the lanes where `0.5 < a`, EXEC saved in s6 (s[6:7] on a
/// 64-lane wave), after s8 (s[8:9]) is the saved EXEC without the
/// branch's lanes: the lanes outside it, none of which runs there.
fn outside_body(wave64: bool, read: &[u32]) -> Vec<u32> {
    let (saveexec, andn2, or) = if wave64 {
        (op::S_AND_SAVEEXEC_B64, op::S_ANDN2_B64, op::S_OR_B64)
    } else {
        (op::S_AND_SAVEEXEC_B32, S_ANDN2_B32, op::S_OR_B32)
    };
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, 240, 2))
        .w(asm::sop1(saveexec, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop2(andn2, 8, 6, EXEC))
        .i(read)
        .label("end")
        .w(asm::sop2(or, EXEC, EXEC, 6));
    a.words()
}

/// v5 = s10.
fn from_s10(first: u32) -> Vec<u32> {
    vec![first, asm::vop1(op::V_MOV_B32, 5, 10)]
}

/// `s<sgpr>` written to lane `lane` of v4 (`v_writelane_b32`) and read
/// back from it into v5 (`v_readlane_b32`).
fn written_and_read(sgpr: u32, lane: i32) -> Vec<u32> {
    let mut words = asm::vop3(V_WRITELANE_B32, 4, [sgpr, int(lane), 0]).to_vec();
    words.extend(asm::vop3(op::V_READLANE_B32, 10, [asm::v(4), int(lane), 0]));
    words.push(asm::vop1(op::V_MOV_B32, 5, 10));
    words
}

/// The lanes of lane `i`'s console wave of `n` lanes outside the branch.
pub(super) fn wave_outside(i: usize, n: usize) -> u64 {
    outside(i / n * n, n)
}

/// Lane `i` in the branch takes `want`; the others keep c.
pub(super) fn inside(i: usize, c: u32, want: u32) -> u32 {
    if f(a_of(i)) > 0.5 { want } else { c }
}

#[test]
fn reads_of_lanes_outside_the_branch_match_the_console_on_a_32_lane_wave_on_the_gpu() {
    let cases: [(&str, Vec<u32>, Model); 5] = [
        (
            "the mask as data",
            vec![asm::vop1(op::V_MOV_B32, 5, 8)],
            |_, _, c, i| Some(inside(i, c, low(wave_outside(i, 32)))),
        ),
        (
            "its count",
            from_s10(asm::sop1(S_BCNT1_I32_B32, 10, 8)),
            |_, _, c, i| Some(inside(i, c, wave_outside(i, 32).count_ones())),
        ),
        (
            "its first lane",
            from_s10(asm::sop1(S_FF1_I32_B32, 10, 8)),
            |_, _, c, i| Some(inside(i, c, wave_outside(i, 32).trailing_zeros())),
        ),
        (
            "a wave test of it",
            from_s10(asm::sop2(S_CSELECT_B32, 10, int(1), int(2))),
            |_, _, c, i| Some(inside(i, c, 1)),
        ),
        (
            "written to lane 2 and read back",
            written_and_read(8, 2),
            |_, _, c, i| Some(inside(i, c, low(wave_outside(i, 32)))),
        ),
    ];
    for (name, read, model) in cases {
        let body = outside_body(false, &read);
        let p = compute(lanes_program(&body), WaveSize::Wave32, 64, 0);
        let t = ok(&p, Options::default());
        assert!(t.source.contains("vb0 = "), "{name}: {}", t.source);
        check(
            &format!("lanes outside the branch, wave32, {name}"),
            &body,
            WaveSize::Wave32,
            &inputs(),
            model,
            Options::default(),
        );
    }
}

#[test]
fn reads_of_lanes_outside_the_branch_match_the_console_on_a_split_64_lane_wave_on_the_gpu() {
    let cases: [(&str, Vec<u32>, Model); 6] = [
        (
            "the mask's low dword",
            vec![asm::vop1(op::V_MOV_B32, 5, 8)],
            |_, _, c, i| Some(inside(i, c, low(outside(0, 64)))),
        ),
        (
            "the mask's high dword",
            vec![asm::vop1(op::V_MOV_B32, 5, 9)],
            |_, _, c, i| Some(inside(i, c, low(outside(0, 64) >> 32))),
        ),
        (
            "its count",
            from_s10(asm::sop1(S_BCNT1_I32_B64, 10, 8)),
            |_, _, c, i| Some(inside(i, c, outside(0, 64).count_ones())),
        ),
        (
            "its first lane",
            from_s10(asm::sop1(S_FF1_I32_B64, 10, 8)),
            |_, _, c, i| Some(inside(i, c, outside(0, 64).trailing_zeros())),
        ),
        (
            "a wave test of it",
            from_s10(asm::sop2(S_CSELECT_B32, 10, int(1), int(2))),
            |_, _, c, i| Some(inside(i, c, 1)),
        ),
        (
            "its high dword written to lane 33 and read back",
            written_and_read(9, 33),
            |_, _, c, i| Some(inside(i, c, low(outside(0, 64) >> 32))),
        ),
    ];
    for (name, read, model) in cases {
        let body = outside_body(true, &read);
        let p = compute(lanes_program(&body), WaveSize::Wave64, 64, 0);
        let t = ok(&p, Options::default());
        assert!(t.source.contains("vi_share("), "{name}: {}", t.source);
        check(
            &format!("lanes outside the branch, split wave64, {name}"),
            &body,
            WaveSize::Wave64,
            &inputs(),
            model,
            Options::default(),
        );
    }
}

/// `while (v2 != 0) { ...; v2 >>= 1; }` with EXEC narrowed per lane, the
/// loop's EXEC saved in s12, and [`outside_body`] reading s8 into v5 in
/// it.
fn in_a_divergent_loop(wave64: bool) -> Vec<u32> {
    const S_AND_B32: u32 = 0x0e;
    let (mov, and) = if wave64 {
        (op::S_MOV_B64, op::S_AND_B64)
    } else {
        (op::S_MOV_B32, S_AND_B32)
    };
    let mut a = Asm::new();
    a.w(asm::sop1(mov, 12, EXEC))
        .label("loop")
        .w(asm::vopc(V_CMP_NE_U32, int(0), 3))
        .w(asm::sop2(and, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECZ, "done")
        .i(&outside_body(wave64, &[asm::vop1(op::V_MOV_B32, 5, 8)]))
        .w(asm::vop2(0x16, 3, int(1), 3))
        .branch(op::S_BRANCH, "loop")
        .label("done")
        .w(asm::sop1(mov, EXEC, 12));
    a.words()
}

#[test]
fn a_ballot_of_lanes_outside_the_branch_in_a_divergent_loop_of_a_split_wave_is_refused() {
    // The ballot would be taken in the loop, which the group's threads
    // run a different number of times: no exchange can be taken there.
    let body = in_a_divergent_loop(true);
    let p = compute(lanes_program(&body), WaveSize::Wave64, 64, 0);
    let r = translate(&p, Signatures::default(), &Options::default());
    assert!(
        matches!(
            r,
            Err(Refusal::Form {
                what: "a ballot of lanes not running",
                ..
            })
        ),
        "{:?}",
        r.map(|t| t.source)
    );
    // On a 32-lane wave the ballot is taken in the loop, in the lanes still
    // in it, and validates.
    let body = in_a_divergent_loop(false);
    let p = compute(lanes_program(&body), WaveSize::Wave32, 64, 0);
    let t = ok(&p, Options::default());
    assert!(t.source.contains("vb0 = "), "{}", t.source);
    compile(&t);
}

/// The lanes of lane `i`'s wave of 32 outside the branch in the loop's
/// iteration `k` (from 0): those still in the loop (`b >> k != 0`) where
/// `0.5 < a` does not hold.
fn outside_at(i: usize, k: u32) -> u32 {
    let first = i / 32 * 32;
    let b = ints(201);
    (0..32)
        .filter(|&j| b[first + j].checked_shr(k).unwrap_or(0) != 0 && f(a_of(first + j)) <= 0.5)
        .map(|j| 1u32 << j)
        .sum()
}

#[test]
fn a_ballot_of_lanes_outside_the_branch_in_a_divergent_loop_matches_the_console_on_the_gpu() {
    // v5 is the mask of the last iteration lane `i` ran the branch in:
    // the lanes still in the loop then, outside the branch.
    let model: Model = |a, b, c, i| {
        if f(a) <= 0.5 || b == 0 {
            return Some(c);
        }
        let last = b.ilog2();
        Some(outside_at(i, last))
    };
    check(
        "lanes outside the branch in a divergent loop, wave32",
        &in_a_divergent_loop(false),
        WaveSize::Wave32,
        &inputs(),
        model,
        Options::default(),
    );
}

/// s8 (s[8:9]) = EXEC, then EXEC = the lanes where `0.5 < a` by a
/// `v_cmpx` in the same block, and s10 (s[10:11]) = the lanes it took out,
/// read into v5 as `read` says; EXEC is s8 again after.
fn narrowed_in_its_block(wave64: bool, read: u32) -> Vec<u32> {
    const V_CMPX_LT_F32: u32 = 0x11;
    let (mov, andn2) = if wave64 {
        (op::S_MOV_B64, op::S_ANDN2_B64)
    } else {
        (op::S_MOV_B32, S_ANDN2_B32)
    };
    let mut a = Asm::new();
    a.w(asm::sop1(mov, 8, EXEC))
        .w(asm::vopc(V_CMPX_LT_F32, 240, 2))
        .w(asm::sop2(andn2, 10, 8, EXEC))
        .w(asm::vop1(op::V_MOV_B32, 5, read))
        .w(asm::sop1(mov, EXEC, 8));
    a.words()
}

#[test]
fn a_ballot_of_lanes_an_exec_write_took_out_in_its_block_matches_the_console_on_the_gpu() {
    // The ballot runs in every lane of the block, before the op's guard.
    let runs: [(&str, bool, u32, Model); 3] = [
        ("wave32", false, 10, |_, _, c, i| {
            Some(inside(i, c, low(wave_outside(i, 32))))
        }),
        ("split wave64, low", true, 10, |_, _, c, i| {
            Some(inside(i, c, low(outside(0, 64))))
        }),
        ("split wave64, high", true, 11, |_, _, c, i| {
            Some(inside(i, c, low(outside(0, 64) >> 32)))
        }),
    ];
    for (name, wave64, read, model) in runs {
        let wave = if wave64 {
            WaveSize::Wave64
        } else {
            WaveSize::Wave32
        };
        let body = narrowed_in_its_block(wave64, read);
        let p = compute(lanes_program(&body), wave, 64, 0);
        let t = ok(&p, Options::default());
        assert!(!t.source.contains("vb0"), "{name}: {}", t.source);
        check(
            &format!("lanes an exec write took out, {name}"),
            &body,
            wave,
            &inputs(),
            model,
            Options::default(),
        );
    }
}
