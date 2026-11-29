//! Lane writes (`v_writelane_b32`) to lanes that do not run where they
//! are written, read back by lane reads at constant lanes, as spilled
//! SGPRs are, on the GPU against the console's model: the written scalar
//! is kept per thread for the reads ([`super::super::spill`]), on 32-lane
//! waves and on 64-lane waves split over two host waves; a write to such
//! a lane that a vector read sees is refused.

use super::outside::{inputs, inside, low, wave_outside};
use super::{Model, check};
use crate::asm::{self, Asm, EXEC, VCC, int, op, v};
use crate::hlsl::tests::{compute, lanes_program, ok};
use crate::hlsl::{Options, Refusal, Signatures, translate};
use crate::isa::WaveSize;

const V_WRITELANE_B32: u32 = 0x361;
const V_ADD_NC_U32: u32 = 0x25;

/// v6 = b; then in the lanes where `0.5 < a` (EXEC saved in s6, s[6:7]
/// on a 64-lane wave), s8 (s[8:9]) = the lanes outside the branch, and
/// `body`; after the branch, `after`.
fn spill_body(wave64: bool, body: &[u32], after: &[u32]) -> Vec<u32> {
    const S_ANDN2_B32: u32 = 0x14;
    let (saveexec, andn2, or) = if wave64 {
        (op::S_AND_SAVEEXEC_B64, op::S_ANDN2_B64, op::S_OR_B64)
    } else {
        (op::S_AND_SAVEEXEC_B32, S_ANDN2_B32, op::S_OR_B32)
    };
    let mut a = Asm::new();
    a.w(asm::vop1(op::V_MOV_B32, 6, v(3)))
        .w(asm::vopc(op::V_CMP_LT_F32, 240, 2))
        .w(asm::sop1(saveexec, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop2(andn2, 8, 6, EXEC))
        .i(body)
        .label("end")
        .w(asm::sop2(or, EXEC, EXEC, 6))
        .i(after);
    a.words()
}

/// `v_writelane_b32 v6, value, lane`.
fn write(value: u32, lane: u32) -> [u32; 2] {
    asm::vop3(V_WRITELANE_B32, 6, [value, lane, 0])
}

/// `v_readlane_b32 sdst, v6, lane`.
fn read(sdst: u32, lane: u32) -> [u32; 2] {
    asm::vop3(op::V_READLANE_B32, sdst, [v(6), lane, 0])
}

/// In the branch: dword `mask_dword` of the mask of the lanes outside it
/// to lane `mask_lane`, 5 to lane `five_lane` (lanes outside it on the
/// first wave), then v5 = the lane read of `mask_lane` plus that of
/// `five_lane` plus that of lane 2, which none wrote (its b, as lane 2
/// of every wave is in the branch).
fn spill_and_reload(wave64: bool, (mask_dword, mask_lane): (u32, i32), five_lane: i32) -> Vec<u32> {
    let mut a = Asm::new();
    a.i(&write(mask_dword, int(mask_lane)))
        .i(&write(int(5), int(five_lane)))
        .i(&read(10, int(mask_lane)))
        .i(&read(11, int(five_lane)))
        .i(&read(12, int(2)))
        .w(asm::vop1(op::V_MOV_B32, 7, 11))
        .w(asm::vop2(V_ADD_NC_U32, 7, 12, 7))
        .w(asm::vop2(V_ADD_NC_U32, 5, 10, 7));
    spill_body(wave64, &a.words(), &[])
}

/// A run of [`spill_and_reload`]: its name, whether the wave is 64 lanes
/// wide, the mask's dword and lane, the lane 5 goes to, and the model.
type Run = (&'static str, bool, (u32, i32), i32, Model);

#[test]
fn lane_writes_to_lanes_not_running_read_back_by_lane_match_the_console_on_the_gpu() {
    let runs: [Run; 3] = [
        ("wave32", false, (8, 0), 3, |_, _, c, i| {
            let b = inputs()[1][i / 32 * 32 + 2];
            Some(inside(
                i,
                c,
                low(wave_outside(i, 32)).wrapping_add(5).wrapping_add(b),
            ))
        }),
        (
            "split wave64, low dword to lane 0",
            true,
            (8, 0),
            3,
            |_, _, c, i| {
                let b = inputs()[1][2];
                Some(inside(
                    i,
                    c,
                    low(wave_outside(i, 64)).wrapping_add(5).wrapping_add(b),
                ))
            },
        ),
        // Lanes 33 and 36 are outside the branch, in the high half.
        (
            "split wave64, high dword to lane 33",
            true,
            (9, 33),
            36,
            |_, _, c, i| {
                let b = inputs()[1][2];
                Some(inside(
                    i,
                    c,
                    low(wave_outside(i, 64) >> 32)
                        .wrapping_add(5)
                        .wrapping_add(b),
                ))
            },
        ),
    ];
    for (name, wave64, mask, five, model) in runs {
        let wave = if wave64 {
            WaveSize::Wave64
        } else {
            WaveSize::Wave32
        };
        let body = spill_and_reload(wave64, mask, five);
        let p = compute(lanes_program(&body), wave, 64, 0);
        let t = ok(&p, Options::default());
        assert!(t.source.contains("static uint wl"), "{name}: {}", t.source);
        check(
            &format!("spilled to lanes not running, {name}"),
            &body,
            wave,
            &inputs(),
            model,
            Options::default(),
        );
    }
}

#[test]
fn a_lane_write_to_a_lane_not_running_that_a_vector_read_sees_is_refused() {
    // Lane 0 is outside the branch; after it, its v6 is read as a vector.
    for wave64 in [false, true] {
        let wave = if wave64 {
            WaveSize::Wave64
        } else {
            WaveSize::Wave32
        };
        let body = spill_body(
            wave64,
            &write(8, int(0)),
            &[asm::vop1(op::V_MOV_B32, 5, v(6))],
        );
        let p = compute(lanes_program(&body), wave, 64, 0);
        let r = translate(&p, Signatures::default(), &Options::default());
        assert!(
            matches!(
                r,
                Err(Refusal::Form {
                    op: "v_writelane_b32",
                    what: "a lane write to a lane that may not run, read as a vector",
                })
            ),
            "wave64 {wave64}: {:?}",
            r.map(|t| t.source)
        );
    }
}

#[test]
fn a_lane_write_every_lane_runs_is_read_as_a_vector_on_the_gpu() {
    // Outside any branch every lane's thread takes the write: v5 = v6,
    // which lane 2 holds as 9 and the others as b.
    let body = {
        let mut a = Asm::new();
        a.w(asm::vop1(op::V_MOV_B32, 6, v(3)))
            .i(&write(int(9), int(2)))
            .w(asm::vop1(op::V_MOV_B32, 5, v(6)));
        a.words()
    };
    let wave32: Model = |_, b, _, i| Some(if i % 32 == 2 { 9 } else { b });
    let wave64: Model = |_, b, _, i| Some(if i == 2 { 9 } else { b });
    for (wave, model) in [(WaveSize::Wave32, wave32), (WaveSize::Wave64, wave64)] {
        check(
            &format!("a lane write every lane runs, {wave:?}"),
            &body,
            wave,
            &inputs(),
            model,
            Options::default(),
        );
    }
}
