//! Synthetic programs run on the GPU ([`super::gpu_host`]) and compared
//! with a CPU model of what the console computes: float edge cases
//! (legacy multiplies, NaN in min/max, saturating conversions, rounding),
//! integer bit operations, lane exchanges on a 32-lane wave, EXEC-masked
//! branches and loops, and group-shared memory.
//!
//! Each program loads a, b, c per lane from title memory (offsets 0, 256,
//! 512), starts v5 at c, runs its body and stores v5 at 768.

use super::gpu_host::{TITLE_BASE, TITLE_BYTES, host};
use super::tests::{
    DS_READ_B32, DS_SWIZZLE_B32, DS_WRITE_B32, S_BARRIER, S_LOAD_DWORD, S_LSHR_B32, V_LSHLREV_B32,
    compile, compute, ds, global_atomic, joined_scalar_body, joined_scalar_body64, lanes_program,
    ok, shared_tail_body, vop1_dpp,
};
use super::{HostWave, Options, Signatures, translate};
use crate::asm::{self, Asm, EXEC, LITERAL, VCC, int, op, v};
use crate::container::{
    HwStage, NativeProgram, PsInput, SignatureElement, StageIo, Usage, VsOutput,
};
use crate::isa::WaveSize;

const LANES: usize = 64;

/// What the console computes for one lane from (a, b, c, lane); `None`
/// where the result is not checked.
type Model = fn(u32, u32, u32, usize) -> Option<u32>;

fn floats() -> Vec<u32> {
    let base: [f32; 32] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        1.5,
        2.5,
        -2.5,
        3.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e30,
        -1e30,
        3e9,
        -3e9,
        5e9,
        -5e9,
        123.456,
        -0.75,
        65504.0,
        1e-30,
        7.0,
        0.1,
        2_147_483_648.0,
        -2_147_483_904.0,
        4_294_967_296.0,
        1e10,
        -1e-3,
        0.999_999_9,
        -7.5,
        1024.5,
    ];
    (0..LANES)
        .map(|i| base[i % 32].to_bits() ^ if i >= 32 { 0x8000_0000 } else { 0 })
        .collect()
}

fn ints(seed: u64) -> Vec<u32> {
    let mut x = seed;
    let mut out: Vec<u32> = vec![0, 1, 0xFFFF_FFFF, 0x8000_0000, 0x7FFF_FFFF, 31, 32, 33];
    while out.len() < LANES {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(u32::try_from(x >> 32).unwrap_or(0));
    }
    out
}

fn f(x: u32) -> f32 {
    f32::from_bits(x)
}

/// Flushes a denormal result to zero, as the console's float mode does.
fn ftz(x: f32) -> u32 {
    if x.is_subnormal() {
        x.to_bits() & 0x8000_0000
    } else {
        x.to_bits()
    }
}

fn same(got: u32, want: u32) -> bool {
    let nan = |x: u32| f(x).is_nan();
    got == want || (nan(got) && nan(want)) || (f(got) == 0.0 && f(want) == 0.0)
}

/// Runs `body` on the GPU over inputs and compares with `model`.
fn check(
    name: &str,
    body: &[u32],
    wave: WaveSize,
    inputs: &[Vec<u32>; 3],
    model: Model,
    options: Options,
) {
    check_with(name, body, wave, (inputs, &[]), model, options);
}

/// [`check`], with `more` title memory dwords set (index, value) beside
/// the inputs.
fn check_with(
    name: &str,
    body: &[u32],
    wave: WaveSize,
    (inputs, more): (&[Vec<u32>; 3], &[(usize, u32)]),
    model: Model,
    options: Options,
) {
    check_compared(name, body, wave, (inputs, more), (model, same), options);
}

/// [`check_with`], with results compared bit for bit: no NaN or zero
/// counts as another.
fn check_bits(
    name: &str,
    body: &[u32],
    (inputs, more): (&[Vec<u32>; 3], &[(usize, u32)]),
    model: Model,
) {
    let exact = |got: u32, want: u32| got == want;
    check_compared(
        name,
        body,
        WaveSize::Wave32,
        (inputs, more),
        (model, exact),
        Options::default(),
    );
}

/// [`check_with`], with results compared by `same`.
#[allow(
    clippy::many_single_char_names,
    reason = "a, b, c are the sources, as the programs name them"
)]
fn check_compared(
    name: &str,
    body: &[u32],
    wave: WaveSize,
    (inputs, more): (&[Vec<u32>; 3], &[(usize, u32)]),
    (model, same): (Model, fn(u32, u32) -> bool),
    options: Options,
) {
    let Some(host) = host() else {
        eprintln!("{name}: no GPU host; skipped");
        return;
    };
    let p = compute(
        lanes_program(body),
        wave,
        u32::try_from(LANES).unwrap_or(0),
        512,
    );
    let t = ok(&p, options);
    let Some(dxil) = compile(&t) else {
        eprintln!("{name}: no DXC; skipped");
        return;
    };
    let mut memory = vec![0u32; TITLE_BYTES / 4];
    for (k, input) in inputs.iter().enumerate() {
        memory[64 * k..64 * k + LANES].copy_from_slice(input);
    }
    for &(at, value) in more {
        memory[at] = value;
    }
    let mut h = host
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ran = h.run(&dxil, &[TITLE_BASE, 0], &mut memory, 1);
    assert!(ran.is_ok(), "{name}: {ran:?}");
    for i in 0..LANES {
        let (a, b, c) = (inputs[0][i], inputs[1][i], inputs[2][i]);
        if let Some(want) = model(a, b, c, i) {
            let got = memory[192 + i];
            assert!(
                same(got, want),
                "{name} lane {i}: a {a:#x} b {b:#x} c {c:#x}: got {got:#x}, want {want:#x}\n{}",
                t.source
            );
        }
    }
}

fn valu(name: &str, body: &[u32], inputs: &[Vec<u32>; 3], model: Model) {
    check(
        name,
        body,
        WaveSize::Wave32,
        inputs,
        model,
        Options::default(),
    );
}

fn min_num(a: f32, b: f32, min: bool) -> f32 {
    match (a.is_nan(), b.is_nan()) {
        (true, _) => b,
        (_, true) => a,
        _ if min => a.min(b),
        _ => a.max(b),
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the cast saturates, as the console does"
)]
fn cvt_u32(x: f32) -> u32 {
    if x.is_nan() || x <= 0.0 {
        0
    } else if x >= 4_294_967_296.0 {
        u32::MAX
    } else {
        x as u32
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the cast saturates, as the console does"
)]
fn cvt_i32(x: f32) -> u32 {
    if x.is_nan() {
        0
    } else {
        (x.clamp(-2_147_483_648.0, 2_147_483_647.0) as i32).cast_unsigned()
    }
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the models take the low dword, as the hardware does"
)]
fn float_ops_match_the_console_on_the_gpu() {
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    let ins = || [fa.clone(), fb.clone(), ints(9)];
    valu(
        "v_mul_legacy_f32",
        &[asm::vop2(0x07, 5, v(2), 3)],
        &ins(),
        |a, b, _, _| {
            Some(if f(a) == 0.0 || f(b) == 0.0 {
                0
            } else {
                ftz(f(a) * f(b))
            })
        },
    );
    valu(
        "v_min_f32",
        &[asm::vop2(0x0f, 5, v(2), 3)],
        &ins(),
        |a, b, _, _| Some(min_num(f(a), f(b), true).to_bits()),
    );
    valu(
        "v_max_f32",
        &[asm::vop2(0x10, 5, v(2), 3)],
        &ins(),
        |a, b, _, _| Some(min_num(f(a), f(b), false).to_bits()),
    );
}

#[test]
fn float_conversions_match_the_console_on_the_gpu() {
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    let ins = || [fa.clone(), fb.clone(), ints(9)];
    valu(
        "v_cvt_u32_f32",
        &[asm::vop1(0x07, 5, v(2))],
        &ins(),
        |a, _, _, _| Some(cvt_u32(f(a))),
    );
    valu(
        "v_cvt_i32_f32",
        &[asm::vop1(0x08, 5, v(2))],
        &ins(),
        |a, _, _, _| Some(cvt_i32(f(a))),
    );
    valu(
        "v_rndne_f32",
        &[asm::vop1(0x23, 5, v(2))],
        &ins(),
        |a, _, _, _| Some(f(a).round_ties_even().to_bits()),
    );
    valu(
        "v_fract_f32",
        &[asm::vop1(0x20, 5, v(2))],
        &ins(),
        |a, _, _, _| {
            let x = f(a);
            Some((x - x.floor()).min(f(0x3F7F_FFFF)).to_bits())
        },
    );
}

#[test]
fn float_class_matches_the_console_on_the_gpu() {
    let class = [
        floats(),
        ints(3).into_iter().map(|x| x & 0x3FF).collect(),
        ints(4),
    ];
    let body = [
        asm::vopc(0x88, v(2), 3),
        asm::vop1(op::V_MOV_B32, 6, int(1)),
        asm::vop2(op::V_CNDMASK_B32, 5, int(0), 6),
    ];
    valu("v_cmp_class_f32", &body, &class, |a, b, _, _| {
        let x = f(a);
        let c = match () {
            () if x.is_nan() => u32::from(a & 0x40_0000 != 0),
            () if x.is_infinite() => {
                if x < 0.0 {
                    2
                } else {
                    9
                }
            }
            () if x == 0.0 => {
                if a >> 31 != 0 {
                    5
                } else {
                    6
                }
            }
            () if x.is_subnormal() => {
                if x < 0.0 {
                    4
                } else {
                    7
                }
            }
            () => {
                if x < 0.0 {
                    3
                } else {
                    8
                }
            }
        };
        Some(b >> c & 1)
    });
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the models take the low dword or byte, as the hardware does"
)]
fn integer_ops_match_the_console_on_the_gpu() {
    let ins = || [ints(1), ints(2), ints(3)];
    valu(
        "v_bfe_u32",
        &asm::vop3(0x148, 5, [v(2), v(3), v(4)]),
        &ins(),
        |a, b, c, _| {
            let (o, w) = (b & 31, c & 31);
            Some(if w == 0 {
                0
            } else {
                (a >> o) & ((1u64 << w) - 1) as u32
            })
        },
    );
    valu(
        "v_bfe_i32",
        &asm::vop3(0x149, 5, [v(2), v(3), v(4)]),
        &ins(),
        |a, b, c, _| {
            let (o, w) = (b & 31, (c & 31).min(32 - (b & 31)));
            Some(if c.trailing_zeros() >= 5 {
                0
            } else {
                (((a >> o) << (32 - w)).cast_signed() >> (32 - w)).cast_unsigned()
            })
        },
    );
    valu(
        "v_alignbit_b32",
        &asm::vop3(0x14e, 5, [v(2), v(3), v(4)]),
        &ins(),
        |a, b, c, _| Some(((u64::from(a) << 32 | u64::from(b)) >> (c & 31)) as u32),
    );
    valu(
        "v_mul_hi_u32",
        &asm::vop3(0x16a, 5, [v(2), v(3), 0]),
        &ins(),
        |a, b, _, _| Some(((u64::from(a) * u64::from(b)) >> 32) as u32),
    );
    valu(
        "v_lshl_add_u32",
        &asm::vop3(0x346, 5, [v(2), v(3), v(4)]),
        &ins(),
        |a, b, c, _| Some((a << (b & 31)).wrapping_add(c)),
    );
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the models take the low dword or byte, as the hardware does"
)]
fn integer_bytes_match_the_console_on_the_gpu() {
    let ins = || [ints(1), ints(2), ints(3)];
    valu(
        "v_ffbh_u32",
        &[asm::vop1(0x39, 5, v(2))],
        &ins(),
        |a, _, _, _| Some(if a == 0 { u32::MAX } else { a.leading_zeros() }),
    );
    valu(
        "v_cvt_f32_ubyte1",
        &[asm::vop1(0x12, 5, v(2))],
        &ins(),
        |a, _, _, _| Some(f32::from((a >> 8) as u8).to_bits()),
    );
    let sel = [
        ints(5),
        ints(6),
        ints(7).into_iter().map(|x| x & 0x0B0B_0B0B).collect(),
    ];
    valu(
        "v_perm_b32",
        &asm::vop3(0x344, 5, [v(2), v(3), v(4)]),
        &sel,
        |a, b, s, _| {
            let c = u64::from(a) << 32 | u64::from(b);
            let mut r = 0u32;
            for i in 0..4 {
                let k = (s >> (8 * i)) & 0xFF;
                let byte = match k {
                    0..=7 => (c >> (8 * k)) as u32 & 0xFF,
                    8 => (b >> 15 & 1) * 0xFF,
                    9 => (b >> 31 & 1) * 0xFF,
                    10 => (a >> 15 & 1) * 0xFF,
                    11 => (a >> 31 & 1) * 0xFF,
                    12 => 0,
                    _ => 0xFF,
                };
                r |= byte << (8 * i);
            }
            Some(r)
        },
    );
}

#[test]
fn lane_exchanges_match_the_console_on_a_32_lane_wave() {
    let ins = || [ints(11), ints(12), ints(13)];
    let quad = vop1_dpp(op::V_MOV_B32, 5, 2, 0xB1, true);
    check(
        "dpp quad_perm",
        &quad,
        WaveSize::Wave32,
        &ins(),
        |_, _, _, i| Some(ints(11)[i ^ 1]),
        Options::default(),
    );
    let shr = vop1_dpp(op::V_MOV_B32, 5, 2, 0x111, false);
    check(
        "dpp row_shr:1",
        &shr,
        WaveSize::Wave32,
        &ins(),
        |_, _, c, i| {
            Some(if i.trailing_zeros() >= 4 {
                c
            } else {
                ints(11)[i - 1]
            })
        },
        Options::default(),
    );
    let swz = ds(DS_SWIZZLE_B32, 5, 2, 0, 0x1F | 1 << 10);
    check(
        "ds_swizzle xor 1",
        &swz,
        WaveSize::Wave32,
        &ins(),
        |_, _, _, i| Some(ints(11)[i ^ 1]),
        Options::default(),
    );
}

#[test]
fn lane_reads_match_the_console_on_a_32_lane_wave() {
    let ins = || [ints(11), ints(12), ints(13)];
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 4, LITERAL))
        .w(0x7654_3210)
        .w(asm::sop1(op::S_MOV_B32, 6, LITERAL))
        .w(0xFEDC_BA98)
        .i(&asm::vop3(0x378, 5, [v(2), 4, 6]));
    check(
        "v_permlanex16_b32",
        &a.words(),
        WaveSize::Wave32,
        &ins(),
        |_, _, _, i| Some(ints(11)[i ^ 16]),
        Options::default(),
    );
    let mbcnt = asm::vop3(0x365, 5, [int(-1), int(0), 0]);
    check(
        "v_mbcnt_lo",
        &mbcnt,
        WaveSize::Wave32,
        &ins(),
        |_, _, _, i| Some(u32::try_from(i & 31).unwrap_or(0)),
        Options::default(),
    );
    let first = [
        asm::vop1(op::V_READFIRSTLANE_B32, 4, v(2)),
        asm::vop1(op::V_MOV_B32, 5, 4),
    ];
    check(
        "v_readfirstlane_b32",
        &first,
        WaveSize::Wave32,
        &ins(),
        |_, _, _, i| Some(ints(11)[i & !31]),
        Options::default(),
    );
}

/// `while (v2 != 0) { v5 += 1; v2 >>= 1; }` with EXEC narrowed per lane.
fn bit_length_loop() -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 6, EXEC))
        .w(asm::vop1(op::V_MOV_B32, 5, int(0)))
        .label("loop")
        .w(asm::vopc(0xc5, int(0), 2))
        .w(asm::sop2(op::S_AND_B64, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vop2(0x25, 5, int(1), 5))
        .w(asm::vop2(0x16, 2, int(1), 2))
        .branch(0x02, "loop")
        .label("end")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 6));
    a.words()
}

#[test]
fn exec_masked_flow_matches_the_console_on_the_gpu() {
    let ins = || [floats(), floats().into_iter().rev().collect(), ints(21)];
    let fa = floats();
    let fb: Vec<u32> = floats().into_iter().rev().collect();
    let _ = (&fa, &fb);
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 6, VCC))
        .w(asm::sop2(op::S_XOR_B64, 6, EXEC, 6))
        .branch(op::S_CBRANCH_EXECZ, "else")
        .w(asm::vop1(op::V_MOV_B32, 5, int(1)))
        .label("else")
        .w(asm::sop1(op::S_OR_SAVEEXEC_B64, 6, 6))
        .w(asm::sop2(op::S_XOR_B64, EXEC, EXEC, 6))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vop1(op::V_MOV_B32, 5, int(2)))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 6));
    let split = Options::default();
    let model: Model = |a, b, _, _| Some(if f(a) < f(b) { 1 } else { 2 });
    check(
        "if/else, split wave64",
        &a.words(),
        WaveSize::Wave64,
        &ins(),
        model,
        split,
    );
    let wide = Options {
        host_wave: HostWave::Lanes64,
        ..Options::default()
    };
    let _ = wide;
    let bits = [ints(31), ints(32), ints(33)];
    check(
        "divergent loop",
        &bit_length_loop(),
        WaveSize::Wave64,
        &bits,
        |a, _, _, _| Some(32 - a.leading_zeros()),
        split,
    );
}

/// The bit-length loop, also left when v5 reaches 8: two exit blocks
/// (`end_long` and `end`), each taken when the last lanes leave by it.
fn two_exit_loop() -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 6, EXEC))
        .w(asm::vop1(op::V_MOV_B32, 5, int(0)))
        .label("loop")
        .w(asm::vopc(0xc5, int(0), 2))
        .w(asm::sop2(op::S_AND_B64, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vop2(0x25, 5, int(1), 5))
        .w(asm::vop2(0x16, 2, int(1), 2))
        .w(asm::vopc(op::V_CMP_EQ_U32, int(8), 5))
        .w(asm::sop2(op::S_ANDN2_B64, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end_long")
        .branch(0x02, "loop")
        .label("end_long")
        .w(asm::sop1(op::S_MOV_B32, 9, int(1)))
        .branch(0x02, "end")
        .label("end")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 6));
    a.words()
}

#[test]
fn a_loop_with_two_exit_blocks_matches_the_console_on_the_gpu() {
    let words = two_exit_loop();
    let p = compute(lanes_program(&words), WaveSize::Wave64, 64, 0);
    let t = ok(&p, Options::default());
    assert!(t.source.contains("ex0 = 1u;"), "{}", t.source);
    let bits = [ints(61), ints(62), ints(63)];
    check(
        "two-exit loop",
        &words,
        WaveSize::Wave64,
        &bits,
        |a, _, _, _| Some((32 - a.leading_zeros()).min(8)),
        Options::default(),
    );
}

/// Lanes leave a loop when the iteration count reaches `a & 7`, with v5
/// that count; the loop runs while some lane is still in it (its own
/// mask, `s_andn2 lanes, lanes, exec` after EXEC is narrowed to the
/// lanes that leave) and at most six times, after which the lanes left
/// in it get 63. The wave test of the lanes in the loop, which are
/// outside EXEC there, only decides the exit.
fn find_first_loop(wave64: bool) -> Vec<u32> {
    let (mov, and, andn2, saveexec) = if wave64 {
        (
            op::S_MOV_B64,
            op::S_AND_B64,
            op::S_ANDN2_B64,
            op::S_AND_SAVEEXEC_B64,
        )
    } else {
        (op::S_MOV_B32, 0x0e, 0x14, op::S_AND_SAVEEXEC_B32)
    };
    let mut a = Asm::new();
    a.w(asm::vop2(0x1b, 2, int(7), 2))
        .w(asm::sop1(mov, 6, EXEC))
        .w(asm::sop1(mov, 8, EXEC))
        .w(asm::sop1(op::S_MOV_B32, 12, int(0)))
        .label("loop")
        .w(asm::vop1(op::V_MOV_B32, 5, 12))
        .w(asm::vopc(op::V_CMP_EQ_U32, 12, 2))
        .w(asm::sop1(saveexec, 10, VCC))
        .w(asm::sop2(andn2, 8, 8, EXEC))
        .branch(op::S_CBRANCH_SCC0, "end")
        .w(asm::sop2(and, EXEC, 10, 8))
        .w(asm::sop2(op::S_ADD_U32, 12, 12, int(1)))
        .w(asm::sopc(op::S_CMP_EQ_U32, 12, int(6)))
        .branch(op::S_CBRANCH_SCC0, "loop")
        .w(asm::vop1(op::V_MOV_B32, 5, int(63)))
        .label("end")
        .w(asm::sop1(mov, EXEC, 6));
    a.words()
}

#[test]
fn a_loop_its_lanes_leave_by_their_own_mask_matches_the_console_on_the_gpu() {
    let model: Model = |a, _, _, _| Some(if a & 7 < 6 { a & 7 } else { 63 });
    let ins = || [ints(101), ints(102), ints(103)];
    check(
        "loop mask, wave32",
        &find_first_loop(false),
        WaveSize::Wave32,
        &ins(),
        model,
        Options::default(),
    );
    check(
        "loop mask, split wave64",
        &find_first_loop(true),
        WaveSize::Wave64,
        &ins(),
        model,
        Options::default(),
    );
    let wide = Options {
        host_wave: HostWave::Lanes64,
        ..Options::default()
    };
    let p = compute(
        lanes_program(&find_first_loop(true)),
        WaveSize::Wave64,
        64,
        0,
    );
    compile(&ok(&p, wide));
}

/// A vertex program exporting the position and parameters to output
/// rows `rows` (params 0, 1, ...), all from v1-v4.
fn exporting_vertex_program(rows: &[u8]) -> NativeProgram {
    let mut a = Asm::new();
    for k in 1..=4 {
        a.w(asm::vop1(op::V_MOV_B32, k, int(0)));
    }
    let regs = 1 | 2 << 8 | 3 << 16 | 4 << 24;
    a.i(&[0x3E << 26 | 1 << 11 | 12 << 4 | 0xF, regs]);
    for p in 0..rows.len() {
        let target = 32 + u32::try_from(p).unwrap_or(0);
        a.i(&[0x3E << 26 | target << 4 | 0xF, regs]);
    }
    a.end();
    let outputs = rows
        .iter()
        .enumerate()
        .map(|(p, &row)| VsOutput {
            usage: Usage::Generic,
            row,
            param: u8::try_from(p).unwrap_or(0),
            fp16: false,
            pack2: false,
        })
        .collect();
    NativeProgram {
        stage: HwStage::Vs,
        wave: WaveSize::Wave64,
        code: a.words(),
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: Vec::new(),
        resources: Vec::new(),
        io: StageIo::Vs {
            inputs: Vec::new(),
            outputs,
        },
    }
}

/// A pixel program reading channels x and y of input rows `rows` flat
/// (`v_interp_mov_f32`, one attribute each) and exporting them to MRT 0.
fn reading_pixel_program(rows: &[u8]) -> NativeProgram {
    let mut a = Asm::new();
    for (k, _) in rows.iter().enumerate().take(2) {
        let k = u32::try_from(k).unwrap_or(0);
        for chan in 0..2 {
            let dst = 4 + 2 * k + chan;
            a.w(0x32 << 26 | dst << 18 | 2 << 16 | k << 10 | chan << 8 | 2);
        }
    }
    a.i(&asm::exp_mrt0(4)).end();
    let inputs = rows
        .iter()
        .enumerate()
        .map(|(attr, &row)| PsInput {
            usage: Usage::Generic,
            row,
            mask: 3,
            attr: u8::try_from(attr).unwrap_or(0),
            flat: true,
            fp16: false,
            pack2: false,
            row2: 0,
        })
        .collect();
    NativeProgram {
        stage: HwStage::Ps,
        wave: WaveSize::Wave64,
        code: a.words(),
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: Vec::new(),
        resources: Vec::new(),
        io: StageIo::Ps {
            inputs,
            input_addr: 2,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    }
}

#[test]
fn a_pixel_program_reading_some_of_the_vertex_programs_parameters_links() {
    let Some(host) = host() else {
        eprintln!("no GPU host; skipped");
        return;
    };
    let vs = ok(&exporting_vertex_program(&[0, 2, 5]), Options::default());
    let target = SignatureElement {
        name: "SV_Target".into(),
        index: 0,
        system_value: 64,
        component_type: 3,
        register: 0,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
        min_precision: 0,
    };
    let outputs = [target];
    let sigs = Signatures {
        outputs: &outputs,
        ..Signatures::default()
    };
    let ps = translate(&reading_pixel_program(&[2, 5]), sigs, &Options::default())
        .expect("the pixel program translates");
    let (Some(vs_dxil), Some(ps_dxil)) = (compile(&vs), compile(&ps)) else {
        eprintln!("no DXC; skipped");
        return;
    };
    let h = host
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let made = h.graphics_pipeline(&vs_dxil, &ps_dxil);
    assert!(made.is_ok(), "{made:?}\n{}\n{}", vs.source, ps.source);
}

#[test]
fn the_first_lane_of_a_mask_in_its_own_register_matches_the_console_on_the_gpu() {
    fn first(i: usize) -> u32 {
        let wave = i & !31;
        let less = |l: usize| f(floats()[l]) < f(floats()[LANES - 1 - l]);
        (0..32)
            .find(|&k| less(wave + k))
            .map_or(u32::MAX, |k| u32::try_from(k).unwrap_or(0))
    }
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    // v_cmp_lt_f32 vcc, v2, v3; s_mov_b32 s8, vcc_lo; s_ff1_i32_b32 s8,
    // s8; v_mov_b32 v5, s8: the op reads the mask it overwrites.
    valu(
        "s_ff1_i32_b32 in place",
        &[
            asm::vopc(op::V_CMP_LT_F32, v(2), 3),
            asm::sop1(op::S_MOV_B32, 8, VCC),
            asm::sop1(0x13, 8, 8),
            asm::vop1(op::V_MOV_B32, 5, 8),
        ],
        &[fa, fb, ints(81)],
        |_, _, _, i| Some(first(i)),
    );
}

#[test]
fn wave_values_across_the_halves_of_a_split_wave_match_the_console_on_the_gpu() {
    fn less(i: usize) -> bool {
        f(floats()[i]) < f(floats()[LANES - 1 - i])
    }
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    let ins = || [fa.clone(), fb.clone(), ints(71)];
    // v_cmp_lt_f32 vcc, v2, v3; v_mov_b32 v5, vcc_hi: the upper lanes'
    // ballot, in every lane.
    check(
        "ballot high dword",
        &[
            asm::vopc(op::V_CMP_LT_F32, v(2), 3),
            asm::vop1(op::V_MOV_B32, 5, VCC + 1),
        ],
        WaveSize::Wave64,
        &ins(),
        |_, _, _, _| {
            Some(
                (32..LANES)
                    .filter(|&l| less(l))
                    .map(|l| 1u32 << (l - 32))
                    .sum(),
            )
        },
        Options::default(),
    );
    // EXEC = lanes 36-39; v_readfirstlane_b32 s8, v2; EXEC = all;
    // v_mov_b32 v5, s8: lane 36's a, in every lane.
    let mut a = Asm::new();
    // s_bfm_b64 s[10:11], 4, 36: four lanes from 36.
    a.w(asm::sop2(0x25, 10, int(4), int(36)))
        .w(asm::sop1(op::S_MOV_B64, EXEC, 10))
        .w(asm::vop1(op::V_READFIRSTLANE_B32, 8, v(2)))
        .w(asm::sop1(op::S_MOV_B64, EXEC, int(-1)))
        .w(asm::vop1(op::V_MOV_B32, 5, 8));
    check(
        "first lane in the upper half",
        &a.words(),
        WaveSize::Wave64,
        &ins(),
        |_, _, _, _| Some(floats()[36]),
        Options::default(),
    );
}

/// `body` in the lanes where `0.5 < a`, of a 64-lane wave.
fn in_a_lane_branch(body: &[u32]) -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, 240, 2))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .i(body)
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 6));
    a.words()
}

/// The lanes of `first..first + 32` where `0.5 < a` and `a < b`.
fn branch_ballot(first: usize) -> u32 {
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    (0..32)
        .filter(|&k| 0.5 < f(fa[first + k]) && f(fa[first + k]) < f(fb[first + k]))
        .map(|k| 1u32 << k)
        .sum()
}

#[test]
fn wave_values_in_a_lane_branch_of_a_split_wave_match_the_console_on_the_gpu() {
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    let ins = || [fa.clone(), fb.clone(), ints(111)];
    let low: Model = |a, _, c, _| Some(if 0.5 < f(a) { branch_ballot(0) } else { c });
    let high: Model = |a, _, c, _| Some(if 0.5 < f(a) { branch_ballot(32) } else { c });
    for (name, dword, model) in [
        ("ballot low dword in a branch", VCC, low),
        ("ballot high dword in a branch", VCC + 1, high),
    ] {
        let body = [
            asm::vopc(op::V_CMP_LT_F32, v(2), 3),
            asm::vop1(op::V_MOV_B32, 5, dword),
        ];
        check(
            name,
            &in_a_lane_branch(&body),
            WaveSize::Wave64,
            &ins(),
            model,
            Options::default(),
        );
    }
    // A branch taken when some lane of the wave is lane 35 (in the branch,
    // since its a is 1.0): the upper half decides it for the lower.
    let mut test = Asm::new();
    test.w(asm::vopc(op::V_CMP_EQ_U32, int(35), 0))
        .w(asm::sop2(op::S_AND_B64, VCC, EXEC, VCC))
        .branch(op::S_CBRANCH_VCCZ, "skip")
        .w(asm::vop1(op::V_MOV_B32, 5, int(1)))
        .label("skip");
    let p = compute(
        lanes_program(&in_a_lane_branch(&test.words())),
        WaveSize::Wave64,
        64,
        0,
    );
    let t = ok(&p, Options::default());
    assert!(t.source.contains("vi_share(vi_sv, vi_sg)"), "{}", t.source);
    check(
        "wave test in a branch",
        &in_a_lane_branch(&test.words()),
        WaveSize::Wave64,
        &ins(),
        |a, _, c, _| Some(if 0.5 < f(a) { 1 } else { c }),
        Options::default(),
    );
}

#[test]
fn lane_reads_in_a_lane_branch_of_a_split_wave_match_the_console_on_the_gpu() {
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    let ins = || [fa.clone(), fb.clone(), ints(112)];
    // v_readlane_b32 s8, v2, 40; v_mov_b32 v5, s8: lane 40's a, though
    // lane 40 is outside the branch (its a is -3.0).
    let mut read = Asm::new();
    read.i(&asm::vop3(op::V_READLANE_B32, 8, [v(2), int(40), 0]))
        .w(asm::vop1(op::V_MOV_B32, 5, 8));
    let body = read.words();
    check(
        "lane read in a branch",
        &in_a_lane_branch(&body),
        WaveSize::Wave64,
        &ins(),
        |a, _, c, _| Some(if 0.5 < f(a) { floats()[40] } else { c }),
        Options::default(),
    );
    // v_readfirstlane_b32 s8, v2; v_mov_b32 v5, s8: the a of the first
    // lane in the branch, which may be in either half.
    let body = [
        asm::vop1(op::V_READFIRSTLANE_B32, 8, v(2)),
        asm::vop1(op::V_MOV_B32, 5, 8),
    ];
    check(
        "first lane in a branch",
        &in_a_lane_branch(&body),
        WaveSize::Wave64,
        &ins(),
        |a, _, c, _| {
            let first = floats().into_iter().find(|&x| 0.5 < f(x));
            if 0.5 < f(a) { first } else { Some(c) }
        },
        Options::default(),
    );
}

/// The bit-length loop with a scalar counter (s8) read after the loop:
/// the wave's count, its longest lane's.
fn loop_counter(wave64: bool) -> Vec<u32> {
    let (mov, and) = if wave64 {
        (op::S_MOV_B64, op::S_AND_B64)
    } else {
        (op::S_MOV_B32, 0x0e)
    };
    let mut a = Asm::new();
    a.w(asm::sop1(mov, 6, EXEC))
        .w(asm::sop1(op::S_MOV_B32, 8, int(0)))
        .label("loop")
        .w(asm::vopc(0xc5, int(0), 2))
        .w(asm::sop2(and, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop2(op::S_ADD_U32, 8, 8, int(1)))
        .w(asm::vop2(0x16, 2, int(1), 2))
        .branch(0x02, "loop")
        .label("end")
        .w(asm::sop1(mov, EXEC, 6))
        .w(asm::vop1(op::V_MOV_B32, 5, 8));
    a.words()
}

#[test]
fn a_scalar_left_by_a_divergent_loop_is_the_waves_last_iteration() {
    let bits = [ints(51), ints(52), ints(53)];
    let model: Model = |_, _, _, i| {
        let wave = &ints(51)[i & !31..(i & !31) + 32];
        wave.iter().map(|a| 32 - a.leading_zeros()).max()
    };
    check(
        "loop exit scalar",
        &loop_counter(false),
        WaveSize::Wave32,
        &bits,
        model,
        Options::default(),
    );
    // A split 64-lane wave: the longest lane may be in either half. In the
    // second set the high half's lanes are short, in the third the low
    // half's, so the other half leaves last; each set has a 32-bit lane.
    let longest = |a: &[u32]| a.iter().map(|a| 32 - a.leading_zeros()).max();
    let short_high = || {
        let mut a = ints(54);
        for x in &mut a[32..] {
            *x &= 0xF;
        }
        a
    };
    let short_low = || {
        let mut a = ints(57);
        for x in &mut a[..32] {
            *x &= 0xF;
        }
        a
    };
    for (name, ins) in [
        (
            "loop exit scalar, split wave",
            [ints(51), ints(52), ints(53)],
        ),
        (
            "loop exit scalar, split wave, low half last",
            [short_high(), ints(55), ints(56)],
        ),
        (
            "loop exit scalar, split wave, high half last",
            [short_low(), ints(58), ints(59)],
        ),
    ] {
        assert!(longest(&ins[0]) == Some(32), "{name}: a lane of 32 bits");
        check(
            name,
            &loop_counter(true),
            WaveSize::Wave64,
            &ins,
            |_, _, _, _| Some(32),
            Options::default(),
        );
    }
}

/// `for (s8 = 0; s8 != 40; s8++) if (any lane has s8 > v2) break;`, then
/// v5 = s8: the wave test (`s_cbranch_vccnz`) and the counter's exit take
/// every lane of the wave at once, so the counter is the wave's,
/// `min(min(v2) + 1, 40)` over the console wave.
fn wave_tested_loop() -> Vec<u32> {
    const V_CMP_GT_U32: u32 = 0xc4;
    const S_CBRANCH_VCCNZ: u32 = 0x07;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 8, int(0)))
        .label("loop")
        .w(asm::vopc(V_CMP_GT_U32, 8, 2))
        .branch(S_CBRANCH_VCCNZ, "done")
        .w(asm::sop2(op::S_ADD_U32, 8, 8, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 8, int(40)))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .label("done")
        .w(asm::vop1(op::V_MOV_B32, 5, 8));
    a.words()
}

/// The input [`wave_tested_loop`] reads in lane `l`: the smallest value
/// of lanes 0-31 is 5, of lanes 32-63 12.
fn wave_tested_input(l: usize) -> u32 {
    let wave = u32::from(l >= 32);
    5 + 7 * wave + u32::try_from(l * 13 % 23).unwrap_or(0)
}

#[test]
fn a_loop_a_wave_test_leaves_hands_on_the_waves_counter_on_the_gpu() {
    let a: Vec<u32> = (0..LANES).map(wave_tested_input).collect();
    let ins = [a, ints(71), ints(72)];
    let p = compute(lanes_program(&wave_tested_loop()), WaveSize::Wave32, 64, 0);
    let t = ok(&p, Options::default());
    assert!(!t.source.contains("WaveReadLaneAt"), "{}", t.source);
    // Each 32-lane wave counts to its own smallest value.
    check(
        "wave-tested loop, wave32",
        &wave_tested_loop(),
        WaveSize::Wave32,
        &ins,
        |_, _, _, l| Some(if l < 32 { 6 } else { 13 }),
        Options::default(),
    );
    // A split 64-lane wave counts to the smallest of both halves.
    check(
        "wave-tested loop, split wave64",
        &wave_tested_loop(),
        WaveSize::Wave64,
        &ins,
        |_, _, _, _| Some(6),
        Options::default(),
    );
}

/// A waterfall loop over v2 (`v_readfirstlane_b32` and `v_cmpx_eq_u32`,
/// then `s_andn2_wrexec_b32` drops the group), and with `nested` one over
/// v3 inside it, for each group of v2's lanes; then v5 = s12, which the
/// innermost loop sets to `s9 << 4 | s11` (or `s9`): the console's last
/// group's.
fn waterfall_left(nested: bool, wave64: bool) -> Vec<u32> {
    let (mov, wrexec) = if wave64 {
        (op::S_MOV_B64, 0x3a)
    } else {
        (op::S_MOV_B32, 0x47)
    };
    let mut a = Asm::new();
    a.w(asm::sop1(mov, 2, EXEC))
        .w(asm::sop1(mov, 4, EXEC))
        .label("outer")
        .w(asm::vop1(op::V_READFIRSTLANE_B32, 9, v(2)))
        .w(asm::vopc(op::V_CMPX_EQ_U32, 9, 2));
    if nested {
        a.w(asm::sop1(mov, 6, EXEC))
            .w(asm::sop1(mov, 14, EXEC))
            .label("inner")
            .w(asm::vop1(op::V_READFIRSTLANE_B32, 11, v(3)))
            .w(asm::vopc(op::V_CMPX_EQ_U32, 11, 3))
            .w(asm::sop2(op::S_LSHL_B32, 12, 9, int(4)))
            .w(asm::sop2(op::S_OR_B32, 12, 12, 11))
            .w(asm::sop1(wrexec, 14, 14))
            .branch(op::S_CBRANCH_EXECNZ, "inner")
            .w(asm::sop1(mov, EXEC, 6));
    } else {
        a.w(asm::sop1(op::S_MOV_B32, 12, 9));
    }
    a.w(asm::sop1(wrexec, 4, 4))
        .branch(op::S_CBRANCH_EXECNZ, "outer")
        .w(asm::sop1(mov, EXEC, 2))
        .w(asm::vop1(op::V_MOV_B32, 5, 12));
    a.words()
}

/// The inputs of [`waterfall_left`] in lane `l`: a few values each, so
/// lanes share groups.
fn waterfall_inputs(l: usize) -> (u32, u32) {
    let l = u32::try_from(l).unwrap_or(0);
    ((l * 7 + l / 32 * 3) % 5, (l * 3 + l / 8) % 4)
}

/// What the console's 32-lane wave of lane `l` leaves in s12: the value
/// of its last group, the groups taken in the order of their first lanes
/// (within the last outer group, where `nested`).
fn waterfall_model(l: usize, nested: bool) -> u32 {
    let wave: Vec<usize> = (l & !31..(l & !31) + 32).collect();
    let first_of = |lanes: &[usize], key: &dyn Fn(usize) -> u32| {
        let mut firsts: Vec<usize> = Vec::new();
        for &j in lanes {
            if !firsts.iter().any(|&f| key(f) == key(j)) {
                firsts.push(j);
            }
        }
        firsts.last().copied().unwrap_or(0)
    };
    let outer = |j: usize| waterfall_inputs(j).0;
    let last = first_of(&wave, &outer);
    if !nested {
        return outer(last);
    }
    let group: Vec<usize> = wave
        .into_iter()
        .filter(|&j| outer(j) == outer(last))
        .collect();
    let inner = first_of(&group, &|j| waterfall_inputs(j).1);
    outer(last) << 4 | waterfall_inputs(inner).1
}

#[test]
fn scalars_left_by_waterfall_loops_are_the_last_groups_on_the_gpu() {
    let a: Vec<u32> = (0..LANES).map(|l| waterfall_inputs(l).0).collect();
    let b: Vec<u32> = (0..LANES).map(|l| waterfall_inputs(l).1).collect();
    let ins = [a, b, ints(81)];
    for nested in [false, true] {
        let words = waterfall_left(nested, false);
        let p = compute(lanes_program(&words), WaveSize::Wave32, 64, 0);
        let t = ok(&p, Options::default());
        assert!(t.source.contains("WaveMatch("), "{}", t.source);
        let model: Model = if nested {
            |_, _, _, l| Some(waterfall_model(l, true))
        } else {
            |_, _, _, l| Some(waterfall_model(l, false))
        };
        check(
            &format!("waterfall left, nested {nested}"),
            &words,
            WaveSize::Wave32,
            &ins,
            model,
            Options::default(),
        );
    }
    // The records are not exchanged across a split wave's halves; a
    // 64-lane host keeps them in its wave.
    let p = compute(
        lanes_program(&waterfall_left(true, true)),
        WaveSize::Wave64,
        64,
        0,
    );
    let r = translate(&p, Signatures::default(), &Options::default());
    assert!(matches!(r, Err(super::Refusal::CrossHalf(_))), "{r:?}");
    let wide = Options {
        host_wave: HostWave::Lanes64,
        ..Options::default()
    };
    compile(&ok(&p, wide));
}

/// s5 = 3; in the lanes with `a < b`, the bit-length loop over v4 counts
/// its iterations in s5, lanes leaving at their own; where the skipped
/// lanes and the loop's meet, v5 = s5: the console wave's last iteration
/// (its longest loop lane's count) where a lane ran the loop, else 3.
fn joined_after_a_loop(wave64: bool) -> Vec<u32> {
    let (saveexec, or, and) = if wave64 {
        (op::S_AND_SAVEEXEC_B64, op::S_OR_B64, op::S_AND_B64)
    } else {
        (op::S_AND_SAVEEXEC_B32, 0x10, 0x0e)
    };
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 5, int(3)))
        .w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(saveexec, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 5, int(0)))
        .label("loop")
        .w(asm::vopc(0xc5, int(0), 4))
        .w(asm::sop2(and, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop2(op::S_ADD_U32, 5, 5, int(1)))
        .w(asm::vop2(0x16, 4, int(1), 4))
        .branch(op::S_BRANCH, "loop")
        .label("end")
        .w(asm::sop2(or, EXEC, EXEC, 6))
        .w(asm::vop1(op::V_MOV_B32, 5, 5));
    a.words()
}

/// The inputs of [`joined_after_a_loop`] in lane `l`: every third lane
/// runs the loop, over a value of up to 12 bits, in the second 32-lane
/// wave none does.
fn joined_after_a_loop_inputs(l: usize) -> (f32, f32, u32) {
    let n = u32::try_from(l).unwrap_or(0);
    let runs = l.is_multiple_of(3) && l < 32;
    (if runs { 0.0 } else { 2.0 }, 1.0, (n * 37 + 5) & 0xFFF)
}

#[test]
fn a_scalar_joined_after_a_divergent_loop_is_the_waves_on_the_gpu() {
    let ins = |l: usize| joined_after_a_loop_inputs(l);
    let first: Vec<u32> = (0..LANES).map(|l| ins(l).0.to_bits()).collect();
    let second: Vec<u32> = (0..LANES).map(|l| ins(l).1.to_bits()).collect();
    let third: Vec<u32> = (0..LANES).map(|l| ins(l).2).collect();
    let model: Model = |_, _, _, l| {
        let wave = l & !31..(l & !31) + 32;
        let inputs = |j: usize| joined_after_a_loop_inputs(j);
        let longest = wave
            .filter(|&j| inputs(j).0 < inputs(j).1)
            .map(|j| 32 - inputs(j).2.leading_zeros())
            .max();
        Some(longest.unwrap_or(3))
    };
    let words = joined_after_a_loop(false);
    let p = compute(lanes_program(&words), WaveSize::Wave32, 64, 0);
    let t = ok(&p, Options::default());
    assert!(t.source.contains("oi"), "{}", t.source);
    check(
        "joined after a loop, wave32",
        &words,
        WaveSize::Wave32,
        &[first, second, third],
        model,
        Options::default(),
    );
    // The keys are not exchanged across a split wave's halves.
    let p = compute(
        lanes_program(&joined_after_a_loop(true)),
        WaveSize::Wave64,
        64,
        0,
    );
    let r = translate(&p, Signatures::default(), &Options::default());
    assert!(matches!(r, Err(super::Refusal::CrossHalf(_))), "{r:?}");
    let wide = Options {
        host_wave: HostWave::Lanes64,
        ..Options::default()
    };
    compile(&ok(&p, wide));
}

/// In the lanes with `3 < (a & 7)`, a loop of four iterations whose
/// counter (s8) starts at 0 and is compared with 0 (`s_cmp_eq_u32`, a
/// mask test's form on a 32-lane wave): v5 is the sum of the counts past
/// the first, 6; the other lanes keep 0.
fn counter_tested_with_zero() -> Vec<u32> {
    const V_CMP_LT_U32: u32 = 0xc1;
    const V_ADD_NC_U32: u32 = 0x25;
    let mut a = Asm::new();
    a.w(asm::vop2(0x1b, 2, int(7), 2))
        .w(asm::vop1(op::V_MOV_B32, 5, int(0)))
        .w(asm::sop1(op::S_MOV_B32, 6, EXEC))
        .w(asm::vopc(V_CMP_LT_U32, int(3), 2))
        .w(asm::sop2(0x0e, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 8, int(0)))
        .label("loop")
        .w(asm::sopc(op::S_CMP_EQ_U32, 8, int(0)))
        .branch(op::S_CBRANCH_SCC1, "skip")
        .w(asm::vop2(V_ADD_NC_U32, 5, 8, 5))
        .label("skip")
        .w(asm::sop2(op::S_ADD_U32, 8, 8, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 8, int(4)))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .label("end")
        .w(asm::sop1(op::S_MOV_B32, EXEC, 6));
    a.words()
}

#[test]
fn a_loop_counter_compared_with_zero_matches_the_console_on_the_gpu() {
    let model: Model = |a, _, _, _| Some(if a & 7 > 3 { 6 } else { 0 });
    check(
        "counter tested with zero, wave32",
        &counter_tested_with_zero(),
        WaveSize::Wave32,
        &[ints(111), ints(112), ints(113)],
        model,
        Options::default(),
    );
}

/// The low dword of the ballot of `a < b` over the 32 lanes from `first`.
fn less_ballot(first: usize) -> u32 {
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    (0..32)
        .filter(|&k| f(fa[first + k]) < f(fb[first + k]))
        .map(|k| 1u32 << k)
        .sum()
}

#[test]
fn a_shared_block_reached_by_two_early_exits_matches_the_console_on_the_gpu() {
    let body = shared_tail_body(false);
    let ins = [floats(), floats().into_iter().rev().collect(), ints(91)];
    // (k1, k2): the shared block from the first arm, from the second, and
    // each arm's own code.
    let cases: [(u32, u32, Model, Model); 4] = [
        (
            0,
            0,
            |_, _, _, i| Some(less_ballot(i & !31)),
            |_, _, _, _| Some(less_ballot(0)),
        ),
        (
            1,
            1,
            |_, _, _, i| Some(less_ballot(i & !31)),
            |_, _, _, _| Some(less_ballot(0)),
        ),
        (0, 1, |_, _, _, _| Some(1), |_, _, _, _| Some(1)),
        (1, 0, |_, _, _, _| Some(2), |_, _, _, _| Some(2)),
    ];
    for (k1, k2, wave32, wave64) in cases {
        let more = [(256, k1), (257, k2)];
        check_with(
            &format!("shared block, wave32, k {k1} {k2}"),
            &body,
            WaveSize::Wave32,
            (&ins, &more),
            wave32,
            Options::default(),
        );
        // A split wave: the ballot's exchange waits for the group inside
        // the flagged block, which every thread reaches together.
        check_with(
            &format!("shared block, split wave64, k {k1} {k2}"),
            &body,
            WaveSize::Wave64,
            (&ins, &more),
            wave64,
            Options::default(),
        );
    }
}

#[test]
fn a_shared_block_in_a_lane_branch_of_a_split_wave_matches_the_console_on_the_gpu() {
    // The shared block's exchange is under its flag, inside the lane
    // branch: both are closed around it.
    let body = in_a_lane_branch(&shared_tail_body(false));
    let p = compute(lanes_program(&body), WaveSize::Wave64, 64, 0);
    let t = ok(&p, Options::default());
    assert!(t.source.contains("vi_share(vi_sv, vi_sg)"), "{}", t.source);
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    let ins = [fa, fb, ints(92)];
    let cases: [(u32, u32, Model); 4] = [
        (0, 0, |a, _, c, _| {
            Some(if 0.5 < f(a) { branch_ballot(0) } else { c })
        }),
        (1, 1, |a, _, c, _| {
            Some(if 0.5 < f(a) { branch_ballot(0) } else { c })
        }),
        (0, 1, |a, _, c, _| Some(if 0.5 < f(a) { 1 } else { c })),
        (1, 0, |a, _, c, _| Some(if 0.5 < f(a) { 2 } else { c })),
    ];
    for (k1, k2, model) in cases {
        check_with(
            &format!("shared block in a lane branch, k {k1} {k2}"),
            &body,
            WaveSize::Wave64,
            (&ins, &[(256, k1), (257, k2)]),
            model,
            Options::default(),
        );
    }
}

/// `s_wqm_b32` of a value: each nibble with a bit set becomes `0xF`.
fn wqm32(x: u32) -> u32 {
    (0..8)
        .filter(|i| (x >> (4 * i)) & 0xF != 0)
        .map(|i| 0xF << (4 * i))
        .sum()
}

/// `s_quadmask_b32` of a value: bit `i` for each nibble `i` with a bit set.
fn quadmask32(x: u32) -> u32 {
    (0..8)
        .filter(|i| (x >> (4 * i)) & 0xF != 0)
        .map(|i| 1 << i)
        .sum()
}

#[test]
fn quads_of_a_scalar_value_match_the_console_on_the_gpu() {
    // s_load_dwordx2 s[8:9] (title bytes 1024); s_wqm_b64 s[10:11],
    // s_quadmask_b64 s[12:13], s_wqm_b32 s14 of s8, s_quadmask_b32 s15
    // of s9; v5 = one of them.
    let ins = [ints(101), ints(102), ints(103)];
    let words = [0x0010_8001_u32, 0x8000_0F00];
    let models: [(u32, Model); 6] = [
        (10, |_, _, _, _| Some(wqm32(0x0010_8001))),
        (11, |_, _, _, _| Some(wqm32(0x8000_0F00))),
        (12, |_, _, _, _| {
            Some(quadmask32(0x0010_8001) | quadmask32(0x8000_0F00) << 8)
        }),
        (13, |_, _, _, _| Some(0)),
        (14, |_, _, _, _| Some(wqm32(0x0010_8001))),
        (15, |_, _, _, _| Some(quadmask32(0x8000_0F00))),
    ];
    for (reg, model) in models {
        let mut a = Asm::new();
        a.i(&asm::smem(S_LOAD_DWORD + 1, 8, 0, 1024))
            .w(asm::sopp(op::S_WAITCNT, 0))
            .w(asm::sop1(op::S_WQM_B64, 10, 8))
            .w(asm::sop1(0x2d, 12, 8))
            .w(asm::sop1(0x09, 14, 8))
            .w(asm::sop1(0x2c, 15, 9))
            .w(asm::vop1(op::V_MOV_B32, 5, reg));
        check_with(
            &format!("quads of a value, s{reg}"),
            &a.words(),
            WaveSize::Wave64,
            (&ins, &[(256, words[0]), (257, words[1])]),
            model,
            Options::default(),
        );
    }
}

/// Whether some lane of lane `i`'s quad has `a < b`.
fn quad_less(i: usize) -> bool {
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    (i & !3..(i & !3) + 4).any(|l| f(fa[l]) < f(fb[l]))
}

#[test]
fn whole_quads_of_a_lane_mask_match_the_console_on_the_gpu() {
    // vcc = a < b; EXEC = s_wqm(vcc); v5 = 1; EXEC restored: v5 is 1 in
    // every lane whose quad has a lane with a < b, else c.
    let ins = [floats(), floats().into_iter().rev().collect(), ints(111)];
    let model: Model = |_, _, c, i| Some(if quad_less(i) { 1 } else { c });
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(op::S_MOV_B32, 6, EXEC))
        .w(asm::sop1(0x09, 10, VCC))
        .w(asm::sop1(op::S_MOV_B32, EXEC, 10))
        .w(asm::vop1(op::V_MOV_B32, 5, int(1)))
        .w(asm::sop1(op::S_MOV_B32, EXEC, 6));
    let words = a.words();
    check(
        "wqm of a mask, wave32",
        &words,
        WaveSize::Wave32,
        &ins,
        model,
        Options::default(),
    );
    // A split wave: every quad lies in one host wave.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(op::S_MOV_B64, 6, EXEC))
        .w(asm::sop1(op::S_WQM_B64, 10, VCC))
        .w(asm::sop1(op::S_MOV_B64, EXEC, 10))
        .w(asm::vop1(op::V_MOV_B32, 5, int(1)))
        .w(asm::sop1(op::S_MOV_B64, EXEC, 6));
    let words = a.words();
    check(
        "wqm of a mask, split wave64",
        &words,
        WaveSize::Wave64,
        &ins,
        model,
        Options::default(),
    );
}

/// a and b: the float pairs in the first 32 lanes, `1 < 0` in the rest,
/// so one wave of 32 takes the `if` in some lanes and the other in none.
fn join_inputs() -> [Vec<u32>; 3] {
    let (fa, fb) = (floats(), floats().into_iter().rev().collect::<Vec<_>>());
    let pick = |v: &[u32], other: f32| -> Vec<u32> {
        (0..LANES)
            .map(|i| if i < 32 { v[i] } else { other.to_bits() })
            .collect()
    };
    [pick(&fa, 1.0), pick(&fb, 0.0), ints(121)]
}

#[test]
fn a_scalar_joined_from_divergent_paths_is_the_waves_on_the_gpu() {
    let ins = join_inputs();
    let model: Model = |_, _, _, i| {
        let [a, b, _] = join_inputs();
        let wave = i & !31;
        let any = (wave..wave + 32).any(|l| f(a[l]) < f(b[l]));
        Some(if any { 7 } else { 3 })
    };
    let taken = (0..32).filter(|&l| f(ins[0][l]) < f(ins[1][l])).count();
    assert!(taken > 0 && taken < 32, "the first wave diverges");
    check(
        "joined scalar",
        &joined_scalar_body(),
        WaveSize::Wave32,
        &ins,
        model,
        Options::default(),
    );
}

#[test]
fn a_scalar_joined_from_divergent_paths_is_the_split_waves_on_the_gpu() {
    // Lanes taking the `if` in both halves, and in the high half only.
    let only_high = || {
        let a = vec![0f32.to_bits(); LANES];
        let b = (0..LANES)
            .map(|l| if (40..44).contains(&l) { 1f32 } else { -1f32 }.to_bits())
            .collect();
        [a, b, ints(122)]
    };
    for (name, ins) in [("both halves", join_inputs()), ("high half", only_high())] {
        let any = (0..LANES).any(|l| f(ins[0][l]) < f(ins[1][l]));
        let want = if any { 7 } else { 3 };
        let model: Model = if want == 7 {
            |_, _, _, _| Some(7)
        } else {
            |_, _, _, _| Some(3)
        };
        check(
            &format!("joined scalar, split wave, {name}"),
            &joined_scalar_body64(),
            WaveSize::Wave64,
            &ins,
            model,
            Options::default(),
        );
    }
}

/// s8 = the console wave's index in a group of 32-lane waves (lane 0's
/// thread id over 32), and SCC = s8 is not 0.
fn wave_index_test(a: &mut Asm) {
    a.w(asm::vop1(op::V_READFIRSTLANE_B32, 8, v(0)))
        .w(asm::sop2(S_LSHR_B32, 8, 8, int(5)))
        .w(asm::sopc(op::S_CMP_LG_U32, 8, int(0)));
}

/// Wave 0 writes its a to LDS and waits at a barrier in its own branch;
/// wave 1 waits at another and then reads what wave 0 wrote (v5).
fn barrier_in_each_waves_branch() -> Vec<u32> {
    const V_SUBREV_NC_U32: u32 = 0x27;
    let mut a = Asm::new();
    wave_index_test(&mut a);
    a.branch(op::S_CBRANCH_SCC1, "other")
        .i(&ds(DS_WRITE_B32, 0, 1, 2, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .branch(op::S_BRANCH, "join")
        .label("other")
        .w(asm::sopp(S_BARRIER, 0))
        .w(asm::vop2(V_SUBREV_NC_U32, 6, LITERAL, 1))
        .w(128)
        .i(&ds(DS_READ_B32, 5, 6, 0, 0))
        .label("join");
    a.words()
}

/// Wave 1 ends at once; wave 0 passes its lanes' a on to the next lane
/// twice through LDS, with three barriers between the accesses (v5).
fn barriers_after_a_wave_ends() -> Vec<u32> {
    const V_ADD_NC_U32: u32 = 0x25;
    const V_AND_B32: u32 = 0x1b;
    let mut a = Asm::new();
    wave_index_test(&mut a);
    a.branch(op::S_CBRANCH_SCC1, "quit")
        .w(asm::vop2(V_ADD_NC_U32, 6, int(4), 1))
        .w(asm::vop2(V_AND_B32, 6, LITERAL, 6))
        .w(127)
        .i(&ds(DS_WRITE_B32, 0, 1, 2, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .i(&ds(DS_READ_B32, 5, 6, 0, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .i(&ds(DS_WRITE_B32, 0, 1, 5, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .i(&ds(DS_READ_B32, 5, 6, 0, 0))
        .branch(op::S_BRANCH, "done")
        .label("quit")
        .end()
        .label("done");
    a.words()
}

/// Thread 0 alone (an `if` on EXEC) writes its a to LDS and waits at a
/// barrier, which its whole wave runs; then every lane waits at another
/// and reads what thread 0 wrote (v5).
fn barrier_of_the_first_thread() -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 10, EXEC))
        .w(asm::vopc(op::V_CMPX_EQ_U32, int(0), 0))
        .branch(op::S_CBRANCH_EXECZ, "join")
        .i(&ds(DS_WRITE_B32, 0, 1, 2, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .label("join")
        .w(asm::sop1(op::S_MOV_B32, EXEC, 10))
        .w(asm::sopp(S_BARRIER, 0))
        .w(asm::vop1(op::V_MOV_B32, 6, int(0)))
        .i(&ds(DS_READ_B32, 5, 6, 0, 0));
    a.words()
}

/// The threads with an id below title dword 256 (s9, `v_cmpx_gt_u32`)
/// write their a to LDS and wait at a barrier, which their whole wave
/// runs; then every lane waits at another and reads thread 0's (v5).
fn barrier_below_a_count() -> Vec<u32> {
    const V_CMPX_GT_U32: u32 = 0xd4;
    let mut a = Asm::new();
    a.i(&asm::smem(S_LOAD_DWORD, 9, 0, 1024))
        .w(asm::sopp(op::S_WAITCNT, 0))
        .w(asm::sop1(op::S_MOV_B32, 10, EXEC))
        .w(asm::vopc(V_CMPX_GT_U32, 9, 0))
        .branch(op::S_CBRANCH_EXECZ, "join")
        .i(&ds(DS_WRITE_B32, 0, 1, 2, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .label("join")
        .w(asm::sop1(op::S_MOV_B32, EXEC, 10))
        .w(asm::sopp(S_BARRIER, 0))
        .w(asm::vop1(op::V_MOV_B32, 6, int(0)))
        .i(&ds(DS_READ_B32, 5, 6, 0, 0));
    a.words()
}

#[test]
fn a_barrier_lanes_below_a_count_reach_is_their_waves_on_the_gpu() {
    let t = ok(
        &compute(
            lanes_program(&barrier_below_a_count()),
            WaveSize::Wave32,
            64,
            512,
        ),
        Options::default(),
    );
    // Wave 0 has such a lane where the count passes 0, wave 1 where it
    // passes 32.
    assert!(
        t.source.contains("> 0u)") && t.source.contains("> 32u)"),
        "{}",
        t.source
    );
    let ins = || [ints(171), ints(172), ints(173)];
    for count in [5, 40, 64] {
        check_with(
            &format!("a barrier below a count of {count}"),
            &barrier_below_a_count(),
            WaveSize::Wave32,
            (&ins(), &[(256, count)]),
            |_, _, _, _| Some(ints(171)[0]),
            Options::default(),
        );
    }
}

#[test]
fn a_barrier_one_lane_reaches_is_its_whole_waves_on_the_gpu() {
    let ins = || [ints(161), ints(162), ints(163)];
    check(
        "a barrier of the first thread",
        &barrier_of_the_first_thread(),
        WaveSize::Wave32,
        &ins(),
        |_, _, _, _| Some(ints(161)[0]),
        Options::default(),
    );
}

#[test]
fn barriers_the_waves_reach_apart_count_as_the_consoles_on_the_gpu() {
    // A group of two 32-lane console waves, each a host wave of its own.
    let ins = || [ints(151), ints(152), ints(153)];
    let t = ok(
        &compute(
            lanes_program(&barrier_in_each_waves_branch()),
            WaveSize::Wave32,
            64,
            512,
        ),
        Options::default(),
    );
    assert!(t.source.contains("vi_bar_end();"), "{}", t.source);
    check(
        "a barrier in each wave's branch",
        &barrier_in_each_waves_branch(),
        WaveSize::Wave32,
        &ins(),
        |_, _, c, i| Some(if i < 32 { c } else { ints(151)[i - 32] }),
        Options::default(),
    );
    // The ended wave stores nothing: its v5 stays 0.
    check(
        "barriers after a wave ends",
        &barriers_after_a_wave_ends(),
        WaveSize::Wave32,
        &ins(),
        |_, _, _, i| Some(if i < 32 { ints(151)[(i + 2) % 32] } else { 0 }),
        Options::default(),
    );
}

#[test]
fn group_shared_memory_matches_the_console_on_the_gpu() {
    let mut a = Asm::new();
    a.i(&ds(DS_WRITE_B32, 0, 1, 2, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .w(asm::vop2(0x25, 6, int(4), 1))
        .w(asm::vop2(0x1b, 6, LITERAL, 6))
        .w(0xFF)
        .i(&ds(DS_READ_B32, 5, 6, 0, 0));
    let ins = || [ints(41), ints(42), ints(43)];
    check(
        "lds neighbour",
        &a.words(),
        WaveSize::Wave32,
        &ins(),
        |_, _, _, i| Some(ints(41)[(i + 1) % LANES]),
        Options::default(),
    );
}

/// Where bit 0 of title dword 256 is set, s10 (s[10:11] on a 64-lane
/// wave) gets the mask of the lanes with `3 < (a & 7)`, else dwords
/// 256-257 as data; v5 reads `read` after the join.
fn mask_or_data(wave64: bool, read: u32) -> Vec<u32> {
    const V_CMP_LT_U32: u32 = 0xc1;
    const S_BITCMP1_B32: u32 = 0x0d;
    let (load, mov) = if wave64 {
        (S_LOAD_DWORD + 1, op::S_MOV_B64)
    } else {
        (S_LOAD_DWORD, op::S_MOV_B32)
    };
    let mut a = Asm::new();
    a.i(&asm::smem(load, 8, 0, 1024))
        .w(asm::sopp(op::S_WAITCNT, 0))
        .w(asm::vop2(0x1b, 2, int(7), 2))
        .w(asm::vopc(V_CMP_LT_U32, int(3), 2))
        .w(asm::sopc(S_BITCMP1_B32, 8, int(0)))
        .branch(op::S_CBRANCH_SCC0, "data")
        .w(asm::sop1(mov, 10, VCC))
        .branch(op::S_BRANCH, "join")
        .label("data")
        .w(asm::sop1(mov, 10, 8))
        .label("join")
        .w(asm::vop1(op::V_MOV_B32, 5, read));
    a.words()
}

/// [`mask_or_data`]'s s10, tested against 0 (`s_cmp_lg_u32`) in the
/// lanes with `(b & 1) == 1`: v5 is 1 where the wave's s10 is not 0.
fn mask_or_data_tested() -> Vec<u32> {
    const S_CMP_LG_U32: u32 = 0x07;
    let mut a = Asm::new();
    a.i(&mask_or_data(false, 10))
        .w(asm::vop1(op::V_MOV_B32, 5, int(0)))
        .w(asm::vop2(0x1b, 3, int(1), 3))
        .w(asm::sop1(op::S_MOV_B32, 6, EXEC))
        .i(&asm::vop3(op::V_CMP_EQ_U32, 12, [int(1), v(3), 0]))
        .w(asm::sop2(0x0e, EXEC, EXEC, 12))
        .w(asm::sopc(S_CMP_LG_U32, 10, int(0)))
        .branch(op::S_CBRANCH_SCC0, "skip")
        .w(asm::vop1(op::V_MOV_B32, 5, int(1)))
        .label("skip")
        .w(asm::sop1(op::S_MOV_B32, EXEC, 6));
    a.words()
}

#[test]
fn a_mask_merged_with_data_tested_against_zero_is_the_waves_register_on_the_gpu() {
    // The lanes running the test are not all of the mask's: as a lane
    // mask, only the wave's register can decide it.
    let ins = || [ints(131), ints(132), ints(133)];
    let odd: Model = |_, b, _, _| Some(b & 1);
    for (word, model) in [(3, odd), (2, odd), (0, |_, _, _, _| Some(0))] {
        check_with(
            &format!("mask merged with data tested, dword {word}"),
            &mask_or_data_tested(),
            WaveSize::Wave32,
            (&ins(), &[(256, word), (257, 0)]),
            model,
            Options::default(),
        );
    }
}

/// The ballot of `3 < (a & 7)` over the 32 lanes from `first`.
fn above3_ballot(first: usize) -> u32 {
    (0..32)
        .filter(|&k| ints(131)[first + k] & 7 > 3)
        .map(|k| 1u32 << k)
        .sum()
}

#[test]
fn a_mask_merged_with_data_is_the_waves_register_on_the_gpu() {
    let ins = || [ints(131), ints(132), ints(133)];
    let runs: [(&str, bool, u32, u32, Model); 6] = [
        ("wave32 mask", false, 10, 3, |_, _, _, i| {
            Some(above3_ballot(i & !31))
        }),
        ("wave32 data", false, 10, 2, |_, _, _, _| Some(2)),
        ("split wave64 mask, low", true, 10, 3, |_, _, _, _| {
            Some(above3_ballot(0))
        }),
        ("split wave64 mask, high", true, 11, 3, |_, _, _, _| {
            Some(above3_ballot(32))
        }),
        ("split wave64 data, low", true, 10, 2, |_, _, _, _| Some(2)),
        ("split wave64 data, high", true, 11, 2, |_, _, _, _| {
            Some(0x1234_5678)
        }),
    ];
    for (name, wave64, read, word, model) in runs {
        let wave = if wave64 {
            WaveSize::Wave64
        } else {
            WaveSize::Wave32
        };
        check_with(
            &format!("mask merged with data, {name}"),
            &mask_or_data(wave64, read),
            wave,
            (&ins(), &[(256, word), (257, 0x1234_5678)]),
            model,
            Options::default(),
        );
    }
}

/// VCC is `3 < (a & 7)`; in an `if` of the lanes with `(b & 1) == odd`
/// it becomes `(a & 7) < 6`, which the compare clears in the lanes that
/// skip it; after the join v5 is each lane's bit of the wave's VCC.
fn vcc_joined(odd: i32) -> Vec<u32> {
    const V_CMP_LT_U32: u32 = 0xc1;
    const V_CMP_GT_U32: u32 = 0xc4;
    let mut a = Asm::new();
    a.w(asm::vop2(0x1b, 2, int(7), 2))
        .w(asm::vop2(0x1b, 3, int(1), 3))
        .w(asm::vop1(op::V_MOV_B32, 6, int(1)))
        .w(asm::vopc(V_CMP_LT_U32, int(3), 2))
        .i(&asm::vop3(op::V_CMP_EQ_U32, 8, [int(odd), v(3), 0]))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B32, 10, 8))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vopc(V_CMP_GT_U32, int(6), 2))
        .label("end")
        .w(asm::sop2(op::S_OR_B32, EXEC, EXEC, 10))
        .w(asm::vop2(op::V_CNDMASK_B32, 5, int(0), 6));
    a.words()
}

#[test]
fn a_mask_joined_from_divergent_paths_is_the_waves_register_on_the_gpu() {
    let ins = || [ints(141), ints(142), ints(143)];
    for wave in ints(142).chunks(32) {
        let odd = wave.iter().filter(|b| *b & 1 == 1).count();
        assert!(odd > 0 && odd < 32, "each wave diverges");
    }
    // Some lane of each wave is odd: the wave ran the `if`.
    let model: Model = |a, b, _, _| Some(u32::from(b & 1 == 1 && a & 7 < 6));
    check(
        "vcc joined, the if ran",
        &vcc_joined(1),
        WaveSize::Wave32,
        &ins(),
        model,
        Options::default(),
    );
    // No lane is 2: the wave skipped the `if` and kept its VCC.
    let model: Model = |a, _, _, _| Some(u32::from(a & 7 > 3));
    check(
        "vcc joined, the if skipped",
        &vcc_joined(2),
        WaveSize::Wave32,
        &ins(),
        model,
        Options::default(),
    );
}

/// The mask `m` of the lanes with `3 < (a & 7)` is saved (s10), and EXEC
/// narrowed to the others; a mask op on `m` (`s_and s12, s10, s10`) then
/// tests whether some lane of the wave, running or not, is in it, and on
/// that path `then` runs before v5 is set to 1 in the lanes EXEC holds.
fn mask_test_outside_exec(wave64: bool, then: u32) -> Vec<u32> {
    const V_CMP_LT_U32: u32 = 0xc1;
    let (mov, and, andn2) = if wave64 {
        (op::S_MOV_B64, op::S_AND_B64, op::S_ANDN2_B64)
    } else {
        (op::S_MOV_B32, 0x0e, 0x14)
    };
    let mut a = Asm::new();
    a.w(asm::vop2(0x1b, 2, int(7), 2))
        .w(asm::vop1(op::V_MOV_B32, 5, int(0)))
        .w(asm::sop1(mov, 6, EXEC))
        .w(asm::vopc(V_CMP_LT_U32, int(3), 2))
        .w(asm::sop1(mov, 10, VCC))
        .w(asm::sop2(andn2, EXEC, EXEC, 10))
        .w(asm::sop2(and, 12, 10, 10))
        .branch(op::S_CBRANCH_SCC0, "skip")
        .w(then)
        .w(asm::vop1(op::V_MOV_B32, 5, int(1)))
        .label("skip")
        .w(asm::sop1(mov, EXEC, 6));
    a.words()
}

#[test]
fn a_mask_test_of_lanes_outside_exec_matches_the_console_where_its_path_drops_the_others() {
    // The path sets EXEC to the mask's lanes first: the lanes running
    // with their bit clear never run it, so each lane goes by its own bit.
    let model: Model = |a, _, _, _| Some(u32::from(a & 7 > 3));
    let ins = || [ints(121), ints(122), ints(123)];
    for (name, wave, wave64) in [
        ("mask test outside exec, wave32", WaveSize::Wave32, false),
        (
            "mask test outside exec, split wave64",
            WaveSize::Wave64,
            true,
        ),
    ] {
        let mov = if wave64 { op::S_MOV_B64 } else { op::S_MOV_B32 };
        let body = mask_test_outside_exec(wave64, asm::sop1(mov, EXEC, 10));
        check(name, &body, wave, &ins(), model, Options::default());
    }
}

#[test]
fn a_mask_test_of_lanes_outside_exec_is_refused_where_its_path_keeps_the_others() {
    // A vector op first runs in the lanes EXEC holds, whose own bit is
    // clear: no host lane can know the wave's choice.
    let nop = asm::vop1(op::V_MOV_B32, 7, int(0));
    for (wave, wave64) in [(WaveSize::Wave32, false), (WaveSize::Wave64, true)] {
        let p = compute(
            lanes_program(&mask_test_outside_exec(wave64, nop)),
            wave,
            64,
            0,
        );
        let r = translate(&p, Signatures::default(), &Options::default());
        assert!(
            matches!(
                r,
                Err(super::Refusal::Structure(
                    crate::structure::StructureError::MaskTestOutside(_)
                ))
            ),
            "{r:?}"
        );
    }
}

mod outside;

mod spill;

/// `v<code> v5, v2, v3, v4` in VOP3 with `op_sel` bits `sel` (sources
/// 0-2, then the destination) and `clamp`.
fn vop3_modified(code: u32, sel: u32, clamp: bool) -> [u32; 2] {
    let [w0, w1] = asm::vop3(code, 5, [v(2), v(3), v(4)]);
    [w0 | (sel & 0xF) << 11 | u32::from(clamp) << 15, w1]
}

/// The product of the 16-bit halves of `a` and `b` that `sel` picks
/// (bit 0 the high half of `a`, bit 1 of `b`), zero or sign extended.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the model takes 16-bit halves, as the hardware does"
)]
fn half_product(a: u32, b: u32, sel: u32, signed: bool) -> i64 {
    let half = |x: u32, high: bool| (if high { x >> 16 } else { x }) as u16;
    let (x, y) = (half(a, sel & 1 != 0), half(b, sel & 2 != 0));
    if signed {
        i64::from(x.cast_signed()) * i64::from(y.cast_signed())
    } else {
        i64::from(x) * i64::from(y)
    }
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the models wrap or saturate to 32 bits, as the hardware does"
)]
fn sixteen_bit_multiply_adds_match_the_console_on_the_gpu() {
    const V_MAD_U32_U16: u32 = 0x373;
    const V_MAD_I32_I16: u32 = 0x375;
    let ins = || [ints(61), ints(62), ints(63)];
    valu(
        "v_mad_u32_u16",
        &vop3_modified(V_MAD_U32_U16, 0, false),
        &ins(),
        |a, b, c, _| Some((half_product(a, b, 0, false) + i64::from(c)) as u32),
    );
    valu(
        "v_mad_u32_u16 op_sel high, low",
        &vop3_modified(V_MAD_U32_U16, 1, false),
        &ins(),
        |a, b, c, _| Some((half_product(a, b, 1, false) + i64::from(c)) as u32),
    );
    valu(
        "v_mad_u32_u16 clamp, op_sel low, high",
        &vop3_modified(V_MAD_U32_U16, 2, true),
        &ins(),
        |a, b, c, _| {
            let sum = half_product(a, b, 2, false) + i64::from(c);
            Some(sum.min(i64::from(u32::MAX)) as u32)
        },
    );
    valu(
        "v_mad_i32_i16 op_sel high, high",
        &vop3_modified(V_MAD_I32_I16, 3, false),
        &ins(),
        |a, b, c, _| {
            let sum = half_product(a, b, 3, true) + i64::from(c.cast_signed());
            Some(sum as u32)
        },
    );
    valu(
        "v_mad_i32_i16 clamp",
        &vop3_modified(V_MAD_I32_I16, 0, true),
        &ins(),
        |a, b, c, _| {
            let sum = half_product(a, b, 0, true) + i64::from(c.cast_signed());
            Some((sum.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32).cast_unsigned())
        },
    );
}

/// The 65-bit sum `a * b + (c << 32 | c)` of `v_mad_u64_u32 v[5:6],
/// vcc, v2, v3, v[4:5]` (v5 holds c), or with `signed` the signed
/// product's sum modulo 2^64.
fn mad_64(a: u32, b: u32, c: u32, signed: bool) -> u128 {
    let c64 = u128::from(u64::from(c) << 32 | u64::from(c));
    if signed {
        let p = i64::from(a.cast_signed()) * i64::from(b.cast_signed());
        (u128::from(p.cast_unsigned()) + c64) & u128::from(u64::MAX)
    } else {
        u128::from(a) * u128::from(b) + c64
    }
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the models take dwords of the sum, as the hardware does"
)]
fn sixty_four_bit_multiply_adds_match_the_console_on_the_gpu() {
    const V_MAD_U64_U32: u32 = 0x176;
    const V_MAD_I64_I32: u32 = 0x177;
    let ins = || [ints(64), ints(65), ints(66)];
    // v4 = c too, so source 2 is v[4:5] = c << 32 | c.
    let mad = |code: u32| {
        let [w0, w1] = asm::vop3(code, 5, [v(2), v(3), v(4)]);
        let mut a = Asm::new();
        a.w(asm::vop1(op::V_MOV_B32, 4, v(5)))
            .i(&[w0 | VCC << 8, w1])
            .w(asm::vop1(op::V_MOV_B32, 7, int(1)));
        a
    };
    let low = mad(V_MAD_U64_U32);
    valu("v_mad_u64_u32 low", &low.words(), &ins(), |a, b, c, _| {
        Some(mad_64(a, b, c, false) as u32)
    });
    let mut high = mad(V_MAD_U64_U32);
    high.w(asm::vop1(op::V_MOV_B32, 5, v(6)));
    valu("v_mad_u64_u32 high", &high.words(), &ins(), |a, b, c, _| {
        Some((mad_64(a, b, c, false) >> 32) as u32)
    });
    let mut carry = mad(V_MAD_U64_U32);
    carry.w(asm::vop2(op::V_CNDMASK_B32, 5, int(0), 7));
    valu(
        "v_mad_u64_u32 carry",
        &carry.words(),
        &ins(),
        |a, b, c, _| Some((mad_64(a, b, c, false) >> 64) as u32),
    );
    let mut signed = mad(V_MAD_I64_I32);
    signed.w(asm::vop2(0x25, 5, v(5), 6));
    valu("v_mad_i64_i32", &signed.words(), &ins(), |a, b, c, _| {
        let s = mad_64(a, b, c, true);
        Some((s as u32).wrapping_add((s >> 32) as u32))
    });
}

/// A 32-lane compute program of 64 threads with four user SGPRs whose
/// root parameters lie in the spill table: a root descriptor at user-data
/// dword 16 and three root constants at 18. Its code takes the table's
/// address from s[0:1] (masked to 40 bits), loads the descriptor's
/// address and constant 1 from the table, and adds the constant to each
/// lane's dword of title memory.
fn spilled_user_data_program() -> NativeProgram {
    use crate::container::{ComputeIo, RootKind, RootParam};
    const S_AND_B32: u32 = 0x0e;
    const S_LOAD_DWORDX2: u32 = 0x01;
    let mut a = Asm::new();
    a.w(asm::sop2(S_AND_B32, 3, 1, LITERAL))
        .w(0xFF)
        .w(asm::sop1(op::S_MOV_B32, 2, 0))
        .i(&asm::smem(S_LOAD_DWORDX2, 8, 2, 0))
        .i(&asm::smem(S_LOAD_DWORD, 10, 2, 0xC))
        .w(asm::vop2(V_LSHLREV_B32, 1, int(2), 0))
        .i(&super::tests::global_load(2, 1, 8, 0))
        .w(asm::vop2(0x25, 5, 10, 2))
        .i(&super::tests::global_store(1, 5, 8, 768))
        .end();
    let param = |kind, sgprs, user_data, slot| RootParam {
        kind,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave: WaveSize::Wave32,
        code: a.words(),
        vgprs: 8,
        sgprs: Some(16),
        lds_bytes: Some(0),
        user_data: vec![
            param(RootKind::Descriptor, 2, 16, 0),
            param(RootKind::Constants, 3, 18, 1),
        ],
        resources: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 4 << 1,
            threads: [64, 1, 1],
        }),
    }
}

#[test]
fn root_arguments_in_the_spill_table_match_the_console_on_the_gpu() {
    use super::interface::UserSource;
    let p = spilled_user_data_program();
    let t = ok(&p, Options::default());
    // The spilled dwords take b0 dwords past the four user SGPRs.
    let user: Vec<(u8, UserSource)> = t
        .interface
        .user_data
        .iter()
        .map(|u| (u.dword, u.source))
        .collect();
    assert_eq!(
        user,
        vec![
            (
                4,
                UserSource::Address {
                    parameter: 0,
                    high: false
                }
            ),
            (
                5,
                UserSource::Address {
                    parameter: 0,
                    high: true
                }
            ),
            (
                6,
                UserSource::Constant {
                    parameter: 1,
                    offset: 1
                }
            ),
        ]
    );
    let Some(host) = host() else {
        eprintln!("spill table: no GPU host; skipped");
        return;
    };
    let Some(dxil) = compile(&t) else {
        eprintln!("spill table: no DXC; skipped");
        return;
    };
    let ins = ints(101);
    let mut memory = vec![0u32; TITLE_BYTES / 4];
    memory[..LANES].copy_from_slice(&ins);
    let mut h = host
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ran = h.run(&dxil, &[0, 0, 0, 0, TITLE_BASE, 0, 77], &mut memory, 1);
    assert!(ran.is_ok(), "{ran:?}");
    for (i, &a) in ins.iter().enumerate() {
        assert_eq!(
            memory[192 + i],
            a.wrapping_add(77),
            "lane {i}\n{}",
            t.source
        );
    }
}

const GLOBAL_ATOMIC_CMPSWAP: u32 = 0x31;
const GLOBAL_ATOMIC_ADD: u32 = 0x32;
const GLOBAL_ATOMIC_FMIN: u32 = 0x3f;
const GLOBAL_ATOMIC_FMAX: u32 = 0x40;
/// The title memory dword the atomic tests' lanes start at (byte 1024).
const ATOMIC_DWORD: usize = 256;

/// The console's float atomic minimum or maximum of memory `m` and data
/// `d` (IEEE `minNum`/`maxNum`): a NaN gives the other, two NaNs a quiet
/// NaN, and -0 is below +0.
fn float_atomic(m: u32, d: u32, most: bool) -> u32 {
    let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
    if nan(d) {
        return if nan(m) { m | 0x40_0000 } else { m };
    }
    if nan(m) {
        return d;
    }
    let order = |x: u32| if x >> 31 != 0 { !x } else { x | 0x8000_0000 };
    if (order(d) > order(m)) == most && d != m {
        d
    } else {
        m
    }
}

/// Floats with their opposite signs every third lane, and two signaling
/// NaNs: what memory holds before the float atomics.
fn atomic_memory() -> Vec<u32> {
    let mut m: Vec<u32> = floats()
        .iter()
        .zip(floats().iter().rev())
        .enumerate()
        .map(|(i, (&a, &r))| if i % 3 == 0 { a ^ 0x8000_0000 } else { r })
        .collect();
    m[7] = 0x7F80_0001;
    m[11] = 0xFFA0_0000;
    m
}

/// `global_atomic_<code>` of a into lane `i`'s dword (lanes `i` and
/// `i ^ 1` share one where `pairs`), then the dword read back through a
/// maximum with NaN (which leaves it as it is) into v5.
fn float_atomic_body(code: u32, pairs: bool) -> Vec<u32> {
    let mut a = Asm::new();
    if pairs {
        a.w(asm::vop2(0x16, 7, int(1), 0))
            .w(asm::vop2(V_LSHLREV_B32, 7, int(2), 7));
    } else {
        a.w(asm::vop1(op::V_MOV_B32, 7, v(1)));
    }
    let off = u32::try_from(ATOMIC_DWORD * 4).unwrap_or(0);
    a.i(&global_atomic(code, (0, false), 7, 2, (0, off)))
        .w(asm::vop1(op::V_MOV_B32, 6, LITERAL))
        .w(0x7FC0_0000)
        .i(&global_atomic(
            GLOBAL_ATOMIC_FMAX,
            (5, true),
            7,
            6,
            (0, off),
        ));
    a.words()
}

fn memory_presets(values: &[u32]) -> Vec<(usize, u32)> {
    values
        .iter()
        .enumerate()
        .map(|(i, &x)| (ATOMIC_DWORD + i, x))
        .collect()
}

#[test]
fn global_float_atomics_match_the_console_on_the_gpu() {
    let ins = [floats(), ints(71), ints(72)];
    let more = memory_presets(&atomic_memory());
    let off = u32::try_from(ATOMIC_DWORD * 4).unwrap_or(0);
    // With GLC the old value returns.
    let body = global_atomic(GLOBAL_ATOMIC_FMAX, (5, true), 1, 2, (0, off));
    check_bits(
        "global_atomic_fmax returns",
        &body,
        (&ins, &more),
        |_, _, _, i| Some(atomic_memory()[i]),
    );
    check_bits(
        "global_atomic_fmax",
        &float_atomic_body(GLOBAL_ATOMIC_FMAX, false),
        (&ins, &more),
        |a, _, _, i| Some(float_atomic(atomic_memory()[i], a, true)),
    );
    check_bits(
        "global_atomic_fmin",
        &float_atomic_body(GLOBAL_ATOMIC_FMIN, false),
        (&ins, &more),
        |a, _, _, i| Some(float_atomic(atomic_memory()[i], a, false)),
    );
    // Two lanes of a pair race on one dword: the result is both maxima.
    let pair_memory: Vec<u32> = (0..LANES / 2).map(|k| atomic_memory()[2 * k]).collect();
    let more = memory_presets(&pair_memory);
    for (name, code, most) in [
        (
            "global_atomic_fmax, two lanes a dword",
            GLOBAL_ATOMIC_FMAX,
            true,
        ),
        (
            "global_atomic_fmin, two lanes a dword",
            GLOBAL_ATOMIC_FMIN,
            false,
        ),
    ] {
        let model: Model = if most {
            |_, _, _, i| {
                let (f, m) = (floats(), atomic_memory()[i & !1]);
                Some(float_atomic(
                    float_atomic(m, f[i & !1], true),
                    f[i | 1],
                    true,
                ))
            }
        } else {
            |_, _, _, i| {
                let (f, m) = (floats(), atomic_memory()[i & !1]);
                Some(float_atomic(
                    float_atomic(m, f[i & !1], false),
                    f[i | 1],
                    false,
                ))
            }
        };
        check_bits(name, &float_atomic_body(code, true), (&ins, &more), model);
    }
}

#[test]
fn global_integer_atomics_match_the_console_on_the_gpu() {
    let ins = [ints(81), ints(82), ints(83)];
    let off = u32::try_from(ATOMIC_DWORD * 4).unwrap_or(0);
    let memory: Vec<u32> = (0..LANES)
        .map(|i| if i % 2 == 0 { ins[1][i] } else { ins[2][i] })
        .collect();
    let more = memory_presets(&memory);
    let mut add = Asm::new();
    add.i(&global_atomic(GLOBAL_ATOMIC_ADD, (5, true), 1, 2, (0, off)))
        .i(&global_atomic(GLOBAL_ATOMIC_ADD, (6, true), 1, 2, (0, off)))
        .w(asm::vop2(0x25, 5, v(5), 6));
    // v5 = the old value plus the value after the first add.
    check_bits(
        "global_atomic_add",
        &add.words(),
        (&ins, &more),
        |a, b, c, i| {
            let old = if i % 2 == 0 { b } else { c };
            Some(old.wrapping_add(old.wrapping_add(a)))
        },
    );
    // v[2:3] = (a, b): where memory holds b (the even lanes), a
    // replaces it; the old value returns.
    let mut cmp = Asm::new();
    cmp.i(&global_atomic(
        GLOBAL_ATOMIC_CMPSWAP,
        (5, true),
        1,
        2,
        (0, off),
    ))
    .w(asm::vop1(op::V_MOV_B32, 6, int(0)))
    .i(&global_atomic(GLOBAL_ATOMIC_ADD, (6, true), 1, 6, (0, off)))
    .w(asm::vop2(0x25, 5, v(5), 6));
    check_bits(
        "global_atomic_cmpswap",
        &cmp.words(),
        (&ins, &more),
        |a, b, c, i| {
            let old = if i % 2 == 0 { b } else { c };
            Some(old.wrapping_add(if old == b { a } else { old }))
        },
    );
}

/// Writes a to the lane's LDS dword, then reads it with the DS op `code`
/// into v5 (which holds c) at the byte the low bits of b pick: `unit`
/// bytes apart.
fn lds_half_read(code: u32, unit: u32) -> Vec<u32> {
    let mut a = Asm::new();
    a.i(&ds(DS_WRITE_B32, 0, 1, 2, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .w(asm::vop2(0x1b, 6, int(if unit == 1 { 3 } else { 1 }), 3));
    if unit == 2 {
        a.w(asm::vop2(V_LSHLREV_B32, 6, int(1), 6));
    }
    a.w(asm::vop2(0x25, 6, v(6), 1)).i(&ds(code, 5, 6, 0, 0));
    a.words()
}

/// The byte (`unit` 1, sign extended where `signed`) or short of `a` the
/// low bits of `b` pick, as 16 bits, merged into the low or high half of
/// `c`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the model takes bytes and halves, as the hardware does"
)]
fn lds_half(a: u32, b: u32, c: u32, (unit, signed, high): (u32, bool, bool)) -> u32 {
    let shift = 8 * unit * (b & if unit == 1 { 3 } else { 1 });
    let value = a >> shift;
    let half = match (unit, signed) {
        (1, true) => u32::from(i16::from((value as u8).cast_signed()).cast_unsigned()),
        (1, false) => value & 0xFF,
        _ => value & 0xFFFF,
    };
    if high {
        (c & 0xFFFF) | half << 16
    } else {
        (c & 0xFFFF_0000) | half
    }
}

#[test]
fn lds_reads_into_a_16_bit_half_match_the_console_on_the_gpu() {
    let ins = [ints(91), ints(92), ints(93)];
    let reads: [(&str, u32, Model); 6] = [
        ("ds_read_u8_d16", 0xa2, |a, b, c, _| {
            Some(lds_half(a, b, c, (1, false, false)))
        }),
        ("ds_read_u8_d16_hi", 0xa3, |a, b, c, _| {
            Some(lds_half(a, b, c, (1, false, true)))
        }),
        ("ds_read_i8_d16", 0xa4, |a, b, c, _| {
            Some(lds_half(a, b, c, (1, true, false)))
        }),
        ("ds_read_i8_d16_hi", 0xa5, |a, b, c, _| {
            Some(lds_half(a, b, c, (1, true, true)))
        }),
        ("ds_read_u16_d16", 0xa6, |a, b, c, _| {
            Some(lds_half(a, b, c, (2, false, false)))
        }),
        ("ds_read_u16_d16_hi", 0xa7, |a, b, c, _| {
            Some(lds_half(a, b, c, (2, false, true)))
        }),
    ];
    for (name, code, model) in reads {
        let unit = if name.contains("16_d16") { 2 } else { 1 };
        check_bits(name, &lds_half_read(code, unit), (&ins, &[]), model);
    }
}

/// Writes c to the lane's LDS dword, then the high half of a with the DS
/// op `code` at the byte the low bits of b pick (`unit` bytes apart), and
/// reads the dword back into v5.
fn lds_high_half_write(code: u32, unit: u32) -> Vec<u32> {
    let mut a = Asm::new();
    a.i(&ds(DS_WRITE_B32, 0, 1, 4, 0))
        .w(asm::vop2(0x1b, 6, int(if unit == 1 { 3 } else { 1 }), 3));
    if unit == 2 {
        a.w(asm::vop2(V_LSHLREV_B32, 6, int(1), 6));
    }
    a.w(asm::vop2(0x25, 6, v(6), 1))
        .i(&ds(code, 0, 6, 2, 0))
        .i(&ds(DS_READ_B32, 5, 1, 0, 0));
    a.words()
}

#[test]
fn lds_writes_of_a_high_half_match_the_console_on_the_gpu() {
    let ins = [ints(94), ints(95), ints(96)];
    let model8: Model = |a, b, c, _| {
        let shift = 8 * (b & 3);
        Some(c & !(0xFF << shift) | (a >> 16 & 0xFF) << shift)
    };
    let model16: Model = |a, b, c, _| {
        let shift = 16 * (b & 1);
        Some(c & !(0xFFFF << shift) | (a >> 16) << shift)
    };
    check_bits(
        "ds_write_b8_d16_hi",
        &lds_high_half_write(0xa0, 1),
        (&ins, &[]),
        model8,
    );
    check_bits(
        "ds_write_b16_d16_hi",
        &lds_high_half_write(0xa1, 2),
        (&ins, &[]),
        model16,
    );
}
