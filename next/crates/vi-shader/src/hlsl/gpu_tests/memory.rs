//! Memory the console reaches in ways the host has no instruction for,
//! on the GPU against the console's model: root arguments a compute
//! program loads from its spill table, global atomics (float minimum and
//! maximum by compare-and-swap, bit for bit with NaNs and signed zeros,
//! and with lanes racing on a dword), and LDS reads and writes of 16-bit
//! halves.

use super::{LANES, Model, check_bits, floats, ints};
use crate::asm::{self, Asm, LITERAL, int, op, v};
use crate::container::{HwStage, NativeProgram, StageIo};
use crate::hlsl::Options;
use crate::hlsl::gpu_host::{TITLE_BASE, TITLE_BYTES, host};
use crate::hlsl::tests::{
    DS_READ_B32, DS_WRITE_B32, S_BARRIER, S_LOAD_DWORD, V_LSHLREV_B32, compile, ds, global_atomic,
    ok,
};
use crate::isa::WaveSize;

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
        .i(&crate::hlsl::tests::global_load(2, 1, 8, 0))
        .w(asm::vop2(0x25, 5, 10, 2))
        .i(&crate::hlsl::tests::global_store(1, 5, 8, 768))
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
    use crate::hlsl::UserSource;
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
