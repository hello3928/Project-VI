//! Multiply-adds of 16-bit sources into 32 bits (`v_mad_u32_u16`,
//! `v_mad_i32_i16`) and of 32-bit sources into 64 (`v_mad_u64_u32`,
//! `v_mad_i64_i32`), with every `op_sel` choice of halves, `clamp` and the
//! carry out, on the GPU against a wider model of the console's result.

use super::{ints, valu};
use crate::asm::{self, Asm, VCC, int, op, v};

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
