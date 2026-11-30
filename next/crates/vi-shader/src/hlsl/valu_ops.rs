//! The vector ALU op table: each op's result and source types and its
//! expression (`{0}`-`{2}` the sources, read as their types), and the ops
//! that need more than one expression (selects, carries, mixed precision,
//! packed halves).
//!
//! Float semantics follow the console where HLSL can say it: DX9-style
//! "legacy" multiplies make 0 × anything 0; min and max return the other
//! operand for a NaN; float to integer conversions saturate and send NaN
//! to 0; `v_sin`/`v_cos` take revolutions. f16 arithmetic runs in f32 and
//! rounds once, which is exact for sums, differences and products.

use super::Refusal;
use super::emit::{Cx, OpOut};
use super::valu::{self, V, mask_source, raw_source, source, write};

/// A source or result type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Ty {
    U32,
    I32,
    F32,
    F16,
    U16,
    I16,
    U64,
    F64,
}

/// One op: result type, source types and expression.
pub(super) struct Rule {
    pub res: Ty,
    pub src: &'static [Ty],
    pub expr: &'static str,
}

use Ty::{F16, F32, F64, I16, I32, U16, U32, U64};

const F1: &[Ty] = &[F32];
const F2: &[Ty] = &[F32, F32];
const F3: &[Ty] = &[F32, F32, F32];
const H1: &[Ty] = &[F16];
const H2: &[Ty] = &[F16, F16];
const H3: &[Ty] = &[F16, F16, F16];
const U1: &[Ty] = &[U32];
const U2: &[Ty] = &[U32, U32];
const U3: &[Ty] = &[U32, U32, U32];
const I2: &[Ty] = &[I32, I32];
const I3: &[Ty] = &[I32, I32, I32];
const S2: &[Ty] = &[U16, U16];
const D2: &[Ty] = &[F64, F64];

/// Ops of one expression: name, result, sources, expression.
const RULES: &[(&str, Ty, &[Ty], &str)] = &[
    ("v_mov_b32", U32, U1, "{0}"),
    ("v_not_b32", U32, U1, "~{0}"),
    ("v_bfrev_b32", U32, U1, "reversebits({0})"),
    ("v_ffbl_b32", U32, U1, "firstbitlow({0})"),
    ("v_ffbh_u32", U32, U1, "vi_clz({0})"),
    ("v_ffbh_i32", U32, U1, "vi_cls({0})"),
    ("v_bcnt_u32_b32", U32, U2, "countbits({0}) + {1}"),
    ("v_and_b32", U32, U2, "{0} & {1}"),
    ("v_or_b32", U32, U2, "{0} | {1}"),
    ("v_xor_b32", U32, U2, "{0} ^ {1}"),
    ("v_xnor_b32", U32, U2, "~({0} ^ {1})"),
    ("v_or3_b32", U32, U3, "{0} | {1} | {2}"),
    ("v_xor3_b32", U32, U3, "{0} ^ {1} ^ {2}"),
    ("v_and_or_b32", U32, U3, "({0} & {1}) | {2}"),
    ("v_lshl_or_b32", U32, U3, "({0} << ({1} & 31u)) | {2}"),
    ("v_lshl_add_u32", U32, U3, "({0} << ({1} & 31u)) + {2}"),
    ("v_add_lshl_u32", U32, U3, "({0} + {1}) << ({2} & 31u)"),
    ("v_add3_u32", U32, U3, "{0} + {1} + {2}"),
    ("v_xad_u32", U32, U3, "({0} ^ {1}) + {2}"),
    ("v_lshlrev_b32", U32, U2, "{1} << ({0} & 31u)"),
    ("v_lshrrev_b32", U32, U2, "{1} >> ({0} & 31u)"),
    (
        "v_ashrrev_i32",
        U32,
        U2,
        "asuint(asint({1}) >> ({0} & 31u))",
    ),
    ("v_add_nc_u32", U32, U2, "{0} + {1}"),
    ("v_sub_nc_u32", U32, U2, "{0} - {1}"),
    ("v_subrev_nc_u32", U32, U2, "{1} - {0}"),
    ("v_mul_lo_u32", U32, U2, "{0} * {1}"),
    (
        "v_mul_hi_u32",
        U32,
        U2,
        "(uint)(((uint64_t){0} * {1}) >> 32)",
    ),
    (
        "v_mul_hi_i32",
        U32,
        U2,
        "(uint)((uint64_t)((int64_t)asint({0}) * asint({1})) >> 32)",
    ),
    (
        "v_mul_u32_u24",
        U32,
        U2,
        "({0} & 0xFFFFFFu) * ({1} & 0xFFFFFFu)",
    ),
    (
        "v_mul_hi_u32_u24",
        U32,
        U2,
        "(uint)(((uint64_t)({0} & 0xFFFFFFu) * ({1} & 0xFFFFFFu)) >> 32)",
    ),
    (
        "v_mul_i32_i24",
        U32,
        U2,
        "asuint(vi_i24({0}) * vi_i24({1}))",
    ),
    (
        "v_mul_hi_i32_i24",
        U32,
        U2,
        "(uint)((uint64_t)((int64_t)vi_i24({0}) * vi_i24({1})) >> 32)",
    ),
    (
        "v_mad_u32_u24",
        U32,
        U3,
        "({0} & 0xFFFFFFu) * ({1} & 0xFFFFFFu) + {2}",
    ),
    (
        "v_mad_i32_i24",
        U32,
        U3,
        "asuint(vi_i24({0}) * vi_i24({1})) + {2}",
    ),
    ("v_min_u32", U32, U2, "min({0}, {1})"),
    ("v_max_u32", U32, U2, "max({0}, {1})"),
    ("v_min3_u32", U32, U3, "min({0}, min({1}, {2}))"),
    ("v_max3_u32", U32, U3, "max({0}, max({1}, {2}))"),
    (
        "v_med3_u32",
        U32,
        U3,
        "max(min({0}, {1}), min(max({0}, {1}), {2}))",
    ),
    ("v_min_i32", I32, I2, "min({0}, {1})"),
    ("v_max_i32", I32, I2, "max({0}, {1})"),
    ("v_min3_i32", I32, I3, "min({0}, min({1}, {2}))"),
    ("v_max3_i32", I32, I3, "max({0}, max({1}, {2}))"),
    (
        "v_med3_i32",
        I32,
        I3,
        "max(min({0}, {1}), min(max({0}, {1}), {2}))",
    ),
    (
        "v_bfe_u32",
        U32,
        U3,
        "vi_bfe_u32({0}, {1} & 31u, {2} & 31u)",
    ),
    (
        "v_bfe_i32",
        U32,
        U3,
        "vi_bfe_i32({0}, {1} & 31u, {2} & 31u)",
    ),
    ("v_bfi_b32", U32, U3, "({0} & {1}) | (~{0} & {2})"),
    (
        "v_bfm_b32",
        U32,
        U2,
        "((1u << ({0} & 31u)) - 1u) << ({1} & 31u)",
    ),
    (
        "v_alignbit_b32",
        U32,
        U3,
        "(uint)((((uint64_t){0} << 32) | {1}) >> ({2} & 31u))",
    ),
    (
        "v_alignbyte_b32",
        U32,
        U3,
        "(uint)((((uint64_t){0} << 32) | {1}) >> (8u * ({2} & 3u)))",
    ),
    ("v_perm_b32", U32, U3, "vi_perm({0}, {1}, {2})"),
    ("v_lshlrev_b64", U64, &[U32, U64], "{1} << ({0} & 63u)"),
    ("v_lshrrev_b64", U64, &[U32, U64], "{1} >> ({0} & 63u)"),
    (
        "v_ashrrev_i64",
        U64,
        &[U32, U64],
        "(uint64_t)((int64_t){1} >> ({0} & 63u))",
    ),
    ("v_add_f32", F32, F2, "{0} + {1}"),
    ("v_sub_f32", F32, F2, "{0} - {1}"),
    ("v_subrev_f32", F32, F2, "{1} - {0}"),
    ("v_mul_f32", F32, F2, "{0} * {1}"),
    ("v_mul_legacy_f32", F32, F2, "vi_mul_legacy({0}, {1})"),
    ("v_max_f32", F32, F2, "max({0}, {1})"),
    ("v_min_f32", F32, F2, "min({0}, {1})"),
    ("v_max3_f32", F32, F3, "max({0}, max({1}, {2}))"),
    ("v_min3_f32", F32, F3, "min({0}, min({1}, {2}))"),
    ("v_med3_f32", F32, F3, "vi_med3({0}, {1}, {2})"),
    ("v_fma_f32", F32, F3, "mad({0}, {1}, {2})"),
    ("v_fmac_f32", F32, F3, "mad({0}, {1}, {2})"),
    ("v_fmaak_f32", F32, F3, "mad({0}, {1}, {2})"),
    ("v_fmamk_f32", F32, F3, "mad({0}, {1}, {2})"),
    ("v_mad_f32", F32, F3, "mad({0}, {1}, {2})"),
    ("v_mac_f32", F32, F3, "mad({0}, {1}, {2})"),
    ("v_madak_f32", F32, F3, "mad({0}, {1}, {2})"),
    ("v_madmk_f32", F32, F3, "mad({0}, {1}, {2})"),
    ("v_mad_legacy_f32", F32, F3, "vi_mul_legacy({0}, {1}) + {2}"),
    ("v_mac_legacy_f32", F32, F3, "vi_mul_legacy({0}, {1}) + {2}"),
    ("v_fma_legacy_f32", F32, F3, "vi_mul_legacy({0}, {1}) + {2}"),
    (
        "v_fmac_legacy_f32",
        F32,
        F3,
        "vi_mul_legacy({0}, {1}) + {2}",
    ),
    ("v_rcp_f32", F32, F1, "(1.0f / {0})"),
    ("v_rcp_iflag_f32", F32, F1, "(1.0f / {0})"),
    ("v_rsq_f32", F32, F1, "rsqrt({0})"),
    ("v_sqrt_f32", F32, F1, "sqrt({0})"),
    ("v_exp_f32", F32, F1, "exp2({0})"),
    ("v_log_f32", F32, F1, "log2({0})"),
    ("v_sin_f32", F32, F1, "sin({0} * 6.28318548f)"),
    ("v_cos_f32", F32, F1, "cos({0} * 6.28318548f)"),
    ("v_fract_f32", F32, F1, "vi_fract({0})"),
    ("v_trunc_f32", F32, F1, "trunc({0})"),
    ("v_floor_f32", F32, F1, "floor({0})"),
    ("v_ceil_f32", F32, F1, "ceil({0})"),
    ("v_rndne_f32", F32, F1, "round({0})"),
    ("v_ldexp_f32", F32, &[F32, I32], "ldexp({0}, (float){1})"),
    ("v_cubeid_f32", F32, F3, "vi_cubeid({0}, {1}, {2})"),
    ("v_cubesc_f32", F32, F3, "vi_cubesc({0}, {1}, {2})"),
    ("v_cubetc_f32", F32, F3, "vi_cubetc({0}, {1}, {2})"),
    ("v_cubema_f32", F32, F3, "vi_cubema({0}, {1}, {2})"),
    ("v_cvt_f32_u32", F32, U1, "(float)({0})"),
    ("v_cvt_f32_i32", F32, &[I32], "(float)({0})"),
    ("v_cvt_u32_f32", U32, F1, "vi_f2u({0})"),
    ("v_cvt_i32_f32", U32, F1, "vi_f2i({0})"),
    ("v_cvt_flr_i32_f32", U32, F1, "vi_f2i(floor({0}))"),
    ("v_cvt_rpi_i32_f32", U32, F1, "vi_f2i(floor({0} + 0.5f))"),
    ("v_cvt_f32_ubyte0", F32, U1, "(float)({0} & 0xFFu)"),
    ("v_cvt_f32_ubyte1", F32, U1, "(float)(({0} >> 8) & 0xFFu)"),
    ("v_cvt_f32_ubyte2", F32, U1, "(float)(({0} >> 16) & 0xFFu)"),
    ("v_cvt_f32_ubyte3", F32, U1, "(float)({0} >> 24)"),
    ("v_cvt_f32_f16", F32, H1, "{0}"),
    ("v_cvt_f16_f32", F16, F1, "{0}"),
    ("v_cvt_f32_f64", F32, &[F64], "(float)({0})"),
    ("v_cvt_f64_f32", F64, F1, "(double)({0})"),
    ("v_add_f64", F64, D2, "{0} + {1}"),
    ("v_mul_f64", F64, D2, "{0} * {1}"),
    ("v_fma_f64", F64, &[F64, F64, F64], "fma({0}, {1}, {2})"),
    ("v_add_f16", F16, H2, "{0} + {1}"),
    ("v_sub_f16", F16, H2, "{0} - {1}"),
    ("v_subrev_f16", F16, H2, "{1} - {0}"),
    ("v_mul_f16", F16, H2, "{0} * {1}"),
    ("v_fma_f16", F16, H3, "mad({0}, {1}, {2})"),
    ("v_fmac_f16", F16, H3, "mad({0}, {1}, {2})"),
    ("v_mad_f16", F16, H3, "mad({0}, {1}, {2})"),
    ("v_max_f16", F16, H2, "max({0}, {1})"),
    ("v_min_f16", F16, H2, "min({0}, {1})"),
    ("v_med3_f16", F16, H3, "vi_med3({0}, {1}, {2})"),
    ("v_rcp_f16", F16, H1, "(1.0f / {0})"),
    ("v_rsq_f16", F16, H1, "rsqrt({0})"),
    ("v_sqrt_f16", F16, H1, "sqrt({0})"),
    ("v_exp_f16", F16, H1, "exp2({0})"),
    ("v_log_f16", F16, H1, "log2({0})"),
    ("v_sin_f16", F16, H1, "sin({0} * 6.28318548f)"),
    ("v_cos_f16", F16, H1, "cos({0} * 6.28318548f)"),
    ("v_trunc_f16", F16, H1, "trunc({0})"),
    ("v_floor_f16", F16, H1, "floor({0})"),
    ("v_ceil_f16", F16, H1, "ceil({0})"),
    ("v_rndne_f16", F16, H1, "round({0})"),
    ("v_fract_f16", F16, H1, "vi_fract({0})"),
    ("v_lshrrev_b16", U16, S2, "{1} >> ({0} & 15u)"),
    ("v_lshlrev_b16", U16, S2, "{1} << ({0} & 15u)"),
    (
        "v_ashrrev_i16",
        U16,
        &[U16, I16],
        "asuint({1} >> ({0} & 15u))",
    ),
    ("v_add_nc_u16", U16, S2, "{0} + {1}"),
    ("v_sub_nc_u16", U16, S2, "{0} - {1}"),
    ("v_mul_lo_u16", U16, S2, "{0} * {1}"),
    ("v_max_u16", U16, S2, "max({0}, {1})"),
    ("v_min_u16", U16, S2, "min({0}, {1})"),
];

/// The rule of `name`, if it is a one-expression op.
pub(super) fn rule(name: &str) -> Option<Rule> {
    RULES
        .iter()
        .find(|r| r.0 == name)
        .map(|&(_, res, src, expr)| Rule { res, src, expr })
}

/// Float compare conditions.
const FLOAT_CONDS: &[(&str, &str)] = &[
    ("f", "false"),
    ("lt", "{0} < {1}"),
    ("eq", "{0} == {1}"),
    ("le", "{0} <= {1}"),
    ("gt", "{0} > {1}"),
    ("lg", "({0} < {1} || {0} > {1})"),
    ("ge", "{0} >= {1}"),
    ("o", "({0} == {0} && {1} == {1})"),
    ("u", "({0} != {0} || {1} != {1})"),
    ("nge", "!({0} >= {1})"),
    ("nlg", "!({0} < {1} || {0} > {1})"),
    ("ngt", "!({0} > {1})"),
    ("nle", "!({0} <= {1})"),
    ("neq", "!({0} == {1})"),
    ("nlt", "!({0} < {1})"),
    ("tru", "true"),
];

/// Integer compare conditions.
const INT_CONDS: &[(&str, &str)] = &[
    ("f", "false"),
    ("lt", "{0} < {1}"),
    ("eq", "{0} == {1}"),
    ("le", "{0} <= {1}"),
    ("gt", "{0} > {1}"),
    ("ne", "{0} != {1}"),
    ("lg", "{0} != {1}"),
    ("ge", "{0} >= {1}"),
    ("t", "true"),
];

/// A compare's condition and source types.
pub(super) fn compare_rule(name: &str) -> Option<(String, Ty, Ty)> {
    let body = name
        .strip_prefix("v_cmpx_")
        .or_else(|| name.strip_prefix("v_cmp_"))?;
    let (cond, ty) = body.rsplit_once('_')?;
    if cond == "class" {
        let t = match ty {
            "f32" => "vi_class32({0}, {1})",
            "f16" => "vi_class16({0}, {1})",
            _ => return None,
        };
        return Some((t.into(), U32, U32));
    }
    let (ty, conds) = match ty {
        "f32" => (F32, FLOAT_CONDS),
        "f16" => (F16, FLOAT_CONDS),
        "f64" => (F64, FLOAT_CONDS),
        "u32" => (U32, INT_CONDS),
        "i32" => (I32, INT_CONDS),
        "u16" => (U16, INT_CONDS),
        "i16" => (I16, INT_CONDS),
        "u64" | "i64" => (U64, INT_CONDS),
        _ => return None,
    };
    let c = conds.iter().find(|(n, _)| *n == cond)?.1;
    let c = if body.ends_with("_i64") {
        c.replace("{0}", "(int64_t){0}")
            .replace("{1}", "(int64_t){1}")
    } else {
        c.to_owned()
    };
    Some((c, ty, ty))
}

/// Ops of more than one expression; `None` for the others.
pub(super) fn special(cx: &mut Cx<'_>, x: &V<'_>) -> Result<Option<OpOut>, Refusal> {
    Ok(Some(match x.name {
        "v_cndmask_b32" => cndmask(cx, x)?,
        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" => carry(cx, x, false)?,
        "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => carry(cx, x, true)?,
        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => fma_mix(cx, x)?,
        "v_pack_b32_f16" => pack(cx, x)?,
        "v_cvt_pkrtz_f16_f32" => pkrtz(cx, x)?,
        "v_cvt_pk_u8_f32" => pk_u8(cx, x)?,
        "v_swap_b32" => swap(cx, x)?,
        "v_mad_u32_u16" | "v_mad_i32_i16" => mad_32_16(cx, x)?,
        "v_mad_u64_u32" | "v_mad_i64_i32" => mad_64_32(cx, x)?,
        n if n.starts_with("v_pk_") => packed(cx, x)?,
        n if n.starts_with("v_movrel") => return Err(Refusal::Opcode(n)),
        _ => return Ok(None),
    }))
}

fn cndmask(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let a = source(cx, x, 0, U32, &mut out)?;
    let b = source(cx, x, 1, U32, &mut out)?;
    let a = float_modified(x, 0, a);
    let b = float_modified(x, 1, b);
    let c = mask_source(cx, x, 2)?;
    write(cx, x, U32, &format!("({c} ? {b} : {a})"), &mut out)?;
    Ok(out)
}

/// `v_cndmask` applies float `abs`/`neg` to its sources as bits.
fn float_modified(x: &V<'_>, k: usize, e: String) -> String {
    let m = x.fields.mods;
    let e = if m.abs >> k & 1 != 0 {
        format!("({e} & 0x7FFFFFFFu)")
    } else {
        e
    };
    if m.neg >> k & 1 != 0 {
        format!("({e} ^ 0x80000000u)")
    } else {
        e
    }
}

fn carry(cx: &mut Cx<'_>, x: &V<'_>, carry_in: bool) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let a = source(cx, x, 0, U32, &mut out)?;
    let b = source(cx, x, 1, U32, &mut out)?;
    let c = if carry_in {
        format!("({} ? 1u : 0u)", mask_source(cx, x, 2)?)
    } else {
        "0u".into()
    };
    let (sum, flag) = match x.name {
        "v_add_co_u32" | "v_add_co_ci_u32" => (
            format!("{a} + {b} + {c}"),
            format!("((uint64_t){a} + {b} + {c}) >> 32 != 0"),
        ),
        "v_sub_co_u32" | "v_sub_co_ci_u32" => (
            format!("{a} - {b} - {c}"),
            format!("(uint64_t){b} + {c} > (uint64_t){a}"),
        ),
        _ => (
            format!("{b} - {a} - {c}"),
            format!("(uint64_t){a} + {c} > (uint64_t){b}"),
        ),
    };
    valu::carry_out(cx, x, &flag, &mut out)?;
    write(cx, x, U32, &sum, &mut out)?;
    Ok(out)
}

/// `v_mad_u32_u16` and `v_mad_i32_i16`: the low 16 bits of sources 0
/// and 1 (the high ones where `op_sel` picks them), zero or sign
/// extended, multiplied, plus the 32-bit source 2. The product of two
/// 16-bit values fits 32 bits; the sum wraps, or with `clamp` saturates
/// to the 32-bit range of the op's type.
#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn mad_32_16(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let signed = x.name == "v_mad_i32_i16";
    let half = if signed { I16 } else { U16 };
    let a = source(cx, x, 0, half, &mut out)?;
    let b = source(cx, x, 1, half, &mut out)?;
    let c = source(cx, x, 2, U32, &mut out)?;
    let e = match (signed, x.fields.mods.clamp) {
        (false, false) => format!("{a} * {b} + {c}"),
        (false, true) => {
            format!("(uint)min((uint64_t)({a} * {b}) + {c}, (uint64_t)0xFFFFFFFFu)")
        }
        (true, false) => format!("asuint({a} * {b}) + {c}"),
        (true, true) => format!(
            "(uint)clamp((int64_t)({a} * {b}) + (int64_t)asint({c}), \
             (int64_t)asint(0x80000000u), (int64_t)0x7FFFFFFF)"
        ),
    };
    write(cx, x, U32, &e, &mut out)?;
    Ok(out)
}

/// `v_mad_u64_u32` and `v_mad_i64_i32`: the 64-bit product of sources 0
/// and 1 (zero or sign extended) plus the 64-bit source 2, modulo 2^64.
/// The unsigned op's SDST lane bit is the carry out of bit 63. What the
/// signed op's says (a carry, or a signed overflow) is not documented
/// clearly enough: a program that reads it is refused, as is either op
/// with `clamp`.
#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn mad_64_32(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    if x.fields.mods.clamp {
        return Err(Refusal::Form {
            op: x.name,
            what: "clamp",
        });
    }
    let mut out = OpOut::default();
    let a = source(cx, x, 0, U32, &mut out)?;
    let b = source(cx, x, 1, U32, &mut out)?;
    let c = source(cx, x, 2, U64, &mut out)?;
    let t = cx.out.temp();
    if x.name == "v_mad_u64_u32" {
        out.pure
            .push(format!("uint64_t {t} = (uint64_t){a} * {b} + {c};"));
        valu::carry_out(cx, x, &format!("{t} < {c}"), &mut out)?;
    } else {
        let carry = valu::mask_written(cx, x, x.fields.sdst);
        if carry.is_some_and(|v| cx.is_read(v)) {
            return Err(Refusal::Form {
                op: x.name,
                what: "its carry out read",
            });
        }
        out.pure.push(format!(
            "uint64_t {t} = (uint64_t)((int64_t)asint({a}) * asint({b})) + {c};"
        ));
    }
    write(cx, x, U64, &t, &mut out)?;
    Ok(out)
}

/// A mixed-precision source: f16 where `op_sel_hi` says so.
#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn mix_source(cx: &mut Cx<'_>, x: &V<'_>, k: usize, out: &mut OpOut) -> Result<String, Refusal> {
    let f16 = x.fields.mods.opsel_hi >> k & 1 != 0;
    let o = x
        .fields
        .src
        .get(k)
        .copied()
        .flatten()
        .ok_or(Refusal::Inconsistent("v_fma_mix source"))?;
    let raw = raw_source(cx, x, k, o, 0, out)?;
    let e = match (o, f16) {
        (crate::isa::Operand::Float(f), _) => super::text::float_bits(f.value().to_bits()),
        (_, true) => format!(
            "f16tof32({raw} >> {}u)",
            if x.fields.mods.opsel >> k & 1 != 0 {
                16
            } else {
                0
            }
        ),
        (_, false) => format!("asfloat({raw})"),
    };
    let m = x.fields.mods;
    let e = if m.abs >> k & 1 != 0 {
        format!("abs({e})")
    } else {
        e
    };
    Ok(if m.neg >> k & 1 != 0 {
        format!("(-{e})")
    } else {
        e
    })
}

#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn fma_mix(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let a = mix_source(cx, x, 0, &mut out)?;
    let b = mix_source(cx, x, 1, &mut out)?;
    let c = mix_source(cx, x, 2, &mut out)?;
    let e = format!("mad({a}, {b}, {c})");
    let e = if x.fields.mods.clamp {
        format!("saturate({e})")
    } else {
        e
    };
    let Some(v) = valu::dst_value(cx, x, 0)? else {
        return Ok(out);
    };
    match x.name {
        "v_fma_mix_f32" => out.def(v, format!("asuint({e})")),
        n => {
            let merged = valu::merge_half(
                cx,
                x.op,
                v,
                &format!("f32tof16({e})"),
                n.ends_with("hi_f16"),
            )?;
            out.def(v, merged);
        }
    }
    Ok(out)
}

/// The f16 bits of source `k`'s selected half, with `abs`/`neg` on bits.
fn half_bits(
    cx: &mut Cx<'_>,
    x: &V<'_>,
    k: usize,
    high: bool,
    neg: bool,
    out: &mut OpOut,
) -> Result<String, Refusal> {
    let o = x
        .fields
        .src
        .get(k)
        .copied()
        .flatten()
        .ok_or(Refusal::Inconsistent("a packed source"))?;
    let raw = raw_source(cx, x, k, o, 0, out)?;
    let h = match o {
        crate::isa::Operand::Float(f) => {
            format!("f32tof16({})", super::text::float_bits(f.value().to_bits()))
        }
        _ if high => format!("({raw} >> 16)"),
        _ => format!("({raw} & 0xFFFFu)"),
    };
    let h = if x.fields.mods.abs >> k & 1 != 0 {
        format!("({h} & 0x7FFFu)")
    } else {
        h
    };
    Ok(if neg { format!("({h} ^ 0x8000u)") } else { h })
}

fn pack(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let m = x.fields.mods;
    let lo = half_bits(cx, x, 0, m.opsel & 1 != 0, m.neg & 1 != 0, &mut out)?;
    let hi = half_bits(cx, x, 1, m.opsel & 2 != 0, m.neg & 2 != 0, &mut out)?;
    write(
        cx,
        x,
        U32,
        &format!("(({lo}) & 0xFFFFu) | (({hi}) << 16)"),
        &mut out,
    )?;
    Ok(out)
}

fn pkrtz(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let a = source(cx, x, 0, F32, &mut out)?;
    let b = source(cx, x, 1, F32, &mut out)?;
    write(
        cx,
        x,
        U32,
        &format!("vi_f16_rtz({a}) | (vi_f16_rtz({b}) << 16)"),
        &mut out,
    )?;
    Ok(out)
}

fn pk_u8(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let a = source(cx, x, 0, F32, &mut out)?;
    let s = source(cx, x, 1, U32, &mut out)?;
    let old = source(cx, x, 2, U32, &mut out)?;
    let e = format!(
        "(({old} & ~(0xFFu << (8u * ({s} & 3u)))) | ((vi_f2u({a}) & 0xFFu) << (8u * ({s} & 3u))))"
    );
    write(cx, x, U32, &e, &mut out)?;
    Ok(out)
}

fn swap(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let mut out = OpOut::default();
    let src = x.fields.src[0].ok_or(Refusal::Inconsistent("v_swap source"))?;
    let dst = x
        .fields
        .dst
        .ok_or(Refusal::Inconsistent("v_swap destination"))?;
    let (Some(sr), Some(dr)) = (valu::vgpr_reg(src), valu::vgpr_reg(dst)) else {
        return Err(Refusal::Form {
            op: "v_swap_b32",
            what: "an operand outside a VGPR",
        });
    };
    let ir = cx.p.ir;
    let old_src = ir
        .read(x.op, sr)
        .ok_or(Refusal::Inconsistent("v_swap read"))?;
    let old_dst = ir
        .read(x.op, dr)
        .or_else(|| ir.keeps(x.op).iter().find(|u| u.reg == dr).map(|u| u.value));
    let old_dst = old_dst.ok_or(Refusal::Inconsistent("v_swap read"))?;
    let (a, b) = (cx.val(old_src)?, cx.val(old_dst)?);
    if let Some(v) = ir.write(x.op, dr) {
        out.def(v, a);
    }
    if let Some(v) = ir.write(x.op, sr) {
        out.def(v, b);
    }
    Ok(out)
}

/// Packed 16-bit ops (VOP3P `v_pk_*`): each half from the halves
/// `op_sel` (low) and `op_sel_hi` (high) pick.
const PACKED: &[(&str, bool, usize, &str)] = &[
    ("v_pk_add_f16", true, 2, "{0} + {1}"),
    ("v_pk_mul_f16", true, 2, "{0} * {1}"),
    ("v_pk_fma_f16", true, 3, "mad({0}, {1}, {2})"),
    ("v_pk_max_f16", true, 2, "max({0}, {1})"),
    ("v_pk_min_f16", true, 2, "min({0}, {1})"),
    ("v_pk_add_u16", false, 2, "{0} + {1}"),
    ("v_pk_sub_u16", false, 2, "{0} - {1}"),
    ("v_pk_mul_lo_u16", false, 2, "{0} * {1}"),
    ("v_pk_lshlrev_b16", false, 2, "{1} << ({0} & 15u)"),
    ("v_pk_lshrrev_b16", false, 2, "{1} >> ({0} & 15u)"),
    ("v_pk_max_u16", false, 2, "max({0}, {1})"),
    ("v_pk_min_u16", false, 2, "min({0}, {1})"),
];

#[allow(
    clippy::many_single_char_names,
    reason = "sources are named as the ISA names them: a, b, c"
)]
fn packed(cx: &mut Cx<'_>, x: &V<'_>) -> Result<OpOut, Refusal> {
    let &(_, float, n, expr) = PACKED
        .iter()
        .find(|p| p.0 == x.name)
        .ok_or(Refusal::Opcode(x.name))?;
    let mut out = OpOut::default();
    let m = x.fields.mods;
    let mut halves = Vec::new();
    for high in [false, true] {
        let mut e = expr.to_owned();
        for k in 0..n {
            let sel = if high { m.opsel_hi } else { m.opsel } >> k & 1 != 0;
            let neg = if high { m.neg_hi } else { m.neg } >> k & 1 != 0;
            let bits = half_bits(cx, x, k, sel, neg && float, &mut out)?;
            let s = if float {
                format!("f16tof32({bits})")
            } else {
                bits
            };
            e = e.replace(&format!("{{{k}}}"), &s);
        }
        let e = match (float, m.clamp) {
            (true, true) => format!("f32tof16(saturate({e}))"),
            (true, false) => format!("f32tof16({e})"),
            _ => format!("(({e}) & 0xFFFFu)"),
        };
        halves.push(e);
    }
    write(
        cx,
        x,
        U32,
        &format!("({}) | (({}) << 16)", halves[0], halves[1]),
        &mut out,
    )?;
    Ok(out)
}
