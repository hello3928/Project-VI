//! A subframe's scale factors and coefficients: vector-coded runs of
//! small values, then run-level codes for the rest.

use super::bits::Bits;
use super::tables::{
    COEF0_LEVEL, COEF0_RUN, COEF1_LEVEL, COEF1_RUN, SCALE_RL_LEVEL, SCALE_RL_RUN, VEC1,
};
use super::vlc::{
    COEF0_CODE, COEF1_CODE, SCALE_CODE, SCALE_RL_CODE, VEC1_CODE, VEC2_CODE, VEC4_CODE,
};
use super::{Decoder, FRAME_SAMPLES, MAX_BANDS, XmaError};

/// Vector-coded groups of one subframe: four coefficients each.
const MAX_VECTOR_GROUPS: usize = FRAME_SAMPLES / 4;
/// The escape value of the one-coefficient code.
const VEC1_ESCAPE: usize = VEC1.len() - 1;

/// The reference decoder's `ff_wma_get_large_val`: 8, 16, 24 or 31 bits.
fn large_value(b: &mut Bits<'_>) -> u32 {
    let mut n = 8;
    if b.bit() {
        n += 8;
        if b.bit() {
            n += 8;
            if b.bit() {
                n += 7;
            }
        }
    }
    b.read(n)
}

/// `v` with a sign bit read after it: 0 means negative.
#[expect(
    clippy::cast_precision_loss,
    reason = "the reference arithmetic: a coefficient as a float"
)]
fn signed_value(b: &mut Bits<'_>, v: u32) -> f32 {
    if b.bit() { v as f32 } else { -(v as f32) }
}

/// The four values a vector code stands for.
fn vector(b: &mut Bits<'_>) -> [u32; 4] {
    let idx = VEC4_CODE.read(b);
    if idx >= 0 {
        let idx = idx.unsigned_abs();
        return [idx >> 12, (idx >> 8) & 0xF, (idx >> 4) & 0xF, idx & 0xF];
    }
    let mut vals = [0_u32; 4];
    for pair in vals.as_chunks_mut::<2>().0 {
        let idx = VEC2_CODE.read(b);
        if idx >= 0 {
            let idx = idx.unsigned_abs();
            pair[0] = idx >> 4;
            pair[1] = idx & 0xF;
        } else {
            for v in pair {
                let mut x = VEC1_CODE.read(b).unsigned_abs();
                if x as usize == VEC1_ESCAPE {
                    x += large_value(b);
                }
                *v = x;
            }
        }
    }
    vals
}

impl Decoder {
    /// Channel `c`'s coefficients of this subframe.
    pub(super) fn coefficients(&mut self, b: &mut Bits<'_>, c: usize) -> Result<(), XmaError> {
        let table = b.bit();
        let len = self.subframe.len;
        let transmit_num = self.subframe.transmit_num_vec_coeffs;
        let ch = &mut self.ch[c];
        let mut rl_mode = false;
        let mut cur = 0;
        let mut num_zeros = 0;
        for _ in 0..MAX_VECTOR_GROUPS {
            if !((transmit_num || !rl_mode) && cur + 3 < ch.num_vec_coeffs) {
                break;
            }
            for v in vector(b) {
                if v == 0 {
                    ch.coeffs[cur] = 0.0;
                    num_zeros += 1;
                    rl_mode |= num_zeros > len >> 8;
                } else {
                    ch.coeffs[cur] = signed_value(b, v);
                    num_zeros = 0;
                }
                cur += 1;
            }
            if b.overread() {
                return Err(XmaError::Malformed("vector coefficients"));
            }
        }
        if cur < len {
            ch.coeffs[cur..len].fill(0.0);
            let esc_len = self.subframe.esc_len;
            run_level(b, &mut ch.coeffs[..len], cur, table, esc_len)?;
        }
        Ok(())
    }
}

/// An escaped run-level pair: a large level, the run before it (none, 1-4,
/// or `esc_len` bits plus 4) and its sign. `None` for the broken escape.
#[expect(
    clippy::cast_precision_loss,
    reason = "the reference arithmetic: an escaped level as a float"
)]
fn escape(b: &mut Bits<'_>, esc_len: u32) -> Option<(usize, f32)> {
    let value = large_value(b);
    let mut run = 0;
    if b.bit() {
        if b.bit() {
            if b.bit() {
                return None;
            }
            run = b.read(esc_len) as usize + 4;
        } else {
            run = b.read(2) as usize + 1;
        }
    }
    let negative = !b.bit();
    let value = i32::try_from(value).unwrap_or(i32::MAX);
    Some((run, if negative { -value } else { value } as f32))
}

/// The reference decoder's `ff_wma_run_level_decode` (version 1): the
/// coefficients of `coeffs` from `start` on, in runs of zeros and levels.
fn run_level(
    b: &mut Bits<'_>,
    coeffs: &mut [f32],
    start: usize,
    table: bool,
    esc_len: u32,
) -> Result<(), XmaError> {
    let len = coeffs.len();
    let mask = len - 1;
    let mut offset = start;
    // Each step moves `offset` on by at least one.
    for _ in 0..FRAME_SAMPLES {
        if offset >= len {
            break;
        }
        let code = if table {
            COEF1_CODE.read(b)
        } else {
            COEF0_CODE.read(b)
        };
        let code = code.unsigned_abs() as usize;
        match code {
            0 => {
                // A broken escape ends the channel's coefficients, as in
                // the reference decoder.
                let Some((run, value)) = escape(b, esc_len) else {
                    break;
                };
                offset += run;
                coeffs[offset & mask] = value;
            }
            1 => break,
            _ => {
                let entry = if table {
                    COEF1_RUN.get(code).zip(COEF1_LEVEL.get(code))
                } else {
                    COEF0_RUN.get(code).zip(COEF0_LEVEL.get(code))
                };
                let (&run, &level) = entry.ok_or(XmaError::Malformed("a coefficient code"))?;
                offset += usize::from(run);
                let negative = !b.bit();
                coeffs[offset & mask] = if negative { -level } else { level };
            }
        }
        if b.overread() {
            return Err(XmaError::Malformed("run level coefficients"));
        }
        offset += 1;
    }
    Ok(())
}

impl Decoder {
    /// The scale factors of each channel of this subframe: new, or carried
    /// from the last subframe with run-level changes.
    pub(super) fn scale_factors(&mut self, b: &mut Bits<'_>) -> Result<(), XmaError> {
        let s = &self.subframe;
        for &c in &s.channel_indexes[..s.channels] {
            let sf_offsets = self.bands.sf_offsets[s.table_idx][self.ch[c].table_idx];
            let ch = &mut self.ch[c];
            let target = 1 - ch.scale_factor_idx;
            ch.scale_factors = target;
            if ch.reuse_sf {
                let from = ch.saved_scale_factors[ch.scale_factor_idx];
                let carried = ch.saved_scale_factors[target].iter_mut().zip(&sf_offsets);
                for (sf, &offset) in carried.take(s.num_bands) {
                    *sf = from[offset];
                }
            }
            if ch.cur_subframe == 0 || b.bit() {
                if ch.reuse_sf {
                    changes(b, &mut ch.saved_scale_factors[target][..s.num_bands])?;
                } else {
                    ch.scale_factor_step = i32::try_from(b.read(2)).unwrap_or(0) + 1;
                    let mut val = 45 / ch.scale_factor_step;
                    for sf in &mut ch.saved_scale_factors[target][..s.num_bands] {
                        val += SCALE_CODE.read(b);
                        *sf = val;
                    }
                }
                ch.scale_factor_idx = target;
                ch.table_idx = s.table_idx;
                ch.reuse_sf = true;
            }
            let sf = &ch.saved_scale_factors[ch.scale_factors][..s.num_bands];
            ch.max_scale_factor = sf.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }
}

/// Run-level changes to carried scale factors.
fn changes(b: &mut Bits<'_>, factors: &mut [i32]) -> Result<(), XmaError> {
    let mut band = 0;
    // Each step moves `band` on by at least one.
    for _ in 0..MAX_BANDS {
        if band >= factors.len() {
            break;
        }
        let idx = SCALE_RL_CODE.read(b).unsigned_abs() as usize;
        let (skip, val, negative) = match idx {
            0 => {
                let code = b.read(14);
                (
                    (code & 0x3F) >> 1,
                    i32::try_from(code >> 6).unwrap_or(0),
                    code & 1 == 0,
                )
            }
            1 => break,
            _ => {
                let entry = SCALE_RL_RUN.get(idx).zip(SCALE_RL_LEVEL.get(idx));
                let (&run, &level) = entry.ok_or(XmaError::Malformed("a scale factor code"))?;
                (u32::from(run), i32::from(level), !b.bit())
            }
        };
        band += skip as usize;
        let factor = factors
            .get_mut(band)
            .ok_or(XmaError::Malformed("scale factor run"))?;
        *factor += if negative { -val } else { val };
        band += 1;
    }
    Ok(())
}
