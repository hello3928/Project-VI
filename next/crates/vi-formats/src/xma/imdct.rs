//! The inverse transform and the windows of the three subframe sizes (128,
//! 256 and 512 samples).
//!
//! The transform is the reference decoder's half-length inverse MDCT: `n`
//! coefficients to the middle `n` samples of the 2n-sample window, negated
//! and scaled, computed as a DCT-IV through an n/2-point complex FFT in
//! double precision. Every rotation is computed once, when a decoder is
//! made, with the same expression (for the butterflies the same running
//! product) the old decoder uses, so the output has the same bits.

use std::f64::consts::PI;

/// One subframe size's rotations: `M` is half the size.
struct Rotations<const M: usize> {
    /// `exp(-iπk/n)` for each of the M FFT points.
    pre_re: [f64; M],
    pre_im: [f64; M],
    /// `exp(-iπ(4k+1)/4n)`.
    post_re: [f64; M],
    post_im: [f64; M],
    /// Where the bit-reversal permutation puts each point.
    reversed: [u16; M],
    /// The butterfly rotations of every stage, the stage of length `len`
    /// from `len / 2 - 1` on (`M - 1` in all).
    twiddle_re: [f64; M],
    twiddle_im: [f64; M],
}

/// `k` as a float, exactly (every index here is far below 2^32).
fn float(k: usize) -> f64 {
    f64::from(u32::try_from(k).unwrap_or(u32::MAX))
}

impl<const M: usize> Rotations<M> {
    fn new() -> Self {
        let n = float(2 * M);
        let mut r = Self {
            pre_re: [0.0; M],
            pre_im: [0.0; M],
            post_re: [0.0; M],
            post_im: [0.0; M],
            reversed: [0; M],
            twiddle_re: [0.0; M],
            twiddle_im: [0.0; M],
        };
        for k in 0..M {
            let (s, c) = (-PI * float(k) / n).sin_cos();
            (r.pre_re[k], r.pre_im[k]) = (c, s);
            let (s, c) = (-PI * float(4 * k + 1) / (4.0 * n)).sin_cos();
            (r.post_re[k], r.post_im[k]) = (c, s);
            r.reversed[k] = u16::try_from(k).unwrap_or(0);
        }
        r.reverse_bits();
        r.fill_twiddles();
        r
    }

    /// The swaps of the in-place bit-reversal, applied to the identity.
    fn reverse_bits(&mut self) {
        let mut j = 0;
        for i in 1..M {
            let mut bit = M >> 1;
            // At most log2(M) steps: `bit` halves each time.
            for _ in 0..usize::BITS {
                if j & bit == 0 {
                    break;
                }
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                self.reversed.swap(i, j);
            }
        }
    }

    fn fill_twiddles(&mut self) {
        let mut at = 0;
        let mut len = 2;
        while len <= M {
            let (ws, wc) = (-2.0 * PI / float(len)).sin_cos();
            let (mut cr, mut ci) = (1.0, 0.0);
            for _ in 0..len / 2 {
                self.twiddle_re[at] = cr;
                self.twiddle_im[at] = ci;
                at += 1;
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            len <<= 1;
        }
    }

    /// The butterfly stages of an in-place radix-2 forward DFT on points
    /// already in bit-reversed order.
    fn butterflies(&self, re: &mut [f64], im: &mut [f64]) {
        let mut len = 2;
        while len <= M {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            let blocks = re[..M]
                .chunks_exact_mut(len)
                .zip(im[..M].chunks_exact_mut(len));
            for (re, im) in blocks {
                let (are, bre) = re.split_at_mut(half);
                let (aim, bim) = im.split_at_mut(half);
                butterfly_block(are, aim, bre, bim, wr, wi);
            }
            len <<= 1;
        }
    }

    /// The transform of `input` (2M coefficients) into `out`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounding the double-precision transform to f32 is the decoder's arithmetic"
    )]
    fn transform(&self, input: &[f32], out: &mut [f32], scale: f32) {
        let n = 2 * M;
        debug_assert!(input.len() == n && out.len() == n, "one subframe");
        let mut points = [0_f64; 2 * 256];
        let (re, im) = points.split_at_mut(M);
        let im = &mut im[..M];
        // Pre-rotation, each point stored where the FFT's input
        // permutation would move it.
        for k in 0..M {
            let (even, odd) = (f64::from(input[2 * k]), f64::from(input[n - 1 - 2 * k]));
            let (cos, sin) = (self.pre_re[k], self.pre_im[k]);
            let to = usize::from(self.reversed[k]);
            re[to] = even * cos - odd * sin;
            im[to] = even * sin + odd * cos;
        }
        self.butterflies(re, im);
        for k in 0..M {
            let (cos, sin) = (self.post_re[k], self.post_im[k]);
            let (wr, wi) = (re[k] * cos - im[k] * sin, re[k] * sin + im[k] * cos);
            // DCT-IV: c[2k] = Re, c[n-1-2k] = -Im; output j is c[n-1-j].
            out[n - 1 - 2 * k] = (wr as f32) * scale;
            out[2 * k] = -(wi as f32) * scale;
        }
    }
}

/// One block of butterflies: `a + w·b` into `a`, `a − w·b` into `b`.
#[inline]
fn butterfly_block(
    are: &mut [f64],
    aim: &mut [f64],
    bre: &mut [f64],
    bim: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let lanes = are
        .iter_mut()
        .zip(aim)
        .zip(bre.iter_mut().zip(bim))
        .zip(wr.iter().zip(wi));
    for (((ar, ai), (br, bi)), (&cr, &ci)) in lanes {
        let (tr, ti) = (*br * cr - *bi * ci, *br * ci + *bi * cr);
        (*br, *bi) = (*ar - tr, *ai - ti);
        (*ar, *ai) = (*ar + tr, *ai + ti);
    }
}

/// The rising half of a sine window of length `N`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the window is computed in double precision and stored as f32"
)]
fn sine_window<const N: usize>() -> [f32; N] {
    let mut window = [0.0; N];
    for (i, w) in window.iter_mut().enumerate() {
        *w = ((float(i) + 0.5) * PI / (2.0 * float(N))).sin() as f32;
    }
    window
}

/// The transforms and windows of the three subframe sizes.
pub(super) struct Imdct {
    r128: Rotations<64>,
    r256: Rotations<128>,
    r512: Rotations<256>,
    w128: [f32; 128],
    w256: [f32; 256],
    w512: [f32; 512],
}

impl Imdct {
    pub(super) fn new() -> Self {
        Self {
            r128: Rotations::new(),
            r256: Rotations::new(),
            r512: Rotations::new(),
            w128: sine_window(),
            w256: sine_window(),
            w512: sine_window(),
        }
    }

    /// The half inverse MDCT of `input` (128, 256 or 512 coefficients)
    /// into `out`, of the same length, scaled by `scale`; other lengths
    /// leave `out` as it is.
    pub(super) fn transform(&self, input: &[f32], out: &mut [f32], scale: f32) {
        match input.len() {
            128 => self.r128.transform(input, out, scale),
            256 => self.r256.transform(input, out, scale),
            512 => self.r512.transform(input, out, scale),
            _ => debug_assert!(false, "subframes are 128, 256 or 512 samples"),
        }
    }

    /// The rising half of the sine window of a block of `len` samples
    /// (128, 256 or 512).
    pub(super) fn window(&self, len: usize) -> &[f32] {
        match len {
            128 => &self.w128,
            256 => &self.w256,
            _ => &self.w512,
        }
    }
}

/// The reference decoder's `vector_fmul_window` in place: the first half
/// of `block` holds the previous block's tail, the second half the current
/// block's head; `window` is the rising half of a window as long as the
/// block.
pub(super) fn window_overlap(block: &mut [f32], window: &[f32]) {
    let len = block.len() / 2;
    debug_assert!(window.len() == 2 * len, "one window per block");
    for k in 0..len {
        let (i, j) = (k, 2 * len - 1 - k);
        let (s0, s1) = (block[i], block[j]);
        let (wi, wj) = (window[i], window[j]);
        block[i] = s0 * wj - s1 * wi;
        block[j] = s0 * wi + s1 * wj;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The direct sum the transform stands for: the standard inverse MDCT
    /// formula, negated.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the sum is compared as f32"
    )]
    fn direct(input: &[f32]) -> Vec<f32> {
        let n = input.len();
        (0..n)
            .map(|j| {
                let t = float(j + n / 2) + 0.5 + float(n) / 2.0;
                -(input
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| f64::from(x) * (PI / float(n) * t * (float(k) + 0.5)).cos())
                    .sum::<f64>() as f32)
            })
            .collect()
    }

    #[test]
    fn the_fast_transform_matches_the_direct_sum() {
        let imdct = Imdct::new();
        for n in [128_usize, 256, 512] {
            let input: Vec<f32> = (0..n)
                .map(|i| f32::from(u8::try_from((i * 7919) % 97).unwrap()) - 48.0)
                .collect();
            let mut fast = vec![0_f32; n];
            imdct.transform(&input, &mut fast, 1.0);
            for (a, b) in fast.iter().zip(&direct(&input)) {
                assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "n {n}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn the_permutation_undoes_itself_and_the_windows_rise_to_one() {
        let imdct = Imdct::new();
        for (i, &to) in imdct.r512.reversed.iter().enumerate() {
            assert_eq!(usize::from(imdct.r512.reversed[usize::from(to)]), i);
        }
        for len in [128, 256, 512] {
            let w = imdct.window(len);
            assert_eq!(w.len(), len);
            assert!(w.windows(2).all(|p| p[0] < p[1]));
            assert!(w[len - 1] < 1.0 && w[len - 1] > 0.99);
        }
    }
}
