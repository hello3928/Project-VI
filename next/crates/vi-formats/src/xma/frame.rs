//! A frame: its tile header (how each channel's 512 samples split into
//! subframes), then each subframe's header, coefficients and transform,
//! overlapped with the block before it.

use super::bits::Bits;
use super::imdct::window_overlap;
use super::tables::CRITICAL_FREQ;
use super::{
    BLOCK_SIZES, Decoder, FRAME_SAMPLES, MAX_BANDS, MAX_CHANNELS, MAX_FRAME_BITS, MAX_SUBFRAMES,
    SUBFRAME_SAMPLES, XmaError, log2,
};

/// The smallest subframe.
const MIN_SUBFRAME: usize = SUBFRAME_SAMPLES;
/// Steps of a tile header: every step but the last reads a bit, and the
/// frame has at most [`MAX_FRAME_BITS`].
const MAX_TILE_STEPS: usize = MAX_FRAME_BITS + 2;
/// Subframes of one frame: each takes one of a channel's at most
/// [`MAX_SUBFRAMES`].
const MAX_SUBFRAME_STEPS: usize = MAX_CHANNELS * MAX_SUBFRAMES + 1;
/// The quantisation step a 16-bit stream starts from (90 × 16 >> 4).
const BASE_QUANT_STEP: i32 = 90;

/// One channel's state across subframes and frames.
#[derive(Clone)]
pub(super) struct Channel {
    pub(super) prev_block_len: usize,
    pub(super) transmit_coefs: bool,
    pub(super) num_subframes: usize,
    pub(super) subframe_len: [usize; MAX_SUBFRAMES],
    pub(super) cur_subframe: usize,
    pub(super) decoded_samples: usize,
    pub(super) quant_step: i32,
    pub(super) reuse_sf: bool,
    pub(super) scale_factor_step: i32,
    pub(super) max_scale_factor: i32,
    pub(super) saved_scale_factors: [[i32; MAX_BANDS]; 2],
    pub(super) scale_factor_idx: usize,
    /// Which of the two saved sets this subframe uses.
    pub(super) scale_factors: usize,
    pub(super) table_idx: usize,
    pub(super) num_vec_coeffs: usize,
    pub(super) coeffs: [f32; FRAME_SAMPLES],
    /// The frame's output, then half a frame of overlap for the next one.
    pub(super) out: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
}

impl Channel {
    pub(super) fn new() -> Self {
        Self {
            prev_block_len: FRAME_SAMPLES,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 1,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            scale_factors: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            out: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }
}

/// The scale factor bands of each subframe size at one sample rate.
pub(super) struct Bands {
    pub(super) num_sfb: [usize; BLOCK_SIZES],
    pub(super) sfb_offsets: [[usize; MAX_BANDS + 1]; BLOCK_SIZES],
    /// For each pair of sizes, the band of the other size each band's
    /// middle falls in: scale factors carried from one subframe to the
    /// next.
    pub(super) sf_offsets: [[[usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES],
}

impl Bands {
    pub(super) fn new(sample_rate: u32) -> Self {
        let rate = match sample_rate {
            r if r > 44_100 => 48_000,
            r if r > 32_000 => 44_100,
            r if r > 24_000 => 32_000,
            _ => 24_000,
        };
        let mut bands = Self {
            num_sfb: [0; BLOCK_SIZES],
            sfb_offsets: [[0; MAX_BANDS + 1]; BLOCK_SIZES],
            sf_offsets: [[[0; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES],
        };
        for i in 0..BLOCK_SIZES {
            bands.num_sfb[i] = band_offsets(FRAME_SAMPLES >> i, rate, &mut bands.sfb_offsets[i]);
        }
        for i in 0..BLOCK_SIZES {
            for b in 0..bands.num_sfb[i] {
                let sfb = &bands.sfb_offsets[i];
                let offset = ((sfb[b] + sfb[b + 1] - 1) << i) >> 1;
                for x in 0..BLOCK_SIZES {
                    let other = &bands.sfb_offsets[x];
                    let v = (0..MAX_BANDS - 1)
                        .take_while(|&v| (other[v + 1] << x) < offset)
                        .count();
                    bands.sf_offsets[i][x][b] = v;
                }
            }
        }
        bands
    }
}

/// Fills the band edges of a subframe of `len` samples at `rate` hertz
/// into `offsets` and returns the number of bands.
fn band_offsets(len: usize, rate: usize, offsets: &mut [usize; MAX_BANDS + 1]) -> usize {
    let mut band = 1;
    for &freq in CRITICAL_FREQ.iter().take(MAX_BANDS - 1) {
        if offsets[band - 1] >= len {
            break;
        }
        let offset = ((len * 2 * usize::from(freq)) / rate + 2) & !3;
        if offset > offsets[band - 1] {
            offsets[band] = offset;
            band += 1;
        }
        if offset >= len {
            break;
        }
    }
    offsets[band - 1] = len;
    band - 1
}

/// The state of the subframe being decoded.
#[derive(Default)]
pub(super) struct Subframe {
    pub(super) len: usize,
    pub(super) channels: usize,
    pub(super) channel_indexes: [usize; MAX_CHANNELS],
    pub(super) num_bands: usize,
    pub(super) table_idx: usize,
    pub(super) esc_len: u32,
    pub(super) transmit_num_vec_coeffs: bool,
    pub(super) transform: bool,
    pub(super) transform_band: [bool; MAX_BANDS],
    pub(super) parsed_all: bool,
}

impl Decoder {
    /// The frame after its length field; `len` is that field.
    pub(super) fn frame(&mut self, b: &mut Bits<'_>, len: usize) -> Result<(), XmaError> {
        self.tile_header(b)?;
        // Post-processing transform, which XMA does not apply.
        if self.channels > 1 && b.bit() && b.bit() {
            b.skip(self.channels * self.channels * 4);
        }
        // Dynamic range compression gain, unused.
        b.skip(8);
        if b.bit() {
            // Trims at the start and end, which only WMA Pro files apply.
            for _ in 0..2 {
                if b.bit() {
                    b.skip(log2(FRAME_SAMPLES * 2) as usize);
                }
            }
        }
        self.subframe.parsed_all = false;
        for ch in &mut self.ch[..self.channels] {
            ch.decoded_samples = 0;
            ch.cur_subframe = 0;
            ch.reuse_sf = false;
        }
        for _ in 0..MAX_SUBFRAME_STEPS {
            if self.subframe.parsed_all {
                // The reference decoder flags `len != consumed + 2` but
                // keeps the samples; so does this one.
                if b.overread() || b.pos() > len {
                    return Err(XmaError::Malformed("frame overread"));
                }
                return Ok(());
            }
            self.decode_subframe(b)?;
        }
        Err(XmaError::Malformed("too many subframes"))
    }

    /// A subframe's length at `offset` in the frame.
    fn subframe_length(b: &mut Bits<'_>, offset: usize) -> usize {
        if offset == FRAME_SAMPLES - MIN_SUBFRAME {
            return MIN_SUBFRAME;
        }
        // Three sizes: a bit for "not 512", then a bit of shift.
        let shift = if b.bit() { 1 + b.read(1) } else { 0 };
        FRAME_SAMPLES >> shift
    }

    /// Which subframes each channel has.
    fn tile_header(&mut self, b: &mut Bits<'_>) -> Result<(), XmaError> {
        let channels = self.channels;
        let mut num_samples = [0_usize; MAX_CHANNELS];
        let mut contains = [false; MAX_CHANNELS];
        let mut channels_for_cur_subframe = channels;
        let mut min_channel_len = 0;
        for ch in &mut self.ch[..channels] {
            ch.num_subframes = 0;
        }
        let fixed = b.bit();
        for _ in 0..MAX_TILE_STEPS {
            for c in 0..channels {
                contains[c] = num_samples[c] == min_channel_len
                    && (fixed
                        || channels_for_cur_subframe == 1
                        || min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME
                        || b.bit());
            }
            let subframe_len = Self::subframe_length(b, min_channel_len);
            min_channel_len += subframe_len;
            for c in 0..channels {
                let ch = &mut self.ch[c];
                if contains[c] {
                    if ch.num_subframes >= MAX_SUBFRAMES {
                        return Err(XmaError::Malformed("too many subframes in a channel"));
                    }
                    ch.subframe_len[ch.num_subframes] = subframe_len;
                    num_samples[c] += subframe_len;
                    ch.num_subframes += 1;
                    if num_samples[c] > FRAME_SAMPLES {
                        return Err(XmaError::Malformed("a channel longer than a frame"));
                    }
                } else if num_samples[c] <= min_channel_len {
                    if num_samples[c] < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = num_samples[c];
                    }
                    channels_for_cur_subframe += 1;
                }
            }
            if b.overread() {
                return Err(XmaError::Malformed("tile header"));
            }
            if min_channel_len >= FRAME_SAMPLES {
                return Ok(());
            }
        }
        Err(XmaError::Malformed("tile header"))
    }
}

impl Decoder {
    /// One subframe: the channels in it, its header, coefficients and
    /// samples.
    fn decode_subframe(&mut self, b: &mut Bits<'_>) -> Result<(), XmaError> {
        let offset = self.start_subframe()?;
        let len = self.subframe.len;
        // Extended header: fill bits.
        if b.bit() {
            let mut fill = b.read(2) as usize;
            if fill == 0 {
                let n = b.read(4);
                fill = b.read(n) as usize + 1;
            }
            b.skip(fill);
        }
        if b.bit() {
            return Err(XmaError::Malformed("reserved bit"));
        }
        self.channel_transform(b)?;
        let transmit = self.subframe_header(b)?;
        for i in 0..self.subframe.channels {
            let c = self.subframe.channel_indexes[i];
            if self.ch[c].transmit_coefs && b.pos() < b.end() {
                self.coefficients(b, c)?;
            } else {
                self.ch[c].coeffs[..len].fill(0.0);
            }
        }
        self.reconstruct(offset, transmit);
        for i in 0..self.subframe.channels {
            let ch = &mut self.ch[self.subframe.channel_indexes[i]];
            if ch.cur_subframe >= ch.num_subframes {
                return Err(XmaError::Malformed("subframe overrun"));
            }
            ch.cur_subframe += 1;
        }
        if b.overread() {
            return Err(XmaError::Malformed("subframe overread"));
        }
        Ok(())
    }

    /// Picks the next subframe: the channels whose next subframe starts
    /// earliest, and its length. Returns where it starts in the frame.
    fn start_subframe(&mut self) -> Result<usize, XmaError> {
        let channels = self.channels;
        let mut offset = FRAME_SAMPLES;
        let mut subframe_len = FRAME_SAMPLES;
        let mut total_samples = FRAME_SAMPLES * channels;
        for ch in &self.ch[..channels] {
            if offset > ch.decoded_samples {
                offset = ch.decoded_samples;
                subframe_len = ch.subframe_len[ch.cur_subframe.min(MAX_SUBFRAMES - 1)];
            }
        }
        let s = &mut self.subframe;
        s.channels = 0;
        for (c, ch) in self.ch[..channels].iter_mut().enumerate() {
            total_samples -= ch.decoded_samples;
            if offset == ch.decoded_samples
                && ch.cur_subframe < ch.num_subframes
                && subframe_len == ch.subframe_len[ch.cur_subframe]
            {
                total_samples -= subframe_len;
                ch.decoded_samples += subframe_len;
                s.channel_indexes[s.channels] = c;
                s.channels += 1;
            }
        }
        if s.channels == 0 {
            return Err(XmaError::Malformed("no channel in a subframe"));
        }
        if total_samples == 0 {
            s.parsed_all = true;
        }
        s.table_idx = log2(FRAME_SAMPLES / subframe_len) as usize;
        s.num_bands = self.bands.num_sfb[s.table_idx];
        s.len = subframe_len;
        s.esc_len = log2(subframe_len - 1) + 1;
        Ok(offset)
    }

    /// The stereo transform of the subframe's bands.
    fn channel_transform(&mut self, b: &mut Bits<'_>) -> Result<(), XmaError> {
        let s = &mut self.subframe;
        s.transform = false;
        if self.channels == 1 {
            return Ok(());
        }
        if b.bit() {
            return Err(XmaError::Malformed("channel transform bit"));
        }
        // One group holding every channel of the subframe.
        if s.channels == 2 {
            if b.bit() {
                if b.bit() {
                    return Err(XmaError::Malformed("channel transform type"));
                }
            } else {
                s.transform = true;
            }
        }
        if s.transform {
            if b.bit() {
                s.transform_band = [true; MAX_BANDS];
            } else {
                for band in &mut s.transform_band[..s.num_bands] {
                    *band = b.bit();
                }
            }
        }
        Ok(())
    }

    /// Which channels carry coefficients, how many vector-coded ones,
    /// the quantisation steps and the scale factors. Returns whether any
    /// channel carries coefficients.
    fn subframe_header(&mut self, b: &mut Bits<'_>) -> Result<bool, XmaError> {
        let channels = self.subframe.channels;
        let indexes = self.subframe.channel_indexes;
        let mut transmit = false;
        for &c in &indexes[..channels] {
            self.ch[c].transmit_coefs = b.bit();
            transmit |= self.ch[c].transmit_coefs;
        }
        if !transmit {
            return Ok(false);
        }
        let len = self.subframe.len;
        self.subframe.transmit_num_vec_coeffs = b.bit();
        if self.subframe.transmit_num_vec_coeffs {
            let num_bits = log2(len.div_ceil(4)) + 1;
            for &c in &indexes[..channels] {
                let n = (b.read(num_bits) << 2) as usize;
                if n > len {
                    return Err(XmaError::Malformed("vector coefficient count"));
                }
                self.ch[c].num_vec_coeffs = n;
            }
        } else {
            for &c in &indexes[..channels] {
                self.ch[c].num_vec_coeffs = len;
            }
        }
        let quant_step = quant_step(b);
        if channels == 1 {
            self.ch[indexes[0]].quant_step = quant_step;
        } else {
            let modifier_len = b.read(3);
            for &c in &indexes[..channels] {
                self.ch[c].quant_step = quant_step;
                if b.bit() {
                    let modifier = if modifier_len > 0 {
                        i32::try_from(b.read(modifier_len)).unwrap_or(i32::MAX) + 1
                    } else {
                        1
                    };
                    self.ch[c].quant_step += modifier;
                }
            }
        }
        self.scale_factors(b)?;
        Ok(true)
    }
}

/// The subframe's quantisation step: a 6-bit signed delta, extended by
/// runs of 5-bit ones at its extremes.
fn quant_step(b: &mut Bits<'_>) -> i32 {
    let mut quant_step = BASE_QUANT_STEP;
    let mut step = b.signed(6);
    quant_step += step;
    if step == -32 || step == 31 {
        let negative = step == -32;
        let mut quant = 0;
        // Each step reads 5 bits of the frame.
        for _ in 0..=MAX_FRAME_BITS / 5 {
            if b.pos() + 5 >= b.end() {
                break;
            }
            step = i32::try_from(b.read(5)).unwrap_or(0);
            if step != 31 {
                break;
            }
            quant += 31;
        }
        quant_step += if negative {
            -(quant + step)
        } else {
            quant + step
        };
    }
    quant_step
}

impl Decoder {
    /// The subframe's samples: dequantised, transformed and overlapped
    /// with the block before, starting at `offset` in the frame.
    fn reconstruct(&mut self, offset: usize, transmit: bool) {
        let s = &self.subframe;
        let len = s.len;
        let at = offset + FRAME_SAMPLES / 2;
        if transmit {
            self.inverse_channel_transform();
            self.transform(at);
        } else {
            for &c in &s.channel_indexes[..s.channels] {
                self.ch[c].out[at..at + len].fill(0.0);
            }
        }
        let s = &self.subframe;
        for &c in &s.channel_indexes[..s.channels] {
            let ch = &mut self.ch[c];
            let mut winlen = ch.prev_block_len;
            let mut start = at - winlen / 2;
            if len < winlen {
                start += (winlen - len) / 2;
                winlen = len;
            }
            window_overlap(
                &mut ch.out[start..start + winlen],
                self.imdct.window(winlen),
            );
            ch.prev_block_len = len;
        }
    }

    /// Dequantises each channel's coefficients and transforms them into
    /// its output at `at`.
    #[expect(
        clippy::cast_precision_loss,
        reason = "the reference arithmetic: lengths and exponents are small"
    )]
    fn transform(&mut self, at: usize) {
        let s = &self.subframe;
        let len = s.len;
        // Output in [-1, 1] for 16-bit streams.
        let scale = 2.0 / len as f32 / 32768.0;
        let sfb = self.bands.sfb_offsets[s.table_idx];
        let mut tmp = [0_f32; FRAME_SAMPLES];
        for &c in &s.channel_indexes[..s.channels] {
            let ch = &mut self.ch[c];
            let sf = ch.saved_scale_factors[ch.scale_factors];
            for band in 0..s.num_bands {
                let end = sfb[band + 1].min(len);
                let exp = ch.quant_step - (ch.max_scale_factor - sf[band]) * ch.scale_factor_step;
                let quant = 10_f32.powf(exp as f32 / 20.0);
                for (t, &v) in tmp[sfb[band]..end]
                    .iter_mut()
                    .zip(&ch.coeffs[sfb[band]..end])
                {
                    *t = v * quant;
                }
            }
            self.imdct
                .transform(&tmp[..len], &mut ch.out[at..at + len], scale);
        }
    }

    /// Mid/side to left/right, or the plain stereo scale, per band.
    fn inverse_channel_transform(&mut self) {
        let s = &self.subframe;
        if !s.transform || s.channels != 2 {
            return;
        }
        let sfb = self.bands.sfb_offsets[s.table_idx];
        let [first, second] = &mut self.ch;
        for band in 0..s.num_bands {
            let range = sfb[band]..sfb[band + 1].min(s.len);
            if s.transform_band[band] {
                for at in range {
                    let (mid, side) = (first.coeffs[at], second.coeffs[at]);
                    (first.coeffs[at], second.coeffs[at]) = (mid - side, mid + side);
                }
            } else {
                for at in range {
                    first.coeffs[at] *= 181.0 / 128.0;
                    second.coeffs[at] *= 181.0 / 128.0;
                }
            }
        }
    }
}
