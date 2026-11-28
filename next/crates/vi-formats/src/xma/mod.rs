//! XMA2, the console's hardware audio codec: frames of 512 samples per
//! channel, mono or stereo, in WMA Pro's bitstream.
//!
//! A [`Decoder`] turns one frame (its bits from the 15-bit length field
//! on, gathered out of the 2 KiB packets by the caller) into 512
//! interleaved 16-bit samples per channel, overlapping each frame with the
//! next as the transform requires; [`Decoder::flush`] gives the last half
//! frame. The decoder follows the reference decoder's `wmaprodec.c`
//! (LGPL-2.1-or-later, used under GPL-3.0-or-later) restricted to what XMA
//! needs: at most two channels, subframes of 512, 256 and 128 samples, no
//! LFE channel. Its arithmetic is the old crate's, operation for
//! operation, so both give the same samples.
//!
//! What it relies on: a frame's bits as the packets carry them. It
//! allocates nothing per frame: its state, transforms and windows are made
//! with it. Every loop is bounded by the frame's size or a constant of the
//! format, and a frame that does not decode is an [`XmaError`] with a
//! frame of silence written, so the stream keeps its timing.
//!
//! What it does not do: walk packets (the caller finds frames), loops and
//! skips (the caller drops samples), or the post-processing transforms
//! and trims only WMA Pro files apply.

mod bits;
mod coefficients;
mod frame;
mod imdct;
mod tables;
mod vlc;

#[cfg(test)]
mod tests;

use bits::Bits;
use frame::Channel;
use imdct::Imdct;

/// Samples per channel in one frame.
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of the hardware's skips
/// and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
/// The most channels.
pub const MAX_CHANNELS: usize = 2;
/// The longest frame, in bits (its 15-bit length field).
pub const MAX_FRAME_BITS: usize = 0x7FFF;
/// Bits of a frame's length field.
const LENGTH_BITS: u32 = 15;
/// Subframe sizes: 512 >> 0, 1 and 2.
const BLOCK_SIZES: usize = 3;
/// The most scale factor bands of one subframe.
const MAX_BANDS: usize = 29;
/// The most subframes of one channel in a frame.
const MAX_SUBFRAMES: usize = 32;

/// Why a frame did not decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum XmaError {
    /// The output holds less than a frame of every channel.
    #[error("the output holds {0} samples, less than a frame")]
    Output(usize),
    /// The frame's bits are not a valid frame.
    #[error("the XMA frame is malformed: {0}")]
    Malformed(&'static str),
}

/// Decodes the frames of one mono or stereo stream.
pub struct Decoder {
    channels: usize,
    bands: frame::Bands,
    ch: [Channel; MAX_CHANNELS],
    subframe: frame::Subframe,
    imdct: Imdct,
}

impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decoder")
            .field("channels", &self.channels)
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// A decoder of `channels` (1 or 2; others are clamped) at
    /// `sample_rate` hertz, which sets the scale factor bands (24, 32, 44.1
    /// or 48 kHz; others go to the nearest above).
    #[must_use]
    pub fn new(channels: usize, sample_rate: u32) -> Self {
        Self {
            channels: channels.clamp(1, MAX_CHANNELS),
            bands: frame::Bands::new(sample_rate),
            ch: [Channel::new(), Channel::new()],
            subframe: frame::Subframe::default(),
            imdct: Imdct::new(),
        }
    }

    /// The channels it decodes.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Forgets the overlap with earlier frames (a new stream or a seek).
    pub fn reset(&mut self) {
        self.ch = [Channel::new(), Channel::new()];
    }

    /// Decodes one frame, `bits` long, from its length field on (`data`
    /// MSB first), into the first [`FRAME_SAMPLES`] × channels samples of
    /// `pcm`, interleaved; returns the samples per channel written.
    ///
    /// # Errors
    ///
    /// [`XmaError::Output`] for a `pcm` too small, which is left as it is;
    /// [`XmaError::Malformed`] for a frame that does not decode, for which
    /// a frame of silence is written and the overlap is lost.
    pub fn decode(&mut self, data: &[u8], bits: usize, pcm: &mut [i16]) -> Result<usize, XmaError> {
        let samples = FRAME_SAMPLES * self.channels;
        let room = pcm.len();
        let pcm = pcm.get_mut(..samples).ok_or(XmaError::Output(room))?;
        // Past the data there are only zeros to read: a count beyond it
        // would let the decoder walk zeros as if they were the frame. No
        // frame is longer than its length field can say.
        let end = bits.min(data.len().saturating_mul(8)).min(MAX_FRAME_BITS);
        let mut b = Bits::new(data, end);
        let len = b.read(LENGTH_BITS) as usize;
        let result = self.frame(&mut b, len);
        if result.is_err() {
            for ch in &mut self.ch[..self.channels] {
                ch.out.fill(0.0);
            }
        }
        for (i, frame) in pcm.chunks_exact_mut(self.channels).enumerate() {
            for (sample, ch) in frame.iter_mut().zip(&self.ch) {
                *sample = to_i16(ch.out[i]);
            }
        }
        for ch in &mut self.ch[..self.channels] {
            ch.out.copy_within(FRAME_SAMPLES.., 0);
        }
        result.map(|()| FRAME_SAMPLES)
    }

    /// The overlap left after the last frame: half a frame of samples per
    /// channel, into `pcm`; returns the samples per channel written. The
    /// decoder is reset.
    ///
    /// # Errors
    ///
    /// [`XmaError::Output`] for a `pcm` too small, which is left as it is.
    pub fn flush(&mut self, pcm: &mut [i16]) -> Result<usize, XmaError> {
        let samples = FRAME_SAMPLES / 2 * self.channels;
        let room = pcm.len();
        let pcm = pcm.get_mut(..samples).ok_or(XmaError::Output(room))?;
        for (i, frame) in pcm.chunks_exact_mut(self.channels).enumerate() {
            for (sample, ch) in frame.iter_mut().zip(&self.ch) {
                *sample = to_i16(ch.out[i]);
            }
        }
        self.reset();
        Ok(FRAME_SAMPLES / 2)
    }
}

/// A sample in [-1, 1] as 16 bits, rounded and clamped.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is rounded and clamped to the i16 range first"
)]
fn to_i16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

/// `floor(log2(v))`, 0 for 0.
fn log2(v: usize) -> u32 {
    usize::BITS - 1 - v.max(1).leading_zeros()
}
