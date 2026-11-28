//! Opus (RFC 6716), the codec of the console's `xapu.dll` decoder: packets
//! in, 48 kHz float PCM out.
//!
//! [`packet`] is ours: the table of contents and the frame packing, checked
//! against every rule of RFC 6716 section 3.4 before anything is decoded,
//! so a malformed packet is refused here with a reason. The layers that
//! turn frames into sound, SILK, CELT and their hybrid, are the
//! `opus-pure` crate's (a pure-Rust port of the reference decoder, which
//! the old runtime used too); [`Decoder`] drives it the way the old
//! runtime did, for one stream of one or two channels.
//!
//! What it relies on: `opus-pure` keeps its working buffers in the decoder
//! it makes, so decoding writes into the caller's buffer and allocates
//! nothing once a decoder has seen its first packets. It does not decode
//! lost packets (concealment) or in-band forward error correction: the
//! console's decoder is handed whole packets.

pub mod packet;

#[cfg(test)]
mod tests;

pub use packet::{Bandwidth, MAX_FRAMES, MAX_PACKET_SAMPLES, Mode, Packet};

/// The sample rate decoders run at.
pub const SAMPLE_RATE: u32 = 48_000;
/// The most channels of one stream.
pub const MAX_CHANNELS: usize = 2;

/// Why a decoder could not be made or a packet did not decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OpusError {
    /// A stream has 1 or 2 channels.
    #[error("{0} channels; a stream has 1 or 2")]
    Channels(usize),
    /// The packet breaks the packet format.
    #[error("the Opus packet is malformed: {0}")]
    Malformed(&'static str),
    /// The output holds fewer samples than the packet decodes to.
    #[error("the output holds {room} samples; the packet decodes to {needed}")]
    Output {
        /// Samples the output holds.
        room: usize,
        /// Samples the packet decodes to, every channel.
        needed: usize,
    },
    /// The frames do not decode.
    #[error("the Opus frames do not decode")]
    Decode,
}

/// Decodes the packets of one stream.
pub struct Decoder {
    inner: opus_pure::OpusDecoder,
    channels: usize,
}

impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decoder")
            .field("channels", &self.channels)
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// A decoder of `channels` (1 or 2) at 48 kHz.
    ///
    /// # Errors
    ///
    /// [`OpusError::Channels`] for another count.
    pub fn new(channels: usize) -> Result<Self, OpusError> {
        if !(1..=MAX_CHANNELS).contains(&channels) {
            return Err(OpusError::Channels(channels));
        }
        let rate = i32::try_from(SAMPLE_RATE).unwrap_or(i32::MAX);
        let inner = opus_pure::OpusDecoder::new(rate, channels)
            .map_err(|_| OpusError::Channels(channels))?;
        Ok(Self { inner, channels })
    }

    /// The channels it decodes.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Decodes `packet` into the front of `pcm` (interleaved) and returns
    /// the samples per channel written: the packet's duration at 48 kHz,
    /// at most [`MAX_PACKET_SAMPLES`].
    ///
    /// # Errors
    ///
    /// [`OpusError::Malformed`] for a packet the format refuses,
    /// [`OpusError::Output`] for a `pcm` too small, [`OpusError::Decode`]
    /// for frames that do not decode. `pcm` may be partly written then.
    pub fn decode(&mut self, packet: &[u8], pcm: &mut [f32]) -> Result<usize, OpusError> {
        let parsed = Packet::parse(packet)?;
        let samples = parsed.samples();
        debug_assert!(samples <= MAX_PACKET_SAMPLES, "the parser checks R5");
        let needed = samples * self.channels;
        let room = pcm.len();
        let out = pcm
            .get_mut(..needed)
            .ok_or(OpusError::Output { room, needed })?;
        let decoded = self
            .inner
            .decode(packet, samples, out)
            .map_err(|_| OpusError::Decode)?;
        if decoded > samples {
            return Err(OpusError::Decode);
        }
        Ok(decoded)
    }

    /// Forgets the stream's history.
    pub fn reset(&mut self) {
        if self.inner.reset_state().is_err() {
            // Resetting only clears state; if it ever fails, a fresh
            // decoder is the same thing.
            if let Ok(fresh) = Self::new(self.channels) {
                *self = fresh;
            }
        }
    }
}
