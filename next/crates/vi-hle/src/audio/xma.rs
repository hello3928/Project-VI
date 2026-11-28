//! XMA voices: the hardware decoder's contexts, filled into their output
//! rings as the console's decoder fills them.
//!
//! **The console's contract.** An XMA context is 16 words in the shared
//! context array. It names up to two input buffers of 2 KiB packets, a ring
//! of 256-byte output blocks the hardware fills with 16-bit PCM, and the
//! read block the title moves on by command. The words, as titles write
//! them:
//!
//! | word | bits | field |
//! |---|---|---|
//! | 0 | 0-11, 12-19, 20-21, 22-26, 27-31 | input 0 packets, loop count (255 forever), valid inputs, ring blocks, write block (hardware) |
//! | 1 | 0-11, 12-13, 17-19, 24-26, 27-28, 29, 31 | input 1 packets, loop end subframe, loop start subframes to skip, subframes to skip at the start, rate (24, 32, 44.1, 48 kHz), stereo, ring writable |
//! | 2 | 0-25, 26-30, 31 | read position in bits, error status, error |
//! | 3, 4 | 0-25; 4's 31 | loop start and end in bits; current input |
//! | 5, 6, 7 | | input 0 and 1, ring device addresses |
//! | 9 | 0-4 | read block (title) |
//!
//! The hardware decodes frames from the current input (switching to the
//! other when one is used up), applies the loop and skips, and writes
//! blocks from the write block on while the ring is writable; when the
//! write block meets the read block the ring is full and no longer
//! writable. When both inputs are used up it sets the error status
//! "input invalid" (4).
//!
//! **What we do.** All of the above on our decoder thread
//! ([`crate::audio::shape`]); what a frame decodes to is an
//! [`XmaDecoder`]'s job. The decoder installed is [`FormatsXma`],
//! `vi-formats`' XMA2 decoder; [`SilentXma`] produces a frame's samples as
//! silence, so voices run at their real pace without sound (tests use it).
//!
//! **What is unknown.** Each voice decodes from a cold state; titles copy
//! the overlap buffer (word 8) between consecutive contexts of one voice,
//! which a real decoder may need. Whether the hardware pads a partial last
//! block with silence, as we do, is not known.

use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::audio::heap::ApuHeap;
use crate::audio::xma_frames::{
    FRAME_SAMPLES, MAX_FRAME_BYTES, PACKET_BYTES, SUBFRAME_SAMPLES, packet_header, read_frame,
};

/// Words in one context.
pub const CONTEXT_WORDS: usize = 16;
/// Bytes of one output block.
pub const BLOCK_BYTES: usize = 256;
/// 16-bit samples in one output block.
pub const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: both inputs are used up.
pub const INPUT_INVALID: u32 = 4;
/// The most steps of one voice in one pass: a full ring of 31 blocks, a
/// decode before each, and input switches.
const MAX_PUMP_STEPS: usize = 4 * 32 + 8;
/// Samples a voice buffers: one frame of two channels and a block.
const VOICE_SAMPLES: usize = 2 * FRAME_SAMPLES * 2 + SAMPLES_PER_BLOCK;
/// Sample rates by the rate field.
const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];

/// A field of a context: its word, first bit and width.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Field(usize, u32, u32);

pub(crate) const INPUT0_PACKETS: Field = Field(0, 0, 12);
pub(crate) const LOOP_COUNT: Field = Field(0, 12, 8);
pub(crate) const VALID_INPUTS: Field = Field(0, 20, 2);
pub(crate) const RING_BLOCKS: Field = Field(0, 22, 5);
pub(crate) const WRITE_BLOCK: Field = Field(0, 27, 5);
pub(crate) const INPUT1_PACKETS: Field = Field(1, 0, 12);
pub(crate) const LOOP_END_SUBFRAME: Field = Field(1, 12, 2);
pub(crate) const LOOP_SKIP: Field = Field(1, 17, 3);
pub(crate) const START_SKIP: Field = Field(1, 24, 3);
pub(crate) const RATE: Field = Field(1, 27, 2);
pub(crate) const STEREO: Field = Field(1, 29, 1);
pub(crate) const WRITABLE: Field = Field(1, 31, 1);
pub(crate) const READ_BIT: Field = Field(2, 0, 26);
pub(crate) const ERROR_STATUS: Field = Field(2, 26, 5);
pub(crate) const ERROR_BITS: Field = Field(2, 26, 6);
pub(crate) const ERROR: Field = Field(2, 31, 1);
pub(crate) const LOOP_START: Field = Field(3, 0, 26);
pub(crate) const LOOP_END: Field = Field(4, 0, 26);
pub(crate) const CURRENT_INPUT: Field = Field(4, 31, 1);
pub(crate) const READ_BLOCK: Field = Field(9, 0, 5);
/// Words holding the input 0 and 1 and the ring device addresses.
const INPUT0_ADDRESS: usize = 5;
const INPUT1_ADDRESS: usize = 6;
const RING_ADDRESS: usize = 7;

/// One context's words in title memory, which the title reads and writes
/// while we do.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Context(NonNull<u32>);

// SAFETY: the words are shared memory accessed with volatile reads and
// writes only, from any thread, as the hardware does.
unsafe impl Send for Context {}

impl Context {
    /// The context at `words`.
    ///
    /// # Safety
    ///
    /// `words` is aligned and holds [`CONTEXT_WORDS`] words that stay
    /// allocated while the context is used.
    pub(crate) const unsafe fn new(words: NonNull<u32>) -> Self {
        Self(words)
    }

    pub(crate) fn word(self, word: usize) -> u32 {
        assert!(word < CONTEXT_WORDS, "a context has 16 words");
        // SAFETY: inside the context, as `new` was promised.
        unsafe { self.0.as_ptr().wrapping_add(word).read_volatile() }
    }

    pub(crate) fn set_word(self, word: usize, value: u32) {
        assert!(word < CONTEXT_WORDS, "a context has 16 words");
        // SAFETY: inside the context, as `new` was promised.
        unsafe { self.0.as_ptr().wrapping_add(word).write_volatile(value) }
    }

    pub(crate) fn get(self, Field(word, shift, bits): Field) -> u32 {
        (self.word(word) >> shift) & ((1 << bits) - 1)
    }

    pub(crate) fn set(self, Field(word, shift, bits): Field, value: u32) {
        let mask = ((1_u32 << bits) - 1) << shift;
        let old = self.word(word);
        self.set_word(word, (old & !mask) | ((value << shift) & mask));
    }

    /// 1 or 2.
    pub(crate) fn channels(self) -> usize {
        1 + self.get(STEREO) as usize
    }

    /// The sample rate in hertz.
    pub(crate) fn rate(self) -> u32 {
        RATES[self.get(RATE) as usize]
    }
}

/// A frame did not decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("an XMA frame did not decode")]
pub struct XmaError;

/// Decodes XMA frames: the seam where a real decoder goes.
pub trait XmaDecoder: Send {
    /// Decodes one frame, `bits` long, MSB first from its length field on,
    /// into `pcm` (interleaved 16-bit samples, room for one frame of every
    /// channel); returns the samples per channel written.
    ///
    /// # Errors
    ///
    /// [`XmaError`] for a frame that does not decode; the voice plays
    /// silence for it and goes on.
    fn decode(&mut self, frame: &[u8], bits: usize, pcm: &mut [i16]) -> Result<usize, XmaError>;
}

/// Makes a decoder for a voice of `channels` at `rate` hertz.
pub type XmaDecoderFactory = fn(channels: usize, rate: u32) -> Box<dyn XmaDecoder>;

/// The decoder used until a real one exists: every frame is one frame of
/// silence.
#[derive(Debug, Clone, Copy)]
pub struct SilentXma {
    channels: usize,
}

impl SilentXma {
    /// A silent decoder, boxed, as an [`XmaDecoderFactory`] makes it.
    #[must_use]
    pub fn boxed(channels: usize, _rate: u32) -> Box<dyn XmaDecoder> {
        Box::new(Self { channels })
    }
}

impl XmaDecoder for SilentXma {
    fn decode(&mut self, _frame: &[u8], _bits: usize, pcm: &mut [i16]) -> Result<usize, XmaError> {
        let samples = FRAME_SAMPLES * self.channels;
        pcm.get_mut(..samples).ok_or(XmaError)?.fill(0);
        Ok(FRAME_SAMPLES)
    }
}

/// `vi-formats`' XMA2 decoder: one per voice, made when it is enabled.
pub struct FormatsXma {
    decoder: vi_formats::xma::Decoder,
}

impl std::fmt::Debug for FormatsXma {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FormatsXma")
            .field("channels", &self.decoder.channels())
            .finish()
    }
}

impl FormatsXma {
    /// A decoder of `channels` at `rate` hertz, boxed, as an
    /// [`XmaDecoderFactory`] makes it.
    #[must_use]
    pub fn boxed(channels: usize, rate: u32) -> Box<dyn XmaDecoder> {
        Box::new(Self {
            decoder: vi_formats::xma::Decoder::new(channels, rate),
        })
    }
}

impl XmaDecoder for FormatsXma {
    fn decode(&mut self, frame: &[u8], bits: usize, pcm: &mut [i16]) -> Result<usize, XmaError> {
        self.decoder.decode(frame, bits, pcm).map_err(|_| XmaError)
    }
}

/// What the voices did, for the diagnostics line and tests.
#[derive(Debug, Default)]
pub struct XmaCounters {
    /// Frames decoded.
    pub frames: AtomicU64,
    /// Frames that did not decode.
    pub bad_frames: AtomicU64,
    /// Output blocks written.
    pub blocks: AtomicU64,
}

/// Buffers a decoding pass reuses, taken once per decoder thread.
pub(crate) struct Scratch {
    frame: Box<[u8; MAX_FRAME_BYTES]>,
    pcm: Box<[i16; FRAME_SAMPLES * 2]>,
}

impl Scratch {
    pub(crate) fn new() -> Self {
        Self {
            frame: Box::new([0; MAX_FRAME_BYTES]),
            pcm: Box::new([0; FRAME_SAMPLES * 2]),
        }
    }
}

/// An enabled voice.
pub(crate) struct Voice {
    decoder: Box<dyn XmaDecoder>,
    pcm: VecDeque<i16>,
    /// Samples per channel still to drop.
    skip: usize,
    ended: bool,
    /// Samples per channel written to the ring.
    pub(crate) produced: usize,
}

impl Voice {
    /// The voice of `context`, just enabled: errors cleared.
    pub(crate) fn enable(context: Context, factory: XmaDecoderFactory) -> Self {
        context.set(ERROR_BITS, 0);
        Self {
            decoder: factory(context.channels(), context.rate()),
            pcm: VecDeque::with_capacity(VOICE_SAMPLES),
            skip: context.get(START_SKIP) as usize * SUBFRAME_SAMPLES,
            ended: false,
            produced: 0,
        }
    }
}

/// Moves the title's read block on by `blocks`, which frees ring space.
pub(crate) fn advance_read(context: Context, blocks: u32) {
    let size = context.get(RING_BLOCKS).max(1);
    let read = (context.get(READ_BLOCK) + blocks % size) % size;
    context.set(READ_BLOCK, read);
    if blocks > 0 {
        context.set(WRITABLE, 1);
    }
}

/// Fills the voice's ring as far as it has room. Bounded by
/// [`MAX_PUMP_STEPS`].
pub(crate) fn pump(
    context: Context,
    voice: &mut Voice,
    heap: &ApuHeap,
    scratch: &mut Scratch,
    counters: &XmaCounters,
) {
    let size = context.get(RING_BLOCKS);
    if size == 0 {
        return;
    }
    for _ in 0..MAX_PUMP_STEPS {
        if context.get(WRITABLE) == 0 {
            return;
        }
        if voice.pcm.len() < SAMPLES_PER_BLOCK && !voice.ended {
            decode_next(context, voice, heap, scratch, counters);
            continue;
        }
        if voice.pcm.is_empty() || !write_block(context, voice, heap, size) {
            return;
        }
        counters.blocks.fetch_add(1, Ordering::Relaxed);
    }
}

/// Writes one block at the write block and moves it on; false if the ring
/// is not in the heap.
fn write_block(context: Context, voice: &mut Voice, heap: &ApuHeap, size: u32) -> bool {
    let write = context.get(WRITE_BLOCK) % size;
    let mut block = [0_u8; BLOCK_BYTES];
    for pair in block.as_chunks_mut::<2>().0 {
        *pair = voice.pcm.pop_front().unwrap_or(0).to_le_bytes();
    }
    let offset = write * u32::try_from(BLOCK_BYTES).unwrap_or(u32::MAX);
    let address = context.word(RING_ADDRESS).wrapping_add(offset);
    if !heap.copy_to(address, &block) {
        return false;
    }
    voice.produced += SAMPLES_PER_BLOCK / context.channels();
    let write = (write + 1) % size;
    context.set(WRITE_BLOCK, write);
    if write == context.get(READ_BLOCK) % size {
        context.set(WRITABLE, 0);
    }
    true
}

/// Decodes the next frame of the current input into the voice, switching
/// inputs or ending the voice when one or both are used up.
fn decode_next(
    context: Context,
    voice: &mut Voice,
    heap: &ApuHeap,
    scratch: &mut Scratch,
    counters: &XmaCounters,
) {
    let Some(current) = select_input(context) else {
        voice.ended = true;
        context.set(ERROR_STATUS, INPUT_INVALID);
        context.set(ERROR, 1);
        return;
    };
    let (address, packets) = match current {
        0 => (context.word(INPUT0_ADDRESS), context.get(INPUT0_PACKETS)),
        _ => (context.word(INPUT1_ADDRESS), context.get(INPUT1_PACKETS)),
    };
    let len = packets as usize * PACKET_BYTES;
    let decoded = heap.with_bytes(address & !0x7ff, len, |data| {
        decode_frame(context, voice, data, scratch, counters)
    });
    if decoded != Some(true) {
        // The input is used up, or not in the heap.
        let valid = context.get(VALID_INPUTS) & !(1 << current);
        context.set(VALID_INPUTS, valid);
    }
}

/// The input to decode from, switching to the other when the current one
/// is not valid; `None` when neither is.
fn select_input(context: Context) -> Option<u32> {
    let current = context.get(CURRENT_INPUT);
    let valid = context.get(VALID_INPUTS);
    if valid & (1 << current) != 0 {
        return Some(current);
    }
    let other = 1 - current;
    if valid & (1 << other) == 0 {
        return None;
    }
    context.set(CURRENT_INPUT, other);
    context.set(READ_BIT, 0);
    Some(other)
}

/// Decodes the frame at the read position of `data` (the current input);
/// false when the input holds no further frame.
fn decode_frame(
    context: Context,
    voice: &mut Voice,
    data: &[u8],
    scratch: &mut Scratch,
    counters: &XmaCounters,
) -> bool {
    let mut at = context.get(READ_BIT) as usize;
    if at < 32 {
        at = 32 + packet_header(data, 0).map_or(0, |h| h.first_frame_bit as usize);
    }
    let Some(frame) = read_frame(data, at, &mut scratch.frame) else {
        return false;
    };
    counters.frames.fetch_add(1, Ordering::Relaxed);
    let channels = context.channels();
    let pcm = &mut scratch.pcm[..FRAME_SAMPLES * channels];
    let bytes = &scratch.frame[..frame.bytes()];
    let produced = voice
        .decoder
        .decode(bytes, frame.bits, pcm)
        .unwrap_or_else(|_| {
            counters.bad_frames.fetch_add(1, Ordering::Relaxed);
            pcm.fill(0);
            FRAME_SAMPLES
        });
    let mut keep = produced.min(FRAME_SAMPLES) * channels;
    let mut next = frame.next.unwrap_or(0);
    let looping = context.get(LOOP_COUNT) > 0 && ends_loop(context, frame.start, frame.next);
    if looping {
        let end = (context.get(LOOP_END_SUBFRAME) as usize + 1) * SUBFRAME_SAMPLES * channels;
        keep = keep.min(end);
        next = context.get(LOOP_START) as usize;
        let loops = context.get(LOOP_COUNT);
        if loops != 255 {
            context.set(LOOP_COUNT, loops - 1);
        }
    }
    let skip = (voice.skip * channels).min(keep);
    voice.skip -= skip / channels;
    voice.pcm.extend(&pcm[skip..keep]);
    if looping {
        voice.skip = context.get(LOOP_SKIP) as usize * SUBFRAME_SAMPLES;
    }
    context.set(READ_BIT, u32::try_from(next).unwrap_or(0));
    next != 0
}

/// Whether the frame at `start` (next at `next`) is the loop's last.
fn ends_loop(context: Context, start: usize, next: Option<usize>) -> bool {
    let end = context.get(LOOP_END) as usize;
    end != 0 && (start == end || (start < end && next.is_none_or(|n| end < n)))
}

#[cfg(test)]
#[path = "xma_tests.rs"]
mod tests;
