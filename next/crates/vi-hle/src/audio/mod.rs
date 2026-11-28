//! The console's audio hardware: `acphal.dll` (the APU heap, SHAPE context
//! arrays, the audio coprocessor and its XMA decoder), `xapu.dll` (the
//! Opus decoder) and `chad.dll` (the convolution DSP).
//!
//! **The console's contract.** Titles and their audio middleware share
//! memory with the audio hardware through the APU heap ([`heap`]), set up
//! the hardware's contexts in arrays from it ([`shape`]), and drive it by
//! commands to the coprocessor ([`acp`]). Grand Theft Auto VI uses XMA
//! contexts ([`xma`]), the Opus decoder ([`xapu`]) and reverb streams of
//! the DSP ([`dsp`]). Mixed audio leaves through `WASAPI` and spatial
//! audio, which are the host's, given the host's events for the title's
//! ([`endpoint`]).
//!
//! **What we do.** Every call keeps the console's bookkeeping: memory,
//! device addresses, queues, results, tickets, ring positions, so the
//! title's audio runs at the hardware's pace. Where the hardware turns
//! bits into sound, a seam takes its place: [`xma::XmaDecoder`] and
//! [`xapu::OpusDecoder`], with `vi-formats`' XMA2 and Opus decoders
//! installed ([`xma::FormatsXma`], [`xapu::FormatsOpus`]), and the DSP's
//! transforms, whose outputs are silence.
//!
//! **What is unknown.** The DSP's impulse response layout. SHAPE's
//! rate conversion, EQ, filter and mixing units are not emulated, so
//! voices routed through them would be silent even with a decoder.

pub(crate) mod acp;
pub mod dsp;
pub mod endpoint;
pub(crate) mod exports;
pub mod heap;
pub(crate) mod memory;
pub mod shape;
pub mod xapu;
pub mod xma;
pub mod xma_frames;

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use crate::audio::dsp::Dsp;
use crate::audio::endpoint::EndpointHooks;
use crate::audio::heap::ApuHeap;
use crate::audio::shape::ShapeContexts;
use crate::audio::xapu::{FormatsOpus, Xapu};
use crate::audio::xma::{FormatsXma, XmaDecoderFactory};

/// The audio hardware's state.
#[derive(Debug)]
pub struct AudioHw {
    pub(crate) heap: Arc<ApuHeap>,
    pub(crate) shape: ShapeContexts,
    pub(crate) xma_factory: XmaDecoderFactory,
    pub(crate) xapu: Xapu,
    pub(crate) dsp: Dsp,
    /// One bit per coprocessor command kind seen, for logging the first.
    pub(crate) commands_seen: AtomicU64,
    /// The host endpoint objects' method tables stood in for.
    pub(crate) endpoints: EndpointHooks,
}

impl Default for AudioHw {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioHw {
    /// Hardware with an empty heap, no contexts, and `vi-formats`' XMA2
    /// and Opus decoders.
    #[must_use]
    pub fn new() -> Self {
        Self {
            heap: Arc::new(ApuHeap::new()),
            shape: ShapeContexts::default(),
            xma_factory: FormatsXma::boxed,
            xapu: Xapu::new(FormatsOpus::boxed),
            dsp: Dsp::new(),
            commands_seen: AtomicU64::new(0),
            endpoints: EndpointHooks::default(),
        }
    }

    /// The APU heap.
    #[must_use]
    pub fn heap(&self) -> &ApuHeap {
        &self.heap
    }

    /// What the audio hardware holds: heap blocks and bytes, decoder
    /// connections, DSP connections and streams, coprocessor objects.
    #[must_use]
    pub fn stats(&self) -> AudioStats {
        let heap = self.heap.stats();
        let (dsp_connections, dsp_streams) = self.dsp.open();
        AudioStats {
            heap_blocks: heap.blocks,
            heap_bytes: heap.bytes,
            decoder_connections: self.xapu.open(),
            dsp_connections,
            dsp_streams,
            coprocessors: acp::OBJECTS.alive(),
        }
    }
}

/// What the audio hardware holds, for the diagnostics line and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioStats {
    /// APU heap blocks.
    pub heap_blocks: usize,
    /// APU heap bytes.
    pub heap_bytes: u64,
    /// Opus decoder connections.
    pub decoder_connections: usize,
    /// DSP connections.
    pub dsp_connections: usize,
    /// DSP streams.
    pub dsp_streams: usize,
    /// Coprocessor objects in the process.
    pub coprocessors: usize,
}
