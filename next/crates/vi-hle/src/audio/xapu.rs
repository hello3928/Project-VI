//! The console's audio decoder, `xapu.dll`: Opus packets in, float PCM out.
//!
//! **The console's contract.** `XApuConnect(input, output, handle)` connects
//! once for one kind of processing with a number of streams, commands per
//! stream and a block of memory the title puts packets and output in;
//! `output` gets the memory and, with the result-event option, an event.
//! The title then queues per-stream commands (`XApuEnqueueCommand`:
//! activate, deactivate, process, notify, reset) and takes one result per
//! command in order (`XApuDequeueResult`, `XApuGetResultCount`); a stream
//! holds at most its commands-per-stream results not yet taken. A process
//! command decodes one packet into the command's output, keeping the
//! frames from its first frame on, at most its frame count. Errors of a
//! command are in its result, not the call's.
//!
//! **What we do.** Each command runs when queued, so its result is ready
//! at once, and a signalling command sets the event. Only plain Opus
//! decoding is connected for; rate conversion fails with `E_NOTIMPL`. What
//! a packet decodes to is an [`OpusDecoder`]'s job; the one installed is
//! [`FormatsOpus`], `vi-formats`' Opus decoder. [`SilentOpus`] reads the
//! packet's frame count from its table of contents (RFC 6716, section
//! 3.1) and writes that many frames of silence (tests use it).
//! Connections are title handles in a table of [`MAX_CONNECTIONS`].
//!
//! **What is unknown.** Pitch fields are carried through, not applied.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::{Mutex, MutexGuard, PoisonError};

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use crate::audio::memory::HostMemory;
use crate::com::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, HRESULT, S_OK, hresult};
use crate::handles::{HandleTable, TitleHandle};

/// The most connections at once.
pub const MAX_CONNECTIONS: usize = 64;
/// The most streams of one connection.
pub const MAX_STREAMS: u32 = 500;
/// The most commands per stream.
pub const MAX_COMMANDS_PER_STREAM: u32 = 16;
/// The longest Opus packet at 48 kHz: 120 ms.
pub const MAX_FRAMES: usize = 5760;

const QUEUE_FULL: HRESULT = hresult(0x8AC8_1000);
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = hresult(0x8AC8_1001);
const INVALID_COMMAND: HRESULT = hresult(0x8AC8_1002);
const INVALID_STREAM: HRESULT = hresult(0x8AC8_1003);
const ALREADY_ACTIVE: HRESULT = hresult(0x8AC8_1005);
const BAD_PACKET: HRESULT = hresult(0x8AC8_1008);

const DECODE_OPUS: u32 = 1;
pub(crate) const ACTIVATE: u32 = 1;
pub(crate) const DEACTIVATE: u32 = 2;
pub(crate) const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;
/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Connect options.
pub(crate) const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// What `XApuConnect` reads.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ConnectInput {
    /// The kind of processing.
    pub process: u32,
    /// Streams.
    pub streams: u32,
    /// Commands per stream.
    pub commands_per_stream: u32,
    /// Bytes of memory for packets and output.
    pub memory: u32,
    /// Frames per output (rate conversion only).
    pub frames_per_output: u32,
    /// Options.
    pub options: u32,
}

/// What `XApuConnect` writes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ConnectOutput {
    /// The memory.
    pub memory: *mut c_void,
    /// The result event, or null.
    pub result_event: HANDLE,
}

/// What every command starts with and its result echoes.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct CommandId {
    /// The command.
    pub kind: u32,
    /// The stream.
    pub stream: u32,
    /// The title's sequence number.
    pub sequence: u32,
    /// Options.
    pub options: u32,
    /// The title's context.
    pub context: u64,
}

/// An activate command.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct Activate {
    /// Its id.
    pub id: CommandId,
    /// 1 or 2.
    pub channels: u32,
    /// Bytes of initialisation data.
    pub init_length: u32,
    /// The initialisation data.
    pub init: u64,
    /// The starting pitch.
    pub start_pitch: f32,
    /// Bytes of processing memory.
    pub processing_length: u32,
    /// The processing memory.
    pub processing: u64,
}

/// A process command.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct Process {
    /// Its id.
    pub id: CommandId,
    /// Pitch change per frame.
    pub pitch_ramp: f32,
    /// The pitch to reach.
    pub target_pitch: f32,
    /// The first frame of the packet kept.
    pub first_frame: u32,
    /// The most frames kept.
    pub frame_count: u32,
    /// Packet bytes.
    pub input_length: u32,
    /// The packet.
    pub input: u64,
    /// Output bytes.
    pub output_length: u32,
    /// The output.
    pub output: u64,
}

/// One command's result.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct ApuResult {
    /// The command's id.
    pub id: CommandId,
    /// The stream's state.
    pub state: u32,
    /// State data.
    pub state_data: u64,
    /// Microseconds the command took.
    pub usec: u64,
    /// The command's error.
    pub error: HRESULT,
    /// Frames written.
    pub frames: u32,
    /// Bytes written.
    pub output_length: u32,
    /// The output.
    pub output: u64,
    /// The pitch reached.
    pub pitch: f32,
    /// Packet bytes.
    pub input_length: u32,
    /// The packet.
    pub input: u64,
}

const _: () = assert!(size_of::<ApuResult>() == 0x50);

/// An Opus packet did not decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("an Opus packet did not decode")]
pub struct OpusError;

/// Decodes Opus packets of one stream: the seam where a real decoder goes.
pub trait OpusDecoder: Send {
    /// Decodes `packet` into `pcm` (interleaved, room for [`MAX_FRAMES`]
    /// frames of every channel); returns the frames written.
    ///
    /// # Errors
    ///
    /// [`OpusError`] for a packet that does not decode.
    fn decode(&mut self, packet: &[u8], pcm: &mut [f32]) -> Result<usize, OpusError>;

    /// Forgets the stream's history.
    fn reset(&mut self);
}

/// Makes a decoder for a stream of `channels`.
pub type OpusDecoderFactory = fn(channels: usize) -> Box<dyn OpusDecoder>;

/// The decoder used until a real one exists: silence, as long as the
/// packet lasts.
#[derive(Debug, Clone, Copy)]
pub struct SilentOpus {
    channels: usize,
}

impl SilentOpus {
    /// A silent decoder, boxed, as an [`OpusDecoderFactory`] makes it.
    #[must_use]
    pub fn boxed(channels: usize) -> Box<dyn OpusDecoder> {
        Box::new(Self { channels })
    }
}

impl OpusDecoder for SilentOpus {
    fn decode(&mut self, packet: &[u8], pcm: &mut [f32]) -> Result<usize, OpusError> {
        let frames = packet_frames(packet).ok_or(OpusError)?;
        pcm.get_mut(..frames * self.channels)
            .ok_or(OpusError)?
            .fill(0.0);
        Ok(frames)
    }

    fn reset(&mut self) {}
}

/// `vi-formats`' Opus decoder: one per stream, made when it is activated.
#[derive(Debug)]
pub struct FormatsOpus {
    decoder: vi_formats::opus::Decoder,
}

impl FormatsOpus {
    /// A decoder of `channels`, boxed, as an [`OpusDecoderFactory`] makes
    /// it; [`SilentOpus`] for a count `vi-formats` refuses (activation
    /// allows only 1 and 2, which it takes).
    #[must_use]
    pub fn boxed(channels: usize) -> Box<dyn OpusDecoder> {
        match vi_formats::opus::Decoder::new(channels) {
            Ok(decoder) => Box::new(Self { decoder }),
            Err(error) => {
                tracing::debug!(%error, "audio decoder: a silent stream instead");
                SilentOpus::boxed(channels)
            }
        }
    }
}

impl OpusDecoder for FormatsOpus {
    fn decode(&mut self, packet: &[u8], pcm: &mut [f32]) -> Result<usize, OpusError> {
        self.decoder.decode(packet, pcm).map_err(|_| OpusError)
    }

    fn reset(&mut self) {
        self.decoder.reset();
    }
}

/// Samples per channel at 48 kHz in an Opus packet, from its table of
/// contents; `None` for an empty or malformed packet.
#[must_use]
pub fn packet_frames(packet: &[u8]) -> Option<usize> {
    let toc = *packet.first()?;
    let config = usize::from(toc >> 3);
    let per_frame = match config {
        0..=11 => [480, 960, 1920, 2880][config % 4],
        12..=15 => [480, 960][config % 2],
        _ => [120, 240, 480, 960][config % 4],
    };
    let count = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => usize::from(*packet.get(1)? & 0x3f),
    };
    let total = per_frame * count;
    (count > 0 && total <= MAX_FRAMES).then_some(total)
}

/// One connection.
pub(crate) struct Connection {
    memory: HostMemory,
    event: Option<OwnedHandle>,
    options: u32,
    per_stream: u32,
    state: Mutex<State>,
}

/// An active stream.
struct Stream {
    decoder: Box<dyn OpusDecoder>,
    channels: usize,
}

struct State {
    decoders: Vec<Option<Stream>>,
    /// Results not yet taken, per stream.
    queued: Vec<u32>,
    results: VecDeque<ApuResult>,
    commands: u32,
    dequeued: u32,
    pcm: Box<[f32]>,
}

impl std::fmt::Debug for Connection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Connection")
            .field("memory", &self.memory.len())
            .finish_non_exhaustive()
    }
}

/// The decoder's connections.
#[derive(Debug)]
pub(crate) struct Xapu {
    connections: HandleTable<Connection>,
    factory: OpusDecoderFactory,
}

impl Xapu {
    pub(crate) fn new(factory: OpusDecoderFactory) -> Self {
        Self {
            connections: HandleTable::with_capacity(MAX_CONNECTIONS),
            factory,
        }
    }

    /// Connections open now.
    pub(crate) fn open(&self) -> usize {
        self.connections.open_count()
    }

    /// `XApuConnect`: the handle and what the title gets.
    pub(crate) fn connect(&self, input: &ConnectInput) -> Result<(usize, ConnectOutput), HRESULT> {
        validate(input)?;
        let memory = HostMemory::zeroed(input.memory as usize, 16).ok_or(E_OUTOFMEMORY)?;
        let event = if input.options & RESULT_EVENT == 0 {
            None
        } else {
            Some(new_event().ok_or(E_OUTOFMEMORY)?)
        };
        let output = ConnectOutput {
            memory: memory.as_ptr().cast(),
            result_event: event
                .as_ref()
                .map_or(std::ptr::null_mut(), AsRawHandle::as_raw_handle),
        };
        let streams = input.streams as usize;
        let per_stream = input.commands_per_stream;
        let connection = Connection {
            memory,
            event,
            options: input.options,
            per_stream,
            state: Mutex::new(State {
                decoders: (0..streams).map(|_| None).collect(),
                queued: vec![0; streams],
                results: VecDeque::with_capacity(streams * per_stream as usize),
                commands: 0,
                dequeued: 0,
                pcm: vec![0.0; MAX_FRAMES * 2].into_boxed_slice(),
            }),
        };
        let handle = self
            .connections
            .insert(connection)
            .map_err(|_| E_OUTOFMEMORY)?;
        tracing::info!(streams, memory = input.memory, "audio decoder connected");
        Ok((handle.raw(), output))
    }

    /// `XApuDisconnect`.
    pub(crate) fn disconnect(&self, handle: usize) -> HRESULT {
        let Some(handle) = TitleHandle::from_raw(handle) else {
            return E_INVALIDARG;
        };
        match self.connections.close(handle) {
            Ok(connection) => {
                drop(connection);
                S_OK
            }
            Err(_) => E_INVALIDARG,
        }
    }

    fn with<R>(&self, handle: usize, failure: R, call: impl FnOnce(&Connection) -> R) -> R {
        let connection = TitleHandle::from_raw(handle).and_then(|h| self.connections.get(h).ok());
        connection.map_or(failure, |connection| call(&connection))
    }

    /// `XApuEnqueueCommand`: runs the command `bytes` (its id first) and
    /// queues its result; the commands queued so far.
    ///
    /// # Safety
    ///
    /// `command` is readable as the command its kind names, and a process
    /// command's packet and output are readable and writable for their
    /// lengths.
    pub(crate) unsafe fn enqueue(
        &self,
        handle: usize,
        command: *const CommandId,
    ) -> Result<u32, HRESULT> {
        self.with(handle, Err(E_INVALIDARG), |connection| {
            // SAFETY: the caller's promise.
            unsafe { enqueue(connection, self.factory, command) }
        })
    }

    /// `XApuDequeueResult`.
    pub(crate) fn dequeue(&self, handle: usize) -> Result<ApuResult, HRESULT> {
        self.with(handle, Err(E_INVALIDARG), |connection| {
            let mut state = lock(connection);
            let result = state.results.pop_front().ok_or(PENDING_RESULTS)?;
            let stream = result.id.stream as usize;
            state.queued[stream] -= 1;
            state.dequeued = state.dequeued.wrapping_add(1);
            Ok(result)
        })
    }

    /// `XApuGetResultCount`: results waiting and results taken so far.
    pub(crate) fn result_count(&self, handle: usize) -> (u32, u32) {
        self.with(handle, (0, 0), |connection| {
            let state = lock(connection);
            let waiting = u32::try_from(state.results.len()).unwrap_or(u32::MAX);
            (waiting, state.dequeued)
        })
    }
}

fn lock(connection: &Connection) -> MutexGuard<'_, State> {
    connection
        .state
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn validate(input: &ConnectInput) -> Result<(), HRESULT> {
    if !(1..=MAX_STREAMS).contains(&input.streams)
        || !(1..=MAX_COMMANDS_PER_STREAM).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return Err(E_INVALIDARG);
    }
    if input.process != DECODE_OPUS {
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return Err(E_NOTIMPL);
    }
    if input.frames_per_output != 0 {
        return Err(E_INVALIDARG);
    }
    Ok(())
}

/// An auto-reset event, unnamed, owned.
fn new_event() -> Option<OwnedHandle> {
    // SAFETY: no attributes, no name.
    let raw = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
    // SAFETY: a new handle owned by no one else.
    (!raw.is_null()).then(|| unsafe { OwnedHandle::from_raw_handle(raw) })
}

/// Runs one command on `connection`.
///
/// # Safety
///
/// As [`Xapu::enqueue`].
unsafe fn enqueue(
    connection: &Connection,
    factory: OpusDecoderFactory,
    command: *const CommandId,
) -> Result<u32, HRESULT> {
    // SAFETY: every command starts with an id.
    let id = unsafe { command.read_unaligned() };
    let mut state = lock(connection);
    let stream = id.stream as usize;
    if stream >= state.decoders.len() {
        return Err(INVALID_STREAM);
    }
    if state.queued[stream] >= connection.per_stream {
        return Err(QUEUE_FULL);
    }
    let mut result = empty_result(id);
    match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let channels = unsafe { command.cast::<Activate>().read_unaligned() }.channels;
            result.error = activate(&mut state.decoders[stream], channels, factory);
        }
        DEACTIVATE => state.decoders[stream] = None,
        RESET => {
            if let Some(active) = &mut state.decoders[stream] {
                active.decoder.reset();
            }
        }
        NOTIFY => {}
        PROCESS => {
            // SAFETY: a process command is this struct.
            let process = unsafe { command.cast::<Process>().read_unaligned() };
            let state = &mut *state;
            match &mut state.decoders[stream] {
                Some(active) => {
                    let options = connection.options;
                    // SAFETY: the caller's promise for the packet and output.
                    unsafe { run_process(active, &mut state.pcm, options, &process, &mut result) };
                }
                None => result.error = INVALID_STREAM,
            }
        }
        _ => return Err(INVALID_COMMAND),
    }
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    state.results.push_back(result);
    let commands = state.commands;
    drop(state);
    if id.options & SIGNAL != 0
        && let Some(event) = &connection.event
    {
        // SAFETY: our own event.
        unsafe { SetEvent(event.as_raw_handle()) };
    }
    Ok(commands)
}

fn empty_result(id: CommandId) -> ApuResult {
    ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: 0,
        pitch: 1.0,
        input_length: 0,
        input: 0,
    }
}

fn activate(stream: &mut Option<Stream>, channels: u32, factory: OpusDecoderFactory) -> HRESULT {
    if stream.is_some() {
        ALREADY_ACTIVE
    } else if !(1..=2).contains(&channels) {
        E_INVALIDARG
    } else {
        let channels = channels as usize;
        *stream = Some(Stream {
            decoder: factory(channels),
            channels,
        });
        S_OK
    }
}

/// Decodes one packet into the command's output.
///
/// # Safety
///
/// The command's packet and output are readable and writable for their
/// lengths.
unsafe fn run_process(
    stream: &mut Stream,
    pcm: &mut [f32],
    options: u32,
    command: &Process,
    result: &mut ApuResult,
) {
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input == 0 || output == 0 || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the caller's promise.
    let packet = unsafe { std::slice::from_raw_parts(input as *const u8, input_length as usize) };
    let channels = stream.channels;
    let Ok(decoded) = stream.decoder.decode(packet, pcm) else {
        result.error = BAD_PACKET;
        return;
    };
    let decoded = decoded.min(MAX_FRAMES);
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let bytes = frames * channels * 4;
    // SAFETY: `bytes` is at most `output_length`, which the caller promised.
    let out = unsafe { std::slice::from_raw_parts_mut(output as *mut u8, bytes) };
    let kept = &pcm[first * channels..(first + frames) * channels];
    write_pcm(out, kept, channels, options & DEINTERLEAVED_OUTPUT != 0);
    result.frames = u32::try_from(frames).unwrap_or(u32::MAX);
    result.output_length = u32::try_from(bytes).unwrap_or(u32::MAX);
}

/// Writes `samples` (interleaved) into `out` as little-endian floats,
/// interleaved or one channel after the other.
fn write_pcm(out: &mut [u8], samples: &[f32], channels: usize, deinterleaved: bool) {
    let (cells, _) = out.as_chunks_mut::<4>();
    if deinterleaved && channels == 2 {
        let frames = samples.len() / 2;
        for (frame, pair) in samples.as_chunks::<2>().0.iter().enumerate() {
            cells[frame] = pair[0].to_le_bytes();
            cells[frames + frame] = pair[1].to_le_bytes();
        }
    } else {
        for (cell, sample) in cells.iter_mut().zip(samples) {
            *cell = sample.to_le_bytes();
        }
    }
}

#[cfg(test)]
#[path = "xapu_tests.rs"]
mod tests;
