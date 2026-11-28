//! The console's audio DSP, `chad.dll`: streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! **The console's contract.** `XDspConnectWithMaximumStreamLimit(base,
//! length, ir_seconds, max_streams, max_channels, out)` connects once with a
//! memory block for the DSP. `XDspActivate(dsp, desc, status, stream)`
//! makes a stream and hands back a status block: its second word is the
//! ticket of the last completed command and its fourth that command's
//! result; the title checks it one block later and treats a late command
//! as an overrun. `XDspSubmitCommand(stream, command, ticket)` submits one
//! block (gains, an input and an output buffer). A convolution stream is
//! mono or stereo with blocks of 512 or 1024 frames; other transforms are
//! mono with blocks of 512 to 2048; option bits 2 and 8 need stereo, and 4
//! is not for convolution.
//!
//! **What we do.** Commands complete when submitted, and their output is
//! silence: the hardware takes impulse responses in its own partitioned
//! frequency-domain layout, which is not known, so reverb returns are dry.
//! Connections and streams are title handles; a connection holds at most
//! the streams it was connected for, [`MAX_STREAMS`] at most.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::com::{E_INVALIDARG, E_OUTOFMEMORY, HRESULT, S_OK};
use crate::handles::{HandleTable, TitleHandle};

/// The most connections at once.
pub const MAX_CONNECTIONS: usize = 8;
/// The most streams of one connection, and of all.
pub const MAX_STREAMS: u32 = 256;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream.
const STEREO_OPTIONS: u32 = 2 | 8;
/// The option bit convolution refuses.
const NOT_FOR_CONVOLUTION: u32 = 4;

/// What activation describes.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct StreamDesc {
    /// The transform.
    pub kind: u32,
    /// Options.
    pub options: u32,
    /// Frames per block.
    pub frames: u32,
    /// Channels.
    pub channels: u32,
    /// Floats of the impulse response.
    pub ir_floats: u32,
    /// The impulse response.
    pub ir: u64,
}

/// The status block a stream's owner polls.
#[repr(C)]
#[derive(Debug, Default)]
pub struct Status {
    /// The last ticket submitted.
    pub submitted: AtomicU32,
    /// The last ticket completed.
    pub completed: AtomicU32,
    /// Unused.
    pub reserved: AtomicU32,
    /// The last completed command's result.
    pub result: AtomicU32,
}

/// One block of work.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Command {
    /// Gains.
    pub gains: [f32; 2],
    /// The input block.
    pub input: u64,
    /// The output block.
    pub output: u64,
    /// Unused.
    pub reserved: u64,
}

/// A connection.
#[derive(Debug)]
pub(crate) struct Connection {
    max_streams: u32,
    active: Mutex<u32>,
}

/// A stream: its shape and its status block, at a fixed address.
#[derive(Debug)]
pub(crate) struct Stream {
    dsp: TitleHandle,
    samples: usize,
    status: Box<Status>,
}

/// The DSP's connections and streams.
#[derive(Debug)]
pub(crate) struct Dsp {
    connections: HandleTable<Connection>,
    streams: HandleTable<Stream>,
}

impl Dsp {
    pub(crate) fn new() -> Self {
        Self {
            connections: HandleTable::with_capacity(MAX_CONNECTIONS),
            streams: HandleTable::with_capacity(MAX_STREAMS as usize),
        }
    }

    /// Connections and streams open now.
    pub(crate) fn open(&self) -> (usize, usize) {
        (self.connections.open_count(), self.streams.open_count())
    }

    /// `XDspConnectWithMaximumStreamLimit` without the out-parameter.
    pub(crate) fn connect(
        &self,
        base: usize,
        length: u32,
        ir_seconds: u32,
        max_streams: u32,
        max_channels: u32,
    ) -> Result<usize, HRESULT> {
        if base == 0
            || !(0x1_0000..=0x1F40_0000).contains(&length)
            || ir_seconds > 0x80
            || max_streams > MAX_STREAMS
            || max_channels > 2
        {
            return Err(E_INVALIDARG);
        }
        let connection = Connection {
            max_streams,
            active: Mutex::new(0),
        };
        let handle = self.connections.insert(connection);
        tracing::info!(length, max_streams, "audio DSP connected");
        handle.map(TitleHandle::raw).map_err(|_| E_OUTOFMEMORY)
    }

    /// `XDspDisconnect`.
    pub(crate) fn disconnect(&self, dsp: usize) -> HRESULT {
        let closed = TitleHandle::from_raw(dsp).map(|h| self.connections.close(h));
        if matches!(closed, Some(Ok(_))) {
            S_OK
        } else {
            E_INVALIDARG
        }
    }

    /// `XDspActivate`: the stream's handle and its status block.
    pub(crate) fn activate(
        &self,
        dsp: usize,
        desc: &StreamDesc,
    ) -> Result<(usize, usize), HRESULT> {
        let handle = TitleHandle::from_raw(dsp).ok_or(E_INVALIDARG)?;
        let connection = self.connections.get(handle).map_err(|_| E_INVALIDARG)?;
        if !valid(desc) {
            return Err(E_INVALIDARG);
        }
        let mut active = connection
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *active >= connection.max_streams {
            return Err(E_OUTOFMEMORY);
        }
        let status = Box::new(Status::default());
        let status_address = std::ptr::from_ref(&*status) as usize;
        let stream = Stream {
            dsp: handle,
            samples: (desc.frames * desc.channels) as usize,
            status,
        };
        let stream = self.streams.insert(stream).map_err(|_| E_OUTOFMEMORY)?;
        *active += 1;
        Ok((stream.raw(), status_address))
    }

    /// `XDspDeactivate`.
    pub(crate) fn deactivate(&self, stream: usize) -> HRESULT {
        let Some(Ok(stream)) = TitleHandle::from_raw(stream).map(|h| self.streams.close(h)) else {
            return E_INVALIDARG;
        };
        if let Ok(connection) = self.connections.get(stream.dsp) {
            let mut active = connection
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *active = active.saturating_sub(1);
        }
        S_OK
    }

    /// `XDspSubmitCommand`: completes the command at once; its ticket.
    ///
    /// # Safety
    ///
    /// The command's output is null or writable for one block of the
    /// stream.
    pub(crate) unsafe fn submit(&self, stream: usize, command: &Command) -> Result<u32, HRESULT> {
        let handle = TitleHandle::from_raw(stream).ok_or(E_INVALIDARG)?;
        let stream = self.streams.get(handle).map_err(|_| E_INVALIDARG)?;
        if command.output != 0 {
            let output = command.output as *mut f32;
            // SAFETY: the caller's promise.
            unsafe { output.write_bytes(0, stream.samples) };
        }
        let status = &stream.status;
        let ticket = status
            .submitted
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        status.result.store(S_OK.cast_unsigned(), Ordering::Release);
        status.completed.store(ticket, Ordering::Release);
        Ok(ticket)
    }
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stereo_convolution() -> StreamDesc {
        StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: 0,
        }
    }

    #[test]
    fn a_convolution_stream_completes_each_block_with_silence() {
        let dsp = Dsp::new();
        let base = [0_u8; 16];
        let connection = dsp
            .connect(base.as_ptr() as usize, 0x10_0000, 24, 0x80, 1)
            .unwrap();
        let (stream, status) = dsp.activate(connection, &stereo_convolution()).unwrap();
        let mut output = vec![1.0_f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: 0,
            output: output.as_mut_ptr() as u64,
            reserved: 0,
        };
        // SAFETY: the output holds one stereo block of 1024 frames.
        let ticket = unsafe { dsp.submit(stream, &command) }.unwrap();
        // SAFETY: the stream's status block, alive while it is active.
        let status = unsafe { &*(status as *const Status) };
        assert_eq!(status.completed.load(Ordering::Acquire), ticket);
        assert_eq!(status.result.load(Ordering::Acquire), 0);
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(dsp.deactivate(stream), S_OK);
        assert_eq!(dsp.deactivate(stream), E_INVALIDARG);
        assert_eq!(dsp.disconnect(connection), S_OK);
        assert_eq!(dsp.open(), (0, 0));
    }

    #[test]
    fn stream_shapes_are_checked() {
        let dsp = Dsp::new();
        let connection = dsp.connect(16, 0x10_0000, 24, 1, 2).unwrap();
        let mono = StreamDesc {
            channels: 1,
            ..stereo_convolution()
        };
        assert_eq!(dsp.activate(connection, &mono), Err(E_INVALIDARG));
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            frames: 0x800,
            ..stereo_convolution()
        };
        let (stream, _) = dsp.activate(connection, &transform).unwrap();
        assert_eq!(dsp.activate(connection, &transform), Err(E_OUTOFMEMORY));
        assert_eq!(dsp.deactivate(stream), S_OK);
        assert_eq!(dsp.disconnect(connection), S_OK);
        assert_eq!(dsp.connect(0, 0x10_0000, 0, 1, 1), Err(E_INVALIDARG));
        assert_eq!(dsp.connect(16, 0x10, 0, 1, 1), Err(E_INVALIDARG));
        assert_eq!(dsp.activate(0x1234, &transform), Err(E_INVALIDARG));
    }
}
