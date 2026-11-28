//! The audio coprocessor: its command and message queues.
//!
//! **The console's contract.** `AcpHalCreate` makes an object with six
//! methods, in this order: `Connect(commands, messages)`, `Disconnect`,
//! `SubmitCommand(command, id, frame, data, notification)`,
//! `PopMessage(out) -> bool`, `GetMessageCount` and `Release`. Commands run
//! on the coprocessor; the title registers for kinds of message (command 2
//! adds a mask, 3 removes one) and pops them: a command with a non-zero id
//! is acknowledged with "command completed" (its command, id and audio
//! frame), a flowgraph load (1) with "flowgraph completed", and a
//! disconnect with "disconnected". A non-zero notification is the device
//! address of a word the coprocessor sets to 1 when the command is done.
//! A full message queue drops a message and counts it in the next one
//! queued.
//!
//! **What we do.** Every command completes when submitted. The XMA
//! commands (enable 5, enable by mask 6, disable 7, disable by mask 8,
//! move the read block 18) reach the voices ([`crate::audio::xma`]);
//! other commands are acknowledged and not carried out, and each kind is
//! logged once. Audio frames are 128 samples at 48 kHz from the object's
//! creation. The queue holds what `Connect` asks for, at most
//! [`MAX_MESSAGES`].

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::audio::AudioHw;
use crate::com::{
    C_FALSE, C_TRUE, CBool, Census, E_FAIL, E_INVALIDARG, E_POINTER, HRESULT, Methods, S_OK,
    write_out,
};

/// The most messages a queue holds.
pub const MAX_MESSAGES: usize = 1 << 14;

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;
const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

/// Message kinds.
const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames per second: 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u128 = 375;

/// Live coprocessor objects.
pub(crate) static OBJECTS: Census = Census::new();

/// One message as the title pops it.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Message {
    /// Its kind.
    pub kind: u32,
    /// Messages dropped before it.
    pub dropped: u32,
    /// Microseconds since the object was made.
    pub usec: u32,
    /// Its payload.
    pub data: [u8; 16],
}

const _: () = assert!(size_of::<Message>() == 28);

/// An object's queue.
#[derive(Debug)]
struct Queue {
    connected: bool,
    mask: u32,
    messages: VecDeque<Message>,
    capacity: usize,
    dropped: u32,
    since: Instant,
}

impl Queue {
    fn usec(&self) -> u32 {
        u32::try_from(self.since.elapsed().as_micros()).unwrap_or(u32::MAX)
    }

    fn frame(&self) -> u32 {
        let frames = self.since.elapsed().as_micros() * FRAMES_PER_SECOND / 1_000_000;
        u32::try_from(frames).unwrap_or(u32::MAX)
    }

    /// Queues a registered message; a full queue drops it and counts it.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec(),
            data: [0; 16],
        };
        let len = data.len().min(16);
        message.data[..len].copy_from_slice(&data[..len]);
        self.messages.push_back(message);
    }
}

/// The coprocessor object: its method table first, as the title calls it.
#[repr(C)]
pub(crate) struct Acp {
    methods: &'static Methods<6>,
    hw: Arc<AudioHw>,
    queue: Mutex<Queue>,
}

static METHODS: Methods<6> = Methods([
    connect as *const (),
    disconnect as *const (),
    submit as *const (),
    pop_message as *const (),
    message_count as *const (),
    release as *const (),
]);

/// A new object over `hw`, owned by the caller until it is released.
pub(crate) fn create(hw: Arc<AudioHw>) -> *mut Acp {
    OBJECTS.born();
    Box::into_raw(Box::new(Acp {
        methods: &METHODS,
        hw,
        queue: Mutex::new(Queue {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    }))
}

/// The object behind `this`.
///
/// # Safety
///
/// `this` is an object [`create`] made and the title has not released.
unsafe fn acp<'a>(this: *mut Acp) -> &'a Acp {
    // SAFETY: the caller's promise.
    unsafe { &*this }
}

fn queue(acp: &Acp) -> MutexGuard<'_, Queue> {
    acp.queue.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `Connect(commands, messages)`.
unsafe extern "system" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    crate::boundary::guard("IAcpHal::Connect", E_FAIL, || {
        if this.is_null() || commands == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: the title calls methods on an object we made.
        let mut queue = queue(unsafe { acp(this) });
        queue.connected = true;
        queue.capacity = (messages as usize).min(MAX_MESSAGES);
        let capacity = queue.capacity;
        queue.messages.reserve(capacity);
        S_OK
    })
}

/// `Disconnect`.
unsafe extern "system" fn disconnect(this: *mut Acp) -> HRESULT {
    crate::boundary::guard("IAcpHal::Disconnect", E_FAIL, || {
        if this.is_null() {
            return E_POINTER;
        }
        // SAFETY: the title calls methods on an object we made.
        let mut queue = queue(unsafe { acp(this) });
        if !queue.connected {
            return E_FAIL;
        }
        queue.post(DISCONNECTED, &[]);
        queue.connected = false;
        S_OK
    })
}

/// `SubmitCommand(command, id, frame, data, notification)`: done at once.
unsafe extern "system" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    crate::boundary::guard("IAcpHal::SubmitCommand", E_FAIL, || {
        if this.is_null() {
            return E_POINTER;
        }
        // SAFETY: the title calls methods on an object we made.
        let acp = unsafe { acp(this) };
        // SAFETY: the command's data starts with u32 words, as many as the
        // command takes; null for commands without data.
        let words = unsafe { CommandData::new(data.cast()) };
        run(acp, command, id, words);
        if notification != 0 {
            acp.hw.heap.store_u32(notification, 1);
        }
        S_OK
    })
}

/// A command's data words.
#[derive(Debug, Clone, Copy)]
struct CommandData(*const u32);

impl CommandData {
    /// # Safety
    ///
    /// `words` is null or readable for as many words as the command reads.
    const unsafe fn new(words: *const u32) -> Self {
        Self(words)
    }

    fn word(self, at: usize) -> Option<u32> {
        // SAFETY: promised by `new`, for the words its command reads.
        (!self.0.is_null()).then(|| unsafe { self.0.wrapping_add(at).read_unaligned() })
    }
}

/// Carries out `command` and acknowledges it.
fn run(acp: &Acp, command: u32, id: u64, words: CommandData) {
    note_first(acp, command);
    let mut queue = queue(acp);
    match command {
        REGISTER_MESSAGES => queue.mask |= words.word(0).unwrap_or(0),
        UNREGISTER_MESSAGES => queue.mask &= !words.word(0).unwrap_or(0),
        LOAD_FLOWGRAPH => {
            let flowgraph = words.word(1).unwrap_or(0);
            queue.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
        }
        ENABLE_XMA | ENABLE_XMAS | DISABLE_XMA | DISABLE_XMAS | ADVANCE_XMA_READ => {
            xma_command(&acp.hw, command, words);
        }
        _ => {}
    }
    if id != 0 {
        let mut done = [0_u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        let frame = queue.frame();
        done[12..].copy_from_slice(&frame.to_le_bytes());
        queue.post(COMMAND_COMPLETED, &done);
    }
}

/// Logs the first command of each kind.
fn note_first(acp: &Acp, command: u32) {
    if command < 64 {
        let bit = 1_u64 << command;
        if acp.hw.commands_seen.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            tracing::info!(command, "first audio coprocessor command of this kind");
        }
    }
}

/// An XMA command for the voices.
fn xma_command(hw: &AudioHw, command: u32, words: CommandData) {
    let Some(voices) = hw.shape.xma() else {
        return;
    };
    match command {
        ENABLE_XMA => voices.enable(words.word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => voices.disable(words.word(0).unwrap_or(u32::MAX)),
        ADVANCE_XMA_READ => {
            let index = words.word(0).unwrap_or(u32::MAX);
            voices.advance_read(index, words.word(1).unwrap_or(0));
        }
        _ => {
            for index in 0..voices.count() {
                let mask = words.word(index as usize / 32).unwrap_or(0);
                if mask & (1 << (index % 32)) == 0 {
                    continue;
                }
                if command == ENABLE_XMAS {
                    voices.enable(index);
                } else {
                    voices.disable(index);
                }
            }
        }
    }
}

/// `PopMessage(out) -> bool`.
unsafe extern "system" fn pop_message(this: *mut Acp, out: *mut Message) -> CBool {
    crate::boundary::guard("IAcpHal::PopMessage", C_FALSE, || {
        if this.is_null() {
            return C_FALSE;
        }
        // SAFETY: the title calls methods on an object we made.
        let Some(message) = queue(unsafe { acp(this) }).messages.pop_front() else {
            return C_FALSE;
        };
        // SAFETY: the title passes room for one message, or null.
        unsafe { write_out(out, message) };
        C_TRUE
    })
}

/// `GetMessageCount`.
unsafe extern "system" fn message_count(this: *mut Acp) -> u32 {
    crate::boundary::guard("IAcpHal::GetMessageCount", 0, || {
        if this.is_null() {
            return 0;
        }
        // SAFETY: the title calls methods on an object we made.
        let count = queue(unsafe { acp(this) }).messages.len();
        u32::try_from(count).unwrap_or(u32::MAX)
    })
}

/// `Release`: the object is freed.
unsafe extern "system" fn release(this: *mut Acp) {
    crate::boundary::guard("IAcpHal::Release", (), || {
        if this.is_null() {
            return;
        }
        // SAFETY: made by `create` with `Box::into_raw`; released once.
        drop(unsafe { Box::from_raw(this) });
        OBJECTS.died();
    });
}

#[cfg(test)]
#[path = "acp_tests.rs"]
mod tests;
