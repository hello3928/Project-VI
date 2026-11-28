//! A `DirectStorage` queue: its commands, its thread, and running requests.
//!
//! Commands wait in `pending` until a submit moves them to `submitted`,
//! which the queue's thread runs in order, one at a time. A status entry
//! completes when the thread reaches it, so every request before it has
//! finished; it takes the first failure since the last status entry.
//! Closing drops what has not started, so its status entries stay pending,
//! and joins the thread, which finishes the request it is running.

use std::collections::VecDeque;
use std::os::windows::io::{AsRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vi_core::RateLimited;
use windows_sys::Win32::Storage::FileSystem::ReadFile;
use windows_sys::Win32::System::IO::OVERLAPPED;

use crate::com::{
    E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_PENDING, HRESULT, S_OK, from_win32,
};
use crate::storage::{
    Compression, DecompressError, MAX_QUEUE_CAPACITY, MAX_STAGING_BYTES, Storage,
};

/// Options: inflate zlib.
pub const ZLIB: u64 = 1;
/// Options: the `BCPack` BC format, bits 1-4 (0 for none).
pub const BCPACK: u64 = 0xF << 1;
/// Options: the destination is a list of physical pages.
pub const PAGE_DESTINATION: u64 = 1 << 21;
/// Options: the source is memory, not a file.
pub const MEMORY_SOURCE: u64 = 1 << 22;
/// Options this queue runs; any other bit fails a request with
/// `E_NOTIMPL`.
pub const SUPPORTED: u64 = ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE;
/// Bytes of one physical page.
pub const PAGE: usize = 64 << 10;
/// A read past the end of its file.
pub const END_OF_FILE: HRESULT = from_win32(38);
/// Data that does not decode.
pub const INVALID_DATA: HRESULT = from_win32(13);
/// The longest an enqueue waits for room before the command is dropped.
pub const ENQUEUE_WAIT: Duration = Duration::from_secs(60);
/// The longest host read at once.
const READ_CHUNK: usize = 1 << 30;

static NO_DECOMPRESSOR: RateLimited =
    RateLimited::new("a DirectStorage request needs a decompressor that is not installed");
static NO_PAGES: RateLimited =
    RateLimited::new("a DirectStorage request into physical pages has no page writer");
static DROPPED: RateLimited =
    RateLimited::new("a DirectStorage queue stayed full; a command was dropped");
static FAILED: RateLimited = RateLimited::new("a DirectStorage request failed");

/// A file a request reads, shared by its file object and its requests.
#[derive(Debug)]
pub struct HostFile(pub(crate) OwnedHandle);

/// A status array's entries.
#[derive(Debug)]
pub struct StatusEntries(Box<[AtomicI32]>);

impl StatusEntries {
    /// `count` entries, each success.
    #[must_use]
    pub fn new(count: u32) -> Self {
        Self((0..count).map(|_| AtomicI32::new(S_OK)).collect())
    }

    /// Entry `index`.
    #[must_use]
    pub fn get(&self, index: u32) -> Option<HRESULT> {
        self.0
            .get(index as usize)
            .map(|e| e.load(Ordering::Acquire))
    }

    fn set(&self, index: u32, value: HRESULT) {
        if let Some(entry) = self.0.get(index as usize) {
            entry.store(value, Ordering::Release);
        }
    }

    /// The number of entries.
    #[must_use]
    pub fn len(&self) -> u32 {
        u32::try_from(self.0.len()).unwrap_or(u32::MAX)
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Where a read takes its bytes.
#[derive(Debug, Clone)]
pub enum Source {
    /// A file, from an offset.
    File(Arc<HostFile>, u64),
    /// Title memory at an address.
    Memory(u64),
}

/// One read request, as the title described it.
#[derive(Debug, Clone)]
pub struct Read {
    /// Options.
    pub options: u64,
    /// The destination address, or the page list.
    pub destination: u64,
    /// Into the first page, for a page destination.
    pub page_offset: u64,
    /// Destination bytes.
    pub destination_size: u32,
    /// The source.
    pub source: Source,
    /// Source bytes.
    pub source_size: u32,
    /// Bytes zlib inflates to before `BCPack`.
    pub intermediate_size: u32,
}

/// One command.
#[derive(Debug)]
enum Command {
    Read(Read),
    Status(Arc<StatusEntries>, u32),
}

impl Command {
    fn holds_pages(&self) -> bool {
        matches!(self, Self::Read(read) if read.options & PAGE_DESTINATION != 0)
    }
}

#[derive(Debug)]
struct State {
    capacity: usize,
    pending: VecDeque<Command>,
    submitted: VecDeque<Command>,
    running: bool,
    closed: bool,
    failure: HRESULT,
}

impl State {
    fn entries(&self) -> usize {
        self.pending.len() + self.submitted.len() + usize::from(self.running)
    }

    /// Moves pending commands to the thread: all of them, or only those
    /// before the first read into pages.
    fn submit(&mut self, all: bool) {
        while let Some(command) = self.pending.front() {
            if !all && command.holds_pages() {
                return;
            }
            if let Some(command) = self.pending.pop_front() {
                self.submitted.push_back(command);
            }
        }
    }
}

#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
    work: Condvar,
    space: Condvar,
    storage: Arc<Storage>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A queue and its thread.
#[derive(Debug)]
pub struct QueueEngine {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl QueueEngine {
    /// A queue of `capacity` commands (2 to [`MAX_QUEUE_CAPACITY`]) over
    /// `storage`'s seams, its thread started.
    ///
    /// # Errors
    ///
    /// The thread did not start.
    pub fn new(storage: Arc<Storage>, capacity: usize) -> std::io::Result<Self> {
        let capacity = capacity.clamp(2, MAX_QUEUE_CAPACITY);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                capacity,
                pending: VecDeque::with_capacity(capacity),
                submitted: VecDeque::with_capacity(capacity),
                running: false,
                closed: false,
                failure: S_OK,
            }),
            work: Condvar::new(),
            space: Condvar::new(),
            storage,
        });
        let for_thread = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("vi DirectStorage queue".into())
            .spawn(move || run(&for_thread))?;
        Ok(Self {
            shared,
            worker: Mutex::new(Some(worker)),
        })
    }

    /// `EnqueueRequest`.
    pub fn enqueue_read(&self, read: Read) {
        self.enqueue(Command::Read(read));
    }

    /// `EnqueueStatus`: the entry is pending from now.
    pub fn enqueue_status(&self, entries: Arc<StatusEntries>, index: u32) {
        if index >= entries.len() {
            return;
        }
        entries.set(index, E_PENDING);
        self.enqueue(Command::Status(entries, index));
    }

    /// Queues `command`, waiting for room up to [`ENQUEUE_WAIT`]; at half
    /// the capacity the queue submits itself.
    fn enqueue(&self, command: Command) {
        let deadline = Instant::now() + ENQUEUE_WAIT;
        let mut state = self.shared.lock();
        while !state.closed && state.entries() + 1 >= state.capacity {
            if state.submitted.is_empty() && !state.running {
                // Only unsubmitted commands fill it: run them.
                state.submit(true);
                self.shared.work.notify_one();
            }
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                drop(state);
                DROPPED.hit();
                return;
            };
            state = self
                .shared
                .space
                .wait_timeout(state, left.min(Duration::from_millis(100)))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        if state.closed {
            return;
        }
        state.pending.push_back(command);
        if state.pending.len() >= (state.capacity / 2).max(1) {
            state.submit(false);
            self.shared.work.notify_one();
        }
    }

    /// `Submit`.
    pub fn submit(&self) {
        self.shared.lock().submit(true);
        self.shared.work.notify_one();
    }

    /// `Close`: drops what has not started and joins the thread.
    pub fn close(&self) {
        let dropped = {
            let mut state = self.shared.lock();
            state.closed = true;
            let mut dropped = std::mem::take(&mut state.pending);
            dropped.append(&mut state.submitted);
            dropped
        };
        drop(dropped);
        self.shared.work.notify_all();
        self.shared.space.notify_all();
        let worker = self
            .worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(worker) = worker {
            // A panic on the thread is a bug the panic hook logged.
            let _ = worker.join();
        }
    }
}

impl Drop for QueueEngine {
    fn drop(&mut self) {
        self.close();
    }
}

/// Buffers a queue's thread reuses.
#[derive(Debug, Default)]
struct Staging {
    source: Vec<u8>,
    out: Vec<u8>,
    pages: Vec<u64>,
}

/// The queue's thread: runs submitted commands until the queue closes.
fn run(shared: &Shared) {
    let mut staging = Staging::default();
    loop {
        let command = {
            let mut state = shared.lock();
            while state.submitted.is_empty() && !state.closed {
                state = shared
                    .work
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if state.closed {
                return;
            }
            state.running = true;
            state.submitted.pop_front()
        };
        let result = match &command {
            Some(Command::Read(read)) => execute(&shared.storage, read, &mut staging),
            _ => S_OK,
        };
        let mut state = shared.lock();
        state.running = false;
        match command {
            Some(Command::Read(_)) => {
                if result != S_OK {
                    FAILED.hit();
                    if state.failure == S_OK {
                        state.failure = result;
                    }
                }
            }
            Some(Command::Status(entries, index)) => {
                let failure = std::mem::replace(&mut state.failure, S_OK);
                entries.set(index, failure);
            }
            None => {}
        }
        drop(state);
        shared.space.notify_all();
    }
}

/// The compression `options` name, if any.
fn compression(options: u64) -> Option<Compression> {
    let bc = u8::try_from((options & BCPACK) >> 1).unwrap_or(0);
    match (options & ZLIB != 0, bc) {
        (false, 0) => None,
        (true, 0) => Some(Compression::Zlib),
        (false, bc) => Some(Compression::BcPack(bc)),
        (true, bc) => Some(Compression::ZlibThenBcPack(bc)),
    }
}

/// Runs one read.
fn execute(storage: &Storage, read: &Read, staging: &mut Staging) -> HRESULT {
    if read.options & !SUPPORTED != 0 {
        return E_NOTIMPL;
    }
    if read.destination == 0 || matches!(read.source, Source::Memory(0)) {
        return E_INVALIDARG;
    }
    let source_len = read.source_size as usize;
    let result = match compression(read.options) {
        None => {
            if read.source_size > read.destination_size {
                return E_INVALIDARG;
            }
            fill(
                storage,
                read,
                source_len,
                &mut staging.out,
                &mut staging.pages,
                |out| read_source(read, out),
            )
        }
        Some(compression) => {
            let Some(decompressor) = storage.decompressor() else {
                NO_DECOMPRESSOR.hit();
                return E_NOTIMPL;
            };
            let source = match source_bytes(read, &mut staging.source) {
                Ok(source) => source,
                Err(error) => return error,
            };
            let len = read.destination_size as usize;
            let intermediate = read.intermediate_size as usize;
            fill(
                storage,
                read,
                len,
                &mut staging.out,
                &mut staging.pages,
                |out| {
                    decompressor
                        .decompress(compression, source, intermediate, out)
                        .map_err(|error| match error {
                            DecompressError::Unsupported => E_NOTIMPL,
                            DecompressError::Invalid => INVALID_DATA,
                        })
                },
            )
        }
    };
    result.err().unwrap_or(S_OK)
}

/// The source's bytes: title memory, or read into `buffer`.
fn source_bytes<'a>(read: &Read, buffer: &'a mut Vec<u8>) -> Result<&'a [u8], HRESULT> {
    let len = read.source_size as usize;
    if let Source::Memory(address) = read.source {
        // SAFETY: the title's source, readable for its size while the
        // request runs, as DirectStorage requires.
        return Ok(unsafe { std::slice::from_raw_parts(address as *const u8, len) });
    }
    if len > MAX_STAGING_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    buffer.resize(len, 0);
    read_source(read, &mut buffer[..len])?;
    Ok(&buffer[..len])
}

/// Fills the first `len` bytes of the destination with `produce`: title
/// memory directly, or physical pages through a buffer.
fn fill(
    storage: &Storage,
    read: &Read,
    len: usize,
    out: &mut Vec<u8>,
    pages: &mut Vec<u64>,
    produce: impl FnOnce(&mut [u8]) -> Result<(), HRESULT>,
) -> Result<(), HRESULT> {
    if read.options & PAGE_DESTINATION == 0 {
        let address = usize::try_from(read.destination).map_err(|_| E_INVALIDARG)?;
        crate::runtime::runtime().will_write(address, len);
        // SAFETY: the title's destination, writable for its size while the
        // request runs, as DirectStorage requires; `len` is at most it.
        let target = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, len) };
        return produce(target);
    }
    let Some(writer) = storage.pages() else {
        NO_PAGES.hit();
        return Err(E_NOTIMPL);
    };
    let offset = (read.page_offset & 0xffff) as usize;
    let count = (offset + len).div_ceil(PAGE);
    pages.clear();
    let list = read.destination as *const u64;
    // SAFETY: the title's page list, one entry per page the bytes touch.
    pages.extend((0..count).map(|page| unsafe { list.wrapping_add(page).read_unaligned() }));
    if len > MAX_STAGING_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    out.resize(len, 0);
    produce(&mut out[..len])?;
    writer
        .write(pages, offset, &out[..len])
        .map_err(|_| E_INVALIDARG)
}

/// Reads the source into `out` (its length).
fn read_source(read: &Read, out: &mut [u8]) -> Result<(), HRESULT> {
    match &read.source {
        Source::Memory(address) => {
            // SAFETY: the title's source, readable for its size.
            let from = unsafe { std::slice::from_raw_parts(*address as *const u8, out.len()) };
            out.copy_from_slice(from);
            Ok(())
        }
        Source::File(file, offset) => read_file(file, *offset, out),
    }
}

/// Positioned reads of `file` from `offset` until `out` is full. Bounded by
/// `out`'s length in chunks of [`READ_CHUNK`].
fn read_file(file: &HostFile, offset: u64, out: &mut [u8]) -> Result<(), HRESULT> {
    let mut done = 0;
    for _ in 0..=out.len() / READ_CHUNK + 1 {
        if done == out.len() {
            return Ok(());
        }
        let chunk = (out.len() - done).min(READ_CHUNK);
        let at = offset + done as u64;
        let mut overlapped = OVERLAPPED::default();
        overlapped.Anonymous.Anonymous.Offset = (at & 0xffff_ffff) as u32;
        overlapped.Anonymous.Anonymous.OffsetHigh = (at >> 32) as u32;
        let mut read = 0;
        // SAFETY: our open file, a buffer of `chunk` bytes, locals.
        let ok = unsafe {
            ReadFile(
                file.0.as_raw_handle(),
                out[done..].as_mut_ptr(),
                u32::try_from(chunk).unwrap_or(u32::MAX),
                &raw mut read,
                &raw mut overlapped,
            )
        };
        if ok == 0 {
            let error = crate::boundary::last_error();
            return Err(if error == 38 {
                END_OF_FILE
            } else {
                from_win32(error)
            });
        }
        if read == 0 {
            return Err(END_OF_FILE);
        }
        done += read as usize;
    }
    Err(E_FAIL)
}

#[cfg(test)]
#[path = "queue_tests.rs"]
mod tests;
