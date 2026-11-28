//! Frame capture, for checking what we draw: with [`ENV_CAPTURE`] naming
//! a directory, the presented frame is written there as a PNG every
//! [`ENV_CAPTURE_EVERY`] seconds ([`DEFAULT_EVERY_S`] unset) and once
//! more when the title ends ([`Worker::write_last`]).
//!
//! **Rule #1.** A capture is the game's picture, so the directory must be
//! outside the repository: it is checked with `vi_core::ensure_outside_repo`
//! and capture stays off, with a warning, when it is not.
//!
//! **How a frame is read back.** Each present copies the frame into one of
//! [`RING`] readback buffers on the same list as its copy to the back
//! buffer (`crate::xbox::present`). No one waits for it: a later present
//! sees from the queue's completed fence value that the copy is done and
//! marks that buffer ready, keeping only the newest ready one. When a
//! capture is due, the ready buffer goes to the worker thread, which maps
//! it, converts and filters its rows, frees the buffer, and compresses and
//! writes the PNG (`crate::xbox::capture_png`). A present that finds no
//! free buffer (one encoding, one ready, one in flight) copies nothing.
//!
//! **Memory.** The readback buffers are made when the first frame of a
//! size and format is presented, at most [`MAX_SLOT_BYTES`] each; the
//! worker's buffers grow to the largest frame and are reused. Nothing is
//! allocated per frame, and at most [`MAX_FILES`] files are written.
//!
//! The exit capture is the newest frame read back by then, one or two
//! frames before the last present.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use crate::error::{GpuError, Result};
use crate::xbox::capture_png::{self, MAX_SIDE, Pixels, Rows};

/// The directory captures are written to; unset or empty, capture is off.
pub const ENV_CAPTURE: &str = "PVI_CAPTURE";

/// Seconds between captures, [`MIN_EVERY_S`] to [`MAX_EVERY_S`].
pub const ENV_CAPTURE_EVERY: &str = "PVI_CAPTURE_EVERY";

/// Seconds between captures when [`ENV_CAPTURE_EVERY`] is unset.
pub const DEFAULT_EVERY_S: u64 = 10;
/// The shortest interval taken.
pub const MIN_EVERY_S: u64 = 1;
/// The longest interval taken.
pub const MAX_EVERY_S: u64 = 3_600;

/// Readback buffers: one encoding, one ready, one being copied into.
pub(crate) const RING: usize = 3;

/// The largest readback buffer: a 4K frame of 16-bit float channels.
pub(crate) const MAX_SLOT_BYTES: u64 = 3840 * 2160 * 8;

/// The most files one run writes.
pub(crate) const MAX_FILES: u32 = 1_000;

/// How long [`Worker::write_last`] waits for its file.
pub const EXIT_WAIT: Duration = Duration::from_secs(5);

const FREE: u8 = 0;
const RECORDED: u8 = 1;
const PENDING: u8 = 2;
const READY: u8 = 3;
const ENCODING: u8 = 4;

/// Why capture is off.
#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    /// The directory is inside the repository, or cannot be checked.
    #[error(transparent)]
    Policy(#[from] vi_core::PolicyError),
    /// The directory cannot be made.
    #[error("cannot create {path}: {source}")]
    CreateDir {
        /// The directory.
        path: PathBuf,
        /// Why.
        source: std::io::Error,
    },
    /// The interval is not a whole number of seconds in range.
    #[error(
        "{ENV_CAPTURE_EVERY} = {0:?} is not a number of seconds from {MIN_EVERY_S} to {MAX_EVERY_S}"
    )]
    Every(String),
}

/// What capture was asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// Where files go, outside the repository.
    pub dir: PathBuf,
    /// Time between captures.
    pub every: Duration,
}

impl Settings {
    /// The settings `dir` and `every` (the variables' values) ask for:
    /// `None` without a directory. The directory is checked against the
    /// asset policy and made.
    ///
    /// # Errors
    /// [`CaptureError`]: a directory in the repository or one that cannot
    /// be made, or an interval out of range.
    pub fn parse(
        dir: Option<OsString>,
        every: Option<OsString>,
    ) -> core::result::Result<Option<Self>, CaptureError> {
        let Some(dir) = dir.filter(|d| !d.is_empty()).map(PathBuf::from) else {
            return Ok(None);
        };
        let every = match every.map(|e| e.to_string_lossy().trim().to_owned()) {
            None => DEFAULT_EVERY_S,
            Some(text) => text
                .parse::<u64>()
                .ok()
                .filter(|s| (MIN_EVERY_S..=MAX_EVERY_S).contains(s))
                .ok_or(CaptureError::Every(text))?,
        };
        vi_core::ensure_outside_repo(&dir)?;
        std::fs::create_dir_all(&dir).map_err(|source| CaptureError::CreateDir {
            path: dir.clone(),
            source,
        })?;
        Ok(Some(Self {
            dir,
            every: Duration::from_secs(every),
        }))
    }
}

/// The size and pixels of a frame, which its readback buffers are made
/// for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    width: u32,
    height: u32,
    pixels: Pixels,
}

impl Shape {
    fn of(desc: &D3D12_RESOURCE_DESC) -> Option<Self> {
        let width = u32::try_from(desc.Width).ok()?;
        let fits = |side: u32| (1..=MAX_SIDE).contains(&side);
        (fits(width) && fits(desc.Height)).then_some(())?;
        Some(Self {
            width,
            height: desc.Height,
            pixels: Pixels::of(desc.Format)?,
        })
    }
}

/// One readback buffer and what it holds.
struct Slot {
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    bytes: usize,
    shape: Shape,
    /// [`FREE`], [`RECORDED`], [`PENDING`], [`READY`] or [`ENCODING`].
    state: AtomicU8,
    /// The submission that copies into it, while pending.
    ticket: AtomicU64,
    /// The queue that submission went to.
    queue: AtomicU64,
    /// The present it holds.
    present: AtomicU64,
}

// SAFETY: a free-threaded COM object, plain data and atomics.
unsafe impl Send for Slot {}
// SAFETY: as above.
unsafe impl Sync for Slot {}

impl Slot {
    fn claim(&self, from: u8, to: u8) -> bool {
        self.state
            .compare_exchange(from, to, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn is(&self, state: u8) -> bool {
        self.state.load(Ordering::Acquire) == state
    }
}

/// The readback buffers and the present-side state, used by presents.
#[derive(Default)]
struct Ring {
    slots: Vec<Arc<Slot>>,
    /// Buffers of an earlier shape still being copied into.
    retired: Vec<Arc<Slot>>,
    recorded: Option<usize>,
    presents: u64,
    next_due: Option<Instant>,
}

/// What the worker is handed: a ready buffer, and what to name it.
struct Job {
    slot: Arc<Slot>,
    exit: bool,
}

/// What the worker and the presents share.
struct Shared {
    settings: Settings,
    files: AtomicU32,
    /// Exit captures finished, for [`Worker::write_last`].
    exits: Mutex<u32>,
    exited: Condvar,
}

/// The capture worker of a device: the readback ring and the thread that
/// writes files.
pub(crate) struct Worker {
    shared: Arc<Shared>,
    ring: Mutex<Ring>,
    jobs: Option<SyncSender<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl core::fmt::Debug for Worker {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Worker")
            .field("settings", &self.shared.settings)
            .finish_non_exhaustive()
    }
}

impl Worker {
    /// The worker [`ENV_CAPTURE`] asks for, or `None` (capture off; a bad
    /// setting is logged).
    pub(crate) fn from_env() -> Option<Self> {
        let dir = std::env::var_os(ENV_CAPTURE);
        let every = std::env::var_os(ENV_CAPTURE_EVERY);
        match Settings::parse(dir, every) {
            Ok(Some(settings)) => Self::new(settings)
                .inspect_err(|error| tracing::warn!(%error, "frame capture is off"))
                .ok(),
            Ok(None) => None,
            Err(error) => {
                tracing::warn!(%error, "{ENV_CAPTURE}: frame capture is off");
                None
            }
        }
    }

    /// A worker writing to `settings.dir`, its thread started.
    ///
    /// # Errors
    /// [`GpuError::Thread`] when the thread cannot start.
    pub(crate) fn new(settings: Settings) -> Result<Self> {
        let shared = Arc::new(Shared {
            settings,
            files: AtomicU32::new(0),
            exits: Mutex::new(0),
            exited: Condvar::new(),
        });
        let (jobs, inbox) = std::sync::mpsc::sync_channel(RING);
        let theirs = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("pvi-capture".into())
            .spawn(move || run(&theirs, &inbox))
            .map_err(|_| GpuError::Thread { what: "capture" })?;
        tracing::info!(
            dir = %shared.settings.dir.display(),
            every_s = shared.settings.every.as_secs(),
            "frame capture on"
        );
        Ok(Self {
            shared,
            ring: Mutex::new(Ring {
                slots: Vec::with_capacity(RING),
                retired: Vec::with_capacity(RING),
                ..Ring::default()
            }),
            jobs: Some(jobs),
            thread: Some(thread),
        })
    }

    fn ring(&self) -> MutexGuard<'_, Ring> {
        self.ring.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Records the copy of `frame` (in the copy-source state, described by
    /// `desc`) into a free readback buffer on `list`, if there is one.
    pub(crate) fn record(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        frame: &ID3D12Resource,
        desc: &D3D12_RESOURCE_DESC,
    ) {
        let Some(shape) = Shape::of(desc) else {
            return;
        };
        let stale = {
            let mut ring = self.ring();
            if let Some(at) = ring.recorded.take() {
                // Recorded on a list that was never submitted.
                ring.slots[at].claim(RECORDED, FREE);
            }
            ring.slots.first().is_none_or(|s| s.shape != shape)
        };
        if stale && let Err(error) = self.reshape(device, desc, shape) {
            tracing::warn!(%error, "no readback buffers for frame capture");
            return;
        }
        let slot = {
            let mut ring = self.ring();
            let Some(at) = pick(&ring.slots) else {
                return;
            };
            ring.presents += 1;
            ring.recorded = Some(at);
            let slot = Arc::clone(&ring.slots[at]);
            slot.present.store(ring.presents, Ordering::Release);
            slot
        };
        copy_out(list, frame, &slot);
    }

    /// Replaces the readback buffers with [`RING`] of `shape`, made with no
    /// lock held; buffers still being copied into are kept until their
    /// copy is done.
    fn reshape(
        &self,
        device: &ID3D12Device,
        desc: &D3D12_RESOURCE_DESC,
        shape: Shape,
    ) -> Result<()> {
        let mut made = Vec::with_capacity(RING);
        for _ in 0..RING {
            made.push(Arc::new(slot(device, desc, shape)?));
        }
        let mut ring = self.ring();
        let busy = ring.slots.iter().filter(|s| s.is(PENDING)).count();
        if ring.retired.len() + busy > RING {
            return Err(GpuError::Full {
                what: "readback buffers of earlier frame shapes",
                ceiling: RING as u64,
            });
        }
        let old = core::mem::replace(&mut ring.slots, made);
        for pending in old.iter().filter(|s| s.is(PENDING)) {
            // Within the capacity reserved: checked above.
            ring.retired.push(Arc::clone(pending));
        }
        drop(ring);
        drop(old);
        tracing::info!(
            width = shape.width,
            height = shape.height,
            pixels = ?shape.pixels,
            "frame capture: readback buffers made"
        );
        Ok(())
    }

    /// The list with the copy was submitted to queue `queue` as `ticket`,
    /// and the queue has completed up to `completed`: buffers whose copy
    /// is done become ready, and a due capture goes to the worker.
    pub(crate) fn submitted(&self, queue: u64, ticket: u64, completed: u64) {
        let now = Instant::now();
        let due = {
            let mut ring = self.ring();
            if let Some(at) = ring.recorded.take() {
                let slot = &ring.slots[at];
                slot.ticket.store(ticket, Ordering::Release);
                slot.queue.store(queue, Ordering::Release);
                slot.claim(RECORDED, PENDING);
            }
            let done = |s: &Slot| {
                s.is(PENDING)
                    && s.queue.load(Ordering::Acquire) == queue
                    && s.ticket.load(Ordering::Acquire) <= completed
            };
            for slot in ring.slots.iter().filter(|s| done(s)) {
                slot.claim(PENDING, READY);
            }
            ring.retired.retain(|s| s.is(PENDING) && !done(s));
            keep_newest_ready(&ring.slots);
            let every = self.shared.settings.every;
            let due = *ring.next_due.get_or_insert(now + every);
            if now < due {
                return;
            }
            let taken = take_newest(&ring.slots);
            if taken.is_some() {
                ring.next_due = Some(now + every);
            }
            taken
        };
        if let Some(slot) = due {
            self.hand_over(slot, false);
        }
    }

    /// Hands `slot`, claimed for encoding, to the worker; whether it took
    /// it (if not, the slot is ready again).
    fn hand_over(&self, slot: Arc<Slot>, exit: bool) -> bool {
        let Some(jobs) = self.jobs.as_ref() else {
            slot.claim(ENCODING, READY);
            return false;
        };
        match jobs.try_send(Job { slot, exit }) {
            Ok(()) => true,
            Err(TrySendError::Full(job) | TrySendError::Disconnected(job)) => {
                job.slot.claim(ENCODING, READY);
                false
            }
        }
    }

    /// Writes the newest frame read back as `exit.png`, waiting up to
    /// `wait` for the file; whether it was written.
    pub(crate) fn write_last(&self, wait: Duration) -> bool {
        let before = *self
            .shared
            .exits
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let newest = take_newest(&self.ring().slots);
        if !newest.is_some_and(|slot| self.hand_over(slot, true)) {
            tracing::info!("frame capture: no frame read back to write at exit");
            return false;
        }
        let exits = self
            .shared
            .exits
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (exits, _) = self
            .shared
            .exited
            .wait_timeout_while(exits, wait, |n| *n == before)
            .unwrap_or_else(PoisonError::into_inner);
        *exits != before
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the channel ends the thread's loop.
        drop(self.jobs.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::warn!("the capture thread panicked");
        }
    }
}

/// The index of a buffer to copy into: a free one, else the ready one
/// (a newer frame replaces it).
fn pick(slots: &[Arc<Slot>]) -> Option<usize> {
    if let Some(at) = slots.iter().position(|s| s.claim(FREE, RECORDED)) {
        return Some(at);
    }
    slots.iter().position(|s| s.claim(READY, RECORDED))
}

/// The ready buffer holding the latest present.
fn newest_ready(slots: &[Arc<Slot>]) -> Option<&Arc<Slot>> {
    slots
        .iter()
        .filter(|s| s.is(READY))
        .max_by_key(|s| s.present.load(Ordering::Acquire))
}

/// The newest ready buffer, claimed for encoding.
fn take_newest(slots: &[Arc<Slot>]) -> Option<Arc<Slot>> {
    newest_ready(slots)
        .filter(|s| s.claim(READY, ENCODING))
        .map(Arc::clone)
}

/// Frees every ready buffer but the newest.
fn keep_newest_ready(slots: &[Arc<Slot>]) {
    let Some(newest) = newest_ready(slots).map(|s| s.present.load(Ordering::Acquire)) else {
        return;
    };
    for slot in slots {
        if slot.is(READY) && slot.present.load(Ordering::Acquire) != newest {
            slot.claim(READY, FREE);
        }
    }
}

/// A readback buffer for the top mip of a texture described by `desc`.
fn slot(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, shape: Shape) -> Result<Slot> {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    // SAFETY: one footprint of a description that outlives the call, into
    // locals.
    unsafe {
        device.GetCopyableFootprints(
            &raw const *desc,
            0,
            1,
            0,
            Some(&raw mut footprint),
            None,
            None,
            Some(&raw mut total),
        );
    }
    if total == 0 || total > MAX_SLOT_BYTES {
        return Err(GpuError::OutOfRange {
            what: "readback bytes",
            value: total,
            bound: MAX_SLOT_BYTES + 1,
        });
    }
    Ok(Slot {
        buffer: readback_buffer(device, total)?,
        footprint,
        bytes: usize::try_from(total).unwrap_or(0),
        shape,
        state: AtomicU8::new(FREE),
        ticket: AtomicU64::new(0),
        queue: AtomicU64::new(0),
        present: AtomicU64::new(0),
    })
}

/// A readback buffer of `bytes`, in the copy-destination state for good.
fn readback_buffer(device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a committed readback buffer on a live device; pointers
    // outlive the call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut buffer,
        )
    }
    .map_err(|e| GpuError::call("CreateCommittedResource(readback)", &e))?;
    buffer.ok_or(GpuError::Call {
        call: "CreateCommittedResource(readback)",
        hresult: 0,
    })
}

/// Records the copy of `frame`'s top mip into `slot`'s buffer.
fn copy_out(list: &ID3D12GraphicsCommandList, frame: &ID3D12Resource, slot: &Slot) {
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(slot.buffer.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: slot.footprint,
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(frame.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    // SAFETY: a copy from a live texture in the copy-source state into a
    // live readback buffer laid out for it, on an open list.
    unsafe { list.CopyTextureRegion(&raw const to, 0, 0, 0, &raw const from, None) };
    drop(core::mem::ManuallyDrop::into_inner(to.pResource));
    drop(core::mem::ManuallyDrop::into_inner(from.pResource));
}

/// The worker's reused buffers.
struct Scratch {
    scanlines: Vec<u8>,
    png: Vec<u8>,
    compressor: Box<miniz_oxide::deflate::core::CompressorOxide>,
}

/// The worker thread: writes each job's frame until the channel closes.
fn run(shared: &Shared, inbox: &Receiver<Job>) {
    let mut scratch = Scratch {
        scanlines: Vec::new(),
        png: Vec::new(),
        compressor: capture_png::compressor(),
    };
    while let Ok(job) = inbox.recv() {
        if let Err(error) = write(shared, &job, &mut scratch) {
            tracing::warn!(%error, "a frame capture was not written");
        }
        if job.exit {
            *shared.exits.lock().unwrap_or_else(PoisonError::into_inner) += 1;
            shared.exited.notify_all();
        }
    }
}

/// Why one capture was not written.
#[derive(Debug, thiserror::Error)]
enum WriteError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Png(#[from] capture_png::PngError),
    #[error("writing {path}: {source}")]
    File {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{MAX_FILES} captures are written already")]
    Ceiling,
}

/// Reads `job`'s buffer, frees it, and writes its PNG.
fn write(
    shared: &Shared,
    job: &Job,
    scratch: &mut Scratch,
) -> core::result::Result<(), WriteError> {
    let started = Instant::now();
    let filtered = filter_slot(&job.slot, &mut scratch.scanlines);
    job.slot.claim(ENCODING, FREE);
    filtered?;
    let number = shared.files.fetch_add(1, Ordering::AcqRel);
    if number >= MAX_FILES {
        return Err(WriteError::Ceiling);
    }
    let Shape { width, height, .. } = job.slot.shape;
    capture_png::encode(
        &mut scratch.compressor,
        width,
        height,
        &scratch.scanlines,
        &mut scratch.png,
    )?;
    let name = if job.exit {
        "exit.png".to_owned()
    } else {
        format!("capture-{number:04}.png")
    };
    let path = shared.settings.dir.join(name);
    std::fs::write(&path, &scratch.png).map_err(|source| WriteError::File {
        path: path.clone(),
        source,
    })?;
    tracing::info!(
        path = %path.display(),
        present = job.slot.present.load(Ordering::Acquire),
        width,
        height,
        kib = scratch.png.len() >> 10,
        ms = started.elapsed().as_millis(),
        "frame captured"
    );
    Ok(())
}

/// Maps `slot`'s buffer and filters its rows into `out`.
fn filter_slot(slot: &Slot, out: &mut Vec<u8>) -> core::result::Result<(), WriteError> {
    let mut mapped = core::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: slot.bytes,
    };
    // SAFETY: maps a live readback buffer of `slot.bytes` bytes, whose
    // copy has completed (the slot is ready only once its fence passed).
    unsafe {
        slot.buffer
            .Map(0, Some(&raw const all), Some(&raw mut mapped))
    }
    .map_err(|e| GpuError::call("Resource::Map(readback)", &e))?;
    // SAFETY: the mapping holds the buffer's `slot.bytes` bytes, and no
    // one writes them while the slot is being encoded.
    let bytes = unsafe { core::slice::from_raw_parts(mapped.cast::<u8>(), slot.bytes) };
    let footprint = &slot.footprint;
    let rows = Rows {
        bytes: &bytes[usize::try_from(footprint.Offset)
            .unwrap_or(0)
            .min(bytes.len())..],
        pitch: footprint.Footprint.RowPitch as usize,
        width: slot.shape.width,
        height: slot.shape.height,
        pixels: slot.shape.pixels,
    };
    let filtered = capture_png::filter(&rows, out);
    let nothing_written = D3D12_RANGE { Begin: 0, End: 0 };
    // SAFETY: unmaps the mapping made above; `bytes` is not used after.
    unsafe { slot.buffer.Unmap(0, Some(&raw const nothing_written)) };
    Ok(filtered?)
}

#[cfg(test)]
#[path = "capture_tests.rs"]
mod tests;
