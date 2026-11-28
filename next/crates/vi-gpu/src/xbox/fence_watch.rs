//! Title events a fence sets when it reaches a value
//! (`ID3D12Fence::SetEventOnCompletion` with a title event handle).
//!
//! A title event is a `vi-hle` handle, which the host fence cannot set
//! itself. So every waiting event is a [`Waiter`] in a fixed table, and one
//! thread of the device's follows them: each host fence with a waiter sets
//! the thread's own host event when it reaches the waiter's value, the
//! thread wakes (or polls every [`WATCH_POLL_MS`]), and sets the title
//! event of every waiter whose fence has got there, through `vi-hle`'s
//! `SetEvent` ([`crate::xbox::hle::set_event`]). A removed device reads
//! every fence as `u64::MAX`, so its waiters are all set.
//!
//! The table holds [`MAX_FENCE_WAITS`] waiters; past that a request is
//! refused (the title sees `E_OUTOFMEMORY`). No lock is held across a
//! D3D12 call or a `SetEvent`: the thread takes up to [`SCAN_BATCH`]
//! waiters out of the table under the lock (their slots marked taken, so
//! no one else fills them), reads their fences with the lock released,
//! and puts back under the lock the ones that have not got there.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

use crate::error::{GpuError, Result};
use crate::os::Event;
use crate::xbox::hle;

/// The most title events waiting at once.
pub(crate) const MAX_FENCE_WAITS: usize = 1_024;

/// How long the thread sleeps between looks when no fence wakes it.
pub(crate) const WATCH_POLL_MS: u32 = 20;

/// The most waiters one look takes out of the table.
pub(crate) const SCAN_BATCH: usize = 64;

/// One title event waiting for a fence value.
#[derive(Debug)]
struct Waiter {
    fence: ID3D12Fence,
    value: u64,
    event: usize,
}

/// A slot of the table.
#[derive(Debug)]
enum Slot {
    /// Free for [`FenceWatch::add`].
    Empty,
    /// A waiter.
    Waiting(Waiter),
    /// The thread holds the slot's waiter while it reads its fence.
    Taken,
}

/// What the device and the thread share.
#[derive(Debug)]
struct Shared {
    slots: Mutex<Vec<Slot>>,
    wake: Event,
    shutdown: AtomicBool,
}

/// The waiting title events and the thread that sets them.
#[derive(Debug)]
pub(crate) struct FenceWatch {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl FenceWatch {
    /// An empty table and its thread.
    ///
    /// # Errors
    /// [`GpuError::Os`] without an event; [`GpuError::Thread`] when the
    /// thread cannot start.
    pub(crate) fn new() -> Result<Self> {
        let mut slots = Vec::with_capacity(MAX_FENCE_WAITS);
        slots.resize_with(MAX_FENCE_WAITS, || Slot::Empty);
        let shared = Arc::new(Shared {
            slots: Mutex::new(slots),
            wake: Event::new()?,
            shutdown: AtomicBool::new(false),
        });
        let thread_shared = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("vi-gpu fence events".into())
            .spawn(move || watch_loop(&thread_shared))
            .map_err(|_| GpuError::Thread {
                what: "fence event",
            })?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    /// Sets title event `event` once `fence` reaches `value`: now, if it
    /// has.
    ///
    /// # Errors
    /// [`GpuError::Full`] when [`MAX_FENCE_WAITS`] events wait already;
    /// [`GpuError::Call`] when the host fence refuses to wake the thread.
    pub(crate) fn add(&self, fence: &ID3D12Fence, value: u64, event: usize) -> Result<()> {
        // SAFETY: reads a live fence.
        if unsafe { fence.GetCompletedValue() } >= value {
            set(event);
            return Ok(());
        }
        // The clone is made before the lock: no D3D12 call under it.
        let waiter = Waiter {
            fence: fence.clone(),
            value,
            event,
        };
        {
            let mut slots = lock(&self.shared.slots);
            let Some(free) = slots.iter_mut().find(|s| matches!(s, Slot::Empty)) else {
                return Err(GpuError::Full {
                    what: "the fence event table",
                    ceiling: MAX_FENCE_WAITS as u64,
                });
            };
            *free = Slot::Waiting(waiter);
        }
        // SAFETY: asks a live fence to set our live event at `value`.
        unsafe { fence.SetEventOnCompletion(value, self.shared.wake.handle()) }
            .map_err(|e| GpuError::call("SetEventOnCompletion", &e))
    }

    /// How many title events wait now (those the thread is looking at
    /// included).
    pub(crate) fn waiting(&self) -> usize {
        lock(&self.shared.slots)
            .iter()
            .filter(|s| !matches!(s, Slot::Empty))
            .count()
    }
}

impl Drop for FenceWatch {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("the fence event thread panicked");
        }
    }
}

/// `slots`, locked; every change is one assignment, so a poisoned lock is
/// used as it is.
fn lock(slots: &Mutex<Vec<Slot>>) -> MutexGuard<'_, Vec<Slot>> {
    slots.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sets title event `event`, logging a failure.
fn set(event: usize) {
    if !hle::set_event(event) {
        tracing::warn!(event, "a fence could not set its title event");
    }
}

/// Waiters taken out of the table for one look, with their slots.
struct Batch {
    taken: [Option<(usize, Waiter)>; SCAN_BATCH],
    count: usize,
}

/// The thread: sets the events whose fences got there, until shutdown.
/// It sleeps when a whole pass over the table found nothing more to look
/// at than one batch.
fn watch_loop(shared: &Shared) {
    let mut batch = Batch {
        taken: [const { None }; SCAN_BATCH],
        count: 0,
    };
    let mut cursor = 0;
    while !shared.shutdown.load(Ordering::Acquire) {
        let (next, wrapped) = take_batch(shared, cursor, &mut batch);
        cursor = next;
        settle(shared, &mut batch);
        if wrapped && let Err(error) = shared.wake.wait(WATCH_POLL_MS) {
            tracing::warn!(%error, "fence event wait failed");
        }
    }
}

/// Takes up to [`SCAN_BATCH`] waiters from slot `cursor` on into `batch`,
/// marking their slots taken; the slot to start at next time, and whether
/// the look reached the end of the table.
fn take_batch(shared: &Shared, cursor: usize, batch: &mut Batch) -> (usize, bool) {
    let mut slots = lock(&shared.slots);
    let mut at = cursor.min(slots.len());
    batch.count = 0;
    while at < slots.len() && batch.count < SCAN_BATCH {
        if matches!(slots[at], Slot::Waiting(_))
            && let Slot::Waiting(waiter) = core::mem::replace(&mut slots[at], Slot::Taken)
        {
            batch.taken[batch.count] = Some((at, waiter));
            batch.count += 1;
        }
        at += 1;
    }
    let wrapped = at >= slots.len();
    (if wrapped { 0 } else { at }, wrapped)
}

/// Reads the fences of `batch` with no lock held, puts back the waiters
/// whose fences have not got there, and sets the events of the rest.
fn settle(shared: &Shared, batch: &mut Batch) {
    let mut reached = [false; SCAN_BATCH];
    for (done, taken) in reached.iter_mut().zip(&batch.taken[..batch.count]) {
        if let Some((_, waiter)) = taken {
            // SAFETY: reads a live fence the waiter holds.
            *done = unsafe { waiter.fence.GetCompletedValue() } >= waiter.value;
        }
    }
    // Waiters whose fences got there leave the lock with their fence
    // references, which are released (a D3D12 call) after it.
    let mut finished: [Option<Waiter>; SCAN_BATCH] = [const { None }; SCAN_BATCH];
    {
        let mut slots = lock(&shared.slots);
        let pairs = reached.iter().zip(&mut batch.taken[..batch.count]);
        for ((done, taken), out) in pairs.zip(finished.iter_mut()) {
            let Some((at, waiter)) = taken.take() else {
                continue;
            };
            if *done {
                slots[at] = Slot::Empty;
                *out = Some(waiter);
            } else {
                slots[at] = Slot::Waiting(waiter);
            }
        }
    }
    batch.count = 0;
    for waiter in finished.into_iter().flatten() {
        set(waiter.event);
    }
}
