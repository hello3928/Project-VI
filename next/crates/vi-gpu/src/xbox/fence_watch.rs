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
//! refused (the title sees `E_OUTOFMEMORY`). The thread holds the lock only
//! to scan the table, never across a wait or a `SetEvent`.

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

/// The most events set in one scan; the rest wait for the next.
const SETS_PER_SCAN: usize = 64;

/// One title event waiting for a fence value.
#[derive(Debug)]
struct Waiter {
    fence: ID3D12Fence,
    value: u64,
    event: usize,
}

/// What the device and the thread share.
#[derive(Debug)]
struct Shared {
    waiters: Mutex<Vec<Option<Waiter>>>,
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
        let mut waiters = Vec::with_capacity(MAX_FENCE_WAITS);
        waiters.resize_with(MAX_FENCE_WAITS, || None);
        let shared = Arc::new(Shared {
            waiters: Mutex::new(waiters),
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
        {
            let mut waiters = lock(&self.shared.waiters);
            let Some(free) = waiters.iter_mut().find(|w| w.is_none()) else {
                return Err(GpuError::Full {
                    what: "the fence event table",
                    ceiling: MAX_FENCE_WAITS as u64,
                });
            };
            *free = Some(Waiter {
                fence: fence.clone(),
                value,
                event,
            });
        }
        // SAFETY: asks a live fence to set our live event at `value`.
        unsafe { fence.SetEventOnCompletion(value, self.shared.wake.handle()) }
            .map_err(|e| GpuError::call("SetEventOnCompletion", &e))
    }

    /// How many title events wait now.
    pub(crate) fn waiting(&self) -> usize {
        lock(&self.shared.waiters).iter().flatten().count()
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

/// `table`, locked; every change is one assignment, so a poisoned lock is
/// used as it is.
fn lock(table: &Mutex<Vec<Option<Waiter>>>) -> MutexGuard<'_, Vec<Option<Waiter>>> {
    table.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sets title event `event`, logging a failure.
fn set(event: usize) {
    if !hle::set_event(event) {
        tracing::warn!(event, "a fence could not set its title event");
    }
}

/// The thread: sets the events whose fences got there, until shutdown.
fn watch_loop(shared: &Shared) {
    let mut reached = [0usize; SETS_PER_SCAN];
    while !shared.shutdown.load(Ordering::Acquire) {
        let count = take_reached(shared, &mut reached);
        for &event in &reached[..count] {
            set(event);
        }
        if count < SETS_PER_SCAN
            && let Err(error) = shared.wake.wait(WATCH_POLL_MS)
        {
            tracing::warn!(%error, "fence event wait failed");
        }
    }
}

/// Takes up to `out.len()` waiters whose fences reached their values, and
/// writes their events to `out`; how many.
fn take_reached(shared: &Shared, out: &mut [usize]) -> usize {
    let mut waiters = lock(&shared.waiters);
    let mut count = 0;
    for slot in waiters.iter_mut() {
        if count == out.len() {
            break;
        }
        let done = slot.as_ref().is_some_and(|w| {
            // SAFETY: reads a live fence the waiter holds.
            let completed = unsafe { w.fence.GetCompletedValue() };
            completed >= w.value
        });
        if done && let Some(waiter) = slot.take() {
            out[count] = waiter.event;
            count += 1;
        }
    }
    count
}
