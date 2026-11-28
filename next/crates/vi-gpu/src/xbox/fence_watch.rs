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
//! **Mirrors.** The title reads a fence's value at 0x10 of the object
//! itself (the console's inlined `GetCompletedValue`, and the address
//! `GetGpuAddress` hands out), which the console's GPU writes. So every
//! fence's value is a [`Mirror`] the thread keeps up to date: on every
//! pass it reads each mirrored host fence and stores the value. A queue's
//! signal asks the host fence to wake the thread when it gets there
//! ([`FenceWatch::wake_at`]), so the mirror moves when the GPU does, not a
//! poll later. At most [`MAX_MIRRORS`] fences are mirrored; past that a
//! fence's mirror moves only when the title calls its methods (logged).
//! A mirror's fence is read with no lock held; its value is stored under
//! the mirror's own lock, which the fence takes to end the mirror before
//! its memory goes.
//!
//! The table holds [`MAX_FENCE_WAITS`] waiters; past that a request is
//! refused (the title sees `E_OUTOFMEMORY`). No lock is held across a
//! D3D12 call or a `SetEvent`: the thread takes up to [`SCAN_BATCH`]
//! waiters out of the table under the lock (their slots marked taken, so
//! no one else fills them), reads their fences with the lock released,
//! and puts back under the lock the ones that have not got there.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

/// The most fences mirrored at once.
pub(crate) const MAX_MIRRORS: usize = 256;

/// A fence's value in its title object, kept up to date from its host
/// fence.
#[derive(Debug)]
pub(crate) struct Mirror {
    fence: ID3D12Fence,
    /// The value's address in the title object, while the object lives;
    /// `None` once it is gone.
    at: Mutex<Option<usize>>,
}

impl Mirror {
    /// The mirror of `fence` into `value`.
    ///
    /// # Safety
    /// `value` stays where it is until [`Mirror::end`] has been called.
    pub(crate) unsafe fn new(fence: ID3D12Fence, value: &AtomicU64) -> Self {
        Self {
            fence,
            at: Mutex::new(Some(core::ptr::from_ref(value).expose_provenance())),
        }
    }

    /// The host fence.
    pub(crate) fn fence(&self) -> &ID3D12Fence {
        &self.fence
    }

    /// The value's address, while the object lives.
    fn address(&self) -> Option<usize> {
        *self.at.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Stops writing the value: its memory is about to go.
    pub(crate) fn end(&self) {
        *self.at.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Reads the host fence and stores its value, if the object lives.
    fn update(&self) {
        // SAFETY: reads a live fence the mirror holds.
        let value = unsafe { self.fence.GetCompletedValue() };
        let at = self.at.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = *at {
            let to: *const AtomicU64 = core::ptr::with_exposed_provenance(at);
            // SAFETY: the value lives while the mirror is not ended, and
            // ending takes this lock, which is held.
            unsafe { &*to }.fetch_max(value, Ordering::AcqRel);
        }
    }
}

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
    mirrors: Mutex<Vec<Arc<Mirror>>>,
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
            mirrors: Mutex::new(Vec::with_capacity(MAX_MIRRORS)),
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

    /// Keeps `mirror` up to date from now on; false when
    /// [`MAX_MIRRORS`] are kept already.
    pub(crate) fn mirror(&self, mirror: &Arc<Mirror>) -> bool {
        let mut mirrors = self
            .shared
            .mirrors
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if mirrors.len() >= MAX_MIRRORS {
            return false;
        }
        mirrors.push(Arc::clone(mirror));
        true
    }

    /// The mirror whose value is at title address `address`, if a fence's
    /// is.
    pub(crate) fn mirror_at(&self, address: u64) -> Option<Arc<Mirror>> {
        let address = usize::try_from(address).ok()?;
        let mirrors = self
            .shared
            .mirrors
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        mirrors
            .iter()
            .find(|m| m.address() == Some(address))
            .map(Arc::clone)
    }

    /// Stops keeping `mirror` up to date (and ends it).
    pub(crate) fn unmirror(&self, mirror: &Arc<Mirror>) {
        mirror.end();
        let gone = {
            let mut mirrors = self
                .shared
                .mirrors
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let at = mirrors.iter().position(|m| Arc::ptr_eq(m, mirror));
            at.map(|at| mirrors.swap_remove(at))
        };
        // The table's reference goes after the lock: it may be the last.
        drop(gone);
    }

    /// Wakes the thread when `fence` reaches `value`, so the mirrors move
    /// then.
    pub(crate) fn wake_at(&self, fence: &ID3D12Fence, value: u64) {
        // SAFETY: asks a live fence to set our live event at `value`.
        if let Err(error) = unsafe { fence.SetEventOnCompletion(value, self.shared.wake.handle()) }
        {
            tracing::debug!(%error, value, "a fence cannot wake the mirror thread");
        }
    }

    /// How many fences are mirrored.
    #[cfg(test)]
    pub(crate) fn mirrored(&self) -> usize {
        self.shared
            .mirrors
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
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
        update_mirrors(shared);
        if wrapped && let Err(error) = shared.wake.wait(WATCH_POLL_MS) {
            tracing::warn!(%error, "fence event wait failed");
        }
    }
}

/// Updates every mirror: their references are taken under the lock (no
/// D3D12 call), their fences read after it.
fn update_mirrors(shared: &Shared) {
    let mut taken: [Option<Arc<Mirror>>; MAX_MIRRORS] = [const { None }; MAX_MIRRORS];
    {
        let mirrors = shared
            .mirrors
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for (to, mirror) in taken.iter_mut().zip(mirrors.iter()) {
            *to = Some(Arc::clone(mirror));
        }
    }
    for mirror in taken.iter().flatten() {
        mirror.update();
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
