//! A direct queue whose submissions return at once (`docs/architecture.md`,
//! "Submission: the CPU never waits for the GPU").
//!
//! [`Queue::submit`] closes the lists, executes them, signals the queue's
//! fence with the next value and returns that value as a [`Ticket`]; it
//! never waits. The CPU waits only when asked ([`Queue::wait`]), and then
//! with a deadline.
//!
//! A completion thread of the queue's own follows the fence: it publishes
//! how far the GPU is ([`Queue::completed`]), lets go of the lists that
//! finished, warns (rate-limited) when a submission takes longer than
//! [`HANG_WARN_MS`], and on a device removal builds the
//! [`DeviceLostReport`]: our breadcrumbs for every list in flight and
//! DRED's view. It runs nothing of the title's and holds no lock across a
//! system call.
//!
//! What is in flight is a fixed ring of [`MAX_IN_FLIGHT`] lists; a submit
//! past it is refused, never queued without bound. When the fence passes
//! a list, the completion thread clears the list's in-flight mark, which
//! is what lets its pool hand it out again: lists of one pool may run on
//! several queues.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
    ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
};
use windows::core::Interface;

use crate::breadcrumbs::{BreadcrumbBuffer, ListProgress};
use crate::device::{HostDevice, removed_reason};
use crate::dred::{self, DredReport};
use crate::error::{GpuError, Result};
use crate::os::Event;
use crate::submit::pool::{CommandPool, ListShared, Recording};

/// The most lists in flight at once.
pub const MAX_IN_FLIGHT: usize = 128;

/// The most lists one submission takes.
pub const MAX_LISTS_PER_SUBMIT: usize = 16;

/// How long the completion thread sleeps between looks at the fence.
pub const COMPLETION_POLL_MS: u32 = 50;

/// How long a submission runs before the completion thread warns that
/// the GPU may be hung.
pub const HANG_WARN_MS: u64 = 3_000;

/// How long dropping a queue waits for the GPU to finish.
pub const DROP_WAIT_MS: u64 = 10_000;

/// A submission's fence value: done when the queue's fence reaches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ticket(u64);

impl Ticket {
    /// The fence value.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

/// What the device said when it was removed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceLostReport {
    /// `GetDeviceRemovedReason`'s bits.
    pub reason: u32,
    /// The last fence value the GPU reached before the removal.
    pub completed: u64,
    /// Our breadcrumbs, for every list in flight.
    pub lists: Vec<ListProgress>,
    /// DRED's view, where it was enabled.
    pub dred: Option<DredReport>,
}

impl core::fmt::Display for DeviceLostReport {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "device removed ({:#010x}) after fence {}",
            self.reason, self.completed
        )?;
        for list in &self.lists {
            write!(f, "\n  {list}")?;
        }
        if let Some(dred) = &self.dred {
            write!(f, "\n  DRED: {dred}")?;
        }
        Ok(())
    }
}

/// One list in flight.
#[derive(Debug)]
struct InFlight {
    ticket: u64,
    list: Arc<ListShared>,
    since: Instant,
}

/// What the queue and its thread share under the lock.
#[derive(Debug)]
struct State {
    ring: [Option<InFlight>; MAX_IN_FLIGHT],
    head: usize,
    len: usize,
    removed: Option<DeviceLostReport>,
    shutdown: bool,
}

/// What the queue and its thread share.
#[derive(Debug)]
struct Shared {
    device: ID3D12Device,
    fence: ID3D12Fence,
    breadcrumbs: Arc<BreadcrumbBuffer>,
    completed: AtomicU64,
    signalled: AtomicU64,
    state: Mutex<State>,
    changed: Condvar,
    event: Event,
    /// The hang warning, at most once per second.
    hang: RateLimited,
}

/// A direct command queue with its fence and completion thread.
#[derive(Debug)]
pub struct Queue {
    host: ID3D12CommandQueue,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    next: u64,
}

impl Queue {
    /// A direct queue on `device` that runs lists of `pool`.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses the queue or fence;
    /// [`GpuError::Thread`] when the completion thread cannot start.
    pub fn new(device: &HostDevice, pool: &CommandPool) -> Result<Self> {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        // SAFETY: creates a queue on a live device from a valid description.
        let queue: ID3D12CommandQueue =
            unsafe { device.device().CreateCommandQueue(&raw const desc) }
                .map_err(|e| GpuError::call("CreateCommandQueue", &e))?;
        // SAFETY: creates a fence on a live device.
        let fence: ID3D12Fence = unsafe { device.device().CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .map_err(|e| GpuError::call("CreateFence", &e))?;
        let shared = Arc::new(Shared {
            device: device.device().clone(),
            fence,
            breadcrumbs: Arc::clone(pool.breadcrumbs()),
            completed: AtomicU64::new(0),
            signalled: AtomicU64::new(0),
            state: Mutex::new(State {
                ring: [const { None }; MAX_IN_FLIGHT],
                head: 0,
                len: 0,
                removed: None,
                shutdown: false,
            }),
            changed: Condvar::new(),
            event: Event::new()?,
            hang: RateLimited::new("a GPU submission is taking long; the GPU may be hung"),
        });
        let thread_shared = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("vi-gpu completion".into())
            .spawn(move || completion_loop(&thread_shared))
            .map_err(|_| GpuError::Thread {
                what: "GPU completion",
            })?;
        Ok(Self {
            host: queue,
            shared,
            thread: Some(thread),
            next: 0,
        })
    }

    /// The queue, for presenting and for D3D12 calls that take one.
    #[must_use]
    pub fn queue(&self) -> &ID3D12CommandQueue {
        &self.host
    }

    /// The ticket the next submission will get: what a use recorded now
    /// is stamped with.
    #[must_use]
    pub fn next_ticket(&self) -> Ticket {
        Ticket(self.next + 1)
    }

    /// The highest fence value the GPU has reached, as the completion
    /// thread last saw it.
    #[must_use]
    pub fn completed(&self) -> u64 {
        self.shared.completed.load(Ordering::Acquire)
    }

    /// Whether the submission `ticket` has completed.
    #[must_use]
    pub fn is_done(&self, ticket: Ticket) -> bool {
        self.completed() >= ticket.0
    }

    /// The report of the device's removal, once there was one.
    #[must_use]
    pub fn device_lost(&self) -> Option<DeviceLostReport> {
        lock(&self.shared.state).removed.clone()
    }

    /// Submits `lists`, in order, and returns at once with the ticket the
    /// fence reaches when they have run.
    ///
    /// # Errors
    /// As [`Queue::submit_all`].
    pub fn submit<const N: usize>(&mut self, lists: [Recording; N]) -> Result<Ticket> {
        const {
            assert!(
                N > 0 && N <= MAX_LISTS_PER_SUBMIT,
                "1 to MAX_LISTS_PER_SUBMIT lists"
            );
        }
        self.submit_all(lists.into_iter())
    }

    /// Submits the lists `lists` yields (1 to [`MAX_LISTS_PER_SUBMIT`]), in
    /// order, and returns at once with the ticket the fence reaches when
    /// they have run. Nothing is allocated: the lists are gathered on the
    /// stack.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for no lists or more than
    /// [`MAX_LISTS_PER_SUBMIT`]; [`GpuError::DeviceRemoved`] after a
    /// removal; [`GpuError::Full`] when the lists would not fit the
    /// in-flight ring; [`GpuError::Call`] when a list fails to close (it
    /// recorded something invalid) or the signal fails. On an error before
    /// execution nothing is submitted and the lists go back to their pool.
    pub fn submit_all(&mut self, lists: impl Iterator<Item = Recording>) -> Result<Ticket> {
        let mut held: [Option<Recording>; MAX_LISTS_PER_SUBMIT] =
            [const { None }; MAX_LISTS_PER_SUBMIT];
        let mut n = 0;
        for list in lists {
            let Some(at) = held.get_mut(n) else {
                return Err(too_many(n + 1));
            };
            *at = Some(list);
            n += 1;
        }
        if n == 0 {
            return Err(too_many(0));
        }
        let _timed = crate::timing::SUBMIT.start();
        self.check_room(n)?;
        for list in held.iter_mut().flatten() {
            list.close()?;
        }
        let submitted: [Option<ID3D12CommandList>; MAX_LISTS_PER_SUBMIT] =
            core::array::from_fn(|i| held[i].as_ref().map(Recording::submittable));
        for list in held.iter().flatten() {
            list.mark_pending();
        }
        // SAFETY: runs closed lists on a live queue; the lists and what
        // they reference outlive their execution (the pool keeps them until
        // the queue sees them complete).
        unsafe { self.host.ExecuteCommandLists(&submitted[..n]) };
        let ticket = self.next + 1;
        // SAFETY: signals our live fence from our live queue.
        if let Err(e) = unsafe { self.host.Signal(&self.shared.fence, ticket) } {
            // The lists were executed but no fence value will say when
            // they finish: they are never reused.
            for list in held.into_iter().flatten() {
                list.finish(u64::MAX);
            }
            return Err(GpuError::call("Queue::Signal", &e));
        }
        self.next = ticket;
        if tracing::enabled!(tracing::Level::TRACE) {
            let mut slots = [u32::MAX; MAX_LISTS_PER_SUBMIT];
            for (at, list) in slots.iter_mut().zip(held.iter().flatten()) {
                *at = list.slot();
            }
            let queue = self.host.as_raw();
            tracing::trace!(?queue, ticket, lists = ?&slots[..n], "submitted");
        }
        self.track(ticket, &held[..n]);
        for list in held.into_iter().flatten() {
            list.finish(ticket);
        }
        Ok(Ticket(ticket))
    }

    /// Makes the GPU set `fence` to `value` once everything submitted so
    /// far has run (a title queue's signal of a title fence). The CPU does
    /// not wait.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses.
    pub fn gpu_signal(&mut self, fence: &ID3D12Fence, value: u64) -> Result<()> {
        let (queue, fence_raw) = (self.host.as_raw(), fence.as_raw());
        tracing::trace!(?queue, fence = ?fence_raw, value, after = self.next, "GPU signal");
        // SAFETY: queues a signal of a live fence on our live queue.
        unsafe { self.host.Signal(fence, value) }.map_err(|e| GpuError::call("Queue::Signal", &e))
    }

    /// Makes the GPU wait, before anything submitted later, until `fence`
    /// reaches `value` (a title queue's wait on a title fence). The CPU
    /// does not wait.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses.
    pub fn gpu_wait(&mut self, fence: &ID3D12Fence, value: u64) -> Result<()> {
        let (queue, fence_raw) = (self.host.as_raw(), fence.as_raw());
        tracing::trace!(?queue, fence = ?fence_raw, value, after = self.next, "GPU wait");
        // SAFETY: queues a wait on a live fence on our live queue.
        unsafe { self.host.Wait(fence, value) }.map_err(|e| GpuError::call("Queue::Wait", &e))
    }

    /// Our breadcrumbs for every list in flight now, oldest first: what
    /// the GPU is running. Diagnostics only; it allocates.
    #[must_use]
    pub fn in_flight(&self) -> Vec<ListProgress> {
        let state = lock(&self.shared.state);
        (0..state.len)
            .filter_map(|at| state.ring[(state.head + at) % MAX_IN_FLIGHT].as_ref())
            .map(|f| progress(&self.shared, f))
            .collect()
    }

    /// Waits until the submission `ticket` has completed, at most
    /// `timeout`.
    ///
    /// # Errors
    /// [`GpuError::Timeout`] when it has not; [`GpuError::DeviceRemoved`]
    /// when the device was removed first.
    pub fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        let mut state = lock(&self.shared.state);
        loop {
            if self.completed() >= ticket.0 {
                return Ok(());
            }
            if let Some(report) = &state.removed {
                return Err(GpuError::DeviceRemoved {
                    reason: report.reason,
                });
            }
            let now = Instant::now();
            if now >= deadline {
                let ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
                return Err(GpuError::Timeout {
                    value: ticket.0,
                    ms,
                });
            }
            state = self
                .shared
                .changed
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// Waits until everything submitted has completed, at most `timeout`.
    ///
    /// # Errors
    /// As [`Queue::wait`].
    pub fn wait_idle(&self, timeout: Duration) -> Result<()> {
        self.wait(Ticket(self.next), timeout)
    }

    /// Refuses a submission of `n` lists after a removal or when the ring
    /// has no room.
    fn check_room(&self, n: usize) -> Result<()> {
        let state = lock(&self.shared.state);
        if let Some(report) = &state.removed {
            return Err(GpuError::DeviceRemoved {
                reason: report.reason,
            });
        }
        if state.len + n > MAX_IN_FLIGHT {
            return Err(GpuError::Full {
                what: "the in-flight list ring",
                ceiling: MAX_IN_FLIGHT as u64,
            });
        }
        Ok(())
    }

    /// Records `lists` as in flight until `ticket`, and wakes the
    /// completion thread.
    fn track(&self, ticket: u64, lists: &[Option<Recording>]) {
        let now = Instant::now();
        {
            let mut state = lock(&self.shared.state);
            for list in lists.iter().flatten() {
                let at = (state.head + state.len) % MAX_IN_FLIGHT;
                debug_assert!(state.ring[at].is_none(), "room was checked");
                state.ring[at] = Some(InFlight {
                    ticket,
                    list: Arc::clone(list.shared()),
                    since: now,
                });
                state.len += 1;
            }
            self.shared.signalled.store(ticket, Ordering::Release);
        }
        self.shared.changed.notify_all();
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        if let Err(error) = self.wait_idle(Duration::from_millis(DROP_WAIT_MS)) {
            tracing::warn!(%error, "the GPU did not finish before its queue was released");
        }
        lock(&self.shared.state).shutdown = true;
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("the GPU completion thread panicked");
        }
    }
}

/// The error for a submission of `n` lists, outside 1 to
/// [`MAX_LISTS_PER_SUBMIT`].
fn too_many(n: usize) -> GpuError {
    GpuError::OutOfRange {
        what: "lists in one submission",
        value: n as u64,
        bound: MAX_LISTS_PER_SUBMIT as u64 + 1,
    }
}

/// Locks `state`, also after a panic elsewhere (the state stays
/// consistent: every update is a single assignment or ring step).
fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The completion thread: follows the fence until the queue shuts down.
fn completion_loop(shared: &Shared) {
    loop {
        if lock(&shared.state).shutdown {
            return;
        }
        // SAFETY: reads our live fence.
        let completed = unsafe { shared.fence.GetCompletedValue() };
        if completed == u64::MAX || removed_reason(&shared.device).is_some() {
            on_removed(shared);
            wait_for_shutdown(shared);
            return;
        }
        publish(shared, completed);
        if completed < shared.signalled.load(Ordering::Acquire) {
            wait_for_fence(shared, completed + 1);
        } else {
            wait_for_work(shared);
        }
    }
}

/// Publishes `completed` and lets go of the lists it finished.
fn publish(shared: &Shared, completed: u64) {
    {
        let mut state = lock(&shared.state);
        let mut left = MAX_IN_FLIGHT;
        while state.len > 0 && left > 0 {
            let head = state.head;
            if state.ring[head]
                .as_ref()
                .is_some_and(|f| f.ticket > completed)
            {
                break;
            }
            if let Some(done) = state.ring[head].take() {
                done.list.pending.store(false, Ordering::Release);
            }
            state.head = (head + 1) % MAX_IN_FLIGHT;
            state.len -= 1;
            left -= 1;
        }
        shared.completed.fetch_max(completed, Ordering::AcqRel);
    }
    shared.changed.notify_all();
}

/// Waits, at most one poll, for the fence to reach `value`; warns when the
/// oldest submission has run too long.
fn wait_for_fence(shared: &Shared, value: u64) {
    // SAFETY: asks our live fence to set our live event at `value`.
    if let Err(e) = unsafe {
        shared
            .fence
            .SetEventOnCompletion(value, shared.event.handle())
    } {
        tracing::warn!(error = %GpuError::call("SetEventOnCompletion", &e), "fence wait failed");
        wait_for_work(shared);
        return;
    }
    match shared.event.wait(COMPLETION_POLL_MS) {
        Ok(true) => {}
        Ok(false) => warn_if_hung(shared),
        Err(error) => tracing::warn!(%error, "fence event wait failed"),
    }
}

/// Sleeps until a submission or the shutdown, at most one poll.
fn wait_for_work(shared: &Shared) {
    let state = lock(&shared.state);
    if state.shutdown || state.len > 0 {
        return;
    }
    let poll = Duration::from_millis(u64::from(COMPLETION_POLL_MS));
    let _unused = shared
        .changed
        .wait_timeout(state, poll)
        .unwrap_or_else(PoisonError::into_inner);
}

/// Sleeps until the queue shuts down, after a removal.
fn wait_for_shutdown(shared: &Shared) {
    let poll = Duration::from_millis(u64::from(COMPLETION_POLL_MS));
    let mut state = lock(&shared.state);
    while !state.shutdown {
        state = shared
            .changed
            .wait_timeout(state, poll)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
}

/// Warns, rate-limited, with breadcrumbs when the oldest list in flight
/// has run longer than [`HANG_WARN_MS`].
fn warn_if_hung(shared: &Shared) {
    let state = lock(&shared.state);
    let Some(oldest) = state.ring[state.head].as_ref() else {
        return;
    };
    if state.len == 0 || oldest.since.elapsed() < Duration::from_millis(HANG_WARN_MS) {
        return;
    }
    let (started, completed) = shared.breadcrumbs.read(oldest.list.slot);
    let (slot, ticket) = (oldest.list.slot, oldest.ticket);
    drop(state);
    if let Some(count) = shared.hang.tick() {
        tracing::warn!(
            slot,
            ticket,
            started,
            completed,
            count,
            "{}",
            shared.hang.message()
        );
    }
}

/// Builds, logs and keeps the device-lost report, and wakes waiters.
fn on_removed(shared: &Shared) {
    let reason = removed_reason(&shared.device).unwrap_or(0);
    let dred = dred::read(&shared.device);
    let mut report = DeviceLostReport {
        reason,
        completed: shared.completed.load(Ordering::Acquire),
        lists: Vec::new(),
        dred,
    };
    {
        let state = lock(&shared.state);
        for at in 0..state.len {
            if let Some(f) = &state.ring[(state.head + at) % MAX_IN_FLIGHT] {
                report.lists.push(progress(shared, f));
            }
        }
    }
    tracing::error!("{report}");
    lock(&shared.state).removed = Some(report);
    shared.changed.notify_all();
}

/// How far the GPU got in one list in flight.
fn progress(shared: &Shared, f: &InFlight) -> ListProgress {
    let (started, completed) = shared.breadcrumbs.read(f.list.slot);
    let log = f.list.log.lock().unwrap_or_else(PoisonError::into_inner);
    ListProgress::new(f.list.slot, f.ticket, &log, started, completed)
}
