//! Task queues (`XTaskQueue`): where the runtime's callbacks run.
//!
//! **The console's contract.** A queue has two ports, work and
//! completion, each with its own dispatch mode: manual (the title calls
//! `XTaskQueueDispatch`), thread pool (any pool thread), serialized thread
//! pool (pool threads, one callback at a time) or immediate (on the
//! submitting thread). A callback is `(context, canceled)`. A queue handle
//! is duplicated and closed like a kernel handle, and a null handle means
//! the process queue, a thread-pool queue unless the title sets another.
//! A composite queue is made of other queues' ports. Terminating a queue
//! cancels what it still holds (the callbacks run with `canceled` set),
//! refuses new work and ends waits in `XTaskQueueDispatch`. Monitors hear
//! of every callback submitted.
//!
//! **What we do.** Queues live in a bounded, generation-checked table of
//! their own ([`MAX_QUEUES`]), so a closed handle is refused rather than
//! reused. A port handle is its queue's handle with the port in the two
//! low bits (1 work, 2 completion), which queue handles never have. A
//! port holds at most [`MAX_PORT_TASKS`] callbacks; a submit past it fails
//! with `E_OUTOFMEMORY`. Thread-pool ports run on [`super::pool`]; delayed
//! callbacks wait there too and are delivered (monitors told, immediate
//! ports run) by a pool thread. Callbacks left on a port nobody holds any
//! more run canceled as it is dropped.
//!
//! **What is unknown.** Whether `XTaskQueueTerminate` without `wait` calls
//! its callback later on the console; here it is called before it returns.
//! Waits the title asks to be infinite are taken in slices and end when the
//! runtime shuts down.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use vi_core::RateLimited;

use crate::com::{E_ABORT, E_INVALIDARG, E_OUTOFMEMORY, HRESULT, S_OK};
use crate::handles::{HandleTable, TitleHandle};

use super::pool::{Job, Pool, PoolRef};

/// Most queues open at once.
pub(crate) const MAX_QUEUES: usize = 1024;
/// Most callbacks one port holds.
pub(crate) const MAX_PORT_TASKS: usize = 4096;
/// Most monitors one queue has.
pub(crate) const MAX_MONITORS: usize = 16;
/// Most callbacks a serialized port runs before it lets other ports go.
const SERIAL_BATCH: usize = 64;
/// The slice an infinite wait is taken in.
const WAIT_SLICE: Duration = Duration::from_millis(100);
/// `INFINITE`.
pub(crate) const INFINITE: u32 = u32::MAX;

/// A pool port could not be given a turn: the pool's list is full.
static FULL_POOL: RateLimited =
    RateLimited::new("the GDK pool's job list is full; a port waits for its next submit");

/// A task queue callback.
pub(crate) type Callback = unsafe extern "system" fn(context: *mut c_void, canceled: bool);
/// A monitor: `(context, queue, port)`.
pub(crate) type MonitorCallback = unsafe extern "system" fn(*mut c_void, usize, u32);

/// A port of a queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum PortKind {
    /// `XTaskQueuePort::Work`.
    Work = 0,
    /// `XTaskQueuePort::Completion`.
    Completion = 1,
}

impl PortKind {
    /// The port the title names, if any.
    pub(crate) const fn from_raw(port: u32) -> Option<Self> {
        match port {
            0 => Some(Self::Work),
            1 => Some(Self::Completion),
            _ => None,
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// How a port runs its callbacks (`XTaskQueueDispatchMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    /// The title dispatches.
    Manual,
    /// Any pool thread.
    ThreadPool,
    /// Pool threads, one callback at a time.
    Serialized,
    /// On the submitting thread.
    Immediate,
}

impl Mode {
    /// The mode the title names, if any.
    pub(crate) const fn from_raw(mode: u32) -> Option<Self> {
        match mode {
            0 => Some(Self::Manual),
            1 => Some(Self::ThreadPool),
            2 => Some(Self::Serialized),
            3 => Some(Self::Immediate),
            _ => None,
        }
    }
}

/// A callback and its context, for the queue `queue` (by id).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Task {
    queue: u64,
    context: usize,
    callback: Callback,
}

impl Task {
    /// `callback(context, ..)` for the queue with id `queue`.
    pub(crate) fn new(queue: u64, context: *mut c_void, callback: Callback) -> Self {
        Self {
            queue,
            context: context as usize,
            callback,
        }
    }

    /// Runs the callback.
    fn run(self, canceled: bool) {
        // SAFETY: the callback and context the title (or our code) gave
        // together, called as the runtime calls them.
        unsafe { (self.callback)(self.context as *mut c_void, canceled) };
    }
}

/// Callbacks waiting on a port, and whether a pool thread drains it.
#[derive(Debug, Default)]
struct PortState {
    tasks: VecDeque<Task>,
    draining: bool,
}

/// A port: its mode and what waits on it.
#[derive(Debug)]
pub(crate) struct Port {
    mode: Mode,
    state: Mutex<PortState>,
    ready: Condvar,
    /// Callbacks waiting on every port, shared with the system.
    pending: Arc<AtomicUsize>,
}

impl Port {
    fn new(mode: Mode, pending: Arc<AtomicUsize>) -> Arc<Self> {
        Arc::new(Self {
            mode,
            state: Mutex::default(),
            ready: Condvar::new(),
            pending,
        })
    }

    fn lock(&self) -> MutexGuard<'_, PortState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes `task` for the port: runs it now (immediate), queues it, and
    /// for pool ports has the pool run it.
    fn submit(self: &Arc<Self>, task: Task, pool: &PoolRef<QueueJob>) -> HRESULT {
        if self.mode == Mode::Immediate {
            task.run(false);
            return S_OK;
        }
        let mut state = self.lock();
        if state.tasks.len() >= MAX_PORT_TASKS {
            return E_OUTOFMEMORY;
        }
        state.tasks.push_back(task);
        self.pending.fetch_add(1, Ordering::Relaxed);
        let schedule = match self.mode {
            Mode::ThreadPool => true,
            Mode::Serialized => !std::mem::replace(&mut state.draining, true),
            Mode::Manual | Mode::Immediate => false,
        };
        drop(state);
        self.ready.notify_one();
        if schedule {
            self.schedule(pool);
        }
        S_OK
    }

    /// Gives the port a turn on the pool; with the pool full it waits for
    /// the next submit.
    fn schedule(self: &Arc<Self>, pool: &PoolRef<QueueJob>) {
        if pool.submit(QueueJob::Drain(Arc::clone(self))).is_err() {
            FULL_POOL.hit();
            self.lock().draining = false;
        }
    }

    fn pop(&self, state: &mut PortState) -> Option<Task> {
        let task = state.tasks.pop_front()?;
        self.pending.fetch_sub(1, Ordering::Relaxed);
        Some(task)
    }

    /// A pool thread's turn: one callback, or a batch of a serialized port.
    fn drain(self: Arc<Self>, pool: &PoolRef<QueueJob>) {
        if self.mode != Mode::Serialized {
            let task = self.pop(&mut self.lock());
            if let Some(task) = task {
                task.run(false);
            }
            return;
        }
        for _ in 0..SERIAL_BATCH {
            let task = self.pop(&mut self.lock());
            let Some(task) = task else {
                self.lock().draining = false;
                return;
            };
            task.run(false);
        }
        // More waits: the port goes to the back of the pool's list.
        self.schedule(pool);
    }

    /// Takes the callbacks of queue `id` off the port, for canceling.
    fn take_queue(&self, id: u64) -> Vec<Task> {
        let mut state = self.lock();
        let mut taken = Vec::new();
        let mut kept = VecDeque::with_capacity(state.tasks.len());
        for task in state.tasks.drain(..) {
            if task.queue == id {
                taken.push(task);
            } else {
                kept.push_back(task);
            }
        }
        state.tasks = kept;
        self.pending.fetch_sub(taken.len(), Ordering::Relaxed);
        drop(state);
        self.ready.notify_all();
        taken
    }

    /// Waits up to `timeout` for a callback of a manual port; `None` if
    /// none came, or none can (`ended`).
    fn wait_task(&self, timeout: Duration, ended: &dyn Fn() -> bool) -> Option<Task> {
        // An infinite wait has no deadline; `ended` ends it.
        let deadline = Instant::now().checked_add(timeout);
        let mut state = self.lock();
        loop {
            if let Some(task) = self.pop(&mut state) {
                return Some(task);
            }
            let left = deadline.map_or(WAIT_SLICE, |deadline| {
                deadline.saturating_duration_since(Instant::now())
            });
            if left.is_zero() || ended() {
                return None;
            }
            state = self
                .ready
                .wait_timeout(state, left.min(WAIT_SLICE))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

impl Drop for Port {
    fn drop(&mut self) {
        // Nobody can run what is left: the callbacks hear they are canceled.
        let tasks = std::mem::take(&mut self.lock().tasks);
        self.pending.fetch_sub(tasks.len(), Ordering::Relaxed);
        for task in tasks {
            task.run(true);
        }
    }
}

/// A monitor of a queue.
#[derive(Debug, Clone, Copy)]
struct Monitor {
    token: u64,
    context: usize,
    callback: MonitorCallback,
}

/// A task queue: its ports, and what terminating it and monitoring it
/// need.
#[derive(Debug)]
pub(crate) struct Queue {
    id: u64,
    ports: [Arc<Port>; 2],
    /// The handle it was made with, which monitors are told of.
    handle: AtomicUsize,
    terminated: AtomicBool,
    monitors: Mutex<Vec<Monitor>>,
}

impl Queue {
    /// Its id, which its tasks are filed under.
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    /// Whether it was terminated.
    pub(crate) fn is_terminated(&self) -> bool {
        self.terminated.load(Ordering::Acquire)
    }

    /// Gives `task` to `port` now, then tells the monitors.
    fn deliver(&self, port: PortKind, task: Task, pool: &PoolRef<QueueJob>) -> HRESULT {
        let hr = self.ports[port.index()].submit(task, pool);
        if hr < 0 {
            return hr;
        }
        let monitors = self
            .monitors
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let handle = self.handle.load(Ordering::Relaxed);
        for monitor in monitors {
            // SAFETY: the monitor and context the title registered together.
            unsafe { (monitor.callback)(monitor.context as *mut c_void, handle, port as u32) };
        }
        S_OK
    }
}

/// What the pool runs for queues.
#[derive(Debug)]
pub(crate) enum QueueJob {
    /// A pool port's turn.
    Drain(Arc<Port>),
    /// A delayed callback, now due.
    Deliver {
        /// The queue it was submitted to.
        queue: Arc<Queue>,
        /// Its port.
        port: PortKind,
        /// The callback.
        task: Task,
    },
}

impl Job for QueueJob {
    fn run(self, pool: &PoolRef<Self>) {
        match self {
            Self::Drain(port) => port.drain(pool),
            Self::Deliver { queue, port, task } => {
                if queue.is_terminated() || queue.deliver(port, task, pool) < 0 {
                    task.run(true);
                }
            }
        }
    }

    fn cancel(self) {
        match self {
            // The port's own drop cancels what it holds.
            Self::Drain(_) => {}
            Self::Deliver { task, .. } => task.run(true),
        }
    }
}

/// The process queue: made on first use, set by the title, or cleared.
#[derive(Debug)]
enum ProcessQueue {
    Unmade,
    Set(TitleHandle),
    Cleared,
}

/// The counts of the queue system, for tests and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QueueStats {
    /// Queue handles open, ours included.
    pub queues: usize,
    /// Callbacks waiting on ports.
    pub pending: usize,
    /// Delayed callbacks not yet due.
    pub delayed: usize,
}

/// Every task queue of the process.
#[derive(Debug)]
pub(crate) struct Queues {
    table: HandleTable<Queue>,
    process: Mutex<ProcessQueue>,
    pending: Arc<AtomicUsize>,
    next_id: AtomicU64,
    next_token: AtomicU64,
    pool: Pool<QueueJob>,
}

impl Default for Queues {
    fn default() -> Self {
        Self::new()
    }
}

/// A queue handle from the title: the queue, or `E_INVALIDARG`.
fn queue_handle(raw: usize) -> Result<TitleHandle, HRESULT> {
    if raw & 3 != 0 {
        return Err(E_INVALIDARG);
    }
    TitleHandle::from_raw(raw).ok_or(E_INVALIDARG)
}

impl Queues {
    /// No queues yet.
    pub(crate) fn new() -> Self {
        Self {
            table: HandleTable::with_capacity(MAX_QUEUES),
            process: Mutex::new(ProcessQueue::Unmade),
            pending: Arc::new(AtomicUsize::new(0)),
            next_id: AtomicU64::new(1),
            next_token: AtomicU64::new(1),
            pool: Pool::new(),
        }
    }

    /// The counts now.
    pub(crate) fn stats(&self) -> QueueStats {
        QueueStats {
            queues: self.table.open_count(),
            pending: self.pending.load(Ordering::Relaxed),
            delayed: self.pool.stats().delayed,
        }
    }

    /// A new queue over `ports`; its handle.
    fn insert(&self, ports: [Arc<Port>; 2]) -> Result<usize, HRESULT> {
        let queue = Queue {
            id: self.next_id.fetch_add(1, Ordering::Relaxed),
            ports,
            handle: AtomicUsize::new(0),
            terminated: AtomicBool::new(false),
            monitors: Mutex::new(Vec::new()),
        };
        let handle = self.table.insert(queue).map_err(|_| E_OUTOFMEMORY)?;
        if let Ok(queue) = self.table.get(handle) {
            queue.handle.store(handle.raw(), Ordering::Relaxed);
        }
        Ok(handle.raw())
    }

    /// `XTaskQueueCreate`: a queue with new ports of these modes.
    pub(crate) fn create(&self, work: u32, completion: u32) -> Result<usize, HRESULT> {
        let (Some(work), Some(completion)) = (Mode::from_raw(work), Mode::from_raw(completion))
        else {
            return Err(E_INVALIDARG);
        };
        let pending = &self.pending;
        self.insert([
            Port::new(work, Arc::clone(pending)),
            Port::new(completion, Arc::clone(pending)),
        ])
    }

    /// The queue behind `raw` (null: the process queue).
    pub(crate) fn get(&self, raw: usize) -> Result<Arc<Queue>, HRESULT> {
        if raw == 0 {
            let handle = self.process_handle().ok_or(E_INVALIDARG)?;
            return self.table.get(handle).map_err(|_| E_INVALIDARG);
        }
        self.table.get(queue_handle(raw)?).map_err(|_| E_INVALIDARG)
    }

    /// The process queue's handle (ours), made now if it never was.
    fn process_handle(&self) -> Option<TitleHandle> {
        let mut process = self.process.lock().unwrap_or_else(PoisonError::into_inner);
        match *process {
            ProcessQueue::Set(handle) => Some(handle),
            ProcessQueue::Cleared => None,
            ProcessQueue::Unmade => {
                let raw = self.create(1, 1).ok()?;
                let handle = TitleHandle::from_raw(raw)?;
                *process = ProcessQueue::Set(handle);
                Some(handle)
            }
        }
    }

    /// `XTaskQueueGetPort`: the port's handle.
    pub(crate) fn port_handle(&self, raw: usize, port: u32) -> Result<usize, HRESULT> {
        let port = PortKind::from_raw(port).ok_or(E_INVALIDARG)?;
        let handle = if raw == 0 {
            self.process_handle().ok_or(E_INVALIDARG)?
        } else {
            queue_handle(raw)?
        };
        self.table.get(handle).map_err(|_| E_INVALIDARG)?;
        Ok(handle.raw() | (port.index() + 1))
    }

    /// The port a port handle names.
    fn port_of(&self, raw: usize) -> Result<Arc<Port>, HRESULT> {
        let port = match raw & 3 {
            1 => PortKind::Work,
            2 => PortKind::Completion,
            _ => return Err(E_INVALIDARG),
        };
        let queue = self.get(raw & !3)?;
        Ok(Arc::clone(&queue.ports[port.index()]))
    }

    /// `XTaskQueueCreateComposite`: a queue over two existing ports.
    pub(crate) fn create_composite(
        &self,
        work: usize,
        completion: usize,
    ) -> Result<usize, HRESULT> {
        let ports = [self.port_of(work)?, self.port_of(completion)?];
        self.insert(ports)
    }

    /// `XTaskQueueDuplicateHandle`.
    pub(crate) fn duplicate(&self, raw: usize) -> Result<usize, HRESULT> {
        let handle = if raw == 0 {
            self.process_handle().ok_or(E_INVALIDARG)?
        } else {
            queue_handle(raw)?
        };
        let duplicate = self.table.duplicate(handle).map_err(|_| E_INVALIDARG)?;
        Ok(duplicate.raw())
    }

    /// `XTaskQueueCloseHandle`; whether the handle was open.
    pub(crate) fn close(&self, raw: usize) -> bool {
        let Ok(handle) = queue_handle(raw) else {
            return false;
        };
        let closed = self.table.close(handle);
        // The queue, and ports no other queue holds, drop here.
        closed.is_ok()
    }

    /// `XTaskQueueSubmitDelayedCallback` (and the undelayed submit).
    pub(crate) fn submit(
        &self,
        raw: usize,
        port: u32,
        delay_ms: u32,
        context: *mut c_void,
        callback: Option<Callback>,
    ) -> HRESULT {
        let (Some(port), Some(callback)) = (PortKind::from_raw(port), callback) else {
            return E_INVALIDARG;
        };
        let queue = match self.get(raw) {
            Ok(queue) => queue,
            Err(hr) => return hr,
        };
        let task = Task::new(queue.id, context, callback);
        self.submit_task(&queue, port, delay_ms, task)
    }

    /// Submits `task` to `queue`'s `port` after `delay_ms`.
    pub(crate) fn submit_task(
        &self,
        queue: &Arc<Queue>,
        port: PortKind,
        delay_ms: u32,
        task: Task,
    ) -> HRESULT {
        if queue.is_terminated() {
            return E_ABORT;
        }
        if delay_ms == 0 {
            return queue.deliver(port, task, &self.pool);
        }
        let job = QueueJob::Deliver {
            queue: Arc::clone(queue),
            port,
            task,
        };
        let delay = Duration::from_millis(u64::from(delay_ms));
        match self.pool.submit_delayed(job, delay) {
            Ok(()) => S_OK,
            Err(_) => E_OUTOFMEMORY,
        }
    }

    /// `XTaskQueueDispatch`: runs one callback of a manual port, waiting up
    /// to `timeout_ms`; whether one ran.
    pub(crate) fn dispatch(&self, raw: usize, port: u32, timeout_ms: u32) -> bool {
        let (Ok(queue), Some(port)) = (self.get(raw), PortKind::from_raw(port)) else {
            return false;
        };
        let port = &queue.ports[port.index()];
        if port.mode != Mode::Manual {
            return false;
        }
        let rt = crate::runtime::runtime();
        let ended = || queue.is_terminated() || rt.is_shutting_down();
        let timeout = if timeout_ms == INFINITE {
            Duration::MAX
        } else {
            Duration::from_millis(u64::from(timeout_ms))
        };
        if let Some(task) = port.wait_task(timeout, &ended) {
            task.run(false);
            return true;
        }
        // Nothing of ours is held once the queue is: a title thread may end
        // here.
        drop(queue);
        crate::threads::end_if_shutting_down(rt);
        false
    }

    /// `XTaskQueueTerminate`: cancels what the queue holds, refuses new
    /// work, ends dispatch waits, then calls `callback(context)`.
    pub(crate) fn terminate(
        &self,
        raw: usize,
        context: *mut c_void,
        callback: Option<unsafe extern "system" fn(*mut c_void)>,
    ) -> HRESULT {
        let queue = match self.get(raw) {
            Ok(queue) => queue,
            Err(hr) => return hr,
        };
        queue.terminated.store(true, Ordering::Release);
        let id = queue.id;
        let mut canceled = Vec::new();
        for port in &queue.ports {
            canceled.extend(port.take_queue(id));
        }
        let delayed = self.pool.take_delayed(|job| match job {
            QueueJob::Deliver { queue, .. } => queue.id == id,
            QueueJob::Drain(_) => false,
        });
        for task in canceled {
            task.run(true);
        }
        for job in delayed {
            job.cancel();
        }
        if let Some(callback) = callback {
            // SAFETY: the callback and context the title gave together.
            unsafe { callback(context) };
        }
        S_OK
    }

    /// `XTaskQueueRegisterMonitor`: the token.
    pub(crate) fn register_monitor(
        &self,
        raw: usize,
        context: *mut c_void,
        callback: Option<MonitorCallback>,
    ) -> Result<u64, HRESULT> {
        let callback = callback.ok_or(E_INVALIDARG)?;
        let queue = self.get(raw)?;
        let mut monitors = queue
            .monitors
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if monitors.len() >= MAX_MONITORS {
            return Err(E_OUTOFMEMORY);
        }
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        monitors.push(Monitor {
            token,
            context: context as usize,
            callback,
        });
        Ok(token)
    }

    /// `XTaskQueueUnregisterMonitor`.
    pub(crate) fn unregister_monitor(&self, raw: usize, token: u64) {
        if let Ok(queue) = self.get(raw) {
            let mut monitors = queue
                .monitors
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            monitors.retain(|monitor| monitor.token != token);
        }
    }

    /// `XTaskQueueGetCurrentProcessTaskQueue`: a new handle to the process
    /// queue, if there is one.
    pub(crate) fn process_queue(&self) -> Option<usize> {
        let handle = self.process_handle()?;
        self.table.duplicate(handle).ok().map(TitleHandle::raw)
    }

    /// `XTaskQueueSetCurrentProcessTaskQueue`: the process queue becomes
    /// `raw`'s (a reference of ours), or none for null.
    pub(crate) fn set_process_queue(&self, raw: usize) {
        let new = if raw == 0 {
            ProcessQueue::Cleared
        } else {
            match queue_handle(raw).and_then(|h| self.table.duplicate(h).map_err(|_| E_INVALIDARG))
            {
                Ok(handle) => ProcessQueue::Set(handle),
                Err(_) => return,
            }
        };
        let old = {
            let mut process = self.process.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::replace(&mut *process, new)
        };
        if let ProcessQueue::Set(old) = old {
            let closed = self.table.close(old);
            drop(closed);
        }
    }

    /// Closes our own reference to the process queue, if we hold one.
    pub(crate) fn release_process_queue(&self) {
        self.set_process_queue(0);
        *self.process.lock().unwrap_or_else(PoisonError::into_inner) = ProcessQueue::Unmade;
    }
}

#[cfg(test)]
#[path = "queue_tests.rs"]
pub(crate) mod tests;
