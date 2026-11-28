//! The GDK runtime's thread pool: the threads that run thread-pool task
//! queue callbacks, and the clock of delayed ones.
//!
//! **What we do.** Workers are title threads ([`crate::threads`]): the
//! callbacks they run are title code, which needs its TLS. A worker starts
//! when a job is submitted and no worker is idle, up to [`MAX_WORKERS`], so
//! a callback that waits for another rarely starves it; past the ceiling
//! jobs wait (logged, rate-limited). An idle worker ends after
//! [`IDLE_EXIT`], unless delayed jobs wait, and every worker ends when the
//! pool is dropped or the runtime shuts down.
//!
//! Jobs wait in one bounded list ([`MAX_JOBS`]); a submit past it is
//! refused and the job handed back. Delayed jobs wait in a second bounded
//! list ([`MAX_DELAYED`]) until they are due; whichever worker wakes first
//! after that moves them to the first list, so the pool needs no timer
//! thread. Jobs still waiting when the pool is dropped are canceled.
//!
//! **What is unknown.** How many threads the console's pool has; ours is
//! sized for a title that blocks in callbacks.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use vi_core::RateLimited;

/// Most workers at once.
pub(crate) const MAX_WORKERS: usize = 16;
/// Most jobs waiting for a worker.
pub(crate) const MAX_JOBS: usize = 8192;
/// Most delayed jobs waiting to be due.
pub(crate) const MAX_DELAYED: usize = 1024;
/// How long an idle worker waits before it looks at the clock and the
/// shutdown signal again.
const IDLE_WAIT: Duration = Duration::from_millis(100);
/// How long a worker stays idle before it ends.
pub(crate) const IDLE_EXIT: Duration = Duration::from_secs(10);
/// Each worker's stack reservation: title callbacks run on it.
const WORKER_STACK: usize = 4 << 20;

/// Jobs waited because every worker was busy and the ceiling reached.
static SATURATED: RateLimited =
    RateLimited::new("every GDK pool worker is busy; jobs wait for one");
/// A worker could not be started.
static NO_WORKER: RateLimited = RateLimited::new("a GDK pool worker did not start");

/// Work the pool runs.
pub(crate) trait Job: Send + Sized + 'static {
    /// Runs the job on a worker of `pool`.
    fn run(self, pool: &PoolRef<Self>);
    /// The job will never run: it is dropped with the pool.
    fn cancel(self);
}

/// What the pool's lock guards.
struct State<J> {
    jobs: VecDeque<J>,
    /// Delayed jobs and when they are due, in submission order.
    delayed: Vec<(Instant, J)>,
    workers: usize,
    idle: usize,
    closed: bool,
}

/// The shared part of a [`Pool`].
struct Shared<J> {
    state: Mutex<State<J>>,
    ready: Condvar,
}

/// The pool's counts, for tests and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PoolStats {
    /// Jobs waiting for a worker.
    pub jobs: usize,
    /// Delayed jobs not yet due.
    pub delayed: usize,
    /// Workers alive.
    pub workers: usize,
}

/// A thread pool of title threads running `J`s, owned: dropping it ends
/// its workers and cancels the jobs still waiting.
pub(crate) struct Pool<J: Job>(PoolRef<J>);

/// A handle to a [`Pool`], as its workers and jobs hold it.
pub(crate) struct PoolRef<J: Job> {
    shared: Arc<Shared<J>>,
}

impl<J: Job> std::ops::Deref for Pool<J> {
    type Target = PoolRef<J>;

    fn deref(&self) -> &PoolRef<J> {
        &self.0
    }
}

impl<J: Job> std::fmt::Debug for Pool<J> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pool")
            .field("stats", &self.stats())
            .finish()
    }
}

impl<J: Job> Default for Pool<J> {
    fn default() -> Self {
        Self::new()
    }
}

impl<J: Job> Pool<J> {
    /// A pool with no worker yet.
    pub(crate) fn new() -> Self {
        Self(PoolRef {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    jobs: VecDeque::new(),
                    delayed: Vec::new(),
                    workers: 0,
                    idle: 0,
                    closed: false,
                }),
                ready: Condvar::new(),
            }),
        })
    }
}

impl<J: Job> PoolRef<J> {
    /// A handle to the same pool, for a worker.
    fn share(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<J>> {
        self.shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Queues `job` for a worker.
    ///
    /// # Errors
    ///
    /// The job, if [`MAX_JOBS`] wait already or the pool is closed.
    pub(crate) fn submit(&self, job: J) -> Result<(), J> {
        let mut state = self.lock();
        if state.closed || state.jobs.len() >= MAX_JOBS {
            return Err(job);
        }
        state.jobs.push_back(job);
        self.wake(state);
        Ok(())
    }

    /// Queues `job` to run once `delay` has passed.
    ///
    /// # Errors
    ///
    /// The job, if [`MAX_DELAYED`] wait already or the pool is closed.
    pub(crate) fn submit_delayed(&self, job: J, delay: Duration) -> Result<(), J> {
        let mut state = self.lock();
        if state.closed || state.delayed.len() >= MAX_DELAYED {
            return Err(job);
        }
        state.delayed.push((Instant::now() + delay, job));
        self.wake(state);
        Ok(())
    }

    /// Takes the delayed jobs `matches` picks, which will not run.
    pub(crate) fn take_delayed(&self, matches: impl Fn(&J) -> bool) -> Vec<J> {
        let mut state = self.lock();
        let mut taken = Vec::new();
        let mut at = 0;
        while at < state.delayed.len() {
            if matches(&state.delayed[at].1) {
                taken.push(state.delayed.remove(at).1);
            } else {
                at += 1;
            }
        }
        taken
    }

    /// Wakes an idle worker, or starts one if none is idle.
    fn wake(&self, mut state: MutexGuard<'_, State<J>>) {
        if state.idle > 0 {
            drop(state);
            self.shared.ready.notify_all();
            return;
        }
        if state.workers >= MAX_WORKERS {
            drop(state);
            SATURATED.hit();
            return;
        }
        state.workers += 1;
        drop(state);
        if !self.start_worker() {
            self.lock().workers -= 1;
            NO_WORKER.hit();
        }
    }

    /// Starts one worker; whether it started.
    fn start_worker(&self) -> bool {
        let parameter = Box::into_raw(Box::new(self.share()));
        let rt = crate::runtime::runtime();
        // SAFETY: `worker_main::<J>` takes a boxed `PoolRef<J>`, which it owns
        // once the thread starts.
        let started = unsafe {
            crate::threads::spawn_worker(rt, worker_main::<J>, parameter.cast(), WORKER_STACK)
        };
        if started.is_err() {
            // SAFETY: the thread did not start, so the box is still ours.
            drop(unsafe { Box::from_raw(parameter) });
        }
        // The worker's handle is not kept: the live list waits for it.
        started.is_ok()
    }

    /// The counts now.
    pub(crate) fn stats(&self) -> PoolStats {
        let state = self.lock();
        PoolStats {
            jobs: state.jobs.len(),
            delayed: state.delayed.len(),
            workers: state.workers,
        }
    }

    /// The next job for a worker, waiting while there is none; `None` when
    /// the worker is to end.
    fn next(&self) -> Option<J> {
        let mut state = self.lock();
        let mut idle_since = Instant::now();
        loop {
            move_due(&mut state);
            if let Some(job) = state.jobs.pop_front() {
                return Some(job);
            }
            let ending = state.closed || crate::runtime::runtime().is_shutting_down();
            if ending || (state.delayed.is_empty() && idle_since.elapsed() >= IDLE_EXIT) {
                state.workers -= 1;
                return None;
            }
            let wait = next_due(&state).map_or(IDLE_WAIT, |due| due.min(IDLE_WAIT));
            state.idle += 1;
            let (woken, timeout) = self
                .shared
                .ready
                .wait_timeout(state, wait)
                .unwrap_or_else(PoisonError::into_inner);
            state = woken;
            state.idle -= 1;
            if !timeout.timed_out() {
                idle_since = Instant::now();
            }
        }
    }
}

/// Moves the delayed jobs that are due to the job list, oldest first.
fn move_due<J>(state: &mut State<J>) {
    let now = Instant::now();
    let mut at = 0;
    while at < state.delayed.len() {
        if state.delayed[at].0 <= now {
            let (_, job) = state.delayed.remove(at);
            state.jobs.push_back(job);
        } else {
            at += 1;
        }
    }
}

/// How long until the first delayed job is due.
fn next_due<J>(state: &State<J>) -> Option<Duration> {
    let now = Instant::now();
    state
        .delayed
        .iter()
        .map(|(due, _)| due.saturating_duration_since(now))
        .min()
}

impl<J: Job> Drop for Pool<J> {
    fn drop(&mut self) {
        let (jobs, delayed) = {
            let mut state = self.lock();
            state.closed = true;
            (
                std::mem::take(&mut state.jobs),
                std::mem::take(&mut state.delayed),
            )
        };
        self.shared.ready.notify_all();
        for job in jobs {
            job.cancel();
        }
        for (_, job) in delayed {
            job.cancel();
        }
    }
}

/// A worker: runs jobs until the pool says it is to end.
///
/// # Safety
///
/// `parameter` is a boxed `PoolRef<J>` this thread owns.
unsafe extern "system" fn worker_main<J: Job>(parameter: *mut c_void) -> u32 {
    // SAFETY: the caller's promise.
    let pool = unsafe { Box::from_raw(parameter.cast::<PoolRef<J>>()) };
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        while let Some(job) = pool.next() {
            job.run(&pool);
        }
    }));
    if ran.is_err() {
        tracing::error!("a GDK pool job panicked; its worker ends");
        pool.lock().workers -= 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Counts runs and cancels into its counters.
    struct Count(Arc<(AtomicUsize, AtomicUsize)>);

    impl Job for Count {
        fn run(self, _: &PoolRef<Self>) {
            self.0.0.fetch_add(1, Ordering::SeqCst);
        }
        fn cancel(self) {
            self.0.1.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn wait_for(done: impl Fn() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if done() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    }

    #[test]
    fn jobs_run_on_workers_and_delayed_ones_when_due() {
        let counts = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let pool = Pool::new();
        for _ in 0..10 {
            assert!(pool.submit(Count(Arc::clone(&counts))).is_ok());
        }
        let start = Instant::now();
        let delay = Duration::from_millis(50);
        assert!(
            pool.submit_delayed(Count(Arc::clone(&counts)), delay)
                .is_ok()
        );
        assert!(wait_for(|| counts.0.load(Ordering::SeqCst) == 11));
        assert!(start.elapsed() >= delay);
        assert!(pool.stats().workers <= MAX_WORKERS);
        assert_eq!((pool.stats().jobs, pool.stats().delayed), (0, 0));
    }

    #[test]
    fn delayed_jobs_can_be_taken_back_and_the_rest_are_canceled_on_drop() {
        let counts = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let pool = Pool::new();
        let hour = Duration::from_secs(3600);
        for _ in 0..3 {
            assert!(
                pool.submit_delayed(Count(Arc::clone(&counts)), hour)
                    .is_ok()
            );
        }
        let taken = pool.take_delayed(|_| true);
        assert_eq!(taken.len(), 3);
        taken.into_iter().for_each(Job::cancel);
        assert!(
            pool.submit_delayed(Count(Arc::clone(&counts)), hour)
                .is_ok()
        );
        drop(pool);
        assert_eq!(counts.1.load(Ordering::SeqCst), 4);
        assert_eq!(counts.0.load(Ordering::SeqCst), 0);
        assert!(wait_for(|| Arc::strong_count(&counts) == 1));
    }

    #[test]
    fn a_full_job_list_hands_the_job_back() {
        let counts = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let pool = Pool::new();
        pool.lock().closed = true;
        assert!(pool.submit(Count(Arc::clone(&counts))).is_err());
        pool.lock().closed = false;
    }
}
