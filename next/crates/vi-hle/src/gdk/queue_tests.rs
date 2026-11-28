use std::sync::atomic::AtomicUsize;

use super::*;

/// What a test callback records.
#[derive(Debug, Default)]
pub(crate) struct Probe {
    pub ran: AtomicUsize,
    pub canceled: AtomicUsize,
    pub running: AtomicUsize,
    pub overlapped: AtomicUsize,
    pub thread: AtomicUsize,
}

impl Probe {
    pub(crate) fn context(&self) -> *mut c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }

    pub(crate) fn ran(&self) -> usize {
        self.ran.load(Ordering::SeqCst)
    }

    pub(crate) fn canceled(&self) -> usize {
        self.canceled.load(Ordering::SeqCst)
    }
}

fn thread_id() -> usize {
    // SAFETY: no arguments.
    usize::try_from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }).unwrap()
}

/// A callback: counts the run, notes overlap with another run.
pub(crate) unsafe extern "system" fn record(context: *mut c_void, canceled: bool) {
    // SAFETY: tests pass a `Probe` that outlives their queues.
    let probe = unsafe { &*context.cast::<Probe>() };
    if canceled {
        probe.canceled.fetch_add(1, Ordering::SeqCst);
        return;
    }
    if probe.running.fetch_add(1, Ordering::SeqCst) > 0 {
        probe.overlapped.fetch_add(1, Ordering::SeqCst);
    }
    probe.thread.store(thread_id(), Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(2));
    probe.running.fetch_sub(1, Ordering::SeqCst);
    probe.ran.fetch_add(1, Ordering::SeqCst);
}

/// Waits up to five seconds for `done`.
pub(crate) fn eventually(done: impl Fn() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    done()
}

const MANUAL: u32 = 0;
const POOL: u32 = 1;
const SERIAL: u32 = 2;
const IMMEDIATE: u32 = 3;

#[test]
fn a_manual_port_runs_a_callback_only_when_dispatched() {
    let queues = Queues::new();
    let probe = Probe::default();
    let queue = queues.create(MANUAL, MANUAL).unwrap();
    assert_eq!(
        queues.submit(queue, 0, 0, probe.context(), Some(record)),
        S_OK
    );
    assert_eq!(probe.ran(), 0);
    assert_eq!(queues.stats().pending, 1);
    // The completion port has nothing; the work port has the callback.
    assert!(!queues.dispatch(queue, 1, 0));
    assert!(queues.dispatch(queue, 0, 0));
    assert_eq!(probe.ran(), 1);
    assert_eq!(probe.thread.load(Ordering::SeqCst), thread_id());
    let start = Instant::now();
    assert!(!queues.dispatch(queue, 0, 20));
    assert!(start.elapsed() >= Duration::from_millis(20));
    assert!(queues.close(queue));
    assert_eq!(
        queues.stats(),
        QueueStats {
            queues: 0,
            pending: 0,
            delayed: 0
        }
    );
}

#[test]
fn an_immediate_port_runs_on_the_submitting_thread() {
    let queues = Queues::new();
    let probe = Probe::default();
    let queue = queues.create(IMMEDIATE, IMMEDIATE).unwrap();
    assert_eq!(
        queues.submit(queue, 1, 0, probe.context(), Some(record)),
        S_OK
    );
    assert_eq!(probe.ran(), 1);
    assert_eq!(probe.thread.load(Ordering::SeqCst), thread_id());
    assert!(queues.close(queue));
}

#[test]
fn pool_ports_run_on_pool_threads_and_serialized_ones_one_at_a_time() {
    let queues = Queues::new();
    let (pooled, serial) = (Probe::default(), Probe::default());
    let pool_queue = queues.create(POOL, POOL).unwrap();
    let serial_queue = queues.create(SERIAL, SERIAL).unwrap();
    for _ in 0..20 {
        assert_eq!(
            queues.submit(pool_queue, 0, 0, pooled.context(), Some(record)),
            S_OK
        );
        assert_eq!(
            queues.submit(serial_queue, 0, 0, serial.context(), Some(record)),
            S_OK
        );
    }
    assert!(eventually(|| pooled.ran() == 20 && serial.ran() == 20));
    assert_ne!(pooled.thread.load(Ordering::SeqCst), thread_id());
    assert_eq!(serial.overlapped.load(Ordering::SeqCst), 0);
    assert!(queues.close(pool_queue) && queues.close(serial_queue));
    assert!(eventually(|| queues.stats().pending == 0));
    assert_eq!(queues.stats().queues, 0);
}

#[test]
fn delayed_callbacks_wait_their_delay() {
    let queues = Queues::new();
    let probe = Probe::default();
    let queue = queues.create(POOL, POOL).unwrap();
    let start = Instant::now();
    assert_eq!(
        queues.submit(queue, 0, 30, probe.context(), Some(record)),
        S_OK
    );
    assert_eq!(queues.stats().delayed, 1);
    assert!(eventually(|| probe.ran() == 1));
    assert!(start.elapsed() >= Duration::from_millis(30));
    assert!(queues.close(queue));
    assert_eq!(queues.stats().delayed, 0);
}

static TERMINATED: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn on_terminated(context: *mut c_void) {
    TERMINATED.fetch_add(context as usize, Ordering::SeqCst);
}

#[test]
fn terminating_cancels_what_waits_and_refuses_more() {
    let queues = Queues::new();
    let probe = Probe::default();
    let queue = queues.create(MANUAL, MANUAL).unwrap();
    assert_eq!(
        queues.submit(queue, 0, 0, probe.context(), Some(record)),
        S_OK
    );
    assert_eq!(
        queues.submit(queue, 1, 60_000, probe.context(), Some(record)),
        S_OK
    );
    let context = std::ptr::without_provenance_mut(7);
    assert_eq!(queues.terminate(queue, context, Some(on_terminated)), S_OK);
    assert_eq!((probe.ran(), probe.canceled()), (0, 2));
    assert!(TERMINATED.load(Ordering::SeqCst) >= 7);
    assert_eq!(
        queues.submit(queue, 0, 0, probe.context(), Some(record)),
        E_ABORT
    );
    let start = Instant::now();
    assert!(!queues.dispatch(queue, 0, INFINITE));
    assert!(start.elapsed() < Duration::from_secs(1));
    assert!(queues.close(queue));
    assert_eq!(
        queues.stats(),
        QueueStats {
            queues: 0,
            pending: 0,
            delayed: 0
        }
    );
}

#[test]
fn callbacks_left_on_a_closed_queue_run_canceled() {
    let queues = Queues::new();
    let probe = Probe::default();
    let queue = queues.create(MANUAL, MANUAL).unwrap();
    assert_eq!(
        queues.submit(queue, 0, 0, probe.context(), Some(record)),
        S_OK
    );
    assert!(queues.close(queue));
    assert_eq!(probe.canceled(), 1);
    assert_eq!(queues.stats().pending, 0);
}

#[test]
fn handles_are_duplicated_closed_and_then_refused() {
    let queues = Queues::new();
    let queue = queues.create(MANUAL, MANUAL).unwrap();
    let copy = queues.duplicate(queue).unwrap();
    assert_ne!(copy, queue);
    assert!(queues.close(queue));
    assert!(!queues.close(queue), "closed once");
    assert!(queues.get(copy).is_ok());
    assert!(queues.close(copy));
    assert_eq!(queues.get(copy).err(), Some(E_INVALIDARG));
    assert_eq!(queues.create(9, 0), Err(E_INVALIDARG));
    assert_eq!(queues.get(queue | 1).err(), Some(E_INVALIDARG));
    assert_eq!(queues.stats().queues, 0);
}

#[test]
fn a_composite_queue_shares_the_ports_it_is_made_of() {
    let queues = Queues::new();
    let probe = Probe::default();
    let source = queues.create(MANUAL, MANUAL).unwrap();
    let work = queues.port_handle(source, 0).unwrap();
    let completion = queues.port_handle(source, 1).unwrap();
    assert_ne!(work, completion);
    assert_eq!(
        queues.create_composite(source, completion),
        Err(E_INVALIDARG)
    );
    let composite = queues.create_composite(work, completion).unwrap();
    assert_eq!(
        queues.submit(composite, 0, 0, probe.context(), Some(record)),
        S_OK
    );
    assert!(
        queues.dispatch(source, 0, 0),
        "the source's work port has it"
    );
    assert_eq!(probe.ran(), 1);
    // Closing the source keeps the ports the composite holds.
    assert!(queues.close(source));
    assert_eq!(
        queues.submit(composite, 1, 0, probe.context(), Some(record)),
        S_OK
    );
    assert!(queues.dispatch(composite, 1, 0));
    assert!(queues.close(composite));
    assert_eq!(queues.stats().queues, 0);
}

#[test]
fn the_process_queue_is_a_pool_queue_until_the_title_sets_one() {
    let queues = Queues::new();
    let probe = Probe::default();
    assert_eq!(queues.submit(0, 0, 0, probe.context(), Some(record)), S_OK);
    assert!(eventually(|| probe.ran() == 1));
    let handle = queues.process_queue().unwrap();
    assert!(queues.close(handle));
    let manual = queues.create(MANUAL, MANUAL).unwrap();
    queues.set_process_queue(manual);
    assert_eq!(queues.submit(0, 0, 0, probe.context(), Some(record)), S_OK);
    assert!(queues.dispatch(manual, 0, 0));
    assert_eq!(probe.ran(), 2);
    queues.set_process_queue(0);
    assert_eq!(
        queues.submit(0, 0, 0, probe.context(), Some(record)),
        E_INVALIDARG
    );
    assert!(queues.process_queue().is_none());
    assert!(queues.close(manual));
    queues.release_process_queue();
    assert_eq!(queues.stats().queues, 0);
}

static MONITORED: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn monitor(_: *mut c_void, _queue: usize, port: u32) {
    MONITORED.fetch_add(1 + port as usize, Ordering::SeqCst);
}

#[test]
fn monitors_hear_of_each_submit_until_unregistered() {
    let queues = Queues::new();
    let probe = Probe::default();
    let queue = queues.create(MANUAL, MANUAL).unwrap();
    let token = queues
        .register_monitor(queue, std::ptr::null_mut(), Some(monitor))
        .unwrap();
    let before = MONITORED.load(Ordering::SeqCst);
    assert_eq!(
        queues.submit(queue, 1, 0, probe.context(), Some(record)),
        S_OK
    );
    assert_eq!(MONITORED.load(Ordering::SeqCst), before + 2);
    queues.unregister_monitor(queue, token);
    assert_eq!(
        queues.submit(queue, 1, 0, probe.context(), Some(record)),
        S_OK
    );
    assert_eq!(MONITORED.load(Ordering::SeqCst), before + 2);
    assert!(queues.close(queue));
    assert_eq!(probe.canceled(), 2);
}
