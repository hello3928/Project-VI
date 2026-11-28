use std::sync::atomic::AtomicU32;

use super::*;
use crate::gdk::queue::tests::eventually;

/// The provider's record of what it heard, and the task runtime it uses.
#[derive(Debug)]
struct Heard {
    tasks: *const Tasks,
    ops: [AtomicU32; 5],
    /// Whether `DoWork` completes the call (else it stays pending).
    completes: bool,
}

impl Heard {
    fn new(tasks: &Tasks, completes: bool) -> Self {
        Self {
            tasks: std::ptr::from_ref(tasks),
            ops: Default::default(),
            completes,
        }
    }

    fn count(&self, op: u32) -> u32 {
        self.ops[op as usize].load(Ordering::SeqCst)
    }

    fn context(&self) -> *mut c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }
}

/// A provider as a title writes one: `Begin` schedules, `DoWork`
/// completes with four bytes, `GetResult` writes them.
unsafe extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
    // SAFETY: the runtime passes valid data; the context is a `Heard`.
    let data = unsafe { &*data };
    // SAFETY: as above.
    let heard = unsafe { &*data.context.cast::<Heard>() };
    // SAFETY: the test's task runtime outlives its calls.
    let tasks = unsafe { &*heard.tasks };
    heard.ops[op as usize].fetch_add(1, Ordering::SeqCst);
    match op {
        OP_BEGIN => tasks.schedule(data.block, 0),
        OP_DO_WORK if heard.completes => {
            tasks.complete(data.block, S_OK, 4);
            E_PENDING
        }
        OP_DO_WORK => E_PENDING,
        OP_GET_RESULT => {
            // SAFETY: the runtime checked the buffer holds the result size.
            unsafe { data.buffer.cast::<u32>().write_unaligned(0xC0FF_EE00) };
            S_OK
        }
        _ => S_OK,
    }
}

static COMPLETED: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn completed(_: *mut AsyncBlock) {
    COMPLETED.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn a_title_provider_runs_its_work_and_hands_out_its_result() {
    let tasks = Tasks::default();
    let queue = tasks.queues().create(0, 0).unwrap();
    let heard = Heard::new(&tasks, true);
    let mut block = AsyncBlock::on(queue);
    block.callback = Some(completed);
    let before = COMPLETED.load(Ordering::SeqCst);
    let hr = tasks.begin_title(&raw mut block, heard.context(), 0x51, Some(provider));
    assert_eq!(hr, S_OK);
    assert_eq!(tasks.status(&raw mut block, false), E_PENDING);
    assert!(
        tasks.queues().dispatch(queue, 0, 0),
        "DoWork on the work port"
    );
    assert_eq!(tasks.status(&raw mut block, true), S_OK);
    assert!(
        tasks.queues().dispatch(queue, 1, 0),
        "the routine on the completion port"
    );
    assert_eq!(COMPLETED.load(Ordering::SeqCst), before + 1);
    let mut size = 0;
    assert_eq!(Tasks::result_size(&raw mut block, &raw mut size), S_OK);
    assert_eq!(size, 4);
    let (mut value, mut used) = (0_u32, 0);
    let buffer = (&raw mut value).cast();
    assert_eq!(
        tasks.result(&raw mut block, 0x52, 4, buffer, &raw mut used),
        E_INVALIDARG
    );
    assert_eq!(
        tasks.result(&raw mut block, 0x51, 2, buffer, &raw mut used),
        E_NOT_SUFFICIENT_BUFFER
    );
    assert_eq!(
        tasks.result(&raw mut block, 0x51, 4, buffer, &raw mut used),
        S_OK
    );
    assert_eq!((value, used), (0xC0FF_EE00, 4));
    assert_eq!(heard.count(OP_CLEANUP), 1);
    assert_eq!((tasks.len(), tasks.scheduled()), (0, 0));
    assert!(tasks.queues().close(queue));
}

#[test]
fn a_ready_result_of_ours_completes_at_once() {
    let tasks = Tasks::default();
    let mut block = AsyncBlock::on(0);
    let value = 0x1234_5678_u32;
    assert_eq!(
        tasks.finished(&raw mut block, 9, Ok(bytes_of(&value))),
        S_OK
    );
    assert_eq!(tasks.status(&raw mut block, false), S_OK);
    let mut out = 0_u32;
    assert_eq!(tasks.result_of(&raw mut block, 9, &raw mut out), S_OK);
    assert_eq!(out, value);
    let again = tasks.result_of(&raw mut block, 9, &raw mut out);
    assert_eq!(again, E_ILLEGAL_METHOD_CALL, "the result was taken");
    assert_eq!(tasks.len(), 0);
    let mut failed = AsyncBlock::on(0);
    assert_eq!(tasks.finished(&raw mut failed, 9, Err(E_ABORT)), S_OK);
    assert_eq!(tasks.status(&raw mut failed, true), E_ABORT);
    let mut size = 7;
    assert_eq!(Tasks::result_size(&raw mut failed, &raw mut size), E_ABORT);
    assert_eq!(size, 7, "a failed call has no size");
    assert_eq!(tasks.len(), 0);
}

unsafe extern "system" fn work(block: *mut AsyncBlock) -> HRESULT {
    // SAFETY: the test's block, whose context is the value to return.
    let context = unsafe { (*block).context };
    i32::try_from(context as usize).unwrap_or(-1)
}

#[test]
fn run_calls_its_routine_on_the_work_port_and_completes_with_its_result() {
    let tasks = Tasks::default();
    let queue = tasks.queues().create(1, 1).unwrap();
    let mut block = AsyncBlock::on(queue);
    block.context = std::ptr::without_provenance_mut(1);
    assert_eq!(tasks.run(&raw mut block, Some(work)), S_OK);
    let at = &raw mut block;
    assert!(eventually(|| tasks.status(at, false) == 1));
    assert_eq!(tasks.run(&raw mut block, None), E_INVALIDARG);
    assert!(eventually(|| tasks.scheduled() == 0));
    assert_eq!(tasks.len(), 0);
    assert!(tasks.queues().close(queue));
}

#[test]
fn canceling_ends_a_pending_call_with_abort_once() {
    let tasks = Tasks::default();
    let queue = tasks.queues().create(0, 0).unwrap();
    let heard = Heard::new(&tasks, false);
    let mut block = AsyncBlock::on(queue);
    assert_eq!(
        tasks.begin_title(&raw mut block, heard.context(), 1, Some(provider)),
        S_OK
    );
    assert!(tasks.queues().dispatch(queue, 0, 0));
    assert_eq!(tasks.status(&raw mut block, false), E_PENDING);
    tasks.cancel(&raw mut block);
    assert_eq!(tasks.status(&raw mut block, false), E_ABORT);
    assert_eq!((heard.count(OP_CANCEL), heard.count(OP_CLEANUP)), (1, 1));
    tasks.cancel(&raw mut block);
    tasks.complete(&raw mut block, S_OK, 0);
    assert_eq!(
        tasks.status(&raw mut block, false),
        E_ABORT,
        "the first completion wins"
    );
    assert_eq!(heard.count(OP_CANCEL), 1);
    assert_eq!(tasks.len(), 0);
    assert!(tasks.queues().close(queue));
}

#[test]
fn a_block_in_flight_is_refused_and_a_reused_one_refiled() {
    let tasks = Tasks::default();
    let queue = tasks.queues().create(0, 0).unwrap();
    let heard = Heard::new(&tasks, false);
    let mut block = AsyncBlock::on(queue);
    assert_eq!(
        tasks.begin_title(&raw mut block, heard.context(), 1, Some(provider)),
        S_OK
    );
    let again = tasks.begin_title(&raw mut block, heard.context(), 1, Some(provider));
    assert_eq!(again, E_INVALIDARG, "one call per block");
    tasks.cancel(&raw mut block);
    // A result left behind, its block freed and zeroed for a new call.
    let mut reused = AsyncBlock::on(0);
    assert_eq!(tasks.finished(&raw mut reused, 3, Ok(vec![1, 2])), S_OK);
    reused.internal = [0; 4];
    assert_eq!(tasks.finished(&raw mut reused, 4, Ok(vec![5])), S_OK);
    let mut out = 0_u8;
    assert_eq!(tasks.result_of(&raw mut reused, 4, &raw mut out), S_OK);
    assert_eq!(out, 5);
    assert_eq!(tasks.len(), 0);
    // Work canceled with its queue completes the call with abort.
    let mut pending = AsyncBlock::on(queue);
    assert_eq!(
        tasks.begin_title(&raw mut pending, heard.context(), 1, Some(provider)),
        S_OK
    );
    assert!(tasks.queues().close(queue));
    assert_eq!(tasks.status(&raw mut pending, false), E_ABORT);
    assert_eq!((tasks.len(), tasks.scheduled()), (0, 0));
}
