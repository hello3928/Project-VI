//! Asynchronous calls (`XAsync`): the blocks every `...Async` runtime call
//! takes, and the providers behind them.
//!
//! **The console's contract.** The title fills an `XAsyncBlock` (queue,
//! context, completion routine) and passes it to an async call. The call's
//! provider hears `Begin`, may schedule `DoWork` on the queue's work port,
//! and completes the call with a result and the size of its data; the
//! completion routine then runs on the completion port. The title reads
//! the status (`E_PENDING` until done) and the result, which ends the
//! call (`Cleanup`). A block holds one call at a time; its system area
//! (four words) is the runtime's. `XAsyncCancel` asks the provider to stop;
//! the call ends with `E_ABORT` unless it completed first.
//!
//! **What we do.** A call is filed by its block's address in a bounded
//! table ([`MAX_CALLS`]) until it is over and its result, if any, taken.
//! The status and the result size live in the block's system area (words
//! 1 and 2), so the title can read them after our record is gone. A call
//! is a title provider, `XAsyncRun`'s work routine, or a result of ours
//! that is ready at once ([`AsyncCalls::finished`]), which is how the
//! runtime areas answer their async calls offline. The first completion
//! wins; later ones are ignored.
//!
//! A block whose call is over, with a result never taken, is refiled when
//! the title begins a new call on it with a zeroed system area (a block
//! freed and reused); at the ceiling, such calls are evicted first.
//!
//! **What is unknown.** What the console does with a result never taken;
//! here it stays until the block is reused or evicted. Waits the title
//! asks to be infinite end when the runtime shuts down.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use vi_core::RateLimited;

use crate::com::{
    E_ABORT, E_ILLEGAL_METHOD_CALL, E_INVALIDARG, E_NOT_SUFFICIENT_BUFFER, E_OUTOFMEMORY,
    E_PENDING, HRESULT, S_OK, write_out,
};

use super::queue::{PortKind, Queues, Task};

/// Most calls filed at once.
pub(crate) const MAX_CALLS: usize = 8192;
/// The slice a status wait is taken in.
const WAIT_SLICE: Duration = Duration::from_millis(100);

/// A provider's operations (`XAsyncOp`).
const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

/// The completion routine of a block.
pub(crate) type CompletionRoutine = unsafe extern "system" fn(*mut AsyncBlock);
/// A title provider.
pub(crate) type Provider = unsafe extern "system" fn(u32, *const ProviderData) -> HRESULT;
/// `XAsyncRun`'s work routine.
pub(crate) type Work = unsafe extern "system" fn(*mut AsyncBlock) -> HRESULT;

/// The calls filed past the ceiling, refused.
static FULL: RateLimited = RateLimited::new("the GDK async call table is full; a call is refused");

/// An async block as the title lays it out.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct AsyncBlock {
    /// The queue (null: the process queue).
    pub queue: usize,
    /// The title's context.
    pub context: *mut c_void,
    /// The completion routine.
    pub callback: Option<CompletionRoutine>,
    /// The runtime's: \[unused, status, result size, unused\].
    pub internal: [usize; 4],
}

impl AsyncBlock {
    /// A block as a title makes one: on `queue`, without a routine.
    #[cfg(test)]
    pub(crate) const fn on(queue: usize) -> Self {
        Self {
            queue,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }
}

/// What a provider is given (`XAsyncProviderData`).
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ProviderData {
    /// The call's block.
    pub block: *mut AsyncBlock,
    /// The size of `buffer`.
    pub buffer_size: usize,
    /// Where `GetResult` writes.
    pub buffer: *mut c_void,
    /// The provider's context.
    pub context: *mut c_void,
}

/// A block address, which the title promises stays valid for the call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BlockRef(usize);

impl BlockRef {
    fn ptr(self) -> *mut AsyncBlock {
        self.0 as *mut AsyncBlock
    }

    /// Word `index` of the system area.
    fn word(self, index: usize) -> &'static AtomicUsize {
        debug_assert!(index < 4);
        // SAFETY: a block in a call is valid (the title's promise); only the
        // address of its field is taken.
        let base = unsafe { std::ptr::addr_of_mut!((*self.ptr()).internal) };
        // SAFETY: an aligned word of the block's system area, which is the
        // runtime's to use as it likes; the block outlives every use of
        // the reference (the title's promise for the call).
        let word = base.cast::<usize>().wrapping_add(index);
        // SAFETY: as above: `word` is inside the system area.
        unsafe { AtomicUsize::from_ptr(word) }
    }

    fn status(self) -> HRESULT {
        let bits = self.word(1).load(Ordering::Acquire);
        i32::from_ne_bytes(u32::try_from(bits & 0xFFFF_FFFF).unwrap_or(0).to_ne_bytes())
    }

    fn set_status(self, status: HRESULT) {
        self.word(1).store(
            usize::from_ne_bytes(i64::from(status).to_ne_bytes()) & 0xFFFF_FFFF,
            Ordering::Release,
        );
    }

    fn size(self) -> usize {
        self.word(2).load(Ordering::Acquire)
    }

    fn set_size(self, size: usize) {
        self.word(2).store(size, Ordering::Release);
    }

    /// Whether the system area reads zero, as in a block not used yet.
    fn is_zeroed(self) -> bool {
        (0..4).all(|index| self.word(index).load(Ordering::Acquire) == 0)
    }

    /// The block's queue and completion routine.
    fn queue_and_routine(self) -> (usize, Option<CompletionRoutine>) {
        // SAFETY: a block in a call is valid; the title does not change
        // these fields during the call.
        let block = unsafe { &*self.ptr() };
        (block.queue, block.callback)
    }
}

/// Who answers a call's operations.
#[derive(Debug)]
enum Answer {
    /// The title's provider and its context.
    Title { provider: Provider, context: usize },
    /// `XAsyncRun`: the work routine, run as `DoWork`.
    Run(Work),
    /// A result of ours, ready at once: the data, or the failure.
    Ready(Result<Vec<u8>, HRESULT>),
}

/// One call, from `Begin` until it is over and its result taken.
#[derive(Debug)]
struct Call {
    answer: Answer,
    identity: usize,
    /// Set by the first completion.
    claimed: AtomicBool,
    /// Whether the status is published.
    done: Mutex<bool>,
    finished: Condvar,
}

impl Call {
    /// Runs operation `op` of the call's provider.
    fn op(&self, op: u32, block: BlockRef, size: usize, buffer: *mut c_void) -> HRESULT {
        match &self.answer {
            Answer::Title { provider, context } => {
                let data = ProviderData {
                    block: block.ptr(),
                    buffer_size: size,
                    buffer,
                    context: *context as *mut c_void,
                };
                // SAFETY: the title's provider, called as the runtime calls it.
                unsafe { provider(op, &raw const data) }
            }
            Answer::Run(work) => match op {
                // SAFETY: the title's routine with its block.
                OP_DO_WORK => unsafe { work(block.ptr()) },
                _ => S_OK,
            },
            Answer::Ready(result) => {
                if let (OP_GET_RESULT, Ok(bytes)) = (op, result)
                    && !buffer.is_null()
                {
                    let len = bytes.len().min(size);
                    // SAFETY: the title's buffer of `size` bytes (checked by
                    // `get_result` against the result size).
                    unsafe {
                        buffer
                            .cast::<u8>()
                            .copy_from_nonoverlapping(bytes.as_ptr(), len);
                    };
                }
                S_OK
            }
        }
    }

    fn is_done(&self) -> bool {
        *self.done.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The task runtime: the queues and the async calls in flight on them.
///
/// The queues come first, so they drop first: callbacks they still hold
/// run canceled while the calls they belong to are still filed.
#[derive(Debug, Default)]
pub(crate) struct Tasks {
    queues: Queues,
    calls: Mutex<HashMap<BlockRef, Arc<Call>>>,
    /// Work scheduled and not yet run, for the counts.
    scheduled: AtomicUsize,
}

/// What a scheduled `DoWork` carries.
struct Scheduled {
    tasks: *const Tasks,
    call: Arc<Call>,
    block: BlockRef,
}

impl Tasks {
    /// The queues.
    pub(crate) const fn queues(&self) -> &Queues {
        &self.queues
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<BlockRef, Arc<Call>>> {
        self.calls.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Calls filed now.
    pub(crate) fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether a call is filed for `block`.
    #[cfg(test)]
    pub(crate) fn is_filed(&self, block: *mut AsyncBlock) -> bool {
        self.call(BlockRef(block as usize)).is_some()
    }

    /// `DoWork`s scheduled and not yet run.
    pub(crate) fn scheduled(&self) -> usize {
        self.scheduled.load(Ordering::Relaxed)
    }

    fn call(&self, block: BlockRef) -> Option<Arc<Call>> {
        self.lock().get(&block).cloned()
    }

    fn is_current(&self, call: &Arc<Call>, block: BlockRef) -> bool {
        self.lock()
            .get(&block)
            .is_some_and(|current| Arc::ptr_eq(current, call))
    }

    /// Ends the call filed for `block`: its provider hears `Cleanup`.
    fn release(&self, block: BlockRef) {
        let removed = self.lock().remove(&block);
        if let Some(call) = removed {
            call.op(OP_CLEANUP, block, 0, std::ptr::null_mut());
        }
    }

    /// Files `call` for `block`: refiles a block reused after its call
    /// ended, evicts an ended call at the ceiling.
    fn file(&self, block: BlockRef, call: Arc<Call>) -> HRESULT {
        if let Some(left) = self.call(block) {
            if !(left.is_done() && block.is_zeroed()) {
                return E_INVALIDARG;
            }
            self.release(block);
        }
        let evict = {
            let mut calls = self.lock();
            let evict = if calls.len() >= MAX_CALLS {
                let ended = calls.iter().find(|(_, c)| c.is_done()).map(|(b, _)| *b);
                if ended.is_none() {
                    drop(calls);
                    FULL.hit();
                    return E_OUTOFMEMORY;
                }
                ended
            } else {
                None
            };
            calls.insert(block, call);
            evict
        };
        if let Some(evicted) = evict {
            self.release(evicted);
        }
        S_OK
    }

    /// `XAsyncBegin`, for a call answered by `answer`.
    fn begin(&self, block: *mut AsyncBlock, identity: usize, answer: Answer) -> HRESULT {
        if block.is_null() {
            return E_INVALIDARG;
        }
        let block = BlockRef(block as usize);
        let call = Arc::new(Call {
            answer,
            identity,
            claimed: AtomicBool::new(false),
            done: Mutex::new(false),
            finished: Condvar::new(),
        });
        // Filing looks at the system area as the title left it.
        let filed = self.file(block, call);
        if filed < 0 {
            return filed;
        }
        // Published before the provider hears `Begin`.
        block.set_status(E_PENDING);
        block.set_size(0);
        S_OK
    }

    /// Runs `Begin` of the call just filed for `block`, as the provider
    /// would be asked.
    fn start(&self, block: *mut AsyncBlock) {
        let block = BlockRef(block as usize);
        let Some(call) = self.call(block) else {
            return;
        };
        let hr = match &call.answer {
            Answer::Title { .. } => call.op(OP_BEGIN, block, 0, std::ptr::null_mut()),
            Answer::Run(_) => self.schedule(block.ptr(), 0),
            Answer::Ready(Ok(bytes)) => {
                self.complete_call(Some(&self.queues), &call, block, S_OK, bytes.len());
                S_OK
            }
            Answer::Ready(Err(hr)) => *hr,
        };
        // A failed begin fails the call; the completion routine still runs.
        if hr < 0 {
            self.complete_call(Some(&self.queues), &call, block, hr, 0);
        }
    }

    /// `XAsyncBegin(block, context, identity, name, provider)`.
    pub(crate) fn begin_title(
        &self,
        block: *mut AsyncBlock,
        context: *mut c_void,
        identity: usize,
        provider: Option<Provider>,
    ) -> HRESULT {
        let Some(provider) = provider else {
            return E_INVALIDARG;
        };
        let answer = Answer::Title {
            provider,
            context: context as usize,
        };
        let hr = self.begin(block, identity, answer);
        if hr >= 0 {
            self.start(block);
        }
        hr
    }

    /// `XAsyncRun(block, work)`.
    pub(crate) fn run(&self, block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
        let Some(work) = work else {
            return E_INVALIDARG;
        };
        let hr = self.begin(block, work as usize, Answer::Run(work));
        if hr >= 0 {
            self.start(block);
        }
        hr
    }

    /// A call of ours on `block` for `identity` that is already over: it
    /// completes with `result` through the block's completion port, and
    /// `XAsyncGetResult` hands out the data.
    pub(crate) fn finished(
        &self,
        block: *mut AsyncBlock,
        identity: usize,
        result: Result<Vec<u8>, HRESULT>,
    ) -> HRESULT {
        let hr = self.begin(block, identity, Answer::Ready(result));
        if hr >= 0 {
            self.start(block);
        }
        hr
    }

    /// `XAsyncSchedule(block, delay)`: `DoWork` on the block's work port.
    pub(crate) fn schedule(&self, block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
        if block.is_null() {
            return E_INVALIDARG;
        }
        let block = BlockRef(block as usize);
        let Some(call) = self.call(block) else {
            return E_INVALIDARG;
        };
        let queues = &self.queues;
        let queue = match queues.get(block.queue_and_routine().0) {
            Ok(queue) => queue,
            Err(hr) => return hr,
        };
        let scheduled = Box::into_raw(Box::new(Scheduled {
            tasks: std::ptr::from_ref(self),
            call,
            block,
        }));
        let task = Task::new(queue.id(), scheduled.cast(), do_work);
        self.scheduled.fetch_add(1, Ordering::Relaxed);
        let hr = queues.submit_task(&queue, PortKind::Work, delay_ms, task);
        if hr < 0 {
            self.scheduled.fetch_sub(1, Ordering::Relaxed);
            // SAFETY: refused, so the task never runs and the box is ours.
            drop(unsafe { Box::from_raw(scheduled) });
        }
        hr
    }

    /// `XAsyncComplete(block, result, size)`.
    pub(crate) fn complete(&self, block: *mut AsyncBlock, result: HRESULT, size: usize) {
        if block.is_null() {
            return;
        }
        let block = BlockRef(block as usize);
        if let Some(call) = self.call(block) {
            self.complete_call(Some(&self.queues), &call, block, result, size);
        }
    }

    /// Completes `call`, which is or was in flight on `block`: the first
    /// completion publishes the status, wakes waiters and queues the
    /// completion routine on `queues`, or runs it now without them.
    fn complete_call(
        &self,
        queues: Option<&Queues>,
        call: &Call,
        block: BlockRef,
        result: HRESULT,
        size: usize,
    ) {
        if result == E_PENDING || call.claimed.swap(true, Ordering::AcqRel) {
            return;
        }
        // Read before publishing: once the status is set the title may
        // free the block.
        let (queue, routine) = block.queue_and_routine();
        if result < 0 || size == 0 {
            self.release(block);
        }
        block.set_size(size);
        block.set_status(result);
        *call.done.lock().unwrap_or_else(PoisonError::into_inner) = true;
        call.finished.notify_all();
        if routine.is_none() {
            return;
        }
        let submitted = queues.and_then(|queues| {
            let queue = queues.get(queue).ok()?;
            let task = Task::new(queue.id(), block.ptr().cast(), run_completion);
            Some(queues.submit_task(&queue, PortKind::Completion, 0, task))
        });
        if submitted != Some(S_OK) {
            // SAFETY: our own completion trampoline with its block.
            unsafe { run_completion(block.ptr().cast(), true) };
        }
    }

    /// `XAsyncGetStatus(block, wait)`.
    pub(crate) fn status(&self, block: *mut AsyncBlock, wait: bool) -> HRESULT {
        if block.is_null() {
            return E_INVALIDARG;
        }
        let block = BlockRef(block as usize);
        if wait && let Some(call) = self.call(block) {
            let rt = crate::runtime::runtime();
            let mut done = call.done.lock().unwrap_or_else(PoisonError::into_inner);
            while !*done && !rt.is_shutting_down() {
                done = call
                    .finished
                    .wait_timeout(done, WAIT_SLICE)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
            let finished = *done;
            drop(done);
            drop(call);
            if !finished {
                crate::threads::end_if_shutting_down(rt);
            }
        }
        block.status()
    }

    /// `XAsyncGetResultSize(block, out)`.
    pub(crate) fn result_size(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
        if block.is_null() || out.is_null() {
            return E_INVALIDARG;
        }
        let block = BlockRef(block as usize);
        let hr = block.status();
        if hr >= 0 {
            // SAFETY: checked non-null; the title passes room for a size.
            unsafe { write_out(out, block.size()) };
        }
        hr
    }

    /// `XAsyncCancel(block)`.
    pub(crate) fn cancel(&self, block: *mut AsyncBlock) {
        if block.is_null() {
            return;
        }
        let block = BlockRef(block as usize);
        let Some(call) = self.call(block) else {
            return;
        };
        if call.claimed.load(Ordering::Acquire) {
            return;
        }
        call.op(OP_CANCEL, block, 0, std::ptr::null_mut());
        self.complete_call(Some(&self.queues), &call, block, E_ABORT, 0);
    }

    /// `XAsyncGetResult(block, identity, size, buffer, used)`.
    pub(crate) fn result(
        &self,
        block: *mut AsyncBlock,
        identity: usize,
        size: usize,
        buffer: *mut c_void,
        used: *mut usize,
    ) -> HRESULT {
        if block.is_null() {
            return E_INVALIDARG;
        }
        let block = BlockRef(block as usize);
        let (hr, needed) = (block.status(), block.size());
        if hr < 0 || needed == 0 {
            if hr >= 0 {
                // SAFETY: null or room for a size, as the title passes.
                unsafe { write_out(used, 0) };
            }
            return hr;
        }
        let Some(call) = self.call(block) else {
            return E_ILLEGAL_METHOD_CALL;
        };
        if call.identity != identity {
            return E_INVALIDARG;
        }
        if size < needed || buffer.is_null() {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        let hr = call.op(OP_GET_RESULT, block, size, buffer);
        // SAFETY: null or room for a size.
        unsafe { write_out(used, needed) };
        self.release(block);
        hr
    }

    /// A result of `T` for an identity of ours, as the areas read theirs.
    pub(crate) fn result_of<T>(
        &self,
        block: *mut AsyncBlock,
        identity: usize,
        out: *mut T,
    ) -> HRESULT {
        self.result(
            block,
            identity,
            size_of::<T>(),
            out.cast(),
            std::ptr::null_mut(),
        )
    }
}

/// The bytes of a plain value, for a ready result.
pub(crate) fn bytes_of<T: Copy>(value: &T) -> Vec<u8> {
    // SAFETY: a `Copy` value read as its bytes; the result types are
    // `#[repr(C)]` without padding or integers.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(value).cast::<u8>(), size_of::<T>()) }
        .to_vec()
}

/// A scheduled `DoWork`.
///
/// # Safety
///
/// `context` is a boxed [`Scheduled`] this task owns.
unsafe extern "system" fn do_work(context: *mut c_void, canceled: bool) {
    // SAFETY: the caller's promise; a task runs once.
    let scheduled = unsafe { Box::from_raw(context.cast::<Scheduled>()) };
    let Scheduled { tasks, call, block } = *scheduled;
    // SAFETY: the task runtime outlives the tasks on its queues: they run
    // or are canceled before its calls drop (`Tasks`' field order).
    let tasks = unsafe { &*tasks };
    tasks.scheduled.fetch_sub(1, Ordering::Relaxed);
    crate::boundary::guard("XAsync DoWork", (), || {
        if !tasks.is_current(&call, block) {
            return;
        }
        if canceled {
            // The queues may be going: the completion routine runs here.
            tasks.complete_call(None, &call, block, E_ABORT, 0);
            return;
        }
        let hr = call.op(OP_DO_WORK, block, 0, std::ptr::null_mut());
        tasks.complete_call(Some(&tasks.queues), &call, block, hr, 0);
    });
}

/// Runs a block's completion routine.
///
/// # Safety
///
/// `block` is a block whose call has completed.
unsafe extern "system" fn run_completion(block: *mut c_void, _canceled: bool) {
    let block = block.cast::<AsyncBlock>();
    // SAFETY: the caller's promise; the routine was read before the status
    // was published and the title keeps the block until it has run.
    if let Some(routine) = unsafe { (*block).callback } {
        // SAFETY: the title's routine with its block.
        unsafe { routine(block) };
    }
}

#[cfg(test)]
#[path = "async_tests.rs"]
mod tests;
