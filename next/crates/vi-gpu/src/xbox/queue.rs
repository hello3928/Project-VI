//! D3D12.X command queues: where title lists are submitted, and where
//! queues signal and wait for fences on the GPU.
//!
//! **The console's contract.** `CreateCommandQueue(desc, iid, out)` and
//! `CreateCommandQueueX(desc, iid, out)` (an engine and a queue on it in
//! place of PC's priority and node mask) make a queue of a type (0
//! graphics, 2 compute, 3 copy), which the title's inlined code reads at
//! 0x10. Grand Theft Auto VI's queues have the newer layout: PC's methods
//! up to 0x68, two more before `Signal`, so `Signal` is at 0x80, `Wait`
//! 0x88, the timestamp frequency 0x90, `GetDesc` 0xe0, the page mapping
//! batch 0xf8, `PresentX` 0x100, the signal with pipe syncs 0x110 and the
//! submission with a frame token 0x118 (as the old runtime found them,
//! `crates/pvi-gpu/src/queue.rs`).
//!
//! **What we do.** Each title queue is a host direct queue of its own
//! (copy and compute lists are recorded as direct lists, a superset), so
//! a title queue's GPU wait never holds another title queue's work.
//! `ExecuteCommandLists` closes nothing the title has not closed, takes
//! each list's recording and submits them, at most
//! [`MAX_LISTS_PER_SUBMIT`] per host submission, and returns at once
//! (`docs/architecture.md`, "Submission"). `Signal` and `Wait` become host
//! signals and waits of the title fence's host fence. Markers and events
//! are for profilers and do nothing.
//!
//! **Unknown.** The two methods the newer layout inserts before `Signal`
//! are not known and log. The frame token and flags of the token
//! submission, and the pipe syncs of the console signal, are not used.
//! Page mapping batches are not written yet and log. `PresentX` is
//! `crate::xbox::present`.

use std::sync::{Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandQueue, ID3D12DeviceChild, ID3D12Object, ID3D12Pageable,
};
use windows::core::{GUID, Interface};

use crate::submit::{MAX_LISTS_PER_SUBMIT, Queue, Recording};
use crate::xbox::device::{DeviceRef, answer_device};
use crate::xbox::fence;
use crate::xbox::list;
use crate::xbox::list_commands::Signals;
use crate::xbox::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, E_UNEXPECTED, Hresult, Kind, Object, S_FALSE, S_OK, Table,
    This, guard,
};
use crate::xbox::present::{self, PresentSlot};

/// Every interface a queue answers to.
const QUEUE_IIDS: [GUID; 4] = [
    ID3D12CommandQueue::IID,
    ID3D12Pageable::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

/// Ticks per second of the GPU timestamps the title is told about.
pub(crate) const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// A queue's description, as `GetDesc` returns it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct QueueDesc {
    /// The list type: 0 graphics, 2 compute, 3 copy.
    pub(crate) kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The console's queue description.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// A queue's body, after the header: the type at 0x10, as the title reads
/// it.
#[repr(C)]
pub(crate) struct QueueBody {
    kind: u32,
    desc: QueueDesc,
    host: Mutex<Queue>,
    presenter: PresentSlot,
    device: DeviceRef,
}

/// The queue at `this`.
///
/// # Safety
/// `this` is a live queue of ours.
pub(crate) unsafe fn body<'a>(this: This) -> &'a QueueBody {
    queue(this)
}

const _: () = assert!(core::mem::offset_of!(Object<QueueBody>, body) == 0x10);
const _: () = assert!(core::mem::offset_of!(QueueBody, kind) == 0);

/// The queue at `this`.
fn queue<'a>(this: This) -> &'a QueueBody {
    // SAFETY: called from the queue's own methods, with the live queue the
    // title passes.
    &unsafe { Object::<QueueBody>::get(this) }.body
}

impl QueueBody {
    /// The host queue, locked: submissions on one queue are in order.
    pub(crate) fn host(&self) -> MutexGuard<'_, Queue> {
        self.host.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The device the queue belongs to.
    pub(crate) fn device(&self) -> &DeviceRef {
        &self.device
    }

    /// Where its presenter is kept between presents.
    pub(crate) fn presenter(&self) -> &PresentSlot {
        &self.presenter
    }
}

/// `ID3D12Device::CreateCommandQueue`.
pub(crate) extern "system" fn create(
    device: This,
    desc: *const QueueDesc,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(&desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        make(device, desc, iid, out)
    })
}

/// `CreateCommandQueueX`: the engine and queue are the host's to pick.
pub(crate) extern "system" fn create_x(
    device: This,
    desc: *const QueueDescX,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(&x) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        tracing::debug!(desc = ?x, "console command queue");
        let desc = QueueDesc {
            kind: x.kind,
            priority: 0,
            flags: x.flags,
            nodes: 1,
        };
        make(device, desc, iid, out)
    })
}

/// A queue of `desc` on `device`.
fn make(device: This, desc: QueueDesc, iid: *const GUID, out: *mut This) -> Hresult {
    if device.is_null() {
        return E_INVALIDARG;
    }
    if !object::is(iid, &QUEUE_IIDS) {
        return object::answer(Kind::Queue, iid, None, out);
    }
    if out.is_null() {
        return S_FALSE;
    }
    let device = DeviceRef::new(device);
    let made = Queue::new(device.host(), device.gpu().pool());
    let host = match made {
        Ok(host) => host,
        Err(error) => {
            tracing::warn!(%error, ?desc, "no host queue");
            return E_OUTOFMEMORY;
        }
    };
    tracing::debug!(?desc, "command queue");
    let body = QueueBody {
        kind: desc.kind,
        desc,
        host: Mutex::new(host),
        presenter: PresentSlot::default(),
        device,
    };
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(Object::hand_out(&FUNCTIONS, body)) };
    S_OK
}

extern "system" fn query_interface(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let found = object::is(iid, &QUEUE_IIDS).then_some(this);
        object::answer(Kind::Queue, iid, found, out)
    })
}

extern "system" fn get_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        answer_device(&queue(this).device, iid, out)
    })
}

/// `ExecuteCommandLists(count, lists)`.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    guard((), || {
        if lists.is_null() || count == 0 {
            return;
        }
        let Ok(count) = usize::try_from(count) else {
            return;
        };
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { core::slice::from_raw_parts(lists, count) };
        submit(queue(this), lists);
    });
}

/// The submission with a frame token `(count, lists, token, flags)`.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}

/// Submits the recordings of `lists`, [`MAX_LISTS_PER_SUBMIT`] at a time,
/// each chunk followed by the fence signals its lists' bottom-of-pipe
/// writes ask for.
fn submit(queue: &QueueBody, lists: &[This]) {
    let mut host = queue.host();
    for chunk in lists.chunks(MAX_LISTS_PER_SUBMIT) {
        let mut taken: [Option<Recording>; MAX_LISTS_PER_SUBMIT] =
            [const { None }; MAX_LISTS_PER_SUBMIT];
        let mut signals: [Signals; MAX_LISTS_PER_SUBMIT] = Default::default();
        let mut n = 0;
        for &title_list in chunk {
            if let Some((recording, asked)) = list::take_for_submission(title_list) {
                taken[n] = Some(recording);
                signals[n] = asked;
                n += 1;
            }
        }
        if n == 0 {
            continue;
        }
        if let Err(error) = host.submit_all(taken.into_iter().flatten()) {
            tracing::warn!(%error, lists = n, "a submission failed; its lists were dropped");
        }
        for (mirror, value) in signals.iter().flatten().flatten() {
            if let Err(error) = host.gpu_signal(mirror.fence(), *value) {
                tracing::warn!(%error, value, "a list's fence write failed");
            }
            queue.device.gpu().fences().wake_at(mirror.fence(), *value);
        }
    }
    drop(host);
    queue.device.gpu().retire();
}

/// `Signal(fence, value)`: the fence reaches `value` once the GPU has run
/// what was submitted before.
extern "system" fn signal(this: This, title_fence: This, value: u64) -> Hresult {
    guard(E_UNEXPECTED, || {
        if title_fence.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: the title passes one of our live fences.
        let host_fence = unsafe { fence::host_fence(title_fence) };
        tracing::trace!(queue = ?this, fence = ?title_fence, value, "queue signals");
        match queue(this).host().gpu_signal(host_fence, value) {
            Ok(()) => {
                queue(this).device.gpu().fences().wake_at(host_fence, value);
                S_OK
            }
            Err(error) => {
                tracing::warn!(%error, value, "queue signal failed");
                E_INVALIDARG
            }
        }
    })
}

/// The console signal with pipe syncs `(fence, value, bottom, top)`.
extern "system" fn signal_x(
    this: This,
    title_fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> Hresult {
    signal(this, title_fence, value)
}

/// `Wait(fence, value)`: later work on the queue waits on the GPU.
extern "system" fn wait(this: This, title_fence: This, value: u64) -> Hresult {
    guard(E_UNEXPECTED, || {
        if title_fence.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: the title passes one of our live fences.
        let host_fence = unsafe { fence::host_fence(title_fence) };
        // SAFETY: reads a live host fence.
        let reached = unsafe { host_fence.GetCompletedValue() };
        tracing::trace!(queue = ?this, fence = ?title_fence, value, reached, "queue waits");
        match queue(this).host().gpu_wait(host_fence, value) {
            Ok(()) => S_OK,
            Err(error) => {
                tracing::warn!(%error, value, "queue wait failed");
                E_INVALIDARG
            }
        }
    })
}

/// `GetTimestampFrequency(out)`.
extern "system" fn timestamp_frequency(_this: This, out: *mut u64) -> Hresult {
    guard(E_UNEXPECTED, || {
        if out.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: checked non-null; the title passes room for the value.
        unsafe { out.write(TIMESTAMP_FREQUENCY) };
        S_OK
    })
}

/// `GetDesc(out)`: the description, through the pointer the title passes.
extern "system" fn get_desc(this: This, out: *mut QueueDesc) -> *mut QueueDesc {
    guard(out, || {
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for one.
            unsafe { out.write(queue(this).desc) };
        }
        out
    })
}

/// Markers and events are for profilers.
extern "system" fn marker(_this: This) {}

/// The queue's table, newer layout (slot = offset / 8).
static FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Queue as usize }>();
    f[0] = query_interface as *const ();
    f[2] = object::release::<QueueBody> as *const ();
    f[7] = get_device as *const (); // 0x38
    f[10] = execute as *const (); // 0x50
    f[11] = marker as *const (); // 0x58 set marker
    f[12] = marker as *const (); // 0x60 begin event
    f[13] = marker as *const (); // 0x68 end event
    f[16] = signal as *const (); // 0x80
    f[17] = wait as *const (); // 0x88
    f[18] = timestamp_frequency as *const (); // 0x90
    f[28] = get_desc as *const (); // 0xe0
    f[31] = crate::xbox::page_mapping::copy_page_mappings as *const (); // 0xf8
    f[32] = present::present as *const (); // 0x100
    f[34] = signal_x as *const (); // 0x110
    f[35] = execute_x as *const (); // 0x118
    Table(f)
};

#[cfg(test)]
#[path = "queue_tests.rs"]
pub(crate) mod tests;
