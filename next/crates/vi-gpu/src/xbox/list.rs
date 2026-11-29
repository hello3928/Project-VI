//! D3D12.X command allocators and command lists: what the title records
//! into, recorded at once into host lists.
//!
//! **The console's contract.** `CreateCommandAllocator(type, iid, out)`
//! makes the memory lists record into; `CreateCommandList(nodes, type,
//! allocator, pipeline, iid, out)` and `CreateCommandListX(desc, allocator,
//! pipeline, iid, out)` make a list, open. `Close` ends recording, `Reset`
//! (and the console's `ResetX` with flags) starts again. The title's
//! inlined code writes command packets into a list itself while its put
//! pointer (0x18) is below its limits (the four words after it), and calls
//! the list's method otherwise; it reads the type at 0x10. Grand Theft Auto
//! VI's lists have the newer layout, whose state the inlined code keeps up
//! to 0x960 (as the old runtime found it, `crates/pvi-gpu/src/list.rs`).
//!
//! **What we do.** The put pointer and every limit stay zero, so every
//! command reaches the table as a call. A list takes a recording from the
//! device's pool when it first records a command after a `Reset` (or after
//! it is made), not before: titles make many more lists than they record
//! at once. `ExecuteCommandLists` takes the recording
//! ([`take_for_submission`]); a list executed with nothing recorded is
//! skipped. A `Reset` of a list whose recording was never submitted
//! discards it. Allocators own nothing of ours: host command memory
//! belongs to the pool's lists, so `Reset` on an allocator does nothing.
//!
//! **Unknown.** A list executed twice without a `Reset` (legal in D3D12)
//! runs only the first time; the second is logged. What the console keeps
//! between 0x40 and 0x960 is not known beyond what the inlined code reads;
//! it stays zero.

use std::sync::{Mutex, MutexGuard, PoisonError};

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12DeviceChild, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList1, ID3D12GraphicsCommandList2, ID3D12GraphicsCommandList3,
    ID3D12GraphicsCommandList4, ID3D12Object, ID3D12Pageable,
};
use windows::core::{GUID, Interface};

use crate::submit::{Lists, Recording};
use crate::xbox::device::{DeviceRef, answer_device};
use crate::xbox::list_commands::{self, DrawState, Signals};
use crate::xbox::list_upload::{UploadArena, note_refused};
use crate::xbox::object::{
    self, E_INVALIDARG, E_UNEXPECTED, Hresult, Kind, Object, S_FALSE, S_OK, Table, This, guard,
};

/// Every interface an allocator answers to.
const ALLOCATOR_IIDS: [GUID; 4] = [
    ID3D12CommandAllocator::IID,
    ID3D12Pageable::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

/// The console's `ID3D12GraphicsCommandList5` and `6`, whose ids differ
/// from the PC's (Grand Theft Auto VI asks for 6).
const CONSOLE_LIST5: GUID = GUID::from_u128(0x55050859_4024_474c_98cf_645b51dc4874);
const CONSOLE_LIST6: GUID = GUID::from_u128(0xc3827890_4024_474c_98cf_645b51dc4874);

/// Every interface a list answers to.
const LIST_IIDS: [GUID; 9] = [
    ID3D12CommandList::IID,
    ID3D12GraphicsCommandList::IID,
    ID3D12GraphicsCommandList1::IID,
    ID3D12GraphicsCommandList2::IID,
    ID3D12GraphicsCommandList3::IID,
    ID3D12GraphicsCommandList4::IID,
    CONSOLE_LIST5,
    CONSOLE_LIST6,
    ID3D12DeviceChild::IID,
];

/// Words of console state from 0x18 (the put pointer) to 0x960.
const CONSOLE_WORDS: usize = (0x960 - 0x18) / 8;

/// Commands of a closed list, which D3D12 forbids, were ignored.
static CLOSED: RateLimited = RateLimited::new("a command was recorded into a closed list; ignored");

/// A list was executed while open, or twice.
static NOT_READY: RateLimited =
    RateLimited::new("a list was executed open or a second time without a Reset; skipped");

/// An allocator's body: its type at 0x10.
#[repr(C)]
pub(crate) struct AllocatorBody {
    kind: u32,
    device: DeviceRef,
}

/// What a list records into.
#[derive(Debug, Default)]
pub(crate) struct ListState {
    /// The host recording, once a command needed one.
    recording: Option<Recording>,
    /// Between a `Reset` (or creation) and `Close`.
    open: bool,
    /// What later commands use.
    draw: DrawState,
    /// The memory method 0x4a0 hands out.
    uploads: UploadArena,
}

/// A list's body: the type at 0x10, the console's state words from 0x18,
/// then ours.
#[repr(C)]
pub(crate) struct ListBody {
    kind: u32,
    reserved: u32,
    console: [u64; CONSOLE_WORDS],
    state: Mutex<ListState>,
    device: DeviceRef,
}

const _: () = assert!(core::mem::offset_of!(Object<ListBody>, body) == 0x10);
const _: () = assert!(core::mem::offset_of!(Object<ListBody>, body.console) == 0x18);
const _: () = assert!(core::mem::offset_of!(Object<ListBody>, body.state) >= 0x960);

/// The list at `this`.
fn list<'a>(this: This) -> &'a ListBody {
    // SAFETY: called from list methods and submissions, with a live list
    // the title passes.
    &unsafe { Object::<ListBody>::get(this) }.body
}

impl ListBody {
    fn state(&self) -> MutexGuard<'_, ListState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The device the list belongs to.
    pub(crate) fn device(&self) -> &DeviceRef {
        &self.device
    }
}

/// The list at `this`.
///
/// # Safety
/// `this` is a live list of ours.
pub(crate) unsafe fn body<'a>(this: This) -> &'a ListBody {
    list(this)
}

/// Runs `record` with the recording and draw state of the open list at
/// `this`, the recording taken from the pool if it has none yet; nothing
/// when the list is closed or the pool has nothing to give.
pub(crate) fn with_recording<R>(
    this: This,
    record: impl FnOnce(&mut Recording, &mut DrawState) -> R,
) -> Option<R> {
    let list = list(this);
    let mut guard = list.state();
    let state = &mut *guard;
    if !state.open {
        CLOSED.hit();
        return None;
    }
    if state.recording.is_none() {
        state.recording = list.device.gpu().recording();
        state.draw.new_recording();
    }
    let recording = state.recording.as_mut()?;
    Some(record(recording, &mut state.draw))
}

/// The pool list the open list at `this` records into, as a set
/// (`crate::submit::reclaim`), the recording taken from the pool if it has
/// none yet; none when the list is closed or the pool has nothing to give
/// (and nothing is recorded).
pub(crate) fn recording_lists(this: This) -> Lists {
    with_recording(this, |recording, _| recording.stamp().lists).unwrap_or(Lists::NONE)
}

/// The recording of the closed list at `this`, for its submission, and
/// the fence signals its queue makes after it: `None` when nothing was
/// recorded, or the list is open.
pub(crate) fn take_for_submission(this: This) -> Option<(Recording, Signals)> {
    if this.is_null() {
        return None;
    }
    let mut state = list(this).state();
    if state.open {
        if let Some(count) = NOT_READY.tick() {
            tracing::warn!(count, "{}", NOT_READY.message());
        }
        return None;
    }
    let recording = state.recording.take()?;
    state.draw.textures.restore(recording.list());
    state.draw.buffers.settle(recording.list());
    let gpu = list(this).device.gpu();
    gpu.copy_in(state.draw.touched());
    if state.draw.untouched() > 0 {
        tracing::debug!(
            untouched = state.draw.untouched(),
            "a list used more resources than are copied in"
        );
    }
    Some((recording, state.draw.take_signals()))
}

/// `ID3D12Device::CreateCommandAllocator`.
pub(crate) extern "system" fn create_allocator(
    device: This,
    kind: u32,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        if device.is_null() {
            return E_INVALIDARG;
        }
        if !object::is(iid, &ALLOCATOR_IIDS) {
            return object::answer(Kind::Allocator, iid, None, out);
        }
        if out.is_null() {
            return S_FALSE;
        }
        let body = AllocatorBody {
            kind,
            device: DeviceRef::new(device),
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(Object::hand_out(&ALLOCATOR_FUNCTIONS, body)) };
        S_OK
    })
}

/// `ID3D12Device::CreateCommandList`: open, as in D3D12.
pub(crate) extern "system" fn create_list(
    device: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    _pipeline: This,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        make_list(device, kind, allocator, iid, out)
    })
}

/// The console's list description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

/// `CreateCommandListX(desc, allocator, pipeline, iid, out)`.
pub(crate) extern "system" fn create_list_x(
    device: This,
    desc: *const ListDesc,
    allocator: This,
    _pipeline: This,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        tracing::debug!(?desc, "console command list");
        make_list(device, desc.kind, allocator, iid, out)
    })
}

/// An open list of `kind` on `device`.
fn make_list(
    device: This,
    kind: u32,
    allocator: This,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    if device.is_null() || allocator.is_null() {
        return E_INVALIDARG;
    }
    if !object::is(iid, &LIST_IIDS) {
        return object::answer(Kind::List, iid, None, out);
    }
    if out.is_null() {
        return S_FALSE;
    }
    let body = ListBody {
        kind,
        reserved: 0,
        console: [0; CONSOLE_WORDS],
        state: Mutex::new(ListState {
            recording: None,
            open: true,
            draw: DrawState::new(),
            uploads: UploadArena::default(),
        }),
        device: DeviceRef::new(device),
    };
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(Object::hand_out(&LIST_FUNCTIONS, body)) };
    S_OK
}

extern "system" fn allocator_query(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
        object::answer(Kind::Allocator, iid, found, out)
    })
}

extern "system" fn allocator_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes one of our live allocators.
        let allocator = unsafe { Object::<AllocatorBody>::get(this) };
        answer_device(&allocator.body.device, iid, out)
    })
}

/// `Reset`: host command memory is the pool's, so there is nothing to
/// free.
extern "system" fn allocator_reset(_this: This) -> Hresult {
    S_OK
}

/// The allocation callback (0x48), which only tunes console command
/// memory.
extern "system" fn allocator_callback(_this: This) -> Hresult {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let found = object::is(iid, &LIST_IIDS).then_some(this);
        object::answer(Kind::List, iid, found, out)
    })
}

extern "system" fn list_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || answer_device(&list(this).device, iid, out))
}

extern "system" fn list_type(this: This) -> u32 {
    guard(0, || list(this).kind)
}

/// `Close`: what was recorded waits for `ExecuteCommandLists`.
extern "system" fn close(this: This) -> Hresult {
    guard(E_UNEXPECTED, || {
        list(this).state().open = false;
        S_OK
    })
}

/// `Reset(allocator, pipeline)`: an unsubmitted recording is discarded.
extern "system" fn reset(this: This, allocator: This, _pipeline: This) -> Hresult {
    guard(E_UNEXPECTED, || {
        if allocator.is_null() {
            return E_INVALIDARG;
        }
        let discarded = {
            let mut state = list(this).state();
            state.open = true;
            state.draw.clear();
            state.uploads.reset();
            state.recording.take()
        };
        drop(discarded);
        S_OK
    })
}

/// The newer lists' 0x4a0 `(size, alignment) -> pointer`: upload memory
/// the list owns until it is reset (`crate::xbox::list_upload`); null when
/// none can be had.
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let address = guard(None, || {
        list(this).state().uploads.allocate(size, alignment)
    });
    if let Some(address) = address.and_then(|a| usize::try_from(a).ok()) {
        return core::ptr::with_exposed_provenance_mut(address);
    }
    note_refused(size, alignment);
    core::ptr::null_mut()
}

/// The bytes of upload memory the list at `this` holds.
#[cfg(test)]
pub(crate) fn upload_bytes(this: This) -> u64 {
    list(this).state().uploads.held_bytes()
}

/// `ResetX(allocator, pipeline, flags)`: the flags tune console command
/// memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> Hresult {
    reset(this, allocator, pipeline)
}

/// The allocator's table: `IUnknown` 0-2, `ID3D12Object` 3-6,
/// `ID3D12DeviceChild` 7, then `Reset` and the console's callback.
static ALLOCATOR_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Allocator as usize }>();
    f[0] = allocator_query as *const ();
    f[2] = object::release::<AllocatorBody> as *const ();
    f[7] = allocator_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = allocator_callback as *const (); // 0x48
    Table(f)
};

/// The list's table, newer layout (slot = offset / 8).
static LIST_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::List as usize }>();
    f[0] = list_query as *const ();
    f[2] = object::release::<ListBody> as *const ();
    f[7] = list_device as *const (); // 0x38
    f[8] = list_type as *const (); // 0x40
    f[9] = close as *const (); // 0x48
    f[10] = reset as *const (); // 0x50
    f[139] = reset_x as *const (); // 0x458
    f[148] = allocate_upload as *const (); // 0x4a0
    list_commands::fill(&mut f);
    crate::xbox::list_copies::fill(&mut f);
    crate::xbox::list_queries::fill(&mut f);
    crate::xbox::list_root::fill(&mut f);
    crate::xbox::list_output::fill(&mut f);
    crate::xbox::indirect::fill(&mut f);
    crate::xbox::list_memory::fill(&mut f);
    crate::xbox::list_hints::fill(&mut f);
    Table(f)
};

/// Records one marker-only command into the list at `this`, for tests of
/// submission.
#[cfg(test)]
pub(crate) fn record_marker(this: This) -> bool {
    use crate::breadcrumbs::{CommandKind, ShaderHashes};
    with_recording(this, |r, _| {
        r.command(CommandKind::Other, ShaderHashes::default(), |_| ());
    })
    .is_some()
}
