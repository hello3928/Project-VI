//! Queues, allocators, lists and fence events called through their
//! tables as the title calls them, on the real GPU (WARP when there is
//! none; skipped when neither makes a device).

use core::ffi::c_void;

use vi_hle::registry::{Symbol, TABLE};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
};

use super::*;
use crate::xbox::live_objects;
use crate::xbox::testing::{Status, device, iid, method, release, serial};

type CreateQueue = extern "system" fn(This, *const QueueDesc, *const GUID, *mut This) -> Hresult;
type CreateAllocator = extern "system" fn(This, u32, *const GUID, *mut This) -> Hresult;
type CreateList = extern "system" fn(This, u32, u32, This, This, *const GUID, *mut This) -> Hresult;
type CreateFence = extern "system" fn(This, u64, u32, *const GUID, *mut This) -> Hresult;
type Execute = extern "system" fn(This, u32, *const This);
type FenceCall = extern "system" fn(This, This, u64) -> Hresult;
type SetEventOn = extern "system" fn(This, u64, usize) -> Hresult;
type Reset = extern "system" fn(This, This, This) -> Hresult;
type Value = extern "system" fn(This) -> u64;

/// `vi-hle`'s `name`, as `F`.
fn hle<F: Copy>(name: &str) -> F {
    let address = TABLE
        .lookup("kernel32.dll", Symbol::Name(name))
        .and_then(vi_hle::Export::address)
        .unwrap();
    assert_eq!(size_of::<F>(), size_of::<usize>());
    // SAFETY: the export has signature `F`, as the caller names it.
    unsafe { core::mem::transmute_copy(&address) }
}

/// A title event, made through `vi-hle` as the title makes one.
fn title_event() -> usize {
    type Create = unsafe extern "system" fn(*const c_void, i32, i32, *const u16) -> *mut c_void;
    let create = hle::<Create>("CreateEventW");
    // SAFETY: an unnamed auto-reset event with default security.
    let handle = unsafe { create(core::ptr::null(), 0, 0, core::ptr::null()) };
    assert!(!handle.is_null());
    handle.expose_provenance()
}

/// Waits up to `ms` for title event `event`: true when it was set.
fn wait_title_event(event: usize, ms: u32) -> bool {
    type Wait = unsafe extern "system" fn(*mut c_void, u32) -> u32;
    let wait = hle::<Wait>("WaitForSingleObject");
    // SAFETY: a title event this test made.
    unsafe { wait(core::ptr::with_exposed_provenance_mut(event), ms) == 0 }
}

fn close_title_event(event: usize) {
    type Close = unsafe extern "system" fn(*mut c_void) -> i32;
    let close = hle::<Close>("CloseHandle");
    // SAFETY: a title event this test made and closes once.
    let closed = unsafe { close(core::ptr::with_exposed_provenance_mut(event)) };
    assert_ne!(closed, 0);
}

/// The host state of the device the live list `list` belongs to.
fn gpu_of<'a>(list: This) -> &'a crate::xbox::gpu::Gpu {
    // SAFETY: the list body, alive while the test holds the list.
    let body = unsafe { Object::<list::ListBody>::get(list) };
    body.body.device().gpu()
}

/// A queue, an allocator, a list of type 0 and a fence on `device`.
pub(crate) fn objects(device: This) -> (This, This, This, This) {
    let desc = QueueDesc::default();
    let mut queue = core::ptr::null_mut();
    let create = method::<CreateQueue>(device, 0x40);
    assert_eq!(
        create(
            device,
            &raw const desc,
            &iid::<ID3D12CommandQueue>(),
            &raw mut queue
        ),
        S_OK
    );
    let mut allocator = core::ptr::null_mut();
    let create = method::<CreateAllocator>(device, 0x48);
    let allocator_iid = iid::<ID3D12CommandAllocator>();
    assert_eq!(
        create(device, 0, &raw const allocator_iid, &raw mut allocator),
        S_OK
    );
    let mut list = core::ptr::null_mut();
    let create = method::<CreateList>(device, 0x60);
    let list_iid = GUID::from_u128(0xc3827890_4024_474c_98cf_645b51dc4874);
    let made = create(
        device,
        0,
        0,
        allocator,
        core::ptr::null_mut(),
        &raw const list_iid,
        &raw mut list,
    );
    assert_eq!(made, S_OK);
    let mut fence = core::ptr::null_mut();
    let create = method::<CreateFence>(device, 0x120);
    assert_eq!(
        create(device, 0, 0, &iid::<ID3D12Fence>(), &raw mut fence),
        S_OK
    );
    (queue, allocator, list, fence)
}

#[test]
fn a_recorded_list_runs_and_the_queues_signal_sets_the_title_event() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let (queue, allocator, list, fence) = objects(device);
    let kind = queue.cast::<u32>().wrapping_add(4);
    // SAFETY: the type the title reads at 0x10 of a live queue.
    assert_eq!(unsafe { kind.read() }, 0);
    assert!(
        list::record_marker(list),
        "a recording is taken on first use"
    );
    let (close, execute, signal, on_completion, value) = (
        method::<Status>(list, 0x48),
        method::<Execute>(queue, 0x50),
        method::<FenceCall>(queue, 0x80),
        method::<SetEventOn>(fence, 0x48),
        method::<Value>(fence, 0x40),
    );
    assert_eq!(close(list), S_OK);
    let event = title_event();
    assert_eq!(on_completion(fence, 1, event), S_OK);
    execute(queue, 1, &raw const list);
    assert_eq!(signal(queue, fence, 1), S_OK);
    assert!(
        wait_title_event(event, 10_000),
        "the fence event thread set it"
    );
    assert_eq!(gpu_of(list).fences().waiting(), 0);
    assert_eq!(value(fence), 1);
    // A reached value sets the event at once.
    assert_eq!(on_completion(fence, 1, event), S_OK);
    assert!(wait_title_event(event, 0));
    close_title_event(event);
    // A null event blocks until the value is reached: it is.
    assert_eq!(on_completion(fence, 1, 0), S_OK);
    release(list, 1);
    release(allocator, 1);
    release(fence, 1);
    release(queue, 1);
    release(device, 1);
    assert_eq!(live_objects(), before, "everything destroyed");
}

#[test]
fn a_reset_discards_an_unsubmitted_recording_and_an_open_list_does_not_run() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let (queue, allocator, list, fence) = objects(device);
    let (reset, execute, close) = (
        method::<Reset>(list, 0x50),
        method::<Execute>(queue, 0x50),
        method::<Status>(list, 0x48),
    );
    assert!(list::record_marker(list));
    let gpu = || gpu_of(list);
    assert_eq!(gpu().pool().counts().recording, 1);
    assert_eq!(reset(list, allocator, core::ptr::null_mut()), S_OK);
    assert_eq!(gpu().pool().counts().recording, 0, "discarded");
    assert!(list::record_marker(list));
    execute(queue, 1, &raw const list);
    assert_eq!(gpu().pool().counts().recording, 1, "open: not submitted");
    assert_eq!(close(list), S_OK);
    assert!(!list::record_marker(list), "closed: nothing is recorded");
    execute(queue, 1, &raw const list);
    execute(queue, 1, &raw const list);
    assert_eq!(gpu().pool().counts().recording, 0, "submitted once");
    release(list, 1);
    release(allocator, 1);
    release(fence, 1);
    release(queue, 1);
    release(device, 1);
    assert_eq!(live_objects(), before);
}

#[test]
fn children_answer_for_their_device() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let (queue, allocator, list, fence) = objects(device);
    for child in [queue, allocator, list, fence] {
        let mut parent = core::ptr::null_mut();
        let get = method::<crate::xbox::testing::Query>(child, 0x38);
        assert_eq!(get(child, &iid::<ID3D12Device>(), &raw mut parent), S_OK);
        assert_eq!(parent, device);
        release(device, 1);
    }
    for child in [list, allocator, fence, queue] {
        release(child, 1);
    }
    release(device, 1);
}
