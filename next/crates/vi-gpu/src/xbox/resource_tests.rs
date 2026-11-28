//! Heaps and resources called through their tables as the title calls
//! them, over console memory (WARP when there is no GPU; skipped when
//! neither makes a device).

use windows::Win32::Graphics::Direct3D12::{ID3D12Heap, ID3D12Resource};

use super::*;
use crate::xbox::layout::TEXTURE_3D;
use crate::xbox::live_objects;
use crate::xbox::testing::{device, iid, method, release, serial};

type CreateHeap = extern "system" fn(This, *const HeapDesc, *const GUID, *mut This) -> Hresult;
type CreateCommitted = extern "system" fn(
    This,
    *const HeapProperties,
    u32,
    *const ResourceDesc,
    u32,
    *const c_void,
    *const GUID,
    *mut This,
) -> Hresult;
type CreatePlaced = extern "system" fn(
    This,
    This,
    u64,
    *const ResourceDesc,
    u32,
    *const c_void,
    *const GUID,
    *mut This,
) -> Hresult;
type Address = extern "system" fn(This) -> u64;
type Map = extern "system" fn(This, u32, *const c_void, *mut u64) -> Hresult;
type Desc = extern "system" fn(This, *mut ResourceDesc) -> *mut ResourceDesc;

/// A buffer description of `width` bytes.
pub(crate) fn buffer_desc(width: u64) -> ResourceDesc {
    ResourceDesc {
        dimension: BUFFER,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_count: 1,
        ..ResourceDesc::default()
    }
}

/// A committed buffer of `width` bytes on `device`.
pub(crate) fn committed_buffer(device: This, width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        ..HeapProperties::default()
    };
    let desc = buffer_desc(width);
    let mut out = core::ptr::null_mut();
    let create = method::<CreateCommitted>(device, 0xd8);
    let null = core::ptr::null();
    let made = create(
        device,
        &raw const heap,
        0,
        &raw const desc,
        0,
        null,
        &iid::<ID3D12Resource>(),
        &raw mut out,
    );
    assert_eq!(made, S_OK);
    out
}

#[test]
fn a_committed_buffer_is_console_memory_its_cpu_and_gpu_address_alike() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let buffer = committed_buffer(device, 1000);
    let address = method::<Address>(buffer, 0x58)(buffer);
    assert_ne!(address, 0);
    assert_eq!(address % KIB_64, 0);
    let mut mapped = 0;
    assert_eq!(
        method::<Map>(buffer, 0x40)(buffer, 0, core::ptr::null(), &raw mut mapped),
        S_OK
    );
    assert_eq!(mapped, address);
    let mut desc = ResourceDesc::default();
    let back = method::<Desc>(buffer, 0x50)(buffer, &raw mut desc);
    assert_eq!((back, desc), (&raw mut desc, buffer_desc(1000)));
    let first: *mut u32 = core::ptr::with_exposed_provenance_mut(usize::try_from(address).unwrap());
    // SAFETY: the buffer's first word, title memory the CPU may write.
    unsafe { first.write(0x00C0_FFEE) };
    // SAFETY: as above.
    assert_eq!(unsafe { first.read() }, 0x00C0_FFEE);
    release(buffer, 1);
    release(device, 1);
    assert_eq!(live_objects(), before);
}

/// A heap of two 64 KiB pages on `device`.
fn heap_of_two_pages(device: This) -> This {
    let desc = HeapDesc {
        size: 2 * KIB_64,
        ..HeapDesc::default()
    };
    let mut heap = core::ptr::null_mut();
    assert_eq!(
        method::<CreateHeap>(device, 0xe0)(
            device,
            &raw const desc,
            &iid::<ID3D12Heap>(),
            &raw mut heap
        ),
        S_OK
    );
    heap
}

/// Places a 64 KiB buffer at `offset` of `heap`.
fn place(device: This, heap: This, offset: u64) -> (Hresult, This) {
    let place = method::<CreatePlaced>(device, 0xe8);
    let buffer = buffer_desc(KIB_64);
    let rid = iid::<ID3D12Resource>();
    let mut out = core::ptr::null_mut();
    let hr = place(
        device,
        heap,
        offset,
        &raw const buffer,
        0,
        core::ptr::null(),
        &raw const rid,
        &raw mut out,
    );
    (hr, out)
}

#[test]
fn placed_resources_keep_their_heap_and_alias() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let heap = heap_of_two_pages(device);
    let (made_a, a) = place(device, heap, 0);
    let (made_b, b) = place(device, heap, 0);
    assert_eq!((made_a, made_b), (S_OK, S_OK));
    assert_eq!(
        place(device, heap, 2 * KIB_64).0,
        E_INVALIDARG,
        "past the heap"
    );
    let address = method::<Address>(a, 0x58);
    assert_eq!(address(a), address(b), "aliased");
    release(heap, 1);
    assert_eq!(live_objects(), before + 4, "the resources hold the heap");
    release(a, 1);
    release(b, 1);
    release(device, 1);
    assert_eq!(live_objects(), before);
}

#[test]
fn allocation_info_places_resources_one_after_another() {
    let mut info = AllocationInfo::default();
    let texture = ResourceDesc {
        dimension: TEXTURE_3D - 1,
        width: 256,
        height: 256,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        ..ResourceDesc::default()
    };
    let descs = [buffer_desc(100), texture];
    let out = allocation_info(&raw mut info, core::ptr::null_mut(), 0, 2, descs.as_ptr());
    assert_eq!(out, &raw mut info);
    let texture_bytes = layout::footprint(&texture).unwrap().size;
    assert_eq!(info.size, KIB_64 + texture_bytes);
    assert_eq!(info.alignment, KIB_64);
    let bad = [ResourceDesc::default()];
    allocation_info(&raw mut info, core::ptr::null_mut(), 0, 1, bad.as_ptr());
    assert_eq!(info.size, u64::MAX);
}

#[test]
fn a_buffers_host_home_shows_what_the_title_wrote_once_copied_in() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let buffer = committed_buffer(device, 256);
    // SAFETY: a live resource of ours.
    let body = unsafe { resource(buffer) };
    let title: *mut u8 =
        core::ptr::with_exposed_provenance_mut(usize::try_from(body.address()).unwrap());
    // SAFETY: the buffer's title memory, 64 KiB.
    unsafe { title.write_bytes(0x5A, 256) };
    let owner = DeviceRef::new(device);
    let gpu = owner.gpu();
    let host_device = owner.host().device().clone();
    let (key, address) = (body.key(), body.address());
    let host = gpu
        .resources()
        .host_buffer(key, |start, bytes| {
            let start = usize::try_from(start).unwrap();
            // SAFETY: the resource's title memory, alive while it is.
            unsafe { crate::buffer::HostBuffer::new(&host_device, start, bytes) }
        })
        .unwrap();
    // SAFETY: the title memory is alive: the test holds the resource.
    assert_eq!(unsafe { host.copy_in(0, 256) }, 256);
    assert_eq!(host.title_address(), address);
    let again = gpu
        .resources()
        .host_buffer(key, |_, _| unreachable!())
        .unwrap();
    assert!(Arc::ptr_eq(&host, &again), "made once");
    let (live, kept) = gpu.resources().counts();
    release(buffer, 1);
    let (live_after, kept_after) = gpu.resources().counts();
    assert_eq!(
        (live_after, kept_after),
        (live - 1, kept + 1),
        "kept for the GPU"
    );
    gpu.retire();
    assert_eq!(gpu.resources().counts().1, kept, "no list reads it");
    drop((host, again, owner));
    release(device, 1);
}

use std::sync::Arc;
