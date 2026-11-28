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
pub(crate) fn heap_of_two_pages(device: This) -> This {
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
pub(crate) fn place(device: This, heap: This, offset: u64) -> (Hresult, This) {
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
fn allocation_info2_also_says_where_each_resource_goes() {
    let mut info = AllocationInfo::default();
    let first = ResourceDesc1 {
        desc: buffer_desc(100),
        ..ResourceDesc1::default()
    };
    let second = ResourceDesc1 {
        desc: buffer_desc(3 * KIB_64),
        ..ResourceDesc1::default()
    };
    let unset = AllocationInfo1 {
        offset: 1,
        alignment: 1,
        size: 1,
    };
    let mut each = [unset; 2];
    let descs = [first, second];
    let out = allocation_info2(
        &raw mut info,
        core::ptr::null_mut(),
        0,
        2,
        descs.as_ptr(),
        each.as_mut_ptr(),
    );
    assert_eq!(out, &raw mut info);
    assert_eq!((info.size, info.alignment), (4 * KIB_64, KIB_64));
    assert_eq!((each[0].offset, each[0].size), (0, KIB_64));
    assert_eq!((each[1].offset, each[1].size), (KIB_64, 3 * KIB_64));
    let bad = [ResourceDesc1::default(), first];
    allocation_info2(
        &raw mut info,
        core::ptr::null_mut(),
        0,
        2,
        bad.as_ptr(),
        each.as_mut_ptr(),
    );
    assert_eq!(info.size, u64::MAX);
    assert_eq!(each[1].offset, u64::MAX, "nothing after one with no size");
}

/// Waits, at most ten seconds, for the title fence `fence` to reach
/// `value`.
pub(crate) fn wait_fence(fence: This, value: u64) {
    type Value = extern "system" fn(This) -> u64;
    let completed = method::<Value>(fence, 0x40);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while completed(fence) < value {
        assert!(std::time::Instant::now() < deadline, "the GPU got there");
        std::thread::yield_now();
    }
}

/// The `len` bytes of title memory at `address`.
pub(crate) fn title_bytes<'a>(address: u64, len: usize) -> &'a mut [u8] {
    let at: *mut u8 = core::ptr::with_exposed_provenance_mut(usize::try_from(address).unwrap());
    // SAFETY: tests pass the memory of a resource they hold.
    unsafe { core::slice::from_raw_parts_mut(at, len) }
}

#[test]
fn a_buffer_lives_in_the_titles_memory_and_a_gpu_copy_reaches_the_cpu() {
    type Copy = extern "system" fn(This, This, u64, This, u64, u64);
    type Execute = extern "system" fn(This, u32, *const This);
    type Signal = extern "system" fn(This, This, u64) -> Hresult;
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let owner = DeviceRef::new(device);
    let gpu = owner.gpu();
    let before = gpu.sections().counts();
    let (src, dst) = (committed_buffer(device, 256), committed_buffer(device, 256));
    // SAFETY: a live resource of ours.
    let s = unsafe { resource(src) };
    // SAFETY: as above.
    let d = unsafe { resource(dst) };
    title_bytes(s.address(), 256).fill(0x5A);
    title_bytes(d.address(), 256).fill(0);
    let home = gpu.buffer(s.key()).unwrap();
    assert!(home.is_zero_copy(), "{home:?}");
    assert_eq!(home.bytes(), KIB_64);
    assert!(gpu.sections().counts().users >= before.users + 2);
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    method::<Copy>(list, 0x78)(list, dst, 16, src, 0, 128);
    assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
    wait_fence(fence, 1);
    let copied = title_bytes(d.address(), 256);
    assert!(copied[..16].iter().all(|&b| b == 0), "before the copy");
    assert!(copied[16..144].iter().all(|&b| b == 0x5A), "no copy back");
    assert!(copied[144..].iter().all(|&b| b == 0), "after the copy");
    drop(home);
    for object in [list, allocator, queue, fence, src, dst] {
        release(object, 1);
    }
    gpu.retire();
    assert_eq!(gpu.sections().counts(), before, "the heaps are let go");
    drop(owner);
    release(device, 1);
}

use crate::xbox::testing::Status;
