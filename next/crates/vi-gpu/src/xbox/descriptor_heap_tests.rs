//! Descriptor heaps and descriptor creation called through the device's
//! table as the title calls them (WARP when there is no GPU; skipped when
//! neither makes a device).

use super::*;
use crate::descriptor::{ConsoleView, decode_sampler, decode_view};
use crate::xbox::live_objects;
use crate::xbox::resource::tests::committed_buffer;
use crate::xbox::testing::{device, iid, method, release, serial};

type Create = extern "system" fn(This, *const HeapDesc, *const GUID, *mut This) -> Hresult;
type Start = extern "system" fn(This) -> u64;
type Increment = extern "system" fn(This, u32) -> u32;
type Srv = extern "system" fn(This, This, *const SrvDesc, u64);
type Sampler = extern "system" fn(This, *const SamplerDesc, u64);
type CopySimple = extern "system" fn(This, u32, u64, u64, u32);
type Address = extern "system" fn(This) -> u64;

/// A heap of `count` descriptors of `kind`, shader-visible when `visible`.
fn heap(device: This, kind: u32, count: u32, visible: bool) -> This {
    let desc = HeapDesc {
        kind,
        count,
        flags: u32::from(visible),
        nodes: 0,
    };
    // The description followed by no placement.
    let with_room = [desc, HeapDesc::default(), HeapDesc::default()];
    let mut out = core::ptr::null_mut();
    let made = method::<Create>(device, 0x70)(
        device,
        with_room.as_ptr(),
        &iid::<ID3D12DescriptorHeap>(),
        &raw mut out,
    );
    assert_eq!(made, S_OK);
    out
}

/// The view words at `handle`.
fn words_at(handle: u64) -> [u32; 8] {
    let at: *const [u32; 8] = core::ptr::with_exposed_provenance(usize::try_from(handle).unwrap());
    // SAFETY: a view slot of a live heap of the test's.
    unsafe { at.read_unaligned() }
}

#[test]
fn views_are_written_as_console_words_and_copied_as_bytes() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    assert_eq!(method::<Increment>(device, 0x78)(device, 0), 32);
    assert_eq!(method::<Increment>(device, 0x78)(device, 1), 16);
    let views = heap(device, 0, 4, true);
    let start = method::<Start>(views, 0x48)(views);
    assert_eq!(
        start,
        method::<Start>(views, 0x50)(views),
        "CPU and GPU alike"
    );
    assert_eq!(words_at(start), [0; 8], "zeroed memory");
    let buffer = committed_buffer(device, 4096);
    let address = method::<Address>(buffer, 0x58)(buffer);
    let structured: SrvDesc = [0, 1, 0x1688, 0, 2, 0, 8, 16, 0, 0];
    method::<Srv>(device, 0x90)(device, buffer, &raw const structured, start + 32);
    let ConsoleView::Buffer(view) = decode_view(&words_at(start + 32)).unwrap() else {
        panic!("a buffer view");
    };
    assert_eq!(
        (view.base, view.stride, view.records),
        (address + 32, 16, 8)
    );
    method::<CopySimple>(device, 0xc0)(device, 2, start + 64, start, 0);
    assert_eq!(words_at(start + 96), words_at(start + 32), "copied");
    // SAFETY: the heap body, alive while the test holds the heap.
    let body = unsafe { &Object::<DescriptorHeapBody>::get(views).body };
    assert_eq!(body.index(start + 96), Some(3));
    assert_eq!(body.index(start + 128), None);
    let gpu = body.device.gpu();
    assert_eq!(crate::xbox::diagnostics().unwrap().views.title_heaps, 1);
    let words = words_at(start + 32);
    let mut maker = crate::xbox::view_maker::TitleViews::new(gpu, crate::descriptor::Access::Read);
    let cache_heap = body.cached.map(|(_, h)| h).unwrap();
    let slot = gpu
        .cache(CacheKind::Views)
        .reference_view(cache_heap, 1, &words, 1, &mut maker)
        .unwrap();
    let again = gpu
        .cache(CacheKind::Views)
        .reference_view(cache_heap, 1, &words, 1, &mut maker)
        .unwrap();
    assert_eq!(slot, again, "made once");
    assert_eq!(gpu.cache(CacheKind::Views).counts().live, 1);
    assert_eq!(
        gpu.resources().counts(),
        (1, 0),
        "the buffer got a host home"
    );
    release(views, 1);
    release(buffer, 1);
    release(device, 1);
    assert_eq!(live_objects(), before, "everything destroyed");
}

#[test]
fn samplers_and_target_records_land_in_their_slots() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let samplers = heap(device, 1, 2, true);
    let targets = heap(device, 2, 2, false);
    let start = method::<Start>(samplers, 0x48)(samplers);
    let mut desc: SamplerDesc = [0; 13];
    desc[0] = 0x15;
    desc[1..4].copy_from_slice(&[3, 3, 3]);
    method::<Sampler>(device, 0xb0)(device, &raw const desc, start + 16);
    let at: *const [u32; 4] =
        core::ptr::with_exposed_provenance(usize::try_from(start + 16).unwrap());
    // SAFETY: a sampler slot of a live heap of the test's.
    let s = decode_sampler(&unsafe { at.read_unaligned() });
    assert_eq!((s.min_filter, s.mag_filter, s.mip_filter), (1, 1, 2));
    let target = method::<Start>(targets, 0x48)(targets);
    let resource = committed_buffer(device, 64);
    create_rtv(device, resource, core::ptr::null(), target + 128);
    let record = target_record(target + 128).unwrap();
    assert_eq!((record.tag, record.described), (TARGET_TAG, 0));
    assert_eq!(record.resource, resource.expose_provenance() as u64);
    assert!(target_record(target).is_none(), "nothing written there");
    release(resource, 1);
    release(targets, 1);
    release(samplers, 1);
    release(device, 1);
    assert_eq!(live_objects(), before);
}

#[test]
fn copy_descriptors_gathers_and_scatters_ranges() {
    let mut memory = [0u8; 16 * 6];
    for (i, b) in memory.iter_mut().enumerate() {
        *b = u8::try_from(i / 16).unwrap();
    }
    let base = memory.as_mut_ptr().expose_provenance() as u64;
    // Sources: slots 0-1 and 2; destinations: slot 3, then slots 4-5.
    let src = [base, base + 32];
    let src_sizes = [2u32, 1];
    let dst = [base + 48, base + 64];
    let dst_sizes = [1u32, 2];
    copy(
        core::ptr::null_mut(),
        2,
        dst.as_ptr(),
        dst_sizes.as_ptr(),
        2,
        src.as_ptr(),
        src_sizes.as_ptr(),
        1,
    );
    let slot = |i: usize| memory[i * 16];
    assert_eq!([slot(3), slot(4), slot(5)], [0, 1, 2]);
}

type Placed = extern "system" fn(This, *const ResourceDesc, *const PlacedViewDesc, u64);

/// A placed view description as the title passes it: `view` (PC's 10
/// words), the memory's address, and four trailing words.
fn placed_desc(view: [u32; 10], address: u64) -> [u32; 16] {
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&view);
    desc[10] = u32::try_from(address & 0xFFFF_FFFF).unwrap();
    desc[11] = u32::try_from(address >> 32).unwrap();
    desc[12..].copy_from_slice(&[0xDEAD_BEEF; 4]);
    desc
}

#[test]
fn placed_views_write_the_words_of_the_memory_they_name() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let views = heap(device, 0, 3, true);
    let start = method::<Start>(views, 0x48)(views);
    let address = 0x0000_0123_4567_0000_u64;
    // A 256 x 128 RGBA8 2D texture, one mip, in the library's layout.
    let texture = ResourceDesc {
        dimension: 3,
        width: 256,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        ..ResourceDesc::default()
    };
    let srv = placed_desc([0, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0], address);
    let placed: *const PlacedViewDesc = srv.as_ptr().cast();
    method::<Placed>(device, 0x230)(device, &raw const texture, placed, start);
    let ConsoleView::Image(image) = decode_view(&words_at(start)).unwrap() else {
        panic!("an image view");
    };
    assert_eq!((image.base, image.width, image.height), (address, 256, 128));
    // A buffer of 64-byte elements, viewed from element 2 on.
    let buffer = ResourceDesc {
        dimension: 1,
        width: 4096,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_count: 1,
        layout: 1,
        ..ResourceDesc::default()
    };
    let uav = placed_desc([0, 1, 2, 0, 8, 64, 0, 0, 0, 0], address);
    let placed: *const PlacedViewDesc = uav.as_ptr().cast();
    method::<Placed>(device, 0x238)(device, &raw const buffer, placed, start + 32);
    let ConsoleView::Buffer(view) = decode_view(&words_at(start + 32)).unwrap() else {
        panic!("a buffer view");
    };
    assert_eq!(
        (view.base, view.stride, view.records),
        (address + 128, 64, 8)
    );
    method::<Placed>(device, 0x230)(device, &raw const buffer, core::ptr::null(), start + 64);
    assert_eq!(words_at(start + 64), [0; 8], "no description: a null view");
    release(views, 1);
    release(device, 1);
}
