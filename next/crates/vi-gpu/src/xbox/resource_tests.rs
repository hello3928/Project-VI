//! Heaps and resources called through their tables as the title calls
//! them, over console memory (WARP when there is no GPU; skipped when
//! neither makes a device).

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::{ID3D12Heap, ID3D12Resource};

use super::*;
use crate::buffer::HostBuffer;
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
    heap_of_pages(device, 2)
}

/// A heap of `pages` 64 KiB pages on `device`.
pub(crate) fn heap_of_pages(device: This, pages: u64) -> This {
    let desc = HeapDesc {
        size: pages * KIB_64,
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

/// The console memory sections alive and their bytes (all committed).
fn console_sections() -> (usize, u64) {
    let stats = vi_hle::runtime().memory().stats().console;
    (stats.sections, stats.section_bytes)
}

#[test]
fn buffers_released_under_open_heaps_give_their_sections_and_commit_back() {
    const BUFFERS: usize = 64;
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let owner = DeviceRef::new(device);
    let gpu = owner.gpu();
    gpu.retire();
    let (sections, heaps) = (console_sections(), gpu.sections().counts());
    let buffers: Vec<This> = (0..BUFFERS)
        .map(|_| committed_buffer(device, 256))
        .collect();
    assert!(
        console_sections().0 > sections.0,
        "the buffers made sections"
    );
    assert!(
        gpu.sections().counts().heaps > heaps.heaps,
        "and opened heaps"
    );
    for buffer in buffers {
        release(buffer, 1);
    }
    assert!(
        console_sections().0 > sections.0,
        "kept while their homes are kept for the GPU"
    );
    gpu.retire();
    assert_eq!(gpu.sections().counts(), heaps, "every heap closed");
    assert_eq!(console_sections(), sections, "every section given back");
    drop(owner);
    release(device, 1);
}

/// A heap's memory, under buffers placed in it whose homes are kept for
/// the GPU, is given back once they are let go of.
#[test]
fn a_heap_released_under_its_open_host_heap_gives_its_section_back() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let owner = DeviceRef::new(device);
    let gpu = owner.gpu();
    gpu.retire();
    let sections = console_sections();
    let heap = heap_of_two_pages(device);
    let (made, buffer) = place(device, heap, 0);
    assert_eq!(made, S_OK);
    release(heap, 1);
    release(buffer, 1);
    gpu.retire();
    assert_eq!(
        console_sections(),
        sections,
        "the heap's section given back"
    );
    drop(owner);
    release(device, 1);
}

/// Reserved title memory with only its first pages committed, which no
/// heap can be opened on; freed when dropped.
struct PartlyCommitted(usize);

impl PartlyCommitted {
    fn new(reserved: usize, committed: usize) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        };
        // SAFETY: reserves fresh memory; no pointer is passed.
        let at = unsafe { VirtualAlloc(core::ptr::null(), reserved, MEM_RESERVE, PAGE_NOACCESS) };
        if at.is_null() {
            return None;
        }
        // SAFETY: commits the start of the reservation just made.
        let made = unsafe { VirtualAlloc(at, committed, MEM_COMMIT, PAGE_READWRITE) };
        let memory = Self(at.addr());
        (!made.is_null()).then_some(memory)
    }
}

impl Drop for PartlyCommitted {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: releases the reservation `new` made, which nothing uses.
        unsafe {
            VirtualFree(
                core::ptr::with_exposed_provenance_mut(self.0),
                0,
                MEM_RELEASE,
            )
        };
    }
}

/// A buffer whose memory opens as no heap gets a copied home; starting on
/// a page, its pages are in the page table, pointing at the copy, until
/// the resource is released.
#[test]
fn a_copied_buffer_on_a_page_is_in_the_page_table_while_it_lives() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let owner = DeviceRef::new(device);
    let gpu = owner.gpu();
    let page = usize::try_from(KIB_64).expect("a page fits a usize");
    let Some(memory) = PartlyCommitted::new(4 * page, 2 * page) else {
        return;
    };
    let start = memory.0 as u64;
    let home = gpu
        .make_buffer_home(start, 2 * KIB_64)
        .expect("a copied home");
    assert!(!home.is_zero_copy(), "the memory opens as no heap");
    assert!(gpu.page_table().entry(start).is_some(), "the first page");
    assert!(
        gpu.page_table().entry(start + KIB_64).is_some(),
        "the second"
    );
    let (slot, offset) = gpu.page_table().entry(start + KIB_64).unwrap();
    assert_eq!(offset, u32::try_from(KIB_64).unwrap(), "into the copy");
    assert_eq!(
        gpu.page_table().entry(start).map(|e| e.0),
        Some(slot),
        "one view"
    );
    let BufferHome::Copied(host) = &home else {
        unreachable!("checked above");
    };
    gpu.unmap_copy(host, 0);
    assert!(gpu.page_table().entry(start).is_none(), "unmapped");
    drop(home);
    gpu.retire();
    drop(memory);
    drop(owner);
    release(device, 1);
}

/// Console memory of the test's own with `order.len()` physical pages
/// mapped at one reservation, page `k` showing allocated page `order[k]`.
fn paged_memory(order: &[usize]) -> (vi_memory::console::ConsoleMemory, u64) {
    use vi_memory::console::{ConsoleMemory, Limits, PageNumber, Placement};
    let limits = Limits {
        high_bytes: 64 << 20,
        low_bytes: 64 << 20,
        physical_pages: 8,
        views: 16,
    };
    let mut memory = ConsoleMemory::new(limits).expect("console memory");
    let mut numbers = vec![PageNumber::new(0); order.len()];
    memory.allocate_pages(&mut numbers).expect("pages");
    let len = order.len() as u64 * KIB_64;
    let at = memory
        .reserve(None, len, 0, Placement::Anywhere, 0)
        .expect("a reservation");
    let shown: Vec<PageNumber> = order.iter().map(|&k| numbers[k]).collect();
    memory.map_pages(at, &shown).expect("mapped");
    (memory, at.get())
}

/// The runs of `at..at + len` in `memory`, into `out`; how many.
fn runs_in(
    memory: &vi_memory::console::ConsoleMemory,
    at: u64,
    len: u64,
    out: &mut [vi_memory::console::SectionRun; crate::paged::MAX_RUNS],
) -> Option<usize> {
    memory.runs(vi_memory::TitleAddress::new(at), len, out).ok()
}

/// A buffer in physical pages, on a page, has each run of its pages in the
/// page table, pointing at the run; once its pages are remapped, a look
/// again makes it its copy, in the page table too, and its release
/// unmaps it.
#[test]
fn a_paged_buffer_is_in_the_page_table_by_its_runs_until_its_pages_move() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let owner = DeviceRef::new(device);
    let gpu = owner.gpu();
    let (mut memory, start) = paged_memory(&[0, 2, 1]);
    let len = 3 * KIB_64;
    let mut found = [vi_memory::console::SectionRun {
        at: vi_memory::TitleAddress::new(0),
        len: 0,
        section: vi_memory::SectionId::from_raw(1).expect("non-zero"),
        offset: vi_memory::SectionOffset::new(0),
    }; crate::paged::MAX_RUNS];
    let n = runs_in(&memory, start, len, &mut found).expect("runs");
    let runs: Vec<_> = found[..n]
        .iter()
        .map(|r| (*r, memory.section(r.section).expect("live")))
        .collect();
    let address = usize::try_from(start).expect("an address");
    // SAFETY: the test keeps the title memory alive past the home.
    let copy = unsafe { HostBuffer::new(gpu.device(), address, len) }.expect("a copy");
    let paged = gpu
        .paged_from(start, len, &runs, &Arc::new(copy))
        .expect("a paged home");
    assert_eq!(paged.runs().len(), 3, "0, 2, 1: no two in order");
    let entry = |k: u64| gpu.page_table().entry(start + k * KIB_64);
    let firsts: Vec<_> = (0..3).map(|k| entry(k).map(|e| e.1)).collect();
    assert_eq!(firsts, [Some(0); 3], "each page the first of its run");
    assert_ne!(entry(0).map(|e| e.0), entry(1).map(|e| e.0), "two views");
    gpu.recheck_paged(&|at, len, out| runs_in(&memory, at, len, out));
    assert!(!paged.is_stale(), "nothing moved");
    let (first, second) = (
        vi_memory::TitleAddress::new(start),
        vi_memory::TitleAddress::new(start + KIB_64),
    );
    memory.map_shown(second, &[first]).expect("remapped");
    gpu.recheck_paged(&|at, len, out| runs_in(&memory, at, len, out));
    assert!(paged.is_stale() && paged.copy_is_used(), "its copy now");
    let (slot, offset) = entry(1).expect("mapped");
    assert_eq!(offset, u32::try_from(KIB_64).unwrap(), "into the copy");
    assert_eq!(entry(0).map(|e| e.0), Some(slot), "one view of the copy");
    gpu.release_paged(&paged, 0);
    assert!(entry(0).is_none() && entry(2).is_none(), "unmapped");
    drop(paged);
    gpu.retire();
    drop(owner);
    release(device, 1);
}

/// Memory beside a title buffer, in the mapping its heap opened, is read
/// through that mapping's placed buffer, which is not counted as one more
/// user; once no buffer keeps the mapping open, it is not read at all.
#[test]
fn memory_no_buffer_holds_is_read_through_the_open_mapping_around_it() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let owner = DeviceRef::new(device);
    let gpu = owner.gpu();
    let heap = heap_of_two_pages(device);
    let (made, buffer) = place(device, heap, 0);
    assert_eq!(made, S_OK);
    let first = method::<Address>(buffer, 0x58)(buffer);
    let beside = first + KIB_64 + 256;
    let users = gpu.sections().counts().users;
    let (at_first, placed) = gpu
        .mapped_memory(first, 16)
        .expect("the buffer's mapping is open");
    let (at_beside, _) = gpu
        .mapped_memory(beside, 64)
        .expect("the memory beside it is in the same mapping");
    assert_eq!(at_beside - at_first, KIB_64 + 256, "the title's layout");
    let key = gpu.resources().at_address(first).map(|(key, _)| key);
    let home = key.and_then(|key| gpu.resources().buffer(key));
    assert_eq!(
        home.map(|h| h.gpu_address(0)),
        Some(at_first),
        "the buffer's own home"
    );
    assert_eq!(
        gpu.sections().counts().users,
        users,
        "not counted as a user"
    );
    assert!(
        gpu.mapped_memory(first + 2 * KIB_64, 16).is_none(),
        "past the mapping"
    );
    drop(placed);
    release(buffer, 1);
    release(heap, 1);
    gpu.retire();
    assert!(
        gpu.mapped_memory(beside, 64).is_none(),
        "no buffer keeps the mapping open"
    );
    drop(owner);
    release(device, 1);
}

/// Title texture descriptions a PC's D3D12 refuses as they are, which the
/// console makes: format, resource flags (console bits included),
/// samples. Full-screen 2560 x 1440, as the title makes its targets.
const REFUSED_AS_THEY_ARE: [(u32, u32, u32); 8] = [
    // B5G5R5A1 rendered to and written: no typed unordered access to it
    // on an RTX 3060. Console flag bits 20 and 21.
    (86, 0x30_0005, 1),
    // B4G4R4A4 rendered to: not a render target format there. Console
    // flag bits 22 and 23.
    (115, 0xC0_0001, 1),
    // B5G6R5 written.
    (85, 0x4, 1),
    // The console's 10-bit float colour, sampled, rendered to, written.
    (116, 0, 1),
    (116, 0x1, 1),
    (117, 0x5, 1),
    // A multisampled texture written: D3D12 has no unordered access to
    // multisampled textures.
    (28, 0x5, 4),
    // sRGB written: no host format writes sRGB.
    (29, 0x4, 1),
];

/// The host format a title texture of `format` with resource `flags` is
/// made in: wider where the host needs, typeless for an sRGB texture
/// written through views.
fn host_format(format: u32, flags: u32, textures: &crate::device::TextureFormats) -> u32 {
    let target = flags & 0x5 != 0;
    let (expected, _) = crate::xbox::formats::texture_format(format, false, target, textures);
    let written = crate::xbox::formats::written_srgb(expected).filter(|_| flags & 0x4 != 0);
    written.map_or(expected, |(typeless, _, _)| typeless)
}

#[test]
fn every_texture_the_console_makes_gets_a_host_texture() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let owner = DeviceRef::new(device);
    let gpu = owner.gpu();
    let counts = gpu.texture_counts().tally();
    let create = method::<CreateCommitted>(device, 0xd8);
    let heap = HeapProperties {
        kind: 1,
        ..HeapProperties::default()
    };
    for (format, flags, samples) in REFUSED_AS_THEY_ARE {
        let desc = ResourceDesc {
            dimension: TEXTURE_3D - 1,
            width: 2560,
            height: 1440,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: samples,
            flags,
            ..ResourceDesc::default()
        };
        let mut out = core::ptr::null_mut();
        let made = create(
            device,
            &raw const heap,
            0,
            &raw const desc,
            0,
            core::ptr::null(),
            &iid::<ID3D12Resource>(),
            &raw mut out,
        );
        assert_eq!(made, S_OK, "format {format} flags {flags:#x}");
        // SAFETY: a live resource of ours.
        let key = unsafe { resource(out) }.key();
        let host = gpu.resources().texture(key);
        let host = host.unwrap_or_else(|| panic!("format {format} flags {flags:#x}: no host"));
        let expected = host_format(format, flags, &gpu.caps().textures);
        assert_eq!(
            host.desc().Format.0,
            expected.cast_signed(),
            "format {format}"
        );
        drop(host);
        release(out, 1);
    }
    let after = gpu.texture_counts().tally();
    assert_eq!(after.refused, counts.refused, "none refused");
    let made = (after.exact + after.wider + after.fewer_uses)
        - (counts.exact + counts.wider + counts.fewer_uses);
    assert_eq!(made, REFUSED_AS_THEY_ARE.len() as u64);
    gpu.retire();
    drop(owner);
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
