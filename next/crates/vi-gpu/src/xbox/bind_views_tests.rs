//! What version 3 of the binding contract added, bound end to end on the
//! real GPU (WARP when there is none): fixed samplers read from the
//! fixed-sampler table, typed buffer views read and written in their
//! formats, and one title descriptor read by one program and written by
//! another with both host views kept. The programs are HLSL of our own
//! (`crate::xbox::test_programs`) and every descriptor is made by the
//! title's own calls here; the tests skip without DXC (or a device).

use windows::Win32::Graphics::Direct3D12::{ID3D12DescriptorHeap, ID3D12Resource};
use windows::core::GUID;

use super::tests::{compute_pipeline, ready, view_heap};
use crate::descriptor::CacheKind;
use crate::xbox::device::gpu_of;
use crate::xbox::layout::ResourceDesc;
use crate::xbox::object::{Hresult, S_OK, This};
use crate::xbox::resource::tests::{committed_buffer, title_bytes, wait_fence};
use crate::xbox::test_programs::{
    COMPUTED_SAMPLER_PROGRAM, FIXED_SAMPLER_PROGRAM, FIXED_SAMPLES, SAMPLED_SIZE,
    TYPED_READ_PROGRAM, TYPED_WRITE_PROGRAM, UNMADE_SAMPLER, fixed_sampler_words, installed,
};
use crate::xbox::testing::{Status, device, iid, method, release, serial};

type CreateCommitted = extern "system" fn(
    This,
    *const [u32; 5],
    u32,
    *const ResourceDesc,
    u32,
    *const core::ffi::c_void,
    *const GUID,
    *mut This,
) -> Hresult;
type CreateSrv = extern "system" fn(This, This, *const [u32; 10], u64);
type CreateUav = extern "system" fn(This, This, This, *const [u32; 10], u64);
type SetHeaps = extern "system" fn(This, u32, *const This);
type SetPipeline = extern "system" fn(This, This);
type SetTable = extern "system" fn(This, u32, u64);
type SetConstant = extern "system" fn(This, u32, u32, u32);
type CreateHeap = extern "system" fn(This, *const [u32; 4], *const GUID, *mut This) -> Hresult;
type Start = extern "system" fn(This) -> u64;
type Dispatch = extern "system" fn(This, u32, u32, u32);
type Execute = extern "system" fn(This, u32, *const This);
type Signal = extern "system" fn(This, This, u64) -> Hresult;
type Reset = extern "system" fn(This, This, This) -> Hresult;

/// A raw view of 64 bytes (`D3D12_UNORDERED_ACCESS_VIEW_DESC` as words).
static RAW_VIEW: [u32; 10] = [39, 1, 0, 0, 16, 0, 0, 0, 1, 0];

/// A queue, a list and a fence, and the fence's last value.
struct Runner {
    queue: This,
    allocator: This,
    list: This,
    fence: This,
    signalled: u64,
}

impl Runner {
    fn new(device: This) -> Self {
        let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
        Self {
            queue,
            allocator,
            list,
            fence,
            signalled: 0,
        }
    }

    /// Dispatches `groups` groups of `pipeline`, its table at `table` of
    /// `heap`, once the pipeline is ready, and waits for the GPU.
    fn dispatch(&mut self, heap: This, pipeline: This, table: u64, groups: u32) {
        self.run(pipeline, |list| {
            method::<SetHeaps>(list, 0x100)(list, 1, &raw const heap);
            method::<SetTable>(list, 0x118)(list, 0, table);
            method::<Dispatch>(list, 0x70)(list, groups, 1, 1);
        });
    }

    /// Records `pipeline` and then `record` on the list, once the pipeline
    /// is ready, runs it and waits for the GPU.
    fn run(&mut self, pipeline: This, record: impl FnOnce(This)) {
        let list = self.list;
        ready(pipeline);
        if self.signalled > 0 {
            let reset = method::<Reset>(list, 0x50);
            assert_eq!(reset(list, self.allocator, core::ptr::null_mut()), S_OK);
        }
        method::<SetPipeline>(list, 0xc8)(list, pipeline);
        record(list);
        assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
        method::<Execute>(self.queue, 0x50)(self.queue, 1, &raw const list);
        self.signalled += 1;
        let signal = method::<Signal>(self.queue, 0x80);
        assert_eq!(signal(self.queue, self.fence, self.signalled), S_OK);
        wait_fence(self.fence, self.signalled);
    }

    fn release(self) {
        for object in [self.list, self.allocator, self.fence, self.queue] {
            release(object, 1);
        }
    }
}

/// The word at title address `at`.
fn word(at: u64) -> u32 {
    u32::from_le_bytes(title_bytes(at, 4).try_into().unwrap())
}

/// The title address of the live resource `this`.
fn address(this: This) -> u64 {
    // SAFETY: a live resource of the test's.
    unsafe { crate::xbox::resource::resource(this) }.address()
}

/// A [`SAMPLED_SIZE`] RGBA8 texture of the title's, in its tiled layout,
/// holding a pattern of distinct texels, and the pattern (linear).
fn patterned_texture(device: This) -> (This, Vec<u8>) {
    let (width, height) = SAMPLED_SIZE;
    let desc = ResourceDesc {
        dimension: 3,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        ..ResourceDesc::default()
    };
    let heap = [1u32, 0, 0, 0, 0];
    let mut texture = core::ptr::null_mut();
    let made = method::<CreateCommitted>(device, 0xd8)(
        device,
        &raw const heap,
        0,
        &raw const desc,
        0,
        core::ptr::null(),
        &iid::<ID3D12Resource>(),
        &raw mut texture,
    );
    assert_eq!(made, S_OK);
    // SAFETY: as in `address`.
    let body = unsafe { crate::xbox::resource::resource(texture) };
    let layout = vi_formats::Layout::new(&crate::xbox::layout::surface(body.desc()).unwrap());
    let layout = layout.unwrap();
    let pattern: Vec<u8> = (0..width * height * 4)
        .map(|i| u8::try_from(i * 7 % 251).unwrap())
        .collect();
    let tiled = title_bytes(body.address(), usize::try_from(layout.size()).unwrap());
    layout.tile_surface(tiled, &pattern).unwrap();
    (texture, pattern)
}

#[test]
fn a_compute_program_samples_with_the_fixed_samplers_of_its_table() {
    let _serial = serial();
    if !installed() {
        return;
    }
    let Some(device) = device() else {
        return;
    };
    let (texture, pattern) = patterned_texture(device);
    let result = committed_buffer(device, 256);
    title_bytes(address(result), 256).fill(0);
    let (heap, start) = view_heap(device);
    method::<CreateSrv>(device, 0x90)(device, texture, core::ptr::null(), start);
    let create_uav = method::<CreateUav>(device, 0x98);
    create_uav(
        device,
        result,
        core::ptr::null_mut(),
        &raw const RAW_VIEW,
        start + 32,
    );
    let pipeline = compute_pipeline(device, FIXED_SAMPLER_PROGRAM);
    let mut runner = Runner::new(device);
    runner.dispatch(heap, pipeline, start, 1);
    let texel = |(x, y): (u32, u32)| {
        let at = usize::try_from((y * SAMPLED_SIZE.0 + x) * 4).unwrap();
        u32::from_le_bytes(pattern[at..at + 4].try_into().unwrap())
    };
    for (k, &at) in (0u64..).zip(FIXED_SAMPLES.iter()) {
        assert_eq!(
            word(address(result) + 4 * k),
            texel(at),
            "sample {k} at {at:?}"
        );
    }
    // SAFETY: the live device the test holds.
    let gpu = unsafe { gpu_of(device) };
    let tables = gpu.fixed_samplers().tables();
    title_bytes(address(result), 256).fill(0);
    runner.dispatch(heap, pipeline, start, 1);
    assert_eq!(word(address(result) + 20), texel(FIXED_SAMPLES[5]));
    assert_eq!(
        gpu.fixed_samplers().tables(),
        tables,
        "the program kept its table"
    );
    runner.release();
    for object in [pipeline, heap, result, texture] {
        release(object, 1);
    }
    release(device, 1);
}

/// Element `i` of the typed source: `(i 16, i 32 + 1, 191, 2 (i 8 + 2))`
/// over 255, each exact as 8-bit UNORM once halved where the program
/// halves it.
fn source(i: u32) -> [f32; 4] {
    let unorm = |n: u32| f32::from(u8::try_from(n).unwrap()) / 255.0;
    [
        unorm(i * 16),
        unorm(i * 32 + 1),
        unorm(191),
        2.0 * unorm(i * 8 + 2),
    ]
}

/// A source buffer of four RGBA32F elements, a raw result and an RGBA8
/// destination, viewed at entries 0, 1 and 2 of a new view heap: the
/// heap, its start, and the three buffers.
fn typed_views(device: This) -> (This, u64, [This; 3]) {
    let buffers = [0; 3].map(|_| committed_buffer(device, 256));
    for buffer in buffers {
        title_bytes(address(buffer), 256).fill(0);
    }
    for i in 0..4u32 {
        let at = address(buffers[0]) + u64::from(i) * 16;
        let bytes: Vec<u8> = source(i).iter().flat_map(|f| f.to_le_bytes()).collect();
        title_bytes(at, 16).copy_from_slice(&bytes);
    }
    let (heap, start) = view_heap(device);
    // R32G32B32A32_FLOAT and R8G8B8A8_UNORM buffer views of 4 elements.
    let source_view = [2u32, 1, 0x1688, 0, 0, 0, 4, 0, 0, 0];
    let destination_view = [28u32, 1, 0, 0, 4, 0, 0, 0, 0, 0];
    method::<CreateSrv>(device, 0x90)(device, buffers[0], &raw const source_view, start);
    let create_uav = method::<CreateUav>(device, 0x98);
    let none = core::ptr::null_mut();
    create_uav(device, buffers[1], none, &raw const RAW_VIEW, start + 32);
    create_uav(
        device,
        buffers[2],
        none,
        &raw const destination_view,
        start + 64,
    );
    (heap, start, buffers)
}

#[test]
fn a_program_writing_a_typed_view_writes_its_format_and_the_cpu_reads_it_back() {
    let _serial = serial();
    if !installed() {
        return;
    }
    let Some(device) = device() else {
        return;
    };
    let (heap, start, buffers) = typed_views(device);
    let pipeline = compute_pipeline(device, TYPED_WRITE_PROGRAM);
    let mut runner = Runner::new(device);
    runner.dispatch(heap, pipeline, start, 1);
    for i in 0..4u32 {
        let expected = [i * 32 + 1, i * 16, i * 8 + 2, 255].map(|b| u8::try_from(b).unwrap());
        let at = address(buffers[2]) + u64::from(i) * 4;
        assert_eq!(title_bytes(at, 4), expected, "element {i}");
    }
    assert_eq!(word(address(buffers[2]) + 16), 0, "nothing past the view");
    runner.release();
    for object in [pipeline, heap].into_iter().chain(buffers) {
        release(object, 1);
    }
    release(device, 1);
}

#[test]
fn a_descriptor_read_by_one_program_and_written_by_another_keeps_both_views() {
    let _serial = serial();
    if !installed() {
        return;
    }
    let Some(device) = device() else {
        return;
    };
    // SAFETY: the live device the test holds.
    let gpu = unsafe { gpu_of(device) };
    let (heap, start, buffers) = typed_views(device);
    let (reader, writer) = (
        compute_pipeline(device, TYPED_READ_PROGRAM),
        compute_pipeline(device, TYPED_WRITE_PROGRAM),
    );
    let mut runner = Runner::new(device);
    let read_back = |runner: &mut Runner| {
        title_bytes(address(buffers[1]), 16).fill(0);
        runner.dispatch(heap, reader, start, 1);
        for i in 0..4u32 {
            let at = address(buffers[1]) + u64::from(i) * 4;
            assert_eq!(word(at), source(i)[1].to_bits(), "element {i} read typed");
        }
    };
    read_back(&mut runner);
    let read = gpu.cache(CacheKind::Views).counts();
    runner.dispatch(heap, writer, start, 1);
    assert_eq!(title_bytes(address(buffers[2]), 1), [1], "written");
    let made = gpu.cache(CacheKind::Views).counts();
    assert_eq!(
        made.twins, read.twins,
        "the source's written view is in the written-view slot table, its read view in the view slot table: no twins"
    );
    read_back(&mut runner);
    runner.dispatch(heap, writer, start, 1);
    let after = gpu.cache(CacheKind::Views).counts();
    assert_eq!(after.misses, made.misses, "nothing made again");
    assert_eq!(after.swaps, made.swaps, "no entry switches its view");
    assert_eq!(after.twins, made.twins);
    runner.release();
    for object in [reader, writer, heap].into_iter().chain(buffers) {
        release(object, 1);
    }
    release(device, 1);
}

/// A shader-visible sampler heap of `count` samplers on `device`, every
/// sampler's words zero, and its start.
fn sampler_heap(device: This, count: u32) -> (This, u64) {
    let desc = [1u32, count, 1, 0];
    let mut heap = core::ptr::null_mut();
    let create = method::<CreateHeap>(device, 0x70);
    let made = create(
        device,
        &raw const desc,
        &iid::<ID3D12DescriptorHeap>(),
        &raw mut heap,
    );
    assert_eq!(made, S_OK);
    let start = method::<Start>(heap, 0x50)(heap);
    title_bytes(start, usize::try_from(count).unwrap() * 16).fill(0);
    (heap, start)
}

#[test]
fn a_sampler_read_at_a_computed_index_is_made_with_its_whole_table() {
    let _serial = serial();
    if !installed() {
        return;
    }
    let Some(device) = device() else {
        return;
    };
    let (texture, pattern) = patterned_texture(device);
    let result = committed_buffer(device, 256);
    let (views, start) = view_heap(device);
    method::<CreateSrv>(device, 0x90)(device, texture, core::ptr::null(), start);
    let create_uav = method::<CreateUav>(device, 0x98);
    let none = core::ptr::null_mut();
    create_uav(device, result, none, &raw const RAW_VIEW, start + 32);
    // The table starts at sampler 2; its entries 1 and 4 repeat and clamp.
    let (samplers, sampler_start) = sampler_heap(device, 8);
    let [repeat, clamp, ..] = fixed_sampler_words();
    for (index, words) in [(3_u64, repeat), (6, clamp)] {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        title_bytes(sampler_start + index * 16, 16).copy_from_slice(&bytes);
    }
    let pipeline = compute_pipeline(device, COMPUTED_SAMPLER_PROGRAM);
    let mut runner = Runner::new(device);
    let mut sample = |entry: u32| {
        title_bytes(address(result), 4).fill(0);
        runner.run(pipeline, |list| {
            let heaps = [views, samplers];
            method::<SetHeaps>(list, 0x100)(list, 2, heaps.as_ptr());
            method::<SetTable>(list, 0x118)(list, 0, start);
            method::<SetTable>(list, 0x118)(list, 1, sampler_start + 2 * 16);
            method::<SetConstant>(list, 0x128)(list, 2, entry, 0);
            method::<Dispatch>(list, 0x70)(list, 1, 1, 1);
        });
        word(address(result))
    };
    let texel = |(x, y): (u32, u32)| {
        let at = usize::try_from((y * SAMPLED_SIZE.0 + x) * 4).unwrap();
        u32::from_le_bytes(pattern[at..at + 4].try_into().unwrap())
    };
    let clamped = sample(4);
    assert_ne!(clamped, UNMADE_SAMPLER, "the computed sampler was made");
    assert_eq!(clamped, texel((63, 3)), "clamped at the edge");
    assert_eq!(sample(1), texel((5, 3)), "repeated past the edge");
    runner.release();
    for object in [pipeline, views, samplers, result, texture] {
        release(object, 1);
    }
    release(device, 1);
}
