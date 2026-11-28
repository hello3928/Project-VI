//! A frame drawn and presented as the title does it, on the real GPU
//! (WARP when there is none): a graphics pipeline from a stream, a
//! render target view of a title texture, a clear, a draw with user data
//! from a root constant, and `PresentX` of the target to a window of ours.
//! Skipped without DXC or a device.

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_VIEWPORT,
    ID3D12DescriptorHeap, ID3D12PipelineState, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::GUID;

use super::*;
use crate::xbox::formats;
use crate::xbox::layout::{FLAG_RENDER_TARGET, ResourceDesc};
use crate::xbox::object::Object;
use crate::xbox::pipeline::StreamDesc;
use crate::xbox::pipeline_state::GraphicsState;
use crate::xbox::resource::tests::wait_fence;
use crate::xbox::test_programs::{FLAT_COLOUR, FULL_SCREEN, MESH_FULL_SCREEN, installed};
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
type CreateStream = extern "system" fn(This, *const StreamDesc, *const GUID, *mut This) -> Hresult;
type CreateHeap = extern "system" fn(This, *const [u32; 4], *const GUID, *mut This) -> Hresult;
type Start = extern "system" fn(This) -> u64;
type CreateRtv = extern "system" fn(This, This, *const [u32; 6], u64);
type Clear = extern "system" fn(This, u64, *const [f32; 4], u32, *const u8);
type Targets = extern "system" fn(This, u32, *const u64, i32, *const u64);
type Viewports = extern "system" fn(This, u32, *const D3D12_VIEWPORT);
type Scissors = extern "system" fn(This, u32, *const windows::Win32::Foundation::RECT);
type Topology = extern "system" fn(This, u32);
type SetPipeline = extern "system" fn(This, This);
type Constant = extern "system" fn(This, u32, u32, u32);
type Draw = extern "system" fn(This, u32, u32, u32, u32);
type Execute = extern "system" fn(This, u32, *const This);
type Signal = extern "system" fn(This, This, u64) -> Hresult;
type Present = extern "system" fn(This, u32, *const Plane, *const u8) -> Hresult;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 32;

/// A 64 x 32 render target texture of the title's, RGBA8.
fn target(device: This) -> This {
    texture(device, FLAG_RENDER_TARGET)
}

/// A 64 x 32 RGBA8 texture of the title's with resource `flags`.
pub(crate) fn texture(device: This, flags: u32) -> This {
    texture_of(device, 28, flags)
}

/// A 64 x 32 texture of the title's of `format` with resource `flags`.
fn texture_of(device: This, format: u32, flags: u32) -> This {
    let heap = [1u32, 0, 0, 0, 0];
    let desc = ResourceDesc {
        dimension: 3,
        width: u64::from(WIDTH),
        height: HEIGHT,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        flags,
        ..ResourceDesc::default()
    };
    let mut out = core::ptr::null_mut();
    let made = method::<CreateCommitted>(device, 0xd8)(
        device,
        &raw const heap,
        0,
        &raw const desc,
        0,
        core::ptr::null(),
        &iid::<ID3D12Resource>(),
        &raw mut out,
    );
    assert_eq!(made, S_OK);
    out
}

/// `value`'s bytes appended to `stream`.
fn push<T: Copy>(stream: &mut Vec<u8>, value: &T) {
    // SAFETY: `T` is plain data; its bytes are read once.
    let bytes =
        unsafe { core::slice::from_raw_parts((&raw const *value).cast::<u8>(), size_of::<T>()) };
    stream.extend_from_slice(bytes);
}

/// A subobject of `kind` holding `value` at +4 (or +8 for `at_8`),
/// padded to 8 bytes.
fn subobject<T: Copy>(stream: &mut Vec<u8>, kind: u32, value: &T, at_8: bool) {
    let start = stream.len();
    push(stream, &kind);
    if at_8 {
        push(stream, &0u32);
    }
    push(stream, value);
    while !(stream.len() - start).is_multiple_of(8) {
        stream.push(0);
    }
}

/// The stream of the draw's pipeline.
fn stream() -> Vec<u8> {
    let mut stream = Vec::new();
    let code = |bytes: &'static [u8]| (bytes.as_ptr(), bytes.len());
    subobject(&mut stream, 1, &code(FULL_SCREEN), true);
    subobject(&mut stream, 2, &code(FLAT_COLOUR), true);
    let mut state = GraphicsState::default();
    state.rasterizer.CullMode = windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE_NONE;
    state.depth.DepthEnable = false.into();
    subobject(&mut stream, 10, &state.rasterizer, false);
    subobject(&mut stream, 11, &state.depth, false);
    let formats: ([u32; 8], u32) = ([28, 0, 0, 0, 0, 0, 0, 0], 1);
    subobject(&mut stream, 15, &formats, false);
    subobject(&mut stream, 14, &3u32, false);
    stream
}

/// The stream of a mesh pipeline: [`MESH_FULL_SCREEN`] and the flat
/// colour.
fn mesh_stream() -> Vec<u8> {
    let mut stream = Vec::new();
    let code = |bytes: &'static [u8]| (bytes.as_ptr(), bytes.len());
    subobject(&mut stream, 24, &code(MESH_FULL_SCREEN), true);
    subobject(&mut stream, 2, &code(FLAT_COLOUR), true);
    let mut state = GraphicsState::default();
    state.rasterizer.CullMode = windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE_NONE;
    state.depth.DepthEnable = false.into();
    subobject(&mut stream, 10, &state.rasterizer, false);
    subobject(&mut stream, 11, &state.depth, false);
    let formats: ([u32; 8], u32) = ([28, 0, 0, 0, 0, 0, 0, 0], 1);
    subobject(&mut stream, 15, &formats, false);
    stream
}

/// The graphics pipeline of [`stream`].
fn pipeline(device: This, stream: &[u8]) -> This {
    let desc = StreamDesc::new(stream);
    let mut out = core::ptr::null_mut();
    let create = method::<CreateStream>(device, 0x2b0);
    let made = create(
        device,
        &raw const desc,
        &iid::<ID3D12PipelineState>(),
        &raw mut out,
    );
    assert_eq!(made, S_OK);
    out
}

/// Waits, at most ten seconds, until the pipeline at `this` is ready.
fn ready(this: This) {
    let deadline = Instant::now() + Duration::from_secs(10);
    // SAFETY: a live pipeline of the test's.
    while unsafe { crate::xbox::pipeline::request(this) }.is_err() {
        assert!(Instant::now() < deadline, "the pipeline was made");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A render target view heap of one view on `device`, and its start.
fn target_heap(device: This) -> (This, u64) {
    let desc = [2u32, 1, 0, 0];
    let mut heap = core::ptr::null_mut();
    let create = method::<CreateHeap>(device, 0x70);
    let made = create(
        device,
        &raw const desc,
        &iid::<ID3D12DescriptorHeap>(),
        &raw mut heap,
    );
    assert_eq!(made, S_OK);
    (heap, method::<Start>(heap, 0x48)(heap))
}

/// Records the frame into `list`: a blue clear, then the red draw.
fn record(list: This, handle: u64, pipeline: This, draw: bool) {
    let blue = [0.0f32, 0.0, 1.0, 1.0];
    method::<Clear>(list, 0x1a0)(list, handle, &raw const blue, 0, core::ptr::null());
    method::<Targets>(list, 0x190)(list, 1, &raw const handle, 0, core::ptr::null());
    let viewport = D3D12_VIEWPORT {
        Width: 64.0,
        Height: 32.0,
        MaxDepth: 1.0,
        ..Default::default()
    };
    method::<Viewports>(list, 0xa8)(list, 1, &raw const viewport);
    let all = windows::Win32::Foundation::RECT {
        right: 64,
        bottom: 32,
        ..Default::default()
    };
    method::<Scissors>(list, 0xb0)(list, 1, &raw const all);
    method::<Topology>(list, 0xa0)(list, 4);
    method::<SetPipeline>(list, 0xc8)(list, pipeline);
    method::<Constant>(list, 0x130)(list, 0, 0xFF00_00FF, 0);
    if draw {
        method::<Draw>(list, 0x60)(list, 3, 1, 0, 0);
    }
}

/// The host texture's pixels, read back through `queue`.
fn read_back(queue: This, texture: &HostTexture) -> Vec<u8> {
    read_resource(queue, texture.resource(), texture.desc())
}

/// The first subresource of `resource` (described by `desc`, in the
/// common state), read back through `queue`.
fn read_resource(queue: This, resource: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC) -> Vec<u8> {
    // SAFETY: a live queue of the test's.
    let body = unsafe { crate::xbox::queue::body(queue) };
    let gpu = body.device().gpu();
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    let mut row_bytes = 0u64;
    // SAFETY: one footprint of a live texture's description.
    unsafe {
        gpu.device().GetCopyableFootprints(
            desc,
            0,
            1,
            0,
            Some(&raw mut footprint),
            None,
            Some(&raw mut row_bytes),
            Some(&raw mut total),
        );
    }
    let buffer = readback(gpu.device(), total);
    let mut recording = gpu.recording().unwrap();
    let list = recording.list().clone();
    let to_source = crate::xbox::textures::resource_transition(
        resource,
        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    crate::xbox::textures::record(&list, to_source);
    recording.command(
        crate::CommandKind::Copy,
        crate::ShaderHashes::default(),
        |l| {
            copy(l, resource, &buffer, footprint);
        },
    );
    let back = crate::xbox::textures::resource_transition(
        resource,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
    );
    crate::xbox::textures::record(&list, back);
    let ticket = body.host().submit([recording]).unwrap();
    body.host().wait(ticket, Duration::from_secs(10)).unwrap();
    let mut mapped = core::ptr::null_mut();
    // SAFETY: maps a live readback buffer the GPU has finished writing.
    unsafe { buffer.Map(0, None, Some(&raw mut mapped)) }.unwrap();
    let row = footprint.Footprint.RowPitch as usize;
    let mut pixels = Vec::new();
    for y in 0..HEIGHT as usize {
        // SAFETY: rows of the mapped buffer, inside its size.
        let line = unsafe {
            core::slice::from_raw_parts(
                mapped.cast::<u8>().wrapping_add(y * row),
                usize::try_from(row_bytes).unwrap(),
            )
        };
        pixels.extend_from_slice(line);
    }
    // SAFETY: unmaps the mapping made above.
    unsafe { buffer.Unmap(0, None) };
    pixels
}

/// A readback buffer of `bytes`.
fn readback(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    bytes: u64,
) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: a committed readback buffer on a live device.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut out,
        )
    }
    .unwrap();
    out.unwrap()
}

/// Records the copy of `texture`'s top mip into `buffer` at `footprint`.
fn copy(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    buffer: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(buffer.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(texture.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    // SAFETY: a copy between live resources in their copy states.
    unsafe { list.CopyTextureRegion(&raw const to, 0, 0, 0, &raw const from, None) };
    drop(core::mem::ManuallyDrop::into_inner(to.pResource));
    drop(core::mem::ManuallyDrop::into_inner(from.pResource));
}

#[test]
fn a_frame_is_cleared_drawn_and_presented_as_the_title_does_it() {
    let _serial = serial();
    if !installed() {
        return;
    }
    let Some(device) = device() else {
        return;
    };
    let target = target(device);
    let (heap, handle) = target_heap(device);
    method::<CreateRtv>(device, 0xa0)(device, target, core::ptr::null(), handle);
    let stream = stream();
    let pipeline = pipeline(device, &stream);
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    record(list, handle, pipeline, true);
    ready(pipeline);
    record(list, handle, pipeline, true);
    assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
    wait_fence(fence, 1);
    // SAFETY: a live resource of the test's.
    let key = unsafe { crate::xbox::resource::resource(target) }.key();
    // SAFETY: the queue body, alive while the test holds the queue.
    let gpu = unsafe { &Object::<crate::xbox::queue::QueueBody>::get(queue).body }
        .device()
        .gpu();
    let texture = gpu.resources().texture(key).unwrap();
    let pixels = read_back(queue, &texture);
    assert_eq!(
        &pixels[..4],
        &[255, 0, 0, 255],
        "drawn red over the blue clear"
    );
    let end = pixels.len() - 4;
    assert_eq!(&pixels[end..], &[255, 0, 0, 255], "every pixel");
    let frames = gpu.frame();
    let plane = Plane {
        token: 1,
        count: 1,
        reserved: 0,
        resources: &raw const target,
        unknown: [0; 6],
    };
    for _ in 0..2 {
        let presented =
            method::<Present>(queue, 0x100)(queue, 1, &raw const plane, core::ptr::null());
        assert_eq!(presented, S_OK);
    }
    assert_eq!(gpu.frame(), frames + 2);
    // SAFETY: as above.
    let shown = unsafe { crate::xbox::queue::body(queue) }
        .presenter()
        .is_set();
    assert!(shown, "the frame reached a swap chain");
    drop(texture);
    for object in [list, allocator, fence, queue, pipeline, heap, target] {
        release(object, 1);
    }
    release(device, 1);
}

#[test]
fn a_mesh_dispatch_is_run_as_a_draw_and_skipped_without_a_host_pipeline() {
    type DispatchMesh = extern "system" fn(This, u32, u32, u32);
    let _serial = serial();
    if !installed() {
        return;
    }
    let Some(device) = device() else {
        return;
    };
    let target = target(device);
    let (heap, handle) = target_heap(device);
    method::<CreateRtv>(device, 0xa0)(device, target, core::ptr::null(), handle);
    let pipeline = pipeline(device, &mesh_stream());
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    // SAFETY: the queue body, alive while the test holds the queue.
    let gpu = unsafe { &Object::<crate::xbox::queue::QueueBody>::get(queue).body }
        .device()
        .gpu();
    let skipped = gpu.skipped();
    record(list, handle, pipeline, false);
    // Mesh pipelines are not made yet (`crate::xbox::pipeline_state`): the
    // dispatch goes through the binding as a draw and is skipped, counted.
    method::<DispatchMesh>(list, 0x408)(list, 1, 1, 1);
    assert_eq!(gpu.skipped(), skipped + 1);
    assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
    wait_fence(fence, 1);
    for object in [list, allocator, fence, queue, pipeline, heap, target] {
        release(object, 1);
    }
    release(device, 1);
}

/// Uploads `texture` by using it as a copy source in a list of its own on
/// `queue`, as a draw's use would.
fn use_once(queue: This, texture: &std::sync::Arc<HostTexture>) {
    // SAFETY: a live queue of the test's.
    let body = unsafe { crate::xbox::queue::body(queue) };
    let gpu = body.device().gpu();
    let recording = gpu.recording().unwrap();
    let mut states = TextureStates::new();
    let list = recording.list().clone();
    states
        .require(
            gpu,
            &list,
            recording.stamp(),
            texture,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )
        .unwrap();
    states.restore(&list);
    let ticket = body.host().submit([recording]).unwrap();
    body.host().wait(ticket, Duration::from_secs(10)).unwrap();
    gpu.retire();
}

#[test]
fn a_tiled_title_texture_is_detiled_and_again_when_its_memory_changes() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let title = texture(device, 0);
    // SAFETY: a live resource of the test's.
    let body = unsafe { crate::xbox::resource::resource(title) };
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    // SAFETY: as above.
    let gpu = unsafe { crate::xbox::queue::body(queue) }.device().gpu();
    let host = gpu.resources().texture(body.key()).unwrap();
    let surface = crate::xbox::layout::surface(body.desc()).unwrap();
    let layout = vi_formats::Layout::new(&surface).unwrap();
    let pattern: Vec<u8> = (0..WIDTH * HEIGHT * 4)
        .map(|i| (i * 7 % 251) as u8)
        .collect();
    let tiled = crate::xbox::resource::tests::title_bytes(
        body.address(),
        usize::try_from(layout.size()).unwrap(),
    );
    layout.tile_surface(tiled, &pattern).unwrap();
    use_once(queue, &host);
    assert_eq!(read_back(queue, &host), pattern, "detiled on first use");
    // A store the title makes itself is found by the hash, next frame.
    tiled.fill(0);
    gpu.presented();
    use_once(queue, &host);
    assert!(
        read_back(queue, &host).iter().all(|&b| b == 0),
        "uploaded again"
    );
    // A host write reported by the observer marks it at once.
    layout.tile_surface(tiled, &pattern).unwrap();
    crate::xbox::title_written(usize::try_from(body.address()).unwrap(), 64);
    use_once(queue, &host);
    assert_eq!(read_back(queue, &host), pattern, "uploaded after the write");
    drop(host);
    for object in [list, allocator, fence, queue, title] {
        release(object, 1);
    }
    release(device, 1);
}

type CreatePlaced = extern "system" fn(
    This,
    This,
    u64,
    *const ResourceDesc,
    u32,
    *const core::ffi::c_void,
    *const GUID,
    *mut This,
) -> Hresult;

/// A 64 x 32 RGBA8 texture placed at `offset` of `heap`.
fn placed_texture(device: This, heap: This, offset: u64) -> This {
    let desc = ResourceDesc {
        dimension: 3,
        width: u64::from(WIDTH),
        height: HEIGHT,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        ..ResourceDesc::default()
    };
    let mut out = core::ptr::null_mut();
    let made = method::<CreatePlaced>(device, 0xe8)(
        device,
        heap,
        offset,
        &raw const desc,
        0,
        core::ptr::null(),
        &iid::<ID3D12Resource>(),
        &raw mut out,
    );
    assert_eq!(made, S_OK);
    out
}

/// A texture in memory a title buffer has opened as a heap is detiled by
/// the GPU pass, first and after its memory changes.
#[test]
fn a_texture_beside_a_buffer_is_detiled_on_the_gpu() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let heap = crate::xbox::resource::tests::heap_of_two_pages(device);
    let (made, buffer) = crate::xbox::resource::tests::place(device, heap, 0);
    assert_eq!(made, S_OK);
    let title = placed_texture(device, heap, crate::xbox::layout::KIB_64);
    // SAFETY: a live resource of the test's.
    let body = unsafe { crate::xbox::resource::resource(title) };
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    // SAFETY: as above.
    let gpu = unsafe { crate::xbox::queue::body(queue) }.device().gpu();
    let host = gpu.resources().texture(body.key()).unwrap();
    let surface = crate::xbox::layout::surface(body.desc()).unwrap();
    let layout = vi_formats::Layout::new(&surface).unwrap();
    let pattern: Vec<u8> = (0..WIDTH * HEIGHT * 4)
        .map(|i| u8::try_from(i * 7 % 251).unwrap())
        .collect();
    let tiled = crate::xbox::resource::tests::title_bytes(
        body.address(),
        usize::try_from(layout.size()).unwrap(),
    );
    layout.tile_surface(tiled, &pattern).unwrap();
    let before = gpu.detiled_on_gpu();
    use_once(queue, &host);
    if gpu.detiled_on_gpu() == before {
        eprintln!("skipped: no DXC for the detiling pass");
    } else {
        assert_eq!(read_back(queue, &host), pattern, "detiled on the GPU");
        tiled.fill(0);
        gpu.presented();
        use_once(queue, &host);
        assert_eq!(gpu.detiled_on_gpu(), before + 2, "again on the GPU");
        let zeros = read_back(queue, &host).iter().all(|&b| b == 0);
        assert!(zeros, "uploaded again");
    }
    drop(host);
    for object in [list, allocator, fence, queue, title, buffer, heap] {
        release(object, 1);
    }
    release(device, 1);
}

#[test]
fn a_texture_the_host_holds_wider_is_detiled_into_its_wider_texels() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    // SAFETY: a live queue of the test's.
    let gpu = unsafe { crate::xbox::queue::body(queue) }.device().gpu();
    // A 10-bit float texture, which no PC makes; a written B4G4R4A4
    // texture, which an RTX 3060 can neither render to nor write (render
    // targets are laid out in a mode not detiled on the CPU).
    for (format, flags, narrow) in [(116, 0, 4), (115, 4, 2)] {
        let title = texture_of(device, format, flags);
        // SAFETY: a live resource of the test's.
        let body = unsafe { crate::xbox::resource::resource(title) };
        let host = gpu.resources().texture(body.key()).unwrap();
        let surface = crate::xbox::layout::surface(body.desc()).unwrap();
        let layout = vi_formats::Layout::new(&surface).unwrap();
        let pattern: Vec<u8> = (0..WIDTH * HEIGHT * narrow)
            .map(|i| u8::try_from(i * 7 % 251).unwrap())
            .collect();
        let tiled = crate::xbox::resource::tests::title_bytes(
            body.address(),
            usize::try_from(layout.size()).unwrap(),
        );
        layout.tile_surface(tiled, &pattern).unwrap();
        let held = u32::try_from(host.desc().Format.0).unwrap();
        let (expected_format, widening) =
            formats::texture_format(format, false, flags != 0, &gpu.caps().textures);
        assert_eq!(held, expected_format, "format {format}");
        let mut expected = pattern.clone();
        if let Some(widening) = widening {
            let texels = usize::try_from(WIDTH).unwrap();
            let row = texels * widening.wide_bytes();
            expected = Vec::new();
            for line in pattern.chunks(texels * widening.narrow_bytes()) {
                let mut wide = line.to_vec();
                wide.resize(row, 0);
                widening.widen_row(&mut wide, texels);
                expected.extend_from_slice(&wide);
            }
        }
        use_once(queue, &host);
        assert_eq!(read_back(queue, &host), expected, "format {format}");
        drop(host);
        release(title, 1);
    }
    for object in [list, allocator, fence, queue] {
        release(object, 1);
    }
    release(device, 1);
}

#[path = "twin_tests.rs"]
mod twin;
