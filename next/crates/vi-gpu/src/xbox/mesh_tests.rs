//! A mesh pipeline made from a stream and drawn with `DispatchMesh` as the
//! title does it, on the real GPU (WARP when there is none): the frame of
//! `crate::xbox::present`'s test, its triangle from a mesh program. Mesh
//! dispatches of a pipeline of another kind, and of more groups than the
//! host takes, are skipped and counted. Skipped without DXC, a device, or
//! mesh shaders on it.

use windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE_NONE;

use crate::xbox::object::{Hresult, Object, S_OK, This};
use crate::xbox::pipeline_state::GraphicsState;
use crate::xbox::present::tests::{
    pipeline, read_back, ready, record, subobject, target, target_heap,
};
use crate::xbox::resource::tests::wait_fence;
use crate::xbox::test_programs::{FLAT_COLOUR, MESH_FULL_SCREEN, installed};
use crate::xbox::testing::{Status, device, method, release, serial};

type CreateRtv = extern "system" fn(This, This, *const [u32; 6], u64);
type DispatchMesh = extern "system" fn(This, u32, u32, u32);
type Draw = extern "system" fn(This, u32, u32, u32, u32);
type Execute = extern "system" fn(This, u32, *const This);
type Signal = extern "system" fn(This, This, u64) -> Hresult;

/// The stream of a mesh pipeline of [`MESH_FULL_SCREEN`] and
/// [`FLAT_COLOUR`], the console numbering the mesh stage 24.
fn mesh_stream() -> Vec<u8> {
    let mut stream = Vec::new();
    let code = |bytes: &'static [u8]| (bytes.as_ptr(), bytes.len());
    subobject(&mut stream, 24, &code(MESH_FULL_SCREEN), true);
    subobject(&mut stream, 2, &code(FLAT_COLOUR), true);
    let mut state = GraphicsState::default();
    state.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
    state.depth.DepthEnable = false.into();
    subobject(&mut stream, 10, &state.rasterizer, false);
    subobject(&mut stream, 11, &state.depth, false);
    let formats: ([u32; 8], u32) = ([28, 0, 0, 0, 0, 0, 0, 0], 1);
    subobject(&mut stream, 15, &formats, false);
    stream
}

/// Records into `list` (rendering to `handle`) with mesh pipeline
/// `pipeline`: a mesh dispatch that asks for the host pipeline, then,
/// once it is ready, a draw, a dispatch of too many groups and one of none,
/// which are skipped or nothing, and the mesh dispatch, which is recorded.
fn record_commands(gpu: &crate::xbox::gpu::Gpu, list: This, handle: u64, pipeline: This) {
    let dispatch = method::<DispatchMesh>(list, 0x408);
    record(list, handle, pipeline, false);
    dispatch(list, 1, 1, 1);
    ready(pipeline);
    let skipped = gpu.skipped();
    record(list, handle, pipeline, false);
    method::<Draw>(list, 0x60)(list, 3, 1, 0, 0);
    assert_eq!(
        gpu.skipped(),
        skipped + 1,
        "a draw does not run a mesh pipeline"
    );
    dispatch(list, 70_000, 1, 1);
    assert_eq!(
        gpu.skipped(),
        skipped + 2,
        "more groups than the host takes"
    );
    dispatch(list, 0, 1, 1);
    assert_eq!(gpu.skipped(), skipped + 2, "no group is nothing");
    dispatch(list, 1, 1, 1);
    assert_eq!(gpu.skipped(), skipped + 2, "the mesh dispatch was recorded");
}

#[test]
fn a_mesh_pipeline_draws_what_its_mesh_dispatch_records() {
    let _serial = serial();
    if !installed() {
        return;
    }
    let Some(device) = device() else {
        return;
    };
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    // SAFETY: the queue body, alive while the test holds the queue.
    let gpu = unsafe { &Object::<crate::xbox::queue::QueueBody>::get(queue).body }
        .device()
        .gpu();
    if !gpu.caps().mesh_shaders {
        eprintln!("skipped: the device has no mesh shaders");
        for object in [list, allocator, fence, queue] {
            release(object, 1);
        }
        release(device, 1);
        return;
    }
    let target = target(device);
    let (heap, handle) = target_heap(device);
    method::<CreateRtv>(device, 0xa0)(device, target, core::ptr::null(), handle);
    let stream = mesh_stream();
    let pipeline = pipeline(device, &stream);
    record_commands(gpu, list, handle, pipeline);
    assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
    wait_fence(fence, 1);
    // SAFETY: a live resource of the test's.
    let key = unsafe { crate::xbox::resource::resource(target) }.key();
    let texture = gpu.resources().texture(key).unwrap();
    let pixels = read_back(queue, &texture);
    assert_eq!(
        &pixels[..4],
        &[255, 0, 0, 255],
        "drawn red over the blue clear"
    );
    let end = pixels.len() - 4;
    assert_eq!(&pixels[end..], &[255, 0, 0, 255], "every pixel");
    assert!(
        gpu.builder().mesh_tally().counts().0 >= 1,
        "counted as made"
    );
    drop(texture);
    for object in [list, allocator, fence, queue, pipeline, heap, target] {
        release(object, 1);
    }
    release(device, 1);
}
