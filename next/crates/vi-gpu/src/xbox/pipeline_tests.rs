//! Pipelines and root signatures called through the device's table as the
//! title calls it, and draws with pipelines that have no host pipeline
//! (WARP when there is no GPU; skipped when neither makes a device).

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{ID3D12PipelineState, ID3D12RootSignature};

use super::*;
use crate::xbox::live_objects;
use crate::xbox::testing::{Status as StatusCall, device, iid, method, release, serial};

type CreateCompute =
    extern "system" fn(This, *const ComputeHead, *const GUID, *mut This) -> Hresult;
type CreateStream = extern "system" fn(This, *const StreamDesc, *const GUID, *mut This) -> Hresult;
type CreateRoot =
    extern "system" fn(This, u32, *const u8, usize, *const GUID, *mut This) -> Hresult;
type SetPipeline = extern "system" fn(This, This);
type Dispatch = extern "system" fn(This, u32, u32, u32);
type Draw = extern "system" fn(This, u32, u32, u32, u32);

const CODE: [u8; 64] = [7; 64];

fn compute_pipeline(device: This) -> This {
    let desc = ComputeHead {
        root: core::ptr::null_mut(),
        stage: Bytecode {
            code: CODE.as_ptr(),
            size: CODE.len(),
        },
    };
    let mut out = core::ptr::null_mut();
    let made = method::<CreateCompute>(device, 0x58)(
        device,
        &raw const desc,
        &iid::<ID3D12PipelineState>(),
        &raw mut out,
    );
    assert_eq!(made, S_OK);
    out
}

/// Waits, bounded, until `this` has a status other than queued.
fn settled(this: This) -> Status {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        // SAFETY: a live pipeline of the test's.
        let status = unsafe { Object::<PipelineBody>::get(this) }
            .body
            .build
            .status();
        if !matches!(status, Status::Queued) || Instant::now() > deadline {
            return status;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn pipelines_share_their_shaders_and_a_refused_one_fails_without_blocking() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let a = compute_pipeline(device);
    let b = compute_pipeline(device);
    // SAFETY: a live pipeline of the test's.
    let ba = unsafe { &Object::<PipelineBody>::get(a).body };
    // SAFETY: as above.
    let bb = unsafe { &Object::<PipelineBody>::get(b).body };
    assert!(
        Arc::ptr_eq(&ba.build.shaders[0], &bb.build.shaders[0]),
        "one container"
    );
    assert_eq!(ba.build.hashes().0[0], shader_hash(&CODE));
    // SAFETY: a live pipeline.
    let first = unsafe { request(a) };
    assert!(matches!(first, Err(Status::Queued)), "the first use asks");
    assert_eq!(settled(a), Status::Failed, "the stub translator refuses");
    // SAFETY: as above.
    assert!(matches!(unsafe { request(a) }, Err(Status::Failed)));
    assert_eq!(ba.device.gpu().shaders().count(), 1);
    release(a, 1);
    release(b, 1);
    release(device, 1);
    assert_eq!(live_objects(), before);
}

#[test]
fn a_stream_gives_its_shader_stages() {
    // A vertex shader subobject (type 1, bytecode at +8), then a pixel one,
    // then a rasterizer description (type 7, 40 bytes).
    let mut stream = [0u8; 24 + 24 + 40];
    let code = |at: usize, kind: u32, stream: &mut [u8]| {
        stream[at..at + 4].copy_from_slice(&kind.to_le_bytes());
        let pointer = CODE.as_ptr().expose_provenance() as u64;
        stream[at + 8..at + 16].copy_from_slice(&pointer.to_le_bytes());
        stream[at + 16..at + 24].copy_from_slice(&64u64.to_le_bytes());
    };
    code(0, 1, &mut stream);
    code(24, 2, &mut stream);
    stream[48..52].copy_from_slice(&7u32.to_le_bytes());
    let read = read_stream(&stream);
    let (stages, n) = (read.stages, read.count);
    assert_eq!(n, 2);
    assert_eq!((stages[0].0, stages[1].0), (Stage::Vertex, Stage::Pixel));
    assert_eq!(stages[1].1, &CODE[..]);
    let unknown = 30u32.to_le_bytes();
    let mut odd = [0u8; 16];
    odd[..4].copy_from_slice(&unknown);
    assert_eq!(read_stream(&odd).count, 0);
}

#[test]
fn draws_without_a_host_pipeline_are_skipped_and_counted() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let pipeline = compute_pipeline(device);
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    let mut root = core::ptr::null_mut();
    let blob = [1u8; 16];
    assert_eq!(
        method::<CreateRoot>(device, 0x80)(
            device,
            0,
            blob.as_ptr(),
            blob.len(),
            &iid::<ID3D12RootSignature>(),
            &raw mut root
        ),
        S_OK
    );
    // SAFETY: the pipeline's body, alive while the test holds it.
    let gpu = unsafe { &Object::<PipelineBody>::get(pipeline).body }
        .device
        .gpu();
    let skipped = gpu.skipped();
    method::<SetPipeline>(list, 0xc8)(list, pipeline);
    method::<Dispatch>(list, 0x70)(list, 1, 1, 1);
    method::<Draw>(list, 0x60)(list, 3, 1, 0, 0);
    assert_eq!(gpu.skipped(), skipped + 2, "skipped, never waited for");
    assert_eq!(method::<StatusCall>(list, 0x48)(list), S_OK);
    for object in [list, allocator, root, fence, queue, pipeline] {
        release(object, 1);
    }
    release(device, 1);
    assert_eq!(live_objects(), before);
}

#[test]
fn bad_descriptions_are_refused() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let empty = StreamDesc {
        size: 0,
        stream: core::ptr::null(),
    };
    let mut out = core::ptr::null_mut();
    let refused = method::<CreateStream>(device, 0x2b0)(
        device,
        &raw const empty,
        &iid::<ID3D12PipelineState>(),
        &raw mut out,
    );
    assert_eq!(refused, E_INVALIDARG);
    let no_code = ComputeHead {
        root: core::ptr::null_mut(),
        stage: Bytecode {
            code: core::ptr::null(),
            size: 0,
        },
    };
    let refused = method::<CreateCompute>(device, 0x58)(
        device,
        &raw const no_code,
        &iid::<ID3D12PipelineState>(),
        &raw mut out,
    );
    assert_eq!(refused, E_INVALIDARG);
    release(device, 1);
}

#[test]
fn a_containers_layouts_are_shared_up_to_the_ceiling() {
    let shader = Shader::new(Stage::Mesh, 5, vec![1, 2], Link::Rows);
    let reads = |n: usize| {
        let mut c = crate::binding::Components::default();
        let row = u32::try_from(n / 15).unwrap();
        let mask = u8::try_from(n % 15 + 1).unwrap();
        assert!(c.add(row, mask));
        Link::Reads(c)
    };
    let first = shader.variant(reads(0));
    assert_eq!((first.stage(), first.hash()), (Stage::Mesh, 5));
    assert!(Arc::ptr_eq(&first, &shader.variant(reads(0))), "shared");
    assert!(!Arc::ptr_eq(&first, &shader.variant(reads(1))));
    for n in 2..MAX_VARIANTS {
        let _ = shader.variant(reads(n));
    }
    let past = shader.variant(reads(MAX_VARIANTS));
    assert!(
        !Arc::ptr_eq(&past, &shader.variant(reads(MAX_VARIANTS))),
        "past the ceiling, not kept"
    );
}
