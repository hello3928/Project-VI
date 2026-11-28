//! A translated program bound by the contract end to end, on the real GPU
//! (WARP when there is none): the title's root arguments and descriptor
//! heap reach the program as user data, a view through the view slot
//! table, and title memory through the page table. The program is HLSL of
//! our own (`crate::xbox::test_programs`); the test skips without DXC (or
//! without a device).

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{ID3D12DescriptorHeap, ID3D12PipelineState};
use windows::core::GUID;

use crate::xbox::object::{Hresult, S_OK, This};
use crate::xbox::pipeline::{Bytecode, ComputeHead};
use crate::xbox::resource::tests::{committed_buffer, title_bytes, wait_fence};
use crate::xbox::test_programs::{BIND_PROGRAM, installed};
use crate::xbox::testing::{Status, device, iid, method, release, serial};

type CreateCompute =
    extern "system" fn(This, *const ComputeHead, *const GUID, *mut This) -> Hresult;
type CreateHeap = extern "system" fn(This, *const [u32; 4], *const GUID, *mut This) -> Hresult;
type Start = extern "system" fn(This) -> u64;
type CreateUav = extern "system" fn(This, This, This, *const [u32; 10], u64);
type SetHeaps = extern "system" fn(This, u32, *const This);
type SetPipeline = extern "system" fn(This, This);
type SetTable = extern "system" fn(This, u32, u64);
type SetConstant = extern "system" fn(This, u32, u32, u32);
type SetAddress = extern "system" fn(This, u32, u64);
type Dispatch = extern "system" fn(This, u32, u32, u32);
type Execute = extern "system" fn(This, u32, *const This);
type Signal = extern "system" fn(This, This, u64) -> Hresult;

/// The pipeline of [`BIND_PROGRAM`] on `device`.
fn pipeline(device: This) -> This {
    compute_pipeline(device, BIND_PROGRAM)
}

/// A compute pipeline of the test program `program` on `device`.
pub(super) fn compute_pipeline(device: This, program: &'static [u8]) -> This {
    let desc = ComputeHead::new(Bytecode::of(program));
    let mut out = core::ptr::null_mut();
    let create = method::<CreateCompute>(device, 0x58);
    assert_eq!(
        create(
            device,
            &raw const desc,
            &iid::<ID3D12PipelineState>(),
            &raw mut out
        ),
        S_OK
    );
    out
}

/// A shader-visible view heap of 16 descriptors on `device`, and its start.
pub(crate) fn view_heap(device: This) -> (This, u64) {
    let desc = [0u32, 16, 1, 0];
    let mut heap = core::ptr::null_mut();
    let create = method::<CreateHeap>(device, 0x70);
    let made = create(
        device,
        &raw const desc,
        &iid::<ID3D12DescriptorHeap>(),
        &raw mut heap,
    );
    assert_eq!(made, S_OK);
    (heap, method::<Start>(heap, 0x50)(heap))
}

/// Waits, at most ten seconds, until the pipeline at `this` is ready.
pub(super) fn ready(this: This) {
    let deadline = Instant::now() + Duration::from_secs(10);
    // SAFETY: a live pipeline of the test's.
    while unsafe { crate::xbox::pipeline::request(this) }.is_err() {
        assert!(Instant::now() < deadline, "the pipeline was made");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn a_program_reads_root_arguments_views_and_title_memory_by_the_contract() {
    let _serial = serial();
    if !installed() {
        return;
    }
    let Some(device) = device() else {
        return;
    };
    let (viewed, written) = (committed_buffer(device, 256), committed_buffer(device, 256));
    // SAFETY: live resources of the test's.
    let viewed_at = unsafe { crate::xbox::resource::resource(viewed) }.address();
    // SAFETY: as above.
    let written_at = unsafe { crate::xbox::resource::resource(written) }.address();
    title_bytes(viewed_at, 256).fill(0);
    title_bytes(written_at, 256).fill(0);
    let (heap, start) = view_heap(device);
    let raw_view = [39u32, 1, 0, 0, 64, 0, 0, 0, 1, 0];
    let create_uav = method::<CreateUav>(device, 0x98);
    create_uav(
        device,
        viewed,
        core::ptr::null_mut(),
        &raw const raw_view,
        start + 2 * 32,
    );
    let pipeline = pipeline(device);
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    let record = || {
        method::<SetHeaps>(list, 0x100)(list, 1, &raw const heap);
        method::<SetPipeline>(list, 0xc8)(list, pipeline);
        method::<SetTable>(list, 0x118)(list, 0, start + 2 * 32);
        method::<SetConstant>(list, 0x128)(list, 1, 0x00C0_FFEE, 0);
        method::<SetAddress>(list, 0x168)(list, 2, written_at + 16);
        method::<Dispatch>(list, 0x70)(list, 1, 1, 1);
    };
    record();
    ready(pipeline);
    record();
    assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
    wait_fence(fence, 1);
    let word = |at: u64| u32::from_le_bytes(title_bytes(at, 4).try_into().unwrap());
    assert_eq!(
        word(viewed_at),
        0x00C0_FFEE,
        "through the written-view slot table (t5)"
    );
    assert_eq!(word(written_at + 16), 0x00C0_FFEF, "through the page table");
    assert_eq!(word(written_at), 0, "nothing else written");
    for object in [
        list, allocator, queue, fence, pipeline, heap, viewed, written,
    ] {
        release(object, 1);
    }
    release(device, 1);
}
