//! The mesh count program on the real GPU (WARP when there is none):
//! records past the host's limits are zeroed, the others and the bytes
//! between them are left alone. Skipped without a device or DXC.

use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATES, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::*;
use crate::xbox::textures::{record as barrier, resource_transition};
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

fn buffer(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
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
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a committed buffer on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            state,
            None,
            &raw mut made,
        )
    }
    .unwrap();
    made.unwrap()
}

/// The words of mapped buffer `resource`, `len` long, handed to `with`.
fn mapped(resource: &ID3D12Resource, len: usize, with: impl FnOnce(&mut [u32])) {
    let mut at = core::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: len * 4,
    };
    // SAFETY: maps a live CPU-visible buffer of at least `len` words.
    unsafe { resource.Map(0, Some(&raw const all), Some(&raw mut at)) }.unwrap();
    // SAFETY: the mapping holds the buffer's words until unmapped below.
    with(unsafe { core::slice::from_raw_parts_mut(at.cast::<u32>(), len) });
    // SAFETY: unmaps the mapping made above.
    unsafe { resource.Unmap(0, None) };
}

#[test]
fn the_records_a_pass_checks_stay_inside_the_buffer_and_the_maximum() {
    assert_eq!(records(10, 12, 120), 10);
    assert_eq!(records(10, 12, 119), 9, "the tenth record ends past it");
    assert_eq!(
        records(10, 16, 12),
        1,
        "one record needs only its own bytes"
    );
    assert_eq!(records(10, 12, 11), 0);
    assert_eq!(records(10, 8, 1_000), 0, "a stride shorter than a record");
    assert_eq!(records(10, 14, 1_000), 0, "a stride of no whole words");
    assert_eq!(records(u32::MAX, 12, u64::MAX), MAX_RECORDS);
}

/// Records of 16 bytes: three counts and a word the pass must not touch.
const RECORDS: [[u32; 4]; 6] = [
    [1, 1, 1, 0xa1],
    [65_535, 64, 1, 0xa2],
    [65_536, 1, 1, 0xa3],
    [2_048, 2_048, 2, 0xa4],
    [0, 70_000, 9, 0xa5],
    [7, 3, 2, 0xa6],
];

/// The three buffers of a pass: the records' source, the records, the
/// read-back.
struct Buffers {
    source: ID3D12Resource,
    args: ID3D12Resource,
    back: ID3D12Resource,
}

fn buffers(device: &ID3D12Device, bytes: u64) -> Buffers {
    let none = D3D12_RESOURCE_FLAG_NONE;
    let unordered = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    Buffers {
        source: buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            bytes,
            none,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        ),
        args: buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            bytes,
            unordered,
            D3D12_RESOURCE_STATE_COMMON,
        ),
        back: buffer(
            device,
            D3D12_HEAP_TYPE_READBACK,
            bytes,
            none,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
    }
}

/// Runs the pass over [`RECORDS`] on `host` and reads them back.
fn checked(host: &HostDevice, counts: &MeshCounts) -> Vec<u32> {
    let words = RECORDS.len() * 4;
    let bytes = u64::try_from(words * 4).unwrap();
    let b = buffers(host.device(), bytes);
    mapped(&b.source, words, |w| {
        w.copy_from_slice(RECORDS.as_flattened());
    });
    let pool = CommandPool::new(host, 2).unwrap();
    let mut queue = Queue::new(host, &pool).unwrap();
    let recording = pool.acquire().unwrap();
    let list = recording.list().clone();
    // SAFETY: copies between two live buffers of `bytes` bytes in their
    // copy states (the destination promoted from common).
    unsafe { list.CopyBufferRegion(&b.args, 0, &b.source, 0, bytes) };
    let (copied, unordered, read) = (
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    barrier(&list, resource_transition(&b.args, copied, unordered));
    // SAFETY: a plain query of a live buffer.
    let address = unsafe { b.args.GetGPUVirtualAddress() };
    let count = records(u32::MAX, 16, bytes);
    assert_eq!(count, 6);
    counts.record(&list, address, count, 16);
    barrier(&list, resource_transition(&b.args, unordered, read));
    // SAFETY: as above, out to the readback buffer.
    unsafe { list.CopyBufferRegion(&b.back, 0, &b.args, 0, bytes) };
    let ticket = queue.submit([recording]).unwrap();
    queue.wait(ticket, Duration::from_secs(30)).unwrap();
    let mut out = vec![0u32; words];
    mapped(&b.back, words, |w| out.copy_from_slice(w));
    out
}

#[test]
fn records_past_the_hosts_limits_are_zeroed_and_the_rest_left_alone() {
    let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
        eprintln!("skipped: no D3D12 device");
        return;
    };
    let counts = match MeshCounts::new(host.device()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipped: {e}");
            return;
        }
    };
    let expected = [
        [1, 1, 1, 0xa1],
        [65_535, 64, 1, 0xa2],
        [0, 0, 0, 0xa3],
        [0, 0, 0, 0xa4],
        [0, 0, 0, 0xa5],
        [7, 3, 2, 0xa6],
    ];
    assert_eq!(checked(&host, &counts), expected.as_flattened());
}
