//! Buffer states on the real GPU (WARP when there is none): a buffer a
//! copy wrote is read by the next command of the list in the state that
//! command needs, and a list past its ceiling still moves each buffer and
//! back. Skipped without a device.

use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::*;
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

/// Bytes each test buffer holds.
const BYTES: u64 = 256;

fn buffer(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: BYTES,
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

/// The bytes of mapped buffer `resource`, handed to `with`.
fn mapped(resource: &ID3D12Resource, with: impl FnOnce(&mut [u8])) {
    let len = usize::try_from(BYTES).unwrap();
    let mut at = core::ptr::null_mut();
    let all = D3D12_RANGE { Begin: 0, End: len };
    // SAFETY: maps a live CPU-visible buffer of `BYTES` bytes.
    unsafe { resource.Map(0, Some(&raw const all), Some(&raw mut at)) }.unwrap();
    // SAFETY: the mapping holds the buffer's bytes until unmapped below.
    with(unsafe { core::slice::from_raw_parts_mut(at.cast::<u8>(), len) });
    // SAFETY: unmaps the mapping made above.
    unsafe { resource.Unmap(0, None) };
}

fn setup() -> Option<(HostDevice, CommandPool)> {
    let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
        eprintln!("skipped: no D3D12 device");
        return None;
    };
    let pool = CommandPool::new(&host, 2).unwrap();
    Some((host, pool))
}

/// Copies `BYTES` from `from` to `to` on `list`.
fn copy(list: &ID3D12GraphicsCommandList, to: &ID3D12Resource, from: &ID3D12Resource) {
    // SAFETY: a copy between two live buffers of `BYTES` bytes in their
    // copy states, on an open list.
    unsafe { list.CopyBufferRegion(to, 0, from, 0, BYTES) };
}

#[test]
fn a_buffer_a_copy_wrote_is_read_in_the_state_the_next_command_needs() {
    let Some((host, pool)) = setup() else {
        return;
    };
    let device = host.device();
    let source = buffer(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let middle = buffer(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    let back = buffer(
        device,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    mapped(&source, |b| {
        for (i, byte) in b.iter_mut().enumerate() {
            *byte = u8::try_from(i % 251).unwrap();
        }
    });
    let mut queue = Queue::new(&host, &pool).unwrap();
    let recording = pool.acquire().unwrap();
    let list = recording.list().clone();
    let mut states = BufferStates::default();
    states
        .require(&list, &middle, D3D12_RESOURCE_STATE_COPY_DEST)
        .record(&list);
    copy(&list, &middle, &source);
    states
        .require(&list, &middle, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)
        .record(&list);
    states
        .require(&list, &middle, D3D12_RESOURCE_STATE_COPY_SOURCE)
        .record(&list);
    assert_eq!(states.held(), 1, "one buffer, held once");
    copy(&list, &back, &middle);
    states.settle(&list);
    assert_eq!(states.held(), 0, "settled to common and forgotten");
    let ticket = queue.submit([recording]).unwrap();
    queue.wait(ticket, Duration::from_secs(30)).unwrap();
    mapped(&back, |b| {
        assert!(
            b.iter()
                .enumerate()
                .all(|(i, &byte)| usize::from(byte) == i % 251),
            "the copy reached the read after it"
        );
    });
}

#[test]
fn past_the_ceiling_each_buffer_is_moved_and_moved_back_around_its_command() {
    let Some((host, pool)) = setup() else {
        return;
    };
    let device = host.device();
    let source = buffer(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let back = buffer(
        device,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let many: Vec<ID3D12Resource> = (0..=MAX_LIST_BUFFER_STATES)
        .map(|_| buffer(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON))
        .collect();
    mapped(&source, |b| b.fill(0x5a));
    let mut queue = Queue::new(&host, &pool).unwrap();
    let recording = pool.acquire().unwrap();
    let list = recording.list().clone();
    let mut states = BufferStates::default();
    for to in &many {
        let after = states.require(&list, to, D3D12_RESOURCE_STATE_COPY_DEST);
        copy(&list, to, &source);
        after.record(&list);
    }
    assert_eq!(states.held(), MAX_LIST_BUFFER_STATES);
    assert_eq!(states.overflowed(), 1, "the last one found no entry");
    let final_one = many.last().unwrap();
    let after = states.require(&list, final_one, D3D12_RESOURCE_STATE_COPY_SOURCE);
    copy(&list, &back, final_one);
    after.record(&list);
    states.settle(&list);
    states.clear();
    assert_eq!(states.held(), 0);
    let ticket = queue.submit([recording]).unwrap();
    queue.wait(ticket, Duration::from_secs(30)).unwrap();
    mapped(&back, |b| assert!(b.iter().all(|&byte| byte == 0x5a)));
}
