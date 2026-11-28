//! A depth texture the title also writes through views, and its twin
//! (`crate::texture::twin`), on the real GPU: a depth clear reaches the
//! twin before a write through it, and a write through the twin reaches
//! the depth texture before a read of it.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DSV_DIMENSION_TEXTURE2D, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, ID3D12DescriptorHeap,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D16_UNORM;

use super::*;
use crate::xbox::layout::FLAG_DEPTH;
use crate::xbox::textures::{TextureStates, record, resource_transition};

/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`, as the title numbers it.
const FLAG_WRITTEN: u32 = 4;

/// 16-bit depth, as the title asks for its shadow maps.
const D16: u32 = 55;

/// A depth target view of `texture` in a heap of the test's.
fn depth_view(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    texture: &ID3D12Resource,
) -> (ID3D12DescriptorHeap, D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        NumDescriptors: 1,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        NodeMask: 0,
    };
    // SAFETY: a CPU descriptor heap on a live device.
    let heap: ID3D12DescriptorHeap =
        unsafe { device.CreateDescriptorHeap(&raw const desc) }.unwrap();
    // SAFETY: a plain query of a live heap.
    let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D16_UNORM,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    // SAFETY: a depth view of a live depth texture into the heap's slot.
    unsafe { device.CreateDepthStencilView(texture, Some(&raw const view), at) };
    (heap, at)
}

/// An upload buffer holding the twin's first subresource filled with
/// `value`, and its footprint.
fn filled(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    twin: &ID3D12Resource,
    value: u16,
) -> (ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT) {
    // SAFETY: a plain query of a live texture.
    let desc = unsafe { twin.GetDesc() };
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    // SAFETY: one footprint of a live texture's description.
    unsafe {
        device.GetCopyableFootprints(
            &raw const desc,
            0,
            1,
            0,
            Some(&raw mut footprint),
            None,
            None,
            Some(&raw mut total),
        );
    }
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let buffer_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a committed upload buffer on a live device.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const buffer_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &raw mut buffer,
        )
    }
    .unwrap();
    let buffer = buffer.unwrap();
    let mut mapped = core::ptr::null_mut();
    // SAFETY: maps a live upload buffer of `total` bytes.
    unsafe { buffer.Map(0, None, Some(&raw mut mapped)) }.unwrap();
    let words = usize::try_from(total / 2).unwrap();
    // SAFETY: the mapping holds `total` writable bytes.
    unsafe { core::slice::from_raw_parts_mut(mapped.cast::<u16>(), words) }.fill(value);
    // SAFETY: unmaps the mapping made above.
    unsafe { buffer.Unmap(0, None) };
    (buffer, footprint)
}

/// Records the copy of `buffer` at `footprint` into `texture`'s first
/// subresource, in the copy-destination state.
fn copy_in(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    buffer: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(texture.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(buffer.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    };
    // SAFETY: a copy between live resources in their copy states.
    unsafe { list.CopyTextureRegion(&raw const to, 0, 0, 0, &raw const from, None) };
    drop(core::mem::ManuallyDrop::into_inner(to.pResource));
    drop(core::mem::ManuallyDrop::into_inner(from.pResource));
}

/// The 16-bit values of `bytes`.
fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks(2)
        .map(|w| u16::from_le_bytes([w[0], w[1]]))
        .collect()
}

/// Submits `recording` on `queue` and waits for it.
fn run(queue: This, recording: crate::Recording) {
    // SAFETY: a live queue of the test's.
    let body = unsafe { crate::xbox::queue::body(queue) };
    let ticket = body.host().submit([recording]).unwrap();
    body.host().wait(ticket, Duration::from_secs(10)).unwrap();
}

/// Clears `host` to a quarter as a depth target, then moves it to be
/// written through its views, in one list on `queue`.
fn clear_then_write_through_views(queue: This, host: &std::sync::Arc<HostTexture>) {
    // SAFETY: a live queue of the test's.
    let gpu = unsafe { crate::xbox::queue::body(queue) }.device().gpu();
    let (_dsv_heap, dsv) = depth_view(gpu.device(), host.resource());
    let recording = gpu.recording().unwrap();
    let (list, stamp) = (recording.list().clone(), recording.stamp());
    let mut states = TextureStates::new();
    let depth = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    states.require(gpu, &list, stamp, host, depth).unwrap();
    // SAFETY: a depth view of a texture in the depth-write state.
    unsafe { list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.25, 0, None) };
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    states.require(gpu, &list, stamp, host, uav).unwrap();
    states.restore(&list);
    run(queue, recording);
}

/// Writes `value` all over `host`'s twin `twin` as a write through a view
/// would, then reads `host`, in one list on `queue`.
fn write_twin_then_read(
    queue: This,
    host: &std::sync::Arc<HostTexture>,
    twin: &ID3D12Resource,
    value: u16,
) {
    // SAFETY: a live queue of the test's.
    let gpu = unsafe { crate::xbox::queue::body(queue) }.device().gpu();
    let (upload, footprint) = filled(gpu.device(), twin, value);
    let recording = gpu.recording().unwrap();
    let (list, stamp) = (recording.list().clone(), recording.stamp());
    let mut states = TextureStates::new();
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    states.require(gpu, &list, stamp, host, uav).unwrap();
    let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
    record(&list, resource_transition(twin, uav, copy_dest));
    copy_in(&list, twin, &upload, footprint);
    record(&list, resource_transition(twin, copy_dest, uav));
    let read = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
    states.require(gpu, &list, stamp, host, read).unwrap();
    states.restore(&list);
    run(queue, recording);
}

#[test]
fn a_depth_texture_written_through_views_keeps_its_twin_the_same() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    // SAFETY: a live queue of the test's.
    let body = unsafe { crate::xbox::queue::body(queue) };
    let gpu = body.device().gpu();
    let before = gpu.texture_counts().tally();
    let errors = || body.device().host().debug_counts().map_or(0, |c| c.errors);
    let errors_before = errors();
    let title = texture_of(device, D16, FLAG_DEPTH | FLAG_WRITTEN);
    // SAFETY: a live resource of the test's.
    let key = unsafe { crate::xbox::resource::resource(title) }.key();
    let host = gpu.resources().texture(key).unwrap();
    assert!(host.wants_twin());
    assert_eq!(gpu.texture_counts().tally().twinned, before.twinned + 1);
    let (twin, made) = host.twin(gpu.device());
    let twin = twin.expect("a twin").resource().clone();
    assert!(made);
    // A depth clear, then a write through the twin: the twin gets it.
    clear_then_write_through_views(queue, &host);
    // SAFETY: a plain query of a live texture.
    let twin_desc = unsafe { twin.GetDesc() };
    let quarter = words(&read_resource(queue, &twin, &twin_desc));
    assert!(quarter.iter().all(|&w| w == 0x4000), "{:#x}", quarter[0]);
    // A write through the twin, then a read: the depth texture gets it.
    write_twin_then_read(queue, &host, &twin, 0x8000);
    let half = words(&read_back(queue, &host));
    assert!(half.iter().all(|&w| w == 0x8000), "{:#x}", half[0]);
    let made = gpu.texture_counts().tally().twins_made;
    assert_eq!(made, before.twins_made, "counted by views only");
    let errors = errors();
    assert_eq!(
        errors, errors_before,
        "no debug layer errors (with PVI_D3D12_DEBUG=1)"
    );
    drop(host);
    gpu.retire();
    for object in [list, allocator, fence, queue, title] {
        release(object, 1);
    }
    release(device, 1);
}
