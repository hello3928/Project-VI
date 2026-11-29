//! Depth targets with stencil uploaded from title memory on the real GPU
//! (WARP when there is none), as wide as the title's 3840-texel targets:
//! each plane of the host texture is detiled from its own plane of the
//! console layout, on the CPU and by the GPU pass, and the console's
//! 16-bit depth arrives as 32-bit floats.

use vi_formats::Layout;

use super::*;
use crate::widen::Widening;
use crate::xbox::layout::{FLAG_DEPTH, KIB_64, footprint};

/// As wide as the title's depth targets, whose rows the host once held
/// at half their console width.
const DEPTH_WIDTH: u32 = 3840;
const DEPTH_HEIGHT: u32 = 64;

/// A depth target of the title's of `format`.
fn depth_desc(format: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: 3,
        width: u64::from(DEPTH_WIDTH),
        height: DEPTH_HEIGHT,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        flags: FLAG_DEPTH,
        ..ResourceDesc::default()
    }
}

/// A committed depth target of `format`.
fn committed_depth(device: This, format: u32) -> This {
    let heap = [1u32, 0, 0, 0, 0];
    let desc = depth_desc(format);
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

/// A depth target of `format` placed at `offset` of `heap`.
fn placed_depth(device: This, heap: This, offset: u64, format: u32) -> This {
    let desc = depth_desc(format);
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

/// The depth and stencil planes of `format`'s layout: written into the
/// title memory at `address` from patterns of our own, which are
/// returned as packed rows (depth, then stencil).
fn fill_planes(address: u64, format: u32, depth_bytes: u32) -> (Vec<u8>, Vec<u8>) {
    let f = footprint(&depth_desc(format)).unwrap();
    let depth = Layout::new(&f.surface.unwrap()).unwrap();
    let plane = f.stencil.unwrap();
    let stencil = Layout::new(&plane.surface).unwrap();
    let texels = DEPTH_WIDTH * DEPTH_HEIGHT;
    let depth_pattern: Vec<u8> = (0..texels)
        .flat_map(|i| {
            let value = i % 50_000;
            if depth_bytes == 2 {
                u16::try_from(value).unwrap().to_le_bytes().to_vec()
            } else {
                // Depth values of [0, 1], as floats or 24-bit UNORM.
                let float = f32::from(u16::try_from(value).unwrap()) / 50_000.0;
                let bits = if format == 20 {
                    float.to_bits()
                } else {
                    value * 300
                };
                bits.to_le_bytes().to_vec()
            }
        })
        .collect();
    let stencil_pattern: Vec<u8> = (0..texels)
        .map(|i| u8::try_from(i * 7 % 251).unwrap())
        .collect();
    let tiled =
        crate::xbox::resource::tests::title_bytes(address, usize::try_from(f.size).unwrap());
    tiled.fill(0xcd);
    depth.tile_surface(tiled, &depth_pattern).unwrap();
    let at = usize::try_from(plane.offset).unwrap();
    stencil
        .tile_surface(&mut tiled[at..], &stencil_pattern)
        .unwrap();
    (depth_pattern, stencil_pattern)
}

/// Subresource `index` of `texture`, read back through `queue` as packed
/// rows.
fn read_subresource(queue: This, texture: &HostTexture, index: u32) -> Vec<u8> {
    // SAFETY: a live queue of the test's.
    let body = unsafe { crate::xbox::queue::body(queue) };
    let gpu = body.device().gpu();
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut total, mut row_bytes, mut rows) = (0u64, 0u64, 0u32);
    // SAFETY: one footprint of a live texture's description.
    unsafe {
        gpu.device().GetCopyableFootprints(
            texture.desc(),
            index,
            1,
            0,
            Some(&raw mut footprint),
            Some(&raw mut rows),
            Some(&raw mut row_bytes),
            Some(&raw mut total),
        );
    }
    let buffer = readback(gpu.device(), total);
    let mut recording = gpu.recording().unwrap();
    let list = recording.list().clone();
    let common = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON;
    let to = |a, b| {
        crate::xbox::textures::record(
            &list,
            crate::xbox::textures::resource_transition(texture.resource(), a, b),
        );
    };
    to(common, D3D12_RESOURCE_STATE_COPY_SOURCE);
    recording.command(
        crate::CommandKind::Copy,
        crate::ShaderHashes::default(),
        |l| copy_subresource(l, texture.resource(), &buffer, index, footprint),
    );
    to(D3D12_RESOURCE_STATE_COPY_SOURCE, common);
    let ticket = body.host().submit([recording]).unwrap();
    body.host().wait(ticket, Duration::from_secs(10)).unwrap();
    let mut mapped = core::ptr::null_mut();
    // SAFETY: maps a live readback buffer the GPU has finished writing.
    unsafe { buffer.Map(0, None, Some(&raw mut mapped)) }.unwrap();
    let pitch = footprint.Footprint.RowPitch as usize;
    let mut packed = Vec::new();
    for y in 0..rows as usize {
        // SAFETY: rows of the mapped buffer, inside its size.
        let line = unsafe {
            core::slice::from_raw_parts(
                mapped.cast::<u8>().wrapping_add(y * pitch),
                usize::try_from(row_bytes).unwrap(),
            )
        };
        packed.extend_from_slice(line);
    }
    // SAFETY: unmaps the mapping made above.
    unsafe { buffer.Unmap(0, None) };
    packed
}

/// Records the copy of subresource `index` of `texture` into `buffer` at
/// `footprint`.
fn copy_subresource(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    buffer: &ID3D12Resource,
    index: u32,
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
            SubresourceIndex: index,
        },
    };
    // SAFETY: a copy between live resources in their copy states.
    unsafe { list.CopyTextureRegion(&raw const to, 0, 0, 0, &raw const from, None) };
    drop(core::mem::ManuallyDrop::into_inner(to.pResource));
    drop(core::mem::ManuallyDrop::into_inner(from.pResource));
}

/// `words`, packed 4-byte words, each masked with `mask`.
fn masked(words: &[u8], mask: u32) -> Vec<u32> {
    words
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w) & mask)
        .collect()
}

/// Checks both planes of `host` read back through `queue` against the
/// patterns; 24-bit depth is compared in its 24 bits.
fn assert_planes(queue: This, host: &HostTexture, format: u32, planes: &(Vec<u8>, Vec<u8>)) {
    let mask = if format == 45 { 0x00ff_ffff } else { u32::MAX };
    let depth = read_subresource(queue, host, 0);
    assert_eq!(
        masked(&depth, mask),
        masked(&planes.0, mask),
        "format {format}: the depth plane"
    );
    assert_eq!(
        read_subresource(queue, host, 1),
        planes.1,
        "format {format}: the stencil plane"
    );
}

#[test]
fn a_depth_target_with_stencil_is_uploaded_plane_by_plane() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    // SAFETY: a live queue of the test's.
    let gpu = unsafe { crate::xbox::queue::body(queue) }.device().gpu();
    // 32-bit float depth with stencil, as the title's targets; 24-bit.
    for format in [20, 45] {
        let title = committed_depth(device, format);
        // SAFETY: a live resource of the test's.
        let body = unsafe { crate::xbox::resource::resource(title) };
        let host = gpu.resources().texture(body.key()).unwrap();
        let planes = fill_planes(body.address(), format, 4);
        use_once(queue, &host);
        assert_planes(queue, &host, format, &planes);
        drop(host);
        release(title, 1);
    }
    for object in [list, allocator, fence, queue] {
        release(object, 1);
    }
    release(device, 1);
}

#[test]
fn a_depth_target_beside_a_buffer_is_uploaded_by_the_gpu_pass_plane_by_plane() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let bytes = footprint(&depth_desc(20)).unwrap().size;
    let heap = crate::xbox::resource::tests::heap_of_pages(device, 1 + bytes / KIB_64);
    let (made, buffer) = crate::xbox::resource::tests::place(device, heap, 0);
    assert_eq!(made, S_OK);
    let title = placed_depth(device, heap, KIB_64, 20);
    // SAFETY: a live resource of the test's.
    let body = unsafe { crate::xbox::resource::resource(title) };
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    // SAFETY: as above.
    let gpu = unsafe { crate::xbox::queue::body(queue) }.device().gpu();
    let host = gpu.resources().texture(body.key()).unwrap();
    let planes = fill_planes(body.address(), 20, 4);
    let before = gpu.detiled_on_gpu();
    use_once(queue, &host);
    if gpu.detiled_on_gpu() == before {
        eprintln!("skipped: no DXC for the detiling pass");
    } else {
        assert_planes(queue, &host, 20, &planes);
    }
    drop(host);
    for object in [list, allocator, fence, queue, title, buffer, heap] {
        release(object, 1);
    }
    release(device, 1);
}

#[test]
fn the_consoles_16_bit_depth_is_uploaded_as_32_bit_floats_beside_its_stencil() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    // SAFETY: a live queue of the test's.
    let gpu = unsafe { crate::xbox::queue::body(queue) }.device().gpu();
    let title = committed_depth(device, 118);
    // SAFETY: a live resource of the test's.
    let body = unsafe { crate::xbox::resource::resource(title) };
    let host = gpu.resources().texture(body.key()).unwrap();
    assert!(host.is_wider(), "held as 32-bit float depth");
    let (narrow, stencil) = fill_planes(body.address(), 118, 2);
    let texels = usize::try_from(DEPTH_WIDTH * DEPTH_HEIGHT).unwrap();
    let mut wide = narrow.clone();
    wide.resize(texels * 4, 0);
    Widening::Depth16.widen_row(&mut wide, texels);
    use_once(queue, &host);
    assert_planes(queue, &host, 118, &(wide, stencil));
    drop(host);
    release(title, 1);
    for object in [list, allocator, fence, queue] {
        release(object, 1);
    }
    release(device, 1);
}
