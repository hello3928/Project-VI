use super::*;
use crate::xbox::object::{Hresult, S_OK};
use crate::xbox::present::tests::texture;
use crate::xbox::resource::tests::{committed_buffer, title_bytes, wait_fence};
use crate::xbox::testing::{Status, device, method, release, serial};

type Copy = extern "system" fn(
    This,
    *const CopyLocation,
    u32,
    u32,
    u32,
    *const CopyLocation,
    *const D3D12_BOX,
);
type CopyResource = extern "system" fn(This, This, This);
type Execute = extern "system" fn(This, u32, *const This);
type Signal = extern "system" fn(This, This, u64) -> Hresult;

#[test]
fn footprints_are_taken_only_as_d3d12_takes_them() {
    let rows = |offset, pitch, rows| footprint(offset, 28, 64, rows, pitch);
    assert!(footprint_fits(&rows(0, 256, 32), 256 * 32));
    assert!(footprint_fits(&rows(512, 256, 2), 1024));
    assert!(!footprint_fits(&rows(512, 256, 3), 1024), "past the buffer");
    assert!(
        !footprint_fits(&rows(16, 256, 1), 4096),
        "offset not aligned"
    );
    assert!(!footprint_fits(&rows(0, 200, 1), 4096), "rows not aligned");
    assert!(
        !footprint_fits(&rows(u64::MAX - 511, 256, 4), u64::MAX),
        "overflow"
    );
    assert!(format_matches(28, 28, 28, 28));
    assert!(
        format_matches(29, 27, 29, 28),
        "an sRGB texture held typeless"
    );
    assert!(!format_matches(28, 2, 2, 2));
}

/// The location of `resource`'s placed footprint `rows`.
fn placed(resource: This, rows: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> CopyLocation {
    CopyLocation {
        resource,
        kind: FOOTPRINT,
        footprint: rows,
    }
}

/// The location of subresource 0 of texture `resource`.
fn whole(resource: This) -> CopyLocation {
    CopyLocation {
        resource,
        kind: 0,
        footprint: footprint(0, 0, 0, 0, 0),
    }
}

#[test]
fn rows_copied_into_a_texture_whole_to_another_and_back_out_arrive_unchanged() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    // A 64 x 32 RGBA8 texture: rows of 256 bytes, the pitch D3D12 asks.
    let (pitch, rows) = (256_u32, 32_u32);
    let bytes = u64::from(pitch * rows);
    let (source, read) = (
        committed_buffer(device, bytes),
        committed_buffer(device, bytes),
    );
    // SAFETY: live resources of the test's.
    let from_at = unsafe { resource::resource(source) }.address();
    // SAFETY: as above.
    let to_at = unsafe { resource::resource(read) }.address();
    let len = usize::try_from(bytes).unwrap();
    for (i, byte) in title_bytes(from_at, len).iter_mut().enumerate() {
        *byte = u8::try_from(i * 7 % 251).unwrap();
    }
    title_bytes(to_at, len).fill(0);
    let (target, second) = (texture(device, 0), texture(device, 0));
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    let copy = method::<Copy>(list, 0x2a8);
    let rows_at = |buffer| placed(buffer, footprint(0, 28, 64, rows, pitch));
    let none = core::ptr::null();
    let (into, out) = (rows_at(source), whole(target));
    copy(list, &raw const out, 0, 0, 0, &raw const into, none);
    // The whole texture to the second, then the second's rows out.
    method::<CopyResource>(list, 0x88)(list, second, target);
    let (back, from) = (rows_at(read), whole(second));
    copy(list, &raw const back, 0, 0, 0, &raw const from, none);
    assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
    wait_fence(fence, 1);
    assert_eq!(title_bytes(to_at, len), title_bytes(from_at, len));
    for object in [list, allocator, fence, queue, target, second, source, read] {
        release(object, 1);
    }
    release(device, 1);
}

#[test]
fn a_copy_the_host_refuses_is_dropped_and_the_list_still_runs() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let source = committed_buffer(device, 4096);
    let target = texture(device, 0);
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    let copy = method::<Copy>(list, 0x80);
    let none = core::ptr::null();
    // Rows of 200 bytes: D3D12 removes the device for such a footprint.
    let (bad, out) = (placed(source, footprint(0, 28, 50, 4, 200)), whole(target));
    copy(list, &raw const out, 0, 0, 0, &raw const bad, none);
    let (buffers, other) = (
        placed(source, footprint(0, 28, 64, 1, 256)),
        placed(source, footprint(512, 28, 64, 1, 256)),
    );
    copy(list, &raw const buffers, 0, 0, 0, &raw const other, none);
    assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
    wait_fence(fence, 1);
    for object in [list, allocator, fence, queue, target, source] {
        release(object, 1);
    }
    release(device, 1);
}

#[test]
fn title_memory_is_copied_between_buffers_in_list_order() {
    type CopyMemory = extern "system" fn(This, u64, u64, u64, u32);
    type Hint = extern "system" fn(This, u64, u64) -> u64;
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let (source, target) = (
        committed_buffer(device, 4096),
        committed_buffer(device, 4096),
    );
    // SAFETY: live resources of the test's.
    let from = unsafe { resource::resource(source) }.address();
    // SAFETY: as above.
    let to = unsafe { resource::resource(target) }.address();
    for (i, byte) in title_bytes(from, 4096).iter_mut().enumerate() {
        *byte = u8::try_from(i % 253).unwrap();
    }
    title_bytes(to, 4096).fill(0);
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    assert_eq!(method::<Hint>(list, 0x328)(list, 2, 1), 0);
    let copy = method::<CopyMemory>(list, 0x1f0);
    copy(list, to + 64, from + 16, 1000, 0);
    // Past the target: dropped.
    copy(list, to + 4000, from, 1 << 20, 0);
    assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
    wait_fence(fence, 1);
    assert_eq!(title_bytes(to + 64, 1000), title_bytes(from + 16, 1000));
    assert_eq!(title_bytes(to, 64), [0; 64], "nothing before");
    assert!(
        title_bytes(to + 4000, 96).iter().all(|&b| b == 0),
        "nothing past"
    );
    for object in [list, allocator, fence, queue, source, target] {
        release(object, 1);
    }
    release(device, 1);
}

#[test]
fn whole_copies_take_other_uses_and_formats_of_one_group_but_not_other_shapes() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    let desc = |format: i32, width: u64| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: width,
        Height: 1440,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT(format),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let target = D3D12_RESOURCE_DESC {
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..desc(28, 2560)
    };
    let written = D3D12_RESOURCE_DESC {
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..desc(27, 2560)
    };
    assert!(
        whole_copy_takes(&written, &target),
        "typeless from UNORM, other uses"
    );
    assert!(
        whole_copy_takes(&desc(29, 2560), &desc(28, 2560)),
        "sRGB from UNORM"
    );
    assert!(
        whole_copy_takes(&desc(91, 2560), &desc(87, 2560)),
        "BGRA sRGB from UNORM"
    );
    assert!(
        !whole_copy_takes(&desc(87, 2560), &desc(28, 2560)),
        "BGRA from RGBA"
    );
    assert!(
        !whole_copy_takes(&desc(28, 2560), &desc(28, 1280)),
        "another size"
    );
    assert!(
        !whole_copy_takes(&desc(24, 2560), &desc(28, 2560)),
        "another group"
    );
    assert!(
        !whole_copy_takes(&desc(26, 2560), &desc(24, 2560)),
        "R11G11B10 alone"
    );
}
