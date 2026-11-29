//! The performance panel: its texels in each swap chain format, where it
//! goes, its scale, and the copy into a back buffer on the real GPU (WARP
//! when there is none).

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_TEXTURE_LAYOUT_UNKNOWN,
};

use super::*;
use crate::xbox::textures::{record as barrier, resource_transition};
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

#[test]
fn a_line_keeps_what_fits_and_drops_the_rest() {
    use core::fmt::Write as _;
    let mut l = Line::new();
    l.write_str(&"0123456789".repeat(6)).unwrap();
    assert_eq!(l.as_bytes().len(), MAX_CHARS);
}

/// One panel pixel converted to `texels`.
fn one(pixel: u32, texels: Texels) -> Vec<u8> {
    let place = Placement::new((1, 1), (1920, 1080), texels).unwrap();
    let mut out = vec![0_u8; usize::try_from(place.pitch).unwrap()];
    convert(&[pixel], 1, (place, texels), &half_table(), &mut out);
    out.truncate(usize::try_from(texels.bytes()).unwrap());
    out
}

#[test]
fn each_format_holds_the_panel_s_colours_opaque() {
    let orange = 0x00f5_9a42;
    assert_eq!(one(orange, Texels::Rgba8), [0xf5, 0x9a, 0x42, 0xff]);
    assert_eq!(one(orange, Texels::Bgra8), [0x42, 0x9a, 0xf5, 0xff]);
    let ten = u32::from_le_bytes(one(0x00ff_ffff, Texels::Rgb10).try_into().unwrap());
    assert_eq!(ten, u32::MAX, "white is every bit, alpha included");
    let half_words = u64::from_le_bytes(one(0x00ff_ffff, Texels::Half).try_into().unwrap());
    assert_eq!(
        half_words, 0x3c00_3c00_3c00_3c00,
        "white is 1.0 in every channel"
    );
    assert!(Texels::of(DXGI_FORMAT_UNKNOWN).is_none());
}

#[test]
fn half_floats_of_the_unit_range() {
    assert_eq!(half(1.0), 0x3c00);
    assert_eq!(half(0.5), 0x3800);
    assert_eq!(half(0.0), 0);
    assert_eq!(half(2.0), 0x3c00, "clamped to 1");
}

#[test]
fn the_panel_scales_with_the_frame_and_is_cut_to_fit() {
    assert_eq!(quarters(1080), 4);
    assert_eq!(quarters(2160), 8);
    assert_eq!(quarters(32), crate::xbox::overlay_panel::MIN_QUARTERS);
    let panel = panel_size(8);
    let big = Placement::new(panel, (3840, 2160), Texels::Rgba8).unwrap();
    assert_eq!((big.width, big.height, big.at), (panel.0, panel.1, 24));
    assert_eq!(big.pitch % 256, 0);
    let small = Placement::new(panel, (64, 32), Texels::Rgba8).unwrap();
    assert_eq!((small.width, small.height), (55, 23));
    assert!(Placement::new(panel, (2, 2), Texels::Rgba8).is_none());
}

#[test]
fn every_placement_fits_a_slot() {
    for texels in [Texels::Rgba8, Texels::Half] {
        let p = Placement::new(panel_size(MAX_QUARTERS), (7680, 4320), texels).unwrap();
        assert!(u64::from(p.pitch) * u64::from(p.height) <= SLOT_BYTES);
    }
}

fn device() -> Option<HostDevice> {
    HostDevice::new(AdapterChoice::Hardware)
        .or_else(|_| HostDevice::new(AdapterChoice::Warp))
        .ok()
}

/// A 2D RGBA8 texture of `size` in the copy destination state.
fn back_buffer(device: &ID3D12Device, size: (u32, u32)) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size.0),
        Height: size.1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: a committed texture on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut texture,
        )
    }
    .unwrap();
    texture.unwrap()
}

/// A readback buffer of `bytes`.
fn readback(device: &ID3D12Device, bytes: u64) -> ID3D12Resource {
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
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: as above.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut buffer,
        )
    }
    .unwrap();
    buffer.unwrap()
}

/// Records the copy of all of `texture` (RGBA8, `size`) into `to`, rows
/// `pitch` apart.
fn copy_out(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    to: &ID3D12Resource,
    size: (u32, u32),
    pitch: u32,
) {
    let dst = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(to.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    Width: size.0,
                    Height: size.1,
                    Depth: 1,
                    RowPitch: pitch,
                },
            },
        },
    };
    let src = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(texture.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    // SAFETY: copies a live texture into a readback buffer large enough
    // for its footprint, both in their copy states, on an open list.
    unsafe { list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None) };
    drop(core::mem::ManuallyDrop::into_inner(dst.pResource));
    drop(core::mem::ManuallyDrop::into_inner(src.pResource));
}

#[test]
fn the_panel_lands_in_the_back_buffer_corner_as_rasterized() {
    let Some(host) = device() else {
        eprintln!("skipped: no device");
        return;
    };
    let size = (1920, 1080);
    let device = host.device();
    let back = back_buffer(device, size);
    let pitch = (size.0 * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let out = readback(device, u64::from(pitch) * u64::from(size.1));
    let pool = CommandPool::new(&host, 2).unwrap();
    let mut queue = Queue::new(&host, &pool).unwrap();
    let mut overlay = Overlay::new(device).unwrap();
    let recording = pool.acquire().unwrap();
    let list = recording.list().clone();
    let shape = (size, DXGI_FORMAT_R8G8B8A8_UNORM);
    overlay.record(
        &list,
        &back,
        shape,
        (Instant::now(), queue.completed(), [1, 2, 3]),
    );
    barrier(
        &list,
        resource_transition(
            &back,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
    );
    copy_out(&list, &back, &out, size, pitch);
    let ticket = queue.submit([recording]).unwrap();
    overlay.submitted(ticket.value());
    queue.wait(ticket, Duration::from_secs(10)).unwrap();

    let panel = overlay.panel.as_ref().unwrap();
    let place = Placement::new(panel.size(), size, Texels::Rgba8).unwrap();
    let mut expected = vec![0_u8; usize::try_from(SLOT_BYTES).unwrap()];
    convert(
        panel.pixels(),
        panel.size().0,
        (place, Texels::Rgba8),
        &overlay.halves,
        &mut expected,
    );
    let bytes = usize::try_from(u64::from(pitch) * u64::from(size.1)).unwrap();
    let mut mapped: *mut core::ffi::c_void = core::ptr::null_mut();
    // SAFETY: maps a live readback buffer whose copy has completed.
    unsafe { out.Map(0, None, Some(&raw mut mapped)) }.unwrap();
    // SAFETY: the mapping is `bytes` long while mapped.
    let got = unsafe { core::slice::from_raw_parts(mapped.cast::<u8>(), bytes) };
    let row = usize::try_from(place.width * 4).unwrap();
    for y in 0..place.height {
        let at = usize::try_from((place.at + y) * pitch + place.at * 4).unwrap();
        let want = usize::try_from(y * place.pitch).unwrap();
        assert_eq!(&got[at..at + row], &expected[want..want + row], "row {y}");
    }
    // SAFETY: unmaps the mapping made above.
    unsafe { out.Unmap(0, None) };
}

#[test]
fn slots_are_reused_written_only_when_free_and_shared_when_unchanged() {
    let Some(host) = device() else {
        eprintln!("skipped: no device");
        return;
    };
    let device = host.device();
    let mut overlay = Overlay::new(device).unwrap();
    overlay.panel = Some(Panel::new(4).unwrap());
    let palette = Texels::Rgba8;
    let place = Placement::new(panel_size(4), (1920, 1080), palette).unwrap();
    let first = overlay.slot_for((1, place, palette), 0);
    assert_eq!(first, Some(0));
    overlay.pending = first;
    overlay.submitted(5);
    assert_eq!(
        overlay.slot_for((1, place, palette), 0),
        Some(0),
        "unchanged: no write"
    );
    for slot in &mut overlay.slots {
        slot.read_by = 9;
    }
    assert_eq!(
        overlay.slot_for((2, place, palette), 3),
        Some(0),
        "nothing free: the newest picture is copied again"
    );
    assert_eq!(
        overlay.slots[0].held.map(|h| h.0),
        Some(1),
        "and not written"
    );
    assert_eq!(
        overlay.slot_for((2, place, palette), 9),
        Some(1),
        "free at fence 9"
    );
    assert_eq!(overlay.slots[1].held.map(|h| h.0), Some(2));
}
