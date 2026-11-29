//! The performance panel: its colours in each swap chain format, where
//! it goes, its scaling, and the copy into a back buffer on the real GPU
//! (WARP when there is none).

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_TEXTURE_LAYOUT_UNKNOWN,
};

use super::*;
use crate::xbox::overlay_panel::Colour;
use crate::xbox::textures::{record as barrier, resource_transition};
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

#[test]
fn a_line_keeps_what_fits_and_drops_the_rest() {
    use core::fmt::Write as _;
    let mut l = Line::new();
    l.write_str("0123456789012345678901234567890123456789")
        .unwrap();
    assert_eq!(l.as_bytes().len(), MAX_CHARS);
}

#[test]
fn each_format_holds_white_and_the_background_opaque() {
    let white = Colour::White as usize;
    let back = Colour::Back as usize;
    let Some(Palette::Four(rgba)) = Palette::of(DXGI_FORMAT_R8G8B8A8_UNORM) else {
        panic!("RGBA8 has a palette")
    };
    assert_eq!(rgba[white], 0xfff2_f2f2);
    assert_eq!(rgba[back] >> 24, 0xff);
    let Some(Palette::Four(bgra)) = Palette::of(DXGI_FORMAT_B8G8R8A8_UNORM) else {
        panic!("BGRA8 has a palette")
    };
    let gpu = Colour::Gpu as usize;
    assert_eq!(bgra[gpu] & 0xff, u32::from(RGB[gpu][2]), "blue first");
    let Some(Palette::Four(ten)) = Palette::of(DXGI_FORMAT_R10G10B10A2_UNORM) else {
        panic!("10-bit has a palette")
    };
    assert_eq!(ten[white] >> 30, 3);
    let Some(Palette::Eight(half_words)) = Palette::of(DXGI_FORMAT_R16G16B16A16_FLOAT) else {
        panic!("16-bit float has a palette")
    };
    assert_eq!(half_words[white] >> 48, 0x3c00, "alpha 1.0");
    assert!(Palette::of(DXGI_FORMAT_UNKNOWN).is_none());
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
    let palette = Palette::of(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let big = Placement::new((3840, 2160), palette).unwrap();
    assert_eq!((big.scale, big.at), (4, 16));
    assert_eq!((big.width, big.height), (WIDTH_U32 * 4, HEIGHT_U32 * 4));
    assert_eq!(big.pitch % 256, 0);
    let hd = Placement::new((1920, 1080), palette).unwrap();
    assert_eq!(hd.scale, 2);
    let small = Placement::new((64, 32), palette).unwrap();
    assert_eq!((small.width, small.height), (60, 28));
    assert!(Placement::new((2, 2), palette).is_none());
}

#[test]
fn every_placement_fits_a_slot() {
    for format in [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT] {
        let palette = Palette::of(format).unwrap();
        let p = Placement::new((7680, 4320), palette).unwrap();
        assert!(u64::from(p.pitch) * u64::from(p.height) <= SLOT_BYTES);
    }
}

#[test]
fn rasterizing_scales_each_font_pixel_to_a_square() {
    let palette = Palette::of(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let Palette::Four(words) = palette else {
        unreachable!()
    };
    let place = Placement::new((1920, 1080), palette).unwrap();
    let mut canvas = Canvas::new();
    canvas.text(0, 1, b"1", Colour::White);
    let mut out = vec![0_u8; usize::try_from(SLOT_BYTES).unwrap()];
    rasterize(&canvas, place, palette, &mut out);
    let texel = |x: u32, y: u32| {
        let at = usize::try_from(y * place.pitch + x * 4).unwrap();
        u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
    };
    let white = words[Colour::White as usize];
    let back = words[Colour::Back as usize];
    // Font pixel (3, 1) is the top of the stem; at scale 2 it covers
    // texels 6..8 by 2..4.
    for (x, y) in [(6, 2), (7, 2), (6, 3), (7, 3)] {
        assert_eq!(texel(x, y), white, "({x}, {y})");
    }
    assert_eq!(texel(5, 2), back);
    assert_eq!(texel(0, 0), back);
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

    let palette = Palette::of(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let place = Placement::new(size, palette).unwrap();
    let mut expected = vec![0_u8; usize::try_from(SLOT_BYTES).unwrap()];
    rasterize(&overlay.canvas, place, palette, &mut expected);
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
    let palette = Palette::of(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let place = Placement::new((640, 360), palette).unwrap();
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
