//! The frame-rate overlay: its reading, its font, where it goes, and the
//! copy into a back buffer on the real GPU (WARP when there is none).

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_TEXTURE_LAYOUT_UNKNOWN,
};

use super::*;
use crate::xbox::textures::{record as barrier, resource_transition};
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

fn line(text: &str) -> Line {
    use core::fmt::Write as _;
    let mut l = Line::new();
    l.write_str(text).unwrap();
    l
}

#[test]
fn a_line_keeps_what_fits_and_drops_the_rest() {
    let l = line("0123456789012345678901234");
    assert_eq!(l.as_bytes(), b"01234567890123456789");
}

#[test]
fn a_meter_reads_thirty_presents_a_second_as_30_fps_and_33_ms() {
    let mut meter = FrameMeter::new();
    let start = Instant::now();
    let step = Duration::from_micros(33_333);
    let mut shown = Line::new();
    for i in 0..61 {
        shown = meter.tick(start + step * i);
    }
    assert_eq!(shown.as_bytes(), b"30 FPS 33.3 MS");
}

#[test]
fn a_meter_with_one_present_shows_no_rate() {
    let mut meter = FrameMeter::new();
    assert_eq!(meter.tick(Instant::now()).as_bytes(), b"-- FPS");
}

#[test]
fn a_meter_changes_its_reading_at_most_twice_a_second() {
    let mut meter = FrameMeter::new();
    let start = Instant::now();
    let _ = meter.tick(start);
    let first = meter.tick(start + Duration::from_millis(10));
    assert_eq!(first.as_bytes(), b"-- FPS", "the first reading holds");
    let later = meter.tick(start + Duration::from_millis(600));
    assert_ne!(later.as_bytes(), b"-- FPS");
}

#[test]
fn a_meter_forgets_presents_older_than_a_second() {
    let mut meter = FrameMeter::new();
    let start = Instant::now();
    for i in 0..10 {
        let _ = meter.tick(start + Duration::from_millis(10 * i));
    }
    // Ten presents 10 ms apart, then two a second later and 500 ms apart.
    let _ = meter.tick(start + Duration::from_millis(1_600));
    let shown = meter.tick(start + Duration::from_millis(2_100));
    assert_eq!(shown.as_bytes(), b"2 FPS 500.0 MS");
}

#[test]
fn the_font_lights_a_one_with_a_margin_around_it() {
    // `1`: its stem is font column 2 of the glyph, box column 3.
    let text = b"1";
    assert!(!lit(text, 0, 1), "the left margin is dark");
    assert!(!lit(text, 3, 0), "the top margin is dark");
    for y in 1..=7 {
        assert!(lit(text, 3, y), "row {y} of the stem");
    }
    assert!(!lit(text, 3, 8), "the bottom margin is dark");
    assert!(!lit(text, 6, 4), "the column after the glyph is dark");
}

#[test]
fn the_overlay_scales_with_the_frame_and_is_cut_to_fit() {
    let ink = Ink::of(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let big = Placement::new(14, (3840, 2160), ink).unwrap();
    assert_eq!((big.scale, big.at), (8, 16));
    assert_eq!((big.width, big.height), ((1 + 14 * 6) * 8, 9 * 8));
    assert_eq!(big.pitch % 256, 0);
    let small = Placement::new(14, (64, 32), ink).unwrap();
    assert_eq!((small.width, small.height), (62, 9));
    assert!(Placement::new(14, (2, 2), ink).is_none());
}

#[test]
fn every_placement_fits_a_slot() {
    for format in [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT] {
        let ink = Ink::of(format).unwrap();
        let p = Placement::new(MAX_CHARS, (7680, 4320), ink).unwrap();
        assert!(u64::from(p.pitch) * u64::from(p.height) <= SLOT_BYTES);
    }
}

#[test]
fn only_the_swap_chain_formats_have_ink() {
    assert!(Ink::of(DXGI_FORMAT_B8G8R8A8_UNORM).is_some());
    assert!(Ink::of(DXGI_FORMAT_R10G10B10A2_UNORM).is_some());
    assert!(Ink::of(DXGI_FORMAT_UNKNOWN).is_none());
}

#[test]
fn rasterizing_writes_white_on_black_texels() {
    let ink = Ink::of(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let place = Placement::new(1, (640, 360), ink).unwrap();
    let mut out = vec![0_u8; usize::try_from(SLOT_BYTES).unwrap()];
    rasterize(b"1", place, ink, &mut out);
    let texel = |x: u32, y: u32| {
        let at = usize::try_from(y * place.pitch + x * 4).unwrap();
        u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
    };
    assert_eq!(texel(0, 0), 0xff00_0000, "the margin is black");
    assert_eq!(
        texel(3 * place.scale, place.scale),
        u32::MAX,
        "the stem is white"
    );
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
fn the_overlay_lands_in_the_back_buffer_corner_as_rasterized() {
    let Some(host) = device() else {
        eprintln!("skipped: no device");
        return;
    };
    let size = (640, 360);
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
    overlay.record(&list, &back, shape, Instant::now(), queue.completed());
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

    let ink = Ink::of(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let place = Placement::new(b"-- FPS".len(), size, ink).unwrap();
    let mut expected = vec![0_u8; usize::try_from(SLOT_BYTES).unwrap()];
    rasterize(b"-- FPS", place, ink, &mut expected);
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
fn a_slot_the_gpu_still_reads_is_not_written_or_copied() {
    let Some(host) = device() else {
        eprintln!("skipped: no device");
        return;
    };
    let device = host.device();
    let mut overlay = Overlay::new(device).unwrap();
    let back = back_buffer(device, (64, 32));
    let pool = CommandPool::new(&host, 2).unwrap();
    let recording = pool.acquire().unwrap();
    let list = recording.list().clone();
    let shape = ((64, 32), DXGI_FORMAT_R8G8B8A8_UNORM);
    for (i, slot) in overlay.slots.iter_mut().enumerate() {
        slot.read_by = 10 + u64::try_from(i).unwrap();
    }
    overlay.record(&list, &back, shape, Instant::now(), 5);
    assert!(overlay.pending.is_none(), "no slot is free at fence 5");
    overlay.record(&list, &back, shape, Instant::now(), 10);
    assert_eq!(overlay.pending, Some(0), "slot 0 is free at fence 10");
    // SAFETY: closes the open list; nothing is submitted.
    unsafe { list.Close() }.unwrap();
    drop(recording);
}
