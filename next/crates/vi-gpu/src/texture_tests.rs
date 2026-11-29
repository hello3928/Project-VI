//! Host textures on the real GPU (WARP when there is none): uploads that
//! cannot be made are refused until the title memory changes, and an
//! upload goes through the upload pools and holds its lease for the
//! recording.

use std::sync::atomic::AtomicU64;

use vi_formats::{Dimension, ElementBytes, ElementTexels, Samples, SurfaceDesc, SwizzleMode};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

use super::*;
use crate::{AdapterChoice, CommandPool, HostDevice};

const SIDE: u32 = 128;

/// A 128 x 128 R8 host texture over `title`, whose layout says 4-byte
/// elements: its rows do not hold the title's.
fn narrower(device: &ID3D12Device, title: &[u8]) -> HostTexture {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(SIDE),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    let surface = SurfaceDesc {
        dimension: Dimension::D2,
        width: SIDE,
        height: SIDE,
        depth_or_array: 1,
        mips: 1,
        element: ElementBytes::from_bytes(4).unwrap(),
        texels: ElementTexels::from_side(1).unwrap(),
        samples: Samples::from_count(1).unwrap(),
        mode: SwizzleMode::Linear,
    };
    let at = title.as_ptr().expose_provenance() as u64;
    HostTexture::new(device, &desc, at, title.len() as u64, Some(surface), None).unwrap()
}

#[test]
fn an_upload_that_cannot_be_made_is_refused_until_the_memory_changes() {
    let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
        eprintln!("skipped: no D3D12 device");
        return;
    };
    let pool = CommandPool::new(&host, 1).unwrap();
    let title = vec![7_u8; (SIDE * SIDE * 4) as usize];
    let texture = narrower(host.device(), &title);
    let budget = AtomicU64::new(u64::MAX);
    assert_eq!(texture.check(1, &budget), Check::Upload, "a new texture");
    let uploads = UploadPools::new(host.device()).unwrap();
    let recording = pool.acquire().unwrap();
    let made = texture.upload(host.device(), recording.list(), &uploads, recording.stamp());
    assert!(!made, "nothing to upload");
    assert_eq!(
        uploads.counts(UploadKind::Staging).in_use,
        0,
        "no lease kept"
    );
    // SAFETY: `title` is live.
    unsafe { texture.settle_hash() };
    assert_eq!(texture.check(2, &budget), Check::Compare, "only compared");
    // SAFETY: as above.
    unsafe { texture.compare_hash() };
    assert!(!texture.is_changed(), "not tried again");
    texture.mark_changed();
    assert_eq!(
        texture.check(3, &budget),
        Check::Upload,
        "until its memory is written"
    );
}

/// A 64 x 64 RGBA8 host texture over `title`, linear: its rows hold the
/// title's.
pub(crate) fn linear_texture(device: &ID3D12Device, title: &[u8]) -> HostTexture {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    let surface = SurfaceDesc::texture_2d(64, 64, 1, ElementBytes::B4, SwizzleMode::Linear);
    let at = title.as_ptr().expose_provenance() as u64;
    HostTexture::new(device, &desc, at, title.len() as u64, Some(surface), None).unwrap()
}

#[test]
fn an_upload_leases_staging_memory_and_holds_it_until_the_recording_has_run() {
    let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
        eprintln!("skipped: no D3D12 device");
        return;
    };
    let pool = CommandPool::new(&host, 1).unwrap();
    let mut queue = crate::Queue::new(&host, &pool).unwrap();
    let title = vec![9_u8; 64 * 64 * 4];
    let texture = linear_texture(host.device(), &title);
    let uploads = UploadPools::new(host.device()).unwrap();
    let recording = pool.acquire().unwrap();
    let list = recording.list().clone();
    crate::xbox::textures::record(
        &list,
        crate::xbox::textures::resource_transition(
            texture.resource(),
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST,
        ),
    );
    assert!(texture.upload(host.device(), &list, &uploads, recording.stamp()));
    assert!(!texture.is_changed());
    assert_eq!(uploads.counts(UploadKind::Staging).in_use, 1, "one chunk");
    crate::xbox::textures::record(
        &list,
        crate::xbox::textures::resource_transition(
            texture.resource(),
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST,
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
        ),
    );
    let ticket = queue.submit([recording]).unwrap();
    queue
        .wait(ticket, std::time::Duration::from_secs(10))
        .unwrap();
    uploads.release(&pool.holders());
    assert_eq!(
        uploads.counts(UploadKind::Staging).in_use,
        0,
        "free once run"
    );
}
