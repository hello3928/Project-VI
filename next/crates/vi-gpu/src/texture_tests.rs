//! Host textures on the real GPU (WARP when there is none): uploads that
//! cannot be made are refused until the title memory changes.

use std::sync::atomic::AtomicU64;

use vi_formats::{Dimension, ElementBytes, ElementTexels, Samples, SurfaceDesc, SwizzleMode};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;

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
    assert!(texture.check(1, &budget), "a new texture is uploaded");
    let recording = pool.acquire().unwrap();
    let staging = texture.upload(host.device(), recording.list()).unwrap();
    assert!(staging.is_none(), "nothing to upload");
    assert!(!texture.check(2, &budget), "not tried again");
    assert!(!texture.check(3, &budget), "nor in a later frame");
    texture.mark_changed();
    assert!(texture.check(4, &budget), "until its memory is written");
}
