//! Capture settings, and a frame read back on the real GPU (WARP when
//! there is none) and written as a PNG with the pixels it was given.

use std::path::Path;
use std::time::Duration;

use vi_formats::{Dimension, ElementBytes, ElementTexels, Samples, SurfaceDesc, SwizzleMode};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_TEXTURE_LAYOUT_UNKNOWN,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

use super::*;
use crate::texture::{HostTexture, UploadPools};
use crate::xbox::capture_png::tests::decode;
use crate::xbox::textures::{record as barrier, resource_transition};
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

#[test]
fn capture_is_off_without_a_directory_and_refuses_bad_intervals() {
    assert!(Settings::parse(None, None).unwrap().is_none());
    assert!(
        Settings::parse(Some(OsString::new()), None)
            .unwrap()
            .is_none()
    );
    let dir = tempfile::tempdir().unwrap();
    let path = || Some(dir.path().join("frames").into_os_string());
    let settings = Settings::parse(path(), None).unwrap().unwrap();
    assert_eq!(settings.every, Duration::from_secs(DEFAULT_EVERY_S));
    assert!(settings.dir.is_dir(), "the directory is made");
    let every = |s: &str| Settings::parse(path(), Some(s.into()));
    assert_eq!(every(" 3 ").unwrap().unwrap().every, Duration::from_secs(3));
    for bad in ["0", "3601", "ten", "-1"] {
        assert!(matches!(every(bad), Err(CaptureError::Every(_))), "{bad}");
    }
}

#[test]
fn capture_refuses_a_directory_inside_the_repository() {
    let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("capture-test-never-made");
    let refused = Settings::parse(Some(inside.clone().into_os_string()), None);
    assert!(matches!(refused, Err(CaptureError::Policy(_))));
    assert!(!inside.exists(), "nothing is made inside the repository");
}

const WIDTH: u32 = 64;
const HEIGHT: u32 = 32;

/// A 64 x 32 RGBA8 host texture whose title memory is `pixels`, linear.
fn texture(device: &ID3D12Device, pixels: &[u8]) -> HostTexture {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(WIDTH),
        Height: HEIGHT,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    let surface = SurfaceDesc {
        dimension: Dimension::D2,
        width: WIDTH,
        height: HEIGHT,
        depth_or_array: 1,
        mips: 1,
        element: ElementBytes::from_bytes(4).unwrap(),
        texels: ElementTexels::from_side(1).unwrap(),
        samples: Samples::from_count(1).unwrap(),
        mode: SwizzleMode::Linear,
    };
    let at = pixels.as_ptr().expose_provenance() as u64;
    HostTexture::new(device, &desc, at, pixels.len() as u64, Some(surface), None).unwrap()
}

#[test]
fn a_presented_frame_is_read_back_and_written_with_its_pixels() {
    let _serial = crate::xbox::testing::serial();
    let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
        eprintln!("skipped: no D3D12 device");
        return;
    };
    let pool = CommandPool::new(&host, 2).unwrap();
    let mut queue = Queue::new(&host, &pool).unwrap();
    let pixels: Vec<u8> = (0..WIDTH * HEIGHT * 4)
        .map(|i| u8::try_from((i * 7) % 251).unwrap())
        .collect();
    let frame = texture(host.device(), &pixels);
    let dir = tempfile::tempdir().unwrap();
    let settings = Settings {
        dir: dir.path().to_path_buf(),
        every: Duration::from_secs(MAX_EVERY_S),
    };
    let worker = Worker::new(settings).unwrap();

    let uploads = UploadPools::new(host.device()).unwrap();
    let recording = pool.acquire().unwrap();
    let list = recording.list().clone();
    let to = |a, b| barrier(&list, resource_transition(frame.resource(), a, b));
    to(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    assert!(frame.upload(host.device(), &list, &uploads, recording.stamp()));
    to(
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    worker.record(host.device(), &list, frame.resource(), frame.desc());
    to(
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let ticket = queue.submit([recording]).unwrap();
    worker.submitted(1, ticket.value(), 0);
    assert!(!worker.write_last(Duration::ZERO), "nothing is ready yet");
    queue.wait(ticket, Duration::from_secs(10)).unwrap();
    drop(uploads);
    // The next present sees the copy done; the capture is not due.
    worker.submitted(1, ticket.value() + 1, queue.completed());
    // The test's own bound, not EXIT_WAIT (what a title's exit grants the
    // write): the write takes milliseconds, but more than 5 s when the
    // GPU and disk are shared with a running title.
    assert!(
        worker.write_last(Duration::from_secs(60)),
        "the exit capture is written"
    );

    let png = std::fs::read(dir.path().join("exit.png")).unwrap();
    let expected: Vec<u8> = pixels
        .chunks(4)
        .flat_map(|p| p[..3].iter().copied())
        .collect();
    assert_eq!(decode(&png), (WIDTH, HEIGHT, expected));
    drop(worker);
}
