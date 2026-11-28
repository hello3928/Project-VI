//! The D3D12 debug layer's messages reach our callback. Its own test
//! binary: turning the layer on is process-wide, and D3D12 removes devices
//! that exist when it is turned on, so no other GPU test shares the
//! process. Skips when no adapter makes a device or the layer (Windows
//! "Graphics Tools") is not installed.

use vi_gpu::{AdapterChoice, DebugOptions, HostDevice};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// A buffer description of `width` bytes.
fn buffer_desc(width: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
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
    }
}

/// Makes a committed default-heap buffer of `desc`.
fn create(device: &HostDevice, desc: &D3D12_RESOURCE_DESC) -> windows::core::Result<()> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: valid pointers to live descriptions; `made` receives the
    // buffer.
    unsafe {
        device.device().CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &raw mut made,
        )
    }
}

#[test]
fn an_invalid_call_reaches_the_log_as_a_debug_layer_error() {
    let choice = if std::env::var_os("VI_GPU_TEST_WARP").is_some() {
        AdapterChoice::Warp
    } else {
        AdapterChoice::Hardware
    };
    let device = match HostDevice::with_debug(choice, DebugOptions::new(true, false)) {
        Ok(device) => device,
        Err(e) => {
            eprintln!("skipped: no D3D12 device ({e})");
            return;
        }
    };
    let Some(before) = device.debug_counts() else {
        assert!(!device.debug().layer, "the layer is on but has no callback");
        eprintln!("skipped: the D3D12 debug layer is not installed");
        return;
    };
    eprintln!("on {} (warp: {})", device.adapter_name(), device.is_warp());
    create(&device, &buffer_desc(65_536)).expect("a valid buffer is made");
    assert_eq!(
        device.debug_counts().map(|c| c.errors),
        Some(before.errors),
        "a valid call reports no error"
    );
    // A buffer of no bytes is invalid: the call fails and the layer says
    // why.
    assert!(create(&device, &buffer_desc(0)).is_err());
    let after = device.debug_counts().expect("the callback is still there");
    assert!(
        after.errors > before.errors,
        "the invalid call reached the callback: {before:?} -> {after:?}"
    );
    assert!(device.removed_reason().is_none());
}
