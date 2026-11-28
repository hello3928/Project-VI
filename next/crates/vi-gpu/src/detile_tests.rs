//! The detiling pass on the real GPU (WARP when there is none) against
//! the CPU reference, for surfaces of our own bytes; and, ignored by
//! default, its cost against the CPU detiler's on large textures.
//! Skipped without a device or DXC.

use std::time::{Duration, Instant};

use vi_formats::{
    AddrConfig, Dimension, ElementBytes, ElementTexels, Layout, LinearPitch, Subresource,
    SurfaceDesc, SwizzleMode,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::*;
use crate::xbox::textures::{record as barrier, resource_transition};
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

fn buffer(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a committed buffer on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            state,
            None,
            &raw mut made,
        )
    }
    .unwrap();
    made.unwrap()
}

/// The bytes of mapped buffer `resource`, `len` long, handed to `with`.
fn mapped(resource: &ID3D12Resource, len: usize, with: impl FnOnce(&mut [u8])) {
    let mut at = core::ptr::null_mut();
    let all = D3D12_RANGE { Begin: 0, End: len };
    // SAFETY: maps a live CPU-visible buffer of at least `len` bytes.
    unsafe { resource.Map(0, Some(&raw const all), Some(&raw mut at)) }.unwrap();
    // SAFETY: the mapping holds the buffer's bytes until unmapped below.
    with(unsafe { core::slice::from_raw_parts_mut(at.cast::<u8>(), len) });
    // SAFETY: unmaps the mapping made above.
    unsafe { resource.Unmap(0, None) };
}

/// Where each subresource's rows go: D3D12's rule (512-byte aligned
/// subresources, 256-byte aligned rows), in subresource order.
fn plan(l: &Layout) -> (Vec<(Subresource, u64, LinearPitch)>, u64) {
    let mut at = 0u64;
    let mut all = Vec::new();
    for slice in 0..l.copy_slices() {
        for mip in 0..l.desc().mips {
            let m = l.mip(mip).unwrap();
            let row =
                (u64::from(m.width) * u64::from(l.desc().element.bytes())).next_multiple_of(256);
            let pitch = LinearPitch {
                row,
                depth: row * u64::from(m.height),
            };
            all.push((Subresource { mip, slice }, at, pitch));
            at = (at + pitch.depth * u64::from(m.depth)).next_multiple_of(512);
        }
    }
    (all, at)
}

/// A device, its queue and pool, and the pass; `None` (skip) without a
/// device or DXC.
fn setup() -> Option<(HostDevice, CommandPool, Detiler)> {
    let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
        eprintln!("skipped: no D3D12 device");
        return None;
    };
    let detiler = match Detiler::new(host.device()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipped: {e}");
            return None;
        }
    };
    let pool = CommandPool::new(&host, 2).unwrap();
    Some((host, pool, detiler))
}

/// Detiles all of `l` (surface bytes `tiled`) on the GPU; the rows as
/// [`plan`] lays them out, and the GPU time of the submission.
fn detile_on_gpu(
    host: &HostDevice,
    pool: &CommandPool,
    detiler: &Detiler,
    l: &Layout,
    tiled: &[u8],
) -> (Vec<u8>, Duration) {
    let device = host.device();
    let (subs, total) = plan(l);
    let source = buffer(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        tiled.len() as u64,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    mapped(&source, tiled.len(), |b| b.copy_from_slice(tiled));
    let rows = buffer(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        total,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let back = buffer(
        device,
        D3D12_HEAP_TYPE_READBACK,
        total,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let mut queue = Queue::new(host, pool).unwrap();
    let recording = pool.acquire().unwrap();
    let list = recording.list().clone();
    // SAFETY: a plain query of a live buffer.
    let from = unsafe { source.GetGPUVirtualAddress() };
    // SAFETY: as above.
    let to = unsafe { rows.GetGPUVirtualAddress() };
    for (sub, at, pitch) in &subs {
        let c = l.detile_constants(*sub, *at, *pitch).unwrap();
        detiler.record(&list, from, to, &c, None);
    }
    barrier(
        &list,
        resource_transition(
            &rows,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
    );
    // SAFETY: copies between two live buffers of `total` bytes in their
    // copy states.
    unsafe { list.CopyBufferRegion(&back, 0, &rows, 0, total) };
    let started = Instant::now();
    let ticket = queue.submit([recording]).unwrap();
    queue.wait(ticket, Duration::from_secs(30)).unwrap();
    let took = started.elapsed();
    let mut out = vec![0u8; usize::try_from(total).unwrap()];
    mapped(&back, out.len(), |b| out.copy_from_slice(b));
    (out, took)
}

fn noise(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s.to_le_bytes()[0]
        })
        .collect()
}

/// Checks every row the GPU wrote for `l` against the CPU reference.
fn check(l: &Layout, tiled: &[u8], rows: &[u8]) {
    for (sub, at, pitch) in plan(l).0 {
        let m = l.mip(sub.mip).unwrap();
        let len = usize::try_from(pitch.depth).unwrap() * m.depth as usize;
        let mut expected = vec![0u8; len];
        l.detile_subresource(tiled, sub, &mut expected, pitch)
            .unwrap();
        let row_bytes = m.width as usize * l.desc().element.bytes() as usize;
        let (row, start) = (
            usize::try_from(pitch.row).unwrap(),
            usize::try_from(at).unwrap(),
        );
        for (i, want) in expected.chunks(row).enumerate() {
            let got = &rows[start + i * row..][..row_bytes];
            assert_eq!(got, &want[..row_bytes], "{:?} {sub:?} row {i}", l.desc());
        }
    }
}

#[test]
fn the_gpu_pass_detiles_as_the_cpu_reference_does() {
    let _serial = crate::xbox::testing::serial();
    let Some((host, pool, detiler)) = setup() else {
        return;
    };
    let surfaces = [
        SurfaceDesc {
            depth_or_array: 2,
            ..SurfaceDesc::texture_2d(300, 200, 9, ElementBytes::B4, SwizzleMode::Sw4kbS)
        },
        SurfaceDesc {
            texels: ElementTexels::Block4x4,
            ..SurfaceDesc::texture_2d(1024, 512, 11, ElementBytes::B16, SwizzleMode::Sw64kbS)
        },
        SurfaceDesc::texture_2d(333, 77, 3, ElementBytes::B1, SwizzleMode::Sw64kbD),
        SurfaceDesc::texture_2d(129, 65, 4, ElementBytes::B2, SwizzleMode::Sw256bD),
        SurfaceDesc::texture_2d(70, 50, 2, ElementBytes::B8, SwizzleMode::Linear),
        SurfaceDesc {
            dimension: Dimension::D3,
            depth_or_array: 19,
            ..SurfaceDesc::texture_2d(37, 29, 4, ElementBytes::B2, SwizzleMode::Sw4kbS)
        },
    ];
    for (seed, desc) in surfaces.iter().enumerate() {
        let l = Layout::new(desc).unwrap();
        let tiled = noise(usize::try_from(l.size()).unwrap(), seed as u64 + 7);
        let (rows, _) = detile_on_gpu(&host, &pool, &detiler, &l, &tiled);
        check(&l, &tiled, &rows);
    }
    assert_eq!(host.removed_reason(), None);
}

/// The pipe and bank XOR modes, thin and thick, on both console
/// configurations and with a surface's own pipe and bank XOR.
#[test]
fn the_gpu_pass_detiles_the_xor_modes_as_the_cpu_reference_does() {
    let _serial = crate::xbox::testing::serial();
    let Some((host, pool, detiler)) = setup() else {
        return;
    };
    let array = |depth_or_array, desc| SurfaceDesc {
        depth_or_array,
        ..desc
    };
    let volume = |depth_or_array, desc| SurfaceDesc {
        dimension: Dimension::D3,
        depth_or_array,
        ..desc
    };
    let d2 = SurfaceDesc::texture_2d;
    let surfaces = [
        array(2, d2(300, 200, 9, ElementBytes::B4, SwizzleMode::Sw64kbRX)),
        d2(333, 77, 3, ElementBytes::B4, SwizzleMode::Sw64kbZX),
        d2(129, 300, 4, ElementBytes::B1, SwizzleMode::Sw64kbDX),
        SurfaceDesc {
            texels: ElementTexels::Block4x4,
            ..d2(1024, 512, 11, ElementBytes::B16, SwizzleMode::Sw4kbSX)
        },
        array(3, d2(200, 100, 5, ElementBytes::B2, SwizzleMode::Sw64kbST)),
        d2(70, 50, 2, ElementBytes::B8, SwizzleMode::Sw4kbDX),
        d2(90, 40, 3, ElementBytes::B8, SwizzleMode::Sw64kbDT),
        d2(260, 33, 2, ElementBytes::B16, SwizzleMode::Sw64kbSX),
        volume(19, d2(37, 29, 4, ElementBytes::B8, SwizzleMode::Sw64kbDX)),
        volume(9, d2(33, 17, 2, ElementBytes::B2, SwizzleMode::Sw64kbZX)),
        volume(19, d2(21, 13, 5, ElementBytes::B4, SwizzleMode::Sw4kbSX)),
        volume(40, d2(40, 36, 2, ElementBytes::B1, SwizzleMode::Sw64kbST)),
    ];
    let configs = [
        (AddrConfig::SERIES_X, 0),
        (AddrConfig::SERIES_S, 0),
        (AddrConfig::SERIES_X, 0x3c),
    ];
    for (config, xor) in configs {
        for (seed, desc) in surfaces.iter().enumerate() {
            let l = Layout::for_config(desc, config)
                .unwrap()
                .with_pipe_bank_xor(xor);
            let tiled = noise(usize::try_from(l.size()).unwrap(), seed as u64 + 11);
            let (rows, _) = detile_on_gpu(&host, &pool, &detiler, &l, &tiled);
            check(&l, &tiled, &rows);
        }
    }
    assert_eq!(host.removed_reason(), None);
}

/// The pass's cost against the CPU detiler's: medians of 5, on large
/// textures. `cargo test -p vi-gpu --release detile -- --ignored
/// --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn the_gpu_pass_costs_less_than_the_cpu_detiler() {
    let _serial = crate::xbox::testing::serial();
    let Some((host, pool, detiler)) = setup() else {
        return;
    };
    let cases = [
        (
            "4096x4096 RGBA8 64KB_S, 13 mips",
            SurfaceDesc::texture_2d(4096, 4096, 13, ElementBytes::B4, SwizzleMode::Sw64kbS),
        ),
        (
            "4096x4096 BC7 4KB_S, 13 mips",
            SurfaceDesc {
                texels: ElementTexels::Block4x4,
                ..SurfaceDesc::texture_2d(4096, 4096, 13, ElementBytes::B16, SwizzleMode::Sw4kbS)
            },
        ),
        (
            "2048x2048 R8 64KB_D, 12 mips",
            SurfaceDesc::texture_2d(2048, 2048, 12, ElementBytes::B1, SwizzleMode::Sw64kbD),
        ),
    ];
    for (name, desc) in cases {
        measure(&host, &pool, &detiler, name, &Layout::new(&desc).unwrap());
    }
}

/// Prints the medians of 5 of `l`'s CPU detile and GPU submission.
fn measure(host: &HostDevice, pool: &CommandPool, detiler: &Detiler, name: &str, l: &Layout) {
    let median = |mut v: Vec<Duration>| {
        v.sort();
        v[v.len() / 2]
    };
    let tiled = noise(usize::try_from(l.size()).unwrap(), 3);
    let (subs, total) = plan(l);
    let mut linear = vec![0u8; usize::try_from(total).unwrap()];
    let mut cpu = Vec::new();
    let mut gpu = Vec::new();
    for _ in 0..5 {
        let started = Instant::now();
        for (sub, at, pitch) in &subs {
            let at = usize::try_from(*at).unwrap();
            l.detile_subresource(&tiled, *sub, &mut linear[at..], *pitch)
                .unwrap();
        }
        cpu.push(started.elapsed());
        gpu.push(detile_on_gpu(host, pool, detiler, l, &tiled).1);
    }
    eprintln!(
        "{name}: {} MiB, CPU detile {:?}, GPU submission (detile + copy out + wait) {:?}",
        l.size() >> 20,
        median(cpu),
        median(gpu)
    );
}

/// Every addressable mode's cost on a 4096x4096 RGBA8 texture of one
/// mip, and the thick modes' on a 256x256x256 RGBA8 volume (64 MiB
/// both): medians of 5. `cargo test -p vi-gpu --release
/// detile::tests::every_mode -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn every_mode_detiles_a_4096_texture() {
    let _serial = crate::xbox::testing::serial();
    let Some((host, pool, detiler)) = setup() else {
        return;
    };
    for mode in SwizzleMode::ALL {
        let desc = SurfaceDesc::texture_2d(4096, 4096, 1, ElementBytes::B4, mode);
        let l = Layout::new(&desc).unwrap();
        if l.is_addressable() {
            measure(
                &host,
                &pool,
                &detiler,
                &format!("4096^2 RGBA8 {mode:?}"),
                &l,
            );
        }
    }
    for mode in SwizzleMode::ALL {
        let desc = SurfaceDesc {
            dimension: Dimension::D3,
            depth_or_array: 256,
            ..SurfaceDesc::texture_2d(256, 256, 1, ElementBytes::B4, mode)
        };
        if let Some(l) = Layout::new(&desc).ok().filter(Layout::is_thick) {
            measure(&host, &pool, &detiler, &format!("256^3 RGBA8 {mode:?}"), &l);
        }
    }
}
