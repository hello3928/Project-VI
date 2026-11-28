use super::*;
use crate::{ElementBytes, ElementTexels, SurfaceDesc};

/// The modes with an address equation: all but `4KB_R_X`.
const ADDRESSED: [SwizzleMode; 15] = [
    SwizzleMode::Linear,
    SwizzleMode::Sw256bS,
    SwizzleMode::Sw256bD,
    SwizzleMode::Sw4kbS,
    SwizzleMode::Sw4kbD,
    SwizzleMode::Sw64kbS,
    SwizzleMode::Sw64kbD,
    SwizzleMode::Sw64kbST,
    SwizzleMode::Sw64kbDT,
    SwizzleMode::Sw4kbSX,
    SwizzleMode::Sw4kbDX,
    SwizzleMode::Sw64kbZX,
    SwizzleMode::Sw64kbSX,
    SwizzleMode::Sw64kbDX,
    SwizzleMode::Sw64kbRX,
];

/// Synthetic surfaces for one mode and element size: odd extents, mip
/// chains with and without a tail, arrays, block compression and, where
/// the mode allows, volumes.
fn surfaces(mode: SwizzleMode, element: ElementBytes) -> Vec<SurfaceDesc> {
    let base = SurfaceDesc::texture_2d(37, 23, 6, element, mode);
    let mut all = vec![
        base,
        SurfaceDesc::texture_2d(1, 1, 1, element, mode),
        SurfaceDesc::texture_2d(64, 64, 7, element, mode),
        SurfaceDesc {
            depth_or_array: 3,
            ..SurfaceDesc::texture_2d(19, 40, 4, element, mode)
        },
        SurfaceDesc {
            texels: ElementTexels::Block4x4,
            ..SurfaceDesc::texture_2d(101, 66, 7, element, mode)
        },
        SurfaceDesc {
            dimension: Dimension::D1,
            ..SurfaceDesc::texture_2d(300, 1, 5, element, mode)
        },
    ];
    if mode.allows_volume() {
        all.push(SurfaceDesc {
            dimension: Dimension::D3,
            depth_or_array: 19,
            ..SurfaceDesc::texture_2d(21, 13, 5, element, mode)
        });
    }
    all
}

fn pattern(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from((i * 7 + seed * 13 + i / 251) % 256).unwrap())
        .collect()
}

/// Tiles one subresource from padded rows, detiles it back, and checks
/// every element landed at its own address inside the surface.
fn round_trip(l: &Layout, sub: Subresource, tiled: &mut [u8], seen: &mut [bool]) {
    let m = *l.mip(sub.mip).unwrap();
    let n = l.desc().element.bytes() as usize;
    let row = m.width as usize * n + 13;
    let plane = row * m.height as usize + 11;
    let pitch = LinearPitch {
        row: row as u64,
        depth: plane as u64,
    };
    let linear = pattern(
        plane * m.depth as usize,
        sub.mip as usize + sub.slice as usize,
    );
    l.tile_subresource(tiled, sub, &linear, pitch).unwrap();
    let mut back = vec![0xcc; linear.len()];
    l.detile_subresource(tiled, sub, &mut back, pitch).unwrap();
    for z in 0..m.depth {
        for y in 0..m.height {
            let start = z as usize * plane + y as usize * row;
            let active = m.width as usize * n;
            assert_eq!(back[start..start + active], linear[start..start + active]);
            assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
            for x in 0..m.width {
                let at = l.element_offset(sub.mip, x, y, sub.slice + z).unwrap();
                let at = usize::try_from(at).unwrap();
                let from = start + x as usize * n;
                assert_eq!(tiled[at..at + n], linear[from..from + n]);
                assert!(at.is_multiple_of(n), "{:?}", l.desc());
                assert!(!seen[at], "{:?} {sub:?} ({x},{y},{z}) twice", l.desc());
                seen[at] = true;
            }
        }
    }
}

#[test]
fn every_mode_and_element_size_round_trips_and_addresses_are_a_bijection() {
    for mode in ADDRESSED {
        for element in ElementBytes::ALL {
            for d in surfaces(mode, element) {
                let l = Layout::new(&d).unwrap();
                let size = usize::try_from(l.size()).unwrap();
                let mut tiled = vec![0u8; size];
                let mut seen = vec![false; size];
                for slice in 0..l.copy_slices() {
                    for mip in 0..d.mips {
                        round_trip(&l, Subresource { mip, slice }, &mut tiled, &mut seen);
                    }
                }
            }
        }
    }
}

#[test]
fn whole_surfaces_round_trip_in_subresource_order() {
    for mode in ADDRESSED {
        for element in ElementBytes::ALL {
            for d in surfaces(mode, element) {
                let l = Layout::new(&d).unwrap();
                let linear = pattern(usize::try_from(l.tight_surface_size().unwrap()).unwrap(), 5);
                let mut tiled = vec![0u8; usize::try_from(l.size()).unwrap()];
                l.tile_surface(&mut tiled, &linear).unwrap();
                let mut back = vec![0u8; linear.len()];
                l.detile_surface(&tiled, &mut back).unwrap();
                assert_eq!(back, linear, "{d:?}");
                // The last subresource's first element sits at its own address.
                let (slice, mip) = (l.copy_slices() - 1, d.mips - 1);
                let last = linear.len() - usize::try_from(l.tight_size(mip).unwrap()).unwrap();
                let at = usize::try_from(l.element_offset(mip, 0, 0, slice).unwrap()).unwrap();
                let n = element.bytes() as usize;
                assert_eq!(tiled[at..at + n], linear[last..last + n], "{d:?}");
            }
        }
    }
}

fn small_volume(mode: SwizzleMode) -> Layout {
    Layout::new(&SurfaceDesc {
        dimension: Dimension::D3,
        depth_or_array: 2,
        ..SurfaceDesc::texture_2d(4, 2, 1, ElementBytes::B4, mode)
    })
    .unwrap()
}

#[test]
fn overlapping_or_overflowing_pitches_are_refused_before_any_write() {
    for mode in [SwizzleMode::Linear, SwizzleMode::Sw4kbS] {
        let l = small_volume(mode);
        let sub = Subresource { mip: 0, slice: 0 };
        let mut tiled = vec![0xcc; usize::try_from(l.size()).unwrap()];
        let mut linear = [0xcc; 76];
        for (row, depth) in [
            (20, 0),
            (20, 16),
            (20, 35),
            (15, 40),
            (u64::MAX, 0),
            (16, u64::MAX),
        ] {
            let pitch = LinearPitch { row, depth };
            assert!(
                l.detile_subresource(&tiled, sub, &mut linear, pitch)
                    .is_err()
            );
            assert!(l.tile_subresource(&mut tiled, sub, &linear, pitch).is_err());
            assert_eq!(linear, [0xcc; 76]);
            assert!(tiled.iter().all(|&b| b == 0xcc));
        }
        for depth in [36, 40] {
            let pitch = LinearPitch { row: 20, depth };
            l.detile_subresource(&tiled, sub, &mut linear, pitch)
                .unwrap();
        }
    }
}

#[test]
fn short_buffers_and_missing_subresources_are_refused() {
    let l = Layout::new(&SurfaceDesc::texture_2d(
        64,
        64,
        2,
        ElementBytes::B4,
        SwizzleMode::Sw4kbS,
    ))
    .unwrap();
    let pitch = l.tight_pitch(0).unwrap();
    let sub = Subresource { mip: 0, slice: 0 };
    let mut out = vec![0; 64 * 64 * 4];
    assert!(matches!(
        l.detile_subresource(&[0; 100], sub, &mut out, pitch),
        Err(AccessError::TiledTooSmall { .. })
    ));
    let tiled = vec![0; usize::try_from(l.size()).unwrap()];
    assert!(matches!(
        l.detile_subresource(&tiled, sub, &mut out[..100], pitch),
        Err(AccessError::LinearTooSmall { .. })
    ));
    let missing = [
        Subresource { mip: 2, slice: 0 },
        Subresource { mip: 0, slice: 1 },
    ];
    for sub in missing {
        assert!(l.detile_subresource(&tiled, sub, &mut out, pitch).is_err());
    }
    assert!(l.detile_surface(&tiled, &mut out[..10]).is_err());
    // 3D copies name slice 0 and cover every depth slice.
    let v = small_volume(SwizzleMode::Sw4kbS);
    let tiled = vec![0; usize::try_from(v.size()).unwrap()];
    let sub = Subresource { mip: 0, slice: 1 };
    let pitch = v.tight_pitch(0).unwrap();
    assert!(v.detile_subresource(&tiled, sub, &mut out, pitch).is_err());
}

#[test]
fn layouts_without_an_equation_are_not_copied() {
    let d = SurfaceDesc::texture_2d(64, 64, 1, ElementBytes::B4, SwizzleMode::Sw4kbRX);
    let msaa = SurfaceDesc {
        samples: crate::Samples::X4,
        ..SurfaceDesc::texture_2d(64, 64, 1, ElementBytes::B4, SwizzleMode::Sw64kbDX)
    };
    for d in [d, msaa] {
        let l = Layout::new(&d).unwrap();
        let tiled = vec![0; usize::try_from(l.size()).unwrap()];
        let mut out = vec![0; 64 * 64 * 4];
        let sub = Subresource { mip: 0, slice: 0 };
        let pitch = l.tight_pitch(0).unwrap();
        assert_eq!(
            l.detile_subresource(&tiled, sub, &mut out, pitch),
            Err(AccessError::Unaddressable(d.mode))
        );
        assert!(l.detile_surface(&tiled, &mut out).is_err());
    }
}
