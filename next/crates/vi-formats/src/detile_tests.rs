//! The GPU pass's constants and its CPU model against the CPU reference:
//! every element's address against [`Layout::element_offset`], and rows
//! tiled by our own tiler and detiled by the model against the rows tiled.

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

const ELEMENTS: [ElementBytes; 5] = [
    ElementBytes::B1,
    ElementBytes::B2,
    ElementBytes::B4,
    ElementBytes::B8,
    ElementBytes::B16,
];

/// Odd extents, mip chains with and without a tail, arrays, block
/// compression and, where the mode allows, volumes.
fn surfaces(mode: SwizzleMode, element: ElementBytes) -> Vec<SurfaceDesc> {
    let mut all = vec![
        SurfaceDesc::texture_2d(37, 23, 6, element, mode),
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

/// Every subresource of `l`.
fn subresources(l: &Layout) -> Vec<Subresource> {
    let mut all = Vec::new();
    for slice in 0..l.copy_slices() {
        for mip in 0..l.desc().mips {
            all.push(Subresource { mip, slice });
        }
    }
    all
}

/// Rows of subresource `sub` at a pitch with room to spare, rounded to 4.
fn pitch_of(l: &Layout, sub: Subresource) -> LinearPitch {
    let m = l.mip(sub.mip).unwrap();
    let row = (u64::from(m.width) * u64::from(l.desc().element.bytes()) + 12).next_multiple_of(4);
    LinearPitch {
        row,
        depth: row * u64::from(m.height) + 8,
    }
}

#[test]
fn every_element_address_matches_the_reference() {
    for mode in ADDRESSED {
        for element in ELEMENTS {
            for desc in surfaces(mode, element) {
                let l = Layout::new(&desc).unwrap();
                for sub in subresources(&l) {
                    let c = l.detile_constants(sub, 0, pitch_of(&l, sub)).unwrap();
                    let m = *l.mip(sub.mip).unwrap();
                    for z in 0..m.depth {
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let reference =
                                    l.element_offset(sub.mip, x, y, sub.slice + z).unwrap();
                                assert_eq!(
                                    u64::from(c.source(x, y, z)),
                                    reference,
                                    "{desc:?} {sub:?} ({x}, {y}, {z})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_model_detiles_what_our_tiler_tiled() {
    for mode in ADDRESSED {
        for element in ELEMENTS {
            for (seed, desc) in surfaces(mode, element).into_iter().enumerate() {
                let l = Layout::new(&desc).unwrap();
                let mut tiled = vec![0u8; usize::try_from(l.size()).unwrap()];
                for sub in subresources(&l) {
                    let pitch = pitch_of(&l, sub);
                    let m = *l.mip(sub.mip).unwrap();
                    let len = usize::try_from(pitch.depth * u64::from(m.depth) + 64).unwrap();
                    let rows = pattern(len, seed + sub.mip as usize);
                    l.tile_subresource(&mut tiled, sub, &rows, pitch).unwrap();
                    let offset = 4usize;
                    let mut out = vec![0u8; len + offset];
                    let c = l.detile_constants(sub, offset as u64, pitch).unwrap();
                    c.run_model(&tiled, &mut out).unwrap();
                    let row_bytes = m.width as usize * element.bytes() as usize;
                    let (depth, row) = (
                        usize::try_from(pitch.depth).unwrap(),
                        usize::try_from(pitch.row).unwrap(),
                    );
                    for z in 0..m.depth as usize {
                        for y in 0..m.height as usize {
                            let at = z * depth + y * row;
                            let got = &out[offset + at..][..row_bytes];
                            assert_eq!(got, &rows[at..at + row_bytes], "{desc:?} {sub:?} {y}");
                        }
                    }
                }
            }
        }
    }
}

/// Series S's patterns, a surface's pipe and bank XOR and an array
/// slice's own bits reach the program as the CPU reference has them.
#[test]
fn the_model_follows_the_configuration_and_the_pipe_bank_xor() {
    for mode in [
        SwizzleMode::Sw64kbRX,
        SwizzleMode::Sw64kbZX,
        SwizzleMode::Sw4kbDX,
    ] {
        for element in ELEMENTS {
            let desc = SurfaceDesc {
                depth_or_array: 5,
                ..SurfaceDesc::texture_2d(300, 70, 4, element, mode)
            };
            let l = Layout::for_config(&desc, crate::AddrConfig::SERIES_S)
                .unwrap()
                .with_pipe_bank_xor(0x5a);
            assert_ne!(l.pipe_bank_xor(), 0);
            for sub in subresources(&l) {
                let c = l.detile_constants(sub, 0, pitch_of(&l, sub)).unwrap();
                let m = *l.mip(sub.mip).unwrap();
                for (x, y) in [(0, 0), (m.width - 1, 0), (m.width / 2, m.height - 1)] {
                    let reference = l.element_offset(sub.mip, x, y, sub.slice).unwrap();
                    assert_eq!(u64::from(c.source(x, y, 0)), reference, "{desc:?} {sub:?}");
                }
            }
        }
    }
}

#[test]
fn the_pass_refuses_what_it_cannot_address() {
    let none = SurfaceDesc::texture_2d(64, 64, 1, ElementBytes::B4, SwizzleMode::Sw4kbRX);
    let l = Layout::new(&none).unwrap();
    let sub = Subresource { mip: 0, slice: 0 };
    let pitch = LinearPitch {
        row: 256,
        depth: 256 * 64,
    };
    assert!(matches!(
        l.detile_constants(sub, 0, pitch),
        Err(AccessError::Unaddressable(_))
    ));
    let plain = SurfaceDesc::texture_2d(64, 64, 1, ElementBytes::B4, SwizzleMode::Sw4kbS);
    let l = Layout::new(&plain).unwrap();
    let narrow = LinearPitch {
        row: 252,
        depth: 252 * 64,
    };
    assert!(
        l.detile_constants(sub, 0, narrow).is_err(),
        "pitch below a row"
    );
    assert!(
        l.detile_constants(sub, 2, pitch).is_err(),
        "unaligned offset"
    );
    let far = Subresource { mip: 1, slice: 0 };
    assert!(l.detile_constants(far, 0, pitch).is_err(), "no such mip");
    let c = l.detile_constants(sub, 0, pitch).unwrap();
    assert_eq!(c.groups(), [8, 8, 1]);
    assert_eq!(c.words().len(), DETILE_CONSTANTS);
}

#[test]
fn small_elements_gather_into_words() {
    let desc = SurfaceDesc::texture_2d(13, 3, 1, ElementBytes::B1, SwizzleMode::Sw4kbS);
    let l = Layout::new(&desc).unwrap();
    let c = l
        .detile_constants(
            Subresource { mip: 0, slice: 0 },
            0,
            LinearPitch { row: 16, depth: 48 },
        )
        .unwrap();
    assert_eq!(c.threads(), [4, 3, 1], "13 one-byte elements take 4 words");
}
