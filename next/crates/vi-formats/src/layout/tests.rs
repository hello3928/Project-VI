use super::*;
use crate::{ElementBytes, ElementTexels, Samples};

fn desc(w: u32, h: u32, mips: u32, bytes: u32, mode: SwizzleMode) -> SurfaceDesc {
    SurfaceDesc::texture_2d(w, h, mips, ElementBytes::from_bytes(bytes).unwrap(), mode)
}

fn volume(w: u32, h: u32, d: u32, mips: u32, bytes: u32, mode: SwizzleMode) -> SurfaceDesc {
    SurfaceDesc {
        dimension: Dimension::D3,
        depth_or_array: d,
        ..desc(w, h, mips, bytes, mode)
    }
}

/// Whether `eq` maps the elements of a block of extent `block`, at block
/// position `at` (whole blocks along X, Y and Z), one to one onto the
/// block's elements of 2^`e` bytes.
pub(crate) fn covers_block_once(
    eq: &Equation,
    block: [u32; 3],
    at: [u32; 3],
    element_log2: u32,
) -> bool {
    let elements = block[0] * block[1] * block[2];
    let mut seen = vec![false; elements as usize];
    for z in 0..block[2] {
        for y in 0..block[1] {
            for x in 0..block[0] {
                let [bx, by, bz] = [0, 1, 2].map(|a| at[a] * block[a]);
                let offset = eq.offset(bx + x, by + y, bz + z);
                let index = (offset >> element_log2) as usize;
                let aligned = offset & ((1 << element_log2) - 1) == 0;
                if index >= seen.len() || !aligned || seen[index] {
                    return false;
                }
                seen[index] = true;
            }
        }
    }
    true
}

#[test]
fn every_block_holds_its_size_in_elements_and_its_equation_covers_it() {
    for mode in SwizzleMode::ALL {
        if mode == SwizzleMode::Linear {
            continue;
        }
        for e in ElementBytes::ALL {
            let l = Layout::new(&SurfaceDesc::texture_2d(1, 1, 1, e, mode)).unwrap();
            let [w, h, d] = l.block();
            assert_eq!(
                u64::from(w * h * d) << e.log2(),
                l.alignment(),
                "{mode:?} {e:?}"
            );
            if let Some(eq) = l.equation() {
                assert!(covers_block_once(eq, l.block(), [0; 3], e.log2()));
            }
            if !mode.allows_volume() {
                continue;
            }
            let l = Layout::new(&volume(1, 1, 1, 1, e.bytes(), mode)).unwrap();
            let [w, h, d] = l.block();
            assert_eq!(
                u64::from(w * h * d) << e.log2(),
                l.alignment(),
                "3D {mode:?} {e:?}"
            );
            if let Some(eq) = l.equation() {
                let once = covers_block_once(eq, l.block(), [0; 3], e.log2());
                assert!(once, "3D {mode:?} {e:?}");
            }
        }
    }
}

/// A 4 KiB `S` block of 16-byte elements is 16x16 with y first; blocks
/// follow each other row by row.
#[test]
fn hand_checked_addresses() {
    let l = Layout::new(&desc(128, 128, 1, 4, SwizzleMode::Sw64kbD)).unwrap();
    assert_eq!(l.element_offset(0, 1, 0, 0), Ok(1 << 2));
    assert_eq!(l.element_offset(0, 4, 0, 0), Ok(1 << 6));
    assert_eq!(l.element_offset(0, 0, 4, 0), Ok(1 << 7));
    assert_eq!(l.element_offset(0, 0, 8, 0), Ok(1 << 8));
    assert_eq!(l.element_offset(0, 64, 64, 0), Ok((1 << 15) | (1 << 14)));
    let l = Layout::new(&desc(32, 32, 1, 16, SwizzleMode::Sw4kbS)).unwrap();
    assert_eq!(l.block(), [16, 16, 1]);
    assert_eq!(l.element_offset(0, 0, 1, 0), Ok(1 << 4));
    assert_eq!(l.element_offset(0, 1, 0, 0), Ok(1 << 6));
    assert_eq!(l.element_offset(0, 16, 0, 0), Ok(4096));
    assert_eq!(l.element_offset(0, 0, 16, 0), Ok(8192));
    let l = Layout::new(&desc(30, 20, 1, 4, SwizzleMode::Linear)).unwrap();
    assert_eq!(l.mips()[0].pitch, 64);
    assert_eq!(l.element_offset(0, 3, 2, 0), Ok((2 * 64 + 3) * 4));
}

/// A 256x256 BC7 chain in 64 KiB `D`: one tail block holding mips 1-8,
/// then mip 0; mip 1 sits at x = 32 elements, 32 KiB into the tail.
#[test]
fn the_mip_tail_comes_first() {
    let bc7 = SurfaceDesc {
        texels: ElementTexels::Block4x4,
        ..desc(256, 256, 9, 16, SwizzleMode::Sw64kbD)
    };
    let l = Layout::new(&bc7).unwrap();
    assert_eq!(l.first_tail_mip(), 1);
    assert_eq!(l.size(), 2 * 65536);
    assert_eq!(l.mips()[0].offset, 65536);
    let tail = MipTail {
        offset: 32768,
        x: 32,
        y: 0,
    };
    assert_eq!(l.mips()[1].tail, Some(tail));
    assert_eq!(l.element_offset(1, 0, 0, 0), Ok(32768));
    // 4 KiB blocks hold fewer tail mips: 16x16-element mips stay outside.
    let l = Layout::new(&desc(64, 64, 9, 16, SwizzleMode::Sw4kbS)).unwrap();
    assert_eq!(l.first_tail_mip(), 3);
    assert_eq!(l.mips()[2].offset, 4096);
    assert_eq!(l.mips()[1].offset, 8192);
    assert_eq!(l.mips()[0].offset, 8192 + 16384);
}

/// 16x16x64 in 64 KiB `S` blocks of 32x32x16 is four slabs of one block,
/// each holding its depth slices of the whole chain in its tail.
/// Addresses from addrlib.
#[test]
fn deep_volumes_keep_their_chain_in_each_slabs_tail() {
    let l = Layout::new(&volume(16, 16, 64, 4, 4, SwizzleMode::Sw64kbS)).unwrap();
    assert_eq!(l.block(), [32, 32, 16]);
    assert_eq!((l.first_tail_mip(), l.size()), (0, 4 * 65536));
    for (mip, x, y, z, address) in [
        (0, 0, 0, 0, 32768),
        (0, 0, 0, 15, 42128),
        (0, 0, 0, 16, 65536 + 32768),
        (0, 15, 15, 63, 3 * 65536 + 49148),
        (1, 0, 0, 0, 16384),
        (1, 0, 0, 16, 65536 + 16384),
        (1, 0, 0, 31, 65536 + 25744),
        (2, 0, 0, 0, 4096),
        (3, 1, 1, 7, 3740),
    ] {
        let at = l.element_offset(mip, x, y, z);
        assert_eq!(at, Ok(address), "mip {mip} ({x},{y},{z})");
    }
}

/// Layouts as AMD's addrlib computes them (Mesa `src/amd/addrlib` at
/// ed09d38, `Addr2ComputeSurfaceInfo` and `Addr2ComputeSurfaceAddrFromCoord`,
/// Navi 21 settings, no pipe-bank XOR): the surface size, the first mip in
/// the tail, and an FNV-1a hash of the address of every element (mips in
/// order, then slices, rows and columns; 8 little-endian bytes each).
#[test]
fn layouts_match_addrlib() {
    use Dimension::{D1, D2, D3};
    use SwizzleMode::{Linear, Sw4kbD, Sw4kbS, Sw64kbD, Sw64kbS, Sw256bD, Sw256bS};
    #[rustfmt::skip]
    let cases = [
        // mode, dimension, element bytes, texels per element side,
        // [width, height, depth or array], mips, (size, first tail mip, hash)
        (Sw256bS, D2, 1, 1, [83, 31, 1], 6, (5120, 6, 0x435e_9cad_96ff_dd81)),
        (Sw256bD, D2, 16, 4, [109, 71, 1], 6, (13824, 6, 0xbc2b_b84f_c528_7cb3)),
        (Sw4kbS, D2, 8, 1, [250, 175, 1], 8, (495_616, 4, 0x1e87_7240_4dcd_c56e)),
        (Sw4kbS, D2, 16, 1, [70, 70, 3], 4, (479_232, 4, 0xf948_6d1d_511c_d75c)),
        (Sw4kbD, D2, 1, 1, [33, 17, 1], 6, (8192, 1, 0xaae1_0e3f_15a1_892e)),
        (Sw64kbS, D2, 2, 1, [40, 9, 1], 3, (65536, 0, 0xf7a3_7fe6_41c2_d565)),
        (Sw64kbS, D2, 4, 1, [100, 60, 6], 7, (786_432, 1, 0xe6b7_50a0_b65e_09a3)),
        (Sw64kbS, D2, 8, 1, [65, 33, 1], 7, (131_072, 1, 0xdf0a_7ddb_9b93_41ee)),
        (Sw64kbD, D2, 16, 4, [256, 256, 1], 9, (131_072, 1, 0xe569_7630_03d8_3e28)),
        (Sw64kbD, D2, 4, 1, [100, 60, 1], 7, (131_072, 1, 0xb1db_1641_adaf_77a6)),
        (Sw64kbD, D2, 1, 1, [255, 129, 2], 8, (262_144, 1, 0xd706_42f5_9a01_5115)),
        (Linear, D2, 4, 1, [30, 20, 1], 5, (10240, 5, 0x819a_9c12_81e6_40f2)),
        (Linear, D2, 2, 1, [17, 9, 3], 5, (15360, 5, 0xbf1a_74f1_7803_df62)),
        (Linear, D1, 4, 1, [1000, 1, 1], 10, (9216, 10, 0xd37e_f9ac_a5de_cab4)),
        (Sw4kbS, D3, 4, 1, [64, 32, 16], 7, (188_416, 3, 0xf06b_d42a_7183_90e6)),
        (Sw4kbS, D3, 4, 1, [4, 4, 16], 5, (8192, 0, 0xbf87_001b_ad72_d375)),
        (Sw4kbS, D3, 1, 1, [1, 1, 17], 2, (8192, 0, 0xcdf4_4ee3_33e5_e03d)),
        (Sw64kbS, D3, 4, 1, [16, 16, 64], 4, (262_144, 0, 0x5d1a_a7af_c371_e8e5)),
        (Sw64kbS, D3, 1, 1, [8, 8, 128], 4, (262_144, 0, 0x8fec_f010_6542_6225)),
        (Sw64kbS, D3, 16, 1, [33, 17, 40], 6, (1_966_080, 3, 0xec9c_fd44_b89c_2fd5)),
        (Linear, D3, 4, 1, [9, 7, 5], 3, (16640, 3, 0x6d5b_351d_4a3d_7b5a)),
    ];
    for (mode, dimension, bytes, side, [width, height, depth], mips, expected) in cases {
        let d = SurfaceDesc {
            dimension,
            width,
            height,
            depth_or_array: depth,
            mips,
            element: ElementBytes::from_bytes(bytes).unwrap(),
            texels: ElementTexels::from_side(side).unwrap(),
            samples: Samples::X1,
            mode,
        };
        let l = Layout::new(&d).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (mip, m) in (0..).zip(l.mips()) {
            for z in 0..l.depth_of(m) {
                for y in 0..m.height {
                    for x in 0..m.width {
                        for byte in l.element_offset(mip, x, y, z).unwrap().to_le_bytes() {
                            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                        }
                    }
                }
            }
        }
        assert_eq!((l.size(), l.first_tail_mip(), h), expected, "{d:?}");
    }
}

#[test]
fn multisampled_surfaces_are_sized_but_not_addressed() {
    let single = desc(256, 256, 1, 4, SwizzleMode::Sw64kbRX);
    let one = Layout::new(&single).unwrap();
    for samples in [Samples::X2, Samples::X4, Samples::X8] {
        let l = Layout::new(&SurfaceDesc { samples, ..single }).unwrap();
        assert_eq!(l.size(), one.size() * u64::from(samples.count()));
        assert!(!l.is_addressable());
        assert_eq!(
            l.element_offset(0, 0, 0, 0),
            Err(AccessError::Unaddressable(SwizzleMode::Sw64kbRX))
        );
    }
}

/// 4-byte depth in 128x128 blocks; the XOR modes are sized as the plain
/// ones are.
#[test]
fn xor_modes_are_sized_like_their_plain_counterparts() {
    let l = Layout::new(&desc(1920, 1080, 1, 4, SwizzleMode::Sw64kbZX)).unwrap();
    assert_eq!(l.size(), 1920 * 1152 * 4);
    assert!(l.is_addressable());
    let none = Layout::new(&desc(1920, 1080, 1, 4, SwizzleMode::Sw4kbRX)).unwrap();
    assert!(!none.is_addressable(), "no GFX10 pattern for 4KB_R_X");
    for (plain, xor) in [
        (SwizzleMode::Sw4kbS, SwizzleMode::Sw4kbSX),
        (SwizzleMode::Sw4kbD, SwizzleMode::Sw4kbDX),
        (SwizzleMode::Sw64kbS, SwizzleMode::Sw64kbSX),
        (SwizzleMode::Sw64kbD, SwizzleMode::Sw64kbDX),
        (SwizzleMode::Sw64kbS, SwizzleMode::Sw64kbST),
    ] {
        let a = Layout::new(&desc(300, 200, 9, 8, plain)).unwrap();
        let b = Layout::new(&desc(300, 200, 9, 8, xor)).unwrap();
        assert_eq!((a.size(), a.mips()), (b.size(), b.mips()), "{xor:?}");
    }
}

#[test]
fn the_largest_surfaces_are_sized_without_overflow() {
    for mode in [SwizzleMode::Linear, SwizzleMode::Sw64kbDX] {
        let d = desc(MAX_EXTENT_TEST, MAX_EXTENT_TEST, 15, 16, mode);
        let l = Layout::new(&SurfaceDesc {
            depth_or_array: MAX_EXTENT_TEST,
            ..d
        })
        .unwrap();
        assert!(l.size() >= u64::from(MAX_EXTENT_TEST).pow(3) * 16);
    }
}

const MAX_EXTENT_TEST: u32 = crate::MAX_EXTENT;

#[test]
fn bad_coordinates_are_refused() {
    let l = Layout::new(&desc(64, 64, 2, 4, SwizzleMode::Sw4kbS)).unwrap();
    assert_eq!(
        l.element_offset(2, 0, 0, 0),
        Err(AccessError::NoMip { mip: 2, mips: 2 })
    );
    assert!(matches!(
        l.element_offset(1, 32, 0, 0),
        Err(AccessError::Outside { .. })
    ));
    assert!(matches!(
        l.element_offset(0, 0, 0, 1),
        Err(AccessError::Outside { .. })
    ));
    assert!(Layout::new(&desc(0, 4, 1, 4, SwizzleMode::Sw4kbS)).is_err());
}

/// Synthetic surfaces for one mode and element size: odd extents, a mip
/// tail, an array, block compression, a 1D array, several blocks and,
/// where the mode allows, a volume.
fn pinned_surfaces(mode: SwizzleMode, element: ElementBytes) -> Vec<SurfaceDesc> {
    let mut all = vec![
        SurfaceDesc::texture_2d(37, 23, 6, element, mode),
        SurfaceDesc {
            depth_or_array: 3,
            ..SurfaceDesc::texture_2d(64, 64, 7, element, mode)
        },
        SurfaceDesc {
            texels: ElementTexels::Block4x4,
            ..SurfaceDesc::texture_2d(101, 66, 7, element, mode)
        },
        SurfaceDesc {
            dimension: Dimension::D1,
            depth_or_array: 2,
            ..SurfaceDesc::texture_2d(300, 1, 5, element, mode)
        },
        SurfaceDesc::texture_2d(300, 200, 1, element, mode),
    ];
    if mode.allows_volume() {
        all.push(volume(21, 13, 19, 5, element.bytes(), mode));
    }
    all
}

/// An FNV-1a hash, continuing from `h`, of every element's address in
/// `l`: mips in order, then slices, rows and columns; 8 little-endian
/// bytes each.
fn address_hash(l: &Layout, mut h: u64) -> u64 {
    for (mip, m) in (0..).zip(l.mips()) {
        for z in 0..l.depth_of(m) {
            for y in 0..m.height {
                for x in 0..m.width {
                    for byte in l.element_offset(mip, x, y, z).unwrap().to_le_bytes() {
                        h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                    }
                }
            }
        }
    }
    h
}

/// The addresses of the modes without pipe and bank XOR as they were
/// checked against addrlib and the old runtime: one hash per mode and
/// element size over [`pinned_surfaces`].
#[test]
fn plain_mode_addresses_stay_as_they_were() {
    use SwizzleMode::{Linear, Sw4kbD, Sw4kbS, Sw64kbD, Sw64kbS, Sw256bD, Sw256bS};
    #[rustfmt::skip]
    let expected: [(SwizzleMode, [u64; 5]); 7] = [
        // 1, 2, 4, 8 and 16 bytes per element.
        (Linear, [
            0xf26f_0d61_9837_d227, 0x371e_540a_cb60_ed0f, 0x9f83_57f1_eff9_3a3f,
            0x0668_15f8_d40e_466c, 0x555e_6a0f_2071_2e39,
        ]),
        (Sw256bS, [
            0x2a19_3817_b847_1a7a, 0x4774_b680_7cfd_bb95, 0x9297_3160_1872_39a1,
            0xe376_2c0f_605c_bc3e, 0x1926_1c0e_7eb9_6d96,
        ]),
        (Sw256bD, [
            0xf270_aa19_c82a_3612, 0x4774_b680_7cfd_bb95, 0x5958_ce64_b02d_a5a1,
            0x73d0_80c7_de71_481e, 0xb29a_81a3_6e4e_c716,
        ]),
        (Sw4kbS, [
            0x8263_53b6_e9ca_8078, 0xe7b4_d186_c495_fe57, 0x6fa8_9338_5257_4fbe,
            0x648d_3fd3_26d0_ee67, 0x8881_c177_d37c_63af,
        ]),
        (Sw4kbD, [
            0xa815_834d_bf7b_a798, 0xfd4f_3d1d_1c2d_3e70, 0x6122_3f25_f594_55f8,
            0xabdc_3e41_5b8b_270a, 0xe550_7185_47cf_819d,
        ]),
        (Sw64kbS, [
            0x5206_05ca_9c50_68b1, 0xcfec_464c_7e85_92db, 0x96b9_795c_0b9d_6017,
            0xafb4_c16d_a591_8fd3, 0xac9e_52a0_ca98_62aa,
        ]),
        (Sw64kbD, [
            0xe156_a58a_37e0_8959, 0x6979_d8f7_f2dd_773d, 0xa993_d92c_ab0a_a437,
            0xfeb2_911d_b6e8_9c08, 0xe9fa_e60b_228b_feb1,
        ]),
    ];
    for (mode, hashes) in expected {
        for (want, element) in hashes.into_iter().zip(ElementBytes::ALL) {
            let got = pinned_surfaces(mode, element)
                .iter()
                .fold(0xcbf2_9ce4_8422_2325, |h, d| {
                    address_hash(&Layout::new(d).unwrap(), h)
                });
            assert_eq!(got, want, "{mode:?} {element:?}");
        }
    }
}
