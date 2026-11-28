//! The pipe and bank XOR modes: every pattern covers its block once
//! wherever the block lies, the layout's addresses and the CPU copies
//! agree element by element with a direct reading of the hardware's
//! pattern (as addrlib's `ComputeOffsetFromSwizzlePattern` and
//! `ComputeSurfaceAddrFromCoordMacroTiled` read it), and bytes go tiled to
//! linear to tiled unchanged, for both console configurations.

use super::tests::covers_block_once;
use super::*;
use crate::swizzle::{Pattern, pattern_of};
use crate::{ElementBytes, ElementTexels, LinearPitch, Subresource};
use SwizzleMode::{
    Sw4kbD, Sw4kbDX, Sw4kbS, Sw4kbSX, Sw64kbD, Sw64kbDT, Sw64kbDX, Sw64kbRX, Sw64kbS, Sw64kbST,
    Sw64kbSX, Sw64kbZX, Sw256bD, Sw256bS,
};

/// The XOR modes with a pattern (all but `4KB_R_X`).
const XOR_MODES: [SwizzleMode; 8] = [
    SwizzleMode::Sw4kbSX,
    SwizzleMode::Sw4kbDX,
    SwizzleMode::Sw64kbST,
    SwizzleMode::Sw64kbDT,
    SwizzleMode::Sw64kbZX,
    SwizzleMode::Sw64kbSX,
    SwizzleMode::Sw64kbDX,
    SwizzleMode::Sw64kbRX,
];

const CONFIGS: [AddrConfig; 2] = [AddrConfig::SERIES_X, AddrConfig::SERIES_S];

/// Block positions (whole blocks along X, Y and Z) whose high coordinate
/// bits the XOR terms read.
const PLACES: [[u32; 3]; 7] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [3, 5, 6],
    [255, 255, 7],
    [170, 85, 63],
];

fn volume(
    w: u32,
    h: u32,
    d: u32,
    mips: u32,
    element: ElementBytes,
    mode: SwizzleMode,
) -> SurfaceDesc {
    SurfaceDesc {
        dimension: Dimension::D3,
        depth_or_array: d,
        ..SurfaceDesc::texture_2d(w, h, mips, element, mode)
    }
}

#[test]
fn every_xor_pattern_covers_its_block_once_wherever_the_block_is() {
    for config in CONFIGS {
        for mode in XOR_MODES {
            for e in ElementBytes::ALL {
                let mut descs = vec![SurfaceDesc::texture_2d(1, 1, 1, e, mode)];
                if mode.allows_volume() {
                    descs.push(volume(1, 1, 1, 1, e, mode));
                }
                for d in descs {
                    let l = Layout::for_config(&d, config).unwrap();
                    let eq = l.equation().unwrap();
                    for at in PLACES {
                        let once = covers_block_once(eq, l.block(), at, e.log2());
                        assert!(once, "{} {d:?} at {at:?}", config.name());
                    }
                }
            }
        }
    }
}

/// The byte offset inside a block of whole coordinates (`x`, `y`, `z`)
/// read straight from the pattern: each address bit the parity of the
/// coordinate bits it names.
fn pattern_offset(pattern: &[Pattern; 16], x: u32, y: u32, z: u32) -> u32 {
    let mut offset = 0;
    for (bit, &[mx, my, mz]) in pattern.iter().enumerate() {
        let ones = (x & u32::from(mx)).count_ones()
            + (y & u32::from(my)).count_ones()
            + (z & u32::from(mz)).count_ones();
        offset |= (ones & 1) << bit;
    }
    offset
}

/// Element (`x`, `y`) of mip `mip` in array or depth slice `z`, as addrlib
/// makes the address: storage slice and mip offsets, the block index from
/// the coordinates without the tail's, and inside the block the pattern
/// of the coordinates with it, XOR the surface's pipe and bank XOR.
fn reference(layout: &Layout, pattern: &[Pattern; 16], mip: u32, x: u32, y: u32, z: u32) -> u64 {
    let place = layout.mip(mip).unwrap();
    let [bw, bh, bd] = layout.block();
    let slice = if layout.is_thick() { z / bd } else { z };
    let (tx, ty) = place.tail.map_or((0, 0), |t| (t.x, t.y));
    let block = u64::from(y / bh) * u64::from(place.pitch / bw) + u64::from(x / bw);
    let inside = pattern_offset(pattern, x + tx, y + ty, z) ^ layout.pipe_bank_xor();
    let start = u64::from(slice) * layout.slice_size() + place.offset;
    start + block * layout.alignment() + u64::from(inside)
}

/// Surfaces with a tail, an array, BC blocks, a 1D array, rows past the
/// first 256, and where the mode allows, volumes of more than one block.
fn surfaces(mode: SwizzleMode, e: ElementBytes) -> Vec<SurfaceDesc> {
    let mut all = vec![
        SurfaceDesc::texture_2d(37, 23, 6, e, mode),
        SurfaceDesc {
            depth_or_array: 3,
            ..SurfaceDesc::texture_2d(130, 70, 2, e, mode)
        },
        SurfaceDesc {
            texels: ElementTexels::Block4x4,
            ..SurfaceDesc::texture_2d(101, 66, 7, e, mode)
        },
        SurfaceDesc {
            dimension: Dimension::D1,
            depth_or_array: 2,
            ..SurfaceDesc::texture_2d(300, 1, 5, e, mode)
        },
        SurfaceDesc::texture_2d(20, 300, 1, e, mode),
    ];
    if mode.allows_volume() {
        all.push(volume(21, 13, 19, 5, e, mode));
        all.push(volume(40, 36, 40, 2, e, mode));
    }
    all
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

/// Checks `l` element by element against [`reference`]: its addresses, a
/// CPU detile of noise, and noise taken to linear rows and tiled back.
fn check_against_reference(layout: &Layout) {
    let desc = *layout.desc();
    let element_log2 = desc.element.log2();
    let thick = layout.is_thick();
    let pattern = pattern_of(desc.mode, element_log2, thick, layout.config()).unwrap();
    let tiled = noise(
        usize::try_from(layout.size()).unwrap(),
        u64::from(desc.width),
    );
    let linear_size = layout.tight_surface_size().unwrap();
    let mut linear = vec![0u8; usize::try_from(linear_size).unwrap()];
    layout.detile_surface(&tiled, &mut linear).unwrap();
    let mut again = vec![0u8; tiled.len()];
    layout.tile_surface(&mut again, &linear).unwrap();
    let bytes = desc.element.bytes() as usize;
    let mut at = 0usize;
    for slice in 0..layout.copy_slices() {
        for (mip, place) in (0..).zip(layout.mips()) {
            for z in slice..slice + place.depth {
                for y in 0..place.height {
                    for x in 0..place.width {
                        let want = reference(layout, &pattern, mip, x, y, z);
                        let got = layout.element_offset(mip, x, y, z);
                        assert_eq!(got, Ok(want), "{desc:?} {mip} ({x}, {y}, {z})");
                        let start = usize::try_from(want).unwrap();
                        let from = start..start + bytes;
                        assert_eq!(linear[at..at + bytes], tiled[from.clone()], "{desc:?}");
                        assert_eq!(again[from.clone()], tiled[from], "{desc:?}");
                        at += bytes;
                    }
                }
            }
        }
    }
    assert_eq!(at, linear.len());
}

#[test]
fn addresses_and_copies_match_a_direct_reading_of_the_pattern() {
    for (config, xor) in [
        (AddrConfig::SERIES_X, 0),
        (AddrConfig::SERIES_X, 0xff),
        (AddrConfig::SERIES_S, 0),
    ] {
        for mode in XOR_MODES {
            for e in ElementBytes::ALL {
                for d in surfaces(mode, e) {
                    let l = Layout::for_config(&d, config)
                        .unwrap()
                        .with_pipe_bank_xor(xor);
                    check_against_reference(&l);
                }
            }
        }
    }
}

/// An FNV-1a hash of the offsets inside a block (4 little-endian bytes
/// each) of a grid of whole coordinates: Z outermost, then Y, then X.
fn grid_hash(eq: &Equation) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for z in (0..64).step_by(5) {
        for y in (0..512).step_by(11) {
            for x in (0..512).step_by(13) {
                for byte in eq.offset(x, y, z).to_le_bytes() {
                    h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }
    h
}

/// One pattern's [`grid_hash`] for each element size: its mode, and
/// whether it is thick (3D `_S` or `_D`).
type Hashes = (SwizzleMode, bool, [u64; 5]);

/// The modes without XOR: the same rows for both configurations.
#[rustfmt::skip]
const PLAIN: [Hashes; 8] = [
    (Sw256bS, false, [
        0xddbf_44cc_a385_7a65, 0xbf35_46f9_e0fe_9a25, 0xaab8_5212_c3db_e225,
        0x5222_c383_fcbc_b125, 0xf187_314e_0c6b_3f25,
    ]),
    (Sw256bD, false, [
        0x71d2_7ece_17ef_3ae5, 0xbf35_46f9_e0fe_9a25, 0xd9af_4c9a_e7fb_6ea5,
        0x4242_d46b_ee68_6b25, 0xb5c5_1ca6_05de_6425,
    ]),
    (Sw4kbS, false, [
        0x7af8_e14b_1140_ec33, 0x343d_97ad_e86a_5dcf, 0xd6c0_90d1_3586_251d,
        0x8ce8_cccb_015e_405d, 0xf908_2868_04d4_dc65,
    ]),
    (Sw4kbD, false, [
        0x5900_7efd_9494_9a13, 0x343d_97ad_e86a_5dcf, 0x4a98_5d00_e76c_501d,
        0x0cd1_aecc_3b45_075d, 0xff9e_6ebd_8219_5f85,
    ]),
    (Sw64kbS, false, [
        0x409a_65b2_1509_2dd3, 0x786c_90bc_e3c1_ee4f, 0x6249_0325_c6e6_aefd,
        0x38f7_9f34_d003_33bd, 0xbba3_b563_3dbf_8805,
    ]),
    (Sw64kbD, false, [
        0x94ee_d523_1e10_6173, 0x786c_90bc_e3c1_ee4f, 0x6d22_8b0a_f5ab_15fd,
        0x7573_ef84_988a_afbd, 0x4d49_0d9c_1eaa_11a5,
    ]),
    (Sw4kbS, true, [
        0xb82b_617b_ed24_6611, 0xd6dd_395b_721d_2015, 0x5b96_f80d_54d1_7bd5,
        0x76e4_0829_2f9d_dc65, 0x8f89_fa22_4753_a3e5,
    ]),
    (Sw64kbS, true, [
        0xe081_0ea0_50e0_8f81, 0x0647_bd26_53ff_c0b5, 0xaff5_88ee_5688_3f75,
        0x5b4a_95d1_9682_c185, 0x3a11_de3f_2536_8a65,
    ]),
];

/// The XOR modes on Series X (16 pipes, 8 packers).
#[rustfmt::skip]
const SERIES_X_XOR: [Hashes; 12] = [
    (Sw4kbSX, false, [
        0xe4c5_d74b_fe9f_083b, 0xa613_56fe_274e_7107, 0xf1ce_5d7a_a28d_8875,
        0x1a1f_83f7_48ea_800d, 0xaac2_ff33_9de5_b2a9,
    ]),
    (Sw4kbDX, false, [
        0xbc74_338e_b2b3_0b1b, 0xa613_56fe_274e_7107, 0xe8ec_a818_c083_0a75,
        0x0cc9_0aef_df12_554d, 0xd12f_343f_9449_4769,
    ]),
    (Sw64kbSX, false, [
        0xded3_c396_7de1_521b, 0x53dd_0efd_e573_87a7, 0xa1f8_cee1_4ed2_3d15,
        0xa1c3_f9f5_ad20_074d, 0xb347_96f5_19b5_bde9,
    ]),
    (Sw64kbDX, false, [
        0x003b_0339_9789_6fbb, 0x53dd_0efd_e573_87a7, 0x3960_51fb_c2ee_3f95,
        0x6999_6668_a59f_388d, 0xe6e8_350b_5222_5c29,
    ]),
    (Sw64kbST, false, [
        0x982c_1989_ef1c_3e53, 0x19bc_cd60_6d76_4f47, 0x4b5d_8b79_6ba9_8415,
        0x2da0_af27_3a0c_d70d, 0xd730_7a02_7c70_f709,
    ]),
    (Sw64kbDT, false, [
        0xe838_7be4_18e6_f9b3, 0x19bc_cd60_6d76_4f47, 0xd186_65b5_a4d0_5f15,
        0xc2ca_2d6e_f189_8a8d, 0x4e43_8be7_078a_2de9,
    ]),
    (Sw64kbRX, false, [
        0xe56b_0b9a_c871_05c3, 0xf320_a6da_ead2_2447, 0x02da_6d50_a31f_18f7,
        0x1b21_0653_e33d_ddef, 0xf98f_81bb_613f_c32f,
    ]),
    (Sw64kbZX, false, [
        0xfaac_1a8f_3874_e1cb, 0x1af9_c854_fb0b_697f, 0xbbb4_69ba_e29e_a3d7,
        0x08c8_3971_8a87_b96f, 0xf98f_81bb_613f_c32f,
    ]),
    (Sw4kbSX, true, [
        0xb24d_f9de_04af_fb91, 0x7a07_37ce_dd72_b2d5, 0xbfe3_cd3a_40c0_f741,
        0x6d2d_739a_3a2d_3f39, 0x8159_4ff8_0a08_045a,
    ]),
    (Sw64kbSX, true, [
        0x6999_1c15_ceb6_18c1, 0xa41b_b349_b026_ce95, 0x29fb_9c12_f859_bdc1,
        0xde8c_87f9_cf08_88b9, 0x53f0_4985_24a9_f97a,
    ]),
    (Sw64kbST, true, [
        0xd82f_ede8_2665_ae79, 0xa3af_9e1f_dee6_f741, 0x63b2_426f_839a_6639,
        0x0cea_17c9_6829_6f29, 0x834e_ab96_30ea_a345,
    ]),
    (Sw64kbDX, true, [
        0xad74_a124_a6d8_a853, 0x7a8e_7dfb_ea64_3d5f, 0x6f17_9e5f_eb3e_3657,
        0xcec7_227a_b9bd_a19f, 0x9bfd_b26f_04e9_a4ef,
    ]),
];

/// The XOR modes on Series S (16 pipes, 4 packers).
#[rustfmt::skip]
const SERIES_S_XOR: [Hashes; 12] = [
    (Sw4kbSX, false, [
        0x47cf_f050_d5e8_0603, 0x88f1_20d9_2e84_3377, 0xe4ce_4ac6_c98c_d155,
        0xb2af_c84c_2efb_746d, 0xc2d3_738a_c8e6_d109,
    ]),
    (Sw4kbDX, false, [
        0x10e5_8d5b_20e4_7af3, 0x88f1_20d9_2e84_3377, 0x8e4b_0571_d081_ad55,
        0x5f1c_2f78_0e90_1ded, 0xdd4d_bbb9_5ca4_ba09,
    ]),
    (Sw64kbSX, false, [
        0xd579_98cf_2e8e_41a3, 0x76f7_7eaf_8ed8_d4f7, 0x7703_eb6f_1f1b_04b5,
        0xa68e_a041_2449_11cd, 0x201a_cfda_8d47_3489,
    ]),
    (Sw64kbDX, false, [
        0xde05_f416_c99d_15f3, 0x76f7_7eaf_8ed8_d4f7, 0xa5a0_ae93_8f22_5435,
        0x5403_d1d6_4b89_910d, 0xa831_6f0b_4a1d_e709,
    ]),
    (Sw64kbST, false, [
        0x982c_1989_ef1c_3e53, 0x19bc_cd60_6d76_4f47, 0x4b5d_8b79_6ba9_8415,
        0x2da0_af27_3a0c_d70d, 0xd730_7a02_7c70_f709,
    ]),
    (Sw64kbDT, false, [
        0xe838_7be4_18e6_f9b3, 0x19bc_cd60_6d76_4f47, 0xd186_65b5_a4d0_5f15,
        0xc2ca_2d6e_f189_8a8d, 0x4e43_8be7_078a_2de9,
    ]),
    (Sw64kbRX, false, [
        0x8b93_e4e2_ba60_6f83, 0x0bc5_a3f6_dca9_624f, 0x121a_5a52_e8b6_de2f,
        0xe785_e36d_cb31_f45f, 0x9f7d_e9ab_0b88_f00f,
    ]),
    (Sw64kbZX, false, [
        0x8c45_748e_8e48_0ccb, 0x2c9e_4906_677c_49ef, 0xc4a7_50f1_bd1b_419f,
        0x6264_e05a_0e18_fa1f, 0x84de_2a33_b880_148f,
    ]),
    (Sw4kbSX, true, [
        0xb24d_f9de_04af_fb91, 0x7a07_37ce_dd72_b2d5, 0xbfe3_cd3a_40c0_f741,
        0x6d2d_739a_3a2d_3f39, 0x8159_4ff8_0a08_045a,
    ]),
    (Sw64kbSX, true, [
        0x6999_1c15_ceb6_18c1, 0xa41b_b349_b026_ce95, 0x29fb_9c12_f859_bdc1,
        0xde8c_87f9_cf08_88b9, 0x53f0_4985_24a9_f97a,
    ]),
    (Sw64kbST, true, [
        0xd82f_ede8_2665_ae79, 0xa3af_9e1f_dee6_f741, 0x63b2_426f_839a_6639,
        0x0cea_17c9_6829_6f29, 0x834e_ab96_30ea_a345,
    ]),
    (Sw64kbDX, true, [
        0x355f_6246_bd7a_9f2b, 0xefac_6481_7ebe_f7cf, 0x4fef_35dd_3510_f08f,
        0x1324_a555_aadd_375f, 0xa7c0_0089_d597_46cf,
    ]),
];

/// [`grid_hash`] of every pattern, by element size, as computed from
/// addrlib's own tables (`GFX10_SW_*_RBPLUS_PATINFO` and the nibble
/// tables, evaluated as `ComputeOffsetFromSwizzlePattern` does) by a script
/// kept outside the tree.
#[test]
fn every_pattern_matches_addrlib() {
    let tables: [(AddrConfig, &[Hashes]); 4] = [
        (AddrConfig::SERIES_X, &PLAIN),
        (AddrConfig::SERIES_S, &PLAIN),
        (AddrConfig::SERIES_X, &SERIES_X_XOR),
        (AddrConfig::SERIES_S, &SERIES_S_XOR),
    ];
    for (config, cases) in tables {
        for &(mode, thick, hashes) in cases {
            for (e, want) in (0..).zip(hashes) {
                let eq = equation(mode, e, thick, config).unwrap();
                let what = format!("{} {mode:?} thick {thick} element log2 {e}", config.name());
                assert_eq!(grid_hash(&eq), want, "{what}");
            }
        }
    }
}

/// addrlib keeps the pipe bits and, in 64 KiB blocks with 16 pipes, two
/// bank bits above two column bits; 4 KiB blocks keep the pipe bits only.
#[test]
fn the_pipe_bank_xor_is_masked_as_the_block_allows() {
    let at = |mode, xor| {
        let l = Layout::new(&SurfaceDesc::texture_2d(
            256,
            256,
            1,
            ElementBytes::B4,
            mode,
        ))
        .unwrap()
        .with_pipe_bank_xor(xor);
        (l.pipe_bank_xor(), l.element_offset(0, 0, 0, 0).unwrap())
    };
    assert_eq!(at(SwizzleMode::Sw64kbRX, 0xff), (0xcf00, 0xcf00));
    assert_eq!(at(SwizzleMode::Sw64kbRX, 0x30), (0, 0));
    assert_eq!(at(SwizzleMode::Sw4kbSX, 0xff), (0x0f00, 0x0f00));
    assert_eq!(
        at(SwizzleMode::Sw64kbS, 0xff),
        (0, 0),
        "no XOR, no XOR bits"
    );
    let mask = AddrConfig::SERIES_X.pipe_bank_mask(16);
    assert_eq!(mask, 0xcf);
}

/// A 256x256 RGBA8 render target array in `64KB_R_X` on Series X: the
/// column of the second block toggles bits 8 and 15 of its address
/// (`Y4^X7^Y7`, `Y6^X7`), and the second slice bit 11 (`Z0^X5^Y6`).
#[test]
fn hand_checked_render_target_addresses() {
    let d = SurfaceDesc {
        depth_or_array: 2,
        ..SurfaceDesc::texture_2d(256, 256, 1, ElementBytes::B4, SwizzleMode::Sw64kbRX)
    };
    let l = Layout::new(&d).unwrap();
    assert_eq!(l.config(), AddrConfig::SERIES_X);
    assert_eq!(l.element_offset(0, 128, 0, 0), Ok(65536 + 0x8100));
    assert_eq!(l.element_offset(0, 0, 0, 1), Ok(l.slice_size() + 0x800));
    assert_eq!(l.element_offset(0, 1, 0, 0), Ok(4));
    // The second slice's first element is the first of its rows.
    let sub = Subresource { mip: 0, slice: 1 };
    let tiled = noise(usize::try_from(l.size()).unwrap(), 9);
    let pitch = LinearPitch {
        row: 1024,
        depth: 1024 * 256,
    };
    let mut rows = vec![0u8; 256 * 1024];
    l.detile_subresource(&tiled, sub, &mut rows, pitch).unwrap();
    let at = usize::try_from(l.slice_size()).unwrap() + 0x800;
    assert_eq!(rows[..4], tiled[at..at + 4]);
}
