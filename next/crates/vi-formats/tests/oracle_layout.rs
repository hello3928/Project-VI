//! The old runtime's texture layouts (`crates/pvi-formats`) are the oracle:
//! for the same synthetic description, `vi-formats` accepts or refuses it
//! alike, computes the same layout, the same address for every element,
//! and detiles the same bytes.

#![allow(clippy::unwrap_used, reason = "a test stops at the first wrong value")]

use pvi_formats::texture as old;
use vi_formats::{
    Dimension, ElementBytes, ElementTexels, Layout, LinearPitch, Samples, Subresource, SurfaceDesc,
    SwizzleMode,
};

/// A small deterministic generator (xorshift64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u32) -> u32 {
        u32::try_from(self.next() % u64::from(n)).unwrap()
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[usize::try_from(self.next() % 1024).unwrap() % from.len()]
    }
}

/// Raw values as a title would pass them, valid and not.
#[derive(Debug, Clone, Copy)]
struct Raw {
    dimension: Dimension,
    width: u32,
    height: u32,
    depth: u32,
    mips: u32,
    element_bytes: u32,
    side: u32,
    samples: u32,
    mode: u32,
}

impl Raw {
    fn random(rng: &mut Rng) -> Raw {
        let dimension = rng.pick(&[Dimension::D1, Dimension::D2, Dimension::D2, Dimension::D3]);
        let extent = |rng: &mut Rng| match rng.below(8) {
            0 => 1 + rng.below(4),
            1..=5 => 1 + rng.below(200),
            6 => 1 << rng.below(9),
            _ => rng.pick(&[0, 1000, 16384, 16385]),
        };
        let width = extent(rng);
        let height = if dimension == Dimension::D1 && rng.below(8) != 0 {
            1
        } else {
            extent(rng)
        };
        let depth = match (dimension, rng.below(3)) {
            (_, 0) => 1,
            (Dimension::D3, _) => 1 + rng.below(40),
            _ => 1 + rng.below(5),
        };
        Raw {
            dimension,
            width,
            height,
            depth,
            mips: rng.pick(&[1, 1, 2, 3, 5, 7, 9, 12, 16, 0, 17]),
            element_bytes: rng.pick(&[1, 2, 4, 8, 16, 1, 2, 4, 8, 16, 3, 0]),
            side: rng.pick(&[1, 1, 1, 4, 4, 2]),
            samples: rng.pick(&[1, 1, 1, 1, 1, 1, 2, 4, 8, 3]),
            mode: rng.pick(&[
                0, 1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 23, 24, 25, 26, 27, 3, 11, 30,
            ]),
        }
    }

    fn old(self) -> old::Desc {
        old::Desc {
            dimension: match self.dimension {
                Dimension::D1 => old::Dimension::Tex1d,
                Dimension::D2 => old::Dimension::Tex2d,
                Dimension::D3 => old::Dimension::Tex3d,
            },
            width: self.width,
            height: self.height,
            depth: self.depth,
            mips: self.mips,
            element_bytes: self.element_bytes,
            block: self.side,
            samples: self.samples,
            swizzle: old::Swizzle(self.mode),
        }
    }

    fn desc(self) -> Option<SurfaceDesc> {
        Some(SurfaceDesc {
            dimension: self.dimension,
            width: self.width,
            height: self.height,
            depth_or_array: self.depth,
            mips: self.mips,
            element: ElementBytes::from_bytes(self.element_bytes).ok()?,
            texels: ElementTexels::from_side(self.side).ok()?,
            samples: Samples::from_count(self.samples).ok()?,
            mode: SwizzleMode::from_hw(self.mode).ok()?,
        })
    }
}

fn same_layout(new: &Layout, old: &old::Layout, raw: &Raw) {
    let what = format!("{raw:?}");
    assert_eq!(new.size(), old.size, "size {what}");
    assert_eq!(new.alignment(), old.alignment, "alignment {what}");
    assert_eq!(new.block(), old.block, "block {what}");
    assert_eq!(new.is_thick(), old.thick, "thick {what}");
    assert_eq!(new.slices(), old.slices, "slices {what}");
    assert_eq!(new.slice_size(), old.slice_size, "slice size {what}");
    assert_eq!(new.first_tail_mip(), old.first_tail_mip, "tail {what}");
    // The old runtime addresses no XOR mode; this crate addresses those
    // too, and everything the old one does.
    let more = new.desc().mode.is_xor() && new.desc().samples == Samples::X1;
    let expected = old.addressable() || (more && new.desc().mode != SwizzleMode::Sw4kbRX);
    assert_eq!(new.is_addressable(), expected, "addressable {what}");
    assert_eq!(new.mips().len(), old.mips.len(), "mips {what}");
    for (i, (n, o)) in new.mips().iter().zip(&old.mips).enumerate() {
        let n_fields = (
            n.width,
            n.height,
            n.depth,
            n.pitch,
            n.rows,
            n.depth_pitch,
            n.offset,
        );
        let o_fields = (
            o.width,
            o.height,
            o.depth,
            o.pitch,
            o.rows,
            o.depth_pitch,
            o.offset,
        );
        assert_eq!(n_fields, o_fields, "mip {i} {what}");
        let n_tail = n.tail.map(|t| (t.offset, t.x, t.y));
        let o_tail = o.tail.map(|t| (t.offset, t.x, t.y));
        assert_eq!(n_tail, o_tail, "mip {i} tail {what}");
    }
}

/// Elements a full address comparison visits.
fn elements(new: &Layout) -> u64 {
    let slices = u64::from(new.desc().depth_or_array);
    new.mips()
        .iter()
        .map(|m| u64::from(m.width) * u64::from(m.height) * slices.max(u64::from(m.depth)))
        .sum()
}

fn same_addresses(new: &Layout, old: &old::Layout, raw: &Raw) {
    for (mip, m) in (0..).zip(new.mips()) {
        let depth = if raw.dimension == Dimension::D3 {
            m.depth
        } else {
            raw.depth
        };
        for z in 0..depth {
            for y in 0..m.height {
                for x in 0..m.width {
                    let n = new.element_offset(mip, x, y, z).unwrap();
                    let o = old.offset(mip, x, y, z).unwrap();
                    assert_eq!(n, o, "mip {mip} ({x},{y},{z}) {raw:?}");
                }
            }
        }
    }
}

/// Detiles every subresource of one random surface with both and compares
/// the rows, including the padding the copies must leave alone.
fn same_detile(new: &Layout, old: &old::Layout, rng: &mut Rng) {
    let size = usize::try_from(new.size()).unwrap();
    let tiled: Vec<u8> = (0..size).map(|_| rng.next().to_le_bytes()[0]).collect();
    for slice in 0..new.copy_slices() {
        for (mip, m) in (0..).zip(new.mips()) {
            let n = new.desc().element.bytes() as usize;
            let row = m.width as usize * n + rng.below(9) as usize;
            let plane = row * m.height as usize + rng.below(5) as usize;
            let len = plane * m.depth as usize;
            let (mut a, mut b) = (vec![0x5a; len], vec![0x5a; len]);
            let pitch = LinearPitch {
                row: row as u64,
                depth: plane as u64,
            };
            new.detile_subresource(&tiled, Subresource { mip, slice }, &mut a, pitch)
                .unwrap();
            old.detile(&tiled, mip, slice, &mut b, row, plane).unwrap();
            assert!(a == b, "mip {mip} slice {slice} {:?}", new.desc());
        }
    }
}

#[test]
fn layouts_addresses_and_detiling_match_the_old_crate() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut compared, mut refused, mut addressed) = (0, 0, 0);
    for _ in 0..30_000 {
        let raw = Raw::random(&mut rng);
        let old = old::Layout::new(&raw.old());
        let new = raw.desc().map(|d| Layout::new(&d));
        let (old, new) = match (old, new) {
            (Err(_), None | Some(Err(_))) => {
                refused += 1;
                continue;
            }
            (Ok(old), Some(Ok(new))) => (old, new),
            (old, new) => panic!("{raw:?}: old {old:?}, new {new:?}"),
        };
        same_layout(&new, &old, &raw);
        compared += 1;
        if old.addressable() && elements(&new) < 60_000 && new.size() < (8 << 20) {
            same_addresses(&new, &old, &raw);
            same_detile(&new, &old, &mut rng);
            addressed += 1;
        }
    }
    println!("{compared} layouts compared, {addressed} addressed, {refused} refused by both");
    assert!(compared > 5000 && refused > 5000 && addressed > 2000);
}

/// Every mode, element size and texel block, square power-of-two chains
/// and odd ones, as arrays: every mode's layout and, where it addresses,
/// every element's address.
#[test]
fn every_mode_and_element_size_matches_the_old_crate() {
    for mode in SwizzleMode::ALL {
        for element in ElementBytes::ALL {
            for (w, h, depth, mips, side) in [
                (256, 256, 1, 9, 1),
                (1024, 1024, 1, 11, 4),
                (97, 45, 3, 7, 1),
                (2048, 64, 2, 12, 1),
                (5, 300, 1, 9, 4),
            ] {
                for dimension in [Dimension::D2, Dimension::D3] {
                    let raw = Raw {
                        dimension,
                        width: w,
                        height: h,
                        depth: if dimension == Dimension::D3 { 9 } else { depth },
                        mips,
                        element_bytes: element.bytes(),
                        side,
                        samples: 1,
                        mode: mode.hw(),
                    };
                    let old = old::Layout::new(&raw.old());
                    let new = Layout::new(&raw.desc().unwrap());
                    let (Ok(old), Ok(new)) = (old, new) else {
                        assert!(dimension == Dimension::D3 && !mode.allows_volume());
                        continue;
                    };
                    same_layout(&new, &old, &raw);
                    if old.addressable() && elements(&new) < 400_000 {
                        same_addresses(&new, &old, &raw);
                    }
                }
            }
        }
    }
}
