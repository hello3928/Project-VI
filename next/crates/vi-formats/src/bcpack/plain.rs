//! BC1, BC3, BC4 and BC5: endpoints and indices are small unsigned values,
//! each the sum of its residual and its reference modulo its width.

use super::BcPackError;
use super::blocks::{HISTORY, Plain, pick, references, zigzag};
use super::lanes::Records;
use super::tables::{DICTIONARY, Tables};

/// One plain format.
pub(super) struct PlainFormat {
    /// Bits of each endpoint element.
    ep: [u8; 8],
    /// Bits of each index element.
    ix: [u8; 32],
    /// Whether the references take two symbols each.
    paired: bool,
    /// Bytes of one BC block.
    pub(super) block: usize,
    residual: fn(&Tables, &[u8]) -> Plain,
    pack: fn(&Plain, &mut [u8]),
    dictionary: fn(&Tables) -> &[Plain; DICTIONARY],
}

const fn index_bits(three: usize, two: usize) -> [u8; 32] {
    let mut ix = [0; 32];
    let mut k = 0;
    while k < three + two {
        ix[k] = if k < three { 3 } else { 2 };
        k += 1;
    }
    ix
}

pub(super) const BC1: PlainFormat = PlainFormat {
    ep: [5, 6, 5, 5, 6, 5, 0, 0],
    ix: index_bits(0, 16),
    paired: false,
    block: 8,
    residual: bc1_residual,
    pack: bc1_pack,
    dictionary: |t| &t.bc1,
};

pub(super) const BC3: PlainFormat = PlainFormat {
    ep: [5, 6, 5, 5, 6, 5, 8, 8],
    ix: index_bits(16, 16),
    paired: true,
    block: 16,
    residual: bc3_residual,
    pack: bc3_pack,
    dictionary: |t| &t.bc3,
};

pub(super) const BC4: PlainFormat = PlainFormat {
    ep: [8, 8, 0, 0, 0, 0, 0, 0],
    ix: index_bits(16, 0),
    paired: false,
    block: 8,
    residual: bc4_residual,
    pack: bc4_pack,
    dictionary: |t| &t.bc4,
};

pub(super) const BC5: PlainFormat = PlainFormat {
    ep: [8, 8, 8, 8, 0, 0, 0, 0],
    ix: index_bits(32, 0),
    paired: true,
    block: 16,
    residual: bc5_residual,
    pack: bc5_pack,
    dictionary: |t| &t.bc5,
};

fn low_mask(bits: u8) -> u8 {
    u8::MAX.checked_shr(8 - u32::from(bits.min(8))).unwrap_or(0)
}

/// Rebuilds plain blocks into `dst` as their records arrive.
pub(super) struct PlainBlocks<'a> {
    pub(super) tables: &'a Tables,
    pub(super) format: &'a PlainFormat,
    pub(super) history: &'a mut [Plain; HISTORY],
    pub(super) dst: &'a mut [u8],
}

impl Records for PlainBlocks<'_> {
    fn record(&mut self, i: usize, s: &[u8]) -> Result<(), BcPackError> {
        let f = self.format;
        let (ep_ref, ix_ref) = references(s, f.paired);
        let zero = Plain::default();
        let dictionary = (f.dictionary)(self.tables);
        let ep_base = pick(i, ep_ref, self.history, dictionary, &zero).ep;
        let ix_base = pick(i, ix_ref, self.history, dictionary, &zero).ix;
        let mut v = (f.residual)(self.tables, s);
        for ((v, r), bits) in v.ep.iter_mut().zip(ep_base).zip(f.ep) {
            *v = v.wrapping_add(r) & low_mask(bits);
        }
        for ((v, r), bits) in v.ix.iter_mut().zip(ix_base).zip(f.ix) {
            *v = v.wrapping_add(r) & low_mask(bits);
        }
        self.history[i % HISTORY] = v;
        let at = i * f.block;
        let out = self
            .dst
            .get_mut(at..at + f.block)
            .ok_or(BcPackError::Stream { block: i })?;
        (f.pack)(&v, out);
        Ok(())
    }
}

/// 2-bit index residuals: one symbol per 2x2 quad.
fn quads(rank: &[u8; 256], s: &[u8], ix: &mut [u8]) {
    for (q, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym)];
        let base = (q >> 1) * 8 + (q & 1) * 2;
        for (k, p) in [0, 1, 4, 5].into_iter().enumerate() {
            ix[base + p] = (v >> (2 * k)) & 3;
        }
    }
}

/// 3-bit index residuals: one symbol per two pixels in raster order.
fn pairs(rank: &[u8; 64], s: &[u8], ix: &mut [u8]) {
    for (k, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym & 63)];
        ix[2 * k] = v & 7;
        ix[2 * k + 1] = (v >> 4) & 7;
    }
}

fn bc1_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for (k, bits) in [5, 6, 5, 5, 6, 5].into_iter().enumerate() {
        v.ep[k] = zigzag(s[2 + k], bits);
    }
    quads(&t.rank1, &s[8..12], &mut v.ix);
    v
}

fn bc3_residual(t: &Tables, s: &[u8]) -> Plain {
    // The colour lanes carry each channel's two endpoints together.
    let mut v = Plain {
        ep: [
            zigzag(s[14], 5),
            zigzag(s[16], 6),
            zigzag(s[18], 5),
            zigzag(s[15], 5),
            zigzag(s[17], 6),
            zigzag(s[19], 5),
            zigzag(s[4], 8),
            zigzag(s[5], 8),
        ],
        ..Plain::default()
    };
    pairs(&t.rank3a, &s[6..14], &mut v.ix[..16]);
    quads(&t.rank3c, &s[20..24], &mut v.ix[16..]);
    v
}

fn bc4_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    v.ep[0] = zigzag(s[2], 8);
    v.ep[1] = zigzag(s[3], 8);
    pairs(&t.rank4, &s[4..12], &mut v.ix[..16]);
    v
}

fn bc5_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for k in 0..4 {
        v.ep[k] = zigzag(s[4 + k], 8);
    }
    pairs(&t.rank5, &s[8..24], &mut v.ix);
    v
}

/// Indices along the endpoint line to BC1 and BC4 codes.
pub(super) const BC1_CODE: [u32; 4] = [0, 2, 3, 1];
pub(super) const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

fn bc1_color(ep: &[u8], ix: &[u8], out: &mut [u8]) {
    let c0 = (u16::from(ep[0]) << 11) | (u16::from(ep[1]) << 5) | u16::from(ep[2]);
    let c1 = (u16::from(ep[3]) << 11) | (u16::from(ep[4]) << 5) | u16::from(ep[5]);
    let mut bits = 0u32;
    for (p, &i) in ix[..16].iter().enumerate() {
        bits |= BC1_CODE[usize::from(i & 3)] << (2 * p);
    }
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&bits.to_le_bytes());
}

/// A BC4 half: endpoints are kept 128 below their stored value.
fn bc4_alpha(e0: u8, e1: u8, ix: &[u8], out: &mut [u8]) {
    let mut v = u64::from(e0 ^ 0x80) | (u64::from(e1 ^ 0x80) << 8);
    for (p, &i) in ix[..16].iter().enumerate() {
        v |= BC4_CODE[usize::from(i & 7)] << (16 + 3 * p);
    }
    out[..8].copy_from_slice(&v.to_le_bytes());
}

fn bc1_pack(v: &Plain, out: &mut [u8]) {
    bc1_color(&v.ep, &v.ix, out);
}

fn bc3_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[6], v.ep[7], &v.ix[..16], &mut out[..8]);
    bc1_color(&v.ep, &v.ix[16..], &mut out[8..]);
}

fn bc4_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix, out);
}

fn bc5_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix[..16], &mut out[..8]);
    bc4_alpha(v.ep[2], v.ep[3], &v.ix[16..], &mut out[8..]);
}
