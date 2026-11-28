//! BC7: a control code (from the tables) gives the mode, partition and
//! rotation; endpoints are left-aligned residuals against the reference's
//! rows, indices signed residuals against the reference's indices. The
//! block is then written in the public BC7 layout.

use super::BcPackError;
use super::blocks::{
    ANCHOR2, ANCHOR3A, ANCHOR3B, Bc7Ep, Bc7Ix, Bits, HISTORY, add_index, nibbles, pick, references,
};
use super::lanes::Records;
use super::tables::Tables;

/// Endpoint bits of R G B A per mode, before p-bits and rotation.
const BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];

/// Index bits of the primary and secondary sets per mode.
const INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

/// Record symbols of each set's index residuals, two bytes per row.
const INDEX_SYMBOLS: [[usize; 4]; 2] = [[22, 24, 26, 28], [12, 14, 16, 20]];

fn has_pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

fn mode_of(ctrl: u16) -> usize {
    usize::from(ctrl & 7)
}

fn subsets_of(ctrl: u16) -> usize {
    usize::from((ctrl & 0xff) >> 6)
}

/// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha
/// with the rotated channel.
fn precision(ctrl: u16) -> [u8; 4] {
    let rot = usize::from((ctrl >> 3) & 3);
    let mut p = BITS[mode_of(ctrl)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if has_pbits(ctrl & 7) {
        p[0] += 1;
    }
    p
}

/// Rebuilds BC7 blocks into `dst` as their records arrive.
pub(super) struct Bc7Blocks<'a> {
    pub(super) tables: &'a Tables,
    pub(super) history: &'a mut [(Bc7Ep, Bc7Ix); HISTORY],
    pub(super) dst: &'a mut [u8],
}

impl Records for Bc7Blocks<'_> {
    fn record(&mut self, i: usize, s: &[u8]) -> Result<(), BcPackError> {
        let t = self.tables;
        let (ep_ref, ix_ref) = references(s, true);
        let ctrl = t.ctrl7[(usize::from(s[31] & 15) << 5) | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(BcPackError::Bc7Control { block: i });
        }
        let zero = (Bc7Ep::default(), Bc7Ix::default());
        let base = pick(i, ep_ref, self.history, &t.bc7, &zero).0;
        let ep = endpoints(s, ctrl, &base);
        let base = pick(i, ix_ref, self.history, &t.bc7, &zero).1;
        let ix = indices(s, ctrl, &base);
        self.history[i % HISTORY] = (ep, ix);
        let out = self
            .dst
            .get_mut(i * 16..i * 16 + 16)
            .ok_or(BcPackError::Stream { block: i })?;
        out.copy_from_slice(&pack(&ep, &ix));
        Ok(())
    }
}

/// The endpoint residual symbols of each subset row, in R0 R1 G0 G1 B0 B1
/// A0 A1 order. Three subsets have no alpha and move its symbols to the
/// third row.
fn stored_rows(s: &[u8], three: bool) -> [[u8; 8]; 3] {
    let or0 = |v: u8| if three { 0 } else { v };
    let if3 = |v: u8| if three { v } else { 0 };
    [
        [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
        [
            s[12],
            s[13],
            s[14],
            s[15],
            s[16],
            s[17],
            or0(s[18]),
            or0(s[19]),
        ],
        [
            s[20],
            s[21],
            if3(s[10]),
            if3(s[11]),
            if3(s[18]),
            if3(s[19]),
            0,
            0,
        ],
    ]
}

fn endpoints(s: &[u8], ctrl: u16, r: &Bc7Ep) -> Bc7Ep {
    let subsets = subsets_of(ctrl);
    let prec = precision(ctrl);
    let stored = stored_rows(s, subsets == 3);
    let mut ep = Bc7Ep {
        ctrl,
        ..Bc7Ep::default()
    };
    // Rows the reference lacks build on its first row.
    let common = subsets.min(subsets_of(r.ctrl));
    let columns = if prec[3] > 0 { 8 } else { 6 };
    for c in 0..columns {
        let p = prec[c / 2];
        if p == 0 {
            continue;
        }
        let shift = 16 - u32::from(p);
        let mask = u16::MAX << shift;
        for (row, st) in stored.iter().enumerate().take(subsets) {
            let v = st[c];
            let flip = if v & 1 != 0 { u16::MAX } else { 0 };
            let residual = (u16::from(v >> 1) ^ flip) << shift;
            let base = r.rows[if row < common { row } else { 0 }][c] & mask;
            ep.rows[row][c] = base.wrapping_add(residual);
        }
    }
    ep
}

fn indices(s: &[u8], ctrl: u16, r: &Bc7Ix) -> Bc7Ix {
    let bits = INDEX[mode_of(ctrl)];
    let mut ix = Bc7Ix {
        bits,
        ..Bc7Ix::default()
    };
    for (set, symbols) in INDEX_SYMBOLS.iter().enumerate() {
        if bits[set] == 0 {
            continue;
        }
        for (k, &o) in symbols.iter().enumerate() {
            for (b, &byte) in s[o..o + 2].iter().enumerate() {
                for (h, v) in nibbles(byte, k < 3).into_iter().enumerate() {
                    let p = 4 * k + 2 * b + h;
                    ix.ix[set][p] = add_index(v, bits[set], r.ix[set][p], r.bits[set]);
                }
            }
        }
    }
    ix
}

/// The mode bits and the mode's partition, rotation and index selection.
fn header(w: &mut Bits, ctrl: u16) {
    let mode = ctrl & 7;
    let part = u64::from((ctrl >> 8) & 63);
    let rot = u64::from((ctrl >> 3) & 3);
    w.put(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put(part, 4),
        1 | 2 | 3 | 7 => w.put(part, 6),
        4 => {
            w.put(rot, 2);
            w.put(u64::from((ctrl >> 5) & 1), 1);
        }
        5 => w.put(rot, 2),
        _ => {}
    }
}

/// The block in the public BC7 layout.
fn pack(ep: &Bc7Ep, ix: &Bc7Ix) -> [u8; 16] {
    let ctrl = ep.ctrl;
    let mode = ctrl & 7;
    let prec = precision(ctrl);
    let subsets = subsets_of(ctrl);
    let part = usize::from((ctrl >> 8) & 63);
    let rot = usize::from((ctrl >> 3) & 3);
    let mut w = Bits::default();
    header(&mut w, ctrl);
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - p));
    let mut order = [0, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && has_pbits(mode));
        for e in 0..ends {
            w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, u32::from(p) - drop);
        }
    }
    if mode == 1 {
        (0..subsets).for_each(|row| w.put(field(row, 0, prec[0]) & 1, 1));
    } else if has_pbits(mode) {
        (0..ends).for_each(|e| w.put(field(e / 2, e % 2, prec[0]) & 1, 1));
    }
    let anchors: &[u8] = match subsets {
        2 => &[0, ANCHOR2[part]],
        3 => &[0, ANCHOR3A[part], ANCHOR3B[part]],
        _ => &[0],
    };
    let sets: &[usize] = match mode {
        4 => &[1, 0],
        5 => &[0, 1],
        _ => &[0],
    };
    for &set in sets {
        let bits = u32::from(ix.bits[set]);
        for (p, &v) in (0u8..).zip(&ix.ix[set]) {
            let n = bits.saturating_sub(u32::from(anchors.contains(&p)));
            w.put(u64::from(v.cast_unsigned()), n);
        }
    }
    w.bytes()
}
