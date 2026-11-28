//! BC6H: the record carries the mode; endpoints are residuals left-aligned
//! at each mode's precision, indices signed residuals. The block is then
//! written in the public BC6H layout, header runs as data.

use super::BcPackError;
use super::blocks::{
    ANCHOR2, Bc6Ep, Bc6Ix, Bits, HISTORY, add_index, interleave, nibbles, pick, references,
};
use super::lanes::Records;
use super::tables::Tables;

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BITS: [[u8; 4]; 15] = [
    [16, 16, 16, 16],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];

/// Mode code and its width, modes 1-14.
const CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H header: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write
/// the high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

fn index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

/// Rebuilds BC6H blocks into `dst` as their records arrive.
pub(super) struct Bc6Blocks<'a> {
    pub(super) tables: &'a Tables,
    pub(super) history: &'a mut [(Bc6Ep, Bc6Ix); HISTORY],
    pub(super) dst: &'a mut [u8],
}

impl Records for Bc6Blocks<'_> {
    fn record(&mut self, i: usize, s: &[u8]) -> Result<(), BcPackError> {
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(BcPackError::Bc6hMode { block: i, mode });
        }
        let zero = (
            Bc6Ep::default(),
            Bc6Ix {
                mode: 11,
                ..Bc6Ix::default()
            },
        );
        let dictionary = &self.tables.bc6;
        let base = pick(i, ep_ref, self.history, dictionary, &zero).0;
        let ep = endpoints(s, mode, &base);
        let base = pick(i, ix_ref, self.history, dictionary, &zero).1;
        let ix = indices(s, mode, &base);
        self.history[i % HISTORY] = (ep, ix);
        let out = self
            .dst
            .get_mut(i * 16..i * 16 + 16)
            .ok_or(BcPackError::Stream { block: i })?;
        out.copy_from_slice(&pack(&ep, &ix, s[31] & 31));
        Ok(())
    }
}

/// Left shifts of endpoint 0 and of the other endpoints' R, G, B.
fn shifts(mode: u8) -> [u32; 4] {
    BITS[usize::from(mode)].map(|b| 16 - u32::from(b))
}

fn endpoints(s: &[u8], mode: u8, r: &Bc6Ep) -> Bc6Ep {
    let two = mode < 11;
    let shift = shifts(mode);
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    // Two 8-bit symbols, interleaved bit by bit into one 16-bit residual.
    let wide = |a: u8, b: u8| {
        u16::from(interleave(a & 15, b & 15)) | (u16::from(interleave(a >> 4, b >> 4)) << 8)
    };
    let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
    let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
    let (e2, e3) = if two {
        (
            [s[16], s[18], s[20]].map(|v| z(v.into())),
            [s[17], s[19], s[21]].map(|v| z(v.into())),
        )
    } else {
        (e0, e1)
    };
    // Endpoint 0 at the base precision, the others per channel; the
    // reference is cut by the mask after the sum.
    let mask = |sh: u32| u16::MAX << sh;
    let mut ep = Bc6Ep::default();
    for ((e, &base), res) in ep.e[0].iter_mut().zip(&r.e[0]).zip(e0) {
        *e = base.wrapping_add(res << shift[0]) & mask(shift[0]);
    }
    let rest = [e1, e2, e3];
    for (k, res) in rest.iter().enumerate().take(if two { 3 } else { 1 }) {
        let channels = ep.e[k + 1]
            .iter_mut()
            .zip(&r.e[k + 1])
            .zip(res)
            .zip(&shift[1..]);
        for (((e, &base), &res), &sh) in channels {
            *e = base.wrapping_add(res << sh) & mask(sh);
        }
    }
    if !two {
        for c in 0..3 {
            ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
        }
        ep.e[3] = ep.e[1];
    }
    ep
}

fn indices(s: &[u8], mode: u8, r: &Bc6Ix) -> Bc6Ix {
    let bits = index_bits(mode);
    let mut ix = Bc6Ix {
        mode,
        ..Bc6Ix::default()
    };
    for k in 0..8 {
        for (h, v) in nibbles(s[22 + k], k < 6).into_iter().enumerate() {
            let p = 2 * k + h;
            ix.ix[p] = add_index(v, bits, r.ix[p], index_bits(r.mode));
        }
    }
    ix
}

/// The block in the public BC6H layout; `part` is the partition.
fn pack(ep: &Bc6Ep, ix: &Bc6Ix, part: u8) -> [u8; 16] {
    let mode = ix.mode;
    let two = mode < 11;
    let shift = shifts(mode);
    // Fields: the working value has its top bit flipped.
    let field = |k: usize, c: usize| {
        let sh = if k == 0 { shift[0] } else { shift[1 + c] };
        u64::from((ep.e[k][c] ^ 0x8000) >> sh)
    };
    let mut w = Bits::default();
    let (code, n) = CODE[usize::from(mode)];
    w.put(code, n);
    for run in LAYOUT[usize::from(mode)] {
        if run.ch == 3 {
            w.put(part.into(), 5);
        } else {
            let v = field(run.ep.into(), run.ch.into()) >> run.first;
            w.put(v, run.len.into());
        }
    }
    let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
    let bits = index_bits(mode);
    for (p, &v) in (0u8..).zip(&ix.ix) {
        let short = p == 0 || p == anchor;
        let v = v.cast_unsigned().wrapping_add(1 << (bits - 1));
        w.put(v.into(), u32::from(bits) - u32::from(short));
    }
    w.bytes()
}
