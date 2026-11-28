//! `BCPack` tests on streams our own encoder makes: lanes, known blocks,
//! block round trips, malformed input, and the old decoder
//! (`crates/pvi-formats`) as the oracle.

use std::collections::VecDeque;

use super::lanes::{self, MAX_LANES, Records};
use super::plain::{BC1_CODE, BC4_CODE};
use super::tables::{BUCKETS, DICTIONARY, MODELS, Model, SLOTS};
use super::*;

/// The format's table file, as the old crate ships it (an exception to
/// the asset policy, `docs/asset-policy.md`); read, never copied.
const SHIPPED: &[u8] = include_bytes!("../../../../../crates/pvi-formats/src/bcpack-tables.bin");

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn byte(&mut self) -> u8 {
        self.next().to_le_bytes()[0]
    }
}

/// A BC7 control word for code `c`: every mode, with partitions,
/// rotations and index selections; code 511 is unused.
fn control(c: u16) -> u16 {
    if c == 0 {
        return 0x46; // mode 6, one subset
    }
    if c == 511 {
        return 0;
    }
    let mode = c % 8;
    let subsets = match mode {
        0 | 2 => 3,
        1 | 3 | 7 => 2,
        _ => 1,
    };
    let part = (c / 8) % if mode == 0 { 16 } else { 64 };
    let rot = if matches!(mode, 4 | 5) {
        (c / 8) % 4
    } else {
        0
    };
    let select = if mode == 4 { (c / 32) & 1 } else { 0 };
    mode | (rot << 3) | (select << 5) | (subsets << 6) | (part << 8)
}

/// Tables we made: uniform models, bijective ranks, a control word per
/// code, pseudo-random dictionaries.
fn synthetic_tables() -> Vec<u8> {
    let mut t = Vec::with_capacity(TABLES_SIZE);
    for m in 0..MODELS {
        let g = m / 16;
        for b in 0..BUCKETS {
            let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
            t.extend_from_slice(&f.to_le_bytes());
        }
    }
    let pair = |v: u8| (v & 7) | ((v >> 3) << 4);
    t.extend(0..=255u8); // BC1
    t.extend((0..64u8).map(pair)); // BC3 alpha
    t.extend(0..=255u8); // BC3 colour
    t.extend((0..64u8).map(pair)); // BC4
    t.extend((0..64u8).map(pair)); // BC5
    for code in 0..512u16 {
        t.extend_from_slice(&control(code).to_le_bytes());
    }
    let mut rng = Rng(0x1234_5678_9abc_def1);
    while t.len() < TABLES_SIZE {
        t.push(rng.byte());
    }
    t
}

fn synthetic() -> Tables {
    Tables::parse(&synthetic_tables()).unwrap()
}

fn shipped() -> Tables {
    Tables::parse(SHIPPED).unwrap()
}

/// The frequency and first slot of `sym` in `model`.
fn coding(model: &Model, sym: u8) -> (u32, u32) {
    if sym == 0 {
        return (model.freq[0] - 1, 1);
    }
    let b = (8 - sym.leading_zeros()) as usize;
    let f = model.freq[b];
    (f, model.start[b] + (u32::from(sym) - (1 << (b - 1))) * f)
}

/// Whether `sym` can be coded in the model a lane of `width` uses.
fn codable(t: &Tables, width: u8, sym: u8) -> bool {
    coding(&t.models[usize::from(width) * 16], sym).0 > 0
}

/// A lane's symbols as one fragment: header 0 (the full alphabet's model,
/// no reset), rANS from 2^24, so the lane holds 2^24 when it ends.
fn fragment(t: &Tables, width: u8, symbols: &[u8]) -> Vec<u8> {
    let model = &t.models[usize::from(width) * 16];
    let mut x = 1u32 << 24;
    let mut bytes = Vec::new();
    for &s in symbols.iter().rev() {
        let (f, c) = coding(model, s);
        assert!(f > 0, "symbol {s} cannot be coded");
        while x >= (f << 16) {
            bytes.push(x.to_le_bytes()[0]);
            x >>= 8;
        }
        x = ((x / f) << 16) + x % f + c;
    }
    bytes.extend_from_slice(&x.to_le_bytes());
    bytes.reverse();
    assert!((1..=65792).contains(&bytes.len()), "one fragment per lane");
    let mut out = if bytes.len() > 256 {
        let n = bytes.len() - 257;
        vec![0x20, n.to_le_bytes()[0], n.to_le_bytes()[1]]
    } else {
        vec![0, (bytes.len() - 1).to_le_bytes()[0]]
    };
    out.extend(bytes);
    out
}

/// Collects records.
struct Collect(Vec<Vec<u8>>);

impl Records for Collect {
    fn record(&mut self, block: usize, record: &[u8]) -> Result<(), BcPackError> {
        assert_eq!(block, self.0.len());
        self.0.push(record.to_vec());
        Ok(())
    }
}

/// Interleaves per-lane fragments the way the decoder takes bytes. A lane
/// that has finished still asks: a filler fragment (two payload bytes)
/// brings it to 2^24 with a byte latched, which parks it for good.
fn stream(t: &Tables, format: BcFormat, records: &[Vec<u8>]) -> Vec<u8> {
    let shape = format.shape();
    let per = shape.per;
    let mut queues: Vec<VecDeque<u8>> = (0..shape.widths.len())
        .map(|j| {
            let syms: Vec<u8> = records
                .iter()
                .flat_map(|r| r[j * per..j * per + per].to_vec())
                .collect();
            let mut bytes = fragment(t, shape.widths[j], &syms);
            bytes.extend([0, 1, 0, 0]);
            bytes.into()
        })
        .collect();
    let input = queues.iter().map(VecDeque::len).sum();
    let mut out = Vec::new();
    let mut got = Collect(Vec::new());
    let fetch = |j: usize| {
        let b = queues[j]
            .pop_front()
            .expect("a parked lane asked for input");
        out.push(b);
        Some(b)
    };
    lanes::run(t, shape, records.len(), input, fetch, &mut got).unwrap();
    assert!(got.0 == records, "the lanes give the records back");
    out
}

/// Pseudo-random records that fit each lane's alphabet and the model.
fn random_records(t: &Tables, format: BcFormat, blocks: usize, rng: &mut Rng) -> Vec<Vec<u8>> {
    let shape = format.shape();
    (0..blocks)
        .map(|_| {
            (0..shape.widths.len() * shape.per)
                .map(|k| {
                    let width = shape.widths[k / shape.per];
                    let alphabet = 1u64 << (width + 1);
                    let sym = (rng.next() % alphabet).to_le_bytes()[0];
                    if codable(t, width, sym) { sym } else { 1 }
                })
                .collect()
        })
        .collect()
}

fn decode(t: &Tables, format: BcFormat, src: &[u8], dst: &mut [u8]) -> Result<(), BcPackError> {
    Decoder::new().decode(t, format, src, dst)
}

#[test]
fn the_shipped_tables_parse_and_bad_ones_are_refused() {
    assert!(Tables::parse(SHIPPED).is_ok());
    assert_eq!(
        Tables::parse(&[0; 16]).unwrap_err(),
        BcPackError::TablesSize(16)
    );
    let mut empty = synthetic_tables();
    empty[0..2].fill(0);
    assert_eq!(
        Tables::parse(&empty).unwrap_err(),
        BcPackError::EmptyBucket {
            model: 0,
            bucket: 0
        }
    );
    let mut untiled = synthetic_tables();
    untiled[0] = 1;
    assert_eq!(
        Tables::parse(&untiled).unwrap_err(),
        BcPackError::ModelTiling(0)
    );
}

#[test]
fn formats_convert_from_their_numbers() {
    for f in BcFormat::ALL {
        assert_eq!(BcFormat::from_number(f.number()), Ok(f));
    }
    for n in [0, 2, 8, 255] {
        assert_eq!(BcFormat::from_number(n), Err(BcPackError::Format(n)));
    }
}

#[test]
fn every_format_round_trips_through_the_lanes() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for t in [synthetic(), shipped()] {
        for format in BcFormat::ALL {
            for blocks in [1, 2, 17, 300, 1000] {
                let records = random_records(&t, format, blocks, &mut rng);
                stream(&t, format, &records);
            }
        }
    }
}

/// Block 0: endpoints 10 and -3 (stored +128), indices p & 7. Block 1
/// refers to block 0 for both: residual endpoints +1, +1, indices +1.
#[test]
fn bc4_blocks_with_and_without_references() {
    let t = synthetic();
    let zz = |v: i32| u8::try_from(if v >= 0 { 2 * v } else { -2 * v - 1 }).unwrap();
    let mut b0 = vec![0, 0, zz(10), zz(-3)];
    b0.extend((0..8u8).map(|k| ((2 * k) & 7) | (((2 * k + 1) & 7) << 3)));
    let mut b1 = vec![0, 1, zz(1), zz(1)];
    b1.extend((0..8).map(|_| 1 | (1 << 3)));
    let src = stream(&t, BcFormat::Bc4, &[b0, b1]);
    let mut dst = [0u8; 16];
    decode(&t, BcFormat::Bc4, &src, &mut dst).unwrap();
    let block = |e0: u8, e1: u8, ix: &dyn Fn(usize) -> usize| {
        let mut v = u64::from(e0) | (u64::from(e1) << 8);
        for p in 0..16 {
            v |= BC4_CODE[ix(p)] << (16 + 3 * p);
        }
        v.to_le_bytes()
    };
    assert_eq!(dst[..8], block(138, 125, &|p| p & 7));
    assert_eq!(dst[8..], block(139, 126, &|p| (p + 1) & 7));
}

/// Control code 0 is mode 6: R 8 bits with the p-bit lowest, G B A 7.
#[test]
fn a_bc7_mode_6_block() {
    let t = synthetic();
    let zz = |v: i32| u8::try_from(if v >= 0 { 2 * v } else { -2 * v - 1 }).unwrap();
    let mut s = vec![0u8; 32];
    s[4] = zz(0x55); // R0 = 0x55: field 0x2a, p-bit 1
    s[5] = zz(-1); // R1 = 0xff
    s[6] = zz(3);
    s[10] = zz(0x7f >> 1);
    let src = stream(&t, BcFormat::Bc7, &[s]);
    let mut dst = [0u8; 16];
    decode(&t, BcFormat::Bc7, &src, &mut dst).unwrap();
    let mut w = blocks::Bits::default();
    w.put(1 << 6, 7);
    for v in [0x2a, 0x7f, 3, 0, 0, 0, 0x3f, 0] {
        w.put(v, 7);
    }
    w.put(1, 1);
    w.put(1, 1);
    assert_eq!(dst, w.bytes());
}

/// Zigzag code of `u` modulo 2^`bits` that fits 2^`bits` symbols.
fn zigzag_code(u: u8, bits: u32) -> u8 {
    let half = 1u32 << (bits - 1);
    let mask = u8::try_from((1u32 << bits) - 1).unwrap();
    if u32::from(u) < half {
        2 * u
    } else {
        2 * (u ^ mask) + 1
    }
}

/// A BC4 block as plain values.
fn bc4_values(block: &[u8]) -> Plain {
    let v = u64::from_le_bytes(block.try_into().unwrap());
    let mut p = Plain::default();
    p.ep[0] = block[0] ^ 0x80;
    p.ep[1] = block[1] ^ 0x80;
    for (i, ix) in p.ix[..16].iter_mut().enumerate() {
        let wire = (v >> (16 + 3 * i)) & 7;
        *ix = u8::try_from(BC4_CODE.iter().position(|&c| c == wire).unwrap()).unwrap();
    }
    p
}

/// A BC1 block as plain values.
fn bc1_values(block: &[u8]) -> Plain {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let bits = u32::from_le_bytes(block[4..8].try_into().unwrap());
    let mut p = Plain::default();
    for (k, c) in [c0, c1].into_iter().enumerate() {
        p.ep[3 * k] = (c >> 11).to_le_bytes()[0];
        p.ep[3 * k + 1] = ((c >> 5) & 63).to_le_bytes()[0];
        p.ep[3 * k + 2] = (c & 31).to_le_bytes()[0];
    }
    for (i, ix) in p.ix[..16].iter_mut().enumerate() {
        let wire = (bits >> (2 * i)) & 3;
        *ix = u8::try_from(BC1_CODE.iter().position(|&c| c == wire).unwrap()).unwrap();
    }
    p
}

/// Records for plain blocks, each referring `r` blocks back (into the
/// dictionary before the first block) for both endpoints and indices.
fn plain_records(values: &[Plain], dictionary: &[Plain; DICTIONARY], bc1: bool) -> Vec<Vec<u8>> {
    let ep_bits: &[u32] = if bc1 { &[5, 6, 5, 5, 6, 5] } else { &[8, 8] };
    let mut records = Vec::new();
    for (i, v) in values.iter().enumerate() {
        let r = (i * 37 + 3) % 256;
        let base = match r {
            0 => Plain::default(),
            r if r <= i => values[i - r],
            r => dictionary[r - i - 1],
        };
        let mut s = vec![0u8, u8::try_from(r).unwrap()];
        for (k, &bits) in ep_bits.iter().enumerate() {
            let mask = u8::try_from((1u32 << bits) - 1).unwrap();
            s.push(zigzag_code(v.ep[k].wrapping_sub(base.ep[k]) & mask, bits));
        }
        let res = |p: usize, mask: u8| v.ix[p].wrapping_sub(base.ix[p]) & mask;
        if bc1 {
            for q in 0..4 {
                let first = (q >> 1) * 8 + (q & 1) * 2;
                let quad = [0, 1, 4, 5].iter().enumerate();
                s.push(quad.fold(0, |acc, (k, p)| acc | (res(first + p, 3) << (2 * k))));
            }
        } else {
            s.extend((0..8).map(|k| res(2 * k, 7) | (res(2 * k + 1, 7) << 3)));
        }
        records.push(s);
    }
    records
}

/// Any 8 bytes are a BC1 or BC4 block: packing random blocks with our
/// encoder and unpacking them gives them back, through references to the
/// history and to the dictionary.
#[test]
fn bc1_and_bc4_blocks_round_trip_through_our_encoder() {
    let t = synthetic();
    let mut rng = Rng(0x5555_aaaa_1234_4321);
    for (format, bc1) in [(BcFormat::Bc1, true), (BcFormat::Bc4, false)] {
        let blocks: Vec<u8> = (0..700 * 8).map(|_| rng.byte()).collect();
        let values: Vec<Plain> = blocks
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| if bc1 { bc1_values(b) } else { bc4_values(b) })
            .collect();
        let dictionary = if bc1 { &t.bc1 } else { &t.bc4 };
        let src = stream(&t, format, &plain_records(&values, dictionary, bc1));
        let mut dst = vec![0u8; blocks.len()];
        decode(&t, format, &src, &mut dst).unwrap();
        assert!(dst == blocks, "{format:?}");
    }
}

#[test]
fn malformed_input_is_an_error() {
    let t = synthetic();
    let records: Vec<Vec<u8>> = (0..64u8)
        .map(|i| vec![0, 0, i, i, 1, 2, 3, 4, 5, 6, 7, 8])
        .collect();
    let src = stream(&t, BcFormat::Bc4, &records);
    let mut dst = vec![0u8; 64 * 8];
    decode(&t, BcFormat::Bc4, &src, &mut dst).unwrap();
    let bc4 = |src: &[u8], dst: &mut [u8]| decode(&t, BcFormat::Bc4, src, dst);
    assert!(matches!(
        bc4(&src[..src.len() / 2], &mut dst),
        Err(BcPackError::Stream { .. })
    ));
    // Headers promising more payload than the stream holds.
    let headers = [[0x30; 8], [0xff; 8]].concat();
    assert!(bc4(&headers, &mut dst[..8]).is_err());
    assert!(bc4(&[], &mut dst).is_err());
    assert!(matches!(
        bc4(&src, &mut dst[..12]),
        Err(BcPackError::Destination { .. })
    ));
    assert!(bc4(&src, &mut []).is_err());
    assert!(bc4(&src, &mut [0u8; 65 * 8]).is_err());
    // Records the tables or the format refuse.
    let mut bad7 = vec![0u8; 32];
    (bad7[30], bad7[31]) = (31, 15);
    let src = stream(&t, BcFormat::Bc7, &[bad7]);
    let err = decode(&t, BcFormat::Bc7, &src, &mut [0; 16]);
    assert_eq!(err, Err(BcPackError::Bc7Control { block: 0 }));
    let mut bad6 = vec![0u8; 32];
    bad6[30] = 20;
    let src = stream(&t, BcFormat::Bc6h, &[bad6]);
    let err = decode(&t, BcFormat::Bc6h, &src, &mut [0; 16]);
    assert_eq!(err, Err(BcPackError::Bc6hMode { block: 0, mode: 21 }));
}

/// Old and new decoders on the same input: the same result and bytes.
/// Returns whether it decoded.
fn same_as_old(
    new: &Tables,
    old: &pvi_formats::bcpack::Tables,
    format: BcFormat,
    src: &[u8],
    blocks: usize,
) -> bool {
    let mut a = vec![0u8; blocks * format.block_bytes()];
    let mut b = a.clone();
    let mine = decode(new, format, src, &mut a);
    let theirs = pvi_formats::bcpack::decode(format.number(), src, &mut b, old);
    assert_eq!(
        mine.is_ok(),
        theirs.is_ok(),
        "{format:?} {blocks} blocks: {mine:?} {theirs:?}"
    );
    if mine.is_ok() {
        assert!(a == b, "{format:?} {blocks} blocks");
    }
    mine.is_ok()
}

#[test]
fn encoded_streams_decode_as_the_old_crate_decodes_them() {
    let mut rng = Rng(0x0dd_ba11_cafe_f00d);
    let bytes = [synthetic_tables(), SHIPPED.to_vec()];
    let (mut streams, mut decoded) = (0, 0);
    for table_bytes in &bytes {
        let new = Tables::parse(table_bytes).unwrap();
        let old = pvi_formats::bcpack::Tables::parse(table_bytes).unwrap();
        for format in BcFormat::ALL {
            for blocks in [1, 3, 40, 300, 900] {
                let mut records = random_records(&new, format, blocks, &mut rng);
                if format == BcFormat::Bc6h {
                    // Mostly valid modes, so most blocks decode.
                    for r in &mut records {
                        let mode = r[30] % 14;
                        r[30] = if codable(&new, 4, mode) { mode } else { 1 };
                    }
                }
                let src = stream(&new, format, &records);
                decoded += usize::from(same_as_old(&new, &old, format, &src, blocks));
                streams += 1;
            }
        }
    }
    // BC7 streams of many blocks name the unused control code somewhere.
    assert!(
        decoded * 10 >= streams * 7,
        "{decoded} of {streams} streams decode"
    );
}

#[test]
fn noise_never_panics_and_decodes_as_the_old_crate_decodes_it() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let bytes = [synthetic_tables(), SHIPPED.to_vec()];
    let mut decoded = 0;
    for table_bytes in &bytes {
        let new = Tables::parse(table_bytes).unwrap();
        let old = pvi_formats::bcpack::Tables::parse(table_bytes).unwrap();
        for round in 0..300usize {
            let src: Vec<u8> = (0..round * 7 % 900).map(|_| rng.byte()).collect();
            for format in BcFormat::ALL {
                let blocks = 1 + round % 40;
                decoded += usize::from(same_as_old(&new, &old, format, &src, blocks));
            }
        }
    }
    assert!(
        decoded > 100,
        "noise decodes to garbage often enough to compare"
    );
}

/// The window table finds the bucket a scan of the starts finds.
#[test]
fn bucket_lookup_matches_a_scan_of_the_starts() {
    for t in [synthetic(), shipped()] {
        for model in t.models.iter() {
            for slot in (0..SLOTS).step_by(3).chain([SLOTS - 1]) {
                let scan = model.start[1..].iter().filter(|&&s| s <= slot).count();
                assert_eq!(lanes::bucket_of(model, slot), scan, "slot {slot}");
            }
        }
    }
}

/// A rANS step decodes what scanning for the bucket and dividing gives.
#[test]
fn symbol_decode_matches_a_plain_division() {
    for t in [synthetic(), shipped()] {
        for model in t.models.iter() {
            for high in [0x100u32, 0x1234, 0xffff] {
                for slot in (1..SLOTS).step_by(5) {
                    let x = (high << 16) | slot;
                    let b = model.start[1..BUCKETS]
                        .iter()
                        .filter(|&&s| s <= slot)
                        .count();
                    let sym = match b {
                        0 => 0,
                        _ => (1u32 << (b - 1)) + (slot - model.start[b]) / model.freq[b],
                    };
                    let sym = u8::try_from(sym).unwrap();
                    let (f, c) = coding(model, sym);
                    let next = (x >> 16) * f + slot - c;
                    assert_eq!(lanes::decode_symbol(model, x), (sym, next));
                }
            }
        }
    }
}

#[test]
fn records_fit_the_largest_lane_layout() {
    for f in BcFormat::ALL {
        let shape = f.shape();
        assert!(shape.widths.len() <= MAX_LANES);
        assert!(shape.widths.iter().all(|&w| (3..=7).contains(&w)));
    }
}
