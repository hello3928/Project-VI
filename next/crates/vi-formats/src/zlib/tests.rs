use super::encoder::{BitWriter, raw_fixed, raw_stored, zlib_wrap};
use super::*;

/// Deterministic noise: xorshift64.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % n as u64).unwrap()
    }
}

/// Inputs of several kinds: skewed text, noise, runs, and a mix with
/// long-distance repeats.
fn sample(noise: &mut Noise, kind: usize, len: usize) -> Vec<u8> {
    let alphabet = b"aaaaaaaabbbbccdefghij  \n";
    match kind % 4 {
        0 => (0..len)
            .map(|_| alphabet[noise.below(alphabet.len())])
            .collect(),
        1 => (0..len).map(|_| noise.next().to_le_bytes()[0]).collect(),
        2 => {
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let byte = noise.next().to_le_bytes()[0];
                let run = 1 + noise.below(300);
                out.extend(std::iter::repeat_n(byte, run.min(len - out.len())));
            }
            out
        }
        _ => {
            let mut out: Vec<u8> = (0..len.min(512))
                .map(|_| noise.next().to_le_bytes()[0])
                .collect();
            while out.len() < len {
                let from = noise.below(out.len());
                let n = (3 + noise.below(400))
                    .min(out.len() - from)
                    .min(len - out.len());
                let piece = out[from..from + n].to_vec();
                out.extend_from_slice(&piece);
                out.push(alphabet[noise.below(alphabet.len())]);
            }
            out.truncate(len);
            out
        }
    }
}

/// The pseudo-random text the dynamic-Huffman vector was made from.
fn skewed_text(n: usize) -> Vec<u8> {
    let alphabet = b"aaaaaaaabbbbccdefghij  ";
    let mut x: u32 = 12345;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7FFF_FFFF;
            alphabet[(x >> 16) as usize % alphabet.len()]
        })
        .collect()
}

/// zlib at level 9 of `skewed_text(200)`: one dynamic-Huffman block.
const DYNAMIC: [u8; 113] = [
    0x78, 0xda, 0x1d, 0x8e, 0xdb, 0x11, 0x00, 0x21, 0x08, 0xc4, 0x5a, 0xa1, 0xb5, 0x2c, 0x3e, 0x80,
    0xfe, 0x0b, 0xb8, 0xf5, 0xfc, 0xd1, 0x49, 0x32, 0xa0, 0x58, 0xc4, 0x82, 0x8d, 0x4f, 0x43, 0x6a,
    0x7c, 0x4b, 0xd7, 0x0c, 0xc5, 0x81, 0xfa, 0x8d, 0x88, 0x4b, 0xd9, 0x8d, 0x7e, 0x80, 0x64, 0x93,
    0xa3, 0x74, 0x25, 0xee, 0x70, 0xd2, 0x90, 0x15, 0xf6, 0xb2, 0x1d, 0x3a, 0x4e, 0x78, 0x60, 0x54,
    0x32, 0x9b, 0xdb, 0x9e, 0xa5, 0x5d, 0x57, 0x07, 0xc7, 0xc5, 0xa4, 0x81, 0xb7, 0xbf, 0x9a, 0xac,
    0x74, 0x4b, 0xbc, 0x8f, 0x64, 0x3f, 0x9c, 0x21, 0x6d, 0x9b, 0x7f, 0x93, 0xcd, 0xaa, 0x28, 0x4d,
    0x53, 0x67, 0x57, 0xdc, 0xbd, 0x94, 0xab, 0x51, 0xb7, 0x1f, 0x4e, 0xd6, 0x07, 0x16, 0x84, 0x4a,
    0x02,
];

fn inflate_vec(stream: &[u8], capacity: usize) -> Result<Vec<u8>, InflateError> {
    let mut out = vec![0; capacity];
    let n = inflate_zlib(stream, &mut out)?;
    out.truncate(n);
    Ok(out)
}

#[test]
fn a_dynamic_huffman_stream_decodes_to_its_text() {
    assert_eq!(inflate_vec(&DYNAMIC, 200).unwrap(), skewed_text(200));
    assert_eq!(inflate_vec(&DYNAMIC, 199), Err(InflateError::OutputFull));
}

#[test]
fn known_fixed_huffman_streams_with_overlapping_copies_decode() {
    let hello = [
        0x78, 0xda, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0x01, 0x68, 0x03, 0x08,
        0xb1,
    ];
    assert_eq!(inflate_vec(&hello, 64).unwrap(), b"hello hello hello hello");
    let raw_abc = [0x4b, 0x4c, 0x4a, 0x4e, 0xc4, 0x40, 0x8a, 0x00];
    let mut out = [0; 64];
    let done = inflate_raw(&raw_abc, &mut out).unwrap();
    assert_eq!(&out[..done.written], b"abcabcabcabcabcabcabc!");
    assert_eq!(done.consumed, raw_abc.len());
}

#[test]
fn stored_streams_of_every_chunking_round_trip() {
    let mut noise = Noise(0x1234_5678_9abc_def1);
    for len in [0, 1, 2, 100, 65_535, 65_536, 140_000] {
        let data = sample(&mut noise, 1, len);
        for chunk in [1, 7, 1000, 0xFFFF] {
            if len > 20_000 && chunk < 1000 {
                continue;
            }
            let stream = zlib_wrap(&raw_stored(&data, chunk), &data);
            assert_eq!(inflate_vec(&stream, len).unwrap(), data, "{len}/{chunk}");
        }
    }
}

#[test]
fn fixed_huffman_streams_from_our_encoder_round_trip() {
    let mut noise = Noise(0x0bad_cafe_dead_beef);
    for round in 0..24 {
        let len = [0, 1, 3, 4, 50, 300, 2000, 6000][round % 8];
        let data = sample(&mut noise, round, len);
        for window in [1, 4, 300, 4096] {
            let stream = zlib_wrap(&raw_fixed(&data, window), &data);
            assert_eq!(inflate_vec(&stream, len).unwrap(), data, "{round}/{window}");
        }
    }
}

#[test]
fn a_stream_shorter_than_the_output_leaves_the_rest_as_it_was() {
    let data = b"a short stream".to_vec();
    let stream = zlib_wrap(&raw_fixed(&data, 64), &data);
    let mut out = [0xEE_u8; 32];
    assert_eq!(inflate_zlib(&stream, &mut out), Ok(data.len()));
    assert_eq!(&out[..data.len()], &data[..]);
    assert!(out[data.len()..].iter().all(|&b| b == 0xEE));
}

#[test]
fn output_past_the_buffer_is_refused_for_every_block_kind() {
    let data: Vec<u8> = (0..100_u8).cycle().take(1000).collect();
    for raw in [raw_stored(&data, 300), raw_fixed(&data, 512)] {
        let stream = zlib_wrap(&raw, &data);
        assert_eq!(inflate_vec(&stream, 999), Err(InflateError::OutputFull));
        assert_eq!(inflate_vec(&stream, 1000).unwrap(), data);
    }
}

#[test]
fn bad_headers_checksums_and_blocks_are_errors() {
    let mut bad = DYNAMIC;
    bad[112] ^= 1;
    assert_eq!(inflate_vec(&bad, 200), Err(InflateError::Checksum));
    assert_eq!(
        inflate_vec(&DYNAMIC[..60], 200),
        Err(InflateError::Truncated)
    );
    assert_eq!(
        inflate_vec(&DYNAMIC[..111], 200),
        Err(InflateError::Truncated)
    );
    assert_eq!(inflate_vec(&[], 10), Err(InflateError::Truncated));
    assert!(matches!(
        inflate_vec(&[0x79, 0x9c], 10),
        Err(InflateError::Malformed(_))
    ));
    assert!(matches!(
        inflate_vec(&[0x77, 0x9c], 10),
        Err(InflateError::Malformed(_))
    ));
    // FDICT set, with a valid check.
    assert!(matches!(
        inflate_vec(&[0x78, 0xBB, 0, 0, 0, 0], 10),
        Err(InflateError::Malformed(_))
    ));
    // Reserved block type 3.
    assert!(matches!(
        inflate_vec(&[0x78, 0x9c, 0x07], 10),
        Err(InflateError::Malformed(_))
    ));
    // A stored length whose complement differs.
    let mut stored = raw_stored(b"abc", 10);
    stored[3] ^= 1;
    assert!(matches!(
        inflate_raw(&stored, &mut [0; 8]),
        Err(InflateError::Malformed(_))
    ));
    // A copy before the start of the output.
    assert!(matches!(
        inflate_raw(&[0x03, 0x02, 0x00], &mut [0; 10]),
        Err(InflateError::Malformed(_))
    ));
}

/// A dynamic block header with the given code length code lengths and
/// literal/length and distance lengths, written with our bit writer.
fn dynamic_header(cl: &[u8; 19], lengths: &[u8], nlen: usize) -> Vec<u8> {
    let order = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut w = BitWriter::default();
    w.bits(1 | 2 << 1, 3);
    w.bits(u32::try_from(nlen - 257).unwrap(), 5);
    w.bits(u32::try_from(lengths.len() - nlen - 1).unwrap(), 5);
    w.bits(15, 4);
    for &at in &order {
        w.bits(u32::from(cl[at]), 3);
    }
    // The code length code: every used symbol gets length `cl[s]`, codes
    // assigned canonically.
    let mut codes = [0_u32; 19];
    let mut code = 0;
    for len in 1..=7 {
        for s in 0..19 {
            if cl[s] == len {
                codes[s] = code;
                code += 1;
            }
        }
        code <<= 1;
    }
    for &len in lengths {
        w.code(codes[usize::from(len)], u32::from(cl[usize::from(len)]));
    }
    w.finish()
}

#[test]
fn over_subscribed_and_incomplete_codes_are_errors() {
    // Code length code: symbols 0, 1, 5 and 8 of length 2 (complete).
    let mut cl = [0_u8; 19];
    for s in [0, 1, 5, 8] {
        cl[s] = 2;
    }
    // Over-subscribed literal/length code: three codes of length 1.
    let mut lengths = vec![0_u8; 258];
    lengths[0] = 1;
    lengths[1] = 1;
    lengths[256] = 1;
    lengths.push(1); // one distance code
    let stream = dynamic_header(&cl, &lengths, 257);
    assert_eq!(
        inflate_raw(&stream, &mut [0; 8]),
        Err(InflateError::Malformed("an over-subscribed code"))
    );
    // Incomplete: one code of length 1 and one of length 5.
    let mut lengths = vec![0_u8; 258];
    lengths[65] = 1;
    lengths[256] = 5;
    lengths.push(1);
    let stream = dynamic_header(&cl, &lengths, 257);
    assert_eq!(
        inflate_raw(&stream, &mut [0; 8]),
        Err(InflateError::Malformed("an incomplete code"))
    );
    // No end-of-block code.
    let mut lengths = vec![0_u8; 258];
    lengths[0] = 1;
    lengths[1] = 1;
    lengths.push(1);
    let stream = dynamic_header(&cl, &lengths, 257);
    assert_eq!(
        inflate_raw(&stream, &mut [0; 8]),
        Err(InflateError::Malformed("no end-of-block code"))
    );
}

#[test]
fn every_truncation_and_bit_flip_is_an_error_or_a_decode_never_a_panic() {
    let mut noise = Noise(0x5eed_5eed_5eed_5eed);
    let data = sample(&mut noise, 3, 3000);
    let streams = [
        miniz_oxide::deflate::compress_to_vec_zlib(&data, 6),
        zlib_wrap(&raw_fixed(&data, 1024), &data),
        zlib_wrap(&raw_stored(&data, 500), &data),
    ];
    let mut out = vec![0; data.len()];
    for stream in &streams {
        for cut in 0..stream.len() {
            assert!(inflate_zlib(&stream[..cut], &mut out).is_err(), "cut {cut}");
        }
        for _ in 0..2000 {
            let mut bad = stream.clone();
            let bit = noise.below(bad.len() * 8);
            bad[bit / 8] ^= 1 << (bit % 8);
            let _ = inflate_zlib(&bad, &mut out);
        }
    }
    for _ in 0..2000 {
        let len = noise.below(400);
        let bytes: Vec<u8> = (0..len).map(|_| noise.next().to_le_bytes()[0]).collect();
        let _ = inflate_raw(&bytes, &mut out);
    }
}

#[test]
fn adler32_matches_known_values() {
    assert_eq!(adler32(b""), 1);
    assert_eq!(adler32(b"a"), 0x0062_0062);
    assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    // Past one reduction interval: 6000 bytes of 0xFF.
    assert_eq!(adler32(&[0xFF; 6000]), {
        let (mut a, mut b) = (1_u64, 0_u64);
        for _ in 0..6000 {
            a = (a + 255) % 65_521;
            b = (b + a) % 65_521;
        }
        u32::try_from(b << 16 | a).unwrap()
    });
}

/// `miniz_oxide`, at every level, over every kind of input: our decoder
/// gives the input back wherever miniz does; miniz decodes our encoder's
/// streams; and on damaged streams the two agree on what they decode.
#[test]
fn agrees_with_miniz_oxide() {
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    let (mut streams, mut damaged, mut both_ok, mut disagree) = (0, 0, 0, 0);
    for round in 0..64 {
        let len = [0, 1, 17, 1000, 40_000, 70_000, 5000, 300][round % 8];
        let data = sample(&mut noise, round, len);
        for level in 0..=10 {
            let stream = miniz_oxide::deflate::compress_to_vec_zlib(&data, level);
            assert_eq!(inflate_vec(&stream, len).unwrap(), data, "{round}/{level}");
            streams += 1;
            let bit = noise.below(stream.len() * 8);
            let mut bad = stream.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            let ours = inflate_vec(&bad, len);
            let mut theirs = vec![0; len];
            let theirs = miniz_oxide::inflate::decompress_slice_iter_to_slice(
                &mut theirs,
                std::iter::once(&bad[..]),
                true,
                false,
            )
            .map(|n| theirs[..n].to_vec());
            damaged += 1;
            match (&ours, &theirs) {
                (Ok(a), Ok(b)) => {
                    both_ok += 1;
                    assert_eq!(a, b, "{round}/{level}");
                }
                (Err(_), Err(_)) => {}
                _ => disagree += 1,
            }
        }
        if len <= 5000 {
            let ours = zlib_wrap(&raw_fixed(&data, 2048), &data);
            assert_eq!(
                miniz_oxide::inflate::decompress_to_vec_zlib(&ours).unwrap(),
                data
            );
        }
    }
    println!(
        "miniz_oxide: {streams} streams decoded alike; {damaged} damaged, \
         {both_ok} decoded by both alike, {disagree} accepted by one only"
    );
    assert_eq!(disagree, 0);
}

/// Release benchmark against `miniz_oxide` on 8 MiB of mixed synthetic
/// data at level 6:
/// `cargo test --release -p vi-formats inflate_throughput -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn inflate_throughput() {
    let mut noise = Noise(0x0123_4567_89ab_cdef);
    let mut data = Vec::new();
    for kind in 0..32 {
        data.extend(sample(&mut noise, kind, 256 << 10));
    }
    let stream = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
    let mut out = vec![0; data.len()];
    let mut rate = |f: &mut dyn FnMut(&mut [u8])| {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let started = std::time::Instant::now();
            f(&mut out);
            best = best.min(started.elapsed().as_secs_f64());
        }
        f64::from(u32::try_from(data.len()).unwrap()) / best / 1e6
    };
    let ours = rate(&mut |out| {
        inflate_zlib(&stream, out).unwrap();
    });
    let theirs = rate(&mut |out| {
        let input = std::iter::once(&stream[..]);
        miniz_oxide::inflate::decompress_slice_iter_to_slice(out, input, true, false).unwrap();
    });
    println!("inflate: ours {ours:.0} MB/s, miniz_oxide {theirs:.0} MB/s");
}
