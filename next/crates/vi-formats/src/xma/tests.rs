//! XMA tests on frames our own encoder builds and on noise, with the old
//! crate's decoder (`crates/pvi-formats`) as the oracle: both must give
//! the same samples, bit for bit, frame after frame.

use super::vlc::{COEF0_CODE, SCALE_CODE, VEC1_CODE, VEC2_CODE, VEC4_CODE, Vlc};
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

    /// `len` bytes of even noise, or of mostly zeros (`density` 1) or
    /// mostly ones (2), which take other paths through a frame.
    fn bytes(&mut self, len: usize, density: usize) -> Vec<u8> {
        (0..len)
            .map(|_| {
                let [a, b, c, ..] = self.next().to_le_bytes();
                match density {
                    0 => a,
                    1 => a & b & c,
                    _ => a | b | c,
                }
            })
            .collect()
    }
}

/// Writes bits most significant first.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bits: usize,
}

impl BitWriter {
    fn put(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            if self.bits.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if value >> i & 1 == 1 {
                *self.bytes.last_mut().unwrap() |= 0x80 >> (self.bits % 8);
            }
            self.bits += 1;
        }
    }

    fn bit(&mut self, on: bool) {
        self.put(u32::from(on), 1);
    }

    fn code<const N: usize>(&mut self, vlc: &Vlc<N>, symbol: i32) -> bool {
        match vlc.code_of(symbol) {
            Some((code, len)) => {
                self.put(code >> (32 - u32::from(len)), u32::from(len));
                true
            }
            None => false,
        }
    }
}

/// What one synthetic frame holds: the subframe sizes every channel uses
/// (a fixed tiling), whether stereo uses the mid/side transform, and per
/// channel and subframe the coefficients (small integers) coded by vector
/// codes up to a multiple of four, the rest zero.
struct FrameSpec {
    sizes: Vec<usize>,
    mid_side: bool,
    /// Per subframe, per channel.
    coeffs: Vec<Vec<Vec<i32>>>,
    scale: Vec<i32>,
}

/// The values of a vector group, coded with VEC4, VEC2 or VEC1 and their
/// escapes, then the signs.
fn write_group(w: &mut BitWriter, group: &[i32]) {
    let v: Vec<u32> = group.iter().map(|x| x.unsigned_abs()).collect();
    let packed = (v[0] << 12 | v[1] << 8 | v[2] << 4 | v[3]).cast_signed();
    if !(v.iter().all(|&x| x < 16) && w.code(&VEC4_CODE, packed)) {
        assert!(w.code(&VEC4_CODE, -1));
        for pair in v.chunks(2) {
            let packed = (pair[0] << 4 | pair[1]).cast_signed();
            if !(pair.iter().all(|&x| x < 16) && w.code(&VEC2_CODE, packed)) {
                assert!(w.code(&VEC2_CODE, -1));
                for &x in pair {
                    let escape = 100;
                    if x < escape {
                        assert!(w.code(&VEC1_CODE, x.cast_signed()));
                    } else {
                        assert!(w.code(&VEC1_CODE, escape.cast_signed()));
                        w.bit(false);
                        w.put(x - escape, 8);
                    }
                }
            }
        }
    }
    for &x in group {
        if x != 0 {
            w.bit(x > 0);
        }
    }
}

/// One subframe of every channel: header, scale factors (new in the first
/// subframe, carried after), coefficients.
fn write_subframe(w: &mut BitWriter, spec: &FrameSpec, index: usize, bands: usize) {
    let channels = spec.coeffs[index].len();
    let len = spec.sizes[index];
    w.bit(false); // no fill bits
    w.bit(false); // reserved
    if channels == 2 {
        w.bit(false);
        if spec.mid_side {
            w.bit(false);
            w.bit(true); // every band
        } else {
            w.bit(true);
            w.bit(false);
        }
    }
    for _ in 0..channels {
        w.bit(true); // coefficients follow
    }
    w.bit(true); // vector-coded counts follow
    let num_bits = log2(len.div_ceil(4)) + 1;
    for c in &spec.coeffs[index] {
        w.put(u32::try_from(c.len() / 4).unwrap(), num_bits);
    }
    w.put(0, 6); // quantisation step delta 0
    if channels == 2 {
        w.put(0, 3);
        w.bit(false);
        w.bit(false);
    }
    for _ in 0..channels {
        if index == 0 {
            w.put(0, 2); // scale factor step 1
            let mut previous = 45;
            for &sf in &spec.scale[..bands] {
                assert!(w.code(&SCALE_CODE, sf - previous));
                previous = sf;
            }
        } else {
            w.bit(false); // carried as they are
        }
    }
    for c in &spec.coeffs[index] {
        w.bit(false); // run-level table 0
        for group in c.chunks(4) {
            write_group(w, group);
        }
        if c.len() < len {
            assert!(w.code(&COEF0_CODE, 1)); // end of coefficients
        }
    }
}

/// The frame `spec` describes, its bits from the length field on.
fn write_frame(spec: &FrameSpec, decoder_bands: &frame::Bands) -> (Vec<u8>, usize) {
    let channels = spec.coeffs[0].len();
    let mut w = BitWriter::default();
    w.put(0, 15); // the length, filled in below
    w.bit(true); // fixed tiling
    let mut offset = 0;
    for &len in &spec.sizes {
        if offset != FRAME_SAMPLES - SUBFRAME_SAMPLES {
            match len {
                512 => w.bit(false),
                256 => w.put(0b10, 2),
                _ => w.put(0b11, 2),
            }
        }
        offset += len;
    }
    if channels == 2 {
        w.bit(false); // no post-processing transform
    }
    w.put(0, 8);
    w.bit(false); // no trims
    for index in 0..spec.sizes.len() {
        let table = log2(FRAME_SAMPLES / spec.sizes[index]) as usize;
        write_subframe(&mut w, spec, index, decoder_bands.num_sfb[table]);
    }
    w.bit(false); // the "more frames" bit
    let bits = w.bits;
    let len = u32::try_from(bits).unwrap();
    for i in 0..15 {
        if len >> (14 - i) & 1 == 1 {
            w.bytes[i / 8] |= 0x80 >> (i % 8);
        }
    }
    (w.bytes, bits)
}

/// A frame of `channels` with the subframe `sizes`, coefficients drawn
/// from `noise` (mostly small, some above 15 and above 100).
fn random_spec(noise: &mut Noise, channels: usize, sizes: &[usize]) -> FrameSpec {
    let coeffs = sizes
        .iter()
        .map(|&len| {
            (0..channels)
                .map(|_| {
                    let n = 4 * (1 + noise.below(len / 4));
                    (0..n)
                        .map(|_| {
                            let magnitude = match noise.below(20) {
                                0..=9 => 0,
                                10..=17 => noise.below(4),
                                18 => noise.below(60),
                                _ => noise.below(200),
                            };
                            let magnitude = i32::try_from(magnitude).unwrap();
                            if noise.below(2) == 0 {
                                magnitude
                            } else {
                                -magnitude
                            }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let scale = (0..MAX_BANDS)
        .map(|_| 40 + i32::try_from(noise.below(10)).unwrap())
        .collect();
    FrameSpec {
        sizes: sizes.to_vec(),
        mid_side: noise.below(2) == 0,
        coeffs,
        scale,
    }
}

/// Decodes `frames` with both decoders; returns the frames ours decodes
/// without error and the peak sample, and checks every sample matches.
fn compare(channels: usize, rate: u32, frames: &[(Vec<u8>, usize)]) -> (usize, i16) {
    let mut ours = Decoder::new(channels, rate);
    let mut old = pvi_formats::xma::Decoder::new(channels, rate);
    let mut pcm = vec![0_i16; FRAME_SAMPLES * MAX_CHANNELS];
    let (mut good, mut peak) = (0, 0_i16);
    for (i, (data, bits)) in frames.iter().enumerate() {
        let mut expected = Vec::new();
        let old_ok = old.decode(data, *bits, &mut expected).is_ok();
        let new = ours.decode(data, *bits, &mut pcm);
        assert_eq!(new.is_ok(), old_ok, "frame {i}: {new:?}");
        assert_eq!(&pcm[..expected.len()], &expected[..], "frame {i}");
        good += usize::from(old_ok);
        peak = expected.iter().fold(peak, |p, s| p.max(s.saturating_abs()));
    }
    let mut expected = Vec::new();
    old.flush(&mut expected);
    assert_eq!(ours.flush(&mut pcm), Ok(FRAME_SAMPLES / 2));
    assert_eq!(&pcm[..expected.len()], &expected[..], "flush");
    (good, peak)
}

/// Frames from our encoder, mono and stereo, at every rate and with every
/// tiling: they decode, they are not silent, and the old decoder gives the
/// same samples.
#[test]
fn encoded_frames_decode_as_the_old_decoder_decodes_them() {
    let tilings: [&[usize]; 6] = [
        &[512],
        &[256, 256],
        &[128, 128, 128, 128],
        &[256, 128, 128],
        &[128, 384 - 128, 128],
        &[128, 128, 256],
    ];
    let mut noise = Noise(0x2545_f491_4f6c_dd1d);
    let mut frames_checked = 0;
    for channels in [1, 2] {
        for rate in [24_000, 32_000, 44_100, 48_000] {
            let bands = frame::Bands::new(rate);
            let frames: Vec<_> = (0..24)
                .map(|i| write_frame(&random_spec(&mut noise, channels, tilings[i % 6]), &bands))
                .collect();
            let (good, peak) = compare(channels, rate, &frames);
            assert_eq!(good, frames.len(), "{channels} channels at {rate} Hz");
            assert!(peak > 100, "{channels} channels at {rate} Hz: peak {peak}");
            frames_checked += good;
        }
    }
    println!("XMA oracle: {frames_checked} encoded frames decode to identical samples");
}

/// A frame of one coefficient decodes to a tone at that coefficient's
/// frequency: bin `k` of a 512-sample subframe is (k + 0.5) / 1024 cycles
/// per sample.
#[test]
fn one_coefficient_decodes_to_its_tone() {
    let k = 40;
    let mut coeffs = vec![0; 48];
    coeffs[k] = 15;
    let spec = FrameSpec {
        sizes: vec![512],
        mid_side: false,
        coeffs: vec![vec![coeffs]],
        scale: vec![45; MAX_BANDS],
    };
    let mut decoder = Decoder::new(1, 48_000);
    let (data, bits) = write_frame(&spec, &frame::Bands::new(48_000));
    let mut pcm = [0_i16; FRAME_SAMPLES];
    // The second frame's output is a whole windowed block.
    assert_eq!(decoder.decode(&data, bits, &mut pcm), Ok(FRAME_SAMPLES));
    assert_eq!(decoder.decode(&data, bits, &mut pcm), Ok(FRAME_SAMPLES));
    let power = |f: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &s) in pcm.iter().enumerate() {
            let phase = 2.0 * std::f64::consts::PI * f * f64::from(u32::try_from(n).unwrap());
            re += f64::from(s) * phase.cos();
            im += f64::from(s) * phase.sin();
        }
        re * re + im * im
    };
    let bin = |k: usize| (f64::from(u32::try_from(k).unwrap()) + 0.5) / 1024.0;
    let at = power(bin(k));
    for other in [k / 2, k + 20, k * 3] {
        assert!(at > 20.0 * power(bin(other)), "bin {other}");
    }
    assert!(pcm.iter().any(|&s| s.abs() > 50));
}

/// Frames of noise, mono and stereo at each sample rate, with bit counts
/// up to the end of the data: the old decoder's samples, frame after frame
/// (its state carried through frames that fail).
#[test]
fn noise_frames_decode_as_the_old_decoder_decodes_them() {
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    let (mut frames, mut good) = (0, 0);
    for channels in [1, 2] {
        for rate in [24_000, 32_000, 44_100, 48_000] {
            let stream: Vec<_> = (0..64)
                .map(|round| {
                    let data = noise.bytes(round * 89 % 4096, [0, 0, 1, 2][round % 4]);
                    let bits = match round % 2 {
                        0 => data.len() * 8,
                        _ => noise.below(data.len() * 8 + 1),
                    };
                    (data, bits)
                })
                .collect();
            frames += stream.len();
            good += compare(channels, rate, &stream).0;
        }
    }
    println!("XMA oracle: {frames} noise frames ({good} decoding) give identical samples");
}

/// Encoded frames with bits flipped: the old decoder's samples, whether
/// the frames decode or not.
#[test]
fn damaged_frames_decode_as_the_old_decoder_decodes_them() {
    let mut noise = Noise(0xd1b5_4a32_d192_ed03);
    for channels in [1, 2] {
        let bands = frame::Bands::new(48_000);
        let stream: Vec<_> = (0..200)
            .map(|_| {
                let (mut data, bits) =
                    write_frame(&random_spec(&mut noise, channels, &[256, 128, 128]), &bands);
                for _ in 0..=noise.below(4) {
                    let bit = noise.below(bits - 15) + 15;
                    data[bit / 8] ^= 0x80 >> (bit % 8);
                }
                (data, bits)
            })
            .collect();
        compare(channels, 48_000, &stream);
    }
}

/// Bit counts past the end of a frame's data, up to `usize::MAX`, and an
/// output too small: a frame of samples, or the output untouched.
#[test]
fn bit_counts_past_the_data_and_short_outputs() {
    let mut noise = Noise(0x6a09_e667_f3bc_c908);
    for channels in [1, 2] {
        let mut decoder = Decoder::new(channels, 48_000);
        let mut pcm = vec![7_i16; FRAME_SAMPLES * channels];
        for round in 0..48 {
            let len = [0, 1, 2, 3, 5, 8, 40, 300][round % 8];
            let data = noise.bytes(len, [0, 0, 1, 2][round / 8 % 4]);
            let bits = match round % 3 {
                0 => data.len() * 8 + 1 + noise.below(1 << 16),
                1 => usize::MAX / 2 + noise.below(1 << 20),
                _ => usize::MAX,
            };
            let result = decoder.decode(&data, bits, &mut pcm);
            assert!(result.is_ok() || matches!(result, Err(XmaError::Malformed(_))));
        }
        let mut short = vec![7_i16; FRAME_SAMPLES * channels - 1];
        let result = decoder.decode(&[0; 8], 64, &mut short);
        assert_eq!(result, Err(XmaError::Output(short.len())));
        assert!(short.iter().all(|&s| s == 7));
        assert!(decoder.flush(&mut short[..10]).is_err());
    }
}
