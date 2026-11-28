//! Opus tests on packets our code builds (the packing by hand, the frames
//! from `opus-pure`'s encoder fed synthetic signals), with `opus-pure` as
//! the oracle: its repacketizer for the packet format, and its decoder
//! driven the way the old runtime drove it for the samples.

use opus_pure::{Application, OpusEncoder, Repacketizer};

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

    fn byte(&mut self) -> u8 {
        self.next().to_le_bytes()[0]
    }
}

/// A signal of `frames` at 48 kHz: two tones and a little noise per
/// channel.
fn signal(noise: &mut Noise, frames: usize, channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * channels);
    for n in 0..frames {
        let t = f64::from(u32::try_from(n).unwrap()) / 48_000.0;
        for c in 0..channels {
            let f = if c == 0 { 440.0 } else { 660.0 };
            let tone = (2.0 * std::f64::consts::PI * f * t).sin() * 0.4
                + (2.0 * std::f64::consts::PI * 3.1 * f * t).sin() * 0.1;
            let hiss = f64::from(noise.byte()) / 255.0 * 0.02 - 0.01;
            #[expect(clippy::cast_possible_truncation, reason = "a test signal in f32")]
            out.push((tone + hiss) as f32);
        }
    }
    out
}

/// Packets of `frame` samples each from `opus-pure`'s encoder.
fn encode(noise: &mut Noise, channels: usize, app: Application, frame: usize) -> Vec<Vec<u8>> {
    let mut encoder = OpusEncoder::new(48_000, channels, app).unwrap();
    let pcm = signal(noise, frame * 12, channels);
    pcm.chunks(frame * channels)
        .map(|chunk| {
            let mut packet = vec![0_u8; 4000];
            let n = encoder.encode(chunk, frame, &mut packet).unwrap();
            packet.truncate(n);
            packet
        })
        .collect()
}

#[test]
fn every_packing_code_parses_to_its_frames() {
    // Code 0: one frame of the rest. Configuration 31: CELT FB 20 ms.
    let p = Packet::parse(&[31 << 3, 1, 2, 3]).unwrap();
    assert_eq!(
        (p.mode, p.bandwidth, p.frames, p.samples()),
        (Mode::Celt, Bandwidth::Full, 1, 960)
    );
    assert_eq!(p.frame(&[31 << 3, 1, 2, 3], 0), Some(&[1, 2, 3][..]));
    // Code 1: two equal frames; configuration 1: SILK NB 20 ms, stereo.
    let data = [1 << 3 | 0x04 | 1, 1, 2, 3, 4];
    let p = Packet::parse(&data).unwrap();
    assert!(p.stereo && p.mode == Mode::Silk && p.samples() == 1920);
    assert_eq!(p.frame(&data, 1), Some(&[3, 4][..]));
    // Code 2: the first frame's length, the second the rest; a two-byte
    // length (252 + 4 × 1 = 256).
    let mut data = vec![13 << 3 | 2, 252, 1];
    data.extend((0..300).map(|i| u8::try_from(i % 256).unwrap()));
    let p = Packet::parse(&data).unwrap();
    assert_eq!(p.mode, Mode::Hybrid);
    assert_eq!(p.frame(&data, 0).unwrap().len(), 256);
    assert_eq!(p.frame(&data, 1).unwrap().len(), 44);
    // Code 3 CBR with padding: 3 frames of 2 bytes, 255 + 3 bytes of
    // padding (254 + 3).
    let mut data = vec![16 << 3 | 3, 0x40 | 3, 255, 3];
    data.extend([9; 6]);
    data.extend([0; 257]);
    let p = Packet::parse(&data).unwrap();
    assert_eq!((p.frames, p.samples()), (3, 360));
    assert_eq!(p.frame(&data, 2), Some(&[9, 9][..]));
    // Code 3 VBR: lengths 1 and 2, the last frame the rest (3).
    let data = [20 << 3 | 3, 0x80 | 3, 1, 2, 7, 8, 8, 9, 9, 9];
    let p = Packet::parse(&data).unwrap();
    assert_eq!(p.frame(&data, 0), Some(&[7][..]));
    assert_eq!(p.frame(&data, 2), Some(&[9, 9, 9][..]));
    assert_eq!(p.frame(&data, 3), None);
}

#[test]
fn packets_breaking_each_rule_are_refused() {
    let refused = |data: &[u8]| matches!(Packet::parse(data), Err(OpusError::Malformed(_)));
    assert!(refused(&[]), "R1: empty");
    let mut long = vec![31 << 3];
    long.extend([0; 1276]);
    assert!(refused(&long), "R2: a frame of 1276 bytes");
    assert!(refused(&[31 << 3 | 1, 1, 2, 3]), "R3: code 1 of odd length");
    assert!(
        refused(&[31 << 3 | 2, 5, 1, 2]),
        "R4: code 2 frame past the end"
    );
    assert!(refused(&[31 << 3 | 2]), "R4: code 2 without a length");
    assert!(refused(&[31 << 3 | 3, 0]), "R5: no frames");
    assert!(refused(&[3 << 3 | 3, 3, 0, 0, 0]), "R5: 3 x 60 ms");
    assert!(refused(&[31 << 3 | 3, 49]), "R5: 49 frames");
    assert!(refused(&[31 << 3 | 3, 2, 1, 2, 3]), "R6: CBR not dividing");
    assert!(
        refused(&[31 << 3 | 3, 0x40 | 1, 5, 1]),
        "R6: padding past the end"
    );
    assert!(
        refused(&[31 << 3 | 3, 0x80 | 2, 9, 1]),
        "R7: VBR lengths past the end"
    );
    assert!(refused(&[31 << 3 | 3]), "code 3 without its count");
}

/// The repacketizer accepts exactly the packets we parse, and gives the
/// same frame count, on random packets of every packing code.
#[test]
fn the_parser_agrees_with_the_repacketizer() {
    let mut noise = Noise(0x2545_f491_4f6c_dd1d);
    let (mut accepted, mut refused) = (0, 0);
    for round in 0..20_000 {
        let len = [1, 2, 3, 5, 9, 40, 300, 1300, 2700][round % 9];
        let mut data: Vec<u8> = (0..len).map(|_| noise.byte()).collect();
        if round % 3 == 0 && len > 1 {
            // Small frame counts, so code 3 packets are often valid.
            data[1] = (data[1] & 0xC0) | u8::try_from(1 + noise.below(4)).unwrap();
        }
        let ours = Packet::parse(&data);
        let mut repacketizer = Repacketizer::new();
        let theirs = repacketizer.cat(&data);
        assert_eq!(
            ours.is_ok(),
            theirs.is_ok(),
            "round {round}: {ours:?} / {theirs:?}"
        );
        if let Ok(packet) = ours {
            assert_eq!(packet.frames, repacketizer.nb_frames(), "round {round}");
            assert_eq!(
                packet.samples(),
                opus_pure::packet::samples_48k(&data).unwrap()
            );
            accepted += 1;
        } else {
            refused += 1;
        }
    }
    println!("Opus packets: {accepted} accepted and {refused} refused by both parsers");
}

/// Decodes `packets` with ours and with a decoder driven as the old
/// runtime drove it (frame size the 120 ms maximum); every sample must be
/// the same. Returns the samples per channel and the peak.
fn compare(channels: usize, packets: &[Vec<u8>]) -> (usize, f32) {
    let mut ours = Decoder::new(channels).unwrap();
    let mut old = opus_pure::OpusDecoder::new(48_000, channels).unwrap();
    let mut pcm = vec![0.0_f32; MAX_PACKET_SAMPLES * channels];
    let mut expected = vec![0.0_f32; MAX_PACKET_SAMPLES * channels];
    let (mut total, mut peak) = (0, 0.0_f32);
    for (i, packet) in packets.iter().enumerate() {
        let n = old
            .decode(packet, MAX_PACKET_SAMPLES, &mut expected)
            .unwrap();
        assert_eq!(ours.decode(packet, &mut pcm), Ok(n), "packet {i}");
        let (a, b) = (&pcm[..n * channels], &expected[..n * channels]);
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "packet {i}"
        );
        total += n;
        peak = b.iter().fold(peak, |p, s| p.max(s.abs()));
    }
    (total, peak)
}

/// Streams from the encoder, mono and stereo, CELT (audio) and SILK or
/// hybrid (voice), every frame duration from 2.5 to 60 ms, and packets of
/// several frames joined by the repacketizer.
#[test]
fn encoded_streams_decode_as_the_old_runtime_decoded_them() {
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    let mut packets_checked = 0;
    for channels in [1, 2] {
        for app in [Application::Audio, Application::Voip] {
            for frame in [120, 240, 480, 960, 1920, 2880] {
                let packets = encode(&mut noise, channels, app, frame);
                let (samples, peak) = compare(channels, &packets);
                assert_eq!(samples, frame * packets.len());
                assert!(
                    peak > 0.05,
                    "{channels} channels, frame {frame}: peak {peak}"
                );
                packets_checked += packets.len();
            }
        }
        // Six 20 ms packets as one 120 ms code-3 packet, and pairs as
        // code-1 or code-2 packets.
        let packets = encode(&mut noise, channels, Application::Audio, 960);
        let mut joined = Vec::new();
        for group in [&packets[..6], &packets[6..8], &packets[8..10]] {
            let mut repacketizer = Repacketizer::new();
            for packet in group {
                repacketizer.cat(packet).unwrap();
            }
            joined.push(repacketizer.out().unwrap());
        }
        assert_eq!(compare(channels, &joined).0, 10 * 960);
        packets_checked += joined.len();
    }
    println!("Opus oracle: {packets_checked} encoded packets decode to identical samples");
}

#[test]
fn short_outputs_bad_channel_counts_and_noise_are_errors_not_panics() {
    assert_eq!(Decoder::new(0).unwrap_err(), OpusError::Channels(0));
    assert_eq!(Decoder::new(3).unwrap_err(), OpusError::Channels(3));
    let mut noise = Noise(0xd1b5_4a32_d192_ed03);
    let packets = encode(&mut noise, 2, Application::Audio, 960);
    let mut decoder = Decoder::new(2).unwrap();
    let mut short = vec![0.0; 960 * 2 - 1];
    assert_eq!(
        decoder.decode(&packets[0], &mut short),
        Err(OpusError::Output {
            room: 1919,
            needed: 1920
        })
    );
    assert!(matches!(
        decoder.decode(&[], &mut short),
        Err(OpusError::Malformed(_))
    ));
    let mut pcm = vec![0.0; MAX_PACKET_SAMPLES * 2];
    for round in 0..3000 {
        let len = 1 + noise.below(400);
        let mut data: Vec<u8> = (0..len).map(|_| noise.byte()).collect();
        if round % 2 == 0 {
            data[0] &= 0xFC; // code 0, so most packets reach the layers
        }
        let _ = decoder.decode(&data, &mut pcm);
        if round % 100 == 0 {
            decoder.reset();
        }
    }
    // After a reset the stream decodes as a fresh one does.
    decoder.reset();
    let mut fresh = Decoder::new(2).unwrap();
    let mut a = vec![0.0; 1920];
    let mut b = vec![0.0; 1920];
    assert_eq!(decoder.decode(&packets[0], &mut a), Ok(960));
    assert_eq!(fresh.decode(&packets[0], &mut b), Ok(960));
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
}
