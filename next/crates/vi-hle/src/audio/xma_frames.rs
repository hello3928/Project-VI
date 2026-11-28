//! XMA2 framing: finding the frames in a buffer of packets.
//!
//! A buffer holds 2048-byte packets. Each starts with a 32-bit header (MSB
//! first): the number of frames that begin in the packet (6 bits), the bit
//! offset after the header of the first one (15), metadata (3), and how
//! many packets of other streams follow before this stream's next packet
//! (8). Frames run on across packets, skipping headers and other streams'
//! packets; each starts with its length in bits (15, the field included).
//! After a packet's last frame the rest of the packet is padding.
//!
//! Positions are bit offsets in the buffer, headers included, as the
//! hardware's context words hold them. This is framing only: what a frame
//! decodes to is [`crate::audio::xma::XmaDecoder`]'s job. It belongs with
//! the codec in `vi-formats` once one decodes XMA there.

/// Bytes of one packet.
pub const PACKET_BYTES: usize = 2048;
/// Bits of one packet.
pub const PACKET_BITS: usize = PACKET_BYTES * 8;
/// Bits of a packet header.
pub const HEADER_BITS: usize = 32;
/// Samples per channel in one frame.
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of skips and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
/// Bits of a frame's length field.
const LENGTH_BITS: u32 = 15;
/// The largest frame, in bytes (a 15-bit length in bits).
pub const MAX_FRAME_BYTES: usize = (1 << LENGTH_BITS) / 8;
/// The most packets looked through for the next one with a frame.
const MAX_PACKET_SEARCH: usize = 4096;

/// A packet's header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketHeader {
    /// Frames that begin in the packet.
    pub frames: u32,
    /// Where the first of them begins, in bits after the header.
    pub first_frame_bit: u32,
    /// Packets of other streams before this stream's next.
    pub skip: u32,
}

/// The header of packet `index` of `data`.
#[must_use]
pub fn packet_header(data: &[u8], index: usize) -> Option<PacketHeader> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let bytes = data.get(start..start.checked_add(4)?)?;
    let word = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    Some(PacketHeader {
        frames: word >> 26,
        first_frame_bit: (word >> 11) & 0x7fff,
        skip: word & 0xff,
    })
}

/// One frame found in a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// Its length in bits, its length field included.
    pub bits: usize,
    /// Where it starts.
    pub start: usize,
    /// Where the next frame starts; `None` if the buffer holds no more.
    pub next: Option<usize>,
}

impl Frame {
    /// The bytes its bits fill.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bits.div_ceil(8)
    }
}

/// Reads bits of one stream in a buffer of packets.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn bit(&mut self) -> Option<u8> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            let entered = self.pos / PACKET_BITS;
            if entered > 0 {
                let skip = packet_header(self.data, entered - 1)?.skip as usize;
                self.pos = entered.checked_add(skip)?.checked_mul(PACKET_BITS)?;
            }
            self.pos += HEADER_BITS;
        }
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit)
    }

    fn bits(&mut self, count: u32) -> Option<u32> {
        let mut value = 0;
        for _ in 0..count {
            value = value << 1 | u32::from(self.bit()?);
        }
        Some(value)
    }
}

/// Reads the frame starting at bit `start` of `data` into `out`, MSB first
/// from its length field on.
#[must_use]
pub fn read_frame(data: &[u8], start: usize, out: &mut [u8; MAX_FRAME_BYTES]) -> Option<Frame> {
    let mut cursor = Cursor { data, pos: start };
    let bits = cursor.bits(LENGTH_BITS)? as usize;
    if bits <= LENGTH_BITS as usize || bits == 0x7fff {
        return None;
    }
    let mut cursor = Cursor { data, pos: start };
    out.fill(0);
    for at in 0..bits {
        let bit = cursor.bit()?;
        out[at / 8] |= bit << (7 - at % 8);
    }
    let next = next_frame(data, start, cursor.pos);
    Some(Frame { bits, start, next })
}

/// Where the frame after the one at `start`..`end` begins.
fn next_frame(data: &[u8], start: usize, end: usize) -> Option<usize> {
    let index = start / PACKET_BITS;
    let header = packet_header(data, index)?;
    let end_packet = (end - 1) / PACKET_BITS;
    let next = if end.is_multiple_of(PACKET_BITS) {
        first_frame_after(data, end_packet)?
    } else if end_packet == index {
        if is_last_in_packet(data, index, header, start)? {
            first_frame_after(data, end_packet)?
        } else {
            end
        }
    } else if packet_header(data, end_packet)?.frames == 0 {
        first_frame_after(data, end_packet)?
    } else {
        end
    };
    (next / 8 < data.len()).then_some(next)
}

/// Whether the frame at `start` is the last to begin in packet `index`.
fn is_last_in_packet(
    data: &[u8],
    index: usize,
    header: PacketHeader,
    start: usize,
) -> Option<bool> {
    let mut at = index * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    // A packet holds at most 63 frame starts.
    for number in 0..64 {
        if at >= start {
            return Some(number + 1 >= header.frames);
        }
        let bits = Cursor { data, pos: at }.bits(LENGTH_BITS)? as usize;
        if bits <= LENGTH_BITS as usize {
            return None;
        }
        at += bits;
    }
    None
}

/// The first frame of this stream's next packet after `packet` that has
/// one.
fn first_frame_after(data: &[u8], packet: usize) -> Option<usize> {
    let mut next = packet + 1 + packet_header(data, packet)?.skip as usize;
    for _ in 0..MAX_PACKET_SEARCH {
        let header = packet_header(data, next)?;
        if header.frames > 0 {
            return Some(next * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize);
        }
        next += 1 + header.skip as usize;
    }
    None
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Writes `value`'s low `width` bits at bit `at`, MSB first.
    pub(crate) fn put(data: &mut [u8], at: usize, value: u32, width: usize) {
        for i in 0..width {
            let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
            let mask = 0x80 >> (p % 8);
            data[p / 8] = if bit == 1 {
                data[p / 8] | mask
            } else {
                data[p / 8] & !mask
            };
        }
    }

    /// `packets` packets of three 31-bit frames each, padded with ones.
    pub(crate) fn three_frames_per_packet(packets: usize) -> Vec<u8> {
        let mut data = vec![0xff; packets * PACKET_BYTES];
        for packet in 0..packets {
            let base = packet * PACKET_BITS;
            put(&mut data, base, 3 << 26, 32);
            for frame in 0..3 {
                let at = base + 32 + frame * 31;
                put(&mut data, at, 31, 15);
                put(&mut data, at + 15, 0, 16);
            }
        }
        data
    }

    #[test]
    fn frames_follow_each_other_then_the_next_packet() {
        let data = three_frames_per_packet(2);
        let mut out = [0; MAX_FRAME_BYTES];
        let first = read_frame(&data, 32, &mut out).unwrap();
        assert_eq!((first.bits, first.next), (31, Some(63)));
        assert_eq!(&out[..2], &[0x00, 0x3e]);
        let third = read_frame(&data, 94, &mut out).unwrap();
        assert_eq!(third.next, Some(PACKET_BITS + 32));
        let last = read_frame(&data, PACKET_BITS + 94, &mut out).unwrap();
        assert_eq!(last.next, None);
    }

    #[test]
    fn a_frame_crosses_a_packet_and_its_header() {
        let mut data = vec![0xff; 2 * PACKET_BYTES];
        // One frame starting 20 bits before the first packet's end, 60 long.
        let start = PACKET_BITS - 20;
        put(
            &mut data,
            0,
            1 << 26 | u32::try_from(start - 32).unwrap() << 11,
            32,
        );
        put(&mut data, PACKET_BITS, 1 << 26 | 40 << 11, 32);
        put(&mut data, start, 60, 15);
        put(&mut data, start + 15, 0, 5);
        put(&mut data, PACKET_BITS + 32, 0, 20);
        put(&mut data, PACKET_BITS + 52, 0, 20);
        // The next frame right after it, in the second packet.
        put(&mut data, PACKET_BITS + 72, 31, 15);
        let mut out = [0; MAX_FRAME_BYTES];
        let frame = read_frame(&data, start, &mut out).unwrap();
        assert_eq!(frame.next, Some(PACKET_BITS + 72));
        assert!(out[2..8].iter().all(|&b| b == 0));
    }

    #[test]
    fn padding_and_short_lengths_are_not_frames() {
        let data = vec![0xff; PACKET_BYTES];
        let mut out = [0; MAX_FRAME_BYTES];
        assert!(read_frame(&data, 32, &mut out).is_none());
        assert!(read_frame(&data, PACKET_BITS * 4, &mut out).is_none());
        let mut zero = vec![0; PACKET_BYTES];
        put(&mut zero, 0, 1 << 26, 32);
        assert!(read_frame(&zero, 32, &mut out).is_none());
    }

    #[test]
    fn headers_hold_their_fields() {
        let mut data = vec![0; PACKET_BYTES];
        put(&mut data, 0, 5 << 26 | 1234 << 11 | 3, 32);
        let header = packet_header(&data, 0).unwrap();
        assert_eq!(
            header,
            PacketHeader {
                frames: 5,
                first_frame_bit: 1234,
                skip: 3
            }
        );
        assert!(packet_header(&data, 1).is_none());
    }
}
