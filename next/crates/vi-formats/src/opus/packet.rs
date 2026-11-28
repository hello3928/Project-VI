//! Opus packets (RFC 6716, section 3): the table-of-contents byte and the
//! frame packing of codes 0 to 3, checked against the rules R1 to R7 of
//! section 3.4. Parsing reads the packet only and writes the frame layout
//! into a fixed array: no allocation, and every loop is bounded by
//! [`MAX_FRAMES`].

use super::OpusError;

/// The most frames one packet holds (R5).
pub const MAX_FRAMES: usize = 48;
/// The longest frame, in bytes (R2).
pub const MAX_FRAME_BYTES: usize = 1275;
/// The longest a packet lasts: 120 ms at 48 kHz (R5).
pub const MAX_PACKET_SAMPLES: usize = 5760;

/// Which of the codec's layers a packet's configuration uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// SILK only (configurations 0-11).
    Silk,
    /// SILK and CELT together (12-15).
    Hybrid,
    /// CELT only (16-31).
    Celt,
}

/// A packet's audio bandwidth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bandwidth {
    /// 4 kHz.
    Narrow,
    /// 6 kHz.
    Medium,
    /// 8 kHz.
    Wide,
    /// 12 kHz.
    SuperWide,
    /// 20 kHz.
    Full,
}

/// A parsed packet: its configuration and where its frames are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Packet {
    /// The configuration number, 0-31.
    pub config: u8,
    /// The layers that configuration uses.
    pub mode: Mode,
    /// Its bandwidth.
    pub bandwidth: Bandwidth,
    /// Whether the frames are coded stereo.
    pub stereo: bool,
    /// Samples per channel of one frame at 48 kHz.
    pub frame_samples: usize,
    /// Frames in the packet, 1 to [`MAX_FRAMES`].
    pub frames: usize,
    /// Each frame's first byte and length; entries past `frames` are 0.
    layout: [(u32, u16); MAX_FRAMES],
}

impl Packet {
    /// Parses `data`.
    ///
    /// # Errors
    ///
    /// [`OpusError::Malformed`] for a packet that breaks one of RFC 6716's
    /// rules R1 to R7.
    pub fn parse(data: &[u8]) -> Result<Self, OpusError> {
        let toc = *data
            .first()
            .ok_or(OpusError::Malformed("an empty packet"))?;
        let config = toc >> 3;
        let mut packet = Self {
            config,
            mode: mode(config),
            bandwidth: bandwidth(config),
            stereo: toc & 0x04 != 0,
            frame_samples: frame_samples(config),
            frames: 0,
            layout: [(0, 0); MAX_FRAMES],
        };
        let mut reader = Reader { data, at: 1 };
        match toc & 0x03 {
            0 => packet.push(&mut reader, data.len() - 1)?,
            1 => packet.equal_frames(&mut reader, 2, data.len() - 1)?,
            2 => {
                let first = reader.frame_length()?;
                let second = reader.left().checked_sub(first);
                let second =
                    second.ok_or(OpusError::Malformed("frame 1 longer than the packet"))?;
                packet.push(&mut reader, first)?;
                packet.push(&mut reader, second)?;
            }
            _ => packet.code_3(&mut reader)?,
        }
        Ok(packet)
    }

    /// Samples per channel of the whole packet at 48 kHz.
    #[must_use]
    pub fn samples(&self) -> usize {
        self.frames * self.frame_samples
    }

    /// Frame `index`'s bytes of `data`, the packet this was parsed from.
    #[must_use]
    pub fn frame<'a>(&self, data: &'a [u8], index: usize) -> Option<&'a [u8]> {
        let &(start, len) = self.layout.get(..self.frames)?.get(index)?;
        let start = usize::try_from(start).ok()?;
        data.get(start..start + usize::from(len))
    }

    /// The next frame, `len` bytes.
    fn push(&mut self, reader: &mut Reader<'_>, len: usize) -> Result<(), OpusError> {
        if len > MAX_FRAME_BYTES {
            return Err(OpusError::Malformed("a frame longer than 1275 bytes"));
        }
        if self.frames >= MAX_FRAMES {
            return Err(OpusError::Malformed("more than 48 frames"));
        }
        let start = u32::try_from(reader.at).map_err(|_| OpusError::Malformed("a huge packet"))?;
        reader.skip(len)?;
        self.layout[self.frames] = (start, u16::try_from(len).unwrap_or(u16::MAX));
        self.frames += 1;
        Ok(())
    }

    /// `count` frames sharing `bytes` equally (codes 1 and 3 CBR: R3, R6).
    fn equal_frames(
        &mut self,
        reader: &mut Reader<'_>,
        count: usize,
        bytes: usize,
    ) -> Result<(), OpusError> {
        if count == 0 || !bytes.is_multiple_of(count) {
            return Err(OpusError::Malformed(
                "frames of equal size do not divide the packet",
            ));
        }
        for _ in 0..count {
            self.push(reader, bytes / count)?;
        }
        Ok(())
    }

    /// Code 3: a frame count byte, optional padding, then frames of equal
    /// size or each with its length (R5, R6, R7).
    fn code_3(&mut self, reader: &mut Reader<'_>) -> Result<(), OpusError> {
        let header = reader.byte()?;
        let count = usize::from(header & 0x3F);
        if count == 0 || count * self.frame_samples > MAX_PACKET_SAMPLES {
            return Err(OpusError::Malformed("a frame count of 0 or past 120 ms"));
        }
        let padding = if header & 0x40 != 0 {
            reader.padding()?
        } else {
            0
        };
        let vbr = header & 0x80 != 0;
        if !vbr {
            let bytes = reader.left().checked_sub(padding);
            let bytes = bytes.ok_or(OpusError::Malformed("padding longer than the packet"))?;
            return self.equal_frames(reader, count, bytes);
        }
        let mut lengths = [0_usize; MAX_FRAMES];
        let mut total = padding;
        for len in &mut lengths[..count - 1] {
            *len = reader.frame_length()?;
            total += *len;
        }
        let last = reader.left().checked_sub(total);
        lengths[count - 1] = last.ok_or(OpusError::Malformed("frames longer than the packet"))?;
        for &len in &lengths[..count] {
            self.push(reader, len)?;
        }
        Ok(())
    }
}

/// Reads a packet's header bytes.
struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn left(&self) -> usize {
        self.data.len() - self.at
    }

    fn byte(&mut self) -> Result<u8, OpusError> {
        let byte = *self
            .data
            .get(self.at)
            .ok_or(OpusError::Malformed("a packet that ends in its header"))?;
        self.at += 1;
        Ok(byte)
    }

    fn skip(&mut self, n: usize) -> Result<(), OpusError> {
        if n > self.left() {
            return Err(OpusError::Malformed("a frame past the end of the packet"));
        }
        self.at += n;
        Ok(())
    }

    /// A frame length: one byte below 252, else two (section 3.2.1).
    fn frame_length(&mut self) -> Result<usize, OpusError> {
        let first = usize::from(self.byte()?);
        if first < 252 {
            return Ok(first);
        }
        Ok(first + 4 * usize::from(self.byte()?))
    }

    /// Code 3 padding: bytes of 255 add 254 and go on, the first other
    /// byte adds itself and ends (section 3.2.5). The packet bounds it.
    fn padding(&mut self) -> Result<usize, OpusError> {
        let mut total = 0;
        for _ in 0..self.data.len() {
            let byte = self.byte()?;
            if byte < 255 {
                return Ok(total + usize::from(byte));
            }
            total += 254;
        }
        Err(OpusError::Malformed("padding past the end of the packet"))
    }
}

fn mode(config: u8) -> Mode {
    match config {
        0..=11 => Mode::Silk,
        12..=15 => Mode::Hybrid,
        _ => Mode::Celt,
    }
}

fn bandwidth(config: u8) -> Bandwidth {
    match config {
        0..=3 | 16..=19 => Bandwidth::Narrow,
        4..=7 => Bandwidth::Medium,
        8..=11 | 20..=23 => Bandwidth::Wide,
        12 | 13 | 24..=27 => Bandwidth::SuperWide,
        _ => Bandwidth::Full,
    }
}

/// Samples of one frame at 48 kHz (section 3.1, table 2).
fn frame_samples(config: u8) -> usize {
    let index = usize::from(config % 4);
    match config {
        0..=11 => [480, 960, 1920, 2880][index],
        12..=15 => [480, 960][index % 2],
        _ => [120, 240, 480, 960][index],
    }
}
