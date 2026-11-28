//! The lanes: 12 or 16 interleaved rANS streams. Each lane is a run of
//! fragments (a header byte, a length, the payload) coded with one of the
//! 128 models, and a fixed schedule decides which lane takes the next
//! input byte: each round the lanes step in order and take at most 8 bytes
//! between them. A lane that has delivered its symbol for the current
//! position waits until every lane has.

use super::BcPackError;
use super::tables::{BUCKETS, Model, Tables};

/// rANS: decode while the state is above this, read while below.
const LOW: u32 = 1 << 24;
/// Input bytes per schedule round.
const ROUND_BYTES: usize = 8;
/// The most lanes a format has.
pub(super) const MAX_LANES: usize = 16;
/// Rounds in a row without input or output after which no lane can go on.
const IDLE_ROUNDS: u32 = 3;

/// Where a lane is in its current fragment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Phase {
    /// The next byte is a fragment header.
    #[default]
    Header,
    /// The next byte is the length (its low byte, for a long fragment).
    Length,
    /// The next byte is a long fragment's length high byte.
    LengthHigh,
    /// The fragment's payload.
    Payload,
}

/// What a fragment's header says beyond its model.
#[derive(Debug, Clone, Copy, Default)]
struct Fragment {
    /// The length takes two bytes.
    long: bool,
    /// The state starts from 0 after the fragment.
    reset: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct Lane {
    /// Symbol bits - 1 at the full alphabet.
    width: u8,
    phase: Phase,
    fragment: Fragment,
    model: u8,
    need: bool,
    latch: Option<u8>,
    out: Option<u8>,
    stalled: bool,
    x: u32,
    left: u32,
}

/// The bucket holding `slot` (below 65536): the last whose start is at or
/// below it. The window table gives the bucket of the window's first slot;
/// later buckets that start inside the window are stepped over.
pub(super) fn bucket_of(model: &Model, slot: u32) -> usize {
    let mut b = usize::from(model.window[(slot >> 8) as usize & 0xff]);
    for _ in 0..BUCKETS {
        match model.start.get(b + 1) {
            Some(&next) if next <= slot => b += 1,
            _ => break,
        }
    }
    b
}

fn low_u8(v: u32) -> u8 {
    v.to_le_bytes()[0]
}

fn low_u32(v: u64) -> u32 {
    let b = v.to_le_bytes();
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

impl Lane {
    /// One step: take the latched byte (header, length or payload) and
    /// decode at most one symbol.
    fn step(&mut self, t: &Tables) {
        if self.phase == Phase::Payload {
            self.payload(t);
            return;
        }
        let Some(b) = self.latch.take() else {
            return;
        };
        self.need = true;
        match self.phase {
            Phase::Header => {
                // The top two bits shrink the alphabet; widths are at least 3.
                let group = self.width.saturating_sub(b >> 6);
                self.model = group * 16 + (b & 15);
                self.fragment = Fragment {
                    reset: b & 0x10 != 0,
                    long: b & 0x20 != 0,
                };
                self.left = 0;
                self.phase = Phase::Length;
            }
            Phase::Length if self.fragment.long => {
                self.left = b.into();
                self.phase = Phase::LengthHigh;
            }
            Phase::Length => {
                self.left = u32::from(b) + 1;
                self.phase = Phase::Payload;
            }
            Phase::LengthHigh | Phase::Payload => {
                self.left = ((u32::from(b) << 8) | self.left) + 257;
                self.phase = Phase::Payload;
            }
        }
    }

    fn payload(&mut self, t: &Tables) {
        let mut x = self.x;
        if x < LOW
            && let Some(b) = self.latch.take()
        {
            self.left = self.left.wrapping_sub(1);
            x = (x << 8) | u32::from(b);
        }
        self.need = self.left != 0 && self.latch.is_none();
        if x > LOW {
            let (sym, next) = decode_symbol(&t.models[usize::from(self.model) % t.models.len()], x);
            self.x = next;
            self.out = Some(sym);
        } else if self.left != 0 {
            // At exactly 2^24 the lane neither reads nor decodes again; only
            // a lane that has delivered its symbols may end up there.
            self.x = x;
        } else {
            // The fragment ends; a byte read in this step does not reach
            // the carried state.
            self.phase = Phase::Header;
            self.need = self.latch.is_none();
            if self.fragment.reset {
                self.x = 0;
            }
        }
    }
}

/// One rANS decode from state `x` (above 2^24): the symbol and the next
/// state.
pub(super) fn decode_symbol(model: &Model, x: u32) -> (u8, u32) {
    let slot = x & 0xffff;
    let b = bucket_of(model, slot);
    // Bucket 0 holds symbol 0, which owns slots 1 .. f[0] - 1 (slot 0 is
    // never used). Bucket b > 0 holds 2^(b-1) symbols of frequency f[b]
    // from start[b] on; offsets and frequencies are below 2^16, where the
    // reciprocal divides exactly.
    let (sym, f, rem) = if b == 0 {
        (0, model.freq[0].wrapping_sub(1), slot.wrapping_sub(1))
    } else {
        let offset = slot.wrapping_sub(model.start[b]);
        let q = low_u32((u64::from(offset) * model.recip[b]) >> 32);
        let f = model.freq[b];
        (
            (1u32 << (b - 1)) + q,
            f,
            offset.wrapping_sub(q.wrapping_mul(f)),
        )
    };
    ((low_u8(sym)), (x >> 16).wrapping_mul(f).wrapping_add(rem))
}

/// What receives the symbols: one record of `lanes * per` symbols per
/// block, lane `j`'s `k`-th symbol at `j * per + k`.
pub(super) trait Records {
    /// Block `block`'s record is complete.
    fn record(&mut self, block: usize, record: &[u8]) -> Result<(), BcPackError>;
}

/// The shape of a format's lanes.
#[derive(Debug, Clone, Copy)]
pub(super) struct Shape {
    /// Each lane's symbol width.
    pub(super) widths: &'static [u8],
    /// Symbols per lane per block.
    pub(super) per: usize,
}

/// Decodes `blocks` records, taking input from `fetch` (given the lane
/// that takes the byte), at most `input` bytes of it.
pub(super) fn run(
    t: &Tables,
    shape: Shape,
    blocks: usize,
    input: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
    sink: &mut dyn Records,
) -> Result<(), BcPackError> {
    let n = shape.widths.len();
    assert!(
        n <= MAX_LANES && shape.per <= 2,
        "formats have at most 16 lanes of 2"
    );
    let mut lanes = [Lane::default(); MAX_LANES];
    for (lane, &width) in lanes.iter_mut().zip(shape.widths) {
        lane.width = width;
        lane.need = true;
    }
    let lanes = &mut lanes[..n];
    let positions = blocks
        .checked_mul(shape.per)
        .ok_or(BcPackError::Stream { block: 0 })?;
    // Each round that is not idle takes a byte, delivers a symbol or
    // completes a position.
    let busy = input
        .saturating_add(positions.saturating_mul(n + 1))
        .saturating_add(1);
    let max_rounds = busy.saturating_mul(IDLE_ROUNDS as usize + 1);
    let mut record = [0u8; 2 * MAX_LANES];
    let (mut pos, mut done, mut idle) = (0usize, 0u32, 0u32);
    if positions == 0 {
        return Ok(());
    }
    for _ in 0..max_rounds {
        let (taken, delivered) = round(t, lanes, &mut fetch, done, &mut record, shape.per, pos);
        done |= delivered;
        let mut moved = delivered != 0;
        if done == (1u32 << n) - 1 {
            pos += 1;
            done = 0;
            moved = true;
            if pos.is_multiple_of(shape.per) {
                sink.record(pos / shape.per - 1, &record[..n * shape.per])?;
            }
            if pos == positions {
                return Ok(());
            }
        }
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > IDLE_ROUNDS {
            break;
        }
    }
    Err(BcPackError::Stream {
        block: pos / shape.per,
    })
}

/// One schedule round over every lane. Returns the bytes taken and the
/// lanes (as bits) that delivered their symbol for position `pos`.
fn round(
    t: &Tables,
    lanes: &mut [Lane],
    fetch: &mut impl FnMut(usize) -> Option<u8>,
    done: u32,
    record: &mut [u8; 2 * MAX_LANES],
    per: usize,
    pos: usize,
) -> (usize, u32) {
    let (mut taken, mut delivered) = (0, 0u32);
    for (j, lane) in lanes.iter_mut().enumerate() {
        let bit = 1u32 << j;
        let before = taken;
        if !lane.stalled {
            lane.step(t);
        }
        let waiting = lane.out.is_some() && (done | delivered) & bit != 0;
        // Past the end nothing arrives; in a valid stream only finished
        // lanes ask there.
        if lane.need
            && !waiting
            && taken < ROUND_BYTES
            && let Some(b) = fetch(j)
        {
            lane.latch = Some(b);
            taken += 1;
        }
        lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
        if !lane.stalled
            && let Some(sym) = lane.out.take()
        {
            record[j * per + pos % per] = sym;
            delivered |= bit;
        }
    }
    (taken, delivered)
}
