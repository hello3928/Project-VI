//! The GPU detiling pass: a compute program ([`DETILE_HLSL`]) that reads
//! a surface in console memory and writes one subresource as linear rows,
//! the constants that tell it where ([`DetileConstants`]), and a CPU model
//! of the program ([`DetileConstants::run_model`]) that the tests check
//! against [`Layout::detile_subresource`], the CPU reference.
//!
//! **What a thread does.** The program runs one thread per destination
//! element when elements are 4 bytes or more, and one per destination
//! 32-bit word when they are smaller (a word then gathers 2 or 4
//! elements, and the bytes of a row's last word past its end are
//! written as zeros). A thread finds its element's address as
//! [`Layout::element_offset`] does: the storage slice, the block's row
//! and column, and inside the block each coordinate's bits deposited at
//! the address bits the swizzle equation names (packed 4 bits a bit, 16
//! at most per axis). Linear surfaces take the row pitch instead.
//!
//! **Limits.** Addressable layouts only (linear and the modes without
//! pipe and bank XOR, single-sampled); every offset fits 32 bits (a
//! surface under 4 GiB); destination offsets and row pitches are
//! multiples of 4. Anything else is refused before a constant is made.

use crate::copy::{LinearPitch, Subresource};
use crate::layout::{AccessError, Layout};
use crate::swizzle::AxisBits;
use crate::{Dimension, SwizzleMode};

/// The number of 32-bit root constants the program takes.
pub const DETILE_CONSTANTS: usize = 25;

/// Threads per group along X and Y ([`DETILE_HLSL`]'s `numthreads`).
pub const DETILE_GROUP: [u32; 2] = [8, 8];

/// The program, with its root signature: [`DETILE_CONSTANTS`] constants
/// at `b0`, the surface as a raw buffer at `t0` (a root SRV), the linear
/// rows as a raw buffer at `u0` (a root UAV). Entry point `main`, profile
/// `cs_6_0` or later.
pub const DETILE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=25, b0), SRV(t0), UAV(u0)"
cbuffer Detile : register(b0) {
    uint width; uint height; uint depth; uint element_log2;
    uint dst_offset; uint dst_row; uint dst_depth;
    uint src_base; uint slice_size; uint linear_pitch; uint flags;
    uint block_log2; uint bw_log2; uint bh_log2; uint bd_log2; uint blocks_per_row;
    uint tail_x; uint tail_y;
    uint x_lo; uint x_hi; uint y_lo; uint y_hi; uint z_lo; uint z_hi; uint lens;
};
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);

uint deposit(uint c, uint lo, uint hi, uint len) {
    uint o = 0;
    for (uint i = 0; i < len; ++i) {
        uint bit = i < 8 ? (lo >> (i * 4)) & 15 : (hi >> ((i - 8) * 4)) & 15;
        o |= ((c >> i) & 1) << bit;
    }
    return o;
}

uint source(uint x, uint y, uint z) {
    uint base = src_base + (z >> bd_log2) * slice_size;
    if (flags & 1) {
        return base + ((y * linear_pitch + x) << element_log2);
    }
    uint inner = z & ((1u << bd_log2) - 1);
    uint yy = y + tail_y;
    uint xx = x + tail_x;
    uint row = (((yy >> bh_log2) * blocks_per_row) << block_log2)
        + (deposit(yy & ((1u << bh_log2) - 1), y_lo, y_hi, (lens >> 8) & 255)
            | deposit(inner, z_lo, z_hi, (lens >> 16) & 255));
    uint column = ((xx >> bw_log2) << block_log2)
        + deposit(xx & ((1u << bw_log2) - 1), x_lo, x_hi, lens & 255);
    return base + row + column;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.y >= height || id.z >= depth) {
        return;
    }
    uint row = dst_offset + id.z * dst_depth + id.y * dst_row;
    if (element_log2 >= 2) {
        if (id.x >= width) {
            return;
        }
        uint from = source(id.x, id.y, id.z);
        uint to = row + (id.x << element_log2);
        uint words = 1u << (element_log2 - 2);
        for (uint w = 0; w < words; ++w) {
            dst.Store(to + w * 4, src.Load(from + w * 4));
        }
        return;
    }
    uint per = 4u >> element_log2;
    if (id.x * per >= width) {
        return;
    }
    uint bits = 8u << element_log2;
    uint mask = (1u << bits) - 1;
    uint word = 0;
    for (uint j = 0; j < per; ++j) {
        uint x = id.x * per + j;
        if (x < width) {
            uint at = source(x, id.y, id.z);
            word |= ((src.Load(at & ~3u) >> ((at & 3) * 8)) & mask) << (j * bits);
        }
    }
    dst.Store(row + id.x * 4, word);
}
"#;

/// What the program reads for one subresource, in its constant order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DetileConstants {
    width: u32,
    height: u32,
    depth: u32,
    element_log2: u32,
    dst_offset: u32,
    dst_row: u32,
    dst_depth: u32,
    src_base: u32,
    slice_size: u32,
    linear_pitch: u32,
    flags: u32,
    block_log2: u32,
    bw_log2: u32,
    bh_log2: u32,
    bd_log2: u32,
    blocks_per_row: u32,
    tail_x: u32,
    tail_y: u32,
    axes: [[u32; 2]; 3],
    lens: u32,
}

/// Flag: the surface is linear.
const LINEAR: u32 = 1;

fn small(v: u64) -> Result<u32, AccessError> {
    u32::try_from(v).map_err(|_| AccessError::Overflow)
}

fn log2_of(v: u32) -> Result<u32, AccessError> {
    if v.is_power_of_two() {
        Ok(v.trailing_zeros())
    } else {
        Err(AccessError::Overflow)
    }
}

/// An axis's address bits, 4 bits each, and how many.
fn packed(axis: &AxisBits) -> ([u32; 2], u32) {
    let mut words = [0u32; 2];
    for (i, &bit) in axis.bits().iter().enumerate() {
        words[i / 8] |= u32::from(bit & 15) << ((i % 8) * 4);
    }
    (words, u32::try_from(axis.bits().len()).unwrap_or(0))
}

impl Layout {
    /// The constants that detile subresource `sub` into linear rows at
    /// byte `dst_offset` of the destination, `pitch` apart.
    ///
    /// # Errors
    ///
    /// The [`AccessError`] of a subresource the surface does not have, a
    /// layout without an equation, a pitch too small for a row, or an
    /// offset, size or pitch the program cannot take (past 32 bits, or not
    /// a multiple of 4).
    pub fn detile_constants(
        &self,
        sub: Subresource,
        dst_offset: u64,
        pitch: LinearPitch,
    ) -> Result<DetileConstants, AccessError> {
        if !self.is_addressable() {
            return Err(AccessError::Unaddressable(self.desc().mode));
        }
        let m = *self.mip(sub.mip)?;
        if sub.slice >= self.copy_slices() {
            return Err(AccessError::NoSlice {
                slice: sub.slice,
                slices: self.copy_slices(),
            });
        }
        let element_log2 = self.desc().element.log2();
        let row = u64::from(m.width) << element_log2;
        let row_words = row.next_multiple_of(4);
        if pitch.row < row_words || (m.depth > 1 && pitch.depth < pitch.row * u64::from(m.height)) {
            return Err(AccessError::PitchTooSmall {
                need: row_words,
                have: pitch.row,
            });
        }
        let last = dst_offset + u64::from(m.depth - 1) * pitch.depth;
        let last = last + u64::from(m.height - 1) * pitch.row + row_words;
        let words = |v: u64| v.is_multiple_of(4);
        if !(words(dst_offset) && words(pitch.row) && words(pitch.depth)) {
            return Err(AccessError::Overflow);
        }
        small(self.size())?;
        small(last)?;
        let (slice, _) = self.split(sub.slice);
        let mut c = DetileConstants {
            width: m.width,
            height: m.height,
            depth: m.depth,
            element_log2,
            dst_offset: small(dst_offset)?,
            dst_row: small(pitch.row)?,
            dst_depth: small(pitch.depth)?,
            src_base: small(u64::from(slice) * self.slice_size() + m.offset)?,
            slice_size: small(self.slice_size())?,
            ..DetileConstants::default()
        };
        if self.desc().mode == SwizzleMode::Linear {
            c.flags = LINEAR;
            c.linear_pitch = m.pitch;
            return Ok(c);
        }
        self.tiled_constants(c, &m)
    }

    /// `c` with the block and equation of this tiled layout, and mip `m`'s
    /// place in it.
    fn tiled_constants(
        &self,
        mut c: DetileConstants,
        m: &crate::MipLayout,
    ) -> Result<DetileConstants, AccessError> {
        let eq = self
            .equation()
            .ok_or(AccessError::Unaddressable(self.desc().mode))?;
        let [bw, bh, bd] = self.block();
        c.block_log2 = log2_of(small(self.alignment())?)?;
        c.bw_log2 = log2_of(bw)?;
        c.bh_log2 = log2_of(bh)?;
        c.bd_log2 = if self.is_thick() { log2_of(bd)? } else { 0 };
        c.blocks_per_row = m.pitch / bw;
        if let Some(tail) = m.tail {
            c.tail_x = tail.x;
            c.tail_y = tail.y;
        }
        let mut lens = 0;
        for (i, axis) in eq.axes.iter().enumerate() {
            let (words, len) = packed(axis);
            c.axes[i] = words;
            lens |= len << (8 * i);
        }
        c.lens = lens;
        if self.desc().dimension != Dimension::D3 {
            c.bd_log2 = 0;
        }
        Ok(c)
    }
}

impl DetileConstants {
    /// The constants as the program's root constants.
    #[must_use]
    pub fn words(&self) -> [u32; DETILE_CONSTANTS] {
        let a = &self.axes;
        [
            self.width,
            self.height,
            self.depth,
            self.element_log2,
            self.dst_offset,
            self.dst_row,
            self.dst_depth,
            self.src_base,
            self.slice_size,
            self.linear_pitch,
            self.flags,
            self.block_log2,
            self.bw_log2,
            self.bh_log2,
            self.bd_log2,
            self.blocks_per_row,
            self.tail_x,
            self.tail_y,
            a[0][0],
            a[0][1],
            a[1][0],
            a[1][1],
            a[2][0],
            a[2][1],
            self.lens,
        ]
    }

    /// Threads the program runs along X, Y and Z.
    #[must_use]
    pub fn threads(&self) -> [u32; 3] {
        let x = if self.element_log2 >= 2 {
            self.width
        } else {
            self.width.div_ceil(4 >> self.element_log2)
        };
        [x, self.height, self.depth]
    }

    /// Thread groups to dispatch along X, Y and Z.
    #[must_use]
    pub fn groups(&self) -> [u32; 3] {
        let [x, y, z] = self.threads();
        [x.div_ceil(DETILE_GROUP[0]), y.div_ceil(DETILE_GROUP[1]), z]
    }

    /// The byte offset of element (`x`, `y`, `z`) in the surface, as the
    /// program's `source` computes it.
    #[must_use]
    pub fn source(&self, x: u32, y: u32, z: u32) -> u32 {
        let deposit = |c: u32, axis: usize| {
            let [lo, hi] = self.axes[axis];
            let len = (self.lens >> (8 * axis)) & 255;
            let mut o = 0;
            for i in 0..len.min(16) {
                let bit = if i < 8 {
                    lo >> (i * 4)
                } else {
                    hi >> ((i - 8) * 4)
                } & 15;
                o |= ((c >> i) & 1) << bit;
            }
            o
        };
        let base = self.src_base + (z >> self.bd_log2) * self.slice_size;
        if self.flags & LINEAR != 0 {
            return base + ((y * self.linear_pitch + x) << self.element_log2);
        }
        let inner = z & ((1 << self.bd_log2) - 1);
        let (xx, yy) = (x + self.tail_x, y + self.tail_y);
        let row = (((yy >> self.bh_log2) * self.blocks_per_row) << self.block_log2)
            + (deposit(yy & ((1 << self.bh_log2) - 1), 1) | deposit(inner, 2));
        let column =
            ((xx >> self.bw_log2) << self.block_log2) + deposit(xx & ((1 << self.bw_log2) - 1), 0);
        base + row + column
    }

    /// Runs the program on the CPU: every thread of a dispatch, reading
    /// `tiled` and writing `linear` as the GPU does. For tests and for
    /// checking a GPU's output.
    ///
    /// # Errors
    ///
    /// [`AccessError::TiledTooSmall`] or [`AccessError::LinearTooSmall`]
    /// when a thread would read or write past a buffer.
    pub fn run_model(&self, tiled: &[u8], linear: &mut [u8]) -> Result<(), AccessError> {
        let [tx, ty, tz] = self.threads();
        for z in 0..tz {
            for y in 0..ty {
                let row = self.dst_offset + z * self.dst_depth + y * self.dst_row;
                for x in 0..tx {
                    self.model_thread(x, y, z, row, tiled, linear)?;
                }
            }
        }
        Ok(())
    }

    /// One thread of [`DetileConstants::run_model`].
    fn model_thread(
        &self,
        x: u32,
        y: u32,
        z: u32,
        row: u32,
        tiled: &[u8],
        linear: &mut [u8],
    ) -> Result<(), AccessError> {
        let load = |at: u32| -> Result<u32, AccessError> {
            let at = at as usize;
            let bytes = tiled.get(at..at + 4).ok_or(AccessError::TiledTooSmall {
                need: at as u64 + 4,
                have: tiled.len(),
            })?;
            Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        };
        let mut store = |at: u32, word: u32| -> Result<(), AccessError> {
            let at = at as usize;
            let have = linear.len();
            let out = linear
                .get_mut(at..at + 4)
                .ok_or(AccessError::LinearTooSmall {
                    need: at as u64 + 4,
                    have,
                })?;
            out.copy_from_slice(&word.to_le_bytes());
            Ok(())
        };
        if self.element_log2 >= 2 {
            let (from, to) = (self.source(x, y, z), row + (x << self.element_log2));
            for w in 0..1 << (self.element_log2 - 2) {
                store(to + w * 4, load(from + w * 4)?)?;
            }
            return Ok(());
        }
        let per = 4 >> self.element_log2;
        let bits = 8 << self.element_log2;
        let mask = (1u32 << bits) - 1;
        let mut word = 0;
        for j in 0..per {
            let xx = x * per + j;
            if xx < self.width {
                let at = self.source(xx, y, z);
                word |= ((load(at & !3)? >> ((at & 3) * 8)) & mask) << (j * bits);
            }
        }
        store(row + x * 4, word)
    }
}

#[cfg(test)]
#[path = "detile_tests.rs"]
mod tests;
