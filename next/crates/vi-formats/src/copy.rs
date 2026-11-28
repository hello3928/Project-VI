//! Copies between a surface in console memory and linear rows: the CPU
//! reference that the GPU detiling pass is checked against.
//!
//! A copy covers one subresource (a mip of an array slice; for a 3D
//! surface, every depth slice of a mip) or the whole surface, and writes
//! into a buffer the caller owns. Nothing here allocates. A copy checks
//! every size before it writes anything, so a refused copy leaves both
//! buffers as they were.
//!
//! Inside a row, a tiled surface keeps runs of elements contiguous: as many
//! as the equation's low X bits follow the element's own bytes. The runs
//! repeat on every row, so a copy moves one run at a time.

use crate::layout::{AccessError, Layout, MipLayout};
use crate::{Dimension, SwizzleMode};

/// Where the rows of a subresource lie in a linear buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearPitch {
    /// Bytes from one row to the next.
    pub row: u64,
    /// Bytes from one depth slice to the next (3D only; unused when the
    /// subresource has one depth slice).
    pub depth: u64,
}

/// One subresource: a mip of an array slice. For a 3D surface the slice is
/// 0 and the copy covers every depth slice of the mip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Subresource {
    /// The mip.
    pub mip: u32,
    /// The array slice (0 for 3D).
    pub slice: u32,
}

/// One contiguous run: bytes at `tiled` in the surface and `linear` in the
/// rows, `len` long.
#[derive(Debug, Clone, Copy)]
struct Run {
    tiled: usize,
    linear: usize,
    len: usize,
}

impl Run {
    fn tiled_range(&self) -> Option<std::ops::Range<usize>> {
        Some(self.tiled..self.tiled.checked_add(self.len)?)
    }

    fn linear_range(&self) -> Option<std::ops::Range<usize>> {
        Some(self.linear..self.linear.checked_add(self.len)?)
    }
}

/// A subresource's rows, checked against both buffers.
#[derive(Debug, Clone, Copy)]
struct Plan<'a> {
    mip: &'a MipLayout,
    /// The first array slice (0 for 3D).
    first: u32,
    pitch: LinearPitch,
}

fn to_usize(v: u64) -> Result<usize, AccessError> {
    usize::try_from(v).map_err(|_| AccessError::Overflow)
}

fn mul(a: u64, b: u64) -> Result<u64, AccessError> {
    a.checked_mul(b).ok_or(AccessError::Overflow)
}

fn add(a: u64, b: u64) -> Result<u64, AccessError> {
    a.checked_add(b).ok_or(AccessError::Overflow)
}

impl Layout {
    /// The pitch of a subresource's rows packed without gaps.
    ///
    /// # Errors
    ///
    /// [`AccessError::NoMip`] past the last mip.
    pub fn tight_pitch(&self, mip: u32) -> Result<LinearPitch, AccessError> {
        let m = self.mip(mip)?;
        let row = u64::from(m.width) * u64::from(self.desc().element.bytes());
        Ok(LinearPitch {
            row,
            depth: row * u64::from(m.height),
        })
    }

    /// Bytes of a subresource's rows packed without gaps.
    ///
    /// # Errors
    ///
    /// [`AccessError::NoMip`] past the last mip.
    pub fn tight_size(&self, mip: u32) -> Result<u64, AccessError> {
        let m = self.mip(mip)?;
        Ok(self.tight_pitch(mip)?.depth * u64::from(m.depth))
    }

    /// Array slices a copy may name: the array size, or 1 for 3D.
    #[must_use]
    pub fn copy_slices(&self) -> u32 {
        if self.desc().dimension == Dimension::D3 {
            1
        } else {
            self.desc().depth_or_array
        }
    }

    /// Bytes of the whole surface as linear rows packed without gaps, in
    /// subresource order (array slice by array slice, each mip by mip).
    ///
    /// # Errors
    ///
    /// [`AccessError::Overflow`] if the size does not fit 64 bits.
    pub fn tight_surface_size(&self) -> Result<u64, AccessError> {
        let mut chain = 0u64;
        for mip in 0..self.desc().mips {
            chain = add(chain, self.tight_size(mip)?)?;
        }
        mul(chain, u64::from(self.copy_slices()))
    }

    /// Copies subresource `sub` out of `tiled` (the whole surface, at least
    /// [`Layout::size`] bytes) into linear rows at `pitch`.
    ///
    /// # Errors
    ///
    /// The [`AccessError`] of a subresource the surface does not have, a
    /// layout without an equation, or a buffer or pitch too small.
    pub fn detile_subresource(
        &self,
        tiled: &[u8],
        sub: Subresource,
        linear: &mut [u8],
        pitch: LinearPitch,
    ) -> Result<(), AccessError> {
        let plan = self.plan(sub, pitch, tiled.len(), linear.len())?;
        self.for_each_run(&plan, |run| {
            let from = run.tiled_range().and_then(|r| tiled.get(r));
            let to = run.linear_range().and_then(|r| linear.get_mut(r));
            match (from, to) {
                (Some(from), Some(to)) => {
                    to.copy_from_slice(from);
                    Ok(())
                }
                _ => Err(AccessError::Overflow),
            }
        })
    }

    /// The reverse of [`Layout::detile_subresource`]: linear rows into
    /// `tiled`.
    ///
    /// # Errors
    ///
    /// As [`Layout::detile_subresource`].
    pub fn tile_subresource(
        &self,
        tiled: &mut [u8],
        sub: Subresource,
        linear: &[u8],
        pitch: LinearPitch,
    ) -> Result<(), AccessError> {
        let plan = self.plan(sub, pitch, tiled.len(), linear.len())?;
        self.for_each_run(&plan, |run| {
            let from = run.linear_range().and_then(|r| linear.get(r));
            let to = run.tiled_range().and_then(|r| tiled.get_mut(r));
            match (from, to) {
                (Some(from), Some(to)) => {
                    to.copy_from_slice(from);
                    Ok(())
                }
                _ => Err(AccessError::Overflow),
            }
        })
    }

    /// Copies the whole surface out of `tiled` into `linear`, packed
    /// without gaps in subresource order ([`Layout::tight_surface_size`]).
    ///
    /// # Errors
    ///
    /// As [`Layout::detile_subresource`].
    pub fn detile_surface(&self, tiled: &[u8], linear: &mut [u8]) -> Result<(), AccessError> {
        self.check_surface(tiled.len(), linear.len())?;
        let mut at = 0usize;
        for slice in 0..self.copy_slices() {
            for mip in 0..self.desc().mips {
                let len = to_usize(self.tight_size(mip)?)?;
                let end = at.checked_add(len).ok_or(AccessError::Overflow)?;
                let rows = linear.get_mut(at..end).ok_or(AccessError::Overflow)?;
                let sub = Subresource { mip, slice };
                self.detile_subresource(tiled, sub, rows, self.tight_pitch(mip)?)?;
                at = end;
            }
        }
        Ok(())
    }

    /// The reverse of [`Layout::detile_surface`].
    ///
    /// # Errors
    ///
    /// As [`Layout::detile_subresource`].
    pub fn tile_surface(&self, tiled: &mut [u8], linear: &[u8]) -> Result<(), AccessError> {
        self.check_surface(tiled.len(), linear.len())?;
        let mut at = 0usize;
        for slice in 0..self.copy_slices() {
            for mip in 0..self.desc().mips {
                let len = to_usize(self.tight_size(mip)?)?;
                let end = at.checked_add(len).ok_or(AccessError::Overflow)?;
                let rows = linear.get(at..end).ok_or(AccessError::Overflow)?;
                let sub = Subresource { mip, slice };
                self.tile_subresource(tiled, sub, rows, self.tight_pitch(mip)?)?;
                at = end;
            }
        }
        Ok(())
    }

    /// Checks a whole-surface copy before its first write.
    fn check_surface(&self, tiled_len: usize, linear_len: usize) -> Result<(), AccessError> {
        if !self.is_addressable() {
            return Err(AccessError::Unaddressable(self.desc().mode));
        }
        let need = self.tight_surface_size()?;
        if (linear_len as u64) < need {
            return Err(AccessError::LinearTooSmall {
                need,
                have: linear_len,
            });
        }
        if (tiled_len as u64) < self.size() {
            return Err(AccessError::TiledTooSmall {
                need: self.size(),
                have: tiled_len,
            });
        }
        Ok(())
    }

    /// Checks a subresource copy: the subresource exists, the layout has
    /// an equation, rows and depth slices do not overlap, and both buffers
    /// hold what the copy touches.
    fn plan(
        &self,
        sub: Subresource,
        pitch: LinearPitch,
        tiled_len: usize,
        linear_len: usize,
    ) -> Result<Plan<'_>, AccessError> {
        let mip = self.mip(sub.mip)?;
        let slices = self.copy_slices();
        if sub.slice >= slices {
            return Err(AccessError::NoSlice {
                slice: sub.slice,
                slices,
            });
        }
        if !self.is_addressable() {
            return Err(AccessError::Unaddressable(self.desc().mode));
        }
        let row = u64::from(mip.width) * u64::from(self.desc().element.bytes());
        let need = |have: u64, need: u64| {
            if have < need {
                Err(AccessError::PitchTooSmall { need, have })
            } else {
                Ok(())
            }
        };
        need(pitch.row, row)?;
        let slice_bytes = add(mul(u64::from(mip.height - 1), pitch.row)?, row)?;
        if mip.depth > 1 {
            need(pitch.depth, slice_bytes)?;
        }
        let total = add(mul(u64::from(mip.depth - 1), pitch.depth)?, slice_bytes)?;
        if (linear_len as u64) < total {
            return Err(AccessError::LinearTooSmall {
                need: total,
                have: linear_len,
            });
        }
        if (tiled_len as u64) < self.size() {
            return Err(AccessError::TiledTooSmall {
                need: self.size(),
                have: tiled_len,
            });
        }
        let first = sub.slice;
        Ok(Plan { mip, first, pitch })
    }

    /// Calls `copy` for every contiguous run of a checked subresource.
    fn for_each_run(
        &self,
        plan: &Plan<'_>,
        mut copy: impl FnMut(Run) -> Result<(), AccessError>,
    ) -> Result<(), AccessError> {
        let m = plan.mip;
        let bpe = self.desc().element.bytes();
        let row_bytes = to_usize(u64::from(m.width) * u64::from(bpe))?;
        for z in 0..m.depth {
            let (slice, _) = self.split(plan.first + z);
            let base = add(mul(u64::from(slice), self.slice_size())?, m.offset)?;
            let linear_slice = mul(u64::from(z), plan.pitch.depth)?;
            for y in 0..m.height {
                let linear = to_usize(add(linear_slice, mul(u64::from(y), plan.pitch.row)?)?)?;
                let Some(eq) = self.equation() else {
                    debug_assert_eq!(self.desc().mode, SwizzleMode::Linear);
                    let row = u64::from(y) * u64::from(m.pitch) * u64::from(bpe);
                    let tiled = to_usize(add(base, row)?)?;
                    copy(Run {
                        tiled,
                        linear,
                        len: row_bytes,
                    })?;
                    continue;
                };
                let row = self.row_part(eq, m, y, plan.first + z);
                let run = 1u32 << eq.contiguous_log2(self.desc().element.log2());
                for x in (0..m.width).step_by(run as usize) {
                    let elements = run.min(m.width - x);
                    let at = self.combine(row, self.column_part(eq, m, x));
                    copy(Run {
                        tiled: to_usize(add(base, at)?)?,
                        linear: linear + x as usize * bpe as usize,
                        len: elements as usize * bpe as usize,
                    })?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
