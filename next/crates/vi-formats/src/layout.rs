//! Surface layouts of the console GPU (RDNA 2, GFX10.3): how large a
//! surface is, where each mip and slice starts, and the byte address of
//! every element.
//!
//! The mips of one array slice (or of one depth slab of a thick 3D surface)
//! are stored together, smallest first: the mip tail (the small mips that
//! share one block) at offset 0, mip 0 last. Linear surfaces have no tail.
//!
//! The rules follow AMD's addrlib in Mesa (`src/amd/addrlib`,
//! `gfx10addrlib.cpp` and `addrlib2.cpp`: `ComputeThinBlockDimension`,
//! `ComputeThickBlockDimension`, `GetMipTailDim`, `GetMaxNumMipsInTail`,
//! `HwlComputeSurfaceInfoLinear`, `ComputeSurfaceInfoMacroTiled`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`). addrlib is Copyright (C)
//! 2007-2026 Advanced Micro Devices, Inc., MIT licence.
//!
//! Addresses in the pipe and bank XOR modes follow the console GPU's
//! configuration ([`AddrConfig`]: Series X unless a caller names another)
//! and the surface's own pipe and bank XOR ([`Layout::with_pipe_bank_xor`],
//! 0 unless a caller gives one).
//!
//! Not here: compression metadata planes (HTILE, CMASK, FMASK, DCC),
//! separate stencil planes, and addresses of multisampled surfaces and of
//! `4KB_R_X` (see [`crate::swizzle`]).

use crate::desc::MAX_MIPS;
use crate::swizzle::{AddrConfig, Equation, MicroOrder, PIPE_INTERLEAVE_LOG2, equation};
use crate::{DescError, Dimension, SurfaceDesc, SwizzleMode};

/// Where a mip in the mip tail sits inside the tail block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MipTail {
    /// Byte offset of the mip inside the tail block.
    pub offset: u32,
    /// The element column the mip starts at, in the tail block's equation.
    pub x: u32,
    /// The element row the mip starts at.
    pub y: u32,
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MipLayout {
    /// Width in elements.
    pub width: u32,
    /// Height in elements.
    pub height: u32,
    /// Depth in elements: the mip's depth for 3D surfaces, else 1.
    pub depth: u32,
    /// Padded width in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    /// Padded height in elements.
    pub rows: u32,
    /// Padded depth in elements (1 for 1D and 2D).
    pub depth_pitch: u32,
    /// Byte offset of the mip's first block inside the slice; 0 in the tail.
    pub offset: u64,
    /// For a mip in the mip tail, where it sits in the tail block.
    pub tail: Option<MipTail>,
}

/// A surface's layout in console memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    desc: SurfaceDesc,
    block: [u32; 3],
    thick: bool,
    slices: u32,
    slice_size: u64,
    size: u64,
    alignment: u64,
    first_tail_mip: u32,
    mips: [MipLayout; MAX_MIPS as usize],
    equation: Option<Equation>,
    config: AddrConfig,
    /// The surface's pipe and bank XOR, as the bits inside a block it
    /// toggles in every address (0 outside the XOR modes).
    pipe_bank_xor: u32,
}

/// 256-byte micro tile extents in elements by log2 element size: thin 2D,
/// then thick 3D.
const MICRO_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const MICRO_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
/// 1 KiB thick block extents by log2 element size.
const THICK_1K: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn mip_elements(texels: u32, mip: u32, side: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(side)
}

/// Elements along one side of mip `mip` for placement: addrlib halves mip
/// 0's elements rounding up, which can be one more than [`mip_elements`].
fn padded_elements(texels: u32, mip: u32, side: u32) -> u32 {
    texels.div_ceil(side).div_ceil(1 << mip)
}

fn mul(a: u64, b: u64) -> Result<u64, DescError> {
    a.checked_mul(b).ok_or(DescError::Overflow)
}

fn add(a: u64, b: u64) -> Result<u64, DescError> {
    a.checked_add(b).ok_or(DescError::Overflow)
}

/// The mip tail's rules for one surface.
#[derive(Debug, Clone, Copy)]
struct TailRule {
    /// Pitch and rows of the largest mip the tail holds.
    largest: [u32; 2],
    /// A mip enters the tail when its padded extent fits this.
    fit: [u32; 2],
    /// The most mips the tail holds.
    max_mips: u32,
}

impl Layout {
    /// The layout of `desc` on Xbox Series X ([`AddrConfig::SERIES_X`]).
    ///
    /// # Errors
    ///
    /// The [`DescError`] of a description that makes no surface.
    pub fn new(desc: &SurfaceDesc) -> Result<Layout, DescError> {
        Layout::for_config(desc, AddrConfig::SERIES_X)
    }

    /// The layout of `desc` on a GPU of configuration `config` (only the
    /// XOR modes' addresses depend on it).
    ///
    /// # Errors
    ///
    /// The [`DescError`] of a description that makes no surface.
    pub fn for_config(desc: &SurfaceDesc, config: AddrConfig) -> Result<Layout, DescError> {
        desc.validate()?;
        if desc.mode == SwizzleMode::Linear {
            Layout::linear(desc, config)
        } else {
            Layout::tiled(desc, config)
        }
    }

    /// The layout with the surface's pipe and bank XOR `value` (addrlib's
    /// `pipeBankXor`: the pipe bits, then the bank bits above two column
    /// bits), as the low bits of an image view's base address field (the
    /// address over 256) carry it on a block-aligned surface. It toggles
    /// the bits inside every block from bit 8 up, masked as the
    /// block size allows; a mode without XOR ignores it. The console's
    /// runtime is not known to give a placed texture one; [`Layout::new`]
    /// takes 0.
    #[must_use]
    pub fn with_pipe_bank_xor(mut self, value: u32) -> Layout {
        let block_log2 = self.desc.mode.block_log2();
        self.pipe_bank_xor = if self.desc.mode.is_xor() {
            let kept = value & self.config.pipe_bank_mask(block_log2);
            (kept << PIPE_INTERLEAVE_LOG2) & ((1 << block_log2) - 1)
        } else {
            0
        };
        self
    }

    fn empty(
        desc: SurfaceDesc,
        block: [u32; 3],
        thick: bool,
        alignment: u64,
        config: AddrConfig,
    ) -> Layout {
        Layout {
            desc,
            block,
            thick,
            slices: 0,
            slice_size: 0,
            size: 0,
            alignment,
            first_tail_mip: desc.mips,
            mips: [MipLayout::default(); MAX_MIPS as usize],
            equation: None,
            config,
            pipe_bank_xor: 0,
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips
    /// packed smallest first; each depth slice of a 3D surface holds the
    /// whole chain.
    fn linear(d: &SurfaceDesc, config: AddrConfig) -> Result<Layout, DescError> {
        let bpe = u64::from(d.element.bytes());
        let align = 256 / d.element.bytes();
        let side = d.texels.side();
        let volume = d.dimension == Dimension::D3;
        let mut layout = Layout::empty(*d, [align, 1, 1], false, 256, config);
        let mut offset = 0u64;
        for i in (0..d.mips).rev() {
            let rows = padded_elements(d.height, i, side);
            let pitch = padded_elements(d.width, i, side).next_multiple_of(align);
            layout.mips[i as usize] = MipLayout {
                width: mip_elements(d.width, i, side),
                height: mip_elements(d.height, i, side),
                depth: if volume {
                    mip_elements(d.depth_or_array, i, 1)
                } else {
                    1
                },
                pitch,
                rows,
                depth_pitch: if volume { d.depth_or_array } else { 1 },
                offset,
                tail: None,
            };
            offset = add(offset, mul(u64::from(pitch) * u64::from(rows), bpe)?)?;
        }
        layout.slices = d.depth_or_array;
        layout.slice_size = offset;
        layout.size = mul(offset, u64::from(d.depth_or_array))?;
        Ok(layout)
    }

    fn tiled(d: &SurfaceDesc, config: AddrConfig) -> Result<Layout, DescError> {
        let block_log2 = d.mode.block_log2();
        let thick = d.dimension == Dimension::D3
            && matches!(
                d.mode.micro_order(),
                MicroOrder::Standard | MicroOrder::Display
            );
        let block = block_extent(d, block_log2, thick);
        let mut layout = Layout::empty(*d, block, thick, 1 << block_log2, config);
        let per_slab_slice = if d.mips == 1 {
            layout.place_single()?
        } else {
            layout.place_chain()?
        };
        let slab = if thick { block[2] } else { 1 };
        layout.slice_size = mul(per_slab_slice, u64::from(slab))?;
        layout.slices = d.depth_or_array.div_ceil(block[2]);
        layout.size = mul(layout.slice_size, u64::from(layout.slices))?;
        if d.samples.count() == 1 {
            layout.equation = equation(d.mode, d.element.log2(), thick, config);
        }
        if d.mode.is_xor() && layout.equation.is_some() {
            // The configuration and the surface's pipe and bank XOR are not
            // known for certain (`swizzle/xor.rs`); say which are assumed.
            tracing::debug!(
                mode = ?d.mode,
                config = config.name(),
                "an XOR-mode layout assumes this GPU configuration, and no pipe and bank XOR unless given one"
            );
        }
        Ok(layout)
    }

    /// One mip, no tail. Returns the bytes of one slice (per depth slice of
    /// a slab when thick).
    fn place_single(&mut self) -> Result<u64, DescError> {
        let d = self.desc;
        let side = d.texels.side();
        let [bw, bh, bd] = self.block;
        let width = mip_elements(d.width, 0, side);
        let height = mip_elements(d.height, 0, side);
        let volume = d.dimension == Dimension::D3;
        let mip = MipLayout {
            width,
            height,
            depth: if volume { d.depth_or_array } else { 1 },
            pitch: width.next_multiple_of(bw),
            rows: height.next_multiple_of(bh),
            depth_pitch: if volume {
                d.depth_or_array.next_multiple_of(bd)
            } else {
                1
            },
            offset: 0,
            tail: None,
        };
        self.mips[0] = mip;
        let texels = u64::from(mip.pitch) * u64::from(mip.rows);
        mul(
            mul(texels, u64::from(d.element.bytes()))?,
            u64::from(d.samples.count()),
        )
    }

    /// A mip chain: the mips outside the tail, each in whole blocks, and
    /// the tail. Returns the bytes of one slice (per depth slice of a slab
    /// when thick).
    fn place_chain(&mut self) -> Result<u64, DescError> {
        let rule = self.tail_rule();
        let (first_tail, mut slice, sizes) = self.place_body(&rule)?;
        let block_bytes = self.alignment;
        let mut offset = 0;
        if first_tail < self.desc.mips {
            slice = add(slice, block_bytes / u64::from(self.block[2]))?;
            offset = block_bytes;
        }
        for i in (0..first_tail as usize).rev() {
            self.mips[i].offset = offset;
            offset = add(offset, sizes[i])?;
        }
        self.first_tail_mip = first_tail;
        self.place_tail(&rule, first_tail);
        Ok(slice)
    }

    /// `GetMipTailDim` and `GetMaxNumMipsInTail`, with addrlib's
    /// `dsMipmapHtileFix` (8- and 16-bit depth enter the tail as 32-bit).
    fn tail_rule(&self) -> TailRule {
        let block_log2 = self.desc.mode.block_log2();
        let mut largest = self.block;
        if self.thick {
            match block_log2 % 3 {
                0 => largest[1] >>= 1,
                1 => largest[0] >>= 1,
                _ => largest[2] >>= 1,
            }
        } else {
            largest[0] >>= 1;
        }
        let effective = if self.thick {
            block_log2 - (block_log2 - 8) / 3
        } else {
            block_log2
        };
        // 256-byte blocks have no tail (`ComputeSurfaceInfoMicroTiled`).
        let max_mips = match effective {
            8 => 0,
            9..=11 => 1 + (1 << (effective - 9)),
            _ => effective - 4,
        };
        let mut fit = [largest[0], largest[1]];
        let e = self.desc.element.log2() as usize;
        if self.desc.mode.micro_order() == MicroOrder::Depth && e <= 1 {
            fit[0] /= MICRO_2D[e][0] / MICRO_2D[2][0];
            fit[1] /= MICRO_2D[e][1] / MICRO_2D[2][1];
        }
        TailRule {
            largest: [largest[0], largest[1]],
            fit,
            max_mips,
        }
    }

    /// Places the mips before the tail. Returns the first tail mip (the mip
    /// count without a tail), the bytes they take of one slice, and each
    /// one's bytes in a slab.
    fn place_body(&mut self, rule: &TailRule) -> Result<(u32, u64, [u64; 16]), DescError> {
        let d = self.desc;
        let side = d.texels.side();
        let [bw, bh, bd] = self.block;
        let bpe = u64::from(d.element.bytes());
        let volume = d.dimension == Dimension::D3;
        let mut sizes = [0u64; MAX_MIPS as usize];
        let mut slice = 0u64;
        for i in 0..d.mips {
            let w = padded_elements(d.width, i, side);
            let h = padded_elements(d.height, i, side);
            if w <= rule.fit[0] && h <= rule.fit[1] && d.mips - i <= rule.max_mips {
                return Ok((i, slice, sizes));
            }
            let (pitch, rows) = (w.next_multiple_of(bw), h.next_multiple_of(bh));
            let depth = if self.thick {
                padded_elements(d.depth_or_array, i, 1)
            } else {
                1
            };
            let one = mul(u64::from(pitch) * u64::from(rows), bpe)?;
            slice = add(slice, one)?;
            sizes[i as usize] = mul(one, u64::from(bd))?;
            self.mips[i as usize] = MipLayout {
                width: mip_elements(d.width, i, side),
                height: mip_elements(d.height, i, side),
                depth: if volume {
                    mip_elements(d.depth_or_array, i, 1)
                } else {
                    1
                },
                pitch,
                rows,
                depth_pitch: if volume {
                    depth.next_multiple_of(bd)
                } else {
                    1
                },
                offset: 0,
                tail: None,
            };
        }
        Ok((d.mips, slice, sizes))
    }

    /// Places mips `first..` in the tail block: mip `first` largest, each
    /// next one half its pitch and rows, down to a micro tile.
    fn place_tail(&mut self, rule: &TailRule, first: u32) {
        let d = self.desc;
        let side = d.texels.side();
        let e = d.element.log2() as usize;
        let micro = if self.thick {
            [MICRO_3D[e][0], MICRO_3D[e][1]]
        } else {
            MICRO_2D[e]
        };
        let volume = d.dimension == Dimension::D3;
        let [mut pitch, mut rows] = rule.largest;
        for i in first..d.mips {
            debug_assert!(i - first < rule.max_mips, "the tail holds at most max_mips");
            let m = rule.max_mips - 1 - (i - first);
            let offset = if m > 6 { 16 << m } else { m << 8 };
            let depth_pitch = if self.thick {
                padded_elements(d.depth_or_array, i, 1).next_multiple_of(MICRO_3D[e][2])
            } else {
                1
            };
            self.mips[i as usize] = MipLayout {
                width: mip_elements(d.width, i, side),
                height: mip_elements(d.height, i, side),
                depth: if volume {
                    mip_elements(d.depth_or_array, i, 1)
                } else {
                    1
                },
                pitch,
                rows,
                depth_pitch,
                offset: 0,
                tail: Some(MipTail {
                    offset,
                    x: gather_odd_even(offset, 9) * micro[0],
                    y: gather_odd_even(offset, 8) * micro[1],
                }),
            };
            pitch = (pitch >> 1).max(micro[0]);
            rows = (rows >> 1).max(micro[1]);
        }
    }
}

/// Every other bit of `offset` from bit `from` up, six of them, packed.
fn gather_odd_even(offset: u32, from: u32) -> u32 {
    let mut v = 0;
    for b in 0..6 {
        v |= ((offset >> (from + 2 * b)) & 1) << b;
    }
    v
}

/// `ComputeThinBlockDimension` and `ComputeThickBlockDimension`: a block's
/// extent in elements.
fn block_extent(d: &SurfaceDesc, block_log2: u32, thick: bool) -> [u32; 3] {
    let e = d.element.log2();
    if thick {
        let amp = (block_log2 - 10) / 3;
        let rest = (block_log2 - 10) % 3;
        let b = THICK_1K[e as usize];
        [
            b[0] << amp,
            b[1] << (amp + rest / 2),
            b[2] << (amp + u32::from(rest != 0)),
        ]
    } else {
        let samples_log2 = d.samples.log2();
        let elements_log2 = block_log2 - e - samples_log2;
        let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
        let w = u32::midpoint(elements_log2, u32::from(wide));
        [1 << w, 1 << (elements_log2 - w), 1]
    }
}

/// Why an element cannot be addressed or a copy cannot run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AccessError {
    /// The surface has no such mip.
    #[error("mip {mip} of a surface of {mips}")]
    NoMip {
        /// The mip asked for.
        mip: u32,
        /// The surface's mip count.
        mips: u32,
    },
    /// The coordinates lie outside the mip.
    #[error("element ({x}, {y}, {z}) is outside mip {mip}")]
    Outside {
        /// The mip.
        mip: u32,
        /// Column in elements.
        x: u32,
        /// Row in elements.
        y: u32,
        /// Array slice or depth slice.
        z: u32,
    },
    /// The surface has no such array slice, or a 3D copy names a slice
    /// other than 0.
    #[error("slice {slice} of a surface of {slices}")]
    NoSlice {
        /// The slice asked for.
        slice: u32,
        /// The slices a copy may name.
        slices: u32,
    },
    /// The layout has no address equation here: a multisampled surface,
    /// or `4KB_R_X` (no GFX10 pattern is known for it).
    #[error("{0:?} surfaces are not addressed here")]
    Unaddressable(SwizzleMode),
    /// The tiled buffer is smaller than the surface.
    #[error("the tiled buffer holds {have} bytes, the surface {need}")]
    TiledTooSmall {
        /// The surface's size.
        need: u64,
        /// The buffer's length.
        have: usize,
    },
    /// The linear buffer is smaller than the rows need.
    #[error("the linear buffer holds {have} bytes, the copy needs {need}")]
    LinearTooSmall {
        /// What the copy needs.
        need: u64,
        /// The buffer's length.
        have: usize,
    },
    /// Rows or depth slices of the linear buffer would overlap.
    #[error("a linear pitch of {have} bytes is below the {need} a row or slice takes")]
    PitchTooSmall {
        /// The bytes of one row or depth slice.
        need: u64,
        /// The pitch given.
        have: u64,
    },
    /// A size or offset does not fit the address space.
    #[error("a copy's size overflows")]
    Overflow,
}

impl Layout {
    /// The description the layout was computed from.
    #[must_use]
    pub fn desc(&self) -> &SurfaceDesc {
        &self.desc
    }

    /// Block extent in elements (linear: the pitch alignment, 1, 1).
    #[must_use]
    pub fn block(&self) -> [u32; 3] {
        self.block
    }

    /// Whether a block spans `block()[2]` depth slices (the 3D `_S` and
    /// `_D` modes).
    #[must_use]
    pub fn is_thick(&self) -> bool {
        self.thick
    }

    /// Slices of storage: array slices, depth slabs of `block()[2]` depth
    /// slices (thick), or depth slices (thin and linear 3D).
    #[must_use]
    pub fn slices(&self) -> u32 {
        self.slices
    }

    /// Bytes of one slice of storage: its whole mip chain.
    #[must_use]
    pub fn slice_size(&self) -> u64 {
        self.slice_size
    }

    /// Bytes of the whole surface, as the console allocates it.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The surface's alignment in bytes: one block (linear: 256).
    #[must_use]
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// The first mip in the mip tail; the mip count without a tail.
    #[must_use]
    pub fn first_tail_mip(&self) -> u32 {
        self.first_tail_mip
    }

    /// Every mip, largest first.
    #[must_use]
    pub fn mips(&self) -> &[MipLayout] {
        &self.mips[..self.desc.mips as usize]
    }

    /// Mip `mip`.
    ///
    /// # Errors
    ///
    /// [`AccessError::NoMip`] past the last mip.
    pub fn mip(&self, mip: u32) -> Result<&MipLayout, AccessError> {
        self.mips().get(mip as usize).ok_or(AccessError::NoMip {
            mip,
            mips: self.desc.mips,
        })
    }

    /// The address equation of a block; `None` for linear, multisampled
    /// and `4KB_R_X` layouts.
    #[must_use]
    pub fn equation(&self) -> Option<&Equation> {
        self.equation.as_ref()
    }

    /// The GPU configuration the XOR modes' addresses follow.
    #[must_use]
    pub fn config(&self) -> AddrConfig {
        self.config
    }

    /// The bits inside a block the surface's pipe and bank XOR toggles in
    /// every address ([`Layout::with_pipe_bank_xor`]).
    #[must_use]
    pub fn pipe_bank_xor(&self) -> u32 {
        self.pipe_bank_xor
    }

    /// Whether [`Layout::element_offset`] and the copies work: linear, and
    /// every single-sampled tiled mode but `4KB_R_X`.
    #[must_use]
    pub fn is_addressable(&self) -> bool {
        self.desc.mode == SwizzleMode::Linear || self.equation.is_some()
    }

    /// Array slices or depth slices an element address may name in `mip`.
    pub(crate) fn depth_of(&self, mip: &MipLayout) -> u32 {
        if self.desc.dimension == Dimension::D3 {
            mip.depth
        } else {
            self.desc.depth_or_array
        }
    }

    /// The storage slice and the depth inside its block for array slice or
    /// depth slice `z`.
    pub(crate) fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z / self.block[2], z % self.block[2])
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`.
    ///
    /// # Errors
    ///
    /// [`AccessError::NoMip`] or [`AccessError::Outside`] for coordinates
    /// outside the surface, [`AccessError::Unaddressable`] for layouts
    /// without an equation.
    pub fn element_offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, AccessError> {
        let m = self.mip(mip)?;
        if x >= m.width || y >= m.height || z >= self.depth_of(m) {
            return Err(AccessError::Outside { mip, x, y, z });
        }
        let (slice, _) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if self.desc.mode == SwizzleMode::Linear {
            let element = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + element * u64::from(self.desc.element.bytes()));
        }
        let eq = self
            .equation
            .as_ref()
            .ok_or(AccessError::Unaddressable(self.desc.mode))?;
        let row = self.row_part(eq, m, y, z);
        Ok(base + self.combine(row, self.column_part(eq, m, x)))
    }

    /// The part of a tiled address that depends on the row and on `z`
    /// (the array slice, or the depth slice of a volume): the offset of the
    /// row's first block, OR the bits inside the block that `y` and `z`
    /// toggle. In the tail, the mip's start position in the tail block
    /// gives its offset.
    pub(crate) fn row_part(&self, eq: &Equation, m: &MipLayout, y: u32, z: u32) -> u64 {
        let (bw, bh) = (self.block[0], self.block[1]);
        let y = y + m.tail.map_or(0, |t| t.y);
        let blocks = u64::from(y / bh) * u64::from(m.pitch / bw);
        let inside = eq.axes[1].deposit(y) ^ eq.axes[2].deposit(z);
        blocks * self.alignment + u64::from(inside)
    }

    /// The part of a tiled address that depends on the column, as
    /// [`Layout::row_part`].
    pub(crate) fn column_part(&self, eq: &Equation, m: &MipLayout, x: u32) -> u64 {
        let bw = self.block[0];
        let x = x + m.tail.map_or(0, |t| t.x);
        u64::from(x / bw) * self.alignment + u64::from(eq.axes[0].deposit(x))
    }

    /// A tiled address inside a slice from its row and column parts: the
    /// block offsets add, the bits inside the block XOR, with the
    /// surface's pipe and bank XOR.
    pub(crate) fn combine(&self, row: u64, column: u64) -> u64 {
        let inside = self.alignment - 1;
        let xor = u64::from(self.pipe_bank_xor);
        (row & !inside) + (column & !inside) + ((row ^ column ^ xor) & inside)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod xor_tests;
