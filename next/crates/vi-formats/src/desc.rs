//! What a surface is: the description a layout is computed from, and the
//! checks that turn untrusted title values into one.
//!
//! Units: an *element* is a texel, or a 4x4 block of a block-compressed
//! format. Extents are given in texels and converted to elements here.

use crate::SwizzleMode;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10 image descriptors hold at most 16384 texels per side, so nothing
/// the GPU can use is refused, and every size computed from a valid
/// description fits a `u64`.
pub const MAX_EXTENT: u32 = 1 << 14;

/// The most mips a surface may have.
pub const MAX_MIPS: u32 = 16;

/// Why a description makes no surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DescError {
    /// The swizzle mode number is not one GFX10 uses for textures.
    #[error("swizzle mode {0} is not a GFX10 texture mode")]
    UnknownSwizzleMode(u32),
    /// Element sizes are 1, 2, 4, 8 or 16 bytes.
    #[error("an element of {0} bytes is not 1, 2, 4, 8 or 16")]
    ElementBytes(u32),
    /// Elements are single texels or 4x4 blocks.
    #[error("an element of {0} texels per side is not 1 or 4")]
    ElementTexels(u32),
    /// Sample counts are 1, 2, 4 or 8.
    #[error("{0} samples is not 1, 2, 4 or 8")]
    Samples(u32),
    /// An extent is 0 or above [`MAX_EXTENT`].
    #[error("{axis} of {value} texels is outside 1..={MAX_EXTENT}")]
    Extent {
        /// `width`, `height` or `depth`.
        axis: &'static str,
        /// The value given.
        value: u32,
    },
    /// The mip count is 0 or above [`MAX_MIPS`].
    #[error("{0} mips is outside 1..={MAX_MIPS}")]
    Mips(u32),
    /// A 1D surface has a height of 1.
    #[error("a 1D surface of height {0}")]
    OneDimensionalHeight(u32),
    /// Multisampled surfaces are 2D, have one mip and are tiled.
    #[error("{samples} samples on a {dimension:?} surface of {mips} mips in {mode:?}")]
    Multisampled {
        /// The sample count.
        samples: u32,
        /// The dimension.
        dimension: Dimension,
        /// The mip count.
        mips: u32,
        /// The swizzle mode.
        mode: SwizzleMode,
    },
    /// The mode cannot hold a 3D surface.
    #[error("{0:?} cannot hold a 3D surface")]
    VolumeMode(SwizzleMode),
    /// A size computed from the description does not fit 64 bits.
    #[error("the surface's size overflows")]
    Overflow,
}

/// A surface's dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dimension {
    /// 1D: height 1, `depth_or_array` is the array size.
    D1,
    /// 2D: `depth_or_array` is the array size.
    D2,
    /// 3D: `depth_or_array` is the depth.
    D3,
}

/// The size of one element in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElementBytes {
    /// 1 byte.
    B1,
    /// 2 bytes.
    B2,
    /// 4 bytes.
    B4,
    /// 8 bytes (also BC1 and BC4 blocks).
    B8,
    /// 16 bytes (also BC2, BC3, BC5, BC6H and BC7 blocks).
    B16,
}

impl ElementBytes {
    /// Every element size, smallest first.
    pub const ALL: [ElementBytes; 5] = [Self::B1, Self::B2, Self::B4, Self::B8, Self::B16];

    /// The size for `bytes`.
    ///
    /// # Errors
    ///
    /// [`DescError::ElementBytes`] unless `bytes` is 1, 2, 4, 8 or 16.
    pub fn from_bytes(bytes: u32) -> Result<ElementBytes, DescError> {
        Self::ALL
            .into_iter()
            .find(|e| e.bytes() == bytes)
            .ok_or(DescError::ElementBytes(bytes))
    }

    /// log2 of the size.
    #[must_use]
    pub fn log2(self) -> u32 {
        self as u32
    }

    /// The size in bytes.
    #[must_use]
    pub fn bytes(self) -> u32 {
        1 << self.log2()
    }
}

/// Texels per element side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElementTexels {
    /// One texel per element.
    One,
    /// A 4x4 block per element (block compression).
    Block4x4,
}

impl ElementTexels {
    /// The value for `side` texels per element side.
    ///
    /// # Errors
    ///
    /// [`DescError::ElementTexels`] unless `side` is 1 or 4.
    pub fn from_side(side: u32) -> Result<ElementTexels, DescError> {
        match side {
            1 => Ok(Self::One),
            4 => Ok(Self::Block4x4),
            _ => Err(DescError::ElementTexels(side)),
        }
    }

    /// Texels per element side.
    #[must_use]
    pub fn side(self) -> u32 {
        match self {
            Self::One => 1,
            Self::Block4x4 => 4,
        }
    }
}

/// Samples per pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Samples {
    /// Single-sampled.
    X1,
    /// 2x MSAA.
    X2,
    /// 4x MSAA.
    X4,
    /// 8x MSAA.
    X8,
}

impl Samples {
    /// The value for `count` samples.
    ///
    /// # Errors
    ///
    /// [`DescError::Samples`] unless `count` is 1, 2, 4 or 8.
    pub fn from_count(count: u32) -> Result<Samples, DescError> {
        match count {
            1 => Ok(Self::X1),
            2 => Ok(Self::X2),
            4 => Ok(Self::X4),
            8 => Ok(Self::X8),
            _ => Err(DescError::Samples(count)),
        }
    }

    /// log2 of the count.
    #[must_use]
    pub fn log2(self) -> u32 {
        self as u32
    }

    /// The count.
    #[must_use]
    pub fn count(self) -> u32 {
        1 << self.log2()
    }
}

/// One plane of a texture as the console allocates it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SurfaceDesc {
    /// 1D, 2D or 3D.
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    /// In texels.
    pub height: u32,
    /// The depth of a 3D surface, else the array size.
    pub depth_or_array: u32,
    /// Mip levels, 1 or more.
    pub mips: u32,
    /// Bytes per element.
    pub element: ElementBytes,
    /// Texels per element side.
    pub texels: ElementTexels,
    /// Samples per pixel.
    pub samples: Samples,
    /// How the surface is tiled.
    pub mode: SwizzleMode,
}

impl SurfaceDesc {
    /// A single-sampled 2D surface of one-texel elements.
    #[must_use]
    pub fn texture_2d(
        width: u32,
        height: u32,
        mips: u32,
        element: ElementBytes,
        mode: SwizzleMode,
    ) -> SurfaceDesc {
        SurfaceDesc {
            dimension: Dimension::D2,
            width,
            height,
            depth_or_array: 1,
            mips,
            element,
            texels: ElementTexels::One,
            samples: Samples::X1,
            mode,
        }
    }

    /// Checks everything a layout assumes about the description.
    ///
    /// # Errors
    ///
    /// The first rule the description breaks.
    pub fn validate(&self) -> Result<(), DescError> {
        for (axis, value) in [
            ("width", self.width),
            ("height", self.height),
            ("depth", self.depth_or_array),
        ] {
            if !(1..=MAX_EXTENT).contains(&value) {
                return Err(DescError::Extent { axis, value });
            }
        }
        if !(1..=MAX_MIPS).contains(&self.mips) {
            return Err(DescError::Mips(self.mips));
        }
        if self.dimension == Dimension::D1 && self.height != 1 {
            return Err(DescError::OneDimensionalHeight(self.height));
        }
        let multisampled = self.samples != Samples::X1;
        let msaa_ok =
            self.dimension == Dimension::D2 && self.mips == 1 && self.mode != SwizzleMode::Linear;
        if multisampled && !msaa_ok {
            return Err(DescError::Multisampled {
                samples: self.samples.count(),
                dimension: self.dimension,
                mips: self.mips,
                mode: self.mode,
            });
        }
        if self.dimension == Dimension::D3 && !self.mode.allows_volume() {
            return Err(DescError::VolumeMode(self.mode));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_values_convert_or_are_refused() {
        for (bytes, log2) in [(1, 0), (2, 1), (4, 2), (8, 3), (16, 4)] {
            assert_eq!(ElementBytes::from_bytes(bytes).unwrap().log2(), log2);
        }
        for bad in [0, 3, 12, 32, u32::MAX] {
            assert_eq!(
                ElementBytes::from_bytes(bad),
                Err(DescError::ElementBytes(bad))
            );
            assert!(Samples::from_count(bad).is_err());
            assert!(ElementTexels::from_side(bad).is_err());
        }
        assert_eq!(Samples::from_count(8).unwrap().count(), 8);
        assert_eq!(ElementTexels::from_side(4).unwrap().side(), 4);
    }

    #[test]
    fn malformed_descriptions_are_refused() {
        let good = SurfaceDesc::texture_2d(64, 64, 7, ElementBytes::B4, SwizzleMode::Sw64kbD);
        assert_eq!(good.validate(), Ok(()));
        let cases = [
            SurfaceDesc { width: 0, ..good },
            SurfaceDesc {
                height: MAX_EXTENT + 1,
                ..good
            },
            SurfaceDesc {
                depth_or_array: u32::MAX,
                ..good
            },
            SurfaceDesc { mips: 0, ..good },
            SurfaceDesc { mips: 17, ..good },
            SurfaceDesc {
                dimension: Dimension::D1,
                ..good
            },
            SurfaceDesc {
                samples: Samples::X4,
                ..good
            },
            SurfaceDesc {
                samples: Samples::X2,
                mips: 1,
                mode: SwizzleMode::Linear,
                ..good
            },
            SurfaceDesc {
                dimension: Dimension::D3,
                ..good
            },
        ];
        for case in cases {
            assert!(case.validate().is_err(), "{case:?}");
        }
        let msaa = SurfaceDesc {
            samples: Samples::X8,
            mips: 1,
            mode: SwizzleMode::Sw64kbRX,
            ..good
        };
        assert_eq!(msaa.validate(), Ok(()));
    }
}
