//! `BCPack`: lossless packing of BC1 and BC3-BC7 block streams, as the
//! console's `DirectStorage` hardware unpacks them. Decode only; BC2 has
//! no packing.
//!
//! A packed stream has no header. It is 12 or 16 interleaved rANS lanes
//! ([`lanes`]) whose symbols form one record per block: two back
//! references (to one of the last 256 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of
//! the endpoints and indices against them ([`blocks`]). The models, rank
//! tables, BC7 control codes and dictionaries are constants of the format
//! that the caller supplies once ([`Tables::parse`]).
//!
//! Decoding is bounded by the input and the block count, allocates
//! nothing (a [`Decoder`] holds the 256-block history), and turns any
//! malformed stream into an error or into blocks of garbage, never a
//! panic: the format has no redundancy to tell garbage apart.

mod bc6;
mod bc7;
mod blocks;
mod lanes;
mod plain;
mod tables;

#[cfg(test)]
mod tests;

pub use tables::{TABLES_SIZE, Tables};

use blocks::{Bc6Ep, Bc6Ix, Bc7Ep, Bc7Ix, HISTORY, Plain, boxed_array};
use lanes::{Records, Shape};

/// Why a table file or a stream does not decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BcPackError {
    /// Only BC1 and BC3-BC7 are packed.
    #[error("BC{0} is not packed by BCPack")]
    Format(u8),
    /// The table file has the wrong size.
    #[error("the table file holds {0} bytes, not {TABLES_SIZE}")]
    TablesSize(usize),
    /// A model's bucket has frequency 0.
    #[error("model {model} has an empty bucket {bucket}")]
    EmptyBucket {
        /// The model.
        model: usize,
        /// The bucket.
        bucket: usize,
    },
    /// A model's frequencies do not tile 65536 slots.
    #[error("model {0} does not tile 65536 slots")]
    ModelTiling(usize),
    /// The destination is empty or not a whole number of blocks.
    #[error("a destination of {len} bytes is not a whole number of {block}-byte blocks")]
    Destination {
        /// The destination's length.
        len: usize,
        /// The block size.
        block: usize,
    },
    /// The stream ends before every block, or no lane can go on.
    #[error("the stream ends early or is corrupt at block {block}")]
    Stream {
        /// The first block not decoded.
        block: usize,
    },
    /// A BC7 record names a control code the tables leave unused.
    #[error("BC7 block {block} uses an unused control code")]
    Bc7Control {
        /// The block.
        block: usize,
    },
    /// A BC6H record names a mode outside 1-14.
    #[error("BC6H block {block} has mode {mode}")]
    Bc6hMode {
        /// The block.
        block: usize,
        /// The mode.
        mode: u8,
    },
}

/// A packed block format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BcFormat {
    /// BC1, 8-byte blocks.
    Bc1,
    /// BC3, 16-byte blocks.
    Bc3,
    /// BC4, 8-byte blocks.
    Bc4,
    /// BC5, 16-byte blocks.
    Bc5,
    /// BC6H, 16-byte blocks.
    Bc6h,
    /// BC7, 16-byte blocks.
    Bc7,
}

impl BcFormat {
    /// Every packed format.
    pub const ALL: [BcFormat; 6] = [
        Self::Bc1,
        Self::Bc3,
        Self::Bc4,
        Self::Bc5,
        Self::Bc6h,
        Self::Bc7,
    ];

    /// The format BC`n`.
    ///
    /// # Errors
    ///
    /// [`BcPackError::Format`] for any `n` but 1 and 3-7.
    pub fn from_number(n: u8) -> Result<BcFormat, BcPackError> {
        Self::ALL
            .into_iter()
            .find(|f| f.number() == n)
            .ok_or(BcPackError::Format(n))
    }

    /// The `n` of BC`n`.
    #[must_use]
    pub fn number(self) -> u8 {
        match self {
            Self::Bc1 => 1,
            Self::Bc3 => 3,
            Self::Bc4 => 4,
            Self::Bc5 => 5,
            Self::Bc6h => 6,
            Self::Bc7 => 7,
        }
    }

    /// Bytes of one block.
    #[must_use]
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc4 => 8,
            _ => 16,
        }
    }

    /// The symbol width of each lane and the symbols per lane per block.
    fn shape(self) -> Shape {
        let (widths, per): (&'static [u8], usize) = match self {
            Self::Bc1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
            Self::Bc3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
            Self::Bc4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
            Self::Bc5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
            Self::Bc6h => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
            Self::Bc7 => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
        };
        Shape { widths, per }
    }
}

/// The blocks a reference reaches back to, per kind of format.
struct History {
    plain: Box<[Plain; HISTORY]>,
    bc6: Box<[(Bc6Ep, Bc6Ix); HISTORY]>,
    bc7: Box<[(Bc7Ep, Bc7Ix); HISTORY]>,
}

/// Decodes `BCPack` streams. It holds the reference history (about 55
/// KiB), taken once, so decoding allocates nothing.
pub struct Decoder {
    history: History,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Decoder { .. }")
    }
}

impl Decoder {
    /// A decoder.
    #[must_use]
    pub fn new() -> Decoder {
        Decoder {
            history: History {
                plain: boxed_array(Plain::default()),
                bc6: boxed_array((Bc6Ep::default(), Bc6Ix::default())),
                bc7: boxed_array((Bc7Ep::default(), Bc7Ix::default())),
            },
        }
    }

    /// Unpacks `src` into `dst`, whose length gives the block count. The
    /// stream carries no size: bytes after the last one the lanes need are
    /// ignored. On an error `dst` holds the blocks decoded before it.
    ///
    /// # Errors
    ///
    /// [`BcPackError::Destination`] for an empty or partial-block `dst`,
    /// [`BcPackError::Stream`] for a stream that runs out or stalls, and
    /// the BC6H and BC7 record errors.
    pub fn decode(
        &mut self,
        tables: &Tables,
        format: BcFormat,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), BcPackError> {
        let block = format.block_bytes();
        if dst.is_empty() || !dst.len().is_multiple_of(block) {
            return Err(BcPackError::Destination {
                len: dst.len(),
                block,
            });
        }
        let blocks = dst.len() / block;
        let mut next = src.iter().copied();
        let fetch = |_lane: usize| next.next();
        let h = &mut self.history;
        let run = |sink: &mut dyn Records| {
            lanes::run(tables, format.shape(), blocks, src.len(), fetch, sink)
        };
        match format {
            BcFormat::Bc1 | BcFormat::Bc3 | BcFormat::Bc4 | BcFormat::Bc5 => {
                let format = match format {
                    BcFormat::Bc1 => &plain::BC1,
                    BcFormat::Bc3 => &plain::BC3,
                    BcFormat::Bc4 => &plain::BC4,
                    _ => &plain::BC5,
                };
                debug_assert_eq!(format.block, block);
                run(&mut plain::PlainBlocks {
                    tables,
                    format,
                    history: &mut h.plain,
                    dst,
                })
            }
            BcFormat::Bc6h => run(&mut bc6::Bc6Blocks {
                tables,
                history: &mut h.bc6,
                dst,
            }),
            BcFormat::Bc7 => run(&mut bc7::Bc7Blocks {
                tables,
                history: &mut h.bc7,
                dst,
            }),
        }
    }
}
