//! The format's constant tables: 128 rANS models, the index rank tables,
//! the BC7 control codes and one dictionary per format. They are data of
//! the format, not of this crate: the caller supplies the table file and
//! [`Tables::parse`] checks it once.

use super::BcPackError;
use super::blocks::{Bc6Ep, Bc6Ix, Bc7Ep, Bc7Ix, Plain, boxed_array};

/// rANS models.
pub(super) const MODELS: usize = 128;
/// Frequency buckets per model.
pub(super) const BUCKETS: usize = 9;
/// Dictionary entries per format: the stand-ins for blocks -1 to -255.
pub(super) const DICTIONARY: usize = 255;
/// Slots a model tiles.
pub(super) const SLOTS: u32 = 1 << 16;

/// Bytes of the table file.
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// One rANS model: per bucket, the frequency of each of its symbols and
/// the first slot. Bucket 0 holds symbol 0; bucket `b > 0` holds the
/// 2^(b-1) symbols from 2^(b-1) on.
#[derive(Debug, Clone, Copy)]
pub(super) struct Model {
    pub(super) freq: [u32; BUCKETS],
    /// Each bucket's first slot; [`SLOTS`] past the model's last bucket,
    /// and once more at the end so a bucket always has a next start.
    pub(super) start: [u32; BUCKETS + 1],
    /// ceil(2^32 / freq): exact division for offsets inside a bucket.
    pub(super) recip: [u64; BUCKETS],
    /// The bucket of the first slot of each 256-slot window.
    pub(super) window: [u8; 256],
}

impl Default for Model {
    fn default() -> Self {
        Model {
            freq: [0; BUCKETS],
            start: [0; BUCKETS + 1],
            recip: [0; BUCKETS],
            window: [0; 256],
        }
    }
}

/// The format's constant tables, parsed.
pub struct Tables {
    pub(super) models: Box<[Model; MODELS]>,
    pub(super) rank1: [u8; 256],
    pub(super) rank3a: [u8; 64],
    pub(super) rank3c: [u8; 256],
    pub(super) rank4: [u8; 64],
    pub(super) rank5: [u8; 64],
    pub(super) ctrl7: [u16; 512],
    pub(super) bc1: Box<[Plain; DICTIONARY]>,
    pub(super) bc3: Box<[Plain; DICTIONARY]>,
    pub(super) bc4: Box<[Plain; DICTIONARY]>,
    pub(super) bc5: Box<[Plain; DICTIONARY]>,
    pub(super) bc6: Box<[(Bc6Ep, Bc6Ix); DICTIONARY]>,
    pub(super) bc7: Box<[(Bc7Ep, Bc7Ix); DICTIONARY]>,
}

impl std::fmt::Debug for Tables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Tables { .. }")
    }
}

/// Little-endian reads from a buffer whose size is already checked.
struct Reader<'a> {
    bytes: &'a [u8],
}

impl Reader<'_> {
    fn array<const N: usize>(&mut self) -> Result<[u8; N], BcPackError> {
        let (head, rest) = self
            .bytes
            .split_first_chunk::<N>()
            .ok_or(BcPackError::TablesSize(0))?;
        self.bytes = rest;
        Ok(*head)
    }

    fn u8(&mut self) -> Result<u8, BcPackError> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, BcPackError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn i16(&mut self) -> Result<i16, BcPackError> {
        Ok(i16::from_le_bytes(self.array()?))
    }
}

/// Reads a dictionary of `DICTIONARY` entries with `entry`.
fn dictionary<T: Copy + Default>(
    r: &mut Reader<'_>,
    mut entry: impl FnMut(&mut Reader<'_>) -> Result<T, BcPackError>,
) -> Result<Box<[T; DICTIONARY]>, BcPackError> {
    let mut all: Box<[T; DICTIONARY]> = boxed_array(T::default());
    for slot in all.iter_mut() {
        *slot = entry(r)?;
    }
    Ok(all)
}

impl Tables {
    /// Reads the table file: 128 x 9 u16 model frequencies; the rank
    /// tables (BC1 256 B, BC3 alpha 64 B and colour 256 B, BC4 64 B, BC5
    /// 64 B); 512 u16 BC7 control words; then 255 dictionary entries per
    /// format in format order: BC1 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B,
    /// BC5 4 + 32 B, BC6H (u8, 12 u16, u8 mode, 16 i16), BC7 (u16 control,
    /// 24 u16, 2 u8, 32 i16). Little-endian, no padding.
    ///
    /// # Errors
    ///
    /// A file of the wrong size, or a model that has an empty bucket or does
    /// not tile 65536 slots.
    pub fn parse(bytes: &[u8]) -> Result<Tables, BcPackError> {
        if bytes.len() != TABLES_SIZE {
            return Err(BcPackError::TablesSize(bytes.len()));
        }
        let mut r = Reader { bytes };
        let mut models: Box<[Model; MODELS]> = boxed_array(Model::default());
        for (m, model) in models.iter_mut().enumerate() {
            *model = read_model(&mut r, m)?;
        }
        // Fields are read in the order they are written here.
        Ok(Tables {
            models,
            rank1: r.array()?,
            rank3a: r.array()?,
            rank3c: r.array()?,
            rank4: r.array()?,
            rank5: r.array()?,
            ctrl7: controls(&mut r)?,
            bc1: dictionary(&mut r, |r| plain(r, 6, 16))?,
            bc3: dictionary(&mut r, |r| plain(r, 8, 32))?,
            bc4: dictionary(&mut r, |r| plain(r, 2, 16))?,
            bc5: dictionary(&mut r, |r| plain(r, 4, 32))?,
            bc6: dictionary(&mut r, bc6)?,
            bc7: dictionary(&mut r, bc7)?,
        })
    }
}

fn controls(r: &mut Reader<'_>) -> Result<[u16; 512], BcPackError> {
    let mut ctrl7 = [0u16; 512];
    for c in &mut ctrl7 {
        *c = r.u16()?;
    }
    Ok(ctrl7)
}

/// Model `m` has `m / 16 + 2` buckets; the rest of its row is unused.
fn read_model(r: &mut Reader<'_>, m: usize) -> Result<Model, BcPackError> {
    let mut model = Model::default();
    for f in &mut model.freq {
        *f = u32::from(r.u16()?);
    }
    let used = m / 16 + 2;
    let mut at = 0u32;
    for b in 0..used {
        let freq = model.freq[b];
        if freq == 0 {
            return Err(BcPackError::EmptyBucket {
                model: m,
                bucket: b,
            });
        }
        model.start[b] = at;
        model.recip[b] = (1u64 << 32).div_ceil(u64::from(freq));
        at += freq << b.saturating_sub(1);
    }
    if at != SLOTS {
        return Err(BcPackError::ModelTiling(m));
    }
    model.start[used..].fill(SLOTS);
    for (window, bucket) in (0u32..).zip(model.window.iter_mut()) {
        let first = window << 8;
        let past = model.start[1..].iter().filter(|&&s| s <= first).count();
        *bucket = u8::try_from(past).map_err(|_| BcPackError::ModelTiling(m))?;
    }
    Ok(model)
}

fn plain(r: &mut Reader<'_>, ep: usize, ix: usize) -> Result<Plain, BcPackError> {
    let mut p = Plain::default();
    for v in &mut p.ep[..ep] {
        *v = r.u8()?;
    }
    for v in &mut p.ix[..ix] {
        *v = r.u8()?;
    }
    Ok(p)
}

fn bc6(r: &mut Reader<'_>) -> Result<(Bc6Ep, Bc6Ix), BcPackError> {
    // The endpoint entry's mode byte plays no part in decoding.
    r.u8()?;
    let mut ep = Bc6Ep::default();
    for v in ep.e.as_flattened_mut() {
        *v = r.u16()?;
    }
    let mut ix = Bc6Ix {
        mode: r.u8()?,
        ..Bc6Ix::default()
    };
    for v in &mut ix.ix {
        *v = r.i16()?;
    }
    Ok((ep, ix))
}

fn bc7(r: &mut Reader<'_>) -> Result<(Bc7Ep, Bc7Ix), BcPackError> {
    let mut ep = Bc7Ep {
        ctrl: r.u16()?,
        ..Bc7Ep::default()
    };
    for v in ep.rows.as_flattened_mut() {
        *v = r.u16()?;
    }
    let mut ix = Bc7Ix {
        bits: [r.u8()?, r.u8()?],
        ..Bc7Ix::default()
    };
    for v in ix.ix.as_flattened_mut() {
        *v = r.i16()?;
    }
    Ok((ep, ix))
}
