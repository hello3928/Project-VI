//! Samplers a program's code fixes (`HostConstant::ImmediateSampler`,
//! `next/docs/shader-abi.md`, "The program's own host constants" and the
//! fixed-sampler table): the console sampler's four words, made once into
//! a fixed slot of the device's sampler heap, whose index the draw passes
//! in the program's host constant or in its fixed-sampler table.
//!
//! The device holds at most [`MAX_DISTINCT_FIXED_SAMPLERS`] distinct
//! samplers and never evicts: the title's programs fix a few dozen. Past
//! the ceiling a sampler is refused, and the draw that needs it is skipped
//! and counted. The sampler is written with no lock held; two threads
//! making the same one at once each make it, and the second gives its
//! slot back.
//!
//! **Fixed-sampler tables** (`t4, space1`). A program whose fixed samplers
//! do not fit its host constants reads their slots from a table, entry `k`
//! for `Interface::fixed_samplers[k]`. Since the slots never change, a
//! table never changes either: tables live in one mapped buffer, a block
//! of [`TABLE_ENTRIES`] words each, written the first time a program with
//! that list of slots draws and shared by every program with the same
//! list. The program keeps its table's address
//! (`crate::xbox::pipeline::Shader::fixed_table`), so later draws only
//! bind it. At most [`MAX_FIXED_TABLES`] tables are made, never evicted;
//! past that a program's draws are skipped and counted.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::ID3D12Device;

pub(crate) use crate::binding::interface::MAX_FIXED_SAMPLERS as TABLE_ENTRIES;
use crate::binding::mapped::MappedBuffer;
use crate::descriptor::host::sampler_desc;
use crate::descriptor::{CacheKind, HostSlot, SamplerWords, decode_sampler, write_sampler};
use crate::error::{GpuError, Result};
use crate::xbox::gpu::Gpu;

/// The most distinct fixed samplers; the sampler heap keeps this many
/// slots for them.
pub(crate) const MAX_DISTINCT_FIXED_SAMPLERS: u32 = 256;

/// The most distinct fixed-sampler tables.
pub(crate) const MAX_FIXED_TABLES: usize = 4_096;

/// Bytes of one table's block: a multiple of 256, which keeps every
/// table's address aligned as root descriptors like.
const TABLE_BYTES: u64 = TABLE_ENTRIES as u64 * 4;
const _: () = assert!(TABLE_BYTES.is_multiple_of(256));

/// The fixed samplers and fixed-sampler tables made so far.
#[derive(Debug)]
pub(crate) struct FixedSamplers {
    made: Mutex<Vec<(SamplerWords, HostSlot)>>,
    /// Every table's entries, block after block.
    tables: MappedBuffer,
    /// Each table's slots, and its block.
    blocks: Mutex<HashMap<Box<[u32]>, usize>>,
}

impl FixedSamplers {
    /// None made yet, with the table buffer on `device`.
    ///
    /// # Errors
    /// What making the buffer fails with.
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        Ok(Self {
            made: Mutex::new(Vec::with_capacity(MAX_DISTINCT_FIXED_SAMPLERS as usize)),
            tables: MappedBuffer::new(device, MAX_FIXED_TABLES * TABLE_ENTRIES, u32::MAX)?,
            blocks: Mutex::new(HashMap::with_capacity(MAX_FIXED_TABLES)),
        })
    }

    fn made(&self) -> MutexGuard<'_, Vec<(SamplerWords, HostSlot)>> {
        self.made.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn blocks(&self) -> MutexGuard<'_, HashMap<Box<[u32]>, usize>> {
        self.blocks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The slot of the sampler of `words`, if made.
    fn find(&self, words: &SamplerWords) -> Option<HostSlot> {
        self.made()
            .iter()
            .find(|(w, _)| w == words)
            .map(|&(_, slot)| slot)
    }

    /// The GPU address of the table holding `slots`, written now if no
    /// table holds them yet.
    fn table(&self, slots: &[u32]) -> Result<u64> {
        debug_assert!(!slots.is_empty() && slots.len() <= TABLE_ENTRIES);
        let mut blocks = self.blocks();
        let block = if let Some(&block) = blocks.get(slots) {
            block
        } else {
            let block = blocks.len();
            if block >= MAX_FIXED_TABLES {
                return Err(GpuError::Full {
                    what: "fixed-sampler tables",
                    ceiling: MAX_FIXED_TABLES as u64,
                });
            }
            // A new block: no submission reads it yet.
            self.tables.write(block * TABLE_ENTRIES, slots);
            blocks.insert(slots.into(), block);
            block
        };
        Ok(self.tables.gpu_address() + block as u64 * TABLE_BYTES)
    }

    /// How many samplers are made.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.made().len()
    }

    /// How many tables are made.
    #[cfg(test)]
    pub(crate) fn tables(&self) -> usize {
        self.blocks().len()
    }

    /// Entry `at` of the table at GPU address `address`, as the GPU reads
    /// it.
    #[cfg(test)]
    pub(crate) fn entry(&self, address: u64, at: usize) -> Option<u32> {
        let word = usize::try_from(address.checked_sub(self.tables.gpu_address())? / 4).ok()?;
        self.tables.get(word + at)
    }
}

/// The host sampler heap slot of the sampler of console words `words`,
/// made on first use.
///
/// # Errors
/// [`GpuError::Full`] past [`MAX_DISTINCT_FIXED_SAMPLERS`].
pub(crate) fn fixed_sampler(gpu: &Gpu, words: &SamplerWords) -> Result<HostSlot> {
    let table = gpu.fixed_samplers();
    if let Some(slot) = table.find(words) {
        return Ok(slot);
    }
    let full = GpuError::Full {
        what: "fixed samplers",
        ceiling: u64::from(MAX_DISTINCT_FIXED_SAMPLERS),
    };
    let (slot, at) = {
        let mut cache = gpu.cache(CacheKind::Samplers);
        let slot = cache.claim_fixed().ok_or(full.clone())?;
        (slot, cache.cpu_handle(slot))
    };
    write_sampler(gpu.device(), &sampler_desc(&decode_sampler(words)), at);
    let mut made = table.made();
    if let Some(&(_, theirs)) = made.iter().find(|(w, _)| w == words) {
        drop(made);
        gpu.cache(CacheKind::Samplers).free_fixed(slot);
        return Ok(theirs);
    }
    if made.len() >= MAX_DISTINCT_FIXED_SAMPLERS as usize {
        drop(made);
        gpu.cache(CacheKind::Samplers).free_fixed(slot);
        return Err(full);
    }
    made.push((*words, slot));
    Ok(slot)
}

/// The GPU address of the fixed-sampler table of a program that fixes
/// `samplers` (`Interface::fixed_samplers`): entry `k` holds the host slot
/// of `samplers[k]`. Each sampler is made on first use, and the table the
/// first time a program needs this list of slots.
///
/// # Errors
/// [`GpuError::OutOfRange`] for no samplers or more than [`TABLE_ENTRIES`];
/// [`GpuError::Full`] past either ceiling.
pub(crate) fn fixed_table(gpu: &Gpu, samplers: &[SamplerWords]) -> Result<u64> {
    if samplers.is_empty() || samplers.len() > TABLE_ENTRIES {
        return Err(GpuError::OutOfRange {
            what: "fixed-sampler table entries",
            value: samplers.len() as u64,
            bound: TABLE_ENTRIES as u64 + 1,
        });
    }
    let mut slots = [u32::MAX; TABLE_ENTRIES];
    for (slot, words) in slots.iter_mut().zip(samplers) {
        *slot = fixed_sampler(gpu, words)?.index();
    }
    gpu.fixed_samplers().table(&slots[..samplers.len()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xbox::device::gpu_of;
    use crate::xbox::live_objects;
    use crate::xbox::testing::{device, release, serial};

    #[test]
    fn a_fixed_sampler_is_made_once_per_word_pattern() {
        let _serial = serial();
        let before = live_objects();
        let Some(device) = device() else {
            return;
        };
        // SAFETY: the live device the test holds.
        let gpu = unsafe { gpu_of(device) };
        let made = gpu.fixed_samplers().len();
        let a = fixed_sampler(gpu, &[0x0000_0001, 0, 0, 0]).unwrap();
        let b = fixed_sampler(gpu, &[0x0000_0002, 0, 0, 0]).unwrap();
        assert_ne!(a, b);
        assert_eq!(fixed_sampler(gpu, &[0x0000_0001, 0, 0, 0]).unwrap(), a);
        assert_eq!(gpu.fixed_samplers().len(), made + 2);
        release(device, 1);
        assert_eq!(live_objects(), before);
    }

    #[test]
    fn a_fixed_sampler_table_holds_each_samplers_slot_and_is_shared() {
        let _serial = serial();
        let Some(device) = device() else {
            return;
        };
        // SAFETY: the live device the test holds.
        let gpu = unsafe { gpu_of(device) };
        let words = [
            [0x0000_0011, 0, 0, 0],
            [0x0000_0012, 0, 0, 0],
            [0x0000_0011, 0, 0, 0],
        ];
        let tables = gpu.fixed_samplers().tables();
        let at = fixed_table(gpu, &words).unwrap();
        assert_eq!(at % 256, 0, "aligned for a root descriptor");
        for (k, w) in words.iter().enumerate() {
            let slot = fixed_sampler(gpu, w).unwrap().index();
            assert_eq!(gpu.fixed_samplers().entry(at, k), Some(slot), "entry {k}");
        }
        assert_eq!(gpu.fixed_samplers().entry(at, 3), Some(u32::MAX));
        assert_eq!(fixed_table(gpu, &words).unwrap(), at, "made once");
        let other = fixed_table(gpu, &words[..2]).unwrap();
        assert_ne!(other, at, "another list of slots, another table");
        assert_eq!(gpu.fixed_samplers().tables(), tables + 2);
        assert!(fixed_table(gpu, &[]).is_err());
        let too_many = vec![[0x0000_0011, 0, 0, 0]; TABLE_ENTRIES + 1];
        assert!(fixed_table(gpu, &too_many).is_err());
        release(device, 1);
    }
}
