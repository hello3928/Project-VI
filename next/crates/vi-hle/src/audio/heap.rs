//! The APU heap: memory the title and the audio hardware share, each block
//! with a 32-bit device address besides its host address.
//!
//! **The console's contract.** `ApuCreateHeap(cached, non_cached)` sizes
//! the heap once; `ApuAlloc` gives a block, its address and its device
//! address, aligned to a power of two of at least 4; `ApuFree` returns it.
//! `ApuMapVirtualAddress` gives the device address of any byte of a block
//! (0 elsewhere), `ApuMapApuAddress` the reverse (null elsewhere), and
//! `ApuIsVirtualAddressValid` whether an address is in a block with the
//! given alignment of its device address.
//!
//! **What we do.** Each block is its own zeroed host allocation; device
//! addresses are handed out first fit from [`APU_BASE`] up, so 0 always
//! means "none". The heap holds at most [`MAX_APU_BLOCKS`] blocks and
//! [`MAX_APU_BYTES`] bytes; past either an allocation fails with
//! `E_OUTOFMEMORY`, logged rate-limited.
//!
//! **What is unknown.** The console reserves the sizes `ApuCreateHeap`
//! names up front; whether a title relies on running out at them is not
//! known, so they are not enforced below our own ceilings.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use vi_core::RateLimited;

use crate::audio::memory::HostMemory;

/// The first device address handed out.
pub const APU_BASE: u32 = 0x0001_0000;
/// The end (exclusive) of the device address range.
pub const APU_END: u32 = 0xFFFF_0000;
/// The most blocks the heap holds at once.
pub const MAX_APU_BLOCKS: usize = 1 << 16;
/// The most bytes the heap holds at once.
pub const MAX_APU_BYTES: u64 = 1 << 30;

/// An allocation refused because a ceiling or the host was reached.
static REFUSED: RateLimited = RateLimited::new("an APU heap allocation was refused");

/// Why the heap refused a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HeapError {
    /// A size or alignment out of the API's range.
    #[error("an APU heap argument is out of range")]
    Invalid,
    /// The heap was sized already, or has blocks.
    #[error("the APU heap exists already")]
    AlreadyCreated,
    /// A ceiling, the device range or the host's memory is exhausted.
    #[error("the APU heap is full")]
    Full,
}

/// One block.
#[derive(Debug)]
struct Block {
    /// Bytes the title asked for.
    size: usize,
    /// Bytes of device range taken.
    span: u32,
    memory: HostMemory,
}

/// The heap's state behind its lock.
#[derive(Debug, Default)]
struct State {
    /// Blocks by device address.
    by_apu: BTreeMap<u32, Block>,
    /// Device addresses by host address.
    by_host: BTreeMap<usize, u32>,
    bytes: u64,
    created: bool,
}

/// The APU heap.
#[derive(Debug, Default)]
pub struct ApuHeap {
    state: Mutex<State>,
}

/// How full the heap is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapStats {
    /// Blocks held.
    pub blocks: usize,
    /// Bytes held.
    pub bytes: u64,
}

impl ApuHeap {
    /// An empty heap.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `ApuCreateHeap`: sizes the heap once, before any block.
    ///
    /// # Errors
    ///
    /// [`HeapError::Invalid`] for a cached size of 0,
    /// [`HeapError::AlreadyCreated`] for a second call or after a block.
    pub fn create(&self, cached: u32, _non_cached: u32) -> Result<(), HeapError> {
        if cached == 0 {
            return Err(HeapError::Invalid);
        }
        let mut state = self.lock();
        if state.created || !state.by_apu.is_empty() {
            return Err(HeapError::AlreadyCreated);
        }
        state.created = true;
        Ok(())
    }

    /// A zeroed block of `size` bytes whose device address is a multiple of
    /// `align`: its host address and device address.
    ///
    /// # Errors
    ///
    /// [`HeapError::Invalid`] for a zero size or an alignment that is not a
    /// power of two of at least 4; [`HeapError::Full`] at a ceiling.
    pub fn alloc(&self, size: u32, align: u32) -> Result<(usize, u32), HeapError> {
        if size == 0 || align < 4 || !align.is_power_of_two() {
            return Err(HeapError::Invalid);
        }
        let span = size
            .checked_next_multiple_of(16)
            .ok_or(HeapError::Invalid)?;
        let mut state = self.lock();
        state.created = true;
        let too_many =
            state.by_apu.len() >= MAX_APU_BLOCKS || state.bytes + u64::from(span) > MAX_APU_BYTES;
        let place = (!too_many)
            .then(|| first_fit(&state.by_apu, span, align))
            .flatten();
        let Some((apu, memory)) = place.and_then(|apu| {
            let memory = HostMemory::zeroed(span as usize, align as usize)?;
            Some((apu, memory))
        }) else {
            drop(state);
            REFUSED.hit();
            return Err(HeapError::Full);
        };
        let host = memory.address();
        state.bytes += u64::from(span);
        state.by_host.insert(host, apu);
        let size = size as usize;
        state.by_apu.insert(apu, Block { size, span, memory });
        Ok((host, apu))
    }

    /// Frees the block at host address `host`; false if there is none.
    pub fn free(&self, host: usize) -> bool {
        let mut state = self.lock();
        let Some(apu) = state.by_host.remove(&host) else {
            return false;
        };
        let block = state.by_apu.remove(&apu);
        if let Some(block) = &block {
            state.bytes -= u64::from(block.span);
        }
        drop(state);
        // The block's memory is freed here, outside the lock.
        drop(block);
        true
    }

    /// The device address of byte `host`, if a block holds it.
    pub fn apu_of(&self, host: usize) -> Option<u32> {
        let state = self.lock();
        let (&start, &apu) = state.by_host.range(..=host).next_back()?;
        let block = state.by_apu.get(&apu)?;
        let offset = host - start;
        (offset < block.size).then(|| apu + u32::try_from(offset).unwrap_or(u32::MAX))
    }

    /// The host address of device address `apu`, if a block holds it.
    pub fn host_of(&self, apu: u32) -> Option<usize> {
        let state = self.lock();
        let (&start, block) = state.by_apu.range(..=apu).next_back()?;
        let offset = (apu - start) as usize;
        (offset < block.size).then(|| block.memory.address() + offset)
    }

    /// Runs `read` on the `len` bytes at device address `apu`, if one block
    /// holds them all; the heap stays locked meanwhile, so the block cannot
    /// be freed under it.
    pub fn with_bytes<R>(&self, apu: u32, len: usize, read: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let state = self.lock();
        let (start, block) = locate(&state, apu, len)?;
        // SAFETY: the bytes lie inside a live block, kept alive by the lock;
        // the title shares them as the hardware does, and writes the input
        // buffers we read only while the voice reading them is off.
        let bytes =
            unsafe { std::slice::from_raw_parts(block.memory.as_ptr().wrapping_add(start), len) };
        Some(read(bytes))
    }

    /// Copies `data` to device address `apu`; false unless one block holds
    /// all of it.
    pub fn copy_to(&self, apu: u32, data: &[u8]) -> bool {
        let state = self.lock();
        let Some((start, block)) = locate(&state, apu, data.len()) else {
            return false;
        };
        // SAFETY: the bytes lie inside a live block, and `data` is ours.
        let target = unsafe { block.memory.as_ptr().add(start) };
        // SAFETY: as above; the ranges cannot overlap.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), target, data.len()) };
        true
    }

    /// Writes the 32-bit `value` at device address `apu` as a volatile
    /// store (titles poll such words); false unless a block holds it.
    pub fn store_u32(&self, apu: u32, value: u32) -> bool {
        let state = self.lock();
        let Some((start, block)) = locate(&state, apu, 4) else {
            return false;
        };
        if !(block.memory.address() + start).is_multiple_of(4) {
            return false;
        }
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "the address is checked to be aligned"
        )]
        let word = block.memory.as_ptr().wrapping_add(start).cast::<u32>();
        // SAFETY: an aligned word inside a live block.
        unsafe { word.write_volatile(value) };
        true
    }

    /// How full the heap is.
    #[must_use]
    pub fn stats(&self) -> HeapStats {
        let state = self.lock();
        HeapStats {
            blocks: state.by_apu.len(),
            bytes: state.bytes,
        }
    }
}

/// The block holding `len` bytes at `apu`, and the offset in it.
fn locate(state: &State, apu: u32, len: usize) -> Option<(usize, &Block)> {
    let (&start, block) = state.by_apu.range(..=apu).next_back()?;
    let offset = (apu - start) as usize;
    (offset.checked_add(len)? <= block.size).then_some((offset, block))
}

/// The lowest device address of `span` bytes aligned to `align` in the gaps
/// between `blocks`. Bounded by the block count.
fn first_fit(blocks: &BTreeMap<u32, Block>, span: u32, align: u32) -> Option<u32> {
    let mut free_from = APU_BASE;
    for (&start, block) in blocks {
        if let Some(apu) = fits(free_from, start, span, align) {
            return Some(apu);
        }
        free_from = free_from.max(start.checked_add(block.span)?);
    }
    fits(free_from, APU_END, span, align)
}

/// An aligned start for `span` bytes in `from..to`, if one fits.
fn fits(from: u32, to: u32, span: u32, align: u32) -> Option<u32> {
    let apu = from.checked_next_multiple_of(align)?;
    (apu.checked_add(span)? <= to).then_some(apu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_of_a_block_maps_both_ways() {
        let heap = ApuHeap::new();
        let (host, apu) = heap.alloc(0x100, 128).unwrap();
        assert!(apu >= APU_BASE && apu.is_multiple_of(128));
        assert_eq!(heap.apu_of(host + 0x40), Some(apu + 0x40));
        assert_eq!(heap.host_of(apu + 4), Some(host + 4));
        assert_eq!(heap.apu_of(host + 0x100), None);
        assert_eq!(heap.host_of(apu + 0x100), None);
        assert_eq!(heap.host_of(0), None);
        assert!(heap.free(host));
        assert!(!heap.free(host));
        assert_eq!(heap.apu_of(host), None);
        assert_eq!(
            heap.stats(),
            HeapStats {
                blocks: 0,
                bytes: 0
            }
        );
    }

    #[test]
    fn freed_device_ranges_are_reused_first_fit() {
        let heap = ApuHeap::new();
        let (a, apu_a) = heap.alloc(0x1000, 0x1000).unwrap();
        let (b, apu_b) = heap.alloc(0x1000, 0x1000).unwrap();
        assert!(apu_b >= apu_a + 0x1000);
        assert!(heap.free(a));
        let (c, apu_c) = heap.alloc(0x800, 0x800).unwrap();
        assert_eq!(apu_c, apu_a);
        assert!(heap.free(b) && heap.free(c));
        assert_eq!(heap.stats().blocks, 0);
    }

    #[test]
    fn bad_arguments_and_a_second_create_are_refused() {
        let heap = ApuHeap::new();
        assert_eq!(heap.alloc(0, 16), Err(HeapError::Invalid));
        assert_eq!(heap.alloc(16, 6), Err(HeapError::Invalid));
        assert_eq!(heap.alloc(16, 2), Err(HeapError::Invalid));
        assert_eq!(heap.create(0, 0), Err(HeapError::Invalid));
        assert_eq!(heap.create(1 << 20, 0), Ok(()));
        assert_eq!(heap.create(1 << 20, 0), Err(HeapError::AlreadyCreated));
        let late = ApuHeap::new();
        let (host, _) = late.alloc(16, 16).unwrap();
        assert_eq!(late.create(1 << 20, 0), Err(HeapError::AlreadyCreated));
        assert!(late.free(host));
    }

    #[test]
    fn the_byte_ceiling_refuses_an_allocation() {
        let heap = ApuHeap::new();
        assert_eq!(heap.alloc(u32::MAX - 15, 16), Err(HeapError::Full));
        assert_eq!(heap.stats().blocks, 0);
    }

    #[test]
    fn copies_and_reads_stay_inside_one_block() {
        let heap = ApuHeap::new();
        let (host, apu) = heap.alloc(64, 16).unwrap();
        assert!(heap.copy_to(apu + 60, &[1, 2, 3, 4]));
        assert!(!heap.copy_to(apu + 61, &[1, 2, 3, 4]));
        assert!(heap.store_u32(apu, 0xdead_beef));
        let read = heap.with_bytes(apu, 64, |bytes| (bytes[0], bytes[63]));
        assert_eq!(read, Some((0xef, 4)));
        assert_eq!(heap.with_bytes(apu + 1, 64, |_| ()), None);
        assert!(heap.free(host));
    }
}
