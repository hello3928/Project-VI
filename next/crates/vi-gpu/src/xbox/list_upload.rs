//! The newer lists' upload memory: method 0x4a0 `(size, alignment) ->
//! pointer`.
//!
//! **The console's contract.** A list hands out memory it owns until it
//! is reset, which the CPU writes and the GPU reads at the same address;
//! null on failure. Grand Theft Auto VI's BVH builder writes its instance
//! descriptions there, and writes through what it gets, so a failure it
//! does not check becomes a write to that value (as the old runtime found
//! it, `crates/pvi-gpu/src/list.rs`).
//!
//! **What we do.** Each list keeps an [`UploadArena`]: chunks of title
//! graphics memory (`XMemAllocDefault`, as a heap the title does not place
//! gets; the GPU reaches it as any title memory), handed out in order at
//! the alignment asked for (at least 16 bytes). A request larger than a
//! chunk gets a chunk of its own size. A `Reset` starts the arena again
//! over the chunks it holds, so a list that records the same work each
//! frame allocates nothing after its first; the chunks go with the list.
//! An arena holds at most [`MAX_UPLOAD_CHUNKS`] chunks; past that a request
//! gets null (logged, rate-limited).
//!
//! **Unknown.** Whether the console zeroes the memory; chunks are zeroed
//! when made and not after a reset.

use vi_core::RateLimited;

use crate::xbox::hle::{Allocator, TitleAllocation};
use crate::xbox::layout::KIB_64;

/// The size of an upload chunk.
pub(crate) const UPLOAD_CHUNK_BYTES: u64 = 1 << 20;
/// The most chunks one list's arena holds.
pub(crate) const MAX_UPLOAD_CHUNKS: usize = 64;
/// The smallest alignment handed out.
const MIN_ALIGNMENT: u64 = 16;

/// A request the arena could not meet.
static REFUSED: RateLimited =
    RateLimited::new("a list's upload memory request was refused (null returned)");

/// One list's upload memory.
#[derive(Debug, Default)]
pub(crate) struct UploadArena {
    chunks: Vec<TitleAllocation>,
    /// The chunk handed out from.
    current: usize,
    /// Bytes of it handed out.
    used: u64,
}

impl UploadArena {
    /// The address of `size` bytes aligned to `alignment` (a power of two;
    /// at least [`MIN_ALIGNMENT`]); `None` when the arena is full or the
    /// memory cannot be had.
    pub(crate) fn allocate(&mut self, size: u64, alignment: u64) -> Option<u64> {
        if alignment > KIB_64 || (alignment != 0 && !alignment.is_power_of_two()) {
            return None;
        }
        let alignment = alignment.max(MIN_ALIGNMENT);
        let size = size.max(1);
        // Each turn hands out, moves to the next chunk or makes one.
        for _ in 0..=2 * MAX_UPLOAD_CHUNKS {
            if let Some(address) = self.take_from_current(size, alignment) {
                return Some(address);
            }
            if self.current + 1 < self.chunks.len() {
                self.current += 1;
                self.used = 0;
                continue;
            }
            self.grow(size)?;
        }
        None
    }

    /// `size` bytes at `alignment` from the current chunk, if they fit.
    fn take_from_current(&mut self, size: u64, alignment: u64) -> Option<u64> {
        let chunk = self.chunks.get(self.current)?;
        let at = self.used.next_multiple_of(alignment);
        let end = at.checked_add(size)?;
        if end > chunk.bytes() {
            return None;
        }
        self.used = end;
        Some(chunk.address() + at)
    }

    /// A new chunk of at least `size` bytes, made current; `None` past
    /// [`MAX_UPLOAD_CHUNKS`] or when the allocator refuses.
    fn grow(&mut self, size: u64) -> Option<()> {
        if self.chunks.len() >= MAX_UPLOAD_CHUNKS {
            return None;
        }
        let bytes = size.next_multiple_of(KIB_64).max(UPLOAD_CHUNK_BYTES);
        let chunk = TitleAllocation::new(Allocator::System, bytes, KIB_64)?;
        self.chunks.push(chunk);
        self.current = self.chunks.len() - 1;
        self.used = 0;
        Some(())
    }

    /// Starts again over the chunks held, for a `Reset`.
    pub(crate) fn reset(&mut self) {
        self.current = 0;
        self.used = 0;
    }

    /// The bytes of title memory the arena holds.
    #[cfg(test)]
    pub(crate) fn held_bytes(&self) -> u64 {
        self.chunks.iter().map(TitleAllocation::bytes).sum()
    }
}

/// Logs a refused request.
pub(crate) fn note_refused(size: u64, alignment: u64) {
    if let Some(count) = REFUSED.tick() {
        tracing::warn!(size, alignment, count, "{}", REFUSED.message());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xbox::object::{Hresult, S_OK, This};
    use crate::xbox::testing::{device, method, release, serial};

    type Allocate = extern "system" fn(This, u64, u64) -> *mut u8;
    type Reset = extern "system" fn(This, This, This) -> Hresult;

    #[test]
    fn a_list_hands_out_aligned_upload_memory_and_reuses_it_after_a_reset() {
        let _serial = serial();
        let Some(device) = device() else {
            return;
        };
        let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
        let allocate = method::<Allocate>(list, 0x4a0);
        let first = allocate(list, 0x280, 0x10);
        let second = allocate(list, 0x40, 0x100);
        assert!(!first.is_null() && !second.is_null());
        assert_eq!(second as usize % 0x100, 0, "aligned as asked");
        assert!(second as usize >= first as usize + 0x280, "not overlapping");
        // SAFETY: memory the list handed out, 0x280 bytes.
        unsafe { first.write_bytes(0xAB, 0x280) };
        let big = allocate(list, 3 * UPLOAD_CHUNK_BYTES, 0x10);
        assert!(!big.is_null(), "a request past a chunk gets its own");
        assert!(allocate(list, 0x10, 3).is_null(), "not a power of two");
        let held = crate::xbox::list::upload_bytes(list);
        assert_eq!(held, UPLOAD_CHUNK_BYTES * 4);
        let reset = method::<Reset>(list, 0x50);
        assert_eq!(reset(list, allocator, core::ptr::null_mut()), S_OK);
        assert_eq!(allocate(list, 0x280, 0x10), first, "the same memory again");
        assert_eq!(crate::xbox::list::upload_bytes(list), held, "nothing new");
        for object in [list, allocator, fence, queue] {
            release(object, 1);
        }
        release(device, 1);
    }
}
