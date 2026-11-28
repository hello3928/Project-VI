//! CPU heap memory the title asks `XMemAllocDefault` for (memory type 0):
//! blocks of the host heap, each recorded with its layout, so freeing
//! needs nothing from the title but the address, and an address that is
//! not a block is refused rather than trusted.
//!
//! The record is a hash map allocated once with room for
//! [`MAX_HEAP_BLOCKS`]; an allocation past that is refused.

use std::alloc::Layout;
use std::collections::HashMap;

/// The most host heap blocks the title holds at once.
pub const MAX_HEAP_BLOCKS: usize = 65_536;

/// Why a heap allocation was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeapRefusal {
    /// The size and alignment make no layout.
    BadLayout,
    /// [`MAX_HEAP_BLOCKS`] are held.
    Full,
    /// The host heap is out of memory.
    OutOfMemory,
}

/// The blocks the title holds.
#[derive(Debug)]
pub(crate) struct HeapBlocks {
    blocks: HashMap<usize, Layout>,
    bytes: u64,
}

impl HeapBlocks {
    /// No blocks, with room for [`MAX_HEAP_BLOCKS`].
    pub(crate) fn new() -> Self {
        Self {
            blocks: HashMap::with_capacity(MAX_HEAP_BLOCKS),
            bytes: 0,
        }
    }

    /// How many blocks are held.
    pub(crate) fn count(&self) -> usize {
        self.blocks.len()
    }

    /// Their bytes together.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// A block of `size` (non-zero) bytes aligned to `alignment` (a power
    /// of two).
    pub(crate) fn allocate(&mut self, size: usize, alignment: usize) -> Result<usize, HeapRefusal> {
        let layout =
            Layout::from_size_align(size, alignment).map_err(|_| HeapRefusal::BadLayout)?;
        if layout.size() == 0 {
            return Err(HeapRefusal::BadLayout);
        }
        if self.blocks.len() >= MAX_HEAP_BLOCKS {
            return Err(HeapRefusal::Full);
        }
        // SAFETY: the layout's size is non-zero.
        let block = unsafe { std::alloc::alloc(layout) };
        if block.is_null() {
            return Err(HeapRefusal::OutOfMemory);
        }
        let address = block as usize;
        self.blocks.insert(address, layout);
        self.bytes += layout.size() as u64;
        Ok(address)
    }

    /// Frees the block at `address`; false if there is none.
    pub(crate) fn free(&mut self, address: usize) -> bool {
        let Some(layout) = self.blocks.remove(&address) else {
            return false;
        };
        self.bytes -= layout.size() as u64;
        // SAFETY: `address` is a block `allocate` made with `layout` and
        // has not freed; it is no longer recorded, so it is freed once.
        unsafe { std::alloc::dealloc(address as *mut u8, layout) };
        true
    }
}

impl Drop for HeapBlocks {
    fn drop(&mut self) {
        for (&address, &layout) in &self.blocks {
            // SAFETY: as in `free`; the map is dropped right after.
            unsafe { std::alloc::dealloc(address as *mut u8, layout) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_aligned_counted_and_freed_once() {
        let mut heap = HeapBlocks::new();
        let a = heap.allocate(100, 4096).unwrap();
        assert_eq!(a % 4096, 0);
        let b = heap.allocate(1, 16).unwrap();
        assert_eq!((heap.count(), heap.bytes()), (2, 101));
        assert!(heap.free(a));
        assert!(!heap.free(a), "freed already");
        assert!(!heap.free(b + 1), "not a block");
        assert!(heap.free(b));
        assert_eq!((heap.count(), heap.bytes()), (0, 0));
    }

    #[test]
    fn bad_layouts_are_refused() {
        let mut heap = HeapBlocks::new();
        assert_eq!(heap.allocate(0, 16), Err(HeapRefusal::BadLayout));
        assert_eq!(heap.allocate(16, 3), Err(HeapRefusal::BadLayout));
        assert_eq!(heap.allocate(usize::MAX, 16), Err(HeapRefusal::BadLayout));
    }

    #[test]
    fn blocks_left_at_drop_are_freed() {
        let mut heap = HeapBlocks::new();
        heap.allocate(64, 16).unwrap();
        drop(heap);
    }
}
