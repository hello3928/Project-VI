//! Zeroed host memory handed to the title: one allocation, owned, freed
//! when dropped.

use std::alloc::Layout;
use std::ptr::NonNull;

/// A zeroed host allocation the title reads and writes.
#[derive(Debug)]
pub(crate) struct HostMemory {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: the allocation is owned by this value alone; the title shares it
// as it shares any memory, and we only hand out its address.
unsafe impl Send for HostMemory {}
// SAFETY: as above; `&HostMemory` gives out the address only.
unsafe impl Sync for HostMemory {}

impl HostMemory {
    /// `size` zeroed bytes aligned to `align` (at least 16); `None` if the
    /// size or alignment is not a valid layout or the host refuses.
    pub(crate) fn zeroed(size: usize, align: usize) -> Option<Self> {
        if !align.is_power_of_two() {
            return None;
        }
        let layout = Layout::from_size_align(size.max(1), align.max(16)).ok()?;
        // SAFETY: the layout has a non-zero size.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        NonNull::new(raw).map(|ptr| Self { ptr, layout })
    }

    /// The first byte's address.
    pub(crate) fn address(&self) -> usize {
        self.ptr.as_ptr() as usize
    }

    /// The first byte, for the title.
    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// The bytes allocated.
    pub(crate) fn len(&self) -> usize {
        self.layout.size()
    }
}

impl Drop for HostMemory {
    fn drop(&mut self) {
        // SAFETY: allocated in `zeroed` with this layout, freed once.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_is_zeroed_aligned_and_at_least_one_byte() {
        let memory = HostMemory::zeroed(0, 256).unwrap();
        assert_eq!(memory.len(), 1);
        assert!(memory.address().is_multiple_of(256));
        let memory = HostMemory::zeroed(100, 1).unwrap();
        assert!(memory.address().is_multiple_of(16));
        // SAFETY: 100 bytes were allocated.
        let bytes = unsafe { std::slice::from_raw_parts(memory.as_ptr(), 100) };
        assert!(bytes.iter().all(|&b| b == 0));
        assert!(HostMemory::zeroed(16, 3).is_none());
    }
}
