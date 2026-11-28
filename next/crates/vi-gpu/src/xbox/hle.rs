//! The console APIs D3D12.X objects call on the title's behalf, taken
//! from `vi-hle`'s export table: the same functions the title's own
//! imports are bound to, so a title event handle or a title allocation
//! means the same here as in the title.
//!
//! - [`set_event`]: `SetEvent` on a title event handle (fence events).
//! - [`TitleAllocation`]: graphics memory from `XMemAlloc` (through the
//!   title's allocation hooks, as on the console, where Grand Theft Auto VI
//!   places resource memory itself) or `XMemAllocDefault` (the system
//!   allocator), freed with its pair when dropped.
//!
//! Each function is looked up by name (a binary search of a static table)
//! when it is called; a name the table does not have is a failure of the
//! call, logged by the caller.

use core::ffi::c_void;

use vi_hle::registry::{Symbol, TABLE};

/// `SetEvent`'s signature.
type SetEventFn = unsafe extern "system" fn(*mut c_void) -> i32;
/// `XMemAlloc`'s and `XMemAllocDefault`'s signature.
type AllocFn = unsafe extern "system" fn(usize, u64) -> *mut c_void;
/// `XMemFree`'s and `XMemFreeDefault`'s signature.
type FreeFn = unsafe extern "system" fn(*mut c_void, u64);

/// The address of `vi-hle`'s `dll!name`, if it implements it.
fn function(dll: &str, name: &str) -> Option<usize> {
    TABLE.lookup(dll, Symbol::Name(name))?.address()
}

/// Sets the title event `handle` (a title handle, or a host handle passed
/// through); false when the call fails or `vi-hle` has no `SetEvent`.
pub(crate) fn set_event(handle: usize) -> bool {
    let Some(address) = function("kernel32.dll", "SetEvent") else {
        return false;
    };
    // SAFETY: the table's `SetEvent` has this signature.
    let set: SetEventFn = unsafe { core::mem::transmute::<usize, SetEventFn>(address) };
    // SAFETY: `SetEvent` takes any handle value and fails on a bad one.
    unsafe { set(core::ptr::with_exposed_provenance_mut(handle)) != 0 }
}

/// Which allocator a [`TitleAllocation`] came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Allocator {
    /// `XMemAlloc`: the title's hooks when it installed them.
    Title,
    /// `XMemAllocDefault`: the system allocator.
    System,
}

impl Allocator {
    const fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::Title => ("XMemAlloc", "XMemFree"),
            Self::System => ("XMemAllocDefault", "XMemFreeDefault"),
        }
    }
}

/// `XMemAlloc` attributes for graphics memory: the allocator id (bits
/// 16-23, 128: graphics), the page size (bits 14-15: 2 MiB pages from
/// 2 MiB up, else 64 KiB), the alignment as log2 (bits 24-28) and the
/// memory type (bits 29-32; 1, GPU memory). The console's own choice of
/// page size and type is not known; this is the plausible one, as the old
/// runtime found it (`crates/pvi-gpu/src/resource.rs`).
#[must_use]
pub(crate) fn graphics_attributes(bytes: u64, alignment: u64) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const GPU_MEMORY: u64 = 1;
    let pages: u64 = if bytes >= 2 << 20 { 2 } else { 1 };
    let log2 = u64::from(alignment.max(1).trailing_zeros().min(31));
    GRAPHICS_ALLOCATOR | pages << 14 | log2 << 24 | GPU_MEMORY << 29
}

/// Graphics memory of the title's, zeroed when made; freed with the
/// allocator's pair when dropped.
#[derive(Debug)]
pub(crate) struct TitleAllocation {
    address: usize,
    bytes: u64,
    attributes: u64,
    allocator: Allocator,
}

impl TitleAllocation {
    /// `bytes` of graphics memory aligned to `alignment` (a power of two),
    /// zeroed; `None` when the allocator refuses.
    pub(crate) fn new(allocator: Allocator, bytes: u64, alignment: u64) -> Option<Self> {
        let size = usize::try_from(bytes).ok().filter(|&n| n > 0)?;
        let attributes = graphics_attributes(bytes, alignment);
        let address = function("xmem.dll", allocator.names().0)?;
        // SAFETY: the table's allocator has this signature.
        let alloc: AllocFn = unsafe { core::mem::transmute::<usize, AllocFn>(address) };
        // SAFETY: an allocation request; the allocator checks its inputs.
        let memory = unsafe { alloc(size, attributes) };
        if memory.is_null() {
            return None;
        }
        let made = Self {
            address: memory.expose_provenance(),
            bytes,
            attributes,
            allocator,
        };
        debug_assert!(
            made.address
                .is_multiple_of(usize::try_from(alignment).unwrap_or(1).max(1)),
            "the allocator honours the alignment"
        );
        // SAFETY: the allocator handed out `size` writable bytes.
        unsafe { memory.cast::<u8>().write_bytes(0, size) };
        Some(made)
    }

    /// Its first byte's address (CPU and GPU alike).
    pub(crate) fn address(&self) -> u64 {
        self.address as u64
    }

    /// Its size in bytes.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for TitleAllocation {
    fn drop(&mut self) {
        let Some(address) = function("xmem.dll", self.allocator.names().1) else {
            tracing::warn!(address = self.address, "no XMemFree: title memory kept");
            return;
        };
        // SAFETY: the table's free routine has this signature.
        let free: FreeFn = unsafe { core::mem::transmute::<usize, FreeFn>(address) };
        // SAFETY: memory this value allocated with these attributes, given
        // back once.
        unsafe {
            free(
                core::ptr::with_exposed_provenance_mut(self.address),
                self.attributes,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_attributes_name_the_page_size_alignment_and_type() {
        let small = graphics_attributes(4096, 64 << 10);
        assert_eq!(small >> 16 & 0xff, 128);
        assert_eq!(small >> 14 & 3, 1);
        assert_eq!(small >> 24 & 0x1f, 16);
        assert_eq!(small >> 29 & 0xf, 1);
        assert_eq!(graphics_attributes(4 << 20, 1) >> 14 & 3, 2);
    }

    #[test]
    fn title_memory_comes_zeroed_from_console_memory_and_goes_back() {
        let memory = TitleAllocation::new(Allocator::System, 64 << 10, 64 << 10).unwrap();
        assert_eq!(memory.address() % (64 << 10), 0);
        assert_eq!(memory.bytes(), 64 << 10);
        let first: *const u64 = core::ptr::with_exposed_provenance(memory.address);
        // SAFETY: the allocation is 64 KiB of readable memory.
        assert_eq!(unsafe { first.read() }, 0);
    }

    #[test]
    fn a_bad_event_handle_is_a_failed_set() {
        assert!(!set_event(0));
    }
}
