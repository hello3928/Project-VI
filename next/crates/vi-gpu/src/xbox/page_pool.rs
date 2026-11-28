//! Page pools: ranges of title memory the title registers so that tiled
//! resources can be mapped onto their 64 KiB pages by index.
//!
//! **The console's contract.** `RegisterPagePoolX(address, pages, handle)`
//! (device 0x250) registers `pages` 64 KiB pages from `address`, which is
//! 64 KiB aligned, and hands out a handle; `UnregisterPagePoolX(handle)`
//! (0x258) forgets it. Tile mappings then name a pool's pages by handle and
//! index. Grand Theft Auto VI registers one pool of about 6 GiB before its
//! first frame (as the old runtime found it, `crates/pvi-gpu/src/resource.rs`).
//!
//! **What we do.** The device keeps a table of at most [`MAX_PAGE_POOLS`]
//! pools; a handle is a slot index plus one, so it is never zero, and a
//! freed slot is reused. [`PagePools::page`] gives the title address of a
//! pool's page, for tile mappings. The memory itself is the title's and
//! stays where it is: nothing is copied or committed here.
//!
//! **Unknown.** Whether the console refuses overlapping pools: they are
//! accepted.

use crate::xbox::device::gpu_of;
use crate::xbox::layout::KIB_64;
use crate::xbox::object::{E_INVALIDARG, E_OUTOFMEMORY, E_UNEXPECTED, Hresult, S_OK, This, guard};

/// The most page pools registered at once; a registration past it fails
/// with `E_OUTOFMEMORY`.
pub(crate) const MAX_PAGE_POOLS: usize = 64;

/// One registered pool: its first address and its page count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pool {
    address: u64,
    pages: u32,
}

/// The device's registered page pools.
#[derive(Debug)]
pub(crate) struct PagePools {
    slots: [Option<Pool>; MAX_PAGE_POOLS],
}

impl Default for PagePools {
    fn default() -> Self {
        Self {
            slots: [None; MAX_PAGE_POOLS],
        }
    }
}

impl PagePools {
    /// Registers `pages` pages from `address`; the handle, or `None` when
    /// the table is full.
    pub(crate) fn register(&mut self, address: u64, pages: u32) -> Option<u64> {
        debug_assert!(address.is_multiple_of(KIB_64) && pages != 0);
        let free = self.slots.iter().position(Option::is_none)?;
        self.slots[free] = Some(Pool { address, pages });
        u64::try_from(free + 1).ok()
    }

    /// Forgets the pool of `handle`; whether there was one.
    pub(crate) fn unregister(&mut self, handle: u64) -> bool {
        self.slot(handle)
            .is_some_and(|at| self.slots[at].take().is_some())
    }

    /// The title address of page `index` of the pool of `handle`, if both
    /// exist.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "tile mappings onto pools read it; they are not written yet"
        )
    )]
    pub(crate) fn page(&self, handle: u64, index: u32) -> Option<u64> {
        let pool = self.slots[self.slot(handle)?]?;
        (index < pool.pages).then(|| pool.address + u64::from(index) * KIB_64)
    }

    /// The first address and page count of the pool of `handle`, if it
    /// names one.
    pub(crate) fn pool(&self, handle: u64) -> Option<(u64, u32)> {
        let pool = self.slots[self.slot(handle)?]?;
        Some((pool.address, pool.pages))
    }

    /// The slot of `handle`, if it names one inside the table.
    fn slot(&self, handle: u64) -> Option<usize> {
        let at = usize::try_from(handle.checked_sub(1)?).ok()?;
        (at < self.slots.len()).then_some(at)
    }
}

/// `RegisterPagePoolX(address, pages, handle)` (0x250).
pub(crate) extern "system" fn register(
    device: This,
    address: u64,
    pages: u32,
    out: *mut u64,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        if device.is_null() || out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
            return E_INVALIDARG;
        }
        let end = u64::from(pages)
            .checked_mul(KIB_64)
            .and_then(|bytes| address.checked_add(bytes));
        if end.is_none() {
            return E_INVALIDARG;
        }
        // SAFETY: the title calls the device's methods on the live device.
        let gpu = unsafe { gpu_of(device) };
        let Some(handle) = gpu.page_pools().register(address, pages) else {
            tracing::warn!(pools = MAX_PAGE_POOLS, "the page pool table is full");
            return E_OUTOFMEMORY;
        };
        tracing::info!(
            address = format_args!("{address:#x}"),
            pages,
            handle,
            "page pool registered"
        );
        // SAFETY: checked non-null; the title passes room for a handle.
        unsafe { out.write_unaligned(handle) };
        S_OK
    })
}

/// `UnregisterPagePoolX(handle)` (0x258).
pub(crate) extern "system" fn unregister(device: This, handle: u64) -> Hresult {
    guard(E_UNEXPECTED, || {
        if device.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: as in `register`.
        let gpu = unsafe { gpu_of(device) };
        if gpu.page_pools().unregister(handle) {
            S_OK
        } else {
            E_INVALIDARG
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xbox::live_objects;
    use crate::xbox::testing::{device, method, release, serial};

    type Register = extern "system" fn(This, u64, u32, *mut u64) -> Hresult;
    type Unregister = extern "system" fn(This, u64) -> Hresult;

    #[test]
    fn a_pool_names_its_pages_until_it_is_unregistered() {
        let mut pools = PagePools::default();
        let handle = pools.register(0x10_0000_0000, 4).unwrap();
        assert_ne!(handle, 0);
        assert_eq!(pools.page(handle, 3), Some(0x10_0000_0000 + 3 * KIB_64));
        assert_eq!(pools.page(handle, 4), None, "past the pool");
        assert_eq!(pools.page(0, 0), None, "no handle zero");
        assert!(pools.unregister(handle));
        assert!(!pools.unregister(handle), "only once");
        assert_eq!(pools.page(handle, 0), None);
    }

    #[test]
    fn the_table_refuses_past_its_ceiling_and_reuses_freed_slots() {
        let mut pools = PagePools::default();
        let handles: Vec<u64> = (0..MAX_PAGE_POOLS)
            .map(|_| pools.register(0, 1).unwrap())
            .collect();
        assert_eq!(pools.register(0, 1), None);
        assert!(pools.unregister(handles[5]));
        assert_eq!(pools.register(KIB_64, 2), Some(handles[5]));
        assert_eq!(pools.page(handles[5], 1), Some(2 * KIB_64));
    }

    #[test]
    fn the_device_registers_and_unregisters_pools() {
        let _serial = serial();
        let before = live_objects();
        let Some(device) = device() else {
            return;
        };
        let mut handle = 0;
        let register = method::<Register>(device, 0x250);
        assert_eq!(register(device, 0x20_0000_0000, 8, &raw mut handle), S_OK);
        assert_ne!(handle, 0);
        assert_eq!(register(device, 0x1000, 8, &raw mut handle), E_INVALIDARG);
        assert_eq!(
            register(device, u64::MAX - 0xFFFF, 8, &raw mut handle),
            E_INVALIDARG
        );
        let unregister = method::<Unregister>(device, 0x258);
        assert_eq!(unregister(device, handle), S_OK);
        assert_eq!(unregister(device, handle), E_INVALIDARG);
        release(device, 1);
        assert_eq!(live_objects(), before);
    }
}
