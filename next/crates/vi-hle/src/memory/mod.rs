//! Console memory: `xmem.dll`, and the kernel calls that reach the memory
//! it hands out.
//!
//! **The console's contract.** `XMemAlloc` and `XMemFree` are the title's
//! general allocator, routed through the title's own hooks when its
//! executable exports `__XMemAllocationHooks__`; the `…Default` pair is the
//! system allocator behind them. Attributes say the alignment, the memory
//! type (CPU heap or graphics memory) and whether the address must fit in
//! 32 bits. `XMemVirtualAlloc` is `VirtualAlloc` with the console's flags
//! (graphics memory, 2 MiB and 64 KiB pages, address limits).
//! `XMemAllocatePhysicalPages` gives 64 KiB physical pages by number, which
//! `XMemMapPhysicalPages(Scatter)` maps into reservations, at several
//! addresses if the title likes. CPU and GPU share all of it.
//!
//! **What we do.** Graphics memory is `vi_memory::console`'s: sections
//! mapped at the title's addresses, which the GPU will see through D3D12
//! heaps opened on them (`next/docs/architecture.md`, "The central
//! decision"). Reservations, committed memory and physical page mappings
//! are its reservations, sections and views; `VirtualFree` and
//! `VirtualAlloc` on an address in its arenas are ours too, everywhere else
//! the host's. CPU heap memory (`XMemAllocDefault` of memory type 0) is the
//! host heap. Every export runs behind the panic guard and fails with the
//! Win32 error a failure maps to ([`win32_of`]).
//!
//! **What is unknown.** The memory type values beyond 0 (the CPU heap)
//! are taken as graphics memory, the safe reading: graphics memory works
//! for the CPU too. The console's protection values are not applied:
//! console memory is mapped read-write. Graphics memory from
//! `XMemAllocDefault` takes whole 64 KiB pages, as sections do, however
//! small the request.
//!
//! **Where memory crosses into this crate.** Host writes into title memory
//! made for the title (a file read) are reported to the observer installed
//! with [`crate::Runtime::set_write_observer`], so `vi-memory` and `vi-gpu`
//! can mark what changed.

mod heap;
mod kernel;
mod pages;
mod xmem;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use vi_memory::MemoryError;
use vi_memory::console::{ConsoleMemory, Limits, MemoryStats, Placement};
use windows_sys::Win32::Foundation::{
    ERROR_INTERNAL_ERROR, ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY,
};

use crate::registry::Group;
use crate::runtime::AlreadyInstalled;
use crate::storage::PhysicalPages;
use heap::HeapBlocks;

pub use heap::MAX_HEAP_BLOCKS;
pub(crate) use kernel::{virtual_alloc, virtual_free};
pub(crate) use xmem::{
    xmem_alloc, xmem_alloc_default, xmem_allocate_physical_pages, xmem_free, xmem_free_default,
    xmem_free_physical_pages, xmem_get_working_set_statistics, xmem_is_tools_mem_available,
    xmem_map_physical_pages, xmem_map_physical_pages_scatter, xmem_transfer_memory,
    xmem_virtual_alloc, xmem_virtual_query,
};

/// The DLLs whose functions are console memory.
pub const MEMORY_DLLS: &[&str] = &["xmem.dll"];

/// Whether `dll` is one whose functions are console memory.
#[must_use]
pub fn is_memory_dll(dll: &str) -> bool {
    Group::of(dll) == Some(Group::Memory)
}

/// The title's graphics memory budget (Xbox Series X: 10 GiB of
/// GPU-optimal memory).
pub const TITLE_GPU_OPTIMAL_BYTES: u64 = 10 << 30;

/// The title's standard memory budget (Xbox Series X: 3.5 GiB).
pub const TITLE_STANDARD_BYTES: u64 = 7 << 29;

/// The title's allocation and free routines, from its executable's
/// `__XMemAllocationHooks__` export.
#[derive(Debug, Clone, Copy)]
pub struct AllocationHooks {
    /// What `XMemAlloc` calls.
    pub alloc: unsafe extern "system" fn(usize, u64) -> *mut core::ffi::c_void,
    /// What `XMemFree` calls.
    pub free: unsafe extern "system" fn(*mut core::ffi::c_void, u64),
}

/// The title's `__XMemAllocationHooks__` export: the address of its two
/// routine pointers (allocate, then free). They are read at each call, so
/// the title may fill them in as it initialises; until both are set,
/// `XMemAlloc` and `XMemFree` use the system allocator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HookTable(usize);

impl HookTable {
    /// The table at `address`.
    ///
    /// # Safety
    ///
    /// `address` is non-zero, 8-byte aligned and readable for two
    /// pointers, each null or a routine of [`AllocationHooks`]' types, for
    /// as long as the table is installed.
    #[must_use]
    pub const unsafe fn new(address: usize) -> Self {
        Self(address)
    }

    /// The table's address.
    #[must_use]
    pub const fn address(self) -> usize {
        self.0
    }

    /// The hooks, once the title has set both.
    fn read(self) -> Option<AllocationHooks> {
        let slots = self.0 as *const usize;
        // SAFETY: readable for two pointers while installed (`new`); the
        // title may write them, hence volatile reads.
        let alloc = unsafe { slots.read_volatile() };
        // SAFETY: as above.
        let free = unsafe { slots.wrapping_add(1).read_volatile() };
        if alloc == 0 || free == 0 {
            return None;
        }
        // SAFETY: non-null routine pointers of these types (`new`).
        let alloc = unsafe { std::mem::transmute::<usize, AllocRoutine>(alloc) };
        // SAFETY: as above.
        let free = unsafe { std::mem::transmute::<usize, FreeRoutine>(free) };
        Some(AllocationHooks { alloc, free })
    }
}

/// [`AllocationHooks::alloc`]'s type.
type AllocRoutine = unsafe extern "system" fn(usize, u64) -> *mut core::ffi::c_void;
/// [`AllocationHooks::free`]'s type.
type FreeRoutine = unsafe extern "system" fn(*mut core::ffi::c_void, u64);

/// What console memory holds, for the diagnostics line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TitleMemoryStats {
    /// Sections, views, reservations and physical pages.
    pub console: MemoryStats,
    /// Host heap blocks the title holds.
    pub heap_blocks: usize,
    /// Their bytes together.
    pub heap_bytes: u64,
    /// Standard memory the title has handed to the system.
    pub transferred: u64,
}

/// The title's memory: console memory (made on first use) and its host
/// heap blocks.
///
/// Calls take the lock for the length of their system calls (mapping and
/// unmapping views): a view and the tables that record it change
/// together. Memory calls are rare next to the title's loads and stores,
/// and no call holds the lock while it runs title code or waits.
#[derive(Debug)]
pub struct TitleMemory {
    limits: Limits,
    /// Shared with the `DirectStorage` page writer ([`TitleMemory::page_writer`]).
    console: Arc<Mutex<Option<ConsoleMemory>>>,
    heap: Mutex<HeapBlocks>,
    transferred: AtomicU64,
    hooks: OnceLock<AllocationHooks>,
    /// A [`HookTable`]'s address, or 0; it wins over `hooks`.
    hook_table: AtomicUsize,
}

impl Default for TitleMemory {
    fn default() -> Self {
        Self::new(Limits::CONSOLE)
    }
}

impl TitleMemory {
    /// Title memory within `limits`; nothing is reserved until first use.
    #[must_use]
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            console: Arc::new(Mutex::new(None)),
            heap: Mutex::new(HeapBlocks::new()),
            transferred: AtomicU64::new(0),
            hooks: OnceLock::new(),
            hook_table: AtomicUsize::new(0),
        }
    }

    /// Installs the title's allocation hooks, which `XMemAlloc` and
    /// `XMemFree` call from then on.
    ///
    /// # Errors
    ///
    /// [`AlreadyInstalled`] on a second call; the first hooks stay.
    pub fn set_allocation_hooks(&self, hooks: AllocationHooks) -> Result<(), AlreadyInstalled> {
        self.hooks
            .set(hooks)
            .map_err(|_| AlreadyInstalled("allocation hooks"))
    }

    /// Installs the title's hook table, which `XMemAlloc` and `XMemFree`
    /// read at each call from then on.
    ///
    /// # Errors
    ///
    /// [`AlreadyInstalled`] while one is installed; it stays.
    pub fn set_allocation_hook_table(&self, table: HookTable) -> Result<(), AlreadyInstalled> {
        self.hook_table
            .compare_exchange(0, table.0, Ordering::AcqRel, Ordering::Acquire)
            .map(drop)
            .map_err(|_| AlreadyInstalled("allocation hook table"))
    }

    /// Removes the hook table (before the image holding it is unmapped).
    pub fn clear_allocation_hook_table(&self) {
        self.hook_table.store(0, Ordering::Release);
    }

    /// What it holds now.
    #[must_use]
    pub fn stats(&self) -> TitleMemoryStats {
        let console = lock(&self.console)
            .as_ref()
            .map(ConsoleMemory::stats)
            .unwrap_or_default();
        let heap = lock(&self.heap);
        TitleMemoryStats {
            console,
            heap_blocks: heap.count(),
            heap_bytes: heap.bytes(),
            transferred: self.transferred.load(Ordering::Relaxed),
        }
    }

    /// Runs `call` on console memory, made first if this is its first use.
    pub(crate) fn with<R>(
        &self,
        call: impl FnOnce(&mut ConsoleMemory) -> Result<R, MemoryError>,
    ) -> Result<R, MemoryError> {
        let mut guard = lock(&self.console);
        let console = match &mut *guard {
            Some(console) => console,
            empty => empty.insert(ConsoleMemory::new(self.limits)?),
        };
        call(console)
    }

    /// What writes `DirectStorage` requests into the title's physical
    /// pages: this memory's pages, by number.
    #[must_use]
    pub fn page_writer(&self) -> Arc<dyn PhysicalPages> {
        Arc::new(pages::ConsolePages::new(Arc::clone(&self.console)))
    }

    /// Maps at `at`, page after page, what the 64 KiB pages at `sources`
    /// show, in console memory (`ConsoleMemory::map_shown`): a tiled
    /// resource's page mapping, which `d3d12_xs.dll`'s queues make.
    ///
    /// # Errors
    /// What `ConsoleMemory::map_shown` refuses with.
    pub fn map_shown(&self, at: u64, sources: &[u64]) -> Result<(), MemoryError> {
        let mut addresses = [vi_memory::TitleAddress::new(0); vi_memory::console::MAX_SHOWN_PAGES];
        let n = sources.len().min(addresses.len());
        for (to, &from) in addresses.iter_mut().zip(sources) {
            *to = vi_memory::TitleAddress::new(from);
        }
        if sources.len() > n {
            return Err(MemoryError::BadSize {
                what: "pages mapped from what other addresses show",
                value: u64::try_from(sources.len()).unwrap_or(u64::MAX),
                ceiling: u64::try_from(n).unwrap_or(0),
            });
        }
        self.with(|c| c.map_shown(vi_memory::TitleAddress::new(at), &addresses[..n]))
    }

    /// Unmaps whatever console memory's `[at, at + len)` shows, inside one
    /// reservation (`ConsoleMemory::unmap`).
    ///
    /// # Errors
    /// What `ConsoleMemory::unmap` refuses with.
    pub fn unmap(&self, at: u64, len: u64) -> Result<(), MemoryError> {
        self.with(|c| c.unmap(vi_memory::TitleAddress::new(at), len))
    }

    /// Runs `call` on console memory as it is now, under its lock, if it is
    /// made yet: for readers of where title memory lies (`vi-gpu` reaches
    /// a buffer in physical pages through the sections they are pages
    /// of, `ConsoleMemory::runs`). `call` makes no system call it can
    /// avoid: every memory call waits for it.
    pub fn inspect<R>(&self, call: impl FnOnce(&ConsoleMemory) -> R) -> Option<R> {
        lock(&self.console).as_ref().map(call)
    }

    /// Whether `address` lies in console memory's arenas (never before
    /// first use).
    pub(crate) fn contains(&self, address: usize) -> bool {
        let at = vi_memory::TitleAddress::new(address as u64);
        lock(&self.console)
            .as_ref()
            .is_some_and(|console| console.contains(at))
    }

    /// The host heap blocks.
    pub(crate) fn heap(&self) -> MutexGuard<'_, HeapBlocks> {
        lock(&self.heap)
    }

    /// The title's hooks, if installed.
    pub(crate) fn hooks(&self) -> Option<AllocationHooks> {
        match self.hook_table.load(Ordering::Acquire) {
            0 => self.hooks.get().copied(),
            table => HookTable(table).read(),
        }
    }

    /// Standard memory handed to the system so far.
    pub(crate) fn transferred(&self) -> &AtomicU64 {
        &self.transferred
    }
}

/// `mutex`, locked; a panic in another call leaves the tables consistent
/// (every change is one step), so a poisoned lock is used as it is.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The Win32 error the title sees for `error`.
#[must_use]
pub fn win32_of(error: &MemoryError) -> u32 {
    match error {
        MemoryError::Os { code, .. } => *code,
        MemoryError::PagesExhausted { .. }
        | MemoryError::NoRoom { .. }
        | MemoryError::SectionsFull { .. }
        | MemoryError::ReservationsFull { .. }
        | MemoryError::ViewsFull { .. }
        | MemoryError::SectionIdsExhausted => ERROR_NOT_ENOUGH_MEMORY,
        MemoryError::UnknownPage { .. }
        | MemoryError::BadSize { .. }
        | MemoryError::Unaligned { .. }
        | MemoryError::OutOfRange { .. } => ERROR_INVALID_PARAMETER,
        MemoryError::NotReserved { .. }
        | MemoryError::Overlaps { .. }
        | MemoryError::NotPlaceholder { .. }
        | MemoryError::NoView { .. }
        | MemoryError::NotMapped { .. } => ERROR_INVALID_ADDRESS,
        _ => ERROR_INTERNAL_ERROR,
    }
}

/// Logs a refused memory call at debug (titles probe with calls that may
/// fail) and gives its Win32 error.
fn refused(call: &'static str, error: &MemoryError) -> u32 {
    tracing::debug!(call, %error, "memory call refused");
    win32_of(error)
}

/// `XMemAlloc` attributes, the fields this crate reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Attributes {
    /// The alignment, in bytes: a power of two, at least 16.
    alignment: u64,
    /// The memory type: 0 is the CPU heap, the rest graphics memory.
    memory_type: u64,
    /// Whether the address must fit in 32 bits.
    below_4gib: bool,
}

impl Attributes {
    /// The alignment as log2, 5 bits at bit 24.
    const ALIGNMENT_SHIFT: u64 = 24;
    /// The memory type, 4 bits at bit 29.
    const MEMORY_TYPE_SHIFT: u64 = 29;
    /// Bit 33: a 32-bit address.
    const BELOW_4GIB: u64 = 1 << 33;

    fn of(raw: u64) -> Self {
        let log2 = (raw >> Self::ALIGNMENT_SHIFT & 0x1f).max(4);
        Self {
            alignment: 1 << log2,
            memory_type: raw >> Self::MEMORY_TYPE_SHIFT & 0xf,
            below_4gib: raw & Self::BELOW_4GIB != 0,
        }
    }

    /// Whether the memory is CPU heap memory.
    fn on_heap(self) -> bool {
        self.memory_type == 0 && !self.below_4gib
    }

    fn placement(self) -> Placement {
        if self.below_4gib {
            Placement::Below4GiB
        } else {
            Placement::Anywhere
        }
    }
}
