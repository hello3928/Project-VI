//! Title memory opened as D3D12 heaps on the host device: the zero-copy
//! home of title buffers (`docs/architecture.md`, "The central decision").
//!
//! Title GPU memory is views of `vi-memory`'s committed sections, mapped
//! at the title's addresses. A mapping that holds a title buffer is
//! opened as a heap from its address (`OpenExistingHeapFromAddress`, the
//! call `vi-memory`'s spike measured: it gives the commit back on release
//! and makes the memory resident), and one buffer is placed over the whole
//! heap: a [`SectionBuffer`]. Every title buffer in that mapping is that
//! buffer at an offset, so the GPU reads and writes the bytes the CPU
//! sees, with no copy in or out.
//!
//! The mapping is found with `VirtualQuery` (`crate::os::mapping_of`),
//! because `vi-memory`'s heap objects belong to its own device. That walk
//! costs about as much as the mapping is large (tens of milliseconds for
//! a mapping of gigabytes), so memory that lies in a mapping open already
//! is found in the open table instead, asking the system nothing: while
//! a mapping is open its memory is not freed (below), so its extent
//! stays what it was when it was opened. A mapping
//! is opened once, while some title buffer in it lives: [`SectionHeaps`]
//! counts the buffers that use each and forgets the heap when the last
//! goes (lists in flight keep it through their own references), so memory
//! the title frees and maps again is opened afresh. No lock is held while
//! D3D12 opens a heap or places a buffer.
//!
//! Memory freed while a heap is open on it is not given back: its
//! section stays, with its commit. So title memory a heap may be open on
//! is freed through [`SectionHeaps::free_when_closed`]: the free waits on
//! the heap, and runs once the last reference to it is let go of, after
//! the heap is closed.
//!
//! What this does not do: open memory that is not committed (reserved
//! sections, or a buffer that spans two mappings), or a mapping larger
//! than a heap may be ([`MAX_SECTION_HEAP_BYTES`]). Those buffers get a
//! copied home (`crate::buffer`).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Device3,
    ID3D12Heap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use crate::error::{GpuError, Result};

/// The largest mapping opened as a heap: D3D12's heap limit on a view
/// (`vi-memory`'s `MAX_HEAP_BYTES`).
pub const MAX_SECTION_HEAP_BYTES: u64 = (4 << 30) - (64 << 10);

/// The most mappings open as heaps at once (`vi-memory` makes at most
/// 4,096 sections).
pub const MAX_SECTION_HEAPS: usize = 4_096;

/// The most heaps kept track of while they may be open: those open, and
/// those forgotten but still held for the GPU.
pub const MAX_ALIVE_HEAPS: usize = 2 * MAX_SECTION_HEAPS;

/// The most frees of title memory one mapping holds back.
pub const MAX_HELD_FREES: usize = 65_536;

/// What a mapping holds back until its heap is closed: frees of title
/// memory in it ([`SectionHeaps::free_when_closed`]), each a value whose
/// drop frees.
#[derive(Default)]
struct HeldFrees(Mutex<Vec<Box<dyn Send>>>);

impl core::fmt::Debug for HeldFrees {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let held = self.0.lock().unwrap_or_else(PoisonError::into_inner).len();
        f.debug_tuple("HeldFrees").field(&held).finish()
    }
}

/// A mapping of title memory opened as a heap, and the buffer over all of
/// it.
#[derive(Debug)]
pub struct SectionBuffer {
    // The buffer is released before the heap it is placed in, and the
    // heap before the memory under it is freed.
    buffer: ID3D12Resource,
    heap: ID3D12Heap,
    base: u64,
    bytes: u64,
    gpu: u64,
    held: HeldFrees,
}

// SAFETY: free-threaded COM objects and plain numbers.
unsafe impl Send for SectionBuffer {}
// SAFETY: as above; nothing mutates it.
unsafe impl Sync for SectionBuffer {}

impl SectionBuffer {
    /// The buffer over the whole mapping.
    #[must_use]
    pub fn resource(&self) -> &ID3D12Resource {
        &self.buffer
    }

    /// The heap the mapping was opened as.
    #[must_use]
    pub fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// The title address of its first byte.
    #[must_use]
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Its length in bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The offset of title address `at` in it, when `at..at + len` lies in
    /// it.
    #[must_use]
    pub fn offset_of(&self, at: u64, len: u64) -> Option<u64> {
        let offset = at.checked_sub(self.base)?;
        (offset.checked_add(len)? <= self.bytes).then_some(offset)
    }

    /// The host GPU address of title address `at`, if it lies in it.
    #[must_use]
    pub fn gpu_address(&self, at: u64) -> Option<u64> {
        Some(self.gpu + self.offset_of(at, 0)?)
    }
}

/// One open mapping and how many title buffers use it.
#[derive(Debug)]
struct Open {
    buffer: Arc<SectionBuffer>,
    users: u32,
}

/// The mappings open as heaps on one device.
#[derive(Debug)]
pub struct SectionHeaps {
    device: ID3D12Device3,
    open: Mutex<Vec<Option<Open>>>,
    /// Every heap made that may still be open: those the table forgot
    /// stay open while lists or released buffers' homes hold them.
    alive: Mutex<Vec<Weak<SectionBuffer>>>,
}

/// How many mappings are open and their bytes together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SectionCounts {
    /// Mappings open as heaps.
    pub heaps: u32,
    /// Their bytes together.
    pub bytes: u64,
    /// Title buffers placed in them.
    pub users: u32,
}

impl SectionHeaps {
    /// The table for `device`.
    ///
    /// # Errors
    /// [`GpuError::Call`] when the device has no `ID3D12Device3`.
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        let device = device
            .cast::<ID3D12Device3>()
            .map_err(|e| GpuError::call("QueryInterface(ID3D12Device3)", &e))?;
        let mut open = Vec::with_capacity(MAX_SECTION_HEAPS);
        open.resize_with(MAX_SECTION_HEAPS, || None);
        Ok(Self {
            device,
            open: Mutex::new(open),
            alive: Mutex::new(Vec::with_capacity(MAX_ALIVE_HEAPS)),
        })
    }

    /// Frees title memory `at..at + len` by dropping `free` once no heap
    /// is open on it: at once when none is, else when the last reference
    /// to the heap is let go of (the heap is closed first). Memory freed
    /// under an open heap is not given back to the system (the section
    /// stays, with its commit), so every free of memory a heap may be
    /// open on comes here.
    pub fn free_when_closed(&self, at: u64, len: u64, free: Box<dyn Send>) {
        let holder = {
            let mut alive = self.alive.lock().unwrap_or_else(PoisonError::into_inner);
            alive.retain(|w| w.strong_count() > 0);
            alive
                .iter()
                .filter_map(Weak::upgrade)
                .find(|b| b.offset_of(at, len).is_some())
        };
        let Some(holder) = holder else {
            drop(free);
            return;
        };
        let mut held = holder.held.0.lock().unwrap_or_else(PoisonError::into_inner);
        if held.len() >= MAX_HELD_FREES {
            drop(held);
            tracing::warn!(
                at,
                "too many frees held back by one heap; title memory freed under it"
            );
            drop(free);
            return;
        }
        held.push(free);
        drop(held);
        // The last reference may be this one: the heap closes, then the
        // memory is freed, here with no lock held.
        drop(holder);
    }

    /// Notes heap `made` as alive, for [`SectionHeaps::free_when_closed`].
    fn note_alive(&self, made: &Arc<SectionBuffer>) {
        let mut alive = self.alive.lock().unwrap_or_else(PoisonError::into_inner);
        if alive.len() >= MAX_ALIVE_HEAPS {
            alive.retain(|w| w.strong_count() > 0);
        }
        if alive.len() < MAX_ALIVE_HEAPS {
            alive.push(Arc::downgrade(made));
        } else {
            tracing::warn!("too many heaps alive; memory under one may be freed while it is open");
        }
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Option<Open>>> {
        self.open.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The open mapping holding title memory `at..at + len`, opened now if
    /// it is not (then the flag is true); counted as used once more. Give
    /// it back with [`SectionHeaps::release`].
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] when the memory is not one committed
    /// mapping of at most [`MAX_SECTION_HEAP_BYTES`]; [`GpuError::Full`]
    /// at [`MAX_SECTION_HEAPS`]; [`GpuError::Call`] when D3D12 refuses.
    pub fn open(&self, at: u64, len: u64) -> Result<(Arc<SectionBuffer>, bool)> {
        if let Some(found) = self.use_holding(at, len) {
            return Ok((found, false));
        }
        let (base, bytes) = mapping(at, len)?;
        if let Some(found) = self.use_open(base, bytes) {
            return Ok((found, false));
        }
        let made = Arc::new(self.make(base, bytes)?);
        let mut open = self.lock();
        if let Some(found) = use_in(&mut open, base, bytes) {
            drop(open);
            // Another thread opened it first; ours is released unlocked.
            drop(made);
            return Ok((found, false));
        }
        let Some(free) = open.iter_mut().find(|o| o.is_none()) else {
            drop(open);
            return Err(GpuError::Full {
                what: "the section heap table",
                ceiling: MAX_SECTION_HEAPS as u64,
            });
        };
        *free = Some(Open {
            buffer: Arc::clone(&made),
            users: 1,
        });
        drop(open);
        self.note_alive(&made);
        Ok((made, true))
    }

    /// One title buffer less uses `buffer`'s mapping; the last one makes
    /// the table forget it (lists in flight keep it alive themselves), and
    /// it is handed back, for the caller to drop with no lock held.
    #[must_use]
    pub fn release(&self, buffer: &Arc<SectionBuffer>) -> Option<Arc<SectionBuffer>> {
        let forgotten = {
            let mut open = self.lock();
            let entry = open
                .iter_mut()
                .find(|o| o.as_ref().is_some_and(|o| Arc::ptr_eq(&o.buffer, buffer)));
            match entry {
                Some(slot) => {
                    let last = slot.as_mut().is_some_and(|o| {
                        o.users = o.users.saturating_sub(1);
                        o.users == 0
                    });
                    if last { slot.take() } else { None }
                }
                None => None,
            }
        };
        forgotten.map(|o| o.buffer)
    }

    /// The open mappings, for the diagnostics line and tests.
    #[must_use]
    pub fn counts(&self) -> SectionCounts {
        let open = self.lock();
        open.iter()
            .flatten()
            .fold(SectionCounts::default(), |c, o| SectionCounts {
                heaps: c.heaps + 1,
                bytes: c.bytes + o.buffer.bytes,
                users: c.users + o.users,
            })
    }

    /// Calls `each` with every open mapping, under the table's lock: `each`
    /// must make no system or D3D12 call.
    pub fn for_each(&self, mut each: impl FnMut(&Arc<SectionBuffer>)) {
        for open in self.lock().iter().flatten() {
            each(&open.buffer);
        }
    }

    /// The mapping holding title memory `at..at + len` if it is open
    /// already, counted once more; never opens one, and asks the system
    /// nothing. Give it back with [`SectionHeaps::release`].
    #[must_use]
    pub fn use_existing(&self, at: u64, len: u64) -> Option<Arc<SectionBuffer>> {
        self.use_holding(at, len)
    }

    /// The open mapping that holds all of `at..at + len`, counted once
    /// more.
    fn use_holding(&self, at: u64, len: u64) -> Option<Arc<SectionBuffer>> {
        let mut open = self.lock();
        let entry = open
            .iter_mut()
            .flatten()
            .find(|o| o.buffer.offset_of(at, len).is_some())?;
        entry.users += 1;
        Some(Arc::clone(&entry.buffer))
    }

    /// The open mapping that holds all of title memory `at..at + len`, not
    /// counted as used: the caller's reference keeps its heap, and the
    /// memory under it, until let go of. Unlike
    /// [`SectionHeaps::use_existing`] it asks the system nothing (a lookup
    /// of the open table alone), so a draw may make it.
    #[must_use]
    pub fn holding(&self, at: u64, len: u64) -> Option<Arc<SectionBuffer>> {
        self.lock()
            .iter()
            .flatten()
            .find(|o| o.buffer.offset_of(at, len).is_some())
            .map(|o| Arc::clone(&o.buffer))
    }

    /// The open mapping at `base`, `bytes` long, counted once more.
    fn use_open(&self, base: u64, bytes: u64) -> Option<Arc<SectionBuffer>> {
        use_in(&mut self.lock(), base, bytes)
    }

    /// Opens the mapping at `base` as a heap and places a buffer over it.
    fn make(&self, base: u64, bytes: u64) -> Result<SectionBuffer> {
        let address: *const core::ffi::c_void =
            core::ptr::with_exposed_provenance(usize::try_from(base).unwrap_or(0));
        // SAFETY: `address` is the first byte of a committed mapping of this
        // process (`mapping`), which the title keeps mapped while a buffer
        // in it lives; the heap is released when the last does.
        let heap: ID3D12Heap = unsafe { self.device.OpenExistingHeapFromAddress(address) }
            .map_err(|e| GpuError::call("OpenExistingHeapFromAddress", &e))?;
        // SAFETY: reads the description of a live heap.
        let heap_desc = unsafe { heap.GetDesc() };
        let bytes = bytes.min(heap_desc.SizeInBytes);
        let mut flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if heap_desc.Flags.0 & D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0 != 0 {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: places a buffer at the start of a live heap, as large as
        // the heap; `desc` and `buffer` outlive the call. Buffers start in
        // COMMON and are promoted on use.
        unsafe {
            self.device.CreatePlacedResource(
                &heap,
                0,
                &raw const desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &raw mut buffer,
            )
        }
        .map_err(|e| GpuError::call("CreatePlacedResource", &e))?;
        let buffer = buffer.ok_or(GpuError::Call {
            call: "CreatePlacedResource",
            hresult: 0,
        })?;
        // SAFETY: a plain query of a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        tracing::debug!(base, bytes, "title memory opened as a heap");
        Ok(SectionBuffer {
            buffer,
            heap,
            base,
            bytes,
            gpu,
            held: HeldFrees::default(),
        })
    }
}

/// The entry for the mapping at `base`, `bytes` long, counted once more.
fn use_in(open: &mut [Option<Open>], base: u64, bytes: u64) -> Option<Arc<SectionBuffer>> {
    let entry = open
        .iter_mut()
        .flatten()
        .find(|o| o.buffer.base == base && o.buffer.bytes == bytes)?;
    entry.users += 1;
    Some(Arc::clone(&entry.buffer))
}

/// The committed mapping that holds all of `at..at + len`: its base and
/// length.
fn mapping(at: u64, len: u64) -> Result<(u64, u64)> {
    let _timed = crate::timing::SECTION_QUERY.start();
    let refused = GpuError::OutOfRange {
        what: "title memory opened as a heap",
        value: at,
        bound: at,
    };
    let start = usize::try_from(at).map_err(|_| refused.clone())?;
    let (base, bytes) = crate::os::mapping_of(start).ok_or(refused.clone())?;
    let (base, bytes) = (base as u64, bytes as u64);
    let end = at.checked_add(len).ok_or(refused.clone())?;
    if end > base + bytes || bytes > MAX_SECTION_HEAP_BYTES {
        return Err(refused);
    }
    Ok((base, bytes))
}

#[cfg(test)]
mod tests {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    use super::*;
    use crate::{AdapterChoice, HostDevice};

    /// Committed memory of our own, released on drop.
    struct Committed(usize);

    impl Drop for Committed {
        fn drop(&mut self) {
            let at: *mut core::ffi::c_void = core::ptr::with_exposed_provenance_mut(self.0);
            // SAFETY: memory this test reserved, released once.
            unsafe { VirtualFree(at, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn memory_in_an_open_mapping_is_found_in_the_table() {
        let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
            return;
        };
        let heaps = SectionHeaps::new(host.device()).expect("the table");
        let bytes: usize = 4 << 20;
        // SAFETY: a fresh allocation anywhere; no preconditions.
        let at = unsafe {
            VirtualAlloc(
                core::ptr::null(),
                bytes,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!at.is_null());
        let memory = Committed(at.expose_provenance());
        let base = memory.0 as u64;
        let Ok((opened, fresh)) = heaps.open(base + 4096, 4096) else {
            return;
        };
        assert!(fresh);
        assert_eq!((opened.base(), opened.bytes()), (base, bytes as u64));
        let found = heaps.use_existing(base + (1 << 20), 1 << 20).expect("open");
        assert!(Arc::ptr_eq(&found, &opened));
        let (again, fresh) = heaps.open(base + (2 << 20), 64).expect("open");
        assert!(!fresh && Arc::ptr_eq(&again, &opened));
        assert!(heaps.use_existing(base + bytes as u64 - 8, 16).is_none());
        assert_eq!(heaps.counts().users, 3);
        for buffer in [found, again, Arc::clone(&opened)] {
            drop(heaps.release(&buffer));
        }
        assert_eq!(heaps.counts().heaps, 0, "the last release forgets it");
        drop(opened);
        drop(memory);
    }
}

#[cfg(test)]
#[path = "section_tiles_tests.rs"]
mod tiles_tests;
