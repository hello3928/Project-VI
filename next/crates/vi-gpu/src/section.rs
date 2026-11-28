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
//! because `vi-memory`'s heap objects belong to its own device. A mapping
//! is opened once, while some title buffer in it lives: [`SectionHeaps`]
//! counts the buffers that use each and forgets the heap when the last
//! goes (lists in flight keep it through their own references), so memory
//! the title frees and maps again is opened afresh. No lock is held while
//! D3D12 opens a heap or places a buffer.
//!
//! What this does not do: open memory that is not committed (reserved
//! sections, or a buffer that spans two mappings), or a mapping larger
//! than a heap may be ([`MAX_SECTION_HEAP_BYTES`]). Those buffers get a
//! copied home (`crate::buffer`).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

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

/// A mapping of title memory opened as a heap, and the buffer over all of
/// it.
#[derive(Debug)]
pub struct SectionBuffer {
    // The buffer is released before the heap it is placed in.
    buffer: ID3D12Resource,
    heap: ID3D12Heap,
    base: u64,
    bytes: u64,
    gpu: u64,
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
        })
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
    /// already, counted once more; never opens one. Give it back with
    /// [`SectionHeaps::release`].
    #[must_use]
    pub fn use_existing(&self, at: u64, len: u64) -> Option<Arc<SectionBuffer>> {
        let (base, bytes) = mapping(at, len).ok()?;
        self.use_open(base, bytes)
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
