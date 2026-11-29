//! Where a title buffer lives on the host GPU: the one seam between title
//! memory and what host commands read ([`BufferHome`]).
//!
//! A title buffer's home is the title's own memory: the mapping that holds
//! it opened as a heap, at the buffer's offset ([`crate::section`]). The
//! GPU reads and writes the bytes the CPU sees; nothing is copied.
//!
//! A buffer in the title's physical pages, one view per page, opens as no
//! heap; its pages are opened in runs instead, a heap per run of
//! consecutive pages of one section, with a copy for ranges no run holds
//! whole (`crate::paged`).
//!
//! Where neither can be, the buffer gets a [`HostBuffer`] instead: a buffer of the same size in a
//! custom heap of system memory (write-back, L0, which shaders may read
//! and write, the way they would a section), mapped once, into which
//! [`HostBuffer::copy_in`] copies the title's bytes before a submission
//! that reads them. What this fallback does not do: copy GPU writes back
//! to title memory; a shader's writes are seen by later GPU work, not by
//! the CPU.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use crate::error::{GpuError, Result};
use crate::paged::{PagedBuffer, Placed};
use crate::section::SectionBuffer;

/// The largest title buffer given a host copy (D3D12's buffer limit on
/// every tier is higher; this bounds what one buffer can cost).
pub const MAX_HOST_BUFFER_BYTES: u64 = 1 << 32;

/// Where a title buffer lives on the host GPU.
#[derive(Clone, Debug)]
pub enum BufferHome {
    /// In the title's memory, opened as a heap: `offset` is the buffer's
    /// first byte in the section buffer.
    Section {
        /// The mapping holding the buffer.
        buffer: Arc<SectionBuffer>,
        /// Where the title buffer starts in it.
        offset: u64,
        /// The title buffer's size.
        bytes: u64,
    },
    /// A copy, filled before each submission that uses it.
    Copied(Arc<HostBuffer>),
    /// In the title's physical pages, a heap per run of them, with a copy
    /// for what no run holds whole (`crate::paged`).
    Paged(Arc<PagedBuffer>),
}

impl BufferHome {
    /// The host resource that holds the whole buffer, which commands name
    /// when they do not ask for a range ([`BufferHome::place`]): for a
    /// paged home its copy, which is used, and so copied in, from then on.
    #[must_use]
    pub fn resource(&self) -> &ID3D12Resource {
        match self {
            Self::Section { buffer, .. } => buffer.resource(),
            Self::Copied(host) => host.resource(),
            Self::Paged(paged) => paged.copy().resource(),
        }
    }

    /// The title buffer's first byte in [`BufferHome::resource`].
    #[must_use]
    pub fn offset(&self) -> u64 {
        match self {
            Self::Section { offset, .. } => *offset,
            Self::Copied(_) | Self::Paged(_) => 0,
        }
    }

    /// The title buffer's size.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        match self {
            Self::Section { bytes, .. } => *bytes,
            Self::Copied(host) => host.bytes(),
            Self::Paged(paged) => paged.bytes(),
        }
    }

    /// The host GPU address of byte `offset` of the title buffer in
    /// [`BufferHome::resource`] (for a paged home, its copy, used from
    /// then on).
    #[must_use]
    pub fn gpu_address(&self, offset: u64) -> u64 {
        match self {
            Self::Section {
                buffer,
                offset: start,
                ..
            } => buffer
                .gpu_address(buffer.base() + start + offset)
                .unwrap_or(0),
            Self::Copied(host) => host.gpu_address(offset),
            Self::Paged(paged) => paged.copy().gpu_address(offset),
        }
    }

    /// Where the title buffer's bytes `offset..offset + len` are on the
    /// host: for a paged home the run that holds them all, else its copy
    /// (used from then on); for the others, [`BufferHome::resource`].
    #[must_use]
    pub fn place(&self, offset: u64, len: u64) -> Placed<'_> {
        match self {
            Self::Paged(paged) => paged.place(offset, len),
            Self::Section { .. } | Self::Copied(_) => Placed {
                resource: self.resource(),
                offset: self.offset() + offset,
                gpu: self.gpu_address(offset),
                zero_copy: self.is_zero_copy(),
            },
        }
    }

    /// Whether the GPU reads the title's own bytes wherever it reads the
    /// buffer (no copy in). A paged home is not: a range across its runs
    /// is read from its copy.
    #[must_use]
    pub fn is_zero_copy(&self) -> bool {
        matches!(self, Self::Section { .. })
    }

    /// The copy a submission that uses the buffer fills first: a copied
    /// home's, or a paged home's once something uses it.
    #[must_use]
    pub fn copy_to_fill(&self) -> Option<&Arc<HostBuffer>> {
        match self {
            Self::Section { .. } => None,
            Self::Copied(host) => Some(host),
            Self::Paged(paged) => paged.used_copy(),
        }
    }

    /// Copies the title's bytes in, for a copied home or a paged home
    /// whose copy is used; the bytes copied (0 for the others, which need
    /// none).
    ///
    /// # Safety
    /// As [`HostBuffer::copy_in`]: the title memory is still alive.
    #[must_use]
    pub unsafe fn copy_in(&self) -> u64 {
        match self.copy_to_fill() {
            // SAFETY: promised by the caller.
            Some(host) => unsafe { host.copy_in(0, host.bytes()) },
            None => 0,
        }
    }
}

/// The host home of one title buffer.
#[derive(Debug)]
pub struct HostBuffer {
    resource: ID3D12Resource,
    /// The host mapping's first byte, as an address.
    mapped: usize,
    /// The title memory's first byte, as an address.
    title: usize,
    bytes: usize,
    /// The frame it was last copied in, plus one (0: never).
    copied_frame: AtomicU64,
    /// Where the next [`HostBuffer::sample_changes`] starts.
    sampled: AtomicUsize,
}

// SAFETY: the resource is a free-threaded COM object; the two addresses
// name memory that lives as long as the value (the mapping) or as its
// owner promised (the title memory), and copies through them are plain
// byte copies a caller may make from any thread.
unsafe impl Send for HostBuffer {}
// SAFETY: as above; the only fields methods change are atomics.
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    /// A host buffer of `bytes` for the title memory at `title`, mapped.
    /// Its contents are zero until the first [`HostBuffer::copy_in`].
    ///
    /// # Safety
    /// `title..title + bytes` is title memory that its owner keeps alive
    /// while it calls [`HostBuffer::copy_in`].
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for 0 bytes or more than
    /// [`MAX_HOST_BUFFER_BYTES`]; [`GpuError::Call`] when D3D12 refuses
    /// the buffer or its mapping.
    pub unsafe fn new(device: &ID3D12Device, title: usize, bytes: u64) -> Result<Self> {
        if bytes == 0 || bytes > MAX_HOST_BUFFER_BYTES {
            return Err(GpuError::OutOfRange {
                what: "host buffer bytes",
                value: bytes,
                bound: MAX_HOST_BUFFER_BYTES + 1,
            });
        }
        let size = usize::try_from(bytes).map_err(|_| GpuError::OutOfRange {
            what: "host buffer bytes",
            value: bytes,
            bound: MAX_HOST_BUFFER_BYTES + 1,
        })?;
        let resource = make(device, bytes)?;
        let mut mapped = core::ptr::null_mut();
        let nothing_read = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: maps subresource 0 of a live buffer on a CPU-visible
        // heap; it stays mapped until the resource is released.
        unsafe { resource.Map(0, Some(&raw const nothing_read), Some(&raw mut mapped)) }
            .map_err(|e| GpuError::call("Resource::Map", &e))?;
        Ok(Self {
            resource,
            mapped: mapped.expose_provenance(),
            title,
            bytes: size,
            copied_frame: AtomicU64::new(0),
            sampled: AtomicUsize::new(0),
        })
    }

    /// The host buffer, for views and commands.
    #[must_use]
    pub fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// Its size in bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes as u64
    }

    /// The title address it stands for.
    #[must_use]
    pub fn title_address(&self) -> u64 {
        self.title as u64
    }

    /// The host GPU address of title byte `offset` of the buffer.
    #[must_use]
    pub fn gpu_address(&self, offset: u64) -> u64 {
        // SAFETY: a plain query of a live buffer.
        let start = unsafe { self.resource.GetGPUVirtualAddress() };
        start + offset
    }

    /// Copies title bytes `offset..offset + len` into the host buffer, as
    /// far as they lie in it; the bytes copied. Called before the
    /// submission that reads them, never while the GPU may read the range
    /// for an earlier one with other contents (the title orders its own
    /// writes against its GPU work, as it must on the console).
    ///
    /// # Safety
    /// The title memory given to [`HostBuffer::new`] is still alive.
    #[must_use]
    pub unsafe fn copy_in(&self, offset: u64, len: u64) -> u64 {
        let Ok(start) = usize::try_from(offset) else {
            return 0;
        };
        let end = usize::try_from(offset.saturating_add(len))
            .unwrap_or(usize::MAX)
            .min(self.bytes);
        if start >= end {
            return 0;
        }
        let from: *const u8 = core::ptr::with_exposed_provenance(self.title + start);
        let to: *mut u8 = core::ptr::with_exposed_provenance_mut(self.mapped + start);
        // SAFETY: both ranges lie in their memory (checked against `bytes`;
        // the title memory alive as the caller promises, the mapping as
        // made), and a title allocation never overlaps a host mapping.
        unsafe { core::ptr::copy_nonoverlapping(from, to, end - start) };
        (end - start) as u64
    }

    /// Notes a copy in during frame `frame`; whether it was copied in
    /// already that frame.
    pub(crate) fn note_copied(&self, frame: u64) -> bool {
        let mark = frame.saturating_add(1);
        self.copied_frame.swap(mark, Ordering::Relaxed) == mark
    }

    /// Compares up to `budget` bytes of the title's with what the host
    /// buffer holds, from where the last sample ended (wrapping around), in
    /// [`CHANGE_CHUNK`] runs: the bytes compared, and those in runs that
    /// differ. Made before a copy in, it samples what the copy changes.
    ///
    /// # Safety
    /// As [`HostBuffer::copy_in`].
    #[must_use]
    pub(crate) unsafe fn sample_changes(&self, budget: usize) -> (u64, u64) {
        // `new` makes no buffer of 0 bytes.
        let start = self.sampled.load(Ordering::Relaxed) % self.bytes;
        let len = budget
            .next_multiple_of(CHANGE_CHUNK)
            .min(self.bytes - start);
        self.sampled
            .store((start + len) % self.bytes, Ordering::Relaxed);
        let from: *const u8 = core::ptr::with_exposed_provenance(self.title + start);
        let to: *const u8 = core::ptr::with_exposed_provenance(self.mapped + start);
        // SAFETY: `start + len <= bytes`, alive as for `copy_in`.
        let title = unsafe { core::slice::from_raw_parts(from, len) };
        // SAFETY: as above, in the mapping, which is only read here.
        let host = unsafe { core::slice::from_raw_parts(to, len) };
        let changed = title
            .chunks(CHANGE_CHUNK)
            .zip(host.chunks(CHANGE_CHUNK))
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a.len() as u64)
            .sum();
        (len as u64, changed)
    }
}

/// The run of bytes [`HostBuffer::sample_changes`] compares at once: the
/// page the system tracks writes by.
pub(crate) const CHANGE_CHUNK: usize = 4 << 10;

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // SAFETY: unmaps the mapping `new` made; nothing reads it after.
        unsafe { self.resource.Unmap(0, None) };
    }
}

/// A buffer of `bytes` on a custom heap of write-back system memory that
/// shaders may write.
pub(crate) fn make(device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    };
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
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: a committed buffer on a live device; every pointer outlives
    // the call. Buffers start in COMMON and are promoted on use.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &raw mut resource,
        )
    }
    .map_err(|e| GpuError::call("CreateCommittedResource", &e))?;
    resource.ok_or(GpuError::Call {
        call: "CreateCommittedResource",
        hresult: 0,
    })
}

#[cfg(test)]
#[path = "buffer_tests.rs"]
mod tests;
