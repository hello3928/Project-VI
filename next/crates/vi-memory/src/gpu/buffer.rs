//! GPU buffers and the section heaps they can be placed in. A section heap
//! is a view of a whole section opened as a D3D12 heap
//! (`ID3D12Device3::OpenExistingHeapFromAddress`): a buffer placed in it
//! is the section's own bytes, the ones every view of the section shows.
//! Opening the section itself (`OpenExistingHeapFromFileMapping`) keeps
//! its commit charged after release, past the process's end, until
//! Windows restarts; opening a view's address does not (`SPIKE.md`). The other kinds are ordinary committed buffers, for comparison
//! and for getting data in and out in tests.
//!
//! Every type here owns its D3D12 object (COM reference counting releases
//! it on drop); a placed buffer also holds its heap, and a heap its view
//! and its section, so nothing is released while something placed in it
//! lives.

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAGS,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Heap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use crate::error::{MemoryError, Result};
use crate::section::Section;
use crate::units::to_usize;

/// Where a buffer lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferKind {
    /// Video memory (`D3D12_HEAP_TYPE_DEFAULT`).
    Default,
    /// Write-combined system memory the CPU fills (`UPLOAD`).
    Upload,
    /// Cached system memory the CPU reads back (`READBACK`).
    Readback,
    /// Placed in a section heap: the title's memory.
    Section,
}

impl BufferKind {
    /// Its name in errors.
    fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Upload => "upload",
            Self::Readback => "readback",
            Self::Section => "section",
        }
    }
}

/// What D3D12 says about a section heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapInfo {
    /// Its size in bytes.
    pub size: u64,
    /// Its `D3D12_HEAP_FLAGS`.
    pub flags: i32,
    /// Its `D3D12_HEAP_TYPE`.
    pub heap_type: i32,
    /// Its `D3D12_CPU_PAGE_PROPERTY`.
    pub cpu_page_property: i32,
    /// Its `D3D12_MEMORY_POOL`.
    pub memory_pool: i32,
    /// Its alignment.
    pub alignment: u64,
}

/// A section opened as a D3D12 heap.
#[derive(Debug)]
pub struct SectionHeap {
    // Fields drop in order: the heap before the view it was opened from.
    heap: ID3D12Heap,
    view: HeapView,
    section: Arc<Section>,
    info: HeapInfo,
}

/// The view of a whole section a heap was opened from, unmapped on drop.
#[derive(Debug)]
pub(crate) struct HeapView {
    at: usize,
}

impl HeapView {
    /// Owns the view at `at`, which [`crate::os::map_view_anywhere`] made.
    pub(crate) fn new(at: usize) -> Self {
        Self { at }
    }

    /// The view's address.
    pub(crate) fn address(&self) -> usize {
        self.at
    }
}

impl Drop for HeapView {
    fn drop(&mut self) {
        if let Err(e) = crate::os::unmap_view(self.at, false) {
            tracing::warn!(error = %e, "a section heap's view was not unmapped");
        }
    }
}

impl SectionHeap {
    /// Wraps an opened heap with the view it was opened from and the
    /// section it shows.
    pub(crate) fn new(heap: ID3D12Heap, view: HeapView, section: Arc<Section>) -> Self {
        // SAFETY: reads the description of a live heap.
        let desc: D3D12_HEAP_DESC = unsafe { heap.GetDesc() };
        let info = HeapInfo {
            size: desc.SizeInBytes,
            flags: desc.Flags.0,
            heap_type: desc.Properties.Type.0,
            cpu_page_property: desc.Properties.CPUPageProperty.0,
            memory_pool: desc.Properties.MemoryPoolPreference.0,
            alignment: desc.Alignment,
        };
        Self {
            heap,
            view,
            section,
            info,
        }
    }

    /// What D3D12 says about it.
    #[must_use]
    pub fn info(&self) -> HeapInfo {
        self.info
    }

    /// The section it shows.
    #[must_use]
    pub fn section(&self) -> &Arc<Section> {
        &self.section
    }

    /// Where this process sees the heap's bytes: the view of the whole
    /// section it was opened from, mapped while the heap lives.
    #[must_use]
    pub fn cpu_address(&self) -> usize {
        self.view.address()
    }

    /// The heap object.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// The resource flags a buffer placed in it needs: cross-adapter when
    /// the heap is, and unordered access so shaders can write it.
    pub(crate) fn buffer_flags(&self) -> D3D12_RESOURCE_FLAGS {
        let mut flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if self.info.flags & D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0 != 0 {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
        }
        flags
    }
}

/// A GPU buffer and, when placed, the heap it is placed in.
#[derive(Debug)]
pub struct GpuBuffer {
    resource: ID3D12Resource,
    size: u64,
    kind: BufferKind,
    _heap: Option<ID3D12Heap>,
}

impl GpuBuffer {
    /// Wraps a created buffer.
    pub(crate) fn new(
        resource: ID3D12Resource,
        size: u64,
        kind: BufferKind,
        heap: Option<&SectionHeap>,
    ) -> Self {
        Self {
            resource,
            size,
            kind,
            _heap: heap.map(|h| h.heap().clone()),
        }
    }

    /// Its size in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Where it lives.
    #[must_use]
    pub fn kind(&self) -> BufferKind {
        self.kind
    }

    /// Its GPU virtual address.
    #[must_use]
    pub fn gpu_address(&self) -> u64 {
        // SAFETY: reads the address of a live buffer.
        unsafe { self.resource.GetGPUVirtualAddress() }
    }

    /// The resource, for recording commands.
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// Copies `data` into an upload buffer at `offset`.
    ///
    /// # Errors
    /// [`MemoryError::WrongBufferKind`] for other kinds, a range error, or
    /// the failing `Map`.
    pub fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.check_kind(BufferKind::Upload, "written by the CPU")?;
        let start = self.check_range(offset, data.len())?;
        let at = self
            .map(&D3D12_RANGE { Begin: 0, End: 0 })?
            .wrapping_add(start);
        // SAFETY: the mapping covers the whole buffer and `[start, start +
        // data.len())` is inside it (checked); upload memory is not
        // Rust-owned.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), at, data.len()) };
        let written = D3D12_RANGE {
            Begin: start,
            End: start + data.len(),
        };
        // SAFETY: unmaps the mapping made above.
        unsafe { self.resource.Unmap(0, Some(&raw const written)) };
        Ok(())
    }

    /// Copies a readback buffer's bytes at `offset` into `out`.
    ///
    /// # Errors
    /// As for [`GpuBuffer::write`], for kinds other than readback.
    pub fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.check_kind(BufferKind::Readback, "read by the CPU")?;
        let start = self.check_range(offset, out.len())?;
        let range = D3D12_RANGE {
            Begin: start,
            End: start + out.len(),
        };
        let at = self.map(&range)?.wrapping_add(start);
        // SAFETY: as in `write`, reading.
        unsafe { core::ptr::copy_nonoverlapping(at, out.as_mut_ptr(), out.len()) };
        let nothing = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: unmaps the mapping made above; the CPU wrote nothing.
        unsafe { self.resource.Unmap(0, Some(&raw const nothing)) };
        Ok(())
    }

    /// Maps the buffer, telling D3D12 the CPU reads `read`.
    fn map(&self, read: &D3D12_RANGE) -> Result<*mut u8> {
        let mut base = core::ptr::null_mut();
        // SAFETY: maps subresource 0 of a live CPU-visible buffer.
        unsafe {
            self.resource
                .Map(0, Some(core::ptr::from_ref(read)), Some(&raw mut base))
        }
        .map_err(|e| MemoryError::gpu("ID3D12Resource::Map", &e))?;
        Ok(base.cast::<u8>())
    }

    fn check_kind(&self, want: BufferKind, use_: &'static str) -> Result<()> {
        if self.kind == want {
            Ok(())
        } else {
            Err(MemoryError::WrongBufferKind {
                kind: self.kind.name(),
                use_,
            })
        }
    }

    fn check_range(&self, offset: u64, len: usize) -> Result<usize> {
        let len64 = u64::try_from(len).unwrap_or(u64::MAX);
        if offset.checked_add(len64).is_none_or(|end| end > self.size) {
            return Err(MemoryError::OutOfRange {
                what: "the buffer",
                start: offset,
                len: len64,
            });
        }
        to_usize(offset, "buffer offset")
    }
}

/// The description of a row-major buffer of `size` bytes.
pub(crate) fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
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
    }
}
