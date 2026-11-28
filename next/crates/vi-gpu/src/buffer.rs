//! Host buffers that stand for title buffer memory on the GPU: the one
//! seam between title memory and what host commands read.
//!
//! The design is that the GPU reads the title's own memory, through
//! section heaps (`docs/architecture.md`, "The central decision"). Those
//! stay closed until their commit leak is understood, so for now a title
//! buffer gets a [`HostBuffer`]: a buffer of the same size in a custom
//! heap of system memory (write-back, L0, which shaders may read and
//! write, the way they would a section), mapped once, into which
//! [`HostBuffer::copy_in`] copies the title's bytes before a submission
//! that reads them. Everything above this module names a buffer by its
//! [`HostBuffer`] and calls `copy_in`; when section heaps open, `copy_in`
//! becomes a no-op on a buffer placed in the title's section, and nothing
//! else changes.
//!
//! What this does not do: copy GPU writes back to title memory. A title
//! buffer a shader writes is seen by later GPU work, not by the CPU, until
//! the zero-copy home replaces this one.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use crate::error::{GpuError, Result};

/// The largest title buffer given a host copy (D3D12's buffer limit on
/// every tier is higher; this bounds what one buffer can cost).
pub const MAX_HOST_BUFFER_BYTES: u64 = 1 << 32;

/// The host home of one title buffer.
#[derive(Debug)]
pub struct HostBuffer {
    resource: ID3D12Resource,
    /// The host mapping's first byte, as an address.
    mapped: usize,
    /// The title memory's first byte, as an address.
    title: usize,
    bytes: usize,
}

// SAFETY: the resource is a free-threaded COM object; the two addresses
// name memory that lives as long as the value (the mapping) or as its
// owner promised (the title memory), and copies through them are plain
// byte copies a caller may make from any thread.
unsafe impl Send for HostBuffer {}
// SAFETY: as above; no method mutates the struct.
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
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // SAFETY: unmaps the mapping `new` made; nothing reads it after.
        unsafe { self.resource.Unmap(0, None) };
    }
}

/// A buffer of `bytes` on a custom heap of write-back system memory that
/// shaders may write.
fn make(device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource> {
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
