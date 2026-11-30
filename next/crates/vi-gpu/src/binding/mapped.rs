//! A buffer the CPU writes and the GPU reads in place: a custom heap of
//! write-back system memory (L0), mapped once for its whole life. The
//! binding tables (slot tables, the page table) and the user-data ring
//! live in such buffers: the CPU writes an entry, and the next submission
//! that reads it sees it, with nothing copied.
//!
//! Its words are `u32`s, read and written through `&self` with volatile
//! accesses: the GPU reads them concurrently, so no Rust reference to
//! the memory is ever handed out.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12Device, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use crate::error::{GpuError, Result};

/// The largest mapped buffer made (the page table's 17 MiB is the largest
/// user).
pub const MAX_MAPPED_BYTES: u64 = 64 << 20;

/// A mapped buffer of `u32` words.
#[derive(Debug)]
pub struct MappedBuffer {
    resource: ID3D12Resource,
    words: usize,
    /// The mapping's first byte, as an address.
    mapped: usize,
    gpu: u64,
}

// SAFETY: a free-threaded COM object and a mapping that lives as long as
// it; words are accessed with volatile reads and writes only.
unsafe impl Send for MappedBuffer {}
// SAFETY: as above.
unsafe impl Sync for MappedBuffer {}

impl MappedBuffer {
    /// A buffer of `words` words on `device`, every word `fill`.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for no words or more than
    /// [`MAX_MAPPED_BYTES`]; [`GpuError::Call`] when D3D12 refuses.
    pub fn new(device: &ID3D12Device, words: usize, fill: u32) -> Result<Self> {
        let bytes = (words as u64).saturating_mul(4);
        if words == 0 || bytes > MAX_MAPPED_BYTES {
            return Err(GpuError::OutOfRange {
                what: "mapped buffer bytes",
                value: bytes,
                bound: MAX_MAPPED_BYTES + 1,
            });
        }
        let resource = make(device, bytes)?;
        let mut mapped = core::ptr::null_mut();
        let nothing_read = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: maps subresource 0 of a live buffer on a CPU-visible
        // heap; it stays mapped until the resource is released.
        unsafe { resource.Map(0, Some(&raw const nothing_read), Some(&raw mut mapped)) }
            .map_err(|e| GpuError::call("Resource::Map", &e))?;
        // SAFETY: a plain query of a live buffer.
        let gpu = unsafe { resource.GetGPUVirtualAddress() };
        let buffer = Self {
            resource,
            words,
            mapped: mapped.expose_provenance(),
            gpu,
        };
        for at in 0..words {
            buffer.set(at, fill);
        }
        Ok(buffer)
    }

    /// The buffer.
    #[must_use]
    pub fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// Its GPU address.
    #[must_use]
    pub fn gpu_address(&self) -> u64 {
        self.gpu
    }

    /// How many words it has.
    #[must_use]
    pub fn words(&self) -> usize {
        self.words
    }

    /// Word `at`, or `None` past the end.
    #[must_use]
    pub fn get(&self, at: usize) -> Option<u32> {
        (at < self.words).then(|| {
            let word: *const u32 = core::ptr::with_exposed_provenance(self.mapped + at * 4);
            // SAFETY: `at` is inside the mapping (checked), which is
            // aligned to 64 KiB, so the word is aligned.
            unsafe { word.read_volatile() }
        })
    }

    /// Sets word `at` to `value`; nothing past the end.
    pub fn set(&self, at: usize, value: u32) {
        if at < self.words {
            let word: *mut u32 = core::ptr::with_exposed_provenance_mut(self.mapped + at * 4);
            // SAFETY: as in `get`; the GPU only reads these words.
            unsafe { word.write_volatile(value) };
        }
    }

    /// Writes `values` from word `at` on, as far as they fit.
    pub fn write(&self, at: usize, values: &[u32]) {
        let n = values.len().min(self.words.saturating_sub(at));
        for (i, &value) in values[..n].iter().enumerate() {
            self.set(at + i, value);
        }
    }
}

impl Drop for MappedBuffer {
    fn drop(&mut self) {
        // SAFETY: unmaps the mapping `new` made; nothing reads it after.
        unsafe { self.resource.Unmap(0, None) };
    }
}

/// A buffer of `bytes` on a custom heap of write-back system memory.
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
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: a committed buffer on a live device; every pointer outlives
    // the call.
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
