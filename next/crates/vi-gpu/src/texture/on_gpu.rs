//! A host texture uploaded by the GPU detiling pass (`crate::detile`):
//! the title's memory read where it lies, in a section opened as a heap,
//! detiled into a buffer of linear rows, and copied into the texture. The
//! CPU only hashes the bytes (for the change check), never detiles them.
//!
//! The caller finds the section, already open for a title buffer, and
//! keeps its placed buffer (which keeps the heap and the memory) until the
//! list has run (`crate::xbox::gpu::Gpu::upload_on_gpu`). A texture whose
//! memory is in no open section, or whose layout the pass cannot take, is
//! uploaded on the CPU as before.

use std::sync::atomic::Ordering;

use vi_formats::detile::DetileConstants;
use vi_formats::{Layout, LinearPitch, Subresource};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Resource, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::{HostTexture, MAX_SUBRESOURCES, copy};
use crate::detile::Detiler;
use crate::error::{GpuError, Result};
use crate::section::SectionBuffer;

impl HostTexture {
    /// Whether the GPU pass can detile it: an addressable layout under
    /// 4 GiB, in the title's own texel format (the pass does not widen
    /// texels, `crate::widen`).
    #[must_use]
    pub fn detiles_on_gpu(&self) -> bool {
        self.widening.is_none()
            && self
                .layout
                .as_ref()
                .is_some_and(|l| l.is_addressable() && u32::try_from(l.size()).is_ok())
    }

    /// Records its upload into `list` by the GPU pass `detiler`, reading
    /// its title memory in `section`, the host texture in the
    /// copy-destination state; `restore` is the compute root signature to
    /// set again after the pass. Returns the buffer of rows, which must
    /// live until the list has run; `None` when the pass cannot take it
    /// (the caller uploads it on the CPU).
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses the buffer of rows;
    /// [`GpuError::OutOfRange`] past [`super::MAX_UPLOAD_BYTES`] or
    /// [`MAX_SUBRESOURCES`].
    pub fn upload_on_gpu(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        detiler: &Detiler,
        section: &SectionBuffer,
        restore: Option<&ID3D12RootSignature>,
    ) -> Result<Option<ID3D12Resource>> {
        let Some(layout) = self.layout.as_ref().filter(|_| self.detiles_on_gpu()) else {
            return Ok(None);
        };
        let Some(source) = section.gpu_address(self.title).filter(|a| a % 4 == 0) else {
            return Ok(None);
        };
        let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); MAX_SUBRESOURCES];
        let (count, total) = self.footprints(device, layout, &mut footprints)?;
        let footprints = &footprints[..count];
        // Every subresource is checked before anything is recorded.
        if (0..count).any(|i| constants(layout, footprints, i).is_none()) {
            return Ok(None);
        }
        let rows = rows_buffer(device, total)?;
        let hash = self.title_hash();
        // SAFETY: a plain query of a live buffer.
        let destination = unsafe { rows.GetGPUVirtualAddress() };
        for c in (0..count).filter_map(|i| constants(layout, footprints, i)) {
            detiler.record(list, source, destination, &c, restore);
        }
        crate::xbox::textures::record(
            list,
            crate::xbox::textures::resource_transition(
                &rows,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
        );
        for (index, footprint) in footprints.iter().enumerate() {
            copy(list, &self.resource, &rows, index, footprint);
        }
        self.hash.store(hash, Ordering::Release);
        self.changed.store(false, Ordering::Release);
        Ok(Some(rows))
    }
}

/// The pass's constants for subresource `index` (D3D12 numbers them mip
/// by mip within each slice) at `footprints[index]`; `None` when the pass
/// cannot take it.
fn constants(
    layout: &Layout,
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    index: usize,
) -> Option<DetileConstants> {
    let f = footprints.get(index)?;
    let index = u32::try_from(index).ok()?;
    let mips = layout.desc().mips.max(1);
    let sub = Subresource {
        mip: index % mips,
        slice: index / mips,
    };
    let row = u64::from(f.Footprint.RowPitch);
    let pitch = LinearPitch {
        row,
        depth: row * u64::from(f.Footprint.Height),
    };
    layout.detile_constants(sub, f.Offset, pitch).ok()
}

/// A buffer of `bytes` in video memory that the pass writes rows into.
fn rows_buffer(device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource> {
    let _timed = crate::timing::STAGING.start();
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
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
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a committed buffer on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &raw mut buffer,
        )
    }
    .map_err(|e| GpuError::call("CreateCommittedResource(detiled rows)", &e))?;
    buffer.ok_or(GpuError::Call {
        call: "CreateCommittedResource(detiled rows)",
        hresult: 0,
    })
}
