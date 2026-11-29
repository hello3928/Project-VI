//! A host texture uploaded by the GPU detiling pass (`crate::detile`):
//! the title's memory read where it lies, in a section opened as a heap,
//! detiled into linear rows in the rows pool (`super::upload_pool`), and
//! copied into the texture. The CPU neither detiles nor hashes the bytes
//! (`super::hasher` does, on its own thread).
//!
//! The caller finds the section, already open for a title buffer, and
//! keeps its placed buffer (which keeps the heap and the memory) until the
//! list has run (`crate::xbox::gpu::Gpu::upload_on_gpu`). A texture whose
//! memory is in no open section, whose layout the pass cannot take, or
//! that finds the rows pool full, is uploaded on the CPU.

use vi_formats::LinearPitch;
use vi_formats::detile::DetileConstants;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12RootSignature,
};

use super::upload_pool::{UploadKind, UploadPools};
use super::{HostTexture, MAX_SUBRESOURCES, copy, with_offset};
use crate::detile::Detiler;
use crate::error::Result;
use crate::section::SectionBuffer;
use crate::submit::Stamp;
use crate::xbox::textures::{record, resource_transition};

impl HostTexture {
    /// Whether the GPU pass can detile it: addressable planes within
    /// 4 GiB, in the title's own texel format (the pass does not widen
    /// texels, `crate::widen`).
    #[must_use]
    pub fn detiles_on_gpu(&self) -> bool {
        self.widening.is_none() && self.is_addressable() && u32::try_from(self.bytes).is_ok()
    }

    /// Records its upload into `list`, the list of the recording `stamp`
    /// names, by the GPU pass `detiler`, reading its title memory in
    /// `section`, the host texture in the copy-destination state, its
    /// rows in a lease of the rows pool of `pools`, held for the
    /// recording; `restore` is the compute root signature to set again
    /// after the pass. Whether it did: not when the pass cannot take it or
    /// the rows pool has no room (the caller uploads it on the CPU).
    ///
    /// # Errors
    /// [`crate::GpuError::OutOfRange`] past [`super::MAX_UPLOAD_BYTES`] or
    /// [`MAX_SUBRESOURCES`].
    pub fn upload_on_gpu(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        pass: &GpuPass<'_>,
        section: &SectionBuffer,
    ) -> Result<bool> {
        if !self.detiles_on_gpu() {
            return Ok(false);
        }
        let Some(source) = section.gpu_address(self.title).filter(|a| a % 4 == 0) else {
            return Ok(false);
        };
        let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); MAX_SUBRESOURCES];
        let (count, total) = self.footprints(device, &mut footprints)?;
        let footprints = &footprints[..count];
        // Every subresource is checked before anything is recorded.
        if (0..count).any(|i| self.constants(footprints, i).is_none()) {
            return Ok(false);
        }
        let Some(rows) = pass.pools.take(UploadKind::Rows, total) else {
            return Ok(false);
        };
        let rows_state = |before, after| {
            record(list, resource_transition(rows.resource(), before, after));
        };
        rows_state(
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        for (offset, c) in (0..count).filter_map(|i| self.constants(footprints, i)) {
            let destination = rows.gpu_address();
            pass.detiler
                .record(list, source + offset, destination, &c, pass.restore);
        }
        rows_state(
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        for (index, footprint) in footprints.iter().enumerate() {
            let at = with_offset(footprint, rows.offset());
            copy(list, &self.resource, rows.resource(), index, &at);
        }
        rows_state(
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        rows.hold(pass.stamp);
        self.mark_uploaded();
        Ok(true)
    }
}

/// What [`HostTexture::upload_on_gpu`] records with.
#[derive(Clone, Copy, Debug)]
pub struct GpuPass<'a> {
    /// The pass.
    pub detiler: &'a Detiler,
    /// The compute root signature set again after the pass.
    pub restore: Option<&'a ID3D12RootSignature>,
    /// The pools its rows are leased from.
    pub pools: &'a UploadPools,
    /// The recording's stamp, which holds the lease.
    pub stamp: Stamp,
}

impl HostTexture {
    /// The pass's constants for subresource `index` (D3D12's numbering,
    /// [`HostTexture::subresource`]) at `footprints[index]`, and the
    /// offset of its plane in the title texture, which the pass reads
    /// from; `None` when the pass cannot take it.
    fn constants(
        &self,
        footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
        index: usize,
    ) -> Option<(u64, DetileConstants)> {
        let f = footprints.get(index)?;
        let (layout, offset, sub, _) = self.subresource(index)?;
        let row = u64::from(f.Footprint.RowPitch);
        let pitch = LinearPitch {
            row,
            depth: row * u64::from(f.Footprint.Height),
        };
        let c = layout.detile_constants(sub, f.Offset, pitch).ok()?;
        offset.is_multiple_of(4).then_some((offset, c))
    }
}
