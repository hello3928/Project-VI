//! The view maker of the device's descriptor caches: a console view's
//! address resolved to the title resource that holds it, and a host view
//! of that resource's host home.
//!
//! A buffer view finds its buffer by address in the device's resource
//! table and views its host buffer from the view's offset in it: raw views
//! as 32-bit words, structured views by their stride; a view whose offset
//! is not a whole number of elements, or that runs past its buffer, gets
//! a null view. Image views, memory no resource holds, and null views get
//! a null view until textures have host homes. The slot names the
//! resource it reads, so the cache retires it when the resource dies.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV,
    ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

use crate::descriptor::host::{buffer_bytes, buffer_srv_desc};
use crate::descriptor::{BufferView, ConsoleView, ResourceId, ViewMaker};
use crate::error::Result;
use crate::xbox::gpu::Gpu;

/// Resolves console views against the device's resources.
pub(crate) struct TitleViews<'a> {
    gpu: &'a Gpu,
}

impl<'a> TitleViews<'a> {
    /// A maker over `gpu`'s resources.
    pub(crate) fn new(gpu: &'a Gpu) -> Self {
        Self { gpu }
    }

    /// The host view of buffer view `view`, if a buffer holds all of it.
    fn buffer(
        &self,
        device: &ID3D12Device,
        view: &BufferView,
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Option<ResourceId> {
        let (key, offset) = self.gpu.resources().at_address(view.base)?;
        let host = self.gpu.buffer(key)?;
        let mut srv = buffer_srv_desc(view)?;
        let element = if view.stride == 0 {
            4
        } else {
            u64::from(view.stride)
        };
        let end = offset.checked_add(buffer_bytes(view))?;
        let first = host.offset() + offset;
        if !first.is_multiple_of(element) || end > host.bytes() {
            return None;
        }
        srv.Anonymous.Buffer.FirstElement = first / element;
        // SAFETY: a view of a live host buffer into a slot of the cache's
        // live heap, which no submission in flight reads (the cache hands
        // out only such slots).
        unsafe { device.CreateShaderResourceView(host.resource(), Some(&raw const srv), dest) };
        Some(key.id)
    }
}

/// A null 2D texture view at `dest`.
fn null_view(device: &ID3D12Device, dest: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let null = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: 0x1688,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a null view into a slot of the cache's live heap.
    unsafe { device.CreateShaderResourceView(None, Some(&raw const null), dest) };
}

impl ViewMaker for TitleViews<'_> {
    fn make_view(
        &mut self,
        device: &ID3D12Device,
        view: &ConsoleView,
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<Option<ResourceId>> {
        let made = match view {
            ConsoleView::Buffer(b) => self.buffer(device, b, dest),
            ConsoleView::Image(_) | ConsoleView::Null => None,
        };
        if made.is_none() {
            null_view(device, dest);
        }
        Ok(made)
    }
}
