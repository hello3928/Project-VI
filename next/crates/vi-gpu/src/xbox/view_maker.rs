//! The view maker of the device's descriptor caches: a console view's
//! address resolved to the title resource that holds it, and a host view
//! of that resource's host home.
//!
//! A buffer view finds its buffer by address in the device's resource
//! table and views its host home from the view's offset in it: raw views
//! as 32-bit words, structured views by their stride, as a shader resource
//! view or, for a program that writes it, an unordered access view. A
//! view whose offset in its home is not a whole number of elements, or
//! that runs past its buffer, gets a null view. Image views find their
//! texture's host texture (`crate::texture`). Memory no resource holds
//! and null views get a null view. The slot names the resource it reads,
//! so the cache retires it when the resource dies.
//!
//! The maker runs with no lock of the caches held (`crate::xbox::bind`);
//! it takes the resource table's lock only to look the address up.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV, D3D12_TEX2D_UAV, D3D12_UAV_DIMENSION_TEXTURE2D,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12Device,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

use crate::descriptor::host::{buffer_bytes, buffer_srv_desc, buffer_uav_desc};
use crate::descriptor::{Access, BufferView, ConsoleView, ImageView, ResourceId, ViewMaker};
use crate::error::Result;
use crate::xbox::gpu::Gpu;
use crate::xbox::image_views;

/// Resolves console views against the device's resources.
pub(crate) struct TitleViews<'a> {
    gpu: &'a Gpu,
    access: Access,
}

impl<'a> TitleViews<'a> {
    /// A maker over `gpu`'s resources, of views for `access`.
    pub(crate) fn new(gpu: &'a Gpu, access: Access) -> Self {
        Self { gpu, access }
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
        let resource = host.resource();
        match self.access {
            Access::Read => {
                let mut srv = buffer_srv_desc(view)?;
                srv.Anonymous.Buffer.FirstElement = first / element;
                // SAFETY: a view of a live host buffer, inside it (checked),
                // into a claimed slot of the cache's live heap.
                unsafe { device.CreateShaderResourceView(resource, Some(&raw const srv), dest) };
            }
            Access::Write => {
                let mut uav = buffer_uav_desc(view)?;
                uav.Anonymous.Buffer.FirstElement = first / element;
                // SAFETY: as above, an unordered access view of a buffer
                // made to allow it.
                unsafe {
                    device.CreateUnorderedAccessView(
                        resource,
                        None::<&ID3D12Resource>,
                        Some(&raw const uav),
                        dest,
                    );
                }
            }
        }
        Some(key.id)
    }
}

impl TitleViews<'_> {
    /// The host view of image view `view`, if a texture starts at its
    /// address.
    fn image(
        &self,
        device: &ID3D12Device,
        view: &ImageView,
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Option<ResourceId> {
        let (key, offset) = self.gpu.resources().at_address(view.base)?;
        let texture = self.gpu.resources().texture(key).filter(|_| offset == 0)?;
        match self.access {
            Access::Read => {
                let srv = image_views::srv(view, &texture);
                // SAFETY: a view of a live host texture, in its shape, into
                // a claimed slot of the cache's live heap.
                unsafe {
                    device.CreateShaderResourceView(texture.resource(), Some(&raw const srv), dest);
                }
            }
            Access::Write => {
                if texture.desc().Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
                    return None;
                }
                let uav = image_views::uav(view, &texture);
                // SAFETY: as above, on a texture made to allow it.
                unsafe {
                    device.CreateUnorderedAccessView(
                        texture.resource(),
                        None::<&ID3D12Resource>,
                        Some(&raw const uav),
                        dest,
                    );
                }
            }
        }
        Some(key.id)
    }
}

/// A null 2D texture view at `dest`, of the kind `access` needs.
pub(crate) fn null_view(device: &ID3D12Device, access: Access, dest: D3D12_CPU_DESCRIPTOR_HANDLE) {
    match access {
        Access::Read => {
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
            // SAFETY: a null view into a claimed slot of the cache's heap.
            unsafe { device.CreateShaderResourceView(None, Some(&raw const null), dest) };
        }
        Access::Write => {
            let null = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV::default(),
                },
            };
            // SAFETY: as above.
            unsafe {
                device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&raw const null),
                    dest,
                );
            }
        }
    }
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
            ConsoleView::Image(i) => self.image(device, i, dest),
            ConsoleView::Null => None,
        };
        if made.is_none() {
            null_view(device, self.access, dest);
        }
        Ok(made)
    }
}
