//! Host views of host textures for the console's image views (`T#`): the
//! dimension, mips and array slices the view shows, in the format of the
//! texture's resource (a depth texture's read format), with the view's
//! component selects.
//!
//! The view's own format is not used: the console's image formats that
//! DXGI shares with buffers map (`crate::descriptor::host::dxgi_format`),
//! but sRGB, block-compressed and depth formats do not yet, and nearly
//! every view a title makes shows its texture in the texture's format. A
//! view that reinterprets its texture shows it in the texture's format.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_TEX1D_ARRAY_UAV, D3D12_TEX3D_UAV,
    D3D12_UAV_DIMENSION_TEXTURE1DARRAY, D3D12_UAV_DIMENSION_TEXTURE3D,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION,
    D3D12_SRV_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE2DMS, D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
    D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURECUBE, D3D12_TEX1D_ARRAY_SRV,
    D3D12_TEX1D_SRV, D3D12_TEX2D_ARRAY_SRV, D3D12_TEX2D_ARRAY_UAV, D3D12_TEX2D_SRV,
    D3D12_TEX2DMS_ARRAY_SRV, D3D12_TEX3D_SRV, D3D12_TEXCUBE_SRV,
    D3D12_UAV_DIMENSION_TEXTURE2DARRAY, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_0,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::descriptor::host::component_mapping;
use crate::descriptor::{ImageKind, ImageView};
use crate::texture::HostTexture;

/// The format `texture`'s shader resource views read it in.
fn view_format(texture: &HostTexture) -> DXGI_FORMAT {
    DXGI_FORMAT(texture.read_format().cast_signed())
}

/// The mips and slices `view` shows of `texture`.
fn range(view: &ImageView, texture: &HostTexture) -> (u32, u32, u32, u32) {
    let mips = u32::from(texture.desc().MipLevels.max(1));
    let first = u32::from(view.base_level).min(mips - 1);
    let last = u32::from(view.last_level).clamp(first, mips - 1);
    let slices = u32::from(texture.desc().DepthOrArraySize.max(1));
    let base = view.base_array.min(slices - 1);
    let count = view.depth.clamp(base + 1, slices) - base;
    (first, last - first + 1, base, count)
}

/// A shader resource view of `texture` as `view` shows it.
pub(crate) fn srv(view: &ImageView, texture: &HostTexture) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let (dimension, union) = shape(view, range(view, texture));
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: view_format(texture),
        ViewDimension: dimension,
        Shader4ComponentMapping: component_mapping(view.swizzle),
        Anonymous: union,
    }
}

/// The dimension and fields of a view of `view`'s kind showing `range`
/// (first mip, mips, first slice, slices).
fn shape(
    view: &ImageView,
    (mip, mips, slice, slices): (u32, u32, u32, u32),
) -> (D3D12_SRV_DIMENSION, D3D12_SHADER_RESOURCE_VIEW_DESC_0) {
    match view.kind {
        ImageKind::Tex1d => (
            D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV {
                    MostDetailedMip: mip,
                    MipLevels: mips,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        ImageKind::Tex1dArray => (
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                    MostDetailedMip: mip,
                    MipLevels: mips,
                    FirstArraySlice: slice,
                    ArraySize: slices,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        ImageKind::Tex3d => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MostDetailedMip: mip,
                    MipLevels: mips,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        ImageKind::Cube => (
            D3D12_SRV_DIMENSION_TEXTURECUBE,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV {
                    MostDetailedMip: mip,
                    MipLevels: mips,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        ImageKind::Tex2dMsaa => (
            D3D12_SRV_DIMENSION_TEXTURE2DMS,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0::default(),
        ),
        ImageKind::Tex2dMsaaArray => (
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV {
                    FirstArraySlice: slice,
                    ArraySize: slices,
                },
            },
        ),
        ImageKind::Tex2d | ImageKind::Tex2dArray => {
            two_d(mip, mips, slice, slices, view.kind == ImageKind::Tex2dArray)
        }
    }
}

/// A 2D view, an array one when `array` or when it shows other slices
/// than the first alone.
fn two_d(
    mip: u32,
    mips: u32,
    slice: u32,
    slices: u32,
    array: bool,
) -> (D3D12_SRV_DIMENSION, D3D12_SHADER_RESOURCE_VIEW_DESC_0) {
    if !array && slice == 0 && slices == 1 {
        return (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: mip,
                    MipLevels: mips,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        );
    }
    (
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: mip,
                MipLevels: mips,
                FirstArraySlice: slice,
                ArraySize: slices,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    )
}

/// An unordered access view of `texture`'s first shown mip, of the
/// texture's own dimension, which D3D12 requires of a view: a 2D array
/// for a 2D texture (the shape a written image has on the console), a 3D
/// view of every depth slice for a 3D one, a 1D array for a 1D one. The
/// texture's resource dimension where it has no such view (a buffer).
pub(crate) fn uav(
    view: &ImageView,
    texture: &HostTexture,
) -> Result<D3D12_UNORDERED_ACCESS_VIEW_DESC, i32> {
    let (mip, _, slice, slices) = range(view, texture);
    let (dimension, union) = match texture.desc().Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => (
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                    MipSlice: mip,
                    FirstArraySlice: slice,
                    ArraySize: slices,
                    PlaneSlice: 0,
                },
            },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => (
            D3D12_UAV_DIMENSION_TEXTURE3D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV {
                    MipSlice: mip,
                    FirstWSlice: 0,
                    WSize: u32::MAX,
                },
            },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => (
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_UAV {
                    MipSlice: mip,
                    FirstArraySlice: slice,
                    ArraySize: slices,
                },
            },
        ),
        other => return Err(other.0),
    };
    Ok(D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT(texture.write_format().cast_signed()),
        ViewDimension: dimension,
        Anonymous: union,
    })
}

#[cfg(test)]
mod tests {
    use vi_formats::SwizzleMode;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_UNKNOWN,
        D3D12_UAV_DIMENSION, ID3D12DescriptorHeap, ID3D12Resource,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    use super::*;
    use crate::descriptor::{Channel, Format, Swizzle};
    use crate::{AdapterChoice, HostDevice};

    fn image(kind: ImageKind) -> ImageView {
        ImageView {
            base: 0x1_0000,
            format: Format(56),
            width: 16,
            height: 16,
            depth: 4,
            kind,
            base_level: 0,
            last_level: 0,
            swizzle: Swizzle([Channel::X, Channel::Y, Channel::Z, Channel::W]),
            tiling: SwizzleMode::Linear,
            base_array: 0,
            min_lod: 0,
            max_mip: 0,
            extra: [0; 3],
        }
    }

    fn texture(device: &HostDevice, dimension: D3D12_RESOURCE_DIMENSION) -> HostTexture {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: dimension,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 4,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        HostTexture::new(device.device(), &desc, 0x1_0000, 4096, None, None).unwrap()
    }

    #[test]
    fn a_written_image_is_viewed_in_its_textures_own_dimension() {
        let Ok(device) = HostDevice::new(AdapterChoice::Hardware) else {
            return;
        };
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            ..Default::default()
        };
        // SAFETY: a CPU-only heap on a live device.
        let heap: ID3D12DescriptorHeap =
            unsafe { device.device().CreateDescriptorHeap(&raw const heap_desc) }.unwrap();
        // SAFETY: the start of a live heap.
        let dest: D3D12_CPU_DESCRIPTOR_HANDLE =
            unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        // A 3D image as a program declaring RWTexture3D writes it: a 3D
        // view of every slice, where a 2D array view of a 3D texture is
        // one D3D12 refuses (and removes the device for).
        let cases: [(D3D12_RESOURCE_DIMENSION, ImageKind, D3D12_UAV_DIMENSION); 2] = [
            (
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                ImageKind::Tex2dArray,
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            ),
            (
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                ImageKind::Tex3d,
                D3D12_UAV_DIMENSION_TEXTURE3D,
            ),
        ];
        for (dimension, kind, want) in cases {
            let texture = texture(&device, dimension);
            let uav = uav(&image(kind), &texture).unwrap();
            assert_eq!(uav.ViewDimension, want);
            // SAFETY: a view of a live texture made to allow it, into a
            // live CPU-only heap.
            unsafe {
                device.device().CreateUnorderedAccessView(
                    texture.resource(),
                    None::<&ID3D12Resource>,
                    Some(&raw const uav),
                    dest,
                );
            }
        }
        assert!(device.removed_reason().is_none());
    }

    #[test]
    fn an_srgb_image_written_through_views_is_typeless_and_written_as_unorm() {
        let Ok(device) = HostDevice::new(AdapterChoice::Hardware) else {
            return;
        };
        // A title texture of R8G8B8A8_UNORM_SRGB with unordered access
        // (the title's flag 4): D3D12 removes the device for an sRGB
        // unordered access view.
        let title = crate::xbox::layout::ResourceDesc {
            dimension: 3,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 29,
            sample_count: 1,
            flags: 4,
            ..Default::default()
        };
        let all = crate::device::TextureFormats::ALL;
        let plan = crate::xbox::textures::host_desc(&title, &all);
        assert_eq!((plan.desc.Format.0, plan.views), (27, Some((29, 28))));
        let made = HostTexture::new(device.device(), &plan.desc, 0x1_0000, 1024, None, None);
        let texture = made.unwrap().with_view_formats(29, 28);
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 2,
            ..Default::default()
        };
        // SAFETY: a CPU-only heap on a live device.
        let heap: ID3D12DescriptorHeap =
            unsafe { device.device().CreateDescriptorHeap(&raw const heap_desc) }.unwrap();
        // SAFETY: the start of a live heap.
        let dest: D3D12_CPU_DESCRIPTOR_HANDLE =
            unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let (read, write) = (
            srv(&image(ImageKind::Tex2d), &texture),
            uav(&image(ImageKind::Tex2d), &texture).unwrap(),
        );
        assert_eq!((read.Format.0, write.Format.0), (29, 28));
        // SAFETY: a view of a live texture into a live CPU-only heap.
        unsafe {
            device.device().CreateShaderResourceView(
                texture.resource(),
                Some(&raw const read),
                dest,
            );
        }
        // SAFETY: a view of a live texture made to allow it, into a live
        // CPU-only heap.
        unsafe {
            device.device().CreateUnorderedAccessView(
                texture.resource(),
                None::<&ID3D12Resource>,
                Some(&raw const write),
                dest,
            );
        }
        assert!(device.removed_reason().is_none());
    }
}
