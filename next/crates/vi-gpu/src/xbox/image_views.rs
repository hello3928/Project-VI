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
use crate::xbox::formats;

/// The format `texture`'s views read it in.
fn view_format(texture: &HostTexture) -> DXGI_FORMAT {
    let resource = u32::try_from(texture.desc().Format.0).unwrap_or(0);
    DXGI_FORMAT(formats::read_view_format(resource).cast_signed())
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

/// An unordered access view of `texture`'s first shown mip, as a 2D array
/// (the shape a written image has on the console for 2D textures).
pub(crate) fn uav(view: &ImageView, texture: &HostTexture) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let (mip, _, slice, slices) = range(view, texture);
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: view_format(texture),
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                MipSlice: mip,
                FirstArraySlice: slice,
                ArraySize: slices,
                PlaneSlice: 0,
            },
        },
    }
}
