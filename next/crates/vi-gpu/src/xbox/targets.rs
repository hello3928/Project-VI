//! Render target and depth views on the host, made where a command uses
//! them.
//!
//! The title's target views are records of a resource and a view
//! description in its own heaps (`crate::xbox::descriptor_heap`). A host
//! list reads a target descriptor when the command is recorded, not when
//! it runs, so a host view is needed only for the length of one call:
//! [`TargetHeaps`] is a ring of CPU descriptors that each call takes the
//! next few of, with an atomic counter and no lock. The ring holds
//! [`RING_VIEWS`] of each kind, far more than threads record at once.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RENDER_TARGET_VIEW_DESC_0,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RTV_DIMENSION_TEXTURE2DARRAY, D3D12_TEX2D_ARRAY_RTV, ID3D12DescriptorHeap, ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::error::{GpuError, Result};
use crate::texture::HostTexture;
use crate::xbox::descriptor_heap::{DEPTH_TAG, target_record};
use crate::xbox::formats;
use crate::xbox::gpu::Gpu;
use crate::xbox::resource;

/// Descriptors of each kind in the ring.
pub(crate) const RING_VIEWS: u32 = 4_096;

/// One kind's ring.
#[derive(Debug)]
struct Ring {
    /// Owns the descriptors `start` names.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    increment: usize,
    next: AtomicU32,
}

impl Ring {
    fn new(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE) -> Result<Self> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: RING_VIEWS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: a CPU descriptor heap on a live device.
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&raw const desc) }
            .map_err(|e| GpuError::call("CreateDescriptorHeap(targets)", &e))?;
        // SAFETY: plain queries of a live heap and device.
        let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        // SAFETY: as above.
        let increment = unsafe { device.GetDescriptorHandleIncrementSize(kind) };
        Ok(Self {
            _heap: heap,
            start,
            increment: usize::try_from(increment).unwrap_or(0),
            next: AtomicU32::new(0),
        })
    }

    /// The next descriptor.
    fn take(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let at = self.next.fetch_add(1, Ordering::Relaxed) % RING_VIEWS;
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + usize::try_from(at).unwrap_or(0) * self.increment,
        }
    }
}

/// The rings of render target and depth views.
#[derive(Debug)]
pub(crate) struct TargetHeaps {
    targets: Ring,
    depths: Ring,
}

impl TargetHeaps {
    /// The rings on `device`.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses a heap.
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        Ok(Self {
            targets: Ring::new(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV)?,
            depths: Ring::new(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV)?,
        })
    }
}

/// A target the title named by a view handle.
#[derive(Clone, Debug)]
pub(crate) struct Target {
    /// The host texture.
    pub(crate) texture: Arc<HostTexture>,
    /// Whether it is a depth view.
    pub(crate) depth: bool,
    /// The view description the title gave, as words.
    desc: Option<[u32; 6]>,
}

/// The target the title's view at `handle` names, if it names a live
/// texture of ours.
pub(crate) fn resolve(gpu: &Gpu, handle: u64) -> Option<Target> {
    let record = target_record(handle)?;
    let this: crate::xbox::object::This =
        core::ptr::with_exposed_provenance_mut(usize::try_from(record.resource).ok()?);
    if this.is_null() {
        return None;
    }
    // SAFETY: the record names a resource object the title holds while it
    // uses the view.
    let key = unsafe { resource::resource(this) }.key();
    let texture = gpu.resources().texture(key)?;
    let depth = record.tag == DEPTH_TAG;
    let allowed = if depth {
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    } else {
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
    };
    // A host texture made without the use (`crate::xbox::textures`)
    // takes no such view.
    if texture.desc().Flags.0 & allowed.0 == 0 {
        return None;
    }
    Some(Target {
        texture,
        depth,
        desc: (record.described != 0).then_some(record.desc),
    })
}

/// Writes a host view of `target` into the next descriptor of its ring;
/// the descriptor.
pub(crate) fn write(gpu: &Gpu, target: &Target) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    let rings = gpu.targets();
    let resource = target.texture.resource();
    if target.depth {
        let at = rings.depths.take();
        let desc = target.desc.map(|words| {
            // SAFETY: the words are a `D3D12_DEPTH_STENCIL_VIEW_DESC`, 24
            // bytes of plain data, as the title wrote them.
            let mut desc: D3D12_DEPTH_STENCIL_VIEW_DESC = unsafe { core::mem::transmute(words) };
            let format = u32::try_from(desc.Format.0).unwrap_or(0);
            desc.Format = DXGI_FORMAT(formats::depth_view_format(format).cast_signed());
            desc
        });
        let resource_format = u32::try_from(target.texture.desc().Format.0).unwrap_or(0);
        let whole = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT(formats::depth_view_format(resource_format).cast_signed()),
            ViewDimension: windows::Win32::Graphics::Direct3D12::D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let desc = desc.unwrap_or(whole);
        // SAFETY: a depth view of a live texture made to allow it into a
        // descriptor of our ring.
        unsafe {
            gpu.device()
                .CreateDepthStencilView(resource, Some(&raw const desc), at);
        }
        return at;
    }
    let at = rings.targets.take();
    let read = target.texture.read_format();
    let typeless = u32::try_from(target.texture.desc().Format.0).unwrap_or(0) != read;
    let desc = target.desc.map(|words| {
        // SAFETY: the words are a `D3D12_RENDER_TARGET_VIEW_DESC`, 24 bytes
        // of plain data, as the title wrote them.
        let mut desc: D3D12_RENDER_TARGET_VIEW_DESC = unsafe { core::mem::transmute(words) };
        let format = u32::try_from(desc.Format.0).unwrap_or(0);
        let host = match formats::target_format(format, &gpu.caps().textures) {
            // A typeless texture's view takes its read format.
            0 if typeless => read,
            host => host,
        };
        desc.Format = DXGI_FORMAT(host.cast_signed());
        desc
    });
    let desc = desc.or_else(|| typeless.then(|| whole_target(&target.texture, read)));
    let pointer = desc.as_ref().map(|d| &raw const *d);
    // SAFETY: a render target view of a live texture made to allow it into
    // a descriptor of our ring; a null description views it whole.
    unsafe { gpu.device().CreateRenderTargetView(resource, pointer, at) };
    at
}

/// A render target view of the first mip of every slice of `texture`, in
/// `format`: what a null description shows, for a typeless texture, whose
/// view needs a format.
fn whole_target(texture: &HostTexture, format: u32) -> D3D12_RENDER_TARGET_VIEW_DESC {
    D3D12_RENDER_TARGET_VIEW_DESC {
        Format: DXGI_FORMAT(format.cast_signed()),
        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
                MipSlice: 0,
                FirstArraySlice: 0,
                ArraySize: u32::from(texture.desc().DepthOrArraySize.max(1)),
                PlaneSlice: 0,
            },
        },
    }
}

const _: () = assert!(size_of::<D3D12_RENDER_TARGET_VIEW_DESC>() == 24);
const _: () = assert!(size_of::<D3D12_DEPTH_STENCIL_VIEW_DESC>() == 24);
