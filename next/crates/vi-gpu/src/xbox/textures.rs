//! Title textures on the host: their host textures, made with the
//! resource (`crate::texture`), and the states each list puts them in.
//!
//! **States.** Every host texture is in the common state between lists:
//! a list that uses one moves it to the state each use needs with an
//! explicit barrier ([`TextureStates::require`]) and moves every texture
//! it used back to common before it is submitted
//! ([`TextureStates::restore`]). Lists may then run in any order on any
//! queue. The title's own transition barriers are not needed and are not
//! followed. A list uses at most [`MAX_LIST_TEXTURES`]; past that a use is
//! refused (the command is dropped, logged).
//!
//! **Uploads.** A use first uploads the texture if its title memory may
//! have changed ([`crate::texture::HostTexture::check`]): by the GPU
//! detiling pass where it can (`crate::xbox::gpu::Gpu::upload_on_gpu`),
//! else on the CPU. What the upload went through is kept until the list
//! has run (`crate::xbox::gpu::Gpu::keep`).

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATES, D3D12_RESOURCE_TRANSITION_BARRIER,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use crate::error::{GpuError, Result};
use crate::submit::Stamp;
use crate::texture::HostTexture;
use crate::xbox::formats;
use crate::xbox::gpu::Gpu;
use crate::xbox::layout::{FLAG_DEPTH, FLAG_RENDER_TARGET, Footprint, ResourceDesc, mip_count};

/// The most textures one list uses.
pub(crate) const MAX_LIST_TEXTURES: usize = 256;

/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`, as the title numbers it.
const FLAG_UNORDERED: u32 = 4;

/// The host description of title texture `desc`.
pub(crate) fn host_desc(desc: &ResourceDesc) -> D3D12_RESOURCE_DESC {
    let depth = desc.flags & FLAG_DEPTH != 0;
    let mut flags = D3D12_RESOURCE_FLAGS(0);
    if depth {
        flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    } else {
        if desc.flags & FLAG_RENDER_TARGET != 0 {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        }
        if desc.flags & FLAG_UNORDERED != 0 {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        }
    }
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION(desc.dimension.cast_signed()),
        Alignment: 0,
        Width: desc.width,
        Height: desc.height,
        DepthOrArraySize: desc.depth_or_array_size.max(1),
        MipLevels: u16::try_from(mip_count(desc)).unwrap_or(1),
        Format: DXGI_FORMAT(formats::resource_format(desc.format, depth).cast_signed()),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: desc.sample_count.max(1),
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    }
}

/// The host texture of a new title texture `desc` of `footprint` at
/// `address`; `None` (logged) when D3D12 refuses it.
pub(crate) fn make_home(
    gpu: &Gpu,
    desc: &ResourceDesc,
    address: u64,
    footprint: &Footprint,
) -> Option<Arc<HostTexture>> {
    let host = host_desc(desc);
    match HostTexture::new(
        gpu.device(),
        &host,
        address,
        footprint.size,
        footprint.surface,
    ) {
        Ok(texture) => Some(Arc::new(texture)),
        Err(error) => {
            tracing::warn!(%error, ?desc, "a title texture got no host texture");
            None
        }
    }
}

/// A transition barrier of all of `resource` from `before` to `after`.
pub(crate) fn resource_transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: core::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: core::mem::ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
        ..Default::default()
    }
}

/// Records `barrier` on `list` and releases the reference it holds.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, barrier: D3D12_RESOURCE_BARRIER) {
    // SAFETY: a transition of a live texture between the states this
    // module tracks for it, on an open list.
    unsafe { list.ResourceBarrier(core::slice::from_ref(&barrier)) };
    // SAFETY: the union holds the transition this module wrote.
    let inner = unsafe { core::mem::ManuallyDrop::into_inner(barrier.Anonymous.Transition) };
    drop(core::mem::ManuallyDrop::into_inner(inner.pResource));
}

/// The states one list has put textures in.
#[derive(Debug, Default)]
pub(crate) struct TextureStates {
    held: Vec<(Arc<HostTexture>, D3D12_RESOURCE_STATES)>,
}

impl TextureStates {
    /// An empty table with room for [`MAX_LIST_TEXTURES`].
    pub(crate) fn new() -> Self {
        Self {
            held: Vec::with_capacity(MAX_LIST_TEXTURES),
        }
    }

    /// Moves `texture` to `state` on `list`, the list of the recording
    /// `stamp` names, uploading it first if its title memory changed. The
    /// texture is noted as used by the recording's list: once released,
    /// it is kept for that list (`crate::submit::reclaim`).
    ///
    /// # Errors
    /// [`GpuError::Full`] past [`MAX_LIST_TEXTURES`]; what an upload fails
    /// with.
    pub(crate) fn require(
        &mut self,
        gpu: &Gpu,
        list: &ID3D12GraphicsCommandList,
        stamp: Stamp,
        texture: &Arc<HostTexture>,
        state: D3D12_RESOURCE_STATES,
    ) -> Result<()> {
        texture.note_use(stamp.lists);
        let at = self.entry(texture)?;
        if texture.check(gpu.frame(), gpu.hash_budget()) {
            self.move_to(list, at, D3D12_RESOURCE_STATE_COPY_DEST);
            if !gpu.upload_on_gpu(list, stamp, texture)?
                && let Some(staging) = texture.upload(gpu.device(), list)?
            {
                gpu.keep(stamp, staging);
            }
        }
        self.move_to(list, at, state);
        Ok(())
    }

    /// The entry of `texture`, added in the common state if new.
    fn entry(&mut self, texture: &Arc<HostTexture>) -> Result<usize> {
        if let Some(at) = self.held.iter().position(|(t, _)| Arc::ptr_eq(t, texture)) {
            return Ok(at);
        }
        if self.held.len() >= MAX_LIST_TEXTURES {
            return Err(GpuError::Full {
                what: "the textures of one list",
                ceiling: MAX_LIST_TEXTURES as u64,
            });
        }
        self.held
            .push((Arc::clone(texture), D3D12_RESOURCE_STATE_COMMON));
        Ok(self.held.len() - 1)
    }

    /// Moves entry `at` to `state`.
    fn move_to(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        at: usize,
        state: D3D12_RESOURCE_STATES,
    ) {
        let (texture, now) = &mut self.held[at];
        if *now != state {
            record(list, resource_transition(texture.resource(), *now, state));
            *now = state;
        }
    }

    /// Moves every texture back to the common state on `list` and
    /// forgets them: the list is about to be submitted.
    pub(crate) fn restore(&mut self, list: &ID3D12GraphicsCommandList) {
        for at in 0..self.held.len() {
            self.move_to(list, at, D3D12_RESOURCE_STATE_COMMON);
        }
        self.held.clear();
    }

    /// Forgets every texture: the list was discarded.
    pub(crate) fn clear(&mut self) {
        self.held.clear();
    }
}
