//! The writable twin of a depth texture the title also writes through
//! unordered access views.
//!
//! The console makes depth textures that shaders write (Grand Theft Auto
//! VI asks for 312, 16-bit shadow maps of one to six slices); D3D12 makes
//! no depth texture that takes unordered access, in any format. Such a
//! texture keeps its depth texture, for depth views and reads, and gets a
//! colour twin of the same shape in the depth plane's colour format
//! (16-bit `UNORM` for 16-bit depth, 32-bit float for 32-bit float depth),
//! which its unordered access views write. The twin is made at the first
//! such view, so textures never written that way cost nothing.
//!
//! **Keeping them the same.** Which side holds the newer contents is
//! noted as lists record their uses (`crate::xbox::textures`): a write
//! through the twin makes it newer; a depth use after one copies it back
//! first, and a twin use after a depth write copies the depth plane in
//! first. A copy goes through a buffer of the twin's own (texture to
//! buffer to texture: D3D12 copies no depth texture into a colour one
//! directly) and leaves both textures in the states it found them in.
//!
//! **Not done.** The order is the order lists record their uses, not the
//! order the GPU runs them; lists recorded on several threads that use
//! one such texture both ways may copy in the wrong order. Stencil planes
//! are not twinned, and 24-bit depth gets no twin (no colour format holds
//! its plane's bits as shaders read them).

use std::sync::atomic::{AtomicU8, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::MAX_SUBRESOURCES;
use crate::error::{GpuError, Result};

/// Neither side was written since they were last the same.
const SAME: u8 = 0;
/// The depth texture holds the newer contents.
const DEPTH_NEWER: u8 = 1;
/// The twin holds the newer contents.
const TWIN_NEWER: u8 = 2;

/// Typeless depth resource formats and the colour format of their depth
/// plane: 16-bit, 32-bit float, 32-bit float with stencil.
const TWIN_FORMATS: [(u32, u32); 3] = [(53, 56), (39, 41), (19, 41)];

/// The colour format a twin of a depth texture made in typeless format
/// `format` takes; `None` when it gets no twin.
#[must_use]
pub fn twin_format(format: u32) -> Option<u32> {
    TWIN_FORMATS.iter().find(|t| t.0 == format).map(|t| t.1)
}

/// A depth texture's colour twin, its copy buffer, and which side is
/// newer.
#[derive(Debug)]
pub struct DepthTwin {
    texture: ID3D12Resource,
    format: DXGI_FORMAT,
    buffer: ID3D12Resource,
    /// The depth plane's footprints in `buffer`, one per subresource (mip
    /// by mip within each slice), as the twin lays them out.
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    newer: AtomicU8,
}

impl DepthTwin {
    /// The twin of the depth texture described by `depth` (its format
    /// typeless) on `device`.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for a format with no twin or past
    /// [`MAX_SUBRESOURCES`]; [`GpuError::Call`] when D3D12 refuses one.
    pub fn new(device: &ID3D12Device, depth: &D3D12_RESOURCE_DESC) -> Result<Self> {
        let resource_format = u32::try_from(depth.Format.0).unwrap_or(0);
        let format = twin_format(resource_format).ok_or(GpuError::OutOfRange {
            what: "depth format with a writable twin",
            value: u64::from(resource_format),
            bound: 0,
        })?;
        let desc = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT(format.cast_signed()),
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..*depth
        };
        let count = usize::from(desc.MipLevels.max(1)) * usize::from(desc.DepthOrArraySize.max(1));
        if count > MAX_SUBRESOURCES {
            return Err(GpuError::OutOfRange {
                what: "depth twin subresources",
                value: count as u64,
                bound: MAX_SUBRESOURCES as u64 + 1,
            });
        }
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count];
        let mut total = 0u64;
        // SAFETY: fills `count` footprints of a description on a live
        // device into a vector of that many.
        unsafe {
            device.GetCopyableFootprints(
                &raw const desc,
                0,
                u32::try_from(count).unwrap_or(0),
                0,
                Some(footprints.as_mut_ptr()),
                None,
                None,
                Some(&raw mut total),
            );
        }
        Ok(Self {
            texture: committed(device, &desc, "CreateCommittedResource(depth twin)")?,
            format: desc.Format,
            buffer: committed(
                device,
                &buffer_desc(total),
                "CreateCommittedResource(twin copies)",
            )?,
            footprints,
            newer: AtomicU8::new(SAME),
        })
    }

    /// The colour texture unordered access views write.
    #[must_use]
    pub fn resource(&self) -> &ID3D12Resource {
        &self.texture
    }

    /// Its format.
    #[must_use]
    pub fn format(&self) -> DXGI_FORMAT {
        self.format
    }

    /// Makes `depth` (in state `depth_state`) hold the newer contents
    /// before a use of it, recording on `list` the copy from the twin (in
    /// `twin_state`) if the twin is newer; `writes` says whether the use
    /// writes it.
    pub fn before_depth_use(
        &self,
        list: &ID3D12GraphicsCommandList,
        depth: &ID3D12Resource,
        states: (D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES),
        writes: bool,
    ) {
        if self.newer.load(Ordering::Acquire) == TWIN_NEWER {
            self.copy(list, (&self.texture, states.1), (depth, states.0));
        }
        self.newer
            .store(if writes { DEPTH_NEWER } else { SAME }, Ordering::Release);
    }

    /// Makes the twin hold the newer contents before a write through it,
    /// recording the copy from `depth` if the depth texture is newer.
    pub fn before_twin_write(
        &self,
        list: &ID3D12GraphicsCommandList,
        depth: &ID3D12Resource,
        states: (D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES),
    ) {
        if self.newer.load(Ordering::Acquire) == DEPTH_NEWER {
            self.copy(list, (depth, states.0), (&self.texture, states.1));
        }
        self.newer.store(TWIN_NEWER, Ordering::Release);
    }

    /// Records the copy of every subresource of `from` into `to` through
    /// the buffer, each texture given with the state it is in, and left
    /// in it.
    fn copy(
        &self,
        list: &ID3D12GraphicsCommandList,
        from: (&ID3D12Resource, D3D12_RESOURCE_STATES),
        to: (&ID3D12Resource, D3D12_RESOURCE_STATES),
    ) {
        let moved = |r: &ID3D12Resource, a, b| {
            if a != b {
                crate::xbox::textures::record(
                    list,
                    crate::xbox::textures::resource_transition(r, a, b),
                );
            }
        };
        moved(from.0, from.1, D3D12_RESOURCE_STATE_COPY_SOURCE);
        moved(
            &self.buffer,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        for (index, footprint) in self.footprints.iter().enumerate() {
            region(
                list,
                (&self.buffer, None, Some(footprint)),
                (from.0, Some(index), None),
            );
        }
        moved(from.0, D3D12_RESOURCE_STATE_COPY_SOURCE, from.1);
        moved(
            &self.buffer,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        moved(to.0, to.1, D3D12_RESOURCE_STATE_COPY_DEST);
        for (index, footprint) in self.footprints.iter().enumerate() {
            region(
                list,
                (to.0, Some(index), None),
                (&self.buffer, None, Some(footprint)),
            );
        }
        moved(to.0, D3D12_RESOURCE_STATE_COPY_DEST, to.1);
        moved(
            &self.buffer,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
    }
}

/// A copy location: a resource, and either a subresource index or a
/// footprint in a buffer.
type Place<'a> = (
    &'a ID3D12Resource,
    Option<usize>,
    Option<&'a D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
);

/// The D3D12 copy location of `place`.
fn location(place: Place<'_>) -> D3D12_TEXTURE_COPY_LOCATION {
    let (resource, index, footprint) = place;
    let resource = core::mem::ManuallyDrop::new(Some(resource.clone()));
    match footprint {
        Some(f) => D3D12_TEXTURE_COPY_LOCATION {
            pResource: resource,
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *f,
            },
        },
        None => D3D12_TEXTURE_COPY_LOCATION {
            pResource: resource,
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index.and_then(|i| u32::try_from(i).ok()).unwrap_or(0),
            },
        },
    }
}

/// Records the copy of `from` into `to` on `list`.
fn region(list: &ID3D12GraphicsCommandList, to: Place<'_>, from: Place<'_>) {
    let (to, from) = (location(to), location(from));
    // SAFETY: a copy between live resources in the copy states, of one
    // subresource and a footprint of its shape, on an open list.
    unsafe { list.CopyTextureRegion(&raw const to, 0, 0, 0, &raw const from, None) };
    drop(core::mem::ManuallyDrop::into_inner(to.pResource));
    drop(core::mem::ManuallyDrop::into_inner(from.pResource));
}

/// A buffer of `bytes` with no other use.
fn buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(1),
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
    }
}

/// A committed video-memory resource of `desc`, named `call` when D3D12
/// refuses it.
fn committed(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    call: &'static str,
) -> Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a committed resource on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const *desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &raw mut made,
        )
    }
    .map_err(|e| GpuError::call(call, &e))?;
    made.ok_or(GpuError::Call { call, hresult: 0 })
}
