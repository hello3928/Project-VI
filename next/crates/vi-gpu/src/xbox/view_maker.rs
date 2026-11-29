//! The view maker of the device's descriptor caches: a console view's
//! address resolved to the title resource that holds it, and a host view
//! of that resource's host home.
//!
//! A buffer view finds its buffer by address in the device's resource
//! table and views its host home from the view's offset in it. A raw
//! view ([`Access::Write`]: programs read every raw buffer view as an
//! `RWByteAddressBuffer`) is a raw unordered access view of 32-bit words,
//! whatever stride its descriptor gives; a read view (a program that
//! samples what is a buffer) is raw when the stride is 0 and structured
//! by its stride otherwise. A
//! typed view ([`Access::TypedRead`], [`Access::TypedWrite`]) is of the
//! descriptor's format, an element of that format's size per record. A
//! view whose offset in its home is not a whole number of elements, or
//! that runs past its buffer, gets a null view. D3D12 removes the device
//! for a raw view whose first byte is not on a 16-byte boundary
//! ([`RAW_VIEW_ALIGN`]), so a raw view starts at its base rounded down to
//! one, and the program adds the base's low four bits to its offsets
//! (`next/docs/shader-abi.md`); where the host's copy of the base lies
//! another distance past a boundary than the title's base does, and for
//! a raw read view (whose program adds nothing), it gets a null view.
//! Image views find their
//! texture's host texture (`crate::texture`). Memory no resource holds
//! and null views get a null view. The slot names the resource it reads,
//! so the cache retires it when the resource dies.
//!
//! A typed view the host cannot make is refused, and the reference that
//! asked for it fails (counted by the binding): a format with no DXGI
//! format or not supported for the access (`crate::device::Caps`, typed
//! loads and stores for a written view), a stride other than the
//! format's size, or, for a written view, a swizzle other than the
//! format's own (an unordered access view has no component mapping).
//!
//! The maker runs with no lock of the caches held (`crate::xbox::bind`);
//! it takes the resource table's lock only to look the address up.

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV, D3D12_TEX2D_UAV, D3D12_UAV_DIMENSION_TEXTURE2D,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12Device,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT,
};

use crate::buffer::BufferHome;
use crate::descriptor::host::{
    buffer_bytes, buffer_srv_desc, buffer_uav_desc, component_mapping, dxgi_format, format_shape,
    plain_swizzle, typed_elements, typed_srv_desc, typed_uav_desc,
};
use crate::descriptor::{
    Access, BufferView, ConsoleView, ImageView, ResourceId, Swizzle, ViewMaker,
};
use crate::error::{GpuError, Result};
use crate::xbox::gpu::Gpu;
use crate::xbox::image_views;

/// The byte alignment D3D12 asks of a raw buffer view's first element:
/// a view description that breaks it is invalid, and the runtime removes
/// the device for it (`DXGI_ERROR_INVALID_CALL`), since view creation
/// returns nothing.
pub(crate) const RAW_VIEW_ALIGN: u64 = 16;

/// A raw buffer view whose first byte is off a [`RAW_VIEW_ALIGN`]
/// boundary of its home other than as its title base is got a null view.
static RAW_UNALIGNED: RateLimited = RateLimited::new(
    "a raw buffer view off a 16-byte boundary of its home other than its base got a null view",
);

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
    ///
    /// # Errors
    /// As [`TitleViews::typed`], for a typed view.
    fn buffer(
        &self,
        device: &ID3D12Device,
        view: &BufferView,
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<Option<ResourceId>> {
        let found = self.gpu.resources().at_address(view.base);
        let Some((key, host, offset)) =
            found.and_then(|(key, offset)| Some((key, self.gpu.buffer(key)?, offset)))
        else {
            return Ok(None);
        };
        if self.access.typed() {
            let made = self.typed(device, view, &host, offset, dest)?;
            return Ok(made.then_some(key.id));
        }
        Ok(self
            .untyped(device, view, &host, offset, dest)
            .then_some(key.id))
    }

    /// The raw (written) or raw or structured (read) host view of `view`,
    /// `offset` bytes into `host`; false when the view does not fit it.
    fn untyped(
        &self,
        device: &ID3D12Device,
        view: &BufferView,
        host: &BufferHome,
        offset: u64,
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> bool {
        let raw = self.access.writes() || view.stride == 0;
        let element = if raw { 4 } else { u64::from(view.stride) };
        let Some(end) = offset.checked_add(buffer_bytes(view)) else {
            return false;
        };
        if end > host.bytes() {
            return false;
        }
        let Some((resource, first)) = whole_elements(host, offset, end - offset, element) else {
            return false;
        };
        let Some(lead) = raw_lead(view, first, self.access.writes()) else {
            if let Some(count) = RAW_UNALIGNED.tick() {
                tracing::debug!(base = view.base, count, "{}", RAW_UNALIGNED.message());
            }
            return false;
        };
        let first = first - lead;
        if self.access.writes() {
            let Some(mut uav) = buffer_uav_desc(view) else {
                return false;
            };
            // The view's words (as `buffer_uav_desc` counts them) and the
            // lead's before them.
            let Some(words) = u32::try_from((lead + buffer_bytes(view)).div_ceil(4)).ok() else {
                return false;
            };
            uav.Anonymous.Buffer.NumElements = words;
            uav.Anonymous.Buffer.FirstElement = first / element;
            // SAFETY: an unordered access view of a live host buffer made
            // to allow it, inside it (checked), into a claimed slot of the
            // cache's live heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    resource,
                    None::<&ID3D12Resource>,
                    Some(&raw const uav),
                    dest,
                );
            }
        } else {
            let Some(mut srv) = buffer_srv_desc(view) else {
                return false;
            };
            srv.Anonymous.Buffer.FirstElement = first / element;
            // SAFETY: a view of a live host buffer, inside it (checked),
            // into a claimed slot of the cache's live heap.
            unsafe { device.CreateShaderResourceView(resource, Some(&raw const srv), dest) };
        }
        true
    }

    /// The typed host view of `view`, of its format, `offset` bytes into
    /// `host`; false when the view does not fit it.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] for a view the host cannot make: a format
    /// it has none of or does not support for the access, a stride other
    /// than the format's size, or a written view with a swizzle.
    fn typed(
        &self,
        device: &ID3D12Device,
        view: &BufferView,
        host: &BufferHome,
        offset: u64,
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<bool> {
        let writes = self.access.writes();
        let Some((format, elements, bytes)) = typed_shape(self.gpu, view, writes)? else {
            return Ok(false);
        };
        let end = offset.saturating_add(u64::from(elements) * u64::from(bytes));
        if end > host.bytes() {
            return Ok(false);
        }
        let Some((resource, first)) = whole_elements(host, offset, end - offset, u64::from(bytes))
        else {
            return Ok(false);
        };
        if writes {
            let mut uav = typed_uav_desc(format, elements);
            uav.Anonymous.Buffer.FirstElement = first / u64::from(bytes);
            // SAFETY: a typed unordered access view of a live host buffer
            // made to allow it, of a format the device loads and stores
            // (checked), inside it (checked), into a claimed slot.
            unsafe {
                device.CreateUnorderedAccessView(
                    resource,
                    None::<&ID3D12Resource>,
                    Some(&raw const uav),
                    dest,
                );
            }
        } else {
            let mut srv = typed_srv_desc(format, elements, view.swizzle);
            srv.Anonymous.Buffer.FirstElement = first / u64::from(bytes);
            // SAFETY: a typed view of a live host buffer, of a format the
            // device reads (checked), inside it (checked), into a claimed
            // slot of the cache's live heap.
            unsafe { device.CreateShaderResourceView(resource, Some(&raw const srv), dest) };
        }
        Ok(true)
    }
}

/// The host resource holding bytes `offset..offset + len` of the buffer
/// whose home is `host`, and their first byte in it, when that is a
/// multiple of `align` (a view counts in elements): where the home places the
/// range, else, for a paged home's run, the home's whole resource (its
/// copy, used from then on).
fn whole_elements(
    host: &BufferHome,
    offset: u64,
    len: u64,
    align: u64,
) -> Option<(&ID3D12Resource, u64)> {
    debug_assert!(align > 0, "an alignment of at least a byte");
    let placed = host.place(offset, len);
    if placed.offset.is_multiple_of(align) {
        return Some((placed.resource, placed.offset));
    }
    let first = host.offset() + offset;
    (placed.zero_copy && first.is_multiple_of(align)).then(|| (host.resource(), first))
}

/// The bytes a raw view whose first byte is `first` in its host resource
/// starts before it, so that it starts on a [`RAW_VIEW_ALIGN`] boundary:
/// as many as the title's `view.base` lies past one, which a written
/// view's program adds to its offsets (`next/docs/shader-abi.md`). `None`
/// where the view cannot start so: the host's copy lies another distance
/// past a boundary, or a raw read view is off one (its program adds
/// nothing). A written view's program adds the title base's bytes past a
/// boundary whatever the host's copy, so a copy on a boundary of a base
/// off one is refused too. 0 for a view that is not raw (neither written
/// nor of stride 0), which its stride aligns.
fn raw_lead(view: &BufferView, first: u64, written: bool) -> Option<u64> {
    let lead = first % RAW_VIEW_ALIGN;
    if written {
        (lead == view.base % RAW_VIEW_ALIGN).then_some(lead)
    } else if view.stride == 0 {
        (lead == 0).then_some(0)
    } else {
        Some(0)
    }
}

/// The DXGI format, element count and element bytes of a typed view of
/// `view`, written when `writes`; `None` for an empty view.
///
/// # Errors
/// [`GpuError::Unsupported`] as [`TitleViews::typed`] says.
fn typed_shape(
    gpu: &Gpu,
    view: &BufferView,
    writes: bool,
) -> Result<Option<(DXGI_FORMAT, u32, u32)>> {
    let number = view.format.0;
    let unsupported = |what, value| GpuError::Unsupported { what, value };
    let (format, (bytes, channels)) = dxgi_format(view.format)
        .zip(format_shape(view.format))
        .ok_or(unsupported("typed buffer view format", u64::from(number)))?;
    let caps = gpu.caps();
    if writes {
        if caps.typed_uav_formats >> number & 1 == 0 {
            let what = "typed unordered access view with loads and stores of format";
            return Err(unsupported(what, u64::from(number)));
        }
        if !plain_swizzle(view.swizzle, channels) {
            let mapping = component_mapping(view.swizzle);
            return Err(unsupported(
                "swizzle on a written typed view",
                u64::from(mapping),
            ));
        }
    } else if caps.typed_srv_formats >> number & 1 == 0 {
        return Err(unsupported(
            "typed buffer view of format",
            u64::from(number),
        ));
    }
    if view.records == 0 {
        return Ok(None);
    }
    let elements = typed_elements(view, bytes).ok_or(unsupported(
        "typed buffer view of stride",
        u64::from(view.stride),
    ))?;
    Ok(Some((format, elements, bytes)))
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
        if self.access.writes() {
            let mut uav = match image_views::uav(view, &texture) {
                Ok(uav) => uav,
                Err(dimension) => {
                    let what = "an unordered access view of a resource of dimension";
                    let value = u64::try_from(dimension).unwrap_or(0);
                    self.gpu
                        .note_unmade(&crate::GpuError::Unsupported { what, value });
                    return None;
                }
            };
            // A depth texture's views write its twin (`crate::texture::twin`).
            let (twin, made) = texture.twin(device);
            if made {
                self.gpu.texture_counts().twin_made();
            }
            let written = if let Some(twin) = twin {
                uav.Format = twin.format();
                twin.resource()
            } else if texture.desc().Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
                texture.resource()
            } else {
                return None;
            };
            // SAFETY: a view of a live host texture (or its twin) made to
            // allow it, in its shape, into a claimed slot of the cache's
            // live heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    written,
                    None::<&ID3D12Resource>,
                    Some(&raw const uav),
                    dest,
                );
            }
        } else {
            let srv = image_views::srv(view, &texture);
            // SAFETY: a view of a live host texture, in its shape, into a
            // claimed slot of the cache's live heap.
            unsafe {
                device.CreateShaderResourceView(texture.resource(), Some(&raw const srv), dest);
            }
        }
        Some(key.id)
    }
}

/// A null view at `dest`, of the kind `access` needs: a typed buffer view
/// for the typed accesses, else a 2D texture view.
pub(crate) fn null_view(device: &ID3D12Device, access: Access, dest: D3D12_CPU_DESCRIPTOR_HANDLE) {
    match access {
        Access::TypedRead => {
            let null = typed_srv_desc(DXGI_FORMAT_R32G32B32A32_FLOAT, 1, Swizzle::IDENTITY);
            // SAFETY: a null view into a claimed slot of the cache's heap.
            unsafe { device.CreateShaderResourceView(None, Some(&raw const null), dest) };
        }
        Access::TypedWrite => {
            let null = typed_uav_desc(DXGI_FORMAT_R32G32B32A32_FLOAT, 1);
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
            ConsoleView::Buffer(b) => self.buffer(device, b, dest)?,
            ConsoleView::Image(i) => self.image(device, i, dest),
            ConsoleView::Null => None,
        };
        if made.is_none() {
            null_view(device, self.access, dest);
        }
        Ok(made)
    }
}

#[cfg(test)]
#[path = "view_maker_tests.rs"]
mod tests;
