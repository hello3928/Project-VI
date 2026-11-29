//! Host textures: the video-memory home of a title texture
//! (`docs/architecture.md`, "The central decision"). The title's texture
//! lives in its own memory in the console's tiled layout, which a PC GPU
//! cannot sample, so it gets a host texture of the same shape, and its
//! bytes are detiled into it: by the GPU pass (`crate::detile`, in
//! `on_gpu`) when its memory lies in a section a title buffer has opened
//! as a heap, else on the CPU with `vi-formats` through a staging buffer.
//! A host texture in a wider format than the title's is detiled on the
//! CPU, each detiled row widened in place ([`crate::widen`]).
//!
//! **Planes.** A depth texture with stencil is two planes in title memory
//! as in the host texture (`crate::xbox::layout`): the stencil plane, of
//! one-byte elements, starts at an offset of its own
//! ([`HostTexture::with_stencil`]). D3D12 numbers the host texture's
//! subresources plane by plane, each plane slice by slice and each slice
//! mip by mip, and each is detiled from its own plane.
//!
//! **When it is detiled.** A texture is uploaded before a command uses it
//! when its title memory may have changed since the last upload: it is
//! made [`HostTexture::mark_changed`] (made so, by the write observer for
//! host writes on the title's behalf such as file reads, and by the hash
//! check). CPU stores the title makes itself reach nothing we can see, so
//! a texture not known to have changed is hashed at most once a frame,
//! within a per-frame byte budget ([`HostTexture::check`]); a texture the
//! GPU wrote (a render target, a written view) is never compared, since
//! its host copy is the newer one, until the title's memory is reported
//! written again.
//!
//! **What it is not.** A texture in a swizzle mode `vi-formats` cannot
//! address (the XOR modes, multisampled surfaces) is not uploaded: it
//! holds zeros until the GPU writes it, logged once per texture. GPU
//! writes are not copied back to title memory.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use vi_formats::{Layout, LinearPitch, Subresource, SurfaceDesc};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use crate::error::{GpuError, Result};
use crate::shader::shader_hash;
use crate::submit::reclaim::{LIST_WORDS, Lists};
use crate::widen::Widening;

mod on_gpu;
pub mod twin;

pub use twin::DepthTwin;

/// The most subresources an upload covers.
pub const MAX_SUBRESOURCES: usize = 256;

/// The largest texture uploaded at once.
pub const MAX_UPLOAD_BYTES: u64 = 256 << 20;

/// A title texture's host home.
#[derive(Debug)]
pub struct HostTexture {
    resource: ID3D12Resource,
    desc: D3D12_RESOURCE_DESC,
    title: u64,
    bytes: u64,
    /// The layout of its first plane (a depth texture's depth plane).
    layout: Option<Layout>,
    /// A depth texture's stencil plane: its offset in the title texture,
    /// and its layout.
    stencil: Option<(u64, Layout)>,
    /// How its texels widen from the title's, when its format is wider.
    widening: Option<Widening>,
    /// The title's memory may differ from the host texture.
    changed: AtomicBool,
    /// The GPU wrote the host texture: it is the newer copy.
    gpu_written: AtomicBool,
    /// The hash of the title bytes at the last upload or check.
    hash: AtomicU64,
    /// The frame it was last hashed in.
    checked: AtomicU64,
    /// An upload was refused for its layout, logged.
    refused: AtomicBool,
    /// The pool lists whose recordings used it, as bits
    /// (`crate::submit::Lists`): a released texture waits for them.
    users: [AtomicU64; LIST_WORDS],
    /// The format its shader resource views read it in.
    read_format: u32,
    /// The format its unordered access views write it in.
    write_format: u32,
    /// Its unordered access views write a twin ([`HostTexture::with_twin`]).
    wants_twin: bool,
    /// The twin, once the first such view is made.
    twin: OnceLock<Option<DepthTwin>>,
}

// SAFETY: a free-threaded COM object, plain data and atomics.
unsafe impl Send for HostTexture {}
// SAFETY: as above.
unsafe impl Sync for HostTexture {}

impl HostTexture {
    /// A host texture described by `desc` (formats already the host's) for
    /// the title texture of `bytes` at `title`, laid out as `surface` there;
    /// its texels `widening` from the title's when its format is wider.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses the texture.
    pub fn new(
        device: &ID3D12Device,
        desc: &D3D12_RESOURCE_DESC,
        title: u64,
        bytes: u64,
        surface: Option<SurfaceDesc>,
        widening: Option<Widening>,
    ) -> Result<Self> {
        let _timed = crate::timing::TEXTURE_MAKE.start();
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: a committed texture on a live device; every pointer
        // outlives the call.
        unsafe {
            device.CreateCommittedResource(
                &raw const props,
                D3D12_HEAP_FLAG_NONE,
                &raw const *desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &raw mut resource,
            )
        }
        .map_err(|e| GpuError::call("CreateCommittedResource(texture)", &e))?;
        let resource = resource.ok_or(GpuError::Call {
            call: "CreateCommittedResource(texture)",
            hresult: 0,
        })?;
        let layout = surface.and_then(|s| Layout::new(&s).ok());
        let format = u32::try_from(desc.Format.0).unwrap_or(0);
        let view_format = crate::xbox::formats::read_view_format(format);
        Ok(Self {
            resource,
            desc: *desc,
            title,
            bytes,
            layout,
            stencil: None,
            widening,
            changed: AtomicBool::new(true),
            gpu_written: AtomicBool::new(false),
            hash: AtomicU64::new(0),
            checked: AtomicU64::new(0),
            refused: AtomicBool::new(false),
            users: [const { AtomicU64::new(0) }; LIST_WORDS],
            read_format: view_format,
            write_format: view_format,
            wants_twin: false,
            twin: OnceLock::new(),
        })
    }

    /// It, with a stencil plane laid out as `surface` at `offset` in its
    /// title memory; left as it is when the plane has no layout or does
    /// not lie within its title memory.
    #[must_use]
    pub fn with_stencil(mut self, offset: u64, surface: &SurfaceDesc) -> Self {
        let plane = Layout::new(surface).ok().filter(|l| {
            offset
                .checked_add(l.size())
                .is_some_and(|end| end <= self.bytes)
        });
        self.stencil = plane.map(|l| (offset, l));
        self
    }

    /// It, as a depth texture the title also writes through unordered
    /// access views: they write its twin ([`DepthTwin`]), made at the
    /// first. A format with no twin is left as it is.
    #[must_use]
    pub fn with_twin(mut self) -> Self {
        let format = u32::try_from(self.desc.Format.0).unwrap_or(0);
        self.wants_twin = twin::twin_format(format).is_some();
        self
    }

    /// It, its views reading it in format `read` and writing it in
    /// `write`, both in its resource format's group (for a typeless
    /// resource whose views take a typed format each).
    #[must_use]
    pub fn with_view_formats(mut self, read: u32, write: u32) -> Self {
        self.read_format = read;
        self.write_format = write;
        self
    }

    /// The format its shader resource views (and whole render target
    /// views) read it in: the resource's, or a depth texture's read format.
    #[must_use]
    pub fn read_format(&self) -> u32 {
        self.read_format
    }

    /// Whether it is held in a wider format than the title's.
    #[must_use]
    pub fn is_wider(&self) -> bool {
        self.widening.is_some()
    }

    /// The format its unordered access views write it in.
    #[must_use]
    pub fn write_format(&self) -> u32 {
        self.write_format
    }

    /// Whether unordered access views of it write a twin.
    #[must_use]
    pub fn wants_twin(&self) -> bool {
        self.wants_twin
    }

    /// Its twin, made now if it is not yet; `None` when it takes none or
    /// D3D12 refused it (logged once). The flag says whether it was made
    /// by this call.
    pub fn twin(&self, device: &ID3D12Device) -> (Option<&DepthTwin>, bool) {
        if !self.wants_twin {
            return (None, false);
        }
        let mut made = false;
        let twin = self.twin.get_or_init(|| {
            made = true;
            DepthTwin::new(device, &self.desc)
                .inspect_err(|error| tracing::warn!(%error, "a depth texture got no writable twin"))
                .ok()
        });
        (twin.as_ref(), made && twin.is_some())
    }

    /// Its twin, if one was made.
    #[must_use]
    pub fn made_twin(&self) -> Option<&DepthTwin> {
        self.twin.get().and_then(Option::as_ref)
    }

    /// A recording on one of `lists` uses it (`crate::submit::reclaim`).
    pub fn note_use(&self, lists: Lists) {
        for (word, bits) in self.users.iter().zip(lists.words()) {
            if bits != 0 {
                word.fetch_or(bits, Ordering::AcqRel);
            }
        }
    }

    /// The lists whose recordings have used it.
    #[must_use]
    pub fn users(&self) -> Lists {
        Lists::from_words(core::array::from_fn(|at| {
            self.users[at].load(Ordering::Acquire)
        }))
    }

    /// The host texture.
    #[must_use]
    pub fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// Its description.
    #[must_use]
    pub fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// The title memory it stands for: its address and size.
    #[must_use]
    pub fn title(&self) -> (u64, u64) {
        (self.title, self.bytes)
    }

    /// The title wrote its memory (or may have): the next use uploads it.
    pub fn mark_changed(&self) {
        self.gpu_written.store(false, Ordering::Release);
        self.changed.store(true, Ordering::Release);
    }

    /// The GPU wrote the host texture: title memory no longer says what it
    /// holds.
    pub fn mark_gpu_written(&self) {
        self.gpu_written.store(true, Ordering::Release);
        self.changed.store(false, Ordering::Release);
    }

    /// Whether the next use must upload it, hashing its title memory if it
    /// was not hashed in `frame` and `budget` (bytes left to hash in the
    /// frame, taken from) allows.
    pub fn check(&self, frame: u64, budget: &AtomicU64) -> bool {
        let _timed = crate::timing::TEXTURE_CHECK.start();
        if self.gpu_written.load(Ordering::Acquire) {
            return false;
        }
        if self.changed.load(Ordering::Acquire) {
            return true;
        }
        if self.checked.swap(frame, Ordering::AcqRel) == frame {
            return false;
        }
        let taken = budget.fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
            left.checked_sub(self.bytes)
        });
        if taken.is_err() {
            return false;
        }
        let now = self.title_hash();
        now != self.hash.load(Ordering::Acquire)
    }

    /// The hash of its title bytes.
    fn title_hash(&self) -> u64 {
        let _timed = crate::timing::TEXTURE_HASH.start();
        shader_hash(self.title_bytes())
    }

    /// Its title bytes.
    fn title_bytes(&self) -> &[u8] {
        let at: *const u8 =
            core::ptr::with_exposed_provenance(usize::try_from(self.title).unwrap_or(0));
        // SAFETY: the resource that owns this home keeps its title memory
        // alive, and the home is used only while it is live; the bytes
        // are read as plain data the title may be writing (a torn read
        // shows as a change, uploaded again next time).
        unsafe { core::slice::from_raw_parts(at, usize::try_from(self.bytes).unwrap_or(0)) }
    }

    /// Records the upload of its title bytes into `list`, the host
    /// texture in the copy-destination state; the staging buffer, which
    /// must live until the list has run. `None` when there is nothing to
    /// upload: a layout `vi-formats` cannot address, or one whose
    /// footprints the host texture's do not hold (past
    /// [`MAX_UPLOAD_BYTES`] or [`MAX_SUBRESOURCES`], or a subresource that
    /// does not detile into them). Such a texture is refused until its
    /// title memory changes again, logged once: an upload that cannot be
    /// made is not tried at every use.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses the staging buffer or its
    /// mapping.
    pub fn upload(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
    ) -> Result<Option<ID3D12Resource>> {
        let _timed = crate::timing::UPLOAD_CPU.start();
        if !self.is_addressable() {
            self.refuse(&"a texture in a layout not detiled on the CPU");
            return Ok(None);
        }
        let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); MAX_SUBRESOURCES];
        let (count, total) = match self.footprints(device, &mut footprints) {
            Ok(found) => found,
            Err(error) => {
                self.refuse(&error);
                return Ok(None);
            }
        };
        let staging = staging_buffer(device, total)?;
        let hash = self.title_hash();
        let filled = self.fill(&staging, &footprints[..count]);
        if let Err(error) = filled {
            if let GpuError::Call { .. } = error {
                return Err(error);
            }
            // Nothing was recorded: the staging buffer goes now.
            self.hash.store(hash, Ordering::Release);
            self.refuse(&error);
            return Ok(None);
        }
        for (index, footprint) in footprints[..count].iter().enumerate() {
            copy(list, &self.resource, &staging, index, footprint);
        }
        self.hash.store(hash, Ordering::Release);
        self.changed.store(false, Ordering::Release);
        Ok(Some(staging))
    }

    /// Detiles its title bytes into `staging`, subresource by subresource
    /// at `footprints`, widening the first plane's texels as its widening
    /// says when the host's are wider.
    fn fill(
        &self,
        staging: &ID3D12Resource,
        footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    ) -> Result<()> {
        let total = footprints.last().map_or(0, |f| {
            f.Offset
                + u64::from(f.Footprint.RowPitch)
                    * u64::from(f.Footprint.Height)
                    * u64::from(f.Footprint.Depth)
        });
        let len = usize::try_from(total).unwrap_or(0);
        let mut mapped = core::ptr::null_mut();
        let nothing_read = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: maps a live upload buffer of at least `len` bytes.
        unsafe { staging.Map(0, Some(&raw const nothing_read), Some(&raw mut mapped)) }
            .map_err(|e| GpuError::call("Resource::Map(staging)", &e))?;
        // SAFETY: the mapping holds the buffer's bytes, at least `len`, and
        // nothing else reads or writes them until it is unmapped below.
        let linear = unsafe { core::slice::from_raw_parts_mut(mapped.cast::<u8>(), len) };
        let result = self.detile_into(linear, footprints);
        // SAFETY: unmaps the mapping made above; `linear` is not used after.
        unsafe { staging.Unmap(0, None) };
        result
    }

    /// Detiles every subresource at `footprints` into `linear`.
    fn detile_into(
        &self,
        linear: &mut [u8],
        footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    ) -> Result<()> {
        let tiled = self.title_bytes();
        let len = linear.len();
        for (index, f) in footprints.iter().enumerate() {
            let fail = || GpuError::OutOfRange {
                what: "texture subresource",
                value: index as u64,
                bound: footprints.len() as u64,
            };
            let (layout, offset, sub, first) = self.subresource(index).ok_or_else(fail)?;
            let plane = usize::try_from(offset)
                .ok()
                .and_then(|o| tiled.get(o..))
                .ok_or_else(fail)?;
            let row = u64::from(f.Footprint.RowPitch);
            let pitch = LinearPitch {
                row,
                depth: row * u64::from(f.Footprint.Height),
            };
            let start = usize::try_from(f.Offset).unwrap_or(usize::MAX).min(len);
            if let Err(error) = layout.detile_subresource(plane, sub, &mut linear[start..], pitch) {
                tracing::debug!(?error, ?sub, first, "a subresource was not detiled");
                return Err(fail());
            }
            if let Some(widening) = self.widening.filter(|_| first) {
                widen_rows(linear, f, widening);
            }
        }
        Ok(())
    }

    /// Uploads of it are refused, for `why`, until its title memory is
    /// changed again ([`HostTexture::mark_changed`]); logged once.
    fn refuse(&self, why: &dyn core::fmt::Display) {
        if !self.refused.swap(true, Ordering::Relaxed) {
            tracing::debug!(title = self.title, %why, "a texture is not uploaded");
        }
        self.changed.store(false, Ordering::Release);
    }

    /// Whether every plane's layout has addresses, so the CPU detiles it.
    fn is_addressable(&self) -> bool {
        self.layout.as_ref().is_some_and(Layout::is_addressable)
            && self
                .stencil
                .as_ref()
                .is_none_or(|(_, l)| l.is_addressable())
    }

    /// Subresources of each plane: its mips in each of its slices.
    fn plane_subresources(&self) -> usize {
        self.layout
            .as_ref()
            .map_or(0, |l| l.desc().mips as usize * l.copy_slices() as usize)
    }

    /// D3D12's subresource `index` (planes outermost, then array slices,
    /// then mips) in title memory: its plane's layout and the plane's
    /// offset in the title texture, the subresource in the plane, and
    /// whether it is in the first plane.
    fn subresource(&self, index: usize) -> Option<(&Layout, u64, Subresource, bool)> {
        let per_plane = self.plane_subresources();
        let layout = self.layout.as_ref()?;
        let first = index < per_plane;
        let (layout, offset, within) = if first {
            (layout, 0, index)
        } else {
            let (offset, stencil) = self.stencil.as_ref()?;
            (stencil, *offset, index - per_plane)
        };
        let within = u32::try_from(within).ok()?;
        let mips = layout.desc().mips.max(1);
        let sub = Subresource {
            mip: within % mips,
            slice: within / mips,
        };
        (sub.slice < layout.copy_slices()).then_some((layout, offset, sub, first))
    }

    /// D3D12's copyable footprints of every subresource of every plane;
    /// how many, and their bytes together.
    fn footprints(
        &self,
        device: &ID3D12Device,
        out: &mut [D3D12_PLACED_SUBRESOURCE_FOOTPRINT; MAX_SUBRESOURCES],
    ) -> Result<(usize, u64)> {
        let planes = 1 + usize::from(self.stencil.is_some());
        let count = self.plane_subresources() * planes;
        if count == 0 || count > MAX_SUBRESOURCES {
            return Err(GpuError::OutOfRange {
                what: "texture subresources",
                value: count as u64,
                bound: MAX_SUBRESOURCES as u64 + 1,
            });
        }
        let mut total = 0u64;
        // SAFETY: fills `count` footprints of a live device's description
        // into `out`, which holds at least that many.
        unsafe {
            device.GetCopyableFootprints(
                &raw const self.desc,
                0,
                u32::try_from(count).unwrap_or(0),
                0,
                Some(out.as_mut_ptr()),
                None,
                None,
                Some(&raw mut total),
            );
        }
        if total == 0 || total > MAX_UPLOAD_BYTES {
            return Err(GpuError::OutOfRange {
                what: "texture upload bytes",
                value: total,
                bound: MAX_UPLOAD_BYTES + 1,
            });
        }
        Ok((count, total))
    }
}

#[cfg(test)]
#[path = "texture_tests.rs"]
mod tests;

/// An upload buffer of `bytes`.
fn staging_buffer(device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource> {
    let _timed = crate::timing::STAGING.start();
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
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
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a committed upload buffer on a live device; pointers outlive
    // the call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &raw mut buffer,
        )
    }
    .map_err(|e| GpuError::call("CreateCommittedResource(staging)", &e))?;
    buffer.ok_or(GpuError::Call {
        call: "CreateCommittedResource(staging)",
        hresult: 0,
    })
}

/// Widens, in place, every row of the subresource at `footprint` of
/// `linear`, detiled there at the title's texel size.
fn widen_rows(
    linear: &mut [u8],
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    widening: Widening,
) {
    let f = &footprint.Footprint;
    let row = usize::try_from(f.RowPitch).unwrap_or(0);
    let texels = usize::try_from(f.Width).unwrap_or(0);
    let start = usize::try_from(footprint.Offset).unwrap_or(usize::MAX);
    let rows = u64::from(f.Height) * u64::from(f.Depth);
    for at in 0..usize::try_from(rows).unwrap_or(0) {
        let Some(from) = at.checked_mul(row).and_then(|o| o.checked_add(start)) else {
            return;
        };
        let end = from.saturating_add(row).min(linear.len());
        let Some(bytes) = linear.get_mut(from..end) else {
            return;
        };
        widening.widen_row(bytes, texels);
    }
}

/// Records the copy of subresource `index` from `staging` at `footprint`.
fn copy(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    staging: &ID3D12Resource,
    index: usize,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(texture.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: u32::try_from(index).unwrap_or(0),
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(staging.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *footprint,
        },
    };
    // SAFETY: a copy between a live upload buffer and a live texture in
    // the copy-destination state, on an open list.
    unsafe { list.CopyTextureRegion(&raw const to, 0, 0, 0, &raw const from, None) };
    drop(core::mem::ManuallyDrop::into_inner(to.pResource));
    drop(core::mem::ManuallyDrop::into_inner(from.pResource));
}
