//! Title textures on the host: their host textures, made with the
//! resource (`crate::texture`), and the states each list puts them in.
//!
//! **Host descriptions.** The console makes every texture the title
//! describes, so the title's creation never fails for want of a host
//! texture, and the host texture is the closest one D3D12 makes
//! ([`host_desc`], [`make_home`]): the console's own flag bits are not
//! passed on (logged once each); a format the host cannot render to or
//! write is held wider (`crate::xbox::formats`); a depth texture the
//! title also writes through unordered access views, which D3D12 refuses,
//! gets a colour twin those views write (`crate::texture::twin`), kept
//! the same by copies where its use changes ([`TextureStates::require`]);
//! unordered access to a multisampled texture, which D3D12 also refuses,
//! is left out; and a
//! description D3D12 still refuses is made again with fewer uses. Each
//! outcome is counted ([`TextureCounts`], in the counter line).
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
//! else on the CPU (`crate::xbox::gpu::Gpu::upload_on_cpu`), through
//! upload memory held until the list has run
//! (`crate::texture::upload_pool`). The hash of what was uploaded, and the
//! check's comparisons, are left to the hashing thread
//! (`crate::texture::hasher`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_DEPTH_WRITE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12GraphicsCommandList,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use crate::device::TextureFormats;
use crate::error::{GpuError, Result};
use crate::submit::Stamp;
use crate::texture::{Check, HostTexture};
use crate::widen::Widening;
use crate::xbox::formats;
use crate::xbox::gpu::Gpu;
use crate::xbox::layout::{FLAG_DEPTH, FLAG_RENDER_TARGET, Footprint, ResourceDesc, mip_count};

/// The most textures one list uses.
pub(crate) const MAX_LIST_TEXTURES: usize = 256;

/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`, as the title numbers it.
const FLAG_UNORDERED: u32 = 4;

/// The resource flags PC's D3D12 defines (render target, depth, unordered
/// access, deny shader resource, cross adapter, simultaneous access, the
/// two video reference uses, ray tracing). Of these the host texture takes
/// the first three; the others ask for nothing a host texture of ours
/// needs (a texture used across queues is moved back to common between
/// lists, `TextureStates`).
const PC_FLAGS: u32 = 0x1ff;

/// The host description of a title texture, and how its texels widen.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HostPlan {
    /// The description the host texture is made of.
    pub(crate) desc: D3D12_RESOURCE_DESC,
    /// How texels widen, when its format is wider than the title's.
    pub(crate) widening: Option<Widening>,
    /// The title asked for unordered access to a multisampled texture,
    /// which D3D12 refuses; the host texture is made without it.
    pub(crate) unwritable_samples: bool,
    /// The formats its views read and write it in, when they differ from
    /// its typeless resource format ([`formats::written_srgb`]).
    pub(crate) views: Option<(u32, u32)>,
}

/// The host description of title texture `desc` on a host whose textures
/// can be `textures`. Flag bits past [`PC_FLAGS`] are the console's own,
/// not passed on.
pub(crate) fn host_desc(desc: &ResourceDesc, textures: &TextureFormats) -> HostPlan {
    let depth = desc.flags & FLAG_DEPTH != 0;
    let samples = desc.sample_count.max(1);
    let mut flags = D3D12_RESOURCE_FLAGS(0);
    let mut unwritable_samples = false;
    if depth {
        flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    } else {
        if desc.flags & FLAG_RENDER_TARGET != 0 {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        }
        if desc.flags & FLAG_UNORDERED != 0 && samples > 1 {
            unwritable_samples = true;
        } else if desc.flags & FLAG_UNORDERED != 0 {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        }
    }
    let target = desc.flags & (FLAG_RENDER_TARGET | FLAG_UNORDERED) != 0;
    let (mut format, widening) = formats::texture_format(desc.format, depth, target, textures);
    let mut views = None;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        && let Some((typeless, read, write)) = formats::written_srgb(format)
    {
        tracing::debug!(
            format,
            "an sRGB texture written through views: its writes are UNORM"
        );
        format = typeless;
        views = Some((read, write));
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION(desc.dimension.cast_signed()),
        Alignment: 0,
        Width: desc.width,
        Height: desc.height,
        DepthOrArraySize: desc.depth_or_array_size.max(1),
        MipLevels: u16::try_from(mip_count(desc)).unwrap_or(1),
        Format: DXGI_FORMAT(format.cast_signed()),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: samples,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    };
    HostPlan {
        desc,
        widening,
        unwritable_samples,
        views,
    }
}

/// What became of title textures' host textures, by kind, since the
/// device was made.
#[derive(Debug)]
pub(crate) struct TextureCounts {
    /// Made exactly as described.
    exact: AtomicU64,
    /// Made in a wider format.
    wider: AtomicU64,
    /// Made without a use D3D12 refuses for them: unordered access of
    /// multisampled textures, or what a refusal named.
    fewer_uses: AtomicU64,
    /// Refused even as a plain texture: no host texture.
    refused: AtomicU64,
    /// Depth textures also written through unordered access views, whose
    /// views write a twin (`crate::texture::twin`).
    twinned: AtomicU64,
    /// Twins made, at a first write through a view.
    twins_made: AtomicU64,
    /// The console-only flag bits seen, each logged once.
    console_flags: AtomicU32,
    /// A refused description was made with fewer uses.
    fewer_log: RateLimited,
}

/// [`TextureCounts`] as numbers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureTally {
    /// Made exactly as described.
    pub exact: u64,
    /// Made in a wider format.
    pub wider: u64,
    /// Made without a use D3D12 refuses for them.
    pub fewer_uses: u64,
    /// Not made.
    pub refused: u64,
    /// Depth textures whose unordered access views write a twin.
    pub twinned: u64,
    /// Twins made.
    pub twins_made: u64,
}

impl Default for TextureCounts {
    fn default() -> Self {
        Self {
            exact: AtomicU64::new(0),
            wider: AtomicU64::new(0),
            fewer_uses: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            twinned: AtomicU64::new(0),
            twins_made: AtomicU64::new(0),
            console_flags: AtomicU32::new(0),
            fewer_log: RateLimited::new(
                "D3D12 refused a title texture's host texture; it was made with fewer uses",
            ),
        }
    }
}

impl TextureCounts {
    /// The counter for host texture `texture`, made as `plan` says, of a
    /// title texture that asked for depth and unordered access together
    /// (`written_depth`) or not.
    fn outcome(&self, plan: &HostPlan, texture: &HostTexture, written_depth: bool) -> &AtomicU64 {
        if written_depth {
            return if texture.wants_twin() {
                &self.twinned
            } else {
                &self.fewer_uses
            };
        }
        match (plan.widening, plan.unwritable_samples) {
            (_, true) => &self.fewer_uses,
            (Some(_), false) => &self.wider,
            (None, false) => &self.exact,
        }
    }

    /// Counts a twin made at a first write through a view.
    pub(crate) fn twin_made(&self) {
        add_one(&self.twins_made);
    }

    /// Counts and logs (at most once a second) a host texture made with
    /// only `kept` of its flags after D3D12 refused `desc` with `error`.
    fn note_fewer(&self, error: &GpuError, desc: &ResourceDesc, kept: i32) {
        add_one(&self.fewer_uses);
        if let Some(count) = self.fewer_log.tick() {
            tracing::warn!(%error, ?desc, kept, count, "{}", self.fewer_log.message());
        }
    }

    /// The counts now.
    pub(crate) fn tally(&self) -> TextureTally {
        let read = |c: &AtomicU64| c.load(Ordering::Relaxed);
        TextureTally {
            exact: read(&self.exact),
            wider: read(&self.wider),
            fewer_uses: read(&self.fewer_uses),
            refused: read(&self.refused),
            twinned: read(&self.twinned),
            twins_made: read(&self.twins_made),
        }
    }

    /// Logs, once each, console-only flag bits of `flags` not seen before.
    fn note_console_flags(&self, flags: u32) {
        let console = flags & !PC_FLAGS;
        let seen = self.console_flags.fetch_or(console, Ordering::Relaxed);
        if console & !seen != 0 {
            tracing::debug!(
                bits = format_args!("{:#x}", console & !seen),
                "console-only resource flags, not passed to the host"
            );
        }
    }
}

/// Adds one to `counter`.
fn add_one(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
}

/// The plain descriptions a refused host texture is tried again with, in
/// order: without unordered access, then with no uses at all.
const FEWER_USES: [D3D12_RESOURCE_FLAGS; 2] = [
    D3D12_RESOURCE_FLAGS(
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0,
    ),
    D3D12_RESOURCE_FLAGS(0),
];

/// The host texture of a new title texture `desc` of `footprint` at
/// `address`. A description D3D12 refuses is tried again with fewer uses
/// ([`FEWER_USES`]): a texture that cannot be written or rendered to still
/// shows the title's bytes to shaders, and the views it cannot take are
/// not made (`crate::xbox::view_maker`, `crate::xbox::targets`). `None`
/// (logged) when even the plainest is refused. Every outcome is counted
/// ([`TextureCounts`]).
pub(crate) fn make_home(
    gpu: &Gpu,
    desc: &ResourceDesc,
    address: u64,
    footprint: &Footprint,
) -> Option<Arc<HostTexture>> {
    let counts = gpu.texture_counts();
    counts.note_console_flags(desc.flags);
    let plan = host_desc(desc, &gpu.caps().textures);
    let written_depth = desc.flags & FLAG_DEPTH != 0 && desc.flags & FLAG_UNORDERED != 0;
    let make = |host: &D3D12_RESOURCE_DESC| {
        let made = HostTexture::new(
            gpu.device(),
            host,
            address,
            footprint.size,
            footprint.surface,
            plan.widening,
        );
        let made = made.map(|t| match footprint.stencil {
            Some(plane) => t.with_stencil(plane.offset, &plane.surface),
            None => t,
        });
        let made = made.map(|t| match plan.views {
            Some((read, write)) => t.with_view_formats(read, write),
            None => t,
        });
        made.map(|t| if written_depth { t.with_twin() } else { t })
    };
    let first = match make(&plan.desc) {
        Ok(texture) => {
            add_one(counts.outcome(&plan, &texture, written_depth));
            return Some(Arc::new(texture));
        }
        Err(error) => error,
    };
    for keep in FEWER_USES {
        let mut fewer = plan.desc;
        fewer.Flags = D3D12_RESOURCE_FLAGS(fewer.Flags.0 & keep.0);
        if fewer.Flags == plan.desc.Flags {
            continue;
        }
        if let Ok(texture) = make(&fewer) {
            counts.note_fewer(&first, desc, fewer.Flags.0);
            return Some(Arc::new(texture));
        }
    }
    add_one(&counts.refused);
    tracing::warn!(error = %first, ?desc, "a title texture got no host texture");
    None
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
    held: Vec<HeldTexture>,
}

/// A texture a list uses, the state the list put it in, and its twin's
/// (`crate::texture::twin`; common for a texture without one).
#[derive(Debug)]
struct HeldTexture {
    texture: Arc<HostTexture>,
    state: D3D12_RESOURCE_STATES,
    twin: D3D12_RESOURCE_STATES,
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
        match texture.check(gpu.frame(), gpu.hash_budget()) {
            Check::Upload => self.upload(gpu, list, stamp, texture, at)?,
            Check::Compare => gpu.hasher().compare(texture),
            Check::Unchanged => {}
        }
        let writes_through_view = state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        if let Some(twin) = texture.made_twin() {
            let held = &self.held[at];
            let states = (held.state, held.twin);
            if writes_through_view {
                twin.before_twin_write(list, texture.resource(), states);
                self.move_twin_to(list, at, state);
                return Ok(());
            }
            let writes = state == D3D12_RESOURCE_STATE_DEPTH_WRITE;
            twin.before_depth_use(list, texture.resource(), states, writes);
        } else if writes_through_view
            && texture.desc().Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        {
            // No view writes it (none is made); a texture that takes no
            // unordered access cannot be put in that state.
            return Ok(());
        }
        self.move_to(list, at, state);
        Ok(())
    }

    /// Uploads `texture`, entry `at`, on `list`, the list of the
    /// recording `stamp` names: by the GPU pass where it can, else on the
    /// CPU. Unless the upload was put off, what it uploaded is hashed.
    ///
    /// # Errors
    /// What the GPU pass's upload fails with.
    fn upload(
        &mut self,
        gpu: &Gpu,
        list: &ID3D12GraphicsCommandList,
        stamp: Stamp,
        texture: &Arc<HostTexture>,
        at: usize,
    ) -> Result<()> {
        self.move_to(list, at, D3D12_RESOURCE_STATE_COPY_DEST);
        let uploaded =
            gpu.upload_on_gpu(list, stamp, texture)? || gpu.upload_on_cpu(list, stamp, texture);
        // Uploaded, or refused until its memory changes: either way, what
        // its memory holds now is what the next check compares with.
        if uploaded || !texture.is_changed() {
            gpu.hasher().settle(texture);
        }
        Ok(())
    }

    /// The entry of `texture`, added in the common state if new.
    fn entry(&mut self, texture: &Arc<HostTexture>) -> Result<usize> {
        if let Some(at) = self
            .held
            .iter()
            .position(|h| Arc::ptr_eq(&h.texture, texture))
        {
            return Ok(at);
        }
        if self.held.len() >= MAX_LIST_TEXTURES {
            return Err(GpuError::Full {
                what: "the textures of one list",
                ceiling: MAX_LIST_TEXTURES as u64,
            });
        }
        self.held.push(HeldTexture {
            texture: Arc::clone(texture),
            state: D3D12_RESOURCE_STATE_COMMON,
            twin: D3D12_RESOURCE_STATE_COMMON,
        });
        Ok(self.held.len() - 1)
    }

    /// Moves entry `at` to `state`.
    fn move_to(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        at: usize,
        state: D3D12_RESOURCE_STATES,
    ) {
        let held = &mut self.held[at];
        if held.state != state {
            record(
                list,
                resource_transition(held.texture.resource(), held.state, state),
            );
            held.state = state;
        }
    }

    /// Moves entry `at`'s twin, if it has one, to `state`.
    fn move_twin_to(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        at: usize,
        state: D3D12_RESOURCE_STATES,
    ) {
        let held = &mut self.held[at];
        if let Some(twin) = held.texture.made_twin()
            && held.twin != state
        {
            record(list, resource_transition(twin.resource(), held.twin, state));
            held.twin = state;
        }
    }

    /// Moves every texture (and twin) back to the common state on `list`
    /// and forgets them: the list is about to be submitted.
    pub(crate) fn restore(&mut self, list: &ID3D12GraphicsCommandList) {
        for at in 0..self.held.len() {
            self.move_to(list, at, D3D12_RESOURCE_STATE_COMMON);
            self.move_twin_to(list, at, D3D12_RESOURCE_STATE_COMMON);
        }
        self.held.clear();
    }

    /// Forgets every texture: the list was discarded.
    pub(crate) fn clear(&mut self) {
        self.held.clear();
    }
}
