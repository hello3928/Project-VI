//! `PresentX`: a title queue shows a frame in the title's window.
//!
//! **The console's contract.** `PresentX(planes, plane_parameters,
//! parameters)` at queue slot 0x100: each plane's parameters are 0x48
//! bytes, a frame token at 0, a resource count at 8 and a pointer to the
//! plane's resources at 0x10; the present parameters are not known (as
//! the old runtime found it, `crates/pvi-gpu/src/queue.rs`). The title
//! paces its frames with the frame clock (`crate::xbox::frame`).
//!
//! **What we do.** The first resource of the first plane is the frame: its
//! host texture (where the GPU drew it, or its title memory detiled) is
//! copied into the back buffer of a flip-model swap chain on the title's
//! window (`crate::window`; a window of ours when the title has none) and
//! presented with vsync. The swap chain is the frame's size and format;
//! the window may be any size (the frame is stretched to it), so resizing
//! the window needs nothing, and a frame of another size or format
//! resizes the buffers after the queue is idle (bounded). A frame in a
//! format a swap chain cannot take is not shown, logged once a second.
//!
//! With `PVI_CAPTURE` set, the frame is also copied into a readback
//! buffer on the same list, and written as a PNG now and then
//! (`crate::xbox::capture`). The frame-rate overlay is copied over the
//! back buffer after the frame (`crate::xbox::overlay`). With
//! `PVI_TRACE_PRESENT` set, each present ends the present trace's frame
//! (`crate::xbox::present_trace`).
//!
//! **Not done yet.** Overlay planes (the UI plane over a scene plane) are
//! not composited: the first plane alone is shown.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use vi_core::RateLimited;
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_IGNORE, DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_MWA_NO_ALT_ENTER, DXGI_PRESENT,
    DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG,
    DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIFactory2, IDXGISwapChain1,
    IDXGISwapChain3,
};
use windows::core::Interface;

use crate::breadcrumbs::{CommandKind, ShaderHashes};
use crate::error::{GpuError, Result};
use crate::texture::HostTexture;
use crate::window::{self, OwnWindow, Window};
use crate::xbox::gpu::Gpu;
use crate::xbox::object::{E_UNEXPECTED, Hresult, S_OK, This, guard};
use crate::xbox::overlay::{self, Overlay};
use crate::xbox::present_trace::Tex;
use crate::xbox::queue::QueueBody;
use crate::xbox::resource;
use crate::xbox::textures::TextureStates;

/// Back buffers of the swap chain.
const BUFFERS: u32 = 2;

/// How long a resize waits for the queue to be idle.
const RESIZE_WAIT: Duration = Duration::from_secs(2);

/// The most planes read.
pub(crate) const MAX_PLANES: usize = 8;

/// A frame was not shown.
static NOT_SHOWN: RateLimited = RateLimited::new("a frame was not presented");

/// One plane's parameters, as the title passes them.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    reserved: u32,
    resources: *const This,
    unknown: [u64; 6],
}

const _: () = assert!(size_of::<Plane>() == 0x48);

/// A swap chain on a window, as a queue presents to it.
#[derive(Debug)]
pub(crate) struct Presenter {
    swap: IDXGISwapChain3,
    size: (u32, u32),
    format: DXGI_FORMAT,
    states: TextureStates,
    /// The window presented to.
    window: Window,
    /// Our window, when the title has none: kept while it is presented to.
    _own: Option<OwnWindow>,
    /// The frame-rate overlay, unless it is turned off or could not be
    /// made.
    overlay: Option<Overlay>,
}

/// A queue's presenter, taken out while a present runs so that no lock is
/// held across DXGI.
#[derive(Debug, Default)]
pub(crate) struct PresentSlot(Mutex<Option<Presenter>>);

impl PresentSlot {
    fn lock(&self) -> MutexGuard<'_, Option<Presenter>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether a presenter is kept (the last present reached a swap
    /// chain).
    #[cfg(test)]
    pub(crate) fn is_set(&self) -> bool {
        self.lock().is_some()
    }
}

/// The swap chain format of a frame of `format`, if one takes it.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format.0 {
        27..=32 => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
        87 | 88 | 90 | 91 => Some(DXGI_FORMAT_B8G8R8A8_UNORM),
        23..=25 => Some(DXGI_FORMAT_R10G10B10A2_UNORM),
        9..=14 => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        _ => None,
    }
}

/// Logs a frame not shown, at most once a second.
fn not_shown(why: &dyn core::fmt::Display) {
    if let Some(count) = NOT_SHOWN.tick() {
        tracing::warn!(%why, count, "{}", NOT_SHOWN.message());
    }
}

/// The frame of the first plane at `planes`: its first resource's host
/// texture.
fn frame(gpu: &Gpu, count: u32, planes: *const Plane) -> Option<std::sync::Arc<HostTexture>> {
    if planes.is_null() || count == 0 {
        return None;
    }
    let n = usize::try_from(count).ok()?.min(MAX_PLANES);
    // SAFETY: the title passes `count` planes; at most `MAX_PLANES` are
    // read.
    let first = unsafe { core::slice::from_raw_parts(planes, n) }.first()?;
    if first.count == 0 || first.resources.is_null() {
        return None;
    }
    // SAFETY: the title passes the plane's resources.
    let this = unsafe { first.resources.read() };
    if this.is_null() {
        return None;
    }
    // SAFETY: a live resource of ours the title presents.
    let key = unsafe { resource::resource(this) }.key();
    gpu.resources().texture(key)
}

/// The first texture of each plane at `planes` (at most [`MAX_PLANES`]),
/// as the present trace names them; none for a plane naming no texture
/// of ours.
fn plane_textures(gpu: &Gpu, count: u32, planes: *const Plane) -> [Tex; MAX_PLANES] {
    let mut out = [Tex::default(); MAX_PLANES];
    if planes.is_null() {
        return out;
    }
    let n = usize::try_from(count).unwrap_or(0).min(MAX_PLANES);
    // SAFETY: the title passes `count` planes; at most `MAX_PLANES` are
    // read.
    let planes = unsafe { core::slice::from_raw_parts(planes, n) };
    for (to, plane) in out.iter_mut().zip(planes) {
        if plane.count == 0 || plane.resources.is_null() {
            continue;
        }
        // SAFETY: the title passes the plane's resources.
        let this = unsafe { plane.resources.read() };
        if this.is_null() {
            continue;
        }
        // SAFETY: a live resource of ours the title presents.
        let key = unsafe { resource::resource(this) }.key();
        let texture = gpu.resources().texture(key);
        if let Some(texture) = texture {
            *to = Tex::of(&texture);
        }
    }
    out
}

/// `PresentX(planes, plane_parameters, parameters)` on queue `this`.
pub(crate) extern "system" fn present(
    this: This,
    count: u32,
    planes: *const Plane,
    _parameters: *const u8,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        crate::timing::FRAMES.frame_ended();
        let _timed = crate::timing::PRESENT.start();
        // SAFETY: the title calls the method on one of our live queues.
        let queue = unsafe { crate::xbox::queue::body(this) };
        let gpu = queue.device().gpu();
        let shown = frame(gpu, count, planes);
        if let Some(trace) = gpu.trace() {
            trace.presented(&plane_textures(gpu, count, planes));
        }
        match shown {
            Some(texture) => {
                if let Err(error) = show(queue, gpu, &texture) {
                    not_shown(&error);
                }
            }
            None => not_shown(&"the plane names no texture of ours"),
        }
        gpu.presented();
        gpu.retire();
        S_OK
    })
}

/// Shows `texture` through `queue`'s presenter, made or resized first.
fn show(queue: &QueueBody, gpu: &Gpu, texture: &std::sync::Arc<HostTexture>) -> Result<()> {
    let desc = *texture.desc();
    let format = swap_format(desc.Format).ok_or(GpuError::OutOfRange {
        what: "presented format",
        value: u64::try_from(desc.Format.0).unwrap_or(0),
        bound: 0,
    })?;
    let size = (u32::try_from(desc.Width).unwrap_or(0), desc.Height);
    let taken = queue.presenter().lock().take();
    let mut presenter = match taken {
        Some(p) if p.format == format && p.size == size => p,
        Some(p) => resize(queue, p, size, format)?,
        None => make(queue, size, format)?,
    };
    let shown = copy_and_present(queue, gpu, &mut presenter, texture);
    if shown.is_ok() {
        *queue.presenter().lock() = Some(presenter);
    }
    shown
}

/// A presenter of `size` and `format` on the title's window, or ours.
fn make(queue: &QueueBody, size: (u32, u32), format: DXGI_FORMAT) -> Result<Presenter> {
    let (window, own) = if let Some(w) = window::title_window() {
        (w, None)
    } else {
        let own = OwnWindow::new(size.0, size.1)?;
        (own.window(), Some(own))
    };
    let swap = swap_chain(queue, window, size, format)?;
    tracing::info!(
        width = size.0,
        height = size.1,
        format = format.0,
        "presenting"
    );
    Ok(Presenter {
        swap,
        size,
        format,
        states: TextureStates::new(),
        window,
        _own: own,
        overlay: overlay(queue),
    })
}

/// The frame-rate overlay for a presenter on `queue`, when it is on.
fn overlay(queue: &QueueBody) -> Option<Overlay> {
    if !overlay::enabled() {
        return None;
    }
    Overlay::new(queue.device().gpu().device())
        .inspect_err(|error| tracing::warn!(%error, "the frame-rate overlay is not drawn"))
        .ok()
}

/// A flip-model swap chain of `size` and `format` on `window`.
fn swap_chain(
    queue: &QueueBody,
    window: Window,
    size: (u32, u32),
    format: DXGI_FORMAT,
) -> Result<IDXGISwapChain3> {
    // SAFETY: creates a DXGI factory; no preconditions.
    let factory: IDXGIFactory2 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
        .map_err(|e| GpuError::call("CreateDXGIFactory2", &e))?;
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: size.0,
        Height: size.1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: BUFFERS,
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        AlphaMode: DXGI_ALPHA_MODE_IGNORE,
        ..Default::default()
    };
    let hwnd = HWND(core::ptr::with_exposed_provenance_mut(
        window.cast_unsigned(),
    ));
    let host = queue.host().queue().clone();
    // SAFETY: a swap chain for a live queue on a window of this process;
    // the description outlives the call.
    let swap: IDXGISwapChain1 =
        unsafe { factory.CreateSwapChainForHwnd(&host, hwnd, &raw const desc, None, None) }
            .map_err(|e| GpuError::call("CreateSwapChainForHwnd", &e))?;
    // SAFETY: a plain setting of a live factory for a live window.
    if let Err(e) = unsafe { factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) } {
        tracing::debug!(error = %GpuError::call("MakeWindowAssociation", &e), "alt-enter stays");
    }
    swap.cast::<IDXGISwapChain3>()
        .map_err(|e| GpuError::call("QueryInterface(IDXGISwapChain3)", &e))
}

/// `presenter` with buffers of `size` and `format`, once the queue is
/// idle.
fn resize(
    queue: &QueueBody,
    mut presenter: Presenter,
    size: (u32, u32),
    format: DXGI_FORMAT,
) -> Result<Presenter> {
    queue.host().wait_idle(RESIZE_WAIT)?;
    // SAFETY: no back buffer is referenced (the queue is idle and none is
    // kept); resizes a live swap chain.
    unsafe {
        presenter
            .swap
            .ResizeBuffers(BUFFERS, size.0, size.1, format, DXGI_SWAP_CHAIN_FLAG(0))
    }
    .map_err(|e| GpuError::call("ResizeBuffers", &e))?;
    presenter.size = size;
    presenter.format = format;
    Ok(presenter)
}

/// Copies `texture` into the back buffer, submits, and presents.
fn copy_and_present(
    queue: &QueueBody,
    gpu: &Gpu,
    presenter: &mut Presenter,
    texture: &std::sync::Arc<HostTexture>,
) -> Result<()> {
    if window::client_size(presenter.window).is_none() {
        // Minimized or gone: nothing to show, and a present would block
        // or fail.
        return Ok(());
    }
    let mut recording = gpu.recording().ok_or(GpuError::Full {
        what: "the command list pool",
        ceiling: 0,
    })?;
    // SAFETY: a plain query of a live swap chain.
    let index = unsafe { presenter.swap.GetCurrentBackBufferIndex() };
    // SAFETY: as above; the buffer is released at the end of this call.
    let back: ID3D12Resource =
        unsafe { presenter.swap.GetBuffer(index) }.map_err(|e| GpuError::call("GetBuffer", &e))?;
    let list = recording.list().clone();
    presenter.states.require(
        gpu,
        &list,
        recording.stamp(),
        texture,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    )?;
    let capture = gpu.capture();
    let completed = queue.host().completed();
    let shape = (presenter.size, presenter.format);
    let moment = (Instant::now(), completed, gpu.recorded_per_frame());
    let overlay = presenter.overlay.as_mut();
    recording.command(CommandKind::Copy, ShaderHashes::default(), |l| {
        copy_frame(l, &back, texture.resource(), |l, back| {
            if let Some(overlay) = overlay {
                overlay.record(l, back, shape, moment);
            }
        });
        if let Some(capture) = capture {
            capture.record(gpu.device(), l, texture.resource(), texture.desc());
        }
    });
    presenter.states.restore(&list);
    drop(back);
    let (ticket, completed) = {
        let mut host = queue.host();
        let ticket = host.submit([recording])?;
        (ticket, host.completed())
    };
    if let Some(overlay) = presenter.overlay.as_mut() {
        overlay.submitted(ticket.value());
    }
    if let Some(capture) = capture {
        let id = core::ptr::from_ref(queue).addr() as u64;
        capture.submitted(id, ticket.value(), completed);
    }
    // With vsync unless frames are uncapped (`frame::pacing`); a flip-model
    // swap chain shows at most one frame per vertical blank either way.
    let sync = u32::from(crate::xbox::frame::pacing().vsync());
    tracing::trace!(index, sync, "present");
    let timed = crate::timing::PRESENT_DXGI.start();
    // SAFETY: presents a live swap chain.
    let result = unsafe { presenter.swap.Present(sync, DXGI_PRESENT(0)) };
    drop(timed);
    result
        .ok()
        .map_err(|e| GpuError::call("IDXGISwapChain::Present", &e))
}

/// Records the copy of `frame`'s first subresource into back buffer
/// `back`, then what `over` records over it, with the transitions around
/// both.
fn copy_frame(
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    frame: &ID3D12Resource,
    over: impl FnOnce(&ID3D12GraphicsCommandList, &ID3D12Resource),
) {
    let barrier = |before, after| crate::xbox::textures::resource_transition(back, before, after);
    let location = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(resource.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    crate::xbox::textures::record(
        list,
        barrier(D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST),
    );
    let (to, from) = (location(back), location(frame));
    // SAFETY: copies the frame's top mip into a back buffer of its size and
    // format family, both in their copy states, on an open list.
    unsafe { list.CopyTextureRegion(&raw const to, 0, 0, 0, &raw const from, None) };
    drop(core::mem::ManuallyDrop::into_inner(to.pResource));
    drop(core::mem::ManuallyDrop::into_inner(from.pResource));
    over(list, back);
    crate::xbox::textures::record(
        list,
        barrier(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT),
    );
}

#[cfg(test)]
#[path = "present_tests.rs"]
pub(crate) mod tests;
