//! The performance panel: frames a second, frame times, CPU, memory and
//! video memory, drawn in the top-left corner of every presented frame.
//!
//! **What it shows.** `crate::xbox::overlay_panel` lays it out: the
//! adapter, its video memory, CPU use, memory, frames a second and the
//! frame time, a graph of the latest frame times, and the draws recorded
//! per frame. Frames are the title's presents (`crate::xbox::present`), so
//! the rate is the one the player sees. The counters are read twice a
//! second (`crate::xbox::overlay_stats`); the picture is drawn again ten
//! times a second.
//!
//! **How it is drawn.** GDI draws the panel, with an anti-aliased system
//! font, into a bitmap the size it shows at (it scales with the frame's
//! height). Its pixels are converted to the back buffer's format into one
//! of [`SLOTS`] upload buffers made once with the presenter, and copied
//! into the back buffer after the frame (`CopyTextureRegion`). A slot
//! that already holds the current picture is copied again with no write
//! (the GPU only reads it); otherwise a slot is written only when the GPU
//! has finished every submission that read it. When none is free, the
//! newest picture written is copied. Nothing is allocated per frame; the
//! bitmap is made again only when the frame's size changes its scale.
//!
//! **What it does not do.** Captures (`PVI_CAPTURE`) are of the title's
//! frame, before the panel. Formats other than the swap chain's four
//! (8-bit RGBA and BGRA, 10-bit RGB, 16-bit float) get no panel. GPU load,
//! temperatures and clocks are not read: that needs the GPU vendor's own
//! library. `PVI_FPS_OVERLAY=0` turns the panel off.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BOX, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC,
};

use crate::error::{GpuError, Result};
use crate::xbox::overlay_panel::{GRAPH_BARS, MAX_QUARTERS, Panel, Reading, panel_size};
use crate::xbox::overlay_stats::{FrameMeter, Sampler};

/// The variable that turns the panel off (`0`, `off` or `false`).
pub const ENV_FPS_OVERLAY: &str = "PVI_FPS_OVERLAY";

/// Upload buffers the panel rotates through.
pub(crate) const SLOTS: usize = 4;
/// The longest line of text, in characters.
const MAX_CHARS: usize = 48;
/// Frame lines per quarter of scale: 1080 lines draw at scale 1.
const LINES_PER_QUARTER: u32 = 270;
/// The largest texel, in bytes.
const MAX_TEXEL: u32 = 8;
/// How often the counters are read.
const SAMPLE_EVERY: Duration = Duration::from_millis(500);
/// How often the picture is drawn again.
const DRAW_EVERY: Duration = Duration::from_millis(100);

/// The panel could not be drawn.
static NOT_DRAWN: RateLimited = RateLimited::new("the performance panel is not drawn");

/// Whether the panel is drawn in this process, read once.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let off = std::env::var_os(ENV_FPS_OVERLAY).is_some_and(|v| {
            let v = v.to_string_lossy();
            matches!(v.trim(), "0" | "off" | "false")
        });
        !off
    })
}

/// A line of text in a fixed buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Line {
    bytes: [u8; MAX_CHARS],
    len: usize,
}

impl Default for Line {
    fn default() -> Self {
        Self::new()
    }
}

impl Line {
    /// An empty line.
    pub(crate) const fn new() -> Self {
        Self {
            bytes: [0; MAX_CHARS],
            len: 0,
        }
    }

    /// The characters held.
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

impl core::fmt::Write for Line {
    /// Appends what fits; the rest is dropped.
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for &b in s.as_bytes() {
            if self.len == MAX_CHARS {
                break;
            }
            self.bytes[self.len] = b;
            self.len += 1;
        }
        Ok(())
    }
}

/// The scale for a frame `height` lines high, in quarters.
pub(crate) fn quarters(height: u32) -> u32 {
    (height / LINES_PER_QUARTER).clamp(crate::xbox::overlay_panel::MIN_QUARTERS, MAX_QUARTERS)
}

/// How a back buffer format holds the panel's pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Texels {
    Rgba8,
    Bgra8,
    Rgb10,
    Half,
}

impl Texels {
    /// The texels of `format`, or `None` when the panel does not draw in
    /// it.
    pub(crate) fn of(format: DXGI_FORMAT) -> Option<Self> {
        match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Some(Self::Rgba8),
            DXGI_FORMAT_B8G8R8A8_UNORM => Some(Self::Bgra8),
            DXGI_FORMAT_R10G10B10A2_UNORM => Some(Self::Rgb10),
            DXGI_FORMAT_R16G16B16A16_FLOAT => Some(Self::Half),
            _ => None,
        }
    }

    /// Bytes a texel.
    const fn bytes(self) -> u32 {
        match self {
            Self::Half => 8,
            _ => 4,
        }
    }
}

/// Each sRGB byte as a linear 16-bit float.
fn half_table() -> [u16; 256] {
    let mut table = [0; 256];
    for (c, slot) in (0_u8..=255).zip(table.iter_mut()) {
        *slot = half((f32::from(c) / 255.0).powf(2.2));
    }
    table
}

/// `v` (0 to 1) as a 16-bit float; values too small for a normal one
/// are 0.
pub(crate) fn half(v: f32) -> u16 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    let bits = v.min(1.0).to_bits();
    let exponent = i32::try_from(bits >> 23 & 0xff).unwrap_or(0) - 127 + 15;
    if exponent <= 0 {
        return 0;
    }
    let exponent = u32::try_from(exponent).unwrap_or(0);
    u16::try_from(exponent << 10 | (bits >> 13 & 0x3ff)).unwrap_or(0)
}

/// Where the panel goes in a back buffer: its size in pixels, its row
/// pitch in its upload buffer, and its corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pitch: u32,
    pub(crate) at: u32,
}

impl Placement {
    /// A panel of `panel` pixels in a back buffer of `size`, cut to fit
    /// it; `None` when nothing of it fits.
    pub(crate) fn new(panel: (u32, u32), size: (u32, u32), texels: Texels) -> Option<Self> {
        let at = 3 * quarters(size.1);
        let width = panel.0.min(size.0.checked_sub(at)?);
        let height = panel.1.min(size.1.checked_sub(at)?);
        if width == 0 || height == 0 {
            return None;
        }
        let pitch = (width * texels.bytes()).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        Some(Self {
            width,
            height,
            pitch,
            at,
        })
    }
}

/// Bytes an upload slot holds: the panel at the largest scale and texel.
pub(crate) const SLOT_BYTES: u64 = {
    let (w, h) = panel_size(MAX_QUARTERS);
    let row = (w * MAX_TEXEL).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    row as u64 * h as u64
};

/// Writes `pixels` (`0x00RRGGBB`, rows `panel_width` long) at `place` as
/// `texels` into `out`, rows `place.pitch` apart; `halves` turns sRGB
/// bytes into 16-bit floats.
pub(crate) fn convert(
    pixels: &[u32],
    panel_width: u32,
    (place, texels): (Placement, Texels),
    halves: &[u16; 256],
    out: &mut [u8],
) {
    let pitch = usize::try_from(place.pitch).unwrap_or(0);
    let (width, height) = (to_usize(place.width), to_usize(place.height));
    let stride = to_usize(panel_width);
    let texel = to_usize(texels.bytes());
    assert!(pitch * height <= out.len() && width * texel <= pitch && width <= stride);
    assert!(stride * height <= pixels.len());
    for y in 0..height {
        let from = &pixels[y * stride..y * stride + width];
        let to = &mut out[y * pitch..y * pitch + width * texel];
        for (p, t) in from.iter().zip(to.chunks_exact_mut(texel)) {
            let [b, g, r, _] = p.to_le_bytes();
            match texels {
                Texels::Rgba8 => t.copy_from_slice(&[r, g, b, 0xff]),
                Texels::Bgra8 => t.copy_from_slice(&[b, g, r, 0xff]),
                Texels::Rgb10 => {
                    let ten = |c: u8| u32::from(c) << 2 | u32::from(c) >> 6;
                    let word = ten(r) | ten(g) << 10 | ten(b) << 20 | 3 << 30;
                    t.copy_from_slice(&word.to_le_bytes());
                }
                Texels::Half => {
                    let h = |c: u8| u64::from(halves[usize::from(c)]);
                    let word = h(r) | h(g) << 16 | h(b) << 32 | u64::from(half(1.0)) << 48;
                    t.copy_from_slice(&word.to_le_bytes());
                }
            }
        }
    }
}

/// A `u32` as an index.
fn to_usize(v: u32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// One upload buffer: the picture it holds and the last submission that
/// read it.
#[derive(Debug)]
struct Slot {
    buffer: ID3D12Resource,
    mapped: *mut u8,
    held: Option<(u64, Placement, Texels)>,
    read_by: u64,
}

// SAFETY: the mapping is the slot's own, written only by the presenter
// that owns the slot, which one thread at a time holds (`PresentSlot`).
unsafe impl Send for Slot {}

/// The panel of one presenter.
#[derive(Debug)]
pub(crate) struct Overlay {
    meter: FrameMeter,
    sampler: Sampler,
    reading: Reading,
    panel: Option<Panel>,
    bars: [f32; GRAPH_BARS],
    halves: [u16; 256],
    /// Which drawing of the panel it holds.
    generation: u64,
    sampled: Option<Instant>,
    drawn: Option<Instant>,
    slots: Vec<Slot>,
    next: usize,
    /// The slot written last.
    newest: Option<usize>,
    /// The slot the frame being recorded uses, until it is submitted.
    pending: Option<usize>,
}

impl Overlay {
    /// A panel with its upload buffers made on `device`.
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        let mut slots = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            let buffer = upload_buffer(device)?;
            let mut mapped: *mut core::ffi::c_void = core::ptr::null_mut();
            // SAFETY: maps subresource 0 of a live upload buffer; it stays
            // mapped while the buffer lives (upload heaps allow it).
            unsafe { buffer.Map(0, None, Some(&raw mut mapped)) }
                .map_err(|e| GpuError::call("Map(overlay)", &e))?;
            slots.push(Slot {
                buffer,
                mapped: mapped.cast(),
                held: None,
                read_by: 0,
            });
        }
        Ok(Self {
            meter: FrameMeter::new(),
            sampler: Sampler::new(crate::xbox::counters::adapter_of(device)),
            reading: Reading::default(),
            panel: None,
            bars: [0.0; GRAPH_BARS],
            halves: half_table(),
            generation: 0,
            sampled: None,
            drawn: None,
            slots,
            next: 0,
            newest: None,
            pending: None,
        })
    }

    /// The panel for a frame `height` lines high, made again when its
    /// scale changes; `None` when it cannot be made.
    fn panel_for(&mut self, height: u32) -> Option<&mut Panel> {
        let want = quarters(height);
        if self.panel.as_ref().is_none_or(|p| p.quarters() != want) {
            self.panel = None;
            match Panel::new(want) {
                Ok(p) => {
                    self.panel = Some(p);
                    self.drawn = None;
                }
                Err(error) => {
                    if let Some(count) = NOT_DRAWN.tick() {
                        tracing::warn!(%error, count, "{}", NOT_DRAWN.message());
                    }
                }
            }
        }
        self.panel.as_mut()
    }

    /// Counts a present at `now`, with `recorded` (draws, dispatches and
    /// mesh dispatches per frame), and draws the picture again when due.
    fn update(&mut self, now: Instant, recorded: [u64; 3], height: u32) {
        self.meter.tick(now);
        let due = |last: Option<Instant>, every| {
            last.is_none_or(|t| now.saturating_duration_since(t) >= every)
        };
        if due(self.sampled, SAMPLE_EVERY) {
            self.sampler.sample(&mut self.reading);
            (self.reading.fps, self.reading.frame_ms) = self.meter.rate();
            self.reading.recorded = recorded;
            self.sampled = Some(now);
        }
        if self.panel_for(height).is_none() || !due(self.drawn, DRAW_EVERY) {
            return;
        }
        let count = self.meter.bars(&mut self.bars);
        if let Some(panel) = self.panel.as_mut() {
            panel.draw(&self.reading, &self.bars[..count]);
            self.generation += 1;
            self.drawn = Some(now);
        }
    }

    /// Counts a present at `now` and records the panel over back buffer
    /// `back` (in its copy destination state) of `size` and `format` on
    /// `list`. `completed` is the queue's completed fence value, and
    /// `recorded` the draws, dispatches and mesh dispatches per frame.
    pub(crate) fn record(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        (size, format): ((u32, u32), DXGI_FORMAT),
        (now, completed, recorded): (Instant, u64, [u64; 3]),
    ) {
        self.update(now, recorded, size.1);
        self.pending = None;
        let Some(texels) = Texels::of(format) else {
            return;
        };
        let Some(panel) = self.panel.as_ref() else {
            return;
        };
        let Some(place) = Placement::new(panel.size(), size, texels) else {
            return;
        };
        let Some(index) = self.slot_for((self.generation, place, texels), completed) else {
            return;
        };
        copy(list, back, &self.slots[index].buffer, place, format);
        self.pending = Some(index);
    }

    /// The slot to copy `picture` from: one that holds it, else a free
    /// one written with it, else the newest written with the same
    /// placement.
    fn slot_for(&mut self, picture: (u64, Placement, Texels), completed: u64) -> Option<usize> {
        if let Some(i) = self.slots.iter().position(|s| s.held == Some(picture)) {
            return Some(i);
        }
        let free = (0..SLOTS)
            .map(|k| (self.next + k) % SLOTS)
            .find(|&i| self.slots[i].read_by <= completed);
        let Some(index) = free else {
            let newest = self.newest?;
            let held = self.slots[newest].held?;
            return (held.1 == picture.1 && held.2 == picture.2).then_some(newest);
        };
        let panel = self.panel.as_ref()?;
        let slot = &mut self.slots[index];
        let bytes = usize::try_from(SLOT_BYTES).unwrap_or(0);
        // SAFETY: the slot's mapping is `SLOT_BYTES` long and no GPU work
        // reads it (every submission that read it has completed).
        let out = unsafe { core::slice::from_raw_parts_mut(slot.mapped, bytes) };
        let where_ = (picture.1, picture.2);
        convert(panel.pixels(), panel.size().0, where_, &self.halves, out);
        slot.held = Some(picture);
        self.newest = Some(index);
        self.next = (index + 1) % SLOTS;
        Some(index)
    }

    /// Notes that the frame recorded last went out as submission `ticket`.
    pub(crate) fn submitted(&mut self, ticket: u64) {
        if let Some(index) = self.pending.take() {
            let slot = &mut self.slots[index];
            slot.read_by = slot.read_by.max(ticket);
        }
    }
}

/// An upload buffer of [`SLOT_BYTES`].
fn upload_buffer(device: &ID3D12Device) -> Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: SLOT_BYTES,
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
    // SAFETY: a committed upload buffer on a live device; the pointers
    // outlive the call.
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
    .map_err(|e| GpuError::call("CreateCommittedResource(overlay)", &e))?;
    buffer.ok_or(GpuError::Call {
        call: "CreateCommittedResource(overlay)",
        hresult: 0,
    })
}

/// Records the copy of the panel at `place` from `upload` into `back`.
fn copy(
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    upload: &ID3D12Resource,
    place: Placement,
    format: DXGI_FORMAT,
) {
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(back.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(upload.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: place.width,
                    Height: place.height,
                    Depth: 1,
                    RowPitch: place.pitch,
                },
            },
        },
    };
    let area = D3D12_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: place.width,
        bottom: place.height,
        back: 1,
    };
    // SAFETY: copies a footprint of the upload buffer that lies in it
    // (`SLOT_BYTES` bounds every placement) into the back buffer, inside
    // it (`Placement::new` cuts it to fit), both in their copy states, on
    // an open list.
    unsafe {
        list.CopyTextureRegion(
            &raw const to,
            place.at,
            place.at,
            0,
            &raw const from,
            Some(&raw const area),
        );
    }
    drop(core::mem::ManuallyDrop::into_inner(to.pResource));
    drop(core::mem::ManuallyDrop::into_inner(from.pResource));
}

#[cfg(test)]
#[path = "overlay_tests.rs"]
mod tests;
