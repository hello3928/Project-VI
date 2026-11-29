//! The frame-rate overlay: the title's presents a second and the time
//! between them, drawn in the top-left corner of every presented frame.
//!
//! **What it shows.** `30 FPS 33.3 MS`: presents in the last second and
//! the mean interval between them, measured where the title presents
//! (`crate::xbox::present`), so it is the rate the player sees. The
//! reading changes twice a second, so it can be read.
//!
//! **How it is drawn.** The line is rasterized on the CPU with a 5 x 7
//! font of our own, white on a black box, scaled with the frame's height,
//! into one of [`SLOTS`] upload buffers made once with the presenter, and
//! copied into the back buffer after the frame (`CopyTextureRegion`). A
//! slot is written only when the GPU has finished the submission that
//! last read it; when none is free, the frame goes out without the
//! overlay. A slot keeps the line it holds, so an unchanged reading
//! writes nothing. Nothing is allocated per frame.
//!
//! **What it does not do.** Captures (`PVI_CAPTURE`) are of the title's
//! frame, before the overlay. Formats other than the swap chain's four
//! (8-bit RGBA and BGRA, 10-bit RGB, 16-bit float) get no overlay.
//! `PVI_FPS_OVERLAY=0` turns it off.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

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

/// The variable that turns the overlay off (`0`, `off` or `false`).
pub const ENV_FPS_OVERLAY: &str = "PVI_FPS_OVERLAY";

/// Upload buffers the overlay rotates through.
pub(crate) const SLOTS: usize = 4;
/// The longest line, in characters.
const MAX_CHARS: usize = 20;
/// A glyph's width and height in font pixels.
const GLYPH_W: u32 = 5;
const GLYPH_H: u32 = 7;
/// A character cell's width: the glyph and a column of space.
const CELL_W: u32 = GLYPH_W + 1;
/// The largest scale (screen pixels per font pixel).
const MAX_SCALE: u32 = 8;
/// Frame height per unit of scale: 1080 lines draw at 4.
const LINES_PER_SCALE: u32 = 270;
/// The largest texel, in bytes.
const MAX_TEXEL: u32 = 8;
/// Presents remembered; a second of them up to this rate.
const HISTORY: usize = 256;
/// How often the reading changes.
const REFRESH: Duration = Duration::from_millis(500);
/// The window the reading covers.
const WINDOW: Duration = Duration::from_secs(1);

/// Whether the overlay is drawn in this process, read once.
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

/// The presents of the last moments, and the reading they give.
#[derive(Debug)]
pub(crate) struct FrameMeter {
    times: [Option<Instant>; HISTORY],
    next: usize,
    line: Line,
    refreshed: Option<Instant>,
}

impl FrameMeter {
    /// A meter that has seen no present.
    pub(crate) const fn new() -> Self {
        Self {
            times: [None; HISTORY],
            next: 0,
            line: Line::new(),
            refreshed: None,
        }
    }

    /// Counts a present at `now`; the line to show.
    pub(crate) fn tick(&mut self, now: Instant) -> Line {
        self.times[self.next] = Some(now);
        self.next = (self.next + 1) % HISTORY;
        let due = self
            .refreshed
            .is_none_or(|t| now.saturating_duration_since(t) >= REFRESH);
        if due {
            self.line = reading(self.rate(now));
            self.refreshed = Some(now);
        }
        self.line
    }

    /// The intervals between presents within [`WINDOW`] of `now`, and the
    /// time they span: the oldest such present to the newest.
    fn rate(&self, now: Instant) -> (u32, Duration) {
        let mut count = 0_u32;
        let mut oldest = now;
        for t in self.times.iter().flatten() {
            if now.saturating_duration_since(*t) <= WINDOW {
                count += 1;
                oldest = oldest.min(*t);
            }
        }
        (
            count.saturating_sub(1),
            now.saturating_duration_since(oldest),
        )
    }
}

/// The line for `intervals` presents' worth of time `span`.
fn reading((intervals, span): (u32, Duration)) -> Line {
    use core::fmt::Write as _;
    let mut line = Line::new();
    if intervals == 0 || span.is_zero() {
        let _ = line.write_str("-- FPS");
        return line;
    }
    let seconds = span.as_secs_f64();
    let fps = f64::from(intervals) / seconds;
    let ms = seconds * 1000.0 / f64::from(intervals);
    let _ = write!(line, "{fps:.0} FPS {ms:.1} MS");
    line
}

/// The 5 x 7 glyph of `c`, one row a byte, its leftmost pixel in bit 4;
/// blank for a character the font lacks.
fn glyph(c: u8) -> [u8; 7] {
    match c {
        b'0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        b'1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        b'2' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
        b'3' => [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
        b'4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        b'5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        b'6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        b'7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        b'9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        b'-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        b'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        b'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        b'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        _ => [0; 7],
    }
}

/// Whether font pixel (`x`, `y`) of the box around `text` is lit: the box
/// has one font pixel of margin on every side.
pub(crate) fn lit(text: &[u8], x: u32, y: u32) -> bool {
    if x == 0 || y == 0 || y > GLYPH_H {
        return false;
    }
    let (cell, column) = ((x - 1) / CELL_W, (x - 1) % CELL_W);
    let Some(&c) = usize::try_from(cell).ok().and_then(|i| text.get(i)) else {
        return false;
    };
    let row = glyph(c)[usize::try_from(y - 1).unwrap_or(0)];
    column < GLYPH_W && row >> (GLYPH_W - 1 - column) & 1 != 0
}

/// The box around `chars` characters, in font pixels.
const fn box_units(chars: u32) -> (u32, u32) {
    (1 + chars * CELL_W, GLYPH_H + 2)
}

/// The scale for a frame `height` lines high.
pub(crate) fn scale(height: u32) -> u32 {
    (height / LINES_PER_SCALE).clamp(1, MAX_SCALE)
}

/// How a back buffer format holds white and black (opaque), or `None`
/// when the overlay does not draw in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ink {
    /// A 4-byte texel.
    Four { white: u32, black: u32 },
    /// An 8-byte texel.
    Eight { white: u64, black: u64 },
}

impl Ink {
    /// The ink of `format`.
    pub(crate) fn of(format: DXGI_FORMAT) -> Option<Self> {
        match format {
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM => Some(Self::Four {
                white: u32::MAX,
                black: 0xff00_0000,
            }),
            DXGI_FORMAT_R10G10B10A2_UNORM => Some(Self::Four {
                white: u32::MAX,
                black: 0xc000_0000,
            }),
            DXGI_FORMAT_R16G16B16A16_FLOAT => Some(Self::Eight {
                white: 0x3c00_3c00_3c00_3c00,
                black: 0x3c00_0000_0000_0000,
            }),
            _ => None,
        }
    }

    /// Bytes a texel.
    const fn bytes(self) -> u32 {
        match self {
            Self::Four { .. } => 4,
            Self::Eight { .. } => 8,
        }
    }
}

/// Where the overlay goes in a back buffer: its size in screen pixels,
/// its row pitch in its upload buffer, and its corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pitch: u32,
    pub(crate) at: u32,
    pub(crate) scale: u32,
}

impl Placement {
    /// The overlay of `chars` characters in a back buffer of `size`, cut
    /// to fit it; `None` when nothing of it fits.
    pub(crate) fn new(chars: usize, size: (u32, u32), ink: Ink) -> Option<Self> {
        let chars = u32::try_from(chars.min(MAX_CHARS)).ok()?;
        let scale = scale(size.1);
        let (w, h) = box_units(chars);
        let at = 2 * scale;
        let width = (w * scale).min(size.0.checked_sub(at)?);
        let height = (h * scale).min(size.1.checked_sub(at)?);
        if width == 0 || height == 0 {
            return None;
        }
        let pitch = (width * ink.bytes()).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        Some(Self {
            width,
            height,
            pitch,
            at,
            scale,
        })
    }
}

/// Bytes an upload slot holds: the largest overlay at the largest scale
/// and texel.
pub(crate) const SLOT_BYTES: u64 = {
    let (w, h) = box_units(MAX_CHARS_U32);
    let row = (w * MAX_SCALE * MAX_TEXEL).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    row as u64 * (h * MAX_SCALE) as u64
};

/// [`MAX_CHARS`] as the `u32` box sizes are counted in.
const MAX_CHARS_U32: u32 = 20;
const _: () = assert!(MAX_CHARS_U32 as usize == MAX_CHARS);

/// Writes `text` at `place` in `ink` into `out`, rows `place.pitch` apart.
pub(crate) fn rasterize(text: &[u8], place: Placement, ink: Ink, out: &mut [u8]) {
    let texel = usize::try_from(ink.bytes()).unwrap_or(4);
    let pitch = usize::try_from(place.pitch).unwrap_or(0);
    assert!(pitch * usize::try_from(place.height).unwrap_or(usize::MAX) <= out.len());
    for y in 0..place.height {
        let row = usize::try_from(y).unwrap_or(0) * pitch;
        for x in 0..place.width {
            let on = lit(text, x / place.scale, y / place.scale);
            let at = row + usize::try_from(x).unwrap_or(0) * texel;
            match ink {
                Ink::Four { white, black } => {
                    let word = if on { white } else { black };
                    out[at..at + 4].copy_from_slice(&word.to_le_bytes());
                }
                Ink::Eight { white, black } => {
                    let word = if on { white } else { black };
                    out[at..at + 8].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
    }
}

/// One upload buffer: what it holds and the submission that last read it.
#[derive(Debug)]
struct Slot {
    buffer: ID3D12Resource,
    mapped: *mut u8,
    held: Option<(Line, Placement, Ink)>,
    read_by: u64,
}

// SAFETY: the mapping is the slot's own, written only by the presenter
// that owns the slot, which one thread at a time holds (`PresentSlot`).
unsafe impl Send for Slot {}

/// The overlay of one presenter.
#[derive(Debug)]
pub(crate) struct Overlay {
    meter: FrameMeter,
    slots: Vec<Slot>,
    next: usize,
    /// The slot the frame being recorded uses, until it is submitted.
    pending: Option<usize>,
}

impl Overlay {
    /// An overlay with its upload buffers made on `device`.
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
            slots,
            next: 0,
            pending: None,
        })
    }

    /// Counts a present at `now` and records the overlay over back buffer
    /// `back` (in its copy destination state) of `size` and `format` on
    /// `list`, unless no slot is free of the GPU (`completed` is the
    /// queue's completed fence value).
    pub(crate) fn record(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        (size, format): ((u32, u32), DXGI_FORMAT),
        now: Instant,
        completed: u64,
    ) {
        let line = self.meter.tick(now);
        self.pending = None;
        let Some(ink) = Ink::of(format) else { return };
        let Some(place) = Placement::new(line.as_bytes().len(), size, ink) else {
            return;
        };
        let index = self.next;
        let slot = &mut self.slots[index];
        if slot.read_by > completed {
            return;
        }
        if slot.held != Some((line, place, ink)) {
            let bytes = usize::try_from(SLOT_BYTES).unwrap_or(0);
            // SAFETY: the slot's mapping is `SLOT_BYTES` long and no GPU
            // work reads it (its last reader has completed, checked above).
            let out = unsafe { core::slice::from_raw_parts_mut(slot.mapped, bytes) };
            rasterize(line.as_bytes(), place, ink, out);
            slot.held = Some((line, place, ink));
        }
        copy(list, back, &slot.buffer, place, format);
        self.pending = Some(index);
        self.next = (index + 1) % SLOTS;
    }

    /// Notes that the frame recorded last went out as submission `ticket`.
    pub(crate) fn submitted(&mut self, ticket: u64) {
        if let Some(index) = self.pending.take() {
            self.slots[index].read_by = ticket;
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

/// Records the copy of the overlay at `place` from `upload` into `back`.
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
