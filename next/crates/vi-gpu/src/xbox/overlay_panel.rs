//! The performance panel's picture, drawn by GDI into a 32-bit bitmap of
//! our own: rows of coloured labels and white values in Segoe UI with
//! grayscale anti-aliasing, a frame-time graph, and two lines of smaller
//! figures under it. The font is the system's; nothing of it is ours to
//! ship.
//!
//! **Layout** (at 1080 lines; it scales with the frame, in quarter
//! steps): five rows (the adapter, its video memory, CPU use of this
//! process and of the system, memory of this process and of the system,
//! frames a second and the frame time), a graph of the latest frame times
//! scaled to the slowest of them (at least [`GRAPH_FLOOR_MS`]), the
//! fastest and slowest frame shown, and the draws, dispatches and mesh
//! dispatches recorded per frame.
//!
//! The bitmap, its device context and the two fonts are made once per
//! scale and freed on drop. Drawing fills rectangles with `ExtTextOutW`'s
//! opaque mode, so it makes no brushes; text is encoded into a buffer on
//! the stack. Nothing is allocated per drawing.

use core::fmt::Write as _;

use windows_sys::Win32::Foundation::RECT;
use windows_sys::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLIP_DEFAULT_PRECIS,
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DIB_RGB_COLORS, DeleteDC,
    DeleteObject, ETO_OPAQUE, ExtTextOutW, FF_SWISS, FW_NORMAL, FW_SEMIBOLD, GdiFlush, HBITMAP,
    HDC, HFONT, HGDIOBJ, OUT_TT_PRECIS, SelectObject, SetBkColor, SetBkMode, SetTextColor,
    TRANSPARENT,
};

use crate::error::{GpuError, Result};
use crate::xbox::overlay::Line;

/// Frames the graph can show.
pub(crate) const GRAPH_BARS: usize = 300;
/// The graph's least height, in milliseconds.
pub(crate) const GRAPH_FLOOR_MS: f32 = 40.0;
/// The smallest and largest scale, in quarters.
pub(crate) const MIN_QUARTERS: u32 = 3;
pub(crate) const MAX_QUARTERS: u32 = 8;

/// The layout at scale 1, in pixels.
const WIDTH: u32 = 300;
const PAD: u32 = 10;
const ROW: u32 = 24;
const FONT: u32 = 19;
const SMALL_FONT: u32 = 15;
const SMALL_ROW: u32 = 19;
const VALUE_X: u32 = 72;
const SECOND_X: u32 = 166;
const GRAPH_H: u32 = 50;
const GAP: u32 = 6;
const TOP_ROWS: u32 = 5;
const HEIGHT: u32 = PAD + TOP_ROWS * ROW + GAP + GRAPH_H + GAP + 2 * SMALL_ROW + PAD;

/// The panel's size at `quarters` quarters of scale 1.
pub(crate) const fn panel_size(quarters: u32) -> (u32, u32) {
    (WIDTH * quarters / 4, HEIGHT * quarters / 4)
}

/// The longest run of text drawn at once, in UTF-16 units.
const MAX_TEXT: usize = 64;

/// A colour, as `0x00RRGGBB`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rgb(pub(crate) u32);

impl Rgb {
    /// GDI's form: `0x00BBGGRR`.
    const fn colorref(self) -> u32 {
        (self.0 & 0xff) << 16 | (self.0 & 0xff00) | (self.0 >> 16 & 0xff)
    }
}

/// The panel's colours.
pub(crate) const BACK: Rgb = Rgb(0x0012_1216);
pub(crate) const WHITE: Rgb = Rgb(0x00f2_f2f2);
pub(crate) const DIM: Rgb = Rgb(0x008a_8a96);
pub(crate) const GPU: Rgb = Rgb(0x005c_d67a);
pub(crate) const VRAM: Rgb = Rgb(0x00c0_7af0);
pub(crate) const CPU: Rgb = Rgb(0x004f_a8f0);
pub(crate) const RAM: Rgb = Rgb(0x00f0_86b4);
pub(crate) const FPS: Rgb = Rgb(0x00f5_c542);
pub(crate) const GRAPH: Rgb = Rgb(0x00f5_9a42);
pub(crate) const GRAPH_FLOOR: Rgb = Rgb(0x0022_2228);
pub(crate) const GRAPH_FILL: Rgb = Rgb(0x0058_3a1e);

/// What the panel shows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Reading {
    /// The adapter's name.
    pub(crate) adapter: Line,
    /// Video memory this process uses, and its budget, in bytes.
    pub(crate) vram: (u64, u64),
    /// CPU use in percent: this process (of all cores), the system.
    pub(crate) cpu: (f32, f32),
    /// This process's commit, the system's memory in use and its total,
    /// in bytes.
    pub(crate) ram: (u64, u64, u64),
    /// Frames a second and the mean frame time; 0 before there are two.
    pub(crate) fps: f32,
    pub(crate) frame_ms: f32,
    /// Draws, dispatches and mesh dispatches recorded per frame.
    pub(crate) recorded: [u64; 3],
}

/// Bytes as gibibytes.
fn gib(bytes: u64) -> f64 {
    f64::from(u32::try_from(bytes >> 20).unwrap_or(u32::MAX)) / 1024.0
}

/// The panel's bitmap and what GDI draws it with.
#[derive(Debug)]
pub(crate) struct Panel {
    dc: HDC,
    bitmap: HBITMAP,
    /// The bitmap the device context held before ours.
    old: HGDIOBJ,
    fonts: [HFONT; 2],
    /// The bitmap's pixels, `0x00RRGGBB`, rows top to bottom.
    bits: *const u32,
    quarters: u32,
}

// SAFETY: the panel's GDI objects are used by one thread at a time (the
// presenter that owns it, `crate::xbox::present::PresentSlot`), and GDI
// lets a memory device context be used from any thread.
unsafe impl Send for Panel {}

impl Panel {
    /// A panel at `quarters` quarters of scale 1 (clamped to
    /// [`MIN_QUARTERS`]..=[`MAX_QUARTERS`]).
    pub(crate) fn new(quarters: u32) -> Result<Self> {
        let quarters = quarters.clamp(MIN_QUARTERS, MAX_QUARTERS);
        // SAFETY: a memory device context compatible with the screen.
        let dc = unsafe { CreateCompatibleDC(core::ptr::null_mut()) };
        if dc.is_null() {
            return Err(GpuError::Call {
                call: "CreateCompatibleDC",
                hresult: 0,
            });
        }
        let mut panel = Self {
            dc,
            bitmap: core::ptr::null_mut(),
            old: core::ptr::null_mut(),
            fonts: [core::ptr::null_mut(); 2],
            bits: core::ptr::null(),
            quarters,
        };
        panel.make_bitmap()?;
        let px = |units: u32| i32::try_from(units * quarters / 4).unwrap_or(16);
        panel.fonts = [font(px(FONT))?, font(px(SMALL_FONT))?];
        // SAFETY: a live device context of ours.
        unsafe { SetBkMode(panel.dc, TRANSPARENT.cast_signed()) };
        Ok(panel)
    }

    /// Makes the bitmap and selects it into the device context.
    fn make_bitmap(&mut self) -> Result<()> {
        let (w, h) = self.size();
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: u32::try_from(size_of::<BITMAPINFOHEADER>()).unwrap_or(40),
                biWidth: i32::try_from(w).unwrap_or(0),
                biHeight: -i32::try_from(h).unwrap_or(0),
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: a top-down 32-bit bitmap the description fully gives;
        // GDI writes its pixels' address into `bits`.
        let bitmap = unsafe {
            CreateDIBSection(
                self.dc,
                &raw const info,
                DIB_RGB_COLORS,
                &raw mut bits,
                core::ptr::null_mut(),
                0,
            )
        };
        if bitmap.is_null() || bits.is_null() {
            return Err(GpuError::Call {
                call: "CreateDIBSection",
                hresult: 0,
            });
        }
        self.bitmap = bitmap;
        self.bits = bits.cast();
        // SAFETY: selects our bitmap into our device context; the one it
        // held is kept to put back on drop.
        self.old = unsafe { SelectObject(self.dc, bitmap) };
        Ok(())
    }

    /// The scale, in quarters.
    pub(crate) fn quarters(&self) -> u32 {
        self.quarters
    }

    /// The panel's size in pixels.
    pub(crate) fn size(&self) -> (u32, u32) {
        panel_size(self.quarters)
    }

    /// The pixels, `0x00RRGGBB`, rows top to bottom, once drawing is done.
    pub(crate) fn pixels(&self) -> &[u32] {
        let (w, h) = self.size();
        let count = usize::try_from(w * h).unwrap_or(0);
        // SAFETY: finishes GDI's drawing into the bitmap before it is read.
        unsafe { GdiFlush() };
        // SAFETY: the bitmap holds `w * h` pixels while the panel lives.
        unsafe { core::slice::from_raw_parts(self.bits, count) }
    }

    /// `units` at scale 1 in pixels at this panel's scale.
    fn px(&self, units: u32) -> i32 {
        i32::try_from(units * self.quarters / 4).unwrap_or(0)
    }

    /// Draws `reading` and the frame times `bars` (milliseconds, oldest
    /// first).
    pub(crate) fn draw(&mut self, reading: &Reading, bars: &[f32]) {
        let (w, h) = self.size();
        self.fill(0, 0, w, h, BACK);
        self.rows(reading);
        let (fastest, slowest) = self.graph(bars);
        let y = PAD + TOP_ROWS * ROW + GAP + GRAPH_H + GAP;
        let mut l = Line::new();
        let _ = write!(l, "min {fastest:.1} ms   max {slowest:.1} ms");
        self.text(PAD, y, l.as_bytes(), DIM, 1);
        let [draws, dispatches, mesh] = reading.recorded;
        let mut l = Line::new();
        let _ = write!(l, "draws {draws}   dispatches {dispatches}   mesh {mesh}");
        self.text(PAD, y + SMALL_ROW, l.as_bytes(), DIM, 1);
    }

    /// The five labelled rows.
    fn rows(&mut self, r: &Reading) {
        let labels: [(&[u8], Rgb); 5] = [
            (b"GPU", GPU),
            (b"VRAM", VRAM),
            (b"CPU", CPU),
            (b"RAM", RAM),
            (b"FPS", FPS),
        ];
        for (i, (label, colour)) in (0_u32..).zip(labels) {
            self.text(PAD, PAD + i * ROW, label, colour, 0);
        }
        let row = |i: u32| PAD + i * ROW;
        self.text(VALUE_X, row(0), r.adapter.as_bytes(), WHITE, 0);
        let mut l = Line::new();
        let _ = write!(l, "{:.2} / {:.1} GB", gib(r.vram.0), gib(r.vram.1));
        self.text(VALUE_X, row(1), l.as_bytes(), WHITE, 0);
        let mut l = Line::new();
        let _ = write!(l, "{:.0}%", r.cpu.0);
        self.text(VALUE_X, row(2), l.as_bytes(), WHITE, 0);
        let mut l = Line::new();
        let _ = write!(l, "{:.0}%", r.cpu.1);
        self.second(row(2), l.as_bytes());
        let mut l = Line::new();
        let _ = write!(l, "{:.1} GB", gib(r.ram.0));
        self.text(VALUE_X, row(3), l.as_bytes(), WHITE, 0);
        let mut l = Line::new();
        let _ = write!(l, "{:.0} / {:.0} GB", gib(r.ram.1), gib(r.ram.2));
        self.second(row(3), l.as_bytes());
        let mut l = Line::new();
        if r.fps > 0.0 {
            let _ = write!(l, "{:.0}", r.fps);
        } else {
            let _ = l.write_str("--");
        }
        self.text(VALUE_X, row(4), l.as_bytes(), WHITE, 0);
        let mut l = Line::new();
        let _ = write!(l, "{:.1} ms", r.frame_ms);
        self.text(SECOND_X, row(4), l.as_bytes(), WHITE, 0);
    }

    /// A system-wide figure in row `y`'s second column.
    fn second(&mut self, y: u32, value: &[u8]) {
        self.text(SECOND_X - 2, y + 3, b"SYS", DIM, 1);
        self.text(SECOND_X + 34, y, value, WHITE, 0);
    }

    /// Draws the graph of `bars`, the newest at the right; the fastest
    /// and slowest of the frames it shows (0 when there are none).
    fn graph(&mut self, bars: &[f32]) -> (f32, f32) {
        let top = self.px(PAD + TOP_ROWS * ROW + GAP);
        let height = self.px(GRAPH_H);
        let left = self.px(PAD);
        let width = self.px(WIDTH - 2 * PAD);
        let pixel = (self.quarters / 4).max(1);
        let shown =
            usize::try_from(width.max(0)).unwrap_or(0) / usize::try_from(pixel).unwrap_or(1);
        let bars = &bars[bars.len().saturating_sub(shown.min(GRAPH_BARS))..];
        self.fill_px(left, top, width, height, GRAPH_FLOOR);
        let slowest = bars.iter().copied().fold(0.0_f32, f32::max);
        let fastest = bars.iter().copied().reduce(f32::min).unwrap_or(0.0);
        let ceiling = ((slowest * 1.25 / 10.0).ceil() * 10.0).max(GRAPH_FLOOR_MS);
        let step = i32::try_from(pixel).unwrap_or(1);
        let right = left + width;
        let line = self.px(2).max(1);
        let count = i32::try_from(bars.len()).unwrap_or(0);
        for (i, &ms) in (0_i32..).zip(bars) {
            let bar = bar_height(ms, ceiling, height);
            let x = right - (count - i) * step;
            self.fill_px(x, top + height - bar, step, bar, GRAPH_FILL);
            self.fill_px(x, top + height - bar, step, line.min(bar), GRAPH);
        }
        (fastest, slowest)
    }

    /// Fills a rectangle given at scale 1.
    fn fill(&mut self, left: u32, top: u32, width: u32, height: u32, colour: Rgb) {
        let to_i32 = |v: u32| i32::try_from(v).unwrap_or(0);
        self.fill_px(
            to_i32(left),
            to_i32(top),
            to_i32(width),
            to_i32(height),
            colour,
        );
    }

    /// Fills a rectangle given in pixels.
    fn fill_px(&mut self, left: i32, top: i32, width: i32, height: i32, colour: Rgb) {
        let rect = RECT {
            left,
            top,
            right: left + width,
            bottom: top + height,
        };
        // SAFETY: sets our device context's fill colour.
        unsafe { SetBkColor(self.dc, colour.colorref()) };
        // SAFETY: an opaque fill of a rectangle of our bitmap through our
        // device context, with no text.
        unsafe {
            ExtTextOutW(
                self.dc,
                0,
                0,
                ETO_OPAQUE,
                &raw const rect,
                core::ptr::null(),
                0,
                core::ptr::null(),
            );
        }
    }

    /// Writes `text` with its top left at (`x`, `y`) at scale 1, in
    /// `colour`, with font `font` (0 the rows', 1 the small one).
    fn text(&mut self, x: u32, y: u32, text: &[u8], colour: Rgb, font: usize) {
        let mut wide = [0_u16; MAX_TEXT];
        let mut len = 0_u32;
        for (slot, &b) in wide.iter_mut().zip(text) {
            *slot = u16::from(b);
            len += 1;
        }
        let (x, y) = (self.px(x), self.px(y));
        // SAFETY: selects one of our fonts into our device context.
        unsafe { SelectObject(self.dc, self.fonts[font]) };
        // SAFETY: sets our device context's text colour.
        unsafe { SetTextColor(self.dc, colour.colorref()) };
        // SAFETY: our device context and `len` UTF-16 units of a buffer on
        // the stack.
        unsafe {
            ExtTextOutW(
                self.dc,
                x,
                y,
                0,
                core::ptr::null(),
                wide.as_ptr(),
                len,
                core::ptr::null(),
            );
        }
    }
}

impl Drop for Panel {
    fn drop(&mut self) {
        if !self.old.is_null() {
            // SAFETY: puts back the bitmap the device context held first,
            // so ours is free to delete.
            unsafe { SelectObject(self.dc, self.old) };
        }
        for object in self.fonts.into_iter().chain([self.bitmap]) {
            if !object.is_null() {
                // SAFETY: a font or bitmap of ours that no device context
                // holds selected any more and nothing else uses.
                unsafe { DeleteObject(object) };
            }
        }
        // SAFETY: our device context, used by nothing after this.
        unsafe { DeleteDC(self.dc) };
    }
}

/// Segoe UI, `height` pixels, grayscale anti-aliased.
fn font(height: i32) -> Result<HFONT> {
    let face: [u16; 9] = [
        u16::from(b'S'),
        u16::from(b'e'),
        u16::from(b'g'),
        u16::from(b'o'),
        u16::from(b'e'),
        u16::from(b' '),
        u16::from(b'U'),
        u16::from(b'I'),
        0,
    ];
    let weight = if height >= 14 { FW_SEMIBOLD } else { FW_NORMAL };
    // SAFETY: a font description; the face name is NUL-terminated and
    // outlives the call.
    let f = unsafe {
        CreateFontW(
            -height,
            0,
            0,
            0,
            weight.cast_signed(),
            0,
            0,
            0,
            u32::from(DEFAULT_CHARSET),
            u32::from(OUT_TT_PRECIS),
            u32::from(CLIP_DEFAULT_PRECIS),
            u32::from(ANTIALIASED_QUALITY),
            u32::from(FF_SWISS),
            face.as_ptr(),
        )
    };
    if f.is_null() {
        return Err(GpuError::Call {
            call: "CreateFontW",
            hresult: 0,
        });
    }
    Ok(f)
}

/// A bar's height in pixels for `ms` under `ceiling` in a graph `height`
/// pixels tall: at least 1 for any frame.
fn bar_height(ms: f32, ceiling: f32, height: i32) -> i32 {
    let tallest = height.max(1);
    let scaled = (ms / ceiling).clamp(0.0, 1.0) * f32::from(i16::try_from(tallest).unwrap_or(1));
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a value from 0 to the graph's height, which fits in `i32`"
    )]
    let bar = scaled.round() as i32;
    bar.clamp(1, tallest)
}

#[cfg(test)]
#[path = "overlay_panel_tests.rs"]
mod tests;
