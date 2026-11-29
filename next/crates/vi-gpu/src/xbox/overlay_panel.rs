//! The performance panel's picture: a fixed canvas of font pixels, each a
//! colour index, laid out as rows of coloured labels and white values
//! and a frame-time graph, drawn with a 5 x 7 font of our own.
//!
//! **Layout.** Five rows: the adapter, its video memory, CPU use (this
//! process and the whole system), memory (this process's commit, and the
//! system's in use of its total), frames a second and the frame time.
//! Then a graph of the latest frame times, one font pixel a frame, scaled
//! to the slowest of them (at least [`GRAPH_FLOOR_MS`]), then the fastest
//! and slowest frame shown, and the draws, dispatches and mesh dispatches
//! recorded per frame.
//!
//! Drawing writes only into the canvas: no allocation, every loop bounded
//! by the canvas's size.

use core::fmt::Write as _;

use crate::xbox::overlay::Line;

/// Characters a row holds.
pub(crate) const COLS: usize = 26;
/// The canvas's width and height, in font pixels.
pub(crate) const WIDTH: usize = 1 + COLS * CELL_W;
pub(crate) const HEIGHT: usize = GRAPH_TOP + GRAPH_H + 2 + 2 * ROW_H;
/// Frames the graph shows.
pub(crate) const GRAPH_BARS: usize = WIDTH - 2;
/// The graph's least height, in milliseconds.
pub(crate) const GRAPH_FLOOR_MS: f32 = 40.0;

/// A glyph's size, and a character cell's width.
const GLYPH_W: usize = 5;
const GLYPH_H: usize = 7;
const CELL_W: usize = GLYPH_W + 1;
/// A row's height: the glyph and two rows of space.
const ROW_H: usize = GLYPH_H + 2;
/// Rows above the graph.
const TOP_ROWS: usize = 5;
/// Where the graph starts, and its height.
const GRAPH_TOP: usize = 1 + TOP_ROWS * ROW_H;
const GRAPH_H: usize = 24;
/// The tallest bar, above the graph's floor row.
const GRAPH_TOP_BAR: f32 = 23.0;
const _: () = assert!(GRAPH_H - 1 == 23);
/// The column values start at.
const VALUE_COL: usize = 5;

/// A canvas pixel's colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Colour {
    /// The panel's background.
    Back = 0,
    /// Values.
    White,
    /// The adapter row's label.
    Gpu,
    /// The CPU row's label.
    Cpu,
    /// The video memory row's label.
    Vram,
    /// The memory row's label.
    Ram,
    /// The frame row's label.
    Fps,
    /// The graph's bars.
    Graph,
    /// Secondary text and the graph's floor.
    Dim,
}

/// Colours there are.
pub(crate) const COLOURS: usize = 9;

/// Each colour's sRGB value, by index.
pub(crate) const RGB: [[u8; 3]; COLOURS] = [
    [0x14, 0x14, 0x18],
    [0xf2, 0xf2, 0xf2],
    [0x5c, 0xd6, 0x7a],
    [0x4f, 0xa8, 0xf0],
    [0xc0, 0x7a, 0xf0],
    [0xf0, 0x86, 0xb4],
    [0xf5, 0xc5, 0x42],
    [0xf5, 0x9a, 0x42],
    [0x80, 0x80, 0x8a],
];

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

/// The panel's pixels.
#[derive(Clone, Debug)]
pub(crate) struct Canvas {
    pixels: [u8; WIDTH * HEIGHT],
}

impl Canvas {
    /// A blank canvas.
    pub(crate) const fn new() -> Self {
        Self {
            pixels: [0; WIDTH * HEIGHT],
        }
    }

    /// The colour index of font pixel (`x`, `y`).
    #[cfg(test)]
    pub(crate) fn at(&self, x: usize, y: usize) -> u8 {
        debug_assert!(x < WIDTH && y < HEIGHT);
        self.pixels[y * WIDTH + x]
    }

    /// Row `y` of the canvas.
    pub(crate) fn row(&self, y: usize) -> &[u8] {
        &self.pixels[y * WIDTH..(y + 1) * WIDTH]
    }

    /// Draws `reading` and the frame times `bars` (milliseconds, oldest
    /// first).
    pub(crate) fn draw(&mut self, reading: &Reading, bars: &[f32]) {
        self.pixels.fill(Colour::Back as u8);
        self.draw_rows(reading);
        let (fastest, slowest) = self.graph(bars);
        let y = GRAPH_TOP + GRAPH_H + 2;
        let mut l = Line::new();
        let _ = write!(l, "MIN {fastest:.1}  MAX {slowest:.1} MS");
        self.text(0, y, l.as_bytes(), Colour::Dim);
        let [draws, dispatches, mesh] = reading.recorded;
        let mut l = Line::new();
        let _ = write!(l, "DRAW {draws} DISP {dispatches} MESH {mesh}");
        self.text(0, y + ROW_H, l.as_bytes(), Colour::Dim);
    }

    /// The five labelled rows.
    fn draw_rows(&mut self, r: &Reading) {
        let gib = |bytes: u64| f64::from(u32::try_from(bytes >> 20).unwrap_or(u32::MAX)) / 1024.0;
        let rows: [(&[u8], Colour); TOP_ROWS] = [
            (b"GPU", Colour::Gpu),
            (b"VRAM", Colour::Vram),
            (b"CPU", Colour::Cpu),
            (b"RAM", Colour::Ram),
            (b"FPS", Colour::Fps),
        ];
        for (i, (label, colour)) in rows.into_iter().enumerate() {
            self.text(0, 1 + i * ROW_H, label, colour);
        }
        let value = |i: usize| 1 + i * ROW_H;
        self.text(VALUE_COL, value(0), r.adapter.as_bytes(), Colour::White);
        let mut l = Line::new();
        let _ = write!(l, "{:.2} / {:.2} GB", gib(r.vram.0), gib(r.vram.1));
        self.text(VALUE_COL, value(1), l.as_bytes(), Colour::White);
        self.pair(value(2), (r.cpu.0, "%"), (r.cpu.1, "%"));
        let mut l = Line::new();
        let _ = write!(l, "{:.1} GB", gib(r.ram.0));
        self.text(VALUE_COL, value(3), l.as_bytes(), Colour::White);
        let mut l = Line::new();
        let _ = write!(l, "{:.0}/{:.0} GB", gib(r.ram.1), gib(r.ram.2));
        self.text(VALUE_COL + 9, value(3), b"SYS", Colour::Dim);
        self.text(VALUE_COL + 13, value(3), l.as_bytes(), Colour::White);
        let mut l = Line::new();
        if r.fps > 0.0 {
            let _ = write!(l, "{:.0}", r.fps);
        } else {
            let _ = l.write_str("--");
        }
        self.text(VALUE_COL, value(4), l.as_bytes(), Colour::White);
        let mut l = Line::new();
        let _ = write!(l, "{:.1} MS", r.frame_ms);
        self.text(VALUE_COL + 6, value(4), l.as_bytes(), Colour::White);
    }

    /// Row `y`'s two percentages: this process's, then the system's.
    fn pair(&mut self, y: usize, own: (f32, &str), system: (f32, &str)) {
        let mut l = Line::new();
        let _ = write!(l, "{:.0}{}", own.0, own.1);
        self.text(VALUE_COL, y, l.as_bytes(), Colour::White);
        self.text(VALUE_COL + 9, y, b"SYS", Colour::Dim);
        let mut l = Line::new();
        let _ = write!(l, "{:.0}{}", system.0, system.1);
        self.text(VALUE_COL + 13, y, l.as_bytes(), Colour::White);
    }

    /// Draws the graph of `bars`, the newest at the right; the fastest
    /// and slowest of them (0 when there are none).
    fn graph(&mut self, bars: &[f32]) -> (f32, f32) {
        let bars = &bars[bars.len().saturating_sub(GRAPH_BARS)..];
        let slowest = bars.iter().copied().fold(0.0_f32, f32::max);
        let fastest = bars.iter().copied().reduce(f32::min).unwrap_or(0.0);
        let ceiling = ((slowest / 10.0).ceil() * 10.0).max(GRAPH_FLOOR_MS);
        let bottom = GRAPH_TOP + GRAPH_H - 1;
        for x in 1..=GRAPH_BARS {
            self.pixels[bottom * WIDTH + x] = Colour::Dim as u8;
        }
        let first = 1 + GRAPH_BARS - bars.len();
        for (i, &ms) in bars.iter().enumerate() {
            let height = bar_height(ms, ceiling);
            for dy in 0..height {
                self.pixels[(bottom - dy) * WIDTH + first + i] = Colour::Graph as u8;
            }
        }
        (fastest, slowest)
    }

    /// Writes `text` from column `col` with its top at `y`, as far as the
    /// row holds; lower case is drawn as upper case.
    pub(crate) fn text(&mut self, col: usize, y: usize, text: &[u8], colour: Colour) {
        for (i, &c) in text.iter().take(COLS.saturating_sub(col)).enumerate() {
            let left = 1 + (col + i) * CELL_W;
            let rows = glyph(c.to_ascii_uppercase());
            for (dy, bits) in rows.into_iter().enumerate() {
                for dx in 0..GLYPH_W {
                    if bits >> (GLYPH_W - 1 - dx) & 1 != 0 {
                        self.pixels[(y + dy) * WIDTH + left + dx] = colour as u8;
                    }
                }
            }
        }
    }
}

/// A bar's height for `ms` under `ceiling`, at least 1 for any frame.
fn bar_height(ms: f32, ceiling: f32) -> usize {
    let scaled = (ms / ceiling).clamp(0.0, 1.0) * GRAPH_TOP_BAR;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a value from 0 to `GRAPH_H - 1`, in range of `usize`"
    )]
    let height = scaled.round() as usize;
    height.clamp(1, GRAPH_H - 1)
}

/// The 5 x 7 glyph of `c`, one row a byte, its leftmost pixel in bit 4;
/// blank for a character the font lacks.
#[rustfmt::skip]
fn glyph(c: u8) -> [u8; GLYPH_H] {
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
        b'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        b'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        b'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        b'D' => [0x1e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1e],
        b'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        b'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        b'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        b'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        b'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        b'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        b'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        b'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        b'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        b'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        b'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        b'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        b'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0a],
        b'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        b'Y' => [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
        b'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        b'-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        b'%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        b'/' => [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00],
        b':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        _ => [0; GLYPH_H],
    }
}

#[cfg(test)]
#[path = "overlay_panel_tests.rs"]
mod tests;
