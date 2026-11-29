//! The panel's picture, drawn by GDI on this machine: its colours, its
//! anti-aliased text, its graph and its scale.

use super::*;

fn reading() -> Reading {
    let mut adapter = Line::new();
    adapter.write_str("RTX 3060").unwrap();
    Reading {
        adapter,
        vram: (6 << 30, 11 << 30),
        cpu: (18.0, 34.0),
        ram: (13 << 30, 21 << 30, 32 << 30),
        fps: 30.0,
        frame_ms: 33.3,
        recorded: [25, 300, 0],
    }
}

/// The pixels of the panel's rectangle at scale-1 `(left, top, width,
/// height)`.
fn area(panel: &Panel, (left, top, width, height): (u32, u32, u32, u32)) -> Vec<u32> {
    let quarters = panel.quarters();
    let (stride, _) = panel.size();
    let scaled = |v: u32| v * quarters / 4;
    let pixels = panel.pixels();
    let mut out = Vec::new();
    for row in scaled(top)..scaled(top + height) {
        for col in scaled(left)..scaled(left + width) {
            out.push(pixels[usize::try_from(row * stride + col).unwrap()] & 0x00ff_ffff);
        }
    }
    out
}

#[test]
fn the_panel_is_its_background_before_text_and_scales_by_quarters() {
    let mut panel = Panel::new(4).unwrap();
    assert_eq!(panel.size(), (WIDTH, HEIGHT));
    panel.draw(&reading(), &[]);
    let corner = area(&panel, (0, 0, 4, 4));
    assert!(
        corner.iter().all(|&p| p == BACK.0),
        "the corner is background"
    );
    assert_eq!(Panel::new(8).unwrap().size(), (WIDTH * 2, HEIGHT * 2));
    assert_eq!(Panel::new(100).unwrap().quarters(), MAX_QUARTERS);
}

#[test]
fn a_label_is_drawn_in_its_colour_with_anti_aliased_edges() {
    let mut panel = Panel::new(8).unwrap();
    panel.draw(&reading(), &[]);
    let label = area(&panel, (PAD, PAD, 40, ROW));
    assert!(label.contains(&GPU.0), "the GPU label's own colour");
    let between = label.iter().filter(|&&p| p != GPU.0 && p != BACK.0).count();
    assert!(
        between > 0,
        "edges blend between the label and the background"
    );
}

#[test]
fn values_are_white() {
    let mut panel = Panel::new(4).unwrap();
    panel.draw(&reading(), &[]);
    let value = area(&panel, (VALUE_X, PAD, 80, ROW));
    assert!(value.contains(&WHITE.0));
}

#[test]
fn the_graph_puts_the_newest_frame_at_the_right_with_room_above_the_slowest() {
    let mut panel = Panel::new(4).unwrap();
    let mut bars = [33.3_f32; 10];
    bars[9] = 80.0;
    panel.draw(&reading(), &bars);
    let top = PAD + TOP_ROWS * ROW + GAP;
    let right = WIDTH - PAD - 1;
    let column = |x: u32| area(&panel, (x, top, 1, GRAPH_H));
    let height = |x: u32| column(x).iter().filter(|&&p| p != GRAPH_FLOOR.0).count();
    // 80 ms under a ceiling of 100 ms, 33.3 ms under it too.
    assert_eq!(height(right), 40, "the slowest frame");
    assert_eq!(height(right - 1), 17, "a usual frame");
    let newest = column(right);
    assert_eq!(
        newest[GRAPH_H as usize - 40],
        GRAPH.0,
        "a bright line tops the bar"
    );
    assert_eq!(
        newest[GRAPH_H as usize - 1],
        GRAPH_FILL.0,
        "a dim fill under it"
    );
    assert_eq!(height(right - 10), 0, "no bar before the oldest frame");
}

#[test]
fn bars_have_a_floor_and_a_ceiling() {
    assert_eq!(bar_height(20.0, GRAPH_FLOOR_MS, 50), 25);
    assert_eq!(bar_height(0.0, GRAPH_FLOOR_MS, 50), 1, "any frame shows");
    assert_eq!(bar_height(500.0, GRAPH_FLOOR_MS, 50), 50);
}

#[test]
fn drawing_again_clears_the_last_picture() {
    let mut panel = Panel::new(4).unwrap();
    panel.draw(&reading(), &[200.0; GRAPH_BARS]);
    panel.draw(&reading(), &[]);
    let top = PAD + TOP_ROWS * ROW + GAP;
    let graph = area(&panel, (PAD, top, WIDTH - 2 * PAD, GRAPH_H));
    assert!(graph.iter().all(|&p| p == GRAPH_FLOOR.0));
}

#[test]
fn colours_become_gdi_s_order() {
    assert_eq!(Rgb(0x0012_3456).colorref(), 0x0056_3412);
}
