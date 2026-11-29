//! The panel's picture: its font, rows and graph, on synthetic readings.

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

/// The colours present in the cell of row `y`, column `col`.
fn cell_colours(canvas: &Canvas, col: usize, y: usize) -> Vec<u8> {
    let mut seen = Vec::new();
    for dy in 0..GLYPH_H {
        for dx in 0..GLYPH_W {
            let c = canvas.at(1 + col * CELL_W + dx, y + dy);
            if !seen.contains(&c) {
                seen.push(c);
            }
        }
    }
    seen.sort_unstable();
    seen
}

#[test]
fn a_one_lights_its_stem_and_nothing_beside_it() {
    let mut canvas = Canvas::new();
    canvas.text(0, 1, b"1", Colour::White);
    for dy in 0..GLYPH_H {
        assert_eq!(
            canvas.at(3, 1 + dy),
            Colour::White as u8,
            "row {dy} of the stem"
        );
    }
    assert_eq!(canvas.at(0, 4), Colour::Back as u8, "the margin is dark");
    assert_eq!(
        canvas.at(6, 4),
        Colour::Back as u8,
        "the gap after the glyph is dark"
    );
}

#[test]
fn every_character_the_panel_writes_has_a_glyph() {
    for c in b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.-%/:" {
        assert_ne!(glyph(*c), [0; GLYPH_H], "{}", char::from(*c));
    }
    assert_eq!(glyph(b' '), [0; GLYPH_H]);
}

#[test]
fn lower_case_is_drawn_as_upper_case() {
    let (mut a, mut b) = (Canvas::new(), Canvas::new());
    a.text(0, 1, b"rtx", Colour::White);
    b.text(0, 1, b"RTX", Colour::White);
    assert_eq!(a.pixels, b.pixels);
}

#[test]
fn text_past_the_row_s_end_is_dropped() {
    let mut canvas = Canvas::new();
    canvas.text(COLS - 1, 1, b"88", Colour::White);
    assert!(canvas.row(4).contains(&(Colour::White as u8)));
    assert_eq!(canvas.at(WIDTH - 1, 4), Colour::Back as u8);
}

#[test]
fn each_row_s_label_has_its_colour_and_its_value_is_white() {
    let mut canvas = Canvas::new();
    canvas.draw(&reading(), &[]);
    let labels = [
        Colour::Gpu,
        Colour::Vram,
        Colour::Cpu,
        Colour::Ram,
        Colour::Fps,
    ];
    for (i, colour) in labels.into_iter().enumerate() {
        let y = 1 + i * ROW_H;
        assert_eq!(
            cell_colours(&canvas, 0, y),
            vec![Colour::Back as u8, colour as u8],
            "row {i}"
        );
        let value = cell_colours(&canvas, VALUE_COL, y);
        assert!(value.contains(&(Colour::White as u8)), "row {i}'s value");
    }
}

#[test]
fn the_graph_puts_the_newest_frame_at_the_right_and_scales_to_the_slowest() {
    let mut canvas = Canvas::new();
    let mut bars = [33.3_f32; 10];
    bars[9] = 80.0;
    canvas.draw(&reading(), &bars);
    let bottom = GRAPH_TOP + GRAPH_H - 1;
    let height = |x: usize| {
        (0..GRAPH_H - 1)
            .take_while(|dy| canvas.at(x, bottom - dy) == Colour::Graph as u8)
            .count()
    };
    assert_eq!(
        height(GRAPH_BARS),
        GRAPH_H - 1,
        "the slowest frame fills the graph"
    );
    let usual = height(GRAPH_BARS - 1);
    assert!(
        usual > 0 && usual < (GRAPH_H - 1) / 2,
        "33 ms under an 80 ms ceiling: {usual}"
    );
    assert_eq!(height(GRAPH_BARS - 10), 0, "no bar before the oldest frame");
}

#[test]
fn a_graph_of_fast_frames_keeps_its_floor() {
    assert_eq!(bar_height(20.0, GRAPH_FLOOR_MS), 12);
    assert_eq!(bar_height(0.0, GRAPH_FLOOR_MS), 1, "any frame shows");
    assert_eq!(bar_height(500.0, GRAPH_FLOOR_MS), GRAPH_H - 1);
}

#[test]
fn drawing_again_clears_the_last_picture() {
    let mut canvas = Canvas::new();
    canvas.draw(&reading(), &[200.0; GRAPH_BARS]);
    canvas.draw(&reading(), &[]);
    let bottom = GRAPH_TOP + GRAPH_H - 1;
    assert_eq!(canvas.at(GRAPH_BARS, bottom - 1), Colour::Back as u8);
}
