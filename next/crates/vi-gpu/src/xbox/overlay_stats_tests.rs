//! What the panel reads: frame rates and times from synthetic presents,
//! and the system's counters on this machine.

use std::time::{Duration, Instant};

use super::*;

fn meter_of(start: Instant, gaps_ms: &[u64]) -> FrameMeter {
    let mut meter = FrameMeter::new();
    let mut at = start;
    meter.tick(at);
    for &gap in gaps_ms {
        at += Duration::from_millis(gap);
        meter.tick(at);
    }
    meter
}

#[test]
fn thirty_presents_a_second_read_as_30_fps_and_33_ms() {
    let mut meter = FrameMeter::new();
    let start = Instant::now();
    for i in 0..61 {
        meter.tick(start + Duration::from_micros(33_333) * i);
    }
    let (fps, ms) = meter.rate();
    assert!((fps - 30.0).abs() < 0.1, "{fps}");
    assert!((ms - 33.3).abs() < 0.1, "{ms}");
}

#[test]
fn one_present_gives_no_rate() {
    let meter = meter_of(Instant::now(), &[]);
    assert_eq!(meter.rate(), (0.0, 0.0));
}

#[test]
fn presents_older_than_a_second_are_not_counted() {
    // Ten presents 10 ms apart, then two 1,500 and 500 ms later.
    let meter = meter_of(
        Instant::now(),
        &[10, 10, 10, 10, 10, 10, 10, 10, 10, 1_500, 500],
    );
    let (fps, ms) = meter.rate();
    assert!((fps - 2.0).abs() < 0.01, "{fps}");
    assert!((ms - 500.0).abs() < 0.5, "{ms}");
}

#[test]
fn the_graph_gets_frame_times_oldest_first() {
    let meter = meter_of(Instant::now(), &[10, 20, 30]);
    let mut bars = [0.0; GRAPH_BARS];
    let n = meter.bars(&mut bars);
    assert_eq!(n, 3);
    for (got, want) in bars[..3].iter().zip([10.0, 20.0, 30.0]) {
        assert!((got - want).abs() < 0.01, "{got} for {want}");
    }
}

#[test]
fn the_graph_holds_its_width_of_frames_after_many() {
    let gaps = [16; 3 * GRAPH_BARS];
    let meter = meter_of(Instant::now(), &gaps);
    let mut bars = [0.0; GRAPH_BARS];
    assert_eq!(meter.bars(&mut bars), GRAPH_BARS);
    assert!(bars.iter().all(|ms| (ms - 16.0).abs() < 0.01));
}

#[test]
fn percentages_are_bounded() {
    assert!((percent(1, 4) - 25.0).abs() < f32::EPSILON);
    assert!((percent(5, 4) - 100.0).abs() < f32::EPSILON);
    assert!(percent(5, 0).abs() < f32::EPSILON);
}

#[test]
fn vendor_words_are_dropped_from_the_adapter_name() {
    use core::fmt::Write as _;
    let mut name = Line::new();
    name.write_str("NVIDIA GEFORCE RTX 3060").unwrap();
    assert_eq!(shorten(name).as_bytes(), b"RTX 3060");
}

#[test]
fn the_system_counters_read_this_machine() {
    let mut sampler = Sampler::new(None);
    std::thread::sleep(Duration::from_millis(50));
    let mut reading = Reading::default();
    sampler.sample(&mut reading);
    let (own, ram_used, ram_total) = reading.ram;
    assert!(own > 0 && ram_used > 0 && ram_total >= ram_used);
    assert!((0.0..=100.0).contains(&reading.cpu.0));
    assert!((0.0..=100.0).contains(&reading.cpu.1));
    assert_eq!(reading.vram, (0, 0), "no adapter, no video memory");
}
