//! The present trace and its summary, on notes of our own: what a frame's
//! writers are counted as, the walk back from the presented texture, and
//! the order skipped pipelines are named in.

use super::*;
use crate::xbox::present::MAX_PLANES;
use crate::xbox::present_report::{LOGGED_NODES, MAX_NODE_INPUTS, MAX_NODES, Report};

fn tex(address: u64) -> Tex {
    Tex {
        address,
        width: 64,
        height: 32,
        format: 28,
    }
}

/// A draw into `target`, reading `reads`, of the pipeline `hash`.
fn draw(target: u64, reads: &[u64], hash: u64, outcome: Outcome) -> Event {
    let mut targets = DrawTargets::default();
    targets.colour[0] = tex(target);
    let mut views = DrawViews::default();
    for &r in reads {
        views.note(tex(r), false);
    }
    Event {
        kind: CommandKind::Draw,
        outcome,
        hashes: ShaderHashes([hash, 0]),
        targets,
        views,
        build: None,
    }
}

/// A dispatch writing `writes` (none: its views are unknown).
fn dispatch(writes: &[u64], reads: &[u64], hash: u64, outcome: Outcome) -> Event {
    let mut views = DrawViews::default();
    for &w in writes {
        views.note(tex(w), true);
    }
    for &r in reads {
        views.note(tex(r), false);
    }
    Event {
        kind: CommandKind::Dispatch,
        outcome,
        hashes: ShaderHashes([hash, 0]),
        targets: DrawTargets::default(),
        views,
        build: None,
    }
}

/// Planes whose first presents the texture at `address`.
fn planes(address: u64) -> [Tex; MAX_PLANES] {
    let mut planes = [Tex::default(); MAX_PLANES];
    planes[0] = tex(address);
    planes
}

fn node(report: &Report, address: u64) -> &crate::xbox::present_report::Node {
    report
        .nodes
        .iter()
        .find(|n| n.tex.address == address)
        .expect("a node of the texture")
}

#[test]
fn views_are_noted_once_each_up_to_their_bounds() {
    let mut views = DrawViews::default();
    views.note(tex(0x1000), false);
    views.note(tex(0x1000), false);
    views.note(tex(0x1000), true);
    views.note(Tex::default(), false);
    assert_eq!(views.reads().count(), 1);
    assert_eq!(views.writes().count(), 1);
    for at in 0..2 * MAX_VIEW_READS as u64 {
        views.note(tex(0x2000 + at * 0x100), false);
    }
    assert_eq!(
        views.reads().count(),
        MAX_VIEW_READS,
        "past the bound, dropped"
    );
    views.clear();
    assert_eq!(views.reads().count() + views.writes().count(), 0);
}

#[test]
fn the_walk_goes_back_from_the_presented_texture_through_recorded_writers_inputs() {
    // present <- composite(scene) ; scene <- dispatch(lit) ; lit <- skipped draw.
    let events = [
        draw(0x30, &[], 0xa, Outcome::Refused),
        dispatch(&[0x20], &[0x30, 0x90], 0xb, Outcome::Recorded),
        draw(0x10, &[0x20], 0xc, Outcome::Recorded),
        draw(0x70, &[0x71], 0xd, Outcome::Recorded),
    ];
    let mut report = Report::new();
    report.sum(&events, &planes(0x10));
    assert_eq!(node(&report, 0x10).depth, Some(0));
    assert_eq!(node(&report, 0x20).depth, Some(1));
    assert_eq!(node(&report, 0x30).depth, Some(2));
    assert_eq!(
        node(&report, 0x90).depth,
        Some(2),
        "an input nothing wrote is a node of no writers"
    );
    assert_eq!(node(&report, 0x70).depth, None, "not on the chain");
    let lit = node(&report, 0x30);
    assert_eq!(lit.counts[0][Outcome::Refused as usize], 1);
    assert_eq!(lit.counts[0][Outcome::Recorded as usize], 0);
    assert!(
        !node(&report, 0x70).inputs.iter().any(|t| t.address == 0x30),
        "a skipped writer's reads are not inputs"
    );
    assert_eq!(report.chain.len(), 4, "each node once");
}

#[test]
fn skips_on_the_chain_come_first_nearest_the_presented_texture() {
    let events = [
        dispatch(&[], &[], 0x1, Outcome::Refused),
        dispatch(&[], &[], 0x1, Outcome::Refused),
        dispatch(&[], &[], 0x1, Outcome::Refused),
        draw(0x70, &[], 0x2, Outcome::Unbound),
        draw(0x30, &[], 0x3, Outcome::Refused),
        draw(0x20, &[0x30], 0x4, Outcome::Recorded),
        draw(0x10, &[0x20], 0x5, Outcome::Recorded),
        draw(0x10, &[], 0x6, Outcome::Pending),
    ];
    let mut report = Report::new();
    report.sum(&events, &planes(0x10));
    let order: Vec<u64> = report.skips.iter().map(|s| s.hashes.0[0]).collect();
    assert_eq!(order, [0x6, 0x3, 0x2, 0x1]);
    assert_eq!(report.skips[0].depth, Some(0));
    assert_eq!(report.skips[1].depth, Some(2));
    assert!(report.skips[2].attributed && report.skips[2].depth.is_none());
    assert_eq!(
        report.skips[3].count, 3,
        "one group per pipeline and outcome"
    );
    assert!(!report.skips[3].attributed);
}

#[test]
fn copies_and_clears_count_as_writers_and_a_copys_source_as_input() {
    let trace = PresentTrace::new();
    trace.clear(tex(0x10));
    trace.copy(tex(0x10), tex(0x40), Outcome::Recorded);
    trace.copy(tex(0x10), tex(0x50), Outcome::Dropped);
    let frame = trace.frame();
    let mut report = Report::new();
    report.sum(&frame.events, &planes(0x10));
    let presented = node(&report, 0x10);
    assert_eq!(presented.counts[3][0], 1, "a clear");
    assert_eq!(presented.counts[2][0], 1, "a copy recorded");
    assert_eq!(
        presented.counts[2][Outcome::Dropped as usize],
        1,
        "one dropped"
    );
    assert_eq!(node(&report, 0x40).depth, Some(1));
    assert!(
        report.nodes.iter().all(|n| n.tex.address != 0x50),
        "a dropped copy's source is not read"
    );
}

#[test]
fn a_present_takes_the_frames_notes_and_the_bounds_hold() {
    let trace = PresentTrace::new();
    for at in 0..MAX_FRAME_EVENTS as u64 + 3 {
        trace.clear(tex(0x1000 + at));
    }
    assert_eq!(trace.frame().dropped, 3);
    trace.presented(&planes(0x1000));
    assert!(trace.frame().events.is_empty(), "taken by the present");
    assert_eq!(trace.frame().dropped, 0);
    let events: Vec<Event> = (0..2 * MAX_NODES as u64)
        .map(|at| draw(0x10, &[0x1000 + at], 1, Outcome::Recorded))
        .collect();
    let mut report = Report::new();
    report.sum(&events, &planes(0x10));
    assert!(report.nodes.len() <= MAX_NODES);
    assert_eq!(
        node(&report, 0x10)
            .inputs
            .iter()
            .filter(|t| t.is_some())
            .count(),
        MAX_NODE_INPUTS
    );
    const { assert!(LOGGED_NODES <= MAX_NODES) };
}

#[test]
fn the_presented_texture_is_summed_however_many_textures_the_frame_writes() {
    let mut events: Vec<Event> = (0..2 * MAX_NODES as u64)
        .map(|at| draw(0x10_0000 + at * 0x100, &[], 1, Outcome::Recorded))
        .collect();
    events.push(draw(0x10, &[0x10_0000], 2, Outcome::Recorded));
    let mut report = Report::new();
    report.sum(&events, &planes(0x10));
    assert!(report.overflow.0 > 0, "past the bound");
    assert_eq!(node(&report, 0x10).depth, Some(0));
    assert_eq!(node(&report, 0x10).counts[0][0], 1);
    assert_eq!(node(&report, 0x10_0000).depth, Some(1));
}

#[test]
fn every_plane_is_walked_back_and_recorded_commands_writing_unseen_are_grouped() {
    let mut blind = dispatch(&[], &[0x40], 0x9, Outcome::Recorded);
    blind.views.computed = 2;
    blind.views.computed_writes = 1;
    let events = [
        draw(0x10, &[], 0x1, Outcome::Recorded),
        draw(0x20, &[0x30], 0x2, Outcome::Recorded),
        blind.clone(),
        blind,
        dispatch(&[], &[], 0x8, Outcome::Recorded),
    ];
    let mut two = planes(0x10);
    two[1] = tex(0x20);
    let mut report = Report::new();
    report.sum(&events, &two);
    assert_eq!(node(&report, 0x10).depth, Some(0));
    assert_eq!(node(&report, 0x20).depth, Some(0), "the second plane");
    assert_eq!(node(&report, 0x30).depth, Some(1));
    let order: Vec<(u64, u32, u32)> = report
        .blind
        .iter()
        .map(|s| (s.hashes.0[0], s.count, s.computed_writes))
        .collect();
    assert_eq!(order, [(0x9, 2, 2), (0x8, 1, 0)]);
    assert!(report.skips.is_empty());
}
