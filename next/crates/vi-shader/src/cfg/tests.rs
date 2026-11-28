//! CFG tests on small synthetic programs.

use super::*;
use crate::isa::WaveSize;

const S_ENDPGM: u32 = 0xBF81_0000;
const S_NOP: u32 = 0xBF80_0000;

fn sopp(op: u32, simm16: i16) -> u32 {
    0xBF80_0000 | op << 16 | u32::from(simm16.cast_unsigned())
}

fn branch(simm16: i16) -> u32 {
    sopp(0x02, simm16)
}

fn scc0(simm16: i16) -> u32 {
    sopp(0x04, simm16)
}

fn scc1(simm16: i16) -> u32 {
    sopp(0x05, simm16)
}

fn cfg(words: &[u32]) -> Cfg {
    Cfg::build(&Program::decode(words, WaveSize::Wave64).unwrap()).unwrap()
}

fn ids(list: &[u32]) -> Vec<BlockId> {
    list.iter().map(|&b| BlockId(b)).collect()
}

/// (start, end, exit, successors) of every block.
fn shape(g: &Cfg) -> Vec<(usize, usize, Exit, Vec<BlockId>)> {
    g.blocks()
        .iter()
        .map(|b| (b.start, b.end, b.exit, b.succs.clone()))
        .collect()
}

#[test]
fn a_straight_line_is_one_block() {
    let g = cfg(&[S_NOP, S_NOP, S_ENDPGM]);
    assert_eq!(shape(&g), [(0, 3, Exit::Stop, vec![])]);
    assert_eq!(g.reverse_post_order(), ids(&[0]));
    assert_eq!(g.idom(BlockId(0)), Some(BlockId(0)));
}

#[test]
fn an_if_then_joins_under_its_condition() {
    // 0: s_cbranch_scc0 -> 8; 4: s_nop; 8: s_endpgm
    let g = cfg(&[scc0(1), S_NOP, S_ENDPGM]);
    assert_eq!(
        shape(&g),
        [
            (0, 1, Exit::Branch, ids(&[2, 1])),
            (1, 2, Exit::Fall, ids(&[2])),
            (2, 3, Exit::Stop, vec![]),
        ]
    );
    assert_eq!(g.blocks()[2].preds, ids(&[0, 1]));
    assert_eq!(g.reverse_post_order(), ids(&[0, 1, 2]));
    assert_eq!(g.idom(BlockId(2)), Some(BlockId(0)));
    assert!(g.dominates(BlockId(0), BlockId(2)));
    assert!(!g.dominates(BlockId(1), BlockId(2)));
}

#[test]
fn an_if_else_diamond_has_its_head_as_dominator() {
    // 0: cbranch -> 12; 4: nop; 8: branch -> 16; 12: nop; 16: endpgm
    let g = cfg(&[scc1(2), S_NOP, branch(1), S_NOP, S_ENDPGM]);
    assert_eq!(
        shape(&g),
        [
            (0, 1, Exit::Branch, ids(&[2, 1])),
            (1, 3, Exit::Jump, ids(&[3])),
            (3, 4, Exit::Fall, ids(&[3])),
            (4, 5, Exit::Stop, vec![]),
        ]
    );
    assert_eq!(g.blocks()[3].preds, ids(&[1, 2]));
    for b in 1..4 {
        assert_eq!(g.idom(BlockId(b)), Some(BlockId(0)), "block {b}");
    }
}

#[test]
fn a_loop_back_edge_keeps_the_header_dominating() {
    // 0: s_nop; 4: s_nop (header); 8: s_nop; 12: s_cbranch_scc1 -> 4; 16: s_endpgm
    let g = cfg(&[S_NOP, S_NOP, S_NOP, scc1(-3), S_ENDPGM]);
    assert_eq!(
        shape(&g),
        [
            (0, 1, Exit::Fall, ids(&[1])),
            (1, 4, Exit::Branch, ids(&[1, 2])),
            (4, 5, Exit::Stop, vec![]),
        ]
    );
    assert_eq!(g.blocks()[1].preds, ids(&[0, 1]));
    assert_eq!(g.idom(BlockId(1)), Some(BlockId(0)));
    assert_eq!(g.idom(BlockId(2)), Some(BlockId(1)));
    assert_eq!(g.reverse_post_order(), ids(&[0, 1, 2]));
}

#[test]
fn a_self_loop_is_its_own_successor() {
    let g = cfg(&[scc0(-1), S_ENDPGM]);
    assert_eq!(
        shape(&g),
        [
            (0, 1, Exit::Branch, ids(&[0, 1])),
            (1, 2, Exit::Stop, vec![])
        ]
    );
    assert_eq!(g.blocks()[0].preds, ids(&[0]));
}

#[test]
fn far_jumps_are_edges_and_indirect_jumps_end_the_path() {
    let far = [
        0xBE88_1F00,
        0x8008_FF08,
        20,
        0x8209_8009,
        0xBE80_2008,
        0xFFFF_FFFF,
        S_ENDPGM,
    ];
    let g = cfg(&far);
    assert_eq!(
        shape(&g),
        [(0, 4, Exit::Jump, ids(&[1])), (4, 5, Exit::Stop, vec![])]
    );
    let g = cfg(&[0xBE80_2018, S_ENDPGM]);
    assert_eq!(shape(&g), [(0, 1, Exit::Stop, vec![])]);
}

#[test]
fn nested_loops_nest_their_dominators() {
    // 0 nop | 4 nop (outer) | 8 nop (inner) | 12 cbranch -> 8 | 16 cbranch -> 4 | 20 end
    let g = cfg(&[S_NOP, S_NOP, S_NOP, scc0(-2), scc1(-4), S_ENDPGM]);
    let starts: Vec<usize> = g.blocks().iter().map(|b| b.start).collect();
    assert_eq!(starts, [0, 1, 2, 4, 5]);
    let idom: Vec<u32> = (0..5).map(|b| g.idom(BlockId(b)).unwrap().0).collect();
    assert_eq!(idom, [0, 0, 1, 2, 3]);
    assert!(g.dominates(BlockId(1), BlockId(4)));
    assert!(!g.dominates(BlockId(3), BlockId(2)));
}
