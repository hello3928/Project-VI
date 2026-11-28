//! Structuring tests on synthetic programs in the forms compilers emit.

use super::*;
use crate::asm::{self, Asm, EXEC, VCC, int, op, v};
use crate::ir::{IrOptions, Terminator};
use crate::isa::WaveSize;

fn run(a: &Asm, wave: WaveSize) -> (Ir, Result<Structured, StructureError>) {
    let (program, cfg) = a.build(wave);
    let ir = Ir::build(&program, &cfg, IrOptions::default()).expect("the IR builds");
    let s = Structured::build(&program, &cfg, &ir);
    (ir, s)
}

fn ok(a: &Asm, wave: WaveSize) -> (Ir, Structured) {
    let (ir, s) = run(a, wave);
    (ir, s.expect("the program is structured"))
}

fn kind(s: &Structured, b: u32) -> BranchKind {
    match s.blocks()[b as usize].exit {
        LaneExit::Branch { kind, .. } => kind,
        e => panic!("block {b} ends in {e:?}"),
    }
}

fn guards(s: &Structured, b: u32) -> &[Option<Bool>] {
    &s.blocks()[b as usize].guards
}

/// `if (v0 < v1) v2 = 1 else v2 = 2`, exported, in the form LLVM emits.
fn if_else() -> Asm {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .w(asm::sop2(op::S_XOR_B64, 0, EXEC, 0))
        .branch(op::S_CBRANCH_EXECZ, "else")
        .w(asm::vop1(op::V_MOV_B32, 2, int(1)))
        .label("else")
        .w(asm::sop1(op::S_OR_SAVEEXEC_B64, 0, 0))
        .w(asm::sop2(op::S_XOR_B64, EXEC, EXEC, 0))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vop1(op::V_MOV_B32, 2, int(2)))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .i(&asm::exp_mrt0(2))
        .end();
    a
}

#[test]
fn straight_line_code_needs_no_guards() {
    let mut a = Asm::new();
    a.w(asm::vop2(op::V_ADD_F32, 0, 0, 1))
        .i(&asm::exp_mrt0(0))
        .end();
    for wave in [WaveSize::Wave32, WaveSize::Wave64] {
        let (_, s) = ok(&a, wave);
        assert_eq!(s.blocks()[0].reach, Bool::TRUE);
        assert_eq!(s.blocks()[0].exit, LaneExit::Stop);
        assert!(guards(&s, 0).iter().all(Option::is_none));
        assert!(s.lane_ops().is_empty());
        assert_eq!(s.rounds(), 1);
    }
}

#[test]
fn an_exec_mask_if_else_becomes_lane_branches_without_guards() {
    let (ir, s) = ok(&if_else(), WaveSize::Wave64);
    assert_eq!(ir.blocks().len(), 5);
    assert_eq!(kind(&s, 0), BranchKind::Lane);
    assert_eq!(kind(&s, 2), BranchKind::Lane);
    // The then and else arms run only in their lanes; every lane meets
    // again at the end, where EXEC is whole again.
    let then_reach = s.blocks()[1].reach;
    let else_reach = s.blocks()[3].reach;
    assert_ne!(then_reach, Bool::TRUE);
    assert_ne!(then_reach, else_reach);
    assert_eq!(s.blocks()[2].reach, Bool::TRUE);
    assert_eq!(s.blocks()[4].reach, Bool::TRUE);
    for b in 0..5 {
        assert!(guards(&s, b).iter().all(Option::is_none), "block {b}");
    }
    // The compare's mask is a lane bit the HLSL stage can name.
    let cmp = &ir.blocks()[0].ops[0];
    let vcc = ir.write(cmp, crate::ir::Reg::VCC_LO).unwrap();
    assert!(s.mask(vcc).is_some());
}

#[test]
fn a_wave32_if_restores_exec_after_the_join() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B32, 4, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vop1(op::V_MOV_B32, 2, int(1)))
        .label("end")
        .w(asm::sop2(op::S_OR_B32, EXEC, EXEC, 4))
        .i(&asm::exp_mrt0(2))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave32);
    assert_eq!(kind(&s, 0), BranchKind::Lane);
    assert!(guards(&s, 1)[0].is_none());
    assert_eq!(s.blocks()[2].reach, Bool::TRUE);
    assert!(guards(&s, 2).iter().all(Option::is_none));
}

#[test]
fn an_unskipped_mask_region_keeps_guards() {
    // EXEC narrowed without a branch: the store runs in every lane that
    // reaches it, so it needs its EXEC as a guard.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .w(asm::vop1(op::V_MOV_B32, 2, int(1)))
        .w(asm::sop1(op::S_MOV_B64, EXEC, 0))
        .i(&asm::exp_mrt0(2))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    let g = guards(&s, 0);
    assert!(g[0].is_none(), "the compare runs with all lanes");
    assert!(g[2].is_some(), "the move runs under the compare");
    assert!(g[4].is_none(), "EXEC is restored for the export");
}

#[test]
fn a_break_mask_loop_settles_in_one_round() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 0, int(0)))
        .label("loop")
        .w(asm::vop2(op::V_ADD_F32, 0, int(1), 0))
        .w(asm::vopc(op::V_CMP_GT_F32, v(0), 1))
        .w(asm::sop2(op::S_OR_B64, 0, VCC, 0))
        .w(asm::sop2(op::S_ANDN2_B64, EXEC, EXEC, 0))
        .branch(op::S_CBRANCH_EXECNZ, "loop")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .i(&asm::exp_mrt0(0))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    assert_eq!(s.rounds(), 1);
    assert_eq!(kind(&s, 1), BranchKind::Lane);
    assert!(guards(&s, 1).iter().all(Option::is_none));
    assert!(guards(&s, 2).iter().all(Option::is_none));
    let [l] = s.loops() else {
        panic!("{:?}", s.loops())
    };
    assert_eq!(l.header, BlockId(1));
    assert!(l.divergent_exit);
}

#[test]
fn a_loop_mask_that_changes_becomes_an_atom() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 2, EXEC))
        .w(asm::sop1(op::S_MOV_B32, 4, int(0)))
        .label("loop")
        .w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop2(op::S_XOR_B64, 2, 2, VCC))
        .w(asm::sop2(op::S_ADD_U32, 4, 4, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 4, 5))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .w(asm::sop2(op::S_AND_B64, EXEC, EXEC, 2))
        .i(&asm::exp_mrt0(0))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    assert_eq!(s.rounds(), 2);
    assert_eq!(kind(&s, 1), BranchKind::Uniform);
    assert!(
        s.bools()
            .atoms()
            .iter()
            .any(|x| matches!(x, Atom::LoopPhi(_)))
    );
    assert!(
        guards(&s, 2)[1].is_some(),
        "the export runs under the toggled mask"
    );
    assert!(!s.loops()[0].divergent_exit);
}

#[test]
fn a_waterfall_loop_is_recognised() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 10, EXEC))
        .label("loop")
        .w(asm::vop1(op::V_READFIRSTLANE_B32, 4, v(0)))
        .w(asm::vopc(op::V_CMP_EQ_U32, 4, 0))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 12, VCC))
        .w(asm::vop1(op::V_MOV_B32, 1, 4))
        .w(asm::sop2(op::S_XOR_B64, EXEC, EXEC, 12))
        .branch(op::S_CBRANCH_EXECNZ, "loop")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 10))
        .i(&asm::exp_mrt0(0))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    let [w] = s.waterfalls() else {
        panic!("{:?}", s.waterfalls())
    };
    assert_eq!(w.header, BlockId(1));
    assert_eq!((w.reads.len(), w.compares.len()), (1, 1));
    assert!(
        s.lane_ops()
            .iter()
            .any(|o| o.kind == LaneOpKind::ReadFirstLane)
    );
    // The body runs for the matching lanes: the move keeps its guard.
    assert!(guards(&s, 1)[3].is_some());
    assert!(guards(&s, 2).iter().all(Option::is_none));
}

#[test]
fn a_mask_test_that_lanes_decide_differently_stays_wave_wide() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .branch(op::S_CBRANCH_VCCZ, "skip")
        .w(asm::vop1(op::V_MOV_B32, 2, int(1)))
        .label("skip")
        .i(&asm::exp_mrt0(2))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    assert!(matches!(kind(&s, 0), BranchKind::WaveAny { .. }));
    // Every lane of the wave goes the same way, with EXEC whole.
    assert!(guards(&s, 1).iter().all(Option::is_none));
}

#[test]
fn a_uniform_compare_branch_is_uniform() {
    let mut a = Asm::new();
    a.i(&asm::vop3(op::V_CMP_LT_F32, VCC, [0, 1, 0]))
        .w(asm::sop2(op::S_AND_B64, VCC, EXEC, VCC))
        .branch(op::S_CBRANCH_VCCZ, "skip")
        .w(asm::vop1(op::V_MOV_B32, 2, int(1)))
        .label("skip")
        .i(&asm::exp_mrt0(2))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    assert_eq!(kind(&s, 0), BranchKind::Uniform);
}

#[test]
fn a_discard_keeps_its_lanes_running_and_never_takes_the_exit() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_GT_F32, v(0), 1))
        .w(asm::sop2(op::S_ANDN2_B64, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_SCC0, "kill")
        .i(&asm::exp_mrt0(0))
        .end()
        .label("kill")
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    assert_eq!(kind(&s, 0), BranchKind::Uniform);
    assert!(guards(&s, 1).iter().all(Option::is_none));
    assert_eq!(s.blocks()[2].reach, Bool::FALSE);
    let [d] = s.discards() else { panic!() };
    assert_eq!(d.at.op, 1);
    assert_ne!(d.lanes, Bool::FALSE);
}

#[test]
fn a_live_mask_discard_with_helpers_needs_no_guards() {
    // live = exec; exec = wqm(exec); kill where v0 > v1 (v_cmpx); live &= ~exec;
    // no lane left: null export; else exec = wqm(live) & saved exec.
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 18, EXEC))
        .w(asm::sop1(op::S_WQM_B64, EXEC, EXEC))
        .w(asm::sop1(op::S_MOV_B64, 0, EXEC))
        .w(asm::vopc(op::V_CMPX_EQ_U32, v(0), 1))
        .w(asm::sop2(op::S_ANDN2_B64, 18, 18, EXEC))
        .branch(op::S_CBRANCH_SCC0, "kill")
        .w(asm::sop1(op::S_WQM_B64, 4, 18))
        .w(asm::sop2(op::S_AND_B64, EXEC, 0, 4))
        .i(&asm::exp_mrt0(0))
        .end()
        .label("kill")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 18))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    assert_eq!(s.discards().len(), 1);
    assert!(guards(&s, 1).iter().all(Option::is_none));
    assert!(s.lane_ops().iter().any(|o| o.kind == LaneOpKind::Quad));
}

#[test]
fn a_uniform_loop_may_hand_its_counter_on() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 0, int(0)))
        .label("loop")
        .w(asm::sop2(op::S_ADD_U32, 0, 0, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 0, 1))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .w(asm::vop1(op::V_MOV_B32, 0, 0))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave32);
    assert_eq!(kind(&s, 1), BranchKind::Uniform);
}

#[test]
fn a_scalar_a_divergent_loop_changes_is_refused_after_it() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 4, int(0)))
        .label("loop")
        .w(asm::sop2(op::S_ADD_U32, 4, 4, int(1)))
        .w(asm::vopc(op::V_CMP_GT_F32, v(0), 1))
        .w(asm::sop2(op::S_ANDN2_B64, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECNZ, "loop")
        .w(asm::vop1(op::V_MOV_B32, 1, 4))
        .end();
    let (_, s) = run(&a, WaveSize::Wave64);
    assert!(matches!(
        s,
        Err(StructureError::TemporalDivergence {
            header: BlockId(1),
            ..
        })
    ));
}

#[test]
fn a_scalar_joined_from_divergent_paths_is_refused() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 5, int(7)))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .w(asm::vop1(op::V_MOV_B32, 1, 5))
        .end();
    let (_, s) = run(&a, WaveSize::Wave64);
    assert!(matches!(
        s,
        Err(StructureError::DivergentScalarJoin {
            block: BlockId(2),
            ..
        })
    ));
}

#[test]
fn a_loop_with_two_entries_is_refused() {
    let mut a = Asm::new();
    a.w(asm::sopc(op::S_CMP_EQ_U32, 0, 1))
        .branch(op::S_CBRANCH_SCC1, "b")
        .label("a")
        .w(asm::vop1(op::V_MOV_B32, 0, int(1)))
        .label("b")
        .w(asm::vop1(op::V_MOV_B32, 1, int(2)))
        .w(asm::sopc(op::S_CMP_EQ_U32, 2, 3))
        .branch(op::S_CBRANCH_SCC1, "a")
        .end();
    let (_, s) = run(&a, WaveSize::Wave64);
    assert!(matches!(s, Err(StructureError::Irreducible(_))));
}

#[test]
fn nested_ifs_need_no_guards() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .branch(op::S_CBRANCH_EXECZ, "outer")
        .w(asm::vopc(op::V_CMP_GT_F32, v(2), 3))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 2, VCC))
        .branch(op::S_CBRANCH_EXECZ, "inner")
        .w(asm::vop1(op::V_MOV_B32, 4, int(1)))
        .label("inner")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 2))
        .w(asm::vop1(op::V_MOV_B32, 5, int(2)))
        .label("outer")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .i(&asm::exp_mrt0(4))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    for (b, block) in s.blocks().iter().enumerate() {
        assert!(block.guards.iter().all(Option::is_none), "block {b}");
    }
    assert_eq!(kind(&s, 1), BranchKind::Lane);
    assert_eq!(s.blocks()[4].reach, Bool::TRUE);
}

#[test]
fn lane_layout_ops_are_listed() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::vop1(op::V_MOV_B32, 3, VCC))
        .i(&asm::vop3(op::V_MBCNT_LO_U32_B32, 4, [int(-1), int(0), 0]))
        .i(&asm::vop3(op::V_READLANE_B32, 6, [v(0), int(1), 0]))
        .i(&asm::ds(op::DS_READ_B32, 5, 4))
        .end();
    let (ir, s) = ok(&a, WaveSize::Wave64);
    let kinds: Vec<LaneOpKind> = s.lane_ops().iter().map(|o| o.kind).collect();
    assert_eq!(
        kinds,
        [
            LaneOpKind::Ballot,
            LaneOpKind::LaneIndex,
            LaneOpKind::ReadLane,
            LaneOpKind::Lds
        ]
    );
    assert!(matches!(ir.blocks()[0].terminator, Terminator::Stop));
}

#[test]
fn lanes_killed_inside_an_if_rejoin_with_their_own_mask() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vopc(op::V_CMPX_EQ_U32, v(2), 3))
        .w(asm::vop1(op::V_MOV_B32, 4, int(1)))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .i(&asm::exp_mrt0(4))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    assert!(
        guards(&s, 1)[1].is_some(),
        "the move runs where the kill left lanes"
    );
    assert!(guards(&s, 2).iter().all(Option::is_none));
}

#[test]
fn a_mask_the_skipped_code_changes_for_every_lane_is_refused() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 2, EXEC))
        .w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B64, 2, int(0)))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .w(asm::sop2(op::S_AND_B64, EXEC, EXEC, 2))
        .i(&asm::exp_mrt0(4))
        .end();
    let (_, s) = run(&a, WaveSize::Wave64);
    assert_eq!(s.err(), Some(StructureError::DivergentMaskJoin(BlockId(2))));
}

#[test]
fn compares_of_one_value_with_constants_share_atoms() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_EQ_U32, int(0), 5))
        .i(&asm::vop3(0xc5, 2, [int(0), v(5), 0]))
        .end();
    let (ir, s) = ok(&a, WaveSize::Wave64);
    let ops = &ir.blocks()[0].ops;
    let eq0 = s
        .mask(ir.write(&ops[0], crate::ir::Reg::VCC_LO).unwrap())
        .unwrap();
    let ne0 = s
        .mask(ir.write(&ops[1], crate::ir::Reg::sgpr(2).unwrap()).unwrap())
        .unwrap();
    let mut b = s.bools().clone();
    assert_eq!(b.not(eq0).unwrap(), ne0);
}

#[test]
fn a_scalar_compared_with_two_constants_equals_at_most_one() {
    let mut a = Asm::new();
    a.w(asm::sopc(op::S_CMP_EQ_U32, 4, int(1)))
        .branch(op::S_CBRANCH_SCC1, "one")
        .w(asm::sopc(op::S_CMP_EQ_U32, 4, int(3)))
        .branch(op::S_CBRANCH_SCC1, "three")
        .end()
        .label("one")
        .end()
        .label("three")
        .end();
    let (_, s) = ok(&a, WaveSize::Wave32);
    let when = |b: usize| match s.blocks()[b].exit {
        LaneExit::Branch { when, .. } => when,
        e => panic!("{e:?}"),
    };
    let mut b = s.bools().clone();
    let both = b.and(when(0), when(1)).unwrap();
    let neither = b.not(both).unwrap();
    assert!(b.implies(s.blocks()[0].reach, neither).unwrap());
    assert_eq!(kind(&s, 1), BranchKind::Uniform);
}

#[test]
fn a_mask_two_operands_share_a_source_of_is_followed_through_both() {
    // s4 = s0 | (s0 & vcc) with s0 = EXEC: both operands need s0.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_MOV_B64, 0, EXEC))
        .w(asm::sop2(op::S_AND_B64, 2, 0, VCC))
        .w(asm::sop2(op::S_OR_B64, 4, 0, 2))
        .w(asm::sop2(op::S_AND_B64, EXEC, EXEC, 4))
        .w(asm::vop1(op::V_MOV_B32, 2, int(1)))
        .end();
    let (ir, s) = ok(&a, WaveSize::Wave64);
    let or = &ir.blocks()[0].ops[3];
    let s4 = ir.write(or, crate::ir::Reg::sgpr(4).unwrap()).unwrap();
    assert_eq!(s.mask(s4), Some(Bool::TRUE));
    assert!(guards(&s, 0).iter().all(Option::is_none));
}
