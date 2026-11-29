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
fn a_wave32_loop_counter_from_zero_compared_with_zero_is_data() {
    // `s_mov_b32 s4, 0` is a mask of no lanes and `s_cmp_eq_u32 s4, 0`
    // a mask test on a 32-lane wave, but the counter coming back is no
    // mask: the header's s4 is data, and its test is uniform.
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 4, int(0)))
        .label("loop")
        .w(asm::sopc(op::S_CMP_EQ_U32, 4, int(0)))
        .branch(op::S_CBRANCH_SCC1, "skip")
        .w(asm::vop2(0x25, 5, 4, 5))
        .label("skip")
        .w(asm::sop2(op::S_ADD_U32, 4, 4, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 4, int(4)))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .w(asm::vop1(op::V_MOV_B32, 0, 5))
        .end();
    let (ir, s) = ok(&a, WaveSize::Wave32);
    let counter = phi_of(&ir, 1, crate::ir::Reg::sgpr(4).expect("s4"));
    assert!(s.masks().iter().all(|m| m.0 != counter && m.1 != counter));
    assert_eq!(kind(&s, 1), BranchKind::Uniform);
    assert!(
        !s.bools()
            .atoms()
            .iter()
            .any(|x| matches!(x, Atom::LoopPhi(_)))
    );
}

/// A counter in a loop lanes leave at different iterations; after it,
/// `restore` puts EXEC back, then a vector op reads the counter.
fn counting_loop(restore: bool) -> Asm {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 2, EXEC))
        .w(asm::sop1(op::S_MOV_B32, 4, int(0)))
        .label("loop")
        .w(asm::sop2(op::S_ADD_U32, 4, 4, int(1)))
        .w(asm::vopc(op::V_CMP_GT_F32, v(0), 1))
        .w(asm::sop2(op::S_ANDN2_B64, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECNZ, "loop");
    if restore {
        a.w(asm::sop1(op::S_MOV_B64, EXEC, 2));
    }
    a.w(asm::vop1(op::V_MOV_B32, 1, 4)).end();
    a
}

#[test]
fn a_scalar_a_divergent_loop_changes_is_handed_on_from_its_last_iteration() {
    let (ir, s) = ok(&counting_loop(true), WaveSize::Wave64);
    let add = &ir.blocks()[1].ops[0];
    let counter = ir.write(add, crate::ir::Reg::sgpr(4).unwrap()).unwrap();
    assert_eq!(
        s.loop_exits(),
        [LoopExit {
            header: BlockId(1),
            value: counter,
            at: None,
        }]
    );
}

#[test]
fn a_scalar_handed_on_past_an_earlier_exit_is_recorded_where_it_is_computed() {
    // Lanes leave at the header, before the add; the add's block then does
    // not run in every iteration a lane leaves from, so the lanes record
    // when they run it, and the copy is of a lane that ran it last.
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 2, EXEC))
        .w(asm::sop1(op::S_MOV_B32, 4, int(0)))
        .label("loop")
        .w(asm::vopc(op::V_CMP_GT_F32, v(0), 1))
        .w(asm::sop2(op::S_ANDN2_B64, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECZ, "done")
        .w(asm::sop2(op::S_ADD_U32, 4, 4, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 4, int(5)))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 2))
        .w(asm::vop1(op::V_MOV_B32, 1, 4))
        .end()
        .label("done")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 2))
        .end();
    let (ir, s) = ok(&a, WaveSize::Wave64);
    let add = &ir.blocks()[2].ops[0];
    let counter = ir.write(add, crate::ir::Reg::sgpr(4).unwrap()).unwrap();
    assert_eq!(
        s.loop_exits(),
        [LoopExit {
            header: BlockId(1),
            value: counter,
            at: Some(BlockId(2)),
        }]
    );
}

#[test]
fn a_scalar_a_divergent_loop_changes_is_exact_where_no_lane_reads_it() {
    // Without EXEC restored no lane runs the move after the loop.
    let (_, s) = ok(&counting_loop(false), WaveSize::Wave64);
    assert!(s.loops()[0].divergent_exit);
    let guard = guards(&s, 2)[0].expect("the move is guarded");
    let mut b = s.bools().clone();
    assert_eq!(b.and(s.blocks()[2].reach, guard).unwrap(), Bool::FALSE);
}

/// The phi of `reg` at block `b`.
fn phi_of(ir: &Ir, b: u32, reg: crate::ir::Reg) -> ValueId {
    ir.block(BlockId(b))
        .and_then(|x| x.phis.iter().find(|p| p.reg == reg))
        .map(|p| p.value)
        .expect("the join merges the register")
}

/// The scalars `s` takes from the wave, as (block, register).
fn copied(ir: &Ir, s: &Structured) -> Vec<(u32, crate::ir::Reg)> {
    s.join_copies()
        .iter()
        .map(|c| (c.block.0, ir.value(c.value).expect("a value").reg))
        .collect()
}

#[test]
fn forty_scalars_joined_from_divergent_paths_are_all_taken_from_the_wave() {
    // Each scalar a lane reads after the `if` is refused on its own walk
    // and copied; forty take forty walks.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end");
    for k in 0..40 {
        a.w(asm::sop1(op::S_MOV_B32, 8 + k, int(7)));
    }
    a.label("end").w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0));
    for k in 0..40 {
        a.w(asm::vop1(op::V_MOV_B32, 1, 8 + k));
    }
    a.end();
    let (ir, s) = ok(&a, WaveSize::Wave64);
    let copied = copied(&ir, &s);
    assert_eq!(copied.len(), 40, "{copied:?}");
    assert!(copied.iter().all(|&(b, _)| b == 2));
}

#[test]
fn a_scalar_joined_from_divergent_paths_is_taken_from_the_wave() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 5, int(7)))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .w(asm::vop1(op::V_MOV_B32, 1, 5))
        .end();
    let (ir, s) = ok(&a, WaveSize::Wave64);
    let s5 = crate::ir::Reg::sgpr(5).unwrap();
    assert_eq!(
        s.join_copies(),
        [JoinCopy {
            block: BlockId(2),
            value: phi_of(&ir, 2, s5),
            leaves: None,
        }]
    );
}

#[test]
fn a_scalar_joined_where_lanes_leave_a_loop_is_ordered_by_the_loop() {
    // The skipped lanes meet the loop's at its exit: the wave runs the
    // loop's edge after the skip, when it ends the loop.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 4, int(0)))
        .label("loop")
        .w(asm::sop1(op::S_MOV_B32, 5, 4))
        .w(asm::sop2(op::S_ADD_U32, 4, 4, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 4, int(5)))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .w(asm::vop1(op::V_MOV_B32, 1, 5))
        .end();
    let (ir, s) = ok(&a, WaveSize::Wave64);
    let s5 = crate::ir::Reg::sgpr(5).unwrap();
    assert_eq!(
        s.join_copies(),
        [JoinCopy {
            block: BlockId(3),
            value: phi_of(&ir, 3, s5),
            leaves: Some(BlockId(2)),
        }]
    );
    // A second loop's edge into the join is not ordered against the
    // first's.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .branch(op::S_CBRANCH_EXECZ, "other")
        .w(asm::sop1(op::S_MOV_B32, 4, int(0)))
        .label("loop")
        .w(asm::sop1(op::S_MOV_B32, 5, 4))
        .w(asm::sop2(op::S_ADD_U32, 4, 4, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 4, int(5)))
        .branch(op::S_CBRANCH_SCC0, "end")
        .branch(op::S_BRANCH, "loop")
        .label("other")
        .w(asm::sop1(op::S_MOV_B32, 4, int(0)))
        .label("again")
        .w(asm::sop1(op::S_MOV_B32, 5, 4))
        .w(asm::sop2(op::S_ADD_U32, 4, 4, int(2)))
        .w(asm::sopc(op::S_CMP_LG_U32, 4, int(6)))
        .branch(op::S_CBRANCH_SCC1, "again")
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .w(asm::vop1(op::V_MOV_B32, 1, 5))
        .end();
    let (_, s) = run(&a, WaveSize::Wave64);
    assert!(
        matches!(s, Err(StructureError::DivergentScalarJoin { .. })),
        "{s:?}"
    );
}

#[test]
fn a_mask_joined_where_lanes_leave_a_loop_is_ordered_by_the_loop() {
    // VCC, every lane before the `if`, is set again in the loop some
    // lanes run, then read as a mask where the skipped lanes meet the
    // loop's.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_MOV_B64, 6, VCC))
        .w(asm::sop1(op::S_MOV_B64, VCC, EXEC))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, 6))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 4, int(0)))
        .label("loop")
        .w(asm::vopc(op::V_CMP_GT_F32, v(2), 1))
        .w(asm::sop2(op::S_ADD_U32, 4, 4, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 4, int(3)))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .w(asm::vop2(op::V_CNDMASK_B32, 1, int(0), 2))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    let copies = s.join_copies();
    assert_eq!(copies.len(), 2, "{copies:?}");
    assert!(
        copies
            .iter()
            .all(|c| c.block == BlockId(3) && c.leaves == Some(BlockId(2)))
    );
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
fn a_mask_the_skipped_code_changes_for_every_lane_is_taken_from_the_wave() {
    // The lanes that skip the `if` would keep their own EXEC copy, which
    // the wave cleared; the join takes the wave's register as data.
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
    let (ir, s) = ok(&a, WaveSize::Wave64);
    let (s2, s3) = (
        crate::ir::Reg::sgpr(2).unwrap(),
        crate::ir::Reg::sgpr(3).unwrap(),
    );
    assert_eq!(copied(&ir, &s), [(2, s2), (2, s3)]);
    assert!(s.masks().iter().all(|m| m.0 != phi_of(&ir, 2, s2)));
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

/// `if (v5 == 0) { then }` with the condition in `s[4:5]` and EXEC saved
/// in `s[0:1]`, after a compare into VCC; then `if (v5 == second) { body }`
/// (EXEC saved in `s[6:7]`) and an export of v4-v7.
fn two_ifs(then: &[u32], second: i32, body: &[u32]) -> Asm {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_GT_F32, v(0), 1))
        .i(&asm::vop3(op::V_CMP_EQ_U32, 4, [int(0), v(5), 0]))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, 4))
        .branch(op::S_CBRANCH_EXECZ, "end");
    for &w in then {
        a.w(w);
    }
    a.label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .i(&asm::vop3(op::V_CMP_EQ_U32, 8, [int(second), v(5), 0]))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 6, 8))
        .branch(op::S_CBRANCH_EXECZ, "end2");
    for &w in body {
        a.w(w);
    }
    a.label("end2")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 6))
        .i(&asm::exp_mrt0(4))
        .end();
    a
}

/// The first `if` compares into VCC, which clears the bits of the lanes
/// that skip it in the wave's VCC but not in their own copy (the earlier
/// compare); the second `if` reads VCC.
fn vcc_set_in_the_first_if(second: i32) -> Asm {
    let then = [
        asm::vopc(op::V_CMP_GT_F32, v(2), 3),
        asm::vop2(op::V_CNDMASK_B32, 4, int(0), 1),
    ];
    two_ifs(&then, second, &[asm::vop2(op::V_CNDMASK_B32, 6, int(0), 1)])
}

#[test]
fn a_joined_mask_read_only_where_the_paths_agree_is_exact() {
    // The second `if` runs only in the first one's lanes, which came by
    // the path the wave ran last.
    let (_, s) = ok(&vcc_set_in_the_first_if(0), WaveSize::Wave64);
    assert_eq!(kind(&s, 2), BranchKind::Lane);
}

#[test]
fn a_joined_mask_read_where_the_paths_differ_is_taken_from_the_wave() {
    let (ir, s) = ok(&vcc_set_in_the_first_if(1), WaveSize::Wave64);
    let (lo, hi) = (crate::ir::Reg::VCC_LO, crate::ir::Reg::VCC_HI);
    assert_eq!(copied(&ir, &s), [(2, lo), (2, hi)]);
    assert!(s.masks().iter().all(|m| m.0 != phi_of(&ir, 2, lo)));
}

/// The first `if` writes `s10` and reads it; the second runs `body`.
fn scalar_set_in_the_first_if(second: i32, body: &[u32]) -> Asm {
    let then = [
        asm::sop1(op::S_MOV_B32, 10, int(7)),
        asm::vop1(op::V_MOV_B32, 4, 10),
    ];
    two_ifs(&then, second, body)
}

#[test]
fn a_joined_scalar_read_only_where_the_paths_agree_is_exact() {
    let body = [asm::vop1(op::V_MOV_B32, 6, 10)];
    let (_, s) = ok(&scalar_set_in_the_first_if(0, &body), WaveSize::Wave64);
    assert_eq!(kind(&s, 2), BranchKind::Lane);
}

#[test]
fn a_joined_scalar_read_where_the_paths_differ_is_taken_from_the_wave() {
    let body = [asm::vop1(op::V_MOV_B32, 6, 10)];
    let (ir, s) = ok(&scalar_set_in_the_first_if(1, &body), WaveSize::Wave64);
    assert_eq!(copied(&ir, &s), [(2, crate::ir::Reg::sgpr(10).unwrap())]);
}

#[test]
fn a_value_computed_from_a_joined_scalar_is_stale_where_it_is() {
    // s11 = s10 + 1 after the join: stale in the same lanes as s10, so
    // s10 is taken from the wave where s11 is read there.
    let body = [
        asm::sop2(op::S_ADD_U32, 11, 10, int(1)),
        asm::vop1(op::V_MOV_B32, 6, 11),
    ];
    let (_, s) = ok(&scalar_set_in_the_first_if(0, &body), WaveSize::Wave64);
    assert_eq!(kind(&s, 2), BranchKind::Lane);
    assert!(s.join_copies().is_empty());
    let (ir, s) = ok(&scalar_set_in_the_first_if(1, &body), WaveSize::Wave64);
    assert_eq!(copied(&ir, &s), [(2, crate::ir::Reg::sgpr(10).unwrap())]);
}

#[test]
fn a_branch_on_a_joined_scalar_takes_it_from_the_wave() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 5, int(7)))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 0))
        .w(asm::sopc(op::S_CMP_EQ_U32, 5, int(7)))
        .branch(op::S_CBRANCH_SCC1, "out")
        .w(asm::vop1(op::V_MOV_B32, 1, int(1)))
        .label("out")
        .end();
    let (ir, s) = ok(&a, WaveSize::Wave64);
    assert_eq!(copied(&ir, &s), [(2, crate::ir::Reg::sgpr(5).unwrap())]);
    // The branch on the wave's copy decides alike in every lane.
    assert_eq!(kind(&s, 2), BranchKind::Uniform);
}

#[test]
fn the_wave_arrives_by_the_path_it_runs_last_not_the_highest_address() {
    // Two uniform cases share a body placed before the second case in
    // memory; the second skips it in the lanes where v5 != 1. There the
    // wave runs the case, then the body, then the end: the lanes that skip
    // the body see s10 as it was, while the wave holds the body's write,
    // and they read it in the second `if`.
    let mut a = Asm::new();
    a.w(asm::sopc(op::S_CMP_EQ_U32, 4, int(1)))
        .branch(op::S_CBRANCH_SCC1, "case_b")
        .w(asm::sop1(op::S_MOV_B64, 8, EXEC))
        .label("body")
        .w(asm::sop1(op::S_MOV_B32, 10, int(7)))
        .w(asm::vop1(op::V_MOV_B32, 4, 10))
        .label("end")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 8))
        .i(&asm::vop3(op::V_CMP_EQ_U32, 12, [int(1), v(5), 0]))
        .w(asm::sop2(op::S_XOR_B64, 12, 12, EXEC))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 14, 12))
        .branch(op::S_CBRANCH_EXECZ, "out")
        .w(asm::vop1(op::V_MOV_B32, 6, 10))
        .label("out")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 14))
        .i(&asm::exp_mrt0(4))
        .end()
        .label("case_b")
        .w(asm::sop1(op::S_MOV_B64, 8, EXEC))
        .w(asm::vopc(op::V_CMPX_EQ_U32, int(1), 5))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .branch(op::S_BRANCH, "body");
    // Where they meet, every lane takes the wave's s10.
    let (ir, s) = ok(&a, WaveSize::Wave64);
    let s10 = crate::ir::Reg::sgpr(10).unwrap();
    assert!(copied(&ir, &s).iter().any(|c| c.1 == s10), "{s:?}");
}

#[test]
fn a_mask_merged_where_the_wave_takes_one_edge_holds_its_value_in_every_lane() {
    // Two uniform cases each narrow EXEC, save it in s[8:9], narrow it
    // again and share a body. At the body s8 holds the case's copy in
    // every lane of the wave, also in the lanes that skip it; at the end
    // those lanes' own copy agrees with it, so EXEC is restored exactly.
    let mut a = Asm::new();
    a.w(asm::sopc(op::S_CMP_EQ_U32, 4, int(1)))
        .branch(op::S_CBRANCH_SCC1, "case_b")
        .w(asm::vopc(op::V_CMPX_EQ_U32, int(2), 6))
        .w(asm::sop1(op::S_MOV_B64, 8, EXEC))
        .w(asm::vopc(op::V_CMPX_EQ_U32, int(0), 5))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .label("body")
        .w(asm::vop1(op::V_MOV_B32, 4, int(1)))
        .label("end")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 8))
        .i(&asm::exp_mrt0(4))
        .end()
        .label("case_b")
        .w(asm::vopc(op::V_CMPX_EQ_U32, int(3), 6))
        .w(asm::sop1(op::S_MOV_B64, 8, EXEC))
        .w(asm::vopc(op::V_CMPX_EQ_U32, int(1), 5))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .branch(op::S_BRANCH, "body");
    let (_, s) = ok(&a, WaveSize::Wave64);
    assert_eq!(s.blocks()[3].reach, Bool::TRUE);
}

#[test]
fn a_scalar_the_same_in_every_iteration_may_leave_a_divergent_loop() {
    // s6 = s5 + 1 with s5 = 9, both written in the loop: the same in every
    // iteration, so the wave's last iteration and each lane's agree.
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 2, EXEC))
        .label("loop")
        .w(asm::sop1(op::S_MOV_B32, 5, int(9)))
        .w(asm::sop2(op::S_ADD_U32, 6, 5, int(1)))
        .w(asm::vopc(op::V_CMP_GT_F32, v(0), 1))
        .w(asm::sop2(op::S_ANDN2_B64, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECNZ, "loop")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 2))
        .w(asm::vop1(op::V_MOV_B32, 1, 6))
        .end();
    let (_, s) = ok(&a, WaveSize::Wave64);
    assert!(s.loops()[0].divergent_exit);
}

/// `depth` compares in turn, each narrowing EXEC to the lanes that pass
/// it and leaving for `end` when none does: the condition of reaching
/// the `k`th is the first `k` compares.
fn narrowing_chain(depth: usize) -> Asm {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 2, EXEC));
    for _ in 0..depth {
        a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
            .w(asm::sop2(op::S_AND_B64, EXEC, EXEC, VCC))
            .branch(op::S_CBRANCH_EXECZ, "end")
            .w(asm::vop2(op::V_ADD_F32, 0, 0, 1));
    }
    a.label("end")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 2))
        .i(&asm::exp_mrt0(0))
        .end();
    a
}

#[test]
fn a_long_chain_of_lane_conditions_keeps_the_diagrams_small() {
    let depth = 300;
    let (program, cfg) = narrowing_chain(depth).build(WaveSize::Wave64);
    let ir = Ir::build(&program, &cfg, IrOptions::default()).expect("the IR builds");
    let s = Structured::build(&program, &cfg, &ir).expect("the program is structured");
    assert_eq!(s.bools().order(), Order::NewestFirst);
    assert!(s.bools().len() < 40 * depth, "{} nodes", s.bools().len());
    // The other order rebuilds each condition to add a compare at its
    // bottom: quadratic in the depth.
    let old = analysis::run(&program, &cfg, &ir, Order::OldestFirst).expect("structured");
    assert!(
        old.bools().len() > depth * depth / 2,
        "{} nodes",
        old.bools().len()
    );
    // Both orders find the same lane conditions.
    let last = s.blocks()[depth].reach;
    assert_ne!(last, Bool::TRUE);
    assert_eq!(s.blocks()[depth + 1].reach, Bool::TRUE);
    assert_eq!(old.blocks()[depth + 1].reach, Bool::TRUE);
}

/// A counter loop left when some lane has `s8 > v2` (a wave test, VCC)
/// or when the counter reaches 40, then v5 = s8; with `lane_exit` the
/// first exit narrows EXEC per lane instead, and v5 = v2.
fn wave_tested_loop(lane_exit: bool) -> Asm {
    const V_CMP_GT_U32: u32 = 0xc4;
    const S_CBRANCH_VCCNZ: u32 = 0x07;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 2, EXEC))
        .w(asm::sop1(op::S_MOV_B32, 8, int(0)))
        .label("loop")
        .w(asm::vopc(V_CMP_GT_U32, 8, 2));
    if lane_exit {
        a.w(asm::sop2(op::S_ANDN2_B64, EXEC, EXEC, VCC))
            .branch(op::S_CBRANCH_EXECZ, "done");
    } else {
        a.branch(S_CBRANCH_VCCNZ, "done");
    }
    a.w(asm::sop2(op::S_ADD_U32, 8, 8, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 8, int(40)))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .label("done")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 2))
        .w(asm::vop1(
            op::V_MOV_B32,
            5,
            if lane_exit { v(2) } else { 8 },
        ))
        .end();
    a
}

#[test]
fn a_loop_its_waves_leave_whole_is_not_divergent() {
    // The wave test and the counter take every lane of the wave at once,
    // though the latch is reached only where the wave test is false.
    let (_, s) = ok(&wave_tested_loop(false), WaveSize::Wave64);
    assert!(!s.loops()[0].divergent_exit);
    assert!(s.loop_exits().is_empty());
    // Lanes that leave by their own EXEC bit leave apart.
    let (_, s) = ok(&wave_tested_loop(true), WaveSize::Wave64);
    assert!(s.loops()[0].divergent_exit);
}
