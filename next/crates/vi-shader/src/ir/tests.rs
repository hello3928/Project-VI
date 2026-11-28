//! IR tests on synthetic programs.

use super::*;
use crate::asm::{self, Asm, EXEC, VCC, int, op, v};
use crate::isa::WaveSize;

fn build(a: &Asm, wave: WaveSize) -> (Program, Ir) {
    let (program, cfg) = a.build(wave);
    let ir = Ir::build(&program, &cfg, IrOptions::default()).expect("the IR builds");
    (program, ir)
}

fn s(n: u8) -> Reg {
    Reg::sgpr(n).unwrap()
}

#[test]
fn straight_line_code_reads_entry_values_and_defines_new_ones() {
    let mut a = Asm::new();
    // v_add_f32 v0, s0, v1; s_waitcnt 0; v_mul_f32 v2, v0, v0
    a.w(asm::vop2(op::V_ADD_F32, 0, 0, 1))
        .w(asm::sopp(op::S_WAITCNT, 0))
        .w(asm::vop2(op::V_MUL_F32, 2, v(0), 0))
        .end();
    let (program, ir) = build(&a, WaveSize::Wave64);
    let b = &ir.blocks()[0];
    assert_eq!(b.ops.len(), 2, "the wait is dropped");
    assert_eq!(b.terminator, Terminator::Stop);
    let add = &b.ops[0];
    let mul = &b.ops[1];
    assert_eq!(add.class, OpClass::Vector);
    assert_eq!(add.ty.result, DataType::F32);
    let sum = ir.write(add, Reg::vgpr(0)).unwrap();
    assert_eq!(ir.read(mul, Reg::vgpr(0)), Some(sum));
    // Both read EXEC, both halves in wave64, from the entry.
    let exec = ir.input(Reg::EXEC_LO).unwrap();
    assert_eq!(ir.read(add, Reg::EXEC_LO), Some(exec));
    assert!(ir.read(add, Reg::EXEC_HI).is_some());
    assert_eq!(ir.input(s(0)), ir.read(add, s(0)));
    // The write to v0 keeps v0's entry value for lanes outside EXEC.
    assert_eq!(ir.keeps(add)[0].value, ir.input(Reg::vgpr(0)).unwrap());
    assert!(ir.text(&program).contains("v_mul_f32 [F32]"));
}

#[test]
fn wave32_vector_ops_read_only_exec_lo() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1)).end();
    let (_, ir) = build(&a, WaveSize::Wave32);
    let cmp = &ir.blocks()[0].ops[0];
    assert!(ir.read(cmp, Reg::EXEC_HI).is_none());
    assert!(ir.write(cmp, Reg::VCC_LO).is_some());
    assert!(ir.write(cmp, Reg::VCC_HI).is_none());
    assert_eq!(cmp.ty.result, DataType::Mask);
}

#[test]
fn a_join_gets_phis_only_for_live_registers_that_differ() {
    let mut a = Asm::new();
    // s_cmp_eq_u32 s0, s1; s_cbranch_scc1 J; s_mov_b32 s2, 0; s_mov_b32 s3, 1
    // J: v_mov_b32 v0, s2; s_endpgm
    a.w(asm::sopc(op::S_CMP_EQ_U32, 0, 1))
        .branch(op::S_CBRANCH_SCC1, "j")
        .w(asm::sop1(op::S_MOV_B32, 2, int(0)))
        .w(asm::sop1(op::S_MOV_B32, 3, int(1)))
        .label("j")
        .w(asm::vop1(op::V_MOV_B32, 0, 2))
        .end();
    let (_, ir) = build(&a, WaveSize::Wave64);
    let j = &ir.blocks()[2];
    // s3 is dead at the join; s2 differs; nothing else is written.
    assert_eq!(j.phis.len(), 1);
    let phi = &j.phis[0];
    assert_eq!(phi.reg, s(2));
    let args: Vec<ValueId> = ir.args(phi).iter().map(|u| u.value).collect();
    assert_eq!(j.preds, [BlockId(0), BlockId(1)]);
    assert_eq!(args[0], ir.input(s(2)).unwrap());
    assert_eq!(args[1], ir.write(&ir.blocks()[1].ops[0], s(2)).unwrap());
    assert_eq!(ir.read(&j.ops[0], s(2)), Some(phi.value));
    match ir.blocks()[0].terminator {
        Terminator::Branch {
            on,
            taken,
            not_taken,
            cond,
            ..
        } => {
            assert_eq!(on, BranchOn::Scc1);
            assert_eq!((taken, not_taken), (BlockId(2), BlockId(1)));
            let cmp = &ir.blocks()[0].ops[0];
            assert_eq!(ir.write(cmp, Reg::SCC), Some(cond[0]));
        }
        t => panic!("{t:?}"),
    }
}

#[test]
fn a_loop_header_merges_the_value_from_its_back_edge() {
    let mut a = Asm::new();
    // s_mov_b32 s0, 0; L: s_add_u32 s0, s0, 1; s_cmp_lg_u32 s0, s1;
    // s_cbranch_scc1 L; v_mov_b32 v0, s0; s_endpgm
    a.w(asm::sop1(op::S_MOV_B32, 0, int(0)))
        .label("l")
        .w(asm::sop2(op::S_ADD_U32, 0, 0, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 0, 1))
        .branch(op::S_CBRANCH_SCC1, "l")
        .w(asm::vop1(op::V_MOV_B32, 0, 0))
        .end();
    let (_, ir) = build(&a, WaveSize::Wave32);
    let header = &ir.blocks()[1];
    assert_eq!(header.preds, [BlockId(0), BlockId(1)]);
    let phi = header
        .phis
        .iter()
        .find(|p| p.reg == s(0))
        .expect("a phi of s0");
    let add = &header.ops[0];
    let args: Vec<ValueId> = ir.args(phi).iter().map(|u| u.value).collect();
    assert_eq!(args[0], ir.write(&ir.blocks()[0].ops[0], s(0)).unwrap());
    assert_eq!(args[1], ir.write(add, s(0)).unwrap());
    assert_eq!(ir.read(add, s(0)), Some(phi.value));
    // SCC is written before it is read in the loop: no phi.
    assert!(header.phis.iter().all(|p| p.reg != Reg::SCC));
}

#[test]
fn saveexec_reads_and_writes_exec_and_scc() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_AND_SAVEEXEC_B64, 0, VCC)).end();
    let (_, ir) = build(&a, WaveSize::Wave64);
    let o = &ir.blocks()[0].ops[0];
    for r in [Reg::EXEC_LO, Reg::EXEC_HI, Reg::VCC_LO, Reg::VCC_HI] {
        assert!(ir.read(o, r).is_some(), "{r}");
    }
    for r in [Reg::EXEC_LO, Reg::EXEC_HI, s(0), s(1), Reg::SCC] {
        assert!(ir.write(o, r).is_some(), "{r}");
    }
}

#[test]
fn readlane_ignores_exec_and_cndmask_reads_vcc() {
    let mut a = Asm::new();
    a.i(&asm::vop3(op::V_READLANE_B32, 4, [v(1), int(3), 0]))
        .w(asm::vop2(op::V_CNDMASK_B32, 2, v(0), 1))
        .end();
    let (_, ir) = build(&a, WaveSize::Wave64);
    let [rl, cnd] = &ir.blocks()[0].ops[..] else {
        panic!()
    };
    assert!(ir.read(rl, Reg::EXEC_LO).is_none());
    assert!(ir.write(rl, s(4)).is_some());
    assert!(ir.read(cnd, Reg::VCC_LO).is_some() && ir.read(cnd, Reg::VCC_HI).is_some());
    assert!(ir.read(cnd, Reg::EXEC_LO).is_some());
}

#[test]
fn memory_ops_read_their_descriptors_and_write_their_data() {
    let mut a = Asm::new();
    a.i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20))
        .i(&asm::mimg(op::IMAGE_SAMPLE, 0, 4, 8, 16))
        .i(&asm::exp_mrt0(0))
        .end();
    let (_, ir) = build(&a, WaveSize::Wave64);
    let [load, sample, export] = &ir.blocks()[0].ops[..] else {
        panic!()
    };
    assert_eq!(load.class, OpClass::ScalarMemory);
    assert_eq!(ir.writes(load).len(), 8);
    assert_eq!(ir.read(sample, s(8)), ir.write(load, s(8)));
    assert!(ir.read(sample, s(16)).is_some(), "the sampler");
    assert_eq!(ir.writes(sample).len(), 4);
    assert_eq!(ir.keeps(sample).len(), 4);
    assert_eq!(export.class, OpClass::Export);
    assert_eq!(
        ir.read(export, Reg::vgpr(3)),
        ir.write(sample, Reg::vgpr(3))
    );
}

#[test]
fn unsupported_instructions_and_bad_ranges_are_typed_errors() {
    let mut a = Asm::new();
    a.w(asm::sopk(op::S_CALL_B64, 0, 0)).end();
    let (program, cfg) = a.build(WaveSize::Wave64);
    assert_eq!(
        Ir::build(&program, &cfg, IrOptions::default()),
        Err(IrError::Unsupported {
            offset: 0,
            what: "s_call_b64"
        })
    );
    // s_mov_b64 s[105:106] runs into vcc_lo, which is a register; s[127:128] does not exist.
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, EXEC + 1, 0)).end();
    let (program, cfg) = a.build(WaveSize::Wave64);
    assert_eq!(
        Ir::build(&program, &cfg, IrOptions::default()),
        Err(IrError::RegisterRange { offset: 0 })
    );
}

#[test]
fn a_loop_back_to_the_entry_is_refused() {
    let mut a = Asm::new();
    a.label("top")
        .w(asm::sopc(op::S_CMP_EQ_U32, 0, 1))
        .branch(op::S_CBRANCH_SCC1, "top")
        .end();
    let (program, cfg) = a.build(WaveSize::Wave64);
    assert_eq!(
        Ir::build(&program, &cfg, IrOptions::default()),
        Err(IrError::EntryLoop)
    );
}

#[test]
fn the_printer_names_blocks_phis_and_branches() {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(0), 1))
        .branch(op::S_CBRANCH_VCCZ, "j")
        .w(asm::vop1(op::V_MOV_B32, 0, int(1)))
        .label("j")
        .i(&asm::exp_mrt0(0))
        .end();
    let (program, ir) = build(&a, WaveSize::Wave32);
    let text = ir.text(&program);
    assert!(text.contains("b0:\n"), "{text}");
    assert!(text.contains("branch Vccz"), "{text}");
    assert!(text.contains("b2: <- b0 b1"), "{text}");
    assert!(text.contains("= phi v0"), "{text}");
}

#[test]
fn the_fetch_call_returns_to_the_next_instruction() {
    let mut a = Asm::new();
    a.w(asm::sop1(0x21, 2, 4))
        .w(asm::vop1(op::V_MOV_B32, 1, v(0)))
        .end();
    let (_, ir) = build(&a, WaveSize::Wave64);
    let [call, mov] = &ir.blocks()[0].ops[..] else {
        panic!()
    };
    assert_eq!(call.class, OpClass::FetchCall);
    assert!(ir.read(call, s(4)).is_some() && ir.write(call, s(2)).is_some());
    assert_eq!(ir.read(mov, Reg::vgpr(0)), ir.input(Reg::vgpr(0)));
}
