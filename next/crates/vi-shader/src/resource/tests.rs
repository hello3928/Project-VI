//! Resource tracing tests on synthetic programs.

use super::*;
use crate::asm::{self, Asm, LITERAL, int, op, v};
use crate::cfg::BlockId;
use crate::ir::IrOptions;
use crate::isa::WaveSize;

fn param(kind: RootKind, user_data: u8, sgprs: u32, slot: u8) -> RootParam {
    RootParam {
        kind,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    }
}

fn trace_asm(a: &Asm, params: &[RootParam]) -> Resources {
    let (program, cfg) = a.build(WaveSize::Wave64);
    let ir = Ir::build(&program, &cfg, IrOptions::default()).expect("the IR builds");
    trace(&program, &ir, HwStage::Ps, params).expect("resources trace")
}

fn at(op: u32) -> OpRef {
    OpRef {
        block: BlockId(0),
        op,
    }
}

#[test]
fn a_table_descriptor_is_loaded_at_a_constant_offset_from_its_root_parameter() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 16, 0, 0x40))
        .i(&asm::mimg(op::IMAGE_SAMPLE, 0, 4, 8, 16))
        .end();
    let r = trace_asm(&a, &[param(RootKind::Table, 0, 1, 3)]);
    let [image, sampler] = r.uses() else {
        panic!("{:?}", r.uses())
    };
    assert_eq!(image.role, Role::Image);
    assert_eq!(
        image.source,
        Source::Loaded {
            load: at(1),
            first: 0,
            patched: false
        }
    );
    assert_eq!(sampler.role, Role::Sampler);
    let load = r.scalar_loads()[0];
    let Base::UserData {
        sgpr: 0,
        param: Some(p),
    } = load.base
    else {
        panic!("{load:?}")
    };
    assert_eq!((p.slot, p.kind, p.dword), (3, RootKind::Table, 0));
    assert_eq!(load.offset, Offset::Constant(0x20));
    assert_eq!(r.scalar_loads()[1].offset, Offset::Constant(0x40));
}

#[test]
fn a_heap_descriptor_is_loaded_at_a_computed_index() {
    let mut a = Asm::new();
    a.w(asm::sop2(op::S_LSHL_B32, 4, 3, int(5)))
        .w(asm::sop2(op::S_ADD_U32, 6, 2, 4))
        .w(asm::sop1(op::S_MOV_B32, 7, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 6, 0))
        .i(&asm::mimg(op::IMAGE_SAMPLE, 0, 4, 8, 16))
        .end();
    let params = [
        param(RootKind::ResourceHeap, 2, 1, 0),
        param(RootKind::Constants, 3, 1, 1),
    ];
    let r = trace_asm(&a, &params);
    let load = r.scalar_loads()[0];
    assert!(matches!(
        load.base,
        Base::UserData {
            sgpr: 2,
            param: Some(ParamRef {
                kind: RootKind::ResourceHeap,
                ..
            })
        }
    ));
    let Offset::Dynamic { constant: 0, index } = load.offset else {
        panic!("{load:?}")
    };
    assert!(matches!(r.origin(index), Some(Origin::Computed { .. })));
    assert!(matches!(r.uses()[0].source, Source::Loaded { .. }));
}

#[test]
fn a_buffer_built_around_a_root_descriptor_is_built() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 2, int(-1)))
        .i(&[asm::sop1(op::S_MOV_B32, 3, LITERAL), 0x0002_7FAC])
        .i(&asm::mubuf(op::BUFFER_LOAD_DWORD, 0, 1, 0, int(0)))
        .end();
    let r = trace_asm(&a, &[param(RootKind::Descriptor, 0, 2, 0)]);
    let [u] = r.uses() else { panic!() };
    assert_eq!(u.role, Role::Buffer);
    let Source::Built { address } = u.source else {
        panic!("{u:?}")
    };
    assert!(matches!(
        r.origin(address),
        Some(Origin::UserData { sgpr: 0, .. })
    ));
    assert_eq!(r.origin(u.words[3]), Some(Origin::Constant(0x0002_7FAC)));
}

#[test]
fn a_constant_table_after_the_code_is_read_through_the_program_counter() {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_GETPC_B64, 0, 0))
        .i(&[asm::sop2(op::S_ADD_U32, 0, 0, LITERAL), 0x100])
        .w(asm::sop2(op::S_ADDC_U32, 1, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 4, 0, 0))
        .end();
    let r = trace_asm(&a, &[]);
    let load = r.scalar_loads()[0];
    assert_eq!(load.base, Base::Code);
    assert_eq!(load.offset, Offset::Constant(0x100));
    assert_eq!(load.dwords, 4);
}

#[test]
fn a_descriptor_read_from_the_first_lane_is_per_lane() {
    let mut a = Asm::new();
    for i in 0..4 {
        a.w(asm::vop1(op::V_READFIRSTLANE_B32, 8 + i, v(4 + i)));
    }
    a.i(&asm::mubuf(op::BUFFER_LOAD_DWORD, 0, 1, 8, int(0)))
        .end();
    let r = trace_asm(&a, &[]);
    assert_eq!(r.uses()[0].source, Source::PerLane);
}

#[test]
fn a_scalar_buffer_load_names_its_loaded_buffer() {
    let mut a = Asm::new();
    a.i(&asm::smem(op::S_LOAD_DWORDX4, 8, 0, 0))
        .i(&asm::smem(op::S_BUFFER_LOAD_DWORD, 4, 8, 0x10))
        .end();
    let r = trace_asm(&a, &[param(RootKind::Table, 0, 1, 0)]);
    let [u] = r.uses() else { panic!() };
    assert_eq!(u.role, Role::ScalarBuffer);
    assert!(matches!(u.source, Source::Loaded { load, .. } if load == at(0)));
    let load = r.scalar_loads()[1];
    assert_eq!(load.base, Base::Loaded { load: at(0) });
    assert_eq!(load.offset, Offset::Constant(0x10));
}

#[test]
fn root_constants_passed_in_user_data_are_user_data() {
    let mut a = Asm::new();
    a.i(&asm::mubuf(op::BUFFER_LOAD_DWORD, 0, 1, 4, int(0)))
        .end();
    let r = trace_asm(&a, &[param(RootKind::Constants, 4, 4, 2)]);
    assert!(matches!(
        r.uses()[0].source,
        Source::UserData {
            sgpr: 4,
            param: Some(ParamRef { slot: 2, .. })
        }
    ));
}

#[test]
fn values_joined_from_different_origins_are_joined() {
    let mut a = Asm::new();
    a.w(asm::sopc(op::S_CMP_EQ_U32, 0, 1))
        .branch(op::S_CBRANCH_SCC1, "j")
        .i(&asm::smem(op::S_LOAD_DWORDX4, 4, 2, 0))
        .label("j")
        .i(&asm::mubuf(op::BUFFER_LOAD_DWORD, 0, 1, 4, int(0)))
        .end();
    let r = trace_asm(&a, &[]);
    let u = &r.uses()[0];
    assert!(matches!(r.origin(u.words[0]), Some(Origin::Joined { .. })));
    assert_eq!(u.source, Source::Mixed);
}

#[test]
fn a_sampler_built_of_constant_ops_is_a_constant() {
    // s_movk_i32 s16, 0x92; s_bfm_b32 s17, 2, 22; s_lshl_b32 s18, 3, 4;
    // s_mov_b32 s19, 0: four words the code fixes, as compilers build an
    // immediate sampler.
    const S_MOVK_I32: u32 = 0x00;
    const S_BFM_B32: u32 = 0x24;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20))
        .w(asm::sopk(S_MOVK_I32, 16, 0x92))
        .w(asm::sop2(S_BFM_B32, 17, int(2), int(22)))
        .w(asm::sop2(op::S_LSHL_B32, 18, int(3), int(4)))
        .w(asm::sop1(op::S_MOV_B32, 19, int(0)))
        .i(&asm::mimg(op::IMAGE_SAMPLE, 0, 4, 8, 16))
        .end();
    let r = trace_asm(&a, &[param(RootKind::Table, 0, 1, 0)]);
    let [_, sampler] = r.uses() else {
        panic!("{:?}", r.uses())
    };
    assert_eq!(sampler.source, Source::Constant);
    let words: Vec<_> = sampler.words.iter().map(|&w| r.origin(w)).collect();
    let expected = [0x92, 3 << 22, 3 << 4, 0].map(|c| Some(Origin::Constant(c)));
    assert_eq!(words, expected);
}
