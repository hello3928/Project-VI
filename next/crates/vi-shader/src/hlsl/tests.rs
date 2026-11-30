//! Tests of the HLSL stage on synthetic programs: instruction words built
//! here, translated, and (where DXC is installed) compiled and validated.
//! [`gpu_tests`](super::gpu_tests) runs some of them on the GPU.

use super::{
    Components, HostConstant, HostWave, Interface, Link, Options, Refusal, Signatures, Stage,
    Translation, UserSource, ViewKind, translate,
};
use crate::asm::{self, Asm, EXEC, NULL, VCC, int, op, v};
use crate::container::{
    ComputeIo, HwStage, MeshIo, NativeProgram, PsInput, RootKind, RootParam, SignatureElement,
    StageIo, Usage, VsOutput,
};
use crate::isa::WaveSize;

pub(super) const GLOBAL_LOAD_DWORD: u32 = 0x0c;
pub(super) const GLOBAL_STORE_DWORD: u32 = 0x1c;
pub(super) const V_LSHLREV_B32: u32 = 0x1a;
pub(super) const S_BARRIER: u32 = 0x0a;
pub(super) const S_LSHR_B32: u32 = 0x20;
pub(super) const DS_WRITE_B32: u32 = 0x0d;
pub(super) const DS_READ_B32: u32 = 0x36;
pub(super) const DS_SWIZZLE_B32: u32 = 0x35;

/// `global_load_dword vdst, vaddr, s[saddr:saddr+1] offset:off`.
pub(super) fn global_load(vdst: u32, vaddr: u32, saddr: u32, off: u32) -> [u32; 2] {
    [
        0x37 << 26 | GLOBAL_LOAD_DWORD << 18 | 2 << 14 | (off & 0xFFF),
        vdst << 24 | saddr << 16 | vaddr,
    ]
}

/// `global_store_dword vaddr, vdata, s[saddr:saddr+1] offset:off`.
pub(super) fn global_store(vaddr: u32, vdata: u32, saddr: u32, off: u32) -> [u32; 2] {
    [
        0x37 << 26 | GLOBAL_STORE_DWORD << 18 | 2 << 14 | (off & 0xFFF),
        saddr << 16 | vdata << 8 | vaddr,
    ]
}

/// `global_atomic_<code> [vdst,] vaddr, vdata, s[saddr:saddr+1]
/// offset:off`, returning the old value to `vdst` with `glc`.
pub(super) fn global_atomic(
    code: u32,
    (vdst, glc): (u32, bool),
    vaddr: u32,
    vdata: u32,
    (saddr, off): (u32, u32),
) -> [u32; 2] {
    [
        0x37 << 26 | code << 18 | u32::from(glc) << 16 | 2 << 14 | (off & 0xFFF),
        vdst << 24 | saddr << 16 | vdata << 8 | vaddr,
    ]
}

/// A DS op with a 16-bit offset: `vdst`, `addr`, `data0`.
pub(super) fn ds(opcode: u32, vdst: u32, addr: u32, data0: u32, offset: u32) -> [u32; 2] {
    [
        0x36 << 26 | opcode << 18 | (offset & 0xFFFF),
        vdst << 24 | data0 << 8 | addr,
    ]
}

/// A VOP1 op with DPP16 on its source VGPR.
pub(super) fn vop1_dpp(opcode: u32, vdst: u32, src: u32, ctrl: u32, bound_ctrl: bool) -> [u32; 2] {
    [
        asm::vop1(opcode, vdst, 250),
        src | ctrl << 8 | u32::from(bound_ctrl) << 19 | 0xF << 24 | 0xF << 28,
    ]
}

/// The words of a compute program that loads `a`, `b`, `c` per lane from
/// title memory at the root descriptor in s[0:1] (offsets 0, 256, 512)
/// into v2, v3, v4, runs `body`, and stores v5 at offset 768.
pub(super) fn lanes_program(body: &[u32]) -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::vop2(V_LSHLREV_B32, 1, int(2), 0))
        .i(&global_load(2, 1, 0, 0))
        .i(&global_load(3, 1, 0, 256))
        .i(&global_load(4, 1, 0, 512))
        .w(asm::vop1(op::V_MOV_B32, 5, v(4)))
        .i(body)
        .i(&global_store(1, 5, 0, 768))
        .end();
    a.words()
}

/// A compute program of `threads` lanes with a root descriptor in user
/// data 0-1.
pub(super) fn compute(
    words: Vec<u32>,
    wave: WaveSize,
    threads: u32,
    lds_bytes: u32,
) -> NativeProgram {
    let rsrc2 = 2 << 1 | (lds_bytes.div_ceil(512) & 0x1FF) << 15;
    NativeProgram {
        stage: HwStage::Cs,
        wave,
        code: words,
        vgprs: 16,
        sgprs: Some(16),
        lds_bytes: Some(lds_bytes),
        user_data: vec![RootParam {
            kind: RootKind::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        resources: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [threads, 1, 1],
        }),
    }
}

pub(super) fn ok(p: &NativeProgram, options: Options) -> Translation {
    translate(p, Signatures::default(), &options).expect("the program translates")
}

/// Compiles and validates `t` when DXC is installed; `None` when not.
pub(super) fn compile(t: &Translation) -> Option<Vec<u8>> {
    let dxc = match crate::dxc::Dxc::shared() {
        Ok(d) => d,
        Err(crate::dxc::DxcError::NotFound) => {
            assert!(
                crate::dxc::find().is_err(),
                "DXC is installed but did not load"
            );
            return None;
        }
        Err(e) => {
            let loaded: Result<(), _> = Err(e);
            assert!(loaded.is_ok(), "DXC does not load: {loaded:?}");
            return None;
        }
    };
    let job = crate::dxc::Job {
        source: &t.source,
        entry: t.interface.entry,
        profile: t.interface.profile,
        arguments: Translation::compile_arguments(),
    };
    let r = dxc.compile(&job);
    assert!(r.is_ok(), "{r:?}\n{}", t.source);
    r.ok().map(|c| c.dxil)
}

fn has_user(i: &Interface, dword: u8, source: UserSource) -> bool {
    i.user_data
        .iter()
        .any(|u| u.dword == dword && u.source == source)
}

#[test]
fn a_compute_program_becomes_hlsl_that_dxc_validates() {
    let words = lanes_program(&[asm::vop2(op::V_ADD_F32, 5, v(2), 3)]);
    let t = ok(&compute(words, WaveSize::Wave32, 64, 0), Options::default());
    let i = &t.interface;
    assert_eq!(
        (i.stage, i.profile, i.entry),
        (Stage::Compute, "cs_6_6", "main")
    );
    assert_eq!(i.threads, [64, 1, 1]);
    assert_eq!(i.wave_size, Some(32));
    assert!(i.page_table && i.page_writes && !i.view_slots);
    assert!(has_user(
        i,
        0,
        UserSource::Address {
            parameter: 0,
            high: false
        }
    ));
    assert!(has_user(
        i,
        1,
        UserSource::Address {
            parameter: 0,
            high: true
        }
    ));
    assert_eq!(i.abi_version, super::ABI_VERSION);
    let hc: Vec<(u8, HostConstant)> = vec![
        (0, HostConstant::PageBaseLow),
        (1, HostConstant::PageBaseHigh),
    ];
    assert_eq!(i.host_constants, hc);
    assert!(t.source.contains("[WaveSize(32)]"));
    if let Some(dxil) = compile(&t) {
        assert_eq!(dxil.get(..4), Some(&b"DXBC"[..]));
    }
}

/// `if (v2 < v3) v5 = 1 else v5 = 2`, through EXEC as compilers emit it.
fn if_else_body() -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 6, VCC))
        .w(asm::sop2(op::S_XOR_B64, 6, EXEC, 6))
        .branch(op::S_CBRANCH_EXECZ, "else")
        .w(asm::vop1(op::V_MOV_B32, 5, int(1)))
        .label("else")
        .w(asm::sop1(op::S_OR_SAVEEXEC_B64, 6, 6))
        .w(asm::sop2(op::S_XOR_B64, EXEC, EXEC, 6))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vop1(op::V_MOV_B32, 5, int(2)))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 6));
    a.words()
}

#[test]
fn an_exec_mask_if_else_becomes_lane_branches() {
    let p = compute(lanes_program(&if_else_body()), WaveSize::Wave64, 64, 0);
    let t = ok(
        &p,
        Options {
            host_wave: HostWave::Lanes64,
            ..Options::default()
        },
    );
    assert!(t.source.contains("if ("), "{}", t.source);
    assert!(t.source.contains("[WaveSize(64)]"));
    compile(&t);
    // On a 32-lane host the same program runs as two halves: exact here,
    // since nothing exchanges values between lanes.
    let t = ok(&p, Options::default());
    assert_eq!(t.interface.wave_size, Some(32));
    compile(&t);
}

#[test]
fn a_ballot_across_halves_goes_through_group_shared_memory() {
    // v_mov_b32 v5, vcc_lo after a compare: the low dword of a ballot.
    let body = [
        asm::vopc(op::V_CMP_LT_F32, v(2), 3),
        asm::vop1(op::V_MOV_B32, 5, VCC),
    ];
    let p = compute(lanes_program(&body), WaveSize::Wave64, 64, 0);
    let t = ok(&p, Options::default());
    assert!(t.source.contains("vi_share("), "{}", t.source);
    compile(&t);
    // Inside a lane branch not every thread reaches the exchange: the arm
    // is closed around it, and opened again after.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_GT_F32, v(2), 4))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .i(&body)
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 6));
    let branchy = compute(lanes_program(&a.words()), WaveSize::Wave64, 64, 0);
    let t = ok(&branchy, Options::default());
    assert!(t.source.contains("vi_share(vi_sv, vi_sg)"), "{}", t.source);
    compile(&t);
    let approx = Options {
        approximate_halves: true,
        ..Options::default()
    };
    compile(&ok(&p, approx));
    let whole = Options {
        host_wave: HostWave::Lanes64,
        ..Options::default()
    };
    let t = ok(&p, whole);
    assert!(t.source.contains("WaveActiveBallot"));
    compile(&t);
    // Thirty-two threads fill only the first half: exact on any host.
    compile(&ok(
        &compute(lanes_program(&body), WaveSize::Wave64, 32, 0),
        Options::default(),
    ));
}

#[test]
fn a_lane_read_in_a_lane_branch_needs_its_source_in_every_lane() {
    // v_mov_b32 v9, v2 in the branch, then v_readlane_b32 s8, v9, 40: a
    // lane outside the branch keeps an older v9, which the translation
    // has no value for.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_GT_F32, v(2), 4))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vop1(op::V_MOV_B32, 9, v(2)))
        .i(&asm::vop3(op::V_READLANE_B32, 8, [v(9), int(40), 0]))
        .w(asm::vop1(op::V_MOV_B32, 5, 8))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 6));
    let p = compute(lanes_program(&a.words()), WaveSize::Wave64, 64, 0);
    let r = translate(&p, Signatures::default(), &Options::default());
    assert_eq!(
        r.map(|_| ()),
        Err(Refusal::CrossHalf(crate::structure::LaneOpKind::ReadLane))
    );
}

#[test]
fn an_exchange_in_a_loop_not_every_thread_runs_alike_is_refused() {
    let body = [
        asm::vopc(op::V_CMP_LT_F32, v(2), 3),
        asm::vop1(op::V_MOV_B32, 5, VCC),
    ];
    // Inside a loop in the arm the arm cannot be closed.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_GT_F32, v(2), 4))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 8, int(0)))
        .label("loop")
        .i(&body)
        .w(asm::sop2(op::S_ADD_U32, 8, 8, int(1)))
        .w(asm::sopc(op::S_CMP_EQ_U32, 8, int(3)))
        .branch(op::S_CBRANCH_SCC0, "loop")
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 6));
    let looped = compute(lanes_program(&a.words()), WaveSize::Wave64, 64, 0);
    let r = translate(&looped, Signatures::default(), &Options::default());
    assert!(matches!(r, Err(Refusal::CrossHalf(_))), "{r:?}");
    // A loop that runs as many times as the wave's first thread index
    // says: the group's two waves iterate 0 and 64 times, so its barriers
    // would not pair up.
    let mut a = Asm::new();
    a.w(asm::vop1(op::V_READFIRSTLANE_B32, 8, v(0)))
        .w(asm::sop1(op::S_MOV_B32, 9, int(0)))
        .label("loop")
        .i(&body)
        .w(asm::sop2(op::S_ADD_U32, 9, 9, int(1)))
        .w(asm::sopc(op::S_CMP_LG_U32, 9, 8))
        .branch(op::S_CBRANCH_SCC1, "loop");
    let waves = compute(lanes_program(&a.words()), WaveSize::Wave64, 128, 0);
    let r = translate(&waves, Signatures::default(), &Options::default());
    assert_eq!(
        r.map(|_| ()),
        Err(Refusal::CrossHalf(crate::structure::LaneOpKind::Ballot))
    );
}

#[test]
fn lane_ops_lower_to_wave_reads() {
    let body = [
        asm::vop1(op::V_MOV_B32, 6, v(2)),
        vop1_dpp(op::V_MOV_B32, 5, 6, 0xB1, true)[0],
        vop1_dpp(op::V_MOV_B32, 5, 6, 0xB1, true)[1],
    ];
    let t = ok(
        &compute(lanes_program(&body), WaveSize::Wave32, 64, 0),
        Options::default(),
    );
    assert!(t.source.contains("WaveReadLaneAt"));
    compile(&t);
    let swz = ds(DS_SWIZZLE_B32, 5, 2, 0, 0x1F | 1 << 10);
    compile(&ok(
        &compute(lanes_program(&swz), WaveSize::Wave32, 64, 0),
        Options::default(),
    ));
}

#[test]
fn lds_becomes_group_shared_memory() {
    let body = [
        ds(DS_WRITE_B32, 0, 1, 2, 0)[0],
        ds(DS_WRITE_B32, 0, 1, 2, 0)[1],
        asm::sopp(S_BARRIER, 0),
        ds(DS_READ_B32, 5, 1, 0, 4)[0],
        ds(DS_READ_B32, 5, 1, 0, 4)[1],
    ];
    let t = ok(
        &compute(lanes_program(&body), WaveSize::Wave32, 64, 512),
        Options::default(),
    );
    assert!(t.source.contains("groupshared uint vi_lds[128];"));
    // The program writes title memory: the barrier orders it too.
    assert!(t.source.contains("AllMemoryBarrierWithGroupSync"));
    assert_eq!(t.interface.lds_bytes, 512);
    compile(&t);
}

pub(super) fn signature(
    name: &str,
    register: u32,
    system_value: u32,
    component_type: u32,
) -> SignatureElement {
    SignatureElement {
        name: name.into(),
        index: 0,
        system_value,
        component_type,
        register,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
        min_precision: 0,
    }
}

#[test]
fn a_pixel_program_interpolates_and_exports() {
    // v_interp_p1_f32 v2, v0, attr0.x; v_interp_p2_f32 v2, v1, attr0.x;
    // the same for .y into v3; exp mrt0 v2, v3, v2, v3.
    let p1 = |dst: u32, chan: u32| 0x32 << 26 | dst << 18 | chan << 8;
    let p2 = |dst: u32, chan: u32| 0x32 << 26 | dst << 18 | 1 << 16 | chan << 8 | 1;
    let mut a = Asm::new();
    a.w(p1(2, 0))
        .w(p2(2, 0))
        .w(p1(3, 1))
        .w(p2(3, 1))
        .w(asm::vop1(op::V_MOV_B32, 4, v(2)))
        .w(asm::vop1(op::V_MOV_B32, 5, v(3)))
        .i(&asm::exp_mrt0(2))
        .end();
    let p = NativeProgram {
        stage: HwStage::Ps,
        wave: WaveSize::Wave32,
        code: a.words(),
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: Vec::new(),
        resources: Vec::new(),
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 1,
                mask: 3,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 2,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    };
    let outputs = [signature("SV_Target", 0, 64, 3)];
    let sigs = Signatures {
        outputs: &outputs,
        ..Signatures::default()
    };
    let t = translate(&p, sigs, &Options::default()).expect("translates");
    assert_eq!(t.interface.parameters, vec![1]);
    assert!(t.source.contains("GetAttributeAtVertex(vi_a1"));
    assert!(t.source.contains("SV_Barycentrics"));
    compile(&t);
}

#[test]
fn a_vertex_program_exports_position_and_parameters() {
    let mut a = Asm::new();
    a.w(asm::vop1(op::V_MOV_B32, 1, int(0)))
        .w(asm::vop1(0x06, 2, v(0)))
        .w(asm::vop1(op::V_MOV_B32, 3, int(1)))
        .w(asm::vop1(op::V_MOV_B32, 4, 242))
        // exp pos0 v1, v2, v3, v4 done
        .i(&[
            0x3E << 26 | 1 << 11 | 12 << 4 | 0xF,
            1 | 2 << 8 | 3 << 16 | 4 << 24,
        ])
        // exp param0 v2, v2, v2, v2
        .i(&[0x3E << 26 | 32 << 4 | 0xF, 2 | 2 << 8 | 2 << 16 | 2 << 24])
        .end();
    let p = NativeProgram {
        stage: HwStage::Vs,
        wave: WaveSize::Wave64,
        code: a.words(),
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: Vec::new(),
        resources: Vec::new(),
        io: StageIo::Vs {
            inputs: Vec::new(),
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 1,
                param: 0,
                fp16: false,
                pack2: false,
            }],
        },
    };
    let t = ok(&p, Options::default());
    assert_eq!(t.interface.stage, Stage::Vertex);
    assert_eq!(t.interface.parameters, vec![1]);
    assert!(t.source.contains("SV_VertexID") && t.source.contains("ATTR1"));
    // The position takes the exported bits as floats: 1.0 is 1.0, not
    // 1065353216.
    for c in ["x", "y", "z", "w"] {
        assert!(
            t.source.contains(&format!("vi_opos.{c} = asfloat(")),
            "{}",
            t.source
        );
    }
    compile(&t);
}

#[test]
fn a_pixel_export_takes_its_bits_as_the_targets_component_type() {
    for (component_type, cast) in [(3, "asfloat"), (1, "asuint"), (2, "asint")] {
        let mut a = Asm::new();
        for r in 4..8 {
            a.w(asm::vop1(op::V_MOV_B32, r, int(1)));
        }
        a.i(&asm::exp_mrt0(4)).end();
        let p = NativeProgram {
            stage: HwStage::Ps,
            wave: WaveSize::Wave32,
            code: a.words(),
            vgprs: 8,
            sgprs: None,
            lds_bytes: None,
            user_data: Vec::new(),
            resources: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 2,
                db_shader_control: 0,
                patches: Vec::new(),
            },
        };
        let outputs = [signature("SV_Target", 0, 64, component_type)];
        let sigs = Signatures {
            outputs: &outputs,
            ..Signatures::default()
        };
        let t = translate(&p, sigs, &Options::default()).expect("translates");
        for c in ["x", "y", "z", "w"] {
            assert!(
                t.source.contains(&format!("vi_o0.{c} = {cast}(")),
                "{}",
                t.source
            );
        }
        compile(&t);
    }
}

#[test]
fn refusals_are_typed() {
    let mut es = compute(lanes_program(&[]), WaveSize::Wave64, 64, 0);
    es.stage = HwStage::Es;
    es.io = StageIo::None;
    assert_eq!(
        translate(&es, Signatures::default(), &Options::default()),
        Err(Refusal::Stage(HwStage::Es))
    );
    // v_movrels_b32 v5, v2.
    let p = compute(
        lanes_program(&[asm::vop1(0x43, 5, v(2))]),
        WaveSize::Wave32,
        64,
        0,
    );
    let r = translate(&p, Signatures::default(), &Options::default());
    assert!(
        matches!(r, Err(Refusal::Opcode("v_movrels_b32") | Refusal::Ir(_))),
        "{r:?}"
    );
    // A VGPR the hardware does not set on entry, read.
    let p = compute(
        lanes_program(&[asm::vop1(op::V_MOV_B32, 5, v(9))]),
        WaveSize::Wave32,
        64,
        0,
    );
    let r = translate(&p, Signatures::default(), &Options::default());
    assert_eq!(r.map(|_| ()), Err(Refusal::Entry(crate::ir::Reg::vgpr(9))));
    let _ = NULL;
}

/// `exp <target>` of the VGPRs from `first`, channels `en`.
fn exp(target: u32, en: u32, first: u32) -> [u32; 2] {
    [
        0x3E << 26 | 1 << 12 | target << 4 | en,
        first | (first + 1) << 8 | (first + 2) << 16 | (first + 3) << 24,
    ]
}

/// A mesh program of 64 lanes that allocates 64 vertices and triangles,
/// sets v1-v4 to 1, 2, 3, 4 and runs `body`.
pub(super) fn mesh(body: &[u32], clip_cntl: u32) -> NativeProgram {
    const S_SENDMSG: u32 = 0x10;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 124, asm::LITERAL))
        .w(64 | 64 << 12)
        .w(asm::sopp(S_SENDMSG, 9));
    for k in 1..=4 {
        a.w(asm::vop1(
            op::V_MOV_B32,
            k,
            int(i32::try_from(k).unwrap_or(0)),
        ));
    }
    a.i(body).end();
    mesh_of(a.words(), clip_cntl)
}

/// The mesh program `code`: 64 lanes, 64 vertices and triangles.
fn mesh_of(code: Vec<u32>, clip_cntl: u32) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Ms,
        wave: WaveSize::Wave64,
        code,
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: Vec::new(),
        resources: Vec::new(),
        io: StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
        }),
    }
}

#[test]
fn mesh_output_counts_dominate_the_exports_wherever_the_request_is_sent() {
    // The allocation sent only by wave 0 (s3 bits 24-27, after a scalar
    // branch), then pos0 and a primitive from every lane.
    const S_SENDMSG: u32 = 0x10;
    const S_BFE_U32: u32 = 0x27;
    let mut a = Asm::new();
    a.w(asm::sop2(S_BFE_U32, 8, 3, asm::LITERAL))
        .w(0x18 | 4 << 16)
        .w(asm::sopc(op::S_CMP_LG_U32, 8, int(0)))
        .branch(op::S_CBRANCH_SCC1, "exports")
        .w(asm::sop1(op::S_MOV_B32, 124, asm::LITERAL))
        .w(64 | 64 << 12)
        .w(asm::sopp(S_SENDMSG, 9))
        .label("exports");
    for k in 1..=4 {
        a.w(asm::vop1(op::V_MOV_B32, k, int(0)));
    }
    a.i(&exp(12, 0xF, 1)).i(&exp(20, 1, 1)).end();
    let t = ok(&mesh_of(a.words(), 0), Options::default());
    assert!(
        t.source.contains("any(vi_pi >= 64u)"),
        "a primitive of an index past the vertices is culled: {}",
        t.source
    );
    let counts = t.source.find("SetMeshOutputCounts(64u, 64u);");
    let first_branch = t.source.find("[branch] if");
    assert!(counts.is_some() && counts < first_branch, "{}", t.source);
    compile(&t);
}

/// A mesh program of two 64-lane console waves: `s_barrier` once, where
/// `branched`, only in the waves whose index (s3 bits 24-27) is 0, then
/// a primitive from every lane.
fn barrier_program(branched: bool) -> NativeProgram {
    const S_BFE_U32: u32 = 0x27;
    const S_BARRIER: u32 = 0x0A;
    let mut a = Asm::new();
    if branched {
        a.w(asm::sop2(S_BFE_U32, 8, 3, asm::LITERAL))
            .w(0x18 | 4 << 16)
            .w(asm::sopc(op::S_CMP_LG_U32, 8, int(0)))
            .branch(op::S_CBRANCH_SCC1, "exports");
    }
    a.w(asm::sopp(S_BARRIER, 0)).label("exports");
    for k in 1..=4 {
        a.w(asm::vop1(op::V_MOV_B32, k, int(0)));
    }
    a.i(&exp(12, 0xF, 1)).i(&exp(20, 1, 1)).end();
    let mut p = mesh_of(a.words(), 0);
    if let StageIo::Ms(m) = &mut p.io {
        m.threads = 128;
        m.max_vertices = 128;
        m.max_primitives = 128;
    }
    p
}

#[test]
fn a_mesh_barrier_the_groups_waves_reach_apart_is_counted() {
    let t = ok(&barrier_program(false), Options::default());
    assert!(t.source.contains("GroupMemoryBarrierWithGroupSync();"));
    assert!(!t.source.contains("vi_bar_end"), "{}", t.source);
    compile(&t);
    let t = ok(&barrier_program(true), Options::default());
    assert!(
        t.source.contains("vi_bar_end();\n") && t.source.contains("vi_barrier();"),
        "{}",
        t.source
    );
    compile(&t);
}

/// A mesh program of two 64-lane console waves: v0 is the thread's index
/// in the group (`v_mbcnt` and the wave index from s3), and the lane with
/// v0 = 0 alone waits at a first barrier (in an `if` on EXEC, as the
/// console's output request does); then every lane waits at a second.
fn first_lane_barrier_program() -> NativeProgram {
    const V_MBCNT_HI_U32_B32: u32 = 0x366;
    const V_LSHL_ADD_U32: u32 = 0x346;
    const S_BFE_U32: u32 = 0x27;
    let mut a = Asm::new();
    a.i(&asm::vop3(op::V_MBCNT_LO_U32_B32, 0, [int(-1), int(0), 0]))
        .i(&asm::vop3(V_MBCNT_HI_U32_B32, 0, [int(-1), v(0), 0]))
        .w(asm::sop2(S_BFE_U32, 8, 3, asm::LITERAL))
        .w(0x18 | 4 << 16)
        .i(&asm::vop3(V_LSHL_ADD_U32, 0, [8, int(6), v(0)]))
        .w(asm::sop1(op::S_MOV_B64, 10, EXEC))
        .w(asm::vopc(op::V_CMPX_EQ_U32, int(0), 0))
        .branch(op::S_CBRANCH_EXECZ, "join")
        .w(asm::sopp(S_BARRIER, 0))
        .label("join")
        .w(asm::sop1(op::S_MOV_B64, EXEC, 10))
        .w(asm::sopp(S_BARRIER, 0));
    for k in 1..=4 {
        a.w(asm::vop1(op::V_MOV_B32, k, int(0)));
    }
    a.i(&exp(12, 0xF, 1)).i(&exp(20, 1, 1)).end();
    let mut p = mesh_of(a.words(), 0);
    if let StageIo::Ms(m) = &mut p.io {
        m.threads = 128;
        m.max_vertices = 128;
        m.max_primitives = 128;
    }
    p
}

#[test]
fn a_barrier_one_lane_of_a_wave_reaches_is_run_by_its_whole_wave() {
    let t = ok(&first_lane_barrier_program(), Options::default());
    // Wave 0 holds the lane with index 0, wave 1 none: every thread of
    // wave 0 waits there, outside the lane's `if`.
    assert!(
        t.source
            .contains("if (((vi_gi >> 6u) == 0u && (true))) vi_barrier();"),
        "{}",
        t.source
    );
    assert!(t.source.contains("vi_bar_end();"), "{}", t.source);
    compile(&t);
}

/// A compute program of two 32-lane console waves whose wave 0 waits at
/// a barrier in a branch on `v2 > v4`, a lane condition.
fn lane_barrier_program() -> NativeProgram {
    let mut a = Asm::new();
    a.w(asm::vop1(op::V_READFIRSTLANE_B32, 8, v(0)))
        .w(asm::sop2(S_LSHR_B32, 8, 8, int(5)))
        .w(asm::sopc(op::S_CMP_LG_U32, 8, int(0)))
        .branch(op::S_CBRANCH_SCC1, "end")
        .w(asm::vopc(op::V_CMP_GT_F32, v(2), 4))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B32, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "join")
        .w(asm::sopp(S_BARRIER, 0))
        .label("join")
        .w(asm::sop2(op::S_OR_B32, EXEC, EXEC, 6))
        .label("end");
    compute(lanes_program(&a.words()), WaveSize::Wave32, 64, 0)
}

#[test]
fn a_barrier_a_waves_lanes_reach_apart_is_refused_where_the_group_reaches_it_apart() {
    let r = translate(
        &lane_barrier_program(),
        Signatures::default(),
        &Options::default(),
    );
    assert_eq!(
        r.map(|_| ()),
        Err(Refusal::Flow(
            "a group barrier the waves reach apart, which a wave's lanes reach apart"
        ))
    );
    // A group of one wave has no other wave to count.
    let mut one = lane_barrier_program();
    if let StageIo::Cs(c) = &mut one.io {
        c.threads = [32, 1, 1];
    }
    compile(&ok(&one, Options::default()));
}

/// Where a consuming wave's exchange lies against its barrier, in
/// [`producer_consumer_mesh`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Consumer {
    /// Waits, reads LDS, then takes the first lane's copy.
    ExchangesAfter,
    /// Takes the first lane's copy, then waits.
    ExchangesBefore,
    /// Takes the first lane's copy, waits, and takes it again.
    ExchangesAround,
    /// Takes the first lane's copy and never waits.
    NeverWaits,
}

/// A mesh program of two 64-lane console waves (each two host waves on a
/// 32-lane host) in a producer's and a consumer's branch on the wave
/// index (s3 bits 24-27), the form in which a mesh program's first wave
/// hands the second its output counts: wave 0 writes v2 to LDS and waits
/// at a barrier, wave 1 reads it back and takes the first lane's copy
/// (`v_readfirstlane_b32`, an exchange across the halves), waiting at a
/// barrier of its own where `consumer` says; then every lane exports.
fn producer_consumer_mesh(consumer: Consumer) -> NativeProgram {
    const V_MBCNT_HI_U32_B32: u32 = 0x366;
    const S_BFE_U32: u32 = 0x27;
    const V_ADD_NC_U32: u32 = 0x25;
    let mut a = Asm::new();
    a.i(&asm::vop3(op::V_MBCNT_LO_U32_B32, 0, [int(-1), int(0), 0]))
        .i(&asm::vop3(V_MBCNT_HI_U32_B32, 0, [int(-1), v(0), 0]))
        .w(asm::vop2(V_LSHLREV_B32, 1, int(2), 0))
        .w(asm::vop1(op::V_MOV_B32, 2, int(3)))
        .w(asm::sop2(S_BFE_U32, 8, 3, asm::LITERAL))
        .w(0x18 | 4 << 16)
        .w(asm::sopc(op::S_CMP_LG_U32, 8, int(0)))
        .branch(op::S_CBRANCH_SCC1, "consumer")
        .i(&ds(DS_WRITE_B32, 0, 1, 2, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .branch(op::S_BRANCH, "join")
        .label("consumer");
    if consumer == Consumer::ExchangesAfter {
        a.w(asm::sopp(S_BARRIER, 0));
    }
    a.i(&ds(DS_READ_B32, 2, 1, 0, 0))
        .w(asm::vop1(op::V_READFIRSTLANE_B32, 9, v(2)))
        .w(asm::vop1(op::V_MOV_B32, 2, 9));
    if matches!(
        consumer,
        Consumer::ExchangesBefore | Consumer::ExchangesAround
    ) {
        a.w(asm::sopp(S_BARRIER, 0));
    }
    if consumer == Consumer::ExchangesAround {
        a.w(asm::vop2(V_ADD_NC_U32, 2, v(1), 2))
            .w(asm::vop1(op::V_READFIRSTLANE_B32, 9, v(2)))
            .w(asm::vop1(op::V_MOV_B32, 2, 9));
    }
    a.label("join");
    for k in [1, 3, 4] {
        a.w(asm::vop1(op::V_MOV_B32, k, int(0)));
    }
    a.i(&exp(12, 0xF, 1)).i(&exp(20, 1, 1)).end();
    let mut p = mesh_of(a.words(), 0);
    p.lds_bytes = Some(512);
    if let StageIo::Ms(m) = &mut p.io {
        m.threads = 128;
        m.max_vertices = 128;
        m.max_primitives = 128;
    }
    p
}

#[test]
fn an_exchange_after_barriers_each_wave_meets_in_its_own_branch_is_counted() {
    // Before: refused for a barrier the waves reach apart, before an
    // exchange across halves.
    let t = ok(
        &producer_consumer_mesh(Consumer::ExchangesAfter),
        Options::default(),
    );
    let body = t.source.split("void main").nth(1).unwrap_or("");
    assert!(body.contains("vi_bar_end();"), "{}", t.source);
    // The producer's arm is written first, so every thread meets the
    // exchange after one barrier: its own arm's, or the producer's.
    let producer = body.find("vi_lds_store(").unwrap_or(usize::MAX);
    let share = body.find("vi_share(").unwrap_or(0);
    assert!(producer < share, "{}", t.source);
    assert_eq!(body.matches("vi_barrier();").count(), 2, "{}", t.source);
    compile(&t);
    // The consumer exchanging before its barrier: its arm is written
    // first, where no thread has met a barrier yet.
    let t = ok(
        &producer_consumer_mesh(Consumer::ExchangesBefore),
        Options::default(),
    );
    let body = t.source.split("void main").nth(1).unwrap_or("");
    let producer = body.find("vi_lds_store(").unwrap_or(0);
    let share = body.find("vi_share(").unwrap_or(usize::MAX);
    assert!(share < producer, "{}", t.source);
    compile(&t);
    // A consumer that never waits exchanges where no thread has met a
    // barrier; the producer's waits for it to end, as on the console.
    compile(&ok(
        &producer_consumer_mesh(Consumer::NeverWaits),
        Options::default(),
    ));
}

#[test]
fn an_exchange_where_the_waves_have_met_different_barriers_is_refused() {
    // The consumer exchanges before its barrier and after it: whichever
    // arm is written first, at one of its exchanges the producer's threads
    // have met one barrier more or one fewer, and the exchange's host
    // barriers would pair with the producer's.
    let r = translate(
        &producer_consumer_mesh(Consumer::ExchangesAround),
        Signatures::default(),
        &Options::default(),
    );
    assert_eq!(
        r.map(|_| ()),
        Err(Refusal::Flow(
            "a group barrier the waves reach apart, before an exchange across halves"
        ))
    );
}

/// `while (a != 0) { v5 += 1; a >>= 1; }` with EXEC narrowed per lane
/// (its 64-bit form where `wave64`): the lanes leave the loop at
/// different iterations.
fn bit_length_loop(wave64: bool) -> Vec<u32> {
    const S_AND_B32: u32 = 0x0e;
    const V_CMP_NE_U32: u32 = 0xc5;
    const V_ADD_NC_U32: u32 = 0x25;
    const V_LSHRREV_B32: u32 = 0x16;
    let (mov, and) = if wave64 {
        (op::S_MOV_B64, op::S_AND_B64)
    } else {
        (op::S_MOV_B32, S_AND_B32)
    };
    let mut a = Asm::new();
    a.w(asm::sop1(mov, 6, EXEC))
        .w(asm::vop1(op::V_MOV_B32, 5, int(0)))
        .label("loop")
        .w(asm::vopc(V_CMP_NE_U32, int(0), 2))
        .w(asm::sop2(and, EXEC, EXEC, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vop2(V_ADD_NC_U32, 5, int(1), 5))
        .w(asm::vop2(V_LSHRREV_B32, 2, int(1), 2))
        .branch(op::S_BRANCH, "loop")
        .label("end")
        .w(asm::sop1(mov, EXEC, 6));
    a.words()
}

/// [`bit_length_loop`], then every lane writes its count to LDS, waits
/// at a barrier and reads the count of the thread 32 on (v5): in the
/// other console wave of a group of two 32-lane waves.
pub(super) fn barrier_after_a_divergent_loop(wave64: bool) -> Vec<u32> {
    const V_ADD_NC_U32: u32 = 0x25;
    const V_AND_B32: u32 = 0x1b;
    let mut a = Asm::new();
    a.i(&bit_length_loop(wave64))
        .i(&ds(DS_WRITE_B32, 0, 1, 5, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .w(asm::vop2(V_ADD_NC_U32, 6, asm::LITERAL, 1))
        .w(128)
        .w(asm::vop2(V_AND_B32, 6, asm::LITERAL, 6))
        .w(0xFF)
        .i(&ds(DS_READ_B32, 5, 6, 0, 0));
    a.words()
}

#[test]
fn a_barrier_every_thread_reaches_after_a_divergent_loop_is_the_groups() {
    // Two 32-lane console waves whose lanes leave the loop apart: the
    // barrier after it is reached on a lane condition, but by every lane
    // once. Before: refused for a barrier the waves reach apart, which a
    // wave's lanes reach apart.
    let p = compute(
        lanes_program(&barrier_after_a_divergent_loop(false)),
        WaveSize::Wave32,
        64,
        512,
    );
    let t = ok(&p, Options::default());
    assert!(!t.source.contains("vi_bar_end"), "{}", t.source);
    assert!(t.source.contains("\n  vi_barrier();\n"), "{}", t.source);
    compile(&t);
    // One split 64-lane console wave, whose halves meet it together.
    let p = compute(
        lanes_program(&barrier_after_a_divergent_loop(true)),
        WaveSize::Wave64,
        64,
        512,
    );
    compile(&ok(&p, Options::default()));
}

/// [`bit_length_loop`] on a 32-lane wave, then wave 0 (by its first
/// lane's thread id) writes its counts to LDS and waits at a barrier in
/// its own branch, and wave 1 waits at another and reads them (v5).
pub(super) fn wave_barriers_after_a_divergent_loop() -> Vec<u32> {
    const V_SUBREV_NC_U32: u32 = 0x27;
    let mut a = Asm::new();
    a.i(&bit_length_loop(false))
        .w(asm::vop1(op::V_READFIRSTLANE_B32, 8, v(0)))
        .w(asm::sop2(S_LSHR_B32, 8, 8, int(5)))
        .w(asm::sopc(op::S_CMP_LG_U32, 8, int(0)))
        .branch(op::S_CBRANCH_SCC1, "other")
        .i(&ds(DS_WRITE_B32, 0, 1, 5, 0))
        .w(asm::sopp(S_BARRIER, 0))
        .branch(op::S_BRANCH, "join")
        .label("other")
        .w(asm::sopp(S_BARRIER, 0))
        .w(asm::vop2(V_SUBREV_NC_U32, 6, asm::LITERAL, 1))
        .w(128)
        .i(&ds(DS_READ_B32, 5, 6, 0, 0))
        .label("join");
    a.words()
}

#[test]
fn barriers_behind_the_waves_scalars_after_a_divergent_loop_are_counted() {
    // The loop's lanes leave it apart, so the structuring stage's reach of
    // the blocks after it holds their compare; from the loop's exit, which
    // every lane reaches, the barriers are behind the wave's own scalars.
    // Before: refused for a barrier the waves reach apart, which a wave's
    // lanes reach apart.
    let p = compute(
        lanes_program(&wave_barriers_after_a_divergent_loop()),
        WaveSize::Wave32,
        64,
        512,
    );
    let t = ok(&p, Options::default());
    assert!(t.source.contains("vi_bar_end();"), "{}", t.source);
    compile(&t);
}

/// The (semantic, index, register) of each element of signature part
/// `part` (`OSG1`, `PSG1`) of a DXIL container.
fn signature_registers(dxil: &[u8], part: [u8; 4]) -> Vec<(String, u32, u32)> {
    let u32_at = |b: &[u8], at: usize| -> u32 {
        b.get(at..at + 4)
            .map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
    };
    let parts = u32_at(dxil, 28) as usize;
    for k in 0..parts {
        let at = u32_at(dxil, 32 + 4 * k) as usize;
        if dxil.get(at..at + 4) != Some(&part[..]) {
            continue;
        }
        let data = &dxil[at + 8..];
        let count = u32_at(data, 0) as usize;
        let first = u32_at(data, 4) as usize;
        return (0..count)
            .map(|e| {
                let el = first + 32 * e;
                let name_at = u32_at(data, el + 4) as usize;
                let name: String = data[name_at..]
                    .iter()
                    .take_while(|&&c| c != 0)
                    .map(|&c| char::from(c))
                    .collect();
                (name, u32_at(data, el + 8), u32_at(data, el + 20))
            })
            .collect();
    }
    Vec::new()
}

/// A mesh program exporting the position, parameters 0-2 to `rows` and
/// a primitive.
fn mesh_rows(rows: [u8; 3]) -> NativeProgram {
    let mut p = mesh(
        &[
            exp(12, 0xF, 1),
            exp(32, 0xF, 1),
            exp(33, 0xF, 1),
            exp(34, 0xF, 1),
            exp(20, 1, 1),
        ]
        .concat(),
        0,
    );
    if let StageIo::Ms(m) = &mut p.io {
        m.outputs = rows
            .iter()
            .zip(0u8..)
            .map(|(&row, param)| VsOutput {
                usage: Usage::Generic,
                row,
                param,
                fp16: false,
                pack2: false,
            })
            .collect();
    }
    p
}

#[test]
fn a_mesh_programs_rows_land_in_the_registers_a_pixel_programs_do() {
    // Rows 0, 2 and 5: rows 1, 3 and 4 are not written but declared whole
    // (DXC packs narrower ones into other rows' registers), so every row
    // keeps register 1 + row, after the position, as a pixel program
    // declares them.
    let t = ok(&mesh_rows([0, 2, 5]), Options::default());
    assert!(t.source.contains("uint4 a3 : ATTR3;"), "{}", t.source);
    let Some(dxil) = compile(&t) else {
        return;
    };
    let regs = signature_registers(&dxil, *b"OSG1");
    for row in 0..=5u32 {
        let reg = regs
            .iter()
            .find(|(n, i, _)| n == "ATTR" && *i == row)
            .map(|r| r.2);
        assert_eq!(reg, Some(row + 1), "row {row}: {regs:?}");
    }
}

#[test]
fn mesh_outputs_past_the_hosts_size_limit_are_refused() {
    // Rows up to 31 of 64 vertices: 33 rows of four dwords, 33,792 bytes
    // with the primitives' cull flags, past the validator's 32 KiB.
    let r = translate(
        &mesh_rows([0, 1, 31]),
        Signatures::default(),
        &Options::default(),
    );
    assert_eq!(
        r.map(|_| ()),
        Err(Refusal::Output("mesh outputs above the host's 32 KiB"))
    );
    // Up to row 29 fits (32,000 bytes).
    compile(&ok(&mesh_rows([0, 1, 29]), Options::default()));
}

/// A pixel program reading channels x and y of input rows `rows` flat
/// (`v_interp_mov_f32`, one attribute each) and exporting them to MRT 0.
pub(super) fn reading_pixel_program(rows: &[u8]) -> NativeProgram {
    let mut a = Asm::new();
    for (k, _) in rows.iter().enumerate().take(2) {
        let k = u32::try_from(k).unwrap_or(0);
        for chan in 0..2 {
            let dst = 4 + 2 * k + chan;
            a.w(0x32 << 26 | dst << 18 | 2 << 16 | k << 10 | chan << 8 | 2);
        }
    }
    a.i(&asm::exp_mrt0(4)).end();
    let inputs = rows
        .iter()
        .enumerate()
        .map(|(attr, &row)| PsInput {
            usage: Usage::Generic,
            row,
            mask: 3,
            attr: u8::try_from(attr).unwrap_or(0),
            flat: true,
            fp16: false,
            pack2: false,
            row2: 0,
        })
        .collect();
    NativeProgram {
        stage: HwStage::Ps,
        wave: WaveSize::Wave64,
        code: a.words(),
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: Vec::new(),
        resources: Vec::new(),
        io: StageIo::Ps {
            inputs,
            input_addr: 2,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    }
}

/// Options with the parameters laid out as `link` says.
fn linked(link: Link) -> Options {
    Options {
        link,
        ..Options::default()
    }
}

#[test]
fn packed_mesh_outputs_are_the_components_the_pixel_program_reads() {
    // A pixel program reading rows 0 and 31 (x and y of each), and the mesh
    // program of rows 0, 1 and 31 that is refused by rows.
    let pixel = reading_pixel_program(&[0, 31]);
    let target = [signature("SV_Target", 0, 64, 3)];
    let sigs = Signatures {
        outputs: &target,
        ..Signatures::default()
    };
    let ps = translate(&pixel, sigs, &linked(Link::Packed)).expect("the pixel program");
    let reads = ps.interface.packed.expect("a packed layout");
    let listed: Vec<_> = reads.iter().collect();
    assert_eq!(listed, [(0, 0), (0, 1), (31, 0), (31, 1)]);
    let ms = ok(&mesh_rows([0, 1, 31]), linked(Link::Reads(reads)));
    assert_eq!(ms.interface.packed, Some(reads));
    assert!(
        !ms.source.contains("vi_verts[vi_gi].a1") && !ms.source.contains("ATTR4;"),
        "row 1 nothing reads: {}",
        ms.source
    );
    let (Some(ms_dxil), Some(ps_dxil)) = (compile(&ms), compile(&ps)) else {
        return;
    };
    let attributes =
        |dxil: &[u8], part: [u8; 4]| -> Vec<(u32, u32, u8)> { signature_components(dxil, part) };
    let written = attributes(&ms_dxil, *b"OSG1");
    assert_eq!(
        written,
        attributes(&ps_dxil, *b"ISG1"),
        "the same registers"
    );
    assert_eq!(
        written,
        [(0, 1, 1), (1, 1, 2), (124, 1, 4), (125, 1, 8)],
        "four components of one register"
    );
    // By rows neither declares a packed layout.
    assert_eq!(
        ok(&mesh_rows([0, 1, 2]), Options::default())
            .interface
            .packed,
        None
    );
}

#[test]
fn a_packed_component_the_mesh_program_never_exports_is_0() {
    let mut reads = Components::default();
    assert!(reads.add(5, 0b0100) && reads.add(1, 0b0001));
    let t = ok(&mesh_rows([0, 1, 2]), linked(Link::Reads(reads)));
    assert!(t.source.contains("vi_verts[k].l5_2 = 0u;"), "{}", t.source);
    assert!(!t.source.contains("vi_verts[k].l1_0"), "{}", t.source);
    compile(&t);
    // With no pixel program nothing is read, and only the position goes
    // out.
    let t = ok(
        &mesh_rows([0, 1, 31]),
        linked(Link::Reads(Components::default())),
    );
    assert!(!t.source.contains("ATTR"), "{}", t.source);
    compile(&t);
}

#[test]
fn packed_mesh_outputs_past_the_hosts_size_limit_are_refused() {
    // 128 components of 64 vertices with the position: over 32 KiB; one
    // group of 32 vertices fewer fits.
    let mut reads = Components::default();
    for row in 0..32 {
        assert!(reads.add(row, 0xF));
    }
    let mut p = mesh_rows([0, 1, 31]);
    let options = linked(Link::Reads(reads));
    let r = translate(&p, Signatures::default(), &options);
    assert_eq!(r.map(|_| ()), Err(super::MESH_OUTPUTS_OVER));
    if let StageIo::Ms(m) = &mut p.io {
        m.max_vertices = 32;
    }
    assert!(translate(&p, Signatures::default(), &options).is_ok());
}

/// The (semantic index, register, component mask) of each `ATTR` element
/// of signature part `part` of a DXIL container.
fn signature_components(dxil: &[u8], part: [u8; 4]) -> Vec<(u32, u32, u8)> {
    let u32_at = |b: &[u8], at: usize| -> u32 {
        b.get(at..at + 4)
            .map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
    };
    for k in 0..u32_at(dxil, 28) as usize {
        let at = u32_at(dxil, 32 + 4 * k) as usize;
        if dxil.get(at..at + 4) != Some(&part[..]) {
            continue;
        }
        let data = &dxil[at + 8..];
        let first = u32_at(data, 4) as usize;
        return (0..u32_at(data, 0) as usize)
            .map(|e| first + 32 * e)
            .filter(|&el| data[u32_at(data, el + 4) as usize..].starts_with(b"ATTR\0"))
            .map(|el| (u32_at(data, el + 8), u32_at(data, el + 20), data[el + 24]))
            .collect();
    }
    Vec::new()
}

#[test]
fn mesh_clip_and_cull_distances_follow_the_clip_control_register() {
    // Distances 0-2 clip, 3 culls: pos1 is the first distance vector.
    let mut body = Vec::new();
    body.extend(exp(12, 0xF, 1));
    body.extend(exp(13, 0xF, 1));
    body.extend(exp(20, 1, 1));
    let p = mesh(&body, 0x0040_0807);
    let t = ok(&p, Options::default());
    assert!(
        t.source.contains("float3 clip0 : SV_ClipDistance0;"),
        "{}",
        t.source
    );
    assert!(
        t.source.contains("float4 cull0 : SV_CullDistance0;"),
        "{}",
        t.source
    );
    assert!(t.source.contains("vi_verts[vi_gi].cull0.x = 0.0f;"));
    compile(&t);
    // The misc vector (pos1 here) may carry only the point size.
    let mut body = Vec::new();
    body.extend(exp(12, 0xF, 1));
    body.extend(exp(13, 0x4, 1));
    let r = translate(
        &mesh(&body, 1 << 21),
        Signatures::default(),
        &Options::default(),
    );
    assert_eq!(
        r.map(|_| ()),
        Err(Refusal::Output("an edge flag, layer or viewport export"))
    );
}

/// Translates the pixel program `code` (barycentrics in v0-v1, a view
/// table at user data 0, a float render target 0).
fn table_pixel(code: Vec<u32>) -> Translation {
    table_pixel_result(code).expect("translates")
}

/// A pixel program of `code` with a descriptor table at user data 0,
/// exporting MRT0.
pub(super) fn table_pixel_result(code: Vec<u32>) -> Result<Translation, Refusal> {
    let p = NativeProgram {
        stage: HwStage::Ps,
        wave: WaveSize::Wave32,
        code,
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: vec![RootParam {
            kind: RootKind::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        resources: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 2,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    };
    let outputs = [signature("SV_Target", 0, 64, 3)];
    let sigs = Signatures {
        outputs: &outputs,
        ..Signatures::default()
    };
    translate(&p, sigs, &Options::default())
}

#[test]
fn a_gather_writes_four_texels_whatever_channel_it_picks() {
    // image_gather4_lz v[4:7], v[0:1], s[8:15], s[16:19] dmask:0x2 (green)
    // with a fixed sampler; exp mrt0 v4-v7.
    let mut gather = asm::mimg(0x47, 4, 0, 8, 16);
    gather[0] = gather[0] & !(0xF << 8) | 0x2 << 8;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20));
    for s in 16..20 {
        a.w(asm::sop1(op::S_MOV_B32, s, int(0)));
    }
    a.i(&gather).i(&asm::exp_mrt0(4)).end();
    let t = table_pixel(a.words());
    assert!(t.source.contains("GatherGreen"), "{}", t.source);
    compile(&t);
}

#[test]
fn a_descriptor_in_the_upper_dwords_of_a_load_is_addressed_from_its_first() {
    // s_load_dwordx16 s[8:23] from the table at 0x20, then image_sample
    // v[4:7], v0, s[16:23] (the load's dwords 8-15), s[24:27] with a
    // fixed sampler: the image's address is the load's plus 32 bytes.
    const S_LOAD_DWORDX16: u32 = 0x04;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(S_LOAD_DWORDX16, 8, 0, 0x20));
    for s in 24..28 {
        a.w(asm::sop1(op::S_MOV_B32, s, int(0)));
    }
    a.i(&asm::mimg(op::IMAGE_SAMPLE, 4, 0, 16, 24))
        .i(&asm::exp_mrt0(4))
        .end();
    let t = table_pixel(a.words());
    assert!(t.source.contains(" + 32u) >> 5)"), "{}", t.source);
    compile(&t);
}

#[test]
fn a_sampler_whose_first_dword_a_path_chooses_is_one_of_two_fixed_samplers() {
    // s16 is 1 or 2 by a uniform branch, s[17:19] are 0: image_sample
    // v[4:7], v0, s[8:15], s[16:19] samples with one of two fixed
    // samplers, the one whose first dword s16 holds.
    const S_BITCMP1_B32: u32 = 0x0d;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20));
    for s in 17..20 {
        a.w(asm::sop1(op::S_MOV_B32, s, int(0)));
    }
    a.w(asm::sopc(S_BITCMP1_B32, 0, int(4)))
        .branch(op::S_CBRANCH_SCC0, "other")
        .w(asm::sop1(op::S_MOV_B32, 16, int(1)))
        .branch(op::S_BRANCH, "join")
        .label("other")
        .w(asm::sop1(op::S_MOV_B32, 16, int(2)))
        .label("join")
        .i(&asm::mimg(op::IMAGE_SAMPLE, 4, 0, 8, 16))
        .i(&asm::exp_mrt0(4))
        .end();
    let t = table_pixel(a.words());
    assert!(t.source.contains("== 0x00000001u ? vi_hc("), "{}", t.source);
    let fixed: Vec<_> = t
        .interface
        .host_constants
        .iter()
        .filter(|c| matches!(c.1, HostConstant::ImmediateSampler(_)))
        .collect();
    assert_eq!(fixed.len(), 2, "{:?}", t.interface.host_constants);
    compile(&t);
}

#[test]
fn sixteen_bit_addresses_unpack_and_residency_reads_as_resident() {
    // image_sample v[4:8], v0, s[8:15], s[16:19] a16 tfe: (u, v) as two
    // halves of v0, the residency code in v8; exp mrt0 v5-v8.
    let mut sample = asm::mimg(op::IMAGE_SAMPLE, 4, 0, 8, 16);
    sample[0] |= 1 << 16;
    sample[1] |= 1 << 30;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20));
    for s in 16..20 {
        a.w(asm::sop1(op::S_MOV_B32, s, int(0)));
    }
    a.i(&sample).i(&asm::exp_mrt0(5)).end();
    let t = table_pixel(a.words());
    assert!(t.source.contains("f16tof32(x"), "{}", t.source);
    compile(&t);
    // image_load v[4:7], v0, s[8:15] a16: integer halves, sign extended.
    let mut load = asm::mimg(0x00, 4, 0, 8, 16);
    load[1] |= 1 << 30;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20))
        .i(&load)
        .i(&asm::exp_mrt0(4))
        .end();
    let t = table_pixel(a.words());
    assert!(t.source.contains(" << 16) >> 16)"), "{}", t.source);
    compile(&t);
}

#[test]
fn a_typed_store_of_fewer_channels_keeps_the_elements_others() {
    // buffer_store_format_x / xy / xyz v[4:6], v0, s[8:11] offen: the
    // channels past the op's are the element's own, loaded first.
    for (opcode, kept) in [(0x04u32, 3usize), (0x05, 2), (0x06, 1)] {
        let mut a = Asm::new();
        a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
            .i(&asm::smem(op::S_LOAD_DWORDX4, 8, 0, 0x20));
        for k in 4..7 {
            a.w(asm::vop1(op::V_MOV_B32, k, int(1)));
        }
        a.i(&asm::mubuf(opcode, 4, 0, 8, NULL)).end();
        let t = table_pixel(a.words());
        assert!(t.source.contains("= vi_typed_load("), "{}", t.source);
        let store = t
            .source
            .lines()
            .find(|l| l.contains("vi_typed_store(") && !l.contains("void"))
            .unwrap_or_default();
        assert_eq!(
            store.matches(".w").count() + store.matches(".z").count() + store.matches(".y").count(),
            kept,
            "{store}"
        );
        compile(&t);
    }
}

#[test]
fn a_typed_store_writes_through_a_writable_typed_view() {
    // buffer_load_format_x v4, v0, s[8:11] offen; v_mov_b32 v5-v7, 1-3;
    // buffer_store_format_xyzw v[4:7], v0, s[8:11] offen: one typed view,
    // read and written, so read as an unordered access view too.
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 8, 0, 0x20))
        .i(&asm::mubuf(0x00, 4, 0, 8, NULL));
    for k in 5..8 {
        a.w(asm::vop1(
            op::V_MOV_B32,
            k,
            int(i32::try_from(k).unwrap_or(0)),
        ));
    }
    a.i(&asm::mubuf(0x07, 4, 0, 8, NULL)).end();
    let t = table_pixel(a.words());
    assert!(t.source.contains("vi_typed_store("), "{}", t.source);
    assert!(t.source.contains("RWBuffer<float4> b"));
    let typed: Vec<_> = t
        .interface
        .views
        .iter()
        .filter(|v| v.kind == ViewKind::Typed)
        .collect();
    assert!(
        !typed.is_empty() && typed.iter().all(|v| v.writes),
        "{typed:?}"
    );
    // The element is the record's byte address over the size of the
    // descriptor's format, read from its dword 3 at the heap's address.
    assert_eq!(t.source.matches("vi_typed_element(").count(), 3);
    let heap = |high| HostConstant::HeapAddress {
        samplers: false,
        high,
    };
    let constants: Vec<HostConstant> = t.interface.host_constants.iter().map(|c| c.1).collect();
    assert!(constants.contains(&heap(false)) && constants.contains(&heap(true)));
    assert!(t.interface.page_table && t.interface.view_strides);
    compile(&t);
}

#[test]
fn a_typed_store_in_a_format_of_its_own_through_a_table_view_is_refused() {
    // tbuffer_store_format_xyzw v[4:7], v0, s[8:11] offen, format 77: the
    // host's view is of the descriptor's format.
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 8, 0, 0x20));
    for k in 4..8 {
        a.w(asm::vop1(op::V_MOV_B32, k, int(1)));
    }
    let store = asm::mubuf(0x07, 4, 0, 8, NULL);
    a.i(&[0x3A << 26 | 77 << 19 | 7 << 16 | 1 << 12, store[1]])
        .end();
    assert_eq!(
        table_pixel_result(a.words()).map(|_| ()),
        Err(Refusal::Form {
            op: "tbuffer_store_format_xyzw",
            what: "a typed store in a format of its own",
        })
    );
}

#[test]
fn unordered_views_come_from_the_written_view_slot_table() {
    // image_load and image_store of the texture at table entry 1, and a
    // raw buffer_load_dword of entry 2: the texture is a shader resource
    // view for its load and an unordered access view for its store, the
    // raw buffer an unordered access view.
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 20, 0, 0x40))
        .i(&asm::mimg(0x00, 4, 0, 8, 0))
        .i(&asm::mimg(0x08, 4, 0, 8, 0))
        .i(&asm::mubuf(op::BUFFER_LOAD_DWORD, 4, 0, 20, NULL))
        .i(&asm::exp_mrt0(4))
        .end();
    let t = table_pixel(a.words());
    let i = &t.interface;
    assert!(i.view_slots && i.written_view_slots);
    let texture = |writes| {
        i.views
            .iter()
            .any(|v| v.index == Some(1) && v.writes == writes && v.unordered() == writes)
    };
    assert!(texture(false) && texture(true), "{:?}", i.views);
    assert!(
        i.views
            .iter()
            .any(|v| v.index == Some(2) && v.kind == ViewKind::Raw && v.unordered()),
        "{:?}",
        i.views
    );
    assert!(t.source.contains("vi_view_slot((") && t.source.contains("vi_written_slot(("));
    assert!(t.source.contains("register(t5, space1)"));
    compile(&t);
}

#[test]
fn fixed_samplers_give_their_host_constants_up_to_a_heap_address() {
    // Four fixed samplers take host constants 4-7; a typed load after them
    // needs the heap address in two: the samplers go to the table instead.
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 20, 0, 0x40));
    for k in 0..4 {
        a.w(asm::sop1(op::S_MOV_B32, 16, int(k + 1)))
            .w(asm::sop1(op::S_MOV_B32, 17, int(0)))
            .w(asm::sop1(op::S_MOV_B32, 18, int(0)))
            .w(asm::sop1(op::S_MOV_B32, 19, int(0)))
            .i(&asm::mimg(op::IMAGE_SAMPLE, 4, 0, 8, 16));
    }
    a.i(&asm::mubuf(0x00, 5, 0, 20, NULL))
        .i(&asm::exp_mrt0(4))
        .end();
    let t = table_pixel(a.words());
    let constants: Vec<HostConstant> = t.interface.host_constants.iter().map(|c| c.1).collect();
    assert!(
        !constants
            .iter()
            .any(|c| matches!(c, HostConstant::ImmediateSampler(_))),
        "{constants:?}"
    );
    assert!(constants.contains(&HostConstant::HeapAddress {
        samplers: false,
        high: true
    }));
    assert_eq!(t.interface.fixed_samplers.len(), 4);
    compile(&t);
}

#[test]
fn fixed_samplers_past_the_host_constants_come_from_the_sampler_table() {
    // A texture from the table at user data 0, sampled at (v0, v1) with
    // six samplers the code fixes (s[16:19] = k, 0, 0, 0).
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX8, 8, 0, 0x20));
    for k in 0..6 {
        a.w(asm::sop1(op::S_MOV_B32, 16, int(k + 1)))
            .w(asm::sop1(op::S_MOV_B32, 17, int(0)))
            .w(asm::sop1(op::S_MOV_B32, 18, int(0)))
            .w(asm::sop1(op::S_MOV_B32, 19, int(0)))
            .i(&asm::mimg(op::IMAGE_SAMPLE, 4, 0, 8, 16));
    }
    a.i(&asm::exp_mrt0(4)).end();
    let t = table_pixel(a.words());
    let in_constants = t
        .interface
        .host_constants
        .iter()
        .filter(|(_, c)| matches!(c, HostConstant::ImmediateSampler(_)))
        .count();
    assert_eq!(in_constants, 4);
    assert_eq!(t.interface.fixed_samplers, vec![[5, 0, 0, 0], [6, 0, 0, 0]]);
    assert!(t.source.contains("vi_fixed_samplers[1]"), "{}", t.source);
    compile(&t);
}

/// `s_load_dword`.
pub(super) const S_LOAD_DWORD: u32 = 0x00;

/// Two early exits into one shared block, as uniform branches on k1 and
/// k2 (dwords at title bytes 1024 and 1028):
///
/// ```text
/// if (k1 == 0) { if (k2 == 0) goto shared; v5 = 1; }
/// else { if (k2 == 1) goto shared; v5 = 2; }
/// goto end;
/// shared: v5 = ballot(a < b);
/// end:
/// ```
///
/// (the ballot's low dword). With `tail`, the first arm runs
/// `v5 += 3` after its inner `if`, which the shared block also leads to.
pub(super) fn shared_tail_body(tail: bool) -> Vec<u32> {
    let mut a = Asm::new();
    a.i(&asm::smem(S_LOAD_DWORD, 8, 0, 1024))
        .i(&asm::smem(S_LOAD_DWORD, 9, 0, 1028))
        .w(asm::sopp(op::S_WAITCNT, 0))
        .w(asm::sopc(op::S_CMP_EQ_U32, 8, int(0)))
        .branch(op::S_CBRANCH_SCC0, "else")
        .w(asm::sopc(op::S_CMP_EQ_U32, 9, int(0)))
        .branch(op::S_CBRANCH_SCC1, "shared")
        .w(asm::vop1(op::V_MOV_B32, 5, int(1)));
    if tail {
        a.label("tail").w(asm::vop2(0x25, 5, int(3), 5));
    }
    a.branch(op::S_BRANCH, "end")
        .label("else")
        .w(asm::sopc(op::S_CMP_EQ_U32, 9, int(1)))
        .branch(op::S_CBRANCH_SCC1, "shared")
        .w(asm::vop1(op::V_MOV_B32, 5, int(2)))
        .branch(op::S_BRANCH, "end")
        .label("shared")
        .w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::vop1(op::V_MOV_B32, 5, VCC));
    if tail {
        a.branch(op::S_BRANCH, "tail");
    }
    a.label("end");
    a.words()
}

#[test]
fn a_wave_wide_block_two_exits_of_a_loop_reach_is_written_once_after_it() {
    // A uniform loop on s8 left for `shared` when s8 reaches k1 or k2, or
    // for `end` after ten turns: `shared` (a ballot) is written once, after
    // the loop, not under a flag inside it.
    let mut a = Asm::new();
    a.i(&asm::smem(S_LOAD_DWORD, 9, 0, 1024))
        .i(&asm::smem(S_LOAD_DWORD, 10, 0, 1028))
        .w(asm::sopp(op::S_WAITCNT, 0))
        .w(asm::sop1(op::S_MOV_B32, 8, int(0)))
        .label("loop")
        .w(asm::sop2(op::S_ADD_U32, 8, 8, int(1)))
        .w(asm::sopc(op::S_CMP_EQ_U32, 8, 9))
        .branch(op::S_CBRANCH_SCC1, "shared")
        .w(asm::sopc(op::S_CMP_EQ_U32, 8, 10))
        .branch(op::S_CBRANCH_SCC1, "shared")
        .w(asm::sopc(op::S_CMP_LG_U32, 8, int(10)))
        .branch(op::S_CBRANCH_SCC1, "loop")
        .branch(op::S_BRANCH, "end")
        .label("shared")
        .w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::vop1(op::V_MOV_B32, 5, VCC))
        .label("end");
    let p = compute(lanes_program(&a.words()), WaveSize::Wave32, 64, 0);
    let t = ok(&p, Options::default());
    let body = t.source.split("void main(").nth(1).unwrap_or("");
    assert_eq!(body.matches("WaveActiveBallot(").count(), 1, "{}", t.source);
    compile(&t);
}

#[test]
fn a_wave_wide_block_two_arms_reach_is_written_once_under_a_flag() {
    let body = shared_tail_body(false);
    for (wave, host_wave) in [
        (WaveSize::Wave32, HostWave::Lanes32),
        (WaveSize::Wave64, HostWave::Lanes32),
        (WaveSize::Wave64, HostWave::Lanes64),
    ] {
        let p = compute(lanes_program(&body), wave, 64, 0);
        let t = ok(
            &p,
            Options {
                host_wave,
                ..Options::default()
            },
        );
        let body = t.source.split("void main(").nth(1).unwrap_or("");
        let ballots = body.matches("vi_share(").count() + body.matches("WaveActiveBallot(").count();
        assert_eq!(ballots, 1, "{}", t.source);
        let flag = t
            .source
            .lines()
            .find_map(|l| l.trim().strip_prefix("bool j"))
            .and_then(|l| l.strip_suffix(" = false;"))
            .expect("a flag");
        assert_eq!(t.source.matches(&format!("j{flag} = true;")).count(), 2);
        assert!(t.source.contains(&format!("if (j{flag}) {{")));
        compile(&t);
    }
    // When one arm runs more code after it, between the block and the
    // arms' end, the flag cannot carry its lanes there.
    let p = compute(
        lanes_program(&shared_tail_body(true)),
        WaveSize::Wave32,
        64,
        0,
    );
    let r = translate(&p, Signatures::default(), &Options::default());
    assert_eq!(
        r.map(|_| ()),
        Err(Refusal::Flow(
            "a shared wave-wide block reached from a nested region"
        ))
    );
}

/// `s8 = 3; if (a < b) s8 = 7;` through EXEC, then `v5 = s8` in every
/// lane: the wave holds 7 wherever one of its lanes took the `if`.
pub(super) fn joined_scalar_body() -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 8, int(3)))
        .w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B32, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 8, int(7)))
        .label("end")
        .w(asm::sop2(op::S_OR_B32, EXEC, EXEC, 6))
        .w(asm::vop1(op::V_MOV_B32, 5, 8));
    a.words()
}

/// [`joined_scalar_body`] on a 64-lane wave.
pub(super) fn joined_scalar_body64() -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 8, int(3)))
        .w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B64, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 8, int(7)))
        .label("end")
        .w(asm::sop2(op::S_OR_B64, EXEC, EXEC, 6))
        .w(asm::vop1(op::V_MOV_B32, 5, 8));
    a.words()
}

#[test]
fn a_scalar_joined_from_divergent_paths_reads_the_waves_copy() {
    let body = joined_scalar_body();
    let p = compute(lanes_program(&body), WaveSize::Wave32, 64, 0);
    let t = ok(&p, Options::default());
    assert!(t.source.contains("WaveActiveMax(o"), "{}", t.source);
    compile(&t);
    // The copy needs the whole console wave: a split wave exchanges the
    // halves' latest edges and the values.
    let p = compute(
        lanes_program(&joined_scalar_body64()),
        WaveSize::Wave64,
        64,
        0,
    );
    let t = ok(&p, Options::default());
    assert!(t.source.contains("vi_share("), "{}", t.source);
    compile(&t);
    let whole = Options {
        host_wave: HostWave::Lanes64,
        ..Options::default()
    };
    compile(&ok(&p, whole));
}

#[test]
fn s_wqm_of_a_mask_where_lanes_of_the_wave_are_elsewhere_is_refused() {
    // Inside a lane branch, EXEC = s_wqm(vcc) turns on lanes of the quads
    // that are elsewhere on the host.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_GT_F32, v(2), 4))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B32, 6, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::sop1(op::S_MOV_B32, 7, EXEC))
        .w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(0x09, EXEC, VCC))
        .w(asm::vop1(op::V_MOV_B32, 5, int(1)))
        .w(asm::sop1(op::S_MOV_B32, EXEC, 7))
        .label("end")
        .w(asm::sop2(op::S_OR_B32, EXEC, EXEC, 6));
    let p = compute(lanes_program(&a.words()), WaveSize::Wave32, 64, 0);
    let r = translate(&p, Signatures::default(), &Options::default());
    assert_eq!(
        r.map(|_| ()),
        Err(Refusal::Form {
            op: "s_wqm_b32",
            what: "where lanes of the wave are elsewhere"
        })
    );
}

#[test]
fn an_unset_vgpr_that_lanes_only_keep_reads_as_zero() {
    // v_cmpx_eq_u32 0, v2; v_mov_b32 v9, v2; v_mov_b32 v5, v9: the lanes
    // outside EXEC keep v9's entry value, which nothing then reads.
    let p = compute(
        lanes_program(&[
            asm::vopc(op::V_CMPX_EQ_U32, int(0), 2),
            asm::vop1(op::V_MOV_B32, 9, v(2)),
            asm::vop1(op::V_MOV_B32, 5, v(9)),
        ]),
        WaveSize::Wave32,
        32,
        0,
    );
    let t = ok(&p, Options::default());
    compile(&t);
}

/// A wave32 pixel program that discards where `0.5 < v0` within a
/// branch some lanes take (`v0 > v1`), then exports MRT0; `tail` goes
/// at the end of the branch, before EXEC is set again at the join.
fn discard_in_a_branch(tail: &[u32]) -> NativeProgram {
    const V_CMPX_LT_F32: u32 = 0x11;
    const S_AND_B32: u32 = 0x0e;
    const S_ANDN2_B32: u32 = 0x14;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 18, EXEC))
        .w(asm::vopc(op::V_CMP_GT_F32, v(0), 1))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B32, 20, VCC))
        .branch(op::S_CBRANCH_EXECZ, "join")
        .w(asm::sop1(op::S_MOV_B32, 22, EXEC))
        .w(asm::vopc(V_CMPX_LT_F32, 240, 0))
        .w(asm::sop2(S_ANDN2_B32, 18, 18, EXEC))
        .branch(op::S_CBRANCH_SCC0, "kill")
        .w(asm::sop2(S_AND_B32, EXEC, 22, 18))
        .i(tail)
        .label("join")
        .w(asm::sop2(S_AND_B32, EXEC, 20, 18))
        .w(asm::vop1(op::V_MOV_B32, 2, 242))
        .w(asm::vop1(op::V_MOV_B32, 3, 242))
        .w(asm::vop1(op::V_MOV_B32, 4, 242))
        .w(asm::vop1(op::V_MOV_B32, 5, 242))
        .i(&asm::exp_mrt0(2))
        .end()
        .label("kill")
        .w(asm::sop1(op::S_MOV_B32, EXEC, 18))
        .end();
    NativeProgram {
        stage: HwStage::Ps,
        wave: WaveSize::Wave32,
        code: a.words(),
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: Vec::new(),
        resources: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 2,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    }
}

fn mrt0_pixel(p: &NativeProgram) -> Result<Translation, Refusal> {
    let outputs = [signature("SV_Target", 0, 64, 3)];
    let sigs = Signatures {
        outputs: &outputs,
        ..Signatures::default()
    };
    translate(p, sigs, &Options::default())
}

#[test]
fn a_discard_in_a_branch_some_lanes_skip_reads_no_wave_test() {
    // The SCC of the live mask's update only decides the discard's exit,
    // which no lane takes: no lane needs it as data.
    let t = mrt0_pixel(&discard_in_a_branch(&[])).expect("translates");
    assert!(t.source.contains("discard;"), "{}", t.source);
    let body = t.source.split("void main").nth(1).unwrap_or_default();
    assert!(!body.contains("WaveActiveAnyTrue"), "{}", t.source);
    compile(&t);
}

/// A wave32 pixel program whose s9, the group of a waterfall loop over
/// v0, is read after it; with `helpers`, whole quads run it (`s_wqm` of
/// the live mask).
fn waterfall_left_pixel(helpers: bool) -> NativeProgram {
    const S_WQM_B32: u32 = 0x09;
    const S_ANDN2_WREXEC_B32: u32 = 0x47;
    let mut p = discard_in_a_branch(&[]);
    let mut a = Asm::new();
    if helpers {
        a.w(asm::sop1(S_WQM_B32, EXEC, EXEC));
    }
    a.w(asm::sop1(op::S_MOV_B32, 18, EXEC))
        .w(asm::sop1(op::S_MOV_B32, 20, EXEC))
        .label("loop")
        .w(asm::vop1(op::V_READFIRSTLANE_B32, 9, v(0)))
        .w(asm::vopc(op::V_CMPX_EQ_U32, 9, 0))
        .w(asm::sop1(S_ANDN2_WREXEC_B32, 20, 20))
        .branch(op::S_CBRANCH_EXECNZ, "loop")
        .w(asm::sop1(op::S_MOV_B32, EXEC, 18));
    for k in 2..6 {
        a.w(asm::vop1(op::V_MOV_B32, k, 9));
    }
    a.i(&asm::exp_mrt0(2)).end();
    p.code = a.words();
    p
}

#[test]
fn a_loops_scalar_is_not_taken_from_the_wave_where_helper_lanes_run() {
    let t = mrt0_pixel(&waterfall_left_pixel(false)).expect("translates");
    assert!(t.source.contains("WaveMatch("), "{}", t.source);
    compile(&t);
    // The last group's lane may be a helper, which the host's wave ops do
    // not see.
    assert_eq!(
        mrt0_pixel(&waterfall_left_pixel(true)).map(|_| ()),
        Err(Refusal::Flow(
            "a loop's scalar taken from a lane that may be a helper"
        ))
    );
}

#[test]
fn a_mask_copied_only_into_an_exec_nothing_reads_needs_no_ballot() {
    // s_wqm_b32 s4, s18; s_and_b32 exec, s22, s4: an EXEC the join sets
    // again before any vector op runs, so the mask is never read.
    let tail = [asm::sop1(0x09, 4, 18), asm::sop2(0x0e, EXEC, 22, 4)];
    let t = mrt0_pixel(&discard_in_a_branch(&tail)).expect("translates");
    let body = t.source.split("void main").nth(1).unwrap_or_default();
    assert!(!body.contains("WaveActiveBallot"), "{}", t.source);
    compile(&t);
}
