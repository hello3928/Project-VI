//! What the host's wave operations see of a pixel wave's helper lanes:
//! nothing in shader model 6.6, all of them in a 6.7 program with
//! `[WaveOpsIncludeHelperLanes]`. The programs here are the control the
//! translator's use of the attribute rests on.

use super::gpu_host::{TITLE_BASE, TITLE_BYTES, host};
use super::tests::{global_store, vop1_dpp};
use super::{Options, Signatures, Translation, translate};
use crate::asm::{self, Asm, EXEC, VCC, int, op, v};
use crate::container::{HwStage, NativeProgram, RootKind, RootParam, StageIo};
use crate::dxc::{Dxc, Job};
use crate::isa::WaveSize;

/// A triangle over the centre of pixel (2, 2) of an 8x8 viewport and no
/// other pixel's, so its quad has three helper lanes.
const ONE_PIXEL: &str = r"
float4 main(uint id : SV_VertexID) : SV_Position {
  float2 p[3] = { float2(2.2, 2.2), float2(2.9, 2.3), float2(2.4, 2.9) };
  return float4(p[id].x / 4.0 - 1.0, 1.0 - p[id].y / 4.0, 0.5, 1.0);
}
";

/// What the covered lane sees: dword 0, the lanes of `true`; 1, the helper
/// lanes; 2, a helper lane's value read by it (`0` where no wave op sees
/// one); 3, the largest value over the wave; 4, 1 (the program ran).
fn pixel(attribute: &str) -> String {
    format!(
        r"
{attribute}
void main(float4 pos : SV_Position) {{
  float slope = ddx_fine(pos.x * pos.y);
  uint value = IsHelperLane() ? 70u + (uint)pos.x % 2u : 3u;
  uint count = WaveActiveCountBits(true);
  uint4 helpers = WaveActiveBallot(IsHelperLane());
  uint of = 0u;
  if (helpers.x != 0u) of = WaveReadLaneAt(value, firstbitlow(helpers.x));
  uint largest = WaveActiveMax(value);
  RWByteAddressBuffer memory = ResourceDescriptorHeap[0];
  memory.Store4(0, uint4(count, countbits(helpers.x), of, largest));
  memory.Store(16, slope != 12345.0 ? 1u : 2u);
}}
"
    )
}

fn compile(dxc: &Dxc, source: &str, profile: &'static str) -> Result<Vec<u8>, String> {
    let job = Job {
        source,
        entry: "main",
        profile,
        arguments: Translation::compile_arguments(),
    };
    dxc.compile(&job).map(|c| c.dxil).map_err(|e| e.to_string())
}

#[test]
fn wave_ops_see_helper_lanes_only_where_a_6_7_program_asks() {
    let (Ok(dxc), Some(host)) = (Dxc::shared(), host()) else {
        eprintln!("no DXC or no GPU host; skipped");
        return;
    };
    let mut h = host
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let asked_for = windows::Win32::Graphics::Direct3D12::D3D_HIGHEST_SHADER_MODEL;
    let highest = h.shader_model(asked_for).expect("a shader model");
    if highest.0 < windows::Win32::Graphics::Direct3D12::D3D_SHADER_MODEL_6_7.0 {
        eprintln!("the device runs no shader model 6.7; skipped");
        return;
    }
    let vs = compile(dxc, ONE_PIXEL, "vs_6_6").expect("the triangle compiles");
    let mut run = |profile, attribute: &str| {
        let ps = compile(dxc, &pixel(attribute), profile).expect("the pixel program compiles");
        let mut memory = vec![0u32; TITLE_BYTES / 4];
        h.draw(&vs, &ps, (&[], &mut memory), 3)
            .expect("the draw runs");
        assert_eq!(memory[4], 1, "{profile} {attribute}: the covered lane ran");
        [memory[0], memory[1], memory[2], memory[3]]
    };
    // One covered lane, no helper: what the translator's programs see.
    let alone = [1, 0, 0, 3];
    assert_eq!(run("ps_6_6", ""), alone);
    assert_eq!(run("ps_6_7", ""), alone);
    // The quad's three helpers, one read from, and the largest value.
    assert_eq!(run("ps_6_7", "[WaveOpsIncludeHelperLanes]"), [4, 3, 71, 71]);
    // Below 6.7 the attribute compiles and does nothing.
    assert_eq!(run("ps_6_6", "[WaveOpsIncludeHelperLanes]"), alone);
}

/// A triangle over the centres of pixels (2, 2), (3, 2) and (2, 3) of an
/// 8x8 viewport and no other's: (3, 3) is its quad's helper lane.
const THREE_PIXELS: &str = r"
float4 main(uint id : SV_VertexID) : SV_Position {
  float2 p[3] = { float2(2.1, 2.1), float2(4.2, 2.1), float2(2.1, 4.2) };
  return float4(p[id].x / 4.0 - 1.0, 1.0 - p[id].y / 4.0, 0.5, 1.0);
}
";
/// A triangle over the whole viewport.
const EVERY_PIXEL: &str = r"
float4 main(uint id : SV_VertexID) : SV_Position {
  return float4(id == 1 ? 3.0 : -1.0, id == 2 ? -3.0 : 1.0, 0.5, 1.0);
}
";
/// What a quad read's destination holds before it.
const KEPT: i32 = 60;

/// A wave32 pixel program: in whole-quad code (`s_wqm` of the live mask)
/// `v4 = 8y + x + 1` of its pixel, `v5 = v4` of the lane `ctrl` picks from
/// its quad (60 where the read is out of range and not bound-controlled),
/// then in its own lanes a store of v5 at dword `8y + x` of the root
/// descriptor. `exact` reads before the quads are whole.
fn quad_read(ctrl: u32, bound_ctrl: bool, exact: bool) -> NativeProgram {
    const S_WQM_B32: u32 = 0x09;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 4, EXEC));
    if !exact {
        a.w(asm::sop1(S_WQM_B32, EXEC, EXEC));
    }
    pixel_program(a, &vop1_dpp(op::V_MOV_B32, 5, 4, ctrl, bound_ctrl))
}

/// A pixel program that starts with `a`, then computes `v4` of its pixel
/// and runs `body`, which leaves what it stores in v5.
fn pixel_program(mut a: Asm, body: &[u32]) -> NativeProgram {
    const V_CVT_U32_F32: u32 = 0x07;
    const V_LSHLREV_B32: u32 = 0x1a;
    const V_ADD_NC_U32: u32 = 0x25;
    a.w(asm::vop1(V_CVT_U32_F32, 6, v(2)))
        .w(asm::vop1(V_CVT_U32_F32, 7, v(3)))
        .w(asm::vop2(V_LSHLREV_B32, 7, int(3), 7))
        .w(asm::vop2(V_ADD_NC_U32, 6, v(6), 7))
        .w(asm::vop2(V_ADD_NC_U32, 4, int(1), 6))
        .w(asm::vop1(op::V_MOV_B32, 5, int(KEPT)))
        .i(body)
        .w(asm::sop1(op::S_MOV_B32, EXEC, 4))
        .w(asm::vop2(V_LSHLREV_B32, 6, int(2), 6))
        .i(&global_store(6, 5, 0, 0))
        .end();
    NativeProgram {
        stage: HwStage::Ps,
        wave: WaveSize::Wave32,
        code: a.words(),
        vgprs: 8,
        sgprs: Some(16),
        lds_bytes: None,
        user_data: vec![RootParam {
            kind: RootKind::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        resources: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            // The perspective barycentrics (v0, v1), x (v2) and y (v3).
            input_addr: 2 | 1 << 8 | 1 << 9,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    }
}

/// Draws `vs` with `program`: title memory after it, all ones before.
fn drawn(program: &NativeProgram, vs: &str) -> Option<(Vec<u32>, String)> {
    let (Ok(dxc), Some(host)) = (Dxc::shared(), host()) else {
        eprintln!("no DXC or no GPU host; skipped");
        return None;
    };
    let t = translate(program, Signatures::default(), &Options::default()).expect("translates");
    let ps = compile(dxc, &t.source, t.interface.profile);
    assert!(ps.is_ok(), "{ps:?}\n{}", t.source);
    let ps = ps.ok()?;
    let vs = compile(dxc, vs, "vs_6_6").expect("the triangle compiles");
    let mut memory = vec![u32::MAX; TITLE_BYTES / 4];
    let mut h = host
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    h.draw(&vs, &ps, (&[TITLE_BASE, 0], &mut memory), 3)
        .expect("the draw runs");
    Some((memory, t.source))
}

/// The pixels of 8x8 `covered` holds in, each with what `want` gives.
fn check_pixels(
    name: &str,
    program: &NativeProgram,
    vs: &str,
    covered: fn(u32, u32) -> bool,
    want: &dyn Fn(u32, u32) -> u32,
) {
    let Some((memory, source)) = drawn(program, vs) else {
        return;
    };
    for y in 0..8u32 {
        for x in 0..8u32 {
            let got = memory[(8 * y + x) as usize];
            let want = if covered(x, y) { want(x, y) } else { u32::MAX };
            assert_eq!(got, want, "{name}: pixel ({x}, {y})\n{source}");
        }
    }
}

/// The value of [`quad_read`]'s v4 at a pixel.
fn pixel_value(x: u32, y: u32) -> u32 {
    8 * y + x + 1
}

/// The pixel of `(x, y)`'s quad the lane `k` is of.
fn quad_pixel(x: u32, y: u32, k: u32) -> (u32, u32) {
    ((x & !1) + (k & 1), (y & !1) + (k >> 1))
}

/// What the console's lane at a pixel reads with control `ctrl` in
/// whole-quad code, where every lane of the quad runs.
fn quad_model(ctrl: u32) -> impl Fn(u32, u32) -> u32 {
    move |x, y| {
        let k = (x & 1) + 2 * (y & 1);
        let (px, py) = quad_pixel(x, y, ctrl >> (2 * k) & 3);
        pixel_value(px, py)
    }
}

/// Across x, across y, diagonal, each lane to the whole quad, and one of
/// no such shape: (1, 3, 0, 2).
const QUAD_CONTROLS: [u32; 8] = [0xB1, 0x4E, 0x1B, 0x00, 0x55, 0xAA, 0xFF, 0x8D];

#[test]
fn quad_reads_inside_a_triangle_match_the_console_on_the_gpu() {
    for ctrl in QUAD_CONTROLS {
        for bound in [false, true] {
            check_pixels(
                &format!("control {ctrl:#x}, bound {bound}, every pixel"),
                &quad_read(ctrl, bound, false),
                EVERY_PIXEL,
                |_, _| true,
                &quad_model(ctrl),
            );
        }
    }
}

#[test]
fn quad_reads_of_helper_lanes_match_the_console_on_the_gpu() {
    for ctrl in QUAD_CONTROLS {
        for bound in [false, true] {
            check_pixels(
                &format!("control {ctrl:#x}, bound {bound}, one pixel"),
                &quad_read(ctrl, bound, false),
                ONE_PIXEL,
                |x, y| (x, y) == (2, 2),
                &quad_model(ctrl),
            );
            check_pixels(
                &format!("control {ctrl:#x}, bound {bound}, three pixels"),
                &quad_read(ctrl, bound, false),
                THREE_PIXELS,
                |x, y| [(2, 2), (3, 2), (2, 3)].contains(&(x, y)),
                &quad_model(ctrl),
            );
        }
    }
}

#[test]
fn a_quad_read_outside_whole_quad_code_does_not_read_helper_lanes() {
    // Before the quads are whole the console's helper lanes are not in
    // EXEC: a read of one is out of range.
    for (bound, beside) in [(true, 0), (false, KEPT.unsigned_abs())] {
        let p = quad_read(0xB1, bound, true);
        check_pixels(
            &format!("exact, bound {bound}, one pixel"),
            &p,
            ONE_PIXEL,
            |x, y| (x, y) == (2, 2),
            &|_, _| beside,
        );
        check_pixels(
            &format!("exact, bound {bound}, every pixel"),
            &p,
            EVERY_PIXEL,
            |_, _| true,
            &quad_model(0xB1),
        );
    }
}

/// The HLSL of a whole-quad program that reads across x in `body`.
fn source_of(body: &[u32]) -> String {
    const S_WQM_B32: u32 = 0x09;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 4, EXEC))
        .w(asm::sop1(S_WQM_B32, EXEC, EXEC));
    translate(
        &pixel_program(a, body),
        Signatures::default(),
        &Options::default(),
    )
    .expect("translates")
    .source
}

#[test]
fn a_quad_read_is_a_lane_read_where_the_quad_may_not_run_it_whole() {
    let read = vop1_dpp(op::V_MOV_B32, 5, 4, 0xB1, true);
    assert!(source_of(&read).contains("QuadReadAcrossX("));
    // Under a lane branch some lanes of the quad are elsewhere.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B32, 8, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .i(&read)
        .label("end")
        .w(asm::sop2(op::S_OR_B32, EXEC, EXEC, 8));
    let inside = source_of(&a.words());
    assert!(!inside.contains("QuadRead"), "{inside}");
    // After it every lane is together again, EXEC restored from its copy.
    let mut a = Asm::new();
    a.w(asm::vopc(op::V_CMP_LT_F32, v(2), 3))
        .w(asm::sop1(op::S_AND_SAVEEXEC_B32, 8, VCC))
        .branch(op::S_CBRANCH_EXECZ, "end")
        .w(asm::vop1(op::V_MOV_B32, 6, v(6)))
        .label("end")
        .w(asm::sop2(op::S_OR_B32, EXEC, EXEC, 8))
        .i(&read);
    let after = source_of(&a.words());
    assert!(after.contains("QuadReadAcrossX("), "{after}");
    // A branch on a wave operation's result, not defined in a helper lane.
    let mut a = Asm::new();
    a.w(asm::vop1(op::V_READFIRSTLANE_B32, 9, v(4)))
        .w(asm::sopc(op::S_CMP_EQ_U32, 9, int(3)))
        .branch(op::S_CBRANCH_SCC1, "end")
        .i(&read)
        .label("end")
        .w(asm::vop1(op::V_MOV_B32, 6, v(6)));
    let decided = source_of(&a.words());
    assert!(!decided.contains("QuadRead"), "{decided}");
}
