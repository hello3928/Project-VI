//! What the host's wave operations see of a pixel wave's helper lanes:
//! nothing in shader model 6.6, all of them in a 6.7 program with
//! `[WaveOpsIncludeHelperLanes]`. The programs here are the control the
//! translator's use of the attribute rests on.

use super::gpu_host::{TITLE_BYTES, host};
use crate::dxc::{Dxc, Job};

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
        arguments: super::Translation::compile_arguments(),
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
        h.draw(&vs, &ps, &mut memory, 3).expect("the draw runs");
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
