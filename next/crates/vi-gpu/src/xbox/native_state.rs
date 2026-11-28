//! The fixed-function state of a raw graphics pipeline
//! (`crate::xbox::native_pipeline`): its registers and layout blob
//! (`vi_shader::container::raw::state`) as PC's descriptions, so the
//! host pipeline is made as for any other ([`GraphicsState`]).
//!
//! **The console's contract.** The registers are the hardware's own:
//! `CB_BLEND<n>_CONTROL` (factors in bits 0-4 and 8-12, the combine in 5-7,
//! the same for alpha from bit 16, separate alpha 29, enable 30),
//! `CB_TARGET_MASK` (4 bits a target), `DB_DEPTH_CONTROL` (stencil 0,
//! depth 1, depth write 2, depth function 4-6, back-face stencil 7, stencil
//! functions 8-10 and 20-22), `DB_STENCIL_CONTROL` (fail, pass and depth
//! fail operations, 4 bits each, front then back), `DB_STENCILREFMASK`
//! (read mask 8-15, write mask 16-23), `PA_SU_SC_MODE_CNTL` (cull front 0,
//! cull back 1, clockwise front 2, two-sided polygon mode 3, front mode
//! 5-7, offset enable 11), `PA_CL_CLIP_CNTL` (near and far depth clip off,
//! bits 26 and 27) and the polygon offset's clamp, slope scale (in
//! sixteenths) and offset. The layout blob holds what PC's description
//! does: formats, sample mask and description, topology type.
//!
//! **What we do.** Each field becomes D3D12's, except: culling both faces
//! (which D3D12 cannot say) culls none, the blend factors the hardware
//! has and D3D12 lacks (both-source-alpha) become one and zero, and alpha
//! factors naming a colour name its alpha (D3D12 refuses colour factors
//! for alpha). The input layout is not kept: a raw vertex program fetches
//! its vertices itself.
//!
//! **Unknown.** Alpha to coverage and the logic operation are not read (both
//! off).

use vi_shader::container::ContainerError;
use vi_shader::container::raw::{Layout, Registers};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BLEND, D3D12_BLEND_OP, D3D12_COMPARISON_FUNC, D3D12_CULL_MODE_BACK,
    D3D12_CULL_MODE_FRONT, D3D12_CULL_MODE_NONE, D3D12_DEPTH_WRITE_MASK, D3D12_FILL_MODE_SOLID,
    D3D12_FILL_MODE_WIREFRAME, D3D12_STENCIL_OP,
};

use crate::xbox::pipeline_state::GraphicsState;

/// The graphics state of `registers` and `layout`.
///
/// # Errors
/// [`ContainerError`] when a register is past the state blob's end.
pub(crate) fn graphics_state(
    registers: &Registers<'_>,
    layout: &Layout,
) -> Result<GraphicsState, ContainerError> {
    let mut state = GraphicsState::default();
    blend(&mut state, registers)?;
    rasterizer(&mut state, registers)?;
    depth_stencil(&mut state, registers)?;
    state.sample_mask = layout.sample_mask;
    state.topology = i32::from(layout.topology_type);
    state.targets = layout.targets.map(u32::from);
    state.target_count = u32::from(layout.target_count);
    state.depth_format = u32::from(layout.depth_format);
    state.samples = [layout.samples[0].max(1), layout.samples[1]];
    Ok(state)
}

/// D3D12's factor for the hardware's blend factor `factor`; `alpha` when
/// it is for the alpha channel.
fn factor(factor: u32, alpha: bool) -> D3D12_BLEND {
    let colour_to_alpha = |d3d: i32| match (alpha, d3d) {
        (true, 3) => 5,
        (true, 4) => 6,
        (true, 9) => 7,
        (true, 10) => 8,
        (true, 14) => 20,
        (true, 15) => 21,
        (true, 16) => 18,
        (true, 17) => 19,
        (_, d) => d,
    };
    let d3d = match factor {
        0..=10 | 15..=18 => i32::try_from(factor).unwrap_or(0) + 1,
        11 => 2,
        13 => 14,
        14 => 15,
        19 => 20,
        20 => 21,
        _ => 1,
    };
    D3D12_BLEND(colour_to_alpha(d3d))
}

/// D3D12's operation for the hardware's combine function `function`.
fn combine(function: u32) -> D3D12_BLEND_OP {
    D3D12_BLEND_OP(match function {
        1 => 2,
        2 => 4,
        3 => 5,
        4 => 3,
        _ => 1,
    })
}

fn blend(state: &mut GraphicsState, registers: &Registers<'_>) -> Result<(), ContainerError> {
    let mask = registers.target_mask()?;
    state.blend.IndependentBlendEnable = true.into();
    for (k, target) in state.blend.RenderTarget.iter_mut().enumerate() {
        let control = registers.blend_control(k)?;
        let field = |at: u32, bits: u32| control >> at & ((1 << bits) - 1);
        let separate = field(29, 1) != 0;
        let (alpha_src, alpha_op, alpha_dst) = if separate {
            (field(16, 5), field(21, 3), field(24, 5))
        } else {
            (field(0, 5), field(5, 3), field(8, 5))
        };
        target.BlendEnable = (field(30, 1) != 0).into();
        target.SrcBlend = factor(field(0, 5), false);
        target.BlendOp = combine(field(5, 3));
        target.DestBlend = factor(field(8, 5), false);
        target.SrcBlendAlpha = factor(alpha_src, true);
        target.BlendOpAlpha = combine(alpha_op);
        target.DestBlendAlpha = factor(alpha_dst, true);
        target.RenderTargetWriteMask = u8::try_from(mask >> (4 * k) & 0xF).unwrap_or(0xF);
    }
    Ok(())
}

fn rasterizer(state: &mut GraphicsState, registers: &Registers<'_>) -> Result<(), ContainerError> {
    let mode = registers.sc_mode_cntl()?;
    let clip = registers.clip_cntl()?;
    let [clamp, scale, offset] = registers.poly_offset()?;
    let r = &mut state.rasterizer;
    r.CullMode = match mode & 3 {
        1 => D3D12_CULL_MODE_FRONT,
        2 => D3D12_CULL_MODE_BACK,
        _ => D3D12_CULL_MODE_NONE,
    };
    // FACE set: clockwise triangles are the front ones, D3D12's default.
    r.FrontCounterClockwise = (mode >> 2 & 1 == 0).into();
    r.FillMode = if mode >> 3 & 1 != 0 && mode >> 5 & 7 == 1 {
        D3D12_FILL_MODE_WIREFRAME
    } else {
        D3D12_FILL_MODE_SOLID
    };
    r.DepthClipEnable = (clip >> 26 & 3 != 3).into();
    if mode >> 11 & 1 != 0 && offset.is_finite() && scale.is_finite() && clamp.is_finite() {
        // The offset is in the depth format's units already; D3D12 takes
        // whole ones.
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a depth bias far past i32 is clamped by the cast"
        )]
        let bias = offset.round() as i32;
        r.DepthBias = bias;
        r.SlopeScaledDepthBias = scale / 16.0;
        r.DepthBiasClamp = clamp;
    }
    Ok(())
}

/// D3D12's comparison for the hardware's function `function` (never,
/// less, equal, less or equal, greater, not equal, greater or equal,
/// always).
fn comparison(function: u32) -> D3D12_COMPARISON_FUNC {
    D3D12_COMPARISON_FUNC(i32::try_from(function & 7).unwrap_or(7) + 1)
}

/// D3D12's operation for the hardware's stencil operation `op`; the
/// ones D3D12 lacks keep.
fn stencil_op(op: u32) -> D3D12_STENCIL_OP {
    D3D12_STENCIL_OP(match op {
        1 => 2,
        3 | 4 => 3,
        5 => 4,
        6 => 5,
        7 => 6,
        8 => 7,
        9 => 8,
        _ => 1,
    })
}

fn depth_stencil(
    state: &mut GraphicsState,
    registers: &Registers<'_>,
) -> Result<(), ContainerError> {
    let control = registers.depth_control()?;
    let ops = registers.stencil_control()?;
    let [front_mask, _] = registers.stencil_ref_mask()?;
    let d = &mut state.depth;
    d.StencilEnable = (control & 1 != 0).into();
    d.DepthEnable = (control >> 1 & 1 != 0).into();
    d.DepthWriteMask = D3D12_DEPTH_WRITE_MASK(i32::from(control >> 2 & 1 != 0));
    d.DepthFunc = comparison(control >> 4);
    d.StencilReadMask = u8::try_from(front_mask >> 8 & 0xFF).unwrap_or(0xFF);
    d.StencilWriteMask = u8::try_from(front_mask >> 16 & 0xFF).unwrap_or(0xFF);
    let face = |shift: u32, function: u32| {
        windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: stencil_op(ops >> shift & 0xF),
            StencilPassOp: stencil_op(ops >> (shift + 4) & 0xF),
            StencilDepthFailOp: stencil_op(ops >> (shift + 8) & 0xF),
            StencilFunc: comparison(function),
        }
    };
    d.FrontFace = face(0, control >> 8);
    d.BackFace = if control >> 7 & 1 != 0 {
        face(12, control >> 20)
    } else {
        d.FrontFace
    };
    Ok(())
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_ONE, D3D12_BLEND_OP_ADD, D3D12_BLEND_SRC_ALPHA,
        D3D12_COMPARISON_FUNC_GREATER_EQUAL, D3D12_STENCIL_OP_REPLACE,
    };

    use super::*;

    /// A vertex-layout state blob with `fields` (byte offset, value) set.
    fn state(fields: &[(usize, u32)]) -> Vec<u8> {
        let mut words = vec![0u32; 0x17c / 4];
        words[1] = 4;
        for &(at, value) in fields {
            words[at / 4] = value;
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn layout() -> Layout {
        Layout {
            targets: [28, 0, 0, 0, 0, 0, 0, 0],
            target_count: 1,
            depth_format: 20,
            sample_mask: u32::MAX,
            samples: [1, 0],
            topology_type: 3,
            elements: Vec::new(),
        }
    }

    #[test]
    fn blending_depth_and_culling_become_d3d12s() {
        // Target 0: source alpha, one minus source alpha, add; alpha one,
        // one minus source alpha; writes RGB. Depth test greater or equal,
        // written; stencil replaces on pass. Back faces culled,
        // clockwise front, depth clip off.
        let blob = state(&[
            (0x0d0, 0xE501_0504),
            (0x0cc, 0x7),
            (0x0b8, 0x0000_0067),
            (0x0bc, 0x30),
            (0x0c0, 0x00FF_FF00),
            (0x0a0, 0x6),
            (0x09c, 0x0C00_0000),
        ]);
        let registers = Registers::parse(&blob).unwrap();
        let s = graphics_state(&registers, &layout()).unwrap();
        let t = s.blend.RenderTarget[0];
        assert!(t.BlendEnable.as_bool());
        assert_eq!(
            (t.SrcBlend, t.DestBlend, t.BlendOp),
            (
                D3D12_BLEND_SRC_ALPHA,
                D3D12_BLEND_INV_SRC_ALPHA,
                D3D12_BLEND_OP_ADD
            )
        );
        assert_eq!(
            (t.SrcBlendAlpha, t.DestBlendAlpha),
            (D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA)
        );
        assert_eq!(t.RenderTargetWriteMask, 7);
        assert!(!s.blend.RenderTarget[1].BlendEnable.as_bool());
        assert!(s.depth.DepthEnable.as_bool() && s.depth.StencilEnable.as_bool());
        assert_eq!(s.depth.DepthFunc, D3D12_COMPARISON_FUNC_GREATER_EQUAL);
        assert_eq!(s.depth.FrontFace.StencilPassOp, D3D12_STENCIL_OP_REPLACE);
        assert_eq!(
            (s.depth.StencilReadMask, s.depth.StencilWriteMask),
            (0xFF, 0xFF)
        );
        assert_eq!(s.rasterizer.CullMode, D3D12_CULL_MODE_BACK);
        assert!(!s.rasterizer.FrontCounterClockwise.as_bool());
        assert!(!s.rasterizer.DepthClipEnable.as_bool());
        assert_eq!(
            (s.targets[0], s.target_count, s.depth_format, s.topology),
            (28, 1, 20, 3)
        );
    }

    #[test]
    fn alpha_factors_never_name_a_colour() {
        // Blending enabled, not separate: one minus source colour for both.
        assert_eq!(factor(3, false).0, 4);
        assert_eq!(factor(3, true).0, 6);
        assert_eq!(
            factor(13, true).0,
            20,
            "the constant colour becomes its alpha"
        );
        assert_eq!(factor(31, false).0, 1, "an unknown factor is zero");
    }
}
