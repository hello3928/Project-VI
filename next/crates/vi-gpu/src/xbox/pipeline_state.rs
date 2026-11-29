//! A graphics pipeline's fixed-function state, read from the title's
//! description when the pipeline is made, and the host pipeline made of it
//! and the translated programs.
//!
//! **The console's contract.** `CreateGraphicsPipelineState` takes PC's
//! `D3D12_GRAPHICS_PIPELINE_STATE_DESC`; `CreatePipelineState` a stream
//! whose subobjects carry the same structures in PC's layouts (blend 8,
//! sample mask 9, rasterizer 10, depth-stencil 11 and 21, input layout
//! 12, strip cut 13, topology type 14, render target formats 15, depth
//! format 16, sample description 17), as the old runtime read them
//! (`crates/pvi-gpu/src/pipeline/host.rs`). The console adds topology
//! types (19 rectangles, 32 quads) and formats (118 to 120, 16-bit depth
//! with 8-bit stencil in two planes).
//!
//! **What we do.** [`GraphicsState`] copies everything out of title memory
//! when the pipeline is made (input element names included), so the
//! builder thread reads nothing of the title's. A subobject left out keeps
//! D3D12's default. The host pipeline takes the state as it is, except:
//! rectangles and quads are drawn as triangles; the console's depth
//! formats become the 32-bit float depth formats with stencil; render
//! targets of formats the host holds wider are named in the wider format
//! (`crate::xbox::formats::target_format`), as their textures are made;
//! blending is turned off on integer render targets, which D3D12 refuses
//! to blend;
//! and the input layout keeps only the elements the vertex program
//! declares it reads (`Interface::vertex_inputs`), since a translated
//! program may fetch its vertices itself.
//!
//! Mesh pipelines take the same state through a pipeline state stream
//! (`crate::xbox::pipeline_mesh`).
//!
//! **Not done yet.** Stream output is ignored.

use std::ffi::CString;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BLEND_DESC, D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_STENCIL_DESC1,
    D3D12_DEPTH_STENCILOP_DESC, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    D3D12_INDEX_BUFFER_STRIP_CUT_VALUE, D3D12_INPUT_CLASSIFICATION, D3D12_INPUT_ELEMENT_DESC,
    D3D12_INPUT_LAYOUT_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE, D3D12_RASTERIZER_DESC,
    D3D12_RENDER_TARGET_BLEND_DESC, D3D12_SHADER_BYTECODE, ID3D12Device, ID3D12PipelineState,
    ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::PCSTR;

use crate::device::TextureFormats;
use crate::error::GpuError;
use crate::shader::{Stage, Translated};
use crate::xbox::formats;
use crate::xbox::pipeline_build::NotMade;
use crate::xbox::rectangles::{RECTANGLES, RectangleShaders, rows_of};

/// The most input elements kept.
pub(crate) const MAX_INPUT_ELEMENTS: usize = 32;

/// The longest semantic name read.
const MAX_SEMANTIC_BYTES: usize = 64;

/// One input element, its name copied out of title memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InputElement {
    name: CString,
    index: u32,
    format: u32,
    slot: u32,
    offset: u32,
    class: i32,
    step: u32,
}

/// A graphics pipeline's fixed-function state.
#[derive(Clone, Debug)]
pub(crate) struct GraphicsState {
    pub(crate) blend: D3D12_BLEND_DESC,
    pub(crate) sample_mask: u32,
    pub(crate) rasterizer: D3D12_RASTERIZER_DESC,
    pub(crate) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(crate) input: Vec<InputElement>,
    pub(crate) strip_cut: i32,
    pub(crate) topology: i32,
    pub(crate) targets: [u32; 8],
    pub(crate) target_count: u32,
    pub(crate) depth_format: u32,
    pub(crate) samples: [u32; 2],
}

impl Default for GraphicsState {
    /// D3D12's defaults for a subobject left out of a stream.
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: windows::Win32::Graphics::Direct3D12::D3D12_BLEND_ONE,
            DestBlend: windows::Win32::Graphics::Direct3D12::D3D12_BLEND_ZERO,
            BlendOp: windows::Win32::Graphics::Direct3D12::D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: windows::Win32::Graphics::Direct3D12::D3D12_BLEND_ONE,
            DestBlendAlpha: windows::Win32::Graphics::Direct3D12::D3D12_BLEND_ZERO,
            BlendOpAlpha: windows::Win32::Graphics::Direct3D12::D3D12_BLEND_OP_ADD,
            LogicOp: windows::Win32::Graphics::Direct3D12::D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: 0xf,
            ..Default::default()
        };
        let stencil = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: windows::Win32::Graphics::Direct3D12::D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: windows::Win32::Graphics::Direct3D12::D3D12_STENCIL_OP_KEEP,
            StencilPassOp: windows::Win32::Graphics::Direct3D12::D3D12_STENCIL_OP_KEEP,
            StencilFunc: windows::Win32::Graphics::Direct3D12::D3D12_COMPARISON_FUNC_ALWAYS,
        };
        Self {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: windows::Win32::Graphics::Direct3D12::D3D12_FILL_MODE_SOLID,
                CullMode: windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: windows::Win32::Graphics::Direct3D12::D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: stencil,
                BackFace: stencil,
                ..Default::default()
            },
            input: Vec::new(),
            strip_cut: 0,
            topology: 3,
            targets: [0; 8],
            target_count: 0,
            depth_format: 0,
            samples: [1, 0],
        }
    }
}

/// An input element as the title passes it (PC's layout).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RawElement {
    name: *const u8,
    index: u32,
    format: u32,
    slot: u32,
    offset: u32,
    class: i32,
    step: u32,
}

const _: () = assert!(size_of::<RawElement>() == size_of::<D3D12_INPUT_ELEMENT_DESC>());

/// An input layout as the title passes it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RawLayout {
    elements: *const RawElement,
    count: u32,
}

/// The title's elements at `layout`, copied, at most
/// [`MAX_INPUT_ELEMENTS`].
fn read_layout(layout: RawLayout) -> Vec<InputElement> {
    let Ok(count) = usize::try_from(layout.count) else {
        return Vec::new();
    };
    if layout.elements.is_null() || count == 0 {
        return Vec::new();
    }
    let count = count.min(MAX_INPUT_ELEMENTS);
    // SAFETY: the title passes `count` elements.
    let raw = unsafe { core::slice::from_raw_parts(layout.elements, count) };
    raw.iter()
        .map(|e| InputElement {
            name: semantic(e.name),
            index: e.index,
            format: formats::host_format(e.format),
            slot: e.slot,
            offset: e.offset,
            class: e.class,
            step: e.step,
        })
        .collect()
}

/// The semantic name at `name`, at most [`MAX_SEMANTIC_BYTES`].
fn semantic(name: *const u8) -> CString {
    if name.is_null() {
        return CString::default();
    }
    let mut bytes = Vec::with_capacity(MAX_SEMANTIC_BYTES);
    for at in 0..MAX_SEMANTIC_BYTES {
        // SAFETY: the title passes a nul-terminated name; reading stops at
        // its end or at the bound.
        let byte = unsafe { name.wrapping_add(at).read() };
        if byte == 0 {
            break;
        }
        bytes.push(byte);
    }
    CString::new(bytes).unwrap_or_default()
}

/// `T` at `at` in `bytes`, if it fits.
fn read<T: Copy>(bytes: &[u8], at: usize) -> Option<T> {
    let end = at.checked_add(size_of::<T>())?;
    let field = bytes.get(at..end)?;
    // SAFETY: `field` holds `size_of::<T>()` bytes; every `T` read here is
    // plain data for which any bytes are a value.
    Some(unsafe { field.as_ptr().cast::<T>().read_unaligned() })
}

impl GraphicsState {
    /// Takes the state in stream subobject `kind`, whose bytes (type
    /// included) are `subobject`; other kinds are not state.
    pub(crate) fn take_subobject(&mut self, kind: u32, subobject: &[u8]) {
        match kind {
            8 => self.blend = read(subobject, 4).unwrap_or(self.blend),
            9 => self.sample_mask = read(subobject, 4).unwrap_or(self.sample_mask),
            10 => self.rasterizer = read(subobject, 4).unwrap_or(self.rasterizer),
            11 => self.depth = read(subobject, 4).unwrap_or(self.depth),
            21 => {
                if let Some(d) = read::<D3D12_DEPTH_STENCIL_DESC1>(subobject, 4) {
                    self.depth = narrow(&d);
                }
            }
            12 => {
                if let Some(layout) = read::<RawLayout>(subobject, 8) {
                    self.input = read_layout(layout);
                }
            }
            13 => self.strip_cut = read(subobject, 4).unwrap_or(self.strip_cut),
            14 => self.topology = read(subobject, 4).unwrap_or(self.topology),
            15 => {
                self.targets = read(subobject, 4).unwrap_or(self.targets);
                self.target_count = read::<u32>(subobject, 36).unwrap_or(0).min(8);
            }
            16 => self.depth_format = read(subobject, 4).unwrap_or(self.depth_format),
            17 => self.samples = read(subobject, 4).unwrap_or(self.samples),
            _ => {}
        }
    }

    /// The state in PC's graphics description at `desc`.
    ///
    /// # Safety
    /// `desc` points at a whole `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
    pub(crate) unsafe fn from_desc(desc: *const u8) -> Self {
        let size = size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>();
        // SAFETY: promised by the caller.
        let bytes = unsafe { core::slice::from_raw_parts(desc, size) };
        let mut state = Self::default();
        state.blend = read(bytes, core::mem::offset_of!(Desc, BlendState)).unwrap_or(state.blend);
        state.sample_mask = read(bytes, core::mem::offset_of!(Desc, SampleMask)).unwrap_or(0);
        state.rasterizer =
            read(bytes, core::mem::offset_of!(Desc, RasterizerState)).unwrap_or(state.rasterizer);
        state.depth =
            read(bytes, core::mem::offset_of!(Desc, DepthStencilState)).unwrap_or(state.depth);
        if let Some(layout) = read::<RawLayout>(bytes, core::mem::offset_of!(Desc, InputLayout)) {
            state.input = read_layout(layout);
        }
        state.strip_cut = read(bytes, core::mem::offset_of!(Desc, IBStripCutValue)).unwrap_or(0);
        state.topology =
            read(bytes, core::mem::offset_of!(Desc, PrimitiveTopologyType)).unwrap_or(3);
        state.target_count = read::<u32>(bytes, core::mem::offset_of!(Desc, NumRenderTargets))
            .unwrap_or(0)
            .min(8);
        state.targets = read(bytes, core::mem::offset_of!(Desc, RTVFormats)).unwrap_or([0; 8]);
        state.depth_format = read(bytes, core::mem::offset_of!(Desc, DSVFormat)).unwrap_or(0);
        state.samples = read(bytes, core::mem::offset_of!(Desc, SampleDesc)).unwrap_or([1, 0]);
        state
    }
}

/// PC's graphics description, for its field offsets.
type Desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC;

/// A second-version depth description without its depth bounds test.
fn narrow(d: &D3D12_DEPTH_STENCIL_DESC1) -> D3D12_DEPTH_STENCIL_DESC {
    D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: d.DepthEnable,
        DepthWriteMask: d.DepthWriteMask,
        DepthFunc: d.DepthFunc,
        StencilEnable: d.StencilEnable,
        StencilReadMask: d.StencilReadMask,
        StencilWriteMask: d.StencilWriteMask,
        FrontFace: d.FrontFace,
        BackFace: d.BackFace,
    }
}

/// The host topology type of the console's `kind`: rectangles (19) and
/// quads (32) are triangles; 0 (undefined) is triangles too.
fn topology_type(kind: i32) -> D3D12_PRIMITIVE_TOPOLOGY_TYPE {
    match kind {
        1..=4 => D3D12_PRIMITIVE_TOPOLOGY_TYPE(kind),
        _ => D3D12_PRIMITIVE_TOPOLOGY_TYPE(3),
    }
}

/// `blend` with blending off on the render targets of integer `formats`.
pub(crate) fn host_blend(
    mut blend: D3D12_BLEND_DESC,
    formats: &[u32; 8],
    count: u32,
) -> D3D12_BLEND_DESC {
    let independent = blend.IndependentBlendEnable.as_bool();
    let first = blend.RenderTarget[0];
    let count = usize::try_from(count).unwrap_or(0);
    for (at, &format) in formats.iter().enumerate().take(count) {
        let mut target = if independent {
            blend.RenderTarget[at]
        } else {
            first
        };
        if formats::is_integer(format) && target.BlendEnable.as_bool() {
            target.BlendEnable = false.into();
            blend.IndependentBlendEnable = true.into();
        }
        blend.RenderTarget[at] = target;
    }
    blend
}

/// The input elements of `state` the vertex program reads, as D3D12 takes
/// them (naming `state`'s strings).
fn host_inputs(
    state: &GraphicsState,
    vertex: Option<&Translated>,
) -> ([D3D12_INPUT_ELEMENT_DESC; MAX_INPUT_ELEMENTS], u32) {
    let mut out = [D3D12_INPUT_ELEMENT_DESC::default(); MAX_INPUT_ELEMENTS];
    let mut n = 0;
    let reads = |e: &InputElement| {
        vertex.is_some_and(|v| {
            v.interface.vertex_inputs.iter().any(|i| {
                i.index == e.index
                    && i.semantic
                        .as_bytes()
                        .eq_ignore_ascii_case(e.name.as_bytes())
            })
        })
    };
    for element in state.input.iter().filter(|e| reads(e)) {
        out[n] = D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(element.name.as_ptr().cast()),
            SemanticIndex: element.index,
            Format: DXGI_FORMAT(element.format.cast_signed()),
            InputSlot: element.slot,
            AlignedByteOffset: element.offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(element.class),
            InstanceDataStepRate: element.step,
        };
        n += 1;
    }
    (out, u32::try_from(n).unwrap_or(0))
}

/// Bytecode for `program`, or none.
pub(crate) fn bytecode(program: Option<&Translated>) -> D3D12_SHADER_BYTECODE {
    program.map_or_else(D3D12_SHADER_BYTECODE::default, |p| D3D12_SHADER_BYTECODE {
        pShaderBytecode: p.dxil.as_ptr().cast(),
        BytecodeLength: p.dxil.len(),
    })
}

/// The host render target formats of `state`, on a device whose textures
/// can be `textures`.
pub(crate) fn host_targets(state: &GraphicsState, textures: &TextureFormats) -> [DXGI_FORMAT; 8] {
    let mut targets = [DXGI_FORMAT(0); 8];
    for (to, &from) in targets.iter_mut().zip(&state.targets) {
        *to = DXGI_FORMAT(formats::target_format(from, textures).cast_signed());
    }
    targets
}

/// The host depth format of `state`.
pub(crate) fn host_depth_format(state: &GraphicsState) -> DXGI_FORMAT {
    DXGI_FORMAT(formats::host_format(state.depth_format).cast_signed())
}

/// The host sample description of `state`: at least one sample.
pub(crate) fn host_samples(state: &GraphicsState) -> DXGI_SAMPLE_DESC {
    DXGI_SAMPLE_DESC {
        Count: state.samples[0].max(1),
        Quality: state.samples[1],
    }
}

/// The host graphics pipeline (vertex programs) of `state` and the
/// programs `program` finds by stage, bound with `root`, on a device whose
/// textures can be `textures`.
pub(crate) fn make<'a>(
    device: &ID3D12Device,
    textures: &TextureFormats,
    root: &ID3D12RootSignature,
    state: &GraphicsState,
    program: &dyn Fn(Stage) -> Option<&'a Translated>,
    rectangles: &mut RectangleShaders,
) -> Result<ID3D12PipelineState, NotMade> {
    let vertex = program(Stage::Vertex).ok_or(NotMade::Unbindable("no vertex program"))?;
    let geometry = match program(Stage::Geometry) {
        Some(own) => bytecode(Some(own)),
        None if state.topology == RECTANGLES => {
            let rows = rows_of(&vertex.interface.parameters);
            rectangles
                .get(rows)
                .map_or_else(D3D12_SHADER_BYTECODE::default, |dxil| {
                    D3D12_SHADER_BYTECODE {
                        pShaderBytecode: dxil.as_ptr().cast(),
                        BytecodeLength: dxil.len(),
                    }
                })
        }
        None => D3D12_SHADER_BYTECODE::default(),
    };
    let (inputs, input_count) = host_inputs(state, Some(vertex));
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: core::mem::ManuallyDrop::new(Some(root.clone())),
        VS: bytecode(Some(vertex)),
        PS: bytecode(program(Stage::Pixel)),
        DS: bytecode(program(Stage::Domain)),
        HS: bytecode(program(Stage::Hull)),
        GS: geometry,
        BlendState: host_blend(state.blend, &state.targets, state.target_count),
        SampleMask: state.sample_mask,
        RasterizerState: state.rasterizer,
        DepthStencilState: state.depth,
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: inputs.as_ptr(),
            NumElements: input_count,
        },
        IBStripCutValue: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(state.strip_cut),
        PrimitiveTopologyType: topology_type(state.topology),
        NumRenderTargets: state.target_count,
        RTVFormats: host_targets(state, textures),
        DSVFormat: host_depth_format(state),
        SampleDesc: host_samples(state),
        ..Default::default()
    };
    // SAFETY: a description whose pointers (programs, input elements and
    // their names) outlive the call.
    let made =
        unsafe { device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&raw const desc) };
    drop(core::mem::ManuallyDrop::into_inner(desc.pRootSignature));
    made.map_err(|e| NotMade::Host(GpuError::call("CreateGraphicsPipelineState", &e)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_subobjects_set_the_state_they_carry_and_leave_the_rest() {
        let mut state = GraphicsState::default();
        let mut formats = [0u8; 40];
        formats[..4].copy_from_slice(&15u32.to_le_bytes());
        formats[4..8].copy_from_slice(&28u32.to_le_bytes());
        formats[36..40].copy_from_slice(&1u32.to_le_bytes());
        state.take_subobject(15, &formats);
        let mut topology = [0u8; 8];
        topology[4..8].copy_from_slice(&19i32.to_le_bytes());
        state.take_subobject(14, &topology);
        assert_eq!((state.targets[0], state.target_count), (28, 1));
        assert_eq!(
            topology_type(state.topology).0,
            3,
            "rectangles are triangles"
        );
        assert_eq!(state.sample_mask, u32::MAX, "untouched");
        state.take_subobject(9, &[9, 0, 0, 0, 0x0f, 0, 0, 0]);
        assert_eq!(state.sample_mask, 0x0f);
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let mut blend = GraphicsState::default().blend;
        blend.RenderTarget[0].BlendEnable = true.into();
        let formats = [28, 57, 0, 0, 0, 0, 0, 0];
        let host = host_blend(blend, &formats, 2);
        assert!(host.RenderTarget[0].BlendEnable.as_bool(), "unorm blends");
        assert!(!host.RenderTarget[1].BlendEnable.as_bool(), "uint does not");
        assert!(host.IndependentBlendEnable.as_bool());
    }
}
