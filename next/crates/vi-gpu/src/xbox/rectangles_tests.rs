//! The rectangle program on the real GPU: three corners of a rectangle,
//! the right angle at the second as the title gives them, cover the whole
//! rectangle, with a parameter that is affine across it. Skipped without a
//! device or DXC.

use std::time::Duration;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1, D3D12_BLEND_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_CULL_MODE_NONE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_FILL_MODE_SOLID, D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RANGE,
    D3D12_RASTERIZER_DESC, D3D12_RENDER_TARGET_BLEND_DESC, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_ROOT_SIGNATURE_DESC, D3D12_SHADER_BYTECODE, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_VIEWPORT,
    D3D12SerializeRootSignature, ID3D12DescriptorHeap, ID3D12Device, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

use super::*;
use crate::xbox::textures::{record as barrier, resource_transition};
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

/// The target's side in pixels.
const SIDE: u32 = 8;
const SIDE_F: f32 = 8.0;
const SIDE_I: i32 = 8;

/// Bytes between the read-back rows (D3D12's row alignment).
const PITCH: u32 = 256;

/// The vertex program: the three corners, its parameter each corner's
/// place in the rectangle (0 to 1 across, 1 to 0 down), as float bits.
const VERTEX: &str = "
struct V { float4 pos : SV_Position; nointerpolation uint4 a0 : ATTR0; };
V main(uint id : SV_VertexID) {
  float2 corners[3] = { float2(-1.0f, 1.0f), float2(-1.0f, -1.0f), float2(1.0f, -1.0f) };
  float2 c = corners[id];
  V v;
  v.pos = float4(c, 0.0f, 1.0f);
  v.a0 = asuint(float4(c * 0.5f + 0.5f, 0.0f, 1.0f));
  return v;
}";

/// The pixel program: the parameter interpolated as the title's pixel
/// programs do it.
const PIXEL: &str = "
float4 main(float4 pos : SV_Position, nointerpolation uint4 a0 : ATTR0,
            float3 b : SV_Barycentrics) : SV_Target0 {
  return asfloat(GetAttributeAtVertex(a0, 0)) * b.x
       + asfloat(GetAttributeAtVertex(a0, 1)) * b.y
       + asfloat(GetAttributeAtVertex(a0, 2)) * b.z;
}";

fn compiled(dxc: &Dxc, source: &str, profile: &str) -> Vec<u8> {
    let job = Job {
        source,
        entry: "main",
        profile,
        arguments: Translation::compile_arguments(),
    };
    dxc.compile(&job).unwrap().dxil
}

fn code(dxil: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: dxil.as_ptr().cast(),
        BytecodeLength: dxil.len(),
    }
}

/// A root signature that binds nothing.
fn empty_root(device: &ID3D12Device) -> ID3D12RootSignature {
    let desc = D3D12_ROOT_SIGNATURE_DESC::default();
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: serializes a description that outlives the call.
    unsafe {
        D3D12SerializeRootSignature(
            &raw const desc,
            D3D_ROOT_SIGNATURE_VERSION_1,
            &raw mut blob,
            None,
        )
    }
    .unwrap();
    let blob = blob.unwrap();
    // SAFETY: the blob's bytes, alive while it is.
    // SAFETY: a plain query of a live blob.
    let at = unsafe { blob.GetBufferPointer() };
    // SAFETY: as above.
    let len = unsafe { blob.GetBufferSize() };
    // SAFETY: the blob's bytes, alive while it is.
    let bytes = unsafe { core::slice::from_raw_parts(at.cast::<u8>(), len) };
    // SAFETY: a root signature from serialized bytes, on a live device.
    unsafe { device.CreateRootSignature(0, bytes) }.unwrap()
}

/// The pipeline of the two programs and `geometry`.
fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vertex: &[u8],
    pixel: &[u8],
    geometry: &[u8],
) -> ID3D12PipelineState {
    let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
    formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let target = D3D12_RENDER_TARGET_BLEND_DESC {
        RenderTargetWriteMask: 0xf,
        ..Default::default()
    };
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: core::mem::ManuallyDrop::new(Some(root.clone())),
        VS: code(vertex),
        PS: code(pixel),
        GS: code(geometry),
        BlendState: D3D12_BLEND_DESC {
            RenderTarget: [target; 8],
            ..Default::default()
        },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: formats,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    // SAFETY: a description whose programs outlive the call.
    let made = unsafe { device.CreateGraphicsPipelineState(&raw const desc) };
    drop(core::mem::ManuallyDrop::into_inner(desc.pRootSignature));
    made.unwrap()
}

fn committed(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    heap: i32,
    state: i32,
) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE(heap),
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a committed resource on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const *desc,
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES(state),
            None,
            &raw mut made,
        )
    }
    .unwrap();
    made.unwrap()
}

/// The target and the buffer it is read back into.
fn target_and_readback(device: &ID3D12Device) -> (ID3D12Resource, ID3D12Resource) {
    let texture = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(SIDE),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let buffer = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(PITCH * SIDE),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    (
        committed(
            device,
            &texture,
            D3D12_HEAP_TYPE_DEFAULT.0,
            D3D12_RESOURCE_STATE_RENDER_TARGET.0,
        ),
        committed(
            device,
            &buffer,
            D3D12_HEAP_TYPE_READBACK.0,
            D3D12_RESOURCE_STATE_COPY_DEST.0,
        ),
    )
}

/// A render target view of `target` in a heap of its own.
fn view(
    device: &ID3D12Device,
    target: &ID3D12Resource,
) -> (ID3D12DescriptorHeap, D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        NumDescriptors: 1,
        ..Default::default()
    };
    // SAFETY: a CPU descriptor heap on a live device.
    let heap: ID3D12DescriptorHeap =
        unsafe { device.CreateDescriptorHeap(&raw const desc) }.unwrap();
    // SAFETY: a plain query of a live heap.
    let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    // SAFETY: a whole view of a live render target into the heap.
    unsafe { device.CreateRenderTargetView(target, None, at) };
    (heap, at)
}

/// Records the clear of the target at `rtv` and the rectangle's draw with
/// `pipeline` into `list`.
fn record_draw(
    list: &ID3D12GraphicsCommandList,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    root: &ID3D12RootSignature,
    pipeline: &ID3D12PipelineState,
) {
    let viewport = D3D12_VIEWPORT {
        Width: SIDE_F,
        Height: SIDE_F,
        MaxDepth: 1.0,
        ..Default::default()
    };
    let scissor = RECT {
        right: SIDE_I,
        bottom: SIDE_I,
        ..Default::default()
    };
    // SAFETY: each of these records state, a clear or a draw on an open
    // list, naming live objects.
    unsafe { list.ClearRenderTargetView(rtv, &[0.0; 4], None) };
    // SAFETY: as above.
    unsafe { list.OMSetRenderTargets(1, Some(&raw const rtv), false, None) };
    // SAFETY: as above.
    unsafe { list.SetGraphicsRootSignature(root) };
    // SAFETY: as above.
    unsafe { list.SetPipelineState(pipeline) };
    // SAFETY: as above.
    unsafe { list.RSSetViewports(&[viewport]) };
    // SAFETY: as above.
    unsafe { list.RSSetScissorRects(&[scissor]) };
    // SAFETY: as above.
    unsafe { list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) };
    // SAFETY: as above.
    unsafe { list.DrawInstanced(3, 1, 0, 0) };
}

/// Records the copy of `target` (in the render target state) into `back`.
fn record_read_back(
    list: &ID3D12GraphicsCommandList,
    target: &ID3D12Resource,
    back: &ID3D12Resource,
) {
    barrier(
        list,
        resource_transition(
            target,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
    );
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    footprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    footprint.Footprint.Width = SIDE;
    footprint.Footprint.Height = SIDE;
    footprint.Footprint.Depth = 1;
    footprint.Footprint.RowPitch = PITCH;
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(back.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: core::mem::ManuallyDrop::new(Some(target.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    // SAFETY: copies the target, in the copy-source state, into a buffer
    // laid out for it.
    unsafe { list.CopyTextureRegion(&raw const to, 0, 0, 0, &raw const from, None) };
    drop(core::mem::ManuallyDrop::into_inner(to.pResource));
    drop(core::mem::ManuallyDrop::into_inner(from.pResource));
}

/// The bytes of read-back buffer `back`.
fn bytes_of(back: &ID3D12Resource) -> Vec<u8> {
    let len = (PITCH * SIDE) as usize;
    let mut out = vec![0u8; len];
    let mut at = core::ptr::null_mut();
    let all = D3D12_RANGE { Begin: 0, End: len };
    // SAFETY: maps the read-back buffer, whose copy has completed.
    unsafe { back.Map(0, Some(&raw const all), Some(&raw mut at)) }.unwrap();
    // SAFETY: the mapping holds `len` bytes until unmapped below.
    out.copy_from_slice(unsafe { core::slice::from_raw_parts(at.cast::<u8>(), len) });
    // SAFETY: unmaps the mapping made above.
    unsafe { back.Unmap(0, None) };
    out
}

/// Draws the rectangle with `pipeline` and reads the target back as rows
/// of RGBA bytes.
fn draw(
    host: &HostDevice,
    pool: &CommandPool,
    pipeline: &ID3D12PipelineState,
    root: &ID3D12RootSignature,
) -> Vec<u8> {
    let device = host.device();
    let (target, back) = target_and_readback(device);
    let (_heap, rtv) = view(device, &target);
    let mut queue = Queue::new(host, pool).unwrap();
    let recording = pool.acquire().unwrap();
    let list = recording.list().clone();
    record_draw(&list, rtv, root, pipeline);
    record_read_back(&list, &target, &back);
    let ticket = queue.submit([recording]).unwrap();
    queue.wait(ticket, Duration::from_secs(30)).unwrap();
    bytes_of(&back)
}

/// `255 * num / den`, rounded.
fn unorm(num: u32, den: u32) -> u32 {
    (2 * 255 * num + den) / (2 * den)
}

#[test]
fn three_corners_of_a_rectangle_cover_all_of_it_with_affine_parameters() {
    let Ok(dxc) = Dxc::shared() else {
        eprintln!("skipped: no DXC");
        return;
    };
    let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
        eprintln!("skipped: no D3D12 device");
        return;
    };
    let pool = CommandPool::new(&host, 2).unwrap();
    let device = host.device();
    let root = empty_root(device);
    let vertex = compiled(dxc, VERTEX, "vs_6_6");
    let pixel = compiled(dxc, PIXEL, "ps_6_6");
    let mut shaders = RectangleShaders::default();
    let geometry = shaders
        .get(1)
        .expect("the rectangle program compiles")
        .to_vec();
    let made = pipeline(device, &root, &vertex, &pixel, &geometry);
    let rows = draw(&host, &pool, &made, &root);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let at = (y * PITCH + x * 4) as usize;
            let texel = &rows[at..at + 4];
            // Pixel centres: (2x + 1) / 2 SIDE across, 1 less that down.
            let across = unorm(2 * x + 1, 2 * SIDE);
            let down = unorm(2 * SIDE - 2 * y - 1, 2 * SIDE);
            let near = |got: u8, want: u32| u32::from(got).abs_diff(want) <= 2;
            assert!(
                near(texel[0], across) && near(texel[1], down),
                "pixel ({x}, {y}) is {texel:?}"
            );
            assert_eq!(
                (texel[2], texel[3]),
                (0, 255),
                "pixel ({x}, {y}) is covered"
            );
        }
    }
}
