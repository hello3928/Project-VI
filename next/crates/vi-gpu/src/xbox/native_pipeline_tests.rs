//! Raw pipelines made through the device's table as the title makes them,
//! of blobs and GFX10 code built here, and their host pipelines built
//! with the HLSL translator (the test translator hands raw records to it).
//! Skipped when no device is made or DXC is not found.

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
    D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, D3D12_DESCRIPTOR_RANGE1,
    D3D12_ROOT_DESCRIPTOR_TABLE1, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
    D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_0, D3D12_ROOT_SIGNATURE_DESC1,
    D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_VISIBILITY_ALL,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0,
    D3D12SerializeVersionedRootSignature, ID3D12PipelineState, ID3D12RootSignature,
};

use super::*;
use crate::binding::StageSet;
use crate::xbox::live_objects;
use crate::xbox::object::E_INVALIDARG;
use crate::xbox::pipeline_build::Status;
use crate::xbox::testing::{device, iid, method, release, serial};

type CreateCompute =
    extern "system" fn(This, *const ComputeDescX, *const GUID, *mut This) -> Hresult;
type CreateGraphics =
    extern "system" fn(This, *const GraphicsDescX, *const GUID, *mut This) -> Hresult;
type CreateRoot =
    extern "system" fn(This, u32, *const u8, usize, *const GUID, *mut This) -> Hresult;

/// `s_mov_b32 s5, 0; s_load_dwordx4 s[8:11], s[4:5], 0; v_mov_b32 v1, 7;
/// buffer_store_dword v1, v0, s[8:11], 0 offen; s_endpgm`: word 7 at
/// every lane's offset of the view in table entry 0, whose table address
/// is user-data dword 4.
const TABLE_STORE: [u32; 7] = [
    0xBE85_0380,
    0xF408_0202,
    0xFA00_0000,
    0x7E02_0287,
    0xE070_1000,
    0x8002_0100,
    0xBF81_0000,
];

/// `v_mov_b32 v1-v5, 0 1 0 1 1; exp pos0 v1-v4 done; exp param1 v2-v5;
/// s_endpgm`.
const VERTEX: [u32; 10] = [
    0x7E02_0280,
    0x7E04_0281,
    0x7E06_0280,
    0x7E08_0281,
    0x7E0A_0281,
    0xF800_08CF,
    0x0403_0201,
    0xF800_021F,
    0x0504_0302,
    0xBF81_0000,
];

/// [`VERTEX`] with `exp prim v1 done` before its end: each lane's
/// position, parameter 1 and primitive.
const MESH: [u32; 12] = [
    0x7E02_0280,
    0x7E04_0281,
    0x7E06_0280,
    0x7E08_0281,
    0x7E0A_0281,
    0xF800_08CF,
    0x0403_0201,
    0xF800_021F,
    0x0504_0302,
    0xF800_0941,
    0x0000_0001,
    0xBF81_0000,
];

/// `v_interp_p1/p2_f32` of attribute 0's x into v2 and y into v3,
/// `v_mov_b32 v4, v2; v_mov_b32 v5, v3`, then `exp mrt0 v2-v5 done vm;
/// s_endpgm`.
const PIXEL: [u32; 9] = [
    0xC808_0000,
    0xC809_0001,
    0xC80C_0100,
    0xC80D_0101,
    0x7E08_0302,
    0x7E0A_0303,
    0xF800_180F,
    0x0504_0302,
    0xBF81_0000,
];

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// A resource blob (`first` its first dword, `header` dwords long) with
/// one record: a UAV through the table in user-data dword `user_data`.
fn resource_blob(first: u32, header: usize, user_data: u32) -> Vec<u8> {
    let mut words = vec![0u32; header];
    words[0] = first;
    words.extend([0x41, 3 | 3 << 8, 0, 0, 4, 4 | user_data << 8, u32::MAX, 0]);
    bytes(&words)
}

/// A root signature of one table of one UAV, made through the device.
fn root_signature(device: This) -> This {
    let range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    let param = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: 1,
                pDescriptorRanges: &raw const range,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: &raw const param,
                NumStaticSamplers: 0,
                pStaticSamplers: core::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: a description whose pointers outlive the call.
    unsafe { D3D12SerializeVersionedRootSignature(&raw const desc, &raw mut blob, None) }
        .expect("the root signature serializes");
    let blob = blob.expect("a blob");
    // SAFETY: a plain query of a live blob.
    let start = unsafe { blob.GetBufferPointer() }.cast::<u8>();
    // SAFETY: as above.
    let size = unsafe { blob.GetBufferSize() };
    // SAFETY: the blob's pointer and size name its bytes while it lives.
    let serialized = unsafe { core::slice::from_raw_parts(start, size) };
    let mut root = core::ptr::null_mut();
    let made = method::<CreateRoot>(device, 0x80)(
        device,
        0,
        serialized.as_ptr(),
        serialized.len(),
        &iid::<ID3D12RootSignature>(),
        &raw mut root,
    );
    assert_eq!(made, S_OK);
    root
}

/// Asks for the host pipeline of `this` and waits, bounded, until the
/// builder settles it.
fn built(this: This) -> Status {
    // SAFETY: a live pipeline of the test's.
    let _ = unsafe { pipeline::request(this) };
    // SAFETY: as above.
    let build = unsafe { pipeline::build_of(this) };
    let deadline = Instant::now() + Duration::from_secs(30);
    while build.status() == Status::Queued && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    build.status()
}

/// A graphics state blob of the vertex layout: 32 VGPRs a stage, no user
/// SGPRs past the root parameters, input 0 reading parameter 1, blending
/// off and every channel written.
fn vertex_state() -> Vec<u8> {
    let mut words = vec![0u32; 0x184 / 4];
    words[1] = 4;
    words[0x038 / 4] = 7;
    words[0x03c / 4] = 9 << 1;
    words[0x04c / 4] = 7;
    words[0x050 / 4] = 9 << 1;
    words[0x058 / 4] = 2;
    words[0x05c / 4] = 1;
    words[0x0cc / 4] = 0xF;
    words[0x174 / 4] = 1;
    bytes(&words)
}

/// A graphics state blob of the mesh layout, as [`vertex_state`] says
/// for the pixel program, with groups of 128 vertices and 128 triangles
/// of a 32-VGPR mesh program.
fn mesh_state() -> Vec<u8> {
    mesh_state_of(&[1])
}

/// [`mesh_state`] with the pixel inputs `inputs` (their
/// `SPI_PS_INPUT_CNTL`, the parameter each reads).
fn mesh_state_of(inputs: &[u32]) -> Vec<u8> {
    let mut words = vec![0u32; 0x1d8 / 4 + inputs.len()];
    words[1] = 6;
    words[0x04c / 4] = 7;
    words[0x050 / 4] = 9 << 1;
    words[0x060 / 4] = 7;
    words[0x064 / 4] = 9 << 1 | 1 << 19;
    words[0x070 / 4] = 128 | 128 << 11 | 128 << 22;
    words[0x088 / 4] = 2;
    words[0x0ac / 4] = 2;
    words[0x0b0 / 4] = u32::try_from(inputs.len()).unwrap();
    words[0x120 / 4] = 0xF;
    words[0x1c8 / 4..0x1c8 / 4 + inputs.len()].copy_from_slice(inputs);
    bytes(&words)
}

/// A layout blob: one `R8G8B8A8_UNORM` target, triangles, one sample.
fn layout_blob() -> Vec<u8> {
    let mut b = vec![0u8; 0x50];
    b[0x10] = 28;
    b[0x1c..0x20].copy_from_slice(&u32::MAX.to_le_bytes());
    b[0x25] = 1;
    b[0x26] = 3;
    b[0x28] = 1;
    b
}

#[test]
fn a_raw_compute_pipeline_is_made_and_built_from_its_blobs() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let dxc = crate::xbox::test_programs::installed();
    let root = root_signature(device);
    let state = bytes(&[0, 0, 0, 64 | 1 << 16, 1 | 1 << 20, 1, 5 << 1]);
    let (code, resources) = (bytes(&TABLE_STORE), resource_blob(0x403, 6, 4));
    let layout = [0u8; 20];
    let desc = ComputeDescX {
        root,
        state: Blob::of(&state),
        layout: Blob::of(&layout),
        program: ProgramBlobs {
            code: Blob::of(&code),
            resources: Blob::of(&resources),
        },
    };
    let mut out = core::ptr::null_mut();
    let create = method::<CreateCompute>(device, 0x218);
    let made = create(
        device,
        &raw const desc,
        &iid::<ID3D12PipelineState>(),
        &raw mut out,
    );
    assert_eq!(made, S_OK);
    // SAFETY: the pipeline just made.
    let build = unsafe { pipeline::build_of(out) };
    assert_eq!(build.stage_set(), StageSet::Compute);
    if dxc {
        assert_eq!(built(out), Status::Ready, "translated, compiled and made");
    }
    let no_code = ComputeDescX {
        program: ProgramBlobs {
            code: Blob::NONE,
            resources: Blob::of(&resources),
        },
        ..desc
    };
    let mut refused = core::ptr::null_mut();
    let hr = create(
        device,
        &raw const no_code,
        &iid::<ID3D12PipelineState>(),
        &raw mut refused,
    );
    assert_eq!(hr, E_INVALIDARG);
    drop(build);
    release(out, 1);
    release(root, 1);
    release(device, 1);
    assert_eq!(live_objects(), before);
}

/// No program.
const NONE: ProgramBlobs = ProgramBlobs {
    code: Blob::NONE,
    resources: Blob::NONE,
};

/// Makes a raw graphics pipeline of `stages` (pixel, vertex, mesh code)
/// with the test's state blob of the layout `stages` has, layout blob and
/// root signature `root`.
fn graphics(device: This, root: This, stages: [Option<&[u32]>; 3]) -> (Hresult, This) {
    let state = if stages[2].is_some() && stages[1].is_none() {
        mesh_state()
    } else {
        vertex_state()
    };
    graphics_of(device, root, &state, stages)
}

/// [`graphics`] with state blob `state`.
fn graphics_of(
    device: This,
    root: This,
    state: &[u8],
    stages: [Option<&[u32]>; 3],
) -> (Hresult, This) {
    let layout = layout_blob();
    let resources = resource_blob(2, 4, 8);
    let codes = stages.map(|s| s.map(bytes));
    let blobs = codes.each_ref().map(|code| {
        code.as_ref().map_or(NONE, |code| ProgramBlobs {
            code: Blob::of(code),
            resources: Blob::of(&resources),
        })
    });
    let desc = GraphicsDescX {
        root,
        state: Blob::of(state),
        layout: Blob::of(&layout),
        stages: blobs,
    };
    let mut out = core::ptr::null_mut();
    let create = method::<CreateGraphics>(device, 0x1c8);
    let hr = create(
        device,
        &raw const desc,
        &iid::<ID3D12PipelineState>(),
        &raw mut out,
    );
    (hr, out)
}

#[test]
fn a_raw_graphics_pipeline_is_made_of_its_vertex_and_pixel_programs() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let dxc = crate::xbox::test_programs::installed();
    let root = root_signature(device);
    let (made, out) = graphics(device, root, [Some(&PIXEL), Some(&VERTEX), None]);
    assert_eq!(made, S_OK);
    // SAFETY: the pipeline just made.
    let build = unsafe { pipeline::build_of(out) };
    assert_eq!(build.stage_set(), StageSet::Graphics);
    let stages: Vec<Stage> = build.shaders.iter().map(|s| s.stage()).collect();
    assert_eq!(stages, [Stage::Vertex, Stage::Pixel], "vertex first");
    if dxc {
        let status = built(out);
        let refusals: Vec<_> = build
            .shaders
            .iter()
            .filter_map(|s| s.translated()?.err().cloned())
            .collect();
        assert_eq!(
            status,
            Status::Ready,
            "both programs translated and linked: {refusals:?}"
        );
    }
    drop(build);
    release(out, 1);
    let (refused, _) = graphics(device, root, [None, Some(&VERTEX), Some(&VERTEX)]);
    assert_eq!(refused, E_INVALIDARG, "a mesh program in a vertex layout");
    release(root, 1);
    release(device, 1);
    assert_eq!(live_objects(), before);
}

#[test]
fn a_raw_mesh_pipeline_is_made_of_its_mesh_and_pixel_programs() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let dxc = crate::xbox::test_programs::installed();
    let root = root_signature(device);
    let (made, out) = graphics(device, root, [Some(&PIXEL), None, Some(&MESH)]);
    assert_eq!(made, S_OK);
    // SAFETY: the pipeline just made.
    let build = unsafe { pipeline::build_of(out) };
    assert_eq!(build.stage_set(), StageSet::Mesh);
    let stages: Vec<Stage> = build.shaders.iter().map(|s| s.stage()).collect();
    assert_eq!(stages, [Stage::Mesh, Stage::Pixel], "mesh first");
    let meshes = crate::xbox::device::DeviceRef::new(device)
        .gpu()
        .caps()
        .mesh_shaders;
    if dxc {
        let status = built(out);
        let refusals: Vec<_> = build
            .shaders
            .iter()
            .filter_map(|s| s.translated()?.err().cloned())
            .collect();
        let expected = if meshes {
            Status::Ready
        } else {
            Status::Failed
        };
        assert_eq!(
            status, expected,
            "both programs translated and linked where the host has mesh shaders: {refusals:?}"
        );
    }
    drop(build);
    release(out, 1);
    let (alone, out) = graphics(device, root, [None, None, Some(&MESH)]);
    assert_eq!(alone, S_OK, "a mesh program alone");
    release(out, 1);
    release(root, 1);
    release(device, 1);
    assert_eq!(live_objects(), before);
}

/// Parameters [`many_rows_mesh`] exports, whole: too many for the host's
/// 128 vertices by rows.
const MANY_ROWS: u32 = 17;

/// A mesh program of 128 lanes: lane `n` of each wave is vertex `n` at
/// (-1, -1), (3, -1) or (-1, 3) for `n` 0, 1, 2, every primitive is (0, 1,
/// 2), and parameters 0 to 16 are 0 but for 3.x = 0.5, 7.z = `2 * (n & 1)`
/// (0 to 1 from the left of the target to its right) and 15.y = 1.
fn many_rows_mesh() -> Vec<u32> {
    let vop1 = |op: u32, dst: u32, src: u32| 0x7E00_0000 | dst << 17 | op << 9 | src;
    let vop2 = |op: u32, dst: u32, src0: u32, src1: u32| op << 25 | dst << 17 | src1 << 9 | src0;
    let (zero, one, half, four, minus_one) = (128, 242, 240, 246, 243);
    let v = |r: u32| 256 + r;
    // v0 = the lane (v_mbcnt_lo, v_mbcnt_hi); v1 = n & 1, v2 = n >> 1 & 1.
    let mut code = vec![0xD765_0000, 0xC1 | zero << 9, 0xD766_0000, 0xC1 | v(0) << 9];
    code.extend([
        vop2(0x1b, 1, 129, 0),
        vop2(0x16, 2, 129, 0),
        vop2(0x1b, 2, 129, 2),
        vop1(0x06, 1, v(1)),
        vop1(0x06, 2, v(2)),
        vop2(0x08, 3, four, 1),
        vop2(0x03, 3, minus_one, 3),
        vop2(0x08, 4, four, 2),
        vop2(0x03, 4, minus_one, 4),
        vop2(0x03, 6, v(1), 1),
        vop1(0x01, 7, zero),
        vop1(0x01, 8, one),
        vop1(0x01, 9, half),
        vop1(0x01, 10, 255),
        1 << 10 | 2 << 20,
        0xF800_08CF,
        3 | 4 << 8 | 7 << 16 | 8 << 24,
    ]);
    for row in 0..MANY_ROWS {
        let [x, y, z] = match row {
            3 => [9, 7, 7],
            7 => [7, 7, 6],
            15 => [7, 8, 7],
            _ => [7, 7, 7],
        };
        code.push(0xF800_000F | (32 + row) << 4);
        code.push(x | y << 8 | z << 16 | 7 << 24);
    }
    code.extend([0xF800_0941, 10, 0xBF81_0000]);
    code
}

/// `v_interp_p1/p2_f32` of attribute 0's x, 1's y and 2's z into v2-v4,
/// `v_mov_b32 v5, 1.0`, `exp mrt0 v2-v5 done vm; s_endpgm`.
fn three_attributes_pixel() -> Vec<u32> {
    let mut code = Vec::new();
    for k in 0..3u32 {
        for (op, src) in [(0u32, 0u32), (1, 1)] {
            code.push(0x32 << 26 | (2 + k) << 18 | op << 16 | k << 10 | k << 8 | src);
        }
    }
    code.extend([0x7E0A_02F2, 0xF800_180F, 0x0504_0302, 0xBF81_0000]);
    code
}

/// The raw pipeline of [`many_rows_mesh`] and [`three_attributes_pixel`],
/// made and ready: over the limit by rows, so packed.
fn many_rows_pipeline(device: This, root: This) -> This {
    let (mesh, pixel) = (many_rows_mesh(), three_attributes_pixel());
    let state = mesh_state_of(&[3, 15, 7]);
    let stages = [Some(&pixel[..]), None, Some(&mesh[..])];
    let (made, pipeline) = graphics_of(device, root, &state, stages);
    assert_eq!(made, S_OK);
    let status = built(pipeline);
    // SAFETY: the pipeline just made.
    let build = unsafe { pipeline::build_of(pipeline) };
    let refusals: Vec<_> = build
        .running()
        .iter()
        .filter_map(|s| s.translated()?.err().cloned())
        .collect();
    assert_eq!(status, Status::Ready, "made packed: {refusals:?}");
    let by_rows = build.shaders[0].translated().map(|t| t.err().cloned());
    assert_eq!(
        by_rows,
        Some(Some(crate::shader::Refusal::MeshOutputs)),
        "over the limit by rows"
    );
    let packed: Vec<_> = build.interfaces().map(|i| i.packed).collect();
    assert!(packed[0].is_some() && packed[0] == packed[1], "{packed:?}");
    drop(build);
    crate::xbox::present::tests::ready(pipeline);
    pipeline
}

#[test]
fn a_mesh_program_over_the_output_limit_by_rows_draws_what_its_pixel_program_reads() {
    type DispatchMesh = extern "system" fn(This, u32, u32, u32);
    use crate::xbox::present::tests::{target, target_heap};
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    let meshes = crate::xbox::device::DeviceRef::new(device)
        .gpu()
        .caps()
        .mesh_shaders;
    if !meshes || !crate::xbox::test_programs::installed() {
        eprintln!("skipped: no mesh shaders or no DXC");
        release(device, 1);
        return;
    }
    let root = root_signature(device);
    let pipeline = many_rows_pipeline(device, root);
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    let target = target(device);
    let (heap, handle) = target_heap(device);
    method::<CreateRtv>(device, 0xa0)(device, target, core::ptr::null(), handle);
    let objects = (device, queue, list, fence);
    let drawn = drawn_frame(objects, (pipeline, handle, target), 1, |list| {
        method::<DispatchMesh>(list, 0x408)(list, 1, 1, 1);
    });
    // 64 x 32 texels: red 0.5, green 1, blue (x + 0.5) / 64 at texel x.
    for (at, texel) in drawn.as_chunks::<4>().0.iter().enumerate() {
        let x = at % 64;
        let blue = f64::from(u32::try_from(x).unwrap()) / 64.0 + 0.5 / 64.0;
        let near = |got: u8, want: f64| (f64::from(got) - want * 255.0).abs() <= 1.0;
        assert!(
            near(texel[0], 0.5) && texel[1] == 255 && near(texel[2], blue) && texel[3] == 255,
            "texel {x}: {texel:?}"
        );
    }
    for object in [list, allocator, fence, queue, pipeline, heap, target, root] {
        release(object, 1);
    }
    release(device, 1);
    assert_eq!(live_objects(), before);
}

/// `s_mov_b64 s[12:13], s[0:1]; s_load_dwordx4 s[12:15], s[12:13], 0;
/// v_add_nc_u32 v0, s2, v0; buffer_load_dwordx4 v[4:7], v0, s[12:15], 0
/// idxen; v_mov_b32 v8-v11, 1.0 0 1.0 1.0; exp pos0 v4-v7 done; exp
/// param1 v8-v11; s_endpgm`: the position at the vertex index plus the
/// base vertex in the buffer of vertex buffer table entry 0, fetched as
/// the title's raw vertex programs fetch theirs.
const FETCHING_VERTEX: [u32; 15] = [
    0xBE8C_0400,
    0xF408_0306,
    0xFA00_0000,
    0x4A00_0002,
    0xE038_2000,
    0x8003_0400,
    0x7E10_02F2,
    0x7E12_0280,
    0x7E14_02F2,
    0x7E16_02F2,
    0xF800_08CF,
    0x0706_0504,
    0xF800_021F,
    0x0B0A_0908,
    0xBF81_0000,
];

type SetIndexBuffer = extern "system" fn(This, *const [u64; 2]);
type SetVertexBuffers = extern "system" fn(This, u32, u32, *const [u64; 2]);
type DrawIndexed = extern "system" fn(This, u32, u32, u32, i32, u32);
type Draw = extern "system" fn(This, u32, u32, u32, u32);
type CreateRtv = extern "system" fn(This, This, *const [u32; 6], u64);
type Execute = extern "system" fn(This, u32, *const This);
type Signal = extern "system" fn(This, This, u64) -> Hresult;
type Reset = extern "system" fn(This, This, This) -> Hresult;
type Address = extern "system" fn(This) -> u64;

/// A title buffer holding `bytes`, and its title GPU address.
fn buffer_of(device: This, bytes: &[u8]) -> (This, u64) {
    use crate::xbox::resource::tests::{committed_buffer, title_bytes};
    let width = u64::try_from(bytes.len()).unwrap();
    let buffer = committed_buffer(device, width);
    let address = method::<Address>(buffer, 0x58)(buffer);
    title_bytes(address, bytes.len()).copy_from_slice(bytes);
    (buffer, address)
}

/// Four vertices: a degenerate one, then a triangle covering the frame.
fn vertex_bytes() -> Vec<u8> {
    let vertices: [[f32; 4]; 4] = [
        [0.0, 0.0, 0.0, 0.0],
        [-1.0, -1.0, 0.0, 1.0],
        [3.0, -1.0, 0.0, 1.0],
        [-1.0, 3.0, 0.0, 1.0],
    ];
    vertices
        .iter()
        .flatten()
        .flat_map(|f| f.to_le_bytes())
        .collect()
}

/// [`drawn_frame`] of a pipeline that reads the vertex buffer table, whose
/// memory the page table maps.
fn frame(
    objects: (This, This, This, This),
    drawn: (This, u64, This),
    value: u64,
    draw: impl FnOnce(This),
) -> Vec<u8> {
    let owner = crate::xbox::device::DeviceRef::new(objects.0);
    let gpu = owner.gpu();
    assert!(gpu.vertex_tables().is_some(), "the table memory is made");
    let pool = gpu.vertex_tables().unwrap().address();
    assert!(
        gpu.page_table().entry(pool).is_some(),
        "the page table maps the table memory"
    );
    drawn_frame(objects, drawn, value, draw)
}

/// Draws a frame with `pipeline` into `handle` with `draw`, runs it on
/// `queue` (signalling `fence` to `value`), and reads `target` back.
fn drawn_frame(
    (device, queue, list, fence): (This, This, This, This),
    (pipeline, handle, target): (This, u64, This),
    value: u64,
    draw: impl FnOnce(This),
) -> Vec<u8> {
    let owner = crate::xbox::device::DeviceRef::new(device);
    let gpu = owner.gpu();
    let skipped = gpu.skipped();
    crate::xbox::present::tests::record(list, handle, pipeline, false);
    draw(list);
    assert_eq!(gpu.skipped(), skipped, "the draw ran");
    assert_eq!(
        method::<crate::xbox::testing::Status>(list, 0x48)(list),
        S_OK
    );
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, value), S_OK);
    crate::xbox::resource::tests::wait_fence(fence, value);
    // SAFETY: a live resource of the test's.
    let key = unsafe { crate::xbox::resource::resource(target) }.key();
    let texture = gpu.resources().texture(key).unwrap();
    crate::xbox::present::tests::read_back(queue, &texture)
}

/// The raw pipeline of [`FETCHING_VERTEX`] and [`PIXEL`], made and ready,
/// its vertex program reading the vertex buffer table and base vertex.
fn fetching_pipeline(device: This, root: This) -> This {
    let (made, pipeline) = graphics(device, root, [Some(&PIXEL), Some(&FETCHING_VERTEX), None]);
    assert_eq!(made, S_OK);
    assert_eq!(built(pipeline), Status::Ready, "translated and made");
    // SAFETY: the pipeline just made.
    let build = unsafe { pipeline::build_of(pipeline) };
    let reads: Vec<_> = build
        .interfaces()
        .flat_map(|i| i.user_data.clone())
        .collect();
    for source in [
        crate::binding::UserSource::VertexTable { high: false },
        crate::binding::UserSource::VertexTable { high: true },
    ] {
        assert!(
            reads.iter().any(|u| u.source == source),
            "{source:?}: {reads:?}"
        );
    }
    assert!(
        build.interfaces().any(|i| i
            .host_constants
            .iter()
            .any(|c| c.1 == crate::binding::HostConstant::BaseVertex)),
        "the base vertex is a host constant"
    );
    drop(build);
    crate::xbox::present::tests::ready(pipeline);
    pipeline
}

#[test]
fn a_raw_vertex_program_fetches_through_the_vertex_buffer_table_at_its_base_vertex() {
    use crate::xbox::present::tests::{target, target_heap};
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    if !crate::xbox::test_programs::installed() {
        release(device, 1);
        return;
    }
    let root = root_signature(device);
    let pipeline = fetching_pipeline(device, root);
    let (vertices, at) = buffer_of(device, &vertex_bytes());
    let index_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
    let (indices, index_at) = buffer_of(device, &index_bytes);
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    let target = target(device);
    let (heap, handle) = target_heap(device);
    method::<CreateRtv>(device, 0xa0)(device, target, core::ptr::null(), handle);
    let objects = (device, queue, list, fence);
    let set_buffers = |list: This| {
        let vertex_view = [at, 64 | 16 << 32];
        method::<SetVertexBuffers>(list, 0x180)(list, 0, 1, &raw const vertex_view);
        // R16_UINT.
        let index_view = [index_at, 6 | 57 << 32];
        method::<SetIndexBuffer>(list, 0x178)(list, &raw const index_view);
    };
    // Magenta with alpha 0: the pixel program's attribute (1, 0) twice.
    let drawn = [255, 0, 255, 0];
    let indexed = frame(objects, (pipeline, handle, target), 1, |list| {
        set_buffers(list);
        method::<DrawIndexed>(list, 0x68)(list, 3, 1, 0, 1, 0);
    });
    let end = indexed.len() - 4;
    assert_eq!(
        (&indexed[..4], &indexed[end..]),
        (&drawn[..], &drawn[..]),
        "indexed"
    );
    assert_eq!(
        method::<Reset>(list, 0x50)(list, allocator, core::ptr::null_mut()),
        S_OK
    );
    let from_first = frame(objects, (pipeline, handle, target), 2, |list| {
        set_buffers(list);
        method::<Draw>(list, 0x60)(list, 3, 1, 1, 0);
    });
    assert_eq!(
        (&from_first[..4], &from_first[end..]),
        (&drawn[..], &drawn[..]),
        "from the first vertex"
    );
    for object in [list, allocator, fence, queue, pipeline, heap, target] {
        release(object, 1);
    }
    for object in [vertices, indices, root] {
        release(object, 1);
    }
    release(device, 1);
    assert_eq!(live_objects(), before);
}

/// A command signature description as the title passes it.
#[repr(C)]
struct SignatureDescX {
    stride: u32,
    count: u32,
    arguments: *const [u32; 4],
    nodes: u32,
}

type CreateSignature =
    extern "system" fn(This, *const SignatureDescX, This, *const GUID, *mut This) -> Hresult;
type ExecuteIndirect = extern "system" fn(This, This, u32, This, u64, This, u64);

/// A command signature of one argument of the title's type `kind` and
/// records `stride` bytes apart, made through the device.
fn command_signature(device: This, kind: u32, stride: u32) -> This {
    let argument = [kind, 0, 0, 0];
    let desc = SignatureDescX {
        stride,
        count: 1,
        arguments: &raw const argument,
        nodes: 0,
    };
    let mut out = core::ptr::null_mut();
    let iid = iid::<windows::Win32::Graphics::Direct3D12::ID3D12CommandSignature>();
    let made = method::<CreateSignature>(device, 0x148)(
        device,
        &raw const desc,
        core::ptr::null_mut(),
        &raw const iid,
        &raw mut out,
    );
    assert_eq!(made, S_OK);
    out
}

/// Binds the test's vertex and index buffers on `list`, then executes
/// one record of `signature` at `offset` of `arguments`.
fn execute_one(list: This, buffers: (u64, u64), (signature, arguments, offset): (This, This, u64)) {
    let vertex_view = [buffers.0, 64 | 16 << 32];
    method::<SetVertexBuffers>(list, 0x180)(list, 0, 1, &raw const vertex_view);
    // R16_UINT.
    let index_view = [buffers.1, 6 | 57 << 32];
    method::<SetIndexBuffer>(list, 0x178)(list, &raw const index_view);
    let execute = method::<ExecuteIndirect>(list, 0x1e8);
    execute(
        list,
        signature,
        1,
        arguments,
        offset,
        core::ptr::null_mut(),
        0,
    );
}

#[test]
fn an_indirect_draw_of_a_raw_vertex_program_takes_each_records_base_vertex() {
    use crate::xbox::present::tests::{target, target_heap};
    let _serial = serial();
    let before = live_objects();
    let Some(device) = device() else {
        return;
    };
    if !crate::xbox::test_programs::installed() {
        release(device, 1);
        return;
    }
    let root = root_signature(device);
    let pipeline = fetching_pipeline(device, root);
    let (vertices, at) = buffer_of(device, &vertex_bytes());
    let index_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
    let (indices, index_at) = buffer_of(device, &index_bytes);
    // An indexed draw's record (base vertex 1), then a draw's (first
    // vertex 1).
    let words: [u32; 9] = [3, 1, 0, 1, 0, 3, 1, 1, 0];
    let (arguments, _) = buffer_of(device, &bytes(&words));
    let signatures = [
        command_signature(device, 1, 20),
        command_signature(device, 0, 16),
    ];
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    let target = target(device);
    let (heap, handle) = target_heap(device);
    method::<CreateRtv>(device, 0xa0)(device, target, core::ptr::null(), handle);
    let drawn = [255, 0, 255, 0];
    for (k, (signature, offset)) in (1u64..).zip(signatures.into_iter().zip([0u64, 20])) {
        if k > 1 {
            let reset = method::<Reset>(list, 0x50);
            assert_eq!(reset(list, allocator, core::ptr::null_mut()), S_OK);
        }
        let pixels = frame(
            (device, queue, list, fence),
            (pipeline, handle, target),
            k,
            |l| {
                execute_one(l, (at, index_at), (signature, arguments, offset));
            },
        );
        let end = pixels.len() - 4;
        assert_eq!(
            (&pixels[..4], &pixels[end..]),
            (&drawn[..], &drawn[..]),
            "record {k}"
        );
        release(signature, 1);
    }
    for object in [list, allocator, fence, queue, pipeline, heap, target] {
        release(object, 1);
    }
    for object in [vertices, indices, arguments, root] {
        release(object, 1);
    }
    release(device, 1);
    assert_eq!(live_objects(), before);
}
