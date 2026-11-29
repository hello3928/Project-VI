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
    let mut words = vec![0u32; 0x1d8 / 4];
    words[1] = 6;
    words[0x04c / 4] = 7;
    words[0x050 / 4] = 9 << 1;
    words[0x060 / 4] = 7;
    words[0x064 / 4] = 9 << 1 | 1 << 19;
    words[0x070 / 4] = 128 | 128 << 11 | 128 << 22;
    words[0x088 / 4] = 2;
    words[0x0ac / 4] = 2;
    words[0x0b0 / 4] = 1;
    words[0x120 / 4] = 0xF;
    words[0x1c8 / 4] = 1;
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
        state: Blob::of(&state),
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
