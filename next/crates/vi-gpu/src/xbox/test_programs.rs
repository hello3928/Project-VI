//! Translated programs for the tests: HLSL of our own, compiled with the
//! Windows SDK's DXC, served by a test translator for title shader
//! containers the tests name ([`installed`]). Tests that need them skip
//! when no DXC is found.

use std::path::PathBuf;
use std::sync::OnceLock;

use crate::binding::interface::{TextureDim, empty};
use crate::binding::{
    HostConstant, Interface, ProgramStage, SamplerUse, UserData, UserSource, ViewKind, ViewUse,
};
use crate::descriptor::{SamplerWords, Wrap, decode_sampler, encode_sampler};
use crate::shader::{Refusal, ShaderCode, ShaderTranslator, Translated};

/// A compute program that binds by the contract: writes a constant
/// through a view of the title's heap, and the constant plus one through
/// the page table at a root address.
pub(crate) const BIND_PROGRAM: &[u8] = b"a compute program that binds by the contract";

/// A vertex program drawing one triangle over the whole target.
pub(crate) const FULL_SCREEN: &[u8] = b"a vertex program that covers the target";

/// A mesh program of one triangle over the whole target, in one group
/// of one thread.
pub(crate) const MESH_FULL_SCREEN: &[u8] = b"a mesh program that covers the target";

/// A pixel program writing the colour in its first user-data dword.
pub(crate) const FLAT_COLOUR: &[u8] = b"a pixel program of one colour";

/// A compute program sampling the texture of view 0 of its table with
/// each of its [`FIXED_SAMPLERS`], from the fixed-sampler table, at
/// [`FIXED_SAMPLES`]; it stores each texel's RGBA8 bytes as a word through
/// the raw view 1.
pub(crate) const FIXED_SAMPLER_PROGRAM: &[u8] = b"a compute program of fixed samplers";

/// A compute program writing a typed view: element `i` of view 2 of its
/// table is `(y, x, w / 2, 1)` of element `i` of view 0, both typed and
/// so both unordered access views; four threads.
pub(crate) const TYPED_WRITE_PROGRAM: &[u8] = b"a compute program writing a typed view";

/// A compute program reading a typed view: the bits of `y` of element `i`
/// of view 0 go to word `i` of the raw view 1; four threads.
pub(crate) const TYPED_READ_PROGRAM: &[u8] = b"a compute program reading a typed view";

/// A compute program sampling the texture of view 0 of its view table at
/// [`FIXED_SAMPLES`]`[0]` with the sampler its code picks from its sampler
/// table, at the index in root constant 2: a sampler read at a computed
/// index. It stores the texel's RGBA8 bytes as a word through the raw view
/// 1, or [`UNMADE_SAMPLER`] when the sampler's slot is not made.
pub(crate) const COMPUTED_SAMPLER_PROGRAM: &[u8] = b"a compute program of computed samplers";

/// What [`COMPUTED_SAMPLER_PROGRAM`] stores when its sampler is not made.
pub(crate) const UNMADE_SAMPLER: u32 = 0xDEAD;

/// The texture [`FIXED_SAMPLER_PROGRAM`] samples is this wide and high.
pub(crate) const SAMPLED_SIZE: (u32, u32) = (64, 32);

/// The texel each sample of [`FIXED_SAMPLER_PROGRAM`] reads, by the
/// addressing of its sampler: the HLSL's coordinates step past the edge.
pub(crate) const FIXED_SAMPLES: [(u32, u32); 6] =
    [(5, 3), (63, 3), (58, 3), (10, 7), (0, 0), (20, 9)];

/// The addressing (U, V) of each of the program's fixed samplers, point
/// sampled.
const FIXED_WRAPS: [(Wrap, Wrap); 6] = [
    (Wrap::Repeat, Wrap::Repeat),
    (Wrap::ClampToEdge, Wrap::ClampToEdge),
    (Wrap::Mirror, Wrap::ClampToEdge),
    (Wrap::ClampToEdge, Wrap::Repeat),
    (Wrap::ClampToEdge, Wrap::ClampToEdge),
    (Wrap::Repeat, Wrap::Repeat),
];

/// The console words of [`FIXED_SAMPLER_PROGRAM`]'s fixed samplers, in
/// table order: point sampled, with [`FIXED_WRAPS`].
pub(crate) fn fixed_sampler_words() -> [SamplerWords; 6] {
    FIXED_WRAPS.map(|(u, v)| {
        let mut sampler = decode_sampler(&[0; 4]);
        sampler.wrap = [u, v, Wrap::Repeat];
        encode_sampler(&sampler).expect("a plain sampler encodes")
    })
}

const BIND_HLSL: &str = r"
cbuffer UserData : register(b0) { uint4 u[8]; };
StructuredBuffer<uint> ViewSlots : register(t0, space1);
StructuredBuffer<uint> WrittenSlots : register(t5, space1);
StructuredBuffer<uint2> Pages : register(t2, space1);
cbuffer Host : register(b1, space1) { uint4 h[2]; };
[numthreads(1, 1, 1)]
void main() {
    RWByteAddressBuffer view = ResourceDescriptorHeap[WrittenSlots[u[0].x]];
    view.Store(0, u[0].y);
    uint64_t address = (uint64_t(u[0].w) << 32) | u[0].z;
    uint64_t base = (uint64_t(h[0].y) << 32) | h[0].x;
    uint2 page = Pages[u[0].w == 0 ? u[0].z >> 16 : 0x10000 + uint((address - base) >> 16)];
    RWByteAddressBuffer memory = ResourceDescriptorHeap[page.x];
    memory.Store(page.y + uint(address & 0xffff), u[0].y + 1);
}
";

const VERTEX_HLSL: &str = r"
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
";

const MESH_HLSL: &str = r#"
struct Vertex { float4 position : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices Vertex corners[3], out indices uint3 triangles[1]) {
    SetMeshOutputCounts(3, 1);
    corners[0].position = float4(-1, 1, 0, 1);
    corners[1].position = float4(3, 1, 0, 1);
    corners[2].position = float4(-1, -3, 0, 1);
    triangles[0] = uint3(0, 1, 2);
}
"#;

const PIXEL_HLSL: &str = r"
cbuffer UserData : register(b0) { uint4 u[8]; };
float4 main() : SV_Target {
    uint c = u[0].x;
    return float4(c & 0xff, (c >> 8) & 0xff, (c >> 16) & 0xff, c >> 24) / 255.0;
}
";

const FIXED_SAMPLER_HLSL: &str = r"
cbuffer UserData : register(b0) { uint4 u[8]; };
StructuredBuffer<uint> ViewSlots : register(t0, space1);
StructuredBuffer<uint> WrittenSlots : register(t5, space1);
StructuredBuffer<uint> FixedSamplers : register(t4, space1);
static const float2 UV[6] = {
    float2(1.0 + 5.5 / 64.0, 3.5 / 32.0),
    float2(1.0 + 5.5 / 64.0, 3.5 / 32.0),
    float2(1.0 + 5.5 / 64.0, 3.5 / 32.0),
    float2(10.5 / 64.0, 1.0 + 7.5 / 32.0),
    float2(-0.5, -0.5),
    float2(20.5 / 64.0, 9.5 / 32.0),
};
[numthreads(1, 1, 1)]
void main() {
    Texture2D<float4> tex = ResourceDescriptorHeap[ViewSlots[u[0].x]];
    RWByteAddressBuffer result = ResourceDescriptorHeap[WrittenSlots[u[0].x + 1]];
    [unroll] for (uint k = 0; k < 6; k++) {
        SamplerState s = SamplerDescriptorHeap[FixedSamplers[k]];
        uint4 c = uint4(round(tex.SampleLevel(s, UV[k], 0) * 255.0));
        result.Store(k * 4, c.x | c.y << 8 | c.z << 16 | c.w << 24);
    }
}
";

const COMPUTED_SAMPLER_HLSL: &str = r"
cbuffer UserData : register(b0) { uint4 u[8]; };
StructuredBuffer<uint> ViewSlots : register(t0, space1);
StructuredBuffer<uint> SamplerSlots : register(t1, space1);
StructuredBuffer<uint> WrittenSlots : register(t5, space1);
[numthreads(1, 1, 1)]
void main() {
    Texture2D<float4> tex = ResourceDescriptorHeap[ViewSlots[u[0].x]];
    RWByteAddressBuffer result = ResourceDescriptorHeap[WrittenSlots[u[0].x + 1]];
    uint slot = SamplerSlots[u[0].y + u[0].z];
    if (slot == 0xFFFFFFFF) {
        result.Store(0, 0xDEAD);
        return;
    }
    SamplerState s = SamplerDescriptorHeap[slot];
    uint4 c = uint4(round(tex.SampleLevel(s, float2(1.0 + 5.5 / 64.0, 3.5 / 32.0), 0) * 255.0));
    result.Store(0, c.x | c.y << 8 | c.z << 16 | c.w << 24);
}
";

const TYPED_WRITE_HLSL: &str = r"
cbuffer UserData : register(b0) { uint4 u[8]; };
StructuredBuffer<uint> ViewSlots : register(t0, space1);
StructuredBuffer<uint> WrittenSlots : register(t5, space1);
[numthreads(4, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    RWBuffer<float4> src = ResourceDescriptorHeap[WrittenSlots[u[0].x]];
    RWBuffer<float4> dst = ResourceDescriptorHeap[WrittenSlots[u[0].x + 2]];
    float4 v = src[i];
    dst[i] = float4(v.y, v.x, v.w * 0.5, 1.0);
}
";

const TYPED_READ_HLSL: &str = r"
cbuffer UserData : register(b0) { uint4 u[8]; };
StructuredBuffer<uint> ViewSlots : register(t0, space1);
StructuredBuffer<uint> WrittenSlots : register(t5, space1);
[numthreads(4, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    Buffer<float4> src = ResourceDescriptorHeap[ViewSlots[u[0].x]];
    RWByteAddressBuffer result = ResourceDescriptorHeap[WrittenSlots[u[0].x + 1]];
    result.Store(i * 4, asuint(src[i].y));
}
";

/// The newest Windows SDK's `dxc.exe`, if there is one.
fn dxc() -> Option<PathBuf> {
    let bin = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut kits: Vec<PathBuf> = std::fs::read_dir(&bin)
        .ok()?
        .flatten()
        .map(|e| e.path().join(r"x64\dxc.exe"))
        .filter(|p| p.is_file())
        .collect();
    kits.sort();
    kits.pop()
}

/// `source` compiled with `dxc` for `profile`, signed.
fn compile(dxc: &PathBuf, source: &str, profile: &str) -> Option<Vec<u8>> {
    let dir = tempfile::tempdir().ok()?;
    let hlsl = dir.path().join("program.hlsl");
    let out = dir.path().join("program.cso");
    std::fs::write(&hlsl, source).ok()?;
    let status = std::process::Command::new(dxc)
        .args(["-T", profile, "-E", "main", "-Fo"])
        .arg(&out)
        .arg(&hlsl)
        .status()
        .ok()?;
    status.success().then(|| std::fs::read(&out).ok()).flatten()
}

/// One user-data dword.
fn data(dword: u8, source: UserSource) -> UserData {
    UserData { dword, source }
}

/// What [`BIND_PROGRAM`] declares.
fn bind_interface() -> Interface {
    let mut interface = empty(ProgramStage::Compute, 1);
    interface.user_data = vec![
        data(
            0,
            UserSource::TableBase {
                parameter: 0,
                samplers: false,
            },
        ),
        data(
            1,
            UserSource::Constant {
                parameter: 1,
                offset: 0,
            },
        ),
        data(
            2,
            UserSource::Address {
                parameter: 2,
                high: false,
            },
        ),
        data(
            3,
            UserSource::Address {
                parameter: 2,
                high: true,
            },
        ),
    ];
    interface.views = vec![ViewUse {
        table_dword: 0,
        index: Some(0),
        kind: ViewKind::Raw,
        writes: true,
    }];
    interface.view_slots = interface.views.iter().any(|v| !v.unordered());
    interface.written_view_slots = interface.views.iter().any(ViewUse::unordered);
    interface.page_table = true;
    interface.host_constants = vec![
        (0, HostConstant::PageBaseLow),
        (1, HostConstant::PageBaseHigh),
    ];
    interface
}

/// A compute interface whose user-data dword 0 is the base of view table
/// 0, reading `views` (kind, index, written) from it.
fn table_interface(hash: u64, views: &[(ViewKind, u32, bool)]) -> Interface {
    let mut interface = empty(ProgramStage::Compute, hash);
    interface.threads = [4, 1, 1];
    interface.user_data = vec![data(
        0,
        UserSource::TableBase {
            parameter: 0,
            samplers: false,
        },
    )];
    interface.views = views
        .iter()
        .map(|&(kind, index, writes)| ViewUse {
            table_dword: 0,
            index: Some(index),
            kind,
            writes,
        })
        .collect();
    interface.view_slots = interface.views.iter().any(|v| !v.unordered());
    interface.written_view_slots = interface.views.iter().any(ViewUse::unordered);
    interface
}

/// What [`FIXED_SAMPLER_PROGRAM`] declares: more fixed samplers than the
/// host constants hold, all in its fixed-sampler table.
fn fixed_sampler_interface() -> Interface {
    let texture = ViewKind::Texture(TextureDim::D2);
    let mut interface = table_interface(4, &[(texture, 0, false), (ViewKind::Raw, 1, true)]);
    interface.threads = [1, 1, 1];
    interface.fixed_samplers = fixed_sampler_words().to_vec();
    interface
}

/// What [`COMPUTED_SAMPLER_PROGRAM`] declares: view table 0 in dword 0,
/// sampler table 1 in dword 1 read at a computed index, root constant 2 in
/// dword 2.
fn computed_sampler_interface() -> Interface {
    let texture = ViewKind::Texture(TextureDim::D2);
    let mut interface = table_interface(7, &[(texture, 0, false), (ViewKind::Raw, 1, true)]);
    interface.threads = [1, 1, 1];
    let sampler_table = UserSource::TableBase {
        parameter: 1,
        samplers: true,
    };
    let index = UserSource::Constant {
        parameter: 2,
        offset: 0,
    };
    interface
        .user_data
        .extend([data(1, sampler_table), data(2, index)]);
    interface.samplers = vec![SamplerUse {
        table_dword: 1,
        index: None,
    }];
    interface.sampler_slots = true;
    interface
}

/// What [`FLAT_COLOUR`] declares: root constants 0's first dword.
fn colour_interface() -> Interface {
    let mut interface = empty(ProgramStage::Pixel, 3);
    interface.user_data = vec![data(
        0,
        UserSource::Constant {
            parameter: 0,
            offset: 0,
        },
    )];
    interface
}

/// What [`MESH_FULL_SCREEN`] declares: one thread, three vertices, one
/// triangle.
fn mesh_interface() -> Interface {
    let mut interface = empty(ProgramStage::Mesh, 8);
    interface.mesh = Some(vi_shader::hlsl::MeshLimits {
        vertices: 3,
        primitives: 1,
        topology: 2,
    });
    interface
}

/// Translates the containers above, and raw program records with the
/// HLSL translator; refuses the rest.
struct TestTranslator {
    programs: Vec<(&'static [u8], Translated)>,
}

impl ShaderTranslator for TestTranslator {
    fn translate(&self, code: &ShaderCode<'_>) -> Result<Translated, Refusal> {
        if vi_shader::container::raw::Record::is_record(code.bytes) {
            return crate::HlslTranslator.translate(code);
        }
        self.programs
            .iter()
            .find(|(bytes, _)| *bytes == code.bytes)
            .map(|(_, t)| t.clone())
            .ok_or(Refusal::NoTranslator)
    }
}

/// Every program, compiled.
fn programs() -> Option<Vec<(&'static [u8], Translated)>> {
    let dxc = dxc()?;
    let made = |source, profile, interface| {
        compile(&dxc, source, profile).map(|dxil| Translated { dxil, interface })
    };
    Some(vec![
        (BIND_PROGRAM, made(BIND_HLSL, "cs_6_6", bind_interface())?),
        (
            FULL_SCREEN,
            made(VERTEX_HLSL, "vs_6_6", empty(ProgramStage::Vertex, 2))?,
        ),
        (FLAT_COLOUR, made(PIXEL_HLSL, "ps_6_6", colour_interface())?),
        (
            MESH_FULL_SCREEN,
            made(MESH_HLSL, "ms_6_6", mesh_interface())?,
        ),
        (
            FIXED_SAMPLER_PROGRAM,
            made(FIXED_SAMPLER_HLSL, "cs_6_6", fixed_sampler_interface())?,
        ),
        (
            COMPUTED_SAMPLER_PROGRAM,
            made(
                COMPUTED_SAMPLER_HLSL,
                "cs_6_6",
                computed_sampler_interface(),
            )?,
        ),
        (
            TYPED_WRITE_PROGRAM,
            made(
                TYPED_WRITE_HLSL,
                "cs_6_6",
                // In a program that writes a typed view, every typed view
                // is written, as the translator marks them.
                table_interface(5, &[(ViewKind::Typed, 0, true), (ViewKind::Typed, 2, true)]),
            )?,
        ),
        (
            TYPED_READ_PROGRAM,
            made(
                TYPED_READ_HLSL,
                "cs_6_6",
                table_interface(6, &[(ViewKind::Typed, 0, false), (ViewKind::Raw, 1, true)]),
            )?,
        ),
    ])
}

/// Installs the test translator once; false without DXC.
pub(crate) fn installed() -> bool {
    static INSTALLED: OnceLock<bool> = OnceLock::new();
    *INSTALLED.get_or_init(|| {
        let Some(programs) = programs() else {
            eprintln!("skipped: no Windows SDK dxc.exe compiled the test programs");
            return false;
        };
        crate::xbox::install_translator(Box::new(TestTranslator { programs })).is_ok()
    })
}
