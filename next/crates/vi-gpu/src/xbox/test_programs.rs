//! Translated programs for the tests: HLSL of our own, compiled with the
//! Windows SDK's DXC, served by a test translator for title shader
//! containers the tests name ([`installed`]). Tests that need them skip
//! when no DXC is found.

use std::path::PathBuf;
use std::sync::OnceLock;

use crate::binding::interface::empty;
use crate::binding::{
    HostConstant, Interface, ProgramStage, UserData, UserSource, ViewKind, ViewUse,
};
use crate::shader::{Refusal, ShaderCode, ShaderTranslator, Translated};

/// A compute program that binds by the contract: writes a constant
/// through a view of the title's heap, and the constant plus one through
/// the page table at a root address.
pub(crate) const BIND_PROGRAM: &[u8] = b"a compute program that binds by the contract";

/// A vertex program drawing one triangle over the whole target.
pub(crate) const FULL_SCREEN: &[u8] = b"a vertex program that covers the target";

/// A pixel program writing the colour in its first user-data dword.
pub(crate) const FLAT_COLOUR: &[u8] = b"a pixel program of one colour";

const BIND_HLSL: &str = r"
cbuffer UserData : register(b0) { uint4 u[8]; };
StructuredBuffer<uint> ViewSlots : register(t0, space1);
StructuredBuffer<uint2> Pages : register(t2, space1);
cbuffer Host : register(b1, space1) { uint4 h[2]; };
[numthreads(1, 1, 1)]
void main() {
    RWByteAddressBuffer view = ResourceDescriptorHeap[ViewSlots[u[0].x]];
    view.Store(0, u[0].y);
    uint64_t address = (uint64_t(u[0].w) << 32) | u[0].z;
    uint64_t base = (uint64_t(h[0].y) << 32) | h[0].x;
    uint2 page = Pages[uint((address - base) >> 16)];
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

const PIXEL_HLSL: &str = r"
cbuffer UserData : register(b0) { uint4 u[8]; };
float4 main() : SV_Target {
    uint c = u[0].x;
    return float4(c & 0xff, (c >> 8) & 0xff, (c >> 16) & 0xff, c >> 24) / 255.0;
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
    interface.view_slots = true;
    interface.page_table = true;
    interface.host_constants = vec![
        (0, HostConstant::PageBaseLow),
        (1, HostConstant::PageBaseHigh),
    ];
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

/// Translates the containers above; refuses the rest.
struct TestTranslator {
    programs: Vec<(&'static [u8], Translated)>,
}

impl ShaderTranslator for TestTranslator {
    fn translate(&self, code: &ShaderCode<'_>) -> Result<Translated, Refusal> {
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
