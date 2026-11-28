//! A translated program bound by the contract end to end, on the real GPU
//! (WARP when there is none): the title's root arguments and descriptor
//! heap reach the program as user data, a view through the view slot
//! table, and title memory through the page table. The program is HLSL of
//! our own, compiled with the Windows SDK's DXC; the test skips without
//! one (or without a device).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{ID3D12DescriptorHeap, ID3D12PipelineState};
use windows::core::GUID;

use crate::binding::{HostConstant, Interface, UserData, UserSource, ViewKind, ViewUse};
use crate::shader::{Refusal, ShaderCode, ShaderTranslator, Stage, Translated};
use crate::xbox::object::{Hresult, S_OK, This};
use crate::xbox::pipeline::{Bytecode, ComputeHead};
use crate::xbox::resource::tests::{committed_buffer, title_bytes, wait_fence};
use crate::xbox::testing::{Status, device, iid, method, release, serial};

/// The title shader container the test translator knows.
pub(crate) const BIND_PROGRAM: &[u8] = b"a compute program that binds by the contract";

/// The program: writes a constant through a view of the title's heap,
/// and the constant plus one through the page table at a root address.
const HLSL: &str = r"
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

/// The program compiled with `dxc`, signed.
fn compile(dxc: &PathBuf) -> Option<Vec<u8>> {
    let dir = tempfile::tempdir().ok()?;
    let source = dir.path().join("bind.hlsl");
    let out = dir.path().join("bind.cso");
    std::fs::write(&source, HLSL).ok()?;
    let status = std::process::Command::new(dxc)
        .args(["-T", "cs_6_6", "-E", "main", "-Fo"])
        .arg(&out)
        .arg(&source)
        .status()
        .ok()?;
    status.success().then(|| std::fs::read(&out).ok()).flatten()
}

/// What the program declares.
fn interface() -> Interface {
    let mut interface = Interface::new(Stage::Compute, 1);
    let data = |dword, source| UserData { dword, source };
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
        index: 0,
        kind: ViewKind::Raw,
        writes: true,
    }];
    interface.view_slots = true;
    interface.page_table = true;
    interface.host_constants = vec![HostConstant::PageBaseLow, HostConstant::PageBaseHigh];
    interface
}

/// Translates [`BIND_PROGRAM`] to the compiled program; refuses the rest.
struct TestTranslator {
    dxil: Vec<u8>,
}

impl ShaderTranslator for TestTranslator {
    fn translate(&self, code: &ShaderCode<'_>) -> Result<Translated, Refusal> {
        if code.bytes != BIND_PROGRAM {
            return Err(Refusal::NoTranslator);
        }
        Ok(Translated {
            dxil: self.dxil.clone(),
            interface: interface(),
        })
    }
}

/// Installs the test translator once; false without DXC.
fn installed() -> bool {
    static INSTALLED: OnceLock<bool> = OnceLock::new();
    *INSTALLED.get_or_init(|| {
        let Some(dxil) = dxc().and_then(|d| compile(&d)) else {
            eprintln!("skipped: no Windows SDK dxc.exe compiled the program");
            return false;
        };
        crate::xbox::install_translator(Box::new(TestTranslator { dxil })).is_ok()
    })
}

type CreateCompute =
    extern "system" fn(This, *const ComputeHead, *const GUID, *mut This) -> Hresult;
type CreateHeap = extern "system" fn(This, *const [u32; 4], *const GUID, *mut This) -> Hresult;
type Start = extern "system" fn(This) -> u64;
type CreateUav = extern "system" fn(This, This, This, *const [u32; 10], u64);
type SetHeaps = extern "system" fn(This, u32, *const This);
type SetPipeline = extern "system" fn(This, This);
type SetTable = extern "system" fn(This, u32, u64);
type SetConstant = extern "system" fn(This, u32, u32, u32);
type SetAddress = extern "system" fn(This, u32, u64);
type Dispatch = extern "system" fn(This, u32, u32, u32);
type Execute = extern "system" fn(This, u32, *const This);
type Signal = extern "system" fn(This, This, u64) -> Hresult;

/// The pipeline of [`BIND_PROGRAM`] on `device`.
fn pipeline(device: This) -> This {
    let desc = ComputeHead::new(Bytecode::of(BIND_PROGRAM));
    let mut out = core::ptr::null_mut();
    let create = method::<CreateCompute>(device, 0x58);
    assert_eq!(
        create(
            device,
            &raw const desc,
            &iid::<ID3D12PipelineState>(),
            &raw mut out
        ),
        S_OK
    );
    out
}

/// A shader-visible view heap of 16 descriptors on `device`, and its start.
fn view_heap(device: This) -> (This, u64) {
    let desc = [0u32, 16, 1, 0];
    let mut heap = core::ptr::null_mut();
    let create = method::<CreateHeap>(device, 0x70);
    let made = create(
        device,
        &raw const desc,
        &iid::<ID3D12DescriptorHeap>(),
        &raw mut heap,
    );
    assert_eq!(made, S_OK);
    (heap, method::<Start>(heap, 0x50)(heap))
}

/// Waits, at most ten seconds, until the pipeline at `this` is ready.
fn ready(this: This) {
    let deadline = Instant::now() + Duration::from_secs(10);
    // SAFETY: a live pipeline of the test's.
    while unsafe { crate::xbox::pipeline::request(this) }.is_err() {
        assert!(Instant::now() < deadline, "the pipeline was made");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn a_program_reads_root_arguments_views_and_title_memory_by_the_contract() {
    let _serial = serial();
    if !installed() {
        return;
    }
    let Some(device) = device() else {
        return;
    };
    let (viewed, written) = (committed_buffer(device, 256), committed_buffer(device, 256));
    // SAFETY: live resources of the test's.
    let viewed_at = unsafe { crate::xbox::resource::resource(viewed) }.address();
    // SAFETY: as above.
    let written_at = unsafe { crate::xbox::resource::resource(written) }.address();
    title_bytes(viewed_at, 256).fill(0);
    title_bytes(written_at, 256).fill(0);
    let (heap, start) = view_heap(device);
    let raw_view = [39u32, 1, 0, 0, 64, 0, 0, 0, 1, 0];
    let create_uav = method::<CreateUav>(device, 0x98);
    create_uav(
        device,
        viewed,
        core::ptr::null_mut(),
        &raw const raw_view,
        start + 2 * 32,
    );
    let pipeline = pipeline(device);
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    let record = || {
        method::<SetHeaps>(list, 0x100)(list, 1, &raw const heap);
        method::<SetPipeline>(list, 0xc8)(list, pipeline);
        method::<SetTable>(list, 0x118)(list, 0, start + 2 * 32);
        method::<SetConstant>(list, 0x128)(list, 1, 0x00C0_FFEE, 0);
        method::<SetAddress>(list, 0x168)(list, 2, written_at + 16);
        method::<Dispatch>(list, 0x70)(list, 1, 1, 1);
    };
    record();
    ready(pipeline);
    record();
    assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
    method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
    assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
    wait_fence(fence, 1);
    let word = |at: u64| u32::from_le_bytes(title_bytes(at, 4).try_into().unwrap());
    assert_eq!(word(viewed_at), 0x00C0_FFEE, "through the view slot table");
    assert_eq!(word(written_at + 16), 0x00C0_FFEF, "through the page table");
    assert_eq!(word(written_at), 0, "nothing else written");
    for object in [
        list, allocator, queue, fence, pipeline, heap, viewed, written,
    ] {
        release(object, 1);
    }
    release(device, 1);
}
