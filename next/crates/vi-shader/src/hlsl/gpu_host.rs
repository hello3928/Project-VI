//! A D3D12 compute host for tests: binds a translated program exactly as
//! the contract says (`docs/shader-abi.md`): user data as root constants
//! `b0`, the slot tables and page table as root SRVs `t0`-`t5, space1`,
//! host constants `b1, space1`, descriptors through the heap. Title
//! memory is one buffer, mapped by the page table at [`TITLE_BASE`]; heap
//! slot 0 is a raw view of all of it, and [`Host::run_with`] can make slot
//! 1 a raw view of it from a word on and set the host constants.
//!
//! Test code only: the unsafe D3D12 calls are each wrapped in a small
//! function with the reason they are sound. It runs on the first hardware
//! adapter that supports shader model 6.6, else on WARP, else skips.

mod draw;

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::D3D_SHADER_MODEL_6_6;
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_BUFFER_UAV, D3D12_BUFFER_UAV_FLAG_RAW,
    D3D12_CACHED_PIPELINE_STATE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_SHADER_MODEL, D3D12_FENCE_FLAG_NONE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    D3D12_PIPELINE_STATE_FLAG_NONE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_ROOT_CONSTANTS, D3D12_ROOT_DESCRIPTOR_FLAGS, D3D12_ROOT_DESCRIPTOR1,
    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_TYPE_SRV,
    D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_0, D3D12_ROOT_SIGNATURE_DESC1,
    D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
    D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED, D3D12_SHADER_BYTECODE,
    D3D12_SHADER_VISIBILITY_ALL, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0, D3D12CreateDevice,
    D3D12SerializeVersionedRootSignature, ID3D12CommandAllocator, ID3D12CommandList,
    ID3D12CommandQueue, ID3D12DescriptorHeap, ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4,
};
use windows::core::Interface;

/// The title address title memory starts at: page 1.
pub const TITLE_BASE: u32 = 0x1_0000;
/// Bytes of title memory.
pub const TITLE_BYTES: usize = 0x1_0000;
/// The longest a dispatch may take.
const DEADLINE: Duration = Duration::from_secs(10);
/// Pages the page table covers (page 1 is title memory).
const PAGES: usize = 4;
/// Page table entries below 4 GiB; those of the window from its base
/// follow.
const LOW_PAGES: usize = 1 << 16;
/// Pages of the window the tables buffer has room for.
pub const HIGH_PAGES: usize = 16;
/// The words of the tables buffer: the page table's start, then both its
/// parts.
const TABLE_WORDS: usize = 256 + 2 * (LOW_PAGES + HIGH_PAGES);

/// A failure of the host, with the call.
pub type HostResult<T> = Result<T, String>;

fn call<T>(what: &str, r: windows::core::Result<T>) -> HostResult<T> {
    r.map_err(|e| format!("{what}: {}", e.message()))
}

/// What a run binds beyond title memory and user data.
#[derive(Debug, Clone, Default)]
pub struct Bindings {
    /// The host constants (`b1, space1`); dwords 0-1, the page table's
    /// base, are 0, which maps [`TITLE_BASE`] to page 1.
    pub host_constants: [u32; 8],
    /// Written-view slot table entries: title view index, heap slot.
    pub written_slots: Vec<(usize, u32)>,
    /// The first word of title memory heap slot 1 views.
    pub second_view: u32,
    /// Maps title memory at this page of the page table's window (below
    /// [`HIGH_PAGES`]) and at no page below 4 GiB.
    pub high_page: Option<usize>,
}

/// The device and the objects every run reuses.
pub struct Host {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    root: ID3D12RootSignature,
    heap: ID3D12DescriptorHeap,
    memory: ID3D12Resource,
    tables: ID3D12Resource,
    fence_value: u64,
}

/// The process's host, made on first use; `None` without a capable device.
pub fn host() -> Option<&'static Mutex<Host>> {
    static HOST: OnceLock<Option<Mutex<Host>>> = OnceLock::new();
    HOST.get_or_init(|| match Host::new() {
        Ok(h) => Some(Mutex::new(h)),
        Err(e) => {
            eprintln!("no D3D12 compute host: {e}");
            None
        }
    })
    .as_ref()
}

fn create_device(warp: bool) -> HostResult<ID3D12Device> {
    let mut device: Option<ID3D12Device> = None;
    if warp {
        // SAFETY: creating a factory has no preconditions.
        let factory: IDXGIFactory4 = call("CreateDXGIFactory2", unsafe {
            CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
        })?;
        // SAFETY: the factory is live; WARP is always enumerable.
        let adapter: windows::Win32::Graphics::Dxgi::IDXGIAdapter =
            call("EnumWarpAdapter", unsafe { factory.EnumWarpAdapter() })?;
        // SAFETY: `device` is a valid out pointer for the call.
        call("D3D12CreateDevice", unsafe {
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &raw mut device)
        })?;
    } else {
        // SAFETY: `device` is a valid out pointer; the default adapter.
        call("D3D12CreateDevice", unsafe {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &raw mut device)
        })?;
    }
    device.ok_or_else(|| "no device".to_owned())
}

fn supports_sm66(device: &ID3D12Device) -> bool {
    let mut data = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    let size = u32::try_from(std::mem::size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>()).unwrap_or(0);
    // SAFETY: `data` is the structure the feature names, of `size` bytes.
    let r = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut data).cast(), size)
    };
    r.is_ok() && data.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0
}

fn buffer(device: &ID3D12Device, bytes: usize) -> HostResult<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: the descriptions are valid for a buffer; `r` is an out pointer.
    let made = unsafe {
        device.CreateCommittedResource(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &raw mut r,
        )
    };
    call("CreateCommittedResource", made)?;
    r.ok_or_else(|| "no buffer".to_owned())
}

/// The ABI's root signature: b0 (32), t0-t5 space1, b1 space1 (8).
fn root_signature(device: &ID3D12Device) -> HostResult<ID3D12RootSignature> {
    let constants = |reg, space, n| D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: reg,
                RegisterSpace: space,
                Num32BitValues: n,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let srv = |reg| D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: reg,
                RegisterSpace: 1,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAGS::default(),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        constants(0, 0, 32),
        srv(0),
        srv(1),
        srv(2),
        srv(3),
        srv(4),
        srv(5),
        constants(1, 1, 8),
    ];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 8,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: `desc` points at `params`, which outlives the call.
    call("D3D12SerializeVersionedRootSignature", unsafe {
        D3D12SerializeVersionedRootSignature(&raw const desc, &raw mut blob, None)
    })?;
    let blob = blob.ok_or_else(|| "no root signature blob".to_owned())?;
    // SAFETY: a live blob's pointer.
    let ptr = unsafe { blob.GetBufferPointer() }.cast::<u8>();
    // SAFETY: a live blob's size.
    let len = unsafe { blob.GetBufferSize() };
    // SAFETY: the pointer and size describe the blob's buffer, which
    // outlives `bytes`.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    // SAFETY: `bytes` is a serialized root signature.
    call("CreateRootSignature", unsafe {
        device.CreateRootSignature(0, bytes)
    })
}

impl Host {
    fn new() -> HostResult<Host> {
        let device = match create_device(false) {
            Ok(d) if supports_sm66(&d) => d,
            _ => {
                eprintln!("no hardware device with shader model 6.6: WARP");
                create_device(true)?
            }
        };
        if !supports_sm66(&device) {
            return Err("no device with shader model 6.6".into());
        }
        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        // SAFETY: a valid queue description.
        let queue: ID3D12CommandQueue = call("CreateCommandQueue", unsafe {
            device.CreateCommandQueue(&raw const queue_desc)
        })?;
        // SAFETY: a compute allocator for the compute queue.
        let allocator: ID3D12CommandAllocator = call("CreateCommandAllocator", unsafe {
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
        })?;
        // SAFETY: the allocator is of the list's type; no initial state.
        let list: ID3D12GraphicsCommandList = call("CreateCommandList", unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
        })?;
        // SAFETY: a new list is open; closing it has no preconditions.
        call("Close", unsafe { list.Close() })?;
        // SAFETY: no preconditions.
        let fence: ID3D12Fence = call("CreateFence", unsafe {
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE)
        })?;
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 4,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: a valid heap description.
        let heap: ID3D12DescriptorHeap = call("CreateDescriptorHeap", unsafe {
            device.CreateDescriptorHeap(&raw const heap_desc)
        })?;
        let memory = buffer(&device, TITLE_BYTES)?;
        let tables = buffer(&device, 4 * TABLE_WORDS)?;
        let root = root_signature(&device)?;
        let host = Host {
            device,
            queue,
            allocator,
            list,
            fence,
            root,
            heap,
            memory,
            tables,
            fence_value: 0,
        };
        host.raw_view(0, 0);
        Ok(host)
    }

    /// Heap slot `slot` (0 or 1): a raw UAV of title memory from word
    /// `first` on.
    fn raw_view(&self, slot: usize, first: u32) {
        let words = u32::try_from(TITLE_BYTES / 4).unwrap_or(0);
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: u64::from(first.min(words)),
                    NumElements: words - first.min(words),
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        assert!(slot < 2, "the heap's slots 0 and 1 hold raw views");
        // SAFETY: the heap is live; a plain query.
        let start = unsafe { self.heap.GetCPUDescriptorHandleForHeapStart() };
        // SAFETY: a plain query of the live device.
        let step = unsafe {
            self.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        };
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + slot * usize::try_from(step).unwrap_or(0),
        };
        // SAFETY: a raw view of a buffer made with unordered access, into
        // a slot the heap holds (it has 4).
        unsafe {
            self.device
                .CreateUnorderedAccessView(&self.memory, None, Some(&raw const desc), at);
        }
    }

    /// Copies `data` into a mapped buffer from its start, or out of it.
    fn access(resource: &ID3D12Resource, data: &mut [u32], write: bool) -> HostResult<()> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: CPU-visible buffers map; `ptr` is an out pointer.
        call("Map", unsafe { resource.Map(0, None, Some(&raw mut ptr)) })?;
        let p = ptr.cast::<u32>();
        if write {
            // SAFETY: the callers keep `data` inside the buffer, which is
            // mapped (and dword-aligned) for the call; no overlap.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
        } else {
            // SAFETY: as above.
            unsafe { std::ptr::copy_nonoverlapping(p, data.as_mut_ptr(), data.len()) };
        }
        // SAFETY: the buffer was mapped above.
        unsafe { resource.Unmap(0, None) };
        Ok(())
    }

    /// Makes a graphics pipeline of vertex program `vs` and pixel program
    /// `ps` (one 8-bit render target, no depth, no input layout) with the
    /// host's root signature: fails where their signatures do not link.
    pub fn graphics_pipeline(&self, vs: &[u8], ps: &[u8]) -> HostResult<()> {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BLEND_DESC, D3D12_COLOR_WRITE_ENABLE_ALL, D3D12_CULL_MODE_NONE,
            D3D12_FILL_MODE_SOLID, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RASTERIZER_DESC,
            D3D12_RENDER_TARGET_BLEND_DESC,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        let bytecode = |b: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: b.as_ptr().cast(),
            BytecodeLength: b.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            RenderTargetWriteMask: u8::try_from(D3D12_COLOR_WRITE_ENABLE_ALL.0).unwrap_or(0xF),
            ..D3D12_RENDER_TARGET_BLEND_DESC::default()
        };
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(self.root.clone())),
            VS: bytecode(vs),
            PS: bytecode(ps),
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..D3D12_RASTERIZER_DESC::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..D3D12_GRAPHICS_PIPELINE_STATE_DESC::default()
        };
        desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        // SAFETY: the description points at `vs` and `ps`, which outlive
        // the call; every other pointer in it is null.
        let made: windows::core::Result<ID3D12PipelineState> =
            unsafe { self.device.CreateGraphicsPipelineState(&raw const desc) };
        // The description's reference to the root signature is released here.
        drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
        call("CreateGraphicsPipelineState", made).map(|_| ())
    }

    fn pipeline(&self, dxil: &[u8]) -> HostResult<ID3D12PipelineState> {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(self.root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            },
            NodeMask: 0,
            CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        // SAFETY: the description points at `dxil`, which outlives the call.
        let made = unsafe { self.device.CreateComputePipelineState(&raw const desc) };
        // The description's reference to the root signature is released here.
        drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
        call("CreateComputePipelineState", made)
    }

    /// Runs `dxil` over `groups` groups with `user` data and title memory
    /// `memory` (read back after the run).
    pub fn run(
        &mut self,
        dxil: &[u8],
        user: &[u32],
        memory: &mut [u32],
        groups: u32,
    ) -> HostResult<()> {
        self.run_with(dxil, user, &Bindings::default(), memory, groups)
    }

    /// [`Host::run`] with `bindings`.
    pub fn run_with(
        &mut self,
        dxil: &[u8],
        user: &[u32],
        bindings: &Bindings,
        memory: &mut [u32],
        groups: u32,
    ) -> HostResult<()> {
        let pso = self.pipeline(dxil)?;
        self.raw_view(1, bindings.second_view);
        Host::access(&self.memory, memory, true)?;
        self.fill_tables(bindings)?;
        self.record(&pso, (user, &bindings.host_constants), groups)?;
        self.submit()?;
        Host::access(&self.memory, memory, false)
    }

    /// The tables: view slots at 0 (slot 0), page table at 1024, strides
    /// at 2048, written-view slots at 3072 (slot 0, or as `bindings` say).
    fn fill_tables(&self, bindings: &Bindings) -> HostResult<()> {
        let words = bindings.high_page.map_or(1024, |_| TABLE_WORDS);
        let mut tables = vec![0u32; words];
        tables[0] = 0;
        for p in 0..PAGES {
            let mapped = p == 1 && bindings.high_page.is_none();
            let (x, y) = if mapped { (0, 0) } else { (u32::MAX, 0) };
            tables[256 + 2 * p] = x;
            tables[256 + 2 * p + 1] = y;
        }
        if let Some(high) = bindings.high_page {
            for p in 0..HIGH_PAGES {
                tables[256 + 2 * p] = u32::MAX;
                tables[256 + 2 * (LOW_PAGES + p)] = if p == high { 0 } else { u32::MAX };
            }
        }
        for &(view, slot) in &bindings.written_slots {
            if let Some(t) = tables.get_mut(768 + view) {
                *t = slot;
            }
        }
        Host::access(&self.tables, &mut tables, true)
    }

    fn record(
        &self,
        pso: &ID3D12PipelineState,
        (user, host): (&[u32], &[u32; 8]),
        groups: u32,
    ) -> HostResult<()> {
        // SAFETY: the previous run finished (`submit` waits), so the
        // allocator and list are free to reuse.
        call("Reset", unsafe { self.allocator.Reset() })?;
        // SAFETY: as above.
        call("Reset", unsafe { self.list.Reset(&self.allocator, pso) })?;
        // SAFETY: a shader-visible heap.
        unsafe { self.list.SetDescriptorHeaps(&[Some(self.heap.clone())]) };
        // SAFETY: the root signature the pipeline was made with.
        unsafe { self.list.SetComputeRootSignature(&self.root) };
        let mut ud = [0u32; 32];
        for (d, s) in ud.iter_mut().zip(user) {
            *d = *s;
        }
        // SAFETY: 32 dwords for the 32-dword parameter 0.
        unsafe {
            self.list
                .SetComputeRoot32BitConstants(0, 32, ud.as_ptr().cast(), 0);
        }
        // SAFETY: the tables buffer lives as long as the host.
        let va = unsafe { self.tables.GetGPUVirtualAddress() };
        for (i, off) in [
            (1u32, 0u64),
            (2, 0),
            (3, 1024),
            (4, 2048),
            (5, 3072),
            (6, 3072),
        ] {
            // SAFETY: root SRVs of the tables buffer at in-bounds offsets.
            unsafe { self.list.SetComputeRootShaderResourceView(i, va + off) };
        }
        // SAFETY: 8 dwords for the 8-dword parameter 7.
        unsafe {
            self.list
                .SetComputeRoot32BitConstants(7, 8, host.as_ptr().cast(), 0);
        }
        // SAFETY: the pipeline and bindings are set.
        unsafe { self.list.Dispatch(groups, 1, 1) };
        // SAFETY: the list is open.
        call("Close", unsafe { self.list.Close() })
    }

    fn submit(&mut self) -> HostResult<()> {
        let list: ID3D12CommandList = call("cast", self.list.cast())?;
        // SAFETY: a closed list of the queue's type.
        unsafe { self.queue.ExecuteCommandLists(&[Some(list)]) };
        self.fence_value += 1;
        // SAFETY: the fence is live.
        call("Signal", unsafe {
            self.queue.Signal(&self.fence, self.fence_value)
        })?;
        let started = Instant::now();
        // SAFETY: reading the fence's value has no preconditions.
        while unsafe { self.fence.GetCompletedValue() } < self.fence_value {
            if started.elapsed() > DEADLINE {
                // SAFETY: as above.
                let removed = unsafe { self.device.GetDeviceRemovedReason() };
                return Err(format!("the dispatch did not finish: {removed:?}"));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    }
}
