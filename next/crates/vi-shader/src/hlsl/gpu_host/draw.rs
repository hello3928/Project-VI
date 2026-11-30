//! Draws on the test host: a vertex and a pixel program over an 8x8
//! viewport with no render target, the pixel program writing title memory
//! (heap slot 0). For what only a raster stage has: helper lanes.

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::{
    D3D_SHADER_MODEL, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_CULL_MODE_NONE, D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_SHADER_MODEL,
    D3D12_FILL_MODE_SOLID, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RASTERIZER_DESC, D3D12_SHADER_BYTECODE,
    D3D12_VIEWPORT, ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12PipelineState,
};
use windows::core::Interface;

use super::{
    D3D12_FENCE_FLAG_NONE, DEADLINE, DXGI_SAMPLE_DESC, Duration, Host, HostResult, Instant, call,
};

impl Host {
    /// The highest shader model the device runs through the runtime this
    /// process loads, up to `ask` (a lower one is asked for where the
    /// runtime does not know `ask`).
    pub fn shader_model(&self, ask: D3D_SHADER_MODEL) -> HostResult<D3D_SHADER_MODEL> {
        let size =
            u32::try_from(std::mem::size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>()).unwrap_or(0);
        let mut model = ask.0;
        // The models between 6.0 (0x60) and the one asked for.
        while model >= 0x60 {
            let mut data = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL(model),
            };
            // SAFETY: `data` is the structure the feature names, of `size` bytes.
            let r = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut data).cast(),
                    size,
                )
            };
            if r.is_ok() {
                return Ok(data.HighestShaderModel);
            }
            model -= 1;
        }
        Err("no shader model".into())
    }

    fn draw_pipeline(&self, vs: &[u8], ps: &[u8]) -> HostResult<ID3D12PipelineState> {
        let bytecode = |b: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: b.as_ptr().cast(),
            BytecodeLength: b.len(),
        };
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(self.root.clone())),
            VS: bytecode(vs),
            PS: bytecode(ps),
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                ..D3D12_RASTERIZER_DESC::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..D3D12_GRAPHICS_PIPELINE_STATE_DESC::default()
        };
        // SAFETY: the description points at `vs` and `ps`, which outlive
        // the call; every other pointer in it is null.
        let made: windows::core::Result<ID3D12PipelineState> =
            unsafe { self.device.CreateGraphicsPipelineState(&raw const desc) };
        // The description's reference to the root signature is released here.
        drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
        call("CreateGraphicsPipelineState", made)
    }

    /// Draws `vertices` vertices of `vs` and `ps` with the ABI's bindings,
    /// `user` data and title memory `memory`, read back after the draw.
    pub fn draw(
        &mut self,
        vs: &[u8],
        ps: &[u8],
        (user, memory): (&[u32], &mut [u32]),
        vertices: u32,
    ) -> HostResult<()> {
        let pso = self.draw_pipeline(vs, ps)?;
        Host::access(&self.memory, memory, true)?;
        self.fill_tables(&super::Bindings::default())?;
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..D3D12_COMMAND_QUEUE_DESC::default()
        };
        // SAFETY: a valid queue description.
        let queue: ID3D12CommandQueue = call("CreateCommandQueue", unsafe {
            self.device.CreateCommandQueue(&raw const desc)
        })?;
        // SAFETY: a direct allocator for the direct queue.
        let allocator: ID3D12CommandAllocator = call("CreateCommandAllocator", unsafe {
            self.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        })?;
        // SAFETY: the allocator is of the list's type.
        let list: ID3D12GraphicsCommandList = call("CreateCommandList", unsafe {
            self.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pso)
        })?;
        self.record_draw(&list, user, vertices)?;
        let fence = call("CreateFence", {
            // SAFETY: no preconditions.
            unsafe {
                self.device
                    .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
            }
        })?;
        let cast: ID3D12CommandList = call("cast", list.cast())?;
        // SAFETY: a closed list of the queue's type.
        unsafe { queue.ExecuteCommandLists(&[Some(cast)]) };
        // SAFETY: the fence is live.
        call("Signal", unsafe { queue.Signal(&fence, 1) })?;
        let started = Instant::now();
        // SAFETY: reading the fence's value has no preconditions.
        while unsafe { fence.GetCompletedValue() } < 1 {
            if started.elapsed() > DEADLINE {
                return Err("the draw did not finish".into());
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Host::access(&self.memory, memory, false)
    }

    fn record_draw(
        &self,
        list: &ID3D12GraphicsCommandList,
        user: &[u32],
        vertices: u32,
    ) -> HostResult<()> {
        let viewport = D3D12_VIEWPORT {
            Width: 8.0,
            Height: 8.0,
            MaxDepth: 1.0,
            ..D3D12_VIEWPORT::default()
        };
        let scissor = RECT {
            left: 0,
            top: 0,
            right: 8,
            bottom: 8,
        };
        // SAFETY: a shader-visible heap.
        unsafe { list.SetDescriptorHeaps(&[Some(self.heap.clone())]) };
        // SAFETY: the root signature the pipeline was made with.
        unsafe { list.SetGraphicsRootSignature(&self.root) };
        let mut ud = [0u32; 32];
        for (d, s) in ud.iter_mut().zip(user) {
            *d = *s;
        }
        // SAFETY: 32 dwords for the 32-dword parameter 0.
        unsafe { list.SetGraphicsRoot32BitConstants(0, 32, ud.as_ptr().cast(), 0) };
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
            unsafe { list.SetGraphicsRootShaderResourceView(i, va + off) };
        }
        let constants = [0u32; 8];
        // SAFETY: 8 dwords for the 8-dword parameter 7.
        unsafe { list.SetGraphicsRoot32BitConstants(7, 8, constants.as_ptr().cast(), 0) };
        // SAFETY: the list is open; one viewport.
        unsafe { list.RSSetViewports(&[viewport]) };
        // SAFETY: the list is open; one rectangle.
        unsafe { list.RSSetScissorRects(&[scissor]) };
        // SAFETY: the list is open.
        unsafe { list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) };
        // SAFETY: the pipeline and bindings are set.
        unsafe { list.DrawInstanced(vertices, 1, 0, 0) };
        // SAFETY: the list is open.
        call("Close", unsafe { list.Close() })
    }
}
