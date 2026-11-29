//! The counter line: every [`COUNTER_INTERVAL_MS`], at a submission,
//! what the device's pools hold (descriptor slots, title resources and
//! the released ones kept for the GPU, the page table's views, staging
//! buffers, user-data ring blocks, what became of title textures' host
//! textures), the process's commit and the
//! adapter's local video memory in use, so a long run shows whether they
//! stay flat (`docs/coding-standard.md`, "Counters prove it").
//!
//! The adapter is found once, from the device's LUID; without it (an
//! older DXGI) the video memory reads 0. Nothing here allocates: the
//! queries fill structures on the stack.

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory4,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::xbox::gpu::GpuDiagnostics;

/// How often the counter line is logged.
pub(crate) const COUNTER_INTERVAL_MS: u64 = 10_000;

/// The counter line's clock and the adapter it reads.
#[derive(Debug)]
pub(crate) struct CounterLine {
    line: RateLimited,
    adapter: Option<IDXGIAdapter3>,
}

impl CounterLine {
    /// The line for `device`'s adapter.
    pub(crate) fn new(device: &ID3D12Device) -> Self {
        Self {
            line: RateLimited::with_interval_ms("what the GPU pools hold", COUNTER_INTERVAL_MS),
            adapter: adapter_of(device),
        }
    }

    /// Whether a line is due now.
    pub(crate) fn due(&self) -> bool {
        self.line.tick().is_some()
    }

    /// Logs `held`, with the process's commit and the adapter's memory.
    pub(crate) fn log(&self, held: &GpuDiagnostics) {
        let video = self.adapter.as_ref().map_or(0, local_video_bytes);
        let mib = |bytes: u64| bytes >> 20;
        let views = held.views;
        tracing::info!(
            commit_mib = mib(private_bytes()),
            gpu_local_mib = mib(video),
            view_slots = views.live,
            view_slots_retiring = views.retiring,
            sampler_slots = held.samplers.live,
            sampler_slots_retiring = held.samplers.retiring,
            fixed_view_slots = held.fixed_views,
            resources = held.resources,
            released_kept = held.kept_for_gpu,
            page_views = held.page_views.0,
            page_views_kept = held.page_views.1,
            paged_homes = held.paged_homes,
            slot_tables_kept = held.dying_tables,
            kept_for_lists = held.staging,
            staging_chunks = held.uploads[0].in_use,
            staging_chunks_peak = held.uploads[0].peak,
            rows_chunks = held.uploads[1].in_use,
            rows_chunks_peak = held.uploads[1].peak,
            upload_chunks_ceiling = crate::texture::upload_pool::POOL_CHUNKS,
            uploads_put_off = held.uploads[0].put_off + held.uploads[1].put_off,
            uploads_too_large = held.uploads[0].too_large,
            textures_exact = held.textures.exact,
            textures_wider = held.textures.wider,
            textures_fewer_uses = held.textures.fewer_uses,
            textures_refused = held.textures.refused,
            textures_twinned = held.textures.twinned,
            twins_made = held.textures.twins_made,
            ring_blocks = held.ring_blocks.0,
            vertex_table_blocks = held.vertex_table_blocks.0,
            indirect_draw_blocks = held.indirect_draw_blocks.0,
            lists_in_flight = held.lists.in_flight,
            lists_recording = held.lists.recording,
            "{}",
            self.line.message()
        );
    }
}

/// The DXGI adapter `device` was made on.
pub(crate) fn adapter_of(device: &ID3D12Device) -> Option<IDXGIAdapter3> {
    // SAFETY: a plain query of a live device.
    let luid = unsafe { device.GetAdapterLuid() };
    // SAFETY: creates a DXGI factory; no preconditions.
    let factory: IDXGIFactory4 =
        unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.ok()?;
    // SAFETY: looks an adapter up by the LUID a live device gave.
    unsafe { factory.EnumAdapterByLuid::<IDXGIAdapter3>(luid) }.ok()
}

/// The adapter's local video memory this process uses.
fn local_video_bytes(adapter: &IDXGIAdapter3) -> u64 {
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: fills `info` for node 0 of a live adapter.
    let queried =
        unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &raw mut info) };
    queried.map_or(0, |()| info.CurrentUsage)
}

/// The process's private bytes (its commit).
pub(crate) fn private_bytes() -> u64 {
    let mut counters = PROCESS_MEMORY_COUNTERS_EX {
        cb: u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS_EX>()).unwrap_or(0),
        ..Default::default()
    };
    // SAFETY: returns a constant pseudo-handle; no preconditions.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: this process, and a structure of the size given, which
    // begins as the plain counters do; on failure it stays zero.
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            process,
            (&raw mut counters).cast::<PROCESS_MEMORY_COUNTERS>(),
            counters.cb,
        )
    };
    if ok == 0 {
        return 0;
    }
    u64::try_from(counters.PrivateUsage).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_process_has_commit_and_the_adapter_reports_its_memory() {
        assert!(private_bytes() > 0);
        let Ok(host) = crate::HostDevice::new(crate::AdapterChoice::Hardware) else {
            return;
        };
        let line = CounterLine::new(host.device());
        assert!(line.adapter.is_some(), "the device's adapter is found");
        assert!(line.due(), "the first line is due at once");
        assert!(!line.due(), "the next one waits");
    }
}
