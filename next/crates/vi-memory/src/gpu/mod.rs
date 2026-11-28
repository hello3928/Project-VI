//! The GPU side of title memory: a D3D12 device that opens sections as
//! heaps, places buffers in them, and records and submits copies with
//! GPU timestamps. This is what milestone M2 measures; `vi-gpu` builds its
//! command translation on the same heaps.
//!
//! One device has one direct queue, one command list and one fence. A
//! submission is recorded with [`GpuDevice::record`] and waited for, with
//! a deadline ([`FENCE_TIMEOUT_MS`]), in [`Recorder::submit`]: a hung GPU
//! is an error, never a hang. Dropping the device waits for the GPU,
//! within the same deadline, before releasing anything.
//!
//! What D3D12 does with a section, as measured (`SPIKE.md`):
//! - It opens only sections committed whole ([`crate::Backing::Committed`])
//!   and smaller than 4 GiB ([`MAX_HEAP_BYTES`]).
//! - Opening makes the whole section resident and counts it against the
//!   non-local video memory budget, about 90 ms per GiB.
//! - The heap is cross-adapter shared, so `UpdateTileMappings` refuses
//!   it: a buffer placed in it is the only GPU view, contiguous only
//!   within one section.
//! - CPU and GPU writes are seen by the other side after the fence with
//!   no flush, through every view of the section.
//! - Releasing the heap does not return the section's commit, on the
//!   driver measured, even after the process ends.

mod buffer;
pub mod debug;

use std::sync::Arc;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATES, D3D12CreateDevice, ID3D12CommandAllocator, ID3D12CommandList,
    ID3D12CommandQueue, ID3D12Device, ID3D12Device3, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12QueryHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
    DXGI_MEMORY_SEGMENT_GROUP, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter1,
    IDXGIAdapter3, IDXGIFactory4,
};
use windows::core::Interface;

use buffer::HeapView;
pub use buffer::{BufferKind, GpuBuffer, HeapInfo, SectionHeap};

use crate::error::{MemoryError, Result};
use crate::os;
use crate::section::Section;
use crate::units::SectionOffset;

/// The largest section opened as a heap: 4 GiB less one page (measured on
/// an RTX 3060 through the file-mapping path, `SPIKE.md`; 4 GiB is
/// refused with `E_INVALIDARG`).
pub const MAX_HEAP_BYTES: u64 = (4 << 30) - crate::units::PAGE_SIZE;

/// How long a submission may take before it counts as hung.
pub const FENCE_TIMEOUT_MS: u32 = 10_000;

/// How many timestamps one submission can write.
pub const MAX_TIMESTAMPS: u32 = 64;

/// How many adapters are tried before WARP.
const MAX_ADAPTERS: u32 = 16;

/// Which adapter a device is made on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterChoice {
    /// The first hardware adapter that makes a `12_0` device, else WARP.
    Hardware,
    /// WARP, the software rasterizer.
    Warp,
}

/// Video memory budget and use, from DXGI, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Video memory the process may use.
    pub local_budget: u64,
    /// Video memory it uses.
    pub local_usage: u64,
    /// System memory visible to the GPU the process may use.
    pub non_local_budget: u64,
    /// System memory visible to the GPU it uses.
    pub non_local_usage: u64,
}

/// An event handle this crate owns.
#[derive(Debug)]
struct Event(windows_sys::Win32::Foundation::HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        os::close_handle(self.0);
    }
}

/// A D3D12 device with one queue, list, fence and timestamp heap.
#[derive(Debug)]
pub struct GpuDevice {
    device: ID3D12Device3,
    adapter: IDXGIAdapter3,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_value: u64,
    event: Event,
    timestamps: ID3D12QueryHeap,
    timestamp_readback: GpuBuffer,
    timestamp_frequency: u64,
    name: String,
    warp: bool,
}

/// The device's queue, list, fence and timestamp heap.
struct Parts {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    timestamps: ID3D12QueryHeap,
}

impl GpuDevice {
    /// A device on the adapter `choice` names.
    ///
    /// # Errors
    /// [`MemoryError::NoDevice`] when no adapter makes a `12_0` device;
    /// [`MemoryError::Gpu`] when making its parts fails.
    pub fn new(choice: AdapterChoice) -> Result<Self> {
        // SAFETY: creates a DXGI factory; no preconditions.
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
            .map_err(|e| MemoryError::gpu("CreateDXGIFactory2", &e))?;
        let found = match choice {
            AdapterChoice::Hardware => hardware_device(&factory).or_else(|_| warp_device(&factory)),
            AdapterChoice::Warp => warp_device(&factory),
        };
        let (adapter, device, warp) = found?;
        let device3: ID3D12Device3 = device
            .cast()
            .map_err(|e| MemoryError::gpu("QueryInterface(ID3D12Device3)", &e))?;
        let adapter3: IDXGIAdapter3 = adapter
            .cast()
            .map_err(|e| MemoryError::gpu("QueryInterface(IDXGIAdapter3)", &e))?;
        let parts = make_parts(&device)?;
        // SAFETY: reads the frequency of a live queue.
        let timestamp_frequency = unsafe { parts.queue.GetTimestampFrequency() }
            .map_err(|e| MemoryError::gpu("GetTimestampFrequency", &e))?;
        let readback =
            committed_buffer(&device, BufferKind::Readback, u64::from(MAX_TIMESTAMPS) * 8)?;
        let event = Event(os::create_event()?);
        let name = adapter_name(&adapter)?;
        tracing::info!(adapter = %name, warp, "D3D12 device made");
        Ok(Self {
            device: device3,
            adapter: adapter3,
            queue: parts.queue,
            allocator: parts.allocator,
            list: parts.list,
            fence: parts.fence,
            fence_value: 0,
            event,
            timestamps: parts.timestamps,
            timestamp_readback: readback,
            timestamp_frequency,
            name,
            warp,
        })
    }

    /// The adapter's description.
    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.name
    }

    /// Whether the device is WARP.
    #[must_use]
    pub fn is_warp(&self) -> bool {
        self.warp
    }

    /// GPU timestamp ticks per second.
    #[must_use]
    pub fn timestamp_frequency(&self) -> u64 {
        self.timestamp_frequency
    }

    /// The process's video memory budget and use now.
    ///
    /// # Errors
    /// [`MemoryError::Gpu`] when DXGI cannot say.
    pub fn memory_budget(&self) -> Result<MemoryBudget> {
        let local = self.segment(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)?;
        let non_local = self.segment(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)?;
        Ok(MemoryBudget {
            local_budget: local.Budget,
            local_usage: local.CurrentUsage,
            non_local_budget: non_local.Budget,
            non_local_usage: non_local.CurrentUsage,
        })
    }

    /// A device as [`GpuDevice::new`] makes, with the D3D12 debug layer
    /// enabled first (for this and every later device in the process).
    ///
    /// # Errors
    /// [`MemoryError::Gpu`] when the layer is not installed, then as
    /// [`GpuDevice::new`].
    pub fn with_debug_layer(choice: AdapterChoice) -> Result<Self> {
        debug::enable()?;
        Self::new(choice)
    }

    /// The debug layer's messages so far, oldest first (none without the
    /// layer), at most [`debug::MAX_DEBUG_MESSAGES`].
    #[must_use]
    pub fn debug_messages(&self) -> Vec<String> {
        debug::messages(&self.device)
    }

    /// Has the debug layer list the objects of this device still alive,
    /// into [`GpuDevice::debug_messages`] (nothing without the layer). The
    /// device's own queue, list, fence and query heap are among them.
    pub fn report_live_objects(&self) {
        debug::report_live_objects(&self.device);
    }

    /// Why the device was removed, as an HRESULT, or `None` while it
    /// works.
    #[must_use]
    pub fn removed_reason(&self) -> Option<u32> {
        // SAFETY: reads the state of a live device.
        let reason = unsafe { self.device.GetDeviceRemovedReason() };
        reason
            .err()
            .map(|e| u32::from_ne_bytes(e.code().0.to_ne_bytes()))
    }

    fn segment(&self, group: DXGI_MEMORY_SEGMENT_GROUP) -> Result<DXGI_QUERY_VIDEO_MEMORY_INFO> {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: fills `info` for node 0 of a live adapter.
        unsafe { self.adapter.QueryVideoMemoryInfo(0, group, &raw mut info) }
            .map_err(|e| MemoryError::gpu("QueryVideoMemoryInfo", &e))?;
        Ok(info)
    }

    /// Opens `section` as a D3D12 heap, from a view of all of it that the
    /// heap holds, with the section, while it lives. A view's address,
    /// not the section's handle: that one keeps the section's commit
    /// charged after release, until Windows restarts (`SPIKE.md`).
    ///
    /// # Errors
    /// [`MemoryError::BadSize`] past [`MAX_HEAP_BYTES`]; as
    /// [`os::map_view_anywhere`]; [`MemoryError::Gpu`] with the HRESULT
    /// when D3D12 refuses, as it does memory that is not committed (a
    /// section with [`crate::Backing::Reserved`]).
    pub fn open_section(&self, section: Arc<Section>) -> Result<SectionHeap> {
        if section.size() > MAX_HEAP_BYTES {
            return Err(MemoryError::BadSize {
                what: "section opened as a heap",
                value: section.size(),
                ceiling: MAX_HEAP_BYTES,
            });
        }
        let len = usize::try_from(section.size()).map_err(|_| MemoryError::BadSize {
            what: "section opened as a heap",
            value: section.size(),
            ceiling: MAX_HEAP_BYTES,
        })?;
        let view = HeapView::new(os::map_view_anywhere(section.handle(), 0, len)?);
        let address = core::ptr::with_exposed_provenance::<core::ffi::c_void>(view.address());
        // SAFETY: `address` is the base of a live view of the whole
        // section, which the returned heap keeps mapped until the heap is
        // released.
        let heap = unsafe { self.device.OpenExistingHeapFromAddress(address) }
            .map_err(|e| MemoryError::gpu("OpenExistingHeapFromAddress", &e))?;
        Ok(SectionHeap::new(heap, view, section))
    }

    /// A buffer of `size` bytes placed at `offset` in `heap`.
    ///
    /// # Errors
    /// [`MemoryError::Gpu`] with the HRESULT when D3D12 refuses (an
    /// offset that is not 64 KiB-aligned, a range past the heap).
    pub fn place_buffer(
        &self,
        heap: &SectionHeap,
        offset: SectionOffset,
        size: u64,
    ) -> Result<GpuBuffer> {
        let desc = buffer::buffer_desc(size, heap.buffer_flags());
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: places a buffer in a live heap; `desc` and `resource`
        // outlive the call.
        unsafe {
            self.device.CreatePlacedResource(
                heap.heap(),
                offset.get(),
                &raw const desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &raw mut resource,
            )
        }
        .map_err(|e| MemoryError::gpu("CreatePlacedResource", &e))?;
        let resource = resource.ok_or(MemoryError::Gpu {
            call: "CreatePlacedResource",
            hresult: 0,
        })?;
        Ok(GpuBuffer::new(
            resource,
            size,
            BufferKind::Section,
            Some(heap),
        ))
    }

    /// A committed buffer of `size` bytes of `kind` (not
    /// [`BufferKind::Section`], which [`GpuDevice::place_buffer`] makes).
    ///
    /// # Errors
    /// [`MemoryError::WrongBufferKind`] for a section kind;
    /// [`MemoryError::Gpu`] when D3D12 refuses.
    pub fn create_buffer(&self, kind: BufferKind, size: u64) -> Result<GpuBuffer> {
        let device: &ID3D12Device = &self.device;
        committed_buffer(device, kind, size)
    }

    /// Starts recording a submission.
    ///
    /// # Errors
    /// [`MemoryError::Gpu`] when the allocator or list cannot be reset
    /// (the GPU still uses them only after a timed-out submission).
    pub fn record(&mut self) -> Result<Recorder<'_>> {
        // SAFETY: the previous submission completed (submit waits), so
        // the allocator's memory is free to reuse.
        unsafe { self.allocator.Reset() }.map_err(|e| MemoryError::gpu("Allocator::Reset", &e))?;
        // SAFETY: the list is closed (a recorder closes it when dropped).
        unsafe {
            self.list
                .Reset(&self.allocator, None::<&ID3D12PipelineState>)
        }
        .map_err(|e| MemoryError::gpu("CommandList::Reset", &e))?;
        Ok(Recorder {
            device: self,
            open: true,
            timestamps: 0,
        })
    }

    /// The timestamps the last submission resolved, in ticks.
    ///
    /// # Errors
    /// A range error past [`MAX_TIMESTAMPS`], or the failing `Map`.
    pub fn read_timestamps(&self, out: &mut [u64]) -> Result<()> {
        let mut bytes = [0u8; 8 * MAX_TIMESTAMPS as usize];
        let n = out.len().min(MAX_TIMESTAMPS as usize);
        self.timestamp_readback.read(0, &mut bytes[..n * 8])?;
        for (slot, chunk) in out.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *slot = u64::from_le_bytes(*chunk);
        }
        Ok(())
    }

    /// Signals the fence and waits for it, within [`FENCE_TIMEOUT_MS`].
    fn signal_and_wait(&mut self) -> Result<()> {
        self.fence_value += 1;
        let value = self.fence_value;
        // SAFETY: signals a live fence from a live queue.
        unsafe { self.queue.Signal(&self.fence, value) }
            .map_err(|e| MemoryError::gpu("Queue::Signal", &e))?;
        // SAFETY: reads a live fence.
        if unsafe { self.fence.GetCompletedValue() } >= value {
            return Ok(());
        }
        let event = HANDLE(self.event.0);
        // SAFETY: the event outlives the wait below, which consumes it.
        unsafe { self.fence.SetEventOnCompletion(value, event) }
            .map_err(|e| MemoryError::gpu("SetEventOnCompletion", &e))?;
        if os::wait_event(self.event.0, FENCE_TIMEOUT_MS)? {
            Ok(())
        } else {
            Err(MemoryError::FenceTimeout {
                ms: FENCE_TIMEOUT_MS,
            })
        }
    }
}

impl Drop for GpuDevice {
    fn drop(&mut self) {
        if let Err(error) = self.signal_and_wait() {
            tracing::warn!(%error, "the GPU did not finish before the device was released");
        }
    }
}

/// A submission being recorded. Dropping it unsubmitted closes the list
/// and discards it.
#[derive(Debug)]
pub struct Recorder<'d> {
    device: &'d mut GpuDevice,
    open: bool,
    timestamps: u32,
}

impl Recorder<'_> {
    /// Copies `len` bytes from `src` at `src_offset` to `dst` at
    /// `dst_offset`. Buffers in the common state are promoted to copy
    /// source and destination by the copy itself.
    ///
    /// # Errors
    /// [`MemoryError::OutOfRange`] when either range is outside its buffer.
    pub fn copy(
        &mut self,
        dst: &GpuBuffer,
        dst_offset: u64,
        src: &GpuBuffer,
        src_offset: u64,
        len: u64,
    ) -> Result<()> {
        check_buffer_range(dst, dst_offset, len)?;
        check_buffer_range(src, src_offset, len)?;
        // SAFETY: records a copy between live buffers, both ranges inside.
        unsafe {
            self.device.list.CopyBufferRegion(
                dst.resource(),
                dst_offset,
                src.resource(),
                src_offset,
                len,
            );
        }
        Ok(())
    }

    /// Writes GPU timestamp `index` when the commands before it finish.
    ///
    /// # Errors
    /// [`MemoryError::TimestampsFull`] past [`MAX_TIMESTAMPS`].
    pub fn timestamp(&mut self, index: u32) -> Result<()> {
        if index >= MAX_TIMESTAMPS {
            return Err(MemoryError::TimestampsFull {
                index,
                ceiling: MAX_TIMESTAMPS,
            });
        }
        // SAFETY: records a query into a live heap, index inside it.
        unsafe {
            self.device
                .list
                .EndQuery(&self.device.timestamps, D3D12_QUERY_TYPE_TIMESTAMP, index);
        }
        self.timestamps = self.timestamps.max(index + 1);
        Ok(())
    }

    /// Closes the list, submits it, and waits for the GPU; the timestamps
    /// written are then in [`GpuDevice::read_timestamps`].
    ///
    /// # Errors
    /// [`MemoryError::Gpu`] when closing or signalling fails;
    /// [`MemoryError::FenceTimeout`] when the GPU takes too long.
    pub fn submit(mut self) -> Result<()> {
        if self.timestamps > 0 {
            // SAFETY: resolves queries written in this list into the live
            // readback buffer, which holds MAX_TIMESTAMPS of them.
            unsafe {
                self.device.list.ResolveQueryData(
                    &self.device.timestamps,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    self.timestamps,
                    self.device.timestamp_readback.resource(),
                    0,
                );
            }
        }
        self.open = false;
        // SAFETY: closes the list this recorder opened.
        unsafe { self.device.list.Close() }
            .map_err(|e| MemoryError::gpu("CommandList::Close", &e))?;
        let list: ID3D12CommandList = self
            .device
            .list
            .cast()
            .map_err(|e| MemoryError::gpu("QueryInterface(ID3D12CommandList)", &e))?;
        // SAFETY: submits a closed list whose resources outlive the wait.
        unsafe { self.device.queue.ExecuteCommandLists(&[Some(list)]) };
        self.device.signal_and_wait()
    }
}

impl Drop for Recorder<'_> {
    fn drop(&mut self) {
        if self.open {
            // SAFETY: closes the list this recorder opened and did not submit.
            if let Err(e) = unsafe { self.device.list.Close() } {
                tracing::warn!(error = %MemoryError::gpu("CommandList::Close", &e), "discarding a list");
            }
        }
    }
}

/// Checks `[offset, offset + len)` lies in `buffer`.
fn check_buffer_range(buffer: &GpuBuffer, offset: u64, len: u64) -> Result<()> {
    if offset
        .checked_add(len)
        .is_some_and(|end| end <= buffer.size())
    {
        Ok(())
    } else {
        Err(MemoryError::OutOfRange {
            what: "the buffer",
            start: offset,
            len,
        })
    }
}

/// The first hardware adapter that makes a `12_0` device.
fn hardware_device(factory: &IDXGIFactory4) -> Result<(IDXGIAdapter1, ID3D12Device, bool)> {
    for index in 0..MAX_ADAPTERS {
        // SAFETY: enumerates adapters of a live factory.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        // SAFETY: reads the description of a live adapter.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0.cast_unsigned() != 0 {
            continue;
        }
        if let Ok(device) = device_on(&adapter) {
            return Ok((adapter, device, false));
        }
    }
    Err(MemoryError::NoDevice)
}

/// A `12_0` device on WARP.
fn warp_device(factory: &IDXGIFactory4) -> Result<(IDXGIAdapter1, ID3D12Device, bool)> {
    // SAFETY: asks a live factory for the WARP adapter.
    let adapter: IDXGIAdapter1 =
        unsafe { factory.EnumWarpAdapter() }.map_err(|_| MemoryError::NoDevice)?;
    let device = device_on(&adapter)?;
    Ok((adapter, device, true))
}

/// A `12_0` device on `adapter`.
fn device_on(adapter: &IDXGIAdapter1) -> Result<ID3D12Device> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: creates a device on a live adapter into `device`.
    unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &raw mut device) }
        .map_err(|_| MemoryError::NoDevice)?;
    device.ok_or(MemoryError::NoDevice)
}

/// The adapter's description string.
fn adapter_name(adapter: &IDXGIAdapter1) -> Result<String> {
    // SAFETY: reads the description of a live adapter.
    let desc = unsafe { adapter.GetDesc1() }.map_err(|e| MemoryError::gpu("GetDesc1", &e))?;
    let end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    Ok(String::from_utf16_lossy(&desc.Description[..end]))
}

/// The queue, list, fence and timestamp heap of a new device.
fn make_parts(device: &ID3D12Device) -> Result<Parts> {
    let queue_desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    };
    // SAFETY: creates a queue on a live device from a valid description.
    let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&raw const queue_desc) }
        .map_err(|e| MemoryError::gpu("CreateCommandQueue", &e))?;
    // SAFETY: creates an allocator on a live device.
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .map_err(|e| MemoryError::gpu("CreateCommandAllocator", &e))?;
    // SAFETY: creates a list on a live device with a live allocator.
    let list: ID3D12GraphicsCommandList = unsafe {
        device.CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &allocator,
            None::<&ID3D12PipelineState>,
        )
    }
    .map_err(|e| MemoryError::gpu("CreateCommandList", &e))?;
    // SAFETY: closes the new list, so `record` can reset it.
    unsafe { list.Close() }.map_err(|e| MemoryError::gpu("CommandList::Close", &e))?;
    // SAFETY: creates a fence on a live device.
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
        .map_err(|e| MemoryError::gpu("CreateFence", &e))?;
    let query_desc = D3D12_QUERY_HEAP_DESC {
        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        Count: MAX_TIMESTAMPS,
        NodeMask: 0,
    };
    let mut timestamps: Option<ID3D12QueryHeap> = None;
    // SAFETY: creates a query heap on a live device into `timestamps`.
    unsafe { device.CreateQueryHeap(&raw const query_desc, &raw mut timestamps) }
        .map_err(|e| MemoryError::gpu("CreateQueryHeap", &e))?;
    let timestamps = timestamps.ok_or(MemoryError::Gpu {
        call: "CreateQueryHeap",
        hresult: 0,
    })?;
    Ok(Parts {
        queue,
        allocator,
        list,
        fence,
        timestamps,
    })
}

/// A committed buffer of `kind` on `device`.
fn committed_buffer(device: &ID3D12Device, kind: BufferKind, size: u64) -> Result<GpuBuffer> {
    let (heap_type, state): (D3D12_HEAP_TYPE, D3D12_RESOURCE_STATES) = match kind {
        BufferKind::Default => (D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON),
        BufferKind::Upload => (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ),
        BufferKind::Readback => (D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST),
        BufferKind::Section => {
            return Err(MemoryError::WrongBufferKind {
                kind: "section",
                use_: "committed",
            });
        }
    };
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = buffer::buffer_desc(size, D3D12_RESOURCE_FLAG_NONE);
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: creates a buffer on a live device; every pointer argument
    // outlives the call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            state,
            None,
            &raw mut resource,
        )
    }
    .map_err(|e| MemoryError::gpu("CreateCommittedResource", &e))?;
    let resource = resource.ok_or(MemoryError::Gpu {
        call: "CreateCommittedResource",
        hresult: 0,
    })?;
    Ok(GpuBuffer::new(resource, size, kind, None))
}
