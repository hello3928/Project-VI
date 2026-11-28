//! The GPU's time on our lists, for the frame breakdown
//! (`crate::timing::GPU_BUSY`), made only while `PVI_FRAME_TIMING` is set.
//!
//! Each pooled list owns two timestamp queries: one written as its
//! recording starts, one as it is closed, resolved into a readback buffer
//! mapped for good. A list is handed out again only once its last
//! submission has completed, so the next recording of the same list reads
//! the two values its last one left and adds their difference. Lists that
//! run on several queues at once count their overlap twice; one queue
//! runs nearly all of the title's.

use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList,
    ID3D12QueryHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use crate::error::{GpuError, Result};
use crate::submit::pool::MAX_COMMAND_LISTS;

/// Timestamps per list: its start and its end.
const PER_LIST: u32 = 2;

/// The queries, their readback buffer and the GPU's tick rate.
#[derive(Debug)]
pub(crate) struct GpuClock {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    /// The readback buffer, mapped for its life.
    values: *const u64,
    /// Ticks per second.
    frequency: u64,
    /// Per list: its last recording resolved its two values.
    resolved: [AtomicBool; MAX_COMMAND_LISTS as usize],
}

// SAFETY: free-threaded COM objects; the mapped pointer is only read, and
// each list's two values are written by the GPU only while that list is
// in flight, when no recording of it reads them.
unsafe impl Send for GpuClock {}
// SAFETY: as above.
unsafe impl Sync for GpuClock {}

impl GpuClock {
    /// A clock for a pool of [`MAX_COMMAND_LISTS`] lists on `device`.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses the queries, the buffer or
    /// the queue the tick rate is read from.
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        let count = MAX_COMMAND_LISTS * PER_LIST;
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: count,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: a timestamp query heap on a live device.
        unsafe { device.CreateQueryHeap(&raw const desc, &raw mut heap) }
            .map_err(|e| GpuError::call("CreateQueryHeap(timestamps)", &e))?;
        let heap = heap.ok_or(GpuError::Call {
            call: "CreateQueryHeap(timestamps)",
            hresult: 0,
        })?;
        let readback = readback_buffer(device, u64::from(count) * 8)?;
        let mut mapped = core::ptr::null_mut();
        // SAFETY: maps a live readback buffer for reading, for its life.
        unsafe { readback.Map(0, None, Some(&raw mut mapped)) }
            .map_err(|e| GpuError::call("Resource::Map(timestamps)", &e))?;
        Ok(Self {
            heap,
            readback,
            values: mapped.cast::<u64>().cast_const(),
            frequency: frequency(device)?,
            resolved: [const { AtomicBool::new(false) }; MAX_COMMAND_LISTS as usize],
        })
    }

    /// Records the start of list `slot`'s recording on `list`, after
    /// adding the time its last recording took on the GPU.
    pub(crate) fn started(&self, slot: u32, list: &ID3D12GraphicsCommandList) {
        let Some(resolved) = self.resolved.get(slot as usize) else {
            return;
        };
        if resolved.swap(false, Ordering::AcqRel) {
            let at = (slot * PER_LIST) as usize;
            let (start, end) = (self.value(at), self.value(at + 1));
            let ticks = u128::from(end.saturating_sub(start));
            let nanos = ticks * 1_000_000_000 / u128::from(self.frequency.max(1));
            crate::timing::GPU_BUSY.add(u64::try_from(nanos).unwrap_or(u64::MAX));
        }
        // SAFETY: a timestamp into a query of this heap, on an open list.
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * PER_LIST) };
    }

    /// Value `at` of the readback buffer, `at` below
    /// `MAX_COMMAND_LISTS * PER_LIST`.
    fn value(&self, at: usize) -> u64 {
        assert!(at < (MAX_COMMAND_LISTS * PER_LIST) as usize);
        let value = self.values.wrapping_add(at);
        // SAFETY: the mapping holds `MAX_COMMAND_LISTS * PER_LIST` values,
        // and the list's last submission has completed, so the GPU no
        // longer writes this one.
        unsafe { value.read_volatile() }
    }

    /// Records the end of list `slot`'s recording on `list`, about to be
    /// closed, and the resolve of its two values.
    pub(crate) fn closing(&self, slot: u32, list: &ID3D12GraphicsCommandList) {
        let Some(resolved) = self.resolved.get(slot as usize) else {
            return;
        };
        let first = slot * PER_LIST;
        // SAFETY: a timestamp into a query of this heap, on an open list.
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, first + 1) };
        // SAFETY: a resolve of this heap's queries into the readback
        // buffer, in its copy-destination state, at the list's own two
        // values, on an open list.
        unsafe {
            list.ResolveQueryData(
                &self.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                first,
                PER_LIST,
                &self.readback,
                u64::from(first) * 8,
            );
        }
        resolved.store(true, Ordering::Release);
    }
}

impl Drop for GpuClock {
    fn drop(&mut self) {
        // SAFETY: unmaps the mapping made in `new`; nothing reads it after.
        unsafe { self.readback.Unmap(0, None) };
    }
}

/// The GPU's timestamp ticks per second, from a direct queue made for it.
fn frequency(device: &ID3D12Device) -> Result<u64> {
    let desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    };
    // SAFETY: a direct queue on a live device.
    let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&raw const desc) }
        .map_err(|e| GpuError::call("CreateCommandQueue(timestamps)", &e))?;
    // SAFETY: a plain query of a live queue.
    unsafe { queue.GetTimestampFrequency() }
        .map_err(|e| GpuError::call("GetTimestampFrequency", &e))
}

/// A readback buffer of `bytes`.
fn readback_buffer(device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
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
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a committed readback buffer on a live device; pointers
    // outlive the call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut buffer,
        )
    }
    .map_err(|e| GpuError::call("CreateCommittedResource(timestamps)", &e))?;
    buffer.ok_or(GpuError::Call {
        call: "CreateCommittedResource(timestamps)",
        hresult: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AdapterChoice, HostDevice};

    #[test]
    fn a_list_s_gpu_time_is_added_when_the_list_is_recorded_again() {
        let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
            return;
        };
        let Ok(clock) = GpuClock::new(host.device()) else {
            return;
        };
        assert!(clock.frequency > 0);
        assert!(!clock.resolved[3].load(Ordering::Relaxed));
        let pool = crate::CommandPool::new(&host, 4).expect("a pool");
        let recording = pool.acquire().expect("a list");
        clock.started(3, recording.list());
        clock.closing(3, recording.list());
        assert!(clock.resolved[3].load(Ordering::Relaxed), "resolved");
        clock.started(3, recording.list());
        assert!(!clock.resolved[3].load(Ordering::Relaxed), "read once");
    }
}
