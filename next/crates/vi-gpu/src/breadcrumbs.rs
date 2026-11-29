//! Breadcrumbs: every recorded draw and dispatch says, in memory the CPU
//! can still read after the device is removed, that it started and that
//! it finished (`docs/architecture.md`, "Every GPU failure names its
//! command").
//!
//! Each pooled command list owns two 32-bit words of one buffer. Before
//! command `n` of a list (counting from 1), the list writes `n` to its
//! first word with `WriteBufferImmediate` in marker-in mode (written once
//! everything before has started); after the command, `n` to its second
//! word in marker-out mode (written once everything before has
//! finished). The CPU keeps, per list, what command `n` was: its kind and
//! its pipeline's shader hashes ([`MarkerLog`]). On a removal, the words
//! of each list in flight give the last command that completed and the
//! first that did not ([`ListProgress`]).
//!
//! The buffer is a custom heap in system memory (write-back, L0), mapped
//! once when it is made and read through that mapping: system memory
//! stays readable when the device is gone. It is not a section heap
//! (`OpenExisting*`), which the design keeps closed until the leak those
//! show is understood.

use core::fmt;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use crate::error::{GpuError, Result};

/// The most commands one list keeps a record of; older records of a
/// longer list are overwritten (the words still count them).
pub const MAX_MARKERS_PER_LIST: u32 = 8192;

/// What a recorded command is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommandKind {
    /// A draw.
    Draw,
    /// An indexed draw.
    DrawIndexed,
    /// An indirect draw or dispatch.
    Indirect,
    /// A compute dispatch.
    Dispatch,
    /// A mesh dispatch (direct or indirect).
    Mesh,
    /// A copy.
    Copy,
    /// Anything else worth a marker (a clear, a resolve).
    Other,
}

/// The shader hashes of the pipeline a command runs: vertex and pixel for
/// a draw, compute (and 0) for a dispatch, 0 where there is none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ShaderHashes(pub [u64; 2]);

/// One recorded command.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Marker {
    /// Its number in its list, from 1.
    pub index: u32,
    /// What it is.
    pub kind: CommandKind,
    /// Its pipeline's shaders.
    pub shaders: ShaderHashes,
}

impl fmt::Display for Marker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [a, b] = self.shaders.0;
        write!(
            f,
            "#{} {:?} shaders {a:016x} {b:016x}",
            self.index, self.kind
        )
    }
}

/// What one list recorded, by command number. Its storage is taken when
/// the list is made and never grows.
#[derive(Debug)]
pub struct MarkerLog {
    markers: Vec<Marker>,
    count: u32,
}

impl Default for MarkerLog {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkerLog {
    /// An empty log with room for [`MAX_MARKERS_PER_LIST`] records.
    #[must_use]
    pub fn new() -> Self {
        Self {
            markers: Vec::with_capacity(usize::try_from(MAX_MARKERS_PER_LIST).unwrap_or(0)),
            count: 0,
        }
    }

    /// Forgets every record; the storage stays.
    pub fn clear(&mut self) {
        self.markers.clear();
        self.count = 0;
    }

    /// Records the next command and returns its number, or `None` once
    /// the 32-bit count is exhausted (no list records that many).
    pub fn push(&mut self, kind: CommandKind, shaders: ShaderHashes) -> Option<u32> {
        let index = self.count.checked_add(1)?;
        let marker = Marker {
            index,
            kind,
            shaders,
        };
        let at = usize::try_from((index - 1) % MAX_MARKERS_PER_LIST).ok()?;
        if at < self.markers.len() {
            self.markers[at] = marker;
        } else {
            self.markers.push(marker);
        }
        self.count = index;
        Some(index)
    }

    /// How many commands were recorded.
    #[must_use]
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Command `index`, if recorded and not yet overwritten.
    #[must_use]
    pub fn get(&self, index: u32) -> Option<Marker> {
        if index == 0 || index > self.count {
            return None;
        }
        let at = usize::try_from((index - 1) % MAX_MARKERS_PER_LIST).ok()?;
        self.markers.get(at).copied().filter(|m| m.index == index)
    }
}

/// How far the GPU got in one list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListProgress {
    /// The list's slot in its pool.
    pub slot: u32,
    /// The fence value of its submission.
    pub ticket: u64,
    /// Commands it recorded.
    pub recorded: u32,
    /// The highest command number the GPU began.
    pub started: u32,
    /// The highest command number the GPU finished.
    pub completed: u32,
    /// The last command that finished.
    pub last_completed: Option<Marker>,
    /// The first command that did not finish (running if `started` has
    /// reached it).
    pub first_unfinished: Option<Marker>,
}

impl ListProgress {
    /// The progress of a list whose words read `started` and `completed`.
    #[must_use]
    pub fn new(slot: u32, ticket: u64, log: &MarkerLog, started: u32, completed: u32) -> Self {
        let next = completed.checked_add(1).filter(|&n| n <= log.count());
        Self {
            slot,
            ticket,
            recorded: log.count(),
            started,
            completed,
            last_completed: log.get(completed),
            first_unfinished: next.and_then(|n| log.get(n)),
        }
    }
}

impl fmt::Display for ListProgress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "list {} (fence {}): {}/{} done, {} started",
            self.slot, self.ticket, self.completed, self.recorded, self.started
        )?;
        if let Some(m) = self.last_completed {
            write!(f, "; last done {m}")?;
        }
        if let Some(m) = self.first_unfinished {
            let state = if self.started >= m.index {
                "running"
            } else {
                "not started"
            };
            write!(f, "; first unfinished ({state}) {m}")?;
        }
        Ok(())
    }
}

/// The breadcrumb words of every list of a pool, mapped for the CPU.
#[derive(Debug)]
pub struct BreadcrumbBuffer {
    resource: ID3D12Resource,
    words: *mut u32,
    gpu_address: u64,
    lists: u32,
}

// SAFETY: the mapping is plain system memory that lives as long as the
// resource; every access is a volatile read or write of one aligned u32,
// and the D3D12 resource itself may be used from any thread.
unsafe impl Send for BreadcrumbBuffer {}
// SAFETY: as above; `&self` methods only read or write single words.
unsafe impl Sync for BreadcrumbBuffer {}

impl BreadcrumbBuffer {
    /// The words of `lists` lists, all zero.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses the buffer or its mapping.
    pub fn new(device: &ID3D12Device, lists: u32) -> Result<Self> {
        let bytes = u64::from(lists).max(1) * 8;
        let resource = custom_buffer(device, bytes)?;
        let mut mapped: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: maps subresource 0 of a live CPU-visible buffer.
        unsafe { resource.Map(0, None, Some(&raw mut mapped)) }
            .map_err(|e| GpuError::call("Resource::Map", &e))?;
        // SAFETY: reads the address of a live buffer.
        let gpu_address = unsafe { resource.GetGPUVirtualAddress() };
        let buffer = Self {
            resource,
            words: mapped.cast(),
            gpu_address,
            lists,
        };
        for list in 0..lists {
            buffer.reset(list);
        }
        Ok(buffer)
    }

    /// How many lists it has words for.
    #[must_use]
    pub fn lists(&self) -> u32 {
        self.lists
    }

    /// The GPU addresses of list `list`'s started and completed words.
    #[must_use]
    pub fn gpu_addresses(&self, list: u32) -> (u64, u64) {
        debug_assert!(list < self.lists);
        let base = self.gpu_address + u64::from(list) * 8;
        (base, base + 4)
    }

    /// List `list`'s started and completed words.
    #[must_use]
    pub fn read(&self, list: u32) -> (u32, u32) {
        (self.word(list, 0), self.word(list, 1))
    }

    /// Zeroes list `list`'s words, before it is recorded again (its last
    /// submission has completed, so the GPU writes neither).
    pub fn reset(&self, list: u32) {
        if let Some(at) = self.index(list, 0) {
            // SAFETY: `at` and `at + 1` are inside the mapping (checked
            // by `index`), aligned u32s.
            unsafe { self.words.wrapping_add(at).write_volatile(0) };
            // SAFETY: as above.
            unsafe { self.words.wrapping_add(at + 1).write_volatile(0) };
        }
    }

    fn word(&self, list: u32, which: usize) -> u32 {
        match self.index(list, which) {
            // SAFETY: inside the mapping (checked by `index`), aligned.
            Some(at) => unsafe { self.words.wrapping_add(at).read_volatile() },
            None => 0,
        }
    }

    /// The word index of word `which` of `list`, if inside the buffer.
    fn index(&self, list: u32, which: usize) -> Option<usize> {
        if list >= self.lists || which > 1 {
            return None;
        }
        usize::try_from(list).ok().map(|l| l * 2 + which)
    }
}

impl Drop for BreadcrumbBuffer {
    fn drop(&mut self) {
        // SAFETY: unmaps the mapping made in `new`; nothing reads it after.
        unsafe { self.resource.Unmap(0, None) };
    }
}

/// A buffer of `bytes` in CPU-cached system memory the GPU can write.
fn custom_buffer(device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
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
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: creates a buffer on a live device; every pointer argument
    // outlives the call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut resource,
        )
    }
    .map_err(|e| GpuError::call("CreateCommittedResource(breadcrumbs)", &e))?;
    resource.ok_or(GpuError::Call {
        call: "CreateCommittedResource(breadcrumbs)",
        hresult: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_of(n: u32) -> MarkerLog {
        let mut log = MarkerLog::new();
        for i in 0..n {
            let kind = if i % 2 == 0 {
                CommandKind::Draw
            } else {
                CommandKind::Dispatch
            };
            log.push(kind, ShaderHashes([u64::from(i), 0xABCD]))
                .unwrap();
        }
        log
    }

    #[test]
    fn progress_names_the_last_done_and_the_first_unfinished_command() {
        let log = log_of(10);
        let progress = ListProgress::new(3, 77, &log, 7, 6);
        assert_eq!(progress.last_completed.map(|m| m.index), Some(6));
        let unfinished = progress.first_unfinished.unwrap();
        assert_eq!(unfinished.index, 7);
        assert_eq!(unfinished.shaders, ShaderHashes([6, 0xABCD]));
        let text = progress.to_string();
        assert!(text.contains("6/10 done"), "{text}");
        assert!(text.contains("first unfinished (running) #7"), "{text}");
    }

    #[test]
    fn a_list_that_finished_has_nothing_unfinished_and_one_not_begun_has_no_last() {
        let log = log_of(4);
        let done = ListProgress::new(0, 1, &log, 4, 4);
        assert_eq!(done.first_unfinished, None);
        let untouched = ListProgress::new(0, 1, &log, 0, 0);
        assert_eq!(untouched.last_completed, None);
        assert_eq!(untouched.first_unfinished.map(|m| m.index), Some(1));
        assert!(untouched.to_string().contains("not started"));
    }

    #[test]
    fn a_long_list_keeps_its_latest_records() {
        let log = log_of(MAX_MARKERS_PER_LIST + 5);
        assert_eq!(log.count(), MAX_MARKERS_PER_LIST + 5);
        assert_eq!(
            log.get(MAX_MARKERS_PER_LIST + 5).map(|m| m.index),
            Some(MAX_MARKERS_PER_LIST + 5)
        );
        assert_eq!(log.get(3), None, "overwritten");
        assert_eq!(log.get(6).map(|m| m.index), Some(6));
        assert_eq!(log.get(0), None);
        assert_eq!(
            log.markers.capacity(),
            MAX_MARKERS_PER_LIST as usize,
            "never grew"
        );
    }
}
