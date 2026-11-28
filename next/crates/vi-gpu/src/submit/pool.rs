//! Command lists and their allocators, pooled with a ceiling, each with
//! its breadcrumb words and its record of what it recorded.
//!
//! A list is handed out as a [`Recording`] when its last submission has
//! completed (its allocator's memory is then free to reuse), made new
//! while the pool is below its ceiling, and refused above it. Submitting
//! a recording stamps the list with its submission's fence value; dropping
//! one unsubmitted discards what it recorded. Nothing is allocated after
//! a list is made: its marker log and breadcrumb words are its own.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_WRITEBUFFERIMMEDIATE_MODE,
    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, ID3D12CommandAllocator, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList2, ID3D12PipelineState,
};
use windows::core::{HSTRING, Interface};

use crate::breadcrumbs::{BreadcrumbBuffer, CommandKind, MarkerLog, ShaderHashes};
use crate::device::HostDevice;
use crate::error::{GpuError, Result};

/// The most command lists one pool makes.
pub const MAX_COMMAND_LISTS: u32 = 64;

/// What a list shares with the queue that runs it.
#[derive(Debug)]
pub(crate) struct ListShared {
    /// Its slot in the pool and in the breadcrumb buffer.
    pub(crate) slot: u32,
    /// The fence value after which its allocator is free.
    pub(crate) retire_at: AtomicU64,
    /// Whether a recording holds it.
    busy: AtomicBool,
    /// What it recorded, for the device-lost report.
    pub(crate) log: Mutex<MarkerLog>,
}

/// One pooled list.
#[derive(Debug)]
struct Entry {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList2,
    shared: Arc<ListShared>,
}

/// How many lists a pool has made and how they are used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolCounts {
    /// Lists made.
    pub lists: u32,
    /// Lists a recording holds.
    pub recording: u32,
    /// Lists whose last submission has not completed (as of the fence
    /// value given).
    pub in_flight: u32,
    /// The ceiling.
    pub ceiling: u32,
}

/// A pool of direct command lists.
#[derive(Debug)]
pub struct CommandPool {
    device: ID3D12Device,
    entries: Vec<Entry>,
    ceiling: u32,
    breadcrumbs: Arc<BreadcrumbBuffer>,
    markers: bool,
}

impl CommandPool {
    /// A pool of at most `ceiling` lists on `device`, with breadcrumb
    /// words for each.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for a ceiling of 0 or above
    /// [`MAX_COMMAND_LISTS`]; [`GpuError::Call`] when the breadcrumb
    /// buffer cannot be made.
    pub fn new(device: &HostDevice, ceiling: u32) -> Result<Self> {
        if ceiling == 0 || ceiling > MAX_COMMAND_LISTS {
            return Err(GpuError::OutOfRange {
                what: "command list ceiling",
                value: u64::from(ceiling),
                bound: u64::from(MAX_COMMAND_LISTS) + 1,
            });
        }
        let breadcrumbs = Arc::new(BreadcrumbBuffer::new(device.device(), ceiling)?);
        Ok(Self {
            device: device.device().clone(),
            entries: Vec::with_capacity(usize::try_from(ceiling).unwrap_or(0)),
            ceiling,
            breadcrumbs,
            markers: device.caps().write_buffer_immediate,
        })
    }

    /// The breadcrumb words of its lists.
    #[must_use]
    pub fn breadcrumbs(&self) -> &Arc<BreadcrumbBuffer> {
        &self.breadcrumbs
    }

    /// Whether its lists write breadcrumbs on the GPU (the device can
    /// `WriteBufferImmediate`); their records are kept either way.
    #[must_use]
    pub fn writes_markers(&self) -> bool {
        self.markers
    }

    /// Its counts, with lists in flight judged against fence value
    /// `completed`.
    #[must_use]
    pub fn counts(&self, completed: u64) -> PoolCounts {
        let count = |f: &dyn Fn(&ListShared) -> bool| {
            u32::try_from(self.entries.iter().filter(|e| f(&e.shared)).count()).unwrap_or(0)
        };
        PoolCounts {
            lists: u32::try_from(self.entries.len()).unwrap_or(0),
            recording: count(&|s| s.busy.load(Ordering::Acquire)),
            in_flight: count(&|s| s.retire_at.load(Ordering::Acquire) > completed),
            ceiling: self.ceiling,
        }
    }

    /// A list to record into, reset, whose last submission is at or below
    /// fence value `completed`.
    ///
    /// # Errors
    /// [`GpuError::Full`] when every list is recording or in flight and
    /// the pool is at its ceiling; [`GpuError::Call`] when D3D12 cannot
    /// make or reset one.
    pub fn acquire(&mut self, completed: u64) -> Result<Recording> {
        let free = self.entries.iter().position(|e| {
            !e.shared.busy.load(Ordering::Acquire)
                && e.shared.retire_at.load(Ordering::Acquire) <= completed
        });
        let at = match free {
            Some(at) => at,
            None => self.grow()?,
        };
        let entry = &self.entries[at];
        // SAFETY: the allocator's last submission has completed, and no
        // recording holds its list (checked above, or the list is new).
        unsafe { entry.allocator.Reset() }.map_err(|e| GpuError::call("Allocator::Reset", &e))?;
        // SAFETY: the list is closed (made closed, or closed by its last
        // recording) and its allocator was just reset.
        unsafe {
            entry
                .list
                .Reset(&entry.allocator, None::<&ID3D12PipelineState>)
        }
        .map_err(|e| GpuError::call("CommandList::Reset", &e))?;
        self.breadcrumbs.reset(entry.shared.slot);
        entry
            .shared
            .log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        entry.shared.busy.store(true, Ordering::Release);
        Ok(Recording {
            list: entry.list.clone(),
            shared: Arc::clone(&entry.shared),
            addresses: self.breadcrumbs.gpu_addresses(entry.shared.slot),
            markers: self.markers,
            open: true,
        })
    }

    /// Makes one more list, closed; its index.
    fn grow(&mut self) -> Result<usize> {
        let slot = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        if slot >= self.ceiling {
            return Err(GpuError::Full {
                what: "the command list pool",
                ceiling: u64::from(self.ceiling),
            });
        }
        let (allocator, list) = make_list(&self.device, slot)?;
        self.entries.push(Entry {
            allocator,
            list,
            shared: Arc::new(ListShared {
                slot,
                retire_at: AtomicU64::new(0),
                busy: AtomicBool::new(false),
                log: Mutex::new(MarkerLog::new()),
            }),
        });
        Ok(self.entries.len() - 1)
    }
}

/// A closed list and its allocator, named for DRED.
fn make_list(
    device: &ID3D12Device,
    slot: u32,
) -> Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList2)> {
    // SAFETY: creates an allocator on a live device.
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .map_err(|e| GpuError::call("CreateCommandAllocator", &e))?;
    // SAFETY: creates a list on a live device with a live allocator.
    let list: ID3D12GraphicsCommandList = unsafe {
        device.CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &allocator,
            None::<&ID3D12PipelineState>,
        )
    }
    .map_err(|e| GpuError::call("CreateCommandList", &e))?;
    // SAFETY: closes the new list, so that `acquire` can reset it.
    unsafe { list.Close() }.map_err(|e| GpuError::call("CommandList::Close", &e))?;
    let name = HSTRING::from(format!("vi-gpu list {slot}"));
    // SAFETY: names a live list; D3D12 copies the name.
    unsafe { list.SetName(&name) }.map_err(|e| GpuError::call("SetName", &e))?;
    let list = list
        .cast::<ID3D12GraphicsCommandList2>()
        .map_err(|e| GpuError::call("QueryInterface(ID3D12GraphicsCommandList2)", &e))?;
    Ok((allocator, list))
}

/// A list being recorded. Submit it with `crate::submit::Queue::submit`;
/// dropping it unsubmitted closes it and discards what it recorded.
#[derive(Debug)]
pub struct Recording {
    list: ID3D12GraphicsCommandList2,
    shared: Arc<ListShared>,
    addresses: (u64, u64),
    markers: bool,
    open: bool,
}

impl Recording {
    /// The list, for commands that need no marker (state, barriers).
    #[must_use]
    pub fn list(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// The list's slot in its pool and breadcrumb buffer.
    #[must_use]
    pub fn slot(&self) -> u32 {
        self.shared.slot
    }

    /// Records one command with `record`, between the breadcrumbs that say
    /// it started and that it finished; returns what `record` returns.
    pub fn command<R>(
        &mut self,
        kind: CommandKind,
        shaders: ShaderHashes,
        record: impl FnOnce(&ID3D12GraphicsCommandList) -> R,
    ) -> R {
        let index = self
            .shared
            .log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(kind, shaders);
        let marked = index.filter(|_| self.markers);
        if let Some(n) = marked {
            self.write_marker(
                self.addresses.0,
                n,
                D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
            );
        }
        let result = record(&self.list);
        if let Some(n) = marked {
            self.write_marker(
                self.addresses.1,
                n,
                D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
            );
        }
        result
    }

    /// How many commands it recorded.
    #[must_use]
    pub fn commands(&self) -> u32 {
        self.shared
            .log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .count()
    }

    fn write_marker(&self, address: u64, value: u32, mode: D3D12_WRITEBUFFERIMMEDIATE_MODE) {
        let parameter = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: address,
            Value: value,
        };
        // SAFETY: writes one word of our live breadcrumb buffer, which
        // stays in the copy-destination state it was made in.
        unsafe {
            self.list
                .WriteBufferImmediate(1, &raw const parameter, Some(&raw const mode));
        }
    }

    /// Closes the list for submission.
    pub(crate) fn close(&mut self) -> Result<()> {
        if !self.open {
            return Ok(());
        }
        self.open = false;
        // SAFETY: closes the list this recording opened.
        unsafe { self.list.Close() }.map_err(|e| GpuError::call("CommandList::Close", &e))
    }

    /// The list as D3D12 submits it.
    pub(crate) fn submittable(&self) -> windows::Win32::Graphics::Direct3D12::ID3D12CommandList {
        (*self.list).clone().into()
    }

    /// What the queue keeps of it while it runs.
    pub(crate) fn shared(&self) -> &Arc<ListShared> {
        &self.shared
    }

    /// Hands the list back to its pool, in flight until fence value
    /// `ticket`.
    pub(crate) fn finish(self, ticket: u64) {
        self.shared.retire_at.store(ticket, Ordering::Release);
        // Drop releases `busy`.
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if self.open {
            self.open = false;
            // SAFETY: closes the list this recording opened and did not
            // submit; the next acquire resets it.
            if let Err(e) = unsafe { self.list.Close() } {
                tracing::warn!(error = %GpuError::call("CommandList::Close", &e), "discarding a list");
            }
        }
        self.shared.busy.store(false, Ordering::Release);
    }
}
