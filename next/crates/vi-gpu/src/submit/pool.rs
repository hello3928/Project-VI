//! Command lists and their allocators, pooled with a ceiling, each with
//! its breadcrumb words and its record of what it recorded.
//!
//! A list is handed out as a [`Recording`] when its last submission has
//! completed (its allocator's memory is then free to reuse), made new
//! while the pool is below its ceiling, and refused above it. Lists of one
//! pool may run on several queues: the queue a list was submitted to says
//! when it has completed (`crate::submit::Queue`'s completion thread), so
//! the pool needs no fence of its own. Dropping a recording unsubmitted
//! discards what it recorded. Nothing is allocated after a list is made:
//! its marker log and breadcrumb words are its own.
//!
//! **Epochs.** Every recording gets the next number of the pool's epoch
//! count when it is handed out ([`Recording::epoch`]). Whatever a
//! recording references (a descriptor slot, a host resource) is stamped
//! with an epoch no lower than its own and its list's bit
//! ([`Recording::stamp`]); [`CommandPool::holders`] says which lists hold
//! which recordings, being recorded or not yet complete on the GPU, and
//! an item is free once none of its lists holds a recording at or below
//! its epoch (`crate::submit::reclaim`). This is what lets descriptor
//! slots and released resources be reused without knowing which queue
//! will run a list, and what keeps one recording held open from holding
//! back what the recordings after it used.
//! [`CommandPool::retired_epoch`] is the older rule, every stamp at or
//! below the oldest held recording's epoch, which such a recording holds
//! down for good.
//!
//! **Threads.** Title threads record at once, so the pool is shared by
//! reference and takes no lock: a list is claimed by an atomic exchange,
//! then reset by the claiming thread alone; D3D12 is never called with a
//! lock held.
//!
//! **Timing.** While `PVI_FRAME_TIMING` is set, every recording also
//! writes timestamps at its start and end (`crate::submit::gpu_clock`).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_WRITEBUFFERIMMEDIATE_MODE,
    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, ID3D12CommandAllocator, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList2, ID3D12GraphicsCommandList6,
    ID3D12PipelineState,
};
use windows::core::{HSTRING, Interface};

use crate::breadcrumbs::{BreadcrumbBuffer, CommandKind, MarkerLog, ShaderHashes};
use crate::device::HostDevice;
use crate::error::{GpuError, Result};
use crate::submit::gpu_clock::GpuClock;
use crate::submit::reclaim::{Holders, Lists, Stamp};

/// The most command lists one pool makes. Grand Theft Auto VI's loads
/// keep up to about 230 lists recorded and not yet executed at once, and
/// a few more in flight.
pub const MAX_COMMAND_LISTS: u32 = 512;

/// What a list shares with the queue that runs it.
#[derive(Debug)]
pub(crate) struct ListShared {
    /// Its slot in the pool and in the breadcrumb buffer.
    pub(crate) slot: u32,
    /// The ticket of its last submission, for reports; `u64::MAX` when a
    /// submission could not be tracked (the list is never reused).
    pub(crate) retire_at: AtomicU64,
    /// Submitted, and its queue has not yet seen it complete.
    pub(crate) pending: AtomicBool,
    /// The epoch of its last recording.
    epoch: AtomicU64,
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
    /// The same list as the interface that records mesh dispatches, where
    /// the runtime has it.
    mesh: Option<ID3D12GraphicsCommandList6>,
    shared: Arc<ListShared>,
}

/// A slot of the pool: empty, being made, or holding its list.
#[derive(Debug)]
struct PoolSlot {
    /// [`EMPTY`], [`MAKING`] or [`READY`].
    state: AtomicU8,
    entry: OnceLock<Entry>,
}

/// A slot with no list, which a grower may claim.
const EMPTY: u8 = 0;
/// A slot whose list one thread is making.
const MAKING: u8 = 1;
/// A slot holding its list.
const READY: u8 = 2;

/// How many lists a pool has made and how they are used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolCounts {
    /// Lists made.
    pub lists: u32,
    /// Lists a recording holds.
    pub recording: u32,
    /// Lists whose last submission has not completed.
    pub in_flight: u32,
    /// The ceiling.
    pub ceiling: u32,
}

/// A pool of direct command lists, shared by the threads that record:
/// every method takes `&self`, and no lock is held while D3D12 makes or
/// resets a list. A list is claimed by one atomic exchange of its `busy`
/// mark, a slot grown by one exchange of its state.
#[derive(Debug)]
pub struct CommandPool {
    device: ID3D12Device,
    slots: Box<[PoolSlot]>,
    ceiling: u32,
    breadcrumbs: Arc<BreadcrumbBuffer>,
    markers: bool,
    /// The epoch of the last recording handed out (0: none yet).
    epoch: AtomicU64,
    /// The lists' timestamps, while timing is on.
    clock: Option<Arc<GpuClock>>,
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
        let slots = (0..ceiling)
            .map(|_| PoolSlot {
                state: AtomicU8::new(EMPTY),
                entry: OnceLock::new(),
            })
            .collect();
        Ok(Self {
            device: device.device().clone(),
            slots,
            ceiling,
            breadcrumbs,
            markers: device.caps().write_buffer_immediate,
            epoch: AtomicU64::new(0),
            clock: timing_clock(device.device()),
        })
    }

    /// The device its lists are made on.
    #[must_use]
    pub fn device(&self) -> &ID3D12Device {
        &self.device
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

    /// The lists made so far.
    fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.slots.iter().filter_map(|s| s.entry.get())
    }

    /// Its counts.
    #[must_use]
    pub fn counts(&self) -> PoolCounts {
        let count = |f: &dyn Fn(&ListShared) -> bool| {
            u32::try_from(self.entries().filter(|e| f(&e.shared)).count()).unwrap_or(0)
        };
        PoolCounts {
            lists: count(&|_| true),
            recording: count(&|s| s.busy.load(Ordering::SeqCst)),
            in_flight: count(&|s| s.pending.load(Ordering::SeqCst)),
            ceiling: self.ceiling,
        }
    }

    /// The epoch of the last recording handed out.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// The highest epoch whose every recording has completed on the GPU or
    /// been discarded: a stamp at or below it is read by no list. A list
    /// whose submission could not be tracked is not waited for (its device
    /// is lost).
    ///
    /// A list being handed out is marked busy before its epoch is drawn,
    /// so in between it counts with its previous, lower epoch: the answer
    /// may be low for a moment, never high.
    #[must_use]
    pub fn retired_epoch(&self) -> u64 {
        let latest = self.epoch.load(Ordering::SeqCst);
        let oldest = self
            .entries()
            .map(|e| &e.shared)
            .filter(|s| {
                let held = s.busy.load(Ordering::SeqCst) || s.pending.load(Ordering::SeqCst);
                held && s.retire_at.load(Ordering::SeqCst) != u64::MAX
            })
            .map(|s| s.epoch.load(Ordering::SeqCst))
            .min();
        oldest.map_or(latest, |e| e.saturating_sub(1).min(latest))
    }

    /// The epochs of the recordings that may still be read, written into
    /// `out`: being recorded, or submitted and not yet complete (a list
    /// whose submission could not be tracked is not counted, as in
    /// [`CommandPool::retired_epoch`]). A stamp of an epoch not among
    /// them, and no higher than [`CommandPool::epoch`], is read by no
    /// list.
    pub fn held_epochs<'a>(&self, out: &'a mut [u64; MAX_COMMAND_LISTS as usize]) -> &'a [u64] {
        let mut n = 0;
        for shared in self.entries().map(|e| &e.shared) {
            let held = shared.busy.load(Ordering::SeqCst) || shared.pending.load(Ordering::SeqCst);
            if held && shared.retire_at.load(Ordering::SeqCst) != u64::MAX && n < out.len() {
                out[n] = shared.epoch.load(Ordering::SeqCst);
                n += 1;
            }
        }
        &out[..n]
    }

    /// Which lists hold which recordings now: being recorded, or
    /// submitted and not yet complete (a list whose submission could not
    /// be tracked is not counted, as in [`CommandPool::retired_epoch`]).
    /// The last epoch handed out is read before the lists, so a list
    /// handed out meanwhile has a higher epoch than the snapshot's
    /// (`crate::submit::reclaim`, "Snapshots").
    #[must_use]
    pub fn holders(&self) -> Holders {
        let mut holders = Holders::at(self.epoch.load(Ordering::SeqCst));
        for shared in self.entries().map(|e| &e.shared) {
            let busy = shared.busy.load(Ordering::SeqCst);
            let pending = shared.pending.load(Ordering::SeqCst);
            if (busy || pending) && shared.retire_at.load(Ordering::SeqCst) != u64::MAX {
                let epoch = shared.epoch.load(Ordering::SeqCst);
                holders.hold(shared.slot, epoch, pending);
            }
        }
        holders
    }

    /// The lists submitted and not yet complete: what an item the title
    /// releases now waits for, besides the lists that used it.
    #[must_use]
    pub fn in_flight(&self) -> Lists {
        self.holders().in_flight()
    }

    /// A list to record into, reset, whose last submission has completed.
    ///
    /// # Errors
    /// [`GpuError::Full`] when every list is recording or in flight and
    /// the pool is at its ceiling; [`GpuError::Call`] when D3D12 cannot
    /// make or reset one.
    pub fn acquire(&self) -> Result<Recording> {
        let entry = match self.claim_free() {
            Some(entry) => entry,
            None => self.grow()?,
        };
        let started = self.start(entry);
        if started.is_err() {
            entry.shared.busy.store(false, Ordering::SeqCst);
        }
        started
    }

    /// A made list that no recording holds and whose last submission has
    /// completed, marked busy.
    fn claim_free(&self) -> Option<&Entry> {
        self.entries().find(|e| {
            let shared = &e.shared;
            if shared.pending.load(Ordering::SeqCst) || shared.busy.swap(true, Ordering::SeqCst) {
                return false;
            }
            // Submitted again between the two looks: hand it back.
            if shared.pending.load(Ordering::SeqCst) {
                shared.busy.store(false, Ordering::SeqCst);
                return false;
            }
            true
        })
    }

    /// Resets the claimed list `entry` and hands it out.
    fn start(&self, entry: &Entry) -> Result<Recording> {
        // SAFETY: the allocator's last submission has completed, and this
        // thread alone holds its list (claimed, or new).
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
        let epoch = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        entry.shared.epoch.store(epoch, Ordering::SeqCst);
        if let Some(clock) = &self.clock {
            clock.started(entry.shared.slot, &entry.list);
        }
        Ok(Recording {
            list: entry.list.clone(),
            mesh: entry.mesh.clone(),
            shared: Arc::clone(&entry.shared),
            addresses: self.breadcrumbs.gpu_addresses(entry.shared.slot),
            markers: self.markers,
            open: true,
            epoch,
            clock: self.clock.clone(),
        })
    }

    /// Makes one more list in an empty slot, closed and marked busy.
    fn grow(&self) -> Result<&Entry> {
        let full = GpuError::Full {
            what: "the command list pool",
            ceiling: u64::from(self.ceiling),
        };
        let (index, slot) = self
            .slots
            .iter()
            .enumerate()
            .find(|(_, s)| {
                s.state
                    .compare_exchange(EMPTY, MAKING, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            })
            .ok_or(full)?;
        let number = u32::try_from(index).unwrap_or(u32::MAX);
        let (allocator, list) = match make_list(&self.device, number) {
            Ok(made) => made,
            Err(error) => {
                slot.state.store(EMPTY, Ordering::SeqCst);
                return Err(error);
            }
        };
        let mesh = list.cast::<ID3D12GraphicsCommandList6>().ok();
        let entry = slot.entry.get_or_init(|| Entry {
            allocator,
            list,
            mesh,
            shared: Arc::new(ListShared {
                slot: number,
                retire_at: AtomicU64::new(0),
                pending: AtomicBool::new(false),
                epoch: AtomicU64::new(0),
                busy: AtomicBool::new(true),
                log: Mutex::new(MarkerLog::new()),
            }),
        });
        slot.state.store(READY, Ordering::SeqCst);
        Ok(entry)
    }
}

/// The lists' timestamps when timing is on; none (logged) if D3D12
/// refuses them.
fn timing_clock(device: &ID3D12Device) -> Option<Arc<GpuClock>> {
    if !vi_core::timing::enabled() {
        return None;
    }
    GpuClock::new(device)
        .inspect_err(|error| tracing::warn!(%error, "the GPU's time is not measured"))
        .ok()
        .map(Arc::new)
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
    mesh: Option<ID3D12GraphicsCommandList6>,
    shared: Arc<ListShared>,
    addresses: (u64, u64),
    markers: bool,
    open: bool,
    epoch: u64,
    clock: Option<Arc<GpuClock>>,
}

impl Recording {
    /// The epoch it was handed out at: what it references is stamped with
    /// this (see the module's "Epochs").
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// What it stamps the items it references with: its epoch and its
    /// list (`crate::submit::reclaim`).
    #[must_use]
    pub fn stamp(&self) -> Stamp {
        Stamp::new(self.epoch, Lists::of(self.shared.slot))
    }

    /// The list, for commands that need no marker (state, barriers).
    #[must_use]
    pub fn list(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// The same list as the interface that records mesh dispatches, or
    /// `None` where the runtime has none.
    #[must_use]
    pub fn mesh_list(&self) -> Option<&ID3D12GraphicsCommandList6> {
        self.mesh.as_ref()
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

    /// Writes `value` at host GPU address `address` once the commands
    /// before it have finished (bottom of the pipe). The address is in a
    /// buffer that is in the common or copy-destination state.
    pub fn write_when_done(&self, address: u64, value: u32) {
        self.write_marker(address, value, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT);
    }

    fn write_marker(&self, address: u64, value: u32, mode: D3D12_WRITEBUFFERIMMEDIATE_MODE) {
        let parameter = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: address,
            Value: value,
        };
        // SAFETY: writes one word of a live buffer the caller names (our
        // breadcrumb buffer, or a title buffer's home), in a state that
        // takes a copy.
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
        if let Some(clock) = &self.clock {
            clock.closing(self.shared.slot, &self.list);
        }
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

    /// Marks the list in flight, before it is executed: its queue clears
    /// the mark when the list completes.
    pub(crate) fn mark_pending(&self) {
        self.shared.pending.store(true, Ordering::SeqCst);
    }

    /// Hands the list back to its pool, in flight until its queue's fence
    /// reaches `ticket` (`u64::MAX`: never tracked, never reused).
    pub(crate) fn finish(self, ticket: u64) {
        self.shared.retire_at.store(ticket, Ordering::SeqCst);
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
        self.shared.busy.store(false, Ordering::SeqCst);
    }
}
