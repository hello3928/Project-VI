//! Gaps: the moments when title memory that stays mapped for the title
//! shows nothing, because its views are being changed, and the fault
//! handler that waits them out.
//!
//! On the console, changing a page mapping is a page table write: a thread
//! using a page next to the ones being changed never notices, and one
//! using a page that is mapped again sees the old memory or the new, never
//! none. On Windows a view cannot be cut or replaced in place: unmapping
//! part of a view unmaps all of it and maps the parts that stay again
//! (`Arena::unmap`). Physical pages are mapped one view per page, so
//! changing them never cuts a view (`ConsoleMemory::map_pages`), but a
//! committed allocation is one view, and decommitting part of it, or
//! mapping physical pages over part of it, cuts it. In between, the parts
//! that stay show nothing, and a title thread that touches one then
//! faults, although for the title its memory never went away. The title
//! does neither in the runs measured; this handler is for when it does.
//!
//! So every cut holds a [`Gap`] over the view it cuts, and a vectored
//! exception handler, registered by the first gap opened while console
//! memory exists and removed with the last console memory
//! ([`GapHandler`]), looks at each access violation: at an address in an
//! open gap it waits for the gap to close (at most [`MAX_GAP_WAIT`]); at
//! an address in an open or recent gap that is mapped for the access by
//! then, it runs the instruction again. An address still empty is looked
//! at again if a new gap opened meanwhile (the next change may have
//! begun), at most `MAX_SCANS` times. Any other fault, and one at an
//! address the change left empty, goes on to the next handler, so a title
//! touching memory it unmapped still crashes and is reported. One thread
//! retries one address in one gap at most [`MAX_RETRIES`] times. Until a
//! view is cut no handler is registered, and nothing of ours runs on a
//! fault.
//!
//! Gaps live in a ring of [`RECENT_GAPS`] slots, so a fault taken during a
//! gap that closed before the handler ran is still recognised, unless that
//! many gaps opened since (then the fault goes on, as without the
//! handler). The handler reads atomics, its thread's last retry, the clock
//! and one address's state; it takes no lock and allocates nothing.
//!
//! Its state is the crate's second process-wide value (after section
//! identities): a vectored handler gets no context of its own, and a
//! process has one set of them.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::error::Result;
use crate::os;
use crate::units::TitleAddress;

/// Gaps remembered, open or closed.
pub const RECENT_GAPS: usize = 64;

/// The longest the handler waits for a gap to close.
pub const MAX_GAP_WAIT: Duration = Duration::from_secs(1);

/// The most times one thread runs one instruction again for one address
/// and gap.
pub const MAX_RETRIES: u32 = 1_000;

/// The most times the handler looks at the gaps again for one fault,
/// because new ones opened while it looked.
const MAX_SCANS: usize = 16;

/// A slot's state while its range is written.
const WRITING: u64 = u64::MAX;
/// The state bit of an open gap; the rest is its generation.
const OPEN: u64 = 1;

/// One gap: `[start, end)`, under `state` (0 for a slot never used).
struct Slot {
    state: AtomicU64,
    start: AtomicU64,
    end: AtomicU64,
}

impl Slot {
    const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            start: AtomicU64::new(0),
            end: AtomicU64::new(0),
        }
    }

    /// Makes the slot gap `generation`, open over `[start, end)`.
    fn open(&self, generation: u64, start: u64, end: u64) {
        self.state.store(WRITING, Ordering::Relaxed);
        fence(Ordering::Release);
        self.start.store(start, Ordering::Relaxed);
        self.end.store(end, Ordering::Relaxed);
        self.state.store(generation << 1 | OPEN, Ordering::Release);
    }

    /// Closes gap `generation`, unless a newer gap has taken the slot.
    fn close(&self, generation: u64) {
        let _ = self.state.compare_exchange(
            generation << 1 | OPEN,
            generation << 1,
            Ordering::Release,
            Ordering::Relaxed,
        );
    }

    /// The gap's state if it covers `address`; read like a sequence lock,
    /// so a slot taken by a newer gap meanwhile counts as no gap.
    fn covering(&self, address: u64) -> Option<u64> {
        let before = self.state.load(Ordering::Acquire);
        if before == 0 || before == WRITING {
            return None;
        }
        let (start, end) = (
            self.start.load(Ordering::Relaxed),
            self.end.load(Ordering::Relaxed),
        );
        fence(Ordering::Acquire);
        let after = self.state.load(Ordering::Relaxed);
        if after >> 1 != before >> 1 {
            return None;
        }
        (start <= address && address < end).then_some(after)
    }

    /// Waits until the gap in `state` is no longer open here, at most
    /// [`MAX_GAP_WAIT`].
    fn wait_closed(&self, state: u64) {
        let deadline = Instant::now() + MAX_GAP_WAIT;
        while self.state.load(Ordering::Acquire) == state && Instant::now() < deadline {
            std::thread::yield_now();
        }
    }
}

/// What the handler and the gaps share.
struct Gaps {
    slots: [Slot; RECENT_GAPS],
    /// Gaps opened so far; the newest one's generation.
    opened: AtomicU64,
    /// Faults whose instruction ran again.
    retried: AtomicU64,
    /// Console memories alive, and the handler's registration (0 while
    /// none).
    handler: Mutex<(usize, usize)>,
}

static GAPS: Gaps = Gaps {
    slots: [const { Slot::new() }; RECENT_GAPS],
    opened: AtomicU64::new(0),
    retried: AtomicU64::new(0),
    handler: Mutex::new((0, 0)),
};

thread_local! {
    /// The address this thread last retried, the gap it was in, and how
    /// many times in a row.
    static LAST_RETRY: Cell<(u64, u64, u32)> = const { Cell::new((0, 0, 0)) };
}

/// A range that may show nothing for a moment; open until dropped.
#[derive(Debug)]
#[must_use = "a gap is open only while it is held"]
pub(crate) struct Gap {
    slot: usize,
    generation: u64,
}

impl Gap {
    /// Opens a gap over `[at, at + len)`, registering the fault handler
    /// first if no gap has yet.
    ///
    /// # Errors
    /// [`crate::MemoryError::Os`] when the system refuses the handler; no
    /// gap is open then.
    pub(crate) fn open(at: TitleAddress, len: u64) -> Result<Self> {
        register()?;
        let generation = GAPS.opened.fetch_add(1, Ordering::SeqCst) + 1;
        let slot = usize::try_from(generation % RECENT_GAPS as u64).unwrap_or(0);
        GAPS.slots[slot].open(generation, at.get(), at.get().saturating_add(len));
        Ok(Self { slot, generation })
    }
}

impl Drop for Gap {
    fn drop(&mut self) {
        GAPS.slots[self.slot].close(self.generation);
    }
}

/// The fault handler's registration, shared by every console memory: the
/// first gap registers it, the last console memory dropped removes it.
#[derive(Debug)]
pub(crate) struct GapHandler(());

impl GapHandler {
    /// Counts one more console memory, which may open gaps.
    pub(crate) fn claim() -> Self {
        let mut handler = GAPS.handler.lock().unwrap_or_else(PoisonError::into_inner);
        handler.0 += 1;
        Self(())
    }
}

impl Drop for GapHandler {
    fn drop(&mut self) {
        let mut handler = GAPS.handler.lock().unwrap_or_else(PoisonError::into_inner);
        handler.0 -= 1;
        if handler.0 == 0 && handler.1 != 0 {
            os::remove_fault_handler(handler.1);
            handler.1 = 0;
        }
    }
}

/// Registers the handler unless it is.
fn register() -> Result<()> {
    let mut handler = GAPS.handler.lock().unwrap_or_else(PoisonError::into_inner);
    debug_assert!(handler.0 > 0, "gaps open while console memory exists");
    if handler.1 == 0 {
        handler.1 = os::add_fault_handler()?;
        tracing::info!("a committed view is cut: the remap fault handler is registered");
    }
    Ok(())
}

/// Whether the fault handler is registered now.
#[must_use]
pub fn fault_handler_registered() -> bool {
    GAPS.handler
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .1
        != 0
}

/// Faults whose instruction ran again after a gap, in this process.
#[must_use]
pub fn retried_faults() -> u64 {
    GAPS.retried.load(Ordering::Relaxed)
}

/// The handler's decision for an access violation at `address` (a write
/// when `write`): whether the instruction runs again.
pub(crate) fn should_retry(address: u64, write: bool) -> bool {
    let Ok(at) = usize::try_from(address) else {
        return false;
    };
    for _ in 0..MAX_SCANS {
        let opened = GAPS.opened.load(Ordering::SeqCst);
        let Some(generation) = wait_out(address) else {
            return false;
        };
        if os::accessible(at, write) {
            if !within_budget(address, generation) {
                return false;
            }
            GAPS.retried.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        // Empty with no gap opened since the scan began: the change left
        // it empty, and the fault is the title's.
        if GAPS.opened.load(Ordering::SeqCst) == opened {
            return false;
        }
    }
    false
}

/// The newest gap covering `address`, once every open one covering it has
/// closed; `None` when no recent gap covers it.
fn wait_out(address: u64) -> Option<u64> {
    let mut newest = None;
    for slot in &GAPS.slots {
        if let Some(state) = slot.covering(address) {
            if state & OPEN != 0 {
                slot.wait_closed(state);
            }
            newest = newest.max(Some(state >> 1));
        }
    }
    newest
}

/// Counts a retry of `address` in gap `generation` by this thread; false
/// past [`MAX_RETRIES`] in a row.
fn within_budget(address: u64, generation: u64) -> bool {
    LAST_RETRY.with(|last| {
        let (was_at, was_in, count) = last.get();
        let count = if (was_at, was_in) == (address, generation) {
            count.saturating_add(1)
        } else {
            1
        };
        last.set((address, generation, count));
        count <= MAX_RETRIES
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gap_covers_its_range_while_open_and_after_it_closes() {
        let (slot, base) = (Slot::new(), 0x7_0000_0000_u64);
        assert_eq!(slot.covering(base), None, "a slot never used");
        slot.open(5, base, base + 0x2_0000);
        assert_eq!(slot.covering(base + 0x1_ffff), Some(5 << 1 | OPEN));
        assert_eq!(slot.covering(base + 0x2_0000), None);
        assert_eq!(slot.covering(base - 1), None);
        slot.close(4);
        assert_eq!(
            slot.covering(base),
            Some(5 << 1 | OPEN),
            "an older gap's close"
        );
        slot.close(5);
        assert_eq!(slot.covering(base), Some(5 << 1));
        slot.wait_closed(5 << 1 | OPEN);
    }

    #[test]
    fn an_address_in_no_gap_is_not_retried() {
        // The top of the user address space: no gap ever covers it.
        assert!(!should_retry(0x7fff_ffff_0000, true));
    }

    #[test]
    fn a_thread_retries_one_address_in_one_gap_a_bounded_number_of_times() {
        for _ in 0..MAX_RETRIES {
            assert!(within_budget(0x1234_0000, 7));
        }
        assert!(!within_budget(0x1234_0000, 7));
        assert!(within_budget(0x1234_0000, 8), "a new gap starts again");
    }
}
