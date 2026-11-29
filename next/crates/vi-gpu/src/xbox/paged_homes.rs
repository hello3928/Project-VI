//! The device's paged homes (`crate::paged`): making one for a title
//! buffer in physical pages, putting its runs in the page table, seeing
//! that its pages moved, and letting it go.
//!
//! Where title memory lies comes from `vi-hle`'s console memory
//! (`TitleMemory::inspect`, `ConsoleMemory::runs`), under its lock and
//! with no system call; the heaps are opened after, with no lock held.
//! Before each submission one load of console memory's count of unmapped
//! views ([`ViewChanges`]) says whether anything may have moved; only
//! then are the live homes' runs looked up again, and a home whose runs
//! changed is made stale ([`Gpu::make_paged_stale`]): its runs leave the
//! page table for its copy, and its views are made again, on the copy.
//!
//! What the page table shows of a paged home changes under the copy-in
//! gate (`Gpu::copies`): held shared by the check before a submission,
//! whole by the release, so the two never interleave.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use vi_core::RateLimited;
use vi_memory::console::{SectionRun, ViewChanges};
use vi_memory::{SectionId, SectionOffset, TitleAddress};

use super::Gpu;
use crate::buffer::HostBuffer;
use crate::descriptor::CacheKind;
use crate::paged::{MAX_RUNS, PagedBuffer};

/// The most paged homes alive at once; past it a buffer is a copied home.
/// The title's first seconds make 64 or more (most of one run each).
pub(crate) const MAX_PAGED_HOMES: usize = 512;

/// What the page table shows of a paged home.
const SHOWS_NOTHING: u8 = 0;
const SHOWS_RUNS: u8 = 1;
const SHOWS_COPY: u8 = 2;

/// Looks up where title memory lies: the runs of `at..at + len` into the
/// array, how many, or `None` when it is not console memory in at most
/// [`MAX_RUNS`] runs.
pub(crate) type RunLookup<'a> = &'a dyn Fn(u64, u64, &mut [SectionRun; MAX_RUNS]) -> Option<usize>;

/// The live paged homes and what was last seen of console memory.
#[derive(Debug)]
pub(crate) struct PagedHomes {
    live: Mutex<Vec<(Weak<PagedBuffer>, Arc<AtomicU8>)>>,
    /// Console memory's count of unmapped views, once a home is made.
    changes: OnceLock<ViewChanges>,
    /// The count when the runs were last looked up.
    seen: AtomicU64,
    stale: RateLimited,
}

impl Default for PagedHomes {
    fn default() -> Self {
        Self {
            live: Mutex::new(Vec::with_capacity(MAX_PAGED_HOMES)),
            changes: OnceLock::new(),
            seen: AtomicU64::new(0),
            stale: RateLimited::new(
                "a paged buffer's pages were remapped; it is copied in from now on",
            ),
        }
    }
}

/// A section identity for runs not yet written.
const NO_SECTION: SectionId = match SectionId::from_raw(u32::MAX) {
    Some(id) => id,
    None => panic!("a non-zero identity"),
};

/// An empty run array.
fn no_runs() -> [SectionRun; MAX_RUNS] {
    [SectionRun {
        at: TitleAddress::new(0),
        len: 0,
        section: NO_SECTION,
        offset: SectionOffset::new(0),
    }; MAX_RUNS]
}

/// The runs of title memory `at..at + len` in the title's console memory.
fn console_runs(at: u64, len: u64, out: &mut [SectionRun; MAX_RUNS]) -> Option<usize> {
    let start = TitleAddress::new(at);
    vi_hle::runtime()
        .memory()
        .inspect(|c| c.runs(start, len, out).ok())
        .flatten()
}

impl PagedHomes {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<(Weak<PagedBuffer>, Arc<AtomicU8>)>> {
        self.live.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Paged homes alive, for the diagnostics line and tests.
    pub(crate) fn count(&self) -> usize {
        self.lock()
            .iter()
            .filter(|(w, _)| w.strong_count() > 0)
            .count()
    }

    /// The page-table state of `paged`, if it is noted.
    fn state_of(&self, paged: &PagedBuffer) -> Option<Arc<AtomicU8>> {
        self.lock()
            .iter()
            .find(|(w, _)| core::ptr::eq(w.as_ptr(), paged))
            .map(|(_, s)| Arc::clone(s))
    }
}

impl Gpu {
    /// The paged home of the title buffer of `bytes` at `start`, with
    /// `copy` as its copy, when the buffer lies in console memory in at
    /// most [`MAX_RUNS`] runs; its runs are put in the page table.
    pub(crate) fn make_paged(
        &self,
        start: u64,
        bytes: u64,
        copy: &Arc<HostBuffer>,
    ) -> Option<Arc<PagedBuffer>> {
        if self.copies.paged.count() >= MAX_PAGED_HOMES {
            return None;
        }
        let found = vi_hle::runtime().memory().inspect(|c| {
            let mut runs = no_runs();
            let count = c.runs(TitleAddress::new(start), bytes, &mut runs).ok()?;
            let with: Option<Vec<_>> = runs[..count]
                .iter()
                .map(|run| Some((*run, c.section(run.section)?)))
                .collect();
            Some((with?, c.view_changes()))
        });
        let (runs, changes) = found.flatten()?;
        let _ = self.copies.paged.changes.set(changes);
        self.paged_from(start, bytes, &runs, copy)
    }

    /// The paged home of the title buffer of `bytes` at `start` over
    /// `runs`, with `copy` as its copy; `None` (logged) when it cannot be
    /// made.
    pub(crate) fn paged_from(
        &self,
        start: u64,
        bytes: u64,
        runs: &[(SectionRun, Arc<vi_memory::Section>)],
        copy: &Arc<HostBuffer>,
    ) -> Option<Arc<PagedBuffer>> {
        let made = PagedBuffer::new(&self.device, start, bytes, runs, Arc::clone(copy));
        let paged = match made {
            Ok(paged) => Arc::new(paged),
            Err(error) => {
                tracing::debug!(%error, start, bytes, "a paged home could not be made");
                return None;
            }
        };
        let shows = Arc::new(AtomicU8::new(SHOWS_NOTHING));
        let noted = {
            let mut live = self.copies.paged.lock();
            live.retain(|(w, _)| w.strong_count() > 0);
            let room = live.len() < MAX_PAGED_HOMES;
            if room {
                live.push((Arc::downgrade(&paged), Arc::clone(&shows)));
            }
            room
        };
        if !noted {
            // Released here, with no lock held.
            drop(paged);
            return None;
        }
        if start.is_multiple_of(crate::xbox::layout::KIB_64) {
            for run in paged.runs() {
                self.pages
                    .map(self, run.resource(), run.first(), run.bytes());
            }
            shows.store(SHOWS_RUNS, Ordering::Release);
        }
        tracing::debug!(
            start,
            bytes,
            runs = runs.len(),
            "a title buffer in physical pages is read in place"
        );
        Some(paged)
    }

    /// Before a submission: when console memory unmapped a view since the
    /// last look, looks up every live paged home's runs again and makes
    /// those that changed stale. Called with the copy-in gate held shared.
    pub(crate) fn check_paged(&self) {
        let Some(changes) = self.copies.paged.changes.get() else {
            return;
        };
        let now = changes.count();
        if self.copies.paged.seen.swap(now, Ordering::AcqRel) == now {
            return;
        }
        self.recheck_paged(&console_runs);
    }

    /// Looks up every live paged home's runs with `lookup` and makes those
    /// whose runs changed stale.
    pub(crate) fn recheck_paged(&self, lookup: RunLookup<'_>) {
        let mut homes: [Option<Arc<PagedBuffer>>; MAX_PAGED_HOMES] =
            [const { None }; MAX_PAGED_HOMES];
        for (home, (weak, _)) in homes.iter_mut().zip(self.copies.paged.lock().iter()) {
            *home = weak.upgrade();
        }
        for paged in homes.iter().flatten().filter(|p| !p.is_stale()) {
            let mut runs = no_runs();
            let count = lookup(paged.title_address(), paged.bytes(), &mut runs);
            if count.is_some_and(|n| paged.shows(&runs[..n])) {
                continue;
            }
            self.make_paged_stale(paged);
        }
    }

    /// `paged`'s pages moved: it is its copy from now on. Its runs leave
    /// the page table for the copy (on a page), and its views are made
    /// again; the runs stay alive with the home, for lists that recorded
    /// them.
    pub(crate) fn make_paged_stale(&self, paged: &PagedBuffer) {
        if !paged.make_stale() {
            return;
        }
        if let Some(count) = self.copies.paged.stale.tick() {
            tracing::info!(
                count,
                title = paged.title_address(),
                bytes = paged.bytes(),
                "{}",
                self.copies.paged.stale.message()
            );
        }
        let shows = self.copies.paged.state_of(paged);
        let was = shows.as_ref().map(|s| {
            s.compare_exchange(SHOWS_RUNS, SHOWS_COPY, Ordering::AcqRel, Ordering::Acquire)
        });
        if matches!(was, Some(Ok(_))) {
            let epoch = self.pool().epoch();
            for run in paged.runs() {
                self.pages
                    .unmap(run.first(), run.bytes(), epoch, self.pool());
            }
            let copy = paged.copy();
            self.pages
                .map(self, copy.resource(), copy.title_address(), copy.bytes());
        }
        if let Some(key) = paged.key() {
            // The lists that read the views read the runs, which live as
            // long as the home.
            let _readers = self.cache(CacheKind::Views).release_resource(key.id);
        }
    }

    /// The released buffer's paged home `paged` leaves the page table; its
    /// views are kept for the lists in flight until they pass `epoch`.
    pub(crate) fn release_paged(&self, paged: &PagedBuffer, epoch: u64) {
        // No check before a submission changes what the page table shows
        // meanwhile.
        let _whole = self
            .copies
            .gate
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(shows) = self.copies.paged.state_of(paged) else {
            return;
        };
        match shows.swap(SHOWS_NOTHING, Ordering::AcqRel) {
            SHOWS_RUNS => {
                for run in paged.runs() {
                    self.pages
                        .unmap(run.first(), run.bytes(), epoch, self.pool());
                }
            }
            SHOWS_COPY => {
                let copy = paged.copy();
                self.pages
                    .unmap(copy.title_address(), copy.bytes(), epoch, self.pool());
            }
            _ => {}
        }
    }
}
