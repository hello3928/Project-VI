//! The console's memory model on sections: what `xmem.dll` gives the
//! title (reservations of address space, committed memory, physical pages
//! and their mappings), with every byte in a section so that the GPU can
//! later see the same memory (docs/architecture.md, "The central
//! decision").
//!
//! - **Arenas.** Title GPU memory lives in two title spaces reserved for
//!   it: a large one between 4 GiB and 2^40 (where the console keeps title
//!   memory; ray-tracing structures must lie below 2^40), reserved when
//!   [`ConsoleMemory`] is made, and a small one below 4 GiB for memory the
//!   title asks to have 32-bit addresses, reserved on first use.
//! - **Reservations** are ranges of an arena the title owns
//!   ([`ConsoleMemory::reserve`]). Committing part of one
//!   ([`ConsoleMemory::commit`]) makes committed sections and maps them
//!   there; a view of a section made this way lives until it is unmapped.
//! - **Physical pages** ([`ConsoleMemory::allocate_pages`]) are 64 KiB
//!   pages of committed sections, each section at most
//!   [`MAX_PIECE_BYTES`] (the largest a D3D12 heap opened on a section can
//!   be, `SPIKE.md`), so a large allocation is several sections. Mapping
//!   them in a reservation ([`ConsoleMemory::map_pages`], or as what other
//!   addresses show, [`ConsoleMemory::map_shown`], for tiled resources)
//!   maps one view per page, so that unmapping or replacing any of them later leaves
//!   every other page as it is (`gaps`); the same page mapped at two
//!   addresses is two views of one section: aliasing. Pages are also
//!   written by number, mapped or not ([`write_physical`], for
//!   `DirectStorage`).
//! - **Runs.** Where a range lies ([`ConsoleMemory::runs`]): runs of
//!   pages showing consecutive pages of one section, which the GPU side
//!   opens a heap over each (`Section::view`); they hold until
//!   [`ConsoleMemory::view_changes`], the count of views unmapped, moves.
//! - **Lifetimes.** A section lives while a page number of it is held or
//!   a view shows it, and no longer; releasing a reservation unmaps every
//!   view in it. Dropping [`ConsoleMemory`] releases everything.
//!
//! - **Gaps.** A view cannot be cut in place. Physical pages are one view
//!   each and never are, but a committed allocation's view is cut when
//!   part of it is decommitted or has physical pages mapped over it, and
//!   its other parts are empty for that moment; a fault handler,
//!   registered by the first such cut, waits those moments out for the
//!   title's other threads (`gaps`).
//!
//! Every table has a ceiling ([`MAX_SECTIONS`], [`MAX_RESERVATIONS`],
//! [`Limits::physical_pages`], [`Limits::views`]), is allocated once
//! and refuses past it; [`ConsoleMemory::stats`] counts what each holds,
//! the most views held at once, the views refused, and the views made by
//! what each was made for (committed runs, physical pages, cut parts).
//!
//! What this module does not do: open sections as GPU heaps. Opening one
//! is [`ConsoleMemory::open_gpu_heap`], which nothing calls yet: on the
//! driver measured, a heap opened from a section keeps the section's
//! commit charged until Windows restarts (`SPIKE.md`). It is CPU-side
//! only, and takes `&mut self`: the caller serialises calls.

mod arena;
pub(crate) mod gaps;
mod page_io;
mod physical;
mod runs;
mod sections;

#[cfg(test)]
mod tests;

use std::sync::Arc;

pub use gaps::{MAX_GAP_WAIT, RECENT_GAPS, fault_handler_registered, retried_faults};
pub use page_io::{PhysicalPage, write_physical};
pub use physical::PageNumber;
pub use runs::{SectionRun, ViewChanges};
pub use sections::ViewsMade;

use crate::error::{MemoryError, Result};
use crate::gpu::{GpuDevice, MAX_HEAP_BYTES, SectionHeap};
use crate::section::{Backing, Section};
use crate::space::{MAX_SPACE_BYTES, TitleSpace};
use crate::units::{PAGE_SIZE, SectionId, SectionOffset, TitleAddress, check_aligned, check_size};
use arena::Arena;
use gaps::GapHandler;
use physical::PageSlots;
use sections::{Made, Sections};

/// The most sections console memory holds at once.
pub const MAX_SECTIONS: usize = 4_096;

/// The most pages one [`ConsoleMemory::map_shown`] maps.
pub const MAX_SHOWN_PAGES: usize = 64;

/// The most reservations one arena holds at once.
pub const MAX_RESERVATIONS: usize = 16_384;

/// The largest section made for console memory: the largest a D3D12 heap
/// opened on a section can be.
pub const MAX_PIECE_BYTES: u64 = MAX_HEAP_BYTES;

/// The lowest address of the large arena.
pub const HIGH_ARENA_LOWEST: u64 = 4 << 30;

/// The end of the large arena's range: addresses stay below 2^40.
pub const HIGH_ARENA_END: u64 = 1 << 40;

/// The lowest address of the arena for 32-bit addresses.
pub const LOW_ARENA_LOWEST: u64 = PAGE_SIZE;

/// The end of the arena for 32-bit addresses.
pub const LOW_ARENA_END: u64 = 4 << 30;

/// The most views console memory holds at once: each costs the system
/// about 300 bytes of kernel memory (`examples/view_cost.rs`), so this
/// is about 80 MiB, and it is the console's 16 GiB of physical pages
/// each mapped once.
pub const MAX_VIEWS: usize = 1 << 18;

/// The smallest arena for 32-bit addresses tried when a larger one finds
/// no room.
const MIN_LOW_ARENA_BYTES: u64 = 64 << 20;

/// How many sizes, halving, are tried for the arena for 32-bit addresses.
const LOW_ARENA_TRIES: u32 = 5;

/// How large console memory may grow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The large arena's size.
    pub high_bytes: u64,
    /// The size first tried for the arena for 32-bit addresses.
    pub low_bytes: u64,
    /// The most physical pages held at once.
    pub physical_pages: usize,
    /// The most views mapped at once.
    pub views: usize,
}

impl Limits {
    /// What the title gets: a 64 GiB arena (all a page table covers), a
    /// 1 GiB one below 4 GiB, 16 GiB of physical pages (the console's
    /// whole memory), and [`MAX_VIEWS`] views.
    pub const CONSOLE: Self = Self {
        high_bytes: MAX_SPACE_BYTES,
        low_bytes: 1 << 30,
        physical_pages: 1 << 18,
        views: MAX_VIEWS,
    };
}

/// Which arena a reservation goes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// The large arena, from 4 GiB to 2^40.
    Anywhere,
    /// The arena below 4 GiB.
    Below4GiB,
}

/// A reservation the title holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reservation {
    /// Its first address.
    pub at: TitleAddress,
    /// Its length in bytes.
    pub len: u64,
    /// The title's description of the memory (`XMemVirtualAlloc`'s
    /// flags), kept for queries.
    pub flags: u64,
}

/// What console memory holds now, and its ceilings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MemoryStats {
    /// Sections alive.
    pub sections: usize,
    /// Their bytes together (all committed).
    pub section_bytes: u64,
    /// Views mapped in both arenas.
    pub views: usize,
    /// The most views mapped at once so far.
    pub peak_views: usize,
    /// The most that may be ([`Limits::views`]).
    pub view_ceiling: usize,
    /// New views refused at that ceiling so far.
    pub refused_views: u64,
    /// Views made so far, by what each was made for.
    pub views_made: ViewsMade,
    /// Reservations in both arenas.
    pub reservations: usize,
    /// Physical page numbers held by the title.
    pub physical_pages: usize,
    /// The most physical pages it may hold.
    pub physical_page_ceiling: usize,
    /// Faults in a gap whose instruction ran again, in this process
    /// ([`retried_faults`]).
    pub retried_faults: u64,
}

/// The console's memory: arenas, reservations, sections and physical
/// pages.
#[derive(Debug)]
pub struct ConsoleMemory {
    high: Arena,
    low: Option<Arena>,
    low_bytes: u64,
    pages: PageSlots,
    sections: Sections,
    /// Dropped last, when no view of this memory is left.
    _gaps: GapHandler,
}

impl ConsoleMemory {
    /// Console memory within `limits`, with its large arena reserved.
    ///
    /// # Errors
    /// Size errors for the limits; [`MemoryError::Os`] when the system
    /// finds no room for the arena.
    pub fn new(limits: Limits) -> Result<Self> {
        let gaps = GapHandler::claim();
        let high = TitleSpace::reserve_within(
            TitleAddress::new(HIGH_ARENA_LOWEST),
            TitleAddress::new(HIGH_ARENA_END),
            limits.high_bytes,
        )?;
        check_size(limits.low_bytes, LOW_ARENA_END, "low arena size")?;
        tracing::debug!(base = %high.base(), len = high.len(), "console memory arena reserved");
        Ok(Self {
            high: Arena::new(high),
            low: None,
            low_bytes: limits.low_bytes,
            pages: PageSlots::new(limits.physical_pages),
            sections: Sections::new(limits.views),
            _gaps: gaps,
        })
    }

    /// What it holds now.
    #[must_use]
    pub fn stats(&self) -> MemoryStats {
        let reservations = self.arenas().map(Arena::reservation_count).sum();
        let views = self.sections.views();
        debug_assert_eq!(
            views.now,
            self.arenas().map(|a| a.space().view_count()).sum::<usize>(),
            "every view is counted"
        );
        MemoryStats {
            sections: self.sections.count(),
            section_bytes: self.sections.bytes(),
            views: views.now,
            peak_views: views.peak,
            view_ceiling: views.ceiling,
            refused_views: views.refused,
            views_made: views.made,
            reservations,
            physical_pages: self.pages.used(),
            physical_page_ceiling: self.pages.capacity(),
            retried_faults: retried_faults(),
        }
    }

    /// Reserves `len` bytes (a non-zero multiple of 64 KiB): at `at`, which
    /// must be free in an arena, or where `placement`'s arena has room at a
    /// multiple of `alignment` (a power of two; 64 KiB at least).
    ///
    /// # Errors
    /// Size and alignment errors; [`MemoryError::NotReserved`] for an `at`
    /// in no arena; [`MemoryError::Overlaps`], [`MemoryError::NoRoom`],
    /// [`MemoryError::ReservationsFull`]; [`MemoryError::Os`] when the
    /// arena below 4 GiB finds no room.
    pub fn reserve(
        &mut self,
        at: Option<TitleAddress>,
        len: u64,
        alignment: u64,
        placement: Placement,
        flags: u64,
    ) -> Result<TitleAddress> {
        check_size(len, MAX_SPACE_BYTES, "reservation length")?;
        let alignment = check_alignment(alignment)?;
        let arena = match at {
            Some(at) => {
                check_aligned(at.get(), "reservation address")?;
                self.arena_holding(at, len)?
            }
            None => self.arena_for(placement)?,
        };
        let at = match at {
            Some(at) => at,
            None => arena.place(len, alignment)?,
        };
        arena.insert(Reservation { at, len, flags })?;
        tracing::trace!(%at, len, flags, "reserved");
        Ok(at)
    }

    /// Commits `[at, at + len)`, inside one reservation: every page of it
    /// that shows nothing gets a new committed section, one per run of such
    /// pages (split at [`MAX_PIECE_BYTES`]). Pages already showing memory
    /// keep it.
    ///
    /// # Errors
    /// Alignment errors; [`MemoryError::NotReserved`];
    /// [`MemoryError::SectionsFull`]; [`MemoryError::ViewsFull`];
    /// [`MemoryError::Os`] when the system refuses (at the commit limit,
    /// say). Runs committed before the error stay committed.
    pub fn commit(&mut self, at: TitleAddress, len: u64) -> Result<()> {
        let (arena, sections) = self.reserved(at, len)?;
        let pages = len / PAGE_SIZE;
        let mut page = 0;
        // Each pass ends a run, so there are at most `pages` passes.
        while page < pages {
            let start = TitleAddress::new(at.get() + page * PAGE_SIZE);
            let mapped = arena.space().lookup(start).is_some();
            let run = (page + 1..pages)
                .take_while(|&p| {
                    let next = TitleAddress::new(at.get() + p * PAGE_SIZE);
                    arena.space().lookup(next).is_some() == mapped
                })
                .count() as u64
                + 1;
            if !mapped {
                commit_run(arena, sections, start, run * PAGE_SIZE)?;
            }
            page += run;
        }
        Ok(())
    }

    /// Reserves and commits `len` bytes, as [`ConsoleMemory::reserve`] and
    /// [`ConsoleMemory::commit`] do; on an error nothing is left.
    ///
    /// # Errors
    /// As [`ConsoleMemory::reserve`] and [`ConsoleMemory::commit`].
    pub fn allocate(
        &mut self,
        len: u64,
        alignment: u64,
        placement: Placement,
        flags: u64,
    ) -> Result<TitleAddress> {
        let at = self.reserve(None, len, alignment, placement, flags)?;
        if let Err(error) = self.commit(at, len) {
            if let Err(again) = self.release(at) {
                tracing::warn!(%again, %at, "releasing a failed allocation failed");
            }
            return Err(error);
        }
        Ok(at)
    }

    /// Releases the reservation starting at `at`: unmaps every view in it
    /// and forgets it. Returns what it was.
    ///
    /// # Errors
    /// [`MemoryError::NotReserved`] when no reservation starts at `at`;
    /// [`MemoryError::Os`] when the system refuses an unmap (the
    /// reservation stays).
    pub fn release(&mut self, at: TitleAddress) -> Result<Reservation> {
        let not_reserved = MemoryError::NotReserved { at, len: 0 };
        let (arena, sections) = self.reserved(at, PAGE_SIZE)?;
        let reservation = *arena
            .containing(at, PAGE_SIZE)
            .filter(|r| r.at == at)
            .ok_or(not_reserved)?;
        arena.unmap(sections, at, reservation.len)?;
        arena.remove(at);
        tracing::trace!(%at, len = reservation.len, "released");
        Ok(reservation)
    }

    /// Unmaps whatever `[at, at + len)`, inside one reservation, shows. A
    /// section that nothing keeps then is dropped.
    ///
    /// # Errors
    /// Alignment errors; [`MemoryError::NotReserved`]; [`MemoryError::Os`]
    /// when the system refuses.
    pub fn unmap(&mut self, at: TitleAddress, len: u64) -> Result<()> {
        let (arena, sections) = self.reserved(at, len)?;
        arena.unmap(sections, at, len)
    }

    /// Decommits `[at, at + len)`, any bytes inside one reservation (`len`
    /// 0: from `at` to the reservation's end): unmaps the whole pages in
    /// it, as [`ConsoleMemory::unmap`] does.
    ///
    /// A page the range covers only in part stays committed. Windows
    /// decommits every page a range touches, but a page here is 64 KiB
    /// while the title counts in 4 KiB, so the rest of a page at either
    /// end may hold what the title still uses; whether the console would
    /// drop it is not known, and keeping it is the safe choice (logged at
    /// debug).
    ///
    /// # Errors
    /// [`MemoryError::NotReserved`] when the range is not inside one
    /// reservation; [`MemoryError::Os`] when the system refuses.
    pub fn decommit(&mut self, at: TitleAddress, len: u64) -> Result<()> {
        let not_reserved = MemoryError::NotReserved { at, len };
        let reservation = self.reservation(at).ok_or(not_reserved.clone())?;
        let reservation_end = reservation.at.get() + reservation.len;
        let end = match len {
            0 => reservation_end,
            _ => at.get().checked_add(len).ok_or(not_reserved.clone())?,
        };
        if end > reservation_end {
            return Err(not_reserved);
        }
        let first = at.get().next_multiple_of(PAGE_SIZE);
        let last = end / PAGE_SIZE * PAGE_SIZE;
        if first != at.get() || last != end {
            tracing::debug!(
                %at,
                len,
                whole_pages = last.saturating_sub(first) / PAGE_SIZE,
                "a decommit covers part of a 64 KiB page; that page stays committed"
            );
        }
        if last <= first {
            return Ok(());
        }
        self.unmap(TitleAddress::new(first), last - first)
    }

    /// Gives the title `out.len()` physical pages of new committed
    /// sections and writes their numbers to `out`; all or nothing.
    ///
    /// # Errors
    /// [`MemoryError::BadSize`] for none; [`MemoryError::PagesExhausted`]
    /// past [`Limits::physical_pages`]; [`MemoryError::SectionsFull`];
    /// [`MemoryError::Os`] when the system refuses (at the commit limit).
    pub fn allocate_pages(&mut self, out: &mut [PageNumber]) -> Result<()> {
        let count = u64::try_from(out.len()).unwrap_or(u64::MAX);
        let free = u64::try_from(self.pages.free()).unwrap_or(u64::MAX);
        if count == 0 {
            return Err(MemoryError::BadSize {
                what: "physical page count",
                value: 0,
                ceiling: free,
            });
        }
        if count > free {
            return Err(MemoryError::PagesExhausted { asked: count, free });
        }
        let per_piece = MAX_PIECE_BYTES / PAGE_SIZE;
        let pieces = usize::try_from(count.div_ceil(per_piece)).unwrap_or(usize::MAX);
        if pieces > self.sections.room() {
            return Err(MemoryError::SectionsFull {
                ceiling: MAX_SECTIONS,
            });
        }
        let mut given = 0;
        let result = self.give_pages(out, &mut given);
        if result.is_err() {
            self.take_back(&out[..given]);
        }
        result
    }

    /// Frees the physical pages `pages`; all or nothing. A page still
    /// mapped stays readable through its views until they are unmapped.
    ///
    /// # Errors
    /// [`MemoryError::UnknownPage`] when one is not allocated; nothing is
    /// freed then.
    pub fn free_pages(&mut self, pages: &[PageNumber]) -> Result<()> {
        for &number in pages {
            self.pages.get(number)?;
        }
        self.take_back(pages);
        Ok(())
    }

    /// Maps the physical pages `pages` at `at`, one after another, in
    /// place of what `[at, at + pages.len() * 64 KiB)` shows; the range
    /// lies in one reservation. Each page is a view of its own: a page that
    /// shows the same page already stays as it is, any other is unmapped
    /// and mapped anew, alone, so the pages beside it never show nothing.
    /// Committed memory in the range goes first: a view of it lying in the
    /// range goes whole, one reaching outside is cut (`gaps`).
    ///
    /// # Errors
    /// [`MemoryError::UnknownPage`] or [`MemoryError::NotReserved`], with
    /// nothing changed; [`MemoryError::ViewsFull`], or [`MemoryError::Os`]
    /// when the system refuses, with the range left unmapped.
    pub fn map_pages(&mut self, at: TitleAddress, pages: &[PageNumber]) -> Result<()> {
        let len = u64::try_from(pages.len())
            .ok()
            .and_then(|n| n.checked_mul(PAGE_SIZE))
            .ok_or(MemoryError::NotReserved { at, len: u64::MAX })?;
        check_aligned(at.get(), "address")?;
        if len == 0 {
            return Ok(());
        }
        for &number in pages {
            self.pages.get(number)?;
        }
        let Self {
            high,
            low,
            sections,
            pages: slots,
            ..
        } = self;
        let slots = &*slots;
        let arena = reserved_in(high, low.as_mut(), at, len)?;
        let mapped = arena
            .unmap_wide(sections, at, len)
            .and_then(|()| map_each(arena, sections, slots, at, pages));
        if mapped.is_err()
            && let Err(again) = arena.unmap(sections, at, len)
        {
            tracing::warn!(%again, %at, "unmapping a failed mapping failed");
        }
        mapped
    }

    /// Maps at `at`, page after page, the pages `sources` show: page `k`
    /// of the range shows what page-aligned `sources[k]` shows (the same
    /// section page, so the two addresses alias it), in place of what
    /// `[at, at + sources.len() * 64 KiB)` showed; the range lies in one
    /// reservation, and a source may be named more than once. Each page is
    /// a view of its own, as [`ConsoleMemory::map_pages`] makes them, so
    /// pages beside a changed one never show nothing. This is a tiled
    /// resource's page mapping: pages of a pool, wherever the title mapped
    /// them, shown again in the resource's range.
    ///
    /// # Errors
    /// Alignment errors; [`MemoryError::NotMapped`] for a source that
    /// shows nothing; [`MemoryError::BadSize`] past
    /// [`MAX_SHOWN_PAGES`] sources; [`MemoryError::NotReserved`]; all with
    /// nothing changed. [`MemoryError::ViewsFull`], or [`MemoryError::Os`]
    /// when the system refuses, with the range left unmapped.
    pub fn map_shown(&mut self, at: TitleAddress, sources: &[TitleAddress]) -> Result<()> {
        check_aligned(at.get(), "address")?;
        if sources.len() > MAX_SHOWN_PAGES {
            return Err(MemoryError::BadSize {
                what: "pages mapped from what other addresses show",
                value: u64::try_from(sources.len()).unwrap_or(u64::MAX),
                ceiling: MAX_SHOWN_PAGES as u64,
            });
        }
        if sources.is_empty() {
            return Ok(());
        }
        let mut shown: [(Option<SectionId>, SectionOffset); MAX_SHOWN_PAGES] =
            [(None, SectionOffset::new(0)); MAX_SHOWN_PAGES];
        for (to, &from) in shown.iter_mut().zip(sources) {
            check_aligned(from.get(), "source address")?;
            let (id, offset) = self
                .lookup(from)
                .ok_or(MemoryError::NotMapped { at: from })?;
            *to = (Some(id), offset);
        }
        let len = sources.len() as u64 * PAGE_SIZE;
        let Self {
            high,
            low,
            sections,
            ..
        } = self;
        let arena = reserved_in(high, low.as_mut(), at, len)?;
        let shown = &shown[..sources.len()];
        let mapped = arena.unmap_wide(sections, at, len).and_then(|()| {
            (0_u64..).zip(shown).try_for_each(|(k, &(id, offset))| {
                let address = TitleAddress::new(at.get() + k * PAGE_SIZE);
                let id = id.ok_or(MemoryError::NotMapped { at: address })?;
                map_page(arena, sections, address, id, offset.get())
            })
        });
        if mapped.is_err()
            && let Err(again) = arena.unmap(sections, at, len)
        {
            tracing::warn!(%again, %at, "unmapping a failed mapping failed");
        }
        mapped
    }

    /// The reservation holding `at`, if any.
    #[must_use]
    pub fn reservation(&self, at: TitleAddress) -> Option<Reservation> {
        self.arenas().find_map(|a| a.containing(at, 1)).copied()
    }

    /// Whether `at` lies in one of the arenas.
    #[must_use]
    pub fn contains(&self, at: TitleAddress) -> bool {
        self.arenas().any(|a| a.space().contains(at, 1))
    }

    /// The section and offset shown at `at`, if any.
    #[must_use]
    pub fn lookup(&self, at: TitleAddress) -> Option<(SectionId, SectionOffset)> {
        self.arenas().find_map(|a| a.space().lookup(at))
    }

    /// Writes to `out` where the pages holding `[at, at + len)` lie, as
    /// runs of consecutive pages of one section, in address order; how
    /// many (`runs`). They hold until [`ConsoleMemory::view_changes`]
    /// counts on.
    ///
    /// # Errors
    /// [`MemoryError::BadSize`] for an empty range or more runs than
    /// `out` holds; [`MemoryError::NotMapped`] for a page showing nothing.
    pub fn runs(&self, at: TitleAddress, len: u64, out: &mut [SectionRun]) -> Result<usize> {
        runs::runs_of(|page| self.lookup(page), at, len, out)
    }

    /// The count of views of console memory unmapped so far, shared: what
    /// [`ConsoleMemory::runs`] gave holds while it stays the same.
    #[must_use]
    pub fn view_changes(&self) -> ViewChanges {
        self.sections.changes().clone()
    }

    /// Copies `data` into title memory at `at`.
    ///
    /// # Errors
    /// [`MemoryError::NotMapped`] when some byte shows nothing.
    pub fn write(&mut self, at: TitleAddress, data: &[u8]) -> Result<()> {
        let len = u64::try_from(data.len()).unwrap_or(u64::MAX);
        let space = self.space_mut(at, len)?;
        space.write(at, data)
    }

    /// Copies title memory at `at` into `out`.
    ///
    /// # Errors
    /// [`MemoryError::NotMapped`] when some byte shows nothing.
    pub fn read(&self, at: TitleAddress, out: &mut [u8]) -> Result<()> {
        let len = u64::try_from(out.len()).unwrap_or(u64::MAX);
        let space = self
            .arenas()
            .map(Arena::space)
            .find(|s| s.contains(at, len))
            .ok_or(MemoryError::NotMapped { at })?;
        space.read(at, out)
    }

    /// The section `id`, for opening it on the GPU.
    #[must_use]
    pub fn section(&self, id: SectionId) -> Option<Arc<Section>> {
        self.sections.get(id).map(Arc::clone)
    }

    /// Opens section `id` as a D3D12 heap on `device`, from a view's
    /// address ([`GpuDevice::open_section`]), which releases its commit
    /// with the heap (`examples/leak_probe_address.rs`, `SPIKE.md`).
    ///
    /// # Errors
    /// [`MemoryError::OutOfRange`] for an unknown section; as
    /// [`GpuDevice::open_section`].
    pub fn open_gpu_heap(&self, device: &GpuDevice, id: SectionId) -> Result<SectionHeap> {
        let section = self.section(id).ok_or(MemoryError::OutOfRange {
            what: "the section table",
            start: u64::from(id.get()),
            len: 0,
        })?;
        device.open_section(section)
    }

    /// Both arenas, the large one first.
    fn arenas(&self) -> impl Iterator<Item = &Arena> {
        core::iter::once(&self.high).chain(self.low.as_ref())
    }

    /// The title space holding `[at, at + len)`.
    fn space_mut(&mut self, at: TitleAddress, len: u64) -> Result<&mut TitleSpace> {
        if self.high.space().contains(at, len) {
            return Ok(self.high.space_mut());
        }
        self.low
            .as_mut()
            .filter(|a| a.space().contains(at, len))
            .map(Arena::space_mut)
            .ok_or(MemoryError::NotMapped { at })
    }

    /// The arena holding `[at, at + len)`.
    fn arena_holding(&mut self, at: TitleAddress, len: u64) -> Result<&mut Arena> {
        if self.high.space().contains(at, len) {
            return Ok(&mut self.high);
        }
        self.low
            .as_mut()
            .filter(|a| a.space().contains(at, len))
            .ok_or(MemoryError::NotReserved { at, len })
    }

    /// The arena for `placement`, reserving the one below 4 GiB if needed.
    fn arena_for(&mut self, placement: Placement) -> Result<&mut Arena> {
        match placement {
            Placement::Anywhere => Ok(&mut self.high),
            Placement::Below4GiB => {
                if self.low.is_none() {
                    self.low = Some(Arena::new(reserve_low(self.low_bytes)?));
                }
                self.low.as_mut().ok_or(MemoryError::NoRoom {
                    len: self.low_bytes,
                    alignment: PAGE_SIZE,
                })
            }
        }
    }

    /// The arena and the sections, for a range inside one reservation.
    fn reserved(&mut self, at: TitleAddress, len: u64) -> Result<(&mut Arena, &mut Sections)> {
        check_aligned(at.get(), "address")?;
        check_aligned(len, "length")?;
        let Self {
            high,
            low,
            sections,
            ..
        } = self;
        Ok((reserved_in(high, low.as_mut(), at, len)?, sections))
    }

    /// Makes sections for `out.len()` pages and gives out their numbers,
    /// counting in `given` how many are written to `out`.
    fn give_pages(&mut self, out: &mut [PageNumber], given: &mut usize) -> Result<()> {
        let per_piece = usize::try_from(MAX_PIECE_BYTES / PAGE_SIZE).unwrap_or(usize::MAX);
        // One pass per piece: `out.len() / per_piece + 1` at most.
        while *given < out.len() {
            let pages = (out.len() - *given).min(per_piece);
            let bytes = u64::try_from(pages).unwrap_or(u64::MAX) * PAGE_SIZE;
            let section = self
                .sections
                .insert(Section::new(bytes, Backing::Committed)?)?;
            let id = section.id();
            let mut gave = Ok(());
            for page in 0..pages {
                let number = u32::try_from(page)
                    .map_err(|_| MemoryError::PagesExhausted { asked: 1, free: 0 })
                    .and_then(|p| self.pages.give(id, p));
                match number {
                    Ok(number) => {
                        self.sections.add_live_page(id);
                        out[*given] = number;
                        *given += 1;
                    }
                    Err(error) => {
                        gave = Err(error);
                        break;
                    }
                }
            }
            self.sections.drop_unused(id);
            gave?;
        }
        Ok(())
    }

    /// Takes back the page numbers `pages` that are given out.
    fn take_back(&mut self, pages: &[PageNumber]) {
        for &number in pages {
            if let Some(id) = self.pages.take_back(number) {
                self.sections.remove_live_page(id);
            }
        }
    }
}

/// The arena of `high` or `low` in which one reservation holds all of
/// `[at, at + len)`.
fn reserved_in<'a>(
    high: &'a mut Arena,
    low: Option<&'a mut Arena>,
    at: TitleAddress,
    len: u64,
) -> Result<&'a mut Arena> {
    let not_reserved = MemoryError::NotReserved { at, len };
    let arena = if high.space().contains(at, len) {
        high
    } else {
        low.filter(|a| a.space().contains(at, len))
            .ok_or(not_reserved.clone())?
    };
    if arena.containing(at, len).is_none() {
        return Err(not_reserved);
    }
    Ok(arena)
}

/// Commits `[at, at + len)`, which shows nothing: new committed sections
/// of at most [`MAX_PIECE_BYTES`] each, mapped there.
fn commit_run(
    arena: &mut Arena,
    sections: &mut Sections,
    at: TitleAddress,
    len: u64,
) -> Result<()> {
    let mut done = 0;
    // One pass per piece: `len / MAX_PIECE_BYTES + 1` at most.
    while done < len {
        let piece = (len - done).min(MAX_PIECE_BYTES);
        let section = sections.insert(Section::new(piece, Backing::Committed)?)?;
        let start = TitleAddress::new(at.get() + done);
        let mapped = arena.map(sections, start, &section, 0, piece, Made::Committed);
        sections.drop_unused(section.id());
        mapped?;
        done += piece;
    }
    Ok(())
}

/// Maps `pages` at `at`, where every view is one page: each page a view
/// of its own, kept where it shows that page already.
fn map_each(
    arena: &mut Arena,
    sections: &mut Sections,
    slots: &PageSlots,
    at: TitleAddress,
    pages: &[PageNumber],
) -> Result<()> {
    for (k, &number) in (0_u64..).zip(pages) {
        let (id, page) = slots.get(number)?;
        let offset = u64::from(page) * PAGE_SIZE;
        let address = TitleAddress::new(at.get() + k * PAGE_SIZE);
        map_page(arena, sections, address, id, offset).map_err(|e| match e {
            MemoryError::NotMapped { .. } => MemoryError::UnknownPage { page: number.get() },
            other => other,
        })?;
    }
    Ok(())
}

/// Maps page `offset` of section `id` at `address` as a view of its own,
/// kept where it shows that page already.
fn map_page(
    arena: &mut Arena,
    sections: &mut Sections,
    address: TitleAddress,
    id: SectionId,
    offset: u64,
) -> Result<()> {
    let shown = arena.space().lookup(address);
    if shown == Some((id, SectionOffset::new(offset))) {
        sections.page_kept();
        return Ok(());
    }
    if shown.is_some() {
        arena.unmap(sections, address, PAGE_SIZE)?;
    }
    let section = sections
        .get(id)
        .map(Arc::clone)
        .ok_or(MemoryError::NotMapped { at: address })?;
    arena.map(sections, address, &section, offset, PAGE_SIZE, Made::Page)
}

/// `alignment` as a power of two of at least 64 KiB.
fn check_alignment(alignment: u64) -> Result<u64> {
    let alignment = alignment.max(PAGE_SIZE);
    if alignment.is_power_of_two() && alignment <= MAX_SPACE_BYTES {
        Ok(alignment)
    } else {
        Err(MemoryError::Unaligned {
            what: "alignment (not a power of two)",
            value: alignment,
        })
    }
}

/// The arena below 4 GiB: `bytes`, or half as much down to
/// [`MIN_LOW_ARENA_BYTES`] when the system finds no room.
fn reserve_low(bytes: u64) -> Result<TitleSpace> {
    let (lowest, end) = (
        TitleAddress::new(LOW_ARENA_LOWEST),
        TitleAddress::new(LOW_ARENA_END),
    );
    let mut size = bytes;
    let mut last = MemoryError::NoRoom {
        len: bytes,
        alignment: PAGE_SIZE,
    };
    for _ in 0..LOW_ARENA_TRIES {
        match TitleSpace::reserve_within(lowest, end, size) {
            Ok(space) => {
                tracing::debug!(base = %space.base(), len = size, "32-bit arena reserved");
                return Ok(space);
            }
            Err(error) => last = error,
        }
        if size / 2 < MIN_LOW_ARENA_BYTES {
            break;
        }
        size = (size / 2).next_multiple_of(PAGE_SIZE);
    }
    Err(last)
}
