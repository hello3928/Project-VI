//! An arena: one title space and the reservations the title has made in
//! it. A reservation is a range the title owns (what `XMemVirtualAlloc`
//! hands out); inside it, views of sections come and go as the title
//! commits memory and maps physical pages. Outside every reservation the
//! space is free for the next one.
//!
//! The reservation list is sorted by address, allocated once with room
//! for [`MAX_RESERVATIONS`], and refuses more. Placing one is first fit.

use std::sync::Arc;

use crate::console::gaps::Gap;
use crate::console::sections::{Made, Sections};
use crate::console::{MAX_RESERVATIONS, Reservation};
use crate::error::{MemoryError, Result};
use crate::section::Section;
use crate::space::{TitleSpace, View};
use crate::units::{PAGE_SIZE, SectionOffset, TitleAddress};

/// A title space and its reservations.
#[derive(Debug)]
pub(crate) struct Arena {
    space: TitleSpace,
    reservations: Vec<Reservation>,
}

impl Arena {
    /// An arena over `space`, with no reservations.
    pub(crate) fn new(space: TitleSpace) -> Self {
        Self {
            space,
            reservations: Vec::with_capacity(MAX_RESERVATIONS),
        }
    }

    /// Its title space.
    pub(crate) fn space(&self) -> &TitleSpace {
        &self.space
    }

    /// Its title space, to read and write through.
    pub(crate) fn space_mut(&mut self) -> &mut TitleSpace {
        &mut self.space
    }

    /// How many reservations it holds.
    pub(crate) fn reservation_count(&self) -> usize {
        self.reservations.len()
    }

    /// The first free range of `len` bytes at a multiple of `alignment` (a
    /// power of two, at least a page).
    ///
    /// # Errors
    /// [`MemoryError::NoRoom`] when no free range is large enough.
    pub(crate) fn place(&self, len: u64, alignment: u64) -> Result<TitleAddress> {
        debug_assert!(
            alignment.is_power_of_two() && alignment >= PAGE_SIZE,
            "checked"
        );
        let end = self.space.base().get() + self.space.len();
        let mut free_from = self.space.base().get();
        let ends = self
            .reservations
            .iter()
            .map(|r| (r.at.get(), r.at.get() + r.len))
            .chain(core::iter::once((end, end)));
        for (next, next_end) in ends {
            let start = free_from.checked_next_multiple_of(alignment);
            if let Some(start) = start.filter(|s| s.checked_add(len).is_some_and(|e| e <= next)) {
                return Ok(TitleAddress::new(start));
            }
            free_from = free_from.max(next_end);
        }
        Err(MemoryError::NoRoom { len, alignment })
    }

    /// Records a reservation of `[at, at + len)`, which must be free.
    ///
    /// # Errors
    /// [`MemoryError::OutOfRange`] outside the space;
    /// [`MemoryError::Overlaps`] over another reservation;
    /// [`MemoryError::ReservationsFull`] at the ceiling.
    pub(crate) fn insert(&mut self, reservation: Reservation) -> Result<()> {
        let (at, len) = (reservation.at, reservation.len);
        if !self.space.contains(at, len) {
            return Err(MemoryError::OutOfRange {
                what: "the arena",
                start: at.get(),
                len,
            });
        }
        let index = self.reservations.partition_point(|r| r.at < at);
        let after_previous = index == 0 || {
            let previous = &self.reservations[index - 1];
            previous.at.get() + previous.len <= at.get()
        };
        let before_next = self
            .reservations
            .get(index)
            .is_none_or(|next| at.get() + len <= next.at.get());
        if !(after_previous && before_next) {
            return Err(MemoryError::Overlaps { at, len });
        }
        if self.reservations.len() >= MAX_RESERVATIONS {
            return Err(MemoryError::ReservationsFull {
                ceiling: MAX_RESERVATIONS,
            });
        }
        self.reservations.insert(index, reservation);
        Ok(())
    }

    /// The reservation holding all of `[at, at + len)`, if one does.
    pub(crate) fn containing(&self, at: TitleAddress, len: u64) -> Option<&Reservation> {
        let after = self.reservations.partition_point(|r| r.at <= at);
        let candidate = self.reservations.get(after.checked_sub(1)?)?;
        let end = at.get().checked_add(len)?;
        (end <= candidate.at.get() + candidate.len).then_some(candidate)
    }

    /// Forgets the reservation starting at `at` and returns it; its views
    /// must be unmapped first.
    pub(crate) fn remove(&mut self, at: TitleAddress) -> Option<Reservation> {
        let index = self.reservations.binary_search_by_key(&at, |r| r.at).ok()?;
        Some(self.reservations.remove(index))
    }

    /// Maps a new view of `len` bytes of `section` from `offset` at `at`,
    /// made for `made`, and counts it in `sections`.
    ///
    /// # Errors
    /// [`MemoryError::ViewsFull`] at the view ceiling (counted there);
    /// as [`TitleSpace::map`].
    pub(crate) fn map(
        &mut self,
        sections: &mut Sections,
        at: TitleAddress,
        section: &Section,
        offset: u64,
        len: u64,
        made: Made,
    ) -> Result<()> {
        sections.view_room(1)?;
        self.map_counted(sections, at, section, offset, len, made)
    }

    /// Maps and counts a view of memory that was shown there a moment ago
    /// (part of a view being cut), past the ceiling too: the title never
    /// gave it up.
    fn map_again(
        &mut self,
        sections: &mut Sections,
        at: TitleAddress,
        section: &Section,
        offset: u64,
        len: u64,
    ) -> Result<()> {
        self.map_counted(sections, at, section, offset, len, Made::Cut)
    }

    /// Maps a view and counts it, made for `made`.
    fn map_counted(
        &mut self,
        sections: &mut Sections,
        at: TitleAddress,
        section: &Section,
        offset: u64,
        len: u64,
        made: Made,
    ) -> Result<()> {
        self.space
            .map(at, section, SectionOffset::new(offset), len)?;
        sections.add_mapped(section.id(), len, made);
        Ok(())
    }

    /// Unmaps everything shown in `[at, at + len)`. A view reaching past
    /// either end is cut there: its parts outside are mapped again.
    ///
    /// # Errors
    /// [`MemoryError::Os`] when the system refuses; what was unmapped
    /// before stays unmapped.
    pub(crate) fn unmap(
        &mut self,
        sections: &mut Sections,
        at: TitleAddress,
        len: u64,
    ) -> Result<()> {
        let end = at.get() + len;
        let mut from = at;
        // Each pass unmaps one view and moves past it; a view has a page
        // at least, so a range holds at most `len / PAGE_SIZE + 1`.
        for _ in 0..=len / PAGE_SIZE + 1 {
            if from.get() >= end {
                return Ok(());
            }
            let Some(view) = self.space.first_view_in(from, end - from.get()) else {
                return Ok(());
            };
            self.unmap_view(sections, view, at, len)?;
            from = TitleAddress::new(view.at.get() + view.len);
        }
        debug_assert!(
            self.space.first_view_in(at, len).is_none(),
            "a range holds no more views than pages"
        );
        Ok(())
    }

    /// Unmaps the views of more than one page (committed memory) that
    /// overlap `[at, at + len)`, cutting those that reach outside it; the
    /// one-page views in it stay.
    ///
    /// # Errors
    /// As [`Arena::unmap`].
    pub(crate) fn unmap_wide(
        &mut self,
        sections: &mut Sections,
        at: TitleAddress,
        len: u64,
    ) -> Result<()> {
        let end = at.get() + len;
        let mut from = at;
        // Each pass moves past one view; at most one per page of the range.
        for _ in 0..=len / PAGE_SIZE {
            if from.get() >= end {
                break;
            }
            let Some(view) = self.space.first_view_in(from, end - from.get()) else {
                break;
            };
            let view_end = view.at.get() + view.len;
            if view.len > PAGE_SIZE {
                let start = view.at.get().max(at.get());
                self.unmap(
                    sections,
                    TitleAddress::new(start),
                    view_end.min(end) - start,
                )?;
            }
            from = TitleAddress::new(view_end);
        }
        Ok(())
    }

    /// Unmaps `view`, which overlaps `[at, at + len)`, and maps its parts
    /// outside the range again.
    fn unmap_view(
        &mut self,
        sections: &mut Sections,
        view: View,
        at: TitleAddress,
        len: u64,
    ) -> Result<()> {
        let section = sections.get(view.section).map(Arc::clone);
        // The parts of a view reaching outside the range show nothing
        // until they are mapped again (`gaps`).
        let outside = view.at.get() < at.get() || view.at.get() + view.len > at.get() + len;
        let gap = if outside {
            Some(Gap::open(view.at, view.len)?)
        } else {
            None
        };
        self.space.unmap(view.at)?;
        sections.view_unmapped();
        let kept = match section {
            Some(section) => self.map_outside(sections, &section, view, at, len),
            None => Ok(()),
        };
        drop(gap);
        sections.remove_mapped(view.section, view.len);
        kept
    }

    /// Maps again the parts of `view`, just unmapped, that lie outside
    /// `[at, at + len)`.
    fn map_outside(
        &mut self,
        sections: &mut Sections,
        section: &Section,
        view: View,
        at: TitleAddress,
        len: u64,
    ) -> Result<()> {
        let (view_start, view_end) = (view.at.get(), view.at.get() + view.len);
        let end = at.get() + len;
        if view_start < at.get() {
            let before = at.get() - view_start;
            self.map_again(sections, view.at, section, view.offset.get(), before)?;
        }
        if view_end > end {
            let offset = view.offset.get() + (end - view_start);
            self.map_again(
                sections,
                TitleAddress::new(end),
                section,
                offset,
                view_end - end,
            )?;
        }
        Ok(())
    }
}
