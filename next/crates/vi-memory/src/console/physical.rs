//! Physical page numbers: the numbers the title holds for the 64 KiB
//! pages `XMemAllocatePhysicalPages` gives it, and which page of which
//! section each one is.
//!
//! A number counts 4 KiB frames, so a 64 KiB page's number is a multiple
//! of 16; titles may keep it as `number >> 4` in 21 bits (Grand Theft Auto
//! VI does), so every number stays below `1 << 25`. Number 0 is never
//! given: titles pass it to mean "no page".
//!
//! The table is flat, one slot per page under the ceiling, allocated once;
//! a number is its slot, so a lookup is one index. Freeing a page frees
//! its slot at once; the section's memory stays while views show it.

use crate::error::{MemoryError, Result};
use crate::units::SectionId;

/// The number of slot 0. Above 0, and a multiple of 16; [`MAX_SLOTS`]
/// counts from it.
const FIRST_NUMBER: u64 = 0x10_0000;

/// 4 KiB frames per 64 KiB page: the step between page numbers.
const FRAMES_PER_PAGE: u64 = 16;

/// The most slots a table holds, so every number fits in 25 bits.
pub(crate) const MAX_SLOTS: usize = (1 << 25) / 16 - 0x1_0000;

/// A physical page's number, as the title holds it.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageNumber(u64);

impl PageNumber {
    /// The page number `value`, as the title passes it.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Its numeric value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Which page of which section a number stands for; section 0 is a free
/// slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Slot {
    section: u32,
    page: u32,
}

/// The slot table.
#[derive(Debug)]
pub(crate) struct PageSlots {
    slots: Vec<Slot>,
    used: usize,
    /// Where the search for a free slot starts: after the last one given.
    cursor: usize,
}

impl PageSlots {
    /// A table of `capacity` free slots (at most [`MAX_SLOTS`]).
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            slots: vec![Slot::default(); capacity.min(MAX_SLOTS)],
            used: 0,
            cursor: 0,
        }
    }

    /// How many numbers are given out.
    pub(crate) fn used(&self) -> usize {
        self.used
    }

    /// How many slots the table has.
    pub(crate) fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// How many numbers can still be given.
    pub(crate) fn free(&self) -> usize {
        self.slots.len() - self.used
    }

    /// The section and page index `number` stands for.
    ///
    /// # Errors
    /// [`MemoryError::UnknownPage`] when no page has that number now.
    pub(crate) fn get(&self, number: PageNumber) -> Result<(SectionId, u32)> {
        let slot = self
            .index_of(number)
            .and_then(|i| self.slots.get(i))
            .ok_or(MemoryError::UnknownPage { page: number.0 })?;
        let section =
            SectionId::from_raw(slot.section).ok_or(MemoryError::UnknownPage { page: number.0 })?;
        Ok((section, slot.page))
    }

    /// Gives out a number for page `page` of `section` and returns it.
    ///
    /// # Errors
    /// [`MemoryError::PagesExhausted`] when every slot is used.
    pub(crate) fn give(&mut self, section: SectionId, page: u32) -> Result<PageNumber> {
        let len = self.slots.len();
        // At most one pass over the table.
        for step in 0..len {
            let index = (self.cursor + step) % len;
            if self.slots[index].section == 0 {
                self.slots[index] = Slot {
                    section: section.get(),
                    page,
                };
                self.used += 1;
                self.cursor = (index + 1) % len;
                return Ok(number_of(index));
            }
        }
        Err(MemoryError::PagesExhausted { asked: 1, free: 0 })
    }

    /// Takes `number` back and returns the section its page was in, or
    /// `None` if it was not given out.
    pub(crate) fn take_back(&mut self, number: PageNumber) -> Option<SectionId> {
        let index = self.index_of(number)?;
        let slot = self.slots.get_mut(index)?;
        let section = SectionId::from_raw(slot.section)?;
        *slot = Slot::default();
        self.used -= 1;
        Some(section)
    }

    /// The slot `number` names, if it names one of this table's.
    fn index_of(&self, number: PageNumber) -> Option<usize> {
        let relative = number.0.checked_sub(FIRST_NUMBER)?;
        if !relative.is_multiple_of(FRAMES_PER_PAGE) {
            return None;
        }
        usize::try_from(relative / FRAMES_PER_PAGE)
            .ok()
            .filter(|&i| i < self.slots.len())
    }
}

/// The number of slot `index`.
fn number_of(index: usize) -> PageNumber {
    let index = u64::try_from(index).unwrap_or(u64::MAX);
    debug_assert!(index < MAX_SLOTS as u64, "the table never holds more slots");
    PageNumber(FIRST_NUMBER + index * FRAMES_PER_PAGE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(raw: u32) -> SectionId {
        SectionId::from_raw(raw).unwrap()
    }

    #[test]
    fn numbers_are_non_zero_multiples_of_16_that_fit_in_25_bits() {
        let mut slots = PageSlots::new(MAX_SLOTS + 10);
        assert_eq!(slots.capacity(), MAX_SLOTS);
        let first = slots.give(id(1), 0).unwrap();
        assert_ne!(first.get(), 0);
        assert_eq!(first.get() % 16, 0);
        assert_eq!((first.get() >> 4 & 0x1f_ffff) << 4, first.get());
        assert!(number_of(MAX_SLOTS - 1).get() < 1 << 25);
        assert_eq!(
            number_of(MAX_SLOTS - 1).get() + 16,
            1 << 25,
            "every number used"
        );
    }

    #[test]
    fn a_number_given_back_is_unknown_and_its_slot_is_reused() {
        let mut slots = PageSlots::new(2);
        let a = slots.give(id(3), 7).unwrap();
        let b = slots.give(id(3), 8).unwrap();
        assert_eq!(slots.get(b).unwrap(), (id(3), 8));
        assert!(slots.give(id(3), 9).is_err(), "full");
        assert_eq!(slots.take_back(a), Some(id(3)));
        assert_eq!(slots.take_back(a), None, "already given back");
        assert!(matches!(slots.get(a), Err(MemoryError::UnknownPage { .. })));
        assert_eq!(slots.give(id(4), 0).unwrap(), a);
        assert_eq!((slots.used(), slots.free()), (2, 0));
    }

    #[test]
    fn numbers_off_the_grid_are_unknown() {
        let slots = PageSlots::new(4);
        for raw in [0, 1, FIRST_NUMBER + 1, FIRST_NUMBER + 16 * 4, u64::MAX] {
            assert!(slots.get(PageNumber::new(raw)).is_err(), "{raw:#x}");
        }
    }
}
