//! The page table: for each 64 KiB page of a title space, the section and
//! the page of it shown there, or nothing. The GPU side translates a title
//! GPU address with it (a shader that computes addresses looks the page
//! up; a descriptor's base is a section and an offset), so its entries are
//! a flat `#[repr(C)]` array of two `u32`s, ready to upload as it is.
//!
//! The table is allocated once, when its space is reserved, and never
//! grows: [`MAX_TABLE_PAGES`] bounds it (8 MiB of entries). Updating it is
//! `O(pages mapped)`; a lookup is one index.

use crate::error::{MemoryError, Result};
use crate::units::{PAGE_SIZE, PageIndex, SectionId, SectionOffset, TitleAddress, to_usize};

/// The most pages one table covers: 64 GiB of title address space.
pub const MAX_TABLE_PAGES: u64 = (64 << 30) / PAGE_SIZE;

/// One page's entry: the section shown there (0: nothing) and the index of
/// its 64 KiB page in that section.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PageEntry {
    section: u32,
    page: u32,
}

impl PageEntry {
    /// The entry of a page nothing is mapped at.
    pub const UNMAPPED: Self = Self {
        section: 0,
        page: 0,
    };

    /// The section shown at the page, if any.
    #[must_use]
    pub fn section(self) -> Option<SectionId> {
        SectionId::from_raw(self.section)
    }

    /// The offset of the page in its section, if a section is shown.
    #[must_use]
    pub fn offset(self) -> Option<SectionOffset> {
        self.section()
            .map(|_| SectionOffset::new(u64::from(self.page) * PAGE_SIZE))
    }
}

/// The page table of one title space.
#[derive(Debug)]
pub struct PageTable {
    base: TitleAddress,
    entries: Vec<PageEntry>,
}

impl PageTable {
    /// The table for `len` bytes of title space from `base`, all unmapped.
    ///
    /// # Errors
    /// [`MemoryError::Unaligned`] or [`MemoryError::BadSize`] when `base`
    /// or `len` is not page-aligned or covers more than
    /// [`MAX_TABLE_PAGES`].
    pub fn new(base: TitleAddress, len: u64) -> Result<Self> {
        crate::units::check_aligned(base.get(), "page table base")?;
        crate::units::check_size(len, MAX_TABLE_PAGES * PAGE_SIZE, "page table length")?;
        let count = to_usize(len / PAGE_SIZE, "page count")?;
        Ok(Self {
            base,
            entries: vec![PageEntry::UNMAPPED; count],
        })
    }

    /// The first address the table covers.
    #[must_use]
    pub fn base(&self) -> TitleAddress {
        self.base
    }

    /// How many pages it covers.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.entries.len()
    }

    /// The page holding `at`, if the table covers it.
    #[must_use]
    pub fn page_index(&self, at: TitleAddress) -> Option<PageIndex> {
        let page = at.get().checked_sub(self.base.get())? / PAGE_SIZE;
        let index = u32::try_from(page).ok()?;
        usize::try_from(page)
            .ok()
            .filter(|&p| p < self.entries.len())
            .map(|_| PageIndex::new(index))
    }

    /// The entry of page `index`, or unmapped past the end.
    #[must_use]
    pub fn entry(&self, index: PageIndex) -> PageEntry {
        usize::try_from(index.get())
            .ok()
            .and_then(|i| self.entries.get(i))
            .copied()
            .unwrap_or(PageEntry::UNMAPPED)
    }

    /// The section and offset shown at `at`, if anything is.
    #[must_use]
    pub fn lookup(&self, at: TitleAddress) -> Option<(SectionId, SectionOffset)> {
        let entry = self.entry(self.page_index(at)?);
        let page = entry.offset()?;
        let within = at.get() % PAGE_SIZE;
        Some((entry.section()?, SectionOffset::new(page.get() + within)))
    }

    /// Every entry, in page order, for the GPU.
    #[must_use]
    pub fn entries(&self) -> &[PageEntry] {
        &self.entries
    }

    /// How many pages show a section.
    #[must_use]
    pub fn mapped_pages(&self) -> usize {
        self.entries.iter().filter(|e| e.section != 0).count()
    }

    /// Records `count` pages from `first` as showing `section` from page
    /// `offset` on.
    pub(crate) fn map(
        &mut self,
        first: PageIndex,
        count: u64,
        section: SectionId,
        offset: SectionOffset,
    ) -> Result<()> {
        let range = self.range(first, count)?;
        let start = u32::try_from(offset.get() / PAGE_SIZE).map_err(|_| too_far(offset))?;
        let n = u32::try_from(count).map_err(|_| too_far(offset))?;
        start.checked_add(n).ok_or_else(|| too_far(offset))?;
        for (entry, page) in self.entries[range].iter_mut().zip(start..) {
            *entry = PageEntry {
                section: section.get(),
                page,
            };
        }
        Ok(())
    }

    /// Records `count` pages from `first` as showing nothing.
    pub(crate) fn clear(&mut self, first: PageIndex, count: u64) -> Result<()> {
        let range = self.range(first, count)?;
        self.entries[range].fill(PageEntry::UNMAPPED);
        Ok(())
    }

    /// The entry indices of `count` pages from `first`, checked.
    fn range(&self, first: PageIndex, count: u64) -> Result<core::ops::Range<usize>> {
        let start = to_usize(u64::from(first.get()), "page index")?;
        let n = to_usize(count, "page count")?;
        let end = start.checked_add(n).filter(|&e| e <= self.entries.len());
        end.map(|end| start..end).ok_or(MemoryError::OutOfRange {
            what: "the page table",
            start: u64::from(first.get()),
            len: count,
        })
    }
}

/// The error for a section offset past what an entry can name.
fn too_far(offset: SectionOffset) -> MemoryError {
    MemoryError::OutOfRange {
        what: "a page table entry",
        start: offset.get(),
        len: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::section::{Backing, Section};

    const BASE: u64 = 0x10_0000_0000;

    #[test]
    fn a_lookup_returns_the_section_and_the_offset_within_the_page() {
        let mut table = PageTable::new(TitleAddress::new(BASE), 8 * PAGE_SIZE).unwrap();
        let section = Section::new(4 * PAGE_SIZE, Backing::Reserved).unwrap();
        table
            .map(
                PageIndex::new(2),
                2,
                section.id(),
                SectionOffset::new(PAGE_SIZE),
            )
            .unwrap();
        let at = TitleAddress::new(BASE + 3 * PAGE_SIZE + 0x123);
        assert_eq!(
            table.lookup(at),
            Some((section.id(), SectionOffset::new(2 * PAGE_SIZE + 0x123)))
        );
        assert_eq!(table.lookup(TitleAddress::new(BASE + PAGE_SIZE)), None);
        assert_eq!(table.mapped_pages(), 2);
        table.clear(PageIndex::new(2), 2).unwrap();
        assert_eq!(table.mapped_pages(), 0);
    }

    #[test]
    fn addresses_outside_the_table_have_no_page() {
        let table = PageTable::new(TitleAddress::new(BASE), 2 * PAGE_SIZE).unwrap();
        assert_eq!(table.page_index(TitleAddress::new(BASE - 1)), None);
        assert_eq!(
            table.page_index(TitleAddress::new(BASE + 2 * PAGE_SIZE)),
            None
        );
        assert_eq!(
            table.page_index(TitleAddress::new(BASE + PAGE_SIZE)),
            Some(PageIndex::new(1))
        );
    }

    #[test]
    fn ranges_past_the_end_are_refused() {
        let mut table = PageTable::new(TitleAddress::new(BASE), 2 * PAGE_SIZE).unwrap();
        assert!(table.clear(PageIndex::new(1), 2).is_err());
        assert!(
            PageTable::new(TitleAddress::new(BASE), (MAX_TABLE_PAGES + 1) * PAGE_SIZE).is_err()
        );
    }

    #[test]
    fn entries_are_two_words_for_the_gpu() {
        assert_eq!(size_of::<PageEntry>(), 8);
    }
}
