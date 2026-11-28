//! A title space: a range of the process's address space reserved for the
//! title, in which views of sections appear at the addresses the title
//! asks for. One section mapped at two addresses is aliasing: both show
//! the same bytes, because they are the same pages.
//!
//! The space owns its reservation. Regions tile it exactly, each a
//! placeholder or a view of a section, which is how the system sees it
//! too: mapping splits a placeholder around the view, unmapping turns the
//! view back into a placeholder and joins it with placeholder neighbours.
//! Where regions start is one bit per page (`crate::regions`); what each
//! holds is the space's [`PageTable`], which follows every change: a
//! region is a view when its first page shows a section. Both are
//! allocated when the space is reserved and never grow, so map and unmap
//! allocate nothing; the space refuses a mapping past [`MAX_REGIONS`].
//!
//! The bytes are shared with the GPU and with every other view of the same
//! section, so they can change between any two calls; this type reads and
//! writes them by copying and never hands out a reference into them.
//! Dropping the space unmaps every view and releases every placeholder.

use crate::error::{MemoryError, Result};
use crate::os;
use crate::page_table::{MAX_TABLE_PAGES, PageTable};
use crate::regions::Starts;
use crate::section::{Backing, Section};
use crate::units::{
    PAGE_SIZE, PageIndex, SectionId, SectionOffset, TitleAddress, check_aligned, check_size,
    to_usize,
};

/// The most regions (placeholders and views) one title space holds.
pub const MAX_REGIONS: usize = 65_536;

/// The largest title space: what one page table covers.
pub const MAX_SPACE_BYTES: u64 = MAX_TABLE_PAGES * PAGE_SIZE;

/// One view in a title space: where it is and what it shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    /// Its first address.
    pub at: TitleAddress,
    /// Its length in bytes.
    pub len: u64,
    /// The section it shows.
    pub section: SectionId,
    /// Where in the section it starts.
    pub offset: SectionOffset,
}

/// A reserved range of title address space and the views mapped in it.
#[derive(Debug)]
pub struct TitleSpace {
    base: TitleAddress,
    len: u64,
    starts: Starts,
    views: usize,
    pages: PageTable,
}

impl TitleSpace {
    /// Reserves `len` bytes as one placeholder, at `at` when given.
    ///
    /// # Errors
    /// Alignment and size errors for `at` and `len` (at most
    /// [`MAX_SPACE_BYTES`]); [`MemoryError::Os`] when the system refuses,
    /// as it does when `at` is already in use.
    pub fn reserve(at: Option<TitleAddress>, len: u64) -> Result<Self> {
        check_size(len, MAX_SPACE_BYTES, "title space length")?;
        let want = match at {
            Some(a) => {
                check_aligned(a.get(), "title space base")?;
                Some(to_usize(a.get(), "title space base")?)
            }
            None => None,
        };
        let got = os::reserve_placeholder(want, to_usize(len, "title space length")?)?;
        let space = Self::adopt(got, len)?;
        debug_assert!(
            at.is_none_or(|a| a == space.base),
            "a placeholder is reserved where asked or not at all"
        );
        Ok(space)
    }

    /// Reserves `len` bytes as one placeholder lying wholly in `[lowest,
    /// highest)`, where the system finds room.
    ///
    /// # Errors
    /// Alignment and size errors for the bounds and `len` (at most
    /// [`MAX_SPACE_BYTES`]); [`MemoryError::Os`] when the system finds no
    /// room there.
    pub fn reserve_within(lowest: TitleAddress, highest: TitleAddress, len: u64) -> Result<Self> {
        check_size(len, MAX_SPACE_BYTES, "title space length")?;
        check_aligned(lowest.get(), "lowest title space address")?;
        check_aligned(highest.get(), "highest title space address")?;
        let room = highest.get().saturating_sub(lowest.get());
        if room < len {
            return Err(MemoryError::OutOfRange {
                what: "the bounds asked for",
                start: lowest.get(),
                len,
            });
        }
        let got = os::reserve_placeholder_within(
            to_usize(lowest.get(), "lowest title space address")?,
            to_usize(highest.get() - 1, "highest title space address")?,
            to_usize(len, "title space length")?,
        )?;
        Self::adopt(got, len)
    }

    /// The space over the placeholder of `len` bytes just reserved at
    /// `got`; on an error the placeholder is released.
    fn adopt(got: usize, len: u64) -> Result<Self> {
        let base = TitleAddress::new(u64::try_from(got).unwrap_or(u64::MAX));
        let pages = PageTable::new(base, len).inspect_err(|_| {
            log_drop_failure(os::release_placeholder(got), "placeholder");
        })?;
        tracing::debug!(%base, len, "title space reserved");
        Ok(Self {
            base,
            len,
            starts: Starts::new(pages.page_count()),
            views: 0,
            pages,
        })
    }

    /// Whether `[at, at + len)` lies in the space.
    #[must_use]
    pub fn contains(&self, at: TitleAddress, len: u64) -> bool {
        self.check_inside(at.get(), len).is_ok()
    }

    /// The first view overlapping `[at, at + len)`, if any.
    #[must_use]
    pub fn first_view_in(&self, at: TitleAddress, len: u64) -> Option<View> {
        if len == 0 || !self.contains(at, len) {
            return None;
        }
        let end = at.get() + len;
        let mut region = self.starts.start_of(self.page_no(at.get()));
        // Each pass moves to the next region; a space has at most one per
        // page.
        for _ in 0..self.starts.pages() {
            if region >= self.starts.pages() || self.address_of(region) >= end {
                return None;
            }
            if let Some(view) = self.view_at(region) {
                return Some(view);
            }
            region = self.starts.end_of(region);
        }
        None
    }

    /// The first address of the space.
    #[must_use]
    pub fn base(&self) -> TitleAddress {
        self.base
    }

    /// Its length in bytes.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether it is empty (never: a space has at least one page).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Its page table.
    #[must_use]
    pub fn pages(&self) -> &PageTable {
        &self.pages
    }

    /// How many regions (placeholders and views) it holds now.
    #[must_use]
    pub fn region_count(&self) -> usize {
        self.starts.count()
    }

    /// How many views it holds now.
    #[must_use]
    pub fn view_count(&self) -> usize {
        self.views
    }

    /// Maps `len` bytes of `section` from `offset` at `at`, which must lie
    /// inside one placeholder. A section with [`Backing::Reserved`] has
    /// the pages it shows committed.
    ///
    /// # Errors
    /// Alignment and range errors; [`MemoryError::NotPlaceholder`] when
    /// the range overlaps a view; [`MemoryError::RegionsFull`] at the
    /// ceiling; [`MemoryError::Os`] when the system refuses. On an error
    /// nothing is mapped.
    pub fn map(
        &mut self,
        at: TitleAddress,
        section: &Section,
        offset: SectionOffset,
        len: u64,
    ) -> Result<()> {
        self.check_map(at, section, offset, len)?;
        let first = self.page_no(at.get());
        self.split_out(first, to_usize(len / PAGE_SIZE, "length")?)?;
        let host = to_usize(at.get(), "address")?;
        let size = to_usize(len, "length")?;
        if let Err(e) = os::map_view(section.handle(), host, offset.get(), size) {
            self.coalesce_around(first);
            return Err(e);
        }
        if section.backing() == Backing::Reserved
            && let Err(e) = os::commit(host, size)
        {
            log_drop_failure(os::unmap_view(host, true), "view");
            self.coalesce_around(first);
            return Err(e);
        }
        self.pages
            .map(index(first), len / PAGE_SIZE, section.id(), offset)?;
        self.views += 1;
        self.debug_check(first);
        Ok(())
    }

    /// Unmaps the view starting at `at`, leaving a placeholder.
    ///
    /// # Errors
    /// [`MemoryError::NoView`] when no view starts there;
    /// [`MemoryError::Os`] when the system refuses (the view stays).
    pub fn unmap(&mut self, at: TitleAddress) -> Result<()> {
        let no_view = MemoryError::NoView { at };
        if !self.contains(at, PAGE_SIZE) || !at.get().is_multiple_of(PAGE_SIZE) {
            return Err(no_view);
        }
        let first = self.page_no(at.get());
        if !(self.starts.is_start(first) && self.shows(first)) {
            return Err(no_view);
        }
        os::unmap_view(to_usize(at.get(), "address")?, true)?;
        let pages = self.starts.end_of(first) - first;
        self.pages.clear(index(first), pages as u64)?;
        self.views -= 1;
        self.coalesce_around(first);
        self.debug_check(first);
        Ok(())
    }

    /// The section and offset shown at `at`, if any.
    #[must_use]
    pub fn lookup(&self, at: TitleAddress) -> Option<(SectionId, SectionOffset)> {
        self.pages.lookup(at)
    }

    /// Copies `data` into the space at `at`.
    ///
    /// # Errors
    /// [`MemoryError::NotMapped`] when some byte of the range shows no
    /// section.
    pub fn write(&mut self, at: TitleAddress, data: &[u8]) -> Result<()> {
        let host = self.mapped_host(at, data.len())?;
        // SAFETY: `mapped_host` checked the whole range is views this
        // space mapped read-write, which are not Rust-owned memory.
        unsafe { os::copy_in(host, data) };
        Ok(())
    }

    /// Sets `len` bytes at `at` to `byte`.
    ///
    /// # Errors
    /// [`MemoryError::NotMapped`] as for [`TitleSpace::write`].
    pub fn fill(&mut self, at: TitleAddress, len: usize, byte: u8) -> Result<()> {
        let host = self.mapped_host(at, len)?;
        // SAFETY: as in `write`.
        unsafe { os::fill(host, len, byte) };
        Ok(())
    }

    /// Copies the space's bytes at `at` into `out`.
    ///
    /// # Errors
    /// [`MemoryError::NotMapped`] as for [`TitleSpace::write`].
    pub fn read(&self, at: TitleAddress, out: &mut [u8]) -> Result<()> {
        let host = self.mapped_host(at, out.len())?;
        // SAFETY: as in `write`; readable because read-write.
        unsafe { os::copy_out(host, out) };
        Ok(())
    }

    /// Checks a mapping's arguments against the space and the section.
    fn check_map(
        &self,
        at: TitleAddress,
        section: &Section,
        offset: SectionOffset,
        len: u64,
    ) -> Result<()> {
        check_aligned(at.get(), "view address")?;
        check_aligned(offset.get(), "section offset")?;
        check_size(len, self.len, "view length")?;
        let in_section = offset
            .get()
            .checked_add(len)
            .is_some_and(|e| e <= section.size());
        if !in_section {
            return Err(MemoryError::OutOfRange {
                what: "the section",
                start: offset.get(),
                len,
            });
        }
        self.check_inside(at.get(), len)
    }

    /// Checks `[start, start + len)` lies in the space.
    fn check_inside(&self, start: u64, len: u64) -> Result<()> {
        let end = start.checked_add(len);
        let inside =
            start >= self.base.get() && end.is_some_and(|e| e <= self.base.get() + self.len);
        if inside {
            Ok(())
        } else {
            Err(MemoryError::OutOfRange {
                what: "the title space",
                start,
                len,
            })
        }
    }

    /// The page holding `address`, which lies in the space.
    fn page_no(&self, address: u64) -> usize {
        debug_assert!(self.contains(TitleAddress::new(address), 1), "inside");
        usize::try_from((address - self.base.get()) / PAGE_SIZE).unwrap_or(usize::MAX)
    }

    /// The first address of page `page`.
    fn address_of(&self, page: usize) -> u64 {
        self.base.get() + page as u64 * PAGE_SIZE
    }

    /// Whether page `page` shows a section.
    fn shows(&self, page: usize) -> bool {
        self.pages
            .entries()
            .get(page)
            .is_some_and(|e| e.section().is_some())
    }

    /// The view whose region starts at page `first`, if it is one.
    fn view_at(&self, first: usize) -> Option<View> {
        let entry = self.pages.entries().get(first)?;
        let pages = self.starts.end_of(first) - first;
        Some(View {
            at: TitleAddress::new(self.address_of(first)),
            len: pages as u64 * PAGE_SIZE,
            section: entry.section()?,
            offset: entry.offset()?,
        })
    }

    /// Makes the `pages` pages from `first`, inside one placeholder, a
    /// placeholder of their own.
    fn split_out(&mut self, first: usize, pages: usize) -> Result<()> {
        let region = self.starts.start_of(first);
        let region_end = self.starts.end_of(region);
        let end = first + pages;
        if self.shows(region) || end > region_end {
            return Err(MemoryError::NotPlaceholder {
                at: TitleAddress::new(self.address_of(first)),
            });
        }
        let before = first > region;
        let after = end < region_end;
        let added = usize::from(before) + usize::from(after);
        if self.starts.count() + added > MAX_REGIONS {
            return Err(MemoryError::RegionsFull {
                ceiling: MAX_REGIONS,
            });
        }
        if added > 0 {
            os::split_placeholder(
                to_usize(self.address_of(first), "address")?,
                to_usize(pages as u64 * PAGE_SIZE, "length")?,
            )?;
        }
        if before {
            self.starts.split(first);
        }
        if after {
            self.starts.split(end);
        }
        Ok(())
    }

    /// Joins the placeholder starting at page `first` with its placeholder
    /// neighbours. A refusal leaves them apart, which is still a valid
    /// state, and is logged.
    fn coalesce_around(&mut self, first: usize) {
        debug_assert!(!self.shows(first), "a placeholder");
        let end = self.starts.end_of(first);
        let start = match first.checked_sub(1).map(|p| self.starts.start_of(p)) {
            Some(previous) if !self.shows(previous) => previous,
            _ => first,
        };
        let next_free = end < self.starts.pages() && !self.shows(end);
        let last = if next_free {
            self.starts.end_of(end)
        } else {
            end
        };
        if start == first && !next_free {
            return;
        }
        let (at, len) = (self.address_of(start), (last - start) as u64 * PAGE_SIZE);
        let joined = to_usize(at, "address")
            .and_then(|s| Ok((s, to_usize(len, "length")?)))
            .and_then(|(s, l)| os::coalesce_placeholders(s, l));
        if let Err(error) = joined {
            tracing::warn!(%error, start = at, len, "placeholders stay apart");
            return;
        }
        if start != first {
            self.starts.join(first);
        }
        if next_free {
            self.starts.join(end);
        }
    }

    /// The host address of `[at, at + len)` when views cover all of it.
    fn mapped_host(&self, at: TitleAddress, len: usize) -> Result<usize> {
        let len64 = u64::try_from(len).map_err(|_| MemoryError::NotMapped { at })?;
        self.check_inside(at.get(), len64)?;
        if len64 > 0 || self.contains(at, 1) {
            let first = self.page_no(at.get());
            let last = self.page_no(at.get() + len64.max(1) - 1);
            if let Some(empty) = (first..=last).find(|&p| !self.shows(p)) {
                let from = TitleAddress::new(self.address_of(empty).max(at.get()));
                return Err(MemoryError::NotMapped { at: from });
            }
        }
        to_usize(at.get(), "address")
    }

    /// Checks in debug builds the region holding page `page`: it starts
    /// where a bit says, a view's pages show its section in order, and a
    /// placeholder's ends show nothing.
    fn debug_check(&self, page: usize) {
        if cfg!(debug_assertions) {
            let first = self.starts.start_of(page);
            let end = self.starts.end_of(first);
            debug_assert!(self.starts.is_start(first) && end > first, "a region");
            let entries = &self.pages.entries()[first..end];
            let head = entries[0];
            if head.section().is_none() {
                let tail = entries[entries.len() - 1];
                debug_assert!(tail.section().is_none(), "a placeholder shows nothing");
                return;
            }
            for (k, entry) in (0..).zip(entries) {
                debug_assert_eq!(entry.section(), head.section(), "one content");
                let expected = head.offset().map(|o| o.get() + k * PAGE_SIZE);
                debug_assert_eq!(entry.offset().map(SectionOffset::get), expected);
            }
            debug_assert!(self.views < self.starts.count() + 1, "views are regions");
        }
    }
}

impl Drop for TitleSpace {
    fn drop(&mut self) {
        let mut first = 0;
        // Each pass releases one region; a space has at most one per page.
        for _ in 0..self.starts.pages() {
            if first >= self.starts.pages() {
                break;
            }
            let next = self.starts.end_of(first);
            if let Ok(start) = to_usize(self.address_of(first), "address") {
                if self.shows(first) {
                    log_drop_failure(os::unmap_view(start, false), "view");
                } else {
                    log_drop_failure(os::release_placeholder(start), "placeholder");
                }
            }
            first = next;
        }
        tracing::debug!(base = %self.base, len = self.len, "title space released");
    }
}

/// The page table index of page `page` (a space has fewer than 2^32).
fn index(page: usize) -> PageIndex {
    PageIndex::new(u32::try_from(page).unwrap_or(u32::MAX))
}

/// Logs a failure to release something; nothing else can be done then.
fn log_drop_failure(result: Result<()>, what: &'static str) {
    if let Err(error) = result {
        tracing::warn!(%error, "releasing a {what} failed");
    }
}
