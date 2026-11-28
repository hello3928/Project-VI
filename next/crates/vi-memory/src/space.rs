//! A title space: a range of the process's address space reserved for the
//! title, in which views of sections appear at the addresses the title
//! asks for. One section mapped at two addresses is aliasing: both show
//! the same bytes, because they are the same pages.
//!
//! The space owns its reservation. A sorted table of regions covers it
//! exactly, each a placeholder or a view of a section, which is how the
//! system sees it too: mapping splits a placeholder around the view,
//! unmapping turns the view back into a placeholder and joins it with
//! placeholder neighbours. The table is allocated once with room for
//! [`MAX_REGIONS`] and refuses a mapping past that; map and unmap
//! allocate nothing. The space's [`PageTable`] follows every change.
//!
//! The bytes are shared with the GPU and with every other view of the same
//! section, so they can change between any two calls; this type reads and
//! writes them by copying and never hands out a reference into them.
//! Dropping the space unmaps every view and releases every placeholder.

use crate::error::{MemoryError, Result};
use crate::os;
use crate::page_table::{MAX_TABLE_PAGES, PageTable};
use crate::section::{Backing, Section};
use crate::units::{
    PAGE_SIZE, PageIndex, SectionId, SectionOffset, TitleAddress, check_aligned, check_size,
    to_usize,
};

/// The most regions (placeholders and views) one title space holds.
pub const MAX_REGIONS: usize = 65_536;

/// The largest title space: what one page table covers.
pub const MAX_SPACE_BYTES: u64 = MAX_TABLE_PAGES * PAGE_SIZE;

/// What a region of the space holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Content {
    /// Reserved address space, nothing mapped.
    Placeholder,
    /// A view of a section from an offset.
    View {
        section: SectionId,
        offset: SectionOffset,
    },
}

/// A run of the space with one content.
#[derive(Clone, Copy, Debug)]
struct Region {
    start: u64,
    len: u64,
    content: Content,
}

impl Region {
    fn end(&self) -> u64 {
        self.start + self.len
    }
}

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
    regions: Vec<Region>,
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
        let mut regions = Vec::with_capacity(MAX_REGIONS);
        regions.push(Region {
            start: base.get(),
            len,
            content: Content::Placeholder,
        });
        tracing::debug!(%base, len, "title space reserved");
        Ok(Self {
            base,
            len,
            regions,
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
        let first = self.region_of(at.get());
        self.regions[first..]
            .iter()
            .take_while(|r| r.start < end)
            .find_map(|r| match r.content {
                Content::Placeholder => None,
                Content::View { section, offset } => Some(View {
                    at: TitleAddress::new(r.start),
                    len: r.len,
                    section,
                    offset,
                }),
            })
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
        self.regions.len()
    }

    /// How many views it holds now.
    #[must_use]
    pub fn view_count(&self) -> usize {
        self.regions
            .iter()
            .filter(|r| r.content != Content::Placeholder)
            .count()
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
        let index = self.split_out(at.get(), len)?;
        let host = to_usize(at.get(), "address")?;
        let size = to_usize(len, "length")?;
        if let Err(e) = os::map_view(section.handle(), host, offset.get(), size) {
            self.coalesce_around(index);
            return Err(e);
        }
        if section.backing() == Backing::Reserved
            && let Err(e) = os::commit(host, size)
        {
            log_drop_failure(os::unmap_view(host, true), "view");
            self.coalesce_around(index);
            return Err(e);
        }
        self.regions[index].content = Content::View {
            section: section.id(),
            offset,
        };
        let first = self.page_of(at)?;
        self.pages
            .map(first, len / PAGE_SIZE, section.id(), offset)?;
        self.debug_check();
        Ok(())
    }

    /// Unmaps the view starting at `at`, leaving a placeholder.
    ///
    /// # Errors
    /// [`MemoryError::NoView`] when no view starts there;
    /// [`MemoryError::Os`] when the system refuses (the view stays).
    pub fn unmap(&mut self, at: TitleAddress) -> Result<()> {
        let index = self
            .regions
            .binary_search_by_key(&at.get(), |r| r.start)
            .ok()
            .filter(|&i| self.regions[i].content != Content::Placeholder)
            .ok_or(MemoryError::NoView { at })?;
        os::unmap_view(to_usize(at.get(), "address")?, true)?;
        let len = self.regions[index].len;
        self.regions[index].content = Content::Placeholder;
        self.pages.clear(self.page_of(at)?, len / PAGE_SIZE)?;
        self.coalesce_around(index);
        self.debug_check();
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

    /// The index of the region holding `at` (which lies in the space).
    fn region_of(&self, at: u64) -> usize {
        let after = self.regions.partition_point(|r| r.start <= at);
        debug_assert!(after > 0, "regions cover the space");
        after.saturating_sub(1)
    }

    /// Makes `[start, start + len)`, inside one placeholder, a placeholder
    /// of its own, and returns its region index.
    fn split_out(&mut self, start: u64, len: u64) -> Result<usize> {
        let index = self.region_of(start);
        let region = self.regions[index];
        let end = start + len;
        if region.content != Content::Placeholder || end > region.end() {
            return Err(MemoryError::NotPlaceholder {
                at: TitleAddress::new(start),
            });
        }
        let before = start > region.start;
        let after = end < region.end();
        let added = usize::from(before) + usize::from(after);
        if self.regions.len() + added > MAX_REGIONS {
            return Err(MemoryError::RegionsFull {
                ceiling: MAX_REGIONS,
            });
        }
        if added > 0 {
            os::split_placeholder(to_usize(start, "address")?, to_usize(len, "length")?)?;
        }
        Ok(self.record_split(index, start, len, before, after))
    }

    /// Records the split of placeholder `index` around `[start, start +
    /// len)`; returns the middle's index. Inserting within the table's
    /// capacity allocates nothing.
    fn record_split(
        &mut self,
        index: usize,
        start: u64,
        len: u64,
        before: bool,
        after: bool,
    ) -> usize {
        let region = self.regions[index];
        let placeholder = |s: u64, l: u64| Region {
            start: s,
            len: l,
            content: Content::Placeholder,
        };
        self.regions[index] = placeholder(start, len);
        let mut middle = index;
        if before {
            self.regions
                .insert(index, placeholder(region.start, start - region.start));
            middle += 1;
        }
        if after {
            let end = start + len;
            self.regions
                .insert(middle + 1, placeholder(end, region.end() - end));
        }
        debug_assert!(self.regions.len() <= MAX_REGIONS, "capacity checked");
        middle
    }

    /// Joins placeholder `index` with its placeholder neighbours. A refusal
    /// leaves them apart, which is still a valid state, and is logged.
    fn coalesce_around(&mut self, index: usize) {
        debug_assert!(
            self.regions[index].content == Content::Placeholder,
            "a placeholder"
        );
        let is_free = |i: usize| {
            self.regions
                .get(i)
                .is_some_and(|r| r.content == Content::Placeholder)
        };
        let first = if index > 0 && is_free(index - 1) {
            index - 1
        } else {
            index
        };
        let last = if is_free(index + 1) { index + 1 } else { index };
        if first == last {
            return;
        }
        let start = self.regions[first].start;
        let len = self.regions[last].end() - start;
        let joined = to_usize(start, "address")
            .and_then(|s| Ok((s, to_usize(len, "length")?)))
            .and_then(|(s, l)| os::coalesce_placeholders(s, l));
        if let Err(error) = joined {
            tracing::warn!(%error, start, len, "placeholders stay apart");
            return;
        }
        self.regions[first].len = len;
        self.regions.drain(first + 1..=last);
    }

    /// The page index of `at`, which lies in the space.
    fn page_of(&self, at: TitleAddress) -> Result<PageIndex> {
        self.pages.page_index(at).ok_or(MemoryError::OutOfRange {
            what: "the page table",
            start: at.get(),
            len: 0,
        })
    }

    /// The host address of `[at, at + len)` when views cover all of it.
    fn mapped_host(&self, at: TitleAddress, len: usize) -> Result<usize> {
        let len64 = u64::try_from(len).map_err(|_| MemoryError::NotMapped { at })?;
        self.check_inside(at.get(), len64)?;
        let end = at.get() + len64;
        let first = self.region_of(at.get());
        for region in &self.regions[first..] {
            if region.content == Content::Placeholder {
                let first = TitleAddress::new(region.start.max(at.get()));
                return Err(MemoryError::NotMapped { at: first });
            }
            if region.end() >= end {
                return to_usize(at.get(), "address");
            }
        }
        Err(MemoryError::NotMapped { at })
    }

    /// Checks in debug builds that the regions tile the space in order.
    fn debug_check(&self) {
        if cfg!(debug_assertions) {
            let mut next = self.base.get();
            for region in &self.regions {
                debug_assert_eq!(region.start, next, "regions are contiguous");
                debug_assert!(region.len > 0, "regions are not empty");
                next = region.end();
            }
            debug_assert_eq!(next, self.base.get() + self.len, "regions cover the space");
        }
    }
}

impl Drop for TitleSpace {
    fn drop(&mut self) {
        for region in &self.regions {
            let Ok(start) = to_usize(region.start, "address") else {
                continue;
            };
            match region.content {
                Content::Placeholder => {
                    log_drop_failure(os::release_placeholder(start), "placeholder");
                }
                Content::View { .. } => log_drop_failure(os::unmap_view(start, false), "view"),
            }
        }
        tracing::debug!(base = %self.base, len = self.len, "title space released");
    }
}

/// Logs a failure to release something; nothing else can be done then.
fn log_drop_failure(result: Result<()>, what: &'static str) {
    if let Err(error) = result {
        tracing::warn!(%error, "releasing a {what} failed");
    }
}
