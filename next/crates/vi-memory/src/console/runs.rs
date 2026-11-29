//! Where a range of title memory lies in sections: runs of whole pages,
//! each showing consecutive pages of one section in order
//! ([`SectionRun`]), and a count of the views unmapped, by which a reader
//! of runs knows when to look again ([`ViewChanges`]).
//!
//! Physical pages are one view each (`crate::console`), so a buffer the
//! title places in them is as many views as pages, but pages mapped in
//! the order they were allocated show one section's pages in order: a few
//! runs. The GPU side reaches each run through one heap over that part of
//! its section (`crate::Section::view`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{MemoryError, Result};
use crate::units::{PAGE_SIZE, SectionId, SectionOffset, TitleAddress};

/// Whole pages of title memory showing consecutive bytes of one section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionRun {
    /// Its first title address, on a page.
    pub at: TitleAddress,
    /// Its length in bytes, whole pages.
    pub len: u64,
    /// The section it shows.
    pub section: SectionId,
    /// Where in the section its first page is.
    pub offset: SectionOffset,
}

/// How many views of console memory have been unmapped so far: what a
/// title address shows changes only after the view showing it is
/// unmapped, so runs read when it was `n` still hold while it is `n`.
/// Shared, read with no lock.
#[derive(Clone, Debug, Default)]
pub struct ViewChanges(Arc<AtomicU64>);

impl ViewChanges {
    /// The count now.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    /// Counts one view unmapped.
    pub(crate) fn note(&self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

/// Writes to `out` the runs of the pages holding `[at, at + len)`, as
/// `shown` says what each page shows, in address order; how many. The
/// first run starts at `at`'s page, the last ends at the end of the page
/// holding the range's last byte.
///
/// # Errors
/// [`MemoryError::BadSize`] for an empty range or one past
/// `out.len()` runs; [`MemoryError::NotMapped`] for a page that shows
/// nothing.
pub(crate) fn runs_of(
    shown: impl Fn(TitleAddress) -> Option<(SectionId, SectionOffset)>,
    at: TitleAddress,
    len: u64,
    out: &mut [SectionRun],
) -> Result<usize> {
    let first = at.get() - at.get() % PAGE_SIZE;
    let end = at
        .get()
        .checked_add(len)
        .and_then(|e| e.checked_next_multiple_of(PAGE_SIZE))
        .filter(|_| len > 0)
        .ok_or(MemoryError::BadSize {
            what: "title memory looked up in runs",
            value: len,
            ceiling: u64::MAX - at.get(),
        })?;
    let mut count: usize = 0;
    let room = out.len() as u64;
    // One pass per page of the range.
    for page in (first..end).step_by(usize::try_from(PAGE_SIZE).unwrap_or(usize::MAX)) {
        let here = TitleAddress::new(page);
        let (section, offset) = shown(here).ok_or(MemoryError::NotMapped { at: here })?;
        if let Some(last) = count.checked_sub(1).map(|i| &mut out[i])
            && extends(last, section, offset)
        {
            last.len += PAGE_SIZE;
            continue;
        }
        let slot = out.get_mut(count).ok_or(MemoryError::BadSize {
            what: "runs of title memory",
            value: count as u64 + 1,
            ceiling: room,
        })?;
        *slot = SectionRun {
            at: here,
            len: PAGE_SIZE,
            section,
            offset,
        };
        count += 1;
    }
    Ok(count)
}

/// Whether a page showing `offset` of `section` continues `run`.
fn extends(run: &SectionRun, section: SectionId, offset: SectionOffset) -> bool {
    run.section == section && run.offset.get() + run.len == offset.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(raw: u32) -> SectionId {
        SectionId::from_raw(raw).unwrap()
    }

    const BASE: u64 = 1 << 32;

    /// Pages from `BASE` on: 0-2 section 1 pages 5-7, 3 section 2 page 0,
    /// 4 section 2 page 2, 5 section 1 page 8, 6 nothing.
    fn shown(at: TitleAddress) -> Option<(SectionId, SectionOffset)> {
        let page = (at.get() - BASE) / PAGE_SIZE;
        let (s, p) = match page {
            0..=2 => (1, 5 + page),
            3 => (2, 0),
            4 => (2, 2),
            5 => (1, 8),
            _ => return None,
        };
        Some((id(s), SectionOffset::new(p * PAGE_SIZE)))
    }

    fn run(page: u64, pages: u64, section: u32, at_page: u64) -> SectionRun {
        SectionRun {
            at: TitleAddress::new(BASE + page * PAGE_SIZE),
            len: pages * PAGE_SIZE,
            section: id(section),
            offset: SectionOffset::new(at_page * PAGE_SIZE),
        }
    }

    #[test]
    fn consecutive_pages_of_one_section_are_one_run_and_any_break_starts_another() {
        let mut out = [run(0, 0, 1, 0); 8];
        let at = TitleAddress::new(BASE + 100);
        let n = runs_of(shown, at, 6 * PAGE_SIZE - 200, &mut out).unwrap();
        assert_eq!(
            &out[..n],
            &[
                run(0, 3, 1, 5),
                run(3, 1, 2, 0),
                run(4, 1, 2, 2),
                run(5, 1, 1, 8)
            ],
            "a gap in one section and a return to an earlier one both break"
        );
        let n = runs_of(shown, at, 1, &mut out).unwrap();
        assert_eq!(&out[..n], &[run(0, 1, 1, 5)], "a byte is its page");
    }

    #[test]
    fn an_unmapped_page_too_many_runs_or_an_empty_range_is_refused() {
        let mut out = [run(0, 0, 1, 0); 2];
        let at = TitleAddress::new(BASE);
        assert!(matches!(
            runs_of(shown, at, 7 * PAGE_SIZE, &mut [run(0, 0, 1, 0); 8]),
            Err(MemoryError::NotMapped { at }) if at.get() == BASE + 6 * PAGE_SIZE
        ));
        assert!(matches!(
            runs_of(shown, at, 5 * PAGE_SIZE, &mut out),
            Err(MemoryError::BadSize { .. })
        ));
        assert!(matches!(
            runs_of(shown, at, 0, &mut out),
            Err(MemoryError::BadSize { .. })
        ));
    }

    #[test]
    fn view_changes_are_shared_by_every_copy() {
        let changes = ViewChanges::default();
        let seen = changes.clone();
        changes.note();
        changes.note();
        assert_eq!(seen.count(), 2);
    }
}
