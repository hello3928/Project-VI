//! Writing into physical pages by number, whether or where they are mapped
//! (`DirectStorage` requests into physical pages, which the title often
//! maps only afterwards).
//!
//! A write resolves numbers to [`PhysicalPage`]s under the caller's lock
//! ([`ConsoleMemory::physical_page`]); each holds its section, so the
//! write itself ([`write_physical`]) runs without the lock and stays sound
//! if the title frees the pages meanwhile. It maps one short-lived view
//! per run of consecutive pages of one section, copies, and unmaps it when
//! the view is dropped.

use std::sync::Arc;

use super::ConsoleMemory;
use super::physical::PageNumber;
use crate::error::{MemoryError, Result};
use crate::os;
use crate::section::Section;
use crate::units::PAGE_SIZE;

/// [`PAGE_SIZE`] in bytes of a buffer.
const PAGE_BYTES: usize = 64 << 10;
const _: () = assert!(PAGE_BYTES as u64 == PAGE_SIZE);

/// A physical page resolved: its section, kept alive, and its index there.
#[derive(Clone, Debug)]
pub struct PhysicalPage {
    section: Arc<Section>,
    page: u32,
}

impl PhysicalPage {
    /// Whether `next` is the page after this one in the same section.
    fn is_followed_by(&self, next: &Self) -> bool {
        Arc::ptr_eq(&self.section, &next.section) && self.page.checked_add(1) == Some(next.page)
    }
}

impl ConsoleMemory {
    /// The page `number` stands for now.
    ///
    /// # Errors
    /// [`MemoryError::UnknownPage`] when no page has that number.
    pub fn physical_page(&self, number: PageNumber) -> Result<PhysicalPage> {
        let (id, page) = self.pages.get(number)?;
        let section = self
            .sections
            .get(id)
            .map(Arc::clone)
            .ok_or(MemoryError::UnknownPage { page: number.get() })?;
        Ok(PhysicalPage { section, page })
    }
}

/// A view mapped for one copy; unmapped when dropped.
struct TransientView {
    at: usize,
    len: usize,
}

impl TransientView {
    /// `pages` pages of `section` from page `first`.
    fn map(section: &Section, first: u32, pages: usize) -> Result<Self> {
        let len = pages
            .checked_mul(PAGE_BYTES)
            .ok_or(MemoryError::OutOfRange {
                what: "a section",
                start: u64::from(first),
                len: u64::MAX,
            })?;
        let offset = u64::from(first) * PAGE_SIZE;
        let at = os::map_view_anywhere(section.handle(), offset, len)?;
        Ok(Self { at, len })
    }

    /// Copies `data` to byte `at` of the view.
    fn copy_in(&self, at: usize, data: &[u8]) {
        assert!(
            at.checked_add(data.len())
                .is_some_and(|end| end <= self.len),
            "a copy stays inside its view"
        );
        // SAFETY: the view is mapped read-write for `len` bytes, which the
        // copy stays inside (asserted above), and is not Rust-owned memory.
        unsafe { os::copy_in(self.at + at, data) };
    }
}

impl Drop for TransientView {
    fn drop(&mut self) {
        if let Err(error) = os::unmap_view(self.at, false) {
            tracing::warn!(%error, "unmapping a page write's view failed");
        }
    }
}

/// Writes `data` into `pages`, one after another, from byte `offset` of
/// the first.
///
/// # Errors
/// [`MemoryError::OutOfRange`] when the bytes run past the last page (then
/// nothing is written); [`MemoryError::Os`] when a view cannot be mapped
/// (the runs before it are written).
pub fn write_physical(pages: &[PhysicalPage], offset: usize, data: &[u8]) -> Result<()> {
    let capacity = pages.len().saturating_mul(PAGE_BYTES);
    if offset
        .checked_add(data.len())
        .is_none_or(|end| end > capacity)
    {
        return Err(MemoryError::OutOfRange {
            what: "the pages given",
            start: u64::try_from(offset).unwrap_or(u64::MAX),
            len: u64::try_from(data.len()).unwrap_or(u64::MAX),
        });
    }
    let (mut index, mut skip, mut written) = (0, offset, 0);
    // Each pass takes a run of at least one page.
    for _ in 0..pages.len() {
        if index >= pages.len() || written == data.len() {
            break;
        }
        let first = &pages[index];
        let run = 1 + pages[index + 1..]
            .iter()
            .zip(&pages[index..])
            .take_while(|(next, previous)| previous.is_followed_by(next))
            .count();
        index += run;
        let bytes = run * PAGE_BYTES;
        if skip >= bytes {
            skip -= bytes;
            continue;
        }
        let n = (bytes - skip).min(data.len() - written);
        let view = TransientView::map(&first.section, first.page, run)?;
        view.copy_in(skip, &data[written..written + n]);
        written += n;
        skip = 0;
    }
    Ok(())
}
