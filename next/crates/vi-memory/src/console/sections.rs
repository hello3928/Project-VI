//! The sections of console memory and what keeps each alive: the
//! physical page numbers the title holds in it, and the pages of it views
//! show. A section with neither is dropped at once, which closes its
//! handle; its memory is gone with its last view.
//!
//! The table is sorted by section identity (identities only grow, so a
//! new section goes at the end), allocated once with room for
//! [`MAX_SECTIONS`], and refuses more.

use std::sync::Arc;

use crate::console::MAX_SECTIONS;
use crate::console::runs::ViewChanges;
use crate::error::{MemoryError, Result};
use crate::section::Section;
use crate::units::{PAGE_SIZE, SectionId};

/// One section and its counts.
#[derive(Debug)]
struct Entry {
    section: Arc<Section>,
    /// Physical page numbers given out for it and not freed.
    live_pages: u64,
    /// Pages of it shown by views, counted once per view.
    mapped_pages: u64,
}

/// The section table.
#[derive(Debug)]
pub(crate) struct Sections {
    entries: Vec<Entry>,
    bytes: u64,
    views: Views,
    changes: ViewChanges,
}

/// What a view is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Made {
    /// A run of committed memory.
    Committed,
    /// One physical page.
    Page,
    /// A part of a committed view that stays while the view is cut.
    Cut,
}

/// The views made so far, by what each was made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ViewsMade {
    /// Runs of committed memory ([`crate::console::ConsoleMemory::commit`]).
    pub committed: u64,
    /// Physical pages, one each
    /// ([`crate::console::ConsoleMemory::map_pages`]).
    pub pages: u64,
    /// Parts of committed views mapped again when the view is cut.
    pub cut: u64,
    /// Physical pages a mapping left as they were, because each showed
    /// the same page already: no view made, none unmapped.
    pub pages_kept: u64,
}

/// The views of console memory, counted against their ceiling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Views {
    /// Views mapped now.
    pub(crate) now: usize,
    /// The most mapped at once.
    pub(crate) peak: usize,
    /// The most that may be.
    pub(crate) ceiling: usize,
    /// New views refused at the ceiling.
    pub(crate) refused: u64,
    /// Views made so far, by what for.
    pub(crate) made: ViewsMade,
}

impl Sections {
    /// An empty table with room for [`MAX_SECTIONS`], whose sections may
    /// be shown by at most `view_ceiling` views.
    pub(crate) fn new(view_ceiling: usize) -> Self {
        Self {
            entries: Vec::with_capacity(MAX_SECTIONS),
            bytes: 0,
            views: Views {
                now: 0,
                peak: 0,
                ceiling: view_ceiling,
                refused: 0,
                made: ViewsMade::default(),
            },
            changes: ViewChanges::default(),
        }
    }

    /// The views counted.
    pub(crate) fn views(&self) -> Views {
        self.views
    }

    /// Checks that `new` more views stay within the ceiling, counting a
    /// refusal when they do not.
    ///
    /// # Errors
    /// [`MemoryError::ViewsFull`] past the ceiling.
    pub(crate) fn view_room(&mut self, new: usize) -> Result<()> {
        if self.views.now.saturating_add(new) > self.views.ceiling {
            self.views.refused += 1;
            return Err(MemoryError::ViewsFull {
                ceiling: self.views.ceiling,
            });
        }
        Ok(())
    }

    /// How many sections it holds.
    pub(crate) fn count(&self) -> usize {
        self.entries.len()
    }

    /// How many bytes they hold together.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// How many more it can take.
    pub(crate) fn room(&self) -> usize {
        MAX_SECTIONS - self.entries.len()
    }

    /// Adds `section`, kept alive by nothing yet: a page number
    /// ([`Sections::add_live_page`]) or a view ([`Sections::add_mapped`])
    /// must keep it next, or [`Sections::drop_unused`] drop it.
    ///
    /// # Errors
    /// [`MemoryError::SectionsFull`] at the ceiling; the section is
    /// dropped.
    pub(crate) fn insert(&mut self, section: Section) -> Result<Arc<Section>> {
        if self.entries.len() >= MAX_SECTIONS {
            return Err(MemoryError::SectionsFull {
                ceiling: MAX_SECTIONS,
            });
        }
        debug_assert!(
            self.entries
                .last()
                .is_none_or(|e| e.section.id() < section.id()),
            "identities only grow"
        );
        self.bytes += section.size();
        let section = Arc::new(section);
        self.entries.push(Entry {
            section: Arc::clone(&section),
            live_pages: 0,
            mapped_pages: 0,
        });
        Ok(section)
    }

    /// The section `id`, if the table holds it.
    pub(crate) fn get(&self, id: SectionId) -> Option<&Arc<Section>> {
        self.find(id).map(|i| &self.entries[i].section)
    }

    /// Counts a new view showing `len` bytes of `id`, made for `made`.
    pub(crate) fn add_mapped(&mut self, id: SectionId, len: u64, made: Made) {
        let found = self.find(id);
        debug_assert!(found.is_some(), "a view shows a section the table holds");
        if let Some(i) = found {
            self.entries[i].mapped_pages += len / PAGE_SIZE;
        }
        self.views.now += 1;
        self.views.peak = self.views.peak.max(self.views.now);
        let counted = &mut self.views.made;
        match made {
            Made::Committed => counted.committed += 1,
            Made::Page => counted.pages += 1,
            Made::Cut => counted.cut += 1,
        }
    }

    /// Counts a physical page a mapping left as it was.
    pub(crate) fn page_kept(&mut self) {
        self.views.made.pages_kept += 1;
    }

    /// Counts a view unmapped, the moment it is.
    pub(crate) fn view_unmapped(&mut self) {
        debug_assert!(self.views.now > 0, "counted in");
        self.views.now = self.views.now.saturating_sub(1);
        self.changes.note();
    }

    /// The count of views unmapped, shared.
    pub(crate) fn changes(&self) -> &ViewChanges {
        &self.changes
    }

    /// Counts `len` bytes of `id` no longer shown by a view (unmapped and
    /// counted with [`Sections::view_unmapped`]); drops the section when
    /// nothing keeps it.
    pub(crate) fn remove_mapped(&mut self, id: SectionId, len: u64) {
        let found = self.find(id);
        debug_assert!(found.is_some(), "a view showed a section the table holds");
        let Some(i) = found else { return };
        let entry = &mut self.entries[i];
        debug_assert!(entry.mapped_pages >= len / PAGE_SIZE, "counted in");
        entry.mapped_pages = entry.mapped_pages.saturating_sub(len / PAGE_SIZE);
        self.drop_if_unused(i);
    }

    /// Counts one page number of `id` given out.
    pub(crate) fn add_live_page(&mut self, id: SectionId) {
        let found = self.find(id);
        debug_assert!(
            found.is_some(),
            "a page number names a section the table holds"
        );
        if let Some(i) = found {
            self.entries[i].live_pages += 1;
        }
    }

    /// Counts one page number of `id` freed; drops the section when
    /// nothing keeps it.
    pub(crate) fn remove_live_page(&mut self, id: SectionId) {
        let found = self.find(id);
        debug_assert!(
            found.is_some(),
            "a page number names a section the table holds"
        );
        let Some(i) = found else { return };
        let entry = &mut self.entries[i];
        debug_assert!(entry.live_pages > 0, "counted in");
        entry.live_pages = entry.live_pages.saturating_sub(1);
        self.drop_if_unused(i);
    }

    /// Drops `id` if nothing keeps it (a section made for a view that
    /// could not be mapped).
    pub(crate) fn drop_unused(&mut self, id: SectionId) {
        if let Some(i) = self.find(id) {
            self.drop_if_unused(i);
        }
    }

    /// Drops entry `i` when no page number and no view keeps it.
    fn drop_if_unused(&mut self, i: usize) {
        let entry = &self.entries[i];
        if entry.live_pages == 0 && entry.mapped_pages == 0 {
            self.bytes -= entry.section.size();
            let entry = self.entries.remove(i);
            tracing::trace!(id = entry.section.id().get(), "section dropped");
        }
    }

    fn find(&self, id: SectionId) -> Option<usize> {
        self.entries
            .binary_search_by_key(&id, |e| e.section.id())
            .ok()
    }
}
