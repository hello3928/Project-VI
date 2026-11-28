//! `DirectStorage`'s writes into physical pages, on console memory.
//!
//! A request names its destination as a list of page numbers. The writer
//! resolves them [`CHUNK`] at a time into a fixed array under the console
//! memory lock, then writes that chunk's bytes with the lock released
//! (`vi_memory::console::write_physical` maps short-lived views of the
//! pages' sections), so no lock is held across the system calls and
//! nothing is allocated. Console memory that does not exist yet holds no
//! pages, so a write into it fails.

use std::sync::{Arc, Mutex};

use vi_memory::console::{ConsoleMemory, PageNumber, PhysicalPage, write_physical};

use super::lock;
use crate::storage::{PagesError, PhysicalPages};

/// Pages resolved per lock.
const CHUNK: usize = 64;
/// Bytes of one physical page.
const PAGE_BYTES: usize = 64 << 10;

/// The page writer of one title memory.
pub(super) struct ConsolePages {
    console: Arc<Mutex<Option<ConsoleMemory>>>,
}

impl ConsolePages {
    pub(super) fn new(console: Arc<Mutex<Option<ConsoleMemory>>>) -> Self {
        Self { console }
    }

    /// Resolves `numbers` into `slots`, under the lock.
    fn resolve(
        &self,
        numbers: &[u64],
        slots: &mut [Option<PhysicalPage>; CHUNK],
    ) -> Result<(), PagesError> {
        debug_assert!(numbers.len() <= CHUNK, "one chunk at a time");
        let guard = lock(&self.console);
        let console = guard.as_ref().ok_or(PagesError)?;
        for (slot, &number) in slots.iter_mut().zip(numbers) {
            let page = console.physical_page(PageNumber::new(number));
            *slot = Some(page.map_err(|_| PagesError)?);
        }
        Ok(())
    }
}

impl PhysicalPages for ConsolePages {
    fn write(&self, pages: &[u64], offset: usize, data: &[u8]) -> Result<(), PagesError> {
        let end = offset.checked_add(data.len()).ok_or(PagesError)?;
        let needed = end.div_ceil(PAGE_BYTES);
        let pages = pages.get(..needed).ok_or(PagesError)?;
        let mut slots: [Option<PhysicalPage>; CHUNK] = [const { None }; CHUNK];
        let chunk_bytes = CHUNK * PAGE_BYTES;
        for (index, numbers) in pages.chunks(CHUNK).enumerate() {
            slots.fill(None);
            self.resolve(numbers, &mut slots)?;
            // The chunk's part of the page space, and of the data.
            let base = index * chunk_bytes;
            let from = base.max(offset);
            let to = (base + chunk_bytes).min(end);
            let part = data.get(from - offset..to - offset).ok_or(PagesError)?;
            write_physical(slots.iter().flatten(), from - base, part).map_err(|error| {
                tracing::debug!(%error, "a DirectStorage page write failed");
                PagesError
            })?;
        }
        slots.fill(None);
        Ok(())
    }
}
