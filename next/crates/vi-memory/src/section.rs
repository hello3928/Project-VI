//! Sections: pagefile-backed file mappings, the memory the title's GPU
//! data lives in. A section is the console's physical memory for one
//! allocation: views of it are where the CPU sees it (`crate::space`), and
//! a D3D12 heap opened on it is where the GPU sees it (`crate::gpu`).
//!
//! A section's pages are committed when it is made ([`Backing::Committed`],
//! charged to the commit limit at once, zero-filled on first touch) or
//! when a view of them is mapped ([`Backing::Reserved`]). Only committed
//! sections open as GPU heaps (`crate::gpu`).

use core::sync::atomic::{AtomicU32, Ordering};

use windows_sys::Win32::Foundation::HANDLE;

use crate::error::{MemoryError, Result};
use crate::os;
use crate::units::{SectionId, SectionOffset, check_aligned, check_size};

/// The largest section this crate makes: the title's whole GPU memory fits
/// several times over.
pub const MAX_SECTION_BYTES: u64 = 64 << 30;

/// The next section identity. The crate's one process-wide value: section
/// identities are unique in the process, so page tables of different
/// spaces never confuse two sections.
static NEXT_SECTION_ID: AtomicU32 = AtomicU32::new(1);

/// When a section's pages are committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// All at once, when the section is made (`SEC_COMMIT`).
    Committed,
    /// When a view showing them is mapped (`SEC_RESERVE`).
    Reserved,
}

/// A pagefile-backed section; dropping it closes its handle (views and
/// heaps of it keep the memory alive on their own).
#[derive(Debug)]
pub struct Section {
    handle: HANDLE,
    size: u64,
    id: SectionId,
    backing: Backing,
}

// SAFETY: a section handle may be used and closed from any thread; the
// struct holds nothing else.
unsafe impl Send for Section {}
// SAFETY: as above; no method mutates through `&self`.
unsafe impl Sync for Section {}

impl Section {
    /// A section of `size` bytes: a non-zero multiple of 64 KiB, at most
    /// [`MAX_SECTION_BYTES`].
    ///
    /// # Errors
    /// [`MemoryError::BadSize`] or [`MemoryError::Unaligned`] for a bad
    /// size, [`MemoryError::Os`] when the system refuses (for
    /// [`Backing::Committed`], typically the commit limit).
    pub fn new(size: u64, backing: Backing) -> Result<Self> {
        check_size(size, MAX_SECTION_BYTES, "section size")?;
        let id = next_id()?;
        let handle = os::create_section(size, backing == Backing::Committed)?;
        tracing::debug!(id = id.get(), size, ?backing, "section made");
        Ok(Self {
            handle,
            size,
            id,
            backing,
        })
    }

    /// Its size in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Its identity.
    #[must_use]
    pub fn id(&self) -> SectionId {
        self.id
    }

    /// When its pages are committed.
    #[must_use]
    pub fn backing(&self) -> Backing {
        self.backing
    }

    /// Its handle, for mapping views and opening heaps; it stays owned
    /// here.
    pub(crate) fn handle(&self) -> HANDLE {
        self.handle
    }

    /// A view of its `len` bytes from `offset`, both multiples of 64 KiB,
    /// mapped wherever the system finds room: what a D3D12 heap over that
    /// part alone is opened from (`OpenExistingHeapFromAddress`, which
    /// gives the commit back on release, `SPIKE.md`). It shows the same
    /// memory as every other view of those pages.
    ///
    /// # Errors
    /// [`MemoryError::Unaligned`], or [`MemoryError::OutOfRange`] past the
    /// section's end; [`MemoryError::Os`] when the system refuses.
    pub fn view(&self, offset: SectionOffset, len: u64) -> Result<SectionView> {
        check_aligned(offset.get(), "section view offset")?;
        check_aligned(len, "section view length")?;
        let out_of_range = MemoryError::OutOfRange {
            what: "section view",
            start: offset.get(),
            len,
        };
        let end = offset.get().checked_add(len).ok_or(out_of_range.clone())?;
        if len == 0 || end > self.size {
            return Err(out_of_range);
        }
        let bytes = usize::try_from(len).map_err(|_| out_of_range)?;
        let at = os::map_view_anywhere(self.handle, offset.get(), bytes)?;
        Ok(SectionView { at, len })
    }
}

/// A view of part of a section that this value owns, mapped wherever the
/// system found room ([`Section::view`]), unmapped on drop. The view keeps
/// the memory it shows alive on its own, after the section's handle is
/// closed.
#[derive(Debug)]
pub struct SectionView {
    at: usize,
    len: u64,
}

impl SectionView {
    /// Its first byte's address.
    #[must_use]
    pub fn address(&self) -> usize {
        self.at
    }

    /// Its length in bytes.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether it is empty (never: [`Section::view`] makes none).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for SectionView {
    fn drop(&mut self) {
        if let Err(e) = os::unmap_view(self.at, false) {
            tracing::warn!(error = %e, "a section view was not unmapped");
        }
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        os::close_handle(self.handle);
    }
}

/// A fresh section identity.
fn next_id() -> Result<SectionId> {
    let raw = NEXT_SECTION_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| MemoryError::SectionIdsExhausted)?;
    SectionId::from_raw(raw).ok_or(MemoryError::SectionIdsExhausted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::PAGE_SIZE;

    #[test]
    fn sections_have_distinct_identities() {
        let a = Section::new(PAGE_SIZE, Backing::Committed).unwrap();
        let b = Section::new(PAGE_SIZE, Backing::Reserved).unwrap();
        assert_ne!(a.id(), b.id());
        assert_eq!(a.size(), PAGE_SIZE);
        assert_eq!(b.backing(), Backing::Reserved);
    }

    #[test]
    fn unaligned_empty_or_huge_sections_are_refused() {
        assert!(matches!(
            Section::new(4096, Backing::Committed),
            Err(MemoryError::Unaligned { .. })
        ));
        assert!(matches!(
            Section::new(0, Backing::Committed),
            Err(MemoryError::BadSize { .. })
        ));
        assert!(matches!(
            Section::new(MAX_SECTION_BYTES + PAGE_SIZE, Backing::Reserved),
            Err(MemoryError::BadSize { .. })
        ));
    }
}
