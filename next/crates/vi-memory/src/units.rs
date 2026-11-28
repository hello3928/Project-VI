//! The kinds of numbers title memory deals in, as types that cannot be
//! mixed up: a title address, an offset into a section, a page index in a
//! page table, a section's identity. Title addresses are host addresses
//! (the title's code runs natively), but they are still their own type.

use core::fmt;

use crate::error::{MemoryError, Result};

/// The page every mapping is made of: the host's allocation granularity,
/// and the console's physical page.
pub const PAGE_SIZE: u64 = 64 << 10;

/// An address the title sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TitleAddress(u64);

impl TitleAddress {
    /// The title address `value`.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Its numeric value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The address `bytes` further on, if it does not overflow.
    #[must_use]
    pub const fn checked_add(self, bytes: u64) -> Option<Self> {
        match self.0.checked_add(bytes) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Whether it lies on a page boundary.
    #[must_use]
    pub const fn is_page_aligned(self) -> bool {
        self.0.is_multiple_of(PAGE_SIZE)
    }
}

impl fmt::Display for TitleAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x}", self.0)
    }
}

/// A byte offset into a section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SectionOffset(u64);

impl SectionOffset {
    /// The offset `value`.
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

/// The index of a 64 KiB page in a page table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageIndex(u32);

impl PageIndex {
    /// The page index `value`.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Its numeric value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// A section's identity: unique among the sections this process has
/// made, never 0 (a page table entry of 0 is "nothing mapped").
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SectionId(u32);

impl SectionId {
    /// Its numeric value, as a page table entry stores it.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The identity stored as `value`, or `None` for 0.
    #[must_use]
    pub const fn from_raw(value: u32) -> Option<Self> {
        if value == 0 { None } else { Some(Self(value)) }
    }
}

/// `value` as a host size, or an error naming `what`.
pub(crate) fn to_usize(value: u64, what: &'static str) -> Result<usize> {
    usize::try_from(value).map_err(|_| MemoryError::BadSize {
        what,
        value,
        ceiling: u64::try_from(usize::MAX).unwrap_or(u64::MAX),
    })
}

/// Checks that `value` is a multiple of [`PAGE_SIZE`].
pub(crate) fn check_aligned(value: u64, what: &'static str) -> Result<()> {
    if value.is_multiple_of(PAGE_SIZE) {
        Ok(())
    } else {
        Err(MemoryError::Unaligned { what, value })
    }
}

/// Checks that `value` is a non-zero multiple of [`PAGE_SIZE`] no larger
/// than `ceiling`.
pub(crate) fn check_size(value: u64, ceiling: u64, what: &'static str) -> Result<()> {
    if value == 0 || value > ceiling {
        return Err(MemoryError::BadSize {
            what,
            value,
            ceiling,
        });
    }
    check_aligned(value, what)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_id_of_zero_is_none() {
        assert_eq!(SectionId::from_raw(0), None);
        assert_eq!(SectionId::from_raw(7).map(SectionId::get), Some(7));
    }

    #[test]
    fn sizes_must_be_non_zero_page_multiples_under_the_ceiling() {
        assert!(check_size(PAGE_SIZE, PAGE_SIZE, "s").is_ok());
        assert!(check_size(0, PAGE_SIZE, "s").is_err());
        assert!(check_size(2 * PAGE_SIZE, PAGE_SIZE, "s").is_err());
        assert_eq!(
            check_size(4096, PAGE_SIZE, "s"),
            Err(MemoryError::Unaligned {
                what: "s",
                value: 4096
            })
        );
    }

    #[test]
    fn title_addresses_add_without_overflow() {
        assert_eq!(
            TitleAddress::new(u64::MAX).checked_add(1),
            None,
            "overflow is None"
        );
        assert!(TitleAddress::new(PAGE_SIZE * 3).is_page_aligned());
        assert!(!TitleAddress::new(PAGE_SIZE + 1).is_page_aligned());
    }
}
