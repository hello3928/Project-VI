//! Title-visible handles: a bounded table from the values the title holds
//! to the host objects we own for it.
//!
//! A title handle is a 32-bit value the host never hands out:
//!
//! | bits  | holds |
//! |-------|-------|
//! | 0-1   | zero (Windows ignores them and titles may tag them; we mask them off) |
//! | 2-17  | the slot index, below [`MAX_TITLE_HANDLES`] |
//! | 18-29 | the slot's generation |
//! | 30    | [`TAG`], set |
//! | 31-63 | zero |
//!
//! Host kernel handles are multiples of 4 below 2^26 (a process holds at
//! most 2^24 handles) and pseudo handles are small negative numbers, so no
//! host handle has bit 30 set and nothing else: a value is ours exactly
//! when [`TitleHandle::from_raw`] accepts it, and any other value is the
//! host's and passes through to the host unchanged. Handles fit in 32 bits
//! sign-extended, as Windows promises for its own.
//!
//! Each slot holds its object in an [`Arc`]. A lookup clones the `Arc` under
//! a read lock and releases the lock before the caller makes its system
//! call; closing a handle removes the `Arc` from the table at once, and the
//! host object is released as soon as no call still in progress holds it,
//! as a Windows wait keeps its object alive past a `CloseHandle`.
//!
//! Closing bumps the slot's generation, so a stale handle (one closed, or
//! from a slot since reused) is [`HandleError::Stale`], not another
//! object. Freed slots are reused oldest first, so a slot's generation
//! wraps only after `MAX_TITLE_HANDLES * 4096` closes.
//!
//! All memory is taken when the table is made; nothing allocates afterwards
//! but the `Arc` of a new object.

use std::collections::VecDeque;
use std::sync::{Arc, PoisonError, RwLock};

/// The most handles a title may hold open at once. A create past it fails
/// with [`HandleError::Full`].
pub const MAX_TITLE_HANDLES: usize = 1 << INDEX_BITS;

/// The bit that marks a title handle.
pub const TAG: u32 = 1 << 30;

/// Bits of the slot index.
const INDEX_BITS: u32 = 16;
/// Bits of the generation.
const GENERATION_BITS: u32 = 12;
/// The low bits Windows ignores in a handle value.
const LOW_BITS: u32 = 2;
/// The mask of a generation.
const GENERATION_MASK: u32 = (1 << GENERATION_BITS) - 1;
/// The mask of an index.
const INDEX_MASK: u32 = (1 << INDEX_BITS) - 1;

const _: () = assert!(LOW_BITS + INDEX_BITS + GENERATION_BITS == 30);

/// A handle value the title holds for one of our objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TitleHandle(u32);

impl TitleHandle {
    /// The title handle `value` is, ignoring its two low bits; `None` when
    /// it is not one (then it is the host's).
    #[must_use]
    pub const fn from_raw(value: usize) -> Option<Self> {
        let value = value & !((1 << LOW_BITS) - 1);
        if value >> 31 != 0 || value & (TAG as usize) == 0 {
            return None;
        }
        #[expect(clippy::cast_possible_truncation, reason = "bits 31 and up are clear")]
        let value = value as u32;
        Some(Self(value))
    }

    /// The value the title sees.
    #[must_use]
    pub const fn raw(self) -> usize {
        self.0 as usize
    }

    /// The slot index.
    #[must_use]
    pub const fn index(self) -> usize {
        ((self.0 >> LOW_BITS) & INDEX_MASK) as usize
    }

    /// The slot generation this handle was made for.
    #[must_use]
    pub const fn generation(self) -> u32 {
        (self.0 >> (LOW_BITS + INDEX_BITS)) & GENERATION_MASK
    }

    /// The handle of slot `index` at `generation`.
    const fn new(index: u32, generation: u32) -> Self {
        debug_assert!(index <= INDEX_MASK && generation <= GENERATION_MASK);
        Self(TAG | (generation << (LOW_BITS + INDEX_BITS)) | (index << LOW_BITS))
    }
}

/// Why a handle could not be used or made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HandleError {
    /// The slot is free or holds a later object: the handle was closed.
    #[error("the handle is closed or stale")]
    Stale,
    /// The index is past the table's capacity.
    #[error("the handle is not in this table")]
    OutOfRange,
    /// All slots are in use.
    #[error("the title holds the most handles allowed")]
    Full,
}

/// One slot: its current generation and its object, if open.
#[derive(Debug)]
struct Slot<T> {
    generation: u32,
    object: Option<Arc<T>>,
}

/// The table's state, behind its lock.
#[derive(Debug)]
struct Slots<T> {
    entries: Vec<Slot<T>>,
    /// Free indices, oldest first. Never longer than `slots`.
    free: VecDeque<u32>,
    open: usize,
    peak: usize,
}

/// A bounded, generation-checked table of title handles.
#[derive(Debug)]
pub struct HandleTable<T> {
    inner: RwLock<Slots<T>>,
    capacity: usize,
}

/// A slot taken for an object not made yet; returned to the table when
/// dropped unfilled.
#[derive(Debug)]
pub struct Reservation<'a, T> {
    table: &'a HandleTable<T>,
    index: u32,
    filled: bool,
}

impl<T> HandleTable<T> {
    /// A table of `capacity` slots, all allocated now.
    ///
    /// # Panics
    ///
    /// If `capacity` is 0 or above [`MAX_TITLE_HANDLES`]: a table size is
    /// a constant of ours, not title input.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        assert!(
            capacity > 0 && capacity <= MAX_TITLE_HANDLES,
            "a handle table holds 1 to MAX_TITLE_HANDLES slots"
        );
        let entries = (0..capacity)
            .map(|_| Slot {
                generation: 0,
                object: None,
            })
            .collect();
        let mut free = VecDeque::with_capacity(capacity);
        // `capacity` is at most 2^16, so every index fits in u32.
        free.extend((0..capacity).filter_map(|index| u32::try_from(index).ok()));
        Self {
            inner: RwLock::new(Slots {
                entries,
                free,
                open: 0,
                peak: 0,
            }),
            capacity,
        }
    }

    /// Takes a free slot for an object about to be made.
    ///
    /// # Errors
    ///
    /// [`HandleError::Full`] when every slot is in use.
    pub fn reserve(&self) -> Result<Reservation<'_, T>, HandleError> {
        let mut inner = self.write();
        let index = inner.free.pop_front().ok_or(HandleError::Full)?;
        inner.open += 1;
        inner.peak = inner.peak.max(inner.open);
        Ok(Reservation {
            table: self,
            index,
            filled: false,
        })
    }

    /// Puts `object` in a free slot and returns its handle.
    ///
    /// # Errors
    ///
    /// [`HandleError::Full`] when every slot is in use; `object` is dropped.
    pub fn insert(&self, object: T) -> Result<TitleHandle, HandleError> {
        Ok(self.reserve()?.fill(object))
    }

    /// The object behind `handle`.
    ///
    /// # Errors
    ///
    /// [`HandleError::OutOfRange`] or [`HandleError::Stale`].
    pub fn get(&self, handle: TitleHandle) -> Result<Arc<T>, HandleError> {
        let inner = self.read();
        let slot = inner
            .entries
            .get(handle.index())
            .ok_or(HandleError::OutOfRange)?;
        match &slot.object {
            Some(object) if slot.generation == handle.generation() => Ok(Arc::clone(object)),
            _ => Err(HandleError::Stale),
        }
    }

    /// A second handle to the object behind `handle`, as `DuplicateHandle`
    /// makes within a process.
    ///
    /// # Errors
    ///
    /// As [`HandleTable::get`], and [`HandleError::Full`].
    pub fn duplicate(&self, handle: TitleHandle) -> Result<TitleHandle, HandleError> {
        let object = self.get(handle)?;
        let reservation = self.reserve()?;
        Ok(reservation.fill_shared(object))
    }

    /// Closes `handle` and returns its object, which the caller drops after
    /// the table's lock is released (dropping may close a host handle).
    ///
    /// # Errors
    ///
    /// As [`HandleTable::get`]; the table is unchanged.
    pub fn close(&self, handle: TitleHandle) -> Result<Arc<T>, HandleError> {
        self.close_if(handle, |_| true)
            .and_then(|closed| closed.ok_or(HandleError::Stale))
    }

    /// Closes `handle` if `accept` approves its object; `Ok(None)` (and the
    /// table unchanged) if it does not.
    ///
    /// # Errors
    ///
    /// As [`HandleTable::get`].
    pub fn close_if(
        &self,
        handle: TitleHandle,
        accept: impl FnOnce(&T) -> bool,
    ) -> Result<Option<Arc<T>>, HandleError> {
        let mut inner = self.write();
        let slots = &mut *inner;
        let slot = slots
            .entries
            .get_mut(handle.index())
            .ok_or(HandleError::OutOfRange)?;
        match &slot.object {
            Some(object) if slot.generation == handle.generation() => {
                if !accept(object) {
                    return Ok(None);
                }
            }
            _ => return Err(HandleError::Stale),
        }
        let object = slot.object.take();
        slot.generation = (slot.generation + 1) & GENERATION_MASK;
        debug_assert!(slots.free.len() < self.capacity, "a slot is freed once");
        // The index came from the table, so it fits in u32.
        if let Ok(index) = u32::try_from(handle.index()) {
            slots.free.push_back(index);
        }
        slots.open -= 1;
        Ok(object)
    }

    /// Handles open now.
    #[must_use]
    pub fn open_count(&self) -> usize {
        self.read().open
    }

    /// The most handles open at once since the table was made.
    #[must_use]
    pub fn peak(&self) -> usize {
        self.read().peak
    }

    /// The table's ceiling.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Slots<T>> {
        // The lock guards plain data that every holder leaves consistent.
        self.inner.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Slots<T>> {
        self.inner.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Stores `object` in reserved slot `index`.
    fn store(&self, index: u32, object: Arc<T>) -> TitleHandle {
        let mut inner = self.write();
        let slot = &mut inner.entries[index as usize];
        debug_assert!(slot.object.is_none(), "a reserved slot is empty");
        slot.object = Some(object);
        TitleHandle::new(index, slot.generation)
    }

    /// Returns reserved, unfilled slot `index` to the free list.
    fn release(&self, index: u32) {
        let mut inner = self.write();
        debug_assert!(inner.free.len() < self.capacity, "a slot is freed once");
        inner.free.push_back(index);
        inner.open -= 1;
    }
}

impl<T> Reservation<'_, T> {
    /// Fills the slot with `object` and returns its handle.
    #[must_use]
    pub fn fill(self, object: T) -> TitleHandle {
        self.fill_shared(Arc::new(object))
    }

    fn fill_shared(mut self, object: Arc<T>) -> TitleHandle {
        self.filled = true;
        self.table.store(self.index, object)
    }
}

impl<T> Drop for Reservation<'_, T> {
    fn drop(&mut self) {
        if !self.filled {
            self.table.release(self.index);
        }
    }
}

#[cfg(test)]
#[path = "handles_tests.rs"]
mod tests;
