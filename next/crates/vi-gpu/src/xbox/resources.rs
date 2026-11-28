//! The device's table of title resources: what each one's memory is, its
//! host home once a command needs one, and the host objects of released
//! resources the GPU may still read.
//!
//! A resource is named by a [`ResourceId`] (its index here, below
//! [`MAX_RESOURCES`]) and a generation, so a stale name (a resource the
//! title released, whose index was reused) finds nothing. Title addresses
//! map to resources through an ordered index, so a view's address finds
//! the resource that holds it ([`Resources::at_address`]); several
//! resources may overlap (placed resources alias), and the latest made
//! wins.
//!
//! When the title releases a resource, its host home goes to the
//! graveyard, stamped with the pool's current epoch: every list that may
//! read it has that epoch or a lower one, so once the pool's retired epoch
//! reaches the stamp ([`Resources::bury`]) the host object is dropped. The
//! graveyard holds at most [`MAX_GRAVES`]; past that the oldest is dropped
//! early, logged (the GPU may then read a released resource, as it could
//! on the console).

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use vi_core::RateLimited;

use crate::buffer::HostBuffer;
use crate::descriptor::ResourceId;
use crate::error::{GpuError, Result};

/// The most title resources alive at once (the descriptor cache's
/// resource index has the same size).
pub(crate) const MAX_RESOURCES: u32 = crate::descriptor::MAX_TRACKED_RESOURCES;

/// The most released host objects kept for the GPU at once.
pub(crate) const MAX_GRAVES: usize = 16_384;

/// The most overlapping resources an address lookup looks past.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the draw path calls it once translated programs bind descriptor tables"
    )
)]
const OVERLAP_LOOKS: usize = 16;

/// What a resource is, as the table needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// A buffer.
    Buffer,
    /// A texture.
    Texture,
}

/// A live resource's record.
#[derive(Debug)]
struct Entry {
    /// When it was made, counting every resource the table has made.
    made: u64,
    generation: u32,
    live: bool,
    start: u64,
    bytes: u64,
    shape: Shape,
    host: Option<Arc<HostBuffer>>,
}

/// A name of a resource that survives reuse of its index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ResourceKey {
    /// Its index.
    pub(crate) id: ResourceId,
    generation: u32,
}

/// The device's resources.
#[derive(Debug, Default)]
pub(crate) struct Resources {
    entries: Vec<Entry>,
    free: Vec<u32>,
    by_address: BTreeMap<(u64, u32), u64>,
    graveyard: VecDeque<(u64, Arc<HostBuffer>)>,
    early: Option<RateLimited>,
    made: u64,
}

impl Resources {
    /// Records a new resource of `shape` over title memory `start..start +
    /// bytes`.
    ///
    /// # Errors
    /// [`GpuError::Full`] at [`MAX_RESOURCES`].
    pub(crate) fn add(&mut self, start: u64, bytes: u64, shape: Shape) -> Result<ResourceKey> {
        let index = if let Some(index) = self.free.pop() {
            index
        } else {
            let index = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
            if index >= MAX_RESOURCES {
                return Err(GpuError::Full {
                    what: "the resource table",
                    ceiling: u64::from(MAX_RESOURCES),
                });
            }
            self.entries.push(Entry {
                made: 0,
                generation: 0,
                live: false,
                start: 0,
                bytes: 0,
                shape,
                host: None,
            });
            index
        };
        self.made += 1;
        let entry = &mut self.entries[index as usize];
        entry.made = self.made;
        entry.generation = entry.generation.wrapping_add(1);
        (entry.live, entry.start, entry.bytes, entry.shape) = (true, start, bytes, shape);
        self.by_address
            .insert((start, index), start.saturating_add(bytes));
        Ok(ResourceKey {
            id: ResourceId(index),
            generation: entry.generation,
        })
    }

    /// The live entry `key` names.
    fn live(&self, key: ResourceKey) -> Option<&Entry> {
        let entry = self.entries.get(usize::try_from(key.id.0).ok()?)?;
        (entry.live && entry.generation == key.generation).then_some(entry)
    }

    /// Forgets the resource `key` names; its host home is kept until the
    /// pool's retired epoch reaches `epoch`.
    pub(crate) fn remove(&mut self, key: ResourceKey, epoch: u64) {
        if self.live(key).is_none() {
            return;
        }
        let index = key.id.0;
        let entry = &mut self.entries[index as usize];
        entry.live = false;
        self.by_address.remove(&(entry.start, index));
        if let Some(host) = entry.host.take() {
            if self.graveyard.len() >= MAX_GRAVES {
                self.graveyard.pop_front();
                let early = self.early.get_or_insert_with(|| {
                    RateLimited::new(
                        "the resource graveyard is full; a host object was released early",
                    )
                });
                if let Some(count) = early.tick() {
                    tracing::warn!(count, "{}", early.message());
                }
            }
            self.graveyard.push_back((epoch, host));
        }
        self.free.push(index);
    }

    /// Drops the host objects no list reads any more: those stamped at or
    /// below `retired`.
    pub(crate) fn bury(&mut self, retired: u64) {
        while self.graveyard.front().is_some_and(|(e, _)| *e <= retired) {
            self.graveyard.pop_front();
        }
    }

    /// The live resource whose memory holds `address`, and the offset of
    /// `address` in it.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the draw path calls it once translated programs bind descriptor tables"
        )
    )]
    pub(crate) fn at_address(&self, address: u64) -> Option<(ResourceKey, u64)> {
        self.by_address
            .range(..=(address, u32::MAX))
            .rev()
            .take(OVERLAP_LOOKS)
            .filter(|&(&(start, _), &end)| start <= address && address < end)
            .max_by_key(|&(&(_, index), _)| self.entries[index as usize].made)
            .map(|(&(start, index), _)| {
                let generation = self.entries[index as usize].generation;
                let key = ResourceKey {
                    id: ResourceId(index),
                    generation,
                };
                (key, address - start)
            })
    }

    /// The shape and memory of the resource `key` names.
    #[cfg(test)]
    pub(crate) fn memory(&self, key: ResourceKey) -> Option<(Shape, u64, u64)> {
        self.live(key).map(|e| (e.shape, e.start, e.bytes))
    }

    /// The host home of buffer `key`, made with `make` the first time.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] for a stale key or a texture; what `make`
    /// fails with.
    pub(crate) fn host_buffer(
        &mut self,
        key: ResourceKey,
        make: impl FnOnce(u64, u64) -> Result<HostBuffer>,
    ) -> Result<Arc<HostBuffer>> {
        let Some(entry) = self.live(key).filter(|e| e.shape == Shape::Buffer) else {
            return Err(GpuError::OutOfRange {
                what: "buffer resource",
                value: u64::from(key.id.0),
                bound: u64::from(MAX_RESOURCES),
            });
        };
        if let Some(host) = &entry.host {
            return Ok(Arc::clone(host));
        }
        let host = Arc::new(make(entry.start, entry.bytes)?);
        self.entries[key.id.0 as usize].host = Some(Arc::clone(&host));
        Ok(host)
    }

    /// Copies the title's bytes of live buffer `key` into its host home,
    /// if it has one; the bytes copied.
    pub(crate) fn copy_in(&self, key: ResourceKey) -> u64 {
        let Some(host) = self.live(key).and_then(|e| e.host.as_ref()) else {
            return 0;
        };
        // SAFETY: the entry is live, so its resource (and the title memory
        // it holds) is alive: a resource leaves the table before its
        // memory is freed, under this table's lock, which the caller holds.
        unsafe { host.copy_in(0, host.bytes()) }
    }

    /// Live resources, released host objects kept for the GPU.
    pub(crate) fn counts(&self) -> (usize, usize) {
        let live = self.entries.iter().filter(|e| e.live).count();
        (live, self.graveyard.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_find_the_latest_live_resource_that_holds_them() {
        let mut table = Resources::default();
        let heap = table.add(0x10_0000, 0x1_0000, Shape::Buffer).unwrap();
        let alias = table.add(0x10_0000, 0x100, Shape::Texture).unwrap();
        assert_eq!(table.at_address(0x10_0010), Some((alias, 0x10)));
        assert_eq!(table.at_address(0x10_0200), Some((heap, 0x200)));
        assert_eq!(table.at_address(0x0f_ffff), None);
        assert_eq!(table.at_address(0x11_0000), None);
        table.remove(alias, 1);
        assert_eq!(table.at_address(0x10_0010), Some((heap, 0x10)));
    }

    #[test]
    fn a_stale_key_finds_nothing_and_counts_return_to_zero() {
        let mut table = Resources::default();
        let first = table.add(0x1000, 0x100, Shape::Buffer).unwrap();
        table.remove(first, 1);
        let second = table.add(0x2000, 0x100, Shape::Buffer).unwrap();
        assert_eq!(first.id, second.id, "the index is reused");
        assert!(table.memory(first).is_none());
        assert_eq!(table.memory(second), Some((Shape::Buffer, 0x2000, 0x100)));
        table.remove(second, 2);
        table.remove(second, 2);
        assert_eq!(table.counts(), (0, 0));
    }
}
