//! The device's table of title resources: what each one's memory is, its
//! host home, and the host objects of released resources the GPU may
//! still read.
//!
//! A resource is named by a [`ResourceId`] (its index here, below
//! [`MAX_RESOURCES`]) and a generation, so a stale name (a resource the
//! title released, whose index was reused) finds nothing. Title addresses
//! map to resources through an ordered index, so a view's address finds
//! the resource that holds it ([`Resources::at_address`]); several
//! resources may overlap (placed resources alias), and the latest made
//! wins.
//!
//! A resource's host home is made before it enters the table, by the
//! caller and with no lock held (`crate::xbox::gpu::Gpu::make_home`): the
//! table only records it. When the title releases a resource, its home
//! goes to the graveyard, stamped with the pool's current epoch: every
//! list that may read it has that epoch or a lower one, so once the
//! pool's retired epoch reaches the stamp ([`Resources::bury`]) the host
//! object is dropped. The graveyard holds at most [`MAX_GRAVES`]; past
//! that the oldest is dropped early, logged (the GPU may then read a
//! released resource, as it could on the console).

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use vi_core::RateLimited;

use crate::buffer::BufferHome;
use crate::descriptor::ResourceId;
use crate::error::{GpuError, Result};
use crate::texture::HostTexture;

/// The most title resources alive at once (the descriptor cache's
/// resource index has the same size).
pub(crate) const MAX_RESOURCES: u32 = crate::descriptor::MAX_TRACKED_RESOURCES;

/// The most released host objects kept for the GPU at once.
pub(crate) const MAX_GRAVES: usize = 16_384;

/// The most overlapping resources an address lookup looks past.
const OVERLAP_LOOKS: usize = 16;

/// The most resources starting before a written range that a write's
/// lookup looks at (a write is reported per file read, not per store).
const MAX_OVERLAP_SCAN: usize = 4_096;

/// What a resource is, as the table needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// A buffer.
    Buffer,
    /// A texture.
    Texture,
}

/// A resource's host home.
#[derive(Clone, Debug)]
pub(crate) enum Home {
    /// A buffer's.
    Buffer(BufferHome),
    /// A texture's.
    Texture(Arc<HostTexture>),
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
    home: Option<Home>,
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
    graveyard: VecDeque<(u64, Home)>,
    early: Option<RateLimited>,
    made: u64,
}

impl Resources {
    /// Records a new resource of `shape` over title memory `start..start +
    /// bytes`, living in `home` on the host.
    ///
    /// # Errors
    /// [`GpuError::Full`] at [`MAX_RESOURCES`].
    pub(crate) fn add(
        &mut self,
        start: u64,
        bytes: u64,
        shape: Shape,
        home: Option<Home>,
    ) -> Result<ResourceKey> {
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
                home: None,
            });
            index
        };
        self.made += 1;
        let entry = &mut self.entries[index as usize];
        entry.made = self.made;
        entry.generation = entry.generation.wrapping_add(1);
        (entry.live, entry.start, entry.bytes, entry.shape) = (true, start, bytes, shape);
        entry.home = home;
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
    /// pool's retired epoch reaches `epoch`. Returns the home, for the
    /// caller to let go of what it holds outside this table (a section
    /// heap's use), with no lock held.
    pub(crate) fn remove(&mut self, key: ResourceKey, epoch: u64) -> Option<Home> {
        self.live(key)?;
        let index = key.id.0;
        let entry = &mut self.entries[index as usize];
        entry.live = false;
        self.by_address.remove(&(entry.start, index));
        let home = entry.home.take();
        self.free.push(index);
        let home = home?;
        if self.graveyard.len() >= MAX_GRAVES {
            self.graveyard.pop_front();
            let early = self.early.get_or_insert_with(|| {
                RateLimited::new("the resource graveyard is full; a host object was released early")
            });
            if let Some(count) = early.tick() {
                tracing::warn!(count, "{}", early.message());
            }
        }
        self.graveyard.push_back((epoch, home.clone()));
        Some(home)
    }

    /// Takes out of the graveyard the host objects no list reads any more:
    /// those stamped at or below `retired`, at most `out.len()`, for the
    /// caller to drop with no lock held; how many.
    pub(crate) fn bury(&mut self, retired: u64, out: &mut [Option<Home>]) -> usize {
        let mut count = 0;
        while count < out.len() && self.graveyard.front().is_some_and(|(e, _)| *e <= retired) {
            out[count] = self.graveyard.pop_front().map(|(_, home)| home);
            count += 1;
        }
        count
    }

    /// The live resource whose memory holds `address`, and the offset of
    /// `address` in it.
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

    /// The host home of live buffer `key`.
    pub(crate) fn buffer(&self, key: ResourceKey) -> Option<BufferHome> {
        match self.live(key)?.home.as_ref()? {
            Home::Buffer(home) => Some(home.clone()),
            Home::Texture(_) => None,
        }
    }

    /// The host texture of live texture `key`.
    pub(crate) fn texture(&self, key: ResourceKey) -> Option<Arc<HostTexture>> {
        match self.live(key)?.home.as_ref()? {
            Home::Texture(texture) => Some(Arc::clone(texture)),
            Home::Buffer(_) => None,
        }
    }

    /// The host texture of the live resource at index `id`, if it is a
    /// texture (descriptor slots name resources by index alone).
    pub(crate) fn texture_by_id(&self, id: ResourceId) -> Option<Arc<HostTexture>> {
        let entry = self.entries.get(usize::try_from(id.0).ok()?)?;
        match entry.home.as_ref().filter(|_| entry.live)? {
            Home::Texture(texture) => Some(Arc::clone(texture)),
            Home::Buffer(_) => None,
        }
    }

    /// The host textures of live textures whose memory meets `at..at +
    /// len`, at most `out.len()`; how many.
    pub(crate) fn textures_over(
        &self,
        at: u64,
        len: u64,
        out: &mut [Option<Arc<HostTexture>>],
    ) -> usize {
        let end = at.saturating_add(len);
        let mut count = 0;
        let starts = self.by_address.range(..(end, 0)).rev();
        for (&(_, index), &stop) in starts.take(MAX_OVERLAP_SCAN) {
            if count == out.len() {
                break;
            }
            if stop <= at {
                continue;
            }
            if let Some(Home::Texture(t)) = self.entries[index as usize].home.as_ref() {
                out[count] = Some(Arc::clone(t));
                count += 1;
            }
        }
        count
    }

    /// Copies the title's bytes of live buffer `key` into its home, if it
    /// is a copied one; the bytes copied.
    pub(crate) fn copy_in(&self, key: ResourceKey) -> u64 {
        let Some(Home::Buffer(home)) = self.live(key).and_then(|e| e.home.as_ref()) else {
            return 0;
        };
        if home.is_zero_copy() {
            return 0;
        }
        // SAFETY: the entry is live, so its resource (and the title memory
        // it holds) is alive: a resource leaves the table before its
        // memory is freed, under this table's lock, which the caller holds.
        unsafe { home.copy_in() }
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
        let heap = table.add(0x10_0000, 0x1_0000, Shape::Buffer, None).unwrap();
        let alias = table.add(0x10_0000, 0x100, Shape::Texture, None).unwrap();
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
        let first = table.add(0x1000, 0x100, Shape::Buffer, None).unwrap();
        table.remove(first, 1);
        let second = table.add(0x2000, 0x100, Shape::Buffer, None).unwrap();
        assert_eq!(first.id, second.id, "the index is reused");
        assert!(table.memory(first).is_none());
        assert_eq!(table.memory(second), Some((Shape::Buffer, 0x2000, 0x100)));
        table.remove(second, 2);
        table.remove(second, 2);
        assert_eq!(table.counts(), (0, 0));
    }
}
