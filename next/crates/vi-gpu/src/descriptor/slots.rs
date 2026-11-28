//! The bookkeeping of a host descriptor heap used as a cache: which host
//! slot holds which title descriptor, which slots are free, which the GPU
//! may still read, and which resource each one views. No D3D12 here
//! (`crate::descriptor::heap` puts a host heap behind it), so every rule
//! is tested on the CPU.
//!
//! A slot is in one of three states:
//! - **free**: on the free stack, holding nothing;
//! - **live**: named by a title heap's entry, on the use list (least
//!   recently used first);
//! - **retiring**: named by nothing (its resource died, its title heap
//!   went away, or the title rewrote the descriptor), but work the GPU has
//!   not finished may still read it; on the retire list until the fence
//!   passes its last use.
//!
//! Every use is stamped with the recording that uses it (`use_at`: its
//! epoch and its list, `crate::submit::reclaim`), so a slot's stamp is
//! the highest epoch that used it and every list that did.
//! [`SlotBook::set_holders`] says which lists hold which recordings. A
//! live slot is evicted only when the rule frees its stamp, and a
//! retiring slot is freed only then, so a slot is never rewritten while a
//! recording that may still run, or a submission in flight, reads it. A
//! recording kept open holds the slots it used, and no others.
//!
//! **Twins.** One title descriptor may be read through two host views:
//! a program that samples a texture and one that writes it, a typed
//! buffer read here and written there. The cache keys each access by the
//! words with bits of word 7 flipped ([`ACCESS_BITS`]), and a key that
//! differs from an entry's only there is the same descriptor for another
//! access: its slot becomes the entry's **twin**, live beside it, instead
//! of retiring it. The entry names one of the two, the one used last
//! (a reference to the other swaps them, counted); the other is on no
//! title entry but stays live and on the use list, evicted like any slot.
//! A third access retires the unnamed twin. Shaders read the entry when
//! they run, so a draw recorded before a swap and run after it reads the
//! other view: each swap is counted ([`SlotCounts::swaps`]).
//!
//! A slot names its resource by [`ResourceId`] only: it holds no
//! reference, so it never keeps a resource alive. When the resource dies,
//! [`SlotBook::release_resource`] retires every slot that views it, in
//! time proportional to those slots (each resource heads a list of its
//! slots).
//!
//! Every array is allocated when the book is made or a title heap is
//! added, with a ceiling; nothing on the lookup path allocates.

use crate::descriptor::decode::ViewWords;
use crate::error::{GpuError, Result};
use crate::submit::reclaim::{Holders, Lists, Stamp};

/// The most title heaps one book serves.
pub const MAX_TITLE_HEAPS: usize = 256;

/// The most descriptors one title heap may have. Grand Theft Auto VI's
/// largest view heap has about 1.1 million.
pub const MAX_TITLE_HEAP_DESCRIPTORS: u32 = 1 << 21;

/// The most resources a book tracks (the size of its resource index).
pub const MAX_TRACKED_RESOURCES: u32 = 1 << 20;

/// "No slot", "no list member", "no resource".
const NONE: u32 = u32::MAX;

/// The most live slots a claim looks at, from the least recently used,
/// for one the rule frees.
const MAX_EVICT_LOOKS: usize = 64;

/// The most retiring slots [`SlotBook::set_holders`] looks at; those
/// still read go to the back of the retire list, so the next call looks
/// at others first.
const MAX_RETIRE_LOOKS: usize = 4_096;

/// The bits of a key's word 7 that say how the descriptor is used
/// (`crate::descriptor::cache`'s access): keys that differ only there are
/// one descriptor, for two accesses.
pub(crate) const ACCESS_BITS: u32 = 3 << 30;

/// A slot of a host shader-visible heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostSlot(u32);

impl HostSlot {
    /// Its index in the host heap.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }

    /// The slot at heap index `index`.
    pub(crate) const fn from_index(index: u32) -> Self {
        Self(index)
    }
}

/// A title descriptor heap registered with a book.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TitleHeapId(u32);

impl TitleHeapId {
    /// Its index in the book's title heap table (below
    /// [`MAX_TITLE_HEAPS`]).
    #[must_use]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A resource a host view reads, by its index in the resource owner's
/// table (below the book's resource limit). The owner calls
/// `release_resource` when the resource dies, before the index is reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceId(pub u32);

/// What a book holds and has done, for the diagnostics line and for
/// tests that check counts return to zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotCounts {
    /// Host slots in all.
    pub capacity: u32,
    /// Live slots: those a title heap entry names, and their twins.
    pub live: u32,
    /// Live slots holding a named descriptor for another access, named by
    /// no entry (one per pair of twins).
    pub twins: u32,
    /// Slots waiting for the GPU to pass their last use.
    pub retiring: u32,
    /// Slots holding nothing.
    pub free: u32,
    /// Title heaps registered.
    pub title_heaps: u32,
    /// References answered from a live slot.
    pub hits: u64,
    /// References that made a host descriptor.
    pub misses: u64,
    /// Live slots taken back for another descriptor.
    pub evictions: u64,
    /// References answered by an entry's twin, which the entry then
    /// names.
    pub swaps: u64,
    /// Slots dropped because the title rewrote the descriptor.
    pub stale: u64,
    /// Slots retired because their resource died.
    pub released: u64,
    /// References refused because every slot was in use by the GPU.
    pub refused: u64,
    /// References whose words were no descriptor.
    pub decode_errors: u64,
}

/// Which list a slot is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Free,
    Live,
    Retiring,
}

/// One slot's record.
#[derive(Clone, Copy, Debug)]
struct Slot {
    words: ViewWords,
    state: State,
    title_heap: u32,
    title_index: u32,
    /// The slot holding the same descriptor for another access.
    twin: u32,
    resource: u32,
    res_prev: u32,
    res_next: u32,
    prev: u32,
    next: u32,
    /// The recordings that used it: the highest epoch, and their lists.
    last_use: Stamp,
}

const EMPTY: Slot = Slot {
    words: [0; 8],
    state: State::Free,
    title_heap: NONE,
    title_index: NONE,
    twin: NONE,
    resource: NONE,
    res_prev: NONE,
    res_next: NONE,
    prev: NONE,
    next: NONE,
    last_use: Stamp::new(0, Lists::NONE),
};

/// A doubly linked list threaded through the slots' `prev` and `next`.
#[derive(Clone, Copy, Debug)]
struct List {
    head: u32,
    tail: u32,
}

const EMPTY_LIST: List = List {
    head: NONE,
    tail: NONE,
};

/// What a lookup found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lookup {
    /// A live slot holds these words for this entry; it is touched.
    Hit(HostSlot),
    /// Nothing does: the caller claims a slot and makes the descriptor.
    Miss,
}

/// Where a title heap's entries live (the host slot of each of its
/// descriptors): memory of the book's own, or a buffer shaders read them
/// from (`crate::descriptor::cache`).
pub trait TableMemory: core::fmt::Debug + Send {
    /// How many entries.
    fn len(&self) -> usize;
    /// Whether it has none.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Entry `at` (below `len`).
    fn get(&self, at: usize) -> u32;
    /// Sets entry `at` (below `len`).
    fn set(&mut self, at: usize, slot: u32);
    /// The GPU address shaders read the entries at, or 0 for memory no
    /// shader reads.
    fn gpu_address(&self) -> u64 {
        0
    }
}

/// Entries in memory of the book's own.
#[derive(Debug)]
struct OwnedTable(Vec<u32>);

impl TableMemory for OwnedTable {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn get(&self, at: usize) -> u32 {
        self.0[at]
    }

    fn set(&mut self, at: usize, slot: u32) {
        self.0[at] = slot;
    }
}

/// The bookkeeping of one host heap.
#[derive(Debug)]
pub(crate) struct SlotBook {
    slots: Vec<Slot>,
    free: Vec<u32>,
    live: List,
    retiring: List,
    titles: Vec<Option<Box<dyn TableMemory>>>,
    resources: Vec<u32>,
    /// Which lists held which recordings when the book was last told.
    holders: Holders,
    counts: SlotCounts,
}

impl SlotBook {
    /// A book of `capacity` slots tracking resources below
    /// `max_resources`.
    pub(crate) fn new(capacity: u32, max_resources: u32) -> Result<Self> {
        check_bound("slot capacity", capacity, u32::MAX)?;
        check_bound(
            "tracked resources",
            max_resources,
            MAX_TRACKED_RESOURCES + 1,
        )?;
        let n = to_usize(capacity);
        let mut titles = Vec::with_capacity(MAX_TITLE_HEAPS);
        titles.resize_with(MAX_TITLE_HEAPS, || None);
        Ok(Self {
            slots: vec![EMPTY; n],
            // Popped from the end: slot 0 is handed out first.
            free: (0..capacity).rev().collect(),
            live: EMPTY_LIST,
            retiring: EMPTY_LIST,
            titles,
            resources: vec![NONE; to_usize(max_resources)],
            holders: Holders::through(0),
            counts: SlotCounts {
                capacity,
                free: capacity,
                ..SlotCounts::default()
            },
        })
    }

    /// What it holds and has done.
    pub(crate) fn counts(&self) -> SlotCounts {
        self.counts
    }

    /// The resource live slot `slot` views, if any.
    pub(crate) fn resource_of(&self, slot: HostSlot) -> Option<ResourceId> {
        let s = self.slots.get(to_usize(slot.0))?;
        (s.state == State::Live && s.resource != NONE).then_some(ResourceId(s.resource))
    }

    /// Counts a reference whose words were no descriptor.
    pub(crate) fn note_decode_error(&mut self) {
        self.counts.decode_errors += 1;
    }

    /// Registers a title heap of `count` descriptors, none referenced, its
    /// entries in memory of the book's own.
    pub(crate) fn add_title_heap(&mut self, count: u32) -> Result<TitleHeapId> {
        check_bound("title heap size", count, MAX_TITLE_HEAP_DESCRIPTORS + 1)?;
        self.add_title_heap_in(Box::new(OwnedTable(vec![NONE; to_usize(count)])))
    }

    /// Registers a title heap whose entries live in `memory` (one per
    /// descriptor, all [`u32::MAX`]: none referenced), such as a buffer
    /// shaders read them from.
    pub(crate) fn add_title_heap_in(
        &mut self,
        memory: Box<dyn TableMemory>,
    ) -> Result<TitleHeapId> {
        check_bound(
            "title heap size",
            to_u32(memory.len()),
            MAX_TITLE_HEAP_DESCRIPTORS + 1,
        )?;
        let at = self
            .titles
            .iter()
            .position(Option::is_none)
            .ok_or(GpuError::Full {
                what: "the title heap table",
                ceiling: MAX_TITLE_HEAPS as u64,
            })?;
        self.titles[at] = Some(memory);
        self.counts.title_heaps += 1;
        Ok(TitleHeapId(u32::try_from(at).unwrap_or(NONE)))
    }

    /// Forgets a title heap: every slot it names retires. Its entries'
    /// memory is handed back, for the caller to keep while the GPU may
    /// still read it.
    pub(crate) fn remove_title_heap(&mut self, heap: TitleHeapId) -> Result<Box<dyn TableMemory>> {
        let table = self
            .titles
            .get_mut(to_usize(heap.0))
            .and_then(Option::take)
            .ok_or(GpuError::OutOfRange {
                what: "title heap",
                value: u64::from(heap.0),
                bound: MAX_TITLE_HEAPS as u64,
            })?;
        self.counts.title_heaps -= 1;
        for at in 0..table.len() {
            let slot = table.get(at);
            if slot != NONE {
                self.retire_pair(slot);
            }
        }
        Ok(table)
    }

    /// The host slot of descriptor `index` of `heap` (`u32::MAX`: none), as
    /// shaders find it; `None` for no such heap or index.
    pub(crate) fn title_entry(&self, heap: TitleHeapId, index: u32) -> Option<u32> {
        let table = self.titles.get(to_usize(heap.0))?.as_ref()?;
        (to_usize(index) < table.len()).then(|| table.get(to_usize(index)))
    }

    /// Finds entry `index` of `heap` holding `words`, or its twin holding
    /// them (the entry then names the twin), touching it for a use by the
    /// submission with fence value `use_at`. An entry that holds the same
    /// descriptor for another access is a miss that keeps it, for
    /// [`SlotBook::commit`] to pair; one that holds other words was
    /// rewritten by the title: it and its twin retire.
    pub(crate) fn lookup(
        &mut self,
        heap: TitleHeapId,
        index: u32,
        words: &ViewWords,
        use_at: impl Into<Stamp>,
    ) -> Result<Lookup> {
        let use_at = use_at.into();
        let mut slot = self.entry(heap, index)?;
        if slot == NONE {
            return Ok(Lookup::Miss);
        }
        let held = self.slots[to_usize(slot)];
        if held.words != *words {
            if held.twin != NONE && self.slots[to_usize(held.twin)].words == *words {
                self.set_entry(heap, index, held.twin);
                self.counts.swaps += 1;
                slot = held.twin;
            } else if same_descriptor(&held.words, words) {
                return Ok(Lookup::Miss);
            } else {
                self.counts.stale += 1;
                self.retire_pair(slot);
                return Ok(Lookup::Miss);
            }
        }
        self.touch(slot, use_at);
        self.counts.hits += 1;
        Ok(Lookup::Hit(HostSlot(slot)))
    }

    /// A slot to make a descriptor in: a free one, else the least
    /// recently used live one, of the first [`MAX_EVICT_LOOKS`], that no
    /// recording may still read.
    pub(crate) fn claim(&mut self) -> Result<HostSlot> {
        if self.free.is_empty() {
            self.collect_all();
        }
        if let Some(slot) = self.free.pop() {
            self.counts.free -= 1;
            return Ok(HostSlot(slot));
        }
        let Some(oldest) = self.evictable() else {
            self.counts.refused += 1;
            return Err(GpuError::Full {
                what: "the host descriptor heap",
                ceiling: u64::from(self.counts.capacity),
            });
        };
        self.unlink_entry(oldest);
        self.counts.evictions += 1;
        self.counts.live -= 1;
        self.slots[to_usize(oldest)] = EMPTY;
        Ok(HostSlot(oldest))
    }

    /// The least recently used live slot the rule frees, of the first
    /// [`MAX_EVICT_LOOKS`]: one that a recording kept open uses does not
    /// stop the ones after it from being evicted.
    fn evictable(&self) -> Option<u32> {
        let mut slot = self.live.head;
        for _ in 0..MAX_EVICT_LOOKS {
            if slot == NONE {
                return None;
            }
            let s = &self.slots[to_usize(slot)];
            if self.holders.frees(s.last_use) {
                return Some(slot);
            }
            slot = s.next;
        }
        None
    }

    /// Gives back a claimed slot whose descriptor could not be made.
    pub(crate) fn unclaim(&mut self, slot: HostSlot) {
        debug_assert_eq!(self.slots[to_usize(slot.0)].state, State::Free);
        self.free.push(slot.0);
        self.counts.free += 1;
    }

    /// Records a claimed slot as holding `words` for entry `index` of
    /// `heap`, viewing `resource`, used by the recording `use_at`.
    pub(crate) fn commit(
        &mut self,
        slot: HostSlot,
        heap: TitleHeapId,
        index: u32,
        words: &ViewWords,
        resource: Option<ResourceId>,
        use_at: impl Into<Stamp>,
    ) -> Result<()> {
        let use_at = use_at.into();
        assert_eq!(
            self.slots[to_usize(slot.0)].state,
            State::Free,
            "commit a claimed slot"
        );
        if let Some(id) = resource {
            check_bound("resource id", id.0, to_u32(self.resources.len()))?;
        }
        let entry = self.entry(heap, index)?;
        let twin = self.make_room(entry, words);
        let s = &mut self.slots[to_usize(slot.0)];
        *s = Slot {
            words: *words,
            state: State::Live,
            title_heap: heap.0,
            title_index: index,
            last_use: use_at,
            ..EMPTY
        };
        if twin != NONE {
            self.pair(slot.0, twin);
        }
        self.set_entry(heap, index, slot.0);
        if let Some(id) = resource {
            self.link_resource(slot.0, id.0);
        }
        push_back(&mut self.slots, &mut self.live, slot.0);
        self.counts.live += 1;
        self.counts.misses += 1;
        Ok(())
    }

    /// Clears the way for a slot of `words` at an entry naming `entry`:
    /// returns the slot that stays as its twin (`NONE` for none), and
    /// retires the rest. The same descriptor for another access stays (its
    /// own twin, a third access, retires); a slot of the same words, made
    /// meanwhile by another thread, retires and its twin stays; other words
    /// retire with their twin.
    fn make_room(&mut self, entry: u32, words: &ViewWords) -> u32 {
        if entry == NONE {
            return NONE;
        }
        let held = self.slots[to_usize(entry)];
        if held.words == *words {
            self.retire(entry);
            held.twin
        } else if same_descriptor(&held.words, words) {
            if held.twin != NONE {
                self.retire(held.twin);
            }
            entry
        } else {
            self.retire_pair(entry);
            NONE
        }
    }

    /// Makes `a` and `b`, neither with a twin, each other's twin.
    fn pair(&mut self, a: u32, b: u32) {
        debug_assert!(self.slots[to_usize(a)].twin == NONE && self.slots[to_usize(b)].twin == NONE);
        self.slots[to_usize(a)].twin = b;
        self.slots[to_usize(b)].twin = a;
        self.counts.twins += 1;
    }

    /// Parts `slot` from its twin; the twin, or `NONE`.
    fn unpair(&mut self, slot: u32) -> u32 {
        let twin = self.slots[to_usize(slot)].twin;
        if twin != NONE {
            self.slots[to_usize(slot)].twin = NONE;
            self.slots[to_usize(twin)].twin = NONE;
            self.counts.twins -= 1;
        }
        twin
    }

    /// Retires `slot` and its twin.
    fn retire_pair(&mut self, slot: u32) {
        let twin = self.slots[to_usize(slot)].twin;
        self.retire(slot);
        if twin != NONE {
            self.retire(twin);
        }
    }

    /// Retires every slot that views `resource`; the lists that used
    /// them, which the resource's host object waits for as well.
    pub(crate) fn release_resource(&mut self, resource: ResourceId) -> Lists {
        let Some(&first) = self.resources.get(to_usize(resource.0)) else {
            return Lists::NONE;
        };
        let mut users = Lists::NONE;
        let mut slot = first;
        let mut left = self.slots.len();
        while slot != NONE && left > 0 {
            let s = &self.slots[to_usize(slot)];
            let next = s.res_next;
            users |= s.last_use.lists;
            self.retire(slot);
            self.counts.released += 1;
            slot = next;
            left -= 1;
        }
        debug_assert_eq!(self.resources[to_usize(resource.0)], NONE);
        users
    }

    /// Every recording up to epoch `completed` has completed, and nothing
    /// later is known: [`SlotBook::set_holders`] with
    /// [`Holders::through`].
    pub(crate) fn set_completed(&mut self, completed: u64) {
        self.set_holders(&Holders::through(completed));
    }

    /// Which lists hold which recordings now: the retiring slots the rule
    /// frees are freed, of the first [`MAX_RETIRE_LOOKS`]; the others go
    /// to the back of the retire list.
    pub(crate) fn set_holders(&mut self, holders: &Holders) {
        self.holders = *holders;
        let looks = to_usize(self.counts.retiring).min(MAX_RETIRE_LOOKS);
        for _ in 0..looks {
            let head = self.retiring.head;
            if head == NONE {
                break;
            }
            unlink(&mut self.slots, &mut self.retiring, head);
            if self.holders.frees(self.slots[to_usize(head)].last_use) {
                self.slots[to_usize(head)] = EMPTY;
                self.free.push(head);
                self.counts.retiring -= 1;
                self.counts.free += 1;
            } else {
                push_back(&mut self.slots, &mut self.retiring, head);
            }
        }
    }

    /// Frees every retiring slot the rule frees, the whole retire list,
    /// for when no slot is free.
    fn collect_all(&mut self) {
        let mut slot = self.retiring.head;
        let mut left = self.slots.len();
        while slot != NONE && left > 0 {
            let next = self.slots[to_usize(slot)].next;
            if self.holders.frees(self.slots[to_usize(slot)].last_use) {
                unlink(&mut self.slots, &mut self.retiring, slot);
                self.slots[to_usize(slot)] = EMPTY;
                self.free.push(slot);
                self.counts.retiring -= 1;
                self.counts.free += 1;
            }
            slot = next;
            left -= 1;
        }
    }

    /// Marks `slot` used by `use_at` and moves it to the back of the use
    /// list.
    fn touch(&mut self, slot: u32, use_at: Stamp) {
        let s = &mut self.slots[to_usize(slot)];
        s.last_use = s.last_use.merge(use_at);
        unlink(&mut self.slots, &mut self.live, slot);
        push_back(&mut self.slots, &mut self.live, slot);
    }

    /// Takes a live slot out of its title entry (which then names its
    /// twin, if it has one), its resource's list and the use list; it is
    /// then on no list and has no twin.
    fn unlink_entry(&mut self, slot: u32) {
        let s = self.slots[to_usize(slot)];
        debug_assert_eq!(s.state, State::Live);
        let twin = self.unpair(slot);
        if let Some(Some(table)) = self.titles.get_mut(to_usize(s.title_heap))
            && to_usize(s.title_index) < table.len()
            && table.get(to_usize(s.title_index)) == slot
        {
            table.set(to_usize(s.title_index), twin);
        }
        self.unlink_resource(slot);
        unlink(&mut self.slots, &mut self.live, slot);
    }

    /// A live slot is named by nothing from now on; it is freed once the
    /// GPU passes its last use.
    fn retire(&mut self, slot: u32) {
        self.unlink_entry(slot);
        self.counts.live -= 1;
        let s = &mut self.slots[to_usize(slot)];
        s.title_heap = NONE;
        s.title_index = NONE;
        if self.holders.frees(s.last_use) {
            *s = EMPTY;
            self.free.push(slot);
            self.counts.free += 1;
        } else {
            s.state = State::Retiring;
            push_back(&mut self.slots, &mut self.retiring, slot);
            self.counts.retiring += 1;
        }
    }

    fn link_resource(&mut self, slot: u32, resource: u32) {
        let head = self.resources[to_usize(resource)];
        let s = &mut self.slots[to_usize(slot)];
        s.resource = resource;
        s.res_prev = NONE;
        s.res_next = head;
        if head != NONE {
            self.slots[to_usize(head)].res_prev = slot;
        }
        self.resources[to_usize(resource)] = slot;
    }

    fn unlink_resource(&mut self, slot: u32) {
        let s = self.slots[to_usize(slot)];
        if s.resource == NONE {
            return;
        }
        if s.res_prev == NONE {
            self.resources[to_usize(s.resource)] = s.res_next;
        } else {
            self.slots[to_usize(s.res_prev)].res_next = s.res_next;
        }
        if s.res_next != NONE {
            self.slots[to_usize(s.res_next)].res_prev = s.res_prev;
        }
        let s = &mut self.slots[to_usize(slot)];
        (s.resource, s.res_prev, s.res_next) = (NONE, NONE, NONE);
    }

    /// The slot entry `index` of `heap` names (`NONE` for none).
    fn entry(&self, heap: TitleHeapId, index: u32) -> Result<u32> {
        let table = self
            .titles
            .get(to_usize(heap.0))
            .and_then(Option::as_ref)
            .ok_or(GpuError::OutOfRange {
                what: "title heap",
                value: u64::from(heap.0),
                bound: MAX_TITLE_HEAPS as u64,
            })?;
        if to_usize(index) >= table.len() {
            return Err(GpuError::OutOfRange {
                what: "title descriptor index",
                value: u64::from(index),
                bound: table.len() as u64,
            });
        }
        Ok(table.get(to_usize(index)))
    }

    fn set_entry(&mut self, heap: TitleHeapId, index: u32, slot: u32) {
        if let Some(Some(table)) = self.titles.get_mut(to_usize(heap.0))
            && to_usize(index) < table.len()
        {
            table.set(to_usize(index), slot);
        }
    }

    /// Checks every count and link against the slots; for tests.
    #[cfg(test)]
    pub(crate) fn check(&self) {
        let count = |state| self.slots.iter().filter(|s| s.state == state).count();
        assert_eq!(count(State::Live), to_usize(self.counts.live));
        assert_eq!(count(State::Retiring), to_usize(self.counts.retiring));
        assert_eq!(self.free.len(), to_usize(self.counts.free));
        assert_eq!(list_len(&self.slots, self.live), to_usize(self.counts.live));
        assert_eq!(
            list_len(&self.slots, self.retiring),
            to_usize(self.counts.retiring)
        );
        let named: usize = self
            .titles
            .iter()
            .flatten()
            .map(|t| (0..t.len()).filter(|&i| t.get(i) != NONE).count())
            .sum();
        assert_eq!(
            named + to_usize(self.counts.twins),
            to_usize(self.counts.live)
        );
        let paired = self.slots.iter().filter(|s| s.twin != NONE).count();
        assert_eq!(paired, 2 * to_usize(self.counts.twins));
        for (at, s) in self.slots.iter().enumerate() {
            if s.twin != NONE {
                assert_eq!(
                    self.slots[to_usize(s.twin)].twin,
                    to_u32(at),
                    "twins name each other"
                );
                assert_eq!(s.state, State::Live);
            }
        }
    }
}

/// Whether keys `a` and `b` are one descriptor for two accesses: equal but
/// for the access bits of word 7, and not equal.
fn same_descriptor(a: &ViewWords, b: &ViewWords) -> bool {
    a[..7] == b[..7] && a[7] != b[7] && (a[7] ^ b[7]) & !ACCESS_BITS == 0
}

/// Appends `slot` to `list`.
fn push_back(slots: &mut [Slot], list: &mut List, slot: u32) {
    let s = &mut slots[to_usize(slot)];
    s.prev = list.tail;
    s.next = NONE;
    if list.tail == NONE {
        list.head = slot;
    } else {
        slots[to_usize(list.tail)].next = slot;
    }
    list.tail = slot;
}

/// Takes `slot` out of `list`.
fn unlink(slots: &mut [Slot], list: &mut List, slot: u32) {
    let Slot { prev, next, .. } = slots[to_usize(slot)];
    if prev == NONE {
        list.head = next;
    } else {
        slots[to_usize(prev)].next = next;
    }
    if next == NONE {
        list.tail = prev;
    } else {
        slots[to_usize(next)].prev = prev;
    }
    let s = &mut slots[to_usize(slot)];
    (s.prev, s.next) = (NONE, NONE);
}

#[cfg(test)]
fn list_len(slots: &[Slot], list: List) -> usize {
    let mut n = 0;
    let mut at = list.head;
    while at != NONE && n <= slots.len() {
        n += 1;
        at = slots[to_usize(at)].next;
    }
    n
}

/// Checks `value < bound`.
fn check_bound(what: &'static str, value: u32, bound: u32) -> Result<()> {
    if value < bound {
        Ok(())
    } else {
        Err(GpuError::OutOfRange {
            what,
            value: u64::from(value),
            bound: u64::from(bound),
        })
    }
}

/// A slot index as an array index (`u32` always fits on the 64-bit
/// hosts this crate builds for).
fn to_usize(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// An array length as a `u32` bound (lengths here come from `u32`s).
fn to_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

#[cfg(test)]
#[path = "slots_tests.rs"]
mod tests;
