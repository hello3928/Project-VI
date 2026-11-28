//! When memory a list may read is free to use again: the reclamation
//! rule, shared by everything a recording references and the device
//! keeps for the GPU (descriptor slots, released resources' host
//! objects, the page table's views, removed slot tables, staging
//! buffers).
//!
//! **Stamps.** Each of those items carries a [`Stamp`]: an epoch, and the
//! set of pool lists ([`Lists`], one bit per list) that may read it.
//!
//! - An item recordings use is stamped with the highest epoch of the
//!   recordings that used it, and the bit of each list they were recorded
//!   on ([`Stamp::merge`]).
//! - An item the title released is stamped with the pool's epoch at the
//!   release (every recording that can still reach it was handed out by
//!   then), and the lists that used it, plus every list in flight then
//!   ([`Holders::in_flight`]) for what lists reach through tables the GPU
//!   reads when it runs them.
//!
//! **The rule** ([`Holders::frees`]). An item is free when its epoch is no
//! higher than the last one handed out and none of its lists holds a
//! recording at or below its epoch: being recorded, or submitted and not
//! yet complete on the GPU. A list holds one recording at a time, and a
//! list is handed out again only once its last submission has completed;
//! so a list that holds nothing, or holds a recording with a higher epoch,
//! is done with every recording of its own that used the item (a use
//! would have raised the item's epoch to that recording's, and a released
//! item cannot be reached by a recording handed out after the release).
//!
//! What this buys: a recording the title keeps open holds back only what
//! it references itself, not everything stamped after it, which is what
//! an epoch shared by the whole pool did. A list's bit stays on an item
//! after that list's recording has completed, so an item a list used in
//! an earlier recording waits for the list's current recording too: a
//! wait no longer than one recording, or, for the list of a recording kept
//! open, for the few items its earlier recordings used.
//!
//! **Snapshots.** [`Holders`] is taken from the pool with no lock
//! (`crate::submit::CommandPool::holders`): the last epoch handed out is
//! read first, then each list. A list handed out meanwhile has a higher
//! epoch than the one read, so what it uses is not free by this snapshot;
//! a list being handed out shows its previous, lower epoch, which only
//! keeps more. A snapshot stays sound later: it can only be too careful.

use core::ops::{BitOr, BitOrAssign};

use crate::submit::MAX_COMMAND_LISTS;

/// How many lists a set can name: the pool's ceiling.
const LISTS: usize = MAX_COMMAND_LISTS as usize;

const _: () = assert!(LISTS <= 128, "one bit per list in a u128");

/// A set of the pool's lists, one bit per list slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Lists(u128);

impl Lists {
    /// No list.
    pub const NONE: Self = Self(0);
    /// Every list: an item stamped with it waits for every list, the rule
    /// of an epoch shared by the whole pool.
    pub const ALL: Self = Self(u128::MAX);

    /// The set of list slot `slot` alone (none past the pool's ceiling).
    #[must_use]
    pub const fn of(slot: u32) -> Self {
        if (slot as usize) < LISTS {
            Self(1_u128 << slot)
        } else {
            Self::NONE
        }
    }

    /// Whether it names no list.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// How many lists it names.
    #[must_use]
    pub const fn len(self) -> u32 {
        self.0.count_ones()
    }

    /// The lists in both.
    #[must_use]
    pub const fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Its bits.
    #[must_use]
    pub const fn bits(self) -> u128 {
        self.0
    }

    /// The set of `bits`, as [`Lists::bits`] gives them.
    #[must_use]
    pub const fn from_bits(bits: u128) -> Self {
        Self(bits)
    }
}

impl BitOr for Lists {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOrAssign for Lists {
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// What an item lists may read is stamped with: an epoch and the lists
/// (see the module's "Stamps").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stamp {
    /// The epoch: the highest of the recordings that used the item, or
    /// the pool's at its release.
    pub epoch: u64,
    /// The lists that may read it.
    pub lists: Lists,
}

impl Stamp {
    /// A stamp of `epoch` for `lists`.
    #[must_use]
    pub const fn new(epoch: u64, lists: Lists) -> Self {
        Self { epoch, lists }
    }

    /// The stamp of an item used both as `self` and as `other` say.
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        Self {
            epoch: self.epoch.max(other.epoch),
            lists: self.lists | other.lists,
        }
    }
}

impl From<u64> for Stamp {
    /// A stamp of `epoch` that waits for every list: the rule of an
    /// epoch shared by the whole pool, for callers that know no lists.
    fn from(epoch: u64) -> Self {
        Self::new(epoch, Lists::ALL)
    }
}

/// Which lists hold which recordings, at one moment (see the module's
/// "Snapshots").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Holders {
    /// The last epoch handed out when the snapshot was taken.
    latest: u64,
    /// Lists holding a recording: being recorded, or in flight.
    held: Lists,
    /// Lists in flight: submitted, not yet complete.
    in_flight: Lists,
    /// The epoch of each held list's recording.
    epochs: [u64; LISTS],
}

impl Holders {
    /// A snapshot in which every recording up to `epoch` has completed
    /// and nothing later is known: an item is free when its epoch is no
    /// higher.
    #[must_use]
    pub const fn through(epoch: u64) -> Self {
        Self {
            latest: epoch,
            held: Lists::NONE,
            in_flight: Lists::NONE,
            epochs: [0; LISTS],
        }
    }

    /// A snapshot of `latest`, the last epoch handed out, to which
    /// [`Holders::hold`] adds the lists that hold recordings.
    #[must_use]
    pub(crate) const fn at(latest: u64) -> Self {
        Self::through(latest)
    }

    /// List `slot` holds the recording of `epoch`, in flight when
    /// `in_flight`.
    pub(crate) fn hold(&mut self, slot: u32, epoch: u64, in_flight: bool) {
        let Some(at) = self.epochs.get_mut(slot as usize) else {
            return;
        };
        *at = epoch;
        self.held |= Lists::of(slot);
        if in_flight {
            self.in_flight |= Lists::of(slot);
        }
    }

    /// The last epoch handed out.
    #[must_use]
    pub fn latest(&self) -> u64 {
        self.latest
    }

    /// The lists in flight.
    #[must_use]
    pub fn in_flight(&self) -> Lists {
        self.in_flight
    }

    /// The lists that hold a recording.
    #[must_use]
    pub fn held(&self) -> Lists {
        self.held
    }

    /// Whether an item stamped `stamp` is read by no list now and by no
    /// recording handed out later (the module's "The rule").
    #[must_use]
    pub fn frees(&self, stamp: Stamp) -> bool {
        if stamp.epoch > self.latest {
            return false;
        }
        let mut lists = stamp.lists.and(self.held).bits();
        // At most one turn per list: each clears one bit.
        for _ in 0..LISTS {
            if lists == 0 {
                break;
            }
            let slot = lists.trailing_zeros() as usize;
            if self.epochs[slot] <= stamp.epoch {
                return false;
            }
            lists &= lists - 1;
        }
        true
    }

    /// The highest epoch at or below which no list holds a recording:
    /// what an epoch shared by the whole pool would free up to.
    #[must_use]
    pub fn oldest_held(&self) -> Option<u64> {
        let mut lists = self.held.bits();
        let mut oldest = None::<u64>;
        for _ in 0..LISTS {
            if lists == 0 {
                break;
            }
            let epoch = self.epochs[lists.trailing_zeros() as usize];
            oldest = Some(oldest.map_or(epoch, |o| o.min(epoch)));
            lists &= lists - 1;
        }
        oldest
    }
}

impl From<u64> for Holders {
    fn from(epoch: u64) -> Self {
        Self::through(epoch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lists 0 (epoch 1, kept open), 1 (epoch 7, in flight) and 2 (epoch
    /// 9, being recorded); the last epoch handed out is 9.
    fn holders() -> Holders {
        let mut h = Holders::at(9);
        h.hold(0, 1, false);
        h.hold(1, 7, true);
        h.hold(2, 9, false);
        h
    }

    #[test]
    fn a_recording_kept_open_holds_back_only_what_its_list_used() {
        let h = holders();
        // Used by list 3 alone, which holds nothing now.
        assert!(h.frees(Stamp::new(5, Lists::of(3))));
        // Used last by list 0's open recording.
        assert!(!h.frees(Stamp::new(1, Lists::of(0) | Lists::of(3))));
        // Used by list 1 at epoch 4: its recording of 7 came after it.
        assert!(h.frees(Stamp::new(4, Lists::of(1))));
        // Used by list 1 up to 7: in flight.
        assert!(!h.frees(Stamp::new(7, Lists::of(1))));
        // Not handed out yet when the snapshot was taken.
        assert!(!h.frees(Stamp::new(10, Lists::NONE)));
        assert_eq!(h.in_flight(), Lists::of(1));
        assert_eq!(h.oldest_held(), Some(1));
    }

    #[test]
    fn a_stamp_for_every_list_is_the_shared_epoch_rule() {
        let h = holders();
        assert!(!h.frees(Stamp::from(1)), "list 0 holds epoch 1");
        assert!(h.frees(Stamp::from(0)));
        let through = Holders::through(5);
        assert!(through.frees(Stamp::from(5)));
        assert!(!through.frees(Stamp::from(6)));
        assert_eq!(through.oldest_held(), None);
    }

    #[test]
    fn merged_stamps_keep_the_highest_epoch_and_every_list() {
        let a = Stamp::new(3, Lists::of(1));
        let b = Stamp::new(8, Lists::of(5));
        assert_eq!(a.merge(b), Stamp::new(8, Lists::of(1) | Lists::of(5)));
        assert_eq!(Lists::of(128), Lists::NONE, "past the ceiling");
        assert_eq!(Lists::of(100).len(), 1, "a slot past 64");
        assert_eq!((Lists::of(1) | Lists::of(5)).len(), 2);
    }
}
