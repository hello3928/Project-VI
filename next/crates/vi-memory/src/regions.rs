//! Where the regions of a title space start: one bit per 64 KiB page, set
//! at the first page of each region (a placeholder or a view), so the
//! regions tile the space between the set bits. Page 0 always starts one.
//!
//! A second level has one bit per word, set while the word has a bit set,
//! so finding the region of a page, or where it ends, scans at most a few
//! hundred words however long the region is (16 Ki words and 256 summary
//! words for the largest space). Both are allocated once, for the space's
//! pages, and never grow; splitting and joining a region sets or clears
//! one bit of each. What a region holds is not kept here: the space's
//! page table says it (`crate::space`).

/// The region starts of one title space.
#[derive(Debug)]
pub(crate) struct Starts {
    words: Vec<u64>,
    /// Bit `w % 64` of entry `w / 64`: whether `words[w]` is not zero.
    summary: Vec<u64>,
    pages: usize,
    count: usize,
}

/// Bits per word.
const BITS: usize = 64;

/// The highest set bit of `bits` at or below `bit`, if any.
fn highest_at_or_below(bits: u64, bit: usize) -> Option<usize> {
    let bits = bits & (u64::MAX >> (BITS - 1 - bit));
    (bits != 0).then(|| BITS - 1 - bits.leading_zeros() as usize)
}

/// The lowest set bit of `bits` at or above `bit`, if any.
fn lowest_at_or_above(bits: u64, bit: usize) -> Option<usize> {
    let bits = bits & (u64::MAX << bit);
    (bits != 0).then(|| bits.trailing_zeros() as usize)
}

impl Starts {
    /// The starts of a space of `pages` pages (at least one) that is one
    /// region.
    pub(crate) fn new(pages: usize) -> Self {
        debug_assert!(pages > 0, "a space has a page");
        let words = pages.div_ceil(BITS);
        let mut starts = Self {
            words: vec![0; words],
            summary: vec![0; words.div_ceil(BITS)],
            pages,
            count: 0,
        };
        starts.set(0);
        starts
    }

    /// How many regions there are.
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// How many pages the space has.
    pub(crate) fn pages(&self) -> usize {
        self.pages
    }

    /// Whether a region starts at `page`.
    pub(crate) fn is_start(&self, page: usize) -> bool {
        page < self.pages && self.words[page / BITS] & (1 << (page % BITS)) != 0
    }

    /// Starts a region at `page`, inside the region holding it.
    pub(crate) fn split(&mut self, page: usize) {
        debug_assert!(
            page > 0 && page < self.pages && !self.is_start(page),
            "a split inside a region"
        );
        self.set(page);
    }

    /// Joins the region starting at `page` to the one before it.
    pub(crate) fn join(&mut self, page: usize) {
        debug_assert!(page > 0 && self.is_start(page), "a region after another");
        let word = page / BITS;
        self.words[word] &= !(1 << (page % BITS));
        if self.words[word] == 0 {
            self.summary[word / BITS] &= !(1 << (word % BITS));
        }
        self.count -= 1;
    }

    /// The first page of the region holding `page` (inside the space).
    pub(crate) fn start_of(&self, page: usize) -> usize {
        debug_assert!(page < self.pages, "a page of the space");
        let word = page / BITS;
        if let Some(bit) = highest_at_or_below(self.words[word], page % BITS) {
            return word * BITS + bit;
        }
        let Some(before) = word.checked_sub(1) else {
            return 0;
        };
        let (entry, bit) = (before / BITS, before % BITS);
        // At most every summary entry up to `entry` once; word 0 holds
        // page 0, so one is found.
        for e in (0..=entry).rev() {
            let at_most = if e == entry { bit } else { BITS - 1 };
            if let Some(w) = highest_at_or_below(self.summary[e], at_most) {
                let word = e * BITS + w;
                return word * BITS + highest_at_or_below(self.words[word], BITS - 1).unwrap_or(0);
            }
        }
        0
    }

    /// The page after the region holding `page`: the next region's first
    /// page, or the space's page count after the last region.
    pub(crate) fn end_of(&self, page: usize) -> usize {
        let next = page + 1;
        if next >= self.pages {
            return self.pages;
        }
        let word = next / BITS;
        if let Some(bit) = lowest_at_or_above(self.words[word], next % BITS) {
            return word * BITS + bit;
        }
        let after = word + 1;
        let (entry, bit) = (after / BITS, after % BITS);
        // At most every summary entry from `entry` on once.
        for e in entry..self.summary.len() {
            let at_least = if e == entry { bit } else { 0 };
            if let Some(w) = lowest_at_or_above(self.summary[e], at_least) {
                let word = e * BITS + w;
                let bit = lowest_at_or_above(self.words[word], 0).unwrap_or(0);
                return (word * BITS + bit).min(self.pages);
            }
        }
        self.pages
    }

    /// Sets the bit of `page`, which is clear.
    fn set(&mut self, page: usize) {
        let word = page / BITS;
        self.words[word] |= 1 << (page % BITS);
        self.summary[word / BITS] |= 1 << (word % BITS);
        self.count += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_space_is_one_region() {
        let starts = Starts::new(130);
        assert_eq!(starts.count(), 1);
        assert!(starts.is_start(0));
        assert_eq!((starts.start_of(129), starts.end_of(0)), (0, 130));
        assert!(!starts.is_start(130), "past the end");
    }

    #[test]
    fn splits_and_joins_find_their_regions_across_words() {
        let mut starts = Starts::new(200);
        for page in [1, 63, 64, 65, 190] {
            starts.split(page);
        }
        assert_eq!(starts.count(), 6);
        assert_eq!(starts.start_of(62), 1);
        assert_eq!(starts.start_of(63), 63);
        assert_eq!(starts.start_of(189), 65);
        assert_eq!(starts.end_of(1), 63);
        assert_eq!(starts.end_of(64), 65);
        assert_eq!(starts.end_of(100), 190);
        assert_eq!(starts.end_of(190), 200);
        starts.join(65);
        starts.join(190);
        assert_eq!((starts.count(), starts.start_of(199)), (4, 64));
        assert_eq!(starts.end_of(64), 200);
    }

    #[test]
    fn regions_far_apart_are_found_through_the_summary() {
        let pages = 1 << 20;
        let mut starts = Starts::new(pages);
        for page in [70_000, 900_000, pages - 1] {
            starts.split(page);
        }
        assert_eq!(starts.start_of(899_999), 70_000);
        assert_eq!(starts.start_of(69_999), 0);
        assert_eq!(starts.end_of(0), 70_000);
        assert_eq!(starts.end_of(70_000), 900_000);
        assert_eq!(starts.end_of(900_001), pages - 1);
        assert_eq!(starts.end_of(pages - 1), pages);
        starts.join(900_000);
        assert_eq!(starts.end_of(70_001), pages - 1);
        assert_eq!(starts.start_of(pages - 2), 70_000);
    }
}
