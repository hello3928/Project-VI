//! `CopyPageMappingsBatchX`: a queue maps pages of a page pool into the
//! title's tiled memory.
//!
//! **The console's contract.** `CopyPageMappingsBatchX(count, batches,
//! pool, pool pages, flags)` at queue slot 0xf8. Each batch is a
//! destination address and `count` ranges of 12 bytes `(kind, start,
//! count)`, laid one after another from the destination: kind 0 maps
//! `count` pool pages from page `start` on, kind 1 maps pool page `start`
//! `count` times, kind 2 unmaps `count` pages, kind 3 leaves them as they
//! are. Pages are 64 KiB. Grand Theft Auto VI streams textures into pages
//! of its one pool (`crate::xbox::page_pool`) and maps them into its
//! tiled heap this way (as the old runtime found the layout,
//! `crates/pvi-gpu/src/queue.rs`). `pool` names the pool: a handle
//! `RegisterPagePoolX` gave, or (as the old runtime took it) the pool's
//! first address.
//!
//! **What we do.** Title memory is the one copy (`docs/architecture.md`,
//! "The central decision"): a mapping is made in title memory itself, the
//! destination's pages becoming views of the sections the pool's pages
//! are views of (`vi_memory::console::ConsoleMemory::map_shown`, through
//! `vi-hle`), so the CPU and every host view of that memory see the pool
//! pages there. The host textures over the destination are marked
//! changed, and are uploaded from it at their next use
//! (`crate::xbox::textures`), as after a file read. Mappings are made at
//! once, on the title's thread, in chunks of
//! `vi_memory::console::MAX_SHOWN_PAGES`; what was mapped, how long it
//! took and what was refused are logged once a second.
//!
//! **Not done yet.** A mapping is made when the title calls, not in queue
//! order: work the queue still holds sees the new mapping (the host
//! textures it reads were uploaded before, so it reads their old
//! contents). Host reserved resources (`UpdateTileMappings`) are not
//! used: a texture over tiled memory is a texture of its own, uploaded
//! from its memory.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use vi_core::RateLimited;

use crate::xbox::layout::KIB_64;
use crate::xbox::object::{E_INVALIDARG, E_UNEXPECTED, Hresult, S_OK, This, guard};
use crate::xbox::page_pool::PagePools;

/// The most batches one call reads.
pub(crate) const MAX_BATCHES: usize = 1_024;

/// The most ranges one batch reads.
pub(crate) const MAX_RANGES: usize = 4_096;

/// The most pages one range maps.
pub(crate) const MAX_RANGE_PAGES: u32 = 1 << 20;

/// Pages mapped at once.
const CHUNK: usize = vi_memory::console::MAX_SHOWN_PAGES;

/// One range of a batch, as the title passes it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PageRange {
    pub(crate) kind: u32,
    pub(crate) start: u32,
    pub(crate) count: u32,
}

/// One batch, as the title passes it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

const _: () = assert!(size_of::<PageRange>() == 12);
const _: () = assert!(size_of::<PageBatch>() == 24);

/// Where mappings are made: title memory, or a test's record.
pub(crate) trait TiledMemory {
    /// Maps at `at`, page after page, what the pages at `sources` show.
    ///
    /// # Errors
    /// Why the memory refused; nothing is mapped then.
    fn map_shown(&mut self, at: u64, sources: &[u64]) -> Result<(), vi_memory::MemoryError>;

    /// Unmaps `[at, at + len)`.
    ///
    /// # Errors
    /// Why the memory refused.
    fn unmap(&mut self, at: u64, len: u64) -> Result<(), vi_memory::MemoryError>;
}

/// The title's memory, through `vi-hle`.
struct TitleMemory;

impl TiledMemory for TitleMemory {
    fn map_shown(&mut self, at: u64, sources: &[u64]) -> Result<(), vi_memory::MemoryError> {
        vi_hle::runtime().memory().map_shown(at, sources)
    }

    fn unmap(&mut self, at: u64, len: u64) -> Result<(), vi_memory::MemoryError> {
        vi_hle::runtime().memory().unmap(at, len)
    }
}

/// How pool page `index` is found: by a registered handle, or from the
/// pool's first address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pool {
    first: u64,
    pages: u32,
}

impl Pool {
    /// The pool `pool` names with `pages` pages: the registered pool of
    /// that handle, else the pool at that address; `None` for neither.
    pub(crate) fn of(pools: &PagePools, pool: u64, pages: u32) -> Option<Self> {
        if let Some((first, registered)) = pools.pool(pool) {
            return Some(Self {
                first,
                pages: registered,
            });
        }
        (pool != 0 && pool.is_multiple_of(KIB_64)).then_some(Self { first: pool, pages })
    }

    /// The address of pool page `index`, if the pool has it.
    fn page(self, index: u64) -> Option<u64> {
        (index < u64::from(self.pages)).then(|| self.first + index * KIB_64)
    }
}

/// What one call did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Done {
    /// Pages mapped.
    pub(crate) mapped: u64,
    /// Pages unmapped.
    pub(crate) unmapped: u64,
    /// Ranges refused (a bad kind, pages outside the pool, or memory that
    /// refused).
    pub(crate) refused: u64,
}

/// Maps `count` pages at `at`, page `k` showing pool page `source(k)`, in
/// chunks of [`CHUNK`]; the pages mapped, or why the rest were not.
fn map_pages(
    memory: &mut dyn TiledMemory,
    at: u64,
    count: u32,
    source: &dyn Fn(u64) -> Option<u64>,
) -> (u64, Result<(), vi_memory::MemoryError>) {
    let mut sources = [0_u64; CHUNK];
    let mut mapped = 0_u64;
    while mapped < u64::from(count) {
        let mut n = 0;
        while n < CHUNK && mapped + (n as u64) < u64::from(count) {
            let Some(from) = source(mapped + n as u64) else {
                let at = vi_memory::TitleAddress::new(at + (mapped + n as u64) * KIB_64);
                return (mapped, Err(vi_memory::MemoryError::NotMapped { at }));
            };
            sources[n] = from;
            n += 1;
        }
        if let Err(error) = memory.map_shown(at + mapped * KIB_64, &sources[..n]) {
            return (mapped, Err(error));
        }
        mapped += n as u64;
    }
    (mapped, Ok(()))
}

/// Makes `range`'s mapping at `at` from `pool` in `memory`.
fn map_range(memory: &mut dyn TiledMemory, pool: Pool, at: u64, range: PageRange, done: &mut Done) {
    let count = range.count.min(MAX_RANGE_PAGES);
    let first = u64::from(range.start);
    let result = match range.kind {
        0 | 1 => {
            let each = range.kind == 0;
            let source = |k: u64| pool.page(if each { first + k } else { first });
            let (mapped, result) = map_pages(memory, at, count, &source);
            done.mapped += mapped;
            result
        }
        2 => memory.unmap(at, u64::from(count) * KIB_64).map(|()| {
            done.unmapped += u64::from(count);
        }),
        3 => Ok(()),
        _ => Err(vi_memory::MemoryError::NotMapped {
            at: vi_memory::TitleAddress::new(at),
        }),
    };
    if let Err(error) = result {
        done.refused += 1;
        tracing::debug!(%error, at, ?range, "a page mapping was refused");
    }
}

/// Makes the mappings of `ranges` from `destination` on, from `pool`, in
/// `memory`; the bytes from `destination` they cover.
pub(crate) fn map_batch(
    memory: &mut dyn TiledMemory,
    pool: Pool,
    destination: u64,
    ranges: &[PageRange],
    done: &mut Done,
) -> u64 {
    let mut at = destination;
    for &range in ranges.iter().take(MAX_RANGES) {
        map_range(memory, pool, at, range, done);
        at = at.saturating_add(u64::from(range.count.min(MAX_RANGE_PAGES)) * KIB_64);
    }
    at - destination
}

/// Calls, pages and time so far, for the line once a second.
static CALLS: AtomicU64 = AtomicU64::new(0);
static PAGES: AtomicU64 = AtomicU64::new(0);
static MICROS: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static LINE: RateLimited = RateLimited::new("page mappings made");
/// A batch, at most once a minute.
static FIRST: RateLimited = RateLimited::with_interval_ms("a batch of page mappings", 60_000);

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)` on
/// queue `this`.
pub(crate) extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        if this.is_null() || (batches.is_null() && count > 0) {
            return E_INVALIDARG;
        }
        // SAFETY: the title calls the method on one of its live queues.
        let gpu = unsafe { crate::xbox::queue::body(this) }.device().gpu();
        let Some(pool) = Pool::of(&gpu.page_pools(), pool, pool_pages) else {
            tracing::debug!(pool, "page mappings from no pool");
            return E_INVALIDARG;
        };
        let started = Instant::now();
        let n = usize::try_from(count).unwrap_or(0).min(MAX_BATCHES);
        let batches: &[PageBatch] = if n == 0 {
            &[]
        } else {
            // SAFETY: the title passes `count` batches; at most
            // `MAX_BATCHES` are read.
            unsafe { core::slice::from_raw_parts(batches, n) }
        };
        let mut done = Done::default();
        for batch in batches {
            let r = usize::try_from(batch.count).unwrap_or(0).min(MAX_RANGES);
            if batch.ranges.is_null() || r == 0 {
                continue;
            }
            // SAFETY: each batch holds `count` ranges; at most
            // `MAX_RANGES` are read.
            let ranges = unsafe { core::slice::from_raw_parts(batch.ranges, r) };
            let len = map_batch(&mut TitleMemory, pool, batch.destination, ranges, &mut done);
            gpu.note_title_write(batch.destination, len);
            if FIRST.tick().is_some() {
                tracing::info!(
                    destination = format_args!("{:#x}", batch.destination),
                    ranges = r,
                    bytes = len,
                    pool = format_args!("{:#x}", pool.first),
                    pool_pages = pool.pages,
                    "{}",
                    FIRST.message()
                );
            }
        }
        note(&done, started);
        S_OK
    })
}

/// Counts what one call did and logs the line once a second.
fn note(done: &Done, started: Instant) {
    let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    CALLS.fetch_add(1, Ordering::Relaxed);
    PAGES.fetch_add(done.mapped + done.unmapped, Ordering::Relaxed);
    MICROS.fetch_add(micros, Ordering::Relaxed);
    REFUSED.fetch_add(done.refused, Ordering::Relaxed);
    if LINE.tick().is_some() {
        tracing::info!(
            calls = CALLS.swap(0, Ordering::Relaxed),
            pages = PAGES.swap(0, Ordering::Relaxed),
            refused = REFUSED.swap(0, Ordering::Relaxed),
            ms = MICROS.swap(0, Ordering::Relaxed) / 1_000,
            "{}",
            LINE.message()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records what was asked.
    #[derive(Default)]
    struct Record {
        shown: Vec<(u64, Vec<u64>)>,
        unmapped: Vec<(u64, u64)>,
    }

    impl TiledMemory for Record {
        fn map_shown(&mut self, at: u64, sources: &[u64]) -> Result<(), vi_memory::MemoryError> {
            self.shown.push((at, sources.to_vec()));
            Ok(())
        }

        fn unmap(&mut self, at: u64, len: u64) -> Result<(), vi_memory::MemoryError> {
            self.unmapped.push((at, len));
            Ok(())
        }
    }

    const POOL: u64 = 0x10_0000_0000;
    const TILED: u64 = 0x20_0000_0000;

    fn pool() -> Pool {
        Pool {
            first: POOL,
            pages: 300,
        }
    }

    #[test]
    fn ranges_map_pool_pages_one_after_another_from_the_destination() {
        let mut memory = Record::default();
        let mut done = Done::default();
        let ranges = [
            PageRange {
                kind: 0,
                start: 4,
                count: 2,
            },
            PageRange {
                kind: 3,
                start: 0,
                count: 1,
            },
            PageRange {
                kind: 1,
                start: 7,
                count: 3,
            },
            PageRange {
                kind: 2,
                start: 0,
                count: 2,
            },
        ];
        let len = map_batch(&mut memory, pool(), TILED, &ranges, &mut done);
        assert_eq!(len, 8 * KIB_64, "every range's pages");
        let page = |k: u64| POOL + k * KIB_64;
        assert_eq!(
            memory.shown,
            [
                (TILED, vec![page(4), page(5)]),
                (TILED + 3 * KIB_64, vec![page(7); 3]),
            ]
        );
        assert_eq!(memory.unmapped, [(TILED + 6 * KIB_64, 2 * KIB_64)]);
        assert_eq!(
            done,
            Done {
                mapped: 5,
                unmapped: 2,
                refused: 0
            }
        );
    }

    #[test]
    fn long_ranges_are_mapped_in_chunks_and_pages_outside_the_pool_are_refused() {
        let mut memory = Record::default();
        let mut done = Done::default();
        let ranges = [
            PageRange {
                kind: 0,
                start: 0,
                count: 150,
            },
            PageRange {
                kind: 0,
                start: 299,
                count: 2,
            },
            PageRange {
                kind: 9,
                start: 0,
                count: 1,
            },
        ];
        map_batch(&mut memory, pool(), TILED, &ranges, &mut done);
        let sizes: Vec<usize> = memory.shown.iter().map(|(_, s)| s.len()).collect();
        assert_eq!(sizes, [CHUNK, CHUNK, 150 - 2 * CHUNK]);
        assert_eq!(memory.shown[1].0, TILED + CHUNK as u64 * KIB_64);
        assert_eq!(
            done,
            Done {
                mapped: 150,
                unmapped: 0,
                refused: 2
            }
        );
    }

    #[test]
    fn a_pool_is_named_by_its_handle_or_its_first_address() {
        let mut pools = PagePools::default();
        let handle = pools.register(POOL, 16).unwrap();
        let by_handle = Pool::of(&pools, handle, 99).unwrap();
        assert_eq!(
            (by_handle.first, by_handle.pages),
            (POOL, 16),
            "the registered size"
        );
        let by_address = Pool::of(&pools, TILED, 4).unwrap();
        assert_eq!(by_address.page(3), Some(TILED + 3 * KIB_64));
        assert_eq!(by_address.page(4), None);
        assert!(Pool::of(&pools, 0x1000, 4).is_none(), "neither");
    }
}
