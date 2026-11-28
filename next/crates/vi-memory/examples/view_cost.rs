//! What a view costs: mapping and unmapping one 64 KiB page as its own
//! view, against one view of many pages, and how many views a process
//! holds at once. Runs on the real platform; prints medians of three runs.
//!
//! `cargo run --release -p vi-memory --example view_cost`
//!
//! Every page view shows a page of one small section, so the probe
//! commits a few MiB however many views it maps: what it measures is the
//! views themselves (the system's view descriptors, the placeholder
//! splits and joins, and the title space's tables).

use std::time::{Duration, Instant};

use windows_sys::Win32::System::ProcessStatus::{GetPerformanceInfo, PERFORMANCE_INFORMATION};

use vi_memory::{Backing, PAGE_SIZE, Section, SectionOffset, TitleAddress, TitleSpace};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Pages of the section every page view shows one of.
const SECTION_PAGES: u64 = 64;
/// Page views mapped in one title space for the per-page timings.
const PAGES: u64 = 16_384;
/// Title spaces filled at once for the view-count probe, unless the first
/// argument says how many.
const SPACES: u64 = 4;
/// Page views per space in the view-count probe.
const SPACE_PAGES: u64 = 60_000;
/// Timed runs; the median is printed.
const RUNS: usize = 3;
/// Single remaps timed with the spaces full.
const REMAPS: u64 = 4_096;

/// The system's paged and nonpaged kernel pools, in KiB.
fn pools() -> (u64, u64) {
    // SAFETY: a plain struct of integers.
    let mut info: PERFORMANCE_INFORMATION = unsafe { core::mem::zeroed() };
    let size = u32::try_from(size_of::<PERFORMANCE_INFORMATION>()).unwrap_or(0);
    // SAFETY: fills `info`, of the size passed.
    unsafe { GetPerformanceInfo(&raw mut info, size) };
    let kib = |pages: usize| (pages * info.PageSize) as u64 >> 10;
    (kib(info.KernelPaged), kib(info.KernelNonpaged))
}

fn page(space: &TitleSpace, index: u64) -> TitleAddress {
    TitleAddress::new(space.base().get() + index * PAGE_SIZE)
}

/// Maps `pages` page views in `space`, page `i` showing section page
/// `i % SECTION_PAGES`.
fn map_pages(space: &mut TitleSpace, section: &Section, pages: u64) -> Res<Duration> {
    let start = Instant::now();
    for i in 0..pages {
        let offset = SectionOffset::new((i % SECTION_PAGES) * PAGE_SIZE);
        space.map(page(space, i), section, offset, PAGE_SIZE)?;
    }
    Ok(start.elapsed())
}

/// Unmaps the first `pages` page views of `space`.
fn unmap_pages(space: &mut TitleSpace, pages: u64) -> Res<Duration> {
    let start = Instant::now();
    for i in 0..pages {
        space.unmap(page(space, i))?;
    }
    Ok(start.elapsed())
}

fn per_page_ns(time: Duration, pages: u64) -> u128 {
    time.as_nanos() / u128::from(pages)
}

fn median(mut values: Vec<u128>) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// Per page: mapping and unmapping page views, and one view of all.
fn page_views(section: &Section, big: &Section) -> Res<()> {
    let (mut maps, mut unmaps, mut big_maps, mut big_unmaps) = (vec![], vec![], vec![], vec![]);
    for _ in 0..RUNS {
        let mut space = TitleSpace::reserve(None, PAGES * PAGE_SIZE)?;
        maps.push(per_page_ns(map_pages(&mut space, section, PAGES)?, PAGES));
        assert_eq!(space.view_count(), usize::try_from(PAGES)?);
        unmaps.push(per_page_ns(unmap_pages(&mut space, PAGES)?, PAGES));
        let start = Instant::now();
        space.map(space.base(), big, SectionOffset::new(0), PAGES * PAGE_SIZE)?;
        big_maps.push(per_page_ns(start.elapsed(), PAGES));
        let start = Instant::now();
        space.unmap(space.base())?;
        big_unmaps.push(per_page_ns(start.elapsed(), PAGES));
    }
    println!(
        "{PAGES} page views: map {} ns/page, unmap {} ns/page",
        median(maps),
        median(unmaps)
    );
    println!(
        "one view of {PAGES} pages: map {} ns/page, unmap {} ns/page",
        median(big_maps),
        median(big_unmaps)
    );
    Ok(())
}

/// Fills `SPACES` spaces with page views, then times single remaps (unmap
/// one page view, map it again) among them.
fn many_views(section: &Section, count: u64) -> Res<()> {
    let mut spaces = Vec::new();
    let pools_before = pools();
    let start = Instant::now();
    for _ in 0..count {
        let mut space = TitleSpace::reserve(None, SPACE_PAGES * PAGE_SIZE)?;
        map_pages(&mut space, section, SPACE_PAGES)?;
        spaces.push(space);
    }
    let filled = start.elapsed();
    let views: usize = spaces.iter().map(TitleSpace::view_count).sum();
    let pools_after = pools();
    let per_view = |before: u64, after: u64| {
        (after.saturating_sub(before) << 10) / u64::try_from(views).unwrap_or(1)
    };
    println!(
        "kernel pools per view: paged {} B, nonpaged {} B (whole system, so noisy)",
        per_view(pools_before.0, pools_after.0),
        per_view(pools_before.1, pools_after.1),
    );
    let mut remaps = vec![];
    for _ in 0..RUNS {
        let start = Instant::now();
        for k in 0..REMAPS {
            let space = &mut spaces[usize::try_from(k % count)?];
            let at = page(space, (k * 7_919) % SPACE_PAGES);
            space.unmap(at)?;
            space.map(at, section, SectionOffset::new(0), PAGE_SIZE)?;
        }
        remaps.push(per_page_ns(start.elapsed(), REMAPS));
    }
    let start = Instant::now();
    drop(spaces);
    let dropped = start.elapsed();
    println!(
        "{views} page views at once: mapped in {:.0} ms, a remap among them {} ns, dropped in {:.0} ms",
        filled.as_secs_f64() * 1e3,
        median(remaps),
        dropped.as_secs_f64() * 1e3,
    );
    Ok(())
}

fn main() -> Res<()> {
    let section = Section::new(SECTION_PAGES * PAGE_SIZE, Backing::Committed)?;
    let big = Section::new(PAGES * PAGE_SIZE, Backing::Committed)?;
    let count = match std::env::args().nth(1) {
        Some(arg) => arg.parse()?,
        None => SPACES,
    };
    page_views(&section, &big)?;
    many_views(&section, count)?;
    Ok(())
}
