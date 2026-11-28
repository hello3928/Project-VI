//! Title spaces on the real platform: views at chosen addresses, aliasing,
//! placeholder splitting and coalescing, the page table, many views in
//! one space, and that dropping a space returns its whole range.

use vi_memory::{
    Backing, MemoryError, PAGE_SIZE, Section, SectionOffset, TitleAddress, TitleSpace,
};
use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};

/// The system's state of the page at `at`.
fn state_at(at: TitleAddress) -> u32 {
    // SAFETY: a plain struct of integers and pointers; all zeros is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
    let addr = usize::try_from(at.get()).expect("x64 address") as *const core::ffi::c_void;
    // SAFETY: queries an address; `info` is large enough.
    let n = unsafe { VirtualQuery(addr, &raw mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    assert_ne!(n, 0);
    info.State
}

fn at(space: &TitleSpace, page: u64) -> TitleAddress {
    TitleAddress::new(space.base().get() + page * PAGE_SIZE)
}

#[test]
fn a_section_mapped_twice_shows_one_write_at_both_addresses() {
    let section = Section::new(2 * PAGE_SIZE, Backing::Committed).unwrap();
    let mut space = TitleSpace::reserve(None, 16 * PAGE_SIZE).unwrap();
    let (a, b) = (at(&space, 1), at(&space, 9));
    space
        .map(a, &section, SectionOffset::new(0), 2 * PAGE_SIZE)
        .unwrap();
    space
        .map(b, &section, SectionOffset::new(0), 2 * PAGE_SIZE)
        .unwrap();
    space
        .write(TitleAddress::new(a.get() + PAGE_SIZE + 5), b"alias")
        .unwrap();
    let mut seen = [0u8; 5];
    space
        .read(TitleAddress::new(b.get() + PAGE_SIZE + 5), &mut seen)
        .unwrap();
    assert_eq!(&seen, b"alias");
    assert_eq!(space.lookup(a), space.lookup(b));
}

#[test]
fn reserving_at_a_chosen_address_gives_that_address() {
    // High addresses, which reservations without one never take, so tests
    // running at the same time cannot take them in between.
    let chosen = TitleAddress::new(0x0000_0400_0000_0000);
    let first = TitleSpace::reserve(Some(chosen), 8 * PAGE_SIZE).unwrap();
    assert_eq!(first.base(), chosen);
    drop(first);
    let again = TitleSpace::reserve(Some(chosen), 8 * PAGE_SIZE).unwrap();
    assert_eq!(again.base(), chosen);
}

#[test]
fn reserving_over_a_used_range_is_refused() {
    let space = TitleSpace::reserve(None, 4 * PAGE_SIZE).unwrap();
    let again = TitleSpace::reserve(Some(space.base()), 4 * PAGE_SIZE);
    assert!(matches!(again, Err(MemoryError::Os { .. })), "{again:?}");
}

#[test]
fn mapping_in_the_middle_splits_the_placeholder_and_unmapping_joins_it() {
    let section = Section::new(PAGE_SIZE, Backing::Committed).unwrap();
    let mut space = TitleSpace::reserve(None, 8 * PAGE_SIZE).unwrap();
    space
        .map(at(&space, 3), &section, SectionOffset::new(0), PAGE_SIZE)
        .unwrap();
    assert_eq!((space.region_count(), space.view_count()), (3, 1));
    space
        .map(at(&space, 0), &section, SectionOffset::new(0), PAGE_SIZE)
        .unwrap();
    space
        .map(at(&space, 7), &section, SectionOffset::new(0), PAGE_SIZE)
        .unwrap();
    assert_eq!((space.region_count(), space.view_count()), (5, 3));
    space.unmap(at(&space, 3)).unwrap();
    assert_eq!((space.region_count(), space.view_count()), (3, 2));
    space.unmap(at(&space, 0)).unwrap();
    space.unmap(at(&space, 7)).unwrap();
    assert_eq!((space.region_count(), space.view_count()), (1, 0));
    // The joined placeholder takes a view of its whole length again.
    let whole = Section::new(8 * PAGE_SIZE, Backing::Committed).unwrap();
    space
        .map(space.base(), &whole, SectionOffset::new(0), 8 * PAGE_SIZE)
        .unwrap();
    assert_eq!(space.region_count(), 1);
}

#[test]
fn mapping_over_a_view_or_outside_the_space_is_refused() {
    let section = Section::new(4 * PAGE_SIZE, Backing::Committed).unwrap();
    let mut space = TitleSpace::reserve(None, 8 * PAGE_SIZE).unwrap();
    space
        .map(
            at(&space, 2),
            &section,
            SectionOffset::new(0),
            2 * PAGE_SIZE,
        )
        .unwrap();
    let over = space.map(at(&space, 3), &section, SectionOffset::new(0), PAGE_SIZE);
    assert!(
        matches!(over, Err(MemoryError::NotPlaceholder { .. })),
        "{over:?}"
    );
    let across = space.map(
        at(&space, 1),
        &section,
        SectionOffset::new(0),
        2 * PAGE_SIZE,
    );
    assert!(
        matches!(across, Err(MemoryError::NotPlaceholder { .. })),
        "{across:?}"
    );
    let outside = space.map(at(&space, 8), &section, SectionOffset::new(0), PAGE_SIZE);
    assert!(
        matches!(outside, Err(MemoryError::OutOfRange { .. })),
        "{outside:?}"
    );
    let past = space.map(
        at(&space, 5),
        &section,
        SectionOffset::new(PAGE_SIZE * 2),
        3 * PAGE_SIZE,
    );
    assert!(
        matches!(past, Err(MemoryError::OutOfRange { .. })),
        "{past:?}"
    );
    assert_eq!((space.region_count(), space.view_count()), (3, 1));
}

#[test]
fn unaligned_arguments_are_refused() {
    let section = Section::new(2 * PAGE_SIZE, Backing::Committed).unwrap();
    let mut space = TitleSpace::reserve(None, 4 * PAGE_SIZE).unwrap();
    let base = space.base().get();
    let cases = [
        space.map(
            TitleAddress::new(base + 4096),
            &section,
            SectionOffset::new(0),
            PAGE_SIZE,
        ),
        space.map(space.base(), &section, SectionOffset::new(4096), PAGE_SIZE),
        space.map(space.base(), &section, SectionOffset::new(0), 4096),
    ];
    for case in cases {
        assert!(
            matches!(case, Err(MemoryError::Unaligned { .. })),
            "{case:?}"
        );
    }
    assert!(matches!(
        TitleSpace::reserve(Some(TitleAddress::new(base + 4096)), PAGE_SIZE),
        Err(MemoryError::Unaligned { .. })
    ));
}

#[test]
fn a_reserved_section_is_committed_where_it_is_mapped() {
    let section = Section::new(4 * PAGE_SIZE, Backing::Reserved).unwrap();
    let mut space = TitleSpace::reserve(None, 4 * PAGE_SIZE).unwrap();
    let view = at(&space, 1);
    space
        .map(view, &section, SectionOffset::new(PAGE_SIZE), 2 * PAGE_SIZE)
        .unwrap();
    space
        .fill(view, usize::try_from(2 * PAGE_SIZE).unwrap(), 0xa5)
        .unwrap();
    let mut seen = [0u8; 16];
    space
        .read(TitleAddress::new(view.get() + PAGE_SIZE + 100), &mut seen)
        .unwrap();
    assert_eq!(seen, [0xa5; 16]);
}

#[test]
fn the_page_table_follows_maps_and_unmaps() {
    let section = Section::new(4 * PAGE_SIZE, Backing::Committed).unwrap();
    let mut space = TitleSpace::reserve(None, 8 * PAGE_SIZE).unwrap();
    space
        .map(
            at(&space, 4),
            &section,
            SectionOffset::new(PAGE_SIZE),
            3 * PAGE_SIZE,
        )
        .unwrap();
    assert_eq!(space.pages().mapped_pages(), 3);
    let inside = TitleAddress::new(at(&space, 6).get() + 0x40);
    assert_eq!(
        space.lookup(inside),
        Some((section.id(), SectionOffset::new(3 * PAGE_SIZE + 0x40)))
    );
    assert_eq!(space.lookup(at(&space, 3)), None);
    space.unmap(at(&space, 4)).unwrap();
    assert_eq!(space.pages().mapped_pages(), 0);
    assert_eq!(space.lookup(inside), None);
}

#[test]
fn reads_and_writes_outside_views_are_refused() {
    let section = Section::new(PAGE_SIZE, Backing::Committed).unwrap();
    let mut space = TitleSpace::reserve(None, 4 * PAGE_SIZE).unwrap();
    space
        .map(at(&space, 1), &section, SectionOffset::new(0), PAGE_SIZE)
        .unwrap();
    let mut buf = [0u8; 8];
    let tail = TitleAddress::new(at(&space, 2).get() - 4);
    let result = space.read(tail, &mut buf);
    assert_eq!(result, Err(MemoryError::NotMapped { at: at(&space, 2) }));
    assert!(space.write(at(&space, 0), &buf).is_err());
    assert!(matches!(
        space.unmap(at(&space, 0)),
        Err(MemoryError::NoView { .. })
    ));
}

#[test]
fn dropping_the_space_releases_every_view_and_placeholder() {
    let section = Section::new(2 * PAGE_SIZE, Backing::Committed).unwrap();
    let base = TitleAddress::new(0x0000_0410_0000_0000);
    let mut space = TitleSpace::reserve(Some(base), 16 * PAGE_SIZE).unwrap();
    for page in [1, 5, 9] {
        space
            .map(
                at(&space, page),
                &section,
                SectionOffset::new(0),
                2 * PAGE_SIZE,
            )
            .unwrap();
    }
    drop(space);
    for page in 0..16 {
        let state = state_at(TitleAddress::new(base.get() + page * PAGE_SIZE));
        assert_eq!(state, MEM_FREE, "page {page}");
    }
    // The range is whole again: one reservation takes all of it.
    let again = TitleSpace::reserve(Some(base), 16 * PAGE_SIZE).unwrap();
    assert_eq!(again.base(), base);
}

#[test]
fn a_space_holds_a_view_on_every_other_page_and_joins_them_all_again() {
    let section = Section::new(PAGE_SIZE, Backing::Committed).unwrap();
    let pages = 4_096;
    let mut space = TitleSpace::reserve(None, pages * PAGE_SIZE).unwrap();
    for k in 0..pages / 2 {
        space
            .map(
                at(&space, 2 * k + 1),
                &section,
                SectionOffset::new(0),
                PAGE_SIZE,
            )
            .unwrap();
    }
    let views = usize::try_from(pages / 2).unwrap();
    assert_eq!(
        (space.region_count(), space.view_count()),
        (2 * views, views)
    );
    assert_eq!(space.pages().mapped_pages(), views);
    let last = space.first_view_in(at(&space, pages - 2), 2 * PAGE_SIZE);
    assert_eq!(last.map(|v| v.at), Some(at(&space, pages - 1)));
    for k in 0..pages / 2 {
        space.unmap(at(&space, 2 * k + 1)).unwrap();
    }
    assert_eq!((space.region_count(), space.view_count()), (1, 0));
}

/// A small deterministic generator for the shuffled test below.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 33) % n
    }
}

/// What the test expects each page of the space to show: the first page
/// of its view and the section page shown, or nothing.
type Model = Vec<Option<(u64, u64)>>;

/// The regions and the views the model has: each view is a region, and so
/// is each run of empty pages.
fn model_regions(model: &Model) -> (usize, usize) {
    let (mut regions, mut views) = (0, 0);
    let mut previous_empty = false;
    for (p, page) in (0_u64..).zip(model) {
        match page {
            Some((first, _)) if *first == p => {
                regions += 1;
                views += 1;
                previous_empty = false;
            }
            Some(_) => previous_empty = false,
            None if !previous_empty => {
                regions += 1;
                previous_empty = true;
            }
            None => {}
        }
    }
    (regions, views)
}

/// The page holding the first view of the model, if any.
fn model_first_view(model: &Model) -> Option<u64> {
    (0_u64..)
        .zip(model)
        .find_map(|(p, page)| page.filter(|(first, _)| *first == p).map(|_| p))
}

/// Maps or unmaps one random view of `space`, as `model` says it should
/// change, and refuses a mapping over a view.
fn shuffle_once(space: &mut TitleSpace, section: &Section, model: &mut Model, random: &mut Lcg) {
    let pages = u64::try_from(model.len()).expect("a small model");
    let first = random.below(pages);
    let len = (1 + random.below(4)).min(pages - first);
    let index = |p: u64| usize::try_from(p).expect("a small page");
    let range = index(first)..index(first + len);
    let shown = model[range.start];
    if let Some((view, _)) = shown.filter(|_| random.below(2) == 0) {
        space.unmap(at(space, view)).expect("a view the model has");
        for page in model.iter_mut() {
            if page.is_some_and(|(v, _)| v == view) {
                *page = None;
            }
        }
    } else if model[range.clone()].iter().all(Option::is_none) {
        let offset = random.below(8 - len + 1);
        let from = SectionOffset::new(offset * PAGE_SIZE);
        space
            .map(at(space, first), section, from, len * PAGE_SIZE)
            .expect("empty pages the model has");
        for (k, page) in (0..).zip(&mut model[range]) {
            *page = Some((first, offset + k));
        }
    } else {
        let over = space.map(
            at(space, first),
            section,
            SectionOffset::new(0),
            len * PAGE_SIZE,
        );
        assert!(
            matches!(over, Err(MemoryError::NotPlaceholder { .. })),
            "{over:?}"
        );
    }
}

#[test]
fn views_mapped_and_unmapped_in_any_order_keep_regions_and_pages_consistent() {
    const PAGES: u64 = 48;
    let section = Section::new(8 * PAGE_SIZE, Backing::Committed).unwrap();
    let mut space = TitleSpace::reserve(None, PAGES * PAGE_SIZE).unwrap();
    let mut model: Model = vec![None; usize::try_from(PAGES).unwrap()];
    let mut random = Lcg(7);
    for _ in 0..600 {
        shuffle_once(&mut space, &section, &mut model, &mut random);
        assert_eq!(
            (space.region_count(), space.view_count()),
            model_regions(&model)
        );
        for (p, page) in (0..).zip(&model) {
            let expected = page.map(|(_, s)| (section.id(), SectionOffset::new(s * PAGE_SIZE)));
            assert_eq!(space.lookup(at(&space, p)), expected, "page {p}");
        }
        let first = space.first_view_in(space.base(), PAGES * PAGE_SIZE);
        assert_eq!(
            first.map(|v| v.at),
            model_first_view(&model).map(|p| at(&space, p))
        );
    }
}
