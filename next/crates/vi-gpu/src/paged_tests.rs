//! Paged homes on the real GPU (WARP when there is none): physical pages
//! of console memory of the test's own, mapped in order and out of it,
//! read and written by the GPU through their runs' heaps, and ranges
//! across runs placed in the copy. Skipped without a device.

use std::time::Duration;

use vi_memory::console::{ConsoleMemory, Limits, PageNumber, Placement, SectionRun};
use vi_memory::{PAGE_SIZE, SectionId, SectionOffset, TitleAddress};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATES, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::*;
use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

const PAGE: usize = 64 << 10;

/// Little console memory of the test's own.
const LIMITS: Limits = Limits {
    high_bytes: 64 << 20,
    low_bytes: 64 << 20,
    physical_pages: 8,
    views: 16,
};

fn device() -> Option<HostDevice> {
    HostDevice::new(AdapterChoice::Hardware)
        .or_else(|_| HostDevice::new(AdapterChoice::Warp))
        .ok()
}

/// Console memory with `count` physical pages mapped at one reservation
/// in the order `order` gives: page `k` of the range shows allocated page
/// `order[k]`. The range's address, and the page numbers.
fn mapped(order: &[usize]) -> (ConsoleMemory, TitleAddress, Vec<PageNumber>) {
    let mut memory = ConsoleMemory::new(LIMITS).expect("console memory");
    let mut numbers = vec![PageNumber::new(0); order.len()];
    memory.allocate_pages(&mut numbers).expect("pages");
    let len = order.len() as u64 * PAGE_SIZE;
    let at = memory
        .reserve(None, len, 0, Placement::Anywhere, 0)
        .expect("a reservation");
    let shown: Vec<PageNumber> = order.iter().map(|&k| numbers[k]).collect();
    memory.map_pages(at, &shown).expect("mapped");
    (memory, at, numbers)
}

/// The runs of `at..at + len`, each with its section.
fn runs_with_sections(
    memory: &ConsoleMemory,
    at: TitleAddress,
    len: u64,
) -> Vec<(SectionRun, Arc<Section>)> {
    let mut runs = [SectionRun {
        at,
        len: 0,
        section: SectionId::from_raw(1).expect("non-zero"),
        offset: SectionOffset::new(0),
    }; MAX_RUNS];
    let n = memory.runs(at, len, &mut runs).expect("runs");
    runs[..n]
        .iter()
        .map(|r| (*r, memory.section(r.section).expect("live")))
        .collect()
}

fn home(device: &HostDevice, memory: &ConsoleMemory, at: TitleAddress, len: u64) -> PagedBuffer {
    let runs = runs_with_sections(memory, at, len);
    let address = usize::try_from(at.get()).expect("an address");
    // SAFETY: the test keeps the title memory alive past the home.
    let copy = unsafe { HostBuffer::new(device.device(), address, len) }.expect("a copy");
    PagedBuffer::new(device.device(), at.get(), len, &runs, Arc::new(copy)).expect("a paged home")
}

fn buffer(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a committed buffer on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            state,
            None,
            &raw mut made,
        )
    }
    .expect("a buffer");
    made.expect("made")
}

/// The bytes of mapped buffer `resource`, `len` long, handed to `with`.
fn mapped_bytes(resource: &ID3D12Resource, len: usize, with: impl FnOnce(&mut [u8])) {
    let mut at = core::ptr::null_mut();
    let all = D3D12_RANGE { Begin: 0, End: len };
    // SAFETY: maps a live CPU-visible buffer of at least `len` bytes.
    unsafe { resource.Map(0, Some(&raw const all), Some(&raw mut at)) }.expect("mapped");
    // SAFETY: the mapping holds the buffer's bytes until unmapped below.
    with(unsafe { core::slice::from_raw_parts_mut(at.cast::<u8>(), len) });
    // SAFETY: unmaps the mapping made above.
    unsafe { resource.Unmap(0, None) };
}

/// Runs one recording of `record` on `host` and waits for it.
fn run_on_gpu(host: &HostDevice, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    let pool = CommandPool::new(host, 2).expect("a pool");
    let mut queue = Queue::new(host, &pool).expect("a queue");
    let recording = pool.acquire().expect("a list");
    record(recording.list());
    let ticket = queue.submit([recording]).expect("submitted");
    queue.wait(ticket, Duration::from_secs(10)).expect("done");
}

use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList;

#[test]
fn pages_in_order_are_one_run_and_out_of_order_several_and_ranges_across_runs_use_the_copy() {
    let Some(host) = device() else {
        return;
    };
    let (memory, at, _) = mapped(&[0, 1, 2, 3]);
    let home_in_order = home(&host, &memory, at, 4 * PAGE_SIZE);
    assert_eq!(home_in_order.runs().len(), 1);
    assert!(home_in_order.place(100, 3 * PAGE_SIZE).zero_copy);
    assert!(!home_in_order.copy_is_used(), "nothing read the copy");
    let (memory, at, _) = mapped(&[0, 1, 3, 2]);
    let paged = home(&host, &memory, at, 4 * PAGE_SIZE - 8);
    assert_eq!(paged.runs().len(), 3, "0-1, 3, 2");
    let inside = paged.place(PAGE_SIZE + 16, 64);
    assert!(inside.zero_copy);
    assert_eq!(inside.offset, PAGE_SIZE + 16, "in the first run");
    let third = paged.place(2 * PAGE_SIZE + 4, 4);
    assert_eq!((third.zero_copy, third.offset), (true, 4), "the second run");
    assert!(!paged.copy_is_used());
    let across = paged.place(PAGE_SIZE + 16, PAGE_SIZE);
    assert!(!across.zero_copy, "across two runs");
    assert_eq!(across.offset, PAGE_SIZE + 16, "in the copy");
    assert!(paged.copy_is_used() && paged.used_copy().is_some());
    drop((home_in_order, paged));
}

/// The CPU writes the title's pages; a GPU copy out of each run reads
/// them. A GPU copy into a run writes the title's pages: the CPU reads it
/// through the title's addresses.
#[test]
fn the_gpu_reads_and_writes_the_titles_pages_through_their_runs() {
    let Some(host) = device() else {
        return;
    };
    let (mut memory, at, _) = mapped(&[2, 0, 1]);
    let len = 3 * PAGE_SIZE;
    let ours: Vec<u8> = (0..3 * PAGE)
        .map(|k| u8::try_from(k % 251).expect("below 251"))
        .collect();
    memory.write(at, &ours).expect("written");
    let paged = home(&host, &memory, at, len);
    assert_eq!(paged.runs().len(), 2, "2, then 0-1");
    let back = buffer(
        host.device(),
        D3D12_HEAP_TYPE_READBACK,
        len,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let fill = buffer(
        host.device(),
        D3D12_HEAP_TYPE_UPLOAD,
        PAGE_SIZE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    mapped_bytes(&fill, PAGE, |b| b.fill(0xa5));
    run_on_gpu(&host, |list| {
        for run in paged.runs() {
            let to = run.first() - at.get();
            // SAFETY: copies all of a live run's buffer into the readback
            // buffer at its offset in the range, inside it.
            unsafe { list.CopyBufferRegion(&back, to, run.resource(), 0, run.bytes()) };
        }
        let second = paged.place(2 * PAGE_SIZE, PAGE_SIZE);
        // SAFETY: copies a page of upload memory into a run, inside it.
        unsafe { list.CopyBufferRegion(second.resource, second.offset, &fill, 0, PAGE_SIZE) };
    });
    let mut seen = vec![0; 3 * PAGE];
    mapped_bytes(&back, seen.len(), |b| seen.copy_from_slice(b));
    assert_eq!(seen, ours, "the GPU read the CPU's bytes in place");
    let mut page = vec![0; PAGE];
    memory
        .read(TitleAddress::new(at.get() + 2 * PAGE_SIZE), &mut page)
        .expect("read");
    assert!(
        page.iter().all(|&b| b == 0xa5),
        "the CPU reads the GPU's write"
    );
    drop(paged);
}

#[test]
fn runs_that_do_not_cover_the_buffer_are_refused() {
    let Some(host) = device() else {
        return;
    };
    let (memory, at, _) = mapped(&[0, 1]);
    let runs = runs_with_sections(&memory, at, PAGE_SIZE);
    let address = usize::try_from(at.get()).expect("an address");
    // SAFETY: the test keeps the title memory alive past the copy.
    let copy = Arc::new(
        unsafe { HostBuffer::new(host.device(), address, 2 * PAGE_SIZE) }.expect("a copy"),
    );
    let made = PagedBuffer::new(
        host.device(),
        at.get(),
        2 * PAGE_SIZE,
        &runs,
        Arc::clone(&copy),
    );
    assert!(
        matches!(made, Err(GpuError::OutOfRange { .. })),
        "one page of two"
    );
    let made = PagedBuffer::new(host.device(), at.get(), 2 * PAGE_SIZE, &[], copy);
    assert!(made.is_err(), "no runs");
}

#[test]
fn a_home_shows_the_runs_it_was_made_with_until_made_stale() {
    let Some(host) = device() else {
        return;
    };
    let (mut memory, at, _) = mapped(&[0, 1, 2]);
    let len = 3 * PAGE_SIZE;
    let paged = home(&host, &memory, at, len);
    let now: Vec<SectionRun> = runs_with_sections(&memory, at, len)
        .iter()
        .map(|r| r.0)
        .collect();
    assert!(paged.shows(&now));
    memory
        .map_shown(TitleAddress::new(at.get() + PAGE_SIZE), &[at])
        .expect("remapped");
    let moved: Vec<SectionRun> = runs_with_sections(&memory, at, len)
        .iter()
        .map(|r| r.0)
        .collect();
    assert!(!paged.shows(&moved), "page 1 shows page 0 now");
    assert!(paged.make_stale(), "the first time");
    assert!(!paged.make_stale());
    let placed = paged.place(0, 16);
    assert!(!placed.zero_copy && paged.copy_is_used(), "only the copy");
}
