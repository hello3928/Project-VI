//! Sections as D3D12 heaps on the real GPU (WARP when there is none; the
//! tests skip when neither makes a device): CPU writes through a view
//! reach the GPU, GPU writes reach the CPU through every aliased view
//! after the fence, and what `OpenExistingHeapFromFileMapping` accepts.
//!
//! Sections stay small: on the driver measured (`SPIKE.md`), the commit of
//! a section opened as a heap is not returned when it is released.

use std::sync::{Arc, Mutex, MutexGuard};

use vi_memory::gpu::{
    AdapterChoice, BufferKind, GpuBuffer, GpuDevice, MAX_HEAP_BYTES, MAX_TIMESTAMPS,
};
use vi_memory::{
    Backing, MemoryError, PAGE_SIZE, Section, SectionOffset, TitleAddress, TitleSpace,
};

/// One GPU test at a time: they share the one GPU.
static GPU: Mutex<()> = Mutex::new(());

/// The device and the lock that keeps other GPU tests out, or `None`
/// (skip) when no adapter makes a D3D12 device.
fn device() -> Option<(GpuDevice, MutexGuard<'static, ()>)> {
    let guard = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match GpuDevice::new(AdapterChoice::Hardware) {
        Ok(device) => Some((device, guard)),
        Err(e) => {
            eprintln!("skipped: no D3D12 device ({e})");
            None
        }
    }
}

fn pattern(len: u64, salt: u8) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from(((i * 131) ^ (i >> 9)) & 0xff).expect("masked to a byte") ^ salt)
        .collect()
}

fn copy(device: &mut GpuDevice, dst: &GpuBuffer, src: &GpuBuffer, len: u64) {
    let mut rec = device.record().expect("recording starts");
    rec.copy(dst, 0, src, 0, len).expect("the copy is in range");
    rec.submit().expect("the GPU finishes");
}

#[test]
fn a_cpu_write_through_a_view_reaches_the_gpu() {
    let Some((mut device, _gpu)) = device() else {
        return;
    };
    let size = 4 * PAGE_SIZE;
    let section = Arc::new(Section::new(size, Backing::Committed).unwrap());
    let mut space = TitleSpace::reserve(None, size).unwrap();
    space
        .map(space.base(), &section, SectionOffset::new(0), size)
        .unwrap();
    let heap = device.open_section(section).unwrap();
    let placed = device
        .place_buffer(&heap, SectionOffset::new(0), size)
        .unwrap();
    let cpu = pattern(size, 0x11);
    space.write(space.base(), &cpu).unwrap();
    let vram = device.create_buffer(BufferKind::Default, size).unwrap();
    let readback = device.create_buffer(BufferKind::Readback, size).unwrap();
    copy(&mut device, &vram, &placed, size);
    copy(&mut device, &readback, &vram, size);
    let mut seen = vec![0u8; cpu.len()];
    readback.read(0, &mut seen).unwrap();
    assert!(seen == cpu, "the GPU read what the CPU wrote");
}

#[test]
fn a_gpu_write_reaches_the_cpu_through_both_aliased_views() {
    let Some((mut device, _gpu)) = device() else {
        return;
    };
    let size = 2 * PAGE_SIZE;
    let section = Arc::new(Section::new(size, Backing::Committed).unwrap());
    let mut space = TitleSpace::reserve(None, 4 * size).unwrap();
    let (a, b) = (
        space.base(),
        TitleAddress::new(space.base().get() + 3 * size),
    );
    space.map(a, &section, SectionOffset::new(0), size).unwrap();
    space.map(b, &section, SectionOffset::new(0), size).unwrap();
    let heap = device.open_section(section).unwrap();
    let placed = device
        .place_buffer(&heap, SectionOffset::new(0), size)
        .unwrap();
    let upload = device.create_buffer(BufferKind::Upload, size).unwrap();
    let gpu = pattern(size, 0x5a);
    upload.write(0, &gpu).unwrap();
    copy(&mut device, &placed, &upload, size);
    let mut seen = vec![0u8; gpu.len()];
    space.read(a, &mut seen).unwrap();
    assert!(seen == gpu, "view A shows the GPU's write after the fence");
    space.read(b, &mut seen).unwrap();
    assert!(seen == gpu, "aliased view B shows it too");
}

#[test]
fn a_buffer_placed_at_a_page_offset_shows_that_page() {
    let Some((mut device, _gpu)) = device() else {
        return;
    };
    let size = 3 * PAGE_SIZE;
    let section = Arc::new(Section::new(size, Backing::Committed).unwrap());
    let mut space = TitleSpace::reserve(None, size).unwrap();
    space
        .map(space.base(), &section, SectionOffset::new(0), size)
        .unwrap();
    let page_two = pattern(PAGE_SIZE, 0x2f);
    space
        .write(
            TitleAddress::new(space.base().get() + 2 * PAGE_SIZE),
            &page_two,
        )
        .unwrap();
    let heap = device.open_section(section).unwrap();
    let placed = device
        .place_buffer(&heap, SectionOffset::new(2 * PAGE_SIZE), PAGE_SIZE)
        .unwrap();
    let readback = device
        .create_buffer(BufferKind::Readback, PAGE_SIZE)
        .unwrap();
    copy(&mut device, &readback, &placed, PAGE_SIZE);
    let mut seen = vec![0u8; page_two.len()];
    readback.read(0, &mut seen).unwrap();
    assert_eq!(seen, page_two);
}

#[test]
fn committed_sections_of_page_multiples_open_as_heaps() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    for size in [PAGE_SIZE, 3 * PAGE_SIZE, 32 * PAGE_SIZE + PAGE_SIZE] {
        let section = Arc::new(Section::new(size, Backing::Committed).unwrap());
        let heap = device.open_section(section).unwrap();
        assert_eq!(heap.info().size, size);
        device
            .place_buffer(&heap, SectionOffset::new(0), size)
            .unwrap();
    }
}

#[test]
fn a_section_whose_pages_views_commit_is_refused_as_a_heap() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    let section = Arc::new(Section::new(PAGE_SIZE, Backing::Reserved).unwrap());
    let refused = device.open_section(section);
    assert!(
        matches!(
            refused,
            Err(MemoryError::Gpu {
                call: "OpenExistingHeapFromFileMapping",
                hresult: 0x8007_0057
            })
        ),
        "{refused:?}"
    );
}

#[test]
fn copies_and_timestamps_outside_their_ranges_are_refused() {
    let Some((mut device, _gpu)) = device() else {
        return;
    };
    let small = device
        .create_buffer(BufferKind::Default, PAGE_SIZE)
        .unwrap();
    let upload = device.create_buffer(BufferKind::Upload, PAGE_SIZE).unwrap();
    {
        let mut rec = device.record().unwrap();
        let past = rec.copy(&small, 1, &upload, 0, PAGE_SIZE);
        assert!(
            matches!(past, Err(MemoryError::OutOfRange { .. })),
            "{past:?}"
        );
        let full = rec.timestamp(MAX_TIMESTAMPS);
        assert!(
            matches!(full, Err(MemoryError::TimestampsFull { .. })),
            "{full:?}"
        );
        // Dropped unsubmitted: the list is closed and discarded.
    }
    let mut rec = device.record().unwrap();
    rec.copy(&small, 0, &upload, 0, PAGE_SIZE).unwrap();
    rec.submit().unwrap();
    let mut out = [0u8; 4];
    assert!(matches!(
        upload.read(0, &mut out),
        Err(MemoryError::WrongBufferKind { .. })
    ));
    assert!(matches!(
        device.create_buffer(BufferKind::Section, PAGE_SIZE),
        Err(MemoryError::WrongBufferKind { .. })
    ));
}

#[test]
fn a_section_past_the_heap_ceiling_is_refused_before_d3d12_sees_it() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    // Reserved, so the 4 GiB costs no commit.
    let size = MAX_HEAP_BYTES + PAGE_SIZE;
    let section = Arc::new(Section::new(size, Backing::Reserved).unwrap());
    let refused = device.open_section(section);
    assert!(
        matches!(refused, Err(MemoryError::BadSize { .. })),
        "{refused:?}"
    );
}
