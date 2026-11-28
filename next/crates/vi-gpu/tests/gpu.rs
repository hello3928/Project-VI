//! The host device, descriptors on use, submission and breadcrumbs on the
//! real GPU (WARP when there is none; the tests skip when neither makes a
//! device). Every wait is bounded and every allocation is small.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use vi_gpu::descriptor::{
    Access, BufferView, CacheKind, ConsoleView, DescriptorCache, Format, ResourceId, Sampler,
    Swizzle, ViewMaker, ViewRef, Wrap, encode_sampler, encode_view,
};
use vi_gpu::{AdapterChoice, CommandKind, CommandPool, GpuError, HostDevice, Queue, ShaderHashes};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Fence, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

/// One GPU test at a time: they share the one GPU.
static GPU: Mutex<()> = Mutex::new(());

/// The longest any test waits for the GPU.
const WAIT: Duration = Duration::from_secs(10);

/// The device and the lock that keeps other GPU tests out, or `None`
/// (skip) when no adapter makes a D3D12 device. `VI_GPU_TEST_WARP` set
/// runs the tests on WARP.
fn device() -> Option<(HostDevice, MutexGuard<'static, ()>)> {
    let guard = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    let choice = if std::env::var_os("VI_GPU_TEST_WARP").is_some() {
        AdapterChoice::Warp
    } else {
        AdapterChoice::Hardware
    };
    match HostDevice::new(choice) {
        Ok(device) => {
            eprintln!("on {} (warp: {})", device.adapter_name(), device.is_warp());
            Some((device, guard))
        }
        Err(e) => {
            eprintln!("skipped: no D3D12 device ({e})");
            None
        }
    }
}

/// A committed buffer of `bytes` on a heap of `kind`.
fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, bytes: u64) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: kind,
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
        ..Default::default()
    };
    let state = if kind == D3D12_HEAP_TYPE_UPLOAD {
        D3D12_RESOURCE_STATE_GENERIC_READ
    } else {
        D3D12_RESOURCE_STATE_COMMON
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: a plain committed buffer; every pointer outlives the call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            state,
            None,
            &raw mut resource,
        )
    }
    .expect("a small committed buffer");
    resource.expect("the call made a buffer")
}

/// Writes a null 2D texture view for every console view, and names the
/// resource whose index is the view's base address over 0x1000.
struct NullViews {
    made: u32,
}

impl ViewMaker for NullViews {
    fn make_view(
        &mut self,
        device: &ID3D12Device,
        view: &ConsoleView,
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> vi_gpu::Result<Option<ResourceId>> {
        let null_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 0x1688,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a null view into a slot of the cache's live heap.
        unsafe { device.CreateShaderResourceView(None, Some(&raw const null_desc), dest) };
        self.made += 1;
        Ok(match view {
            ConsoleView::Buffer(b) => Some(ResourceId(
                u32::try_from(b.base / 0x1000).expect("a small base"),
            )),
            _ => None,
        })
    }
}

fn buffer_words(base: u64, records: u32) -> [u32; 8] {
    encode_view(&ConsoleView::Buffer(BufferView {
        base,
        stride: 16,
        records,
        format: Format(77),
        swizzle: Swizzle::IDENTITY,
        swizzle_bits: 0,
        index_stride: 0,
        add_tid: false,
        oob_select: 0,
    }))
    .expect("fields that fit")
}

#[test]
fn the_device_reports_its_waves_and_view_cap() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    let caps = device.caps();
    eprintln!("{caps:?}, DRED {}", device.dred());
    assert!(
        matches!(caps.wave_lanes_min, 4 | 8 | 16 | 32 | 64),
        "{caps:?}"
    );
    assert!(caps.wave_lanes_max >= caps.wave_lanes_min);
    assert!(caps.max_view_descriptors >= vi_gpu::PORTABLE_VIEW_DESCRIPTORS);
    assert!((1..=3).contains(&caps.resource_binding_tier));
    assert!(device.removed_reason().is_none());
    assert!(!device.adapter_name().is_empty());
}

#[test]
fn views_are_made_on_first_use_reused_evicted_and_released_to_zero() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    let mut cache = DescriptorCache::new(&device, CacheKind::Views, 4, 64).unwrap();
    let heap = cache.add_title_heap(1_100_000).unwrap();
    let mut maker = NullViews { made: 0 };
    let texture = buffer_words(0x5000, 8);
    // Far past NVIDIA's 1,000,000: the title's index, not the host's.
    let slot = cache
        .reference_view(heap, 1_050_000, &texture, 1, &mut maker)
        .unwrap();
    let again = cache
        .reference_view(heap, 1_050_000, &texture, 2, &mut maker)
        .unwrap();
    assert_eq!((slot, maker.made), (again, 1), "reused");
    for (i, index) in (1u32..4).zip([7, 8, 9]) {
        let words = buffer_words(0x1000 * u64::from(i), 4);
        cache
            .reference_view(heap, index, &words, 2, &mut maker)
            .unwrap();
    }
    // Full, and the GPU may still read every slot.
    let extra = buffer_words(0x9000, 1);
    assert!(matches!(
        cache.reference_view(heap, 10, &extra, 3, &mut maker),
        Err(GpuError::Full { .. })
    ));
    cache.set_completed(2);
    cache
        .reference_view(heap, 10, &extra, 3, &mut maker)
        .unwrap();
    assert_eq!(cache.counts().evictions, 1);
    let evicted = cache.title_entry(heap, 1_050_000).unwrap();
    assert_eq!(evicted, u32::MAX, "the least recently used went");
    cache.release_resource(ResourceId(1));
    assert_eq!(
        cache.title_entry(heap, 7).unwrap(),
        u32::MAX,
        "its resource died"
    );
    assert_eq!(cache.counts().released, 1);
    cache.remove_title_heap(heap, 3).unwrap();
    cache.set_completed(3);
    let counts = cache.counts();
    assert_eq!(
        (counts.live, counts.retiring, counts.free),
        (0, 0, 4),
        "{counts:?}"
    );
    assert_eq!(counts.title_heaps, 0);
}

/// The host slot of view `index` of `heap` for `access`, made (as no
/// resource) if need be.
fn slot_for(
    cache: &mut DescriptorCache,
    heap: vi_gpu::descriptor::TitleHeapId,
    (index, words): (u32, &[u32; 8]),
    access: Access,
    use_at: u64,
) -> (u32, bool) {
    match cache
        .begin_view(heap, index, words, access, use_at)
        .expect("a view of the heap")
    {
        ViewRef::Hit(slot) => (slot.index(), false),
        ViewRef::Make { claim, .. } => {
            let slot = cache.finish(&claim, None, use_at).expect("the claim");
            (slot.index(), true)
        }
    }
}

#[test]
fn a_descriptor_read_and_written_has_a_view_in_each_slot_table() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    let mut cache = DescriptorCache::new(&device, CacheKind::Views, 8, 64).unwrap();
    let heap = cache
        .add_title_heap_in(vi_gpu::descriptor::table_memory(device.device(), 16).unwrap())
        .unwrap();
    let written = vi_gpu::descriptor::table_memory(device.device(), 16).unwrap();
    cache.add_written_table(heap, written).unwrap();
    assert!(
        cache
            .bind_written_table(heap, vi_gpu::submit::Lists::NONE)
            .is_some()
    );
    let words = buffer_words(0x5000, 8);
    let (read, made) = slot_for(&mut cache, heap, (3, &words), Access::Read, 1);
    assert!(made);
    let (write, made) = slot_for(&mut cache, heap, (3, &words), Access::Write, 1);
    assert!(made && write != read);
    assert_eq!(
        cache.title_entry(heap, 3),
        Some(read),
        "the view slot table"
    );
    assert_eq!(cache.written_entry(heap, 3), Some(write), "the written one");
    // Each access finds its own view again, and neither entry switches.
    assert_eq!(
        slot_for(&mut cache, heap, (3, &words), Access::Read, 2),
        (read, false)
    );
    assert_eq!(
        slot_for(&mut cache, heap, (3, &words), Access::Write, 2),
        (write, false)
    );
    let counts = cache.counts();
    assert_eq!((counts.twins, counts.swaps, counts.title_heaps), (0, 0, 1));
    cache.remove_title_heap(heap, 2).unwrap();
    cache.set_completed(2);
    let counts = cache.counts();
    assert_eq!((counts.live, counts.title_heaps, counts.free), (0, 0, 8));
}

#[test]
fn samplers_are_made_from_their_words_and_reused() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    let mut cache = DescriptorCache::new(&device, CacheKind::Samplers, 2, 1).unwrap();
    let heap = cache.add_title_heap(16).unwrap();
    let mut sampler: Sampler = vi_gpu::descriptor::decode_sampler(&[0; 4]);
    sampler.wrap = [Wrap::Repeat, Wrap::ClampToEdge, Wrap::Mirror];
    (sampler.min_filter, sampler.mag_filter, sampler.mip_filter) = (1, 1, 2);
    let words = encode_sampler(&sampler).unwrap();
    let a = cache.reference_sampler(heap, 3, &words, 1).unwrap();
    let b = cache.reference_sampler(heap, 3, &words, 1).unwrap();
    assert_eq!(a, b);
    let counts = cache.counts();
    assert_eq!((counts.hits, counts.misses, counts.live), (1, 1, 1));
}

/// Records `commands` copies of 256 bytes into one list.
fn record_copies(
    pool: &CommandPool,
    src: &ID3D12Resource,
    dst: &ID3D12Resource,
    commands: u64,
) -> vi_gpu::Recording {
    let mut recording = pool.acquire().expect("a free list");
    for i in 0..commands {
        let hashes = ShaderHashes([0x1000 + i, 0x2000 + i]);
        recording.command(CommandKind::Copy, hashes, |list| {
            // SAFETY: copies between live buffers, inside both.
            unsafe { list.CopyBufferRegion(dst, i * 256, src, i * 256, 256) };
        });
    }
    recording
}

#[test]
fn submit_returns_before_the_gpu_runs_and_the_wait_is_bounded() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    let d = device.device();
    let pool = CommandPool::new(&device, 2).unwrap();
    let mut queue = Queue::new(&device, &pool).unwrap();
    let (src, dst) = (
        buffer(d, D3D12_HEAP_TYPE_UPLOAD, 4096),
        buffer(d, D3D12_HEAP_TYPE_DEFAULT, 4096),
    );
    // SAFETY: a fence on a live device; only the CPU signals it.
    let gate: ID3D12Fence = unsafe { d.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    queue.gpu_wait(&gate, 1).unwrap();
    let recording = record_copies(&pool, &src, &dst, 2);
    let started = Instant::now();
    let ticket = queue.submit([recording]).unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "submit did not wait"
    );
    assert!(!queue.is_done(ticket), "the GPU waits for the gate");
    assert!(matches!(
        queue.wait(ticket, Duration::from_millis(20)),
        Err(GpuError::Timeout { .. })
    ));
    // Both lists in flight or recording: the pool of two is full.
    let held = pool.acquire().unwrap();
    assert!(matches!(pool.acquire(), Err(GpuError::Full { .. })));
    drop(held);
    // SAFETY: the CPU opens the gate.
    unsafe { gate.Signal(1) }.unwrap();
    queue.wait(ticket, WAIT).unwrap();
    assert!(queue.completed() >= ticket.value());
    let counts = pool.counts();
    assert_eq!(
        (counts.lists, counts.recording, counts.in_flight),
        (2, 0, 0)
    );
    // The finished list is reused, not a third made.
    let again = pool.acquire().unwrap();
    let second = queue.submit([again]).unwrap();
    queue.wait(second, WAIT).unwrap();
    assert_eq!(pool.counts().lists, 2);
}

#[test]
fn breadcrumbs_read_back_what_ran_and_what_waits() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    if !device.caps().write_buffer_immediate {
        eprintln!("skipped: the device cannot WriteBufferImmediate");
        return;
    }
    let d = device.device();
    let pool = CommandPool::new(&device, 2).unwrap();
    let mut queue = Queue::new(&device, &pool).unwrap();
    let (src, dst) = (
        buffer(d, D3D12_HEAP_TYPE_UPLOAD, 4096),
        buffer(d, D3D12_HEAP_TYPE_DEFAULT, 4096),
    );
    // SAFETY: a fence on a live device; only the CPU signals it.
    let gate: ID3D12Fence = unsafe { d.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let first = record_copies(&pool, &src, &dst, 5);
    let first_slot = first.slot();
    let ran = queue.submit([first]).unwrap();
    queue.wait(ran, WAIT).unwrap();
    assert_eq!(pool.breadcrumbs().read(first_slot), (5, 5), "all five ran");
    queue.gpu_wait(&gate, 1).unwrap();
    let second = record_copies(&pool, &src, &dst, 3);
    let second_slot = second.slot();
    let waits = queue.submit([second]).unwrap();
    assert_eq!(
        pool.breadcrumbs().read(second_slot),
        (0, 0),
        "behind the gate"
    );
    let progress = queue
        .in_flight()
        .into_iter()
        .find(|p| p.ticket == waits.value())
        .unwrap();
    let next = progress.first_unfinished.unwrap();
    assert_eq!((next.index, next.kind), (1, CommandKind::Copy));
    assert_eq!(next.shaders, ShaderHashes([0x1000, 0x2000]));
    assert!(progress.to_string().contains("not started"), "{progress}");
    // SAFETY: the CPU opens the gate.
    unsafe { gate.Signal(1) }.unwrap();
    queue.wait(waits, WAIT).unwrap();
    assert_eq!(pool.breadcrumbs().read(second_slot), (3, 3));
    assert!(queue.device_lost().is_none());
}

#[test]
fn lists_of_one_pool_retire_by_the_queue_that_ran_them() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    let d = device.device();
    let pool = CommandPool::new(&device, 2).unwrap();
    let mut gated = Queue::new(&device, &pool).unwrap();
    let mut open = Queue::new(&device, &pool).unwrap();
    let (src, dst) = (
        buffer(d, D3D12_HEAP_TYPE_UPLOAD, 4096),
        buffer(d, D3D12_HEAP_TYPE_DEFAULT, 4096),
    );
    // SAFETY: a fence on a live device; only the CPU signals it.
    let gate: ID3D12Fence = unsafe { d.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    gated.gpu_wait(&gate, 1).unwrap();
    let first = record_copies(&pool, &src, &dst, 1);
    let first_epoch = first.epoch();
    let waits = gated.submit_all(core::iter::once(first)).unwrap();
    let second = record_copies(&pool, &src, &dst, 1);
    let second_slot = second.slot();
    let runs = open.submit([second]).unwrap();
    open.wait(runs, WAIT).unwrap();
    assert_eq!(pool.counts().in_flight, 1, "only the gated list");
    assert_eq!(
        pool.retired_epoch(),
        first_epoch - 1,
        "the gated list holds"
    );
    let reused = pool.acquire().unwrap();
    assert_eq!(reused.slot(), second_slot, "the other queue's list is free");
    drop(reused);
    // SAFETY: the CPU opens the gate.
    unsafe { gate.Signal(1) }.unwrap();
    gated.wait(waits, WAIT).unwrap();
    assert_eq!(pool.retired_epoch(), pool.epoch(), "nothing holds");
    assert_eq!(pool.counts().lists, 2);
}

#[test]
fn a_submission_takes_lists_and_a_queue_signals_fences_on_the_gpu() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    let pool = CommandPool::new(&device, 1).unwrap();
    let mut queue = Queue::new(&device, &pool).unwrap();
    assert!(matches!(
        queue.submit_all(core::iter::empty()),
        Err(GpuError::OutOfRange { value: 0, .. })
    ));
    // SAFETY: a fence on a live device.
    let fence: ID3D12Fence =
        unsafe { device.device().CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    queue.gpu_signal(&fence, 3).unwrap();
    let deadline = Instant::now() + WAIT;
    // SAFETY: reads a live fence.
    while unsafe { fence.GetCompletedValue() } < 3 {
        assert!(Instant::now() < deadline, "the queue signalled the fence");
        std::thread::yield_now();
    }
}

#[test]
fn threads_acquire_from_one_pool_at_once_and_get_distinct_lists() {
    let Some((device, _gpu)) = device() else {
        return;
    };
    let pool = CommandPool::new(&device, 8).unwrap();
    let slots: Vec<u32> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| scope.spawn(|| pool.acquire().expect("a list each")))
            .collect();
        let held: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(matches!(pool.acquire(), Err(GpuError::Full { .. })));
        held.iter().map(vi_gpu::Recording::slot).collect()
    });
    let mut sorted = slots.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 8, "every thread got its own list: {slots:?}");
    let counts = pool.counts();
    assert_eq!((counts.lists, counts.recording), (8, 0));
    assert_eq!(pool.retired_epoch(), pool.epoch(), "nothing holds");
}
