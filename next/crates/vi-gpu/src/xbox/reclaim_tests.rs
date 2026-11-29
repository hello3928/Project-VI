//! A recording the title keeps open while thousands of others are made,
//! submitted and completed (`crate::submit::reclaim`), on the real GPU
//! (WARP when there is none): every pool the device keeps for the GPU
//! stays bounded while it is open, what it uses is kept for it, and
//! everything returns to where it was once it goes.

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_SOURCE;

use crate::binding::interface::MAX_USER_DATA;
use crate::descriptor::Access;
use crate::xbox::bind;
use crate::xbox::descriptor_heap::{self, TitleHeap};
use crate::xbox::device::gpu_of;
use crate::xbox::gpu::Gpu;
use crate::xbox::list::with_recording;
use crate::xbox::object::{Hresult, S_OK, This};
use crate::xbox::resource::tests::{committed_buffer, wait_fence};
use crate::xbox::testing::{Status, device, method, release, serial};

type CreateUav = extern "system" fn(This, This, This, *const [u32; 10], u64);
type Execute = extern "system" fn(This, u32, *const This);
type Signal = extern "system" fn(This, This, u64) -> Hresult;
type Reset = extern "system" fn(This, This, This) -> Hresult;

/// Recordings made, submitted and completed while one is kept open: many
/// times every pool's size that a leak would fill (the ring's 128 blocks,
/// the lists' 64).
const FRAMES: u64 = 2_048;

/// How far above where it started a pool may be while the recording is
/// kept open: what it uses itself, and the last few frames' in flight.
const SLACK: usize = 8;

/// A raw view of 64 bytes (`D3D12_UNORDERED_ACCESS_VIEW_DESC` as words).
static RAW_VIEW: [u32; 10] = [39, 1, 0, 0, 16, 0, 0, 0, 1, 0];

/// What the device keeps for the GPU, pool by pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    view_slots: usize,
    released: usize,
    page_views: usize,
    staging: usize,
    ring_blocks: usize,
    fixed_views: usize,
}

impl Held {
    fn of(gpu: &Gpu) -> Self {
        let d = gpu.diagnostics();
        Self {
            view_slots: (d.views.live + d.views.retiring) as usize,
            released: d.kept_for_gpu,
            page_views: d.page_views.0 + d.page_views.1,
            staging: d.staging,
            ring_blocks: d.ring_blocks.0,
            fixed_views: d.fixed_views as usize,
        }
    }

    /// Whether every pool is within `slack` of `base`.
    fn within(&self, base: &Self, slack: usize) -> bool {
        let pairs = [
            (self.view_slots, base.view_slots),
            (self.released, base.released),
            (self.page_views, base.page_views),
            (self.staging, base.staging),
            (self.ring_blocks, base.ring_blocks),
            (self.fixed_views, base.fixed_views),
        ];
        pairs.iter().all(|&(now, then)| now <= then + slack)
    }
}

/// A shader-visible view heap of 16 descriptors on `device`, its start,
/// and the heap as draws bind it.
fn view_heap(device: This) -> (This, u64, TitleHeap) {
    let (heap, start) = bind::tests::view_heap(device);
    // SAFETY: a live descriptor heap of the test's.
    let title = unsafe { descriptor_heap::title_heap(heap) }.expect("shader-visible");
    (heap, start, title)
}

/// Writes a raw view of `buffer` at `handle`.
fn write_view(device: This, buffer: This, handle: u64) {
    let create = method::<CreateUav>(device, 0x98);
    create(
        device,
        buffer,
        core::ptr::null_mut(),
        &raw const RAW_VIEW,
        handle,
    );
}

/// Records, into the open list `list`, what a draw takes: view `index` of
/// `heap` (of `buffer`), a block of user data, `texture`'s upload and
/// state, and `buffer`'s home.
fn record_uses(gpu: &Gpu, list: This, heap: &TitleHeap, index: u32, buffer: This, texture: This) {
    // SAFETY: a live resource of the test's.
    let buffer = unsafe { crate::xbox::resource::resource(buffer) }.key();
    // SAFETY: as above.
    let texture = unsafe { crate::xbox::resource::resource(texture) }.key();
    let host = gpu.resources().texture(texture).expect("a texture");
    let recorded = with_recording(list, |recording, draw| {
        let stamp = recording.stamp();
        bind::reference_view(gpu, heap, index, Access::Write, stamp).expect("a slot");
        let data = [7u32; MAX_USER_DATA];
        let epoch = recording.epoch();
        gpu.ring()
            .push(&mut draw.cursor, epoch, gpu.pool(), &data)
            .expect("a ring block");
        let state = D3D12_RESOURCE_STATE_COPY_SOURCE;
        let list = recording.list().clone();
        draw.textures
            .require(gpu, &list, stamp, &host, state)
            .expect("uploaded");
        gpu.use_buffer(buffer, stamp.lists).expect("a home");
    });
    assert!(recorded.is_some(), "the list records");
}

/// Waits, at most ten seconds, until no list of `gpu`'s pool is in flight:
/// the queue's completion thread has seen the GPU finish what was
/// submitted, which it does on its own schedule after the fence the title
/// waits on is reached.
fn completed(gpu: &Gpu) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while gpu.pool().counts().in_flight > 0 {
        assert!(Instant::now() < deadline, "the GPU finished");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Waits as [`completed`], then lets go of what no list reads.
fn settle(gpu: &Gpu) {
    completed(gpu);
    gpu.retire();
}

#[test]
fn a_recording_kept_open_holds_back_only_what_it_uses_for_thousands_of_frames() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    // SAFETY: the live device the test made.
    let gpu = unsafe { gpu_of(device) };
    let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
    let (spare, kept_allocator, kept, spare_fence) = crate::xbox::queue::tests::objects(device);
    let (heap, start, title) = view_heap(device);
    settle(gpu);
    let base = Held::of(gpu);
    // The kept recording uses a buffer and a texture of its own, then the
    // title releases both while it stays open.
    let (own_buffer, own_texture) = (committed_buffer(device, 256), texture(device));
    write_view(device, own_buffer, start);
    record_uses(gpu, kept, &title, 0, own_buffer, own_texture);
    release(own_buffer, 1);
    release(own_texture, 1);
    let kept_back = Held::of(gpu);
    assert!(kept_back.released >= base.released + 2, "{kept_back:?}");
    for frame in 1..=FRAMES {
        let (buffer, texture) = (committed_buffer(device, 256), texture(device));
        write_view(device, buffer, start + 32);
        record_uses(gpu, list, &title, 1, buffer, texture);
        assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
        method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
        assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, frame), S_OK);
        // Released while the GPU may still run it.
        release(buffer, 1);
        release(texture, 1);
        wait_fence(fence, frame);
        // The frame is measured once the device knows its list completed:
        // a completion thread kept off the CPU (a loaded machine) leaves
        // lists in flight for frames after their fences, and what they
        // hold with them, which is a delay, not a leak.
        completed(gpu);
        let reset = method::<Reset>(list, 0x50);
        assert_eq!(reset(list, allocator, core::ptr::null_mut()), S_OK);
        let now = Held::of(gpu);
        assert!(
            now.within(&base, SLACK),
            "frame {frame}: {now:?}, from {base:?}"
        );
    }
    settle(gpu);
    let open = Held::of(gpu);
    assert!(
        open.released >= base.released + 2,
        "what the kept recording uses is kept: {open:?}"
    );
    // The title discards the kept recording: everything goes.
    let reset = method::<Reset>(kept, 0x50);
    assert_eq!(reset(kept, kept_allocator, core::ptr::null_mut()), S_OK);
    settle(gpu);
    assert_eq!(Held::of(gpu), base, "back where it started");
    for object in [
        list,
        allocator,
        queue,
        fence,
        kept,
        kept_allocator,
        spare,
        spare_fence,
        heap,
    ] {
        release(object, 1);
    }
    release(device, 1);
}

/// A 64-by-32 texture on `device`, in console memory.
fn texture(device: This) -> This {
    crate::xbox::present::tests::texture(device, 0)
}
