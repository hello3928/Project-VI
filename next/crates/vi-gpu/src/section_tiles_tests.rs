//! Whether a host reserved buffer can show title memory in place: its
//! 64 KiB tiles mapped (`UpdateTileMappings`) onto a heap opened from the
//! address of a view of a whole section, the way [`super::SectionHeaps`]
//! opens title memory. A buffer in physical pages lies in several
//! sections, a page at a time, so this is what one host resource over it
//! with no copy would need (`docs/textures.md`, "Copied buffers").
//!
//! On the real GPU, or WARP; skipped when neither makes a device. A
//! refused mapping removes the device, so the probe is ignored unless
//! asked for (below).

use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_MESSAGE, D3D12_RANGE,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TILE_MAPPING_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NONE,
    D3D12_TILE_RANGE_FLAGS, D3D12_TILE_REGION_SIZE, D3D12_TILED_RESOURCE_COORDINATE,
    D3D12_TILED_RESOURCES_TIER, ID3D12Device, ID3D12Device3, ID3D12Heap, ID3D12InfoQueue,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
    PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile,
};

use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

/// A D3D12 tile, and a console page.
const TILE: usize = 64 << 10;

/// Tiles in the probe's section and buffer.
const TILE_COUNT: u32 = 4;

/// The same, as a length.
const TILES: usize = TILE_COUNT as usize;

/// A pagefile-backed committed section and one view of all of it,
/// unmapped and closed on drop.
struct WholeView {
    handle: HANDLE,
    at: usize,
}

impl WholeView {
    fn new(bytes: usize) -> Self {
        let size = u64::try_from(bytes).expect("fits");
        // SAFETY: a fresh pagefile-backed section; no pointers but the
        // null name.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                core::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                u32::try_from(size >> 32).expect("fits"),
                u32::try_from(size & 0xFFFF_FFFF).expect("fits"),
                core::ptr::null(),
            )
        };
        assert!(!handle.is_null(), "a section");
        // SAFETY: maps all of the live section just made.
        let view = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, bytes) };
        assert!(!view.Value.is_null(), "a view");
        Self {
            handle,
            at: view.Value.expose_provenance(),
        }
    }

    fn bytes(&self) -> &[u8] {
        let at: *const u8 = core::ptr::with_exposed_provenance(self.at);
        // SAFETY: the view is `TILES` tiles of readable memory, alive
        // while `self` is.
        unsafe { core::slice::from_raw_parts(at, TILES * TILE) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        let at: *mut u8 = core::ptr::with_exposed_provenance_mut(self.at);
        // SAFETY: as above, read-write, and borrowed once through `self`.
        unsafe { core::slice::from_raw_parts_mut(at, TILES * TILE) }
    }
}

impl Drop for WholeView {
    fn drop(&mut self) {
        let view = MEMORY_MAPPED_VIEW_ADDRESS {
            Value: core::ptr::with_exposed_provenance_mut(self.at),
        };
        // SAFETY: the view made in `new`, unmapped once, after every heap
        // opened on it (the probe drops those first).
        unsafe { UnmapViewOfFile(view) };
        // SAFETY: the handle made in `new`, closed once.
        unsafe { CloseHandle(self.handle) };
    }
}

fn buffer_desc(bytes: usize, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

fn tiers(device: &ID3D12Device) -> D3D12_TILED_RESOURCES_TIER {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    let size = u32::try_from(size_of_val(&options)).expect("fits");
    // SAFETY: fills `options`, of the size given, on a live device.
    unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size)
    }
    .expect("options");
    options.TiledResourcesTier
}

fn reserved(
    device: &ID3D12Device,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<ID3D12Resource> {
    let desc = buffer_desc(TILES * TILE, flags);
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a reserved buffer on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateReservedResource(
            &raw const desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &raw mut made,
        )
    }?;
    Ok(made.expect("made"))
}

fn readback(device: &ID3D12Device) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = buffer_desc(TILES * TILE, D3D12_RESOURCE_FLAG_NONE);
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a committed buffer on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut made,
        )
    }
    .expect("a readback buffer");
    made.expect("made")
}

/// What the probe saw.
#[derive(Debug, PartialEq, Eq)]
enum Seen {
    /// The device was removed by the mapping or the copy through it.
    Refused(u32),
    /// The reserved buffer read the section's tiles in the mapped order.
    Shown,
    /// It read something else: a mapping that lies.
    Wrong,
}

/// The debug layer's stored messages about `device`, oldest first, at
/// most 16: none without the layer.
fn layer_messages(device: &ID3D12Device) -> Vec<String> {
    let Ok(queue) = device.cast::<ID3D12InfoQueue>() else {
        return Vec::new();
    };
    // SAFETY: a plain query of a live info queue.
    let count = unsafe { queue.GetNumStoredMessages() };
    (0..count.min(16))
        .filter_map(|index| {
            let mut len = 0_usize;
            // SAFETY: asks the size of stored message `index`.
            unsafe { queue.GetMessage(index, None, &raw mut len) }.ok()?;
            let mut room = vec![0_u64; len.div_ceil(8)];
            let message: *mut D3D12_MESSAGE = room.as_mut_ptr().cast();
            // SAFETY: fills `room`, `len` bytes and 8-aligned, with the
            // message, whose text lies inside it.
            unsafe { queue.GetMessage(index, Some(message), &raw mut len) }.ok()?;
            // SAFETY: the message just written into `room`.
            let m = unsafe { &*message };
            // SAFETY: its text is `DescriptionByteLength` bytes inside
            // `room`, the last a NUL.
            let text = unsafe {
                core::slice::from_raw_parts(m.pDescription.cast::<u8>(), m.DescriptionByteLength)
            };
            Some(
                String::from_utf8_lossy(text)
                    .trim_end_matches('\0')
                    .to_owned(),
            )
        })
        .collect()
}

/// Maps the reserved buffer's tiles `k` onto tiles `order[k]` of `heap`,
/// copies the buffer out and compares with `section`.
fn map_and_read(
    host: &HostDevice,
    heap: &ID3D12Heap,
    buffer: &ID3D12Resource,
    section: &WholeView,
) -> Seen {
    let order: [u32; TILES] = [3, 1, 2, 0];
    let pool = CommandPool::new(host, 2).expect("a pool");
    let mut queue = Queue::new(host, &pool).expect("a queue");
    let back = readback(host.device());
    let recording = pool.acquire().expect("a list");
    // SAFETY: copies between two live buffers of the same size, the
    // reserved one in COMMON (promoted to a copy source), the readback
    // one in COPY_DEST.
    unsafe { recording.list().CopyResource(&back, buffer) };
    let start = D3D12_TILED_RESOURCE_COORDINATE::default();
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: TILE_COUNT,
        UseBox: false.into(),
        ..Default::default()
    };
    let flags: [D3D12_TILE_RANGE_FLAGS; TILES] = [D3D12_TILE_RANGE_FLAG_NONE; TILES];
    let counts = [1_u32; TILES];
    // SAFETY: maps every tile of a live reserved buffer onto tiles of a
    // live heap of `TILES` tiles; every array is `TILES` long and
    // outlives the call.
    unsafe {
        queue.queue().UpdateTileMappings(
            buffer,
            1,
            Some(&raw const start),
            Some(&raw const size),
            heap,
            TILE_COUNT,
            Some(flags.as_ptr()),
            Some(order.as_ptr()),
            Some(counts.as_ptr()),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
    if let Some(reason) = host.removed_reason() {
        return Seen::Refused(reason);
    }
    let waited = queue
        .submit([recording])
        .and_then(|ticket| queue.wait(ticket, Duration::from_secs(10)));
    if let Some(reason) = host.removed_reason() {
        return Seen::Refused(reason);
    }
    waited.expect("the copy ran");
    let mut out = vec![0_u8; TILES * TILE];
    let mut at = core::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: out.len(),
    };
    // SAFETY: maps a live readback buffer of `out.len()` bytes.
    unsafe { back.Map(0, Some(&raw const all), Some(&raw mut at)) }.expect("mapped");
    // SAFETY: the mapping holds `out.len()` bytes until unmapped below.
    unsafe { core::ptr::copy_nonoverlapping(at.cast::<u8>(), out.as_mut_ptr(), out.len()) };
    // SAFETY: unmaps the mapping made above.
    unsafe { back.Unmap(0, None) };
    let bytes = section.bytes();
    let shown = order.iter().enumerate().all(|(k, &from)| {
        let from = from as usize * TILE;
        out[k * TILE..(k + 1) * TILE] == bytes[from..from + TILE]
    });
    if shown { Seen::Shown } else { Seen::Wrong }
}

/// Opens a heap from the address of a view of a whole section, maps a
/// reserved buffer's tiles onto it out of order, and copies the buffer
/// out: the buffer must show the section's tiles in the mapped order, or
/// the device must refuse. A mapping that reads anything else would make
/// a zero-copy home that lies.
///
/// Measured on an RTX 3060 (driver 616.92): see `docs/textures.md`,
/// "Copied buffers". Ignored by default: D3D12 makes one device per
/// adapter in a process, so a removal would fail every GPU test running
/// beside it. `cargo test -p vi-gpu --lib tiles_tests -- --ignored
/// --nocapture`, with `PVI_D3D12_DEBUG=1` for the layer's reason.
#[test]
#[ignore = "a refusal removes the process's device: run it alone"]
fn a_reserved_buffer_tiled_onto_a_section_heap_shows_its_pages_or_is_refused() {
    let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
        eprintln!("skipped: no D3D12 device");
        return;
    };
    let tier = tiers(host.device());
    let mut section = WholeView::new(TILES * TILE);
    for (k, byte) in section.bytes_mut().iter_mut().enumerate() {
        *byte = u8::try_from((k / TILE + k * 31) % 251).expect("below 251");
    }
    let device3: ID3D12Device3 = host.device().cast().expect("ID3D12Device3");
    let address: *const core::ffi::c_void = core::ptr::with_exposed_provenance(section.at);
    // SAFETY: the base of a live view of a whole committed section, which
    // outlives the heap (dropped first, below).
    let heap: ID3D12Heap = unsafe { device3.OpenExistingHeapFromAddress(address) }
        .expect("the section opens as a heap");
    // SAFETY: reads the description of a live heap.
    let heap_flags = unsafe { heap.GetDesc() }.Flags.0;
    let made = reserved(host.device(), D3D12_RESOURCE_FLAG_NONE).expect("a reserved buffer");
    let seen = map_and_read(&host, &heap, &made, &section);
    eprintln!(
        "{}: tiled resources tier {}, heap flags {heap_flags:#x}: {seen:?}",
        host.adapter_name(),
        tier.0
    );
    for text in layer_messages(host.device()) {
        eprintln!("debug layer: {text}");
    }
    drop(made);
    drop(heap);
    assert_ne!(seen, Seen::Wrong, "a tile mapping that shows other bytes");
}
