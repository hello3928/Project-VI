//! D3D12.X descriptor heaps, which are title memory, and the device
//! methods that write and copy descriptors in them.
//!
//! **The console's contract.** A descriptor heap is memory: its CPU and
//! GPU handles are the same address, and descriptors are the hardware's
//! words, 32 bytes a view and 16 a sampler (RDNA 2's image and sampler
//! descriptors), which the title also copies itself. Grand Theft Auto VI
//! passes the heap description followed by memory of its own (an address
//! and its size) or a null address to have the heap allocate (as the old
//! runtime found it, `crates/pvi-gpu/src/descriptor.rs`). Render target
//! and depth views are not the hardware's: they are the runtime's own.
//!
//! **What we do.** A heap the title does not place gets console memory
//! from `XMemAllocDefault`. `Create*View` and `CreateSampler` write GFX10
//! words ([`crate::xbox::views`]); the copy methods move bytes. A
//! shader-visible view or sampler heap is registered with the device's
//! descriptor cache, which makes host descriptors of its words when draws
//! reference them, and forgets it when the heap is released. Render target
//! and depth views are a record of the resource and the view description
//! in the slot ([`TargetRecord`], 128-byte slots). A shader-visible view
//! heap also has a view-stride table (`t3, space1`): each title index's
//! buffer stride, as its descriptor says, written when a draw references
//! the view ([`TitleHeap::note_stride`]).
//!
//! **Placed views.** The console's `CreatePlacedShaderResourceView` and
//! `CreatePlacedUnorderedAccessView` (device 0x230 and 0x238) view memory
//! the title placed itself, with no resource object: a resource
//! description, then the view description followed by the memory's GPU
//! address (Grand Theft Auto VI's streamed and interface textures, as the
//! old runtime found it). They write the same words a view of a resource
//! of that description at that address gets; at use, the view maker finds
//! the memory by address like any other view.
//!
//! **Unknown.** How a placed description is told from a plain one: a
//! placement is taken when its size matches the heap's, the old runtime's
//! rule. The console sampler description (`CreateSamplerX`, 27 words) is
//! not decoded: it writes a trilinear wrapping sampler, logged once.

use std::sync::{Arc, Once};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12DescriptorHeap, ID3D12DeviceChild, ID3D12Object, ID3D12Pageable,
};
use windows::core::{GUID, Interface};

use crate::binding::mapped::MappedBuffer;
use crate::binding::user_data::HeapSpan;
use crate::descriptor::{
    CacheKind, SAMPLER_DESCRIPTOR_BYTES, SamplerWords, TitleHeapId, VIEW_DESCRIPTOR_BYTES,
    ViewWords, table_memory,
};
use crate::error::GpuError;
use crate::submit::Stamp;
use crate::xbox::device::{DeviceRef, answer_device};
use crate::xbox::hle::{Allocator, TitleAllocation};
use crate::xbox::layout::{KIB_64, ResourceDesc};
use crate::xbox::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, E_UNEXPECTED, Hresult, Kind, Object, S_FALSE, S_OK, Table,
    This, guard,
};
use crate::xbox::resource;
use crate::xbox::views::{self, SamplerDesc, SrvDesc, UavDesc, Viewed};

/// Every interface a descriptor heap answers to.
const HEAP_IIDS: [GUID; 4] = [
    ID3D12DescriptorHeap::IID,
    ID3D12Pageable::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

/// Heap types: views, samplers, render targets, depth.
const VIEWS: u32 = 0;
const SAMPLERS: u32 = 1;
/// `D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE`.
const SHADER_VISIBLE: u32 = 1;

/// Bytes of a render target or depth view slot: ours, with room for
/// whatever stride a title assumes.
pub(crate) const TARGET_DESCRIPTOR_BYTES: u32 = 128;

/// The most descriptors one heap may have.
pub(crate) const MAX_HEAP_DESCRIPTORS: u32 = crate::descriptor::MAX_TITLE_HEAP_DESCRIPTORS;

/// Bytes per descriptor of heap type `kind`.
fn increment(kind: u32) -> Option<u32> {
    match kind {
        VIEWS => u32::try_from(VIEW_DESCRIPTOR_BYTES).ok(),
        SAMPLERS => u32::try_from(SAMPLER_DESCRIPTOR_BYTES).ok(),
        2 | 3 => Some(TARGET_DESCRIPTOR_BYTES),
        _ => None,
    }
}

/// A heap's description, laid out as D3D12's.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Memory the title passes after the description for the descriptors.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Placement {
    address: u64,
    size: u64,
}

impl Placement {
    /// The placement in 16 bytes: the address, then the size.
    fn from_bytes(bytes: [u8; 16]) -> Self {
        let (address, size) = bytes.split_at(8);
        let word = |b: &[u8]| {
            let mut w = [0u8; 8];
            w.copy_from_slice(b);
            u64::from_le_bytes(w)
        };
        Self {
            address: word(address),
            size: word(size),
        }
    }
}

/// A descriptor heap's body.
#[repr(C)]
pub(crate) struct DescriptorHeapBody {
    desc: HeapDesc,
    start: u64,
    memory: Option<TitleAllocation>,
    cached: Option<(CacheKind, TitleHeapId)>,
    /// The view-stride table of a shader-visible view heap.
    strides: Option<Arc<MappedBuffer>>,
    device: DeviceRef,
}

impl DescriptorHeapBody {
    /// The index of the descriptor at `handle`, if it lies in the heap.
    #[cfg(test)]
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let index = handle.checked_sub(self.start)? / step;
        u32::try_from(index).ok().filter(|&i| i < self.desc.count)
    }
}

impl Drop for DescriptorHeapBody {
    fn drop(&mut self) {
        let gpu = self.device.gpu();
        // The lists that bound its slot table are added by the cache.
        let released = Stamp::new(gpu.pool().epoch(), gpu.pool().in_flight());
        if let Some((kind, heap)) = self.cached.take()
            && let Err(error) = gpu.cache(kind).remove_title_heap(heap, released)
        {
            tracing::warn!(%error, "a descriptor heap was not in the cache");
        }
        if let Some(memory) = self.memory.take() {
            gpu.free_title_memory(memory);
        }
    }
}

/// A shader-visible title heap, as a draw binds it: where its descriptors
/// are, its entry in the device's cache and, for views, its view-stride
/// table.
#[derive(Clone, Debug)]
pub(crate) struct TitleHeap {
    /// Views or samplers.
    pub(crate) kind: CacheKind,
    /// Its descriptors.
    pub(crate) span: HeapSpan,
    /// Its entry in the cache.
    pub(crate) cached: TitleHeapId,
    strides: Option<Arc<MappedBuffer>>,
}

impl TitleHeap {
    /// Writes the stride view `index`'s descriptor `words` gives into the
    /// view-stride table (dword 1, bits 16-29); nothing for a heap with
    /// none or an index past it.
    pub(crate) fn note_stride(&self, index: u32, words: &ViewWords) {
        if let (Some(strides), Ok(at)) = (&self.strides, usize::try_from(index)) {
            strides.set(at, words[1] >> 16 & 0x3FFF);
        }
    }

    /// The view-stride table's GPU address, if the heap has one.
    pub(crate) fn strides_address(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.gpu_address())
    }

    /// The address of descriptor `index`, of `bytes` bytes.
    fn slot(&self, index: u32, bytes: usize) -> Result<usize, GpuError> {
        let outside = GpuError::OutOfRange {
            what: "title descriptor index",
            value: u64::from(index),
            bound: u64::from(self.span.count),
        };
        if index >= self.span.count {
            return Err(outside);
        }
        let at = self.span.start + u64::from(index) * bytes as u64;
        usize::try_from(at).map_err(|_| outside)
    }

    /// The words of view descriptor `index`, read from title memory.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] past the heap.
    pub(crate) fn view_words(&self, index: u32) -> Result<ViewWords, GpuError> {
        let at = self.slot(index, VIEW_DESCRIPTOR_BYTES)?;
        let from: *const ViewWords = core::ptr::with_exposed_provenance(at);
        // SAFETY: a descriptor slot inside a heap of the title's memory,
        // which lives while the heap object does (the list holds it).
        Ok(unsafe { from.read_unaligned() })
    }

    /// The words of sampler descriptor `index`, read from title memory.
    ///
    /// # Errors
    /// [`GpuError::OutOfRange`] past the heap.
    pub(crate) fn sampler_words(&self, index: u32) -> Result<SamplerWords, GpuError> {
        let at = self.slot(index, SAMPLER_DESCRIPTOR_BYTES)?;
        let from: *const SamplerWords = core::ptr::with_exposed_provenance(at);
        // SAFETY: as in `view_words`.
        Ok(unsafe { from.read_unaligned() })
    }
}

/// The heap at `this` as a draw binds it; `None` for a heap shaders do not
/// see.
///
/// # Safety
/// `this` is a live descriptor heap of ours.
pub(crate) unsafe fn title_heap(this: This) -> Option<TitleHeap> {
    let body = heap(this);
    let (kind, cached) = body.cached?;
    Some(TitleHeap {
        kind,
        span: HeapSpan {
            start: body.start,
            count: body.desc.count,
        },
        cached,
        strides: body.strides.clone(),
    })
}

/// `GetDescriptorHandleIncrementSize(type)`.
pub(crate) extern "system" fn increment_size(_device: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// `CreateDescriptorHeap(desc, iid, out)`, the description perhaps
/// followed by a placement.
pub(crate) extern "system" fn create_heap(
    device: This,
    desc: *const HeapDesc,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(&plain) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        let Some(step) = increment(plain.kind).filter(|_| !device.is_null()) else {
            return E_INVALIDARG;
        };
        if plain.count > MAX_HEAP_DESCRIPTORS {
            return E_OUTOFMEMORY;
        }
        if !object::is(iid, &HEAP_IIDS) {
            return object::answer(Kind::DescriptorHeap, iid, None, out);
        }
        if out.is_null() {
            return S_FALSE;
        }
        let bytes = u64::from(step) * u64::from(plain.count.max(1));
        let after = desc.wrapping_add(1).cast::<[u8; 16]>();
        // SAFETY: read as a hint only: a title passing the plain
        // description has its own stack or data after it, readable.
        let placement = Placement::from_bytes(unsafe { after.read_unaligned() });
        let placed = placement.address != 0 && placement.size == bytes;
        make(
            DeviceRef::new(device),
            plain,
            placed.then_some(placement.address),
            bytes,
            out,
        )
    })
}

/// A heap of `desc`, `bytes` long, at `placed` or in new memory.
fn make(
    device: DeviceRef,
    desc: HeapDesc,
    placed: Option<u64>,
    bytes: u64,
    out: *mut This,
) -> Hresult {
    let (start, memory) = match placed {
        Some(address) if address.checked_add(bytes).is_some() => (address, None),
        Some(_) => return E_INVALIDARG,
        None => {
            let size = bytes.next_multiple_of(KIB_64);
            let Some(memory) = TitleAllocation::new(Allocator::System, size, KIB_64) else {
                return E_OUTOFMEMORY;
            };
            (memory.address(), Some(memory))
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0;
    let kind = match desc.kind {
        VIEWS if visible => Some(CacheKind::Views),
        SAMPLERS if visible => Some(CacheKind::Samplers),
        _ => None,
    };
    let strides = match stride_table(&device, kind, desc.count) {
        Ok(strides) => strides,
        Err(error) => {
            tracing::warn!(%error, ?desc, "no view-stride table for a view heap");
            return E_OUTOFMEMORY;
        }
    };
    let cached = match kind.map(|k| (k, register(&device, k, desc.count))) {
        Some((k, Ok(heap))) => Some((k, heap)),
        Some((_, Err(error))) => {
            tracing::warn!(%error, ?desc, "a shader-visible heap the cache cannot hold");
            return E_OUTOFMEMORY;
        }
        None => None,
    };
    tracing::debug!(?desc, placed = placed.is_some(), "descriptor heap");
    let body = DescriptorHeapBody {
        desc,
        start,
        memory,
        cached,
        strides,
        device,
    };
    // SAFETY: checked non-null by the caller; room for a pointer.
    unsafe { out.write(Object::hand_out(&FUNCTIONS, body)) };
    S_OK
}

/// The view-stride table of a heap of `count` descriptors cached as
/// `kind`: one for shader-visible view heaps, every stride 0.
fn stride_table(
    device: &DeviceRef,
    kind: Option<CacheKind>,
    count: u32,
) -> Result<Option<Arc<MappedBuffer>>, GpuError> {
    if kind != Some(CacheKind::Views) {
        return Ok(None);
    }
    let words = usize::try_from(count.max(1)).unwrap_or(1);
    let table = MappedBuffer::new(device.gpu().device(), words, 0)?;
    Ok(Some(Arc::new(table)))
}

/// Registers a shader-visible heap of `count` descriptors with the
/// device's cache of `kind`, its slot table in a buffer shaders read, and
/// for views its written-view slot table too (made before the cache's
/// lock is taken). A heap whose written table is not made works without
/// one; programs that read that table skip their draws.
fn register(device: &DeviceRef, kind: CacheKind, count: u32) -> Result<TitleHeapId, GpuError> {
    let gpu = device.gpu();
    let memory = table_memory(gpu.device(), count)?;
    let written = if kind == CacheKind::Views {
        Some(table_memory(gpu.device(), count)?)
    } else {
        None
    };
    let mut cache = gpu.cache(kind);
    let heap = cache.add_title_heap_in(memory)?;
    if let Some(written) = written
        && let Err(error) = cache.add_written_table(heap, written)
    {
        tracing::warn!(%error, "a view heap has no written-view slot table");
    }
    Ok(heap)
}

/// What the resource at `this` is, for a view; `None` for null.
fn viewed(this: This) -> Option<Viewed> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our live resources.
    let r = unsafe { resource::resource(this) };
    Some(Viewed {
        address: r.address(),
        desc: *r.desc(),
    })
}

/// Notes a view of the texture at `this`, written when `writes`, for the
/// present trace when it is on.
fn trace_view(this: This, writes: bool) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our live resources.
    let r = unsafe { resource::resource(this) };
    let gpu = r.device().gpu();
    if let Some(trace) = gpu.trace() {
        let texture = gpu.resources().texture(r.key());
        if let Some(texture) = texture {
            trace.view_written(crate::xbox::present_trace::Tex::of(&texture), writes);
        }
    }
}

/// Writes `words` at descriptor `handle`, unless it is null.
fn write<const N: usize>(handle: u64, words: Result<[u32; N], crate::descriptor::DecodeError>) {
    let Ok(at) = usize::try_from(handle) else {
        return;
    };
    match words {
        Ok(words) if at != 0 => {
            let to: *mut [u32; N] = core::ptr::with_exposed_provenance_mut(at);
            // SAFETY: the handle is a descriptor slot of a heap of the
            // title's, writable and as large as the slot's words.
            unsafe { to.write_unaligned(words) };
        }
        Ok(_) => {}
        Err(error) => tracing::debug!(%error, "a view the console words cannot hold"),
    }
}

/// `N` words the title passes at `desc`, or `None`.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// `CreateConstantBufferView(desc, handle)`: `(address, size)`.
pub(crate) extern "system" fn create_cbv(_device: This, desc: *const [u32; 4], handle: u64) {
    guard((), || {
        let [low, high, size, _] = words(desc).unwrap_or_default();
        let address = u64::from(low) | u64::from(high) << 32;
        write(handle, views::constant_buffer(address, size));
    });
}

/// `CreateShaderResourceView(resource, desc, handle)`.
pub(crate) extern "system" fn create_srv(
    _device: This,
    resource: This,
    desc: *const SrvDesc,
    handle: u64,
) {
    guard((), || {
        let desc = words(desc);
        trace_view(resource, false);
        write(
            handle,
            views::shader_resource(viewed(resource).as_ref(), desc.as_ref()),
        );
    });
}

/// `CreateUnorderedAccessView(resource, counter, desc, handle)`.
pub(crate) extern "system" fn create_uav(
    _device: This,
    resource: This,
    _counter: This,
    desc: *const UavDesc,
    handle: u64,
) {
    guard((), || {
        let desc = words(desc);
        trace_view(resource, true);
        write(
            handle,
            views::unordered_access(viewed(resource).as_ref(), desc.as_ref()),
        );
    });
}

/// What the placed view methods take for the view: PC's view
/// description (10 words), then the GPU address of the memory viewed
/// (words 10 and 11). The title passes 16 words; the last four are not
/// read.
pub(crate) type PlacedViewDesc = [u32; 12];

/// What a placed view is of, and its PC view description; `None` for a
/// null description.
fn placed(
    resource: *const ResourceDesc,
    desc: *const PlacedViewDesc,
) -> Option<(Viewed, [u32; 10])> {
    let words = words(desc)?;
    // SAFETY: the title passes a resource description or null.
    let resource = (!resource.is_null()).then(|| unsafe { resource.read_unaligned() })?;
    let (view, address) = words.split_at(10);
    let view: [u32; 10] = view.try_into().ok()?;
    let address = u64::from(address[0]) | u64::from(address[1]) << 32;
    Some((
        Viewed {
            address,
            desc: resource,
        },
        view,
    ))
}

/// The console's `CreatePlacedShaderResourceView(resource desc, view desc,
/// handle)` (0x230).
pub(crate) extern "system" fn create_placed_srv(
    _device: This,
    resource: *const ResourceDesc,
    desc: *const PlacedViewDesc,
    handle: u64,
) {
    guard((), || {
        let placed = placed(resource, desc);
        let words = views::shader_resource(
            placed.as_ref().map(|(of, _)| of),
            placed.as_ref().map(|(_, view)| view),
        );
        write(handle, words);
    });
}

/// The console's `CreatePlacedUnorderedAccessView(resource desc, view
/// desc, handle)` (0x238).
pub(crate) extern "system" fn create_placed_uav(
    _device: This,
    resource: *const ResourceDesc,
    desc: *const PlacedViewDesc,
    handle: u64,
) {
    guard((), || {
        let placed = placed(resource, desc);
        let words = views::unordered_access(
            placed.as_ref().map(|(of, _)| of),
            placed.as_ref().map(|(_, view)| view),
        );
        write(handle, words);
    });
}

/// `CreateSampler(desc, handle)`.
pub(crate) extern "system" fn create_sampler(_device: This, desc: *const SamplerDesc, handle: u64) {
    guard((), || {
        if let Some(desc) = words(desc) {
            write(handle, views::sampler(&desc));
        }
    });
}

/// The console's `CreateSamplerX(desc, handle)` (0x1e8), 27 words not
/// decoded: a trilinear wrapping sampler.
pub(crate) extern "system" fn create_sampler_x(_device: This, desc: *const [u32; 27], handle: u64) {
    static LOGGED: Once = Once::new();
    guard((), || {
        if desc.is_null() {
            return;
        }
        LOGGED.call_once(|| tracing::warn!("console sampler descriptions are not decoded yet"));
        let mut trilinear: SamplerDesc = [0; 13];
        trilinear[0] = 0x15;
        trilinear[1..4].copy_from_slice(&[1, 1, 1]);
        trilinear[5] = 1;
        trilinear[12] = f32::MAX.to_bits();
        write(handle, views::sampler(&trilinear));
    });
}

/// What a render target or depth view slot holds.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TargetRecord {
    /// [`TARGET_TAG`] or [`DEPTH_TAG`].
    pub(crate) tag: u32,
    /// Whether `desc` was given.
    pub(crate) described: u32,
    /// The resource object (the title holds it while it uses the view).
    pub(crate) resource: u64,
    /// The view description's words (format, dimension, fields).
    pub(crate) desc: [u32; 6],
}

/// A render target view slot.
pub(crate) const TARGET_TAG: u32 = u32::from_le_bytes(*b"vRTV");
/// A depth view slot.
pub(crate) const DEPTH_TAG: u32 = u32::from_le_bytes(*b"vDSV");

const _: () = assert!(size_of::<TargetRecord>() <= TARGET_DESCRIPTOR_BYTES as usize);

/// Writes a target record at `handle`.
fn record(tag: u32, resource: This, desc: *const [u32; 6], handle: u64) {
    let Ok(at) = usize::try_from(handle) else {
        return;
    };
    if at == 0 {
        return;
    }
    let given = words(desc);
    let record = TargetRecord {
        tag,
        described: u32::from(given.is_some()),
        resource: resource.expose_provenance() as u64,
        desc: given.unwrap_or_default(),
    };
    let to: *mut TargetRecord = core::ptr::with_exposed_provenance_mut(at);
    // SAFETY: the handle is a 128-byte slot of a target heap of ours.
    unsafe { to.write_unaligned(record) };
}

/// `CreateRenderTargetView(resource, desc, handle)`.
pub(crate) extern "system" fn create_rtv(
    _device: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    guard((), || record(TARGET_TAG, resource, desc, handle));
}

/// `CreateDepthStencilView(resource, desc, handle)`.
pub(crate) extern "system" fn create_dsv(
    _device: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    guard((), || record(DEPTH_TAG, resource, desc, handle));
}

/// The target record at `handle`, if one is there.
pub(crate) fn target_record(handle: u64) -> Option<TargetRecord> {
    let at = usize::try_from(handle).ok().filter(|&a| a != 0)?;
    let from: *const TargetRecord = core::ptr::with_exposed_provenance(at);
    // SAFETY: the handle is a slot the title passes back from a target
    // heap of ours, 128 bytes.
    let record = unsafe { from.read_unaligned() };
    matches!(record.tag, TARGET_TAG | DEPTH_TAG).then_some(record)
}

/// `CopyDescriptorsSimple(count, dst, src, type)`.
pub(crate) extern "system" fn copy_simple(
    _device: This,
    count: u32,
    dst: u64,
    src: u64,
    kind: u32,
) {
    guard((), || copy_bytes(count, dst, src, kind));
}

/// Copies `count` descriptors of `kind` from `src` to `dst`.
fn copy_bytes(count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind) else {
        return;
    };
    let (Ok(to), Ok(from), Ok(len)) = (
        usize::try_from(dst),
        usize::try_from(src),
        usize::try_from(u64::from(count) * u64::from(step)),
    ) else {
        return;
    };
    if to == 0 || from == 0 || len == 0 {
        return;
    }
    let to: *mut u8 = core::ptr::with_exposed_provenance_mut(to);
    let from: *const u8 = core::ptr::with_exposed_provenance(from);
    // SAFETY: both ranges are descriptor slots of the title's heaps; they
    // may overlap, so the copy is a move.
    unsafe { core::ptr::copy(from, to, len) };
}

/// Ranges of descriptors: `n` starts and sizes (null sizes: one each).
fn range(n: u32, starts: *const u64, sizes: *const u32, at: u32) -> (u64, u32) {
    debug_assert!(at < n, "callers stay inside the ranges");
    let i = at as usize;
    let start_at = starts.wrapping_add(i);
    // SAFETY: the title passes `n` starts, and `n` sizes or null.
    let start = unsafe { start_at.read_unaligned() };
    let size = if sizes.is_null() {
        1
    } else {
        let size_at = sizes.wrapping_add(i);
        // SAFETY: as above.
        unsafe { size_at.read_unaligned() }
    };
    (start, size)
}

/// `CopyDescriptors(dst ranges, dst starts, dst sizes, src ranges, src
/// starts, src sizes, type)`: the sources gathered and scattered to the
/// destinations, in order.
pub(crate) extern "system" fn copy(
    _device: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    guard((), || {
        let Some(step) = increment(kind).map(u64::from) else {
            return;
        };
        if dst_starts.is_null() || src_starts.is_null() {
            return;
        }
        let (mut d, mut to, mut room) = (0, 0, 0);
        for s in 0..src_ranges {
            let (mut from, mut left) = range(src_ranges, src_starts, src_sizes, s);
            while left > 0 {
                while room == 0 {
                    if d == dst_ranges {
                        return;
                    }
                    (to, room) = range(dst_ranges, dst_starts, dst_sizes, d);
                    d += 1;
                }
                let n = left.min(room);
                copy_bytes(n, to, from, kind);
                let bytes = u64::from(n) * step;
                (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
            }
        }
    });
}

/// The heap at `this`.
fn heap<'a>(this: This) -> &'a DescriptorHeapBody {
    // SAFETY: called from heap methods with the live heap the title
    // passes.
    &unsafe { Object::<DescriptorHeapBody>::get(this) }.body
}

extern "system" fn query_interface(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let found = object::is(iid, &HEAP_IIDS).then_some(this);
        object::answer(Kind::DescriptorHeap, iid, found, out)
    })
}

extern "system" fn get_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || answer_device(&heap(this).device, iid, out))
}

/// `GetDesc()`, through the caller's room `out`.
extern "system" fn get_desc(this: This, out: *mut HeapDesc) -> *mut HeapDesc {
    guard(out, || {
        // SAFETY: the caller passes room for the value, or null.
        if let Some(out) = unsafe { out.as_mut() } {
            *out = heap(this).desc;
        }
        out
    })
}

/// The first descriptor's handle, the same for the CPU and the GPU.
extern "system" fn start(this: This) -> u64 {
    guard(0, || heap(this).start)
}

/// The heap's table: `IUnknown` 0-2, `ID3D12Object` 3-6,
/// `ID3D12DeviceChild` 7, then the heap's three.
static FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::DescriptorHeap as usize }>();
    f[0] = query_interface as *const ();
    f[2] = object::release::<DescriptorHeapBody> as *const ();
    f[7] = get_device as *const (); // 0x38
    f[8] = get_desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
#[path = "descriptor_heap_tests.rs"]
mod tests;
