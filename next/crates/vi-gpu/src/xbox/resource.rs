//! D3D12.X heaps and resources: title memory with a description.
//!
//! **The console's contract.** CPU and GPU share one memory, so a
//! resource's GPU address is the CPU address of its memory, and `Map`
//! hands out that address. `CreateHeap` makes memory that
//! `CreatePlacedResource` places resources in (several may alias);
//! `CreateCommittedResource` (and its console form at 0x260, whose
//! description adds compression options, and `CreateCommittedResource3`)
//! makes a resource with memory of its own; the console's method at 0x428
//! makes one at an address the title mapped itself. A resource's memory is
//! its console layout ([`crate::xbox::layout`]). Methods that return a
//! structure take the caller's room for it first and return it
//! (`GetResourceAllocationInfo`, `GetCustomHeapProperties`), as the old
//! runtime found them (`crates/pvi-gpu/src/resource.rs`).
//!
//! **What we do.** Heaps take their memory from `XMemAllocDefault` and
//! committed resources from `XMemAlloc`, through the title's allocation
//! hooks (Grand Theft Auto VI places its back buffers in memory of its own
//! and checks that they fill it), all of it console memory on `vi-memory`'s
//! sections. A resource holds what its memory lives in: its allocation, a
//! reference to its heap, or nothing for a title address. Every resource is
//! in the device's table ([`crate::xbox::resources`]) with its host home,
//! made with it: a buffer's is its own memory opened as a heap
//! (`crate::section`), or a copy where that cannot be. The table keeps
//! the home for the GPU after the title releases the resource. The heap
//! properties and
//! initial state are kept for queries; console memory has no heap types.
//!
//! **Unknown.** The console's compression options and protected sessions
//! are ignored. A resource at a title address is trusted to lie in memory
//! the title keeps mapped while it uses the resource.

use core::ffi::c_void;

use windows::Win32::Graphics::Direct3D12::{
    ID3D12DeviceChild, ID3D12Heap, ID3D12Object, ID3D12Pageable, ID3D12Resource,
};
use windows::core::{GUID, Interface};

use crate::buffer::BufferHome;
use crate::xbox::device::{DeviceRef, answer_device};
use crate::xbox::hle::{Allocator, TitleAllocation};
use crate::xbox::layout::{self, BUFFER, Footprint, KIB_64, ResourceDesc};
use crate::xbox::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, E_UNEXPECTED, Held, Hresult, Kind, Object, S_FALSE, S_OK,
    Table, This, guard,
};
use crate::xbox::resources::{Home, ResourceKey, Shape};
use crate::xbox::textures;

/// Every interface a heap answers to.
const HEAP_IIDS: [GUID; 4] = [
    ID3D12Heap::IID,
    ID3D12Pageable::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

/// Every interface a resource answers to.
const RESOURCE_IIDS: [GUID; 4] = [
    ID3D12Resource::IID,
    ID3D12Pageable::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

/// Heap properties, laid out as D3D12's.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

/// A heap description, laid out as D3D12's.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

/// What `GetResourceAllocationInfo` returns.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);

/// A heap's body.
#[repr(C)]
pub(crate) struct HeapBody {
    desc: HeapDesc,
    /// Its memory: taken out only to be freed with the heap.
    memory: Option<TitleAllocation>,
    device: DeviceRef,
}

impl HeapBody {
    /// Its memory's first byte's address.
    fn memory_address(&self) -> u64 {
        self.memory.as_ref().map_or(0, TitleAllocation::address)
    }

    /// Its memory's bytes.
    fn memory_bytes(&self) -> u64 {
        self.memory.as_ref().map_or(0, TitleAllocation::bytes)
    }
}

impl Drop for HeapBody {
    fn drop(&mut self) {
        // Buffers placed in it may have left a host heap open on its
        // memory for the GPU: the free waits for that heap.
        if let Some(memory) = self.memory.take() {
            self.device.gpu().free_title_memory(memory);
        }
    }
}

/// What a resource's memory lives in, held for its release.
#[derive(Debug)]
#[expect(
    dead_code,
    reason = "each variant is held only to be dropped with the resource"
)]
enum Backing {
    /// Its own allocation.
    Committed(TitleAllocation),
    /// A heap it holds a reference to.
    Placed(Held),
    /// Memory the title mapped itself.
    Address,
}

/// A resource's body.
#[repr(C)]
pub(crate) struct ResourceBody {
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    address: u64,
    key: ResourceKey,
    backing: Backing,
    device: DeviceRef,
}

impl ResourceBody {
    /// Its first byte's address, CPU and GPU alike.
    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    /// Its description.
    pub(crate) fn desc(&self) -> &ResourceDesc {
        &self.desc
    }

    /// Its name in the device's table.
    pub(crate) fn key(&self) -> ResourceKey {
        self.key
    }

    /// The device it belongs to.
    pub(crate) fn device(&self) -> &DeviceRef {
        &self.device
    }
}

impl Drop for ResourceBody {
    fn drop(&mut self) {
        let gpu = self.device.gpu();
        let epoch = gpu.pool().epoch();
        gpu.forget_resource(self.key, epoch);
        // Its home, now kept for the GPU, may hold a host heap open on its
        // memory: the free waits for that heap.
        if let Backing::Committed(memory) = core::mem::replace(&mut self.backing, Backing::Address)
        {
            gpu.free_title_memory(memory);
        }
    }
}

/// The resource at `this`.
///
/// # Safety
/// `this` is a live resource of ours.
pub(crate) unsafe fn resource<'a>(this: This) -> &'a ResourceBody {
    // SAFETY: promised by the caller.
    &unsafe { Object::<ResourceBody>::get(this) }.body
}

/// `CreateHeap(desc, iid, out)`.
pub(crate) extern "system" fn create_heap(
    device: This,
    desc: *const HeapDesc,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(&desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        if device.is_null() || (desc.alignment != 0 && !desc.alignment.is_power_of_two()) {
            return E_INVALIDARG;
        }
        if !object::is(iid, &HEAP_IIDS) {
            return object::answer(Kind::Heap, iid, None, out);
        }
        if out.is_null() {
            return S_FALSE;
        }
        let bytes = desc.size.next_multiple_of(KIB_64);
        let alignment = desc.alignment.max(KIB_64);
        let Some(memory) = TitleAllocation::new(Allocator::System, bytes, alignment) else {
            tracing::warn!(?desc, "no title memory for a heap");
            return E_OUTOFMEMORY;
        };
        tracing::debug!(size = desc.size, flags = desc.flags, "heap");
        let body = HeapBody {
            desc,
            memory: Some(memory),
            device: DeviceRef::new(device),
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(Object::hand_out(&HEAP_FUNCTIONS, body)) };
        S_OK
    })
}

/// What a new resource is made of.
struct Made {
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    address: u64,
    footprint: Footprint,
    backing: Backing,
}

/// Hands out a resource made of `made` on `device`.
fn hand_out(device: This, made: Made, iid: *const GUID, out: *mut This) -> Hresult {
    if !object::is(iid, &RESOURCE_IIDS) {
        return object::answer(Kind::Resource, iid, None, out);
    }
    if out.is_null() {
        return S_FALSE;
    }
    let device = DeviceRef::new(device);
    let gpu = device.gpu();
    let (shape, home) = if made.desc.dimension == BUFFER {
        let home = gpu.make_buffer_home(made.address, made.footprint.size);
        (Shape::Buffer, home.map(Home::Buffer))
    } else {
        let home = textures::make_home(gpu, &made.desc, made.address, &made.footprint);
        (Shape::Texture, home.map(Home::Texture))
    };
    let added = gpu
        .resources()
        .add(made.address, made.footprint.size, shape, home.clone());
    let key = match added {
        Ok(key) => key,
        Err(error) => {
            match &home {
                Some(Home::Buffer(BufferHome::Section { buffer, .. })) => {
                    gpu.release_section(buffer, gpu.pool().epoch());
                }
                Some(Home::Buffer(BufferHome::Paged(paged))) => {
                    gpu.release_paged(paged, gpu.pool().epoch());
                }
                _ => {}
            }
            tracing::warn!(%error, "no room for a resource");
            return E_OUTOFMEMORY;
        }
    };
    if let Some(Home::Buffer(BufferHome::Paged(paged))) = &home {
        paged.set_key(key);
    }
    let body = ResourceBody {
        desc: made.desc,
        heap: made.heap,
        heap_flags: made.heap_flags,
        address: made.address,
        key,
        backing: made.backing,
        device,
    };
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(Object::hand_out(&RESOURCE_FUNCTIONS, body)) };
    S_OK
}

/// `CreateCommittedResource(heap, flags, desc, state, clear, iid, out)`.
pub(crate) extern "system" fn create_committed(
    device: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let heap = unsafe { heap.as_ref() };
        // SAFETY: as above.
        let desc = unsafe { desc.as_ref() };
        let (Some(&heap), Some(&desc)) = (heap, desc) else {
            return E_INVALIDARG;
        };
        let Some(footprint) = layout::footprint(&desc).filter(|_| !device.is_null()) else {
            tracing::warn!(?desc, "no size for this resource");
            return E_INVALIDARG;
        };
        let Some(memory) =
            TitleAllocation::new(Allocator::Title, footprint.size, footprint.alignment)
        else {
            tracing::warn!(size = footprint.size, "no title memory for a resource");
            return E_OUTOFMEMORY;
        };
        let made = Made {
            desc,
            heap,
            heap_flags,
            address: memory.address(),
            footprint,
            backing: Backing::Committed(memory),
        };
        hand_out(device, made, iid, out)
    })
}

/// `CreateCommittedResource3(heap, flags, desc, layout, clear, protected,
/// castable count, castable formats, iid, out)`.
pub(crate) extern "system" fn create_committed3(
    device: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    create_committed(device, heap, heap_flags, desc, 0, clear, iid, out)
}

/// `CreatePlacedResource(heap, offset, desc, state, clear, iid, out)`.
pub(crate) extern "system" fn create_placed(
    device: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(&desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        if device.is_null() || heap.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: the title passes one of our live heaps.
        let h = &unsafe { Object::<HeapBody>::get(heap) }.body;
        let fits = |f: &Footprint| {
            offset.is_multiple_of(f.alignment)
                && offset
                    .checked_add(f.size)
                    .is_some_and(|end| end <= h.memory_bytes())
        };
        let Some(footprint) = layout::footprint(&desc).filter(fits) else {
            tracing::warn!(
                ?desc,
                offset,
                heap = h.desc.size,
                "placed resource does not fit"
            );
            return E_INVALIDARG;
        };
        let made = Made {
            desc,
            heap: h.desc.properties,
            heap_flags: h.desc.flags,
            address: h.memory_address() + offset,
            footprint,
            backing: Backing::Placed(Held::new(heap)),
        };
        hand_out(device, made, iid, out)
    })
}

/// The console's resource at a title address `(address, desc, layout,
/// clear, iid, out)` (0x428).
pub(crate) extern "system" fn create_at_address(
    device: This,
    address: u64,
    desc: *const ResourceDesc,
    _layout: u32,
    _clear: *const c_void,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(&desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        let Some(footprint) = layout::footprint(&desc) else {
            return E_INVALIDARG;
        };
        if device.is_null() || address == 0 || address.checked_add(footprint.size).is_none() {
            return E_INVALIDARG;
        }
        let made = Made {
            desc,
            heap: HeapProperties {
                kind: 1,
                creation_nodes: 1,
                visible_nodes: 1,
                ..HeapProperties::default()
            },
            heap_flags: 0,
            address,
            footprint,
            backing: Backing::Address,
        };
        hand_out(device, made, iid, out)
    })
}

/// `GetResourceAllocationInfo(visible, count, descs)`: the resources
/// placed one after another, through the caller's room `out`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _device: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    guard(out, || {
        let descs = match usize::try_from(count) {
            Ok(n) if n > 0 && !descs.is_null() => {
                // SAFETY: the title passes `count` descriptions.
                unsafe { core::slice::from_raw_parts(descs, n) }
            }
            _ => &[],
        };
        let info = placed_one_after_another(descs);
        if !out.is_null() {
            // SAFETY: checked non-null; the caller passes room for one.
            unsafe { out.write(info) };
        }
        out
    })
}

/// `D3D12_RESOURCE_DESC1`: the plain description, then the sampler
/// feedback mip region (not needed: no feedback maps are made).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ResourceDesc1 {
    pub(crate) desc: ResourceDesc,
    feedback_region: [u32; 3],
}

const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in a placement (`D3D12_RESOURCE_ALLOCATION_INFO1`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// `GetResourceAllocationInfo2(visible, count, descs, each)` (0x360):
/// [`allocation_info`] of the newer descriptions, also writing where
/// each resource goes into `each` (when not null).
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _device: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    guard(out, || {
        let descs = match usize::try_from(count) {
            Ok(n) if n > 0 && !descs.is_null() => {
                // SAFETY: the title passes `count` descriptions.
                unsafe { core::slice::from_raw_parts(descs, n) }
            }
            _ => &[],
        };
        let info = placed_in_order(descs.iter().map(|d| &d.desc), |at, one| {
            if !each.is_null() {
                // SAFETY: the title passes room for `count` placements,
                // and `at` is below it.
                unsafe { each.wrapping_add(at).write_unaligned(one) };
            }
        });
        if !out.is_null() {
            // SAFETY: checked non-null; the caller passes room for one.
            unsafe { out.write(info) };
        }
        out
    })
}

/// The size and alignment of `descs` placed in order; D3D12's
/// `u64::MAX` size for one without a size.
fn placed_one_after_another(descs: &[ResourceDesc]) -> AllocationInfo {
    placed_in_order(descs.iter(), |_, _| {})
}

/// The size and alignment of `descs` placed in order, telling `each`
/// where each goes; D3D12's `u64::MAX` size (and offsets from the first
/// without a size on) when one has no size.
fn placed_in_order<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut info = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    let mut failed = false;
    for (at, desc) in descs.enumerate() {
        let placed = layout::footprint(desc).filter(|_| !failed).and_then(|f| {
            let offset = info.size.checked_next_multiple_of(f.alignment)?;
            Some((f, offset, offset.checked_add(f.size)?))
        });
        let Some((f, offset, end)) = placed else {
            failed = true;
            each(
                at,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            continue;
        };
        each(
            at,
            AllocationInfo1 {
                offset,
                alignment: f.alignment,
                size: f.size,
            },
        );
        info = AllocationInfo {
            size: end,
            alignment: info.alignment.max(f.alignment),
        };
    }
    if failed {
        return AllocationInfo {
            size: u64::MAX,
            alignment: 0,
        };
    }
    info
}

/// `GetCustomHeapProperties(nodes, type)`: CPU-visible heaps are
/// write-back system memory, the GPU's not CPU-visible, through `out`.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _device: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    guard(out, || {
        let nodes = nodes.max(1);
        let cpu_pages = match kind {
            1 => NOT_AVAILABLE,
            2 | 3 => WRITE_BACK,
            _ => 0,
        };
        let properties = HeapProperties {
            kind: CUSTOM,
            cpu_pages,
            pool: if cpu_pages == 0 { 0 } else { L0 },
            creation_nodes: nodes,
            visible_nodes: nodes,
        };
        // SAFETY: the caller passes room for the value, or null.
        if let Some(out) = unsafe { out.as_mut() } {
            *out = properties;
        }
        out
    })
}

extern "system" fn heap_query(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        object::answer(
            Kind::Heap,
            iid,
            object::is(iid, &HEAP_IIDS).then_some(this),
            out,
        )
    })
}

extern "system" fn heap_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes one of our live heaps.
        let heap = unsafe { Object::<HeapBody>::get(this) };
        answer_device(&heap.body.device, iid, out)
    })
}

/// `GetDesc()`, through the caller's room `out`.
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) -> *mut HeapDesc {
    guard(out, || {
        // SAFETY: the title passes one of our live heaps.
        let heap = unsafe { Object::<HeapBody>::get(this) };
        // SAFETY: the caller passes room for the value, or null.
        if let Some(out) = unsafe { out.as_mut() } {
            *out = heap.body.desc;
        }
        out
    })
}

extern "system" fn resource_query(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let found = object::is(iid, &RESOURCE_IIDS).then_some(this);
        object::answer(Kind::Resource, iid, found, out)
    })
}

extern "system" fn resource_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes one of our live resources.
        let r = unsafe { resource(this) };
        answer_device(&r.device, iid, out)
    })
}

/// `Map(subresource, read, out)`: the memory's own address.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut u64) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes one of our live resources.
        let address = unsafe { resource(this) }.address;
        // SAFETY: the title passes room for a pointer, or null.
        if let Some(out) = unsafe { out.as_mut() } {
            *out = address;
        }
        S_OK
    })
}

/// `Unmap`: the memory stays where it is.
extern "system" fn unmap(_this: This, _sub: u32, _written: *const c_void) {}

/// `GetDesc()`, through the caller's room `out`.
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) -> *mut ResourceDesc {
    guard(out, || {
        // SAFETY: the title passes one of our live resources; the caller
        // passes room for the value, or null.
        if let Some(room) = unsafe { out.as_mut() } {
            // SAFETY: as above.
            *room = unsafe { resource(this) }.desc;
        }
        out
    })
}

/// `GetGPUVirtualAddress`: the CPU address, as on the console.
extern "system" fn gpu_address(this: This) -> u64 {
    // SAFETY: the title passes one of our live resources.
    guard(0, || unsafe { resource(this) }.address)
}

/// `GetHeapProperties(properties, flags)`.
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes one of our live resources.
        let r = unsafe { resource(this) };
        // SAFETY: the title passes room for each value, or null.
        if let Some(out) = unsafe { properties.as_mut() } {
            *out = r.heap;
        }
        // SAFETY: as above.
        if let Some(out) = unsafe { flags.as_mut() } {
            *out = r.heap_flags;
        }
        S_OK
    })
}

/// The heap's table: `IUnknown` 0-2, `ID3D12Object` 3-6,
/// `ID3D12DeviceChild` 7, `GetDesc` 8.
static HEAP_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Heap as usize }>();
    f[0] = heap_query as *const ();
    f[2] = object::release::<HeapBody> as *const ();
    f[7] = heap_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// The resource's table: `IUnknown` 0-2, `ID3D12Object` 3-6,
/// `ID3D12DeviceChild` 7, then `ID3D12Resource`'s.
static RESOURCE_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Resource as usize }>();
    f[0] = resource_query as *const ();
    f[2] = object::release::<ResourceBody> as *const ();
    f[7] = resource_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
#[path = "resource_tests.rs"]
pub(crate) mod tests;
