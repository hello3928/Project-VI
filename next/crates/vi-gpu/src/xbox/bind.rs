//! The per-draw binding (`next/docs/shader-abi.md`, "Bindings"): what a
//! draw or dispatch binds for its pipeline's translated programs, from the
//! list's root arguments and descriptor heaps.
//!
//! For each program, in order:
//! 1. its user data is assembled from the bind point's root arguments
//!    ([`crate::binding::user_data::assemble`]);
//! 2. each view and sampler it declares is referenced in the device's
//!    caches at its title index (the table base in its user data, plus its
//!    index), which writes its host slot into the heap's slot table; a
//!    view not yet made is made here, with no cache lock held;
//! 3. its user data is bound: root constants for compute, a root CBV in
//!    the user-data ring for the other stages.
//!
//! Then the slot tables of the list's two heaps, the page table and the
//! host constants. A table the list has no heap for is bound to the page
//! table's buffer (any valid address; a program that declares it reads
//! it makes the draw skip instead). A draw whose binding fails is
//! skipped and counted by the caller, never recorded half bound.
//!
//! The host heaps are set once per recording, before the first root
//! signature, as D3D12 requires.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    ID3D12DescriptorHeap, ID3D12GraphicsCommandList,
};

use crate::binding::interface::{HostConstant, Interface, MAX_USER_DATA};
use crate::binding::user_data::{Heaps, RootArgs, assemble};
use crate::binding::{HOST_CONSTANT_DWORDS, StageSet};
use crate::descriptor::{
    Access, CacheKind, HostSlot, SamplerRef, TitleHeapId, ViewMaker, ViewRef, ViewWords,
    write_sampler,
};
use crate::error::{GpuError, Result};
use crate::submit::Recording;
use crate::xbox::descriptor_heap::{self, TitleHeap};
use crate::xbox::gpu::Gpu;
use crate::xbox::list_commands::DrawState;
use crate::xbox::pipeline_build::Build;
use crate::xbox::textures::TextureStates;
use crate::xbox::view_maker::TitleViews;

/// `b0`'s dwords, as D3D12 counts them.
const USER_DATA_DWORDS: u32 = 32;
const _: () = assert!(USER_DATA_DWORDS as usize == MAX_USER_DATA);

/// Why a draw was not bound.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum Unbound {
    /// A program reads a table the list has no heap for.
    #[error("a program reads the {0} slot table and the list set no such heap")]
    NoHeap(&'static str),
    /// The pipeline's stage set has no user data for a program's stage.
    #[error("a program of a stage its pipeline's root signature has no user data for")]
    NoStage,
    /// A host call or a pool failed.
    #[error("{0}")]
    Host(#[from] GpuError),
}

/// The per-draw values the host passes in `b1, space1`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DrawValues {
    /// The first vertex, or base vertex of an indexed draw.
    pub(crate) vertex_base: u32,
    /// The first instance.
    pub(crate) instance_base: u32,
}

/// The list's two title heaps, as the binding needs them.
#[derive(Clone, Copy, Debug, Default)]
struct ListHeaps {
    views: Option<TitleHeap>,
    samplers: Option<TitleHeap>,
}

impl ListHeaps {
    fn spans(&self) -> Heaps {
        Heaps {
            views: self.views.map(|h| h.span),
            samplers: self.samplers.map(|h| h.span),
        }
    }
}

/// Binds `build`'s programs on the open list of `recording` for one draw
/// or dispatch, from `draw`'s root arguments and heaps.
pub(crate) fn bind(
    gpu: &Gpu,
    recording: &Recording,
    draw: &mut DrawState,
    build: &Build,
    values: DrawValues,
) -> core::result::Result<(), Unbound> {
    let set = build.stage_set();
    let list = recording.list();
    let heaps = list_heaps(draw);
    if !draw.host_heaps_set {
        set_host_heaps(gpu, list);
        draw.host_heaps_set = true;
    }
    if draw.bound_set != Some(set) {
        set_root_signature(gpu, list, set);
        draw.bound_set = Some(set);
    }
    for interface in build.interfaces() {
        let args = if set == StageSet::Compute {
            &draw.compute_args
        } else {
            &draw.graphics_args
        };
        let uses = Uses {
            list,
            epoch: recording.epoch(),
            textures: &mut draw.textures,
        };
        let data = program_data(gpu, uses, interface, args, heaps)?;
        bind_user_data(gpu, recording, draw, set, interface, &data)?;
    }
    bind_tables(gpu, list, set, build, heaps)?;
    bind_host_constants(gpu, list, set, values);
    Ok(())
}

/// The title heaps the list has set.
fn list_heaps(draw: &DrawState) -> ListHeaps {
    let mut heaps = ListHeaps::default();
    for held in draw.heaps.iter().flatten() {
        // SAFETY: the list holds the descriptor heaps it set.
        let Some(heap) = (unsafe { descriptor_heap::title_heap(held.this()) }) else {
            continue;
        };
        match heap.kind {
            CacheKind::Views => heaps.views = Some(heap),
            CacheKind::Samplers => heaps.samplers = Some(heap),
        }
    }
    heaps
}

/// Sets the device's two host heaps on `list`.
fn set_host_heaps(gpu: &Gpu, list: &ID3D12GraphicsCommandList) {
    let heaps: [Option<ID3D12DescriptorHeap>; 2] = [
        Some(gpu.host_heap(CacheKind::Views).clone()),
        Some(gpu.host_heap(CacheKind::Samplers).clone()),
    ];
    // SAFETY: sets two live shader-visible heaps, one of each type.
    unsafe { list.SetDescriptorHeaps(&heaps) };
}

/// Sets `set`'s root signature on `list`.
fn set_root_signature(gpu: &Gpu, list: &ID3D12GraphicsCommandList, set: StageSet) {
    let root = gpu.roots().get(set);
    if set == StageSet::Compute {
        // SAFETY: binds a live root signature on an open list.
        unsafe { list.SetComputeRootSignature(root) };
    } else {
        // SAFETY: as above.
        unsafe { list.SetGraphicsRootSignature(root) };
    }
}

/// Where a draw's views are used: its list, the list's epoch and the
/// states it put textures in.
struct Uses<'a> {
    list: &'a ID3D12GraphicsCommandList,
    epoch: u64,
    textures: &'a mut TextureStates,
}

impl Uses<'_> {
    /// Moves the texture view `slot` shows, if it shows one, to the state
    /// `access` needs.
    fn texture(&mut self, gpu: &Gpu, slot: HostSlot, access: Access) {
        let Some(id) = gpu.cache(CacheKind::Views).slot_resource(slot) else {
            return;
        };
        let Some(texture) = gpu.resources().texture_by_id(id) else {
            return;
        };
        let state = match access {
            Access::Read => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
            Access::Write => {
                texture.mark_gpu_written();
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS
            }
        };
        let required = self
            .textures
            .require(gpu, self.list, self.epoch, &texture, state);
        if let Err(error) = required {
            gpu.note_unmade(&error);
        }
    }
}

/// `interface`'s user data, with every view and sampler it declares
/// referenced for the recording of `uses`.
fn program_data(
    gpu: &Gpu,
    mut uses: Uses<'_>,
    interface: &Interface,
    args: &RootArgs,
    heaps: ListHeaps,
) -> core::result::Result<[u32; MAX_USER_DATA], Unbound> {
    let epoch = uses.epoch;
    let (data, missed) = assemble(interface, args, heaps.spans());
    if missed.unset + missed.outside > 0 {
        gpu.note_unresolved(missed.unset + missed.outside);
    }
    let base = |dword: u8| data.get(usize::from(dword)).copied().unwrap_or(0);
    for view in &interface.views {
        let heap = heaps.views.ok_or(Unbound::NoHeap("view"))?;
        let index = base(view.table_dword).wrapping_add(view.index);
        let access = if view.writes {
            Access::Write
        } else {
            Access::Read
        };
        match reference_view(gpu, heap, index, access, epoch) {
            Ok(slot) => uses.texture(gpu, slot, access),
            Err(error) => gpu.note_unmade(&error),
        }
    }
    for sampler in &interface.samplers {
        let heap = heaps.samplers.ok_or(Unbound::NoHeap("sampler"))?;
        let index = base(sampler.table_dword).wrapping_add(sampler.index);
        if let Err(error) = reference_sampler(gpu, heap, index, epoch) {
            gpu.note_unmade(&error);
        }
    }
    Ok(data)
}

/// The host slot of view `index` of title heap `heap`, made if need be.
fn reference_view(
    gpu: &Gpu,
    heap: TitleHeap,
    index: u32,
    access: Access,
    epoch: u64,
) -> Result<HostSlot> {
    let id = heap.cached;
    let words: ViewWords = heap.view_words(index)?;
    let begun = gpu
        .cache(CacheKind::Views)
        .begin_view(id, index, &words, access, epoch)?;
    let (claim, view, dest) = match begun {
        ViewRef::Hit(slot) => return Ok(slot),
        ViewRef::Make { claim, view, dest } => (claim, view, dest),
    };
    let made = TitleViews::new(gpu, access).make_view(gpu.device(), &view, dest);
    let mut cache = gpu.cache(CacheKind::Views);
    match made {
        Ok(resource) => cache.finish(&claim, resource, epoch),
        Err(error) => {
            cache.abandon(&claim);
            Err(error)
        }
    }
}

/// The host slot of sampler `index` of title heap `heap`, made if need be.
fn reference_sampler(gpu: &Gpu, heap: TitleHeap, index: u32, epoch: u64) -> Result<HostSlot> {
    let id: TitleHeapId = heap.cached;
    let words = heap.sampler_words(index)?;
    let begun = gpu
        .cache(CacheKind::Samplers)
        .begin_sampler(id, index, &words, epoch)?;
    match begun {
        SamplerRef::Hit(slot) => Ok(slot),
        SamplerRef::Make { claim, sampler, at } => {
            write_sampler(gpu.device(), &sampler, at);
            gpu.cache(CacheKind::Samplers).finish(&claim, None, epoch)
        }
    }
}

/// Binds one program's user data.
fn bind_user_data(
    gpu: &Gpu,
    recording: &Recording,
    draw: &mut DrawState,
    set: StageSet,
    interface: &Interface,
    data: &[u32; MAX_USER_DATA],
) -> core::result::Result<(), Unbound> {
    let parameter = set.user_data(interface.stage).ok_or(Unbound::NoStage)?;
    let list = recording.list();
    if set == StageSet::Compute {
        // SAFETY: root constants of the bound root signature, from a live
        // array of their size.
        unsafe {
            list.SetComputeRoot32BitConstants(parameter, USER_DATA_DWORDS, data.as_ptr().cast(), 0);
        }
        return Ok(());
    }
    let retired = gpu.pool().retired_epoch();
    let address = gpu
        .ring()
        .push(&mut draw.cursor, recording.epoch(), retired, data)?;
    // SAFETY: a root CBV of the bound root signature at an address in the
    // live ring, kept until this recording retires.
    unsafe { list.SetGraphicsRootConstantBufferView(parameter, address) };
    Ok(())
}

/// Binds the slot tables and the page table.
fn bind_tables(
    gpu: &Gpu,
    list: &ID3D12GraphicsCommandList,
    set: StageSet,
    build: &Build,
    heaps: ListHeaps,
) -> core::result::Result<(), Unbound> {
    let page_table = gpu.page_table().gpu_address();
    let table = |heap: Option<TitleHeap>, kind: CacheKind| {
        heap.and_then(|h| gpu.cache(kind).table_address(h.cached))
    };
    let views = table(heaps.views, CacheKind::Views);
    let samplers = table(heaps.samplers, CacheKind::Samplers);
    if views.is_none() && build.interfaces().any(|i| i.view_slots) {
        return Err(Unbound::NoHeap("view"));
    }
    if samplers.is_none() && build.interfaces().any(|i| i.sampler_slots) {
        return Err(Unbound::NoHeap("sampler"));
    }
    let layout = set.layout();
    let bindings = [
        (layout.view_slots, views.unwrap_or(page_table)),
        (layout.sampler_slots, samplers.unwrap_or(page_table)),
        (layout.page_table, page_table),
    ];
    for (parameter, address) in bindings {
        if set == StageSet::Compute {
            // SAFETY: a root SRV of the bound root signature at a live
            // buffer's address.
            unsafe { list.SetComputeRootShaderResourceView(parameter, address) };
        } else {
            // SAFETY: as above.
            unsafe { list.SetGraphicsRootShaderResourceView(parameter, address) };
        }
    }
    Ok(())
}

/// Binds the host constants.
fn bind_host_constants(
    gpu: &Gpu,
    list: &ID3D12GraphicsCommandList,
    set: StageSet,
    values: DrawValues,
) {
    let base = gpu.page_table().base().unwrap_or(0);
    let mut constants = [0u32; HOST_CONSTANT_DWORDS];
    constants[HostConstant::PageBaseLow as usize] = u32::try_from(base & 0xffff_ffff).unwrap_or(0);
    constants[HostConstant::PageBaseHigh as usize] = u32::try_from(base >> 32).unwrap_or(0);
    constants[HostConstant::VertexBase as usize] = values.vertex_base;
    constants[HostConstant::InstanceBase as usize] = values.instance_base;
    let parameter = set.layout().host_constants;
    let count = u32::try_from(HOST_CONSTANT_DWORDS).unwrap_or(0);
    if set == StageSet::Compute {
        // SAFETY: root constants of the bound root signature from a live
        // array of their size.
        unsafe {
            list.SetComputeRoot32BitConstants(parameter, count, constants.as_ptr().cast(), 0);
        };
    } else {
        // SAFETY: as above.
        unsafe {
            list.SetGraphicsRoot32BitConstants(parameter, count, constants.as_ptr().cast(), 0);
        };
    }
}

#[cfg(test)]
#[path = "bind_tests.rs"]
mod tests;
