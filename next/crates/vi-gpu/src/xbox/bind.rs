//! The per-draw binding (`next/docs/shader-abi.md`, "Bindings"): what a
//! draw or dispatch binds for its pipeline's translated programs, from the
//! list's root arguments and descriptor heaps.
//!
//! For each program, in order:
//! 1. its user data is assembled from the bind point's root arguments
//!    ([`crate::binding::user_data::assemble`]);
//! 2. each view and sampler it declares at a fixed index is referenced in
//!    the device's caches at its title index (the table base in its user
//!    data, plus its index), which writes its host slot into the heap's
//!    slot table and its stride into the view-stride table; a view not yet
//!    made is made here, with no cache lock held. Raw buffer views are
//!    unordered access views, read or written; typed buffer views are of
//!    the descriptor's format, unordered access views in a program that
//!    writes one (its interface marks them written). A buffer a view shows
//!    whose home is a copy (`crate::buffer`) is noted for the list, which
//!    copies it in when it is submitted, as it does a vertex buffer's; a
//!    texture is moved to the state the view needs. A sampler table read
//!    at computed indices is made whole, from its base to the heap's end
//!    (at most [`MAX_COMPUTED_SAMPLERS`]), once per recording
//!    ([`SamplerTables`]): sampler heaps are small, and a sampler the
//!    program reads unmade would sample zeros. Views read at computed
//!    indices are not made here: the program reads what the slot table
//!    holds (zeros for a view no draw made), counted;
//! 3. its user data is bound: root constants for compute, a root CBV in
//!    the user-data ring for the other stages;
//! 4. its host constants: the page table's base, the draw's first vertex
//!    and instance, and in dwords 4-7 its own (the host slot of a sampler
//!    its code fixes, the title address of a heap, the base vertex the
//!    console passes a vertex program).
//!
//! A vertex program that fetches its own vertices reads in user-data
//! dwords 0 and 1 the address of the draw's vertex buffer table, as the
//! console passes it: the table is written from the buffers the list set
//! (`crate::xbox::vertex_tables`), once a recording until they change; a
//! draw with no memory for it is skipped. Its base vertex is one of its
//! own host constants, which an indirect draw sets per record
//! (`crate::xbox::indirect_draws`).
//!
//! Then the slot tables of the list's two heaps (the view heap's two: its
//! shader resource views, and its unordered access views in the
//! written-view slot table), the page table and the view-stride table,
//! and each translated stage's fixed-sampler table
//! (made the first time its program draws, kept by the program after:
//! `crate::xbox::fixed_samplers`). A table the list has no heap for, or a
//! stage that fixes no samplers there, is bound to the page table's buffer
//! (any valid address; a program that declares a table it cannot have
//! makes the draw skip instead). A draw whose binding fails is skipped and
//! counted by the caller, never recorded half bound.
//!
//! The host heaps are set once per recording, before the first root
//! signature, as D3D12 requires.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    ID3D12DescriptorHeap, ID3D12GraphicsCommandList,
};

use crate::binding::interface::{
    HostConstant, Interface, MAX_USER_DATA, UserSource, ViewKind, host_stage,
};
use crate::binding::user_data::{DrawInputs, Heaps, RootArgs, assemble};
use crate::binding::vertex_table::MAX_TABLE_BYTES;
use crate::binding::{HOST_CONSTANT_DWORDS, StageSet};
use crate::descriptor::{
    Access, CacheKind, HostSlot, SamplerRef, TitleHeapId, ViewMaker, ViewRef, ViewWords,
    write_sampler,
};
use crate::error::{GpuError, Result};
use crate::submit::{Recording, Stamp};
use crate::xbox::descriptor_heap::{self, TitleHeap};
use crate::xbox::fixed_samplers::{fixed_sampler, fixed_table};
use crate::xbox::gpu::Gpu;
use crate::xbox::list_commands::DrawState;
use crate::xbox::pipeline_build::Build;
use crate::xbox::present_trace::{DrawViews, Tex};
use crate::xbox::resources::ResourceKey;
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
    /// A vertex program reads the vertex buffer table, and there is no
    /// memory to write it in.
    #[error("a vertex program reads the vertex buffer table, and no table memory is made")]
    NoVertexTables,
    /// A host call or a pool failed.
    #[error("{0}")]
    Host(#[from] GpuError),
}

/// The per-draw values the host passes in `b1, space1`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DrawValues {
    /// The first vertex, or base vertex of an indexed draw.
    pub(crate) vertex_base: u32,
    /// What the console passes a vertex program as its base vertex (user
    /// data 2, a host constant of the program's), which the program adds
    /// to its vertex index: an indexed draw's base vertex, a non-indexed
    /// draw's first vertex.
    pub(crate) base_vertex: u32,
    /// The first instance.
    pub(crate) instance_base: u32,
    /// A direct dispatch's group counts, for the present trace (0 for
    /// anything else).
    pub(crate) groups: [u32; 3],
}

/// The list's two title heaps, as the binding needs them.
#[derive(Clone, Debug, Default)]
struct ListHeaps {
    views: Option<TitleHeap>,
    samplers: Option<TitleHeap>,
}

impl ListHeaps {
    fn spans(&self) -> Heaps {
        Heaps {
            views: self.views.as_ref().map(|h| h.span),
            samplers: self.samplers.as_ref().map(|h| h.span),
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
    let inputs = DrawInputs {
        vertex_table: vertex_table(gpu, recording, draw, build)?,
    };
    let mut copied = CopiedViews::default();
    for interface in build.interfaces() {
        let args = if set == StageSet::Compute {
            &draw.compute_args
        } else {
            &draw.graphics_args
        };
        let uses = Uses {
            list,
            stamp: recording.stamp(),
            textures: &mut draw.textures,
            copied: &mut copied,
            sampler_tables: &mut draw.sampler_tables,
            views: &mut draw.views,
        };
        let data = program_data(gpu, uses, interface, (args, &heaps, inputs))?;
        for key in copied.take() {
            draw.touch(key);
        }
        bind_user_data(gpu, recording, draw, set, interface, &data)?;
        bind_host_constants(gpu, list, set, interface, &heaps, values)?;
    }
    bind_tables(gpu, recording, set, build, &heaps)?;
    bind_fixed_tables(gpu, list, set, build)?;
    Ok(())
}

/// The title GPU address of the vertex buffer table of the buffers
/// `draw` has set, written once per recording until they change, where a
/// program of `build` reads it; `None` where none does.
fn vertex_table(
    gpu: &Gpu,
    recording: &Recording,
    draw: &mut DrawState,
    build: &Build,
) -> core::result::Result<Option<u64>, Unbound> {
    let reads = |i: &Interface| {
        i.user_data
            .iter()
            .any(|u| matches!(u.source, UserSource::VertexTable { .. }))
    };
    if !build.interfaces().any(reads) {
        return Ok(None);
    }
    if let Some(address) = draw.vertex_table {
        return Ok(Some(address));
    }
    let tables = gpu.vertex_tables().ok_or(Unbound::NoVertexTables)?;
    let mut words = [0u32; MAX_TABLE_BYTES / 4];
    let table = draw.vertex_views.table(&mut words);
    let at = (recording.epoch(), gpu.pool());
    let address = tables.push(&mut draw.table_cursor, at, table)?;
    draw.vertex_table = Some(address);
    Ok(Some(address))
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
pub(crate) fn set_host_heaps(gpu: &Gpu, list: &ID3D12GraphicsCommandList) {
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

/// Where a draw's views are used: its list, what the recording stamps
/// what it uses with, the states it put textures in, the buffers with
/// copied homes its views read (copied in when the list is submitted), the
/// sampler tables the recording has made whole, and the textures its views
/// read and write (for the present trace).
struct Uses<'a> {
    list: &'a ID3D12GraphicsCommandList,
    stamp: Stamp,
    textures: &'a mut TextureStates,
    copied: &'a mut CopiedViews,
    sampler_tables: &'a mut SamplerTables,
    views: &'a mut DrawViews,
}

/// The most samplers a table read at computed indices makes: D3D12's
/// limit for a shader-visible sampler heap.
pub(crate) const MAX_COMPUTED_SAMPLERS: u32 = 2_048;

/// The most sampler tables one recording notes as made; past them, a
/// further table is made again at each draw that reads it.
pub(crate) const MAX_LIST_SAMPLER_TABLES: usize = 8;

/// The sampler tables read at computed indices that one recording has
/// made whole, each a title heap and the table's first index: its later
/// draws skip them. A sampler the title rewrites in such a table within
/// the recording is not seen until the next one.
#[derive(Debug, Default)]
pub(crate) struct SamplerTables {
    made: [Option<(TitleHeapId, u32)>; MAX_LIST_SAMPLER_TABLES],
}

impl SamplerTables {
    /// Whether the table at `base` of `heap` is still to be made in this
    /// recording; it is noted as made. True every time once
    /// [`MAX_LIST_SAMPLER_TABLES`] are noted.
    pub(crate) fn first_use(&mut self, heap: TitleHeapId, base: u32) -> bool {
        let key = Some((heap, base));
        if self.made.contains(&key) {
            return false;
        }
        if let Some(free) = self.made.iter_mut().find(|m| m.is_none()) {
            *free = key;
        }
        true
    }

    /// Forgets every table, for a new recording.
    pub(crate) fn clear(&mut self) {
        self.made = [None; MAX_LIST_SAMPLER_TABLES];
    }
}

/// The most buffers with copied homes one draw's views are noted for;
/// past it the rest are not copied in for that draw (logged at `debug`).
const MAX_COPIED_VIEWS: usize = 32;

/// The buffers with copied homes one draw's views read, each once.
#[derive(Debug, Default)]
struct CopiedViews {
    keys: [Option<ResourceKey>; MAX_COPIED_VIEWS],
}

impl CopiedViews {
    /// Notes `key`, once.
    fn note(&mut self, key: ResourceKey) {
        if self.keys.contains(&Some(key)) {
            return;
        }
        if let Some(free) = self.keys.iter_mut().find(|k| k.is_none()) {
            *free = Some(key);
        } else {
            tracing::debug!("a draw reads more copied buffers than are noted");
        }
    }

    /// The keys noted, forgotten.
    fn take(&mut self) -> impl Iterator<Item = ResourceKey> + '_ {
        self.keys.iter_mut().filter_map(Option::take)
    }
}

impl Uses<'_> {
    /// Notes the buffer view `slot` shows, if its buffer's home is a copy,
    /// or moves the texture it shows to the state `access` needs.
    fn resource(&mut self, gpu: &Gpu, slot: HostSlot, access: Access) {
        let Some(id) = gpu.cache(CacheKind::Views).slot_resource(slot) else {
            return;
        };
        let copied = gpu.resources().copied_buffer(id);
        if let Some(key) = copied {
            self.copied.note(key);
            return;
        }
        let Some(texture) = gpu.resources().texture_by_id(id) else {
            return;
        };
        self.views.note(Tex::of(&texture), access.writes());
        let state = if access.writes() {
            texture.mark_gpu_written();
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE
        };
        let required = self
            .textures
            .require(gpu, self.list, self.stamp, &texture, state);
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
    (args, heaps, inputs): (&RootArgs, &ListHeaps, DrawInputs),
) -> core::result::Result<[u32; MAX_USER_DATA], Unbound> {
    let (data, missed) = assemble(interface, args, heaps.spans(), inputs);
    if missed.unset + missed.outside > 0 {
        gpu.note_unresolved(missed.unset + missed.outside);
    }
    let base = |dword: u8| data.get(usize::from(dword)).copied().unwrap_or(0);
    if interface.page_table {
        note_addressed(gpu, interface, &base, uses.copied);
    }
    let mut computed = 0;
    for view in &interface.views {
        let heap = heaps.views.as_ref().ok_or(Unbound::NoHeap("view"))?;
        let Some(at) = view.index else {
            computed += 1;
            uses.views.computed_writes += u32::from(view.writes);
            continue;
        };
        let index = base(view.table_dword).wrapping_add(at);
        let access = view_access(view.kind, view.writes);
        match reference_view(gpu, heap, index, access, uses.stamp) {
            Ok(slot) => uses.resource(gpu, slot, access),
            Err(error) => gpu.note_unmade(&error),
        }
    }
    for sampler in &interface.samplers {
        let heap = heaps.samplers.as_ref().ok_or(Unbound::NoHeap("sampler"))?;
        let table = base(sampler.table_dword);
        let Some(at) = sampler.index else {
            if uses.sampler_tables.first_use(heap.cached, table) {
                reference_sampler_table(gpu, heap, table, uses.stamp);
            }
            continue;
        };
        let index = table.wrapping_add(at);
        if let Err(error) = reference_sampler(gpu, heap, index, uses.stamp) {
            gpu.note_unmade(&error);
        }
    }
    if computed > 0 {
        uses.views.computed += u32::try_from(computed).unwrap_or(u32::MAX);
        gpu.note_computed(computed);
    }
    Ok(data)
}

/// Notes the title buffers with copied homes that `interface`'s root
/// descriptor addresses (its user data, read by `base`) point into: a
/// program reads them through the page table, which maps their copies
/// (`crate::xbox::page_views`), so the list copies them in.
fn note_addressed(
    gpu: &Gpu,
    interface: &Interface,
    base: &dyn Fn(u8) -> u32,
    copied: &mut CopiedViews,
) {
    for low in &interface.user_data {
        let UserSource::Address {
            parameter,
            high: false,
        } = low.source
        else {
            continue;
        };
        let high = interface.user_data.iter().find(|h| {
            h.source
                == UserSource::Address {
                    parameter,
                    high: true,
                }
        });
        // A title GPU address has 48 bits.
        let high = high.map_or(0, |h| u64::from(base(h.dword) & 0xFFFF));
        let at = u64::from(base(low.dword)) | (high << 32);
        let found = gpu.resources().at_address(at);
        if let Some(key) = found.and_then(|(key, _)| gpu.resources().copied_buffer(key.id)) {
            copied.note(key);
        }
    }
}

/// The host view a program reads a view of `kind` through, written when
/// `writes`: raw buffers are always unordered access views.
fn view_access(kind: ViewKind, writes: bool) -> Access {
    match (kind, writes) {
        (ViewKind::Raw, _) | (ViewKind::Texture(_) | ViewKind::TextureUint(_), true) => {
            Access::Write
        }
        (ViewKind::Typed, false) => Access::TypedRead,
        (ViewKind::Typed, true) => Access::TypedWrite,
        (ViewKind::Texture(_) | ViewKind::TextureUint(_), false) => Access::Read,
    }
}

/// The host slot of view `index` of title heap `heap`, made if need be,
/// for the recording `stamp` names.
pub(crate) fn reference_view(
    gpu: &Gpu,
    heap: &TitleHeap,
    index: u32,
    access: Access,
    stamp: Stamp,
) -> Result<HostSlot> {
    let id = heap.cached;
    let words: ViewWords = heap.view_words(index)?;
    heap.note_stride(index, &words);
    let begun = gpu
        .cache(CacheKind::Views)
        .begin_view(id, index, &words, access, stamp)?;
    let (claim, view, dest) = match begun {
        ViewRef::Hit(slot) => return Ok(slot),
        ViewRef::Make { claim, view, dest } => (claim, view, dest),
    };
    let made = TitleViews::new(gpu, access).make_view(gpu.device(), &view, dest);
    let mut cache = gpu.cache(CacheKind::Views);
    match made {
        Ok(resource) => cache.finish(&claim, resource, stamp),
        Err(error) => {
            cache.abandon(&claim);
            Err(error)
        }
    }
}

/// Makes every sampler of the table at `base` of title heap `heap`, to
/// the heap's end and at most [`MAX_COMPUTED_SAMPLERS`], for the recording
/// `stamp` names: a program that indexes the table by a computed index
/// may read any of them. Stops at the first that cannot be made (counted).
fn reference_sampler_table(gpu: &Gpu, heap: &TitleHeap, base: u32, stamp: Stamp) {
    let end = heap
        .span
        .count
        .min(base.saturating_add(MAX_COMPUTED_SAMPLERS));
    for index in base..end {
        if let Err(error) = reference_sampler(gpu, heap, index, stamp) {
            gpu.note_unmade(&error);
            return;
        }
    }
}

/// The host slot of sampler `index` of title heap `heap`, made if need
/// be, for the recording `stamp` names.
fn reference_sampler(gpu: &Gpu, heap: &TitleHeap, index: u32, stamp: Stamp) -> Result<HostSlot> {
    let id: TitleHeapId = heap.cached;
    let words = heap.sampler_words(index)?;
    let begun = gpu
        .cache(CacheKind::Samplers)
        .begin_sampler(id, index, &words, stamp)?;
    match begun {
        SamplerRef::Hit(slot) => Ok(slot),
        SamplerRef::Make { claim, sampler, at } => {
            write_sampler(gpu.device(), &sampler, at);
            gpu.cache(CacheKind::Samplers).finish(&claim, None, stamp)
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
    let parameter = set
        .user_data(host_stage(interface.stage))
        .ok_or(Unbound::NoStage)?;
    let list = recording.list();
    if set == StageSet::Compute {
        // SAFETY: root constants of the bound root signature, from a live
        // array of their size.
        unsafe {
            list.SetComputeRoot32BitConstants(parameter, USER_DATA_DWORDS, data.as_ptr().cast(), 0);
        }
        return Ok(());
    }
    let address = gpu
        .ring()
        .push(&mut draw.cursor, recording.epoch(), gpu.pool(), data)?;
    // SAFETY: a root CBV of the bound root signature at an address in the
    // live ring, kept until this recording retires.
    unsafe { list.SetGraphicsRootConstantBufferView(parameter, address) };
    Ok(())
}

/// Binds the slot tables, the page table and the view-stride table; the
/// slot tables are kept for the recording's list once their heaps go.
fn bind_tables(
    gpu: &Gpu,
    recording: &Recording,
    set: StageSet,
    build: &Build,
    heaps: &ListHeaps,
) -> core::result::Result<(), Unbound> {
    let list = recording.list();
    let lists = recording.stamp().lists;
    let page_table = gpu.page_table().gpu_address();
    let table = |heap: Option<&TitleHeap>, kind: CacheKind| {
        heap.and_then(|h| gpu.cache(kind).bind_table(h.cached, lists))
    };
    let views = table(heaps.views.as_ref(), CacheKind::Views);
    let written = heaps.views.as_ref().and_then(|h| {
        gpu.cache(CacheKind::Views)
            .bind_written_table(h.cached, lists)
    });
    let samplers = table(heaps.samplers.as_ref(), CacheKind::Samplers);
    let strides = heaps.views.as_ref().and_then(TitleHeap::strides_address);
    if views.is_none() && build.interfaces().any(|i| i.view_slots) {
        return Err(Unbound::NoHeap("view"));
    }
    if written.is_none() && build.interfaces().any(|i| i.written_view_slots) {
        return Err(Unbound::NoHeap("written-view"));
    }
    if samplers.is_none() && build.interfaces().any(|i| i.sampler_slots) {
        return Err(Unbound::NoHeap("sampler"));
    }
    if strides.is_none() && build.interfaces().any(|i| i.view_strides) {
        return Err(Unbound::NoHeap("view-stride"));
    }
    let layout = set.layout();
    let bindings = [
        (layout.view_slots, views.unwrap_or(page_table)),
        (layout.sampler_slots, samplers.unwrap_or(page_table)),
        (layout.page_table, page_table),
        (layout.view_strides, strides.unwrap_or(page_table)),
        (layout.written_view_slots, written.unwrap_or(page_table)),
    ];
    for (parameter, address) in bindings {
        set_root_srv(list, set, parameter, address);
    }
    Ok(())
}

/// Binds the fixed-sampler table of each stage of `set` with one: its
/// program's, or the page table's buffer for a program that fixes no
/// samplers there.
fn bind_fixed_tables(
    gpu: &Gpu,
    list: &ID3D12GraphicsCommandList,
    set: StageSet,
    build: &Build,
) -> core::result::Result<(), Unbound> {
    let fallback = gpu.page_table().gpu_address();
    for &stage in set.constant_stages() {
        let Some(parameter) = set.fixed_samplers(stage) else {
            continue;
        };
        let program = build
            .programs()
            .find(|(_, i)| host_stage(i.stage) == stage && !i.fixed_samplers.is_empty());
        let address = match program {
            Some((shader, interface)) => {
                shader.fixed_table(|| fixed_table(gpu, &interface.fixed_samplers))?
            }
            None => fallback,
        };
        set_root_srv(list, set, parameter, address);
    }
    Ok(())
}

/// Sets root SRV `parameter` of `set`'s bound root signature to `address`.
fn set_root_srv(list: &ID3D12GraphicsCommandList, set: StageSet, parameter: u32, address: u64) {
    if set == StageSet::Compute {
        // SAFETY: a root SRV of the bound root signature at a live
        // buffer's address.
        unsafe { list.SetComputeRootShaderResourceView(parameter, address) };
    } else {
        // SAFETY: as above.
        unsafe { list.SetGraphicsRootShaderResourceView(parameter, address) };
    }
}

/// The value of one of a program's own host constants (dwords 4-7), for
/// a draw of `values`.
fn program_constant(
    gpu: &Gpu,
    constant: HostConstant,
    heaps: &ListHeaps,
    values: DrawValues,
) -> core::result::Result<u32, Unbound> {
    let half = |address: u64, high: bool| {
        let half = if high { address >> 32 } else { address };
        u32::try_from(half & 0xffff_ffff).unwrap_or(0)
    };
    match constant {
        HostConstant::ImmediateSampler(words) => Ok(fixed_sampler(gpu, &words)?.index()),
        HostConstant::HeapAddress { samplers, high } => {
            let (heap, what) = if samplers {
                (heaps.samplers.as_ref(), "sampler")
            } else {
                (heaps.views.as_ref(), "view")
            };
            let heap = heap.ok_or(Unbound::NoHeap(what))?;
            Ok(half(heap.span.start, high))
        }
        HostConstant::BaseVertex => Ok(values.base_vertex),
        HostConstant::PageBaseLow
        | HostConstant::PageBaseHigh
        | HostConstant::VertexBase
        | HostConstant::InstanceBase => Ok(0),
    }
}

/// Binds `interface`'s host constants: the host's four, then its own.
fn bind_host_constants(
    gpu: &Gpu,
    list: &ID3D12GraphicsCommandList,
    set: StageSet,
    interface: &Interface,
    heaps: &ListHeaps,
    values: DrawValues,
) -> core::result::Result<(), Unbound> {
    let Some(parameter) = set.host_constants(host_stage(interface.stage)) else {
        return Err(Unbound::NoStage);
    };
    let base = gpu.page_table().base().unwrap_or(0);
    let mut constants = [0u32; HOST_CONSTANT_DWORDS];
    constants[0] = u32::try_from(base & 0xffff_ffff).unwrap_or(0);
    constants[1] = u32::try_from(base >> 32).unwrap_or(0);
    constants[2] = values.vertex_base;
    constants[3] = values.instance_base;
    for &(dword, constant) in &interface.host_constants {
        if constant.fixed_dword().is_none()
            && let Some(to) = constants.get_mut(usize::from(dword))
        {
            *to = program_constant(gpu, constant, heaps, values)?;
        }
    }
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
    Ok(())
}

#[cfg(test)]
#[path = "bind_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "bind_views_tests.rs"]
mod views_tests;
