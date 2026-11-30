//! What a translated program declares to the GPU side
//! (`docs/shader-abi.md`, "What a translation result declares"): its
//! stage, entry point and profile, the wave size it needs, the user-data
//! dwords and the root arguments they hold, the views and samplers it
//! reads by table and kind, the host constants, its inputs and outputs,
//! and the source program's hash. `vi-gpu` binds only what this lists,
//! and refuses an `Interface` of another [`ABI_VERSION`]. Names and
//! shapes follow the GPU side's binding types where both have them.

/// The binding contract's version: in every [`Interface`] and in the
/// cache key. Version 2 adds the view-stride table (`t3, space1`), fixed
/// samplers and heap addresses in host constants 4-7, the sampler-table
/// entry size and the stage-to-stage parameter layout. Version 3 adds the
/// fixed-sampler table (`t4, space1`) for fixed samplers past the host
/// constants. Version 4 adds the written-view slot table (`t5, space1`):
/// a program finds the unordered access views it reads and writes there,
/// and its shader resource views in the view slot table. Version 5 makes
/// a raw view at its descriptor's base rounded down to 16 bytes, and the
/// program adds the base's low four bits (read from the descriptor
/// through the page table) to every byte offset into it. Version 6 gives
/// a vertex program the console's own user data it reads: the address
/// of the draw's vertex buffer table in dwords 0 and 1, the base vertex
/// in dword 2 ([`UserSource::VertexTable`]); such a program's v0 is
/// `SV_VertexID` alone, as it adds the base vertex itself. Version 7
/// moves that base vertex from user data to the program's own host
/// constants ([`HostConstant::BaseVertex`]), which an indirect draw sets
/// per record. Version 8 puts the pages below 4 GiB, where the console's
/// arena for 32-bit addresses lies, in the page table's first 65,536
/// entries, and those of the window from its base after them.
pub const ABI_VERSION: u32 = 8;

/// The most user-data dwords a stage has (`b0`).
pub const MAX_USER_DATA: usize = 32;
/// Host constants (`b1, space1`): eight dwords, 0-3 fixed by the host.
pub const HOST_CONSTANT_DWORDS: usize = 8;
/// The first host constant a program's own values may take.
pub const FIRST_PROGRAM_CONSTANT: u8 = 4;
/// Entries of the fixed-sampler table (`t4, space1`) one program may use.
pub const MAX_FIXED_SAMPLERS: usize = 64;

/// The host pipeline stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// A vertex shader.
    Vertex,
    /// A pixel shader.
    Pixel,
    /// A compute shader.
    Compute,
    /// A mesh shader.
    Mesh,
}

impl Stage {
    /// The HLSL profile.
    #[must_use]
    pub fn profile(self) -> &'static str {
        match self {
            Stage::Vertex => "vs_6_6",
            Stage::Pixel => "ps_6_6",
            Stage::Compute => "cs_6_6",
            Stage::Mesh => "ms_6_6",
        }
    }
}

/// Where one user-data dword comes from: the title's root argument it
/// holds, as the console's root signature lays them out in SGPRs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UserSource {
    /// Dword `offset` of root constants parameter `parameter`.
    Constant {
        /// The root parameter.
        parameter: u8,
        /// The dword within it.
        offset: u8,
    },
    /// The title heap index of the first descriptor of descriptor table
    /// `parameter` (a view table, or a sampler table when `samplers`; for
    /// the dynamic-resource heaps, the heap's first index, 0). The program
    /// reads view entries 32 bytes apart, sampler entries 16.
    TableBase {
        /// The root parameter.
        parameter: u8,
        /// Whether the table is of samplers.
        samplers: bool,
    },
    /// The low (`high` false) or high dword of root descriptor
    /// `parameter`'s title GPU address.
    Address {
        /// The root parameter.
        parameter: u8,
        /// Which half.
        high: bool,
    },
    /// The low (`high` false) or high dword of the title GPU address of
    /// the draw's vertex buffer table, which the host writes in title
    /// memory: entry `k` (16 bytes) is a buffer descriptor of the vertex
    /// buffer `IASetVertexBuffers` set at slot `k` (a vertex program's
    /// dwords 0 and 1, the console's own).
    VertexTable {
        /// Which half.
        high: bool,
    },
}

/// One user-data dword a program reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UserData {
    /// Its dword in `b0` (below [`MAX_USER_DATA`]).
    pub dword: u8,
    /// What the title set it to.
    pub source: UserSource,
}

/// A host constant (`b1, space1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostConstant {
    /// The low dword of the page table's first title address (dword 0).
    PageBaseLow,
    /// Its high dword (dword 1).
    PageBaseHigh,
    /// The draw's first vertex, or base vertex for indexed draws (dword 2).
    VertexBase,
    /// The draw's first instance (dword 3).
    InstanceBase,
    /// The host sampler heap slot of a sampler the program's code fixes:
    /// the console sampler's four dwords (dwords 4-7, as allotted).
    ImmediateSampler([u32; 4]),
    /// A dword of the title GPU address of the title's descriptor heap
    /// (views, or samplers), for programs that read descriptor dwords as
    /// data (a texture's size); they read them through the page table
    /// (dwords 4-7, as allotted).
    HeapAddress {
        /// The sampler heap, not the view heap.
        samplers: bool,
        /// The high dword.
        high: bool,
    },
    /// The draw's base vertex as the console passes it in a vertex
    /// program's user-data dword 2: an indexed draw's base vertex, the
    /// first vertex of a draw of no index buffer, which the program adds
    /// to its vertex index (`SV_VertexID`, which counts neither) itself
    /// (dwords 4-7, as allotted). An indirect draw sets it from each
    /// record.
    BaseVertex,
}

impl HostConstant {
    /// The dword the host fixes for this constant, if it fixes one.
    #[must_use]
    pub fn fixed_dword(self) -> Option<u8> {
        match self {
            HostConstant::PageBaseLow => Some(0),
            HostConstant::PageBaseHigh => Some(1),
            HostConstant::VertexBase => Some(2),
            HostConstant::InstanceBase => Some(3),
            _ => None,
        }
    }
}

/// The dimension of a texture view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureDim {
    /// 1D.
    D1,
    /// 2D.
    D2,
    /// 3D.
    D3,
    /// Cube.
    Cube,
    /// 1D array.
    D1Array,
    /// 2D array.
    D2Array,
    /// 2D multisampled.
    D2Ms,
    /// 2D multisampled array.
    D2MsArray,
    /// Cube array.
    CubeArray,
}

/// How a program reads a view, so the GPU side makes the right host view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewKind {
    /// A raw buffer view at the console descriptor's base address,
    /// covering its records, read and written as `RWByteAddressBuffer`
    /// (an unordered access view).
    Raw,
    /// A typed buffer view of four channels (`Buffer<float4>`), elements
    /// of the descriptor's format.
    Typed,
    /// A texture (`Texture*<float4>`, `RWTexture*<float4>` when written).
    Texture(TextureDim),
    /// A texture read as 32-bit unsigned integers (`RWTexture*<uint>`),
    /// for atomics.
    TextureUint(TextureDim),
}

/// A view a program reads through a descriptor table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewUse {
    /// The user-data dword holding the table's base title index.
    pub table_dword: u8,
    /// The descriptor within the table; `None` where the program computes
    /// it (any entry of the table may be read).
    pub index: Option<u32>,
    /// How it is read.
    pub kind: ViewKind,
    /// Whether it is written (an unordered access view).
    pub writes: bool,
}

impl ViewUse {
    /// Whether the program reads it through an unordered access view, whose
    /// host slot it finds in the written-view slot table (`t5, space1`):
    /// raw views always, other kinds where `writes` is set. A shader
    /// resource view's slot is in the view slot table (`t0, space1`). A
    /// texture the program both reads and writes is two uses, one of each.
    #[must_use]
    pub fn unordered(&self) -> bool {
        self.kind == ViewKind::Raw || self.writes
    }
}

/// A sampler a program reads through a sampler table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerUse {
    /// The user-data dword holding the table's base title index.
    pub table_dword: u8,
    /// The sampler within the table; `None` where the program computes it.
    pub index: Option<u32>,
}

/// A vertex input: the fetch routine's result in the input signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexInput {
    /// The HLSL semantic name.
    pub semantic: String,
    /// The semantic index.
    pub index: u32,
    /// The input signature register.
    pub register: u32,
    /// 1 u32, 2 i32, 3 f32 (the signature's component type).
    pub component_type: u32,
}

/// What a pixel program writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelOutput {
    /// Render target `n`, of the signature's component type.
    Target {
        /// The render target.
        index: u8,
        /// 1 u32, 2 i32, 3 f32.
        component_type: u32,
    },
    /// Depth.
    Depth,
}

/// A mesh program's limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshLimits {
    /// Most vertices.
    pub vertices: u32,
    /// Most primitives.
    pub primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a translated program declares.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag says whether one binding is used"
)]
pub struct Interface {
    /// [`ABI_VERSION`] when it was made.
    pub abi_version: u32,
    /// The stage.
    pub stage: Stage,
    /// The HLSL entry point.
    pub entry: &'static str,
    /// The HLSL profile.
    pub profile: &'static str,
    /// The wave size the program needs (`[WaveSize]`, compute and mesh).
    pub wave_size: Option<u32>,
    /// Thread-group size (compute and mesh).
    pub threads: [u32; 3],
    /// User-data dwords read, sorted.
    pub user_data: Vec<UserData>,
    /// Views read through tables.
    pub views: Vec<ViewUse>,
    /// Samplers read through tables.
    pub samplers: Vec<SamplerUse>,
    /// Reads the view slot table (`t0, space1`): shader resource views.
    pub view_slots: bool,
    /// Reads the written-view slot table (`t5, space1`): unordered access
    /// views ([`ViewUse::unordered`]).
    pub written_view_slots: bool,
    /// Reads the sampler slot table (`t1, space1`).
    pub sampler_slots: bool,
    /// Reads title memory through the page table (`t2, space1`).
    pub page_table: bool,
    /// Writes title memory through it.
    pub page_writes: bool,
    /// Reads the view-stride table (`t3, space1`).
    pub view_strides: bool,
    /// Host constants read, with their dwords, sorted.
    pub host_constants: Vec<(u8, HostConstant)>,
    /// Fixed samplers past the host constants, as their console sampler
    /// words: entry `k` of the fixed-sampler table (`t4, space1`) holds
    /// the host sampler heap slot of `fixed_samplers[k]`. Empty when the
    /// program does not read the table.
    pub fixed_samplers: Vec<[u32; 4]>,
    /// Vertex inputs.
    pub vertex_inputs: Vec<VertexInput>,
    /// Stage-to-stage parameters written (vertex, mesh) or read (pixel):
    /// signature registers, each a `nointerpolation uint4 : ATTR<n>`.
    pub parameters: Vec<u32>,
    /// The parameter components declared, each a `nointerpolation uint`, in
    /// a packed layout ([`super::Link`]); `None` by rows.
    pub packed: Option<super::Components>,
    /// Pixel outputs.
    pub pixel_outputs: Vec<PixelOutput>,
    /// Mesh limits.
    pub mesh: Option<MeshLimits>,
    /// Group-shared memory bytes.
    pub lds_bytes: u32,
    /// The source program's hash (FNV-1a of its code words).
    pub source_hash: u64,
}

impl Interface {
    pub(crate) fn new(stage: Stage, source_hash: u64) -> Interface {
        Interface {
            abi_version: ABI_VERSION,
            stage,
            entry: "main",
            profile: stage.profile(),
            wave_size: None,
            threads: [1, 1, 1],
            user_data: Vec::new(),
            views: Vec::new(),
            samplers: Vec::new(),
            view_slots: false,
            written_view_slots: false,
            sampler_slots: false,
            page_table: false,
            page_writes: false,
            fixed_samplers: Vec::new(),
            view_strides: false,
            host_constants: Vec::new(),
            vertex_inputs: Vec::new(),
            parameters: Vec::new(),
            packed: None,
            pixel_outputs: Vec::new(),
            mesh: None,
            lds_bytes: 0,
            source_hash,
        }
    }

    pub(crate) fn add_user(&mut self, dword: u8, source: UserSource) {
        if !self.user_data.iter().any(|u| u.dword == dword) {
            self.user_data.push(UserData { dword, source });
            self.user_data.sort_unstable_by_key(|u| u.dword);
        }
    }

    pub(crate) fn add_view(
        &mut self,
        table_dword: u8,
        index: Option<u32>,
        kind: ViewKind,
        writes: bool,
    ) {
        // A texture's reads and writes are separate views; a buffer's are
        // one (a raw view is always unordered, and a program that writes a
        // typed view reads every typed view unordered).
        let texture = matches!(kind, ViewKind::Texture(_) | ViewKind::TextureUint(_));
        let found = self.views.iter_mut().find(|v| {
            v.table_dword == table_dword
                && v.index == index
                && v.kind == kind
                && (!texture || v.writes == writes)
        });
        match found {
            Some(v) => v.writes |= writes,
            None => self.views.push(ViewUse {
                table_dword,
                index,
                kind,
                writes,
            }),
        }
        self.note_slot_tables();
    }

    /// Sets which slot tables the views are read through.
    pub(crate) fn note_slot_tables(&mut self) {
        self.view_slots = self.views.iter().any(|v| !v.unordered());
        self.written_view_slots = self.views.iter().any(ViewUse::unordered);
    }

    pub(crate) fn add_sampler(&mut self, table_dword: u8, index: Option<u32>) {
        self.sampler_slots = true;
        let s = SamplerUse { table_dword, index };
        if !self.samplers.contains(&s) {
            self.samplers.push(s);
        }
    }

    /// The host-constant dword of `c`, added if new: a fixed one, or the
    /// next of dwords 4-7; `None` past them.
    pub(crate) fn host_constant(&mut self, c: HostConstant) -> Option<u8> {
        if let Some(&(d, _)) = self.host_constants.iter().find(|(_, h)| *h == c) {
            return Some(d);
        }
        let dword = if let Some(d) = c.fixed_dword() {
            d
        } else {
            let used = self
                .host_constants
                .iter()
                .filter(|(d, _)| *d >= FIRST_PROGRAM_CONSTANT)
                .count();
            let d = FIRST_PROGRAM_CONSTANT + u8::try_from(used).ok()?;
            if usize::from(d) >= HOST_CONSTANT_DWORDS {
                return None;
            }
            d
        };
        self.host_constants.push((dword, c));
        self.host_constants.sort_unstable_by_key(|(d, _)| *d);
        Some(dword)
    }

    /// The fixed-sampler table entry of the sampler `words`, added if
    /// new; `None` past [`MAX_FIXED_SAMPLERS`].
    pub(crate) fn fixed_sampler(&mut self, words: [u32; 4]) -> Option<u32> {
        let k = match self.fixed_samplers.iter().position(|w| *w == words) {
            Some(k) => k,
            None if self.fixed_samplers.len() < MAX_FIXED_SAMPLERS => {
                self.fixed_samplers.push(words);
                self.fixed_samplers.len() - 1
            }
            None => return None,
        };
        u32::try_from(k).ok()
    }
}

/// FNV-1a over the code words.
#[must_use]
pub fn program_hash(code: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for w in code {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_constants_take_their_fixed_dwords_then_four_to_seven() {
        let mut i = Interface::new(Stage::Compute, 0);
        assert_eq!(i.host_constant(HostConstant::PageBaseHigh), Some(1));
        assert_eq!(
            i.host_constant(HostConstant::ImmediateSampler([1, 2, 3, 4])),
            Some(4)
        );
        assert_eq!(
            i.host_constant(HostConstant::ImmediateSampler([1, 2, 3, 4])),
            Some(4)
        );
        assert_eq!(i.host_constant(HostConstant::VertexBase), Some(2));
        for k in 0..3u32 {
            assert_eq!(
                i.host_constant(HostConstant::ImmediateSampler([k, 0, 0, 0])),
                Some(5 + u8::try_from(k).unwrap())
            );
        }
        assert_eq!(
            i.host_constant(HostConstant::ImmediateSampler([9, 0, 0, 0])),
            None
        );
        let dwords: Vec<u8> = i.host_constants.iter().map(|(d, _)| *d).collect();
        assert_eq!(dwords, vec![1, 2, 4, 5, 6, 7]);
    }
}
