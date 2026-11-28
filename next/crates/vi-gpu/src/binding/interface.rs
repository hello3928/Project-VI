//! What a translated program declares it reads (`next/docs/shader-abi.md`,
//! "What a translation result declares"): the GPU side's mirror of
//! `vi_shader::Interface`, which binds only what is listed here.
//!
//! `vi-shader` writes the real type; until the two meet, a translator
//! installed through [`crate::shader::ShaderTranslator`] fills this one,
//! and this module is the one place that maps between them. Every field
//! is plain data, so a translator in another crate builds it directly.

use crate::shader::Stage;

/// The binding contract's version this crate binds. An [`Interface`] of
/// another version is refused (counted), never bound.
pub const ABI_VERSION: u32 = 1;

/// The most user-data dwords a stage has (root constants `b0`).
pub const MAX_USER_DATA: usize = 32;

/// The host constants (`b1, space1`) a stage may read, at fixed dwords.
pub const HOST_CONSTANT_DWORDS: usize = 8;

/// Where one user-data dword comes from: the title's root argument it
/// holds, as the console's root signature lays them out in SGPRs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserSource {
    /// Dword `offset` of root constants parameter `parameter`.
    Constant {
        /// The root parameter.
        parameter: u8,
        /// The dword within it.
        offset: u8,
    },
    /// The title heap index of the first descriptor of descriptor table
    /// `parameter` (a view table, or a sampler table when `samplers`).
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
}

/// One user-data dword a program reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserData {
    /// Its dword in `b0` (below [`MAX_USER_DATA`]).
    pub dword: u8,
    /// What the title set it to.
    pub source: UserSource,
}

/// What a view a program reads must be on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewKind {
    /// A raw buffer (`ByteAddressBuffer`).
    Raw,
    /// A structured buffer of `stride` bytes.
    Structured {
        /// The element size.
        stride: u32,
    },
    /// A typed buffer.
    Typed,
    /// A texture.
    Texture,
}

/// A view a program reads through a descriptor table: descriptor `index`
/// of the table whose base user-data dword `table_dword` holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewUse {
    /// The user-data dword holding the table's base title index.
    pub table_dword: u8,
    /// The descriptor within the table.
    pub index: u32,
    /// What it is.
    pub kind: ViewKind,
    /// Whether the program writes it (an unordered access view).
    pub writes: bool,
}

/// A sampler a program reads: descriptor `index` of the sampler table
/// whose base user-data dword `table_dword` holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerUse {
    /// The user-data dword holding the table's base title index.
    pub table_dword: u8,
    /// The sampler within the table.
    pub index: u32,
}

/// A host constant (`b1, space1`), at its fixed dword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HostConstant {
    /// The low dword of the page table's first title address (dword 0).
    PageBaseLow = 0,
    /// Its high dword (dword 1).
    PageBaseHigh = 1,
    /// The draw's first vertex, or base vertex for indexed draws
    /// (dword 2).
    VertexBase = 2,
    /// The draw's first instance (dword 3).
    InstanceBase = 3,
}

/// One vertex input of a vertex program, fed by the input assembler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexInput {
    /// The HLSL semantic name.
    pub semantic: String,
    /// The semantic index.
    pub index: u32,
    /// The input slot.
    pub slot: u32,
}

/// What one translated program declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interface {
    /// [`ABI_VERSION`] when it was made.
    pub abi_version: u32,
    /// Its stage.
    pub stage: Stage,
    /// The HLSL entry point.
    pub entry: String,
    /// The HLSL profile (`cs_6_6`, ...).
    pub profile: String,
    /// The wave size the program needs, if any.
    pub wave_size: Option<u32>,
    /// The user-data dwords it reads.
    pub user_data: Vec<UserData>,
    /// The views it reads through tables.
    pub views: Vec<ViewUse>,
    /// The samplers it reads through tables.
    pub samplers: Vec<SamplerUse>,
    /// Whether it reads the view slot table (`t0, space1`).
    pub view_slots: bool,
    /// Whether it reads the sampler slot table (`t1, space1`).
    pub sampler_slots: bool,
    /// Whether it reads the page table (`t2, space1`).
    pub page_table: bool,
    /// The host constants it reads.
    pub host_constants: Vec<HostConstant>,
    /// Its vertex inputs (vertex programs).
    pub vertex_inputs: Vec<VertexInput>,
    /// The source program's hash.
    pub source_hash: u64,
}

impl Interface {
    /// An interface of `stage` reading nothing, for this version.
    #[must_use]
    pub fn new(stage: Stage, source_hash: u64) -> Self {
        Self {
            abi_version: ABI_VERSION,
            stage,
            entry: "main".into(),
            profile: String::new(),
            wave_size: None,
            user_data: Vec::new(),
            views: Vec::new(),
            samplers: Vec::new(),
            view_slots: false,
            sampler_slots: false,
            page_table: false,
            host_constants: Vec::new(),
            vertex_inputs: Vec::new(),
            source_hash,
        }
    }

    /// Why this interface cannot be bound, if it cannot: another
    /// contract version, or a dword or table base past `b0`.
    #[must_use]
    pub fn check(&self) -> Option<&'static str> {
        if self.abi_version != ABI_VERSION {
            return Some("an interface of another binding contract version");
        }
        let past = |dword: u8| usize::from(dword) >= MAX_USER_DATA;
        if self.user_data.iter().any(|u| past(u.dword)) {
            return Some("a user-data dword past b0");
        }
        let tables = self.views.iter().map(|v| v.table_dword);
        if tables
            .chain(self.samplers.iter().map(|s| s.table_dword))
            .any(past)
        {
            return Some("a table base past b0");
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_interface_of_another_version_or_past_b0_is_refused() {
        let mut interface = Interface::new(Stage::Compute, 1);
        assert_eq!(interface.check(), None);
        interface.abi_version = ABI_VERSION + 1;
        assert!(interface.check().is_some());
        interface.abi_version = ABI_VERSION;
        interface.views.push(ViewUse {
            table_dword: 32,
            index: 0,
            kind: ViewKind::Raw,
            writes: false,
        });
        assert!(interface.check().is_some());
    }
}
