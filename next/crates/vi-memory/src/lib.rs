//! Title memory, one copy shared by CPU and GPU (docs/architecture.md, "The
//! central decision"): sections, views of them at title addresses,
//! aliasing, and the D3D12 heaps the GPU reads them through.
//!
//! - [`Section`]: a pagefile-backed file mapping, the console's physical
//!   memory for one allocation.
//! - [`TitleSpace`]: a reserved address range in which views of sections
//!   appear at the addresses the title asks for; one section at two
//!   addresses is aliasing.
//! - [`PageTable`]: title address to (section, offset) per 64 KiB page,
//!   flat, for the GPU side.
//! - [`console`]: the console's memory model on sections: reservations,
//!   committed memory, physical pages and their mappings, as `xmem.dll`
//!   gives them to the title.
//! - [`gpu`]: a section opened as a D3D12 heap, buffers placed in it, and
//!   timed copies (milestone M2's spike; `SPIKE.md` has its results).
//!
//! What this crate does not do: decide which title allocations become
//! sections (`vi-hle`), or translate GPU commands (`vi-gpu`).

pub mod console;
mod error;
pub mod gpu;
mod os;
mod page_table;
mod regions;
mod section;
mod space;
mod units;

pub use error::{MemoryError, Result};
pub use page_table::{MAX_TABLE_PAGES, PageEntry, PageTable};
pub use section::{Backing, MAX_SECTION_BYTES, Section, SectionView};
pub use space::{MAX_SPACE_BYTES, TitleSpace, View};
pub use units::{PAGE_SIZE, PageIndex, SectionId, SectionOffset, TitleAddress};
