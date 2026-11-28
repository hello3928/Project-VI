//! The seam with `vi-memory`, which owns the title's memory.
//!
//! **The console's contract.** `xmem.dll` (`XMemAlloc`, `XMemFree`, physical
//! pages and their mappings) and `VirtualAlloc` with the console's memory
//! flags hand out the memory the CPU and the GPU share.
//!
//! **What we do.** Nothing: `vi-memory` implements these, because title GPU
//! memory is sections it maps at the title's addresses and opens as D3D12
//! heaps (`next/docs/architecture.md`, "The central decision"). Its own
//! export table is consulted by the image crate before ours. Here, `xmem.dll`
//! is [`Group::Memory`]: it has no entries in our table and never reaches
//! the host, so an import of it that `vi-memory` does not provide is
//! unresolved rather than bound to something wrong. `VirtualAlloc` and its
//! kin pass through to the host under the [`crate::HostPolicy`] until
//! `vi-memory`'s table overrides them.
//!
//! **Where memory crosses into this crate.** Host writes into title memory
//! made for the title (a file read) are reported to the observer installed
//! with [`crate::Runtime::set_write_observer`], so `vi-memory` and `vi-gpu`
//! can mark what changed.

use crate::registry::Group;

/// The DLLs whose functions belong to `vi-memory`.
pub const MEMORY_DLLS: &[&str] = &["xmem.dll"];

/// Whether `dll` is one whose functions belong to `vi-memory`.
#[must_use]
pub fn is_memory_dll(dll: &str) -> bool {
    Group::of(dll) == Some(Group::Memory)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::{Resolution, Symbol, resolve};

    #[test]
    fn memory_imports_are_left_to_vi_memory() {
        for dll in MEMORY_DLLS {
            assert!(is_memory_dll(dll));
            assert_eq!(resolve(dll, Symbol::Name("XMemAlloc")), Resolution::Missing);
        }
        assert!(!is_memory_dll("kernel32.dll"));
    }
}
