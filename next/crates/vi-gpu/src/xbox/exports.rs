//! `d3d12_xs.dll`'s exports this crate provides, sorted by name, for the
//! image crate's import resolver.
//!
//! `vi-hle`'s export table cannot list them without depending on this
//! crate, and this crate does not depend on `vi-hle`; so the table is
//! here and the resolver chain consults it (see [`lookup`]).

use crate::xbox::{device, root_serialize};

/// The DLL these exports belong to, as titles import it.
pub const DLL: &str = "d3d12_xs.dll";

/// What an export is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportKind {
    /// A function, called with the platform's convention.
    Function,
    /// Data the title reads at the address.
    Data,
}

/// The address of something of ours.
#[derive(Clone, Copy, Debug)]
struct Address(*const ());

// SAFETY: a code or immutable data address of ours; never written through,
// and equally valid from any thread.
unsafe impl Sync for Address {}
// SAFETY: as above.
unsafe impl Send for Address {}

/// One export.
#[derive(Clone, Copy, Debug)]
pub struct GpuExport {
    name: &'static str,
    kind: ExportKind,
    address: Address,
}

impl GpuExport {
    /// The name the title imports.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Whether it is a function or data.
    #[must_use]
    pub const fn kind(&self) -> ExportKind {
        self.kind
    }

    /// The address the title's import table gets.
    #[must_use]
    pub fn address(&self) -> usize {
        self.address.0.expose_provenance()
    }
}

const fn function(name: &'static str, address: *const ()) -> GpuExport {
    GpuExport {
        name,
        kind: ExportKind::Function,
        address: Address(address),
    }
}

/// Every export, sorted by name (bytewise).
pub const EXPORTS: &[GpuExport] = &[
    function(
        "D3D12ConfigureVirtualMemoryX",
        device::configure_virtual_memory as *const (),
    ),
    function(
        "D3D12SerializeVersionedRootSignature",
        root_serialize::serialize_versioned as *const (),
    ),
    function("D3D12XboxCreateDevice", device::create_device as *const ()),
    GpuExport {
        name: "IID_ID3D12Device",
        kind: ExportKind::Data,
        address: Address((&raw const device::DEVICE_IID).cast()),
    },
];

/// The export `name` of `dll`, if this crate provides it; `dll` is
/// matched without regard to case, with or without `.dll`.
#[must_use]
pub fn lookup(dll: &str, name: &str) -> Option<&'static GpuExport> {
    let bytes = dll.as_bytes();
    let stem = match bytes.len().checked_sub(4) {
        Some(at) if bytes[at..].eq_ignore_ascii_case(b".dll") => &bytes[..at],
        _ => bytes,
    };
    if !stem.eq_ignore_ascii_case(&DLL.as_bytes()[..DLL.len() - 4]) {
        return None;
    }
    EXPORTS
        .binary_search_by(|e| e.name.cmp(name))
        .ok()
        .map(|at| &EXPORTS[at])
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    use windows::core::{GUID, Interface};

    #[test]
    fn exports_are_sorted_and_found_by_dll_and_name() {
        assert!(EXPORTS.windows(2).all(|w| w[0].name < w[1].name));
        let create = lookup("D3D12_XS.dll", "D3D12XboxCreateDevice").unwrap();
        assert_eq!(create.kind(), ExportKind::Function);
        assert_ne!(create.address(), 0);
        assert!(lookup("d3d12_xs", "IID_ID3D12Device").is_some());
        assert!(lookup(DLL, "D3D12SerializeVersionedRootSignature").is_some());
        assert!(lookup("d3d12.dll", "D3D12XboxCreateDevice").is_none());
        assert!(lookup(DLL, "D3D12CreateDevice").is_none());
    }

    #[test]
    fn the_interface_id_import_is_the_device_id_as_data() {
        let iid = lookup(DLL, "IID_ID3D12Device").unwrap();
        assert_eq!(iid.kind(), ExportKind::Data);
        let address: *const GUID = core::ptr::with_exposed_provenance(iid.address());
        // SAFETY: the export's address is our static id.
        let read = unsafe { address.read() };
        assert_eq!(read, ID3D12Device::IID);
    }
}
