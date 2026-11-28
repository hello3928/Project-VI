//! `d3d12_xs!D3D12SerializeVersionedRootSignature`.
//!
//! **The console's contract.** `D3D12SerializeVersionedRootSignature(desc,
//! blob, error)` takes PC's versioned root signature description (1.0,
//! 1.1 or 1.2) and hands out a blob (`ID3DBlob`) the title reads and
//! passes to `CreateRootSignature`, and on failure perhaps an error blob.
//! The console adds flags of its own from bit 24 on (as the old runtime
//! found it, `crates/pvi-gpu/src/root.rs`). Grand Theft Auto VI and its
//! ray tracing helper (`XboxBvhBuilder.dll`) both import it.
//!
//! **What we do.** The host's serializer makes the blob, given the
//! description with the console's flags cleared (the host refuses them).
//! The blobs it hands out are COM objects with the console's layout
//! (`IUnknown`, then the pointer and size getters), so the title reads and
//! releases them through their own tables; nothing of ours holds them.
//! Root signatures are kept, not used (`crate::xbox::pipeline`), so a
//! blob only has to be one the title can read and pass on.
//!
//! **Unknown.** What the console's flags ask for: they are logged at
//! `debug` and dropped.

use core::ffi::c_void;
use core::mem::offset_of;

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_DESC1, D3D12_ROOT_SIGNATURE_DESC2,
    D3D12_ROOT_SIGNATURE_FLAGS, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    D3D12SerializeVersionedRootSignature,
};

use crate::xbox::object::{E_INVALIDARG, E_POINTER, E_UNEXPECTED, Hresult, S_OK, guard};

/// The console's own root signature flags.
const CONSOLE_FLAGS: u32 = 0xFF00_0000;

// Every version's description has its flags at the same place, so the
// 1.0 member reads and writes them for all three.
const _: () = assert!(
    offset_of!(D3D12_ROOT_SIGNATURE_DESC, Flags) == offset_of!(D3D12_ROOT_SIGNATURE_DESC1, Flags)
);
const _: () = assert!(
    offset_of!(D3D12_ROOT_SIGNATURE_DESC, Flags) == offset_of!(D3D12_ROOT_SIGNATURE_DESC2, Flags)
);

/// `desc` with the console's flags cleared.
fn without_console_flags(
    mut desc: D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
) -> D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
    // SAFETY: every member of the union is a description with its flags
    // at the same offset (asserted above), and all are plain words.
    let flags = unsafe { desc.Anonymous.Desc_1_0.Flags }.0;
    let flags = u32::from_ne_bytes(flags.to_ne_bytes());
    if flags & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{flags:#x}"),
            "console root signature flags dropped"
        );
    }
    let kept = i32::from_ne_bytes((flags & !CONSOLE_FLAGS).to_ne_bytes());
    desc.Anonymous.Desc_1_0.Flags = D3D12_ROOT_SIGNATURE_FLAGS(kept);
    desc
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature(desc, blob, error)`.
pub(crate) extern "system" fn serialize_versioned(
    desc: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        if blob.is_null() {
            return E_POINTER;
        }
        // SAFETY: the title passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }).copied() else {
            return E_INVALIDARG;
        };
        let desc = without_console_flags(desc);
        let error = (!error.is_null()).then_some(error.cast::<Option<ID3DBlob>>());
        // SAFETY: the description's arrays are the title's, read during
        // the call; `blob` (checked non-null) and `error` (null or not)
        // are the title's room for an interface pointer each, which is
        // what `Option<ID3DBlob>` is.
        let made = unsafe {
            D3D12SerializeVersionedRootSignature(
                &raw const desc,
                blob.cast::<Option<ID3DBlob>>(),
                error,
            )
        };
        match made {
            Ok(()) => S_OK,
            Err(failure) => {
                tracing::warn!(%failure, "the host refused a root signature");
                failure.code().0
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_ROOT_CONSTANTS,
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_0,
        D3D12_SHADER_VISIBILITY_ALL, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0,
    };
    use windows::core::Interface;

    /// A 1.1 description of one parameter of four constants, with
    /// `flags`.
    fn serialized(flags: u32, parameter: &D3D12_ROOT_PARAMETER1) -> (Hresult, *mut c_void) {
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 1,
                    pParameters: parameter,
                    NumStaticSamplers: 0,
                    pStaticSamplers: core::ptr::null(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAGS(i32::from_ne_bytes(flags.to_ne_bytes())),
                },
            },
        };
        let mut blob = core::ptr::null_mut();
        let made = serialize_versioned(&raw const desc, &raw mut blob, core::ptr::null_mut());
        (made, blob)
    }

    fn constants() -> D3D12_ROOT_PARAMETER1 {
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }
    }

    #[test]
    fn a_description_with_console_flags_serializes_as_without_them() {
        let parameter = constants();
        let (made, with) = serialized(0x0100_0001, &parameter);
        assert_eq!(made, S_OK);
        let (made, without) = serialized(0x0000_0001, &parameter);
        assert_eq!(made, S_OK);
        // SAFETY: a blob the host handed out; its reference is taken over
        // once.
        let with = unsafe { ID3DBlob::from_raw(with) };
        // SAFETY: as above.
        let without = unsafe { ID3DBlob::from_raw(without) };
        let bytes = |b: &ID3DBlob| {
            // SAFETY: a live blob's getter.
            let at = unsafe { b.GetBufferPointer() };
            // SAFETY: as above.
            let len = unsafe { b.GetBufferSize() };
            // SAFETY: the blob's own `len` bytes, alive while it is.
            unsafe { core::slice::from_raw_parts(at.cast::<u8>(), len) }.to_vec()
        };
        assert!(!bytes(&with).is_empty());
        assert_eq!(bytes(&with), bytes(&without));
    }

    #[test]
    fn no_description_or_no_room_is_refused() {
        let mut blob = core::ptr::null_mut();
        let none = serialize_versioned(core::ptr::null(), &raw mut blob, core::ptr::null_mut());
        assert_eq!(none, E_INVALIDARG);
        assert!(blob.is_null());
        let parameter = constants();
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 1,
                    pParameters: &raw const parameter,
                    ..Default::default()
                },
            },
        };
        let no_room = serialize_versioned(
            &raw const desc,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        );
        assert_eq!(no_room, E_POINTER);
    }
}
