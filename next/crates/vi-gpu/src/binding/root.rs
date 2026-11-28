//! The fixed host root signatures, one per stage set
//! (`next/docs/shader-abi.md`, "One root signature per stage set"):
//! translated programs never bring their own, and every pipeline of a
//! stage set is made with, and bound to, the same one.
//!
//! | Stage set | Parameters, in order |
//! |---|---|
//! | Compute | `b0` 32 root constants; `t0` to `t3` `space1` root SRVs; `b1 space1` 8 root constants; `t4 space1`; `t5 space1` |
//! | Graphics | `b0` root CBV for each of vertex, pixel, geometry, hull, domain; the four root SRVs; `b1 space1` for vertex, then for pixel; `t4 space1` for vertex, then for pixel; `t5 space1` |
//! | Mesh | `b0` root CBV for each of amplification, mesh, pixel; the four root SRVs; `b1 space1` for mesh, then for pixel; `t4 space1` for mesh, then for pixel; `t5 space1` |
//!
//! The written-view slot table (`t5`) is seen by every stage, as the view
//! slot table is; it comes last so the parameters before it keep their
//! places.
//!
//! Host constants 4-7 and the fixed-sampler table (`t4`) are each
//! program's own (fixed samplers, heap addresses), so `b1` and `t4` are a
//! parameter per translated stage, seen by that stage only. Geometry,
//! hull, domain and amplification programs are not translated, so they
//! have none.
//!
//! User data is `b0` in every set. Compute takes it as root constants, as
//! the contract says. A graphics set has a `b0` per stage, and five sets
//! of 32 root constants do not fit a root signature's 64 dwords, so there
//! each stage's `b0` is a root CBV of the same 32 dwords
//! (`crate::binding::ring`): HLSL reads a `cbuffer` at `b0` the same way
//! from either, so programs are unchanged. Both heaps are directly
//! indexed (SM 6.6), and graphics sets allow the input assembler.

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_ROOT_CONSTANTS,
    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE, D3D12_ROOT_DESCRIPTOR_FLAGS, D3D12_ROOT_DESCRIPTOR1,
    D3D12_ROOT_PARAMETER_TYPE, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
    D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER1,
    D3D12_ROOT_PARAMETER1_0, D3D12_ROOT_SIGNATURE_DESC1,
    D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
    D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED, D3D12_ROOT_SIGNATURE_FLAGS,
    D3D12_SHADER_VISIBILITY, D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_AMPLIFICATION,
    D3D12_SHADER_VISIBILITY_DOMAIN, D3D12_SHADER_VISIBILITY_GEOMETRY, D3D12_SHADER_VISIBILITY_HULL,
    D3D12_SHADER_VISIBILITY_MESH, D3D12_SHADER_VISIBILITY_PIXEL, D3D12_SHADER_VISIBILITY_VERTEX,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0,
    D3D12SerializeVersionedRootSignature, ID3D12Device, ID3D12RootSignature,
};

use crate::binding::interface::{HOST_CONSTANT_DWORDS, MAX_USER_DATA};
use crate::error::{GpuError, Result};
use crate::shader::Stage;

/// Which root signature a pipeline is made with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StageSet {
    /// A compute program.
    Compute,
    /// Vertex and pixel programs, perhaps geometry, hull and domain.
    Graphics,
    /// Mesh and pixel programs, perhaps amplification.
    Mesh,
}

/// The root parameter of each binding of a stage set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// The view slot table (`t0, space1`).
    pub view_slots: u32,
    /// The sampler slot table (`t1, space1`).
    pub sampler_slots: u32,
    /// The page table (`t2, space1`).
    pub page_table: u32,
    /// The view-stride table (`t3, space1`).
    pub view_strides: u32,
    /// The written-view slot table (`t5, space1`).
    pub written_view_slots: u32,
}

/// The stages whose user data a graphics set takes, in parameter order.
const GRAPHICS_STAGES: [Stage; 5] = [
    Stage::Vertex,
    Stage::Pixel,
    Stage::Geometry,
    Stage::Hull,
    Stage::Domain,
];

/// The stages whose user data a mesh set takes, in parameter order.
const MESH_STAGES: [Stage; 3] = [Stage::Amplification, Stage::Mesh, Stage::Pixel];

/// The stages with host constants of their own in a graphics set, in
/// parameter order: those programs are translated for.
const GRAPHICS_CONSTANTS: [Stage; 2] = [Stage::Vertex, Stage::Pixel];

/// The same for a mesh set.
const MESH_CONSTANTS: [Stage; 2] = [Stage::Mesh, Stage::Pixel];

/// The root SRVs every set has after its user data: view slots, sampler
/// slots, page table, view strides.
const TABLES: u32 = 4;

/// The register of the fixed-sampler table (`t4, space1`).
const FIXED_SAMPLER_REGISTER: u32 = 4;

/// The register of the written-view slot table (`t5, space1`).
const WRITTEN_VIEW_REGISTER: u32 = 5;

impl StageSet {
    /// The stages with a user-data parameter of their own, in order (one,
    /// compute, for the compute set).
    #[must_use]
    pub fn stages(self) -> &'static [Stage] {
        match self {
            Self::Compute => &[Stage::Compute],
            Self::Graphics => &GRAPHICS_STAGES,
            Self::Mesh => &MESH_STAGES,
        }
    }

    /// The root parameter holding `stage`'s user data, if the set has it.
    #[must_use]
    pub fn user_data(self, stage: Stage) -> Option<u32> {
        let at = self.stages().iter().position(|&s| s == stage)?;
        u32::try_from(at).ok()
    }

    /// The root parameters of the tables.
    #[must_use]
    pub fn layout(self) -> Layout {
        let first = u32::try_from(self.stages().len()).unwrap_or(0);
        let constants = u32::try_from(self.constant_stages().len()).unwrap_or(0);
        Layout {
            view_slots: first,
            sampler_slots: first + 1,
            page_table: first + 2,
            view_strides: first + 3,
            written_view_slots: first + TABLES + 2 * constants,
        }
    }

    /// The stages with host constants of their own, in parameter order.
    #[must_use]
    pub fn constant_stages(self) -> &'static [Stage] {
        match self {
            Self::Compute => &[Stage::Compute],
            Self::Graphics => &GRAPHICS_CONSTANTS,
            Self::Mesh => &MESH_CONSTANTS,
        }
    }

    /// The root parameter of `stage`'s host constants (`b1, space1`), if
    /// the set gives it some.
    #[must_use]
    pub fn host_constants(self, stage: Stage) -> Option<u32> {
        let at = self.constant_stages().iter().position(|&s| s == stage)?;
        let first = u32::try_from(self.stages().len()).ok()? + TABLES;
        Some(first + u32::try_from(at).ok()?)
    }

    /// The root parameter of `stage`'s fixed-sampler table (`t4,
    /// space1`), if the set gives it one.
    #[must_use]
    pub fn fixed_samplers(self, stage: Stage) -> Option<u32> {
        let at = self.constant_stages().iter().position(|&s| s == stage)?;
        let constants = u32::try_from(self.constant_stages().len()).ok()?;
        let first = u32::try_from(self.stages().len()).ok()? + TABLES + constants;
        Some(first + u32::try_from(at).ok()?)
    }

    /// The stage set of a pipeline with `stages`.
    #[must_use]
    pub fn of(stages: &[Stage]) -> Self {
        if stages.contains(&Stage::Compute) {
            Self::Compute
        } else if stages.contains(&Stage::Mesh) {
            Self::Mesh
        } else {
            Self::Graphics
        }
    }
}

/// The three root signatures, made once with the device.
#[derive(Debug)]
pub struct RootSignatures {
    compute: ID3D12RootSignature,
    graphics: ID3D12RootSignature,
    mesh: ID3D12RootSignature,
}

impl RootSignatures {
    /// The three for `device`.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses one (a device without
    /// directly indexed heaps).
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        Ok(Self {
            compute: make(device, StageSet::Compute)?,
            graphics: make(device, StageSet::Graphics)?,
            mesh: make(device, StageSet::Mesh)?,
        })
    }

    /// The root signature of `set`.
    #[must_use]
    pub fn get(&self, set: StageSet) -> &ID3D12RootSignature {
        match set {
            StageSet::Compute => &self.compute,
            StageSet::Graphics => &self.graphics,
            StageSet::Mesh => &self.mesh,
        }
    }
}

/// D3D12's visibility for `stage`'s user data.
fn visibility(stage: Stage) -> D3D12_SHADER_VISIBILITY {
    match stage {
        Stage::Vertex => D3D12_SHADER_VISIBILITY_VERTEX,
        Stage::Pixel => D3D12_SHADER_VISIBILITY_PIXEL,
        Stage::Geometry => D3D12_SHADER_VISIBILITY_GEOMETRY,
        Stage::Hull => D3D12_SHADER_VISIBILITY_HULL,
        Stage::Domain => D3D12_SHADER_VISIBILITY_DOMAIN,
        Stage::Amplification => D3D12_SHADER_VISIBILITY_AMPLIFICATION,
        Stage::Mesh => D3D12_SHADER_VISIBILITY_MESH,
        Stage::Compute => D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// A root descriptor of `kind` at `register` of `space`.
fn descriptor(
    kind: D3D12_ROOT_PARAMETER_TYPE,
    register: u32,
    space: u32,
    flags: D3D12_ROOT_DESCRIPTOR_FLAGS,
    seen_by: D3D12_SHADER_VISIBILITY,
) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: space,
                Flags: flags,
            },
        },
        ShaderVisibility: seen_by,
    }
}

/// `count` root constants at `register` of `space`.
fn constants(register: u32, space: u32, count: usize) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: register,
                RegisterSpace: space,
                Num32BitValues: u32::try_from(count).unwrap_or(0),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// The most parameters a set has: graphics, with five user-data CBVs,
/// four tables, two stages' host constants and fixed-sampler tables, and
/// the written-view slot table.
const MAX_PARAMETERS: usize = 14;

/// The parameters of `set`, at most [`MAX_PARAMETERS`], and how many.
fn parameters(set: StageSet) -> ([D3D12_ROOT_PARAMETER1; MAX_PARAMETERS], usize) {
    let mut out = [constants(0, 0, 0); MAX_PARAMETERS];
    let mut n = 0;
    if set == StageSet::Compute {
        out[0] = constants(0, 0, MAX_USER_DATA);
        n = 1;
    } else {
        for &stage in set.stages() {
            out[n] = descriptor(
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                0,
                0,
                D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
                visibility(stage),
            );
            n += 1;
        }
    }
    for register in 0..TABLES {
        // The tables change between draws while lists run: volatile.
        out[n] = descriptor(
            D3D12_ROOT_PARAMETER_TYPE_SRV,
            register,
            1,
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            D3D12_SHADER_VISIBILITY_ALL,
        );
        n += 1;
    }
    for &stage in set.constant_stages() {
        out[n] = constants(1, 1, HOST_CONSTANT_DWORDS);
        out[n].ShaderVisibility = visibility(stage);
        n += 1;
    }
    for &stage in set.constant_stages() {
        // A program's table is fixed while lists run, but the parameter
        // names another program's table at the next draw: volatile.
        out[n] = descriptor(
            D3D12_ROOT_PARAMETER_TYPE_SRV,
            FIXED_SAMPLER_REGISTER,
            1,
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            visibility(stage),
        );
        n += 1;
    }
    // Written between draws while lists run, as the view slot table is.
    out[n] = descriptor(
        D3D12_ROOT_PARAMETER_TYPE_SRV,
        WRITTEN_VIEW_REGISTER,
        1,
        D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
        D3D12_SHADER_VISIBILITY_ALL,
    );
    n += 1;
    (out, n)
}

/// The root signature of `set` on `device`.
fn make(device: &ID3D12Device, set: StageSet) -> Result<ID3D12RootSignature> {
    let (params, n) = parameters(set);
    let mut flags: D3D12_ROOT_SIGNATURE_FLAGS =
        D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
            | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    if set == StageSet::Graphics {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    }
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: u32::try_from(n).unwrap_or(0),
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: core::ptr::null(),
                Flags: flags,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: serializes a description whose pointers outlive the call.
    unsafe { D3D12SerializeVersionedRootSignature(&raw const desc, &raw mut blob, None) }
        .map_err(|e| GpuError::call("D3D12SerializeVersionedRootSignature", &e))?;
    let blob = blob.ok_or(GpuError::Call {
        call: "D3D12SerializeVersionedRootSignature",
        hresult: 0,
    })?;
    // SAFETY: a plain query of a live blob.
    let start = unsafe { blob.GetBufferPointer() }.cast::<u8>();
    // SAFETY: as above.
    let size = unsafe { blob.GetBufferSize() };
    // SAFETY: the blob's pointer and size name its bytes while it lives.
    let bytes = unsafe { core::slice::from_raw_parts(start, size) };
    // SAFETY: makes a root signature from bytes D3D12 just serialized.
    unsafe { device.CreateRootSignature(0, bytes) }
        .map_err(|e| GpuError::call("CreateRootSignature", &e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_set_fits_a_root_signature_and_names_its_parameters() {
        for set in [StageSet::Compute, StageSet::Graphics, StageSet::Mesh] {
            let (params, n) = parameters(set);
            let dwords: u32 = params[..n]
                .iter()
                .map(|p| {
                    if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS {
                        // SAFETY: the union holds constants for this type.
                        unsafe { p.Anonymous.Constants.Num32BitValues }
                    } else {
                        2
                    }
                })
                .sum();
            assert!(dwords <= 64, "{set:?}: {dwords} dwords");
            let last = set.constant_stages().last().copied().unwrap();
            assert_eq!(set.fixed_samplers(last).unwrap() as usize, n - 2);
            let written = set.layout().written_view_slots as usize;
            assert_eq!(written, n - 1);
            // SAFETY: the union holds a descriptor for an SRV.
            let register = unsafe { params[written].Anonymous.Descriptor.ShaderRegister };
            assert_eq!(params[written].ParameterType, D3D12_ROOT_PARAMETER_TYPE_SRV);
            assert_eq!(register, WRITTEN_VIEW_REGISTER);
            assert_eq!(
                params[written].ShaderVisibility,
                D3D12_SHADER_VISIBILITY_ALL
            );
            let first = set.constant_stages()[0];
            assert_eq!(
                set.host_constants(last).unwrap() + 1,
                set.fixed_samplers(first).unwrap()
            );
            for &stage in set.constant_stages() {
                let at = set.fixed_samplers(stage).unwrap() as usize;
                // SAFETY: the union holds a descriptor for an SRV.
                let register = unsafe { params[at].Anonymous.Descriptor.ShaderRegister };
                assert_eq!(params[at].ParameterType, D3D12_ROOT_PARAMETER_TYPE_SRV);
                assert_eq!(register, FIXED_SAMPLER_REGISTER);
                assert_eq!(params[at].ShaderVisibility, visibility(stage));
            }
            assert_eq!(
                set.layout().view_strides + 1,
                set.host_constants(set.constant_stages()[0]).unwrap()
            );
            assert_eq!(set.user_data(set.stages()[0]), Some(0));
        }
        assert_eq!(StageSet::Graphics.user_data(Stage::Pixel), Some(1));
        assert_eq!(StageSet::Graphics.user_data(Stage::Compute), None);
        assert_eq!(StageSet::Graphics.host_constants(Stage::Pixel), Some(10));
        assert_eq!(StageSet::Graphics.host_constants(Stage::Geometry), None);
        assert_eq!(StageSet::Graphics.fixed_samplers(Stage::Pixel), Some(12));
        assert_eq!(StageSet::Compute.fixed_samplers(Stage::Compute), Some(6));
        assert_eq!(StageSet::Mesh.fixed_samplers(Stage::Amplification), None);
        assert_eq!(StageSet::Compute.host_constants(Stage::Compute), Some(5));
        assert_eq!(StageSet::of(&[Stage::Mesh, Stage::Pixel]), StageSet::Mesh);
    }
}
