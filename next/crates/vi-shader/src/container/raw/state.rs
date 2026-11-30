//! A raw graphics pipeline's state blob (the registers it sets) and its
//! layout blob (formats, samples, topology type, input layout).
//!
//! **State.** Dword 1 says the layout: 4 for a vertex and a pixel program
//! ([`StateKind::Vertex`]), 6 for a mesh and a pixel program
//! ([`StateKind::Mesh`]), whose registers from `SPI_PS_INPUT_ENA` on sit
//! 0x54 bytes later. In the vertex layout (offsets in bytes):
//!
//! ```text
//! 0x038 SPI_SHADER_PGM_RSRC1_PS, RSRC2_PS    0x04c RSRC1_VS, RSRC2_VS
//! 0x058 SPI_PS_INPUT_ENA     0x05c SPI_PS_IN_CONTROL (bit 15: 32 lanes)
//! 0x068 DB_SHADER_CONTROL    0x070 SPI_SHADER_COL_FORMAT
//! 0x078 CB_SHADER_MASK       0x07c CB_COLOR_CONTROL
//! 0x090 SPI_SHADER_POS_FORMAT  0x098 PA_CL_VS_OUT_CNTL
//! 0x09c PA_CL_CLIP_CNTL      0x0a0 PA_SU_SC_MODE_CNTL
//! 0x0ac PA_SU_POLY_OFFSET_CLAMP, FRONT_SCALE, FRONT_OFFSET
//! 0x0b8 DB_DEPTH_CONTROL     0x0bc DB_STENCIL_CONTROL
//! 0x0c0 DB_STENCILREFMASK, DB_STENCILREFMASK_BF
//! 0x0cc CB_TARGET_MASK       0x0d0 CB_BLEND0_CONTROL .. CB_BLEND7_CONTROL
//! 0x170 SPI_PS_INPUT_CNTL_0 .., as many as SPI_PS_IN_CONTROL's
//!       NUM_INTERP; dwords of no known kind follow
//! ```
//!
//! In the mesh layout the pixel program's `RSRC1`/`RSRC2` are at 0x04c and
//! the mesh program's at 0x060, and the mesh program's subgroup registers
//! sit between them and `SPI_PS_INPUT_ENA`:
//!
//! ```text
//! 0x060 SPI_SHADER_PGM_RSRC1_GS, RSRC2_GS (bits 19-26: LDS, 512-byte
//!       granules)
//! 0x070 VGT_GS_ONCHIP_CNTL: ES_VERTS_PER_SUBGRP (bits 0-10),
//!       GS_PRIMS_PER_SUBGRP (11-21), GS_INST_PRIMS_IN_SUBGRP (22-31)
//! 0x088 VGT_GS_OUT_PRIM_TYPE: 1 lines, 2 triangles
//! ```
//!
//! The pixel inputs (`SPI_PS_INPUT_CNTL_0` on, from 0x1c4) are as many as
//! `NUM_INTERP` there too; dword 3 of the blob holds that count rounded
//! up to an even one in both layouts (in its low byte, with 0x40 added in
//! the vertex layout). Where they start is known from the pixel programs
//! (9,067 distinct ones with inputs): from there each input but the first
//! reads the parameter of its own number (30,403 of 30,403), every one a
//! program interpolates at 16 bits (8,679) is marked so and none it only
//! interpolates at 32 bits (17,849) is, and every one it only reads
//! uninterpolated (3,874) is flat. One dword on, where they were first
//! taken to start, none of these holds, and the last is a dword past them.
//!
//! Each was matched to its register by its values over the title's
//! pipelines (the fields' meanings in the hardware's register reference):
//! `VGT_GS_ONCHIP_CNTL` by its three fields, each 128 in every one of the
//! title's 12,062 raw mesh pipelines, as every container mesh program of
//! the title has 128 lanes, vertices and primitives; the primitive type
//! by its value, 2 in every one (triangles, as every container mesh
//! program's). The blob's other dwords are not read; between those named
//! here, the mesh layout's every pipeline holds the same values.
//!
//! **Layout** (offsets in bytes): 0x10 the eight render target formats, a
//! byte each; 0x1c the sample mask; 0x24 the depth format, the render
//! target count and the primitive topology type, a byte each; 0x28 the
//! sample count and quality; 0x4c the input element count, then the
//! elements: a u32 name length (its NUL included), the name, then u32
//! semantic index, format, input slot, byte offset, classification and
//! step rate, packed with no padding.

use super::super::{Bytes, ContainerError, limit};
use super::{RawError, UNREAD_NO_MESH, UNREAD_NO_VERTEX};

/// The most input elements read.
pub const MAX_ELEMENTS: u32 = 32;
/// The longest element name read, its NUL included.
pub const MAX_NAME_BYTES: u32 = 64;
/// The most `SPI_PS_INPUT_CNTL` registers.
pub const MAX_PS_INPUTS: u32 = 32;

/// Where `SPI_PS_INPUT_ENA` and the registers after it move in the mesh
/// layout.
const MESH_SHIFT: usize = 0x54;
/// The first register that moves.
const SHIFTED_FROM: usize = 0x058;
const PS_RSRC1: usize = 0x038;
const VS_RSRC1: usize = 0x04c;
const MESH_PS_RSRC1: usize = 0x04c;
const MESH_GS_RSRC1: usize = 0x060;
const MESH_ONCHIP_CNTL: usize = 0x070;
const MESH_PRIM_TYPE: usize = 0x088;
const PS_INPUT_ENA: usize = 0x058;
const PS_IN_CONTROL: usize = 0x05c;
const DB_SHADER_CONTROL: usize = 0x068;
const COL_FORMAT: usize = 0x070;
const CB_SHADER_MASK: usize = 0x078;
const VS_OUT_CNTL: usize = 0x098;
const CLIP_CNTL: usize = 0x09c;
const SC_MODE_CNTL: usize = 0x0a0;
const POLY_OFFSET: usize = 0x0ac;
const DEPTH_CONTROL: usize = 0x0b8;
const STENCIL_CONTROL: usize = 0x0bc;
const STENCIL_REF_MASK: usize = 0x0c0;
const TARGET_MASK: usize = 0x0cc;
const BLEND_CONTROL: usize = 0x0d0;
const PS_INPUT_CNTL: usize = 0x170;

/// Which programs a state blob is laid out for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateKind {
    /// A vertex and a pixel program.
    Vertex,
    /// A mesh and a pixel program.
    Mesh,
}

/// What a mesh program's subgroup registers say: the most vertices and
/// primitives one group outputs, and their type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshGroup {
    /// `ES_VERTS_PER_SUBGRP`.
    pub vertices: u32,
    /// `GS_PRIMS_PER_SUBGRP`.
    pub primitives: u32,
    /// `VGT_GS_OUT_PRIM_TYPE`: 0 points, 1 lines, 2 triangles.
    pub topology: u32,
}

impl MeshGroup {
    /// The lanes of one group: one per vertex and one per primitive, so
    /// the larger count.
    #[must_use]
    pub fn lanes(&self) -> u32 {
        self.vertices.max(self.primitives)
    }
}

/// A graphics state blob, checked to hold its fixed registers.
#[derive(Debug, Clone, Copy)]
pub struct Registers<'a> {
    kind: StateKind,
    data: Bytes<'a>,
}

impl<'a> Registers<'a> {
    /// The registers of state blob `data`.
    ///
    /// # Errors
    /// [`ContainerError`] for a blob too short or of an unknown layout.
    pub fn parse(data: &'a [u8]) -> Result<Self, ContainerError> {
        let bytes = Bytes::new(data, "graphics state");
        let kind = match bytes.u32(4)? {
            4 => StateKind::Vertex,
            6 => StateKind::Mesh,
            found => {
                return Err(ContainerError::Version {
                    what: "graphics state",
                    found,
                });
            }
        };
        let registers = Self { kind, data: bytes };
        // The last fixed register is in bounds, so every fixed one is.
        registers.at(BLEND_CONTROL + 7 * 4)?;
        Ok(registers)
    }

    /// The layout.
    #[must_use]
    pub fn kind(&self) -> StateKind {
        self.kind
    }

    /// The register at `offset` of the vertex layout.
    fn at(&self, offset: usize) -> Result<u32, ContainerError> {
        let shift = match self.kind {
            StateKind::Mesh if offset >= SHIFTED_FROM => MESH_SHIFT,
            StateKind::Vertex | StateKind::Mesh => 0,
        };
        self.data.u32(offset + shift)
    }

    /// `SPI_SHADER_PGM_RSRC1_PS`.
    ///
    /// # Errors
    /// [`ContainerError`] past the blob's end.
    pub fn ps_rsrc1(&self) -> Result<u32, ContainerError> {
        match self.kind {
            StateKind::Vertex => self.data.u32(PS_RSRC1),
            StateKind::Mesh => self.data.u32(MESH_PS_RSRC1),
        }
    }

    /// `SPI_SHADER_PGM_RSRC2_PS`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn ps_rsrc2(&self) -> Result<u32, ContainerError> {
        match self.kind {
            StateKind::Vertex => self.data.u32(PS_RSRC1 + 4),
            StateKind::Mesh => self.data.u32(MESH_PS_RSRC1 + 4),
        }
    }

    /// `SPI_SHADER_PGM_RSRC1_VS`.
    ///
    /// # Errors
    /// [`RawError::Unread`] in the mesh layout, which has no vertex
    /// program.
    pub fn vs_rsrc1(&self) -> Result<u32, RawError> {
        match self.kind {
            StateKind::Vertex => Ok(self.data.u32(VS_RSRC1)?),
            StateKind::Mesh => Err(RawError::Unread(UNREAD_NO_VERTEX)),
        }
    }

    /// The mesh program's `SPI_SHADER_PGM_RSRC1_GS` and `RSRC2_GS`.
    ///
    /// # Errors
    /// [`RawError::Unread`] in the vertex layout.
    pub fn mesh_rsrc(&self) -> Result<[u32; 2], RawError> {
        match self.kind {
            StateKind::Mesh => Ok([
                self.data.u32(MESH_GS_RSRC1)?,
                self.data.u32(MESH_GS_RSRC1 + 4)?,
            ]),
            StateKind::Vertex => Err(RawError::Unread(UNREAD_NO_MESH)),
        }
    }

    /// The mesh program's subgroup registers.
    ///
    /// # Errors
    /// [`RawError::Unread`] in the vertex layout.
    pub fn mesh_group(&self) -> Result<MeshGroup, RawError> {
        if self.kind != StateKind::Mesh {
            return Err(RawError::Unread(UNREAD_NO_MESH));
        }
        let onchip = self.data.u32(MESH_ONCHIP_CNTL)?;
        Ok(MeshGroup {
            vertices: onchip & 0x7FF,
            primitives: onchip >> 11 & 0x7FF,
            topology: self.data.u32(MESH_PRIM_TYPE)?,
        })
    }

    /// `SPI_PS_INPUT_ENA`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn ps_input_ena(&self) -> Result<u32, ContainerError> {
        self.at(PS_INPUT_ENA)
    }

    /// `SPI_PS_IN_CONTROL`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn ps_in_control(&self) -> Result<u32, ContainerError> {
        self.at(PS_IN_CONTROL)
    }

    /// `SPI_PS_INPUT_CNTL_0` and on, one per interpolated input.
    ///
    /// # Errors
    /// [`RawError::Malformed`] past the blob's end.
    pub fn ps_inputs(&self) -> Result<Vec<u32>, RawError> {
        let count = self.ps_in_control()? & 0x3F;
        limit("pixel inputs", u64::from(count), u64::from(MAX_PS_INPUTS))?;
        (0..usize::try_from(count).unwrap_or(0))
            .map(|k| Ok(self.at(PS_INPUT_CNTL + 4 * k)?))
            .collect()
    }

    /// `DB_SHADER_CONTROL`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn db_shader_control(&self) -> Result<u32, ContainerError> {
        self.at(DB_SHADER_CONTROL)
    }

    /// `SPI_SHADER_COL_FORMAT`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn col_format(&self) -> Result<u32, ContainerError> {
        self.at(COL_FORMAT)
    }

    /// `CB_SHADER_MASK`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn cb_shader_mask(&self) -> Result<u32, ContainerError> {
        self.at(CB_SHADER_MASK)
    }

    /// `PA_CL_VS_OUT_CNTL`: which clip and cull distances the vertex or
    /// mesh program exports.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn vs_out_cntl(&self) -> Result<u32, ContainerError> {
        self.at(VS_OUT_CNTL)
    }

    /// `PA_CL_CLIP_CNTL`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn clip_cntl(&self) -> Result<u32, ContainerError> {
        self.at(CLIP_CNTL)
    }

    /// `PA_SU_SC_MODE_CNTL`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn sc_mode_cntl(&self) -> Result<u32, ContainerError> {
        self.at(SC_MODE_CNTL)
    }

    /// `PA_SU_POLY_OFFSET_CLAMP`, `FRONT_SCALE` and `FRONT_OFFSET`, as the
    /// floats they hold.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn poly_offset(&self) -> Result<[f32; 3], ContainerError> {
        Ok([
            f32::from_bits(self.at(POLY_OFFSET)?),
            f32::from_bits(self.at(POLY_OFFSET + 4)?),
            f32::from_bits(self.at(POLY_OFFSET + 8)?),
        ])
    }

    /// `DB_DEPTH_CONTROL`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn depth_control(&self) -> Result<u32, ContainerError> {
        self.at(DEPTH_CONTROL)
    }

    /// `DB_STENCIL_CONTROL`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn stencil_control(&self) -> Result<u32, ContainerError> {
        self.at(STENCIL_CONTROL)
    }

    /// `DB_STENCILREFMASK` (front) and `DB_STENCILREFMASK_BF`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn stencil_ref_mask(&self) -> Result<[u32; 2], ContainerError> {
        Ok([self.at(STENCIL_REF_MASK)?, self.at(STENCIL_REF_MASK + 4)?])
    }

    /// `CB_TARGET_MASK`.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn target_mask(&self) -> Result<u32, ContainerError> {
        self.at(TARGET_MASK)
    }

    /// `CB_BLEND<target>_CONTROL`, for targets 0 to 7.
    ///
    /// # Errors
    /// As [`Registers::ps_rsrc1`].
    pub fn blend_control(&self, target: usize) -> Result<u32, ContainerError> {
        self.at(BLEND_CONTROL + 4 * target.min(7))
    }
}

/// One input element of a layout blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutElement {
    /// The semantic name.
    pub name: String,
    /// The semantic index.
    pub index: u32,
    /// The format (a DXGI number).
    pub format: u32,
    /// The input slot.
    pub slot: u32,
    /// The byte offset in its slot.
    pub offset: u32,
    /// 0 per vertex, 1 per instance.
    pub class: u32,
    /// The instance step rate.
    pub step: u32,
}

/// A graphics pipeline's layout blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// Render target formats (DXGI numbers, 0 none).
    pub targets: [u8; 8],
    /// How many render targets.
    pub target_count: u8,
    /// The depth format (a DXGI or console number, 0 none).
    pub depth_format: u8,
    /// The sample mask.
    pub sample_mask: u32,
    /// The sample count and quality.
    pub samples: [u32; 2],
    /// D3D12's primitive topology type.
    pub topology_type: u8,
    /// The input elements.
    pub elements: Vec<LayoutElement>,
}

impl Layout {
    /// Parses layout blob `data`.
    ///
    /// # Errors
    /// [`ContainerError`] when it does not parse.
    pub fn parse(data: &[u8]) -> Result<Layout, ContainerError> {
        let b = Bytes::new(data, "graphics layout");
        let mut targets = [0; 8];
        for (k, t) in targets.iter_mut().enumerate() {
            *t = b.u8(0x10 + k)?;
        }
        let count = b.u32(0x4c)?;
        limit("input elements", u64::from(count), u64::from(MAX_ELEMENTS))?;
        let mut elements = Vec::new();
        let mut at = 0x50;
        for _ in 0..count {
            let (element, next) = element(b, at)?;
            elements.push(element);
            at = next;
        }
        Ok(Layout {
            targets,
            depth_format: b.u8(0x24)?,
            target_count: b.u8(0x25)?.min(8),
            topology_type: b.u8(0x26)?,
            sample_mask: b.u32(0x1c)?,
            samples: [b.u32(0x28)?, b.u32(0x2c)?],
            elements,
        })
    }
}

/// The element at `at` and where the next one starts.
fn element(b: Bytes<'_>, at: usize) -> Result<(LayoutElement, usize), ContainerError> {
    let len = b.u32(at)?;
    limit("an element name", u64::from(len), u64::from(MAX_NAME_BYTES))?;
    let len = usize::try_from(len).unwrap_or(0);
    let raw = b.slice(at as u64 + 4, len as u64)?;
    let name = raw.split(|&c| c == 0).next().unwrap_or_default();
    let name = String::from_utf8(name.to_vec())
        .map_err(|_| ContainerError::Malformed("an element name that is not UTF-8"))?;
    let field = |k: usize| b.u32(at + 4 + len + 4 * k);
    let element = LayoutElement {
        name,
        index: field(0)?,
        format: field(1)?,
        slot: field(2)?,
        offset: field(3)?,
        class: field(4)?,
        step: field(5)?,
    };
    Ok((element, at + 4 + len + 24))
}
