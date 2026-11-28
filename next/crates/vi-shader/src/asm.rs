//! A small assembler for tests: instruction words for the opcodes the IR,
//! structuring and resource tests use, built field by field as the GFX10
//! encodings lay them out, and a program builder with labels.

use crate::cfg::Cfg;
use crate::isa::{Program, WaveSize};

/// Scalar operand codes.
pub const VCC: u32 = 106;
pub const NULL: u32 = 125;
pub const EXEC: u32 = 126;
pub const LITERAL: u32 = 255;

/// The source code of VGPR `n`.
pub const fn v(n: u32) -> u32 {
    256 + n
}

/// The source code of an inline integer (-16 to 64).
pub const fn int(n: i32) -> u32 {
    if n >= 0 {
        128 + n.unsigned_abs()
    } else {
        192 + n.unsigned_abs()
    }
}

pub mod op {
    //! Opcode numbers.
    pub const S_MOV_B32: u32 = 0x03;
    pub const S_MOV_B64: u32 = 0x04;
    pub const S_WQM_B64: u32 = 0x0a;
    pub const S_GETPC_B64: u32 = 0x1f;
    pub const S_AND_SAVEEXEC_B64: u32 = 0x24;
    pub const S_OR_SAVEEXEC_B64: u32 = 0x25;
    pub const S_AND_SAVEEXEC_B32: u32 = 0x3c;

    pub const S_ADD_U32: u32 = 0x00;
    pub const S_ADDC_U32: u32 = 0x04;
    pub const S_AND_B64: u32 = 0x0f;
    pub const S_OR_B32: u32 = 0x10;
    pub const S_OR_B64: u32 = 0x11;
    pub const S_XOR_B64: u32 = 0x13;
    pub const S_ANDN2_B64: u32 = 0x15;
    pub const S_LSHL_B32: u32 = 0x1e;

    pub const S_CMP_EQ_U32: u32 = 0x06;
    pub const S_CMP_LG_U32: u32 = 0x07;

    pub const S_ENDPGM: u32 = 0x01;
    pub const S_BRANCH: u32 = 0x02;
    pub const S_CBRANCH_SCC0: u32 = 0x04;
    pub const S_CBRANCH_SCC1: u32 = 0x05;
    pub const S_CBRANCH_VCCZ: u32 = 0x06;
    pub const S_CBRANCH_EXECZ: u32 = 0x08;
    pub const S_CBRANCH_EXECNZ: u32 = 0x09;
    pub const S_WAITCNT: u32 = 0x0c;
    pub const S_CALL_B64: u32 = 0x16;

    pub const V_MOV_B32: u32 = 0x01;
    pub const V_READFIRSTLANE_B32: u32 = 0x02;
    pub const V_CNDMASK_B32: u32 = 0x01;
    pub const V_ADD_F32: u32 = 0x03;
    pub const V_MUL_F32: u32 = 0x08;
    pub const V_CMP_LT_F32: u32 = 0x01;
    pub const V_CMP_GT_F32: u32 = 0x04;
    pub const V_CMP_EQ_U32: u32 = 0xc2;
    pub const V_CMPX_EQ_U32: u32 = 0xd2;
    pub const V_READLANE_B32: u32 = 0x360;
    pub const V_MBCNT_LO_U32_B32: u32 = 0x365;

    pub const S_LOAD_DWORDX4: u32 = 0x02;
    pub const S_LOAD_DWORDX8: u32 = 0x03;
    pub const S_BUFFER_LOAD_DWORD: u32 = 0x08;

    pub const BUFFER_LOAD_DWORD: u32 = 0x0c;
    pub const IMAGE_SAMPLE: u32 = 0x20;
    pub const DS_READ_B32: u32 = 0x36;
}

pub fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0x17D << 23 | dst << 16 | op << 8 | src
}

pub fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0b10 << 30 | op << 23 | dst << 16 | b << 8 | a
}

pub fn sopc(op: u32, a: u32, b: u32) -> u32 {
    0x17E << 23 | op << 16 | b << 8 | a
}

pub fn sopk(op: u32, dst: u32, imm: u16) -> u32 {
    0xB << 28 | op << 23 | dst << 16 | u32::from(imm)
}

pub fn sopp(op: u32, imm: u16) -> u32 {
    0x17F << 23 | op << 16 | u32::from(imm)
}

pub fn vop1(op: u32, vdst: u32, src: u32) -> u32 {
    0x3F << 25 | vdst << 17 | op << 9 | src
}

pub fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

pub fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x3E << 25 | op << 17 | vsrc1 << 9 | src0
}

/// A VOP3 instruction: `vdst` is a VGPR number or, for compares, an SGPR
/// code; sources are 9-bit source codes.
pub fn vop3(op: u32, vdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0x35 << 26 | op << 16 | vdst,
        src[0] | src[1] << 9 | src[2] << 18,
    ]
}

/// `s_load_*` / `s_buffer_load_*` with an immediate byte offset.
pub fn smem(op: u32, sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | op << 18 | sdata << 6 | sbase >> 1,
        NULL << 25 | offset,
    ]
}

/// A MUBUF access with VADDR an offset (`offen`).
pub fn mubuf(op: u32, vdata: u32, vaddr: u32, srsrc: u32, soffset: u32) -> [u32; 2] {
    [
        0x38 << 26 | (op >> 7) << 25 | (op & 0x7F) << 18 | 1 << 12,
        soffset << 24 | (srsrc >> 2) << 16 | vdata << 8 | vaddr,
    ]
}

/// A 2D MIMG access reading all four channels.
pub fn mimg(op: u32, vdata: u32, vaddr: u32, srsrc: u32, ssamp: u32) -> [u32; 2] {
    [
        0x3C << 26 | (op & 0x7F) << 18 | 0xF << 8 | 1 << 3 | op >> 7,
        (ssamp >> 2) << 21 | (srsrc >> 2) << 16 | vdata << 8 | vaddr,
    ]
}

/// A DS access.
pub fn ds(op: u32, vdst: u32, addr: u32) -> [u32; 2] {
    [0x36 << 26 | op << 18, vdst << 24 | addr]
}

/// An export of four VGPRs from `first` to MRT 0.
pub fn exp_mrt0(first: u32) -> [u32; 2] {
    [
        0x3E << 26 | 1 << 12 | 1 << 11 | 0xF,
        first | (first + 1) << 8 | (first + 2) << 16 | (first + 3) << 24,
    ]
}

/// A program under construction: words, labels and branches to them.
#[derive(Default)]
pub struct Asm {
    words: Vec<u32>,
    labels: Vec<(&'static str, usize)>,
    fixups: Vec<(usize, &'static str)>,
}

impl Asm {
    pub fn new() -> Self {
        Asm::default()
    }

    /// Appends instruction words.
    pub fn i(&mut self, words: &[u32]) -> &mut Self {
        self.words.extend_from_slice(words);
        self
    }

    /// Appends one word.
    pub fn w(&mut self, word: u32) -> &mut Self {
        self.words.push(word);
        self
    }

    /// Places a label here.
    pub fn label(&mut self, name: &'static str) -> &mut Self {
        self.labels.push((name, self.words.len()));
        self
    }

    /// A SOPP branch (`s_branch`, `s_cbranch_*`) to `label`.
    pub fn branch(&mut self, op: u32, label: &'static str) -> &mut Self {
        self.fixups.push((self.words.len(), label));
        self.words.push(sopp(op, 0));
        self
    }

    /// `s_endpgm`.
    pub fn end(&mut self) -> &mut Self {
        self.w(sopp(op::S_ENDPGM, 0))
    }

    /// The words, with branch offsets filled in.
    pub fn words(&self) -> Vec<u32> {
        let mut out = self.words.clone();
        for &(at, label) in &self.fixups {
            let target = self
                .labels
                .iter()
                .find(|l| l.0 == label)
                .unwrap_or_else(|| panic!("no label {label}"))
                .1;
            let delta = i64::try_from(target).unwrap() - i64::try_from(at).unwrap() - 1;
            let imm = i16::try_from(delta).unwrap().cast_unsigned();
            out[at] |= u32::from(imm);
        }
        out
    }

    /// The decoded program and its graph.
    pub fn build(&self, wave: WaveSize) -> (Program, Cfg) {
        let program = Program::decode(&self.words(), wave).expect("the program decodes");
        let cfg = Cfg::build(&program).expect("the graph builds");
        (program, cfg)
    }
}
