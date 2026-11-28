//! One instruction from its words: the encoding, the opcode, the length and
//! the operand fields of every family except the vector ALU (`valu`).
//!
//! Field layouts follow AMD's RDNA 2 ISA reference. Operand sizes come from
//! the opcode's shape (`shape`), never from its name.

use super::fields::{Buffer, Cache, Ds, Exp, Fields, Flat, Image, ImageAddress, MAX_NSA_ADDRESSES};
use super::fields::{Salu, Smem, Sopk, Sopp, Vintrp};
use super::operand::{CodeError, LITERAL, NULL, Operand, scalar, source, vgpr};
use super::shape::{
    BufferKind, BufferShape, DsShape, FlatKind, FlatShape, ImageKind, ImageShape, OpInfo,
    SaluShape, Shape, SmemKind, SmemShape, SopkForm, VintrpForm, image_extras, valu_flags,
};
use super::{
    DecodeError, Encoding, Instruction, MAX_WORDS, WaveSize, bit, bits, bits8, bits16, lookup,
};
use super::{shape, valu};

/// What decoding one instruction needs to know.
pub(crate) struct Context<'a> {
    /// The instruction's words: its first dword, then whatever follows.
    pub words: &'a [u32],
    pub offset: u32,
    pub wave: WaveSize,
}

impl Context<'_> {
    /// Dword `i` of the instruction.
    pub fn word(&self, i: usize) -> Result<u32, DecodeError> {
        self.words.get(i).copied().ok_or(DecodeError::Truncated {
            offset: self.offset,
        })
    }

    /// The operand for source `code`; `literal` is the literal dword's index.
    pub fn source(
        &self,
        code: u16,
        count: u8,
        literal: Option<usize>,
    ) -> Result<Operand, DecodeError> {
        let lit = literal.and_then(|i| self.words.get(i).copied());
        source(code, count, lit).map_err(|e| self.code_error(e))
    }

    pub fn code_error(&self, e: CodeError) -> DecodeError {
        match e {
            CodeError::Reserved(code) => DecodeError::ReservedOperand {
                offset: self.offset,
                code,
            },
            CodeError::NoLiteral => DecodeError::InvalidForm {
                offset: self.offset,
                what: "a literal where none is allowed",
            },
        }
    }

    pub fn invalid(&self, what: &'static str) -> DecodeError {
        DecodeError::InvalidForm {
            offset: self.offset,
            what,
        }
    }
}

/// Decodes the instruction at the start of `words`, which is at byte
/// `offset` of its program. `words` may hold more than the instruction.
///
/// # Errors
///
/// [`DecodeError`] if the words are not a valid instruction.
pub fn decode_at(words: &[u32], offset: u32, wave: WaveSize) -> Result<Instruction, DecodeError> {
    let cx = Context {
        words,
        offset,
        wave,
    };
    let w0 = cx.word(0)?;
    let encoding = classify(w0).ok_or(DecodeError::UnknownEncoding { offset, word: w0 })?;
    let opcode = opcode(&cx, encoding, w0)?;
    let op = if encoding == Encoding::Exp {
        &shape::EXP
    } else {
        lookup(encoding, opcode).ok_or(DecodeError::UnknownOpcode {
            offset,
            encoding,
            opcode,
        })?
    };
    let len = length(&cx, encoding, op, w0)?;
    let mut buf = [0; MAX_WORDS];
    for (i, slot) in buf.iter_mut().enumerate().take(len) {
        *slot = cx.word(i)?;
    }
    let fields = fields(&cx, encoding, op)?;
    Ok(Instruction {
        offset,
        encoding,
        op,
        fields,
        words: buf,
        len: u8::try_from(len).map_err(|_| cx.invalid("instruction too long"))?,
    })
}

/// The encoding of a first dword.
fn classify(w: u32) -> Option<Encoding> {
    if w >> 31 == 0 {
        return Some(match w >> 25 {
            0x3F => Encoding::Vop1,
            0x3E => Encoding::Vopc,
            _ => Encoding::Vop2,
        });
    }
    if w >> 30 == 0b10 {
        return Some(match w >> 23 {
            0x17D => Encoding::Sop1,
            0x17E => Encoding::Sopc,
            0x17F => Encoding::Sopp,
            _ if w >> 28 == 0b1011 => Encoding::Sopk,
            _ => Encoding::Sop2,
        });
    }
    Some(match w >> 26 {
        0x32 => Encoding::Vintrp,
        0x33 if bits(w, 23, 3) == 0 => Encoding::Vop3p,
        0x35 => Encoding::Vop3,
        0x36 => Encoding::Ds,
        0x37 => match bits(w, 14, 2) {
            0 => Encoding::Flat,
            1 => Encoding::Scratch,
            2 => Encoding::Global,
            _ => return None,
        },
        0x38 => Encoding::Mubuf,
        0x3A => Encoding::Mtbuf,
        0x3C => Encoding::Mimg,
        0x3D => Encoding::Smem,
        0x3E => Encoding::Exp,
        _ => return None,
    })
}

/// The opcode field of `encoding`.
fn opcode(cx: &Context<'_>, encoding: Encoding, w: u32) -> Result<u16, DecodeError> {
    Ok(match encoding {
        Encoding::Sop2 => bits16(w, 23, 7),
        Encoding::Sopk => bits16(w, 23, 5),
        Encoding::Sop1 => bits16(w, 8, 8),
        Encoding::Sopc | Encoding::Sopp | Encoding::Vop3p => bits16(w, 16, 7),
        Encoding::Smem | Encoding::Ds => bits16(w, 18, 8),
        Encoding::Vop2 => bits16(w, 25, 6),
        Encoding::Vop1 => bits16(w, 9, 8),
        Encoding::Vopc => bits16(w, 17, 8),
        Encoding::Vop3 => bits16(w, 16, 10),
        Encoding::Vintrp => bits16(w, 16, 2),
        Encoding::Flat | Encoding::Global | Encoding::Scratch => bits16(w, 18, 7),
        Encoding::Mubuf => bits16(w, 18, 7) | bits16(w, 25, 1) << 7,
        Encoding::Mtbuf => bits16(w, 16, 3) | bits16(cx.word(1)?, 21, 1) << 3,
        Encoding::Mimg => bits16(w, 18, 7) | bits16(w, 0, 1) << 7,
        Encoding::Exp => 0,
    })
}

/// Dwords of the instruction.
fn length(cx: &Context<'_>, encoding: Encoding, op: &OpInfo, w: u32) -> Result<usize, DecodeError> {
    let literal = |codes: &[u32]| 1 + usize::from(codes.contains(&0xFF));
    Ok(match encoding {
        Encoding::Sop1 => literal(&[bits(w, 0, 8)]),
        Encoding::Sop2 | Encoding::Sopc => literal(&[bits(w, 0, 8), bits(w, 8, 8)]),
        Encoding::Sopk => 1 + usize::from(op.shape == Shape::Sopk(SopkForm::SetRegImm32)),
        Encoding::Sopp | Encoding::Vintrp => 1,
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc => valu::e32_length(op, w),
        Encoding::Vop3 | Encoding::Vop3p => {
            let w1 = cx.word(1)?;
            // An interpolation opcode's SRC0 holds an attribute, not a source.
            let interp = matches!(op.shape, Shape::Valu(s) if s.has(valu_flags::INTERP));
            let src0 = if interp { 0 } else { bits(w1, 0, 9) };
            1 + literal(&[src0, bits(w1, 9, 9), bits(w1, 18, 9)])
        }
        // Bits 2:1 count the extra dwords of non-sequential addresses.
        Encoding::Mimg => 2 + usize::from(bits8(w, 1, 2)),
        _ => 2,
    })
}

fn fields(cx: &Context<'_>, encoding: Encoding, op: &OpInfo) -> Result<Fields, DecodeError> {
    let w0 = cx.word(0)?;
    Ok(match op.shape {
        Shape::Salu(s) => Fields::Salu(salu(cx, encoding, s, w0)?),
        Shape::Sopk(form) => Fields::Sopk(sopk(cx, form, w0)?),
        Shape::Sopp(_) => Fields::Sopp(Sopp {
            imm: bits16(w0, 0, 16),
        }),
        Shape::Smem(s) => Fields::Smem(smem(cx, s, w0)?),
        Shape::Valu(s) => Fields::Valu(valu::fields(cx, encoding, s)?),
        Shape::Vintrp(form) => Fields::Vintrp(vintrp(form, w0)),
        Shape::Ds(s) => Fields::Ds(ds(s, w0, cx.word(1)?)),
        Shape::Buffer(s) => Fields::Buffer(buffer(cx, encoding, s, w0)?),
        Shape::Image(s) => Fields::Image(image(cx, s, w0)?),
        Shape::Flat(s) => Fields::Flat(flat(encoding, s, w0, cx.word(1)?)),
        Shape::Exp => Fields::Exp(exp(w0, cx.word(1)?)),
    })
}

fn salu(cx: &Context<'_>, encoding: Encoding, s: SaluShape, w: u32) -> Result<Salu, DecodeError> {
    let src = |i: usize, lo: u32| -> Result<Option<Operand>, DecodeError> {
        match s.src[i] {
            0 => Ok(None),
            n => cx.source(bits16(w, lo, 8), n, Some(1)).map(Some),
        }
    };
    let dst = (s.dst > 0 && encoding != Encoding::Sopc).then(|| scalar(bits8(w, 16, 7), s.dst));
    Ok(Salu {
        dst,
        src: [src(0, 0)?, src(1, 8)?],
    })
}

fn sopk(cx: &Context<'_>, form: SopkForm, w: u32) -> Result<Sopk, DecodeError> {
    let dwords = if form == SopkForm::Call { 2 } else { 1 };
    let reg = match form {
        SopkForm::Imm | SopkForm::SetRegImm32 => None,
        _ => Some(scalar(bits8(w, 16, 7), dwords)),
    };
    let literal = match form {
        SopkForm::SetRegImm32 => Some(cx.word(1)?),
        _ => None,
    };
    Ok(Sopk {
        reg,
        imm: bits16(w, 0, 16),
        literal,
    })
}

fn smem(cx: &Context<'_>, s: SmemShape, w0: u32) -> Result<Smem, DecodeError> {
    let w1 = cx.word(1)?;
    let sdata = bits8(w0, 6, 7);
    let data = match s.kind {
        SmemKind::Probe => Some(Operand::Imm(sdata)),
        SmemKind::NoOperand | SmemKind::AddressOnly => None,
        _ => Some(scalar(sdata, s.data)),
    };
    let base = (s.base > 0).then(|| scalar(bits8(w0, 0, 6) << 1, s.base));
    let soffset = bits8(w1, 25, 7);
    // The offset is a signed 21-bit field.
    let offset = i32::from_ne_bytes((w1 << 11).to_ne_bytes()) >> 11;
    // Probes have no cache policy.
    let policy = s.kind != SmemKind::Probe;
    Ok(Smem {
        data,
        base,
        offset,
        soffset: (soffset != NULL).then(|| scalar(soffset, 1)),
        cache: Cache {
            glc: policy && bit(w0, 16),
            slc: false,
            dlc: policy && bit(w0, 14),
        },
    })
}

fn vintrp(form: VintrpForm, w: u32) -> Vintrp {
    let vsrc = bits8(w, 0, 8);
    Vintrp {
        dst: vgpr(bits8(w, 18, 8), 1),
        src: match form {
            VintrpForm::Mov => Operand::InterpParam(vsrc),
            VintrpForm::P1 | VintrpForm::P2 => vgpr(vsrc, 1),
        },
        attr: Operand::Attr {
            index: bits8(w, 10, 6),
            chan: bits8(w, 8, 2),
            high: false,
        },
    }
}

fn ds(s: DsShape, w0: u32, w1: u32) -> Ds {
    let data =
        |i: u8| (i < s.data).then(|| vgpr(bits8(w1, 8 + 8 * u32::from(i), 8), s.data_dwords));
    Ds {
        dst: (s.ret > 0).then(|| vgpr(bits8(w1, 24, 8), s.ret)),
        addr: s.addr.then(|| vgpr(bits8(w1, 0, 8), 1)),
        data: [data(0), data(1)],
        offset0: bits8(w0, 0, 8),
        offset1: bits8(w0, 8, 8),
        gds: bit(w0, 17),
    }
}

fn buffer(
    cx: &Context<'_>,
    encoding: Encoding,
    s: BufferShape,
    w0: u32,
) -> Result<Buffer, DecodeError> {
    let w1 = cx.word(1)?;
    let (offen, idxen, tfe) = (bit(w0, 12), bit(w0, 13), bit(w1, 23));
    let mtbuf = encoding == Encoding::Mtbuf;
    let addr_dwords = u8::from(offen) + u8::from(idxen);
    let data_dwords = s.data + u8::from(tfe && s.kind == BufferKind::Load);
    let soffset = bits16(w1, 24, 8);
    if soffset == LITERAL {
        return Err(cx.invalid("a literal buffer offset"));
    }
    Ok(Buffer {
        data: (s.kind != BufferKind::Invalidate).then(|| vgpr(bits8(w1, 8, 8), data_dwords)),
        addr: (addr_dwords > 0).then(|| vgpr(bits8(w1, 0, 8), addr_dwords)),
        rsrc: scalar(bits8(w1, 16, 5) << 2, 4),
        soffset: cx.source(soffset, 1, None)?,
        offset: bits16(w0, 0, 12),
        offen,
        idxen,
        format: mtbuf.then(|| bits8(w0, 19, 7)),
        lds: !mtbuf && bit(w0, 16),
        tfe,
        cache: Cache {
            glc: bit(w0, 14),
            slc: bit(w1, 22),
            dlc: bit(w0, 15),
        },
    })
}

fn image(cx: &Context<'_>, s: ImageShape, w0: u32) -> Result<Image, DecodeError> {
    let w1 = cx.word(1)?;
    let (dim, dmask, a16, d16) = (bits8(w0, 3, 3), bits8(w0, 8, 4), bit(w1, 30), bit(w1, 31));
    let (r128, tfe, lwe) = (bit(w0, 15), bit(w0, 16), bit(w0, 17));
    let mut data = match s.kind {
        ImageKind::Gather | ImageKind::MsaaLoad | ImageKind::Bvh | ImageKind::Bvh64 => 4,
        _ => u8::try_from(dmask.count_ones()).unwrap_or(4).max(1),
    };
    if d16 {
        data = data.div_ceil(2);
    }
    let count = image_address_dwords(s, dim, a16);
    let addr = if bits(w0, 1, 2) == 0 {
        ImageAddress::Range(vgpr(bits8(w1, 0, 8), count))
    } else {
        nsa_address(cx, count, w1)?
    };
    let sampled = matches!(
        s.kind,
        ImageKind::Sample | ImageKind::Gather | ImageKind::GetLod
    );
    Ok(Image {
        data: vgpr(bits8(w1, 8, 8), data + u8::from(tfe || lwe)),
        addr,
        rsrc: scalar(bits8(w1, 16, 5) << 2, if r128 { 4 } else { 8 }),
        sampler: sampled.then(|| scalar(bits8(w1, 21, 5) << 2, 4)),
        dmask,
        dim,
        unorm: bit(w0, 12),
        r128,
        a16,
        d16,
        tfe,
        lwe,
        cache: Cache {
            glc: bit(w0, 13),
            slc: bit(w0, 25),
            dlc: bit(w0, 7),
        },
    })
}

/// NSA: the first address VGPR in dword 1, the rest one byte each in the
/// extra dwords.
fn nsa_address(cx: &Context<'_>, count: u8, w1: u32) -> Result<ImageAddress, DecodeError> {
    let extra = usize::from(bits8(cx.word(0)?, 1, 2));
    let len = usize::from(count);
    if len > 1 + 4 * extra || len > MAX_NSA_ADDRESSES {
        return Err(cx.invalid("more image addresses than NSA dwords"));
    }
    let mut regs = [0u8; MAX_NSA_ADDRESSES];
    regs[0] = bits8(w1, 0, 8);
    for (i, reg) in regs.iter_mut().enumerate().take(len).skip(1) {
        let word = cx.word(2 + (i - 1) / 4)?;
        let shift = u32::try_from(8 * ((i - 1) % 4)).unwrap_or(0);
        *reg = bits8(word, shift, 8);
    }
    Ok(ImageAddress::Nsa { regs, len: count })
}

/// Address dwords of an image opcode: offset, bias, compare, derivatives,
/// coordinates, then LOD, clamp or mip level; 16-bit values pack in pairs.
fn image_address_dwords(s: ImageShape, dim: u8, a16: bool) -> u8 {
    use image_extras::{BIAS, CLAMP, COMPARE, DERIV, G16, LOD, MIP, OFFSET};
    // (coordinates, derivatives per direction) by dimension.
    const DIMS: [(u8, u8); 8] = [
        (1, 1),
        (2, 2),
        (3, 3),
        (3, 2),
        (2, 1),
        (3, 2),
        (3, 2),
        (4, 2),
    ];
    let (coords, grads) = DIMS[usize::from(dim & 7)];
    match s.kind {
        ImageKind::Bvh => return if a16 { 8 } else { 11 },
        ImageKind::Bvh64 => return if a16 { 9 } else { 12 },
        ImageKind::ResInfo => return 1,
        _ => {}
    }
    let has = |flag: u8| u8::from(s.extras & flag != 0);
    let whole = has(OFFSET) + has(BIAS) + has(COMPARE);
    let packed = coords + has(LOD) + has(CLAMP) + has(MIP);
    let derivs = if s.extras & DERIV != 0 { grads } else { 0 };
    let deriv_dwords = if a16 || s.extras & G16 != 0 {
        2 * derivs.div_ceil(2)
    } else {
        2 * derivs
    };
    let packed_dwords = if a16 { packed.div_ceil(2) } else { packed };
    whole + deriv_dwords + packed_dwords
}

fn flat(encoding: Encoding, s: FlatShape, w0: u32, w1: u32) -> Flat {
    let saddr = bits8(w1, 16, 7);
    let glc = bit(w0, 16);
    let loads = matches!(s.kind, FlatKind::Load | FlatKind::LoadAddtid);
    let atomic = s.kind == FlatKind::Atomic;
    let addtid = matches!(s.kind, FlatKind::LoadAddtid | FlatKind::StoreAddtid);
    let addr = match encoding {
        Encoding::Flat => Some(vgpr(bits8(w1, 0, 8), 2)),
        _ if addtid => None,
        Encoding::Global => Some(vgpr(bits8(w1, 0, 8), 1 + u8::from(saddr == NULL))),
        // With an SGPR base, scratch takes no VGPR.
        _ => (saddr == NULL).then(|| vgpr(bits8(w1, 0, 8), 1)),
    };
    let offset = match encoding {
        // FLAT offsets are 11-bit and unsigned: the hardware ignores bit 11.
        Encoding::Flat => i16::try_from(bits(w0, 0, 11)).unwrap_or(0),
        _ => i16::from_ne_bytes(((bits16(w0, 0, 12)) << 4).to_ne_bytes()) >> 4,
    };
    Flat {
        dst: (loads || atomic && glc)
            .then(|| vgpr(bits8(w1, 24, 8), if atomic { s.ret } else { s.data })),
        addr,
        data: (!loads).then(|| vgpr(bits8(w1, 8, 8), s.data)),
        saddr: (encoding != Encoding::Flat && saddr != NULL)
            .then(|| scalar(saddr, 1 + u8::from(encoding == Encoding::Global))),
        offset,
        lds: bit(w0, 13),
        cache: Cache {
            glc,
            slc: bit(w0, 17),
            dlc: bit(w0, 12),
        },
    }
}

fn exp(w0: u32, w1: u32) -> Exp {
    let compr = bit(w0, 10);
    let en = bits8(w0, 0, 4);
    let src = std::array::from_fn(|i| {
        let slot = if compr { i / 2 } else { i };
        let shift = u32::try_from(8 * slot).unwrap_or(0);
        (en >> i & 1 != 0).then(|| vgpr(bits8(w1, shift, 8), 1))
    });
    Exp {
        target: bits8(w0, 4, 6),
        en,
        src,
        compr,
        done: bit(w0, 11),
        vm: bit(w0, 12),
    }
}
