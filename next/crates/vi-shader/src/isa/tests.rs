//! Decoder tests: every opcode round-trips through the test encoder, known
//! words decode to known text, and bad code is a typed error.

use super::encode::{Rng, all_opcodes, encode, words_for};
use super::*;

const S_ENDPGM: u32 = 0xBF81_0000;

fn code_of(encoding: Encoding, name: &str) -> u32 {
    let table = tables()
        .into_iter()
        .find(|(e, _)| *e == encoding)
        .unwrap()
        .1;
    u32::from(table.iter().find(|o| o.name == name).unwrap().code)
}

fn text(words: &[u32], wave: WaveSize) -> String {
    let inst = decode_at(words, 0, wave).unwrap();
    assert_eq!(inst.words(), &words[..inst.words().len()]);
    inst.text()
}

fn text32(words: &[u32]) -> String {
    text(words, WaveSize::Wave32)
}

#[test]
fn tables_are_sorted_and_names_unique() {
    for (encoding, table) in tables() {
        assert!(
            table.windows(2).all(|w| w[0].code < w[1].code),
            "{encoding:?}"
        );
        let mut names: Vec<_> = table.iter().map(|o| o.name).collect();
        names.sort_unstable();
        assert!(names.windows(2).all(|w| w[0] != w[1]), "{encoding:?}");
    }
    assert!(all_opcodes().len() > 1500);
}

#[test]
fn every_opcode_round_trips_through_the_encoder() {
    for wave in [WaveSize::Wave32, WaveSize::Wave64] {
        for (seed, (encoding, opcode, op)) in (1u64..).zip(all_opcodes()) {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut decoded = 0;
            for _ in 0..64 {
                let words = words_for(encoding, opcode, &mut rng);
                let Ok(inst) = decode_at(&words, 0, wave) else {
                    continue;
                };
                assert_eq!((inst.encoding, inst.op.name), (encoding, op.name));
                let again = encode(&inst);
                let back =
                    decode_at(&again, 0, wave).unwrap_or_else(|e| panic!("{}: {e}", op.name));
                assert_eq!(back.fields, inst.fields, "{} {:08x?}", op.name, words);
                assert_eq!(encode(&back), again, "{}", op.name);
                assert!(!inst.text().is_empty());
                decoded += 1;
            }
            assert!(
                decoded > 0,
                "{encoding:?} {}: no random word decodes",
                op.name
            );
        }
    }
}

#[test]
fn scalar_instructions_print_as_llvm_does() {
    assert_eq!(text32(&[0xBE80_0301]), "s_mov_b32 s0, s1");
    assert_eq!(
        text32(&[0xBE80_03FF, 0x3F80_0000]),
        "s_mov_b32 s0, 0x3f800000"
    );
    assert_eq!(text32(&[0xBE84_0482]), "s_mov_b64 s[4:5], 2");
    assert_eq!(text32(&[0x8004_C1FF, 7]), "s_add_u32 s4, 0x7, -1");
    assert_eq!(text32(&[0xBF8C_0070]), "s_waitcnt vmcnt(0) lgkmcnt(0)");
    assert_eq!(text32(&[0xBF84_0001]), "s_cbranch_scc0 label_0008");
    assert_eq!(text32(&[S_ENDPGM]), "s_endpgm");
    // s_movk_i32 s3, 0x1234; s_getreg_b32 s0, hwreg(4, 0, 32).
    assert_eq!(text32(&[0xB003_1234]), "s_movk_i32 s3, 0x1234");
    assert_eq!(text32(&[0xB900_F804]), "s_getreg_b32 s0, hwreg(4, 0, 32)");
    // s_load_dwordx4 s[0:3], s[4:5], 0x10; with SOFFSET s6 instead.
    assert_eq!(
        text32(&[0xF408_0002, 0xFA00_0010]),
        "s_load_dwordx4 s[0:3], s[4:5], 0x10"
    );
    assert_eq!(
        text32(&[0xF408_0002, 0x0C00_0000]),
        "s_load_dwordx4 s[0:3], s[4:5], s6"
    );
}

#[test]
fn vector_alu_forms_print_as_llvm_does() {
    assert_eq!(text32(&[0x0602_0702]), "v_add_f32_e32 v1, v2, v3");
    assert_eq!(
        text32(&[0xD54B_0000, 0x03C2_0501]),
        "v_fma_f32 v0, v1, v2, 0.5"
    );
    assert_eq!(
        text32(&[0xD54B_8000, 0x23C2_0501]),
        "v_fma_f32 v0, -v1, v2, 0.5 clamp"
    );
    assert_eq!(text32(&[0xD581_0100, 0x101]), "v_mov_b32_e64 v0, |v1|");
    assert_eq!(
        text(&[0x7D84_0202], WaveSize::Wave64),
        "v_cmp_eq_u32_e32 vcc, s2, v1"
    );
    assert_eq!(text32(&[0x7D84_0202]), "v_cmp_eq_u32_e32 vcc_lo, s2, v1");
    assert_eq!(
        text32(&[0x5000_0501]),
        "v_add_co_ci_u32_e32 v0, vcc_lo, v1, v2, vcc_lo"
    );
    assert_eq!(
        text(&[0xD70F_0400, 0x0002_0501], WaveSize::Wave64),
        "v_add_co_u32 v0, s[4:5], v1, v2"
    );
    assert_eq!(
        text32(&[0xCC0F_0000, 0x1802_0501]),
        "v_pk_add_f16 v0, v1, v2"
    );
    assert_eq!(
        text32(&[0xCC0F_0800, 0x1802_0501]),
        "v_pk_add_f16 v0, v1, v2 op_sel:[1,0]"
    );
    assert_eq!(text32(&[0xC800_0901]), "v_interp_p1_f32 v0, v1, attr2.y");
}

#[test]
fn extension_dwords_print_their_controls() {
    assert_eq!(
        text32(&[0x7E00_02FA, 0xFF00_B101]),
        "v_mov_b32_dpp v0, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
    );
    assert_eq!(
        text32(&[0x0602_06F9, 0x0600_0502]),
        "v_add_f32_sdwa v1, v2, v3 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:BYTE_0 \
         src1_sel:DWORD"
    );
    // DPP8 with every lane reading lane 7 - i.
    let sel = (0..8u32).fold(0, |s, i| s | (7 - i) << (3 * i));
    assert_eq!(
        text32(&[0x7E00_02E9, 1 | sel << 8]),
        "v_mov_b32_dpp v0, v1 dpp8:[7,6,5,4,3,2,1,0]"
    );
}

#[test]
fn memory_instructions_print_as_llvm_does() {
    let load = code_of(Encoding::Mubuf, "buffer_load_dword");
    let w = [
        0x38 << 26 | load << 18 | 1 << 12 | 16,
        0x80 << 24 | 1 << 16 | 1 << 8 | 2,
    ];
    assert_eq!(
        text32(&w),
        "buffer_load_dword v1, v2, s[4:7], 0 offen offset:16"
    );
    let sample = code_of(Encoding::Mimg, "image_sample");
    let w0 = 0x3C << 26 | sample << 18 | 0xF << 8 | 1 << 3;
    let w1 = 4 << 21 | 2 << 16 | 4;
    assert_eq!(
        text32(&[w0, w1]),
        "image_sample v[0:3], v[4:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D"
    );
    assert_eq!(
        text32(&[w0 | 1 << 1, w1, 9]),
        "image_sample v[0:3], [v4, v9], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D"
    );
    let global = code_of(Encoding::Global, "global_load_dword");
    let w = [
        0x37 << 26 | global << 18 | 2 << 14,
        1 << 24 | 0x7D << 16 | 2,
    ];
    assert_eq!(text32(&w), "global_load_dword v1, v[2:3], off");
    let w = [
        0x37 << 26 | global << 18 | 2 << 14 | 0xFF8,
        1 << 24 | 6 << 16 | 2,
    ];
    assert_eq!(text32(&w), "global_load_dword v1, v2, s[6:7] offset:-8");
    let read2 = code_of(Encoding::Ds, "ds_read2_b32");
    let w = [0x36 << 26 | read2 << 18 | 2 << 8 | 1, 2];
    assert_eq!(text32(&w), "ds_read2_b32 v[0:1], v2 offset0:1 offset1:2");
    assert_eq!(
        text32(&[0xF800_180F, 0x0302_0100]),
        "exp mrt0 v0, v1, v2, v3 done vm"
    );
    assert_eq!(
        text32(&[0xF800_0CC5, 0x0000_0504]),
        "exp pos0 v4, off, v5, off done compr"
    );
}

#[test]
fn operand_sizes_follow_the_opcode_and_the_wave() {
    let inst = decode_at(&[0x7D84_0202], 0, WaveSize::Wave64).unwrap();
    let Fields::Valu(v) = inst.fields else {
        panic!()
    };
    assert_eq!(v.dst.unwrap().count(), 2);
    // v_lshlrev_b64 v[0:1], v2, v[4:5]: the shift is one dword, the value two.
    let inst = decode_at(&[0xD6FF_0000, 0x0002_0902], 0, WaveSize::Wave32).unwrap();
    let Fields::Valu(v) = inst.fields else {
        panic!()
    };
    assert_eq!(inst.name(), "v_lshlrev_b64");
    assert_eq!(
        (
            v.dst.unwrap().count(),
            v.src[0].unwrap().count(),
            v.src[1].unwrap().count()
        ),
        (2, 1, 2)
    );
}

#[test]
fn no_operand_opcodes_keep_the_words_they_carry() {
    // v_nop with a literal-announcing SRC0: two dwords, no operands.
    let inst = decode_at(&[0x7E00_00FF, 0x1234_5678], 0, WaveSize::Wave32).unwrap();
    assert_eq!((inst.name(), inst.words().len()), ("v_nop", 2));
    assert_eq!(inst.text(), "v_nop_e32");
    assert_eq!(encode(&inst), [0x7E00_00FF, 0x1234_5678]);
}

#[test]
fn bad_words_are_typed_errors_with_their_offset() {
    let wave = WaveSize::Wave32;
    assert_eq!(
        decode_at(&[0xBE80_FF00], 0x40, wave),
        Err(DecodeError::UnknownOpcode {
            offset: 0x40,
            encoding: Encoding::Sop1,
            opcode: 0xFF
        })
    );
    assert_eq!(
        decode_at(&[0xE400_0000, 0], 8, wave),
        Err(DecodeError::UnknownEncoding {
            offset: 8,
            word: 0xE400_0000
        })
    );
    assert_eq!(
        decode_at(&[0xBE80_03FF], 4, wave),
        Err(DecodeError::Truncated { offset: 4 })
    );
    // s_mov_b32 s0, <code 209>: reserved.
    assert_eq!(
        decode_at(&[0xBE80_03D1], 0, wave),
        Err(DecodeError::ReservedOperand {
            offset: 0,
            code: 209
        })
    );
    // v_fmamk_f32 has no VOP3 form.
    assert!(matches!(
        decode_at(&[0xD52C_0000, 0], 0, wave),
        Err(DecodeError::InvalidForm { .. })
    ));
}

fn offsets(words: &[u32]) -> Vec<(u32, &'static str)> {
    let p = Program::decode(words, WaveSize::Wave32).unwrap();
    p.instructions()
        .iter()
        .map(|i| (i.offset, i.name()))
        .collect()
}

fn sopp(op: u32, simm16: i16) -> u32 {
    0xBF80_0000 | op << 16 | u32::from(simm16.cast_unsigned())
}

#[test]
fn programs_follow_branches_and_skip_data() {
    let code = [
        sopp(0x04, 1),
        sopp(0x02, 1),
        S_ENDPGM,
        S_ENDPGM,
        S_ENDPGM,
        0xFFFF_FFFF,
    ];
    let found: Vec<u32> = offsets(&code).iter().map(|i| i.0).collect();
    assert_eq!(found, [0, 4, 8, 12]);
}

#[test]
fn many_branches_to_decoded_code_do_not_cut_the_walk_short() {
    // The first branch alone reaches the last s_endpgm; seven more branch
    // back to offset 0, which is decoded by then.
    let mut code = vec![sopp(0x04, 8)];
    code.extend((2..=8).map(|i| sopp(0x04, -i)));
    code.extend([S_ENDPGM, S_ENDPGM]);
    let found = offsets(&code);
    assert_eq!(found.len(), 10);
    assert_eq!(found.last(), Some(&(36, "s_endpgm")));
}

#[test]
fn programs_follow_far_jumps_both_ways() {
    let forward = [
        0xBE88_1F00,
        0x8008_FF08,
        20,
        0x8209_8009,
        0xBE80_2008,
        0xFFFF_FFFF,
        S_ENDPGM,
    ];
    assert_eq!(
        offsets(&forward),
        [
            (0, "s_getpc_b64"),
            (4, "s_add_u32"),
            (12, "s_addc_u32"),
            (16, "s_setpc_b64"),
            (24, "s_endpgm")
        ]
    );
    let p = Program::decode(&forward, WaveSize::Wave32).unwrap();
    assert_eq!(p.flow(3), Flow::Jump(24));
    let backward = [
        sopp(0x02, 1),
        S_ENDPGM,
        0xBE88_1F00,
        0x8008_FF08,
        0xFFFF_FFF8,
        0x8209_C109,
        0xBE80_2008,
    ];
    let found: Vec<u32> = offsets(&backward).iter().map(|i| i.0).collect();
    assert_eq!(found, [0, 4, 8, 12, 20, 24]);
    // An s_nop between the carry and the jump.
    let spaced = [
        0xBE88_1F00,
        0x8008_FF08,
        24,
        0x8209_8009,
        0xBF80_0000,
        0xBE80_2008,
        0xFFFF_FFFF,
        S_ENDPGM,
    ];
    assert_eq!(offsets(&spaced).last(), Some(&(28, "s_endpgm")));
    // Through other registers: the path ends there.
    assert_eq!(offsets(&[0xBE80_2018, S_ENDPGM]).len(), 1);
}

#[test]
fn bad_programs_are_errors() {
    let wave = WaveSize::Wave32;
    assert!(matches!(
        Program::decode(&[], wave),
        Err(DecodeError::CodeSize { .. })
    ));
    assert!(matches!(
        Program::decode(&[sopp(0x02, 100)], wave),
        Err(DecodeError::BranchOutside {
            offset: 0,
            target: 404
        })
    ));
    assert!(matches!(
        Program::decode(&[sopp(0x02, -3)], wave),
        Err(DecodeError::BranchOutside { .. })
    ));
    // s_cbranch_scc0 into the literal of the s_mov_b32 at 4.
    assert_eq!(
        Program::decode(&[sopp(0x04, 1), 0xBE80_03FF, S_ENDPGM, S_ENDPGM], wave),
        Err(DecodeError::IntoInstruction { offset: 8 })
    );
    // Running off the end without s_endpgm.
    assert_eq!(
        Program::decode(&[0xBE80_0301], wave),
        Err(DecodeError::Truncated { offset: 4 })
    );
}
