//! Tests of descriptors taken from tables in ways other than one load at
//! one entry, an entry a path chooses and an entry the code patches, and
//! of raw views, whose base may lie off a 16-byte boundary.
//! The programs are pixel programs with a view table at user data 0 and
//! a sampler table at 2, built here, translated and (where DXC is
//! installed) compiled and validated.

use super::tests::{compile, signature};
use super::{HostConstant, Options, Refusal, Signatures, Translation, translate};
use crate::asm::{self, Asm, NULL, int, op};
use crate::container::{HwStage, NativeProgram, RootKind, RootParam, StageIo};
use crate::isa::WaveSize;

const S_BITCMP1_B32: u32 = 0x0d;
const S_AND_B32: u32 = 0x0e;
const S_LOAD_DWORDX16: u32 = 0x04;
const IMAGE_LOAD: u32 = 0x00;
const BUFFER_STORE_DWORD: u32 = 0x1c;

/// `code` as a pixel program with a view table at user data 0 and a
/// sampler table at 2, writing one target.
fn two_tables_pixel(code: Vec<u32>) -> Result<Translation, Refusal> {
    let table = |slot: u8, user_data: u8| RootParam {
        kind: RootKind::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let p = NativeProgram {
        stage: HwStage::Ps,
        wave: WaveSize::Wave32,
        code,
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: vec![table(0, 0), table(1, 2)],
        // The sampler table is known as one by a sampler it holds.
        resources: vec![crate::container::UsedResource {
            class: crate::container::ResourceClass::Sampler,
            root: RootKind::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 16,
            dwords: 4,
            user_data: 2,
            slot: 1,
        }],
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 2,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    };
    let outputs = [signature("SV_Target", 0, 64, 3)];
    let sigs = Signatures {
        outputs: &outputs,
        ..Signatures::default()
    };
    translate(&p, sigs, &Options::default())
}

/// The start of every program here: the tables' high address dwords
/// (s1, s3) set to 0.
fn tables() -> Asm {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 3, int(0)))
        .w(asm::sop1(op::S_MOV_B32, 1, int(0)));
    a
}

/// Samples the view s[24:31] with the sampler s[16:19] that a uniform
/// branch loads from entry 2 or, as dwords 4-7 of an x8 load, entry 5 of
/// the sampler table.
fn sampler_by_path() -> Result<Translation, Refusal> {
    let mut a = tables();
    a.i(&asm::smem(op::S_LOAD_DWORDX8, 24, 0, 0x20))
        .w(asm::sopc(S_BITCMP1_B32, 0, int(4)))
        .branch(op::S_CBRANCH_SCC0, "other")
        .i(&asm::smem(op::S_LOAD_DWORDX4, 16, 2, 0x20))
        .branch(op::S_BRANCH, "join")
        .label("other")
        .i(&asm::smem(op::S_LOAD_DWORDX8, 12, 2, 0x40))
        .label("join")
        .i(&asm::mimg(op::IMAGE_SAMPLE, 4, 0, 24, 16))
        .i(&asm::exp_mrt0(4))
        .end();
    two_tables_pixel(a.words())
}

/// One sampler entry, its first dword patched (`s_and_b32` with `mask`)
/// before the sample.
fn patched_sampler(mask: u32) -> Result<Translation, Refusal> {
    let mut a = tables();
    a.i(&asm::smem(op::S_LOAD_DWORDX8, 24, 0, 0x20))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 16, 2, 0x20))
        .w(asm::sop2(S_AND_B32, 16, 16, asm::LITERAL))
        .w(mask)
        .i(&asm::mimg(op::IMAGE_SAMPLE, 4, 0, 24, 16))
        .i(&asm::exp_mrt0(4))
        .end();
    two_tables_pixel(a.words())
}

#[test]
fn a_table_sampler_the_code_patches_is_refused_not_bound_unpatched() {
    // The host sampler is the table entry's: the patch would be lost.
    assert_eq!(
        patched_sampler(0xFFFF_8FFF).map(|_| ()),
        Err(Refusal::Descriptor(
            "a sampler loaded from a table and patched by the code"
        ))
    );
}

#[test]
fn a_sampler_a_path_loads_from_one_of_two_entries_is_the_tables_at_that_entry() {
    let t = sampler_by_path().expect("translates");
    // The phis carry the heap address of the entry each path loads.
    assert!(t.source.contains("vi_sampler_slot(("), "{}", t.source);
    assert!(t.source.contains(" + 16u)"), "{}", t.source);
    compile(&t);
}

#[test]
fn a_table_descriptor_the_code_copies_is_bound_at_its_entry() {
    // Sampler entry 2 in s[16:19], copied to s[20:23], which the sample
    // of view entry 1 names: the copies hold the dwords' heap addresses,
    // and only the sample reads them.
    let mut a = tables();
    a.i(&asm::smem(op::S_LOAD_DWORDX8, 24, 0, 0x20))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 16, 2, 0x20))
        .w(asm::sop1(op::S_MOV_B64, 20, 16))
        .w(asm::sop1(op::S_MOV_B64, 22, 18))
        .i(&asm::mimg(op::IMAGE_SAMPLE, 4, 0, 24, 20))
        .i(&asm::exp_mrt0(4))
        .end();
    let t = two_tables_pixel(a.words()).expect("translates");
    let samplers: Vec<_> = t.interface.samplers.iter().map(|s| s.index).collect();
    assert_eq!(samplers, vec![Some(2)], "{}", t.source);
    assert!(!t.interface.page_table, "{}", t.source);
    compile(&t);
}

#[test]
fn a_pointer_the_code_copies_from_a_table_entry_is_read_as_data() {
    // Dwords 0 and 1 of view entry 2, copied to s[20:21], which a scalar
    // load takes as its address: their values from the title's heap, not
    // their own heap addresses.
    const S_LOAD_DWORD: u32 = 0x00;
    let mut a = tables();
    a.i(&asm::smem(op::S_LOAD_DWORDX4, 16, 0, 0x40))
        .w(asm::sop1(op::S_MOV_B64, 20, 16))
        .i(&asm::smem(S_LOAD_DWORD, 8, 20, 0));
    for r in 4..8 {
        a.w(asm::vop1(op::V_MOV_B32, r, 8));
    }
    a.i(&asm::exp_mrt0(4)).end();
    let t = two_tables_pixel(a.words()).expect("translates");
    let constants: Vec<_> = t.interface.host_constants.iter().map(|c| c.1).collect();
    for high in [false, true] {
        let heap = HostConstant::HeapAddress {
            samplers: false,
            high,
        };
        assert!(constants.contains(&heap), "{constants:?}\n{}", t.source);
    }
    compile(&t);
}

/// Reads the view s[24:31] that a uniform branch loads from view entry 1
/// or 3 (or, with `upper`, as dwords 8-15 of an x16 load at entry 3:
/// entry 4); then samples it with sampler entry 2, or loads from it.
fn image_by_path(sample: bool, upper: bool) -> Result<Translation, Refusal> {
    let mut a = tables();
    a.i(&asm::smem(op::S_LOAD_DWORDX4, 16, 2, 0x20))
        .w(asm::sopc(S_BITCMP1_B32, 0, int(4)))
        .branch(op::S_CBRANCH_SCC0, "other")
        .i(&asm::smem(op::S_LOAD_DWORDX8, 24, 0, 0x20))
        .branch(op::S_BRANCH, "join")
        .label("other");
    if upper {
        a.i(&asm::smem(S_LOAD_DWORDX16, 16, 0, 0x60));
    } else {
        a.i(&asm::smem(op::S_LOAD_DWORDX8, 24, 0, 0x60));
    }
    a.label("join");
    if sample {
        a.i(&asm::mimg(op::IMAGE_SAMPLE, 4, 0, 24, 16));
    } else {
        a.i(&asm::mimg(IMAGE_LOAD, 4, 0, 24, 0));
    }
    a.i(&asm::exp_mrt0(4)).end();
    two_tables_pixel(a.words())
}

#[test]
fn an_image_a_path_loads_from_one_of_two_entries_is_the_tables_at_that_entry() {
    for sample in [true, false] {
        let t = image_by_path(sample, false).expect("translates");
        // Entry 1 is at byte 32 of the table, entry 3 at 96: the phis
        // carry those heap addresses, and the slot is the view's at
        // address / 32.
        assert!(t.source.contains("vi_view_slot(("), "{}", t.source);
        assert!(t.source.contains(" + 0u)"), "{}", t.source);
        let views = &t.interface.views;
        assert_eq!(views.len(), 1, "{views:?}");
        assert_eq!((views[0].table_dword, views[0].index), (0, None));
        compile(&t);
    }
}

#[test]
fn an_image_a_path_takes_from_the_middle_of_an_entry_stays_refused() {
    // On the second path the view is dwords 8-15 of the x16 load from
    // byte 96, so starts at byte 128: still an entry's start (entry 4),
    // and bound. Dwords 4-11 of a load are no entry's, and refused.
    let t = image_by_path(false, true).expect("an entry's start translates");
    compile(&t);
    let mut a = tables();
    a.w(asm::sopc(S_BITCMP1_B32, 0, int(4)))
        .branch(op::S_CBRANCH_SCC0, "other")
        .i(&asm::smem(op::S_LOAD_DWORDX8, 24, 0, 0x20))
        .branch(op::S_BRANCH, "join")
        .label("other")
        .i(&asm::smem(S_LOAD_DWORDX16, 20, 0, 0x60))
        .label("join")
        .i(&asm::mimg(IMAGE_LOAD, 4, 0, 24, 0))
        .i(&asm::exp_mrt0(4))
        .end();
    assert_eq!(
        two_tables_pixel(a.words()).map(|_| ()),
        Err(Refusal::Descriptor("an image descriptor built in code"))
    );
}

#[test]
fn a_raw_views_offsets_add_its_bases_bytes_past_a_16_byte_boundary() {
    // buffer_load_dword v4 from the raw view at entry 2, buffer_store_dword
    // of it to entry 3: each access adds the low four bits of its
    // descriptor's dword 0, read through the page table at the heap's
    // address, since the host view starts at the base rounded down.
    let mut a = tables();
    a.i(&asm::smem(op::S_LOAD_DWORDX4, 20, 0, 0x40))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 24, 0, 0x60))
        .i(&asm::mubuf(op::BUFFER_LOAD_DWORD, 4, 0, 20, NULL))
        .i(&asm::mubuf(BUFFER_STORE_DWORD, 4, 0, 24, NULL));
    for r in 4..8 {
        a.w(asm::vop1(op::V_MOV_B32, r, int(0)));
    }
    a.i(&asm::exp_mrt0(4)).end();
    let t = two_tables_pixel(a.words()).expect("translates");
    let leads = t.source.matches(" & 0xFu;").count();
    assert_eq!(leads, 2, "{}", t.source);
    assert!(t.source.contains("vi_view_load("), "{}", t.source);
    let heap = |high| HostConstant::HeapAddress {
        samplers: false,
        high,
    };
    let constants: Vec<_> = t.interface.host_constants.iter().map(|c| c.1).collect();
    assert!(
        constants.contains(&heap(false)) && constants.contains(&heap(true)),
        "{constants:?}"
    );
    assert!(t.interface.page_table);
    compile(&t);
}

#[test]
fn a_buffer_descriptor_the_code_builds_from_a_table_entrys_words_reads_them() {
    // The raw view at entry 2 in s[20:23], read as it is by an
    // s_buffer_load_dword and copied to s[24:27] with dword 2 (the record
    // count) times dword 1's stride, at least 1: dwords of two origins, a
    // descriptor the code builds, which reads the entry's words as data,
    // through the page table at the heap's address. Before, they had no
    // value ("a value read before it has a form").
    const S_MAX_U32: u32 = 0x09;
    const S_MUL_I32: u32 = 0x26;
    const S_BFE_U32: u32 = 0x27;
    let mut a = tables();
    a.i(&asm::smem(op::S_LOAD_DWORDX4, 20, 0, 0x40))
        .i(&asm::smem(op::S_BUFFER_LOAD_DWORD, 8, 20, 0))
        .w(asm::sop2(S_BFE_U32, 10, 21, asm::LITERAL))
        .w(16 | 14 << 16)
        .w(asm::sop2(S_MAX_U32, 10, 10, int(1)))
        .w(asm::sop2(S_MUL_I32, 26, 22, 10))
        .w(asm::sop1(op::S_MOV_B64, 24, 20))
        .w(asm::sop1(op::S_MOV_B32, 27, 23))
        .i(&asm::mubuf(op::BUFFER_LOAD_DWORD, 4, 0, 24, NULL))
        .w(asm::vop1(op::V_MOV_B32, 5, 8));
    for r in 6..8 {
        a.w(asm::vop1(op::V_MOV_B32, r, int(0)));
    }
    a.i(&asm::exp_mrt0(4)).end();
    let t = two_tables_pixel(a.words()).expect("translates");
    let heap = |high| HostConstant::HeapAddress {
        samplers: false,
        high,
    };
    let constants: Vec<_> = t.interface.host_constants.iter().map(|c| c.1).collect();
    assert!(
        constants.contains(&heap(false)) && constants.contains(&heap(true)),
        "{constants:?}\n{}",
        t.source
    );
    assert!(t.interface.page_table, "{}", t.source);
    compile(&t);
}
