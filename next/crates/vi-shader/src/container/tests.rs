//! Container tests on containers built here, in the observed layouts.

use super::dxbc::{self, MAX_PARTS};
use super::inflate::zlib_stored;
use super::native::{
    ABSENT, FLAG_WAVE32, FSSM_HEADER, FSSM_VERSION, GRAPHICS_SLOT_COUNT, KIND_NATIVE, RECORD_SIZE,
    SLOTS, XBCH_VERSION, XDAT_OFFSET,
};
use super::stage_data::{
    MRTS, MS_CLIP_CNTL, MS_INFO, PATCH_BYTES, PATCH_FULL, PATCH_SLOT_DWORDS, PS_INPUT_ADDR,
    PS_INPUT_COUNT, PS_INPUTS, PS_PATCH_SIZE, PS_PATCHES, VS_INPUT_COUNT, VS_OUTPUT_COUNT,
    VS_OUTPUTS,
};
use super::*;
use crate::isa::{Program, WaveSize};

/// `s_nop 0; s_endpgm`.
const CODE: [u8; 8] = [0, 0, 0x80, 0xBF, 0, 0, 0x81, 0xBF];
const VGPRS: u32 = 28;
/// Stage data with no semantics and every export patch absent.
const STAGE_DATA: usize = PS_PATCHES + MRTS * PATCH_BYTES;

fn put(buf: &mut [u8], at: usize, bytes: &[u8]) {
    buf[at..at + bytes.len()].copy_from_slice(bytes);
}

fn slot(stage: HwStage) -> usize {
    SLOTS.iter().find(|s| s.0 == stage).unwrap().1
}

fn empty_stage_data() -> Vec<u8> {
    let mut data = vec![0; STAGE_DATA];
    for mrt in 0..MRTS {
        put(
            &mut data,
            PS_PATCHES + mrt * PATCH_BYTES,
            &u32::MAX.to_le_bytes(),
        );
    }
    data
}

/// An FSSM blob with `programs` as (stage, code) pairs; pixel programs are
/// wave32, the rest wave64.
fn fssm(programs: &[(HwStage, &[u8])]) -> Vec<u8> {
    let mut payload = GRAPHICS_SLOT_COUNT.to_le_bytes().to_vec();
    payload.resize(slot(HwStage::Cs) + 8, 0);
    for (_, at) in SLOTS {
        put(&mut payload, at, &ABSENT.to_le_bytes());
    }
    for &(stage, code) in programs {
        let record = payload.len() as u64;
        put(&mut payload, slot(stage), &record.to_le_bytes());
        let code_at = record + RECORD_SIZE + STAGE_DATA as u64;
        payload.extend_from_slice(&code_at.to_le_bytes());
        payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
        let flags = if stage == HwStage::Ps { FLAG_WAVE32 } else { 0 };
        payload.extend_from_slice(&[0; 4]);
        payload.extend_from_slice(&flags.to_le_bytes());
        payload.resize(usize::try_from(record).unwrap() + 0x50, 0);
        payload.extend_from_slice(&(VGPRS | 31 << 20).to_le_bytes());
        payload.extend_from_slice(&empty_stage_data());
        payload.extend_from_slice(code);
    }
    with_fssm_header(&payload)
}

fn with_fssm_header(payload: &[u8]) -> Vec<u8> {
    let mut out = b"FSSM".to_vec();
    out.extend_from_slice(&FSSM_VERSION.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn fix_payload_size(blob: &mut [u8]) {
    let payload = (blob.len() - FSSM_HEADER) as u64;
    put(blob, 8, &payload.to_le_bytes());
}

fn xbch(unpacked: &[u8]) -> Vec<u8> {
    let stream = zlib_stored(unpacked);
    let mut out = b"XBCH".to_vec();
    out.extend_from_slice(&XBCH_VERSION.to_le_bytes());
    out.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    out.extend_from_slice(&(unpacked.len() as u64).to_le_bytes());
    out.extend_from_slice(&stream);
    out
}

/// `DXIL` part data: a program header, the XDAT index, then the blobs.
fn dxil(blobs: &[(u32, &[u8])]) -> Vec<u8> {
    let mut out = vec![0u8; XDAT_OFFSET];
    out.extend_from_slice(b"XDAT");
    out.extend_from_slice(&u32::try_from(blobs.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&0x24u32.to_le_bytes());
    let mut offset = out.len() + 12 * blobs.len();
    for (kind, blob) in blobs {
        for v in [
            *kind,
            u32::try_from(offset).unwrap(),
            u32::try_from(blob.len()).unwrap(),
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        offset += blob.len();
    }
    for (_, blob) in blobs {
        out.extend_from_slice(blob);
    }
    out
}

fn programs_of(blob: &[u8]) -> Result<Vec<NativeProgram>, ContainerError> {
    native::programs(&dxil(&[(KIND_NATIVE, &xbch(blob))]))
}

fn stage_data_at(blob: &[u8], stage: HwStage) -> usize {
    let at = FSSM_HEADER + slot(stage);
    let record = u64::from_le_bytes(blob[at..at + 8].try_into().unwrap());
    FSSM_HEADER + usize::try_from(record + RECORD_SIZE).unwrap()
}

#[test]
fn a_container_yields_its_programs_and_signatures() {
    let native = xbch(&fssm(&[(HwStage::Vs, &CODE), (HwStage::Ps, &CODE)]));
    let part = dxil(&[(0x0a, b"opts"), (KIND_NATIVE, &native)]);
    let isg = signature::build(&[("POSITION", 0, 0, 0xF), ("TEXCOORD", 1, 1, 0x3)]);
    let osg = signature::build(&[("SV_Position", 0, 0, 0xF)]);
    let bytes = dxbc::build(&[
        (FourCc::ISG1, &isg),
        (FourCc::OSG1, &osg),
        (FourCc::DXIL, &part),
    ]);
    let c = ShaderContainer::parse(&bytes).unwrap();
    assert_eq!(c.digest, [0xA5; 16]);
    let stages: Vec<_> = c
        .programs
        .iter()
        .map(|p| (p.stage, p.wave, p.vgprs))
        .collect();
    assert_eq!(
        stages,
        [
            (HwStage::Vs, WaveSize::Wave64, 28),
            (HwStage::Ps, WaveSize::Wave32, 28)
        ]
    );
    assert_eq!(c.programs[0].code, [0xBF80_0000, 0xBF81_0000]);
    assert_eq!(c.programs[0].sgprs, Some(31));
    assert_eq!(
        c.programs[0].io,
        StageIo::Vs {
            inputs: vec![],
            outputs: vec![]
        }
    );
    let names: Vec<_> = c
        .inputs
        .iter()
        .map(|e| (e.name.as_str(), e.index, e.register, e.mask))
        .collect();
    assert_eq!(names, [("POSITION", 0, 0, 0xF), ("TEXCOORD", 1, 1, 0x3)]);
    assert_eq!(c.outputs[0].name, "SV_Position");
    assert!(c.primitive_outputs.is_empty());
    for p in &c.programs {
        assert_eq!(
            Program::decode(&p.code, p.wave)
                .unwrap()
                .instructions()
                .len(),
            2
        );
    }
}

#[test]
fn root_tables_give_the_user_data_layout() {
    let mut blob = fssm(&[(HwStage::Ps, &CODE)]);
    let record = stage_data_at(&blob, HwStage::Ps) - usize::try_from(RECORD_SIZE).unwrap();
    let tables = (blob.len() - FSSM_HEADER) as u64;
    // A table range in s9 (root slot 1), and an SRV read from it.
    for v in [3u32, 2, 1, 5] {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    blob.extend_from_slice(&[9, 1, 0, 0, 0, 3, 0, 0]);
    for v in [2u32, 5, 4] {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    blob.extend_from_slice(&[8, 9, 1, 0]);
    fix_payload_size(&mut blob);
    put(&mut blob, record + 0x28, &tables.to_le_bytes());
    put(&mut blob, record + 0x30, &(tables + 20).to_le_bytes());
    put(&mut blob, record + 0x38, &[1, 0, 0, 0, 1, 0, 0, 0]);
    let p = &programs_of(&blob).unwrap()[0];
    let param = RootParam {
        kind: RootKind::Table,
        table_offset_dwords: 2,
        sgprs: 1,
        base_register: 5,
        user_data: 9,
        slot: 1,
    };
    assert_eq!(p.user_data, [param]);
    let used = UsedResource {
        class: ResourceClass::Srv,
        root: RootKind::Table,
        table_offset_dwords: 2,
        lower_bound: 5,
        stride: 4,
        dwords: 8,
        user_data: 9,
        slot: 1,
    };
    assert_eq!(p.resources, [used]);
    assert_eq!(HwStage::Ps.user_sgpr(9), 9);
    assert_eq!(HwStage::Gs.user_sgpr(9), 17);
    put(&mut blob, record + 0x38, &[0, 0x20, 0, 0]);
    assert!(matches!(
        programs_of(&blob),
        Err(ContainerError::Limit { .. })
    ));
}

#[test]
fn pixel_io_and_the_full_export_patch_are_read() {
    let code: Vec<u8> = [0xBF80_0000u32; 4]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let mut blob = fssm(&[(HwStage::Ps, &code)]);
    let e = stage_data_at(&blob, HwStage::Ps);
    put(&mut blob, e + PS_INPUTS, &[6, 1, 3, 0, 0, 0, 1, 1]);
    put(&mut blob, e + PS_INPUT_COUNT, &1u32.to_le_bytes());
    put(&mut blob, e + PS_INPUT_ADDR, &2u32.to_le_bytes());
    put(&mut blob, e + PS_PATCH_SIZE, &2u32.to_le_bytes());
    // MRT1 at dword 1: the full variant is two words of our own.
    let patch = e + PS_PATCHES + PATCH_BYTES;
    put(&mut blob, patch, &1u32.to_le_bytes());
    let full = patch + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
    put(&mut blob, full, &[1, 0, 0, 0, 2, 0, 0, 0]);
    let p = &programs_of(&blob).unwrap()[0];
    let StageIo::Ps {
        inputs,
        input_addr,
        patches,
        ..
    } = &p.io
    else {
        panic!("{:?}", p.io)
    };
    let input = PsInput {
        usage: Usage::Generic,
        row: 1,
        mask: 3,
        attr: 0,
        flat: true,
        fp16: false,
        pack2: false,
        row2: 0,
    };
    assert_eq!((&inputs[..], *input_addr), (&[input][..], 2));
    assert_eq!(
        patches,
        &[ExportPatch {
            mrt: 1,
            offset: 1,
            code: vec![1, 2]
        }]
    );
    assert_eq!(p.patched_code(), [0xBF80_0000, 1, 2, 0xBF80_0000]);
    put(&mut blob, patch, &3u32.to_le_bytes());
    assert!(matches!(
        programs_of(&blob),
        Err(ContainerError::Malformed(_))
    ));
}

#[test]
fn mesh_programs_give_outputs_and_limits() {
    let mut blob = fssm(&[(HwStage::Ms, &CODE)]);
    let e = stage_data_at(&blob, HwStage::Ms);
    put(
        &mut blob,
        e + VS_OUTPUTS,
        &[6, 1, 0, 0, 0, 0, 6, 0, 0x82, 0, 0, 1],
    );
    put(&mut blob, e + VS_OUTPUT_COUNT, &2u32.to_le_bytes());
    put(&mut blob, e + MS_CLIP_CNTL, &0x0040_000Fu32.to_le_bytes());
    put(&mut blob, e + MS_INFO, &[0x80, 0, 0x80, 0, 0x40, 0, 13, 2]);
    // Mesh stage data has no vertex inputs: that count is not read.
    put(&mut blob, e + VS_INPUT_COUNT, &u32::MAX.to_le_bytes());
    let p = &programs_of(&blob).unwrap()[0];
    let out = |row, param, fp16| VsOutput {
        usage: Usage::Generic,
        row,
        param,
        fp16,
        pack2: false,
    };
    assert_eq!(
        p.io,
        StageIo::Ms(MeshIo {
            outputs: vec![out(1, 0, false), out(0, 0x82, true)],
            clip_cntl: 0x0040_000F,
            threads: 128,
            max_vertices: 128,
            max_primitives: 64,
            topology: 2,
        })
    );
}

#[test]
fn compute_programs_give_their_dispatch_settings() {
    let blob = fssm(&[(HwStage::Cs, &CODE)]);
    let p = &programs_of(&blob).unwrap()[0];
    assert_eq!(
        p.io,
        StageIo::Cs(ComputeIo {
            rsrc2: 0,
            threads: [0; 3]
        })
    );
    // 5 user SGPRs, thread ids in v0-v1, 1 KiB LDS.
    let cs = ComputeIo {
        rsrc2: 0x1098A,
        threads: [16, 16, 1],
    };
    assert_eq!(
        (cs.user_sgprs(), cs.thread_id_vgprs(), cs.lds_bytes()),
        (5, 2, 1024)
    );
}

#[test]
fn every_native_blob_is_read_and_other_kinds_are_skipped() {
    let es = xbch(&fssm(&[(HwStage::Es, &CODE)]));
    let vs = xbch(&fssm(&[(HwStage::Vs, &CODE)]));
    let part = dxil(&[(0x12, &[0; 16]), (KIND_NATIVE, &es), (KIND_NATIVE, &vs)]);
    let stages: Vec<_> = native::programs(&part)
        .unwrap()
        .iter()
        .map(|p| p.stage)
        .collect();
    assert_eq!(stages, [HwStage::Es, HwStage::Vs]);
    assert_eq!(native::programs(&part).unwrap()[0].io, StageIo::None);
}

#[test]
fn the_pc_layout_has_no_native_programs() {
    assert!(native::programs(&[0u8; 64]).unwrap().is_empty());
    assert!(
        native::programs(&dxil(&[(0x0a, b"opts")]))
            .unwrap()
            .is_empty()
    );
    let bytes = dxbc::build(&[(FourCc::SFI0, &[0; 8])]);
    assert!(ShaderContainer::parse(&bytes).unwrap().programs.is_empty());
}

#[test]
fn corrupt_blobs_are_errors() {
    let good = xbch(&fssm(&[(HwStage::Ls, &CODE)]));
    let corrupt = |at: usize, byte: u8| {
        let mut blob = good.clone();
        blob[at] = byte;
        native::programs(&dxil(&[(KIND_NATIVE, &blob)]))
    };
    assert!(matches!(
        corrupt(4, 9),
        Err(ContainerError::Version {
            what: "XBCH",
            found: 9
        })
    ));
    assert!(corrupt(16, 0xFF).is_err(), "stated size");
    assert!(matches!(
        corrupt(0x18 + 2, 0xFF),
        Err(ContainerError::Inflate(_))
    ));
    assert!(native::programs(&dxil(&[(KIND_NATIVE, &good[..20])])).is_err());
    let mut bad_record = fssm(&[(HwStage::Ls, &CODE)]);
    put(
        &mut bad_record,
        FSSM_HEADER + slot(HwStage::Ls),
        &u64::MAX.to_le_bytes(),
    );
    assert!(matches!(
        programs_of(&bad_record),
        Err(ContainerError::Truncated(_))
    ));
    let mut odd_code = fssm(&[(HwStage::Ls, &CODE[..6])]);
    fix_payload_size(&mut odd_code);
    assert!(matches!(
        programs_of(&odd_code),
        Err(ContainerError::Malformed(_))
    ));
    let mut many = dxil(&[]);
    put(&mut many, XDAT_OFFSET + 4, &65u32.to_le_bytes());
    assert!(matches!(
        native::programs(&many),
        Err(ContainerError::Limit { .. })
    ));
}

/// A metadata record of a resource the code reads.
fn fspx_resource(
    class: u8,
    root: u8,
    table_offset: u32,
    register: u32,
    user_data: u8,
    slot: u8,
) -> [u8; 32] {
    let mut r = [0u8; 32];
    r[0] = 0x41;
    r[4..6].copy_from_slice(&[class, root]);
    r[8..12].copy_from_slice(&table_offset.to_le_bytes());
    r[12..16].copy_from_slice(&register.to_le_bytes());
    r[20..23].copy_from_slice(&[4, user_data, slot]);
    r
}

/// An `ACCC` part's data: `code` as a compute program with 16 VGPRs.
fn fspx(code: &[u8], rsrc2: u32, threads: [u16; 3], wave32: bool, records: &[[u8; 32]]) -> Vec<u8> {
    use super::fspx::{HEADER, KIND_CODE, KIND_METADATA, KIND_PACKET, PACKET_WAVE32, VERSION};
    let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let flags = if wave32 { PACKET_WAVE32 } else { 0 };
    let packet = words(&[
        0,
        0,
        0,
        u32::from(threads[0]) | u32::from(threads[1]) << 16,
        u32::from(threads[2]) | u32::from(flags) << 16,
        if wave32 { 1 } else { 3 },
        rsrc2,
    ]);
    let mut meta = words(&[0x403, 0, u32::try_from(code.len() / 4).unwrap(), 0, 0, 0]);
    let mut hash = [0u8; 32];
    hash[0] = 0x43;
    records
        .iter()
        .chain([&hash])
        .for_each(|r| meta.extend_from_slice(r));
    let blobs: [(u32, &[u8]); 3] = [
        (KIND_PACKET, &packet),
        (KIND_CODE, code),
        (KIND_METADATA, &meta),
    ];
    let mut out = vec![0u8; HEADER + 16 * blobs.len()];
    for (i, (kind, blob)) in blobs.iter().enumerate() {
        let at = out.len();
        let entry = words(&[
            *kind,
            u32::try_from(at).unwrap(),
            u32::try_from(blob.len()).unwrap(),
            0,
        ]);
        put(&mut out, HEADER + 16 * i, &entry);
        out.extend_from_slice(blob);
    }
    let size = u32::try_from(out.len()).unwrap();
    put(
        &mut out,
        0,
        &words(&[u32::from_le_bytes(*b"FSPX"), VERSION, 3, size]),
    );
    out
}

#[test]
fn accc_parts_carry_one_compute_program() {
    let code = [0x00, 0x00, 0x81, 0xBF];
    let records = [
        fspx_resource(3, 3, 0x58, 11, 4, 0),
        fspx_resource(2, 1, 0, 0, 6, 2),
        fspx_resource(1, 4, 0, 0, 0, 0),
        [0x42; 32],
    ];
    let part = fspx(&code, 0x9c, [32, 1, 1], true, &records);
    let bytes = dxbc::build(&[(FourCc::ACCC, &part)]);
    let p = &ShaderContainer::parse(&bytes).unwrap().programs[0];
    assert_eq!(
        (p.stage, p.wave, p.vgprs),
        (HwStage::Cs, WaveSize::Wave32, 16)
    );
    assert_eq!(p.code, [0xBF81_0000]);
    assert_eq!(
        p.io,
        StageIo::Cs(ComputeIo {
            rsrc2: 0x9c,
            threads: [32, 1, 1]
        })
    );
    let roots: Vec<_> = p
        .user_data
        .iter()
        .map(|r| (r.kind, r.sgprs, r.user_data, r.slot))
        .collect();
    assert_eq!(
        roots,
        [(RootKind::Table, 1, 4, 0), (RootKind::Descriptor, 2, 6, 2)]
    );
    assert_eq!(p.resources.len(), 3);
    assert_eq!(p.resources[0].class, ResourceClass::Uav);
    assert_eq!(p.resources[2].root, RootKind::ImmediateSampler);
    let wave64 = fspx(&code, 0, [64, 1, 1], false, &[]);
    assert_eq!(fspx::program(&wave64).unwrap().wave, WaveSize::Wave64);
    let mut bad = wave64.clone();
    bad[4] = 2;
    assert!(matches!(
        fspx::program(&bad),
        Err(ContainerError::Version { .. })
    ));
    let constants = fspx(
        &code,
        0,
        [64, 1, 1],
        false,
        &[fspx_resource(2, 0, 0, 0, 4, 0)],
    );
    assert!(
        fspx::program(&constants).is_err(),
        "root constants are not an FSPX root kind"
    );
}

#[test]
fn dxbc_headers_and_part_tables_are_checked() {
    assert_eq!(Dxbc::parse(b"nope"), Err(ContainerError::NotDxbc));
    let good = dxbc::build(&[(FourCc::SFI0, &[0; 8]), (FourCc::HASH, &[9; 20])]);
    let parsed = Dxbc::parse(&good).unwrap();
    assert_eq!(parsed.parts.len(), 2);
    assert_eq!(parsed.part(FourCc::HASH).unwrap().data, &[9; 20]);
    let mut bad = good.clone();
    bad[0x20] = 0xFF;
    assert!(matches!(
        Dxbc::parse(&bad),
        Err(ContainerError::Truncated(_))
    ));
    assert!(
        Dxbc::parse(&good[..good.len() - 1]).is_err(),
        "size beyond the data"
    );
    let mut many = good;
    put(
        &mut many,
        0x1C,
        &u32::try_from(MAX_PARTS + 1).unwrap().to_le_bytes(),
    );
    assert!(matches!(
        Dxbc::parse(&many),
        Err(ContainerError::Limit { .. })
    ));
}

#[test]
fn signature_names_must_end_and_be_ascii() {
    let mut sig = signature::build(&[("COLOR", 0, 0, 0xF)]);
    let end = sig.len() - 1;
    sig[end] = b'X';
    assert!(signature::parse(&sig).is_err());
    sig[end] = 0;
    sig[end - 1] = 0xC3;
    assert!(signature::parse(&sig).is_err());
}
