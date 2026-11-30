//! Raw program tests on blobs and code built here, in the observed
//! layouts; translations are validated by DXC where it is installed.

use super::super::dxbc::{self, FourCc};
use super::*;
use crate::asm::{self, Asm, int, op, v};
use crate::hlsl::{Options, Signatures, Stage, Translation, UserSource, translate};

const BUFFER_STORE_DWORD: u32 = 0x1c;

/// A root parameter for [`root_signature`].
enum Param {
    Table,
    Constants(u32),
    Cbv,
}

/// A serialized root signature (version 1.1) of `params` and `flags`.
fn root_signature(params: &[Param], flags: u32) -> Vec<u8> {
    let count = u32::try_from(params.len()).unwrap();
    let table = 24u32;
    let mut head = Vec::new();
    let mut bodies = Vec::new();
    let mut body_at = table + 12 * count;
    for p in params {
        let (kind, body): (u32, Vec<u32>) = match p {
            // One range, its body after the parameter's: one UAV.
            Param::Table => (0, vec![1, body_at + 8, 1, 1, 0, 0, 0, u32::MAX]),
            Param::Constants(n) => (1, vec![0, 0, *n]),
            Param::Cbv => (2, vec![0, 0, 0]),
        };
        head.extend([kind, 0, body_at]);
        body_at += 4 * u32::try_from(body.len()).unwrap();
        bodies.extend(body);
    }
    let mut rts: Vec<u32> = vec![2, count, table, 0, body_at, flags];
    rts.extend(head);
    rts.extend(bodies);
    let bytes: Vec<u8> = rts.iter().flat_map(|w| w.to_le_bytes()).collect();
    dxbc::build(&[(FourCc::RTS0, &bytes)])
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// A 0x41 record: `class` through root kind `kind`, at `offset` dwords of
/// its table, in user data `user_data` of root parameter `slot`.
fn used(class: u32, kind: u32, offset: u32, user_data: u32, slot: u32) -> [u32; 8] {
    [
        RECORD_USED,
        class | kind << 8,
        offset,
        0,
        4,
        4 | user_data << 8 | slot << 16,
        u32::MAX,
        0,
    ]
}

/// A resource blob of `records`, then a declared resource and a hash.
fn resource_blob(first: u32, records: &[[u32; 8]]) -> Vec<u8> {
    let mut words = match first {
        COMPUTE_BLOB => vec![COMPUTE_BLOB, 0, 0, 0, 0, 0],
        _ => vec![GRAPHICS_BLOB, 0, 0, 0],
    };
    for r in records {
        words.extend(r);
    }
    words.extend([RECORD_DECLARED, 0, 0x7_0101, 0, 1, 0, u32::MAX, 0]);
    words.extend([RECORD_HASH, 1, 2, 3, 4, 0, 0, 0]);
    let size = u32::try_from(4 * words.len()).unwrap();
    words[1] = size;
    bytes(&words)
}

/// `s_mov_b32 s5, 0; s_load_dwordx4 s[8:11], s[4:5], 0; v_mov_b32 v1, 7;
/// buffer_store_dword v1, v0, s[8:11] offen`: through the table whose
/// address is user-data dword 4, word 7 to every lane's offset.
fn table_store_code() -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 5, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 8, 4, 0))
        .w(asm::vop1(op::V_MOV_B32, 1, int(7)))
        .i(&asm::mubuf(BUFFER_STORE_DWORD, 1, 0, 8, int(0)))
        .end();
    a.words()
}

/// A compute state blob: 64x1x1 threads, 32 lanes, 16 VGPRs, 5 user SGPRs
/// and one thread id component.
fn compute_state() -> Vec<u8> {
    let rsrc2 = 5 << 1;
    bytes(&[0, 0, 0, 64 | 1 << 16, 1 | 1 << 20, 1, rsrc2])
}

fn dxc_compile(t: &Translation) -> bool {
    let Ok(dxc) = crate::dxc::Dxc::shared() else {
        assert!(
            crate::dxc::find().is_err(),
            "DXC is installed but did not load"
        );
        return false;
    };
    let job = crate::dxc::Job {
        source: &t.source,
        entry: t.interface.entry,
        profile: t.interface.profile,
        arguments: Translation::compile_arguments(),
    };
    let r = dxc.compile(&job);
    assert!(r.is_ok(), "{r:?}\n{}", t.source);
    true
}

/// The translation of `raw`, read back from its record first.
fn translated(raw: RawProgram) -> Translation {
    let record = Record::Program(raw).encode().unwrap();
    assert!(Record::is_record(&record));
    let back = Record::decode(&record).unwrap().into_program().unwrap();
    let outputs = back.outputs();
    let sigs = Signatures {
        outputs: &outputs,
        ..Signatures::default()
    };
    translate(&back.program, sigs, &Options::default()).expect("translates")
}

#[test]
fn user_data_follows_the_root_signature_then_the_heaps() {
    let root = root_signature(
        &[Param::Table, Param::Constants(3), Param::Cbv, Param::Table],
        VIEW_HEAP_INDEXED | SAMPLER_HEAP_INDEXED,
    );
    let params = root_layout(&root, GRAPHICS_USER_DATA).unwrap();
    let got: Vec<_> = params
        .iter()
        .map(|p| (p.kind, p.user_data, p.sgprs, p.slot))
        .collect();
    assert_eq!(
        got,
        [
            (RootKind::Table, 8, 1, 0),
            (RootKind::Constants, 9, 3, 1),
            (RootKind::Descriptor, 12, 2, 2),
            (RootKind::Table, 14, 1, 3),
            (RootKind::ResourceHeap, 15, 1, u8::MAX),
            (RootKind::SamplerHeap, 16, 1, u8::MAX),
        ]
    );
    let only_samplers = root_signature(&[Param::Table], SAMPLER_HEAP_INDEXED);
    let params = root_layout(&only_samplers, COMPUTE_USER_DATA).unwrap();
    assert_eq!(params[1].kind, RootKind::SamplerHeap);
    assert_eq!(params[1].user_data, 5);
    assert!(root_layout(b"not a root signature", 0).is_err());
}

#[test]
fn a_compute_program_from_its_blobs_translates_and_validates() {
    let root = root_signature(&[Param::Table], 0);
    let code = bytes(&table_store_code());
    let blob = resource_blob(COMPUTE_BLOB, &[used(3, 3, 0, 4, 0)]);
    let parts = Parts {
        code: &code,
        resources: &blob,
        root: &root,
    };
    let program = compute(&compute_state(), parts).unwrap();
    assert_eq!(
        (program.stage, program.wave),
        (HwStage::Cs, WaveSize::Wave32)
    );
    assert_eq!(program.vgprs, 16);
    let StageIo::Cs(io) = &program.io else {
        panic!("{:?}", program.io)
    };
    assert_eq!((io.threads, io.user_sgprs()), ([64, 1, 1], 5));
    assert_eq!(program.resources.len(), 1, "only the 0x41 records");
    let r = program.resources[0];
    assert_eq!(
        (r.class, r.root, r.user_data, r.slot),
        (ResourceClass::Uav, RootKind::Table, 4, 0)
    );
    let t = translated(RawProgram {
        program,
        targets: [0; 8],
    });
    let i = &t.interface;
    assert_eq!(
        (i.stage, i.threads, i.wave_size),
        (Stage::Compute, [64, 1, 1], Some(32))
    );
    let table = UserSource::TableBase {
        parameter: 0,
        samplers: false,
    };
    assert!(
        i.user_data
            .iter()
            .any(|u| u.dword == 4 && u.source == table),
        "{i:?}"
    );
    dxc_compile(&t);
}

/// Compute code that builds a buffer descriptor around the root
/// descriptor in user data 4 and 5 (16-byte records, 4 of them), loads
/// the record at the thread's index with `buffer_load_dwordx4 ... idxen`
/// and stores it back with `buffer_store_dwordx4 ... idxen`.
fn record_copy_code() -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 8, 4))
        .w(asm::sop2(op::S_OR_B32, 9, 5, asm::LITERAL))
        .w(16 << 16)
        .w(asm::sop1(op::S_MOV_B32, 10, asm::LITERAL))
        .w(4)
        .w(asm::sop1(op::S_MOV_B32, 11, int(0)))
        .i(&[
            0x38 << 26 | 0x0e << 18 | 1 << 13,
            0x80 << 24 | 2 << 16 | 4 << 8,
        ])
        .i(&[
            0x38 << 26 | 0x1e << 18 | 1 << 13,
            0x80 << 24 | 2 << 16 | 4 << 8,
        ])
        .end();
    a.words()
}

/// [`table_store_code`] with the descriptor loaded from the table made a
/// raw one in registers before the store, as the title's programs make a
/// structured buffer's: its stride (`s_bfe_u32`) times its records, the
/// stride cleared, raw bounds in dword 3.
fn patched_table_store_code() -> Vec<u32> {
    const S_MUL_I32: u32 = 0x26;
    const S_BFE_U32: u32 = 0x27;
    const S_AND_B32: u32 = 0x0e;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 5, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 8, 4, 0))
        .w(asm::sop2(S_BFE_U32, 12, 9, asm::LITERAL))
        .w(0x000e_0010)
        .w(asm::sop2(S_MUL_I32, 10, 10, 12))
        .w(asm::sop2(S_AND_B32, 9, 9, asm::LITERAL))
        .w(0xc000_ffff)
        .w(asm::sop2(op::S_OR_B32, 11, 11, asm::LITERAL))
        .w(0x3000_0000)
        .w(asm::vop1(op::V_MOV_B32, 1, int(7)))
        .i(&asm::mubuf(BUFFER_STORE_DWORD, 1, 0, 8, int(0)))
        .end();
    a.words()
}

#[test]
fn a_table_descriptor_the_code_computes_with_is_read_from_the_heap() {
    let root = root_signature(&[Param::Table], 0);
    let code = bytes(&patched_table_store_code());
    let blob = resource_blob(COMPUTE_BLOB, &[used(3, 3, 0, 4, 0)]);
    let parts = Parts {
        code: &code,
        resources: &blob,
        root: &root,
    };
    let program = compute(&compute_state(), parts).unwrap();
    let t = translated(RawProgram {
        program,
        targets: [0; 8],
    });
    let heap = |high| crate::hlsl::HostConstant::HeapAddress {
        samplers: false,
        high,
    };
    let constants: Vec<_> = t.interface.host_constants.iter().map(|c| c.1).collect();
    assert!(
        constants.contains(&heap(false)) && constants.contains(&heap(true)),
        "its dwords come from the view heap through the page table: {constants:?}"
    );
    assert!(
        t.interface.page_writes,
        "the store goes through the page table"
    );
    dxc_compile(&t);
}

#[test]
fn an_indexed_access_of_a_descriptor_in_registers_bounds_the_whole_record_by_its_index() {
    let root = root_signature(&[Param::Cbv], 0);
    let code = bytes(&record_copy_code());
    let blob = resource_blob(COMPUTE_BLOB, &[]);
    let parts = Parts {
        code: &code,
        resources: &blob,
        root: &root,
    };
    let state = bytes(&[0, 0, 0, 64 | 1 << 16, 1 | 1 << 20, 1, 6 << 1]);
    let program = compute(&state, parts).unwrap();
    let t = translated(RawProgram {
        program,
        targets: [0; 8],
    });
    assert!(t.interface.page_table && t.interface.page_writes);
    // The hardware checks an index against the records once a record:
    // no dword past the first is bounded by the index plus its offset.
    for k in [4, 8, 12] {
        assert!(
            !t.source.contains(&format!(" + {k}u) < ")),
            "dword {}: {}",
            k / 4,
            t.source
        );
    }
    dxc_compile(&t);
}

/// A graphics state blob of the vertex layout: 32 VGPRs a stage, 12 user
/// SGPRs, one interpolated input reading parameter 1, `PERSP_CENTER`.
fn vertex_state() -> Vec<u8> {
    let mut words = vec![0u32; 0x184 / 4];
    words[1] = 4;
    words[0x038 / 4] = 7;
    words[0x03c / 4] = 12 << 1;
    words[0x04c / 4] = 7;
    words[0x050 / 4] = 12 << 1;
    words[0x058 / 4] = 2;
    words[0x05c / 4] = 1;
    words[0x170 / 4] = 1;
    bytes(&words)
}

/// A layout blob with render target 0 of `format` and `elements` (name,
/// format).
fn layout_blob(format: u8, elements: &[(&str, u32)]) -> Vec<u8> {
    let mut b = vec![0u8; 0x50];
    b[0x10] = format;
    b[0x1c..0x20].copy_from_slice(&u32::MAX.to_le_bytes());
    b[0x25] = 1;
    b[0x26] = 3;
    b[0x28] = 1;
    b[0x4c..0x50].copy_from_slice(&u32::try_from(elements.len()).unwrap().to_le_bytes());
    for (k, (name, format)) in elements.iter().enumerate() {
        b.extend(u32::try_from(name.len() + 1).unwrap().to_le_bytes());
        b.extend(name.as_bytes());
        b.push(0);
        let offset = 12 * u32::try_from(k).unwrap();
        for f in [0, *format, 0, offset, 0, 0] {
            b.extend(f.to_le_bytes());
        }
    }
    b
}

/// `exp pos0 v1-v4 done; exp param1 v2-v5` after setting v1-v5.
fn vertex_code() -> Vec<u32> {
    let mut a = Asm::new();
    for (r, value) in [(1, 0), (2, 1), (3, 0), (4, 1), (5, 1)] {
        a.w(asm::vop1(op::V_MOV_B32, r, int(value)));
    }
    a.i(&[
        0x3E << 26 | 1 << 11 | 12 << 4 | 0xF,
        1 | 2 << 8 | 3 << 16 | 4 << 24,
    ])
    .i(&[0x3E << 26 | 33 << 4 | 0xF, 2 | 3 << 8 | 4 << 16 | 5 << 24])
    .end();
    a.words()
}

/// `v_interp_p1_f32`/`p2` of attribute 0's x and y, then `exp mrt0`.
fn pixel_code() -> Vec<u32> {
    let p1 = |dst: u32, chan: u32| 0x32 << 26 | dst << 18 | chan << 8;
    let p2 = |dst: u32, chan: u32| 0x32 << 26 | dst << 18 | 1 << 16 | chan << 8 | 1;
    let mut a = Asm::new();
    a.w(p1(2, 0))
        .w(p2(2, 0))
        .w(p1(3, 1))
        .w(p2(3, 1))
        .w(asm::vop1(op::V_MOV_B32, 4, v(2)))
        .w(asm::vop1(op::V_MOV_B32, 5, v(3)))
        .i(&asm::exp_mrt0(2))
        .end();
    a.words()
}

#[test]
fn a_vertex_and_a_pixel_program_link_by_parameter_number() {
    let state = vertex_state();
    let registers = Registers::parse(&state).unwrap();
    assert_eq!(registers.kind(), StateKind::Vertex);
    let root = root_signature(&[], 0);
    let (vs_code, ps_code) = (bytes(&vertex_code()), bytes(&pixel_code()));
    let blob = resource_blob(GRAPHICS_BLOB, &[]);
    let parts = |code| Parts {
        code,
        resources: &blob,
        root: &root,
    };
    let vs = vertex(&registers, parts(&vs_code)).unwrap();
    let ps = pixel(&registers, parts(&ps_code)).unwrap();
    assert_eq!((vs.wave, vs.vgprs, ps.vgprs), (WaveSize::Wave64, 32, 32));
    let StageIo::Ps {
        inputs, input_addr, ..
    } = &ps.io
    else {
        panic!("{:?}", ps.io)
    };
    assert_eq!(
        (inputs.len(), inputs[0].row, inputs[0].attr, *input_addr),
        (1, 1, 0, 2)
    );
    let layout = Layout::parse(&layout_blob(28, &[])).unwrap();
    let targets = layout.targets.map(record::component_type);
    let vt = translated(RawProgram {
        program: vs,
        targets: [0; 8],
    });
    let pt = translated(RawProgram {
        program: ps,
        targets,
    });
    assert_eq!(
        vt.interface.parameters,
        vec![1],
        "the exported parameter's row"
    );
    assert_eq!(pt.interface.parameters, vec![1], "the row it interpolates");
    dxc_compile(&vt);
    dxc_compile(&pt);
}

#[test]
fn a_layout_blob_gives_formats_and_its_input_elements() {
    let layout = Layout::parse(&layout_blob(30, &[("POSITION", 6), ("TEXCOORD", 16)])).unwrap();
    assert_eq!(
        (layout.targets[0], layout.target_count, layout.topology_type),
        (30, 1, 3)
    );
    assert_eq!((layout.sample_mask, layout.samples), (u32::MAX, [1, 0]));
    let names: Vec<_> = layout
        .elements
        .iter()
        .map(|e| (e.name.as_str(), e.format, e.offset))
        .collect();
    assert_eq!(names, [("POSITION", 6, 0), ("TEXCOORD", 16, 12)]);
    assert_eq!(record::component_type(30), 1, "R8G8B8A8_UINT");
    assert_eq!(record::component_type(28), 3, "R8G8B8A8_UNORM");
    assert_eq!(record::component_type(0), 0);
    let mut short = layout_blob(0, &[("POSITION", 6)]);
    short.truncate(short.len() - 4);
    assert!(Layout::parse(&short).is_err());
}

#[test]
fn records_say_why_a_program_was_not_taken_and_reject_other_bytes() {
    let unread = Record::Unread {
        stage: HwStage::Ms,
        reason: UNREAD_MESH_GROUP,
    };
    let back = Record::decode(&unread.encode().unwrap()).unwrap();
    assert_eq!(back, unread);
    assert_eq!(
        back.into_program(),
        Err(RawError::Unread(UNREAD_MESH_GROUP))
    );
    let foreign = Record::Unread {
        stage: HwStage::Ms,
        reason: "a reason of no record",
    };
    assert!(foreign.encode().is_err());
    assert!(!Record::is_record(b"DXBC"));
    assert!(Record::decode(b"DXBC....").is_err());
    let mut bad = unread.encode().unwrap();
    bad[4] = 9;
    assert!(matches!(
        Record::decode(&bad),
        Err(ContainerError::Version { .. })
    ));
    bad.truncate(10);
    assert!(Record::decode(&bad).is_err());
}

#[test]
fn blobs_of_unknown_layouts_are_errors_and_each_layout_has_its_own_programs() {
    let mut state = vertex_state();
    state[4] = 5;
    assert!(matches!(
        Registers::parse(&state),
        Err(ContainerError::Version { .. })
    ));
    assert!(Registers::parse(&state[..0x40]).is_err());
    let vertex_blob = vertex_state();
    let vertex = Registers::parse(&vertex_blob).unwrap();
    assert_eq!(vertex.mesh_group(), Err(RawError::Unread(UNREAD_NO_MESH)));
    let state = mesh_state(&[1]);
    let mesh = Registers::parse(&state).unwrap();
    assert_eq!(mesh.vs_rsrc1(), Err(RawError::Unread(UNREAD_NO_VERTEX)));
    assert_eq!(mesh.ps_inputs(), Ok(vec![1]), "0x54 bytes later");
    assert!(matches!(
        resources(&bytes(&[7, 0, 0, 0])),
        Err(ContainerError::Version { .. })
    ));
    let mut odd = resource_blob(GRAPHICS_BLOB, &[]);
    odd[16] = 0x44;
    assert!(matches!(resources(&odd), Err(ContainerError::Malformed(_))));
}

/// A graphics state blob of the mesh layout: 32 VGPRs a stage, 12 user
/// SGPRs, 512 bytes of LDS, groups of 128 vertices and 128 triangles,
/// `PERSP_CENTER`, and a pixel input per `inputs` (its
/// `SPI_PS_INPUT_CNTL`).
fn mesh_state(inputs: &[u32]) -> Vec<u8> {
    let mut words = vec![0u32; 0x1d8 / 4 + inputs.len()];
    words[1] = 6;
    words[0x04c / 4] = 7;
    words[0x050 / 4] = 12 << 1;
    words[0x060 / 4] = 7;
    words[0x064 / 4] = 12 << 1 | 1 << 19;
    words[0x070 / 4] = 128 | 128 << 11 | 128 << 22;
    words[0x088 / 4] = 2;
    words[0x0ac / 4] = 2;
    words[0x0b0 / 4] = u32::try_from(inputs.len()).unwrap();
    for (k, &cntl) in inputs.iter().enumerate() {
        words[0x1c4 / 4 + k] = cntl;
    }
    bytes(&words)
}

/// The vertex program's exports, then `exp prim v1 done`: lane n's
/// position, parameter 1 and primitive.
fn mesh_code() -> Vec<u32> {
    let mut code = vertex_code();
    let end = code.pop();
    assert_eq!(end, Some(0xBF81_0000));
    code.extend([0x3E << 26 | 1 << 11 | 20 << 4 | 1, 1, 0xBF81_0000]);
    code
}

#[test]
fn a_mesh_and_a_pixel_program_link_by_parameter_number() {
    let state = mesh_state(&[1]);
    let registers = Registers::parse(&state).unwrap();
    assert_eq!(registers.kind(), StateKind::Mesh);
    let root = root_signature(&[Param::Table], 0);
    let (ms_code, ps_code) = (bytes(&mesh_code()), bytes(&pixel_code()));
    let blob = resource_blob(GRAPHICS_BLOB, &[used(3, 3, 0, 8, 0)]);
    let parts = |code| Parts {
        code,
        resources: &blob,
        root: &root,
    };
    let ms = mesh(&registers, parts(&ms_code)).unwrap();
    let ps = pixel(&registers, parts(&ps_code)).unwrap();
    assert_eq!(
        (ms.stage, ms.wave, ms.vgprs),
        (HwStage::Ms, WaveSize::Wave64, 32)
    );
    assert_eq!(ms.lds_bytes, Some(512));
    assert_eq!(ms.user_data[0].user_data, GRAPHICS_USER_DATA);
    let StageIo::Ms(io) = &ms.io else {
        panic!("{:?}", ms.io)
    };
    assert_eq!(
        (io.threads, io.max_vertices, io.max_primitives, io.topology),
        (128, 128, 128, 2)
    );
    let layout = Layout::parse(&layout_blob(28, &[])).unwrap();
    let targets = layout.targets.map(record::component_type);
    let mt = translated(RawProgram {
        program: ms,
        targets,
    });
    let pt = translated(RawProgram {
        program: ps,
        targets,
    });
    let i = &mt.interface;
    assert_eq!(
        (i.stage, i.threads, i.wave_size),
        (Stage::Mesh, [128, 1, 1], None)
    );
    let limits = i.mesh.expect("mesh limits");
    assert_eq!((limits.vertices, limits.primitives), (128, 128));
    assert_eq!(i.parameters, vec![1], "the exported parameter's row");
    assert_eq!(pt.interface.parameters, vec![1], "the row it interpolates");
    dxc_compile(&mt);
    dxc_compile(&pt);
}

#[test]
fn a_mesh_group_the_host_does_not_run_is_unread() {
    let root = root_signature(&[], 0);
    let code = bytes(&mesh_code());
    let blob = resource_blob(GRAPHICS_BLOB, &[]);
    let parts = Parts {
        code: &code,
        resources: &blob,
        root: &root,
    };
    for onchip in [256 | 128 << 11, 128, 0] {
        let mut state = mesh_state(&[]);
        state[0x070..0x074].copy_from_slice(&u32::to_le_bytes(onchip));
        let registers = Registers::parse(&state).unwrap();
        assert_eq!(
            mesh(&registers, parts).map(|_| ()),
            Err(RawError::Unread(UNREAD_MESH_GROUP)),
            "{onchip:#x}"
        );
    }
}

#[test]
fn a_pixel_programs_inputs_start_and_end_where_its_registers_do() {
    // Inputs of parameters 0 (flat), 1 and 2 (16 bits, two per dword),
    // after zeros and before dwords that are no input's, in each layout.
    let cntls = [1 << 10, 1, 2 | 1 << 19 | 1 << 25];
    let mut mesh = mesh_state(&cntls);
    mesh.extend(0x7006u32.to_le_bytes());
    let mut vertex = vertex_state();
    vertex[0x05c..0x060].copy_from_slice(&3u32.to_le_bytes());
    vertex.truncate(0x170);
    vertex.extend(bytes(&cntls));
    vertex.extend(bytes(&[0x7006, 6]));
    let root = root_signature(&[], 0);
    let blob = resource_blob(GRAPHICS_BLOB, &[]);
    let code = bytes(&pixel_code());
    for state in [mesh, vertex] {
        let registers = Registers::parse(&state).unwrap();
        let parts = Parts {
            code: &code,
            resources: &blob,
            root: &root,
        };
        let ps = pixel(&registers, parts).unwrap();
        let StageIo::Ps { inputs, .. } = &ps.io else {
            panic!("{:?}", ps.io)
        };
        let seen: Vec<_> = inputs
            .iter()
            .map(|i| (i.attr, i.row, i.flat, i.fp16, i.pack2))
            .collect();
        let want = [
            (0, 0, true, false, false),
            (1, 1, false, false, false),
            (2, 2, false, true, true),
        ];
        assert_eq!(seen, want);
    }
}

/// `v_cvt_f32_u32_sdwa v<dst>, v<src> src0_sel:<sel>` (4 the low word, 5
/// the high).
fn cvt_word(dst: u32, src: u32, sel: u32) -> [u32; 2] {
    [asm::vop1(0x06, dst, 0xF9), src | 6 << 8 | sel << 16]
}

/// Pixel code that turns `POS_FIXED_PT` (in v2, after `PERSP_CENTER`) into
/// the pixel's centre as the title's programs do, and exports it.
fn pixel_position_code() -> Vec<u32> {
    let mut a = Asm::new();
    a.i(&cvt_word(4, 2, 4))
        .i(&cvt_word(5, 2, 5))
        // v_add_f32 v4, 0.5, v4; v_add_f32 v5, 0.5, v5.
        .w(asm::vop2(op::V_ADD_F32, 4, 240, 4))
        .w(asm::vop2(op::V_ADD_F32, 5, 240, 5))
        .w(asm::vop1(op::V_MOV_B32, 6, v(4)))
        .w(asm::vop1(op::V_MOV_B32, 7, v(5)))
        .i(&asm::exp_mrt0(4))
        .end();
    a.words()
}

/// The pixel program of `pixel_position_code` with `SPI_PS_INPUT_ENA`
/// `ena`, and its render targets' types.
fn pixel_position_program(ena: u32) -> RawProgram {
    let root = root_signature(&[], 0);
    let blob = resource_blob(GRAPHICS_BLOB, &[]);
    let mut state = vertex_state();
    state[0x058..0x05c].copy_from_slice(&ena.to_le_bytes());
    let registers = Registers::parse(&state).unwrap();
    let code = bytes(&pixel_position_code());
    let parts = Parts {
        code: &code,
        resources: &blob,
        root: &root,
    };
    let layout = Layout::parse(&layout_blob(2, &[])).unwrap();
    RawProgram {
        program: pixel(&registers, parts).unwrap(),
        targets: layout.targets.map(record::component_type),
    }
}

#[test]
fn a_pixel_program_reads_its_integer_position_from_sv_position() {
    // `PERSP_CENTER` and `POS_FIXED_PT`.
    let t = translated(pixel_position_program(2 | 1 << 15));
    assert!(
        t.source
            .contains("((uint(vi_pos.x) & 0xFFFFu) | (uint(vi_pos.y) << 16))"),
        "x in the low half, y in the high: {}",
        t.source
    );
    dxc_compile(&t);
    // Without the bit, nothing sets v2 on entry.
    let raw = pixel_position_program(2);
    let outputs = raw.outputs();
    let sigs = Signatures {
        outputs: &outputs,
        ..Signatures::default()
    };
    assert_eq!(
        translate(&raw.program, sigs, &Options::default()).map(|_| ()),
        Err(crate::hlsl::Refusal::Entry(crate::ir::Reg::vgpr(2)))
    );
}

/// Vertex code that fetches its position as the title's raw vertex
/// programs do: the descriptor of table entry `slot` loaded from the
/// vertex buffer table (user data 0 and 1, copied first), read at the
/// vertex index plus the base vertex (user data 2) with `fetch`; then
/// `exp pos0` of it and `exp param1` of a constant.
fn fetching_vertex_code(slot: u32, fetch: [u32; 2]) -> Vec<u32> {
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B64, 12, 0))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 12, 12, 16 * slot))
        // v_add_nc_u32 v0, s2, v0.
        .w(asm::vop2(0x25, 0, 2, 0))
        .i(&fetch);
    for r in 8..12 {
        a.w(asm::vop1(op::V_MOV_B32, r, int(1)));
    }
    a.i(&[
        0x3E << 26 | 1 << 11 | 12 << 4 | 0xF,
        4 | 5 << 8 | 6 << 16 | 7 << 24,
    ])
    .i(&[0x3E << 26 | 33 << 4 | 0xF, 8 | 9 << 8 | 10 << 16 | 11 << 24])
    .end();
    a.words()
}

/// `buffer_load_dwordx4 v[4:7], v0, s[12:15], 0 idxen`.
const FETCH_DWORDX4: [u32; 2] = [
    0x38 << 26 | 0x0e << 18 | 1 << 13,
    0x80 << 24 | 3 << 16 | 4 << 8,
];

/// `buffer_load_format_xyzw v[4:7], v0, s[12:15], 0 idxen`: the format
/// from the descriptor.
const FETCH_FORMAT: [u32; 2] = [
    0x38 << 26 | 0x03 << 18 | 1 << 13,
    0x80 << 24 | 3 << 16 | 4 << 8,
];

/// The raw vertex program of `code`, with no root parameters.
fn raw_vertex(code: &[u32]) -> RawProgram {
    let root = root_signature(&[], 0);
    let blob = resource_blob(GRAPHICS_BLOB, &[]);
    let state = vertex_state();
    let registers = Registers::parse(&state).unwrap();
    let code = bytes(code);
    let parts = Parts {
        code: &code,
        resources: &blob,
        root: &root,
    };
    RawProgram {
        program: vertex(&registers, parts).unwrap(),
        targets: [0; 8],
    }
}

#[test]
fn a_vertex_program_reads_its_vertex_buffer_table_and_base_vertex_from_the_console() {
    let t = translated(raw_vertex(&fetching_vertex_code(1, FETCH_DWORDX4)));
    let sources: Vec<_> = t
        .interface
        .user_data
        .iter()
        .map(|u| (u.dword, u.source))
        .collect();
    assert_eq!(
        sources,
        [
            (0, UserSource::VertexTable { high: false }),
            (1, UserSource::VertexTable { high: true }),
        ]
    );
    let base = t
        .interface
        .host_constants
        .iter()
        .find(|c| c.1 == crate::hlsl::HostConstant::BaseVertex);
    assert!(
        base.is_some_and(|&(k, _)| t.source.contains(&format!("vi_hc({k})"))),
        "dword 2 is the base vertex host constant: {:?}",
        t.interface.host_constants
    );

    assert!(
        t.interface.page_table,
        "the table and the buffer through it"
    );
    assert!(
        t.source.contains("= vi_vid;") && !t.source.contains("vi_vid +"),
        "the program adds the base vertex itself: {}",
        t.source
    );
    assert!(
        t.source.contains("0x00000010u"),
        "entry 1, 16 bytes on: {}",
        t.source
    );
    dxc_compile(&t);
    let format = raw_vertex(&fetching_vertex_code(0, FETCH_FORMAT));
    let outputs = format.outputs();
    let sigs = Signatures {
        outputs: &outputs,
        ..Signatures::default()
    };
    assert_eq!(
        translate(&format.program, sigs, &Options::default()).map(|_| ()),
        Err(crate::hlsl::Refusal::Descriptor(
            "a vertex fetch that takes its format from the vertex buffer table"
        )),
        "the host's table has no format"
    );
}

/// A wave32 pixel program whose loop adds 1 to v0 and discards the lanes
/// where `0.5 < v0`, its only way out the discard's exit (no lane left);
/// with `counted`, the loop also ends after a scalar count of 4.
fn discard_loop(counted: bool) -> NativeProgram {
    const V_CMPX_LT_F32: u32 = 0x11;
    const S_ANDN2_B32: u32 = 0x14;
    const S_ADD_U32: u32 = 0x00;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 18, asm::EXEC))
        .w(asm::sop1(op::S_MOV_B32, 19, int(0)))
        .label("loop")
        .w(asm::vop2(op::V_ADD_F32, 0, 242, 0))
        .w(asm::vopc(V_CMPX_LT_F32, 240, 0))
        .w(asm::sop2(S_ANDN2_B32, 18, 18, asm::EXEC))
        .branch(op::S_CBRANCH_SCC0, "kill")
        .w(asm::sop1(op::S_MOV_B32, asm::EXEC, 18));
    if counted {
        a.w(asm::sop2(S_ADD_U32, 19, 19, int(1)))
            .w(asm::sopc(op::S_CMP_LG_U32, 19, int(4)))
            .branch(op::S_CBRANCH_SCC1, "loop")
            .w(asm::vop1(op::V_MOV_B32, 2, 242))
            .w(asm::vop1(op::V_MOV_B32, 3, 242))
            .w(asm::vop1(op::V_MOV_B32, 4, 242))
            .w(asm::vop1(op::V_MOV_B32, 5, 242))
            .i(&asm::exp_mrt0(2))
            .end();
    } else {
        a.branch(op::S_BRANCH, "loop");
    }
    a.label("kill")
        .w(asm::sop1(op::S_MOV_B32, asm::EXEC, 18))
        .end();
    NativeProgram {
        stage: HwStage::Ps,
        wave: WaveSize::Wave32,
        code: a.words(),
        vgprs: 8,
        sgprs: None,
        lds_bytes: None,
        user_data: Vec::new(),
        resources: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 2,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    }
}

#[test]
fn a_loop_only_the_discard_of_every_lane_leaves_is_refused() {
    // Here a discarded lane runs on as its quad's helper, so such a loop
    // would never end (DXC refuses it: "Loop must have break").
    let raw = RawProgram {
        program: discard_loop(false),
        targets: [3, 0, 0, 0, 0, 0, 0, 0],
    };
    let outputs = raw.outputs();
    let sigs = Signatures {
        outputs: &outputs,
        ..Signatures::default()
    };
    assert_eq!(
        translate(&raw.program, sigs, &Options::default()).map(|_| ()),
        Err(crate::hlsl::Refusal::Flow(
            "a loop that only the discard of every lane leaves"
        ))
    );
    // With an exit of its own, it translates and compiles.
    let t = translated(RawProgram {
        program: discard_loop(true),
        targets: [3, 0, 0, 0, 0, 0, 0, 0],
    });
    assert!(t.source.contains("discard;"), "{}", t.source);
    dxc_compile(&t);
}
