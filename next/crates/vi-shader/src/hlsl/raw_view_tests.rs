//! A raw view whose descriptor's base lies off a 16-byte boundary, on the
//! GPU ([`super::gpu_host`]): the host makes the view from the base
//! rounded down, as `vi-gpu` does, and the program's loads and stores
//! land at the console's addresses.

use super::gpu_host::{Bindings, TITLE_BASE, TITLE_BYTES, host};
use super::tests::{compile, ok};
use super::{HostConstant, Options};
use crate::asm::{self, Asm, NULL, int, op};
use crate::container::{ComputeIo, HwStage, NativeProgram, RootKind, RootParam, StageIo};
use crate::isa::WaveSize;

const BUFFER_STORE_DWORD: u32 = 0x1c;
const V_LSHLREV_B32: u32 = 0x1a;
/// Title memory's byte the view heap starts at.
const HEAP: u32 = 0x100;
/// Lanes of the one wave.
const LANES: usize = 32;

/// A 32-lane compute program with a view table at user data 0: lane `n`
/// copies dword `n` of the raw view at table entry 1 to dword `n + 64`.
fn copy_program() -> NativeProgram {
    let mut store = asm::mubuf(BUFFER_STORE_DWORD, 2, 1, 8, NULL);
    store[0] |= 256;
    let mut a = Asm::new();
    a.w(asm::sop1(op::S_MOV_B32, 1, int(0)))
        .i(&asm::smem(op::S_LOAD_DWORDX4, 8, 0, 0x20))
        .w(asm::vop2(V_LSHLREV_B32, 1, int(2), 0))
        .i(&asm::mubuf(op::BUFFER_LOAD_DWORD, 2, 1, 8, NULL))
        .i(&store)
        .end();
    NativeProgram {
        stage: HwStage::Cs,
        wave: WaveSize::Wave32,
        code: a.words(),
        vgprs: 8,
        sgprs: Some(16),
        lds_bytes: Some(0),
        user_data: vec![RootParam {
            kind: RootKind::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        resources: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [u32::try_from(LANES).unwrap_or(0), 1, 1],
        }),
    }
}

/// Runs [`copy_program`] with its view's base at title memory byte
/// `base`, the host view from `base` rounded down to 16 bytes, and checks
/// every lane's copy.
fn copies_at(base: u32) {
    let Some(host) = host() else {
        eprintln!("no GPU host; skipped");
        return;
    };
    let t = ok(&copy_program(), Options::default());
    let Some(dxil) = compile(&t) else {
        eprintln!("no DXC; skipped");
        return;
    };
    let mut bindings = Bindings {
        written_slots: vec![(1, 1)],
        second_view: (base & !15) / 4,
        ..Bindings::default()
    };
    for &(dword, c) in &t.interface.host_constants {
        let value = match c {
            HostConstant::HeapAddress {
                samplers: false,
                high: false,
            } => TITLE_BASE + HEAP,
            _ => 0,
        };
        bindings.host_constants[usize::from(dword)] = value;
    }
    let mut memory = vec![0u32; TITLE_BYTES / 4];
    // Entry 1 of the heap: a raw buffer descriptor at `base`, 512 bytes.
    let entry = usize::try_from((HEAP + 0x20) / 4).unwrap_or(0);
    memory[entry..entry + 4].copy_from_slice(&[TITLE_BASE + base, 0, 512, 0]);
    let first = usize::try_from(base / 4).unwrap_or(0);
    for (k, w) in memory[first - 4..first + 100].iter_mut().enumerate() {
        *w = 0x1000 + u32::try_from(k).unwrap_or(0);
    }
    let input = memory.clone();
    let mut h = host
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ran = h.run_with(&dxil, &[0], &bindings, &mut memory, 1);
    assert!(ran.is_ok(), "{ran:?}");
    // The dwords around the copy keep their values: a view off by a word
    // would copy shifted, into one of them.
    for at in [first + 63, first + 64 + LANES] {
        assert_eq!(memory[at], input[at], "base {base:#x}, dword {at}");
    }
    for n in 0..LANES {
        assert_eq!(
            memory[first + 64 + n],
            input[first + n],
            "base {base:#x}, lane {n}\n{}",
            t.source
        );
    }
}

#[test]
fn a_raw_view_off_a_16_byte_boundary_reads_and_writes_the_consoles_bytes_on_the_gpu() {
    for base in [0x1000, 0x1004, 0x1008, 0x100c] {
        copies_at(base);
    }
}
