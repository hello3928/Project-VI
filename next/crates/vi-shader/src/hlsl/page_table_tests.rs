//! Title addresses through the page table on the GPU
//! ([`super::gpu_host`]): those below 4 GiB in its first entries, those of
//! the window from its base after them, and any other reading 0 and
//! dropping writes.

use super::Options;
use super::gpu_host::{Bindings, HIGH_PAGES, TITLE_BASE, TITLE_BYTES, host};
use super::tests::{compile, compute, lanes_program, ok};
use crate::isa::WaveSize;

const LANES: usize = 32;
/// The high dword of the window's base, and the page of it title memory
/// is mapped at.
const BASE_HIGH: u32 = 9;
const PAGE: u32 = 5;

/// Each lane's dword at offset 512 from the address `user` stored at
/// offset 768, with title memory at `bindings`' page: the stored dwords.
fn copied(user: [u32; 2], bindings: &Bindings) -> Option<Vec<u32>> {
    let Some(host) = host() else {
        eprintln!("no GPU host; skipped");
        return None;
    };
    let t = ok(
        &compute(lanes_program(&[]), WaveSize::Wave32, 32, 0),
        Options::default(),
    );
    let Some(dxil) = compile(&t) else {
        eprintln!("no DXC; skipped");
        return None;
    };
    let mut memory = vec![0u32; TITLE_BYTES / 4];
    for (k, w) in (0u32..).zip(&mut memory[128..128 + LANES]) {
        *w = 0x100 + k;
    }
    let mut h = host
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ran = h.run_with(&dxil, &user, bindings, &mut memory, 1);
    assert!(ran.is_ok(), "{ran:?}");
    Some(memory[192..192 + LANES].to_vec())
}

/// Title memory at [`PAGE`] of the window from [`BASE_HIGH`] << 32.
fn window() -> Bindings {
    let mut bindings = Bindings {
        high_page: Some(PAGE as usize),
        ..Bindings::default()
    };
    bindings.host_constants[1] = BASE_HIGH;
    bindings
}

#[test]
fn addresses_below_4_gib_and_in_the_window_reach_their_own_pages_on_the_gpu() {
    const { assert!((PAGE as usize) < HIGH_PAGES) };
    let copies: Vec<u32> = (0x100..0x120).collect();
    let nothing = vec![0; LANES];
    // A base above 4 GiB leaves the pages below it where they are.
    let mut low = Bindings::default();
    low.host_constants[1] = BASE_HIGH;
    let Some(got) = copied([TITLE_BASE, 0], &low) else {
        return;
    };
    assert_eq!(got, copies, "below 4 GiB");
    let at = PAGE << 16;
    let cases = [
        ("in the window", [at, BASE_HIGH], &copies),
        ("the same low dword below 4 GiB", [at, 0], &nothing),
        (
            "another page of the window",
            [at + 0x1_0000, BASE_HIGH],
            &nothing,
        ),
        ("below the window", [at, BASE_HIGH - 1], &nothing),
        ("past the window", [at, BASE_HIGH + 33], &nothing),
    ];
    for (what, user, want) in cases {
        let Some(got) = copied(user, &window()) else {
            return;
        };
        assert_eq!(&got, want, "{what}: {user:x?}");
    }
}
