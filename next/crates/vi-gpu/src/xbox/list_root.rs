//! The root argument methods of D3D12.X command lists: what the title
//! sets per root parameter, kept per bind point for the draws that follow
//! (`crate::binding::user_data`).
//!
//! **The console's contract.** PC's methods at PC's slots (both layouts):
//! `SetComputeRootDescriptorTable` 0x118 and graphics 0x120 `(parameter,
//! handle)`; `Set*Root32BitConstant` 0x128 and 0x130 `(parameter, value,
//! offset)`; `Set*Root32BitConstants` 0x138 and 0x140 `(parameter, count,
//! values, offset)`; root CBVs 0x148 and 0x150, SRVs 0x158 and 0x160, UAVs
//! 0x168 and 0x170 `(parameter, address)`, the address a title GPU
//! address (as the old runtime found them, `crates/pvi-gpu/src/list.rs`).
//! Setting a root signature (0x108, 0x110) forgets the bind point's
//! arguments, as in D3D12.
//!
//! **What we do.** Each call records into the list's [`RootArgs`] and
//! nothing on the host list: a draw binds what its programs declare from
//! them. A parameter past [`MAX_ROOT_PARAMETERS`], or constants past what
//! is kept, are dropped and logged once a second.

use vi_core::RateLimited;

use crate::binding::user_data::{MAX_ROOT_PARAMETERS, RootArgs, RootValue};
use crate::xbox::list::with_recording;
use crate::xbox::object::{TABLE_SLOTS, This, guard};

/// Root arguments past what is kept were dropped.
static DROPPED: RateLimited =
    RateLimited::new("a root argument past what is kept (32 parameters of 32 dwords) was dropped");

/// Which bind point a method sets.
#[derive(Clone, Copy)]
enum Point {
    Compute,
    Graphics,
}

/// Runs `set` on bind point `point` of the open list `this`.
fn args(this: This, point: Point, set: impl FnOnce(&mut RootArgs) -> bool) {
    guard((), || {
        let kept = with_recording(this, |_, draw| match point {
            Point::Compute => set(&mut draw.compute_args),
            Point::Graphics => set(&mut draw.graphics_args),
        });
        if kept == Some(false)
            && let Some(count) = DROPPED.tick()
        {
            tracing::debug!(count, "{}", DROPPED.message());
        }
    });
}

extern "system" fn compute_table(this: This, parameter: u32, handle: u64) {
    args(this, Point::Compute, |a| {
        a.set(parameter, RootValue::Table(handle))
    });
}

extern "system" fn graphics_table(this: This, parameter: u32, handle: u64) {
    args(this, Point::Graphics, |a| {
        a.set(parameter, RootValue::Table(handle))
    });
}

extern "system" fn compute_constant(this: This, parameter: u32, value: u32, offset: u32) {
    args(this, Point::Compute, |a| {
        a.set_constants(parameter, offset, &[value])
    });
}

extern "system" fn graphics_constant(this: This, parameter: u32, value: u32, offset: u32) {
    args(this, Point::Graphics, |a| {
        a.set_constants(parameter, offset, &[value])
    });
}

/// `count` dwords at `values`, at most what one parameter keeps.
fn dwords<'a>(count: u32, values: *const u32) -> &'a [u32] {
    let n = usize::try_from(count).unwrap_or(0).min(64);
    if values.is_null() || n == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` dwords; at most 64 are read.
    unsafe { core::slice::from_raw_parts(values, n) }
}

extern "system" fn compute_constants(
    this: This,
    parameter: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    let values = dwords(count, values);
    args(this, Point::Compute, |a| {
        a.set_constants(parameter, offset, values)
    });
}

extern "system" fn graphics_constants(
    this: This,
    parameter: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    let values = dwords(count, values);
    args(this, Point::Graphics, |a| {
        a.set_constants(parameter, offset, values)
    });
}

extern "system" fn compute_address(this: This, parameter: u32, address: u64) {
    args(this, Point::Compute, |a| {
        a.set(parameter, RootValue::Address(address))
    });
}

extern "system" fn graphics_address(this: This, parameter: u32, address: u64) {
    args(this, Point::Graphics, |a| {
        a.set(parameter, RootValue::Address(address))
    });
}

/// `SetComputeRootSignature`: the bind point's arguments are forgotten.
extern "system" fn compute_signature(this: This, _root: This) {
    args(this, Point::Compute, |a| {
        a.clear();
        true
    });
}

/// `SetGraphicsRootSignature`: as for compute.
extern "system" fn graphics_signature(this: This, _root: This) {
    args(this, Point::Graphics, |a| {
        a.clear();
        true
    });
}

const _: () = assert!(MAX_ROOT_PARAMETERS <= 64);

/// Fills `table` with the root argument methods (both layouts).
pub(crate) const fn fill(table: &mut [*const (); TABLE_SLOTS]) {
    table[33] = compute_signature as *const (); // 0x108
    table[34] = graphics_signature as *const (); // 0x110
    table[35] = compute_table as *const (); // 0x118
    table[36] = graphics_table as *const (); // 0x120
    table[37] = compute_constant as *const (); // 0x128
    table[38] = graphics_constant as *const (); // 0x130
    table[39] = compute_constants as *const (); // 0x138
    table[40] = graphics_constants as *const (); // 0x140
    table[41] = compute_address as *const (); // 0x148 CBV
    table[42] = graphics_address as *const (); // 0x150
    table[43] = compute_address as *const (); // 0x158 SRV
    table[44] = graphics_address as *const (); // 0x160
    table[45] = compute_address as *const (); // 0x168 UAV
    table[46] = graphics_address as *const (); // 0x170
}
