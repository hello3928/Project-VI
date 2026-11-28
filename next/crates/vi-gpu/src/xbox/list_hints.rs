//! List methods that set state the host pipelines never use, or that only
//! tune the console's hardware: each is accepted and does nothing.
//!
//! **The console's contract** (newer layout, as the old runtime found the
//! slots, `crates/pvi-gpu/src/list.rs`; Grand Theft Auto VI calls each of
//! them on its first frame):
//!
//! - 0x230, `OMSetDepthBounds(min, max)`: the range the depth bounds test
//!   passes.
//! - 0x258 `(u32, u32)`: a hint about the order pixel programs see depth
//!   in (the title passes 0 and 8).
//! - 0x3f0, `RSSetShadingRate(rate, combiners)`: variable-rate shading
//!   (the title passes rate 0, one pixel per shading sample).
//! - 0x470 `(u64)`: called from the title's state flush with all ones, its
//!   result unused; what it does is not known.
//!
//! **What we do.** Nothing, and that is the host's behaviour as made: host
//! pipelines are made without the depth bounds test (the second depth
//! description is narrowed to the first, `crate::xbox::pipeline_state`),
//! so its range is never read; a host list shades every pixel, which is
//! what rate 0 asks for (a coarser rate asks to shade less, never to cover
//! other pixels, so shading every pixel only costs the host more work); a
//! depth-order hint has no host counterpart. 0x470 returns 0. Each call is
//! logged at `trace`.
//!
//! **Not done yet.** Shading rates other than 1x1 are not passed to the
//! host (`ID3D12GraphicsCommandList5::RSSetShadingRate`), and the depth
//! bounds test is not made.

use crate::xbox::object::{TABLE_SLOTS, This, guard};

/// `OMSetDepthBounds(min, max)` (0x230): the host pipelines run no depth
/// bounds test.
extern "system" fn depth_bounds(_this: This, min: f32, max: f32) {
    guard((), || {
        tracing::trace!(min, max, "depth bounds: no host test reads them");
    });
}

/// The pixel depth-order hint (0x258).
extern "system" fn depth_order(_this: This, first: u32, second: u32) {
    guard((), || tracing::trace!(first, second, "a depth-order hint"));
}

/// `RSSetShadingRate(rate, combiners)` (0x3f0): host lists shade every
/// pixel.
extern "system" fn shading_rate(_this: This, rate: u32, _combiners: *const u32) {
    guard((), || {
        tracing::trace!(rate, "shading rate: every pixel is shaded");
    });
}

/// The state-flush call (0x470), not known: 0.
extern "system" fn state_flush(_this: This, value: u64) -> u64 {
    guard(0, || {
        tracing::trace!(value, "state flush");
        0
    })
}

/// Fills `table` with this module's methods (newer layout).
pub(crate) const fn fill(table: &mut [*const (); TABLE_SLOTS]) {
    table[70] = depth_bounds as *const (); // 0x230
    table[75] = depth_order as *const (); // 0x258
    table[126] = shading_rate as *const (); // 0x3f0
    table[142] = state_flush as *const (); // 0x470
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xbox::object::missing_table;

    #[test]
    fn the_hint_slots_are_filled_and_their_calls_do_nothing() {
        let mut table = missing_table::<0>();
        let before = table;
        fill(&mut table);
        for slot in [70, 75, 126, 142] {
            assert_ne!(table[slot], before[slot], "slot {:#x} is written", slot * 8);
        }
        let this = core::ptr::null_mut();
        depth_bounds(this, 0.0, 1.0);
        depth_order(this, 0, 8);
        shading_rate(this, 0, core::ptr::null());
        assert_eq!(state_flush(this, u64::MAX), 0);
    }
}
