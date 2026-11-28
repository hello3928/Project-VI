//! Primitive topologies: the console's numbers, and the host's.
//!
//! **The console's contract.** `IASetPrimitiveTopology(topology)` takes
//! PC's `D3D_PRIMITIVE_TOPOLOGY` numbers (points 1, lines 2 and 3,
//! triangles 4 and 5, the adjacency forms 10 to 13, patch lists 33 to
//! 64) and adds its own: triangle fans 6, rectangle lists 17, line loops
//! 18, quad lists 19 and quad strips 20 (as the old runtime found them,
//! `crates/pvi-gpu/src/draw.rs`). A rectangle list gives three corners
//! per rectangle and the hardware adds the fourth. Grand Theft Auto VI
//! draws its full-screen passes as rectangle lists.
//!
//! **What we do.** A host list is only ever given a topology the host
//! defines ([`host_topology`]): a number the host does not know stops the
//! GPU when the list runs, draw or no draw (on the RTX 3060, driver
//! 616.92, `IASetPrimitiveTopology(17)` alone in a list removes the
//! device with `DXGI_ERROR_DEVICE_HUNG`, and DRED shows no operation
//! started). The console's own become the nearest host list, counted and
//! logged at most once a second: rectangle and quad lists and triangle
//! fans become triangle lists, quad strips triangle strips, line loops
//! line strips. Numbers neither side defines become triangle lists too.
//!
//! A rectangle list's fourth corners are made by the geometry program a
//! pipeline of rectangles gets (`crate::xbox::rectangles`), which draws
//! each triangle of the list as its whole rectangle.
//!
//! **Not done yet.** Quads drawn as triangle lists show one of their two
//! triangles, fans and loops the wrong shapes, and a rectangle list drawn
//! with a pipeline not made for rectangles one triangle of each.

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D::{
    D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_LINESTRIP, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
};

/// The console's triangle fan.
pub(crate) const TRIANGLE_FAN: u32 = 6;
/// The console's rectangle list: three corners per rectangle.
pub(crate) const RECTANGLE_LIST: u32 = 17;
/// The console's line loop.
pub(crate) const LINE_LOOP: u32 = 18;
/// The console's quad list.
pub(crate) const QUAD_LIST: u32 = 19;
/// The console's quad strip.
pub(crate) const QUAD_STRIP: u32 = 20;

/// Console-only topologies were drawn as the nearest host one.
static CONSOLE_ONLY: RateLimited =
    RateLimited::new("console-only primitive topologies are drawn as the nearest host topology");

/// A topology neither the host nor the console defines was drawn as a
/// triangle list.
static UNKNOWN: RateLimited =
    RateLimited::new("a primitive topology no one defines is drawn as a triangle list");

/// Whether the host defines topology `value`.
pub(crate) const fn is_host_topology(value: u32) -> bool {
    matches!(value, 0..=5 | 10..=13 | 33..=64)
}

/// Whether `value` is one of the console's own topologies.
pub(crate) const fn is_console_only(value: u32) -> bool {
    matches!(
        value,
        TRIANGLE_FAN | RECTANGLE_LIST | LINE_LOOP | QUAD_LIST | QUAD_STRIP
    )
}

/// The host topology for the console's `value`: itself where the host
/// defines it, else the nearest host list (see the module's "What we
/// do"), counted.
pub(crate) fn host_topology(value: u32) -> D3D_PRIMITIVE_TOPOLOGY {
    if is_host_topology(value) {
        // The host's numbers fit in an i32.
        return D3D_PRIMITIVE_TOPOLOGY(value.cast_signed());
    }
    if is_console_only(value) {
        if let Some(count) = CONSOLE_ONLY.tick() {
            tracing::debug!(topology = value, count, "{}", CONSOLE_ONLY.message());
        }
    } else if let Some(count) = UNKNOWN.tick() {
        tracing::warn!(topology = value, count, "{}", UNKNOWN.message());
    }
    nearest(value)
}

/// The nearest host topology to a console-only (or unknown) `value`.
const fn nearest(value: u32) -> D3D_PRIMITIVE_TOPOLOGY {
    match value {
        QUAD_STRIP => D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
        LINE_LOOP => D3D_PRIMITIVE_TOPOLOGY_LINESTRIP,
        // Rectangle lists, quad lists, fans and unknown numbers.
        _ => D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::{AdapterChoice, CommandPool, HostDevice, Queue};

    #[test]
    fn host_topologies_pass_through_unchanged() {
        for value in (0..=5).chain(10..=13).chain(33..=64) {
            assert_eq!(host_topology(value).0.cast_unsigned(), value);
        }
    }

    #[test]
    fn console_only_topologies_become_host_lists() {
        assert_eq!(
            host_topology(RECTANGLE_LIST),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        );
        assert_eq!(
            host_topology(QUAD_LIST),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        );
        assert_eq!(
            host_topology(TRIANGLE_FAN),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        );
        assert_eq!(
            host_topology(QUAD_STRIP),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP
        );
        assert_eq!(host_topology(LINE_LOOP), D3D_PRIMITIVE_TOPOLOGY_LINESTRIP);
    }

    #[test]
    fn no_value_reaches_the_host_undefined_by_it() {
        for value in [
            TRIANGLE_FAN,
            RECTANGLE_LIST,
            LINE_LOOP,
            QUAD_LIST,
            QUAD_STRIP,
        ] {
            assert!(is_console_only(value) && !is_host_topology(value));
        }
        for value in (0..=1024).chain([u32::MAX, 0x8000_0000]) {
            let host = host_topology(value).0.cast_unsigned();
            assert!(is_host_topology(host), "{value} became {host}");
        }
    }

    /// Every topology a console value becomes is set on one host list,
    /// which runs on the GPU without removing the device.
    #[test]
    fn every_topology_the_host_is_given_runs_on_the_gpu() {
        let _serial = crate::xbox::testing::serial();
        let device = match HostDevice::new(AdapterChoice::Hardware) {
            Ok(device) => device,
            Err(e) => {
                eprintln!("skipped: no D3D12 device ({e})");
                return;
            }
        };
        let pool = CommandPool::new(&device, 1).unwrap();
        let mut queue = Queue::new(&device, &pool).unwrap();
        let recording = pool.acquire().unwrap();
        for value in 0..=64 {
            // SAFETY: sets state on an open list.
            unsafe {
                recording
                    .list()
                    .IASetPrimitiveTopology(host_topology(value));
            }
        }
        let ticket = queue.submit([recording]).unwrap();
        queue.wait(ticket, Duration::from_secs(10)).unwrap();
        assert_eq!(device.removed_reason(), None);
    }
}
