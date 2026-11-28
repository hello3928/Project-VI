//! The console's `DXGI_FORMAT` numbers as the host takes them.
//!
//! The console numbers its formats as PC does, and adds a few: 116 and
//! 117 (10-bit float colour), 118 to 120 (16-bit depth with 8-bit stencil
//! in two planes), 189 to 191 (as the old runtime found them,
//! `crates/pvi-gpu/src/resource.rs`). The depth formats become PC's
//! 32-bit float depth with stencil (20, 21, 22), which hold at least as
//! much; the others have no host format and pass unchanged, so D3D12
//! refuses what uses them, and that is logged where it happens.

/// The host format number for the console's `format`.
#[must_use]
pub(crate) fn host_format(format: u32) -> u32 {
    match format {
        118 => 20,
        119 => 21,
        120 => 22,
        other => other,
    }
}

/// Depth formats, their typeless resource formats, and the formats
/// shaders read them as: depth 32 with stencil, 32, 24 with stencil, 16.
const DEPTH: [(u32, u32, u32); 4] = [(20, 19, 21), (40, 39, 41), (45, 44, 46), (55, 53, 56)];

/// The format a host texture of console `format` is made in: a depth
/// texture is typeless, so that it can be both a depth target and read.
#[must_use]
pub(crate) fn resource_format(format: u32, depth: bool) -> u32 {
    let host = host_format(format);
    if !depth {
        return host;
    }
    DEPTH.iter().find(|d| d.0 == host).map_or(host, |d| d.1)
}

/// The format a depth target view of a resource of `format` takes.
#[must_use]
pub(crate) fn depth_view_format(format: u32) -> u32 {
    let host = host_format(format);
    DEPTH.iter().find(|d| d.1 == host).map_or(host, |d| d.0)
}

/// The format a shader view of a resource of `format` takes.
#[must_use]
pub(crate) fn read_view_format(format: u32) -> u32 {
    DEPTH
        .iter()
        .find(|d| d.1 == format || d.0 == format)
        .map_or(format, |d| d.2)
}

/// The integer formats (unsigned and signed), which D3D12 does not blend.
const INTEGER: [u32; 21] = [
    3, 4, 7, 8, 12, 14, 17, 18, 25, 30, 32, 36, 38, 42, 43, 50, 52, 57, 59, 62, 64,
];

/// Whether `format` is an integer format, which D3D12 does not blend.
#[must_use]
pub(crate) fn is_integer(format: u32) -> bool {
    INTEGER.contains(&format)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_depth_formats_become_pc_float_depth_and_the_rest_pass() {
        assert_eq!(host_format(118), 20);
        assert_eq!(host_format(120), 22);
        assert_eq!(host_format(28), 28);
        assert!(is_integer(30) && !is_integer(28));
    }
}
