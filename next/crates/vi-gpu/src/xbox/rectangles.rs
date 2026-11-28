//! Rectangle lists on the host: a geometry program of ours adds the
//! fourth corner the console's hardware adds.
//!
//! **The console's contract.** A rectangle list (topology 17, pipelines of
//! topology type 19) gives three corners of each rectangle; the hardware
//! makes the fourth, opposite the corner where the two given edges meet,
//! and draws the rectangle. Grand Theft Auto VI draws its full-screen
//! passes this way (three vertices a draw, the right angle at the second).
//!
//! **What we do.** A host has no rectangles, so a pipeline of rectangles
//! gets a geometry program ([`source`]) that takes each triangle the
//! vertex program made and emits it as a strip of four: the corner whose
//! edges are closest to perpendicular on screen, the two others in the
//! triangle's order (so its winding, and culling, stay as given), and the
//! fourth corner, their sum less the first. Parameters are extrapolated
//! the same way, channel by channel, as 32-bit floats, which is what an
//! affine attribute over a rectangle is; a channel equal at all three
//! corners is passed as its bits. The program is declared with the vertex
//! program's own outputs (`SV_Position`, then `ATTR0` up to its highest
//! row, `docs/shader-abi.md`, "Stage to stage"), so it links with the
//! vertex program before it and every pixel program after it; it reads no
//! resource, so it needs nothing of the root signature. Each pipeline
//! thread compiles the program once per row count ([`RectangleShaders`]).
//!
//! **Not done yet.** Parameters holding two 16-bit halves are extrapolated
//! as one float when they differ between corners, and corners of unequal
//! `w` are extrapolated in clip space, not on screen; neither appears in
//! a full-screen pass. Quad lists (topology type 32) are still drawn as
//! triangles (`crate::xbox::topology`).

use std::fmt::Write as _;

use vi_shader::dxc::{Dxc, Job};
use vi_shader::hlsl::Translation;

/// The console's topology type of rectangle lists.
pub(crate) const RECTANGLES: i32 = 19;

/// The most parameter rows a stage passes on beside its position: D3D12
/// has 32 output registers a vertex, and the position takes one.
pub(crate) const MAX_ROWS: usize = 31;

/// The geometry program for a vertex program of `rows` parameter rows
/// (`ATTR0` to `ATTR<rows - 1>`).
#[must_use]
pub(crate) fn source(rows: usize) -> String {
    debug_assert!(rows <= MAX_ROWS);
    let mut s = String::with_capacity(2048 + rows * 96);
    s.push_str("struct V {\n  float4 pos : SV_Position;\n");
    for r in 0..rows {
        let _ = writeln!(s, "  nointerpolation uint4 a{r} : ATTR{r};");
    }
    s.push_str(
        "};\n\
         uint4 vi_far(uint4 c, uint4 a, uint4 b) {\n\
         \x20 uint4 r;\n\
         \x20 [unroll] for (uint i = 0u; i < 4u; i++)\n\
         \x20   r[i] = (a[i] == c[i] && b[i] == c[i]) ? c[i]\n\
         \x20     : asuint(asfloat(a[i]) + asfloat(b[i]) - asfloat(c[i]));\n\
         \x20 return r;\n\
         }\n\
         V vi_corner(V c, V a, V b) {\n\
         \x20 V d;\n\
         \x20 d.pos = a.pos + b.pos - c.pos;\n",
    );
    for r in 0..rows {
        let _ = writeln!(s, "  d.a{r} = vi_far(c.a{r}, a.a{r}, b.a{r});");
    }
    s.push_str(
        "  return d;\n\
         }\n\
         float vi_skew(float4 c, float4 a, float4 b) {\n\
         \x20 float2 o = c.xy / c.w;\n\
         \x20 float2 e = a.xy / a.w - o;\n\
         \x20 float2 f = b.xy / b.w - o;\n\
         \x20 return abs(dot(e, f)) / max(length(e) * length(f), 1e-30f);\n\
         }\n\
         [maxvertexcount(4)]\n\
         void main(triangle V v[3], inout TriangleStream<V> s) {\n\
         \x20 float k0 = vi_skew(v[0].pos, v[1].pos, v[2].pos);\n\
         \x20 float k1 = vi_skew(v[1].pos, v[2].pos, v[0].pos);\n\
         \x20 float k2 = vi_skew(v[2].pos, v[0].pos, v[1].pos);\n\
         \x20 uint k = (k1 < k0 && k1 <= k2) ? 1u : ((k2 < k0 && k2 < k1) ? 2u : 0u);\n\
         \x20 V c = v[k];\n\
         \x20 V a = v[(k + 1u) % 3u];\n\
         \x20 V b = v[(k + 2u) % 3u];\n\
         \x20 s.Append(c);\n\
         \x20 s.Append(a);\n\
         \x20 s.Append(b);\n\
         \x20 s.Append(vi_corner(c, a, b));\n\
         }\n",
    );
    s
}

/// The rows of parameters a vertex program declares: one past the highest
/// it writes.
#[must_use]
pub(crate) fn rows_of(parameters: &[u32]) -> usize {
    parameters
        .iter()
        .max()
        .map_or(0, |&r| usize::try_from(r).map_or(MAX_ROWS + 1, |r| r + 1))
}

/// One pipeline thread's geometry programs, by row count: each compiled
/// the first time a pipeline needs it, and a failure kept (logged once).
#[derive(Debug, Default)]
pub(crate) struct RectangleShaders {
    made: Vec<Made>,
}

/// One row count's program.
#[derive(Debug, Default)]
enum Made {
    /// Not asked for yet.
    #[default]
    Not,
    /// Compiled.
    Program(Vec<u8>),
    /// DXC refused it.
    Refused,
}

impl RectangleShaders {
    /// The compiled program for `rows` rows; `None` past [`MAX_ROWS`] or
    /// when DXC refuses it.
    pub(crate) fn get(&mut self, rows: usize) -> Option<&[u8]> {
        if rows > MAX_ROWS {
            return None;
        }
        if self.made.is_empty() {
            self.made.resize_with(MAX_ROWS + 1, Made::default);
        }
        let made = &mut self.made[rows];
        if matches!(made, Made::Not) {
            *made = compile(rows).map_or(Made::Refused, Made::Program);
        }
        match made {
            Made::Program(dxil) => Some(dxil),
            Made::Not | Made::Refused => None,
        }
    }
}

/// `rows`' program compiled, or `None` (logged).
fn compile(rows: usize) -> Option<Vec<u8>> {
    let source = source(rows);
    let job = Job {
        source: &source,
        entry: "main",
        profile: "gs_6_6",
        arguments: Translation::compile_arguments(),
    };
    let compiled = Dxc::shared()
        .map_err(|e| e.to_string())
        .and_then(|dxc| dxc.compile(&job).map_err(|e| e.to_string()));
    match compiled {
        Ok(c) => Some(c.dxil),
        Err(error) => {
            tracing::warn!(rows, %error, "no rectangle program; rectangles are drawn as triangles");
            None
        }
    }
}

#[cfg(test)]
#[path = "rectangles_tests.rs"]
mod gpu_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_program_declares_the_vertex_program_s_rows_in_order() {
        let s = source(3);
        let rows: Vec<usize> = (0..3)
            .map(|r| s.find(&format!(": ATTR{r};")).expect("declared"))
            .collect();
        assert!(rows.windows(2).all(|w| w[0] < w[1]), "ascending");
        assert!(
            s.find("SV_Position").expect("position") < rows[0],
            "position first"
        );
        assert!(!s.contains("ATTR3"));
        assert_eq!(rows_of(&[1, 2]), 3);
        assert_eq!(rows_of(&[]), 0);
    }

    #[test]
    fn programs_of_every_row_count_compile_where_dxc_is_found() {
        if Dxc::shared().is_err() {
            return;
        }
        let mut shaders = RectangleShaders::default();
        for rows in [0, 1, 3, MAX_ROWS] {
            assert!(shaders.get(rows).is_some(), "{rows} rows compile");
        }
        assert!(shaders.get(MAX_ROWS + 1).is_none());
    }
}
