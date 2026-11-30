//! The HLSL every translation starts with: the bindings of the contract
//! (`docs/shader-abi.md`) and the helpers lowerings call (`vi_*`):
//! console integer and float semantics, title memory through the page
//! table, views through the slot tables, typed-format decoding, and
//! group-shared memory.

use super::emit::Cx;

/// Bindings and helpers every program has.
const COMMON: &str = r"
cbuffer VIUser : register(b0) { uint4 vi_user[8]; };
cbuffer VIHost : register(b1, space1) { uint4 vi_host[2]; };
StructuredBuffer<uint> vi_view_slots : register(t0, space1);
StructuredBuffer<uint> vi_sampler_slots : register(t1, space1);
StructuredBuffer<uint2> vi_pages : register(t2, space1);
StructuredBuffer<uint> vi_view_strides : register(t3, space1);
StructuredBuffer<uint> vi_fixed_samplers : register(t4, space1);
StructuredBuffer<uint> vi_written_slots : register(t5, space1);
static uint vi_lane;
uint vi_ud(uint d) { return vi_user[d >> 2][d & 3u]; }
uint vi_hc(uint d) { return vi_host[d >> 2][d & 3u]; }
uint vi_half() { return (vi_lane >> 5) & 1u; }
uint vi_hlane() { return WaveGetLaneIndex(); }
uint vi_bit32(uint m) { return (m >> (vi_lane & 31u)) & 1u; }
uint vi_bit64(uint lo, uint hi) { return ((vi_lane < 32u ? lo : hi) >> (vi_lane & 31u)) & 1u; }
bool vi_in(uint4 b, uint l) { return l < 128u && ((b[l >> 5] >> (l & 31u)) & 1u) != 0u; }
uint vi_first_lane(uint4 b) {
  if (b.x != 0u) return firstbitlow(b.x);
  if (b.y != 0u) return 32u + firstbitlow(b.y);
  if (b.z != 0u) return 64u + firstbitlow(b.z);
  return 96u + firstbitlow(b.w);
}
uint vi_bfe_u32(uint v, uint off, uint w) {
  if (w == 0u) return 0u;
  uint s = v >> off;
  return w >= 32u ? s : (s & ((1u << w) - 1u));
}
uint vi_bfe_i32(uint v, uint off, uint w) {
  if (w == 0u) return 0u;
  uint s = v >> off;
  uint ww = min(w, 32u - off);
  return ww >= 32u ? s : asuint(asint(s << (32u - ww)) >> (32u - ww));
}
uint vi_clz(uint x) { return x == 0u ? 0xFFFFFFFFu : 31u - firstbithigh(x); }
uint vi_cls(uint x) { uint r = firstbithigh(asint(x)); return r == 0xFFFFFFFFu ? r : 31u - r; }
uint vi_ff1_64(uint64_t x) {
  uint lo = (uint)x; uint hi = (uint)(x >> 32);
  return lo != 0u ? firstbitlow(lo) : (hi != 0u ? 32u + firstbitlow(hi) : 0xFFFFFFFFu);
}
uint vi_clz64(uint64_t x) {
  uint lo = (uint)x; uint hi = (uint)(x >> 32);
  return hi != 0u ? 31u - firstbithigh(hi) : (lo != 0u ? 63u - firstbithigh(lo) : 0xFFFFFFFFu);
}
int vi_i24(uint x) { return asint(x << 8) >> 8; }
uint vi_wqm32(uint x) { uint t = x | (x >> 1); t |= t >> 2; return (t & 0x11111111u) * 15u; }
uint vi_quadmask32(uint x) {
  uint t = x | (x >> 1); t |= t >> 2; t &= 0x11111111u;
  uint r = 0u;
  [unroll] for (uint i = 0u; i < 8u; i++) r |= ((t >> (4u * i)) & 1u) << i;
  return r;
}
bool vi_quad_any(bool b) {
  uint4 m = WaveActiveBallot(b);
  uint l = WaveGetLaneIndex();
  return ((m[l >> 5] >> (l & 28u)) & 15u) != 0u;
}
uint vi_perm(uint a, uint b, uint sel) {
  uint64_t c = ((uint64_t)a << 32) | b;
  uint r = 0u;
  [unroll] for (uint i = 0u; i < 4u; i++) {
    uint s = (sel >> (8u * i)) & 0xFFu;
    uint v;
    if (s < 8u) v = (uint)(c >> (8u * s)) & 0xFFu;
    else if (s == 8u) v = ((b >> 15) & 1u) * 0xFFu;
    else if (s == 9u) v = ((b >> 31) & 1u) * 0xFFu;
    else if (s == 10u) v = ((a >> 15) & 1u) * 0xFFu;
    else if (s == 11u) v = ((a >> 31) & 1u) * 0xFFu;
    else if (s == 12u) v = 0u;
    else v = 0xFFu;
    r |= v << (8u * i);
  }
  return r;
}
float vi_mul_legacy(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }
float vi_med3(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }
float vi_fract(float x) { return min(x - floor(x), asfloat(0x3F7FFFFFu)); }
uint vi_f2u(float f) { return f >= 4294967040.0f ? 0xFFFFFFFFu : (f > 0.0f ? (uint)f : 0u); }
uint vi_f2i(float f) {
  if (f >= 2147483520.0f) return 0x7FFFFFFFu;
  if (f <= -2147483648.0f) return 0x80000000u;
  return f == f ? asuint((int)f) : 0u;
}
uint vi_class(uint s, uint e, uint m, uint emax, uint quiet, uint mask) {
  uint c;
  if (e == emax) c = m != 0u ? ((m & quiet) != 0u ? 1u : 0u) : (s != 0u ? 2u : 9u);
  else if (e == 0u) c = m == 0u ? (s != 0u ? 5u : 6u) : (s != 0u ? 4u : 7u);
  else c = s != 0u ? 3u : 8u;
  return (mask >> c) & 1u;
}
bool vi_class32(uint x, uint mask) { return vi_class(x >> 31, (x >> 23) & 0xFFu, x & 0x7FFFFFu, 0xFFu, 0x400000u, mask) != 0u; }
bool vi_class16(uint x, uint mask) { return vi_class((x >> 15) & 1u, (x >> 10) & 0x1Fu, x & 0x3FFu, 0x1Fu, 0x200u, mask) != 0u; }
uint vi_f16_rtz(float f) {
  uint h = f32tof16(f);
  float back = f16tof32(h);
  if (abs(back) > abs(f) && (h & 0x7FFFu) != 0u && (h & 0x7C00u) != 0x7C00u) h -= 1u;
  return h & 0xFFFFu;
}
uint64_t vi_double_bits(double d) { uint lo, hi; asuint(d, lo, hi); return ((uint64_t)hi << 32) | lo; }
float vi_cubema(float x, float y, float z) {
  if (abs(z) >= abs(x) && abs(z) >= abs(y)) return 2.0f * z;
  if (abs(y) >= abs(x)) return 2.0f * y;
  return 2.0f * x;
}
float vi_cubeid(float x, float y, float z) {
  if (abs(z) >= abs(x) && abs(z) >= abs(y)) return z < 0.0f ? 5.0f : 4.0f;
  if (abs(y) >= abs(x)) return y < 0.0f ? 3.0f : 2.0f;
  return x < 0.0f ? 1.0f : 0.0f;
}
float vi_cubesc(float x, float y, float z) {
  if (abs(z) >= abs(x) && abs(z) >= abs(y)) return z < 0.0f ? -x : x;
  if (abs(y) >= abs(x)) return x;
  return x < 0.0f ? z : -z;
}
float vi_cubetc(float x, float y, float z) {
  if (abs(z) >= abs(x) && abs(z) >= abs(y)) return -y;
  if (abs(y) >= abs(x)) return y < 0.0f ? -z : z;
  return -y;
}
float3 vi_cube_dir(float s, float t, float f) {
  float u = (s - 1.5f) * 2.0f; float v = (t - 1.5f) * 2.0f;
  uint face = ((uint)max(round(f), 0.0f)) & 7u;
  if (face == 0u) return float3(1.0f, -v, -u);
  if (face == 1u) return float3(-1.0f, -v, u);
  if (face == 2u) return float3(u, 1.0f, v);
  if (face == 3u) return float3(u, -1.0f, -v);
  if (face == 4u) return float3(u, -v, 1.0f);
  return float3(-u, -v, -1.0f);
}
uint vi_view_slot(uint i) { return vi_view_slots[i]; }
uint vi_written_slot(uint i) { return vi_written_slots[i]; }
uint vi_sampler_slot(uint i) { return vi_sampler_slots[i]; }
uint vi_view_stride(uint i) { return vi_view_strides[i]; }
bool vi_is_nan(uint x) { return (x & 0x7FFFFFFFu) > 0x7F800000u; }
uint vi_float_order(uint x) { return x ^ ((x >> 31) != 0u ? 0xFFFFFFFFu : 0x80000000u); }
uint vi_float_minmax(uint m, uint d, bool most) {
  if (vi_is_nan(d)) return vi_is_nan(m) ? (m | 0x00400000u) : m;
  if (vi_is_nan(m)) return d;
  return (vi_float_order(d) > vi_float_order(m)) == most && d != m ? d : m;
}
uint vi_atomic_float(RWByteAddressBuffer b, uint a, uint v, bool most) {
  uint o = 0u;
  b.InterlockedOr(a, 0u, o);
  [loop] for (;;) {
    uint n = vi_float_minmax(o, v, most);
    if (n == o) return o;
    uint seen = 0u;
    b.InterlockedCompareExchange(a, o, n, seen);
    if (seen == o) return o;
    o = seen;
  }
  return o;
}
uint vi_atomic_raw(RWByteAddressBuffer b, uint op, uint a, uint v, uint c) {
  uint o = 0u; int oi = 0;
  switch (op) {
    case 12u: return vi_atomic_float(b, a, v, false);
    case 13u: return vi_atomic_float(b, a, v, true);
    case 0u: b.InterlockedAdd(a, v, o); break;
    case 1u: b.InterlockedAdd(a, 0u - v, o); break;
    case 2u: b.InterlockedMin(a, asint(v), oi); o = asuint(oi); break;
    case 3u: b.InterlockedMin(a, v, o); break;
    case 4u: b.InterlockedMax(a, asint(v), oi); o = asuint(oi); break;
    case 5u: b.InterlockedMax(a, v, o); break;
    case 6u: b.InterlockedAnd(a, v, o); break;
    case 7u: b.InterlockedOr(a, v, o); break;
    case 8u: b.InterlockedXor(a, v, o); break;
    case 9u: b.InterlockedExchange(a, v, o); break;
    default: b.InterlockedCompareExchange(a, c, v, o); break;
  }
  return o;
}
void vi_store_raw(RWByteAddressBuffer b, uint a, uint v, uint mask) {
  if (mask == 0xFFFFFFFFu) { b.Store(a, v); return; }
  b.InterlockedAnd(a, ~mask);
  b.InterlockedOr(a, v & mask);
}
uint vi_view_word(uint i, uint a) {
  uint s = vi_written_slots[i];
  if (s == 0xFFFFFFFFu) return 0u;
  RWByteAddressBuffer b = ResourceDescriptorHeap[NonUniformResourceIndex(s)];
  return b.Load(a & ~3u);
}
uint vi_view_load(uint i, uint a) {
  uint sh = (a & 3u) * 8u;
  uint w = vi_view_word(i, a);
  return sh == 0u ? w : (w >> sh) | (vi_view_word(i, a + 4u) << (32u - sh));
}
void vi_view_store(uint i, uint a, uint v, uint mask) {
  uint s = vi_written_slots[i];
  if (s == 0xFFFFFFFFu) return;
  RWByteAddressBuffer b = ResourceDescriptorHeap[NonUniformResourceIndex(s)];
  vi_store_raw(b, a & ~3u, v, mask);
}
uint vi_view_atomic(uint op, uint i, uint a, uint v, uint c) {
  uint s = vi_written_slots[i];
  if (s == 0xFFFFFFFFu) return 0u;
  RWByteAddressBuffer b = ResourceDescriptorHeap[NonUniformResourceIndex(s)];
  return vi_atomic_raw(b, op, a & ~3u, v, c);
}
uint2 vi_page(uint lo, uint hi) {
  if (hi == 0u) return vi_pages[lo >> 16];
  uint blo = vi_hc(0); uint bhi = vi_hc(1);
  uint dlo = lo - blo; uint dhi = hi - bhi - (lo < blo ? 1u : 0u);
  if (dhi >= 33u) return uint2(0xFFFFFFFFu, 0u);
  return vi_pages[0x10000u + ((dlo >> 16) | (dhi << 16))];
}
uint vi_mem_word(uint lo, uint hi) {
  uint2 p = vi_page(lo, hi);
  if (p.x == 0xFFFFFFFFu) return 0u;
  RWByteAddressBuffer b = ResourceDescriptorHeap[NonUniformResourceIndex(p.x)];
  return b.Load(p.y + (lo & 0xFFFCu));
}
uint vi_mem_load(uint lo, uint hi) {
  uint sh = (lo & 3u) * 8u;
  uint a = lo & ~3u;
  uint w = vi_mem_word(a, hi);
  if (sh == 0u) return w;
  uint n = a + 4u;
  return (w >> sh) | (vi_mem_word(n, hi + (n < a ? 1u : 0u)) << (32u - sh));
}
void vi_mem_store(uint lo, uint hi, uint v, uint mask) {
  uint2 p = vi_page(lo, hi);
  if (p.x == 0xFFFFFFFFu) return;
  RWByteAddressBuffer b = ResourceDescriptorHeap[NonUniformResourceIndex(p.x)];
  vi_store_raw(b, p.y + (lo & 0xFFFCu), v, mask);
}
uint vi_mem_atomic(uint op, uint lo, uint hi, uint v, uint c) {
  uint2 p = vi_page(lo, hi);
  if (p.x == 0xFFFFFFFFu) return 0u;
  RWByteAddressBuffer b = ResourceDescriptorHeap[NonUniformResourceIndex(p.x)];
  return vi_atomic_raw(b, op, p.y + (lo & 0xFFFCu), v, c);
}
uint4 vi_window(uint4 d, uint e, uint bytes) {
  if (bytes == 0u) return d;
  uint s = bytes * 8u; uint r = 32u - s;
  return uint4((d.x >> s) | (d.y << r), (d.y >> s) | (d.z << r), (d.z >> s) | (d.w << r), (d.w >> s) | (e << r));
}
uint vi_chan_bits(uint4 d, uint off, uint w) {
  uint i = off >> 5; uint s = off & 31u;
  uint v = d[i] >> s;
  if (s + w > 32u && i < 3u) v |= d[i + 1u] << (32u - s);
  return w >= 32u ? v : (v & ((1u << w) - 1u));
}
uint vi_convert(uint v, uint w, uint num) {
  int sv = w >= 32u ? asint(v) : (asint(v << (32u - w)) >> (32u - w));
  float full = w >= 32u ? 4294967295.0f : (float)((1u << w) - 1u);
  float half = w >= 32u ? 2147483647.0f : (float)((1u << (w - 1u)) - 1u);
  switch (num) {
    case 0u: return asuint((float)v / full);
    case 1u: return asuint(max((float)sv / half, -1.0f));
    case 2u: return asuint((float)v);
    case 3u: return asuint((float)sv);
    case 4u: return v;
    case 5u: return asuint(sv);
    default:
      if (w == 32u) return v;
      if (w == 16u) return asuint(f16tof32(v));
      return asuint(f16tof32(v << (15u - w)));
  }
}
uint vi_format_fam(uint fmt, out uint num) {
  static const uint counts[14] = { 6u, 7u, 6u, 3u, 7u, 7u, 7u, 6u, 6u, 6u, 3u, 7u, 3u, 3u };
  uint n = fmt - 1u; uint fam = 14u;
  [unroll] for (uint f = 0u; f < 14u; f++) {
    if (fam == 14u) { if (n < counts[f]) fam = f; else n -= counts[f]; }
  }
  num = (fam < 14u && counts[fam] == 3u) ? n + 4u : n;
  return fmt == 0u ? 14u : fam;
}
uint4 vi_format_decode(uint4 d, uint fmt) {
  static const uint widths[14] = { 0x08u, 0x10u, 0x0808u, 0x20u, 0x1010u, 0x0A0B0Bu, 0x0B0B0Au,
    0x0A0A0A02u, 0x020A0A0Au, 0x08080808u, 0x2020u, 0x10101010u, 0x202020u, 0x20202020u };
  uint num;
  uint fam = vi_format_fam(fmt, num);
  if (fam >= 14u) return uint4(0u, 0u, 0u, 0u);
  uint ws = widths[fam];
  bool integer = num == 4u || num == 5u;
  uint4 r = uint4(0u, 0u, 0u, integer ? 1u : 0x3F800000u);
  uint off = 0u;
  [unroll] for (uint c = 0u; c < 4u; c++) {
    uint w = (ws >> (8u * c)) & 0xFFu;
    if (w != 0u) { r[c] = vi_convert(vi_chan_bits(d, off, w), w, num); off += w; }
  }
  return r;
}
uint4 vi_swizzle(uint4 r, uint word3, uint fmt) {
  uint num;
  vi_format_fam(fmt, num);
  uint one = (num == 4u || num == 5u) ? 1u : 0x3F800000u;
  uint4 o;
  [unroll] for (uint c = 0u; c < 4u; c++) {
    uint s = (word3 >> (3u * c)) & 7u;
    o[c] = s >= 4u ? r[s - 4u] : (s == 1u ? one : 0u);
  }
  return o;
}
uint vi_format_bytes(uint fmt) {
  static const uint bytes[15] = { 1u, 2u, 2u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 8u, 8u, 12u, 16u, 0u };
  uint num;
  return bytes[vi_format_fam(fmt, num)];
}
uint vi_typed_element(uint index, uint stride, uint offset, uint word3) {
  uint b = vi_format_bytes((word3 >> 12) & 0x7Fu);
  return b == 0u ? 0xFFFFFFFFu : (index * stride + offset) / b;
}
";

/// The exchange of wave-wide values through group-shared memory, for a
/// console wave that runs as several host waves: every lane stores its
/// value in `vi_wx` (by its index in the group) and sets its bit of the
/// console wave's lane mask in `vi_wb` where `g` holds. Three barriers
/// keep each use apart: the previous readers are done before the stores,
/// the mask is cleared before the bits are set, and all of it is written
/// before anyone reads. It is written for any host wave size.
fn wave_share(waves: u32) -> Vec<String> {
    vec![
        format!("groupshared uint vi_wx[{}];", 64 * waves),
        format!("groupshared uint vi_wb[{}];", 2 * waves),
        "static uint vi_gidx;".into(),
        "uint vi_wave_base() { return vi_gidx & ~63u; }".into(),
        "uint2 vi_share(uint v, bool g) {".into(),
        "  uint w = (vi_gidx >> 6) * 2u;".into(),
        "  GroupMemoryBarrierWithGroupSync();".into(),
        "  if (vi_lane == 0u) { vi_wb[w] = 0u; vi_wb[w + 1u] = 0u; }".into(),
        "  vi_wx[vi_gidx] = v;".into(),
        "  GroupMemoryBarrierWithGroupSync();".into(),
        "  if (g) InterlockedOr(vi_wb[w + (vi_lane >> 5)], 1u << (vi_lane & 31u));".into(),
        "  GroupMemoryBarrierWithGroupSync();".into(),
        "  return uint2(vi_wb[w], vi_wb[w + 1u]);".into(),
        "}".into(),
        "uint vi_first64(uint2 m) { return m.x != 0u ? firstbitlow(m.x) : (m.y != 0u ? 32u + firstbitlow(m.y) : 0u); }".into(),
        "bool vi_bit2(uint2 m, uint l) { return (((l < 32u ? m.x : m.y) >> (l & 31u)) & 1u) != 0u; }".into(),
    ]
}

/// Typed buffer views: `Buffer<float4>` from the view slot table, or
/// `RWBuffer<float4>` from the written-view slot table in a program that
/// writes one (every typed view it reads is then an unordered access view
/// too, as its `Interface` says).
fn typed_views(written: bool) -> Vec<String> {
    let (ty, table) = if written {
        ("RWBuffer", "vi_written_slots")
    } else {
        ("Buffer", "vi_view_slots")
    };
    vec![
        "float4 vi_typed_load(uint i, uint e) {".into(),
        format!("  uint s = {table}[i];"),
        "  if (s == 0xFFFFFFFFu) return 0.0f;".into(),
        format!("  {ty}<float4> b = ResourceDescriptorHeap[NonUniformResourceIndex(s)];"),
        "  return b.Load(e);".into(),
        "}".into(),
        "void vi_typed_store(uint i, uint e, float4 v) {".into(),
        "  uint s = vi_written_slots[i];".into(),
        "  if (s == 0xFFFFFFFFu) return;".into(),
        "  RWBuffer<float4> b = ResourceDescriptorHeap[NonUniformResourceIndex(s)];".into(),
        "  b[e] = v;".into(),
        "}".into(),
    ]
}

/// The source lines the program starts with.
pub(super) fn lines(cx: &Cx<'_>) -> Vec<String> {
    let mut out: Vec<String> = COMMON.lines().map(str::to_owned).collect();
    if cx.st.code {
        let words: Vec<String> = cx.p.code.iter().map(|w| format!("0x{w:08X}u")).collect();
        out.push(format!(
            "static const uint vi_code[{}] = {{ {} }};",
            words.len().max(1),
            words.join(", ")
        ));
        out.push(format!(
            "uint vi_code_word(uint i) {{ return i < {}u ? vi_code[i] : 0u; }}",
            cx.p.code.len()
        ));
    }
    if cx.wave_share {
        out.extend(wave_share(super::lanes::console_waves(cx)));
    }
    out.extend(super::barrier::prelude(cx));
    out.extend(typed_views(super::emit::writes_typed_views(&cx.iface)));
    if cx.lds_used {
        let n = cx.st.lds_dwords.max(1);
        out.push(format!("groupshared uint vi_lds[{n}];"));
        out.push(format!(
            "uint vi_lds_load(uint a) {{ return a < {}u ? vi_lds[a >> 2] : 0u; }}",
            4 * n
        ));
        out.push(format!(
            "void vi_lds_store(uint a, uint v, uint mask) {{ if (a >= {}u) return; if (mask == 0xFFFFFFFFu) {{ vi_lds[a >> 2] = v; return; }} InterlockedAnd(vi_lds[a >> 2], ~mask); InterlockedOr(vi_lds[a >> 2], v & mask); }}",
            4 * n
        ));
        out.push(format!(
            "uint vi_lds_atomic(uint op, uint a, uint v, uint w) {{ if (a >= {}u) return 0u; uint i = a >> 2; uint o = 0u; int oi = 0; switch (op) {{ case 0u: InterlockedAdd(vi_lds[i], v, o); break; case 1u: InterlockedAdd(vi_lds[i], 0u - v, o); break; case 2u: InterlockedMin(vi_lds[i], asint(v), oi); o = asuint(oi); break; case 3u: InterlockedMin(vi_lds[i], v, o); break; case 4u: InterlockedMax(vi_lds[i], asint(v), oi); o = asuint(oi); break; case 5u: InterlockedMax(vi_lds[i], v, o); break; case 6u: InterlockedAnd(vi_lds[i], v, o); break; case 7u: InterlockedOr(vi_lds[i], v, o); break; case 8u: InterlockedXor(vi_lds[i], v, o); break; case 9u: InterlockedExchange(vi_lds[i], v, o); break; default: InterlockedCompareExchange(vi_lds[i], v, w, o); break; }} return o; }}",
            4 * n
        ));
    }
    out
}
