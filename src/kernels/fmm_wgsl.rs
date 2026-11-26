// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
// Moved here from Partii's burn-cubecl fork (vendor/burn-cubecl/src/kernel): launched on upstream burn-cubecl's
// public API (template::SourceKernel, CubeTensor, cubecl's client) through crate::kernels::ext.
//! a hand-written WGSL matmul for `f32|f16 x f32|f16 -> f32`, used by `matmul` on wasm (WebGPU) only
//! (natively with MOTIONII_FMM=1, for tests). The f32 sibling of `qmm_wgsl` (same reason: cubecl's generic matmul
//! runs far slower in browsers, which bounds-check every storage access; after the int8 kernel the remaining
//! cubecl f32 matmuls were ~62 of ~94 ms of GPU time per generation in Chrome).
//!
//! Batched, any strides (transposed views and broadcast batch dims need no copy): lhs [.., M, K], rhs [.., K, N],
//! up to two batch dims (each broadcast when its size is 1 on that side). Output written contiguous into the
//! `out` tensor the caller allocated. 64x64 outputs per workgroup (16x16 threads x 4x4), K step 16 through shared
//! memory; edges are bounds-checked per element on load and store. Returns `None` (caller falls back to cubecl)
//! for more than two batch dims of size > 1, non-f32 dtypes, a non-contiguous out, or an unaligned out. Size-1 batch
//! dims are dropped; inputs at unaligned offsets are bound from the aligned start below with an element offset.
use burn_cubecl::{
    template::{KernelSource, SourceKernel, SourceTemplate},
    tensor::CubeTensor,
};
use burn_backend::DType;
use burn_cubecl::cubecl::prelude::*;
use burn_cubecl::cubecl::server::{KernelArguments, MetadataBindingInfo};

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> A: array<u32>;
@group(0) @binding(1) var<storage, read_write> B: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: array<vec4<u32>, 4>;
var<workgroup> As: array<array<f32, 16>, 64>;
var<workgroup> Bs: array<array<f32, 64>, 16>;
// either side may hold f16 (packed in pairs, read without shader-f16) or f32 (bitcast)
fn ra(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(A[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(A[i]);
}
fn rb(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(B[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(B[i]);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let M = P[0].x; let K = P[0].y; let N = P[0].z; let B2 = P[0].w;
  let a1 = P[1].x; let a2 = P[1].y; let am = P[1].z; let ak = P[1].w;
  let b1 = P[2].x; let b2 = P[2].y; let bk = P[2].z; let bn = P[2].w;
  let ah = (P[3].x & 1u) != 0u; let bh = (P[3].x & 2u) != 0u;
  let bi = wg.z; let i1 = bi / B2; let i2 = bi % B2;
  // P[3].y / .z: element offsets of A / B from their (256-byte aligned) binding start
  let abase = P[3].y + i1 * a1 + i2 * a2; let bbase = P[3].z + i1 * b1 + i2 * b2; let ybase = bi * M * N;
  let lid = l.y * 16u + l.x;
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  var acc: array<array<f32, 4>, 4>;
  for (var k0 = 0u; k0 < K; k0 += 16u) {
    // A tile 64 x 16: 1024 values, 4 per thread
    for (var i = 0u; i < 4u; i++) {
      let e = lid * 4u + i; let mm = e / 16u; let kk = e % 16u; let m = m0 + mm; let k = k0 + kk;
      var v = 0.0;
      if (m < M && k < K) { v = ra(abase + m * am + k * ak, ah); }
      As[mm][kk] = v;
    }
    // B tile 16 x 64
    for (var i = 0u; i < 4u; i++) {
      let e = lid * 4u + i; let kk = e / 64u; let nn = e % 64u; let n = n0 + nn; let k = k0 + kk;
      var v = 0.0;
      if (n < N && k < K) { v = rb(bbase + k * bk + n * bn, bh); }
      Bs[kk][nn] = v;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      var av: array<f32, 4>; var bv: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { av[i] = As[l.y * 4u + i][kk]; bv[i] = Bs[kk][l.x * 4u + i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i][j] = fma(av[i], bv[j], acc[i][j]); } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let m = m0 + l.y * 4u + i;
    if (m < M) {
      for (var j = 0u; j < 4u; j++) {
        let n = n0 + l.x * 4u + j;
        if (n < N) { Y[ybase + m * N + n] = acc[i][j]; }
      }
    }
  }
}
"#;

// The epilogue variant (try_mm_f32_ep): the same kernel with bias [N], clip [lo, hi] and a same-shape residual in the
// final write, in that order (MobileNetV2: expand = acc + bias, ReLU6; project = acc + bias + residual). Built from
// SHADER by text replacement so the plain kernel stays byte-identical.
fn shader_ep() -> String {
    let s = SHADER.replace(
        "@group(0) @binding(3) var<uniform> P: array<vec4<u32>, 4>;",
        "@group(0) @binding(3) var<storage, read_write> BI: array<f32>;\n@group(0) @binding(4) var<storage, read_write> RS: array<f32>;\n@group(0) @binding(5) var<uniform> P: array<vec4<u32>, 5>;",
    );
    let s = s.replace(
        "        if (n < N) { Y[ybase + m * N + n] = acc[i][j]; }",
        "        if (n < N) {\n          var v = acc[i][j]; let fl = P[4].x;\n          if ((fl & 1u) != 0u) { v += BI[n]; }\n          if ((fl & 2u) != 0u) { v = clamp(v, bitcast<f32>(P[4].y), bitcast<f32>(P[4].z)); }\n          if ((fl & 4u) != 0u) { v += RS[P[4].w + ybase + m * N + n]; }\n          Y[ybase + m * N + n] = v;\n        }",
    );
    debug_assert!(s.contains("BI[n]") && s.contains("RS[P[4].w"));
    s
}

struct FmmEp;

impl KernelSource for FmmEp {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(shader_ep())
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(CubeDim::new_2d(16, 16).0)
    }
    fn lang(&self) -> &'static str {
        "wgsl"
    }
}

/// The epilogue for [`try_mm_f32_ep`]: applied to `acc` in this order: `+ bias[n]`, `clamp(lo, hi)`, `+ residual`.
#[derive(Clone, Copy, Default)]
pub struct Epilogue<'a> {
    /// f32 [N] (or [1, .., N]), contiguous, 256-byte aligned binding
    pub bias: Option<&'a CubeTensor>,
    /// clamp to [lo, hi]: ReLU6 = (0, 6), ReLU = (0, f32::INFINITY)
    pub clip: Option<(f32, f32)>,
    /// f32, the output's shape, contiguous (any element offset)
    pub residual: Option<&'a CubeTensor>,
}

// Small M (decode steps, M <= 4) with the rhs stored K-contiguous (bk == 1, a transposed [N, K] weight): GEMV-style.
// 256 threads = 8 output columns x 32 lanes; each lane sums every 32nd k (the 32 lanes read 32 contiguous weights),
// then a shared-memory tree reduce per column. One workgroup per 8 columns; same P words (and epilogue) as fmm.
const SHADER_SMALL: &str = r#"
@group(0) @binding(0) var<storage, read_write> A: array<u32>;
@group(0) @binding(1) var<storage, read_write> B: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
__DECL__
var<workgroup> red: array<f32, 1024>;
fn ra(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(A[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(A[i]);
}
fn rb(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(B[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(B[i]);
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let M = P[0].x; let K = P[0].y; let N = P[0].z; let B2 = P[0].w;
  let a1 = P[1].x; let a2 = P[1].y; let am = P[1].z; let ak = P[1].w;
  let b1 = P[2].x; let b2 = P[2].y; let bk = P[2].z; let bn = P[2].w;
  let ah = (P[3].x & 1u) != 0u; let bh = (P[3].x & 2u) != 0u;
  let bi = wg.z; let i1 = bi / B2; let i2 = bi % B2;
  let abase = P[3].y + i1 * a1 + i2 * a2; let bbase = P[3].z + i1 * b1 + i2 * b2; let ybase = bi * M * N;
  let lid = l.x; let c = lid / 32u; let lane = lid % 32u;
  let n = wg.x * 8u + c;
  var acc: array<f32, 4>;
  if (n < N) {
    for (var k = lane; k < K; k += 32u) {
      let b = rb(bbase + k * bk + n * bn, bh);
      for (var m = 0u; m < M; m++) { acc[m] = fma(ra(abase + m * am + k * ak, ah), b, acc[m]); }
    }
  }
  for (var m = 0u; m < 4u; m++) { red[m * 256u + lid] = acc[m]; }
  workgroupBarrier();
  for (var s = 16u; s > 0u; s = s >> 1u) {
    if (lane < s) { for (var m = 0u; m < 4u; m++) { red[m * 256u + lid] += red[m * 256u + lid + s]; } }
    workgroupBarrier();
  }
  if (lane == 0u && n < N) {
    for (var m = 0u; m < M; m++) {
      var v = red[m * 256u + lid];
__EPI__
      Y[ybase + m * N + n] = v;
    }
  }
}
"#;

// Small M with any other rhs layout (N-contiguous [K, N], e.g. attention p.V over a [S, H*D] cache view): 64 output
// columns x 4 k-slices per 256-thread workgroup. Neighbouring lanes take neighbouring columns, so an N-contiguous rhs
// reads coalesced; the 4 slices are summed in shared memory.
const SHADER_SMALLN: &str = r#"
@group(0) @binding(0) var<storage, read_write> A: array<u32>;
@group(0) @binding(1) var<storage, read_write> B: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
__DECL__
var<workgroup> red: array<f32, 1024>;
fn ra(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(A[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(A[i]);
}
fn rb(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(B[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(B[i]);
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let M = P[0].x; let K = P[0].y; let N = P[0].z; let B2 = P[0].w;
  let a1 = P[1].x; let a2 = P[1].y; let am = P[1].z; let ak = P[1].w;
  let b1 = P[2].x; let b2 = P[2].y; let bk = P[2].z; let bn = P[2].w;
  let ah = (P[3].x & 1u) != 0u; let bh = (P[3].x & 2u) != 0u;
  let bi = wg.z; let i1 = bi / B2; let i2 = bi % B2;
  let abase = P[3].y + i1 * a1 + i2 * a2; let bbase = P[3].z + i1 * b1 + i2 * b2; let ybase = bi * M * N;
  let lid = l.x; let c = lid % 64u; let ks = lid / 64u;
  let n = wg.x * 64u + c;
  var acc: array<f32, 4>;
  if (n < N) {
    for (var k = ks; k < K; k += 4u) {
      let b = rb(bbase + k * bk + n * bn, bh);
      for (var m = 0u; m < M; m++) { acc[m] = fma(ra(abase + m * am + k * ak, ah), b, acc[m]); }
    }
  }
  for (var m = 0u; m < 4u; m++) { red[m * 256u + lid] = acc[m]; }
  workgroupBarrier();
  if (ks == 0u && n < N) {
    for (var m = 0u; m < M; m++) {
      let j = m * 256u + c;
      var v = (red[j] + red[j + 64u]) + (red[j + 128u] + red[j + 192u]);
__EPI__
      Y[ybase + m * N + n] = v;
    }
  }
}
"#;

const DECL_PLAIN: &str = "@group(0) @binding(3) var<uniform> P: array<vec4<u32>, 4>;";
const DECL_EP: &str = "@group(0) @binding(3) var<storage, read_write> BI: array<f32>;\n@group(0) @binding(4) var<storage, read_write> RS: array<f32>;\n@group(0) @binding(5) var<uniform> P: array<vec4<u32>, 5>;";
const EPI_SMALL: &str = "      let fl = P[4].x;\n      if ((fl & 1u) != 0u) { v += BI[n]; }\n      if ((fl & 2u) != 0u) { v = clamp(v, bitcast<f32>(P[4].y), bitcast<f32>(P[4].z)); }\n      if ((fl & 4u) != 0u) { v += RS[P[4].w + ybase + m * N + n]; }";

/// The small-M kernels; `.0` = with the epilogue bindings, `.1` = lanes across N (any rhs layout but K-contiguous).
struct FmmSmall(bool, bool);

impl KernelSource for FmmSmall {
    fn source(&self) -> SourceTemplate {
        let (d, e) = if self.0 { (DECL_EP, EPI_SMALL) } else { (DECL_PLAIN, "") };
        SourceTemplate::new(if self.1 { SHADER_SMALLN } else { SHADER_SMALL }.replace("__DECL__", d).replace("__EPI__", e))
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(CubeDim::new_1d(256).0).info(self.0 as u32 | (self.1 as u32) << 1)
    }
    fn lang(&self) -> &'static str {
        "wgsl"
    }
}

static SMALL_M: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(4);
static SMALL_LAUNCHES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Largest M that takes the small-M kernel (0 = never; at most 4). Default 4.
pub fn set_small_m(max_m: u32) {
    SMALL_M.store(max_m.min(4), core::sync::atomic::Ordering::Relaxed);
}

/// Small-M launches so far (tests).
pub fn small_launches() -> u64 {
    SMALL_LAUNCHES.load(core::sync::atomic::Ordering::Relaxed)
}

struct FmmF32;

impl KernelSource for FmmF32 {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(SHADER)
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(CubeDim::new_2d(16, 16).0)
    }
    fn lang(&self) -> &'static str {
        "wgsl"
    }
}

const BIND_ALIGN: u64 = 256;

// 0 = not set (natively: MOTIONII_FMM=1; on wasm: off), 1 = on, 2 = off
static ON: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

/// Opt in (or out). OFF by default everywhere, wasm included, so an addon that never calls this keeps burn's matmul
/// (listen's decode was ~2x slower with fmm on Metal: voicii macq 148). Natively, unset, MOTIONII_FMM=1 turns it on
/// (tests and benches only). Read at every matmul.
///
/// PROCESS-WIDE: it switches every model in the process. Call it only in a wasm Worker that hosts exactly one addon,
/// never natively in the Partii app (pose, listen, chat and decide share one process there). Per-model scoping is
/// planned before native addons ship together. See platform/ai/core/README.
pub fn set_enabled(on: bool) {
    ON.store(if on { 1 } else { 2 }, core::sync::atomic::Ordering::Relaxed);
}

/// Whether f32 matmuls (and the burn-fusion epilogue fold) use this kernel.
pub fn wanted() -> bool {
    if !true {
        return false;
    }
    match ON.load(core::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => !cfg!(target_family = "wasm") && std::env::var("MOTIONII_FMM").as_deref() == Ok("1"),
    }
}

static LOG: std::sync::Mutex<Option<Vec<String>>> = std::sync::Mutex::new(None);

/// Start (true) or stop (false) recording one line per f32 matmul: shapes, strides and which path ran.
pub fn mm_log_enable(on: bool) {
    *LOG.lock().unwrap() = if on { Some(vec![]) } else { None };
}

/// The lines recorded since `mm_log_enable(true)` (and keeps recording).
pub fn mm_log_take() -> Vec<String> {
    LOG.lock().unwrap().as_mut().map(std::mem::take).unwrap_or_default()
}

pub(crate) fn log_line(line: impl FnOnce() -> String) {
    log(line)
}

/// ?mmlog: one line per matmul (and per softmax / LayerNorm, from their kernels)
pub fn log(line: impl FnOnce() -> String) {
    if !true {
        return;
    }
    if let Some(v) = LOG.lock().unwrap().as_mut() {
        v.push(line());
    }
}

fn dims(t: &CubeTensor) -> (Vec<usize>, Vec<usize>) {
    let r = t.meta.num_dims();
    ((0..r).map(|i| t.meta.shape()[i]).collect(), (0..r).map(|i| t.meta.strides()[i]).collect())
}

/// `lhs [.., M, K] f32` x `rhs [.., K, N] f32` into `out [.., M, N]` (contiguous). `Some(())` when it ran.
pub fn try_mm_f32(lhs: &CubeTensor, rhs: &CubeTensor, out: &CubeTensor) -> Option<()> {
    if !true {
        return None; // partii-kernels off: decline, burn's own path runs
    }
    let rhs = &super::alias::own(rhs, &[lhs]); // a @ a^T: a copy (alias.rs)
    let (ls, lst) = dims(lhs);
    let (rs, rst) = dims(rhs);
    let (os, ost) = dims(out);
    let ran = launch(lhs, rhs, out, &ls, &lst, &rs, &rst, &os, &ost, None);
    log(|| format!("{} lhs {ls:?}/{lst:?} rhs {rs:?}/{rst:?} out {os:?}", if ran.is_some() { "wgsl" } else { "cubecl" }));
    ran
}

static EP_ON: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
static EP_LAUNCHES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Runtime switch for the epilogue variant (A/B); on by default.
pub fn set_epilogue(on: bool) {
    EP_ON.store(on, core::sync::atomic::Ordering::Relaxed);
}

/// Epilogue-variant launches so far (tests: prove the fused path ran).
pub fn epilogue_launches() -> u64 {
    EP_LAUNCHES.load(core::sync::atomic::Ordering::Relaxed)
}

/// `lhs [.., M, K] x rhs [.., K, N]` (f32/f16, any strides) with `ep` in the final write, into a new contiguous f32
/// tensor shaped like `lhs` with the last dim N and the batch dims broadcast. `None` when this kernel can't take it
/// (the caller runs the plain ops instead).
pub fn try_mm_f32_ep(lhs: &CubeTensor, rhs: &CubeTensor, ep: Epilogue<'_>) -> Option<CubeTensor> {
    if !true {
        return None; // partii-kernels off: decline, burn's own path runs
    }
    if !EP_ON.load(core::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let rhs = &super::alias::own(rhs, &[lhs]);
    let (ls, lst) = dims(lhs);
    let (rs, rst) = dims(rhs);
    if ls.len() < 2 || ls.len() != rs.len() {
        return None;
    }
    let r = ls.len();
    let mut shape: Vec<usize> = (0..r - 2).map(|i| ls[i].max(rs[i])).collect();
    shape.push(ls[r - 2]);
    shape.push(rs[r - 1]);
    let out = burn_cubecl::ops::numeric::empty_device_contiguous_dtype(lhs.client.clone(), lhs.device.clone(),
        burn_backend::Shape::from(shape), DType::F32);
    let (os, ost) = dims(&out);
    let ran = launch(lhs, rhs, &out, &ls, &lst, &rs, &rst, &os, &ost, Some(ep));
    log(|| format!("{} ep bias {} clip {:?} res {} lhs {ls:?}/{lst:?} rhs {rs:?}/{rst:?} out {os:?}",
        if ran.is_some() { "wgsl" } else { "declined" }, ep.bias.is_some(), ep.clip, ep.residual.is_some()));
    ran.map(|_| out)
}

#[allow(clippy::too_many_arguments)]
fn launch(lhs: &CubeTensor, rhs: &CubeTensor, out: &CubeTensor, ls: &[usize], lst: &[usize], rs: &[usize], rst: &[usize],
          os: &[usize], ost: &[usize], ep: Option<Epilogue<'_>>) -> Option<()> {
    // inputs f32 or f16 (Motionii's F16 conv weights reach here as a matmul), output f32
    let half = |d: DType| match d { DType::F32 => Some(false), DType::F16 => Some(true), _ => None };
    let (Some(ah), Some(bh)) = (half(lhs.dtype), half(rhs.dtype)) else { return None };
    if out.dtype != DType::F32 {
        return None;
    }
    if lhs.qparams.is_some() || rhs.qparams.is_some() {
        return None;
    }
    if os.len() < 2 || ls.len() != os.len() || rs.len() != os.len() {
        return None;
    }
    // batch dims of size 1 in the output are 1 on both sides too: drop them (rank 5 [1, 8, 30, 3, 3] rotation products)
    let keep: Vec<usize> = (0..os.len()).filter(|&i| i + 2 >= os.len() || os[i] != 1).collect();
    let pick = |v: &[usize]| keep.iter().map(|&i| v[i]).collect::<Vec<usize>>();
    let (ls, lst, rs, rst, os, ost) = (&pick(ls)[..], &pick(lst)[..], &pick(rs)[..], &pick(rst)[..], &pick(os)[..], &pick(ost)[..]);
    let r = os.len();
    if r > 4 {
        return None;
    }
    // out must be contiguous row-major
    let mut s = 1usize;
    for i in (0..r).rev() {
        if os[i] != 1 && ost[i] != s {
            return None;
        }
        s *= os[i];
    }
    let (m, k, n) = (ls[r - 2], ls[r - 1], rs[r - 1]);
    if rs[r - 2] != k || os[r - 2] != m || os[r - 1] != n {
        return None;
    }
    // batch dims, left-padded to 2: size and per-side stride (0 where that side broadcasts)
    let mut bsz = [1usize; 2];
    let mut a_b = [0usize; 2];
    let mut b_b = [0usize; 2];
    for (slot, i) in (0..r - 2).rev().enumerate() {
        let j = 1 - slot;
        bsz[j] = os[i];
        if ls[i] != os[i] && ls[i] != 1 || rs[i] != os[i] && rs[i] != 1 {
            return None;
        }
        a_b[j] = if ls[i] == 1 { 0 } else { lst[i] };
        b_b[j] = if rs[i] == 1 { 0 } else { rst[i] };
    }
    let batch = bsz[0] * bsz[1];
    if out.handle.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
        return None;
    }
    // inputs at an unaligned offset (a slice of a weight): bind from the aligned start below, add the rest in elements
    let realign = |h: &burn_cubecl::cubecl::server::Handle, half: bool| -> Option<(burn_cubecl::cubecl::server::Handle, usize)> {
        let off = h.offset_start.unwrap_or(0);
        let extra = off % BIND_ALIGN;
        let es = if half { 2 } else { 4 };
        if extra % es != 0 {
            return None;
        }
        let mut h2 = h.clone();
        if extra != 0 {
            h2.offset_start = Some(off - extra);
        }
        Some((h2, (extra / es) as usize))
    };
    let (ahd, aoff) = realign(&lhs.handle, ah)?;
    let (bhd, boff) = realign(&rhs.handle, bh)?;
    let vals = [m, k, n, bsz[1], a_b[0], a_b[1], lst[r - 2], lst[r - 1], b_b[0], b_b[1], rst[r - 2], rst[r - 1]];
    if vals.iter().any(|v| *v > u32::MAX as usize) || batch > 65535 || m.div_ceil(64) > 65535 || n.div_ceil(64) > 65535 {
        return None;
    }
    // epilogue inputs: bias [N] f32 contiguous and aligned; residual f32 shaped like out, contiguous, any offset
    let mut epw: Option<(u64, u64, burn_cubecl::cubecl::server::Handle, burn_cubecl::cubecl::server::Handle)> = None;
    if let Some(e) = ep {
        let contiguous = |t: &CubeTensor| {
            let (sh, st) = dims(t);
            let mut s = 1usize;
            (0..sh.len()).rev().all(|i| { let ok = sh[i] == 1 || st[i] == s; s *= sh[i]; ok })
        };
        let mut fl = 0usize;
        let bias = match e.bias {
            Some(b) => {
                let (bs, _) = dims(b);
                if b.dtype != DType::F32 || b.qparams.is_some() || bs.iter().product::<usize>() != n || bs.last() != Some(&n)
                    || !contiguous(b) || b.handle.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
                    return None;
                }
                fl |= 1;
                b.handle.clone()
            }
            None => super::alias::scratch(lhs),
        };
        let (lo, hi) = match e.clip {
            Some((lo, hi)) if lo <= hi && !lo.is_nan() && !hi.is_nan() => { fl |= 2; (lo, hi) }
            Some(_) => return None,
            None => (0.0, 0.0),
        };
        let (res, roff) = match e.residual {
            Some(t) => {
                let (tsh, _) = dims(t);
                let tsh: Vec<usize> = tsh.into_iter().filter(|d| *d != 1).collect();
                let osh: Vec<usize> = os.iter().copied().filter(|d| *d != 1).collect();
                if t.dtype != DType::F32 || t.qparams.is_some() || tsh != osh || !contiguous(t) {
                    return None;
                }
                fl |= 4;
                realign(&t.handle, false)?
            }
            None => (super::alias::scratch(lhs), 0),
        };
        if roff > u32::MAX as usize {
            return None;
        }
        let w = |lo: u32, hi: u32| (lo as u64) | ((hi as u64) << 32);
        epw = Some((w(fl as u32, lo.to_bits()), w(hi.to_bits(), roff as u32), bias, res));
    }
    let mut hs = vec![&ahd, &bhd, &out.handle];
    if let Some((_, _, b, r)) = &epw {
        hs.push(b);
        hs.push(r);
    }
    if !super::alias::clear(&hs) {
        return None;
    }
    let w = |lo: usize, hi: usize| (lo as u64) | ((hi as u64) << 32);
    let mut words: Vec<u64> = vec![
        w(m, k), w(n, bsz[1]),
        w(a_b[0], a_b[1]), w(lst[r - 2], lst[r - 1]),
        w(b_b[0], b_b[1]), w(rst[r - 2], rst[r - 1]),
        w(ah as usize | (bh as usize) << 1, aoff), w(boff, 0),
    ];
    if let Some((w0, w1, _, _)) = &epw {
        words.push(*w0);
        words.push(*w1);
    }
    let mk = || {
        let a = KernelArguments::new()
            .with_buffer(ahd.clone().binding())
            .with_buffer(bhd.clone().binding())
            .with_buffer(out.handle.clone().binding());
        let a = match &epw {
            Some((_, _, b, r)) => a.with_buffer(b.clone().binding()).with_buffer(r.clone().binding()),
            None => a,
        };
        a.with_info(MetadataBindingInfo::custom(words.clone()))
    };
    let args = mk();
    // decode steps, M <= 4: a K-contiguous rhs (a transposed weight) takes the lanes-across-K kernel (8 columns per
    // workgroup); any other rhs (N-contiguous, a strided cache view) the lanes-across-N one (64 columns)
    let small = m <= SMALL_M.load(core::sync::atomic::Ordering::Relaxed) as usize;
    let across_n = small && !(rst[r - 2] == 1 && k >= 32);
    let count = if small {
        CubeCount::Static(n.div_ceil(if across_n { 64 } else { 8 }) as u32, 1, batch as u32)
    } else {
        CubeCount::Static(n.div_ceil(64) as u32, m.div_ceil(64) as u32, batch as u32)
    };
    if small && n.div_ceil(8) > 65535 {
        return None;
    }
    if count.is_empty() {
        return Some(());
    }
    // profiling: launch it REPEAT times (same output, same result); extra drain time / (REPEAT - 1) = this group's time
    let rep = REPEAT.load(core::sync::atomic::Ordering::Relaxed).max(1);
    let go = |c: CubeCount, a: KernelArguments| {
        if small {
            out.client.launch(Box::new(SourceKernel::new(FmmSmall(epw.is_some(), across_n), CubeDim::new_1d(256))), c, a);
        } else if epw.is_some() {
            out.client.launch(Box::new(SourceKernel::new(FmmEp, CubeDim::new_2d(16, 16))), c, a);
        } else {
            out.client.launch(Box::new(SourceKernel::new(FmmF32, CubeDim::new_2d(16, 16))), c, a);
        }
    };
    for _ in 1..rep {
        go(count.clone(), mk());
    }
    LAUNCHES.fetch_add(rep as u64, core::sync::atomic::Ordering::Relaxed);
    if epw.is_some() {
        EP_LAUNCHES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
    if small {
        SMALL_LAUNCHES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
    go(count, args);
    Some(())
}

static REPEAT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(1);
static LAUNCHES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// Profiling: launch each of these kernels `n` times (1 = normal).
pub fn set_repeat(n: u32) {
    REPEAT.store(n.max(1), core::sync::atomic::Ordering::Relaxed);
}
/// Launches so far (profiling: launches per generation).
pub fn launches() -> u64 {
    LAUNCHES.load(core::sync::atomic::Ordering::Relaxed)
}
