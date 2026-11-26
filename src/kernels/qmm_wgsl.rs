// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
// Moved here from Partii's burn-cubecl fork (vendor/burn-cubecl/src/kernel): launched on upstream burn-cubecl's
// public API (template::SourceKernel, CubeTensor, cubecl's client) through crate::kernels::ext.
//! a hand-written WGSL matmul for `f32 activations x int8 block-quantized weights`, used by
//! `q_matmul` on wasm (WebGPU) only.
//!
//! Why: in the browser, Dawn/Tint (Chrome) and WebKit add bounds checks ("robustness") to every storage access.
//! cubecl's generic matmul ran ~27x slower in Chrome with them on (4.2 ms per dispatch, 95% of a generation).
//! This kernel's tiles are plain (64x64 outputs per workgroup, K step 32 = one quant block, shared-memory
//! tiles), and with robustness on it ran 0.1-0.3 ms at the model's shapes in Chrome and WebKit
//! (web/bench/matmul.html, docs/BROWSER-PROFILE.md in the motionii repo).
//!
//! Handles exactly the int8 pack's Linear weights: Q8F/Q8S symmetric, PackedU32 (4 codes per u32, first code in
//! the low byte), per-block scales of 32 along K in f16, no per-tensor scale, rhs a [.., K, N] view (leading dims
//! 1) of weights stored [N, K] (LinearLayout::Col). Requires N % 64 == 0 and K % 32 == 0. Anything else returns
//! `None` and the caller falls back to cubecl's matmul.
use burn_cubecl::{
    kernel::into_contiguous,
    ops::numeric::empty_device_contiguous_dtype,
    template::{KernelSource, SourceKernel, SourceTemplate},
    tensor::CubeTensor,
};
use burn_backend::{DType, Shape, quantization::{QuantMode, QuantValue, ScaleDtype}};
use burn_cubecl::cubecl::prelude::*;
use burn_cubecl::cubecl::quant::scheme::QuantStore;
use burn_cubecl::cubecl::server::{KernelArguments, MetadataBindingInfo};

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> W: array<u32>;
@group(0) @binding(2) var<storage, read_write> S: array<u32>;
@group(0) @binding(3) var<storage, read_write> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<uniform> P: array<vec4<u32>, 3>;
var<workgroup> Xs: array<array<f32, 32>, 64>;
var<workgroup> Ws: array<array<f32, 64>, 32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let M = P[0].x; let K = P[0].y; let N = P[0].z; let wn = P[0].w;
  let wk = P[1].x; let sn = P[1].y; let skb = P[1].z; let kc = P[1].w;
  let lid = l.y * 16u + l.x;
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  // split-K: this workgroup sums K in [kb, ke) into partial slice wg.z (kc = K: no split)
  let kb = wg.z * kc; let ke = min(K, kb + kc); let ybase = wg.z * M * N;
  var acc: array<array<f32, 4>, 4>;
  for (var k0 = kb; k0 < ke; k0 += 32u) {
    for (var i = 0u; i < 8u; i++) {
      let e = lid * 8u + i; let mm = e / 32u; let kk = e % 32u; let m = m0 + mm;
      var v = 0.0;
      if (m < M) { v = X[m * K + k0 + kk]; }
      Xs[mm][kk] = v;
    }
    for (var i = 0u; i < 2u; i++) {
      let e = lid * 2u + i; let nn = e / 8u; let q = e % 8u; let n = n0 + nn;
      let w = bitcast<i32>(W[n * wn + (k0 / 4u + q) * wk]);
      let si = n * sn + (k0 / 32u) * skb;
      let sc = unpack2x16float(S[si / 2u])[si & 1u];
      Ws[q * 4u][nn] = f32(extractBits(w, 0u, 8u)) * sc;
      Ws[q * 4u + 1u][nn] = f32(extractBits(w, 8u, 8u)) * sc;
      Ws[q * 4u + 2u][nn] = f32(extractBits(w, 16u, 8u)) * sc;
      Ws[q * 4u + 3u][nn] = f32(extractBits(w, 24u, 8u)) * sc;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 32u; kk++) {
      var xv: array<f32, 4>; var wv: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { xv[i] = Xs[l.y * 4u + i][kk]; wv[i] = Ws[kk][l.x * 4u + i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i][j] = fma(xv[i], wv[j], acc[i][j]); } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let m = m0 + l.y * 4u + i;
    if (m < M) {
      for (var j = 0u; j < 4u; j++) {
        let n = n0 + l.x * 4u + j;
        var v = acc[i][j];
        if (P[2].x != 0u && wg.z == 0u) { v += B[n]; }   // bias once (split-K: slice 0)
        if (P[2].y != 0u) { v = select(v, 0.0, v <= 0.0); }   // relu epilogue (only without split-K)
        Y[ybase + m * N + n] = v;
      }
    }
  }
}
"#;

// Small M (the model's int8 matmuls have 4, 9, 16 or 25 rows; the 64-row tiles above did 3-16x the useful math,
// which a phone GPU pays for): MT rows x 32 columns per workgroup, 8 threads per column along K (8 x 4 codes = one
// quant block per step, so the 8 lanes share a scale and read 32 contiguous bytes), MT accumulators per thread,
// the X rows staged through shared memory 256 K at a time, the 8 lanes summed at the end. Same split-K as above.
const SHADER_SMALL: &str = r#"
const MT: u32 = __MT__u;
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> W: array<u32>;
@group(0) @binding(2) var<storage, read_write> S: array<u32>;
@group(0) @binding(3) var<storage, read_write> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<uniform> P: array<vec4<u32>, 3>;
var<workgroup> Xs: array<f32, __MT256__>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let M = P[0].x; let K = P[0].y; let N = P[0].z; let wn = P[0].w;
  let wk = P[1].x; let sn = P[1].y; let skb = P[1].z; let kc = P[1].w;
  let t = l.x; let kl = t % 8u; let n = wg.x * 32u + t / 8u; let m0 = wg.y * MT;
  let kb = wg.z * kc; let ke = min(K, kb + kc); let ybase = wg.z * M * N;
  var acc: array<f32, MT>;
  for (var c0 = kb; c0 < ke; c0 += 256u) {
    for (var r = 0u; r < MT; r++) {
      let m = m0 + r; let k = c0 + t;
      var v = 0.0;
      if (m < M && k < ke) { v = X[m * K + k]; }
      Xs[r * 256u + t] = v;
    }
    workgroupBarrier();
    for (var j = 0u; j < 8u; j++) {
      let xo = j * 32u + kl * 4u; let k = c0 + xo;
      if (k < ke) {
        let w = bitcast<i32>(W[n * wn + (k / 4u) * wk]);
        let si = n * sn + (k / 32u) * skb;
        let sp = unpack2x16float(S[si / 2u]);
        let sc = select(sp.x, sp.y, (si & 1u) == 1u);
        let w0 = f32(extractBits(w, 0u, 8u)) * sc; let w1 = f32(extractBits(w, 8u, 8u)) * sc;
        let w2 = f32(extractBits(w, 16u, 8u)) * sc; let w3 = f32(extractBits(w, 24u, 8u)) * sc;
        for (var r = 0u; r < MT; r++) {
          let b = r * 256u + xo;
          acc[r] = fma(Xs[b], w0, fma(Xs[b + 1u], w1, fma(Xs[b + 2u], w2, fma(Xs[b + 3u], w3, acc[r]))));
        }
      }
    }
    workgroupBarrier();
  }
  for (var r = 0u; r < MT; r++) { Xs[r * 256u + t] = acc[r]; }
  workgroupBarrier();
  if (kl == 0u) {
    for (var r = 0u; r < MT; r++) {
      let m = m0 + r;
      if (m < M) {
        var s = 0.0;
        for (var q = 0u; q < 8u; q++) { s += Xs[r * 256u + t + q]; }
        if (P[2].x != 0u && wg.z == 0u) { s += B[n]; }   // bias once (split-K: slice 0)
        if (P[2].y != 0u) { s = select(s, 0.0, s <= 0.0); }   // relu epilogue (only without split-K)
        Y[ybase + m * N + n] = s;
      }
    }
  }
}
"#;

struct QmmSmall(u32);

impl KernelSource for QmmSmall {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(SHADER_SMALL.replace("__MT256__", &(self.0 * 256).to_string()).replace("__MT__", &self.0.to_string()))
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(CubeDim::new_1d(256).0).info(self.0)
    }
    fn lang(&self) -> &'static str {
        "wgsl"
    }
}

/// Small-M path: used when M <= this (0 = never).
static SMALL_M: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
pub fn set_small_m(max_m: u32) {
    SMALL_M.store(max_m, core::sync::atomic::Ordering::Relaxed);
}

// the split-K partials [KS][M][N] summed into Y [M][N]
const REDUCE: &str = r#"
@group(0) @binding(0) var<storage, read_write> Part: array<f32>;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@group(0) @binding(2) var<uniform> P: array<vec4<u32>, 1>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let total = P[0].x; let ks = P[0].y;
  let i = (wg.y * 65535u + wg.x) * 256u + l.x;
  if (i >= total) { return; }
  var s = 0.0;
  for (var z = 0u; z < ks; z++) { s += Part[z * total + i]; }
  if (P[0].z != 0u) { s = select(s, 0.0, s <= 0.0); }   // relu epilogue
  Y[i] = s;
}
"#;

struct QmmReduce;

impl KernelSource for QmmReduce {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(REDUCE)
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(CubeDim::new_1d(256).0)
    }
    fn lang(&self) -> &'static str {
        "wgsl"
    }
}

/// Split-K target: aim for at least this many workgroups per int8 matmul (0 = never split). On an iPhone the
/// model's matmuls (few rows, 64x64 tiles) ran only N/64 workgroups each walking all of K: 655 of 959 ms per
/// generation at ~0.3 GB/s (2026-11-18 ?profile=1). Splitting K multiplies the workgroups and divides each one's
/// serial chain.
static SPLIT_TARGET: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
pub fn set_split_target(n: u32) {
    SPLIT_TARGET.store(n, core::sync::atomic::Ordering::Relaxed);
}

struct QmmInt8;

impl KernelSource for QmmInt8 {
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

/// WebGPU's minimum storage-buffer offset alignment (a bind offset must be a multiple of it).
const BIND_ALIGN: u64 = 256;

/// Whether int8 matmuls use this kernel: in wasm (WebGPU), natively with MOTIONII_QMM=1 (needs a WGSL-compiling
/// wgpu runtime).
pub fn wanted() -> bool {
    cfg!(target_family = "wasm") || std::env::var("MOTIONII_QMM").as_deref() == Ok("1")
}

/// `lhs [.., M, K] f32` x `rhs [.., K, N]` (QFloat view described above) -> `[.., M, N] f32`, or `None` when
/// the inputs aren't the case this kernel handles.
pub fn try_qmm_int8(lhs: &CubeTensor, rhs: &CubeTensor) -> Option<CubeTensor> {
    try_qmm_int8_bias(lhs, rhs, None)
}

static BIAS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
/// The bias epilogue (a Linear's bias add folded in by burn-fusion): on by default; off for A/B (the bias is then
/// added by its own kernel, as before).
pub fn set_bias(on: bool) {
    BIAS.store(on, core::sync::atomic::Ordering::Relaxed);
}

/// As `try_qmm_int8`, plus an f32 `bias` of N values added to every row (`None` with a bias this kernel can't
/// take: the caller adds it separately).
pub fn try_qmm_int8_bias(lhs: &CubeTensor, rhs: &CubeTensor, bias: Option<&CubeTensor>) -> Option<CubeTensor> {
    try_qmm_int8_bias_act(lhs, rhs, bias, false)
}

static RELU: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
/// The relu epilogue (a Linear's bias + relu folded in by burn-fusion's ops/activation.rs): on by default; off for A/B.
pub fn set_relu(on: bool) {
    RELU.store(on, core::sync::atomic::Ordering::Relaxed);
}

/// As `try_qmm_int8_bias`, with `relu(out)` in the final write (`None` with relu when the epilogue is switched off).
pub fn try_qmm_int8_bias_act(lhs: &CubeTensor, rhs: &CubeTensor, bias: Option<&CubeTensor>, relu: bool) -> Option<CubeTensor> {
    if !true {
        return None; // partii-kernels off: decline, burn's own path runs
    }
    if relu && !RELU.load(core::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let DType::QFloat(scheme) = rhs.dtype else { return None };
    if lhs.dtype != DType::F32 || !matches!(scheme.value, QuantValue::Q8F | QuantValue::Q8S)
        || scheme.mode != QuantMode::Symmetric || scheme.tensor_scale().is_some()
        || scheme.scale_dtype() != ScaleDtype::F16 || rhs.qparams.as_ref()?.global.is_some()
    {
        return None;
    }
    let rr = rhs.meta.num_dims();
    let lr = lhs.meta.num_dims();
    if rr < 2 || lr < 2 {
        return None;
    }
    // packed along K (the view's second-to-last axis)
    if !matches!(scheme.store, QuantStore::PackedU32(p) if p == 1) {
        return None;
    }
    let block = scheme.block_size()?.to_dim_vec(rr);
    if block[rr - 2] != 32 || block[rr - 1] != 1 || block[..rr - 2].iter().any(|b| *b != 1) {
        return None;
    }
    let rshape: Vec<usize> = (0..rr).map(|i| rhs.meta.shape()[i]).collect();
    if rshape[..rr - 2].iter().any(|d| *d != 1) {
        return None;
    }
    let (k, n) = (rshape[rr - 2], rshape[rr - 1]);
    let lshape: Vec<usize> = (0..lr).map(|i| lhs.meta.shape()[i]).collect();
    if lshape[lr - 1] != k || k % 32 != 0 || n % 64 != 0 {
        return None;
    }
    let m: usize = lshape[..lr - 1].iter().product();
    let rs: Vec<usize> = (0..rr).map(|i| rhs.meta.strides()[i]).collect();
    let (wk, wn) = (rs[rr - 2], rs[rr - 1]);
    let scales = rhs.scales()?;
    let ss: Vec<usize> = (0..rr).map(|i| scales.meta.strides()[i]).collect();
    let (skb, sn) = (ss[rr - 2], ss[rr - 1]);
    let vh = rhs.handle.clone();
    let sh = scales.handle.clone();
    if vh.offset_start.unwrap_or(0) % BIND_ALIGN != 0 || sh.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
        return None;
    }
    if [m, k, n, wn, wk, sn, skb].iter().any(|v| *v > u32::MAX as usize) {
        return None;
    }
    if let Some(b) = bias {
        let br = b.meta.num_dims();
        let numel: usize = (0..br).map(|i| b.meta.shape()[i]).product();
        if !BIAS.load(core::sync::atomic::Ordering::Relaxed) || b.dtype != DType::F32 || b.qparams.is_some() || numel != n
            || (br > 0 && b.meta.strides()[br - 1] != 1 && b.meta.shape()[br - 1] != 1)
            || b.handle.offset_start.unwrap_or(0) % BIND_ALIGN != 0
        {
            return None;
        }
    }

    let lhs = into_contiguous(lhs.clone());
    let mut out_shape = lshape.clone();
    out_shape[lr - 1] = n;
    let out = empty_device_contiguous_dtype(lhs.client.clone(), lhs.device.clone(), Shape::from(out_shape), DType::F32);

    let w = |lo: usize, hi: usize| (lo as u64) | ((hi as u64) << 32);
    // split-K: KS slices of kc (a multiple of 32) along K
    let small = m <= SMALL_M.load(core::sync::atomic::Ordering::Relaxed) as usize;
    let mt: usize = if m <= 4 { 4 } else if m <= 8 { 8 } else { 16 };
    let (gx, gy) = if small { (n / 32, m.div_ceil(mt)) } else { (n / 64, m.div_ceil(64)) };
    let base_wgs = gx * gy;
    let target = SPLIT_TARGET.load(core::sync::atomic::Ordering::Relaxed) as usize;
    let mut ks = if target == 0 || base_wgs >= target { 1 } else { target.div_ceil(base_wgs).min(k / 32).min(16).max(1) };
    let kc = (k / 32).div_ceil(ks) * 32;
    ks = k.div_ceil(kc);
    let part = if ks > 1 {
        Some(empty_device_contiguous_dtype(lhs.client.clone(), lhs.device.clone(), Shape::from(vec![ks * m * n]), DType::F32))
    } else { None };
    let dst = part.as_ref().unwrap_or(&out).handle.clone();
    let words: Vec<u64> = vec![w(m, k), w(n, wn), w(wk, sn), w(skb, kc), w(bias.is_some() as usize, (relu && ks == 1) as usize), w(0, 0)];
    // no bias: any bound buffer (unread)
    let bh = bias.map(|b| b.handle.clone()).unwrap_or_else(|| super::alias::scratch(&lhs));
    if !super::alias::clear(&[&lhs.handle, &vh, &sh, &bh, &dst]) {
        return None;
    }
    let mk = || KernelArguments::new()
        .with_buffer(lhs.handle.clone().binding())
        .with_buffer(vh.clone().binding())
        .with_buffer(sh.clone().binding())
        .with_buffer(bh.clone().binding())
        .with_buffer(dst.clone().binding())
        .with_info(MetadataBindingInfo::custom(words.clone()));
    let args = mk();
    let count = CubeCount::Static(gx as u32, gy as u32, ks as u32);
    let launch = |c: CubeCount, a: KernelArguments| {
        if small {
            out.client.launch(Box::new(SourceKernel::new(QmmSmall(mt as u32), CubeDim::new_1d(256))), c, a);
        } else {
            out.client.launch(Box::new(SourceKernel::new(QmmInt8, CubeDim::new_2d(16, 16))), c, a);
        }
    };
    let total = m * n;
    let rgroups = total.div_ceil(256);
    let rcount = CubeCount::Static(rgroups.min(65535) as u32, rgroups.div_ceil(65535) as u32, 1);
    let reduce = |part: &CubeTensor| {
        let a = KernelArguments::new()
            .with_buffer(part.handle.clone().binding())
            .with_buffer(out.handle.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![w(total, ks), w(relu as usize, 0)]));
        out.client.launch(Box::new(SourceKernel::new(QmmReduce, CubeDim::new_1d(256))), rcount.clone(), a);
    };
    if count.is_empty() {
        return Some(out);
    }
    // profiling: launch it REPEAT times (same output, same result); extra drain time / (REPEAT - 1) = this group's time
    let rep = REPEAT.load(core::sync::atomic::Ordering::Relaxed).max(1);
    for _ in 1..rep {
        launch(count.clone(), mk());
        if let Some(p) = &part { reduce(p); }
    }
    LAUNCHES.fetch_add(rep as u64, core::sync::atomic::Ordering::Relaxed);
    launch(count, args);
    if let Some(p) = &part { reduce(p); }
    super::fmm_wgsl::log_line(|| format!("qmm m {m} k {k} n {n} wgs {base_wgs} ks {ks} small {small} mt {mt} bias {} relu {relu}", bias.is_some()));
    Some(out)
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
