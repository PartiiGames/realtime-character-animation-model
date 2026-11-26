// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
// Moved here from Partii's burn-cubecl fork (vendor/burn-cubecl/src/kernel): launched on upstream burn-cubecl's
// public API (template::SourceKernel, CubeTensor, cubecl's client) through crate::kernels::ext.
//! a hand-written WGSL conv1d for `f32 input x (f16 or f32) weight -> f32`, used by `conv1d` on wasm
//! (WebGPU) only (natively with MOTIONII_CONV=1, for tests). Reading F16 weights directly lets the VQ tokenizer's 42
//! Conv1d weights stay F16 on the GPU (46 MB instead of 92) without a per-layer F32 copy, and it needs no WebGPU
//! "shader-f16": pairs of halves are read as u32 and unpacked with `unpack2x16float`.
//!
//! Implicit GEMM: out[b, co, t] = bias[co] + sum over (ci, j) of W[co, ci, j] * x[b, ci, t*stride + j*dil - pad_begin]
//! with M = c_out, N = t_out, K = c_in * kernel. 64x64 outputs per workgroup (16x16 threads x 4x4), K step 16 through
//! shared memory, as `fmm_wgsl`. Any x strides; weight and bias contiguous; groups 1. Returns `None` (caller falls back
//! to burn's conv) otherwise.
use burn_cubecl::{
    ops::numeric::empty_device_contiguous_dtype,
    template::{KernelSource, SourceKernel, SourceTemplate},
    tensor::CubeTensor,
};
use burn_backend::{DType, Shape, ops::ConvOptions};
use burn_cubecl::cubecl::prelude::*;
use burn_cubecl::cubecl::server::{KernelArguments, MetadataBindingInfo};

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> W: array<u32>;
@group(0) @binding(2) var<storage, read_write> Bv: array<u32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> P: array<vec4<u32>, 4>;
var<workgroup> As: array<array<f32, 16>, 64>;
var<workgroup> Bs: array<array<f32, 64>, 16>;
fn wv(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(W[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(W[i]);
}
fn bv(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(Bv[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(Bv[i]);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let M = P[0].x; let K = P[0].y; let N = P[0].z; let Tin = P[0].w;
  let ks = P[1].x; let dil = P[1].y; let padb = P[1].z; let stride = P[1].w;
  let xb = P[2].x; let xc = P[2].y; let xt = P[2].z; let fl = P[2].w;
  let wh = (fl & 1u) != 0u; let hasb = (fl & 2u) != 0u; let bh = (fl & 4u) != 0u;
  let bi = wg.z; let xbase = bi * xb; let ybase = bi * M * N;
  let lid = l.y * 16u + l.x;
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  var acc: array<array<f32, 4>, 4>;
  for (var k0 = 0u; k0 < K; k0 += 16u) {
    // weight tile 64 (c_out) x 16 (c_in * kernel)
    for (var i = 0u; i < 4u; i++) {
      let e = lid * 4u + i; let mm = e / 16u; let kk = e % 16u; let m = m0 + mm; let k = k0 + kk;
      var v = 0.0;
      if (m < M && k < K) { v = wv(m * K + k, wh); }
      As[mm][kk] = v;
    }
    // input tile 16 (c_in * kernel) x 64 (t_out), gathered from x with padding as zeros
    for (var i = 0u; i < 4u; i++) {
      let e = lid * 4u + i; let kk = e / 64u; let nn = e % 64u; let n = n0 + nn; let k = k0 + kk;
      var v = 0.0;
      if (n < N && k < K) {
        let ci = k / ks; let j = k % ks;
        let ti = i32(n * stride + j * dil) - i32(padb);
        if (ti >= 0 && u32(ti) < Tin) { v = X[xbase + ci * xc + u32(ti) * xt]; }
      }
      Bs[kk][nn] = v;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      var av: array<f32, 4>; var bw: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { av[i] = As[l.y * 4u + i][kk]; bw[i] = Bs[kk][l.x * 4u + i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i][j] = fma(av[i], bw[j], acc[i][j]); } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let m = m0 + l.y * 4u + i;
    if (m < M) {
      var b0 = 0.0;
      if (hasb) { b0 = bv(m, bh); }
      for (var j = 0u; j < 4u; j++) {
        let n = n0 + l.x * 4u + j;
        if (n < N) { Y[ybase + m * N + n] = acc[i][j] + b0; }
      }
    }
  }
}
"#;

struct Conv1dK;

impl KernelSource for Conv1dK {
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

// Off by default: through burn's fusion a conv only ever reaches here with matching dtypes (the F16 weights go the
// matmul way, motionii-rt forward_any), and for F32 it was slower than burn's conv (Chrome 66-84 vs 53-57 ms per
// generation, WebKit 40-49 vs 37-41, 2026-11-18). Kept for a backend without fusion.
static ON: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Runtime switch (A/B tests); off by default. Used on wasm, or natively with MOTIONII_CONV=1.
pub fn set_enabled(on: bool) {
    ON.store(on, core::sync::atomic::Ordering::Relaxed);
}

/// Whether `conv1d` should try this kernel.
pub fn wanted() -> bool {
    true && ON.load(core::sync::atomic::Ordering::Relaxed)
        && (cfg!(target_family = "wasm") || std::env::var("MOTIONII_CONV").as_deref() == Ok("1"))
}

fn contiguous(t: &CubeTensor) -> bool {
    let r = t.meta.num_dims();
    let mut s = 1usize;
    for i in (0..r).rev() {
        let d = t.meta.shape()[i];
        if d != 1 && t.meta.strides()[i] != s {
            return false;
        }
        s *= d;
    }
    true
}

/// `x [B, c_in, T] f32`, `weight [c_out, c_in, k] f16|f32`, `bias [c_out] f16|f32`; `Some(out [B, c_out, T_out] f32)`
/// when it ran.
pub fn try_conv1d(x: &CubeTensor, weight: &CubeTensor, bias: Option<&CubeTensor>, opt: &ConvOptions<1>) -> Option<CubeTensor> {
    if !true {
        return None; // partii-kernels off: decline, burn's own path runs
    }
    if x.dtype != DType::F32 || !matches!(weight.dtype, DType::F16 | DType::F32) || opt.groups != 1 {
        return None;
    }
    if let Some(b) = bias {
        if !matches!(b.dtype, DType::F16 | DType::F32) || !contiguous(b) || b.meta.num_dims() != 1 {
            return None;
        }
    }
    if x.qparams.is_some() || weight.qparams.is_some() || x.meta.num_dims() != 3 || weight.meta.num_dims() != 3 || !contiguous(weight) {
        return None;
    }
    let (xs, xst) = (x.meta.shape(), x.meta.strides());
    let ws = weight.meta.shape();
    let (bsz, cin, tin) = (xs[0], xs[1], xs[2]);
    let (cout, wcin, ks) = (ws[0], ws[1], ws[2]);
    if wcin != cin || bias.is_some_and(|b| b.meta.shape()[0] != cout) {
        return None;
    }
    let (stride, dil) = (opt.stride[0], opt.dilation[0]);
    let (pb, pe) = opt.padding[0];
    let span = dil * (ks - 1) + 1;
    if tin + pb + pe < span {
        return None;
    }
    let tout = (tin + pb + pe - span) / stride + 1;
    let k = cin * ks;
    for h in [Some(&x.handle), Some(&weight.handle), bias.map(|b| &b.handle)].into_iter().flatten() {
        if h.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
            return None;
        }
    }
    let vals = [cout, k, tout, tin, ks, dil, pb, stride, xst[0], xst[1], xst[2]];
    if vals.iter().any(|v| *v > u32::MAX as usize / 2) || bsz > 65535 || cout.div_ceil(64) > 65535 || tout.div_ceil(64) > 65535 {
        return None;
    }
    let flags = (weight.dtype == DType::F16) as usize
        | (bias.is_some() as usize) << 1
        | (bias.is_some_and(|b| b.dtype == DType::F16) as usize) << 2;
    let out = empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), Shape::from(vec![bsz, cout, tout]), DType::F32);
    let w = |lo: usize, hi: usize| (lo as u64) | ((hi as u64) << 32);
    let info = MetadataBindingInfo::custom(vec![
        w(cout, k), w(tout, tin),
        w(ks, dil), w(pb, stride),
        w(xst[0], xst[1]), w(xst[2], flags),
        w(0, 0), w(0, 0),
    ]);
    let bias_handle = bias.map(|b| b.handle.clone()).unwrap_or_else(|| super::alias::scratch(x));
    if !super::alias::clear(&[&x.handle, &weight.handle, &bias_handle, &out.handle]) {
        return None;
    }
    let args = KernelArguments::new()
        .with_buffer(x.handle.clone().binding())
        .with_buffer(weight.handle.clone().binding())
        .with_buffer(bias_handle.binding())
        .with_buffer(out.handle.clone().binding())
        .with_info(info);
    let count = CubeCount::Static(tout.div_ceil(64) as u32, cout.div_ceil(64) as u32, bsz as u32);
    if !count.is_empty() {
        out.client.launch(Box::new(SourceKernel::new(Conv1dK, CubeDim::new_2d(16, 16))), count, args);
    }
    Some(out)
}

// ---------------------------------------------------------------------------------------------------------------
// Motionii patch: the VQ decoder's ResConv1D block as two fused convs (motionii-rt resconv.rs, build.rs
// fuse_resblocks). One conv1d (stride 1, groups 1, T_out == T_in) with
//   prologue  x' = relu?(x) * mask?[t_in]          (zero padding applied to x', as the graph pads the masked input)
//   epilogue  y  = ((acc + bias) + residual?) * mask[t]^n   (n = 0..3)
// Tiles of 16 c_out x 16 t (one output per thread, K step 16): the decoder's shapes are c_out 512 and T 16/32/64,
// where the 64x64 tiles above launch only 8 workgroups (the reason that kernel lost to burn's conv, 2026-11-18).
const RESCONV: &str = r#"
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> W: array<u32>;
@group(0) @binding(2) var<storage, read_write> Bv: array<u32>;
@group(0) @binding(3) var<storage, read_write> Mk: array<f32>;
@group(0) @binding(4) var<storage, read_write> Rs: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
@group(0) @binding(6) var<uniform> P: array<vec4<u32>, 5>;
var<workgroup> As: array<array<f32, 16>, 16>;
var<workgroup> Bs: array<array<f32, 16>, 16>;
fn wv(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(W[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(W[i]);
}
fn bv(i: u32, half: bool) -> f32 {
  if (half) { let p = unpack2x16float(Bv[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(Bv[i]);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let M = P[0].x; let K = P[0].y; let N = P[0].z; let ks = P[0].w;
  let dil = P[1].x; let padb = P[1].y; let fl = P[1].z; let ms = P[1].w;
  let xb = P[2].x; let xc = P[2].y; let xt = P[2].z; let rb = P[2].w;
  let rc = P[3].x; let rt = P[3].y;
  // element offsets of inputs bound from the aligned start below their offset (slices: the masks)
  let xo = P[3].z; let mo = P[3].w; let ro = P[4].x;
  let wh = (fl & 1u) != 0u; let bh = (fl & 4u) != 0u;
  let relu_in = (fl & 8u) != 0u; let mask_in = (fl & 16u) != 0u; let res = (fl & 32u) != 0u;
  let nmask = (fl >> 6u) & 3u;
  let bi = wg.z;
  let m0 = wg.y * 16u; let n0 = wg.x * 16u;
  let m = m0 + l.y; let n = n0 + l.x;
  var acc = 0.0;
  for (var k0 = 0u; k0 < K; k0 += 16u) {
    // weight tile 16 (c_out) x 16 (c_in * kernel): thread (x, y) loads W[m0 + y][k0 + x]
    { let mm = m0 + l.y; let kk = k0 + l.x; var v = 0.0;
      if (mm < M && kk < K) { v = wv(mm * K + kk, wh); }
      As[l.y][l.x] = v; }
    // input tile 16 (c_in * kernel) x 16 (t): thread (x, y) loads row k0 + y, column n0 + x, prologue applied
    { let kk = k0 + l.y; let nn = n0 + l.x; var v = 0.0;
      if (kk < K && nn < N) {
        let ci = kk / ks; let j = kk % ks;
        let ti = i32(nn + j * dil) - i32(padb);
        if (ti >= 0 && u32(ti) < N) {
          v = X[xo + bi * xb + ci * xc + u32(ti) * xt];
          if (relu_in) { v = select(v, 0.0, v <= 0.0); }   // as burn's relu (mask_fill where <= 0)
          if (mask_in) { v = v * Mk[mo + u32(ti) * ms]; }
        }
      }
      Bs[l.y][l.x] = v; }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) { acc = fma(As[l.y][kk], Bs[kk][l.x], acc); }
    workgroupBarrier();
  }
  if (m < M && n < N) {
    var v = acc + bv(m, bh);
    if (res) { v = v + Rs[ro + bi * rb + m * rc + n * rt]; }
    for (var q = 0u; q < nmask; q++) { v = v * Mk[mo + n * ms]; }
    Y[(bi * M + m) * N + n] = v;
  }
}
"#;

struct ResConvK;

impl KernelSource for ResConvK {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(RESCONV)
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(CubeDim::new_2d(16, 16).0)
    }
    fn lang(&self) -> &'static str {
        "wgsl"
    }
}

/// The fused ResConv1D conv (see RESCONV): `x [B, c_in, T] f32` (any strides), `weight [c_out, c_in, k] f16|f32`
/// contiguous, `bias [c_out] f16|f32` contiguous, `mask` f32 with T elements along its last dim (any stride; leading
/// dims 1), `residual [B, c_out, T] f32` (any strides). `pad_begin` with T_out == T_in. `flags`: 8 relu on the input,
/// 16 mask on the input, 32 add the residual, (n << 6) multiply the output by the mask n times. `None` when it
/// can't run (the caller composes the same ops; counted in `resconv_declines`).
pub fn try_resconv(x: &CubeTensor, weight: &CubeTensor, bias: &CubeTensor, mask: &CubeTensor, residual: Option<&CubeTensor>,
    dil: usize, pad_begin: usize, flags: u32) -> Option<CubeTensor> {
    if !true {
        return None; // partii-kernels off: decline, burn's own path runs
    }
    if x.dtype != DType::F32 || mask.dtype != DType::F32 || !matches!(weight.dtype, DType::F16 | DType::F32)
        || !matches!(bias.dtype, DType::F16 | DType::F32) || residual.is_some_and(|r| r.dtype != DType::F32) {
        return None;
    }
    if x.qparams.is_some() || weight.qparams.is_some() || x.meta.num_dims() != 3 || weight.meta.num_dims() != 3
        || !contiguous(weight) || !contiguous(bias) || bias.meta.num_dims() != 1 {
        return None;
    }
    let (xs, xst) = (x.meta.shape(), x.meta.strides());
    let ws = weight.meta.shape();
    let (bsz, cin, t) = (xs[0], xs[1], xs[2]);
    let (cout, wcin, ks) = (ws[0], ws[1], ws[2]);
    if wcin != cin || bias.meta.shape()[0] != cout || dil * (ks - 1) != 2 * pad_begin {
        return None;   // T_out == T_in needs symmetric 'same' padding
    }
    let (msh, mst) = (mask.meta.shape(), mask.meta.strides());
    let mr = msh.len();
    if mr == 0 || msh[mr - 1] != t || msh[..mr - 1].iter().any(|d| *d != 1) {
        return None;
    }
    let ms = mst[mr - 1];
    let (rb, rc, rt) = match residual {
        Some(r) => {
            let (rs, rst) = (r.meta.shape(), r.meta.strides());
            if rs.len() != 3 || rs[0] != bsz || rs[1] != cout || rs[2] != t || r.qparams.is_some() {
                return None;
            }
            (rst[0], rst[1], rst[2])
        }
        None => (0, 0, 0),
    };
    // a residual that is the conv's own input overlaps it, and Chrome rejects overlapping bindings (alias.rs): a copy
    let residual_own = residual.map(|r| super::alias::own(r, &[x, mask]));
    let residual = residual_own.as_ref();
    let k = cin * ks;
    for h in [&weight.handle, &bias.handle] {
        if h.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
            return None;
        }
    }
    // f32 inputs at an unaligned offset (a mask sliced from a longer one): bind from the aligned start below, the
    // rest as an element offset (as fmm_wgsl)
    let realign = |h: &burn_cubecl::cubecl::server::Handle| -> Option<(burn_cubecl::cubecl::server::Handle, usize)> {
        let off = h.offset_start.unwrap_or(0);
        let extra = off % BIND_ALIGN;
        if extra % 4 != 0 {
            return None;
        }
        let mut h2 = h.clone();
        if extra != 0 {
            h2.offset_start = Some(off - extra);
        }
        Some((h2, (extra / 4) as usize))
    };
    let (xh, xo) = realign(&x.handle)?;
    let (mh, mo) = realign(&mask.handle)?;
    let (rhd, ro) = match residual { Some(r) => { let (h, o) = realign(&r.handle)?; (Some(h), o) } None => (None, 0) };
    let vals = [cout, k, t, ks, dil, pad_begin, ms, xo, mo, ro, xst[0], xst[1], xst[2], rb, rc, rt];
    if vals.iter().any(|v| *v > u32::MAX as usize / 2) || bsz > 65535 || cout.div_ceil(16) > 65535 || t.div_ceil(16) > 65535 {
        return None;
    }
    let flags = (flags & !7) as usize
        | (weight.dtype == DType::F16) as usize
        | 2
        | ((bias.dtype == DType::F16) as usize) << 2
        | (residual.is_some() as usize) << 5;
    let out = empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), Shape::from(vec![bsz, cout, t]), DType::F32);
    // no residual: a separate 1-element buffer (never read), so no writable binding aliases another
    let dummy = residual.is_none().then(|| empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), Shape::from(vec![64]), DType::F32));
    let w = |lo: usize, hi: usize| (lo as u64) | ((hi as u64) << 32);
    let info = MetadataBindingInfo::custom(vec![
        w(cout, k), w(t, ks),
        w(dil, pad_begin), w(flags, ms),
        w(xst[0], xst[1]), w(xst[2], rb),
        w(rc, rt), w(xo, mo),
        w(ro, 0), w(0, 0),
    ]);
    let rh = rhd.unwrap_or_else(|| dummy.as_ref().unwrap().handle.clone());
    if !super::alias::clear(&[&xh, &weight.handle, &bias.handle, &mh, &rh, &out.handle]) {
        return None;
    }
    let args = KernelArguments::new()
        .with_buffer(xh.binding())
        .with_buffer(weight.handle.clone().binding())
        .with_buffer(bias.handle.clone().binding())
        .with_buffer(mh.binding())
        .with_buffer(rh.binding())
        .with_buffer(out.handle.clone().binding())
        .with_info(info);
    let count = CubeCount::Static(t.div_ceil(16) as u32, cout.div_ceil(16) as u32, bsz as u32);
    if !count.is_empty() {
        out.client.launch(Box::new(SourceKernel::new(ResConvK, CubeDim::new_2d(16, 16))), count, args);
        RESCONV_LAUNCHES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
    Some(out)
}

static RESCONV_LAUNCHES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static RESCONV_DECLINES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// Calls `try_resconv` declined so far (each then runs unfused).
pub fn resconv_declines() -> u64 {
    RESCONV_DECLINES.load(core::sync::atomic::Ordering::Relaxed)
}
/// (motionii-rt) count a decline (not counted without `partii-kernels`: nothing was tried)
pub fn resconv_declined() {
    if !true {
        return;
    }
    RESCONV_DECLINES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
}
/// Fused ResConv1D launches so far (tests).
pub fn resconv_launches() -> u64 {
    RESCONV_LAUNCHES.load(core::sync::atomic::Ordering::Relaxed)
}
