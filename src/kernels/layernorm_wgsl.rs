// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
// Moved here from Partii's burn-cubecl fork (vendor/burn-cubecl/src/kernel): launched on upstream burn-cubecl's
// public API (template::SourceKernel, CubeTensor, cubecl's client) through crate::kernels::ext.
//! a hand-written WGSL LayerNorm over the last dim, `x f32 [.., D]` with `gamma`, `beta` (f32 or f16,
//! `[D]`) -> f32, in ONE dispatch (burn's default decomposition takes ~6: two mean reductions plus elementwise
//! kernels; MotionBricks has 48 norms per generation, ~290 of its ~1,600 dispatches, and on an iPhone each dispatch
//! costs ~0.1 ms of GPU time). Used on wasm (WebGPU) only, natively with MOTIONII_LN=1 for tests.
//!
//! One 128-thread workgroup per row: the mean, then the variance of the centred values (two passes over the row,
//! as burn's decomposition: no E[x^2] - E[x]^2 cancellation), both by tree reduction in shared memory, then
//! `(x - mean) / sqrt(var + eps) * gamma + beta`. Needs a contiguous x; returns `None` (caller uses the default
//! decomposition) otherwise.
use burn_cubecl::{
    ops::numeric::empty_device_contiguous_dtype,
    template::{KernelSource, SourceKernel, SourceTemplate},
    tensor::CubeTensor,
};
use burn_backend::{DType, Shape};
use burn_cubecl::cubecl::prelude::*;
use burn_cubecl::cubecl::server::{KernelArguments, MetadataBindingInfo};

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> G: array<u32>;
@group(0) @binding(2) var<storage, read_write> Bv: array<u32>;
@group(0) @binding(3) var<storage, read_write> R: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<storage, read_write> Sm: array<f32>;
@group(0) @binding(6) var<uniform> P: array<vec4<u32>, 2>;
var<workgroup> red: array<f32, 128>;
fn pv(i: u32, half: bool, isb: bool) -> f32 {
  if (isb) {
    if (half) { let p = unpack2x16float(Bv[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
    return bitcast<f32>(Bv[i]);
  }
  if (half) { let p = unpack2x16float(G[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }
  return bitcast<f32>(G[i]);
}
fn reduce(v: f32, t: u32) -> f32 {
  red[t] = v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (t < s) { red[t] += red[t + s]; }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let D = P[0].x; let fl = P[0].y; let eps = bitcast<f32>(P[0].z); let wx = P[0].w;
  let gh = (fl & 1u) != 0u; let hasb = (fl & 2u) != 0u; let bh = (fl & 4u) != 0u; let res = (fl & 8u) != 0u;
  let row = wg.y * wx + wg.x;
  if (row >= P[1].x) { return; }
  let t = l.x; let base = row * D;
  // residual (flag 8): the input is X + R, and that sum is written to Sm (the transformer's next residual)
  var s = 0.0;
  for (var i = t; i < D; i += 128u) {
    var x = X[base + i];
    if (res) { x += R[base + i]; Sm[base + i] = x; }
    s += x;
  }
  let mean = reduce(s, t) / f32(D);
  var q = 0.0;
  for (var i = t; i < D; i += 128u) { var x = X[base + i]; if (res) { x += R[base + i]; } let c = x - mean; q += c * c; }
  let inv = 1.0 / sqrt(reduce(q, t) / f32(D) + eps);
  for (var i = t; i < D; i += 128u) {
    var x = X[base + i]; if (res) { x += R[base + i]; }
    var y = (x - mean) * inv * pv(i, gh, false);
    if (hasb) { y += pv(i, bh, true); }
    Y[base + i] = y;
  }
}
"#;

struct LayerNormK;

impl KernelSource for LayerNormK {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(SHADER)
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(CubeDim::new_1d(128).0)
    }
    fn lang(&self) -> &'static str {
        "wgsl"
    }
}

const BIND_ALIGN: u64 = 256;

static ON: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Runtime switch (A/B tests); on by default.
pub fn set_enabled(on: bool) {
    ON.store(on, core::sync::atomic::Ordering::Relaxed);
}

static RES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The residual add folded into the LayerNorm after it (A/B: `?resln=0` adds it with its own kernel); on by default.
pub fn set_residual(on: bool) {
    RES.store(on, core::sync::atomic::Ordering::Relaxed);
}

/// Whether `PLayerNorm::forward_add` folds the add into the kernel.
pub fn residual() -> bool {
    RES.load(core::sync::atomic::Ordering::Relaxed)
}

/// Whether `layer_norm` should try this kernel.
pub fn wanted() -> bool {
    true && ON.load(core::sync::atomic::Ordering::Relaxed)
        && (cfg!(target_family = "wasm") || std::env::var("MOTIONII_LN").as_deref() == Ok("1"))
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

/// `Some(out)` (f32, x's shape) when it ran.
pub fn try_layer_norm(x: &CubeTensor, gamma: &CubeTensor, beta: Option<&CubeTensor>, eps: f64) -> Option<CubeTensor> {
    if !true {
        return None; // partii-kernels off: decline, burn's own path runs
    }
    let r = run(x, None, gamma, beta, eps).map(|(y, _)| y);
    super::fmm_wgsl::log(|| {
        let n = x.meta.num_dims();
        let sh: Vec<usize> = (0..n).map(|i| x.meta.shape()[i]).collect();
        format!("layernorm {} {sh:?} x {:?} gamma {:?}", if r.is_some() { "wgsl" } else { "decomposed" }, x.dtype, gamma.dtype)
    });
    r
}

/// Residual + LayerNorm in one dispatch: `s = a + b` (same shape) and `LayerNorm(s)`; `Some((s, y))` when it ran.
pub fn try_layer_norm_residual(
    a: &CubeTensor,
    b: &CubeTensor,
    gamma: &CubeTensor,
    beta: Option<&CubeTensor>,
    eps: f64,
) -> Option<(CubeTensor, CubeTensor)> {
    if !true {
        return None; // partii-kernels off: decline, burn's own path runs
    }
    let r = run(a, Some(b), gamma, beta, eps).and_then(|(y, s)| s.map(|s| (s, y)));
    super::fmm_wgsl::log(|| {
        let n = a.meta.num_dims();
        let sh: Vec<usize> = (0..n).map(|i| a.meta.shape()[i]).collect();
        format!("layernorm+residual {} {sh:?}", if r.is_some() { "wgsl" } else { "decomposed" })
    });
    r
}

fn run(x: &CubeTensor, resid: Option<&CubeTensor>, gamma: &CubeTensor, beta: Option<&CubeTensor>, eps: f64) -> Option<(CubeTensor, Option<CubeTensor>)> {
    let resid_own = resid.filter(|r| r.dtype == DType::F32).map(|r| super::alias::own(r, &[x])); // x + x: a copy (alias.rs)
    let resid = resid_own.as_ref().or(resid);
    let half = |d: DType| match d { DType::F32 => Some(false), DType::F16 => Some(true), _ => None };
    if x.dtype != DType::F32 || x.qparams.is_some() || gamma.qparams.is_some() || !contiguous(x) || !contiguous(gamma) {
        return None;
    }
    if let Some(r) = resid {
        let same = r.meta.num_dims() == x.meta.num_dims() && (0..x.meta.num_dims()).all(|i| r.meta.shape()[i] == x.meta.shape()[i]);
        if r.dtype != DType::F32 || r.qparams.is_some() || !contiguous(r) || !same || r.handle.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
            return None;
        }
    }
    let gh = half(gamma.dtype)?;
    let bh = match beta {
        Some(b) if b.qparams.is_some() || !contiguous(b) => return None,
        Some(b) => half(b.dtype)?,
        None => false,
    };
    let dims = |t: &CubeTensor| (0..t.meta.num_dims()).map(|i| t.meta.shape()[i]).collect::<Vec<usize>>();
    let xs = dims(x);
    let r = xs.len();
    let d = xs[r - 1];
    if d == 0 || dims(gamma).iter().product::<usize>() != d || beta.is_some_and(|b| dims(b).iter().product::<usize>() != d) {
        return None;
    }
    let rows: usize = xs[..r - 1].iter().product();
    for h in [Some(&x.handle), Some(&gamma.handle), beta.map(|b| &b.handle)].into_iter().flatten() {
        if h.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
            return None;
        }
    }
    if d > u32::MAX as usize / 2 || rows > 65535 * 65535 {
        return None;
    }
    let wx = rows.min(65535).max(1);
    let wy = rows.div_ceil(wx);
    let flags = gh as usize | (beta.is_some() as usize) << 1 | (bh as usize) << 2 | (resid.is_some() as usize) << 3;
    let out = empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), Shape::from(xs.clone()), DType::F32);
    let sum = resid.map(|_| empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), Shape::from(xs.clone()), DType::F32));
    let w = |lo: usize, hi: usize| (lo as u64) | ((hi as u64) << 32);
    let info = MetadataBindingInfo::custom(vec![w(d, flags), w((eps as f32).to_bits() as usize, wx), w(rows, 0), w(0, 0)]);
    let beta_handle = beta.map(|b| b.handle.clone()).unwrap_or_else(|| super::alias::scratch(x));
    let resid_handle = resid.map(|r| r.handle.clone()).unwrap_or_else(|| super::alias::scratch(x));
    // Sm is written only with a residual; without one it still needs its own writable buffer (WebGPU rejects two
    // writable bindings of one buffer in a dispatch): a 1-element scratch
    let sum_handle = match &sum {
        Some(t) => t.handle.clone(),
        None => empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), Shape::from(vec![1]), DType::F32).handle,
    };
    if !super::alias::clear(&[&x.handle, &gamma.handle, &beta_handle, &resid_handle, &out.handle, &sum_handle]) {
        return None;
    }
    let args = KernelArguments::new()
        .with_buffer(x.handle.clone().binding())
        .with_buffer(gamma.handle.clone().binding())
        .with_buffer(beta_handle.binding())
        // unused bindings (no beta, no residual): scratch buffers of their own, never another input (alias.rs)
        .with_buffer(resid_handle.clone().binding())
        .with_buffer(out.handle.clone().binding())
        .with_buffer(sum_handle.binding())
        .with_info(info);
    let count = CubeCount::Static(wx as u32, wy as u32, 1);
    if rows > 0 {
        out.client.launch(Box::new(SourceKernel::new(LayerNormK, CubeDim::new_1d(128))), count, args);
    }
    Some((out, sum))
}
