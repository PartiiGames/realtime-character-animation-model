// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
// Moved here from Partii's burn-cubecl fork (vendor/burn-cubecl/src/kernel): launched on upstream burn-cubecl's
// public API (template::SourceKernel, CubeTensor, cubecl's client) through crate::kernels::ext.
//! a hand-written WGSL attention, `softmax(Q Kᵗ * scale [masked]) V`, in ONE dispatch for the small
//! shapes MotionBricks uses (sequence 9-25, head dim 32-64). burn's fallback path for these runs ~12 kernels per
//! attention (transpose, matmul, scale, mask fill, max, clamp as compare + fill, sub, exp, sum, clamp, div, matmul),
//! outside fusion: ~260 of a generation's ~1,330 dispatches over its 22 attention layers.
//!
//! One 64-thread workgroup per (batch x head, query row): the row's scores in shared memory (seq_k <= 256), the
//! fallback's NaN-safe softmax (max clamped to the most negative finite f32, sum to the smallest normal, so a fully
//! masked row gives 0), then each output column as the probability-weighted sum of V. Any strides on Q, K, V and
//! the mask (size-1 mask dims broadcast); f32 Q/K/V; bool mask stored as u32 or u8; optional causal masking.
//! An additive f32 bias (broadcast like the mask) is added before masking. Returns `None` (caller uses burn's path)
//! for softcap, other dtypes or larger shapes. Used on wasm
//! (WebGPU) only, natively with MOTIONII_ATTN=1 for tests.
use burn_cubecl::{
    ops::numeric::empty_device_contiguous_dtype,
    template::{KernelSource, SourceKernel, SourceTemplate},
    tensor::CubeTensor,
};
use burn_backend::{DType, Shape, ops::AttentionModuleOptions};
use burn_std::BoolStore;
use burn_cubecl::cubecl::prelude::*;
use burn_cubecl::cubecl::server::{KernelArguments, MetadataBindingInfo};

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> K: array<f32>;
@group(0) @binding(2) var<storage, read_write> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> M: array<u32>;
@group(0) @binding(4) var<storage, read_write> Bi: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
@group(0) @binding(6) var<uniform> P: array<vec4<u32>, 8>;
var<workgroup> sc: array<f32, 256>;
var<workgroup> red: array<f32, 64>;
fn rmax(v: f32, t: u32) -> f32 {
  red[t] = v; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (t < s) { red[t] = max(red[t], red[t + s]); } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r;
}
fn rsum(v: f32, t: u32) -> f32 {
  red[t] = v; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (t < s) { red[t] += red[t + s]; } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r;
}
fn masked(i: u32, u8m: bool) -> bool {
  if (u8m) { return ((M[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu) != 0u; }
  return M[i] != 0u;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let H = P[0].x; let Sq = P[0].y; let Sk = P[0].z; let D = P[0].w;
  let Dv = P[1].x; let fl = P[1].y; let scale = bitcast<f32>(P[1].z);
  let qb = P[2].x; let qh = P[2].y; let qs = P[2].z; let qd = P[2].w;
  let kb = P[3].x; let kh = P[3].y; let ks = P[3].z; let kd = P[3].w;
  let vb = P[4].x; let vh = P[4].y; let vs = P[4].z; let vd = P[4].w;
  let mb = P[5].x; let mh = P[5].y; let mq = P[5].z; let mk = P[5].w;
  let bb = P[6].x; let bhs = P[6].y; let bq = P[6].z; let bk = P[6].w;
  // -inf from the host: WGSL rejects a constant expression that evaluates to infinity
  let ninf = bitcast<f32>(P[7].x);
  let hasm = (fl & 1u) != 0u; let u8m = (fl & 2u) != 0u; let causal = (fl & 4u) != 0u; let hasb = (fl & 8u) != 0u;
  let row = wg.x; let bh = wg.y; let b = bh / H; let h = bh % H; let t = l.x;
  let q0 = b * qb + h * qh + row * qs; let k0 = b * kb + h * kh; let v0 = b * vb + h * vh;
  let m0 = b * mb + h * mh + row * mq; let b0 = b * bb + h * bhs + row * bq;
  var mx = -3.402823e38;
  for (var j = t; j < Sk; j += 64u) {
    var s = 0.0;
    for (var d = 0u; d < D; d++) { s = fma(Q[q0 + d * qd], K[k0 + j * ks + d * kd], s); }
    s *= scale;
    if (hasb) { s += Bi[b0 + j * bk]; }
    if ((hasm && masked(m0 + j * mk, u8m)) || (causal && j > row)) { s = ninf; }
    sc[j] = s; mx = max(mx, s);
  }
  workgroupBarrier();
  let m = max(rmax(mx, t), -3.402823e38);
  var se = 0.0;
  for (var j = t; j < Sk; j += 64u) { let e = exp(sc[j] - m); sc[j] = e; se += e; }
  workgroupBarrier();
  let inv = 1.0 / max(rsum(se, t), 1.1754944e-38);
  // fl & 16: Y stored [Sq, B*H, Dv] (sequence-major; the tensor is a [B, H, Sq, Dv] view of it), else [B*H, Sq, Dv]
  var y0 = (bh * Sq + row) * Dv;
  if ((fl & 16u) != 0u) { y0 = (row * P[7].y + bh) * Dv; }
  for (var e = t; e < Dv; e += 64u) {
    var acc = 0.0;
    for (var j = 0u; j < Sk; j++) { acc = fma(sc[j], V[v0 + j * vs + e * vd], acc); }
    Y[y0 + e] = acc * inv;
  }
}
"#;

struct AttnK;

impl KernelSource for AttnK {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(SHADER)
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(CubeDim::new_1d(64).0)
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

static SEQ_MAJOR: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Runtime switch (A/B: `?attnseq=0`): write the output sequence-major (a strided [B, H, Sq, Dv] view). On by default.
pub fn set_seq_major(on: bool) {
    SEQ_MAJOR.store(on, core::sync::atomic::Ordering::Relaxed);
}

/// Whether `attention` should try this kernel.
pub fn wanted() -> bool {
    true && ON.load(core::sync::atomic::Ordering::Relaxed)
        && (cfg!(target_family = "wasm") || std::env::var("MOTIONII_ATTN").as_deref() == Ok("1"))
}

fn dims(t: &CubeTensor) -> (Vec<usize>, Vec<usize>) {
    let r = t.meta.num_dims();
    ((0..r).map(|i| t.meta.shape()[i]).collect(), (0..r).map(|i| t.meta.strides()[i]).collect())
}

/// `q [B, H, Sq, D]`, `k [B, H, Sk, D]`, `v [B, H, Sk, Dv]`, `mask` broadcastable to `[B, H, Sq, Sk]` (true = masked);
/// `Some(out [B, H, Sq, Dv] f32)` when it ran.
pub fn try_attention(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    mask: Option<&CubeTensor>,
    bias: Option<&CubeTensor>,
    options: &AttentionModuleOptions,
) -> Option<CubeTensor> {
    if !true {
        return None; // partii-kernels off: decline, burn's own path runs
    }
    let r = run(q, k, v, mask, bias, options);
    super::fmm_wgsl::log(|| {
        let (qs, _) = dims(q);
        let (ks, _) = dims(k);
        format!("attention {} q {qs:?} k {ks:?} mask {:?} bias {:?} causal {} scale {:?}",
            if r.is_some() { "wgsl" } else { "burn" }, mask.map(|m| (dims(m), m.dtype)), bias.map(|t| (dims(t), t.dtype)), options.is_causal, options.scale)
    });
    r
}

fn run(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    mask: Option<&CubeTensor>,
    bias: Option<&CubeTensor>,
    options: &AttentionModuleOptions,
) -> Option<CubeTensor> {
    if options.softcap.is_some() {
        return None;
    }
    if [q, k, v].iter().any(|t| t.dtype != DType::F32 || t.qparams.is_some() || t.meta.num_dims() != 4) {
        return None;
    }
    // q, k, v sliced from one QKV output overlap, and Chrome rejects overlapping bindings (alias.rs): copies
    let k = &super::alias::own(k, &[q]);
    let v = &super::alias::own(v, &[q, k]);
    let (qs, qst) = dims(q);
    let (ks, kst) = dims(k);
    let (vs, vst) = dims(v);
    let (b, h, sq, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (sk, dv) = (ks[2], vs[3]);
    if ks[0] != b || ks[1] != h || ks[3] != d || vs[0] != b || vs[1] != h || vs[2] != sk {
        return None;
    }
    if sk == 0 || sk > 256 || sq == 0 || b * h > 65535 || sq > 65535 || d > 1024 || dv > 4096 {
        return None;
    }
    // mask: strides per [b, h, q, k], 0 where it broadcasts
    let (mut ms, mut flags) = ([0usize; 4], 0usize);
    if let Some(m) = mask {
        let u8m = match m.dtype {
            DType::Bool(BoolStore::U32) | DType::U32 => false,
            DType::Bool(BoolStore::U8) | DType::U8 => true,
            _ => return None,
        };
        let (mshape, mst) = dims(m);
        if mshape.len() > 4 || m.handle.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
            return None;
        }
        let full = [b, h, sq, sk];
        let pad = 4 - mshape.len();
        for i in 0..4 {
            let (sz, st) = if i < pad { (1, 0) } else { (mshape[i - pad], mst[i - pad]) };
            if sz != 1 && sz != full[i] {
                return None;
            }
            ms[i] = if sz == 1 { 0 } else { st };
        }
        flags |= 1 | (u8m as usize) << 1;
    }
    if options.is_causal {
        flags |= 4;
    }
    // additive bias (MotionBricks passes its key mask this way: 17 of 22 attention calls): strides per [b, h, q, k]
    let mut bs = [0usize; 4];
    if let Some(bt) = bias {
        if bt.dtype != DType::F32 || bt.qparams.is_some() || bt.handle.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
            return None;
        }
        let (bshape, bst) = dims(bt);
        if bshape.len() > 4 {
            return None;
        }
        let full = [b, h, sq, sk];
        let pad = 4 - bshape.len();
        for i in 0..4 {
            let (sz, st) = if i < pad { (1, 0) } else { (bshape[i - pad], bst[i - pad]) };
            if sz != 1 && sz != full[i] {
                return None;
            }
            bs[i] = if sz == 1 { 0 } else { st };
        }
        flags |= 8;
    }
    for t in [q, k, v] {
        if t.handle.offset_start.unwrap_or(0) % BIND_ALIGN != 0 {
            return None;
        }
    }
    let all = [h, sq, sk, d, dv, qst[0], qst[1], qst[2], qst[3], kst[0], kst[1], kst[2], kst[3], vst[0], vst[1], vst[2], vst[3]];
    if all.iter().chain(ms.iter()).chain(bs.iter()).any(|x| *x > u32::MAX as usize / 2) {
        return None;
    }
    let scale = options.scale.unwrap_or(1.0 / (d as f64).sqrt()) as f32;
    // sequence-major output: the model's next op is permute [2, 0, 1, 3] + reshape [-1, H*Dv] (heads concatenated per
    // token), which is then a view instead of a copy (one dispatch per attention layer)
    let seq_major = SEQ_MAJOR.load(core::sync::atomic::Ordering::Relaxed);
    if seq_major {
        flags |= 16;
    }
    let mut out = empty_device_contiguous_dtype(q.client.clone(), q.device.clone(),
        Shape::from(if seq_major { vec![sq, b, h, dv] } else { vec![b, h, sq, dv] }), DType::F32);
    if seq_major {
        *out.meta = burn_std::Metadata::new(Shape::from(vec![b, h, sq, dv]), burn_std::strides![h * dv, dv, b * h * dv, 1]);
    }
    let w = |lo: usize, hi: usize| (lo as u64) | ((hi as u64) << 32);
    let info = MetadataBindingInfo::custom(vec![
        w(h, sq), w(sk, d),
        w(dv, flags), w(scale.to_bits() as usize, 0),
        w(qst[0], qst[1]), w(qst[2], qst[3]),
        w(kst[0], kst[1]), w(kst[2], kst[3]),
        w(vst[0], vst[1]), w(vst[2], vst[3]),
        w(ms[0], ms[1]), w(ms[2], ms[3]),
        w(bs[0], bs[1]), w(bs[2], bs[3]),
        w(f32::NEG_INFINITY.to_bits() as usize, b * h), w(0, 0),
    ]);
    let mask_handle = mask.map(|m| m.handle.clone()).unwrap_or_else(|| super::alias::scratch(q));
    let bias_handle = bias.map(|t| t.handle.clone()).unwrap_or_else(|| super::alias::scratch(q));
    if !super::alias::clear(&[&q.handle, &k.handle, &v.handle, &mask_handle, &bias_handle, &out.handle]) {
        return None;
    }
    let args = KernelArguments::new()
        .with_buffer(q.handle.clone().binding())
        .with_buffer(k.handle.clone().binding())
        .with_buffer(v.handle.clone().binding())
        .with_buffer(mask_handle.binding())
        .with_buffer(bias_handle.binding())
        .with_buffer(out.handle.clone().binding())
        .with_info(info);
    out.client.launch(Box::new(SourceKernel::new(AttnK, CubeDim::new_1d(64))), CubeCount::Static(sq as u32, (b * h) as u32, 1), args);
    Some(out)
}
