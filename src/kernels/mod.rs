// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
//! Partii's WGSL kernels for WebGPU, on upstream burn 0.22.1.
//!
//! The kernels (`*_wgsl.rs`) are launched through burn-cubecl's public API (`template::SourceKernel`, `CubeTensor`'s
//! public fields, cubecl's client) and reached through one backend extension, [`MotionKernels`], implemented for
//! upstream `burn_cubecl::CubeBackend` (burn's `backend_extension` adds the Fusion and Dispatch impls, where each op is
//! one opaque fusion op). The model code calls them explicitly: `ColLinear` (int8 or f32 matmul with the bias and
//! relu in the final write), `PLayerNorm` (LayerNorm, or residual add + LayerNorm, in one dispatch), attention, the
//! fused ResConv1D (`crate::resconv`) and the F16-weight conv matmul (`crate::webgpu_ops`). Before 0.1.3 the same
//! kernels lived in Partii's forks of burn-cubecl/burn-fusion/burn-nn, which hooked burn's own ops; one copy of burn
//! from crates.io now does.
//!
//! Every entry point checks its switch first: on in wasm (WebGPU), natively only with the matching MOTIONII_* env var
//! (MOTIONII_QMM, MOTIONII_FMM, MOTIONII_LN, MOTIONII_ATTN, MOTIONII_RESCONV), so native CPU (ndarray) builds never
//! reach the extension. When a kernel declines at execution (layout, alignment), the op runs as burn's own ops.
#![allow(dead_code, clippy::too_many_arguments)]

#[cfg(feature = "wgpu")]
pub mod alias;
#[cfg(feature = "wgpu")]
pub mod attention_wgsl;
#[cfg(feature = "wgpu")]
pub mod conv1d_wgsl;
#[cfg(feature = "wgpu")]
pub mod fmm_wgsl;
#[cfg(feature = "wgpu")]
pub mod layernorm_wgsl;
#[cfg(feature = "wgpu")]
pub mod qmm_wgsl;

use burn::tensor::Tensor;

/// Flags for `linear_q`/`linear_f`.
pub const LIN_BIAS: u32 = 1;
pub const LIN_RELU: u32 = 2;

#[cfg(feature = "wgpu")]
pub use ext::MotionKernels;

#[cfg(feature = "wgpu")]
mod ext {
use super::*;
use burn::backend::backend_extension;
use burn::backend::tensor::{FloatTensor, QuantizedTensor};

#[backend_extension(Cube, Fusion)]
pub trait MotionKernels: burn::backend::Backend {
    /// `x [M, K] f32` x int8 block-quantized `w [K, N]` (+ `b [N]` with LIN_BIAS, relu with LIN_RELU); `b` is any
    /// tensor without LIN_BIAS.
    #[fusion(dtype = x, shape = { burn::tensor::Shape::from(vec![x[0], w[1]]) })]
    fn linear_q(x: FloatTensor<Self>, w: QuantizedTensor<Self>, b: FloatTensor<Self>, flags: u32) -> FloatTensor<Self>;

    /// As `linear_q` for an f32 (or f16) `w [K, N]`.
    #[fusion(dtype = x, shape = { burn::tensor::Shape::from(vec![x[0], w[1]]) })]
    fn linear_f(x: FloatTensor<Self>, w: FloatTensor<Self>, b: FloatTensor<Self>, flags: u32) -> FloatTensor<Self>;

    /// `a [B, M, K] f32` x `w [B', K, N] f32|f16` (batch broadcast) -> f32.
    #[fusion(dtype = a, shape = { burn::tensor::Shape::from(vec![a[0].max(w[0]), a[1], w[2]]) })]
    fn matmul3(a: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self>;

    /// LayerNorm over the last dim of `a` (`has_res`: of `a + r`); `beta` is read with `has_beta` only.
    #[fusion(dtype = a, shape = a)]
    fn layer_norm(a: FloatTensor<Self>, r: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, eps: f64,
        has_res: bool, has_beta: bool) -> FloatTensor<Self>;

    /// `softmax(q kᵗ * scale + bias) v`, `q [B, H, Sq, D]`, `k [B, H, Sk, D]`, `v [B, H, Sk, Dv]`; `bias` (broadcast to
    /// [B, H, Sq, Sk]) is read with `has_bias` only.
    #[fusion(dtype = q, shape = { burn::tensor::Shape::from(vec![q[0], q[1], q[2], v[3]]) })]
    fn attention(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, bias: FloatTensor<Self>, scale: f64,
        has_bias: bool) -> FloatTensor<Self>;

    /// The fused ResConv1D conv (`crate::resconv`); `r` is read only with flag 32.
    #[fusion(dtype = x, shape = { burn::tensor::Shape::from(vec![x[0], w[0], x[2]]) })]
    fn resconv(x: FloatTensor<Self>, w: FloatTensor<Self>, b: FloatTensor<Self>, m: FloatTensor<Self>, r: FloatTensor<Self>,
        dil: usize, pad: usize, flags: u32) -> FloatTensor<Self>;
}

mod cube {
    use super::*;
    use burn::backend::ops::{ActivationOps, FloatTensorOps, ModuleOps, QTensorOps};
    use burn::backend::TensorPrimitive;
    type B = burn_cubecl::CubeBackend;

    fn row(b: FloatTensor<B>) -> FloatTensor<B> {
        let n = b.meta.shape()[b.meta.num_dims() - 1];
        <B as FloatTensorOps<B>>::float_reshape(b, burn::tensor::Shape::from(vec![1, n]))
    }

    fn epilogue(mut y: FloatTensor<B>, b: FloatTensor<B>, flags: u32) -> FloatTensor<B> {
        if flags & LIN_BIAS != 0 {
            y = <B as FloatTensorOps<B>>::float_add(y, row(b));
        }
        if flags & LIN_RELU != 0 {
            y = <B as ActivationOps<B>>::relu(y);
        }
        y
    }

    impl MotionKernels for B {
        fn linear_q(x: FloatTensor<Self>, w: QuantizedTensor<Self>, b: FloatTensor<Self>, flags: u32) -> FloatTensor<Self> {
            if super::qmm_wgsl::wanted() {
                let bias = (flags & LIN_BIAS != 0).then_some(&b);
                if let Some(y) = super::qmm_wgsl::try_qmm_int8_bias_act(&x, &w, bias, flags & LIN_RELU != 0) {
                    return y;
                }
                // the relu epilogue off (A/B): bias in the final write, relu after
                if flags & LIN_RELU != 0 {
                    if let Some(y) = super::qmm_wgsl::try_qmm_int8_bias(&x, &w, bias) {
                        return <B as ActivationOps<B>>::relu(y);
                    }
                }
                // a bias the kernel can't bind (or the bias epilogue off): the matmul alone, then the bias and relu
                if let Some(y) = super::qmm_wgsl::try_qmm_int8(&x, &w) {
                    return epilogue(y, b, flags);
                }
            }
            let y = match <B as QTensorOps<B>>::q_matmul(TensorPrimitive::Float(x), TensorPrimitive::QFloat(w)) {
                TensorPrimitive::Float(y) => y,
                TensorPrimitive::QFloat(y) => <B as QTensorOps<B>>::dequantize(y, burn::tensor::FloatDType::F32),
            };
            epilogue(y, b, flags)
        }

        fn linear_f(x: FloatTensor<Self>, w: FloatTensor<Self>, b: FloatTensor<Self>, flags: u32) -> FloatTensor<Self> {
            if super::fmm_wgsl::wanted() {
                let ep = super::fmm_wgsl::Epilogue {
                    bias: (flags & LIN_BIAS != 0).then_some(&b),
                    clip: (flags & LIN_RELU != 0).then_some((0.0, f32::INFINITY)),
                    residual: None,
                };
                if let Some(y) = super::fmm_wgsl::try_mm_f32_ep(&x, &w, ep) {
                    return y;
                }
                if let Some(y) = fmm_plain(&x, &w) {
                    return epilogue(y, b, flags);
                }
            }
            epilogue(matmul_any(x, w), b, flags)
        }

        fn matmul3(a: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
            if super::fmm_wgsl::wanted() {
                if let Some(y) = fmm_plain(&a, &w) {
                    return y;
                }
            }
            matmul_any(a, w)
        }

        fn layer_norm(a: FloatTensor<Self>, r: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, eps: f64,
            has_res: bool, has_beta: bool) -> FloatTensor<Self> {
            let beta = has_beta.then_some(beta);
            if super::layernorm_wgsl::wanted() {
                if has_res {
                    if let Some((_, y)) = super::layernorm_wgsl::try_layer_norm_residual(&a, &r, &gamma, beta.as_ref(), eps) {
                        return y;
                    }
                } else if let Some(y) = super::layernorm_wgsl::try_layer_norm(&a, &gamma, beta.as_ref(), eps) {
                    return y;
                }
            }
            let x = if has_res { <B as FloatTensorOps<B>>::float_add(a, r) } else { a };
            <B as ModuleOps<B>>::layer_norm(x, gamma, beta, eps)
        }

        fn attention(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, bias: FloatTensor<Self>, scale: f64,
            has_bias: bool) -> FloatTensor<Self> {
            let bias = has_bias.then_some(bias);
            let options = burn::tensor::ops::AttentionModuleOptions { scale: Some(scale), softcap: None, is_causal: false };
            if super::attention_wgsl::wanted() {
                if let Some(y) = super::attention_wgsl::try_attention(&q, &k, &v, None, bias.as_ref(), &options) {
                    return y;
                }
            }
            <B as ModuleOps<B>>::attention(q, k, v, None, bias, options)
        }

        fn resconv(x: FloatTensor<Self>, w: FloatTensor<Self>, b: FloatTensor<Self>, m: FloatTensor<Self>, r: FloatTensor<Self>,
            dil: usize, pad: usize, flags: u32) -> FloatTensor<Self> {
            let res = flags & 32 != 0;
            if let Some(y) = super::conv1d_wgsl::try_resconv(&x, &w, &b, &m, res.then_some(&r), dil, pad, flags) {
                return y;
            }
            // declined at execution (layout, alignment): the same ops on the backend, unfused (counted)
            super::conv1d_wgsl::resconv_declined();
            use burn::tensor::ops::ConvOptions;
            let f32_ = burn::tensor::FloatDType::F32;
            let mut xi = x;
            if flags & crate::resconv::RELU_IN != 0 { xi = <B as ActivationOps<B>>::relu(xi); }
            if flags & crate::resconv::MASK_IN != 0 { xi = <B as FloatTensorOps<B>>::float_mul(xi, m.clone()); }
            let w = <B as FloatTensorOps<B>>::float_cast(w, f32_);
            let b = <B as FloatTensorOps<B>>::float_cast(b, f32_);
            let mut y = <B as ModuleOps<B>>::conv1d(xi, w, Some(b), ConvOptions::new([1], [pad], [dil], 1));
            if res { y = <B as FloatTensorOps<B>>::float_add(y, r); }
            for _ in 0..(flags >> 6) & 3 { y = <B as FloatTensorOps<B>>::float_mul(y, m.clone()); }
            y
        }
    }

    /// The WGSL f32 matmul (f16 `w` read directly) into a new contiguous f32 tensor, batch dims broadcast.
    fn fmm_plain(a: &FloatTensor<B>, w: &FloatTensor<B>) -> Option<FloatTensor<B>> {
        let (r, rw) = (a.meta.num_dims(), w.meta.num_dims());
        if r < 2 || r != rw {
            return None;
        }
        let (sa, sw) = (a.meta.shape(), w.meta.shape());
        let mut shape: Vec<usize> = (0..r - 2).map(|i| sa[i].max(sw[i])).collect();
        shape.push(sa[r - 2]);
        shape.push(sw[r - 1]);
        let out = burn_cubecl::ops::numeric::empty_device_contiguous_dtype(a.client.clone(), a.device.clone(),
            burn::tensor::Shape::from(shape), burn::tensor::DType::F32);
        super::fmm_wgsl::try_mm_f32(a, w, &out).map(|_| out)
    }

    /// burn's matmul, with an F16 operand cast to f32 first (burn's matmul wants one dtype)
    fn matmul_any(a: FloatTensor<B>, w: FloatTensor<B>) -> FloatTensor<B> {
        let f32_ = burn::tensor::FloatDType::F32;
        let a = if a.dtype != burn::tensor::DType::F32 { <B as FloatTensorOps<B>>::float_cast(a, f32_) } else { a };
        let w = if w.dtype != burn::tensor::DType::F32 { <B as FloatTensorOps<B>>::float_cast(w, f32_) } else { w };
        <B as FloatTensorOps<B>>::float_matmul(a, w)
    }
}

} // mod ext

#[cfg(not(feature = "wgpu"))]
pub use stub::*;

/// Without the wgpu feature (CPU builds): every kernel is off and the callers run burn's ops.
#[cfg(not(feature = "wgpu"))]
mod stub {
    use burn::tensor::Tensor;
    pub fn linear(_: &Tensor<2>, _: &Tensor<2>, _: Option<&Tensor<1>>, _: bool) -> Option<Tensor<2>> { None }
    pub fn matmul3(_: &Tensor<3>, _: &Tensor<3>) -> Option<Tensor<3>> { None }
    pub fn layer_norm<const D: usize>(_: &Tensor<D>, _: Option<&Tensor<D>>, _: &Tensor<1>, _: Option<&Tensor<1>>, _: f64) -> Option<Tensor<D>> { None }
    pub fn attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, mask: Option<Tensor<4, burn::tensor::Bool>>, bias: Option<Tensor<4>>,
        options: burn::tensor::ops::AttentionModuleOptions) -> Tensor<4> {
        burn::tensor::module::attention(q, k, v, mask, bias, options)
    }
}

#[cfg(feature = "wgpu")]
pub use entry::*;

/// The model code's entry points (wgpu builds).
#[cfg(feature = "wgpu")]
mod entry {
use super::*;
use super::ext::MotionKernels;

fn d(t: Tensor<2>) -> burn::backend::DispatchTensor { t.into_dispatch() }

/// `x [M, K]` through a Linear's weight `w [K, N]` (int8 or float), bias, relu; `None` when the kernels are off for
/// this weight kind (the caller runs burn's linear).
pub fn linear(x: &Tensor<2>, w: &Tensor<2>, b: Option<&Tensor<1>>, relu: bool) -> Option<Tensor<2>> {
    let quant = matches!(w.dtype(), burn::tensor::DType::QFloat(_));
    if !(if quant { qmm_wgsl::wanted() } else { fmm_wgsl::wanted() }) || x.dtype() != burn::tensor::DType::F32 {
        return None;
    }
    let flags = if b.is_some() { LIN_BIAS } else { 0 } | if relu { LIN_RELU } else { 0 };
    // without a bias the op ignores `b`: pass x (no new tensor)
    let bb = match b { Some(b) => b.clone().into_dispatch(), None => x.clone().into_dispatch() };
    type D = burn::backend::Dispatch;
    let y = if quant {
        <D as MotionKernels>::linear_q(d(x.clone()), w.clone().into_dispatch(), bb, flags)
    } else {
        <D as MotionKernels>::linear_f(d(x.clone()), d(w.clone()), bb, flags)
    };
    Some(Tensor::<2>::from_dispatch(y))
}

/// `a [B, M, K] @ w [B', K, N]` with an F16 `w` read directly; `None` when the f32 matmul kernel is off.
pub fn matmul3(a: &Tensor<3>, w: &Tensor<3>) -> Option<Tensor<3>> {
    if !fmm_wgsl::wanted() {
        return None;
    }
    let y = <burn::backend::Dispatch as MotionKernels>::matmul3(a.clone().into_dispatch(), w.clone().into_dispatch());
    Some(Tensor::<3>::from_dispatch(y))
}

/// LayerNorm of `a` (or of `a + r`) over the last dim; `None` when the kernel is off.
pub fn layer_norm<const D: usize>(a: &Tensor<D>, r: Option<&Tensor<D>>, gamma: &Tensor<1>, beta: Option<&Tensor<1>>,
    eps: f64) -> Option<Tensor<D>> {
    if !layernorm_wgsl::wanted() || a.dtype() != burn::tensor::DType::F32 {
        return None;
    }
    // ?resln=0 (A/B): the add as its own kernel, then the one-dispatch LayerNorm
    let (a, r) = match r {
        Some(r) if !layernorm_wgsl::residual() => (a.clone().add(r.clone()), None),
        r => (a.clone(), r.cloned()),
    };
    let has_res = r.is_some();
    let rr = r.unwrap_or_else(|| a.clone());
    let bb = beta.cloned().unwrap_or_else(|| gamma.clone());
    let y = <burn::backend::Dispatch as MotionKernels>::layer_norm(a.into_dispatch(), rr.into_dispatch(),
        gamma.clone().into_dispatch(), bb.into_dispatch(), eps, has_res, beta.is_some());
    Some(Tensor::<D>::from_dispatch(y))
}

/// burn::tensor::module::attention with the WGSL kernel (no mask, no softcap, not causal) when it's on.
pub fn attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, mask: Option<Tensor<4, burn::tensor::Bool>>, bias: Option<Tensor<4>>,
    options: burn::tensor::ops::AttentionModuleOptions) -> Tensor<4> {
    if attention_wgsl::wanted() && mask.is_none() && options.softcap.is_none() && !options.is_causal
        && q.dtype() == burn::tensor::DType::F32
    {
        let dh = q.dims()[3];
        let scale = options.scale.unwrap_or(1.0 / (dh as f64).sqrt());
        let has_bias = bias.is_some();
        let bb = bias.unwrap_or_else(|| q.clone());
        let y = <burn::backend::Dispatch as MotionKernels>::attention(q.into_dispatch(), k.into_dispatch(), v.into_dispatch(),
            bb.into_dispatch(), scale, has_bias);
        return Tensor::<4>::from_dispatch(y);
    }
    burn::tensor::module::attention(q, k, v, mask, bias, options)
}

/// The fused ResConv1D conv (`crate::resconv`).
pub(crate) fn resconv(x: Tensor<3>, w: Tensor<3>, b: Tensor<1>, m: Tensor<3>, r: Tensor<3>, dil: usize, pad: usize, flags: u32) -> Tensor<3> {
    let y = <burn::backend::Dispatch as MotionKernels>::resconv(x.into_dispatch(), w.into_dispatch(), b.into_dispatch(),
        m.into_dispatch(), r.into_dispatch(), dil, pad, flags);
    Tensor::<3>::from_dispatch(y)
}
} // mod entry
