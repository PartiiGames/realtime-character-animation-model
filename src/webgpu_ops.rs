// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
//! Replacements for generated ops that cannot run on WebGPU (wasm):
//! - burn's `one_hot_fill` reads the indices back to the CPU (`to_data`, a blocking sync that panics on
//!   wasm) and scatters with i64 indices (WebGPU has no i64). `one_hot_dev` stays on the device: it
//!   compares the indices against an `arange` and turns the mask into values, in the indices' own int dtype.
//!
//! The generator (build.rs, `regen`) swapped `.one_hot_fill(` for `.one_hot_dev(` in the generated model, and I64 index dtypes for
//! I32, when building for wasm or with MOTIONII_WEBGPU_OPS=1 (to check the same code natively).
use burn::tensor::{Int, Tensor};

pub trait OneHotDev<const D: usize> {
    /// One-hot along the last axis: out[..., c] = on if index == c (negative indices count from the end), else off.
    fn one_hot_dev<const D2: usize>(self, num_classes: usize, on_value: f32, off_value: f32, axis: i64) -> Tensor<D2, Int>;
}

impl<const D: usize> OneHotDev<D> for Tensor<D, Int> {
    fn one_hot_dev<const D2: usize>(self, n: usize, on_value: f32, off_value: f32, axis: i64) -> Tensor<D2, Int> {
        assert!(D2 == D + 1, "one_hot_dev: output rank must be input rank + 1");
        assert!(axis == -1 || axis == D as i64, "one_hot_dev: only the last axis is supported (got {axis})");
        let device = self.device();
        let dtype = self.dtype();
        let dims = self.dims();
        let mut out = [1usize; D2];
        out[..D].copy_from_slice(&dims);
        out[D] = n;
        // negative indices count from the end (ONNX OneHot)
        let neg = self.clone().lower_elem(0);
        let idx = self.clone().mask_where(neg, self.add_scalar(n as i64));
        let idx: Tensor<D2, Int> = idx.unsqueeze_dim::<D2>(D).expand(out);
        let mut ar = [1usize; D2];
        ar[D] = n;
        let classes = Tensor::<1, Int>::arange(0..n as i64, (&device, dtype)).reshape(ar).expand(out);
        let mask = idx.equal(classes).int();
        let (on, off) = (on_value as i64, off_value as i64);
        assert!(on as f32 == on_value && off as f32 == off_value, "one_hot_dev: on/off values must be integers");
        if (on, off) == (1, 0) { mask } else { mask.mul_scalar(on - off).add_scalar(off) }
    }
}

/// Load-time cast of integer parameters (e.g. ScatterND index initializers, stored as i64 in the pack) to
/// `target` (I32 for WebGPU), so no i64 tensor is ever created on the device. Float tensors pass through.
#[derive(Debug, Clone)]
pub struct IntCastAdapter { pub target: burn::tensor::DType }

impl IntCastAdapter {
    pub fn to(target: burn::tensor::DType) -> Self { Self { target } }
}

impl burn_store::ModuleAdapter for IntCastAdapter {
    fn adapt(&self, tensor: burn_store::burn_pack::Tensor, _ctx: burn_store::ModuleContext<'_>) -> burn_store::burn_pack::Tensor {
        if !tensor.dtype.is_int() || tensor.dtype == self.target {
            return tensor;
        }
        let (name, shape, target) = (tensor.name.clone(), tensor.shape.clone(), self.target);
        burn_store::bridge::map_data(tensor, name, target, shape, move |d| d.convert_dtype(target))
    }

    fn clone_box(&self) -> Box<dyn burn_store::ModuleAdapter> { Box::new(self.clone()) }
}

/// The load adapter for WebGPU: widen floats to F32 (FloatCastAdapter only widens) and cast ints to I32.
pub fn webgpu_load_adapter() -> burn_store::ChainAdapter { webgpu_load_adapter_with(false) }

/// As `webgpu_load_adapter`, but `keep_conv_f16` leaves the Conv1d weights stored F16 as F16 on the device (the VQ
/// tokenizer's 42 convs: 46 MB as F16, ~92 MB widened). `ConvAnyDType::forward_any` casts each one to the input's
/// dtype at use, so only one layer's F32 copy exists at a time (in the memory pool). Exact: the pack's values are
/// already F16. Needs F16 on the device (WebGPU "shader-f16").
pub fn webgpu_load_adapter_with(keep_conv_f16: bool) -> burn_store::ChainAdapter {
    use burn_store::ModuleAdapter;
    LoadFloatAdapter { keep_conv_f16 }.chain(IntCastAdapter::to(burn::tensor::DType::I32))
}

/// MOTIONII_CONV_F16=1: keep Conv1d weights F16 (native golden runs; the browser decides from the adapter's features).
pub fn conv_f16_env() -> bool { std::env::var("MOTIONII_CONV_F16").as_deref() == Ok("1") }

fn is_conv_weight(name: &str) -> bool {
    name.ends_with(".weight") && name.rsplit('.').nth(1).is_some_and(|m| m.starts_with("conv"))
}

#[derive(Clone, Debug)]
pub struct LoadFloatAdapter { pub keep_conv_f16: bool }

impl burn_store::ModuleAdapter for LoadFloatAdapter {
    fn adapt(&self, tensor: burn_store::burn_pack::Tensor, _ctx: burn_store::ModuleContext<'_>) -> burn_store::burn_pack::Tensor {
        use burn::tensor::DType;
        if !tensor.dtype.is_float() || tensor.dtype == DType::F32 { return tensor; }
        if self.keep_conv_f16 && tensor.dtype == DType::F16 && is_conv_weight(&tensor.name) { return tensor; }
        let (name, shape) = (tensor.name.clone(), tensor.shape.clone());
        burn_store::bridge::map_data(tensor, name, DType::F32, shape, |d| d.convert_dtype(DType::F32))
    }

    fn clone_box(&self) -> Box<dyn burn_store::ModuleAdapter> { Box::new(self.clone()) }
}

/// Conv1d forward that accepts a weight stored in another float dtype (F16): the weight (and bias) are cast to the
/// input's dtype at use. build.rs routes every generated `self.conv1dN.forward(` here. Padding: the graph uses only
/// Valid and Explicit (PaddingConfig1d's own helper is crate-private).
pub trait ConvAnyDType {
    fn forward_any(&self, input: Tensor<3>) -> Tensor<3>;
}

static CONV_DIRECT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// The backend's conv1d takes the weights in their own dtype (Motionii's WGSL conv reads F16 weights directly and
/// casts itself when it declines a layer): `forward_any` then passes them through instead of casting per call.
pub fn set_conv_direct(on: bool) {
    CONV_DIRECT.store(on, core::sync::atomic::Ordering::Relaxed);
}

impl ConvAnyDType for burn::nn::conv::Conv1d {
    fn forward_any(&self, input: Tensor<3>) -> Tensor<3> {
        use burn::nn::PaddingConfig1d;
        use burn::tensor::ops::ConvOptions;
        let (l, r) = match &self.padding {
            PaddingConfig1d::Valid => (0, 0),
            PaddingConfig1d::Explicit(l, r) => (*l, *r),
            other => panic!("forward_any: padding {other:?} not handled"),
        };
        let dt = input.dtype();
        let direct = CONV_DIRECT.load(core::sync::atomic::Ordering::Relaxed);
        let w = self.weight.val();
        let b = self.bias.as_ref().map(|b| { let b = b.val(); if b.dtype() == dt { b } else { b.cast(dt) } });
        if direct && w.dtype() != dt && self.groups == 1 && self.stride == 1 {
            // F16 weights as a matmul (burn's fusion rejects a conv with mixed dtypes; the WGSL matmul reads F16
            // directly): columns [b, c_in*k, t_out] of the padded input, shifted by
            // j*dilation for each tap j, then out = (cols^T @ W^T)^T
            let [bsz, ci, t] = input.dims();
            let [co, _, k] = w.dims();
            let dil = self.dilation;
            let dev = input.device();
            let x = if l + r > 0 {
                let mut parts = Vec::new();
                if l > 0 { parts.push(Tensor::<3>::zeros([bsz, ci, l], &dev)); }
                parts.push(input);
                if r > 0 { parts.push(Tensor::<3>::zeros([bsz, ci, r], &dev)); }
                Tensor::cat(parts, 2)
            } else { input };
            let tout = t + l + r - dil * (k - 1);
            let cols = if k == 1 { x.narrow(2, 0, tout) } else {
                let taps: Vec<Tensor<3>> = (0..k).map(|j| x.clone().narrow(2, j * dil, tout)).collect();
                Tensor::stack::<4>(taps, 2).reshape([bsz, ci * k, tout])
            };
            let (lhs, rhs) = (cols.swap_dims(1, 2), w.reshape([1, co, ci * k]).swap_dims(1, 2));
            // the WGSL f32 matmul reads the F16 weights (crate::kernels); burn's matmul wants one dtype
            let y = crate::kernels::matmul3(&lhs, &rhs).unwrap_or_else(|| lhs.matmul(rhs.cast(dt))).swap_dims(1, 2);
            return match b { Some(b) => y + b.reshape([1, co, 1]), None => y };
        }
        let w = if w.dtype() == dt { w } else { w.cast(dt) };
        burn::tensor::module::conv1d(input, w, b, ConvOptions::new_with_padding([self.stride], [(l, r)], [self.dilation], self.groups))
    }
}

/// On-device replacement for `sort_with_indices` on a [batch, n] float tensor along dim 1, ascending.
/// burn's wgpu backend has no GPU sort: it reads the tensor back synchronously, which panics on wasm.
/// The graph's one TopK (largest = 0, k = n = 80) only needs this. O(n^2) compares, fine for small n.
/// Stable: equal values keep their original order (ONNX TopK picks the lower index first).
pub trait SortDev {
    fn sort_with_indices_dev(self, dim: usize) -> (Tensor<2>, Tensor<2, Int>);
}

impl SortDev for Tensor<2> {
    fn sort_with_indices_dev(self, dim: usize) -> (Tensor<2>, Tensor<2, Int>) {
        assert_eq!(dim, 1, "sort_with_indices_dev: only the last dim of a 2-D tensor");
        let [b, n] = self.dims();
        let device = self.device();
        let shape = [b, n, n];
        // [b, i, j]: value of element i, value of element j
        let vi: Tensor<3> = self.clone().unsqueeze_dim::<3>(2).expand(shape);
        let vj: Tensor<3> = self.clone().unsqueeze_dim::<3>(1).expand(shape);
        let ar = Tensor::<1, Int>::arange(0..n as i64, (&device, burn::tensor::DType::I32));
        let ii: Tensor<3, Int> = ar.clone().reshape([1, n, 1]).expand(shape);
        let jj: Tensor<3, Int> = ar.reshape([1, 1, n]).expand(shape);
        // j comes before i if v_j < v_i, or v_j == v_i and j < i
        let before = vj.clone().lower(vi.clone()).int() + vj.equal(vi).int() * jj.clone().lower(ii.clone()).int();
        let rank: Tensor<3, Int> = before.sum_dim(2); // [b, i, 1]: position of element i in the sorted order
        // indices[r] = the i whose rank is r
        let hit = rank.expand(shape).equal(jj).int(); // [b, i, r]
        let indices: Tensor<2, Int> = (hit * ii).sum_dim(1).reshape([b, n]);
        let values = self.gather(1, indices.clone());
        (values, indices)
    }
}
