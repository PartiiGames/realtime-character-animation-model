// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
//! The VQ decoder's ResConv1D blocks as two fused convs each (docs/DISPATCH-CENSUS.md, decoder fusion). build.rs
//! (`fuse_resblocks`) rewrites every block of the generated code
//!   c1 = conv_a(relu(a) * m);  y = ((conv_b(relu(c1) * m) + a) * m) * m
//! (with the 0/1 frame mask m) into `resconv(conv_a, a, m, None, 0)` and `resconv(conv_b, c1, m, Some(a), 2)`.
//! With the kernel on (wasm; natively MOTIONII_RESCONV=1 on wgpu), each is one WGSL dispatch
//! (crate::kernels::conv1d_wgsl::try_resconv) instead of burn's pack copy + conv + fused elementwise. Otherwise, and
//! whenever the kernel declines, the same ops run unfused in the same order, so the native ndarray golden checks
//! the rewrite.
use burn::tensor::Tensor;

static ON: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Runtime switch (A/B: `?resconv=0`); on by default.
pub fn set_enabled(on: bool) {
    ON.store(on, core::sync::atomic::Ordering::Relaxed);
}

fn wanted() -> bool {
    ON.load(core::sync::atomic::Ordering::Relaxed)
        && (cfg!(target_family = "wasm") || std::env::var("MOTIONII_RESCONV").as_deref() == Ok("1"))
}

/// Flags (as conv1d_wgsl::try_resconv): relu on the input, mask on the input, the residual, n output masks.
pub(crate) const RELU_IN: u32 = 8;
pub(crate) const MASK_IN: u32 = 16;

/// `conv(relu(x) * m)`, then `+ res` when given, then `* m` `nmask` times.
pub fn resconv(conv: &burn::nn::conv::Conv1d, x: Tensor<3>, m: Tensor<3>, res: Option<Tensor<3>>, nmask: u32) -> Tensor<3> {
    #[cfg(feature = "wgpu")]
    if wanted() {
        if let Some(y) = ext::try_fused(conv, &x, &m, res.as_ref(), nmask) {
            return y;
        }
    }
    let _ = wanted;
    use crate::webgpu_ops::ConvAnyDType;
    let xi = burn::tensor::activation::relu(x).mul(m.clone());
    let mut y = conv.forward_any(xi);
    if let Some(r) = res {
        y = y.add(r);
    }
    for _ in 0..nmask {
        y = y.mul(m.clone());
    }
    y
}

#[cfg(feature = "wgpu")]
mod ext {
    use super::{MASK_IN, RELU_IN};
    use burn::tensor::Tensor;

    /// `None` when the layer doesn't fit (stride, groups, padding, no bias, dtypes): the caller runs the ops.
    pub(super) fn try_fused(conv: &burn::nn::conv::Conv1d, x: &Tensor<3>, m: &Tensor<3>, res: Option<&Tensor<3>>, nmask: u32) -> Option<Tensor<3>> {
        use burn::nn::PaddingConfig1d;
        let (l, r) = match &conv.padding { PaddingConfig1d::Valid => (0, 0), PaddingConfig1d::Explicit(l, r) => (*l, *r), _ => return None };
        let w = conv.weight.val();
        let [_, _, k] = w.dims();
        let b = conv.bias.as_ref()?.val();
        if conv.stride != 1 || conv.groups != 1 || l != r || conv.dilation * (k - 1) != l + r || nmask > 3
            || x.dtype() != burn::tensor::DType::F32 || m.dtype() != burn::tensor::DType::F32 {
            return None;
        }
        let flags = RELU_IN | MASK_IN | if res.is_some() { 32 } else { 0 } | nmask << 6;
        let rr = res.cloned().unwrap_or_else(|| m.clone());
        Some(crate::kernels::resconv(x.clone(), w, b, m.clone(), rr, conv.dilation, l, flags))
    }
}
