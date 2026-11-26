// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
// `ColLinear` and `PLayerNorm` follow burn-nn 0.22.1's `Linear` and `LayerNorm` (MIT OR Apache-2.0, Copyright (c)
// 2022 Nathaniel Simard & Burn contributors): same parameters and record names, so burnpacks made for burn's modules
// load unchanged.
//! The generated GPU model's Linear and LayerNorm modules (the generator imports these under burn's names).
//!
//! - [`ColLinear`]: burn's `Linear`, whose `LinearLayout::Col` mappers call `device.sync()` (a blocking wait that
//!   panics in single-threaded wasm) around a lazy transpose; here they only transpose. Its forward runs the WGSL
//!   int8/f32 matmul with the bias (and, from `forward_relu`, the relu) in the final write when the kernels are on
//!   (crate::kernels), burn's `linear` otherwise.
//! - [`PLayerNorm`]: burn's `LayerNorm`; `forward` and `forward_add` (`LayerNorm(a + b)`, one dispatch) run the WGSL
//!   kernel when it's on, burn's layer_norm otherwise.
use burn::module::{Module, Param};
use burn::nn::{Initializer, LinearLayout};
use burn::tensor::{Device, Tensor};

/// Builder with burn's `LinearConfig` API (the generated code calls `new`, `with_bias`, `with_layout`, `init`).
#[derive(Debug, Clone)]
pub struct ColLinearConfig {
    pub d_input: usize,
    pub d_output: usize,
    pub bias: bool,
    pub layout: LinearLayout,
}

impl ColLinearConfig {
    pub fn new(d_input: usize, d_output: usize) -> Self {
        Self { d_input, d_output, bias: true, layout: LinearLayout::Row }
    }
    pub fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }
    pub fn with_layout(mut self, layout: LinearLayout) -> Self {
        self.layout = layout;
        self
    }
    pub fn init(&self, device: &Device) -> ColLinear {
        let init = Initializer::KaimingUniform { gain: 1.0 / 3.0f64.sqrt(), fan_out_only: false };
        let weight = match self.layout {
            LinearLayout::Row => init.init_with([self.d_input, self.d_output], Some(self.d_input), Some(self.d_output), device),
            // stored [d_output, d_input]; the module sees the transposed view [d_input, d_output]
            LinearLayout::Col => init
                .init_with([self.d_output, self.d_input], Some(self.d_output), Some(self.d_input), device)
                .save_mapper(|t: Tensor<2>| t.transpose())
                .load_mapper(|t: Tensor<2>| t.transpose())
                .init_mapper(|t: Tensor<2>| t.transpose()),
        };
        let bias = self.bias.then(|| init.init_with([self.d_output], Some(self.d_input), Some(self.d_output), device));
        ColLinear { weight, bias }
    }
}

/// burn's `Linear` (`O = I W + b`, `weight [d_input, d_output]`), without the blocking syncs.
#[derive(Module, Debug)]
pub struct ColLinear {
    pub weight: Param<Tensor<2>>,
    pub bias: Option<Param<Tensor<1>>>,
}

impl ColLinear {
    pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        self.run(input, false)
    }

    /// `relu(forward(input))`, the relu in the matmul's final write when the kernel runs.
    pub fn forward_relu<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        self.run(input, true)
    }

    fn run<const D: usize>(&self, input: Tensor<D>, relu: bool) -> Tensor<D> {
        let w = self.weight.val();
        let b = self.bias.as_ref().map(|b| b.val());
        // the kernels take [rows, d_input]: leading dims are flattened (a transposed input is copied contiguous by
        // the reshape, as the forks' q_matmul hook did); 26 of the generated model's Linears get a [1, T, d] input
        if D >= 2 {
            let s = input.dims();
            let rows: usize = s[..D - 1].iter().product();
            let x: Tensor<2> = input.clone().reshape([rows, s[D - 1]]);
            if let Some(y) = crate::kernels::linear(&x, &w, b.as_ref(), relu) {
                let mut o = s;
                o[D - 1] = y.dims()[1];
                return y.reshape(o);
            }
        }
        let y = burn::tensor::module::linear(input, w, b);
        if relu { burn::tensor::activation::relu(y) } else { y }
    }
}

/// Builder with burn's `LayerNormConfig` API.
#[derive(Debug, Clone)]
pub struct PLayerNormConfig {
    pub d_model: usize,
    pub epsilon: f64,
    pub bias: bool,
}

impl PLayerNormConfig {
    pub fn new(d_model: usize) -> Self {
        Self { d_model, epsilon: 1e-5, bias: true }
    }
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }
    pub fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }
    pub fn init(&self, device: &Device) -> PLayerNorm {
        let gamma = Initializer::Ones.init([self.d_model], device);
        let beta = self.bias.then(|| Initializer::Zeros.init([self.d_model], device));
        PLayerNorm { gamma, beta, epsilon: self.epsilon }
    }
}

/// burn's `LayerNorm` over the last dim (f32 models: no widening needed).
#[derive(Module, Debug)]
pub struct PLayerNorm {
    pub gamma: Param<Tensor<1>>,
    pub beta: Option<Param<Tensor<1>>>,
    pub epsilon: f64,
}

impl PLayerNorm {
    pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        self.run(input, None)
    }

    /// `forward(a + b)`, the add in the same kernel when it runs.
    pub fn forward_add<const D: usize>(&self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        self.run(a, Some(b))
    }

    fn run<const D: usize>(&self, a: Tensor<D>, r: Option<Tensor<D>>) -> Tensor<D> {
        let gamma = self.gamma.val();
        let beta = self.beta.as_ref().map(|b| b.val());
        if let Some(y) = crate::kernels::layer_norm(&a, r.as_ref(), &gamma, beta.as_ref(), self.epsilon) {
            return y;
        }
        let x = match r { Some(r) => a.add(r), None => a };
        burn::tensor::module::layer_norm(x, gamma, beta, self.epsilon)
    }
}
