// SPDX-License-Identifier: LicenseRef-NVIDIA-Open-Model-Agreement
// Glue between the GPU part and the CPU tail, written from the two generated signatures.
// Written by realtime-character-animation-model's build.rs (regen feature) from the signatures burn-onnx generated.
// configuration: int8 Linear layout (LinearLayout::Col), CPU tail, CPU head, n-table, WebGPU ops (one_hot_dev, sort_dev, I32 indices, fused attention).
// Licensed by NVIDIA Corporation under the NVIDIA Open Model Agreement (see LICENSE and NOTICE): this file is a
// Derivative Work of the Model. It holds no weights: every parameter and constant tensor is loaded from the
// weight pack at runtime (only small scalar constants of the graph appear inline). Do not edit by hand.
pub(crate) const N_TAIL_INPUTS: usize = 10;
pub(crate) fn pack(o: (
        Tensor<3>,
        Tensor<3>,
        Tensor<2, Int>,
        Tensor<2>,
        Tensor<2>,
        Tensor<1>,
        Tensor<1>,
        Tensor<3>,
        Tensor<3>,
        Tensor<2>,
        Tensor<1, Int>,
    )) -> (Tensor<1>, Vec<Vec<usize>>) {
    let mut parts: Vec<Tensor<1>> = Vec::with_capacity(11);
    let mut shapes = Vec::with_capacity(11);
    shapes.push(o.0.dims().to_vec());
    parts.push(o.0.reshape([-1]));
    shapes.push(o.1.dims().to_vec());
    parts.push(o.1.reshape([-1]));
    shapes.push(o.2.dims().to_vec());
    parts.push(o.2.float().reshape([-1]));
    shapes.push(o.3.dims().to_vec());
    parts.push(o.3.reshape([-1]));
    shapes.push(o.4.dims().to_vec());
    parts.push(o.4.reshape([-1]));
    shapes.push(o.5.dims().to_vec());
    parts.push(o.5.reshape([-1]));
    shapes.push(o.6.dims().to_vec());
    parts.push(o.6.reshape([-1]));
    shapes.push(o.7.dims().to_vec());
    parts.push(o.7.reshape([-1]));
    shapes.push(o.8.dims().to_vec());
    parts.push(o.8.reshape([-1]));
    shapes.push(o.9.dims().to_vec());
    parts.push(o.9.reshape([-1]));
    shapes.push(o.10.dims().to_vec());
    parts.push(o.10.float().reshape([-1]));
    (Tensor::cat(parts, 0), shapes)
}
pub(crate) fn run_tail(tail: &crate::soma_tail::Model, flat: &[f32], shapes: &[Vec<usize>], dev: &Device) -> (Vec<f32>, i64) {
    let mut at = 0usize;
    let mut take = |s: &Vec<usize>| -> Vec<f32> { let k: usize = s.iter().product(); let v = flat[at..at + k].to_vec(); at += k; v };
    let a0 = Tensor::<3>::from_data(TensorData::new(take(&shapes[0]), shapes[0].clone()), dev);
    let a1 = Tensor::<3>::from_data(TensorData::new(take(&shapes[1]), shapes[1].clone()), dev);
    let a2 = Tensor::<2, Int>::from_data(TensorData::new(take(&shapes[2]).into_iter().map(|x| x as i32).collect::<Vec<i32>>(), shapes[2].clone()), dev);
    let a3 = Tensor::<2>::from_data(TensorData::new(take(&shapes[3]), shapes[3].clone()), dev);
    let a4 = Tensor::<2>::from_data(TensorData::new(take(&shapes[4]), shapes[4].clone()), dev);
    let a5 = Tensor::<1>::from_data(TensorData::new(take(&shapes[5]), shapes[5].clone()), dev);
    let a6 = Tensor::<1>::from_data(TensorData::new(take(&shapes[6]), shapes[6].clone()), dev);
    let a7 = Tensor::<3>::from_data(TensorData::new(take(&shapes[7]), shapes[7].clone()), dev);
    let a8 = Tensor::<3>::from_data(TensorData::new(take(&shapes[8]), shapes[8].clone()), dev);
    let a9 = Tensor::<2>::from_data(TensorData::new(take(&shapes[9]), shapes[9].clone()), dev);
    let ntok = take(&shapes[10])[0] as i64;
    let pred = tail.forward(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9);
    (pred.into_data().convert::<f32>().to_vec::<f32>().expect("tail output"), ntok)
}
