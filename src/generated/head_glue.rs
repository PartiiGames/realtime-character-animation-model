// SPDX-License-Identifier: LicenseRef-NVIDIA-Open-Model-Agreement
// Glue between the CPU head, the n-table and the GPU part, written from the generated signatures.
// Written by realtime-character-animation-model's build.rs (regen feature) from the signatures burn-onnx generated.
// configuration: int8 Linear layout (LinearLayout::Col), CPU tail, CPU head, n-table, WebGPU ops (one_hot_dev, sort_dev, I32 indices, fused attention).
// Licensed by NVIDIA Corporation under the NVIDIA Open Model Agreement (see LICENSE and NOTICE): this file is a
// Derivative Work of the Model. It holds no weights: every parameter and constant tensor is loaded from the
// weight pack at runtime (only small scalar constants of the graph appear inline). Do not edit by hand.
pub(crate) const N_HEAD_UPLOADS: usize = 37;
pub(crate) fn forward_head(model: &Model, head: &crate::soma_head::Model, ntab: &crate::soma_ntab::Model, hdev: &Device, gdev: &Device, x: &HostIn) -> (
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
    ) {
    let h0 = Tensor::<3>::from_data(TensorData::new(x.global_root.clone(), [1, 8, 5]), hdev);
    let h1 = Tensor::<2, Int>::from_data(TensorData::new(x.has_global.clone(), [1, 8]), hdev);
    let h2 = Tensor::<3>::from_data(TensorData::new(x.local_root.clone(), [1, 8, 4]), hdev);
    let h3 = Tensor::<2, Int>::from_data(TensorData::new(x.has_local.clone(), [1, 8]), hdev);
    let h4 = Tensor::<3>::from_data(TensorData::new(x.poses.clone(), [1, 8, 267]), hdev);
    let h5 = Tensor::<2, Int>::from_data(TensorData::new(x.has_poses.clone(), [1, 8]), hdev);
    let h6 = Tensor::<2, Int>::from_data(TensorData::new(x.allowed.clone(), [1, 11]), hdev);
    let h = head.forward(h0, h1, h2, h3, h4, h5, h6);
    let c0 = h.0;
    let c1 = h.1;
    let c2 = h.2;
    let c3 = h.3;
    let c4 = h.4;
    let c5 = h.5;
    let c6 = h.6;
    let c7 = h.7;
    let c8 = h.8;
    let c9 = h.9;
    let c10 = h.10;
    let c11 = h.11;
    let c12 = h.12;
    let c13 = h.13;
    let c14 = h.14;
    let c15 = h.15;
    let c16 = h.16;
    let c17 = h.17;
    let c18 = h.18;
    let c19 = h.19;
    let c20 = h.20;
    let c21 = h.21;
    let c22 = h.22;
    let c23 = h.23;
    let c24 = h.24;
    let c25 = h.25;
    let c26 = h.26;
    let c27 = h.27;
    let c28 = h.28;
    let c29 = h.29;
    let c30 = h.30;
    let c31 = h.31;
    let c32 = h.32;
    let c33 = h.33;
    let c34 = h.34;
    let c35 = h.35;
    let c36 = h.36;
    let mask: Vec<bool> = c15.clone().into_data().to_vec::<bool>().unwrap();
    let valid: Vec<usize> = (0..11).filter(|&r| mask[r]).collect();
    let mut tf = vec![0f32; 12 * 816];
    let mut ti = vec![0i32; 12 * 2332];
    let mut done: Vec<Option<usize>> = vec![None; 12];
    for r in 0..12 {
        let src = if valid.contains(&r) { r } else { *valid.first().unwrap_or(&0) };
        if let Some(d) = done[src] { tf.copy_within(d * 816..(d + 1) * 816, r * 816); ti.copy_within(d * 2332..(d + 1) * 2332, r * 2332); continue; }
        let a = Tensor::<1, Int>::from_data(TensorData::new(vec![src as i32; 1], [1]), hdev);
        let o = ntab.forward(a, c16.clone(), c17.clone(), c18.clone(), c19.clone(), c20.clone(), c22.clone(), c23.clone(), c24.clone(), c25.clone(), c26.clone(), c27.clone(), c28.clone(), c32.clone(), c33.clone(), c34.clone());
        let v: Vec<_> = o.0.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 1);
        ti[r * 2332 + 0..r * 2332 + 0 + 1].copy_from_slice(&v);
        let v: Vec<_> = o.1.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 1);
        ti[r * 2332 + 1..r * 2332 + 1 + 1].copy_from_slice(&v);
        let v: Vec<_> = o.2.into_data().to_vec::<bool>().unwrap().into_iter().map(|v| v as i32).collect::<Vec<i32>>();
        assert_eq!(v.len(), 16);
        ti[r * 2332 + 2..r * 2332 + 2 + 16].copy_from_slice(&v);
        let v: Vec<_> = o.3.into_data().to_vec::<bool>().unwrap().into_iter().map(|v| v as i32).collect::<Vec<i32>>();
        assert_eq!(v.len(), 16);
        ti[r * 2332 + 18..r * 2332 + 18 + 16].copy_from_slice(&v);
        let v: Vec<_> = o.4.into_data().to_vec::<bool>().unwrap().into_iter().map(|v| v as i32).collect::<Vec<i32>>();
        assert_eq!(v.len(), 25);
        ti[r * 2332 + 34..r * 2332 + 34 + 25].copy_from_slice(&v);
        let v: Vec<_> = o.5.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 64);
        tf[r * 816 + 0..r * 816 + 0 + 64].copy_from_slice(&v);
        let v: Vec<_> = o.6.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 512);
        ti[r * 2332 + 59..r * 2332 + 59 + 512].copy_from_slice(&v);
        let v: Vec<_> = o.7.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 64);
        tf[r * 816 + 64..r * 816 + 64 + 64].copy_from_slice(&v);
        let v: Vec<_> = o.8.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 64);
        tf[r * 816 + 128..r * 816 + 128 + 64].copy_from_slice(&v);
        let v: Vec<_> = o.9.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 64);
        tf[r * 816 + 192..r * 816 + 192 + 64].copy_from_slice(&v);
        let v: Vec<_> = o.10.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 512);
        ti[r * 2332 + 571..r * 2332 + 571 + 512].copy_from_slice(&v);
        let v: Vec<_> = o.11.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 512);
        ti[r * 2332 + 1083..r * 2332 + 1083 + 512].copy_from_slice(&v);
        let v: Vec<_> = o.12.into_data().to_vec::<bool>().unwrap().into_iter().map(|v| v as i32).collect::<Vec<i32>>();
        assert_eq!(v.len(), 64);
        ti[r * 2332 + 1595..r * 2332 + 1595 + 64].copy_from_slice(&v);
        let v: Vec<_> = o.13.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 512);
        ti[r * 2332 + 1659..r * 2332 + 1659 + 512].copy_from_slice(&v);
        let v: Vec<_> = o.14.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 320);
        tf[r * 816 + 256..r * 816 + 256 + 320].copy_from_slice(&v);
        let v: Vec<_> = o.15.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 80);
        ti[r * 2332 + 2171..r * 2332 + 2171 + 80].copy_from_slice(&v);
        let v: Vec<_> = o.16.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 64);
        tf[r * 816 + 576..r * 816 + 576 + 64].copy_from_slice(&v);
        let v: Vec<_> = o.17.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 64);
        tf[r * 816 + 640..r * 816 + 640 + 64].copy_from_slice(&v);
        let v: Vec<_> = o.18.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 4);
        ti[r * 2332 + 2251..r * 2332 + 2251 + 4].copy_from_slice(&v);
        let v: Vec<_> = o.19.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 3);
        ti[r * 2332 + 2255..r * 2332 + 2255 + 3].copy_from_slice(&v);
        let v: Vec<_> = o.20.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 3);
        ti[r * 2332 + 2258..r * 2332 + 2258 + 3].copy_from_slice(&v);
        let v: Vec<_> = o.21.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 1);
        ti[r * 2332 + 2261..r * 2332 + 2261 + 1].copy_from_slice(&v);
        let v: Vec<_> = o.22.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 1);
        ti[r * 2332 + 2262..r * 2332 + 2262 + 1].copy_from_slice(&v);
        let v: Vec<_> = o.23.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 4);
        ti[r * 2332 + 2263..r * 2332 + 2263 + 4].copy_from_slice(&v);
        let v: Vec<_> = o.24.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 16);
        tf[r * 816 + 704..r * 816 + 704 + 16].copy_from_slice(&v);
        let v: Vec<_> = o.25.into_data().to_vec::<bool>().unwrap().into_iter().map(|v| v as i32).collect::<Vec<i32>>();
        assert_eq!(v.len(), 64);
        ti[r * 2332 + 2267..r * 2332 + 2267 + 64].copy_from_slice(&v);
        let v: Vec<_> = o.26.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 32);
        tf[r * 816 + 720..r * 816 + 720 + 32].copy_from_slice(&v);
        let v: Vec<_> = o.27.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 64);
        tf[r * 816 + 752..r * 816 + 752 + 64].copy_from_slice(&v);
        let v: Vec<_> = o.28.into_data().convert::<i32>().to_vec::<i32>().unwrap();
        assert_eq!(v.len(), 1);
        ti[r * 2332 + 2331..r * 2332 + 2331 + 1].copy_from_slice(&v);
        done[src] = Some(r);
    }
    let g37 = Tensor::<2>::from_data(TensorData::new(tf.clone(), [12, 816]), gdev);
    let g38 = Tensor::<2, Int>::from_data(TensorData::new(ti.clone(), [12, 2332]), gdev);
    let g0 = Tensor::<2,Int>::from_data(c0.into_data(), gdev);
    let g1 = Tensor::<3>::from_data(c1.into_data(), gdev);
    let g2 = Tensor::<3>::from_data(c2.into_data(), gdev);
    let g3 = Tensor::<3>::from_data(c3.into_data(), gdev);
    let g4 = Tensor::<3>::from_data(c4.into_data(), gdev);
    let g5 = Tensor::<3>::from_data(c5.into_data(), gdev);
    let g6 = Tensor::<1>::from_data(c6.into_data(), gdev);
    let g7 = Tensor::<3>::from_data(c7.into_data(), gdev);
    let g8 = Tensor::<3>::from_data(c8.into_data(), gdev);
    let g9 = Tensor::<3>::from_data(c9.into_data(), gdev);
    let g10 = Tensor::<3>::from_data(c10.into_data(), gdev);
    let g11 = Tensor::<3>::from_data(c11.into_data(), gdev);
    let g12 = Tensor::<3>::from_data(c12.into_data(), gdev);
    let g13 = Tensor::<3>::from_data(c13.into_data(), gdev);
    let g14 = Tensor::<3,Bool>::from_data(c14.into_data(), gdev);
    let g15 = Tensor::<2,Bool>::from_data(c15.into_data(), gdev);
    let g16 = Tensor::<2,Int>::from_data(c16.into_data(), gdev);
    let g17 = Tensor::<2,Int>::from_data(c17.into_data(), gdev);
    let g18 = Tensor::<2,Int>::from_data(c18.into_data(), gdev);
    let g19 = Tensor::<2,Int>::from_data(c19.into_data(), gdev);
    let g20 = Tensor::<2,Int>::from_data(c20.into_data(), gdev);
    let g21 = Tensor::<3>::from_data(c21.into_data(), gdev);
    let g22 = Tensor::<3>::from_data(c22.into_data(), gdev);
    let g23 = Tensor::<3>::from_data(c23.into_data(), gdev);
    let g24 = Tensor::<2,Int>::from_data(c24.into_data(), gdev);
    let g25 = Tensor::<2,Int>::from_data(c25.into_data(), gdev);
    let g26 = Tensor::<2,Int>::from_data(c26.into_data(), gdev);
    let g27 = Tensor::<2,Int>::from_data(c27.into_data(), gdev);
    let g28 = Tensor::<2,Int>::from_data(c28.into_data(), gdev);
    let g29 = Tensor::<3>::from_data(c29.into_data(), gdev);
    let g30 = Tensor::<3>::from_data(c30.into_data(), gdev);
    let g31 = Tensor::<3>::from_data(c31.into_data(), gdev);
    let g32 = Tensor::<3>::from_data(c32.into_data(), gdev);
    let g33 = Tensor::<3>::from_data(c33.into_data(), gdev);
    let g34 = Tensor::<3>::from_data(c34.into_data(), gdev);
    let g35 = Tensor::<3>::from_data(c35.into_data(), gdev);
    let g36 = Tensor::<3>::from_data(c36.into_data(), gdev);
    model.forward(g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, g17, g18, g19, g20, g21, g22, g23, g24, g25, g26, g27, g28, g29, g30, g31, g32, g33, g34, g35, g36, g37, g38)
}
