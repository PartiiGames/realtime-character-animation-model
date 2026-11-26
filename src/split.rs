// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
//! One generate call: the model's forward, then reading the result back. The model is split
//! (Partii's tools/split_onnx.py): a CPU head (the glue that reads only the inputs) and an n-table run on the CPU
//! (burn ndarray) before upload, the GPU part ends at the decoder's last conv and its outputs come back in ONE
//! readback, and the CPU tail (root integration, rotations, output assembly) finishes on the CPU. A `regen` build of
//! another configuration (no head, no tail) keeps the same API.
//!
//! Weights: the GPU part's parameters come from the int8 pack (renamed by [`pack_remapper`]); the CPU parts'
//! constants come from the pack's aux shard (tensor names `aux.tail.*`, `aux.head.*`, `aux.ntab.*`; [`Tail::load_aux`]).
//! Nothing is compiled in.
#[allow(unused_imports)]
use burn::tensor::{Bool, Device, Int, IntDType, Tensor, TensorData};

use crate::soma_n1::Model;

#[cfg(all(motionii_tail, motionii_regen))]
include!(concat!(env!("OUT_DIR"), "/model/split_glue.rs"));
#[cfg(all(motionii_head, motionii_regen))]
include!(concat!(env!("OUT_DIR"), "/model/head_glue.rs"));
#[cfg(all(motionii_tail, not(motionii_regen)))]
include!("generated/split_glue.rs");
#[cfg(all(motionii_head, not(motionii_regen)))]
include!("generated/head_glue.rs");

/// One generation's inputs, on the host (the graph's 7 inputs, batch 1; shapes [1,8,5], [1,8], [1,8,4], [1,8],
/// [1,8,267], [1,8], [1,11]). `forward_host` takes these, so a build with the CPU head can run it before upload.
pub struct HostIn {
    pub global_root: Vec<f32>,
    pub has_global: Vec<i32>,
    pub local_root: Vec<f32>,
    pub has_local: Vec<i32>,
    pub poses: Vec<f32>,
    pub has_poses: Vec<i32>,
    pub allowed: Vec<i32>,
}

/// The forward from host inputs: with the CPU head (`motionii_head`), head on the CPU, its outputs uploaded, then the
/// GPU part; otherwise the inputs are uploaded as they are and `forward` runs.
pub fn forward_host(model: &Model, tail: &Tail, dev: &Device, x: HostIn) -> Pending {
    #[cfg(motionii_head)]
    {
        #[cfg(not(motionii_ntab))]
        let o = forward_head(model, &tail.head, &tail.dev, dev, &x);
        #[cfg(motionii_ntab)]
        let o = forward_head(model, &tail.head, &tail.ntab, &tail.dev, dev, &x);
        let (flat, shapes) = pack(o);
        Pending { flat, shapes }
    }
    #[cfg(not(motionii_head))]
    {
        let _ = tail;
        let f3 = |v: Vec<f32>, c: usize| Tensor::<3>::from_data(TensorData::new(v, [1, 8, c]), dev);
        let i2 = |v: Vec<i32>| { let n = v.len(); Tensor::<2, Int>::from_data(TensorData::new(v, [1, n]), dev) };
        forward(model, f3(x.global_root, 5), i2(x.has_global), f3(x.local_root, 4), i2(x.has_local), f3(x.poses, 267),
                i2(x.has_poses), i2(x.allowed))
    }
}

/// Result of a read: pred_global_motions (flat, [1, 64, 366]), the predicted token count, and the CPU tail's time
/// in ms (0 without the tail; measured with the caller's clock: wasm has no `Instant`).
pub struct Output {
    pub motion: Vec<f32>,
    pub tokens: i64,
    pub tail_ms: f64,
}

/// What [`Tail::load_aux`] placed: tensors applied to the CPU parts, and tensors in the shard (CPU parts' + fills).
#[derive(Debug, Clone, Copy)]
pub struct AuxLoad {
    pub applied: u32,
    pub tensors: u32,
}

fn s(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

// ---- with the CPU tail ----

/// The CPU tail (empty without `cputail`).
#[cfg(motionii_tail)]
pub struct Tail {
    model: crate::soma_tail::Model,
    dev: Device,
    #[cfg(motionii_head)]
    head: crate::soma_head::Model,
    #[cfg(motionii_ntab)]
    ntab: crate::soma_ntab::Model,
}

/// What a forward leaves on the device, waiting to be read back.
#[cfg(motionii_tail)]
pub struct Pending {
    flat: Tensor<1>,
    shapes: Vec<Vec<usize>>,
}

#[cfg(motionii_tail)]
impl Tail {
    /// Whether this build runs the tail on the CPU.
    pub const ON: bool = true;

    /// The CPU parts with empty parameters: load the pack's aux shard into them ([`Tail::load_aux`]) before the first
    /// generation.
    pub fn new() -> Self {
        let mut dev = Device::from(burn::backend::ndarray::NdArrayDevice::default());
        // the graph is int32 throughout (as the GPU device). Natively the main device may be this same ndarray
        // device, already configured (I32) by the caller: that is fine.
        if let Err(e) = dev.configure(IntDType::I32) {
            let m = format!("{e:?}");
            assert!(m.contains("AlreadyInitialized"), "configure the CPU tail device: {m}");
        }
        let model = crate::soma_tail::Model::new(&dev);
        #[cfg(motionii_head)]
        let head = crate::soma_head::Model::new(&dev);
        #[cfg(motionii_ntab)]
        let ntab = crate::soma_ntab::Model::new(&dev);
        Tail { model, dev, #[cfg(motionii_head)] head, #[cfg(motionii_ntab)] ntab }
    }

    /// Load the CPU parts' constants from the pack's aux shard (a burnpack with tensors named `aux.tail.<name>`,
    /// `aux.head.<name>`, `aux.ntab.<name>`; `aux.fill.<name>` tensors are the GPU part's and are left for the caller).
    /// Every CPU part must be complete afterwards.
    pub fn load_aux(&mut self, bytes: &[u8]) -> Result<AuxLoad, String> {
        let mut out = AuxLoad { applied: 0, tensors: 0 };
        let r = load_prefixed(&mut self.model, bytes, "tail")?;
        out.tensors = (r.applied.len() + r.unused.len()) as u32;
        out.applied += r.applied.len() as u32;
        #[cfg(motionii_head)]
        { out.applied += load_prefixed(&mut self.head, bytes, "head")?.applied.len() as u32; }
        #[cfg(motionii_ntab)]
        { out.applied += load_prefixed(&mut self.ntab, bytes, "ntab")?.applied.len() as u32; }
        Ok(out)
    }

    /// As `load_aux`, for one part from its own burnpack with the generated names (internal: a `regen` build's
    /// OUT_DIR soma_tail.bpk / soma_head.bpk / soma_ntab.bpk). `part`: "tail", "head" or "ntab".
    #[doc(hidden)]
    pub fn load_part(&mut self, part: &str, bytes: &[u8]) -> Result<u32, String> {
        match part {
            "tail" => load_plain(&mut self.model, bytes),
            #[cfg(motionii_head)]
            "head" => load_plain(&mut self.head, bytes),
            #[cfg(motionii_ntab)]
            "ntab" => load_plain(&mut self.ntab, bytes),
            p => Err(format!("load_part: no CPU part {p} in this build")),
        }
    }
}

/// The CPU parts' names in an aux shard: `aux.<part>.<generated name>`.
pub const AUX_PREFIX: &str = "aux.";

#[cfg(motionii_tail)]
fn load_prefixed<M: burn_store::ModuleSnapshot>(m: &mut M, bytes: &[u8], part: &str) -> Result<burn_store::ApplyResult, String> {
    use burn_store::BurnpackStore;
    let re = format!("^aux\\.{part}\\.");
    let mut store = BurnpackStore::from_bytes(Some(burn::tensor::Bytes::from_bytes_vec(bytes.to_vec())))
        .allow_partial(true)
        .remap(burn_store::KeyRemapper::new().add_pattern(&re, "").map_err(s)?);
    let r = m.load_from(&mut store).map_err(s)?;
    if !r.errors.is_empty() { return Err(format!("aux {part}: {} errors, first {:?}", r.errors.len(), r.errors[0])); }
    if !r.missing.is_empty() { return Err(format!("aux {part}: {} tensors missing, first {:?}", r.missing.len(), r.missing[0])); }
    Ok(r)
}

#[cfg(motionii_tail)]
fn load_plain<M: burn_store::ModuleSnapshot>(m: &mut M, bytes: &[u8]) -> Result<u32, String> {
    if bytes.is_empty() { return Ok(0); }
    let mut store = burn_store::BurnpackStore::from_bytes(Some(burn::tensor::Bytes::from_bytes_vec(bytes.to_vec())));
    let r = m.load_from(&mut store).map_err(s)?;
    if !r.errors.is_empty() || !r.missing.is_empty() { return Err(format!("load: {} errors, {} missing", r.errors.len(), r.missing.len())); }
    Ok(r.applied.len() as u32)
}

/// The model's forward (inputs in the ONNX graph's order). GPU work is queued, not waited for.
#[cfg(all(motionii_tail, not(motionii_head)))]
#[allow(clippy::too_many_arguments)]
pub fn forward(model: &Model, global_root: Tensor<3>, has_global: Tensor<2, Int>, local_root: Tensor<3>,
               has_local: Tensor<2, Int>, poses: Tensor<3>, has_poses: Tensor<2, Int>, allowed: Tensor<2, Int>) -> Pending {
    let (flat, shapes) = pack(model.forward(global_root, has_global, local_root, has_local, poses, has_poses, allowed));
    Pending { flat, shapes }
}

#[cfg(motionii_tail)]
impl Pending {
    /// Read back (async: WebGPU in the browser) and run the CPU tail.
    pub async fn read(self, tail: &Tail, now: impl Fn() -> f64) -> Result<Output, String> {
        let flat = self.flat.into_data_async().await.map_err(s)?.convert::<f32>().to_vec::<f32>().map_err(s)?;
        Ok(Self::finish(&flat, &self.shapes, tail, now))
    }

    /// As `read`, blocking (native tools and tests).
    pub fn read_blocking(self, tail: &Tail, now: impl Fn() -> f64) -> Result<Output, String> {
        let flat = self.flat.into_data().convert::<f32>().to_vec::<f32>().map_err(s)?;
        Ok(Self::finish(&flat, &self.shapes, tail, now))
    }

    fn finish(flat: &[f32], shapes: &[Vec<usize>], tail: &Tail, now: impl Fn() -> f64) -> Output {
        debug_assert_eq!(shapes.len(), N_TAIL_INPUTS + 1);
        let t = now();
        let (motion, tokens) = run_tail(&tail.model, flat, shapes, &tail.dev);
        Output { motion, tokens, tail_ms: now() - t }
    }
}

// ---- without (the plain model) ----

#[cfg(not(motionii_tail))]
pub struct Tail {}

#[cfg(not(motionii_tail))]
pub struct Pending {
    pred: Tensor<3>,
    ntok: Tensor<1, Int>,
}

#[cfg(not(motionii_tail))]
impl Tail {
    pub const ON: bool = false;

    pub fn new() -> Self {
        Tail {}
    }

    /// No CPU parts in this build: nothing to load.
    pub fn load_aux(&mut self, _bytes: &[u8]) -> Result<AuxLoad, String> {
        Ok(AuxLoad { applied: 0, tensors: 0 })
    }

    #[doc(hidden)]
    pub fn load_part(&mut self, part: &str, _bytes: &[u8]) -> Result<u32, String> {
        Err(format!("load_part: no CPU part {part} in this build"))
    }
}

#[cfg(not(motionii_tail))]
#[allow(clippy::too_many_arguments)]
pub fn forward(model: &Model, global_root: Tensor<3>, has_global: Tensor<2, Int>, local_root: Tensor<3>,
               has_local: Tensor<2, Int>, poses: Tensor<3>, has_poses: Tensor<2, Int>, allowed: Tensor<2, Int>) -> Pending {
    let (pred, ntok) = model.forward(global_root, has_global, local_root, has_local, poses, has_poses, allowed);
    Pending { pred, ntok }
}

#[cfg(not(motionii_tail))]
impl Pending {
    pub async fn read(self, _tail: &Tail, _now: impl Fn() -> f64) -> Result<Output, String> {
        let motion = self.pred.into_data_async().await.map_err(s)?.convert::<f32>().to_vec::<f32>().map_err(s)?;
        let n = self.ntok.into_data_async().await.map_err(s)?.convert::<i64>().to_vec::<i64>().map_err(s)?;
        Ok(Output { motion, tokens: n[0], tail_ms: 0.0 })
    }

    pub fn read_blocking(self, _tail: &Tail, _now: impl Fn() -> f64) -> Result<Output, String> {
        let motion = self.pred.into_data().convert::<f32>().to_vec::<f32>().map_err(s)?;
        let n = self.ntok.into_data().convert::<i64>().to_vec::<i64>().map_err(s)?;
        Ok(Output { motion, tokens: n[0], tail_ms: 0.0 })
    }
}

/// Loads the int8 pack (made for the whole model) into the split model's GPU part: burn-onnx regroups modules
/// into submodules by position and renumbers some constants when the graph is cut, so tensors are renamed by the
/// table tools/pack_remap.py wrote (pack_remap.txt; "from to" module prefixes; the tail's go to cputail_unused.*).
/// Two steps (every rename to "~T~<to>", then the marker dropped) so no name is renamed twice. Empty without the tail.
pub fn pack_remapper() -> burn_store::KeyRemapper {
    #[allow(unused_mut)]
    let mut r = burn_store::KeyRemapper::new();
    #[cfg(motionii_tail)]
    {
        for l in REMAP.lines().filter(|l| !l.trim().is_empty()) {
            let (from, to) = l.split_once(' ').expect("pack_remap.txt: \"from to\"");
            // "(\\.|$)": a Linear's tensors are "<prefix>.weight", a constant is the bare "<prefix>"
            r = r.add_pattern(format!("^{}(\\.|$)", from.replace('.', "\\.")), format!("~T~{to}${{1}}")).expect("remap pattern");
        }
        r = r.add_pattern("^~T~", "").expect("remap pattern");
    }
    r
}

#[cfg(all(motionii_tail, not(motionii_head)))]
const REMAP: &str = include_str!("../pack_remap.txt");
/// The CPU-head build's table (tools/pack_remap.py on the head split's GPU part; the head's constants are unused too)
#[cfg(all(motionii_head, not(motionii_ntab)))]
const REMAP: &str = include_str!("../pack_remap_head.txt");
/// The n-table build's table (the n-table's constants are unused too)
#[cfg(motionii_ntab)]
const REMAP: &str = include_str!("../pack_remap_ntab.txt");

/// How many pack tensors the split model leaves unused (the tail's, per pack_remap.txt); 0 without the tail. A load
/// must end with exactly this many unused: a wrong rename would show as one more unused and one GPU slot empty.
#[cfg(motionii_tail)]
pub fn pack_unused_expected() -> u32 {
    REMAP.lines().filter(|l| l.contains(" cputail_unused.")).count() as u32
}

#[cfg(not(motionii_tail))]
pub fn pack_unused_expected() -> u32 {
    0
}

impl Default for Tail {
    fn default() -> Self {
        Self::new()
    }
}
