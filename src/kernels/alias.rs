// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
// Moved here from Partii's burn-cubecl fork (vendor/burn-cubecl/src/kernel): launched on upstream burn-cubecl's
// public API (template::SourceKernel, CubeTensor, cubecl's client) through crate::kernels::ext.
//! Binding aliasing for the hand-written WGSL kernels.
//!
//! Every storage binding in those kernels is `read_write`: cubecl's pool can put an input and the output in one GPU
//! buffer, and read + read_write on one buffer is a usage conflict (native wgpu, and the spec). But Dawn (Chrome)
//! also rejects a dispatch in which two *writable* bindings cover overlapping ranges of one buffer ("Writable storage
//! buffer binding aliasing"), and then the device is poisoned. Metal/WebKit and native wgpu don't check that, so it
//! only shows in Chrome. Overlaps come from views of one tensor bound twice (q/k/v sliced from one QKV output, a
//! residual that is the conv's own input) and from binding a real input again in an unused slot.
//!
//! So: an input overlapping an earlier binding gets a copy of its own ([own]), an unused slot gets a small scratch
//! buffer ([scratch]), and [clear] is checked on the final bindings right before each launch (a kernel declines,
//! counted in [stats], rather than launch an overlap). kernel-check fails if any decline or copy is unexpected.
use burn_cubecl::{ops::numeric::empty_device_contiguous_dtype, tensor::CubeTensor};
use burn_backend::{DType, Shape};
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
use burn_cubecl::cubecl::server::Handle;

static COPIES: AtomicU64 = AtomicU64::new(0);
static DECLINES: AtomicU64 = AtomicU64::new(0);

fn span(h: &Handle) -> (u64, u64) {
    let s = h.offset_start.unwrap_or(0);
    (s, s + h.size_in_used())
}

/// Whether two bindings cover overlapping bytes of one allocation.
pub fn overlap(a: &Handle, b: &Handle) -> bool {
    if a.memory.descriptor().id != b.memory.descriptor().id {
        return false;
    }
    let ((a0, a1), (b0, b1)) = (span(a), span(b));
    a0 < b1 && b0 < a1
}

/// `t`, or a copy of it in its own allocation when it overlaps any of `earlier` (one dispatch).
pub(crate) fn own(t: &CubeTensor, earlier: &[&CubeTensor]) -> CubeTensor {
    if earlier.iter().any(|e| overlap(&e.handle, &t.handle)) {
        COPIES.fetch_add(1, Relaxed);
        t.copy()
    } else {
        t.clone()
    }
}

/// A 64-float buffer of its own for a binding the kernel never reads (no bias, no residual, no mask).
pub(crate) fn scratch(like: &CubeTensor) -> Handle {
    empty_device_contiguous_dtype(like.client.clone(), like.device.clone(), Shape::from(vec![64]), DType::F32).handle
}

/// True when no two of a launch's bindings overlap; otherwise counts a decline (the caller runs burn's path).
pub(crate) fn clear(hs: &[&Handle]) -> bool {
    for i in 1..hs.len() {
        for j in 0..i {
            if overlap(hs[i], hs[j]) {
                DECLINES.fetch_add(1, Relaxed);
                return false;
            }
        }
    }
    true
}

/// (inputs copied to break an overlap, launches declined for one) so far.
pub fn stats() -> (u64, u64) {
    (COPIES.load(Relaxed), DECLINES.load(Relaxed))
}
