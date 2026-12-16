//! The CUDA backend's fusion pass: recognising runs of graph nodes that one
//! fused kernel can compute, and launching it.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/fusion.cu` and `fusion.cuh` at
//! v1.1.1 (`1579b0254`), where upstream moved the fusion code out of
//! `ggml-cuda.cu`: the matmul fusion predicates, the rope/norm/cache
//! matchers, the top-k MoE and MoE weighted-reduction matchers,
//! `ggml_cuda_can_fuse`, the Inkling 2 chains, `ggml_cuda_try_fuse` and
//! `ggml_cuda_fusion_add_alloc_deps`. The C++ overloads of `ggml_can_fuse`,
//! `ggml_can_fuse_subgraph` and `ggml_check_edges` from
//! `llama.cpp/ggml/src/ggml-impl.h` live in `graph.zig`.
//!
//! The C's `std::initializer_list<ggml_op>` arguments are slices here.

const std = @import("std");
const ggml = @import("../module.zig");

fn node(cgraph: *const ggml.impl.CGraph, i: c_int) *ggml.impl.ggml_c.ggml_tensor {
    return cgraph.nodes[@intCast(i)].?;
}

fn src(t: *const ggml.impl.ggml_c.ggml_tensor, i: usize) *ggml.impl.ggml_c.ggml_tensor {
    return ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, t.src[i]);
}

/// Ports `ggml_cuda_mm_weight_scale_fusable` (fusion.cu:26 @1579b0254): the
/// weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or
/// per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf).
fn mmWeightScaleFusable(mm: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const s = ggml.impl.getSrcScale(mm, 0) orelse return false;
    const w = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, mm.src[0]);
    return s.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(s) and
        ggml.types.ggml_nelements(s) == (if (mm.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID) w.ne[2] else 1) and
        (w.type == ggml.impl.ggml_c.GGML_TYPE_NVFP4 or w.type == ggml.impl.ggml_c.GGML_TYPE_F8_E4M3);
}

/// Ports `ggml_cuda_should_fuse_mul_mat` (fusion.cu:33 @1579b0254).
pub fn shouldFuseMulMat(ffn_up: *const ggml.impl.ggml_c.ggml_tensor, ffn_gate: *const ggml.impl.ggml_c.ggml_tensor, glu: *const ggml.impl.ggml_c.ggml_tensor, ffn_up_bias: ?*const ggml.impl.ggml_c.ggml_tensor, ffn_gate_bias: ?*const ggml.impl.ggml_c.ggml_tensor) bool {
    const has_bias = ffn_up_bias != null or ffn_gate_bias != null;

    if (has_bias and (ffn_up_bias == null or ffn_gate_bias == null)) return false;

    const is_mul_mat = ffn_up.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT and ffn_gate.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT and glu.op == ggml.impl.ggml_c.GGML_OP_GLU;
    const is_mul_mat_id = ffn_up.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID and ffn_gate.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID and glu.op == ggml.impl.ggml_c.GGML_OP_GLU;

    if (!is_mul_mat and !is_mul_mat_id) return false;

    if (ggml.impl.getSrcScale(ffn_up, 0) != null or ggml.impl.getSrcScale(ffn_gate, 0) != null) {
        if (!mmWeightScaleFusable(ffn_up) or !mmWeightScaleFusable(ffn_gate)) return false;
    }

    const expected_bias_op: ggml.impl.ggml_c.enum_ggml_op = if (is_mul_mat) ggml.impl.ggml_c.GGML_OP_ADD else ggml.impl.ggml_c.GGML_OP_ADD_ID;
    const ffn_up_out: *const ggml.impl.ggml_c.ggml_tensor = if (has_bias) ffn_up_bias.? else ffn_up;
    const ffn_gate_out: *const ggml.impl.ggml_c.ggml_tensor = if (has_bias) ffn_gate_bias.? else ffn_gate;

    if (glu.src[0] != ffn_gate_out or glu.src[1] != ffn_up_out) return false;

    if (has_bias) {
        const ub = ffn_up_bias.?;
        const gb = ffn_gate_bias.?;
        if (ub.op != expected_bias_op or gb.op != expected_bias_op) return false;

        if (expected_bias_op == ggml.impl.ggml_c.GGML_OP_ADD) {
            const up_has_mul = ub.src[0] == ffn_up or ub.src[1] == ffn_up;
            const gate_has_mul = gb.src[0] == ffn_gate or gb.src[1] == ffn_gate;
            if (!up_has_mul or !gate_has_mul) return false;
        } else { // GGML_OP_ADD_ID
            if (ub.src[0] != ffn_up or gb.src[0] != ffn_gate) return false;
            if (ub.src[2] != ffn_up.src[2] or gb.src[2] != ffn_gate.src[2]) return false;
        }
    }

    const up0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, ffn_up.src[0]);
    const gate0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, ffn_gate.src[0]);
    if (up0.type != gate0.type or !ggml.types.ggml_are_same_shape(up0, gate0) or !ggml.types.ggml_are_same_stride(up0, gate0)) return false;

    if (ffn_up.src[1] != ffn_gate.src[1]) return false;

    if (is_mul_mat_id and ffn_up.src[2] != ffn_gate.src[2]) return false;

    const glu_op = ggml.types.ggml_get_glu_op(glu);
    if (glu_op != ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU and glu_op != ggml.impl.ggml_c.GGML_GLU_OP_GEGLU and glu_op != ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU_OAI and
        glu_op != ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU_CLAMP) return false;

    // swapped
    if (ggml.impl.getOpParamsI32(glu, 1) != 0) return false;

    return true;
}

/// Ports `ggml_cuda_should_fuse_mul_mat_vec_f` (fusion.cu:114 @1579b0254).
/// An `F8_E4M3` weight qualifies, and the gate's weight, when
/// given, must take MMVF too.
fn shouldFuseMulMatVecF(tensor: *const ggml.impl.ggml_c.ggml_tensor, gate: ?*const ggml.impl.ggml_c.ggml_tensor) bool {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, tensor.src[0]);
    const src1 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, tensor.src[1]);
    const dst = tensor;

    const is_mul_mat_id = tensor.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID;

    var use_mul_mat_vec_f = (src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16 or
        src0.type == ggml.impl.ggml_c.GGML_TYPE_F8_E4M3) and
        (src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16) and dst.type == ggml.impl.ggml_c.GGML_TYPE_F32;

    const x = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].cc;
    const warp_size = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].warp_size;
    const ne11: i64 = if (is_mul_mat_id) src1.ne[2] else src1.ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const mul_mat_id_rule = is_mul_mat_id and src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f and ggml.cuda.mmvf.shouldUseMmvf(src0, src1.type, x, warp_size, ne11, mul_mat_id_rule);

    if (gate) |g| {
        if (!ggml.cuda.mmvf.shouldUseMmvf(ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, g.src[0]), src1.type, x, warp_size, ne11, mul_mat_id_rule)) return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT and dst.ne[1] != 1) return false;
    if (tensor.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID and dst.ne[2] != 1) return false;

    return use_mul_mat_vec_f;
}

/// Ports `ggml_cuda_should_fuse_mul_mat_vec_q` (fusion.cu:151 @1579b0254).
/// It asks `ggml_cuda_should_use_mmvq` for the batch limit.
pub fn shouldFuseMulMatVecQ(tensor: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, tensor.src[0]);
    const src1 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, tensor.src[1]);
    const dst = tensor;

    const bad_padding_clear = ggml.backend.ggml_backend_buffer_get_usage(src0.buffer) == ggml.impl.ggml_c.GGML_BACKEND_BUFFER_USAGE_COMPUTE and
        ggml.types.ggml_nbytes(src0) != ggml.backend.ggml_backend_buffer_get_alloc_size(src0.buffer, src0) and src0.view_src != null;

    const x = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].cc;
    const use_mul_mat_vec_q = ggml.cuda.mmvq.shouldUseMmvq(src0.type, x, src1.ne[1]) and !bad_padding_clear and
        (src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16) and dst.type == ggml.impl.ggml_c.GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (x < ggml.cuda.common.cc.volta) return false;
    //we only support fusion for ncols_dst = 1
    if (tensor.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT and dst.ne[1] != 1) return false;
    if (tensor.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID and dst.ne[2] > ggml.cuda.mmvq.getMmidMaxBatch(src0.type, x)) return false;

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID and ggml.cuda.mmq_few.shouldUseMmqFew(src0, src1, tensor.src[2], tensor, x)) return false;

    return use_mul_mat_vec_q;
}

/// Ports `ggml_cuda_mul_mat_q_fusion_matches` (fusion.cu:239 @1579b0254):
/// whether gate/up/GLU has a fused MMQ kernel at all. Buffer-
/// and batch-size independent, so `graph_optimize` produces the same graph
/// topology for every ubatch size. `up` may be any node here, so its sources
/// are not read until its op says they exist. `up` may be a
/// `MUL_MAT_ID` too (the MoE gate/up/GLU), and both matmuls must ask one
/// `src1` precision.
fn mulMatQFusionMatches(up: *const ggml.impl.ggml_c.ggml_tensor, gate: *const ggml.impl.ggml_c.ggml_tensor, glu: *const ggml.impl.ggml_c.ggml_tensor, device: c_int) bool {
    if (up.op != ggml.impl.ggml_c.GGML_OP_MUL_MAT and up.op != ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID) return false;

    const x_up = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, up.src[0]);
    const y = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, up.src[1]);

    if (!ggml.cuda.mmq.fusionSupported(x_up.type) or (y.type != ggml.impl.ggml_c.GGML_TYPE_F32 and y.type != ggml.impl.ggml_c.GGML_TYPE_BF16)) return false;

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml.cuda.mmq.needsFallback(x_up.ne[1])) return false;

    if (!shouldFuseMulMat(up, gate, glu, null, null)) return false;

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml.ops.ggml_prec_get_src(up, 1) != ggml.ops.ggml_prec_get_src(gate, 1)) return false;

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml.types.ggml_get_glu_op(glu) == ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU_OAI and (ggml.impl.getOpParamsF32(glu, 2) != 1.702 or ggml.impl.getOpParamsF32(glu, 3) != 7.0)) return false;

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return ggml.cuda.common.turingMmaAvailable(ggml.cuda.common.info().devices[@intCast(device)].cc);
}

/// The C's `bad_padding_clear` lambda in `ggml_cuda_should_fuse_mul_mat_q`:
/// the padding of a compute-buffer weight that is a view cannot be cleared,
/// see `ggml_cuda_mul_mat`.
fn badPaddingClear(x: *const ggml.impl.ggml_c.ggml_tensor) bool {
    return ggml.backend.ggml_backend_buffer_get_usage(x.buffer) == ggml.impl.ggml_c.GGML_BACKEND_BUFFER_USAGE_COMPUTE and
        ggml.types.ggml_nbytes(x) != ggml.backend.ggml_backend_buffer_get_alloc_size(x.buffer, x) and x.view_src != null;
}

/// Ports `ggml_cuda_should_fuse_mul_mat_q` (fusion.cu:271 @1579b0254):
/// `mulMatQFusionMatches` and the checks that depend on the
/// buffers and the batch. For `MUL_MAT_ID` the kernel choice is
/// `ggml_cuda_mul_mat_id`'s, with the nominal tiles of all experts. A `MUL_MAT` that few-row MMQ takes is not fused.
fn shouldFuseMulMatQ(up: *const ggml.impl.ggml_c.ggml_tensor, gate: *const ggml.impl.ggml_c.ggml_tensor, glu: *const ggml.impl.ggml_c.ggml_tensor) bool {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml.impl.getOpParamsI32(up, 1) != ggml.impl.ggml_c.GGML_HINT_NONE or ggml.impl.getOpParamsI32(gate, 1) != ggml.impl.ggml_c.GGML_HINT_NONE) return false;

    const device = ggml.cuda.common.getDevice();
    if (!mulMatQFusionMatches(up, gate, glu, device) or badPaddingClear(ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, up.src[0])) or badPaddingClear(ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, gate.src[0]))) return false;

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const x_up = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, up.src[0]);
    const y = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, up.src[1]);
    const x = ggml.cuda.common.info().devices[@intCast(device)].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const is_id = up.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID;
    const ncols: i64 = if (is_id) y.ne[2] else y.ne[1];
    const nchannels: i64 = if (is_id) x_up.ne[2] else y.ne[2] * y.ne[3];
    const use_mmvq = if (is_id) ncols <= ggml.cuda.mmvq.getMmidMaxBatch(x_up.type, x) else ggml.cuda.mmvq.shouldUseMmvq(x_up.type, x, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id and ggml.cuda.mmq_few.shouldUseMmqFew(x_up, y, null, up, x)) return false;
    if (use_mmvq or !ggml.cuda.mmq.shouldUseMmq(x_up.type, x, ncols, if (is_id) x_up.ne[2] else 0)) return false;

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml.cuda.mmq.fusionIsEfficient(x_up.type, ggml.ops.ggml_prec_get_src(up, 1), x_up.ne[1], ncols, nchannels, device);
}

/// `ggml_can_fuse_subgraph` and `ggml_check_edges` live in `graph.zig`,
/// which the Vulkan host layer shares.
/// Ports `ggml_cuda_should_fuse_rope_set_rows` (fusion.cu:309 @1579b0254).
fn shouldFuseRopeSetRows(rope_t: *const ggml.impl.ggml_c.ggml_tensor, view: *const ggml.impl.ggml_c.ggml_tensor, set_rows: *const ggml.impl.ggml_c.ggml_tensor) bool {
    if (rope_t.op != ggml.impl.ggml_c.GGML_OP_ROPE or view.op != ggml.impl.ggml_c.GGML_OP_VIEW or set_rows.op != ggml.impl.ggml_c.GGML_OP_SET_ROWS) return false;
    // ne3 not tested
    if (src(rope_t, 0).ne[3] != 1) return false;
    if (set_rows.type != ggml.impl.ggml_c.GGML_TYPE_F32 and set_rows.type != ggml.impl.ggml_c.GGML_TYPE_F16 and set_rows.type != ggml.impl.ggml_c.GGML_TYPE_BF16) return false;
    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (if (rope_t.type == ggml.impl.ggml_c.GGML_TYPE_BF16) set_rows.type == ggml.impl.ggml_c.GGML_TYPE_F32 else set_rows.type == ggml.impl.ggml_c.GGML_TYPE_BF16) return false;
    if (src(set_rows, 1).type != ggml.impl.ggml_c.GGML_TYPE_I64) return false;
    // The view should flatten two dims of rope into one dim
    if (!ggml.types.ggml_is_contiguous(view) or view.ne[0] != rope_t.ne[0] * rope_t.ne[1]) return false;
    // Only norm/neox/multi shaders have the fusion code
    const mode = rope_t.op_params[2];
    if (mode != ggml.impl.ggml_c.GGML_ROPE_TYPE_NORMAL and mode != ggml.impl.ggml_c.GGML_ROPE_TYPE_NEOX and
        mode != ggml.impl.ggml_c.GGML_ROPE_TYPE_MROPE and mode != ggml.impl.ggml_c.GGML_ROPE_TYPE_IMROPE) return false;
    return true;
}

/// Ports `ggml_cuda_should_fuse_rms_norm_mul_rope` (fusion.cu:349 @1579b0254).
fn shouldFuseRmsNormMulRope(rms_norm: *const ggml.impl.ggml_c.ggml_tensor, mul: *const ggml.impl.ggml_c.ggml_tensor, rope_t: *const ggml.impl.ggml_c.ggml_tensor) bool {
    if (rms_norm.op != ggml.impl.ggml_c.GGML_OP_RMS_NORM or mul.op != ggml.impl.ggml_c.GGML_OP_MUL or rope_t.op != ggml.impl.ggml_c.GGML_OP_ROPE) return false;

    const F32 = ggml.impl.ggml_c.GGML_TYPE_F32;
    if (src(rms_norm, 0).type != F32 or rms_norm.type != F32 or
        src(mul, 0).type != F32 or src(mul, 1).type != F32 or
        mul.type != F32 or rope_t.type != F32) return false;

    if (rope_t.src[0] != mul) return false;

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul.src[1] and !ggml.types.ggml_are_same_shape(src(mul, 0), rms_norm)) return false;

    if (!ggml.types.ggml_are_same_shape(rms_norm, mul)) return false;

    //rms_norm kernel assumes contiguous rows
    if (!ggml.types.ggml_is_contiguous_rows(src(rms_norm, 0)) or
        !ggml.types.ggml_is_contiguous_rows(src(mul, 0)) or !ggml.types.ggml_is_contiguous_rows(src(mul, 1))) return false;

    const mode = rope_t.op_params[2];
    if (mode != ggml.impl.ggml_c.GGML_ROPE_TYPE_NORMAL and mode != ggml.impl.ggml_c.GGML_ROPE_TYPE_NEOX and
        mode != ggml.impl.ggml_c.GGML_ROPE_TYPE_MROPE and mode != ggml.impl.ggml_c.GGML_ROPE_TYPE_IMROPE) return false;

    if ((mode & ggml.impl.ggml_c.GGML_ROPE_TYPE_MROPE) != 0) {
        const sections: [4]i32 = rope_t.op_params[11..15].*;
        const sect_dims = sections[0] +% sections[1] +% sections[2] +% sections[3];
        if ((sections[0] <= 0 and sections[1] <= 0 and sections[2] <= 0) or sect_dims <= 0) return false;
    }

    const n_dims = rope_t.op_params[1];
    if (@rem(n_dims, 2) != 0 or @rem(src(rope_t, 0).ne[0], 2) != 0) return false;

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const n_offs = rope_t.op_params[15];
    if (n_offs != 0) return false;

    return true;
}

/// Ports `ggml_cuda_try_gdn_cache_fusion` (fusion.cu:412 @1579b0254):
/// match gated_delta_net + the strided cpy that scatters its state
/// snapshots into the cache, so the kernel can write them and skip the cpy.
fn tryGdnCacheFusion(cgraph: *const ggml.impl.CGraph, node_idx: c_int, fused_state_cpy: *ggml.cuda.gated_delta_net.FusedCache) c_int {
    const gdn = node(cgraph, node_idx);
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn.op != ggml.impl.ggml_c.GGML_OP_GATED_DELTA_NET or gdn.type != ggml.impl.ggml_c.GGML_TYPE_F32 or (gdn.flags & ggml.impl.ggml_c.GGML_TENSOR_FLAG_OUTPUT) != 0) return 0;

    const src_v = src(gdn, 2);
    const S_v = src_v.ne[0];
    const H = src_v.ne[1];
    const n_tokens = src_v.ne[2];
    const n_seqs = src_v.ne[3];
    const D = S_v * S_v * H;
    const K: i64 = ggml.impl.getOpParamsI32(gdn, 0); // snapshot slot count
    const n_written = @min(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const tail_off = ggml.types.ggml_row_size(ggml.impl.ggml_c.GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    var cpy: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    var skip: c_int = 0;
    var j = node_idx + 1;
    while (j < cgraph.n_nodes and cpy == null) : (j += 1) {
        const n = node(cgraph, j);
        if (ggml.cuda.common.isViewOrNoop(n)) continue;
        if (n.op != ggml.impl.ggml_c.GGML_OP_CPY or (n.flags & ggml.impl.ggml_c.GGML_TENSOR_FLAG_OUTPUT) != 0) return 0;
        cpy = n;
        skip = j - node_idx;
    }
    const cp = cpy orelse return 0;

    const s = src(cp, 0); // view of the gdn snapshot tail
    const d = src(cp, 1); // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (s.op != ggml.impl.ggml_c.GGML_OP_VIEW or s.view_src != gdn or s.view_offs != tail_off or !ggml.types.ggml_is_contiguous(s)) return 0;

    // dst is the [D, n_seqs, n_written] cache view
    const expected_ne = [4]i64{ D, n_seqs, n_written, 1 };
    if (d.op != ggml.impl.ggml_c.GGML_OP_VIEW or d.type != ggml.impl.ggml_c.GGML_TYPE_F32 or d.data == null or
        !std.mem.eql(i64, &expected_ne, &d.ne) or
        d.nb[0] != ggml.types.ggml_type_size(ggml.impl.ggml_c.GGML_TYPE_F32) or d.nb[1] != ggml.types.ggml_row_size(ggml.impl.ggml_c.GGML_TYPE_F32, D)) return 0;

    fused_state_cpy.data = @ptrCast(@alignCast(d.data)); // rollback group 0 (newest)
    fused_state_cpy.slot_stride = if (K > 1) @intCast(d.nb[2] / @sizeOf(f32)) else 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn.src[6] != null and src(gdn, 3).ne[0] == 1) {
        var jj = node_idx + skip + 1;
        var skip_in = skip;
        var in_dst: [4]?*f32 = undefined;
        var in_nb2: [4]i64 = undefined;
        var in_nb3: [4]i64 = undefined;
        var i: usize = 0;
        while (i < 4 and jj < cgraph.n_nodes) : (jj += 1) {
            const n = node(cgraph, jj);
            if (ggml.cuda.common.isViewOrNoop(n)) continue;
            const in = src(gdn, 1 + i);
            // the cpy reads the whole input, directly or through a view of the same data
            const s0: ?*const ggml.impl.ggml_c.ggml_tensor = if (n.src[0] != null) src(n, 0) else null;
            const whole_in = (s0 != null and s0.? == in) or (s0 != null and s0.?.data == in.data and ggml.types.ggml_are_same_shape(s0.?, in) and
                ggml.types.ggml_are_same_stride(s0.?, in));
            if (n.op != ggml.impl.ggml_c.GGML_OP_CPY or (n.flags & ggml.impl.ggml_c.GGML_TENSOR_FLAG_OUTPUT) != 0 or !whole_in) break;
            const dd = src(n, 1);
            if (dd.type != ggml.impl.ggml_c.GGML_TYPE_F32 or dd.data == null or !ggml.types.ggml_are_same_shape(dd, in) or
                dd.nb[0] != @sizeOf(f32) or dd.nb[1] != @as(usize, @bitCast(dd.ne[0])) *% @sizeOf(f32) or
                dd.nb[2] != @as(usize, @bitCast(dd.ne[0])) *% @as(usize, @bitCast(dd.ne[1])) *% @sizeOf(f32)) break;
            in_dst[i] = @ptrCast(@alignCast(dd.data));
            in_nb2[i] = @intCast(dd.nb[2] / @sizeOf(f32));
            in_nb3[i] = @intCast(dd.nb[3] / @sizeOf(f32));
            skip_in = jj - node_idx;
            i += 1;
        }
        if (i == 4) {
            for (0..4) |c| {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

/// Ports `ggml_cuda_try_ssm_scan_cache_fusion` (fusion.cu:516
/// @1579b0254): match ssm_scan + the strided cpy that
/// scatters its state snapshots into the cache, so the kernel writes them
/// and skips the cpy. Only the Mamba-2 kernels (the group scan and SSD)
/// write to the cache, and only for one sequence.
fn trySsmScanCacheFusion(cgraph: *const ggml.impl.CGraph, node_idx: c_int, fused_state_cpy: *ggml.cuda.ssm_scan.FusedCache) c_int {
    const ssm = node(cgraph, node_idx);
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm.op != ggml.impl.ggml_c.GGML_OP_SSM_SCAN or ssm.type != ggml.impl.ggml_c.GGML_TYPE_F32 or (ssm.flags & ggml.impl.ggml_c.GGML_TENSOR_FLAG_OUTPUT) != 0) return 0;

    const K: i64 = ggml.impl.getOpParamsI32(ssm, 0); // snapshot slot count

    const s_t = src(ssm, 0);
    const x = src(ssm, 1);
    const A = src(ssm, 3);

    const d_state = s_t.ne[0];
    const D = d_state * s_t.ne[1] * x.ne[1]; // d_state * head_dim * n_head
    const n_tok = x.ne[2];
    const n_seqs = x.ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A.nb[1] != @sizeOf(f32) or (d_state != 96 and d_state != 128 and d_state != 256)) return 0;

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) return 0;

    const n_written = @min(n_tok, K);
    const tail_off = ggml.types.ggml_row_size(ggml.impl.ggml_c.GGML_TYPE_F32, ggml.types.ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    var cpy: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    var skip: c_int = 0;
    var j = node_idx + 1;
    while (j < cgraph.n_nodes and cpy == null) : (j += 1) {
        const n = node(cgraph, j);
        if (ggml.cuda.common.isViewOrNoop(n)) continue;
        if (n.op != ggml.impl.ggml_c.GGML_OP_CPY or (n.flags & ggml.impl.ggml_c.GGML_TENSOR_FLAG_OUTPUT) != 0) return 0;
        cpy = n;
        skip = j - node_idx;
    }
    const cp = cpy orelse return 0;

    const s = src(cp, 0); // view of the scan snapshot tail
    const d = src(cp, 1); // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (s.op != ggml.impl.ggml_c.GGML_OP_VIEW or s.view_src != ssm or s.view_offs != tail_off or !ggml.types.ggml_is_contiguous(s)) return 0;

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const expected_ne = [4]i64{ D, n_seqs, n_written, 1 };
    if (d.op != ggml.impl.ggml_c.GGML_OP_VIEW or d.type != ggml.impl.ggml_c.GGML_TYPE_F32 or d.data == null or
        !std.mem.eql(i64, &expected_ne, &d.ne) or
        d.nb[0] != ggml.types.ggml_type_size(ggml.impl.ggml_c.GGML_TYPE_F32) or d.nb[1] != ggml.types.ggml_row_size(ggml.impl.ggml_c.GGML_TYPE_F32, D)) return 0;

    fused_state_cpy.data = @ptrCast(@alignCast(d.data)); // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = if (K > 1) @intCast(d.nb[2] / @sizeOf(f32)) else 0;
    return skip;
}

/// One row of `topk_moe_group_pattern`: `src0` and `src1` index into the
/// table, -1 is the (biased) probs, -2 is not checked.
const GroupStep = struct { op: ggml.impl.ggml_c.enum_ggml_op, src0: c_int, src1: c_int };

/// Ports `topk_moe_group_pattern` (fusion.cu:594 @1579b0254): expert
/// group selection from `build_moe_ffn` (`n_expert_groups > 1`).
const topk_moe_group_pattern = [_]GroupStep{
    .{ .op = ggml.impl.ggml_c.GGML_OP_RESHAPE, .src0 = -1, .src1 = -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    .{ .op = ggml.impl.ggml_c.GGML_OP_RESHAPE, .src0 = 0, .src1 = -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    .{ .op = ggml.impl.ggml_c.GGML_OP_ARGSORT, .src0 = 0, .src1 = -2 }, //  2
    .{ .op = ggml.impl.ggml_c.GGML_OP_VIEW, .src0 = 2, .src1 = -2 }, //  3: top-2 per group
    .{ .op = ggml.impl.ggml_c.GGML_OP_GET_ROWS, .src0 = 1, .src1 = 3 }, //  4
    .{ .op = ggml.impl.ggml_c.GGML_OP_RESHAPE, .src0 = 4, .src1 = -2 }, //  5
    .{ .op = ggml.impl.ggml_c.GGML_OP_SUM_ROWS, .src0 = 5, .src1 = -2 }, //  6: group scores
    .{ .op = ggml.impl.ggml_c.GGML_OP_RESHAPE, .src0 = 6, .src1 = -2 }, //  7
    .{ .op = ggml.impl.ggml_c.GGML_OP_ARGSORT, .src0 = 7, .src1 = -2 }, //  8
    .{ .op = ggml.impl.ggml_c.GGML_OP_VIEW, .src0 = 8, .src1 = -2 }, //  9: top n_group_used groups
    .{ .op = ggml.impl.ggml_c.GGML_OP_GET_ROWS, .src0 = 0, .src1 = 9 }, // 10
    .{ .op = ggml.impl.ggml_c.GGML_OP_FILL, .src0 = 0, .src1 = -2 }, // 11
    .{ .op = ggml.impl.ggml_c.GGML_OP_SET_ROWS, .src0 = 10, .src1 = 9 }, // 12: unused groups -> -inf
    .{ .op = ggml.impl.ggml_c.GGML_OP_RESHAPE, .src0 = 12, .src1 = -2 }, // 13: [n_expert, n_tokens]
};

/// Ports `ggml_cuda_topk_moe_group_fusion` (fusion.cu:611 @1579b0254):
/// whether `topk_moe_group_pattern` starts at `node_idx` over
/// `selection`.
fn topkMoeGroupFusion(cgraph: *const ggml.impl.CGraph, node_idx: c_int, selection: *const ggml.impl.ggml_c.ggml_tensor, args: *ggml.cuda.topk_moe.Args) bool {
    const n_ops: c_int = topk_moe_group_pattern.len;
    if (node_idx + n_ops > cgraph.n_nodes) return false;

    const S = struct {
        fn srcOk(g: *const ggml.impl.CGraph, base: c_int, sel: *const ggml.impl.ggml_c.ggml_tensor, s: ?*const ggml.impl.ggml_c.ggml_tensor, idx: c_int) bool {
            if (idx == -2) return true;
            const want: *const ggml.impl.ggml_c.ggml_tensor = if (idx == -1) sel else node(g, base + idx);
            return s == want;
        }
    };

    for (topk_moe_group_pattern, 0..) |p, i| {
        const n = node(cgraph, node_idx + @as(c_int, @intCast(i)));
        if (n.op != p.op or !S.srcOk(cgraph, node_idx, selection, n.src[0], p.src0) or !S.srcOk(cgraph, node_idx, selection, n.src[1], p.src1)) {
            return false;
        }
    }

    const n_groups: c_int = @truncate(node(cgraph, node_idx).ne[1]);
    const n_group_used: c_int = @truncate(node(cgraph, node_idx + 9).ne[0]);

    if (node(cgraph, node_idx + 3).ne[0] != 2 or node(cgraph, node_idx + 12).src[2] != node(cgraph, node_idx + 11) or
        ggml.impl.getOpParamsF32(node(cgraph, node_idx + 11), 0) != -std.math.inf(f32) or n_groups > ggml.cuda.common.warp_size)
    {
        return false;
    }

    args.n_groups = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

/// Ports `ggml_cuda_topk_moe_fusion` (fusion.cu:642 @1579b0254).
pub fn topkMoeFusion(cgraph: *const ggml.impl.CGraph, node_idx_in: c_int, args: *ggml.cuda.topk_moe.Args) bool {
    args.sigmoid = false;
    args.sqrt_softplus = false;
    args.softmax = false;
    args.delayed_softmax = false;
    args.prob_bias = false;
    args.norm = false;
    args.norm_bias = false;
    args.n_groups = 0;
    args.n_group_used = 0;

    const n_nodes = cgraph.n_nodes;
    var node_idx = node_idx_in;

    if (node(cgraph, node_idx).op == ggml.impl.ggml_c.GGML_OP_SOFT_MAX) args.softmax = true;

    if (node(cgraph, node_idx).op == ggml.impl.ggml_c.GGML_OP_UNARY) {
        const unary_op = ggml.types.ggml_get_unary_op(node(cgraph, node_idx));
        if (unary_op == ggml.impl.ggml_c.GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == ggml.impl.ggml_c.GGML_UNARY_OP_SOFTPLUS and node_idx + 1 < n_nodes and
            node(cgraph, node_idx + 1).op == ggml.impl.ggml_c.GGML_OP_SQRT and node(cgraph, node_idx + 1).src[0] == node(cgraph, node_idx))
        {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx += 1;
        } else {
            return false;
        }
    }

    if (node(cgraph, node_idx).op == ggml.impl.ggml_c.GGML_OP_ARGSORT) args.delayed_softmax = true;

    node_idx += 1;

    if (args.sigmoid or args.sqrt_softplus or args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes or node(cgraph, node_idx).op != ggml.impl.ggml_c.GGML_OP_RESHAPE or
            node(cgraph, node_idx).src[0] != node(cgraph, node_idx - 1)) return false;
        const probs_reshaped = node(cgraph, node_idx);
        node_idx += 1;

        if (node_idx >= n_nodes) return false;

        // src of bias add is the unreshaped probs (-2 instead of -1)
        var selection: *const ggml.impl.ggml_c.ggml_tensor = node(cgraph, node_idx - 2);
        if (node(cgraph, node_idx).op == ggml.impl.ggml_c.GGML_OP_ADD and node(cgraph, node_idx).src[0] == selection) {
            args.prob_bias = true;
            selection = node(cgraph, node_idx);
            node_idx += 1;
        }

        if (topkMoeGroupFusion(cgraph, node_idx, selection, args)) {
            node_idx += topk_moe_group_pattern.len;
            selection = node(cgraph, node_idx - 1);
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes or node(cgraph, node_idx).op != ggml.impl.ggml_c.GGML_OP_ARGSORT or node(cgraph, node_idx).src[0] != selection) return false;

        node_idx += 1;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes or node(cgraph, node_idx).op != ggml.impl.ggml_c.GGML_OP_VIEW or
            node(cgraph, node_idx).src[0] != node(cgraph, node_idx - 1)) return false;

        // kept groups must hold all used experts
        if (args.n_groups > 0 and node(cgraph, node_idx).ne[0] > args.n_group_used * @divTrunc(probs_reshaped.ne[1], args.n_groups)) return false;
        node_idx += 1;

        if (node_idx >= n_nodes or node(cgraph, node_idx).op != ggml.impl.ggml_c.GGML_OP_GET_ROWS) return false;

        // GET_ROWS
        if (node(cgraph, node_idx).src[0] != probs_reshaped or node(cgraph, node_idx).src[1] != node(cgraph, node_idx - 1)) return false;
        node_idx += 1;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) return false;
        const probs_reshaped = node(cgraph, node_idx - 2);

        // VIEW->ARGSORT
        if (node_idx >= n_nodes or node(cgraph, node_idx).op != ggml.impl.ggml_c.GGML_OP_VIEW or
            node(cgraph, node_idx).src[0] != node(cgraph, node_idx - 1)) return false;
        node_idx += 1;

        // GET_ROWS
        if (node_idx >= n_nodes or node(cgraph, node_idx).src[1] != node(cgraph, node_idx - 1) or
            node(cgraph, node_idx).src[0] != probs_reshaped) return false;
        node_idx += 1;

        const remaining_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_RESHAPE, ggml.impl.ggml_c.GGML_OP_SOFT_MAX, ggml.impl.ggml_c.GGML_OP_RESHAPE };
        for (remaining_ops) |op| {
            if (node_idx >= n_nodes or node(cgraph, node_idx).op != op or node(cgraph, node_idx).src[0] != node(cgraph, node_idx - 1)) return false;
            node_idx += 1;
        }
    }

    // At this point we can check for norm + scale. Everything is now at
    // least valid till the norm
    if (node_idx >= n_nodes) return true;

    if (node(cgraph, node_idx).op == ggml.impl.ggml_c.GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        const norm_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_RESHAPE, ggml.impl.ggml_c.GGML_OP_SUM_ROWS };

        args.norm = true;
        for (norm_ops) |op| {
            if (node(cgraph, node_idx).op == op and node(cgraph, node_idx).src[0] == node(cgraph, node_idx - 1)) {
                node_idx += 1;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const denom: ?*const ggml.impl.ggml_c.ggml_tensor = if (node_idx < n_nodes) node(cgraph, node_idx) else null;
        const is_clamp = denom != null and denom.?.op == ggml.impl.ggml_c.GGML_OP_CLAMP;
        const is_bias = denom != null and denom.?.op == ggml.impl.ggml_c.GGML_OP_SCALE and ggml.impl.getOpParamsF32(denom.?, 0) == 1.0;
        if ((!is_clamp and !is_bias) or denom.?.src[0] != node(cgraph, node_idx - 1)) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx += 1;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (node(cgraph, node_idx).op != ggml.impl.ggml_c.GGML_OP_DIV or node(cgraph, node_idx).src[1] != node(cgraph, node_idx - 1) or
            node(cgraph, node_idx).src[0] != node(cgraph, node_idx - 3))
        {
            args.norm = false;
            return true;
        }
        node_idx += 1;

        if (node(cgraph, node_idx).op != ggml.impl.ggml_c.GGML_OP_RESHAPE or node(cgraph, node_idx).src[0] != node(cgraph, node_idx - 1)) {
            args.norm = false;
            return true;
        }

        node_idx += 1;
    }

    if (node(cgraph, node_idx).op == ggml.impl.ggml_c.GGML_OP_SCALE and node(cgraph, node_idx).src[0] == node(cgraph, node_idx - 1)) {
        args.scale = true;
    }

    return true;
}

/// Ports `ggml_cuda_check_fusion_memory_ranges` (fusion.cu:818 @1579b0254):
/// whether the write (out) nodes overwrite the read nodes in operation.
fn checkFusionMemoryRanges(cgraph: *const ggml.impl.CGraph, node_idx: c_int, node_count: c_int, out_nodes: []const c_int, is_topk_moe: bool) bool {
    const S = struct {
        fn overlap(a: *const ggml.impl.ggml_c.ggml_tensor, b: *const ggml.impl.ggml_c.ggml_tensor) bool {
            const a_start: i64 = @intCast(@intFromPtr(a.data));
            const a_end = a_start + @as(i64, @intCast(ggml.backend.ggml_backend_buft_get_alloc_size(ggml.impl.one(ggml.impl.ggml_c.struct_ggml_backend_buffer, a.buffer).buft, a)));
            const b_start: i64 = @intCast(@intFromPtr(b.data));
            const b_end = b_start + @as(i64, @intCast(ggml.backend.ggml_backend_buft_get_alloc_size(ggml.impl.one(ggml.impl.ggml_c.struct_ggml_backend_buffer, b.buffer).buft, b)));
            return (b_start <= a_start and a_start < b_end) or (a_start <= b_start and b_start < a_end);
        }
    };

    var is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    var logits_may_alias: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    if (is_topk_moe and ggml.types.ggml_nrows(node(cgraph, node_idx)) <= ggml.cuda.topk_moe.rows_per_block) {
        logits_may_alias = node(cgraph, node_idx).src[0];
    }

    for (out_nodes) |out| {
        const dst = node(cgraph, out);

        var j = node_idx;
        while (j < node_idx + node_count) : (j += 1) {
            // Loop over all srcs of all nodes in the fusion. If the src
            // overlaps the destination and the src is not an intermediate
            // node that's being elided, then disable fusion.
            for (node(cgraph, j).src) |s_opt| {
                const s = s_opt orelse continue;
                if (s.*.op == ggml.impl.ggml_c.GGML_OP_NONE or s == logits_may_alias) continue;

                if (S.overlap(dst, s)) {
                    var found = false;
                    var k = node_idx;
                    while (k < j) : (k += 1) {
                        if (node(cgraph, k) == s) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

/// Ports `MOE_WEIGHTED_REDUCTION_MAX_EXPERTS` (fusion.cu:884 @1579b0254).
/// The long form spans 2*k + 1 nodes. `ggml_can_fuse_subgraph` accepts at
/// most 31 nodes, so k <= 15; larger values use the per-operation path.
const moe_weighted_reduction_max_experts = 15;

/// Ports `ggml_cuda_moe_weighted_reduction_match` (fusion.cu:886 @1579b0254).
pub const MoeWeightedReductionMatch = struct {
    experts: ?*const ggml.impl.ggml_c.ggml_tensor = null,
    expert_scale: ?*const ggml.impl.ggml_c.ggml_tensor = null,
    weights: ?*const ggml.impl.ggml_c.ggml_tensor = null,
    dst: ?*ggml.impl.ggml_c.ggml_tensor = null,
    node_count: c_int = 0,
};

/// Ports `ggml_cuda_match_moe_weighted_reduction` (fusion.cu:894 @1579b0254),
/// with its `split_mul`, `is_weights` and `is_experts` lambdas. The C's
/// `std::vector`s are bounded by `moe_weighted_reduction_max_experts`, so
/// they are fixed buffers here.
pub fn matchMoeWeightedReduction(cgraph: *const ggml.impl.CGraph, node_idx: c_int, match: *MoeWeightedReductionMatch) bool {
    const first = node(cgraph, node_idx);
    if (first.op != ggml.impl.ggml_c.GGML_OP_MUL or first.type != ggml.impl.ggml_c.GGML_TYPE_F32 or !ggml.types.ggml_is_contiguous(first)) return false;

    const S = struct {
        fn isWeights(mul: *const ggml.impl.ggml_c.ggml_tensor, tensor_opt: ?*const ggml.impl.ggml_c.ggml_tensor) bool {
            const tensor = tensor_opt orelse return false;
            return tensor.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(tensor) and tensor.ne[0] == 1 and
                tensor.ne[1] == mul.ne[1] and tensor.ne[2] == mul.ne[2] and tensor.ne[3] == mul.ne[3];
        }

        fn isExperts(mul: *const ggml.impl.ggml_c.ggml_tensor, tensor_opt: ?*const ggml.impl.ggml_c.ggml_tensor) bool {
            const tensor = tensor_opt orelse return false;
            return tensor.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(tensor) and
                ggml.types.ggml_are_same_shape(tensor, mul);
        }

        fn splitMul(mul: *const ggml.impl.ggml_c.ggml_tensor, full: *?*const ggml.impl.ggml_c.ggml_tensor, broadcast: *?*const ggml.impl.ggml_c.ggml_tensor) bool {
            if (isExperts(mul, mul.src[0]) and isWeights(mul, mul.src[1])) {
                full.* = mul.src[0];
                broadcast.* = mul.src[1];
                return true;
            }
            if (isExperts(mul, mul.src[1]) and isWeights(mul, mul.src[0])) {
                full.* = mul.src[1];
                broadcast.* = mul.src[0];
                return true;
            }
            return false;
        }
    };

    var weighted: *const ggml.impl.ggml_c.ggml_tensor = first;
    var experts: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    var expert_scale: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    var weights: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    var mul_count: c_int = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph.n_nodes) {
        const second = node(cgraph, node_idx + 1);
        var scaled: ?*const ggml.impl.ggml_c.ggml_tensor = null;
        var route: ?*const ggml.impl.ggml_c.ggml_tensor = null;
        var raw: ?*const ggml.impl.ggml_c.ggml_tensor = null;
        var scale: ?*const ggml.impl.ggml_c.ggml_tensor = null;
        if (second.op == ggml.impl.ggml_c.GGML_OP_MUL and second.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(second) and
            S.splitMul(second, &scaled, &route) and scaled == @as(?*const ggml.impl.ggml_c.ggml_tensor, first) and S.splitMul(first, &raw, &scale))
        {
            weighted = second;
            experts = raw;
            expert_scale = scale;
            weights = route;
            mul_count = 2;
        }
    }

    if (experts == null and !S.splitMul(first, &experts, &weights)) return false;

    const n_expert_used: c_int = @truncate(weighted.ne[1]);
    const n_tokens: i64 = weighted.ne[2] * weighted.ne[3];
    if (n_expert_used < 2 or n_expert_used > moe_weighted_reduction_max_experts) return false;

    const node_count: c_int = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph.n_nodes) return false;

    var ops_buf: [2 * moe_weighted_reduction_max_experts + 1]ggml.impl.ggml_c.enum_ggml_op = @splat(ggml.impl.ggml_c.GGML_OP_VIEW);
    const ops = ops_buf[0..@intCast(node_count)];
    ops[0] = ggml.impl.ggml_c.GGML_OP_MUL;
    if (mul_count == 2) ops[1] = ggml.impl.ggml_c.GGML_OP_MUL;
    var views_buf: [moe_weighted_reduction_max_experts]*const ggml.impl.ggml_c.ggml_tensor = undefined;
    var n_views: usize = 0;
    var previous: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    var n_adds: c_int = 0;
    var offset: c_int = mul_count;
    while (offset < node_count) : (offset += 1) {
        const candidate = node(cgraph, node_idx + offset);
        ops[@intCast(offset)] = candidate.op;

        if (candidate.op == ggml.impl.ggml_c.GGML_OP_VIEW) {
            const expert: c_int = @intCast(n_views);
            if (expert >= n_expert_used or candidate.src[0] != weighted or candidate.view_src != weighted or
                candidate.type != ggml.impl.ggml_c.GGML_TYPE_F32 or candidate.ne[0] != weighted.ne[0] or
                candidate.ne[1] != n_tokens or candidate.ne[2] != 1 or candidate.ne[3] != 1 or
                candidate.nb[0] != weighted.nb[0] or candidate.nb[1] != weighted.nb[2] or
                candidate.view_offs != @as(usize, @bitCast(@as(isize, expert))) *% weighted.nb[1])
            {
                return false;
            }
            views_buf[n_views] = candidate;
            n_views += 1;
            continue;
        }

        if (candidate.op != ggml.impl.ggml_c.GGML_OP_ADD or n_views < 2 or n_adds + 1 >= @as(c_int, @intCast(n_views))) return false;
        const lhs: ?*const ggml.impl.ggml_c.ggml_tensor = if (n_adds == 0) views_buf[0] else previous;
        const rhs: *const ggml.impl.ggml_c.ggml_tensor = views_buf[@intCast(n_adds + 1)];
        if (candidate.src[0] != lhs or candidate.src[1] != rhs or candidate.type != ggml.impl.ggml_c.GGML_TYPE_F32) return false;
        previous = candidate;
        n_adds += 1;
    }

    if (@as(c_int, @intCast(n_views)) != n_expert_used or n_adds != n_expert_used - 1 or previous == null) return false;
    const prev = previous.?;
    if (!ggml.types.ggml_is_contiguous(prev) or prev.ne[0] != weighted.ne[0] or
        prev.ne[1] != n_tokens or prev.ne[2] != 1 or prev.ne[3] != 1)
    {
        return false;
    }

    const output_idx = node_idx + node_count - 1;
    if (!ggml.graph.canFuseSubgraph(cgraph, node_idx, ops, &.{output_idx})) return false;

    match.experts = experts;
    match.expert_scale = expert_scale;
    match.weights = weights;
    match.dst = node(cgraph, output_idx);
    match.node_count = node_count;
    return true;
}

fn opsEqual(a: []const ggml.impl.ggml_c.enum_ggml_op, b: []const ggml.impl.ggml_c.enum_ggml_op) bool {
    return std.mem.eql(ggml.impl.ggml_c.enum_ggml_op, a, b);
}

/// Ports `ggml_cuda_can_fuse` (fusion.cu:1027 @1579b0254). The C's
/// `NDEBUG`-only assertion on `unary_ops.size()` compiles out.
fn canFuse(cgraph: *const ggml.impl.CGraph, node_idx: c_int, ops: []const ggml.impl.ggml_c.enum_ggml_op, unary_ops: []const ggml.impl.ggml_c.enum_ggml_unary_op) bool {
    const mul_mat_bias_glu_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_ADD, ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_ADD, ggml.impl.ggml_c.GGML_OP_GLU };
    const mul_mat_id_bias_glu_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID, ggml.impl.ggml_c.GGML_OP_ADD_ID, ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID, ggml.impl.ggml_c.GGML_OP_ADD_ID, ggml.impl.ggml_c.GGML_OP_GLU };

    const mul_mat_id_glu_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID, ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID, ggml.impl.ggml_c.GGML_OP_GLU };
    const mul_mat_glu_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_GLU };

    const n: c_int = @intCast(ops.len);

    if ((opsEqual(&mul_mat_bias_glu_ops, ops) or opsEqual(&mul_mat_id_bias_glu_ops, ops)) and
        ggml.graph.canFuseSubgraph(cgraph, node_idx, ops, &.{node_idx + 4}))
    {
        const ffn_gate = node(cgraph, node_idx);
        const ffn_gate_bias = node(cgraph, node_idx + 1);
        const ffn_up = node(cgraph, node_idx + 2);
        const ffn_up_bias = node(cgraph, node_idx + 3);
        const glu = node(cgraph, node_idx + 4);

        if (shouldFuseMulMat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            return checkFusionMemoryRanges(cgraph, node_idx, n, &.{node_idx + 4}, false);
        }
    }

    if ((opsEqual(&mul_mat_id_glu_ops, ops) or opsEqual(&mul_mat_glu_ops, ops)) and
        ggml.graph.canFuseSubgraph(cgraph, node_idx, ops, &.{node_idx + 2}))
    {
        const ffn_gate = node(cgraph, node_idx);
        const ffn_up = node(cgraph, node_idx + 1);
        const glu = node(cgraph, node_idx + 2);

        if (shouldFuseMulMat(ffn_up, ffn_gate, glu, null, null)) {
            return checkFusionMemoryRanges(cgraph, node_idx, n, &.{node_idx + 2}, false);
        }
    }

    const rms_norm_mul_rope_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_RMS_NORM, ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_ROPE };
    const rms_norm_mul_rope_set_rows_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_RMS_NORM, ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_ROPE, ggml.impl.ggml_c.GGML_OP_VIEW, ggml.impl.ggml_c.GGML_OP_SET_ROWS };

    if (opsEqual(&rms_norm_mul_rope_set_rows_ops, ops) and ggml.graph.canFuseSubgraph(cgraph, node_idx, ops, &.{node_idx + 4})) {
        const rms_norm = node(cgraph, node_idx);
        const mul = node(cgraph, node_idx + 1);
        const rope_t = node(cgraph, node_idx + 2);
        const view = node(cgraph, node_idx + 3);
        const set_rows = node(cgraph, node_idx + 4);

        if (ggml.graph.checkEdges(cgraph, node_idx, &.{ .{ 1, 0, 0 }, .{ 2, 0, 1 }, .{ 3, 0, 2 }, .{ 4, 0, 3 } }) and
            shouldFuseRmsNormMulRope(rms_norm, mul, rope_t) and
            shouldFuseRopeSetRows(rope_t, view, set_rows))
        {
            return checkFusionMemoryRanges(cgraph, node_idx, n, &.{node_idx + 4}, false);
        }
    }

    if (opsEqual(&rms_norm_mul_rope_ops, ops) and ggml.graph.canFuse(cgraph, node_idx, ops)) {
        const rms_norm = node(cgraph, node_idx);
        const mul = node(cgraph, node_idx + 1);
        const rope_t = node(cgraph, node_idx + 2);

        if (shouldFuseRmsNormMulRope(rms_norm, mul, rope_t)) {
            return checkFusionMemoryRanges(cgraph, node_idx, n, &.{node_idx + 2}, false);
        }
        return false;
    }

    const rope_set_rows_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_ROPE, ggml.impl.ggml_c.GGML_OP_VIEW, ggml.impl.ggml_c.GGML_OP_SET_ROWS };

    if (opsEqual(&rope_set_rows_ops, ops) and ggml.graph.canFuseSubgraph(cgraph, node_idx, ops, &.{node_idx + 2})) {
        const rope_t = node(cgraph, node_idx);
        const view = node(cgraph, node_idx + 1);
        const set_rows = node(cgraph, node_idx + 2);

        if (shouldFuseRopeSetRows(rope_t, view, set_rows)) {
            return checkFusionMemoryRanges(cgraph, node_idx, n, &.{node_idx + 2}, false);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    const hc_post_gate_ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_SCALE, ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_SCALE, ggml.impl.ggml_c.GGML_OP_DSV4_HC_POST };

    if (opsEqual(&hc_post_gate_ops, ops) and ggml.graph.canFuseSubgraph(cgraph, node_idx, ops, &.{node_idx + 3})) {
        const scale_in = node(cgraph, node_idx);
        const sigmoid = node(cgraph, node_idx + 1);
        const scale_out = node(cgraph, node_idx + 2);

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml.graph.checkEdges(cgraph, node_idx, &.{ .{ 1, 0, 0 }, .{ 2, 0, 1 }, .{ 3, 2, 2 } }) and
            ggml.types.ggml_get_unary_op(sigmoid) == ggml.impl.ggml_c.GGML_UNARY_OP_SIGMOID and
            ggml.impl.getOpParamsF32(scale_in, 1) == 0.0 and ggml.impl.getOpParamsF32(scale_out, 1) == 0.0 and
            src(scale_in, 0).type == ggml.impl.ggml_c.GGML_TYPE_F32 and scale_out.type == ggml.impl.ggml_c.GGML_TYPE_F32 and
            ggml.types.ggml_are_same_shape(src(scale_in, 0), scale_out))
        {
            return checkFusionMemoryRanges(cgraph, node_idx, n, &.{node_idx + 3}, false);
        }
        return false;
    }

    if (!ggml.graph.canFuse(cgraph, node_idx, ops)) return false;

    if ((ops.len == 2 or ops.len == 3) and ops[0] == ggml.impl.ggml_c.GGML_OP_NORM and ops[1] == ggml.impl.ggml_c.GGML_OP_MUL) {
        const norm = node(cgraph, node_idx);
        const mul = node(cgraph, node_idx + 1);
        const weight = if (mul.src[0] == norm) src(mul, 1) else src(mul, 0);
        if (src(norm, 0).type != ggml.impl.ggml_c.GGML_TYPE_F32 or norm.type != ggml.impl.ggml_c.GGML_TYPE_F32 or mul.type != ggml.impl.ggml_c.GGML_TYPE_F32 or
            weight.type != ggml.impl.ggml_c.GGML_TYPE_F32 or !ggml.types.ggml_is_vector(weight) or weight.ne[0] != norm.ne[0] or
            !ggml.types.ggml_is_contiguous(weight)) return false;
        if (ops.len == 3) {
            const add = node(cgraph, node_idx + 2);
            const bias = if (add.src[0] == mul) src(add, 1) else src(add, 0);
            if (ops[2] != ggml.impl.ggml_c.GGML_OP_ADD or add.type != ggml.impl.ggml_c.GGML_TYPE_F32 or bias.type != ggml.impl.ggml_c.GGML_TYPE_F32 or
                !ggml.types.ggml_is_vector(bias) or bias.ne[0] != norm.ne[0] or !ggml.types.ggml_is_contiguous(bias)) return false;
        }
        return true;
    }

    if ((ops.len == 2 or ops.len == 3) and ops[0] == ggml.impl.ggml_c.GGML_OP_RMS_NORM and ops[1] == ggml.impl.ggml_c.GGML_OP_MUL) {
        const rms_norm = node(cgraph, node_idx);
        const mul = node(cgraph, node_idx + 1);
        var add: ?*const ggml.impl.ggml_c.ggml_tensor = null;

        if (ops.len == 3 and ops[2] == ggml.impl.ggml_c.GGML_OP_ADD) add = node(cgraph, node_idx + 2);

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const t = rms_norm.type;
        if ((t != ggml.impl.ggml_c.GGML_TYPE_F32 and t != ggml.impl.ggml_c.GGML_TYPE_BF16) or src(rms_norm, 0).type != t) return false;

        const mul_src = if (mul.src[0] == rms_norm) src(mul, 1) else src(mul, 0);
        if (mul_src.type != ggml.impl.ggml_c.GGML_TYPE_F32 or mul.type != t) return false;

        if (add) |a| {
            const add_src = if (a.src[0] == mul) src(a, 1) else src(a, 0);
            if ((add_src.type != ggml.impl.ggml_c.GGML_TYPE_F32 and add_src.type != t) or a.type != t) return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul.src[1] and !ggml.types.ggml_are_same_shape(src(mul, 0), rms_norm)) return false;

        //rms_norm kernel assumes contiguous rows
        if (!ggml.types.ggml_is_contiguous_rows(src(mul, 0)) or !ggml.types.ggml_is_contiguous_rows(src(mul, 1))) return false;

        if (add) |a| {
            if (!ggml.types.ggml_is_contiguous(src(a, 0)) or !ggml.types.ggml_is_contiguous_rows(src(a, 1))) return false;
        }

        return true;
    }

    if (ops.len == 2 and ops[0] == ggml.impl.ggml_c.GGML_OP_RMS_NORM and ops[1] == ggml.impl.ggml_c.GGML_OP_SCALE) {
        const rms_norm = node(cgraph, node_idx);
        const scale = node(cgraph, node_idx + 1);

        if (src(rms_norm, 0).type != ggml.impl.ggml_c.GGML_TYPE_F32 or rms_norm.type != ggml.impl.ggml_c.GGML_TYPE_F32) return false;

        const bias = ggml.impl.getOpParamsF32(scale, 1);

        return bias == 0.0 and scale.type == ggml.impl.ggml_c.GGML_TYPE_F32;
    }

    if (ops.len == 2 and ops[0] == ggml.impl.ggml_c.GGML_OP_SSM_CONV and ops[1] == ggml.impl.ggml_c.GGML_OP_UNARY and
        unary_ops.len == 1 and unary_ops[0] == ggml.impl.ggml_c.GGML_UNARY_OP_SILU)
    {
        const ssm_conv_t = node(cgraph, node_idx);
        const silu = node(cgraph, node_idx + 1);
        if (ggml.types.ggml_get_unary_op(silu) != unary_ops[0]) return false;
        if (ssm_conv_t.type != ggml.impl.ggml_c.GGML_TYPE_F32 or silu.type != ggml.impl.ggml_c.GGML_TYPE_F32) return false;
        return true;
    }

    if (ops.len == 3 and ops[0] == ggml.impl.ggml_c.GGML_OP_SSM_CONV and ops[1] == ggml.impl.ggml_c.GGML_OP_ADD and
        ops[2] == ggml.impl.ggml_c.GGML_OP_UNARY and unary_ops.len == 1 and unary_ops[0] == ggml.impl.ggml_c.GGML_UNARY_OP_SILU)
    {
        const ssm_conv_t = node(cgraph, node_idx);
        const add = node(cgraph, node_idx + 1);
        const silu = node(cgraph, node_idx + 2);
        if (ggml.types.ggml_get_unary_op(silu) != unary_ops[0]) return false;

        if (ssm_conv_t.type != ggml.impl.ggml_c.GGML_TYPE_F32 or add.type != ggml.impl.ggml_c.GGML_TYPE_F32 or silu.type != ggml.impl.ggml_c.GGML_TYPE_F32) return false;

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const bias = if (add.src[0] == ssm_conv_t) src(add, 1) else src(add, 0);
        if (bias.type != ggml.impl.ggml_c.GGML_TYPE_F32 or !ggml.types.ggml_is_contiguous(bias)) return false;
        if (ggml.types.ggml_nelements(bias) != ssm_conv_t.ne[0] or bias.ne[0] != ssm_conv_t.ne[0]) return false;

        return true;
    }

    if (ops.len == 2 and ops[0] == ggml.impl.ggml_c.GGML_OP_UNARY and ops[1] == ggml.impl.ggml_c.GGML_OP_MUL and unary_ops.len == 1 and
        (unary_ops[0] == ggml.impl.ggml_c.GGML_UNARY_OP_SILU or unary_ops[0] == ggml.impl.ggml_c.GGML_UNARY_OP_SIGMOID or unary_ops[0] == ggml.impl.ggml_c.GGML_UNARY_OP_SOFTPLUS))
    {
        const un = node(cgraph, node_idx);
        const mul = node(cgraph, node_idx + 1);

        if (ggml.types.ggml_get_unary_op(un) != unary_ops[0]) return false;
        if (un.type != ggml.impl.ggml_c.GGML_TYPE_F32 and un.type != ggml.impl.ggml_c.GGML_TYPE_F16 and un.type != ggml.impl.ggml_c.GGML_TYPE_BF16) return false;
        if (un.type != mul.type) return false;

        const other = if (mul.src[0] == un) src(mul, 1) else src(mul, 0);
        if (other.type != un.type) return false;
        if (!ggml.types.ggml_is_contiguous_1(other) or !ggml.types.ggml_is_contiguous_1(src(un, 0)) or !ggml.types.ggml_are_same_shape(other, un)) return false;

        return true;
    }

    if (ops.len == 2 and ops[0] == ggml.impl.ggml_c.GGML_OP_UNARY and ops[1] == ggml.impl.ggml_c.GGML_OP_SQR and
        unary_ops.len == 1 and unary_ops[0] == ggml.impl.ggml_c.GGML_UNARY_OP_RELU)
    {
        const un = node(cgraph, node_idx);
        const sqr = node(cgraph, node_idx + 1);

        if (ggml.types.ggml_get_unary_op(un) != ggml.impl.ggml_c.GGML_UNARY_OP_RELU) return false;
        if (un.type != ggml.impl.ggml_c.GGML_TYPE_F32 and un.type != ggml.impl.ggml_c.GGML_TYPE_F16) return false;
        if (un.type != sqr.type) return false;
        if (!ggml.types.ggml_is_contiguous(src(un, 0))) return false;

        return true;
    }

    if (ops.len == 3 and ops[0] == ggml.impl.ggml_c.GGML_OP_SCALE and ops[1] == ggml.impl.ggml_c.GGML_OP_UNARY and ops[2] == ggml.impl.ggml_c.GGML_OP_SCALE and
        unary_ops.len == 1 and unary_ops[0] == ggml.impl.ggml_c.GGML_UNARY_OP_TANH)
    {
        const scale = node(cgraph, node_idx);
        const tanh = node(cgraph, node_idx + 1);
        const scale2 = node(cgraph, node_idx + 2);

        // the fused softcap kernel is F32 only
        if (src(scale, 0).type != ggml.impl.ggml_c.GGML_TYPE_F32 or scale.type != ggml.impl.ggml_c.GGML_TYPE_F32) return false;

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml.types.ggml_is_contiguous(src(scale, 0)) or !ggml.types.ggml_is_contiguous(scale2)) return false;

        if (ggml.types.ggml_get_unary_op(tanh) != ggml.impl.ggml_c.GGML_UNARY_OP_TANH) return false;

        // Check for bias
        if (ggml.impl.getOpParamsF32(scale, 1) != 0.0 or ggml.impl.getOpParamsF32(scale2, 1) != 0.0) return false;

        return true;
    }

    return false;
}

/// Ports `ggml_cuda_match_shared_expert` (fusion.cu:185 @1579b0254):
/// whether the routed experts' gate/up/GLU at `routed_idx`
/// and a shared expert's at `shared_idx` can run as one MMVQ launch --
/// both pairs fusable, the same quantized weight shape, the shared input
/// the routed one before its reshape, the same GLU and limit. Only checks
/// that do not depend on the batch size, so that `graph_optimize` gives
/// every ubatch the same topology; `tryFuse` checks the batch.
pub fn matchSharedExpert(graph: *const ggml.impl.CGraph, routed_idx: c_int, shared_idx: c_int) bool {
    if (routed_idx + 2 >= graph.n_nodes or shared_idx + 2 >= graph.n_nodes or shared_idx < routed_idx + 3) {
        return false;
    }
    const nodes = [_]c_int{ routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ops = [_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID, ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID, ggml.impl.ggml_c.GGML_OP_GLU, ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_GLU };
    const outputs = [_]c_int{ routed_idx + 2, shared_idx + 2 };
    if (!ggml.graph.ggml_can_fuse_subgraph_ext(graph, &nodes, 6, &ops, &outputs, 2)) {
        return false;
    }

    const routed = node(graph, routed_idx + 2);
    const shared = node(graph, shared_idx + 2);
    const gate = src(routed, 0);
    const up = src(routed, 1);
    const shared_gate = src(shared, 0);
    const shared_up = src(shared, 1);
    const isPair = struct {
        fn f(g: *const ggml.impl.CGraph, a: *const ggml.impl.ggml_c.ggml_tensor, b: *const ggml.impl.ggml_c.ggml_tensor, idx: c_int) bool {
            return (a == node(g, idx) and b == node(g, idx + 1)) or
                (b == node(g, idx) and a == node(g, idx + 1));
        }
    }.f;
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!isPair(graph, gate, up, routed_idx) or !isPair(graph, shared_gate, shared_up, shared_idx) or
        !shouldFuseMulMat(up, gate, routed, null, null) or
        !shouldFuseMulMat(shared_up, shared_gate, shared, null, null) or
        ggml.impl.getSrcScale(up, 0) != null or ggml.impl.getSrcScale(shared_up, 0) != null or
        src(up, 0).buffer == null or
        !ggml.types.ggml_is_quantized(src(up, 0).type))
    {
        return false;
    }
    const input = src(up, 1);
    const weight = src(up, 0);
    const shared_weight = src(shared_up, 0);
    if (input.op != ggml.impl.ggml_c.GGML_OP_RESHAPE or input.src[0] != shared_up.src[1] or
        input.ne[1] != 1 or input.ne[3] != 1 or !ggml.types.ggml_is_contiguous(input) or
        !ggml.types.ggml_is_contiguous(src(shared_up, 1)) or !ggml.types.ggml_is_matrix(src(shared_up, 1)) or
        weight.type != shared_weight.type or weight.ne[0] != shared_weight.ne[0] or
        weight.ne[1] != shared_weight.ne[1] or weight.nb[1] != shared_weight.nb[1] or weight.ne[3] != 1 or
        !ggml.types.ggml_is_matrix(shared_weight) or !ggml.types.ggml_is_contiguous(shared_weight) or
        !ggml.types.ggml_is_contiguous(src(shared_gate, 0)) or !ggml.types.ggml_is_contiguous(routed) or !ggml.types.ggml_is_contiguous(shared))
    {
        return false;
    }
    if (shared_weight.op != ggml.impl.ggml_c.GGML_OP_NONE or src(shared_gate, 0).op != ggml.impl.ggml_c.GGML_OP_NONE or
        ggml.types.ggml_get_glu_op(routed) != ggml.types.ggml_get_glu_op(shared) or
        ggml.impl.getOpParamsF32(routed, 3) != ggml.impl.getOpParamsF32(shared, 3))
    {
        return false;
    }
    return true;
}

/// The C's `get_bias_tensor` lambda in `ggml_cuda_try_fuse`.
fn getBiasTensor(bias_node: *const ggml.impl.ggml_c.ggml_tensor, mul_node: *const ggml.impl.ggml_c.ggml_tensor, op_bias: ggml.impl.ggml_c.enum_ggml_op) ?*const ggml.impl.ggml_c.ggml_tensor {
    if (op_bias == ggml.impl.ggml_c.GGML_OP_ADD) {
        if (bias_node.src[0] == mul_node) return src(bias_node, 1);
        if (bias_node.src[1] == mul_node) return src(bias_node, 0);
        return null;
    }
    ggml.impl.assert(op_bias == ggml.impl.ggml_c.GGML_OP_ADD_ID, "op_bias == GGML_OP_ADD_ID");
    ggml.impl.assert(bias_node.src[0] == mul_node, "bias_node->src[0] == mul_node");
    return src(bias_node, 1);
}

fn srcOpt(t: *const ggml.impl.ggml_c.ggml_tensor, i: usize) ?*const ggml.impl.ggml_c.ggml_tensor {
    return if (t.src[i]) |s| s else null;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

/// Ports `ggml_cuda_tensors_overlap` (fusion.cu:1344 @1579b0254).
fn tensorsOverlap(a: *const ggml.impl.ggml_c.ggml_tensor, b: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const a0 = @intFromPtr(a.data);
    const b0 = @intFromPtr(b.data);
    const a1 = a0 + ggml.backend.ggml_backend_buft_get_alloc_size(ggml.impl.one(ggml.impl.ggml_c.struct_ggml_backend_buffer, a.buffer).buft, a);
    const b1 = b0 + ggml.backend.ggml_backend_buft_get_alloc_size(ggml.impl.one(ggml.impl.ggml_c.struct_ggml_backend_buffer, b.buffer).buft, b);
    return a0 < b1 and b0 < a1;
}

/// Ports `ggml_cuda_can_bcast_to` (fusion.cu:1353 @1579b0254): a dimension of
/// `s` broadcasts to `dst` if it is 1 or equal.
fn canBcastTo(s: *const ggml.impl.ggml_c.ggml_tensor, dst: *const ggml.impl.ggml_c.ggml_tensor, first_dim: usize) bool {
    var d = first_dim;
    while (d < ggml.impl.ggml_c.GGML_MAX_DIMS) : (d += 1) {
        if (s.ne[d] != 1 and s.ne[d] != dst.ne[d]) return false;
    }
    return true;
}

/// Ports `ggml_cuda_try_fuse_l2_clip` (fusion.cu:1363 @1579b0254): [MUL by a
/// per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample
/// factor].
fn tryFuseL2Clip(cuda_ctx: *ggml.cuda.common.Context, cgraph: *ggml.impl.CGraph, i: c_int) c_int {
    const nd = node(cgraph, i);
    const has_w = nd.op == ggml.impl.ggml_c.GGML_OP_MUL;
    if (!has_w and nd.op != ggml.impl.ggml_c.GGML_OP_L2_NORM) return 0;

    const x = src(nd, 0);
    const w: ?*const ggml.impl.ggml_c.ggml_tensor = if (has_w) src(nd, 1) else null;
    if (x.type != ggml.impl.ggml_c.GGML_TYPE_F32 or x.nb[0] != @sizeOf(f32)) return 0;
    if (has_w and (!ggml.types.ggml_are_same_shape(x, nd) or w.?.type != ggml.impl.ggml_c.GGML_TYPE_F32 or w.?.nb[0] != @sizeOf(f32) or
        w.?.ne[0] != x.ne[0] or !canBcastTo(w.?, x, 1))) return 0;

    for ([_]bool{ true, false }) |has_f| {
        var ops: [4]ggml.impl.ggml_c.enum_ggml_op = undefined;
        var n: c_int = 0;
        if (has_w) {
            ops[@intCast(n)] = ggml.impl.ggml_c.GGML_OP_MUL;
            n += 1;
        }
        ops[@intCast(n)] = ggml.impl.ggml_c.GGML_OP_L2_NORM;
        n += 1;
        ops[@intCast(n)] = ggml.impl.ggml_c.GGML_OP_SCALE;
        n += 1;
        if (has_f) {
            ops[@intCast(n)] = ggml.impl.ggml_c.GGML_OP_MUL;
            n += 1;
        }

        if (!ggml.graph.canFuse(cgraph, i, ops[0..@intCast(n)])) continue;

        const l2 = node(cgraph, i + n - @as(c_int, if (has_f) 3 else 2));
        const sc = node(cgraph, i + n - @as(c_int, if (has_f) 2 else 1));
        const dst = node(cgraph, i + n - 1);
        var f: ?*const ggml.impl.ggml_c.ggml_tensor = null;

        if (l2.type != ggml.impl.ggml_c.GGML_TYPE_F32 or sc.type != ggml.impl.ggml_c.GGML_TYPE_F32 or sc.src[0] != l2 or (has_w and l2.src[0] != nd) or
            !ggml.types.ggml_is_contiguous(dst)) continue;
        if (has_f) {
            const ff = src(dst, 1);
            f = ff;
            if (dst.src[0] != sc or ff.type != ggml.impl.ggml_c.GGML_TYPE_F32 or ff.ne[0] != 1 or ff.ne[1] != 1 or !canBcastTo(ff, dst, 2)) continue;
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const x_in_place = x.data == dst.data and ggml.types.ggml_is_contiguous(x);
        if ((!x_in_place and tensorsOverlap(x, dst)) or (w != null and tensorsOverlap(w.?, dst)) or
            (f != null and tensorsOverlap(f.?, dst))) continue;

        ggml.cuda.norm.opL2Clip(cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

fn isMulOf(t: *const ggml.impl.ggml_c.ggml_tensor, a: *const ggml.impl.ggml_c.ggml_tensor, b: *const ggml.impl.ggml_c.ggml_tensor) bool {
    return (t.src[0] == a and t.src[1] == b) or (t.src[0] == b and t.src[1] == a);
}

/// Ports `ggml_cuda_try_fuse_situ` (fusion.cu:1427 @1579b0254): situ on the
/// halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up
/// view) SCALE -> TANH -> SCALE, MUL.
fn tryFuseSitu(cuda_ctx: *ggml.cuda.common.Context, cgraph: *ggml.impl.CGraph, i: c_int) c_int {
    const ops = [_]ggml.impl.ggml_c.enum_ggml_op{
        ggml.impl.ggml_c.GGML_OP_SCALE, ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_SCALE, ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_VIEW,
        ggml.impl.ggml_c.GGML_OP_SCALE, ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_SCALE, ggml.impl.ggml_c.GGML_OP_MUL,
    };
    const n: c_int = ops.len;

    if (i + n > cgraph.n_nodes) return 0;
    for (ops, 0..) |op, k| {
        if (node(cgraph, i + @as(c_int, @intCast(k))).op != op) return 0;
    }

    var nd: [ops.len]*ggml.impl.ggml_c.ggml_tensor = undefined;
    for (&nd, 0..) |*p, k| p.* = node(cgraph, i + @as(c_int, @intCast(k)));

    const gate = src(nd[0], 0);
    const up = nd[5];

    if (ggml.types.ggml_get_unary_op(nd[1]) != ggml.impl.ggml_c.GGML_UNARY_OP_TANH or ggml.types.ggml_get_unary_op(nd[3]) != ggml.impl.ggml_c.GGML_UNARY_OP_SIGMOID or
        ggml.types.ggml_get_unary_op(nd[7]) != ggml.impl.ggml_c.GGML_UNARY_OP_TANH or
        nd[1].src[0] != nd[0] or nd[2].src[0] != nd[1] or nd[3].src[0] != gate or !isMulOf(nd[4], nd[2], nd[3]) or
        nd[6].src[0] != up or nd[7].src[0] != nd[6] or nd[8].src[0] != nd[7] or !isMulOf(nd[9], nd[4], nd[8])) return 0;

    if (gate.type != ggml.impl.ggml_c.GGML_TYPE_F32 or up.type != ggml.impl.ggml_c.GGML_TYPE_F32 or gate.nb[0] != @sizeOf(f32) or up.nb[0] != @sizeOf(f32) or
        !ggml.types.ggml_are_same_shape(gate, up) or !ggml.types.ggml_are_same_shape(gate, nd[9]) or !ggml.types.ggml_is_contiguous(nd[9])) return 0;
    for (nd) |t| {
        if (t.type != ggml.impl.ggml_c.GGML_TYPE_F32) return 0;
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const idxs = [_]c_int{ i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ops_ext = [_]ggml.impl.ggml_c.enum_ggml_op{ ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const out = [_]c_int{i + n - 1};
    if (!ggml.graph.ggml_can_fuse_subgraph_ext(cgraph, &idxs, 9, &ops_ext, &out, 1) or !checkFusionMemoryRanges(cgraph, i, n, &out, false)) return 0;

    const s = [4]f32{
        ggml.impl.getOpParamsF32(nd[0], 0), ggml.impl.getOpParamsF32(nd[2], 0), ggml.impl.getOpParamsF32(nd[6], 0), ggml.impl.getOpParamsF32(nd[8], 0),
    };
    const b = [4]f32{
        ggml.impl.getOpParamsF32(nd[0], 1), ggml.impl.getOpParamsF32(nd[2], 1), ggml.impl.getOpParamsF32(nd[6], 1), ggml.impl.getOpParamsF32(nd[8], 1),
    };

    ggml.cuda.inkling2.opSitu(cuda_ctx, gate, up, &s, &b, nd[9]);
    return n - 1;
}

/// Ports `ggml_cuda_try_fuse_depth_mix` (fusion.cu:1489 @1579b0254): depth
/// mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT
/// -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT.
fn tryFuseDepthMix(cuda_ctx: *ggml.cuda.common.Context, cgraph: *ggml.impl.CGraph, i: c_int) c_int {
    const nd = node(cgraph, i);
    const has_norm = nd.op == ggml.impl.ggml_c.GGML_OP_RMS_NORM;

    const j = i + @as(c_int, if (has_norm) 1 else 0);
    if (j + 1 >= cgraph.n_nodes) return 0;

    const cc = node(cgraph, j);
    if (cc.op != ggml.impl.ggml_c.GGML_OP_CONCAT or ggml.impl.getOpParamsI32(cc, 0) != 1 or (has_norm and cc.src[1] != nd) or
        (!has_norm and src(cc, 1).op != ggml.impl.ggml_c.GGML_OP_RMS_NORM)) return 0;

    const has_rep = node(cgraph, j + 1).op == ggml.impl.ggml_c.GGML_OP_REPEAT;

    var ops: [8]ggml.impl.ggml_c.enum_ggml_op = undefined;
    var n: c_int = 0;
    const Push = struct {
        fn f(o: *[8]ggml.impl.ggml_c.enum_ggml_op, k: *c_int, op: ggml.impl.ggml_c.enum_ggml_op) void {
            o[@intCast(k.*)] = op;
            k.* += 1;
        }
    };
    if (has_norm) Push.f(&ops, &n, ggml.impl.ggml_c.GGML_OP_RMS_NORM);
    Push.f(&ops, &n, ggml.impl.ggml_c.GGML_OP_CONCAT);
    if (has_rep) Push.f(&ops, &n, ggml.impl.ggml_c.GGML_OP_REPEAT);
    Push.f(&ops, &n, ggml.impl.ggml_c.GGML_OP_MUL_MAT);
    Push.f(&ops, &n, ggml.impl.ggml_c.GGML_OP_SOFT_MAX);
    Push.f(&ops, &n, ggml.impl.ggml_c.GGML_OP_TRANSPOSE);
    Push.f(&ops, &n, ggml.impl.ggml_c.GGML_OP_CONT);
    Push.f(&ops, &n, ggml.impl.ggml_c.GGML_OP_MUL_MAT);

    if (i + n > cgraph.n_nodes) return 0;
    for (ops[0..@intCast(n)], 0..) |op, k| {
        if (node(cgraph, i + @as(c_int, @intCast(k))).op != op) return 0;
    }

    const rep: ?*const ggml.impl.ggml_c.ggml_tensor = if (has_rep) node(cgraph, j + 1) else null;
    const mm1 = node(cgraph, i + n - 5);
    const sm = node(cgraph, i + n - 4);
    const tr = node(cgraph, i + n - 3);
    const ct = node(cgraph, i + n - 2);
    const mm2 = node(cgraph, i + n - 1);

    const stack = src(cc, 0);
    const cur = if (has_norm) src(nd, 0) else src(cc, 1);
    const query = if (has_rep) src(rep.?, 0) else src(mm1, 1);

    const mm1_src1_want: *const ggml.impl.ggml_c.ggml_tensor = if (has_rep) rep.? else query;
    if (mm1.src[0] != cc or mm1.src[1] != mm1_src1_want or sm.src[0] != mm1 or sm.src[1] != null or sm.src[2] != null or
        ggml.impl.getOpParamsF32(sm, 1) != 0.0 or tr.src[0] != cc or ct.src[0] != tr or mm2.src[0] != sm or mm2.src[1] != ct) return 0;

    const ne = cur.ne[0];
    const T = cur.ne[2];
    const B = stack.ne[1];
    const Q = query.ne[1];

    for ([_]*const ggml.impl.ggml_c.ggml_tensor{ stack, cur, query, cc, mm1, sm, mm2 }) |t| {
        if (t.type != ggml.impl.ggml_c.GGML_TYPE_F32) return 0;
    }
    if (cur.nb[0] != @sizeOf(f32) or cur.ne[1] != 1 or cur.ne[3] != 1 or !ggml.types.ggml_is_contiguous(stack) or
        stack.ne[0] != ne or stack.ne[2] != T or stack.ne[3] != 1 or B < 1 or B > ggml.cuda.inkling2.depth_mix_max_rows or
        !ggml.types.ggml_is_contiguous(query) or query.ne[0] != ne or query.ne[2] != 1 or query.ne[3] != 1 or (!has_rep and T != 1) or
        mm2.ne[0] != Q or mm2.ne[1] != ne or mm2.ne[2] != T or !ggml.types.ggml_is_contiguous(mm2)) return 0;

    const out = [_]c_int{i + n - 1};
    if (!ggml.graph.canFuseSubgraph(cgraph, i, ops[0..@intCast(n)], &out) or !checkFusionMemoryRanges(cgraph, i, n, &out, false)) return 0;

    const eps: f32 = if (has_norm) ggml.impl.getOpParamsF32(nd, 0) else 0.0;
    ggml.cuda.inkling2.opDepthMix(cuda_ctx, stack, cur, has_norm, eps, query, ggml.impl.getOpParamsF32(sm, 0), mm2);
    return n - 1;
}

/// Ports `ggml_cuda_try_fuse_loop_ctrl` (fusion.cu:1575 @1579b0254): loop
/// controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) ->
/// MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur), MUL_MAT(gain) -> TANH ->
/// MUL(msg) -> ADD.
fn tryFuseLoopCtrl(cuda_ctx: *ggml.cuda.common.Context, cgraph: *ggml.impl.CGraph, i: c_int) c_int {
    const ops = [_]ggml.impl.ggml_c.enum_ggml_op{
        ggml.impl.ggml_c.GGML_OP_CONCAT,  ggml.impl.ggml_c.GGML_OP_RMS_NORM, ggml.impl.ggml_c.GGML_OP_RESHAPE, ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_SUB,
        ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_UNARY,    ggml.impl.ggml_c.GGML_OP_MUL,     ggml.impl.ggml_c.GGML_OP_ADD,
    };
    const n: c_int = ops.len;

    if (i + n > cgraph.n_nodes) return 0;
    for (ops, 0..) |op, k| {
        if (node(cgraph, i + @as(c_int, @intCast(k))).op != op) return 0;
    }

    var nd: [ops.len]*ggml.impl.ggml_c.ggml_tensor = undefined;
    for (&nd, 0..) |*p, k| p.* = node(cgraph, i + @as(c_int, @intCast(k)));

    const cc = nd[0];
    if (ggml.impl.getOpParamsI32(cc, 0) != 1 or src(cc, 0).op != ggml.impl.ggml_c.GGML_OP_RESHAPE or src(cc, 1).op != ggml.impl.ggml_c.GGML_OP_RESHAPE) return 0;

    const cur = src(src(cc, 0), 0);
    const msg = src(src(cc, 1), 0);
    const down = nd[3];
    const wd = src(down, 0);
    const wf = src(nd[4], 0);
    const wg = src(nd[8], 0);
    const dst = nd[11];

    if (nd[1].src[0] != cc or nd[2].src[0] != nd[1] or down.src[1] != nd[2] or nd[4].src[1] != down or
        ggml.types.ggml_get_unary_op(nd[5]) != ggml.impl.ggml_c.GGML_UNARY_OP_TANH or nd[5].src[0] != nd[4] or
        nd[6].src[0] != nd[5] or nd[6].src[1] != cur or nd[7].src[0] != cur or nd[7].src[1] != nd[6] or
        nd[8].src[1] != down or ggml.types.ggml_get_unary_op(nd[9]) != ggml.impl.ggml_c.GGML_UNARY_OP_TANH or nd[9].src[0] != nd[8] or
        nd[10].src[0] != nd[9] or nd[10].src[1] != msg or dst.src[0] != nd[7] or dst.src[1] != nd[10]) return 0;

    const ne = cur.ne[0];
    const T = cur.ne[1];
    const rank = wd.ne[1];

    if (T > ggml.cuda.inkling2.loop_ctrl_max_tokens or !ggml.types.ggml_is_contiguous(cur) or !ggml.types.ggml_is_contiguous(msg) or !ggml.types.ggml_are_same_shape(cur, msg) or
        cur.ne[2] != 1 or cur.ne[3] != 1 or !ggml.types.ggml_are_same_shape(cur, dst) or !ggml.types.ggml_is_contiguous(dst) or
        !ggml.types.ggml_is_contiguous(down) or down.ne[0] != rank or down.ne[1] != T) return 0;
    for ([_]*const ggml.impl.ggml_c.ggml_tensor{ cur, msg, wd, wf, wg, down, dst }) |t| {
        if (t.type != ggml.impl.ggml_c.GGML_TYPE_F32) return 0;
    }
    for ([_]*const ggml.impl.ggml_c.ggml_tensor{ wd, wf, wg }) |w| {
        if (!ggml.types.ggml_is_contiguous(w) or w.ne[2] != 1 or w.ne[3] != 1) return 0;
    }
    if (wd.ne[0] != 2 * ne or wf.ne[0] != rank or wg.ne[0] != rank or wf.ne[1] != ne or wg.ne[1] != ne) return 0;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    const outs = [_]c_int{ i + 3, i + n - 1 };
    if (!ggml.graph.canFuseSubgraph(cgraph, i, &ops, &outs) or !checkFusionMemoryRanges(cgraph, i, n, &outs, false) or
        tensorsOverlap(dst, down)) return 0;

    ggml.cuda.inkling2.opLoopCtrl(cuda_ctx, cur, msg, ggml.impl.getOpParamsF32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n - 1;
}

/// The subgraph `tryFuseShortConv` builds: the C's `idxs`, `ops`, `n_sub`
/// and its `add_node` lambda.
const SubNodes = struct {
    /// the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    const max_nodes = 8 + 7 * ggml.cuda.inkling2.short_conv_max_k;

    idxs: [max_nodes]c_int = undefined,
    ops: [max_nodes]ggml.impl.ggml_c.enum_ggml_op = undefined,
    n: c_int = 0,

    fn add(self: *SubNodes, cgraph: *const ggml.impl.CGraph, k: c_int) void {
        self.idxs[@intCast(self.n)] = k;
        self.ops[@intCast(self.n)] = node(cgraph, k).op;
        self.n += 1;
    }
};

/// `(size_t) x*sizeof(T)` of an `int64_t` x, wrapping as the C does.
fn byteOffset(x: i64, size: usize) usize {
    return @as(usize, @bitCast(x)) *% size;
}

/// Ports `ggml_cuda_try_fuse_short_conv` (fusion.cu:1650 @1579b0254): short
/// conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE ->
/// [taps] -> ADD(cur) -> SCALE [-> ADD]. Each tap: VIEW(x) -> TRANSPOSE ->
/// CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD.
fn tryFuseShortConv(cuda_ctx: *ggml.cuda.common.Context, cgraph: *ggml.impl.CGraph, i: c_int) c_int {
    const cc = node(cgraph, i);
    if (cc.op != ggml.impl.ggml_c.GGML_OP_CONCAT or ggml.impl.getOpParamsI32(cc, 0) != 0 or i + 8 > cgraph.n_nodes) return 0;

    const past = src(cc, 0);
    const xin = src(cc, 1);

    if (cc.type != ggml.impl.ggml_c.GGML_TYPE_F32 or past.type != ggml.impl.ggml_c.GGML_TYPE_F32 or past.nb[0] != @sizeOf(f32) or cc.ne[3] != 1 or
        !ggml.types.ggml_is_contiguous(cc) or xin.op != ggml.impl.ggml_c.GGML_OP_TRANSPOSE or src(xin, 0).op != ggml.impl.ggml_c.GGML_OP_RESHAPE) return 0;

    const K1 = past.ne[0];
    const C = cc.ne[1];
    const S = cc.ne[2];
    const Ts = cc.ne[0] - K1;
    const K = K1 + 1;

    const cur = src(src(xin, 0), 0);
    if (K < 2 or K > ggml.cuda.inkling2.short_conv_max_k or Ts < 1 or past.ne[1] != C or past.ne[2] != S or xin.ne[0] != Ts or
        cur.type != ggml.impl.ggml_c.GGML_TYPE_F32 or !ggml.types.ggml_is_contiguous(cur) or cur.ne[0] != C or ggml.types.ggml_nelements(cur) != C * Ts * S) return 0;

    var sub: SubNodes = .{};

    var k = i;
    sub.add(cgraph, k);
    k += 1;

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    var cell: *const ggml.impl.ggml_c.ggml_tensor = undefined;
    var st_idx: c_int = -1;
    var kw: i64 = 1;
    var slot_s: i64 = 0;
    var ch_s: i64 = K1;
    var seq_s: i64 = 0;
    if (node(cgraph, k + 1).op == ggml.impl.ggml_c.GGML_OP_ARANGE) {
        if (k + 7 > cgraph.n_nodes) return 0;
        const win = node(cgraph, k);
        const ar = node(cgraph, k + 1);
        const sb = node(cgraph, k + 2);
        const cs = node(cgraph, k + 3);
        const ord = node(cgraph, k + 4);
        const sl = node(cgraph, k + 5);
        const sr = node(cgraph, k + 6);

        const n_slots = ar.ne[0];
        kw = ord.ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win.op != ggml.impl.ggml_c.GGML_OP_VIEW or sb.op != ggml.impl.ggml_c.GGML_OP_SCALE or cs.op != ggml.impl.ggml_c.GGML_OP_CPY or ord.op != ggml.impl.ggml_c.GGML_OP_VIEW or
            sl.op != ggml.impl.ggml_c.GGML_OP_VIEW or sr.op != ggml.impl.ggml_c.GGML_OP_SET_ROWS or
            ggml.impl.getOpParamsF32(ar, 0) != 0.0 or ggml.impl.getOpParamsF32(ar, 2) != 1.0 or sb.src[0] != ar or
            ggml.impl.getOpParamsF32(sb, 0) != -1.0 or ggml.impl.getOpParamsF32(sb, 1) != @as(f32, @floatFromInt(n_slots - 1)) or
            cs.src[0] != sb or cs.type != ggml.impl.ggml_c.GGML_TYPE_I32 or ord.view_src != cs or
            ord.view_offs != byteOffset(n_slots - kw, @sizeOf(i32)) or kw < 1 or kw > n_slots or kw > Ts) return 0;
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win.view_src != cc or win.ne[0] != K1 or win.ne[1] != kw or win.ne[2] != C or win.ne[3] != S or
            win.nb[0] != @sizeOf(f32) or win.nb[1] != @sizeOf(f32) or win.nb[2] != cc.nb[1] or win.nb[3] != cc.nb[2] or
            win.view_offs != byteOffset(Ts - (kw - 1), @sizeOf(f32))) return 0;
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr.src[0] != win or sr.src[1] != ord or sr.src[2] != sl or sl.type != ggml.impl.ggml_c.GGML_TYPE_F32 or sl.nb[0] != @sizeOf(f32) or
            sl.ne[0] != K1 or sl.ne[1] != n_slots or sl.ne[2] != C or sl.ne[3] != S) return 0;
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml.graph.nodeGetUseCount(cgraph, k + 1) != 1 or ggml.graph.nodeGetUseCount(cgraph, k + 2) != 1 or
            ggml.graph.nodeGetUseCount(cgraph, k + 3) != 1 + @as(i32, if (cs.src[1] == cs) 1 else 0) or ggml.graph.nodeGetUseCount(cgraph, k + 4) != 1) return 0;
        cell = sl;
        st_idx = k + 6;
        slot_s = @intCast(sl.nb[1] / @sizeOf(f32));
        ch_s = @intCast(sl.nb[2] / @sizeOf(f32));
        seq_s = @intCast(sl.nb[3] / @sizeOf(f32));
        sub.add(cgraph, k); // windows
        sub.add(cgraph, k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const tail = node(cgraph, k);
        const cpy = node(cgraph, k + 2);
        cell = node(cgraph, k + 1);
        if (tail.op != ggml.impl.ggml_c.GGML_OP_VIEW or cell.op != ggml.impl.ggml_c.GGML_OP_VIEW or cpy.op != ggml.impl.ggml_c.GGML_OP_CPY or
            tail.view_src != cc or tail.view_offs != byteOffset(Ts, @sizeOf(f32)) or tail.ne[0] != K1 or tail.ne[1] != C or
            tail.ne[2] != S or tail.nb[1] != cc.nb[1] or tail.nb[2] != cc.nb[2] or cpy.src[0] != tail or cpy.src[1] != cell or
            cell.type != ggml.impl.ggml_c.GGML_TYPE_F32 or cell.nb[0] != @sizeOf(f32) or cell.ne[0] != K1 * C or ggml.types.ggml_nrows(cell) != S or
            ggml.impl.getOpParamsI32(cpy, 0) != 0) return 0;
        st_idx = k + 2;
        seq_s = @intCast(cell.nb[1] / @sizeOf(f32));
        sub.add(cgraph, k); // tail
        sub.add(cgraph, k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const cpy_idx = st_idx;

    if (k + 4 > cgraph.n_nodes) return 0;
    const conv = node(cgraph, k);
    // the C reads w only once the op is SSM_CONV; another op's src[1] may be null
    if (conv.op != ggml.impl.ggml_c.GGML_OP_SSM_CONV) return 0;
    const w = src(conv, 1);
    var out: *const ggml.impl.ggml_c.ggml_tensor = node(cgraph, k + 1);
    if (conv.src[0] != cc or w.type != ggml.impl.ggml_c.GGML_TYPE_F32 or !ggml.types.ggml_is_contiguous(w) or
        w.ne[0] != K or w.ne[1] != C or out.op != ggml.impl.ggml_c.GGML_OP_RESHAPE or out.src[0] != conv or out.ne[0] != C or out.ne[1] != Ts * S) return 0;
    sub.add(cgraph, k);
    sub.add(cgraph, k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    var dyn: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    var n_heads: i64 = 0;
    if (node(cgraph, k).op == ggml.impl.ggml_c.GGML_OP_VIEW and node(cgraph, k).view_src == cc) {
        var lag: i64 = 0;
        while (lag < K) : (lag += 1) {
            if (k + 9 > cgraph.n_nodes) return 0;
            const win = node(cgraph, k);
            const tr = node(cgraph, k + 1);
            const ct = node(cgraph, k + 2);
            const wr = node(cgraph, k + 3);
            if (win.op != ggml.impl.ggml_c.GGML_OP_VIEW or tr.op != ggml.impl.ggml_c.GGML_OP_TRANSPOSE or ct.op != ggml.impl.ggml_c.GGML_OP_CONT or wr.op != ggml.impl.ggml_c.GGML_OP_RESHAPE or
                win.view_src != cc or win.view_offs != byteOffset(K1 - lag, @sizeOf(f32)) or win.ne[0] != Ts or win.ne[1] != C or
                win.ne[2] != S or win.nb[1] != cc.nb[1] or win.nb[2] != cc.nb[2] or
                tr.src[0] != win or ct.src[0] != tr or wr.src[0] != ct) return 0;
            for (0..4) |m| sub.add(cgraph, k + @as(c_int, @intCast(m)));
            k += 4;

            if (lag == 0) {
                const d3 = node(cgraph, k);
                if (d3.op != ggml.impl.ggml_c.GGML_OP_RESHAPE or d3.ne[0] != K or d3.ne[2] != Ts * S) return 0;
                const dy = src(d3, 0);
                dyn = dy;
                n_heads = d3.ne[1];
                if (dy.type != ggml.impl.ggml_c.GGML_TYPE_F32 or !ggml.types.ggml_is_contiguous(dy) or dy.ne[0] != K * n_heads or n_heads < 1 or @rem(C, n_heads) != 0) return 0;
                k += 1; // a view of the taps input outside the group
            }

            const dy = dyn.?;
            const tap = node(cgraph, k);
            const mul = node(cgraph, k + 1);
            const term = node(cgraph, k + 2);
            const add = node(cgraph, k + 3);
            if (tap.op != ggml.impl.ggml_c.GGML_OP_VIEW or mul.op != ggml.impl.ggml_c.GGML_OP_MUL or term.op != ggml.impl.ggml_c.GGML_OP_RESHAPE or add.op != ggml.impl.ggml_c.GGML_OP_ADD or
                tap.view_src != dy or tap.view_offs != dy.view_offs +% byteOffset(lag, @sizeOf(f32)) or tap.ne[0] != 1 or
                tap.ne[1] != n_heads or tap.nb[1] != dy.nb[0] *% @as(usize, @bitCast(K)) or tap.nb[2] != dy.nb[1] or
                wr.ne[0] != @divTrunc(C, n_heads) or wr.ne[1] != n_heads or
                mul.src[0] != wr or mul.src[1] != tap or term.src[0] != mul or add.src[0] != out or add.src[1] != term) return 0;
            sub.add(cgraph, k + 1);
            sub.add(cgraph, k + 2);
            sub.add(cgraph, k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph.n_nodes) return 0;
    const res_add = node(cgraph, k);
    const sc = node(cgraph, k + 1);
    if (res_add.op != ggml.impl.ggml_c.GGML_OP_ADD or sc.op != ggml.impl.ggml_c.GGML_OP_SCALE or res_add.src[0] != cur or res_add.src[1] != out or
        sc.src[0] != res_add or !ggml.types.ggml_is_contiguous(sc) or sc.type != ggml.impl.ggml_c.GGML_TYPE_F32) return 0;
    sub.add(cgraph, k);
    sub.add(cgraph, k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    var dst: *ggml.impl.ggml_c.ggml_tensor = sc;
    var resid: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    if (k < cgraph.n_nodes and node(cgraph, k).op == ggml.impl.ggml_c.GGML_OP_ADD and
        (node(cgraph, k).src[0] == sc or node(cgraph, k).src[1] == sc))
    {
        const add = node(cgraph, k);
        const r = if (add.src[0] == sc) src(add, 1) else src(add, 0);
        if (r != sc and r.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(r) and ggml.types.ggml_are_same_shape(r, sc) and
            ggml.types.ggml_is_contiguous(add) and add.type == ggml.impl.ggml_c.GGML_TYPE_F32)
        {
            const outs = [_]c_int{ cpy_idx, k };
            sub.add(cgraph, k);
            if (ggml.graph.ggml_can_fuse_subgraph_ext(cgraph, &sub.idxs, sub.n, &sub.ops, &outs, 2)) {
                dst = add;
                resid = r;
                k += 1;
            } else {
                sub.n -= 1;
            }
        }
    }

    const n = k - i;
    const outs = [_]c_int{ cpy_idx, k - 1 };
    if (!ggml.graph.ggml_can_fuse_subgraph_ext(cgraph, &sub.idxs, sub.n, &sub.ops, &outs, 2)) return 0;

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const cur_in_place = cur.data == dst.data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const one_run = cur_in_place or Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const past_is_cell = one_run and kw == 1 and past.data == cell.data and
        past.nb[1] == byteOffset(ch_s, @sizeOf(f32)) and past.nb[2] == byteOffset(seq_s, @sizeOf(f32));
    if ((cur_in_place and Ts > 64) or (!cur_in_place and tensorsOverlap(cur, dst)) or
        (resid != null and resid.?.data != dst.data and tensorsOverlap(resid.?, dst)) or
        tensorsOverlap(cell, dst) or (resid != null and tensorsOverlap(resid.?, cell))) return 0;
    for ([_]*const ggml.impl.ggml_c.ggml_tensor{ cell, dst }) |t| {
        for ([_]?*const ggml.impl.ggml_c.ggml_tensor{ past, w, dyn }) |s_opt| {
            const s = s_opt orelse continue;
            if (t == cell and s == past and past_is_cell) continue;
            if (tensorsOverlap(t, s)) return 0;
        }
    }
    if (tensorsOverlap(cell, cur)) return 0;

    const args: ggml.cuda.inkling2.ShortConvArgs = .{
        .past = @ptrCast(@alignCast(past.data)),
        .past_s1 = @intCast(past.nb[1] / @sizeOf(f32)),
        .past_s2 = @intCast(past.nb[2] / @sizeOf(f32)),
        .cur = @ptrCast(@alignCast(cur.data)),
        .w = @ptrCast(@alignCast(w.data)),
        .dyn = if (dyn) |d| @ptrCast(@alignCast(d.data)) else null,
        .dyn_s1 = if (dyn) |d| @intCast(d.nb[1] / @sizeOf(f32)) else 0,
        .n_heads = @truncate(n_heads),
        .res = if (resid) |r| @ptrCast(@alignCast(r.data)) else null,
        .dst = @ptrCast(@alignCast(dst.data)),
        .state = @ptrCast(@alignCast(cell.data)),
        .state_slot_s = slot_s,
        .state_ch_s = ch_s,
        .state_seq_s = seq_s,
        .kw = @truncate(kw),
        .run = @truncate(if (one_run) Ts else 1),
        .C = @truncate(C),
        .K = @truncate(K),
        .Ts = @truncate(Ts),
        .S = @truncate(S),
        .scale = ggml.impl.getOpParamsF32(sc, 0),
        .bias = ggml.impl.getOpParamsF32(sc, 1),
    };

    ggml.cuda.inkling2.opShortConv(cuda_ctx, &args);
    return n - 1;
}

/// Ports `ggml_cuda_try_fuse_inkling2` (fusion.cu:1933 @1579b0254).
fn tryFuseInkling2(cuda_ctx: *ggml.cuda.common.Context, cgraph: *ggml.impl.CGraph, i: c_int) c_int {
    switch (node(cgraph, i).op) {
        ggml.impl.ggml_c.GGML_OP_CONCAT => {
            const a = tryFuseShortConv(cuda_ctx, cgraph, i);
            if (a != 0) return a;
            const b = tryFuseLoopCtrl(cuda_ctx, cgraph, i);
            if (b != 0) return b;
            return tryFuseDepthMix(cuda_ctx, cgraph, i);
        },
        ggml.impl.ggml_c.GGML_OP_RMS_NORM => return tryFuseDepthMix(cuda_ctx, cgraph, i),
        ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_L2_NORM => return tryFuseL2Clip(cuda_ctx, cgraph, i),
        ggml.impl.ggml_c.GGML_OP_SCALE => return tryFuseSitu(cuda_ctx, cgraph, i),
        else => return 0,
    }
}

/// Ports `ggml_cuda_try_fuse` (fusion.cu:1956 @1579b0254): try and fuse
/// nodes, and return the number of nodes to skip. It includes the
/// `SSM_SCAN -> CPY` cache fusion, beside the gated-delta-net one, and lets
/// MMVF (FP8 weights) and MMQ (NVFP4) take a gate/up/GLU with weight scales
/// (`ggml_get_src_scale`); any other scaled matmul is left unfused.
pub fn tryFuse(cuda_ctx: *ggml.cuda.common.Context, cgraph: *ggml.impl.CGraph, i: c_int) c_int {
    {
        const n = tryFuseInkling2(cuda_ctx, cgraph, i);
        if (n != 0) return n;
    }

    const nd = node(cgraph, i);

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const scaled_mm = (nd.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT or nd.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID) and ggml.impl.getSrcScale(nd, 0) != null;

    if (nd.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID and cuda_ctx.concurrent_stream_context.concurrent_events.count() == 0 and
        matchSharedExpert(cgraph, i, i + 3) and
        shouldFuseMulMatVecQ(src(node(cgraph, i + 2), 1)))
    {
        const outputs = [_]c_int{ i + 2, i + 5 };
        if (checkFusionMemoryRanges(cgraph, i, 6, &outputs, false)) {
            const routed = node(cgraph, i + 2);
            const shared = node(cgraph, i + 5);
            const up = src(routed, 1);
            var fusion: ggml.cuda.common.MmFusionArgsHost = .{};
            fusion.gate = src(src(routed, 0), 0);
            fusion.glu_op = ggml.types.ggml_get_glu_op(routed);
            fusion.glu_limit = ggml.impl.getOpParamsF32(routed, 3);
            fusion.shared_up = src(src(shared, 1), 0);
            fusion.shared_gate = src(src(shared, 0), 0);
            fusion.shared_dst = shared;
            ggml.cuda.mmvq.mulMatVecQ(cuda_ctx, src(up, 0), src(up, 1), src(up, 2), routed, &fusion);
            return 5;
        }
    }

    if (nd.op == ggml.impl.ggml_c.GGML_OP_MUL) {
        var match: MoeWeightedReductionMatch = .{};
        if (matchMoeWeightedReduction(cgraph, i, &match)) {
            const output_idx = i + match.node_count - 1;
            if (checkFusionMemoryRanges(cgraph, i, match.node_count, &.{output_idx}, false)) {
                ggml.cuda.moe_weighted_reduction.opMoeWeightedReduction(cuda_ctx, match.experts.?, match.expert_scale, match.weights.?, match.dst.?);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (nd.op == ggml.impl.ggml_c.GGML_OP_GATED_DELTA_NET) {
        // `data` and `slot_stride` are uninitialized in the C; the `in_*`
        // members have default initializers (null: not fused).
        var fused_state_cpy: ggml.cuda.gated_delta_net.FusedCache = .{ .data = undefined, .slot_stride = undefined };
        const nodes_to_skip = tryGdnCacheFusion(cgraph, i, &fused_state_cpy);
        if (nodes_to_skip > 0) {
            ggml.cuda.gated_delta_net.opGatedDeltaNetFusedCache(cuda_ctx, nd, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (nd.op == ggml.impl.ggml_c.GGML_OP_SSM_SCAN) {
        var fused_state_cpy: ggml.cuda.ssm_scan.FusedCache = undefined;
        const nodes_to_skip = trySsmScanCacheFusion(cgraph, i, &fused_state_cpy);
        if (nodes_to_skip > 0) {
            ggml.cuda.ssm_scan.opSsmScanFusedCache(cuda_ctx, nd, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (nd.op == ggml.impl.ggml_c.GGML_OP_UNARY or nd.op == ggml.impl.ggml_c.GGML_OP_SOFT_MAX or nd.op == ggml.impl.ggml_c.GGML_OP_ARGSORT) {
        var args: ggml.cuda.topk_moe.Args = .{};
        const can_fuse = topkMoeFusion(cgraph, i, &args);
        // two for the gating, ADD and RESHAPE, the group pattern, three for
        // the selection, five for the norm and one for the scale
        var ops_buf: [32]ggml.impl.ggml_c.enum_ggml_op = undefined;
        var n_ops: usize = 0;
        const Append = struct {
            fn f(buf: []ggml.impl.ggml_c.enum_ggml_op, n: *usize, items: []const ggml.impl.ggml_c.enum_ggml_op) void {
                for (items) |x| {
                    buf[n.*] = x;
                    n.* += 1;
                }
            }
        };

        if (can_fuse) {
            const logits = src(nd, 0);
            var weights: *ggml.impl.ggml_c.ggml_tensor = undefined;
            var ids: *ggml.impl.ggml_c.ggml_tensor = undefined;
            var bias: ?*const ggml.impl.ggml_c.ggml_tensor = null;
            var denom: ?*const ggml.impl.ggml_c.ggml_tensor = null;
            var scale: ?*const ggml.impl.ggml_c.ggml_tensor = null;

            if (!args.delayed_softmax) {
                var out_nodes: [2]c_int = undefined; // nodes which can't be elided

                if (args.sigmoid) {
                    Append.f(&ops_buf, &n_ops, &.{ggml.impl.ggml_c.GGML_OP_UNARY});
                } else if (args.sqrt_softplus) {
                    Append.f(&ops_buf, &n_ops, &.{ ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_SQRT });
                } else {
                    Append.f(&ops_buf, &n_ops, &.{ggml.impl.ggml_c.GGML_OP_SOFT_MAX});
                }
                Append.f(&ops_buf, &n_ops, &.{ggml.impl.ggml_c.GGML_OP_RESHAPE});
                if (args.prob_bias) {
                    Append.f(&ops_buf, &n_ops, &.{ggml.impl.ggml_c.GGML_OP_ADD});
                    bias = srcOpt(node(cgraph, i + @as(c_int, @intCast(n_ops)) - 1), 1);
                }
                if (args.n_groups > 0) {
                    for (topk_moe_group_pattern) |p| Append.f(&ops_buf, &n_ops, &.{p.op});
                }
                Append.f(&ops_buf, &n_ops, &.{ ggml.impl.ggml_c.GGML_OP_ARGSORT, ggml.impl.ggml_c.GGML_OP_VIEW, ggml.impl.ggml_c.GGML_OP_GET_ROWS });
                out_nodes[0] = i + @as(c_int, @intCast(n_ops)) - 2;
                ids = node(cgraph, out_nodes[0]);

                if (args.norm) {
                    Append.f(&ops_buf, &n_ops, &.{ ggml.impl.ggml_c.GGML_OP_RESHAPE, ggml.impl.ggml_c.GGML_OP_SUM_ROWS, if (args.norm_bias) ggml.impl.ggml_c.GGML_OP_SCALE else ggml.impl.ggml_c.GGML_OP_CLAMP, ggml.impl.ggml_c.GGML_OP_DIV, ggml.impl.ggml_c.GGML_OP_RESHAPE });
                    denom = node(cgraph, i + @as(c_int, @intCast(n_ops)) - 3);
                }
                if (args.scale) {
                    Append.f(&ops_buf, &n_ops, &.{ggml.impl.ggml_c.GGML_OP_SCALE});
                    scale = node(cgraph, i + @as(c_int, @intCast(n_ops)) - 1);
                }

                weights = node(cgraph, i + @as(c_int, @intCast(n_ops)) - 1);
                out_nodes[1] = i + @as(c_int, @intCast(n_ops)) - 1;

                if (ggml.graph.canFuseSubgraph(cgraph, i, ops_buf[0..n_ops], &out_nodes) and
                    ggml.cuda.topk_moe.shouldUseTopkMoe(nd, logits, weights, ids) and
                    checkFusionMemoryRanges(cgraph, i, @intCast(n_ops), &out_nodes, true))
                {
                    ggml.cuda.topk_moe.opTopkMoe(cuda_ctx, logits, weights, ids, denom, scale, bias, &args);
                    return @as(c_int, @intCast(n_ops)) - 1;
                }
            } else if (!args.norm and !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                Append.f(&ops_buf, &n_ops, &.{ ggml.impl.ggml_c.GGML_OP_ARGSORT, ggml.impl.ggml_c.GGML_OP_VIEW, ggml.impl.ggml_c.GGML_OP_GET_ROWS, ggml.impl.ggml_c.GGML_OP_RESHAPE, ggml.impl.ggml_c.GGML_OP_SOFT_MAX, ggml.impl.ggml_c.GGML_OP_RESHAPE });
                weights = node(cgraph, i + 5);
                ids = node(cgraph, i + 1);
                const softmax = node(cgraph, i + 4);

                const out_nodes = [2]c_int{ i + 1, i + 5 };
                if (ggml.graph.canFuseSubgraph(cgraph, i, ops_buf[0..n_ops], &out_nodes) and
                    ggml.cuda.topk_moe.shouldUseTopkMoe(softmax, logits, weights, ids) and
                    checkFusionMemoryRanges(cgraph, i, @intCast(n_ops), &out_nodes, true))
                {
                    ggml.cuda.topk_moe.opTopkMoe(cuda_ctx, logits, weights, ids, denom, scale, bias, &args);
                    return @as(c_int, @intCast(n_ops)) - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_ROPE, ggml.impl.ggml_c.GGML_OP_VIEW, ggml.impl.ggml_c.GGML_OP_SET_ROWS }, &.{})) {
        ggml.cuda.rope.opRopeFused(cuda_ctx, node(cgraph, i), node(cgraph, i + 2));
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml.graph.canFuseSubgraph(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_SIN, ggml.impl.ggml_c.GGML_OP_SQR, ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_ADD }, &.{i + 4})) {
        const mul0 = node(cgraph, i);
        const sqr = node(cgraph, i + 2);
        const mul1 = node(cgraph, i + 3);
        const add = node(cgraph, i + 4);

        // x carries the full activation shape, a is the broadcast operand
        const x = if (ggml.types.ggml_are_same_shape(mul0, src(mul0, 0))) src(mul0, 0) else src(mul0, 1);
        const a = if (x == mul0.src[0]) src(mul0, 1) else src(mul0, 0);

        // mul1 reads sqr and inv_b in either operand order
        const inv_b = if (mul1.src[0] == sqr) src(mul1, 1) else src(mul1, 0);

        // closure check: the trailing add must read the same x as the leading mul
        const x_in_add = if (add.src[0] == mul1) src(add, 1) else src(add, 0);

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1].
        const dim_ok = (x.ne[2] == 1 and x.ne[3] == 1) and
            (add.ne[2] == 1 and add.ne[3] == 1) and
            (a.ne[2] == 1 and a.ne[3] == 1);
        const shape_ok = ggml.types.ggml_are_same_shape(a, inv_b) and a.ne[0] == 1 and a.ne[1] == x.ne[1];

        const sin1 = node(cgraph, i + 1);
        const types_ok = (x.type == ggml.impl.ggml_c.GGML_TYPE_F32 or x.type == ggml.impl.ggml_c.GGML_TYPE_F16 or x.type == ggml.impl.ggml_c.GGML_TYPE_BF16) and
            (a.type == ggml.impl.ggml_c.GGML_TYPE_F32) and (inv_b.type == ggml.impl.ggml_c.GGML_TYPE_F32) and
            (mul0.type == x.type) and (sin1.type == x.type) and
            (sqr.type == x.type) and (mul1.type == x.type) and
            (add.type == x.type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every
        // operand is contiguous
        const contig_ok = ggml.types.ggml_is_contiguous(x) and ggml.types.ggml_is_contiguous(add) and
            ggml.types.ggml_is_contiguous(a) and ggml.types.ggml_is_contiguous(inv_b);

        if (types_ok and shape_ok and dim_ok and contig_ok and x_in_add == x) {
            ggml.cuda.snake.opSnakeFused(cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (nd.op == ggml.impl.ggml_c.GGML_OP_ADD or nd.op == ggml.impl.ggml_c.GGML_OP_MUL) {
        var n_fuse: c_int = 0;
        var ops: [8]ggml.impl.ggml_c.enum_ggml_op = @splat(nd.op);

        while (n_fuse <= 6) : (n_fuse += 1) {
            if (!ggml.graph.canFuse(cgraph, i + n_fuse, ops[@intCast(n_fuse)..][0..2])) break;
            if (node(cgraph, i + n_fuse) != node(cgraph, i + n_fuse + 1).src[0]) break;
            if (!ggml.impl.areSameLayout(src(node(cgraph, i + n_fuse), 1), src(node(cgraph, i + n_fuse + 1), 1))) break;
        }
        _ = &ops;

        n_fuse += 1;

        if (n_fuse > 1) {
            var fused_node: ggml.impl.ggml_c.ggml_tensor = nd.*;
            var j: c_int = 0;
            while (j < n_fuse - 1) : (j += 1) {
                fused_node.src[@intCast(j + 2)] = node(cgraph, i + j + 1).src[1];
            }
            fused_node.data = node(cgraph, i + n_fuse - 1).data;
            if (nd.op == ggml.impl.ggml_c.GGML_OP_ADD) {
                ggml.cuda.binbcast.opFused(.add, cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml.cuda.binbcast.opFused(.mul, cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    var fused_mul_mat_vec = false;
    var fused_node_count: c_int = 0;

    // gate + glu + up, with optional bias on both lanes.
    for ([_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID }) |op| {
        const bias_op: ggml.impl.ggml_c.enum_ggml_op = if (op == ggml.impl.ggml_c.GGML_OP_MUL_MAT) ggml.impl.ggml_c.GGML_OP_ADD else ggml.impl.ggml_c.GGML_OP_ADD_ID;

        if (canFuse(cgraph, i, &.{ op, bias_op, op, bias_op, ggml.impl.ggml_c.GGML_OP_GLU }, &.{})) {
            const glu = node(cgraph, i + 4);
            const gate_bias_n = src(glu, 0);
            const up_bias_n = src(glu, 1);

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            var gate_n: *ggml.impl.ggml_c.ggml_tensor = undefined;
            var up_n: *ggml.impl.ggml_c.ggml_tensor = undefined;

            if (gate_bias_n.src[0] == node(cgraph, i) or gate_bias_n.src[1] == node(cgraph, i)) {
                gate_n = node(cgraph, i);
                up_n = node(cgraph, i + 2);
            } else if (gate_bias_n.src[0] == node(cgraph, i + 2) or gate_bias_n.src[1] == node(cgraph, i + 2)) {
                gate_n = node(cgraph, i + 2);
                up_n = node(cgraph, i);
            } else {
                continue;
            }

            const up_bias_tensor = getBiasTensor(up_bias_n, up_n, bias_op);
            const gate_bias_tensor = getBiasTensor(gate_bias_n, gate_n, bias_op);

            if (up_bias_tensor == null or gate_bias_tensor == null) continue;

            // we don't support repeating adds
            if (bias_op == ggml.impl.ggml_c.GGML_OP_ADD and (!ggml.types.ggml_are_same_shape(src(gate_bias_n, 0), src(gate_bias_n, 1)) or
                !ggml.types.ggml_are_same_shape(src(up_bias_n, 0), src(up_bias_n, 1)))) continue;

            const ids: ?*const ggml.impl.ggml_c.ggml_tensor = if (op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID) srcOpt(up_n, 2) else null;

            if (shouldFuseMulMatVecF(up_n, gate_n)) {
                const fusion_data: ggml.cuda.common.MmFusionArgsHost = .{
                    .gate = src(gate_n, 0),
                    .x_bias = up_bias_tensor,
                    .gate_bias = gate_bias_tensor,
                    .x_scale = ggml.impl.getSrcScale(up_n, 0),
                    .gate_scale = ggml.impl.getSrcScale(gate_n, 0),
                    .glu_op = ggml.types.ggml_get_glu_op(glu),
                    .glu_limit = ggml.impl.getOpParamsF32(glu, 3),
                };
                ggml.cuda.mmvf.mulMatVecF(cuda_ctx, src(up_n, 0), src(up_n, 1), ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count = 5;
                break;
            }

            if (shouldFuseMulMatVecQ(up_n)) {
                const fusion_data: ggml.cuda.common.MmFusionArgsHost = .{
                    .gate = src(gate_n, 0),
                    .x_bias = up_bias_tensor,
                    .gate_bias = gate_bias_tensor,
                    .x_scale = ggml.impl.getSrcScale(up_n, 0),
                    .gate_scale = ggml.impl.getSrcScale(gate_n, 0),
                    .glu_op = ggml.types.ggml_get_glu_op(glu),
                    .glu_limit = ggml.impl.getOpParamsF32(glu, 3),
                };
                ggml.cuda.mmvq.mulMatVecQ(cuda_ctx, src(up_n, 0), src(up_n, 1), ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count = 5;
                break;
            }
        } else if (canFuse(cgraph, i, &.{ op, op, ggml.impl.ggml_c.GGML_OP_GLU }, &.{})) {
            const glu = node(cgraph, i + 2);
            const gate = src(glu, 0);
            const up = src(glu, 1);

            const ok = (gate == node(cgraph, i) and up == node(cgraph, i + 1)) or
                (gate == node(cgraph, i + 1) and up == node(cgraph, i));

            if (!ok) continue;

            const ids: ?*const ggml.impl.ggml_c.ggml_tensor = if (op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID) srcOpt(up, 2) else null;

            if (shouldFuseMulMatVecF(up, gate)) {
                const fusion_data: ggml.cuda.common.MmFusionArgsHost = .{ .gate = src(gate, 0), .x_scale = ggml.impl.getSrcScale(up, 0), .gate_scale = ggml.impl.getSrcScale(gate, 0), .glu_op = ggml.types.ggml_get_glu_op(glu), .glu_limit = ggml.impl.getOpParamsF32(glu, 3) };
                ggml.cuda.mmvf.mulMatVecF(cuda_ctx, src(up, 0), src(up, 1), ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count = 3;
                break;
            }

            if (shouldFuseMulMatVecQ(up)) {
                const fusion_data: ggml.cuda.common.MmFusionArgsHost = .{ .gate = src(gate, 0), .x_scale = ggml.impl.getSrcScale(up, 0), .gate_scale = ggml.impl.getSrcScale(gate, 0), .glu_op = ggml.types.ggml_get_glu_op(glu), .glu_limit = ggml.impl.getOpParamsF32(glu, 3) };
                ggml.cuda.mmvq.mulMatVecQ(cuda_ctx, src(up, 0), src(up, 1), ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count = 3;
                break;
            }

            if (shouldFuseMulMatQ(up, gate, glu)) {
                const fusion_data: ggml.cuda.common.MmFusionArgsHost = .{ .gate = src(gate, 0), .x_scale = ggml.impl.getSrcScale(up, 0), .gate_scale = ggml.impl.getSrcScale(gate, 0), .glu_op = ggml.types.ggml_get_glu_op(glu), .glu_limit = ggml.impl.getOpParamsF32(glu, 3), .prec_src1 = ggml.ops.ggml_prec_get_src(up, 1) };
                ggml.cuda.mmq.mulMatQ(cuda_ctx, src(up, 0), src(up, 1), ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) return fused_node_count - 1;

    if (scaled_mm) return 0;

    // mul_mat + add
    for ([_]ggml.impl.ggml_c.enum_ggml_op{ ggml.impl.ggml_c.GGML_OP_MUL_MAT, ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID }) |op| {
        const bias_op: ggml.impl.ggml_c.enum_ggml_op = if (op == ggml.impl.ggml_c.GGML_OP_MUL_MAT) ggml.impl.ggml_c.GGML_OP_ADD else ggml.impl.ggml_c.GGML_OP_ADD_ID;

        if (!ggml.graph.canFuse(cgraph, i, &.{ op, bias_op })) continue;

        const mm_node = node(cgraph, i);
        const bias_node = node(cgraph, i + 1);

        var bias_tensor: *const ggml.impl.ggml_c.ggml_tensor = undefined;
        if (bias_op == ggml.impl.ggml_c.GGML_OP_ADD) {
            if (bias_node.src[0] == mm_node) {
                bias_tensor = src(bias_node, 1);
            } else if (bias_node.src[1] == mm_node) {
                bias_tensor = src(bias_node, 0);
            } else {
                continue;
            }
        } else {
            if (bias_node.src[0] != mm_node) continue;
            bias_tensor = src(bias_node, 1);
        }

        const ids = srcOpt(mm_node, 2);

        if (bias_op == ggml.impl.ggml_c.GGML_OP_ADD_ID and bias_node.src[2] != mm_node.src[2]) continue;
        if (bias_op == ggml.impl.ggml_c.GGML_OP_ADD and !ggml.types.ggml_are_same_shape(src(bias_node, 0), src(bias_node, 1))) continue;

        const fusion_data: ggml.cuda.common.MmFusionArgsHost = .{ .x_bias = bias_tensor };

        if (shouldFuseMulMatVecF(mm_node, null)) {
            ggml.cuda.mmvf.mulMatVecF(cuda_ctx, src(mm_node, 0), src(mm_node, 1), ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count = 2;
            break;
        }

        if (shouldFuseMulMatVecQ(mm_node)) {
            ggml.cuda.mmvq.mulMatVecQ(cuda_ctx, src(mm_node, 0), src(mm_node, 1), ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) return fused_node_count - 1;

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_RMS_NORM, ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_ROPE, ggml.impl.ggml_c.GGML_OP_VIEW, ggml.impl.ggml_c.GGML_OP_SET_ROWS }, &.{})) {
        ggml.cuda.rope.opRmsNormMulRopeFused(cuda_ctx, nd, node(cgraph, i + 1), node(cgraph, i + 2), node(cgraph, i + 4));
        return 4;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_RMS_NORM, ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_ROPE }, &.{})) {
        ggml.cuda.rope.opRmsNormMulRopeFused(cuda_ctx, nd, node(cgraph, i + 1), node(cgraph, i + 2), null);
        return 2;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_NORM, ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_ADD }, &.{})) {
        ggml.cuda.norm.opNorm(cuda_ctx, nd, node(cgraph, i + 1), node(cgraph, i + 2));
        return 2;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_NORM, ggml.impl.ggml_c.GGML_OP_MUL }, &.{})) {
        ggml.cuda.norm.opNorm(cuda_ctx, nd, node(cgraph, i + 1), null);
        return 1;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_RMS_NORM, ggml.impl.ggml_c.GGML_OP_MUL, ggml.impl.ggml_c.GGML_OP_ADD }, &.{})) {
        ggml.cuda.norm.opRmsNormFusedAdd(cuda_ctx, nd, node(cgraph, i + 1), node(cgraph, i + 2));
        return 2;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_RMS_NORM, ggml.impl.ggml_c.GGML_OP_MUL }, &.{})) {
        ggml.cuda.norm.opRmsNormFused(cuda_ctx, nd, node(cgraph, i + 1));
        return 1;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_RMS_NORM, ggml.impl.ggml_c.GGML_OP_SCALE }, &.{})) {
        ggml.cuda.norm.opRmsNormScaleFused(cuda_ctx, nd, node(cgraph, i + 1));
        return 1;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_SSM_CONV, ggml.impl.ggml_c.GGML_OP_ADD, ggml.impl.ggml_c.GGML_OP_UNARY }, &.{ggml.impl.ggml_c.GGML_UNARY_OP_SILU})) {
        ggml.cuda.ssm_conv.opSsmConv(cuda_ctx, nd, node(cgraph, i + 1), node(cgraph, i + 2));
        return 2;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_SSM_CONV, ggml.impl.ggml_c.GGML_OP_UNARY }, &.{ggml.impl.ggml_c.GGML_UNARY_OP_SILU})) {
        ggml.cuda.ssm_conv.opSsmConv(cuda_ctx, nd, null, node(cgraph, i + 1));
        return 1;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_MUL }, &.{ggml.impl.ggml_c.GGML_UNARY_OP_SILU}) or
        canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_MUL }, &.{ggml.impl.ggml_c.GGML_UNARY_OP_SIGMOID}) or
        canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_MUL }, &.{ggml.impl.ggml_c.GGML_UNARY_OP_SOFTPLUS}))
    {
        ggml.cuda.unary.opUnaryMul(cuda_ctx, nd, node(cgraph, i + 1));
        return 1;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_SQR }, &.{ggml.impl.ggml_c.GGML_UNARY_OP_RELU})) {
        ggml.cuda.unary.opReluSqr(cuda_ctx, nd, node(cgraph, i + 1));
        return 1;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_SCALE, ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_SCALE, ggml.impl.ggml_c.GGML_OP_DSV4_HC_POST }, &.{ggml.impl.ggml_c.GGML_UNARY_OP_SIGMOID})) {
        ggml.cuda.dsv4_hc.opDsv4HcPost(cuda_ctx, node(cgraph, i + 3), nd, node(cgraph, i + 2));
        return 3;
    }

    if (canFuse(cgraph, i, &.{ ggml.impl.ggml_c.GGML_OP_SCALE, ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_SCALE }, &.{ggml.impl.ggml_c.GGML_UNARY_OP_TANH})) {
        ggml.cuda.softcap.opSoftcap(cuda_ctx, node(cgraph, i + 2), nd);
        return 2;
    }

    return 0;
}

fn appendOps(buf: *[16]ggml.impl.ggml_c.enum_ggml_op, n: *usize, items: []const ggml.impl.ggml_c.enum_ggml_op) void {
    for (items) |x| {
        buf[n.*] = x;
        n.* += 1;
    }
}

/// `ggml_cuda_fusion_add_alloc_deps`'s `add_alloc_deps` lambda (fusion.cu:2486 @1579b0254):
/// keeps every node in `[start, last_node)` and each of its sources alive
/// until `nodes[last_node]`.
fn addAllocDeps(
    cgraph: *const ggml.impl.CGraph,
    params: *const ggml.impl.ggml_c.struct_ggml_backend_graph_optimize_params,
    start: usize,
    last_node: usize,
) void {
    const add_alloc_dep = params.add_alloc_dep.?;
    const user_data = params.user_data;
    const last = cgraph.nodes[last_node];
    var i = start;
    while (i < last_node) : (i += 1) {
        const n = cgraph.nodes[i].?;
        add_alloc_dep(user_data, n, last);
        for (n.src) |s| {
            if (s) |sp| add_alloc_dep(user_data, sp, last);
        }
    }
}

/// Ports `ggml_cuda_fusion_add_alloc_deps` (fusion.cu:2485 @1579b0254), called
/// from `graph_optimize` with its `add_alloc_deps` lambda.
///
/// Its first pass moves a shared expert's gate/up/GLU, wherever
/// it follows a routed expert's `MUL_MAT_ID`/`MUL_MAT_ID`/`GLU` before the
/// next routed pair, to right after it -- `std::rotate` of the nodes in
/// between -- so `tryFuse` sees the six nodes together, and keeps the
/// routed input and ids alive until the shared GLU.
///
/// Its second pass runs whether or not CUDA graphs are on. The
/// inputs of every gate/up/GLU `tryFuse` could send to the fused MMQ
/// kernel are kept alive until the GLU, so they cannot alias its output
/// (under op offload the weights are buffer copies). Every
/// MoE weighted reduction `tryFuse` would fuse reads its experts, router
/// weights and expert scale at the chain's last node, after the scheduler
/// thinks they are dead, so each is kept allocated until then through
/// `params.add_alloc_dep`. Every top-k MoE chain `tryFuse` would fuse
/// without a delayed softmax gets the same treatment: each of its nodes and
/// their sources are kept alive until the node *after* the chain. That is
/// `nodes[i + ops.size()]`, one past the chain's last node, as the C
/// indexes it -- `last_node` names the end of the range, not its last
/// element -- and it reads `nodes[n_nodes]` for a chain that ends the
/// graph, as the C does. Unlike `tryFuse`, the C checks no memory ranges
/// here.
pub fn fusionAddAllocDeps(cuda_ctx: *ggml.cuda.common.Context, cgraph: *ggml.impl.CGraph, params: *const ggml.impl.ggml_c.struct_ggml_backend_graph_optimize_params) void {
    const add_alloc_dep = params.add_alloc_dep.?;
    ggml.cuda.common.setDevice(cuda_ctx.device);
    {
        var r: c_int = 0;
        while (r + 5 < cgraph.n_nodes) : (r += 1) {
            if (cgraph.nodes[@intCast(r)].?.op != ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID) {
                continue;
            }
            var j: c_int = r + 3;
            while (j + 2 < cgraph.n_nodes) : (j += 1) {
                if (cgraph.nodes[@intCast(j)].?.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID and cgraph.nodes[@intCast(j + 1)].?.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph.nodes[@intCast(j)].?.op != ggml.impl.ggml_c.GGML_OP_MUL_MAT or !matchSharedExpert(cgraph, r, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std.mem.rotate(?*ggml.impl.ggml_c.ggml_tensor, cgraph.nodes[@intCast(r + 3)..@intCast(j + 3)], @intCast(j - (r + 3)));
                const up = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, cgraph.nodes[@intCast(r + 2)].?.src[1]);
                add_alloc_dep(params.user_data, up.src[1], cgraph.nodes[@intCast(r + 5)]);
                add_alloc_dep(params.user_data, up.src[2], cgraph.nodes[@intCast(r + 5)]);
                r += 5;
                break;
            }
        }
    }
    var i: c_int = 0;
    while (i < cgraph.n_nodes) : (i += 1) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph.n_nodes and cgraph.nodes[@intCast(i + 2)].?.op == ggml.impl.ggml_c.GGML_OP_GLU) {
            const glu = cgraph.nodes[@intCast(i + 2)].?;
            const gate: ?*const ggml.impl.ggml_c.ggml_tensor = glu.src[0];
            const up: ?*const ggml.impl.ggml_c.ggml_tensor = glu.src[1];
            const n0: ?*const ggml.impl.ggml_c.ggml_tensor = cgraph.nodes[@intCast(i)];
            const n1: ?*const ggml.impl.ggml_c.ggml_tensor = cgraph.nodes[@intCast(i + 1)];
            const ok = (gate == n0 and up == n1) or (gate == n1 and up == n0);
            if (ok and mulMatQFusionMatches(up.?, gate.?, glu, cuda_ctx.device)) {
                addAllocDeps(cgraph, params, @intCast(i), @intCast(i + 2));
                i += 2;
                continue;
            }
        }
        var match: MoeWeightedReductionMatch = .{};
        if (matchMoeWeightedReduction(cgraph, i, &match)) {
            add_alloc_dep(params.user_data, @constCast(match.experts.?), match.dst.?);
            add_alloc_dep(params.user_data, @constCast(match.weights.?), match.dst.?);
            if (match.expert_scale) |expert_scale| {
                add_alloc_dep(params.user_data, @constCast(expert_scale), match.dst.?);
            }
            i += match.node_count - 1;
        }

        const nd = cgraph.nodes[@intCast(i)].?;
        if (nd.op == ggml.impl.ggml_c.GGML_OP_UNARY or nd.op == ggml.impl.ggml_c.GGML_OP_SOFT_MAX or nd.op == ggml.impl.ggml_c.GGML_OP_ARGSORT) {
            var args: ggml.cuda.topk_moe.Args = .{};
            const can_fuse = topkMoeFusion(cgraph, i, &args);
            var ops_buf: [16]ggml.impl.ggml_c.enum_ggml_op = undefined;
            var n_ops: usize = 0;

            if (can_fuse and !args.delayed_softmax) {
                const logits = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, nd.src[0]);
                var out_nodes: [2]c_int = undefined; // nodes which can't be elided

                if (args.sigmoid) {
                    appendOps(&ops_buf, &n_ops, &.{ggml.impl.ggml_c.GGML_OP_UNARY});
                } else if (args.sqrt_softplus) {
                    appendOps(&ops_buf, &n_ops, &.{ ggml.impl.ggml_c.GGML_OP_UNARY, ggml.impl.ggml_c.GGML_OP_SQRT });
                } else {
                    appendOps(&ops_buf, &n_ops, &.{ggml.impl.ggml_c.GGML_OP_SOFT_MAX});
                }
                const i_probs = i + @as(c_int, @intCast(n_ops)) - 1; // last node of the gating activation

                if (args.prob_bias) {
                    appendOps(&ops_buf, &n_ops, &.{ ggml.impl.ggml_c.GGML_OP_RESHAPE, ggml.impl.ggml_c.GGML_OP_ADD, ggml.impl.ggml_c.GGML_OP_ARGSORT, ggml.impl.ggml_c.GGML_OP_VIEW, ggml.impl.ggml_c.GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    appendOps(&ops_buf, &n_ops, &.{ ggml.impl.ggml_c.GGML_OP_RESHAPE, ggml.impl.ggml_c.GGML_OP_ARGSORT, ggml.impl.ggml_c.GGML_OP_VIEW, ggml.impl.ggml_c.GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                const ids = cgraph.nodes[@intCast(out_nodes[0])].?;

                if (args.norm) {
                    appendOps(&ops_buf, &n_ops, &.{ ggml.impl.ggml_c.GGML_OP_RESHAPE, ggml.impl.ggml_c.GGML_OP_SUM_ROWS, if (args.norm_bias) ggml.impl.ggml_c.GGML_OP_SCALE else ggml.impl.ggml_c.GGML_OP_CLAMP, ggml.impl.ggml_c.GGML_OP_DIV, ggml.impl.ggml_c.GGML_OP_RESHAPE });
                }
                if (args.scale) {
                    appendOps(&ops_buf, &n_ops, &.{ggml.impl.ggml_c.GGML_OP_SCALE});
                }

                const n: c_int = @intCast(n_ops);
                const weights = cgraph.nodes[@intCast(i + n - 1)].?;
                out_nodes[1] = i + n - 1;

                if (ggml.graph.canFuseSubgraph(cgraph, i, ops_buf[0..n_ops], &out_nodes) and
                    ggml.cuda.topk_moe.shouldUseTopkMoe(nd, logits, weights, ids))
                {
                    addAllocDeps(cgraph, params, @intCast(i), @intCast(i + n));
                    i += n - 1;
                }
            }
        }
    }
}
