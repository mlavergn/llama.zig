//! Ops with more to them than one `op_f32` call: rms_norm and its fusions,
//! RoPE's constants, the recurrent and state-space kernels, the lightning
//! indexer, the optimizer steps.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` and
//! `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h` at v1.1.1
//! (`1579b0254`).

const std = @import("std");
const ggml = @import("../module.zig");
const stdlib = @import("stdlib");

fn at(cg: *const ggml.impl.CGraph, i: c_int) *ggml.impl.ggml_c.ggml_tensor {
    return cg.nodes[@intCast(i)].?;
}

fn f32Param(t: *const ggml.impl.ggml_c.ggml_tensor, i: usize) f32 {
    return @bitCast(t.op_params[i]);
}

/// Ports `ggml_vk_make_rope_constants` (ggml-vulkan.cpp:12812 @1579b0254).
pub fn makeRopeConstants(dst: *const ggml.impl.ggml_c.ggml_tensor, src0: *const ggml.impl.ggml_c.ggml_tensor, has_ff: bool, backprop: bool, set_rows_stride: u32) ggml.vulkan.push.Rope {
    const op = dst.op_params;
    const n_dims = op[1];
    const mode = op[2];
    const n_offs = op[15];
    const n_ctx_orig = op[4];
    const freq_base = f32Param(dst, 5);
    const freq_scale = f32Param(dst, 6);
    const ext_factor = f32Param(dst, 7);
    const attn_factor = f32Param(dst, 8);
    const beta_fast = f32Param(dst, 9);
    const beta_slow = f32Param(dst, 10);
    var sections: [4]i32 = .{ 0, 0, 0, 0 };
    if (mode & ggml.impl.ggml_c.GGML_ROPE_TYPE_MROPE != 0) sections = op[11..15].*;

    const is_imrope = mode == ggml.impl.ggml_c.GGML_ROPE_TYPE_IMROPE;

    var corr_dims: [2]f32 = undefined;
    ggml.ops.ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml.ops.ggml_rope_get_truncate(dst), &corr_dims);

    const theta_scale = stdlib.libm.powf(freq_base, -2.0 / @as(f32, @floatFromInt(n_dims)));

    const ts0 = ggml.types.ggml_type_size(src0.type);
    const tsd = ggml.types.ggml_type_size(dst.type);
    return .{
        .rope_mode = @bitCast(mode),
        .nrows = ggml.vulkan.ops.u32Of(ggml.types.ggml_nrows(src0)),
        .n_dims = @bitCast(n_dims),
        .n_offs = @bitCast(n_offs),
        .freq_scale = freq_scale,
        .freq_base = freq_base,
        .ext_factor = ext_factor,
        .attn_factor = attn_factor,
        .corr_dims = corr_dims,
        .theta_scale = theta_scale,
        .has_ff = @intFromBool(has_ff),
        .sections = sections,
        .is_imrope = @intFromBool(is_imrope),
        .is_back = @intFromBool(backprop),
        .set_rows_stride = set_rows_stride,
        .ne00 = ggml.vulkan.ops.u32Of(src0.ne[0]),
        .ne01 = ggml.vulkan.ops.u32Of(src0.ne[1]),
        .ne02 = ggml.vulkan.ops.u32Of(src0.ne[2]),
        .nb01 = @truncate(src0.nb[1] / ts0),
        .nb02 = @truncate(src0.nb[2] / ts0),
        .nb03 = @truncate(src0.nb[3] / ts0),
        .nb11 = @truncate(dst.nb[1] / tsd),
        .nb12 = @truncate(dst.nb[2] / tsd),
        .nb13 = @truncate(dst.nb[3] / tsd),
        .a_offset = 0, // filled in by init_pushconst_tensor_offsets
        .d_offset = 0,
    };
}

/// A tensor's binding the way the fused dispatches find it: through
/// pinned memory on a UMA device, its own buffer otherwise.
fn bindingOf(ctx: *const ggml.vulkan.context.BackendCtx, t: *const ggml.impl.ggml_c.ggml_tensor, buf: **ggml.vulkan.buffer.Buffer, offset: *usize) void {
    if (ctx.device.uma) {
        if (ggml.vulkan.buffer.hostGet(ctx.device, t.data, offset)) |b| {
            buf.* = b;
            return;
        }
    }
    buf.* = ggml.vulkan.buffer.tensorBuffer(t);
    offset.* = ggml.vulkan.buffer.tensorOffset(t) + t.view_offs;
}

/// Ports `ggml_vk_rms_norm_push_constants` (ggml-vulkan-push-constants.h:1263 @1579b0254).
fn rmsNormPushConstants(src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *const ggml.impl.ggml_c.ggml_tensor, eps: f32, num_partials: u32) ggml.vulkan.push.Binary {
    return ggml.vulkan.ops.binaryPc(ggml.vulkan.ops.u32Of(ggml.types.ggml_nelements(src0)), src0, src1, dst, eps, 0, @bitCast(num_partials));
}

/// Ports `ggml_vk_rms_norm_finish` (ggml-vulkan.cpp:12859 @1579b0254).
fn rmsNormFinish(ctx: *ggml.vulkan.context.BackendCtx, src0: *const ggml.impl.ggml_c.ggml_tensor) void {
    if (ctx.do_add_rms_partials_offset_calculation) {
        ctx.prealloc_size_add_rms_partials_offset += ggml.vulkan.ops.rmsPartialsSize(ctx, src0);
        ctx.do_add_rms_partials = false;
        ctx.do_add_rms_partials_offset_calculation = false;
    }
}

/// Ports `ggml_vk_rms_norm` (ggml-vulkan.cpp:12867 @1579b0254): plain, or
/// heading whichever fusion `fused_rms_norm_mode` names -- MUL; MUL and ADD
/// (and a second MUL); MUL and ROPE (and the SET_ROWS a view of the rope
/// feeds); or the SET_ROWS a view of the norm feeds.
pub fn rmsNorm(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, cgraph: *const ggml.impl.CGraph, node_idx: c_int) void {
    const rms = at(cgraph, node_idx);
    const src0: *const ggml.impl.ggml_c.ggml_tensor = rms.src[0];
    const eps = f32Param(rms, 0);
    const mode = ctx.fused_rms_norm_mode;

    if (mode == .view_set_rows) {
        ggml.impl.assert(ctx.num_additional_fused_ops == 2, "ctx->num_additional_fused_ops == 2");
        const set_rows = at(cgraph, node_idx + 2);
        const indices: *const ggml.impl.ggml_c.ggml_tensor = set_rows.src[1];
        var pc = rmsNormPushConstants(src0, src0, set_rows, eps, 0);
        ggml.vulkan.ops.initPushconstTensorOffsets(ctx, &pc, src0, src0, null, null, set_rows);

        const pipeline = (if (set_rows.type == ggml.impl.ggml_c.GGML_TYPE_F16) ctx.device.pipeline_rms_norm_set_rows_f32_f16 else ctx.device.pipeline_rms_norm_set_rows_f32_f32).?;
        ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);
        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{
            ggml.vulkan.context.tensorSubbuffer(ctx, src0, true),
            ggml.vulkan.context.tensorSubbuffer(ctx, src0, true),
            ggml.vulkan.context.tensorSubbuffer(ctx, set_rows, true),
            ggml.vulkan.context.tensorSubbuffer(ctx, indices, false),
        }, &pc, .{
            ggml.vulkan.ops.u32Of(src0.ne[1]),
            @min(ggml.vulkan.ops.u32Of(src0.ne[2]), ctx.device.properties.limits.maxComputeWorkGroupCount[1]),
            @min(ggml.vulkan.ops.u32Of(src0.ne[3]), ctx.device.properties.limits.maxComputeWorkGroupCount[2]),
        });
        rmsNormFinish(ctx, src0);
        return;
    }

    if (mode == .mul_add or mode == .mul_add_mul) {
        const mul = at(cgraph, node_idx + 1);
        const add = at(cgraph, node_idx + 2);
        const weight: *const ggml.impl.ggml_c.ggml_tensor = if (mul.src[0] == rms) mul.src[1] else mul.src[0];
        const residual: *const ggml.impl.ggml_c.ggml_tensor = if (add.src[0] == mul) add.src[1] else add.src[0];
        const do_post_multiply = mode == .mul_add_mul;
        ggml.impl.assert(ctx.num_additional_fused_ops == @as(c_int, if (do_post_multiply) 3 else 2), "ctx->num_additional_fused_ops == (do_post_multiply ? 3 : 2)");
        const dst = if (do_post_multiply) at(cgraph, node_idx + 3) else add;
        const post_scale: *const ggml.impl.ggml_c.ggml_tensor = if (do_post_multiply) (if (dst.src[0] == add) dst.src[1] else dst.src[0]) else src0;

        const num_partials: u32 = if (ctx.do_add_rms_partials) ggml.vulkan.ops.rmsNumPartials(ctx, dst) else 0;
        var pc = rmsNormPushConstants(src0, weight, dst, eps, num_partials);
        ggml.vulkan.ops.initPushconstTensorOffsets(ctx, &pc, src0, weight, residual, post_scale, dst);

        const dev = ctx.device;
        var pipeline: *ggml.vulkan.pipeline.Pipeline = undefined;
        if (ctx.do_add_rms_partials) {
            ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src0->type == GGML_TYPE_F32");
            pipeline = (if (do_post_multiply) dev.pipeline_rms_norm_mul_add_mul_partials_f32 else dev.pipeline_rms_norm_mul_add_partials_f32).?;
        } else {
            const src0_bf16 = src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16;
            const residual_bf16 = residual.type == ggml.impl.ggml_c.GGML_TYPE_BF16;
            pipeline = ggml.vulkan.op_pipeline.rmsNormPipeline(&dev.pipeline_rms_norm_mul_add[@intFromBool(src0_bf16)][@intFromBool(residual_bf16)][@intFromBool(do_post_multiply)], src0.ne[0]).?;
        }
        ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);
        if (ctx.do_add_rms_partials) {
            ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{
                ggml.vulkan.context.tensorSubbuffer(ctx, src0, true),
                ggml.vulkan.context.tensorSubbuffer(ctx, weight, true),
                ggml.vulkan.context.tensorSubbuffer(ctx, dst, true),
                ggml.vulkan.context.subbuffer(ctx, ctx.prealloc_add_rms_partials.?, ctx.prealloc_size_add_rms_partials_offset),
                ggml.vulkan.context.tensorSubbuffer(ctx, residual, false),
                ggml.vulkan.context.tensorSubbuffer(ctx, post_scale, false),
            }, &pc, .{ ggml.vulkan.ops.u32Of(@divTrunc(src0.ne[0] + 127, 128)), 1, 1 });
        } else {
            ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{
                ggml.vulkan.context.tensorSubbuffer(ctx, src0, true),
                ggml.vulkan.context.tensorSubbuffer(ctx, weight, true),
                ggml.vulkan.context.tensorSubbuffer(ctx, dst, true),
                ggml.vulkan.context.tensorSubbuffer(ctx, residual, false),
                ggml.vulkan.context.tensorSubbuffer(ctx, post_scale, false),
            }, &pc, .{
                ggml.vulkan.ops.u32Of(src0.ne[1]),
                @min(ggml.vulkan.ops.u32Of(src0.ne[2]), ctx.device.properties.limits.maxComputeWorkGroupCount[1]),
                @min(ggml.vulkan.ops.u32Of(src0.ne[3]), ctx.device.properties.limits.maxComputeWorkGroupCount[2]),
            });
        }
        rmsNormFinish(ctx, src0);
        return;
    }

    var dst: *ggml.impl.ggml_c.ggml_tensor = undefined;
    var src1: *const ggml.impl.ggml_c.ggml_tensor = undefined;
    if (mode != .count) {
        const mul = at(cgraph, node_idx + 1);
        dst = mul;
        src1 = if (mul.src[0] == rms) mul.src[1] else mul.src[0];
    } else {
        dst = rms;
        src1 = src0;
    }

    const num_partials: u32 = if (ctx.do_add_rms_partials) ggml.vulkan.ops.rmsNumPartials(ctx, dst) else 0;
    const bin = rmsNormPushConstants(src0, src1, dst, eps, num_partials);

    if (mode == .mul_rope or mode == .mul_rope_view_set_rows) {
        const max_tensors = 7;
        var tensors: [max_tensors]?*const ggml.impl.ggml_c.ggml_tensor = @splat(null);

        const mul = at(cgraph, node_idx + 1);
        const rope = at(cgraph, node_idx + 2);
        const other_src: *const ggml.impl.ggml_c.ggml_tensor = if (mul.src[0] == rms) mul.src[1] else mul.src[0];
        const do_set_rows = mode == .mul_rope_view_set_rows;
        ggml.impl.assert(ctx.num_additional_fused_ops == @as(c_int, if (do_set_rows) 4 else 2), "ctx->num_additional_fused_ops == (do_set_rows ? 4 : 2)");

        tensors[0] = rms.src[0];
        tensors[1] = other_src;
        tensors[2] = mul;
        tensors[3] = rope.src[1]; // pos
        tensors[4] = rope.src[2]; // ff
        const t5 = at(cgraph, node_idx + ctx.num_additional_fused_ops); // dst
        tensors[5] = t5;
        tensors[6] = if (do_set_rows) t5.src[1] else null;
        const set_rows_stride: u32 = if (do_set_rows) @truncate(t5.nb[1] / ggml.types.ggml_type_size(t5.type)) else 0;

        var pc: ggml.vulkan.push.RmsNormMulRope = .{};
        pc.bin = bin;
        pc.rope = makeRopeConstants(rope, rope.src[0], tensors[4] != null, false, set_rows_stride);

        const pipelines = if (t5.type == ggml.impl.ggml_c.GGML_TYPE_F16) &ctx.device.pipeline_rms_norm_mul_rope_f32_f16 else &ctx.device.pipeline_rms_norm_mul_rope_f32_f32;
        const pipeline = ggml.vulkan.op_pipeline.rmsNormPipeline(pipelines, src0.ne[0]).?;
        ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

        var buf: [max_tensors]*ggml.vulkan.buffer.Buffer = undefined;
        var offset: [max_tensors]usize = undefined;
        for (0..max_tensors) |i| {
            const t = tensors[i] orelse {
                // If any remaining descriptors are unused, just point them at src[0]
                buf[i] = buf[0];
                offset[i] = 0;
                continue;
            };
            offset[i] = 0;
            bindingOf(ctx, t, &buf[i], &offset[i]);
        }

        // a_offset is unused (the fused path reads from shared memory), but the rope/set_rows dst can be misaligned.
        // Round the binding offset down to the storage buffer alignment; the in-element shift goes in pc.rope.d_offset.
        pc.rope.d_offset = ggml.vulkan.context.getMisalignBytes(ctx, t5) / ggml.vulkan.ops.typeSize(t5);
        offset[5] &= ~(@as(usize, @intCast(ctx.device.properties.limits.minStorageBufferOffsetAlignment)) - 1);

        const s = rms.src[0].*;
        var subs: [max_tensors]ggml.vulkan.buffer.Subbuffer = undefined;
        for (&subs, 0..) |*sb, i| sb.* = ggml.vulkan.context.subbuffer(ctx, buf[i], offset[i]);
        var elements: [3]u32 = .{ ggml.vulkan.ops.u32Of(s.ne[1]), ggml.vulkan.ops.u32Of(s.ne[2]), ggml.vulkan.ops.u32Of(s.ne[3]) };
        elements[1] = @min(elements[1], ctx.device.properties.limits.maxComputeWorkGroupCount[1]);
        elements[2] = @min(elements[2], ctx.device.properties.limits.maxComputeWorkGroupCount[2]);
        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &subs, &pc, elements);
    } else {
        ggml.impl.assert(mode == .mul or mode == .count, "ctx->fused_rms_norm_mode == RMS_NORM_MUL || ctx->fused_rms_norm_mode == RMS_NORM_COUNT");
        ggml.vulkan.ops.opF32(ctx, subctx, src0, src1, null, null, dst, ggml.impl.ggml_c.GGML_OP_RMS_NORM, bin);
    }

    rmsNormFinish(ctx, src0);
}

/// Ports `ggml_vk_op_f32_wkv` (ggml-vulkan.cpp:12031 @1579b0254) with
/// `ggml_vk_rwkv_wkv6` and `ggml_vk_rwkv_wkv7` (ggml-vulkan.cpp:12072, 12090 @1579b0254).
pub fn rwkvWkv(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, dst: *ggml.impl.ggml_c.ggml_tensor, version: u32) void {
    ggml.impl.assert(version == 6 or version == 7, "version == 6 || version == 7");
    const num_srcs: usize = if (version == 6) 6 else 7;
    const s0 = dst.src[0].*;
    const pc: ggml.vulkan.push.RwkvWkv6 = .{
        .B = ggml.vulkan.ops.u32Of(dst.src[num_srcs - 1].*.ne[1]), // n_seqs
        .T = ggml.vulkan.ops.u32Of(s0.ne[2]), // seq_length
        .C = ggml.vulkan.ops.u32Of(dst.ne[0]), // n_embed
        .H = ggml.vulkan.ops.u32Of(s0.ne[1]), // n_heads
    };
    for (0..num_srcs) |i| ggml.impl.assert(!ggml.types.ggml_is_quantized(dst.src[i].*.type), "!ggml_is_quantized(dst->src[i]->type)");
    ggml.impl.assert(dst.buffer != null, "dst->buffer != nullptr");

    const pipeline = ggml.vulkan.op_pipeline.getPipeline(ctx, dst.src[0], dst.src[1], dst.src[2], dst, dst.op) orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    var bufs: [8]ggml.vulkan.buffer.Subbuffer = undefined;
    for (0..num_srcs) |i| bufs[i] = ggml.vulkan.context.tensorSubbuffer(ctx, dst.src[i], false);
    bufs[num_srcs] = ggml.vulkan.context.tensorSubbuffer(ctx, dst, false);
    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, bufs[0 .. num_srcs + 1], &pc, .{ pc.B *% pc.H, 1, 1 });
}

/// Ports `ggml_vk_gated_linear_attn` (ggml-vulkan.cpp:12108 @1579b0254).
pub fn gatedLinearAttn(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const s0 = dst.src[0].*;
    const n_seqs = ggml.vulkan.ops.u32Of(dst.src[4].*.ne[1]);
    const n_heads = ggml.vulkan.ops.u32Of(s0.ne[1]);
    ggml.impl.assert(dst.buffer != null, "dst->buffer != nullptr");
    const pipeline = ggml.vulkan.op_pipeline.getPipeline(ctx, dst.src[0], dst.src[1], dst.src[2], dst, dst.op) orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    var bufs: [6]ggml.vulkan.buffer.Subbuffer = undefined;
    for (0..5) |i| bufs[i] = ggml.vulkan.context.tensorSubbuffer(ctx, dst.src[i], false);
    bufs[5] = ggml.vulkan.context.tensorSubbuffer(ctx, dst, false);
    const pc: ggml.vulkan.push.GatedLinearAttn = .{ .B = n_seqs, .T = ggml.vulkan.ops.u32Of(s0.ne[2]), .C = ggml.vulkan.ops.u32Of(dst.ne[0]), .H = n_heads, .scale = f32Param(dst, 0) };
    // (uint32_t)(n_seqs * n_heads) of two size_t
    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &bufs, &pc, .{ ggml.vulkan.ops.u32Of(@as(i64, @intCast(dst.src[4].*.ne[1])) *% s0.ne[1]), 1, 1 });
}

/// Ports `ggml_vk_lightning_indexer` (ggml-vulkan.cpp:12143 @1579b0254): one
/// score per (kv cell, token, stream) from the indexer's q, k, head weights
/// and mask.
pub fn lightningIndexer(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const q: *const ggml.impl.ggml_c.ggml_tensor = dst.src[0];
    const k: *const ggml.impl.ggml_c.ggml_tensor = dst.src[1];
    const w: *const ggml.impl.ggml_c.ggml_tensor = dst.src[2];
    const mk: *const ggml.impl.ggml_c.ggml_tensor = dst.src[3];

    const pipeline = ggml.vulkan.op_pipeline.getPipeline(ctx, q, k, w, dst, dst.op) orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");

    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const n_kv = ggml.vulkan.ops.u32Of(k.ne[2]);
    const n_heads = ggml.vulkan.ops.u32Of(q.ne[1]);
    const n_tokens = ggml.vulkan.ops.u32Of(q.ne[2]);
    const n_streams = ggml.vulkan.ops.u32Of(q.ne[3]);
    const n_masks = ggml.vulkan.ops.u32Of(mk.ne[3]);

    // one workgroup per tile of 64 keys and 8 tokens, see lightning_indexer.comp
    const n_tiles_kv = ggml.vulkan.ops.ceilDiv(n_kv, 64);
    const n_tiles_t = ggml.vulkan.ops.ceilDiv(n_tokens, 8);

    // q, w and dst are f32 and m is f16, so their strides are passed in elements;
    // k may be quantized, so its strides stay in bytes
    const f = @sizeOf(f32);
    const h = @sizeOf(ggml.impl.ggml_c.ggml_fp16_t);
    const pc: ggml.vulkan.push.LightningIndexer = .{
        .n_kv = n_kv,
        .n_heads = n_heads,
        .n_tokens = n_tokens,
        .n_masks = n_masks,
        .q_nb1 = ggml.vulkan.ops.u32Of(q.nb[1] / f),
        .q_nb2 = ggml.vulkan.ops.u32Of(q.nb[2] / f),
        .q_nb3 = ggml.vulkan.ops.u32Of(q.nb[3] / f),
        .k_nb2 = ggml.vulkan.ops.u32Of(k.nb[2]),
        .k_nb3 = ggml.vulkan.ops.u32Of(k.nb[3]),
        .w_nb1 = ggml.vulkan.ops.u32Of(w.nb[1] / f),
        .w_nb3 = ggml.vulkan.ops.u32Of(w.nb[3] / f),
        .m_nb1 = ggml.vulkan.ops.u32Of(mk.nb[1] / h),
        .m_nb3 = ggml.vulkan.ops.u32Of(mk.nb[3] / h),
        .d_nb1 = ggml.vulkan.ops.u32Of(dst.nb[1] / f),
        .d_nb3 = ggml.vulkan.ops.u32Of(dst.nb[3] / f),
    };

    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{
        ggml.vulkan.context.tensorSubbuffer(ctx, q, false),
        ggml.vulkan.context.tensorSubbuffer(ctx, k, false),
        ggml.vulkan.context.tensorSubbuffer(ctx, w, false),
        ggml.vulkan.context.tensorSubbuffer(ctx, mk, false),
        ggml.vulkan.context.tensorSubbuffer(ctx, dst, false),
    }, &pc, .{ n_tiles_kv, n_tiles_t, n_streams });
}

/// Ports `ggml_vk_gated_delta_net` (ggml-vulkan.cpp:12192 @1579b0254): the
/// recurrent scan, or for long enough sequences of scalar-gated heads of
/// 128 the chunked coopmat shaders -- V=32 (coopmat2), 32, 64 or 128 values
/// per workgroup, V=128 mirroring its state through `prealloc_x` -- and,
/// with the replay sources of `ggml_gated_delta_net_ext`, pending tokens
/// applied first.
pub fn gatedDeltaNet(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src_q: *const ggml.impl.ggml_c.ggml_tensor = dst.src[0];
    const src_k: *const ggml.impl.ggml_c.ggml_tensor = dst.src[1];
    const src_v: *const ggml.impl.ggml_c.ggml_tensor = dst.src[2];
    const src_beta: *const ggml.impl.ggml_c.ggml_tensor = dst.src[4];
    ggml.impl.assert(dst.buffer != null, "dst->buffer != nullptr");

    const S_v = ggml.vulkan.ops.u32Of(src_v.ne[0]);
    const H = ggml.vulkan.ops.u32Of(src_v.ne[1]);
    const n_tokens = ggml.vulkan.ops.u32Of(src_v.ne[2]);
    const n_seqs = ggml.vulkan.ops.u32Of(src_v.ne[3]);
    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const K: u32 = @bitCast(dst.op_params[0]);
    const s_off = S_v *% H *% n_tokens *% n_seqs;

    const dev = ctx.device;
    const src_g: *const ggml.impl.ggml_c.ggml_tensor = dst.src[3];
    const replay = dst.src[6] != null;
    const keep = replay and dst.op_params[2] != 0;
    const ri = @intFromBool(replay);
    const cm = dev.pipeline_gated_delta_net_cm[ri];
    const cm_v32 = dev.pipeline_gated_delta_net_cm_v32[ri];
    const cm_v128 = dev.pipeline_gated_delta_net_cm_v128[ri];
    const rdna3 = dev.architecture == .amd_rdna3;
    // RDNA3: the scan is faster below ~4k tokens
    const cm_min_tokens: u32 = if (rdna3) 4096 else 64;
    const use_cm = (cm != null or cm_v32 != null or cm_v128 != null) and
        src_g.ne[0] == 1 and S_v == 128 and src_q.ne[0] == 128 and K == 1 and n_tokens >= cm_min_tokens and !keep;

    const use_cm2 = use_cm and dev.coopmat2;
    const have_v64 = cm != null;
    var use_v32 = use_cm and !use_cm2 and !have_v64 and cm_v32 != null;
    var use_v128 = use_cm and !use_cm2 and !have_v64 and !use_v32;
    const nsm = dev.shader_core_count;
    if (use_cm and !use_cm2 and have_v64 and nsm != 0) {
        const wg64 = 2 *% H *% n_seqs;
        // V=32 only pays off while V=64 leaves at least half the cores idle
        use_v32 = cm_v32 != null and 2 *% wg64 <= nsm;
        // Strix Halo favors V=64 at equal CU fill.
        if (!rdna3 and !use_v32 and cm_v128 != null) {
            const wg128 = H *% n_seqs;
            const waves64 = (wg64 +% nsm -% 1) / nsm;
            const waves128 = (wg128 +% nsm -% 1) / nsm;
            // prefer v128 when occupancy (wgs / (waves * nsm)) is at least as good
            use_v128 = @as(u64, wg128) * waves64 >= @as(u64, wg64) * waves128;
        }
    }

    const cm_V: u32 = if (use_cm2) ggml.vulkan.device.gdn_cm2_v else if (use_v128) 128 else if (use_v32) 32 else ggml.vulkan.device.gdn_cm_v;

    const pipeline = (if (use_v128)
        cm_v128
    else if (use_v32)
        cm_v32
    else if (use_cm)
        cm
    else
        ggml.vulkan.op_pipeline.getPipeline(ctx, dst.src[0], dst.src[1], dst.src[2], dst, dst.op)) orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const dst_buf = ggml.vulkan.context.tensorSubbuffer(ctx, dst, false);
    var src_buf: [10]ggml.vulkan.buffer.Subbuffer = undefined;
    for (0..10) |i| {
        // the replay sources 6..9 bind q when the op has no replay
        const t: *const ggml.impl.ggml_c.ggml_tensor = if (dst.src[i]) |s| s else src_q;
        src_buf[i] = ggml.vulkan.context.tensorSubbuffer(ctx, t, false);
    }

    var mirror_buf: ggml.vulkan.buffer.Subbuffer = .{};
    if (use_v128) {
        const LDP = ggml.vulkan.device.gdn_cm_ldp;
        const blocks = (S_v / cm_V) *% n_seqs *% H;
        const scratch_size: usize = @as(usize, blocks) *% LDP *% cm_V *% 2 *% @sizeOf(u16);
        if (ctx.prealloc_size_x < scratch_size) {
            ctx.prealloc_size_x = scratch_size;
            ggml.vulkan.nodes.preallocateBuffers(ctx, subctx);
        }
        if (ctx.prealloc_x_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
        mirror_buf = .{ .buffer = ctx.prealloc_x, .offset = 0, .size = ctx.prealloc_x.?.size };
    }

    // replay of pending tokens, see ggml_gated_delta_net_ext
    const src_pk: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[6];
    const src_pv: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[7];
    const src_pgb: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[8];

    const f = @sizeOf(f32);
    const pc: ggml.vulkan.push.GatedDeltaNet = .{
        .H = H,
        .n_tokens = n_tokens,
        .n_seqs = n_seqs,
        .s_off = s_off,
        .sq1 = @truncate(src_q.nb[1] / f),
        .sq2 = @truncate(src_q.nb[2] / f),
        .sq3 = @truncate(src_q.nb[3] / f),
        .sk1 = @truncate(src_k.nb[1] / f),
        .sk2 = @truncate(src_k.nb[2] / f),
        .sk3 = @truncate(src_k.nb[3] / f),
        .sv1 = @truncate(src_v.nb[1] / f),
        .sv2 = @truncate(src_v.nb[2] / f),
        .sv3 = @truncate(src_v.nb[3] / f),
        .sb1 = @truncate(src_beta.nb[1] / f),
        .sb2 = @truncate(src_beta.nb[2] / f),
        .sb3 = @truncate(src_beta.nb[3] / f),
        .neq1 = ggml.vulkan.ops.u32Of(src_q.ne[1]),
        .rq3 = ggml.vulkan.ops.u32Of(@divTrunc(src_v.ne[3], src_q.ne[3])),
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(S_v))),
        .K = K,
        .n_pend = if (src_pk != null) @bitCast(dst.op_params[1]) else 0,
        .keep = if (src_pk != null) @bitCast(dst.op_params[2]) else 0,
        .spk1 = if (src_pk) |t| @truncate(t.nb[1] / f) else 0,
        .spk2 = if (src_pk) |t| @truncate(t.nb[2] / f) else 0,
        .spk3 = if (src_pk) |t| @truncate(t.nb[3] / f) else 0,
        .spv1 = if (src_pv) |t| @truncate(t.nb[1] / f) else 0,
        .spv2 = if (src_pv) |t| @truncate(t.nb[2] / f) else 0,
        .spv3 = if (src_pv) |t| @truncate(t.nb[3] / f) else 0,
        .spg1 = if (src_pgb) |t| @truncate(t.nb[1] / f) else 0,
        .spg2 = if (src_pgb) |t| @truncate(t.nb[2] / f) else 0,
        .spg3 = if (src_pgb) |t| @truncate(t.nb[3] / f) else 0,
    };

    const groups: [3]u32 = if (use_cm) .{ S_v / cm_V, n_seqs, H } else .{ H, n_seqs, S_v };
    const b = &src_buf;
    if (use_v128 and replay) {
        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ b[0], b[1], b[2], b[3], b[4], b[5], dst_buf, b[6], b[7], b[8], b[9], mirror_buf }, &pc, groups);
    } else if (use_v128) {
        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ b[0], b[1], b[2], b[3], b[4], b[5], dst_buf, mirror_buf }, &pc, groups);
    } else if (use_cm and !replay) {
        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ b[0], b[1], b[2], b[3], b[4], b[5], dst_buf }, &pc, groups);
    } else {
        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ b[0], b[1], b[2], b[3], b[4], b[5], dst_buf, b[6], b[7], b[8], b[9] }, &pc, groups);
    }
    if (use_v128) ctx.prealloc_x_need_sync = true;
}

/// Ports `ggml_vk_ssm_scan` (ggml-vulkan.cpp:12344 @1579b0254): Mamba-2
/// only. With 8 or more tokens, no K and vec4-aligned x, B and C, the
/// chunked prefill shader takes it, or with 32 or more the coopmat2 one,
/// where the device has them; each source binds at its aligned offset and
/// the shader adds the rest.
pub fn ssmScan(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = dst.src[0].*;
    const src1 = dst.src[1].*;
    const src2 = dst.src[2].*;
    const src3 = dst.src[3].*;
    const src4 = dst.src[4].*;
    const src5 = dst.src[5].*;
    ggml.impl.assert(dst.buffer != null, "dst->buffer != nullptr");

    const head_dim = ggml.vulkan.ops.u32Of(src0.ne[1]);
    const n_head = ggml.vulkan.ops.u32Of(src1.ne[1]);
    const n_group = ggml.vulkan.ops.u32Of(src4.ne[1]);
    const n_tok = ggml.vulkan.ops.u32Of(src1.ne[2]);
    const n_seq = ggml.vulkan.ops.u32Of(src1.ne[3]);

    const is_mamba2 = src3.nb[1] == @sizeOf(f32);
    ggml.impl.assert(is_mamba2, "is_mamba2");

    // The shaders add each source's offset from its aligned binding.
    // A missing source binds an empty subbuffer; the C++ stops at the first.
    const dst_buf = ggml.vulkan.context.tensorSubbuffer(ctx, dst, false);
    var src_buf: [7]ggml.vulkan.buffer.Subbuffer = @splat(.{});
    var src_off: [7]u32 = @splat(0);
    var i: usize = 0;
    while (i < 7 and dst.src[i] != null) : (i += 1) {
        src_buf[i] = ggml.vulkan.context.tensorSubbuffer(ctx, dst.src[i], true);
        src_off[i] = ggml.vulkan.context.getMisalignBytes(ctx, dst.src[i]);
    }

    const d_state = ggml.vulkan.ops.u32Of(src0.ne[0]);
    const K: u32 = @bitCast(dst.op_params[0]);

    // The prefill shaders read x, B and C as vec4.
    const vec4Aligned = struct {
        fn f(d: *const ggml.impl.ggml_c.ggml_tensor, off: *const [7]u32, idx: usize) bool {
            const t = d.src[idx].*;
            return off[idx] % 16 == 0 and t.nb[2] % 16 == 0 and t.nb[3] % 16 == 0;
        }
    }.f;
    const vec4 = head_dim % 4 == 0 and vec4Aligned(dst, &src_off, 1) and vec4Aligned(dst, &src_off, 4) and vec4Aligned(dst, &src_off, 5);
    var pipeline = ggml.vulkan.op_pipeline.getPipeline(ctx, dst.src[0], dst.src[1], dst.src[2], dst, dst.op);
    var prefill_rows: u32 = 0;
    if (vec4 and K <= 1 and n_tok >= 8) {
        const dev = ctx.device;
        const cm2: ?*ggml.vulkan.pipeline.Pipeline = if (d_state == 96) dev.pipeline_ssm_scan_cm2_f32_d96 else if (d_state == 128) dev.pipeline_ssm_scan_cm2_f32_d128 else null;
        const prefill: ?*ggml.vulkan.pipeline.Pipeline = if (d_state == 96) dev.pipeline_ssm_scan_prefill_f32_d96 else if (d_state == 128) dev.pipeline_ssm_scan_prefill_f32_d128 else if (d_state == 256) dev.pipeline_ssm_scan_prefill_f32_d256 else null;
        if (n_tok >= ggml.vulkan.shaders.ssm_cm2_t and cm2 != null) {
            pipeline = cm2;
            prefill_rows = ggml.vulkan.shaders.ssm_cm2_rows;
        } else if (prefill != null) {
            pipeline = prefill;
            prefill_rows = ggml.vulkan.shaders.ssmScanPrefillRows(d_state);
        }
    }
    const p = pipeline orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");
    ggml.vulkan.context.requestDescriptorSets(ctx, p, 1);

    const s_off: i64 = ggml.types.ggml_nelements(dst.src[1]) * @sizeOf(f32);
    const pc: ggml.vulkan.push.SsmScan = .{
        .nb02 = @truncate(src0.nb[2]),
        .nb03 = @truncate(src0.nb[3]),
        .nb12 = @truncate(src1.nb[2]),
        .nb13 = @truncate(src1.nb[3]),
        .nb21 = @truncate(src2.nb[1]),
        .nb22 = @truncate(src2.nb[2]),
        .nb31 = @truncate(src3.nb[1]),
        .nb42 = @truncate(src4.nb[2]),
        .nb43 = @truncate(src4.nb[3]),
        .nb52 = @truncate(src5.nb[2]),
        .nb53 = @truncate(src5.nb[3]),
        .off0 = src_off[0],
        .off1 = src_off[1],
        .off2 = src_off[2],
        .off3 = src_off[3],
        .off4 = src_off[4],
        .off5 = src_off[5],
        .off6 = src_off[6],
        .s_off = ggml.vulkan.ops.u32Of(s_off),
        .n_head = n_head,
        .d_head = head_dim,
        .n_group = n_group,
        .n_tok = n_tok,
        .n_seq = n_seq,
        .K = K,
    };

    var elements: [3]u32 = undefined;
    if (prefill_rows != 0) {
        elements = .{ ggml.vulkan.ops.ceilDiv(head_dim, prefill_rows), n_head, n_seq };
    } else {
        const num_subgroups = (if (d_state == 96) 128 else d_state) / ctx.device.subgroup_size;
        elements = .{ ggml.vulkan.ops.ceilDiv(n_head *% head_dim, num_subgroups), n_seq, 1 };
    }

    ggml.vulkan.context.dispatch(ctx, subctx, p, &.{ src_buf[0], src_buf[1], src_buf[2], src_buf[3], src_buf[4], src_buf[5], src_buf[6], dst_buf }, &pc, elements);
}

/// Ports `ggml_vk_ssm_conv` (ggml-vulkan.cpp:12429 @1579b0254): plain, or
/// fused with SILU, or with a bias ADD and SILU.
pub fn ssmConv(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, cgraph: *const ggml.impl.CGraph, node_idx: c_int) void {
    const conv = at(cgraph, node_idx);
    const src0 = conv.src[0].*;
    const src1 = conv.src[1].*;

    var dst: *ggml.impl.ggml_c.ggml_tensor = conv;
    var bias: ?*const ggml.impl.ggml_c.ggml_tensor = null;
    if (ctx.num_additional_fused_ops == 1) {
        dst = at(cgraph, node_idx + 1); // silu
    } else if (ctx.num_additional_fused_ops == 2) {
        const add = at(cgraph, node_idx + 1);
        bias = if (add.src[0] == conv) add.src[1] else add.src[0];
        dst = at(cgraph, node_idx + 2); // silu
    }
    // The shader always declares 4 bindings; bind src0 as a dummy when bias isn't fused.
    const src2: *const ggml.impl.ggml_c.ggml_tensor = bias orelse conv.src[0];

    ggml.vulkan.ops.opF32(ctx, subctx, conv.src[0], conv.src[1], src2, null, dst, ggml.impl.ggml_c.GGML_OP_SSM_CONV, ggml.vulkan.push.SsmConv{
        .nb01 = @truncate(src0.nb[1]),
        .nb02 = @truncate(src0.nb[2]),
        .nb11 = @truncate(src1.nb[1]),
        .dst_nb0 = @truncate(dst.nb[0]),
        .dst_nb1 = @truncate(dst.nb[1]),
        .dst_nb2 = @truncate(dst.nb[2]),
        .nc = ggml.vulkan.ops.u32Of(src1.ne[0]),
        .ncs = ggml.vulkan.ops.u32Of(src0.ne[0]),
        .nr = ggml.vulkan.ops.u32Of(src0.ne[1]),
        .n_t = ggml.vulkan.ops.u32Of(dst.ne[1]),
        .n_s = ggml.vulkan.ops.u32Of(dst.ne[2]),
    });
}

/// Ports `ggml_vk_op_f32_opt_step_adamw` and `ggml_vk_opt_step_adamw`
/// (ggml-vulkan.cpp:12462, 12503 @1579b0254).
pub fn optStepAdamw(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const x = dst.src[0];
    const g = dst.src[1];
    const gm = dst.src[2];
    const gv = dst.src[3];
    const p = dst.src[4];
    for ([_]*const ggml.impl.ggml_c.ggml_tensor{ x, g, gm, gv, p }) |t| ggml.impl.assert(t.type == ggml.impl.ggml_c.GGML_TYPE_F32, "->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.buffer != null, "dst->buffer != nullptr");
    for ([_]*const ggml.impl.ggml_c.ggml_tensor{ x, g, gm, gv, p }) |t| ggml.impl.assert(ggml.types.ggml_is_contiguous(t), "ggml_is_contiguous");
    ggml.impl.assert(ggml.types.ggml_are_same_shape(x, g), "ggml_are_same_shape(x, g)");
    ggml.impl.assert(ggml.types.ggml_are_same_shape(x, gm), "ggml_are_same_shape(x, gm)");
    ggml.impl.assert(ggml.types.ggml_are_same_shape(x, gv), "ggml_are_same_shape(x, gv)");
    ggml.impl.assert(ggml.types.ggml_nelements(p) == 7, "ggml_nelements(p) == 7");

    const pipeline = ggml.vulkan.op_pipeline.getPipeline(ctx, g, gm, gv, dst, ggml.impl.ggml_c.GGML_OP_OPT_STEP_ADAMW) orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const n = ggml.vulkan.ops.u32Of(ggml.types.ggml_nelements(x));
    const pc: ggml.vulkan.push.Op = .{ .KX = n, .KY = 0, .param1 = 0, .param2 = 0, .param3 = 0, .param4 = 0 };
    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{
        ggml.vulkan.context.tensorSubbuffer(ctx, x, false),
        ggml.vulkan.context.tensorSubbuffer(ctx, g, false),
        ggml.vulkan.context.tensorSubbuffer(ctx, gm, false),
        ggml.vulkan.context.tensorSubbuffer(ctx, gv, false),
        ggml.vulkan.context.tensorSubbuffer(ctx, p, false),
    }, &pc, .{ n, 1, 1 });
}

/// Ports `ggml_vk_opt_step_sgd` (ggml-vulkan.cpp:12512 @1579b0254).
pub fn optStepSgd(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, src2: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const n = ggml.vulkan.ops.u32Of(ggml.types.ggml_nelements(dst.src[0]));
    ggml.vulkan.ops.opF32(ctx, subctx, src0, src1, src2, null, dst, ggml.impl.ggml_c.GGML_OP_OPT_STEP_SGD, ggml.vulkan.push.Op{ .KX = n, .KY = 0, .param1 = 0, .param2 = 0, .param3 = 0, .param4 = 0 });
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
