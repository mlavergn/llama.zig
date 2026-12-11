//! MUL_MAT_ID, the mixture-of-experts matmul: a matrix-vector kernel per
//! token row for small batches, otherwise one matrix-matrix dispatch over
//! every expert after counting how many rows each received.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` at v1.1.1
//! (`1579b0254`).

const std = @import("std");
const ggml = @import("../module.zig");

const mat_vec_fusion_flags_bias0: u32 = 0x1;
const mat_vec_fusion_flags_scale0: u32 = 0x4;
const mat_vec_fusion_flags_scale1: u32 = 0x8;

fn at(cg: *const ggml.impl.CGraph, i: c_int) *ggml.impl.ggml_c.ggml_tensor {
    return cg.nodes[@intCast(i)].?;
}

fn typeSizeOf(t: ggml.impl.ggml_c.ggml_type) u64 {
    return ggml.types.ggml_type_size(t);
}

fn blck(t: ggml.impl.ggml_c.ggml_type) u64 {
    return @intCast(ggml.types.ggml_blck_size(t));
}

/// `make_y_staged_dst`: src1's shape with the f16 type and the K-padded
/// row layout B is staged into.
fn yStagedDst(src1: *const ggml.impl.ggml_c.ggml_tensor, f16_type: ggml.impl.ggml_c.ggml_type, row_stride: u32, ne11: u64) ggml.impl.ggml_c.ggml_tensor {
    var t = src1.*;
    t.type = f16_type;
    t.nb[0] = ggml.types.ggml_type_size(f16_type);
    t.nb[1] = t.nb[0] * row_stride;
    t.nb[2] = t.nb[1] * ne11;
    t.nb[3] = t.nb[2] * @as(usize, @intCast(t.ne[2]));
    return t;
}

/// Ports `ggml_vk_mul_mat_id_q_f16` (ggml-vulkan.cpp:8676 @1579b0254). The
/// `count_experts` prepass writes a row map -- a tile count, each tile's
/// expert and start, then `bn` packed row ids per tile -- and the matmul
/// runs one workgroup row per tile, so an expert used by many tokens is
/// split across tiles rather than looped over.
pub fn mulMatIdQF16(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, ids: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const dim01 = ggml.vulkan.op_pipeline.dim01Contiguous;
    ggml.impl.assert(dim01(src1) or src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == ggml.impl.ggml_c.GGML_TYPE_F16, "ggml_vk_dim01_contiguous(src1) || src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16");
    ggml.impl.assert(ids.type == ggml.impl.ggml_c.GGML_TYPE_I32, "ids->type == GGML_TYPE_I32");

    const dev = ctx.device;
    const limits = &dev.properties.limits;
    const ne00: u64 = @intCast(src0.ne[0]);
    const ne01: u64 = @intCast(src0.ne[1]);
    const ne02: u64 = @intCast(src0.ne[2]);
    const ne10: u64 = @intCast(src1.ne[0]);
    const ne11: u64 = @intCast(src1.ne[1]);
    const ne12: u64 = @intCast(src1.ne[2]);
    const ne13: u64 = @intCast(src1.ne[3]);
    const nei0: u64 = @intCast(ids.ne[0]);
    const nei1: u64 = @intCast(ids.ne[1]);
    const nbi0: u32 = @truncate(ids.nb[0]);
    const nbi1: u32 = @truncate(ids.nb[1]);
    const ne20: u64 = @intCast(dst.ne[0]);
    const ne21: u64 = @intCast(dst.ne[1]);
    const n_as = ne02;
    const prec: ggml.impl.ggml_c.ggml_prec = ggml.ops.ggml_prec_get_acc(dst);

    var qx = ggml.vulkan.ops_matmul.Source.pinned(ctx, src0);
    var qy = ggml.vulkan.ops_matmul.Source.pinned(ctx, src1);

    // Reformat and convert to fp16 if non-contiguous, or for coopmat2 for better perf
    const x_non_contig = (dev.coopmat2 and src0.type == ggml.impl.ggml_c.GGML_TYPE_F32) or !dim01(src0);

    // If src0 is BF16, try to use a BF16 x BF16 multiply
    const f16_type: ggml.impl.ggml_c.ggml_type = if (src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16) ggml.impl.ggml_c.GGML_TYPE_BF16 else ggml.impl.ggml_c.GGML_TYPE_F16;

    var y_decode_vector_staging = false;
    if (comptime ggml.vulkan.instance.glslc.coopmat2_decode_vector) {
        // B must already be, or be convertible to, the matmul B type used by this path.
        const supported = dev.coopmat2_decode_vector and
            (f16_type != ggml.impl.ggml_c.GGML_TYPE_BF16 or dev.coopmat2_bf16_support) and
            (src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == f16_type);
        // If B is copied to prealloc_y, a 4-element-aligned row stride can be chosen.
        const uses_prealloc = !dim01(src1) or src1.type != f16_type;
        // Direct B reads are safe only if row starts and the buffer offset are 4-element aligned.
        const is_aligned = (ne10 % 4 == 0) and
            (uses_prealloc or ggml.vulkan.context.getMisalignBytes(ctx, src1) % (4 * typeSizeOf(src1.type)) == 0);
        // Stage B only when decode-vector is available and direct B reads would be misaligned.
        y_decode_vector_staging = supported and !is_aligned;
    }

    const can_quantize_y = dev.integer_dot_product and src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 and
        ggml.types.ggml_is_contiguous(src1) and (ne11 *% ne10) % 4 == 0 and ggml.vulkan.ops_matmul.src1PrecAllowsQ8(dst);
    // Intel coopmat1 matrix cores prefer f16 activations for quantized weights
    const prefer_f16_b = dev.coopmat_support and !dev.coopmat2 and
        dev.vendor_id == ggml.vulkan.common.vendor_id.intel and
        ggml.types.ggml_is_quantized(src0.type) and src1.type == ggml.impl.ggml_c.GGML_TYPE_F32;

    const y_kernel_type = ggml.vulkan.ops_matmul.mulMatBType(ctx, src0.type, src1, f16_type, prec, true, can_quantize_y, prefer_f16_b);

    const quantize_y = y_kernel_type == ggml.impl.ggml_c.GGML_TYPE_Q8_1;
    const y_f32_kernel = y_kernel_type == ggml.impl.ggml_c.GGML_TYPE_F32;

    var mmp_map: ?[]const ggml.vulkan.pipeline.MatmulPipelinePair = ggml.vulkan.ops_matmul.getMulMatMatPipelineMap(ctx, src0.type, y_kernel_type, prec, true, false);

    const qx_needs_dequant = mmp_map == null or x_non_contig;

    if (qx_needs_dequant) {
        // dequant src0 to f16
        mmp_map = ggml.vulkan.ops_matmul.getMulMatMatPipelineMap(ctx, f16_type, y_kernel_type, prec, true, false);
    }

    ggml.impl.assert(mmp_map != null, "mmp_map != nullptr");
    const mp = mmp_map.?;

    // Coopmat2 MUL_MAT_ID BK specialization constants in ggml_vk_load_shaders are at most 64.
    const y_staged_row_stride: u32 = if (dev.coopmat2 and !quantize_y) @truncate(ggml.vulkan.ops_matmul.alignSize(ne10, 64)) else @truncate(ne10);
    const y_needs_k_padding = ne10 != y_staged_row_stride;

    const y_needs_reformat = !quantize_y and (!dim01(src1) or y_kernel_type != src1.type or
        y_decode_vector_staging or y_needs_k_padding);
    const qy_needs_dequant = y_needs_reformat;

    const kpad: u32 = if (quantize_y) 0 else @truncate(ggml.vulkan.ops_matmul.alignSize(ne10, ggml.vulkan.ops_matmul.guessMatmulPipelineAlignMap(ctx, mp, @truncate(ne01), @truncate(nei1), true)));
    const aligned = !quantize_y and ne10 == kpad and ne01 > 8 and nei1 > 8;

    var pipeline = ggml.vulkan.ops_matmul.guessMatmulPipelineMap(ctx, mp, @truncate(ne01), @truncate(nei1), aligned, true);

    const bn = pipeline.wg_denoms[1];
    const max_tiles = ggml.vulkan.ops_matmul.mulMatIdMaxTiles(n_as, nei0 *% nei1, bn);
    const row_ids_offset: u64 = 1 +% 2 *% max_tiles;
    const row_map_words: u64 = row_ids_offset +% max_tiles *% bn;

    if (ggml.types.ggml_nbytes(src0) > limits.maxStorageBufferRange) pipeline = ggml.vulkan.ops_matmul.get64bIndexingPipeline(pipeline);

    const x_ne: u64 = @intCast(ggml.types.ggml_nelements(src0));
    const y_ne: u64 = @as(u64, y_staged_row_stride) *% ne11 *% ne12 *% ne13;
    const d_ne: u64 = @intCast(ggml.types.ggml_nelements(dst));

    const qx_sz = typeSizeOf(src0.type) * x_ne / blck(src0.type);
    const qy_sz = typeSizeOf(src1.type) * @as(u64, @intCast(ggml.types.ggml_nelements(src1))) / blck(src1.type);
    const x_sz = if (!qx_needs_dequant) qx_sz else @sizeOf(ggml.impl.ggml_c.ggml_fp16_t) * x_ne;
    const y_sz: u64 = if (quantize_y)
        ggml.vulkan.ops_matmul.alignSize(y_ne, 128) * typeSizeOf(ggml.impl.ggml_c.GGML_TYPE_Q8_1) / blck(ggml.impl.ggml_c.GGML_TYPE_Q8_1)
    else if (y_f32_kernel) @sizeOf(f32) * y_ne else @sizeOf(ggml.impl.ggml_c.ggml_fp16_t) * y_ne;
    const d_sz = @sizeOf(f32) * d_ne;

    const to_fp16_vk_0 = if (x_non_contig) ggml.vulkan.op_pipeline.getCpyPipeline(ctx, src0, null, f16_type) else ggml.vulkan.ops_matmul.getToFp16(ctx, src0.type);
    var to_fp16_vk_1: ?*ggml.vulkan.pipeline.Pipeline = undefined;
    if (y_needs_reformat) {
        var staged: ggml.impl.ggml_c.ggml_tensor = undefined;
        var staged_ptr: ?*const ggml.impl.ggml_c.ggml_tensor = null;
        if (y_needs_k_padding) {
            staged = yStagedDst(src1, f16_type, y_staged_row_stride, ne11);
            staged_ptr = &staged;
        }
        to_fp16_vk_1 = ggml.vulkan.op_pipeline.getCpyPipeline(ctx, src1, staged_ptr, f16_type);
    } else {
        to_fp16_vk_1 = ggml.vulkan.ops_matmul.getToFp16(ctx, src1.type);
    }
    ggml.impl.assert(!qx_needs_dequant or to_fp16_vk_0 != null, "!qx_needs_dequant || to_fp16_vk_0 != nullptr");
    ggml.impl.assert(!qy_needs_dequant or to_fp16_vk_1 != null, "!qy_needs_dequant || to_fp16_vk_1 != nullptr");
    const to_q8_1: ?*ggml.vulkan.pipeline.Pipeline = if (quantize_y) ggml.vulkan.ops_matmul.getQuantizePipeline(ctx, ggml.impl.ggml_c.GGML_TYPE_Q8_1) else null;

    const count_experts = dev.pipeline_count_experts.?;
    const expert_data_size: u64 = @sizeOf(u32) *% row_map_words;

    {
        if ((qx_needs_dequant and x_sz > limits.maxStorageBufferRange) or
            (qy_needs_dequant and y_sz > limits.maxStorageBufferRange))
        {
            ggml.impl.abort("Requested preallocation size is too large");
        }
        if (qx_needs_dequant and ctx.prealloc_size_x < x_sz) {
            ctx.prealloc_size_x = x_sz;
            ggml.vulkan.nodes.preallocateBuffers(ctx, subctx);
        }
        if ((qy_needs_dequant or quantize_y) and ctx.prealloc_size_y < y_sz) {
            ctx.prealloc_size_y = y_sz;
            ggml.vulkan.nodes.preallocateBuffers(ctx, subctx);
        }
        if (ctx.prealloc_size_split_k < expert_data_size) {
            ctx.prealloc_size_split_k = expert_data_size;
            ggml.vulkan.nodes.preallocateBuffers(ctx, subctx);
        }

        // Request descriptor sets
        ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);
        if (qx_needs_dequant) ggml.vulkan.context.requestDescriptorSets(ctx, to_fp16_vk_0.?, 1);
        if (qy_needs_dequant) ggml.vulkan.context.requestDescriptorSets(ctx, to_fp16_vk_1.?, 1);
        if (quantize_y) ggml.vulkan.context.requestDescriptorSets(ctx, to_q8_1.?, 1);
        ggml.vulkan.context.requestDescriptorSets(ctx, count_experts, 1);
    }

    const d_D = ggml.vulkan.buffer.tensorBuffer(dst);
    const d_buf_offset = ggml.vulkan.buffer.tensorOffset(dst) + dst.view_offs;
    qx.resolve(src0);
    qy.resolve(src1);

    var d_X: *ggml.vulkan.buffer.Buffer = undefined;
    var x_buf_offset: u64 = 0;
    var d_Y: *ggml.vulkan.buffer.Buffer = undefined;
    var y_buf_offset: u64 = 0;
    if (qx_needs_dequant) {
        d_X = ctx.prealloc_x.?;
        ggml.impl.assert(d_X.size >= x_sz, "d_X->size >= x_sz");
    } else {
        d_X = qx.buf.?;
        x_buf_offset = qx.offset;
        ggml.impl.assert(qx_sz == x_sz, "qx_sz == x_sz");
    }
    if (qy_needs_dequant) {
        d_Y = ctx.prealloc_y.?;
        ggml.impl.assert(d_Y.size >= y_sz, "d_Y->size >= y_sz");
    } else if (quantize_y) {
        d_Y = ctx.prealloc_y.?;
        ggml.impl.assert(d_Y.size >= ggml.vulkan.ops.ceilDiv(y_sz, 144) * 144, "d_Y->size >= CEIL_DIV(y_sz, 144) * 144");
    } else {
        d_Y = qy.buf.?;
        y_buf_offset = qy.offset;
        ggml.impl.assert(qy_sz == y_sz, "qy_sz == y_sz");
    }

    if (x_non_contig or qx_needs_dequant) {
        if (ctx.prealloc_x_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
    }

    const d_ids = ggml.vulkan.context.tensorSubbuffer(ctx, ids, true);

    // Count how many times each expert is used
    const expert_count_buf = ggml.vulkan.ops_matmul.sub(ctx.prealloc_split_k, 0, expert_data_size);
    if (ctx.prealloc_split_k_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
    {
        // this also zeroes the dst rows of the skipped slots (negative ids)
        const its = typeSizeOf(ids.type);
        var pc: ggml.vulkan.push.CountExperts = .{
            .ne00 = @truncate(nei0),
            .ne01 = @truncate(nei1),
            .nb00 = @truncate(nbi0 / its),
            .nb01 = @truncate(nbi1 / its),
            .a_offset = @truncate(ggml.vulkan.context.getMisalignBytes(ctx, ids) / its),
            .n_experts = @truncate(n_as),
            .ne00mp = 0,
            .ne00L = 0,
            .row_tile_size = bn,
            .row_ids_offset = @truncate(row_ids_offset),
            .ne0_dst = @truncate(ne01),
            .stride_dst = @truncate(dst.nb[1] / @sizeOf(f32)),
            .batch_stride_dst = @truncate(dst.nb[2] / @sizeOf(f32)),
        };
        ggml.vulkan.ops.initPushconstFastdiv(&pc);
        ggml.vulkan.context.dispatch(ctx, subctx, count_experts, &.{ d_ids, expert_count_buf, ggml.vulkan.ops_matmul.sub(d_D, d_buf_offset, d_sz) }, &pc, .{ 1, 1, 1 });
    }

    if (x_non_contig) {
        ggml.vulkan.ops_matmul.cpyToContiguous(ctx, subctx, to_fp16_vk_0.?, src0, ggml.vulkan.context.subbuffer(ctx, qx.buf.?, qx.offset), ggml.vulkan.context.subbuffer(ctx, d_X, 0));
    } else if (qx_needs_dequant) {
        const pc = [5]u32{ @truncate(ne01), @truncate(ne10), @truncate(ne10), @truncate(ne10), ggml.vulkan.ops.u32Of(ggml.types.ggml_nelements(src0)) };
        ggml.vulkan.context.dispatch(ctx, subctx, to_fp16_vk_0.?, &.{ ggml.vulkan.ops_matmul.sub(qx.buf, qx.offset, qx_sz), ggml.vulkan.ops_matmul.sub(d_X, 0, x_sz) }, &pc, .{ @truncate(x_ne), 1, 1 });
    }
    if (y_needs_reformat) {
        if (ctx.prealloc_y_last_pipeline_used != to_fp16_vk_1 or
            ctx.prealloc_y_last_tensor_used != src1 or
            ctx.prealloc_y_last_k_padded != y_needs_k_padding)
        {
            if (ctx.prealloc_y_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
            if (y_needs_k_padding) {
                ggml.impl.assert(y_sz % 4 == 0, "y_sz % 4 == 0");
                // Zero B padding because clamping only A can produce 0 * Inf or NaN.
                ggml.vulkan.common.dispatch.vkCmdFillBuffer.?(subctx.cmd(), d_Y.buffer, 0, y_sz, 0);
                ggml.vulkan.context.syncBuffers(ctx, subctx);
                const staged = yStagedDst(src1, f16_type, y_staged_row_stride, ne11);
                const ts = ggml.types.ggml_type_size(staged.type);
                ggml.vulkan.ops_matmul.cpyToStrided(ctx, subctx, to_fp16_vk_1.?, src1, ggml.vulkan.context.subbuffer(ctx, qy.buf.?, qy.offset), ggml.vulkan.context.subbuffer(ctx, d_Y, 0), @truncate(staged.nb[0] / ts), @truncate(staged.nb[1] / ts), @truncate(staged.nb[2] / ts), @truncate(staged.nb[3] / ts));
            } else {
                ggml.vulkan.ops_matmul.cpyToContiguous(ctx, subctx, to_fp16_vk_1.?, src1, ggml.vulkan.context.subbuffer(ctx, qy.buf.?, qy.offset), ggml.vulkan.context.subbuffer(ctx, d_Y, 0));
            }
            ctx.prealloc_y_last_pipeline_used = to_fp16_vk_1;
            ctx.prealloc_y_last_tensor_used = src1;
            ctx.prealloc_y_last_k_padded = y_needs_k_padding;
        }
    }
    if (quantize_y) {
        if (ctx.prealloc_y_last_pipeline_used != to_q8_1 or
            ctx.prealloc_y_last_tensor_used != src1 or
            ctx.prealloc_y_last_k_padded)
        {
            if (ctx.prealloc_y_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
            ggml.vulkan.ops_matmul.quantizeQ81(ctx, subctx, ggml.vulkan.context.subbuffer(ctx, qy.buf.?, qy.offset), ggml.vulkan.context.subbuffer(ctx, d_Y, 0), @truncate(y_ne));
            ctx.prealloc_y_last_pipeline_used = to_q8_1;
            ctx.prealloc_y_last_tensor_used = src1;
            ctx.prealloc_y_last_k_padded = false;
        }
    }
    ggml.vulkan.context.syncBuffers(ctx, subctx);

    const x_range: u64 = if (qx_needs_dequant) x_sz else ggml.types.ggml_nbytes(src0);
    const y_range: u64 = if (qy_needs_dequant or quantize_y) y_sz else ggml.types.ggml_nbytes(src1);

    var stride_batch_x: u32 = if (qx_needs_dequant) @truncate(ne00 *% ne01) else ggml.vulkan.ops_matmul.batchStride(src0);
    const stride_b_y: u32 = if (y_needs_k_padding) y_staged_row_stride else @truncate(ne10);
    var stride_batch_y: u32 = if (y_needs_k_padding)
        y_staged_row_stride *% @as(u32, @truncate(ne11))
    else if (qy_needs_dequant or quantize_y)
        @truncate(ne10 *% ne11)
    else
        ggml.vulkan.ops_matmul.batchStride(src1);
    if (!dim01(src0) and !qx_needs_dequant) stride_batch_x = @truncate(src0.nb[0] / typeSizeOf(src0.type));
    if (!dim01(src1) and !qy_needs_dequant and !quantize_y) stride_batch_y = @truncate(src1.nb[0] / typeSizeOf(src1.type));

    // compute
    ggml.vulkan.ops_matmul.matmulId(
        ctx,
        subctx,
        pipeline,
        ggml.vulkan.ops_matmul.sub(d_X, x_buf_offset, x_range),
        ggml.vulkan.ops_matmul.sub(d_Y, y_buf_offset, y_range),
        ggml.vulkan.ops_matmul.sub(d_D, d_buf_offset, d_sz),
        d_ids,
        expert_count_buf,
        @truncate(ne01),
        @truncate(ne21),
        @truncate(ne10),
        @truncate(ne10),
        stride_b_y,
        @truncate(ne01),
        stride_batch_x,
        stride_batch_y,
        @truncate(ne20 *% ne21),
        @truncate(n_as),
        @truncate(nei0),
        @truncate(nei1),
        @truncate(nbi1 / typeSizeOf(ids.type)),
        @truncate(ne11),
        @truncate(row_ids_offset),
        @truncate(max_tiles),
    );

    if (x_non_contig or qx_needs_dequant) ctx.prealloc_x_need_sync = true;
    if (y_needs_reformat or quantize_y) ctx.prealloc_y_need_sync = true;
    ctx.prealloc_split_k_need_sync = true;
}

/// Ports `ggml_vk_mul_mat_vec_id_q_f16` (ggml-vulkan.cpp:9029 @1579b0254):
/// one matrix-vector dispatch per token row, the expert read from `ids`,
/// with a fused ADD_ID bias or MUL scale and a second scale.
pub fn mulMatVecIdQF16(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, cgraph: *const ggml.impl.CGraph, node_idx: c_int) void {
    const dim01 = ggml.vulkan.op_pipeline.dim01Contiguous;
    const dst = at(cgraph, node_idx);
    const src0: *const ggml.impl.ggml_c.ggml_tensor = dst.src[0];
    const src1: *const ggml.impl.ggml_c.ggml_tensor = dst.src[1];
    const ids: *const ggml.impl.ggml_c.ggml_tensor = dst.src[2];
    ggml.impl.assert(dim01(src0) or src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, "ggml_vk_dim01_contiguous(src0) || src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3");
    ggml.impl.assert(dim01(src1) or src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == ggml.impl.ggml_c.GGML_TYPE_F16, "ggml_vk_dim01_contiguous(src1) || src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16");
    ggml.impl.assert(ids.type == ggml.impl.ggml_c.GGML_TYPE_I32, "ids->type == GGML_TYPE_I32");

    const dev = ctx.device;
    const limits = &dev.properties.limits;
    const ne00: u64 = @intCast(src0.ne[0]);
    const ne01: u64 = @intCast(src0.ne[1]);
    const ne10: u64 = @intCast(src1.ne[0]);
    const ne11: u64 = @intCast(src1.ne[1]);
    const ne12: u64 = @intCast(src1.ne[2]);
    const nei0: u64 = @intCast(ids.ne[0]);
    const nei1: u64 = @intCast(ids.ne[1]);
    const nbi1: u32 = @truncate(ids.nb[1] / @sizeOf(c_int));
    const ne20: u64 = @intCast(dst.ne[0]);
    const ne21: u64 = @intCast(dst.ne[1]);

    const x_non_contig = !dim01(src0);
    const y_non_contig = !dim01(src1);

    const f16_f32_kernel = src1.type == ggml.impl.ggml_c.GGML_TYPE_F32;
    var quantize_y = dev.integer_dot_signed and src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(src1) and !y_non_contig and (ne11 *% ne10) % 4 == 0 and
        ggml.vulkan.ops_matmul.src1PrecAllowsQ8(dst) and ggml.vulkan.ops_matmul.shouldUseMmvq(dev, @truncate(ne01), @truncate(ne12), @truncate(ne10), src0.type);

    const to_fp16_vk_0: ?*ggml.vulkan.pipeline.Pipeline = if (x_non_contig) ggml.vulkan.op_pipeline.getCpyPipeline(ctx, src0, null, src0.type) else null;
    const to_fp16_vk_1 = if (y_non_contig) ggml.vulkan.op_pipeline.getCpyPipeline(ctx, src1, null, src1.type) else ggml.vulkan.ops_matmul.getToFp16(ctx, src1.type);

    // Check for mmq first
    var dmmv: ?*ggml.vulkan.pipeline.Pipeline = if (quantize_y) ggml.vulkan.ops_matmul.getDequantizeMulMatVecId(ctx, src0.type, ggml.impl.ggml_c.GGML_TYPE_Q8_1, @truncate(ne20), @truncate(ne00)) else null;
    if (dmmv == null) {
        // Fall back to f16 dequant mul mat
        dmmv = ggml.vulkan.ops_matmul.getDequantizeMulMatVecId(ctx, src0.type, src1.type, @truncate(ne20), @truncate(ne00));
        quantize_y = false;
    }
    const to_q8_1: ?*ggml.vulkan.pipeline.Pipeline = if (quantize_y) ggml.vulkan.ops_matmul.getQuantizePipeline(ctx, ggml.impl.ggml_c.GGML_TYPE_Q8_1) else null;

    const qx_needs_dequant = x_non_contig;
    const qy_needs_dequant = !quantize_y and ((src1.type != ggml.impl.ggml_c.GGML_TYPE_F16 and !f16_f32_kernel) or y_non_contig);

    if (ggml.types.ggml_nbytes(src0) > limits.maxStorageBufferRange) dmmv = ggml.vulkan.ops_matmul.get64bIndexingPipeline(dmmv.?);

    // Not implemented
    ggml.impl.assert(y_non_contig or !qy_needs_dequant, "y_non_contig || !qy_needs_dequant");
    ggml.impl.assert(!qx_needs_dequant or to_fp16_vk_0 != null, "!qx_needs_dequant || to_fp16_vk_0 != nullptr");
    ggml.impl.assert(!qy_needs_dequant or to_fp16_vk_1 != null, "!qy_needs_dequant || to_fp16_vk_1 != nullptr");
    const pipeline = dmmv orelse ggml.impl.abort("GGML_ASSERT(dmmv != nullptr) failed");

    const x_ne: u64 = @intCast(ggml.types.ggml_nelements(src0));
    const y_ne: u64 = @intCast(ggml.types.ggml_nelements(src1));
    const min_align: u64 = limits.minStorageBufferOffsetAlignment;

    const qx_sz = ggml.vulkan.ops_matmul.alignSize(typeSizeOf(src0.type) * x_ne / blck(src0.type), min_align);
    const x_sz = if (x_non_contig) ggml.vulkan.ops_matmul.alignSize(typeSizeOf(src0.type) * x_ne, min_align) else qx_sz;
    const y_sz: u64 = if (quantize_y)
        ggml.vulkan.ops_matmul.alignSize(y_ne, 128) * typeSizeOf(ggml.impl.ggml_c.GGML_TYPE_Q8_1) / blck(ggml.impl.ggml_c.GGML_TYPE_Q8_1)
    else if (f16_f32_kernel) @sizeOf(f32) * y_ne else @sizeOf(ggml.impl.ggml_c.ggml_fp16_t) * y_ne;

    {
        if ((qx_needs_dequant and x_sz > limits.maxStorageBufferRange) or
            (qy_needs_dequant and y_sz > limits.maxStorageBufferRange))
        {
            ggml.impl.abort("Requested preallocation size is too large");
        }
        if (qx_needs_dequant and ctx.prealloc_size_x < x_sz) {
            ctx.prealloc_size_x = x_sz;
            ggml.vulkan.nodes.preallocateBuffers(ctx, subctx);
        }
        if ((qy_needs_dequant or quantize_y) and ctx.prealloc_size_y < y_sz) {
            ctx.prealloc_size_y = y_sz;
            ggml.vulkan.nodes.preallocateBuffers(ctx, subctx);
        }

        // Request descriptor sets
        if (qx_needs_dequant) ggml.vulkan.context.requestDescriptorSets(ctx, to_fp16_vk_0.?, 1);
        if (qy_needs_dequant) ggml.vulkan.context.requestDescriptorSets(ctx, to_fp16_vk_1.?, 1);
        if (quantize_y) ggml.vulkan.context.requestDescriptorSets(ctx, to_q8_1.?, 1);
        ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, @truncate(nei1));
    }

    const d_D = ggml.vulkan.context.tensorSubbuffer(ctx, at(cgraph, node_idx + ctx.num_additional_fused_ops), false);
    const d_Qx = ggml.vulkan.context.tensorSubbuffer(ctx, src0, false);
    const d_Qy = ggml.vulkan.context.tensorSubbuffer(ctx, src1, false);
    const d_ids = ggml.vulkan.context.tensorSubbuffer(ctx, ids, false);
    const d_X = if (qx_needs_dequant) ggml.vulkan.ops_matmul.sub(ctx.prealloc_x, 0, ctx.prealloc_x.?.size) else d_Qx;
    const d_Y = if (qy_needs_dequant or quantize_y) ggml.vulkan.ops_matmul.sub(ctx.prealloc_y, 0, ctx.prealloc_y.?.size) else d_Qy;

    if (x_non_contig) {
        if (ctx.prealloc_x_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
        ggml.impl.assert(x_sz == ggml.vulkan.ops_matmul.alignSize(typeSizeOf(src0.type) * x_ne, min_align), "x_sz == ggml_vk_align_size(ggml_type_size(src0->type) * x_ne, ctx->device->properties.limits.minStorageBufferOffsetAlignment)");
        ggml.vulkan.ops_matmul.cpyToContiguous(ctx, subctx, to_fp16_vk_0.?, src0, d_Qx, d_X);
    }
    if (y_non_contig) {
        ggml.impl.assert(y_sz == typeSizeOf(src1.type) * y_ne, "y_sz == ggml_type_size(src1->type) * y_ne");
        if (ctx.prealloc_y_last_pipeline_used != to_fp16_vk_1 or
            ctx.prealloc_y_last_tensor_used != src1 or
            ctx.prealloc_y_last_k_padded)
        {
            if (ctx.prealloc_y_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
            ggml.vulkan.ops_matmul.cpyToContiguous(ctx, subctx, to_fp16_vk_1.?, src1, d_Qy, d_Y);
            ctx.prealloc_y_last_pipeline_used = to_fp16_vk_1;
            ctx.prealloc_y_last_tensor_used = src1;
            ctx.prealloc_y_last_k_padded = false;
        }
    }
    if (quantize_y) {
        if (ctx.prealloc_y_last_pipeline_used != to_q8_1 or
            ctx.prealloc_y_last_tensor_used != src1 or
            ctx.prealloc_y_last_k_padded)
        {
            if (ctx.prealloc_y_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
            ggml.vulkan.ops_matmul.quantizeQ81(ctx, subctx, d_Qy, d_Y, @truncate(y_ne));
            ctx.prealloc_y_last_pipeline_used = to_q8_1;
            ctx.prealloc_y_last_tensor_used = src1;
            ctx.prealloc_y_last_k_padded = false;
        }
    }

    const stride_batch_x: u32 = if (qx_needs_dequant) @truncate(ne00 *% ne01) else ggml.vulkan.ops_matmul.batchStride(src0);
    var stride_batch_y: u32 = if (qy_needs_dequant or quantize_y) @truncate(ne10 *% ne11) else ggml.vulkan.ops_matmul.batchStride(src1);
    if (!dim01(src1) and !qy_needs_dequant) stride_batch_y = @truncate(src1.nb[2] / typeSizeOf(src1.type));

    const max_groups_x = limits.maxComputeWorkGroupCount[0];
    var groups_x: u32 = @truncate(ne01);
    var groups_z: u32 = 1;
    if (ne01 > max_groups_x) {
        groups_z = 64;
        groups_x = ggml.vulkan.ops.ceilDiv(groups_x, groups_z);
    }

    var fusion_flags: u32 = 0;
    var d_F0 = d_D;
    if (ctx.num_additional_fused_ops > 0) {
        const next = at(cgraph, node_idx + 1);
        d_F0 = ggml.vulkan.context.tensorSubbuffer(ctx, next.src[1], false);
        if (next.op == ggml.impl.ggml_c.GGML_OP_MUL) {
            fusion_flags |= mat_vec_fusion_flags_scale0;
        } else {
            ggml.impl.assert(next.op == ggml.impl.ggml_c.GGML_OP_ADD_ID, "cgraph->nodes[node_idx + 1]->op == GGML_OP_ADD_ID");
            fusion_flags |= mat_vec_fusion_flags_bias0;
        }
    }
    var d_F1 = d_D;
    if (ctx.num_additional_fused_ops > 1) {
        d_F1 = ggml.vulkan.context.tensorSubbuffer(ctx, at(cgraph, node_idx + 2).src[1], false);
        fusion_flags |= mat_vec_fusion_flags_scale1;
    }

    // fold weight scale (src[3]) via the F0 slot, free since scaled matmuls don't fuse
    if (ggml.vulkan.ops_matmul.matVecFoldsWeightScale(dst.src[3], false)) {
        const ws = dst.src[3].*;
        d_F0 = ggml.vulkan.context.tensorSubbuffer(ctx, dst.src[3], false);
        fusion_flags |= ggml.vulkan.ops_matmul.mat_vec_fusion_flags_weight_scale;
        if (ggml.types.ggml_nelements(dst.src[3]) > 1) fusion_flags |= ggml.vulkan.ops_matmul.mat_vec_fusion_flags_weight_scale_vec;
        if (ws.ne[0] == dst.ne[0] and ws.ne[1] == src0.ne[2]) fusion_flags |= ggml.vulkan.ops_matmul.mat_vec_fusion_flags_weight_scale_2d;
    }

    // Loop over the batch dimension
    var expert_i1: u32 = 0;
    while (expert_i1 < nei1) : (expert_i1 += 1) {
        const pc: ggml.vulkan.push.MatVecId = .{
            .ncols = @truncate(ne00),
            .stride_a = @truncate(ne10),
            .stride_b = @truncate(ne10),
            .stride_d = @truncate(ne01),
            .batch_stride_a = stride_batch_x,
            .batch_stride_b = stride_batch_y,
            .batch_stride_d = @truncate(ne20 *% ne21),
            .fusion_flags = fusion_flags,
            .nei0 = @truncate(nei0),
            .ne11 = @truncate(ne11),
            .expert_i1 = expert_i1,
            .nbi1 = nbi1,
        };
        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ d_X, d_Y, d_D, d_F0, d_F1, d_ids }, &pc, .{ groups_x, @truncate(nei0), groups_z });
    }

    if (x_non_contig) ctx.prealloc_x_need_sync = true;
    if (y_non_contig or quantize_y) ctx.prealloc_y_need_sync = true;
}

/// Ports `ggml_vk_mul_mat_id` (ggml-vulkan.cpp:9288 @1579b0254), then the
/// quantization scale where the vector path did not fold it.
pub fn mulMatId(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, cgraph: *const ggml.impl.CGraph, node_idx: c_int) void {
    const dst = at(cgraph, node_idx);
    var folded = false;
    if (ggml.vulkan.ops.useMulMatVecId(cgraph, node_idx)) {
        mulMatVecIdQF16(ctx, subctx, cgraph, node_idx);
        folded = ggml.vulkan.ops_matmul.matVecFoldsWeightScale(dst.src[3], false);
    } else {
        mulMatIdQF16(ctx, subctx, dst.src[0], dst.src[1], dst.src[2], dst);
    }

    if (dst.src[3] != null and !folded) ggml.vulkan.ops_matmul.mulMatScale(ctx, subctx, dst);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
