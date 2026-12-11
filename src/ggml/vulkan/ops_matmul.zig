//! Matrix multiplication: the pipeline getters, tile and split-k choice,
//! the matmul dispatches, and the matrix-matrix path that dequantizes or
//! quantizes its operands into scratch first.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` and
//! `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan-types.h` at v1.1.1
//! (`1579b0254`).

const std = @import("std");
const ggml = @import("../module.zig");

/// Mirror `DMMV_WG_SIZE_SUBGROUP` and `DMMV_WG_SIZE_LARGE`
/// (ggml-vulkan-types.h:436, 437 @1579b0254), the indices into the dmmv tables.
pub const dmmv_wg_size_subgroup = 0;
pub const dmmv_wg_size_large = 1;

const vendor_id_nvidia = 0x10de;
const vendor_id_intel = 0x8086;

/// `ROUNDUP_POW2`.
pub fn roundupPow2(x: u64, n: u64) u64 {
    return (x + n - 1) & ~(n - 1);
}

/// Ports `ggml_vk_align_size` (ggml-vulkan.cpp:6902 @1579b0254).
pub fn alignSize(width: u64, a: u64) u64 {
    return ((width + a - 1) / a) * a;
}

/// A subbuffer with an explicit size, as the C++ spells `{ buf, offset, size }`.
pub fn sub(buf: ?*ggml.vulkan.buffer.Buffer, offset: u64, size: u64) ggml.vulkan.buffer.Subbuffer {
    return .{ .buffer = buf, .offset = offset, .size = size };
}

/// The types with a dequantize-to-fp16 shader: the quantized types and F32.
fn hasDequant(t: ggml.impl.ggml_c.ggml_type) bool {
    return switch (t) {
        ggml.impl.ggml_c.GGML_TYPE_F32,
        ggml.impl.ggml_c.GGML_TYPE_Q1_0,
        ggml.impl.ggml_c.GGML_TYPE_Q2_0,
        ggml.impl.ggml_c.GGML_TYPE_Q4_0,
        ggml.impl.ggml_c.GGML_TYPE_Q4_1,
        ggml.impl.ggml_c.GGML_TYPE_Q5_0,
        ggml.impl.ggml_c.GGML_TYPE_Q5_1,
        ggml.impl.ggml_c.GGML_TYPE_Q8_0,
        ggml.impl.ggml_c.GGML_TYPE_Q2_K,
        ggml.impl.ggml_c.GGML_TYPE_Q3_K,
        ggml.impl.ggml_c.GGML_TYPE_Q4_K,
        ggml.impl.ggml_c.GGML_TYPE_Q5_K,
        ggml.impl.ggml_c.GGML_TYPE_Q6_K,
        ggml.impl.ggml_c.GGML_TYPE_IQ1_S,
        ggml.impl.ggml_c.GGML_TYPE_IQ1_M,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XXS,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XS,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_S,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_XXS,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_S,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_XS,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL,
        ggml.impl.ggml_c.GGML_TYPE_MXFP4,
        ggml.impl.ggml_c.GGML_TYPE_NVFP4,
        ggml.impl.ggml_c.GGML_TYPE_TQ1_0,
        ggml.impl.ggml_c.GGML_TYPE_TQ2_0,
        ggml.impl.ggml_c.GGML_TYPE_F8_E4M3,
        => true,
        else => false,
    };
}

/// The types with a matrix-vector shader.
fn hasDmmv(t: ggml.impl.ggml_c.ggml_type) bool {
    return t == ggml.impl.ggml_c.GGML_TYPE_F16 or t == ggml.impl.ggml_c.GGML_TYPE_BF16 or hasDequant(t);
}

/// The types with an integer-dot (q8_1) matrix-vector shader.
fn hasDmmvQ81(t: ggml.impl.ggml_c.ggml_type) bool {
    return switch (t) {
        ggml.impl.ggml_c.GGML_TYPE_Q2_0,
        ggml.impl.ggml_c.GGML_TYPE_Q4_0,
        ggml.impl.ggml_c.GGML_TYPE_Q4_1,
        ggml.impl.ggml_c.GGML_TYPE_Q5_0,
        ggml.impl.ggml_c.GGML_TYPE_Q5_1,
        ggml.impl.ggml_c.GGML_TYPE_Q8_0,
        ggml.impl.ggml_c.GGML_TYPE_MXFP4,
        ggml.impl.ggml_c.GGML_TYPE_Q2_K,
        ggml.impl.ggml_c.GGML_TYPE_Q3_K,
        ggml.impl.ggml_c.GGML_TYPE_Q4_K,
        ggml.impl.ggml_c.GGML_TYPE_Q5_K,
        ggml.impl.ggml_c.GGML_TYPE_Q6_K,
        ggml.impl.ggml_c.GGML_TYPE_IQ1_S,
        ggml.impl.ggml_c.GGML_TYPE_IQ1_M,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_XS,
        => true,
        else => false,
    };
}

/// Ports `ggml_vk_get_to_fp16` (ggml-vulkan.cpp:6534 @1579b0254).
pub fn getToFp16(ctx: *ggml.vulkan.context.BackendCtx, t: ggml.impl.ggml_c.ggml_type) ?*ggml.vulkan.pipeline.Pipeline {
    if (!hasDequant(t)) return null;
    return ctx.device.pipeline_dequant[@intCast(t)];
}

/// Ports `ggml_vk_src1_prec_allows_q8` (ggml-vulkan.cpp:7141 @1579b0254):
/// whether `dst`'s requested `src1` precision lets the activations go through
/// q8_1.
pub fn src1PrecAllowsQ8(dst: *const ggml.impl.ggml_c.ggml_tensor) bool {
    return switch (ggml.ops.ggml_prec_get_src(dst, 1)) {
        ggml.impl.ggml_c.GGML_PREC_UNDEFINED, ggml.impl.ggml_c.GGML_PREC_Q8, ggml.impl.ggml_c.GGML_PREC_Q4 => true,
        else => false,
    };
}

/// Ports `ggml_vk_prec_allows_f16acc` (ggml-vulkan.cpp:7155 @1579b0254):
/// whether an accumulator precision allows accumulating in f16.
pub fn precAllowsF16acc(prec: ggml.impl.ggml_c.ggml_prec) bool {
    return switch (prec) {
        ggml.impl.ggml_c.GGML_PREC_UNDEFINED, ggml.impl.ggml_c.GGML_PREC_F16, ggml.impl.ggml_c.GGML_PREC_Q8, ggml.impl.ggml_c.GGML_PREC_Q4 => true,
        else => false,
    };
}

/// Ports `ggml_vk_get_mul_mat_mat_f16acc` (ggml-vulkan.cpp:7169 @1579b0254):
/// whether a matmul of these types and precision prefers the f16
/// accumulator.
fn getMulMatMatF16acc(ctx: *const ggml.vulkan.context.BackendCtx, src0_type: ggml.impl.ggml_c.ggml_type, src1_type: ggml.impl.ggml_c.ggml_type, acc_prec: ggml.impl.ggml_c.ggml_prec) bool {
    const dev = ctx.device;
    if (src0_type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0_type == ggml.impl.ggml_c.GGML_TYPE_BF16) return false;
    if (src1_type == ggml.impl.ggml_c.GGML_TYPE_Q8_1) return false;
    const prec_allows_f16 = precAllowsF16acc(acc_prec);
    if (src0_type == ggml.impl.ggml_c.GGML_TYPE_F16) {
        return prec_allows_f16 and dev.fp16 and !(dev.coopmat_support and !dev.coopmat_acc_f16_support);
    }
    // quant types
    if (dev.coopmat2) return prec_allows_f16;
    if (dev.coopmat_support) return dev.fp16 and dev.coopmat_acc_f16_support and prec_allows_f16;
    return dev.fp16 and prec_allows_f16;
}

/// Ports `ggml_vk_get_mul_mat_mat_pipeline_map` (ggml-vulkan.cpp:7186 @1579b0254):
/// the tile configurations of the matmul for these types, falling back to
/// the f32 accumulator when the f16 one has none.
///
/// Parameters: `stream_k` asks for the stream-K variants (false by default
/// in the C++).
///
/// Return: the configurations, borrowed from the device, or null when no
/// pipeline exists.
pub fn getMulMatMatPipelineMap(ctx: *const ggml.vulkan.context.BackendCtx, src0_type: ggml.impl.ggml_c.ggml_type, src1_type: ggml.impl.ggml_c.ggml_type, prec: ggml.impl.ggml_c.ggml_prec, mul_mat_id: bool, stream_k: bool) ?[]const ggml.vulkan.pipeline.MatmulPipelinePair {
    const dev = ctx.device;
    const f16acc = getMulMatMatF16acc(ctx, src0_type, src1_type, prec);
    var k: ggml.vulkan.pipeline.MatmulPipelineKey = .{ .type_a = src0_type, .type_b = src1_type, .mul_mat_id = mul_mat_id, .f16acc = f16acc, .stream_k = stream_k };
    const found = dev.pipeline_matmul.get(k);
    if (found == null or found.?.items.len == 0) {
        // Try without f16acc
        if (f16acc) {
            k.f16acc = false;
            if (dev.pipeline_matmul.get(k)) |l| {
                if (l.items.len != 0) return l.items;
            }
        }
        return null;
    }
    return found.?.items;
}

/// Ports `ggml_vk_guess_matmul_pipeline_map` (ggml-vulkan.cpp:7204 @1579b0254):
/// the device's tile selector's choice, aligned when asked and available.
pub fn guessMatmulPipelineMap(ctx: *const ggml.vulkan.context.BackendCtx, configs: []const ggml.vulkan.pipeline.MatmulPipelinePair, mm: u32, n: u32, aligned: bool, mul_mat_id: bool) *ggml.vulkan.pipeline.Pipeline {
    const dev = ctx.device;
    const selector = (if (mul_mat_id) dev.matmul_id_tile_selector else dev.matmul_tile_selector).?;
    var idx = selector(mm, n, 0, dev.shader_core_count, configs);
    if (idx >= configs.len) idx = @intCast(configs.len - 1);
    return if (aligned and configs[idx].aligned != null) configs[idx].aligned.? else configs[idx].unaligned.?;
}

/// Ports `ggml_vk_guess_matmul_pipeline_align_map` (ggml-vulkan.cpp:7213 @1579b0254).
pub fn guessMatmulPipelineAlignMap(ctx: *const ggml.vulkan.context.BackendCtx, configs: []const ggml.vulkan.pipeline.MatmulPipelinePair, mm: u32, n: u32, mul_mat_id: bool) u32 {
    const dev = ctx.device;
    const selector = (if (mul_mat_id) dev.matmul_id_tile_selector else dev.matmul_tile_selector).?;
    var idx = selector(mm, n, 0, dev.shader_core_count, configs);
    if (idx >= configs.len) idx = @intCast(configs.len - 1);
    return configs[idx].@"align";
}

/// The dmmv workgroup-size heuristic both vector getters share: larger
/// workgroups when M is small, on NVIDIA from Turing on and on Intel.
fn dmmvWg(ctx: *const ggml.vulkan.context.BackendCtx, a_type: ggml.impl.ggml_c.ggml_type, mm: u32, k: u32) usize {
    const dev = ctx.device;
    var wg: usize = dmmv_wg_size_subgroup;
    if ((dev.vendor_id == vendor_id_nvidia and dev.architecture != .nvidia_pre_turing) or dev.vendor_id == vendor_id_intel) {
        // q6_k seems to prefer small workgroup size even for "medium" values of M.
        if (a_type == ggml.impl.ggml_c.GGML_TYPE_Q6_K) {
            if (mm < 4096 and k >= 1024) wg = dmmv_wg_size_large;
        } else {
            if (mm <= 8192 and k >= 1024) wg = dmmv_wg_size_large;
        }
    }
    return wg;
}

/// Ports `ggml_vk_get_dequantize_mul_mat_vec` (ggml-vulkan.cpp:6572 @1579b0254).
pub fn getDequantizeMulMatVec(ctx: *ggml.vulkan.context.BackendCtx, a_type: ggml.impl.ggml_c.ggml_type, b_type: ggml.impl.ggml_c.ggml_type, num_cols: u32, mm: u32, k: u32) ?*ggml.vulkan.pipeline.Pipeline {
    ggml.impl.assert(b_type == ggml.impl.ggml_c.GGML_TYPE_F32 or b_type == ggml.impl.ggml_c.GGML_TYPE_F16 or b_type == ggml.impl.ggml_c.GGML_TYPE_Q8_1, "b_type == GGML_TYPE_F32 || b_type == GGML_TYPE_F16 || b_type == GGML_TYPE_Q8_1");
    ggml.impl.assert(num_cols >= 1 and num_cols <= ggml.vulkan.device.mul_mat_vec_max_cols, "num_cols >= 1 && num_cols <= mul_mat_vec_max_cols");
    if (b_type == ggml.impl.ggml_c.GGML_TYPE_Q8_1 and !hasDmmvQ81(a_type)) return null;
    if (!hasDmmv(a_type)) return null;

    var wg = dmmvWg(ctx, a_type, mm, k);
    const dev = ctx.device;
    const t: usize = @intCast(a_type);
    if (b_type == ggml.impl.ggml_c.GGML_TYPE_Q8_1) {
        if (dev.vendor_id == vendor_id_intel) wg = dmmv_wg_size_subgroup;
        return dev.pipeline_dequant_mul_mat_vec_q8_1_f32[wg][t][num_cols - 1];
    }
    return if (b_type == ggml.impl.ggml_c.GGML_TYPE_F32) dev.pipeline_dequant_mul_mat_vec_f32_f32[wg][t][num_cols - 1] else dev.pipeline_dequant_mul_mat_vec_f16_f32[wg][t][num_cols - 1];
}

/// Ports `ggml_vk_get_dequantize_mul_mat_vec_id` (ggml-vulkan.cpp:6662 @1579b0254).
pub fn getDequantizeMulMatVecId(ctx: *ggml.vulkan.context.BackendCtx, a_type: ggml.impl.ggml_c.ggml_type, b_type: ggml.impl.ggml_c.ggml_type, mm: u32, k: u32) ?*ggml.vulkan.pipeline.Pipeline {
    ggml.impl.assert(b_type == ggml.impl.ggml_c.GGML_TYPE_F32 or b_type == ggml.impl.ggml_c.GGML_TYPE_Q8_1, "b_type == GGML_TYPE_F32 || b_type == GGML_TYPE_Q8_1");
    if (b_type == ggml.impl.ggml_c.GGML_TYPE_Q8_1 and !hasDmmvQ81(a_type)) return null;
    if (!hasDmmv(a_type)) return null;

    var wg = dmmvWg(ctx, a_type, mm, k);
    const dev = ctx.device;
    const t: usize = @intCast(a_type);
    if (b_type == ggml.impl.ggml_c.GGML_TYPE_Q8_1) {
        if (dev.vendor_id == vendor_id_intel) wg = dmmv_wg_size_subgroup;
        return dev.pipeline_dequant_mul_mat_vec_id_q8_1_f32[wg][t];
    }
    return dev.pipeline_dequant_mul_mat_vec_id_f32[wg][t];
}

/// Ports `ggml_vk_guess_split_k` (ggml-vulkan.cpp:6923 @1579b0254).
pub fn guessSplitK(ctx: *const ggml.vulkan.context.BackendCtx, mm: u32, n: u32, k: u32, disable_split_k: bool, pipeline: *const ggml.vulkan.pipeline.Pipeline, narrow_n: bool) u32 {
    if (disable_split_k) return 1;

    const cores = ctx.device.shader_core_count;
    const rdna = ctx.device.architecture == .amd_rdna3 or ctx.device.architecture == .amd_rdna4;
    var split_k: u32 = if (narrow_n and cores == 0) 8 else 1;
    if ((narrow_n or rdna) and cores != 0 and k >= 2048 and n <= 32) {
        // Small n gives too few workgroups to hide latency, aim for 8 per CU.
        const tiles = ggml.vulkan.ops.ceilDiv(mm, pipeline.wg_denoms[0]) *% ggml.vulkan.ops.ceilDiv(n, pipeline.wg_denoms[1]);
        if (tiles < 4 *% cores) {
            split_k = @min(@as(u32, 8), ggml.vulkan.ops.ceilDiv(8 *% cores, tiles));
        }
    }

    // On RDNA, also split when n <= 64 only partly fills one tile column.
    if (!narrow_n and split_k == 1 and cores != 0 and (n >= pipeline.wg_denoms[1] or (rdna and n <= 64))) {
        // If k is 'large' and the SMs will fill less than halfway, use split_k.
        const m_tiles = ggml.vulkan.ops.ceilDiv(mm, pipeline.wg_denoms[0]);
        const n_tiles = ggml.vulkan.ops.ceilDiv(n, pipeline.wg_denoms[1]);
        if (k >= 2048) {
            if (m_tiles *% n_tiles <= cores / 2) {
                split_k = cores / (m_tiles *% n_tiles);
            } else if (m_tiles *% n_tiles <= cores *% 2 / 3) {
                split_k = 3;
            } else if (rdna and
                m_tiles *% n_tiles > cores and
                m_tiles *% n_tiles <= cores *% 4 / 3)
            {
                // two waves, the second one at most 1/3 full
                split_k = 3;
            }
            // Cap the split at 8x. Unless k is huge this is a lot of overhead.
            split_k = @min(split_k, 8);
        }
    }

    // Each split starts on a 256-value boundary; keep the last split nonempty.
    while (split_k > 1 and roundupPow2(ggml.vulkan.ops.ceilDiv(@as(u64, k), @as(u64, split_k)), 256) *% (split_k - 1) >= k) {
        split_k -= 1;
    }
    return split_k;
}

/// Ports `ggml_vk_guess_stream_k_groups` (ggml-vulkan.cpp:6969 @1579b0254):
/// how many persistent workgroups a stream-K matmul spreads its 256-wide K
/// units over, or 0 for the regular grid.
pub fn guessStreamKGroups(ctx: *const ggml.vulkan.context.BackendCtx, pipeline: *const ggml.vulkan.pipeline.Pipeline, mm: u32, n: u32, k: u32, stride_d: u32, batch: u32, split_k: u32, disable_split_k: bool) u32 {
    const dev = ctx.device;
    if (disable_split_k) return 0;
    if (dev.disable_stream_k) return 0;
    // TODO: Tune the CM1 and scalar workgroup counts before enabling Stream-K.
    if (!dev.coopmat2) return 0;
    if (dev.shader_core_count == 0) return 0;

    const bm = pipeline.wg_denoms[0];
    const bn = pipeline.wg_denoms[1];
    if (bm % 32 != 0 or mm % bm != 0 or n % bn != 0 or k % 256 != 0 or stride_d != mm) return 0;

    const k_units = k / 256;
    if (k_units == 1) return 0;

    const tiles: u64 = @as(u64, mm / bm) *% (n / bn) *% batch;
    const total_work_units: u64 = tiles *% k_units;
    if (total_work_units > std.math.maxInt(u32)) return 0;

    // Coopmat2 tiles are tuned for one resident workgroup per SM.
    const target_groups = dev.shader_core_count;
    const regular_groups: u64 = tiles *% split_k;
    const regular_waves: u64 = ggml.vulkan.ops.ceilDiv(regular_groups, @as(u64, target_groups));
    const regular_capacity: u64 = regular_waves *% target_groups;

    const stream_k_groups: u32 = @intCast(@min(@as(u64, target_groups), total_work_units));
    if (stream_k_groups > dev.properties.limits.maxComputeWorkGroupCount[0] or
        bm / 32 > dev.properties.limits.maxComputeWorkGroupCount[1])
    {
        return 0;
    }
    if (!dev.force_stream_k) {
        if (regular_waves == 1 and stream_k_groups == regular_groups) return 0;
        // Stream-K does not offset its overhead when the regular grid fills most of the last wave.
        // Use a lower cutoff for short K with no K split and narrow N tiles.
        if ((split_k == 1 and k <= 4096 and bn <= 128 and regular_groups *% 4 >= regular_capacity *% 3) or
            regular_groups *% 10 >= regular_capacity *% 9)
        {
            return 0;
        }
    }

    return stream_k_groups;
}

/// Ports `ggml_vk_matmul` (ggml-vulkan.cpp:7029 @1579b0254): batches split
/// over the z workgroup limit, columns over the y limit (each chunk shifts
/// the B and D windows by `b_col_bytes` and `d_col_bytes` a column), with
/// split_k > 1 a pass into scratch and a reduction, and with
/// `stream_k_groups` a persistent stream-K pass and its fixup.
pub fn matmul(
    ctx: *ggml.vulkan.context.BackendCtx,
    subctx: *ggml.vulkan.submit.Context,
    pipeline: *ggml.vulkan.pipeline.Pipeline,
    a: ggml.vulkan.buffer.Subbuffer,
    b: ggml.vulkan.buffer.Subbuffer,
    d: ggml.vulkan.buffer.Subbuffer,
    split_k_buffer: ggml.vulkan.buffer.Subbuffer,
    mm: u32,
    n: u32,
    k: u32,
    stride_a: u32,
    stride_b: u32,
    stride_d: u32,
    batch_stride_a: u32,
    batch_stride_b: u32,
    batch_stride_d: u32,
    split_k: u32,
    stream_k_groups: u32,
    batch: u32,
    ne02: u32,
    ne12: u32,
    broadcast2: u32,
    broadcast3: u32,
    padded_n: u32,
    b_col_bytes: u64,
    d_col_bytes: u64,
) void {
    if (stream_k_groups != 0) {
        ggml.impl.assert(batch_stride_d == mm *% n, "batch_stride_d == m * n");
        if (ctx.prealloc_split_k_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);

        const fixup = ctx.device.pipeline_matmul_stream_k_fixup.?;
        ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);
        ggml.vulkan.context.requestDescriptorSets(ctx, fixup, 1);

        const bm = pipeline.wg_denoms[0];
        const bn = pipeline.wg_denoms[1];
        const k_units_per_tile = k / 256;
        const blocks_m = mm / bm;
        const blocks_n = n / bn;
        const total_work_units = blocks_m *% blocks_n *% batch *% k_units_per_tile;
        const work_units_per_group = total_work_units / stream_k_groups;
        const groups_with_extra_unit = total_work_units % stream_k_groups;

        var pc1: ggml.vulkan.push.MatMat = .{
            .M = mm,
            .N = n,
            .K = k,
            .stride_a = stride_a,
            .stride_b = stride_b,
            .stride_d = stride_d,
            .batch_stride_a = batch_stride_a,
            .batch_stride_b = batch_stride_b,
            .batch_stride_d = batch_stride_d,
            .base_work_group_z = 0,
            .num_batches = batch,
            .k_split = k,
            .ne02 = ne02,
            .ne12 = ne12,
            .broadcast2 = broadcast2,
            .broadcast3 = broadcast3,
            .padded_N = padded_n,
            .k_units_per_tile = k_units_per_tile,
            .work_units_per_group = work_units_per_group,
            .groups_with_extra_unit = groups_with_extra_unit,
        };
        ggml.vulkan.ops.initPushconstFastdivStreamK(&pc1, blocks_m, blocks_n);

        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ a, b, d, split_k_buffer }, &pc1, .{ stream_k_groups *% pipeline.wg_denoms[0], 1, 1 });
        ggml.vulkan.context.syncBuffers(ctx, subctx);

        var pc2: ggml.vulkan.push.MatMatStreamKFixup = .{
            .M = mm,
            .N = n,
            .BM = bm,
            .BN = bn,
            .k_units_per_tile = k_units_per_tile,
            .blocks_m = blocks_m,
            .blocks_n = blocks_n,
            .work_units_per_group = work_units_per_group,
            .groups_with_extra_unit = groups_with_extra_unit,
        };
        ggml.vulkan.ops.initPushconstFastdiv(&pc2);

        ggml.vulkan.context.dispatch(ctx, subctx, fixup, &.{ split_k_buffer, d }, &pc2, .{ stream_k_groups, bm, 1 });
        ctx.prealloc_split_k_need_sync = true;
        return;
    }

    const max_z = ctx.device.properties.limits.maxComputeWorkGroupCount[2];
    var pc: ggml.vulkan.push.MatMat = .{
        .M = mm,
        .N = n,
        .K = k,
        .stride_a = stride_a,
        .stride_b = stride_b,
        .stride_d = stride_d,
        .batch_stride_a = batch_stride_a,
        .batch_stride_b = batch_stride_b,
        .batch_stride_d = batch_stride_d,
        .base_work_group_z = 0,
        .num_batches = batch,
        .k_split = k,
        .ne02 = ne02,
        .ne12 = ne12,
        .broadcast2 = broadcast2,
        .broadcast3 = broadcast3,
        .padded_N = padded_n,
    };
    // The fast divisors depend only on ne12 and the broadcasts, which no chunk changes.
    ggml.vulkan.ops.initPushconstFastdiv(&pc);
    if (split_k == 1) {
        // a small tile can still produce more workgroups than the device allows on the n axis:
        // split the dispatch into n-chunks, shifting the B and D column windows
        const max_n: u64 = @as(u64, ctx.device.properties.limits.maxComputeWorkGroupCount[1]) * pipeline.wg_denoms[1];
        const n_chunks: u64 = ggml.vulkan.ops.ceilDiv(@as(u64, n), max_n);
        ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, @truncate(n_chunks *% ggml.vulkan.ops.ceilDiv(batch, max_z)));

        var n_base: u64 = 0;
        while (n_base < n) : (n_base += max_n) {
            const n_chunk: u32 = @truncate(@min(n - n_base, max_n));
            ggml.impl.assert(n_base *% b_col_bytes < b.size and n_base *% d_col_bytes < d.size, "n_base * b_col_bytes < b.size && n_base * d_col_bytes < d.size");
            ggml.impl.assert(b.size != ggml.vulkan.common.vulkan_c.VK_WHOLE_SIZE and d.size != ggml.vulkan.common.vulkan_c.VK_WHOLE_SIZE, "b.size != VK_WHOLE_SIZE && d.size != VK_WHOLE_SIZE");
            var b_chunk = b;
            var d_chunk = d;
            b_chunk.offset +%= n_base *% b_col_bytes;
            b_chunk.size -%= n_base *% b_col_bytes;
            d_chunk.offset +%= n_base *% d_col_bytes;
            d_chunk.size -%= n_base *% d_col_bytes;

            var base: u32 = 0;
            while (base < batch) {
                const groups_z = @min(batch - base, max_z);
                pc.base_work_group_z = base;
                pc.N = n_chunk;
                pc.padded_N = @truncate(@as(u64, padded_n) -% n_base);
                ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ a, b_chunk, d_chunk, d_chunk }, &pc, .{ mm, n_chunk, groups_z });
                base += groups_z;
            }
        }
        return;
    }

    if (ctx.prealloc_split_k_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);

    ggml.impl.assert(batch_stride_d == mm *% n, "batch_stride_d == m * n");

    // Round the split size up to a multiple of 256 (k-quant alignment)
    const k_split: u32 = @intCast(roundupPow2(ggml.vulkan.ops.ceilDiv(k, split_k), 256));
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, ggml.vulkan.ops.ceilDiv(batch, max_z));

    var base: u32 = 0;
    while (base < batch) {
        const groups_z = @min(batch - base, max_z);
        pc.base_work_group_z = base;
        pc.k_split = k_split;
        // Make sure enough workgroups get assigned for split k to work
        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ a, b, split_k_buffer, split_k_buffer }, &pc, .{ (ggml.vulkan.ops.ceilDiv(mm, pipeline.wg_denoms[0]) *% pipeline.wg_denoms[0]) *% split_k, n, groups_z });
        base += groups_z;
    }
    ggml.vulkan.context.syncBuffers(ctx, subctx);
    const pc2 = [2]u32{ mm *% n *% batch, split_k };
    ggml.vulkan.context.dispatch(ctx, subctx, ctx.device.pipeline_matmul_split_k_reduce.?, &.{ split_k_buffer, d }, &pc2, .{ mm *% n *% batch, 1, 1 });
    ctx.prealloc_split_k_need_sync = true;
}

/// Ports `ggml_vk_mul_mat_id_max_tiles` (ggml-vulkan.cpp:7222 @1579b0254).
pub fn mulMatIdMaxTiles(n_experts: u64, n_rows: u64, bn: u32) u64 {
    // Each nonempty expert can add at most one partial tile to the combined grid.
    return @min(n_rows, ggml.vulkan.ops.ceilDiv(n_rows, @as(u64, bn)) +% @min(n_experts, n_rows) -% 1);
}

/// Ports `ggml_vk_matmul_id` (ggml-vulkan.cpp:7227 @1579b0254): one
/// workgroup row per tile of the prepass's row map, the tiles spread over
/// y and z when they pass the y limit.
pub fn matmulId(
    ctx: *ggml.vulkan.context.BackendCtx,
    subctx: *ggml.vulkan.submit.Context,
    pipeline: *ggml.vulkan.pipeline.Pipeline,
    a: ggml.vulkan.buffer.Subbuffer,
    b: ggml.vulkan.buffer.Subbuffer,
    d: ggml.vulkan.buffer.Subbuffer,
    ids: ggml.vulkan.buffer.Subbuffer,
    expert_count_buf: ggml.vulkan.buffer.Subbuffer,
    mm: u32,
    n: u32,
    k: u32,
    stride_a: u32,
    stride_b: u32,
    stride_d: u32,
    batch_stride_a: u32,
    batch_stride_b: u32,
    batch_stride_d: u32,
    n_as: u32,
    nei0: u32,
    nei1: u32,
    nbi1: u32,
    ne11: u32,
    row_ids_offset: u32,
    max_tiles: u32,
) void {
    const pc: ggml.vulkan.push.MatMatId = .{
        .M = mm,
        .N = n,
        .K = k,
        .stride_a = stride_a,
        .stride_b = stride_b,
        .stride_d = stride_d,
        .batch_stride_a = batch_stride_a,
        .batch_stride_b = batch_stride_b,
        .batch_stride_d = batch_stride_d,
        .nei0 = nei0,
        .nei1 = nei1,
        .nbi1 = nbi1,
        .ne11 = ne11,
        .n_experts = n_as,
        .row_ids_offset = row_ids_offset,
    };
    const tiles_y = @min(max_tiles, ctx.device.properties.limits.maxComputeWorkGroupCount[1]);
    const elements: [3]u32 = .{ mm, tiles_y *% pipeline.wg_denoms[1], ggml.vulkan.ops.ceilDiv(max_tiles, tiles_y) };
    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ a, b, d, ids, expert_count_buf }, &pc, elements);
}

/// The dispatch grid both copy helpers use: up to 512 x 512 x n.
fn cpyElements(ne: u32) [3]u32 {
    if (ne > 262144) return .{ 512, 512, ggml.vulkan.ops.ceilDiv(ne, 262144) };
    if (ne > 512) return .{ 512, ggml.vulkan.ops.ceilDiv(ne, 512), 1 };
    return .{ ne, 1, 1 };
}

/// Ports `ggml_vk_cpy_to_contiguous` (ggml-vulkan.cpp:7401 @1579b0254).
pub fn cpyToContiguous(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, pipeline: *ggml.vulkan.pipeline.Pipeline, tensor: *const ggml.impl.ggml_c.ggml_tensor, in: ggml.vulkan.buffer.Subbuffer, out: ggml.vulkan.buffer.Subbuffer) void {
    const ne = ggml.vulkan.ops.u32Of(ggml.types.ggml_nelements(tensor));
    var pc = ggml.vulkan.ops.unaryPushConstantsInit(tensor, tensor, ne);
    pc.nb10 = 1;
    pc.nb11 = ggml.vulkan.ops.u32Of(tensor.ne[0]);
    pc.nb12 = ggml.vulkan.ops.u32Of(tensor.ne[0] *% tensor.ne[1]);
    pc.nb13 = ggml.vulkan.ops.u32Of(tensor.ne[0] *% tensor.ne[1] *% tensor.ne[2]);
    ggml.vulkan.ops.initPushconstFastdiv(&pc);
    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ in, out }, &pc, cpyElements(ne));
    ggml.vulkan.context.syncBuffers(ctx, subctx);
}

/// Ports `ggml_vk_cpy_to_strided` (ggml-vulkan.cpp:7426 @1579b0254): copy
/// into a caller-defined dense layout, strides in output elements.
pub fn cpyToStrided(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, pipeline: *ggml.vulkan.pipeline.Pipeline, tensor: *const ggml.impl.ggml_c.ggml_tensor, in: ggml.vulkan.buffer.Subbuffer, out: ggml.vulkan.buffer.Subbuffer, nb10: u32, nb11: u32, nb12: u32, nb13: u32) void {
    const ne = ggml.vulkan.ops.u32Of(ggml.types.ggml_nelements(tensor));
    var pc = ggml.vulkan.ops.unaryPushConstantsInit(tensor, tensor, ne);
    pc.nb10 = nb10;
    pc.nb11 = nb11;
    pc.nb12 = nb12;
    pc.nb13 = nb13;
    ggml.vulkan.ops.initPushconstFastdiv(&pc);
    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ in, out }, &pc, cpyElements(ne));
    ggml.vulkan.context.syncBuffers(ctx, subctx);
}

/// Ports `ggml_vk_get_quantize_pipeline` (ggml-vulkan.cpp:7454 @1579b0254).
pub fn getQuantizePipeline(ctx: *ggml.vulkan.context.BackendCtx, t: ggml.impl.ggml_c.ggml_type) *ggml.vulkan.pipeline.Pipeline {
    if (t == ggml.impl.ggml_c.GGML_TYPE_Q8_1) return ctx.device.pipeline_quantize_q8_1_x4.?;
    ggml.impl.fprintfStderr("Missing quantize pipeline for type: %s\n", .{ggml.types.ggml_type_name(t)});
    ggml.impl.abort("fatal error");
}

/// Ports `ggml_vk_quantize_q8_1` (ggml-vulkan.cpp:7464 @1579b0254).
pub fn quantizeQ81(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, in: ggml.vulkan.buffer.Subbuffer, out: ggml.vulkan.buffer.Subbuffer, ne: u32) void {
    const pipeline = getQuantizePipeline(ctx, ggml.impl.ggml_c.GGML_TYPE_Q8_1);
    const num_blocks = ggml.vulkan.ops.ceilDiv(ne, pipeline.wg_denoms[0]);
    // Clamp to the max workgroup count; the shader iterates over the blocks.
    const max_elements = @min(@as(u64, ctx.device.properties.limits.maxComputeWorkGroupCount[0]) * pipeline.wg_denoms[0], std.math.maxInt(u32));
    const elements = @min(ne, @as(u32, @intCast(max_elements)));
    const pc: ggml.vulkan.push.QuantizeQ81 = .{ .ne = ne, .num_blocks = num_blocks };
    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ in, out }, &pc, .{ elements, 1, 1 });
    ggml.vulkan.context.syncBuffers(ctx, subctx);
}

/// Ports `ggml_vk_get_64b_indexing_pipeline` (ggml-vulkan.cpp:7483 @1579b0254):
/// the 64-bit-indexing variant along the pipeline's `next` chain, when the
/// headers have the extension.
pub fn get64bIndexingPipeline(pipeline: *ggml.vulkan.pipeline.Pipeline) *ggml.vulkan.pipeline.Pipeline {
    if (comptime @hasDecl(ggml.vulkan.common.vulkan_c, "VK_EXT_shader_64bit_indexing")) {
        var p: ?*ggml.vulkan.pipeline.Pipeline = pipeline;
        while (p) |q| : (p = q.next) {
            if (q.is_64b_indexing) return q;
        }
    }
    return pipeline;
}

/// A source tensor's binding: through pinned memory on a UMA device when
/// it lives there, else its own buffer at its offset.
pub const Source = struct {
    buf: ?*ggml.vulkan.buffer.Buffer = null,
    offset: u64 = 0,
    uma: bool = false,

    pub fn pinned(ctx: *const ggml.vulkan.context.BackendCtx, t: *const ggml.impl.ggml_c.ggml_tensor) Source {
        var s: Source = .{};
        if (ctx.device.uma) {
            var off: usize = 0;
            s.buf = ggml.vulkan.buffer.hostGet(ctx.device, t.data, &off);
            s.offset = off;
            s.uma = s.buf != null;
        }
        return s;
    }

    /// Falls back to the tensor's own buffer when it was not pinned.
    pub fn resolve(s: *Source, t: *const ggml.impl.ggml_c.ggml_tensor) void {
        if (!s.uma) {
            s.buf = ggml.vulkan.buffer.tensorBuffer(t);
            s.offset = ggml.vulkan.buffer.tensorOffset(t) + t.view_offs;
        }
    }
};

fn typeSizeOf(t: ggml.impl.ggml_c.ggml_type) u64 {
    return ggml.types.ggml_type_size(t);
}

/// Ports `ggml_vk_batch_stride` (ggml-vulkan.cpp:7253 @1579b0254): the batch
/// stride, in elements, of a tensor read in place.
pub fn batchStride(tensor: *const ggml.impl.ggml_c.ggml_tensor) u32 {
    const blck: u64 = @bitCast(ggml.types.ggml_blck_size(tensor.type));
    return @truncate(tensor.nb[2] / ggml.types.ggml_type_size(tensor.type) *% blck);
}

/// Ports `ggml_vk_mul_mat_b_type` (ggml-vulkan.cpp:7498 @1579b0254): the B
/// type a matmul runs with, a performance heuristic over which shaders
/// exist -- q8_1 when src1 can be quantized, the f16 type when preferred,
/// src1's own type when it is read in place, F32 for a BF16 src1, else the
/// f16 type.
pub fn mulMatBType(ctx: *ggml.vulkan.context.BackendCtx, src0_type: ggml.impl.ggml_c.ggml_type, src1: *const ggml.impl.ggml_c.ggml_tensor, f16_type: ggml.impl.ggml_c.ggml_type, prec: ggml.impl.ggml_c.ggml_prec, mul_mat_id: bool, can_quantize_y: bool, prefer_f16_b: bool) ggml.impl.ggml_c.ggml_type {
    const available = struct {
        fn f(cx: *ggml.vulkan.context.BackendCtx, s0t: ggml.impl.ggml_c.ggml_type, b: ggml.impl.ggml_c.ggml_type, p_: ggml.impl.ggml_c.ggml_prec, id: bool) bool {
            return getMulMatMatPipelineMap(cx, s0t, b, p_, id, false) != null;
        }
    }.f;
    if (can_quantize_y and available(ctx, src0_type, ggml.impl.ggml_c.GGML_TYPE_Q8_1, prec, mul_mat_id)) return ggml.impl.ggml_c.GGML_TYPE_Q8_1;
    if (prefer_f16_b and available(ctx, src0_type, f16_type, prec, mul_mat_id)) return f16_type;
    if (ggml.vulkan.op_pipeline.dim01Contiguous(src1) and available(ctx, src0_type, src1.type, prec, mul_mat_id)) return src1.type;
    if (src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16 and available(ctx, src0_type, ggml.impl.ggml_c.GGML_TYPE_F32, prec, mul_mat_id)) return ggml.impl.ggml_c.GGML_TYPE_F32;
    return f16_type;
}

/// Ports `ggml_vk_mul_mat_q_f16` (ggml-vulkan.cpp:7511 @1579b0254): the
/// matrix-matrix path. Operands the chosen shader cannot read directly are
/// converted into `prealloc_x`/`prealloc_y` first -- dequantized to fp16,
/// made contiguous, or quantized to q8_1 for the integer-dot shaders.
pub fn mulMatQF16(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor, disable_split_k: bool) void {
    const dim01 = ggml.vulkan.op_pipeline.dim01Contiguous;
    ggml.impl.assert(dim01(src0) or src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, "ggml_vk_dim01_contiguous(src0) || src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3");
    ggml.impl.assert(dim01(src1) or src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == ggml.impl.ggml_c.GGML_TYPE_F16, "ggml_vk_dim01_contiguous(src1) || src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16");

    const dev = ctx.device;
    const ne00: u64 = @intCast(src0.ne[0]);
    const ne01: u64 = @intCast(src0.ne[1]);
    const ne02: u64 = @intCast(src0.ne[2]);
    const ne03: u64 = @intCast(src0.ne[3]);
    const ne10: u64 = @intCast(src1.ne[0]);
    const ne11: u64 = @intCast(src1.ne[1]);
    const ne12: u64 = @intCast(src1.ne[2]);
    const ne13: u64 = @intCast(src1.ne[3]);
    const ne21: u64 = @intCast(dst.ne[1]);
    const stride_d: u32 = @truncate(dst.nb[1] / typeSizeOf(dst.type));
    const stride_batch_d: u32 = @truncate(stride_d *% ne21);
    const r2 = ne12 / ne02;
    const r3 = ne13 / ne03;
    const prec: ggml.impl.ggml_c.ggml_prec = ggml.ops.ggml_prec_get_acc(dst);

    var qx = Source.pinned(ctx, src0);
    var qy = Source.pinned(ctx, src1);

    const x_non_contig = (dev.coopmat2 and src0.type == ggml.impl.ggml_c.GGML_TYPE_F32) or !dim01(src0);
    // If src0 is BF16, try to use a BF16 x BF16 multiply
    const f16_type: ggml.impl.ggml_c.ggml_type = if (src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16) ggml.impl.ggml_c.GGML_TYPE_BF16 else ggml.impl.ggml_c.GGML_TYPE_F16;

    const is_coopmat = dev.coopmat_support or dev.coopmat2;
    const can_quantize_y = (dev.integer_dot_product or dev.coopmat_int_support) and
        src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(src1) and (ne11 *% ne10) % 4 == 0 and src1PrecAllowsQ8(dst);
    // coopmat shaders are fast enough that memory bandwidth reduction from f16 activations helps
    const prefer_f16_b = is_coopmat and ggml.types.ggml_is_quantized(src0.type) and src1.type == ggml.impl.ggml_c.GGML_TYPE_F32;

    const y_kernel_type = mulMatBType(ctx, src0.type, src1, f16_type, prec, false, can_quantize_y, prefer_f16_b);

    const quantize_y = y_kernel_type == ggml.impl.ggml_c.GGML_TYPE_Q8_1;
    const y_f32_kernel = y_kernel_type == ggml.impl.ggml_c.GGML_TYPE_F32;
    const y_needs_reformat = !quantize_y and (!dim01(src1) or y_kernel_type != src1.type);

    var mmp_type_a = src0.type;
    const mmp_type_b = y_kernel_type;
    var mmp_map: ?[]const ggml.vulkan.pipeline.MatmulPipelinePair = getMulMatMatPipelineMap(ctx, mmp_type_a, mmp_type_b, prec, false, false);

    const qx_needs_dequant = mmp_map == null or x_non_contig;
    const qy_needs_dequant = y_needs_reformat;

    if (qx_needs_dequant) {
        // dequant src0 to f16
        mmp_type_a = f16_type;
        mmp_map = getMulMatMatPipelineMap(ctx, mmp_type_a, mmp_type_b, prec, false, false);
    }

    ggml.impl.assert(mmp_map != null, "mmp_map != nullptr");

    const regular_mmp_map = mmp_map.?;
    var use_stream_k = dev.coopmat2 and !dev.disable_stream_k and !disable_split_k;
    if (use_stream_k) {
        mmp_map = getMulMatMatPipelineMap(ctx, mmp_type_a, mmp_type_b, prec, false, true);
        if (mmp_map == null) {
            mmp_map = regular_mmp_map;
            use_stream_k = false;
        }
    }

    const kpad: u32 = if (quantize_y) 0 else @truncate(alignSize(ne10, guessMatmulPipelineAlignMap(ctx, mmp_map.?, @truncate(ne01), @truncate(ne11), false)));
    const aligned = !quantize_y and ne10 == kpad and ne01 > 8 and ne11 > 8;
    const needs_64b_indexing = ggml.types.ggml_nbytes(src0) > dev.properties.limits.maxStorageBufferRange;
    if (use_stream_k and !aligned) {
        mmp_map = regular_mmp_map;
        use_stream_k = false;
    }
    const mp = mmp_map.?;

    var pipeline = guessMatmulPipelineMap(ctx, mp, @truncate(ne01), @truncate(ne11), aligned, false);

    const narrow_n = mp[mp.len - 1].narrow_n_max != 0 and ne11 <= mp[mp.len - 1].narrow_n_max;
    const split_k = guessSplitK(ctx, @truncate(ne01), @truncate(ne11), @truncate(ne10), disable_split_k, pipeline, narrow_n);
    const stream_k_groups: u32 = if (use_stream_k) guessStreamKGroups(ctx, pipeline, @truncate(ne01), @truncate(ne11), @truncate(ne10), stride_d, @truncate(ne12 *% ne13), split_k, disable_split_k) else 0;
    if (use_stream_k and stream_k_groups == 0) {
        pipeline = guessMatmulPipelineMap(ctx, regular_mmp_map, @truncate(ne01), @truncate(ne11), aligned, false);
    }

    if (needs_64b_indexing) pipeline = get64bIndexingPipeline(pipeline);

    // Reserve extra storage in the N dimension for the Y matrix, so we can avoid bounds-checking
    const padded_n: u32 = if (qy_needs_dequant) @truncate(roundupPow2(@as(u32, @truncate(ne11)), pipeline.wg_denoms[1])) else @truncate(ne11);
    const x_ne: u64 = @intCast(ggml.types.ggml_nelements(src0));
    // 128 elements per Q8_1 x4 block
    const y_ne: u64 = @as(u64, padded_n) *% ne10 *% ne12 *% ne13;
    const d_ne: u64 = @intCast(ggml.types.ggml_nelements(dst));

    const qx_sz = typeSizeOf(src0.type) * x_ne / @as(u64, @intCast(ggml.types.ggml_blck_size(src0.type)));
    const qy_sz = typeSizeOf(src1.type) * y_ne / @as(u64, @intCast(ggml.types.ggml_blck_size(src1.type)));
    const x_sz = if (!qx_needs_dequant) qx_sz else @sizeOf(ggml.impl.ggml_c.ggml_fp16_t) * x_ne;
    const y_sz: u64 = if (quantize_y)
        alignSize(y_ne, 128) * typeSizeOf(ggml.impl.ggml_c.GGML_TYPE_Q8_1) / @as(u64, @intCast(ggml.types.ggml_blck_size(ggml.impl.ggml_c.GGML_TYPE_Q8_1)))
    else if (y_f32_kernel) @sizeOf(f32) * y_ne else @sizeOf(ggml.impl.ggml_c.ggml_fp16_t) * y_ne;
    const d_sz = @sizeOf(f32) * d_ne;

    const to_fp16_vk_0 = if (x_non_contig) ggml.vulkan.op_pipeline.getCpyPipeline(ctx, src0, null, f16_type) else getToFp16(ctx, src0.type);
    const to_fp16_vk_1 = if (y_needs_reformat) ggml.vulkan.op_pipeline.getCpyPipeline(ctx, src1, null, y_kernel_type) else getToFp16(ctx, src1.type);
    ggml.impl.assert(!qx_needs_dequant or to_fp16_vk_0 != null, "!qx_needs_dequant || to_fp16_vk_0 != nullptr");
    ggml.impl.assert(!qy_needs_dequant or to_fp16_vk_1 != null, "!qy_needs_dequant || to_fp16_vk_1 != nullptr");
    const to_q8_1: ?*ggml.vulkan.pipeline.Pipeline = if (quantize_y) getQuantizePipeline(ctx, ggml.impl.ggml_c.GGML_TYPE_Q8_1) else null;

    const stream_k_size: u64 = if (stream_k_groups != 0) @as(u64, stream_k_groups) *% pipeline.wg_denoms[0] *% pipeline.wg_denoms[1] *% @sizeOf(f32) else 0;
    const split_k_size: u64 = if (stream_k_groups != 0) stream_k_size else (if (split_k > 1) d_sz * split_k else 0);
    {
        const max_range = dev.properties.limits.maxStorageBufferRange;
        if ((qx_needs_dequant and x_sz > max_range) or
            (qy_needs_dequant and y_sz > max_range) or
            (split_k_size > max_range))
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
        if (split_k_size != 0 and ctx.prealloc_size_split_k < split_k_size) {
            ctx.prealloc_size_split_k = split_k_size;
            ggml.vulkan.nodes.preallocateBuffers(ctx, subctx);
        }

        // Request descriptor sets
        if (qx_needs_dequant) ggml.vulkan.context.requestDescriptorSets(ctx, to_fp16_vk_0.?, 1);
        if (qy_needs_dequant) ggml.vulkan.context.requestDescriptorSets(ctx, to_fp16_vk_1.?, 1);
        if (quantize_y) ggml.vulkan.context.requestDescriptorSets(ctx, to_q8_1.?, 1);
        if (stream_k_groups == 0 and split_k > 1) ggml.vulkan.context.requestDescriptorSets(ctx, dev.pipeline_matmul_split_k_reduce.?, 1);
    }

    const d_D = ggml.vulkan.buffer.tensorBuffer(dst);
    const d_buf_offset = ggml.vulkan.buffer.tensorOffset(dst) + dst.view_offs;
    ggml.impl.assert(d_D.size >= d_buf_offset + d_sz, "d_D->size >= d_buf_offset + d_sz");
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

    if (x_non_contig) {
        cpyToContiguous(ctx, subctx, to_fp16_vk_0.?, src0, ggml.vulkan.context.subbuffer(ctx, qx.buf.?, qx.offset), ggml.vulkan.context.subbuffer(ctx, d_X, 0));
    } else if (qx_needs_dequant) {
        const pc = [5]u32{ @truncate(ne01), @truncate(ne10), @truncate(ne10), @truncate(ne10), ggml.vulkan.ops.u32Of(ggml.types.ggml_nelements(src0)) };
        ggml.vulkan.context.dispatch(ctx, subctx, to_fp16_vk_0.?, &.{ sub(qx.buf, qx.offset, qx_sz), sub(d_X, 0, x_sz) }, &pc, .{ @truncate(x_ne), 1, 1 });
        ggml.vulkan.context.syncBuffers(ctx, subctx);
    }
    if (y_needs_reformat) {
        if (ctx.prealloc_y_last_pipeline_used != to_fp16_vk_1 or
            ctx.prealloc_y_last_tensor_used != src1 or
            ctx.prealloc_y_last_k_padded)
        {
            if (ctx.prealloc_y_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
            cpyToContiguous(ctx, subctx, to_fp16_vk_1.?, src1, ggml.vulkan.context.subbuffer(ctx, qy.buf.?, qy.offset), ggml.vulkan.context.subbuffer(ctx, d_Y, 0));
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
            quantizeQ81(ctx, subctx, ggml.vulkan.context.subbuffer(ctx, qy.buf.?, qy.offset), ggml.vulkan.context.subbuffer(ctx, d_Y, 0), @truncate(y_ne));
            ctx.prealloc_y_last_pipeline_used = to_q8_1;
            ctx.prealloc_y_last_tensor_used = src1;
            ctx.prealloc_y_last_k_padded = false;
        }
    }

    // The partial tiles of a quantized A rely on the bound range to read zeros past the last row,
    // so the range stays exact: the strided extent of a tensor read in place, the staged size otherwise.
    const x_range: u64 = if (qx_needs_dequant) x_sz else ggml.types.ggml_nbytes(src0);
    const y_range: u64 = if (qy_needs_dequant or quantize_y) y_sz else ggml.types.ggml_nbytes(src1);

    var stride_batch_x: u32 = if (qx_needs_dequant) @truncate(ne00 *% ne01) else batchStride(src0);
    var stride_batch_y: u32 = if (qy_needs_dequant or quantize_y) @truncate(ne10 *% ne11) else batchStride(src1);
    if (!dim01(src0) and !qx_needs_dequant) stride_batch_x = @truncate(src0.nb[0] / typeSizeOf(src0.type));
    if (!dim01(src1) and !qy_needs_dequant and !quantize_y) stride_batch_y = @truncate(src1.nb[0] / typeSizeOf(src1.type));

    // column stride in bytes of the B buffer: raw src1 keeps its own stride, staging buffers are tightly packed
    const b_col_bytes: u64 = if (y_needs_reformat or qy_needs_dequant or quantize_y)
        (if (quantize_y) (ne10 / @as(u64, @intCast(ggml.types.ggml_blck_size(ggml.impl.ggml_c.GGML_TYPE_Q8_1)))) *% typeSizeOf(ggml.impl.ggml_c.GGML_TYPE_Q8_1) else ne10 *% @sizeOf(ggml.impl.ggml_c.ggml_fp16_t))
    else
        src1.nb[1];

    // compute
    matmul(
        ctx,
        subctx,
        pipeline,
        sub(d_X, x_buf_offset, x_range),
        sub(d_Y, y_buf_offset, y_range),
        ggml.vulkan.context.subbuffer(ctx, d_D, d_buf_offset),
        sub(ctx.prealloc_split_k, 0, split_k_size),
        @truncate(ne01),
        @truncate(ne11),
        @truncate(ne10),
        @truncate(ne10),
        @truncate(ne10),
        stride_d,
        stride_batch_x,
        stride_batch_y,
        stride_batch_d,
        split_k,
        stream_k_groups,
        @truncate(ne12 *% ne13),
        @truncate(ne02),
        @truncate(ne12),
        @truncate(r2),
        @truncate(r3),
        padded_n,
        b_col_bytes,
        dst.nb[1],
    );

    if (x_non_contig or qx_needs_dequant) ctx.prealloc_x_need_sync = true;
    if (y_needs_reformat or quantize_y) ctx.prealloc_y_need_sync = true;
}

const vendor_id_amd = 0x1002;
const vendor_id_qualcomm = 0x5143;
const mat_vec_fusion_flags_bias0: u32 = 0x1;
const mat_vec_fusion_flags_bias1: u32 = 0x2;

/// Ports `MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE`, `MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC`
/// and `MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D` (ggml-vulkan-types.h:1202, 1203, 1204 @1579b0254).
pub const mat_vec_fusion_flags_weight_scale: u32 = 0x10;
pub const mat_vec_fusion_flags_weight_scale_vec: u32 = 0x20;
pub const mat_vec_fusion_flags_weight_scale_2d: u32 = 0x40;

/// Ports `ggml_vk_mat_vec_folds_weight_scale` (ggml-vulkan.cpp:7893 @1579b0254):
/// whether the matrix-vector shader applies a weight scale itself, through
/// the F0 slot (free, since scaled matmuls do not fuse). The C++ defaults
/// `swap_inputs` to false.
pub fn matVecFoldsWeightScale(scale: ?*const ggml.impl.ggml_c.ggml_tensor, swap_inputs: bool) bool {
    return scale != null and !swap_inputs and ggml.types.ggml_is_contiguous(scale.?);
}

fn at(cg: *const ggml.impl.CGraph, i: c_int) *ggml.impl.ggml_c.ggml_tensor {
    return cg.nodes[@intCast(i)].?;
}

/// Ports `ggml_vk_should_use_mmvq` (ggml-vulkan.cpp:7809 @1579b0254): whether
/// quantizing B to q8_1 for the integer-dot matrix-vector shader pays.
pub fn shouldUseMmvq(dev: *const ggml.vulkan.device.Device, mm: u32, n: u32, k: u32, src0_type: ggml.impl.ggml_c.ggml_type) bool {
    _ = mm;
    if (dev.mmvq_mode == 1) return true;
    if (dev.mmvq_mode == -1) return false;

    // q6_k only has 2-byte alignment; MMVQ is only a win on Intel.
    const mmvq_q6 = dev.vendor_id == vendor_id_intel;
    if (src0_type == ggml.impl.ggml_c.GGML_TYPE_Q6_K and !mmvq_q6) return false;

    // MMVQ is generally good for batches
    if (n > 1) return true;

    // Quantization overhead is not worth it for small k
    switch (dev.vendor_id) {
        vendor_id_nvidia => {
            if (src0_type == ggml.impl.ggml_c.GGML_TYPE_Q2_0 or src0_type == ggml.impl.ggml_c.GGML_TYPE_Q2_K or src0_type == ggml.impl.ggml_c.GGML_TYPE_Q3_K or src0_type == ggml.impl.ggml_c.GGML_TYPE_IQ1_S or src0_type == ggml.impl.ggml_c.GGML_TYPE_IQ1_M) return true;
            if (k <= 4096) return false;
            return switch (src0_type) {
                ggml.impl.ggml_c.GGML_TYPE_MXFP4, ggml.impl.ggml_c.GGML_TYPE_Q8_0 => dev.architecture == .nvidia_pre_turing,
                else => true,
            };
        },
        vendor_id_amd => {
            if (k < 2048) return false;
            return switch (src0_type) {
                ggml.impl.ggml_c.GGML_TYPE_Q8_0 => dev.architecture == .amd_gcn,
                else => true,
            };
        },
        vendor_id_intel => {
            if (dev.architecture == .intel_xe2) {
                if (src0_type == ggml.impl.ggml_c.GGML_TYPE_Q2_0 or src0_type == ggml.impl.ggml_c.GGML_TYPE_Q2_K or src0_type == ggml.impl.ggml_c.GGML_TYPE_Q3_K or src0_type == ggml.impl.ggml_c.GGML_TYPE_Q6_K) return true;
            }
            // Intel's Windows proprietary driver: MMVQ for !Q2/Q3/Q6 is worse than fp16.
            if (dev.driver_id == ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS) return false;
            if (k < 2048) return false;
            return switch (src0_type) {
                // From tests on A770 Linux, may need more tuning
                ggml.impl.ggml_c.GGML_TYPE_Q4_0, ggml.impl.ggml_c.GGML_TYPE_Q5_1, ggml.impl.ggml_c.GGML_TYPE_IQ4_XS => false,
                else => true,
            };
        },
        vendor_id_qualcomm => return false,
        else => return true,
    }
}

/// The fused bias bindings the matrix-vector shaders take: one or two ADDs
/// after the MUL_MAT, each set only when that ADD was fused.
const Biases = struct {
    f0: ggml.vulkan.buffer.Subbuffer,
    f1: ggml.vulkan.buffer.Subbuffer,
    flags: u32 = 0,
};

/// The `d_F0`/`d_F1` selection shared by the three matrix-vector paths.
/// `second_any_operand` is the q_f16 form, which accepts the bias on
/// either side of the second ADD; p021 and nc take its `src[1]`.
fn fusedBiases(ctx: *const ggml.vulkan.context.BackendCtx, cgraph: *const ggml.impl.CGraph, node_idx: c_int, d_D: ggml.vulkan.buffer.Subbuffer, second_any_operand: bool) Biases {
    const dst = at(cgraph, node_idx);
    var b: Biases = .{ .f0 = d_D, .f1 = d_D };
    if (ctx.num_additional_fused_ops > 0) {
        const add = at(cgraph, node_idx + 1);
        const bias: *const ggml.impl.ggml_c.ggml_tensor = if (add.src[0] == dst) add.src[1] else add.src[0];
        b.f0 = ggml.vulkan.context.tensorSubbuffer(ctx, bias, false);
        b.flags |= mat_vec_fusion_flags_bias0;
    }
    if (if (second_any_operand) ctx.num_additional_fused_ops == 2 else ctx.num_additional_fused_ops > 1) {
        const add = at(cgraph, node_idx + 2);
        const bias: *const ggml.impl.ggml_c.ggml_tensor = if (!second_any_operand) add.src[1] else if (add.src[0] == at(cgraph, node_idx + 1)) add.src[1] else add.src[0];
        b.f1 = ggml.vulkan.context.tensorSubbuffer(ctx, bias, false);
        b.flags |= mat_vec_fusion_flags_bias1;
    }
    return b;
}

/// Ports `ggml_vk_mul_mat_vec_q_f16` (ggml-vulkan.cpp:7897 @1579b0254): the
/// matrix-vector path, for one column or up to `mul_mat_vec_max_cols`,
/// with B optionally quantized to q8_1 and one or two biases fused.
/// `swap_inputs` computes B^T*A for a one-row result, whose flat output
/// is the same as A^T*B's.
pub fn mulMatVecQF16(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, cgraph: *const ggml.impl.CGraph, node_idx: c_int, swap_inputs: bool) void {
    const dim01 = ggml.vulkan.op_pipeline.dim01Contiguous;
    const dst = at(cgraph, node_idx);
    const src0: *const ggml.impl.ggml_c.ggml_tensor = dst.src[if (swap_inputs) 1 else 0];
    const src1: *const ggml.impl.ggml_c.ggml_tensor = dst.src[if (swap_inputs) 0 else 1];
    ggml.impl.assert(dim01(src0) or src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, "ggml_vk_dim01_contiguous(src0) || src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3");
    ggml.impl.assert(dim01(src1) or src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == ggml.impl.ggml_c.GGML_TYPE_F16, "ggml_vk_dim01_contiguous(src1) || src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16");

    const dev = ctx.device;
    const limits = &dev.properties.limits;
    const ne00: u64 = @intCast(src0.ne[0]);
    const ne01: u64 = @intCast(src0.ne[1]);
    const ne02: u64 = @intCast(src0.ne[2]);
    const ne03: u64 = @intCast(src0.ne[3]);
    const ne10: u64 = @intCast(src1.ne[0]);
    const ne11: u64 = @intCast(src1.ne[1]);
    const ne12: u64 = @intCast(src1.ne[2]);
    const ne13: u64 = @intCast(src1.ne[3]);
    const ne20: u64 = @intCast(dst.ne[if (swap_inputs) 1 else 0]);
    const ne21: u64 = @intCast(dst.ne[if (swap_inputs) 0 else 1]);
    const r2 = ne12 / ne02;
    const r3 = ne13 / ne03;

    // batch_n computes a few vector results and assumes ne12 and ne13 are
    // 1; it overloads the batch strides to hold the row strides.
    ggml.impl.assert(ne11 == 1 or ne12 *% ne13 == 1, "ne11 == 1 || ne12 * ne13 == 1");
    const batch_n = ne11 > 1;

    const x_non_contig = !dim01(src0);

    // BF16 src1 has no mul_mat_vec B-type; widen to F32
    const widen_bf16 = src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16;
    const y_non_contig = !dim01(src1) or widen_bf16;

    const y_kernel_type: ggml.impl.ggml_c.ggml_type = if (widen_bf16) ggml.impl.ggml_c.GGML_TYPE_F32 else src1.type;
    const f16_f32_kernel = y_kernel_type == ggml.impl.ggml_c.GGML_TYPE_F32;
    var quantize_y = dev.integer_dot_signed and src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(src1) and !y_non_contig and (ne11 *% ne10) % 4 == 0 and
        (swap_inputs or src1PrecAllowsQ8(dst)) and shouldUseMmvq(dev, @truncate(ne01), @truncate(ne11), @truncate(ne10), src0.type);

    const to_fp16_vk_0: ?*ggml.vulkan.pipeline.Pipeline = if (x_non_contig) ggml.vulkan.op_pipeline.getCpyPipeline(ctx, src0, null, src0.type) else null;
    const to_fp16_vk_1 = if (y_non_contig) ggml.vulkan.op_pipeline.getCpyPipeline(ctx, src1, null, y_kernel_type) else getToFp16(ctx, src1.type);

    // Check for mmq first
    var dmmv: ?*ggml.vulkan.pipeline.Pipeline = if (quantize_y) getDequantizeMulMatVec(ctx, src0.type, ggml.impl.ggml_c.GGML_TYPE_Q8_1, @truncate(ne11), @truncate(ne20), @truncate(ne00)) else null;
    if (dmmv == null) {
        // Fall back to f16 dequant mul mat
        dmmv = getDequantizeMulMatVec(ctx, src0.type, y_kernel_type, @truncate(ne11), @truncate(ne20), @truncate(ne00));
        quantize_y = false;
    }
    const to_q8_1: ?*ggml.vulkan.pipeline.Pipeline = if (quantize_y) getQuantizePipeline(ctx, ggml.impl.ggml_c.GGML_TYPE_Q8_1) else null;

    if (ggml.types.ggml_nbytes(src0) > limits.maxStorageBufferRange) dmmv = get64bIndexingPipeline(dmmv.?);

    const qx_needs_dequant = x_non_contig;
    const qy_needs_dequant = !quantize_y and ((src1.type != ggml.impl.ggml_c.GGML_TYPE_F16 and !f16_f32_kernel) or y_non_contig);

    // Not implemented
    ggml.impl.assert(y_non_contig or !qy_needs_dequant, "y_non_contig || !qy_needs_dequant");
    ggml.impl.assert(!qx_needs_dequant or to_fp16_vk_0 != null, "!qx_needs_dequant || to_fp16_vk_0 != nullptr");
    ggml.impl.assert(!qy_needs_dequant or to_fp16_vk_1 != null, "!qy_needs_dequant || to_fp16_vk_1 != nullptr");
    const pipeline = dmmv orelse ggml.impl.abort("GGML_ASSERT(dmmv != nullptr) failed");

    const x_ne: u64 = @intCast(ggml.types.ggml_nelements(src0));
    const y_ne: u64 = @intCast(ggml.types.ggml_nelements(src1));
    const min_align: u64 = limits.minStorageBufferOffsetAlignment;

    const qx_sz = alignSize(typeSizeOf(src0.type) * x_ne / @as(u64, @intCast(ggml.types.ggml_blck_size(src0.type))), min_align);
    const x_sz = if (x_non_contig) alignSize(typeSizeOf(src0.type) * x_ne, min_align) else qx_sz;
    const y_sz: u64 = if (quantize_y)
        alignSize(y_ne, 128) * typeSizeOf(ggml.impl.ggml_c.GGML_TYPE_Q8_1) / @as(u64, @intCast(ggml.types.ggml_blck_size(ggml.impl.ggml_c.GGML_TYPE_Q8_1)))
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
    }

    const d_D = ggml.vulkan.context.tensorSubbuffer(ctx, at(cgraph, node_idx + ctx.num_additional_fused_ops), false);
    const d_Qx = ggml.vulkan.context.tensorSubbuffer(ctx, src0, false);
    const d_Qy = ggml.vulkan.context.tensorSubbuffer(ctx, src1, false);
    var d_X: ggml.vulkan.buffer.Subbuffer = undefined;
    var d_Y: ggml.vulkan.buffer.Subbuffer = undefined;
    if (qx_needs_dequant) {
        d_X = sub(ctx.prealloc_x, 0, ctx.prealloc_x.?.size);
    } else {
        d_X = d_Qx;
        ggml.impl.assert(qx_sz == x_sz, "qx_sz == x_sz");
    }
    d_Y = if (qy_needs_dequant or quantize_y) sub(ctx.prealloc_y, 0, ctx.prealloc_y.?.size) else d_Qy;

    if (x_non_contig) {
        if (ctx.prealloc_x_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
        ggml.impl.assert(x_sz == alignSize(typeSizeOf(src0.type) * x_ne, min_align), "x_sz == ggml_vk_align_size(ggml_type_size(src0->type) * x_ne, ctx->device->properties.limits.minStorageBufferOffsetAlignment)");
        cpyToContiguous(ctx, subctx, to_fp16_vk_0.?, src0, d_Qx, d_X);
    }
    if (y_non_contig) {
        ggml.impl.assert(y_sz == typeSizeOf(y_kernel_type) * y_ne, "y_sz == ggml_type_size(y_kernel_type) * y_ne");
        if (ctx.prealloc_y_last_pipeline_used != to_fp16_vk_1 or
            ctx.prealloc_y_last_tensor_used != src1 or
            ctx.prealloc_y_last_k_padded)
        {
            if (ctx.prealloc_y_need_sync) ggml.vulkan.context.syncBuffers(ctx, subctx);
            cpyToContiguous(ctx, subctx, to_fp16_vk_1.?, src1, d_Qy, d_Y);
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
            quantizeQ81(ctx, subctx, d_Qy, d_Y, @truncate(y_ne));
            ctx.prealloc_y_last_pipeline_used = to_q8_1;
            ctx.prealloc_y_last_tensor_used = src1;
            ctx.prealloc_y_last_k_padded = false;
        }
    }

    // For batch_n, A is the same for each batch, and B/D use the row stride as the batch stride
    var stride_batch_x: u32 = if (batch_n) 0 else if (qx_needs_dequant) @truncate(ne00 *% ne01) else batchStride(src0);
    var stride_batch_y: u32 = if (batch_n) @truncate(ne10) else if (qy_needs_dequant or quantize_y) @truncate(ne10 *% ne11) else batchStride(src1);
    const stride_batch_d: u32 = if (batch_n) @truncate(ne20) else @truncate(ne20 *% ne21);
    if (!dim01(src0) and !qx_needs_dequant) stride_batch_x = @truncate(src0.nb[0] / typeSizeOf(src0.type));
    if (!dim01(src1) and !qy_needs_dequant) stride_batch_y = @truncate(src1.nb[0] / typeSizeOf(src1.type));

    const max_groups_x = limits.maxComputeWorkGroupCount[0];
    var groups_x: u32 = @truncate(ne01);
    var groups_z: u32 = 1;
    if (ne01 > max_groups_x) {
        groups_z = 64;
        groups_x = ggml.vulkan.ops.ceilDiv(groups_x, groups_z);
    }

    var biases = fusedBiases(ctx, cgraph, node_idx, d_D, true);

    // fold weight scale (src[2]) via the F0 slot, free since scaled matmuls don't fuse
    if (matVecFoldsWeightScale(dst.src[2], swap_inputs)) {
        biases.f0 = ggml.vulkan.context.tensorSubbuffer(ctx, dst.src[2], false);
        biases.flags |= mat_vec_fusion_flags_weight_scale;
        if (ggml.types.ggml_nelements(dst.src[2]) > 1) biases.flags |= mat_vec_fusion_flags_weight_scale_vec;
    }

    const batches: u32 = @truncate(ne12 *% ne13);
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, ggml.vulkan.ops.ceilDiv(batches, limits.maxComputeWorkGroupCount[1]));

    var base_work_group_y: u32 = 0;
    while (base_work_group_y < batches) {
        const groups_y = @min(batches - base_work_group_y, limits.maxComputeWorkGroupCount[1]);
        const pc: ggml.vulkan.push.MatVec = .{
            .ncols = @truncate(ne00),
            .stride_a = @truncate(ne10),
            .stride_b = @truncate(ne10),
            .stride_d = @truncate(ne01),
            .batch_stride_a = stride_batch_x,
            .batch_stride_b = stride_batch_y,
            .batch_stride_d = stride_batch_d,
            .fusion_flags = biases.flags,
            .base_work_group_y = base_work_group_y,
            .ne02 = @truncate(ne02),
            .ne12 = @truncate(ne12),
            .broadcast2 = @truncate(r2),
            .broadcast3 = @truncate(r3),
        };
        ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ d_X, d_Y, d_D, biases.f0, biases.f1 }, &pc, .{ groups_x, groups_y, groups_z });
        base_work_group_y += groups_y;
    }

    if (x_non_contig) ctx.prealloc_x_need_sync = true;
    if (y_non_contig or quantize_y) ctx.prealloc_y_need_sync = true;
}

/// Ports `ggml_vk_mul_mat_vec_p021_f16_f32` (ggml-vulkan.cpp:8153 @1579b0254):
/// f16 x f32 over the 0213-permuted operands attention produces, with
/// several Q heads per K head under grouped-query attention.
pub fn mulMatVecP021F16F32(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, cgraph: *const ggml.impl.CGraph, node_idx: c_int) void {
    const dst = at(cgraph, node_idx);
    const src0: *const ggml.impl.ggml_c.ggml_tensor = dst.src[0];
    const src1: *const ggml.impl.ggml_c.ggml_tensor = dst.src[1];
    ggml.impl.assert(ggml.types.ggml_is_permuted(src0) and ggml.types.ggml_is_permuted(src1), "ggml_is_permuted(src0) && ggml_is_permuted(src1)");
    ggml.impl.assert(src0.nb[0] <= src0.nb[1] and src0.nb[2] <= src0.nb[3], "src0->nb[0] <= src0->nb[1] && src0->nb[2] <= src0->nb[3]");
    ggml.impl.assert(src1.nb[0] <= src1.nb[1] and src1.nb[2] <= src1.nb[3], "src1->nb[0] <= src1->nb[1] && src1->nb[2] <= src1->nb[3]");
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F16, "src0->type == GGML_TYPE_F16");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src1->type == GGML_TYPE_F32");

    const ne00: u64 = @intCast(src0.ne[0]);
    const ne01: u64 = @intCast(src0.ne[1]);
    const ne02: u64 = @intCast(src0.ne[2]);
    const ne11: u64 = @intCast(src1.ne[1]);
    const ne12: u64 = @intCast(src1.ne[2]);
    ggml.impl.assert(ne11 == 1, "ne11 == 1");

    // With grouped query attention there are > 1 Q matrices per K, V matrix.
    var gqa_ratio: u32 = @as(u32, @truncate(ne12)) / @as(u32, @truncate(ne02));
    if (gqa_ratio > 8 or gqa_ratio == 0 or ne12 != ne02 *% gqa_ratio) gqa_ratio = 1;

    var pipeline = ctx.device.pipeline_mul_mat_vec_p021_f16_f32[gqa_ratio - 1].?;
    if (ggml.types.ggml_nbytes(src0) > ctx.device.properties.limits.maxStorageBufferRange) pipeline = get64bIndexingPipeline(pipeline);
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const out = at(cgraph, node_idx + ctx.num_additional_fused_ops);
    const d_D = ggml.vulkan.context.tensorSubbuffer(ctx, out, true);
    const d_Qx = ggml.vulkan.context.tensorSubbuffer(ctx, src0, false);
    const d_Qy = ggml.vulkan.context.tensorSubbuffer(ctx, src1, true);
    const biases = fusedBiases(ctx, cgraph, node_idx, d_D, false);

    var pc: ggml.vulkan.push.MatVecP021 = .{
        .ncols_x = @truncate(ne00),
        .nrows_x = @truncate(ne01),
        .nchannels_x = @truncate(ne02),
        .nchannels_y = @truncate(ne12),
        .b_offset = 0,
        .d_offset = 0,
        .fusion_flags = biases.flags,
    };
    ggml.vulkan.ops.initPushconstTensorOffsets(ctx, &pc, src0, src1, null, null, out);

    var workgroups_z: u32 = @truncate(ne12);
    // When gqa_ratio > 1, each invocation does multiple rows and we can launch fewer workgroups
    if (gqa_ratio > 1) workgroups_z /= gqa_ratio;

    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ d_Qx, d_Qy, d_D, biases.f0, biases.f1 }, &pc, .{ 1, @truncate(ne01), workgroups_z });
}

/// Ports `ggml_vk_mul_mat_vec_nc_f16_f32` (ggml-vulkan.cpp:8245 @1579b0254):
/// f16 x f32 with a non-contiguous, unpermuted A.
pub fn mulMatVecNcF16F32(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, cgraph: *const ggml.impl.CGraph, node_idx: c_int) void {
    const dst = at(cgraph, node_idx);
    const src0: *const ggml.impl.ggml_c.ggml_tensor = dst.src[0];
    const src1: *const ggml.impl.ggml_c.ggml_tensor = dst.src[1];
    ggml.impl.assert(!ggml.types.ggml_is_transposed(src0), "!ggml_is_transposed(src0)");
    ggml.impl.assert(!ggml.types.ggml_is_transposed(src1), "!ggml_is_transposed(src1)");
    ggml.impl.assert(!ggml.types.ggml_is_permuted(src0), "!ggml_is_permuted(src0)");
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F16, "src0->type == GGML_TYPE_F16");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src1->type == GGML_TYPE_F32");

    const ne00: u64 = @intCast(src0.ne[0]);
    const ne01: u64 = @intCast(src0.ne[1]);
    const ne02: u64 = @intCast(src0.ne[2]);
    const ne03: u64 = @intCast(src0.ne[3]);
    const ne11: u64 = @intCast(src1.ne[1]);
    const ne12: u64 = @intCast(src1.ne[2]);
    const f16sz = @sizeOf(ggml.impl.ggml_c.ggml_fp16_t);

    const nb03: u32 = @truncate(src0.nb[3] / f16sz);
    const nb13: u32 = @truncate(src1.nb[3] / @sizeOf(f32));
    const nb23: u32 = @truncate(dst.nb[3] / @sizeOf(f32));

    ggml.impl.assert(ne11 == 1, "ne11 == 1");
    ggml.impl.assert(src0.ne[3] == src1.ne[3], "src0->ne[3] == src1->ne[3]"); // checked in ggml_vk_mul_mat

    const row_stride_x: u32 = @truncate(src0.nb[1] / f16sz);
    const channel_stride_x: u32 = @truncate(src0.nb[2] / f16sz);
    const channel_stride_y: u32 = @truncate(src1.nb[2] / @sizeOf(f32));

    var pipeline = ctx.device.pipeline_mul_mat_vec_nc_f16_f32.?;
    if (ggml.types.ggml_nbytes(src0) > ctx.device.properties.limits.maxStorageBufferRange) pipeline = get64bIndexingPipeline(pipeline);
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const out = at(cgraph, node_idx + ctx.num_additional_fused_ops);
    const d_D = ggml.vulkan.context.tensorSubbuffer(ctx, out, true);
    const d_Qx = ggml.vulkan.context.tensorSubbuffer(ctx, src0, false);
    const d_Qy = ggml.vulkan.context.tensorSubbuffer(ctx, src1, true);
    const biases = fusedBiases(ctx, cgraph, node_idx, d_D, false);

    var pc: ggml.vulkan.push.MatVecNc = .{
        .ncols_x = @truncate(ne00),
        .nrows_x = @truncate(ne01),
        .row_stride_x = row_stride_x,
        .channel_stride_x = channel_stride_x,
        .channel_stride_y = channel_stride_y,
        .channel_x_divisor = @truncate(ne12 / ne02),
        .ne12 = @truncate(ne12),
        .b_offset = 0,
        .d_offset = 0,
        .nb03 = nb03,
        .nb13 = nb13,
        .nb23 = nb23,
        .fusion_flags = biases.flags,
    };
    ggml.vulkan.ops.initPushconstTensorOffsets(ctx, &pc, src0, src1, null, null, out);

    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ d_Qx, d_Qy, d_D, biases.f0, biases.f1 }, &pc, .{ @truncate(ne03), @truncate(ne01), @truncate(ne12) });
}

/// Ports `ggml_vk_fwht_pipeline_idx` (ggml-vulkan.cpp:8339 @1579b0254).
fn fwhtPipelineIdx(n: i64) i32 {
    return switch (n) {
        64 => 0,
        128 => 1,
        256 => 2,
        512 => 3,
        1024 => 4,
        2048 => 5,
        4096 => 6,
        8192 => 7,
        else => -1,
    };
}

/// Ports `ggml_vk_can_use_fwht` (ggml-vulkan.cpp:8353 @1579b0254): a
/// MUL_MAT whose A is hinted to be a Hadamard matrix runs as a fast
/// Walsh-Hadamard transform of B instead.
fn canUseFwht(ctx: *const ggml.vulkan.context.BackendCtx, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *const ggml.impl.ggml_c.ggml_tensor) bool {
    if (ctx.num_additional_fused_ops != 0) return false;
    if (dst.op_params[1] != ggml.impl.ggml_c.GGML_HINT_SRC0_IS_HADAMARD) return false;
    if (dst.type != ggml.impl.ggml_c.GGML_TYPE_F32) return false;
    if (src1.type != ggml.impl.ggml_c.GGML_TYPE_F32 and src1.type != ggml.impl.ggml_c.GGML_TYPE_F16) return false;
    const src_f16 = src1.type == ggml.impl.ggml_c.GGML_TYPE_F16;
    const idx = fwhtPipelineIdx(src1.ne[0]);
    if (idx < 0) return false;
    const i: usize = @intCast(idx);
    if ((if (src_f16) ctx.device.pipeline_fwht_f16[i] else ctx.device.pipeline_fwht_f32[i]) == null) return false;
    if (!ggml.types.ggml_is_contiguous(src1)) return false;
    ggml.impl.assert(ggml.types.ggml_is_contiguous(dst), "ggml_is_contiguous(dst)");
    return true;
}

/// Ports `ggml_vk_fwht` (ggml-vulkan.cpp:8385 @1579b0254).
fn fwht(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const idx: usize = @intCast(fwhtPipelineIdx(src.ne[0]));
    const pipeline = (if (src.type == ggml.impl.ggml_c.GGML_TYPE_F16) ctx.device.pipeline_fwht_f16[idx] else ctx.device.pipeline_fwht_f32[idx]).?;

    const rows_per_workgroup = ctx.device.fwht_rows_per_wg[idx];
    ggml.impl.assert(rows_per_workgroup > 0, "rows_per_workgroup > 0");
    const n_rows = ggml.vulkan.ops.u32Of(ggml.types.ggml_nrows(src));
    const max_workgroups_x = ctx.device.properties.limits.maxComputeWorkGroupCount[0];
    const workgroups_x = @min(ggml.vulkan.ops.ceilDiv(n_rows, rows_per_workgroup), max_workgroups_x);
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const src_buf = ggml.vulkan.context.tensorSubbuffer(ctx, src, true);
    const dst_buf = ggml.vulkan.context.tensorSubbuffer(ctx, dst, true);

    var pc: ggml.vulkan.push.Fwht = .{ .n_rows = n_rows, .src_offset = 0, .dst_offset = 0, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(src.ne[0]))) };
    ggml.vulkan.ops.initPushconstTensorOffsets(ctx, &pc, src, null, null, null, dst);
    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ src_buf, dst_buf }, &pc, .{ workgroups_x, 1, 1 });
}

/// Ports `ggml_vk_nb_elem` (ggml-vulkan.cpp:8412 @1579b0254): a stride in
/// elements.
fn nbElem(t: *const ggml.impl.ggml_c.ggml_tensor, i: usize) u32 {
    return @truncate(t.nb[i] / ggml.types.ggml_type_size(t.type));
}

/// Ports `ggml_vk_mul_mat_scale` (ggml-vulkan.cpp:8416 @1579b0254): multiplies
/// a matmul's f32 result in place by its quantization scale -- `src[2]` of a
/// MUL_MAT, `src[3]` of a MUL_MAT_ID, where it may be per expert, or per
/// output channel and expert, selected through the ids.
pub fn mulMatScale(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const is_id = dst.op == ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID;
    const scale_: ?*const ggml.impl.ggml_c.ggml_tensor = if (is_id) dst.src[3] else dst.src[2];
    const ids: ?*const ggml.impl.ggml_c.ggml_tensor = if (is_id) dst.src[2] else null;

    ggml.impl.assert(scale_ != null and scale_.?.type == ggml.impl.ggml_c.GGML_TYPE_F32, "scale != nullptr && scale->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(dst), "dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst)");
    const scale = scale_.?;

    const per_channel_expert = is_id and scale.ne[0] == dst.ne[0] and scale.ne[1] == dst.src[0].*.ne[2];
    const per_expert = is_id and (ggml.types.ggml_nelements(scale) == dst.src[0].*.ne[2] or per_channel_expert);

    const pipeline = ctx.device.pipeline_mul_mat_scale_f32.?;
    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    ggml.vulkan.context.syncBuffers(ctx, subctx);

    const d_D = ggml.vulkan.context.tensorSubbuffer(ctx, dst, false);
    const d_S = ggml.vulkan.context.tensorSubbuffer(ctx, scale, false);
    const d_I = if (is_id) ggml.vulkan.context.tensorSubbuffer(ctx, ids.?, true) else d_S;

    var pc: ggml.vulkan.push.MulMatScale = .{
        .ne0 = ggml.vulkan.ops.u32Of(dst.ne[0]),
        .ne1 = ggml.vulkan.ops.u32Of(dst.ne[1]),
        .ne2 = ggml.vulkan.ops.u32Of(dst.ne[2]),
        .ne3 = ggml.vulkan.ops.u32Of(dst.ne[3]),
        .sne0 = ggml.vulkan.ops.u32Of(scale.ne[0]),
        .sne1 = ggml.vulkan.ops.u32Of(scale.ne[1]),
        .sne2 = ggml.vulkan.ops.u32Of(scale.ne[2]),
        .sne3 = ggml.vulkan.ops.u32Of(scale.ne[3]),
        .snb0 = nbElem(scale, 0),
        .snb1 = nbElem(scale, 1),
        .snb2 = nbElem(scale, 2),
        .snb3 = nbElem(scale, 3),
        .per_expert = if (per_channel_expert) 2 else if (per_expert) 1 else 0,
        .has_ids = @intFromBool(is_id),
        .ids_s0 = if (is_id) @truncate(ids.?.nb[0] / @sizeOf(i32)) else 0,
        .ids_s1 = if (is_id) @truncate(ids.?.nb[1] / @sizeOf(i32)) else 0,
        .ids_offset = if (is_id) ggml.vulkan.context.getMisalignBytes(ctx, ids.?) / @as(u32, @sizeOf(i32)) else 0,
        .ne_012mp = 0,
        .ne_012L = 0,
        .ne_01mp = 0,
        .ne_01L = 0,
        .ne_0mp = 0,
        .ne_0L = 0,
    };
    ggml.vulkan.ops.initFastdivValues(pc.ne0 *% pc.ne1 *% pc.ne2, &pc.ne_012mp, &pc.ne_012L);
    ggml.vulkan.ops.initFastdivValues(pc.ne0 *% pc.ne1, &pc.ne_01mp, &pc.ne_01L);
    ggml.vulkan.ops.initFastdivValues(pc.ne0, &pc.ne_0mp, &pc.ne_0L);

    const total: u64 = @bitCast(ggml.types.ggml_nelements(dst));
    const max_elems: u64 = @as(u64, ctx.device.properties.limits.maxComputeWorkGroupCount[0]) * 256;
    const elements0: u32 = @truncate(@min(total, max_elems));

    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ d_D, d_S, d_I }, &pc, .{ elements0, 1, 1 });
}

/// Ports `ggml_vk_dsv4_hc_comb` (ggml-vulkan.cpp:8458 @1579b0254): the
/// DeepSeek-V4 hyper-connection combine matrix, one token per 16 lanes.
pub fn dsv4HcComb(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, mixes: *const ggml.impl.ggml_c.ggml_tensor, scale: *const ggml.impl.ggml_c.ggml_tensor, base: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const pipeline = ctx.device.pipeline_dsv4_hc_comb_f32 orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");
    const n_tokens: u32 = @truncate(@as(u64, @bitCast(mixes.ne[1])));

    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const mixes_buf = ggml.vulkan.context.tensorSubbuffer(ctx, mixes, true);
    const scale_buf = ggml.vulkan.context.tensorSubbuffer(ctx, scale, true);
    const base_buf = ggml.vulkan.context.tensorSubbuffer(ctx, base, true);
    const dst_buf = ggml.vulkan.context.tensorSubbuffer(ctx, dst, true);

    var pc: ggml.vulkan.push.Dsv4HcComb = .{
        .n_tokens = n_tokens,
        .nbm0 = nbElem(mixes, 0),
        .nbm1 = nbElem(mixes, 1),
        .nbs0 = nbElem(scale, 0),
        .nbb0 = nbElem(base, 0),
        .nbd0 = nbElem(dst, 0),
        .nbd1 = nbElem(dst, 1),
        .nbd2 = nbElem(dst, 2),
        .m_offset = 0,
        .s_offset = 0,
        .b_offset = 0,
        .d_offset = 0,
        .eps = @bitCast(dst.op_params[0]),
        .n_iter = @bitCast(dst.op_params[1]),
    };
    ggml.vulkan.ops.initPushconstTensorOffsets(ctx, &pc, mixes, scale, base, null, dst);

    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ mixes_buf, scale_buf, base_buf, dst_buf }, &pc, .{ n_tokens, 1, 1 });
}

/// Ports `ggml_vk_dsv4_hc_pre` (ggml-vulkan.cpp:8488 @1579b0254): the
/// weighted sum of a token's hyper-connection streams.
pub fn dsv4HcPre(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, x: *const ggml.impl.ggml_c.ggml_tensor, weights: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const scale: f32 = @bitCast(dst.op_params[0]);
    const gated = dst.op_params[1] != 0;

    const pipeline = (if (gated) ctx.device.pipeline_dsv4_hc_pre_gated_f32 else ctx.device.pipeline_dsv4_hc_pre_f32) orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");
    const n_embd: u32 = @truncate(@as(u64, @bitCast(x.ne[0])));
    const n_tokens: u32 = @truncate(@as(u64, @bitCast(x.ne[2])));

    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const x_buf = ggml.vulkan.context.tensorSubbuffer(ctx, x, true);
    const w_buf = ggml.vulkan.context.tensorSubbuffer(ctx, weights, true);
    const d_buf = ggml.vulkan.context.tensorSubbuffer(ctx, dst, true);

    var pc: ggml.vulkan.push.Dsv4HcPre = .{
        .n_embd = n_embd,
        .n_tokens = n_tokens,
        .nbx0 = nbElem(x, 0),
        .nbx1 = nbElem(x, 1),
        .nbx2 = nbElem(x, 2),
        .nbw0 = nbElem(weights, 0),
        .nbw1 = nbElem(weights, 1),
        .nbw2 = nbElem(weights, 2),
        .nbd0 = nbElem(dst, 0),
        .nbd1 = nbElem(dst, 1),
        .x_offset = 0,
        .w_offset = 0,
        .d_offset = 0,
        .scale = scale,
    };
    ggml.vulkan.ops.initPushconstTensorOffsets(ctx, &pc, x, weights, null, null, dst);

    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ x_buf, w_buf, d_buf }, &pc, .{ n_embd, n_tokens, 1 });
}

/// Ports `ggml_vk_dsv4_hc_post` (ggml-vulkan.cpp:8519 @1579b0254): the
/// streams' update from a layer's output, its post weights and the combine
/// matrix -- or, with no `comb`, the identity, through the `nocomb`
/// pipeline, with `x` bound in its slot. With `gate_scale_in`, the fused
/// `HC_POST_GATE`: `post` is `scale(sigmoid(scale(p_src)))` and the shader
/// applies the gate to `p_src` itself.
pub fn dsv4HcPost(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, x: *const ggml.impl.ggml_c.ggml_tensor, residual: *const ggml.impl.ggml_c.ggml_tensor, post: *const ggml.impl.ggml_c.ggml_tensor, comb: ?*const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor, gate_scale_in: ?*const ggml.impl.ggml_c.ggml_tensor) void {
    const pipeline = (if (comb != null) ctx.device.pipeline_dsv4_hc_post_f32 else ctx.device.pipeline_dsv4_hc_post_nocomb_f32) orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");
    const n_embd: u32 = @truncate(@as(u64, @bitCast(x.ne[0])));
    const n_tokens: u32 = @truncate(@as(u64, @bitCast(x.ne[1])));

    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const x_buf = ggml.vulkan.context.tensorSubbuffer(ctx, x, true);
    const r_buf = ggml.vulkan.context.tensorSubbuffer(ctx, residual, true);
    // with a fused gate, post is scale(sigmoid(scale(p_src))) and the shader applies it to p_src
    const p_src: *const ggml.impl.ggml_c.ggml_tensor = if (gate_scale_in) |g| g.src[0] else post;
    const p_buf = ggml.vulkan.context.tensorSubbuffer(ctx, p_src, true);
    const c_buf = if (comb) |cb| ggml.vulkan.context.tensorSubbuffer(ctx, cb, true) else x_buf;
    const d_buf = ggml.vulkan.context.tensorSubbuffer(ctx, dst, true);

    var pc: ggml.vulkan.push.Dsv4HcPost = .{
        .n_embd = n_embd,
        .n_tokens = n_tokens,
        .nbx0 = nbElem(x, 0),
        .nbx1 = nbElem(x, 1),
        .nbr0 = nbElem(residual, 0),
        .nbr1 = nbElem(residual, 1),
        .nbr2 = nbElem(residual, 2),
        .nbp0 = nbElem(p_src, 0),
        .nbp1 = nbElem(p_src, 1),
        .nbc0 = if (comb) |cb| nbElem(cb, 0) else 0,
        .nbc1 = if (comb) |cb| nbElem(cb, 1) else 0,
        .nbc2 = if (comb) |cb| nbElem(cb, 2) else 0,
        .nbd0 = nbElem(dst, 0),
        .nbd1 = nbElem(dst, 1),
        .nbd2 = nbElem(dst, 2),
        .x_offset = 0,
        .r_offset = 0,
        .p_offset = 0,
        .c_offset = 0,
        .d_offset = 0,
        .gate = if (gate_scale_in != null) 1 else 0,
        .gate_scale_in = if (gate_scale_in) |g| @bitCast(g.op_params[0]) else 1.0,
        .gate_scale_out = if (gate_scale_in != null) @bitCast(post.op_params[0]) else 1.0,
    };
    ggml.vulkan.ops.initPushconstTensorOffsets(ctx, &pc, x, residual, p_src, comb, dst);

    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ x_buf, r_buf, p_buf, c_buf, d_buf }, &pc, .{ n_embd, n_tokens, 1 });
}

/// Ports `ggml_vk_top_k_mask` (ggml-vulkan.cpp:8555 @1579b0254): a mask
/// keeping the positions `top_k` selects -- optionally ranked by `score`,
/// expanded over `blocks`, plus `extra` -- and -inf elsewhere. Absent
/// sources bind `top_k` in their slot.
pub fn topKMask(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const mask: *const ggml.impl.ggml_c.ggml_tensor = dst.src[0];
    const top_k: *const ggml.impl.ggml_c.ggml_tensor = dst.src[1];
    const score: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[2];
    const blocks: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[3];
    const extra: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[4];

    const pipeline = (if (dst.type == ggml.impl.ggml_c.GGML_TYPE_F16) ctx.device.pipeline_top_k_mask_f16 else ctx.device.pipeline_top_k_mask_f32) orelse ggml.impl.abort("GGML_ASSERT(pipeline != nullptr) failed");

    ggml.vulkan.context.requestDescriptorSets(ctx, pipeline, 1);

    const m_buf = ggml.vulkan.context.tensorSubbuffer(ctx, mask, true);
    const k_buf = ggml.vulkan.context.tensorSubbuffer(ctx, top_k, true);
    const s_buf = if (score) |t| ggml.vulkan.context.tensorSubbuffer(ctx, t, true) else k_buf;
    const b_buf = if (blocks) |t| ggml.vulkan.context.tensorSubbuffer(ctx, t, true) else k_buf;
    const e_buf = if (extra) |t| ggml.vulkan.context.tensorSubbuffer(ctx, t, true) else k_buf;
    const d_buf = ggml.vulkan.context.tensorSubbuffer(ctx, dst, true);

    var pc: ggml.vulkan.push.TopKMask = .{
        .n_kv = ggml.vulkan.ops.u32Of(mask.ne[0]),
        .n_top = ggml.vulkan.ops.u32Of(top_k.ne[0]),
        .n_pick = if (blocks) |b| ggml.vulkan.ops.u32Of(b.ne[1]) else if (score) |s| ggml.vulkan.ops.u32Of(s.ne[0]) else ggml.vulkan.ops.u32Of(mask.ne[0]),
        .n_blk = if (blocks) |b| ggml.vulkan.ops.u32Of(b.ne[0]) else 0,
        .n_extra = if (extra) |e| ggml.vulkan.ops.u32Of(e.ne[0]) else 0,
        .has_score = if (score != null) 1 else 0,
        .ninf = if (dst.type == ggml.impl.ggml_c.GGML_TYPE_F16) 0xFC00 else 0xFF800000,
        .ne1 = ggml.vulkan.ops.u32Of(dst.ne[1]),
        .ne2 = ggml.vulkan.ops.u32Of(dst.ne[2]),
        .m1 = ggml.vulkan.ops.u32Of(mask.ne[1]),
        .m2 = ggml.vulkan.ops.u32Of(mask.ne[2]),
        .m3 = ggml.vulkan.ops.u32Of(mask.ne[3]),
        .nbm1 = nbElem(mask, 1),
        .nbm2 = nbElem(mask, 2),
        .nbm3 = nbElem(mask, 3),
        .nbd1 = nbElem(dst, 1),
        .nbd2 = nbElem(dst, 2),
        .nbd3 = nbElem(dst, 3),
    };
    ggml.vulkan.ops.initPushconstTensorOffsets(ctx, &pc, mask, top_k, score, blocks, dst);

    ggml.vulkan.context.dispatch(ctx, subctx, pipeline, &.{ m_buf, k_buf, s_buf, b_buf, e_buf, d_buf }, &pc, .{ ggml.vulkan.ops.u32Of(dst.ne[1]), ggml.vulkan.ops.u32Of(dst.ne[2]), ggml.vulkan.ops.u32Of(dst.ne[3]) });
}

/// Ports `ggml_vk_mul_mat` (ggml-vulkan.cpp:8595 @1579b0254): chooses the
/// path -- M split for an A past the storage range, FWHT, the two
/// attention-shaped vector kernels, the vector kernel with the inputs
/// swapped for a one-row result, the general vector kernel, or the
/// matrix-matrix one.
pub fn mulMat(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, cgraph: *const ggml.impl.CGraph, node_idx: c_int) void {
    const dst = at(cgraph, node_idx);
    const src0: *ggml.impl.ggml_c.ggml_tensor = dst.src[0];
    const src1: *ggml.impl.ggml_c.ggml_tensor = dst.src[1];
    const limits = &ctx.device.properties.limits;

    var folded = false;

    // A huge A splits along M -- the convolution case. Split_k does not
    // work with M splitting, and only batch size 1 is supported.
    const nbytes = ggml.types.ggml_nbytes(src0);
    const needs_split = dst.ne[2] == 1 and dst.ne[3] == 1 and nbytes > limits.maxStorageBufferRange;
    if (needs_split) {
        // The rows that fit, halved to allow for any additional offsets
        const M_split: u32 = @truncate(limits.maxStorageBufferRange / (2 * src0.nb[1]));
        var m_offset: u32 = 0;
        while (m_offset < dst.ne[0]) {
            const cur_M_size = @min(M_split, @as(u32, @truncate(@as(u64, @bitCast(dst.ne[0] - m_offset)))));
            var dst2 = dst.*;
            var src02 = src0.*;
            dst2.view_src = dst.view_src orelse dst;
            src02.view_src = src0.view_src orelse src0;
            dst2.view_offs += m_offset * dst.nb[0];
            src02.view_offs += m_offset * src0.nb[1];
            dst2.ne[0] = cur_M_size;
            src02.ne[1] = cur_M_size;
            mulMatQF16(ctx, subctx, &src02, src1, &dst2, true);
            m_offset += cur_M_size;
        }
    } else if (canUseFwht(ctx, src1, dst)) {
        fwht(ctx, subctx, src1, dst);
    } else if (src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 and src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_permuted(src0) and ggml.types.ggml_is_permuted(src1) and dst.ne[1] == 1 and
        // detect 0213 permutation, and batch size of 1
        src0.nb[0] <= src0.nb[2] and
        src0.nb[2] <= src0.nb[1] and
        src0.nb[1] <= src0.nb[3] and
        src1.nb[0] <= src1.nb[2] and
        src1.nb[2] <= src1.nb[1] and
        src1.nb[1] <= src1.nb[3] and
        src0.ne[3] == 1 and
        src1.ne[3] == 1 and
        src0.ne[1] <= limits.maxComputeWorkGroupCount[1] and
        src1.ne[2] <= limits.maxComputeWorkGroupCount[2])
    {
        mulMatVecP021F16F32(ctx, subctx, cgraph, node_idx);
    } else if (src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 and src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 and !ggml.types.ggml_is_contiguous(src0) and !ggml.types.ggml_is_transposed(src1) and dst.ne[1] == 1 and
        !ggml.types.ggml_is_permuted(src0) and !ggml.types.ggml_is_permuted(src1) and src0.ne[3] == src1.ne[3] and
        src0.ne[3] <= limits.maxComputeWorkGroupCount[0] and
        src0.ne[1] <= limits.maxComputeWorkGroupCount[1] and
        src1.ne[2] <= limits.maxComputeWorkGroupCount[2])
    {
        mulMatVecNcF16F32(ctx, subctx, cgraph, node_idx);
        // With one output row, B^T*A has the same flat output as A^T*B.
    } else if (ctx.num_additional_fused_ops == 0 and
        (src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F16) and
        (src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16 or ggml.types.ggml_is_quantized(src1.type)) and
        dst.ne[0] == 1 and dst.ne[1] > ggml.vulkan.device.mul_mat_vec_max_cols and
        src0.ne[2] == 1 and src0.ne[3] == 1 and
        src1.ne[2] == 1 and src1.ne[3] == 1 and
        ggml.types.ggml_is_contiguous(src0) and ggml.types.ggml_is_contiguous(src1) and ggml.types.ggml_is_contiguous(dst) and
        ggml.vulkan.context.getMisalignBytes(ctx, src0) == 0 and ggml.vulkan.context.getMisalignBytes(ctx, src1) == 0 and ggml.vulkan.context.getMisalignBytes(ctx, dst) == 0)
    {
        mulMatVecQF16(ctx, subctx, cgraph, node_idx, true);
        // mul_mat_vec batches ne12*ne13 when ne11 == 1, or takes ne11 as the
        // batch (up to ggml_vk_mul_mat_vec_max_cols) when ne12 and ne13 are one.
    } else if ((dst.ne[1] == 1 or (dst.ne[1] <= ggml.vulkan.shaders.mulMatVecMaxCols(ctx.device) and src1.ne[2] * src1.ne[3] == 1)) and
        (src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F8_E4M3 or ggml.types.ggml_is_quantized(src0.type)))
    {
        mulMatVecQF16(ctx, subctx, cgraph, node_idx, false);
        folded = matVecFoldsWeightScale(dst.src[2], false);
    } else {
        mulMatQF16(ctx, subctx, src0, src1, dst, false);
    }

    if (dst.src[2] != null and !folded) mulMatScale(ctx, subctx, dst);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "precAllowsF16acc refuses F32 and BF16 alone" {
    try std.testing.expect(precAllowsF16acc(ggml.impl.ggml_c.GGML_PREC_UNDEFINED));
    try std.testing.expect(precAllowsF16acc(ggml.impl.ggml_c.GGML_PREC_F16));
    try std.testing.expect(precAllowsF16acc(ggml.impl.ggml_c.GGML_PREC_Q8));
    try std.testing.expect(precAllowsF16acc(ggml.impl.ggml_c.GGML_PREC_Q4));
    try std.testing.expect(!precAllowsF16acc(ggml.impl.ggml_c.GGML_PREC_F32));
    try std.testing.expect(!precAllowsF16acc(ggml.impl.ggml_c.GGML_PREC_BF16));
}

test "src1PrecAllowsQ8 reads src1's precision, not the accumulator's" {
    var t = std.mem.zeroes(ggml.impl.ggml_c.ggml_tensor);
    t.op = ggml.impl.ggml_c.GGML_OP_MUL_MAT;
    try std.testing.expect(src1PrecAllowsQ8(&t));
    t.op_params[3] = ggml.impl.ggml_c.GGML_PREC_Q8;
    try std.testing.expect(src1PrecAllowsQ8(&t));
    t.op_params[3] = ggml.impl.ggml_c.GGML_PREC_Q4;
    try std.testing.expect(src1PrecAllowsQ8(&t));
    t.op_params[3] = ggml.impl.ggml_c.GGML_PREC_F32;
    try std.testing.expect(!src1PrecAllowsQ8(&t));
    t.op_params[3] = ggml.impl.ggml_c.GGML_PREC_BF16;
    try std.testing.expect(!src1PrecAllowsQ8(&t));
    t.op_params[3] = ggml.impl.ggml_c.GGML_PREC_F16;
    try std.testing.expect(!src1PrecAllowsQ8(&t));
    t.op_params[3] = ggml.impl.ggml_c.GGML_PREC_UNDEFINED;
    t.op_params[0] = ggml.impl.ggml_c.GGML_PREC_F32;
    try std.testing.expect(src1PrecAllowsQ8(&t));
}

test "batchStride counts elements, not blocks" {
    var t = std.mem.zeroes(ggml.impl.ggml_c.ggml_tensor);
    t.type = ggml.impl.ggml_c.GGML_TYPE_Q4_0;
    t.nb[2] = 18 * 10; // ten 32-element blocks of 18 bytes
    try std.testing.expectEqual(@as(u32, 320), batchStride(&t));
    t.type = ggml.impl.ggml_c.GGML_TYPE_F32;
    t.nb[2] = 4 * 7;
    try std.testing.expectEqual(@as(u32, 7), batchStride(&t));
}
