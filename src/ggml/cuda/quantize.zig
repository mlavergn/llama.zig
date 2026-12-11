//! Quantizing `src1` for the integer matrix kernels: `q8_1` rows for MMVQ,
//! the `block_q8_1_mmq` and FP4 layouts for MMQ.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/quantize.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/quantize.cuh` at v1.1.1 (`1579b0254`). The
//! `quantize_*` kernels stay CUDA. There is no `quantize_cuda_t` typedef, and
//! `quantize_row_q8_1_cuda` takes no `ids` or `type_src0`; few-row MMQ has
//! its own `src1` layout. Each kernel is instantiated for the two `src1`
//! types it reads, `float` and `nv_bfloat16`; each launcher here is the C's
//! public `const void *` entry point with its `src_t` template folded in.
//! The RDNA3 WMMA layout (`quantize_mmq_few_wmma_q8_1_cuda`,
//! `MMQ_FEW_WMMA_*`) is HIP's and not ported.

const std = @import("std");
const ggml = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `CUDA_QUANTIZE_BLOCK_SIZE` (quantize.cuh:8 @1579b0254).
pub const block_size = 256;

/// Ports `CUDA_QUANTIZE_BLOCK_SIZE_MMQ` (quantize.cuh:9 @1579b0254).
pub const block_size_mmq = 128;

/// Ports `MMQ_FEW_NCOLS` (quantize.cuh:30 @1579b0254): `src1` columns per
/// column group of few-row MMQ.
pub const mmq_few_ncols = 8;

/// Ports `MMQ_FEW_Q8_1_INT4` (quantize.cuh:31 @1579b0254): `int4`s per 256
/// values and column group.
pub const mmq_few_q8_1_int4 = 4 * ggml.cuda.common.warp_size + 4 * 4;

/// Ports `MMQ_FEW_FP4_INT4` (quantize.cuh:44 @1579b0254): `int4`s per 256
/// values and column group of few-row MMQ's 4-bit `src1` for NVFP4 on
/// Blackwell -- the B fragments of the four blocks of 64 values, then the
/// scales of each column.
pub const mmq_few_fp4_int4 = 2 * ggml.cuda.common.warp_size + mmq_few_ncols;

/// Ports `MMQ_FEW_PAIR_INTS` (quantize.cuh:52 @1579b0254). For
/// `MUL_MAT_ID` a pair is an expert and one column group of up to
/// `MMQ_FEW_NCOLS` of its (token, slot) entries: the expert, the number of
/// entries (0 for an unused pair), then the entries `token*n_expert_used + slot`.
pub const mmq_few_pair_ints = 2 + mmq_few_ncols;

/// CUDA's `int4`, for sizing allocations.
pub const Int4 = extern struct { x: c_int, y: c_int, z: c_int, w: c_int };

fn u32Of(x: i64) u32 {
    return @truncate(@as(u64, @bitCast(x)));
}

/// The `src_t` the quantize kernels are instantiated for: the two `src1`
/// types they read.
const Src = enum { f32, bf16 };

/// Ports `quantize_launch_typed` (quantize.cu:642 @1579b0254): which
/// instantiation takes `x`. The C's lambda is the caller's
/// `inline else` over the result.
fn srcOf(type_src1: ggml.impl.ggml_c.enum_ggml_type) Src {
    if (type_src1 == ggml.impl.ggml_c.GGML_TYPE_BF16) return .bf16;
    ggml.impl.assert(type_src1 == ggml.impl.ggml_c.GGML_TYPE_F32, "type_src1 == GGML_TYPE_F32");
    return .f32;
}

/// `src_t`'s spelling in a kernel key.
fn srcName(comptime s: Src) []const u8 {
    return ggml.cuda.kernels.typeName(switch (s) {
        .f32 => f32,
        .bf16 => ggml.cuda.kernels.bf16,
    });
}

fn layoutArg(comptime layout: ggml.cuda.mmq.Q8_1DsLayout) []const u8 {
    return std.fmt.comptimePrint("(mmq_q8_1_ds_layout){d}", .{@backingInt(layout)});
}

/// Ports `quantize_row_q8_1_cuda`, inlining its template `quantize_row_q8_1_cuda` (quantize.cu:667, 652 @1579b0254).
/// `x` holds `src1`'s values, of `type_src1` (F32 or BF16).
pub fn quantizeRowQ8_1(x: ?*const anyopaque, type_src1: ggml.impl.ggml_c.enum_ggml_type, vy: ?*anyopaque, ne00: i64, s01: i64, s02: i64, s03: i64, ne0: i64, ne1: i64, ne2: i64, ne3: i64, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    switch (srcOf(type_src1)) {
        inline else => |s| {
            ggml.impl.assert(@rem(ne0, ggml.impl.ggml_c.QK8_1) == 0, "ne0 % QK8_1 == 0");

            const ne2_fastdiv = ggml.cuda.common.initFastdivValues(@bitCast(ne2));

            const block_num_x = @divTrunc(ne0 + block_size - 1, block_size);
            ggml.cuda.kernels.launchPdl(comptime ggml.cuda.kernels.get("quantize", ggml.cuda.kernels.tmpl("quantize_q8_1", &.{srcName(s)})), .{
                .grid = .{ .x = u32Of(block_num_x), .y = u32Of(ne1), .z = u32Of(ne2 * ne3) },
                .block = .{ .x = block_size },
                .stream = stream,
            }, .{ x, vy, ne00, s01, s02, s03, ne0, u32Of(ne1), ne2_fastdiv });
        },
    }
}

fn q8_1MmqKernel(comptime s: Src, comptime layout: ggml.cuda.mmq.Q8_1DsLayout, comptime scatter: bool) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("quantize", ggml.cuda.kernels.tmpl("quantize_mmq_q8_1", &.{ srcName(s), layoutArg(layout), ggml.cuda.kernels.boolean(scatter) }));
}

/// Ports `quantize_mmq_q8_1_cuda`, inlining its template `quantize_mmq_q8_1_cuda` (quantize.cu:706, 677 @1579b0254).
pub fn quantizeMmqQ8_1(x: ?*const anyopaque, type_src1: ggml.impl.ggml_c.enum_ggml_type, ids: ?*const i32, vy: ?*anyopaque, type_src0: ggml.impl.ggml_c.enum_ggml_type, ne00: i64, s01: i64, s02: i64, s03: i64, ne0: i64, ne1: i64, ne2: i64, ne3: i64, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    switch (srcOf(type_src1)) {
        inline else => |s| {
            ggml.impl.assert(@rem(ne00, 4) == 0, "ne00 % 4 == 0");
            ggml.impl.assert(@rem(ne0, ggml.cuda.mmq.qk8_1_mmq) == 0, "ne0 % QK8_1_MMQ == 0");

            // ne1 tends to assume the highest values, therefore use it as the "x"
            // dimension of the CUDA grid:
            const block_num_y = @divTrunc(ne0 + 4 * block_size_mmq - 1, 4 * block_size_mmq);
            const p: ggml.cuda.kernels.LaunchParams = .{
                .grid = .{ .x = u32Of(ne1), .y = u32Of(block_num_y), .z = u32Of(ne2 * ne3) },
                .block = .{ .x = block_size_mmq },
                .stream = stream,
            };
            const args = .{ x, ids, vy, ne00, s01, s02, s03, ne0, @as(c_int, @truncate(ne1)), @as(c_int, @truncate(ne2)), @as(c_int, 0) };
            switch (ggml.cuda.mmq.getQ8_1DsLayout(type_src0)) {
                inline else => |layout| ggml.cuda.kernels.launch(comptime q8_1MmqKernel(s, layout, false), p, args),
            }
        },
    }
}

fn mmqFewQ8_1Kernel(comptime s: Src, comptime layout: ggml.cuda.mmq.Q8_1DsLayout, comptime nvfp4_order: bool) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("quantize", ggml.cuda.kernels.tmpl("quantize_mmq_few_q8_1", &.{ srcName(s), layoutArg(layout), ggml.cuda.kernels.boolean(false), ggml.cuda.kernels.boolean(nvfp4_order) }));
}

/// Ports `quantize_mmq_few_q8_1_cuda`, inlining `quantize_mmq_few_q8_1_launch` (quantize.cu:1015, 898 @1579b0254)
/// at `wmma = false`: `src1` of few-row MMQ in the layout of the MMA
/// fragments, one thread per 4 values of a column, the columns padded to
/// whole groups. `nvfp4_order` takes the 4 values of a thread in
/// `block_nvfp4`'s order (2m, 2m + 8, 2m + 1, 2m + 9 of 16 values).
pub fn quantizeMmqFewQ8_1(x: ?*const anyopaque, type_src1: ggml.impl.ggml_c.enum_ggml_type, vy: ?*anyopaque, ds_layout: ggml.cuda.mmq.Q8_1DsLayout, nvfp4_order: bool, ne00: i64, s01: i64, s02: i64, s03: i64, ne1: i64, ne2: i64, ne3: i64, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    switch (srcOf(type_src1)) {
        inline else => |s| {
            ggml.impl.assert(@rem(ne00, ggml.impl.ggml_c.QK_K) == 0, "ne00 % QK_K == 0");
            ggml.impl.assert(!nvfp4_order or ds_layout == .d4, "!nvfp4_order || (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4 && !wmma)");

            const block_num_y = @divTrunc(ne00 + 4 * block_size_mmq - 1, 4 * block_size_mmq);
            const p: ggml.cuda.kernels.LaunchParams = .{
                .grid = .{ .x = u32Of(@as(i64, @intCast(stdlib.num.pad(usize, @intCast(ne1), mmq_few_ncols)))), .y = u32Of(block_num_y), .z = u32Of(ne2 * ne3) },
                .block = .{ .x = block_size_mmq },
                .stream = stream,
            };
            const args = .{ x, vy, ne00, s01, s02, s03, @as(c_int, @truncate(ne1)), @as(c_int, @truncate(ne2)) };
            if (nvfp4_order) {
                ggml.cuda.kernels.launchPdl(comptime mmqFewQ8_1Kernel(s, .d4, true), p, args);
                return;
            }
            switch (ds_layout) {
                .d4 => ggml.cuda.kernels.launchPdl(comptime mmqFewQ8_1Kernel(s, .d4, false), p, args),
                .ds4 => ggml.cuda.kernels.launchPdl(comptime mmqFewQ8_1Kernel(s, .ds4, false), p, args),
                else => ggml.impl.abort("fatal error"),
            }
        },
    }
}

/// Ports `quantize_mmq_few_nvfp4_cuda` (quantize.cu:1000 @1579b0254):
/// `src1` of few-row MMQ for NVFP4 with 4-bit `src1` (Blackwell), quantized
/// like `quantize_mmq_nvfp4` -- a float scale per column into `y_scale`,
/// E2M1 values with a UE4M3 scale per 16 values -- in the
/// `MMQ_FEW_FP4_INT4` layout. One thread per sub-block of 16 values.
pub fn quantizeMmqFewNvfp4(x: ?*const anyopaque, type_src1: ggml.impl.ggml_c.enum_ggml_type, vy: ?*anyopaque, y_scale: ?*f32, ne00: i64, s01: i64, s02: i64, s03: i64, ne1: i64, ne2: i64, ne3: i64, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    ggml.impl.assert(@rem(ne00, ggml.impl.ggml_c.QK_K) == 0, "ne00 % QK_K == 0");

    const nsub = @divTrunc(ne00, ggml.impl.ggml_c.QK_NVFP4_SUB);
    const p: ggml.cuda.kernels.LaunchParams = .{
        .grid = .{ .x = u32Of(@as(i64, @intCast(stdlib.num.pad(usize, @intCast(ne1), mmq_few_ncols)))), .y = u32Of(@divTrunc(nsub + block_size_mmq - 1, block_size_mmq)), .z = u32Of(ne2 * ne3) },
        .block = .{ .x = block_size_mmq },
        .stream = stream,
    };
    switch (srcOf(type_src1)) {
        inline else => |s| ggml.cuda.kernels.launchPdl(comptime ggml.cuda.kernels.get("quantize", ggml.cuda.kernels.tmpl("quantize_mmq_few_nvfp4", &.{srcName(s)})), p, .{
            x, vy, y_scale, ne00, s01, s02, s03, @as(c_int, @truncate(ne1)), @as(c_int, @truncate(ne2)),
        }),
    }
}

fn mmqFewIdQ8_1Kernel(comptime s: Src, comptime layout: ggml.cuda.mmq.Q8_1DsLayout) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("quantize", ggml.cuda.kernels.tmpl("quantize_mmq_few_id_q8_1", &.{ srcName(s), layoutArg(layout) }));
}

/// Ports `quantize_mmq_few_id_q8_1_cuda`, inlining its template `quantize_mmq_few_id_q8_1_cuda` (quantize.cu:1058, 1032 @1579b0254):
/// `src1` of few-row MMQ for `MUL_MAT_ID`, one CUDA block per (token, slot)
/// entry, grouped into the pairs it also writes to `pairs`.
///
/// Parameters:
///   x, ids: borrowed device data of `src1` (of `type_src1`) and the expert ids.
///   vy, pairs: device buffers the kernel writes, `npairs_max` pairs each.
///
/// Return: nothing; the kernel is queued on `stream`.
pub fn quantizeMmqFewIdQ8_1(x: ?*const anyopaque, type_src1: ggml.impl.ggml_c.enum_ggml_type, ids: ?*const i32, vy: ?*anyopaque, pairs: ?*c_int, ds_layout: ggml.cuda.mmq.Q8_1DsLayout, ne00: i64, s11: i64, s12: i64, ne11: i64, n_experts: i64, n_expert_used: i64, n_tokens: i64, si1: i64, npairs_max: i64, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    switch (srcOf(type_src1)) {
        inline else => |s| {
            ggml.impl.assert(@rem(ne00, ggml.impl.ggml_c.QK_K) == 0, "ne00 % QK_K == 0");
            ggml.impl.assert(n_tokens <= 32, "n_tokens <= 32"); // one bit per token

            const block_num_y = @divTrunc(ne00 + 4 * block_size_mmq - 1, 4 * block_size_mmq);
            const nbytes_shared: usize = @as(usize, @intCast(2 * n_experts + 1)) * @sizeOf(c_int);
            ggml.impl.assert(nbytes_shared <= ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].smpb, "nbytes_shared <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb");
            const p: ggml.cuda.kernels.LaunchParams = .{
                .grid = .{ .x = u32Of(n_tokens * n_expert_used), .y = u32Of(block_num_y), .z = 1 },
                .block = .{ .x = block_size_mmq },
                .shmem = nbytes_shared,
                .stream = stream,
            };
            const args = .{ x, ids, vy, pairs, ne00, s11, s12, @as(c_int, @truncate(ne11)), @as(c_int, @truncate(n_experts)), @as(c_int, @truncate(n_expert_used)), si1, @as(c_int, @truncate(npairs_max)) };
            switch (ds_layout) {
                .d4 => ggml.cuda.kernels.launchPdl(comptime mmqFewIdQ8_1Kernel(s, .d4), p, args),
                .ds4 => ggml.cuda.kernels.launchPdl(comptime mmqFewIdQ8_1Kernel(s, .ds4), p, args),
                else => ggml.impl.abort("fatal error"),
            }
        },
    }
}

/// Ports `quantize_scatter_mmq_q8_1_cuda`, inlining its template `quantize_scatter_mmq_q8_1_cuda` (quantize.cu:1096, 1068 @1579b0254).
pub fn quantizeScatterMmqQ8_1(x: ?*const anyopaque, type_src1: ggml.impl.ggml_c.enum_ggml_type, ids_src1_inv: ?*const i32, vy: ?*anyopaque, type_src0: ggml.impl.ggml_c.enum_ggml_type, ne00: i64, stride_token: i64, ne0: i64, n_tokens: i64, nrows_dst: i64, n_expert_used: c_int, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    switch (srcOf(type_src1)) {
        inline else => |s| {
            ggml.impl.assert(@rem(ne00, 4) == 0, "ne00 % 4 == 0");
            ggml.impl.assert(@rem(ne0, ggml.cuda.mmq.qk8_1_mmq) == 0, "ne0 % QK8_1_MMQ == 0");

            const block_num_y = @divTrunc(ne0 + 4 * block_size_mmq - 1, 4 * block_size_mmq);
            const p: ggml.cuda.kernels.LaunchParams = .{
                .grid = .{ .x = u32Of(n_tokens), .y = u32Of(block_num_y), .z = 1 },
                .block = .{ .x = block_size_mmq },
                .stream = stream,
            };
            const args = .{ x, ids_src1_inv, vy, ne00, @as(i64, 0), stride_token, @as(i64, 0), ne0, @as(c_int, @truncate(nrows_dst)), @as(c_int, 1), n_expert_used };
            switch (ggml.cuda.mmq.getQ8_1DsLayout(type_src0)) {
                inline else => |layout| ggml.cuda.kernels.launch(comptime q8_1MmqKernel(s, layout, true), p, args),
            }
        },
    }
}

fn nvfp4Kernel(comptime s: Src, comptime scatter: bool, comptime use_aligned_float8: bool) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("quantize", ggml.cuda.kernels.tmpl("quantize_mmq_nvfp4", &.{ srcName(s), ggml.cuda.kernels.boolean(scatter), ggml.cuda.kernels.boolean(use_aligned_float8) }));
}

fn mxfp4Kernel(comptime s: Src, comptime scatter: bool) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("quantize", ggml.cuda.kernels.tmpl("quantize_mmq_mxfp4", &.{ srcName(s), ggml.cuda.kernels.boolean(scatter) }));
}

/// Ports `quantize_scatter_mmq_fp4_cuda`, inlining its template `quantize_scatter_mmq_fp4_cuda` (quantize.cu:1136, 1107 @1579b0254).
pub fn quantizeScatterMmqFp4(x: ?*const anyopaque, type_src1: ggml.impl.ggml_c.enum_ggml_type, ids_src1_inv: ?*const i32, vy: ?*anyopaque, scale: ?*f32, type_src0: ggml.impl.ggml_c.enum_ggml_type, use_aligned_float8: bool, ne00: i64, stride_token: i64, ne0: i64, n_tokens: i64, nrows_dst: i64, n_expert_used: c_int, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    switch (srcOf(type_src1)) {
        inline else => |s| {
            ggml.impl.assert(ne0 > 0, "ne0 > 0");
            if (type_src0 == ggml.impl.ggml_c.GGML_TYPE_NVFP4) {
                ggml.impl.assert(scale != null, "scale");
                ggml.impl.assert(@rem(ne00, ggml.impl.ggml_c.QK_NVFP4) == 0, "ne00 % QK_NVFP4 == 0");
                const p: ggml.cuda.kernels.LaunchParams = .{ .grid = .{ .x = u32Of(n_tokens) }, .block = .{ .x = block_size_mmq }, .stream = stream };
                const args = .{ x, ids_src1_inv, vy, scale, ne00, @as(i64, 0), stride_token, @as(i64, 0), ne0, nrows_dst, @as(i64, 1), n_expert_used };
                if (use_aligned_float8) {
                    ggml.cuda.kernels.launch(comptime nvfp4Kernel(s, true, true), p, args);
                } else {
                    ggml.cuda.kernels.launch(comptime nvfp4Kernel(s, true, false), p, args);
                }
            } else {
                ggml.impl.assert(type_src0 == ggml.impl.ggml_c.GGML_TYPE_MXFP4, "type_src0 == GGML_TYPE_MXFP4");
                const nwarps = 8;
                const vals_per_block = nwarps * 2 * ggml.impl.ggml_c.QK_MXFP4;
                const block_num_y = @divTrunc(ne0 + vals_per_block - 1, vals_per_block);
                ggml.cuda.kernels.launch(comptime mxfp4Kernel(s, true), .{
                    .grid = .{ .x = u32Of(n_tokens), .y = u32Of(block_num_y), .z = 1 },
                    .block = .{ .x = ggml.cuda.common.warp_size, .y = nwarps },
                    .stream = stream,
                }, .{ x, ids_src1_inv, vy, ne00, @as(i64, 0), stride_token, @as(i64, 0), ne0, @as(c_int, @truncate(nrows_dst)), @as(c_int, 1), n_expert_used });
            }
        },
    }
}

/// Ports `quantize_mmq_fp4_cuda`, inlining its template `quantize_mmq_fp4_cuda` (quantize.cu:1181, 1147 @1579b0254).
pub fn quantizeMmqFp4(x: ?*const anyopaque, type_src1: ggml.impl.ggml_c.enum_ggml_type, ids: ?*const i32, vy: ?*anyopaque, scale: ?*f32, type_src0: ggml.impl.ggml_c.enum_ggml_type, use_aligned_float8: bool, ne00: i64, s01: i64, s02: i64, s03: i64, ne0: i64, ne1: i64, ne2: i64, ne3: i64, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    switch (srcOf(type_src1)) {
        inline else => |s| {
            ggml.impl.assert(type_src0 == ggml.impl.ggml_c.GGML_TYPE_MXFP4 or type_src0 == ggml.impl.ggml_c.GGML_TYPE_NVFP4, "type_src0 == GGML_TYPE_MXFP4 || type_src0 == GGML_TYPE_NVFP4");
            ggml.impl.assert(ne0 > 0, "ne0 > 0");

            if (type_src0 == ggml.impl.ggml_c.GGML_TYPE_NVFP4) {
                ggml.impl.assert(scale != null, "scale");
                ggml.impl.assert(@rem(ne00, ggml.impl.ggml_c.QK_NVFP4) == 0, "ne00 % QK_NVFP4 == 0");
                const p: ggml.cuda.kernels.LaunchParams = .{ .grid = .{ .x = u32Of(ne1), .y = u32Of(ne2 * ne3) }, .block = .{ .x = block_size_mmq }, .stream = stream };
                const args = .{ x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, @as(c_int, 0) };
                if (use_aligned_float8) {
                    ggml.cuda.kernels.launch(comptime nvfp4Kernel(s, false, true), p, args);
                } else {
                    ggml.cuda.kernels.launch(comptime nvfp4Kernel(s, false, false), p, args);
                }
            } else {
                ggml.impl.assert(@rem(ne0, 2 * ggml.impl.ggml_c.QK_MXFP4) == 0, "ne0 % (2 * QK_MXFP4) == 0");

                const nwarps = 8;
                const vals_per_warp = 2 * ggml.impl.ggml_c.QK_MXFP4;
                const vals_per_block = nwarps * vals_per_warp;

                const block_num_y = @divTrunc(ne0 + vals_per_block - 1, vals_per_block);
                ggml.cuda.kernels.launch(comptime mxfp4Kernel(s, false), .{
                    .grid = .{ .x = u32Of(ne1), .y = u32Of(block_num_y), .z = u32Of(ne2 * ne3) },
                    .block = .{ .x = ggml.cuda.common.warp_size, .y = nwarps },
                    .stream = stream,
                }, .{ x, ids, vy, ne00, s01, s02, s03, ne0, @as(c_int, @truncate(ne1)), @as(c_int, @truncate(ne2)), @as(c_int, 0) });
            }
        },
    }
}
