//! `GGML_OP_POOL_1D`: 1-D max or average pooling.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/pool1d.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/pool1d.cuh` at v1.1.1 (`1579b0254`). The
//! kernel, `pool1d_nchw_kernel`, stays CUDA.

const std = @import("std");
const ggml = @import("../module.zig");
/// Ports `CUDA_POOL1D_BLOCK_SIZE` (pool1d.cuh:3 @1579b0254).
const block_size = 256;
/// Ports `CUDA_POOL1D_ROW_MIN_IW` (pool1d.cuh:4 @1579b0254).
const row_min_iw = 256;

/// An `int64_t` into an `int` parameter.
fn int(x: i64) c_int {
    return @truncate(x);
}

/// Ports `pool1d_row_f32_cuda` (pool1d.cu:72 @1579b0254): a window covering
/// the whole row gives one output per row, reduced by a block instead of
/// one thread.
fn pool1dRowF32Cuda(iw: c_int, nr: i64, src: ?*const anyopaque, dst: ?*anyopaque, op: ggml.impl.ggml_c.enum_ggml_op_pool, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const nsm = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].nsm;
    const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = if (@divTrunc(nr, nsm) < 2) 512 else (if (iw < 1024) 32 else 128) };
    const grid: ggml.cuda.kernels.Dim3 = .{ .x = @truncate(@as(u64, @bitCast(nr))) };
    if (op == ggml.impl.ggml_c.GGML_OP_POOL_MAX) {
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("pool1d", std.fmt.comptimePrint("pool1d_row_kernel<(ggml_op_pool){d}>", .{ggml.impl.ggml_c.GGML_OP_POOL_MAX})), .{ .grid = grid, .block = block_dims, .shmem = 0, .stream = stream }, .{ iw, src, dst });
    } else {
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("pool1d", std.fmt.comptimePrint("pool1d_row_kernel<(ggml_op_pool){d}>", .{ggml.impl.ggml_c.GGML_OP_POOL_AVG})), .{ .grid = grid, .block = block_dims, .shmem = 0, .stream = stream }, .{ iw, src, dst });
    }
}

/// Ports `pool1d_nchw_kernel_f32_f32_cuda` (pool1d.cu:82 @1579b0254).
fn pool1dNchwKernelF32F32Cuda(iw: c_int, ow: c_int, kw: c_int, sw: c_int, pw: c_int, parallel_elements: c_int, src: ?*const anyopaque, dst: ?*anyopaque, op: ggml.impl.ggml_c.enum_ggml_op_pool, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const num_blocks: c_int = @divTrunc(parallel_elements +% (block_size - 1), block_size);
    ggml.cuda.kernels.launch(ggml.cuda.kernels.get("pool1d", "pool1d_nchw_kernel"), .{
        .grid = .{ .x = @bitCast(num_blocks) },
        .block = .{ .x = block_size },
        .shmem = 0,
        .stream = stream,
    }, .{ iw, ow, kw, sw, pw, parallel_elements, src, dst, op });
}

/// Ports `ggml_cuda_op_pool1d` (pool1d.cu:93 @1579b0254).
pub fn opPool1d(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const src0_d: ?*const anyopaque = src0.data;
    const dst_d: ?*anyopaque = dst.data;
    const stream = ctx.stream();

    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src0->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, " dst->type == GGML_TYPE_F32");

    const op: ggml.impl.ggml_c.enum_ggml_op_pool = @bitCast(ggml.impl.getOpParamsI32(dst, 0));
    const k0 = ggml.impl.getOpParamsI32(dst, 1);
    const s0 = ggml.impl.getOpParamsI32(dst, 2);
    const p0 = ggml.impl.getOpParamsI32(dst, 3);

    const IW = src0.ne[0];
    const OW = dst.ne[0];
    const nr = ggml.types.ggml_nrows(src0);

    // short rows: one thread per row is faster
    if (OW == 1 and p0 == 0 and k0 == IW and IW >= row_min_iw and (op == ggml.impl.ggml_c.GGML_OP_POOL_MAX or op == ggml.impl.ggml_c.GGML_OP_POOL_AVG)) {
        pool1dRowF32Cuda(int(IW), nr, src0_d, dst_d, op, stream);
        return;
    }

    const parallel_elements = int(nr * OW);

    pool1dNchwKernelF32F32Cuda(int(IW), int(OW), k0, s0, p0, parallel_elements, src0_d, dst_d, op, stream);
}
