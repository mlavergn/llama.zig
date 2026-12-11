//! `GGML_OP_CONV_2D`: 2-D convolution, WHCN layout only.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/conv2d.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/conv2d.cuh` at v1.1.1 (`1579b0254`). The
//! kernels -- `conv2d_kernel`, `conv2d_pad_f16`, `conv2d_implicit_gemm_f16`
//! and `conv2d_reduce_split_k` -- stay CUDA.
//!
//! # Paths
//!
//! An F16 kernel that fits in `int` takes the implicit GEMM: the
//! input is converted to F16 (padded first if the convolution pads), then a
//! pointwise convolution is one cuBLAS GEMM per batch on hardware with fast
//! F16, and anything else a tiled kernel -- tensor-core MMA from Turing on,
//! SIMT on Moore Threads -- whose long reductions are split `split_k` ways
//! and summed by `conv2d_reduce_split_k`. Everything else is the direct
//! kernel.

const std = @import("std");
const ggml = @import("../module.zig");

/// Ports `CUDA_CONV2D_BLOCK_SIZE` (conv2d.cuh:4 @1579b0254).
const block_size = 256;

/// Ports `conv_params` (conv2d.cu:5 @1579b0254), passed to the kernel by
/// value.
const ConvParams = extern struct {
    IW: i64,
    IH: i64,
    OW: i64,
    OH: i64,
    KW: i64,
    KH: i64,
    ST_X: i64,
    ST_Y: i64,
    PD_X: i64,
    PD_Y: i64,
    DL_X: i64,
    DL_Y: i64,
    IC: i64,
    OC: i64,
    B: i64,
    TOTAL: i64,
};

/// Ports `conv2d_cuda` (conv2d.cu:110 @1579b0254), reached through
/// `conv2d_cuda_f16` and `conv2d_cuda_f32` (conv2d.cu:336, 340 @1579b0254).
fn conv2dCuda(comptime T: type, X_D: ?*const anyopaque, K_D: ?*const anyopaque, Y_D: ?*anyopaque, P: ConvParams, st: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const blocks: c_int = @truncate(@divTrunc(P.TOTAL + block_size - 1, block_size));
    ggml.cuda.kernels.launch(ggml.cuda.kernels.get("conv2d", ggml.cuda.kernels.tmpl("conv2d_kernel", &.{ ggml.cuda.kernels.typeName(T), "whcn_layout" })), .{
        .grid = .{ .x = @bitCast(blocks) },
        .block = .{ .x = block_size },
        .shmem = 0,
        .stream = st,
    }, .{ X_D, K_D, Y_D, P });
}

/// Ports `conv2d_launch_implicit_gemm` (conv2d.cu:314 @1579b0254): the 3x3
/// and 1x1 kernels have their sizes as template arguments, the rest read
/// them from `params` and divide by them through fastdiv values.
fn conv2dLaunchImplicitGemm(
    comptime use_mma: bool,
    input: ?*const anyopaque,
    weight: ?*const anyopaque,
    output: ?*anyopaque,
    params: ConvParams,
    split_k: c_int,
    grid: ggml.cuda.kernels.Dim3,
    block: ggml.cuda.kernels.Dim3,
    stream: ggml.cuda.common.cuda_c.cudaStream_t,
) void {
    const lp: ggml.cuda.kernels.LaunchParams = .{ .grid = grid, .block = block, .shmem = 0, .stream = stream };
    const kw_fd = ggml.cuda.common.initFastdivValues(@bitCast(params.KW));
    const kwkh_fd = ggml.cuda.common.initFastdivValues(@bitCast(params.KW * params.KH));
    const args = .{ input, weight, output, params, split_k, kw_fd, kwkh_fd };
    const mma = comptime ggml.cuda.kernels.boolean(use_mma);
    if (params.KW == 3 and params.KH == 3) {
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("conv2d", ggml.cuda.kernels.tmpl("conv2d_implicit_gemm_f16", &.{ ggml.cuda.kernels.int(3), ggml.cuda.kernels.int(3), mma })), lp, args);
    } else if (params.KW == 1 and params.KH == 1) {
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("conv2d", ggml.cuda.kernels.tmpl("conv2d_implicit_gemm_f16", &.{ ggml.cuda.kernels.int(1), ggml.cuda.kernels.int(1), mma })), lp, args);
    } else {
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("conv2d", ggml.cuda.kernels.tmpl("conv2d_implicit_gemm_f16", &.{ ggml.cuda.kernels.int(0), ggml.cuda.kernels.int(0), mma })), lp, args);
    }
}

/// Ports `ggml_cuda_op_conv2d` (conv2d.cu:344 @1579b0254).
pub fn opConv2d(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const kernel = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const input = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const K_D: ?*const anyopaque = kernel.data;
    const X_D: ?*const anyopaque = input.data;
    const Y_D: ?*anyopaque = dst.data;

    ggml.impl.assert(input.type == ggml.impl.ggml_c.GGML_TYPE_F32 and dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, "input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(input), "ggml_is_contiguous(input)");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(kernel), "ggml_is_contiguous(kernel)");
    ggml.impl.assert(kernel.type == ggml.impl.ggml_c.GGML_TYPE_F16 or kernel.type == ggml.impl.ggml_c.GGML_TYPE_F32, "kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_F32");

    // same number of input channels
    ggml.impl.assert(input.ne[2] == kernel.ne[2], "input->ne[2] == kernel->ne[2]");

    const st = ctx.stream();

    const ST_X = ggml.impl.getOpParamsI32(dst, 0); // stride_x
    const ST_Y = ggml.impl.getOpParamsI32(dst, 1); // stride_y
    const PD_X = ggml.impl.getOpParamsI32(dst, 2); // padding_x
    const PD_Y = ggml.impl.getOpParamsI32(dst, 3); // padding_y
    const DL_X = ggml.impl.getOpParamsI32(dst, 4); // dilation_x
    const DL_Y = ggml.impl.getOpParamsI32(dst, 5); // dilation_y

    // No cwhn
    ggml.impl.assert(ggml.impl.getOpParamsI32(dst, 6) == 0, "p[6] == false");

    const IW: i64 = input.ne[0]; // input_w
    const IH: i64 = input.ne[1]; // input_h
    const OW: i64 = dst.ne[0]; // output_w
    const OH: i64 = dst.ne[1]; // output_h
    const KW: i64 = kernel.ne[0]; // kernel_w
    const KH: i64 = kernel.ne[1]; // kernel_h
    const IC: i64 = input.ne[2]; // input_channels
    const OC: i64 = kernel.ne[3]; // ouptut_chanles
    const B: i64 = input.ne[3]; // n_batches

    const total: i64 = B * OC * OH * OW;
    const params: ConvParams = .{
        .IW = IW,
        .IH = IH,
        .OW = OW,
        .OH = OH,
        .KW = KW,
        .KH = KH,
        .ST_X = ST_X,
        .ST_Y = ST_Y,
        .PD_X = PD_X,
        .PD_Y = PD_Y,
        .DL_X = DL_X,
        .DL_Y = DL_Y,
        .IC = IC,
        .OC = OC,
        .B = B,
        .TOTAL = total,
    };

    const device = &ggml.cuda.common.info().devices[@intCast(ctx.device)];
    const use_mma = ggml.cuda.common.turingMmaAvailable(device.cc) or ggml.cuda.fattn_common.amdWmmaAvailable(device.cc) or ggml.cuda.fattn_common.amdMfmaAvailable(device.cc);
    // Devices without a native fragment implementation in mma.cuh can share the tiling.
    const use_simt = ggml.cuda.common.cc.isMthreads(device.cc) or (ggml.cuda.common.cc.isAmd(device.cc) and !use_mma and IC * KW * KH >= 64);
    const pointwise = KW == 1 and KH == 1 and ST_X == 1 and ST_Y == 1 and PD_X == 0 and PD_Y == 0;
    const use_blas = pointwise and ggml.cuda.common.fastFp16HardwareAvailable(device.cc);
    // Short reductions on small maps do not amortize conversion and launch costs.
    const small_conv = IC * KW * KH < 64 and OW * OH < 512;

    const limit: i64 = std.math.maxInt(c_int) - 256;
    const padded_w: i64 = IW + 2 * @as(i64, PD_X);
    const padded_h: i64 = IH + 2 * @as(i64, PD_Y);
    const padded_fits = padded_w > 0 and padded_w <= limit and padded_h > 0 and padded_h <= limit and
        padded_w * padded_h <= limit and IC * B <= @divTrunc(limit, padded_w * padded_h);
    const kernel_ok = kernel.type == ggml.impl.ggml_c.GGML_TYPE_F16 or kernel.type == ggml.impl.ggml_c.GGML_TYPE_F32;
    if (kernel_ok and (use_mma or use_blas or use_simt) and (use_blas or !small_conv) and
        ggml.types.ggml_nelements(input) <= limit and ggml.types.ggml_nelements(kernel) <= limit and total <= limit and padded_fits and
        PD_X >= 0 and PD_Y >= 0 and ST_X > 0 and ST_Y > 0 and DL_X > 0 and DL_Y > 0 and
        (OW - 1) * ST_X + (KW - 1) * DL_X < padded_w and (OH - 1) * ST_Y + (KH - 1) * DL_Y < padded_h and
        @divTrunc(OC + 63, 64) <= 65535 and B <= 65535)
    {
        const pw: c_int = @intCast(padded_w);
        const ph: c_int = @intCast(padded_h);
        const padded_total: c_int = @truncate(padded_w * padded_h * IC * B);

        var x_half = ggml.cuda.common.PoolAlloc(ggml.cuda.kernels.half).initAlloc(ctx.pool(), @intCast(padded_total));
        defer x_half.deinit();
        // Match im2col's F16 input precision, but expand patches only in shared memory and accumulate in F32.
        if (PD_X == 0 and PD_Y == 0) {
            ggml.cuda.convert.getToFp16(input.type).?(X_D, x_half.get(), padded_total, st);
        } else {
            ggml.cuda.kernels.launch(ggml.cuda.kernels.get("conv2d", "conv2d_pad_f16"), .{
                .grid = .{ .x = @intCast(@divTrunc(padded_total + 255, 256)) },
                .block = .{ .x = 256 },
                .shmem = 0,
                .stream = st,
            }, .{ X_D, @as(?*anyopaque, x_half.get()), @as(c_int, @truncate(IW)), @as(c_int, @truncate(IH)), pw, ph, PD_X, PD_Y, padded_total });
        }
        // F32 kernels take the same path: stage them once as F16, like the input, and still accumulate in F32.
        var k_half = ggml.cuda.common.PoolAlloc(ggml.cuda.kernels.half).init(ctx.pool());
        defer k_half.deinit();
        var K_H: ?*const anyopaque = K_D;
        if (kernel.type == ggml.impl.ggml_c.GGML_TYPE_F32) {
            K_H = @ptrCast(k_half.alloc(@intCast(ggml.types.ggml_nelements(kernel))));
            ggml.cuda.convert.getToFp16(ggml.impl.ggml_c.GGML_TYPE_F32).?(K_D, k_half.get(), ggml.types.ggml_nelements(kernel), st);
        }
        const padded_params: ConvParams = .{
            .IW = pw,
            .IH = ph,
            .OW = OW,
            .OH = OH,
            .KW = KW,
            .KH = KH,
            .ST_X = ST_X,
            .ST_Y = ST_Y,
            .PD_X = 0,
            .PD_Y = 0,
            .DL_X = DL_X,
            .DL_Y = DL_Y,
            .IC = IC,
            .OC = OC,
            .B = B,
            .TOTAL = total,
        };
        if (use_blas) {
            const alpha: f32 = 1.0;
            const beta: f32 = 0.0;
            const positions: c_int = @truncate(OW * OH);
            const cublas_h = ctx.cublasHandle();
            const xh: [*]const ggml.cuda.kernels.half = x_half.get().?;
            const yd: [*]f32 = @ptrCast(@alignCast(Y_D.?));
            var n: c_int = 0;
            while (n < B) : (n += 1) {
                ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasGemmEx(
                    cublas_h,
                    ggml.cuda.common.cuda_c.CUBLAS_OP_N,
                    ggml.cuda.common.cuda_c.CUBLAS_OP_N,
                    positions,
                    @as(c_int, @truncate(OC)),
                    @as(c_int, @truncate(IC)),
                    &alpha,
                    xh + @as(usize, @intCast(@as(i64, n) * IC * positions)),
                    ggml.cuda.common.cuda_c.CUDA_R_16F,
                    positions,
                    K_H,
                    ggml.cuda.common.cuda_c.CUDA_R_16F,
                    @as(c_int, @truncate(IC)),
                    &beta,
                    yd + @as(usize, @intCast(@as(i64, n) * OC * positions)),
                    ggml.cuda.common.cuda_c.CUDA_R_32F,
                    positions,
                    ggml.cuda.common.cuda_c.CUBLAS_COMPUTE_32F,
                    ggml.cuda.common.cuda_c.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ), "cublasGemmEx(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, positions, int(OC), int(IC), &alpha, x_half.get() + int64_t(n) * IC * positions, CUDA_R_16F, positions, K_H, CUDA_R_16F, int(IC), &beta, Y_D + int64_t(n) * OC * positions, CUDA_R_32F, positions, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)", @src());
            }
            return;
        }
        const blocks: i64 = @divTrunc(OW * OH + 63, 64) * @divTrunc(OC + 63, 64) * B;
        const target: c_int = 8 * ggml.cuda.common.info().devices[@intCast(ctx.device)].nsm;
        // Split long reductions so small spatial maps still occupy the GPU.
        const split_k: c_int = @intCast(@min(
            @min(@as(i64, 32), @divTrunc(@as(i64, 65535), B)),
            @min(@divTrunc(IC * KW * KH + 63, 64), @max(@as(i64, 1), @divTrunc(target + blocks - 1, blocks))),
        ));

        var partial = ggml.cuda.common.PoolAlloc(f32).init(ctx.pool());
        defer partial.deinit();
        const result: ?*anyopaque = if (split_k == 1) Y_D else @ptrCast(partial.alloc(@intCast(total * split_k)));
        const block: ggml.cuda.kernels.Dim3 = .{ .x = @bitCast(device.warp_size), .y = 4 };
        const grid: ggml.cuda.kernels.Dim3 = .{
            .x = @truncate(@as(u64, @bitCast(@divTrunc(OW * OH + 63, 64)))),
            .y = @truncate(@as(u64, @bitCast(@divTrunc(OC + 63, 64)))),
            .z = @truncate(@as(u64, @bitCast(B * split_k))),
        };
        if (use_mma) {
            conv2dLaunchImplicitGemm(true, x_half.get(), K_H, result, padded_params, split_k, grid, block, st);
        } else {
            conv2dLaunchImplicitGemm(false, x_half.get(), K_H, result, padded_params, split_k, grid, block, st);
        }
        if (split_k > 1) {
            ggml.cuda.kernels.launch(ggml.cuda.kernels.get("conv2d", "conv2d_reduce_split_k"), .{
                .grid = .{ .x = @truncate(@as(u64, @bitCast(@divTrunc(total + 255, 256)))) },
                .block = .{ .x = 256 },
                .shmem = 0,
                .stream = st,
            }, .{ @as(?*const anyopaque, result), Y_D, @as(c_int, @truncate(total)), @as(c_int, @truncate(OC * OW * OH)), split_k });
        }
        return;
    }

    if (kernel.type == ggml.impl.ggml_c.GGML_TYPE_F16) {
        conv2dCuda(ggml.cuda.kernels.half, X_D, K_D, Y_D, params, st);
    } else {
        conv2dCuda(f32, X_D, K_D, Y_D, params, st);
    }
}
