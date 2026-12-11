//! The OCP FP8 (`F8_E4M3`) matrix multiplication through cuBLASLt: `src1`
//! scaled by its absolute maximum and quantized to FP8, then one FP8 GEMM
//! with the weight's and the activation's scales applied by cuBLASLt.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/fp8.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/fp8.cuh` at v1.1.1 (`1579b0254`), the host
//! half. The kernels, `fp8_amax_partials`, `fp8_amax_final` and
//! `quantize_fp8_e4m3`, stay CUDA; the first and last are instantiated for
//! the two `src1` types, `float` and `nv_bfloat16`. The arm compiled is
//! the CUDA one (`CUDART_VERSION >= 11080`); the HIP/MUSA stub that returns
//! false is not.

const ggml = @import("../module.zig");
/// Ports `fp8_abs_src` (fp8.cu:7 @1579b0254), passed to `fp8_amax_partials`
/// by value: the source and its shape and strides, in elements. `x` is the
/// template's `const src_t *`.
const AbsSrc = extern struct {
    x: ?*const anyopaque,
    ne0: i64,
    ne1: i64,
    ne2: i64,
    s1: i64,
    s2: i64,
    s3: i64,
};

/// Ports `fp8_quantize_src1` (fp8.cu:80 @1579b0254): `src1` (F32 or
/// BF16, as `T`) to FP8 with one scale for the whole tensor, amax / 448.
fn quantizeSrc1(comptime T: type, ctx: *ggml.cuda.common.Context, x: ?*const anyopaque, y: ?*u8, amax: ?*f32, scale: ?*f32, ne0: i64, ne1: i64, ne2: i64, ne: i64, s1: i64, s2: i64, s3: i64, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const src_t = comptime ggml.cuda.kernels.typeName(T);
    const abs_src: AbsSrc = .{ .x = x, .ne0 = ne0, .ne1 = ne1, .ne2 = ne2, .s1 = s1, .s2 = s2, .s3 = s3 };
    const reduce_blocks: c_int = @intCast(@min(@divTrunc(ne + 255, 256), 1024));
    var reduce_tmp = ggml.cuda.common.PoolAlloc(f32).initAlloc(ctx.pool(), @intCast(reduce_blocks));
    defer reduce_tmp.deinit();
    const reduce_ptr: ?*f32 = &reduce_tmp.ptr.?[0];
    ggml.cuda.kernels.launch(comptime ggml.cuda.kernels.get("fp8", "fp8_amax_partials<" ++ src_t ++ ">"), .{ .grid = .{ .x = @bitCast(reduce_blocks) }, .block = .{ .x = 256 }, .stream = stream }, .{ abs_src, ne, reduce_ptr });
    ggml.cuda.kernels.launch(ggml.cuda.kernels.get("fp8", "fp8_amax_final"), .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 }, .stream = stream }, .{ @as(?*const f32, reduce_ptr), reduce_blocks, amax });

    ggml.cuda.kernels.launch(comptime ggml.cuda.kernels.get("fp8", "quantize_fp8_e4m3<" ++ src_t ++ ">"), .{ .grid = .{ .x = u32Of(@divTrunc(ne + 255, 256)) }, .block = .{ .x = 256 }, .stream = stream }, .{
        x,   y,   @as(?*const f32, amax), scale,
        ne0, ne1, ne2,                    ne,
        s1,  s2,  s3,
    });
}

/// Ports `fp8_set_batch` (fp8.cu:92 @1579b0254).
fn setBatch(desc: ggml.cuda.common.cuda_c.cublasLtMatrixLayout_t, count: i32, stride: i64) void {
    var n = count;
    var s = stride;
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatrixLayoutSetAttribute(desc, ggml.cuda.common.cuda_c.CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &n, @sizeOf(i32)), "cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count))", @src());
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatrixLayoutSetAttribute(desc, ggml.cuda.common.cuda_c.CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s, @sizeOf(i64)), "cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride))", @src());
}

/// Ports `fp8_destroy_matmul` (fp8.cu:97 @1579b0254).
fn destroyMatmul(op_desc: ggml.cuda.common.cuda_c.cublasLtMatmulDesc_t, a_desc: ggml.cuda.common.cuda_c.cublasLtMatrixLayout_t, b_desc: ggml.cuda.common.cuda_c.cublasLtMatrixLayout_t, d_desc: ggml.cuda.common.cuda_c.cublasLtMatrixLayout_t) void {
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatrixLayoutDestroy(d_desc), "cublasLtMatrixLayoutDestroy(d_desc)", @src());
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatrixLayoutDestroy(b_desc), "cublasLtMatrixLayoutDestroy(b_desc)", @src());
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatrixLayoutDestroy(a_desc), "cublasLtMatrixLayoutDestroy(a_desc)", @src());
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatmulDescDestroy(op_desc), "cublasLtMatmulDescDestroy(op_desc)", @src());
}

fn u32Of(x: i64) u32 {
    return @truncate(@as(u64, @bitCast(x)));
}

/// Ports `ggml_cuda_mul_mat_fp8` (fp8.cu:106 @1579b0254): false, having done
/// nothing, where the hardware, the types or the layout do not fit, or
/// cuBLASLt offers no algorithm. `weight_scale` (one `F32`) is the
/// per-tensor weight scale a fused `MUL` applies.
pub fn mulMatFp8(ctx: *ggml.cuda.common.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor, weight_scale: ?*const ggml.impl.ggml_c.ggml_tensor) bool {
    const x = ggml.cuda.common.info().devices[@intCast(ctx.device)].cc;
    if (!ggml.cuda.common.fp8MmaHardwareAvailable(x) or src0.type != ggml.impl.ggml_c.GGML_TYPE_F8_E4M3 or (src1.type != ggml.impl.ggml_c.GGML_TYPE_F32 and src1.type != ggml.impl.ggml_c.GGML_TYPE_BF16) or
        dst.type != ggml.impl.ggml_c.GGML_TYPE_F32 or !ggml.types.ggml_is_contiguous(dst) or @rem(src0.ne[0], 16) != 0 or @rem(src0.ne[1], 16) != 0 or
        src0.nb[0] != @sizeOf(u8) or src0.nb[1] != @as(usize, @bitCast(src0.ne[0])) or src1.nb[0] != ggml.types.ggml_type_size(src1.type) or
        !ggml.cuda.common.isAligned(src0, 16) or !ggml.cuda.common.isAligned(dst, 16))
    {
        return false;
    }

    if (weight_scale) |w| {
        ggml.impl.assert(w.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_is_contiguous(w) and ggml.types.ggml_nelements(w) == 1, "!weight_scale || (weight_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(weight_scale) && ggml_nelements(weight_scale) == 1)");
    }

    const ne00 = src0.ne[0];
    const ne01 = src0.ne[1];
    const ne02 = src0.ne[2];
    const ne03 = src0.ne[3];
    const nb02 = src0.nb[2];
    const nb03 = src0.nb[3];
    const ne10 = src1.ne[0];
    const ne11 = src1.ne[1];
    const ne12 = src1.ne[2];
    const ne13 = src1.ne[3];
    const nb10 = src1.nb[0];
    const nb11 = src1.nb[1];
    const nb12 = src1.nb[2];
    const nb13 = src1.nb[3];
    const ne0 = dst.ne[0];
    ggml.impl.assert(ne10 == ne00, "ne10 == ne00");
    ggml.impl.assert(ne0 == ne01, "ne0 == ne01");
    ggml.impl.assert(@rem(ne12, ne02) == 0, "ne12 % ne02 == 0");
    ggml.impl.assert(@rem(ne13, ne03) == 0, "ne13 % ne03 == 0");

    const stream = ctx.stream();
    const ne_src1 = ggml.types.ggml_nelements(src1);
    var src1_fp8 = ggml.cuda.common.PoolAlloc(u8).initAlloc(ctx.pool(), @intCast(ne_src1));
    defer src1_fp8.deinit();
    var src1_scale = ggml.cuda.common.PoolAlloc(f32).initAlloc(ctx.pool(), 1);
    defer src1_scale.deinit();
    var src1_amax = ggml.cuda.common.PoolAlloc(f32).initAlloc(ctx.pool(), 1);
    defer src1_amax.deinit();

    const s11: i64 = @intCast(nb11 / nb10);
    const s12: i64 = @intCast(nb12 / nb10);
    const s13: i64 = @intCast(nb13 / nb10);
    const src1_fp8_ptr: ?*u8 = &src1_fp8.ptr.?[0];
    const amax_ptr: ?*f32 = &src1_amax.ptr.?[0];
    const scale_ptr: ?*f32 = &src1_scale.ptr.?[0];
    if (src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16) {
        quantizeSrc1(ggml.cuda.kernels.bf16, ctx, src1.data, src1_fp8_ptr, amax_ptr, scale_ptr, ne10, ne11, ne12, ne_src1, s11, s12, s13, stream);
    } else {
        ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src1->type == GGML_TYPE_F32");
        quantizeSrc1(f32, ctx, src1.data, src1_fp8_ptr, amax_ptr, scale_ptr, ne10, ne11, ne12, ne_src1, s11, s12, s13, stream);
    }
    ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaGetLastError(), "cudaGetLastError()", @src());

    var op_desc: ggml.cuda.common.cuda_c.cublasLtMatmulDesc_t = null;
    var a_desc: ggml.cuda.common.cuda_c.cublasLtMatrixLayout_t = null;
    var b_desc: ggml.cuda.common.cuda_c.cublasLtMatrixLayout_t = null;
    var d_desc: ggml.cuda.common.cuda_c.cublasLtMatrixLayout_t = null;
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatmulDescCreate(&op_desc, ggml.cuda.common.cuda_c.CUBLAS_COMPUTE_32F, ggml.cuda.common.cuda_c.CUDA_R_32F), "cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)", @src());
    const trans_a: ggml.cuda.common.cuda_c.cublasOperation_t = ggml.cuda.common.cuda_c.CUBLAS_OP_T;
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatmulDescSetAttribute(op_desc, ggml.cuda.common.cuda_c.CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, @sizeOf(ggml.cuda.common.cuda_c.cublasOperation_t)), "cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a))", @src());
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatmulDescSetAttribute(op_desc, ggml.cuda.common.cuda_c.CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, @ptrCast(&src1_scale.ptr), @sizeOf(?[*]f32)), "cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &src1_scale.ptr, sizeof(src1_scale.ptr))", @src());
    if (weight_scale) |w| {
        const w_ptr: ?*const f32 = @ptrCast(@alignCast(w.data));
        ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatmulDescSetAttribute(op_desc, ggml.cuda.common.cuda_c.CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, @ptrCast(&w_ptr), @sizeOf(?*const f32)), "cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_ptr, sizeof(scale_ptr))", @src());
    }
    const r2 = @divTrunc(ne12, ne02);
    const r3 = @divTrunc(ne13, ne03);

    // src1 batches that share a src0 matrix are adjacent in the compact src1 copy and in dst, fold them into N
    const n: i64 = ne11 * (if (ne02 == 1) r2 * r3 else r2);

    // batch the remaining matmuls with a fixed src0 stride, or issue one batched call per i3 if there is none
    var batch_count: i64 = ne02;
    var stride_a: i64 = @intCast(nb02);
    var n_calls: i64 = ne13;
    if (ne02 == 1) {
        batch_count = ne03;
        stride_a = @intCast(nb03);
        n_calls = 1;
    } else if (r3 == 1 and (ne03 == 1 or nb03 == @as(usize, @bitCast(ne02)) * nb02)) {
        batch_count = ne02 * ne03;
        n_calls = 1;
    }

    const u = struct {
        fn of(v: i64) u64 {
            return @bitCast(v);
        }
    }.of;
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatrixLayoutCreate(&a_desc, ggml.cuda.common.cuda_c.CUDA_R_8F_E4M3, u(ne00), u(ne01), ne00), "cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, ne00, ne01, ne00)", @src());
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatrixLayoutCreate(&b_desc, ggml.cuda.common.cuda_c.CUDA_R_8F_E4M3, u(ne10), u(n), ne10), "cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, ne10, n, ne10)", @src());
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatrixLayoutCreate(&d_desc, ggml.cuda.common.cuda_c.CUDA_R_32F, u(ne0), u(n), ne0), "cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_32F, ne0, n, ne0)", @src());
    if (batch_count > 1) {
        setBatch(a_desc, @truncate(batch_count), stride_a);
        setBatch(b_desc, @truncate(batch_count), ne10 * n);
        setBatch(d_desc, @truncate(batch_count), ne0 * n);
    }

    // TODO: Allow workspace in the heuristic search for potential performance gains.
    // cuBLASLt takes caller-owned workspace per matmul call.
    var preference: ggml.cuda.common.cuda_c.cublasLtMatmulPreference_t = null;
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatmulPreferenceCreate(&preference), "cublasLtMatmulPreferenceCreate(&preference)", @src());
    var heuristic: ggml.cuda.common.cuda_c.cublasLtMatmulHeuristicResult_t = undefined;
    var returned: c_int = 0;
    const status = ggml.cuda.common.cuda_c.cublasLtMatmulAlgoGetHeuristic(ctx.cublasltHandle(), op_desc, a_desc, b_desc, d_desc, d_desc, preference, 1, &heuristic, &returned);
    ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatmulPreferenceDestroy(preference), "cublasLtMatmulPreferenceDestroy(preference)", @src());
    if (status != ggml.cuda.common.cuda_c.CUBLAS_STATUS_SUCCESS or returned == 0) {
        destroyMatmul(op_desc, a_desc, b_desc, d_desc);
        return false;
    }

    const alpha: f32 = 1.0;
    const beta: f32 = 0.0;
    // `i3` is a Zig type name; `j3` is the C's `i3`.
    var j3: i64 = 0;
    while (j3 < n_calls) : (j3 += 1) {
        const a: [*]const u8 = @as([*]const u8, @ptrCast(src0.data.?)) + @as(usize, @intCast(@divTrunc(j3, r3))) * nb03;
        const b: [*]const u8 = src1_fp8.ptr.? + @as(usize, @intCast(j3 * ne12 * ne11 * ne10));
        const d: [*]u8 = @as([*]u8, @ptrCast(dst.data.?)) + @as(usize, @intCast(j3)) * dst.nb[3];
        ggml.cuda.common.cublasCheck(ggml.cuda.common.cuda_c.cublasLtMatmul(ctx.cublasltHandle(), op_desc, &alpha, a, a_desc, b, b_desc, &beta, d, d_desc, d, d_desc, &heuristic.algo, null, 0, stream), "cublasLtMatmul(ctx.cublaslt_handle(), op_desc, &alpha, a, a_desc, b, b_desc, &beta, d, d_desc, d, d_desc, &heuristic.algo, nullptr, 0, stream)", @src());
    }

    destroyMatmul(op_desc, a_desc, b_desc, d_desc);
    return true;
}
