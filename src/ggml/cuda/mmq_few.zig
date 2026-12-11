//! Few-row MMQ: an int8 MMA matrix multiplication for 2 to 24 `src1`
//! columns, faster than MMVQ and MMQ there on Ampere to Blackwell (a block
//! scaled FP4 MMA for NVFP4 with 4-bit `src1`). A CUDA block takes 16 `src0`
//! rows (32 for two column groups on large matrices, not with 4-bit `src1`);
//! its warps split K in units of 256 values and copy raw `src0` rows into a
//! `cp.async` ring, and `src1` is quantized to the MMA fragment layout.
//! For `MUL_MAT_ID` a CUDA block takes one column group of one expert, and
//! for short rows the warps split the rows instead of K (64 rows per block).
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/mmq-few.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/mmq-few.cuh` at v1.1.1 (`1579b0254`), the
//! host half. The kernel, `mul_mat_q_few`, stays CUDA, as do `quantize.cu`'s
//! `quantize_mmq_few_q8_1`, `quantize_mmq_few_nvfp4` and
//! `quantize_mmq_few_id_q8_1`. The arm compiled is the NVIDIA one: the RDNA3
//! WMMA path (`mmq_few_use_wmma`, `ggml_cuda_mul_mat_q_few_wmma`, the
//! `mul_mat_q_few_wmma` kernel and its column ranges) is HIP's -- no CUDA
//! device's compute capability is RDNA, so `mmq_few_use_wmma` is false --
//! and the MUSA stubs are not ported.
//!
//! The `__host__ __device__` sizing helpers are ported here because the host
//! asks them too: the kernel recomputes the same answers from its template
//! arguments.

const ggml = @import("../module.zig");
/// Ports `MMQ_FEW_MAX_NCG` (mmq-few.cu:19 @1579b0254): max. number of
/// column groups.
const max_ncg = 3;
/// Ports `MMQ_FEW_NROWS` (mmq-few.cu:20 @1579b0254): `src0` rows of one MMA
/// tile.
const nrows_tile = 16;
/// Ports `MMQ_FEW_NWARPS` (mmq-few.cu:21 @1579b0254).
const nwarps = 4;

/// Ports `mmq_few_unit_size_of` (mmq-few.cu:24 @1579b0254): `src0` bytes
/// per 256 values, `QK_K/qk*bs`.
fn unitSizeOf(ty: ggml.impl.ggml_c.enum_ggml_type) c_int {
    return @intCast(@divTrunc(@as(i64, ggml.impl.ggml_c.QK_K), ggml.types.ggml_blck_size(ty)) * @as(i64, @intCast(ggml.types.ggml_type_size(ty))));
}

/// Ports `mmq_few_unit_size` (mmq-few.cu:29 @1579b0254): `src0` bytes per
/// 256 values, 0 for the types without a few-row decoder.
fn unitSize(ty: ggml.impl.ggml_c.enum_ggml_type) c_int {
    return switch (ty) {
        ggml.impl.ggml_c.GGML_TYPE_Q8_0,
        ggml.impl.ggml_c.GGML_TYPE_Q3_K,
        ggml.impl.ggml_c.GGML_TYPE_Q4_K,
        ggml.impl.ggml_c.GGML_TYPE_Q5_K,
        ggml.impl.ggml_c.GGML_TYPE_Q6_K,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_S,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_XS,
        ggml.impl.ggml_c.GGML_TYPE_NVFP4,
        => unitSizeOf(ty),
        else => 0,
    };
}

/// Ports `mmq_few_ds_layout` (mmq-few.cu:45 @1579b0254): Q4_K and Q5_K also
/// need the `src1` sums for their mins.
fn dsLayout(ty: ggml.impl.ggml_c.enum_ggml_type) ggml.cuda.mmq.Q8_1DsLayout {
    return if (ty == ggml.impl.ggml_c.GGML_TYPE_Q4_K or ty == ggml.impl.ggml_c.GGML_TYPE_Q5_K) .ds4 else .d4;
}

/// Ports `mmq_few_nunits_stage` (mmq-few.cu:51 @1579b0254): units of 256
/// values per ring stage -- 1 for Q6_K, for 3 column groups (fewer free
/// registers) and for 32-row tiles (2 blocks per SM), else 2. `fp4`, NVFP4
/// with 4-bit `src1`, has the registers for 2 units with 3 column groups.
fn nunitsStage(ty: ggml.impl.ggml_c.enum_ggml_type, ncg: c_int, nmt: c_int, fp4: bool) c_int {
    return if (ty == ggml.impl.ggml_c.GGML_TYPE_Q6_K or (ncg > 2 and !fp4) or nmt > 1) 1 else 2;
}

/// Ports `mmq_few_nstages` (mmq-few.cu:56 @1579b0254): a third ring stage
/// only makes Q6_K faster.
fn nstages(ty: ggml.impl.ggml_c.enum_ggml_type) c_int {
    return if (ty == ggml.impl.ggml_c.GGML_TYPE_Q6_K) 3 else 2;
}

/// Ports `mmq_few_unaligned` (mmq-few.cu:61 @1579b0254): whether a ring
/// stage's `src0` data fills whole 16-byte chunks.
fn unaligned(ty: ggml.impl.ggml_c.enum_ggml_type, nunits_stage: c_int) bool {
    return @rem(nunits_stage * unitSize(ty), 16) != 0;
}

/// Ports `mmq_few_nchunks` (mmq-few.cu:66 @1579b0254): for unaligned data
/// the max. over the 8 possible start offsets.
fn nchunks(ty: ggml.impl.ggml_c.enum_ggml_type, nunits_stage: c_int) c_int {
    const nbytes = nunits_stage * unitSize(ty);
    return if (unaligned(ty, nunits_stage)) @divTrunc(14 + nbytes + 15, 16) else @divTrunc(nbytes, 16);
}

/// Ports `mmq_few_sram_stride` (mmq-few.cu:72 @1579b0254): unaligned rows are
/// padded to an odd number of 16-byte chunks against bank conflicts.
fn sramStride(ty: ggml.impl.ggml_c.enum_ggml_type, nunits_stage: c_int) c_int {
    const n = nchunks(ty, nunits_stage);
    return if (unaligned(ty, nunits_stage) and @rem(n, 2) == 0) 16 * (n + 1) else 16 * n;
}

/// Ports `mmq_few_nbytes_shared` (mmq-few.cu:77 @1579b0254).
fn nbytesShared(ty: ggml.impl.ggml_c.enum_ggml_type, ncg: c_int, nmt: c_int, fp4: bool) c_int {
    return nwarps * nstages(ty) * nmt * nrows_tile * sramStride(ty, nunitsStage(ty, ncg, nmt, fp4));
}

/// Ports `mmq_few_tall_supported` (mmq-few.cu:82 @1579b0254): with Q6_K and
/// Q8_0 two CUDA blocks with 32-row tiles would not fit into an SM.
fn tallSupported(ty: ggml.impl.ggml_c.enum_ggml_type) bool {
    return ty == ggml.impl.ggml_c.GGML_TYPE_Q3_K or ty == ggml.impl.ggml_c.GGML_TYPE_Q4_K or ty == ggml.impl.ggml_c.GGML_TYPE_Q5_K or
        ty == ggml.impl.ggml_c.GGML_TYPE_IQ3_S or ty == ggml.impl.ggml_c.GGML_TYPE_IQ4_NL or ty == ggml.impl.ggml_c.GGML_TYPE_IQ4_XS or
        ty == ggml.impl.ggml_c.GGML_TYPE_NVFP4;
}

/// Ports `mmq_few_id_supported` (mmq-few.cu:88 @1579b0254): the
/// `MUL_MAT_ID` `src1` quantizer keeps the natural value order, the NVFP4
/// decoder needs the nvfp4 order.
fn idSupported(ty: ggml.impl.ggml_c.enum_ggml_type) bool {
    return ty != ggml.impl.ggml_c.GGML_TYPE_NVFP4;
}

/// Ports `mmq_few_ksplit` (mmq-few.cu:93 @1579b0254): `MUL_MAT_ID` with
/// fewer than 2 units of 256 values per warp has the warps split the rows,
/// each warp its own 16, instead of K.
fn ksplit(has_ids: bool, nunits: c_int) bool {
    return !has_ids or nunits >= 2 * nwarps;
}

/// Ports `mmq_few_is_constant` (mmq-few.cu:1202 @1579b0254): `ggml.c`'s
/// static `ggml_is_constant` on the tensor a view points to.
fn isConstant(src0: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const x_root: *const ggml.impl.ggml_c.ggml_tensor = if (src0.view_src) |v| v else src0;
    return x_root.buffer != null and ggml.backend.ggml_backend_buffer_get_usage(x_root.buffer) == ggml.impl.ggml_c.GGML_BACKEND_BUFFER_USAGE_WEIGHTS and
        (x_root.flags & ggml.impl.ggml_c.GGML_TENSOR_FLAG_PARAM) == 0;
}

fn kernel(comptime ty: ggml.impl.ggml_c.enum_ggml_type, comptime ncg: comptime_int, comptime nmt: comptime_int, comptime has_ids: bool, comptime fp4: bool) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("mmq-few", ggml.cuda.kernels.tmpl("mul_mat_q_few", &.{ ggml.cuda.kernels.ggmlType(ty), ggml.cuda.kernels.int(ncg), ggml.cuda.kernels.int(nmt), ggml.cuda.kernels.boolean(has_ids), ggml.cuda.kernels.boolean(fp4) }));
}

/// Ports `launch_mul_mat_q_few` (mmq-few.cu:1210 @1579b0254). For
/// `MUL_MAT_ID` grid y is the pairs: the kernel takes the expert from the
/// pair and does not use the channel and sample ratios. `y_scale` is the
/// column scales of 4-bit `src1` (`fp4`), `x_scale` NVFP4's scalar weight
/// scale; either may be null.
fn launch(comptime ty: ggml.impl.ggml_c.enum_ggml_type, comptime ncg: comptime_int, comptime nmt: comptime_int, comptime has_ids: bool, comptime fp4: bool, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor, src1_q: ?*const anyopaque, y_scale: ?*const f32, x_scale: ?*const f32, stream: ggml.cuda.common.cuda_c.cudaStream_t, pairs: ?*const c_int, npairs_max: c_int) void {
    const ne00 = src0.ne[0];
    const ne01 = src0.ne[1];
    const ne02 = src0.ne[2];
    const ne03 = src0.ne[3];
    const nb01 = src0.nb[1];
    const nb02 = src0.nb[2];
    const nb03 = src0.nb[3];
    const ne1 = dst.ne[1];
    const nb1 = dst.nb[1];
    const nb2 = dst.nb[2];
    const nb3 = dst.nb[3];
    const ne12 = src1.ne[2];
    const ne13 = src1.ne[3];

    const nunits: c_int = @truncate(@divTrunc(ne00, ggml.impl.ggml_c.QK_K));
    ggml.impl.assert(@rem(nunits, nunitsStage(ty, ncg, nmt, fp4)) == 0, "nunits % mmq_few_nunits_stage(type, ncg, nmt, fp4) == 0");

    const warp_size = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].warp_size;
    const nbytes_shared = nbytesShared(ty, ncg, nmt, fp4);
    const k = comptime kernel(ty, ncg, nmt, has_ids, fp4);
    ggml.cuda.kernels.setSharedMemoryLimit(k, @intCast(nbytes_shared));

    const x_is_constant = isConstant(src0);

    const nrows_blk: i64 = (if (ksplit(has_ids, nunits)) @as(i64, 1) else nwarps) * nmt * nrows_tile;
    const block_nums: ggml.cuda.kernels.Dim3 = .{
        .x = @truncate(@as(u64, @bitCast(@divTrunc(ne01 + nrows_blk - 1, nrows_blk)))),
        .y = if (has_ids) @bitCast(npairs_max) else @truncate(@as(u64, @bitCast(ne12))),
        .z = @truncate(@as(u64, @bitCast(ne13))),
    };
    const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = @bitCast(warp_size), .y = nwarps, .z = 1 };
    ggml.cuda.kernels.launchPdl(k, .{ .grid = block_nums, .block = block_dims, .shmem = @intCast(nbytes_shared), .stream = stream }, .{
        src0.data,                                                     src1_q,                                       y_scale,
        x_scale,                                                       dst.data,                                     nunits,
        @as(c_int, @truncate(ne01)),                                   @as(c_int, @truncate(ne1)),                   @as(i64, @bitCast(nb01)),
        @as(c_int, @truncate(@as(i64, @bitCast(nb1 / @sizeOf(f32))))), @as(c_int, @truncate(@divTrunc(ne12, ne02))), @as(i64, @bitCast(nb02)),
        @as(c_int, @truncate(@as(i64, @bitCast(nb2 / @sizeOf(f32))))), @as(c_int, @truncate(@divTrunc(ne13, ne03))), @as(i64, @bitCast(nb03)),
        @as(c_int, @truncate(@as(i64, @bitCast(nb3 / @sizeOf(f32))))), x_is_constant,                                pairs,
    });
}

/// Ports `mmq_few_ncg` (mmq-few.cu:1234 @1579b0254).
fn ncgOf(ncols: i64) c_int {
    return @truncate(@divTrunc(ncols + ggml.cuda.quantize.mmq_few_ncols - 1, ggml.cuda.quantize.mmq_few_ncols));
}

/// Ports `mmq_few_nmt` (mmq-few.cu:1240 @1579b0254): with 2 column groups,
/// 32-row tiles halve the `src1` loads per `src0` byte; with 3 they spill
/// registers. With 4-bit `src1` (`fp4`) there are few `src1` loads per unit
/// and the 32-row tiles are slower.
fn nmtOf(ty: ggml.impl.ggml_c.enum_ggml_type, ncg: c_int, nrows_x: i64, fp4: bool) c_int {
    const nsm = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].nsm;
    return if (tallSupported(ty) and !fp4 and ncg == 2 and nrows_x >= @as(i64, nsm) * 2 * nrows_tile) 2 else 1;
}

/// Ports `launch_mul_mat_q_few_tall` (mmq-few.cu:1246 @1579b0254).
fn launchTall(comptime ty: ggml.impl.ggml_c.enum_ggml_type, comptime fp4: bool, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor, src1_q: ?*const anyopaque, y_scale: ?*const f32, x_scale: ?*const f32, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    if (comptime tallSupported(ty) and !fp4) {
        if (nmtOf(ty, 2, src0.ne[1], fp4) == 2) {
            launch(ty, 2, 2, false, fp4, src0, src1, dst, src1_q, y_scale, x_scale, stream, null, 0);
            return;
        }
    }
    launch(ty, 2, 1, false, fp4, src0, src1, dst, src1_q, y_scale, x_scale, stream, null, 0);
}

/// Ports `launch_mul_mat_q_few_switch_ncg` (mmq-few.cu:1258 @1579b0254).
fn launchSwitchNcg(comptime ty: ggml.impl.ggml_c.enum_ggml_type, comptime fp4: bool, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor, src1_q: ?*const anyopaque, y_scale: ?*const f32, x_scale: ?*const f32, pairs: ?*const c_int, npairs_max: c_int, ncg: c_int, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    if (pairs != null) {
        if (comptime idSupported(ty)) {
            launch(ty, 1, 1, true, false, src0, src1, dst, src1_q, y_scale, x_scale, stream, pairs, npairs_max);
        } else {
            ggml.impl.abort("fatal error"); // see ggml_cuda_mmq_few_min_ncols
        }
        return;
    }
    switch (ncg) {
        1 => launch(ty, 1, 1, false, fp4, src0, src1, dst, src1_q, y_scale, x_scale, stream, null, 0),
        2 => launchTall(ty, fp4, src0, src1, dst, src1_q, y_scale, x_scale, stream),
        3 => launch(ty, 3, 1, false, fp4, src0, src1, dst, src1_q, y_scale, x_scale, stream, null, 0),
        else => ggml.impl.abort("fatal error"),
    }
}

/// Ports `mmq_few_use_fp4` (mmq-few.cu:1378 @1579b0254): whether NVFP4's
/// `src1` is 4-bit (the native FP4 MMA) or 8-bit. 8-bit unless 4-bit is
/// requested (`GGML_CUDA_MMQ_PREC=q4` or by the graph): few-row batches
/// are decode batches, whose precision should not depend on how many
/// tokens are in the batch.
fn useFp4(ty: ggml.impl.ggml_c.enum_ggml_type, prec_requested: ggml.impl.ggml_c.enum_ggml_prec, x: c_int) bool {
    if (ty != ggml.impl.ggml_c.GGML_TYPE_NVFP4) return false;
    return ggml.cuda.mmq.getPrecSrc1(ty, if (prec_requested == ggml.impl.ggml_c.GGML_PREC_UNDEFINED) ggml.impl.ggml_c.GGML_PREC_Q8 else prec_requested, x) == ggml.impl.ggml_c.GGML_PREC_Q4;
}

/// Ports `ggml_cuda_mul_mat_q_few` (mmq-few.cu:1385 @1579b0254). A non-null
/// `ids` is `MUL_MAT_ID`: one column group per expert and CUDA block, the
/// pairs built on the GPU by `quantize_mmq_few_id_q8_1`. The RDNA arm
/// (`mmq_few_use_wmma`) is HIP's.
///
/// Parameters:
///   ctx: the backend context whose stream and pool are used.
///   src0, src1, ids: borrowed operands; `ids` null for `MUL_MAT`.
///   dst: the output tensor, written on the GPU; it is the `MUL_MAT`, and
///     holds the `src1` precision the graph requests.
///   fusion: null, or only the scalar weight scale of an NVFP4 `src0`
///     (`x_scale`) and the requested `src1` precision, applied in the
///     write-back.
///
/// Return: nothing; the kernels are queued on `ctx`'s stream.
pub fn mulMatQFew(ctx: *ggml.cuda.common.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, ids_opt: ?*const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor, fusion: ?*const ggml.cuda.common.MmFusionArgsHost) void {
    const ne00 = src0.ne[0];
    const ne02 = src0.ne[2];
    const ne03 = src0.ne[3];
    const ne10 = src1.ne[0];
    const ne11 = src1.ne[1];
    const ne12 = src1.ne[2];
    const ne13 = src1.ne[3];
    const nb10 = src1.nb[0];
    const nb11 = src1.nb[1];
    const nb12 = src1.nb[2];
    const nb13 = src1.nb[3];

    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16, "src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, " dst->type == GGML_TYPE_F32");
    ggml.impl.assert(src0.nb[0] == ggml.types.ggml_type_size(src0.type), "nb00 == ggml_type_size(src0->type)");
    ggml.impl.assert(nb10 == ggml.types.ggml_type_size(src1.type), "nb10 == ggml_type_size(src1->type)");
    ggml.impl.assert(dst.nb[0] == @sizeOf(f32), "nb0  == sizeof(float)");
    ggml.impl.assert(@rem(ne00, ggml.impl.ggml_c.QK_K) == 0, "ne00 % QK_K == 0");

    // fusion: only the scale of an NVFP4 src0
    const x_scale: ?*const ggml.impl.ggml_c.ggml_tensor = if (fusion) |f| f.x_scale else null;
    if (fusion) |f| {
        ggml.impl.assert(ids_opt == null and src0.type == ggml.impl.ggml_c.GGML_TYPE_NVFP4 and f.x_bias == null and f.gate == null and f.gate_bias == null and f.gate_scale == null and
            f.shared_up == null and f.shared_gate == null and f.shared_dst == null, "!fusion || (!ids && src0->type == GGML_TYPE_NVFP4 && !fusion->x_bias && !fusion->gate && !fusion->gate_bias && !fusion->gate_scale && !fusion->shared_up && !fusion->shared_gate && !fusion->shared_dst)");
    }
    if (x_scale) |sc| {
        ggml.impl.assert(sc.type == ggml.impl.ggml_c.GGML_TYPE_F32 and ggml.types.ggml_nelements(sc) == 1, "!x_scale || (x_scale->type == GGML_TYPE_F32 && ggml_nelements(x_scale) == 1)");
    }
    const x_scale_d: ?*const f32 = if (x_scale) |sc| @ptrCast(@alignCast(sc.data)) else null;

    const stream = ctx.stream();

    const nunits: c_int = @truncate(@divTrunc(ne00, ggml.impl.ggml_c.QK_K));
    const ncg: c_int = if (ids_opt != null) 1 else ncgOf(ne11);
    const x = ggml.cuda.common.info().devices[@intCast(ctx.device)].cc;
    const fp4 = ids_opt == null and useFp4(src0.type, if (fusion) |f| f.prec_src1 else ggml.ops.ggml_prec_get_src(dst, 1), x);

    if (fp4) {
        ggml.impl.assert(ne11 <= max_ncg * ggml.cuda.quantize.mmq_few_ncols, "ne11 <= MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS");
        ggml.impl.assert(@rem(ne12, ne02) == 0 and @rem(ne13, ne03) == 0, "ne12 % ne02 == 0 && ne13 % ne03 == 0");

        var src1_q = ggml.cuda.common.PoolAlloc(ggml.cuda.quantize.Int4).initAlloc(ctx.pool(), @intCast(ne12 * ne13 * nunits * ncg * ggml.cuda.quantize.mmq_few_fp4_int4));
        defer src1_q.deinit();
        var y_scale = ggml.cuda.common.PoolAlloc(f32).initAlloc(ctx.pool(), @intCast(ne12 * ne13 * ncg * ggml.cuda.quantize.mmq_few_ncols));
        defer y_scale.deinit();
        ggml.cuda.quantize.quantizeMmqFewNvfp4(src1.data, src1.type, @ptrCast(src1_q.get()), @ptrCast(y_scale.get()), ne10, @intCast(nb11 / nb10), @intCast(nb12 / nb10), @intCast(nb13 / nb10), ne11, ne12, ne13, stream);
        launchSwitchNcg(ggml.impl.ggml_c.GGML_TYPE_NVFP4, true, src0, src1, dst, @ptrCast(src1_q.get()), @ptrCast(y_scale.get()), x_scale_d, null, 0, ncg, stream);
        return;
    }

    var pairs = ggml.cuda.common.PoolAlloc(c_int).init(ctx.pool());
    defer pairs.deinit();
    var src1_q = ggml.cuda.common.PoolAlloc(ggml.cuda.quantize.Int4).init(ctx.pool());
    defer src1_q.deinit();
    var npairs_max: c_int = 0;
    if (ids_opt) |ids| {
        ggml.impl.assert(ids.type == ggml.impl.ggml_c.GGML_TYPE_I32, "ids->type == GGML_TYPE_I32");
        ggml.impl.assert(ids.nb[0] == ggml.types.ggml_type_size(ids.type), "ids->nb[0] == ggml_type_size(ids->type)");
        ggml.impl.assert(dst.ne[1] == ids.ne[0] and ne13 == 1 and dst.ne[3] == 1, "ne1 == ids->ne[0] && ne13 == 1 && ne3 == 1");

        const n_expert_used = ids.ne[0];
        const n_tokens = ids.ne[1];
        const nentries = n_tokens * n_expert_used;
        const nused = @min(ne02, nentries);
        // an expert with c > 0 entries (at most one per token) has ceil(c/MMQ_FEW_NCOLS) pairs
        npairs_max = @truncate(@min(nused + @divTrunc(nentries - nused, ggml.cuda.quantize.mmq_few_ncols), ne02 * @divTrunc(n_tokens + ggml.cuda.quantize.mmq_few_ncols - 1, ggml.cuda.quantize.mmq_few_ncols)));

        _ = pairs.alloc(@intCast(@as(i64, npairs_max) * ggml.cuda.quantize.mmq_few_pair_ints));
        _ = src1_q.alloc(@intCast(@as(i64, npairs_max) * nunits * ggml.cuda.quantize.mmq_few_q8_1_int4));
        ggml.cuda.quantize.quantizeMmqFewIdQ8_1(src1.data, src1.type, @ptrCast(@alignCast(ids.data)), @ptrCast(src1_q.get()), @ptrCast(pairs.get()), dsLayout(src0.type), ne00, @intCast(nb11 / nb10), @intCast(nb12 / nb10), ne11, ne02, n_expert_used, n_tokens, @intCast(ids.nb[1] / @sizeOf(i32)), npairs_max, stream);
    } else {
        ggml.impl.assert(ne11 <= max_ncg * ggml.cuda.quantize.mmq_few_ncols, "ne11 <= MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS");
        ggml.impl.assert(@rem(ne12, ne02) == 0 and @rem(ne13, ne03) == 0, "ne12 % ne02 == 0 && ne13 % ne03 == 0");

        _ = src1_q.alloc(@intCast(ne12 * ne13 * nunits * ncg * ggml.cuda.quantize.mmq_few_q8_1_int4));
        ggml.cuda.quantize.quantizeMmqFewQ8_1(src1.data, src1.type, @ptrCast(src1_q.get()), dsLayout(src0.type), src0.type == ggml.impl.ggml_c.GGML_TYPE_NVFP4, ne10, @intCast(nb11 / nb10), @intCast(nb12 / nb10), @intCast(nb13 / nb10), ne11, ne12, ne13, stream);
    }
    const src1_q_ptr: ?*anyopaque = @ptrCast(src1_q.get());
    const pairs_ptr: ?*const c_int = @ptrCast(pairs.get());

    switch (src0.type) {
        inline ggml.impl.ggml_c.GGML_TYPE_Q8_0,
        ggml.impl.ggml_c.GGML_TYPE_Q3_K,
        ggml.impl.ggml_c.GGML_TYPE_Q4_K,
        ggml.impl.ggml_c.GGML_TYPE_Q5_K,
        ggml.impl.ggml_c.GGML_TYPE_Q6_K,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_S,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_XS,
        ggml.impl.ggml_c.GGML_TYPE_NVFP4,
        => |t| launchSwitchNcg(t, false, src0, src1, dst, src1_q_ptr, null, x_scale_d, pairs_ptr, npairs_max, ncg, stream),
        else => ggml.impl.abort("unsupported type for few-row MMQ"),
    }
}

/// Ports `ggml_cuda_mmq_few_min_ncols` (mmq-few.cu:1491 @1579b0254): the min.
/// number of `src1` columns (`MUL_MAT_ID`: tokens) for few-row MMQ, 0 if it
/// is not used for this type, GPU and row length. `fp4`: NVFP4 with 4-bit
/// `src1`. `GGML_CUDA_FORCE_CUBLAS` is not defined, and the WMMA arm is
/// RDNA's.
fn minNcols(ty: ggml.impl.ggml_c.enum_ggml_type, x: c_int, ne00: i64, has_ids: bool, fp4: bool) c_int {
    // NVIDIA Ampere to Blackwell
    if (!ggml.cuda.common.ampereMmaAvailable(x) or x >= ggml.cuda.common.cc.rubin) return 0;
    // on DGX Spark the kernel needs its L2 prefetch, which is only in the DGX Spark device code
    if (x == ggml.cuda.common.cc.gb10 and ggml.cuda.common.highestCompiledArch(x) != ggml.cuda.common.cc.gb10) return 0;
    // with fewer than 8 units of 256 values per row the warps idle, MMVQ and MMQ are better there (MUL_MAT_ID splits the rows instead)
    if (unitSize(ty) == 0 or (!has_ids and ne00 < 8 * ggml.impl.ggml_c.QK_K)) return 0;
    if (has_ids and !idSupported(ty)) return 0;
    // NVFP4: only on Blackwell (cc 12.x), tuned on RTX 5090 and DGX Spark
    if (ty == ggml.impl.ggml_c.GGML_TYPE_NVFP4) {
        if (!ggml.cuda.common.blackwellMmaAvailable(x)) return 0;
        if (x == ggml.cuda.common.cc.gb10) {
            return if (fp4) 8 else 9; // 8-bit src1 only gains from 9 columns
        }
        return if (fp4) 6 else 7;
    }
    if (x == ggml.cuda.common.cc.gb10) { // tuned on DGX Spark GB10, also for MUL_MAT_ID
        return if (ty == ggml.impl.ggml_c.GGML_TYPE_IQ4_XS or ty == ggml.impl.ggml_c.GGML_TYPE_IQ4_NL) 8 else 2;
    }
    if (has_ids) { // after MMVQ, which is faster up to its max. batch size
        return ggml.cuda.mmvq.getMmidMaxBatch(ty, x) + 1;
    }
    return switch (ty) { // all GPUs except DGX Spark, tuned on RTX 5090
        ggml.impl.ggml_c.GGML_TYPE_Q3_K => 3,
        ggml.impl.ggml_c.GGML_TYPE_Q5_K => 3,
        ggml.impl.ggml_c.GGML_TYPE_Q4_K => 4,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL => 4,
        ggml.impl.ggml_c.GGML_TYPE_Q6_K => 4,
        ggml.impl.ggml_c.GGML_TYPE_Q8_0 => 5,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_S => 5,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_XS => 6,
        else => 0,
    };
}

/// Ports `ggml_cuda_should_use_mmq_few` (mmq-few.cu:1544 @1579b0254). A
/// non-null `ids` asks for `MUL_MAT_ID`. The WMMA arm is RDNA's.
///
/// Parameters:
///   src0, src1, ids: borrowed operands; `ids` null for `MUL_MAT`.
///   dst: the `MUL_MAT` or `MUL_MAT_ID` node, which holds the `src1`
///     precision the graph requests.
///   x: the device's compute capability.
///
/// Return: whether few-row MMQ takes the product.
pub fn shouldUseMmqFew(src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, ids: ?*const ggml.impl.ggml_c.ggml_tensor, dst: *const ggml.impl.ggml_c.ggml_tensor, x: c_int) bool {
    const ncols: i64 = if (ids) |i| i.ne[1] else src1.ne[1];
    const prec_requested = ggml.ops.ggml_prec_get_src(dst, 1);
    // NVFP4: src1 precisions that MMQ does not take (e.g. F16 without GGML_CUDA_MMQ_PREC) stay with MMVQ and MMQ, like without few-row
    if (src0.type == ggml.impl.ggml_c.GGML_TYPE_NVFP4 and !ggml.cuda.mmq.precSrc1Supported(prec_requested)) return false;
    const fp4 = ids == null and useFp4(src0.type, prec_requested, x);
    const min_ncols = minNcols(src0.type, x, src0.ne[0], ids != null, fp4);
    if (min_ncols == 0 or ncols < min_ncols or ncols > max_ncg * ggml.cuda.quantize.mmq_few_ncols) return false;
    // MUL_MAT_ID: the pairs are built in shared memory
    if (ids != null and @as(usize, @intCast(2 * src0.ne[2] + 1)) * @sizeOf(c_int) > ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].smpb) return false;
    // the row must hold a whole number of ring stages of the launched kernel
    const ncg: c_int = if (ids != null) 1 else ncgOf(ncols);
    const nmt: c_int = if (ids != null) 1 else nmtOf(src0.type, ncg, src0.ne[1], fp4);
    const nunits_stage = nunitsStage(src0.type, ncg, nmt, fp4);
    if (@rem(src0.ne[0], @as(i64, nunits_stage) * ggml.impl.ggml_c.QK_K) != 0) return false;
    // unaligned data needs the alignment of the decoder loads
    const x_alignment: usize = if (unaligned(src0.type, nunits_stage)) (if (ggml.types.ggml_type_size(src0.type) % 4 == 0) 4 else 2) else 16;
    return ggml.cuda.common.isAligned(src0, x_alignment) and ggml.cuda.common.isAligned(src1, 16);
}
