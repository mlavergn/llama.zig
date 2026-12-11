//! MMVF: matrix-vector products for `F32`, `F16`, `BF16` and
//! `F8_E4M3` weights.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/mmvf.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/mmvf.cuh` at v1.1.1 (`1579b0254`), the host
//! half. The kernel, `mul_mat_vec_f`, stays CUDA. Its last template
//! argument, `T_y`, is `src1`'s element type: `float`, or `nv_bfloat16`
//! for BF16 and FP8 weights; every launcher here takes it as `Y`.
//!
//! `ggml_cuda_op_mul_mat_vec_f`, the row-split entry point, is not ported:
//! nothing in this version of upstream calls it.

const ggml = @import("../module.zig");
/// Ports `MMVF_MAX_BATCH_SIZE` (mmvf.cuh:3 @1579b0254).
pub const max_batch_size = 8;

fn i32Of(x: i64) c_int {
    return @truncate(x);
}

fn u32Of(x: i64) u32 {
    return @truncate(@as(u64, @bitCast(x)));
}

/// The arguments of one `mul_mat_vec_f` launch, at the kernel's parameter
/// types: `switch_fusion` takes the column and row strides as `int64_t` and
/// the kernel narrows them to `int`.
const Args = struct {
    x: ?*const anyopaque,
    y: ?*const anyopaque,
    ids: ?*const i32,
    fusion: ggml.cuda.common.MmFusionArgsDevice,
    dst: ?*f32,
    ncols2: c_int,
    nchannels_y: ggml.cuda.common.cuda_c.uint3,
    stride_row: c_int,
    stride_col_y2: c_int,
    stride_col_dst: c_int,
    channel_ratio: ggml.cuda.common.cuda_c.uint3,
    stride_channel_x: c_int,
    stride_channel_y: c_int,
    stride_channel_dst: c_int,
    sample_ratio: ggml.cuda.common.cuda_c.uint3,
    stride_sample_x: c_int,
    stride_sample_y: c_int,
    stride_sample_dst: c_int,
    ids_stride: c_int,
};

fn mmvfKernel(comptime T: type, comptime A: type, comptime ncols_dst: comptime_int, comptime block_size: comptime_int, comptime has_fusion: bool, comptime is_multi_token_id: bool, comptime Y: type) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("mmvf", ggml.cuda.kernels.tmpl("mul_mat_vec_f", &.{ ggml.cuda.kernels.typeName(T), ggml.cuda.kernels.typeName(A), ggml.cuda.kernels.int(ncols_dst), ggml.cuda.kernels.int(block_size), ggml.cuda.kernels.boolean(has_fusion), ggml.cuda.kernels.boolean(is_multi_token_id), ggml.cuda.kernels.typeName(Y) }));
}

/// Ports `mul_mat_vec_f_switch_fusion` (mmvf.cu:451 @1579b0254). The FP8 weight scales count as a fusion too.
fn switchFusion(comptime T: type, comptime A: type, comptime Y: type, comptime ncols_dst: comptime_int, comptime block_size: comptime_int, comptime is_multi_token_id: bool, a: *const Args, block_dims: ggml.cuda.kernels.Dim3, block_nums: ggml.cuda.kernels.Dim3, nbytes_shared: c_int, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const p: ggml.cuda.kernels.LaunchParams = .{ .grid = block_nums, .block = block_dims, .shmem = @intCast(nbytes_shared), .stream = stream };

    const f = a.fusion;
    const has_fusion = f.gate != null or f.x_bias != null or f.gate_bias != null or
        f.x_scale != null or f.gate_scale != null;
    const args = .{
        a.x,               a.y,                a.ids,               a.fusion,             a.dst,
        a.ncols2,          a.nchannels_y,      a.stride_row,        a.stride_col_y2,      a.stride_col_dst,
        a.channel_ratio,   a.stride_channel_x, a.stride_channel_y,  a.stride_channel_dst, a.sample_ratio,
        a.stride_sample_x, a.stride_sample_y,  a.stride_sample_dst, a.ids_stride,
    };
    if (ncols_dst == 1) {
        if (has_fusion) {
            ggml.cuda.kernels.launchPdl(comptime mmvfKernel(T, A, ncols_dst, block_size, true, is_multi_token_id, Y), p, args);
            return;
        }
    }

    ggml.impl.assert(!has_fusion, "!has_fusion && \"fusion only supported for ncols_dst=1\"");

    ggml.cuda.kernels.launchPdl(comptime mmvfKernel(T, A, ncols_dst, block_size, false, is_multi_token_id, Y), p, args);
}

/// Ports `launch_mul_mat_vec_f_cuda` (mmvf.cu:483 @1579b0254).
fn launchMulMatVecF(
    comptime T: type,
    comptime A: type,
    comptime ncols_dst: comptime_int,
    comptime is_multi_token_id: bool,
    comptime Y: type,
    x: ?*const anyopaque,
    y: ?*const anyopaque,
    ids: ?*const i32,
    fusion: ggml.cuda.common.MmFusionArgsDevice,
    dst: ?*f32,
    ncols: i64,
    nrows: i64,
    stride_row: i64,
    stride_col_y: i64,
    stride_col_dst: i64,
    nchannels_x: i64,
    nchannels_y: i64,
    nchannels_dst: i64,
    stride_channel_x: i64,
    stride_channel_y: i64,
    stride_channel_dst: i64,
    nsamples_x: i64,
    nsamples_dst: i64,
    stride_sample_x: i64,
    stride_sample_y: i64,
    stride_sample_dst: i64,
    nsamples_or_ntokens: i64,
    ids_stride: i64,
    stream: ggml.cuda.common.cuda_c.cudaStream_t,
) void {
    ggml.impl.assert(@rem(ncols, 2) == 0, "ncols        % 2 == 0");
    ggml.impl.assert(@rem(stride_row, 2) == 0, "stride_row   % 2 == 0");
    ggml.impl.assert(@rem(stride_col_y, 2) == 0, "stride_col_y % 2 == 0");
    ggml.impl.assert(ids != null or @rem(nchannels_dst, nchannels_x) == 0, "ids || nchannels_dst % nchannels_x == 0");
    ggml.impl.assert(@rem(nsamples_dst, nsamples_x) == 0, "       nsamples_dst  % nsamples_x  == 0");
    const zero3: ggml.cuda.common.cuda_c.uint3 = .{ .x = 0, .y = 0, .z = 0 };
    const nchannels_y_fd = if (ids != null) ggml.cuda.common.initFastdivValues(@bitCast(nchannels_y)) else zero3;
    const channel_ratio_fd = if (ids != null) zero3 else ggml.cuda.common.initFastdivValues(@bitCast(@divTrunc(nchannels_dst, nchannels_x)));
    const sample_ratio_fd = ggml.cuda.common.initFastdivValues(@bitCast(@divTrunc(nsamples_dst, nsamples_x)));

    const device = ggml.cuda.common.getDevice();
    const warp_size: i64 = ggml.cuda.common.info().devices[@intCast(device)].warp_size;

    var block_size_best: i64 = warp_size;
    var niter_best: i64 = @divTrunc(ncols + 2 * warp_size - 1, 2 * warp_size);
    var max_block_size: i64 = 256;
    const dcc = ggml.cuda.common.info().devices[@intCast(device)].cc;
    if (dcc > ggml.cuda.common.cc.offset_amd and dcc < ggml.cuda.common.cc.offset_amd + 0x1010) max_block_size = 128;
    var block_size: i64 = 2 * warp_size;
    while (block_size <= max_block_size) : (block_size += warp_size) {
        const niter = @divTrunc(ncols + 2 * block_size - 1, 2 * block_size);
        if (niter < niter_best) {
            niter_best = niter;
            block_size_best = block_size;
        }
    }

    const has_fusion = fusion.gate != null or fusion.x_bias != null or fusion.gate_bias != null;

    const ws: c_int = @intCast(warp_size);
    const nbytes_shared: c_int = ws * @sizeOf(f32) + (if (has_fusion) ws * @sizeOf(f32) else 0);
    const block_nums: ggml.cuda.kernels.Dim3 = .{ .x = u32Of(nrows), .y = u32Of(nchannels_dst), .z = u32Of(nsamples_or_ntokens) };
    const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = u32Of(block_size_best), .y = 1, .z = 1 };

    // `ncols/2` and `stride_col_y/2` are `int64_t` until the kernel narrows them.
    const a: Args = .{
        .x = x,
        .y = y,
        .ids = ids,
        .fusion = fusion,
        .dst = dst,
        .ncols2 = i32Of(@divTrunc(ncols, 2)),
        .nchannels_y = nchannels_y_fd,
        .stride_row = i32Of(stride_row),
        .stride_col_y2 = i32Of(@divTrunc(stride_col_y, 2)),
        .stride_col_dst = i32Of(stride_col_dst),
        .channel_ratio = channel_ratio_fd,
        .stride_channel_x = i32Of(stride_channel_x),
        .stride_channel_y = i32Of(stride_channel_y),
        .stride_channel_dst = i32Of(stride_channel_dst),
        .sample_ratio = sample_ratio_fd,
        .stride_sample_x = i32Of(stride_sample_x),
        .stride_sample_y = i32Of(stride_sample_y),
        .stride_sample_dst = i32Of(stride_sample_dst),
        .ids_stride = i32Of(ids_stride),
    };

    switch (block_size_best) {
        inline 32, 64, 96, 128, 160, 192, 224, 256 => |bs| switchFusion(T, A, Y, ncols_dst, bs, is_multi_token_id, &a, block_dims, block_nums, nbytes_shared, stream),
        else => ggml.impl.abort("fatal error"),
    }
}

/// Ports `mul_mat_vec_f_cuda_switch_ncols_dst` (mmvf.cu:577 @1579b0254).
fn switchNcolsDst(comptime T: type, comptime A: type, comptime Y: type, x: ?*const anyopaque, y: ?*const anyopaque, ids: ?*const i32, fusion: ggml.cuda.common.MmFusionArgsDevice, dst: ?*f32, ncols: i64, nrows: i64, ncols_dst: i64, stride_row: i64, stride_col_y: i64, stride_col_dst: i64, nchannels_x: i64, nchannels_y: i64, nchannels_dst: i64, stride_channel_x: i64, stride_channel_y: i64, stride_channel_dst: i64, nsamples_x: i64, nsamples_dst: i64, stride_sample_x: i64, stride_sample_y: i64, stride_sample_dst: i64, ids_stride: i64, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const has_ids = ids != null;

    if (has_ids and ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only
        launchMulMatVecF(T, A, 1, true, Y, x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        launchMulMatVecF(T, A, 1, false, Y, x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        inline 1, 2, 3, 4, 5, 6, 7, 8 => |n| launchMulMatVecF(T, A, n, false, Y, x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nsamples_dst, ids_stride, stream),
        else => ggml.impl.abort("fatal error"),
    }
}

/// Ports `mul_mat_vec_f_cuda` (mmvf.cu:673 @1579b0254). Note its
/// `stride_col_dst` parameter is `int`, unlike its neighbours.
fn mulMatVecFCuda(comptime T: type, comptime Y: type, x: ?*const anyopaque, y: ?*const anyopaque, ids: ?*const i32, fusion: ggml.cuda.common.MmFusionArgsDevice, dst: ?*f32, ncols: i64, nrows: i64, ncols_dst: i64, stride_row: i64, stride_col_y: i64, stride_col_dst: c_int, nchannels_x: i64, nchannels_y: i64, nchannels_dst: i64, stride_channel_x: i64, stride_channel_y: i64, stride_channel_dst: i64, nsamples_x: i64, nsamples_dst: i64, stride_sample_x: i64, stride_sample_y: i64, stride_sample_dst: i64, ids_stride: i64, prec: ggml.impl.ggml_c.enum_ggml_prec, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    if (T == ggml.cuda.kernels.half) {
        if (prec == ggml.impl.ggml_c.GGML_PREC_UNDEFINED) {
            switchNcolsDst(T, ggml.cuda.kernels.half, Y, x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    switchNcolsDst(T, f32, Y, x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

/// Ports `ggml_cuda_mul_mat_vec_f` (mmvf.cu:697 @1579b0254).
pub fn mulMatVecF(ctx: *ggml.cuda.common.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, ids: ?*const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor, fusion: ?*const ggml.cuda.common.MmFusionArgsHost) void {
    // a BF16 src1 only for BF16 and FP8 weights
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or
        (src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16 and (src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F8_E4M3)), "        src1->type == GGML_TYPE_F32 || (src1->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3))");
    ggml.impl.assert(ids == null or ids.?.type == ggml.impl.ggml_c.GGML_TYPE_I32, "!ids ||  ids->type == GGML_TYPE_I32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, "         dst->type == GGML_TYPE_F32");

    const ne00 = src0.ne[0];
    const ne01 = src0.ne[1];
    const ne02 = src0.ne[2];
    const ne03 = src0.ne[3];
    const ne11 = src1.ne[1];
    const ne12 = src1.ne[2];
    const ne13 = src1.ne[3];
    const ne1 = dst.ne[1];
    const ne2 = dst.ne[2];
    const ne3 = dst.ne[3];

    const ts_src0 = ggml.types.ggml_type_size(src0.type);
    const ts_src1 = ggml.types.ggml_type_size(src1.type);
    const ts_dst = ggml.types.ggml_type_size(dst.type);

    ggml.impl.assert(ids == null or ne12 <= max_batch_size, "!ids || ne12 <= MMVF_MAX_BATCH_SIZE");
    ggml.impl.assert(ne13 == ne3, "ne13 == ne3");

    ggml.impl.assert(src0.nb[0] == ts_src0, "        nb00       == ts_src0");
    ggml.impl.assert(src1.nb[0] == ts_src1, "        nb10       == ts_src1");
    ggml.impl.assert(ids == null or ids.?.nb[0] == ggml.types.ggml_type_size(ids.?.type), "!ids || ids->nb[0] == ggml_type_size(ids->type)");
    ggml.impl.assert(dst.nb[0] == ts_dst, "        nb0        == ts_dst");
    ggml.impl.assert(src0.type != ggml.impl.ggml_c.GGML_TYPE_F8_E4M3 or @intFromPtr(src0.data) % @alignOf(u16) == 0, "src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) src0->data % alignof(uint16_t) == 0");

    const x = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].cc;
    // the fused GLU path gets the GLU node as dst, which carries no matmul precision, so it accumulates in F32
    const fused_gate = if (fusion) |f| f.gate != null else false;
    const prec: ggml.impl.ggml_c.enum_ggml_prec = if (ggml.cuda.common.fastFp16Available(x) and !fused_gate) ggml.ops.ggml_prec_get_acc(dst) else ggml.impl.ggml_c.GGML_PREC_F32;

    const src1_d: ?*const anyopaque = src1.data;
    const ids_d: ?*const i32 = if (ids) |i| @ptrCast(@alignCast(i.data)) else null;
    const dst_d: ?*f32 = @ptrCast(@alignCast(dst.data));

    var fusion_local: ggml.cuda.common.MmFusionArgsDevice = .{};

    if (fusion) |f| {
        ggml.impl.assert(ids == null or dst.ne[2] == 1, " !ids || dst->ne[2] == 1");
        ggml.impl.assert(ids != null or dst.ne[1] == 1, "  ids || dst->ne[1] == 1");
        ggml.impl.assert((f.x_scale == null and f.gate_scale == null) or src0.type == ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, "(fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_F8_E4M3");
        if (f.x_bias) |b| {
            ggml.impl.assert(b.type == ggml.impl.ggml_c.GGML_TYPE_F32, "fusion->x_bias->type == GGML_TYPE_F32");
            ggml.impl.assert(b.ne[0] == dst.ne[0], "fusion->x_bias->ne[0] == dst->ne[0]");
            ggml.impl.assert(ids == null or b.ne[1] == src0.ne[2], "!ids || fusion->x_bias->ne[1] == src0->ne[2]");
            fusion_local.x_bias = b.data;
        }
        if (f.gate) |g| {
            ggml.impl.assert(g.type == src0.type and ggml.types.ggml_are_same_stride(g, src0), "fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0)");
            ggml.impl.assert(src0.type != ggml.impl.ggml_c.GGML_TYPE_F8_E4M3 or @intFromPtr(g.data) % @alignOf(u16) == 0, "src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) fusion->gate->data % alignof(uint16_t) == 0");
            fusion_local.gate = g.data;
        }
        if (f.gate_bias) |b| {
            ggml.impl.assert(b.type == ggml.impl.ggml_c.GGML_TYPE_F32, "fusion->gate_bias->type == GGML_TYPE_F32");
            ggml.impl.assert(b.ne[0] == dst.ne[0], "fusion->gate_bias->ne[0] == dst->ne[0]");
            ggml.impl.assert(ids == null or b.ne[1] == src0.ne[2], "!ids || fusion->gate_bias->ne[1] == src0->ne[2]");
            fusion_local.gate_bias = b.data;
        }
        const n_scale: i64 = if (ids != null) src0.ne[2] else 1;
        if (f.x_scale) |sc| {
            ggml.impl.assert(sc.type == ggml.impl.ggml_c.GGML_TYPE_F32, "fusion->x_scale->type == GGML_TYPE_F32");
            ggml.impl.assert(ggml.types.ggml_is_contiguous(sc), "ggml_is_contiguous(fusion->x_scale)");
            ggml.impl.assert(ggml.types.ggml_nelements(sc) == n_scale, "ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1)");
            fusion_local.x_scale = sc.data;
        }
        if (f.gate_scale) |sc| {
            ggml.impl.assert(sc.type == ggml.impl.ggml_c.GGML_TYPE_F32, "fusion->gate_scale->type == GGML_TYPE_F32");
            ggml.impl.assert(ggml.types.ggml_is_contiguous(sc), "ggml_is_contiguous(fusion->gate_scale)");
            ggml.impl.assert(ggml.types.ggml_nelements(sc) == n_scale, "ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1)");
            fusion_local.gate_scale = sc.data;
        }
        fusion_local.glu_op = f.glu_op;
        fusion_local.glu_limit = f.glu_limit;
    }

    const s01: i64 = @intCast(src0.nb[1] / ts_src0);
    const s11: i64 = @intCast(src1.nb[1] / ts_src1);
    const s1: i64 = @intCast(dst.nb[1] / ts_dst);
    const s02: i64 = @intCast(src0.nb[2] / ts_src0);
    const s12: i64 = @intCast(src1.nb[2] / ts_src1);
    const s2: i64 = @intCast(dst.nb[2] / ts_dst);
    const s03: i64 = @intCast(src0.nb[3] / ts_src0);
    const s13: i64 = @intCast(src1.nb[3] / ts_src1);
    const s3: i64 = @intCast(dst.nb[3] / ts_dst);

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const has_ids = ids != null;
    const ncols_dst = if (has_ids) ne2 else ne1;
    const nchannels_y = if (has_ids) ne11 else ne12;
    const nchannels_dst = if (has_ids) ne1 else ne2;
    const stride_col_dst = if (has_ids) s2 else s1;
    const stride_col_y = if (has_ids) s12 else s11;
    const stride_channel_dst = if (has_ids) s1 else s2;
    const stride_channel_y = if (has_ids) s11 else s12;

    const ids_stride: i64 = if (ids) |i| @intCast(i.nb[1] / ggml.types.ggml_type_size(i.type)) else 0;

    const stream = ctx.stream();
    switch (src0.type) {
        ggml.impl.ggml_c.GGML_TYPE_F32 => mulMatVecFCuda(f32, f32, src0.data, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, i32Of(stride_col_dst), ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst, ne03, ne3, s03, s13, s3, ids_stride, prec, stream),
        ggml.impl.ggml_c.GGML_TYPE_F16 => mulMatVecFCuda(ggml.cuda.kernels.half, f32, src0.data, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, i32Of(stride_col_dst), ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst, ne03, ne3, s03, s13, s3, ids_stride, prec, stream),
        ggml.impl.ggml_c.GGML_TYPE_BF16 => if (src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16)
            mulMatVecFCuda(ggml.cuda.kernels.bf16, ggml.cuda.kernels.bf16, src0.data, src1.data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, i32Of(stride_col_dst), ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst, ne03, ne3, s03, s13, s3, ids_stride, prec, stream)
        else
            mulMatVecFCuda(ggml.cuda.kernels.bf16, f32, src0.data, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, i32Of(stride_col_dst), ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst, ne03, ne3, s03, s13, s3, ids_stride, prec, stream),
        ggml.impl.ggml_c.GGML_TYPE_F8_E4M3 => if (src1.type == ggml.impl.ggml_c.GGML_TYPE_BF16)
            mulMatVecFCuda(ggml.cuda.kernels.fp8_e4m3, ggml.cuda.kernels.bf16, src0.data, src1.data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, i32Of(stride_col_dst), ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst, ne03, ne3, s03, s13, s3, ids_stride, prec, stream)
        else
            mulMatVecFCuda(ggml.cuda.kernels.fp8_e4m3, f32, src0.data, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, i32Of(stride_col_dst), ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst, ne03, ne3, s03, s13, s3, ids_stride, prec, stream),
        else => {
            ggml.impl.logError("unsupported type: %s\n", .{ggml.types.ggml_type_name(src0.type)});
            ggml.impl.abort("unsupported type");
        },
    }
}

/// Ports `ggml_cuda_should_use_mmvf` (mmvf.cu:891 @1579b0254), NVIDIA arms;
/// every other vendor's arm ends in `ne11 <= MMVF_MAX_BATCH_SIZE`. It takes
/// the warp size to ask `mmf.zig` whether MMF can take a small F16 or BF16
/// matrix: MMF needs whole row tiles, and where it cannot, MMVF still beats
/// cuBLAS at a small batch. It takes the tensor, and asks
/// `ggml_cuda_is_aligned` about its data pointer as well as its strides.
///
/// Parameters:
///   src0: the weights, borrowed.
///   type_src1: `src1`'s type; a BF16 `src1` only for BF16 and FP8 weights.
///   x, warp_size: the device's compute capability and warp size.
///   ne11: `src1` columns (`MUL_MAT_ID`: tokens).
///   mul_mat_id: answer for `MUL_MAT_ID`, which has its own rule.
///
/// Return: whether MMVF takes the product.
pub fn shouldUseMmvf(src0: *const ggml.impl.ggml_c.ggml_tensor, type_src1: ggml.impl.ggml_c.enum_ggml_type, x: c_int, warp_size: c_int, ne11: i64, mul_mat_id: bool) bool {
    const ty = src0.type;
    const src0_ne = &src0.ne;
    const src0_nb = &src0.nb;

    if (@rem(src0_ne[0], 2) != 0) return false;

    const ts = ggml.types.ggml_type_size(ty);
    if (src0_nb[0] != ts) return false;

    if (!ggml.cuda.common.isAligned(src0, 2 * ts)) return false;

    // MMVF reads a BF16 src1 only for BF16 and FP8 weights
    if (type_src1 == ggml.impl.ggml_c.GGML_TYPE_BF16 and ty != ggml.impl.ggml_c.GGML_TYPE_BF16 and ty != ggml.impl.ggml_c.GGML_TYPE_F8_E4M3) return false;

    if (mul_mat_id) {
        // FP8 experts on all GPUs, F32/F16/BF16 experts on AMD, and BF16 experts with a BF16 src1, which MMF can not read
        // (with an F32 src1 NVIDIA takes MMF where it supports the experts, otherwise the sorted fallback)
        return switch (ty) {
            ggml.impl.ggml_c.GGML_TYPE_F32,
            ggml.impl.ggml_c.GGML_TYPE_F16,
            ggml.impl.ggml_c.GGML_TYPE_BF16,
            => ne11 <= max_batch_size and (ggml.cuda.common.cc.isAmd(x) or type_src1 == ggml.impl.ggml_c.GGML_TYPE_BF16),
            ggml.impl.ggml_c.GGML_TYPE_F8_E4M3 => ne11 <= max_batch_size,
            else => false,
        };
    }

    switch (ty) {
        ggml.impl.ggml_c.GGML_TYPE_F32 => {
            if (ggml.cuda.common.cc.isNvidia(x)) {
                if (ggml.cuda.common.ampereMmaAvailable(x)) return ne11 <= 3;
                if (x >= ggml.cuda.common.cc.turing) return ne11 <= 4;
                return ne11 <= 3;
            }
            return ne11 <= max_batch_size;
        },
        ggml.impl.ggml_c.GGML_TYPE_F16 => {
            if (ggml.cuda.common.cc.isNvidia(x)) {
                const src0_small = (src0_ne[1] <= 512 or src0_ne[2] * src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small and !ggml.cuda.mmf.shouldUseMmf(ty, x, warp_size, src0_ne, src0_nb, @truncate(ne11), false)) {
                    return ne11 <= max_batch_size;
                }
                if (ggml.cuda.common.ampereMmaAvailable(x)) return src0_small and ne11 == 1;
                if (x >= ggml.cuda.common.cc.ada_lovelace) return src0_small and ne11 <= 4;
                if (ggml.cuda.common.fp16MmaHardwareAvailable(x)) return src0_small and ne11 <= 3;
                return ne11 <= max_batch_size;
            }
            return ne11 <= max_batch_size;
        },
        ggml.impl.ggml_c.GGML_TYPE_BF16 => {
            if (ggml.cuda.common.cc.isNvidia(x)) {
                const src0_small = (src0_ne[1] <= 512 or src0_ne[2] * src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small and !ggml.cuda.mmf.shouldUseMmf(ty, x, warp_size, src0_ne, src0_nb, @truncate(ne11), false)) {
                    return ne11 <= max_batch_size;
                }
                // MMF tiles 32 rows per block, so a matrix of few rows leaves most SMs idle while MMVF runs a block
                // per row: with a long enough K, MMVF wins for the small batches of speculative decoding as long as
                // its work (rows x batch) stays small relative to the SM count, with a budget that grows with K
                if (src0_small and src0_ne[0] >= 1024) {
                    const blackwell = x >= ggml.cuda.common.cc.blackwell;
                    const nsm: i64 = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].nsm;
                    const max_ncols: i64 = if (blackwell) max_batch_size else 5;
                    const max_k: i64 = if (blackwell) 6144 else 4096;
                    if (ne11 <= max_ncols and src0_ne[1] * ne11 * 256 <= nsm * @min(src0_ne[0], max_k)) {
                        return true;
                    }
                }
                if (ggml.cuda.common.ampereMmaAvailable(x)) return src0_small and ne11 == 1;
                if (x >= ggml.cuda.common.cc.ada_lovelace) return src0_small and ne11 <= 4;
                if (ggml.cuda.common.bf16MmaHardwareAvailable(x)) return src0_small and ne11 <= 3;
                return ne11 <= max_batch_size;
            }
            return ne11 <= max_batch_size;
        },
        ggml.impl.ggml_c.GGML_TYPE_F8_E4M3 => return ne11 <= max_batch_size,
        else => return false,
    }
}
