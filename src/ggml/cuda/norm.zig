//! Normalisation: `NORM`, `RMS_NORM`, `RMS_NORM_BACK`, `L2_NORM`,
//! `GROUP_NORM`, and the fused `NORM + MUL (+ ADD)`, `RMS_NORM + MUL (+ ADD)`,
//! `RMS_NORM + SCALE` and `(MUL ->) L2_NORM -> SCALE (-> MUL)` entry points
//! `ggml_cuda_try_fuse` calls.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/norm.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/norm.cuh` at v1.1.1 (`1579b0254`). The
//! kernels -- `norm_f32`, `group_norm_f32`, `rms_norm_f32`,
//! `rms_norm_back_f32`, `l2_norm_f32`, `l2_clip_f32` -- stay CUDA.
//!
//! # Two launch styles
//!
//! `norm_f32`, `group_norm_f32` and `rms_norm_back_f32` launch with
//! `<<<>>>`; `rms_norm_f32`, `l2_norm_f32` and `l2_clip_f32` launch through
//! `ggml_cuda_kernel_launch` (PDL). `rms_norm_f32` has seventeen trailing
//! parameters with C++ defaults, and `cudaLaunchKernelEx` does not apply
//! defaults, so the C spells the zeros out at every launch; one
//! dispatcher, `rmsNormF32Dispatch`, makes every launch.

const std = @import("std");
const ggml = @import("../module.zig");

/// `const float *`, `float *` as kernel arguments.
const CPtr = ?*const anyopaque;
const Ptr = ?*anyopaque;

/// A runtime copy of `v`. A comptime-known value in a tuple literal
/// becomes a comptime field, which `kernels.launch` cannot take the
/// address of; the defaulted arguments below go through this.
fn rt(comptime T: type, v: T) T {
    return v;
}

/// `make_uint3(0, 0, 0)`, at runtime.
fn uint3Zero() ggml.cuda.common.cuda_c.uint3 {
    return rt(ggml.cuda.common.cuda_c.uint3, .{ .x = 0, .y = 0, .z = 0 });
}

/// An `int` converted to a `dim3` member (`unsigned int`).
fn uint(v: c_int) u32 {
    return @bitCast(v);
}

/// `dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX))`:
/// the kernels loop over the channels and samples past the
/// grid's limit, so the grid is clamped and the counts travel as arguments.
fn rowGrid(nrows: c_int, nchannels: c_int, nsamples: c_int) ggml.cuda.kernels.Dim3 {
    return .{ .x = uint(nrows), .y = uint(@min(nchannels, std.math.maxInt(u16))), .z = uint(@min(nsamples, std.math.maxInt(u16))) };
}

/// An `int64_t` passed to an `int` parameter.
fn int(v: i64) c_int {
    return @truncate(v);
}

/// `norm_f32<block_size, do_multiply, do_add>`.
fn normKernel(comptime block_size: comptime_int, comptime do_multiply: bool, comptime do_add: bool) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("norm", ggml.cuda.kernels.tmpl("norm_f32", &.{ ggml.cuda.kernels.int(block_size), ggml.cuda.kernels.boolean(do_multiply), ggml.cuda.kernels.boolean(do_add) }));
}

/// Ports `norm_f32_cuda` (norm.cu:451 @1579b0254), its `do_multiply` and
/// `do_add` template arguments comptime; `mul` and `add` are the fused
/// `MUL` weight and `ADD` bias, null when not fused.
fn normF32Cuda(comptime do_multiply: bool, comptime do_add: bool, x: CPtr, dst: Ptr, ncols: c_int, nrows: c_int, nchannels: c_int, nsamples: c_int, stride_row: i64, stride_channel: i64, stride_sample: i64, eps: f32, stream: ggml.cuda.common.cuda_c.cudaStream_t, mul: CPtr, add: CPtr) void {
    const blocks_num = rowGrid(nrows, nchannels, nsamples);
    const args = .{ x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add };
    if (do_multiply and ncols <= 2048) {
        const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = 256 };
        ggml.cuda.kernels.launch(normKernel(256, do_multiply, do_add), .{
            .grid = blocks_num,
            .block = block_dims,
            .shmem = 32 * 2 * @sizeOf(f32), // sizeof(float2)
            .stream = stream,
        }, args);
    } else if (!do_multiply and ncols < 1024) {
        const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = ggml.cuda.common.warp_size };
        ggml.cuda.kernels.launch(normKernel(ggml.cuda.common.warp_size, do_multiply, do_add), .{
            .grid = blocks_num,
            .block = block_dims,
            .shmem = 0,
            .stream = stream,
        }, args);
    } else {
        const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = 1024 };
        ggml.cuda.kernels.launch(normKernel(1024, do_multiply, do_add), .{
            .grid = blocks_num,
            .block = block_dims,
            .shmem = 32 * 2 * @sizeOf(f32), // sizeof(float2)
            .stream = stream,
        }, args);
    }
}

/// Ports `group_norm_f32_cuda` (norm.cu:480 @1579b0254).
fn groupNormF32Cuda(x: CPtr, dst: Ptr, num_groups: c_int, eps: f32, group_size: c_int, ne_elements: c_int, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    if (group_size < 1024) {
        const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = ggml.cuda.common.warp_size };
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("norm", "group_norm_f32<(int)32>"), .{
            .grid = .{ .x = uint(num_groups) },
            .block = block_dims,
            .shmem = 0,
            .stream = stream,
        }, .{ x, dst, group_size, ne_elements, eps });
    } else {
        const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = 1024 };
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("norm", "group_norm_f32<(int)1024>"), .{
            .grid = .{ .x = uint(num_groups) },
            .block = block_dims,
            .shmem = if (block_dims.x > ggml.cuda.common.warp_size) 2 * 32 * @sizeOf(f32) else 0,
            .stream = stream,
        }, .{ x, dst, group_size, ne_elements, eps });
    }
}

/// `rms_norm_f32<T, block_size, vpt, do_vec, do_multiply, do_add, do_scale, T_add>`;
/// the demangled key spells every template argument, defaulted or not.
/// `T` is `float` or `nv_bfloat16` (the type of `x` and `dst`), `T_add`
/// that of the fused `add` operand.
fn rmsNormKernel(comptime T: type, comptime block_size: comptime_int, comptime vpt: comptime_int, comptime vec: bool, comptime do_multiply: bool, comptime do_add: bool, comptime do_scale: bool, comptime T_add: type) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("norm", ggml.cuda.kernels.tmpl("rms_norm_f32", &.{ ggml.cuda.kernels.typeName(T), ggml.cuda.kernels.int(block_size), ggml.cuda.kernels.int(vpt), ggml.cuda.kernels.boolean(vec), ggml.cuda.kernels.boolean(do_multiply), ggml.cuda.kernels.boolean(do_add), ggml.cuda.kernels.boolean(do_scale), ggml.cuda.kernels.typeName(T_add) }));
}

/// A `mul` or `add` operand of `rms_norm_f32`: its tensor, its strides in
/// elements and its four packed extents, as the C passes them positionally.
const RmsOperand = struct {
    t: ?*const ggml.impl.ggml_c.ggml_tensor = null,
    stride_row: i64 = 0,
    stride_channel: i64 = 0,
    stride_sample: i64 = 0,
    ncols_packed: ggml.cuda.common.cuda_c.uint3 = .{ .x = 0, .y = 0, .z = 0 },
    nrows_packed: ggml.cuda.common.cuda_c.uint3 = .{ .x = 0, .y = 0, .z = 0 },
    nchannels_packed: ggml.cuda.common.cuda_c.uint3 = .{ .x = 0, .y = 0, .z = 0 },
    nsamples_packed: ggml.cuda.common.cuda_c.uint3 = .{ .x = 0, .y = 0, .z = 0 },

    /// `mul_t ? mul_t->data : nullptr`.
    fn data(self: RmsOperand) CPtr {
        return if (self.t) |t| t.data else null;
    }
};

/// Ports `RMS_NORM_LAUNCH` (norm.cu:491 @1579b0254).
fn rmsNormLaunch(comptime T: type, comptime block_size: comptime_int, comptime vpt: comptime_int, comptime vec: bool, comptime do_multiply: bool, comptime do_add: bool, comptime do_scale: bool, comptime T_add: type, blocks_num: ggml.cuda.kernels.Dim3, stream: ggml.cuda.common.cuda_c.cudaStream_t, args: anytype) void {
    const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = block_size };
    ggml.cuda.kernels.launchPdl(rmsNormKernel(T, block_size, vpt, vec, do_multiply, do_add, do_scale, T_add), .{
        .grid = blocks_num,
        .block = block_dims,
        .shmem = if (block_dims.x > ggml.cuda.common.warp_size) 32 * @sizeOf(f32) else 0,
        .stream = stream,
    }, args);
}

/// Ports `rms_norm_f32_dispatch` (norm.cu:504 @1579b0254):
/// one row per block, in four-value loads held in registers where the row
/// and its operands are aligned to four values, and otherwise the scalar
/// kernel the two launchers below had each spelled out. `T` is the type of
/// `x` and `dst` (`float` or `nv_bfloat16`), `T_add` that of `add`.
fn rmsNormF32Dispatch(
    comptime do_multiply: bool,
    comptime do_add: bool,
    comptime do_scale: bool,
    comptime T_add: type,
    comptime T: type,
    blocks_num: ggml.cuda.kernels.Dim3,
    x_t: *const ggml.impl.ggml_c.ggml_tensor,
    dst: Ptr,
    ncols: c_int,
    nchannels: c_int,
    nsamples: c_int,
    stride_row: i64,
    stride_channel: i64,
    stride_sample: i64,
    eps: f32,
    mul: RmsOperand,
    add: RmsOperand,
    stream: ggml.cuda.common.cuda_c.cudaStream_t,
    scale_out: f32,
) void {
    comptime std.debug.assert(!do_add or do_multiply); // fusing add is not supported without multiplying
    comptime std.debug.assert(!do_scale or !do_multiply); // fusing scale is not supported with multiplying

    // underlying cudaLaunchKernelEx does not support default params
    const args = .{
        @as(CPtr, x_t.data),
        dst,
        ncols,
        nchannels,
        nsamples,
        stride_row,
        stride_channel,
        stride_sample,
        eps,
        mul.data(),
        mul.stride_row,
        mul.stride_channel,
        mul.stride_sample,
        mul.ncols_packed,
        mul.nrows_packed,
        mul.nchannels_packed,
        mul.nsamples_packed,
        add.data(),
        add.stride_row,
        add.stride_channel,
        add.stride_sample,
        add.ncols_packed,
        add.nrows_packed,
        add.nchannels_packed,
        add.nsamples_packed,
        scale_out,
    };

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    var vec = @rem(ncols, 4) == 0 and ncols > 0 and (@intFromPtr(dst) % (4 * @sizeOf(T))) == 0;
    vec = vec and ggml.cuda.common.isAligned(x_t, 4 * @sizeOf(T));
    if (do_multiply) {
        vec = vec and mul.ncols_packed.z == @as(u32, @bitCast(ncols)) and ggml.cuda.common.isAligned(mul.t.?, 16);
    }
    if (do_add) {
        vec = vec and add.ncols_packed.z == @as(u32, @bitCast(ncols)) and ggml.cuda.common.isAligned(add.t.?, 4 * @sizeOf(T_add));
    }

    const n4 = @divTrunc(ncols, 4);
    if (vec) {
        if (n4 <= 32) {
            rmsNormLaunch(T, 32, 1, true, do_multiply, do_add, do_scale, T_add, blocks_num, stream, args);
        } else if (n4 <= 128) {
            rmsNormLaunch(T, 128, 1, true, do_multiply, do_add, do_scale, T_add, blocks_num, stream, args);
        } else if (n4 <= 256) {
            rmsNormLaunch(T, 256, 1, true, do_multiply, do_add, do_scale, T_add, blocks_num, stream, args);
        } else if (n4 <= 512) {
            rmsNormLaunch(T, 512, 1, true, do_multiply, do_add, do_scale, T_add, blocks_num, stream, args);
        } else if (n4 <= 1024) {
            rmsNormLaunch(T, 1024, 1, true, do_multiply, do_add, do_scale, T_add, blocks_num, stream, args);
        } else if (n4 <= 4096) {
            rmsNormLaunch(T, 1024, 4, true, do_multiply, do_add, do_scale, T_add, blocks_num, stream, args);
        } else {
            rmsNormLaunch(T, 1024, 1, false, do_multiply, do_add, do_scale, T_add, blocks_num, stream, args);
        }
    } else if (ncols < 1024) {
        rmsNormLaunch(T, 256, 1, false, do_multiply, do_add, do_scale, T_add, blocks_num, stream, args);
    } else {
        rmsNormLaunch(T, 1024, 1, false, do_multiply, do_add, do_scale, T_add, blocks_num, stream, args);
    }
}

/// Ports `rms_norm_f32_cuda` (norm.cu:558 @1579b0254), its `do_scale`
/// and `T` template arguments comptime; `scale_out` multiplies the
/// normalised row when it is set (the `RMS_NORM + SCALE` fusion) and is
/// ignored otherwise.
fn rmsNormF32Cuda(comptime do_scale: bool, comptime T: type, x_t: *const ggml.impl.ggml_c.ggml_tensor, dst: Ptr, ncols: c_int, nrows: c_int, nchannels: c_int, nsamples: c_int, stride_row: i64, stride_channel: i64, stride_sample: i64, eps: f32, stream: ggml.cuda.common.cuda_c.cudaStream_t, scale_out: f32) void {
    const blocks_num = rowGrid(nrows, nchannels, nsamples);
    rmsNormF32Dispatch(false, false, do_scale, f32, T, blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, .{}, .{}, stream, scale_out);
}

/// Ports `rms_norm_mul_f32_cuda` (norm.cu:571 @1579b0254), its `T`
/// template argument comptime.
fn rmsNormMulF32Cuda(
    comptime T: type,
    x_t: *const ggml.impl.ggml_c.ggml_tensor,
    mul_t: ?*const ggml.impl.ggml_c.ggml_tensor,
    add_t: ?*const ggml.impl.ggml_c.ggml_tensor,
    dst: Ptr,
    ncols: c_int,
    nrows: c_int,
    nchannels: c_int,
    nsamples: c_int,
    stride_row: i64,
    stride_channel: i64,
    stride_sample: i64,
    mul_stride_row: i64,
    mul_stride_channel: i64,
    mul_stride_sample: i64,
    mul_ncols: u32,
    mul_nrows: u32,
    mul_nchannels: u32,
    mul_nsamples: u32,
    add_stride_row: i64,
    add_stride_channel: i64,
    add_stride_sample: i64,
    add_ncols: u32,
    add_nrows: u32,
    add_nchannels: u32,
    add_nsamples: u32,
    eps: f32,
    stream: ggml.cuda.common.cuda_c.cudaStream_t,
) void {
    const blocks_num = rowGrid(nrows, nchannels, nsamples);
    if (mul_t == null) {
        rmsNormF32Cuda(false, T, x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream, 1.0);
        return;
    }
    const mul: RmsOperand = .{
        .t = mul_t,
        .stride_row = mul_stride_row,
        .stride_channel = mul_stride_channel,
        .stride_sample = mul_stride_sample,
        .ncols_packed = ggml.cuda.common.initFastdivValues(mul_ncols),
        .nrows_packed = ggml.cuda.common.initFastdivValues(mul_nrows),
        .nchannels_packed = ggml.cuda.common.initFastdivValues(mul_nchannels),
        .nsamples_packed = ggml.cuda.common.initFastdivValues(mul_nsamples),
    };

    if (add_t == null) {
        rmsNormF32Dispatch(true, false, false, f32, T, blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, .{}, stream, 1.0);
    } else {
        const add: RmsOperand = .{
            .t = add_t,
            .stride_row = add_stride_row,
            .stride_channel = add_stride_channel,
            .stride_sample = add_stride_sample,
            .ncols_packed = ggml.cuda.common.initFastdivValues(add_ncols),
            .nrows_packed = ggml.cuda.common.initFastdivValues(add_nrows),
            .nchannels_packed = ggml.cuda.common.initFastdivValues(add_nchannels),
            .nsamples_packed = ggml.cuda.common.initFastdivValues(add_nsamples),
        };
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t.?.type == ggml.impl.ggml_c.GGML_TYPE_F32) {
            rmsNormF32Dispatch(true, true, false, f32, T, blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add, stream, 1.0);
        } else {
            rmsNormF32Dispatch(true, true, false, T, T, blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add, stream, 1.0);
        }
    }
}

/// The output type of the `RMS_NORM` kernels for a tensor: the C's
/// `rms_norm_launch_typed` hands its lambda `nv_bfloat16 *` for BF16 and
/// `float *` otherwise; here the lambda's `auto` is this comptime type.
const RmsOut = enum { f32, bf16 };

/// Ports `rms_norm_launch_typed` (norm.cu:641 @1579b0254): which of the two
/// instantiations the launch at the call site takes.
fn rmsNormLaunchTyped(dst: *const ggml.impl.ggml_c.ggml_tensor) RmsOut {
    if (dst.type == ggml.impl.ggml_c.GGML_TYPE_BF16) {
        return .bf16;
    } else {
        return .f32;
    }
}

/// Ports `rms_norm_back_f32_cuda` (norm.cu:649 @1579b0254).
fn rmsNormBackF32Cuda(grad: CPtr, xf: CPtr, dst: Ptr, ncols: c_int, nrows: c_int, eps: f32, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    if (ncols < 1024) {
        const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = ggml.cuda.common.warp_size };
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("norm", "rms_norm_back_f32<(int)32>"), .{
            .grid = .{ .x = uint(nrows) },
            .block = block_dims,
            .shmem = 0,
            .stream = stream,
        }, .{ grad, xf, dst, ncols, eps });
    } else {
        const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = 1024 };
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("norm", "rms_norm_back_f32<(int)1024>"), .{
            .grid = .{ .x = uint(nrows) },
            .block = block_dims,
            .shmem = 0,
            .stream = stream,
        }, .{ grad, xf, dst, ncols, eps });
    }
}

/// Ports `l2_norm_f32_cuda` (norm.cu:659 @1579b0254).
fn l2NormF32Cuda(x: CPtr, dst: Ptr, ncols: c_int, nrows: c_int, nchannels: c_int, nsamples: c_int, stride_row: i64, stride_channel: i64, stride_sample: i64, eps: f32, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const blocks_num = rowGrid(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = ggml.cuda.common.warp_size };
        ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("norm", "l2_norm_f32<(int)32>"), .{
            .grid = blocks_num,
            .block = block_dims,
            .shmem = 0,
            .stream = stream,
        }, .{ x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps });
    } else {
        const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = 1024 };
        ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("norm", "l2_norm_f32<(int)1024>"), .{
            .grid = blocks_num,
            .block = block_dims,
            .shmem = if (block_dims.x > ggml.cuda.common.warp_size) 32 * @sizeOf(f32) else 0,
            .stream = stream,
        }, .{ x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps });
    }
}

/// `l2_clip_f32<block_size, has_w, has_f>`.
fn l2ClipKernel(comptime block_size: comptime_int, comptime has_w: bool, comptime has_f: bool) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get("norm", ggml.cuda.kernels.tmpl("l2_clip_f32", &.{ ggml.cuda.kernels.int(block_size), ggml.cuda.kernels.boolean(has_w), ggml.cuda.kernels.boolean(has_f) }));
}

/// Ports `l2_clip_f32_cuda` (norm.cu:675 @1579b0254), new at v1.1.1.
fn l2ClipF32Cuda(comptime has_w: bool, comptime has_f: bool, x: CPtr, w: CPtr, f: CPtr, dst: Ptr, ncols: c_int, nrows: c_int, nchannels: c_int, nsamples: c_int, stride_row: i64, stride_channel: i64, stride_sample: i64, w_stride_row: i64, w_stride_channel: i64, w_stride_sample: i64, f_stride_channel: i64, f_stride_sample: i64, eps: f32, scale: f32, bias: f32, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const blocks_num = rowGrid(nrows, nchannels, nsamples);
    const args = .{ x, w, f, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample, f_stride_channel, f_stride_sample, eps, scale, bias };
    if (ncols < 1024) {
        ggml.cuda.kernels.launchPdl(comptime l2ClipKernel(ggml.cuda.common.warp_size, has_w, has_f), .{
            .grid = blocks_num,
            .block = .{ .x = ggml.cuda.common.warp_size },
            .shmem = 0,
            .stream = stream,
        }, args);
    } else {
        ggml.cuda.kernels.launchPdl(comptime l2ClipKernel(1024, has_w, has_f), .{
            .grid = blocks_num,
            .block = .{ .x = 1024 },
            .shmem = 32 * @sizeOf(f32),
            .stream = stream,
        }, args);
    }
}

/// Ports `ggml_cuda_op_l2_clip` (norm.cu:694 @1579b0254), new at v1.1.1 for
/// Inkling 2's fusion: `[MUL by w ->] L2_NORM -> SCALE [-> MUL by f]`, where
/// `w` broadcasts over the rows and `f` is one value per channel/sample.
///
/// Parameters:
/// - `ctx`: the backend context whose stream runs the kernel.
/// - `x`: the input, F32 with contiguous elements.
/// - `w`: the weight multiplied in before the norm, or null.
/// - `l2_norm`: the `L2_NORM` node, for its `eps`.
/// - `scale`: the `SCALE` node, for its scale and bias.
/// - `f`: the factor multiplied in after, or null.
/// - `dst`: the last fused node; contiguous, the shape of `x`.
///
/// Return: nothing.
pub fn opL2Clip(ctx: *ggml.cuda.common.Context, x: *const ggml.impl.ggml_c.ggml_tensor, w: ?*const ggml.impl.ggml_c.ggml_tensor, l2_norm: *const ggml.impl.ggml_c.ggml_tensor, scale: *const ggml.impl.ggml_c.ggml_tensor, f: ?*const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    ggml.impl.assert(x.type == ggml.impl.ggml_c.GGML_TYPE_F32 and dst.type == ggml.impl.ggml_c.GGML_TYPE_F32 and x.nb[0] == @sizeOf(f32), "x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float)");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(dst) and ggml.types.ggml_are_same_shape(x, dst), "ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst)");

    const ne0 = x.ne;
    const nb0 = x.nb;

    const ws1: i64 = if (w) |t| bcastStride(t, 1) else 0;
    const ws2: i64 = if (w) |t| bcastStride(t, 2) else 0;
    const ws3: i64 = if (w) |t| bcastStride(t, 3) else 0;
    const fs2: i64 = if (f) |t| bcastStride(t, 2) else 0;
    const fs3: i64 = if (f) |t| bcastStride(t, 3) else 0;

    const x_d: CPtr = x.data;
    const w_d: CPtr = if (w) |t| t.data else null;
    const f_d: CPtr = if (f) |t| t.data else null;
    const d_d: Ptr = dst.data;

    const eps = ggml.impl.getOpParamsF32(l2_norm, 0);
    const s = ggml.impl.getOpParamsF32(scale, 0);
    const b = ggml.impl.getOpParamsF32(scale, 1);

    const s01: i64 = @bitCast(nb0[1] / @sizeOf(f32));
    const s02: i64 = @bitCast(nb0[2] / @sizeOf(f32));
    const s03: i64 = @bitCast(nb0[3] / @sizeOf(f32));

    const stream = ctx.stream();

    if (w != null and f != null) {
        l2ClipF32Cuda(true, true, x_d, w_d, f_d, d_d, int(ne0[0]), int(ne0[1]), int(ne0[2]), int(ne0[3]), s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w != null) {
        l2ClipF32Cuda(true, false, x_d, w_d, f_d, d_d, int(ne0[0]), int(ne0[1]), int(ne0[2]), int(ne0[3]), s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f != null) {
        l2ClipF32Cuda(false, true, x_d, w_d, f_d, d_d, int(ne0[0]), int(ne0[1]), int(ne0[2]), int(ne0[3]), s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2ClipF32Cuda(false, false, x_d, w_d, f_d, d_d, int(ne0[0]), int(ne0[1]), int(ne0[2]), int(ne0[3]), s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

/// `ggml_cuda_op_l2_clip`'s `bcast_stride` lambda: a broadcast dimension
/// of `w` or `f` has a stride of 0; otherwise the stride in floats.
fn bcastStride(t: *const ggml.impl.ggml_c.ggml_tensor, dim: usize) i64 {
    return if (t.ne[dim] == 1) 0 else @bitCast(t.nb[dim] / @sizeOf(f32));
}

fn srcOf(t: *const ggml.impl.ggml_c.ggml_tensor, i: usize) *ggml.impl.ggml_c.ggml_tensor {
    return ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, t.src[i]);
}

/// The shared head of `ggml_cuda_op_norm`, `_rms_norm` and `_l2_norm`:
/// the type asserts, `eps`, and the strides in elements.
const RowArgs = struct {
    src0: *const ggml.impl.ggml_c.ggml_tensor,
    eps: f32,
    s01: i64,
    s02: i64,
    s03: i64,
};

fn rowArgs(dst: *const ggml.impl.ggml_c.ggml_tensor) RowArgs {
    const src0 = srcOf(dst, 0);

    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src0->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, " dst->type == GGML_TYPE_F32");

    const eps = ggml.impl.getOpParamsF32(dst, 0);
    ggml.impl.assert(eps >= 0.0, "eps >= 0.0f");

    const ts0 = ggml.types.ggml_type_size(src0.type);
    ggml.impl.assert(src0.nb[0] == ts0, "nb00 == ts0");
    return .{
        .src0 = src0,
        .eps = eps,
        .s01 = @intCast(src0.nb[1] / ts0),
        .s02 = @intCast(src0.nb[2] / ts0),
        .s03 = @intCast(src0.nb[3] / ts0),
    };
}

/// Ports `ggml_cuda_op_norm` (norm.cu:739 @1579b0254): `NORM`, with an
/// optional fused `MUL` by a weight and `ADD` of a bias written to the last
/// fused node.
///
/// Parameters:
/// - `ctx`: the backend context whose stream runs the kernel.
/// - `dst`: the `NORM` node.
/// - `mul`: the `MUL` node with `dst` as one operand, or null.
/// - `add`: the `ADD` node with `mul` as one operand, or null; only with `mul`.
///
/// Return: nothing.
pub fn opNorm(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor, mul: ?*ggml.impl.ggml_c.ggml_tensor, add: ?*ggml.impl.ggml_c.ggml_tensor) void {
    const dst_d: Ptr = (if (add) |t| t else if (mul) |t| t else dst).data;
    const stream = ctx.stream();
    const a = rowArgs(dst);
    const ne = a.src0.ne;
    if (mul) |m| {
        const weight = if (m.src[0] == dst) srcOf(m, 1) else srcOf(m, 0);
        if (add) |ad| {
            const bias = if (ad.src[0] == m) srcOf(ad, 1) else srcOf(ad, 0);
            normF32Cuda(true, true, a.src0.data, dst_d, int(ne[0]), int(ne[1]), int(ne[2]), int(ne[3]), a.s01, a.s02, a.s03, a.eps, stream, weight.data, bias.data);
        } else {
            normF32Cuda(true, false, a.src0.data, dst_d, int(ne[0]), int(ne[1]), int(ne[2]), int(ne[3]), a.s01, a.s02, a.s03, a.eps, stream, weight.data, rt(CPtr, null));
        }
    } else {
        normF32Cuda(false, false, a.src0.data, dst_d, int(ne[0]), int(ne[1]), int(ne[2]), int(ne[3]), a.s01, a.s02, a.s03, a.eps, stream, rt(CPtr, null), rt(CPtr, null));
    }
}

/// Ports `ggml_cuda_op_group_norm` (norm.cu:775 @1579b0254).
pub fn opGroupNorm(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = srcOf(dst, 0);
    const stream = ctx.stream();

    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src0->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, " dst->type == GGML_TYPE_F32");

    const num_groups: c_int = ggml.impl.getOpParamsI32(dst, 0);

    const eps = ggml.impl.getOpParamsF32(dst, 1);
    ggml.impl.assert(eps >= 0.0, "eps >= 0.0f");

    const group_size: c_int = int(src0.ne[0] * src0.ne[1] * @divTrunc(src0.ne[2] + num_groups - 1, num_groups));
    groupNormF32Cuda(src0.data, dst.data, int(num_groups * src0.ne[3]), eps, group_size, int(ggml.types.ggml_nelements(src0)), stream);
}

/// Ports `ggml_cuda_op_rms_norm` (norm.cu:794 @1579b0254): F32 or BF16,
/// `dst` of the type of `src0`.
pub fn opRmsNorm(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = srcOf(dst, 0);
    const stream = ctx.stream();

    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16, "src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16");
    ggml.impl.assert(dst.type == src0.type, " dst->type == src0->type");

    const eps = ggml.impl.getOpParamsF32(dst, 0);
    ggml.impl.assert(eps >= 0.0, "eps >= 0.0f");

    const ts0 = ggml.types.ggml_type_size(src0.type);
    ggml.impl.assert(src0.nb[0] == ts0, "nb00 == ts0");
    const s01: i64 = @intCast(src0.nb[1] / ts0);
    const s02: i64 = @intCast(src0.nb[2] / ts0);
    const s03: i64 = @intCast(src0.nb[3] / ts0);

    const ne = src0.ne;
    switch (rmsNormLaunchTyped(dst)) {
        inline else => |out| rmsNormF32Cuda(false, if (out == .bf16) ggml.cuda.kernels.bf16 else f32, src0, dst.data, int(ne[0]), int(ne[1]), int(ne[2]), int(ne[3]), s01, s02, s03, eps, stream, 1.0),
    }
}

/// Ports `ggml_cuda_op_rms_norm_scale_fused` (norm.cu:818 @1579b0254):
/// `RMS_NORM` followed by a bias-free `SCALE` of its result,
/// written straight to the `SCALE` node.
pub fn opRmsNormScaleFused(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor, scale_tensor: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = srcOf(dst, 0);
    const stream = ctx.stream();

    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src0->type == GGML_TYPE_F32");
    ggml.impl.assert(scale_tensor.type == ggml.impl.ggml_c.GGML_TYPE_F32, "scale_tensor->type == GGML_TYPE_F32");

    const eps = ggml.impl.getOpParamsF32(dst, 0);
    ggml.impl.assert(eps >= 0.0, "eps >= 0.0f");

    const scale = ggml.impl.getOpParamsF32(scale_tensor, 0);

    const ts0 = ggml.types.ggml_type_size(src0.type);
    ggml.impl.assert(src0.nb[0] == ts0, "nb00 == ts0");
    const s01: i64 = @intCast(src0.nb[1] / ts0);
    const s02: i64 = @intCast(src0.nb[2] / ts0);
    const s03: i64 = @intCast(src0.nb[3] / ts0);

    const ne = src0.ne;
    rmsNormF32Cuda(true, f32, src0, scale_tensor.data, int(ne[0]), int(ne[1]), int(ne[2]), int(ne[3]), s01, s02, s03, eps, stream, scale);
}

/// The other operand of a binary node one of whose sources is `t`; the
/// C's `if (op->src[0] == t) ... else if (op->src[1] == t) ... else
/// GGML_ASSERT(false)`.
fn otherSrc(op: *const ggml.impl.ggml_c.ggml_tensor, t: *const ggml.impl.ggml_c.ggml_tensor) *const ggml.impl.ggml_c.ggml_tensor {
    if (op.src[0] == t) return srcOf(op, 1);
    if (op.src[1] == t) return srcOf(op, 0);
    ggml.impl.assert(false, "false");
    unreachable;
}

/// Strides in elements and extents of a broadcast operand, as
/// `ggml_cuda_op_rms_norm_fused` computes them for `mul_src`.
const Bcast = struct {
    s01: i64,
    s02: i64,
    s03: i64,
    ncols: c_int,
    nrows: c_int,
    nchannels: c_int,
    nsamples: c_int,
};

fn bcastOf(t: *const ggml.impl.ggml_c.ggml_tensor, comptime which: []const u8) Bcast {
    const ts = ggml.types.ggml_type_size(t.type);
    ggml.impl.assert(t.nb[0] == ts, which ++ "_src->nb[0] == ts_" ++ which);
    return .{
        .s01 = @intCast(t.nb[1] / ts),
        .s02 = @intCast(t.nb[2] / ts),
        .s03 = @intCast(t.nb[3] / ts),
        .ncols = int(t.ne[0]),
        .nrows = int(t.ne[1]),
        .nchannels = int(t.ne[2]),
        .nsamples = int(t.ne[3]),
    };
}

/// Ports `ggml_cuda_op_rms_norm_fused` (norm.cu:844 @1579b0254): `RMS_NORM`
/// followed by a `MUL` with `dst` as one operand; F32 or BF16 rows, an F32
/// weight.
pub fn opRmsNormFused(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor, mul_tensor: *ggml.impl.ggml_c.ggml_tensor) void {
    const rms_norm_src = srcOf(dst, 0);
    const eps = ggml.impl.getOpParamsF32(dst, 0);

    const mul_src = otherSrc(mul_tensor, dst);
    const stream = ctx.stream();

    ggml.impl.assert(rms_norm_src.type == ggml.impl.ggml_c.GGML_TYPE_F32 or rms_norm_src.type == ggml.impl.ggml_c.GGML_TYPE_BF16, "rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16");
    ggml.impl.assert(dst.type == rms_norm_src.type, "dst->type == rms_norm_src->type");
    ggml.impl.assert(mul_tensor.type == rms_norm_src.type, "mul_tensor->type == rms_norm_src->type");
    ggml.impl.assert(mul_src.type == ggml.impl.ggml_c.GGML_TYPE_F32, "mul_src->type == GGML_TYPE_F32");
    ggml.impl.assert(eps >= 0.0, "eps >= 0.0f");

    const ne00 = rms_norm_src.ne[0];
    const ne01 = rms_norm_src.ne[1];
    const ne02 = rms_norm_src.ne[2];
    const ne03 = rms_norm_src.ne[3];

    const ts0 = ggml.types.ggml_type_size(rms_norm_src.type);
    ggml.impl.assert(rms_norm_src.nb[0] == ts0, "rms_norm_src->nb[0] == ts0");
    const s01: i64 = @intCast(rms_norm_src.nb[1] / ts0);
    const s02: i64 = @intCast(rms_norm_src.nb[2] / ts0);
    const s03: i64 = @intCast(rms_norm_src.nb[3] / ts0);

    const m = bcastOf(mul_src, "mul");

    switch (rmsNormLaunchTyped(mul_tensor)) {
        inline else => |out| rmsNormMulF32Cuda(
            if (out == .bf16) ggml.cuda.kernels.bf16 else f32,
            rms_norm_src,
            mul_src,
            null,
            mul_tensor.data,
            int(ne00),
            int(ne01),
            int(ne02),
            int(ne03),
            s01,
            s02,
            s03,
            m.s01,
            m.s02,
            m.s03,
            @bitCast(m.ncols),
            @bitCast(m.nrows),
            @bitCast(m.nchannels),
            @bitCast(m.nsamples),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            eps,
            stream,
        ),
    }
}

/// Ports `ggml_cuda_op_rms_norm_fused_add` (norm.cu:902 @1579b0254):
/// `RMS_NORM`, then `MUL`, then `ADD`; F32 or BF16 rows, an F32 weight, an
/// `ADD` operand F32 or of the rows' type.
pub fn opRmsNormFusedAdd(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor, mul_tensor: *ggml.impl.ggml_c.ggml_tensor, add_tensor: *ggml.impl.ggml_c.ggml_tensor) void {
    const rms_norm_src = srcOf(dst, 0);
    const eps = ggml.impl.getOpParamsF32(dst, 0);

    const mul_src = otherSrc(mul_tensor, dst);
    const add_src = otherSrc(add_tensor, mul_tensor);

    const stream = ctx.stream();

    ggml.impl.assert(rms_norm_src.type == ggml.impl.ggml_c.GGML_TYPE_F32 or rms_norm_src.type == ggml.impl.ggml_c.GGML_TYPE_BF16, "rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16");
    ggml.impl.assert(dst.type == rms_norm_src.type, "dst->type == rms_norm_src->type");
    ggml.impl.assert(mul_tensor.type == rms_norm_src.type, "mul_tensor->type == rms_norm_src->type");
    ggml.impl.assert(add_tensor.type == rms_norm_src.type, "add_tensor->type == rms_norm_src->type");
    ggml.impl.assert(mul_src.type == ggml.impl.ggml_c.GGML_TYPE_F32, "mul_src->type == GGML_TYPE_F32");
    ggml.impl.assert(add_src.type == ggml.impl.ggml_c.GGML_TYPE_F32 or add_src.type == rms_norm_src.type, "add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type");
    ggml.impl.assert(eps >= 0.0, "eps >= 0.0f");

    const ne00 = rms_norm_src.ne[0];
    const ne01 = rms_norm_src.ne[1];
    const ne02 = rms_norm_src.ne[2];
    const ne03 = rms_norm_src.ne[3];

    const ts0 = ggml.types.ggml_type_size(rms_norm_src.type);
    ggml.impl.assert(rms_norm_src.nb[0] == ts0, "rms_norm_src->nb[0] == ts0");
    const s01: i64 = @intCast(rms_norm_src.nb[1] / ts0);
    const s02: i64 = @intCast(rms_norm_src.nb[2] / ts0);
    const s03: i64 = @intCast(rms_norm_src.nb[3] / ts0);

    const m = bcastOf(mul_src, "mul");
    const a = bcastOf(add_src, "add");

    switch (rmsNormLaunchTyped(add_tensor)) {
        inline else => |out| rmsNormMulF32Cuda(
            if (out == .bf16) ggml.cuda.kernels.bf16 else f32,
            rms_norm_src,
            mul_src,
            add_src,
            add_tensor.data,
            int(ne00),
            int(ne01),
            int(ne02),
            int(ne03),
            s01,
            s02,
            s03,
            m.s01,
            m.s02,
            m.s03,
            @bitCast(m.ncols),
            @bitCast(m.nrows),
            @bitCast(m.nchannels),
            @bitCast(m.nsamples),
            a.s01,
            a.s02,
            a.s03,
            @bitCast(a.ncols),
            @bitCast(a.nrows),
            @bitCast(a.nchannels),
            @bitCast(a.nsamples),
            eps,
            stream,
        ),
    }
}

/// Ports `ggml_cuda_op_rms_norm_back` (norm.cu:986 @1579b0254).
pub fn opRmsNormBack(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const grad = srcOf(dst, 0); // gradients
    const src0f = srcOf(dst, 1); // src0 from forward pass

    const stream = ctx.stream();

    ggml.impl.assert(ggml.types.ggml_is_contiguous(grad), "ggml_is_contiguous(grad)");

    ggml.impl.assert(grad.type == ggml.impl.ggml_c.GGML_TYPE_F32, " grad->type == GGML_TYPE_F32");
    ggml.impl.assert(src0f.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src0f->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, "  dst->type == GGML_TYPE_F32");

    const ne00 = src0f.ne[0];
    const nrows = ggml.types.ggml_nrows(src0f);

    const eps = ggml.impl.getOpParamsF32(dst, 0);
    ggml.impl.assert(eps >= 0.0, "eps >= 0.0f");

    rmsNormBackF32Cuda(grad.data, src0f.data, dst.data, int(ne00), int(nrows), eps, stream);
}

/// Ports `ggml_cuda_op_l2_norm` (norm.cu:1012 @1579b0254).
pub fn opL2Norm(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const stream = ctx.stream();
    const a = rowArgs(dst);
    const ne = a.src0.ne;
    l2NormF32Cuda(a.src0.data, dst.data, int(ne[0]), int(ne[1]), int(ne[2]), int(ne[3]), a.s01, a.s02, a.s03, a.eps, stream);
}
