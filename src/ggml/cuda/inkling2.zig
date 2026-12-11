//! The fused op chains of the Inkling 2 graph: situ, the causal short conv,
//! the depth mix and the loop controller. `fusion.zig` matches the chains;
//! this file launches their kernels.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/inkling2.cu` and
//! `inkling2.cuh` at v1.1.1 (`1579b0254`): the host launchers. The kernels
//! (`situ_f32`, `short_conv_f32`, `depth_mix_f32`, `loop_ctrl_down_f32`,
//! `loop_ctrl_up_f32`) stay CUDA.

const ggml = @import("../module.zig");

/// Ports `GGML_CUDA_SHORT_CONV_MAX_K` (inkling2.cuh:8 @1579b0254): the
/// largest conv width the fused kernel handles.
pub const short_conv_max_k = 8;
/// Ports `GGML_CUDA_DEPTH_MIX_MAX_ROWS` (inkling2.cuh:9 @1579b0254): the
/// deepest stack the fused kernel handles.
pub const depth_mix_max_rows = 16;
/// Ports `GGML_CUDA_LOOP_CTRL_MAX_TOKENS` (inkling2.cuh:12 @1579b0254): the
/// most tokens the fused loop controller handles; larger batches use the
/// matrix multiplications.
pub const loop_ctrl_max_tokens = 8;

/// Ports `ggml_cuda_short_conv_args` (inkling2.cuh:21 @1579b0254). Passed to
/// the kernel by value, so its layout is the kernel's.
///
/// Causal short conv: x = [past; cur^T], y = conv(x, w) (+ input-dependent
/// taps per head), dst = s*(cur + y) + b (+ res). The K - 1 columns of x
/// that end at token Ts - 1 - slot are the conv state of slot, for the last
/// kw slots (kw = 1 without rollback). Each thread does `run` tokens of a
/// sequence in order; run == Ts lets dst be cur.
pub const ShortConvArgs = extern struct {
    /// [K - 1, C, S], strides in elements
    past: ?*const f32 = null,
    past_s1: i64 = 0,
    past_s2: i64 = 0,
    /// [C, Ts*S], contiguous
    cur: ?*const f32 = null,
    /// [K, C], contiguous
    w: ?*const f32 = null,
    /// [K*H, Ts*S] taps or null
    dyn: ?*const f32 = null,
    dyn_s1: i64 = 0,
    n_heads: c_int = 0,
    /// [C, Ts*S], contiguous, or null
    res: ?*const f32 = null,
    /// [C, Ts*S], contiguous
    dst: ?*f32 = null,
    /// [K - 1, slot, C, S], strides in elements
    state: ?*f32 = null,
    state_slot_s: i64 = 0,
    state_ch_s: i64 = 0,
    state_seq_s: i64 = 0,
    kw: c_int = 0,
    run: c_int = 0,
    C: c_int = 0,
    K: c_int = 0,
    Ts: c_int = 0,
    S: c_int = 0,
    scale: f32 = 0,
    bias: f32 = 0,
};

comptime {
    // Seven pointers, seven int64_t and eight ints and floats, the int after
    // dyn_s1 padded to 8: what the kernel reads by offset.
    if (@sizeOf(ShortConvArgs) != 144 or @offsetOf(ShortConvArgs, "n_heads") != 56 or @offsetOf(ShortConvArgs, "res") != 64 or
        @offsetOf(ShortConvArgs, "kw") != 112 or @offsetOf(ShortConvArgs, "scale") != 136)
    {
        @compileError("ggml_cuda_short_conv_args: a field is not where the kernel reads it");
    }
}

fn f32Stride(nb: usize) i64 {
    return @intCast(nb / @sizeOf(f32));
}

/// Ports `ggml_cuda_op_situ` (inkling2.cu:34 @1579b0254):
/// situ(g, u) = (s1*tanh(s0*g + b0) + b1)*sigmoid(g)*(s3*tanh(s2*u + b2) + b3),
/// with `s` and `b` of the four SCALE nodes.
pub fn opSitu(ctx: *ggml.cuda.common.Context, gate: *const ggml.impl.ggml_c.ggml_tensor, up: *const ggml.impl.ggml_c.ggml_tensor, s: *const [4]f32, b: *const [4]f32, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    ggml.impl.assert(gate.type == ggml.impl.ggml_c.GGML_TYPE_F32 and up.type == ggml.impl.ggml_c.GGML_TYPE_F32 and dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, "gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32");
    ggml.impl.assert(gate.nb[0] == @sizeOf(f32) and up.nb[0] == @sizeOf(f32) and ggml.types.ggml_is_contiguous(dst), "gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst)");
    ggml.impl.assert(ggml.types.ggml_are_same_shape(gate, up) and ggml.types.ggml_are_same_shape(gate, dst), "ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst)");

    const ne0 = gate.ne[0];
    const nrows = ggml.types.ggml_nrows(gate);

    const block_size = 256;
    const grid: ggml.cuda.kernels.Dim3 = .of(@divTrunc(ne0 + block_size - 1, block_size), @min(nrows, 65535), 1);

    ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("inkling2", "situ_f32"), .{ .grid = grid, .block = .{ .x = block_size }, .stream = ctx.stream() }, .{
        @as(?*const f32, @ptrCast(@alignCast(gate.data))), @as(?*const f32, @ptrCast(@alignCast(up.data))), @as(?*f32, @ptrCast(@alignCast(dst.data))), @as(c_int, @truncate(ne0)), @as(c_int, @truncate(gate.ne[1])), @as(c_int, @truncate(gate.ne[2])), nrows,
        f32Stride(gate.nb[1]),                             f32Stride(gate.nb[2]),                           f32Stride(gate.nb[3]),                      f32Stride(up.nb[1]),        f32Stride(up.nb[2]),               f32Stride(up.nb[3]),               s[0],
        b[0],                                              s[1],                                            b[1],                                       s[2],                       b[2],                              s[3],                              b[3],
    });
}

/// Ports `ggml_cuda_op_short_conv` (inkling2.cu:141 @1579b0254).
pub fn opShortConv(ctx: *ggml.cuda.common.Context, a: *const ShortConvArgs) void {
    ggml.impl.assert(a.K >= 2 and a.K <= short_conv_max_k, "a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K");

    const block_size = 128;
    const n_runs = @divTrunc(a.Ts + a.run - 1, a.run);
    const grid: ggml.cuda.kernels.Dim3 = .of(@divTrunc(a.C + block_size - 1, block_size), @min(a.S * n_runs, 65535), 1);

    const params: ggml.cuda.kernels.LaunchParams = .{ .grid = grid, .block = .{ .x = block_size }, .stream = ctx.stream() };
    if (a.dyn != null) {
        if (a.res != null) {
            ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("inkling2", "short_conv_f32<(bool)1, (bool)1>"), params, .{a.*});
        } else {
            ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("inkling2", "short_conv_f32<(bool)1, (bool)0>"), params, .{a.*});
        }
    } else {
        if (a.res != null) {
            ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("inkling2", "short_conv_f32<(bool)0, (bool)1>"), params, .{a.*});
        } else {
            ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("inkling2", "short_conv_f32<(bool)0, (bool)0>"), params, .{a.*});
        }
    }
}

/// Ports `ggml_cuda_op_depth_mix` (inkling2.cu:325 @1579b0254): states =
/// [stack; rms_norm(cur)], p = softmax(scale*(states . query)), dst = p .
/// states, written as [Q, n, T]. `norm_cur` false: cur is already normalized.
pub fn opDepthMix(ctx: *ggml.cuda.common.Context, stack: *const ggml.impl.ggml_c.ggml_tensor, cur: *const ggml.impl.ggml_c.ggml_tensor, norm_cur: bool, eps: f32, query: *const ggml.impl.ggml_c.ggml_tensor, scale: f32, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const n = cur.ne[0];
    const B = stack.ne[1];
    const T = stack.ne[2];
    const Q = query.ne[1];

    ggml.impl.assert(B >= 1 and B <= depth_mix_max_rows, "B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS");
    ggml.impl.assert(stack.nb[0] == @sizeOf(f32) and cur.nb[0] == @sizeOf(f32) and query.nb[0] == @sizeOf(f32), "stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float)");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(dst) and dst.ne[0] == Q and dst.ne[1] == n and dst.ne[2] == T, "ggml_is_contiguous(dst) && dst->ne[0] == Q && dst->ne[1] == n && dst->ne[2] == T");
    ggml.impl.assert(T <= 65535 and Q <= 65535, "T <= 65535 && Q <= 65535");

    const block_size = 192;
    const grid: ggml.cuda.kernels.Dim3 = .of(Q, T, 1);

    // 16 byte accesses: n, the row strides and the base addresses must be multiples of 4 floats
    const use_vec4 = @rem(n, 4) == 0 and (stack.nb[1] | stack.nb[2] | cur.nb[2] | query.nb[1]) % 16 == 0 and
        (@intFromPtr(stack.data) | @intFromPtr(cur.data) | @intFromPtr(query.data) | @intFromPtr(dst.data)) % 16 == 0;
    const kernel = if (use_vec4)
        ggml.cuda.kernels.get("inkling2", "depth_mix_f32<(int)192, (int)4>")
    else
        ggml.cuda.kernels.get("inkling2", "depth_mix_f32<(int)192, (int)1>");

    ggml.cuda.kernels.launchPdl(kernel, .{ .grid = grid, .block = .{ .x = block_size }, .stream = ctx.stream() }, .{
        @as(?*const f32, @ptrCast(@alignCast(stack.data))), @as(?*const f32, @ptrCast(@alignCast(cur.data))), @as(?*const f32, @ptrCast(@alignCast(query.data))), @as(?*f32, @ptrCast(@alignCast(dst.data))),
        @as(c_int, @truncate(n)),                           @as(c_int, @truncate(B)),                         @as(c_int, @truncate(Q)),                           f32Stride(stack.nb[1]),
        f32Stride(stack.nb[2]),                             f32Stride(cur.nb[2]),                             f32Stride(query.nb[1]),                             norm_cur,
        eps,                                                scale,
    });
}

/// Ports `ggml_cuda_op_loop_ctrl` (inkling2.cu:426 @1579b0254): gate =
/// w_down . [rms_norm(cur); rms_norm(msg)], dst = cur - tanh(w_forget .
/// gate)*cur + tanh(w_gain . gate)*msg.
pub fn opLoopCtrl(ctx: *ggml.cuda.common.Context, cur: *const ggml.impl.ggml_c.ggml_tensor, msg: *const ggml.impl.ggml_c.ggml_tensor, eps: f32, w_down: *const ggml.impl.ggml_c.ggml_tensor, w_gain: *const ggml.impl.ggml_c.ggml_tensor, w_forget: *const ggml.impl.ggml_c.ggml_tensor, gate: *ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const n = cur.ne[0];
    const T = cur.ne[1];
    const rank = w_down.ne[1];

    ggml.impl.assert(cur.nb[0] == @sizeOf(f32) and msg.nb[0] == @sizeOf(f32) and gate.nb[0] == @sizeOf(f32) and dst.nb[0] == @sizeOf(f32), "cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float)");
    ggml.impl.assert(w_down.ne[0] == 2 * n and w_gain.ne[0] == rank and w_forget.ne[0] == rank and w_gain.ne[1] == n and w_forget.ne[1] == n, "w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n");
    ggml.impl.assert(T <= loop_ctrl_max_tokens, "T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS");

    const stream = ctx.stream();

    {
        const block_size = 256;
        ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("inkling2", "loop_ctrl_down_f32<(int)256>"), .{ .grid = .of(rank, T, 1), .block = .{ .x = block_size }, .stream = stream }, .{
            @as(?*const f32, @ptrCast(@alignCast(cur.data))), @as(?*const f32, @ptrCast(@alignCast(msg.data))), @as(?*const f32, @ptrCast(@alignCast(w_down.data))), @as(?*f32, @ptrCast(@alignCast(gate.data))), @as(c_int, @truncate(n)),
            f32Stride(cur.nb[1]),                             f32Stride(msg.nb[1]),                             f32Stride(w_down.nb[1]),                             f32Stride(gate.nb[1]),                       eps,
        });
    }
    {
        const rows_per_block = 8;
        ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("inkling2", "loop_ctrl_up_f32"), .{ .grid = .of(@divTrunc(n + rows_per_block - 1, rows_per_block), T, 1), .block = .{ .x = ggml.cuda.common.warp_size, .y = rows_per_block }, .stream = stream }, .{
            @as(?*const f32, @ptrCast(@alignCast(cur.data))), @as(?*const f32, @ptrCast(@alignCast(msg.data))), @as(?*const f32, @ptrCast(@alignCast(gate.data))), @as(?*const f32, @ptrCast(@alignCast(w_gain.data))), @as(?*const f32, @ptrCast(@alignCast(w_forget.data))), @as(?*f32, @ptrCast(@alignCast(dst.data))),
            @as(c_int, @truncate(n)),                         @as(c_int, @truncate(rank)),                      f32Stride(cur.nb[1]),                              f32Stride(msg.nb[1]),                                f32Stride(gate.nb[1]),                                 f32Stride(w_gain.nb[1]),
            f32Stride(w_forget.nb[1]),                        f32Stride(dst.nb[1]),
        });
    }
}
