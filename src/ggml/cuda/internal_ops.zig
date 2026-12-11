//! Internal ops: `GGML_OP_CUSTOM` nodes without a function that name an op
//! this backend implements (see `ggml_custom_4d`).
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/internal-ops.cu` and
//! `internal-ops.cuh` at v1.1.1 (`1579b0254`). The kernel, `saxpy_f32`,
//! stays CUDA.

const std = @import("std");
const ggml = @import("../module.zig");

/// Ports `CUDA_SAXPY_BLOCK_SIZE` (internal-ops.cu:3 @1579b0254).
const saxpy_block_size = 256;

/// Ports `ggml_cuda_internal_saxpy_supported` (internal-ops.cu:14 @1579b0254).
fn saxpySupported(op: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const x = op.src[0] orelse return false;
    const y = op.src[1] orelse return false;

    return x.*.type == ggml.impl.ggml_c.GGML_TYPE_F32 and y.*.type == ggml.impl.ggml_c.GGML_TYPE_F32 and op.type == ggml.impl.ggml_c.GGML_TYPE_F32 and
        ggml.types.ggml_are_same_shape(x, op) and ggml.types.ggml_are_same_shape(y, op) and
        ggml.types.ggml_is_contiguous(x) and ggml.types.ggml_is_contiguous(y) and ggml.types.ggml_is_contiguous(op);
}

/// Ports `ggml_cuda_internal_saxpy` (internal-ops.cu:24 @1579b0254): dst =
/// a*x + y.
fn saxpy(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const x = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const y = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);

    const a: f32 = @bitCast(dst.op_params[ggml.impl.ggml_c.GGML_INTERNAL_OP_PARAMS]);

    const n = ggml.types.ggml_nelements(dst);
    const num_blocks = @divTrunc(n + saxpy_block_size - 1, saxpy_block_size);

    ggml.cuda.kernels.launch(ggml.cuda.kernels.get("internal-ops", "saxpy_f32"), .{ .grid = .of(num_blocks, 1, 1), .block = .{ .x = saxpy_block_size }, .stream = ctx.stream() }, .{
        @as(?*const f32, @ptrCast(@alignCast(x.data))), @as(?*const f32, @ptrCast(@alignCast(y.data))), @as(?*f32, @ptrCast(@alignCast(dst.data))), a, n,
    });
}

/// Ports `ggml_cuda_internal_op` (internal-ops.cu:38 @1579b0254).
const InternalOp = struct {
    id: [:0]const u8,
    supported: *const fn (op: *const ggml.impl.ggml_c.ggml_tensor) bool,
    forward: *const fn (ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void,
};

/// Ports `ggml_cuda_internal_ops` (internal-ops.cu:44 @1579b0254).
const internal_ops = [_]InternalOp{
    .{ .id = "ggml_internal_saxpy", .supported = saxpySupported, .forward = saxpy },
};

/// Ports `ggml_cuda_internal_op_find` (internal-ops.cu:48 @1579b0254).
fn find(op: *const ggml.impl.ggml_c.ggml_tensor) ?*const InternalOp {
    const id = ggml.impl.internalOpId(op) orelse return null;
    for (&internal_ops) |*iop| {
        if (std.mem.eql(u8, iop.id, std.mem.sliceTo(id, 0))) return iop;
    }
    return null;
}

/// Ports `ggml_cuda_internal_op_supported` (internal-ops.cu:61 @1579b0254).
pub fn supported(op: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const iop = find(op) orelse return false;
    return iop.supported(op);
}

/// Ports `ggml_cuda_op_internal` (internal-ops.cu:66 @1579b0254): false if
/// the node is not an internal op of this backend.
pub fn opInternal(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) bool {
    const iop = find(dst) orelse return false;
    iop.forward(ctx, dst);
    return true;
}
