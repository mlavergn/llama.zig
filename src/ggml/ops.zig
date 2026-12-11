//! Graph-building operations: the functions that add a node to a graph.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml.c` (v1.1.1, `1579b0254`), the section
//! beginning at line 2051. Each function names the C function it replaces and
//! the line it began at.
//!
//! # These do not compute anything
//!
//! Every function here allocates a result tensor, records an op and its
//! sources, and returns. No arithmetic happens: the backends do that later,
//! when the graph is evaluated. So what matters is the shape of the result, the
//! contents of `op_params`, and the assertions -- those assertions are ggml's
//! only type checking, and a wrong one shows up as a wrong answer rather than
//! a crash.
//!
//! # Shared shapes
//!
//! The C repeats a handful of patterns across two hundred functions, each
//! spelled out longhand with an `_impl` helper and thin `x`/`x_inplace`
//! wrappers. Those patterns are factored into `dupOrView`, `unaryOp`, and
//! `binaryOp` here. The wrappers remain, because they are the C ABI.

const std = @import("std");
const mod = @import("module.zig");

// -----------------------------------------------------------------------------
// Shared shapes

/// The `inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a)` that
/// opens almost every op in the C.
///
/// An in-place op writes over its input, so the result is a view of it rather
/// than fresh storage. Only ops listed in `ggml_op_can_inplace` may do this.
inline fn dupOrView(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    return if (inplace)
        mod.context.ggml_view_tensor(ctx, a)
    else
        mod.context.ggml_dup_tensor(ctx, a);
}

/// One input, same shape out.
inline fn unaryOp(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, op: mod.impl.ggml_c.enum_ggml_op, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    const result = dupOrView(ctx, a, inplace);
    result.op = op;
    result.src[0] = a;
    return result;
}

/// Two inputs, shape of the first out, with `b` broadcastable over `a`.
inline fn binaryOp(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, op: mod.impl.ggml_c.enum_ggml_op, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_can_repeat(b, a), "ggml_can_repeat(b, a)");
    const result = dupOrView(ctx, a, inplace);
    result.op = op;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

// -----------------------------------------------------------------------------
// ggml_dup

/// Ports `ggml_dup` (ggml.c:2091 @1579b0254).
pub fn ggml_dup(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_DUP, false);
}

/// Ports `ggml_dup_inplace` (ggml.c:2097 @1579b0254).
pub fn ggml_dup_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_DUP, true);
}

// -----------------------------------------------------------------------------
// ggml_add

/// Ports `ggml_add` (ggml.c:2121 @1579b0254).
pub fn ggml_add(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_ADD, false);
}

/// Ports `ggml_add_inplace` (ggml.c:2128 @1579b0254).
pub fn ggml_add_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_ADD, true);
}

/// Ports `ggml_add_cast` (ggml.c:2160 @1579b0254).
///
/// Adds and changes type in one node, so a quantized weight can accumulate
/// into a wider gradient without a separate cast. Only quantized, f16, and
/// bf16 inputs are supported, which is what the backends implement.
pub fn ggml_add_cast(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, t: mod.impl.ggml_c.enum_ggml_type) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    // The C notes this constraint is stricter than it needs to be.
    mod.impl.assert(mod.types.canRepeatRows(b, a), "ggml_can_repeat_rows(b, a)");
    mod.impl.assert(
        mod.types.ggml_is_quantized(a.type) or a.type == mod.impl.ggml_c.GGML_TYPE_F16 or a.type == mod.impl.ggml_c.GGML_TYPE_BF16,
        "ggml_is_quantized(a->type) || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16",
    );

    const result = mod.context.ggml_new_tensor(ctx, t, mod.impl.ggml_c.GGML_MAX_DIMS, &a.ne);
    result.op = mod.impl.ggml_c.GGML_OP_ADD;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_add_id` (ggml.c:2168 @1579b0254).
///
/// Adds a row of `b` selected per position by `ids`, which is how mixture-of-
/// experts biases are applied without materialising the full bias tensor.
pub fn ggml_add_id(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, ids: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[0] == b.ne[0], "a->ne[0] == b->ne[0]");
    mod.impl.assert(a.ne[1] == ids.ne[0], "a->ne[1] == ids->ne[0]");
    mod.impl.assert(a.ne[2] == ids.ne[1], "a->ne[2] == ids->ne[1]");
    mod.impl.assert(ids.type == mod.impl.ggml_c.GGML_TYPE_I32, "ids->type == GGML_TYPE_I32");

    const result = mod.context.ggml_dup_tensor(ctx, a);
    result.op = mod.impl.ggml_c.GGML_OP_ADD_ID;
    result.src[0] = a;
    result.src[1] = b;
    result.src[2] = ids;
    return result;
}

// -----------------------------------------------------------------------------
// ggml_acc

/// Ports `ggml_acc_impl` (ggml.c:2191 @1579b0254).
///
/// Accumulates `b` into a strided window of `a`. The strides and offset go
/// into `op_params` as i32, which is what the C writes even though the
/// arguments are `size_t`; the offset is asserted below 2^30 first, so a
/// negative offset passed through `size_t` aborts instead of wrapping into an
/// out-of-bounds write.
pub fn accImpl(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    nb1: usize,
    nb2: usize,
    nb3: usize,
    offset: usize,
    inplace: bool,
) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_nelements(b) <= mod.types.ggml_nelements(a), "ggml_nelements(b) <= ggml_nelements(a)");
    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");
    mod.impl.assert(a.type == mod.impl.ggml_c.GGML_TYPE_F32, "a->type == GGML_TYPE_F32");
    mod.impl.assert(b.type == mod.impl.ggml_c.GGML_TYPE_F32, "b->type == GGML_TYPE_F32");

    const result = dupOrView(ctx, a, inplace);

    mod.impl.assert(offset < @as(usize, 1 << 30), "offset < (size_t)(1 << 30)");
    const params = [_]i32{
        @intCast(nb1),         @intCast(nb2), @intCast(nb3), @intCast(offset),
        if (inplace) 1 else 0,
    };
    mod.impl.setOpParamsValue(result, params);

    result.op = mod.impl.ggml_c.GGML_OP_ACC;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_acc` (ggml.c:2218 @1579b0254).
pub fn ggml_acc(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, nb1: usize, nb2: usize, nb3: usize, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return accImpl(ctx, a, b, nb1, nb2, nb3, offset, false);
}

/// Ports `ggml_acc_inplace` (ggml.c:2229 @1579b0254).
pub fn ggml_acc_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, nb1: usize, nb2: usize, nb3: usize, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return accImpl(ctx, a, b, nb1, nb2, nb3, offset, true);
}

// -----------------------------------------------------------------------------
// Elementwise binaries

/// Ports `ggml_add_impl` (ggml.c:2105 @1579b0254) and `ggml_sub_impl` (ggml.c:2242 @1579b0254).
///
/// The C keeps these as separate static helpers; both are `binaryOp` with a
/// different op, and the wrappers above already go through it. They exist
/// under their own names because the autodiff pass in `graph.zig` calls them
/// with a computed `inplace`, which no exported wrapper offers.
pub fn addImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_ADD, inplace);
}

/// Ports `ggml_sub_impl` (ggml.c:2242 @1579b0254). See `addImpl`.
pub fn subImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_SUB, inplace);
}

/// Ports `ggml_sub` (ggml.c:2258 @1579b0254).
pub fn ggml_sub(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_SUB, false);
}

/// Ports `ggml_sub_inplace` (ggml.c:2265 @1579b0254).
pub fn ggml_sub_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_SUB, true);
}

/// Ports `ggml_mul` (ggml.c:2290 @1579b0254).
pub fn ggml_mul(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_MUL, false);
}

/// Ports `ggml_mul_inplace` (ggml.c:2297 @1579b0254).
pub fn ggml_mul_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_MUL, true);
}

/// Ports `ggml_div` (ggml.c:2322 @1579b0254).
pub fn ggml_div(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_DIV, false);
}

/// Ports `ggml_div_inplace` (ggml.c:2329 @1579b0254).
pub fn ggml_div_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return binaryOp(ctx, a, b, mod.impl.ggml_c.GGML_OP_DIV, true);
}

// -----------------------------------------------------------------------------
// Elementwise unaries with their own op codes
//
// These predate `GGML_OP_UNARY` and keep dedicated op codes, unlike the
// activations further down which share one.

/// Ports `ggml_sqr` (ggml.c:2350 @1579b0254).
pub fn ggml_sqr(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_SQR, false);
}

/// Ports `ggml_sqr_inplace` (ggml.c:2356 @1579b0254).
pub fn ggml_sqr_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_SQR, true);
}

/// Ports `ggml_sqrt` (ggml.c:2376 @1579b0254).
pub fn ggml_sqrt(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_SQRT, false);
}

/// Ports `ggml_sqrt_inplace` (ggml.c:2382 @1579b0254).
pub fn ggml_sqrt_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_SQRT, true);
}

/// Ports `ggml_log` (ggml.c:2402 @1579b0254).
pub fn ggml_log(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_LOG, false);
}

/// Ports `ggml_log_inplace` (ggml.c:2408 @1579b0254).
pub fn ggml_log_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_LOG, true);
}

/// Ports `ggml_sin` (ggml.c:2452 @1579b0254).
pub fn ggml_sin(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_SIN, false);
}

/// Ports `ggml_sin_inplace` (ggml.c:2458 @1579b0254).
pub fn ggml_sin_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_SIN, true);
}

/// Ports `ggml_cos` (ggml.c:2478 @1579b0254).
pub fn ggml_cos(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_COS, false);
}

/// Ports `ggml_cos_inplace` (ggml.c:2484 @1579b0254).
pub fn ggml_cos_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryOp(ctx, a, mod.impl.ggml_c.GGML_OP_COS, true);
}

// -----------------------------------------------------------------------------
// Reductions

/// Ports `ggml_sum` (ggml.c:2492 @1579b0254).
///
/// Collapses every dimension to a single element, keeping the input's type.
pub fn ggml_sum(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_new_tensor_1d(ctx, a.type, 1);
    result.op = mod.impl.ggml_c.GGML_OP_SUM;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_sum_rows` (ggml.c:2505 @1579b0254).
///
/// Collapses only dimension 0, so a matrix becomes a column.
pub fn ggml_sum_rows(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    var ne = [_]i64{ 1, 1, 1, 1 };
    for (1..mod.impl.ggml_c.GGML_MAX_DIMS) |i| ne[i] = a.ne[i];

    const result = mod.context.ggml_new_tensor(ctx, a.type, mod.impl.ggml_c.GGML_MAX_DIMS, &ne);
    result.op = mod.impl.ggml_c.GGML_OP_SUM_ROWS;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_cumsum` (ggml.c:2523 @1579b0254).
pub fn ggml_cumsum(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.type == mod.impl.ggml_c.GGML_TYPE_F32, "a->type == GGML_TYPE_F32");
    const result = mod.context.ggml_dup_tensor(ctx, a);
    result.op = mod.impl.ggml_c.GGML_OP_CUMSUM;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_mean` (ggml.c:2538 @1579b0254).
///
/// Always f32 out, whatever went in, because the division needs a float.
pub fn ggml_mean(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{ 1, a.ne[1], a.ne[2], a.ne[3] };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
    result.op = mod.impl.ggml_c.GGML_OP_MEAN;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_argmax` (ggml.c:2552 @1579b0254).
///
/// Index of the largest element in each row, so the result is i32 and one
/// element per row.
pub fn ggml_argmax(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_matrix(a), "ggml_is_matrix(a)");
    mod.impl.assert(a.ne[0] <= std.math.maxInt(i32), "a->ne[0] <= INT32_MAX");

    const result = mod.context.ggml_new_tensor_1d(ctx, mod.impl.ggml_c.GGML_TYPE_I32, a.ne[1]);
    result.op = mod.impl.ggml_c.GGML_OP_ARGMAX;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_count_equal` (ggml.c:2568 @1579b0254).
///
/// i64 out, because the count can exceed what i32 holds for a large tensor.
pub fn ggml_count_equal(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_are_same_shape(a, b), "ggml_are_same_shape(a, b)");

    const result = mod.context.ggml_new_tensor_1d(ctx, mod.impl.ggml_c.GGML_TYPE_I64, 1);
    result.op = mod.impl.ggml_c.GGML_OP_COUNT_EQUAL;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

// -----------------------------------------------------------------------------
// Broadcasting and concatenation

/// Ports `ggml_repeat` (ggml.c:2585 @1579b0254).
///
/// Tiles `a` up to `b`'s shape. `b` supplies only the shape; it is not a source
/// of the node, so it does not create a graph dependency.
pub fn ggml_repeat(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_can_repeat(a, b), "ggml_can_repeat(a, b)");

    const result = mod.context.ggml_new_tensor(ctx, a.type, mod.impl.ggml_c.GGML_MAX_DIMS, &b.ne);
    result.op = mod.impl.ggml_c.GGML_OP_REPEAT;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_repeat_4d` (ggml.c:2599 @1579b0254).
///
/// Same as `ggml_repeat` with the target shape given directly. The check is
/// spelled out rather than reusing `ggml_can_repeat`, since there is no tensor
/// to compare against.
pub fn ggml_repeat_4d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const can_repeat = mod.types.ggml_is_empty(a) or
        (@rem(ne0, a.ne[0]) == 0 and
            @rem(ne1, a.ne[1]) == 0 and
            @rem(ne2, a.ne[2]) == 0 and
            @rem(ne3, a.ne[3]) == 0);
    mod.impl.assert(can_repeat, "can_repeat");

    const result = mod.context.ggml_new_tensor_4d(ctx, a.type, ne0, ne1, ne2, ne3);
    result.op = mod.impl.ggml_c.GGML_OP_REPEAT;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_repeat_back` (ggml.c:2621 @1579b0254).
///
/// The gradient of `ggml_repeat`: sums the tiles back down.
pub fn ggml_repeat_back(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_can_repeat(b, a), "ggml_can_repeat(b, a)");

    const result = mod.context.ggml_new_tensor(ctx, a.type, mod.impl.ggml_c.GGML_MAX_DIMS, &b.ne);
    result.op = mod.impl.ggml_c.GGML_OP_REPEAT_BACK;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_concat` (ggml.c:2637 @1579b0254).
///
/// Joins along `dim`; every other dimension must match exactly.
pub fn ggml_concat(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, dim: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(dim >= 0 and dim < mod.impl.ggml_c.GGML_MAX_DIMS, "dim >= 0 && dim < GGML_MAX_DIMS");
    mod.impl.assert(a.type == b.type, "a->type == b->type");

    var ne: [mod.impl.ggml_c.GGML_MAX_DIMS]i64 = undefined;
    for (0..mod.impl.ggml_c.GGML_MAX_DIMS) |d| {
        if (d == @as(usize, @intCast(dim))) {
            ne[d] = a.ne[d] + b.ne[d];
            continue;
        }
        mod.impl.assert(a.ne[d] == b.ne[d], "a->ne[d] == b->ne[d]");
        ne[d] = a.ne[d];
    }

    const result = mod.context.ggml_new_tensor(ctx, a.type, mod.impl.ggml_c.GGML_MAX_DIMS, &ne);
    mod.impl.setOpParamsI32(result, 0, dim);

    result.op = mod.impl.ggml_c.GGML_OP_CONCAT;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

// -----------------------------------------------------------------------------
// Unit Tests

/// A context over a caller-owned buffer, so tests avoid the Mach allocator.
fn testContext(buf: []u8) mod.context.Context {
    return .{
        .mem_size = buf.len,
        .mem_buffer = buf.ptr,
        .mem_buffer_owned = false,
        .no_alloc = true, // shapes only; these ops never touch data
        .n_objects = 0,
        .objects_begin = null,
        .objects_end = null,
    };
}

test "elementwise ops keep the shape of their first input" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);
    const b = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    inline for (.{
        .{ ggml_add, mod.impl.ggml_c.GGML_OP_ADD },
        .{ ggml_sub, mod.impl.ggml_c.GGML_OP_SUB },
        .{ ggml_mul, mod.impl.ggml_c.GGML_OP_MUL },
        .{ ggml_div, mod.impl.ggml_c.GGML_OP_DIV },
    }) |case| {
        const r = case[0](&ctx, a, b);
        try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, case[1]), r.op);
        try std.testing.expect(mod.types.ggml_are_same_shape(r, a));
        try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, a), r.src[0]);
        try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, b), r.src[1]);
    }
}

test "in-place ops return a view of their input" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);
    const b = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    const out_of_place = ggml_add(&ctx, a, b);
    try std.testing.expect(!mod.types.ggml_is_view(out_of_place));

    const in_place = ggml_add_inplace(&ctx, a, b);
    try std.testing.expect(mod.types.ggml_is_view(in_place));
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, a), in_place.view_src);
}

test "broadcasting is allowed only when shapes tile" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);
    const row = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 1);
    // A single row tiles over four rows, so this is a legal add.
    const r = ggml_add(&ctx, a, row);
    try std.testing.expect(mod.types.ggml_are_same_shape(r, a));

    // 3 does not divide 8, so ggml_can_repeat rejects it.
    const bad = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 3, 4);
    try std.testing.expect(!mod.types.ggml_can_repeat(bad, a));
}

test "reductions collapse the dimensions they claim to" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4, 2);

    const sum = ggml_sum(&ctx, a);
    try std.testing.expectEqual(@as(i64, 1), mod.types.ggml_nelements(sum));

    const rows = ggml_sum_rows(&ctx, a);
    try std.testing.expectEqual(@as(i64, 1), rows.ne[0]);
    try std.testing.expectEqual(@as(i64, 4), rows.ne[1]);
    try std.testing.expectEqual(@as(i64, 2), rows.ne[2]);

    const mean = ggml_mean(&ctx, a);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_F32), mean.type);
    try std.testing.expectEqual(@as(i64, 1), mean.ne[0]);

    // argmax needs a matrix and reports one i32 index per row.
    const m = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);
    const am = ggml_argmax(&ctx, m);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_I32), am.type);
    try std.testing.expectEqual(@as(i64, 4), am.ne[0]);

    // count_equal is i64, because the count can exceed i32.
    const ce = ggml_count_equal(&ctx, m, m);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_I64), ce.type);
}

test "concat extends only the chosen dimension" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4, 2);
    const b = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4, 3);

    const r = ggml_concat(&ctx, a, b, 2);
    try std.testing.expectEqual(@as(i64, 8), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 4), r.ne[1]);
    try std.testing.expectEqual(@as(i64, 5), r.ne[2]);
    // The chosen dimension is recorded for the backend to read back.
    try std.testing.expectEqual(@as(i32, 2), mod.impl.getOpParamsI32(r, 0));
}

test "repeat_4d accepts only whole-number tilings" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, 2);
    const r = ggml_repeat_4d(&ctx, a, 8, 4, 1, 1);
    try std.testing.expectEqual(@as(i64, 8), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 4), r.ne[1]);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_REPEAT), r.op);
    // The shape source is not a graph dependency.
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, a), r.src[0]);
    try std.testing.expect(r.src[1] == null);
}

test "acc records its strides and offset in op_params" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);
    const b = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8);

    const r = ggml_acc(&ctx, a, b, 32, 64, 96, 16);
    try std.testing.expectEqual(@as(i32, 32), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(i32, 64), mod.impl.getOpParamsI32(r, 1));
    try std.testing.expectEqual(@as(i32, 96), mod.impl.getOpParamsI32(r, 2));
    try std.testing.expectEqual(@as(i32, 16), mod.impl.getOpParamsI32(r, 3));
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(r, 4));

    const ri = ggml_acc_inplace(&ctx, a, b, 32, 64, 96, 16);
    try std.testing.expectEqual(@as(i32, 1), mod.impl.getOpParamsI32(ri, 4));
}

// -----------------------------------------------------------------------------
// Unary activations
//
// These share one op code, `GGML_OP_UNARY`, with the specific activation in
// `op_params[0]`. The C writes out forty near-identical wrappers; here the
// bodies are generated from a table and exported under the C names, so the
// mapping from symbol to activation is stated once and cannot drift.

/// Ports `ggml_unary_impl` (ggml.c:6150 @1579b0254).
fn unaryActivation(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, op: mod.impl.ggml_c.enum_ggml_unary_op, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_contiguous_rows(a), "ggml_is_contiguous_rows(a)");

    const result = dupOrView(ctx, a, inplace);
    mod.impl.setOpParamsI32(result, 0, @intCast(op));

    result.op = mod.impl.ggml_c.GGML_OP_UNARY;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_unary` (ggml.c:6167 @1579b0254).
pub fn ggml_unary(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, op: mod.impl.ggml_c.enum_ggml_unary_op) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryActivation(ctx, a, op, false);
}

/// Ports `ggml_unary_inplace` (ggml.c:6174 @1579b0254).
pub fn ggml_unary_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, op: mod.impl.ggml_c.enum_ggml_unary_op) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return unaryActivation(ctx, a, op, true);
}

/// Builds one activation wrapper. `op` and `inplace` are comptime, so each
/// instantiation is the same single tail call the C wrapper compiles to.
pub fn activationWrapper(
    comptime op: mod.impl.ggml_c.enum_ggml_unary_op,
    comptime inplace: bool,
) fn (*mod.context.Context, *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return struct {
        fn f(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
            return unaryActivation(ctx, a, op, inplace);
        }
    }.f;
}

/// The activation wrappers ggml exports, each naming its `GGML_UNARY_OP_*`.
///
/// Taken from ggml.c lines 2650-2900. Note `hardswish` and `hardsigmoid` have
/// no in-place form there, and so have none here.
pub const activations = .{
    .{ "ggml_abs", mod.impl.ggml_c.GGML_UNARY_OP_ABS, false },
    .{ "ggml_abs_inplace", mod.impl.ggml_c.GGML_UNARY_OP_ABS, true },
    .{ "ggml_sgn", mod.impl.ggml_c.GGML_UNARY_OP_SGN, false },
    .{ "ggml_sgn_inplace", mod.impl.ggml_c.GGML_UNARY_OP_SGN, true },
    .{ "ggml_neg", mod.impl.ggml_c.GGML_UNARY_OP_NEG, false },
    .{ "ggml_neg_inplace", mod.impl.ggml_c.GGML_UNARY_OP_NEG, true },
    .{ "ggml_step", mod.impl.ggml_c.GGML_UNARY_OP_STEP, false },
    .{ "ggml_step_inplace", mod.impl.ggml_c.GGML_UNARY_OP_STEP, true },
    .{ "ggml_tanh", mod.impl.ggml_c.GGML_UNARY_OP_TANH, false },
    .{ "ggml_tanh_inplace", mod.impl.ggml_c.GGML_UNARY_OP_TANH, true },
    .{ "ggml_elu", mod.impl.ggml_c.GGML_UNARY_OP_ELU, false },
    .{ "ggml_elu_inplace", mod.impl.ggml_c.GGML_UNARY_OP_ELU, true },
    .{ "ggml_relu", mod.impl.ggml_c.GGML_UNARY_OP_RELU, false },
    .{ "ggml_relu_inplace", mod.impl.ggml_c.GGML_UNARY_OP_RELU, true },
    .{ "ggml_sigmoid", mod.impl.ggml_c.GGML_UNARY_OP_SIGMOID, false },
    .{ "ggml_sigmoid_inplace", mod.impl.ggml_c.GGML_UNARY_OP_SIGMOID, true },
    .{ "ggml_gelu", mod.impl.ggml_c.GGML_UNARY_OP_GELU, false },
    .{ "ggml_gelu_inplace", mod.impl.ggml_c.GGML_UNARY_OP_GELU, true },
    .{ "ggml_gelu_erf", mod.impl.ggml_c.GGML_UNARY_OP_GELU_ERF, false },
    .{ "ggml_gelu_erf_inplace", mod.impl.ggml_c.GGML_UNARY_OP_GELU_ERF, true },
    .{ "ggml_gelu_quick", mod.impl.ggml_c.GGML_UNARY_OP_GELU_QUICK, false },
    .{ "ggml_gelu_quick_inplace", mod.impl.ggml_c.GGML_UNARY_OP_GELU_QUICK, true },
    .{ "ggml_silu", mod.impl.ggml_c.GGML_UNARY_OP_SILU, false },
    .{ "ggml_silu_inplace", mod.impl.ggml_c.GGML_UNARY_OP_SILU, true },
    .{ "ggml_hardswish", mod.impl.ggml_c.GGML_UNARY_OP_HARDSWISH, false },
    .{ "ggml_hardsigmoid", mod.impl.ggml_c.GGML_UNARY_OP_HARDSIGMOID, false },
    .{ "ggml_exp", mod.impl.ggml_c.GGML_UNARY_OP_EXP, false },
    .{ "ggml_exp_inplace", mod.impl.ggml_c.GGML_UNARY_OP_EXP, true },
    .{ "ggml_expm1", mod.impl.ggml_c.GGML_UNARY_OP_EXPM1, false },
    .{ "ggml_expm1_inplace", mod.impl.ggml_c.GGML_UNARY_OP_EXPM1, true },
    .{ "ggml_softplus", mod.impl.ggml_c.GGML_UNARY_OP_SOFTPLUS, false },
    .{ "ggml_softplus_inplace", mod.impl.ggml_c.GGML_UNARY_OP_SOFTPLUS, true },
    .{ "ggml_floor", mod.impl.ggml_c.GGML_UNARY_OP_FLOOR, false },
    .{ "ggml_floor_inplace", mod.impl.ggml_c.GGML_UNARY_OP_FLOOR, true },
    .{ "ggml_ceil", mod.impl.ggml_c.GGML_UNARY_OP_CEIL, false },
    .{ "ggml_ceil_inplace", mod.impl.ggml_c.GGML_UNARY_OP_CEIL, true },
    .{ "ggml_round", mod.impl.ggml_c.GGML_UNARY_OP_ROUND, false },
    .{ "ggml_round_inplace", mod.impl.ggml_c.GGML_UNARY_OP_ROUND, true },
    .{ "ggml_trunc", mod.impl.ggml_c.GGML_UNARY_OP_TRUNC, false },
    .{ "ggml_trunc_inplace", mod.impl.ggml_c.GGML_UNARY_OP_TRUNC, true },
};

/// Named handles on the generated wrappers above, for callers inside Zig.
///
/// The exports are produced in a loop, so each exists as a symbol but not as a
/// declaration -- there is no `ops.ggml_neg` to call. The autodiff pass in
/// `graph.zig` needs exactly these six by name.
///
/// They are namespaced rather than declared as `ggml_neg` and friends because
/// the tests below deliberately reach the same functions through `extern`
/// declarations, so that a mis-wired entry in the `activations` table is
/// caught. A Zig binding under the C's own name would collide with that, and
/// resolving the collision the other way would weaken the test into re-
/// deriving the mapping from the table it is checking.
pub const unary = struct {
    pub const neg = activationWrapper(mod.impl.ggml_c.GGML_UNARY_OP_NEG, false);
    pub const sgn = activationWrapper(mod.impl.ggml_c.GGML_UNARY_OP_SGN, false);
    pub const step = activationWrapper(mod.impl.ggml_c.GGML_UNARY_OP_STEP, false);
    pub const silu = activationWrapper(mod.impl.ggml_c.GGML_UNARY_OP_SILU, false);
    pub const exp = activationWrapper(mod.impl.ggml_c.GGML_UNARY_OP_EXP, false);
    pub const sigmoid = activationWrapper(mod.impl.ggml_c.GGML_UNARY_OP_SIGMOID, false);
};

/// Ports `ggml_xielu` (ggml.c:2853 @1579b0254).
///
/// The only activation with parameters of its own. `alpha_n` and `alpha_p`
/// arrive raw and are passed through softplus here, at graph-build time, so
/// the backend reads values it can use directly.
pub fn ggml_xielu(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, alpha_n: f32, alpha_p: f32, beta: f32, eps: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_dup_tensor(ctx, a);

    mod.impl.setOpParamsI32(result, 0, @intCast(mod.impl.ggml_c.GGML_UNARY_OP_XIELU));
    mod.impl.setOpParamsF32(result, 1, beta + mod.impl.softplus(alpha_n));
    mod.impl.setOpParamsF32(result, 2, mod.impl.softplus(alpha_p));
    mod.impl.setOpParamsF32(result, 3, beta);
    mod.impl.setOpParamsF32(result, 4, eps);

    result.op = mod.impl.ggml_c.GGML_OP_UNARY;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_silu_back` (ggml.c:2876 @1579b0254).
pub fn ggml_silu_back(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_dup_tensor(ctx, a);
    result.op = mod.impl.ggml_c.GGML_OP_SILU_BACK;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_sigmoid_back` (ggml.c:2891 @1579b0254).
///
/// The gradient of a sigmoid: `a` is the incoming gradient dy, `b` the
/// sigmoid's input x.
///
/// Parameters:
/// - `ctx`: the context the result is allocated in.
/// - `a`: dy.
/// - `b`: x.
///
/// Return: a new tensor shaped like `a`, owned by `ctx`.
pub fn ggml_sigmoid_back(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_dup_tensor(ctx, a);
    result.op = mod.impl.ggml_c.GGML_OP_SIGMOID_BACK;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

// -----------------------------------------------------------------------------
// Gated linear units
//
// A GLU splits its input in half along dimension 0, gates one half by the
// other, and so halves that dimension. The `_split` forms take the two halves
// as separate tensors instead, in which case the shape is unchanged.

/// Ports `ggml_glu_impl` (ggml.c:2936 @1579b0254).
fn gluImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: ?*mod.impl.ggml_c.ggml_tensor, op: mod.impl.ggml_c.enum_ggml_glu_op, swapped: bool) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_contiguous_1(a), "ggml_is_contiguous_1(a)");

    if (b) |bt| {
        mod.impl.assert(mod.types.ggml_is_contiguous_1(bt), "ggml_is_contiguous_1(b)");
        mod.impl.assert(mod.types.ggml_are_same_shape(a, bt), "ggml_are_same_shape(a, b)");
        mod.impl.assert(a.type == bt.type, "a->type == b->type");
    }

    // Halved along dimension 0 when gating within one tensor; unchanged when
    // the halves arrive separately.
    var ne = [_]i64{ @divTrunc(a.ne[0], 2), 1, 1, 1 };
    for (1..mod.impl.ggml_c.GGML_MAX_DIMS) |i| ne[i] = a.ne[i];
    const shape: [*]const i64 = if (b != null) &a.ne else &ne;

    const result = mod.context.newTensorImpl(ctx, a.type, mod.impl.ggml_c.GGML_MAX_DIMS, shape, null, null, 0);

    mod.impl.setOpParamsI32(result, 0, @intCast(op));
    mod.impl.setOpParamsI32(result, 1, if (swapped) 1 else 0);

    result.op = mod.impl.ggml_c.GGML_OP_GLU;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_glu` (ggml.c:3019 @1579b0254).
pub fn ggml_glu(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, op: mod.impl.ggml_c.enum_ggml_glu_op, swapped: bool) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return gluImpl(ctx, a, null, op, swapped);
}

/// Ports `ggml_glu_split` (ggml.c:3027 @1579b0254).
pub fn ggml_glu_split(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, op: mod.impl.ggml_c.enum_ggml_glu_op) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return gluImpl(ctx, a, b, op, false);
}

/// Builds a single-tensor GLU wrapper.
pub fn gluWrapper(
    comptime op: mod.impl.ggml_c.enum_ggml_glu_op,
    comptime swapped: bool,
) fn (*mod.context.Context, *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return struct {
        fn f(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
            return gluImpl(ctx, a, null, op, swapped);
        }
    }.f;
}

/// Builds a split GLU wrapper, taking the two halves separately.
pub fn gluSplitWrapper(comptime op: mod.impl.ggml_c.enum_ggml_glu_op) fn (*mod.context.Context, *mod.impl.ggml_c.ggml_tensor, *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return struct {
        fn f(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
            return gluImpl(ctx, a, b, op, false);
        }
    }.f;
}

/// The GLU wrappers, from ggml.c lines 3004-3120. A `_swapped` form gates on
/// the other half.
pub const glus = .{
    .{ "ggml_reglu", mod.impl.ggml_c.GGML_GLU_OP_REGLU, false },
    .{ "ggml_reglu_swapped", mod.impl.ggml_c.GGML_GLU_OP_REGLU, true },
    .{ "ggml_geglu", mod.impl.ggml_c.GGML_GLU_OP_GEGLU, false },
    .{ "ggml_geglu_swapped", mod.impl.ggml_c.GGML_GLU_OP_GEGLU, true },
    .{ "ggml_swiglu", mod.impl.ggml_c.GGML_GLU_OP_SWIGLU, false },
    .{ "ggml_swiglu_swapped", mod.impl.ggml_c.GGML_GLU_OP_SWIGLU, true },
    .{ "ggml_geglu_erf", mod.impl.ggml_c.GGML_GLU_OP_GEGLU_ERF, false },
    .{ "ggml_geglu_erf_swapped", mod.impl.ggml_c.GGML_GLU_OP_GEGLU_ERF, true },
    .{ "ggml_geglu_quick", mod.impl.ggml_c.GGML_GLU_OP_GEGLU_QUICK, false },
    .{ "ggml_geglu_quick_swapped", mod.impl.ggml_c.GGML_GLU_OP_GEGLU_QUICK, true },
};

pub const glu_splits = .{
    .{ "ggml_reglu_split", mod.impl.ggml_c.GGML_GLU_OP_REGLU },
    .{ "ggml_geglu_split", mod.impl.ggml_c.GGML_GLU_OP_GEGLU },
    .{ "ggml_swiglu_split", mod.impl.ggml_c.GGML_GLU_OP_SWIGLU },
    .{ "ggml_geglu_erf_split", mod.impl.ggml_c.GGML_GLU_OP_GEGLU_ERF },
    .{ "ggml_geglu_quick_split", mod.impl.ggml_c.GGML_GLU_OP_GEGLU_QUICK },
};

// -----------------------------------------------------------------------------
// Unit Tests for activations and GLU

// The generated wrappers exist as symbols, not as Zig identifiers, so the
// tests reach them the way C does. This is the only way to check that the
// export table wired each name to the activation it claims: calling
// `activationWrapper` directly would re-derive the mapping from the same table
// under test.
extern fn ggml_relu(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_gelu(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_silu(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_relu_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_hardswish(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_swiglu(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_swiglu_swapped(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_swiglu_split(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_geglu(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor;

test "exported activation names map to the right activation" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8);

    // Called through the real symbols, so a mis-wired table entry shows up.
    try std.testing.expectEqualStrings("RELU", std.mem.span(mod.types.ggml_op_desc(ggml_relu(&ctx, a))));
    try std.testing.expectEqualStrings("GELU", std.mem.span(mod.types.ggml_op_desc(ggml_gelu(&ctx, a))));
    try std.testing.expectEqualStrings("SILU", std.mem.span(mod.types.ggml_op_desc(ggml_silu(&ctx, a))));
    try std.testing.expectEqualStrings("HARDSWISH", std.mem.span(mod.types.ggml_op_desc(ggml_hardswish(&ctx, a))));
    try std.testing.expectEqualStrings("SWIGLU", std.mem.span(mod.types.ggml_op_desc(ggml_swiglu(&ctx, a))));
    try std.testing.expectEqualStrings("GEGLU", std.mem.span(mod.types.ggml_op_desc(ggml_geglu(&ctx, a))));

    // The in-place symbol must actually be in-place.
    try std.testing.expect(!mod.types.ggml_is_view(ggml_relu(&ctx, a)));
    try std.testing.expect(mod.types.ggml_is_view(ggml_relu_inplace(&ctx, a)));
}

test "activations share one op code and differ in op_params" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    const r = ggml_relu(&ctx, a);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_UNARY), r.op);
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_UNARY_OP_RELU)), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expect(mod.types.ggml_are_same_shape(r, a));

    const g = ggml_gelu(&ctx, a);
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_UNARY_OP_GELU)), mod.impl.getOpParamsI32(g, 0));

    // ggml_op_desc must report the activation, not "UNARY".
    try std.testing.expectEqualStrings("RELU", std.mem.span(mod.types.ggml_op_desc(r)));
    try std.testing.expectEqualStrings("GELU", std.mem.span(mod.types.ggml_op_desc(g)));
}

test "every generated activation wrapper reports its own op" {
    var buf: [1 << 20]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8);

    // Walk the table so a wrapper wired to the wrong activation is caught.
    inline for (activations) |entry| {
        const f = activationWrapper(entry[1], entry[2]);
        const r = f(&ctx, a);
        try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_UNARY), r.op);
        try std.testing.expectEqual(@as(i32, @intCast(entry[1])), mod.impl.getOpParamsI32(r, 0));
        try std.testing.expectEqual(entry[2], mod.types.ggml_is_view(r));
    }
}

test "xielu passes its alphas through softplus" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8);

    const r = ggml_xielu(&ctx, a, 0.5, 1.5, 0.25, 1e-6);
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_UNARY_OP_XIELU)), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(0.25 + mod.impl.softplus(0.5), mod.impl.getOpParamsF32(r, 1));
    try std.testing.expectEqual(mod.impl.softplus(1.5), mod.impl.getOpParamsF32(r, 2));
    try std.testing.expectEqual(@as(f32, 0.25), mod.impl.getOpParamsF32(r, 3));
    try std.testing.expectEqual(@as(f32, 1e-6), mod.impl.getOpParamsF32(r, 4));

    // Above 20 softplus is the identity, since expf would overflow.
    try std.testing.expectEqual(@as(f32, 25.0), mod.impl.softplus(25.0));
}

test "glu halves dimension 0 unless the halves arrive separately" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);
    const gated = ggml_swiglu(&ctx, a);
    try std.testing.expectEqual(@as(i64, 4), gated.ne[0]);
    try std.testing.expectEqual(@as(i64, 4), gated.ne[1]);
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_GLU_OP_SWIGLU)), mod.impl.getOpParamsI32(gated, 0));
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(gated, 1));

    const swapped = ggml_swiglu_swapped(&ctx, a);
    try std.testing.expectEqual(@as(i32, 1), mod.impl.getOpParamsI32(swapped, 1));

    // Split form keeps the shape, because nothing is being divided.
    const b = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);
    const split = ggml_swiglu_split(&ctx, a, b);
    try std.testing.expectEqual(@as(i64, 8), split.ne[0]);
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, b), split.src[1]);
    try std.testing.expectEqualStrings("SWIGLU", std.mem.span(mod.types.ggml_op_desc(split)));
}

// -----------------------------------------------------------------------------
// Normalisations
//
// Each takes an epsilon and stores it in `op_params`. The variants differ in
// what they normalise over: `norm` over a row's mean and variance, `rms_norm`
// over the root mean square only, `group_norm` over channel groups, `l2_norm`
// to unit length.

/// Builds a normalisation wrapper taking only an epsilon.
pub fn normWrapper(
    comptime op: mod.impl.ggml_c.enum_ggml_op,
    comptime inplace: bool,
) fn (*mod.context.Context, *mod.impl.ggml_c.ggml_tensor, f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return struct {
        fn f(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, eps: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
            const result = dupOrView(ctx, a, inplace);
            mod.impl.setOpParamsValue(result, eps);
            result.op = op;
            result.src[0] = a;
            return result;
        }
    }.f;
}

/// The epsilon-only normalisations, from ggml.c lines 3120-3265.
///
/// `l2_norm` writes its epsilon with `set_op_params_f32(result, 0, eps)` in the
/// C rather than `set_op_params(&eps)`; both put a float at index 0, so the
/// result is identical.
pub const norms = .{
    .{ "ggml_norm", mod.impl.ggml_c.GGML_OP_NORM, false },
    .{ "ggml_norm_inplace", mod.impl.ggml_c.GGML_OP_NORM, true },
    .{ "ggml_rms_norm", mod.impl.ggml_c.GGML_OP_RMS_NORM, false },
    .{ "ggml_rms_norm_inplace", mod.impl.ggml_c.GGML_OP_RMS_NORM, true },
    .{ "ggml_l2_norm", mod.impl.ggml_c.GGML_OP_L2_NORM, false },
    .{ "ggml_l2_norm_inplace", mod.impl.ggml_c.GGML_OP_L2_NORM, true },
};

/// Ports `ggml_rms_norm_back` (ggml.c:3228 @1579b0254).
pub fn ggml_rms_norm_back(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, eps: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_dup_tensor(ctx, a);
    mod.impl.setOpParamsValue(result, eps);
    result.op = mod.impl.ggml_c.GGML_OP_RMS_NORM_BACK;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_group_norm_impl` (ggml.c:3246 @1579b0254).
fn groupNormImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, n_groups: c_int, eps: f32, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    const result = dupOrView(ctx, a, inplace);
    mod.impl.setOpParamsI32(result, 0, n_groups);
    mod.impl.setOpParamsF32(result, 1, eps);
    result.op = mod.impl.ggml_c.GGML_OP_GROUP_NORM;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_group_norm` (ggml.c:3263 @1579b0254).
pub fn ggml_group_norm(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, n_groups: c_int, eps: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return groupNormImpl(ctx, a, n_groups, eps, false);
}

/// Ports `ggml_group_norm_inplace` (ggml.c:3271 @1579b0254).
pub fn ggml_group_norm_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, n_groups: c_int, eps: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return groupNormImpl(ctx, a, n_groups, eps, true);
}

// -----------------------------------------------------------------------------
// Precision

/// Ports `ggml_prec_set_acc` (ggml.c:3312 @1579b0254).
///
/// Records the minimum accumulator precision in the op's own slot: 0 for a
/// matmul, 3 for flash attention, where the slots before it hold the scale,
/// bias and softcap. Any other op is refused.
pub fn ggml_prec_set_acc(a: *mod.impl.ggml_c.ggml_tensor, prec: mod.impl.ggml_c.enum_ggml_prec) callconv(.c) bool {
    switch (a.op) {
        mod.impl.ggml_c.GGML_OP_MUL_MAT, mod.impl.ggml_c.GGML_OP_MUL_MAT_ID => mod.impl.setOpParamsI32(a, 0, @intCast(prec)),
        mod.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT => mod.impl.setOpParamsI32(a, 3, @intCast(prec)),
        else => return false,
    }
    return true;
}

/// Ports `ggml_prec_set_src` (ggml.c:3336 @1579b0254).
///
/// Only a matmul's `src[1]` has a slot (op_params 3), so any other op or
/// source index is refused.
pub fn ggml_prec_set_src(a: *mod.impl.ggml_c.ggml_tensor, prec: mod.impl.ggml_c.enum_ggml_prec, idx: c_int) callconv(.c) bool {
    mod.impl.assert(idx >= 0 and idx < mod.impl.ggml_c.GGML_MAX_SRC, "idx >= 0 && idx < GGML_MAX_SRC");

    switch (a.op) {
        mod.impl.ggml_c.GGML_OP_MUL_MAT, mod.impl.ggml_c.GGML_OP_MUL_MAT_ID => {
            if (idx != 1) return false;
            mod.impl.setOpParamsI32(a, @intCast(2 + idx), @intCast(prec));
        },
        else => return false,
    }
    return true;
}

/// Ports `ggml_prec_get_acc` (ggml.c:3361 @1579b0254).
pub fn ggml_prec_get_acc(a: *const mod.impl.ggml_c.ggml_tensor) callconv(.c) mod.impl.ggml_c.enum_ggml_prec {
    return switch (a.op) {
        mod.impl.ggml_c.GGML_OP_MUL_MAT, mod.impl.ggml_c.GGML_OP_MUL_MAT_ID => @intCast(mod.impl.getOpParamsI32(a, 0)),
        mod.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT => @intCast(mod.impl.getOpParamsI32(a, 3)),
        else => mod.impl.ggml_c.GGML_PREC_UNDEFINED,
    };
}

/// Ports `ggml_prec_get_src` (ggml.c:3374 @1579b0254).
pub fn ggml_prec_get_src(a: *const mod.impl.ggml_c.ggml_tensor, idx: c_int) callconv(.c) mod.impl.ggml_c.enum_ggml_prec {
    mod.impl.assert(idx >= 0 and idx < mod.impl.ggml_c.GGML_MAX_SRC, "idx >= 0 && idx < GGML_MAX_SRC");

    return switch (a.op) {
        mod.impl.ggml_c.GGML_OP_MUL_MAT, mod.impl.ggml_c.GGML_OP_MUL_MAT_ID => if (idx != 1)
            mod.impl.ggml_c.GGML_PREC_UNDEFINED
        else
            @intCast(mod.impl.getOpParamsI32(a, @intCast(2 + idx))),
        else => mod.impl.ggml_c.GGML_PREC_UNDEFINED,
    };
}

// -----------------------------------------------------------------------------
// Matrix multiplication

/// Ports `ggml_can_mul_mat` (ggml.c:3393 @1579b0254).
///
/// The shared dimension must match exactly; the batch dimensions of `t0` need
/// only divide `t1`'s, so a single weight matrix broadcasts over a batch.
fn canMulMat(t0: *const mod.impl.ggml_c.ggml_tensor, t1: *const mod.impl.ggml_c.ggml_tensor) bool {
    comptime std.debug.assert(mod.impl.ggml_c.GGML_MAX_DIMS == 4);
    return t0.ne[0] == t1.ne[0] and
        @rem(t1.ne[2], t0.ne[2]) == 0 and
        @rem(t1.ne[3], t0.ne[3]) == 0;
}

/// Ports `ggml_mul_mat` (ggml.c:3401 @1579b0254).
///
/// `ggml_mul_mat_ext` without scales; a type that needs one is refused.
pub fn ggml_mul_mat(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    if (mod.types.ggml_needs_scale(a.type)) {
        mod.impl.logError("%s: tensor type %s requires a scale for a; use ggml_mul_mat_ext instead\n", .{ "ggml_mul_mat", mod.types.ggml_type_name(a.type) });
        mod.impl.abortAt("ggml.c", 3408, "fatal error");
    }

    return ggml_mul_mat_ext(ctx, a, b, null, null);
}

/// Ports `ggml_mul_mat_ext` (ggml.c:3414 @1579b0254).
///
/// Always f32 out, whatever the input types, because that is what the backends
/// accumulate in. Note `a` is the weight and is indexed by its second
/// dimension, so the result's first dimension is `a->ne[1]`.
///
/// Parameters:
/// - `a`, `b`: the operands.
/// - `scale_a`: optional F32 scalar, or one value per output channel
///   (`a->ne[1]`); required when `a`'s type needs a scale. Goes in `src[2]`.
/// - `scale_b`: optional F32 scalar, `b`'s quantization scale. Goes in
///   `src[3]`.
///
/// Return: a new F32 tensor owned by `ctx`, borrowing all four inputs.
pub fn ggml_mul_mat_ext(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    scale_a: ?*mod.impl.ggml_c.ggml_tensor,
    scale_b: ?*mod.impl.ggml_c.ggml_tensor,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(canMulMat(a, b), "ggml_can_mul_mat(a, b)");
    mod.impl.assert(!mod.types.ggml_is_transposed(a), "!ggml_is_transposed(a)");
    mod.impl.assert(!mod.types.ggml_needs_scale(a.type) or scale_a != null, "!ggml_needs_scale(a->type) || scale_a != NULL");
    if (mod.types.ggml_needs_scale(b.type)) {
        mod.impl.logError("%s: tensor type %s is currently not supported as operand b\n", .{ "ggml_mul_mat_ext", mod.types.ggml_type_name(b.type) });
        mod.impl.abortAt("ggml.c", 3426, "fatal error");
    }
    mod.impl.assert(scale_a == null or scale_a.?.type == mod.impl.ggml_c.GGML_TYPE_F32, "scale_a == NULL || scale_a->type == GGML_TYPE_F32");
    mod.impl.assert(scale_b == null or scale_b.?.type == mod.impl.ggml_c.GGML_TYPE_F32, "scale_b == NULL || scale_b->type == GGML_TYPE_F32");

    const ne = [_]i64{ a.ne[1], b.ne[1], b.ne[2], b.ne[3] };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
    result.op = mod.impl.ggml_c.GGML_OP_MUL_MAT;
    result.src[0] = a;
    result.src[1] = b;

    if (scale_a) |s| {
        mod.impl.assert(mod.types.ggml_is_scalar(s) or (mod.types.ggml_is_vector(s) and s.ne[0] == a.ne[1]), "ggml_is_scalar(scale_a) || (ggml_is_vector(scale_a) && scale_a->ne[0] == a->ne[1])");
        result.src[2] = s;
    }

    if (scale_b) |s| {
        mod.impl.assert(mod.types.ggml_is_scalar(s), "ggml_is_scalar(scale_b)");
        result.src[3] = s;
    }

    return result;
}

/// Ports `ggml_mul_mat_set_hint` (ggml.c:3451 @1579b0254).
pub fn ggml_mul_mat_set_hint(a: *mod.impl.ggml_c.ggml_tensor, hint: mod.impl.ggml_c.enum_ggml_op_hint) callconv(.c) void {
    mod.impl.assert(a.op == mod.impl.ggml_c.GGML_OP_MUL_MAT, "a->op == GGML_OP_MUL_MAT");
    mod.impl.setOpParamsI32(a, 1, @intCast(hint));
}

/// Ports `ggml_mul_mat_id` (ggml.c:3477 @1579b0254).
///
/// `ggml_mul_mat_id_ext` without scales; a type that needs one is refused.
pub fn ggml_mul_mat_id(ctx: *mod.context.Context, as: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, ids: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    if (mod.types.ggml_needs_scale(as.type)) {
        mod.impl.logError("%s: tensor type %s requires a scale for as; use ggml_mul_mat_id_ext instead\n", .{ "ggml_mul_mat_id", mod.types.ggml_type_name(as.type) });
        mod.impl.abortAt("ggml.c", 3485, "fatal error");
    }

    return ggml_mul_mat_id_ext(ctx, as, b, ids, null, null);
}

/// Ports `ggml_mul_mat_id_ext` (ggml.c:3491 @1579b0254).
///
/// Mixture-of-experts matmul: `ids` selects which expert matrix in `as` each
/// row of `b` goes through, so the experts are never materialised as one big
/// tensor. From the C's own sketch:
///
///     as  -> [cols, rows, n_expert]
///     b   -> [cols, n_expert_used, n_tokens]
///     ids -> [n_expert_used, n_tokens] (i32)
///     c   -> [rows, n_expert_used, n_tokens]
///
/// [TAG_MUL_MAT_ID_DUPLICATE_ID] (ggml.h): the result is undefined if
/// one expert appears more than once in a token's `ids` -- not every backend
/// supports duplicates.
///
/// `scale_as` (F32, `[1]`, `[n_as]` or `[n_out, n_as]`) goes in `src[3]`,
/// `scale_b` (F32, `[1]` or `[n_as]`) in `src[4]`; both are selected by `ids`.
pub fn ggml_mul_mat_id_ext(
    ctx: *mod.context.Context,
    as: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    ids: *mod.impl.ggml_c.ggml_tensor,
    scale_as: ?*mod.impl.ggml_c.ggml_tensor,
    scale_b: ?*mod.impl.ggml_c.ggml_tensor,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(!mod.types.ggml_is_transposed(as), "!ggml_is_transposed(as)");
    mod.impl.assert(ids.type == mod.impl.ggml_c.GGML_TYPE_I32, "ids->type == GGML_TYPE_I32");
    if (mod.types.ggml_needs_scale(b.type)) {
        mod.impl.logError("%s: tensor type %s is currently not supported as operand b\n", .{ "ggml_mul_mat_id_ext", mod.types.ggml_type_name(b.type) });
        mod.impl.abortAt("ggml.c", 3503, "fatal error");
    }
    mod.impl.assert(!mod.types.ggml_needs_scale(as.type) or scale_as != null, "!ggml_needs_scale(as->type) || scale_as != NULL");
    mod.impl.assert(scale_as == null or scale_as.?.type == mod.impl.ggml_c.GGML_TYPE_F32, "scale_as == NULL || scale_as->type == GGML_TYPE_F32");
    mod.impl.assert(scale_b == null or scale_b.?.type == mod.impl.ggml_c.GGML_TYPE_F32, "scale_b == NULL || scale_b->type == GGML_TYPE_F32");

    mod.impl.assert(as.ne[3] == 1, "as->ne[3] == 1"); // one matrix per expert
    mod.impl.assert(b.ne[3] == 1, "b->ne[3] == 1");
    mod.impl.assert(ids.ne[2] == 1 and ids.ne[3] == 1, "ids->ne[2] == 1 && ids->ne[3] == 1");
    mod.impl.assert(ids.ne[1] == b.ne[2], "ids->ne[1] == b->ne[2]"); // an expert list per row
    mod.impl.assert(as.ne[0] == b.ne[0], "as->ne[0] == b->ne[0]");
    mod.impl.assert(@rem(ids.ne[0], b.ne[1]) == 0, "ids->ne[0] % b->ne[1] == 0");

    const ne = [_]i64{ as.ne[1], ids.ne[0], b.ne[2], 1 };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
    result.op = mod.impl.ggml_c.GGML_OP_MUL_MAT_ID;
    result.src[0] = as;
    result.src[1] = b;
    result.src[2] = ids;

    if (scale_as) |s| {
        const per_tensor = mod.types.ggml_is_scalar(s);
        const per_expert = mod.types.ggml_is_vector(s) and s.ne[0] == as.ne[2];
        const per_ch_exp = s.ne[0] == as.ne[1] and s.ne[1] == as.ne[2] and s.ne[2] == 1 and s.ne[3] == 1;
        mod.impl.assert(per_tensor or per_expert or per_ch_exp, "per_tensor || per_expert || per_ch_exp");
        result.src[3] = s;
    }

    if (scale_b) |s| {
        const per_tensor = mod.types.ggml_is_scalar(s);
        const per_expert = mod.types.ggml_is_vector(s) and s.ne[0] == as.ne[2];
        mod.impl.assert(per_tensor or per_expert, "per_tensor || per_expert");
        result.src[4] = s;
    }

    return result;
}

/// Ports `ggml_can_out_prod` (ggml.c:3546 @1579b0254).
fn canOutProd(t0: *const mod.impl.ggml_c.ggml_tensor, t1: *const mod.impl.ggml_c.ggml_tensor) bool {
    comptime std.debug.assert(mod.impl.ggml_c.GGML_MAX_DIMS == 4);
    return t0.ne[1] == t1.ne[1] and
        @rem(t1.ne[2], t0.ne[2]) == 0 and
        @rem(t1.ne[3], t0.ne[3]) == 0;
}

/// Ports `ggml_out_prod` (ggml.c:3554 @1579b0254).
pub fn ggml_out_prod(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(canOutProd(a, b), "ggml_can_out_prod(a, b)");
    mod.impl.assert(!mod.types.ggml_is_transposed(a), "!ggml_is_transposed(a)");

    // `a` broadcasts over `b`'s batch dimensions, so `b`'s are the result's.
    const ne = [_]i64{ a.ne[0], b.ne[0], b.ne[2], b.ne[3] };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
    result.op = mod.impl.ggml_c.GGML_OP_OUT_PROD;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

// -----------------------------------------------------------------------------
// Scaling

/// Ports `ggml_scale_impl` (ggml.c:3574 @1579b0254).
///
/// Computes `s * x + b`, so the bias is part of the same node rather than a
/// separate add.
pub fn scaleImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, s: f32, b: f32, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_contiguous_rows(a), "ggml_is_contiguous_rows(a)");

    const result = dupOrView(ctx, a, inplace);
    mod.impl.setOpParamsValue(result, [_]f32{ s, b });

    result.op = mod.impl.ggml_c.GGML_OP_SCALE;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_scale` (ggml.c:3593 @1579b0254).
pub fn ggml_scale(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, s: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return scaleImpl(ctx, a, s, 0.0, false);
}

/// Ports `ggml_scale_inplace` (ggml.c:3600 @1579b0254).
pub fn ggml_scale_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, s: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return scaleImpl(ctx, a, s, 0.0, true);
}

/// Ports `ggml_scale_bias` (ggml.c:3607 @1579b0254).
pub fn ggml_scale_bias(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, s: f32, b: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return scaleImpl(ctx, a, s, b, false);
}

/// Ports `ggml_scale_bias_inplace` (ggml.c:3615 @1579b0254).
pub fn ggml_scale_bias_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, s: f32, b: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return scaleImpl(ctx, a, s, b, true);
}

// -----------------------------------------------------------------------------
// Unit Tests for norms and matmul

extern fn ggml_rms_norm(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, eps: f32) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_norm(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, eps: f32) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_l2_norm(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, eps: f32) *mod.impl.ggml_c.ggml_tensor;
extern fn ggml_rms_norm_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, eps: f32) *mod.impl.ggml_c.ggml_tensor;

test "normalisations record their epsilon and keep shape" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    const r = ggml_rms_norm(&ctx, a, 1e-5);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_RMS_NORM), r.op);
    try std.testing.expectEqual(@as(f32, 1e-5), mod.impl.getOpParamsF32(r, 0));
    try std.testing.expect(mod.types.ggml_are_same_shape(r, a));

    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_NORM), ggml_norm(&ctx, a, 1e-5).op);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_L2_NORM), ggml_l2_norm(&ctx, a, 1e-5).op);
    try std.testing.expect(mod.types.ggml_is_view(ggml_rms_norm_inplace(&ctx, a, 1e-5)));

    const g = ggml_group_norm(&ctx, a, 4, 1e-6);
    try std.testing.expectEqual(@as(i32, 4), mod.impl.getOpParamsI32(g, 0));
    try std.testing.expectEqual(@as(f32, 1e-6), mod.impl.getOpParamsF32(g, 1));
}

test "mul_mat contracts the shared dimension" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // Weight [k=8, n=16] times activations [k=8, m=4] gives [n=16, m=4].
    const w = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 16);
    const x = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    const r = ggml_mul_mat(&ctx, w, x);
    try std.testing.expectEqual(@as(i64, 16), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 4), r.ne[1]);
    // f32 out regardless of input type, which is what the backends accumulate in.
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_F32), r.type);

    const q = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_Q4_K, 256, 16);
    const xq = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 256, 4);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_F32), ggml_mul_mat(&ctx, q, xq).type);

    // The shared dimension must match exactly; batch dimensions may broadcast.
    try std.testing.expect(canMulMat(w, x));
    const mismatched = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 7, 4);
    try std.testing.expect(!canMulMat(w, mismatched));

    const batched = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4, 6);
    try std.testing.expect(canMulMat(w, batched)); // w has ne[2]==1, divides 6
}

test "mul_mat precision and hint land in distinct op_params slots" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const w = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 16);
    const x = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    const r = ggml_mul_mat(&ctx, w, x);
    _ = ggml_prec_set_acc(r, mod.impl.ggml_c.GGML_PREC_F32);
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_PREC_F32)), mod.impl.getOpParamsI32(r, 0));
    // Setting the hint must not disturb the precision.
    ggml_mul_mat_set_hint(r, mod.impl.ggml_c.GGML_HINT_SRC0_IS_HADAMARD);
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_PREC_F32)), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_HINT_SRC0_IS_HADAMARD)), mod.impl.getOpParamsI32(r, 1));
}

test "scale carries both factor and bias" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8);

    const plain = ggml_scale(&ctx, a, 2.5);
    try std.testing.expectEqual(@as(f32, 2.5), mod.impl.getOpParamsF32(plain, 0));
    try std.testing.expectEqual(@as(f32, 0.0), mod.impl.getOpParamsF32(plain, 1));

    const biased = ggml_scale_bias(&ctx, a, 2.5, -1.25);
    try std.testing.expectEqual(@as(f32, 2.5), mod.impl.getOpParamsF32(biased, 0));
    try std.testing.expectEqual(@as(f32, -1.25), mod.impl.getOpParamsF32(biased, 1));
    try std.testing.expect(mod.types.ggml_is_view(ggml_scale_inplace(&ctx, a, 2.0)));
}

test "out_prod widens rather than contracts" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, 8);
    const b = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 6, 8);

    const r = ggml_out_prod(&ctx, a, b);
    try std.testing.expectEqual(@as(i64, 4), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 6), r.ne[1]);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_OUT_PROD), r.op);
}

// -----------------------------------------------------------------------------
// Writing into a tensor

/// Ports `ggml_set_impl` (ggml.c:3625 @1579b0254).
///
/// Writes `b` into a strided window of `a`. The offset is capped at 2^30
/// because it is stored as an i32 in `op_params`, and the C asserts that
/// rather than silently truncating.
fn setImpl(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    nb1: usize,
    nb2: usize,
    nb3: usize,
    offset: usize,
    inplace: bool,
) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_nelements(a) >= mod.types.ggml_nelements(b), "ggml_nelements(a) >= ggml_nelements(b)");

    const result = dupOrView(ctx, a, inplace);

    mod.impl.assert(offset < (1 << 30), "offset < (size_t)(1 << 30)");
    const params = [_]i32{
        @intCast(nb1),         @intCast(nb2), @intCast(nb3), @intCast(offset),
        if (inplace) 1 else 0,
    };
    mod.impl.setOpParamsValue(result, params);

    result.op = mod.impl.ggml_c.GGML_OP_SET;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_set` (ggml.c:3650 @1579b0254).
pub fn ggml_set(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, nb1: usize, nb2: usize, nb3: usize, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return setImpl(ctx, a, b, nb1, nb2, nb3, offset, false);
}

/// Ports `ggml_set_inplace` (ggml.c:3661 @1579b0254).
pub fn ggml_set_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, nb1: usize, nb2: usize, nb3: usize, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return setImpl(ctx, a, b, nb1, nb2, nb3, offset, true);
}

/// Ports `ggml_set_1d` (ggml.c:3672 @1579b0254).
///
/// Takes `a`'s own strides, so the window is a contiguous run.
pub fn ggml_set_1d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return setImpl(ctx, a, b, a.nb[1], a.nb[2], a.nb[3], offset, false);
}

/// Ports `ggml_set_1d_inplace` (ggml.c:3680 @1579b0254).
pub fn ggml_set_1d_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return setImpl(ctx, a, b, a.nb[1], a.nb[2], a.nb[3], offset, true);
}

/// Ports `ggml_set_2d` (ggml.c:3688 @1579b0254).
pub fn ggml_set_2d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, nb1: usize, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return setImpl(ctx, a, b, nb1, a.nb[2], a.nb[3], offset, false);
}

/// Ports `ggml_set_2d_inplace` (ggml.c:3697 @1579b0254).
pub fn ggml_set_2d_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, nb1: usize, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return setImpl(ctx, a, b, nb1, a.nb[2], a.nb[3], offset, true);
}

// -----------------------------------------------------------------------------
// Copying and layout changes
//
// `cpy` and `cast` both produce `GGML_OP_CPY`; `cont` produces a contiguous
// copy. All three exist because a view can have any strides, and most kernels
// need contiguous input.

/// Ports `ggml_cpy_impl` (ggml.c:3708 @1579b0254).
///
/// The result is a view of the destination, not of the source: the node writes
/// into `b`'s storage.
fn cpyImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_nelements(a) == mod.types.ggml_nelements(b), "ggml_nelements(a) == ggml_nelements(b)");

    const result = mod.context.ggml_view_tensor(ctx, b);
    if (b.name[0] != 0) {
        _ = mod.context.ggml_format_name(result, "%s (copy of %s)", &b.name, &a.name);
    } else {
        _ = mod.context.ggml_format_name(result, "%s (copy)", &a.name);
    }

    result.op = mod.impl.ggml_c.GGML_OP_CPY;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_cpy` (ggml.c:3729 @1579b0254).
pub fn ggml_cpy(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return cpyImpl(ctx, a, b);
}

/// Ports `ggml_cast` (ggml.c:3736 @1579b0254).
///
/// Note `src[1]` points at the result itself. The C flags this as looking
/// redundant but required: some backends read `src[1]` as the destination, and
/// for a cast the destination is the new tensor.
pub fn ggml_cast(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, t: mod.impl.ggml_c.enum_ggml_type) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_new_tensor(ctx, t, mod.impl.ggml_c.GGML_MAX_DIMS, &a.ne);
    _ = mod.context.ggml_format_name(result, "%s (copy)", &a.name);

    result.op = mod.impl.ggml_c.GGML_OP_CPY;
    result.src[0] = a;
    result.src[1] = result;
    return result;
}

/// Ports `ggml_cont_impl` (ggml.c:3753 @1579b0254).
fn contImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_dup_tensor(ctx, a);
    _ = mod.context.ggml_format_name(result, "%s (cont)", &a.name);

    result.op = mod.impl.ggml_c.GGML_OP_CONT;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_cont` (ggml.c:3765 @1579b0254).
pub fn ggml_cont(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return contImpl(ctx, a);
}

/// Ports `ggml_cont_4d` (ggml.c:3796 @1579b0254).
///
/// Makes contiguous and reshapes in one node. The element count must be
/// preserved; only the layout changes.
pub fn ggml_cont_4d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_nelements(a) == ne0 * ne1 * ne2 * ne3, "ggml_nelements(a) == (ne0*ne1*ne2*ne3)");

    const result = mod.context.ggml_new_tensor_4d(ctx, a.type, ne0, ne1, ne2, ne3);
    _ = mod.context.ggml_format_name(result, "%s (cont)", &a.name);

    result.op = mod.impl.ggml_c.GGML_OP_CONT;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_cont_1d` (ggml.c:3772 @1579b0254).
pub fn ggml_cont_1d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ggml_cont_4d(ctx, a, ne0, 1, 1, 1);
}

/// Ports `ggml_cont_2d` (ggml.c:3779 @1579b0254).
pub fn ggml_cont_2d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ggml_cont_4d(ctx, a, ne0, ne1, 1, 1);
}

/// Ports `ggml_cont_3d` (ggml.c:3787 @1579b0254).
pub fn ggml_cont_3d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, ne2: i64) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ggml_cont_4d(ctx, a, ne0, ne1, ne2, 1);
}

// -----------------------------------------------------------------------------
// Reshaping
//
// A reshape is a view with different extents, so it requires contiguous input
// and costs nothing at run time. `cont_*` is the version that copies.

/// Ports `ggml_reshape` (ggml.c:3816 @1579b0254).
///
/// `b` supplies only the shape, and may itself be non-contiguous; it is not a
/// source of the node.
pub fn ggml_reshape(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");
    mod.impl.assert(mod.types.ggml_nelements(a) == mod.types.ggml_nelements(b), "ggml_nelements(a) == ggml_nelements(b)");

    const result = mod.context.newTensorImpl(ctx, a.type, mod.impl.ggml_c.GGML_MAX_DIMS, &b.ne, null, a, 0);
    _ = mod.context.ggml_format_name(result, "%s (reshaped)", &a.name);

    result.op = mod.impl.ggml_c.GGML_OP_RESHAPE;
    result.src[0] = a;
    return result;
}

/// Builds a reshape wrapper for a fixed number of dimensions.
fn reshapeWrapper(comptime n: usize) fn (*mod.context.Context, *mod.impl.ggml_c.ggml_tensor, [*]const i64) *mod.impl.ggml_c.ggml_tensor {
    return struct {
        fn f(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne: [*]const i64) *mod.impl.ggml_c.ggml_tensor {
            mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");
            var count: i64 = 1;
            for (0..n) |i| count *= ne[i];
            mod.impl.assert(mod.types.ggml_nelements(a) == count, "ggml_nelements(a) == product of ne");

            const result = mod.context.newTensorImpl(ctx, a.type, n, ne, null, a, 0);
            _ = mod.context.ggml_format_name(result, "%s (reshaped)", &a.name);

            result.op = mod.impl.ggml_c.GGML_OP_RESHAPE;
            result.src[0] = a;
            return result;
        }
    }.f;
}

/// Ports `ggml_reshape_1d` (ggml.c:3833 @1579b0254).
pub fn ggml_reshape_1d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{ne0};
    return reshapeWrapper(1)(ctx, a, &ne);
}

/// Ports `ggml_reshape_2d` (ggml.c:3850 @1579b0254).
pub fn ggml_reshape_2d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{ ne0, ne1 };
    return reshapeWrapper(2)(ctx, a, &ne);
}

/// Ports `ggml_reshape_3d` (ggml.c:3868 @1579b0254).
pub fn ggml_reshape_3d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, ne2: i64) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{ ne0, ne1, ne2 };
    return reshapeWrapper(3)(ctx, a, &ne);
}

/// Ports `ggml_reshape_4d` (ggml.c:3887 @1579b0254).
pub fn ggml_reshape_4d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{ ne0, ne1, ne2, ne3 };
    return reshapeWrapper(4)(ctx, a, &ne);
}

// -----------------------------------------------------------------------------
// Views
//
// Unlike `ggml_view_tensor`, which copies the source's strides, these take the
// strides explicitly, so a view can stride over a subset of its source.

/// Ports `ggml_view_impl` (ggml.c:3907 @1579b0254).
///
/// The byte offset goes into `op_params` as a `size_t`, not an i32, so views
/// are not subject to the 2^30 limit `ggml_set` has.
fn viewImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, n_dims: c_int, ne: [*]const i64, nb: ?[*]const usize, offset: usize) *mod.impl.ggml_c.ggml_tensor {
    // a strided view counts its strides from elements that are contiguous along dim 0 of its source
    mod.impl.assert(nb == null or a.nb[0] == mod.types.ggml_type_size(a.type), "nb == NULL || a->nb[0] == ggml_type_size(a->type)");

    const result = mod.context.newTensorImpl(ctx, a.type, n_dims, ne, nb, a, offset);
    _ = mod.context.ggml_format_name(result, "%s (view)", &a.name);

    mod.impl.setOpParamsValue(result, offset);

    result.op = mod.impl.ggml_c.GGML_OP_VIEW;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_view_1d` (ggml.c:3930 @1579b0254).
pub fn ggml_view_1d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{ne0};
    return viewImpl(ctx, a, 1, &ne, null, offset);
}

/// Ports `ggml_view_2d` (ggml.c:3942 @1579b0254).
///
/// Only `nb1` is given; the higher strides follow from it, which is what makes
/// this a plain 2-D window rather than an arbitrary layout.
pub fn ggml_view_2d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, nb1: usize, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{ ne0, ne1 };
    const n1: usize = @bitCast(ne1);
    const nb = [_]usize{ mod.types.ggml_type_size(a.type), nb1, nb1 *% n1, nb1 *% n1 };
    return viewImpl(ctx, a, 2, &ne, &nb, offset);
}

/// Ports `ggml_view_3d` (ggml.c:3959 @1579b0254).
pub fn ggml_view_3d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, ne2: i64, nb1: usize, nb2: usize, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{ ne0, ne1, ne2 };
    const nb = [_]usize{ mod.types.ggml_type_size(a.type), nb1, nb2, nb2 *% @as(usize, @bitCast(ne2)) };
    return viewImpl(ctx, a, 3, &ne, &nb, offset);
}

/// Ports `ggml_view_4d` (ggml.c:3978 @1579b0254).
pub fn ggml_view_4d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64, nb1: usize, nb2: usize, nb3: usize, offset: usize) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{ ne0, ne1, ne2, ne3 };
    const nb = [_]usize{ mod.types.ggml_type_size(a.type), nb1, nb2, nb3 };
    return viewImpl(ctx, a, 4, &ne, &nb, offset);
}

// -----------------------------------------------------------------------------
// Reordering dimensions

/// Ports `ggml_permute` (ggml.c:3999 @1579b0254).
///
/// The axis arguments say where each of the source's dimensions *goes*, not
/// where it comes from, which is the easy thing to get backwards. All four must
/// be distinct, so this is a permutation and not a projection.
pub fn ggml_permute(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, axis0: c_int, axis1: c_int, axis2: c_int, axis3: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const axes = [_]c_int{ axis0, axis1, axis2, axis3 };
    for (axes) |axis| {
        mod.impl.assert(axis >= 0 and axis < mod.impl.ggml_c.GGML_MAX_DIMS, "axis >= 0 && axis < GGML_MAX_DIMS");
    }
    for (0..axes.len) |i| {
        for (i + 1..axes.len) |j| {
            mod.impl.assert(axes[i] != axes[j], "axes must be distinct");
        }
    }

    const result = mod.context.ggml_view_tensor(ctx, a);
    _ = mod.context.ggml_format_name(result, "%s (permuted)", &a.name);

    var ne: [mod.impl.ggml_c.GGML_MAX_DIMS]i64 = undefined;
    var nb: [mod.impl.ggml_c.GGML_MAX_DIMS]usize = undefined;
    for (axes, 0..) |axis, src_dim| {
        ne[@intCast(axis)] = a.ne[src_dim];
        nb[@intCast(axis)] = a.nb[src_dim];
    }
    result.ne = ne;
    result.nb = nb;

    result.op = mod.impl.ggml_c.GGML_OP_PERMUTE;
    result.src[0] = a;

    // The axes are recorded as well as applied. The strides above already
    // describe the permutation, but backends read these back -- so omitting
    // them produces a node that looks right and is not.
    mod.impl.setOpParamsValue(result, [_]i32{ axis0, axis1, axis2, axis3 });

    return result;
}

/// Ports `ggml_transpose` (ggml.c:4055 @1579b0254).
///
/// Swaps the first two dimensions by swapping their strides, so no data moves
/// and the result is not contiguous.
pub fn ggml_transpose(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_view_tensor(ctx, a);
    _ = mod.context.ggml_format_name(result, "%s (transposed)", &a.name);

    result.ne[0] = a.ne[1];
    result.ne[1] = a.ne[0];
    result.nb[0] = a.nb[1];
    result.nb[1] = a.nb[0];

    result.op = mod.impl.ggml_c.GGML_OP_TRANSPOSE;
    result.src[0] = a;
    return result;
}

// -----------------------------------------------------------------------------
// Unit Tests for views and reshaping

test "reshape is a view and preserves the element count" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    const r = ggml_reshape_2d(&ctx, a, 4, 8);
    try std.testing.expectEqual(@as(i64, 4), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[1]);
    try std.testing.expectEqual(mod.types.ggml_nelements(a), mod.types.ggml_nelements(r));
    // A reshape shares storage, so it must be a view of its source.
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, a), r.view_src);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_RESHAPE), r.op);

    const flat = ggml_reshape_1d(&ctx, a, 32);
    try std.testing.expectEqual(@as(i64, 32), flat.ne[0]);
    const r4 = ggml_reshape_4d(&ctx, a, 2, 2, 2, 4);
    try std.testing.expectEqual(@as(i64, 32), mod.types.ggml_nelements(r4));
}

test "cont copies rather than viewing" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    const r = ggml_cont(&ctx, a);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_CONT), r.op);
    // Unlike reshape, cont produces fresh contiguous storage.
    try std.testing.expect(!mod.types.ggml_is_view(r));
    try std.testing.expect(mod.types.ggml_is_contiguous(r));

    const reshaped = ggml_cont_2d(&ctx, a, 4, 8);
    try std.testing.expectEqual(@as(i64, 4), reshaped.ne[0]);
    try std.testing.expect(mod.types.ggml_is_contiguous(reshaped));
}

test "views take their strides explicitly" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    // A 2-row window starting one row in.
    const v = ggml_view_2d(&ctx, a, 8, 2, a.nb[1], a.nb[1]);
    try std.testing.expectEqual(@as(i64, 8), v.ne[0]);
    try std.testing.expectEqual(@as(i64, 2), v.ne[1]);
    try std.testing.expectEqual(a.nb[1], v.nb[1]);
    try std.testing.expectEqual(@as(usize, 32), v.view_offs);
    // The offset is recorded for the backend, as a full size_t.
    try std.testing.expectEqual(@as(usize, 32), std.mem.bytesAsValue(usize, std.mem.asBytes(&v.op_params)[0..@sizeOf(usize)]).*);

    // A strided view can skip: every other row.
    const strided = ggml_view_2d(&ctx, a, 8, 2, a.nb[1] * 2, 0);
    try std.testing.expectEqual(a.nb[1] * 2, strided.nb[1]);
    try std.testing.expect(!mod.types.ggml_is_contiguous(strided));
}

test "permute moves each dimension to the axis it names" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 2, 3, 4, 5);

    // Send dim0 -> axis1, dim1 -> axis2, dim2 -> axis0, dim3 -> axis3.
    const p = ggml_permute(&ctx, a, 1, 2, 0, 3);
    try std.testing.expectEqual(a.ne[2], p.ne[0]);
    try std.testing.expectEqual(a.ne[0], p.ne[1]);
    try std.testing.expectEqual(a.ne[1], p.ne[2]);
    try std.testing.expectEqual(a.ne[3], p.ne[3]);
    // Strides travel with their dimensions.
    try std.testing.expectEqual(a.nb[2], p.nb[0]);
    try std.testing.expectEqual(a.nb[0], p.nb[1]);
    try std.testing.expect(mod.types.ggml_is_view(p));

    // The identity permutation must change nothing.
    const same = ggml_permute(&ctx, a, 0, 1, 2, 3);
    for (0..mod.impl.ggml_c.GGML_MAX_DIMS) |i| {
        try std.testing.expectEqual(a.ne[i], same.ne[i]);
        try std.testing.expectEqual(a.nb[i], same.nb[i]);
    }
}

test "transpose swaps the first two dimensions without moving data" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    const t = ggml_transpose(&ctx, a);
    try std.testing.expectEqual(@as(i64, 4), t.ne[0]);
    try std.testing.expectEqual(@as(i64, 8), t.ne[1]);
    try std.testing.expectEqual(a.nb[1], t.nb[0]);
    try std.testing.expectEqual(a.nb[0], t.nb[1]);
    // nb[0] > nb[1] is exactly what ggml_is_transposed looks for.
    try std.testing.expect(mod.types.ggml_is_transposed(t));
    try std.testing.expect(!mod.types.ggml_is_contiguous(t));
    // Transposing twice returns the original layout.
    const tt = ggml_transpose(&ctx, t);
    try std.testing.expectEqual(a.ne[0], tt.ne[0]);
    try std.testing.expectEqual(a.nb[0], tt.nb[0]);
}

test "cast keeps shape, changes type, and self-references src[1]" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);

    const r = ggml_cast(&ctx, a, mod.impl.ggml_c.GGML_TYPE_F16);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_F16), r.type);
    try std.testing.expect(mod.types.ggml_are_same_shape(r, a));
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_CPY), r.op);
    // Deliberate in the C: some backends read src[1] as the destination.
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, r), r.src[1]);
}

test "set records strides and rejects an offset that would not fit i32" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 64, 4);
    const b = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8);

    const r = ggml_set_1d(&ctx, a, b, 16);
    try std.testing.expectEqual(@as(i32, @intCast(a.nb[1])), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(i32, 16), mod.impl.getOpParamsI32(r, 3));
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(r, 4));
    try std.testing.expect(mod.types.ggml_is_view(ggml_set_1d_inplace(&ctx, a, b, 16)));
}

// -----------------------------------------------------------------------------
// Row gathering
//
// The embedding lookup and its inverse: `get_rows` indexes a table, `set_rows`
// scatters back into one.

/// Ports `ggml_get_rows` (ggml.c:4075 @1579b0254).
///
/// Indexes rows of `a` by the i32 indices in `b`. This is how token embeddings
/// are looked up.
///
/// The result is f32 whatever `a`'s type, so a quantized embedding table is
/// dequantized on the way out. The one exception is an i32 table, which stays
/// i32 -- the C notes non-f32 returns are otherwise unimplemented.
pub fn ggml_get_rows(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[2] == b.ne[1], "a->ne[2] == b->ne[1]");
    mod.impl.assert(a.ne[3] == b.ne[2], "a->ne[3] == b->ne[2]");
    mod.impl.assert(b.ne[3] == 1, "b->ne[3] == 1");
    mod.impl.assert(b.type == mod.impl.ggml_c.GGML_TYPE_I32, "b->type == GGML_TYPE_I32");

    const t: mod.impl.ggml_c.enum_ggml_type = if (a.type == mod.impl.ggml_c.GGML_TYPE_I32) a.type else mod.impl.ggml_c.GGML_TYPE_F32;
    const result = mod.context.ggml_new_tensor_4d(ctx, t, a.ne[0], b.ne[0], b.ne[1], b.ne[2]);

    result.op = mod.impl.ggml_c.GGML_OP_GET_ROWS;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_get_rows_back` (ggml.c:4100 @1579b0254).
///
/// The gradient of `get_rows`: scatters rows back to where they came from.
/// `c` supplies the output shape only and is not a source, matching the C.
pub fn ggml_get_rows_back(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, shape: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(
        mod.types.ggml_is_matrix(a) and mod.types.ggml_is_vector(b) and b.type == mod.impl.ggml_c.GGML_TYPE_I32,
        "ggml_is_matrix(a) && ggml_is_vector(b) && b->type == GGML_TYPE_I32",
    );
    mod.impl.assert(
        mod.types.ggml_is_matrix(shape) and a.ne[0] == shape.ne[0],
        "ggml_is_matrix(c) && (a->ne[0] == c->ne[0])",
    );

    const result = mod.context.ggml_new_tensor_2d(ctx, mod.impl.ggml_c.GGML_TYPE_F32, shape.ne[0], shape.ne[1]);
    result.op = mod.impl.ggml_c.GGML_OP_GET_ROWS_BACK;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_set_rows` (ggml.c:4121 @1579b0254).
///
/// Writes rows of `b` into `a` at the indices in `idx`. Used to fill the KV
/// cache in place.
///
/// Note the source order: `src[0]` is the data, `src[1]` the indices, and
/// `src[2]` the destination. The C flags this as weird and legacy, and it must
/// be preserved because the backends read those slots positionally.
pub fn ggml_set_rows(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, idx: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[0] == b.ne[0], "a->ne[0] == b->ne[0]");
    mod.impl.assert(a.ne[2] == b.ne[2], "a->ne[2] == b->ne[2]");
    mod.impl.assert(a.ne[3] == b.ne[3], "a->ne[3] == b->ne[3]");
    mod.impl.assert(b.ne[1] == idx.ne[0], "b->ne[1] == c->ne[0]");
    mod.impl.assert(@rem(b.ne[2], idx.ne[1]) == 0, "b->ne[2] % c->ne[1] == 0");
    mod.impl.assert(@rem(b.ne[3], idx.ne[2]) == 0, "b->ne[3] % c->ne[2] == 0");
    mod.impl.assert(idx.ne[3] == 1, "c->ne[3] == 1");
    mod.impl.assert(
        b.type == mod.impl.ggml_c.GGML_TYPE_F32 or b.type == mod.impl.ggml_c.GGML_TYPE_F16 or b.type == mod.impl.ggml_c.GGML_TYPE_BF16,
        "b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_BF16",
    );
    mod.impl.assert(
        idx.type == mod.impl.ggml_c.GGML_TYPE_I64 or idx.type == mod.impl.ggml_c.GGML_TYPE_I32,
        "c->type == GGML_TYPE_I64 || c->type == GGML_TYPE_I32",
    );
    mod.impl.assert(mod.types.ggml_is_contiguous_rows(a), "ggml_is_contiguous_rows(a)");
    mod.impl.assert(mod.types.ggml_is_contiguous_rows(b), "ggml_is_contiguous_rows(b)");

    const result = mod.context.ggml_view_tensor(ctx, a);
    result.op = mod.impl.ggml_c.GGML_OP_SET_ROWS;
    result.src[0] = b;
    result.src[1] = idx;
    result.src[2] = a;
    return result;
}

// -----------------------------------------------------------------------------
// Diagonals

/// Ports `ggml_diag` (ggml.c:4151 @1579b0254).
///
/// Turns a row vector into a square matrix with that vector on the diagonal.
pub fn ggml_diag(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[1] == 1, "a->ne[1] == 1");

    const ne = [_]i64{ a.ne[0], a.ne[0], a.ne[2], a.ne[3] };
    const result = mod.context.ggml_new_tensor(ctx, a.type, 4, &ne);
    result.op = mod.impl.ggml_c.GGML_OP_DIAG;
    result.src[0] = a;
    return result;
}

// -----------------------------------------------------------------------------
// Clamping

/// Ports `ggml_clamp_impl` (ggml.c:4167 @1579b0254).
fn clampImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, min: f32, max: f32, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    const result = dupOrView(ctx, a, inplace);
    mod.impl.setOpParamsValue(result, [_]f32{ min, max });
    result.op = mod.impl.ggml_c.GGML_OP_CLAMP;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_clamp` (ggml.c:4184 @1579b0254).
pub fn ggml_clamp(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, min: f32, max: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return clampImpl(ctx, a, min, max, false);
}

/// Ports `ggml_clamp_inplace` (ggml.c:4192 @1579b0254).
pub fn ggml_clamp_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, min: f32, max: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return clampImpl(ctx, a, min, max, true);
}

// -----------------------------------------------------------------------------
// Softmax
//
// The attention softmax. `scale` divides the logits and `max_bias` drives ALiBi
// position bias; both live in `op_params`, and a mask can be supplied as a
// second source.

/// Ports `ggml_soft_max_impl` (ggml.c:4202 @1579b0254).
fn softMaxImpl(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    mask: ?*mod.impl.ggml_c.ggml_tensor,
    scale: f32,
    max_bias: f32,
    inplace: bool,
) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");

    if (mask) |m| {
        mod.impl.assert(
            m.type == mod.impl.ggml_c.GGML_TYPE_F16 or m.type == mod.impl.ggml_c.GGML_TYPE_F32,
            "mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32",
        );
        mod.impl.assert(mod.types.ggml_is_contiguous(m), "ggml_is_contiguous(mask)");
        mod.impl.assert(m.ne[0] == a.ne[0], "mask->ne[0] == a->ne[0]");
        // The mask may be longer than the query, which is how a shared causal
        // mask is reused across shorter batches.
        mod.impl.assert(m.ne[1] >= a.ne[1], "mask->ne[1] >= a->ne[1]");
        mod.impl.assert(@rem(a.ne[2], m.ne[2]) == 0, "a->ne[2]%mask->ne[2] == 0");
        mod.impl.assert(@rem(a.ne[3], m.ne[3]) == 0, "a->ne[3]%mask->ne[3] == 0");
    }

    // ALiBi needs a mask to know the positions it is biasing.
    if (max_bias > 0.0) mod.impl.assert(mask != null, "mask");

    const result = dupOrView(ctx, a, inplace);
    mod.impl.setOpParamsValue(result, [_]f32{ scale, max_bias });

    result.op = mod.impl.ggml_c.GGML_OP_SOFT_MAX;
    result.src[0] = a;
    result.src[1] = mask;
    return result;
}

/// Ports `ggml_soft_max` (ggml.c:4236 @1579b0254).
pub fn ggml_soft_max(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return softMaxImpl(ctx, a, null, 1.0, 0.0, false);
}

/// Ports `ggml_soft_max_inplace` (ggml.c:4242 @1579b0254).
pub fn ggml_soft_max_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return softMaxImpl(ctx, a, null, 1.0, 0.0, true);
}

/// Ports `ggml_soft_max_ext` (ggml.c:4248 @1579b0254).
pub fn ggml_soft_max_ext(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, mask: ?*mod.impl.ggml_c.ggml_tensor, scale: f32, max_bias: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return softMaxImpl(ctx, a, mask, scale, max_bias, false);
}

/// Ports `ggml_soft_max_ext_inplace` (ggml.c:4257 @1579b0254).
pub fn ggml_soft_max_ext_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, mask: ?*mod.impl.ggml_c.ggml_tensor, scale: f32, max_bias: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return softMaxImpl(ctx, a, mask, scale, max_bias, true);
}

/// Ports `ggml_soft_max_add_sinks` (ggml.c:4266 @1579b0254).
///
/// Attaches attention sinks to an existing softmax node, in `src[2]`. Mutates
/// rather than building, so it must be called on a node that is already a
/// softmax and does not already have sinks.
///
/// Passing null clears the slot and skips the checks, as the C does.
pub fn ggml_soft_max_add_sinks(a: *mod.impl.ggml_c.ggml_tensor, sinks: ?*mod.impl.ggml_c.ggml_tensor) callconv(.c) void {
    const s = sinks orelse {
        a.src[2] = null;
        return;
    };

    mod.impl.assert(a.op == mod.impl.ggml_c.GGML_OP_SOFT_MAX, "a->op == GGML_OP_SOFT_MAX");
    mod.impl.assert(a.src[2] == null, "a->src[2] == NULL");
    mod.impl.assert(mod.impl.one(mod.impl.ggml_c.ggml_tensor, a.src[0]).ne[2] == s.ne[0], "a->src[0]->ne[2] == sinks->ne[0]");
    mod.impl.assert(s.type == mod.impl.ggml_c.GGML_TYPE_F32, "sinks->type == GGML_TYPE_F32");

    a.src[2] = s;
}

/// Ports `ggml_soft_max_ext_back_impl` (ggml.c:4284 @1579b0254).
fn softMaxBackImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, scale: f32, max_bias: f32, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    const result = dupOrView(ctx, a, inplace);

    result.op = mod.impl.ggml_c.GGML_OP_SOFT_MAX_BACK;
    result.src[0] = a;
    result.src[1] = b;

    // The C writes these after setting the op, via two memcpys rather than
    // ggml_set_op_params. Same bytes either way.
    mod.impl.setOpParamsF32(result, 0, scale);
    mod.impl.setOpParamsF32(result, 1, max_bias);
    return result;
}

/// Ports `ggml_soft_max_ext_back` (ggml.c:4303 @1579b0254).
pub fn ggml_soft_max_ext_back(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, scale: f32, max_bias: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return softMaxBackImpl(ctx, a, b, scale, max_bias, false);
}

/// Ports `ggml_soft_max_ext_back_inplace` (ggml.c:4312 @1579b0254).
pub fn ggml_soft_max_ext_back_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, scale: f32, max_bias: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return softMaxBackImpl(ctx, a, b, scale, max_bias, true);
}

// -----------------------------------------------------------------------------
// Unit Tests for gathering, masking, and softmax

test "get_rows dequantizes to f32 but keeps i32 tables" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // A quantized embedding table indexed by token ids.
    const table = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_Q4_K, 256, 100);
    const ids = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_I32, 7);

    const r = ggml_get_rows(&ctx, table, ids);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_F32), r.type);
    try std.testing.expectEqual(@as(i64, 256), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 7), r.ne[1]);

    // An i32 table is the one case that keeps its type.
    const i32_table = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_I32, 8, 100);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_I32), ggml_get_rows(&ctx, i32_table, ids).type);
}

test "set_rows keeps the legacy source order" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const dst = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 64, 100);
    const data = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 64, 4);
    const idx = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_I64, 4);

    const r = ggml_set_rows(&ctx, dst, data, idx);
    // src[0]=data, src[1]=indices, src[2]=destination. Backends read these
    // positionally, so the order is load-bearing.
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, data), r.src[0]);
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, idx), r.src[1]);
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, dst), r.src[2]);
    // Writes in place, so the result views the destination.
    try std.testing.expect(mod.types.ggml_is_view(r));
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, dst), r.view_src);
}

test "diag squares a row vector" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const v = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8);

    const r = ggml_diag(&ctx, v);
    try std.testing.expectEqual(@as(i64, 8), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[1]);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_DIAG), r.op);
}

test "clamp stores both bounds" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8);

    const r = ggml_clamp(&ctx, a, -1.5, 2.5);
    try std.testing.expectEqual(@as(f32, -1.5), mod.impl.getOpParamsF32(r, 0));
    try std.testing.expectEqual(@as(f32, 2.5), mod.impl.getOpParamsF32(r, 1));
    try std.testing.expect(mod.types.ggml_is_view(ggml_clamp_inplace(&ctx, a, 0, 1)));
}

test "softmax carries scale and mask" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    // Attention logits [n_kv, n_q, n_head].
    const logits = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 64, 8, 4);

    const plain = ggml_soft_max(&ctx, logits);
    try std.testing.expectEqual(@as(f32, 1.0), mod.impl.getOpParamsF32(plain, 0));
    try std.testing.expectEqual(@as(f32, 0.0), mod.impl.getOpParamsF32(plain, 1));
    try std.testing.expect(plain.src[1] == null);

    // A mask longer than the query is allowed: a shared causal mask reused
    // across shorter batches.
    const mask = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 64, 32);
    const ext = ggml_soft_max_ext(&ctx, logits, mask, 0.125, 8.0);
    try std.testing.expectEqual(@as(f32, 0.125), mod.impl.getOpParamsF32(ext, 0));
    try std.testing.expectEqual(@as(f32, 8.0), mod.impl.getOpParamsF32(ext, 1));
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, mask), ext.src[1]);
    try std.testing.expect(mod.types.ggml_are_same_shape(ext, logits));
}

test "attention sinks attach to src[2] and clear" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const logits = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 64, 8, 4);
    const sm = ggml_soft_max(&ctx, logits);

    // One sink per head: sinks->ne[0] must match src[0]->ne[2].
    const sinks = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4);
    ggml_soft_max_add_sinks(sm, sinks);
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, sinks), sm.src[2]);

    // Null clears without checking, so it works on any node.
    ggml_soft_max_add_sinks(sm, null);
    try std.testing.expect(sm.src[2] == null);
}

// -----------------------------------------------------------------------------
// Rotary position embedding
//
// RoPE rotates each pair of dimensions by an angle derived from the token's
// position. Its configuration is unusually large -- fourteen values -- so
// `op_params` is filled as a fixed 16-slot layout that the backends index
// positionally. That layout is reproduced exactly below; a slot in the wrong
// place produces plausible-looking garbage rather than a crash.

/// The `op_params` layout shared by `GGML_OP_ROPE` and `GGML_OP_ROPE_BACK`,
/// from `ggml_rope_impl` (ggml.c:4323 @1579b0254).
///
/// Slot 0 is `n_past`, retired but still occupying its position. Slot 3 was
/// `n_ctx` and is now `no_trunc`, set later by `ggml_rope_set_truncate` (zero,
/// the default, truncates the YaRN correction bounds). Slot 15 is set later
/// by `ggml_rope_set_offset`.
const RopeParams = extern struct {
    n_past: i32 = 0,
    n_dims: i32,
    mode: i32,
    no_trunc: i32 = 0,
    n_ctx_orig: i32,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    sections: [mod.impl.ggml_c.GGML_MROPE_SECTIONS]i32,
    n_offs: i32 = 0,

    comptime {
        // The C builds this as int32_t params[16]; if the struct is any other
        // size the slot indices below have drifted.
        std.debug.assert(@sizeOf(RopeParams) == 16 * @sizeOf(i32));
    }
};

/// Ports `ggml_rope_impl` (ggml.c:4323 @1579b0254).
///
/// Parameters:
/// - `a`: the tensor to rotate.
/// - `b`: i32 vector of positions, one per token, or four per token for mrope.
/// - `freqs`: optional per-dimension frequency factors (`c` in the C).
/// - `sections`: mrope section widths; ignored unless the mode selects mrope.
///
/// Return: the rotated tensor, sharing `a`'s shape.
fn ropeImpl(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    freqs: ?*mod.impl.ggml_c.ggml_tensor,
    n_dims: c_int,
    sections: ?[*]const c_int,
    mode: c_int,
    n_ctx_orig: c_int,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    inplace: bool,
) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert((mode & 1) == 0, "mode & 1 == 1 is no longer supported");
    mod.impl.assert(mod.types.ggml_is_vector(b), "ggml_is_vector(b)");
    mod.impl.assert(b.type == mod.impl.ggml_c.GGML_TYPE_I32, "b->type == GGML_TYPE_I32");

    const mrope_used = (mode & mod.impl.ggml_c.GGML_ROPE_TYPE_MROPE) != 0;
    if (mrope_used) {
        // mrope carries four position ids per token: time plus three spatial.
        mod.impl.assert(a.ne[2] * 4 == b.ne[0], "a->ne[2] * 4 == b->ne[0]");
    } else {
        mod.impl.assert(a.ne[2] == b.ne[0], "a->ne[2] == b->ne[0]");
    }

    if (freqs) |f| {
        mod.impl.assert(f.type == mod.impl.ggml_c.GGML_TYPE_F32, "c->type == GGML_TYPE_F32");
        // One factor per rotated pair.
        mod.impl.assert(f.ne[0] >= @divTrunc(n_dims, 2), "c->ne[0] >= n_dims / 2");
    }

    const result = dupOrView(ctx, a, inplace);

    var params: RopeParams = .{
        .n_dims = n_dims,
        .mode = mode,
        .n_ctx_orig = n_ctx_orig,
        .freq_base = freq_base,
        .freq_scale = freq_scale,
        .ext_factor = ext_factor,
        .attn_factor = attn_factor,
        .beta_fast = beta_fast,
        .beta_slow = beta_slow,
        .sections = @splat(0),
    };
    // Sections are only meaningful for mrope; otherwise the slots stay zero.
    if (mrope_used) {
        if (sections) |s| {
            for (0..mod.impl.ggml_c.GGML_MROPE_SECTIONS) |i| params.sections[i] = s[i];
        }
    }
    mod.impl.setOpParamsValue(result, params);

    result.op = mod.impl.ggml_c.GGML_OP_ROPE;
    result.src[0] = a;
    result.src[1] = b;
    result.src[2] = freqs;
    return result;
}

/// Ports `ggml_rope` (ggml.c:4382 @1579b0254).
///
/// The plain form, with the defaults the original paper used.
pub fn ggml_rope(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, n_dims: c_int, mode: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ropeImpl(ctx, a, b, null, n_dims, null, mode, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0, false);
}

/// Ports `ggml_rope_inplace` (ggml.c:4435 @1579b0254).
pub fn ggml_rope_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, n_dims: c_int, mode: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ropeImpl(ctx, a, b, null, n_dims, null, mode, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0, true);
}

/// Ports `ggml_rope_ext` (ggml.c:4446 @1579b0254).
///
/// The form models actually use: every scaling knob exposed, plus optional
/// per-dimension frequency factors for YaRN-style context extension.
pub fn ggml_rope_ext(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    freqs: ?*mod.impl.ggml_c.ggml_tensor,
    n_dims: c_int,
    mode: c_int,
    n_ctx_orig: c_int,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ropeImpl(ctx, a, b, freqs, n_dims, null, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, false);
}

/// Ports `ggml_rope_ext_inplace` (ggml.c:4466 @1579b0254).
pub fn ggml_rope_ext_inplace(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    freqs: ?*mod.impl.ggml_c.ggml_tensor,
    n_dims: c_int,
    mode: c_int,
    n_ctx_orig: c_int,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ropeImpl(ctx, a, b, freqs, n_dims, null, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, true);
}

/// Ports `ggml_rope_multi` (ggml.c:4393 @1579b0254).
///
/// Multimodal rope: the head dimension is split into sections rotated by
/// different position components, so image patches carry spatial position
/// alongside sequence position.
pub fn ggml_rope_multi(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    freqs: ?*mod.impl.ggml_c.ggml_tensor,
    n_dims: c_int,
    sections: ?[*]const c_int,
    mode: c_int,
    n_ctx_orig: c_int,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ropeImpl(ctx, a, b, freqs, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, false);
}

/// Ports `ggml_rope_multi_inplace` (ggml.c:4414 @1579b0254).
pub fn ggml_rope_multi_inplace(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    freqs: ?*mod.impl.ggml_c.ggml_tensor,
    n_dims: c_int,
    sections: ?[*]const c_int,
    mode: c_int,
    n_ctx_orig: c_int,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ropeImpl(ctx, a, b, freqs, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, true);
}

/// Ports `ggml_rope_ext_back` (ggml.c:4508 @1579b0254).
///
/// Builds the forward node and flips the op, as the C does: the shape and
/// parameters are identical, only the direction differs.
pub fn ggml_rope_ext_back(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    freqs: ?*mod.impl.ggml_c.ggml_tensor,
    n_dims: c_int,
    mode: c_int,
    n_ctx_orig: c_int,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = ggml_rope_ext(ctx, a, b, freqs, n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    result.op = mod.impl.ggml_c.GGML_OP_ROPE_BACK;
    return result;
}

/// Ports `ggml_rope_multi_back` (ggml.c:4528 @1579b0254).
pub fn ggml_rope_multi_back(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    freqs: ?*mod.impl.ggml_c.ggml_tensor,
    n_dims: c_int,
    sections: ?[*]const c_int,
    mode: c_int,
    n_ctx_orig: c_int,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = ggml_rope_multi(ctx, a, b, freqs, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    result.op = mod.impl.ggml_c.GGML_OP_ROPE_BACK;
    return result;
}

/// Ports `ggml_rope_set_offset` (ggml.c:4549 @1579b0254).
///
/// Sets the position offset on an existing rope node, in the last params slot.
/// Vision mode has no offset, and the C rejects it.
pub fn ggml_rope_set_offset(a: *mod.impl.ggml_c.ggml_tensor, n_offs: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(
        a.op == mod.impl.ggml_c.GGML_OP_ROPE or a.op == mod.impl.ggml_c.GGML_OP_ROPE_BACK,
        "a->op == GGML_OP_ROPE || a->op == GGML_OP_ROPE_BACK",
    );
    mod.impl.assert(n_offs >= 0, "n_offs >= 0");

    const mode = mod.impl.getOpParamsI32(a, 2);
    mod.impl.assert(mode != mod.impl.ggml_c.GGML_ROPE_TYPE_VISION, "mode != GGML_ROPE_TYPE_VISION");

    mod.impl.setOpParamsI32(a, 15, n_offs);
    return a;
}

/// Ports `ggml_rope_yarn_corr_dim` (ggml.c:4488 @1579b0254).
fn ropeYarnCorrDim(n_dims: c_int, n_ctx_orig: c_int, n_rot: f32, base: f32) f32 {
    const dims: f32 = @floatFromInt(n_dims);
    const orig: f32 = @floatFromInt(n_ctx_orig);
    return dims * @log(orig / (n_rot * 2 * std.math.pi)) / (2 * @log(base));
}

/// Ports `ggml_rope_yarn_corr_dims` (ggml.c:4492 @1579b0254).
///
/// The dimension range over which YaRN blends between interpolated and
/// extrapolated frequencies. Below `dims[0]` the frequency is extrapolated,
/// above `dims[1]` interpolated, and between them the two are mixed. Declared
/// in `ggml-impl.h`, which is why `c_import.h` repeats its
/// prototype.
///
/// Parameters:
/// - `truncate`: round the bounds outward to whole dimensions (the default;
///   `false` keeps them fractional).
/// - `dims`: two floats, written as start and end.
pub fn ggml_rope_yarn_corr_dims(
    n_dims: c_int,
    n_ctx_orig: c_int,
    freq_base: f32,
    beta_fast: f32,
    beta_slow: f32,
    truncate: bool,
    dims: *[2]f32,
) callconv(.c) void {
    var start = ropeYarnCorrDim(n_dims, n_ctx_orig, beta_fast, freq_base);
    var end = ropeYarnCorrDim(n_dims, n_ctx_orig, beta_slow, freq_base);
    if (truncate) {
        start = @floor(start);
        end = @ceil(end);
    }
    dims[0] = @max(0, start);
    dims[1] = @min(@as(f32, @floatFromInt(n_dims - 1)), end);
}

/// Ports `ggml_rope_set_truncate` (ggml.c:4562 @1579b0254).
///
/// Slot 3 holds the negation, so the zero every rope node starts with means
/// "truncate".
pub fn ggml_rope_set_truncate(a: *mod.impl.ggml_c.ggml_tensor, truncate: bool) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(
        a.op == mod.impl.ggml_c.GGML_OP_ROPE or a.op == mod.impl.ggml_c.GGML_OP_ROPE_BACK,
        "a->op == GGML_OP_ROPE || a->op == GGML_OP_ROPE_BACK",
    );
    mod.impl.setOpParamsI32(a, 3, @intFromBool(!truncate));
    return a;
}

/// Ports `ggml_rope_get_truncate` (ggml.c:4570 @1579b0254).
///
/// Declared in `ggml-impl.h`, not `ggml.h`; exported all the same.
pub fn ggml_rope_get_truncate(a: *const mod.impl.ggml_c.ggml_tensor) callconv(.c) bool {
    mod.impl.assert(
        a.op == mod.impl.ggml_c.GGML_OP_ROPE or a.op == mod.impl.ggml_c.GGML_OP_ROPE_BACK,
        "a->op == GGML_OP_ROPE || a->op == GGML_OP_ROPE_BACK",
    );
    return mod.impl.getOpParamsI32(a, 3) == 0;
}

// -----------------------------------------------------------------------------
// Unit Tests for rope

test "rope fills the sixteen-slot parameter layout" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // [head_dim, n_head, n_tokens]
    const q = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 128, 32, 6);
    const pos = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_I32, 6);

    const r = ggml_rope(&ctx, q, pos, 128, mod.impl.ggml_c.GGML_ROPE_TYPE_NEOX);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_ROPE), r.op);
    try std.testing.expect(mod.types.ggml_are_same_shape(r, q));

    // Slot order is what the backends index by, so check it positionally.
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(r, 0)); // n_past, retired
    try std.testing.expectEqual(@as(i32, 128), mod.impl.getOpParamsI32(r, 1)); // n_dims
    try std.testing.expectEqual(@as(i32, mod.impl.ggml_c.GGML_ROPE_TYPE_NEOX), mod.impl.getOpParamsI32(r, 2));
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(r, 3)); // no_trunc: truncate by default
    try std.testing.expectEqual(@as(f32, 10000.0), mod.impl.getOpParamsF32(r, 5));
    try std.testing.expectEqual(@as(f32, 1.0), mod.impl.getOpParamsF32(r, 6)); // freq_scale
    try std.testing.expectEqual(@as(f32, 1.0), mod.impl.getOpParamsF32(r, 8)); // attn_factor
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(r, 15)); // n_offs
}

test "rope_ext records every scaling knob" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const q = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 128, 32, 6);
    const pos = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_I32, 6);
    // One frequency factor per rotated pair.
    const freqs = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 64);

    const r = ggml_rope_ext(&ctx, q, pos, freqs, 128, mod.impl.ggml_c.GGML_ROPE_TYPE_NEOX, 4096, 500000.0, 0.5, 1.0, 0.75, 32.0, 1.0);
    try std.testing.expectEqual(@as(i32, 4096), mod.impl.getOpParamsI32(r, 4)); // n_ctx_orig
    try std.testing.expectEqual(@as(f32, 500000.0), mod.impl.getOpParamsF32(r, 5));
    try std.testing.expectEqual(@as(f32, 0.5), mod.impl.getOpParamsF32(r, 6));
    try std.testing.expectEqual(@as(f32, 1.0), mod.impl.getOpParamsF32(r, 7)); // ext_factor
    try std.testing.expectEqual(@as(f32, 0.75), mod.impl.getOpParamsF32(r, 8));
    try std.testing.expectEqual(@as(f32, 32.0), mod.impl.getOpParamsF32(r, 9)); // beta_fast
    try std.testing.expectEqual(@as(f32, 1.0), mod.impl.getOpParamsF32(r, 10)); // beta_slow
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, freqs), r.src[2]);
}

test "mrope carries four positions per token and its sections" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const q = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 128, 32, 6);
    // Four ids per token: time plus three spatial.
    const pos = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_I32, 24);
    const sections = [_]c_int{ 16, 24, 24, 0 };

    const r = ggml_rope_multi(&ctx, q, pos, null, 128, &sections, mod.impl.ggml_c.GGML_ROPE_TYPE_MROPE, 4096, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
    for (sections, 0..) |want, i| {
        try std.testing.expectEqual(@as(i32, want), mod.impl.getOpParamsI32(r, 11 + i));
    }

    // Without an mrope mode the section slots must stay zero, even if given.
    const plain = ggml_rope_multi(&ctx, q, mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_I32, 6), null, 128, &sections, mod.impl.ggml_c.GGML_ROPE_TYPE_NEOX, 4096, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
    for (0..mod.impl.ggml_c.GGML_MROPE_SECTIONS) |i| {
        try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(plain, 11 + i));
    }
}

test "rope_set_offset writes the last slot without disturbing the rest" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const q = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 128, 32, 6);
    const pos = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_I32, 6);

    const r = ggml_rope(&ctx, q, pos, 128, mod.impl.ggml_c.GGML_ROPE_TYPE_NEOX);
    _ = ggml_rope_set_offset(r, 17);
    try std.testing.expectEqual(@as(i32, 17), mod.impl.getOpParamsI32(r, 15));
    try std.testing.expectEqual(@as(i32, 128), mod.impl.getOpParamsI32(r, 1));
    try std.testing.expectEqual(@as(f32, 10000.0), mod.impl.getOpParamsF32(r, 5));
}

test "rope back flips the op but keeps the parameters" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const q = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 128, 32, 6);
    const pos = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_I32, 6);

    const r = ggml_rope_ext_back(&ctx, q, pos, null, 128, mod.impl.ggml_c.GGML_ROPE_TYPE_NEOX, 4096, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_ROPE_BACK), r.op);
    try std.testing.expectEqual(@as(i32, 128), mod.impl.getOpParamsI32(r, 1));
    // set_offset accepts ROPE_BACK too.
    _ = ggml_rope_set_offset(r, 3);
    try std.testing.expectEqual(@as(i32, 3), mod.impl.getOpParamsI32(r, 15));
}

test "yarn correction dims stay inside the dimension range" {
    var dims: [2]f32 = undefined;
    ggml_rope_yarn_corr_dims(128, 4096, 10000.0, 32.0, 1.0, true, &dims);

    // Clamped to [0, n_dims-1], and start must not exceed end.
    try std.testing.expect(dims[0] >= 0);
    try std.testing.expect(dims[1] <= 127);
    try std.testing.expect(dims[0] <= dims[1]);

    // A tiny context drives the correction dim negative, which must clamp to 0.
    ggml_rope_yarn_corr_dims(128, 1, 10000.0, 32.0, 1.0, true, &dims);
    try std.testing.expectEqual(@as(f32, 0), dims[0]);

    // Truncation rounds outward: the truncated bounds are whole numbers and
    // contain the untruncated ones.
    var exact: [2]f32 = undefined;
    ggml_rope_yarn_corr_dims(128, 4096, 10000.0, 32.0, 1.0, false, &exact);
    ggml_rope_yarn_corr_dims(128, 4096, 10000.0, 32.0, 1.0, true, &dims);
    try std.testing.expectEqual(@floor(exact[0]), dims[0]);
    try std.testing.expectEqual(@ceil(exact[1]), dims[1]);
    try std.testing.expect(exact[0] != dims[0]);
}

test "rope_set_truncate stores the negation in slot 3" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const q = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 128, 32, 6);
    const pos = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_I32, 6);

    const r = ggml_rope(&ctx, q, pos, 128, mod.impl.ggml_c.GGML_ROPE_TYPE_NEOX);
    try std.testing.expect(ggml_rope_get_truncate(r));
    _ = ggml_rope_set_truncate(r, false);
    try std.testing.expectEqual(@as(i32, 1), mod.impl.getOpParamsI32(r, 3));
    try std.testing.expect(!ggml_rope_get_truncate(r));
    _ = ggml_rope_set_truncate(r, true);
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(r, 3));
}

// -----------------------------------------------------------------------------
// Convolution
//
// Most of these are composites: they build a subgraph out of ops already
// defined above rather than introducing an op code of their own. `ggml_conv_1d`
// for instance is im2col, then a matmul, then two reshapes. Only `im2col`,
// `col2im_1d`, `conv_transpose_1d` and the direct variants are real op codes.

/// Ports `ggml_calc_conv_output_size` (ggml.c:4575 @1579b0254).
fn convOutputSize(ins: i64, ks: i64, s: c_int, p: c_int, d: c_int) i64 {
    return @divTrunc(ins + 2 * p - @as(i64, d) * (ks - 1) - 1, @as(i64, s)) + 1;
}

/// Ports `ggml_calc_conv_transpose_1d_output_size` (ggml.c:4751 @1579b0254).
fn convTranspose1dOutputSize(ins: i64, ks: i64, s: c_int, p: c_int, d: c_int) i64 {
    return (ins - 1) * s - 2 * p + @as(i64, d) * (ks - 1) + 1;
}

/// The intermediate type im2col produces for a convolution.
///
/// f16 normally, but bf16 kernels go through f32: there is no bf16 matmul path
/// to feed. Mirrors the ternary the C repeats at every conv site.
fn im2colType(a: *const mod.impl.ggml_c.ggml_tensor) mod.impl.ggml_c.enum_ggml_type {
    return if (a.type == mod.impl.ggml_c.GGML_TYPE_BF16) mod.impl.ggml_c.GGML_TYPE_F32 else mod.impl.ggml_c.GGML_TYPE_F16;
}

/// Ports `ggml_im2col` (ggml.c:4583 @1579b0254).
///
/// Rearranges overlapping patches into rows so a convolution becomes a matrix
/// multiply:
///
///     a (kernel) [OC, IC, KH, KW], b (image) [N, IC, IH, IW]
///     result                       [N, OH, OW, IC*KH*KW]
///
/// Parameters:
/// - `s0`, `s1`: stride, `p0`, `p1`: padding, `d0`, `d1`: dilation.
/// - `is_2D`: false collapses the vertical dimension for 1-D convolution.
/// - `dst_type`: the intermediate type, chosen by the caller.
pub fn ggml_im2col(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    s0: c_int,
    s1: c_int,
    p0: c_int,
    p1: c_int,
    d0: c_int,
    d1: c_int,
    is_2D: bool,
    dst_type: mod.impl.ggml_c.enum_ggml_type,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    if (is_2D) {
        mod.impl.assert(a.ne[2] == b.ne[2], "a->ne[2] == b->ne[2]");
    } else {
        mod.impl.assert(b.ne[1] == a.ne[1], "b->ne[1] == a->ne[1]");
        mod.impl.assert(b.ne[3] == 1, "b->ne[3] == 1");
    }

    const oh: i64 = if (is_2D) convOutputSize(b.ne[1], a.ne[1], s1, p1, d1) else 0;
    const ow: i64 = convOutputSize(b.ne[0], a.ne[0], s0, p0, d0);

    mod.impl.assert(!is_2D or oh > 0, "b too small compared to a");
    mod.impl.assert(ow > 0, "b too small compared to a");

    const ne = [_]i64{
        if (is_2D) a.ne[2] * a.ne[1] * a.ne[0] else a.ne[1] * a.ne[0],
        ow,
        if (is_2D) oh else b.ne[2],
        if (is_2D) b.ne[3] else 1,
    };

    const result = mod.context.ggml_new_tensor(ctx, dst_type, 4, &ne);
    mod.impl.setOpParamsValue(result, [_]i32{ s0, s1, p0, p1, d0, d1, if (is_2D) 1 else 0 });

    result.op = mod.impl.ggml_c.GGML_OP_IM2COL;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_im2col_back` (ggml.c:4627 @1579b0254).
///
/// The gradient of `im2col`. The output shape cannot be derived from the
/// inputs, so the caller supplies it.
pub fn ggml_im2col_back(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    ne: [*]const i64,
    s0: c_int,
    s1: c_int,
    p0: c_int,
    p1: c_int,
    d0: c_int,
    d1: c_int,
    is_2D: bool,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, ne);
    mod.impl.setOpParamsValue(result, [_]i32{ s0, s1, p0, p1, d0, d1, if (is_2D) 1 else 0 });

    result.op = mod.impl.ggml_c.GGML_OP_IM2COL_BACK;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_conv_1d` (ggml.c:4652 @1579b0254).
///
/// im2col, then one matmul, then a reshape and a permute back to [N, OC, OL].
/// No op code of its own. The matmul's rows come out as [OC, N, OL], so it is
/// reshaped to that and permuted to [N, OC, OL].
pub fn ggml_conv_1d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, s0: c_int, p0: c_int, d0: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    // [N, OL, IC * K]
    const im2col = ggml_im2col(ctx, a, b, s0, 0, p0, 0, d0, 0, false, im2colType(a));

    const result = ggml_mul_mat(
        ctx,
        // [N, OL, IC*K] => [N*OL, IC*K]
        ggml_reshape_2d(ctx, im2col, im2col.ne[0], im2col.ne[2] * im2col.ne[1]),
        // [OC, IC, K] => [OC, IC*K]
        ggml_reshape_2d(ctx, a, a.ne[0] * a.ne[1], a.ne[2]),
    );

    // [OC, N, OL]
    const r3 = ggml_reshape_3d(ctx, result, im2col.ne[1], im2col.ne[2], a.ne[2]);
    // [N, OC, OL]
    return ggml_cont(ctx, ggml_permute(ctx, r3, 0, 2, 1, 3));
}

/// Ports `ggml_conv_1d_ph` (ggml.c:4674 @1579b0254).
///
/// "Padded half": padding chosen so the output length matches the input.
pub fn ggml_conv_1d_ph(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, s: c_int, d: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ggml_conv_1d(ctx, a, b, s, @intCast(@divTrunc(a.ne[0], 2)), d);
}

/// Ports `ggml_conv_1d_dw` (ggml.c:4685 @1579b0254).
///
/// Depthwise: each channel is convolved by its own kernel, so there is no
/// summation across channels and the matmul is smaller.
pub fn ggml_conv_1d_dw(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, s0: c_int, p0: c_int, d0: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const new_b = ggml_reshape_4d(ctx, b, b.ne[0], 1, b.ne[1], b.ne[2]);
    const im2col = ggml_im2col(ctx, a, new_b, s0, 0, p0, 0, d0, 0, false, im2colType(a));
    const result = ggml_mul_mat(ctx, im2col, a);
    return ggml_reshape_3d(ctx, result, result.ne[0], result.ne[2], 1);
}

/// Ports `ggml_conv_1d_dw_ph` (ggml.c:4705 @1579b0254).
pub fn ggml_conv_1d_dw_ph(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, s0: c_int, d0: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ggml_conv_1d_dw(ctx, a, b, s0, @intCast(@divTrunc(a.ne[0], 2)), d0);
}

/// Ports `ggml_col2im_1d` (ggml.c:4716 @1579b0254).
///
/// Folds overlapping columns back into a signal, summing where they overlap.
/// The input's first dimension packs `oc` blocks of kernel taps, so it must
/// divide evenly.
pub fn ggml_col2im_1d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, s0: c_int, oc: c_int, p0: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_matrix(a), "ggml_is_matrix(a)");
    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");
    mod.impl.assert(
        a.type == mod.impl.ggml_c.GGML_TYPE_F32 or a.type == mod.impl.ggml_c.GGML_TYPE_F16 or a.type == mod.impl.ggml_c.GGML_TYPE_BF16,
        "a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16",
    );
    mod.impl.assert(s0 > 0, "s0 > 0");
    mod.impl.assert(oc > 0, "oc > 0");
    mod.impl.assert(p0 >= 0, "p0 >= 0");

    const k_oc = a.ne[0];
    const t_in = a.ne[1];
    const k = @divTrunc(k_oc, oc);
    const t_out = (t_in - 1) * s0 + k - 2 * p0;

    mod.impl.assert(k_oc == k * oc, "a->ne[0] must be a whole number of oc blocks");
    mod.impl.assert(k > 0 and t_out > 0, "K > 0 && T_out > 0");

    const ne = [_]i64{ t_out, oc, 1, 1 };
    const result = mod.context.ggml_new_tensor(ctx, a.type, 2, &ne);
    mod.impl.setOpParamsValue(result, [_]i32{ s0, oc, p0 });

    result.op = mod.impl.ggml_c.GGML_OP_COL2IM_1D;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_conv_transpose_1d` (ggml.c:4755 @1579b0254).
///
/// Padding and dilation are asserted away rather than supported; the C takes
/// the arguments only to keep the signature stable.
pub fn ggml_conv_transpose_1d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, s0: c_int, p0: c_int, d0: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_matrix(b), "ggml_is_matrix(b)");
    mod.impl.assert(a.ne[2] == b.ne[1], "a->ne[2] == b->ne[1]");
    mod.impl.assert(a.ne[3] == 1, "a->ne[3] == 1");
    mod.impl.assert(p0 == 0, "p0 == 0");
    mod.impl.assert(d0 == 1, "d0 == 1");

    const ne = [_]i64{
        convTranspose1dOutputSize(b.ne[0], a.ne[0], s0, 0, 1),
        a.ne[1],
        b.ne[2],
        1,
    };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
    mod.impl.setOpParamsValue(result, [_]i32{ s0, p0, d0 });

    result.op = mod.impl.ggml_c.GGML_OP_CONV_TRANSPOSE_1D;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

// -----------------------------------------------------------------------------
// Unit Tests for convolution

test "im2col shape follows the convolution output formula" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // kernel [KW, KH, IC, OC] = [3, 3, 4, 8]; image [IW, IH, IC, N] = [16, 16, 4, 1]
    const kernel = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 3, 3, 4, 8);
    const image = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 16, 4, 1);

    // stride 1, pad 1, dilation 1 keeps the spatial size: (16 + 2 - 2 - 1)/1 + 1 = 16.
    const r = ggml_im2col(&ctx, kernel, image, 1, 1, 1, 1, 1, 1, true, mod.impl.ggml_c.GGML_TYPE_F16);
    try std.testing.expectEqual(@as(i64, 3 * 3 * 4), r.ne[0]); // IC*KH*KW
    try std.testing.expectEqual(@as(i64, 16), r.ne[1]); // OW
    try std.testing.expectEqual(@as(i64, 16), r.ne[2]); // OH

    // stride 2 halves it: (16 + 2 - 2 - 1)/2 + 1 = 8.
    const strided = ggml_im2col(&ctx, kernel, image, 2, 2, 1, 1, 1, 1, true, mod.impl.ggml_c.GGML_TYPE_F16);
    try std.testing.expectEqual(@as(i64, 8), strided.ne[1]);
    try std.testing.expectEqual(@as(i64, 8), strided.ne[2]);

    // All six geometry values plus the 2-D flag are recorded for the backend.
    try std.testing.expectEqual(@as(i32, 2), mod.impl.getOpParamsI32(strided, 0));
    try std.testing.expectEqual(@as(i32, 1), mod.impl.getOpParamsI32(strided, 2));
    try std.testing.expectEqual(@as(i32, 1), mod.impl.getOpParamsI32(strided, 6));
}

test "conv_1d builds a subgraph rather than its own op" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // kernel [K, IC, OC] = [3, 4, 8]; signal [L, IC, N] = [32, 4, 1]
    const kernel = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 3, 4, 8);
    const signal = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 32, 4, 1);

    const r = ggml_conv_1d(&ctx, kernel, signal, 1, 1, 1);
    // The last node is the cont after the permute, not a conv op: this is a
    // composite.
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_CONT), r.op);
    try std.testing.expectEqual(@as(i64, 32), r.ne[0]); // OL, padding preserves length
    try std.testing.expectEqual(@as(i64, 8), r.ne[1]); // OC

    // Padded-half picks the padding that preserves length.
    const ph = ggml_conv_1d_ph(&ctx, kernel, signal, 1, 1);
    try std.testing.expectEqual(@as(i64, 32), ph.ne[0]);
}

test "bf16 kernels go through f32 rather than f16" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const f16_kernel = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 3, 4, 8);
    const bf16_kernel = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_BF16, 3, 4, 8);

    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_F16), im2colType(f16_kernel));
    // There is no bf16 matmul path to feed, so the intermediate widens.
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_F32), im2colType(bf16_kernel));
}

test "col2im_1d inverts the column packing" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // 24 = K(3) * oc(8) taps per column, 10 columns.
    const cols = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 24, 10);
    const r = ggml_col2im_1d(&ctx, cols, 2, 8, 1);

    // T_out = (10-1)*2 + 3 - 2*1 = 19
    try std.testing.expectEqual(@as(i64, 19), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[1]);
    try std.testing.expectEqual(@as(i32, 2), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(i32, 8), mod.impl.getOpParamsI32(r, 1));
    try std.testing.expectEqual(@as(i32, 1), mod.impl.getOpParamsI32(r, 2));
}

test "conv_transpose_1d grows the signal" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // kernel [K, OC, IC] = [4, 8, 4]; signal [L, IC] = [10, 4]
    const kernel = mod.context.ggml_new_tensor_3d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, 8, 4);
    const signal = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 10, 4);

    // (10-1)*2 - 0 + 1*(4-1) + 1 = 22
    const r = ggml_conv_transpose_1d(&ctx, kernel, signal, 2, 0, 1);
    try std.testing.expectEqual(@as(i64, 22), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[1]);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_CONV_TRANSPOSE_1D), r.op);
}

test "convolution output size matches the formula" {
    // The identity every conv shape here depends on.
    try std.testing.expectEqual(@as(i64, 16), convOutputSize(16, 3, 1, 1, 1));
    try std.testing.expectEqual(@as(i64, 14), convOutputSize(16, 3, 1, 0, 1));
    try std.testing.expectEqual(@as(i64, 8), convOutputSize(16, 3, 2, 1, 1));
    // Dilation widens the effective kernel: 3 taps at dilation 2 spans 5.
    try std.testing.expectEqual(@as(i64, 12), convOutputSize(16, 3, 1, 0, 2));
    try std.testing.expectEqual(@as(i64, 22), convTranspose1dOutputSize(10, 4, 2, 0, 1));
}

// -----------------------------------------------------------------------------
// Two- and three-dimensional convolution
//
// Two families here. The `_direct` variants have op codes of their own and let
// a backend implement the convolution however it likes. Everything else is a
// composite over im2col and matmul, which is what runs when a backend has no
// direct kernel.

/// Ports `ggml_conv_2d` (ggml.c:4790 @1579b0254).
///
/// The matmul leaves the result as [OC, N, OH, OW], so it ends with a permute
/// and a `cont` to reach [N, OC, OH, OW]. That copy is why the `_direct`
/// variant exists.
pub fn ggml_conv_2d(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    s0: c_int,
    s1: c_int,
    p0: c_int,
    p1: c_int,
    d0: c_int,
    d1: c_int,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    // [N, OH, OW, IC*KH*KW]
    const im2col = ggml_im2col(ctx, a, b, s0, s1, p0, p1, d0, d1, true, im2colType(a));

    var result = ggml_mul_mat(
        ctx,
        ggml_reshape_2d(ctx, im2col, im2col.ne[0], im2col.ne[3] * im2col.ne[2] * im2col.ne[1]),
        ggml_reshape_2d(ctx, a, a.ne[0] * a.ne[1] * a.ne[2], a.ne[3]),
    );

    result = ggml_reshape_4d(ctx, result, im2col.ne[1], im2col.ne[2], im2col.ne[3], a.ne[3]);
    return ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2));
}

/// Ports `ggml_conv_2d_sk_p0` (ggml.c:4901 @1579b0254).
///
/// Stride equal to the kernel, no padding: tiles the input into
/// non-overlapping patches. This is how vision transformers embed patches.
pub fn ggml_conv_2d_sk_p0(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ggml_conv_2d(ctx, a, b, @intCast(a.ne[0]), @intCast(a.ne[1]), 0, 0, 1, 1);
}

/// Ports `ggml_conv_2d_s1_ph` (ggml.c:4910 @1579b0254).
///
/// Stride one, padding half the kernel: preserves the spatial size.
pub fn ggml_conv_2d_s1_ph(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ggml_conv_2d(ctx, a, b, 1, 1, @intCast(@divTrunc(a.ne[0], 2)), @intCast(@divTrunc(a.ne[1], 2)), 1, 1);
}

/// Ports `ggml_conv_2d_dw` (ggml.c:4919 @1579b0254).
///
/// Depthwise: one kernel per channel, no summation across channels. Both
/// kernel and input are reshaped to fold the channel dimension into the batch,
/// so a single grouped matmul does the work.
pub fn ggml_conv_2d_dw(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    s0: c_int,
    s1: c_int,
    p0: c_int,
    p1: c_int,
    d0: c_int,
    d1: c_int,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    var new_a = ggml_reshape_4d(ctx, a, a.ne[0], a.ne[1], 1, a.ne[2] * a.ne[3]);
    const im2col = ggml_im2col(
        ctx,
        new_a,
        ggml_reshape_4d(ctx, b, b.ne[0], b.ne[1], 1, b.ne[2] * b.ne[3]),
        s0,
        s1,
        p0,
        p1,
        d0,
        d1,
        true,
        im2colType(a),
    );
    // [N*IC, OH, OW, KH*KW] => [N, IC, OH*OW, KH*KW]
    const new_b = ggml_reshape_4d(ctx, im2col, im2col.ne[0], im2col.ne[2] * im2col.ne[1], b.ne[2], b.ne[3]);

    // [OC, 1, KH, KW] => [1, OC, 1, KH*KW]
    new_a = ggml_reshape_4d(ctx, new_a, new_a.ne[0] * new_a.ne[1], new_a.ne[2], new_a.ne[3], 1);
    const result = ggml_mul_mat(ctx, new_a, new_b);
    return ggml_reshape_4d(ctx, result, im2col.ne[1], im2col.ne[2], b.ne[2], b.ne[3]);
}

/// Ports `ggml_conv_2d_dw_direct` (ggml.c:4944 @1579b0254).
///
/// A real op code, so no im2col buffer is materialised.
///
/// When the input is in channels-first (CWHN) order the result is given the
/// same permuted strides, so the layout survives the op rather than forcing a
/// copy on either side.
pub fn ggml_conv_2d_dw_direct(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    stride0: c_int,
    stride1: c_int,
    pad0: c_int,
    pad1: c_int,
    dilation0: c_int,
    dilation1: c_int,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[2] == 1, "a->ne[2] == 1");
    mod.impl.assert(a.ne[3] == b.ne[2], "a->ne[3] == b->ne[2]");

    const ne = [_]i64{
        convOutputSize(b.ne[0], a.ne[0], stride0, pad0, dilation0),
        convOutputSize(b.ne[1], a.ne[1], stride1, pad1, dilation1),
        b.ne[2],
        b.ne[3],
    };
    const result = mod.context.ggml_new_tensor(ctx, b.type, 4, &ne);

    if (mod.types.ggml_is_contiguous_channels(b)) {
        const type_size = mod.types.ggml_type_size(result.type);
        mod.impl.assert(mod.types.ggml_blck_size(result.type) == 1, "ggml_blck_size(result->type) == 1");
        result.nb[0] = @as(usize, @intCast(result.ne[2])) * type_size;
        result.nb[1] = @as(usize, @intCast(result.ne[0])) * result.nb[0];
        result.nb[2] = type_size;
    }

    mod.impl.setOpParamsValue(result, [_]i32{ stride0, stride1, pad0, pad1, dilation0, dilation1 });

    result.op = mod.impl.ggml_c.GGML_OP_CONV_2D_DW;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_conv_2d_direct` (ggml.c:4984 @1579b0254).
///
/// Note the result takes `b`'s type, not f32: a direct kernel writes in the
/// input's precision.
pub fn ggml_conv_2d_direct(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    s0: c_int,
    s1: c_int,
    p0: c_int,
    p1: c_int,
    d0: c_int,
    d1: c_int,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[2] == b.ne[2], "a->ne[2] == b->ne[2]");

    const ne = [_]i64{
        convOutputSize(b.ne[0], a.ne[0], s0, p0, d0),
        convOutputSize(b.ne[1], a.ne[1], s1, p1, d1),
        a.ne[3],
        b.ne[3],
    };
    const result = mod.context.ggml_new_tensor(ctx, b.type, 4, &ne);

    mod.impl.setOpParamsI32(result, 0, s0);
    mod.impl.setOpParamsI32(result, 1, s1);
    mod.impl.setOpParamsI32(result, 2, p0);
    mod.impl.setOpParamsI32(result, 3, p1);
    mod.impl.setOpParamsI32(result, 4, d0);
    mod.impl.setOpParamsI32(result, 5, d1);

    result.op = mod.impl.ggml_c.GGML_OP_CONV_2D;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_im2col_3d` (ggml.c:4817 @1579b0254).
///
/// The 3-D counterpart of `im2col`. Channels are folded into the batch
/// dimension of both operands, so `IC` has to be passed explicitly to recover
/// the real batch and output-channel counts.
pub fn ggml_im2col_3d(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    ic: i64,
    s0: c_int,
    s1: c_int,
    s2: c_int,
    p0: c_int,
    p1: c_int,
    p2: c_int,
    d0: c_int,
    d1: c_int,
    d2: c_int,
    dst_type: mod.impl.ggml_c.enum_ggml_type,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const n = @divTrunc(b.ne[3], ic);
    const od = convOutputSize(b.ne[2], a.ne[2], s2, p2, d2);
    const oh = convOutputSize(b.ne[1], a.ne[1], s1, p1, d1);
    const ow = convOutputSize(b.ne[0], a.ne[0], s0, p0, d0);

    mod.impl.assert(od > 0, "b too small compared to a");
    mod.impl.assert(oh > 0, "b too small compared to a");
    mod.impl.assert(ow > 0, "b too small compared to a");

    const ne = [_]i64{ a.ne[0] * a.ne[1] * a.ne[2] * ic, ow, oh, od * n };
    const result = mod.context.ggml_new_tensor(ctx, dst_type, 4, &ne);
    mod.impl.setOpParamsValue(result, [_]i32{ s0, s1, s2, p0, p1, p2, d0, d1, d2, @intCast(ic) });

    result.op = mod.impl.ggml_c.GGML_OP_IM2COL_3D;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_conv_3d` (ggml.c:4867 @1579b0254).
///
/// Composite, like `ggml_conv_2d`: im2col_3d, matmul, then reshapes and a
/// permute to get the depth and channel dimensions back in order.
pub fn ggml_conv_3d(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    ic: i64,
    s0: c_int,
    s1: c_int,
    s2: c_int,
    p0: c_int,
    p1: c_int,
    p2: c_int,
    d0: c_int,
    d1: c_int,
    d2: c_int,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const im2col = ggml_im2col_3d(ctx, a, b, ic, s0, s1, s2, p0, p1, p2, d0, d1, d2, im2colType(a));

    const oc = @divTrunc(a.ne[3], ic);
    const n = @divTrunc(b.ne[3], ic);

    var result = ggml_mul_mat(
        ctx,
        ggml_reshape_2d(ctx, im2col, im2col.ne[0], im2col.ne[3] * im2col.ne[2] * im2col.ne[1]),
        ggml_reshape_2d(ctx, a, a.ne[0] * a.ne[1] * a.ne[2] * ic, oc),
    );

    const od = @divTrunc(im2col.ne[3], n);
    result = ggml_reshape_4d(ctx, result, im2col.ne[1] * im2col.ne[2], od, n, oc);
    result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2));
    return ggml_reshape_4d(ctx, result, im2col.ne[1], im2col.ne[2], od, oc * n);
}

/// Ports `ggml_conv_3d_direct` (ggml.c:5022 @1579b0254).
pub fn ggml_conv_3d_direct(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    s0: c_int,
    s1: c_int,
    s2: c_int,
    p0: c_int,
    p1: c_int,
    p2: c_int,
    d0: c_int,
    d1: c_int,
    d2: c_int,
    n_channels: c_int,
    n_batch: c_int,
    n_channels_out: c_int,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[3] == @as(i64, n_channels) * n_channels_out, "a->ne[3] == c * oc");
    mod.impl.assert(b.ne[3] == @as(i64, n_channels) * n_batch, "b->ne[3] == c * n");

    const ne = [_]i64{
        convOutputSize(b.ne[0], a.ne[0], s0, p0, d0),
        convOutputSize(b.ne[1], a.ne[1], s1, p1, d1),
        convOutputSize(b.ne[2], a.ne[2], s2, p2, d2),
        @as(i64, n_channels_out) * n_batch,
    };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);

    const params = [_]i32{ s0, s1, s2, p0, p1, p2, d0, d1, d2, n_channels, n_batch, n_channels_out };
    for (params, 0..) |v, i| mod.impl.setOpParamsI32(result, i, v);

    result.op = mod.impl.ggml_c.GGML_OP_CONV_3D;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

/// Ports `ggml_calc_conv_transpose_output_size` (ggml.c:5072 @1579b0254).
fn convTransposeOutputSize(ins: i64, ks: i64, s: c_int, p: c_int) i64 {
    return (ins - 1) * s - 2 * p + ks;
}

/// Ports `ggml_conv_transpose_2d_p0` (ggml.c:5076 @1579b0254).
///
/// Zero padding only, which is what the `_p0` names.
pub fn ggml_conv_transpose_2d_p0(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, stride: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[3] == b.ne[2], "a->ne[3] == b->ne[2]");

    const ne = [_]i64{
        convTransposeOutputSize(b.ne[0], a.ne[0], stride, 0),
        convTransposeOutputSize(b.ne[1], a.ne[1], stride, 0),
        a.ne[2],
        b.ne[3],
    };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
    mod.impl.setOpParamsI32(result, 0, stride);

    result.op = mod.impl.ggml_c.GGML_OP_CONV_TRANSPOSE_2D;
    result.src[0] = a;
    result.src[1] = b;
    return result;
}

// -----------------------------------------------------------------------------
// Pooling

/// Ports `ggml_calc_pool_output_size` (ggml.c:5102 @1579b0254).
///
/// Padding is a float here, not an int, because `ggml_pool_2d` accepts
/// fractional padding. The division still truncates, matching the C.
fn poolOutputSize(ins: i64, ks: c_int, s: c_int, p: f32) i64 {
    const padded = @as(f32, @floatFromInt(ins)) + 2 * p - @as(f32, @floatFromInt(ks));
    return @as(i64, @intFromFloat(padded / @as(f32, @floatFromInt(s)))) + 1;
}

/// Ports `ggml_pool_1d` (ggml.c:5108 @1579b0254).
pub fn ggml_pool_1d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, op: mod.impl.ggml_c.enum_ggml_op_pool, k0: c_int, s0: c_int, p0: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{
        poolOutputSize(a.ne[0], k0, s0, @floatFromInt(p0)),
        a.ne[1],
        a.ne[2],
        a.ne[3],
    };
    mod.impl.assert(ne[0] > 0, "ne[0] > 0");

    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
    mod.impl.setOpParamsValue(result, [_]i32{ @intCast(op), k0, s0, p0 });

    result.op = mod.impl.ggml_c.GGML_OP_POOL_1D;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_pool_2d` (ggml.c:5136 @1579b0254).
///
/// The padding arguments are floats but land in `op_params` as i32, truncated,
/// which is what the C's brace-initialised `int32_t params[]` does.
pub fn ggml_pool_2d(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    op: mod.impl.ggml_c.enum_ggml_op_pool,
    k0: c_int,
    k1: c_int,
    s0: c_int,
    s1: c_int,
    p0: f32,
    p1: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const ne = [_]i64{
        poolOutputSize(a.ne[0], k0, s0, p0),
        poolOutputSize(a.ne[1], k1, s1, p1),
        a.ne[2],
        a.ne[3],
    };
    mod.impl.assert(ne[0] > 0, "ne[0] > 0");
    mod.impl.assert(ne[1] > 0, "ne[1] > 0");

    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
    mod.impl.setOpParamsValue(result, [_]i32{
        @intCast(op),      k0,                k1, s0, s1,
        @intFromFloat(p0), @intFromFloat(p1),
    });

    result.op = mod.impl.ggml_c.GGML_OP_POOL_2D;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_pool_2d_back` (ggml.c:5167 @1579b0254).
///
/// `af` is the forward pass's input, needed because max pooling has to know
/// which element won in order to route the gradient to it.
pub fn ggml_pool_2d_back(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    af: *mod.impl.ggml_c.ggml_tensor,
    op: mod.impl.ggml_c.enum_ggml_op_pool,
    k0: c_int,
    k1: c_int,
    s0: c_int,
    s1: c_int,
    p0: f32,
    p1: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &af.ne);
    mod.impl.setOpParamsValue(result, [_]i32{
        @intCast(op),      k0,                k1, s0, s1,
        @intFromFloat(p0), @intFromFloat(p1),
    });

    result.op = mod.impl.ggml_c.GGML_OP_POOL_2D_BACK;
    result.src[0] = a;
    result.src[1] = af;
    return result;
}

// -----------------------------------------------------------------------------
// Unit Tests for 2-D convolution and pooling

test "conv_2d composite ends in a contiguous permute" {
    var buf: [1 << 17]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // kernel [KW, KH, IC, OC]; image [IW, IH, IC, N]
    const kernel = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 3, 3, 4, 8);
    const image = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 16, 4, 2);

    const r = ggml_conv_2d(&ctx, kernel, image, 1, 1, 1, 1, 1, 1);
    // The matmul leaves [OC, N, OH, OW], so the graph ends with a cont over a
    // permute rather than a conv op.
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_CONT), r.op);
    try std.testing.expectEqual(@as(i64, 16), r.ne[0]); // OW
    try std.testing.expectEqual(@as(i64, 16), r.ne[1]); // OH
    try std.testing.expectEqual(@as(i64, 8), r.ne[2]); // OC
    try std.testing.expectEqual(@as(i64, 2), r.ne[3]); // N
}

test "conv_2d_direct has its own op and keeps the input type" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const kernel = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 3, 3, 4, 8);
    const image = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 16, 16, 4, 2);

    const r = ggml_conv_2d_direct(&ctx, kernel, image, 1, 1, 1, 1, 1, 1);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_CONV_2D), r.op);
    // Direct kernels write in the input's precision, not f32.
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_F16), r.type);
    try std.testing.expectEqual(@as(i64, 16), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[2]);
    // All six geometry values, in order.
    for ([_]i32{ 1, 1, 1, 1, 1, 1 }, 0..) |want, i| {
        try std.testing.expectEqual(want, mod.impl.getOpParamsI32(r, i));
    }
}

test "patch embedding tiles the image" {
    var buf: [1 << 17]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // A 14x14 patch kernel over a 224x224 image gives a 16x16 grid.
    const kernel = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 14, 14, 3, 768);
    const image = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 224, 224, 3, 1);

    const r = ggml_conv_2d_sk_p0(&ctx, kernel, image);
    try std.testing.expectEqual(@as(i64, 16), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 16), r.ne[1]);
    try std.testing.expectEqual(@as(i64, 768), r.ne[2]);

    // Stride-1 half-padding preserves the spatial size instead.
    const k3 = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 3, 3, 3, 16);
    const small = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 32, 32, 3, 1);
    const same = ggml_conv_2d_s1_ph(&ctx, k3, small);
    try std.testing.expectEqual(@as(i64, 32), same.ne[0]);
    try std.testing.expectEqual(@as(i64, 32), same.ne[1]);
}

test "depthwise direct conv preserves a channels-first layout" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const kernel = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 3, 3, 1, 8);
    const plain = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 16, 8, 1);

    const r = ggml_conv_2d_dw_direct(&ctx, kernel, plain, 1, 1, 1, 1, 1, 1);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_CONV_2D_DW), r.op);
    try std.testing.expectEqual(@as(i64, 8), r.ne[2]); // channels pass through
    // A contiguous input yields a contiguous result.
    try std.testing.expect(mod.types.ggml_is_contiguous(r));

    // A CWHN input makes the result carry the same permuted strides, so the
    // layout survives instead of forcing a copy. Built by hand rather than via
    // permute, because ggml_is_contiguous_channels wants this exact stride
    // shape: channels innermost, nb[2] equal to one element.
    const permuted = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 16, 8, 1);
    permuted.nb[0] = 8 * 4;
    permuted.nb[1] = 16 * permuted.nb[0];
    permuted.nb[2] = 4;
    try std.testing.expect(mod.types.ggml_is_contiguous_channels(permuted));
    const rp = ggml_conv_2d_dw_direct(&ctx, kernel, permuted, 1, 1, 1, 1, 1, 1);
    try std.testing.expectEqual(@as(usize, 4), rp.nb[2]);
    try std.testing.expect(mod.types.ggml_is_contiguous_channels(rp));
}

test "pooling shrinks by the pool formula" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 32, 32, 8, 1);

    // 2x2 stride 2 halves both spatial dimensions and leaves channels alone.
    const p = ggml_pool_2d(&ctx, a, mod.impl.ggml_c.GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
    try std.testing.expectEqual(@as(i64, 16), p.ne[0]);
    try std.testing.expectEqual(@as(i64, 16), p.ne[1]);
    try std.testing.expectEqual(@as(i64, 8), p.ne[2]);
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_OP_POOL_MAX)), mod.impl.getOpParamsI32(p, 0));

    const p1 = ggml_pool_1d(&ctx, a, mod.impl.ggml_c.GGML_OP_POOL_AVG, 4, 4, 0);
    try std.testing.expectEqual(@as(i64, 8), p1.ne[0]);
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_OP_POOL_AVG)), mod.impl.getOpParamsI32(p1, 0));

    // The backward pass takes the forward input's shape, not the pooled one.
    const back = ggml_pool_2d_back(&ctx, p, a, mod.impl.ggml_c.GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
    try std.testing.expect(mod.types.ggml_are_same_shape(back, a));
    try std.testing.expectEqual(@as(?*mod.impl.ggml_c.ggml_tensor, a), back.src[1]);
}

test "conv_transpose_2d grows the image" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // kernel [KW, KH, OC, IC]; image [IW, IH, IC, N]
    const kernel = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 4, 4, 8, 16);
    const image = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 8, 16, 1);

    // (8-1)*2 - 0 + 4 = 18
    const r = ggml_conv_transpose_2d_p0(&ctx, kernel, image, 2);
    try std.testing.expectEqual(@as(i64, 18), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 18), r.ne[1]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[2]); // OC
    try std.testing.expectEqual(@as(i32, 2), mod.impl.getOpParamsI32(r, 0));
}

test "3d im2col folds channels into the batch dimension" {
    var buf: [1 << 17]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // IC=2: kernel [KW, KH, KD, OC*IC], volume [IW, IH, ID, N*IC]
    const kernel = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 3, 3, 3, 8);
    const volume = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 16, 16, 2);

    const r = ggml_im2col_3d(&ctx, kernel, volume, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, mod.impl.ggml_c.GGML_TYPE_F16);
    try std.testing.expectEqual(@as(i64, 3 * 3 * 3 * 2), r.ne[0]); // KW*KH*KD*IC
    try std.testing.expectEqual(@as(i64, 16), r.ne[1]); // OW
    try std.testing.expectEqual(@as(i64, 16), r.ne[2]); // OH
    // IC is recorded so the backend can recover the real batch count.
    try std.testing.expectEqual(@as(i32, 2), mod.impl.getOpParamsI32(r, 9));
}

// -----------------------------------------------------------------------------
// Resampling and padding

/// Ports `ggml_interpolate_impl` (ggml.c:5193 @1579b0254).
///
/// `mode` packs a scale mode in its low byte and flags above it, so it is
/// masked before the range check.
fn interpolateImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64, mode: u32) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert((mode & 0xFF) < mod.impl.ggml_c.GGML_SCALE_MODE_COUNT, "(mode & 0xFF) < GGML_SCALE_MODE_COUNT");
    // Antialiasing is only implemented for bilinear.
    mod.impl.assert(
        (mode & mod.impl.ggml_c.GGML_SCALE_FLAG_ANTIALIAS) == 0 or (mode & 0xFF) == mod.impl.ggml_c.GGML_SCALE_MODE_BILINEAR,
        "!(mode & GGML_SCALE_FLAG_ANTIALIAS) || (mode & 0xFF) == GGML_SCALE_MODE_BILINEAR",
    );
    mod.impl.assert(a.type == mod.impl.ggml_c.GGML_TYPE_F32, "a->type == GGML_TYPE_F32");

    const result = mod.context.ggml_new_tensor_4d(ctx, a.type, ne0, ne1, ne2, ne3);
    mod.impl.setOpParamsI32(result, 0, @bitCast(mode));

    // Interpolation and upscaling share one op code.
    result.op = mod.impl.ggml_c.GGML_OP_UPSCALE;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_upscale` (ggml.c:5216 @1579b0254).
///
/// Scales the two spatial dimensions by an integer factor, leaving channels
/// and batch alone.
pub fn ggml_upscale(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, scale_factor: c_int, mode: mod.impl.ggml_c.enum_ggml_scale_mode) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(scale_factor > 1, "scale_factor > 1");
    return interpolateImpl(ctx, a, a.ne[0] * scale_factor, a.ne[1] * scale_factor, a.ne[2], a.ne[3], @intCast(mode));
}

/// Ports `ggml_interpolate` (ggml.c:5225 @1579b0254).
///
/// The general form: any target shape, and `mode` may carry flags as well as a
/// scale mode.
pub fn ggml_interpolate(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64, mode: u32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return interpolateImpl(ctx, a, ne0, ne1, ne2, ne3, mode);
}

/// Ports `ggml_pad_ext` (ggml.c:5260 @1579b0254).
///
/// Independent left and right padding on all four dimensions. Slot 8 records
/// whether the padding wraps; `ggml_pad_ext_circular` flips it afterwards.
pub fn ggml_pad_ext(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    lp0: c_int,
    rp0: c_int,
    lp1: c_int,
    rp1: c_int,
    lp2: c_int,
    rp2: c_int,
    lp3: c_int,
    rp3: c_int,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_new_tensor_4d(
        ctx,
        a.type,
        a.ne[0] + lp0 + rp0,
        a.ne[1] + lp1 + rp1,
        a.ne[2] + lp2 + rp2,
        a.ne[3] + lp3 + rp3,
    );

    const pads = [_]i32{ lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3 };
    for (pads, 0..) |v, i| mod.impl.setOpParamsI32(result, i, v);
    mod.impl.setOpParamsI32(result, 8, 0); // not circular by default

    result.op = mod.impl.ggml_c.GGML_OP_PAD;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_pad` (ggml.c:5238 @1579b0254).
///
/// Right-hand padding only, which is the common case.
pub fn ggml_pad(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, p0: c_int, p1: c_int, p2: c_int, p3: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ggml_pad_ext(ctx, a, 0, p0, 0, p1, 0, p2, 0, p3);
}

/// Ports `ggml_pad_ext_circular` (ggml.c:5297 @1579b0254).
///
/// Same shape as `ggml_pad_ext`, but the padding wraps around from the
/// opposite edge rather than being filled with zeros.
pub fn ggml_pad_ext_circular(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    lp0: c_int,
    rp0: c_int,
    lp1: c_int,
    rp1: c_int,
    lp2: c_int,
    rp2: c_int,
    lp3: c_int,
    rp3: c_int,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = ggml_pad_ext(ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
    mod.impl.setOpParamsI32(result, 8, 1);
    return result;
}

/// Ports `ggml_pad_circular` (ggml.c:5250 @1579b0254).
pub fn ggml_pad_circular(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, p0: c_int, p1: c_int, p2: c_int, p3: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return ggml_pad_ext_circular(ctx, a, 0, p0, 0, p1, 0, p2, 0, p3);
}

/// Ports `ggml_pad_reflect_1d` (ggml.c:5316 @1579b0254).
///
/// Mirrors the signal at each edge instead of filling. The padding must be
/// shorter than the dimension, since there would otherwise be nothing to
/// reflect.
pub fn ggml_pad_reflect_1d(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, p0: c_int, p1: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(p0 >= 0, "p0 >= 0");
    mod.impl.assert(p1 >= 0, "p1 >= 0");
    mod.impl.assert(p0 < a.ne[0], "p0 < a->ne[0]");
    mod.impl.assert(p1 < a.ne[0], "p1 < a->ne[0]");
    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");
    mod.impl.assert(a.type == mod.impl.ggml_c.GGML_TYPE_F32, "a->type == GGML_TYPE_F32");

    const result = mod.context.ggml_new_tensor_4d(ctx, a.type, a.ne[0] + p0 + p1, a.ne[1], a.ne[2], a.ne[3]);
    mod.impl.setOpParamsValue(result, [_]i32{ p0, p1 });

    result.op = mod.impl.ggml_c.GGML_OP_PAD_REFLECT_1D;
    result.src[0] = a;
    return result;
}

// -----------------------------------------------------------------------------
// Unit Tests for resampling and padding

test "upscale scales only the spatial dimensions" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 16, 8, 2);

    const r = ggml_upscale(&ctx, a, 2, mod.impl.ggml_c.GGML_SCALE_MODE_NEAREST);
    try std.testing.expectEqual(@as(i64, 32), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 32), r.ne[1]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[2]); // channels unchanged
    try std.testing.expectEqual(@as(i64, 2), r.ne[3]);
    // Upscale and interpolate share one op code.
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_UPSCALE), r.op);

    // The general form takes an arbitrary target shape.
    const ext = ggml_interpolate(&ctx, a, 24, 20, 8, 2, mod.impl.ggml_c.GGML_SCALE_MODE_BILINEAR);
    try std.testing.expectEqual(@as(i64, 24), ext.ne[0]);
    try std.testing.expectEqual(@as(i64, 20), ext.ne[1]);
}

test "interpolate mode packs flags above the scale mode" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 16, 3, 1);

    // Antialiasing is a flag above the low byte, and only bilinear accepts it.
    const mode: u32 = mod.impl.ggml_c.GGML_SCALE_MODE_BILINEAR | mod.impl.ggml_c.GGML_SCALE_FLAG_ANTIALIAS;
    const r = ggml_interpolate(&ctx, a, 8, 8, 3, 1, mode);
    try std.testing.expectEqual(@as(i32, @bitCast(mode)), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(i64, 8), r.ne[0]);

    // The scale mode survives the round trip through op_params intact.
    const stored: u32 = @bitCast(mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(u32, mod.impl.ggml_c.GGML_SCALE_MODE_BILINEAR), stored & 0xFF);
    try std.testing.expect((stored & mod.impl.ggml_c.GGML_SCALE_FLAG_ANTIALIAS) != 0);
}

test "padding grows each dimension by both margins" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 8, 4, 2);

    // ggml_pad is right-hand only.
    const r = ggml_pad(&ctx, a, 2, 3, 0, 0);
    try std.testing.expectEqual(@as(i64, 18), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 11), r.ne[1]);
    try std.testing.expectEqual(@as(i64, 4), r.ne[2]);
    // Left margins stay zero, right margins carry the values.
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(i32, 2), mod.impl.getOpParamsI32(r, 1));
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(r, 8)); // not circular

    // The extended form pads both sides independently.
    const ext = ggml_pad_ext(&ctx, a, 1, 2, 3, 4, 0, 0, 0, 0);
    try std.testing.expectEqual(@as(i64, 19), ext.ne[0]);
    try std.testing.expectEqual(@as(i64, 15), ext.ne[1]);
}

test "circular padding differs only in the wrap flag" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 8, 4, 2);

    const plain = ggml_pad_ext(&ctx, a, 1, 1, 0, 0, 0, 0, 0, 0);
    const wrap = ggml_pad_ext_circular(&ctx, a, 1, 1, 0, 0, 0, 0, 0, 0);

    try std.testing.expect(mod.types.ggml_are_same_shape(plain, wrap));
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(plain, 8));
    try std.testing.expectEqual(@as(i32, 1), mod.impl.getOpParamsI32(wrap, 8));
    try std.testing.expectEqual(@as(i32, 1), mod.impl.getOpParamsI32(ggml_pad_circular(&ctx, a, 1, 0, 0, 0), 8));
}

test "reflect padding grows only the first dimension" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 4);

    const r = ggml_pad_reflect_1d(&ctx, a, 3, 5);
    try std.testing.expectEqual(@as(i64, 24), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 4), r.ne[1]);
    try std.testing.expectEqual(@as(i32, 3), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(i32, 5), mod.impl.getOpParamsI32(r, 1));
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_PAD_REFLECT_1D), r.op);
}

// -----------------------------------------------------------------------------
// Sorting and selection

/// Ports `ggml_argsort` (ggml.c:5449 @1579b0254).
///
/// Returns indices, not values, so the result is i32 whatever went in.
pub fn ggml_argsort(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, order: mod.impl.ggml_c.enum_ggml_sort_order) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[0] <= std.math.maxInt(i32), "a->ne[0] <= INT32_MAX");

    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_I32, mod.impl.ggml_c.GGML_MAX_DIMS, &a.ne);
    mod.impl.setOpParamsI32(result, 0, @intCast(order));

    result.op = mod.impl.ggml_c.GGML_OP_ARGSORT;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_argsort_top_k` (ggml.c:5467 @1579b0254).
///
/// A full descending sort, then a view of its first `k` columns. Cheaper than
/// it looks only when the backend fuses the two; `ggml_top_k` is the dedicated
/// op that avoids sorting the tail.
pub fn ggml_argsort_top_k(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, k: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[0] >= k, "a->ne[0] >= k");

    const sorted = ggml_argsort(ctx, a, mod.impl.ggml_c.GGML_SORT_ORDER_DESC);
    return ggml_view_4d(
        ctx,
        sorted,
        k,
        sorted.ne[1],
        sorted.ne[2],
        sorted.ne[3],
        sorted.nb[1],
        sorted.nb[2],
        sorted.nb[3],
        0,
    );
}

/// Ports `ggml_top_k` (ggml.c:5485 @1579b0254).
pub fn ggml_top_k(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, k: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[0] >= k, "a->ne[0] >= k");

    const result = mod.context.ggml_new_tensor_4d(ctx, mod.impl.ggml_c.GGML_TYPE_I32, k, a.ne[1], a.ne[2], a.ne[3]);
    result.op = mod.impl.ggml_c.GGML_OP_TOP_K;
    result.src[0] = a;
    return result;
}

// -----------------------------------------------------------------------------
// Generators and rearrangement

/// Ports `ggml_arange` (ggml.c:5501 @1579b0254).
///
/// The only op with no source at all: it generates rather than transforms.
pub fn ggml_arange(ctx: *mod.context.Context, start: f32, stop: f32, step: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(stop > start, "stop > start");

    const steps: i64 = @intFromFloat(@ceil((stop - start) / step));
    const result = mod.context.ggml_new_tensor_1d(ctx, mod.impl.ggml_c.GGML_TYPE_F32, steps);

    mod.impl.setOpParamsF32(result, 0, start);
    mod.impl.setOpParamsF32(result, 1, stop);
    mod.impl.setOpParamsF32(result, 2, step);

    result.op = mod.impl.ggml_c.GGML_OP_ARANGE;
    return result;
}

/// Ports `ggml_timestep_embedding` (ggml.c:5375 @1579b0254).
///
/// Sinusoidal position encoding for diffusion timesteps: one `dim`-wide
/// embedding per timestep.
pub fn ggml_timestep_embedding(ctx: *mod.context.Context, timesteps: *mod.impl.ggml_c.ggml_tensor, dim: c_int, max_period: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = mod.context.ggml_new_tensor_2d(ctx, mod.impl.ggml_c.GGML_TYPE_F32, dim, timesteps.ne[0]);

    mod.impl.setOpParamsI32(result, 0, dim);
    mod.impl.setOpParamsI32(result, 1, max_period);

    result.op = mod.impl.ggml_c.GGML_OP_TIMESTEP_EMBEDDING;
    result.src[0] = timesteps;
    return result;
}

/// Ports `ggml_roll` (ggml.c:5347 @1579b0254).
///
/// Circular shift along each dimension. Requires a contiguous first dimension,
/// and each shift must be smaller in magnitude than the dimension it moves.
pub fn ggml_roll(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, shift0: c_int, shift1: c_int, shift2: c_int, shift3: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.nb[0] == mod.types.ggml_type_size(a.type), "a->nb[0] == ggml_type_size(a->type)");

    const shifts = [_]c_int{ shift0, shift1, shift2, shift3 };
    for (shifts, 0..) |shift, i| {
        mod.impl.assert(shift > -a.ne[i] and shift < a.ne[i], "shift > -a->ne[i] && shift < a->ne[i]");
    }

    const result = mod.context.ggml_dup_tensor(ctx, a);
    for (shifts, 0..) |shift, i| mod.impl.setOpParamsI32(result, i, shift);

    result.op = mod.impl.ggml_c.GGML_OP_ROLL;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_tri` (ggml.c:5394 @1579b0254).
///
/// Masks a square matrix to one triangle. `type` selects which triangle and
/// whether the diagonal is kept.
pub fn ggml_tri(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, tri_type: mod.impl.ggml_c.enum_ggml_tri_type) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(
        a.type == mod.impl.ggml_c.GGML_TYPE_F32 or a.type == mod.impl.ggml_c.GGML_TYPE_F16 or a.type == mod.impl.ggml_c.GGML_TYPE_BF16,
        "a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16",
    );
    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");
    mod.impl.assert(a.ne[0] == a.ne[1], "a->ne[0] == a->ne[1]");

    const result = mod.context.ggml_dup_tensor(ctx, a);
    mod.impl.setOpParamsI32(result, 0, @intCast(tri_type));

    result.op = mod.impl.ggml_c.GGML_OP_TRI;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_fill_impl` (ggml.c:5415 @1579b0254).
fn fillImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, value: f32, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(
        a.type == mod.impl.ggml_c.GGML_TYPE_F32 or a.type == mod.impl.ggml_c.GGML_TYPE_F16,
        "a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16",
    );
    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");

    const result = dupOrView(ctx, a, inplace);
    mod.impl.setOpParamsF32(result, 0, value);

    result.op = mod.impl.ggml_c.GGML_OP_FILL;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_fill` (ggml.c:5433 @1579b0254).
pub fn ggml_fill(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, value: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return fillImpl(ctx, a, value, false);
}

/// Ports `ggml_fill_inplace` (ggml.c:5440 @1579b0254).
pub fn ggml_fill_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, value: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return fillImpl(ctx, a, value, true);
}

/// Ports `ggml_leaky_relu` (ggml.c:2766 @1579b0254).
///
/// Its own op code rather than a `GGML_UNARY_OP`, because it carries a
/// parameter and the unary ops do not.
pub fn ggml_leaky_relu(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, negative_slope: f32, inplace: bool) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = dupOrView(ctx, a, inplace);
    mod.impl.setOpParamsValue(result, negative_slope);

    result.op = mod.impl.ggml_c.GGML_OP_LEAKY_RELU;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_swiglu_oai` (ggml.c:3140 @1579b0254).
///
/// SwiGLU with OpenAI's clamping. Slots 0 and 1 are the op and swap flag that
/// `gluImpl` writes; the two extra parameters go above them.
pub fn ggml_swiglu_oai(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, alpha: f32, limit: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = gluImpl(ctx, a, b, mod.impl.ggml_c.GGML_GLU_OP_SWIGLU_OAI, false);
    mod.impl.setOpParamsF32(result, 2, alpha);
    mod.impl.setOpParamsF32(result, 3, limit);
    return result;
}

/// Ports `ggml_swiglu_clamp` (ggml.c:3153 @1579b0254).
///
/// SwiGLU with the gate clamped to `limit`; the limit takes slot 3, as
/// `ggml_swiglu_oai`'s does, and slot 2 stays zero.
pub fn ggml_swiglu_clamp(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, limit: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    const result = gluImpl(ctx, a, b, mod.impl.ggml_c.GGML_GLU_OP_SWIGLU_CLAMP, false);
    mod.impl.setOpParamsF32(result, 3, limit);
    return result;
}

// -----------------------------------------------------------------------------
// Windowed attention
//
// Used by vision models that attend within local windows rather than globally.
// The C marks these as internal-only and subject to removal.

/// Ports `ggml_win_part` (ggml.c:5901 @1579b0254).
///
/// Splits an image into `w`-by-`w` windows, padding up to a whole number of
/// them, and stacks the windows along the batch dimension.
pub fn ggml_win_part(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, w: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.ne[3] == 1, "a->ne[3] == 1");
    mod.impl.assert(a.type == mod.impl.ggml_c.GGML_TYPE_F32, "a->type == GGML_TYPE_F32");

    // Padding needed to reach a whole number of windows on each axis.
    const px = @rem(w - @rem(a.ne[1], w), w);
    const py = @rem(w - @rem(a.ne[2], w), w);
    const npx = @divTrunc(px + a.ne[1], w);
    const npy = @divTrunc(py + a.ne[2], w);
    const np = npx * npy;

    const ne = [_]i64{ a.ne[0], w, w, np };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
    mod.impl.setOpParamsValue(result, [_]i32{ @intCast(npx), @intCast(npy), w });

    result.op = mod.impl.ggml_c.GGML_OP_WIN_PART;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_win_unpart` (ggml.c:5930 @1579b0254).
///
/// The inverse. The original size cannot be recovered from the windows, so the
/// caller supplies it.
pub fn ggml_win_unpart(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, w0: c_int, h0: c_int, w: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.type == mod.impl.ggml_c.GGML_TYPE_F32, "a->type == GGML_TYPE_F32");

    const ne = [_]i64{ a.ne[0], w0, h0, 1 };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 3, &ne);
    mod.impl.setOpParamsValue(result, [_]i32{w});

    result.op = mod.impl.ggml_c.GGML_OP_WIN_UNPART;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_get_rel_pos` (ggml.c:5952 @1579b0254).
///
/// Expands a table of relative position embeddings into a query-by-key matrix.
/// The table holds `2*max(qh,kh) - 1` entries, one per possible offset.
pub fn ggml_get_rel_pos(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, qh: c_int, kh: c_int) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(qh == kh, "qh == kh");
    mod.impl.assert(2 * @max(qh, kh) - 1 == a.ne[1], "2*MAX(qh, kh) - 1 == a->ne[1]");

    const ne = [_]i64{ a.ne[0], kh, qh, 1 };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F16, 3, &ne);

    result.op = mod.impl.ggml_c.GGML_OP_GET_REL_POS;
    result.src[0] = a;
    return result;
}

/// Ports `ggml_add_rel_pos_impl` (ggml.c:5971 @1579b0254).
fn addRelPosImpl(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, pw: *mod.impl.ggml_c.ggml_tensor, ph: *mod.impl.ggml_c.ggml_tensor, inplace: bool) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_are_same_shape(pw, ph), "ggml_are_same_shape(pw, ph)");
    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");
    mod.impl.assert(mod.types.ggml_is_contiguous(pw), "ggml_is_contiguous(pw)");
    mod.impl.assert(mod.types.ggml_is_contiguous(ph), "ggml_is_contiguous(ph)");
    mod.impl.assert(ph.type == mod.impl.ggml_c.GGML_TYPE_F32, "ph->type == GGML_TYPE_F32");
    mod.impl.assert(pw.type == mod.impl.ggml_c.GGML_TYPE_F32, "pw->type == GGML_TYPE_F32");
    mod.impl.assert(pw.ne[3] == a.ne[2], "pw->ne[3] == a->ne[2]");
    mod.impl.assert(pw.ne[0] * pw.ne[0] == a.ne[0], "pw->ne[0]*pw->ne[0] == a->ne[0]");
    mod.impl.assert(pw.ne[1] * pw.ne[2] == a.ne[1], "pw->ne[1]*pw->ne[2] == a->ne[1]");

    const result = dupOrView(ctx, a, inplace);
    mod.impl.setOpParamsI32(result, 0, if (inplace) 1 else 0);

    result.op = mod.impl.ggml_c.GGML_OP_ADD_REL_POS;
    result.src[0] = a;
    result.src[1] = pw;
    result.src[2] = ph;
    return result;
}

/// Ports `ggml_add_rel_pos` (ggml.c:5998 @1579b0254).
pub fn ggml_add_rel_pos(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, pw: *mod.impl.ggml_c.ggml_tensor, ph: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return addRelPosImpl(ctx, a, pw, ph, false);
}

/// Ports `ggml_add_rel_pos_inplace` (ggml.c:6006 @1579b0254).
pub fn ggml_add_rel_pos_inplace(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, pw: *mod.impl.ggml_c.ggml_tensor, ph: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return addRelPosImpl(ctx, a, pw, ph, true);
}

// -----------------------------------------------------------------------------
// Tensor flags
//
// These mark a tensor's role for the graph allocator and the autodiff pass.

/// Ports `ggml_set_input` (ggml.c:8258 @1579b0254).
pub fn ggml_set_input(tensor: *mod.impl.ggml_c.ggml_tensor) callconv(.c) void {
    mod.impl.assert(tensor.op == mod.impl.ggml_c.GGML_OP_NONE, "tensor->op == GGML_OP_NONE");
    tensor.flags |= mod.impl.ggml_c.GGML_TENSOR_FLAG_INPUT;
}

/// Ports `ggml_set_output` (ggml.c:8263 @1579b0254).
///
/// Walks the view chain, because the allocator must not reuse the storage a
/// view points into either.
pub fn ggml_set_output(tensor: *mod.impl.ggml_c.ggml_tensor) callconv(.c) void {
    var cur: ?*mod.impl.ggml_c.ggml_tensor = tensor;
    while (cur) |t| : (cur = if (t.view_src != null) mod.impl.one(mod.impl.ggml_c.ggml_tensor, t.view_src) else null) {
        t.flags |= mod.impl.ggml_c.GGML_TENSOR_FLAG_OUTPUT;
    }
}

/// Ports `ggml_set_param` (ggml.c:8269 @1579b0254).
///
/// Only a leaf can be a parameter: something computed has a gradient path of
/// its own.
pub fn ggml_set_param(tensor: *mod.impl.ggml_c.ggml_tensor) callconv(.c) void {
    mod.impl.assert(tensor.op == mod.impl.ggml_c.GGML_OP_NONE, "tensor->op == GGML_OP_NONE");
    tensor.flags |= mod.impl.ggml_c.GGML_TENSOR_FLAG_PARAM;
}

/// Ports `ggml_set_loss` (ggml.c:8274 @1579b0254).
pub fn ggml_set_loss(tensor: *mod.impl.ggml_c.ggml_tensor) callconv(.c) void {
    mod.impl.assert(mod.types.ggml_is_scalar(tensor), "ggml_is_scalar(tensor)");
    mod.impl.assert(tensor.type == mod.impl.ggml_c.GGML_TYPE_F32, "tensor->type == GGML_TYPE_F32");
    tensor.flags |= mod.impl.ggml_c.GGML_TENSOR_FLAG_LOSS;
}

/// Ports `ggml_set_zero` (ggml.c:7861 @1579b0254).
///
/// Zeroes a tensor's data now, rather than adding a node. Goes through the
/// backend when the tensor lives on one, since the memory may not be host
/// addressable.
pub fn ggml_set_zero(tensor: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    if (mod.types.ggml_is_empty(tensor)) return tensor;

    const nbytes = mod.types.ggml_nbytes(tensor);
    if (tensor.buffer != null) {
        mod.backend.ggml_backend_tensor_memset(tensor, 0, 0, nbytes);
    } else {
        mod.impl.assert(tensor.data != null, "tensor->data");
        @memset(@as([*]u8, @ptrCast(tensor.data.?))[0..nbytes], 0);
    }
    return tensor;
}

// -----------------------------------------------------------------------------
// Flash attention
//
// One node standing in for the whole scaled-dot-product attention block, so a
// backend can fuse it and never materialise the [n_kv, n_q] score matrix.

/// Ports `ggml_flash_attn_ext_impl` (ggml.c:5523 @1579b0254).
///
/// The result is the attention output already permuted to `(0, 2, 1, 3)`:
/// `[head_dim, n_head, n_tokens, n_batch]`. That transposition is folded in
/// here rather than left to a separate node, which is why the shape does not
/// look like `q`'s.
///
/// Parameters:
/// - `q`, `k`, `v`: query, key, and value.
/// - `mask`: optional f16 additive mask, which must be contiguous.
/// - `kv_rows`: optional I32 `[n_kv, ne3]` row map into `k` and `v`, which are
///   then shared by every `q` slice; goes in `src[5]`.
/// - `scale`: multiplies the scores before the softmax.
/// - `max_bias`: ALiBi slope ceiling; zero disables it, and any non-zero value
///   requires a mask.
/// - `logit_softcap`: tanh soft-cap on the scores; zero disables it.
///
/// Return: a new f32 tensor owned by `ctx`.
fn flashAttnExtImpl(
    ctx: *mod.context.Context,
    q: *mod.impl.ggml_c.ggml_tensor,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    mask: ?*mod.impl.ggml_c.ggml_tensor,
    kv_rows: ?*mod.impl.ggml_c.ggml_tensor,
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(canMulMat(k, q), "ggml_can_mul_mat(k, q)");
    mod.impl.assert(mod.types.ggml_is_contiguous_rows(q), "ggml_is_contiguous_rows(q)");
    mod.impl.assert(q.nb[1] % 16 == 0 and q.nb[2] % 16 == 0 and q.nb[3] % 16 == 0, "q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && q->nb[3] % 16 == 0");

    if (kv_rows) |rows| {
        // k and v are shared by all q slices, kv_rows picks the rows of each slice
        mod.impl.assert(mask != null and mask.?.ne[0] == rows.ne[0], "mask && mask->ne[0] == kv_rows->ne[0]");
        mod.impl.assert(rows.type == mod.impl.ggml_c.GGML_TYPE_I32 and mod.types.ggml_is_contiguous(rows), "kv_rows->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows)");
        mod.impl.assert(rows.ne[1] == q.ne[3] and rows.ne[2] == 1 and rows.ne[3] == 1, "kv_rows->ne[1] == q->ne[3] && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1");
        mod.impl.assert(k.ne[3] == 1, "k->ne[3] == 1");
        mod.impl.assert(v.ne[3] == 1, "v->ne[3] == 1");
    } else {
        mod.impl.assert(q.ne[3] == k.ne[3], "q->ne[3] == k->ne[3]");
        mod.impl.assert(q.ne[3] == v.ne[3], "q->ne[3] == v->ne[3]");
    }

    if (mask) |m| {
        mod.impl.assert(m.type == mod.impl.ggml_c.GGML_TYPE_F16, "mask->type == GGML_TYPE_F16");
        mod.impl.assert(mod.types.ggml_is_contiguous(m), "ggml_is_contiguous(mask)");

        mod.impl.assert(@rem(q.ne[2], m.ne[2]) == 0, "q->ne[2] % mask->ne[2] == 0");
        mod.impl.assert(@rem(q.ne[3], m.ne[3]) == 0, "q->ne[3] % mask->ne[3] == 0");
    }

    // ALiBi needs the mask to hang its slopes on.
    if (max_bias > 0.0) mod.impl.assert(mask != null, "mask");

    // permute(0, 2, 1, 3)
    const ne = [4]i64{ v.ne[0], q.ne[2], q.ne[1], q.ne[3] };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);

    mod.impl.setOpParamsValue(result, [_]f32{ scale, max_bias, logit_softcap });

    result.op = mod.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT;
    result.src[0] = q;
    result.src[1] = k;
    result.src[2] = v;
    result.src[3] = mask;
    result.src[5] = kv_rows;

    return result;
}

/// Ports `ggml_flash_attn_ext` (ggml.c:5580 @1579b0254).
///
/// `flashAttnExtImpl` without a row map.
pub fn ggml_flash_attn_ext(
    ctx: *mod.context.Context,
    q: *mod.impl.ggml_c.ggml_tensor,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    mask: ?*mod.impl.ggml_c.ggml_tensor,
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return flashAttnExtImpl(ctx, q, k, v, mask, null, scale, max_bias, logit_softcap);
}

/// Ports `ggml_flash_attn_ext_rows` (ggml.c:5592 @1579b0254).
///
/// `flashAttnExtImpl` with a row map: each `q` slice attends to its own list
/// of rows of the shared `k` and `v`. Negative rows are padding, and their
/// mask entries must be `-inf`.
pub fn ggml_flash_attn_ext_rows(
    ctx: *mod.context.Context,
    q: *mod.impl.ggml_c.ggml_tensor,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    mask: ?*mod.impl.ggml_c.ggml_tensor,
    kv_rows: ?*mod.impl.ggml_c.ggml_tensor,
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return flashAttnExtImpl(ctx, q, k, v, mask, kv_rows, scale, max_bias, logit_softcap);
}

/// Ports `ggml_flash_attn_ext_get_prec` (ggml.c:5606 @1579b0254).
pub fn ggml_flash_attn_ext_get_prec(a: *const mod.impl.ggml_c.ggml_tensor) callconv(.c) mod.impl.ggml_c.enum_ggml_prec {
    mod.impl.assert(a.op == mod.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "a->op == GGML_OP_FLASH_ATTN_EXT");

    return @intCast(mod.impl.getOpParamsI32(a, 3));
}

/// Ports `ggml_flash_attn_ext_set_n_kv_max` (ggml.c:5615 @1579b0254).
///
/// Treats the finite mask entries as a sparse K/V set of at most `n_kv_max`
/// per row; 0 disables it. Slot 4, after the precision in slot 3.
pub fn ggml_flash_attn_ext_set_n_kv_max(a: *mod.impl.ggml_c.ggml_tensor, n_kv_max: i32) callconv(.c) void {
    mod.impl.assert(a.op == mod.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "a->op == GGML_OP_FLASH_ATTN_EXT");
    mod.impl.assert(n_kv_max >= 0, "n_kv_max >= 0");

    mod.impl.setOpParamsI32(a, 4, n_kv_max);
}

/// Ports `ggml_flash_attn_ext_set_sinks` (ggml.c:5624 @1579b0254).
///
/// Attaches per-head attention sinks as `src[4]`, replacing any already
/// there. A null `sinks` clears the slot and returns before the assertions,
/// so it is valid on any tensor -- which is what lets a caller
/// unconditionally clear.
pub fn ggml_flash_attn_ext_set_sinks(a: *mod.impl.ggml_c.ggml_tensor, sinks: ?*mod.impl.ggml_c.ggml_tensor) callconv(.c) void {
    const s = sinks orelse {
        a.src[4] = null;
        return;
    };

    mod.impl.assert(a.op == mod.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "a->op == GGML_OP_FLASH_ATTN_EXT");
    mod.impl.assert(mod.impl.one(mod.impl.ggml_c.ggml_tensor, a.src[0]).ne[2] == s.ne[0], "a->src[0]->ne[2] == sinks->ne[0]");
    mod.impl.assert(s.type == mod.impl.ggml_c.GGML_TYPE_F32, "sinks->type == GGML_TYPE_F32");

    a.src[4] = s;
}

/// Ports `ggml_flash_attn_ext_add_sinks` (ggml.c:5640 @1579b0254).
///
/// Deprecated upstream: `ggml_flash_attn_ext_set_sinks`.
pub fn ggml_flash_attn_ext_add_sinks(a: *mod.impl.ggml_c.ggml_tensor, sinks: ?*mod.impl.ggml_c.ggml_tensor) callconv(.c) void {
    ggml_flash_attn_ext_set_sinks(a, sinks);
}

/// Ports `ggml_flash_attn_ext_has_indexed_bias` (ggml.c:5647 @1579b0254).
///
/// Deprecated upstream: `ggml_flash_attn_ext_bias_is_indexed`
/// (`impl.flashAttnExtBiasIsIndexed`).
pub fn ggml_flash_attn_ext_has_indexed_bias(a: *const mod.impl.ggml_c.ggml_tensor) callconv(.c) bool {
    return mod.impl.flashAttnExtBiasIsIndexed(a);
}

/// Ports `ggml_flash_attn_ext_set_bias_validate` (ggml.c:5651 @1579b0254).
///
/// Return: whether the bias in `src[6]` (and its indices in `src[7]`) fit
/// `a`'s query, key, mask and row map; true when there is no bias and no
/// stray indices. A dense bias (no indices) aborts: no backend supports it.
fn flashAttnExtSetBiasValidate(a: *const mod.impl.ggml_c.ggml_tensor) bool {
    mod.impl.assert(a.op == mod.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "a->op == GGML_OP_FLASH_ATTN_EXT");

    if (!mod.impl.flashAttnExtHasBias(a)) {
        return a.src[7] == null;
    }

    const q_opt: ?*const mod.impl.ggml_c.ggml_tensor = a.src[0];
    const k_opt: ?*const mod.impl.ggml_c.ggml_tensor = a.src[1];
    const mask_opt: ?*const mod.impl.ggml_c.ggml_tensor = a.src[3];
    const rows_opt: ?*const mod.impl.ggml_c.ggml_tensor = a.src[5];
    const bias = mod.impl.one(mod.impl.ggml_c.ggml_tensor, a.src[6]);
    const bias_idxs_opt: ?*const mod.impl.ggml_c.ggml_tensor = a.src[7];

    if (q_opt == null or k_opt == null or a.src[2] == null or mask_opt == null) {
        return false;
    }
    const q = q_opt.?;
    const k = k_opt.?;
    const mask = mask_opt.?;
    if (mask.type != mod.impl.ggml_c.GGML_TYPE_F16 or !mod.types.ggml_is_contiguous(mask)) {
        return false;
    }
    if (mask.ne[0] != (if (rows_opt) |rows| rows.ne[0] else k.ne[1]) or mask.ne[1] != q.ne[1]) {
        return false;
    }
    if (mask.ne[2] != 1 or mask.ne[3] != q.ne[3]) {
        return false;
    }
    if (rows_opt) |rows| {
        if (rows.type != mod.impl.ggml_c.GGML_TYPE_I32 or !mod.types.ggml_is_contiguous(rows) or
            !mod.types.ggml_is_matrix(rows) or rows.ne[1] != q.ne[3])
        {
            return false;
        }
    }
    if (bias.type != mod.impl.ggml_c.GGML_TYPE_F32 or !mod.types.ggml_is_contiguous(bias)) {
        return false;
    }

    const bias_idxs = bias_idxs_opt orelse {
        // TODO: support dense bias in the backends
        mod.impl.assert(false, "false");
        return false;
    };

    if (bias.ne[0] == 0 or bias.ne[1] != q.ne[2] or bias.ne[3] != 1) {
        return false;
    }
    if (q.ne[1] != 0 and q.ne[3] > @divTrunc(std.math.maxInt(i64), q.ne[1])) {
        return false;
    }
    if (bias.ne[2] != q.ne[1] * q.ne[3]) {
        return false;
    }
    if (bias_idxs.type != mod.impl.ggml_c.GGML_TYPE_I32 or !mod.types.ggml_is_contiguous(bias_idxs) or !mod.types.ggml_is_matrix(bias_idxs)) {
        return false;
    }
    if (bias_idxs.ne[0] != mask.ne[0] or bias_idxs.ne[1] != bias.ne[2]) {
        return false;
    }
    return true;
}

/// Ports `ggml_flash_attn_ext_set_bias` (ggml.c:5709 @1579b0254).
///
/// Adds `bias[bias_idxs[key, query], head, query]` to the mask in F32, after
/// the KQ scaling: `bias` takes `src[6]`, `bias_idxs` `src[7]`. Two nulls
/// clear it.
///
/// Parameters:
/// - `a`: a `GGML_OP_FLASH_ATTN_EXT` tensor with a mask.
/// - `bias`: `[n_bias, n_head, n_query*n_stream, 1]`, F32, contiguous, or null.
/// - `bias_idxs`: `[n_kv, n_query*n_stream]`, I32, contiguous; null with a
///   null `bias` (a dense bias aborts).
///
/// Return: nothing; `a` borrows both tensors.
pub fn ggml_flash_attn_ext_set_bias(a: *mod.impl.ggml_c.ggml_tensor, bias: ?*mod.impl.ggml_c.ggml_tensor, bias_idxs: ?*mod.impl.ggml_c.ggml_tensor) callconv(.c) void {
    mod.impl.assert(a.op == mod.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "a->op == GGML_OP_FLASH_ATTN_EXT");
    a.src[6] = bias;
    a.src[7] = bias_idxs;
    mod.impl.assert(flashAttnExtSetBiasValidate(a), "ggml_flash_attn_ext_set_bias_validate(a)");
}

/// Ports `ggml_flash_attn_ext_add_indexed_bias` (ggml.c:5720 @1579b0254).
///
/// Deprecated upstream: `ggml_flash_attn_ext_set_bias`, with both tensors or
/// neither.
pub fn ggml_flash_attn_ext_add_indexed_bias(a: *mod.impl.ggml_c.ggml_tensor, bias: ?*mod.impl.ggml_c.ggml_tensor, bias_idxs: ?*mod.impl.ggml_c.ggml_tensor) callconv(.c) void {
    mod.impl.assert(a.op == mod.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "a->op == GGML_OP_FLASH_ATTN_EXT");
    mod.impl.assert((bias == null) == (bias_idxs == null), "(bias == NULL) == (bias_idxs == NULL)");
    ggml_flash_attn_ext_set_bias(a, bias, bias_idxs);
}

/// Ports `ggml_flash_attn_back` (ggml.c:5731 @1579b0254).
///
/// **Aborts unconditionally.** The C opens with
/// `GGML_ABORT("TODO: adapt to ggml_flash_attn_ext() changes")`, which is
/// `noreturn`, so every line after it is dead. The body is not reproduced
/// here: it cannot run, and transcribing unreachable code would invite a
/// reader to trust it. The symbol exists because the C exports it.
pub fn ggml_flash_attn_back(
    ctx: *mod.context.Context,
    q: *mod.impl.ggml_c.ggml_tensor,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    d: *mod.impl.ggml_c.ggml_tensor,
    masked: bool,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    _ = .{ ctx, q, k, v, d, masked };
    mod.impl.abort("TODO: adapt to ggml_flash_attn_ext() changes");
}

// -----------------------------------------------------------------------------
// State-space models
//
// Mamba and its relatives. These return a single flat tensor holding the
// output and the updated recurrent state end to end, because the state has to
// survive the call and ggml has no second return value.

/// Ports `ggml_ssm_conv` (ggml.c:5802 @1579b0254).
///
/// The depthwise causal convolution at the front of a Mamba block. `sx` holds
/// the `d_conv - 1` tokens of left context followed by the tokens themselves,
/// so the output is shorter than the input by exactly that context.
pub fn ggml_ssm_conv(ctx: *mod.context.Context, sx: *mod.impl.ggml_c.ggml_tensor, conv: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_3d(sx), "ggml_is_3d(sx)");
    mod.impl.assert(mod.types.ggml_is_matrix(conv), "ggml_is_matrix(c)");

    const d_conv = conv.ne[0];
    const d_inner = conv.ne[1];
    const n_t = sx.ne[0] - d_conv + 1; // tokens per sequence
    const n_s = sx.ne[2];

    mod.impl.assert(sx.ne[0] == d_conv - 1 + n_t, "sx->ne[0] == d_conv - 1 + n_t");
    mod.impl.assert(sx.ne[1] == d_inner, "sx->ne[1] == d_inner");
    mod.impl.assert(n_t >= 0, "n_t >= 0");

    const result = mod.context.ggml_new_tensor_3d(ctx, mod.impl.ggml_c.GGML_TYPE_F32, d_inner, n_t, n_s);

    result.op = mod.impl.ggml_c.GGML_OP_SSM_CONV;
    result.src[0] = sx;
    result.src[1] = conv;

    return result;
}

/// Ports `ggml_ssm_scan` (ggml.c:5830 @1579b0254).
///
/// The selective scan. Seven sources -- more than any other op -- and a flat
/// 1d result holding `y` followed by `K` snapshots of the state per sequence.
///
/// Parameters:
/// - `s`: initial state, `[d_state, head_dim, n_head, n_seqs]`.
/// - `x`: input, `[head_dim, n_head, n_seq_tokens, n_seqs]`.
/// - `dt`: per-head timestep.
/// - `A`: decay. A first dimension of 1 is Mamba-2; `d_state` is Mamba-1,
///   which has per-state decay and therefore only supports `K == 1`.
/// - `B`, `C`: the selective projections, which must have the same shape.
/// - `ids`: i32 sequence indices, one per sequence.
/// - `K`: how many state snapshots to write.
///
/// Return: a new f32 1d tensor owned by `ctx`.
pub fn ggml_ssm_scan(
    ctx: *mod.context.Context,
    s: *mod.impl.ggml_c.ggml_tensor,
    x: *mod.impl.ggml_c.ggml_tensor,
    dt: *mod.impl.ggml_c.ggml_tensor,
    a_decay: *mod.impl.ggml_c.ggml_tensor,
    b_proj: *mod.impl.ggml_c.ggml_tensor,
    c_proj: *mod.impl.ggml_c.ggml_tensor,
    ids: *mod.impl.ggml_c.ggml_tensor,
    k_snapshots: i64,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(k_snapshots >= 1, "K >= 1");
    mod.impl.assert(k_snapshots <= std.math.maxInt(i32), "K <= INT32_MAX");
    mod.impl.assert(mod.types.ggml_is_contiguous(s), "ggml_is_contiguous(s)");
    mod.impl.assert(mod.types.ggml_is_contiguous(dt), "ggml_is_contiguous(dt)");
    mod.impl.assert(mod.types.ggml_is_contiguous(a_decay), "ggml_is_contiguous(A)");
    mod.impl.assert(x.nb[0] == mod.types.ggml_type_size(x.type), "x->nb[0] == ggml_type_size(x->type)");
    mod.impl.assert(b_proj.nb[0] == mod.types.ggml_type_size(b_proj.type), "B->nb[0] == ggml_type_size(B->type)");
    mod.impl.assert(c_proj.nb[0] == mod.types.ggml_type_size(c_proj.type), "C->nb[0] == ggml_type_size(C->type)");
    mod.impl.assert(x.nb[1] == @as(usize, @intCast(x.ne[0])) * x.nb[0], "x->nb[1] == x->ne[0]*x->nb[0]");
    mod.impl.assert(b_proj.nb[1] == @as(usize, @intCast(b_proj.ne[0])) * b_proj.nb[0], "B->nb[1] == B->ne[0]*B->nb[0]");
    mod.impl.assert(c_proj.nb[1] == @as(usize, @intCast(c_proj.ne[0])) * c_proj.nb[0], "C->nb[1] == C->ne[0]*C->nb[0]");
    mod.impl.assert(mod.types.ggml_are_same_shape(b_proj, c_proj), "ggml_are_same_shape(B, C)");
    mod.impl.assert(ids.type == mod.impl.ggml_c.GGML_TYPE_I32, "ids->type == GGML_TYPE_I32");

    {
        const d_state = s.ne[0];
        const head_dim = x.ne[0];
        const n_head = x.ne[1];
        const n_seq_tokens = x.ne[2];
        const n_seqs = x.ne[3];

        mod.impl.assert(dt.ne[0] == n_head, "dt->ne[0] == n_head");
        mod.impl.assert(dt.ne[1] == n_seq_tokens, "dt->ne[1] == n_seq_tokens");
        mod.impl.assert(dt.ne[2] == n_seqs, "dt->ne[2] == n_seqs");
        mod.impl.assert(mod.types.ggml_is_3d(dt), "ggml_is_3d(dt)");
        mod.impl.assert(s.ne[1] == head_dim, "s->ne[1] == head_dim");
        mod.impl.assert(s.ne[2] == n_head, "s->ne[2] == n_head");
        mod.impl.assert(b_proj.ne[0] == d_state, "B->ne[0] == d_state");
        mod.impl.assert(b_proj.ne[2] == n_seq_tokens, "B->ne[2] == n_seq_tokens");
        mod.impl.assert(b_proj.ne[3] == n_seqs, "B->ne[3] == n_seqs");
        mod.impl.assert(ids.ne[0] == n_seqs, "ids->ne[0] == n_seqs");
        mod.impl.assert(mod.types.ggml_is_vector(ids), "ggml_is_vector(ids)");
        mod.impl.assert(a_decay.ne[1] == n_head, "A->ne[1] == n_head");
        mod.impl.assert(mod.types.ggml_is_matrix(a_decay), "ggml_is_matrix(A)");

        if (a_decay.ne[0] != 1) {
            // Mamba-1 has more granular decay factors
            mod.impl.assert(a_decay.ne[0] == d_state, "A->ne[0] == d_state");
            mod.impl.assert(k_snapshots == 1, "K == 1");
        }
    }

    // concatenated y + ssm_states
    const n = mod.types.ggml_nelements(x) + k_snapshots * s.ne[0] * s.ne[1] * s.ne[2] * ids.ne[0];
    const result = mod.context.ggml_new_tensor_1d(ctx, mod.impl.ggml_c.GGML_TYPE_F32, n);

    result.op = mod.impl.ggml_c.GGML_OP_SSM_SCAN;
    result.src[0] = s;
    result.src[1] = x;
    result.src[2] = dt;
    result.src[3] = a_decay;
    result.src[4] = b_proj;
    result.src[5] = c_proj;
    result.src[6] = ids;

    mod.impl.setOpParamsI32(result, 0, @intCast(k_snapshots));

    return result;
}

// -----------------------------------------------------------------------------
// Linear-attention recurrences
//
// RWKV and the gated variants. All three share a result shape: the output rows
// and the new state rows concatenated into one 2d tensor, for the same reason
// the SSM ops do.

/// The `[S*H, n_tokens + S*n_seqs, 1, 1]` result these three share.
inline fn wkvResult(ctx: *mod.context.Context, s: i64, h: i64, n_tokens: i64, n_seqs: i64) *mod.impl.ggml_c.ggml_tensor {
    const ne = [4]i64{ s * h, n_tokens + s * n_seqs, 1, 1 };
    return mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);
}

/// Ports `ggml_rwkv_wkv6` (ggml.c:6016 @1579b0254).
pub fn ggml_rwkv_wkv6(
    ctx: *mod.context.Context,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    r: *mod.impl.ggml_c.ggml_tensor,
    tf: *mod.impl.ggml_c.ggml_tensor,
    td: *mod.impl.ggml_c.ggml_tensor,
    state: *mod.impl.ggml_c.ggml_tensor,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_contiguous(k), "ggml_is_contiguous(k)");
    mod.impl.assert(mod.types.ggml_is_contiguous(v), "ggml_is_contiguous(v)");
    mod.impl.assert(mod.types.ggml_is_contiguous(r), "ggml_is_contiguous(r)");
    mod.impl.assert(mod.types.ggml_is_contiguous(tf), "ggml_is_contiguous(tf)");
    mod.impl.assert(mod.types.ggml_is_contiguous(td), "ggml_is_contiguous(td)");
    mod.impl.assert(mod.types.ggml_is_contiguous(state), "ggml_is_contiguous(state)");

    const s = k.ne[0];
    const h = k.ne[1];
    const n_tokens = k.ne[2];
    const n_seqs = state.ne[1];
    {
        mod.impl.assert(v.ne[0] == s and v.ne[1] == h and v.ne[2] == n_tokens, "v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens");
        mod.impl.assert(r.ne[0] == s and r.ne[1] == h and r.ne[2] == n_tokens, "r->ne[0] == S && r->ne[1] == H && r->ne[2] == n_tokens");
        mod.impl.assert(td.ne[0] == s and td.ne[1] == h and td.ne[2] == n_tokens, "td->ne[0] == S && td->ne[1] == H && td->ne[2] == n_tokens");
        mod.impl.assert(mod.types.ggml_nelements(state) == s * s * h * n_seqs, "ggml_nelements(state) == S * S * H * n_seqs");
    }

    // concat output and new_state
    const result = wkvResult(ctx, s, h, n_tokens, n_seqs);

    result.op = mod.impl.ggml_c.GGML_OP_RWKV_WKV6;
    result.src[0] = k;
    result.src[1] = v;
    result.src[2] = r;
    result.src[3] = tf;
    result.src[4] = td;
    result.src[5] = state;

    return result;
}

/// Ports `ggml_gated_linear_attn` (ggml.c:6059 @1579b0254).
pub fn ggml_gated_linear_attn(
    ctx: *mod.context.Context,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    q: *mod.impl.ggml_c.ggml_tensor,
    g: *mod.impl.ggml_c.ggml_tensor,
    state: *mod.impl.ggml_c.ggml_tensor,
    scale: f32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_contiguous(k), "ggml_is_contiguous(k)");
    mod.impl.assert(mod.types.ggml_is_contiguous(v), "ggml_is_contiguous(v)");
    mod.impl.assert(mod.types.ggml_is_contiguous(q), "ggml_is_contiguous(q)");
    mod.impl.assert(mod.types.ggml_is_contiguous(g), "ggml_is_contiguous(g)");
    mod.impl.assert(mod.types.ggml_is_contiguous(state), "ggml_is_contiguous(state)");

    const s = k.ne[0];
    const h = k.ne[1];
    const n_tokens = k.ne[2];
    const n_seqs = state.ne[1];
    {
        mod.impl.assert(v.ne[0] == s and v.ne[1] == h and v.ne[2] == n_tokens, "v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens");
        mod.impl.assert(q.ne[0] == s and q.ne[1] == h and q.ne[2] == n_tokens, "q->ne[0] == S && q->ne[1] == H && q->ne[2] == n_tokens");
        mod.impl.assert(g.ne[0] == s and g.ne[1] == h and g.ne[2] == n_tokens, "g->ne[0] == S && g->ne[1] == H && g->ne[2] == n_tokens");
        mod.impl.assert(mod.types.ggml_nelements(state) == s * s * h * n_seqs, "ggml_nelements(state) == S * S * H * n_seqs");
    }

    // concat output and new_state
    const result = wkvResult(ctx, s, h, n_tokens, n_seqs);

    mod.impl.setOpParamsF32(result, 0, scale);

    result.op = mod.impl.ggml_c.GGML_OP_GATED_LINEAR_ATTN;
    result.src[0] = k;
    result.src[1] = v;
    result.src[2] = q;
    result.src[3] = g;
    result.src[4] = state;

    return result;
}

/// Ports `ggml_rwkv_wkv7` (ggml.c:6102 @1579b0254).
///
/// Note the source order: `r, w, k, v, a, b, state`, which is not the order
/// the shapes are checked in and not `wkv6`'s order either.
pub fn ggml_rwkv_wkv7(
    ctx: *mod.context.Context,
    r: *mod.impl.ggml_c.ggml_tensor,
    w: *mod.impl.ggml_c.ggml_tensor,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    state: *mod.impl.ggml_c.ggml_tensor,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_contiguous(r), "ggml_is_contiguous(r)");
    mod.impl.assert(mod.types.ggml_is_contiguous(w), "ggml_is_contiguous(w)");
    mod.impl.assert(mod.types.ggml_is_contiguous(k), "ggml_is_contiguous(k)");
    mod.impl.assert(mod.types.ggml_is_contiguous(v), "ggml_is_contiguous(v)");
    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");
    mod.impl.assert(mod.types.ggml_is_contiguous(b), "ggml_is_contiguous(b)");
    mod.impl.assert(mod.types.ggml_is_contiguous(state), "ggml_is_contiguous(state)");

    const s = k.ne[0];
    const h = k.ne[1];
    const n_tokens = k.ne[2];
    const n_seqs = state.ne[1];
    {
        mod.impl.assert(w.ne[0] == s and w.ne[1] == h and w.ne[2] == n_tokens, "w->ne[0] == S && w->ne[1] == H && w->ne[2] == n_tokens");
        mod.impl.assert(k.ne[0] == s and k.ne[1] == h and k.ne[2] == n_tokens, "k->ne[0] == S && k->ne[1] == H && k->ne[2] == n_tokens");
        mod.impl.assert(v.ne[0] == s and v.ne[1] == h and v.ne[2] == n_tokens, "v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens");
        mod.impl.assert(a.ne[0] == s and a.ne[1] == h and a.ne[2] == n_tokens, "a->ne[0] == S && a->ne[1] == H && a->ne[2] == n_tokens");
        mod.impl.assert(b.ne[0] == s and b.ne[1] == h and b.ne[2] == n_tokens, "b->ne[0] == S && b->ne[1] == H && b->ne[2] == n_tokens");
        mod.impl.assert(mod.types.ggml_nelements(state) == s * s * h * n_seqs, "ggml_nelements(state) == S * S * H * n_seqs");
    }

    // concat output and new_state
    const result = wkvResult(ctx, s, h, n_tokens, n_seqs);

    result.op = mod.impl.ggml_c.GGML_OP_RWKV_WKV7;
    result.src[0] = r;
    result.src[1] = w;
    result.src[2] = k;
    result.src[3] = v;
    result.src[4] = a;
    result.src[5] = b;
    result.src[6] = state;

    return result;
}

/// Ports `ggml_gated_delta_net_impl` (ggml.c:6535 @1579b0254).
///
/// `state` holds only the initial state; `K` snapshot slots are appended to
/// the result, as in `ggml_ssm_scan`. When `n_tokens > K` only slot 0 is
/// guaranteed; a backend may leave slots 1..K-1 unwritten (ggml.h). The
/// replay tensors are all set or all null; with them, op param 1 is `n_pend`,
/// op param 2 `keep`, and they take `src[6..9]`.
fn gatedDeltaNetImpl(
    ctx: *mod.context.Context,
    q: *mod.impl.ggml_c.ggml_tensor,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    g: *mod.impl.ggml_c.ggml_tensor,
    beta: *mod.impl.ggml_c.ggml_tensor,
    state: *mod.impl.ggml_c.ggml_tensor,
    pend_k: ?*mod.impl.ggml_c.ggml_tensor,
    pend_v: ?*mod.impl.ggml_c.ggml_tensor,
    pend_gb: ?*mod.impl.ggml_c.ggml_tensor,
    n_rep: ?*mod.impl.ggml_c.ggml_tensor,
    k_snapshots: i64,
    keep: bool,
) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_contiguous_rows(q), "ggml_is_contiguous_rows(q)");
    mod.impl.assert(mod.types.ggml_is_contiguous_rows(k), "ggml_is_contiguous_rows(k)");
    mod.impl.assert(mod.types.ggml_is_contiguous_rows(v), "ggml_is_contiguous_rows(v)");
    mod.impl.assert(mod.types.ggml_is_contiguous(g), "ggml_is_contiguous(g)");
    mod.impl.assert(mod.types.ggml_is_contiguous(beta), "ggml_is_contiguous(beta)");
    mod.impl.assert(mod.types.ggml_is_contiguous(state), "ggml_is_contiguous(state)");

    mod.impl.assert(q.type == mod.impl.ggml_c.GGML_TYPE_F32, "q->type == GGML_TYPE_F32");
    mod.impl.assert(k.type == mod.impl.ggml_c.GGML_TYPE_F32, "k->type == GGML_TYPE_F32");
    mod.impl.assert(v.type == mod.impl.ggml_c.GGML_TYPE_F32, "v->type == GGML_TYPE_F32");
    mod.impl.assert(g.type == mod.impl.ggml_c.GGML_TYPE_F32, "g->type == GGML_TYPE_F32");
    mod.impl.assert(beta.type == mod.impl.ggml_c.GGML_TYPE_F32, "beta->type == GGML_TYPE_F32");
    mod.impl.assert(state.type == mod.impl.ggml_c.GGML_TYPE_F32, "state->type == GGML_TYPE_F32");

    const s_v = v.ne[0];
    const h = v.ne[1];
    const n_tokens = v.ne[2];
    const n_seqs = v.ne[3];

    // gate: scalar [1, H, T, B] or vector [S_v, H, T, B] (KDA)
    mod.impl.assert(g.ne[0] == 1 or g.ne[0] == s_v, "g->ne[0] == 1 || g->ne[0] == S_v");
    mod.impl.assert(beta.ne[0] == 1, "beta->ne[0] == 1");

    // state holds the initial state s0 only: [S_v, S_v, H, n_seqs].
    mod.impl.assert(state.ne[0] == s_v, "state->ne[0] == S_v");
    mod.impl.assert(state.ne[1] == s_v, "state->ne[1] == S_v");
    mod.impl.assert(state.ne[2] == h, "state->ne[2] == H");
    mod.impl.assert(state.ne[3] == n_seqs, "state->ne[3] == n_seqs");
    mod.impl.assert(k_snapshots >= 1, "K >= 1");

    const state_rows = k_snapshots * s_v * n_seqs;
    const ne = [4]i64{ s_v * h, n_tokens * n_seqs + state_rows, 1, 1 };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);

    mod.impl.setOpParamsI32(result, 0, @intCast(k_snapshots));

    result.op = mod.impl.ggml_c.GGML_OP_GATED_DELTA_NET;
    result.src[0] = q;
    result.src[1] = k;
    result.src[2] = v;
    result.src[3] = g;
    result.src[4] = beta;
    result.src[5] = state;

    const replay = pend_k != null;
    mod.impl.assert(
        (pend_v != null) == replay and (pend_gb != null) == replay and (n_rep != null) == replay,
        "(pend_v != NULL) == replay && (pend_gb != NULL) == replay && (n_rep != NULL) == replay",
    );
    mod.impl.assert(replay or !keep, "replay || !keep");
    if (replay) {
        const pk = pend_k.?;
        const pv = pend_v.?;
        const pgb = pend_gb.?;
        const nr = n_rep.?;
        const n_pend = pk.ne[2];

        mod.impl.assert(k_snapshots == 1, "K == 1");
        mod.impl.assert(
            pk.type == mod.impl.ggml_c.GGML_TYPE_F32 and pv.type == mod.impl.ggml_c.GGML_TYPE_F32 and pgb.type == mod.impl.ggml_c.GGML_TYPE_F32,
            "pend_k->type == GGML_TYPE_F32 && pend_v->type == GGML_TYPE_F32 && pend_gb->type == GGML_TYPE_F32",
        );
        mod.impl.assert(nr.type == mod.impl.ggml_c.GGML_TYPE_I32, "n_rep->type == GGML_TYPE_I32");
        mod.impl.assert(
            pk.nb[0] == @sizeOf(f32) and pv.nb[0] == @sizeOf(f32) and pgb.nb[0] == @sizeOf(f32),
            "pend_k->nb[0] == sizeof(float) && pend_v->nb[0] == sizeof(float) && pend_gb->nb[0] == sizeof(float)",
        );
        mod.impl.assert(
            pk.ne[0] == k.ne[0] and pk.ne[1] == k.ne[1] and pk.ne[3] == n_seqs,
            "pend_k->ne[0]  == k->ne[0] && pend_k->ne[1]  == k->ne[1] && pend_k->ne[3]  == n_seqs",
        );
        mod.impl.assert(
            pv.ne[0] == s_v and pv.ne[1] == h and pv.ne[2] == n_pend and pv.ne[3] == n_seqs,
            "pend_v->ne[0]  == S_v      && pend_v->ne[1]  == H        && pend_v->ne[2]  == n_pend   && pend_v->ne[3]  == n_seqs",
        );
        mod.impl.assert(
            pgb.ne[0] == g.ne[0] and pgb.ne[1] == h and pgb.ne[2] == 2 * n_pend and pgb.ne[3] == n_seqs,
            "pend_gb->ne[0] == g->ne[0] && pend_gb->ne[1] == H        && pend_gb->ne[2] == 2*n_pend && pend_gb->ne[3] == n_seqs",
        );
        mod.impl.assert(mod.types.ggml_is_contiguous(nr) and mod.types.ggml_nelements(nr) == n_seqs, "ggml_is_contiguous(n_rep) && ggml_nelements(n_rep) == n_seqs");

        mod.impl.setOpParamsI32(result, 1, @intCast(n_pend));
        mod.impl.setOpParamsI32(result, 2, if (keep) 1 else 0);

        result.src[6] = pk;
        result.src[7] = pv;
        result.src[8] = pgb;
        result.src[9] = nr;
    }

    return result;
}

/// Ports `ggml_gated_delta_net_ext` (ggml.c:6619 @1579b0254).
///
/// The gated delta net with an optional replay of the previous ubatch's
/// pending tokens, so a rollback drops pending tokens instead of restoring a
/// snapshot. The output packs the attention scores, then one state.
///
/// Parameters:
/// - `ctx`: the context the result is allocated in.
/// - `q`, `k`, `v`, `g`, `beta`, `state`: as `ggml_gated_delta_net`.
/// - `pend_k`, `pend_v`, `pend_gb`, `n_rep`: the replay inputs, all or none.
/// - `keep`: the state output is the state after the replay, not the final one.
///
/// Return: a new F32 tensor owned by `ctx`.
pub fn ggml_gated_delta_net_ext(
    ctx: *mod.context.Context,
    q: *mod.impl.ggml_c.ggml_tensor,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    g: *mod.impl.ggml_c.ggml_tensor,
    beta: *mod.impl.ggml_c.ggml_tensor,
    state: *mod.impl.ggml_c.ggml_tensor,
    pend_k: ?*mod.impl.ggml_c.ggml_tensor,
    pend_v: ?*mod.impl.ggml_c.ggml_tensor,
    pend_gb: ?*mod.impl.ggml_c.ggml_tensor,
    n_rep: ?*mod.impl.ggml_c.ggml_tensor,
    keep: bool,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return gatedDeltaNetImpl(ctx, q, k, v, g, beta, state, pend_k, pend_v, pend_gb, n_rep, 1, keep);
}

/// Ports `ggml_gated_delta_net` (ggml.c:6635 @1579b0254).
///
/// Deprecated upstream in favour of `ggml_gated_delta_net_ext`: no replay,
/// `K` state snapshots, most recent first.
///
/// Parameters:
/// - `ctx`: the context the result is allocated in.
/// - `q`, `k`, `v`, `g`, `beta`, `state`: the inputs (ggml.h).
/// - `k_snapshots`: `K`, the number of state slots, at least 1.
///
/// Return: a new F32 tensor owned by `ctx`.
pub fn ggml_gated_delta_net(
    ctx: *mod.context.Context,
    q: *mod.impl.ggml_c.ggml_tensor,
    k: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    g: *mod.impl.ggml_c.ggml_tensor,
    beta: *mod.impl.ggml_c.ggml_tensor,
    state: *mod.impl.ggml_c.ggml_tensor,
    k_snapshots: i64,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return gatedDeltaNetImpl(ctx, q, k, v, g, beta, state, null, null, null, null, k_snapshots, false);
}

/// Ports `ggml_lightning_indexer` (ggml.c:6649 @1579b0254).
///
/// Scores every key against every query for sparse-attention selection, so the
/// result is `[n_kv, n_tokens, 1, n_batch]` rather than an attention output.
pub fn ggml_lightning_indexer(
    ctx: *mod.context.Context,
    q: *mod.impl.ggml_c.ggml_tensor,
    k: *mod.impl.ggml_c.ggml_tensor,
    weights: *mod.impl.ggml_c.ggml_tensor,
    mask: *mod.impl.ggml_c.ggml_tensor,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(q.type == mod.impl.ggml_c.GGML_TYPE_F32, "q->type == GGML_TYPE_F32");
    mod.impl.assert(weights.type == mod.impl.ggml_c.GGML_TYPE_F32, "weights->type == GGML_TYPE_F32");
    mod.impl.assert(mask.type == mod.impl.ggml_c.GGML_TYPE_F16, "mask->type == GGML_TYPE_F16");
    mod.impl.assert(q.ne[0] == k.ne[0], "q->ne[0] == k->ne[0]");
    mod.impl.assert(mask.ne[0] == k.ne[2], "mask->ne[0] == k->ne[2]");
    mod.impl.assert(q.ne[1] == weights.ne[0], "q->ne[1] == weights->ne[0]");
    mod.impl.assert(k.ne[1] == 1, "k->ne[1] == 1");
    mod.impl.assert(mask.ne[1] == q.ne[2], "mask->ne[1] == q->ne[2]");
    mod.impl.assert(q.ne[2] == weights.ne[1], "q->ne[2] == weights->ne[1]");
    mod.impl.assert(weights.ne[2] == 1, "weights->ne[2] == 1");
    mod.impl.assert(mask.ne[2] == 1, "mask->ne[2] == 1");
    mod.impl.assert(q.ne[3] == k.ne[3], "q->ne[3] == k->ne[3]");
    mod.impl.assert(k.ne[3] == weights.ne[3], "k->ne[3] == weights->ne[3]");
    mod.impl.assert(@rem(weights.ne[3], mask.ne[3]) == 0, "weights->ne[3] % mask->ne[3] == 0");

    const ne = [4]i64{ k.ne[2], q.ne[2], 1, q.ne[3] };
    const result = mod.context.ggml_new_tensor(ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4, &ne);

    result.op = mod.impl.ggml_c.GGML_OP_LIGHTNING_INDEXER;
    result.src[0] = q;
    result.src[1] = k;
    result.src[2] = weights;
    result.src[3] = mask;

    return result;
}

// -----------------------------------------------------------------------------
// DeepSeek-V4 hyper-connections
//
// A residual stream carried at `hc` parallel widths instead of one. `pre`
// collapses the widths going into a block, `comb` builds the mixing matrix,
// and `post` expands back out.

/// Ports `ggml_dsv4_hc_comb` (ggml.c:6685 @1579b0254).
///
/// `hc` is recovered from the input width by solving `(2 + i)*i == hc_mix_dim`
/// -- the mixes tensor packs an `hc x hc` matrix plus two `hc`-wide vectors --
/// and the C then asserts the answer is 4, so only that width works today.
pub fn ggml_dsv4_hc_comb(
    ctx: *mod.context.Context,
    mixes: *mod.impl.ggml_c.ggml_tensor,
    scale: *mod.impl.ggml_c.ggml_tensor,
    base: *mod.impl.ggml_c.ggml_tensor,
    eps: f32,
    n_iter: i32,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mixes.type == mod.impl.ggml_c.GGML_TYPE_F32, "mixes->type == GGML_TYPE_F32");
    mod.impl.assert(scale.type == mod.impl.ggml_c.GGML_TYPE_F32, "scale->type == GGML_TYPE_F32");
    mod.impl.assert(base.type == mod.impl.ggml_c.GGML_TYPE_F32, "base->type == GGML_TYPE_F32");
    mod.impl.assert(n_iter > 0, "n_iter > 0");

    const hc_mix_dim = mixes.ne[0];
    const n_tokens = mixes.ne[1];

    var hc: i64 = 0;
    var i: i64 = 1;
    while (i * i + 2 * i <= hc_mix_dim) : (i += 1) {
        if ((2 + i) * i == hc_mix_dim) {
            hc = i;
            break;
        }
    }

    mod.impl.assert(hc > 0, "hc > 0");
    mod.impl.assert(hc == 4, "hc == 4");
    mod.impl.assert(mixes.ne[2] == 1, "mixes->ne[2] == 1");
    mod.impl.assert(mixes.ne[3] == 1, "mixes->ne[3] == 1");
    mod.impl.assert(scale.ne[0] >= 3, "scale->ne[0] >= 3");
    mod.impl.assert(scale.ne[1] == 1, "scale->ne[1] == 1");
    mod.impl.assert(scale.ne[2] == 1, "scale->ne[2] == 1");
    mod.impl.assert(scale.ne[3] == 1, "scale->ne[3] == 1");
    mod.impl.assert(base.ne[0] == hc_mix_dim, "base->ne[0] == hc_mix_dim");
    mod.impl.assert(base.ne[1] == 1, "base->ne[1] == 1");
    mod.impl.assert(base.ne[2] == 1, "base->ne[2] == 1");
    mod.impl.assert(base.ne[3] == 1, "base->ne[3] == 1");

    const result = mod.context.ggml_new_tensor_3d(ctx, mod.impl.ggml_c.GGML_TYPE_F32, hc, hc, n_tokens);

    mod.impl.setOpParamsF32(result, 0, eps);
    mod.impl.setOpParamsI32(result, 1, n_iter);

    result.op = mod.impl.ggml_c.GGML_OP_DSV4_HC_COMB;
    result.src[0] = mixes;
    result.src[1] = scale;
    result.src[2] = base;

    return result;
}

/// Ports `ggml_dsv4_hc_pre_impl` (ggml.c:6736 @1579b0254): the plain and
/// gated forms share the constructor, and op_params record which one this
/// is -- `scale` in slot 0, `gated` in slot 1 -- since both are
/// `GGML_OP_DSV4_HC_PRE`.
fn dsv4HcPreImpl(ctx: *mod.context.Context, x: *mod.impl.ggml_c.ggml_tensor, weights: *mod.impl.ggml_c.ggml_tensor, scale: f32, gated: bool) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(x.type == mod.impl.ggml_c.GGML_TYPE_F32, "x->type == GGML_TYPE_F32");
    mod.impl.assert(weights.type == mod.impl.ggml_c.GGML_TYPE_F32, "weights->type == GGML_TYPE_F32");

    const n_embd = x.ne[0];
    const hc = x.ne[1];
    const n_tokens = x.ne[2];

    mod.impl.assert(hc > 0, "hc > 0");
    mod.impl.assert(x.ne[3] == 1, "x->ne[3] == 1");
    if (gated) {
        mod.impl.assert(weights.ne[0] == n_embd, "weights->ne[0] == n_embd");
        mod.impl.assert(weights.ne[1] == hc, "weights->ne[1] == hc");
        mod.impl.assert(weights.ne[2] == n_tokens, "weights->ne[2] == n_tokens");
    } else {
        mod.impl.assert(weights.ne[0] == hc, "weights->ne[0] == hc");
        mod.impl.assert(weights.ne[1] == n_tokens, "weights->ne[1] == n_tokens");
        mod.impl.assert(weights.ne[2] == 1, "weights->ne[2] == 1");
    }
    mod.impl.assert(weights.ne[3] == 1, "weights->ne[3] == 1");

    const result = mod.context.ggml_new_tensor_2d(ctx, mod.impl.ggml_c.GGML_TYPE_F32, n_embd, n_tokens);

    mod.impl.setOpParamsF32(result, 0, scale);
    mod.impl.setOpParamsI32(result, 1, if (gated) 1 else 0);

    result.op = mod.impl.ggml_c.GGML_OP_DSV4_HC_PRE;
    result.src[0] = x;
    result.src[1] = weights;

    return result;
}

/// Ports `ggml_dsv4_hc_pre` (ggml.c:6774 @1579b0254).
pub fn ggml_dsv4_hc_pre(ctx: *mod.context.Context, x: *mod.impl.ggml_c.ggml_tensor, weights: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return dsv4HcPreImpl(ctx, x, weights, 1.0, false);
}

/// Ports `ggml_dsv4_hc_pre_gated` (ggml.c:6781 @1579b0254): `hc_pre` with a
/// per-element sigmoid gate of shape `[n_embd, hc, n_tokens]`.
pub fn ggml_dsv4_hc_pre_gated(ctx: *mod.context.Context, x: *mod.impl.ggml_c.ggml_tensor, gate: *mod.impl.ggml_c.ggml_tensor, scale: f32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return dsv4HcPreImpl(ctx, x, gate, scale, true);
}

/// Ports `ggml_dsv4_hc_post` (ggml.c:6791 @1579b0254). A null `comb` is
/// the identity: each stream keeps its own residual.
pub fn ggml_dsv4_hc_post(
    ctx: *mod.context.Context,
    x: *mod.impl.ggml_c.ggml_tensor,
    residual: *mod.impl.ggml_c.ggml_tensor,
    post: *mod.impl.ggml_c.ggml_tensor,
    comb: ?*mod.impl.ggml_c.ggml_tensor,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(x.type == mod.impl.ggml_c.GGML_TYPE_F32, "x->type == GGML_TYPE_F32");
    mod.impl.assert(residual.type == mod.impl.ggml_c.GGML_TYPE_F32, "residual->type == GGML_TYPE_F32");
    mod.impl.assert(post.type == mod.impl.ggml_c.GGML_TYPE_F32, "post->type == GGML_TYPE_F32");

    const n_embd = x.ne[0];
    const n_tokens = x.ne[1];
    const hc = residual.ne[1];

    mod.impl.assert(hc > 0, "hc > 0");
    mod.impl.assert(x.ne[2] == 1, "x->ne[2] == 1");
    mod.impl.assert(x.ne[3] == 1, "x->ne[3] == 1");

    mod.impl.assert(residual.ne[0] == n_embd, "residual->ne[0] == n_embd");
    mod.impl.assert(residual.ne[2] == n_tokens, "residual->ne[2] == n_tokens");
    mod.impl.assert(residual.ne[3] == 1, "residual->ne[3] == 1");

    mod.impl.assert(post.ne[0] == hc, "post->ne[0] == hc");
    mod.impl.assert(post.ne[1] == n_tokens, "post->ne[1] == n_tokens");
    mod.impl.assert(post.ne[2] == 1, "post->ne[2] == 1");
    mod.impl.assert(post.ne[3] == 1, "post->ne[3] == 1");

    if (comb) |cb| {
        mod.impl.assert(cb.type == mod.impl.ggml_c.GGML_TYPE_F32, "comb->type == GGML_TYPE_F32");
        mod.impl.assert(cb.ne[0] == hc, "comb->ne[0] == hc");
        mod.impl.assert(cb.ne[1] == hc, "comb->ne[1] == hc");
        mod.impl.assert(cb.ne[2] == n_tokens, "comb->ne[2] == n_tokens");
        mod.impl.assert(cb.ne[3] == 1, "comb->ne[3] == 1");
    }

    const result = mod.context.ggml_new_tensor_3d(ctx, mod.impl.ggml_c.GGML_TYPE_F32, n_embd, hc, n_tokens);

    result.op = mod.impl.ggml_c.GGML_OP_DSV4_HC_POST;
    result.src[0] = x;
    result.src[1] = residual;
    result.src[2] = post;
    result.src[3] = comb;

    return result;
}

/// Ports `ggml_top_k_mask` (ggml.c:6839 @1579b0254): the sparse-attention
/// mask, keeping the cells of each row's live picks and its extra cells and
/// setting the rest to -inf.
pub fn ggml_top_k_mask(
    ctx: *mod.context.Context,
    mask: *mod.impl.ggml_c.ggml_tensor,
    top_k: *mod.impl.ggml_c.ggml_tensor,
    score: ?*mod.impl.ggml_c.ggml_tensor,
    blocks: ?*mod.impl.ggml_c.ggml_tensor,
    extra: ?*mod.impl.ggml_c.ggml_tensor,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mask.type == mod.impl.ggml_c.GGML_TYPE_F16 or mask.type == mod.impl.ggml_c.GGML_TYPE_F32, "mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32");
    mod.impl.assert(mask.nb[0] == mod.types.ggml_type_size(mask.type), "mask->nb[0] == ggml_type_size(mask->type)");
    mod.impl.assert(top_k.type == mod.impl.ggml_c.GGML_TYPE_I32, "top_k->type == GGML_TYPE_I32");
    mod.impl.assert(@rem(top_k.ne[1], mask.ne[1]) == 0 and @rem(top_k.ne[2], mask.ne[2]) == 0 and @rem(top_k.ne[3], mask.ne[3]) == 0, "top_k->ne[1] % mask->ne[1] == 0 && top_k->ne[2] % mask->ne[2] == 0 && top_k->ne[3] % mask->ne[3] == 0");

    if (score) |sc| {
        mod.impl.assert(sc.type == mod.impl.ggml_c.GGML_TYPE_F32, "score->type == GGML_TYPE_F32");
        mod.impl.assert(sc.ne[1] == top_k.ne[1] and sc.ne[2] == top_k.ne[2] and sc.ne[3] == top_k.ne[3], "score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]");
    }

    if (blocks) |bl| {
        mod.impl.assert(bl.type == mod.impl.ggml_c.GGML_TYPE_I32, "blocks->type == GGML_TYPE_I32");
        mod.impl.assert(bl.ne[2] == 1 and bl.ne[3] == 1, "blocks->ne[2] == 1 && blocks->ne[3] == 1");
        mod.impl.assert(score == null or bl.ne[1] == score.?.ne[0], "!score || blocks->ne[1] == score->ne[0]");
    }

    if (extra) |ex| {
        mod.impl.assert(ex.type == mod.impl.ggml_c.GGML_TYPE_I32, "extra->type == GGML_TYPE_I32");
        mod.impl.assert(ex.ne[1] == top_k.ne[1] and ex.ne[2] == top_k.ne[2] and ex.ne[3] == top_k.ne[3], "extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]");
    }

    const result = mod.context.ggml_new_tensor_4d(ctx, mask.type, mask.ne[0], top_k.ne[1], top_k.ne[2], top_k.ne[3]);

    result.op = mod.impl.ggml_c.GGML_OP_TOP_K_MASK;
    result.src[0] = mask;
    result.src[1] = top_k;
    result.src[2] = score;
    result.src[3] = blocks;
    result.src[4] = extra;
    return result;
}

// -----------------------------------------------------------------------------
// Caller-supplied kernels
//
// An escape hatch: the caller hands over a function pointer and the CPU
// backend calls it during evaluation. The pointer, a task count, and an opaque
// userdata pointer are stashed in `op_params`, which is why these are the only
// ops whose parameters are not plain numbers.

/// The shared body of `ggml_map_custom1_impl`, `ggml_map_custom2_impl` and
/// `ggml_map_custom3_impl` (ggml.c:6183, 6227, 6275 @1579b0254).
///
/// The three C functions differ only in how many sources they wire up and
/// which `ggml_map_customN_op_params` they write. Those three structs have
/// identical layout -- a function pointer, an `int`, and a `void *` -- so one
/// generic body covers all three, with `srcs` supplying the difference.
inline fn mapCustomImpl(
    ctx: *mod.context.Context,
    srcs: []const *mod.impl.ggml_c.ggml_tensor,
    op: mod.impl.ggml_c.enum_ggml_op,
    fun: ?*const anyopaque,
    n_tasks: c_int,
    userdata: ?*anyopaque,
    inplace: bool,
) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(n_tasks == mod.impl.ggml_c.GGML_N_TASKS_MAX or n_tasks > 0, "n_tasks == GGML_N_TASKS_MAX || n_tasks > 0");

    const result = dupOrView(ctx, srcs[0], inplace);

    mod.impl.setOpParamsValue(result, mod.impl.CustomOpParams{
        .fun = fun,
        .n_tasks = n_tasks,
        .userdata = userdata,
    });

    result.op = op;
    for (srcs, 0..) |src, i| result.src[i] = src;

    return result;
}

/// Ports `ggml_map_custom1` (ggml.c:6207 @1579b0254).
pub fn ggml_map_custom1(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    fun: mod.impl.ggml_c.ggml_custom1_op_t,
    n_tasks: c_int,
    userdata: ?*anyopaque,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return mapCustomImpl(ctx, &.{a}, mod.impl.ggml_c.GGML_OP_MAP_CUSTOM1, @ptrCast(fun), n_tasks, userdata, false);
}

/// Ports `ggml_map_custom1_inplace` (ggml.c:6216 @1579b0254).
pub fn ggml_map_custom1_inplace(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    fun: mod.impl.ggml_c.ggml_custom1_op_t,
    n_tasks: c_int,
    userdata: ?*anyopaque,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return mapCustomImpl(ctx, &.{a}, mod.impl.ggml_c.GGML_OP_MAP_CUSTOM1, @ptrCast(fun), n_tasks, userdata, true);
}

/// Ports `ggml_map_custom2` (ggml.c:6253 @1579b0254).
pub fn ggml_map_custom2(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    fun: mod.impl.ggml_c.ggml_custom2_op_t,
    n_tasks: c_int,
    userdata: ?*anyopaque,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return mapCustomImpl(ctx, &.{ a, b }, mod.impl.ggml_c.GGML_OP_MAP_CUSTOM2, @ptrCast(fun), n_tasks, userdata, false);
}

/// Ports `ggml_map_custom2_inplace` (ggml.c:6263 @1579b0254).
pub fn ggml_map_custom2_inplace(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    fun: mod.impl.ggml_c.ggml_custom2_op_t,
    n_tasks: c_int,
    userdata: ?*anyopaque,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return mapCustomImpl(ctx, &.{ a, b }, mod.impl.ggml_c.GGML_OP_MAP_CUSTOM2, @ptrCast(fun), n_tasks, userdata, true);
}

/// Ports `ggml_map_custom3` (ggml.c:6303 @1579b0254).
pub fn ggml_map_custom3(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    c_arg: *mod.impl.ggml_c.ggml_tensor,
    fun: mod.impl.ggml_c.ggml_custom3_op_t,
    n_tasks: c_int,
    userdata: ?*anyopaque,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return mapCustomImpl(ctx, &.{ a, b, c_arg }, mod.impl.ggml_c.GGML_OP_MAP_CUSTOM3, @ptrCast(fun), n_tasks, userdata, false);
}

/// Ports `ggml_map_custom3_inplace` (ggml.c:6314 @1579b0254).
pub fn ggml_map_custom3_inplace(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    c_arg: *mod.impl.ggml_c.ggml_tensor,
    fun: mod.impl.ggml_c.ggml_custom3_op_t,
    n_tasks: c_int,
    userdata: ?*anyopaque,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    return mapCustomImpl(ctx, &.{ a, b, c_arg }, mod.impl.ggml_c.GGML_OP_MAP_CUSTOM3, @ptrCast(fun), n_tasks, userdata, true);
}

comptime {
    // the params of an internal op follow the custom op params: the static_assert before ggml_custom_4d in ggml.c
    std.debug.assert(@sizeOf(mod.impl.CustomOpParams) <= mod.impl.ggml_c.GGML_INTERNAL_OP_PARAMS * @sizeOf(i32));
}

/// Ports `ggml_custom_4d` (ggml.c:6328 @1579b0254).
///
/// The general form: the caller states the result shape outright rather than
/// inheriting it from an input, and passes its sources as an array.
///
/// Parameters:
/// - `type`, `ne0`..`ne3`: the result's type and shape.
/// - `args`: `n_args` sources, wired to `src[0..n_args]`.
/// - `fun`, `n_tasks`, `userdata`: the kernel and how to schedule it. A null
///   `fun` makes an internal op, whose id `userdata` must then point to.
///
/// Return: a new tensor owned by `ctx`.
pub fn ggml_custom_4d(
    ctx: *mod.context.Context,
    t: mod.impl.ggml_c.enum_ggml_type,
    ne0: i64,
    ne1: i64,
    ne2: i64,
    ne3: i64,
    args: [*c]?*mod.impl.ggml_c.ggml_tensor,
    n_args: c_int,
    fun: mod.impl.ggml_c.ggml_custom_op_t,
    n_tasks: c_int,
    userdata: ?*anyopaque,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(n_args < mod.impl.ggml_c.GGML_MAX_SRC, "n_args < GGML_MAX_SRC");
    mod.impl.assert(fun != null or userdata != null, "fun != NULL || userdata != NULL"); // an internal op needs its id

    const result = mod.context.ggml_new_tensor_4d(ctx, t, ne0, ne1, ne2, ne3);

    mod.impl.setOpParamsValue(result, mod.impl.CustomOpParams{
        .fun = @ptrCast(fun),
        .n_tasks = n_tasks,
        .userdata = userdata,
    });

    result.op = mod.impl.ggml_c.GGML_OP_CUSTOM;
    var i: usize = 0;
    while (i < @as(usize, @intCast(n_args))) : (i += 1) {
        result.src[i] = args[i];
    }

    return result;
}

/// Ports `ggml_custom_inplace` (ggml.c:6361 @1579b0254).
///
/// Note the source shift: `a` takes `src[0]` and the extra arguments start at
/// `src[1]`, which is why the bound is one lower than `ggml_custom_4d`'s.
pub fn ggml_custom_inplace(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    args: [*c]?*mod.impl.ggml_c.ggml_tensor,
    n_args: c_int,
    fun: mod.impl.ggml_c.ggml_custom_op_t,
    n_tasks: c_int,
    userdata: ?*anyopaque,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(n_args < mod.impl.ggml_c.GGML_MAX_SRC - 1, "n_args < GGML_MAX_SRC - 1");
    mod.impl.assert(fun != null or userdata != null, "fun != NULL || userdata != NULL"); // an internal op needs its id

    const result = mod.context.ggml_view_tensor(ctx, a);

    mod.impl.setOpParamsValue(result, mod.impl.CustomOpParams{
        .fun = @ptrCast(fun),
        .n_tasks = n_tasks,
        .userdata = userdata,
    });

    result.op = mod.impl.ggml_c.GGML_OP_CUSTOM;
    result.src[0] = a;
    var i: usize = 0;
    while (i < @as(usize, @intCast(n_args))) : (i += 1) {
        result.src[i + 1] = args[i];
    }

    return result;
}

/// Ports `ggml_sleep` (ggml.c:6394 @1579b0254).
///
/// A busy-wait for scheduling and backend tests. The result aliases `a`; the
/// op only delays and never touches the data.
///
/// Parameters:
/// - `ctx`: the context the view is allocated in.
/// - `a`: the tensor to wait after.
/// - `us`: microseconds to wait, not negative.
///
/// Return: a full view of `a`, owned by `ctx`.
pub fn ggml_sleep(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, us: i32) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(us >= 0, "us >= 0");

    const result = mod.context.ggml_view_tensor(ctx, a);
    _ = mod.context.ggml_format_name(result, "%s (sleep)", &a.name);

    mod.impl.setOpParamsI32(result, 0, us);

    result.op = mod.impl.ggml_c.GGML_OP_SLEEP;
    result.src[0] = a;

    return result;
}

// -----------------------------------------------------------------------------
// Training
//
// Loss and optimiser steps. These exist for ggml's own training support and
// are not reached by inference.

/// Ports `ggml_cross_entropy_loss` (ggml.c:6413 @1579b0254).
///
/// Reduces to a single scalar, which is what `ggml_set_loss` then marks.
pub fn ggml_cross_entropy_loss(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_are_same_shape(a, b), "ggml_are_same_shape(a, b)");

    const result = mod.context.ggml_new_tensor_1d(ctx, a.type, 1);

    result.op = mod.impl.ggml_c.GGML_OP_CROSS_ENTROPY_LOSS;
    result.src[0] = a;
    result.src[1] = b;

    return result;
}

/// Ports `ggml_cross_entropy_loss_back` (ggml.c:6430 @1579b0254).
///
/// `a` is the incoming scalar gradient; the result has `b`'s shape.
pub fn ggml_cross_entropy_loss_back(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, b: *mod.impl.ggml_c.ggml_tensor, c_arg: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(mod.types.ggml_is_scalar(a), "ggml_is_scalar(a)");
    mod.impl.assert(mod.types.ggml_are_same_shape(b, c_arg), "ggml_are_same_shape(b, c)");

    const result = mod.context.ggml_dup_tensor(ctx, b);

    result.op = mod.impl.ggml_c.GGML_OP_CROSS_ENTROPY_LOSS_BACK;
    result.src[0] = a;
    result.src[1] = b;
    result.src[2] = c_arg;

    return result;
}

/// Ports `ggml_opt_step_adamw` (ggml.c:6450 @1579b0254).
///
/// Updates `a` in place, so the result is a view of it rather than new
/// storage. `adamw_params` is a 7-element f32 vector holding the learning
/// rate, the two betas, epsilon, weight decay, and the two bias corrections.
pub fn ggml_opt_step_adamw(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    grad: *mod.impl.ggml_c.ggml_tensor,
    m: *mod.impl.ggml_c.ggml_tensor,
    v: *mod.impl.ggml_c.ggml_tensor,
    adamw_params: *mod.impl.ggml_c.ggml_tensor,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert((a.flags & mod.impl.ggml_c.GGML_TENSOR_FLAG_PARAM) != 0, "a->flags & GGML_TENSOR_FLAG_PARAM");
    mod.impl.assert(mod.types.ggml_are_same_shape(a, grad), "ggml_are_same_shape(a, grad)");
    mod.impl.assert(mod.types.ggml_are_same_shape(a, m), "ggml_are_same_shape(a, m)");
    mod.impl.assert(mod.types.ggml_are_same_shape(a, v), "ggml_are_same_shape(a, v)");
    mod.impl.assert(adamw_params.type == mod.impl.ggml_c.GGML_TYPE_F32, "adamw_params->type == GGML_TYPE_F32");
    mod.impl.assert(mod.types.ggml_nelements(adamw_params) == 7, "ggml_nelements(adamw_params) == 7");

    const result = mod.context.ggml_view_tensor(ctx, a);

    result.op = mod.impl.ggml_c.GGML_OP_OPT_STEP_ADAMW;
    result.src[0] = a;
    result.src[1] = grad;
    result.src[2] = m;
    result.src[3] = v;
    result.src[4] = adamw_params;

    return result;
}

/// Ports `ggml_opt_step_sgd` (ggml.c:6478 @1579b0254).
///
/// `params` is a 2-element f32 vector: learning rate and weight decay.
pub fn ggml_opt_step_sgd(ctx: *mod.context.Context, a: *mod.impl.ggml_c.ggml_tensor, grad: *mod.impl.ggml_c.ggml_tensor, params: *mod.impl.ggml_c.ggml_tensor) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert((a.flags & mod.impl.ggml_c.GGML_TENSOR_FLAG_PARAM) != 0, "a->flags & GGML_TENSOR_FLAG_PARAM");
    mod.impl.assert(mod.types.ggml_are_same_shape(a, grad), "ggml_are_same_shape(a, grad)");
    mod.impl.assert(params.type == mod.impl.ggml_c.GGML_TYPE_F32, "params->type == GGML_TYPE_F32");
    mod.impl.assert(mod.types.ggml_nelements(params) == 2, "ggml_nelements(params) == 2");

    const result = mod.context.ggml_view_tensor(ctx, a);

    result.op = mod.impl.ggml_c.GGML_OP_OPT_STEP_SGD;
    result.src[0] = a;
    result.src[1] = grad;
    result.src[2] = params;

    return result;
}

// -----------------------------------------------------------------------------
// Triangular solve

/// Ports `ggml_solve_tri` (ggml.c:6500 @1579b0254).
///
/// Solves `A X = B` for `X` with `A` triangular. The three booleans describe
/// which variant, but the C asserts `lower && left && !uni`, so only the
/// lower-triangular left-sided non-unit case is actually supported -- the
/// other combinations abort. The parameters are not written to `op_params`:
/// there is only one legal setting, so a backend has nothing to read.
pub fn ggml_solve_tri(
    ctx: *mod.context.Context,
    a: *mod.impl.ggml_c.ggml_tensor,
    b: *mod.impl.ggml_c.ggml_tensor,
    left: bool,
    lower: bool,
    uni: bool,
) callconv(.c) *mod.impl.ggml_c.ggml_tensor {
    mod.impl.assert(a.type == mod.impl.ggml_c.GGML_TYPE_F32, "a->type == GGML_TYPE_F32");
    mod.impl.assert(b.type == mod.impl.ggml_c.GGML_TYPE_F32, "b->type == GGML_TYPE_F32");

    // A must be square and lower diagonal
    mod.impl.assert(a.ne[0] == a.ne[1], "a->ne[0] == a->ne[1]");
    // B must have same outer dimension as A
    mod.impl.assert(a.ne[1] == b.ne[1], "a->ne[1] == b->ne[1]");

    // batch dimensions must be equal
    mod.impl.assert(a.ne[2] == b.ne[2], "a->ne[2] == b->ne[2]");
    mod.impl.assert(a.ne[3] == b.ne[3], "a->ne[3] == b->ne[3]");

    mod.impl.assert(mod.types.ggml_is_contiguous(a), "ggml_is_contiguous(a)");
    mod.impl.assert(mod.types.ggml_is_contiguous(b), "ggml_is_contiguous(b)");

    mod.impl.assert(lower and left and !uni, "lower && left && !uni");

    const result = mod.context.ggml_new_tensor_4d(ctx, mod.impl.ggml_c.GGML_TYPE_F32, b.ne[0], b.ne[1], b.ne[2], b.ne[3]);

    result.op = mod.impl.ggml_c.GGML_OP_SOLVE_TRI;
    result.src[0] = a;
    result.src[1] = b;

    return result;
}

// -----------------------------------------------------------------------------
// Unit Tests for sorting, generation, and flags

test "argsort returns indices, top_k narrows them" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const logits = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 32000, 4);

    const sorted = ggml_argsort(&ctx, logits, mod.impl.ggml_c.GGML_SORT_ORDER_DESC);
    // Indices, so i32 regardless of input type, and the same shape.
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_I32), sorted.type);
    try std.testing.expect(mod.types.ggml_are_same_shape(sorted, logits));
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_SORT_ORDER_DESC)), mod.impl.getOpParamsI32(sorted, 0));

    // The dedicated op produces a narrow result directly.
    const top = ggml_top_k(&ctx, logits, 40);
    try std.testing.expectEqual(@as(i64, 40), top.ne[0]);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_TOP_K), top.op);

    // The composite sorts everything, then views the head of each row.
    const via_sort = ggml_argsort_top_k(&ctx, logits, 40);
    try std.testing.expectEqual(@as(i64, 40), via_sort.ne[0]);
    try std.testing.expect(mod.types.ggml_is_view(via_sort));
    // A view, so the row stride is still the full sorted row.
    try std.testing.expectEqual(sorted.nb[1], via_sort.nb[1]);
}

test "arange generates without a source" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // ceil((10 - 0) / 2.5) = 4
    const r = ggml_arange(&ctx, 0.0, 10.0, 2.5);
    try std.testing.expectEqual(@as(i64, 4), r.ne[0]);
    try std.testing.expect(r.src[0] == null); // the only op with no input
    try std.testing.expectEqual(@as(f32, 0.0), mod.impl.getOpParamsF32(r, 0));
    try std.testing.expectEqual(@as(f32, 10.0), mod.impl.getOpParamsF32(r, 1));
    try std.testing.expectEqual(@as(f32, 2.5), mod.impl.getOpParamsF32(r, 2));

    // A non-dividing step rounds up rather than truncating.
    try std.testing.expectEqual(@as(i64, 4), ggml_arange(&ctx, 0.0, 10.0, 3.0).ne[0]);
}

test "roll and tri keep their shape" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 8);
    const rolled = ggml_roll(&ctx, a, 3, -2, 0, 0);
    try std.testing.expect(mod.types.ggml_are_same_shape(rolled, a));
    try std.testing.expectEqual(@as(i32, 3), mod.impl.getOpParamsI32(rolled, 0));
    // Negative shifts are legal and stored as given.
    try std.testing.expectEqual(@as(i32, -2), mod.impl.getOpParamsI32(rolled, 1));

    // tri needs a square matrix.
    const sq = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 8);
    const t = ggml_tri(&ctx, sq, mod.impl.ggml_c.GGML_TRI_TYPE_LOWER);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_TRI), t.op);
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_TRI_TYPE_LOWER)), mod.impl.getOpParamsI32(t, 0));
}

test "fill and leaky_relu carry a float parameter" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16);

    const f = ggml_fill(&ctx, a, -1.5);
    try std.testing.expectEqual(@as(f32, -1.5), mod.impl.getOpParamsF32(f, 0));
    try std.testing.expect(mod.types.ggml_is_view(ggml_fill_inplace(&ctx, a, 0)));

    // leaky_relu has its own op code, unlike the parameterless activations.
    const lr = ggml_leaky_relu(&ctx, a, 0.01, false);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_op, mod.impl.ggml_c.GGML_OP_LEAKY_RELU), lr.op);
    try std.testing.expectEqual(@as(f32, 0.01), mod.impl.getOpParamsF32(lr, 0));
}

test "swiglu_oai adds its parameters above the glu slots" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);
    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 4);
    const b = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 16, 4);

    const r = ggml_swiglu_oai(&ctx, a, b, 1.702, 7.0);
    // Slots 0 and 1 belong to the GLU op and swap flag.
    try std.testing.expectEqual(@as(i32, @intCast(mod.impl.ggml_c.GGML_GLU_OP_SWIGLU_OAI)), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(i32, 0), mod.impl.getOpParamsI32(r, 1));
    try std.testing.expectEqual(@as(f32, 1.702), mod.impl.getOpParamsF32(r, 2));
    try std.testing.expectEqual(@as(f32, 7.0), mod.impl.getOpParamsF32(r, 3));
}

test "win_part pads up to whole windows" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // [C, H, W, 1] = [64, 14, 14, 1] split into 8x8 windows needs 2x2 of them.
    const a = mod.context.ggml_new_tensor_4d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 64, 14, 14, 1);
    const r = ggml_win_part(&ctx, a, 8);
    try std.testing.expectEqual(@as(i64, 64), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[1]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[2]);
    try std.testing.expectEqual(@as(i64, 4), r.ne[3]); // 2x2 windows
    try std.testing.expectEqual(@as(i32, 2), mod.impl.getOpParamsI32(r, 0));
    try std.testing.expectEqual(@as(i32, 8), mod.impl.getOpParamsI32(r, 2));

    // The original size cannot be derived from the windows, so it is passed in.
    const back = ggml_win_unpart(&ctx, r, 14, 14, 8);
    try std.testing.expectEqual(@as(i64, 14), back.ne[1]);
    try std.testing.expectEqual(@as(i64, 14), back.ne[2]);
}

test "relative position embeddings expand into a query-key matrix" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    // A table of 2*8-1 = 15 offsets, each 64 wide.
    const table = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F16, 64, 15);
    const r = ggml_get_rel_pos(&ctx, table, 8, 8);
    try std.testing.expectEqual(@as(i64, 64), r.ne[0]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[1]);
    try std.testing.expectEqual(@as(i64, 8), r.ne[2]);
    try std.testing.expectEqual(@as(mod.impl.ggml_c.enum_ggml_type, mod.impl.ggml_c.GGML_TYPE_F16), r.type);
}

test "flags mark a tensor's role, and output walks the view chain" {
    var buf: [1 << 16]u8 align(16) = undefined;
    var ctx = testContext(&buf);

    const a = mod.context.ggml_new_tensor_2d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 8, 4);
    ggml_set_input(a);
    try std.testing.expect((a.flags & mod.impl.ggml_c.GGML_TENSOR_FLAG_INPUT) != 0);

    // Marking a view as output must also protect what it views into,
    // or the allocator would reuse the underlying storage.
    const view = ggml_reshape_2d(&ctx, a, 4, 8);
    ggml_set_output(view);
    try std.testing.expect((view.flags & mod.impl.ggml_c.GGML_TENSOR_FLAG_OUTPUT) != 0);
    try std.testing.expect((a.flags & mod.impl.ggml_c.GGML_TENSOR_FLAG_OUTPUT) != 0);

    // Only a leaf can be a parameter.
    const leaf = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 4);
    ggml_set_param(leaf);
    try std.testing.expect((leaf.flags & mod.impl.ggml_c.GGML_TENSOR_FLAG_PARAM) != 0);

    // A loss must be a scalar f32.
    const loss = mod.context.ggml_new_tensor_1d(&ctx, mod.impl.ggml_c.GGML_TYPE_F32, 1);
    ggml_set_loss(loss);
    try std.testing.expect((loss.flags & mod.impl.ggml_c.GGML_TENSOR_FLAG_LOSS) != 0);
}
