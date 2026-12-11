//! The convolution family: im2col (2D and 3D), col2im, the transposed 1D
//! convolution, pooling, the direct 2D/3D and depthwise convolutions, plus
//! the timestep embedding and leaky_relu. Each is one `ggml_vk_op_f32`
//! call; what differs is the push constants.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` at v1.1.1
//! (`1579b0254`).

const std = @import("std");
const ggml = @import("../module.zig");

/// Stores `v` into `pc.name` the way a C++ implicit conversion does: an
/// integer narrowed to the field's width, two's complement kept.
fn set(pc: anytype, comptime name: []const u8, v: i64) void {
    const F = @FieldType(@typeInfo(@TypeOf(pc)).pointer.child, name);
    const bits: u64 = @bitCast(v);
    @field(pc, name) = switch (F) {
        u32 => @truncate(bits),
        i32 => @bitCast(@as(u32, @truncate(bits))),
        u64 => bits,
        else => @compileError("unhandled push field type " ++ @typeName(F)),
    };
}

fn param(t: *const ggml.impl.ggml_c.ggml_tensor, i: usize) i64 {
    return t.op_params[i];
}

/// `dst`'s device address, as the im2col shaders write through it.
fn dstAddr(dst: *const ggml.impl.ggml_c.ggml_tensor) u64 {
    const buf = ggml.vulkan.buffer.tensorBuffer(dst);
    return buf.bda_addr + ggml.vulkan.buffer.tensorOffset(dst) + dst.view_offs;
}

/// Ports `ggml_vk_im2col` (ggml-vulkan.cpp:13777 @1579b0254).
pub fn im2col(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const is_2D = dst.op_params[6] == 1;
    const IC = src1.ne[if (is_2D) 2 else 1];
    const IH: i64 = if (is_2D) src1.ne[1] else 1;
    const IW = src1.ne[0];
    const KH: i64 = if (is_2D) src0.ne[1] else 1;
    const KW = src0.ne[0];
    const OH: i64 = if (is_2D) dst.ne[2] else 1;
    const OW = dst.ne[1];
    // nb is a byte offset; src is float32
    const offset_delta: i64 = @intCast(src1.nb[if (is_2D) 2 else 1] / 4);
    const batch_offset: i64 = @intCast(src1.nb[if (is_2D) 3 else 2] / 4);
    const batch = src1.ne[if (is_2D) 3 else 2];

    // The C++ multiplies these as uint32_t, so they wrap at 32 bits.
    const u = ggml.vulkan.ops.u32Of;
    var pc = std.mem.zeroes(ggml.vulkan.push.Im2col);
    pc.dst_addr = dstAddr(dst);
    set(&pc, "batch_offset", batch_offset);
    set(&pc, "offset_delta", offset_delta);
    set(&pc, "IC", IC);
    set(&pc, "IW", IW);
    set(&pc, "IH", IH);
    set(&pc, "OW", OW);
    set(&pc, "OH", OH);
    set(&pc, "KW", KW);
    set(&pc, "KH", KH);
    pc.OH_batch = u(OH) *% u(batch);
    pc.CHW = u(IC) *% u(KH) *% u(KW);
    set(&pc, "s0", param(dst, 0));
    set(&pc, "s1", param(dst, 1));
    set(&pc, "p0", param(dst, 2));
    set(&pc, "p1", param(dst, 3));
    set(&pc, "d0", param(dst, 4));
    set(&pc, "d1", param(dst, 5));
    pc.batch_IC = u(batch) *% u(IC);
    ggml.vulkan.ops.opF32(ctx, subctx, src0, src1, null, null, dst, ggml.impl.ggml_c.GGML_OP_IM2COL, pc);
}

/// Ports `ggml_vk_im2col_3d` (ggml-vulkan.cpp:13817 @1579b0254).
pub fn im2col3d(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const IC = param(dst, 9);
    const N = @divTrunc(src1.ne[3], IC);
    const ID = src1.ne[2];
    const IH = src1.ne[1];
    const IW = src1.ne[0];
    const KD = src0.ne[2];
    const KH = src0.ne[1];
    const KW = src0.ne[0];
    const OD = @divTrunc(dst.ne[3], N);
    const OH = dst.ne[2];
    const OW = dst.ne[1];
    const ts: u64 = ggml.types.ggml_type_size(src1.type);

    var pc: ggml.vulkan.push.Im2col3d = std.mem.zeroes(ggml.vulkan.push.Im2col3d);
    pc.dst_addr = dstAddr(dst);
    set(&pc, "nb10", @intCast(src1.nb[0] / ts));
    set(&pc, "nb11", @intCast(src1.nb[1] / ts));
    set(&pc, "nb12", @intCast(src1.nb[2] / ts));
    set(&pc, "nb13", @intCast(src1.nb[3] / ts));
    set(&pc, "s0", param(dst, 0));
    set(&pc, "s1", param(dst, 1));
    set(&pc, "s2", param(dst, 2));
    set(&pc, "p0", param(dst, 3));
    set(&pc, "p1", param(dst, 4));
    set(&pc, "p2", param(dst, 5));
    set(&pc, "d0", param(dst, 6));
    set(&pc, "d1", param(dst, 7));
    set(&pc, "d2", param(dst, 8));
    set(&pc, "IW", IW);
    set(&pc, "IH", IH);
    set(&pc, "ID", ID);
    set(&pc, "IC", IC);
    set(&pc, "KW", KW);
    set(&pc, "OH", OH);
    // int64 products in the C++, narrowed on store.
    set(&pc, "KD_KH_KW", KD *% KH *% KW);
    set(&pc, "KH_KW", KH *% KW);
    set(&pc, "IC_KD_KH_KW", IC *% KD *% KH *% KW);
    set(&pc, "N_OD_OH", N *% OD *% OH);
    set(&pc, "OD_OH", OD *% OH);
    set(&pc, "OD_OH_OW_IC_KD_KH_KW", OD *% OH *% OW *% IC *% KD *% KH *% KW);
    set(&pc, "OH_OW_IC_KD_KH_KW", OH *% OW *% IC *% KD *% KH *% KW);
    set(&pc, "OW_IC_KD_KH_KW", OW *% IC *% KD *% KH *% KW);
    ggml.vulkan.ops.opF32(ctx, subctx, src0, src1, null, null, dst, ggml.impl.ggml_c.GGML_OP_IM2COL_3D, pc);
}

/// Ports `ggml_vk_timestep_embedding` (ggml-vulkan.cpp:13883 @1579b0254).
pub fn timestepEmbedding(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    var pc = std.mem.zeroes(ggml.vulkan.push.TimestepEmbedding);
    set(&pc, "nb1", @intCast(dst.nb[1] / ggml.types.ggml_type_size(dst.type)));
    set(&pc, "dim", param(dst, 0));
    set(&pc, "max_period", param(dst, 1));
    ggml.vulkan.ops.opF32(ctx, subctx, src0, null, null, null, dst, ggml.impl.ggml_c.GGML_OP_TIMESTEP_EMBEDDING, pc);
}

/// Ports `ggml_vk_conv_transpose_1d` (ggml-vulkan.cpp:13893 @1579b0254).
/// src0 is the kernel (K, Cout, Cin), src1 the input (L, Cin).
pub fn convTranspose1d(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src0->type == GGML_TYPE_F32");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src1->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, "dst->type == GGML_TYPE_F32");
    ggml.impl.assert(src0.nb[0] == @sizeOf(f32), "nb00 == sizeof(float)");
    ggml.impl.assert(src1.nb[0] == @sizeOf(f32), "nb10 == sizeof(float)");

    var p = std.mem.zeroes(ggml.vulkan.push.ConvTranspose1d);
    set(&p, "Cout", src0.ne[1]);
    set(&p, "Cin", src0.ne[2]);
    set(&p, "K", src0.ne[0]);
    set(&p, "L", src1.ne[0]);
    set(&p, "KL", dst.ne[0]);
    set(&p, "nb01", @intCast(src0.nb[1] / src0.nb[0]));
    set(&p, "nb02", @intCast(src0.nb[2] / src0.nb[0]));
    set(&p, "nb11", @intCast(src1.nb[1] / src1.nb[0]));
    set(&p, "nb1", @intCast(dst.nb[1] / dst.nb[0]));
    set(&p, "s0", param(dst, 0));
    ggml.vulkan.ops.opF32(ctx, subctx, src0, src1, null, null, dst, ggml.impl.ggml_c.GGML_OP_CONV_TRANSPOSE_1D, p);
}

/// Ports `ggml_vk_col2im_1d` (ggml-vulkan.cpp:13924 @1579b0254): src0 is
/// [K_OC, T_in] columns from a matmul, dst [T_out, OC].
pub fn col2im1d(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const K_OC = ggml.vulkan.ops.u32Of(src0.ne[0]);
    const OC: u32 = @bitCast(dst.op_params[1]);
    var p = std.mem.zeroes(ggml.vulkan.push.Col2im1d);
    p.T_out = ggml.vulkan.ops.u32Of(dst.ne[0]);
    p.OC = OC;
    p.K_OC = K_OC;
    p.T_in = ggml.vulkan.ops.u32Of(src0.ne[1]);
    p.K = K_OC / OC;
    set(&p, "stride", param(dst, 0));
    set(&p, "p0", param(dst, 2));
    ggml.vulkan.ops.opF32(ctx, subctx, src0, null, null, null, dst, ggml.impl.ggml_c.GGML_OP_COL2IM_1D, p);
}

/// Ports `ggml_vk_pool_1d` (ggml-vulkan.cpp:13985 @1579b0254).
pub fn pool1d(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const u = ggml.vulkan.ops.u32Of;
    const N = u(dst.ne[3] *% dst.ne[2]);
    const OC = u(dst.ne[1]);
    const OL = u(dst.ne[0]);
    var p = std.mem.zeroes(ggml.vulkan.push.Pool1d);
    p.IL = u(src0.ne[0]);
    p.OL = OL;
    p.OC = OC;
    p.pelements = N *% OC *% OL;
    set(&p, "op", param(dst, 0));
    set(&p, "k0", param(dst, 1));
    set(&p, "s0", param(dst, 2));
    set(&p, "p0", param(dst, 3));
    ggml.vulkan.ops.opF32(ctx, subctx, src0, null, null, null, dst, ggml.impl.ggml_c.GGML_OP_POOL_1D, p);
}

/// Ports `ggml_vk_pool_2d` (ggml-vulkan.cpp:14008 @1579b0254).
pub fn pool2d(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const u = ggml.vulkan.ops.u32Of;
    const N = u(dst.ne[3]);
    const OC = u(dst.ne[2]);
    const OH = u(dst.ne[1]);
    const OW = u(dst.ne[0]);
    var p = std.mem.zeroes(ggml.vulkan.push.Pool2d);
    p.IW = u(src0.ne[0]);
    p.IH = u(src0.ne[1]);
    p.OW = OW;
    p.OH = OH;
    p.OC = OC;
    p.pelements = N *% OC *% OH *% OW;
    set(&p, "op", param(dst, 0));
    set(&p, "k0", param(dst, 2));
    set(&p, "k1", param(dst, 1));
    set(&p, "s0", param(dst, 4));
    set(&p, "s1", param(dst, 3));
    set(&p, "p0", param(dst, 6));
    set(&p, "p1", param(dst, 5));
    ggml.vulkan.ops.opF32(ctx, subctx, src0, null, null, null, dst, ggml.impl.ggml_c.GGML_OP_POOL_2D, p);
}

fn convAsserts(src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *const ggml.impl.ggml_c.ggml_tensor) void {
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F16, "src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src1->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, "dst->type == GGML_TYPE_F32");
    ggml.impl.assert(src0.nb[0] == @sizeOf(f32) or src0.nb[0] == @sizeOf(ggml.impl.ggml_c.ggml_fp16_t), "nb00 == sizeof(float) || nb00 == sizeof(ggml_fp16_t)");
    ggml.impl.assert(src1.nb[0] == @sizeOf(f32), "nb10 == sizeof(float)");
    ggml.impl.assert(dst.nb[0] == @sizeOf(f32), "nb0 == sizeof(float)");
}

/// The nine element strides both direct convolutions pass.
fn convStrides(p: anytype, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *const ggml.impl.ggml_c.ggml_tensor) void {
    set(p, "nb01", @intCast(src0.nb[1] / src0.nb[0]));
    set(p, "nb02", @intCast(src0.nb[2] / src0.nb[0]));
    set(p, "nb03", @intCast(src0.nb[3] / src0.nb[0]));
    set(p, "nb11", @intCast(src1.nb[1] / src1.nb[0]));
    set(p, "nb12", @intCast(src1.nb[2] / src1.nb[0]));
    set(p, "nb13", @intCast(src1.nb[3] / src1.nb[0]));
    set(p, "nb1", @intCast(dst.nb[1] / dst.nb[0]));
    set(p, "nb2", @intCast(dst.nb[2] / dst.nb[0]));
    set(p, "nb3", @intCast(dst.nb[3] / dst.nb[0]));
}

/// Ports `ggml_vk_conv_2d` (ggml-vulkan.cpp:14036 @1579b0254), forward and
/// transposed.
pub fn conv2d(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    convAsserts(src0, src1, dst);
    const transpose = dst.op == ggml.impl.ggml_c.GGML_OP_CONV_TRANSPOSE_2D;

    var p = std.mem.zeroes(ggml.vulkan.push.Conv2d);
    set(&p, "Cout", if (!transpose) src0.ne[3] else src0.ne[2]);
    set(&p, "Cin", if (!transpose) src0.ne[2] else src0.ne[3]);
    set(&p, "N", src1.ne[3]);
    ggml.impl.assert(p.Cout == dst.ne[2], "p.Cout == ne2");
    ggml.impl.assert(p.Cin == src1.ne[2], "p.Cin == ne12");

    set(&p, "W", src1.ne[0]);
    set(&p, "H", src1.ne[1]);
    set(&p, "OW", dst.ne[0]);
    set(&p, "OH", dst.ne[1]);
    convStrides(&p, src0, src1, dst);
    ggml.vulkan.ops.opF32(ctx, subctx, src0, src1, null, null, dst, dst.op, p);
}

/// Ports `ggml_vk_conv_3d` (ggml-vulkan.cpp:14076 @1579b0254). An empty
/// kernel zero-fills dst instead of dispatching.
pub fn conv3d(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F16, "src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src1->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, "dst->type == GGML_TYPE_F32");

    if (ggml.types.ggml_is_empty(src0)) {
        const dst_buf = ggml.vulkan.context.tensorSubbuffer(ctx, dst, true);
        const size = ggml.types.ggml_nbytes(dst);
        ggml.vulkan.common.dispatch.vkCmdFillBuffer.?(subctx.cmd(), dst_buf.buffer.?.buffer, dst_buf.offset + dst_buf.size - size, size, 0);
        return;
    }

    convAsserts(src0, src1, dst);

    var p = std.mem.zeroes(ggml.vulkan.push.Conv3d);
    set(&p, "IC", param(dst, 9));
    set(&p, "N", param(dst, 10));
    set(&p, "OC", param(dst, 11));
    ggml.impl.assert(src0.ne[3] == @as(i64, p.IC) * p.OC, "src0->ne[3] == (int64_t)p.IC * p.OC");
    ggml.impl.assert(src1.ne[3] == @as(i64, p.IC) * p.N, "src1->ne[3] == (int64_t)p.IC * p.N");
    ggml.impl.assert(dst.ne[3] == @as(i64, p.OC) * p.N, "dst->ne[3] == (int64_t)p.OC * p.N");

    set(&p, "IW", src1.ne[0]);
    set(&p, "IH", src1.ne[1]);
    set(&p, "ID", src1.ne[2]);
    set(&p, "OW", dst.ne[0]);
    set(&p, "OH", dst.ne[1]);
    set(&p, "OD", dst.ne[2]);

    // The shader clamps source addresses in uint32, so the input element
    // count must fit in one.
    ggml.impl.assert(@as(u64, p.IC) *% p.N *% p.IW *% p.IH *% p.ID <= 0xFFFFFFFF, "(uint64_t)p.IC * p.N * p.IW * p.IH * p.ID <= 0xFFFFFFFFull");

    convStrides(&p, src0, src1, dst);
    ggml.vulkan.ops.opF32(ctx, subctx, src0, src1, null, null, dst, ggml.impl.ggml_c.GGML_OP_CONV_3D, p);
}

/// Ports `ggml_vk_conv_2d_dw` (ggml-vulkan.cpp:14128 @1579b0254).
pub fn conv2dDw(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    var p = std.mem.zeroes(ggml.vulkan.push.Conv2dDw);
    set(&p, "ne", ggml.types.ggml_nelements(dst));
    set(&p, "channels", dst.ne[2]);
    set(&p, "batches", dst.ne[3]);
    set(&p, "dst_w", dst.ne[0]);
    set(&p, "dst_h", dst.ne[1]);
    set(&p, "src_w", src1.ne[0]);
    set(&p, "src_h", src1.ne[1]);
    set(&p, "knl_w", src0.ne[0]);
    set(&p, "knl_h", src0.ne[1]);
    set(&p, "stride_x", param(dst, 0));
    set(&p, "stride_y", param(dst, 1));
    set(&p, "pad_x", param(dst, 2));
    set(&p, "pad_y", param(dst, 3));
    set(&p, "dilation_x", param(dst, 4));
    set(&p, "dilation_y", param(dst, 5));
    ggml.impl.assert(src0.ne[3] == p.channels, "src0->ne[3] == p.channels");
    ggml.impl.assert(src1.ne[3] == p.batches, "src1->ne[3] == p.batches");
    ggml.vulkan.ops.opF32(ctx, subctx, src0, src1, null, null, dst, ggml.impl.ggml_c.GGML_OP_CONV_2D_DW, p);
}

/// Ports `ggml_vk_leaky_relu` (ggml-vulkan.cpp:14152 @1579b0254).
pub fn leakyRelu(ctx: *ggml.vulkan.context.BackendCtx, subctx: *ggml.vulkan.submit.Context, src0: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    var p = ggml.vulkan.ops.unaryPushConstantsInit(src0, dst, 0);
    p.param1 = @bitCast(dst.op_params[0]);
    ggml.vulkan.ops.opF32(ctx, subctx, src0, null, null, null, dst, ggml.impl.ggml_c.GGML_OP_LEAKY_RELU, p);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
