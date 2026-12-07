//! `GGML_OP_PAD_REFLECT_1D`: reflection padding along dimension 0.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/pad_reflect_1d.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/pad_reflect_1d.cuh` at v1.1.0
//! (`171527522`). The kernel, `pad_reflect_1d_kernel_f32`, stays CUDA.
//!
//! The grid's x covers rows and column tiles together, `ne01 * tiles0`, in
//! chunks of at most `UINT32_MAX / block` blocks, one launch per chunk; the
//! kernel adds the chunk's offset and splits it back with `fast_div_modulo`
//! over `ne01`'s fastdiv values.

const std = @import("std");
const ggml = @import("../module.zig");
/// Ports `CUDA_PAD_REFLECT_1D_BLOCK_SIZE` (pad_reflect_1d.cuh:3 @171527522).
const block_size = 256;

fn uint(x: i64) u32 {
    return @truncate(@as(u64, @bitCast(x)));
}

/// Ports `ggml_cuda_op_pad_reflect_1d` (pad_reflect_1d.cu:59 @171527522),
/// which launches with `<<<>>>`.
pub fn opPadReflect1d(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const stream = ctx.stream();

    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "src0->type == GGML_TYPE_F32");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, "dst->type == GGML_TYPE_F32");

    const p0: c_int = dst.op_params[0];
    const p1: c_int = dst.op_params[1];

    const ne00: i64 = src0.ne[0];
    const ne01: i64 = src0.ne[1];
    const ne01_packed = ggml.cuda.common.initFastdivValues(@bitCast(ne01));
    const ne02: i64 = src0.ne[2];
    const ne03: i64 = src0.ne[3];

    const ne0: i64 = dst.ne[0];

    // sanity: padded length matches
    ggml.impl.assert(ne0 == ne00 + p0 + p1, "ne0 == ne00 + p0 + p1");

    const bx: i64 = block_size; // threads per block (x)
    const max_blocks: i64 = @divTrunc(@as(i64, std.math.maxInt(u32)), bx); // HIP refuses more than 2^32 threads per grid dimension
    const tiles0: i64 = @divTrunc(ne0 + bx - 1, bx); // number of tiles along i0
    const nblocks: i64 = ne01 * tiles0; // blocks covering i1 and all tiles of i0
    ggml.impl.assert(nblocks <= std.math.maxInt(u32), "nblocks <= UINT32_MAX");
    const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = uint(bx), .y = 1, .z = 1 };

    const nb = [8]i64{
        @bitCast(src0.nb[0]), @bitCast(src0.nb[1]), @bitCast(src0.nb[2]), @bitCast(src0.nb[3]),
        @bitCast(dst.nb[0]),  @bitCast(dst.nb[1]),  @bitCast(dst.nb[2]),  @bitCast(dst.nb[3]),
    };

    const src0_d: ?*const anyopaque = src0.data;
    const dst_d: ?*anyopaque = dst.data;
    // grid.x covers a chunk of at most max_blocks of the nblocks
    // grid.y covers i2: [ne02]
    // grid.z covers i3: [ne03]
    var offset: i64 = 0;
    while (offset < nblocks) : (offset += max_blocks) {
        const grid_dims: ggml.cuda.kernels.Dim3 = .{ .x = uint(@min(nblocks - offset, max_blocks)), .y = uint(ne02), .z = uint(ne03) };

        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("pad_reflect_1d", "pad_reflect_1d_kernel_f32"), .{ .grid = grid_dims, .block = block_dims, .stream = stream }, .{
            src0_d, dst_d, ne0,   ne00,         ne01_packed, ne02,  ne03,
            nb[0],  nb[1], nb[2], nb[3],        nb[4],       nb[5], nb[6],
            nb[7],  p0,    p1,    uint(offset),
        });
    }
}
