//! `GGML_OP_CONCAT`: join two tensors along one dimension.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/concat.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/concat.cuh` at v1.1.1 (`1579b0254`). The
//! kernels, `concat_cont`, `concat_non_cont` and `concat_non_cont_flat`,
//! stay CUDA.
//!
//! # Launches
//!
//! Only `concat_cont<T, 0>` goes through `ggml_cuda_kernel_launch` (PDL);
//! the `dim == 1` and `dim == 2` contiguous kernels and the non-contiguous
//! ones use `<<<>>>`. That asymmetry is upstream's and is kept.

const std = @import("std");
const ggml = @import("../module.zig");
/// Ports `CUDA_CONCAT_BLOCK_SIZE` (concat.cuh:3 @1579b0254).
const block_size = 256;

/// A `dim3` member from an `int64_t`: C++ converts modulo 2^32.
fn dimOf(v: i64) u32 {
    return @truncate(@as(u64, @bitCast(v)));
}

/// Ports `concat_cont_cuda` (concat.cu:56 @1579b0254).
fn concatContCuda(comptime T: type, x: ?*const anyopaque, y: ?*const anyopaque, dst: ?*anyopaque, ne00: i64, ne01: i64, ne02: i64, ne0: i64, ne1: i64, ne2: i64, dim: c_int, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const n: i64 = ne0 * ne1 * ne2;
    const num_blocks: c_int = @truncate(@divTrunc(n + block_size - 1, block_size));
    const p: ggml.cuda.kernels.LaunchParams = .{
        .grid = .{ .x = @bitCast(num_blocks) },
        .block = .{ .x = block_size },
        .stream = stream,
    };
    const args = .{ x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2 };

    const t = comptime ggml.cuda.kernels.typeName(T);
    if (dim == 0) {
        ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("concat", comptime ggml.cuda.kernels.tmpl("concat_cont", &.{ t, ggml.cuda.kernels.int(0) })), p, args);
        return;
    }
    if (dim == 1) {
        ggml.cuda.kernels.launch(ggml.cuda.kernels.get("concat", comptime ggml.cuda.kernels.tmpl("concat_cont", &.{ t, ggml.cuda.kernels.int(1) })), p, args);
        return;
    }
    ggml.cuda.kernels.launch(ggml.cuda.kernels.get("concat", comptime ggml.cuda.kernels.tmpl("concat_cont", &.{ t, ggml.cuda.kernels.int(2) })), p, args);
}

/// `ptr + i3 * (nb3 / sizeof(T))`, as `const T *` arithmetic. `i3` is a
/// Zig type name, so the index is `j3`.
fn plane(comptime T: type, p: ?*const anyopaque, j3: i64, nb3: usize) usize {
    const elems: usize = @as(u64, @bitCast(j3)) *% (nb3 / @sizeOf(T));
    return @intFromPtr(p) +% elems *% @sizeOf(T);
}

/// Ports `concat_cuda` (concat.cu:233 @1579b0254) with its
/// `launch_kernel` lambda, whose flat arm (`concat_non_cont_flat`, new at
/// v1.1.1) takes rows of at most half a block.
fn concatCuda(comptime T: type, src0: *const ggml.impl.ggml_c.ggml_tensor, src1: *const ggml.impl.ggml_c.ggml_tensor, dst: *ggml.impl.ggml_c.ggml_tensor, dim: c_int, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    if (dim != 3 and ggml.types.ggml_is_contiguous_to_3(src0) and ggml.types.ggml_is_contiguous_to_3(src1)) {
        var j3: i64 = 0;
        while (j3 < dst.ne[3]) : (j3 += 1) {
            concatContCuda(
                T,
                @ptrFromInt(plane(T, src0.data, j3, src0.nb[3])),
                @ptrFromInt(plane(T, src1.data, j3, src1.nb[3])),
                @ptrFromInt(plane(T, dst.data, j3, dst.nb[3])),
                @bitCast(@as(u64, ggml.types.ggml_row_size(src0.type, src0.ne[0]) / @sizeOf(T))),
                src0.ne[1],
                src0.ne[2],
                @bitCast(@as(u64, ggml.types.ggml_row_size(dst.type, dst.ne[0]) / @sizeOf(T))),
                dst.ne[1],
                dst.ne[2],
                dim,
                stream,
            );
        }
    } else if (dim == 3 and ggml.types.ggml_is_contiguous(src0) and ggml.types.ggml_is_contiguous(src1)) {
        const size0 = ggml.types.ggml_nbytes(src0);
        const size1 = ggml.types.ggml_nbytes(src1);

        ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaMemcpyAsync(dst.data, src0.data, size0, ggml.cuda.common.cuda_c.cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync((char *) dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream)", @src());
        ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaMemcpyAsync(@ptrFromInt(@intFromPtr(dst.data) + size0), src1.data, size1, ggml.cuda.common.cuda_c.cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync((char *) dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream)", @src());
    } else {
        ggml.impl.assert(!ggml.types.ggml_is_quantized(src0.type), "!ggml_is_quantized(src0->type)");

        const total_elems: i64 = ggml.types.ggml_nelements(dst);
        const use_flat = dst.ne[0] <= block_size / 2 and total_elems > 0 and total_elems <= std.math.maxInt(i32);

        const t = comptime ggml.cuda.kernels.typeName(T);
        if (use_flat) {
            const ne0_fd = ggml.cuda.common.initFastdivValues(@bitCast(dst.ne[0]));
            const ne1_fd = ggml.cuda.common.initFastdivValues(@bitCast(dst.ne[1]));
            const ne2_fd = ggml.cuda.common.initFastdivValues(@bitCast(dst.ne[2]));
            const flat_blocks: c_int = @intCast(@min(@divTrunc(total_elems + block_size - 1, block_size), 65535));
            const p: ggml.cuda.kernels.LaunchParams = .{
                .grid = .{ .x = @bitCast(flat_blocks) },
                .block = .{ .x = block_size },
                .stream = stream,
            };
            const args = .{
                @as(?*const anyopaque, src0.data), @as(?*const anyopaque, src1.data), @as(?*anyopaque, dst.data),
                src0.ne[0],                        src0.ne[1],                        src0.ne[2],
                src0.ne[3],                        @as(u64, src0.nb[0]),              @as(u64, src0.nb[1]),
                @as(u64, src0.nb[2]),              @as(u64, src0.nb[3]),              @as(u64, src1.nb[0]),
                @as(u64, src1.nb[1]),              @as(u64, src1.nb[2]),              @as(u64, src1.nb[3]),
                @as(u32, @intCast(total_elems)),   ne0_fd,                            ne1_fd,
                ne2_fd,                            @as(u64, dst.nb[0]),               @as(u64, dst.nb[1]),
                @as(u64, dst.nb[2]),               @as(u64, dst.nb[3]),
            };
            switch (dim) {
                inline 0...3 => |d| ggml.cuda.kernels.launch(ggml.cuda.kernels.get("concat", comptime ggml.cuda.kernels.tmpl("concat_non_cont_flat", &.{ t, ggml.cuda.kernels.int(d) })), p, args),
                else => ggml.impl.ggml_c.ggml_abort(@src().file.ptr, @intCast(@src().line), "Invalid dim: %d", dim),
            }
            return;
        }

        const p: ggml.cuda.kernels.LaunchParams = .{
            .grid = .{ .x = dimOf(dst.ne[1]), .y = dimOf(@min(dst.ne[2], 65535)), .z = dimOf(@min(dst.ne[3], 65535)) },
            .block = .{ .x = block_size },
            .stream = stream,
        };
        const args = .{
            @as(?*const anyopaque, src0.data), @as(?*const anyopaque, src1.data), @as(?*anyopaque, dst.data),
            src0.ne[0],                        src0.ne[1],                        src0.ne[2],
            src0.ne[3],                        @as(u64, src0.nb[0]),              @as(u64, src0.nb[1]),
            @as(u64, src0.nb[2]),              @as(u64, src0.nb[3]),              src1.ne[0],
            src1.ne[1],                        src1.ne[2],                        src1.ne[3],
            @as(u64, src1.nb[0]),              @as(u64, src1.nb[1]),              @as(u64, src1.nb[2]),
            @as(u64, src1.nb[3]),              dst.ne[0],                         dst.ne[1],
            dst.ne[2],                         dst.ne[3],                         @as(u64, dst.nb[0]),
            @as(u64, dst.nb[1]),               @as(u64, dst.nb[2]),               @as(u64, dst.nb[3]),
        };
        switch (dim) {
            inline 0...3 => |d| ggml.cuda.kernels.launch(ggml.cuda.kernels.get("concat", comptime ggml.cuda.kernels.tmpl("concat_non_cont", &.{ t, ggml.cuda.kernels.int(d) })), p, args),
            else => ggml.impl.ggml_c.ggml_abort(@src().file.ptr, @intCast(@src().line), "Invalid dim: %d", dim),
        }
    }
}

/// Ports `ggml_cuda_op_concat` (concat.cu:306 @1579b0254).
pub fn opConcat(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const src1 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);

    const stream = ctx.stream();

    const dim: i32 = ggml.impl.getOpParamsI32(dst, 0);

    ggml.impl.assert(src0.type == src1.type, "src0->type == src1->type");
    ggml.impl.assert(dst.type == src0.type, "dst->type  == src0->type");

    if (ggml.types.ggml_is_quantized(src0.type)) {
        if (dim == 3) {
            ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(src0)");
            ggml.impl.assert(ggml.types.ggml_is_contiguous(src1), "ggml_is_contiguous(src1)");
        } else {
            ggml.impl.assert(ggml.types.ggml_is_contiguous_to_3(src0), "ggml_is_contiguous_to_3(src0)");
            ggml.impl.assert(ggml.types.ggml_is_contiguous_to_3(src1), "ggml_is_contiguous_to_3(src1)");
        }
        ggml.impl.assert(@rem(src0.ne[0], ggml.types.ggml_blck_size(src0.type)) == 0, "src0->ne[0] % ggml_blck_size(src0->type) == 0");
        ggml.impl.assert(@rem(src1.ne[0], ggml.types.ggml_blck_size(src1.type)) == 0, "src1->ne[0] % ggml_blck_size(src1->type) == 0");

        // if first 3 dimensions are contiguous and ne[0] is multiple of the
        // block size we can concat both tensors as byte tensors
        concatCuda(u8, src0, src1, dst, dim, stream);
    } else {
        ggml.impl.assert(ggml.types.ggml_blck_size(src0.type) == 1, "ggml_blck_size(src0->type) == 1");

        switch (ggml.types.ggml_type_size(src0.type)) {
            1 => concatCuda(u8, src0, src1, dst, dim, stream),
            2 => concatCuda(u16, src0, src1, dst, dim, stream),
            4 => concatCuda(u32, src0, src1, dst, dim, stream),
            8 => concatCuda(u64, src0, src1, dst, dim, stream),
            else => ggml.impl.ggml_c.ggml_abort(@src().file.ptr, @intCast(@src().line), "Unsupported type size: %zu", ggml.types.ggml_type_size(src0.type)),
        }
    }
}
