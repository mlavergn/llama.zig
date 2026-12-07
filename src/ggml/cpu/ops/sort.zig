//! `argsort`, `top_k`, `top_k_mask`, `tri`, `fill`, `sleep` and `fwht`.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cpu/ops.cpp` at v1.1.0 (`171527522`).
//! Each declaration below names the C++ it replaces and the line it began at.
//!
//! The grouping is ours. `argsort` and `top_k` sit together in the C; `fill`
//! and `tri` sit among the activations, and `fwht` near the end of the file.
//! `top_k_mask` sits among the `dsv4_hc` ops. They are gathered here because
//! none of them computes anything but an ordering, a mask, a constant or a
//! butterfly (`sleep`, which sits between `fill` and `tri`, computes nothing).
//!
//! # Where the C's own answer is unspecified
//!
//! `argsort` calls `std::sort` and `top_k` calls `std::partial_sort`. Neither
//! is stable, so **the order the C produces among equal keys is whatever
//! libc++'s introsort happens to do**, and libstdc++ would do something else.
//! That is an answer the C leaves unspecified, and it gets the usual
//! treatment: the comparator is reproduced
//! exactly, the algorithm is a stable sort, and ties therefore resolve by
//! index. Output depends only on input. On keys without ties — which is what
//! `testing/harness/ops_dump.c` feeds it — the two agree exactly.
//!
//! # Loop index names
//!
//! `i01`, `i02`, `i03`, `i11`, `i12`, `i13` are Zig integer type names. Renamed
//! `j01`, `j02`, `j03`, `j11`, `j12`, `j13`, digit for digit.

const std = @import("std");
const ggml = @import("../../module.zig");
const stdlib = @import("stdlib");

/// Byte offset `i*nb`; see `common.byteOff`.

// -----------------------------------------------------------------------------
// fill

/// Ports `ggml_compute_forward_fill_f32` and `ggml_compute_forward_fill_f16`
/// (ops.cpp:2184, 2203 @171527522).
///
/// The two differ only in the element type and which `ggml_vec_set_*` they
/// call. The `f16` constant is narrowed once, before the loop, as the C does.
fn fillTyped(comptime T: type, params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const value = ggml.impl.getOpParamsF32(dst, 0);
    const cval: T = if (T == f32) value else ggml.cpu.convert.cpuFp32ToFp16(value);

    const ne0 = dst.ne[0];
    const ne1 = dst.ne[1];
    const ne2 = dst.ne[2];
    const nb1 = dst.nb[1];
    const nb2 = dst.nb[2];
    const nb3 = dst.nb[3];

    const ir0, const ir1 = ggml.cpu.ops.common.getThreadRange(params, dst);

    const dd: [*]u8 = @ptrCast(dst.data.?);

    var ir: i64 = ir0;
    while (ir < ir1) : (ir += 1) {
        const j03 = @divTrunc(ir, ne2 * ne1);
        const j02 = @divTrunc(ir - j03 * ne2 * ne1, ne1);
        const j01 = ir - j03 * ne2 * ne1 - j02 * ne1;

        const dst_ptr: [*]T = @ptrCast(@alignCast(dd + ggml.cpu.ops.common.byteOff(j03, nb3) + ggml.cpu.ops.common.byteOff(j02, nb2) + ggml.cpu.ops.common.byteOff(j01, nb1)));

        if (T == f32) ggml.cpu.ops.vecinline.set_f32(ne0, dst_ptr, cval) else ggml.cpu.ops.vecinline.set_f16(ne0, dst_ptr, cval);
    }
}

/// Ports `ggml_compute_forward_fill` (ops.cpp:2222 @171527522).
pub fn ggml_compute_forward_fill(params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) callconv(.c) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    switch (src0.type) {
        ggml.impl.ggml_c.GGML_TYPE_F32 => fillTyped(f32, params, dst),
        ggml.impl.ggml_c.GGML_TYPE_F16 => fillTyped(ggml.impl.ggml_c.ggml_fp16_t, params, dst),
        else => ggml.impl.abort("unsupported type for ggml_compute_forward_fill"),
    }
}

// -----------------------------------------------------------------------------
// sleep

/// Ports `ggml_compute_forward_sleep` (ops.cpp:2243 @171527522).
///
/// A busy-wait on `ggml_time_us`, the clock its callers use, by the first
/// thread only. The data is never touched: the result aliases `src[0]`.
///
/// Parameters:
/// - `params`: this thread's index.
/// - `dst`: the `GGML_OP_SLEEP` node; op param 0 is the wait in microseconds.
///
/// Return: nothing, once the wait has elapsed.
pub fn ggml_compute_forward_sleep(params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) callconv(.c) void {
    if (params.ith != 0) {
        return;
    }

    const t_end = ggml.runtime.ggml_time_us() + ggml.impl.getOpParamsI32(dst, 0);

    while (ggml.runtime.ggml_time_us() < t_end) {}
}

// -----------------------------------------------------------------------------
// tri

/// Ports `ggml_compute_forward_tri_t` (ops.cpp:2257 @171527522).
///
/// The C picks one of four lambdas into a function pointer before the loop;
/// here the switch is on the row/column comparison itself, which is the same
/// predicate per element. `T` is an unsigned integer of the element's width:
/// the C copies bits, so a kept `-0.0` or NaN payload survives.
fn triT(comptime T: type, params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    const ttype = ggml.impl.getOpParamsI32(dst, 0);

    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(src0)");

    const l = ggml.cpu.defs.UnaryLocals.of(src0, dst);

    const ir0, const ir1 = ggml.cpu.ops.common.getThreadRange(params, src0);

    switch (ttype) {
        ggml.impl.ggml_c.GGML_TRI_TYPE_LOWER, ggml.impl.ggml_c.GGML_TRI_TYPE_LOWER_DIAG, ggml.impl.ggml_c.GGML_TRI_TYPE_UPPER, ggml.impl.ggml_c.GGML_TRI_TYPE_UPPER_DIAG => {},
        else => ggml.impl.abort("invalid tri type"),
    }

    const s0: [*]const u8 = @ptrCast(src0.data.?);
    const dd: [*]u8 = @ptrCast(dst.data.?);

    var ir: i64 = ir0;
    while (ir < ir1) : (ir += 1) {
        const j03 = @divTrunc(ir, l.ne02 * l.ne01);
        const j02 = @divTrunc(ir - j03 * l.ne02 * l.ne01, l.ne01);
        const j01 = ir - j03 * l.ne02 * l.ne01 - j02 * l.ne01;

        const src_ptr: [*]const T = @ptrCast(@alignCast(s0 + ggml.cpu.ops.common.byteOff(j03, l.nb03) + ggml.cpu.ops.common.byteOff(j02, l.nb02) + ggml.cpu.ops.common.byteOff(j01, l.nb01)));
        const dst_ptr: [*]T = @ptrCast(@alignCast(dd + ggml.cpu.ops.common.byteOff(j03, l.nb3) + ggml.cpu.ops.common.byteOff(j02, l.nb2) + ggml.cpu.ops.common.byteOff(j01, l.nb1)));

        // The C's lambdas take `int`; the comparison is the same in `i64`.
        var j0: i64 = 0;
        while (j0 < l.ne0) : (j0 += 1) {
            const keep = switch (ttype) {
                ggml.impl.ggml_c.GGML_TRI_TYPE_LOWER => j0 < j01,
                ggml.impl.ggml_c.GGML_TRI_TYPE_LOWER_DIAG => j0 <= j01,
                ggml.impl.ggml_c.GGML_TRI_TYPE_UPPER => j0 > j01,
                else => j0 >= j01,
            };
            const k: usize = @intCast(j0);
            dst_ptr[k] = if (keep) src_ptr[k] else 0;
        }
    }
}

/// Ports `ggml_compute_forward_tri` (ops.cpp:2292 @171527522).
pub fn ggml_compute_forward_tri(params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) callconv(.c) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    switch (src0.type) {
        ggml.impl.ggml_c.GGML_TYPE_F32 => triT(u32, params, dst),
        ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_BF16 => triT(u16, params, dst),
        else => ggml.impl.abort("fatal error"),
    }
}

// -----------------------------------------------------------------------------
// argsort

/// Ports `cmp_argsort` (ops.cpp:8834 @171527522), the comparator.
///
/// `template<enum ggml_sort_order order>` becomes a comptime `bool`. A strict
/// `<` or `>` on the referenced floats, exactly as the C compares.
fn CmpArgsort(comptime ascending: bool) type {
    return struct {
        data: [*]const f32,

        fn lessThan(self: @This(), a: i32, b: i32) bool {
            const va = self.data[@intCast(a)];
            const vb = self.data[@intCast(b)];
            return if (ascending) va < vb else va > vb;
        }
    };
}

/// Ports `ggml_compute_forward_argsort_f32` (ops.cpp:8845 @171527522).
///
/// `std::sort` becomes a stable sort; see the file header for why that is the
/// right answer to an unstable sort's ties.
fn argsortF32(params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    const l = ggml.cpu.defs.UnaryLocals.of(src0, dst);

    ggml.impl.assert(l.nb0 == @sizeOf(f32), "nb0 == sizeof(float)");

    const ith: i64 = params.ith;
    const nth: i64 = params.nth;

    const nr: i64 = @intCast(ggml.types.ggml_nrows(src0));

    const order = ggml.impl.getOpParamsI32(dst, 0);

    const s0: [*]const u8 = @ptrCast(src0.data.?);
    const dd: [*]u8 = @ptrCast(dst.data.?);
    const n: usize = @intCast(l.ne0);

    var i: i64 = ith;
    while (i < nr) : (i += nth) {
        const src_data: [*]const f32 = @ptrCast(@alignCast(s0 + ggml.cpu.ops.common.byteOff(i, l.nb01)));
        const dst_data: [*]i32 = @ptrCast(@alignCast(dd + ggml.cpu.ops.common.byteOff(i, l.nb1)));

        for (0..n) |j| dst_data[j] = @intCast(j);

        switch (order) {
            ggml.impl.ggml_c.GGML_SORT_ORDER_ASC => {
                const Cmp = CmpArgsort(true);
                std.mem.sort(i32, dst_data[0..n], Cmp{ .data = src_data }, Cmp.lessThan);
            },
            ggml.impl.ggml_c.GGML_SORT_ORDER_DESC => {
                const Cmp = CmpArgsort(false);
                std.mem.sort(i32, dst_data[0..n], Cmp{ .data = src_data }, Cmp.lessThan);
            },
            else => ggml.impl.abort("invalid sort order"),
        }
    }
}

/// Ports `ggml_compute_forward_argsort` (ops.cpp:8886 @171527522).
pub fn ggml_compute_forward_argsort(params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) callconv(.c) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    switch (src0.type) {
        ggml.impl.ggml_c.GGML_TYPE_F32 => argsortF32(params, dst),
        else => ggml.impl.abort("fatal error"),
    }
}

// -----------------------------------------------------------------------------
// top_k

/// Ports `ggml_compute_forward_top_k_f32` (ops.cpp:8913 @171527522).
///
/// `std::partial_sort` with `cmp_top_k` (ops.cpp:8906 @171527522), a strict `>`, leaves
/// the `top_k` largest keys at the front in descending order. A stable sort of
/// the whole row leaves exactly the same prefix whenever the keys are
/// distinct; among equal keys it keeps index order, where libc++'s heap-based
/// `partial_sort` keeps something unspecified.
///
/// The final swap of the first two is the C's, there to make a caller that
/// relies on the order fail loudly.
fn topKF32(params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    const l = ggml.cpu.defs.UnaryLocals.of(src0, dst);

    ggml.impl.assert(l.nb0 == @sizeOf(f32), "nb0 == sizeof(float)");

    const ith: i64 = params.ith;
    const nth: i64 = params.nth;

    const nr: i64 = @intCast(ggml.types.ggml_nrows(src0));

    const top_k: usize = @intCast(l.ne0);
    const n: usize = @intCast(l.ne00);

    const wbase: [*]i32 = @ptrCast(@alignCast(params.wdata.?));
    const tmp = wbase + (n + ggml.cpu.ops.common.cache_line_size_f32) * @as(usize, @intCast(ith));

    const s0: [*]const u8 = @ptrCast(src0.data.?);
    const dd: [*]u8 = @ptrCast(dst.data.?);

    const Cmp = CmpArgsort(false);

    var i: i64 = ith;
    while (i < nr) : (i += nth) {
        const src_data: [*]const f32 = @ptrCast(@alignCast(s0 + ggml.cpu.ops.common.byteOff(i, l.nb01)));

        for (0..n) |j| tmp[j] = @intCast(j);

        std.mem.sort(i32, tmp[0..n], Cmp{ .data = src_data }, Cmp.lessThan);

        const dst_data: [*]i32 = @ptrCast(@alignCast(dd + ggml.cpu.ops.common.byteOff(i, l.nb1)));

        @memcpy(dst_data[0..top_k], tmp[0..top_k]);

        // emphasize that the order is not important
        if (top_k > 1) {
            std.mem.swap(i32, &dst_data[0], &dst_data[1]);
        }
    }
}

/// Ports `ggml_compute_forward_top_k` (ops.cpp:8952 @171527522).
pub fn ggml_compute_forward_top_k(params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) callconv(.c) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    switch (src0.type) {
        ggml.impl.ggml_c.GGML_TYPE_F32 => topKF32(params, dst),
        else => ggml.impl.abort("fatal error"),
    }
}

// -----------------------------------------------------------------------------
// fwht

/// `GGML_F32_EPR`; see `simd.F32`.
/// Ports `ggml_compute_forward_fwht_impl` (ops.cpp:12538 @171527522), the
/// `GGML_SIMD` arm without SVE. `S` is the template's `src_t`, `f32` or
/// `ggml_fp16_t`; an `f16` element widens exactly, before the scale.
///
/// The C runs the butterflies narrower than `GGML_F32_EPR` as scalars and the
/// rest a vector at a time. The vector `u - v` is
/// `GGML_F32_VEC_FMA(u, v, -1)`, a fused `u + v * -1` — and `v * -1` is exact,
/// so it is bit-for-bit `u - v`. Both phases are therefore the same
/// arithmetic, and the split is kept only so the loop reads like the C.
fn fwhtImpl(comptime S: type, params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const src1 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);

    ggml.impl.assert(src1.type == (if (S == f32) ggml.impl.ggml_c.GGML_TYPE_F32 else ggml.impl.ggml_c.GGML_TYPE_F16), "src1->type == (std::is_same_v<src_t, float> ? GGML_TYPE_F32 : GGML_TYPE_F16)");
    ggml.impl.assert(dst.type == ggml.impl.ggml_c.GGML_TYPE_F32, "dst->type == GGML_TYPE_F32");

    const l = ggml.cpu.defs.BinaryLocals.of(src0, src1, dst);

    const ith: i64 = params.ith;
    const nth: i64 = params.nth;

    const n = l.ne10;
    ggml.impl.assert((n & (n - 1)) == 0, "(n & (n - 1)) == 0");

    const nr = l.ne11 * l.ne12 * l.ne13;
    const rows_per_thread = @divTrunc(nr + nth - 1, nth);
    const start_row = ith * rows_per_thread;
    const end_row = @min(start_row + rows_per_thread, nr);

    const scale: f32 = 1.0 / stdlib.libm.sqrtfInt(n);

    const s1: [*]const u8 = @ptrCast(src1.data.?);
    const dd: [*]u8 = @ptrCast(dst.data.?);
    const nn: usize = @intCast(n);

    var r: i64 = start_row;
    while (r < end_row) : (r += 1) {
        const j13 = @divTrunc(r, l.ne11 * l.ne12);
        const j12 = @divTrunc(r - j13 * l.ne11 * l.ne12, l.ne11);
        const j11 = r - j13 * l.ne11 * l.ne12 - j12 * l.ne11;

        const src_row: [*]const S = @ptrCast(@alignCast(s1 + ggml.cpu.ops.common.byteOff(j11, l.nb11) + ggml.cpu.ops.common.byteOff(j12, l.nb12) + ggml.cpu.ops.common.byteOff(j13, l.nb13)));
        const dst_row: [*]f32 = @ptrCast(@alignCast(dd + ggml.cpu.ops.common.byteOff(j11, l.nb1) + ggml.cpu.ops.common.byteOff(j12, l.nb2) + ggml.cpu.ops.common.byteOff(j13, l.nb3)));

        for (0..nn) |j| dst_row[j] = fwhtLoad(S, src_row[j]) * scale;

        // Scalar passes
        var len: usize = 1;
        while (len < ggml.cpu.simd.F32.epr and len < nn) : (len <<= 1) butterfly(dst_row, nn, len);

        // SIMD passes
        while (len < nn) : (len <<= 1) butterfly(dst_row, nn, len);
    }
}

/// Ports `ggml_fwht_load` (ops.cpp:12529 @171527522) and its `ggml_fp16_t`
/// overload, `ggml_fwht_load` (ops.cpp:12533 @171527522).
inline fn fwhtLoad(comptime S: type, value: S) f32 {
    return if (S == f32) value else ggml.impl.fp16ToFp32(value);
}

/// One radix-2 pass of `fwhtImpl` at span `len`.
inline fn butterfly(row: [*]f32, n: usize, len: usize) void {
    var i: usize = 0;
    while (i < n) : (i += 2 * len) {
        for (0..len) |j| {
            const u = row[i + j];
            const v = row[i + len + j];
            row[i + j] = u + v;
            row[i + len + j] = u - v;
        }
    }
}

/// Ports `ggml_compute_forward_fwht` (ops.cpp:12614 @171527522).
pub fn ggml_compute_forward_fwht(params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) callconv(.c) void {
    const src1 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);

    switch (src1.type) {
        ggml.impl.ggml_c.GGML_TYPE_F32 => fwhtImpl(f32, params, dst),
        ggml.impl.ggml_c.GGML_TYPE_F16 => fwhtImpl(ggml.impl.ggml_c.ggml_fp16_t, params, dst),
        else => ggml.impl.abort("fatal error - fwht supports F32 and F16 input"),
    }
}

/// Ports `ggml_compute_forward_top_k_mask` (ops.cpp:11847 @171527522): top-k sparse
/// attention's mask.
///
/// Each row of `dst` starts at -inf and takes `mask`'s cell back for every
/// cell of a live pick and every extra cell. `score`, `blocks` and `extra` are
/// each optional: without `score` every pick is live, without `blocks` a pick
/// is a cell, and `mask` broadcasts over the rows of `top_k`. A pick or cell
/// out of range is skipped, not an error.
pub fn ggml_compute_forward_top_k_mask(params: *const ggml.cpu.defs.ComputeParams, dst: *ggml.impl.ggml_c.ggml_tensor) callconv(.c) void {
    const mask = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const top_k = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const score: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[2];
    const blocks: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[3];
    const extra: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[4];

    ggml.impl.assert(dst.type == mask.type, "dst->type == mask->type");
    ggml.impl.assert(dst.nb[0] == ggml.types.ggml_type_size(dst.type), "dst->nb[0] == ggml_type_size(dst->type)");

    const n_kv = mask.ne[0];
    const ne1 = dst.ne[1];
    const ne2 = dst.ne[2];
    const n_rows: i64 = @intCast(ggml.types.ggml_nrows(dst));
    const n_top = top_k.ne[0];
    const n_blk: i64 = if (blocks) |bl| bl.ne[0] else 1;
    const n_pick: i64 = if (blocks) |bl| bl.ne[1] else if (score) |sc| sc.ne[0] else n_kv;
    const n_extra: i64 = if (extra) |ex| ex.ne[0] else 0;

    const ts = ggml.types.ggml_type_size(dst.type);

    const ith: i64 = params.ith;
    const nth: i64 = params.nth;

    const mask_data: [*]const u8 = @ptrCast(mask.data.?);
    const top_k_data: [*]const u8 = @ptrCast(top_k.data.?);
    const dst_data: [*]u8 = @ptrCast(dst.data.?);

    const Row = struct {
        dst_row: [*]u8,
        mask_row: [*]const u8,
        n_kv: i64,
        ts: usize,

        /// The C's `keep` lambda.
        inline fn keep(r: @This(), cell: i32) void {
            if (cell >= 0 and cell < r.n_kv) {
                const at = ggml.cpu.ops.common.byteOff(cell, r.ts);
                @memcpy((r.dst_row + at)[0..r.ts], (r.mask_row + at)[0..r.ts]);
            }
        }
    };

    var ir = ith;
    while (ir < n_rows) : (ir += nth) {
        const j1 = @rem(ir, ne1);
        const j2 = @rem(@divTrunc(ir, ne1), ne2);
        const j3 = @divTrunc(ir, ne1 * ne2);

        const mask_row = mask_data + ggml.cpu.ops.common.byteOff(@rem(j1, mask.ne[1]), mask.nb[1]) +
            ggml.cpu.ops.common.byteOff(@rem(j2, mask.ne[2]), mask.nb[2]) + ggml.cpu.ops.common.byteOff(@rem(j3, mask.ne[3]), mask.nb[3]);
        const dst_row = dst_data + ggml.cpu.ops.common.byteOff(j1, dst.nb[1]) + ggml.cpu.ops.common.byteOff(j2, dst.nb[2]) + ggml.cpu.ops.common.byteOff(j3, dst.nb[3]);

        if (dst.type == ggml.impl.ggml_c.GGML_TYPE_F16) {
            const ninf = ggml.cpu.convert.cpuFp32ToFp16(-std.math.inf(f32));
            const row: [*]align(1) ggml.impl.ggml_c.ggml_fp16_t = @ptrCast(dst_row);
            @memset(row[0..@intCast(n_kv)], ninf);
        } else {
            const row: [*]align(1) f32 = @ptrCast(dst_row);
            @memset(row[0..@intCast(n_kv)], -std.math.inf(f32));
        }

        const row: Row = .{ .dst_row = dst_row, .mask_row = mask_row, .n_kv = n_kv, .ts = ts };

        const top_k_row = top_k_data + ggml.cpu.ops.common.byteOff(j1, top_k.nb[1]) + ggml.cpu.ops.common.byteOff(j2, top_k.nb[2]) + ggml.cpu.ops.common.byteOff(j3, top_k.nb[3]);

        var j: i64 = 0;
        while (j < n_top) : (j += 1) {
            const p = readI32(top_k_row + ggml.cpu.ops.common.byteOff(j, top_k.nb[0]));
            if (p < 0 or p >= n_pick) continue;

            if (score) |sc| {
                const score_data: [*]const u8 = @ptrCast(sc.data.?);
                const s: *align(1) const f32 = @ptrCast(score_data + ggml.cpu.ops.common.byteOff(p, sc.nb[0]) +
                    ggml.cpu.ops.common.byteOff(j1, sc.nb[1]) + ggml.cpu.ops.common.byteOff(j2, sc.nb[2]) + ggml.cpu.ops.common.byteOff(j3, sc.nb[3]));
                // Written as the C writes it: a NaN score is not live either.
                if (!(s.* > -std.math.inf(f32))) continue;
            }

            const bl = blocks orelse {
                row.keep(p);
                continue;
            };

            const blocks_data: [*]const u8 = @ptrCast(bl.data.?);
            var k: i64 = 0;
            while (k < n_blk) : (k += 1) {
                row.keep(readI32(blocks_data + ggml.cpu.ops.common.byteOff(k, bl.nb[0]) + ggml.cpu.ops.common.byteOff(p, bl.nb[1])));
            }
        }

        if (extra) |ex| {
            const extra_data: [*]const u8 = @ptrCast(ex.data.?);
            const extra_row = extra_data + ggml.cpu.ops.common.byteOff(j1, ex.nb[1]) + ggml.cpu.ops.common.byteOff(j2, ex.nb[2]) + ggml.cpu.ops.common.byteOff(j3, ex.nb[3]);
            var e: i64 = 0;
            while (e < n_extra) : (e += 1) {
                row.keep(readI32(extra_row + ggml.cpu.ops.common.byteOff(e, ex.nb[0])));
            }
        }
    }
}

/// An `int32_t` at `p`, however the view it came from is aligned.
inline fn readI32(p: [*]const u8) i32 {
    const v: *align(1) const i32 = @ptrCast(p);
    return v.*;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the argsort comparator is strict, so ties resolve by index under a stable sort" {
    const data = [_]f32{ 1, 3, 3, 2 };
    var idx = [_]i32{ 0, 1, 2, 3 };
    const Desc = CmpArgsort(false);
    std.mem.sort(i32, &idx, Desc{ .data = &data }, Desc.lessThan);
    try std.testing.expectEqual([4]i32{ 1, 2, 3, 0 }, idx);

    idx = .{ 0, 1, 2, 3 };
    const Asc = CmpArgsort(true);
    std.mem.sort(i32, &idx, Asc{ .data = &data }, Asc.lessThan);
    try std.testing.expectEqual([4]i32{ 0, 3, 1, 2 }, idx);
}

test "the butterfly is an unnormalised Walsh-Hadamard transform" {
    var row = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    var len: usize = 1;
    while (len < 8) : (len <<= 1) butterfly(&row, 8, len);
    try std.testing.expectEqual(@as([8]f32, @splat(1)), row);
}
