//! The no-dotprod arms of the NEON `q4_0` and `q8_0` 4x8 interleaved
//! kernels, for AArch64 cores without `sdot` (Cortex-A53, Zig's `generic`
//! aarch64, `apple_a7`).
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cpu/arch/arm/repack.cpp` at v1.1.1
//! (`1579b0254`), the `!__ARM_FEATURE_DOTPROD` arms of four kernels and the
//! static helpers above them. Each declaration below names the C++ it
//! replaces and the line it began at.
//!
//! # Where these sit
//!
//! Each kernel in the C is an `#if __ARM_FEATURE_DOTPROD` (or
//! `__ARM_FEATURE_MATMUL_INT8`) body, then this `#if !__ARM_FEATURE_DOTPROD`
//! body, then the call to its `_generic` form; a build compiles one of
//! them. `q4_0.zig`, `q8_0.zig` and `fallback.zig` pick at comptime as the
//! C's `#if` picks. `ggml_repack_get_optimal_repack_type` chooses these
//! shapes without dotprod only off Apple (`repack/dispatch.zig`), so on an
//! Apple core without dotprod they compile but are not reached.
//!
//! # Products are summed in narrow lanes
//!
//! Without `sdot` the products are widened with `smull`/`smlal` into `i16`
//! lanes. The C bounds how many fit before a lane could overflow: eight
//! sign-extended nibble products for `q4_0`, two byte products for `q8_0`
//! before `sadalp` widens them to `i32`. NEON integer arithmetic wraps, so
//! every add here is `+%`; within those bounds nothing does.
//!
//! # One FMA per block
//!
//! As the dotprod arms: `vfmaq_f32(acc, f32(sum), scales)`, fused, with the
//! scale product a separate `vmulq`.

const std = @import("std");
const ggml = @import("../../../module.zig");

/// Sixteen bytes from memory: `vld1q_s8`.
inline fn loadq(p: [*]const i8) ggml.cpu.quants.arch.neon.i8x16 {
    return @as(@Vector(16, i8), p[0..16].*);
}

/// Eight bytes from memory: `vld1_s8`.
inline fn load8(p: [*]const i8) ggml.cpu.quants.arch.neon.i8x8 {
    return @as(@Vector(8, i8), p[0..8].*);
}

/// Ports `ggml_q4_0x4_unpack` (arch/arm/repack.cpp:89 @1579b0254).
///
/// Splits repacked `q4_0` bytes into sign-extended low and high nibbles:
/// `vshrq_n_s8(vshlq_n_s8(b, 4), 4)` and `vshrq_n_s8(b, 4)`, both
/// arithmetic.
fn q4_0x4Unpack(b: ggml.cpu.quants.arch.neon.i8x16) struct { ggml.cpu.quants.arch.neon.i8x16, ggml.cpu.quants.arch.neon.i8x16 } {
    const neon = ggml.cpu.quants.arch.neon;
    return .{ neon.shrN(neon.shlN(b, 4), 4), neon.shrN(b, 4) };
}

/// Ports `ggml_mla_2x8_s16` (arch/arm/repack.cpp:95 @1579b0254).
///
/// `w` holds 8 bytes of 2 columns, `a` the same 8 bytes twice:
/// `acc[c] += column c * a`.
fn mla2x8S16(acc: *[2]ggml.cpu.quants.arch.neon.i16x8, w: ggml.cpu.quants.arch.neon.i8x16, a: ggml.cpu.quants.arch.neon.i8x16) void {
    const neon = ggml.cpu.quants.arch.neon;
    acc[0] = neon.mlal_s8(acc[0], neon.low(w), neon.low(a));
    acc[1] = neon.mlal_high_s8(acc[1], w, a);
}

/// Ports `ggml_mla_2x2x8_s16` (arch/arm/repack.cpp:101 @1579b0254).
///
/// `w` holds 8 bytes of 2 columns, `a` 8 bytes of 2 rows:
/// `r0[c] += column c * row 0`, `r1[c] += column c * row 1`.
fn mla2x2x8S16(r0: *[2]ggml.cpu.quants.arch.neon.i16x8, r1: *[2]ggml.cpu.quants.arch.neon.i16x8, w: ggml.cpu.quants.arch.neon.i8x16, a: ggml.cpu.quants.arch.neon.i8x16) void {
    const neon = ggml.cpu.quants.arch.neon;
    const as = neon.extq_s8(a, a, 8);

    r0[0] = neon.mlal_s8(r0[0], neon.low(w), neon.low(a));
    r1[1] = neon.mlal_high_s8(r1[1], w, a);
    r1[0] = neon.mlal_s8(r1[0], neon.low(w), neon.low(as));
    r0[1] = neon.mlal_high_s8(r0[1], w, as);
}

/// Ports `ggml_dot2_2x8_s32` (arch/arm/repack.cpp:111 @1579b0254):
/// `mla2x8S16` for two chunks, widened to `i32`.
fn dot2_2x8S32(
    acc: *[2]ggml.cpu.quants.arch.neon.i32x4,
    w0: ggml.cpu.quants.arch.neon.i8x16,
    a0: ggml.cpu.quants.arch.neon.i8x16,
    w1: ggml.cpu.quants.arch.neon.i8x16,
    a1: ggml.cpu.quants.arch.neon.i8x16,
) void {
    const neon = ggml.cpu.quants.arch.neon;
    var p0 = neon.mull_s8(neon.low(w0), neon.low(a0));
    var p1 = neon.mull_high_s8(w0, a0);

    p0 = neon.mlal_s8(p0, neon.low(w1), neon.low(a1));
    p1 = neon.mlal_high_s8(p1, w1, a1);

    acc[0] = neon.padalq_s16(acc[0], p0);
    acc[1] = neon.padalq_s16(acc[1], p1);
}

/// Ports `ggml_dot2_2x2x8_s32` (arch/arm/repack.cpp:123 @1579b0254):
/// `mla2x2x8S16` for two chunks, widened to `i32`.
fn dot2_2x2x8S32(
    r0: *[2]ggml.cpu.quants.arch.neon.i32x4,
    r1: *[2]ggml.cpu.quants.arch.neon.i32x4,
    w0: ggml.cpu.quants.arch.neon.i8x16,
    a0: ggml.cpu.quants.arch.neon.i8x16,
    w1: ggml.cpu.quants.arch.neon.i8x16,
    a1: ggml.cpu.quants.arch.neon.i8x16,
) void {
    const neon = ggml.cpu.quants.arch.neon;
    const as0 = neon.extq_s8(a0, a0, 8);
    const as1 = neon.extq_s8(a1, a1, 8);
    const w0l = neon.low(w0);
    const w1l = neon.low(w1);

    r0[0] = neon.padalq_s16(r0[0], neon.mlal_s8(neon.mull_s8(w0l, neon.low(a0)), w1l, neon.low(a1)));
    r1[1] = neon.padalq_s16(r1[1], neon.mlal_high_s8(neon.mull_high_s8(w0, a0), w1, a1));
    r1[0] = neon.padalq_s16(r1[0], neon.mlal_s8(neon.mull_s8(w0l, neon.low(as0)), w1l, neon.low(as1)));
    r0[1] = neon.padalq_s16(r0[1], neon.mlal_high_s8(neon.mull_high_s8(w0, as0), w1, as1));
}

/// Ports `ggml_hsum_4x_s16` (arch/arm/repack.cpp:141 @1579b0254).
///
/// Sums each of four `i16` accumulators into one `i32` lane; the C requires
/// the lanes below 16384.
fn hsum4xS16(acc: *const [4]ggml.cpu.quants.arch.neon.i16x8) ggml.cpu.quants.arch.neon.i32x4 {
    const neon = ggml.cpu.quants.arch.neon;
    return neon.paddq_s32(neon.paddlq_s16(neon.paddq_s16(acc[0], acc[1])), neon.paddlq_s16(neon.paddq_s16(acc[2], acc[3])));
}

/// Ports `ggml_hsum_4x_s32` (arch/arm/repack.cpp:146 @1579b0254): sums each
/// of four `i32` accumulators into one `i32` lane.
fn hsum4xS32(acc: *const [4]ggml.cpu.quants.arch.neon.i32x4) ggml.cpu.quants.arch.neon.i32x4 {
    const neon = ggml.cpu.quants.arch.neon;
    return neon.paddq_s32(neon.paddq_s32(acc[0], acc[1]), neon.paddq_s32(acc[2], acc[3]));
}

/// The first two of four accumulators, as the C's `&sum[0]`.
inline fn pair(comptime T: type, v: *[4]T, comptime i: usize) *[2]T {
    return v[i..][0..2];
}

/// Ports `ggml_gemv_q4_0_4x8_q8_0` (arch/arm/repack.cpp:373 @1579b0254),
/// its `!__ARM_FEATURE_DOTPROD` arm at line 419.
///
/// Sums products in `i16` lanes: sign-extended nibbles allow eight products
/// per lane. A 16-byte load holds 8 bytes of 2 columns, each column with its
/// own accumulator taking 4 products per lane.
///
/// Parameters:
/// - `n`: the reduction length; `nb = n / 32` blocks.
/// - `s_out`: the result, `nc` floats.
/// - `vx`, `vy`: the interleaved weights and the quantized activation row.
/// - `nc`: columns of the product.
pub fn gemvQ4_0_4x8(n: c_int, s_out: [*]f32, vx: *const anyopaque, vy: *const anyopaque, nc: c_int) void {
    const neon = ggml.cpu.quants.arch.neon;
    const qk: usize = ggml.impl.ggml_c.QK8_0;
    const nb = @divTrunc(n, @as(c_int, @intCast(qk)));
    const ncols_interleaved: c_int = 4;

    var b_ptr: [*]const ggml.cpu.repack.blocks.block_q4_0x4 = @ptrCast(@alignCast(vx));
    var s = s_out;

    var c: c_int = 0;
    while (c < nc) : (c += ncols_interleaved) {
        var a_ptr: [*]const ggml.impl.ggml_c.block_q8_0 = @ptrCast(@alignCast(vy));
        var acc: neon.f32x4 = @splat(0);
        var b: c_int = 0;
        while (b < nb) : (b += 1) {
            var sum: [4]neon.i16x8 = @splat(@splat(0));

            const aqs: [*]const i8 = @ptrCast(&a_ptr[0].qs);
            const bqs: [*]const i8 = @ptrCast(&b_ptr[0].qs);
            for (0..2) |k| {
                const al8 = load8(aqs + 8 * k);
                const ah8 = load8(aqs + qk / 2 + 8 * k);
                const al = neon.combine(al8, al8);
                const ah = neon.combine(ah8, ah8);

                var wl, var wh = q4_0x4Unpack(loadq(bqs + 32 * k));
                mla2x8S16(pair(neon.i16x8, &sum, 0), wl, al);
                mla2x8S16(pair(neon.i16x8, &sum, 0), wh, ah);

                wl, wh = q4_0x4Unpack(loadq(bqs + 32 * k + 16));
                mla2x8S16(pair(neon.i16x8, &sum, 2), wl, al);
                mla2x8S16(pair(neon.i16x8, &sum, 2), wh, ah);
            }

            const bd = neon.cvt_f32_f16(neon.load_f16x4(@ptrCast(&b_ptr[0].d)));

            acc = neon.fma_f32(acc, neon.cvt_f32_s32(hsum4xS16(&sum)), neon.mul_n_f32(bd, ggml.cpu.convert.cpuFp16ToFp32(a_ptr[0].d)));
            a_ptr += 1;
            b_ptr += 1;
        }
        s[0..4].* = acc;
        s += @intCast(ncols_interleaved);
    }
}

/// Ports `ggml_gemv_q8_0_4x8_q8_0` (arch/arm/repack.cpp:2393 @1579b0254),
/// its `!__ARM_FEATURE_DOTPROD` arm at line 2065.
///
/// Two byte products fit an `i16` lane, then `sadalp` widens them to `i32`.
/// A 16-byte load holds 8 bytes of 2 columns, each column with its own
/// `i32` accumulator.
///
/// Parameters: as `gemvQ4_0_4x8`, with `q8_0x4` weights.
pub fn gemvQ8_0_4x8(n: c_int, s_out: [*]f32, vx: *const anyopaque, vy: *const anyopaque, nc: c_int) void {
    const neon = ggml.cpu.quants.arch.neon;
    const nb = @divTrunc(n, @as(c_int, ggml.impl.ggml_c.QK8_0));
    const ncols_interleaved: c_int = 4;

    var b_ptr: [*]const ggml.cpu.repack.blocks.block_q8_0x4 = @ptrCast(@alignCast(vx));
    var s = s_out;

    var c: c_int = 0;
    while (c < nc) : (c += ncols_interleaved) {
        var a_ptr: [*]const ggml.impl.ggml_c.block_q8_0 = @ptrCast(@alignCast(vy));
        var acc: neon.f32x4 = @splat(0);
        var b: c_int = 0;
        while (b < nb) : (b += 1) {
            var sum: [4]neon.i32x4 = @splat(@splat(0));

            const aqs: [*]const i8 = @ptrCast(&a_ptr[0].qs);
            const bqs: [*]const i8 = @ptrCast(&b_ptr[0].qs);
            var k: usize = 0;
            while (k < 4) : (k += 2) {
                const a08 = load8(aqs + 8 * k);
                const a18 = load8(aqs + 8 * (k + 1));
                const a0 = neon.combine(a08, a08);
                const a1 = neon.combine(a18, a18);

                const w0 = bqs + 32 * k;
                const w1 = bqs + 32 * (k + 1);

                dot2_2x8S32(pair(neon.i32x4, &sum, 0), loadq(w0), a0, loadq(w1), a1);
                dot2_2x8S32(pair(neon.i32x4, &sum, 2), loadq(w0 + 16), a0, loadq(w1 + 16), a1);
            }

            const bd = neon.cvt_f32_f16(neon.load_f16x4(@ptrCast(&b_ptr[0].d)));

            acc = neon.fma_f32(acc, neon.cvt_f32_s32(hsum4xS32(&sum)), neon.mul_n_f32(bd, ggml.cpu.convert.cpuFp16ToFp32(a_ptr[0].d)));
            a_ptr += 1;
            b_ptr += 1;
        }
        s[0..4].* = acc;
        s += @intCast(ncols_interleaved);
    }
}

/// Ports `ggml_gemm_q4_0_4x8_q8_0` (arch/arm/repack.cpp:3171 @1579b0254),
/// its `!__ARM_FEATURE_DOTPROD` arm at line 3130.
///
/// As `gemvQ4_0_4x8`, with one `i16` accumulator per (row, column); the
/// high nibbles go with the activations at `qs + 64`.
///
/// Parameters:
/// - `n`: the reduction length; `nb = n / 32` blocks.
/// - `s`, `bs`: the result and its row stride in elements.
/// - `vx`, `vy`: the interleaved weights and the four-row activations.
/// - `nr`, `nc`: rows and columns of the product.
pub fn gemmQ4_0_4x8(n: c_int, s: [*]f32, bs: usize, vx: *const anyopaque, vy: *const anyopaque, nr: c_int, nc: c_int) void {
    const neon = ggml.cpu.quants.arch.neon;
    const nb: usize = @intCast(@divTrunc(n, @as(c_int, ggml.impl.ggml_c.QK8_0)));
    const ncols_interleaved = 4;

    const nr_u: usize = @intCast(nr);
    const nc_u: usize = @intCast(nc);

    for (0..nr_u / 4) |y| {
        const a_ptr = @as([*]const ggml.cpu.repack.blocks.block_q8_0x4, @ptrCast(@alignCast(vy))) + y * nb;
        for (0..nc_u / ncols_interleaved) |x| {
            const b_ptr = @as([*]const ggml.cpu.repack.blocks.block_q4_0x4, @ptrCast(@alignCast(vx))) + x * nb;

            var sumf: [4]neon.f32x4 = @splat(@splat(0));

            for (0..nb) |l| {
                var sum: [4][4]neon.i16x8 = @splat(@splat(@splat(0)));

                const bqs: [*]const i8 = @ptrCast(&b_ptr[l].qs);
                const aqs: [*]const i8 = @ptrCast(&a_ptr[l].qs);
                for (0..2) |k| {
                    const w01l, const w01h = q4_0x4Unpack(loadq(bqs + 32 * k));
                    const w23l, const w23h = q4_0x4Unpack(loadq(bqs + 32 * k + 16));

                    const a01l = loadq(aqs + 32 * k);
                    const a23l = loadq(aqs + 32 * k + 16);
                    const a01h = loadq(aqs + 64 + 32 * k);
                    const a23h = loadq(aqs + 64 + 32 * k + 16);

                    mla2x2x8S16(pair(neon.i16x8, &sum[0], 0), pair(neon.i16x8, &sum[1], 0), w01l, a01l);
                    mla2x2x8S16(pair(neon.i16x8, &sum[0], 2), pair(neon.i16x8, &sum[1], 2), w23l, a01l);
                    mla2x2x8S16(pair(neon.i16x8, &sum[2], 0), pair(neon.i16x8, &sum[3], 0), w01l, a23l);
                    mla2x2x8S16(pair(neon.i16x8, &sum[2], 2), pair(neon.i16x8, &sum[3], 2), w23l, a23l);

                    mla2x2x8S16(pair(neon.i16x8, &sum[0], 0), pair(neon.i16x8, &sum[1], 0), w01h, a01h);
                    mla2x2x8S16(pair(neon.i16x8, &sum[0], 2), pair(neon.i16x8, &sum[1], 2), w23h, a01h);
                    mla2x2x8S16(pair(neon.i16x8, &sum[2], 0), pair(neon.i16x8, &sum[3], 0), w01h, a23h);
                    mla2x2x8S16(pair(neon.i16x8, &sum[2], 2), pair(neon.i16x8, &sum[3], 2), w23h, a23h);
                }

                const b_d = neon.cvt_f32_f16(neon.load_f16x4(@ptrCast(&b_ptr[l].d)));
                const a_d = neon.cvt_f32_f16(neon.load_f16x4(@ptrCast(&a_ptr[l].d)));

                sumf[0] = neon.fma_f32(sumf[0], neon.cvt_f32_s32(hsum4xS16(&sum[0])), neon.mulq_laneq_f32(b_d, a_d, 0));
                sumf[1] = neon.fma_f32(sumf[1], neon.cvt_f32_s32(hsum4xS16(&sum[1])), neon.mulq_laneq_f32(b_d, a_d, 1));
                sumf[2] = neon.fma_f32(sumf[2], neon.cvt_f32_s32(hsum4xS16(&sum[2])), neon.mulq_laneq_f32(b_d, a_d, 2));
                sumf[3] = neon.fma_f32(sumf[3], neon.cvt_f32_s32(hsum4xS16(&sum[3])), neon.mulq_laneq_f32(b_d, a_d, 3));
            }

            for (0..4) |m| {
                (s + (y * 4 + m) * bs + x * ncols_interleaved)[0..4].* = sumf[m];
            }
        }
    }
}

/// Ports `ggml_gemm_q8_0_4x8_q8_0` (arch/arm/repack.cpp:6115 @1579b0254),
/// its `!__ARM_FEATURE_DOTPROD` arm at line 5805.
///
/// As `gemvQ8_0_4x8`, with one `i32` accumulator per (row, column).
///
/// Parameters: as `gemmQ4_0_4x8`, with `q8_0x4` weights.
pub fn gemmQ8_0_4x8(n: c_int, s: [*]f32, bs: usize, vx: *const anyopaque, vy: *const anyopaque, nr: c_int, nc: c_int) void {
    const neon = ggml.cpu.quants.arch.neon;
    const nb: usize = @intCast(@divTrunc(n, @as(c_int, ggml.impl.ggml_c.QK8_0)));
    const ncols_interleaved = 4;

    const nr_u: usize = @intCast(nr);
    const nc_u: usize = @intCast(nc);

    for (0..nr_u / 4) |y| {
        const a_ptr = @as([*]const ggml.cpu.repack.blocks.block_q8_0x4, @ptrCast(@alignCast(vy))) + y * nb;
        for (0..nc_u / ncols_interleaved) |x| {
            const b_ptr = @as([*]const ggml.cpu.repack.blocks.block_q8_0x4, @ptrCast(@alignCast(vx))) + x * nb;

            var sumf: [4]neon.f32x4 = @splat(@splat(0));

            for (0..nb) |l| {
                var sum: [4][4]neon.i32x4 = @splat(@splat(@splat(0)));

                const bqs: [*]const i8 = @ptrCast(&b_ptr[l].qs);
                const aqs: [*]const i8 = @ptrCast(&a_ptr[l].qs);
                var k: usize = 0;
                while (k < 4) : (k += 2) {
                    const w01_0 = loadq(bqs + 32 * k);
                    const w23_0 = loadq(bqs + 32 * k + 16);
                    const w01_1 = loadq(bqs + 32 * (k + 1));
                    const w23_1 = loadq(bqs + 32 * (k + 1) + 16);
                    const a01_0 = loadq(aqs + 32 * k);
                    const a23_0 = loadq(aqs + 32 * k + 16);
                    const a01_1 = loadq(aqs + 32 * (k + 1));
                    const a23_1 = loadq(aqs + 32 * (k + 1) + 16);

                    dot2_2x2x8S32(pair(neon.i32x4, &sum[0], 0), pair(neon.i32x4, &sum[1], 0), w01_0, a01_0, w01_1, a01_1);
                    dot2_2x2x8S32(pair(neon.i32x4, &sum[0], 2), pair(neon.i32x4, &sum[1], 2), w23_0, a01_0, w23_1, a01_1);
                    dot2_2x2x8S32(pair(neon.i32x4, &sum[2], 0), pair(neon.i32x4, &sum[3], 0), w01_0, a23_0, w01_1, a23_1);
                    dot2_2x2x8S32(pair(neon.i32x4, &sum[2], 2), pair(neon.i32x4, &sum[3], 2), w23_0, a23_0, w23_1, a23_1);
                }

                const a_d = neon.cvt_f32_f16(neon.load_f16x4(@ptrCast(&a_ptr[l].d)));
                const b_d = neon.cvt_f32_f16(neon.load_f16x4(@ptrCast(&b_ptr[l].d)));

                sumf[0] = neon.fma_f32(sumf[0], neon.cvt_f32_s32(hsum4xS32(&sum[0])), neon.mulq_laneq_f32(b_d, a_d, 0));
                sumf[1] = neon.fma_f32(sumf[1], neon.cvt_f32_s32(hsum4xS32(&sum[1])), neon.mulq_laneq_f32(b_d, a_d, 1));
                sumf[2] = neon.fma_f32(sumf[2], neon.cvt_f32_s32(hsum4xS32(&sum[2])), neon.mulq_laneq_f32(b_d, a_d, 2));
                sumf[3] = neon.fma_f32(sumf[3], neon.cvt_f32_s32(hsum4xS32(&sum[3])), neon.mulq_laneq_f32(b_d, a_d, 3));
            }

            for (0..4) |m| {
                (s + (y * 4 + m) * bs + x * ncols_interleaved)[0..4].* = sumf[m];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the int16 helpers reduce to the plain dot products" {
    const neon = ggml.cpu.quants.arch.neon;
    var w: [16]i8 = undefined;
    var a: [16]i8 = undefined;
    for (0..16) |i| {
        w[i] = @intCast(@as(i32, @intCast(i * 7 % 15)) - 7);
        a[i] = @intCast(@as(i32, @intCast(i * 13 % 251)) - 125);
    }
    const wv = loadq(&w);
    const av = neon.combine(load8(&a), load8(&a));
    var acc: [4]neon.i16x8 = @splat(@splat(0));
    mla2x8S16(pair(neon.i16x8, &acc, 0), wv, av);
    const sums = hsum4xS16(&acc);
    // column 0 is w[0..8] . a[0..8], column 1 is w[8..16] . a[0..8]
    var c0: i32 = 0;
    var c1: i32 = 0;
    for (0..8) |i| {
        c0 += @as(i32, w[i]) * a[i];
        c1 += @as(i32, w[8 + i]) * a[i];
    }
    try std.testing.expectEqual(c0, sums[0]);
    try std.testing.expectEqual(c1, sums[1]);
    try std.testing.expectEqual(@as(i32, 0), sums[2]);
}

/// Deterministic test bytes.
fn testFill(bytes: []u8, seed: u32) void {
    var st: u32 = seed;
    for (bytes) |*b| {
        st = st *% 1103515245 +% 12345;
        b.* = @truncate(st >> 16);
    }
}

/// Moves -128 to -127: a quantizer never writes it, and the C sizes its
/// `i16` accumulation on that.
fn testClampI8(bytes: []u8) void {
    for (bytes) |*b| if (b.* == 0x80) {
        b.* = 0x81;
    };
}

/// Small finite halves, so the float products stay exact enough to compare.
fn testHalf(i: usize) u16 {
    const halves = [_]u16{ 0x3c00, 0x3800, 0xb400, 0x2e66, 0x4100, 0xbc00, 0x3555 };
    return halves[i % halves.len];
}

test "the no-dotprod gemvs compute the dotprod gemvs' bits" {
    if (comptime !ggml.cpu.quants.arch.neon.has_dotprod) return error.SkipZigTest;
    const nb = 5;
    const nc = 8;
    var wq4: [nc / 4 * nb]ggml.cpu.repack.blocks.block_q4_0x4 = undefined;
    var wq8: [nc / 4 * nb]ggml.cpu.repack.blocks.block_q8_0x4 = undefined;
    var act: [nb]ggml.impl.ggml_c.block_q8_0 = undefined;
    testFill(std.mem.asBytes(&wq4), 7);
    testFill(std.mem.asBytes(&wq8), 11);
    testFill(std.mem.asBytes(&act), 13);
    testClampI8(std.mem.asBytes(&wq8));
    testClampI8(std.mem.asBytes(&act));
    for (&wq4, 0..) |*b, i| for (&b.d, 0..) |*d, j| {
        d.* = testHalf(i * 4 + j);
    };
    for (&wq8, 0..) |*b, i| for (&b.d, 0..) |*d, j| {
        d.* = testHalf(i * 3 + j);
    };
    for (&act, 0..) |*b, i| b.d = testHalf(i + 2);

    var got: [nc]f32 = undefined;
    var want: [nc]f32 = undefined;
    gemvQ4_0_4x8(nb * 32, &got, &wq4, &act, nc);
    ggml.cpu.repack.arch.q4_0.ggml_gemv_q4_0_4x8_q8_0(nb * 32, &want, nc, &wq4, &act, 1, nc);
    try std.testing.expectEqualSlices(u32, @ptrCast(&want), @ptrCast(&got));

    gemvQ8_0_4x8(nb * 32, &got, &wq8, &act, nc);
    ggml.cpu.repack.arch.q8_0.ggml_gemv_q8_0_4x8_q8_0(nb * 32, &want, nc, &wq8, &act, 1, nc);
    try std.testing.expectEqualSlices(u32, @ptrCast(&want), @ptrCast(&got));
}

test "each row of the no-dotprod gemms is the no-dotprod gemv of that row" {
    const nb = 3;
    const nc = 8;
    var wq4: [nc / 4 * nb]ggml.cpu.repack.blocks.block_q4_0x4 = undefined;
    var wq8: [nc / 4 * nb]ggml.cpu.repack.blocks.block_q8_0x4 = undefined;
    var rows: [4][nb]ggml.impl.ggml_c.block_q8_0 = undefined;
    testFill(std.mem.asBytes(&wq4), 17);
    testFill(std.mem.asBytes(&wq8), 19);
    testFill(std.mem.asBytes(&rows), 23);
    testClampI8(std.mem.asBytes(&wq8));
    testClampI8(std.mem.asBytes(&rows));
    for (&wq4, 0..) |*b, i| for (&b.d, 0..) |*d, j| {
        d.* = testHalf(i * 4 + j);
    };
    for (&wq8, 0..) |*b, i| for (&b.d, 0..) |*d, j| {
        d.* = testHalf(i * 5 + j);
    };
    for (&rows, 0..) |*r, m| for (r, 0..) |*b, i| {
        b.d = testHalf(m * 3 + i);
    };

    // The four rows interleaved 8 bytes at a time, as ggml_quantize_mat_q8_0_4x8 lays them out.
    var act4: [nb]ggml.cpu.repack.blocks.block_q8_0x4 = undefined;
    for (0..nb) |i| {
        for (0..4) |m| act4[i].d[m] = rows[m][i].d;
        for (0..16) |c| {
            const src: [*]const i8 = @ptrCast(&rows[c % 4][i].qs);
            @memcpy(act4[i].qs[c * 8 ..][0..8], src[(c / 4) * 8 ..][0..8]);
        }
    }

    var gemm: [4 * nc]f32 = undefined;
    var gemv: [nc]f32 = undefined;
    gemmQ4_0_4x8(nb * 32, &gemm, nc, &wq4, &act4, 4, nc);
    for (0..4) |m| {
        gemvQ4_0_4x8(nb * 32, &gemv, &wq4, &rows[m], nc);
        try std.testing.expectEqualSlices(u32, @ptrCast(&gemv), @ptrCast(gemm[m * nc ..][0..nc]));
    }
    gemmQ8_0_4x8(nb * 32, &gemm, nc, &wq8, &act4, 4, nc);
    for (0..4) |m| {
        gemvQ8_0_4x8(nb * 32, &gemv, &wq8, &rows[m], nc);
        try std.testing.expectEqualSlices(u32, @ptrCast(&gemv), @ptrCast(gemm[m * nc ..][0..nc]));
    }
}
