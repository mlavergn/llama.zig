//! The `vec.h` inlines the `ops.cpp` kernels call.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cpu/vec.h` at v1.1.0 (`171527522`).
//!
//! **These are `inline static` in the C, so they have no symbols** and
//! `cpu/vec.zig` — which ports `vec.cpp`'s *exported* contract — does not
//! provide them. They are compiled into each caller, and here that caller is
//! the `ops.cpp` port.
//!
//! Every one of them has an `#if defined(__AVX2__)` or similar vector arm that
//! is **dead on this target**, so what is ported is the scalar loop the C
//! falls through to. Where that is the case the doc comment says so.

const std = @import("std");
const ggml = @import("../../module.zig");
const stdlib = @import("stdlib");
const builtin = @import("builtin");

/// Ports `ggml_vec_add_f32` (vec.h:89 @171527522), the scalar fallthrough —
/// its only other arm is `__AVX2__`, which this target does not compile.
pub inline fn add_f32(n: i64, z: [*]f32, x: [*]const f32, y: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) z[i] = x[i] + y[i];
}

/// Ports `ggml_vec_add_f16` (vec.h:104 @171527522).
pub inline fn add_f16(n: i64, z: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, y: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        z[i] = ggml.cpu.convert.cpuFp32ToFp16(ggml.impl.fp16ToFp32(x[i]) + ggml.impl.fp16ToFp32(y[i]));
    }
}

/// Ports `ggml_vec_add1_f32` (vec.h:109 @171527522).
pub inline fn add1_f32(n: i64, z: [*]f32, x: [*]const f32, v: f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) z[i] = x[i] + v;
}

/// Ports `ggml_vec_acc_f32` (vec.h:110 @171527522).
pub inline fn acc_f32(n: i64, y: [*]f32, x: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] += x[i];
}

/// Ports `ggml_vec_acc1_f32` (vec.h:111 @171527522).
pub inline fn acc1_f32(n: i64, y: [*]f32, v: f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] += v;
}

/// Ports `ggml_vec_set_f32` (vec.h:118 @171527522).
pub inline fn set_f32(n: i64, x: [*]f32, v: f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) x[i] = v;
}

/// Ports `ggml_vec_cpy_f32` (vec.h:119 @171527522).
pub inline fn cpy_f32(n: i64, y: [*]f32, x: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = x[i];
}

// -----------------------------------------------------------------------------
// Reductions
//
// `ggml_vec_sum_f32` and `ggml_vec_max_f32` have an Accelerate arm, and
// `GGML_USE_ACCELERATE` is defined for Darwin targets, so there the vDSP call
// is what compiles; elsewhere the `#ifndef` scalar loop does. The `_ggf`
// variants have no Accelerate arm at all -- that is the whole reason they
// exist alongside `ggml_vec_sum_f32`, which on Darwin cannot accumulate in
// `double`.

/// Mirrors `vDSP_Length`, the `unsigned long` element count.
const Length = c_ulong;
const Stride = isize;

extern fn vDSP_sve(a: [*]const f32, ia: Stride, s: *f32, n: Length) void;
extern fn vDSP_maxv(a: [*]const f32, ia: Stride, s: *f32, n: Length) void;

/// Ports `ggml_vec_sum_f32` (vec.h:1687 @171527522), both arms: vDSP under
/// `GGML_USE_ACCELERATE`, a `double` accumulator rounded once otherwise.
///
/// **Not interchangeable with `sum_f32_ggf` on Darwin.** There this one sums
/// in `f32` through vDSP; that one sums in `double`. `mean` and `sum_rows`
/// call this, `sum` calls the other, and swapping them changes the result.
pub inline fn sum_f32(n: i64, s: *f32, x: [*]const f32) void {
    if (comptime ggml.impl.use_accelerate) return vDSP_sve(x, 1, s, @intCast(n));
    var sum: f64 = 0.0;
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) sum += @as(f64, x[i]);
    s.* = @floatCast(sum);
}

/// Ports `ggml_vec_sum_f32_ggf` (vec.h:1709 @171527522). Accumulates in
/// `ggml_float`, a `double`.
pub inline fn sum_f32_ggf(n: i64, s: *f64, x: [*]const f32) void {
    var sum: f64 = 0.0;
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) sum += @as(f64, x[i]);
    s.* = sum;
}

/// Ports `ggml_vec_sum_f16_ggf` (vec.h:1717 @171527522). Despite the `_ggf`,
/// this one accumulates in `f32`; only the `f32` variant above widens.
pub inline fn sum_f16_ggf(n: i64, s: *f32, x: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var sum: f32 = 0.0;
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) sum += ggml.impl.fp16ToFp32(x[i]);
    s.* = sum;
}

/// Ports `ggml_vec_sum_bf16_ggf` (vec.h:1725 @171527522).
pub inline fn sum_bf16_ggf(n: i64, s: *f32, x: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var sum: f32 = 0.0;
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) sum += ggml.impl.bf16ToFp32(x[i].bits);
    s.* = sum;
}

/// Ports `ggml_vec_cumsum_f32` (vec.h:1699 @171527522).
pub inline fn cumsum_f32(n: i64, y: [*]f32, x: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        y[i] = if (i == 0) x[i] else y[i - 1] + x[i];
    }
}

/// Ports `ggml_vec_max_f32` (vec.h:1733 @171527522), both arms. The scalar
/// one is `MAX(max, x[i])`, `max > x[i] ? max : x[i]`, written out because
/// `@max` treats a NaN differently.
pub inline fn max_f32(n: i64, s: *f32, x: [*]const f32) void {
    if (comptime ggml.impl.use_accelerate) return vDSP_maxv(x, 1, s, @intCast(n));
    var max: f32 = -std.math.inf(f32);
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) max = if (max > x[i]) max else x[i];
    s.* = max;
}

/// Ports `ggml_vec_argmax_f32` (vec.h:1750 @171527522).
///
/// Note the C's tie-breaking: it reassigns `max` first and then compares
/// `max == x[i]`, so the **last** index attaining the maximum wins, not the
/// first. Written the same way here rather than as the `>` test it looks like.
pub inline fn argmax_f32(n: i64, s: *i32, x: [*]const f32) void {
    var max: f32 = -std.math.inf(f32);
    var idx: i32 = 0;
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        max = @max(max, x[i]);
        if (max == x[i]) idx = @intCast(i);
    }
    s.* = idx;
}

// -----------------------------------------------------------------------------
// Elementwise arithmetic

/// Ports `ggml_vec_cpy_i32` (vec.h:84 @171527522).
pub inline fn cpy_i32(n: i64, y: [*]i32, x: [*]const i32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = x[i];
}

/// Ports `ggml_vec_set_f16` (vec.h:86 @171527522).
pub inline fn set_f16(n: i64, x: [*]ggml.impl.ggml_c.ggml_fp16_t, v: ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) x[i] = v;
}

/// Ports `ggml_vec_sub_f32` (vec.h:112 @171527522).
pub inline fn sub_f32(n: i64, z: [*]f32, x: [*]const f32, y: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) z[i] = x[i] - y[i];
}

/// Ports `ggml_vec_mul_f32` (vec.h:127 @171527522).
pub inline fn mul_f32(n: i64, z: [*]f32, x: [*]const f32, y: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) z[i] = x[i] * y[i];
}

// -----------------------------------------------------------------------------
// Multiply-accumulate and scale
//
// `GGML_SIMD` is defined on this target and SVE is not, so `mad` and `scale`
// compile their NEON arms. `mad1` and `scale_f32` have an Accelerate arm ahead
// of those, and it wins.
//
// Every NEON arm here is elementwise: lanes never meet, so the step-16 body
// and the scalar tail compute the same function of each element *provided*
// the tail fuses the way the body does. It does — `y[i] += x[i]*v` is one
// expression at `-ffp-contract=on`, and clang emits `fmadd` for it — so the
// whole range is one fused multiply-add per element.
//
// The `f16` arms are different where `simd.F16.half_precision` holds: with
// `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` the body computes **in half
// precision** (`vfmaq_f16`, `vmulq_f16`) and the tail widens to `f32`. That
// split is real and is reproduced, at `simd.F16.step`. Without it --
// `generic`, Zig's `aarch64-linux` baseline -- `simd-mappings.h` takes its
// `GGML_F32Cx4` arm (simd-mappings.h:331 @171527522): the body widens four halves,
// computes in `f32` and narrows on store, which is what the tail does, so
// there the whole range is one loop again.

/// Ports `ggml_vec_mad_f32` (vec.h:319 @171527522), the `GGML_SIMD` NEON arm:
/// `y += x * v`, fused per element. See the section comment for why body and
/// tail are one loop here.
pub inline fn mad_f32(n: i64, y: [*]f32, x: [*]const f32, v: f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = @mulAdd(f32, x[i], v, y[i]);
}

/// Ports `ggml_vec_mad_f16_f32` (vec.h:441 @171527522): `y (f32) += x (f16) * v`.
///
/// Every arm is elementwise and fused: the AVX-512 and AVX/F16C arms widen
/// `x` in-register and `fmadd`, the NEON arm (`__ARM_FEATURE_FMA` and
/// `__ARM_FP16_FORMAT_IEEE` hold on every aarch64 target) `vcvt_f32_f16` then
/// `vfmaq_f32`, and the tail `y[i] += x*v` is one contracted expression. The
/// widening is exact, so body and tail are one loop here, as for `mad_f32`.
pub inline fn mad_f16_f32(n: i64, y: [*]f32, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, v: f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = @mulAdd(f32, ggml.impl.fp16ToFp32(x[i]), v, y[i]);
}

/// Ports `ggml_vec_mad_f16` (vec.h:474 @171527522), the `GGML_SIMD` NEON arm
/// with `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC`, and on x86 the AVX one
/// (`madF16Avx`).
///
/// Elements below `n & ~(GGML_F16_STEP - 1)` go through `vfmaq_f16` with `v`
/// rounded to `f16` first — a fused multiply-add **in half precision**. The
/// rest widen to `f32`, fuse there, and narrow once.
pub inline fn mad_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, v: f32) void {
    if (comptime builtin.cpu.arch == .x86_64) return madF16Avx(n, y, x, v);
    const nn: usize = @intCast(n);
    const np = if (comptime ggml.cpu.simd.F16.half_precision) nn & ~@as(usize, ggml.cpu.simd.F16.step - 1) else 0;
    const vx: f16 = @floatCast(v);

    var i: usize = 0;
    while (i < np) : (i += 1) {
        const ay: f16 = @bitCast(y[i]);
        const ax: f16 = @bitCast(x[i]);
        y[i] = @bitCast(@mulAdd(f16, ax, vx, ay));
    }
    while (i < nn) : (i += 1) {
        y[i] = ggml.cpu.convert.cpuFp32ToFp16(@mulAdd(f32, ggml.impl.fp16ToFp32(x[i]), v, ggml.impl.fp16ToFp32(y[i])));
    }
}

/// `ggml_vec_mad_f16`'s `GGML_SIMD` AVX arm: `GGML_F32Cx8` over steps of 32,
/// each element widened exactly, fused in `f32` and narrowed by `vcvtps2ph`;
/// the tail fuses the same way and narrows in software. The two narrowings
/// agree on every number and differ on a NaN's payload, so the body is kept
/// rather than folded into the tail.
fn madF16Avx(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, v: f32) void {
    const F16 = ggml.cpu.simd.F16;
    const nn: usize = @intCast(n);
    const np = nn & ~@as(usize, F16.step - 1);
    const vx = F16.set1(v);
    var i: usize = 0;
    while (i < np) : (i += F16.step) {
        for (0..F16.arr) |j| {
            const off = i + j * F16.epr;
            const ax = F16.load(x + off);
            var ay = F16.load(y + off);
            ay = F16.fma(ay, ax, vx);
            F16.store(y + off, ay);
        }
    }
    while (i < nn) : (i += 1) {
        y[i] = ggml.cpu.convert.cpuFp32ToFp16(@mulAdd(f32, ggml.impl.fp16ToFp32(x[i]), v, ggml.impl.fp16ToFp32(y[i])));
    }
}

/// `GGML_VEC_MAD_UNROLL` (vec.h:50 @171527522).
pub const mad_unroll: usize = 32;

/// Ports `ggml_vec_mad_f32_unroll` (vec.h:620 @171527522), the `GGML_SIMD`
/// NEON arm.
///
/// The body loads `y` once and folds all 32 `x[k] * v[k]` into it with
/// `vfmaq_f32`, `k` ascending; the tail runs `k` outermost. Per element both
/// are the same 32 fused steps in the same order, so they are one loop here.
///
/// Parameters:
/// - `xs`, `vs`: **byte** strides between the 32 rows of `xv` and `vv`.
pub inline fn mad_f32_unroll(n: i64, xs: i64, vs: i64, y: [*]f32, xv: [*]const f32, vv: [*]const f32) void {
    var x: [mad_unroll][*]const f32 = undefined;
    var v: [mad_unroll][*]const f32 = undefined;
    const xb: [*]const u8 = @ptrCast(xv);
    const vb: [*]const u8 = @ptrCast(vv);
    for (0..mad_unroll) |k| {
        x[k] = @ptrCast(@alignCast(xb + k * @as(usize, @intCast(xs))));
        v[k] = @ptrCast(@alignCast(vb + k * @as(usize, @intCast(vs))));
    }

    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        var acc = y[i];
        for (0..mad_unroll) |k| acc = @mulAdd(f32, x[k][i], v[k][0], acc);
        y[i] = acc;
    }
}

extern fn vDSP_vsmsa(a: [*]const f32, ia: Stride, b: *const f32, cc: *const f32, d: [*]f32, id: Stride, n: Length) void;
extern fn vDSP_vsmul(a: [*]const f32, ia: Stride, b: *const f32, cc: [*]f32, ic: Stride, n: Length) void;

/// Ports `ggml_vec_mad1_f32` (vec.h:690 @171527522): `y = x * s + b`, through
/// `vDSP_vsmsa` under `GGML_USE_ACCELERATE`. Otherwise the NEON `GGML_SIMD`
/// arm, whose body is `GGML_F32_VEC_FMA(vb, ay, vs)` -- `vfmaq_f32`, fused --
/// and whose leftovers `x[i]*s + b` clang contracts to the same `fmadd`, so
/// every element is one fused multiply-add.
pub inline fn mad1_f32(n: i64, y: [*]f32, x: [*]const f32, s: f32, b: f32) void {
    if (comptime ggml.impl.use_accelerate) return vDSP_vsmsa(x, 1, &s, &b, y, 1, @intCast(n));
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = @mulAdd(f32, x[i], s, b);
}

/// Ports `ggml_vec_scale_f32` (vec.h:738 @171527522): `y *= v`, through
/// `vDSP_vsmul` under `GGML_USE_ACCELERATE`. Otherwise the NEON `GGML_SIMD`
/// arm, a vector multiply with a scalar tail -- elementwise and unfused, so a
/// plain loop gives the same bits.
pub inline fn scale_f32(n: i64, y: [*]f32, v: f32) void {
    if (comptime ggml.impl.use_accelerate) return vDSP_vsmul(y, 1, &v, y, 1, @intCast(n));
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] *= v;
}

/// Ports `ggml_vec_scale_f16` (vec.h:804 @171527522), the `GGML_SIMD` NEON arm
/// with `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC`: the body multiplies **in
/// half precision** by `v` rounded to `f16`, the tail in `f32`. On x86 the
/// AVX arm, `scaleF16Avx`.
pub inline fn scale_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, v: f32) void {
    if (comptime builtin.cpu.arch == .x86_64) return scaleF16Avx(n, y, v);
    const nn: usize = @intCast(n);
    const np = if (comptime ggml.cpu.simd.F16.half_precision) nn & ~@as(usize, ggml.cpu.simd.F16.step - 1) else 0;
    const vx: f16 = @floatCast(v);

    var i: usize = 0;
    while (i < np) : (i += 1) {
        const ay: f16 = @bitCast(y[i]);
        y[i] = @bitCast(ay * vx);
    }
    while (i < nn) : (i += 1) y[i] = ggml.cpu.convert.cpuFp32ToFp16(ggml.impl.fp16ToFp32(y[i]) * v);
}

/// `ggml_vec_scale_f16`'s `GGML_SIMD` AVX arm: as `madF16Avx`, a multiply
/// instead of the fused multiply-add.
fn scaleF16Avx(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, v: f32) void {
    const F16 = ggml.cpu.simd.F16;
    const nn: usize = @intCast(n);
    const np = nn & ~@as(usize, F16.step - 1);
    const vx = F16.set1(v);
    var i: usize = 0;
    while (i < np) : (i += F16.step) {
        for (0..F16.arr) |j| {
            const off = i + j * F16.epr;
            F16.store(y + off, F16.mul(F16.load(y + off), vx));
        }
    }
    while (i < nn) : (i += 1) y[i] = ggml.cpu.convert.cpuFp32ToFp16(ggml.impl.fp16ToFp32(y[i]) * v);
}

// -----------------------------------------------------------------------------
// Activations
//
// `GGML_GELU_FP16` is defined in `vec.h`, so the `f32` gelu kernels compile
// their table-lookup arms; `GGML_GELU_QUICK_FP16` is not, so the
// `f32` quick-gelu kernels are `vec.cpp`'s, at the bottom of this file. The
// tables are `cpu/vec.zig`'s, filled by `ggml_cpu_init`.

/// `SQRT_2_INV` (vec.h:995 @171527522).
const sqrt_2_inv: f32 = 0.70710678118654752440084436210484;

/// Ports `ggml_vec_tanh_f32` (vec.h:944 @171527522).
pub inline fn tanh_f32(n: i64, y: [*]f32, x: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = stdlib.libm.tanhf(x[i]);
}

/// Ports `ggml_vec_leaky_relu_f32` (vec.h:964 @171527522).
///
/// `pos + ns * neg` is one expression and clang fuses it. Named here to read
/// as the C compiles, though it cannot change a bit: one of `pos` and `neg`
/// is always zero, so either the product or the addend is exact.
pub inline fn leaky_relu_f32(n: i64, y: [*]f32, x: [*]const f32, ns: f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const pos: f32 = if (x[i] > 0.0) x[i] else 0.0;
        const neg: f32 = if (x[i] < 0.0) x[i] else 0.0;
        y[i] = @mulAdd(f32, ns, neg, pos);
    }
}

/// Ports `ggml_vec_gelu_f16` (vec.h:1001 @171527522): a straight table lookup.
pub inline fn gelu_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = ggml.cpu.vec.ggml_table_gelu_f16[x[i]];
}

/// Ports `ggml_vec_gelu_erf_f16` (vec.h:1014 @171527522).
pub inline fn gelu_erf_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const xi = ggml.impl.fp16ToFp32(x[i]);
        const res = 0.5 * xi * (1.0 + stdlib.libm.erff(xi * sqrt_2_inv));
        y[i] = ggml.cpu.convert.cpuFp32ToFp16(res);
    }
}

/// Ports `ggml_vec_gelu_f32` (vec.h:1030 @171527522), the `GGML_GELU_FP16`
/// arm: clamp outside `[-10, 10]`, otherwise look up the `f16` table.
pub inline fn gelu_f32(n: i64, y: [*]f32, x: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        if (x[i] <= -10.0) {
            y[i] = 0.0;
        } else if (x[i] >= 10.0) {
            y[i] = x[i];
        } else {
            const t = ggml.cpu.convert.cpuFp32ToFp16(x[i]);
            y[i] = ggml.impl.fp16ToFp32(ggml.cpu.vec.ggml_table_gelu_f16[t]);
        }
    }
}

/// Ports `ggml_vec_gelu_erf_f32` (vec.h:1052 @171527522).
pub inline fn gelu_erf_f32(n: i64, y: [*]f32, x: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const xi = x[i];
        y[i] = 0.5 * xi * (1.0 + stdlib.libm.erff(xi * sqrt_2_inv));
    }
}

/// Ports `ggml_vec_gelu_quick_f16` (vec.h:1063 @171527522).
pub inline fn gelu_quick_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = ggml.cpu.vec.ggml_table_gelu_quick_f16[x[i]];
}

/// Ports `ggml_silu_f16` (vec.h:1093 @171527522).
inline fn siluF16(x: ggml.impl.ggml_c.ggml_fp16_t) ggml.impl.ggml_c.ggml_fp16_t {
    const v = ggml.impl.fp16ToFp32(x);
    return ggml.cpu.convert.cpuFp32ToFp16(v / (1.0 + stdlib.libm.expf(-v)));
}

/// Ports `ggml_vec_silu_f16` (vec.h:1504 @171527522).
pub inline fn silu_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = siluF16(x[i]);
}

/// Ports `ggml_silu_backward_f32` (vec.h:1516 @171527522).
///
/// `1.0f + x*(1.0f - s)` is one expression and clang fuses it into
/// `fma(x, 1 - s, 1)`; the outer products are not adds and stay plain.
inline fn siluBackwardF32(x: f32, dy: f32) f32 {
    const s = 1.0 / (1.0 + stdlib.libm.expf(-x));
    return dy * s * @mulAdd(f32, x, 1.0 - s, 1.0);
}

/// Ports `ggml_silu_backward_f16` (vec.h:1521 @171527522), fused as
/// `siluBackwardF32` is.
inline fn siluBackwardF16(x: ggml.impl.ggml_c.ggml_fp16_t, dy: ggml.impl.ggml_c.ggml_fp16_t) ggml.impl.ggml_c.ggml_fp16_t {
    const v = ggml.impl.fp16ToFp32(x);
    const s = 1.0 / (1.0 + stdlib.libm.expf(-v));
    return ggml.cpu.convert.cpuFp32ToFp16(ggml.impl.fp16ToFp32(dy) * s * @mulAdd(f32, v, 1.0 - s, 1.0));
}

/// Ports `ggml_vec_silu_backward_f32` (vec.h:1527 @171527522).
pub inline fn silu_backward_f32(n: i64, dx: [*]f32, x: [*]const f32, dy: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) dx[i] = siluBackwardF32(x[i], dy[i]);
}

/// Ports `ggml_vec_silu_backward_f16` (vec.h:1533 @171527522).
pub inline fn silu_backward_f16(n: i64, dx: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, dy: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) dx[i] = siluBackwardF16(x[i], dy[i]);
}

/// Ports `ggml_sigmoid_backward_f32` (vec.h:1539 @171527522). No product is
/// added, so nothing contracts.
inline fn sigmoidBackwardF32(x: f32, dy: f32) f32 {
    const s = 1.0 / (1.0 + stdlib.libm.expf(-x));
    return dy * s * (1.0 - s);
}

/// Ports `ggml_sigmoid_backward_f16` (vec.h:1544 @171527522).
inline fn sigmoidBackwardF16(x: ggml.impl.ggml_c.ggml_fp16_t, dy: ggml.impl.ggml_c.ggml_fp16_t) ggml.impl.ggml_c.ggml_fp16_t {
    const v = ggml.impl.fp16ToFp32(x);
    const s = 1.0 / (1.0 + stdlib.libm.expf(-v));
    return ggml.cpu.convert.cpuFp32ToFp16(ggml.impl.fp16ToFp32(dy) * s * (1.0 - s));
}

/// Ports `ggml_vec_sigmoid_backward_f32` (vec.h:1550 @171527522).
pub inline fn sigmoid_backward_f32(n: i64, dx: [*]f32, x: [*]const f32, dy: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) dx[i] = sigmoidBackwardF32(x[i], dy[i]);
}

/// Ports `ggml_vec_sigmoid_backward_f16` (vec.h:1556 @171527522).
pub inline fn sigmoid_backward_f16(n: i64, dx: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, dy: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) dx[i] = sigmoidBackwardF16(x[i], dy[i]);
}

// -----------------------------------------------------------------------------
// Gated linear units

/// Ports `ggml_vec_reglu_f32` (vec.h:1562 @171527522).
pub inline fn reglu_f32(n: i64, y: [*]f32, x: [*]const f32, g: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = if (x[i] > 0.0) x[i] * g[i] else 0.0;
}

/// Ports `ggml_vec_reglu_f16` (vec.h:1568 @171527522).
pub inline fn reglu_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, g: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const v = ggml.impl.fp16ToFp32(x[i]);
        y[i] = ggml.cpu.convert.cpuFp32ToFp16(if (v > 0.0) v * ggml.impl.fp16ToFp32(g[i]) else 0.0);
    }
}

/// Ports `ggml_vec_geglu_f32` (vec.h:1583 @171527522), the `GGML_GELU_FP16`
/// arm.
pub inline fn geglu_f32(n: i64, y: [*]f32, x: [*]const f32, g: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        if (x[i] <= -10.0) {
            y[i] = 0.0;
        } else if (x[i] >= 10.0) {
            y[i] = x[i] * g[i];
        } else {
            const t = ggml.cpu.convert.cpuFp32ToFp16(x[i]);
            y[i] = ggml.impl.fp16ToFp32(ggml.cpu.vec.ggml_table_gelu_f16[t]) * g[i];
        }
    }
}

/// Ports `ggml_vec_geglu_f16` (vec.h:1605 @171527522).
pub inline fn geglu_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, g: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const v = ggml.impl.fp16ToFp32(g[i]);
        y[i] = ggml.cpu.convert.cpuFp32ToFp16(ggml.impl.fp16ToFp32(ggml.cpu.vec.ggml_table_gelu_f16[x[i]]) * v);
    }
}

/// Ports `ggml_vec_swiglu_f16` (vec.h:1621 @171527522).
pub inline fn swiglu_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, g: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const xi = ggml.impl.fp16ToFp32(x[i]);
        const gi = ggml.impl.fp16ToFp32(g[i]);
        y[i] = ggml.cpu.convert.cpuFp32ToFp16((xi / (1.0 + stdlib.libm.expf(-xi))) * gi);
    }
}

/// Ports `ggml_vec_geglu_erf_f32` (vec.h:1637 @171527522).
pub inline fn geglu_erf_f32(n: i64, y: [*]f32, x: [*]const f32, g: [*]const f32) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const xi = x[i];
        y[i] = 0.5 * xi * (1.0 + stdlib.libm.erff(xi * sqrt_2_inv)) * g[i];
    }
}

/// Ports `ggml_vec_geglu_erf_f16` (vec.h:1644 @171527522).
pub inline fn geglu_erf_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, g: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const xi = ggml.impl.fp16ToFp32(x[i]);
        const gi = ggml.impl.fp16ToFp32(g[i]);
        y[i] = ggml.cpu.convert.cpuFp32ToFp16(0.5 * xi * (1.0 + stdlib.libm.erff(xi * sqrt_2_inv)) * gi);
    }
}

/// Ports `ggml_vec_geglu_quick_f16` (vec.h:1673 @171527522).
pub inline fn geglu_quick_f16(n: i64, y: [*]ggml.impl.ggml_c.ggml_fp16_t, x: [*]const ggml.impl.ggml_c.ggml_fp16_t, g: [*]const ggml.impl.ggml_c.ggml_fp16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const v = ggml.impl.fp16ToFp32(g[i]);
        y[i] = ggml.cpu.convert.cpuFp32ToFp16(ggml.impl.fp16ToFp32(ggml.cpu.vec.ggml_table_gelu_quick_f16[x[i]]) * v);
    }
}

// -----------------------------------------------------------------------------
// BF16 activations and gated linear units
//
// A scalar loop per op that widens each element, applies the
// `f32` function and narrows again. No table and no vector arm in the C.

/// Ports `GELU_COEF_A`, `GELU_QUICK_COEF` and `SQRT_2_OVER_PI`
/// (vec.h:992, 993, 994 @171527522), for the scalar functions below.
pub const gelu_coef_a: f32 = 0.044715;
pub const gelu_quick_coef: f32 = -1.702;
pub const sqrt_2_over_pi: f32 = 0.79788456080286535587989211986876;

/// Ports `ggml_gelu_f32` (vec.h:997 @171527522), with libm's `tanhf` as the
/// C calls it.
///
/// `1.0f + GELU_COEF_A*x*x` is contracted: the reference's BF16 gelu reads
/// `fmul s2, s0, s10` then `fmadd s0, s2, s0, s11` -- `(A*x)*x + 1` with one
/// rounding -- and its vectorised geglu `fmla.4s` the same product, read
/// from `llama.cpp.zmake`'s `ops.o`. BF16 output hides the last f32 bit, so
/// `ops-diff` cannot tell the two apart (an unfused injection passed 2^20
/// elements); the disassembly is the oracle. `convert.zig`'s gelu table is
/// filled from this too: unfused, one entry of the 65,536 is one f16 ULP
/// out, `-1.999` in, which only `ops-diff`'s hash of the whole table sees.
pub inline fn geluScalarF32(x: f32) f32 {
    return 0.5 * x * (1.0 + stdlib.libm.tanhf(sqrt_2_over_pi * x * @mulAdd(f32, gelu_coef_a * x, x, 1.0)));
}

/// Ports `ggml_gelu_quick_f32` (vec.h:1059 @171527522).
pub inline fn geluQuickScalarF32(x: f32) f32 {
    return x * (1.0 / (1.0 + stdlib.libm.expf(gelu_quick_coef * x)));
}

/// Ports `ggml_silu_f32` (vec.h:1090 @171527522).
pub inline fn siluScalarF32(x: f32) f32 {
    return x / (1.0 + stdlib.libm.expf(-x));
}

inline fn toF32(v: ggml.impl.ggml_c.ggml_bf16_t) f32 {
    return ggml.impl.bf16ToFp32(v.bits);
}

inline fn toBf16(v: f32) ggml.impl.ggml_c.ggml_bf16_t {
    return .{ .bits = ggml.impl.fp32ToBf16(v) };
}

/// Ports `ggml_vec_gelu_bf16` (vec.h:1008 @171527522).
pub inline fn gelu_bf16(n: i64, y: [*]ggml.impl.ggml_c.ggml_bf16_t, x: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = toBf16(geluScalarF32(toF32(x[i])));
}

/// Ports `ggml_vec_gelu_erf_bf16` (vec.h:1022 @171527522).
pub inline fn gelu_erf_bf16(n: i64, y: [*]ggml.impl.ggml_c.ggml_bf16_t, x: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const xi = toF32(x[i]);
        y[i] = toBf16(0.5 * xi * (1.0 + stdlib.libm.erff(xi * sqrt_2_inv)));
    }
}

/// Ports `ggml_vec_gelu_quick_bf16` (vec.h:1070 @171527522).
pub inline fn gelu_quick_bf16(n: i64, y: [*]ggml.impl.ggml_c.ggml_bf16_t, x: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = toBf16(geluQuickScalarF32(toF32(x[i])));
}

/// Ports `ggml_vec_silu_bf16` (vec.h:1510 @171527522).
pub inline fn silu_bf16(n: i64, y: [*]ggml.impl.ggml_c.ggml_bf16_t, x: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = toBf16(siluScalarF32(toF32(x[i])));
}

/// Ports `ggml_vec_reglu_bf16` (vec.h:1575 @171527522).
pub inline fn reglu_bf16(n: i64, y: [*]ggml.impl.ggml_c.ggml_bf16_t, x: [*]const ggml.impl.ggml_c.ggml_bf16_t, g: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const v = toF32(x[i]);
        y[i] = toBf16(if (v > 0.0) v * toF32(g[i]) else 0.0);
    }
}

/// Ports `ggml_vec_geglu_bf16` (vec.h:1613 @171527522).
pub inline fn geglu_bf16(n: i64, y: [*]ggml.impl.ggml_c.ggml_bf16_t, x: [*]const ggml.impl.ggml_c.ggml_bf16_t, g: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = toBf16(geluScalarF32(toF32(x[i])) * toF32(g[i]));
}

/// Ports `ggml_vec_swiglu_bf16` (vec.h:1629 @171527522).
pub inline fn swiglu_bf16(n: i64, y: [*]ggml.impl.ggml_c.ggml_bf16_t, x: [*]const ggml.impl.ggml_c.ggml_bf16_t, g: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const xi = toF32(x[i]);
        const gi = toF32(g[i]);
        y[i] = toBf16((xi / (1.0 + stdlib.libm.expf(-xi))) * gi);
    }
}

/// Ports `ggml_vec_geglu_erf_bf16` (vec.h:1652 @171527522).
pub inline fn geglu_erf_bf16(n: i64, y: [*]ggml.impl.ggml_c.ggml_bf16_t, x: [*]const ggml.impl.ggml_c.ggml_bf16_t, g: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) {
        const xi = toF32(x[i]);
        const gi = toF32(g[i]);
        y[i] = toBf16(0.5 * xi * (1.0 + stdlib.libm.erff(xi * sqrt_2_inv)) * gi);
    }
}

/// Ports `ggml_vec_geglu_quick_bf16` (vec.h:1681 @171527522).
pub inline fn geglu_quick_bf16(n: i64, y: [*]ggml.impl.ggml_c.ggml_bf16_t, x: [*]const ggml.impl.ggml_c.ggml_bf16_t, g: [*]const ggml.impl.ggml_c.ggml_bf16_t) void {
    var i: usize = 0;
    while (i < @as(usize, @intCast(n))) : (i += 1) y[i] = toBf16(geluQuickScalarF32(toF32(x[i])) * toF32(g[i]));
}

// -----------------------------------------------------------------------------
// The exported half of `vec.h`
//
// These have symbols — `cpu/vec.zig` ports them from `vec.cpp` — so the
// kernels call them across the C ABI exactly as the C++ does. Re-exported
// here so every `ops.cpp` kernel reaches all of `vec.h` through one import.

// -----------------------------------------------------------------------------
// Unit Tests
//
// These are `inline`, so nothing analyses a body until something calls it —
// `refAllDecls` alone does not. Every helper is called at least once below,
// which is what makes a type error in an unused one visible.

fn h(v: f32) ggml.impl.ggml_c.ggml_fp16_t {
    return ggml.impl.fp32ToFp16(v);
}

test {
    std.testing.refAllDecls(@This());
}

test "every f32 helper compiles and computes elementwise" {
    var x = [_]f32{ -2, -0.5, 0, 0.5, 2, 12, -12, 3 };
    var g = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var y: [8]f32 = undefined;
    const n: i64 = x.len;

    sub_f32(n, &y, &x, &g);
    try std.testing.expectEqual(@as(f32, -3), y[0]);
    mul_f32(n, &y, &x, &g);
    try std.testing.expectEqual(@as(f32, -2), y[0]);
    tanh_f32(n, &y, &x);
    leaky_relu_f32(n, &y, &x, 0.1);
    try std.testing.expectEqual(@as(f32, -0.2), y[0]);
    try std.testing.expectEqual(@as(f32, 2), y[4]);
    gelu_f32(n, &y, &x);
    try std.testing.expectEqual(@as(f32, 12), y[5]);
    try std.testing.expectEqual(@as(f32, 0), y[6]);
    gelu_erf_f32(n, &y, &x);
    ggml.cpu.vec.ggml_vec_gelu_quick_f32(@intCast(n), &y, &x);
    silu_backward_f32(n, &y, &x, &g);
    sigmoid_backward_f32(n, &y, &x, &g);
    reglu_f32(n, &y, &x, &g);
    try std.testing.expectEqual(@as(f32, 0), y[0]);
    try std.testing.expectEqual(@as(f32, 10), y[4]);
    geglu_f32(n, &y, &x, &g);
    try std.testing.expectEqual(@as(f32, 72), y[5]);
    geglu_erf_f32(n, &y, &x, &g);
    ggml.cpu.vec.ggml_vec_geglu_quick_f32(@intCast(n), &y, &x, &g);

    @memcpy(&y, &g);
    scale_f32(n, &y, 2);
    try std.testing.expectEqual(@as(f32, 16), y[7]);
    mad1_f32(n, &y, &x, 2, 1);
    try std.testing.expectEqual(@as(f32, -3), y[0]);

    var iy = [_]i32{ 0, 0 };
    cpy_i32(2, &iy, &[_]i32{ 4, 5 });
    try std.testing.expectEqual(@as(i32, 5), iy[1]);
}

test "every f16 helper compiles" {
    var x: [40]ggml.impl.ggml_c.ggml_fp16_t = undefined;
    var g: [40]ggml.impl.ggml_c.ggml_fp16_t = undefined;
    var y: [40]ggml.impl.ggml_c.ggml_fp16_t = undefined;
    for (0..40) |i| {
        x[i] = h(@as(f32, @floatFromInt(i)) * 0.25 - 4);
        g[i] = h(0.5);
    }
    const n: i64 = 40;

    set_f16(n, &y, h(1));
    gelu_f16(n, &y, &x);
    gelu_erf_f16(n, &y, &x);
    gelu_quick_f16(n, &y, &x);
    silu_f16(n, &y, &x);
    silu_backward_f16(n, &y, &x, &g);
    sigmoid_backward_f16(n, &y, &x, &g);
    reglu_f16(n, &y, &x, &g);
    geglu_f16(n, &y, &x, &g);
    swiglu_f16(n, &y, &x, &g);
    geglu_erf_f16(n, &y, &x, &g);
    geglu_quick_f16(n, &y, &x, &g);
}

test "mad_f32 fuses, in body and tail alike" {
    // 1 + 2^-12 squared needs 25 significand bits; only a fused multiply-add
    // keeps the 2^-24 term when the addend cancels the leading 1.
    const e: f32 = 1.0 + 0x1p-12;
    var x: [17]f32 = @splat(e);
    var y: [17]f32 = @splat(-(1.0 + 0x1p-11));
    mad_f32(17, &y, &x, e);
    for (y) |v| try std.testing.expectEqual(@as(f32, 0x1p-24), v);
}

test "mad_f16 and scale_f16 compute the first 32 in half precision" {
    // v = 1 + 0.75 * 2^-10. In f16 it rounds to 1 + 2^-10, and 3 times that
    // is a tie on the f16 grid that goes to even, 3 + 2^-8. In f32, 3v is
    // exact and narrows to 3 + 2^-9. So elements 0..31 and element 32 differ,
    // and that difference is the body/tail split.
    //
    // Without `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` there is no split: the
    // body computes in `f32` too, so element 31 is the tail's value.
    const v: f32 = 1.0 + 0x1.8p-11;
    const tail: f32 = 3.0 + 0x1p-9;
    const body: f32 = if (ggml.cpu.simd.F16.half_precision) 3.0 + 0x1p-8 else tail;

    var y: [33]ggml.impl.ggml_c.ggml_fp16_t = undefined;
    var x: [33]ggml.impl.ggml_c.ggml_fp16_t = undefined;
    for (0..33) |i| y[i] = h(3);
    scale_f16(33, &y, v);
    try std.testing.expectEqual(body, ggml.impl.fp16ToFp32(y[31]));
    try std.testing.expectEqual(tail, ggml.impl.fp16ToFp32(y[32]));

    for (0..33) |i| {
        y[i] = h(0);
        x[i] = h(3);
    }
    mad_f16(33, &y, &x, v);
    try std.testing.expectEqual(body, ggml.impl.fp16ToFp32(y[31]));
    try std.testing.expectEqual(tail, ggml.impl.fp16ToFp32(y[32]));
}

test "mad_f32_unroll folds 32 rows in order" {
    var rows: [mad_unroll][3]f32 = undefined;
    var vs: [mad_unroll]f32 = undefined;
    for (0..mad_unroll) |k| {
        rows[k] = .{ 1, 2, 3 };
        vs[k] = @floatFromInt(k);
    }
    var y = [_]f32{ 0, 0, 0 };
    mad_f32_unroll(3, @sizeOf([3]f32), @sizeOf(f32), &y, &rows[0], &vs);
    // sum k for k < 32 is 496.
    try std.testing.expectEqual([3]f32{ 496, 992, 1488 }, y);
}
