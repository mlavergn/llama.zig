//! The CPU backend's SIMD layer: `simd-mappings.h`'s `GGML_F32_VEC` and
//! `GGML_F16_VEC` macros, and the reference compiler's loop vectorizer.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cpu/simd-mappings.h` at v1.1.0
//! (`171527522`): the `GGML_SIMD` block, each arm chosen at comptime on
//! `builtin.cpu` as the C's `#if` chooses it. Each declaration names the macro
//! it replaces and the line it is defined on.
//!
//! # Why this layer exists
//!
//! `vec.cpp`, `vec.h` and `ops.cpp` write their vector bodies once, against
//! these macros, and `simd-mappings.h` decides per target what a vector is,
//! how many make a step and how a step is reduced. The port does the same:
//! a kernel written against `F32` and `F16` is every arm's kernel, and a new
//! target is a new arm here rather than a new copy of each kernel.
//!
//! What a kernel must not do is reach past this layer for a constant: four
//! lanes, a step of 16 and the pairwise `vaddvq_f32` are NEON's answers, and
//! x86 gives different ones -- `GGML_F32_EPR` is 8 under AVX and 16 under
//! AVX-512, and the reduction ends in `_mm_hadd_ps`.
//!
//! # What is here
//!
//! - `F32` -- `GGML_F32_VEC`: `float32x4_t` on NEON.
//! - `F16` -- `GGML_F16_VEC`, which is **two different things** on NEON:
//!   `float16x8_t` computing in half precision with
//!   `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` (every Apple core), and
//!   `float32x4_t` over widened halves without it (`generic`, Zig's
//!   `aarch64-linux` baseline). `F16.half_precision` says which.
//! - How clang vectorizes a plain `acc += a[i] * b[i]` loop, which decides
//!   which of its products are rounded and which fused, is `stdlib.strict`:
//!   libmtmd needs it too.
//! - `neon` -- the ACLE intrinsics, for the arms the C writes in intrinsics
//!   directly rather than through these macros: `vec.h`'s `ggml_v_expf` and
//!   its callers, and `sgemm.cpp`'s `tinyBLAS`. Those are per-architecture
//!   code in the C too, and gain an x86 arm beside the NEON one.
//!
//! # Arms
//!
//! - **NEON** (`__ARM_NEON && __ARM_FEATURE_FMA && __ARM_FP16_FORMAT_IEEE`),
//!   with both of its `F16` variants. SVE's is not ported: no Apple core has
//!   SVE, and Zig's Linux baseline does not enable it.
//! - **AVX-512** (`__AVX512F__`) -- x86-64-v4, the second x86 level,
//!   with its `GGML_F32Cx16` fallback for `F16`. The `__AVX512FP16__` arm is
//!   a compile error: no CPU this project gates on has it.
//! - **AVX** with FMA and F16C -- x86-64-v3, the first x86 level. AVX
//!   without FMA, and SSE, are compile errors: no target this project builds
//!   needs them.
//!
//! Any other architecture is a compile error.

const std = @import("std");
const builtin = @import("builtin");

/// The NEON intrinsics, as Zig vector code; see `quants/arm/neon.zig`.
/// Only meaningful on `aarch64`, and only for code the C writes in NEON
/// intrinsics itself: kernels written against `GGML_F32_VEC` use `F32`.
pub const neon = @import("quants/arm/neon.zig");

/// `GGML_F32_VEC` and its operations, for this build's target.
pub const F32 = switch (builtin.cpu.arch) {
    .aarch64 => NeonF32,
    .x86_64 => x86Arm(Avx512F32, AvxF32),
    else => @compileError("no SIMD arm for " ++ @tagName(builtin.cpu.arch)),
};

/// `GGML_F16_VEC` and its operations, for this build's target.
pub const F16 = switch (builtin.cpu.arch) {
    .aarch64 => if (neon.has_fp16_va) NeonF16x8 else NeonF32Cx4,
    .x86_64 => x86Arm(Avx512F32Cx16, AvxF32Cx8),
    else => @compileError("no SIMD arm for " ++ @tagName(builtin.cpu.arch)),
};

/// `GGML_F16_DOT_VEC` and its operations (simd-mappings.h:1369 @171527522),
/// the arm without `__AVX512FP16__`: `GGML_F16_*` for a dot product that must
/// accumulate in `f32` on AVX512-FP16. Off that arm, which `x86Arm` refuses,
/// it is `F16` itself, so on every target this port builds the two are the
/// same type.
pub const F16Dot = F16;

/// Whether this build's x86 CPU has `feature`: the C's `__AVX2__` and
/// friends, which clang defines from the same feature set.
fn x86Has(comptime feature: std.Target.x86.Feature) bool {
    return builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, feature);
}

/// The x86 arm `simd-mappings.h` would take, in its order -- `__AVX512F__`
/// before `__AVX__`, which is before `__SSE3__` -- refusing the ones not
/// ported rather than falling through to a different one.
fn x86Arm(comptime Avx512: type, comptime Avx: type) type {
    if (x86Has(.avx512f)) {
        if (x86Has(.avx512fp16)) @compileError("the __AVX512FP16__ arm of simd-mappings.h is not ported");
        return Avx512;
    }
    if (!x86Has(.avx)) @compileError("the SSE arm of simd-mappings.h is not ported");
    if (!x86Has(.fma) or !x86Has(.f16c)) @compileError("the AVX arm is ported only with FMA and F16C (x86-64-v3)");
    return Avx;
}

/// The halving loops every `GGML_*_REDUCE` opens with: three passes, each
/// folding the upper half of the registers into the lower, so that `x[0]`
/// holds the sum. With four registers the third pass is empty.
inline fn halve(comptime V: type, comptime n: usize, x: *[n]V) void {
    inline for (.{ n >> 1, n >> 2, n >> 3 }) |offset| {
        inline for (0..offset) |i| x[i] = x[i] + x[offset + i];
    }
}

// -----------------------------------------------------------------------------
// NEON

/// `GGML_F32_VEC` on NEON: `GGML_F32x4`, `float32x4_t`.
const NeonF32 = struct {
    /// Ports `GGML_F32_STEP`, `GGML_F32_EPR` (simd-mappings.h:358, 359
    /// @171527522): four registers of four lanes per step.
    pub const step: usize = 16;
    pub const epr: usize = 4;

    /// Ports `GGML_F32_ARR` (simd-mappings.h:1346 @171527522).
    pub const arr: usize = step / epr;

    /// `GGML_F32x4`.
    pub const Vec = neon.f32x4;

    /// Ports `GGML_F32x4_ZERO` (simd-mappings.h:362 @171527522).
    pub const zero: Vec = @splat(0.0);

    /// Ports `GGML_F32x4_SET1` (simd-mappings.h:363 @171527522).
    pub inline fn set1(x: f32) Vec {
        return @splat(x);
    }

    /// Ports `GGML_F32x4_LOAD` (simd-mappings.h:364 @171527522).
    pub inline fn load(p: [*]const f32) Vec {
        return p[0..epr].*;
    }

    /// Ports `GGML_F32x4_STORE` (simd-mappings.h:365 @171527522).
    pub inline fn store(p: [*]f32, v: Vec) void {
        p[0..epr].* = v;
    }

    /// Ports `GGML_F32x4_FMA` (simd-mappings.h:366 @171527522): `a + b * cc`,
    /// fused -- `vfmaq_f32`.
    pub inline fn fma(a: Vec, b: Vec, cc: Vec) Vec {
        return neon.fma_f32(a, b, cc);
    }

    /// Ports `GGML_F32x4_ADD` (simd-mappings.h:367 @171527522).
    pub inline fn add(a: Vec, b: Vec) Vec {
        return a + b;
    }

    /// Ports `GGML_F32x4_MUL` (simd-mappings.h:368 @171527522).
    pub inline fn mul(a: Vec, b: Vec) Vec {
        return neon.mul_f32(a, b);
    }

    /// Ports `GGML_F32x4_REDUCE` (simd-mappings.h:370 @171527522): halve,
    /// halve, then one **pairwise** `vaddvq_f32`.
    ///
    /// The pairwise step is load-bearing. `neon.addvq_f32` reduces as
    /// `(l0+l1)+(l2+l3)`; `@reduce(.Add, ...)` is ordered and differs on
    /// 23.5% of random lane vectors.
    ///
    /// The C widens the result to `ggml_float` and every caller narrows it
    /// straight back to `float`, which is lossless, so the round trip is
    /// left out. `x` is overwritten, as the macro overwrites it.
    pub inline fn reduce(x: *[arr]Vec) f32 {
        halve(Vec, arr, x);
        return neon.addvq_f32(x[0]);
    }
};

/// `GGML_F16_VEC` on NEON with `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC`:
/// `GGML_F16x8`, `float16x8_t`, and the arithmetic **is** half precision.
const NeonF16x8 = struct {
    /// Ports `GGML_F16_STEP`, `GGML_F16_EPR` (simd-mappings.h:400, 401
    /// @171527522), the `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` arm.
    pub const step: usize = 32;
    pub const epr: usize = 8;

    /// Ports `GGML_F16_ARR` (simd-mappings.h:1347 @171527522).
    pub const arr: usize = step / epr;

    /// Whether `Vec`'s arithmetic rounds to half precision. True here; see
    /// `NeonF32Cx4` for the arm where it does not.
    pub const half_precision = true;

    /// `GGML_F16x8`.
    pub const Vec = neon.f16x8;

    /// Ports `GGML_F16x8_ZERO` (simd-mappings.h:404 @171527522).
    pub const zero: Vec = @splat(0.0);

    /// Ports `GGML_F16x8_LOAD` (simd-mappings.h:406 @171527522).
    ///
    /// `ggml_fp16_t` is a `u16` after the import, so the eight lanes are
    /// reinterpreted rather than converted -- a load, as `vld1q_f16` is, not
    /// a widening.
    pub inline fn load(p: [*]const u16) Vec {
        return @bitCast(@as(@Vector(epr, u16), p[0..epr].*));
    }

    /// Ports `GGML_F16x8_FMA` (simd-mappings.h:408 @171527522): `a + b * cc`
    /// in half precision, fused -- `vfmaq_f16`.
    pub inline fn fma(a: Vec, b: Vec, cc: Vec) Vec {
        return neon.fma_f16(a, b, cc);
    }

    /// Ports `GGML_F16x8_ADD` (simd-mappings.h:409 @171527522).
    pub inline fn add(a: Vec, b: Vec) Vec {
        return neon.add_f16(a, b);
    }

    /// Ports `GGML_F16x8_REDUCE` (simd-mappings.h:411 @171527522): halve,
    /// halve **in half precision**, then widen both halves of `x[0]` to
    /// `f32x4`, add, and one pairwise `vaddvq_f32`.
    pub inline fn reduce(x: *[arr]Vec) f32 {
        halve(Vec, arr, x);
        const t0 = neon.cvt_f32_f16_half(x[0], false);
        const t1 = neon.cvt_f32_f16_half(x[0], true);
        return neon.addvq_f32(t0 + t1);
    }
};

/// `GGML_F16_VEC` on NEON without `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC`:
/// `GGML_F32Cx4`, a `float32x4_t` over four widened halves, so the
/// arithmetic is `f32`'s.
const NeonF32Cx4 = struct {
    /// Ports `GGML_F16_STEP`, `GGML_F16_EPR` (simd-mappings.h:443, 444
    /// @171527522), the arm without `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC`.
    pub const step: usize = 16;
    pub const epr: usize = 4;

    /// Ports `GGML_F16_ARR` (simd-mappings.h:1347 @171527522).
    pub const arr: usize = step / epr;

    /// Whether `Vec`'s arithmetic rounds to half precision. False: each load
    /// widens exactly, `f32` computes, and a store narrows once -- which is
    /// what the C's scalar `f16` tails do, so a kernel's body and tail agree
    /// element for element here.
    pub const half_precision = false;

    /// `GGML_F32Cx4`.
    pub const Vec = neon.f32x4;

    /// Ports `GGML_F32Cx4_ZERO` (simd-mappings.h:447 @171527522).
    pub const zero: Vec = @splat(0.0);

    /// Ports `GGML_F32Cx4_LOAD` (simd-mappings.h:449 @171527522): `vld1_f16`
    /// then `vcvt_f32_f16`, an exact widening.
    pub inline fn load(p: [*]const u16) Vec {
        return neon.cvt_f32_f16(neon.load_f16x4(p));
    }

    /// Ports `GGML_F32Cx4_FMA` (simd-mappings.h:451 @171527522): `a + b * cc`
    /// in `f32`, fused -- `vfmaq_f32`.
    pub inline fn fma(a: Vec, b: Vec, cc: Vec) Vec {
        return neon.fma_f32(a, b, cc);
    }

    /// Ports `GGML_F32Cx4_ADD` (simd-mappings.h:452 @171527522).
    pub inline fn add(a: Vec, b: Vec) Vec {
        return a + b;
    }

    /// Ports `GGML_F32Cx4_REDUCE` (simd-mappings.h:454 @171527522), which is
    /// `GGML_F32x4_REDUCE`.
    pub inline fn reduce(x: *[arr]Vec) f32 {
        return NeonF32.reduce(x);
    }
};

// -----------------------------------------------------------------------------
// AVX

/// `GGML_F32_VEC` on AVX: `GGML_F32x8`, `__m256`.
const AvxF32 = struct {
    /// Ports `GGML_F32_STEP`, `GGML_F32_EPR` (simd-mappings.h:608, 609
    /// @171527522): four registers of eight lanes per step.
    pub const step: usize = 32;
    pub const epr: usize = 8;

    /// Ports `GGML_F32_ARR` (simd-mappings.h:1346 @171527522).
    pub const arr: usize = step / epr;

    /// `GGML_F32x8`.
    pub const Vec = @Vector(epr, f32);

    /// Ports `GGML_F32x8_ZERO` (simd-mappings.h:612 @171527522).
    pub const zero: Vec = @splat(0.0);

    /// Ports `GGML_F32x8_SET1` (simd-mappings.h:613 @171527522).
    pub inline fn set1(x: f32) Vec {
        return @splat(x);
    }

    /// Ports `GGML_F32x8_LOAD` (simd-mappings.h:614 @171527522).
    pub inline fn load(p: [*]const f32) Vec {
        return p[0..epr].*;
    }

    /// Ports `GGML_F32x8_STORE` (simd-mappings.h:615 @171527522).
    pub inline fn store(p: [*]f32, v: Vec) void {
        p[0..epr].* = v;
    }

    /// Ports `GGML_F32x8_FMA` (simd-mappings.h:617 @171527522), the
    /// `__FMA__` arm: `_mm256_fmadd_ps(b, c, a)`, so `a + b * c`, fused.
    pub inline fn fma(a: Vec, b: Vec, cc: Vec) Vec {
        return @mulAdd(Vec, b, cc, a);
    }

    /// Ports `GGML_F32x8_ADD` (simd-mappings.h:621 @171527522).
    pub inline fn add(a: Vec, b: Vec) Vec {
        return a + b;
    }

    /// Ports `GGML_F32x8_MUL` (simd-mappings.h:622 @171527522).
    pub inline fn mul(a: Vec, b: Vec) Vec {
        return a * b;
    }

    /// Ports `GGML_F32x8_REDUCE` (simd-mappings.h:623 @171527522): halve,
    /// halve, then fold the upper 128 bits onto the lower and two
    /// `_mm_hadd_ps`.
    ///
    /// The two horizontal adds are pairwise, like NEON's `vaddvq_f32`: the
    /// first gives `(l0+l1, l2+l3, …)`, the second their sum, so the result
    /// is `(l0+l1)+(l2+l3)` of the folded four lanes. Measured on the
    /// x86-64-v3 reference's `ggml_vec_dot_f32`: `vextractf128`, `vaddps`,
    /// `vhaddps`, `vhaddps`.
    pub inline fn reduce(x: *[arr]Vec) f32 {
        halve(Vec, arr, x);
        const lo: @Vector(4, f32) = .{ x[0][0], x[0][1], x[0][2], x[0][3] };
        const hi: @Vector(4, f32) = .{ x[0][4], x[0][5], x[0][6], x[0][7] };
        const t0 = lo + hi;
        return (t0[0] + t0[1]) + (t0[2] + t0[3]);
    }
};

// `.x86_64_sysv` for the reason `cpu/convert.zig` gives: Windows x64 would
// otherwise pass the vector by reference.
extern fn @"llvm.x86.vcvtps2ph.256"(@Vector(8, f32), i32) callconv(.{ .x86_64_sysv = .{} }) @Vector(8, i16);

/// `GGML_F16_VEC` on AVX: `GGML_F32Cx8`, a `__m256` over eight halves widened
/// with F16C, so the arithmetic is `f32`'s -- AVX has no half-precision
/// arithmetic.
const AvxF32Cx8 = struct {
    /// Ports `GGML_F16_STEP`, `GGML_F16_EPR` (simd-mappings.h:656, 657
    /// @171527522).
    pub const step: usize = 32;
    pub const epr: usize = 8;

    /// Ports `GGML_F16_ARR` (simd-mappings.h:1347 @171527522).
    pub const arr: usize = step / epr;

    /// Whether `Vec`'s arithmetic rounds to half precision. False, as for
    /// NEON's `GGML_F32Cx4`: a kernel's body and its scalar `f16` tail agree
    /// element for element.
    pub const half_precision = false;

    /// `GGML_F32Cx8`.
    pub const Vec = @Vector(epr, f32);

    /// Ports `GGML_F32Cx8_ZERO` (simd-mappings.h:662 @171527522).
    pub const zero: Vec = @splat(0.0);

    /// Ports `GGML_F32Cx8_SET1` (simd-mappings.h:663 @171527522).
    pub inline fn set1(x: f32) Vec {
        return @splat(x);
    }

    /// Ports `GGML_F32Cx8_LOAD` (simd-mappings.h:667 @171527522), the
    /// `__F16C__` arm: `_mm256_cvtph_ps`, an exact widening.
    pub inline fn load(p: [*]const u16) Vec {
        const h: @Vector(epr, f16) = @bitCast(@as(@Vector(epr, u16), p[0..epr].*));
        return @floatCast(h);
    }

    /// Ports `GGML_F32Cx8_STORE` (simd-mappings.h:668 @171527522), the
    /// `__F16C__` arm: `_mm256_cvtps_ph(y, 0)`, through LLVM's own intrinsic.
    ///
    /// **Not** `@floatCast`. The instruction rounds to nearest-even exactly
    /// as the software narrowing does, but keeps a NaN's payload, which
    /// ggml's software routine does not; a Zig cast leaves NaN payloads
    /// unspecified. So the vector body and the scalar tail of a C kernel can
    /// disagree on a NaN, and the port has to take the same one each does.
    pub inline fn store(p: [*]u16, v: Vec) void {
        p[0..epr].* = @bitCast(@"llvm.x86.vcvtps2ph.256"(v, 0));
    }

    /// Ports `GGML_F32Cx8_FMA` (simd-mappings.h:691 @171527522), which is
    /// `GGML_F32x8_FMA`.
    pub inline fn fma(a: Vec, b: Vec, cc: Vec) Vec {
        return AvxF32.fma(a, b, cc);
    }

    /// Ports `GGML_F32Cx8_ADD` (simd-mappings.h:692 @171527522).
    pub inline fn add(a: Vec, b: Vec) Vec {
        return a + b;
    }

    /// Ports `GGML_F32Cx8_MUL` (simd-mappings.h:693 @171527522).
    pub inline fn mul(a: Vec, b: Vec) Vec {
        return a * b;
    }

    /// Ports `GGML_F32Cx8_REDUCE` (simd-mappings.h:694 @171527522), which is
    /// `GGML_F32x8_REDUCE`.
    pub inline fn reduce(x: *[arr]Vec) f32 {
        return AvxF32.reduce(x);
    }
};

// -----------------------------------------------------------------------------
// AVX-512

/// The tree `_mm512_reduce_add_ps` reduces in. clang lowers it to a
/// reassociable `llvm.vector.reduce.fadd`, whose order is the backend's;
/// measured on the x86-64-v4 reference at `-O2`: fold the upper 256 bits onto
/// the lower, then the upper 128, then `vshufpd` (lanes 2 and 3 onto 0 and 1),
/// then `vmovshdup` (lane 1 onto 0).
pub inline fn reduceAdd512(v: @Vector(16, f32)) f32 {
    var t8: @Vector(8, f32) = undefined;
    inline for (0..8) |i| t8[i] = v[i] + v[i + 8];
    var t4: @Vector(4, f32) = undefined;
    inline for (0..4) |i| t4[i] = t8[i] + t8[i + 4];
    const t2: @Vector(2, f32) = .{ t4[0] + t4[2], t4[1] + t4[3] };
    return t2[0] + t2[1];
}

// `.x86_64_sysv` for the reason `cpu/convert.zig` gives. This is the
// intrinsic `_mm512_cvtps_ph` compiles to: the masked form, unmasked.
extern fn @"llvm.x86.avx512.mask.vcvtps2ph.512"(@Vector(16, f32), i32, @Vector(16, i16), u16) callconv(.{ .x86_64_sysv = .{} }) @Vector(16, i16);

/// `GGML_F32_VEC` on AVX-512: `GGML_F32x16`, `__m512`.
const Avx512F32 = struct {
    /// Ports `GGML_F32_STEP`, `GGML_F32_EPR` (simd-mappings.h:473, 474
    /// @171527522): four registers of sixteen lanes per step.
    pub const step: usize = 64;
    pub const epr: usize = 16;

    /// Ports `GGML_F32_ARR` (simd-mappings.h:1346 @171527522).
    pub const arr: usize = step / epr;

    /// `GGML_F32x16`.
    pub const Vec = @Vector(epr, f32);

    /// Ports `GGML_F32x16_ZERO` (simd-mappings.h:477 @171527522).
    pub const zero: Vec = @splat(0.0);

    /// Ports `GGML_F32x16_SET1` (simd-mappings.h:478 @171527522).
    pub inline fn set1(x: f32) Vec {
        return @splat(x);
    }

    /// Ports `GGML_F32x16_LOAD` (simd-mappings.h:479 @171527522).
    pub inline fn load(p: [*]const f32) Vec {
        return p[0..epr].*;
    }

    /// Ports `GGML_F32x16_STORE` (simd-mappings.h:480 @171527522).
    pub inline fn store(p: [*]f32, v: Vec) void {
        p[0..epr].* = v;
    }

    /// Ports `GGML_F32x16_FMA` (simd-mappings.h:482 @171527522):
    /// `_mm512_fmadd_ps(b, c, a)`, so `a + b * c`, fused.
    pub inline fn fma(a: Vec, b: Vec, cc: Vec) Vec {
        return @mulAdd(Vec, b, cc, a);
    }

    /// Ports `GGML_F32x16_ADD` (simd-mappings.h:483 @171527522).
    pub inline fn add(a: Vec, b: Vec) Vec {
        return a + b;
    }

    /// Ports `GGML_F32x16_MUL` (simd-mappings.h:484 @171527522).
    pub inline fn mul(a: Vec, b: Vec) Vec {
        return a * b;
    }

    /// Ports `GGML_F32x16_REDUCE` (simd-mappings.h:485 @171527522): halve,
    /// halve, then `_mm512_reduce_add_ps`, in `reduceAdd512`'s tree.
    pub inline fn reduce(x: *[arr]Vec) f32 {
        halve(Vec, arr, x);
        return reduceAdd512(x[0]);
    }
};

/// `GGML_F16_VEC` on AVX-512 without `__AVX512FP16__`: `GGML_F32Cx16`, a
/// `__m512` over sixteen widened halves, so the arithmetic is `f32`'s.
const Avx512F32Cx16 = struct {
    /// Ports `GGML_F16_STEP`, `GGML_F16_EPR` (simd-mappings.h:558, 559
    /// @171527522), the arm without `__AVX512FP16__`.
    pub const step: usize = 64;
    pub const epr: usize = 16;

    /// Ports `GGML_F16_ARR` (simd-mappings.h:1347 @171527522).
    pub const arr: usize = step / epr;

    /// Whether `Vec`'s arithmetic rounds to half precision. False, as for
    /// AVX's `GGML_F32Cx8`.
    pub const half_precision = false;

    /// `GGML_F32Cx16`.
    pub const Vec = @Vector(epr, f32);

    /// Ports `GGML_F32Cx16_ZERO` (simd-mappings.h:562 @171527522).
    pub const zero: Vec = @splat(0.0);

    /// Ports `GGML_F32Cx16_SET1` (simd-mappings.h:563 @171527522).
    pub inline fn set1(x: f32) Vec {
        return @splat(x);
    }

    /// Ports `GGML_F32Cx16_LOAD` (simd-mappings.h:567 @171527522):
    /// `_mm512_cvtph_ps`, an exact widening -- an `fpext` in the
    /// reference's IR.
    pub inline fn load(p: [*]const u16) Vec {
        const h: @Vector(epr, f16) = @bitCast(@as(@Vector(epr, u16), p[0..epr].*));
        return @floatCast(h);
    }

    /// Ports `GGML_F32Cx16_STORE` (simd-mappings.h:568 @171527522):
    /// `_mm512_cvtps_ph(y, 0)`, through LLVM's own intrinsic, for the NaN
    /// payloads `AvxF32Cx8.store` explains.
    pub inline fn store(p: [*]u16, v: Vec) void {
        p[0..epr].* = @bitCast(@"llvm.x86.avx512.mask.vcvtps2ph.512"(v, 0, @splat(0), 0xffff));
    }

    /// Ports `GGML_F32Cx16_FMA` (simd-mappings.h:570 @171527522).
    pub inline fn fma(a: Vec, b: Vec, cc: Vec) Vec {
        return Avx512F32.fma(a, b, cc);
    }

    /// Ports `GGML_F32Cx16_ADD` (simd-mappings.h:571 @171527522).
    pub inline fn add(a: Vec, b: Vec) Vec {
        return a + b;
    }

    /// Ports `GGML_F32Cx16_MUL` (simd-mappings.h:572 @171527522).
    pub inline fn mul(a: Vec, b: Vec) Vec {
        return a * b;
    }

    /// Ports `GGML_F32Cx16_REDUCE` (simd-mappings.h:573 @171527522), which
    /// halves over `GGML_F32_ARR` -- the same count here -- and ends in
    /// `_mm512_reduce_add_ps`.
    pub inline fn reduce(x: *[arr]Vec) f32 {
        return Avx512F32.reduce(x);
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the F32 reduce halves, then adds pairwise" {
    // The NEON arm's four lanes; x86's reduce is another tree over 8 or 16.
    if (comptime builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    // Pairwise: (1e8 + 1) + (-1e8 + 1); each inner sum rounds back to +-1e8,
    // so the result is 0. An ordered sum would give ((1e8 + 1) - 1e8) + 1 = 1.
    var x: [F32.arr]F32.Vec = @splat(F32.zero);
    x[0] = .{ 1e8, 1, -1e8, 1 };
    try std.testing.expectEqual(@as(f32, 0), F32.reduce(&x));

    // The halving order: x[0] + x[2] and x[1] + x[3] first. With the
    // registers below, (x0 + x2) + (x1 + x3) is exact in every lane while
    // the ordered fold ((x0 + x1) + x2) + x3 loses the ones.
    x = .{ @splat(1e8), @splat(1), @splat(-1e8), @splat(1) };
    try std.testing.expectEqual(@as(f32, 8), F32.reduce(&x));
}

test "F16 loads the halves it is given, whichever arm" {
    // Sixteen, so AVX-512's 16-lane load stays in bounds; a narrower one reads the first `epr`.
    const h = [_]u16{
        0x3c00, 0x4000, 0x4200, 0x4400, 0x3c00, 0x4000, 0x4200, 0x4400,
        0x3c00, 0x4000, 0x4200, 0x4400, 0x3c00, 0x4000, 0x4200, 0x4400,
    };
    var x: [F16.arr]F16.Vec = @splat(F16.zero);
    x[0] = F16.load(&h);
    // 1 + 2 + 3 + 4, once per load: exact in either precision.
    try std.testing.expectEqual(@as(f32, @floatFromInt(10 * (F16.epr / 4))), F16.reduce(&x));
}
