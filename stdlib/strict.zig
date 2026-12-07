//! How the clang that compiles the reference shapes a strict
//! `acc += a[i] * b[i]` loop for the CPU this binary targets, and the loop
//! as it emits it: which products it rounds and which it fuses.
//!
//! # Provenance
//!
//! **Not a port.** A property of the compiler that builds the reference,
//! which the C's plain loops inherit; measured from the reference's
//! disassembly, and each entry says where. Here rather than in ggml because
//! libmtmd's host code (the zonos3 resampler) inherits it too.

const std = @import("std");
const builtin = @import("builtin");

/// How clang's loop vectorizer shapes a strict `acc += a[i] * b[i]` loop for
/// the CPU this binary targets. Not a port of anything in the C: a property
/// of the compiler that builds the reference, which the C's arithmetic
/// inherits.
///
/// At `-ffp-contract=on` such a loop becomes a strict in-order reduction.
/// Whole vector groups have their products **rounded** (`fmul.4s`) and added
/// one lane at a time; only what is left over runs scalar and **fused**
/// (`fmadd`). Which elements fall in which part depends on the vector body's
/// width, and that is `VF × interleave`, where the interleave factor comes
/// from the target CPU's cost model -- so **the CPU model, not its feature
/// set, decides the reference's bits**.
pub const StrictLoop = struct {
    /// Products rounded per group: elements before the last `t % group` of a
    /// `t`-element loop are rounded, the rest fused. Also the fewest
    /// iterations that take the vector form at all. Null where the cost
    /// model never vectorizes such a loop, so every product is fused.
    group: ?usize,
    /// The vector body's footprint in bytes: a loaded array starting less
    /// than this far below the stored one sends the loop down the scalar,
    /// all-fused path.
    footprint: usize,
};

/// `StrictLoop` for this build's CPU model.
///
/// Measured from the reference `ops.o`'s LLVM IR and disassembly at `-O3`,
/// `ggml_compute_forward_ssm_scan` and `ssm_conv`:
///
/// - **Apple A14 and later** (`apple_a14`-`a19`, `apple_m1`-`m5`; LLVM's
///   interleave factor 4, its `max_interleave_factor_4` feature): a body of
///   four `fmul.4s`, 16 elements, entered at 16 iterations, then a vectorized
///   epilogue of one `fmul.4s` entered at 4. So groups of 4 are rounded,
///   `t % 4` fused, and nothing vectorizes below 4. Footprint 64 bytes.
/// - **`generic`** (Zig's `aarch64-linux` baseline; interleave 2): a body of
///   two `fmul.4s`, 8 elements, entered at 8, and **no** vectorized
///   epilogue. Groups of 8, `t % 8` fused. Footprint 32 bytes.
/// - **Apple A7 to A13** (`apple_a7`-`a13`; interleave 2, the feature
///   absent): `generic`'s shape exactly, measured on the `apple_a7` and
///   `apple_a12` references -- two `fmul.4s`, an 8-iteration guard, a
///   32-byte overlap guard. The CPU model is not what decides: LLVM gives
///   every Apple core the same cost model and only the A14 and later the
///   wider interleave. Keying this on an `apple_` prefix failed `ops-diff`
///   at `apple_a7` on `ssm_conv`, `ssm_scan` and `conv_3d`, which the
///   xcframework's device slices build for.
/// - **`oryon_1`** (Qualcomm Snapdragon X, the Windows arm64 laptop; LLVM's
///   `max_interleave_factor_4`): the A14 shape exactly, measured on the
///   `aarch64-windows-gnu` reference -- `ssm_conv`'s five `fmul.4s` (a body of
///   four and an epilogue of one) behind 16- and 4-iteration guards, and
///   `ssm_scan`'s 64-byte overlap guard.
/// - **`x86_64_v3`**: **never vectorized.** The reference's
///   `ggml_vec_dot_f32` tail is a scalar `vfmadd231ss` loop, `ssm_conv` has
///   no vector instruction at all, and `ssm_scan`'s only `vmulps` are its
///   `GGML_SIMD` body's -- the x86 cost model does not find an in-order
///   reduction worth it. Every product fused.
/// - **`x86_64_v4`**: the same, measured the same way on the v4 reference:
///   `ggml_vec_dot_f32`'s tail is scalar `vfmadd231ss`, `ssm_conv` has no
///   vector instruction, and `ssm_scan`'s eight `vmulps` are its `GGML_SIMD`
///   body's, on `zmm`. **`tigerlake`** likewise, measured on its reference.
///
/// Any other model is a compile error rather than a guess: these sites are
/// bit-exact or wrong: measure a new one from its reference's disassembly
/// and IR, then confirm with `make ops-diff`.
pub const strict_loop: StrictLoop = blk: {
    const model = builtin.cpu.model.name;
    if (builtin.cpu.arch == .aarch64 and std.mem.startsWith(u8, model, "apple_"))
        break :blk if (std.Target.aarch64.featureSetHas(builtin.cpu.features, .max_interleave_factor_4))
            .{ .group = 4, .footprint = 64 }
        else
            .{ .group = 8, .footprint = 32 };
    if (builtin.cpu.arch == .aarch64 and std.mem.eql(u8, model, "generic"))
        break :blk .{ .group = 8, .footprint = 32 };
    if (builtin.cpu.arch == .aarch64 and std.mem.eql(u8, model, "oryon_1"))
        break :blk .{ .group = 4, .footprint = 64 };
    if (builtin.cpu.arch == .x86_64 and (std.mem.eql(u8, model, "x86_64_v3") or std.mem.eql(u8, model, "x86_64_v4") or std.mem.eql(u8, model, "tigerlake")))
        break :blk .{ .group = null, .footprint = 0 };
    @compileError("the loop vectorizer's shape is not measured for CPU model '" ++ model ++ "'");
};

/// The loop `for (; i < n; ++i) sumf += x[i]*y[i];` **as the reference
/// compiler emits it**, which is not as it reads.
///
/// `sumf += x[i]*y[i]` is one expression, so at `-ffp-contract=on` clang
/// marks it `llvm.fmuladd` -- "fused or not, the backend's choice". The loop
/// vectorizer then turns the loop into a strict, in-order reduction: a group
/// of products per step with `fmul.4s`, **unfused**, added into `sumf` one
/// lane at a time with scalar `fadd` so the order is kept. Only what is left
/// after whole groups runs scalar, and that part is `fmadd`, **fused**.
///
/// So over `t` elements the first `t - t % strict_loop.group` are rounded
/// product then add, and the rest are fused. Measured, not read off the
/// source: the disassembly of the reference `vec.o` shows the split, and
/// this model matches the reference bit for bit at every `n` from 1 to 47,
/// 3,000 random rows each. Purely fused was 1 ULP out on the conv kernels'
/// two-element dot products; purely unfused was out at `n = 11`.
///
/// **Only for loops the compiler actually vectorizes**, which is a
/// cost-model decision, not something the source states. Each call site is
/// one that `make ops-diff` or the goldens showed needs it.
///
/// Parameters:
/// - `x`, `y`: the operands.
/// - `start`, `end`: the half-open range.
/// - `acc`: the running sum.
///
/// Return: the sum with the range folded in.
pub inline fn strictDot(x: [*]const f32, y: [*]const f32, start: usize, end: usize, acc: f32) f32 {
    var sumf = acc;
    const t = end - start;
    const group = strict_loop.group orelse t + 1;
    const split = start + (t - t % group);
    var k = start;
    while (k < split) : (k += 1) sumf += x[k] * y[k];
    while (k < end) : (k += 1) sumf = @mulAdd(f32, x[k], y[k], sumf);
    return sumf;
}

/// Whether the reference compiler runs the **vectorized** form of a plain C
/// loop that reduces `acc += a[i] * b[i]` while storing to `store[i]`.
///
/// It only takes that form when two runtime guards pass, read off the LLVM
/// IR of the same loop compiled by the same toolchain:
///
/// - at least `strict_loop.group` iterations -- four on an Apple A14 or
///   later, eight at `generic` and on earlier Apple cores -- else the scalar
///   loop runs throughout; and
/// - for every array the loop loads, `(store_row - load_row)` as an
///   **unsigned** byte difference is at least `strict_loop.footprint`. A
///   load that starts closer below the store could be overwritten before it
///   is read, so the loop falls back to scalar.
///
/// When it does vectorize, products are rounded in groups of
/// `strict_loop.group` and the remainder fused; `strictSplit` gives where
/// that changes.
///
/// The second guard is not academic. `ssm_scan` reads the previous state from
/// the buffer it is writing for every token after the first (`s0 = s`), so
/// the difference is zero and those tokens take the all-fused scalar loop
/// while the first one does not.
///
/// Parameters:
/// - `trip`: the loop's iteration count.
/// - `store`: the first address the loop stores to.
/// - `loads`: the first address of each array the loop loads.
///
/// Return: true when the vectorized form runs.
pub inline fn strictLoopVectorized(trip: i64, store: *const anyopaque, loads: []const *const anyopaque) bool {
    const group = strict_loop.group orelse return false;
    if (trip < group) return false;
    const st = @intFromPtr(store);
    for (loads) |l| {
        if (st -% @intFromPtr(l) < strict_loop.footprint) return false;
    }
    return true;
}

/// Where a vectorized strict loop of `trip` iterations starting at `start`
/// stops rounding and starts fusing: past whole groups of
/// `strict_loop.group`. See `strictLoopVectorized`.
pub inline fn strictSplit(start: i64, trip: i64) i64 {
    const group: i64 = strict_loop.group orelse return start;
    return start + trip - @rem(trip, group);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "strictSplit leaves the remainder of whole groups" {
    const g: i64 = strict_loop.group orelse return error.SkipZigTest;
    try std.testing.expectEqual(@as(i64, 5 + 2 * g), strictSplit(5, 2 * g + 1));
    try std.testing.expectEqual(@as(i64, 0), strictSplit(0, g - 1));
}
