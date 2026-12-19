//! Quantizing a row of floats into one of ggml's block formats.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml.c` (v1.1.1, `1579b0254`), lines
//! 7911-8030. Each function names the C function it replaces and the line it
//! began at.
//!
//! # This file dispatches; it does not quantize
//!
//! The arithmetic lives in `ggml-quants.c`, ported in `quants/`. What is
//! here is the entry point: validate, make
//! sure any lookup tables the format needs are built, pick the routine, and
//! check the result came out the expected size.
//!
//! # The i-quants need a table built first
//!
//! `IQ2_XXS` and its relatives index into a shared codebook that is computed
//! once and cached in a process-global. `ggml_quantize_init` builds it and
//! `ggml_quantize_free` releases it, both under ggml's critical section
//! because a caller may quantize from several threads. Every path into a
//! quantize call goes through `ggml_quantize_init` first -- it is idempotent,
//! so the cost of being wrong about whether it has run is nothing.

const std = @import("std");
const mod = @import("module.zig");

/// Every `quantize_*` routine in `ggml-quants.c` has this shape.
const QuantizeFn = *const fn (
    src: [*c]const f32,
    dst: ?*anyopaque,
    nrows: i64,
    n_per_row: i64,
    imatrix: [*c]const f32,
) callconv(.c) usize;

/// The `switch` in `ggml_quantize_chunk` (ggml.c:8322 @1579b0254), as a table:
/// each type, the routine's C name and the routine, which `lib.zig` exports
/// under that name.
///
/// The C spells out one `case` per type, each an identical call differing only
/// in the routine's name. Listing the pairs instead keeps the mapping readable
/// and lets the lookup below be generated, which is the same treatment
/// `types.zig` gives the traits table.
///
/// `F16`, `BF16`, and `F32` are absent: they are not block formats and the C
/// handles them with three special cases, reproduced in `ggml_quantize_chunk`.
pub const quantizers = .{
    .{ mod.types.GGML_TYPE_Q1_0, "quantize_q1_0", &mod.quants.chunks.quantize_q1_0 },
    .{ mod.types.GGML_TYPE_Q2_0, "quantize_q2_0", &mod.quants.chunks.quantize_q2_0 },
    .{ mod.types.GGML_TYPE_Q4_0, "quantize_q4_0", &mod.quants.chunks.implChunk(mod.quants.blocks.Q4_0, mod.quants.blocks.QK4_0, mod.quants.legacy.quantize_row_q4_0_ref, mod.quants.chunks.q4_0Impl) },
    .{ mod.types.GGML_TYPE_Q4_1, "quantize_q4_1", &mod.quants.chunks.implChunk(mod.quants.blocks.Q4_1, mod.quants.blocks.QK4_1, mod.quants.legacy.quantize_row_q4_1_ref, mod.quants.chunks.q4_1Impl) },
    .{ mod.types.GGML_TYPE_Q5_0, "quantize_q5_0", &mod.quants.chunks.implChunk(mod.quants.blocks.Q5_0, mod.quants.blocks.QK5_0, mod.quants.legacy.quantize_row_q5_0_ref, mod.quants.chunks.q5_0Impl) },
    .{ mod.types.GGML_TYPE_Q5_1, "quantize_q5_1", &mod.quants.chunks.implChunk(mod.quants.blocks.Q5_1, mod.quants.blocks.QK5_1, mod.quants.legacy.quantize_row_q5_1_ref, mod.quants.chunks.q5_1Impl) },
    .{ mod.types.GGML_TYPE_Q8_0, "quantize_q8_0", &mod.quants.chunks.forwardingChunk(mod.quants.blocks.Q8_0, mod.quants.blocks.QK8_0, mod.quants.legacy.quantize_row_q8_0_ref) },
    .{ mod.types.GGML_TYPE_MXFP4, "quantize_mxfp4", &mod.quants.chunks.forwardingChunk(mod.quants.blocks.MXFP4, mod.quants.blocks.QK_MXFP4, mod.quants.legacy.quantize_row_mxfp4_ref) },
    .{ mod.types.GGML_TYPE_NVFP4, "quantize_nvfp4", &mod.quants.chunks.forwardingChunk(mod.quants.blocks.NVFP4, mod.quants.blocks.QK_NVFP4, mod.quants.legacy.quantize_row_nvfp4_ref) },
    .{ mod.types.GGML_TYPE_F8_E4M3, "quantize_f8_e4m3", &mod.quants.chunks.forwardingChunk(mod.types.ggml_fp8_e4m3_t, 1, mod.quants.legacy.quantize_row_f8_e4m3_ref) },
    .{ mod.types.GGML_TYPE_Q2_K, "quantize_q2_K", &mod.quants.chunks.implChunk(mod.quants.blocks.Q2_K, mod.quants.blocks.QK_K, mod.quants.k.quantize_row_q2_K_ref, mod.quants.chunks.q2_KImpl) },
    .{ mod.types.GGML_TYPE_Q3_K, "quantize_q3_K", &mod.quants.chunks.implChunk(mod.quants.blocks.Q3_K, mod.quants.blocks.QK_K, mod.quants.k.quantize_row_q3_K_ref, mod.quants.chunks.q3_KImpl) },
    .{ mod.types.GGML_TYPE_Q4_K, "quantize_q4_K", &mod.quants.chunks.implChunk(mod.quants.blocks.Q4_K, mod.quants.blocks.QK_K, mod.quants.k.quantize_row_q4_K_ref, mod.quants.chunks.q4_KImpl) },
    .{ mod.types.GGML_TYPE_Q5_K, "quantize_q5_K", &mod.quants.chunks.implChunk(mod.quants.blocks.Q5_K, mod.quants.blocks.QK_K, mod.quants.k.quantize_row_q5_K_ref, mod.quants.chunks.q5_KImpl) },
    .{ mod.types.GGML_TYPE_Q6_K, "quantize_q6_K", &mod.quants.chunks.implChunk(mod.quants.blocks.Q6_K, mod.quants.blocks.QK_K, mod.quants.k.quantize_row_q6_K_ref, mod.quants.chunks.q6_KImpl) },
    .{ mod.types.GGML_TYPE_TQ1_0, "quantize_tq1_0", &mod.quants.chunks.forwardingChunk(mod.quants.blocks.TQ1_0, mod.quants.blocks.QK_K, mod.quants.ternary.quantize_row_tq1_0_ref) },
    .{ mod.types.GGML_TYPE_TQ2_0, "quantize_tq2_0", &mod.quants.chunks.forwardingChunk(mod.quants.blocks.TQ2_0, mod.quants.blocks.QK_K, mod.quants.ternary.quantize_row_tq2_0_ref) },
    .{ mod.types.GGML_TYPE_IQ2_XXS, "quantize_iq2_xxs", &mod.quants.iq2.quantize_iq2_xxs },
    .{ mod.types.GGML_TYPE_IQ2_XS, "quantize_iq2_xs", &mod.quants.iq2.quantize_iq2_xs },
    .{ mod.types.GGML_TYPE_IQ3_XXS, "quantize_iq3_xxs", &mod.quants.iq3.quantize_iq3_xxs },
    .{ mod.types.GGML_TYPE_IQ3_S, "quantize_iq3_s", &mod.quants.iq3.quantize_iq3_s },
    .{ mod.types.GGML_TYPE_IQ2_S, "quantize_iq2_s", &mod.quants.iq2.quantize_iq2_s },
    .{ mod.types.GGML_TYPE_IQ1_S, "quantize_iq1_s", &mod.quants.iq1.quantize_iq1_s },
    .{ mod.types.GGML_TYPE_IQ1_M, "quantize_iq1_m", &mod.quants.iq1.quantize_iq1_m },
    .{ mod.types.GGML_TYPE_IQ4_NL, "quantize_iq4_nl", &mod.quants.iq4.quantize_iq4_nl },
    .{ mod.types.GGML_TYPE_IQ4_XS, "quantize_iq4_xs", &mod.quants.iq4.quantize_iq4_xs },
};

/// Return: the routine for `t`, or null when `t` is not a block format.
fn quantizerFor(t: mod.types.ggml_type) ?QuantizeFn {
    inline for (quantizers) |entry| {
        if (t == entry[0]) return entry[2];
    }
    return null;
}

/// Ports `ggml_quantize_init` (ggml.c:8282 @1579b0254).
///
/// Builds the shared codebook the i-quants index into. Idempotent, and a
/// no-op for every other format.
pub fn ggml_quantize_init(t: mod.types.ggml_type) callconv(.c) void {
    mod.threading.ggml_critical_section_start();

    switch (t) {
        mod.types.GGML_TYPE_IQ2_XXS,
        mod.types.GGML_TYPE_IQ2_XS,
        mod.types.GGML_TYPE_IQ2_S,
        mod.types.GGML_TYPE_IQ1_S,
        mod.types.GGML_TYPE_IQ1_M,
        => mod.quants.codebook.iq2xs_init_impl(t),
        mod.types.GGML_TYPE_IQ3_XXS => mod.quants.codebook.iq3xs_init_impl(256),
        mod.types.GGML_TYPE_IQ3_S => mod.quants.codebook.iq3xs_init_impl(512),
        else => {}, // nothing
    }

    mod.threading.ggml_critical_section_end();
}

/// Ports `ggml_quantize_free` (ggml.c:8300 @1579b0254).
///
/// Releases every codebook unconditionally rather than tracking which were
/// built; the free routines tolerate a table that was never allocated.
pub fn ggml_quantize_free() callconv(.c) void {
    mod.threading.ggml_critical_section_start();

    mod.quants.codebook.iq2xs_free_impl(mod.types.GGML_TYPE_IQ2_XXS);
    mod.quants.codebook.iq2xs_free_impl(mod.types.GGML_TYPE_IQ2_XS);
    mod.quants.codebook.iq2xs_free_impl(mod.types.GGML_TYPE_IQ2_S);
    mod.quants.codebook.iq2xs_free_impl(mod.types.GGML_TYPE_IQ1_S);
    mod.quants.codebook.iq2xs_free_impl(mod.types.GGML_TYPE_IQ1_M);
    mod.quants.codebook.iq3xs_free_impl(256);
    mod.quants.codebook.iq3xs_free_impl(512);

    mod.threading.ggml_critical_section_end();
}

/// Ports `ggml_quantize_requires_imatrix` (ggml.c:8314 @1579b0254).
///
/// Note `IQ1_M` is absent: the C lists it commented out, and leaving it out is
/// deliberate rather than an oversight, so it is left out here too.
pub fn ggml_quantize_requires_imatrix(t: mod.types.ggml_type) callconv(.c) bool {
    return t == mod.types.GGML_TYPE_IQ2_XXS or
        t == mod.types.GGML_TYPE_IQ2_XS or
        t == mod.types.GGML_TYPE_IQ1_S;
}

/// Ports `ggml_quantize_chunk` (ggml.c:8322 @1579b0254).
///
/// Quantizes `nrows` rows starting at element `start`, which must fall on both
/// a block boundary and a row boundary.
///
/// Parameters:
/// - `t`: destination format.
/// - `src`: source floats, indexed from `start`.
/// - `dst`: destination, written from row `start / n_per_row` onward.
/// - `start`: first element to convert.
/// - `nrows`, `n_per_row`: how many rows and how wide.
/// - `imatrix`: importance matrix, required by the formats
///   `ggml_quantize_requires_imatrix` names and ignored by the rest.
///
/// Return: bytes written, which the C asserts equals `nrows * row_size`.
pub fn ggml_quantize_chunk(
    t: mod.types.ggml_type,
    src: [*c]const f32,
    dst: ?*anyopaque,
    start: i64,
    nrows: i64,
    n_per_row: i64,
    imatrix: [*c]const f32,
) callconv(.c) usize {
    const n = nrows * n_per_row;

    if (ggml_quantize_requires_imatrix(t)) {
        mod.impl.assert(imatrix != null, "imatrix != NULL");
    }

    mod.impl.assert(@rem(start, mod.types.ggml_blck_size(t)) == 0, "start % type_traits[type].blck_size == 0");
    mod.impl.assert(@rem(start, n_per_row) == 0, "start % n_per_row == 0");

    ggml_quantize_init(t); // this is noop if already initialized

    const start_row: usize = @intCast(@divTrunc(start, n_per_row));
    const row_size = mod.types.ggml_row_size(t, n_per_row);

    var result: usize = 0;

    if (quantizerFor(t)) |quantize| {
        const out = @as([*]u8, @ptrCast(dst.?)) + start_row * row_size;
        result = quantize(src + @as(usize, @intCast(start)), out, nrows, n_per_row, imatrix);
    } else switch (t) {
        // Not block formats: a straight elementwise narrowing, and note these
        // three index `dst` by element rather than by row.
        mod.types.GGML_TYPE_F16 => {
            const elemsize = @sizeOf(mod.types.ggml_fp16_t);
            mod.runtime.ggml_fp32_to_fp16_row(src + @as(usize, @intCast(start)), @as([*c]mod.types.ggml_fp16_t, @ptrCast(@alignCast(dst))) + @as(usize, @intCast(start)), n);
            result = @as(usize, @intCast(n)) * elemsize;
        },
        mod.types.GGML_TYPE_BF16 => {
            const elemsize = @sizeOf(mod.types.ggml_bf16_t);
            mod.runtime.ggml_fp32_to_bf16_row_ref(src + @as(usize, @intCast(start)), @as([*c]mod.types.ggml_bf16_t, @ptrCast(@alignCast(dst))) + @as(usize, @intCast(start)), n);
            result = @as(usize, @intCast(n)) * elemsize;
        },
        mod.types.GGML_TYPE_F32 => {
            const elemsize = @sizeOf(f32);
            result = @as(usize, @intCast(n)) * elemsize;
            const out = @as([*]u8, @ptrCast(dst.?)) + @as(usize, @intCast(start)) * elemsize;
            @memcpy(out[0..result], @as([*]const u8, @ptrCast(src + @as(usize, @intCast(start))))[0..result]);
        },
        else => std.debug.assert(false),
    }

    mod.impl.assert(result == @as(usize, @intCast(nrows)) * row_size, "result == nrows * row_size");

    return result;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "only the three i-quant formats the C lists require an importance matrix" {
    try std.testing.expect(ggml_quantize_requires_imatrix(mod.types.GGML_TYPE_IQ2_XXS));
    try std.testing.expect(ggml_quantize_requires_imatrix(mod.types.GGML_TYPE_IQ2_XS));
    try std.testing.expect(ggml_quantize_requires_imatrix(mod.types.GGML_TYPE_IQ1_S));

    // IQ1_M is commented out in the C. If a future pin uncomments it this
    // test fails, which is the point.
    try std.testing.expect(!ggml_quantize_requires_imatrix(mod.types.GGML_TYPE_IQ1_M));
    try std.testing.expect(!ggml_quantize_requires_imatrix(mod.types.GGML_TYPE_Q4_K));
    try std.testing.expect(!ggml_quantize_requires_imatrix(mod.types.GGML_TYPE_F32));
}

test "the dispatch table covers every quantized format the C switches on" {
    // Q8_1 and Q8_K are quantized formats with no entry in the C's switch:
    // they exist as the intermediate the dot-product kernels quantize an
    // activation into, never as a destination a caller asks for. Reaching
    // `ggml_quantize_chunk` with either is a caller error, and the C answers
    // it with `default: assert(false)`.
    const not_destinations = [_]mod.types.ggml_type{ mod.types.GGML_TYPE_Q8_1, mod.types.GGML_TYPE_Q8_K };

    for (0..mod.types.GGML_TYPE_COUNT) |i| {
        const t: mod.types.ggml_type = @intCast(i);
        // Retired slots are zeroed in the traits table and report block size
        // zero; they are not formats and belong in neither branch.
        if (mod.types.ggml_blck_size(t) == 0) continue;
        if (!mod.types.ggml_is_quantized(t)) continue;
        if (std.mem.findScalar(mod.types.ggml_type, &not_destinations, t) != null) {
            try std.testing.expect(quantizerFor(t) == null);
            continue;
        }
        try std.testing.expect(quantizerFor(t) != null);
    }

    // The three non-block formats are handled by their own cases, not here.
    try std.testing.expect(quantizerFor(mod.types.GGML_TYPE_F32) == null);
    try std.testing.expect(quantizerFor(mod.types.GGML_TYPE_F16) == null);
    try std.testing.expect(quantizerFor(mod.types.GGML_TYPE_BF16) == null);
    try std.testing.expect(quantizerFor(mod.types.GGML_TYPE_I32) == null);
}
