//! The non-linear 4-bit formats, `iq4_nl` and `iq4_xs`.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-quants.c` (v1.1.1, `1579b0254`), lines
//! 28-34 and 4953-5160. Each function names the C function it replaces and the line it
//! began at.
//!
//! # Non-linear, not a codebook of vectors
//!
//! Unlike the other i-quants, these store a per-weight index into
//! `kvalues_iq4nl` -- sixteen *scalar* levels spaced to match how model weights
//! are actually distributed, dense near zero and sparse in the tails. A uniform
//! 4-bit grid spends half its levels where almost no weights live.
//!
//! `iq4_nl` is 32 weights with one f16 scale. `iq4_xs` is a 256-weight
//! super-block with a 6-bit scale per 32. Both go through the same routine,
//! which is why it takes the block sizes as parameters.

const std = @import("std");
const ggml = @import("../module.zig");

/// Ports `best_index_iq4nl` (ggml-quants.c:30 @1579b0254).
///
/// The nearest `kvalues_iq4nl` level, counted down from 15 by every midpoint
/// `x` lies below; `mid[k]` is `(values[k] + values[k+1]) / 2`. For this table
/// it agrees with a binary search, tie rule
/// `x - values[k] < values[k+1] - x` included, for every float `x`.
fn bestIndexIq4nl(mid: *const [15]f32, x: f32) usize {
    var l: usize = 15;
    for (0..15) |k| l -= @intFromBool(x < mid[k]);
    return l;
}

/// Ports `quantize_row_iq4_nl_impl` (ggml-quants.c:5050 @1579b0254).
///
/// One routine for both formats: `iq4_nl` calls it with
/// `super_block_size == block_size == 32` and no sub-block scales, `iq4_xs`
/// with 256 and 32.
///
/// Parameters:
/// - `super_block_size`, `block_size`: the two granularities.
/// - `x`: the weights.
/// - `dh`: receives the f16 super-block scale.
/// - `q4`: receives the packed 4-bit indices.
/// - `scales_h`, `scales_l`: receive the 6-bit sub-block scales, split. Unused
///   when there is only one sub-block.
/// - `scales`, `weight`, `l_buf`: caller-provided scratch.
/// - `values`: the level table, `kvalues_iq4nl`.
/// - `quant_weights`: optional importance matrix.
/// - `ntry`: how far either side of the naive scale to search. **Negative
///   flips the sign of the initial scale** as well as skipping the search,
///   which is how `quantize_row_iq4_nl_ref` differs from `quantize_iq4_nl`.
pub fn quantizeRowIq4NlImpl(
    super_block_size: usize,
    block_size: usize,
    x: [*]const f32,
    dh: *ggml.quants.blocks.Half,
    q4: [*]u8,
    scales_h: *u16,
    scales_l: ?[*]u8,
    scales: [*]f32,
    weight: [*]f32,
    l_buf: [*]u8,
    values: [*]const i8,
    quant_weights: ?[*]const f32,
    ntry: i32,
) void {
    var sigma2: f32 = 0;
    for (0..super_block_size) |j| sigma2 += x[j] * x[j];
    sigma2 *= 2.0 / @as(f32, @floatFromInt(super_block_size));

    @memset(q4[0 .. super_block_size / 2], 0);
    dh.* = ggml.impl.fp32ToFp16(0.0);

    var mid: [15]f32 = undefined;
    var fval: [16]f32 = undefined;
    for (0..15) |k| mid[k] = 0.5 * @as(f32, @floatFromInt(@as(i32, values[k]) + values[k + 1]));
    for (0..16) |k| fval[k] = @floatFromInt(values[k]);

    var max_scale: f32 = 0;
    var amax_scale: f32 = 0;
    const n_blocks = super_block_size / block_size;

    for (0..n_blocks) |ib| {
        const xb = x + ib * block_size;
        const lb = l_buf + ib * block_size;
        if (quant_weights) |qw_all| {
            const qw = qw_all + ib * block_size;
            for (0..block_size) |j| weight[j] = qw[j] * @sqrt(sigma2 + xb[j] * xb[j]);
        } else {
            for (0..block_size) |j| weight[j] = xb[j] * xb[j];
        }
        var amax: f32 = 0;
        var max: f32 = 0;
        for (0..block_size) |j| {
            const ax = @abs(xb[j]);
            if (ax > amax) {
                amax = ax;
                max = xb[j];
            }
        }
        if (amax < ggml.quants.helpers.group_max_eps) {
            scales[ib] = 0;
            continue;
        }
        // values[0] is the most negative level, so dividing by it maps the
        // block's extreme onto the end of the table.
        var d: f32 = if (ntry > 0) -max / @as(f32, @floatFromInt(values[0])) else max / @as(f32, @floatFromInt(values[0]));
        // lane 0 is the initial guess, lanes 1..nt-1 are itry = -ntry..ntry; each lane sums over j in order
        const nt: usize = if (ntry >= 0) @intCast(2 * ntry + 2) else 1;
        var idt: [16]f32 = undefined;
        var sqx: [16]f32 = undefined;
        var sq2: [16]f32 = undefined;
        idt[0] = 1 / d;
        for (1..nt) |lane| idt[lane] = @as(f32, @floatFromInt(@as(i32, @intCast(lane)) - 1 - ntry + values[0])) / max;
        for (0..nt) |lane| {
            sqx[lane] = 0;
            sq2[lane] = 0;
        }
        for (0..block_size) |j| {
            lb[j] = @intCast(bestIndexIq4nl(&mid, idt[0] * xb[j]));
        }
        for (0..block_size) |j| {
            const w = weight[j];
            for (0..nt) |lane| {
                const q = fval[bestIndexIq4nl(&mid, idt[lane] * xb[j])];
                sqx[lane] += w * q * xb[j];
                sq2[lane] += w * q * q;
            }
        }
        d = if (sq2[0] > 0) sqx[0] / sq2[0] else 0.0;
        var best = d * sqx[0];
        for (1..nt) |lane| {
            if (sq2[lane] > 0 and sqx[lane] * sqx[lane] > best * sq2[lane]) {
                d = sqx[lane] / sq2[lane];
                best = d * sqx[lane];
            }
        }
        scales[ib] = d;
        const abs_d = @abs(d);
        if (abs_d > amax_scale) {
            amax_scale = abs_d;
            max_scale = d;
        }
    }

    if (n_blocks > 1) {
        @memset(@as([*]u8, @ptrCast(scales_h))[0 .. ((n_blocks + 7) / 8) * @sizeOf(u16)], 0);
        const d = -max_scale / 32;
        dh.* = ggml.impl.fp32ToFp16(d);
        const id: f32 = if (d != 0) 1 / d else 0.0;
        for (0..n_blocks) |ib| {
            var l = ggml.quants.helpers.nearestInt(id * scales[ib]);
            l = @max(-32, @min(31, l));
            const dl = d * @as(f32, @floatFromInt(l));
            const idl: f32 = if (dl != 0) 1 / dl else 0.0;
            const lb = l_buf + ib * block_size;
            const xb = x + ib * block_size;
            // Requantize against the rounded sub-block scale, not the fitted
            // one -- the same absorb-the-rounding step the K-quants make.
            for (0..block_size) |j| {
                lb[j] = @intCast(bestIndexIq4nl(&mid, idl * xb[j]));
            }
            l += 32;
            const l_l: u8 = @intCast(l & 0xf);
            const l_h: u8 = @intCast(l >> 4);
            if (ib % 2 == 0) scales_l.?[ib / 2] = l_l else scales_l.?[ib / 2] |= l_l << 4;
            scales_h.* |= @as(u16, l_h) << @intCast(2 * (ib % 8));
        }
    } else {
        dh.* = ggml.impl.fp32ToFp16(scales[0]);
        if (ntry > 0) {
            const id: f32 = if (scales[0] != 0) 1 / scales[0] else 0;
            for (0..super_block_size) |j| {
                l_buf[j] = @intCast(bestIndexIq4nl(&mid, id * x[j]));
            }
        }
    }

    for (0..super_block_size / 32) |i| {
        for (0..16) |j| {
            q4[16 * i + j] = l_buf[32 * i + j] | (l_buf[32 * i + 16 + j] << 4);
        }
    }
}

/// Ports `quantize_row_iq4_nl_ref` (ggml-quants.c:5185 @1579b0254).
///
/// Note `ntry = -1`: no search, and the initial scale keeps the sign of `max`
/// rather than flipping it. The chunk entry point uses `7` instead.
pub fn quantize_row_iq4_nl_ref(x: [*c]const f32, y: [*c]ggml.quants.blocks.IQ4_NL, k: i64) callconv(.c) void {
    ggml.impl.assert(@rem(k, ggml.quants.blocks.QK4_NL) == 0, "k%QK4_NL == 0");
    const nblock: usize = @intCast(@divExact(k, ggml.quants.blocks.QK4_NL));

    // **Zeroed, where the C leaves this uninitialized.** For an all-zero block
    // the impl takes its `amax < eps` early-out, never writes `L`, and then
    // packs `q4` from it anyway -- reading uninitialized stack. That is not
    // theoretical: two consecutive calls to the C in one process return
    // different bytes for the same input.
    //
    // Matching that is impossible and not worth wanting, so this produces the
    // defined answer instead: an all-zero block quantizes to all-zero quants.
    // The `zeros` golden for IQ4_NL is skipped in the tests for the same
    // reason -- it captured one sample of that garbage.
    var l_buf: [ggml.quants.blocks.QK4_NL]u8 = @splat(0);
    var weight: [ggml.quants.blocks.QK4_NL]f32 = undefined;
    var unused_h: u16 = undefined;
    var scale: f32 = undefined;

    for (0..nblock) |ibl| {
        quantizeRowIq4NlImpl(
            ggml.quants.blocks.QK4_NL,
            32,
            x + ggml.quants.blocks.QK4_NL * ibl,
            @ptrCast(&y[ibl].d),
            @ptrCast(&y[ibl].qs),
            &unused_h,
            null,
            @ptrCast(&scale),
            &weight,
            &l_buf,
            @ptrCast(&ggml.quants.tables.kvalues_iq4nl),
            null,
            -1,
        );
    }
}

/// Ports `quantize_iq4_nl` (ggml-quants.c:5162 @1579b0254).
pub fn quantize_iq4_nl(
    src: [*c]const f32,
    dst: ?*anyopaque,
    nrow: i64,
    n_per_row: i64,
    quant_weights: [*c]const f32,
) callconv(.c) usize {
    ggml.impl.assert(@rem(n_per_row, ggml.quants.blocks.QK4_NL) == 0, "n_per_row%QK4_NL == 0");
    const nblock: usize = @intCast(@divExact(n_per_row, ggml.quants.blocks.QK4_NL));

    // Zeroed for the same reason as in `quantize_row_iq4_nl_ref` above.
    var l_buf: [ggml.quants.blocks.QK4_NL]u8 = @splat(0);
    var weight: [ggml.quants.blocks.QK4_NL]f32 = undefined;
    var unused_h: u16 = undefined;
    var scale: f32 = undefined;

    var qrow: [*]u8 = @ptrCast(dst.?);
    var s = src;

    for (0..@intCast(nrow)) |_| {
        const iq4: [*]ggml.quants.blocks.IQ4_NL = @ptrCast(@alignCast(qrow));
        for (0..nblock) |ibl| {
            const qw: ?[*]const f32 = if (quant_weights != null) quant_weights + ggml.quants.blocks.QK4_NL * ibl else null;
            quantizeRowIq4NlImpl(
                ggml.quants.blocks.QK4_NL,
                32,
                s + ggml.quants.blocks.QK4_NL * ibl,
                &iq4[ibl].d,
                &iq4[ibl].qs,
                &unused_h,
                null,
                @ptrCast(&scale),
                &weight,
                &l_buf,
                @ptrCast(&ggml.quants.tables.kvalues_iq4nl),
                qw,
                7,
            );
        }
        s += @intCast(n_per_row);
        qrow += nblock * @sizeOf(ggml.quants.blocks.IQ4_NL);
    }
    return @as(usize, @intCast(nrow)) * nblock * @sizeOf(ggml.quants.blocks.IQ4_NL);
}

/// Ports `quantize_iq4_xs` (ggml-quants.c:5200 @1579b0254).
pub fn quantize_iq4_xs(
    src: [*c]const f32,
    dst: ?*anyopaque,
    nrow: i64,
    n_per_row: i64,
    quant_weights: [*c]const f32,
) callconv(.c) usize {
    ggml.impl.assert(@rem(n_per_row, ggml.quants.blocks.QK_K) == 0, "n_per_row%QK_K == 0");
    const nblock: usize = @intCast(@divExact(n_per_row, ggml.quants.blocks.QK_K));

    var l_buf: [ggml.quants.blocks.QK_K]u8 = undefined;
    var weight: [32]f32 = undefined;
    var scales: [ggml.quants.blocks.QK_K / 32]f32 = undefined;

    var qrow: [*]u8 = @ptrCast(dst.?);
    var s = src;

    for (0..@intCast(nrow)) |_| {
        const iq4: [*]ggml.quants.blocks.IQ4_XS = @ptrCast(@alignCast(qrow));
        for (0..nblock) |ibl| {
            const qw: ?[*]const f32 = if (quant_weights != null) quant_weights + ggml.quants.blocks.QK_K * ibl else null;
            quantizeRowIq4NlImpl(
                ggml.quants.blocks.QK_K,
                32,
                s + ggml.quants.blocks.QK_K * ibl,
                &iq4[ibl].d,
                &iq4[ibl].qs,
                &iq4[ibl].scales_h,
                &iq4[ibl].scales_l,
                &scales,
                &weight,
                &l_buf,
                @ptrCast(&ggml.quants.tables.kvalues_iq4nl),
                qw,
                7,
            );
        }
        s += @intCast(n_per_row);
        qrow += nblock * @sizeOf(ggml.quants.blocks.IQ4_XS);
    }
    return @as(usize, @intCast(nrow)) * nblock * @sizeOf(ggml.quants.blocks.IQ4_XS);
}

/// Ports `quantize_row_iq4_xs_ref` (ggml-quants.c:5220 @1579b0254).
pub fn quantize_row_iq4_xs_ref(x: [*c]const f32, y: [*c]ggml.quants.blocks.IQ4_XS, k: i64) callconv(.c) void {
    std.debug.assert(@rem(k, ggml.quants.blocks.QK_K) == 0);
    _ = quantize_iq4_xs(x, @ptrCast(y), 1, k, null);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the level table is sorted, which is what the midpoint count needs" {
    // bestIndexIq4nl counts the midpoints below x, which is a nearest-level
    // search only over a sorted table. kvalues_mxfp4 is *not* sorted, which is
    // why legacy.zig searches that one linearly.
    var prev: i8 = std.math.minInt(i8);
    for (ggml.quants.tables.kvalues_iq4nl) |v| {
        try std.testing.expect(v > prev);
        prev = v;
    }
}

test "bestIndexIq4nl picks the nearer level and breaks ties high" {
    var mid: [15]f32 = undefined;
    for (0..15) |k| mid[k] = 0.5 * @as(f32, @floatFromInt(@as(i32, ggml.quants.tables.kvalues_iq4nl[k]) + ggml.quants.tables.kvalues_iq4nl[k + 1]));
    // Below the table and above it clamp to the ends.
    try std.testing.expectEqual(@as(usize, 0), bestIndexIq4nl(&mid, -1000.0));
    try std.testing.expectEqual(@as(usize, 15), bestIndexIq4nl(&mid, 1000.0));
    // An exact hit returns that level.
    for (0..16) |i| {
        const x: f32 = @floatFromInt(ggml.quants.tables.kvalues_iq4nl[i]);
        try std.testing.expectEqual(i, bestIndexIq4nl(&mid, x));
    }
    // Exactly halfway goes to the *higher* index, as the binary search it
    // replaced did: `x < mid[k]` is false at a tie, so that midpoint does not
    // count it down.
    try std.testing.expectEqual(@as(usize, 4), bestIndexIq4nl(&mid, mid[3]));
}
