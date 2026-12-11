//! The size or bpw target of `llama_model_quantize`: each tensor's
//! candidate types scored against a sample of its rows, then a Lagrangian
//! search for the mixture that meets the target at the lowest error.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-quant.cpp` -- `target_bpw_type`, with its local
//!   types and lambdas
//!
//! All at v1.1.1 (`1579b0254`). `quant.zig`'s driver calls it.
//!
//! # What the C++ leaves to its platform
//!
//! - **The order the workers finish in.** Tensors are scored on worker
//!   threads and appended as each finishes, so the search sees them in an
//!   order that varies from run to run, here as in the C++.
//! - **Contraction.** The C++ is compiled with `-ffp-contract=on`; the
//!   sums here are written unfused, as no oracle measures this search.
//! - **`outlier_smoothing` past the sample.** The C++ smooths
//!   `rows_to_sample * ne2` rows whether or not the sample holds that many,
//!   reading and writing past its vectors when a slice came up short; here
//!   it stops at the rows the sample holds, which are the only ones read
//!   afterwards.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");

/// The side data the driver builds from the parameters:
/// `std::unordered_map<std::string, std::vector<float>>`.
pub const SideData = stdlib.libcxx.StringMap([]const f32);

/// Tensor name to type, `std::unordered_map<std::string, ggml_type>`, only
/// looked up. Keys are borrowed from the tensors' names.
pub const TypeMap = std.StringHashMapUnmanaged(mod.impl.llama_c.enum_ggml_type);

fn oom() noreturn {
    mod.impl.abort("llama-quant.cpp", 0, "out of memory");
}

fn nameOf(t: *const mod.impl.llama_c.ggml_tensor) [:0]const u8 {
    return std.mem.sliceTo(@as([*:0]const u8, @ptrCast(&t.name)), 0);
}

fn contains(haystack: []const u8, needle: []const u8) bool {
    return std.mem.find(u8, haystack, needle) != null;
}

/// `std::llround`: half away from zero.
fn llround(x: f64) i64 {
    return @intFromFloat(@round(x));
}

/// `format(...)` / `snprintf` into `buf`.
fn cfmt(buf: []u8, comptime f: [*:0]const u8, args: anytype) [:0]const u8 {
    const n = @call(.auto, stdlib.libc.snprintf, .{ buf.ptr, buf.len, f } ++ args);
    const len: usize = @min(@as(usize, @intCast(@max(n, 0))), buf.len - 1);
    return buf[0..len :0];
}

// -----------------------------------------------------------------------------
// Constants

/// The selection pool of `target_bpw_type`'s `quant_types`.
const quant_types = [_]mod.impl.llama_c.enum_ggml_type{
    mod.impl.llama_c.GGML_TYPE_IQ1_S,
    mod.impl.llama_c.GGML_TYPE_IQ1_M,
    mod.impl.llama_c.GGML_TYPE_IQ2_XXS,
    mod.impl.llama_c.GGML_TYPE_IQ2_XS,
    mod.impl.llama_c.GGML_TYPE_IQ2_S,
    mod.impl.llama_c.GGML_TYPE_IQ3_XXS,
    mod.impl.llama_c.GGML_TYPE_IQ3_S,
    mod.impl.llama_c.GGML_TYPE_IQ4_XS,
    mod.impl.llama_c.GGML_TYPE_IQ4_NL,
    mod.impl.llama_c.GGML_TYPE_Q2_K,
    mod.impl.llama_c.GGML_TYPE_Q3_K,
    mod.impl.llama_c.GGML_TYPE_Q4_0,
    mod.impl.llama_c.GGML_TYPE_Q4_1,
    mod.impl.llama_c.GGML_TYPE_Q4_K,
    mod.impl.llama_c.GGML_TYPE_Q5_0,
    mod.impl.llama_c.GGML_TYPE_Q5_1,
    mod.impl.llama_c.GGML_TYPE_Q5_K,
    mod.impl.llama_c.GGML_TYPE_Q6_K,
    mod.impl.llama_c.GGML_TYPE_Q8_0,
    mod.impl.llama_c.GGML_TYPE_F16,
    mod.impl.llama_c.GGML_TYPE_BF16,
};

const epsilon: f64 = 1e-12;
const lq_infinite = std.math.inf(f64);
/// "BPW-V2".
const state_magic: u64 = 0x4250572d5632;
const hash_magic: u64 = 0xeabada55cafed00d;
const ffn_down_boost: f32 = 6.0;
const output_boost: f32 = 3.0;
const tied_embd_boost: f32 = 2.5;
const attn_v_boost: f32 = 1.25;
/// The boost starves other tensors below 2.2 bpw.
const boost_taper: f32 = 2.2;
/// Potential gains smaller than 8% are not trusted.
const downward_threshold: f64 = 0.08;
const func = "target_bpw_type";

// -----------------------------------------------------------------------------
// Local types

/// Mirrors `type_scores`: one candidate type of a tensor.
const TypeScores = struct {
    type: mod.impl.llama_c.enum_ggml_type = mod.impl.llama_c.GGML_TYPE_COUNT,
    bpw: f32 = 0.0,
    bytes: usize = 0,
    err: f64 = 0.0,
    mse: f64 = 0.0,
    wce: f64 = 0.0,
};

const Candidates = std.ArrayList(TypeScores);

/// Mirrors `type_choice`: a tensor's candidates and the one chosen.
/// `candidates` is owned by whichever list holds the choice.
const TypeChoice = struct {
    w: ?*const mod.loader.Weight = null,
    candidates: Candidates = .empty,
    choice: c_int = -1,
    min_bpw: f32 = 0.0,
    max_bpw: f32 = 0.0,
    n_elements: usize = 0,
    boost: f32 = 1.0,

    fn cur(self: *const TypeChoice) *const TypeScores {
        return &self.candidates.items[@intCast(self.choice)];
    }

    fn at(self: *const TypeChoice, j: anytype) *const TypeScores {
        return &self.candidates.items[@intCast(j)];
    }

    /// A copy with its own candidates.
    fn clone(self: *const TypeChoice) TypeChoice {
        var out = self.*;
        out.candidates = self.candidates.clone(std.heap.c_allocator) catch oom();
        return out;
    }
};

/// Mirrors `quant_error`.
const QuantError = struct {
    err: f64 = std.math.inf(f64),
    mse: f64 = 0.0,
    wce: f64 = 0.0,
};

// -----------------------------------------------------------------------------
// The lambdas that capture nothing but the state

/// The `tensor_bytes` lambda.
fn tensorBytes(gt: *const mod.impl.llama_c.ggml_tensor, gq: mod.impl.llama_c.enum_ggml_type) usize {
    return @as(usize, @intCast(mod.impl.llama_c.ggml_nrows(gt))) * mod.impl.llama_c.ggml_row_size(gq, gt.ne[0]);
}

/// The `tensor_bpw` lambda.
fn tensorBpw(gt: *const mod.impl.llama_c.ggml_tensor, gq: mod.impl.llama_c.enum_ggml_type) f64 {
    return @as(f64, @floatFromInt(tensorBytes(gt, gq))) * 8.0 / @as(f64, @floatFromInt(mod.impl.llama_c.ggml_nelements(gt)));
}

/// The `is_compatible` lambda.
fn isCompatible(gt: *const mod.impl.llama_c.ggml_tensor, gq: mod.impl.llama_c.enum_ggml_type) bool {
    const blck = mod.impl.llama_c.ggml_blck_size(gq);
    return blck <= 1 or @rem(gt.ne[0], blck) == 0;
}

/// The `make_compatible` lambda.
fn makeCompatible(gt: *const mod.impl.llama_c.ggml_tensor, gq: mod.impl.llama_c.enum_ggml_type, exc: *mod.impl.Exception) mod.impl.Thrown!mod.impl.llama_c.enum_ggml_type {
    if (isCompatible(gt, gq)) return gq;
    const fb = try mod.quant.fallbackTypeFor(gq, exc);
    return if (fb != mod.impl.llama_c.GGML_TYPE_COUNT and isCompatible(gt, fb)) fb else mod.impl.llama_c.GGML_TYPE_F16;
}

/// The `is_iq` lambda.
fn isIq(gt: mod.impl.llama_c.enum_ggml_type) bool {
    return switch (gt) {
        mod.impl.llama_c.GGML_TYPE_IQ1_S,
        mod.impl.llama_c.GGML_TYPE_IQ1_M,
        mod.impl.llama_c.GGML_TYPE_IQ2_XXS,
        mod.impl.llama_c.GGML_TYPE_IQ2_XS,
        mod.impl.llama_c.GGML_TYPE_IQ2_S,
        mod.impl.llama_c.GGML_TYPE_IQ3_XXS,
        mod.impl.llama_c.GGML_TYPE_IQ3_S,
        mod.impl.llama_c.GGML_TYPE_IQ4_NL,
        mod.impl.llama_c.GGML_TYPE_IQ4_XS,
        => true,
        else => false,
    };
}

/// The `can_quantize` lambda: 2-D and 3-D tensors the rules allow.
fn canQuantize(qs: *const mod.quant.State, gt: *const mod.impl.llama_c.ggml_tensor) bool {
    const nd = mod.impl.llama_c.ggml_n_dims(gt);
    if (nd < 2 or nd > 3) return false;
    return mod.quant.tensorAllowsQuantization(qs.params, qs.model.arch, gt);
}

/// The `djb2_hash` lambda.
fn djb2(data: []const u8, h_in: u64) u64 {
    var h = h_in;
    for (data) |b| h = (h << 5) +% h +% b;
    return if (h != 0) h else hash_magic;
}

/// The `is_angle_sensitive` lambda: the tensors scored by weighted cosine
/// error.
fn isAngleSensitive(name: []const u8) bool {
    return contains(name, "attn_q.weight") or contains(name, "attn_k.weight") or
        contains(name, "attn_qkv.weight") or contains(name, "attn_q_a.weight") or
        contains(name, "attn_q_b.weight");
}

/// The `is_inner_product_sensitive` lambda.
fn isInnerProductSensitive(name: []const u8) bool {
    if (contains(name, "attn_q") or contains(name, "attn_k")) return true;
    if (contains(name, "attn_o")) return true;
    if (contains(name, "attn_v")) return true;
    return false;
}

/// The `has_side_data` lambda.
fn hasSideData(m: ?*const SideData, name: []const u8, n2: i64, n_per_row: i64) bool {
    const map = m orelse return false;
    const v = map.get(name) orelse return false;
    const req = @as(usize, @bitCast(n2)) *% @as(usize, @bitCast(n_per_row));
    const sz = v.*.len;
    return sz == req or sz == @as(usize, @bitCast(n_per_row));
}

/// The `trimmed_mean` lambda of `compute_quant_error`: 1% trimmed from each
/// end from 100 values up, through libc++'s `nth_element`.
fn trimmedMean(v: []f64) f64 {
    const n = v.len;
    if (n == 0) return 0.0;
    var acc: f64 = 0.0;
    if (n < 100) {
        for (v) |x| acc += x;
        return acc / @as(f64, @floatFromInt(n));
    }
    const k: usize = @intFromFloat(@as(f64, @floatFromInt(n)) * 0.01);
    stdlib.libcxx.nthElement(f64, v, k);
    stdlib.libcxx.nthElement(f64, v[k..], n - 2 * k);
    for (v[k .. n - k]) |x| acc += x;
    return acc / @max(1.0, @as(f64, @floatFromInt(n - 2 * k)));
}

/// The `outlier_smoothing` lambda: each row clipped at four standard
/// deviations, as a rotation would spread an outlier's energy.
fn outlierSmoothing(src: []const f32, dst: *std.ArrayList(f32), n_rows_in: i64, len: i64) void {
    dst.resize(std.heap.c_allocator, src.len) catch oom();
    const ulen: usize = @intCast(len);
    const n_rows: i64 = @min(n_rows_in, @as(i64, @intCast(src.len / @max(ulen, 1))));
    var r: i64 = 0;
    while (r < n_rows) : (r += 1) {
        const src_row = src[@as(usize, @intCast(r)) * ulen ..][0..ulen];
        const dst_row = dst.items[@as(usize, @intCast(r)) * ulen ..][0..ulen];

        // Welford's variance.
        var mean_d: f64 = 0.0;
        var m2: f64 = 0.0;
        for (src_row, 0..) |x, i| {
            const delta = @as(f64, x) - mean_d;
            mean_d += delta / @as(f64, @floatFromInt(i + 1));
            m2 += delta * (@as(f64, x) - mean_d);
        }

        const mean: f32 = @floatCast(mean_d);
        const variance: f32 = @floatCast(m2 / @as(f64, @floatFromInt(len)));
        const std_dev = @sqrt(stdlib.libcxx.max(f32, 0.0, variance));

        const clip_val = 4.0 * std_dev;
        if (clip_val > 1e-4) {
            for (src_row, dst_row) |x, *d| d.* = stdlib.libcxx.clamp(f32, x, mean - clip_val, mean + clip_val);
        } else {
            @memcpy(dst_row, src_row);
        }
    }
}

/// The `squash_kappa` lambda: [1, inf) to [1, 5].
fn squashKappa(kappa: f32) f32 {
    const m: f32 = 5.0;
    const alpha: f32 = 0.15;
    if (!std.math.isFinite(kappa)) return m;
    return 1.0 + (m - 1.0) * stdlib.libm.tanhf(alpha * stdlib.libm.logf(kappa));
}

/// The `corr_error` lambda of the CNIF block.
fn corrError(x: f32) f32 {
    if (!std.math.isFinite(x)) return 0.0;
    return 1.0 - @abs(stdlib.libcxx.clamp(f32, x, -1.0, 1.0));
}

// -----------------------------------------------------------------------------
// The condition number

/// The `jacobi_diag` lambda: Jacobi eigenvalue sweeps on a symmetric
/// matrix, in place.
fn jacobiDiag(a: []f32, dim: i64, max_sweeps: c_int) void {
    const eps_eig: f32 = @floatCast(epsilon);
    const d: usize = @intCast(dim);
    var sweep: c_int = 0;
    while (sweep < max_sweeps) : (sweep += 1) {
        var converged = true;
        var p: usize = 0;
        while (@as(i64, @intCast(p)) < dim - 1) : (p += 1) {
            var q = p + 1;
            while (q < d) : (q += 1) {
                const app = a[p * d + p];
                const aqq = a[q * d + q];
                const apq = a[p * d + q];
                if (@abs(apq) <= eps_eig) continue;
                converged = false;

                const tau = (aqq - app) / (2.0 * apq);
                const t: f32 = if (tau >= 0.0)
                    1.0 / (tau + @sqrt(1.0 + tau * tau))
                else
                    -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                const c = 1.0 / @sqrt(1.0 + t * t);
                const s = c * t;

                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;

                for (0..d) |r| {
                    if (r == p or r == q) continue;
                    const arp = a[r * d + p];
                    const arq = a[r * d + q];
                    a[r * d + p] = c * arp - s * arq;
                    a[p * d + r] = a[r * d + p];
                    a[r * d + q] = s * arp + c * arq;
                    a[q * d + r] = a[r * d + q];
                }
            }
        }
        if (converged) break;
    }
}

/// The `matmul_a` lambda: C = A * B.
fn matmulA(a: []const f32, rows_a: i64, cols_a: i64, b: []const f32, cols_b: i64, c: *std.ArrayList(f32)) void {
    const ra: usize = @intCast(rows_a);
    const ca: usize = @intCast(cols_a);
    const cb: usize = @intCast(cols_b);
    c.resize(std.heap.c_allocator, ra * cb) catch oom();
    @memset(c.items, 0.0);
    for (0..ra) |i| {
        const i_a = i * ca;
        const i_c = i * cb;
        for (0..ca) |l| {
            const aik = a[i_a + l];
            if (aik == 0.0) continue;
            const k_b = l * cb;
            for (0..cb) |j| c.items[i_c + j] += aik * b[k_b + j];
        }
    }
}

/// The `matmul_b` lambda: C = A^T * B.
fn matmulB(a: []const f32, rows_a: i64, cols_a: i64, b: []const f32, cols_b: i64, c: *std.ArrayList(f32)) void {
    const ra: usize = @intCast(rows_a);
    const ca: usize = @intCast(cols_a);
    const cb: usize = @intCast(cols_b);
    c.resize(std.heap.c_allocator, ca * cb) catch oom();
    @memset(c.items, 0.0);
    for (0..ca) |i| {
        const i_c = i * cb;
        for (0..ra) |l| {
            const aki = a[l * ca + i];
            if (aki == 0.0) continue;
            const k_b = l * cb;
            for (0..cb) |j| c.items[i_c + j] += aki * b[k_b + j];
        }
    }
}

/// The `mgs_qr` lambda: modified Gram-Schmidt, Q's orthonormal columns
/// from Y's.
fn mgsQr(y: []const f32, rows: i64, cols: i64, q: *std.ArrayList(f32)) void {
    const eps_norm: f32 = 1e-8;
    const nr: usize = @intCast(rows);
    const nc: usize = @intCast(cols);
    q.resize(std.heap.c_allocator, nr * nc) catch oom();
    @memset(q.items, 0.0);
    const v = std.heap.c_allocator.alloc(f32, nr) catch oom();
    defer std.heap.c_allocator.free(v);
    @memset(v, 0.0);
    for (0..nc) |j| {
        for (0..nr) |i| v[i] = y[i * nc + j];

        for (0..j) |b| {
            var dot: f64 = 0.0;
            for (0..nr) |i| dot += @as(f64, v[i]) * @as(f64, q.items[i * nc + b]);
            for (0..nr) |i| v[i] -= @as(f32, @floatCast(dot)) * q.items[i * nc + b];
        }

        var norm_sq: f64 = 0.0;
        for (0..nr) |i| norm_sq += @as(f64, v[i]) * @as(f64, v[i]);

        const norm = @sqrt(@as(f32, @floatCast(norm_sq)));
        if (norm > eps_norm) {
            const inv = 1.0 / norm;
            for (0..nr) |i| q.items[i * nc + j] = v[i] * inv;
        }
    }
}

fn greaterF32(_: void, a: f32, b: f32) bool {
    return a > b;
}

/// The `condition_number` lambda: sigma 1 over sigma 20 from the sorted
/// eigenvalues.
fn conditionNumber(eigenvalues: []const f32) f32 {
    const k = 20;
    const eps_eig: f32 = @floatCast(epsilon);
    if (eigenvalues.len < k) return std.math.inf(f32);
    const sigma_max = @sqrt(stdlib.libcxx.max(f32, 0.0, eigenvalues[0]));
    const sigma_min = @sqrt(stdlib.libcxx.max(f32, 0.0, eigenvalues[k - 1]));
    if (sigma_min <= eps_eig) return std.math.inf(f32);
    return sigma_max / sigma_min;
}

/// The diagonal of a decomposed matrix, sorted down, then its condition
/// number.
fn diagonalCondition(c: []const f32, dim: usize) f32 {
    const eig = std.heap.c_allocator.alloc(f32, dim) catch oom();
    defer std.heap.c_allocator.free(eig);
    for (0..dim) |i| eig[i] = c[i * dim + i];
    stdlib.libcxx.sort(f32, eig, {}, greaterF32);
    return conditionNumber(eig);
}

/// C = B * B^T for a `rank` x `cols` B, summed in double.
fn gramRows(b: []const f32, rank: usize, cols: usize, c: *std.ArrayList(f32)) void {
    c.resize(std.heap.c_allocator, rank * rank) catch oom();
    @memset(c.items, 0.0);
    for (0..rank) |i| {
        for (0..rank) |j| {
            var sum: f64 = 0.0;
            for (0..cols) |l| sum += @as(f64, b[i * cols + l]) * @as(f64, b[j * cols + l]);
            c.items[i * rank + j] = @floatCast(sum);
        }
    }
}

/// The `randomized_svd_condition_number` lambda: the HMT randomized SVD
/// estimate of sigma 1 / sigma 20 over the row-normalized sample.
fn randomizedSvdConditionNumber(f32_sample: []const f32, n_per_row: i64, total_rows_sampled: i64) f32 {
    const target_rank: i64 = 25;
    const tr: usize = @intCast(target_rank);
    const eps_norm: f32 = 1e-8;
    const jacobi_sweeps: c_int = 20;
    if (total_rows_sampled < 1 or n_per_row < 1) return std.math.inf(f32);

    const m = total_rows_sampled;
    const n = n_per_row;
    const un: usize = @intCast(n);

    // Filter and row-normalize valid rows (no NaN/Inf, no near-zero norm).
    var norm_matrix: std.ArrayList(f32) = .empty;
    defer norm_matrix.deinit(std.heap.c_allocator);
    var r: usize = 0;
    while (r < @as(usize, @intCast(m))) : (r += 1) {
        const row = f32_sample[r * un ..][0..un];
        var l2_sq: f64 = 0.0;
        for (row) |val| {
            if (!std.math.isFinite(val)) {
                l2_sq = -1.0;
                break;
            }
            l2_sq += @as(f64, val) * @as(f64, val);
        }

        if (l2_sq < 0.0) continue;
        const l2 = @sqrt(@as(f32, @floatCast(l2_sq)));
        if (l2 <= eps_norm) continue;
        const inv_l2 = 1.0 / l2;
        const dst = norm_matrix.addManyAsSlice(std.heap.c_allocator, un) catch oom();
        for (row, dst) |x, *d| d.* = x * inv_l2;
    }

    const valid_m: i64 = @intCast(norm_matrix.items.len / un);
    if (valid_m < 2) return std.math.inf(f32);
    const vm: usize = @intCast(valid_m);
    const hmt_direct = valid_m >= target_rank;
    const hmt_transpose = !hmt_direct and n >= target_rank;

    // Deterministic Gaussian projection: golden ratio times scrambling
    // hash, truncated to the engine's 32-bit seed.
    const seed: u64 = @as(u64, @bitCast(n_per_row)) *% 0x9E3779B97F4A7C15 +% @as(u64, @bitCast(valid_m)) *% 0xBF58476D1CE4E5B9;
    var rng = stdlib.libcxx.Mt19937.init(@truncate(seed));
    var normal: stdlib.libcxx.NormalF32 = .{};

    var y0: std.ArrayList(f32) = .empty;
    defer y0.deinit(std.heap.c_allocator);
    var z: std.ArrayList(f32) = .empty;
    defer z.deinit(std.heap.c_allocator);
    var y1: std.ArrayList(f32) = .empty;
    defer y1.deinit(std.heap.c_allocator);
    var q: std.ArrayList(f32) = .empty;
    defer q.deinit(std.heap.c_allocator);
    var b: std.ArrayList(f32) = .empty;
    defer b.deinit(std.heap.c_allocator);
    var c: std.ArrayList(f32) = .empty;
    defer c.deinit(std.heap.c_allocator);

    if (hmt_direct) {
        // HMT on A (valid_m x n), one power iteration.
        const omega = std.heap.c_allocator.alloc(f32, un * tr) catch oom();
        defer std.heap.c_allocator.free(omega);
        for (omega) |*v| v.* = normal.next(&rng);

        matmulA(norm_matrix.items, valid_m, n, omega, target_rank, &y0); // Y0 = A * Omega
        matmulB(norm_matrix.items, valid_m, n, y0.items, target_rank, &z); // Z = A^T * Y0
        matmulA(norm_matrix.items, valid_m, n, z.items, target_rank, &y1); // Y1 = A * Z
        mgsQr(y1.items, valid_m, target_rank, &q);
        matmulB(q.items, valid_m, target_rank, norm_matrix.items, n, &b); // B = Q^T * A

        gramRows(b.items, tr, un, &c);
        jacobiDiag(c.items, target_rank, jacobi_sweeps);
        return diagonalCondition(c.items, tr);
    }

    if (hmt_transpose) {
        // HMT on A^T (n x valid_m), one power iteration.
        const omega = std.heap.c_allocator.alloc(f32, vm * tr) catch oom();
        defer std.heap.c_allocator.free(omega);
        for (omega) |*v| v.* = normal.next(&rng);

        matmulB(norm_matrix.items, valid_m, n, omega, target_rank, &y0); // Y0 = A^T * Omega
        matmulA(norm_matrix.items, valid_m, n, y0.items, target_rank, &z); // Z = A * Y0
        matmulB(norm_matrix.items, valid_m, n, z.items, target_rank, &y1); // Y1 = A^T * Z
        mgsQr(y1.items, n, target_rank, &q);

        // B = Q^T * A^T (target_rank x valid_m)
        b.resize(std.heap.c_allocator, tr * vm) catch oom();
        @memset(b.items, 0.0);
        for (0..tr) |j| {
            for (0..vm) |k| {
                var sum: f64 = 0.0;
                for (0..un) |i| sum += @as(f64, q.items[i * tr + j]) * @as(f64, norm_matrix.items[k * un + i]);
                b.items[j * vm + k] = @floatCast(sum);
            }
        }

        gramRows(b.items, tr, vm, &c);
        jacobiDiag(c.items, target_rank, jacobi_sweeps);
        return diagonalCondition(c.items, tr);
    }

    // Fallback: the Gram matrix of the smaller dimension, then Jacobi.
    const gram_rows = valid_m <= n;
    const gram_dim: usize = if (gram_rows) vm else un;
    const g = std.heap.c_allocator.alloc(f32, gram_dim * gram_dim) catch oom();
    defer std.heap.c_allocator.free(g);
    @memset(g, 0.0);
    for (0..gram_dim) |i| {
        var j = i;
        while (j < gram_dim) : (j += 1) {
            var sum: f64 = 0.0;
            if (gram_rows) {
                for (0..un) |l| sum += @as(f64, norm_matrix.items[i * un + l]) * @as(f64, norm_matrix.items[j * un + l]);
            } else {
                for (0..vm) |l| sum += @as(f64, norm_matrix.items[l * un + i]) * @as(f64, norm_matrix.items[l * un + j]);
            }
            g[i * gram_dim + j] = @floatCast(sum);
            g[j * gram_dim + i] = @floatCast(sum);
        }
    }

    jacobiDiag(g, @intCast(gram_dim), jacobi_sweeps);
    return diagonalCondition(g, gram_dim);
}

// -----------------------------------------------------------------------------
// The quantization error of one candidate

/// The pointer `p + off`, or null.
fn offset(p: ?[*]const f32, off: i64) ?[*]const f32 {
    const q = p orelse return null;
    return q + @as(usize, @intCast(off));
}

/// The `compute_quant_error` lambda: the error of `quant_type` on the
/// sampled rows -- weighted cosine error for angle-sensitive tensors with
/// both imatrix and activations, otherwise the expected-output MSE
/// normalized by each row's weighted norm -- scaled to the tensor's rows.
fn computeQuantError(
    t: *const mod.impl.llama_c.ggml_tensor,
    quant_type: mod.impl.llama_c.enum_ggml_type,
    f32_sample: []const f32,
    rows_sample: []const i64,
    values_sample: ?[*]const f32,
    activations_sample: ?[*]const f32,
    quantized_buffer: *std.ArrayList(u8),
    dequantized_buffer: *std.ArrayList(f32),
    ref_wce: ?[]const f64,
    ref_mse: ?[]const f64,
    values_winsorized: ?[*]const f32,
) QuantError {
    const n_per_row = t.ne[0];
    const unpr: usize = @intCast(n_per_row);
    const ne2: i64 = if (t.ne[2] > 0) t.ne[2] else 1;
    const sample_elems = f32_sample.len;
    const sample_rows: usize = if (n_per_row > 0) sample_elems / unpr else 0;

    var qe: QuantError = .{};
    if (sample_rows == 0) {
        qe.err = 0.0;
        return qe;
    }

    const row_sz = mod.impl.llama_c.ggml_row_size(quant_type, n_per_row);
    const safety_padding: usize = 256;
    if (quantized_buffer.items.len < row_sz + safety_padding) quantized_buffer.resize(std.heap.c_allocator, row_sz + safety_padding) catch oom();
    if (dequantized_buffer.items.len < unpr) dequantized_buffer.resize(std.heap.c_allocator, unpr) catch oom();

    const traits = mod.impl.llama_c.ggml_get_type_traits(quant_type);
    if (traits == null or traits.*.to_float == null) return qe;

    const Qd = struct {
        fn row(qt: mod.impl.llama_c.enum_ggml_type, tr: [*c]const mod.impl.llama_c.ggml_type_traits, qbuf: []u8, src: [*]const f32, dst: [*]f32, v: ?[*]const f32, npr: i64) void {
            _ = mod.impl.llama_c.ggml_quantize_chunk(qt, src, qbuf.ptr, 0, 1, npr, v);
            const nels: i64 = @as(c_int, @truncate(npr));
            if (qt == mod.impl.llama_c.GGML_TYPE_F16) {
                mod.impl.llama_c.ggml_fp16_to_fp32_row(@ptrCast(@alignCast(qbuf.ptr)), dst, nels);
            } else if (qt == mod.impl.llama_c.GGML_TYPE_BF16) {
                mod.impl.llama_c.ggml_bf16_to_fp32_row(@ptrCast(@alignCast(qbuf.ptr)), dst, nels);
            } else {
                tr.*.to_float.?(qbuf.ptr, dst, nels);
            }
        }
    };

    const has_vals = values_sample != null;
    const has_acts = activations_sample != null;
    const use_wce = has_acts and has_vals and isAngleSensitive(nameOf(t));
    const valw: ?[*]const f32 = if (values_winsorized != null) values_winsorized else values_sample;

    // Sampled stats for the MSE.
    var local_row_sq_norm: std.ArrayList(f64) = .empty;
    defer local_row_sq_norm.deinit(std.heap.c_allocator);
    var row_sq_norm: []const f64 = &.{};

    if (!use_wce) {
        if (ref_mse) |rm| {
            row_sq_norm = rm;
        } else {
            local_row_sq_norm.ensureTotalCapacity(std.heap.c_allocator, sample_rows) catch oom();
            var off: usize = 0;
            var s: i64 = 0;
            while (s < ne2) : (s += 1) {
                const rs = rows_sample[@intCast(s)];
                const val = if (has_vals) offset(valw, s * n_per_row) else null;
                const act = if (has_acts) offset(activations_sample, s * n_per_row) else null;
                var r: i64 = 0;
                while (r < rs) : (r += 1) {
                    const x = f32_sample[off..][0..unpr];
                    var sum: f64 = 0.0;
                    var bias_sum: f64 = 0.0;
                    if (val != null and act != null) {
                        for (0..unpr) |j| {
                            const act_j: f64 = act.?[j];
                            const variance = stdlib.libcxx.max(f64, 0.0, @as(f64, val.?[j]) - act_j * act_j);
                            sum += variance * x[j] * x[j];
                            bias_sum += act_j * x[j];
                        }
                        sum += bias_sum * bias_sum;
                    } else if (val != null) {
                        for (0..unpr) |j| sum += stdlib.libcxx.max(f32, 0.0, val.?[j]) * x[j] * x[j];
                    } else {
                        for (0..unpr) |j| sum += x[j] * x[j];
                    }

                    local_row_sq_norm.append(std.heap.c_allocator, sum) catch oom();
                    off += unpr;
                }
            }
            row_sq_norm = local_row_sq_norm.items;
        }
    }

    // Weighted Cosine Error (WCE).
    if (use_wce) {
        var total_cos_error: f64 = 0.0;
        var off: usize = 0;
        var sample_idx: usize = 0;

        const cached_norm_x: ?[]const f64 = if (ref_wce) |rw| (if (rw.len != 0) rw else null) else null;

        var s: i64 = 0;
        while (s < ne2) : (s += 1) {
            const rs = rows_sample[@intCast(s)];
            if (rs == 0) continue;

            const v = values_sample.? + @as(usize, @intCast(s * n_per_row));
            const vw = valw.? + @as(usize, @intCast(s * n_per_row));
            var slice_sum: f64 = 0.0;

            var r: i64 = 0;
            while (r < rs) : ({
                r += 1;
                sample_idx += 1;
            }) {
                const wx = f32_sample[off..][0..unpr];
                const wy = dequantized_buffer.items[0..unpr];
                Qd.row(quant_type, traits, quantized_buffer.items, wx.ptr, wy.ptr, v, n_per_row);

                var dot: f64 = 0.0;
                var ny: f64 = 0.0;
                var nx: f64 = 0.0;

                if (cached_norm_x == null) {
                    for (0..unpr) |j| {
                        const w: f64 = stdlib.libcxx.max(f32, 0.0, vw[j]);
                        const xj: f64 = wx[j];
                        const yj: f64 = wy[j];
                        const yw = yj * w;
                        dot += xj * yw;
                        ny += yj * yw;
                        nx += xj * xj * w;
                    }
                } else {
                    nx = cached_norm_x.?[sample_idx];
                    for (0..unpr) |j| {
                        const w: f64 = stdlib.libcxx.max(f32, 0.0, vw[j]);
                        const yj: f64 = wy[j];
                        const yw = yj * w;
                        dot += @as(f64, wx[j]) * yw;
                        ny += yj * yw;
                    }
                }

                // Cosine distance.
                var cos_sim: f64 = undefined;
                const norm_prod = nx * ny;

                if (norm_prod <= epsilon) {
                    cos_sim = if (nx <= epsilon and ny <= epsilon) 1.0 else 0.0;
                } else {
                    cos_sim = dot / @sqrt(norm_prod);
                }

                if (cos_sim > 1.0) {
                    cos_sim = 1.0;
                } else if (cos_sim < -1.0) {
                    cos_sim = -1.0;
                }

                slice_sum += 1.0 - cos_sim;
                off += unpr;
            }

            const nrows: f64 = @floatFromInt(t.ne[1]);
            total_cos_error += slice_sum / @as(f64, @floatFromInt(rs)) * nrows;
        }

        qe.wce = total_cos_error;
        qe.err = qe.wce;
        return qe;
    }

    // Expected Output Error MSE (EOE-MSE).
    var off: usize = 0;
    var row_idx: usize = 0;
    var total_wmse: f64 = 0.0;

    var slice_mse_norm: std.ArrayList(f64) = .empty;
    defer slice_mse_norm.deinit(std.heap.c_allocator);

    var s: i64 = 0;
    while (s < ne2) : (s += 1) {
        const rs = rows_sample[@intCast(s)];
        if (rs == 0) continue;

        const val = if (has_vals) offset(values_sample, s * n_per_row) else null;
        const mval = if (has_vals) offset(valw, s * n_per_row) else null;
        const act = if (has_acts) offset(activations_sample, s * n_per_row) else null;

        slice_mse_norm.clearRetainingCapacity();

        var r: i64 = 0;
        while (r < rs) : ({
            r += 1;
            row_idx += 1;
        }) {
            const x = f32_sample[off..][0..unpr];
            const y = dequantized_buffer.items[0..unpr];
            Qd.row(quant_type, traits, quantized_buffer.items, x.ptr, y.ptr, val, n_per_row);

            var w_err: f64 = 0.0;
            var bias_num: f64 = 0.0;

            if (mval != null and act != null) {
                for (0..unpr) |j| {
                    const w: f64 = stdlib.libcxx.max(f32, 0.0, mval.?[j]);
                    const a: f64 = act.?[j];
                    const e = @as(f64, y[j]) - @as(f64, x[j]);
                    w_err += w * e * e;
                    bias_num += a * e;
                }
                w_err += bias_num * bias_num;
            } else if (mval != null) {
                for (0..unpr) |j| {
                    const w: f64 = stdlib.libcxx.max(f32, 0.0, mval.?[j]);
                    const e = @as(f64, y[j]) - @as(f64, x[j]);
                    w_err += w * e * e;
                }
            } else {
                for (0..unpr) |j| {
                    const e = @as(f64, y[j]) - @as(f64, x[j]);
                    w_err += e * e;
                }
            }

            const rsn = row_sq_norm[row_idx];
            const m_norm = if (rsn > epsilon) w_err / rsn else 0.0;
            slice_mse_norm.append(std.heap.c_allocator, if (std.math.isFinite(m_norm)) m_norm else lq_infinite) catch oom();

            off += unpr;
        }

        const nrows: f64 = @floatFromInt(t.ne[1]);
        total_wmse += trimmedMean(slice_mse_norm.items) * nrows;
    }

    qe.mse = total_wmse;
    qe.err = total_wmse;
    return qe;
}

// -----------------------------------------------------------------------------
// The search

/// A tensor score of the CNIF block: `tensor_score`.
const TensorScore = struct {
    name: []const u8,
    score: f32 = 0.0,
};

fn scoreLess(_: void, a: TensorScore, b: TensorScore) bool {
    return a.score < b.score or (a.score == b.score and std.mem.order(u8, a.name, b.name) == .lt);
}

fn nameLess(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn lessF32(_: void, a: f32, b: f32) bool {
    return a < b;
}

fn lessF64(_: void, a: f64, b: f64) bool {
    return a < b;
}

fn lessType(_: void, a: mod.impl.llama_c.enum_ggml_type, b: mod.impl.llama_c.enum_ggml_type) bool {
    return a < b;
}

fn paretoLess(_: void, a: TypeScores, b: TypeScores) bool {
    return a.bytes < b.bytes or (a.bytes == b.bytes and (a.err < b.err or (a.err == b.err and a.type < b.type)));
}

/// `tensor_upgrade`, ordered by score.
const TensorUpgrade = struct {
    index: c_int,
    next_choice: c_int,
    score: f64,
};

fn upgradeLess(_: void, a: TensorUpgrade, b: TensorUpgrade) bool {
    return a.score < b.score;
}

/// The `simplify_pareto` lambda: the candidates sorted by size, one per
/// size, those lowering the error, then their lower convex hull.
fn simplifyPareto(candidates: *Candidates) void {
    stdlib.libcxx.sort(TypeScores, candidates.items, {}, paretoLess);
    // `std::unique` on equal bytes.
    if (candidates.items.len != 0) {
        var w: usize = 1;
        for (candidates.items[1..]) |c| {
            if (c.bytes != candidates.items[w - 1].bytes) {
                candidates.items[w] = c;
                w += 1;
            }
        }
        candidates.shrinkRetainingCapacity(w);
    }

    var hull: usize = 0;
    var min_err: f64 = lq_infinite;
    for (0..candidates.items.len) |i| {
        const c = candidates.items[i];
        if (c.err < min_err) {
            min_err = c.err;
            candidates.items[hull] = c;
            hull += 1;
        }
    }
    candidates.shrinkRetainingCapacity(hull);

    if (candidates.items.len < 3) return;
    const Cross = struct {
        fn f(a: TypeScores, b: TypeScores, c: TypeScores) f64 {
            return (@as(f64, @floatFromInt(b.bytes)) - @as(f64, @floatFromInt(a.bytes))) * (c.err - a.err) -
                (@as(f64, @floatFromInt(c.bytes)) - @as(f64, @floatFromInt(a.bytes))) * (b.err - a.err);
        }
    };
    var convex: usize = 0;
    for (0..candidates.items.len) |i| {
        const c = candidates.items[i];
        while (convex >= 2 and Cross.f(candidates.items[convex - 2], candidates.items[convex - 1], c) <= epsilon) convex -= 1;
        candidates.items[convex] = c;
        convex += 1;
    }
    candidates.shrinkRetainingCapacity(convex);
}

/// A binary state file being read as `std::ifstream::read` reads it: a
/// short read copies what is there, fails the stream, and every later read
/// does nothing.
const StateReader = struct {
    data: []const u8,
    pos: usize = 0,
    ok: bool = true,

    fn read(self: *StateReader, dst: []u8) void {
        if (!self.ok) return;
        const n = @min(dst.len, self.data.len - self.pos);
        @memcpy(dst[0..n], self.data[self.pos..][0..n]);
        self.pos += n;
        if (n < dst.len) self.ok = false;
    }

    fn readInto(self: *StateReader, v: anytype) void {
        self.read(std.mem.asBytes(v));
    }
};

/// What every lambda of `target_bpw_type` captures.
const Search = struct {
    ml: *const mod.loader.Loader,
    qs: *mod.quant.State,
    tensors: []const *mod.loader.Weight,
    mapped: *const mod.quant.LayerMap,
    re_blk: *const mod.regex.Regex,
    values_data: ?*const SideData,
    activations_data: ?*const SideData,
    statistics_data: ?*const SideData,
    stats_schema: ?[]const [*:0]const u8,
    locked_tensors: ?*const TypeMap,

    interrupted: bool = false,
    interrupt_mutex: stdlib.sync.Mutex = .{},

    model_id: u64 = 0,
    checkpoint_file: std.ArrayList(u8) = .empty,
    /// The state file's choices, by tensor name; owns its keys and
    /// candidates.
    bpw_data: std.StringHashMapUnmanaged(TypeChoice) = .empty,
    /// The CNIF factor, by imatrix name; owns its keys.
    cnif_scores: std.StringHashMapUnmanaged(f32) = .empty,
    max_buf_worker: usize = 0,

    // The workers' shared state.
    idx: std.atomic.Value(usize) = .init(0),
    m_load: stdlib.sync.Mutex = .{},
    m_log: stdlib.sync.Mutex = .{},
    m_res: stdlib.sync.Mutex = .{},
    w_failed: std.atomic.Value(bool) = .init(false),
    w_exc: mod.impl.Exception = .{},
    w_thrown: bool = false,

    all_tensors: std.ArrayList(TypeChoice) = .empty,
    pinned_tensors: std.ArrayList(TypeChoice) = .empty,

    fn deinit(self: *Search) void {
        self.checkpoint_file.deinit(std.heap.c_allocator);
        var it = self.bpw_data.iterator();
        while (it.next()) |e| {
            std.heap.c_allocator.free(e.key_ptr.*);
            e.value_ptr.candidates.deinit(std.heap.c_allocator);
        }
        self.bpw_data.deinit(std.heap.c_allocator);
        var ci = self.cnif_scores.keyIterator();
        while (ci.next()) |k| std.heap.c_allocator.free(k.*);
        self.cnif_scores.deinit(std.heap.c_allocator);
        for (self.all_tensors.items) |*t| t.candidates.deinit(std.heap.c_allocator);
        self.all_tensors.deinit(std.heap.c_allocator);
        for (self.pinned_tensors.items) |*t| t.candidates.deinit(std.heap.c_allocator);
        self.pinned_tensors.deinit(std.heap.c_allocator);
    }

    fn checkpointZ(self: *Search) [:0]const u8 {
        self.checkpoint_file.append(std.heap.c_allocator, 0) catch oom();
        _ = self.checkpoint_file.pop();
        return self.checkpoint_file.items.ptr[0..self.checkpoint_file.items.len :0];
    }

    /// The `poll_interrupt` lambda.
    fn pollInterrupt(self: *Search) bool {
        const cb = self.qs.params.abort_callback orelse return false;
        self.interrupt_mutex.lock();
        defer self.interrupt_mutex.unlock();
        if (!self.interrupted) self.interrupted = cb(self.qs.params.abort_callback_data);
        return self.interrupted;
    }

    /// The `model_id` initializer: the metadata, the side data in name
    /// order, the schema and the pruned layers, through DJB2.
    fn computeModelId(self: *const Search) u64 {
        const meta_ctx = self.ml.meta.ctx;
        const sz = mod.impl.llama_c.gguf_get_meta_size(meta_ctx);
        const buf = std.heap.c_allocator.alloc(u8, sz) catch oom();
        defer std.heap.c_allocator.free(buf);
        mod.impl.llama_c.gguf_get_meta_data(meta_ctx, buf.ptr);
        var h = djb2(buf, 5381);

        const H = struct {
            fn bytes(hp: *u64, data: []const u8) void {
                hp.* = djb2(data, hp.*);
            }
            fn size(hp: *u64, n: u64) void {
                bytes(hp, std.mem.asBytes(&n));
            }
        };

        for ([_]?*const SideData{ self.values_data, self.activations_data, self.statistics_data }) |m| {
            const present: u8 = @intFromBool(m != null);
            H.bytes(&h, std.mem.asBytes(&present));
            const map = m orelse continue;

            // The maps have no fixed order.
            var names: std.ArrayList([]const u8) = .empty;
            defer names.deinit(std.heap.c_allocator);
            names.ensureTotalCapacity(std.heap.c_allocator, map.count()) catch oom();
            var it = map.iterator();
            while (it.next()) |e| names.appendAssumeCapacity(e.key);
            stdlib.libcxx.sort([]const u8, names.items, {}, nameLess);

            H.size(&h, names.items.len);
            for (names.items) |name| {
                const v = map.get(name).?.*;
                H.size(&h, name.len);
                H.bytes(&h, name);
                H.size(&h, v.len);
                H.bytes(&h, std.mem.sliceAsBytes(v));
            }
        }

        const has_schema: u8 = @intFromBool(self.stats_schema != null);
        H.bytes(&h, std.mem.asBytes(&has_schema));
        if (self.stats_schema) |schema| {
            H.size(&h, schema.len);
            for (schema) |name| {
                const s = std.mem.span(name);
                H.size(&h, s.len);
                H.bytes(&h, s);
            }
        }

        for (self.mapped.keys.items, self.mapped.vals.items) |blk, num| {
            const b: i32 = blk;
            H.bytes(&h, std.mem.asBytes(&b));
            H.size(&h, num.len);
            H.bytes(&h, num);
        }

        return h;
    }

    /// The checkpoint file's name, and the check that a named state file
    /// can be read or created.
    fn initCheckpoint(self: *Search, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        var hex: [17]u8 = undefined;
        _ = cfmt(&hex, "%016llx", .{@as(c_ulonglong, self.model_id)});
        const name_full: []const u8 = (try self.ml.meta.getKey([]const u8, .general_name, false, exc)) orelse "";
        // `name.erase(0, name.find_last_of('/') + 1)`
        const name = if (std.mem.findScalarLast(u8, name_full, '/')) |p| name_full[p + 1 ..] else name_full;
        const cf = &self.checkpoint_file;
        if (name.len == 0) {
            cf.appendSlice(std.heap.c_allocator, self.ml.getArchName()) catch oom();
        } else {
            for (name) |ch| cf.append(std.heap.c_allocator, if (ch == ' ') '_' else ch) catch oom();
        }
        cf.append(std.heap.c_allocator, '-') catch oom();
        cf.appendSlice(std.heap.c_allocator, std.mem.sliceTo(&hex, 0)) catch oom();
        cf.appendSlice(std.heap.c_allocator, ".bpw_state") catch oom();

        const state_file = self.qs.params.state_file orelse return;
        if (state_file[0] != 0) {
            cf.clearRetainingCapacity();
            cf.appendSlice(std.heap.c_allocator, std.mem.span(state_file)) catch oom();
        }
        const fname = self.checkpointZ();
        var f = stdlib.libc.fopen(fname.ptr, "rb");
        if (f == null and std.c._errno().* == @backingInt(std.c.E.NOENT)) {
            f = stdlib.libc.fopen(fname.ptr, "wbx");
            if (f == null) return exc.throw(.runtime_error, "{s}: failed to open {s}: {s}\n", .{ func, fname, std.mem.span(stdlib.errno.strerror(std.c._errno().*)) });
            _ = stdlib.libc.fclose(f);
            const rc = stdlib.fs.remove(fname);
            if (rc != 0) mod.impl.logWarn("%s: failed to remove %s: %s\n", .{ func, fname.ptr, stdlib.errno.strerror(rc) });
        } else {
            // `fgetc(f) != EOF || !ferror(f)`: one byte read, or a clean end.
            var byte: u8 = 0;
            const readable = f != null and (stdlib.libc.fread(&byte, 1, 1, f) == 1 or stdlib.libc.ferror(f) == 0);
            const err = std.c._errno().*;
            if (f != null) _ = stdlib.libc.fclose(f);
            if (!readable) return exc.throw(.runtime_error, "{s}: failed to open {s}: {s}\n", .{ func, fname, std.mem.span(stdlib.errno.strerror(err)) });
        }
    }

    /// The `save_state` lambda: every choice to a temporary file, renamed
    /// over the checkpoint.
    fn saveState(self: *Search, all_tensors: []const TypeChoice) void {
        const io = stdlib.file.defaultIo();
        const cp = self.checkpointZ();
        const tmp = std.mem.concat(std.heap.c_allocator, u8, &.{ cp, ".tmp" }) catch oom();
        defer std.heap.c_allocator.free(tmp);
        const tmpz = std.heap.c_allocator.dupeSentinel(u8, tmp, 0) catch oom();
        defer std.heap.c_allocator.free(tmpz);
        var ofs = stdlib.file.Out.create(io, tmp) catch {
            mod.impl.logWarn("\n\t%s: failed to save progress to %s (open error)\n", .{ func, tmpz.ptr });
            return;
        };
        var werr = false;
        const W = struct {
            fn put(o: *stdlib.file.Out, bad: *bool, v: anytype) void {
                if (bad.*) return;
                o.write(std.mem.asBytes(v)) catch {
                    bad.* = true;
                };
            }
        };
        W.put(&ofs, &werr, &state_magic);
        W.put(&ofs, &werr, &self.model_id);
        const n: u64 = all_tensors.len;
        W.put(&ofs, &werr, &n);
        for (all_tensors) |*tn| {
            const name = nameOf(tn.w.?.tensor);
            const len: u32 = @intCast(name.len);
            W.put(&ofs, &werr, &len);
            if (!werr) ofs.write(name) catch {
                werr = true;
            };

            const sz: u64 = tn.candidates.items.len;
            W.put(&ofs, &werr, &sz);
            W.put(&ofs, &werr, &tn.choice);
            W.put(&ofs, &werr, &tn.min_bpw);
            W.put(&ofs, &werr, &tn.max_bpw);
            const ne: u64 = tn.n_elements;
            W.put(&ofs, &werr, &ne);

            for (tn.candidates.items) |*c| {
                const tp: i32 = @bitCast(c.type);
                const bt: u64 = c.bytes;
                W.put(&ofs, &werr, &tp);
                W.put(&ofs, &werr, &c.bpw);
                W.put(&ofs, &werr, &bt);
                W.put(&ofs, &werr, &c.err);
            }
        }

        if (!ofs.closeChecked(io)) werr = true;
        if (werr) {
            _ = stdlib.fs.remove(tmp);
            mod.impl.logWarn("\n\t%s: failed to save progress to %s (write error)\n", .{ func, tmpz.ptr });
            return;
        }

        _ = stdlib.fs.remove(cp);
        if (stdlib.fs.rename(tmp, cp) != 0) {
            mod.impl.logWarn("\n\t%s: failed to save progress to %s (rename error), kept in %s\n", .{ func, cp.ptr, tmpz.ptr });
            return;
        }

        mod.impl.logInfo("\t%s: saved target progress for %zu tensors to %s\n", .{ func, all_tensors.len, cp.ptr });
    }

    fn clearBpwData(map: *std.StringHashMapUnmanaged(TypeChoice)) void {
        var it = map.iterator();
        while (it.next()) |e| {
            std.heap.c_allocator.free(e.key_ptr.*);
            e.value_ptr.candidates.deinit(std.heap.c_allocator);
        }
        map.clearRetainingCapacity();
    }

    /// The `load_state` lambda: the checkpoint's choices, or none when it
    /// is missing, another model's, or malformed.
    fn loadState(self: *Search) void {
        const io = stdlib.file.defaultIo();
        const cp = self.checkpointZ();
        const data = (stdlib.file.readStream(io, std.heap.c_allocator, cp) catch oom()) orelse return;
        defer std.heap.c_allocator.free(data);
        var ifs: StateReader = .{ .data = data };

        var magic: u64 = 0;
        var id: u64 = 0;
        ifs.readInto(&magic);
        ifs.readInto(&id);
        if (id != self.model_id) {
            mod.impl.logWarn("%s: state file does not match this model, imatrix or pruned layers, ignoring\n", .{func});
            return;
        }

        if (magic != state_magic) {
            mod.impl.logWarn("%s: invalid state file, ignoring\n", .{func});
            return;
        }

        var out: std.StringHashMapUnmanaged(TypeChoice) = .empty;
        var keep = false;
        defer if (!keep) {
            clearBpwData(&out);
            out.deinit(std.heap.c_allocator);
        };
        var n: u64 = 0;
        ifs.readInto(&n);
        var i: u64 = 0;
        while (i < n) : (i += 1) {
            if (!ifs.ok) break;
            var len: u32 = 0;
            ifs.readInto(&len);
            if (len >= mod.impl.llama_c.GGML_MAX_NAME) {
                mod.impl.logWarn("%s: state file name length exceeds limits, ignoring\n", .{func});
                return;
            }
            const name = std.heap.c_allocator.alloc(u8, len) catch oom();
            @memset(name, 0);
            var name_owned = true;
            defer if (name_owned) std.heap.c_allocator.free(name);
            ifs.read(name);

            var si: TypeChoice = .{};
            var cands_owned = true;
            defer if (cands_owned) si.candidates.deinit(std.heap.c_allocator);
            var sz: u64 = 0;
            ifs.readInto(&sz);
            if (!ifs.ok) break;
            if (sz == 0 or sz > quant_types.len) {
                mod.impl.logWarn("%s: candidate count out of range, ignoring state file\n", .{func});
                return;
            }
            ifs.readInto(&si.choice);
            ifs.readInto(&si.min_bpw);
            ifs.readInto(&si.max_bpw);
            var ne: u64 = 0;
            ifs.readInto(&ne);
            si.n_elements = @intCast(ne);

            si.candidates.resize(std.heap.c_allocator, @intCast(sz)) catch oom();
            for (si.candidates.items) |*cd| cd.* = .{};
            for (si.candidates.items) |*cd| {
                if (!ifs.ok) break;
                var t: i32 = 0;
                var b: u64 = 0;
                ifs.readInto(&t);
                if (!ifs.ok) break;
                if (std.mem.findScalar(mod.impl.llama_c.enum_ggml_type, &quant_types, @bitCast(t)) == null) {
                    mod.impl.logWarn("%s: candidate type is not in the selection pool, ignoring state file\n", .{func});
                    return;
                }
                cd.type = @bitCast(t);
                ifs.readInto(&cd.bpw);
                ifs.readInto(&b);
                cd.bytes = @intCast(b);
                ifs.readInto(&cd.err);
            }

            // `emplace`: the first of a repeated name stays.
            const gop = out.getOrPut(std.heap.c_allocator, name) catch oom();
            if (!gop.found_existing) {
                gop.value_ptr.* = si;
                name_owned = false;
                cands_owned = false;
            }
        }

        if (!ifs.ok) {
            mod.impl.logWarn("%s: state file truncated or read error, ignoring\n", .{func});
            return;
        }

        mod.impl.logInfo("\t%s: using %s (data for %zu tensors loaded)\n", .{ func, cp.ptr, @as(usize, out.count()) });
        clearBpwData(&self.bpw_data);
        self.bpw_data.deinit(std.heap.c_allocator);
        self.bpw_data = out;
        keep = true;
    }

    /// The `throw_if_aborted` lambda: on an interrupt, the progress is saved
    /// when a state file is named, then `interrupted` is thrown.
    fn throwIfAborted(self: *Search, all_tensors: []const TypeChoice, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        if (!self.interrupted) return;
        if (self.qs.params.state_file != null) {
            if (self.qs.has_ignored_types) {
                mod.impl.logWarn("\n\t%s: interrupted; state checkpoint is not written while --target-exclude is active\n", .{func});
            } else {
                mod.impl.logInfo("\n\t%s: interrupted, saving progress for %zu tensors to %s\n", .{ func, all_tensors.len, self.checkpointZ().ptr });
                self.saveState(all_tensors);
            }
        } else {
            mod.impl.logInfo("\n\t%s: interrupted\n", .{func});
        }
        return exc.throw(.runtime_error, "interrupted", .{});
    }

    fn isLocked(self: *const Search, name: []const u8) bool {
        const lt = self.locked_tensors orelse return false;
        return lt.get(name) != null;
    }

    /// The CNIF block: each tensor's centred, normalized importance factor
    /// from its activation statistics.
    fn computeCnif(self: *Search, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const energy_i = 0;
        const h_norm_i = 1;
        const l2_dist_i = 2;
        const cossim_i = 3;
        const pcc_i = 4;
        const stat_names = [_][]const u8{ "sum_sq", "h_norm", "l2_dist", "cossim", "pearson" };
        var stat_pos: [stat_names.len]usize = @splat(0);
        var min_stats: usize = 0;
        var use_cnif = self.statistics_data != null and self.statistics_data.?.count() != 0;
        var i: usize = 0;
        while (use_cnif and i < stat_names.len) : (i += 1) {
            const n: usize = if (self.stats_schema) |s| s.len else 0;
            var p: usize = 0;
            while (p < n and !std.mem.eql(u8, std.mem.span(self.stats_schema.?[p]), stat_names[i])) p += 1;
            if (p == n) {
                var nb: [16]u8 = undefined;
                mod.impl.logWarn("%s: statistics have no %s metric, skipping CNIF; model quality may be compromised\n", .{ func, cfmt(&nb, "%.*s", .{ @as(c_int, @intCast(stat_names[i].len)), stat_names[i].ptr }).ptr });
                use_cnif = false;
            }
            stat_pos[i] = p;
            min_stats = @max(min_stats, p + 1);
        }

        if (!use_cnif) return;

        var mse_scores: std.ArrayList(TensorScore) = .empty;
        var wce_scores: std.ArrayList(TensorScore) = .empty;
        var names: std.ArrayList([]u8) = .empty;
        defer {
            mse_scores.deinit(std.heap.c_allocator);
            wce_scores.deinit(std.heap.c_allocator);
            for (names.items) |nm| std.heap.c_allocator.free(nm);
            names.deinit(std.heap.c_allocator);
        }
        self.cnif_scores.ensureTotalCapacity(std.heap.c_allocator, @intCast(self.tensors.len)) catch oom();

        for (self.tensors) |tw| {
            const tensor = tw.tensor;
            if (!canQuantize(self.qs, tensor)) continue;

            const name = try mod.quant.remapImatrix(self.re_blk, nameOf(tensor), self.mapped, exc);
            names.append(std.heap.c_allocator, name) catch oom();
            const ts_ptr = self.statistics_data.?.get(name) orelse continue;
            const ts = ts_ptr.*;
            if (ts.len < min_stats) continue;

            // Heads have no previous-layer counterpart: they stay out of the
            // pool, at 1.0.
            if (mod.quant.nameMatchTokenEmbd(nameOf(tensor)) or mod.quant.nameMatchOutputWeight(nameOf(tensor))) continue;

            const h_norm: f32 = if (std.math.isFinite(ts[stat_pos[h_norm_i]])) stdlib.libcxx.clamp(f32, ts[stat_pos[h_norm_i]], 0.0, 100.0) else 100.0;
            const concentration = 1.0 - h_norm / 100.0;
            const energy: f32 = if (std.math.isFinite(ts[stat_pos[energy_i]])) stdlib.libcxx.max(f32, 0.0, ts[stat_pos[energy_i]]) else 0.0;
            const l2_dist: f32 = if (std.math.isFinite(ts[stat_pos[l2_dist_i]])) stdlib.libcxx.max(f32, 0.0, ts[stat_pos[l2_dist_i]]) else 0.0;
            const rel_l2: f32 = @floatCast(@as(f64, l2_dist) / (@as(f64, @sqrt(energy)) + epsilon));
            const density = rel_l2 / (1.0 + rel_l2);
            const fragility = 0.5 * (corrError(ts[stat_pos[cossim_i]]) + corrError(ts[stat_pos[pcc_i]]));

            const n_per_row = tensor.ne[0];
            const ne2: i64 = if (tensor.ne[2] > 0) tensor.ne[2] else 1;
            const has_vals = hasSideData(self.values_data, name, ne2, n_per_row);
            const has_acts = hasSideData(self.activations_data, name, ne2, n_per_row);
            const use_wce = has_vals and has_acts and isAngleSensitive(name);

            // Tuned for low bitrates (<= 4.5 bits).
            const score: f32 = if (use_wce)
                0.75 * concentration + 0.15 * density + 0.10 * fragility
            else
                0.40 * concentration + 0.35 * density + 0.25 * fragility;

            const scores = if (use_wce) &wce_scores else &mse_scores;
            scores.append(std.heap.c_allocator, .{ .name = name, .score = score }) catch oom();
        }

        self.cnif(mse_scores.items, 0.40);
        self.cnif(wce_scores.items, 0.25);
    }

    fn setCnif(self: *Search, name: []const u8, v: f32) void {
        const gop = self.cnif_scores.getOrPut(std.heap.c_allocator, name) catch oom();
        if (!gop.found_existing) gop.key_ptr.* = std.heap.c_allocator.dupe(u8, name) catch oom();
        gop.value_ptr.* = v;
    }

    /// The `rank` lambda: tied scores share a rank, mapped to
    /// `exp(beta * (2p - 1))`.
    fn rank(self: *Search, scores: []TensorScore, beta: f32) void {
        if (scores.len == 0) return;
        stdlib.libcxx.sort(TensorScore, scores, {}, scoreLess);
        if (scores.len == 1) {
            self.setCnif(scores[0].name, 1.0);
            return;
        }

        var i: usize = 0;
        while (i < scores.len) {
            var j = i + 1;
            while (j < scores.len and @abs(scores[j].score - scores[i].score) <= 1e-6) j += 1;

            const p: f32 = 0.5 * @as(f32, @floatFromInt(i + j - 1)) / @as(f32, @floatFromInt(scores.len - 1));
            const scale = stdlib.libm.expf(beta * (2.0 * p - 1.0));
            for (scores[i..j]) |s| self.setCnif(s.name, scale);
            i = j;
        }
    }

    /// The `cnif` lambda: robust z-scores through the median absolute
    /// deviation, ranks when there are too few scores or no spread.
    fn cnif(self: *Search, scores: []TensorScore, beta: f32) void {
        const min_scores = 8;
        const eps: f32 = 1e-6;
        // Median absolute deviation estimator for normal distributions.
        const mad_factor: f32 = 1.4826;

        if (scores.len < min_scores) {
            self.rank(scores, beta);
            return;
        }

        stdlib.libcxx.sort(TensorScore, scores, {}, scoreLess);

        const M = struct {
            fn median(v: anytype, comptime get: anytype) f32 {
                const mid = v.len / 2;
                if (v.len % 2 != 0) return get(v[mid]);
                return 0.5 * (get(v[mid - 1]) + get(v[mid]));
            }
            fn score(s: TensorScore) f32 {
                return s.score;
            }
            fn id(x: f32) f32 {
                return x;
            }
        };

        const med = M.median(scores, M.score);
        const deviations = std.heap.c_allocator.alloc(f32, scores.len) catch oom();
        defer std.heap.c_allocator.free(deviations);
        for (scores, deviations) |s, *d| d.* = @abs(s.score - med);

        stdlib.libcxx.sort(f32, deviations, {}, lessF32);
        const mad = M.median(deviations, M.id);
        if (mad <= eps) {
            self.rank(scores, beta);
            return;
        }

        const inv_scale = 1.0 / (mad_factor * mad + eps);
        for (scores) |s| {
            const z = stdlib.libcxx.clamp(f32, (s.score - med) * inv_scale, -4.0, 4.0);
            self.setCnif(s.name, stdlib.libm.expf(beta * stdlib.libm.tanhf(0.8 * z)));
        }
    }

    /// The thread-local buffers of a worker.
    const Buffers = struct {
        thread_local_buffer: std.ArrayList(u8) = .empty,
        f32_sample: std.ArrayList(f32) = .empty,
        smoothed_sample: std.ArrayList(f32) = .empty,
        val_cache: std.ArrayList(f32) = .empty,
        act_cache: std.ArrayList(f32) = .empty,

        fn deinit(self: *Buffers) void {
            self.thread_local_buffer.deinit(std.heap.c_allocator);
            self.f32_sample.deinit(std.heap.c_allocator);
            self.smoothed_sample.deinit(std.heap.c_allocator);
            self.val_cache.deinit(std.heap.c_allocator);
            self.act_cache.deinit(std.heap.c_allocator);
        }
    };

    /// The fallback candidate of a tensor left with none: its own type.
    fn ownTypeCandidate(tensor: *const mod.impl.llama_c.ggml_tensor, n_elements: usize) TypeScores {
        var fb: TypeScores = .{};
        fb.type = tensor.type;
        fb.bytes = mod.impl.llama_c.ggml_nbytes(tensor);
        fb.bpw = @as(f32, @floatFromInt(fb.bytes)) * 8.0 / @as(f32, @floatFromInt(n_elements));
        return fb;
    }

    /// The `prepare_broadcast` lambda: side data per slice, a single row
    /// repeated for every slice, or none on a size mismatch.
    fn prepareBroadcast(self: *Search, src: ?[]const f32, ne2: i64, n_per_row: i64, storage: *std.ArrayList(f32), name: [:0]const u8) ?[*]const f32 {
        const s = src orelse return null;
        const unpr: usize = @intCast(n_per_row);
        const req = @as(usize, @intCast(ne2)) * unpr;
        if (s.len == req) return s.ptr;
        if (s.len == unpr) {
            storage.resize(std.heap.c_allocator, req) catch oom();
            for (0..@intCast(ne2)) |k| @memcpy(storage.items[k * unpr ..][0..unpr], s[0..unpr]);
            return storage.items.ptr;
        }
        self.m_log.lock();
        defer self.m_log.unlock();
        mod.impl.logWarn("%s: side data mismatch for %s\n", .{ func, name.ptr });
        return null;
    }

    /// The `process_tensor` lambda: one tensor's Pareto-reduced candidates,
    /// from the state file when it has them; null when interrupted.
    fn processTensor(self: *Search, tw: *const mod.loader.Weight, bufs: *Buffers, exc: *mod.impl.Exception) mod.impl.Thrown!?TypeChoice {
        const tensor = tw.tensor;
        const name = nameOf(tensor);
        if (self.pollInterrupt()) return null;

        const remapped_name = try mod.quant.remapImatrix(self.re_blk, name, self.mapped, exc);
        defer std.heap.c_allocator.free(remapped_name);

        // The state file's.
        if (self.bpw_data.getPtr(name)) |cached| {
            var tc: TypeChoice = .{};
            tc.w = tw;
            tc.candidates = cached.candidates.clone(std.heap.c_allocator) catch oom();
            errdefer tc.candidates.deinit(std.heap.c_allocator);
            tc.choice = cached.choice;
            tc.min_bpw = cached.min_bpw;
            tc.max_bpw = cached.max_bpw;
            tc.n_elements = if (cached.n_elements != 0) cached.n_elements else @intCast(mod.impl.llama_c.ggml_nelements(tensor));
            // Without the excluded types.
            if (self.qs.has_ignored_types) {
                var w: usize = 0;
                for (tc.candidates.items) |c| {
                    const v: c_int = @bitCast(c.type);
                    if (v >= 0 and v < mod.impl.llama_c.GGML_TYPE_COUNT and self.qs.ignored(c.type)) continue;
                    tc.candidates.items[w] = c;
                    w += 1;
                }
                tc.candidates.shrinkRetainingCapacity(w);

                if (tc.candidates.items.len == 0) {
                    // Locked tensors are exempt.
                    if (!self.isLocked(name)) {
                        return exc.throw(.runtime_error, "{s}: tensor '{s}' has {d} quant type candidates left after --target-exclude\n", .{ func, name, tc.candidates.items.len });
                    }
                    tc.candidates.append(std.heap.c_allocator, ownTypeCandidate(tensor, tc.n_elements)) catch oom();
                }

                tc.choice = 0;
            }

            return tc;
        }

        {
            self.m_log.lock();
            defer self.m_log.unlock();
            mod.impl.logInfo("\t%s: - processing tensor %45s \t(%12lld elements)\n", .{ func, name.ptr, @as(c_longlong, mod.impl.llama_c.ggml_nelements(tensor)) });
        }

        const tensor_nbytes = mod.impl.llama_c.ggml_nbytes(tensor);
        const row_nbytes = mod.impl.llama_c.ggml_row_size(tensor.type, tensor.ne[0]);
        const stream_rows = !self.ml.use_mmap and tensor_nbytes > self.max_buf_worker;

        // `tensor->data` while the tensor is processed; the C++ sets it on
        // the tensor and restores it on return, nothing else reads it.
        var tensor_data: ?*const anyopaque = null;
        if (!stream_rows) {
            if (!self.ml.use_mmap and bufs.thread_local_buffer.items.len < tensor_nbytes) bufs.thread_local_buffer.resize(std.heap.c_allocator, tensor_nbytes) catch oom();
            const buf: ?*anyopaque = if (bufs.thread_local_buffer.capacity == 0) null else @ptrCast(bufs.thread_local_buffer.items.ptr);
            self.m_load.lock();
            defer self.m_load.unlock();
            tensor_data = try self.ml.loadDataRange(tw, 0, tensor_nbytes, buf, exc);
        } else if (bufs.thread_local_buffer.items.len < row_nbytes) {
            bufs.thread_local_buffer.resize(std.heap.c_allocator, row_nbytes) catch oom();
        }

        // Sampling.
        const n_per_row = tensor.ne[0];
        const unpr: usize = @intCast(n_per_row);
        const nrows_total = tensor.ne[1];
        const ne2: i64 = if (tensor.ne[2] > 0) tensor.ne[2] else 1;

        // `sample_count`: the rows to sample by shape and slice count.
        const rows_to_sample: i64 = blk: {
            const has_acts = self.activations_data != null;
            const k_scale: f64 = 1.0;
            const tensor_budget = (if (has_acts) @as(f64, 1.0) else 0.5) * k_scale * 1024.0 * 1024.0;
            // More rows for large tensors.
            const scale = stdlib.libcxx.clamp(f64, @sqrt(stdlib.libcxx.max(f64, 1.0, @floatFromInt(nrows_total)) / 4096.0), 0.5, 2.0);
            const slice_budget = tensor_budget * scale / @as(f64, @floatFromInt(@max(@as(i64, 1), ne2)));
            const min_r: i64 = (if (has_acts) @as(i64, 512) else 256) * @as(i64, @intFromFloat(k_scale));
            const max_r: i64 = 4096 * @as(i64, @intFromFloat(k_scale));
            var tr = llround(slice_budget / @as(f64, @floatFromInt(@max(@as(i64, 1), n_per_row))));
            tr = @max(min_r, @min(tr, @min(nrows_total, max_r)));
            if (nrows_total <= min_r * 2) tr = nrows_total;
            break :blk tr;
        };
        bufs.f32_sample.clearRetainingCapacity();
        const rows_sample = std.heap.c_allocator.alloc(i64, @intCast(ne2)) catch oom();
        defer std.heap.c_allocator.free(rows_sample);
        @memset(rows_sample, 0);

        // Populate the sample.
        {
            const src_type = tensor.type;
            const traits = mod.impl.llama_c.ggml_get_type_traits(src_type);

            var slice: i64 = 0;
            while (slice < ne2) : (slice += 1) {
                var rng = stdlib.libcxx.Mt19937.init(@truncate(djb2(name, 5381) ^ hash_magic ^ @as(u64, @bitCast(slice))));
                const limit: i64 = @max(1, @min(nrows_total, rows_to_sample));
                const stride = @as(f64, @floatFromInt(nrows_total)) / @as(f64, @floatFromInt(limit));
                const off: i64 = if (stride > 1.0) stdlib.libcxx.uniformInt(i64, &rng, 0, @as(i64, @intFromFloat(stride)) - 1) else 0;

                var count: i64 = 0;
                var i: i64 = 0;
                while (i < limit) : (i += 1) {
                    const r = off + llround(@as(f64, @floatFromInt(i)) * stride);
                    if (r >= nrows_total) break;

                    // `load_row`
                    const offs = (@as(usize, @bitCast(slice)) *% @as(usize, @bitCast(tensor.ne[1])) +% @as(usize, @bitCast(r))) *% row_nbytes;
                    const src: [*]const u8 = if (!stream_rows)
                        @as([*]const u8, @ptrCast(tensor_data.?)) + offs
                    else src: {
                        self.m_load.lock();
                        defer self.m_load.unlock();
                        break :src @ptrCast((try self.ml.loadDataRange(tw, offs, row_nbytes, @ptrCast(bufs.thread_local_buffer.items.ptr), exc)).?);
                    };

                    const dst = bufs.f32_sample.addManyAsSlice(std.heap.c_allocator, unpr) catch oom();
                    const nels: i64 = @as(c_int, @truncate(n_per_row));
                    if (src_type == mod.impl.llama_c.GGML_TYPE_F32) {
                        @memcpy(std.mem.sliceAsBytes(dst), src[0 .. unpr * @sizeOf(f32)]);
                    } else if (src_type == mod.impl.llama_c.GGML_TYPE_F16) {
                        mod.impl.llama_c.ggml_fp16_to_fp32_row(@ptrCast(@alignCast(src)), dst.ptr, nels);
                    } else if (src_type == mod.impl.llama_c.GGML_TYPE_BF16) {
                        mod.impl.llama_c.ggml_bf16_to_fp32_row(@ptrCast(@alignCast(src)), dst.ptr, nels);
                    } else if (traits != null and traits.*.to_float != null) {
                        traits.*.to_float.?(src, dst.ptr, nels);
                    } else {
                        return exc.throw(.runtime_error, "unsupported source type {s} for sampling", .{std.mem.span(mod.impl.llama_c.ggml_type_name(src_type))});
                    }

                    count += 1;
                }

                rows_sample[@intCast(slice)] = count;
            }
        }

        bufs.smoothed_sample.clearRetainingCapacity();
        const is_outlier_heavy = contains(remapped_name, "ffn_down");
        if (is_outlier_heavy) outlierSmoothing(bufs.f32_sample.items, &bufs.smoothed_sample, rows_to_sample * ne2, n_per_row);

        // The side data.
        const val_raw: ?[]const f32 = if (self.values_data) |m| (if (m.get(remapped_name)) |v| v.* else null) else null;
        const act_raw: ?[]const f32 = if (self.activations_data) |m| (if (m.get(remapped_name)) |v| v.* else null) else null;

        const val_vec_ptr = self.prepareBroadcast(val_raw, ne2, n_per_row, &bufs.val_cache, name);
        const act_vec_ptr = self.prepareBroadcast(act_raw, ne2, n_per_row, &bufs.act_cache, name);

        // Each row-slice capped (winsorized) at exp(med + 4 * 1.4826 * mad)
        // of ln(val): the activation-side equivalent of the weights' clip.
        var val_metric: std.ArrayList(f32) = .empty;
        defer val_metric.deinit(std.heap.c_allocator);
        var ptr_val_metric: ?[*]const f32 = null;
        if (val_vec_ptr) |vv| {
            val_metric.appendSlice(std.heap.c_allocator, vv[0 .. @as(usize, @intCast(ne2)) * unpr]) catch oom();
            var scratch: std.ArrayList(f32) = .empty;
            defer scratch.deinit(std.heap.c_allocator);
            var s: i64 = 0;
            while (s < ne2) : (s += 1) {
                const vrow = vv + @as(usize, @intCast(s)) * unpr;
                scratch.clearRetainingCapacity();
                for (0..unpr) |j| {
                    const v = vrow[j];
                    if (v > 0.0) scratch.append(std.heap.c_allocator, stdlib.libm.logf(v)) catch oom();
                }

                // Too few positive entries: left untouched.
                if (scratch.items.len < 8 or scratch.items.len < unpr / 2) continue;
                const mid = scratch.items.len / 2;
                stdlib.libcxx.nthElement(f32, scratch.items, mid);
                const med = scratch.items[mid];
                for (scratch.items) |*d| d.* = @abs(d.* - med);
                stdlib.libcxx.nthElement(f32, scratch.items, mid);
                const mad = scratch.items[mid];
                // Abnormal row stats: left untouched.
                if (mad <= 1e-6 * stdlib.libcxx.max(f32, 1.0, @abs(med))) continue;
                const cap = stdlib.libm.expf(med + 4.0 * 1.4826 * mad);
                const dst = val_metric.items[@as(usize, @intCast(s)) * unpr ..][0..unpr];
                for (dst) |*d| d.* = stdlib.libcxx.min(f32, d.*, cap);
            }

            ptr_val_metric = val_metric.items.ptr;
        }

        const use_wce = val_vec_ptr != null and act_vec_ptr != null and isAngleSensitive(remapped_name);

        // The reference stats.
        var ref_wce: std.ArrayList(f64) = .empty;
        defer ref_wce.deinit(std.heap.c_allocator);
        var ref_mse: std.ArrayList(f64) = .empty;
        defer ref_mse.deinit(std.heap.c_allocator);
        var total_rows_sampled: usize = 0;
        for (rows_sample) |r| total_rows_sampled +%= @bitCast(r);

        if (use_wce) {
            ref_wce.ensureTotalCapacity(std.heap.c_allocator, total_rows_sampled) catch oom();
            var off: usize = 0;
            var s: i64 = 0;
            while (s < ne2) : (s += 1) {
                const rs = rows_sample[@intCast(s)];
                if (rs == 0) continue;
                const v = offset(ptr_val_metric, s * n_per_row);
                var r: i64 = 0;
                while (r < rs) : (r += 1) {
                    const wx = bufs.f32_sample.items[off..][0..unpr];
                    var norm_x: f64 = 0.0;
                    for (0..unpr) |j| {
                        const w: f64 = if (v) |vp| stdlib.libcxx.max(f32, 0.0, vp[j]) else 1.0;
                        norm_x += @as(f64, wx[j]) * @as(f64, wx[j]) * w;
                    }
                    ref_wce.append(std.heap.c_allocator, norm_x) catch oom();
                    off += unpr;
                }
            }
        } else {
            ref_mse.ensureTotalCapacity(std.heap.c_allocator, total_rows_sampled) catch oom();
            const has_acts = act_vec_ptr != null;
            const has_vals = val_vec_ptr != null;

            var off: usize = 0;
            var s: i64 = 0;
            while (s < ne2) : (s += 1) {
                const rs = rows_sample[@intCast(s)];
                const val = if (has_vals) offset(ptr_val_metric, s * n_per_row) else null;
                const act = if (has_acts) offset(act_vec_ptr, s * n_per_row) else null;
                var r: i64 = 0;
                while (r < rs) : (r += 1) {
                    const x = bufs.f32_sample.items[off..][0..unpr];
                    var sum: f64 = 0.0;
                    var bias_sum: f64 = 0.0;
                    if (val != null and act != null) {
                        for (0..unpr) |j| {
                            const act_j: f64 = act.?[j];
                            const variance = stdlib.libcxx.max(f64, 0.0, @as(f64, val.?[j]) - act_j * act_j);
                            sum += variance * x[j] * x[j];
                            bias_sum += act_j * x[j];
                        }
                        sum += bias_sum * bias_sum;
                    } else if (val != null) {
                        for (0..unpr) |j| sum += stdlib.libcxx.max(f32, 0.0, val.?[j]) * x[j] * x[j];
                    } else {
                        for (0..unpr) |j| sum += x[j] * x[j];
                    }

                    ref_mse.append(std.heap.c_allocator, sum) catch oom();
                    off += unpr;
                }
            }
        }

        var kappa_factor: f32 = 1.0;
        if (self.statistics_data != null and self.statistics_data.?.count() != 0) {
            const kappa_raw = randomizedSvdConditionNumber(bufs.f32_sample.items, n_per_row, @bitCast(total_rows_sampled));
            kappa_factor = squashKappa(kappa_raw);
        }

        // The candidates.
        var valid_types: std.ArrayList(mod.impl.llama_c.enum_ggml_type) = .empty;
        defer valid_types.deinit(std.heap.c_allocator);
        var max_row_sz: usize = 0;
        const valid_matrix = val_vec_ptr != null;

        for (quant_types) |t| {
            if (isIq(t) and !valid_matrix) continue;
            if (self.qs.ignored(t)) continue;
            const compat = try makeCompatible(tensor, t, exc);
            if (self.qs.ignored(compat)) continue;
            if (!isCompatible(tensor, compat)) continue;
            valid_types.append(std.heap.c_allocator, compat) catch oom();
            max_row_sz = @max(max_row_sz, mod.impl.llama_c.ggml_row_size(compat, n_per_row));
        }

        stdlib.libcxx.sort(mod.impl.llama_c.enum_ggml_type, valid_types.items, {}, lessType);
        if (valid_types.items.len != 0) {
            var w: usize = 1;
            for (valid_types.items[1..]) |t| {
                if (t != valid_types.items[w - 1]) {
                    valid_types.items[w] = t;
                    w += 1;
                }
            }
            valid_types.shrinkRetainingCapacity(w);
        }

        // Their evaluation.
        var evaluations: std.ArrayList(TypeScores) = .empty;
        defer evaluations.deinit(std.heap.c_allocator);
        var q_buf: std.ArrayList(u8) = .empty;
        defer q_buf.deinit(std.heap.c_allocator);
        var dq_buf: std.ArrayList(f32) = .empty;
        defer dq_buf.deinit(std.heap.c_allocator);

        var cnif_score: f32 = 1.0;
        if (self.cnif_scores.get(remapped_name)) |v| cnif_score = v;
        const scaling_factor = cnif_score * kappa_factor;
        const ip_sensitive = isInnerProductSensitive(remapped_name);

        for (valid_types.items) |vt| {
            if (self.pollInterrupt()) return null;
            const ptr_ref_wce: ?[]const f64 = if (use_wce and ref_wce.items.len != 0) ref_wce.items else null;
            const ptr_ref_mse: ?[]const f64 = if (!use_wce and ref_mse.items.len != 0) ref_mse.items else null;
            const bpw: f32 = @as(f32, @floatFromInt(mod.impl.llama_c.ggml_type_size(vt))) * 8.0 / @as(f32, @floatFromInt(mod.impl.llama_c.ggml_blck_size(vt)));
            const eval_sample = if (is_outlier_heavy and bpw < 3.0) bufs.smoothed_sample.items else bufs.f32_sample.items;

            const qe = computeQuantError(tensor, vt, eval_sample, rows_sample, val_vec_ptr, act_vec_ptr, &q_buf, &dq_buf, ptr_ref_wce, ptr_ref_mse, ptr_val_metric);

            var err = qe.err;
            // Inner-product sensitive tensors weigh more at low bpw.
            if (ip_sensitive) err *= 1.0 + 0.5 * stdlib.libm.powf(2.0, 3.0 - bpw);

            evaluations.append(std.heap.c_allocator, .{
                .type = vt,
                .bpw = @floatCast(tensorBpw(tensor, vt)),
                .bytes = tensorBytes(tensor, vt),
                .err = err * scaling_factor,
                .mse = qe.mse,
                .wce = qe.wce,
            }) catch oom();
        }

        var ch: TypeChoice = .{};
        ch.w = tw;
        ch.n_elements = @intCast(mod.impl.llama_c.ggml_nelements(tensor));
        errdefer ch.candidates.deinit(std.heap.c_allocator);

        for (evaluations.items) |ev| {
            if (ev.bytes == 0) continue;
            ch.candidates.append(std.heap.c_allocator, ev) catch oom();
        }

        if (ch.candidates.items.len == 0) {
            if (self.qs.has_ignored_types and !self.isLocked(name)) {
                return exc.throw(.runtime_error, "{s}: tensor '{s}' has {d} quant type candidates left after --target-exclude\n", .{ func, name, ch.candidates.items.len });
            }
            ch.candidates.append(std.heap.c_allocator, ownTypeCandidate(tensor, ch.n_elements)) catch oom();
        }

        simplifyPareto(&ch.candidates);
        ch.choice = 0;
        ch.min_bpw = ch.candidates.items[0].bpw;
        ch.max_bpw = ch.candidates.items[ch.candidates.items.len - 1].bpw;
        return ch;
    }

    /// A worker of the parallel scoring: tensors taken in turn until none
    /// is left, the first failure kept for the caller.
    fn worker(self: *Search) void {
        var bufs: Buffers = .{};
        defer bufs.deinit();
        var exc: mod.impl.Exception = .{};
        self.workerLoop(&bufs, &exc) catch {
            self.m_res.lock();
            defer self.m_res.unlock();
            if (!self.w_failed.swap(true, .seq_cst)) {
                self.w_exc = exc;
                self.w_thrown = true;
            }
        };
    }

    fn workerLoop(self: *Search, bufs: *Buffers, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        while (true) {
            if (self.w_failed.load(.monotonic) or self.pollInterrupt()) break;
            const cur = self.idx.fetchAdd(1, .seq_cst);
            if (cur >= self.tensors.len) break;
            if (!canQuantize(self.qs, self.tensors[cur].tensor)) continue;

            const res = try self.processTensor(self.tensors[cur], bufs, exc);
            if (res) |r| {
                self.m_res.lock();
                defer self.m_res.unlock();
                self.all_tensors.append(std.heap.c_allocator, r) catch oom();
            } else {
                break;
            }
        }
    }

    /// The `build_mix` lambda: every scored tensor's chosen type, logged in
    /// file order.
    fn buildMix(self: *Search) TypeMap {
        var quant_mix: TypeMap = .empty;
        var optimized: std.StringHashMapUnmanaged(*const TypeChoice) = .empty;
        defer optimized.deinit(std.heap.c_allocator);
        var pinned: std.StringHashMapUnmanaged(*const TypeChoice) = .empty;
        defer pinned.deinit(std.heap.c_allocator);
        for (self.all_tensors.items) |*tn| optimized.put(std.heap.c_allocator, nameOf(tn.w.?.tensor), tn) catch oom();
        for (self.pinned_tensors.items) |*tn| pinned.put(std.heap.c_allocator, nameOf(tn.w.?.tensor), tn) catch oom();

        mod.impl.logInfo("\t%s: tensor quantization mix:\n", .{func});
        for (self.tensors) |tn| {
            const name = nameOf(tn.tensor);

            const pd = pinned.get(name);
            const is_pinned = pd != null;
            const tn_ptr: ?*const TypeChoice = pd orelse optimized.get(name);

            if (tn_ptr) |tp| {
                const choice = tp.cur();
                mod.impl.logInfo("\t%s: %45s %s\t%8s, \t%1.4f bpw,\terror: %.4f%s\n", .{
                    func,
                    name.ptr,
                    @as([*:0]const u8, if (tp.boost > 1.0) "⬆︎" else "-"),
                    mod.impl.llama_c.ggml_type_name(choice.type),
                    @as(f64, choice.bpw),
                    choice.err,
                    @as([*:0]const u8, if (is_pinned) " (pinned)" else ""),
                });

                quant_mix.put(std.heap.c_allocator, name, choice.type) catch oom();
            }
        }

        return quant_mix;
    }

    /// The `lagrangian_relaxation` lambda: each tensor's best candidate at
    /// the penalty `mu` per bit, boosted tensors penalized less.
    fn lagrangian(self: *const Search, mu: f64, choices: *std.ArrayList(c_int), bytes: *usize, cost: *f64) void {
        choices.resize(std.heap.c_allocator, self.all_tensors.items.len) catch oom();
        bytes.* = 0;
        cost.* = 0.0;
        for (self.all_tensors.items, 0..) |*tn, i| {
            const eff_mu = mu / tn.boost;
            var best: usize = 0;
            var j: usize = 1;
            while (j < tn.candidates.items.len) : (j += 1) {
                const cj = tn.candidates.items[j];
                const cb = tn.candidates.items[best];
                const lr = (cj.err - cb.err) + eff_mu * (@as(f64, @floatFromInt(cj.bytes)) - @as(f64, @floatFromInt(cb.bytes))) * 8.0;
                if (lr < -epsilon or (@abs(lr) <= epsilon and cj.bytes < cb.bytes)) best = j;
            }

            choices.items[i] = @intCast(best);
            bytes.* += tn.candidates.items[best].bytes;
            cost.* += tn.candidates.items[best].err;
        }
    }

    fn currentBytes(self: *const Search) usize {
        var cb: usize = 0;
        for (self.all_tensors.items) |*tn| cb += tn.cur().bytes;
        return cb;
    }

    fn totalCost(self: *const Search) f64 {
        var cost: f64 = 0.0;
        for (self.all_tensors.items) |*tn| cost += tn.boost * tn.cur().err;
        return cost;
    }

    fn setChoices(self: *Search, ch: []const c_int) void {
        for (self.all_tensors.items, ch) |*tn, c| tn.choice = c;
    }

    const UpgradeQueue = stdlib.libcxx.PriorityQueue(TensorUpgrade, void, upgradeLess);

    /// The `push_next` lambda of `allocate_remaining`.
    fn pushNext(self: *const Search, queue: *UpgradeQueue, i: usize) void {
        const tn = &self.all_tensors.items[i];
        const next = tn.choice + 1;
        if (next < @as(c_int, @intCast(tn.candidates.items.len))) {
            const err = stdlib.libcxx.max(f64, 0.0, tn.cur().err - tn.at(next).err);
            const bytes: f64 = @floatFromInt(tn.at(next).bytes -% tn.cur().bytes);
            if (bytes > epsilon) {
                var ratio = err / bytes;
                // Boosted tensors get a higher priority.
                ratio *= tn.boost;
                queue.push(std.heap.c_allocator, .{ .index = @intCast(i), .next_choice = next, .score = ratio }) catch oom();
            }
        }
    }

    /// The `allocate_remaining` lambda: greedy upgrades while the budget
    /// allows, best error per byte first.
    fn allocateRemaining(self: *Search, budget: usize) void {
        var cb = self.currentBytes();
        var queue: UpgradeQueue = .{ .ctx = {} };
        defer queue.deinit(std.heap.c_allocator);

        for (0..self.all_tensors.items.len) |i| self.pushNext(&queue, i);

        while (!queue.empty()) {
            const top = queue.pop();
            const i: usize = @intCast(top.index);
            const next = top.next_choice;
            const tn = &self.all_tensors.items[i];
            if (tn.choice >= next) continue;

            const delta_bt = tn.at(next).bytes -% tn.cur().bytes;
            if (cb +% delta_bt <= budget) {
                cb +%= delta_bt;
                tn.choice = next;
                self.pushNext(&queue, i);
            }
        }
    }

    /// The `run_auction` lambda: a binary search on the penalty, greedy
    /// upgrades of what is left, then the same from above the budget
    /// downwards, kept only when clearly better.
    fn runAuction(self: *Search, budget: usize) void {
        var min_bytes: usize = 0;
        var max_bytes: usize = 0;
        for (self.all_tensors.items) |*tn| {
            min_bytes += tn.candidates.items[0].bytes;
            max_bytes += tn.candidates.items[tn.candidates.items.len - 1].bytes;
        }

        if (budget <= min_bytes) {
            for (self.all_tensors.items) |*tn| tn.choice = 0;
            return;
        }

        if (budget >= max_bytes) {
            for (self.all_tensors.items) |*tn| tn.choice = @intCast(tn.candidates.items.len - 1);
            return;
        }

        // Binary search for mu.
        var mu_lo: f64 = 0.0;
        var mu_hi: f64 = 1.0;
        var ch_lo: std.ArrayList(c_int) = .empty;
        defer ch_lo.deinit(std.heap.c_allocator);
        var ch_hi: std.ArrayList(c_int) = .empty;
        defer ch_hi.deinit(std.heap.c_allocator);
        var ch_under: std.ArrayList(c_int) = .empty;
        defer ch_under.deinit(std.heap.c_allocator);
        var ch_over: std.ArrayList(c_int) = .empty;
        defer ch_over.deinit(std.heap.c_allocator);
        var ch_mid: std.ArrayList(c_int) = .empty;
        defer ch_mid.deinit(std.heap.c_allocator);
        var bt_lo: usize = undefined;
        var bt_hi: usize = undefined;
        var bt_mid: usize = undefined;
        var dummy: f64 = undefined;

        self.lagrangian(mu_lo, &ch_lo, &bt_lo, &dummy);
        var safety: c_int = 0;

        while (true) {
            self.lagrangian(mu_hi, &ch_hi, &bt_hi, &dummy);
            if (bt_hi <= budget or bt_hi == std.math.maxInt(usize)) break;
            mu_hi *= 2.0;
            safety += 1;
            if (!(safety < 60)) break;
        }

        var gap_under: f64 = lq_infinite;
        var gap_over: f64 = lq_infinite;

        for (0..40) |_| {
            const mu = 0.5 * (mu_lo + mu_hi);
            ch_mid.clearRetainingCapacity();
            var cost_mid: f64 = 0.0;
            self.lagrangian(mu, &ch_mid, &bt_mid, &cost_mid);

            const gap = @abs(@as(f64, @floatFromInt(bt_mid)) - @as(f64, @floatFromInt(budget)));
            if (bt_mid > budget) {
                mu_lo = mu;
                if (gap < gap_over) {
                    gap_over = gap;
                    ch_over.clearRetainingCapacity();
                    ch_over.appendSlice(std.heap.c_allocator, ch_mid.items) catch oom();
                }
            } else {
                mu_hi = mu;
                if (gap < gap_under) {
                    gap_under = gap;
                    ch_under.clearRetainingCapacity();
                    ch_under.appendSlice(std.heap.c_allocator, ch_mid.items) catch oom();
                }
            }
        }

        if (ch_under.items.len != 0) {
            self.setChoices(ch_under.items);
        } else if (ch_over.items.len != 0) {
            self.setChoices(ch_over.items);
        } else if (bt_hi <= budget and ch_hi.items.len != 0) {
            self.setChoices(ch_hi.items);
        } else {
            for (self.all_tensors.items) |*tn| tn.choice = 0;
        }

        // Upwards.
        self.allocateRemaining(budget);

        // An upgrade cannot swap one large for several small, so downwards
        // too.
        const under_choices = std.heap.c_allocator.alloc(c_int, self.all_tensors.items.len) catch oom();
        defer std.heap.c_allocator.free(under_choices);
        for (self.all_tensors.items, under_choices) |*tn, *u| u.* = tn.choice;
        const under_cost = self.totalCost();

        const over = if (ch_over.items.len == 0) ch_lo.items else ch_over.items;
        self.setChoices(over);

        // Drop the step with the least boosted error per byte, counting no
        // more bytes than are still over budget.
        var cb = self.currentBytes();
        while (cb > budget) {
            var best: ?usize = null;
            var best_score: f64 = lq_infinite;
            for (self.all_tensors.items, 0..) |*tn, i| {
                if (tn.choice == 0) continue;
                const err = tn.boost * stdlib.libcxx.max(f64, 0.0, tn.at(tn.choice - 1).err - tn.cur().err);
                const freed = tn.cur().bytes -% tn.at(tn.choice - 1).bytes;
                const score = err / @as(f64, @floatFromInt(@min(freed, cb - budget)));
                if (score < best_score) {
                    best_score = score;
                    best = i;
                }
            }

            const b = best orelse break;
            const tn = &self.all_tensors.items[b];
            cb -%= tn.cur().bytes -% tn.at(tn.choice - 1).bytes;
            tn.choice -= 1;
        }

        self.allocateRemaining(budget);
        if (self.currentBytes() > budget or self.totalCost() >= under_cost * (1.0 - downward_threshold)) {
            self.setChoices(under_choices);
        }
    }

    /// The tensor's candidate of type `mc`, appended with an unknown error
    /// when the Pareto reduction dropped it or it was never scored.
    fn candidateIndex(tn: *TypeChoice, mc: mod.impl.llama_c.enum_ggml_type) c_int {
        for (tn.candidates.items, 0..) |c, j| {
            if (c.type == mc) return @intCast(j);
        }
        tn.candidates.append(std.heap.c_allocator, .{
            .type = mc,
            .bpw = @floatCast(tensorBpw(tn.w.?.tensor, mc)),
            .bytes = tensorBytes(tn.w.?.tensor, mc),
            .err = std.math.nan(f32),
        }) catch oom();
        return @intCast(tn.candidates.items.len - 1);
    }

    /// The dense `ffn_down` cap: layers chosen more than 2 bpw under the
    /// median of their kind are pinned at the cheapest type at or above
    /// it, and the rest auctioned again.
    fn denseFfnDownCap(self: *Search, budget_bytes: usize, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        var dense_ffn_down = mod.regex.Regex.compile("blk\\.[0-9]+\\.ffn_down\\.weight") catch unreachable;
        defer dense_ffn_down.deinit();
        var role: std.ArrayList(usize) = .empty;
        defer role.deinit(std.heap.c_allocator);
        for (self.all_tensors.items, 0..) |*tn, i| {
            var m = mod.regex.Match.init();
            defer m.deinit();
            if (dense_ffn_down.tryMatch(nameOf(tn.w.?.tensor), &m) catch |e| return exc.throw(.runtime_error, "{s}", .{mod.regex.errorText(e)})) {
                role.append(std.heap.c_allocator, i) catch oom();
            }
        }

        if (role.items.len < 8) return;
        const role_bpw = std.heap.c_allocator.alloc(f64, role.items.len) catch oom();
        defer std.heap.c_allocator.free(role_bpw);
        for (role.items, role_bpw) |i, *b| b.* = self.all_tensors.items[i].cur().bpw;
        stdlib.libcxx.sort(f64, role_bpw, {}, lessF64);
        const mid = role_bpw.len / 2;
        const median_bpw = if (role_bpw.len % 2 != 0) role_bpw[mid] else 0.5 * (role_bpw[mid - 1] + role_bpw[mid]);

        var outlier: std.ArrayList(usize) = .empty;
        defer outlier.deinit(std.heap.c_allocator);
        for (role.items) |i| {
            if (median_bpw - @as(f64, self.all_tensors.items[i].cur().bpw) > 2.0) outlier.append(std.heap.c_allocator, i) catch oom();
        }

        if (outlier.items.len == 0) return;

        // Ties on nominal bpw: K-quants first, then IQ, then legacy.
        const familyRank = struct {
            fn f(gt: mod.impl.llama_c.enum_ggml_type) c_int {
                return switch (gt) {
                    mod.impl.llama_c.GGML_TYPE_Q2_K,
                    mod.impl.llama_c.GGML_TYPE_Q3_K,
                    mod.impl.llama_c.GGML_TYPE_Q4_K,
                    mod.impl.llama_c.GGML_TYPE_Q5_K,
                    mod.impl.llama_c.GGML_TYPE_Q6_K,
                    => 0,
                    else => if (isIq(gt)) 1 else 2,
                };
            }
        }.f;

        var fill: mod.impl.llama_c.enum_ggml_type = mod.impl.llama_c.GGML_TYPE_Q8_0;
        var fill_bpw: f64 = lq_infinite;
        var fill_rank: c_int = 3;
        for (quant_types) |t| {
            if (!mod.impl.llama_c.ggml_is_quantized(t)) continue;
            if (self.qs.ignored(t)) continue;
            const nominal = @as(f64, @floatFromInt(mod.impl.llama_c.ggml_type_size(t))) * 8.0 / @as(f64, @floatFromInt(mod.impl.llama_c.ggml_blck_size(t)));
            if (nominal < median_bpw) continue;
            const rk = familyRank(t);
            if (nominal < fill_bpw or (nominal == fill_bpw and rk < fill_rank)) {
                fill = t;
                fill_bpw = nominal;
                fill_rank = rk;
            }
        }

        if (fill_bpw == lq_infinite and self.qs.ignored(fill)) {
            mod.impl.logWarn("\t%s: ffn_down type %s is ignored by --target-exclude, keeping the auto-selected type\n", .{ func, mod.impl.llama_c.ggml_type_name(fill) });
            return;
        }

        var locked_bytes: usize = 0;
        var remaining: std.ArrayList(TypeChoice) = .empty;
        remaining.ensureTotalCapacity(std.heap.c_allocator, self.all_tensors.items.len) catch oom();
        for (self.all_tensors.items, 0..) |*tn, i| {
            if (std.sort.binarySearch(usize, outlier.items, i, orderUsize) == null) {
                remaining.appendAssumeCapacity(tn.*);
                continue;
            }

            const mc = try makeCompatible(tn.w.?.tensor, fill, exc);
            if (self.qs.ignored(mc)) {
                // The fill's resolution is barred: the auction's type stays.
                remaining.appendAssumeCapacity(tn.*);
                continue;
            }
            const idx = candidateIndex(tn, mc);
            tn.choice = idx;
            locked_bytes += tn.at(idx).bytes;
            self.pinned_tensors.append(std.heap.c_allocator, tn.*) catch oom();
        }

        self.all_tensors.deinit(std.heap.c_allocator);
        self.all_tensors = remaining;
        self.runAuction(if (budget_bytes > locked_bytes) budget_bytes - locked_bytes else 0);
    }

    /// The element-weighted mean of the chosen bpw over the tensors whose
    /// name `re` matches; their indices appended to `members`.
    fn meanBpw(self: *const Search, re: *const mod.regex.Regex, members: ?*std.ArrayList(usize), exc: *mod.impl.Exception) mod.impl.Thrown!f64 {
        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (self.all_tensors.items, 0..) |*tn, i| {
            var m = mod.regex.Match.init();
            defer m.deinit();
            if (!(re.tryMatch(nameOf(tn.w.?.tensor), &m) catch |e| return exc.throw(.runtime_error, "{s}", .{mod.regex.errorText(e)}))) continue;
            num += @as(f64, @floatFromInt(tn.n_elements)) * @as(f64, tn.cur().bpw);
            den += @as(f64, @floatFromInt(tn.n_elements));
            if (members) |mm| mm.append(std.heap.c_allocator, i) catch oom();
        }

        return if (den > 0.0) num / den else -1.0;
    }

    /// The expert down-projection cap: below the taper, expert `ffn_down`
    /// chosen above its gate and up siblings is held to them.
    fn expertFfnDownCap(self: *Search, budget_bytes: usize, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        var expert_ffn_down = mod.regex.Regex.compile("blk\\.[0-9]+\\.ffn_down_exps\\.weight") catch unreachable;
        defer expert_ffn_down.deinit();
        var expert_ffn_gate = mod.regex.Regex.compile("blk\\.[0-9]+\\.ffn_gate_exps\\.weight") catch unreachable;
        defer expert_ffn_gate.deinit();
        var expert_ffn_up = mod.regex.Regex.compile("blk\\.[0-9]+\\.ffn_up_exps\\.weight") catch unreachable;
        defer expert_ffn_up.deinit();

        var role: std.ArrayList(usize) = .empty;
        defer role.deinit(std.heap.c_allocator);
        var siblings: std.ArrayList(usize) = .empty;
        defer siblings.deinit(std.heap.c_allocator);
        const down_bpw = try self.meanBpw(&expert_ffn_down, &role, exc);
        // Both the gate and the up tensors go to `siblings`.
        const gate_bpw = try self.meanBpw(&expert_ffn_gate, &siblings, exc);
        const up_bpw = try self.meanBpw(&expert_ffn_up, &siblings, exc);
        const sibling_bpw = stdlib.libcxx.max(f64, gate_bpw, up_bpw);
        stdlib.libcxx.sort(usize, siblings.items, {}, lessUsize);
        if (!(role.items.len != 0 and sibling_bpw > 0.0 and down_bpw > sibling_bpw)) return;

        var outliers: std.ArrayList(usize) = .empty;
        defer outliers.deinit(std.heap.c_allocator);
        for (role.items) |i| {
            if (@as(f64, self.all_tensors.items[i].cur().bpw) > sibling_bpw) outliers.append(std.heap.c_allocator, i) catch oom();
        }

        if (outliers.items.len == 0) return;

        var locked_bytes: usize = 0;
        var remaining: std.ArrayList(TypeChoice) = .empty;
        remaining.ensureTotalCapacity(std.heap.c_allocator, self.all_tensors.items.len) catch oom();
        for (self.all_tensors.items, 0..) |*tn, i| {
            if (std.sort.binarySearch(usize, outliers.items, i, orderUsize) == null) {
                if (std.sort.binarySearch(usize, siblings.items, i, orderUsize) != null) {
                    locked_bytes += tn.cur().bytes;
                    self.pinned_tensors.append(std.heap.c_allocator, tn.*) catch oom();
                    continue;
                }

                if (std.sort.binarySearch(usize, role.items, i, orderUsize) != null) {
                    const chosen = tn.cur().type;
                    var kept: Candidates = .empty;
                    kept.ensureTotalCapacity(std.heap.c_allocator, tn.candidates.items.len) catch oom();
                    for (tn.candidates.items) |c| {
                        if (@as(f64, c.bpw) <= sibling_bpw) kept.appendAssumeCapacity(c);
                    }

                    var new_choice: ?usize = null;
                    for (kept.items, 0..) |c, j| {
                        if (c.type == chosen) {
                            new_choice = j;
                            break;
                        }
                    }

                    if (new_choice) |nc| {
                        tn.candidates.deinit(std.heap.c_allocator);
                        tn.candidates = kept;
                        tn.choice = @intCast(nc);
                    } else {
                        kept.deinit(std.heap.c_allocator);
                    }
                }

                remaining.appendAssumeCapacity(tn.*);
                continue;
            }

            var idx: ?usize = null;
            for (tn.candidates.items, 0..) |c, j| {
                if (@as(f64, c.bpw) > sibling_bpw) continue;
                if (idx == null or c.bpw > tn.candidates.items[idx.?].bpw) idx = j;
            }

            const ix = idx orelse {
                remaining.appendAssumeCapacity(tn.*);
                continue;
            };

            tn.choice = @intCast(ix);
            locked_bytes += tn.at(ix).bytes;
            self.pinned_tensors.append(std.heap.c_allocator, tn.*) catch oom();
        }

        self.all_tensors.deinit(std.heap.c_allocator);
        self.all_tensors = remaining;
        self.runAuction(if (budget_bytes > locked_bytes) budget_bytes - locked_bytes else 0);
    }
};

fn orderUsize(key: usize, item: usize) std.math.Order {
    return std.math.order(key, item);
}

fn lessUsize(_: void, a: usize, b: usize) bool {
    return a < b;
}

/// `format("%zu bytes")` or `format("%.4f bpw")`: the `size_str` lambda.
fn sizeStr(buf: []u8, by_size: bool, bytes: usize, n_elements: usize) [:0]const u8 {
    if (by_size) return cfmt(buf, "%zu bytes", .{bytes});
    return cfmt(buf, "%.4f bpw", .{@as(f64, @floatFromInt(bytes)) * 8.0 / @as(f64, @floatFromInt(n_elements))});
}

/// Ports `target_bpw_type` (llama-quant.cpp:906 @1579b0254): the type each
/// quantizable tensor takes to meet `target_size` or `target_bpw` at the
/// lowest estimated error.
///
/// Parameters:
/// - `ml`: the loader; tensors are read through it.
/// - `qs`: the state; a pinned type's shape fallback advances its count.
/// - `tensors`: every weight, in the driver's order.
/// - `mapped`: the block renumbering of `prune_layers`.
/// - `re_blk`: the compiled `blk\.(\d+)\.` of `remap_imatrix`.
/// - `values_data`, `activations_data`, `statistics_data`: the imatrix,
///   the activations and the statistics, or null.
/// - `stats_schema`: the statistics' column names, or null.
/// - `locked_tensors`: types fixed by the user, or null.
/// - `nthread`: the most workers.
/// - `exc`: receives what is thrown, `interrupted` included.
///
/// Return: the chosen type by tensor name, keys borrowed from the tensors'
/// names; owned by the caller. Empty when nothing is quantizable.
pub fn targetBpwType(
    ml: *const mod.loader.Loader,
    qs: *mod.quant.State,
    tensors: []const *mod.loader.Weight,
    mapped: *const mod.quant.LayerMap,
    re_blk: *const mod.regex.Regex,
    values_data: ?*const SideData,
    activations_data: ?*const SideData,
    statistics_data: ?*const SideData,
    stats_schema: ?[]const [*:0]const u8,
    locked_tensors: ?*const TypeMap,
    nthread: c_int,
    exc: *mod.impl.Exception,
) mod.impl.Thrown!TypeMap {
    var s: Search = .{
        .ml = ml,
        .qs = qs,
        .tensors = tensors,
        .mapped = mapped,
        .re_blk = re_blk,
        .values_data = values_data,
        .activations_data = activations_data,
        .statistics_data = statistics_data,
        .stats_schema = stats_schema,
        .locked_tensors = locked_tensors,
    };
    defer s.deinit();

    // --target-exclude must leave at least one type in the pool.
    if (qs.has_ignored_types) {
        var all_ignored = true;
        for (quant_types) |t| {
            if (!qs.ignored(t)) {
                all_ignored = false;
                break;
            }
        }

        if (all_ignored) return exc.throw(.runtime_error, "{s}: --target-exclude bars every quant type in the selection pool\n", .{func});
    }

    s.model_id = s.computeModelId();
    try s.initCheckpoint(exc);

    if (qs.params.state_file != null and s.checkpoint_file.items.len != 0) s.loadState();

    try s.computeCnif(exc);

    // Tensors scored in parallel.
    const n_workers: usize = @intCast(@max(1, @min(nthread, @as(c_int, @intCast(tensors.len)))));
    const max_buf: usize = if (qs.params.max_buf_size != 0) qs.params.max_buf_size else mod.quant.max_buf_size_default;
    s.max_buf_worker = @max(1, max_buf / n_workers);

    {
        const threads = std.heap.c_allocator.alloc(std.Thread, n_workers) catch oom();
        defer std.heap.c_allocator.free(threads);
        for (threads) |*t| t.* = std.Thread.spawn(.{}, Search.worker, .{&s}) catch oom();
        for (threads) |t| t.join();

        if (s.w_thrown) {
            exc.* = s.w_exc;
            return error.Thrown;
        }
    }

    if (s.interrupted) {
        var reached: std.StringHashMapUnmanaged(void) = .empty;
        defer reached.deinit(std.heap.c_allocator);
        for (s.all_tensors.items) |*tc| reached.put(std.heap.c_allocator, nameOf(tc.w.?.tensor), {}) catch oom();
        for (tensors) |tw| {
            const name = nameOf(tw.tensor);
            const cached = s.bpw_data.getPtr(name) orelse continue;
            if (reached.contains(name)) continue;
            var tc = cached.clone();
            tc.w = tw;
            s.all_tensors.append(std.heap.c_allocator, tc) catch oom();
        }
    }

    try s.throwIfAborted(s.all_tensors.items, exc);
    if (qs.params.state_file != null) {
        if (qs.has_ignored_types) {
            mod.impl.logWarn("\t%s: state checkpoint cannot be saved while --target-exclude is active\n", .{func});
        } else {
            s.saveState(s.all_tensors.items);
        }
    }

    if (s.all_tensors.items.len == 0) return .empty;

    // The elements of every tensor, the bytes of those not quantized.
    var n_elements: usize = 0;
    var nq_bytes: usize = 0;
    for (tensors) |it| {
        const tensor = it.tensor;
        n_elements += @intCast(mod.impl.llama_c.ggml_nelements(tensor));
        if (!canQuantize(qs, tensor)) nq_bytes += mod.impl.llama_c.ggml_nbytes(tensor);
    }

    // The user's types (--tensor-type) are kept out of the optimization.
    if (locked_tensors) |lt| if (lt.count() != 0) {
        var variable_tensors: std.ArrayList(TypeChoice) = .empty;
        variable_tensors.ensureTotalCapacity(std.heap.c_allocator, s.all_tensors.items.len) catch oom();
        for (s.all_tensors.items) |*tn| {
            if (lt.get(nameOf(tn.w.?.tensor))) |want| {
                const mc = try mod.quant.typeFallback(qs, tn.w.?.tensor, want, exc);
                tn.choice = Search.candidateIndex(tn, mc);
                s.pinned_tensors.append(std.heap.c_allocator, tn.*) catch oom();
            } else {
                variable_tensors.appendAssumeCapacity(tn.*);
            }
        }

        s.all_tensors.deinit(std.heap.c_allocator);
        s.all_tensors = variable_tensors;
    };

    var pinned_bytes: usize = 0;
    for (s.pinned_tensors.items) |*tc| pinned_bytes += tc.cur().bytes;

    var min_total_bytes: usize = 0;
    var max_total_bytes: usize = 0;
    for (s.all_tensors.items) |*tn| {
        min_total_bytes += tn.candidates.items[0].bytes;
        max_total_bytes += tn.candidates.items[tn.candidates.items.len - 1].bytes;
    }

    const by_size = qs.params.target_size != -1;
    var total_budget_bytes: usize = 0;
    var total_fixed_bytes = nq_bytes + pinned_bytes;
    if (by_size) {
        total_fixed_bytes += mod.impl.llama_c.gguf_get_meta_size(ml.meta.ctx);
        total_budget_bytes = @bitCast(qs.params.target_size);
    } else {
        total_budget_bytes = @bitCast(llround(@as(f64, qs.params.target_bpw) * @as(f64, @floatFromInt(n_elements)) / 8.0));
    }

    var pinned_min_bytes: usize = 0;
    for (s.pinned_tensors.items) |*tc| pinned_min_bytes += tc.candidates.items[0].bytes;

    const min_bytes = total_fixed_bytes + min_total_bytes;
    const unpinned_min_bytes = min_bytes -% pinned_bytes +% pinned_min_bytes;
    const clamped = total_budget_bytes < min_bytes;

    var req_buf: [64]u8 = undefined;
    const requested = if (by_size) cfmt(&req_buf, "file size %zu", .{total_budget_bytes}) else cfmt(&req_buf, "bpw %.4f", .{@as(f64, qs.params.target_bpw)});
    var budget_bytes: usize = 0;
    var sz_buf: [64]u8 = undefined;
    if (!clamped) {
        budget_bytes = total_budget_bytes - total_fixed_bytes;
        if (s.pinned_tensors.items.len != 0 and budget_bytes > max_total_bytes) {
            mod.impl.logWarn("\t%s: target %s is not reachable with the pinned tensors (maximum ~%s); clamping to maximum\n", .{
                func, requested.ptr, sizeStr(&sz_buf, by_size, total_fixed_bytes + max_total_bytes, n_elements).ptr,
            });
        }
    } else {
        if (total_budget_bytes >= unpinned_min_bytes) {
            return exc.throw(.runtime_error, "{s}: target {s} is not reachable with the pinned tensors (minimum ~{s})", .{
                func, requested, sizeStr(&sz_buf, by_size, min_bytes, n_elements),
            });
        }

        var pm_buf: [96]u8 = undefined;
        var sz2_buf: [64]u8 = undefined;
        const pinned_min: [:0]const u8 = if (s.pinned_tensors.items.len == 0) "" else cfmt(&pm_buf, " (~%s with the pinned tensors)", .{sizeStr(&sz2_buf, by_size, min_bytes, n_elements).ptr});
        mod.impl.logWarn("\t%s: requested %s is smaller than minimum possible model size (~%s); clamping to minimum%s\n", .{
            func, requested.ptr, sizeStr(&sz_buf, by_size, unpinned_min_bytes, n_elements).ptr, pinned_min.ptr,
        });

        budget_bytes = min_total_bytes;
    }

    // Pins starve the selection when the remaining bpw is below the taper.
    if (s.pinned_tensors.items.len != 0 and s.all_tensors.items.len != 0) {
        var pinned_elements: usize = 0;
        for (s.pinned_tensors.items) |*tc| pinned_elements += tc.n_elements;
        var rest_elements: usize = 0;
        for (s.all_tensors.items) |*tn| rest_elements += tn.n_elements;

        const other_fixed_bytes = total_fixed_bytes - pinned_bytes;
        const all_elements: f64 = @floatFromInt(pinned_elements + rest_elements);
        const shared_bpw = stdlib.libcxx.max(f64, 0.0, 8.0 * (@as(f64, @floatFromInt(total_budget_bytes)) - @as(f64, @floatFromInt(other_fixed_bytes))) / all_elements);
        const rest_bpw = 8.0 * @as(f64, @floatFromInt(@min(budget_bytes, max_total_bytes))) / @as(f64, @floatFromInt(rest_elements));
        mod.impl.logInfo("\t%s: pinning %zu tensors (%.2f%% of weights) leaves %.4f bpw available for the rest\n", .{
            func, s.pinned_tensors.items.len, 100.0 * @as(f64, @floatFromInt(pinned_elements)) / all_elements, rest_bpw,
        });

        if (!clamped and rest_bpw < boost_taper and shared_bpw >= boost_taper) {
            mod.impl.logWarn("\t%s: remaining bpw is below the %.1f safety limit; model's quality may be severely compromised\n", .{ func, @as(f64, boost_taper) });
        }
    }

    if (budget_bytes <= min_total_bytes) {
        for (s.all_tensors.items) |*tn| tn.choice = 0;
        return s.buildMix();
    }
    if (budget_bytes >= max_total_bytes) {
        for (s.all_tensors.items) |*tn| tn.choice = @intCast(tn.candidates.items.len - 1);
        return s.buildMix();
    }

    // Tensors with a larger effect on quality are boosted.
    var total_elements: usize = 0;
    for (s.all_tensors.items) |*tn| total_elements += tn.n_elements;
    const global_bpw = 8.0 * @as(f64, @floatFromInt(budget_bytes)) / @as(f64, @floatFromInt(total_elements));
    for (s.all_tensors.items) |*tn| {
        const tensor_name = nameOf(tn.w.?.tensor);
        if (contains(tensor_name, "ffn_down.weight")) {
            if (global_bpw < boost_taper) {
                for (tn.candidates.items) |*candidate| candidate.err *= 1.0 + stdlib.libm.pow(2.0, 3.0 - @as(f64, candidate.bpw));
            } else {
                tn.boost = ffn_down_boost;
            }
        } else if (std.mem.eql(u8, tensor_name, "output.weight")) {
            tn.boost = output_boost;
        } else if (contains(tensor_name, "attn_v")) {
            tn.boost = attn_v_boost;
        } else if (qs.has_tied_embeddings and std.mem.eql(u8, tensor_name, "token_embd.weight") and global_bpw >= boost_taper) {
            const embd_share = @as(f64, @floatFromInt(tn.n_elements)) / @as(f64, @floatFromInt(total_elements));
            tn.boost = if (embd_share <= 0.10) tied_embd_boost else @floatCast(stdlib.libcxx.max(f64, 1.25, @as(f64, tied_embd_boost) * (1.0 - 3.0 * (embd_share - 0.10))));
        }
    }

    s.runAuction(budget_bytes);

    if (global_bpw >= boost_taper) try s.denseFfnDownCap(budget_bytes, exc);
    if (global_bpw < boost_taper) try s.expertFfnDownCap(budget_bytes, exc);

    return s.buildMix();
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "djb2 never returns zero and chains" {
    try std.testing.expectEqual(@as(u64, 5381), djb2("", 5381));
    try std.testing.expectEqual(hash_magic, djb2("", 0));
    try std.testing.expectEqual(djb2("ab", 5381), djb2("b", djb2("a", 5381)));
}

test "pareto keeps the lower convex hull" {
    var c: Candidates = .empty;
    defer c.deinit(std.testing.allocator);
    try c.appendSlice(std.testing.allocator, &.{
        .{ .type = 1, .bytes = 100, .err = 10.0 },
        .{ .type = 2, .bytes = 200, .err = 9.9 },
        .{ .type = 3, .bytes = 300, .err = 2.0 },
        .{ .type = 4, .bytes = 300, .err = 3.0 },
        .{ .type = 5, .bytes = 400, .err = 4.0 },
    });
    // Built with the testing allocator; simplifyPareto only shrinks.
    simplifyPareto(&c);
    try std.testing.expectEqual(@as(usize, 2), c.items.len);
    try std.testing.expectEqual(@as(mod.impl.llama_c.enum_ggml_type, 1), c.items[0].type);
    try std.testing.expectEqual(@as(mod.impl.llama_c.enum_ggml_type, 3), c.items[1].type);
}

test "trimmed mean drops a percent from each end" {
    var v: [200]f64 = undefined;
    for (&v, 0..) |*x, i| x.* = @floatFromInt(i);
    v[0] = 1e9;
    v[1] = -1e9;
    // n = 200 trims k = 2 from each end: -1e9 and 2 below, 199 and 1e9
    // above, leaving 3..198, whose mean is exactly 100.5.
    const m = trimmedMean(&v);
    try std.testing.expectEqual(@as(f64, 100.5), m);
}
