//! How `LLAMA_SPLIT_MODE_TENSOR` slices each tensor across devices: the
//! callback libllama hands ggml's meta device.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-model.h` -- `llama_meta_device_get_split_state_userdata`
//! - `llama.cpp/src/llama-model.cpp` -- `llama_meta_device_get_split_state`
//!
//! All at v1.1.1 (`1579b0254`).
//!
//! # Gating
//!
//! Tensor parallelism needs several GPUs: this is the path CUDA multi-GPU
//! machines take, and on a one-GPU Mac it runs only where a harness builds a
//! meta device over the devices it has. The tensor-name tests are libc++
//! `std`'s `regex_match`, reproduced by `regex.zig`, so a pattern matches here
//! exactly where it matches there.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");

/// Ports `llama_meta_device_get_split_state_userdata` (llama-model.h:700
/// @1579b0254).
pub const Userdata = extern struct {
    n_devices: usize = 0,
    model: ?*const mod.model.Model = null,
};

const axis_0: c_uint = mod.impl.llama_c.GGML_BACKEND_SPLIT_AXIS_0;
const axis_1: c_uint = mod.impl.llama_c.GGML_BACKEND_SPLIT_AXIS_1;
const axis_2: c_uint = mod.impl.llama_c.GGML_BACKEND_SPLIT_AXIS_2;
const axis_mirrored: c_uint = mod.impl.llama_c.GGML_BACKEND_SPLIT_AXIS_MIRRORED;
const axis_partial: c_uint = mod.impl.llama_c.GGML_BACKEND_SPLIT_AXIS_PARTIAL;

/// The function-local `static const std::regex`es, in declaration order.
const pattern_sources = [_][]const u8{
    "blk\\.\\d*\\.attn_q.weight", // q_weight
    "blk\\.\\d*\\.attn_(k|v).weight", // kv_weight
    "blk\\.\\d*\\.attn_v_exps.weight", // v_exps_weight, K2 Horizon's MoVA
    "blk\\.\\d*\\.attn_qkv.weight", // qkv_weight
    "blk\\.\\d*\\.attn_qkv_gate.weight", // qkv_gate_weight
    "blk\\.\\d*\\.attn_q\\.bias", // q_bias
    "blk\\.\\d*\\.attn_(k|v)\\.bias", // kv_bias
    "blk\\.\\d*\\.attn_qkv.bias", // qkv_bias
    "blk\\.\\d*\\.attn_(q|k)_norm\\.weight", // qk_norm
    "cache_(k|v)_l\\d*", // kv_cache
    "cache_idx_(k|v)_l\\d*", // idx_cache
    "dsv4_(csa|hca|lid)_state_(kv|score)_l\\d*", // dsv4_state
    "blk\\.\\d*\\.attn_sinks.weight", // attn_sinks
    "blk\\.\\d*\\.attn_gate\\.bias", // attn_gate_bias
    "blk\\.\\d*\\.attn_output.weight", // attn_out_weight
    "blk\\.\\d*\\.attn_output.bias", // attn_out_bias
    "blk\\.\\d*\\.attn_output_a\\.weight", // attn_out_a_weight
    "blk\\.\\d*\\.attn_output_b\\.weight", // attn_out_b_weight
    "blk\\.\\d*\\.attn_q_b\\.weight", // attn_q_b_weight
    "blk\\.\\d*\\.attn_(k|v)_b\\.weight", // attn_kv_b_weight
    "blk\\.\\d*\\.attn_gate.weight", // attn_gate_weight
    "blk\\.\\d*\\.ssm_dt.bias", // ssm_dt
    "blk\\.\\d*\\.ssm_a", // ssm_a
    "blk\\.\\d*\\.ssm_alpha.weight", // ssm_alpha
    "blk\\.\\d*\\.ssm_beta.weight", // ssm_beta
    "blk\\.\\d*\\.ssm_ba.weight", // ssm_beta_alpha
    "blk\\.\\d*\\.ssm_beta_alpha.weight", // ssm_beta_alpha_cat
    "cache_r_l\\d*", // r_cache
    "cache_ple_r_l\\d*", // ple_r_cache
    "cache_s_l\\d*", // s_cache
    "cache_spk_l\\d*", // spk_cache
    "cache_spv_l\\d*", // spv_cache
    "cache_spgb_l\\d*", // spgb_cache
    "blk\\.\\d*\\.ssm_conv1d.weight", // ssm_conv1d
    "blk\\.\\d*\\.ssm_out.weight", // ssm_out_weight
    "blk\\.\\d*\\.ssm_conv1d_(q|k|v)\\.weight", // kda_conv1d
    "blk\\.\\d*\\.ssm_(f|g)_b\\.weight", // kda_gate_b
    "blk\\.\\d*\\.ffn_up(_exps)?.weight", // ffn_up_weight
    "blk\\.\\d*\\.ffn_up(_exps)?.bias", // ffn_up_bias
    "blk\\.\\d*\\.ffn_gate(_exps)?.weight", // ffn_gate_weight
    "blk\\.\\d*\\.ffn_gate(_exps)?.bias", // ffn_gate_bias
    "blk\\.\\d*\\.ffn_gate_up(_exps)?.weight", // ffn_gate_up_weight
    "blk\\.\\d*\\.ffn_down(_exps)?.weight", // ffn_down_weight
    "blk\\.\\d*\\.ffn_down.bias", // ffn_down_bias
    "blk\\.\\d*\\.ffn_down_exps.bias", // ffn_down_exps_bias
    "blk\\.\\d*\\.ffn_up_shexp.weight", // ffn_up_shexp_weight
    "blk\\.\\d*\\.ffn_gate_shexp.weight", // ffn_gate_shexp_weight
    "blk\\.\\d*\\.ffn_down_shexp.weight", // ffn_down_shexp_weight
    "output\\.weight", // output_weight
    "output\\.bias", // output_bias
};

const P = enum(u8) {
    q_weight,
    kv_weight,
    v_exps_weight,
    qkv_weight,
    qkv_gate_weight,
    q_bias,
    kv_bias,
    qkv_bias,
    qk_norm,
    kv_cache,
    idx_cache,
    dsv4_state,
    attn_sinks,
    attn_gate_bias,
    attn_out_weight,
    attn_out_bias,
    attn_out_a_weight,
    attn_out_b_weight,
    attn_q_b_weight,
    attn_kv_b_weight,
    attn_gate_weight,
    ssm_dt,
    ssm_a,
    ssm_alpha,
    ssm_beta,
    ssm_beta_alpha,
    ssm_beta_alpha_cat,
    r_cache,
    ple_r_cache,
    s_cache,
    spk_cache,
    spv_cache,
    spgb_cache,
    ssm_conv1d,
    ssm_out_weight,
    kda_conv1d,
    kda_gate_b,
    ffn_up_weight,
    ffn_up_bias,
    ffn_gate_weight,
    ffn_gate_bias,
    ffn_gate_up_weight,
    ffn_down_weight,
    ffn_down_bias,
    ffn_down_exps_bias,
    ffn_up_shexp_weight,
    ffn_gate_shexp_weight,
    ffn_down_shexp_weight,
    output_weight,
    output_bias,
};

comptime {
    std.debug.assert(pattern_sources.len == @typeInfo(P).@"enum".field_names.len);
}

/// The compiled patterns, built once as the C++'s function-local statics
/// are, under the same once-only guarantee.
var patterns: [pattern_sources.len]mod.regex.Regex = undefined;
var patterns_state = std.atomic.Value(u8).init(0);

fn getPatterns() *const [pattern_sources.len]mod.regex.Regex {
    if (patterns_state.load(.acquire) == 2) return &patterns;
    if (patterns_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        for (pattern_sources, 0..) |src, i| {
            patterns[i] = mod.regex.Regex.compile(src) catch |e| mod.regex.throwRegexError(e);
        }
        patterns_state.store(2, .release);
    } else {
        while (patterns_state.load(.acquire) != 2) std.atomic.spinLoopHint();
    }
    return &patterns;
}

const Ctx = struct {
    tensor: *const mod.impl.llama_c.ggml_tensor,
    name: []const u8,
    ud: *const Userdata,
    model: *const mod.model.Model,
    is_dsv4: bool,
    is_glm5_next: bool,

    fn m(self: *const Ctx, p: P) bool {
        var match = mod.regex.Match.init();
        defer match.deinit();
        return getPatterns()[@backingInt(p)].match(self.name, &match);
    }
};

/// `tensor_config` (llama-model.cpp:518 @1579b0254).
const TensorConfig = struct {
    axis: c_uint,
    tensor_axis_0: *const mod.impl.llama_c.ggml_tensor,
    il: u32,
    rotation: usize,
};

/// One segment along the split axis and how often it repeats.
const Segment = struct { ne: i64, nr: u32 };

const max_segments = 16;

/// `std::stoull(s)`.
fn stoull(s: []const u8) u64 {
    // nothing catches either throw: the process terminates
    return switch (stdlib.num.stoull(s)) {
        .ok => |v| v,
        .no_conversion => mod.impl.abort("llama-model.cpp", 548, "terminating due to uncaught exception of type std::invalid_argument: stoull: no conversion"),
        .out_of_range => mod.impl.abort("llama-model.cpp", 548, "terminating due to uncaught exception of type std::out_of_range: stoull: out of range"),
    };
}

fn lcm(a: i64, b: i64) i64 {
    if (a == 0 or b == 0) return 0;
    const aa: u64 = @abs(a);
    const bb: u64 = @abs(b);
    return @intCast(aa / std.math.gcd(aa, bb) * bb);
}

/// The `get_tensor_config_impl` lambda (llama-model.cpp:527 @1579b0254).
fn configImpl(cx: *const Ctx, axis: c_uint, suffix: []const u8, suffix_fallback: []const u8) TensorConfig {
    const hparams = &cx.model.hparams;
    const n_devices = cx.ud.n_devices;

    // The layers in a tensor can be inhomogeneous; count only the previous
    // layers of the same kind, against aliasing.
    const getIlEff = struct {
        fn f(hp: anytype, il: u32) usize {
            var ret: usize = 0;
            const il_is_recr = hp.isRecr(il);
            const il_is_swa = hp.isSwa(il);
            var il_prev: u32 = 0;
            while (il_prev < il) : (il_prev += 1) {
                ret += @intFromBool(hp.isRecr(il_prev) == il_is_recr and hp.isSwa(il_prev) == il_is_swa);
            }
            return ret;
        }
    }.f;

    var il: u32 = 0;
    var prefix_buf: [96]u8 = undefined;
    var prefix: []const u8 = "";
    var rotation: usize = 0;
    const name = cx.name;
    if (name.len >= 4 and std.mem.eql(u8, name[0..4], "blk.")) {
        const length_prefix = std.mem.indexOfScalarPos(u8, name, 4, '.') orelse mod.impl.abort("llama-model.cpp", 546, "GGML_ASSERT(length_prefix != std::string::npos) failed");
        prefix = name[0 .. length_prefix + 1];
        il = @truncate(stoull(name[4..@min(name.len, 4 + length_prefix)]));
        const is_attn = name.len >= prefix.len + 5 and std.mem.eql(u8, name[prefix.len .. prefix.len + 5], "attn_");
        // attention heads must be on the same device as the KV of the source layer
        rotation = getIlEff(hparams, if (is_attn) hparams.kvSource(il) else il) % n_devices;
    } else if (name.len >= 6 and std.mem.eql(u8, name[0..6], "cache_")) {
        const layer_index_start = std.mem.indexOfPos(u8, name, 6, "_l") orelse mod.impl.abort("llama-model.cpp", 554, "GGML_ASSERT(layer_index_start != std::string::npos) failed");
        il = @truncate(stoull(name[layer_index_start + 2 ..]));
        prefix = std.fmt.bufPrint(&prefix_buf, "blk.{d}.", .{il}) catch unreachable;
        rotation = getIlEff(hparams, il) % n_devices;
    } else {
        il = 0;
        rotation = hparams.nLayer() % n_devices;
    }

    var tensor_axis_0: ?*const mod.impl.llama_c.ggml_tensor = null;
    var nb: [160]u8 = undefined;
    if (suffix.len == 0) {
        tensor_axis_0 = cx.tensor;
    } else {
        const full = std.fmt.bufPrint(&nb, "{s}{s}", .{ prefix, suffix }) catch unreachable;
        tensor_axis_0 = cx.model.getTensor(full);
    }
    if (tensor_axis_0 == null) {
        mod.impl.assert(suffix_fallback.len != 0, "llama-model.cpp", 564, "!suffix_fallback.empty()");
        const full = std.fmt.bufPrint(&nb, "{s}{s}", .{ prefix, suffix_fallback }) catch unreachable;
        tensor_axis_0 = cx.model.getTensor(full);
    }
    mod.impl.assert(tensor_axis_0 != null, "llama-model.cpp", 567, "tensor_axis_0 != nullptr");
    return .{ .axis = axis, .tensor_axis_0 = tensor_axis_0.?, .il = il, .rotation = rotation };
}

/// The `get_tensor_config` lambda (llama-model.cpp:571 @1579b0254).
fn tensorConfig(cx: *const Ctx) TensorConfig {
    if (cx.model.arch == .hrm_text or cx.model.arch == .metis16) {
        // aliased cache slots cannot satisfy the meta-split invariants, so replicate all tensors
        return .{ .axis = axis_mirrored, .tensor_axis_0 = cx.tensor, .il = 0, .rotation = 0 };
    }
    if (cx.is_dsv4) {
        if (cx.m(.kv_cache) or cx.m(.dsv4_state)) return configImpl(cx, axis_mirrored, "", "");
        if (cx.m(.attn_sinks)) return configImpl(cx, axis_0, "attn_output_a.weight", "");
        if (cx.m(.attn_q_b_weight)) return configImpl(cx, axis_1, "attn_output_a.weight", "");
        if (cx.m(.attn_out_a_weight)) return configImpl(cx, axis_2, "", "");
        if (cx.m(.attn_out_b_weight)) return configImpl(cx, axis_0, "", "");
    }
    if (cx.is_glm5_next) {
        // split the KDA and MLA heads, the MLA latent cache and the indexer stay mirrored
        if (cx.m(.kv_cache)) return configImpl(cx, axis_mirrored, "", "");
        if (cx.m(.attn_q_b_weight) or cx.m(.kda_gate_b) or cx.m(.ssm_beta)) return configImpl(cx, axis_1, "attn_output.weight", "");
        if (cx.m(.attn_kv_b_weight) or cx.m(.kda_conv1d)) return configImpl(cx, axis_2, "attn_output.weight", "");
        if (cx.m(.ssm_dt) or cx.m(.ssm_a) or cx.m(.r_cache) or cx.m(.s_cache) or
            cx.m(.spk_cache) or cx.m(.spv_cache) or cx.m(.spgb_cache))
        {
            return configImpl(cx, axis_0, "attn_output.weight", "");
        }
    }
    if (cx.is_dsv4 or cx.is_glm5_next) {
        if (cx.m(.ffn_up_shexp_weight) or cx.m(.ffn_gate_shexp_weight)) return configImpl(cx, axis_1, "ffn_down_shexp.weight", "");
        if (cx.m(.ffn_down_shexp_weight)) return configImpl(cx, axis_0, "ffn_down_shexp.weight", "");
    }

    // the qsa indexer has one key head and its projections are mirrored, so its cache cannot be split
    if (cx.m(.idx_cache)) return configImpl(cx, axis_mirrored, "", "");

    // the PLE table is model-level and its conv is mirrored, so every device runs the whole conv and needs the whole history
    if (cx.m(.ple_r_cache)) return configImpl(cx, axis_mirrored, "", "");

    // Standard attention.
    if (cx.m(.q_weight) or cx.m(.kv_weight)) return configImpl(cx, axis_1, "attn_output.weight", "ssm_out.weight");
    // the routed value experts `{n_embd, n_embd_v_gqa, n_expert}` produce V,
    // so they split as attn_v does
    if (cx.m(.v_exps_weight)) return configImpl(cx, axis_1, "attn_output.weight", "");
    if (cx.m(.q_bias) or cx.m(.kv_bias)) return configImpl(cx, axis_0, "attn_output.weight", "ssm_out.weight");
    if (cx.m(.qkv_weight) or cx.m(.qkv_gate_weight)) return configImpl(cx, axis_1, "attn_output.weight", "ssm_out.weight");
    if (cx.m(.qkv_bias)) return configImpl(cx, axis_0, "attn_output.weight", "ssm_out.weight");
    if (cx.m(.qk_norm)) return configImpl(cx, if (cx.tensor.ne[1] == 1) axis_mirrored else axis_1, "attn_output.weight", "");
    if (cx.m(.kv_cache) or cx.m(.attn_sinks) or cx.m(.attn_gate_bias)) return configImpl(cx, axis_0, "attn_output.weight", "");
    if (cx.m(.attn_out_weight)) return configImpl(cx, axis_0, "", "");
    if (cx.m(.attn_out_bias)) return configImpl(cx, axis_mirrored, "", "");

    if (cx.m(.attn_gate_weight)) return configImpl(cx, axis_1, "attn_output.weight", "ssm_out.weight");
    if (cx.m(.ssm_dt) or cx.m(.ssm_a)) return configImpl(cx, axis_0, "ssm_out.weight", "");
    if (cx.m(.ssm_alpha) or cx.m(.ssm_beta) or cx.m(.ssm_beta_alpha) or cx.m(.ssm_beta_alpha_cat)) return configImpl(cx, axis_1, "ssm_out.weight", "");
    if (cx.m(.r_cache) or cx.m(.s_cache) or cx.m(.spk_cache) or cx.m(.spv_cache) or cx.m(.spgb_cache)) {
        if (cx.model.arch == .lfm2 or cx.model.arch == .lfm2moe or cx.model.arch == .lfm3) {
            // The LFM2 shortconv block runs fully mirrored, its conv state too.
            return configImpl(cx, axis_mirrored, "", "");
        }
        return configImpl(cx, axis_0, "ssm_out.weight", "");
    }
    if (cx.m(.ssm_conv1d)) return configImpl(cx, axis_1, "ssm_out.weight", "");
    if (cx.m(.ssm_out_weight)) return configImpl(cx, axis_0, "", "");

    // FFN.
    if (cx.m(.ffn_up_weight) or cx.m(.ffn_gate_weight)) return configImpl(cx, axis_1, "ffn_down.weight", "ffn_down_exps.weight");
    if (cx.m(.ffn_up_bias) or cx.m(.ffn_gate_bias)) return configImpl(cx, axis_0, "ffn_down.weight", "ffn_down_exps.weight");
    if (cx.m(.ffn_gate_up_weight)) return configImpl(cx, axis_1, "ffn_down.weight", "ffn_down_exps.weight");
    if (cx.m(.ffn_down_weight)) return configImpl(cx, axis_0, "ffn_down.weight", "ffn_down_exps.weight");
    if (cx.m(.ffn_down_bias)) return configImpl(cx, axis_mirrored, "", "");
    if (cx.m(.ffn_down_exps_bias)) return configImpl(cx, axis_partial, "ffn_down_exps.weight", "");

    // Output.
    if (cx.m(.output_weight)) {
        if (cx.is_dsv4) return configImpl(cx, axis_mirrored, "", "");
        return configImpl(cx, axis_1, "", "");
    }
    if (cx.m(.output_bias)) {
        mod.impl.assert(cx.model.getTensor("output.weight") != null, "llama-model.cpp", 719, "output_weight != nullptr");
        return configImpl(cx, axis_0, "", "");
    }

    // Everything else.
    return configImpl(cx, axis_mirrored, "", "");
}

fn segs(out: *[max_segments]Segment, list: []const Segment) usize {
    @memcpy(out[0..list.len], list);
    return list.len;
}

/// The `get_split_segments` lambda (llama-model.cpp:728 @1579b0254): a
/// model's fused tensors in their segments.
fn splitSegments(cx: *const Ctx, axis: usize, il: u32, out: *[max_segments]Segment) usize {
    const hparams = &cx.model.hparams;
    const t = cx.tensor;
    const a = cx.model.arch;
    if (cx.is_glm5_next and cx.m(.r_cache)) {
        // the conv state holds the q, k and v windows one after the other
        const d_inner: i64 = hparams.nHead(il) *% hparams.n_embd_head_kda;
        const conv_state_size: i64 = (@as(i64, hparams.ssm_d_conv) - 1) * d_inner;
        if (t.ne[axis] != 3 * conv_state_size) {
            // replay: q, k and v histories [d_inner, window + pending],
            // every column is a block of heads
            mod.impl.assert(@rem(t.ne[axis], 3 * d_inner) == 0, "llama-model.cpp", 735, "tensor->ne[axis] % (3*d_inner) == 0");
            return segs(out, &.{.{ .ne = d_inner, .nr = @truncate(@as(u64, @bitCast(@divTrunc(t.ne[axis], d_inner)))) }});
        }
        return segs(out, &.{.{ .ne = conv_state_size, .nr = 3 }});
    }
    if (cx.is_glm5_next and (cx.m(.spk_cache) or cx.m(.spv_cache) or cx.m(.spgb_cache))) {
        // replay pending inputs, per token: k [S_k, H], v [S_v, H], then the
        // gates [S_v, H] and the betas (in element 0)
        const d_inner: i64 = hparams.nHead(il) *% hparams.n_embd_head_kda;
        mod.impl.assert(@rem(t.ne[axis], d_inner) == 0, "llama-model.cpp", 744, "tensor->ne[axis] % d_inner == 0");
        return segs(out, &.{.{ .ne = d_inner, .nr = @truncate(@as(u64, @bitCast(@divTrunc(t.ne[axis], d_inner)))) }});
    }
    // zonos3 has the qwen35 GDN layout, its attention layers have no fused qkv
    if (a == .qwen3next or a == .qwen35 or a == .qwen35moe or a == .clef or a == .clover_moe or a == .qwen4exp or a == .zonos3) {
        // Fused full attention layers with Q gate tensors, which need
        // n_embd doubled.
        if (!hparams.isRecr(il) and (cx.m(.qkv_weight) or cx.m(.qkv_bias))) {
            const n_embd: i64 = hparams.nHead(il) *% hparams.nEmbdHeadK(il) *% 2;
            const n_embd_gqa: i64 = hparams.nEmbdVGqa(il);
            mod.impl.assert(hparams.nEmbdKGqa(il) == n_embd_gqa, "llama-model.cpp", 756, "hparams.n_embd_k_gqa(il) == n_embd_gqa");
            mod.impl.assert(t.ne[axis] == n_embd + 2 * n_embd_gqa, "llama-model.cpp", 757, "tensor->ne[axis] == n_embd + 2*n_embd_gqa");
            return segs(out, &.{ .{ .ne = n_embd, .nr = 1 }, .{ .ne = n_embd_gqa, .nr = 2 } });
        }

        const head_k_dim: i64 = hparams.ssm_d_state;
        const head_v_dim: i64 = hparams.ssm_d_state;
        const n_k_heads: i64 = hparams.ssm_n_group;
        const n_v_heads: i64 = hparams.ssm_dt_rank;
        const key_dim = head_k_dim * n_k_heads;
        const value_dim = head_v_dim * n_v_heads;
        const d_conv_1: i64 = @as(i64, hparams.ssm_d_conv) - 1;

        // Qwen 3 Next broadcasts V heads as [k0_v0, k0_v1, k1_v2, k1_v3],
        // Qwen 3.5 as [k0_v0, k1_v1, k0_v2, k1_v3], which needs V segmented
        // on the scale of K.
        if (a == .qwen3next) {
            if (cx.m(.qkv_weight) or cx.m(.ssm_conv1d)) {
                mod.impl.assert(t.ne[axis] == 2 * key_dim + value_dim, "llama-model.cpp", 773, "tensor->ne[axis] == 2*key_dim + value_dim");
                return segs(out, &.{ .{ .ne = key_dim, .nr = 2 }, .{ .ne = value_dim, .nr = 1 } });
            }
            if (cx.m(.r_cache)) {
                // the replay layouts need the Qwen 3.5 pattern, llama_context
                // keeps Qwen 3 Next on snapshots
                mod.impl.assert(t.ne[axis] == (2 * key_dim + value_dim) * d_conv_1, "llama-model.cpp", 778, "tensor->ne[axis] == (2*key_dim + value_dim) * (hparams.ssm_d_conv - 1)");
                return segs(out, &.{ .{ .ne = key_dim * d_conv_1, .nr = 2 }, .{ .ne = value_dim * d_conv_1, .nr = 1 } });
            }
        } else {
            const head_ratio = @divTrunc(n_v_heads, n_k_heads);
            const hr: u32 = @truncate(@as(u64, @bitCast(head_ratio)));
            if (cx.m(.qkv_gate_weight)) {
                mod.impl.assert(t.ne[axis] == 2 * key_dim + 2 * value_dim, "llama-model.cpp", 784, "tensor->ne[axis] == 2*key_dim + 2*value_dim");
                return segs(out, &.{.{ .ne = key_dim, .nr = 2 +% 2 *% hr }});
            }
            if (cx.m(.ssm_beta_alpha_cat)) {
                mod.impl.assert(t.ne[axis] == 2 * n_v_heads, "llama-model.cpp", 788, "tensor->ne[axis] == 2*n_v_heads");
                return segs(out, &.{.{ .ne = n_k_heads, .nr = 2 *% hr }});
            }
            if (cx.m(.qkv_weight) or cx.m(.ssm_conv1d)) {
                mod.impl.assert(t.ne[axis] == 2 * key_dim + value_dim, "llama-model.cpp", 792, "tensor->ne[axis] == 2*key_dim + value_dim");
                return segs(out, &.{.{ .ne = key_dim, .nr = 2 +% hr }});
            }
            if ((hparams.isRecr(il) and cx.m(.attn_gate_weight)) or cx.m(.ssm_out_weight)) return segs(out, &.{.{ .ne = key_dim, .nr = hr }});
            if (cx.m(.ssm_dt) or cx.m(.ssm_a) or cx.m(.ssm_alpha) or cx.m(.ssm_beta)) return segs(out, &.{.{ .ne = n_k_heads, .nr = hr }});
            if (cx.m(.r_cache)) {
                const n_conv_ch = 2 * key_dim + value_dim;
                if (t.ne[axis] != n_conv_ch * d_conv_1) {
                    // replay: [channels, window + pending] per cell, every
                    // column is a q, k, v block
                    mod.impl.assert(@rem(t.ne[axis], n_conv_ch) == 0, "llama-model.cpp", 806, "tensor->ne[axis] % n_conv_ch == 0");
                    return segs(out, &.{.{ .ne = key_dim, .nr = @truncate(@as(u64, @bitCast((2 + head_ratio) * @divTrunc(t.ne[axis], n_conv_ch)))) }});
                }
                return segs(out, &.{.{ .ne = key_dim * d_conv_1, .nr = 2 +% hr }});
            }
            if (cx.m(.s_cache)) return segs(out, &.{.{ .ne = n_k_heads * head_v_dim * head_v_dim, .nr = hr }});
            // replay pending inputs, per token: k [S_k, H_k], v [S_v, H_v],
            // then the gates and betas [H_v]
            if (cx.m(.spk_cache) or cx.m(.spv_cache)) {
                mod.impl.assert(@rem(t.ne[axis], key_dim) == 0, "llama-model.cpp", 816, "tensor->ne[axis] % key_dim == 0");
                return segs(out, &.{.{ .ne = key_dim, .nr = @truncate(@as(u64, @bitCast(@divTrunc(t.ne[axis], key_dim)))) }});
            }
            if (cx.m(.spgb_cache)) {
                mod.impl.assert(@rem(t.ne[axis], n_k_heads) == 0, "llama-model.cpp", 820, "tensor->ne[axis] % n_k_heads == 0");
                return segs(out, &.{.{ .ne = n_k_heads, .nr = @truncate(@as(u64, @bitCast(@divTrunc(t.ne[axis], n_k_heads)))) }});
            }
        }

        // The FFN is the same for both.
        if (cx.m(.ffn_gate_up_weight)) {
            const n_ff_exp: i64 = hparams.nFfExp(il);
            mod.impl.assert(t.ne[axis] == 2 * n_ff_exp, "llama-model.cpp", 828, "tensor->ne[axis] == 2*n_ff_exp");
            return segs(out, &.{.{ .ne = n_ff_exp, .nr = 2 }});
        }
        return segs(out, &.{.{ .ne = t.ne[axis], .nr = 1 }});
    }

    if (cx.m(.qkv_weight) or cx.m(.qkv_bias)) {
        const n_embd_q: i64 = hparams.nHead(il) *% hparams.nEmbdHeadK(il);
        const n_embd_k: i64 = hparams.nEmbdKGqa(il);
        const n_embd_v: i64 = hparams.nEmbdVGqa(il);
        mod.impl.assert(t.ne[axis] == n_embd_q + n_embd_k + n_embd_v, "llama-model.cpp", 838, "tensor->ne[axis] == n_embd_q + n_embd_k + n_embd_v");
        if (n_embd_k == n_embd_v) {
            return segs(out, &.{ .{ .ne = n_embd_q, .nr = 1 }, .{ .ne = n_embd_k, .nr = 2 } });
        }
        // Uneven K and V head sizes (MiMo's d_k 192, d_v 128): K and V as
        // segments of their own, so each device gets whole heads of both.
        return segs(out, &.{ .{ .ne = n_embd_q, .nr = 1 }, .{ .ne = n_embd_k, .nr = 1 }, .{ .ne = n_embd_v, .nr = 1 } });
    }
    if (cx.m(.ffn_up_weight) or cx.m(.ffn_up_bias)) {
        const n_ff: i64 = hparams.nFf(il);
        // Fused up + gate tensors named "up", as Phi 3 has, need segmenting.
        if (t.ne[axis] == 2 * n_ff) return segs(out, &.{.{ .ne = n_ff, .nr = 2 }});
        return segs(out, &.{.{ .ne = t.ne[axis], .nr = 1 }});
    }
    if (cx.m(.ffn_gate_up_weight)) {
        const n_ff_exp: i64 = hparams.nFfExp(il);
        mod.impl.assert(t.ne[axis] == 2 * n_ff_exp, "llama-model.cpp", 856, "tensor->ne[axis] == 2*n_ff_exp");
        return segs(out, &.{.{ .ne = n_ff_exp, .nr = 2 }});
    }
    return segs(out, &.{.{ .ne = t.ne[axis], .nr = 1 }});
}

fn fill(out: *[max_segments]i64, n: usize, v: i64) void {
    for (out[0..n]) |*g| g.* = v;
}

/// The `get_split_granularity` lambda (llama-model.cpp:862 @1579b0254).
fn splitGranularity(cx: *const Ctx, blck_size: i64, il: u32, n_segments: usize, out: *[max_segments]i64) void {
    const hparams = &cx.model.hparams;
    const t = cx.tensor;
    if (cx.is_glm5_next and hparams.isRecr(il)) {
        // KDA, each device holds whole heads
        const head_dim: i64 = hparams.n_embd_head_kda;
        const blck_size_perf = lcm(blck_size, 128);
        const granularity_qkv = lcm(blck_size_perf, head_dim);
        if (cx.m(.q_weight) or cx.m(.kv_weight) or cx.m(.kda_conv1d) or cx.m(.kda_gate_b) or
            cx.m(.ssm_dt) or cx.m(.attn_out_weight))
        {
            return fill(out, n_segments, granularity_qkv);
        }
        if (cx.m(.ssm_a) or cx.m(.ssm_beta)) return fill(out, n_segments, @divTrunc(granularity_qkv, head_dim));
        if (cx.m(.r_cache)) {
            // replay: channels first, each segment is a single conv column
            const conv_state_size: i64 = (@as(i64, hparams.ssm_d_conv) - 1) * hparams.nHead(il) * head_dim;
            const replay = t.ne[0] != 3 * conv_state_size;
            return fill(out, n_segments, granularity_qkv * (if (replay) 1 else @as(i64, hparams.ssm_d_conv) - 1));
        }
        if (cx.m(.spk_cache) or cx.m(.spv_cache) or cx.m(.spgb_cache)) return fill(out, n_segments, granularity_qkv);
        if (cx.m(.s_cache)) return fill(out, n_segments, granularity_qkv * head_dim);
    } else if (cx.is_glm5_next) {
        // MLA, each device holds whole heads; an even number of heads per
        // device, the HIP tile FA kernel for D=512 needs an even GQA ratio
        const head_v_mla: i64 = hparams.nEmbdHeadVMla();
        const granularity_head = lcm(@divTrunc(lcm(head_v_mla, blck_size), head_v_mla), 2);
        if (cx.m(.attn_q_b_weight)) return fill(out, n_segments, granularity_head * hparams.nEmbdHeadKMla());
        if (cx.m(.attn_kv_b_weight)) return fill(out, n_segments, granularity_head);
        if (cx.m(.attn_out_weight)) return fill(out, n_segments, granularity_head * head_v_mla);
    } else if (hparams.isRecr(il)) {
        // Linear attention.
        const head_dim: i64 = hparams.ssm_d_state;
        const blck_size_perf = lcm(blck_size, 128);
        const granularity_qkv = lcm(blck_size_perf, head_dim);
        if (cx.m(.qkv_weight) or cx.m(.attn_gate_weight) or cx.m(.ssm_conv1d) or cx.m(.ssm_out_weight) or cx.m(.qkv_gate_weight)) {
            return fill(out, n_segments, granularity_qkv);
        }
        if (cx.m(.ssm_dt) or cx.m(.ssm_a) or cx.m(.ssm_alpha) or cx.m(.ssm_beta) or cx.m(.ssm_beta_alpha_cat)) {
            return fill(out, n_segments, @divTrunc(granularity_qkv, head_dim));
        }
        if (cx.m(.ssm_beta_alpha)) return fill(out, n_segments, 2 * @divTrunc(granularity_qkv, head_dim));
        if (cx.m(.r_cache)) {
            // replay: [channels, window + pending], each segment is a single
            // conv column
            const n_conv_ch: i64 = 2 * @as(i64, hparams.ssm_n_group) * hparams.ssm_d_state + hparams.ssm_d_inner;
            const replay = t.ne[0] != n_conv_ch * (@as(i64, hparams.ssm_d_conv) - 1);
            return fill(out, n_segments, granularity_qkv * (if (replay) 1 else @as(i64, hparams.ssm_d_conv) - 1));
        }
        if (cx.m(.s_cache)) return fill(out, n_segments, granularity_qkv * head_dim);
        if (cx.m(.spk_cache) or cx.m(.spv_cache)) return fill(out, n_segments, granularity_qkv);
        if (cx.m(.spgb_cache)) return fill(out, n_segments, @divTrunc(granularity_qkv, head_dim));
    } else {
        // Regular attention.
        const n_gqa: u32 = hparams.nGqa(il);
        const n_embd_q: u32 = n_gqa *% hparams.nEmbdHeadK(il);

        // Head sizes like 80: raise the granularity only while it does not
        // underuse a device.
        var blck_size_perf = blck_size;
        while (blck_size_perf < 128 and blck_size_perf * @as(i64, @intCast(cx.ud.n_devices)) < n_embd_q) blck_size_perf *= 2;

        const granularity_q = lcm(n_embd_q, blck_size_perf);
        const granularity_head = @divTrunc(granularity_q, @as(i64, hparams.nEmbdHeadK(il)));
        if (cx.m(.attn_gate_bias)) {
            mod.impl.assert(n_segments == 1, "llama-model.cpp", 950, "segments.size() == 1");
            out[0] = granularity_head;
            return;
        }
        if (cx.m(.attn_sinks)) {
            mod.impl.assert(n_segments == 1, "llama-model.cpp", 954, "segments.size() == 1");
            if (cx.is_dsv4) {
                out[0] = hparams.nHead(il) / hparams.dsv4_o_group_count;
                return;
            }
            out[0] = granularity_head;
            return;
        }

        if (cx.is_dsv4) {
            if (cx.m(.attn_q_b_weight)) {
                mod.impl.assert(n_segments == 1, "llama-model.cpp", 963, "segments.size() == 1");
                // The grouped output projection needs whole groups of heads.
                const n_head_group: i64 = hparams.nHead(il) / hparams.dsv4_o_group_count;
                out[0] = n_head_group * hparams.nEmbdHeadK(il);
                return;
            }
            if (cx.m(.attn_out_a_weight)) {
                mod.impl.assert(n_segments == 1, "llama-model.cpp", 969, "segments.size() == 1");
                out[0] = 1;
                return;
            }
            if (cx.m(.attn_out_b_weight)) {
                mod.impl.assert(n_segments == 1, "llama-model.cpp", 973, "segments.size() == 1");
                // The boundaries align with wo_a's per-group split.
                mod.impl.assert(@rem(@as(i64, hparams.dsv4_o_lora_rank), blck_size) == 0, "llama-model.cpp", 975, "hparams.dsv4_o_lora_rank % blck_size == 0");
                out[0] = hparams.dsv4_o_lora_rank;
                return;
            }
        }
        if (cx.m(.q_weight) or cx.m(.q_bias)) {
            mod.impl.assert(n_segments == 1, "llama-model.cpp", 980, "segments.size() == 1");
            // Q gate tensors double the granularity.
            const a = cx.model.arch;
            if (a == .qwen3next or a == .qwen35 or a == .qwen35moe or a == .clef or a == .clover_moe or a == .qwen4exp) {
                out[0] = lcm(2 * @as(i64, n_embd_q), blck_size_perf);
                return;
            }
            out[0] = granularity_q;
            return;
        }
        if (cx.m(.attn_out_weight)) {
            mod.impl.assert(n_segments == 1, "llama-model.cpp", 990, "segments.size() == 1");
            out[0] = granularity_head * hparams.nEmbdHeadV(il);
            return;
        }
        if (cx.m(.attn_gate_weight)) {
            mod.impl.assert(n_segments == 1, "llama-model.cpp", 994, "segments.size() == 1");
            out[0] = if (t.ne[1] == hparams.nHead(il)) granularity_head else granularity_q;
            return;
        }

        const granularity_kv = @divTrunc(granularity_q, @as(i64, n_gqa));
        // A V head can be smaller than a K head (MiMo's d_k 192, d_v 128):
        // V tensors align to whole V heads at Q and K's head scale, so all
        // three stay in step per device.
        const granularity_v = @divTrunc(granularity_kv, @as(i64, hparams.nEmbdHeadK(il))) * hparams.nEmbdHeadV(il);
        if (cx.m(.kv_weight) or cx.m(.v_exps_weight) or cx.m(.kv_bias) or cx.m(.kv_cache)) {
            mod.impl.assert(n_segments == 1, "llama-model.cpp", 1010, "segments.size() == 1");
            const is_v = std.mem.indexOf(u8, cx.name, "attn_v") != null or std.mem.indexOf(u8, cx.name, "cache_v") != null;
            out[0] = if (is_v) granularity_v else granularity_kv;
            return;
        }
        if (cx.m(.qkv_weight) or cx.m(.qkv_bias)) {
            // Fused full attention layers handle Q gate tensors as above.
            const a = cx.model.arch;
            if (a == .qwen3next or a == .qwen35 or a == .qwen35moe or a == .clef or a == .clover_moe or a == .qwen4exp) {
                out[0] = lcm(2 * @as(i64, n_embd_q), blck_size_perf);
                out[1] = granularity_kv;
                return;
            }
            if (n_segments == 3) {
                // Uneven K and V head sizes: a granularity per segment, V
                // aligned to whole V heads.
                out[0] = granularity_q;
                out[1] = granularity_kv;
                out[2] = granularity_v;
                return;
            }
            mod.impl.assert(n_segments == 2, "llama-model.cpp", 1025, "segments.size() == 2");
            out[0] = granularity_q;
            out[1] = granularity_kv;
            return;
        }
    }

    // FFN.
    if (cx.m(.ffn_up_weight) or cx.m(.ffn_up_bias) or cx.m(.ffn_gate_weight) or cx.m(.ffn_gate_bias) or
        cx.m(.ffn_gate_up_weight) or cx.m(.ffn_down_weight) or cx.m(.ffn_up_shexp_weight) or
        cx.m(.ffn_gate_shexp_weight) or cx.m(.ffn_down_shexp_weight))
    {
        const blck_size_perf = lcm(blck_size, 128);
        mod.impl.assert(n_segments == 1, "llama-model.cpp", 1039, "segments.size() == 1");
        out[0] = blck_size_perf;
        return;
    }

    // Unreachable in the C++ too: `attn_gate.weight` returns from the
    // recurrent or the regular attention arm above, on every layer.
    if (cx.model.arch == .step35 or cx.model.arch == .laguna) {
        mod.impl.assert(n_segments == 1, "llama-model.cpp", 1044, "segments.size() == 1");
        if (cx.m(.attn_gate_weight)) {
            out[0] = hparams.nHead(il) / hparams.nHeadKv(il);
            return;
        }
    }

    // Everything else.
    mod.impl.assert(n_segments == 1, "llama-model.cpp", 1051, "segments.size() == 1");
    out[0] = 1;
}

/// Ports `llama_meta_device_get_split_state` (llama-model.cpp:442
/// @1579b0254): which slice of `tensor` each device holds. A
/// per-output-channel scale indexes the weight's ne[1], so it splits on
/// ne[0] to match.
///
/// Parameters:
/// - `tensor`: a weight or a memory tensor, by its name.
/// - `userdata`: a `*Userdata`.
///
/// Return: the split state, by value as the C callback returns it.
pub fn getSplitState(tensor: ?*const mod.impl.llama_c.ggml_tensor, userdata: ?*anyopaque) callconv(.c) mod.impl.llama_c.struct_ggml_backend_meta_split_state {
    const ud: *const Userdata = @ptrCast(@alignCast(userdata.?));
    const model = ud.model.?;
    const hparams = &model.hparams;
    const t = tensor.?;
    const cx: Ctx = .{
        .tensor = t,
        .name = std.mem.sliceTo(&t.name, 0),
        .ud = ud,
        .model = model,
        .is_dsv4 = model.arch == .deepseek4 or model.arch == .deepseek41 or (model.arch == .dflash and hparams.dsv4_hc_mult > 0),
        .is_glm5_next = model.arch == .glm5_next,
    };
    // a per-output-channel scale indexes the weight's ne[1], so it splits
    // on ne[0] to match
    if (std.mem.endsWith(u8, cx.name, ".scale")) {
        var buf: [mod.impl.llama_c.GGML_MAX_NAME + 8]u8 = undefined;
        const weight_name = std.fmt.bufPrint(&buf, "{s}.weight", .{cx.name[0 .. cx.name.len - 6]}) catch unreachable;
        if (model.getTensor(weight_name)) |w| {
            var ws = getSplitState(w, userdata);
            if (ws.axis == axis_1 and t.ne[0] == w.ne[1]) {
                ws.axis = axis_0;
                return ws;
            }
        }
        var mirrored = std.mem.zeroes(mod.impl.llama_c.struct_ggml_backend_meta_split_state);
        mirrored.axis = axis_mirrored;
        mirrored.nr[0] = 1;
        mirrored.n_segments = 1;
        return mirrored;
    }

    const n_devices = ud.n_devices;

    var split_state = std.mem.zeroes(mod.impl.llama_c.struct_ggml_backend_meta_split_state);
    const tc = tensorConfig(&cx);
    split_state.axis = tc.axis;
    if (split_state.axis < mod.impl.llama_c.GGML_MAX_DIMS) {
        const blck_size: i64 = mod.impl.llama_c.ggml_blck_size(tc.tensor_axis_0.type);
        const tensor_split = model.params.tensor_split;
        var tensor_split_scan: [mod.impl.llama_c.GGML_BACKEND_META_MAX_DEVICES]f32 = undefined;
        for (0..n_devices) |j| {
            tensor_split_scan[j] = if (tensor_split == null) 0.0 else tensor_split[(j + tc.rotation) % n_devices];
            if (j > 0) tensor_split_scan[j] += tensor_split_scan[j - 1];
        }
        const scan_back = tensor_split_scan[n_devices - 1];
        var segments: [max_segments]Segment = undefined;
        const n_segments = splitSegments(&cx, split_state.axis, tc.il, &segments);
        var granularity: [max_segments]i64 = undefined;
        splitGranularity(&cx, blck_size, tc.il, n_segments, &granularity);
        for (0..n_segments) |is| {
            const ne_s = segments[is].ne;
            const nr_s = segments[is].nr;
            const g_s = granularity[is];
            var low: i64 = 0;
            var j: usize = 0;
            while (j < n_devices - 1) : (j += 1) {
                // Both arms of the C++'s conditional convert to float.
                const high_f: f32 = if (scan_back == 0.0)
                    @floatFromInt(@as(u64, @bitCast(ne_s)) *% (j + 1) / n_devices)
                else
                    @as(f32, @floatFromInt(ne_s)) * tensor_split_scan[j] / scan_back;
                var high: i64 = @intFromFloat(high_f);
                if (@rem(high, g_s) != 0) high -= @rem(high, g_s);
                split_state.ne[is * n_devices + (j + tc.rotation) % n_devices] = high - low;
                low = high;
            }
            split_state.ne[is * n_devices + (j + tc.rotation) % n_devices] = ne_s - low;
            split_state.nr[is] = nr_s;
        }
        split_state.n_segments = @intCast(n_segments);
    } else {
        @memset(&split_state.ne, 0);
        split_state.nr[0] = 1;
        split_state.n_segments = 1;
        if (split_state.axis == axis_partial) {
            mod.impl.assert(tc.tensor_axis_0 != t, "llama-model.cpp", 1096, "tc.tensor_axis_0 != tensor");
            const source = getSplitState(tc.tensor_axis_0, userdata);
            mod.impl.assert(source.axis < mod.impl.llama_c.GGML_MAX_DIMS, "llama-model.cpp", 1098, "source_split_state.axis >= 0 && source_split_state.axis < GGML_MAX_DIMS");
            for (0..n_devices) |j| {
                for (0..source.n_segments) |is| {
                    split_state.ne[j] += source.ne[is * n_devices + j] * source.nr[is];
                }
            }
        }
    }
    return split_state;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "every pattern compiles and matches its own kind of name" {
    const p = getPatterns();
    var match = mod.regex.Match.init();
    defer match.deinit();
    try std.testing.expect(p[@backingInt(P.q_weight)].match("blk.3.attn_q.weight", &match));
    try std.testing.expect(!p[@backingInt(P.q_weight)].match("blk.3.attn_qkv.weight", &match));
    try std.testing.expect(p[@backingInt(P.kv_cache)].match("cache_k_l12", &match));
    try std.testing.expect(p[@backingInt(P.s_cache)].match("cache_s_l0", &match));
    try std.testing.expect(p[@backingInt(P.ffn_up_weight)].match("blk.0.ffn_up_exps.weight", &match));
}

test "stoull reads the leading digits" {
    try std.testing.expectEqual(@as(u64, 12), stoull("12.attn"));
    try std.testing.expectEqual(@as(u64, 7), stoull("7"));
}
