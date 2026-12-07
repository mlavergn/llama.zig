//! The Qwen3-TTS generator: the code predictor (backbone hidden state to
//! the 16 RVQ codes of a frame) and code2wav (codes to PCM).
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/qwen3tts-gen.cpp` at v1.1.0
//! (`171527522`), and the `PROJECTOR_TYPE_QWEN3TTS_GEN` arm of
//! `mtmd_get_graph_builder` (`llama.cpp/tools/mtmd/mtmd-graph.cpp`). Each
//! declaration names what it ports and the line it began at.
//!
//! # The nested builders
//!
//! Upstream's `code_gen` and `code2wav` are `mtmd_graph`s copied from the
//! parent, sharing its context and graph; here each holds a
//! `graph.Graph.initChild` of the parent. `code2wav::state_in` is a
//! `std::map` read only through `at()`, so a hash map stands in;
//! `state_out` is a vector, iterated in insertion order, and stays a list.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");
const stdlib = @import("stdlib");

/// `string_format` into an arena, for the slot and node names built with
/// `std::to_string` upstream.
fn fmtName(a: std.mem.Allocator, comptime fmt: [*:0]const u8, args: anytype) [:0]const u8 {
    return mtmd.impl.stringFormat(a, fmt, args) catch mtmd.impl.abort("qwen3tts-gen.cpp", 0, "out of memory");
}

/// `std::map::at` on a missing key: an uncaught `std::out_of_range`.
fn mapAt(m: *const std.StringHashMapUnmanaged(mtmd.graph.T), key: []const u8) mtmd.graph.T {
    return m.get(key) orelse mtmd.impl.abortUncaught("std::out_of_range", "map::at:  key not found");
}

/// Ports `code_gen` (mtmd/models/models.h:467 @171527522), nested in
/// `mtmd_graph_qwen3tts_gen`: the
/// MTP-style code predictor, one token per codebook.
pub const CodeGen = struct {
    g: mtmd.graph.Graph,
    top_k: c_int,
    top_p: f32,

    /// Ports `do_sampling` (qwen3tts-gen.cpp:6 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code_gen`: top-k, top-p, then a random draw,
    /// all on the device.
    pub fn doSampling(self: *const CodeGen, logits_in: mtmd.graph.T, inp_rand: mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const logits = llama.impl.llama_c.ggml_reshape_1d(ctx0, logits_in, llama.impl.llama_c.ggml_nelements(logits_in));
        const n_vocab = mtmd.graph.ne(logits, 0);

        var cur = logits;
        var candidates: mtmd.graph.T = null; // maps row index back to vocab id

        if (self.top_k > 0 and self.top_k < n_vocab) {
            const idx = llama.impl.llama_c.ggml_top_k(ctx0, cur, self.top_k);
            candidates = idx;
            cur = self.sortBy(cur, idx);
            self.g.cb(cur, "sample_top_k_logits", -1);
        }

        if (self.top_p < 1.0) {
            const sorted_idx = llama.impl.llama_c.ggml_argsort(ctx0, cur, llama.impl.llama_c.GGML_SORT_ORDER_DESC);
            const sorted_logits = self.sortBy(cur, sorted_idx);
            candidates = if (candidates != null) self.sortBy(candidates, sorted_idx) else sorted_idx;

            const probs = llama.impl.llama_c.ggml_soft_max(ctx0, sorted_logits);
            const cdf = llama.impl.llama_c.ggml_cumsum(ctx0, probs);

            // keep_mask[i] = 1 once cdf[i] crosses top_p
            const cdf_scaled = llama.impl.llama_c.ggml_scale_bias(ctx0, cdf, -1.0, self.top_p);
            var keep_mask = llama.impl.llama_c.ggml_step(ctx0, cdf_scaled);
            var idxf = llama.impl.llama_c.ggml_sum(ctx0, keep_mask);
            idxf = llama.impl.llama_c.ggml_clamp(ctx0, idxf, 0.0, @as(f32, @floatFromInt(mtmd.graph.ne(keep_mask, 0))) - 1);
            const ones = llama.impl.llama_c.ggml_scale_bias(ctx0, idxf, 0.0, 1.0);

            // top-p must include the crossing element, so force it to 1
            var keep_mask_2d = llama.impl.llama_c.ggml_reshape_2d(ctx0, keep_mask, 1, mtmd.graph.ne(keep_mask, 0));
            keep_mask_2d = llama.impl.llama_c.ggml_set_rows(ctx0, keep_mask_2d, ones, llama.impl.llama_c.ggml_cast(ctx0, idxf, llama.impl.llama_c.GGML_TYPE_I32));
            keep_mask = llama.impl.llama_c.ggml_reshape_1d(ctx0, keep_mask_2d, mtmd.graph.ne(keep_mask, 0));

            // log(1) = 0 (keep), log(0) = -inf (drop)
            const bias = llama.impl.llama_c.ggml_log(ctx0, keep_mask);
            cur = llama.impl.llama_c.ggml_add(ctx0, sorted_logits, bias);
            self.g.cb(cur, "sample_top_p_logits", -1);
        }

        // draw one token: find where the cdf crosses inp_rand
        const probs = llama.impl.llama_c.ggml_soft_max(ctx0, cur);
        const cumsum = llama.impl.llama_c.ggml_cumsum(ctx0, probs);

        const diff = llama.impl.llama_c.ggml_sub(ctx0, cumsum, inp_rand);
        const cross_mask = llama.impl.llama_c.ggml_step(ctx0, diff);
        const idxf = llama.impl.llama_c.ggml_sum(ctx0, cross_mask);
        var idx = llama.impl.llama_c.ggml_cast(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, idxf, -1.0, @floatFromInt(mtmd.graph.ne(cross_mask, 0))), llama.impl.llama_c.GGML_TYPE_I32);

        if (candidates != null) {
            const cand_2d = llama.impl.llama_c.ggml_reshape_2d(ctx0, candidates, 1, mtmd.graph.ne(candidates, 0));
            idx = llama.impl.llama_c.ggml_get_rows(ctx0, cand_2d, idx);
        }
        self.g.cb(idx, "sample_token_id", -1);

        return idx;
    }

    /// The `sort_by` lambda of `do_sampling`: `a`'s rows in `idx`'s order.
    fn sortBy(self: *const CodeGen, a: mtmd.graph.T, idx: mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const a2d = llama.impl.llama_c.ggml_reshape_2d(ctx0, a, 1, mtmd.graph.ne(a, 0));
        return llama.impl.llama_c.ggml_reshape_1d(ctx0, llama.impl.llama_c.ggml_get_rows(ctx0, a2d, idx), mtmd.graph.ne(idx, 0));
    }

    /// Ports `cache_set` (qwen3tts-gen.cpp:71 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code_gen`: a new cache with row `row_idx`
    /// set to `value`.
    pub fn cacheSet(self: *const CodeGen, cache: mtmd.graph.T, row_idx: c_int, value: mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const n_embd = mtmd.graph.ne(cache, 0);
        const n_cache = mtmd.graph.ne(cache, 1);
        mtmd.impl.ggmlAssert(row_idx >= 0 and row_idx < n_cache, "qwen3tts-gen.cpp", 74, "row_idx >= 0 && row_idx < n_cache");

        // append value as the last row, then gather it back into place
        const value_2d = llama.impl.llama_c.ggml_reshape_2d(ctx0, value, n_embd, 1);
        const cache_ext = llama.impl.llama_c.ggml_concat(ctx0, cache, value_2d, 1); // [n_embd, n_cache + 1]

        // gather indices [0..row_idx-1, n_cache, row_idx+1..n_cache-1]
        var idx = self.constI32(cache, @floatFromInt(n_cache));
        if (row_idx > 0) {
            const prefix = llama.impl.llama_c.ggml_cast(ctx0, llama.impl.llama_c.ggml_arange(ctx0, 0.0, @floatFromInt(row_idx), 1.0), llama.impl.llama_c.GGML_TYPE_I32);
            idx = llama.impl.llama_c.ggml_concat(ctx0, prefix, idx, 0);
        }
        if (row_idx < n_cache - 1) {
            const suffix = llama.impl.llama_c.ggml_cast(ctx0, llama.impl.llama_c.ggml_arange(ctx0, @floatFromInt(row_idx + 1), @floatFromInt(n_cache), 1.0), llama.impl.llama_c.GGML_TYPE_I32);
            idx = llama.impl.llama_c.ggml_concat(ctx0, idx, suffix, 0);
        }

        const result = llama.impl.llama_c.ggml_get_rows(ctx0, cache_ext, idx);
        self.g.cb(result, "cache_set_out", -1);
        return result;
    }

    /// Ports `const_i32` (qwen3tts-gen.cpp:98 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code_gen`: a constant with no host upload.
    pub fn constI32(self: *const CodeGen, anchor: mtmd.graph.T, value: f32) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        var v = llama.impl.llama_c.ggml_view_1d(ctx0, anchor, 1, 0);
        if (v.*.type != llama.impl.llama_c.GGML_TYPE_F32) v = llama.impl.llama_c.ggml_cast(ctx0, v, llama.impl.llama_c.GGML_TYPE_F32);
        return llama.impl.llama_c.ggml_cast(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, v, 0.0, value), llama.impl.llama_c.GGML_TYPE_I32);
    }

    /// Ports `causal_mask_row` (qwen3tts-gen.cpp:107 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code_gen`.
    pub fn causalMaskRow(self: *const CodeGen, n_kv_pad: i64, pos: c_int) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const ones = llama.impl.llama_c.ggml_fill(ctx0, llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_kv_pad, n_kv_pad), 1.0);
        const keep = llama.impl.llama_c.ggml_tri(ctx0, ones, llama.impl.llama_c.GGML_TRI_TYPE_LOWER_DIAG);
        const row = llama.impl.llama_c.ggml_view_1d(ctx0, keep, n_kv_pad, @as(usize, @intCast(pos)) * mtmd.graph.nb(keep, 1));
        var mask = llama.impl.llama_c.ggml_log(ctx0, row); // 0 = keep, -inf = masked
        mask = llama.impl.llama_c.ggml_reshape_4d(ctx0, mask, n_kv_pad, 1, 1, 1);
        if (self.g.flash_attn_type == .enabled) mask = llama.impl.llama_c.ggml_cast(ctx0, mask, llama.impl.llama_c.GGML_TYPE_F16);
        return mask;
    }

    /// Ports `project_in` (qwen3tts-gen.cpp:120 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code_gen`: talker hidden size to predictor
    /// hidden size.
    fn projectIn(self: *const CodeGen, cur_in: mtmd.graph.T) mtmd.graph.T {
        const model = self.g.model;
        if (model.gen_code_proj_in_w == null) return cur_in;
        var cur = llama.impl.llama_c.ggml_mul_mat(self.g.ctx0, model.gen_code_proj_in_w, cur_in);
        if (model.gen_code_proj_in_b != null) cur = llama.impl.llama_c.ggml_add(self.g.ctx0, cur, model.gen_code_proj_in_b);
        return cur;
    }

    /// Ports `layer_forward` (qwen3tts-gen.cpp:132 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code_gen`: one layer at position `pos`,
    /// writing k/v into the caches at row `pos`.
    pub fn layerForward(self: *const CodeGen, cur_in: mtmd.graph.T, layer: *const mtmd.model.Layer, inp_pos: mtmd.graph.T, kq_mask: mtmd.graph.T, k_cache_layer: *mtmd.graph.T, v_cache_layer: *mtmd.graph.T, n_kv_pad: i64, pos: c_int, il: c_int) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const hparams = self.g.hparams;
        const n_head = hparams.n_head;
        const n_head_kv = hparams.n_head_kv;
        const d_head = @divTrunc(mtmd.graph.ne(layer.q_w, 1), n_head); // real head_dim, not n_embd / n_head
        const kq_scale = 1.0 / stdlib.libm.sqrtfInt(d_head);

        const residual = cur_in;

        var h = llama.impl.llama_c.ggml_rms_norm(ctx0, cur_in, hparams.eps);
        h = llama.impl.llama_c.ggml_mul(ctx0, h, layer.ln_1_w);

        var q = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.q_w, h);
        var k = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.k_w, h);
        const v = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.v_w, h);

        q = llama.impl.llama_c.ggml_reshape_3d(ctx0, q, d_head, n_head, 1);
        k = llama.impl.llama_c.ggml_reshape_3d(ctx0, k, d_head, n_head_kv, 1);

        // fish_s2 fast AR has no qk norm
        if (layer.q_norm != null) {
            q = llama.impl.llama_c.ggml_rms_norm(ctx0, q, hparams.eps);
            q = llama.impl.llama_c.ggml_mul(ctx0, q, layer.q_norm);
            k = llama.impl.llama_c.ggml_rms_norm(ctx0, k, hparams.eps);
            k = llama.impl.llama_c.ggml_mul(ctx0, k, layer.k_norm);
        }

        q = llama.impl.llama_c.ggml_rope_ext(ctx0, q, inp_pos, null, @intCast(d_head), llama.impl.llama_c.GGML_ROPE_TYPE_NEOX, 0, hparams.rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);
        k = llama.impl.llama_c.ggml_rope_ext(ctx0, k, inp_pos, null, @intCast(d_head), llama.impl.llama_c.GGML_ROPE_TYPE_NEOX, 0, hparams.rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);

        // write k/v into the cache at row pos, flat layout
        const k_flat = llama.impl.llama_c.ggml_reshape_1d(ctx0, k, d_head * n_head_kv);
        k_cache_layer.* = self.cacheSet(k_cache_layer.*, pos, k_flat);
        v_cache_layer.* = self.cacheSet(v_cache_layer.*, pos, v);

        const q_cur = llama.impl.llama_c.ggml_reshape_4d(ctx0, q, d_head, n_head, 1, 1);
        const k_cur = llama.impl.llama_c.ggml_reshape_4d(ctx0, k_cache_layer.*, d_head, n_head_kv, n_kv_pad, 1);
        const v_cur = llama.impl.llama_c.ggml_reshape_4d(ctx0, v_cache_layer.*, d_head, n_head_kv, n_kv_pad, 1);

        const attn_out = self.g.buildAttn(layer.o_w, layer.o_b, q_cur, k_cur, v_cur, kq_mask, kq_scale, il, null);

        var cur = llama.impl.llama_c.ggml_add(ctx0, residual, attn_out);

        var h2 = llama.impl.llama_c.ggml_rms_norm(ctx0, cur, hparams.eps);
        h2 = llama.impl.llama_c.ggml_mul(ctx0, h2, layer.ln_2_w);

        const gate = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.ff_gate_w, h2);
        const up = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.ff_up_w, h2);
        const gu = llama.impl.llama_c.ggml_swiglu_split(ctx0, gate, up);
        const down = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.ff_down_w, gu);

        cur = llama.impl.llama_c.ggml_add(ctx0, cur, down);
        return cur;
    }

    /// Ports `prefill` (qwen3tts-gen.cpp:198 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code_gen`: position 0 seeds the cache from
    /// the hidden state; position 1 embeds code0 and samples codebook 1.
    fn prefill(self: *const CodeGen, k_cache: []mtmd.graph.T, v_cache: []mtmd.graph.T, out_code_cache: *mtmd.graph.T, h_state: mtmd.graph.T, code0_embd: mtmd.graph.T, inp_rand: mtmd.graph.T) void {
        const ctx0 = self.g.ctx0;
        const model = self.g.model;
        const hparams = self.g.hparams;
        const n_kv_pad = mtmd.graph.ne(k_cache[0], 1);

        {
            var cur = self.projectIn(h_state);
            const kq_mask = self.causalMaskRow(n_kv_pad, 0);
            const inp_pos = self.constI32(k_cache[0], 0.0);
            for (model.layers.items, 0..) |*layer, il| {
                cur = self.layerForward(cur, layer, inp_pos, kq_mask, &k_cache[il], &v_cache[il], n_kv_pad, 0, @intCast(il));
            }
            // position 0's output is unused, it only seeded the cache
        }

        {
            var cur = self.projectIn(code0_embd);
            const kq_mask = self.causalMaskRow(n_kv_pad, 1);
            const inp_pos = self.constI32(k_cache[0], 1.0);
            for (model.layers.items, 0..) |*layer, il| {
                cur = self.layerForward(cur, layer, inp_pos, kq_mask, &k_cache[il], &v_cache[il], n_kv_pad, 1, @intCast(il));
            }

            cur = llama.impl.llama_c.ggml_rms_norm(ctx0, cur, hparams.eps);
            cur = llama.impl.llama_c.ggml_mul(ctx0, cur, model.gen_code_norm_w);

            const head_w = model.gen_code_head_w;
            const head_g = llama.impl.llama_c.ggml_view_2d(ctx0, head_w, mtmd.graph.ne(head_w, 0), mtmd.graph.ne(head_w, 1), mtmd.graph.nb(head_w, 1), 0); // lm_head[0]
            const logits = llama.impl.llama_c.ggml_mul_mat(ctx0, head_g, cur);

            const sampled = self.doSampling(logits, inp_rand);
            out_code_cache.* = self.cacheSet(out_code_cache.*, 1, sampled);
        }
    }

    /// Ports `step` (qwen3tts-gen.cpp:243 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code_gen`: one decode step of the code
    /// predictor, `step_idx` in [1, n_acoustic - 1].
    fn step(self: *const CodeGen, k_cache: []mtmd.graph.T, v_cache: []mtmd.graph.T, out_code_cache: mtmd.graph.T, inp_rand: mtmd.graph.T, step_idx: c_int) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const model = self.g.model;
        const hparams = self.g.hparams;
        const n_acoustic = mtmd.graph.ne(model.gen_code_head_w, 2);
        mtmd.impl.ggmlAssert(step_idx >= 1 and step_idx < n_acoustic, "qwen3tts-gen.cpp", 250, "step_idx >= 1 && step_idx < n_acoustic");
        mtmd.impl.ggmlAssert(k_cache.len == model.layers.items.len, "qwen3tts-gen.cpp", 251, "k_cache.size() == model.layers.size()");
        mtmd.impl.ggmlAssert(v_cache.len == model.layers.items.len, "qwen3tts-gen.cpp", 252, "v_cache.size() == model.layers.size()");

        const n_kv_pad = mtmd.graph.ne(k_cache[0], 1);
        const pos = step_idx + 1; // new cache row and RoPE position

        // embed the previous code via this step's codebook table (rows are already scalars)
        const code_in = llama.impl.llama_c.ggml_view_1d(ctx0, out_code_cache, 1, @as(usize, @intCast(step_idx)) * mtmd.graph.nb(out_code_cache, 1));

        const embd_w = model.gen_code_embd_w; // [n_embd_talker, vocab, n_acoustic]
        const embd_g = llama.impl.llama_c.ggml_view_2d(ctx0, embd_w, mtmd.graph.ne(embd_w, 0), mtmd.graph.ne(embd_w, 1), mtmd.graph.nb(embd_w, 1), @as(usize, @intCast(step_idx - 1)) * mtmd.graph.nb(embd_w, 2));
        var cur = llama.impl.llama_c.ggml_get_rows(ctx0, embd_g, code_in);
        cur = llama.impl.llama_c.ggml_reshape_1d(ctx0, cur, mtmd.graph.ne(cur, 0));
        self.g.cb(cur, "step_embd_in", step_idx);

        cur = self.projectIn(cur);
        self.g.cb(cur, "step_proj_in", step_idx);

        const kq_mask = self.causalMaskRow(n_kv_pad, pos);
        const inp_pos = self.constI32(k_cache[0], @floatFromInt(pos));

        for (model.layers.items, 0..) |*layer, il| {
            cur = self.layerForward(cur, layer, inp_pos, kq_mask, &k_cache[il], &v_cache[il], n_kv_pad, pos, @intCast(il));
            self.g.cb(cur, "step_layer_out", @intCast(il));
        }

        // final norm, this step's lm_head, sample, write the result
        cur = llama.impl.llama_c.ggml_rms_norm(ctx0, cur, hparams.eps);
        cur = llama.impl.llama_c.ggml_mul(ctx0, cur, model.gen_code_norm_w);

        const head_w = model.gen_code_head_w; // [n_embd_pred, vocab, n_acoustic]
        const head_g = llama.impl.llama_c.ggml_view_2d(ctx0, head_w, mtmd.graph.ne(head_w, 0), mtmd.graph.ne(head_w, 1), mtmd.graph.nb(head_w, 1), @as(usize, @intCast(step_idx)) * mtmd.graph.nb(head_w, 2));
        const logits = llama.impl.llama_c.ggml_mul_mat(ctx0, head_g, cur);
        self.g.cb(logits, "step_logits", step_idx);

        const sampled = self.doSampling(logits, inp_rand);
        self.g.cb(sampled, "step_sampled", step_idx);

        return self.cacheSet(out_code_cache, pos, sampled);
    }
};

/// One `state_out` entry: a slot name and the tensor holding its new state.
pub const StateOut = struct { name: [:0]const u8, t: mtmd.graph.T };

/// `DAC_DILATIONS` (qwen3tts-gen.cpp:591 @171527522).
pub const dac_dilations = [3]c_int{ 1, 3, 9 };

/// Ports `code2wav` (mtmd/models/models.h:512 @171527522), nested in
/// `mtmd_graph_qwen3tts_gen`: RVQ
/// codes to raw PCM (quantizer, pre_conv, pre_transformer, upsample, DAC).
pub const Code2Wav = struct {
    g: mtmd.graph.Graph,
    /// for the names built per call; freed with the builder
    arena: std.mem.Allocator,
    state_in: std.StringHashMapUnmanaged(mtmd.graph.T) = .empty,
    state_out: std.ArrayList(StateOut) = .empty,
    /// Ports `gelu_erf` (mtmd/models/models.h:534 @171527522). drama3: erf
    /// GELU in ConvNeXt, not the tanh approximation.
    gelu_erf: bool = false,

    fn pushState(self: *Code2Wav, name: [:0]const u8, t: mtmd.graph.T) void {
        self.state_out.append(self.arena, .{ .name = name, .t = t }) catch mtmd.impl.abort("qwen3tts-gen.cpp", 0, "out of memory");
    }

    /// Ports `causal_conv1d` (qwen3tts-gen.cpp:296 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code2wav`: stride 1, prepending the
    /// persisted left context instead of zero padding.
    pub fn causalConv1d(self: *Code2Wav, x: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, dilation: c_int, state_name: [:0]const u8) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const K: c_int = @intCast(mtmd.graph.ne(w, 0));
        const pad = (K - 1) * dilation;

        var x_full = x;
        if (pad > 0) {
            const left = mapAt(&self.state_in, state_name); // [pad, IC]
            x_full = llama.impl.llama_c.ggml_concat(ctx0, left, x, 0);
        }
        var y = llama.impl.llama_c.ggml_conv_1d(ctx0, w, x_full, 1, 0, dilation); // [T, OC, 1]
        y = llama.impl.llama_c.ggml_reshape_2d(ctx0, y, mtmd.graph.ne(y, 0), mtmd.graph.ne(y, 1));
        if (b != null) y = llama.impl.llama_c.ggml_add(ctx0, y, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
        if (pad > 0) {
            const new_left = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, x_full, pad, mtmd.graph.ne(x_full, 1), mtmd.graph.nb(x_full, 1), @as(usize, @intCast(mtmd.graph.ne(x_full, 0) - pad)) * mtmd.graph.nb(x_full, 0)));
            self.pushState(state_name, new_left);
        }
        return y;
    }

    /// Ports `causal_conv1d_dw` (qwen3tts-gen.cpp:320 @171527522), a member
    /// of `mtmd_graph_qwen3tts_gen::code2wav`: causal depthwise conv1d,
    /// stride 1, kernel from w's shape; x `[T, C]`, w `[K, 1, C]`, returns
    /// `[T, C]`. See `causalConv1d` for the state contract.
    pub fn causalConv1dDw(self: *Code2Wav, x: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, state_name: [:0]const u8, dilation: c_int) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const K: c_int = @intCast(mtmd.graph.ne(w, 0));
        const pad = (K - 1) * dilation;

        var x_full = x;
        if (pad > 0) {
            const left = mapAt(&self.state_in, state_name); // [pad, C]
            x_full = llama.impl.llama_c.ggml_concat(ctx0, left, x, 0);
        }
        var y = llama.impl.llama_c.ggml_conv_1d_dw(ctx0, w, x_full, 1, 0, dilation); // [T, C, 1]
        y = llama.impl.llama_c.ggml_reshape_2d(ctx0, y, mtmd.graph.ne(y, 0), mtmd.graph.ne(y, 1));
        if (b != null) y = llama.impl.llama_c.ggml_add(ctx0, y, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
        if (pad > 0) {
            const new_left = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, x_full, pad, mtmd.graph.ne(x_full, 1), mtmd.graph.nb(x_full, 1), @as(usize, @intCast(mtmd.graph.ne(x_full, 0) - pad)) * mtmd.graph.nb(x_full, 0)));
            self.pushState(state_name, new_left);
        }
        return y;
    }

    /// Ports `causal_conv_transpose1d` (qwen3tts-gen.cpp:344 @171527522), a
    /// member of `mtmd_graph_qwen3tts_gen::code2wav`: the (kernel - stride)
    /// overlap tail is kept as state for the next call.
    pub fn causalConvTranspose1d(self: *Code2Wav, x: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, stride: c_int, state_name: [:0]const u8) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const K: c_int = @intCast(mtmd.graph.ne(w, 0));
        const OC: c_int = @intCast(mtmd.graph.ne(w, 1));
        const trim = K - stride;
        const emit_len = mtmd.graph.ne(x, 0) * stride;

        // transposed conv as GEMM + col2im scatter-add, y: [emit_len + trim, OC]
        var w2 = llama.impl.llama_c.ggml_reshape_2d(ctx0, w, @as(i64, K) * OC, mtmd.graph.ne(w, 2));
        w2 = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, w2));
        const xt = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x));
        const col = llama.impl.llama_c.ggml_mul_mat(ctx0, w2, xt);
        const y = llama.impl.llama_c.ggml_col2im_1d(ctx0, col, stride, OC, 0);

        var out = y;
        if (trim > 0) {
            const tail = mapAt(&self.state_in, state_name); // [trim, OC]
            const head = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, y, trim, mtmd.graph.ne(y, 1), mtmd.graph.nb(y, 1), 0), tail);
            if (emit_len > trim) {
                const middle = llama.impl.llama_c.ggml_view_2d(ctx0, y, emit_len - trim, mtmd.graph.ne(y, 1), mtmd.graph.nb(y, 1), @as(usize, @intCast(trim)) * mtmd.graph.nb(y, 0));
                out = llama.impl.llama_c.ggml_concat(ctx0, head, middle, 0);
            } else {
                out = head;
            }
            const new_tail = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, y, trim, mtmd.graph.ne(y, 1), mtmd.graph.nb(y, 1), @as(usize, @intCast(emit_len)) * mtmd.graph.nb(y, 0)));
            self.pushState(state_name, new_tail);
        }
        if (b != null) out = llama.impl.llama_c.ggml_add(ctx0, out, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
        return out;
    }

    /// Ports `snake` (qwen3tts-gen.cpp:378 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code2wav`: SnakeBeta, `x + sin(alpha*x)^2 *
    /// inv_beta`.
    pub fn snake(self: *const Code2Wav, x: mtmd.graph.T, alpha: mtmd.graph.T, beta: mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const a = llama.impl.llama_c.ggml_reshape_2d(ctx0, alpha, 1, mtmd.graph.ne(alpha, 0));
        const b = llama.impl.llama_c.ggml_reshape_2d(ctx0, beta, 1, mtmd.graph.ne(beta, 0));

        // expand reshapes first so mul/sin/sqr/mul/add lands as consecutive nodes, letting backends fuse them
        llama.impl.llama_c.ggml_build_forward_expand(self.g.gf, a);
        llama.impl.llama_c.ggml_build_forward_expand(self.g.gf, b);

        var s = llama.impl.llama_c.ggml_sin(ctx0, llama.impl.llama_c.ggml_mul(ctx0, x, a));
        s = llama.impl.llama_c.ggml_sqr(ctx0, s);
        s = llama.impl.llama_c.ggml_mul(ctx0, s, b);
        return llama.impl.llama_c.ggml_add(ctx0, x, s);
    }

    /// Ports `quant_decode` (qwen3tts-gen.cpp:394 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code2wav`: T frames of 16 codes to
    /// `[512, T]`.
    fn quantDecode(self: *const Code2Wav, inp_codes: mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const c2w = &self.g.model.c2w;
        const Tn = mtmd.graph.ne(inp_codes, 0);

        const sem = llama.impl.llama_c.ggml_get_rows(ctx0, c2w.quant_first_cb_w, groupIds(ctx0, inp_codes, Tn, 0)); // [256, T]
        const sem_out = llama.impl.llama_c.ggml_mul_mat(ctx0, c2w.quant_first_out_w, sem); // [512, T]

        var acc: mtmd.graph.T = null;
        const n_acoustic = mtmd.graph.ne(c2w.quant_rest_cb_w, 2);
        var g: i64 = 1;
        while (g <= n_acoustic) : (g += 1) {
            const cbw = c2w.quant_rest_cb_w;
            const cb_g = llama.impl.llama_c.ggml_view_2d(ctx0, cbw, mtmd.graph.ne(cbw, 0), mtmd.graph.ne(cbw, 1), mtmd.graph.nb(cbw, 1), @as(usize, @intCast(g - 1)) * mtmd.graph.nb(cbw, 2));
            const embd = llama.impl.llama_c.ggml_get_rows(ctx0, cb_g, groupIds(ctx0, inp_codes, Tn, g)); // [256, T]
            acc = if (acc != null) llama.impl.llama_c.ggml_add(ctx0, acc, embd) else embd;
        }
        const ac_out = llama.impl.llama_c.ggml_mul_mat(ctx0, c2w.quant_rest_out_w, acc); // [512, T]

        const hidden = llama.impl.llama_c.ggml_add(ctx0, sem_out, ac_out);
        self.g.cb(hidden, "wav_quant_hidden", -1);
        return hidden;
    }

    /// The `group_ids` lambda of `quant_decode`: codebook `g`'s ids over all
    /// T frames.
    fn groupIds(ctx0: ?*llama.impl.llama_c.ggml_context, inp_codes: mtmd.graph.T, Tn: i64, g: i64) mtmd.graph.T {
        return llama.impl.llama_c.ggml_view_1d(ctx0, inp_codes, Tn, @as(usize, @intCast(g)) * mtmd.graph.nb(inp_codes, 1));
    }

    /// Ports `tfm_layer_forward` (qwen3tts-gen.cpp:424 @171527522), a member
    /// of `mtmd_graph_qwen3tts_gen::code2wav`: one pre_transformer layer over
    /// a batch of N new frames, attending over the (W-1) frames kept from the
    /// last batch; `window` is W, or 0 for `wav_tfm_swa` (code2wav: == N).
    pub fn tfmLayerForward(self: *Code2Wav, cur_in: mtmd.graph.T, layer: *const mtmd.model.Layer, il: c_int, window: i64) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const hparams = self.g.hparams;
        const n_head = hparams.wav_tfm_n_head;
        const n_head_kv = hparams.wav_tfm_n_head_kv;
        const d_head = @divTrunc(mtmd.graph.ne(layer.q_w, 1), n_head);
        const kq_scale = 1.0 / stdlib.libm.sqrtfInt(d_head);
        const W: i64 = if (window > 0) window else hparams.wav_tfm_swa; // code2wav: == N, frames per batch
        const N = mtmd.graph.ne(cur_in, 1);
        const prefix = W - 1;
        const total_kv = prefix + N;

        const residual = cur_in;
        var h = llama.impl.llama_c.ggml_rms_norm(ctx0, cur_in, hparams.wav_tfm_eps);
        h = llama.impl.llama_c.ggml_mul(ctx0, h, layer.ln_1_w);

        var q = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.q_w, h); // [n_head*d_head, N]
        var k = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.k_w, h); // [n_head_kv*d_head, N]
        const v = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.v_w, h); // [n_head_kv*d_head, N]

        q = llama.impl.llama_c.ggml_reshape_3d(ctx0, q, d_head, n_head, N);
        k = llama.impl.llama_c.ggml_reshape_3d(ctx0, k, d_head, n_head_kv, N);

        // real, ever-increasing positions: base (persisted) .. base+N-1
        const base = llama.impl.llama_c.ggml_reshape_1d(ctx0, mapAt(&self.state_in, "tfm_pos"), 1);
        const offset = llama.impl.llama_c.ggml_arange(ctx0, 0.0, @floatFromInt(N), 1.0);
        const pos = llama.impl.llama_c.ggml_cast(ctx0, llama.impl.llama_c.ggml_add(ctx0, offset, base), llama.impl.llama_c.GGML_TYPE_I32);

        q = llama.impl.llama_c.ggml_rope_ext(ctx0, q, pos, null, @intCast(d_head), llama.impl.llama_c.GGML_ROPE_TYPE_NEOX, 0, hparams.wav_tfm_rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);
        k = llama.impl.llama_c.ggml_rope_ext(ctx0, k, pos, null, @intCast(d_head), llama.impl.llama_c.GGML_ROPE_TYPE_NEOX, 0, hparams.wav_tfm_rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);

        // the position counter is the same for all layers, push it once from layer 0
        if (il == 0) self.pushState("tfm_pos", llama.impl.llama_c.ggml_scale_bias(ctx0, mapAt(&self.state_in, "tfm_pos"), 1.0, @floatFromInt(N)));

        const k_new = llama.impl.llama_c.ggml_reshape_2d(ctx0, k, d_head * n_head_kv, N);
        const v_new = llama.impl.llama_c.ggml_reshape_2d(ctx0, v, d_head * n_head_kv, N);

        const k_name = fmtName(self.arena, "tfm_k_%d", .{il});
        const v_name = fmtName(self.arena, "tfm_v_%d", .{il});
        const old_k = mapAt(&self.state_in, k_name); // [d_head*n_head_kv, W-1]
        const old_v = mapAt(&self.state_in, v_name);

        const k_full = llama.impl.llama_c.ggml_concat(ctx0, old_k, k_new, 1); // [.., prefix+N]
        const v_full = llama.impl.llama_c.ggml_concat(ctx0, old_v, v_new, 1);

        // next batch's prefix: the last (W-1) frames of this batch
        self.pushState(k_name, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, k_full, mtmd.graph.ne(k_full, 0), prefix, mtmd.graph.nb(k_full, 1), @as(usize, @intCast(N)) * mtmd.graph.nb(k_full, 1))));
        self.pushState(v_name, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, v_full, mtmd.graph.ne(v_full, 0), prefix, mtmd.graph.nb(v_full, 1), @as(usize, @intCast(N)) * mtmd.graph.nb(v_full, 1))));

        // banded causal mask: key j is visible to query i iff 0 <= (prefix+i) - j < W
        const pos_k = llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_arange(ctx0, 0.0, @floatFromInt(total_kv), 1.0), total_kv, 1);
        const pos_q = llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_arange(ctx0, @floatFromInt(prefix), @floatFromInt(prefix + N), 1.0), 1, N);
        const pos_q_grid = llama.impl.llama_c.ggml_repeat_4d(ctx0, pos_q, total_kv, N, 1, 1);
        const diff = llama.impl.llama_c.ggml_sub(ctx0, pos_q_grid, pos_k); // [total_kv, N]

        const causal_keep = llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, diff, 1.0, 0.5)); // diff >= 0
        const in_window = llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, diff, -1.0, @as(f32, @floatFromInt(W)) - 0.5)); // diff < W
        var keep = llama.impl.llama_c.ggml_mul(ctx0, causal_keep, in_window);

        // on a cold start, key j is real state only when j >= prefix - tfm_pos, mask out the rest
        const warm = llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, llama.impl.llama_c.ggml_add(ctx0, pos_k, base), 1.0, 0.5 - @as(f32, @floatFromInt(prefix)))); // j + pos > prefix - 0.5
        keep = llama.impl.llama_c.ggml_mul(ctx0, keep, warm);

        var mask = llama.impl.llama_c.ggml_reshape_4d(ctx0, llama.impl.llama_c.ggml_log(ctx0, keep), total_kv, N, 1, 1); // 0 = keep, -inf = masked
        if (self.g.flash_attn_type == .enabled) mask = llama.impl.llama_c.ggml_cast(ctx0, mask, llama.impl.llama_c.GGML_TYPE_F16);

        const q_cur = llama.impl.llama_c.ggml_reshape_4d(ctx0, q, d_head, n_head, N, 1);
        const k_cur = llama.impl.llama_c.ggml_reshape_4d(ctx0, k_full, d_head, n_head_kv, total_kv, 1);
        const v_cur = llama.impl.llama_c.ggml_reshape_4d(ctx0, v_full, d_head, n_head_kv, total_kv, 1);

        var attn_out = self.g.buildAttn(layer.o_w, layer.o_b, q_cur, k_cur, v_cur, mask, kq_scale, il, null);
        if (layer.ls_1_w != null) attn_out = llama.impl.llama_c.ggml_mul(ctx0, attn_out, layer.ls_1_w);
        var cur = llama.impl.llama_c.ggml_add(ctx0, residual, attn_out);

        const residual2 = cur;
        var h2 = llama.impl.llama_c.ggml_rms_norm(ctx0, cur, hparams.wav_tfm_eps);
        h2 = llama.impl.llama_c.ggml_mul(ctx0, h2, layer.ln_2_w);

        const gate = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.ff_gate_w, h2);
        const up = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.ff_up_w, h2);
        const gu = llama.impl.llama_c.ggml_swiglu_split(ctx0, gate, up);
        var down = llama.impl.llama_c.ggml_mul_mat(ctx0, layer.ff_down_w, gu);
        if (layer.ls_2_w != null) down = llama.impl.llama_c.ggml_mul(ctx0, down, layer.ls_2_w);
        cur = llama.impl.llama_c.ggml_add(ctx0, residual2, down);
        return cur;
    }

    /// Ports `convnext_block` (qwen3tts-gen.cpp:521 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code2wav`: dwconv, LayerNorm, pwconv1, GELU,
    /// pwconv2, layer scale, residual.
    pub fn convnextBlock(self: *Code2Wav, x: mtmd.graph.T, blk: *const mtmd.model.Code2Wav.UpsampleBlock, state_prefix: [:0]const u8) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const residual = x;

        const h = self.causalConv1dDw(x, blk.dwconv_w, blk.dwconv_b, fmtName(self.arena, "%s_dwconv", .{state_prefix.ptr}), 1); // [T, C]
        var hc = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, h)); // [C, T]

        hc = llama.impl.llama_c.ggml_norm(ctx0, hc, 1e-6);
        hc = llama.impl.llama_c.ggml_mul(ctx0, hc, blk.norm_w);
        hc = llama.impl.llama_c.ggml_add(ctx0, hc, blk.norm_b);

        var g = llama.impl.llama_c.ggml_mul_mat(ctx0, blk.pw1_w, hc);
        g = llama.impl.llama_c.ggml_add(ctx0, g, blk.pw1_b);
        g = if (self.gelu_erf) llama.impl.llama_c.ggml_gelu_erf(ctx0, g) else llama.impl.llama_c.ggml_gelu(ctx0, g);
        g = llama.impl.llama_c.ggml_mul_mat(ctx0, blk.pw2_w, g);
        g = llama.impl.llama_c.ggml_add(ctx0, g, blk.pw2_b);
        g = llama.impl.llama_c.ggml_mul(ctx0, g, blk.gamma);

        const g_t = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, g)); // back to [T, C]
        return llama.impl.llama_c.ggml_add(ctx0, residual, g_t);
    }

    /// Ports `dac_res_unit` (qwen3tts-gen.cpp:544 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code2wav`.
    pub fn dacResUnit(self: *Code2Wav, x: mtmd.graph.T, res: *const mtmd.model.Code2Wav.DacRes, dilation: c_int, state_name: [:0]const u8) mtmd.graph.T {
        const residual = x;
        var h = self.snake(x, res.act1_alpha, res.act1_beta);
        h = self.causalConv1d(h, res.conv1_w, res.conv1_b, dilation, state_name);
        h = self.snake(h, res.act2_alpha, res.act2_beta);
        h = self.causalConv1d(h, res.conv2_w, res.conv2_b, 1, ""); // k=1, no left-context needed
        return llama.impl.llama_c.ggml_add(self.g.ctx0, residual, h);
    }

    /// Ports `decode` (qwen3tts-gen.cpp:554 @171527522), a member of
    /// `mtmd_graph_qwen3tts_gen::code2wav`: a batch of N = sliding_window
    /// frames of codes to PCM.
    fn decode(self: *Code2Wav, inp_codes: mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const hparams = self.g.hparams;
        const c2w = &self.g.model.c2w;

        // 1. quantizer decode: N frames of 16 codes -> [512, N] (C-first)
        const hidden = self.quantDecode(inp_codes);

        // 2. pre_conv: [512, N] -> T-first [N, 512] -> causal conv k=3 -> [N, 1024]
        var x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, hidden)); // [N, 512]
        x = self.causalConv1d(x, c2w.pre_conv_w, c2w.pre_conv_b, 1, "pre_conv"); // [N, 1024]
        self.g.cb(x, "wav_pre_conv_out", -1);

        // 3. pre_transformer: back to C-first [1024, N], project down, run the layers, project back up
        var cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x)); // [1024, N]
        cur = llama.impl.llama_c.ggml_mul_mat(ctx0, c2w.tfm_in_proj_w, cur);
        cur = llama.impl.llama_c.ggml_add(ctx0, cur, c2w.tfm_in_proj_b); // [512 (tfm hidden), N]

        var il: c_int = 0;
        while (il < hparams.wav_tfm_n_layer) : (il += 1) {
            cur = self.tfmLayerForward(cur, &c2w.tfm_layers.items[@intCast(il)], il, 0);
        }

        cur = llama.impl.llama_c.ggml_rms_norm(ctx0, cur, hparams.wav_tfm_eps);
        cur = llama.impl.llama_c.ggml_mul(ctx0, cur, c2w.tfm_output_norm_w);
        cur = llama.impl.llama_c.ggml_mul_mat(ctx0, c2w.tfm_out_proj_w, cur);
        cur = llama.impl.llama_c.ggml_add(ctx0, cur, c2w.tfm_out_proj_b); // [1024, N]
        self.g.cb(cur, "wav_tfm_out", -1);

        // 4. upsample: 2x (causal ConvTranspose1d, stride 2 + ConvNeXt block), back to T-first
        // kernel == stride here, so there is no overlap tail to persist
        x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur)); // [N, 1024]
        for (c2w.upsample.items, 0..) |*up, iu| {
            x = self.causalConvTranspose1d(x, up.conv_w, up.conv_b, 2, "");
            x = self.convnextBlock(x, up, fmtName(self.arena, "up%zu", .{iu}));
            self.g.cb(x, "wav_upsample_out", @intCast(iu));
        }

        // 5. DAC decoder: conv_pre -> n blocks (SnakeBeta -> ConvTranspose1d -> 3 res units) -> conv_post
        x = self.causalConv1d(x, c2w.dac_entry_w, c2w.dac_entry_b, 1, "dac_entry");
        self.g.cb(x, "wav_dac_entry_out", -1);

        for (c2w.dac.items, 0..) |*blk, ib| {
            const stride: c_int = @intCast(@divTrunc(mtmd.graph.ne(blk.conv_w, 0), 2)); // kernel == 2*stride for all 4 blocks
            x = self.snake(x, blk.snake_alpha, blk.snake_beta);
            x = self.causalConvTranspose1d(x, blk.conv_w, blk.conv_b, stride, fmtName(self.arena, "dac%zu_tail", .{ib}));
            for (blk.res.items, 0..) |*res, ir| {
                x = self.dacResUnit(x, res, dac_dilations[ir], fmtName(self.arena, "dac%zu_res%zu", .{ ib, ir }));
            }
            self.g.cb(x, "wav_dac_block_out", @intCast(ib));
        }

        x = self.snake(x, c2w.dac_post_snake_alpha, c2w.dac_post_snake_beta);
        x = self.causalConv1d(x, c2w.dac_post_conv_w, c2w.dac_post_conv_b, 1, "dac_post_conv"); // [n_samples, 1]

        x = llama.impl.llama_c.ggml_clamp(ctx0, x, -1.0, 1.0);
        x = llama.impl.llama_c.ggml_reshape_1d(ctx0, x, mtmd.graph.ne(x, 0));
        self.g.cb(x, "wav_audio_out", -1);
        return x;
    }
};

/// Ports `list_c2w_state_slots` (qwen3tts-gen.cpp:619 @171527522): the
/// position counter, K/V per pre_transformer layer, and the left context or
/// tail of each stateful conv. The caller frees the slice with
/// Ports `nearest_code` (qwen3tts-gen.cpp:668 @171527522), a static member
/// of `mtmd_graph_qwen3tts_gen`: x `[dim, T]`, codebook `[dim, n_entries]`
/// to `[T]`, the index of the nearest entry; argmin |x - e|^2 = argmax
/// 2 x.e - |e|^2.
pub fn nearestCode(ctx0: ?*llama.impl.llama_c.ggml_context, x: mtmd.graph.T, codebook: mtmd.graph.T) mtmd.graph.T {
    const dots = llama.impl.llama_c.ggml_mul_mat(ctx0, codebook, x); // [n_entries, T]
    var norms = llama.impl.llama_c.ggml_sum_rows(ctx0, llama.impl.llama_c.ggml_sqr(ctx0, codebook)); // [1, n_entries]
    norms = llama.impl.llama_c.ggml_reshape_2d(ctx0, norms, mtmd.graph.ne(norms, 1), 1); // [n_entries, 1]
    return llama.impl.llama_c.ggml_argmax(ctx0, llama.impl.llama_c.ggml_sub(ctx0, llama.impl.llama_c.ggml_scale(ctx0, dots, 2.0), norms));
}

/// Ports `rvq_encode` (qwen3tts-gen.cpp:676 @171527522), a static member of
/// `mtmd_graph_qwen3tts_gen`: split RVQ (mimi), the first codebook on
/// `x_first`, the residual ones on `x_rest`, `cb_rest` stacked on dim 2.
/// Also used by the moshi encoder.
///
/// Parameters: `arena` owns the returned slice; `x_first`, `x_rest` `[dim, T]`.
/// Return: one `[T]` code tensor per codebook.
pub fn rvqEncode(arena: std.mem.Allocator, ctx0: ?*llama.impl.llama_c.ggml_context, x_first: mtmd.graph.T, cb_first: mtmd.graph.T, x_rest: mtmd.graph.T, cb_rest: mtmd.graph.T) mtmd.clip.Error![]mtmd.graph.T {
    var codes: std.ArrayList(mtmd.graph.T) = .empty;
    try codes.append(arena, nearestCode(ctx0, x_first, cb_first));

    const n_rest = mtmd.graph.ne(cb_rest, 2);
    var residual = x_rest;
    var i: i64 = 0;
    while (i < n_rest) : (i += 1) {
        const codebook = llama.impl.llama_c.ggml_view_2d(ctx0, cb_rest, mtmd.graph.ne(cb_rest, 0), mtmd.graph.ne(cb_rest, 1), mtmd.graph.nb(cb_rest, 1), @as(usize, @intCast(i)) * mtmd.graph.nb(cb_rest, 2));
        const code = nearestCode(ctx0, residual, codebook);
        try codes.append(arena, code);
        if (i + 1 < n_rest) {
            residual = llama.impl.llama_c.ggml_sub(ctx0, residual, llama.impl.llama_c.ggml_get_rows(ctx0, codebook, code));
        }
    }
    return codes.items;
}

/// `ref_enc_n_head`, `ref_enc_eps`, `ref_enc_rope_theta` (mtmd/models/models.h:452, 453, 454
/// @171527522), members of `mtmd_graph_qwen3tts_gen`: the reference encoder
/// transformer, see encoder_config in speech_tokenizer/config.json.
pub const ref_enc_n_head: c_int = 8;
pub const ref_enc_eps: f32 = 1e-5;
pub const ref_enc_rope_theta: f32 = 10000.0;

/// Ports `build_ref_encoder` (qwen3tts-gen.cpp:695 @171527522), a member of
/// `mtmd_graph_qwen3tts_gen`: the mimi encoder of the speech tokenizer, then
/// its RVQ (one semantic codebook and n_acoustic acoustic ones); outputs the
/// codes and their talker input rows.
fn buildRefEncoder(g: *mtmd.graph.Graph, arena: std.mem.Allocator) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const ctx0 = g.ctx0;
    const model = g.model;
    // the waveform comes in as a single-row "mel", [n_samples, 1]
    const inp_raw = g.buildInpRaw(1);
    var cur = llama.impl.llama_c.ggml_reshape_2d(ctx0, inp_raw, mtmd.graph.ne(inp_raw, 0), mtmd.graph.ne(inp_raw, 1));

    var seanet: mtmd.models.pockettts_seanet.Seanet = .init(g, arena);
    seanet.f32_im2col = true;
    seanet.pad_replicate_end = true;

    // the checkpoint is in the transformers layout, so rope rotates halves (neox)
    var mimi: mtmd.models.pockettts_spkenc.Spkenc = .init(g);
    mimi.tfm_n_head = ref_enc_n_head;
    mimi.tfm_eps = ref_enc_eps;
    mimi.tfm_rope_theta = ref_enc_rope_theta;
    mimi.tfm_rope_type = llama.impl.llama_c.GGML_ROPE_TYPE_NEOX;
    mimi.tfm_ffn_type = .gelu_erf;

    cur = mimi.encode(&seanet, cur, model.ref_enc_layers.items);
    cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur)); // [512, T]

    const codes = try rvqEncode(arena, ctx0, g.buildMm(model.ref_quant_first_in_w, cur), model.ref_quant_first_cb, g.buildMm(model.ref_quant_rest_in_w, cur), model.ref_quant_rest_cb);
    const n_acoustic = mtmd.graph.ne(model.ref_quant_rest_cb, 2);

    // talker input rows of the reference frames: codebook 0 from the talker table, the rest from the code predictor's
    var rows = llama.impl.llama_c.ggml_get_rows(ctx0, model.gen_code_out_embd_w, codes[0]);
    var gi: i64 = 1;
    while (gi <= n_acoustic) : (gi += 1) {
        const e = model.gen_code_embd_w;
        const embd = llama.impl.llama_c.ggml_view_2d(ctx0, e, mtmd.graph.ne(e, 0), mtmd.graph.ne(e, 1), mtmd.graph.nb(e, 1), @as(usize, @intCast(gi - 1)) * mtmd.graph.nb(e, 2));
        rows = llama.impl.llama_c.ggml_add(ctx0, rows, llama.impl.llama_c.ggml_get_rows(ctx0, embd, codes[@intCast(gi)]));
    }

    for (codes, 0..) |c, k| {
        const name = try std.fmt.allocPrintSentinel(arena, "out_ref_code_{d}", .{k}, 0);
        _ = llama.impl.llama_c.ggml_set_name(c, name.ptr);
        llama.impl.llama_c.ggml_set_output(c);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, c);
    }
    _ = llama.impl.llama_c.ggml_set_name(rows, "out_ref_rows");
    llama.impl.llama_c.ggml_set_output(rows);
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, rows);
    return g.gf;
}

/// `module.freeSlots`.
pub fn listStateSlots(hparams: *const mtmd.model.Hparams, model: *const mtmd.model.Model) mtmd.clip.Error![]mtmd.models.dispatch.StateSlot {
    const c2w = &model.c2w;
    var slots: std.ArrayList(mtmd.models.dispatch.StateSlot) = .empty;
    errdefer {
        for (slots.items) |s| std.heap.c_allocator.free(s.name);
        slots.deinit(std.heap.c_allocator);
    }

    if (c2w.dac_entry_w == null) return slots.toOwnedSlice(std.heap.c_allocator); // not a code2wav model, it keeps no state between calls

    try slots.append(std.heap.c_allocator, .{ .name = try std.heap.c_allocator.dupeSentinel(u8, "tfm_pos", 0), .ne0 = 1, .ne1 = 1 });

    // prefix is (W-1) frames, the batch itself gives the other N=W frames (see tfm_layer_forward)
    const d_head = @divTrunc(mtmd.graph.ne(c2w.tfm_layers.items[0].q_w, 1), hparams.wav_tfm_n_head);
    const kv_ch = d_head * hparams.wav_tfm_n_head_kv;
    const prefix: i64 = hparams.wav_tfm_swa - 1;
    var il: c_int = 0;
    while (il < hparams.wav_tfm_n_layer) : (il += 1) {
        try slots.append(std.heap.c_allocator, .{ .name = try mtmd.impl.stringFormat(std.heap.c_allocator, "tfm_k_%d", .{il}), .ne0 = kv_ch, .ne1 = prefix });
        try slots.append(std.heap.c_allocator, .{ .name = try mtmd.impl.stringFormat(std.heap.c_allocator, "tfm_v_%d", .{il}), .ne0 = kv_ch, .ne1 = prefix });
    }

    if (c2w.pre_conv_w != null) {
        try slots.append(std.heap.c_allocator, .{ .name = try std.heap.c_allocator.dupeSentinel(u8, "pre_conv", 0), .ne0 = mtmd.graph.ne(c2w.pre_conv_w, 0) - 1, .ne1 = mtmd.graph.ne(c2w.pre_conv_w, 1) });
    }

    for (c2w.upsample.items, 0..) |*up, iu| {
        try slots.append(std.heap.c_allocator, .{ .name = try mtmd.impl.stringFormat(std.heap.c_allocator, "up%zu_dwconv", .{iu}), .ne0 = mtmd.graph.ne(up.dwconv_w, 0) - 1, .ne1 = mtmd.graph.ne(up.dwconv_w, 2) });
    }

    try slots.append(std.heap.c_allocator, .{ .name = try std.heap.c_allocator.dupeSentinel(u8, "dac_entry", 0), .ne0 = mtmd.graph.ne(c2w.dac_entry_w, 0) - 1, .ne1 = mtmd.graph.ne(c2w.dac_entry_w, 1) });

    for (c2w.dac.items, 0..) |*blk, ib| {
        const stride = @divTrunc(mtmd.graph.ne(blk.conv_w, 0), 2); // kernel == 2*stride for all 4 blocks
        try slots.append(std.heap.c_allocator, .{ .name = try mtmd.impl.stringFormat(std.heap.c_allocator, "dac%zu_tail", .{ib}), .ne0 = stride, .ne1 = mtmd.graph.ne(blk.conv_w, 1) });
        for (blk.res.items, 0..) |*res, ir| {
            try slots.append(std.heap.c_allocator, .{ .name = try mtmd.impl.stringFormat(std.heap.c_allocator, "dac%zu_res%zu", .{ ib, ir }), .ne0 = (mtmd.graph.ne(res.conv1_w, 0) - 1) * dac_dilations[ir], .ne1 = mtmd.graph.ne(res.conv1_w, 1) });
        }
    }

    try slots.append(std.heap.c_allocator, .{ .name = try std.heap.c_allocator.dupeSentinel(u8, "dac_post_conv", 0), .ne0 = mtmd.graph.ne(c2w.dac_post_conv_w, 0) - 1, .ne1 = mtmd.graph.ne(c2w.dac_post_conv_w, 1) });

    return slots.toOwnedSlice(std.heap.c_allocator);
}

/// Ports `build` (qwen3tts-gen.cpp:740 @171527522), a member of
/// `mtmd_graph_qwen3tts_gen`, with the builder's parameters derived as
/// mtmd_get_graph_builder's `PROJECTOR_TYPE_QWEN3TTS_GEN` arm does
/// (mtmd-graph.cpp:1132 @171527522). Both sub-graphs are always built, so the
/// topology stays constant; `ggml_build_forward_select` picks the one that
/// runs.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const gen_process: mtmd.impl.GenProcessType = if (params) |p| p.gen_process else .gen_code;
    const top_k: c_int = if (params) |p| p.top_k else 50;
    const top_p: f32 = if (params) |p| p.top_p else 1.0;

    var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    if (gen_process == .tokenize) {
        return buildRefEncoder(g, arena);
    }

    const ctx0 = g.ctx0;
    const model = g.model;
    const hparams = g.hparams;

    mtmd.impl.ggmlAssert(g.n_batch == 1, "qwen3tts-gen.cpp", 745, "n_batch == 1"); // this module only ever processes one frame at a time

    const idx: c_int = switch (gen_process) {
        .gen_code => 0,
        .gen_wav => 1,
        else => mtmd.impl.abort("qwen3tts-gen.cpp", 751, "unknown gen_process"),
    };

    // ---- MTMD_SUBCTX_GEN_PROCESS_GEN_CODE: backbone hidden state -> 16 RVQ codes + next-step embd ----
    // not build_inp_raw(), a GEN_WAV call's `img` has no hidden-state data
    const h_state = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, g.n_mmproj_embd);
    _ = llama.impl.llama_c.ggml_set_name(h_state, "inp_raw"); // must keep this exact name, mtmd_subcontext::encode() sets it by name
    llama.impl.llama_c.ggml_set_input(h_state);

    const code0 = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, 1);
    _ = llama.impl.llama_c.ggml_set_name(code0, "inp_code0");
    llama.impl.llama_c.ggml_set_input(code0);

    var code0_embd = llama.impl.llama_c.ggml_get_rows(ctx0, model.gen_code_out_embd_w, code0);
    code0_embd = llama.impl.llama_c.ggml_reshape_1d(ctx0, code0_embd, mtmd.graph.ne(code0_embd, 0));
    g.cb(code0_embd, "code0_embd", -1);

    const n_acoustic = mtmd.graph.ne(model.gen_code_head_w, 2); // 15
    const n_codes: c_int = @intCast(n_acoustic + 1); // 16
    const n_kv_pad: i64 = n_codes;
    const n_layer = model.layers.items.len;
    const n_head = hparams.n_head;
    const n_head_kv = hparams.n_head_kv;
    const d_head = @divTrunc(mtmd.graph.ne(model.layers.items[0].q_w, 1), n_head);

    // zero-filled per layer k/v caches, so masked-out rows can't hold garbage
    const k_cache = try arena.alloc(mtmd.graph.T, n_layer);
    const v_cache = try arena.alloc(mtmd.graph.T, n_layer);
    for (0..n_layer) |il| {
        k_cache[il] = llama.impl.llama_c.ggml_fill(ctx0, llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, d_head * n_head_kv, n_kv_pad), 0.0);
        v_cache[il] = llama.impl.llama_c.ggml_fill(ctx0, llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, d_head * n_head_kv, n_kv_pad), 0.0);
    }

    const cg: CodeGen = .{ .g = mtmd.graph.Graph.initChild(g), .top_k = top_k, .top_p = top_p };

    var out_code_cache = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, 1, n_codes);
    out_code_cache = cg.cacheSet(out_code_cache, 0, code0);

    const inp_rand0 = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, 1);
    _ = llama.impl.llama_c.ggml_set_name(inp_rand0, "inp_rand_0");
    llama.impl.llama_c.ggml_set_input(inp_rand0);

    cg.prefill(k_cache, v_cache, &out_code_cache, h_state, code0_embd, inp_rand0);

    var gi: c_int = 1;
    while (gi < n_acoustic) : (gi += 1) {
        const inp_rand = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, 1);
        _ = llama.impl.llama_c.ggml_set_name(inp_rand, fmtName(arena, "inp_rand_%d", .{gi}).ptr);
        llama.impl.llama_c.ggml_set_input(inp_rand);
        out_code_cache = cg.step(k_cache, v_cache, out_code_cache, inp_rand, gi);
    }

    // output 1: this frame's 16 sampled codes, for the caller's code2wav window
    const out_codes = llama.impl.llama_c.ggml_cont(ctx0, out_code_cache);
    _ = llama.impl.llama_c.ggml_set_name(out_codes, "out_codes");
    llama.impl.llama_c.ggml_set_output(out_codes);

    // output 2: sum of all 16 codebook embeddings, fed back to the talker for the next frame
    var out_embd = code0_embd;
    var g2: i64 = 1;
    while (g2 <= n_acoustic) : (g2 += 1) {
        const code_g = llama.impl.llama_c.ggml_view_1d(ctx0, out_code_cache, 1, @as(usize, @intCast(g2)) * mtmd.graph.nb(out_code_cache, 1));

        const ew = model.gen_code_embd_w;
        const embd_g = llama.impl.llama_c.ggml_view_2d(ctx0, ew, mtmd.graph.ne(ew, 0), mtmd.graph.ne(ew, 1), mtmd.graph.nb(ew, 1), @as(usize, @intCast(g2 - 1)) * mtmd.graph.nb(ew, 2));
        var e = llama.impl.llama_c.ggml_get_rows(ctx0, embd_g, code_g);
        e = llama.impl.llama_c.ggml_reshape_1d(ctx0, e, mtmd.graph.ne(e, 0));

        out_embd = llama.impl.llama_c.ggml_add(ctx0, out_embd, e);
    }
    out_embd = llama.impl.llama_c.ggml_reshape_2d(ctx0, out_embd, mtmd.graph.ne(out_embd, 0), 1);
    g.cb(out_embd, "gen_audio_out", -1);

    // ---- MTMD_SUBCTX_GEN_PROCESS_GEN_WAV: 16 RVQ codes -> raw PCM ----
    const n_frames: i64 = hparams.wav_tfm_swa; // frames per batch, == the attention window

    const inp_codes = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, n_frames, n_codes);
    _ = llama.impl.llama_c.ggml_set_name(inp_codes, "inp_codes");
    llama.impl.llama_c.ggml_set_input(inp_codes);

    var c2w: Code2Wav = .{ .g = mtmd.graph.Graph.initChild(g), .arena = arena };
    const slots = try listStateSlots(hparams, model);
    defer mtmd.models.dispatch.freeSlots(slots);
    for (slots) |slot| {
        const t = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, slot.ne0, slot.ne1);
        _ = llama.impl.llama_c.ggml_set_name(t, fmtName(arena, "state_in_%s", .{slot.name.ptr}).ptr);
        llama.impl.llama_c.ggml_set_input(t);
        try c2w.state_in.put(arena, try arena.dupe(u8, slot.name), t);
    }

    const out_audio = c2w.decode(inp_codes);
    _ = llama.impl.llama_c.ggml_set_name(out_audio, "out_audio");
    llama.impl.llama_c.ggml_set_output(out_audio);

    for (c2w.state_out.items) |slot| {
        _ = llama.impl.llama_c.ggml_set_name(slot.t, fmtName(arena, "state_out_%s", .{slot.name.ptr}).ptr);
        llama.impl.llama_c.ggml_set_output(slot.t);
    }

    // out_embd goes last, mtmd_subcontext::encode() reads it back via ggml_graph_node(gf, -1)
    var outs: [2]?*llama.impl.llama_c.ggml_tensor = .{ out_codes, out_audio };
    _ = llama.impl.llama_c.ggml_build_forward_select(g.gf, &outs, 2, idx);
    for (c2w.state_out.items) |slot| {
        outs = .{ out_codes, slot.t };
        _ = llama.impl.llama_c.ggml_build_forward_select(g.gf, &outs, 2, idx);
    }
    outs = .{ out_embd, out_audio };
    _ = llama.impl.llama_c.ggml_build_forward_select(g.gf, &outs, 2, idx);

    return g.gf;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
