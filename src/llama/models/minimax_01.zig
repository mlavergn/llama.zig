//! MiniMax-Text-01: a mixture-of-experts model whose layers are mostly
//! lightning attention -- linear attention with a per-head exponential
//! decay, kept as a recurrent state -- with a softmax attention layer every
//! few layers.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/minimax-01.cpp` at v1.1.0
//! (`171527522`): `llama_model_minimax_01`'s `load_arch_hparams`,
//! `load_arch_tensors` and `build_arch_graph`, its `graph`, and the
//! `llm_graph_input_la` input that file defines for the decays.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `llama_model_minimax_01`'s `load_arch_hparams` (models/minimax-01.cpp:4 @171527522).
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;
    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;
    hp.f_residual_scale = (try meta.getKey(f32, .residual_scale, true, exc)).?;

    // n_embd_head_la sets the recurrent memory's n_embd_s.
    hp.n_embd_head_la = hp.n_embd_head_k_full;

    // The recurrent (lightning attention) layers.
    if (!try meta.getKeyOrArr(u32, .attention_recurrent_layers, &hp.is_recr_impl, hp.n_layer_all, false, exc)) {
        var full_attn_interval: u32 = 8;
        if (try meta.getKey(u32, .full_attention_interval, false, exc)) |v| full_attn_interval = v;
        var i: u32 = 0;
        while (i < hp.n_layer_all) : (i += 1) {
            hp.is_recr_impl[i] = @intFromBool(i < hp.nLayer() and llama.model.remU32(i + 1, full_attn_interval) != 0);
        }
    }

    self.type = switch (hp.nLayer()) {
        80 => .@"456b",
        else => .unknown,
    };
}

/// Ports `llama_model_minimax_01`'s `load_arch_tensors` (models/minimax-01.cpp:26 @171527522).
pub fn loadArchTensors(self: *llama.model.Model, _: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;
    const nr = llama.loader.tensor_not_required;

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);

    // Output.
    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);
    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, nr, exc);

    // Without an output, the input token embedding is used.
    if (self.output == null) {
        self.output = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, llama.loader.tensor_duplicated, exc);
    }

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        if (!hp.isRecr(@intCast(i))) {
            try self.createTensorQkv(layer, i, l.n_embd, l.n_embd_head_k * l.n_head, l.n_embd_k_gqa, l.n_embd_v_gqa, 0, exc);
        } else {
            layer.attn_norm_2 = try self.createTensor(.{ .tensor = .attn_norm_2, .suffix = "weight", .bid = i }, &.{l.n_embd_head_k * l.n_head}, 0, exc);
            layer.wqkv = try self.createTensor(.{ .tensor = .attn_qkv, .suffix = "weight", .bid = i }, &.{ l.n_embd, 3 * l.n_embd_head_k * l.n_head }, 0, exc);
            layer.wg = try self.createTensor(.{ .tensor = .attn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd_head_k * l.n_head }, 0, exc);
        }
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ l.n_embd_head_k * l.n_head, l.n_embd }, 0, exc);

        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.ffn_gate_inp = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_expert }, 0, exc);
        layer.ffn_gate_exps = try self.createTensor(.{ .tensor = .ffn_gate_exps, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff, l.n_expert }, nr, exc);
        layer.ffn_down_exps = try self.createTensor(.{ .tensor = .ffn_down_exps, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd, l.n_expert }, 0, exc);
        layer.ffn_up_exps = try self.createTensor(.{ .tensor = .ffn_up_exps, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff, l.n_expert }, 0, exc);
    }
}

/// Ports `llama_model_minimax_01`'s `build_arch_graph` (models/minimax-01.cpp:63 @171527522).
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    buildGraph(model, b);
}

/// Ports `llm_graph_input_la` (models/minimax-01.cpp:67 @171527522): the
/// lightning attention's per-head slopes and its decays relative to each
/// sequence's first position -- for every batch, one token
/// per sequence included, which takes no path of its own.
pub const InpLa = struct {
    /// A copy, as the C++ holds it: the input may outlive the
    /// graph that built it.
    hparams: llama.hparams.Hparams,

    /// F32 `[n_head]`.
    inp_slopes: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F32 `[1, n_head, n_batch]`.
    inp_q_decay: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F32 `[1, n_head, n_batch]`.
    inp_k_decay: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_batch, n_batch, n_head]`.
    inp_diag_decay: ?*llama.impl.llama_c.ggml_tensor = null,

    /// Ports `llm_graph_input_la`'s `set_input` (models/minimax-01.cpp:71
    /// @171527522). It assumes an equal ubatch split.
    pub fn setInput(self: *InpLa, ubatch_: ?*const llama.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const n_head: i64 = self.hparams.nHead(0);
        const n_seqs: i32 = @intCast(ubatch.n_seqs);
        const n_seqs_unq: i32 = @intCast(ubatch.n_seqs_unq);
        const n_tokens: i32 = @intCast(ubatch.n_tokens);
        const n_seq_tokens: i32 = @intCast(ubatch.n_seq_tokens);

        const p0 = std.heap.c_allocator.alloc(i32, @intCast(n_seqs_unq)) catch llama.impl.abort("models/minimax-01.cpp", 80, "out of memory");
        defer std.heap.c_allocator.free(p0);
        @memset(p0, std.math.maxInt(i32));

        // The lowest token position in the ubatch for each stream.
        var i: i32 = 0;
        while (i < n_tokens) : (i += 1) {
            const seq_id = ubatch.seq_id[@intCast(i)][0];
            const seq_idx: usize = @intCast(ubatch.seq_idx[@intCast(seq_id)]);
            const pos = ubatch.pos[@intCast(i)];
            if (p0[seq_idx] > pos) p0[seq_idx] = pos;
        }

        if (self.inp_slopes) |inp_slopes| {
            llama.impl.assert(llama.impl.llama_c.ggml_backend_buffer_is_host(inp_slopes.buffer), "models/minimax-01.cpp", 94, "ggml_backend_buffer_is_host(inp_slopes->buffer)");

            const data: [*]f32 = @ptrCast(@alignCast(inp_slopes.data));

            const start: f32 = stdlib.libm.powf(2, -stdlib.libm.powf(2, -(stdlib.libm.log2fInt(n_head) - 3)));
            const ratio = start;

            var h: i64 = 0;
            while (h < n_head) : (h += 1) {
                data[@intCast(h)] = start * stdlib.libm.powf(ratio, @floatFromInt(h));
            }
        }

        if (self.inp_q_decay) |inp_q_decay| {
            llama.impl.assert(llama.impl.llama_c.ggml_backend_buffer_is_host(inp_q_decay.buffer), "models/minimax-01.cpp", 107, "ggml_backend_buffer_is_host(inp_q_decay->buffer)");

            const slopes: [*]const f32 = @ptrCast(@alignCast(self.inp_slopes.?.data));
            const data: [*]f32 = @ptrCast(@alignCast(inp_q_decay.data));

            var s: i32 = 0;
            while (s < n_seqs) : (s += 1) {
                i = 0;
                while (i < n_seq_tokens) : (i += 1) {
                    const t: usize = @intCast(s * n_seq_tokens + i);
                    const seq_id = ubatch.seq_id[t][0];
                    const seq_idx: i64 = ubatch.seq_idx[@intCast(seq_id)];
                    const pos = ubatch.pos[t];
                    const pos_rel: c_int = pos - p0[@intCast(seq_idx)];

                    var h: i64 = 0;
                    while (h < n_head) : (h += 1) {
                        data[@intCast(seq_idx * n_head * n_seq_tokens + i * n_head + h)] = -slopes[@intCast(h)] * @as(f32, @floatFromInt(pos_rel + 1));
                    }
                }
            }
        }

        if (self.inp_k_decay) |inp_k_decay| {
            llama.impl.assert(llama.impl.llama_c.ggml_backend_buffer_is_host(inp_k_decay.buffer), "models/minimax-01.cpp", 127, "ggml_backend_buffer_is_host(inp_k_decay->buffer)");

            const slopes: [*]const f32 = @ptrCast(@alignCast(self.inp_slopes.?.data));
            const data: [*]f32 = @ptrCast(@alignCast(inp_k_decay.data));

            var s: i32 = 0;
            while (s < n_seqs) : (s += 1) {
                i = 0;
                while (i < n_seq_tokens) : (i += 1) {
                    const t: usize = @intCast(s * n_seq_tokens + i);
                    const seq_id = ubatch.seq_id[t][0];
                    const seq_idx: i64 = ubatch.seq_idx[@intCast(seq_id)];
                    const pos = ubatch.pos[t];
                    const pos_rel: c_int = pos - p0[@intCast(seq_idx)];

                    var h: i64 = 0;
                    while (h < n_head) : (h += 1) {
                        data[@intCast(seq_idx * n_head * n_seq_tokens + i * n_head + h)] = -slopes[@intCast(h)] * @as(f32, @floatFromInt(n_seq_tokens - pos_rel - 1));
                    }
                }
            }
        }

        if (self.inp_diag_decay) |inp_diag_decay| {
            llama.impl.assert(llama.impl.llama_c.ggml_backend_buffer_is_host(inp_diag_decay.buffer), "models/minimax-01.cpp", 147, "ggml_backend_buffer_is_host(inp_diag_decay->buffer)");

            const slopes: [*]const f32 = @ptrCast(@alignCast(self.inp_slopes.?.data));
            const data: [*]f32 = @ptrCast(@alignCast(inp_diag_decay.data));
            const T: i64 = n_seq_tokens;

            var s: i32 = 0;
            while (s < n_seqs) : (s += 1) {
                var h: i64 = 0;
                while (h < n_head) : (h += 1) {
                    var j: i32 = 0;
                    while (j < n_seq_tokens) : (j += 1) {
                        const tj: usize = @intCast(s * n_seq_tokens + j);
                        const seq_id = ubatch.seq_id[tj][0];
                        const seq_idx: i64 = ubatch.seq_idx[@intCast(seq_id)];
                        const pos_j = ubatch.pos[tj];
                        const pos_rel_j: c_int = pos_j - p0[@intCast(seq_idx)];

                        i = 0;
                        while (i < n_seq_tokens) : (i += 1) {
                            const pos_i = ubatch.pos[@intCast(s * n_seq_tokens + i)];
                            const pos_rel_i: c_int = pos_i - p0[@intCast(seq_idx)];

                            const index: c_int = pos_rel_j - pos_rel_i;
                            const s_index: f32 = if (index >= 0) -slopes[@intCast(h)] * @as(f32, @floatFromInt(index)) else -std.math.inf(f32);
                            data[@intCast(seq_idx * n_head * T * T + h * T * T + j * T + i)] = s_index;
                        }
                    }
                }
            }
        }
    }

    /// Ports `llm_graph_input_la`'s `can_reuse` (models/minimax-01.cpp:174
    /// @171527522): the decays' token counts are checked.
    pub fn canReuse(self: *InpLa, params: *const llama.graph.Params) bool {
        var res = true;

        const n_seq_tokens: i64 = params.ubatch.n_seq_tokens;
        res = res and (self.inp_q_decay != null and self.inp_q_decay.?.ne[2] == n_seq_tokens);
        res = res and (self.inp_k_decay != null and self.inp_k_decay.?.ne[2] == n_seq_tokens);
        res = res and (self.inp_diag_decay != null and self.inp_diag_decay.?.ne[1] == n_seq_tokens);

        return res;
    }
};

/// Ports the constructor of `llama_model_minimax_01`'s `graph`
/// (models/minimax-01.cpp:192 @171527522).
fn buildGraph(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_embd_head: i64 = hp.nEmbdHeadV(0);

    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), "models/minimax-01.cpp", 195, "n_embd_head == hparams.n_embd_head_k()");
    // The C++ does not assert n_embd_head == n_rot: MiniMax's head_dim is
    // 128 and n_rot 64.

    const n_seqs: i64 = b.ubatch.n_seqs;
    const n_seq_tokens: i64 = b.ubatch.n_seq_tokens;

    llama.impl.assert(n_seqs != 0, "models/minimax-01.cpp", 201, "n_seqs != 0");
    llama.impl.assert(b.ubatch.equalSeqs(), "models/minimax-01.cpp", 202, "ubatch.equal_seqs()");
    llama.impl.assert(b.ubatch.n_tokens == n_seq_tokens * n_seqs, "models/minimax-01.cpp", 203, "ubatch.n_tokens == n_seq_tokens * n_seqs");

    const n_head = b.n_head;

    var inpL = b.buildInpEmbd(model.tok_embd.?);

    const inp_hybrid = b.buildInpMemHybrid();
    const inp_rs = inp_hybrid.getRecr();

    const inp_pos = b.buildInpPos();
    const inp_out_ids = b.buildInpOutIds();

    const inp = std.heap.c_allocator.create(InpLa) catch llama.impl.abort("models/minimax-01.cpp", 218, "out of memory");
    inp.* = .{ .hparams = hp.* };

    inp.inp_slopes = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_head);
    llama.impl.llama_c.ggml_set_input(inp.inp_slopes);
    b.cb(inp.inp_slopes.?, "slopes", -1);

    inp.inp_q_decay = llama.impl.llama_c.ggml_new_tensor_4d(ctx, llama.impl.llama_c.GGML_TYPE_F32, 1, n_head, n_seq_tokens, n_seqs);
    llama.impl.llama_c.ggml_set_input(inp.inp_q_decay);
    b.cb(inp.inp_q_decay.?, "q_decay_exp", -1);

    inp.inp_k_decay = llama.impl.llama_c.ggml_new_tensor_4d(ctx, llama.impl.llama_c.GGML_TYPE_F32, 1, n_head, n_seq_tokens, n_seqs);
    llama.impl.llama_c.ggml_set_input(inp.inp_k_decay);
    b.cb(inp.inp_k_decay.?, "k_decay_exp", -1);

    inp.inp_diag_decay = llama.impl.llama_c.ggml_new_tensor_4d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_seq_tokens, n_seq_tokens, n_head, n_seqs);
    llama.impl.llama_c.ggml_set_input(inp.inp_diag_decay);
    b.cb(inp.inp_diag_decay.?, "diag_decay_exp", -1);

    const la = b.res.addInput(InpLa, inp);

    const slopes = la.inp_slopes.?;

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];
        b.res.t_layer_inp[@intCast(il)] = inpL;

        var inpSA = inpL;

        var cur = b.buildNorm(inpL, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        var residual = cur;

        // Self-attention.
        if (!hp.isRecr(@intCast(il))) {
            // A softmax attention layer.
            const qkv = b.buildQkv(layer, cur, n_embd_head, n_head, b.n_head_kv, il);
            var Qcur = qkv.q;
            var Kcur = qkv.k;
            const Vcur = qkv.v;

            Qcur = b.buildRope(Qcur, inp_pos, il);

            Kcur = b.buildRope(Kcur, inp_pos, il);

            b.cb(Qcur, "Qcur", il);
            b.cb(Kcur, "Kcur", il);
            b.cb(Vcur, "Vcur", il);

            cur = b.buildAttn(inp_hybrid.getAttn(), layer.wo, null, layer.wo_s, Qcur, Kcur, Vcur, null, null, null, 1.0 / stdlib.libm.sqrtfInt(n_embd_head), il);
        } else {
            // A lightning attention layer.
            const mctx_cur = inp_rs.mctx;
            const kv_head: usize = mctx_cur.getHead();

            // The C++'s TODO: the conv states are unneeded, but the
            // recurrent memory has no way to make them optional.
            const conv_states_all = mctx_cur.getRL(il);
            const conv_state_all = b.buildRs(inp_rs, conv_states_all, @intCast(hp.nEmbdR()), @intCast(n_seqs), null);
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, conv_state_all);

            const n_layer_f: f64 = @floatFromInt(b.n_layer - 1);
            const slope_scale: f32 = @floatCast(1.0 - 1.0 * @as(f64, @floatFromInt(il)) / n_layer_f + 1e-5);
            const slope_rate: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, slopes, slope_scale);
            b.cb(slope_rate, "slope_rate", il);

            cur = llama.impl.llama_c.ggml_reshape_4d(ctx, cur, cur.ne[0], n_seq_tokens, 1, n_seqs);

            var QKVcur = b.buildLoraMm(layer.wqkv.?, cur, null);
            b.cb(QKVcur, "QKVcur", il);

            QKVcur = llama.impl.llama_c.ggml_silu(ctx, QKVcur);
            b.cb(QKVcur, "QKVcur_silu", il);

            QKVcur = llama.impl.llama_c.ggml_reshape_4d(ctx, QKVcur, n_embd_head * 3, n_head, n_seq_tokens, n_seqs);

            const es = llama.impl.llama_c.ggml_element_size(QKVcur);
            const head_bytes: usize = @intCast(n_embd_head);
            const Qcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, QKVcur, n_embd_head, n_head, n_seq_tokens, n_seqs, QKVcur.nb[1], QKVcur.nb[2], QKVcur.nb[3], 0 * es * head_bytes);
            const Kcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, QKVcur, n_embd_head, n_head, n_seq_tokens, n_seqs, QKVcur.nb[1], QKVcur.nb[2], QKVcur.nb[3], 1 * es * head_bytes);
            const Vcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, QKVcur, n_embd_head, n_head, n_seq_tokens, n_seqs, QKVcur.nb[1], QKVcur.nb[2], QKVcur.nb[3], 2 * es * head_bytes);

            b.cb(Qcur, "Qcur", il);
            b.cb(Kcur, "Kcur", il);
            b.cb(Vcur, "Vcur", il);

            // The previous KV.
            const la_states_all = mctx_cur.getSL(il);
            const n_embd_s: usize = hp.nEmbdS();
            const state = b.buildRs(inp_rs, la_states_all, @intCast(n_embd_s), @intCast(n_seqs), null);

            const kv_old: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, state, n_embd_head, n_embd_head, n_head, n_seqs);
            b.cb(kv_old, "kv_old", il);

            var qkv: ?*llama.impl.llama_c.ggml_tensor = null;
            var kv_new: ?*llama.impl.llama_c.ggml_tensor = null;

            {
                // Lightning attention.
                const q_decay_exp = la.inp_q_decay;
                const k_decay_exp = la.inp_k_decay;
                const diag_decay_exp = la.inp_diag_decay;

                const q_decay: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_exp(ctx, llama.impl.llama_c.ggml_scale(ctx, q_decay_exp, slope_scale));
                b.cb(q_decay, "q_decay", il);
                const k_decay: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_exp(ctx, llama.impl.llama_c.ggml_scale(ctx, k_decay_exp, slope_scale));
                b.cb(k_decay, "k_decay", il);
                const diag_decay: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_exp(ctx, llama.impl.llama_c.ggml_scale(ctx, diag_decay_exp, slope_scale));
                b.cb(diag_decay, "diag_decay", il);

                const q_s: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, Qcur, q_decay);
                b.cb(q_s, "q_s", il);

                const q_s_trans: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_permute(ctx, q_s, 0, 2, 1, 3);
                b.cb(q_s_trans, "q_s_trans", il);

                const qkv_none_diag: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, kv_old, q_s_trans);
                b.cb(qkv_none_diag, "qkv_none_diag", il);

                const q_trans: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_permute(ctx, Qcur, 0, 2, 1, 3);
                b.cb(q_trans, "q_trans", il);

                const k_trans: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_permute(ctx, Kcur, 0, 2, 1, 3);
                b.cb(k_trans, "k_trans", il);

                var qk: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, k_trans, q_trans);
                b.cb(qk, "qk", il);

                qk = llama.impl.llama_c.ggml_mul(ctx, qk, diag_decay);
                b.cb(qk, "qk_s", il);

                const v_trans: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, Vcur, 1, 2, 0, 3));
                b.cb(v_trans, "v_trans", il);

                const qkv_diag: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, v_trans, qk);
                b.cb(qkv_diag, "qkv_diag", il);

                qkv = llama.impl.llama_c.ggml_add(ctx, qkv_none_diag, qkv_diag);
                b.cb(qkv.?, "qkv", il);

                llama.impl.llama_c.ggml_build_forward_expand(b.gf, qkv);

                const slopes_neg: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, slope_rate, @floatCast(-1.0 * @as(f64, @floatFromInt(n_seq_tokens))));
                b.cb(slopes_neg, "slopes_neg", il);

                const block_decay: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_exp(ctx, slopes_neg);
                b.cb(block_decay, "block_decay", il);

                const block_decay_3d: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, block_decay, 1, 1, n_head);
                b.cb(block_decay_3d, "block_decay_3d", il);

                const kv_old_s: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, kv_old, block_decay_3d);
                b.cb(kv_old_s, "kv_old_s", il);

                const k_after_decay: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, Kcur, k_decay);
                b.cb(k_after_decay, "k_after_decay", il);

                const k_after_decay_trans: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, k_after_decay, 1, 2, 0, 3));
                b.cb(k_after_decay_trans, "k_after_decay_trans", il);

                const kv_cur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, k_after_decay_trans, v_trans);
                b.cb(kv_cur, "kv_cur", il);

                kv_new = llama.impl.llama_c.ggml_add(ctx, kv_old_s, kv_cur);
                b.cb(kv_new.?, "kv_new", il);
            }

            // Store the new KV.
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, llama.impl.llama_c.ggml_cpy(ctx, kv_new, llama.impl.llama_c.ggml_view_1d(ctx, la_states_all, @as(i64, @intCast(n_embd_s)) * n_seqs, kv_head * n_embd_s * llama.impl.llama_c.ggml_element_size(la_states_all))));

            var qkv_p: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, qkv, 0, 2, 1, 3));
            b.cb(qkv_p, "qkv_permuted", il);

            qkv_p = llama.impl.llama_c.ggml_reshape_4d(ctx, qkv_p, qkv_p.ne[0] * qkv_p.ne[1], qkv_p.ne[2], 1, qkv_p.ne[3]);

            // Norm.
            const qkv_norm = b.buildNorm(qkv_p, layer.attn_norm_2, null, .rms, il);
            b.cb(qkv_norm, "qkv_norm", il);

            var g = b.buildLoraMm(layer.wg.?, cur, null);
            b.cb(g, "g", il);

            g = llama.impl.llama_c.ggml_sigmoid(ctx, g);
            b.cb(g, "g_sigm", il);

            cur = llama.impl.llama_c.ggml_mul(ctx, g, qkv_norm);

            cur = b.buildLoraMm(layer.wo.?, cur, null);
            b.cb(cur, "attn_out", il);

            cur = llama.impl.llama_c.ggml_reshape_2d(ctx, cur, cur.ne[0], n_seq_tokens * n_seqs);
            b.cb(cur, "attn_out", il);
        }

        if (il == b.n_layer - 1) {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
            inpSA = llama.impl.llama_c.ggml_get_rows(ctx, inpSA, inp_out_ids);
            residual = llama.impl.llama_c.ggml_get_rows(ctx, residual, inp_out_ids);
        }

        residual = llama.impl.llama_c.ggml_scale(ctx, residual, hp.f_residual_scale);
        b.cb(residual, "residual_scaled_attn", il);

        const ffn_inp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, cur, residual);
        b.cb(ffn_inp, "ffn_inp", il);

        // The MoE branch.
        cur = b.buildNorm(ffn_inp, layer.ffn_norm, null, .rms, il);
        b.cb(cur, "ffn_norm", il);

        residual = cur;

        cur = b.buildMoeFfn(cur, .{
            .gate_inp = layer.ffn_gate_inp,
            .up_exps = layer.ffn_up_exps,
            .gate_exps = layer.ffn_gate_exps,
            .down_exps = layer.ffn_down_exps.?,
            .exp_probs_b = layer.ffn_exp_probs_b,
            .n_expert = b.n_expert,
            .n_expert_used = b.n_expert_used,
            .type_op = .silu,
            .norm_w = true,
            .w_scale = hp.expert_weights_scale,
            .gating_op = .softmax,
        }, il);
        b.cb(cur, "ffn_moe_out", il);

        residual = llama.impl.llama_c.ggml_scale(ctx, residual, hp.f_residual_scale);
        b.cb(residual, "residual_scaled_ffn", il);

        cur = llama.impl.llama_c.ggml_add(ctx, cur, residual);
        b.cb(cur, "ffn_out", il);

        cur = b.buildCvec(cur, il);
        b.cb(cur, "l_out", il);

        // The next layer's input.
        inpL = cur;
    }

    var cur = inpL;

    cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);

    b.cb(cur, "result_norm", -1);
    b.res.t_embd = cur;

    // The LM head.
    cur = b.buildLoraMm(model.output.?, cur, model.output_s);

    b.cb(cur, "result_output", -1);
    b.res.t_logits = cur;
}

/// Ports `llama_model_minimax_01`'s `graph_nodes_per_tensor` (src/models/models.h:2833
/// @171527522): the graph size budget, in nodes per model tensor.
///
/// Return: 32.
pub fn graphNodesPerTensor(_: *const llama.model.Model) u32 {
    return 32;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
