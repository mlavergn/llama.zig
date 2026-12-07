//! Zonos3: the TTS backbone of ZONOS3 (its ten audio heads are in the
//! mmproj), a hybrid of gated-delta-net layers in the Qwen3.5 layout and
//! gated full attention, with a latent mixture of experts past the dense
//! leading layers, and full attention residuals: every sublayer reads a
//! softmax mix of the embedding and every sublayer output before it.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/zonos3.cpp` at v1.1.0 (`171527522`):
//! `llama_model_zonos3`'s `load_arch_hparams`, `load_arch_tensors` and
//! `build_arch_graph`, and its `graph` with `attn_res_push`,
//! `attn_res_route`, `build_layer_attn`, `build_layer_gdn` and
//! `build_layer_ffn`. Also from `llama.cpp/src/models/models.h`: the
//! declaration of `llama_model_zonos3`, with its `graph_nodes_per_tensor`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

const src = "models/zonos3.cpp";

// Mirrors the declaration of `llama_model_zonos3` (src/models/models.h:852 @171527522).

/// Ports `llama_model_zonos3`'s `load_arch_hparams` (models/zonos3.cpp:6 @171527522).
///
/// Parameters:
/// - `self`: the model whose hyperparameters are read.
/// - `ml`: the loader, borrowed for the call.
/// - `exc`: receives the exception on a throw.
///
/// Return: nothing, or `error.Thrown` on a missing key or a zero full-attention interval.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;
    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;

    hp.ssm_d_conv = (try meta.getKey(u32, .ssm_conv_kernel, true, exc)).?;
    hp.ssm_d_inner = (try meta.getKey(u32, .ssm_inner_size, true, exc)).?;
    hp.ssm_d_state = (try meta.getKey(u32, .ssm_state_size, true, exc)).?;
    hp.ssm_dt_rank = (try meta.getKey(u32, .ssm_time_step_rank, true, exc)).?;
    hp.ssm_n_group = (try meta.getKey(u32, .ssm_group_count, true, exc)).?;

    if (!try meta.getKeyOrArr(u32, .attention_recurrent_layers, &hp.is_recr_impl, hp.n_layer_all, false, exc)) {
        const full_attn_interval: u32 = (try meta.getKey(u32, .full_attention_interval, true, exc)).?;
        if (full_attn_interval == 0) {
            return exc.throw(.runtime_error, "zonos3: full_attention_interval must be > 0", .{});
        }
        var i: u32 = 0;
        while (i < hp.n_layer_all) : (i += 1) {
            hp.is_recr_impl[i] = @intFromBool((i +% 1) % full_attn_interval != 0);
        }
    }

    hp.n_layer_dense_lead = (try meta.getKey(u32, .leading_dense_block_count, true, exc)).?;
    _ = try meta.getKeyOrArr(u32, .expert_feed_forward_length, &hp.n_ff_exp_arr, hp.n_layer_all, true, exc);
    hp.moe_latent_size = (try meta.getKey(u32, .moe_latent_size, true, exc)).?;

    // The router picks the top-k of logits + bias, then takes a softmax
    // over the picked logits.
    hp.expert_gating_func = @backingInt(llama.hparams.ExpertGatingFunc.softmax_weight);
    hp.expert_weights_norm = false;

    self.type = switch (hp.nLayer()) {
        11 => .@"0_8b",
        else => .unknown,
    };
}

/// Ports `llama_model_zonos3`'s `load_arch_tensors` (models/zonos3.cpp:40 @171527522).
///
/// Parameters:
/// - `self`: the model whose tensors are created.
/// - `exc`: receives the exception on a throw.
///
/// Return: nothing, or `error.Thrown` on a missing or misshapen tensor.
pub fn loadArchTensors(self: *llama.model.Model, _: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);

    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);
    self.output_res_score = try self.createTensor(.{ .tensor = .output_res_score, .suffix = "weight" }, &.{l.n_embd}, 0, exc);
    // No output head, the logits are unused; the embedding table is reused
    // so a sampler can still run.
    self.output = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, llama.loader.tensor_duplicated, exc);

    const d_inner: i64 = hp.ssm_d_inner;
    const head_dim: i64 = hp.ssm_d_state;
    const n_gdn_head: i64 = hp.ssm_dt_rank;
    const n_latent: i64 = hp.moe_latent_size;
    const n_ff_exp: i64 = hp.nFfExp(0);

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.attn_res_score = try self.createTensor(.{ .tensor = .attn_res_score, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.ffn_res_score = try self.createTensor(.{ .tensor = .ffn_res_score, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        if (hp.isRecr(@intCast(i))) {
            // Split from the fused GDN in_proj at conversion, the same
            // layout as Qwen3.5.
            layer.wqkv = try self.createTensor(.{ .tensor = .attn_qkv, .suffix = "weight", .bid = i }, &.{ l.n_embd, 3 * d_inner }, 0, exc);
            layer.wqkv_gate = try self.createTensor(.{ .tensor = .attn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, d_inner }, 0, exc); // z gate
            layer.ssm_conv1d = try self.createTensor(.{ .tensor = .ssm_conv1d, .suffix = "weight", .bid = i }, &.{ hp.ssm_d_conv, 3 * d_inner }, 0, exc);
            layer.ssm_dt = try self.createTensor(.{ .tensor = .ssm_dt, .suffix = "bias", .bid = i }, &.{n_gdn_head}, 0, exc);
            layer.ssm_a = try self.createTensor(.{ .tensor = .ssm_a_noscan, .bid = i }, &.{n_gdn_head}, 0, exc);
            layer.ssm_alpha = try self.createTensor(.{ .tensor = .ssm_alpha, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_gdn_head }, 0, exc);
            layer.ssm_beta = try self.createTensor(.{ .tensor = .ssm_beta, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_gdn_head }, 0, exc);
            layer.ssm_norm = try self.createTensor(.{ .tensor = .ssm_norm, .suffix = "weight", .bid = i }, &.{head_dim}, 0, exc);
            layer.ssm_out = try self.createTensor(.{ .tensor = .ssm_out, .suffix = "weight", .bid = i }, &.{ d_inner, l.n_embd }, 0, exc);
        } else {
            try self.createTensorQkv(layer, i, l.n_embd, l.n_embd_head_k * l.n_head, l.n_embd_k_gqa, l.n_embd_v_gqa, 0, exc);
            layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ l.n_embd_head_k * l.n_head, l.n_embd }, 0, exc);
            // The per-head scale of the normalized Q; the QK norm itself has
            // no weight.
            layer.attn_q_norm = try self.createTensor(.{ .tensor = .attn_q_norm, .suffix = "weight", .bid = i }, &.{ l.n_embd_head_k, l.n_head }, 0, exc);
            // The per-head output gate, the same name as the GDN z gate.
            layer.wqkv_gate = try self.createTensor(.{ .tensor = .attn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_head }, 0, exc);
        }

        if (@as(u32, @intCast(i)) < hp.n_layer_dense_lead) {
            layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
            layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
            layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd }, 0, exc);
        } else {
            layer.ffn_gate_inp = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_expert }, 0, exc);
            layer.ffn_exp_probs_b = try self.createTensor(.{ .tensor = .ffn_exp_probs_b, .suffix = "bias", .bid = i }, &.{l.n_expert}, 0, exc);
            layer.ffn_latent_down = try self.createTensor(.{ .tensor = .ffn_latent_down, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_latent }, 0, exc);
            layer.ffn_latent_up = try self.createTensor(.{ .tensor = .ffn_latent_up, .suffix = "weight", .bid = i }, &.{ n_latent, l.n_embd }, 0, exc);
            layer.ffn_gate_exps = try self.createTensor(.{ .tensor = .ffn_gate_exps, .suffix = "weight", .bid = i }, &.{ n_latent, n_ff_exp, l.n_expert }, 0, exc);
            layer.ffn_up_exps = try self.createTensor(.{ .tensor = .ffn_up_exps, .suffix = "weight", .bid = i }, &.{ n_latent, n_ff_exp, l.n_expert }, 0, exc);
            layer.ffn_down_exps = try self.createTensor(.{ .tensor = .ffn_down_exps, .suffix = "weight", .bid = i }, &.{ n_ff_exp, n_latent, l.n_expert }, 0, exc);
        }
    }
}

/// Ports `llama_model_zonos3`'s `graph_nodes_per_tensor` (src/models/models.h:856 @171527522).
///
/// Parameters:
/// - `model`: the model (unused).
///
/// Return: the graph size budget, 32 nodes per tensor.
pub fn graphNodesPerTensor(_: *const llama.model.Model) u32 {
    return 32;
}

/// Ports `llama_model_zonos3`'s `build_arch_graph` (models/zonos3.cpp:100 @171527522).
///
/// Parameters:
/// - `model`: the model, borrowed for the build.
/// - `b`: the graph builder.
///
/// Return: nothing; the graph is in `b`.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    var g: Graph = .{ .model = model, .b = b };
    g.build();
}

/// `llama_model_zonos3`'s `graph`: the builder and the full AttnRes bank.
const Graph = struct {
    model: *const llama.model.Model,
    b: *const llama.graph.Builder,
    /// The full AttnRes bank: the embedding and every sublayer output so
    /// far, `[n_embd, n_src, n_tokens]`.
    bank: ?*llama.impl.llama_c.ggml_tensor = null,

    /// Ports the constructor of `llama_model_zonos3`'s `graph` (models/zonos3.cpp:104 @171527522).
    fn build(self: *Graph) void {
        const model = self.model;
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const eps = hp.f_norm_rms_eps;

        var cur: *llama.impl.llama_c.ggml_tensor = undefined;

        var inpL: *llama.impl.llama_c.ggml_tensor = b.buildInpEmbd(model.tok_embd.?);

        const inp = b.buildInpMemHybrid();

        const inp_pos = b.buildInpPos();
        const inp_out_ids = b.buildInpOutIds();

        // The summed row embedding goes through a weightless norm.
        inpL = llama.impl.llama_c.ggml_rms_norm(ctx, inpL, eps);
        b.cb(inpL, "emb_norm", -1);
        self.attnResPush(inpL);

        var il: c_int = 0;
        while (il < b.n_layer) : (il += 1) {
            const layer = &model.layers[@intCast(il)];

            cur = self.attnResRoute(layer.attn_res_score.?, il);
            cur = b.buildNorm(cur, layer.attn_norm, null, .rms, il);
            b.cb(cur, "attn_norm", il);

            if (hp.isRecr(@intCast(il))) {
                cur = self.buildLayerGdn(inp.getRecr(), cur, il);
            } else {
                cur = self.buildLayerAttn(inp.getAttn(), cur, inp_pos, il);
            }
            b.cb(cur, "attn_out", il);
            self.attnResPush(cur);

            cur = self.attnResRoute(layer.ffn_res_score.?, il);
            cur = b.buildNorm(cur, layer.ffn_norm, null, .rms, il);
            b.cb(cur, "ffn_norm", il);

            cur = self.buildLayerFfn(cur, il);
            cur = b.buildCvec(cur, il);
            b.cb(cur, "l_out", il);
            self.attnResPush(cur);
        }

        cur = self.attnResRoute(model.output_res_score.?, -1);
        cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);

        cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);
        b.cb(cur, "result_norm", -1);
        b.res.t_embd = cur;

        cur = b.buildLoraMm(model.output.?, cur, model.output_s);
        b.cb(cur, "result_output", -1);
        b.res.t_logits = cur;
    }

    /// Ports `llama_model_zonos3::graph`'s `attn_res_push`
    /// (models/zonos3.cpp:161 @171527522): appends a source to the bank.
    fn attnResPush(self: *Graph, cur: *llama.impl.llama_c.ggml_tensor) void {
        const b = self.b;
        const s: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(b.ctx0, cur, b.n_embd, 1, b.n_tokens);
        self.bank = if (self.bank) |bank| llama.impl.llama_c.ggml_concat(b.ctx0, bank, s, 1) else s;
    }

    /// Ports `llama_model_zonos3::graph`'s `attn_res_route`
    /// (models/zonos3.cpp:167 @171527522): a softmax over the bank's
    /// sources, scored by `query . rms_norm(source)`; the sum uses the raw
    /// sources.
    fn attnResRoute(self: *Graph, query: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const bank = self.bank.?;
        const n_src = bank.ne[1];

        var scores: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_rms_norm(ctx, bank, b.hparams.f_norm_rms_eps);
        scores = llama.impl.llama_c.ggml_mul(ctx, scores, query);
        scores = llama.impl.llama_c.ggml_sum_rows(ctx, scores); // [1, n_src, n_tokens]
        scores = llama.impl.llama_c.ggml_reshape_2d(ctx, scores, n_src, b.n_tokens);

        const probs: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_soft_max(ctx, scores);
        b.cb(probs, "attn_res_probs", il);

        return llama.impl.llama_c.ggml_dsv4_hc_pre(ctx, bank, probs);
    }

    /// Ports `llama_model_zonos3::graph`'s `build_layer_attn`
    /// (models/zonos3.cpp:181 @171527522): attention with a weightless QK
    /// norm, a per-head Q scale and a per-head sigmoid output gate.
    fn buildLayerAttn(self: *Graph, inp: *llama.graph.InpAttnKv, cur_: *llama.impl.llama_c.ggml_tensor, inp_pos: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const layer = &self.model.layers[@intCast(il)];
        const n_head = b.n_head;
        const n_tokens = b.n_tokens;

        const n_embd_head: i64 = hp.nEmbdHeadV(0);
        llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), src, 189, "n_embd_head == hparams.n_embd_head_k()");

        // The reference QK norm has no weight and a fixed eps.
        const qk_norm_eps: f32 = 1e-6;

        const qkv = b.buildQkv(layer, cur_, n_embd_head, n_head, b.n_head_kv, il);
        var Qcur = qkv.q;
        var Kcur = qkv.k;
        const Vcur = qkv.v;

        var gate: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(layer.wqkv_gate.?, cur_, null);
        gate = llama.impl.llama_c.ggml_sigmoid(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, gate, 1, n_head, n_tokens));
        b.cb(gate, "attn_gate", il);

        Qcur = llama.impl.llama_c.ggml_rms_norm(ctx, Qcur, qk_norm_eps);
        Qcur = llama.impl.llama_c.ggml_mul(ctx, Qcur, layer.attn_q_norm);
        Kcur = llama.impl.llama_c.ggml_rms_norm(ctx, Kcur, qk_norm_eps);
        b.cb(Qcur, "Qcur_normed", il);
        b.cb(Kcur, "Kcur_normed", il);

        Qcur = b.buildRope(Qcur, inp_pos, il);
        Kcur = b.buildRope(Kcur, inp_pos, il);
        b.cb(Qcur, "Qcur", il);
        b.cb(Kcur, "Kcur", il);
        b.cb(Vcur, "Vcur", il);

        var cur = b.buildAttn(inp, null, null, null, Qcur, Kcur, Vcur, null, null, null, 1.0 / stdlib.libm.sqrtfInt(n_embd_head), il);
        b.cb(cur, "attn_pregate", il);

        cur = llama.impl.llama_c.ggml_reshape_3d(ctx, cur, n_embd_head, n_head, n_tokens);
        cur = llama.impl.llama_c.ggml_mul(ctx, cur, gate);
        cur = llama.impl.llama_c.ggml_reshape_2d(ctx, cur, n_embd_head * n_head, n_tokens);
        b.cb(cur, "attn_gated", il);

        return b.buildLoraMm(layer.wo.?, cur, layer.wo_s);
    }

    /// Ports `llama_model_zonos3::graph`'s `build_layer_gdn`
    /// (models/zonos3.cpp:226 @171527522): Qwen3.5's `build_layer_attn_linear`
    /// with the reference L2 norm eps.
    fn buildLayerGdn(self: *Graph, inp: *llama.graph.InpRs, cur_: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const layer = &self.model.layers[@intCast(il)];
        const mctx_cur = inp.mctx;

        const d_inner: i64 = hp.ssm_d_inner;
        const n_seqs: i64 = b.ubatch.n_seqs;
        const head_k_dim: i64 = hp.ssm_d_state;
        const num_k_heads: i64 = hp.ssm_n_group;
        const num_v_heads: i64 = hp.ssm_dt_rank;
        const head_v_dim: i64 = @divTrunc(d_inner, num_v_heads);
        const n_seq_tokens: i64 = b.ubatch.n_seq_tokens;

        llama.impl.assert(n_seqs != 0, src, 241, "n_seqs != 0");
        llama.impl.assert(b.ubatch.equalSeqs(), src, 242, "ubatch.equal_seqs()");
        llama.impl.assert(b.ubatch.n_tokens == n_seq_tokens * n_seqs, src, 243, "ubatch.n_tokens == n_seq_tokens * n_seqs");
        llama.impl.assert(num_k_heads == num_v_heads, src, 244, "num_k_heads == num_v_heads");

        var qkv_mixed: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(layer.wqkv.?, cur_, layer.wqkv_s);
        qkv_mixed = llama.impl.llama_c.ggml_reshape_3d(ctx, qkv_mixed, qkv_mixed.ne[0], n_seq_tokens, n_seqs);
        b.cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        const z: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(layer.wqkv_gate.?, cur_, layer.wqkv_gate_s);
        b.cb(z, "z", il);

        var beta: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(layer.ssm_beta.?, cur_, layer.ssm_beta_s);
        beta = llama.impl.llama_c.ggml_reshape_4d(ctx, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
        beta = llama.impl.llama_c.ggml_sigmoid(ctx, beta);
        b.cb(beta, "beta_sigmoid", il);

        var alpha: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(layer.ssm_alpha.?, cur_, layer.ssm_alpha_s);
        alpha = llama.impl.llama_c.ggml_reshape_3d(ctx, alpha, num_v_heads, n_seq_tokens, n_seqs);

        const alpha_softplus: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_softplus(ctx, llama.impl.llama_c.ggml_add(ctx, alpha, layer.ssm_dt));
        var gate: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, alpha_softplus, layer.ssm_a); // -A_log.exp() * softplus
        gate = llama.impl.llama_c.ggml_reshape_4d(ctx, gate, 1, num_v_heads, n_seq_tokens, n_seqs);
        b.cb(gate, "gate", il);

        const conv_states_all = mctx_cur.getRL(il);
        const ssm_states_all = mctx_cur.getSL(il);

        const conv_kernel: *llama.impl.llama_c.ggml_tensor = layer.ssm_conv1d.?;
        const conv_kernel_size = conv_kernel.ne[0];
        const conv_channels = d_inner + 2 * num_k_heads * head_k_dim;

        const conv_input = llama.models.delta_net.buildConvState(b, inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

        var state: *llama.impl.llama_c.ggml_tensor = b.buildRs(inp, ssm_states_all, @intCast(hp.nEmbdS()), @intCast(n_seqs), null);
        state = llama.impl.llama_c.ggml_reshape_4d(ctx, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);

        const conv_out: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_silu(ctx, llama.impl.llama_c.ggml_ssm_conv(ctx, conv_input, conv_kernel));
        b.cb(conv_out, "conv_output_silu", il);

        const qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
        const ty = conv_out.type;
        const nb1_qkv = llama.impl.llama_c.ggml_row_size(ty, qkv_dim);
        const nb2_qkv = nb1_qkv * @as(usize, @intCast(n_seq_tokens));

        var q_conv: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(ty, head_k_dim), nb1_qkv, nb2_qkv, 0);
        var k_conv: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(ty, head_k_dim), nb1_qkv, nb2_qkv, llama.impl.llama_c.ggml_row_size(ty, head_k_dim * num_k_heads));
        const v_conv: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, conv_out, head_v_dim, num_v_heads, n_seq_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(ty, head_v_dim), nb1_qkv, nb2_qkv, llama.impl.llama_c.ggml_row_size(ty, 2 * head_k_dim * num_k_heads));

        // The reference L2 norm is x * rsqrt(sum(x^2) + 1e-6).
        q_conv = llama.models.delta_net.buildGdnL2Norm(ctx, q_conv, 1e-6);
        k_conv = llama.models.delta_net.buildGdnL2Norm(ctx, k_conv, 1e-6);
        b.cb(q_conv, "q_conv_predelta", il);
        b.cb(k_conv, "k_conv_predelta", il);
        b.cb(v_conv, "v_conv_predelta", il);

        var output = llama.models.delta_net.buildRecurrentAttn(b, inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

        // The gated norm: rms_norm(output) * silu(z), per head.
        const z_4d: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
        output = b.buildNorm(output, layer.ssm_norm, null, .rms, il);
        output = llama.impl.llama_c.ggml_mul(ctx, output, llama.impl.llama_c.ggml_silu(ctx, z_4d));

        output = llama.impl.llama_c.ggml_reshape_2d(ctx, output, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
        b.cb(output, "linear_attn_gated", il);

        return b.buildLoraMm(layer.ssm_out.?, output, layer.ssm_out_s);
    }

    /// Ports `llama_model_zonos3::graph`'s `build_layer_ffn`
    /// (models/zonos3.cpp:313 @171527522): the dense FFN, or the latent
    /// mixture of experts whose router reads the full-width input.
    fn buildLayerFfn(self: *Graph, cur_: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const layer = &self.model.layers[@intCast(il)];
        var cur = cur_;

        if (layer.ffn_gate_inp == null) {
            cur = b.buildFfn(cur, layer.ffn_up, null, layer.ffn_up_s, layer.ffn_gate, null, layer.ffn_gate_s, layer.ffn_down, null, layer.ffn_down_s, null, .silu, .par, il);
            b.cb(cur, "ffn_out", il);
            return cur;
        }

        // The router reads the full-width input, the experts the latent one.
        const logits = b.buildLoraMm(layer.ffn_gate_inp.?, llama.impl.llama_c.ggml_rms_norm(ctx, cur, hp.f_norm_rms_eps), null);
        b.cb(logits, "ffn_moe_logits", il);

        const latent = b.buildLoraMm(layer.ffn_latent_down.?, cur, null);
        b.cb(latent, "ffn_latent_in", il);

        cur = b.buildMoeFfn(latent, .{
            .gate_inp = null,
            .up_exps = layer.ffn_up_exps,
            .gate_exps = layer.ffn_gate_exps,
            .down_exps = layer.ffn_down_exps.?,
            .exp_probs_b = layer.ffn_exp_probs_b,
            .n_expert = b.n_expert,
            .n_expert_used = b.n_expert_used,
            .type_op = .silu,
            .norm_w = hp.expert_weights_norm,
            .w_scale = hp.expert_weights_scale,
            .gating_op = @fromBackingInt(@intCast(hp.expert_gating_func)),
            .probs_in = logits,
        }, il);
        b.cb(cur, "ffn_moe_out", il);

        cur = b.buildLoraMm(layer.ffn_latent_up.?, cur, null);
        b.cb(cur, "ffn_out", il);
        return cur;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
