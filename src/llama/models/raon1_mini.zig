//! Raon-1 mini: a hybrid of Raon delta attention (RDA, a gated delta rule
//! whose write gate differs from its erase gate) and absorbed, NoPE MLA,
//! under manifold hyper-connections whose combination is a doubly
//! stochastic matrix in Helmert coordinates, with SiTU feed-forwards and a
//! SiTU MoE.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/raon1-mini.cpp` at v1.1.0
//! (`171527522`): `llama_model_raon1_mini`'s `load_arch_hparams`,
//! `load_arch_tensors` and `build_arch_graph`, and its `graph` with
//! `build_rda_gate`, `build_rda_layer`, `build_hc_pre`, `build_hc_post`,
//! `build_mla_layer` and `build_situ_ffn`. Also from
//! `llama.cpp/src/models/models.h`: its declaration and
//! `graph_nodes_per_tensor`.
//!
//! The graph derives from `llm_build_delta_net_base`, whose members are
//! `delta_net.zig`'s functions over the builder.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

const src = "models/raon1-mini.cpp";

// Mirrors the declaration of `llama_model_raon1_mini` (src/models/models.h:3375 @171527522).

/// Ports `llama_model_raon1_mini`'s `graph_nodes_per_tensor`
/// (src/models/models.h:3379 @171527522).
///
/// Parameters:
/// - `model`: unused.
///
/// Return: 64.
pub fn graphNodesPerTensor(model: *const llama.model.Model) u32 {
    _ = model;
    return 64;
}

/// Ports `llama_model_raon1_mini`'s `load_arch_hparams` (models/raon1-mini.cpp:7 @171527522).
///
/// Parameters:
/// - `self`: the model whose hyperparameters are read.
/// - `ml`: the loader, borrowed for the call.
/// - `exc`: where a throw is recorded.
///
/// Return: nothing, or `error.Thrown` on a missing key or invalid values.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;
    hp.n_embd_head_k_mla_impl = (try meta.getKey(u32, .attention_key_length_mla, true, exc)).?;
    hp.n_embd_head_v_mla_impl = (try meta.getKey(u32, .attention_value_length_mla, true, exc)).?;
    hp.n_lora_q = (try meta.getKey(u32, .attention_q_lora_rank, true, exc)).?;
    hp.n_lora_kv = (try meta.getKey(u32, .attention_kv_lora_rank, true, exc)).?;
    hp.ssm_d_conv = (try meta.getKey(u32, .ssm_conv_kernel, true, exc)).?;
    hp.n_embd_head_kda = (try meta.getKey(u32, .kda_head_dim, true, exc)).?;
    if (try meta.getKey(f32, .kda_gate_lower_bound, false, exc)) |v| hp.kda_gate_lower_bound = v;

    var n_rda: u32 = 0;
    var i: u32 = 0;
    while (i < hp.nLayer()) : (i += 1) {
        hp.is_recr_impl[i] = @intFromBool(hp.nHeadKv(i) == 0);
        n_rda +%= hp.is_recr_impl[i];
        if (hp.is_recr_impl[i] == 0 and hp.nHeadKv(i) != 1) {
            return exc.throw(.runtime_error, "Raon-1 mini MLA layers must have one KV head, layer {d} has {d}", .{ i, hp.nHeadKv(i) });
        }
    }
    // The hybrid memory needs both kinds: RDA layers (head_count_kv 0) and
    // MLA layers (head_count_kv 1).
    if (n_rda == 0 or n_rda == hp.nLayer()) {
        return exc.throw(.runtime_error, "Raon-1 mini needs both RDA and MLA layers, got {d} RDA of {d} layers", .{ n_rda, hp.nLayer() });
    }

    _ = try meta.getKeyOrArr(u32, .expert_feed_forward_length, &hp.n_ff_exp_arr, hp.n_layer_all, true, exc);
    hp.n_expert_shared = (try meta.getKey(u32, .expert_shared_count, true, exc)).?;
    hp.n_layer_dense_lead = (try meta.getKey(u32, .leading_dense_block_count, true, exc)).?;
    hp.expert_weights_scale = (try meta.getKey(f32, .expert_weights_scale, true, exc)).?;
    hp.expert_weights_norm = (try meta.getKey(bool, .expert_weights_norm, true, exc)).?;
    hp.expert_gating_func = (try meta.getKey(u32, .expert_gating_func, true, exc)).?;

    hp.f_norm_rms_eps_latent = (try meta.getKey(f32, .attention_latent_norm_rms_eps, true, exc)).?;
    hp.ssm_dt_rank = (try meta.getKey(u32, .ssm_time_step_rank, true, exc)).?;
    hp.dsv4_hc_mult = (try meta.getKey(u32, .hyper_connection_count, true, exc)).?;
    hp.dsv4_hc_eps = (try meta.getKey(f32, .hyper_connection_epsilon, true, exc)).?;
    hp.hc_magnitude = (try meta.getKey(f32, .hyper_connection_magnitude, true, exc)).?;
    hp.situ_beta = (try meta.getKey(f32, .activation_situ_beta, true, exc)).?;
    hp.situ_linear_beta = (try meta.getKey(f32, .activation_situ_linear_beta, true, exc)).?;

    // The Raon router normalizes selected scores by sum(scores) + 1e-20.
    hp.expert_weights_norm_eps = 1e-20;

    // The `require` lambda: each failed check throws "invalid Raon-1 mini
    // hyperparameters: " and what failed. Accepted ranges; only 2-4 mHC
    // streams and a conv width of 4 have been run (the released model uses
    // 4 streams).
    const pre = "invalid Raon-1 mini hyperparameters: ";
    if (!(hp.dsv4_hc_mult >= 2 and hp.dsv4_hc_mult <= 8)) return exc.throw(.runtime_error, pre ++ "hyper_connection.count {d} is not in [2, 8]", .{hp.dsv4_hc_mult});
    if (!(hp.ssm_d_conv == 4)) return exc.throw(.runtime_error, pre ++ "ssm.conv_kernel {d} is not 4", .{hp.ssm_d_conv});
    if (!(hp.ssm_dt_rank > 0)) return exc.throw(.runtime_error, pre ++ "ssm.time_step_rank is 0", .{});
    if (!(hp.n_lora_q > 0 and hp.n_lora_kv > 0)) return exc.throw(.runtime_error, pre ++ "q_lora_rank or kv_lora_rank is 0", .{});
    // The absorbed MLA attends over the latent: V is the kv_lora_rank-wide
    // latent.
    if (!(hp.n_embd_head_v_full == hp.n_lora_kv)) return exc.throw(.runtime_error, pre ++ "the MLA value length {d} is not kv_lora_rank {d}", .{ hp.n_embd_head_v_full, hp.n_lora_kv });
    if (!(hp.nEmbdHeadKMla() > hp.nRot(0))) return exc.throw(.runtime_error, pre ++ "the MLA key length {d} is not larger than the RoPE dimension {d}", .{ hp.nEmbdHeadKMla(), hp.nRot(0) });
    if (!(hp.f_norm_rms_eps_latent > 0 and hp.dsv4_hc_eps > 0)) return exc.throw(.runtime_error, pre ++ "a normalization epsilon is not positive", .{});
    if (!(hp.hc_magnitude > 0)) return exc.throw(.runtime_error, pre ++ "hyper_connection.magnitude is not positive", .{});
    if (!(hp.situ_beta > 0 and hp.situ_linear_beta > 0)) return exc.throw(.runtime_error, pre ++ "a SiTU beta is not positive", .{});
    if (!(hp.n_layer_dense_lead <= hp.nLayer())) return exc.throw(.runtime_error, pre ++ "leading_dense_block_count {d} is larger than block_count {d}", .{ hp.n_layer_dense_lead, hp.nLayer() });
    const head_dim = hp.n_embd_head_kda;
    if (!(head_dim == 16 or head_dim == 32 or head_dim == 64 or head_dim == 128)) return exc.throw(.runtime_error, pre ++ "RDA head dimension {d} is not 16, 32, 64 or 128", .{head_dim});

    self.type = switch (hp.nLayer()) {
        25 => .@"29b_a4b",
        else => .unknown,
    };
}

/// Ports `llama_model_raon1_mini`'s `load_arch_tensors` (models/raon1-mini.cpp:75 @171527522).
///
/// Parameters:
/// - `self`: the model whose tensors are created.
/// - `exc`: where a throw is recorded.
///
/// Return: nothing, or `error.Thrown` on a missing or misshapen tensor.
pub fn loadArchTensors(self: *llama.model.Model, _: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;
    const n_embd = l.n_embd;
    const n_head = l.n_head;
    const n_expert = l.n_expert;

    const hc: i64 = hp.dsv4_hc_mult;
    // Selector width per mHC site: pre (hc) + post (hc) + combination
    // ((hc-1)^2, Helmert coordinates).
    const hc_mix_dim = 2 * hc + (hc - 1) * (hc - 1);

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ n_embd, l.n_vocab }, 0, exc);

    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{n_embd}, 0, exc);
    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ n_embd, l.n_vocab }, 0, exc);

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);

        layer.hc_attn_fn = try self.createTensor(.{ .tensor = .hc_attn_fn, .suffix = "weight", .bid = i }, &.{ hc * n_embd, hc_mix_dim }, 0, exc);
        layer.hc_attn_base = try self.createTensor(.{ .tensor = .hc_attn_base, .suffix = "weight", .bid = i }, &.{hc_mix_dim}, 0, exc);
        // Scale: alpha_pre, alpha_post, alpha_z, eta.
        layer.hc_attn_scale = try self.createTensor(.{ .tensor = .hc_attn_scale, .suffix = "weight", .bid = i }, &.{4}, 0, exc);
        layer.hc_ffn_fn = try self.createTensor(.{ .tensor = .hc_ffn_fn, .suffix = "weight", .bid = i }, &.{ hc * n_embd, hc_mix_dim }, 0, exc);
        layer.hc_ffn_base = try self.createTensor(.{ .tensor = .hc_ffn_base, .suffix = "weight", .bid = i }, &.{hc_mix_dim}, 0, exc);
        layer.hc_ffn_scale = try self.createTensor(.{ .tensor = .hc_ffn_scale, .suffix = "weight", .bid = i }, &.{4}, 0, exc);

        const head_dim: i64 = hp.n_embd_head_kda;
        const d_conv: i64 = hp.ssm_d_conv;
        const d_inner = head_dim * n_head;

        if (hp.isRecr(@intCast(i))) {
            layer.ssm_q_conv = try self.createTensor(.{ .tensor = .ssm_conv1d_q, .suffix = "weight", .bid = i }, &.{ d_conv, 1, d_inner, 1 }, 0, exc);
            layer.ssm_k_conv = try self.createTensor(.{ .tensor = .ssm_conv1d_k, .suffix = "weight", .bid = i }, &.{ d_conv, 1, d_inner, 1 }, 0, exc);
            layer.ssm_v_conv = try self.createTensor(.{ .tensor = .ssm_conv1d_v, .suffix = "weight", .bid = i }, &.{ d_conv, 1, d_inner, 1 }, 0, exc);

            try self.createTensorQkv(layer, i, n_embd, d_inner, d_inner, d_inner, 0, exc);

            layer.ssm_f_a = try self.createTensor(.{ .tensor = .ssm_f_a, .suffix = "weight", .bid = i }, &.{ n_embd, hp.ssm_dt_rank }, 0, exc);
            layer.ssm_f_b = try self.createTensor(.{ .tensor = .ssm_f_b, .suffix = "weight", .bid = i }, &.{ hp.ssm_dt_rank, d_inner }, 0, exc);
            layer.ssm_beta = try self.createTensor(.{ .tensor = .ssm_beta, .suffix = "weight", .bid = i }, &.{ n_embd, n_head }, 0, exc);
            layer.ssm_rda = try self.createTensor(.{ .tensor = .ssm_rda, .suffix = "weight", .bid = i }, &.{ n_embd, n_head }, 0, exc);

            layer.ssm_a = try self.createTensor(.{ .tensor = .ssm_a_noscan, .bid = i }, &.{n_head}, 0, exc);
            layer.ssm_dt_b = try self.createTensor(.{ .tensor = .ssm_dt, .suffix = "bias", .bid = i }, &.{d_inner}, 0, exc);

            layer.ssm_g = try self.createTensor(.{ .tensor = .ssm_g, .suffix = "weight", .bid = i }, &.{ n_embd, d_inner }, 0, exc);
            layer.ssm_o_norm = try self.createTensor(.{ .tensor = .ssm_norm, .suffix = "weight", .bid = i }, &.{head_dim}, 0, exc);
            layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ d_inner, n_embd }, 0, exc);
        } else {
            const q_lora_rank: i64 = hp.n_lora_q;
            const kv_lora_rank: i64 = hp.n_lora_kv;
            const n_embd_head_k: i64 = hp.nEmbdHeadKMla();
            const n_embd_head_v: i64 = hp.nEmbdHeadVMla();
            const qk_rope_head_dim: i64 = hp.nRot(0);
            const qk_nope_head_dim = n_embd_head_k - qk_rope_head_dim;

            layer.attn_q_a_norm = try self.createTensor(.{ .tensor = .attn_q_a_norm, .suffix = "weight", .bid = i }, &.{q_lora_rank}, 0, exc);
            layer.attn_kv_a_norm = try self.createTensor(.{ .tensor = .attn_kv_a_norm, .suffix = "weight", .bid = i }, &.{kv_lora_rank}, 0, exc);
            layer.wq_a = try self.createTensor(.{ .tensor = .attn_q_a, .suffix = "weight", .bid = i }, &.{ n_embd, q_lora_rank }, 0, exc);
            layer.wq_b = try self.createTensor(.{ .tensor = .attn_q_b, .suffix = "weight", .bid = i }, &.{ q_lora_rank, n_head * n_embd_head_k }, 0, exc);
            layer.wkv_a_mqa = try self.createTensor(.{ .tensor = .attn_kv_a_mqa, .suffix = "weight", .bid = i }, &.{ n_embd, kv_lora_rank + qk_rope_head_dim }, 0, exc);
            layer.wk_b = try self.createTensor(.{ .tensor = .attn_k_b, .suffix = "weight", .bid = i }, &.{ qk_nope_head_dim, kv_lora_rank, n_head }, 0, exc);
            layer.wv_b = try self.createTensor(.{ .tensor = .attn_v_b, .suffix = "weight", .bid = i }, &.{ kv_lora_rank, n_embd_head_v, n_head }, 0, exc);
            layer.wqkv_gate = try self.createTensor(.{ .tensor = .attn_gate, .suffix = "weight", .bid = i }, &.{ n_embd, n_head * n_embd_head_v }, 0, exc);

            layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ n_head * n_embd_head_v, n_embd }, 0, exc);
        }

        if (i < @as(i32, @intCast(hp.n_layer_dense_lead))) {
            layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = i }, &.{ n_embd, l.n_ff }, 0, exc);
            layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, n_embd }, 0, exc);
            layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ n_embd, l.n_ff }, 0, exc);
        } else {
            const n_ff_exp: i64 = hp.nFfExp(0);

            layer.ffn_gate_inp = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "weight", .bid = i }, &.{ n_embd, n_expert }, 0, exc);
            layer.ffn_exp_probs_b = try self.createTensor(.{ .tensor = .ffn_exp_probs_b, .suffix = "bias", .bid = i }, &.{n_expert}, 0, exc);

            layer.ffn_gate_exps = try self.createTensor(.{ .tensor = .ffn_gate_exps, .suffix = "weight", .bid = i }, &.{ n_embd, n_ff_exp, n_expert }, 0, exc);
            layer.ffn_down_exps = try self.createTensor(.{ .tensor = .ffn_down_exps, .suffix = "weight", .bid = i }, &.{ n_ff_exp, n_embd, n_expert }, 0, exc);
            layer.ffn_up_exps = try self.createTensor(.{ .tensor = .ffn_up_exps, .suffix = "weight", .bid = i }, &.{ n_embd, n_ff_exp, n_expert }, 0, exc);

            if (hp.n_expert_shared > 0) {
                const n_ff_shexp = n_ff_exp * hp.n_expert_shared;
                layer.ffn_gate_shexp = try self.createTensor(.{ .tensor = .ffn_gate_shexp, .suffix = "weight", .bid = i }, &.{ n_embd, n_ff_shexp }, 0, exc);
                layer.ffn_down_shexp = try self.createTensor(.{ .tensor = .ffn_down_shexp, .suffix = "weight", .bid = i }, &.{ n_ff_shexp, n_embd }, 0, exc);
                layer.ffn_up_shexp = try self.createTensor(.{ .tensor = .ffn_up_shexp, .suffix = "weight", .bid = i }, &.{ n_embd, n_ff_shexp }, 0, exc);
            }
        }
    }
}

/// Ports `llama_model_raon1_mini`'s `build_arch_graph` (models/raon1-mini.cpp:167 @171527522).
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

/// `llama_model_raon1_mini`'s `graph`: the builder and the constant
/// matrices the hyper-connection mix reads.
const Graph = struct {
    model: *const llama.model.Model,
    b: *const llama.graph.Builder,
    /// The Helmert basis, `[hc - 1, hc]`.
    helmert: ?*llama.impl.llama_c.ggml_tensor = null,
    /// The `hc` by `hc` identity.
    identity: ?*llama.impl.llama_c.ggml_tensor = null,
    /// The chart base, `identity/2 + 1/(2 hc)`.
    chart_base: ?*llama.impl.llama_c.ggml_tensor = null,

    /// Ports `llama_model_raon1_mini::graph`'s `build_rda_gate`
    /// (models/raon1-mini.cpp:173 @171527522): the decay gate from
    /// `x = f_b(f_a(cur)) + dt_bias`, `ssm_a` holding -exp(A_log); with
    /// gate_lower_bound g = lower_bound * sigmoid(exp(A_log) * x), else
    /// g = -softplus(exp(A_log) * x).
    fn buildRdaGate(self: *const Graph, x_: *llama.impl.llama_c.ggml_tensor, ssm_a: ?*llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const head_dim: i64 = hp.n_embd_head_kda;

        const A = llama.impl.llama_c.ggml_reshape_3d(ctx, ssm_a, 1, b.n_head, 1);

        var x: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, x_, head_dim, b.n_head, b.n_tokens);
        x = llama.impl.llama_c.ggml_mul(ctx, x, A);

        // gate_lower_bound is not a clamp - when set, it swaps the decay
        // gate activation.
        if (hp.kda_gate_lower_bound > -std.math.inf(f32)) {
            x = llama.impl.llama_c.ggml_sigmoid(ctx, llama.impl.llama_c.ggml_scale(ctx, x, -1.0));
            return llama.impl.llama_c.ggml_scale(ctx, x, hp.kda_gate_lower_bound);
        }

        return llama.impl.llama_c.ggml_neg(ctx, llama.impl.llama_c.ggml_softplus(ctx, llama.impl.llama_c.ggml_neg(ctx, x)));
    }

    /// Ports `llama_model_raon1_mini::graph`'s `build_rda_layer`
    /// (models/raon1-mini.cpp:191 @171527522): Raon delta attention, a gated
    /// delta-rule layer whose write gate differs from its erase gate.
    fn buildRdaLayer(self: *const Graph, cur_: *llama.impl.llama_c.ggml_tensor, layer: *const llama.model.Layer, inp_rs: *llama.graph.InpRs, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const n_head = b.n_head;
        const n_tokens = b.n_tokens;
        const head_dim: i64 = hp.n_embd_head_kda;
        const d_conv: i64 = hp.ssm_d_conv;
        const d_inner = head_dim * n_head;
        const n_seq_tokens: i64 = b.ubatch.n_seq_tokens;
        const n_seqs: i64 = b.ubatch.n_seqs;
        var cur = cur_;

        const conv_states_all = inp_rs.mctx.getRL(il);
        const conv_states_seq = b.buildRs(inp_rs, conv_states_all, @intCast(conv_states_all.ne[0]), @intCast(n_seqs), null);

        var Qcur = llama.models.delta_net.buildKdaConv1d(b, inp_rs, conv_states_all, conv_states_seq, 0, b.buildLoraMm(layer.wq.?, cur, null), layer.ssm_q_conv.?, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        var Kcur = llama.models.delta_net.buildKdaConv1d(b, inp_rs, conv_states_all, conv_states_seq, 1, b.buildLoraMm(layer.wk.?, cur, null), layer.ssm_k_conv.?, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        var Vcur = llama.models.delta_net.buildKdaConv1d(b, inp_rs, conv_states_all, conv_states_seq, 2, b.buildLoraMm(layer.wv.?, cur, null), layer.ssm_v_conv.?, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        b.cb(Qcur, "rda_q_conv", il);
        b.cb(Kcur, "rda_k_conv", il);
        b.cb(Vcur, "rda_v_conv", il);

        const f_a = b.buildLoraMm(layer.ssm_f_a.?, cur, null);
        var g1 = b.buildLoraMm(layer.ssm_f_b.?, f_a, null);
        g1 = llama.impl.llama_c.ggml_add(ctx, g1, layer.ssm_dt_b);
        g1 = self.buildRdaGate(g1, layer.ssm_a);
        b.cb(g1, "rda_g1", il);

        g1 = llama.impl.llama_c.ggml_reshape_4d(ctx, g1, head_dim, n_head, n_seq_tokens, n_seqs);

        // Erase gate sigmoid(beta), write gate sigmoid(beta + delta); the
        // write/erase ratio is folded into V.
        var beta = b.buildLoraMm(layer.ssm_beta.?, cur, null);
        beta = llama.impl.llama_c.ggml_reshape_4d(ctx, beta, 1, n_head, n_seq_tokens, n_seqs);
        var delta = b.buildLoraMm(layer.ssm_rda.?, cur, null);
        delta = llama.impl.llama_c.ggml_reshape_4d(ctx, delta, 1, n_head, n_seq_tokens, n_seqs);
        const erase = llama.impl.llama_c.ggml_softplus(ctx, llama.impl.llama_c.ggml_neg(ctx, beta));
        const write = llama.impl.llama_c.ggml_softplus(ctx, llama.impl.llama_c.ggml_neg(ctx, llama.impl.llama_c.ggml_add(ctx, beta, delta)));
        Vcur = llama.impl.llama_c.ggml_mul(ctx, Vcur, llama.impl.llama_c.ggml_exp(ctx, llama.impl.llama_c.ggml_sub(ctx, erase, write)));
        b.cb(Vcur, "rda_v_scaled", il);
        beta = llama.impl.llama_c.ggml_sigmoid(ctx, beta);
        b.cb(beta, "rda_beta", il);

        // Same as HF F.normalize(eps=1e-6): x / max(||x||, eps).
        const eps_norm: f32 = 1e-6;
        Qcur = llama.impl.llama_c.ggml_l2_norm(ctx, Qcur, eps_norm);
        Kcur = llama.impl.llama_c.ggml_l2_norm(ctx, Kcur, eps_norm);

        var g2 = b.buildLoraMm(layer.ssm_g.?, cur, null);

        // The scan and the state update.
        const ssm_states_all = inp_rs.mctx.getSL(il);
        var state = b.buildRs(inp_rs, ssm_states_all, @intCast(hp.nEmbdS()), @intCast(n_seqs), null);
        state = llama.impl.llama_c.ggml_reshape_4d(ctx, state, head_dim, head_dim, n_head, n_seqs);

        var output = llama.models.delta_net.buildRecurrentAttn(b, inp_rs, ssm_states_all, Qcur, Kcur, Vcur, g1, beta, state, il);
        output = llama.impl.llama_c.ggml_cont(ctx, output);
        b.cb(output, "rda_scan_out", il);

        // The output gate, then RMSNorm(o) * sigmoid(g2).
        g2 = llama.impl.llama_c.ggml_reshape_3d(ctx, g2, head_dim, n_head, n_tokens);

        const o = llama.impl.llama_c.ggml_reshape_3d(ctx, output, head_dim, n_head, n_tokens);
        const normed = b.buildNorm(o, layer.ssm_o_norm, null, .rms, il);
        b.cb(g2, "rda_g2", il);
        b.cb(normed, "rda_normed", il);
        var gated = llama.impl.llama_c.ggml_mul(ctx, normed, llama.impl.llama_c.ggml_sigmoid(ctx, g2));

        gated = llama.impl.llama_c.ggml_cont_2d(ctx, gated, d_inner, n_tokens);
        cur = b.buildLoraMm(layer.wo.?, gated, null);
        b.cb(cur, "rda_out", il);

        return cur;
    }

    /// What `build_hc_pre` returns: the collapsed input, and the post and
    /// combination weights `build_hc_post` takes.
    const HcPre = struct {
        cur: *llama.impl.llama_c.ggml_tensor,
        post: *llama.impl.llama_c.ggml_tensor,
        comb: *llama.impl.llama_c.ggml_tensor,
    };

    /// The `affine` lambda of `build_hc_pre`: `width` mixes from `offset`,
    /// times scale `si`, plus the base.
    fn affine(ctx: *llama.impl.llama_c.ggml_context, mixes: *llama.impl.llama_c.ggml_tensor, scale: *llama.impl.llama_c.ggml_tensor, base: *llama.impl.llama_c.ggml_tensor, nt: i64, offset: i64, width: i64, si: i64) *llama.impl.llama_c.ggml_tensor {
        const z = llama.impl.llama_c.ggml_view_2d(ctx, mixes, width, nt, mixes.nb[1], @as(usize, @intCast(offset)) * mixes.nb[0]);
        const a = llama.impl.llama_c.ggml_view_1d(ctx, scale, 1, @as(usize, @intCast(si)) * scale.nb[0]);
        const bb = llama.impl.llama_c.ggml_view_1d(ctx, base, width, @as(usize, @intCast(offset)) * base.nb[0]);
        return llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul(ctx, z, a), bb);
    }

    /// Ports `llama_model_raon1_mini::graph`'s `build_hc_pre`
    /// (models/raon1-mini.cpp:264 @171527522): the pre, post and combination
    /// weights of one mHC site, and the streams collapsed by the pre
    /// weights.
    fn buildHcPre(self: *const Graph, x: *llama.impl.llama_c.ggml_tensor, fn_: ?*llama.impl.llama_c.ggml_tensor, scale_: ?*llama.impl.llama_c.ggml_tensor, base_: ?*llama.impl.llama_c.ggml_tensor, il: c_int) HcPre {
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const n_embd = b.n_embd;
        const scale = scale_.?;
        const base = base_.?;
        const hc: i64 = hp.dsv4_hc_mult;
        const nm = hc - 1;
        const nt = x.ne[2];
        const flat = llama.impl.llama_c.ggml_reshape_2d(ctx, x, n_embd * hc, nt);
        const rms = llama.impl.llama_c.ggml_sqrt(ctx, llama.impl.llama_c.ggml_scale_bias(ctx, llama.impl.llama_c.ggml_mean(ctx, llama.impl.llama_c.ggml_sqr(ctx, flat)), 1.0, hp.dsv4_hc_eps));
        const mixes: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_div(ctx, b.buildLoraMm(fn_.?, flat, null), rms);
        b.cb(mixes, "hc_mixes", il);

        const pre: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_sigmoid(ctx, affine(ctx, mixes, scale, base, nt, 0, hc, 0));
        const post: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_sigmoid(ctx, affine(ctx, mixes, scale, base, nt, hc, hc, 1)), hp.hc_magnitude);
        // Combination: z ((hc-1)^2 Helmert coordinates) -> e = H z H^T,
        // rho = 1 + max(0, max(-e / chart_base)), phi = chart_base + e / rho
        // (doubly stochastic), comb = I + sigmoid(eta) * (phi - I).
        const z = llama.impl.llama_c.ggml_cont_3d(ctx, affine(ctx, mixes, scale, base, nt, 2 * hc, nm * nm, 2), nm, nm, nt);
        var e = llama.impl.llama_c.ggml_mul_mat(ctx, self.helmert, z);
        e = llama.impl.llama_c.ggml_mul_mat(ctx, self.helmert, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_transpose(ctx, e)));
        var ratio = llama.impl.llama_c.ggml_neg(ctx, llama.impl.llama_c.ggml_div(ctx, e, self.chart_base));
        ratio = llama.impl.llama_c.ggml_reshape_2d(ctx, ratio, hc * hc, nt);
        var rho = llama.impl.llama_c.ggml_pool_1d(ctx, ratio, llama.impl.llama_c.GGML_OP_POOL_MAX, @intCast(hc * hc), @intCast(hc * hc), 0);
        rho = llama.impl.llama_c.ggml_scale_bias(ctx, llama.impl.llama_c.ggml_clamp(ctx, rho, 0.0, std.math.inf(f32)), 1.0, 1.0);
        rho = llama.impl.llama_c.ggml_reshape_3d(ctx, rho, 1, 1, nt);
        const phi = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_div(ctx, e, rho), self.chart_base);
        const gamma = llama.impl.llama_c.ggml_sigmoid(ctx, llama.impl.llama_c.ggml_view_1d(ctx, scale, 1, 3 * scale.nb[0]));
        const comb: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_sub(ctx, phi, self.identity), gamma), self.identity);
        b.cb(comb, "hc_comb", il);
        b.cb(pre, "hc_pre", il);
        b.cb(post, "hc_post", il);

        if (b.cparams.fused_dsv4_hc_pre) {
            const result: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_dsv4_hc_pre(ctx, x, pre);
            b.res.addFusedNode(.{ .op = .dsv4_hc_pre, .tensor = result, .il = il });
            return .{ .cur = result, .post = post, .comb = comb };
        }

        var result: ?*llama.impl.llama_c.ggml_tensor = null;
        var i: i64 = 0;
        while (i < hc) : (i += 1) {
            const xi = llama.impl.llama_c.ggml_view_2d(ctx, x, n_embd, nt, x.nb[2], @as(usize, @intCast(i)) * x.nb[1]);
            const wi = llama.impl.llama_c.ggml_view_2d(ctx, pre, 1, nt, pre.nb[1], @as(usize, @intCast(i)) * pre.nb[0]);
            const term = llama.impl.llama_c.ggml_mul(ctx, xi, wi);
            result = if (result) |r| llama.impl.llama_c.ggml_add(ctx, r, term) else term;
        }
        return .{ .cur = result.?, .post = post, .comb = comb };
    }

    /// Ports `llama_model_raon1_mini::graph`'s `build_hc_post`
    /// (models/raon1-mini.cpp:316 @171527522): each stream recombined from
    /// the others by `comb`, plus the branch output weighted by `post`.
    fn buildHcPost(self: *const Graph, x: *llama.impl.llama_c.ggml_tensor, branch: *llama.impl.llama_c.ggml_tensor, post: *llama.impl.llama_c.ggml_tensor, comb: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const n_embd = b.n_embd;

        if (b.cparams.fused_dsv4_hc_post) {
            const result: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_dsv4_hc_post(ctx, branch, x, post, comb);
            b.res.addFusedNode(.{ .op = .dsv4_hc_post, .tensor = result, .il = il });
            return result;
        }

        const hc: i64 = b.hparams.dsv4_hc_mult;
        const nt = x.ne[2];
        var result: ?*llama.impl.llama_c.ggml_tensor = null;
        var dst: i64 = 0;
        while (dst < hc) : (dst += 1) {
            var sum: ?*llama.impl.llama_c.ggml_tensor = null;
            var s: i64 = 0;
            while (s < hc) : (s += 1) {
                const xi = llama.impl.llama_c.ggml_view_2d(ctx, x, n_embd, nt, x.nb[2], @as(usize, @intCast(s)) * x.nb[1]);
                const wi = llama.impl.llama_c.ggml_view_2d(ctx, comb, 1, nt, comb.nb[2], @as(usize, @intCast(dst)) * comb.nb[0] + @as(usize, @intCast(s)) * comb.nb[1]);
                const term = llama.impl.llama_c.ggml_mul(ctx, xi, wi);
                sum = if (sum) |su| llama.impl.llama_c.ggml_add(ctx, su, term) else term;
            }
            const wi = llama.impl.llama_c.ggml_view_2d(ctx, post, 1, nt, post.nb[1], @as(usize, @intCast(dst)) * post.nb[0]);
            var sm: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, sum, llama.impl.llama_c.ggml_mul(ctx, branch, wi));
            sm = llama.impl.llama_c.ggml_reshape_3d(ctx, sm, n_embd, 1, nt);
            result = if (result) |r| llama.impl.llama_c.ggml_concat(ctx, r, sm, 1) else sm;
        }
        return result.?;
    }

    /// Ports `llama_model_raon1_mini::graph`'s `build_mla_layer`
    /// (models/raon1-mini.cpp:343 @171527522): absorbed MLA over the
    /// latent, NoPE, with a sigmoid output gate.
    fn buildMlaLayer(self: *const Graph, cur: *llama.impl.llama_c.ggml_tensor, layer: *const llama.model.Layer, inp_attn_k: *llama.graph.InpAttnK, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const n_head = b.n_head;
        const n_tokens = b.n_tokens;
        const nr: i64 = hp.nRot(0);
        const nk: i64 = hp.nEmbdHeadKMla();
        const nn = nk - nr;
        const rank: i64 = hp.n_lora_kv;
        // Raon defines a separate RMSNorm epsilon for its Q and KV latent
        // projections.
        const eps = hp.f_norm_rms_eps_latent;
        var q = b.buildLoraMm(layer.wq_a.?, cur, null);
        q = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, q, eps), layer.attn_q_a_norm);
        b.cb(q, "mla_q_norm", il);
        q = b.buildLoraMm(layer.wq_b.?, q, null);
        const kv = b.buildLoraMm(layer.wkv_a_mqa.?, cur, null);
        var latent: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, kv, rank, n_tokens, kv.nb[1], 0);
        latent = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, latent, eps), layer.attn_kv_a_norm);
        b.cb(latent, "mla_kv_norm", il);
        // NoPE: the "rope" dims of q and k are concatenated as they are,
        // without rotation.
        const extra = llama.impl.llama_c.ggml_view_3d(ctx, kv, nr, 1, n_tokens, kv.nb[1], kv.nb[1], @as(usize, @intCast(rank)) * kv.nb[0]);
        var q_nope: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, q, nn, n_head, n_tokens, @as(usize, @intCast(nk)) * q.nb[0], q.nb[1], 0);
        const q_extra = llama.impl.llama_c.ggml_view_3d(ctx, q, nr, n_head, n_tokens, @as(usize, @intCast(nk)) * q.nb[0], q.nb[1], @as(usize, @intCast(nn)) * q.nb[0]);
        q_nope = llama.impl.llama_c.ggml_permute(ctx, q_nope, 0, 2, 1, 3);
        q_nope = b.buildLoraMm(layer.wk_b.?, q_nope, null);
        q_nope = llama.impl.llama_c.ggml_permute(ctx, q_nope, 0, 2, 1, 3);
        q = llama.impl.llama_c.ggml_concat(ctx, q_nope, q_extra, 0);
        latent = llama.impl.llama_c.ggml_reshape_3d(ctx, latent, rank, 1, n_tokens);
        const k = llama.impl.llama_c.ggml_concat(ctx, latent, extra, 0);
        var out = b.buildAttn(inp_attn_k, null, null, null, q, k, latent, null, null, layer.wv_b, 1.0 / stdlib.libm.sqrtfInt(nk), il);
        out = llama.impl.llama_c.ggml_mul(ctx, out, llama.impl.llama_c.ggml_sigmoid(ctx, b.buildLoraMm(layer.wqkv_gate.?, cur, null)));
        b.cb(out, "mla_gated", il);
        return b.buildLoraMm(layer.wo.?, out, null);
    }

    /// Ports `llama_model_raon1_mini::graph`'s `build_situ_ffn`
    /// (models/raon1-mini.cpp:379 @171527522): the dense SiTU-GLU
    /// feed-forward of the lead layers and the shared expert,
    /// situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb);
    /// `build_ffn` has no SiTU case.
    fn buildSituFfn(self: *const Graph, cur_: *llama.impl.llama_c.ggml_tensor, up: ?*llama.impl.llama_c.ggml_tensor, gate: ?*llama.impl.llama_c.ggml_tensor, down: ?*llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const beta = b.hparams.situ_beta;
        const lb = b.hparams.situ_linear_beta;
        var cur = cur_;

        var u = b.buildLoraMm(up.?, cur, null);
        b.cb(u, "ffn_up", il);
        const g = b.buildLoraMm(gate.?, cur, null);
        b.cb(g, "ffn_gate", il);

        var act: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_tanh(ctx, llama.impl.llama_c.ggml_scale(ctx, g, 1.0 / beta)), beta);
        act = llama.impl.llama_c.ggml_mul(ctx, act, llama.impl.llama_c.ggml_sigmoid(ctx, g));
        u = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_tanh(ctx, llama.impl.llama_c.ggml_scale(ctx, u, 1.0 / lb)), lb);
        cur = llama.impl.llama_c.ggml_mul(ctx, act, u);
        b.cb(cur, "ffn_situ", il);

        cur = b.buildLoraMm(down.?, cur, null);
        b.cb(cur, "ffn_out", il);
        return cur;
    }

    /// Ports the constructor of `llama_model_raon1_mini`'s `graph`
    /// (models/raon1-mini.cpp:400 @171527522).
    fn build(self: *Graph) void {
        const model = self.model;
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const n_embd = b.n_embd;
        const n_tokens = b.n_tokens;

        const hc: i64 = hp.dsv4_hc_mult;
        const nm = hc - 1;
        self.helmert = null;
        var i: i64 = 0;
        while (i < hc) : (i += 1) {
            var row: ?*llama.impl.llama_c.ggml_tensor = null;
            var j: i64 = 0;
            while (j < nm) : (j += 1) {
                const num: f32 = if (i <= j) 1.0 else if (i == j + 1) -@as(f32, @floatFromInt(j + 1)) else 0.0;
                const v = num / stdlib.libm.sqrtfInt((j + 1) * (j + 2));
                const c = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_F32, 1), v);
                row = if (row) |r| llama.impl.llama_c.ggml_concat(ctx, r, c, 0) else c;
            }
            const row2 = llama.impl.llama_c.ggml_reshape_2d(ctx, row, nm, 1);
            self.helmert = if (self.helmert) |h| llama.impl.llama_c.ggml_concat(ctx, h, row2, 1) else row2;
        }
        self.identity = llama.impl.llama_c.ggml_diag(ctx, llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_F32, hc), 1.0));
        self.chart_base = llama.impl.llama_c.ggml_scale_bias(ctx, self.identity, 0.5, 0.5 / @as(f32, @floatFromInt(hc)));

        var inp: *llama.impl.llama_c.ggml_tensor = b.buildInpEmbd(model.tok_embd.?);
        inp = llama.impl.llama_c.ggml_reshape_3d(ctx, inp, n_embd, 1, n_tokens);
        inp = llama.impl.llama_c.ggml_repeat_4d(ctx, inp, n_embd, hc, n_tokens, 1);
        const inputs = b.buildInpMemHybridK();
        const inp_rs = inputs.getRecr();
        const inp_attn = inputs.getAttn();
        const out_ids = b.buildInpOutIds();
        llama.impl.assert(b.ubatch.n_seqs != 0 and b.ubatch.equalSeqs(), src, 424, "ubatch.n_seqs != 0 && ubatch.equal_seqs()");
        llama.impl.assert(b.ubatch.n_tokens == b.ubatch.n_seq_tokens * b.ubatch.n_seqs, src, 425, "ubatch.n_tokens == ubatch.n_seq_tokens*ubatch.n_seqs");

        var il: c_int = 0;
        while (il < b.n_layer) : (il += 1) {
            const layer = &model.layers[@intCast(il)];
            var hcp = self.buildHcPre(inp, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);
            var cur = b.buildNorm(hcp.cur, layer.attn_norm, null, .rms, il);
            b.cb(cur, "attn_norm", il);
            if (hp.isRecr(@intCast(il))) {
                cur = self.buildRdaLayer(cur, layer, inp_rs, il);
            } else {
                cur = self.buildMlaLayer(cur, layer, inp_attn, il);
            }
            inp = self.buildHcPost(inp, cur, hcp.post, hcp.comb, il);
            b.cb(inp, "hc_attn_out", il);
            hcp = self.buildHcPre(inp, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
            cur = b.buildNorm(hcp.cur, layer.ffn_norm, null, .rms, il);
            b.cb(cur, "ffn_norm", il);
            if (il < @as(c_int, @intCast(hp.n_layer_dense_lead))) {
                cur = self.buildSituFfn(cur, layer.ffn_up, layer.ffn_gate, layer.ffn_down, il);
            } else {
                var moe = b.buildMoeFfn(cur, .{
                    .gate_inp = layer.ffn_gate_inp,
                    .up_exps = layer.ffn_up_exps,
                    .gate_exps = layer.ffn_gate_exps,
                    .down_exps = layer.ffn_down_exps.?,
                    .exp_probs_b = layer.ffn_exp_probs_b,
                    .n_expert = hp.n_expert,
                    .n_expert_used = hp.nExpertUsed(0),
                    .type_op = .situ,
                    .norm_w = hp.expert_weights_norm,
                    .w_scale = hp.expert_weights_scale,
                    .gating_op = @fromBackingInt(@intCast(hp.expert_gating_func)),
                }, il);
                if (layer.ffn_gate_shexp != null) {
                    const shared = self.buildSituFfn(cur, layer.ffn_up_shexp, layer.ffn_gate_shexp, layer.ffn_down_shexp, il);
                    moe = llama.impl.llama_c.ggml_add(ctx, moe, shared);
                }
                cur = moe;
            }
            inp = self.buildHcPost(inp, cur, hcp.post, hcp.comb, il);
            inp = b.buildCvec(inp, il);
            b.cb(inp, "l_out", il);
        }
        var cur: ?*llama.impl.llama_c.ggml_tensor = null;
        i = 0;
        while (i < hc) : (i += 1) {
            const x = llama.impl.llama_c.ggml_view_2d(ctx, inp, n_embd, n_tokens, inp.nb[2], @as(usize, @intCast(i)) * inp.nb[1]);
            cur = if (cur) |c| llama.impl.llama_c.ggml_add(ctx, c, x) else x;
        }
        var out: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, cur, 1.0 / @as(f32, @floatFromInt(hc)));
        out = llama.impl.llama_c.ggml_get_rows(ctx, out, out_ids);
        out = b.buildNorm(out, model.output_norm, null, .rms, -1);
        b.cb(out, "result_norm", -1);
        b.res.t_embd = out;
        out = b.buildLoraMm(model.output.?, out, null);
        b.cb(out, "result_output", -1);
        b.res.t_logits = out;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
