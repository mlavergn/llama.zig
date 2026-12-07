//! ZAYA1: compressed convolutional attention (CCA) -- q and k run through a
//! depthwise and a grouped causal conv before attention, with a delayed
//! value head carrying the previous token -- and a one-expert MoE routed by
//! an MLP router with a recurrent router state and a skip class, under
//! learned residual scales.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/zaya1.cpp` at v1.1.0 (`171527522`):
//! `llama_model_zaya1`'s `load_arch_hparams`, `load_arch_tensors` and
//! `build_arch_graph`, `zaya1_residual_scale`, `zaya1_conv_grouped`, and its
//! `graph` with `build_cca_block` and `build_router_moe`. Also from
//! `llama.cpp/src/models/models.h`: its declaration.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

const src = "models/zaya1.cpp";

// Mirrors the declaration of `llama_model_zaya1` (src/models/models.h:2776 @171527522).

/// Ports `llama_model_zaya1`'s `load_arch_hparams` (models/zaya1.cpp:4 @171527522).
///
/// Parameters:
/// - `self`: the model whose hyperparameters are read.
/// - `ml`: the loader, borrowed for the call.
/// - `exc`: where a throw is recorded.
///
/// Return: nothing, or `error.Thrown` on a missing key or an unsupported shape.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;
    hp.ssm_d_conv = (try meta.getKey(u32, .ssm_conv_kernel, true, exc)).?;
    hp.n_router_hidden = (try meta.getKey(u32, .router_hidden_size, true, exc)).?;
    _ = try meta.getKeyOrArr(u32, .expert_feed_forward_length, &hp.n_ff_exp_arr, hp.n_layer_all, true, exc);

    if (hp.ssm_d_conv != 2) {
        return exc.throw(.runtime_error, "zaya1: only ssm.conv_kernel == 2 is supported", .{});
    }
    // The two kv heads are v_cur and v_del, and the router picks one expert.
    var il: u32 = 0;
    while (il < hp.nLayer()) : (il += 1) {
        if (hp.nHeadKv(il) != 2 or hp.nEmbdHeadV(il) != hp.nEmbdHeadK(il) or hp.nExpertUsed(il) != 1) {
            return exc.throw(.runtime_error, "zaya1: only 2 kv heads of equal k/v size and 1 used expert are supported", .{});
        }
    }

    hp.n_cca_qk = (hp.nHead(0) +% hp.nHeadKv(0)) *% hp.nEmbdHeadK(0);

    @memset(&hp.is_recr_impl, 1);

    self.type = switch (hp.nLayer()) {
        40 => .@"8b_a1b",
        else => .unknown,
    };
}

/// Ports `llama_model_zaya1`'s `load_arch_tensors` (models/zaya1.cpp:30 @171527522).
///
/// Parameters:
/// - `self`: the model whose tensors are created.
/// - `exc`: where a throw is recorded.
///
/// Return: nothing, or `error.Thrown` on a missing or misshapen tensor.
pub fn loadArchTensors(self: *llama.model.Model, _: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;
    const nr = llama.loader.tensor_not_required;
    const n_embd = l.n_embd;
    const n_head = l.n_head;
    const n_head_kv = l.n_head_kv;
    const n_expert = l.n_expert;

    const n_embd_head = l.n_embd_head_k;
    const n_group = n_head + n_head_kv;
    const n_qk: i64 = hp.n_cca_qk;
    const d_conv: i64 = hp.ssm_d_conv;
    const n_ff_exp: i64 = hp.nFfExp(0);

    const n_router: i64 = hp.n_router_hidden;

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ n_embd, l.n_vocab }, 0, exc);

    self.res_scale_in = try self.createTensor(.{ .tensor = .res_scale_in, .suffix = "weight", .bid = 0 }, &.{n_embd}, 0, exc);
    self.res_scale_in_b = try self.createTensor(.{ .tensor = .res_scale_in, .suffix = "bias", .bid = 0 }, &.{n_embd}, 0, exc);

    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{n_embd}, 0, exc);
    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ n_embd, l.n_vocab }, nr, exc);
    if (self.output == null) {
        self.output = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ n_embd, l.n_vocab }, llama.loader.tensor_duplicated, exc);
    }

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];
        const z = &layer.zaya1;

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);

        // The two value heads are v_cur and v_del.
        try self.createTensorQkv(layer, i, n_embd, n_embd_head * n_head, n_embd_head * n_head_kv, l.n_embd_v_gqa, 0, exc);

        layer.ssm_conv1d = try self.createTensor(.{ .tensor = .ssm_conv1d, .suffix = "weight", .bid = i }, &.{ d_conv, n_qk }, 0, exc);
        layer.ssm_conv1d_b = try self.createTensor(.{ .tensor = .ssm_conv1d, .suffix = "bias", .bid = i }, &.{n_qk}, 0, exc);
        z.cca_conv_grp = try self.createTensor(.{ .tensor = .cca_conv_grp, .suffix = "weight", .bid = i }, &.{ n_embd_head, n_embd_head, n_group, d_conv }, 0, exc);
        z.cca_conv_grp_b = try self.createTensor(.{ .tensor = .cca_conv_grp, .suffix = "bias", .bid = i }, &.{n_qk}, 0, exc);
        z.cca_temp = try self.createTensor(.{ .tensor = .cca_temp, .suffix = "weight", .bid = i }, &.{n_head_kv}, 0, exc);

        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ n_embd_head * n_head, n_embd }, 0, exc);

        z.attn_res_hs = try self.createTensor(.{ .tensor = .attn_res_scale_hs, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
        layer.attn_resid_scale = try self.createTensor(.{ .tensor = .attn_resid_scale, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
        layer.attn_resid_scale_b = try self.createTensor(.{ .tensor = .attn_resid_scale, .suffix = "bias", .bid = i }, &.{n_embd}, 0, exc);

        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);

        layer.ffn_gate_inp = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "weight", .bid = i }, &.{ n_embd, n_router }, 0, exc);
        layer.ffn_gate_inp_b = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "bias", .bid = i }, &.{n_router}, 0, exc);
        z.router_eda = try self.createTensor(.{ .tensor = .router_eda, .suffix = "weight", .bid = i }, &.{n_router}, if (i == 0) nr else 0, exc);
        z.router_norm = try self.createTensor(.{ .tensor = .router_norm, .suffix = "weight", .bid = i }, &.{n_router}, 0, exc);
        z.router_fc1 = try self.createTensor(.{ .tensor = .router_fc1, .suffix = "weight", .bid = i }, &.{ n_router, n_router }, 0, exc);
        z.router_fc1_b = try self.createTensor(.{ .tensor = .router_fc1, .suffix = "bias", .bid = i }, &.{n_router}, 0, exc);
        z.router_fc2 = try self.createTensor(.{ .tensor = .router_fc2, .suffix = "weight", .bid = i }, &.{ n_router, n_router }, 0, exc);
        z.router_fc2_b = try self.createTensor(.{ .tensor = .router_fc2, .suffix = "bias", .bid = i }, &.{n_router}, 0, exc);
        // One extra class for the skip expert.
        z.router_out = try self.createTensor(.{ .tensor = .router_out, .suffix = "weight", .bid = i }, &.{ n_router, n_expert + 1 }, 0, exc);
        layer.ffn_exp_probs_b = try self.createTensor(.{ .tensor = .ffn_exp_probs_b, .suffix = "bias", .bid = i }, &.{n_expert + 1}, 0, exc);

        layer.ffn_gate_up_exps = try self.createTensor(.{ .tensor = .ffn_gate_up_exps, .suffix = "weight", .bid = i }, &.{ n_embd, 2 * n_ff_exp, n_expert }, 0, exc);
        layer.ffn_down_exps = try self.createTensor(.{ .tensor = .ffn_down_exps, .suffix = "weight", .bid = i }, &.{ n_ff_exp, n_embd, n_expert }, 0, exc);

        z.ffn_res_hs = try self.createTensor(.{ .tensor = .ffn_res_scale_hs, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
        layer.ffn_resid_scale = try self.createTensor(.{ .tensor = .ffn_resid_scale, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
        layer.ffn_resid_scale_b = try self.createTensor(.{ .tensor = .ffn_resid_scale, .suffix = "bias", .bid = i }, &.{n_embd}, 0, exc);
    }
}

/// Ports `llama_model_zaya1`'s `build_arch_graph` (models/zaya1.cpp:96 @171527522).
///
/// Parameters:
/// - `model`: the model, borrowed for the build.
/// - `b`: the graph builder.
///
/// Return: nothing; the graph is in `b`.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    buildGraph(model, b);
}

/// Ports `zaya1_residual_scale` (models/zaya1.cpp:100 @171527522):
/// `hs * s_hs + (res * s_res + b)`.
fn residualScale(ctx: *llama.impl.llama_c.ggml_context, hs: *llama.impl.llama_c.ggml_tensor, res: *llama.impl.llama_c.ggml_tensor, s_hs: ?*llama.impl.llama_c.ggml_tensor, s_res: ?*llama.impl.llama_c.ggml_tensor, b: ?*llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
    return llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul(ctx, hs, s_hs), llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul(ctx, res, s_res), b));
}

/// Ports `zaya1_conv_grouped` (models/zaya1.cpp:108 @171527522): the
/// grouped causal conv1d with kernel 2, as one mul_mat per tap broadcast
/// over the groups. `x` is `[n_embd_head * n_group, n_t + 1, n_seqs]`, `w`
/// `[n_embd_head (in), n_embd_head (out), n_group, 2]`; the result is
/// `[n_embd_head * n_group, n_t, n_seqs]` with the bias `b` added.
fn convGrouped(ctx: *llama.impl.llama_c.ggml_context, x_: *llama.impl.llama_c.ggml_tensor, w: *llama.impl.llama_c.ggml_tensor, b: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
    const n_embd_head = w.ne[0];
    const n_group = w.ne[2];
    const n_t = x_.ne[1] - 1;
    const n_seqs = x_.ne[2];
    llama.impl.assert(w.ne[3] == 2, src, 113, "w->ne[3] == 2");

    var x: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, x_, n_embd_head, n_group, n_t + 1, n_seqs);
    x = llama.impl.llama_c.ggml_permute(ctx, x, 0, 2, 1, 3);

    const x_prev = llama.impl.llama_c.ggml_view_4d(ctx, x, n_embd_head, n_t, n_group, n_seqs, x.nb[1], x.nb[2], x.nb[3], 0);
    const x_cur = llama.impl.llama_c.ggml_view_4d(ctx, x, n_embd_head, n_t, n_group, n_seqs, x.nb[1], x.nb[2], x.nb[3], x.nb[1]);

    const w_prev = llama.impl.llama_c.ggml_view_3d(ctx, w, n_embd_head, n_embd_head, n_group, w.nb[1], w.nb[2], 0);
    const w_cur = llama.impl.llama_c.ggml_view_3d(ctx, w, n_embd_head, n_embd_head, n_group, w.nb[1], w.nb[2], w.nb[3]);

    var y = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul_mat(ctx, w_prev, x_prev), llama.impl.llama_c.ggml_mul_mat(ctx, w_cur, x_cur));

    y = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_permute(ctx, y, 0, 2, 1, 3), llama.impl.llama_c.ggml_reshape_2d(ctx, b, n_embd_head, n_group));
    return llama.impl.llama_c.ggml_reshape_3d(ctx, y, n_embd_head * n_group, n_t, n_seqs);
}

/// Ports `llama_model_zaya1::graph`'s `build_cca_block`
/// (models/zaya1.cpp:130 @171527522): compressed convolutional attention,
/// with the conv history and the delayed value written back to the
/// recurrent state.
fn buildCcaBlock(b: *const llama.graph.Builder, model: *const llama.model.Model, cur: *llama.impl.llama_c.ggml_tensor, inp_pos: *llama.impl.llama_c.ggml_tensor, inp: *llama.graph.InpMemHybrid, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_head = b.n_head;
    const n_tokens = b.n_tokens;
    const uil: u32 = @intCast(il);
    const layer = &model.layers[uil];
    const z = &layer.zaya1;

    const mctx_cur = inp.getRecr().mctx;
    const kv_head: usize = mctx_cur.getHead();

    const n_seq_tokens: i64 = b.ubatch.n_seq_tokens;
    const n_seqs: i64 = b.ubatch.n_seqs;
    llama.impl.assert(n_seqs != 0, src, 140, "n_seqs != 0");
    llama.impl.assert(b.ubatch.equalSeqs(), src, 141, "ubatch.equal_seqs()");
    llama.impl.assert(b.ubatch.n_tokens == n_seq_tokens * n_seqs, src, 142, "ubatch.n_tokens == n_seq_tokens * n_seqs");

    const n_embd_head: i64 = hp.nEmbdHeadK(0);
    const n_head_kv: i64 = hp.nHeadKv(uil);
    const n_q = n_embd_head * n_head;
    const n_qk: i64 = hp.n_cca_qk;
    const n_v_half: i64 = hp.nEmbdVGqa(uil) / 2;
    const n_hist: i64 = 2 * (@as(i64, hp.ssm_d_conv) - 1);

    const qkv = b.buildQkvHeads(layer, cur, n_embd_head, n_head, n_embd_head, n_head_kv, n_embd_head, n_head_kv, il, false);
    const q_proj = qkv.q;
    const k_proj = qkv.k;
    const v_raw = qkv.v;
    const qk_raw: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, q_proj, k_proj, 0);
    b.cb(qk_raw, "cca_qk_raw", il);
    b.cb(v_raw, "cca_v_raw", il);

    const es: usize = llama.impl.llama_c.ggml_element_size(qk_raw);
    const n_rep = @divTrunc(n_head, n_head_kv);
    const neh: usize = @intCast(n_embd_head);

    const q_raw = llama.impl.llama_c.ggml_view_4d(ctx, qk_raw, n_embd_head, n_rep, n_head_kv, n_tokens, neh * es, neh * @as(usize, @intCast(n_rep)) * es, qk_raw.nb[1], 0);
    const k_raw = llama.impl.llama_c.ggml_view_4d(ctx, qk_raw, n_embd_head, 1, n_head_kv, n_tokens, neh * es, neh * es, qk_raw.nb[1], @as(usize, @intCast(n_q)) * es);
    var q_res: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_add(ctx, q_raw, k_raw), 0.5); // {n_embd_head, n_rep, n_head_kv, n_tokens}
    var k_res: ?*llama.impl.llama_c.ggml_tensor = null;
    var r: i64 = 0;
    while (r < n_rep) : (r += 1) {
        const q_r = llama.impl.llama_c.ggml_view_4d(ctx, q_res, n_embd_head, 1, n_head_kv, n_tokens, q_res.nb[1], q_res.nb[2], q_res.nb[3], @as(usize, @intCast(r)) * q_res.nb[1]);
        k_res = if (k_res) |k| llama.impl.llama_c.ggml_add(ctx, k, q_r) else q_r;
    }
    k_res = llama.impl.llama_c.ggml_scale(ctx, k_res, 1.0 / @as(f32, @floatFromInt(n_rep)));
    q_res = llama.impl.llama_c.ggml_reshape_3d(ctx, q_res, n_embd_head, n_head, n_tokens);
    k_res = llama.impl.llama_c.ggml_reshape_3d(ctx, k_res, n_embd_head, n_head_kv, n_tokens);

    // The conv state: the last n_hist raw q/k columns of each sequence.
    const conv_state = mctx_cur.getRL(il);
    var conv_rs = b.buildRs(inp.getRecr(), conv_state, @intCast(hp.nEmbdR()), @intCast(n_seqs), null);
    conv_rs = llama.impl.llama_c.ggml_reshape_3d(ctx, conv_rs, n_hist, n_qk, n_seqs);

    var qk: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, qk_raw, n_qk, n_seq_tokens, n_seqs, qk_raw.nb[1], @as(usize, @intCast(n_seq_tokens)) * qk_raw.nb[1], 0);
    qk = llama.impl.llama_c.ggml_concat(ctx, conv_rs, llama.impl.llama_c.ggml_transpose(ctx, qk), 0); // {n_hist + n_seq_tokens, n_qk, n_seqs}

    // The delayed value state: v_del of the previous token.
    const v_state = mctx_cur.getSL(il);
    const v_rs = b.buildRs(inp.getRecr(), v_state, @intCast(hp.nEmbdS()), @intCast(n_seqs), null);
    const v_del_ext: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(
        ctx,
        llama.impl.llama_c.ggml_reshape_3d(ctx, v_rs, n_v_half, 1, n_seqs),
        llama.impl.llama_c.ggml_view_3d(ctx, v_raw, n_v_half, n_seq_tokens, n_seqs, v_raw.nb[1], @as(usize, @intCast(n_seq_tokens)) * v_raw.nb[1], @as(usize, @intCast(n_v_half)) * es),
        1,
    ); // {n_v_half, n_seq_tokens + 1, n_seqs}

    {
        const conv_row = llama.impl.llama_c.ggml_row_size(conv_state.*.type, n_hist * n_qk);
        const v_row = llama.impl.llama_c.ggml_row_size(v_state.*.type, n_v_half);

        llama.impl.llama_c.ggml_build_forward_expand(b.gf, llama.impl.llama_c.ggml_cpy(
            ctx,
            llama.impl.llama_c.ggml_view_3d(ctx, qk, n_hist, n_qk, n_seqs, qk.nb[1], qk.nb[2], @as(usize, @intCast(n_seq_tokens)) * llama.impl.llama_c.ggml_element_size(qk)),
            llama.impl.llama_c.ggml_view_2d(ctx, conv_state, n_hist * n_qk, n_seqs, conv_state.nb[1], kv_head * conv_row),
        ));
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, llama.impl.llama_c.ggml_cpy(
            ctx,
            llama.impl.llama_c.ggml_view_2d(ctx, v_del_ext, n_v_half, n_seqs, v_del_ext.nb[2], @as(usize, @intCast(n_seq_tokens)) * v_del_ext.nb[1]),
            llama.impl.llama_c.ggml_view_2d(ctx, v_state, n_v_half, n_seqs, v_state.nb[1], kv_head * v_row),
        ));
    }

    // The depthwise conv, then the grouped conv.
    var qk_conv: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_ssm_conv(ctx, qk, layer.ssm_conv1d); // {n_qk, n_seq_tokens + 1, n_seqs}
    qk_conv = llama.impl.llama_c.ggml_add(ctx, qk_conv, layer.ssm_conv1d_b);
    qk_conv = convGrouped(ctx, qk_conv, z.cca_conv_grp.?, z.cca_conv_grp_b.?); // {n_qk, n_seq_tokens, n_seqs}
    qk_conv = llama.impl.llama_c.ggml_reshape_2d(ctx, qk_conv, n_qk, n_tokens);
    b.cb(qk_conv, "cca_qk_conv", il);

    var Qcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, qk_conv, n_embd_head, n_head, n_tokens, neh * llama.impl.llama_c.ggml_element_size(qk_conv), qk_conv.nb[1], 0);
    var Kcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, qk_conv, n_embd_head, n_head_kv, n_tokens, neh * llama.impl.llama_c.ggml_element_size(qk_conv), qk_conv.nb[1], @as(usize, @intCast(n_q)) * llama.impl.llama_c.ggml_element_size(qk_conv));
    Qcur = llama.impl.llama_c.ggml_add(ctx, Qcur, q_res);
    Kcur = llama.impl.llama_c.ggml_add(ctx, Kcur, k_res);

    // The L2 norm to sqrt(head_dim), then a key temperature per kv head.
    const head_scale = stdlib.libm.sqrtfInt(n_embd_head);
    Qcur = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_l2_norm(ctx, Qcur, 1e-6), head_scale);
    Kcur = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_l2_norm(ctx, Kcur, 1e-6), head_scale);
    Kcur = llama.impl.llama_c.ggml_mul(ctx, Kcur, llama.impl.llama_c.ggml_reshape_2d(ctx, z.cca_temp, 1, n_head_kv));
    b.cb(Qcur, "cca_q", il);
    b.cb(Kcur, "cca_k", il);

    Qcur = b.buildRope(Qcur, inp_pos, il);
    Kcur = b.buildRope(Kcur, inp_pos, il);

    // The value heads: head 0 the current token, head 1 the previous one.
    const v_prev = llama.impl.llama_c.ggml_view_3d(ctx, v_del_ext, n_v_half, n_seq_tokens, n_seqs, v_del_ext.nb[1], v_del_ext.nb[2], 0);
    const v_cur = llama.impl.llama_c.ggml_view_3d(ctx, v_raw, n_v_half, n_seq_tokens, n_seqs, v_raw.nb[1], @as(usize, @intCast(n_seq_tokens)) * v_raw.nb[1], 0);
    var Vcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, v_cur, v_prev, 0);
    Vcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, n_embd_head, n_head_kv, n_tokens);
    b.cb(Vcur, "cca_v", il);

    return b.buildAttn(inp.getAttn(), layer.wo, null, layer.wo_s, Qcur, Kcur, Vcur, null, null, null, 1.0 / stdlib.libm.sqrtfInt(n_embd_head), il);
}

/// Ports `llama_model_zaya1::graph`'s `build_router_moe`
/// (models/zaya1.cpp:240 @171527522): the MLP router, its state carried to
/// the next layer in `router_state`, the one expert it picks, and the skip
/// class zeroing the MoE where it beats that expert.
fn buildRouterMoe(b: *const llama.graph.Builder, model: *const llama.model.Model, cur: *llama.impl.llama_c.ggml_tensor, router_state: *?*llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const layer = &model.layers[@intCast(il)];
    const z = &layer.zaya1;
    const n_expert = b.n_expert;

    var r: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(layer.ffn_gate_inp.?, cur, null), layer.ffn_gate_inp_b);
    if (router_state.*) |rs| {
        r = llama.impl.llama_c.ggml_add(ctx, r, llama.impl.llama_c.ggml_mul(ctx, rs, z.router_eda));
    }
    router_state.* = r;

    r = b.buildNorm(r, z.router_norm, null, .rms, il);
    r = llama.impl.llama_c.ggml_gelu_erf(ctx, llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(z.router_fc1.?, r, null), z.router_fc1_b));
    r = llama.impl.llama_c.ggml_gelu_erf(ctx, llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(z.router_fc2.?, r, null), z.router_fc2_b));
    const logits = b.buildLoraMm(z.router_out.?, r, null); // {n_expert + 1, n_tokens}
    const probs: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_soft_max(ctx, logits);
    b.cb(probs, "router_probs", il);

    const n_rows = cur.ne[1];
    const scores: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, probs, layer.ffn_exp_probs_b);
    const real = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, scores, n_expert, n_rows, scores.nb[1], 0));
    const skip = llama.impl.llama_c.ggml_view_2d(ctx, scores, 1, n_rows, scores.nb[1], @as(usize, @intCast(n_expert)) * llama.impl.llama_c.ggml_element_size(scores));
    const expert: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_argsort_top_k(ctx, real, 1); // {1, n_rows}
    const best = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, real, 1, n_expert, n_rows), expert), 1, n_rows);
    const keep: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale_bias(ctx, llama.impl.llama_c.ggml_step(ctx, llama.impl.llama_c.ggml_sub(ctx, skip, best)), -1.0, 1.0);
    b.cb(keep, "router_keep", il);

    const moe = b.buildMoeFfn(cur, .{
        .gate_inp = null,
        .up_exps = null,
        .gate_exps = null,
        .down_exps = layer.ffn_down_exps.?,
        .exp_probs_b = null,
        .n_expert = n_expert + 1,
        .n_expert_used = b.n_expert_used,
        .type_op = .silu,
        .norm_w = false,
        .w_scale = 0.0,
        .gating_op = .softmax,
        .probs_in = logits,
        .gate_up_exps = layer.ffn_gate_up_exps,
        .selected_experts_in = expert,
    }, il);

    return llama.impl.llama_c.ggml_mul(ctx, moe, keep);
}

/// Ports the constructor of `llama_model_zaya1`'s `graph`
/// (models/zaya1.cpp:285 @171527522).
fn buildGraph(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;

    var cur: *llama.impl.llama_c.ggml_tensor = b.buildInpEmbd(model.tok_embd.?);
    cur = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_add(ctx, cur, model.res_scale_in_b), model.res_scale_in);
    b.cb(cur, "inp_scaled", -1);

    const inp = b.buildInpMemHybrid();

    const inp_pos = b.buildInpPos();
    const inp_out_ids = b.buildInpOutIds();

    var router_state: ?*llama.impl.llama_c.ggml_tensor = null;

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const uil: usize = @intCast(il);
        const layer = &model.layers[uil];
        const z = &layer.zaya1;

        b.res.t_layer_inp[uil] = cur;

        var residual = cur;

        cur = b.buildNorm(cur, layer.attn_norm, null, .rms, il);
        cur = buildCcaBlock(b, model, cur, inp_pos, inp, il);
        b.cb(cur, "attn_out", il);

        if (il == b.n_layer - 1) {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
            residual = llama.impl.llama_c.ggml_get_rows(ctx, residual, inp_out_ids);
            if (router_state) |rs| {
                router_state = llama.impl.llama_c.ggml_get_rows(ctx, rs, inp_out_ids);
            }
        }

        residual = residualScale(ctx, cur, residual, z.attn_res_hs, layer.attn_resid_scale, layer.attn_resid_scale_b);

        cur = b.buildNorm(residual, layer.ffn_norm, null, .rms, il);
        cur = buildRouterMoe(b, model, cur, &router_state, il);
        b.cb(cur, "ffn_moe_out", il);

        cur = residualScale(ctx, cur, residual, z.ffn_res_hs, layer.ffn_resid_scale, layer.ffn_resid_scale_b);

        cur = b.buildCvec(cur, il);
        b.cb(cur, "l_out", il);
    }

    cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);
    b.cb(cur, "result_norm", -1);
    b.res.t_embd = cur;

    cur = b.buildLoraMm(model.output.?, cur, null);
    b.cb(cur, "result_output", -1);
    b.res.t_logits = cur;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
