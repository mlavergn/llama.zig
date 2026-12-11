//! Qwen3.5: a hybrid of gated-delta-net linear attention and full
//! attention, with an optional multi-token-prediction block.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/qwen35.cpp` at v1.1.1 (`1579b0254`):
//! `llama_model_qwen35`'s `load_arch_hparams`, `has_lm_head`,
//! `load_arch_tensors` and `build_arch_graph`, and its `graph` and
//! `graph_mtp`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `llama_model_qwen35`'s `load_arch_hparams` (models/qwen35.cpp:4 @1579b0254).
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;
    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;
    _ = try meta.getKeyOrArr(c_int, .rope_dimension_sections, &hp.rope_sections, 4, true, exc);

    // Linear attention (gated delta net).
    hp.ssm_d_conv = (try meta.getKey(u32, .ssm_conv_kernel, true, exc)).?;
    hp.ssm_d_inner = (try meta.getKey(u32, .ssm_inner_size, true, exc)).?;
    hp.ssm_d_state = (try meta.getKey(u32, .ssm_state_size, true, exc)).?;
    hp.ssm_dt_rank = (try meta.getKey(u32, .ssm_time_step_rank, true, exc)).?;
    hp.ssm_n_group = (try meta.getKey(u32, .ssm_group_count, true, exc)).?;

    // Recurrent (linear attention) layers; MTP layers are dense.
    if (!try meta.getKeyOrArr(u32, .attention_recurrent_layers, &hp.is_recr_impl, hp.n_layer_all, false, exc)) {
        var full_attn_interval: u32 = 4;
        if (try meta.getKey(u32, .full_attention_interval, false, exc)) |v| full_attn_interval = v;
        var i: u32 = 0;
        while (i < hp.n_layer_all) : (i += 1) {
            hp.is_recr_impl[i] = @intFromBool(i < hp.nLayer() and llama.model.remU32(i + 1, full_attn_interval) != 0);
        }
    }

    self.type = switch (hp.nLayer()) {
        24 => if (hp.n_embd == 1024) .@"0_8b" else .@"2b",
        32 => if (hp.n_embd == 2560) .@"4b" else .@"9b",
        64 => .@"27b",
        else => .unknown,
    };
}

/// Ports `llama_model_qwen35`'s `has_lm_head` (src/models/models.h:3017
/// @1579b0254) and `llama_model_clef`'s `has_lm_head` (src/models/models.h:3121
/// @1579b0254): false when the derived model does not use the LM head and
/// builds its own output.
///
/// Parameters:
///   - `self`: the model, borrowed for the call.
///
/// Return: whether the model loads the LM head.
pub fn hasLmHead(self: *const llama.model.Model) bool {
    return self.arch != .clef;
}

/// Ports `llama_model_qwen35`'s `load_arch_tensors` (models/qwen35.cpp:33 @1579b0254).
pub fn loadArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const hp = &self.hparams;
    const n_layer: i32 = @intCast(hp.nLayer());
    const n_layer_all: i32 = @intCast(hp.n_layer_all);
    const n_head: i64 = hp.nHead(0);
    const n_embd: i64 = hp.n_embd;
    const n_embd_k_gqa: i64 = hp.nEmbdKGqa(0);
    const n_embd_v_gqa: i64 = hp.nEmbdVGqa(0);
    const n_embd_head_k: i64 = hp.nEmbdHeadK(0);
    const n_ff: i64 = hp.nFf(0);
    const n_vocab: i64 = self.vocab.nTokens();

    const nr = llama.loader.tensor_not_required;
    const nf = self.nextnFlags(ml, .attn_norm);
    const trunk_flags = nf.trunk;
    const mtp_flags = nf.mtp;

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ n_embd, n_vocab }, 0, exc);

    // Output.
    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{n_embd}, 0, exc);

    if (hasLmHead(self)) {
        self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ n_embd, n_vocab }, nr, exc);

        // Without an output, the input token embedding is used.
        if (self.output == null) {
            self.output = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ n_embd, n_vocab }, llama.loader.tensor_duplicated, exc);
        }
    }

    // An optional projection of the embeddings output.
    self.cls_out = try self.createTensor(.{ .tensor = .cls_out, .suffix = "weight" }, &.{ n_embd, hp.nEmbdOut() }, nr, exc);
    self.cls_out_b = try self.createTensor(.{ .tensor = .cls_out, .suffix = "bias" }, &.{hp.nEmbdOut()}, nr, exc);

    var i: i32 = 0;
    while (i < n_layer) : (i += 1) try loadBlockTrunk(self, i, trunk_flags, n_embd, n_head, n_embd_head_k, n_embd_k_gqa, n_embd_v_gqa, n_ff, exc);
    i = n_layer;
    while (i < n_layer_all) : (i += 1) try loadBlockMtp(self, i, mtp_flags, n_embd, n_head, n_embd_head_k, n_embd_k_gqa, n_embd_v_gqa, n_ff, n_vocab, exc);
}

/// `load_block_trunk`, a lambda of `load_arch_tensors` (models/qwen35.cpp:33
/// @1579b0254).
fn loadBlockTrunk(self: *llama.model.Model, il: i32, flags: u32, n_embd: i64, n_head: i64, n_embd_head_k: i64, n_embd_k_gqa: i64, n_embd_v_gqa: i64, n_ff: i64, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const hp = &self.hparams;
    const layer = &self.layers[@intCast(il)];
    const nr = llama.loader.tensor_not_required;

    // Dimensions from the hyperparameters.
    const head_k_dim: i64 = hp.ssm_d_state;
    const head_v_dim: i64 = hp.ssm_d_state;
    const n_k_heads: i64 = hp.ssm_n_group;
    const n_v_heads: i64 = hp.ssm_dt_rank;
    const key_dim = head_k_dim * n_k_heads;
    const value_dim = head_v_dim * n_v_heads;
    const conv_dim = key_dim * 2 + value_dim;

    layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = il }, &.{n_embd}, flags, exc);
    layer.attn_post_norm = try self.createTensor(.{ .tensor = .attn_post_norm, .suffix = "weight", .bid = il }, &.{n_embd}, flags, exc);

    if (!hp.isRecr(@intCast(il))) {
        // Attention layers.
        try self.createTensorQkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags, exc);
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = il }, &.{ n_embd_head_k * n_head, n_embd }, flags, exc);

        // Q/K normalization.
        layer.attn_q_norm = try self.createTensor(.{ .tensor = .attn_q_norm, .suffix = "weight", .bid = il }, &.{n_embd_head_k}, flags, exc);
        layer.attn_k_norm = try self.createTensor(.{ .tensor = .attn_k_norm, .suffix = "weight", .bid = il }, &.{n_embd_head_k}, flags, exc);
    } else {
        // Linear attention (gated delta net).
        const separate_flags: u32 = if (flags & llama.loader.tensor_skip != 0) flags | nr else flags;
        layer.wqkv_z = try self.createTensor(.{ .tensor = .attn_qkv_gate, .suffix = "weight", .bid = il }, &.{ n_embd, key_dim * 2 + value_dim * 2 }, flags | nr | llama.loader.tensor_skip_if_virtual, exc);
        if (layer.wqkv_z == null) {
            layer.wqkv = try self.createTensor(.{ .tensor = .attn_qkv, .suffix = "weight", .bid = il }, &.{ n_embd, key_dim * 2 + value_dim }, separate_flags, exc);
            layer.wqkv_gate = try self.createTensor(.{ .tensor = .attn_gate, .suffix = "weight", .bid = il }, &.{ n_embd, value_dim }, separate_flags, exc);
        }
        layer.ssm_conv1d = try self.createTensor(.{ .tensor = .ssm_conv1d, .suffix = "weight", .bid = il }, &.{ hp.ssm_d_conv, conv_dim }, flags, exc);
        layer.ssm_dt = try self.createTensor(.{ .tensor = .ssm_dt, .suffix = "bias", .bid = il }, &.{hp.ssm_dt_rank}, flags, exc);
        layer.ssm_a = try self.createTensor(.{ .tensor = .ssm_a_noscan, .bid = il }, &.{hp.ssm_dt_rank}, flags, exc);
        layer.ssm_beta_alpha_cat = try self.createTensor(.{ .tensor = .ssm_beta_alpha_cat, .suffix = "weight", .bid = il }, &.{ n_embd, n_v_heads * 2 }, flags | nr | llama.loader.tensor_skip_if_virtual, exc);
        if (layer.ssm_beta_alpha_cat == null) {
            layer.ssm_beta = try self.createTensor(.{ .tensor = .ssm_beta, .suffix = "weight", .bid = il }, &.{ n_embd, n_v_heads }, separate_flags, exc);
            layer.ssm_alpha = try self.createTensor(.{ .tensor = .ssm_alpha, .suffix = "weight", .bid = il }, &.{ n_embd, n_v_heads }, separate_flags, exc);
        }
        layer.ssm_norm = try self.createTensor(.{ .tensor = .ssm_norm, .suffix = "weight", .bid = il }, &.{head_v_dim}, flags, exc);
        layer.ssm_out = try self.createTensor(.{ .tensor = .ssm_out, .suffix = "weight", .bid = il }, &.{ value_dim, n_embd }, flags, exc);
    }

    layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = il }, &.{ n_embd, n_ff }, flags, exc);
    layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = il }, &.{ n_ff, n_embd }, flags, exc);
    layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = il }, &.{ n_embd, n_ff }, flags, exc);
}

/// `load_block_mtp`, a lambda of `load_arch_tensors` (models/qwen35.cpp:33
/// @1579b0254): the MTP block looks like a full-attention decoder block.
fn loadBlockMtp(self: *llama.model.Model, il: i32, mtp_flags: u32, n_embd: i64, n_head: i64, n_embd_head_k: i64, n_embd_k_gqa: i64, n_embd_v_gqa: i64, n_ff: i64, n_vocab: i64, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const layer = &self.layers[@intCast(il)];
    const nr = llama.loader.tensor_not_required;

    layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = il }, &.{n_embd}, mtp_flags, exc);
    layer.attn_post_norm = try self.createTensor(.{ .tensor = .attn_post_norm, .suffix = "weight", .bid = il }, &.{n_embd}, mtp_flags, exc);

    try self.createTensorQkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags, exc);
    layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = il }, &.{ n_embd_head_k * n_head, n_embd }, mtp_flags, exc);
    layer.attn_q_norm = try self.createTensor(.{ .tensor = .attn_q_norm, .suffix = "weight", .bid = il }, &.{n_embd_head_k}, mtp_flags, exc);
    layer.attn_k_norm = try self.createTensor(.{ .tensor = .attn_k_norm, .suffix = "weight", .bid = il }, &.{n_embd_head_k}, mtp_flags, exc);

    layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = il }, &.{ n_embd, n_ff }, mtp_flags, exc);
    layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = il }, &.{ n_ff, n_embd }, mtp_flags, exc);
    layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = il }, &.{ n_embd, n_ff }, mtp_flags, exc);

    // The NextN tensors that make the block an MTP block.
    layer.nextn.eh_proj = try self.createTensor(.{ .tensor = .nextn_eh_proj, .suffix = "weight", .bid = il }, &.{ 2 * n_embd, n_embd }, mtp_flags, exc);
    layer.nextn.enorm = try self.createTensor(.{ .tensor = .nextn_enorm, .suffix = "weight", .bid = il }, &.{n_embd}, mtp_flags, exc);
    layer.nextn.hnorm = try self.createTensor(.{ .tensor = .nextn_hnorm, .suffix = "weight", .bid = il }, &.{n_embd}, mtp_flags, exc);
    layer.nextn.embed_tokens = try self.createTensor(.{ .tensor = .nextn_embed_tokens, .suffix = "weight", .bid = il }, &.{ n_embd, n_vocab }, mtp_flags | nr, exc);
    layer.nextn.shared_head_head = try self.createTensor(.{ .tensor = .nextn_shared_head_head, .suffix = "weight", .bid = il }, &.{ n_embd, n_vocab }, mtp_flags | nr, exc);
    layer.nextn.shared_head_norm = try self.createTensor(.{ .tensor = .nextn_shared_head_norm, .suffix = "weight", .bid = il }, &.{n_embd}, mtp_flags | nr, exc);
}

// -----------------------------------------------------------------------------
// The graph

/// Ports `llama_model_qwen35`'s `build_arch_graph` (models/qwen35.cpp:140 @1579b0254):
/// the MTP draft head for that graph type, the main model otherwise.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, params: *const llama.graph.Params) void {
    if (params.gtype == .decoder_mtp) return buildGraphMtp(model, b);
    return buildGraph(model, b);
}

/// Ports the constructor of `llama_model_qwen35`'s `graph` (models/qwen35.cpp:147 @1579b0254).
fn buildGraph(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_embd_head: i64 = hp.nEmbdHeadV(0);
    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), "qwen35.cpp", 151, "n_embd_head == hparams.n_embd_head_k()");

    var inpL = b.buildInpEmbd(model.tok_embd.?);
    b.cb(inpL, "model.input_embed", -1);

    const inp = b.buildInpMemHybrid();
    const inp_pos = b.buildInpPos();
    const inp_out_ids = b.buildInpOutIds();

    // The MTP layers are loaded as extra blocks but not run in the main pass.
    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];
        b.res.t_layer_inp[@intCast(il)] = inpL;

        var inpSA = inpL;

        var cur = b.buildNorm(inpL, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        llama.impl.llama_c.ggml_build_forward_expand(b.gf, cur);

        if (hp.isRecr(@intCast(il))) {
            // Linear attention (the gated delta net).
            cur = buildLayerAttnLinear(model, b, inp.getRecr(), cur, il);
        } else {
            // Full attention.
            cur = buildLayerAttn(model, b, inp.getAttn(), cur, inp_pos, il);
        }

        if (il == b.n_layer - 1 and b.cropBeforeNextn(inp_out_ids)) {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
            inpSA = llama.impl.llama_c.ggml_get_rows(ctx, inpSA, inp_out_ids);
        }

        // The residual connection.
        cur = llama.impl.llama_c.ggml_add(ctx, cur, inpSA);
        b.cb(cur, "attn_residual", il);

        // Kept for the FFN's residual connection.
        const ffn_residual = cur;

        // The post-attention norm.
        const attn_post_norm = b.buildNorm(cur, layer.attn_post_norm, null, .rms, il);
        b.cb(attn_post_norm, "attn_post_norm", il);

        // The dense FFN, without its residual.
        cur = buildLayerFfn(model, b, attn_post_norm, il);
        b.cb(cur, "ffn_out", il);

        // The FFN's residual: what came before the post-attention norm.
        cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_residual);
        b.cb(cur, "post_ffn", il);

        cur = b.buildCvec(cur, il);
        b.cb(cur, "l_out", il);

        inpL = cur;
    }
    var cur = inpL;

    cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);

    b.cb(cur, "h_nextn", -1);
    b.res.t_h_nextn = cur;

    if (b.cropAfterNextn(inp_out_ids)) cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);

    b.cb(cur, "result_norm", -1);
    b.res.t_embd = cur;

    if (model.cls_out) |cls_out| {
        var embd: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(cls_out, cur);
        if (model.cls_out_b) |cls_out_b| {
            embd = llama.impl.llama_c.ggml_add(ctx, embd, cls_out_b);
        }
        b.cb(embd, "result_embd_proj", -1);
        b.res.t_embd = embd;
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, embd);
    }

    // The LM head.
    cur = b.buildLoraMm(model.output.?, cur);

    b.cb(cur, "result_output", -1);
    b.res.t_logits = cur;
}

/// Ports `llama_model_qwen35::graph`'s `build_qkvz` (models/qwen35.cpp:246 @1579b0254).
fn buildQkvz(model: *const llama.model.Model, b: *const llama.graph.Builder, input: *llama.impl.llama_c.ggml_tensor, il: c_int) struct { *llama.impl.llama_c.ggml_tensor, *llama.impl.llama_c.ggml_tensor } {
    const layer = &model.layers[@intCast(il)];
    const n_seqs: i64 = b.ubatch.n_seqs;
    const n_seq_tokens: i64 = b.ubatch.n_seq_tokens;

    if (layer.wqkv_z) |wqkv_z| {
        const qkvz = b.buildLoraMm(wqkv_z, input);
        b.cb(qkvz, "linear_attn_qkvz", il);

        const n_z: i64 = b.hparams.ssm_d_state * b.hparams.ssm_dt_rank;
        const n_qkv: i64 = qkvz.ne[0] - n_z;

        const qkv_mixed = llama.impl.llama_c.ggml_view_3d(b.ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz.nb[1], qkvz.nb[1] * @as(usize, @intCast(n_seq_tokens)), 0);
        b.cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        const z = llama.impl.llama_c.ggml_view_2d(b.ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz.nb[1], llama.impl.llama_c.ggml_row_size(qkvz.type, n_qkv));
        b.cb(z, "z", il);

        return .{ qkv_mixed, z };
    }

    var qkv_mixed = b.buildLoraMm(layer.wqkv.?, input);
    qkv_mixed = llama.impl.llama_c.ggml_reshape_3d(b.ctx0, qkv_mixed, qkv_mixed.*.ne[0], n_seq_tokens, n_seqs);
    b.cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    const z = b.buildLoraMm(layer.wqkv_gate.?, input);
    b.cb(z, "z", il);

    return .{ qkv_mixed, z };
}

/// Ports `llama_model_qwen35::graph`'s `build_norm_gated` (models/qwen35.cpp:278 @1579b0254).
fn buildNormGated(b: *const llama.graph.Builder, input: *llama.impl.llama_c.ggml_tensor, weights: ?*llama.impl.llama_c.ggml_tensor, gate: *llama.impl.llama_c.ggml_tensor, layer: c_int) *llama.impl.llama_c.ggml_tensor {
    const normalized = b.buildNorm(input, weights, null, .rms, layer);
    const gated_silu = llama.impl.llama_c.ggml_silu(b.ctx0, gate);
    return llama.impl.llama_c.ggml_mul(b.ctx0, normalized, gated_silu);
}

/// Ports `llama_model_qwen35::graph`'s `build_layer_attn` (models/qwen35.cpp:289
/// @1579b0254): a joint Q and gate projection, Q and K norms, M-RoPE,
/// attention, and the sigmoid gate.
fn buildLayerAttn(model: *const llama.model.Model, b: *const llama.graph.Builder, inp: *llama.graph.InpAttnKv, cur_: *llama.impl.llama_c.ggml_tensor, inp_pos: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const layer = &model.layers[@intCast(il)];
    const hp = b.hparams;
    const n_embd_head: i64 = hp.nEmbdHeadV(0);
    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), "qwen35.cpp", 295, "n_embd_head == hparams.n_embd_head_k()");
    const n_head = b.n_head;
    const n_head_kv = b.n_head_kv;
    const n_tokens = b.n_tokens;

    // One Q projection outputs the query and the gate.
    const qkv = b.buildQkvHeads(layer, cur_, n_embd_head * 2, b.n_head, n_embd_head, b.n_head_kv, n_embd_head, b.n_head_kv, il, false);
    const Qcur_full = qkv.q; // [ (n_embd_head * 2) * n_head, n_tokens ]
    var Kcur = qkv.k;
    var Vcur = qkv.v;
    b.cb(Qcur_full, "Qcur_full", il);
    b.cb(Kcur, "Kcur", il);
    b.cb(Vcur, "Vcur", il);

    const es = llama.impl.llama_c.ggml_element_size(Qcur_full);
    const head_sz: usize = @intCast(n_embd_head);
    var Qcur = llama.impl.llama_c.ggml_view_3d(ctx, Qcur_full, n_embd_head, n_head, n_tokens, es * head_sz * 2, es * head_sz * 2 * @as(usize, @intCast(n_head)), 0);
    b.cb(Qcur, "Qcur_reshaped", il);

    Qcur = b.buildNorm(Qcur, layer.attn_q_norm, null, .rms, il);
    b.cb(Qcur, "Qcur_normed", il);

    Kcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = b.buildNorm(Kcur, layer.attn_k_norm, null, .rms, il);
    b.cb(Kcur, "Kcur_normed", il);

    var gate = llama.impl.llama_c.ggml_view_3d(ctx, Qcur_full, n_embd_head, n_head, n_tokens, es * head_sz * 2, es * head_sz * 2 * @as(usize, @intCast(n_head)), es * head_sz);
    gate = llama.impl.llama_c.ggml_cont_2d(ctx, gate, n_embd_head * n_head, n_tokens);
    b.cb(gate, "gate_reshaped", il);

    Vcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, n_embd_head, n_head_kv, n_tokens);

    // M-RoPE.
    Qcur = b.buildRope(Qcur, inp_pos, il);
    Kcur = b.buildRope(Kcur, inp_pos, il);

    b.cb(Qcur, "Qcur", il);
    b.cb(Kcur, "Kcur", il);
    b.cb(Vcur, "Vcur", il);

    const kq_scale: f32 = if (hp.f_attention_scale == 0.0) 1.0 / stdlib.libm.sqrtfInt(n_embd_head) else hp.f_attention_scale;

    var cur = b.buildAttn(inp, null, null, Qcur, Kcur, Vcur, null, null, null, kq_scale, il);
    b.cb(cur, "attn_pregate", il);

    const gate_sigmoid = llama.impl.llama_c.ggml_sigmoid(ctx, gate);
    b.cb(gate_sigmoid, "gate_sigmoid", il);

    cur = llama.impl.llama_c.ggml_mul(ctx, cur, gate_sigmoid);
    b.cb(cur, "attn_gated", il);

    cur = b.buildLoraMm(layer.wo.?, cur);
    b.cb(cur, "attn_output", il);

    return cur;
}

/// Ports `llama_model_qwen35::graph`'s `build_layer_attn_linear` (models/qwen35.cpp:360
/// @1579b0254): the gated delta net layer.
fn buildLayerAttnLinear(model: *const llama.model.Model, b: *const llama.graph.Builder, inp: *llama.graph.InpRs, cur_: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const layer = &model.layers[@intCast(il)];
    const hp = b.hparams;
    const mctx_cur = inp.mctx;

    const d_inner: i64 = hp.ssm_d_inner;
    const n_seqs: i64 = b.ubatch.n_seqs;
    const head_k_dim: i64 = hp.ssm_d_state;
    const num_k_heads: i64 = hp.ssm_n_group;
    const num_v_heads: i64 = hp.ssm_dt_rank;
    const head_v_dim: i64 = @divTrunc(d_inner, num_v_heads);
    const n_seq_tokens: i64 = b.ubatch.n_seq_tokens;

    llama.impl.assert(n_seqs != 0, "qwen35.cpp", 374, "n_seqs != 0");
    llama.impl.assert(b.ubatch.equalSeqs(), "qwen35.cpp", 375, "ubatch.equal_seqs()");
    llama.impl.assert(b.ubatch.n_tokens == n_seq_tokens * n_seqs, "qwen35.cpp", 376, "ubatch.n_tokens == n_seq_tokens * n_seqs");

    // The input projections.
    const qkv_mixed, const z = buildQkvz(model, b, cur_, il);

    var beta: *llama.impl.llama_c.ggml_tensor = undefined;
    var alpha: *llama.impl.llama_c.ggml_tensor = undefined;
    if (layer.ssm_beta_alpha_cat) |cat| {
        const ba = b.buildLoraMm(cat, cur_);
        b.cb(ba, "beta_alpha", il);

        beta = llama.impl.llama_c.ggml_view_4d(ctx, ba, 1, num_v_heads, n_seq_tokens, n_seqs, llama.impl.llama_c.ggml_element_size(ba), ba.nb[1], ba.nb[1] * @as(usize, @intCast(n_seq_tokens)), 0);
        alpha = llama.impl.llama_c.ggml_view_3d(ctx, ba, num_v_heads, n_seq_tokens, n_seqs, ba.nb[1], ba.nb[1] * @as(usize, @intCast(n_seq_tokens)), llama.impl.llama_c.ggml_row_size(ba.type, num_v_heads));
    } else {
        beta = b.buildLoraMm(layer.ssm_beta.?, cur_);
        beta = llama.impl.llama_c.ggml_reshape_4d(ctx, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = b.buildLoraMm(layer.ssm_alpha.?, cur_);
        alpha = llama.impl.llama_c.ggml_reshape_3d(ctx, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    b.cb(beta, "beta", il);
    b.cb(alpha, "alpha", il);

    beta = llama.impl.llama_c.ggml_sigmoid(ctx, beta);
    b.cb(beta, "beta_sigmoid", il);

    const alpha_biased = llama.impl.llama_c.ggml_add(ctx, alpha, layer.ssm_dt);
    const alpha_softplus = llama.impl.llama_c.ggml_softplus(ctx, alpha_biased);
    b.cb(alpha_softplus, "a_softplus", il);

    var gate = llama.impl.llama_c.ggml_mul(ctx, alpha_softplus, layer.ssm_a); // -A_log.exp() * softplus
    b.cb(gate, "gate", il);

    gate = llama.impl.llama_c.ggml_reshape_4d(ctx, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    const conv_states_all = mctx_cur.getRL(il);
    const ssm_states_all = mctx_cur.getSL(il);

    const conv_kernel = layer.ssm_conv1d.?;
    const conv_kernel_size = conv_kernel.ne[0];
    const conv_channels = d_inner + 2 * @as(i64, hp.ssm_n_group) * hp.ssm_d_state;

    const conv_input = llama.models.delta_net.buildConvState(b, inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    var state = b.buildRs(inp, ssm_states_all, @intCast(hp.nEmbdS()), @intCast(n_seqs), null);
    state = llama.impl.llama_c.ggml_reshape_4d(ctx, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    b.cb(state, "state_predelta", il);

    const conv_output_proper = llama.impl.llama_c.ggml_ssm_conv(ctx, conv_input, conv_kernel);
    b.cb(conv_output_proper, "conv_output_raw", il);

    const conv_output_silu = llama.impl.llama_c.ggml_silu(ctx, conv_output_proper);
    b.cb(conv_output_silu, "conv_output_silu", il);

    const conv_qkv_mix = conv_output_silu;

    // The whole conv dimension.
    const qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    const nb1_qkv = llama.impl.llama_c.ggml_row_size(conv_qkv_mix.*.type, qkv_dim);
    const ty = conv_qkv_mix.*.type;

    // The convolved Q, K and V.
    var q_conv = llama.impl.llama_c.ggml_view_4d(ctx, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(ty, head_k_dim), nb1_qkv, nb1_qkv * @as(usize, @intCast(n_seq_tokens)), 0);
    var k_conv = llama.impl.llama_c.ggml_view_4d(ctx, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(ty, head_k_dim), nb1_qkv, nb1_qkv * @as(usize, @intCast(n_seq_tokens)), @as(usize, @intCast(head_k_dim * num_k_heads)) * llama.impl.llama_c.ggml_element_size(conv_qkv_mix));
    const v_conv = llama.impl.llama_c.ggml_view_4d(ctx, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(ty, head_v_dim), nb1_qkv, nb1_qkv * @as(usize, @intCast(n_seq_tokens)), llama.impl.llama_c.ggml_row_size(ty, 2 * head_k_dim * num_k_heads));

    b.cb(q_conv, "q_conv", il);
    b.cb(k_conv, "k_conv", il);
    b.cb(v_conv, "v_conv", il);

    const eps_norm = hp.f_norm_rms_eps;

    q_conv = llama.models.delta_net.buildGdnL2Norm(ctx, q_conv, eps_norm);
    k_conv = llama.models.delta_net.buildGdnL2Norm(ctx, k_conv, eps_norm);

    b.cb(q_conv, "q_conv_predelta", il);
    b.cb(k_conv, "k_conv_predelta", il);
    b.cb(v_conv, "v_conv_predelta", il);

    const output = llama.models.delta_net.buildRecurrentAttn(b, inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    const z_2d = llama.impl.llama_c.ggml_view_4d(ctx, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(z.type, head_v_dim), z.nb[1], z.nb[1] * @as(usize, @intCast(n_seq_tokens)), 0);

    // The gated norm, self.norm(core_attn_out, z).
    const attn_out_norm = buildNormGated(b, output, layer.ssm_norm, z_2d, il);

    // [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim, n_tokens * n_seqs]
    const final_output = llama.impl.llama_c.ggml_reshape_2d(ctx, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    b.cb(final_output, "final_output", il);

    // The output projection.
    const cur = b.buildLoraMm(layer.ssm_out.?, final_output);
    b.cb(cur, "linear_attn_out", il);

    return cur;
}

/// Ports `llama_model_qwen35::graph`'s `build_layer_ffn` (models/qwen35.cpp:497
/// @1579b0254): a dense FFN, never MoE.
fn buildLayerFfn(model: *const llama.model.Model, b: *const llama.graph.Builder, cur_: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const layer = &model.layers[@intCast(il)];
    llama.impl.assert(layer.ffn_gate_inp == null, "qwen35.cpp", 499, "model.layers[il].ffn_gate_inp == nullptr");
    const cur = b.buildFfn(cur_, layer.ffn_up, null, layer.ffn_gate, null, layer.ffn_down, null, null, .silu, .par, il);
    b.cb(cur, "ffn_out", il);
    return cur;
}

/// Ports the constructor of `llama_model_qwen35`'s `graph_mtp` (models/qwen35.cpp:513
/// @1579b0254): the dense series' MTP draft head.
fn buildGraphMtp(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    llama.impl.assert(hp.n_layer_nextn > 0, "qwen35.cpp", 515, "hparams.n_layer_nextn > 0 && \"QWEN35 MTP requires n_layer_nextn > 0\"");
    llama.impl.assert(hp.n_layer_nextn == 1, "qwen35.cpp", 516, "hparams.n_layer_nextn == 1 && \"QWEN35 MTP currently only supports a single MTP block\"");

    const n_embd_head: i64 = hp.nEmbdHeadV(0);
    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), "qwen35.cpp", 519, "n_embd_head == hparams.n_embd_head_k()");

    // The MTP layer is stored right after the main layers.
    const il: c_int = @intCast(hp.nLayer());
    const layer = &model.layers[@intCast(il)];

    llama.impl.assert(layer.nextn.eh_proj != null, "qwen35.cpp", 526, "layer.nextn.eh_proj && \"MTP block missing nextn.eh_proj\"");
    llama.impl.assert(layer.nextn.enorm != null, "qwen35.cpp", 527, "layer.nextn.enorm   && \"MTP block missing nextn.enorm\"");
    llama.impl.assert(layer.nextn.hnorm != null, "qwen35.cpp", 528, "layer.nextn.hnorm   && \"MTP block missing nextn.hnorm\"");

    const inp = std.heap.c_allocator.create(llama.graph.InpEmbdH) catch llama.impl.abort("qwen35.cpp", 0, "out of memory");
    inp.* = .{ .n_embd = hp.nEmbdInp(), .n_embd_state = hp.n_embd };

    inp.tokens = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, b.n_tokens);
    llama.impl.llama_c.ggml_set_input(inp.tokens);

    inp.embd = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, hp.nEmbdInp(), b.n_tokens);
    llama.impl.llama_c.ggml_set_input(inp.embd);

    var tok_embd: *llama.impl.llama_c.ggml_tensor = undefined;
    b.ubatch.assertEmbdOrToken("qwen35.cpp", 542);
    if (b.ubatch.token != null) {
        const tok_embd_w = layer.nextn.embed_tokens orelse model.tok_embd.?;
        tok_embd = llama.impl.llama_c.ggml_get_rows(ctx, tok_embd_w, inp.tokens);

        // A Hadamard-latent table stores rotated rows; restore the primal
        // basis.
        if (b.hdmd) |hdmd| {
            if (hdmd.inv.getPtr(tok_embd_w)) |t| {
                tok_embd = llama.graph.mulMatHadamard(ctx, tok_embd, t.rot);
                if (t.signs) |signs| {
                    tok_embd = llama.impl.llama_c.ggml_mul(ctx, tok_embd, signs);
                }
            }
        }
    } else {
        tok_embd = inp.embd.?;
    }
    b.cb(tok_embd, "mtp_tok_embd", il);

    inp.h = b.buildInpEmbdState(inp, hp.n_embd);

    const h_embd = inp.h.?;

    _ = b.res.addInput(llama.graph.InpEmbdH, inp);

    const inp_pos = b.buildInpPos();
    const inp_out_ids = b.buildInpOutIds();

    const inp_attn = b.buildAttnInpKv();

    const h_norm = b.buildNorm(h_embd, layer.nextn.hnorm, null, .rms, il);
    b.cb(h_norm, "mtp_hnorm", il);

    const e_norm = b.buildNorm(tok_embd, layer.nextn.enorm, null, .rms, il);
    b.cb(e_norm, "mtp_enorm", il);

    const concat = llama.impl.llama_c.ggml_concat(ctx, e_norm, h_norm, 0);
    b.cb(concat, "mtp_concat", il);

    var cur = b.buildLoraMm(layer.nextn.eh_proj.?, concat);
    b.cb(cur, "mtp_eh_proj", il);

    const inpSA = cur;

    cur = b.buildNorm(cur, layer.attn_norm, null, .rms, il);
    b.cb(cur, "mtp_attn_norm", il);

    const qkv = b.buildQkvHeads(layer, cur, n_embd_head * 2, b.n_head, n_embd_head, b.n_head_kv, n_embd_head, b.n_head_kv, il, false);
    const Qcur_full = qkv.q;
    b.cb(Qcur_full, "mtp_Qcur_full", il);

    const es = llama.impl.llama_c.ggml_element_size(Qcur_full);
    const head_sz: usize = @intCast(n_embd_head);
    const n_head: usize = @intCast(b.n_head);

    var Qcur = llama.impl.llama_c.ggml_view_3d(ctx, Qcur_full, n_embd_head, b.n_head, b.n_tokens, es * head_sz * 2, es * head_sz * 2 * n_head, 0);
    Qcur = b.buildNorm(Qcur, layer.attn_q_norm, null, .rms, il);
    b.cb(Qcur, "mtp_Qcur_normed", il);

    var gate = llama.impl.llama_c.ggml_view_3d(ctx, Qcur_full, n_embd_head, b.n_head, b.n_tokens, es * head_sz * 2, es * head_sz * 2 * n_head, es * head_sz);
    gate = llama.impl.llama_c.ggml_cont_2d(ctx, gate, n_embd_head * b.n_head, b.n_tokens);
    b.cb(gate, "mtp_gate", il);

    var Kcur = qkv.k;
    Kcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Kcur, n_embd_head, b.n_head_kv, b.n_tokens);
    Kcur = b.buildNorm(Kcur, layer.attn_k_norm, null, .rms, il);
    b.cb(Kcur, "mtp_Kcur_normed", il);

    var Vcur = qkv.v;
    Vcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, n_embd_head, b.n_head_kv, b.n_tokens);
    b.cb(Vcur, "mtp_Vcur", il);

    Qcur = b.buildRope(Qcur, inp_pos, il);
    Kcur = b.buildRope(Kcur, inp_pos, il);

    const kq_scale: f32 = if (hp.f_attention_scale == 0.0) 1.0 / stdlib.libm.sqrtfInt(n_embd_head) else hp.f_attention_scale;

    cur = b.buildAttn(inp_attn, null, null, Qcur, Kcur, Vcur, null, null, null, kq_scale, il);
    b.cb(cur, "mtp_attn_pregate", il);

    cur = llama.impl.llama_c.ggml_mul(ctx, cur, llama.impl.llama_c.ggml_sigmoid(ctx, gate));
    cur = b.buildLoraMm(layer.wo.?, cur);
    b.cb(cur, "mtp_attn_out", il);

    cur = llama.impl.llama_c.ggml_add(ctx, cur, inpSA);
    b.cb(cur, "mtp_attn_residual", il);

    const ffn_residual = cur;
    cur = b.buildNorm(cur, layer.attn_post_norm, null, .rms, il);
    b.cb(cur, "mtp_attn_post_norm", il);

    cur = b.buildFfn(cur, layer.ffn_up, null, layer.ffn_gate, null, layer.ffn_down, null, null, .silu, .par, il);
    b.cb(cur, "mtp_ffn_out", il);

    cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_residual);
    b.cb(cur, "mtp_post_ffn", il);

    const head_norm_w = layer.nextn.shared_head_norm orelse model.output_norm;
    llama.impl.assert(head_norm_w != null, "qwen35.cpp", 656, "head_norm_w && \"QWEN35 MTP: missing both nextn.shared_head_norm and output_norm\"");
    cur = b.buildNorm(cur, head_norm_w, null, .rms, -1);

    b.cb(cur, "h_nextn", -1);
    b.res.t_h_nextn = cur;

    cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
    b.cb(cur, "mtp_shared_head_norm", -1);

    const head_w = layer.nextn.shared_head_head orelse model.output;
    llama.impl.assert(head_w != null, "qwen35.cpp", 666, "head_w && \"QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)\"");
    cur = b.buildLoraMm(head_w.?, cur);
    b.cb(cur, "result_output", -1);

    b.res.t_logits = cur;
}

/// Ports `llama_model_qwen35`'s `graph_nodes_per_tensor` (src/models/models.h:2980
/// @1579b0254): the graph size budget, in nodes per model tensor.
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
