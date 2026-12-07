//! LiliCorr: a DFlash draft whose block's top-k candidates are scored as a
//! lattice by a small transformer, for a walk on the CPU.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/lilicorr.cpp` at v1.1.0 (`171527522`):
//! `llama_model_dflash`'s `load_hparams_lilicorr`, `load_tensors_lilicorr`
//! and `graph_lilicorr`, and `build_lilicorr_scores`. The class is
//! `dflash.zig`'s.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

const src = "models/lilicorr.cpp";

fn oom() noreturn {
    llama.impl.abort(src, 0, "out of memory");
}

/// Ports `llama_model_dflash`'s `load_hparams_lilicorr` (models/lilicorr.cpp:3
/// @171527522): the scorer's keys, all required once its hidden size is
/// there, and their checks.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, borrowed.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on a missing key or invalid metadata.
pub fn loadHparamsLilicorr(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.lilicorr_candidate_topk = (try meta.getKey(u32, .lilicorr_candidate_topk, true, exc)).?;
    hp.lilicorr_num_heads = (try meta.getKey(u32, .lilicorr_num_heads, true, exc)).?;
    hp.lilicorr_layers = (try meta.getKey(u32, .lilicorr_num_layers, true, exc)).?;
    hp.lilicorr_vector_eps = (try meta.getKey(f32, .lilicorr_vector_eps, true, exc)).?;
    hp.lilicorr_logit_scale = (try meta.getKey(f32, .lilicorr_logit_scale, true, exc)).?;
    // `(uint64_t) top_k * (top_k + 1)`: the `+ 1` wraps in `uint32_t`.
    if (hp.dflash_block_size < 2 or hp.lilicorr_hidden_size == 0 or
        hp.lilicorr_num_heads == 0 or hp.lilicorr_hidden_size % hp.lilicorr_num_heads != 0 or
        hp.lilicorr_candidate_topk == 0 or hp.lilicorr_layers == 0 or
        hp.dflash_selector_top_k > 0 or
        @as(u64, hp.lilicorr_candidate_topk) * @as(u64, hp.lilicorr_candidate_topk +% 1) > hp.n_embd)
    {
        return exc.throw(.runtime_error, "invalid LiLiCorr DFlash metadata", .{});
    }
}

/// Ports `llama_model_dflash`'s `load_tensors_lilicorr` (models/lilicorr.cpp:18
/// @171527522): the scorer's tensors -- its blocks are numbered past the
/// decoder's, and its layers' weights live in the first `lilicorr_layers`
/// layers -- then the convs.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, borrowed.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on a missing key or tensor, or bad dimensions.
pub fn loadTensorsLilicorr(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;
    const nr = llama.loader.tensor_not_required;

    const hidden: i64 = hp.lilicorr_hidden_size;
    const top_k: i64 = hp.lilicorr_candidate_topk;
    const heads: i64 = hp.lilicorr_num_heads;
    const factor_v: i64 = (try ml.meta.getKey(u32, .lilicorr_factor_dim, true, exc)).?;
    const mlp: i64 = (try ml.meta.getKey(u32, .lilicorr_mlp_hidden_size, true, exc)).?;
    const slots: i64 = @as(i64, hp.dflash_block_size) - 1;
    // `int + uint32_t`, in `uint32_t`.
    const feature_bid: i32 = @bitCast(@as(u32, @bitCast(l.n_layer_all)) +% hp.lilicorr_layers);
    if (factor_v == 0 or mlp == 0 or hp.lilicorr_layers > self.layers.len) {
        return exc.throw(.runtime_error, "invalid LiLiCorr head dimensions", .{});
    }
    if (hidden != l.n_embd) {
        self.lilicorr_token_proj = try self.createTensor(.{ .tensor = .lilicorr_token_proj, .suffix = "weight" }, &.{ l.n_embd, hidden }, 0, exc);
        self.lilicorr_token_proj_b = try self.createTensor(.{ .tensor = .lilicorr_token_proj, .suffix = "bias" }, &.{hidden}, 0, exc);
        self.lilicorr_token_proj_s = try self.createTensor(.{ .tensor = .lilicorr_token_proj, .suffix = "scale" }, &.{1}, nr, exc);
    }
    self.lilicorr_pass_hidden_proj = try self.createTensor(.{ .tensor = .lilicorr_pass_hidden_proj, .suffix = "weight" }, &.{ hp.n_embd, hidden }, 0, exc);
    self.lilicorr_pass_hidden_proj_b = try self.createTensor(.{ .tensor = .lilicorr_pass_hidden_proj, .suffix = "bias" }, &.{hidden}, 0, exc);
    self.lilicorr_pass_hidden_proj_s = try self.createTensor(.{ .tensor = .lilicorr_pass_hidden_proj, .suffix = "scale" }, &.{1}, nr, exc);
    self.lilicorr_feature_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = feature_bid }, &.{5}, 0, exc);
    self.lilicorr_feature_norm_b = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "bias", .bid = feature_bid }, &.{5}, 0, exc);
    self.lilicorr_feature_mlp_1 = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = feature_bid }, &.{ 5, hidden }, 0, exc);
    self.lilicorr_feature_mlp_1_b = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "bias", .bid = feature_bid }, &.{hidden}, 0, exc);
    self.lilicorr_feature_mlp_3 = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = feature_bid }, &.{ hidden, hidden }, 0, exc);
    self.lilicorr_feature_mlp_3_b = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "bias", .bid = feature_bid }, &.{hidden}, 0, exc);
    self.lilicorr_slot_embedding = try self.createTensor(.{ .tensor = .lilicorr_slot_embd, .suffix = "weight" }, &.{ hidden, slots }, 0, exc);
    self.lilicorr_rank_embedding = try self.createTensor(.{ .tensor = .lilicorr_rank_embd, .suffix = "weight" }, &.{ hidden, top_k }, 0, exc);
    self.lilicorr_attention_bias = try self.createTensor(.{ .tensor = .lilicorr_attn_bias, .suffix = "bias" }, &.{ slots * top_k, slots * top_k, heads }, 0, exc);
    self.lilicorr_context_proj = try self.createTensor(.{ .tensor = .lilicorr_context_proj, .suffix = "weight" }, &.{ l.n_embd, hidden }, 0, exc);
    self.lilicorr_context_proj_b = try self.createTensor(.{ .tensor = .lilicorr_context_proj, .suffix = "bias" }, &.{hidden}, 0, exc);
    self.lilicorr_context_proj_s = try self.createTensor(.{ .tensor = .lilicorr_context_proj, .suffix = "scale" }, &.{1}, nr, exc);
    var li: u32 = 0;
    while (li < hp.lilicorr_layers) : (li += 1) {
        const bid: i32 = @bitCast(@as(u32, @bitCast(l.n_layer_all)) +% li);
        const i: i32 = @bitCast(li);
        const layer = &self.layers[li];
        layer.lilicorr_attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = bid }, &.{hidden}, 0, exc);
        layer.lilicorr_mlp_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = bid }, &.{hidden}, 0, exc);
        layer.lilicorr_attn_in_proj = try self.createTensor(.{ .tensor = .lilicorr_attn_in_proj, .suffix = "weight", .bid = i }, &.{ hidden, 3 * hidden }, 0, exc);
        layer.lilicorr_attn_in_proj_b = try self.createTensor(.{ .tensor = .lilicorr_attn_in_proj, .suffix = "bias", .bid = i }, &.{3 * hidden}, 0, exc);
        layer.lilicorr_attn_out_proj = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = bid }, &.{ hidden, hidden }, 0, exc);
        layer.lilicorr_attn_out_proj_b = try self.createTensor(.{ .tensor = .attn_out, .suffix = "bias", .bid = bid }, &.{hidden}, 0, exc);
        layer.lilicorr_attn_out_proj_s = try self.createTensor(.{ .tensor = .attn_out, .suffix = "scale", .bid = bid }, &.{1}, nr, exc);
        layer.lilicorr_mlp_0 = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = bid }, &.{ hidden, mlp }, 0, exc);
        layer.lilicorr_mlp_0_b = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "bias", .bid = bid }, &.{mlp}, 0, exc);
        layer.lilicorr_mlp_0_s = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "scale", .bid = bid }, &.{1}, nr, exc);
        layer.lilicorr_mlp_2 = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = bid }, &.{ mlp, hidden }, 0, exc);
        layer.lilicorr_mlp_2_b = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "bias", .bid = bid }, &.{hidden}, 0, exc);
        layer.lilicorr_mlp_2_s = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "scale", .bid = bid }, &.{1}, nr, exc);
    }
    self.lilicorr_output_norm = try self.createTensor(.{ .tensor = .lilicorr_output_norm, .suffix = "weight" }, &.{hidden}, 0, exc);
    self.lilicorr_anchor_norm = try self.createTensor(.{ .tensor = .lilicorr_anchor_norm, .suffix = "weight" }, &.{hidden}, 0, exc);
    self.lilicorr_factor_input_proj = try self.createTensor(.{ .tensor = .lilicorr_factor_input_proj, .suffix = "weight" }, &.{ 3 * hidden, hidden }, 0, exc);
    self.lilicorr_factor_input_proj_b = try self.createTensor(.{ .tensor = .lilicorr_factor_input_proj, .suffix = "bias" }, &.{hidden}, 0, exc);
    self.lilicorr_out_head = try self.createTensor(.{ .tensor = .lilicorr_out_head, .suffix = "weight" }, &.{ hidden, factor_v }, 0, exc);
    self.lilicorr_out_head_b = try self.createTensor(.{ .tensor = .lilicorr_out_head, .suffix = "bias" }, &.{factor_v}, 0, exc);
    self.lilicorr_in_head = try self.createTensor(.{ .tensor = .lilicorr_in_head, .suffix = "weight" }, &.{ hidden, factor_v }, 0, exc);
    self.lilicorr_in_head_b = try self.createTensor(.{ .tensor = .lilicorr_in_head, .suffix = "bias" }, &.{factor_v}, 0, exc);
    self.lilicorr_anchor_out_head = try self.createTensor(.{ .tensor = .lilicorr_anchor_out_head, .suffix = "weight" }, &.{ hidden, factor_v }, 0, exc);
    self.lilicorr_anchor_out_head_b = try self.createTensor(.{ .tensor = .lilicorr_anchor_out_head, .suffix = "bias" }, &.{factor_v}, 0, exc);

    try llama.models.dflash2.loadTensorsDflash2Conv(self, exc);
}

/// Ports `build_lilicorr_scores` (models/lilicorr.cpp:82 @171527522):
/// LiliCorr's lattice. Every drafted position's top-k candidates, ordered by
/// logit, become nodes -- their token embeddings, the position's hidden
/// state, five rank features and a slot and rank embedding -- which a small
/// transformer attends across under a learned bias. Each node's factors then
/// score the transitions from the previous position's candidates (from the
/// block's anchor for the first), packed beside the candidate ids into the
/// nextn output slot for the walk on the CPU.
fn buildLilicorrScores(b: *const llama.graph.Builder, model: *const llama.model.Model, tok_embd: *llama.impl.llama_c.ggml_tensor, anchors_: ?*llama.impl.llama_c.ggml_tensor) void {
    const ctx = b.ctx0;
    const res = b.res;

    const hp = b.hparams;
    const n_tokens: i64 = b.n_tokens;
    const n_embd: i64 = b.n_embd;

    const hidden: i64 = hp.lilicorr_hidden_size;
    const top_k: i64 = hp.lilicorr_candidate_topk;
    const heads: i64 = hp.lilicorr_num_heads;
    const n_blocks: i64 = b.ubatch.n_seqs_unq;
    llama.impl.assert(n_blocks > 0 and @rem(n_tokens, n_blocks) == 0, src, 95, "n_blocks > 0 && n_tokens % n_blocks == 0");
    llama.impl.assert(res.t_logits.?.ne[1] == n_tokens, src, 96, "res->t_logits->ne[1] == n_tokens");
    llama.impl.assert(anchors_ != null, src, 97, "anchors && tok_embd");
    const anchors = anchors_.?;

    const t_logits = res.t_logits.?;
    const tokens_per_block = @divTrunc(n_tokens, n_blocks);
    const block_size: i64 = hp.dflash_block_size;
    const row_used = top_k + top_k * top_k;
    const slots = block_size - 1;
    const nodes = slots * top_k;
    const factor_dim: i64 = model.lilicorr_out_head.?.ne[1];
    llama.impl.assert(tokens_per_block == block_size, src, 105, "tokens_per_block == block_size");

    var candidates: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_top_k(ctx, t_logits, @intCast(top_k));
    const logits_rows: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, t_logits, 1, t_logits.ne[0], n_tokens);
    const candidate_logits: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, logits_rows, candidates), top_k, n_tokens);
    // The rank features and embeddings need the candidates in descending
    // logit order.
    const order: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_argsort(ctx, candidate_logits, llama.impl.llama_c.GGML_SORT_ORDER_DESC);
    const candidate_rows: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, candidates, 1, top_k, n_tokens);
    candidates = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, candidate_rows, order), top_k, n_tokens);
    const prob_rows: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, llama.impl.llama_c.ggml_soft_max(ctx, t_logits), 1, t_logits.ne[0], n_tokens);
    const probs: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, prob_rows, candidates), top_k, n_tokens);

    var cand_run: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, candidates, top_k, @divTrunc(n_tokens, n_blocks), n_blocks);
    var probs_run: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, probs, top_k, @divTrunc(n_tokens, n_blocks), n_blocks);
    cand_run = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, cand_run, top_k, slots, n_blocks, cand_run.nb[1], cand_run.nb[2], cand_run.nb[1]));
    probs_run = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, probs_run, top_k, slots, n_blocks, probs_run.nb[1], probs_run.nb[2], probs_run.nb[1]));

    const lp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_log(ctx, probs_run);
    const lp_blk: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, lp, top_k, slots, n_blocks);
    const top_lp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, lp_blk, 1, slots, n_blocks, lp_blk.nb[1], lp_blk.nb[2], 0);
    const relative: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_sub(ctx, lp_blk, top_lp);
    var feature: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, lp_blk, 1, top_k, slots, n_blocks);

    var rank: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_arange(ctx, 0, @floatFromInt(top_k), 1);
    rank = llama.impl.llama_c.ggml_repeat(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, rank, top_k, 1, 1), lp_blk);
    const first: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale_bias(ctx, llama.impl.llama_c.ggml_step(ctx, rank), -1.0, 1.0);

    // The initializer list builds the scaled rank before any concat.
    const items = [_]*llama.impl.llama_c.ggml_tensor{ probs_run, relative, llama.impl.llama_c.ggml_scale(ctx, rank, if (top_k == 1) 0.0 else 1.0 / @as(f32, @floatFromInt(top_k - 1))), first };
    for (items) |item| {
        feature = llama.impl.llama_c.ggml_concat(ctx, feature, llama.impl.llama_c.ggml_reshape_4d(ctx, item, 1, top_k, slots, n_blocks), 0);
    }
    feature = llama.impl.llama_c.ggml_reshape_2d(ctx, feature, 5, nodes * n_blocks);

    const embeds: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_get_rows(ctx, tok_embd, llama.impl.llama_c.ggml_reshape_1d(ctx, cand_run, nodes * n_blocks));
    const token_states: *llama.impl.llama_c.ggml_tensor = if (n_embd == hidden) embeds else llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(model.lilicorr_token_proj.?, embeds, model.lilicorr_token_proj_s), model.lilicorr_token_proj_b);

    const pass_blk: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, res.t_embd, n_embd, block_size, n_blocks);
    const passes: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, pass_blk, n_embd, slots, n_blocks, pass_blk.nb[1], pass_blk.nb[2], pass_blk.nb[1])), n_embd, slots * n_blocks);

    var pass_states: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(model.lilicorr_pass_hidden_proj.?, passes, model.lilicorr_pass_hidden_proj_s), model.lilicorr_pass_hidden_proj_b);

    pass_states = llama.impl.llama_c.ggml_reshape_4d(ctx, pass_states, hidden, 1, slots, n_blocks);
    pass_states = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_repeat_4d(ctx, pass_states, hidden, top_k, slots, n_blocks), hidden, nodes * n_blocks);

    var feature_states: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_norm(ctx, feature, 1.0e-5);
    feature_states = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul(ctx, feature_states, model.lilicorr_feature_norm), model.lilicorr_feature_norm_b);
    feature_states = llama.impl.llama_c.ggml_silu(ctx, llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(model.lilicorr_feature_mlp_1.?, feature_states, null), model.lilicorr_feature_mlp_1_b));
    feature_states = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(model.lilicorr_feature_mlp_3.?, feature_states, null), model.lilicorr_feature_mlp_3_b);

    const slot: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, model.lilicorr_slot_embedding, hidden, 1, slots, 1);
    const rank_embd: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, model.lilicorr_rank_embedding, hidden, top_k, 1, 1);
    var pos: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_repeat_4d(ctx, slot, hidden, top_k, slots, n_blocks), llama.impl.llama_c.ggml_repeat_4d(ctx, rank_embd, hidden, top_k, slots, n_blocks));
    pos = llama.impl.llama_c.ggml_reshape_2d(ctx, pos, hidden, nodes * n_blocks);

    var x: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_add(ctx, token_states, pass_states), feature_states);
    x = llama.impl.llama_c.ggml_add(ctx, x, pos);
    const anchor_blk: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, anchors, n_embd, block_size, n_blocks);
    const anchor: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, anchor_blk, n_embd, 1, n_blocks, anchor_blk.nb[1], anchor_blk.nb[2], 0)), n_embd, n_blocks);
    var anchor_state: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(model.lilicorr_context_proj.?, anchor, model.lilicorr_context_proj_s), model.lilicorr_context_proj_b);

    const head_dim = @divTrunc(hidden, heads);
    var layer_i: u32 = 0;
    while (layer_i < hp.lilicorr_layers) : (layer_i += 1) {
        const weights = &model.layers[layer_i];
        const attn_input: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, x, hp.f_norm_rms_eps), weights.lilicorr_attn_norm);
        var qkv: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(weights.lilicorr_attn_in_proj.?, attn_input, null), weights.lilicorr_attn_in_proj_b);
        qkv = llama.impl.llama_c.ggml_reshape_3d(ctx, qkv, 3 * hidden, nodes, n_blocks);
        const hd: usize = @intCast(head_dim);
        const hid: usize = @intCast(hidden);
        const q: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_4d(ctx, qkv, head_dim, nodes, heads, n_blocks, qkv.nb[1], hd * qkv.nb[0], qkv.nb[2], 0));
        const k: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_4d(ctx, qkv, head_dim, nodes, heads, n_blocks, qkv.nb[1], hd * qkv.nb[0], qkv.nb[2], hid * qkv.nb[0]));
        const v: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, qkv, head_dim, nodes, heads, n_blocks, qkv.nb[1], hd * qkv.nb[0], qkv.nb[2], 2 * hid * qkv.nb[0]);
        const attn: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_soft_max_ext(ctx, llama.impl.llama_c.ggml_mul_mat(ctx, k, q), model.lilicorr_attention_bias, 1.0 / stdlib.libm.sqrtfInt(head_dim), 0.0);
        var joined: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_out_prod(ctx, v, llama.impl.llama_c.ggml_transpose(ctx, attn));
        joined = llama.impl.llama_c.ggml_permute(ctx, joined, 0, 2, 1, 3);
        var attn_output: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont_2d(ctx, joined, hidden, nodes * n_blocks);
        attn_output = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(weights.lilicorr_attn_out_proj.?, attn_output, weights.lilicorr_attn_out_proj_s), weights.lilicorr_attn_out_proj_b);
        x = llama.impl.llama_c.ggml_add(ctx, x, attn_output);
        var mlp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, x, hp.f_norm_rms_eps), weights.lilicorr_mlp_norm);
        mlp = llama.impl.llama_c.ggml_silu(ctx, llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(weights.lilicorr_mlp_0.?, mlp, weights.lilicorr_mlp_0_s), weights.lilicorr_mlp_0_b));
        mlp = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(weights.lilicorr_mlp_2.?, mlp, weights.lilicorr_mlp_2_s), weights.lilicorr_mlp_2_b);
        x = llama.impl.llama_c.ggml_add(ctx, x, mlp);
    }

    x = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, x, hp.f_norm_rms_eps), model.lilicorr_output_norm);
    anchor_state = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, anchor_state, hp.f_norm_rms_eps), model.lilicorr_anchor_norm);
    var anchor_nodes: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, anchor_state, hidden, 1, n_blocks);
    anchor_nodes = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_repeat_4d(ctx, anchor_nodes, hidden, nodes, n_blocks, 1), hidden, nodes * n_blocks);
    var factor_in: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, x, anchor_nodes, 0);
    factor_in = llama.impl.llama_c.ggml_concat(ctx, factor_in, llama.impl.llama_c.ggml_mul(ctx, x, anchor_nodes), 0);
    var factors: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(model.lilicorr_factor_input_proj.?, factor_in, null), model.lilicorr_factor_input_proj_b);
    factors = llama.impl.llama_c.ggml_silu(ctx, factors);

    var out: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(model.lilicorr_out_head.?, factors, null), model.lilicorr_out_head_b);
    out = llama.impl.llama_c.ggml_reshape_4d(ctx, llama.impl.llama_c.ggml_l2_norm(ctx, out, hp.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    var in: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(model.lilicorr_in_head.?, factors, null), model.lilicorr_in_head_b);
    in = llama.impl.llama_c.ggml_reshape_4d(ctx, llama.impl.llama_c.ggml_l2_norm(ctx, in, hp.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    var anchor_out: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(model.lilicorr_anchor_out_head.?, anchor_state, null), model.lilicorr_anchor_out_head_b);
    anchor_out = llama.impl.llama_c.ggml_l2_norm(ctx, anchor_out, hp.lilicorr_vector_eps);
    anchor_out = llama.impl.llama_c.ggml_reshape_3d(ctx, anchor_out, factor_dim, 1, n_blocks);

    const first_in: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_4d(ctx, in, factor_dim, top_k, 1, n_blocks, in.nb[1], in.nb[2], in.nb[3], 0));
    const first_score: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_mul_mat(ctx, first_in, llama.impl.llama_c.ggml_reshape_4d(ctx, anchor_out, factor_dim, 1, 1, n_blocks)), hp.lilicorr_logit_scale);
    var scores: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_pad(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, first_score, top_k, 1, n_blocks), @intCast(top_k * top_k - top_k), 0, 0, 0);
    if (slots > 1) {
        const next: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_4d(ctx, in, factor_dim, top_k, slots - 1, n_blocks, in.nb[1], in.nb[2], in.nb[3], in.nb[2]));
        const previous: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_4d(ctx, out, factor_dim, top_k, slots - 1, n_blocks, out.nb[1], out.nb[2], out.nb[3], 0));
        const score: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_mul_mat(ctx, next, previous), hp.lilicorr_logit_scale);
        scores = llama.impl.llama_c.ggml_concat(ctx, scores, llama.impl.llama_c.ggml_reshape_3d(ctx, score, top_k * top_k, slots - 1, n_blocks), 1);
    }

    const row: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_cast(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, cand_run, top_k, slots, n_blocks), llama.impl.llama_c.GGML_TYPE_F32), scores, 0);
    var packed_: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_pad_ext(ctx, row, 0, @intCast(n_embd - row_used), 1, 0, 0, 0, 0, 0);
    packed_ = llama.impl.llama_c.ggml_reshape_2d(ctx, packed_, n_embd, n_tokens);
    b.cb(packed_, "lilicorr_lattice", -1);
    res.t_h_nextn = packed_;
    llama.impl.llama_c.ggml_build_forward_expand(b.gf, packed_);
}

/// Ports the constructor of `llama_model_dflash`'s `graph_lilicorr`
/// (models/lilicorr.cpp:244 @171527522): the LiliCorr decoder. An embedding
/// batch is injected and its context features exposed for LiliCorr to
/// retrieve; a token batch runs the layers to the logits, and a full block
/// per sequence -- which carries the anchors the scorer needs -- is scored.
///
/// Parameters:
/// - `model`: the draft.
/// - `b`: the graph builder.
///
/// Return: nothing; the graph is built into `b`.
pub fn buildGraphLilicorr(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const g = llama.models.dflash.GraphBase.init(model, b);
    b.ubatch.assertEmbdOrToken(src, 245);
    if (b.ubatch.embd != null or b.ubatch.embd_row != null) {
        // The context features, exposed for LiliCorr to retrieve.
        b.res.t_h_nextn = g.buildInject();
        return;
    }

    // Only a full block per sequence has the anchors the scorer needs.
    const is_block = b.ubatch.embd_state != null and b.n_tokens == @as(i64, b.hparams.dflash_block_size) * @as(i64, b.ubatch.n_seqs_unq);

    var inp_tokens: *llama.impl.llama_c.ggml_tensor = undefined;
    var inp_anchor: ?*llama.impl.llama_c.ggml_tensor = null;
    if (is_block) {
        inp_tokens = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, b.n_tokens);
        llama.impl.llama_c.ggml_set_input(inp_tokens);
        b.res.t_inp_tokens = inp_tokens;

        // inp_anchor passes the context features to the lattice scorer.
        const inp = std.heap.c_allocator.create(llama.graph.InpEmbdH) catch oom();
        inp.* = .{ .n_embd = b.n_embd, .n_embd_state = b.n_embd };
        inp.tokens = inp_tokens;
        inp.h = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, b.n_embd, b.n_tokens);
        llama.impl.llama_c.ggml_set_input(inp.h);
        inp_anchor = inp.h;
        _ = b.res.addInput(llama.graph.InpEmbdH, inp);
    } else {
        inp_tokens = g.buildInpTokens();
    }

    const cur = g.buildLayers(inp_tokens);

    _ = g.buildLogits(cur);

    if (is_block) {
        buildLilicorrScores(b, model, llama.models.dflash.getTokEmbd(b, model), inp_anchor);
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
