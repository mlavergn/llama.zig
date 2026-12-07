//! DSpark: a DFlash draft with a semi-autoregressive Markov head chained
//! through each block's positions and an optional confidence head, and its
//! backbones -- DeepSeek-V4 and DeepSeek-V4.1 blocks, or Mistral Large 4's
//! dense MLA stages -- that replace the DFlash layers.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/dspark.cpp` at v1.1.0 (`171527522`):
//! `llama_model_dflash`'s `load_hparams_dsv4`, `load_hparams_mistral_large4`,
//! `load_tensors_dspark`, `load_tensors_layers_dsv4`,
//! `load_tensors_layers_mistral_large4`, `build_dspark_inp_block`,
//! `graph_dspark`, `graph_dsv4`, `graph_dsv41` and `graph_mistral_large4`,
//! and `build_dspark_markov_head`. The class is `dflash.zig`'s; the
//! DeepSeek-V4 graphs build on `models/deepseek4.zig`'s hyper-connection and
//! attention builders.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

const src = "models/dspark.cpp";

fn oom() noreturn {
    llama.impl.abort(src, 0, "out of memory");
}

/// Ports `llama_model_dflash`'s `load_hparams_dsv4` (models/dspark.cpp:8
/// @171527522): the DeepSeek-V4 DSpark backbone, whose stages are full
/// DeepSeek-V4 blocks with a uniform sliding window (the draft's KV ring).
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, borrowed.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on a missing key or metadata the draft cannot run.
pub fn loadHparamsDsv4(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.n_lora_q = (try meta.getKey(u32, .attention_q_lora_rank, true, exc)).?;
    hp.n_swa = (try meta.getKey(u32, .attention_sliding_window, true, exc)).?;
    _ = try meta.getKeyOrArr(u32, .expert_feed_forward_length, &hp.n_ff_exp_arr, hp.n_layer_all, true, exc);
    hp.n_expert_shared = (try meta.getKey(u32, .expert_shared_count, true, exc)).?;
    hp.expert_weights_scale = (try meta.getKey(f32, .expert_weights_scale, true, exc)).?;
    hp.expert_weights_norm = (try meta.getKey(bool, .expert_weights_norm, true, exc)).?;
    hp.expert_gating_func = (try meta.getKey(u32, .expert_gating_func, true, exc)).?;
    _ = try meta.getKeyOrArr(f32, .swiglu_clamp_exp, &hp.swiglu_clamp_exp, hp.n_layer_all, true, exc);
    if (!try meta.getKeyOrArr(f32, .swiglu_clamp_shexp, &hp.swiglu_clamp_shexp, hp.n_layer_all, false, exc)) {
        hp.swiglu_clamp_shexp = hp.swiglu_clamp_exp;
    }
    hp.dsv4_o_group_count = (try meta.getKey(u32, .attention_output_group_count, true, exc)).?;
    hp.dsv4_o_lora_rank = (try meta.getKey(u32, .attention_output_lora_rank, true, exc)).?;
    hp.dsv4_hc_sinkhorn_iters = (try meta.getKey(u32, .hyper_connection_sinkhorn_iterations, true, exc)).?;
    hp.dsv4_hc_eps = (try meta.getKey(f32, .hyper_connection_epsilon, true, exc)).?;
    _ = try meta.getArr(u32, .attention_compress_ratios, &hp.dsv4_compress_ratios, false, exc);
    if (try meta.getKey(bool, .hyper_connection_single_pass, false, exc)) |v| hp.dsv4_hc_single_pass = v;

    // Against a division by zero.
    llama.impl.assert(hp.dsv4_o_group_count > 0, src, 27, "hparams.dsv4_o_group_count > 0");

    if (hp.expert_gating_func != @backingInt(llama.hparams.ExpertGatingFunc.sqrt_softplus)) {
        return exc.throw(.runtime_error, "DSpark DSV4 draft expects sqrtsoftplus MoE scoring", .{});
    }
    var il: u32 = 0;
    while (il < hp.n_layer_all) : (il += 1) {
        if (hp.dsv4_compress_ratios[il] != 0) {
            return exc.throw(.runtime_error, "DSpark DSV4 draft expects uncompressed attention on all stages", .{});
        }
    }

    llama.impl.assert(hp.n_swa > 0, src, 38, "hparams.n_swa > 0");
    if (hp.dsv4_hc_single_pass) {
        // DeepSeek-V4.1 DSpark: block queries see the main-KV ring plus the
        // block through the mask row of the first query, so that row's SWA
        // window must reach window_size positions before the anchor.
        hp.n_swa += 1;
    }
    hp.swa_type = @backingInt(llama.hparams.SwaType.standard);
    hp.setSwaPattern(0, false);
    il = 0;
    while (il < hp.n_layer_all) : (il += 1) {
        hp.is_swa_impl[il] = 1;
    }
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
}

/// Ports `llama_model_dflash`'s `load_hparams_mistral_large4`
/// (models/dspark.cpp:54 @171527522): the Mistral Large 4 DSpark backbone,
/// dense MLA stages with one sliding window and plain YaRN; the caller has
/// read `kv_lora_rank`.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, borrowed.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on a missing key or metadata the draft cannot run.
pub fn loadHparamsMistralLarge4(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.n_embd_head_k_mla_impl = (try meta.getKey(u32, .attention_key_length_mla, true, exc)).?;
    hp.n_embd_head_v_mla_impl = (try meta.getKey(u32, .attention_value_length_mla, true, exc)).?;
    if (try meta.getKey(f32, .rope_scaling_yarn_log_mul, false, exc)) |m| hp.rope_yarn_log_mul = m;
    hp.n_swa = (try meta.getKey(u32, .attention_sliding_window, true, exc)).?;

    if (hp.n_swa == 0) {
        return exc.throw(.runtime_error, "DSpark Mistral Large 4 draft expects a sliding window", .{});
    }
    if (hp.n_embd_head_k_full != hp.n_lora_kv +% hp.nRot(0)) {
        return exc.throw(.runtime_error, "DSpark Mistral Large 4 draft expects key_length == kv_lora_rank + rope dim", .{});
    }

    // As in the DeepSeek-V4.1 DSpark: a block uses the window of its anchor.
    hp.n_swa += 1;
    hp.swa_type = @backingInt(llama.hparams.SwaType.standard);
    hp.setSwaPattern(0, false);
    var il: u32 = 0;
    while (il < hp.n_layer_all) : (il += 1) {
        hp.is_swa_impl[il] = 1;
    }
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
}

/// Ports `llama_model_dflash`'s `load_tensors_dspark` (models/dspark.cpp:79
/// @171527522): the Markov head (DSpark is DFlash plus a semi-autoregressive
/// Markov head and a confidence head), the RNN head's joint projection --
/// which with f_rnn also reads a mix of the target features of the last
/// committed token -- and, on the plain backbone, the optional mask
/// embeddings.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, borrowed.
/// - `n_vocab_draft`: the draft's vocabulary, reduced through d2t or not.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on a missing tensor.
pub fn loadTensorsDspark(self: *llama.model.Model, ml: *llama.loader.Loader, n_vocab_draft: i64, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;
    const nr = llama.loader.tensor_not_required;

    const dspark_markov_rank = ml.getTensorMeta("markov_w1.weight").?.ne[0];

    self.dspark_markov_w1 = try self.createTensor(.{ .tensor = .dspark_markov_w1, .suffix = "weight" }, &.{ dspark_markov_rank, l.n_vocab }, 0, exc);
    self.dspark_markov_w2 = try self.createTensor(.{ .tensor = .dspark_markov_w2, .suffix = "weight" }, &.{ dspark_markov_rank, n_vocab_draft }, 0, exc);
    self.dspark_markov_w2_s = try self.createTensor(.{ .tensor = .dspark_markov_w2, .suffix = "scale" }, &.{1}, nr, exc);
    self.dspark_markov_w2_b = try self.createTensor(.{ .tensor = .dspark_markov_w2, .suffix = "bias" }, &.{n_vocab_draft}, nr, exc);

    self.dspark_conf_proj = try self.createTensor(.{ .tensor = .dspark_conf_proj, .suffix = "weight" }, &.{ l.n_embd + dspark_markov_rank, 1 }, nr, exc);
    self.dspark_conf_proj_b = try self.createTensor(.{ .tensor = .dspark_conf_proj, .suffix = "bias" }, &.{1}, nr, exc);

    // f_rnn: the RNN head also reads a mix of the target features of the
    // last committed token.
    const n_joint = (if (hp.dspark_f_rnn) 2 * l.n_embd else l.n_embd) + 2 * dspark_markov_rank;

    self.dspark_joint_proj = try self.createTensor(.{ .tensor = .dspark_joint_proj, .suffix = "weight" }, &.{ n_joint, 3 * dspark_markov_rank }, nr, exc);
    self.dspark_joint_proj_b = try self.createTensor(.{ .tensor = .dspark_joint_proj, .suffix = "bias" }, &.{3 * dspark_markov_rank}, if (self.dspark_joint_proj != null) 0 else nr, exc);

    if (hp.dspark_f_rnn) {
        self.dspark_markov_ctx_mix = try self.createTensor(.{ .tensor = .dspark_markov_ctx_mix, .suffix = "weight" }, &.{@as(i64, @intCast(self.target_layer_ids.items.len))}, 0, exc);
        self.dspark_markov_ctx_norm = try self.createTensor(.{ .tensor = .dspark_markov_ctx_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);
    }

    // The Mistral Large 4 backbone loads its own mask_embd.
    if (self.dflash.backbone == .base) {
        self.dspark_mask_embd = try self.createTensor(.{ .tensor = .dspark_mask_embd, .suffix = "weight" }, &.{ l.n_embd, @as(i64, hp.dflash_block_size) - 1 }, nr, exc);
    }

    llama.impl.logInfo("%s: DFlash with DSpark markov head (rank = %lld)\n", .{ "load_tensors_dspark", @as(c_longlong, dspark_markov_rank) });
}

/// Ports `llama_model_dflash`'s `load_tensors_layers_dsv4`
/// (models/dspark.cpp:111 @171527522): the DeepSeek-V4 stages; single-pass
/// hyper-connections collapse with the last FFN pre-mix and have no
/// hc_head.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on a missing tensor.
pub fn loadTensorsLayersDsv4(self: *llama.model.Model, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;

    const q_lora_rank: i64 = hp.n_lora_q;
    const n_ff_exp: i64 = hp.nFfExp(0);
    const n_expert_shared: i64 = hp.n_expert_shared;
    const n_embd_head: i64 = hp.nEmbdHeadK(0);
    const o_groups: i64 = hp.dsv4_o_group_count;
    const o_lora_rank: i64 = hp.dsv4_o_lora_rank;
    const hc_mult: i64 = hp.dsv4_hc_mult;
    const hc_dim = hc_mult * l.n_embd;
    const hc_mix_dim = (2 + hc_mult) * hc_mult;

    // Single-pass hyper-connections collapse with the last FFN pre-mix,
    // and have no hc_head.
    if (!hp.dsv4_hc_single_pass) {
        self.hc_head_fn = try self.createTensor(.{ .tensor = .hc_head_fn, .suffix = "weight" }, &.{ hc_dim, hc_mult }, 0, exc);
        self.hc_head_base = try self.createTensor(.{ .tensor = .hc_head_base, .suffix = "weight" }, &.{hc_mult}, 0, exc);
        self.hc_head_scale = try self.createTensor(.{ .tensor = .hc_head_scale, .suffix = "weight" }, &.{1}, 0, exc);
    }

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.attn_sinks = try self.createTensor(.{ .tensor = .attn_sinks, .suffix = "weight", .bid = i }, &.{l.n_head}, 0, exc);
        layer.wq_a = try self.createTensor(.{ .tensor = .attn_q_a, .suffix = "weight", .bid = i }, &.{ l.n_embd, q_lora_rank }, 0, exc);
        layer.attn_q_a_norm = try self.createTensor(.{ .tensor = .attn_q_a_norm, .suffix = "weight", .bid = i }, &.{q_lora_rank}, 0, exc);
        layer.wq_b = try self.createTensor(.{ .tensor = .attn_q_b, .suffix = "weight", .bid = i }, &.{ q_lora_rank, l.n_head * n_embd_head }, 0, exc);
        layer.wkv = try self.createTensor(.{ .tensor = .attn_kv, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_embd_head }, 0, exc);
        layer.attn_kv_norm = try self.createTensor(.{ .tensor = .attn_kv_norm, .suffix = "weight", .bid = i }, &.{n_embd_head}, 0, exc);
        layer.wo_a = try self.createTensor(.{ .tensor = .attn_out_a, .suffix = "weight", .bid = i }, &.{ @divTrunc(l.n_head * n_embd_head, o_groups), o_lora_rank, o_groups }, llama.loader.tensor_allow_reshape, exc);
        layer.wo_b = try self.createTensor(.{ .tensor = .attn_out_b, .suffix = "weight", .bid = i }, &.{ o_groups * o_lora_rank, l.n_embd }, 0, exc);

        layer.hc_attn_fn = try self.createTensor(.{ .tensor = .hc_attn_fn, .suffix = "weight", .bid = i }, &.{ hc_dim, hc_mix_dim }, 0, exc);
        layer.hc_attn_base = try self.createTensor(.{ .tensor = .hc_attn_base, .suffix = "weight", .bid = i }, &.{hc_mix_dim}, 0, exc);
        layer.hc_attn_scale = try self.createTensor(.{ .tensor = .hc_attn_scale, .suffix = "weight", .bid = i }, &.{3}, 0, exc);
        layer.hc_ffn_fn = try self.createTensor(.{ .tensor = .hc_ffn_fn, .suffix = "weight", .bid = i }, &.{ hc_dim, hc_mix_dim }, 0, exc);
        layer.hc_ffn_base = try self.createTensor(.{ .tensor = .hc_ffn_base, .suffix = "weight", .bid = i }, &.{hc_mix_dim}, 0, exc);
        layer.hc_ffn_scale = try self.createTensor(.{ .tensor = .hc_ffn_scale, .suffix = "weight", .bid = i }, &.{3}, 0, exc);

        layer.ffn_gate_inp = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_expert }, 0, exc);
        layer.ffn_exp_probs_b = try self.createTensor(.{ .tensor = .ffn_exp_probs_b, .suffix = "bias", .bid = i }, &.{l.n_expert}, 0, exc);
        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.ffn_gate_exps = try self.createTensor(.{ .tensor = .ffn_gate_exps, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_exp, l.n_expert }, 0, exc);
        layer.ffn_down_exps = try self.createTensor(.{ .tensor = .ffn_down_exps, .suffix = "weight", .bid = i }, &.{ n_ff_exp, l.n_embd, l.n_expert }, 0, exc);
        layer.ffn_up_exps = try self.createTensor(.{ .tensor = .ffn_up_exps, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_exp, l.n_expert }, 0, exc);

        layer.ffn_gate_shexp = try self.createTensor(.{ .tensor = .ffn_gate_shexp, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_exp * n_expert_shared }, 0, exc);
        layer.ffn_down_shexp = try self.createTensor(.{ .tensor = .ffn_down_shexp, .suffix = "weight", .bid = i }, &.{ n_ff_exp * n_expert_shared, l.n_embd }, 0, exc);
        layer.ffn_up_shexp = try self.createTensor(.{ .tensor = .ffn_up_shexp, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_exp * n_expert_shared }, 0, exc);
    }
}

/// Ports `llama_model_dflash`'s `load_tensors_layers_mistral_large4`
/// (models/dspark.cpp:165 @171527522): the mask embeddings and the dense MLA
/// stages.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on a missing tensor.
pub fn loadTensorsLayersMistralLarge4(self: *llama.model.Model, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;

    const kv_lora_rank: i64 = hp.n_lora_kv;
    const n_embd_head_k_mla: i64 = hp.nEmbdHeadKMla();
    const n_embd_head_v_mla: i64 = hp.nEmbdHeadVMla();
    const n_embd_head_nope = n_embd_head_k_mla - l.n_rot;

    self.dspark_mask_embd = try self.createTensor(.{ .tensor = .dspark_mask_embd, .suffix = "weight" }, &.{ l.n_embd, @as(i64, hp.dflash_block_size) - 1 }, 0, exc);

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.wq = try self.createTensor(.{ .tensor = .attn_q, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_head * n_embd_head_k_mla }, 0, exc);
        layer.wkv_a_mqa = try self.createTensor(.{ .tensor = .attn_kv_a_mqa, .suffix = "weight", .bid = i }, &.{ l.n_embd, kv_lora_rank + l.n_rot }, 0, exc);
        layer.attn_kv_a_norm = try self.createTensor(.{ .tensor = .attn_kv_a_norm, .suffix = "weight", .bid = i }, &.{kv_lora_rank}, 0, exc);
        layer.wk_b = try self.createTensor(.{ .tensor = .attn_k_b, .suffix = "weight", .bid = i }, &.{ n_embd_head_nope, kv_lora_rank, l.n_head }, 0, exc);
        layer.wv_b = try self.createTensor(.{ .tensor = .attn_v_b, .suffix = "weight", .bid = i }, &.{ kv_lora_rank, n_embd_head_v_mla, l.n_head }, 0, exc);
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ l.n_head * n_embd_head_v_mla, l.n_embd }, 0, exc);

        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd }, 0, exc);
        layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
    }
}

/// Ports `llama_model_dflash`'s `build_dspark_inp_block` (models/dspark.cpp:194
/// @171527522): a DSpark block `[anchor, mask_1, ..., mask_k]` per sequence
/// -- slot k > 0 uses mask row k - 1, the anchor its (normed) token
/// embedding. Run by the base layers and the Mistral Large 4 graph.
///
/// Parameters:
/// - `b`: the graph builder.
/// - `model`: the draft.
/// - `inp_tokens`: the batch's token ids.
///
/// Return: the block's input embeddings, `[n_embd, n_tokens]`; a plain
/// embedding lookup when the batch is not a draft block (the graph
/// reserve, say).
pub fn buildDsparkInpBlock(b: *const llama.graph.Builder, model: *const llama.model.Model, inp_tokens: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;

    const n_embd = b.n_embd;
    const n_tokens = b.n_tokens;

    const tok_embd = llama.models.dflash.getTokEmbd(b, model);

    const n_blocks: i64 = b.ubatch.n_seqs_unq;
    const block_drafts: i64 = if (n_blocks > 0) @divTrunc(n_tokens, n_blocks) else 0;

    if (block_drafts == 0 or @rem(n_tokens, n_blocks) != 0 or block_drafts > @as(i64, b.hparams.dflash_block_size)) {
        // Not a draft block (e.g. the graph reserve).
        return llama.impl.llama_c.ggml_get_rows(ctx, tok_embd, inp_tokens);
    }

    var anchors: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, inp_tokens, 1, n_blocks, @as(usize, @intCast(block_drafts)) * inp_tokens.nb[0], 0);
    anchors = llama.impl.llama_c.ggml_get_rows(ctx, tok_embd, llama.impl.llama_c.ggml_cont_1d(ctx, anchors, n_blocks));
    if (model.tok_norm) |w| {
        anchors = b.buildNorm(anchors, w, null, .rms, -1);
    }

    var cur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, anchors, n_embd, 1, n_blocks);
    if (block_drafts > 1) {
        const me = model.dspark_mask_embd.?;
        var masks: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, me, n_embd, block_drafts - 1, 1, me.nb[1], me.nb[2], 0);
        masks = llama.impl.llama_c.ggml_repeat_4d(ctx, llama.impl.llama_c.ggml_cast(ctx, masks, llama.impl.llama_c.GGML_TYPE_F32), n_embd, block_drafts - 1, n_blocks, 1);
        cur = llama.impl.llama_c.ggml_concat(ctx, cur, masks, 1);
    }

    return llama.impl.llama_c.ggml_reshape_2d(ctx, cur, n_embd, n_tokens);
}

/// `std::stoi` on a metadata value. A value with no leading integer, or one
/// past `int`'s range, throws from inside the graph build in the C++, where
/// nothing catches it.
fn stoi(s: [:0]const u8) i64 {
    return switch (stdlib.num.stoi(s)) {
        .ok => |v| v,
        .no_conversion => llama.impl.llama_c.ggml_abort(src, 254, "terminating due to uncaught exception of type std::invalid_argument: stoi: no conversion"),
        .out_of_range => llama.impl.llama_c.ggml_abort(src, 254, "terminating due to uncaught exception of type std::out_of_range: stoi: out of range"),
    };
}

/// `chunk`, a lambda of `build_dspark_markov_head` (models/dspark.cpp:232
/// @171527522): the `k`-th rank-wide third of the joint projection.
fn jointChunk(ctx: *llama.impl.llama_c.ggml_context, joint: *llama.impl.llama_c.ggml_tensor, rank: i64, n_blocks: i64, k: i64) *llama.impl.llama_c.ggml_tensor {
    return llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, joint, rank, n_blocks, joint.nb[1], @as(usize, @intCast(k * rank)) * llama.impl.llama_c.ggml_element_size(joint)));
}

/// What the `state_rows` and `draw` lambdas of `build_dspark_markov_head`
/// capture.
const MarkovDraw = struct {
    b: *const llama.graph.Builder,
    rnn_state: ?*llama.impl.llama_c.ggml_tensor,
    n_blocks: i64,
    block_drafts: i64,
    n_vocab: i64,
    n_embd: i64,
    n_cand: i64,
    inv_temp: ?*llama.impl.llama_c.ggml_tensor = null,
    is_greedy: ?*llama.impl.llama_c.ggml_tensor = null,

    /// `state_rows`, a lambda of `build_dspark_markov_head`
    /// (models/dspark.cpp:232 @171527522): `n_rows` values from
    /// offset `off` of the state at block position `i`, `[n_rows, n_blocks]`.
    fn stateRows(self: *const MarkovDraw, n_rows: i64, off: i64, i: i64) *llama.impl.llama_c.ggml_tensor {
        const ctx = self.b.ctx0;
        const rs = self.rnn_state.?;
        return llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, rs, n_rows, self.n_blocks, @as(usize, @intCast(self.block_drafts)) * rs.nb[1], @as(usize, @intCast(i)) * rs.nb[1] + @as(usize, @intCast(off)) * llama.impl.llama_c.ggml_element_size(rs)));
    }

    /// `draw`, a lambda of `build_dspark_markov_head` (models/dspark.cpp:232
    /// @171527522): the token of block
    /// position `i` drawn from `softmax(top_k(col) * inv_temp)`, as the
    /// backend dist sampler draws it.
    ///
    /// Return: `[n_embd, n_blocks]` packed rows `[token, n_cand, ids,
    /// probs]`, and the next `prev`.
    fn draw(self: *const MarkovDraw, col: *llama.impl.llama_c.ggml_tensor, i: i64) struct { *llama.impl.llama_c.ggml_tensor, *llama.impl.llama_c.ggml_tensor } {
        const ctx = self.b.ctx0;
        const n_cand = self.n_cand;
        const n_blocks = self.n_blocks;

        // [n_cand, n_blocks], unordered.
        var ids: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_top_k(ctx, col, @intCast(n_cand));
        var vals: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, col, 1, self.n_vocab, n_blocks), ids), n_cand, n_blocks);

        // The top-k order can change between runs; sorted by logit, a seed
        // draws the same tokens.
        const order: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_argsort(ctx, vals, llama.impl.llama_c.GGML_SORT_ORDER_DESC);
        ids = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, ids, 1, n_cand, n_blocks), order), n_cand, n_blocks);
        vals = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, vals, 1, n_cand, n_blocks), order), n_cand, n_blocks);

        const probs: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_soft_max(ctx, llama.impl.llama_c.ggml_mul(ctx, vals, self.inv_temp));

        // The index of the first candidate whose cumulative probability
        // passes the uniform.
        const n_over: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_sum_rows(ctx, llama.impl.llama_c.ggml_step(ctx, llama.impl.llama_c.ggml_sub(ctx, llama.impl.llama_c.ggml_cumsum(ctx, probs), self.stateRows(1, 0, i))));
        const idx: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cast(ctx, llama.impl.llama_c.ggml_scale_bias(ctx, llama.impl.llama_c.ggml_clamp(ctx, n_over, 1.0, @floatFromInt(n_cand)), -1.0, @floatFromInt(n_cand)), llama.impl.llama_c.GGML_TYPE_I32);

        const ids_f: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cast(ctx, ids, llama.impl.llama_c.GGML_TYPE_F32);
        const drawn: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, ids_f, 1, n_cand, n_blocks), idx), 1, n_blocks);
        const argmax: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_cast(ctx, llama.impl.llama_c.ggml_argmax(ctx, col), llama.impl.llama_c.GGML_TYPE_F32), 1, n_blocks);

        // Greedy keeps the exact argmax.
        const tok: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, drawn, llama.impl.llama_c.ggml_mul(ctx, self.is_greedy, llama.impl.llama_c.ggml_sub(ctx, argmax, drawn)));
        const next: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cast(ctx, llama.impl.llama_c.ggml_reshape_1d(ctx, tok, n_blocks), llama.impl.llama_c.GGML_TYPE_I32);

        const k_col: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, 1, n_blocks), @floatFromInt(n_cand));
        const row: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_concat(ctx, tok, k_col, 0), ids_f, 0), probs, 0);
        return .{ llama.impl.llama_c.ggml_pad(ctx, row, @intCast(self.n_embd - row.ne[0]), 0, 0, 0), next };
    }
};

/// Ports `build_dspark_markov_head` (models/dspark.cpp:232 @171527522):
/// DSpark's Markov bias on the draft logits, chained through each block's
/// positions, and the confidence head beside it, which is optional. With a
/// joint projection the head is a gated RNN whose state is carried across
/// the positions, which reads `hidden`. `rnn_state` is the per-token state
/// of the Inkling2 RNN head (see `llama_batch_ext_select_n_embd_state`): the
/// anchor row is f_rnn, an extra RNN input, and draft row i is
/// `[uniform | 1/temp | 0...]` of its draw; each step then draws its token
/// at 1/temp (0: argmax) and packs `[token, k, ids, probs]` into h_nextn.
/// `softcap_after_bias` softcaps `base + bias` instead of leaving the logits
/// uncapped.
fn buildDsparkMarkovHead(b: *const llama.graph.Builder, model: *const llama.model.Model, tokens: *llama.impl.llama_c.ggml_tensor, hidden: ?*llama.impl.llama_c.ggml_tensor, rnn_state: ?*llama.impl.llama_c.ggml_tensor, softcap_after_bias: bool) void {
    const ctx = b.ctx0;
    const res = b.res;

    const w1 = model.dspark_markov_w1;
    const w2 = model.dspark_markov_w2;
    llama.impl.assert(w1 != null and w2 != null, src, 239, "w1 && w2 && \"DSpark markov weights not loaded\"");

    // The confidence head is optional.
    const has_conf = model.dspark_conf_proj != null;

    // The RNN head: a gated state carried across block positions.
    const is_rnn = model.dspark_joint_proj != null;
    llama.impl.assert(!is_rnn or hidden != null, src, 246, "!is_rnn || hidden != nullptr");

    // [n_vocab, n_tokens]
    const base = res.t_logits.?;
    const n_vocab = base.ne[0];
    const n_tok = base.ne[1];

    const it = model.gguf_kv.get("dflash.block_size");
    llama.impl.assert(it != null, src, 253, "it != model.gguf_kv.end() && \"DSpark draft requires 'dflash.block_size' in GGUF metadata\"");
    const block_size = stoi(it.?.*);
    llama.impl.assert(block_size > 0, src, 255, "block_size > 0");

    // The bonus anchor of SpecForge's exports: slot 0 is a bonus token, not
    // a prediction slot.
    const it_anchor = model.gguf_kv.get("dflash.sample_from_anchor");
    const sample_from_anchor = it_anchor == null or std.mem.eql(u8, it_anchor.?.*, "true");
    const i_draft_beg: i64 = if (sample_from_anchor) 0 else 1;

    const n_blocks: i64 = b.ubatch.n_seqs_unq;
    llama.impl.assert(n_blocks > 0 and @rem(n_tok, n_blocks) == 0, src, 263, "n_blocks > 0 && n_tok % n_blocks == 0 && \"DSpark markov head requires equal-size blocks\"");
    // The tokens per block in this ubatch at run time (the anchor and the
    // drafted positions), bounded by the training block_size.
    const block_drafts = @divTrunc(n_tok, n_blocks);
    if (block_drafts > block_size) {
        return;
    }

    // The anchor (the last committed) token of every block: token 0 of
    // each, a strided view.
    const token_stride: usize = @as(usize, @intCast(block_drafts)) * tokens.nb[0];
    const base_stride: usize = @as(usize, @intCast(block_drafts)) * base.nb[1];

    var prev: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, tokens, 1, n_blocks, token_stride, 0);
    prev = llama.impl.llama_c.ggml_cont_1d(ctx, prev, n_blocks);

    const n_embd: i64 = b.hparams.n_embd;

    var dr: MarkovDraw = .{
        .b = b,
        .rnn_state = rnn_state,
        .n_blocks = n_blocks,
        .block_drafts = block_drafts,
        .n_vocab = n_vocab,
        .n_embd = n_embd,
        .n_cand = 0,
    };

    // [n_embd, n_blocks]
    var f_rnn: ?*llama.impl.llama_c.ggml_tensor = null;
    if (rnn_state) |rs| {
        // The anchor row holds f_rnn, so it cannot be a draft row.
        llama.impl.assert(!has_conf and !sample_from_anchor and rs.ne[0] == n_embd, src, 290, "!has_conf && !sample_from_anchor && rnn_state->ne[0] == n_embd");
        f_rnn = dr.stateRows(n_embd, 0, 0);
        if (block_drafts > i_draft_beg) {
            // [1, n_blocks]
            dr.inv_temp = dr.stateRows(1, 1, i_draft_beg);
            // [1, n_blocks], 1 when inv_temp is 0.
            dr.is_greedy = llama.impl.llama_c.ggml_scale_bias(ctx, llama.impl.llama_c.ggml_step(ctx, dr.inv_temp), -1.0, 1.0);
        }
    }

    // The draws keep the top n_cand candidates; the verifier's q is their
    // distribution.
    dr.n_cand = @min(64, n_vocab);
    llama.impl.assert(rnn_state == null or 2 + 2 * dr.n_cand <= n_embd, src, 300, "!rnn_state || 2 + 2*n_cand <= n_embd");

    const softcap: f32 = if (softcap_after_bias) b.hparams.f_final_logit_softcapping else 0.0;

    var cat: ?*llama.impl.llama_c.ggml_tensor = null;
    var cat_conf: ?*llama.impl.llama_c.ggml_tensor = null;
    var cat_draw: ?*llama.impl.llama_c.ggml_tensor = null;

    if (!sample_from_anchor) {
        // The bonus anchor slot: its logits pass through unbiased, and the
        // (unread) confidence column is padding.
        cat = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, base, n_vocab, n_blocks, base_stride, 0));
        if (has_conf) {
            cat_conf = llama.impl.llama_c.ggml_sigmoid(ctx, llama.impl.llama_c.ggml_view_2d(ctx, base, 1, n_blocks, base_stride, 0));
        }
        if (rnn_state != null) {
            cat_draw = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_embd, n_blocks), 0.0);
        }
    }

    var state: ?*llama.impl.llama_c.ggml_tensor = null; // [R, n_blocks]

    // Upstream's TODO: without rnn_state the in-graph chain is greedy
    // (argmax); the sampling parameters affect only the final token pick,
    // not the Markov conditioning path.
    var i = i_draft_beg;
    while (i < block_drafts) : (i += 1) {
        // [R, n_blocks]
        const w1_prev: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_get_rows(ctx, w1, prev);
        var markov: *llama.impl.llama_c.ggml_tensor = w1_prev;

        if (is_rnn) {
            const rank = w1_prev.ne[0];
            if (state == null) {
                state = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, rank, n_blocks), 0.0);
            }

            const hid = hidden.?;
            const hidden_i: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, hid, hid.ne[0], n_blocks, @as(usize, @intCast(block_drafts)) * hid.nb[1], @as(usize, @intCast(i)) * hid.nb[1]);
            var joint: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_concat(ctx, state, w1_prev, 0), llama.impl.llama_c.ggml_cont(ctx, hidden_i), 0);
            if (f_rnn) |f| {
                joint = llama.impl.llama_c.ggml_concat(ctx, joint, f, 0);
            }
            // [3R, n_blocks]
            joint = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul_mat(ctx, model.dspark_joint_proj, joint), model.dspark_joint_proj_b);

            const gate: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_sigmoid(ctx, jointChunk(ctx, joint, rank, n_blocks, 0));
            const cand: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_tanh(ctx, jointChunk(ctx, joint, rank, n_blocks, 1));

            // state = gate * state + (1 - gate) * cand
            state = llama.impl.llama_c.ggml_add(ctx, cand, llama.impl.llama_c.ggml_mul(ctx, gate, llama.impl.llama_c.ggml_sub(ctx, state, cand)));
            markov = llama.impl.llama_c.ggml_tanh(ctx, jointChunk(ctx, joint, rank, n_blocks, 2));
        }

        // [n_vocab_draft, n_blocks]
        var bias: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(w2.?, markov, model.dspark_markov_w2_s);
        if (model.dspark_markov_w2_b) |w2_b| {
            bias = llama.impl.llama_c.ggml_add(ctx, bias, w2_b);
        }
        if (model.d2t) |d2t| {
            // A reduced draft vocabulary: the bias scattered to the target
            // rows (base is -inf on the others).
            const n_draft_vocab = bias.ne[0];
            const full: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_3d(ctx, llama.impl.llama_c.GGML_TYPE_F32, 1, n_vocab, n_blocks), 0.0);
            bias = llama.impl.llama_c.ggml_set_rows(ctx, full, llama.impl.llama_c.ggml_reshape_3d(ctx, bias, 1, n_draft_vocab, n_blocks), llama.impl.llama_c.ggml_reshape_3d(ctx, d2t, n_draft_vocab, 1, 1));
            bias = llama.impl.llama_c.ggml_reshape_2d(ctx, bias, n_vocab, n_blocks);
        }

        // Position i of every block, a strided view: [n_vocab, n_blocks].
        const base_i: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, base, n_vocab, n_blocks, base_stride, @as(usize, @intCast(i)) * base.nb[1]);
        var col: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, base_i, bias);
        if (softcap > 0.0) {
            col = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_tanh(ctx, llama.impl.llama_c.ggml_scale(ctx, col, 1.0 / softcap)), softcap);
        }

        cat = if (cat) |x| llama.impl.llama_c.ggml_concat(ctx, x, col, 1) else col;

        if (has_conf) {
            // The confidence head's input, which predicts each position's
            // acceptance: [n_embd, n_tok].
            const conf_inp = res.t_embd.?;
            // conf(i) = sigmoid(conf_proj . [conf_inp(i); markov_w1[prev(i)]] + b),
            // [1, n_blocks].
            const conf_inp_i: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, conf_inp, conf_inp.ne[0], n_blocks, @as(usize, @intCast(block_drafts)) * conf_inp.nb[1], @as(usize, @intCast(i)) * conf_inp.nb[1]);
            const feat: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_cont(ctx, conf_inp_i), markov, 0);
            var conf: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, model.dspark_conf_proj, feat);
            if (model.dspark_conf_proj_b) |pb| {
                conf = llama.impl.llama_c.ggml_add(ctx, conf, pb);
            }
            conf = llama.impl.llama_c.ggml_sigmoid(ctx, conf);

            cat_conf = if (cat_conf) |x| llama.impl.llama_c.ggml_concat(ctx, x, conf, 1) else conf;
        }

        if (rnn_state != null) {
            const packed_, const next = dr.draw(col, i);
            prev = next;
            cat_draw = if (cat_draw) |x| llama.impl.llama_c.ggml_concat(ctx, x, packed_, 1) else packed_;
        } else if (i + 1 < block_drafts) {
            prev = llama.impl.llama_c.ggml_argmax(ctx, col);
        }
    }

    if (cat_draw) |cd| {
        // Position-major like cat; the ubatch's block-major order is
        // restored.
        var draws: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, cd, n_embd, n_blocks, block_drafts);
        draws = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, draws, 0, 2, 1, 3));
        const h: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, draws, n_embd, n_tok);
        res.t_h_nextn = h;
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, h);
    }

    // cat is position-major; the ubatch's block-major order is restored.
    var out: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, cat.?, n_vocab, n_blocks, block_drafts);
    // [n_vocab, block_drafts, n_blocks]
    out = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, out, 0, 2, 1, 3));
    out = llama.impl.llama_c.ggml_reshape_2d(ctx, out, n_vocab, n_tok);

    if (has_conf) {
        var conf: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, cat_conf.?, 1, n_blocks, block_drafts);
        conf = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, conf, 0, 2, 1, 3));
        conf = llama.impl.llama_c.ggml_reshape_2d(ctx, conf, 1, n_tok);

        // The [1, n_tok] confidences broadcast to n_embd-wide rows, so
        // llama_get_embeddings_nextn can carry them.
        conf = llama.impl.llama_c.ggml_repeat(ctx, conf, res.t_embd);
        res.t_h_nextn = conf;
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, conf);
    }

    res.t_logits = out;
    llama.impl.llama_c.ggml_build_forward_expand(b.gf, out);
}

/// Ports the constructor of `llama_model_dflash`'s `graph_dspark`
/// (models/dspark.cpp:457 @171527522): the DSpark decoder on the plain
/// backbone, the cache injection of an embedding batch, or a token batch
/// through the layers to the logits and the Markov head. The Inkling2 RNN
/// head's state arrives as the state embedding of the block's tokens.
///
/// Parameters:
/// - `model`: the draft.
/// - `b`: the graph builder.
///
/// Return: nothing; the graph is built into `b`.
pub fn buildGraphDspark(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const g = llama.models.dflash.GraphBase.init(model, b);
    b.ubatch.assertEmbdOrToken(src, 458);
    if (b.ubatch.embd != null or b.ubatch.embd_row != null) {
        _ = g.buildInject();
        return;
    }

    var inp_tokens: *llama.impl.llama_c.ggml_tensor = undefined;
    var rnn_state: ?*llama.impl.llama_c.ggml_tensor = null;
    if (hp.dspark_f_rnn and b.ubatch.embd_state != null) {
        inp_tokens = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, b.n_tokens);
        llama.impl.llama_c.ggml_set_input(inp_tokens);
        b.res.t_inp_tokens = inp_tokens;

        const inp = std.heap.c_allocator.create(llama.graph.InpEmbdH) catch oom();
        inp.* = .{ .n_embd = b.n_embd, .n_embd_state = b.n_embd };
        inp.tokens = inp_tokens;
        inp.h = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, b.n_embd, b.n_tokens);
        llama.impl.llama_c.ggml_set_input(inp.h);
        rnn_state = inp.h;
        _ = b.res.addInput(llama.graph.InpEmbdH, inp);
    } else {
        inp_tokens = g.buildInpTokens();
    }

    // The whole block shares the mask row of its first query (the anchor).
    if (model.dspark_mask_embd != null and g.use_iswa) {
        g.inp_attn_iswa.?.self_attn_mask_swa.block_uniform = true;
    }

    const cur = g.buildLayers(inp_tokens);

    _ = g.buildLogits(cur);

    // The draft logits biased by the Markov head.
    if (!hp.dspark_f_rnn) {
        buildDsparkMarkovHead(b, model, inp_tokens, null, null, false);
    } else if (rnn_state != null) {
        buildDsparkMarkovHead(b, model, inp_tokens, cur, rnn_state, true);
    }
}

/// Ports the constructor of `llama_model_dflash`'s `graph_dsv4`
/// (models/dspark.cpp:502 @171527522): the DeepSeek-V4 DSpark decoder, in
/// the same two modes as the DFlash one. An embedding batch is the
/// encoder's fused target features: each stage projects them through its
/// `wkv` and writes K into the draft's ring cache. A token batch is a noise
/// block through the full DeepSeek-V4 stages -- hyper-connections, MLA
/// attention, a mixture of experts -- then the Markov and confidence heads.
/// It derives from DeepSeek-V4's graph without building that graph, using
/// only its builders.
///
/// Parameters:
/// - `model`: the draft.
/// - `b`: the graph builder.
///
/// Return: nothing; the graph is built into `b`.
pub fn buildGraphDsv4(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_embd_head: i64 = hp.nEmbdHeadK(0);
    const n_embd_head_rope: i64 = hp.nRot(0);
    const n_embd_head_nope = n_embd_head - n_embd_head_rope;

    const inp_pos = b.buildInpPos();

    const inp_attn = b.buildAttnInpKIswa();

    // KV cache injection: the fused target features from the encoder.
    b.ubatch.assertEmbdOrToken(src, 513);
    if (b.ubatch.embd != null or b.ubatch.embd_row != null) {
        const inp_g = llama.models.dflash.buildInjectInp(b, model);
        b.cb(inp_g, "inp_g_embeddings", -1);

        var il: c_int = 0;
        while (il < b.n_layer) : (il += 1) {
            const layer = &model.layers[@intCast(il)];

            // The main track's KV, kv_norm(wkv(main_x)), RoPE'd on its
            // trailing dimensions with the same parameters as the
            // uncompressed layers in build_attention_impl.
            var kv = b.buildLoraMm(layer.wkv.?, inp_g, null);
            kv = b.buildNorm(kv, layer.attn_kv_norm, null, .rms, il);
            kv = llama.impl.llama_c.ggml_reshape_3d(ctx, kv, n_embd_head, 1, b.n_tokens);

            kv = llama.impl.llama_c.ggml_rope_ext(ctx, kv, inp_pos, null, @intCast(n_embd_head_rope), b.rope_type, 0, b.freq_base, 1.0, 0.0, 1.0, 0.0, 0.0);
            kv = llama.impl.llama_c.ggml_rope_set_offset(kv, @intCast(n_embd_head_nope));
            b.cb(kv, "kv_injected", il);

            if (inp_attn.self_k_rot_swa[@intCast(il)]) |r| {
                kv = llama.graph.mulMatHadamard(ctx, kv, r);
            }
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, inp_attn.mctx.getSwa().cpyK(ctx, kv, inp_attn.getKIdxsSwa(), il));
        }

        b.res.t_embd = inp_g;

        llama.impl.llama_c.ggml_build_forward_expand(b.gf, inp_g);
        return;
    }

    const tok_embd = llama.models.dflash.getTokEmbd(b, model);

    const inp = std.heap.c_allocator.create(llama.graph.InpEmbd) catch oom();
    inp.* = .{ .n_embd = b.n_embd };

    inp.tokens = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, b.n_tokens);
    llama.impl.llama_c.ggml_set_input(inp.tokens);

    const inp_tokens = inp.tokens.?;

    var inpL: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_get_rows(ctx, tok_embd, inp.tokens);
    b.cb(inpL, "inp_noise_embd", -1);

    _ = b.res.addInput(llama.graph.InpEmbd, inp);

    const hc: i64 = hp.dsv4_hc_mult;
    inpL = llama.impl.llama_c.ggml_reshape_3d(ctx, inpL, b.n_embd, 1, b.n_tokens);
    inpL = llama.impl.llama_c.ggml_repeat_4d(ctx, inpL, b.n_embd, hc, b.n_tokens, 1);
    b.cb(inpL, "hc_init", -1);

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];

        var residual = inpL;
        const attn_hc = llama.models.deepseek4.buildHcPre(b, inpL, layer.hc_attn_fn.?, layer.hc_attn_scale.?, layer.hc_attn_base.?, il);
        var cur = attn_hc.cur;
        b.cb(cur, "hc_attn_pre", il);

        cur = b.buildNorm(cur, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        cur = llama.models.deepseek4.buildAttention(b, model, .{ .mtp = inp_attn }, cur, inp_pos, il);

        inpL = llama.models.deepseek4.buildHcPost(b, cur, residual, attn_hc.post, attn_hc.comb, il);
        b.cb(inpL, "hc_attn_post", il);

        residual = inpL;
        const ffn_hc = llama.models.deepseek4.buildHcPre(b, inpL, layer.hc_ffn_fn.?, layer.hc_ffn_scale.?, layer.hc_ffn_base.?, il);
        cur = ffn_hc.cur;
        b.cb(cur, "hc_ffn_pre", il);

        cur = b.buildNorm(cur, layer.ffn_norm, null, .rms, il);
        b.cb(cur, "ffn_norm", il);

        const moe_out = b.buildMoeFfn(cur, .{
            .gate_inp = layer.ffn_gate_inp,
            .up_exps = layer.ffn_up_exps,
            .gate_exps = layer.ffn_gate_exps,
            .down_exps = layer.ffn_down_exps.?,
            .exp_probs_b = layer.ffn_exp_probs_b,
            .n_expert = b.n_expert,
            .n_expert_used = hp.nExpertUsed(0),
            .type_op = .silu,
            .norm_w = hp.expert_weights_norm,
            .w_scale = hp.expert_weights_scale,
            .gating_op = @fromBackingInt(hp.expert_gating_func),
        }, il);
        b.cb(moe_out, "ffn_moe_out", il);

        const ffn_shexp = b.buildFfn(cur, layer.ffn_up_shexp, null, null, layer.ffn_gate_shexp, null, null, layer.ffn_down_shexp, null, null, null, .silu, .par, il);
        b.cb(ffn_shexp, "ffn_shexp", il);

        cur = llama.impl.llama_c.ggml_add(ctx, moe_out, ffn_shexp);
        b.cb(cur, "ffn_out", il);

        inpL = llama.models.deepseek4.buildHcPost(b, cur, residual, ffn_hc.post, ffn_hc.comb, il);
        b.cb(inpL, "l_out", il);
    }

    var cur = llama.models.deepseek4.buildHcHead(b, inpL, model.hc_head_fn.?, model.hc_head_scale.?, model.hc_head_base.?);
    b.cb(cur, "hc_head", -1);

    // The confidence head's input: the reference scores the collapsed
    // hidden state before the norm.
    b.res.t_embd = cur;

    cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);
    b.cb(cur, "result_norm", -1);

    const head = llama.models.dflash.getLmHead(b, model);
    cur = b.buildLoraMm(head.output, cur, head.output_s);
    b.cb(cur, "result_output", -1);
    b.res.t_logits = cur;

    if (model.dspark_markov_w1 != null) {
        buildDsparkMarkovHead(b, model, inp_tokens, null, null, false);
    }
}

/// The `rope` lambda of `graph_dsv41`'s constructor (models/dspark.cpp:646
/// @171527522): the ratio-0 layers' plain
/// RoPE at `rope_theta`, without YaRN (`original_seq_len` 0).
fn dsv41Rope(b: *const llama.graph.Builder, t_: *llama.impl.llama_c.ggml_tensor, inp_pos: *llama.impl.llama_c.ggml_tensor, n_embd_head_rope: i64, n_embd_head_nope: i64) *llama.impl.llama_c.ggml_tensor {
    const t: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_rope_ext(b.ctx0, t_, inp_pos, null, @intCast(n_embd_head_rope), b.rope_type, 0, b.freq_base, 1.0, 0.0, 1.0, 0.0, 0.0);
    return llama.impl.llama_c.ggml_rope_set_offset(t, @intCast(n_embd_head_nope));
}

/// Ports the constructor of `llama_model_dflash`'s `graph_dsv41`
/// (models/dspark.cpp:646 @171527522): the DeepSeek-V4.1 DSpark decoder, in
/// two modes by batch type as `graph_dsv4` has. An embedding batch writes
/// every stage's `kv_norm(wkv(main_proj(target features)))` into its window
/// ring; a token batch runs `[anchor, noise...]` through the stages with
/// single-pass hyper-connections and no per-head Q norm.
///
/// Parameters:
/// - `model`: the draft.
/// - `b`: the graph builder.
///
/// Return: nothing; the graph is built into `b`.
pub fn buildGraphDsv41(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_embd_head: i64 = hp.nEmbdHeadK(0);
    const n_embd_head_rope: i64 = hp.nRot(0);
    const n_embd_head_nope = n_embd_head - n_embd_head_rope;

    llama.impl.assert(hp.dsv4_hc_single_pass, src, 652, "hparams.dsv4_hc_single_pass");

    const inp_pos = b.buildInpPos();

    const inp_attn = b.buildAttnInpKIswa();

    b.ubatch.assertEmbdOrToken(src, 665);
    if (b.ubatch.embd != null or b.ubatch.embd_row != null) {
        const inp_g = llama.models.dflash.buildInjectInp(b, model);
        b.cb(inp_g, "main_x", -1);

        var il: c_int = 0;
        while (il < b.n_layer) : (il += 1) {
            const layer = &model.layers[@intCast(il)];

            var kv = b.buildLoraMm(layer.wkv.?, inp_g, null);
            kv = b.buildNorm(kv, layer.attn_kv_norm, null, .rms, il);
            kv = llama.impl.llama_c.ggml_reshape_3d(ctx, kv, n_embd_head, 1, b.n_tokens);
            kv = dsv41Rope(b, kv, inp_pos, n_embd_head_rope, n_embd_head_nope);
            b.cb(kv, "kv_injected", il);

            if (inp_attn.self_k_rot_swa[@intCast(il)]) |r| {
                kv = llama.graph.mulMatHadamard(ctx, kv, r);
            }
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, inp_attn.mctx.getSwa().cpyK(ctx, kv, inp_attn.getKIdxsSwa(), il));
        }

        b.res.t_embd = inp_g;

        llama.impl.llama_c.ggml_build_forward_expand(b.gf, inp_g);
        return;
    }

    const tok_embd = llama.models.dflash.getTokEmbd(b, model);

    const inp = std.heap.c_allocator.create(llama.graph.InpEmbd) catch oom();
    inp.* = .{ .n_embd = b.n_embd };

    inp.tokens = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, b.n_tokens);
    llama.impl.llama_c.ggml_set_input(inp.tokens);

    const inp_tokens = inp.tokens.?;

    var inpL: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_get_rows(ctx, tok_embd, inp.tokens);
    b.cb(inpL, "inp_noise_embd", -1);

    _ = b.res.addInput(llama.graph.InpEmbd, inp);

    const hc: i64 = hp.dsv4_hc_mult;
    const n_groups: i64 = hp.dsv4_o_group_count;
    const n_heads_group = @divTrunc(b.n_head, n_groups);
    const o_lora_rank: i64 = hp.dsv4_o_lora_rank;
    const o_group_dim = n_heads_group * n_embd_head;
    const kq_scale: f32 = 1.0 / stdlib.libm.sqrtfInt(n_embd_head);

    llama.impl.assert(n_embd_head == b.n_embd_head_v, src, 712, "n_embd_head == n_embd_head_v");
    llama.impl.assert(@rem(b.n_head, n_groups) == 0, src, 713, "n_head % n_groups == 0");

    inpL = llama.impl.llama_c.ggml_reshape_3d(ctx, inpL, b.n_embd, 1, b.n_tokens);
    inpL = llama.impl.llama_c.ggml_repeat_4d(ctx, inpL, b.n_embd, hc, b.n_tokens, 1);
    b.cb(inpL, "hc_init", -1);

    // The whole block shares the mask row of its first query (the anchor).
    inp_attn.self_attn_mask_swa.block_uniform = true;

    var pre_prev: ?*llama.impl.llama_c.ggml_tensor = null;

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];

        var residual = inpL;
        const attn_mix = llama.models.deepseek4.buildHcMixes(b, inpL, layer.hc_attn_fn.?, layer.hc_attn_scale.?, layer.hc_attn_base.?, il);

        var cur: *llama.impl.llama_c.ggml_tensor = undefined;
        if (pre_prev) |pre| {
            cur = llama.models.deepseek4.buildHcPreWeighted(b, inpL, pre, il);
        } else {
            // The identity pre-mix of the first stage: copy 0.
            cur = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, inpL, b.n_embd, b.n_tokens, inpL.nb[2], 0));
        }
        b.cb(cur, "hc_attn_pre", il);

        cur = b.buildNorm(cur, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        // The non-causal draft context: block queries see the main-KV ring
        // plus every block key.
        {
            var qr = b.buildLoraMm(layer.wq_a.?, cur, null);
            qr = b.buildNorm(qr, layer.attn_q_a_norm, null, .rms, il);
            b.cb(qr, "qr_norm", il);

            var q = b.buildLoraMm(layer.wq_b.?, qr, null);
            q = llama.impl.llama_c.ggml_reshape_3d(ctx, q, n_embd_head, b.n_head, b.n_tokens);
            q = dsv41Rope(b, q, inp_pos, n_embd_head_rope, n_embd_head_nope);
            b.cb(q, "q", il);

            var kv = b.buildLoraMm(layer.wkv.?, cur, null);
            kv = b.buildNorm(kv, layer.attn_kv_norm, null, .rms, il);
            kv = llama.impl.llama_c.ggml_reshape_3d(ctx, kv, n_embd_head, 1, b.n_tokens);
            kv = dsv41Rope(b, kv, inp_pos, n_embd_head_rope, n_embd_head_nope);
            b.cb(kv, "kv", il);

            var out = b.buildAttn(inp_attn, null, null, null, q, kv, kv, null, layer.attn_sinks, null, kq_scale, il);
            b.cb(out, "attn_raw", il);

            out = llama.impl.llama_c.ggml_reshape_3d(ctx, out, n_embd_head, b.n_head, b.n_tokens);
            out = llama.impl.llama_c.ggml_rope_ext_back(ctx, out, inp_pos, null, @intCast(n_embd_head_rope), b.rope_type, 0, b.freq_base, 1.0, 0.0, 1.0, 0.0, 0.0);
            out = llama.impl.llama_c.ggml_rope_set_offset(out, @intCast(n_embd_head_nope));
            b.cb(out, "attn_derope", il);

            out = llama.impl.llama_c.ggml_reshape_3d(ctx, out, o_group_dim, n_groups, b.n_tokens);
            out = llama.impl.llama_c.ggml_permute(ctx, out, 0, 2, 1, 3);
            var oa: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, layer.wo_a, out);
            b.cb(oa, "attn_wo_a", il);
            oa = llama.impl.llama_c.ggml_permute(ctx, oa, 0, 2, 1, 3);
            oa = llama.impl.llama_c.ggml_cont_2d(ctx, oa, o_lora_rank * n_groups, b.n_tokens);

            cur = b.buildLoraMm(layer.wo_b.?, oa, null);
            b.cb(cur, "attn_out", il);
        }

        inpL = llama.models.deepseek4.buildHcPost(b, cur, residual, attn_mix.post, attn_mix.comb, il);
        b.cb(inpL, "hc_attn_post", il);

        residual = inpL;
        const ffn_mix = llama.models.deepseek4.buildHcMixes(b, inpL, layer.hc_ffn_fn.?, layer.hc_ffn_scale.?, layer.hc_ffn_base.?, il);
        pre_prev = ffn_mix.pre;

        cur = llama.models.deepseek4.buildHcPreWeighted(b, inpL, attn_mix.pre, il);
        b.cb(cur, "hc_ffn_pre", il);

        cur = b.buildNorm(cur, layer.ffn_norm, null, .rms, il);
        b.cb(cur, "ffn_norm", il);

        const moe_out = b.buildMoeFfn(cur, .{
            .gate_inp = layer.ffn_gate_inp,
            .up_exps = layer.ffn_up_exps,
            .gate_exps = layer.ffn_gate_exps,
            .down_exps = layer.ffn_down_exps.?,
            .exp_probs_b = layer.ffn_exp_probs_b,
            .n_expert = b.n_expert,
            .n_expert_used = hp.nExpertUsed(0),
            .type_op = .silu,
            .norm_w = hp.expert_weights_norm,
            .w_scale = hp.expert_weights_scale,
            .gating_op = @fromBackingInt(hp.expert_gating_func),
        }, il);
        b.cb(moe_out, "ffn_moe_out", il);

        const ffn_shexp = b.buildFfn(cur, layer.ffn_up_shexp, null, null, layer.ffn_gate_shexp, null, null, layer.ffn_down_shexp, null, null, null, .silu, .par, il);
        b.cb(ffn_shexp, "ffn_shexp", il);

        cur = llama.impl.llama_c.ggml_add(ctx, moe_out, ffn_shexp);
        b.cb(cur, "ffn_out", il);

        inpL = llama.models.deepseek4.buildHcPost(b, cur, residual, ffn_mix.post, ffn_mix.comb, il);

        const l_out: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, inpL, b.n_embd * hc, b.n_tokens);
        b.cb(l_out, "l_out", il);
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, l_out);
    }

    // No hc_head: collapse with the last FFN's pre-mix.
    var cur = llama.models.deepseek4.buildHcPreWeighted(b, inpL, pre_prev.?, -1);
    b.cb(cur, "hc_out", -1);

    // The confidence head takes the un-normed collapsed state.
    b.res.t_embd = cur;

    cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);
    b.cb(cur, "result_norm", -1);

    const head = llama.models.dflash.getLmHead(b, model);
    cur = b.buildLoraMm(head.output, cur, head.output_s);
    b.cb(cur, "result_output", -1);
    b.res.t_logits = cur;

    if (model.dspark_markov_w1 != null) {
        buildDsparkMarkovHead(b, model, inp_tokens, null, null, false);
    }
}

/// `rope`, a lambda of `graph_mistral_large4`'s constructor
/// (models/dspark.cpp:849 @171527522): plain RoPE, no LeRoPE in the draft.
fn ml4Rope(b: *const llama.graph.Builder, t: *llama.impl.llama_c.ggml_tensor, inp_pos: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
    return llama.impl.llama_c.ggml_rope_ext(b.ctx0, t, inp_pos, null, @intCast(b.n_rot), b.rope_type, b.n_ctx_orig, b.freq_base, b.freq_scale, b.ext_factor, b.attn_factor, b.beta_fast, b.beta_slow);
}

/// `build_kv`, a lambda of `graph_mistral_large4`'s constructor
/// (models/dspark.cpp:849 @171527522): the latent K of `x` with its roped
/// part, and the normalized latent alone.
fn ml4BuildKv(model: *const llama.model.Model, b: *const llama.graph.Builder, x: *llama.impl.llama_c.ggml_tensor, inp_pos: *llama.impl.llama_c.ggml_tensor, il: c_int) struct { *llama.impl.llama_c.ggml_tensor, *llama.impl.llama_c.ggml_tensor } {
    const ctx = b.ctx0;
    const layer = &model.layers[@intCast(il)];
    const kv_lora_rank: i64 = b.hparams.n_lora_kv;
    const n_rot = b.n_rot;

    const kv_cmpr_pe: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, layer.wkv_a_mqa, x);
    b.cb(kv_cmpr_pe, "kv_cmpr_pe", il);

    var kv_cmpr: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, kv_cmpr_pe, kv_lora_rank, b.n_tokens, llama.impl.llama_c.ggml_row_size(kv_cmpr_pe.type, kv_lora_rank + n_rot), 0);
    kv_cmpr = b.buildNorm(kv_cmpr, layer.attn_kv_a_norm, null, .rms, il);
    kv_cmpr = llama.impl.llama_c.ggml_reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, b.n_tokens);
    b.cb(kv_cmpr, "kv_cmpr", il);

    var k_pe: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, kv_cmpr_pe, n_rot, 1, b.n_tokens, llama.impl.llama_c.ggml_row_size(kv_cmpr_pe.type, kv_lora_rank + n_rot), llama.impl.llama_c.ggml_row_size(kv_cmpr_pe.type, kv_lora_rank + n_rot), llama.impl.llama_c.ggml_row_size(kv_cmpr_pe.type, kv_lora_rank));
    k_pe = ml4Rope(b, k_pe, inp_pos);
    b.cb(k_pe, "k_pe", il);

    return .{ llama.impl.llama_c.ggml_concat(ctx, kv_cmpr, k_pe, 0), kv_cmpr };
}

/// Ports the constructor of `llama_model_dflash`'s `graph_mistral_large4`
/// (models/dspark.cpp:849 @171527522): the Mistral Large 4 DSpark, dense MLA
/// stages in two modes like `graph_dsv41` -- an embeddings batch writes the
/// latent K of `target_norm(fc(features))` to the cache, with no attention
/// norm; a token batch decodes the `[anchor, mask_1, ...]` block, non-causal.
///
/// Parameters:
/// - `model`: the draft.
/// - `b`: the graph builder.
///
/// Return: nothing; the graph is built into `b`.
pub fn buildGraphMistralLarge4(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const kv_lora_rank: i64 = hp.n_lora_kv;
    const n_embd_head_k_mla: i64 = hp.nEmbdHeadKMla();
    const n_embd_head_v_mla: i64 = hp.nEmbdHeadVMla();
    const n_embd_head_nope = n_embd_head_k_mla - b.n_rot;
    const n_head = b.n_head;
    const n_tokens = b.n_tokens;
    const n_embd = b.n_embd;

    const kq_scale: f32 = 1.0 / stdlib.libm.sqrtfInt(n_embd_head_k_mla);

    const inp_pos = b.buildInpPos();

    const inp_attn = b.buildAttnInpKIswa();

    b.ubatch.assertEmbdOrToken(src, 889);
    if (b.ubatch.embd != null or b.ubatch.embd_row != null) {
        const inp_g = llama.models.dflash.buildInjectInp(b, model);
        b.cb(inp_g, "main_x", -1);

        var il: c_int = 0;
        while (il < b.n_layer) : (il += 1) {
            var kv = ml4BuildKv(model, b, inp_g, inp_pos, il)[0];
            b.cb(kv, "kv_injected", il);

            if (inp_attn.self_k_rot_swa[@intCast(il)]) |r| {
                kv = llama.graph.mulMatHadamard(ctx, kv, r);
            }
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, inp_attn.mctx.getSwa().cpyK(ctx, kv, inp_attn.getKIdxsSwa(), il));
        }

        b.res.t_embd = inp_g;

        llama.impl.llama_c.ggml_build_forward_expand(b.gf, inp_g);
        return;
    }

    const inp = std.heap.c_allocator.create(llama.graph.InpEmbd) catch oom();
    inp.* = .{ .n_embd = n_embd };

    inp.tokens = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, n_tokens);
    llama.impl.llama_c.ggml_set_input(inp.tokens);

    const inp_tokens = inp.tokens.?;

    _ = b.res.addInput(llama.graph.InpEmbd, inp);

    var inpL = buildDsparkInpBlock(b, model, inp_tokens);
    b.cb(inpL, "inp_noise_embd", -1);

    // The whole block shares the mask row of its first query (the anchor).
    inp_attn.self_attn_mask_swa.block_uniform = true;

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];

        var cur = b.buildNorm(inpL, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        {
            const q: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, layer.wq, cur);
            b.cb(q, "q", il);

            // {n_embd_head_nope, n_tokens, n_head}
            var q_nope: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, q, n_embd_head_nope, n_head, n_tokens, llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_k_mla), llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_k_mla) * @as(usize, @intCast(n_head)), 0);
            q_nope = llama.impl.llama_c.ggml_permute(ctx, q_nope, 0, 2, 1, 3);

            // {kv_lora_rank, n_head, n_tokens}
            var q_nope_absorbed: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, layer.wk_b, q_nope);
            q_nope_absorbed = llama.impl.llama_c.ggml_permute(ctx, q_nope_absorbed, 0, 2, 1, 3);
            b.cb(q_nope_absorbed, "q_nope_absorbed", il);

            var q_pe: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, q, b.n_rot, n_head, n_tokens, llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_k_mla), llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_k_mla) * @as(usize, @intCast(n_head)), llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_nope));
            q_pe = ml4Rope(b, q_pe, inp_pos);
            b.cb(q_pe, "q_pe", il);

            const Qcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, q_nope_absorbed, q_pe, 0);
            b.cb(Qcur, "Qcur", il);

            const Kcur, const Vcur = ml4BuildKv(model, b, cur, inp_pos, il);
            b.cb(Kcur, "Kcur", il);

            // wv_b applied after the attention, so the K rotation is already undone.
            var out = b.buildAttn(inp_attn, null, null, null, Qcur, Kcur, Vcur, null, null, null, kq_scale, il);
            b.cb(out, "attn_latent", il);

            // {kv_lora_rank, n_tokens, n_head} -> {n_embd_head_v_mla, n_tokens, n_head}
            out = llama.impl.llama_c.ggml_reshape_3d(ctx, out, kv_lora_rank, n_head, n_tokens);
            out = llama.impl.llama_c.ggml_mul_mat(ctx, layer.wv_b, llama.impl.llama_c.ggml_permute(ctx, out, 0, 2, 1, 3));
            out = llama.impl.llama_c.ggml_cont_2d(ctx, llama.impl.llama_c.ggml_permute(ctx, out, 0, 2, 1, 3), n_embd_head_v_mla * n_head, n_tokens);

            cur = b.buildLoraMm(layer.wo.?, out, layer.wo_s);
            b.cb(cur, "attn_out", il);
        }

        const ffn_inp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, cur, inpL);
        b.cb(ffn_inp, "ffn_inp", il);

        cur = b.buildNorm(ffn_inp, layer.ffn_norm, null, .rms, il);
        b.cb(cur, "ffn_norm", il);

        cur = b.buildFfn(cur, layer.ffn_up, null, null, layer.ffn_gate, null, null, layer.ffn_down, null, null, null, .silu, .par, il);
        b.cb(cur, "ffn_out", il);

        inpL = llama.impl.llama_c.ggml_add(ctx, cur, ffn_inp);
        b.cb(inpL, "l_out", il);
    }

    const cur = b.buildNorm(inpL, model.output_norm, null, .rms, -1);
    b.cb(cur, "result_norm", -1);
    b.res.t_embd = cur;

    const head = llama.models.dflash.getLmHead(b, model);
    var logits = b.buildLoraMm(head.output, cur, head.output_s);

    // The softcap does not apply to the Markov bias.
    if (hp.f_final_logit_softcapping != 0.0) {
        logits = llama.impl.llama_c.ggml_scale(ctx, logits, 1.0 / hp.f_final_logit_softcapping);
        logits = llama.impl.llama_c.ggml_tanh(ctx, logits);
        logits = llama.impl.llama_c.ggml_scale(ctx, logits, hp.f_final_logit_softcapping);
    }
    b.cb(logits, "result_output", -1);
    b.res.t_logits = logits;

    if (model.dspark_markov_w1 != null) {
        buildDsparkMarkovHead(b, model, inp_tokens, cur, null, false);
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
