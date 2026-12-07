//! DFlash: a block-diffusion speculative-decoding draft over its target
//! model's hidden features, and its heads: DFlash2 (a conv around each block
//! and a transition selector), DSpark (a Markov head and a confidence head)
//! and LiliCorr (a lattice scorer).
//!
//! The encoder fuses the target's chosen layers through `fc` and a norm.
//! The decoder runs in one of two modes, chosen by the batch: given those
//! fused features as embeddings, it projects them through each layer's K
//! and V and writes them into the cache; given tokens -- the committed one
//! followed by mask tokens -- it attends over that cache and the block to
//! draft the whole block at once. The heads then work on the drafted
//! block's logits; the DeepSeek-V4, DeepSeek-V4.1 and Mistral Large 4
//! backbones run their own stages.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/dflash.cpp` at v1.1.0 (`171527522`):
//! `llama_model_dflash`'s `load_arch_hparams`, `load_arch_tensors`,
//! `graph_nodes_per_tensor`, `load_tensors_layers_base` and
//! `build_arch_graph`, its `graph<is_enc>` with `build_inp_embd_enc`, the
//! helpers the heads share (`build_inject_inp`, `get_tok_embd`,
//! `get_lm_head`), `graph_base` and `graph_dflash`. The heads are
//! `dflash2.zig`, `dspark.zig` and `lilicorr.zig`, members of the same
//! class upstream.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

const src = "models/dflash.cpp";

fn oom() noreturn {
    llama.impl.abort(src, 0, "out of memory");
}

/// Ports `llama_model_dflash`'s `load_arch_hparams` (models/dflash.cpp:7 @171527522):
/// the draft's keys, its head (the variant) from the tensors present, and
/// its backbone from the keys.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, borrowed.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on metadata the C++ rejects.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    if (try meta.getKey(f32, .embedding_scale, false, exc)) |v| hp.f_embedding_scale = v;
    if (try meta.getKey(f32, .attention_scale, false, exc)) |v| hp.f_attention_scale = v;
    if (try meta.getKey(f32, .attention_value_scale, false, exc)) |v| hp.f_attn_value_scale = v;

    hp.llm_ffn_op = @backingInt(llama.graph.FfnOp.silu);
    if (try meta.getKey([]const u8, .hidden_act, false, exc)) |hidden_act| {
        if (std.mem.eql(u8, hidden_act, "gelu") or std.mem.eql(u8, hidden_act, "gelu_pytorch_tanh")) {
            hp.llm_ffn_op = @backingInt(llama.graph.FfnOp.gelu);
        } else if (std.mem.eql(u8, hidden_act, "swigluoai")) {
            hp.llm_ffn_op = @backingInt(llama.graph.FfnOp.swiglu_oai_moe);
        } else if (!std.mem.eql(u8, hidden_act, "silu")) {
            return exc.throw(.runtime_error, "unsupported DFlash hidden activation: {s}", .{hidden_act});
        }
    }

    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;
    if (try meta.getKey(f32, .logit_scale, false, exc)) |v| hp.f_logit_scale = v;
    hp.f_final_logit_softcapping = 0.0;
    if (try meta.getKey(f32, .final_logit_softcapping, false, exc)) |v| hp.f_final_logit_softcapping = v;

    // Drafts for M-RoPE targets carry the degenerate sections
    // [n_rot/2, 0, 0, 0].
    _ = try meta.getKeyOrArr(c_int, .rope_dimension_sections, &hp.rope_sections, 4, false, exc);

    if (try meta.getKey(u32, .dflash_block_size, false, exc)) |v| hp.dflash_block_size = v;
    if (try meta.getKey(u32, .dflash_conv_kernel_size, false, exc)) |v| hp.dflash_conv_kernel_size = v;
    if (try meta.getKey(u32, .dflash_conv_group_size, false, exc)) |v| hp.dflash_conv_group_size = v;
    if (try meta.getKey(u32, .dflash_selector_rank, false, exc)) |v| hp.dflash_selector_rank = v;
    if (try meta.getKey(u32, .dflash_selector_top_k, false, exc)) |v| hp.dflash_selector_top_k = v;

    const has_markov = ml.getTensorMeta("markov_w1.weight") != null;
    const has_selector = ml.getTensorMeta("selector_hidden.weight") != null;
    const has_lilicorr = blk: {
        const v = try meta.getKey(u32, .lilicorr_hidden_size, false, exc) orelse break :blk false;
        hp.lilicorr_hidden_size = v;
        break :blk true;
    };
    if (has_markov) {
        self.dflash.variant = .dspark;
        if (try meta.getKey(bool, .dflash_has_markov_context, false, exc)) |v| hp.dspark_f_rnn = v;
        if (!hp.dspark_f_rnn and ml.getTensorMeta("markov_ctx_norm.weight") != null) {
            return exc.throw(.runtime_error, "DSpark model has 'markov_ctx_norm.weight' but 'has_markov_context' is not true in GGUF metadata", .{});
        }
    } else if (has_selector) {
        self.dflash.variant = .dflash2;
    } else if (has_lilicorr) {
        self.dflash.variant = .lilicorr;
        try llama.models.lilicorr.loadHparamsLilicorr(self, ml, exc);
    }

    const ids = (try meta.getArrList(i32, .target_layers, false, exc)) orelse {
        return exc.throw(.runtime_error, "DFlash model requires 'target_layers' in GGUF metadata", .{});
    };
    defer std.heap.c_allocator.free(ids);
    self.target_layer_ids.clearRetainingCapacity();
    self.target_layer_ids.appendSlice(std.heap.c_allocator, ids) catch oom();

    hp.n_embd_inp_enc_impl = @as(u32, @truncate(self.target_layer_ids.items.len)) *% hp.n_embd;

    var layers: std.ArrayList(u8) = .empty;
    defer layers.deinit(std.heap.c_allocator);
    var sep: []const u8 = "";
    for (self.target_layer_ids.items) |id| {
        layers.appendSlice(std.heap.c_allocator, sep) catch oom();
        layers.print(std.heap.c_allocator, "{d}", .{id}) catch oom();
        sep = ", ";
    }
    layers.append(std.heap.c_allocator, 0) catch oom();
    llama.impl.logInfo("%s: DFlash extract_layers = [%s]\n", .{ "load_arch_hparams", @as([*:0]const u8, @ptrCast(layers.items.ptr)) });

    if (try meta.getKey(u32, .hyper_connection_count, false, exc)) |v| hp.dsv4_hc_mult = v;
    if (hp.dsv4_hc_mult > 0) {
        try llama.models.dspark.loadHparamsDsv4(self, ml, exc);
        self.dflash.backbone = if (hp.dsv4_hc_single_pass) .dsv41 else .dsv4;
    } else if (try meta.getKey(u32, .attention_kv_lora_rank, false, exc)) |v| {
        hp.n_lora_kv = v;
        try llama.models.dspark.loadHparamsMistralLarge4(self, ml, exc);
        self.dflash.backbone = .mistral_large4;
    } else if (try meta.getKey(u32, .attention_sliding_window, false, exc)) |v| {
        hp.n_swa = v;
        if (hp.n_swa > 0) {
            // Optional interleaved sliding-window attention with a per-layer
            // pattern array. DFlash has a single RoPE, so the SWA RoPE is the
            // main one.
            hp.swa_type = @backingInt(llama.hparams.SwaType.standard);
            _ = try meta.getArr(u32, .attention_sliding_window_pattern, &hp.is_swa_impl, true, exc);
            hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
            hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
        }
    }

    _ = try meta.getKeyOrArr(u32, .attention_rope_pattern, &hp.rope_pattern, hp.nLayer(), false, exc);

    self.type = .unknown;
}

/// Ports `llama_model_dflash`'s `load_arch_tensors` (models/dflash.cpp:91 @171527522):
/// the embeddings and the reduced vocabulary's map, the head's tensors, the
/// fusion layer and norms, then the backbone's layers.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, borrowed.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on a missing tensor or bad head metadata.
pub fn loadArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;
    const nr = llama.loader.tensor_not_required;

    const n_embd_inp: i64 = hp.nEmbdInpEnc();

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, nr, exc);

    // A reduced draft vocabulary, optional: d2t maps the draft's rows to
    // target token ids.
    var n_vocab_draft = l.n_vocab;
    if (ml.getTensorMeta("d2t")) |d2t_meta| {
        n_vocab_draft = d2t_meta.ne[0];
        self.d2t = try self.createTensor(.{ .tensor = .d2t }, &.{n_vocab_draft}, 0, exc);
        llama.impl.logInfo("%s: DFlash using d2t mapping (draft_vocab_size = %lld)\n", .{ "load_arch_tensors", @as(c_longlong, n_vocab_draft) });
    }

    switch (self.dflash.variant) {
        .dspark => try llama.models.dspark.loadTensorsDspark(self, ml, n_vocab_draft, exc),
        .dflash2 => try llama.models.dflash2.loadTensorsDflash2(self, exc),
        .lilicorr => try llama.models.lilicorr.loadTensorsLilicorr(self, ml, exc),
        .dflash => {},
    }

    // Drafts with per-layer context K/V (ctx_mix) have no shared fc.
    const fc_flags: u32 = if (ml.getTensorMeta("blk.0.ctx_mix.weight") != null) nr else 0;

    self.fc = try self.createTensor(.{ .tensor = .fc, .suffix = "weight" }, &.{ n_embd_inp, l.n_embd }, fc_flags, exc);
    self.fc_s = try self.createTensor(.{ .tensor = .fc, .suffix = "scale" }, &.{1}, nr, exc);
    self.fc_in_s = try self.createTensor(.{ .tensor = .fc, .suffix = "input_scale" }, &.{1}, nr, exc);
    // The encoder's hidden_norm, after fc.
    self.output_norm_enc = try self.createTensor(.{ .tensor = .enc_output_norm, .suffix = "weight" }, &.{l.n_embd}, fc_flags, exc);
    // The decoder's final norm.
    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);

    // Optional: the norm of the anchor embedding.
    self.tok_norm = try self.createTensor(.{ .tensor = .token_embd_norm, .suffix = "weight", .bid = 0 }, &.{l.n_embd}, nr, exc);

    // Optional: reduced-vocabulary drafts ship their own LM head, and
    // full-vocabulary drafts can share the target's through ctx_other. A
    // draft with its own embeddings and head references no target tensors,
    // so it can run on devices the target does not use (e.g. -devd with a
    // tensor-split target).
    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ l.n_embd, n_vocab_draft }, nr, exc);

    switch (self.dflash.backbone) {
        .base => try loadTensorsLayersBase(self, exc),
        .dsv4, .dsv41 => try llama.models.dspark.loadTensorsLayersDsv4(self, exc),
        .mistral_large4 => try llama.models.dspark.loadTensorsLayersMistralLarge4(self, exc),
    }
}

/// Ports `llama_model_dflash`'s `graph_nodes_per_tensor` (models/dflash.cpp:138
/// @171527522): the DeepSeek-V4 backbones budget 32 nodes per tensor;
/// DFlash2's convolutions and selector are shape work rather than matmuls
/// (about 8.6 nodes per tensor against 5.9 for a plain draft), and its
/// selector lattice grows with the block size, so 12 per block of 8.
///
/// Parameters:
/// - `model`: the draft.
///
/// Return: the graph size budget, in nodes per model tensor.
pub fn graphNodesPerTensor(model: *const llama.model.Model) u32 {
    const hp = &model.hparams;
    if (hp.dsv4_hc_mult > 0) {
        return 32;
    }
    if (hp.dflash_selector_rank > 0) {
        return 12 *% @max(1, hp.dflash_block_size / 8);
    }
    // `llama_model_base::graph_nodes_per_tensor()`, `Model.graphNodesPerTensor`'s
    // default, which would dispatch back here.
    return 8;
}

/// Ports `llama_model_dflash`'s `load_tensors_layers_base` (models/dflash.cpp:152
/// @171527522): the plain DFlash decoder layers, with the optional
/// per-layer context K/V of drafts without a shared fc.
fn loadTensorsLayersBase(self: *llama.model.Model, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const nr = llama.loader.tensor_not_required;

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.wq = try self.createTensor(.{ .tensor = .attn_q, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd_head_k * l.n_head }, 0, exc);
        layer.wk = try self.createTensor(.{ .tensor = .attn_k, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd_k_gqa }, 0, exc);
        layer.wv = try self.createTensor(.{ .tensor = .attn_v, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd_v_gqa }, nr, exc);
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ l.n_embd_head_k * l.n_head, l.n_embd }, 0, exc);

        layer.attn_q_norm = try self.createTensor(.{ .tensor = .attn_q_norm, .suffix = "weight", .bid = i }, &.{l.n_embd_head_k}, 0, exc);
        layer.attn_k_norm = try self.createTensor(.{ .tensor = .attn_k_norm, .suffix = "weight", .bid = i }, &.{l.n_embd_head_k}, 0, exc);

        layer.attn_post_norm = try self.createTensor(.{ .tensor = .attn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, nr, exc);
        layer.ffn_post_norm = try self.createTensor(.{ .tensor = .ffn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, nr, exc);
        layer.out_scale = try self.createTensor(.{ .tensor = .layer_out_scale, .suffix = "weight", .bid = i }, &.{1}, nr, exc);
        layer.rope_freqs = try self.createTensor(.{ .tensor = .rope_freqs, .suffix = "weight", .bid = i }, &.{@divTrunc(l.n_embd_head_k, 2)}, nr | (if (i > 0) llama.loader.tensor_duplicated else 0), exc);

        // Optional per-head attention sinks (Nemotron DSpark, say).
        layer.attn_sinks = try self.createTensor(.{ .tensor = .attn_sinks, .suffix = "weight", .bid = i }, &.{l.n_head}, nr, exc);

        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd }, 0, exc);
        layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);

        // Optional: the context K/V from this layer's own mix of the target
        // features.
        layer.dflash_ctx_mix = try self.createTensor(.{ .tensor = .dflash_ctx_mix, .suffix = "weight", .bid = i }, &.{@as(i64, @intCast(self.target_layer_ids.items.len))}, nr, exc);
        if (layer.dflash_ctx_mix != null) {
            layer.dflash_ctx_norm = try self.createTensor(.{ .tensor = .dflash_ctx_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
            layer.dflash_wk_ctx = try self.createTensor(.{ .tensor = .dflash_attn_k_ctx, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd_k_gqa }, 0, exc);
            layer.dflash_wv_ctx = try self.createTensor(.{ .tensor = .dflash_attn_v_ctx, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd_v_gqa }, 0, exc);
            layer.dflash_attn_k_ctx_norm = try self.createTensor(.{ .tensor = .dflash_attn_k_ctx_norm, .suffix = "weight", .bid = i }, &.{l.n_embd_head_k}, 0, exc);
        }
    }
}

/// Ports `llama_model_dflash`'s `build_arch_graph` (models/dflash.cpp:613 @171527522):
/// the encoder, or the decoder of the backbone, else of the head.
///
/// Parameters:
/// - `model`: the draft.
/// - `b`: the graph builder.
/// - `params`: the graph's parameters.
///
/// Return: nothing; the graph is built into `b`.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, params: *const llama.graph.Params) void {
    switch (params.gtype) {
        .encoder => buildGraphEnc(model, b),
        .default, .decoder => {
            switch (model.dflash.backbone) {
                .base => {},
                .dsv4 => return llama.models.dspark.buildGraphDsv4(model, b),
                .dsv41 => return llama.models.dspark.buildGraphDsv41(model, b),
                .mistral_large4 => return llama.models.dspark.buildGraphMistralLarge4(model, b),
            }
            switch (model.dflash.variant) {
                .dflash => buildGraphDflash(model, b),
                .dflash2 => llama.models.dflash2.buildGraphDflash2(model, b),
                .dspark => llama.models.dspark.buildGraphDspark(model, b),
                .lilicorr => llama.models.lilicorr.buildGraphLilicorr(model, b),
            }
        },
        else => llama.impl.abort(src, 633, "invalid graph type"),
    }
}

/// `llama_get_model(cparams.ctx_other)`: the target model a draft shares
/// weights with.
fn otherModel(b: *const llama.graph.Builder) *const llama.model.Model {
    const other: *const llama.context.Context = @ptrCast(@alignCast(b.cparams.ctx_other.?));
    return other.getModel();
}

/// Ports `llama_model_dflash`'s `graph<true>`'s `build_inp_embd_enc`
/// (models/dflash.cpp:193 @171527522): the target model's features, its
/// chosen layers concatenated, given as the batch's embeddings.
fn buildInpEmbdEnc(b: *const llama.graph.Builder) *llama.impl.llama_c.ggml_tensor {
    const hp = b.hparams;

    const n_embd_inp: i64 = hp.nEmbdInpEnc();
    const inp_target = std.heap.c_allocator.create(llama.graph.InpEmbd) catch oom();
    inp_target.* = .{ .n_embd = n_embd_inp };

    inp_target.embd = llama.impl.llama_c.ggml_new_tensor_2d(b.ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_embd_inp, b.n_tokens);
    llama.impl.llama_c.ggml_set_input(inp_target.embd);

    const cur = inp_target.embd.?;
    b.cb(cur, "inp_embd", -1);

    _ = b.res.addInput(llama.graph.InpEmbd, inp_target);

    return cur;
}

/// Ports the constructor of `llama_model_dflash`'s `graph<true>`
/// (models/dflash.cpp:210 @171527522): the encoder, the target model's
/// features through the fusion layer and its norm.
fn buildGraphEnc(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    var cur = buildInpEmbdEnc(b);

    cur = b.buildLoraMm(model.fc.?, cur, model.fc_s);
    b.cb(cur, "fc_out", -1);

    cur = b.buildNorm(cur, model.output_norm_enc, null, .rms, -1);
    b.cb(cur, "enc_norm_out", -1);

    llama.impl.llama_c.ggml_set_output(cur);
    b.res.t_h_nextn = cur;

    llama.impl.llama_c.ggml_build_forward_expand(b.gf, cur);
}

/// Ports `build_inp_target_features` (models/dflash.cpp:226 @171527522): the
/// target features of an injection batch, the batch's host embeddings or
/// rows of the target's layer-input device buffer.
fn buildInpTargetFeatures(b: *const llama.graph.Builder, inp: *llama.graph.InpEmbd, n_embd_inp: i64) *llama.impl.llama_c.ggml_tensor {
    if (b.ubatch.embd_row != null) {
        llama.impl.assert(b.layer_inp_src != null and b.layer_inp_src.?.ne[0] == n_embd_inp, src, 228, "g.layer_inp_src != nullptr && g.layer_inp_src->ne[0] == n_embd_inp");

        inp.embd_rows = llama.impl.llama_c.ggml_new_tensor_1d(b.ctx0, llama.impl.llama_c.GGML_TYPE_I32, b.n_tokens);
        llama.impl.llama_c.ggml_set_input(inp.embd_rows);

        return llama.impl.llama_c.ggml_get_rows(b.ctx0, b.layer_inp_src, inp.embd_rows);
    }

    inp.embd = llama.impl.llama_c.ggml_new_tensor_2d(b.ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_embd_inp, b.n_tokens);
    llama.impl.llama_c.ggml_set_input(inp.embd);

    return inp.embd.?;
}

/// Ports `llama_model_dflash`'s `build_inject_inp` (models/dflash.cpp:243
/// @171527522): an injection batch's target features fused through the
/// encoder.
///
/// Parameters:
/// - `b`: the graph builder.
/// - `model`: the draft.
///
/// Return: the fused features, `[n_embd, n_tokens]`, a graph node.
pub fn buildInjectInp(b: *const llama.graph.Builder, model: *const llama.model.Model) *llama.impl.llama_c.ggml_tensor {
    const n_embd_inp: i64 = b.hparams.nEmbdInpEnc();

    const inp = std.heap.c_allocator.create(llama.graph.InpEmbd) catch oom();
    inp.* = .{ .n_embd = n_embd_inp };

    const inp_target = buildInpTargetFeatures(b, inp, n_embd_inp);
    b.cb(inp_target, "inp_target_features", -1);

    _ = b.res.addInput(llama.graph.InpEmbd, inp);

    const inp_g = b.buildLoraMm(model.fc.?, inp_target, model.fc_s);
    return b.buildNorm(inp_g, model.output_norm_enc, null, .rms, -1);
}

/// Ports `llama_model_dflash`'s `get_tok_embd` (models/dflash.cpp:258
/// @171527522).
///
/// Parameters:
/// - `b`: the graph builder.
/// - `model`: the draft.
///
/// Return: the draft's token embeddings, or the target model's (shared
/// through `ctx_other`) when the draft has none; owned by that model.
pub fn getTokEmbd(b: *const llama.graph.Builder, model: *const llama.model.Model) *llama.impl.llama_c.ggml_tensor {
    if (model.tok_embd) |t| {
        return t;
    }
    llama.impl.assert(b.cparams.ctx_other != null, src, 262, "g.cparams.ctx_other != nullptr");
    const model_other = otherModel(b);

    llama.impl.assert(model_other.tok_embd != null, src, 265, "model_other->tok_embd != nullptr && \"DFlash draft requires the target model's token embeddings\"");
    return model_other.tok_embd.?;
}

/// An LM head and its scale, as `get_lm_head` returns them.
pub const LmHead = struct {
    output: *llama.impl.llama_c.ggml_tensor,
    output_s: ?*llama.impl.llama_c.ggml_tensor,
};

/// Ports `llama_model_dflash`'s `get_lm_head` (models/dflash.cpp:270
/// @171527522).
///
/// Parameters:
/// - `b`: the graph builder.
/// - `model`: the draft.
///
/// Return: the draft's LM head and scale, or the target model's (shared
/// through `ctx_other`) when the draft has none; owned by that model.
pub fn getLmHead(b: *const llama.graph.Builder, model: *const llama.model.Model) LmHead {
    if (model.output) |o| {
        return .{ .output = o, .output_s = model.output_s };
    }
    llama.impl.assert(b.cparams.ctx_other != null, src, 274, "g.cparams.ctx_other != nullptr");
    const model_other = otherModel(b);

    llama.impl.assert(model_other.output != null, src, 277, "model_other->output != nullptr && \"DFlash draft requires the target model's output projection\"");
    return .{ .output = model_other.output.?, .output_s = model_other.output_s };
}

/// Ports `llama_model_dflash`'s `graph_base` (src/models/models.h:1672
/// @171527522): the inputs and stages shared by the decoder graphs of the
/// heads. The decoder runs by batch type: an embedding batch is fused target
/// features, projected and injected into the K/V cache; a token batch is a
/// noise block, diffused by attending over the committed tokens and the
/// block's masks to draft tokens.
pub const GraphBase = struct {
    model: *const llama.model.Model,
    b: *const llama.graph.Builder,
    n_embd_head: i64,
    use_iswa: bool,
    sections: [4]c_int,

    inp_pos: *llama.impl.llama_c.ggml_tensor,

    inp_attn: ?*llama.graph.InpAttnKv = null,
    inp_attn_iswa: ?*llama.graph.InpAttnKvIswa = null,

    /// Ports `graph_base`'s constructor (models/dflash.cpp:284 @171527522):
    /// the positions and the attention input, iSWA when the draft has a
    /// sliding window.
    ///
    /// Parameters:
    /// - `model`: the draft, borrowed for the graph's life.
    /// - `b`: the graph builder, borrowed likewise.
    ///
    /// Return: the shared state.
    pub fn init(model: *const llama.model.Model, b: *const llama.graph.Builder) GraphBase {
        const hp = b.hparams;
        const n_embd_head: i64 = hp.nEmbdHeadV(0);

        llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), src, 287, "n_embd_head == hparams.n_embd_head_k()");

        const inp_pos = b.buildInpPos();

        var self: GraphBase = .{
            .model = model,
            .b = b,
            .n_embd_head = n_embd_head,
            .use_iswa = @as(llama.hparams.SwaType, @fromBackingInt(@intCast(hp.swa_type))) != .none,
            .sections = undefined,
            .inp_pos = inp_pos,
        };

        // Optional iSWA: the matching attention input.
        if (self.use_iswa) {
            self.inp_attn_iswa = b.buildAttnInpKvIswa();
        } else {
            self.inp_attn = b.buildAttnInpKv();
        }

        // Drafts for M-RoPE targets use degenerate sections (the temporal
        // dimension only).
        @memcpy(&self.sections, hp.rope_sections[0..4]);

        return self;
    }

    /// Ports `graph_base`'s `build_rope` (models/dflash.cpp:303 @171527522):
    /// none on a NoPE layer; M-RoPE targets' drafts the degenerate sections,
    /// the others the first layer's `rope_freqs`, if any.
    ///
    /// Return: `cur` roped, a graph node, or `cur` itself.
    pub fn buildRope(self: *const GraphBase, cur: *llama.impl.llama_c.ggml_tensor, pos: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        if (!b.hparams.hasRope(@intCast(il))) {
            return cur;
        }

        var sections = self.sections;
        return if (b.rope_type == llama.impl.llama_c.GGML_ROPE_TYPE_MROPE)
            llama.impl.llama_c.ggml_rope_multi(b.ctx0, cur, pos, null, @intCast(b.n_rot), &sections, b.rope_type, b.n_ctx_orig, b.freq_base, b.freq_scale, b.ext_factor, b.attn_factor, b.beta_fast, b.beta_slow)
        else
            llama.impl.llama_c.ggml_rope_ext(b.ctx0, cur, pos, self.model.layers[0].rope_freqs, @intCast(b.n_rot), b.rope_type, b.n_ctx_orig, b.freq_base, b.freq_scale, b.ext_factor, b.attn_factor, b.beta_fast, b.beta_slow);
    }

    /// Ports `graph_base`'s `store_inject_kv` (models/dflash.cpp:318
    /// @171527522): one layer's injected K and V, rotated into the cache's
    /// rotated space, written to its (sub-)cache.
    pub fn storeInjectKv(self: *const GraphBase, Kcur_: *llama.impl.llama_c.ggml_tensor, Vcur_: *llama.impl.llama_c.ggml_tensor, il: c_int) void {
        const b = self.b;
        const ctx = b.ctx0;
        var Kcur = Kcur_;
        var Vcur = Vcur_;
        const uil: usize = @intCast(il);
        if (self.use_iswa) {
            const inp_attn = self.inp_attn_iswa.?;
            // Each layer's K and V go to its sub-cache: SWA layers to the
            // sliding one, full layers to the dense one.
            const is_swa = b.hparams.isSwa(@intCast(il));
            const kv = if (is_swa) inp_attn.mctx.getSwa() else inp_attn.mctx.getBase();
            const k_idxs = if (is_swa) inp_attn.getKIdxsSwa() else inp_attn.getKIdxs();
            const v_idxs = if (is_swa) inp_attn.getVIdxsSwa() else inp_attn.getVIdxs();
            const k_rot = if (is_swa) inp_attn.self_k_rot_swa[uil] else inp_attn.self_k_rot[uil];
            const v_rot = if (is_swa) inp_attn.self_v_rot_swa[uil] else inp_attn.self_v_rot[uil];
            if (k_rot) |r| {
                Kcur = llama.graph.mulMatHadamard(ctx, Kcur, r);
            }
            if (v_rot) |r| {
                Vcur = llama.graph.mulMatHadamard(ctx, Vcur, r);
            }
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, kv.cpyK(ctx, Kcur, k_idxs, il));
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, kv.cpyV(ctx, Vcur, v_idxs, il));
        } else {
            const inp_attn = self.inp_attn.?;
            if (inp_attn.self_k_rot[uil]) |r| {
                Kcur = llama.graph.mulMatHadamard(ctx, Kcur, r);
            }
            if (inp_attn.self_v_rot[uil]) |r| {
                Vcur = llama.graph.mulMatHadamard(ctx, Vcur, r);
            }
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, inp_attn.mctx.cpyK(ctx, Kcur, inp_attn.getKIdxs(), il));
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, inp_attn.mctx.cpyV(ctx, Vcur, inp_attn.getVIdxs(), il));
        }
    }

    /// Ports `graph_base`'s `build_inject` (models/dflash.cpp:350
    /// @171527522): the K/V cache injection of an embedding batch. Drafts
    /// without fc mix the raw target features per layer
    /// (`build_inject_ctx_mix`).
    ///
    /// Return: the fused features, or null on the per-layer path.
    pub fn buildInject(self: *const GraphBase) ?*llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const model = self.model;
        const ctx = b.ctx0;

        if (model.fc == null and model.layers[0].dflash_ctx_mix != null) {
            self.buildInjectCtxMix();
            return null;
        }

        const inp_g = buildInjectInp(b, model);
        b.cb(inp_g, "inp_g_embeddings", -1);

        var il: c_int = 0;
        while (il < b.n_layer) : (il += 1) {
            const layer = &model.layers[@intCast(il)];

            var Kcur = b.buildLoraMm(layer.wk.?, inp_g, layer.wk_s);
            const shared_kv = layer.wv == null;
            var Vcur = if (shared_kv) Kcur else b.buildLoraMm(layer.wv.?, inp_g, layer.wv_s);

            Kcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Kcur, self.n_embd_head, b.n_head_kv, b.n_tokens);
            Vcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, self.n_embd_head, b.n_head_kv, b.n_tokens);

            Kcur = b.buildNorm(Kcur, layer.attn_k_norm, null, .rms, il);
            if (shared_kv) {
                Vcur = llama.impl.llama_c.ggml_rms_norm(ctx, Vcur, b.hparams.f_norm_rms_eps);
            }
            Kcur = self.buildRope(Kcur, self.inp_pos, il);
            b.cb(Kcur, "Kcur_injected", il);
            b.cb(Vcur, "Vcur_injected", il);

            self.storeInjectKv(Kcur, Vcur, il);
        }

        b.res.t_embd = inp_g;

        llama.impl.llama_c.ggml_build_forward_expand(b.gf, inp_g);

        return inp_g;
    }

    /// Ports `graph_base`'s `build_inject_ctx_mix` (models/dflash.cpp:390
    /// @171527522): the injection with per-layer context K/V (Inkling2
    /// DSpark), `rms_norm(sum_i ctx_mix[i] * target_i) * ctx_norm` through
    /// `k_ctx` and `v_ctx`; the same mix for the Markov head, f_rnn, goes out
    /// as h_nextn.
    pub fn buildInjectCtxMix(self: *const GraphBase) void {
        const b = self.b;
        const model = self.model;
        const ctx = b.ctx0;
        const n_embd = b.n_embd;
        const n_tokens = b.n_tokens;

        const n_embd_inp: i64 = b.hparams.nEmbdInpEnc();
        const n_target = @divTrunc(n_embd_inp, n_embd);

        const inp = std.heap.c_allocator.create(llama.graph.InpEmbd) catch oom();
        inp.* = .{ .n_embd = n_embd_inp };
        var feats = buildInpTargetFeatures(b, inp, n_embd_inp);
        _ = b.res.addInput(llama.graph.InpEmbd, inp);

        // [n_target, n_embd, n_tokens]: the mix is a matmul over the target
        // taps.
        feats = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, feats, n_embd, n_target, n_tokens), 1, 0, 2, 3));
        b.cb(feats, "inp_target_features", -1);

        // The driver keeps the f_rnn rows of the context positions.
        if (model.dspark_markov_ctx_mix) |mix| {
            const t = buildMix(b, feats, mix, model.dspark_markov_ctx_norm, -1);
            b.res.t_h_nextn = t;
            b.cb(t, "f_rnn", -1);
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, t);
        }

        var il: c_int = 0;
        while (il < b.n_layer) : (il += 1) {
            const layer = &model.layers[@intCast(il)];
            llama.impl.assert(layer.dflash_ctx_mix != null, src, 416, "layer.dflash_ctx_mix && \"DFlash draft without fc requires per-layer ctx_mix\"");

            const cur = buildMix(b, feats, layer.dflash_ctx_mix.?, layer.dflash_ctx_norm, il);

            var Kcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, b.buildLoraMm(layer.dflash_wk_ctx.?, cur, null), self.n_embd_head, b.n_head_kv, n_tokens);
            const Vcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, b.buildLoraMm(layer.dflash_wv_ctx.?, cur, null), self.n_embd_head, b.n_head_kv, n_tokens);

            Kcur = b.buildNorm(Kcur, layer.dflash_attn_k_ctx_norm, null, .rms, il);
            Kcur = self.buildRope(Kcur, self.inp_pos, il);
            b.cb(Kcur, "Kcur_injected", il);
            b.cb(Vcur, "Vcur_injected", il);

            self.storeInjectKv(Kcur, Vcur, il);
        }
    }

    /// `build_mix`, a lambda of `build_inject_ctx_mix` (models/dflash.cpp:390
    /// @171527522): the mix of the target taps, normed.
    fn buildMix(b: *const llama.graph.Builder, feats: *llama.impl.llama_c.ggml_tensor, mix: *llama.impl.llama_c.ggml_tensor, norm: ?*llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
        const cur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(b.ctx0, llama.impl.llama_c.ggml_mul_mat(b.ctx0, mix, feats), b.n_embd, b.n_tokens);
        return b.buildNorm(cur, norm, null, .rms, il);
    }

    /// Ports `graph_base`'s `build_inp_tokens` (models/dflash.cpp:432
    /// @171527522): a token batch's ids, as the graph's token input.
    ///
    /// Return: the I32 `[n_tokens]` input.
    pub fn buildInpTokens(self: *const GraphBase) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const inp_tokens: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_new_tensor_1d(b.ctx0, llama.impl.llama_c.GGML_TYPE_I32, b.n_tokens);
        llama.impl.llama_c.ggml_set_input(inp_tokens);
        b.res.t_inp_tokens = inp_tokens;

        const inp = std.heap.c_allocator.create(llama.graph.InpEmbd) catch oom();
        inp.* = .{ .n_embd = b.n_embd };
        inp.tokens = inp_tokens;
        _ = b.res.addInput(llama.graph.InpEmbd, inp);

        return inp_tokens;
    }

    /// Ports `graph_base`'s `build_layers` (models/dflash.cpp:444
    /// @171527522): the noise block (a DSpark block from `mask_embd` when
    /// the draft has one) through the decoder layers -- cache-aware,
    /// non-causal attention, DFlash2's convs around each block where
    /// present -- and the final norm.
    ///
    /// Return: the normed hidden state, `[n_embd, n_tokens]`, also `t_embd`.
    pub fn buildLayers(self: *const GraphBase, inp_tokens: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const model = self.model;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const n_embd_head = self.n_embd_head;

        const kq_scale: f32 = if (hp.f_attention_scale != 0.0) hp.f_attention_scale else 1.0 / stdlib.libm.sqrtfInt(n_embd_head);

        var inpL: *llama.impl.llama_c.ggml_tensor = if (model.dspark_mask_embd != null)
            llama.models.dspark.buildDsparkInpBlock(b, model, inp_tokens)
        else
            llama.impl.llama_c.ggml_get_rows(ctx, getTokEmbd(b, model), inp_tokens);
        if (hp.f_embedding_scale != 0.0) {
            inpL = llama.impl.llama_c.ggml_scale(ctx, inpL, hp.f_embedding_scale);
        }
        b.cb(inpL, "inp_noise_embd", -1);

        var il: c_int = 0;
        while (il < b.n_layer) : (il += 1) {
            const layer = &model.layers[@intCast(il)];

            var noise_norm = b.buildNorm(inpL, layer.attn_norm, null, .rms, il);
            b.cb(noise_norm, "noise_norm", il);

            var attn_dynamic: ?*llama.impl.llama_c.ggml_tensor = null;
            if (layer.dflash_attn_conv_proj) |proj| {
                attn_dynamic = b.buildLoraMm(proj, noise_norm, null);
                noise_norm = llama.models.dflash2.buildDflash2Conv(b, noise_norm, attn_dynamic, layer.dflash_attn_conv_base, 0);
                b.cb(noise_norm, "attn_conv_in", il);
            }

            var Qcur = b.buildLoraMm(layer.wq.?, noise_norm, layer.wq_s);
            var Kcur = b.buildLoraMm(layer.wk.?, noise_norm, layer.wk_s);
            const shared_kv = layer.wv == null;
            var Vcur = if (shared_kv) Kcur else b.buildLoraMm(layer.wv.?, noise_norm, layer.wv_s);

            Qcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Qcur, n_embd_head, b.n_head, b.n_tokens);
            Kcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Kcur, n_embd_head, b.n_head_kv, b.n_tokens);
            Vcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, n_embd_head, b.n_head_kv, b.n_tokens);

            Qcur = b.buildNorm(Qcur, layer.attn_q_norm, null, .rms, il);
            Kcur = b.buildNorm(Kcur, layer.attn_k_norm, null, .rms, il);
            if (shared_kv) {
                Vcur = llama.impl.llama_c.ggml_rms_norm(ctx, Vcur, hp.f_norm_rms_eps);
            }

            Qcur = self.buildRope(Qcur, self.inp_pos, il);
            Kcur = self.buildRope(Kcur, self.inp_pos, il);
            b.cb(Qcur, "Qcur", il);
            b.cb(Kcur, "Kcur", il);
            b.cb(Vcur, "Vcur", il);

            // Cache-aware, non-causal attention.
            var cur = if (self.use_iswa)
                b.buildAttn(self.inp_attn_iswa.?, layer.wo, null, layer.wo_s, Qcur, Kcur, Vcur, null, layer.attn_sinks, null, kq_scale, il)
            else
                b.buildAttn(self.inp_attn.?, layer.wo, null, layer.wo_s, Qcur, Kcur, Vcur, null, layer.attn_sinks, null, kq_scale, il);

            if (hp.f_attn_value_scale != 0.0) {
                cur = llama.impl.llama_c.ggml_scale(ctx, cur, hp.f_attn_value_scale);
                b.cb(cur, "attn_out_scaled", il);
            }

            if (attn_dynamic != null) {
                cur = llama.models.dflash2.buildDflash2Conv(b, cur, attn_dynamic, layer.dflash_attn_conv_base, 1);
                b.cb(cur, "attn_conv_out", il);
            }

            if (layer.attn_post_norm) |w| {
                cur = b.buildNorm(cur, w, null, .rms, il);
                b.cb(cur, "attn_post_norm", il);
            }

            const ffn_inp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, cur, inpL);
            b.cb(ffn_inp, "ffn_inp", il);

            cur = b.buildNorm(ffn_inp, layer.ffn_norm, null, .rms, il);
            b.cb(cur, "ffn_norm", il);

            var ffn_dynamic: ?*llama.impl.llama_c.ggml_tensor = null;
            if (layer.dflash_ffn_conv_proj) |proj| {
                ffn_dynamic = b.buildLoraMm(proj, cur, null);
                cur = llama.models.dflash2.buildDflash2Conv(b, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 0);
                b.cb(cur, "ffn_conv_in", il);
            }

            cur = b.buildFfn(cur, layer.ffn_up, null, layer.ffn_up_s, layer.ffn_gate, null, layer.ffn_gate_s, layer.ffn_down, null, layer.ffn_down_s, null, @fromBackingInt(hp.llm_ffn_op), .par, il);
            b.cb(cur, "ffn_out", il);

            if (ffn_dynamic != null) {
                cur = llama.models.dflash2.buildDflash2Conv(b, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 1);
                b.cb(cur, "ffn_conv_out", il);
            }

            if (layer.ffn_post_norm) |w| {
                cur = b.buildNorm(cur, w, null, .rms, il);
                b.cb(cur, "ffn_post_norm", il);
            }

            cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_inp);
            if (layer.out_scale) |sc| {
                cur = llama.impl.llama_c.ggml_mul(ctx, cur, sc);
            }
            b.cb(cur, "l_out", il);

            inpL = cur;
        }

        const cur = b.buildNorm(inpL, model.output_norm, null, .rms, -1);
        b.cb(cur, "result_norm", -1);

        b.res.t_embd = cur;

        return cur;
    }

    /// Ports `graph_base`'s `build_logits` (models/dflash.cpp:557
    /// @171527522): the LM head, the rows past the vocabulary of a padded
    /// head dropped, the target's output transforms for DFlash2's selector,
    /// and a reduced vocabulary scattered to the target's.
    ///
    /// Return: the logits, also `t_logits`.
    pub fn buildLogits(self: *const GraphBase, cur_: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const model = self.model;
        const ctx = b.ctx0;
        const hp = b.hparams;

        const head = getLmHead(b, model);
        var cur = b.buildLoraMm(head.output, cur_, head.output_s);

        // A padded LM head (shared from the target, say): the rows past the
        // vocabulary are dropped.
        const n_vocab: i64 = model.vocab.nTokens();
        if (model.d2t == null and cur.ne[0] > n_vocab) {
            cur = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, cur, n_vocab, cur.ne[1], cur.nb[1], 0));
        }

        // DFlash2 feeds these logits to the selector, so they need the
        // target's output transforms; DFlash1 and DSpark read them through
        // the sampler instead.
        if (model.dflash_selector_hidden != null) {
            if (hp.f_logit_scale != 0.0) {
                cur = llama.impl.llama_c.ggml_scale(ctx, cur, hp.f_logit_scale);
            }
            if (hp.f_final_logit_softcapping > 0.0) {
                cur = llama.impl.llama_c.ggml_scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
                cur = llama.impl.llama_c.ggml_tanh(ctx, cur);
                cur = llama.impl.llama_c.ggml_scale(ctx, cur, hp.f_final_logit_softcapping);
            }
        }

        // Reduced-draft-vocabulary exports: the draft logits scattered to the
        // target vocabulary through d2t.
        if (model.d2t) |d2t| {
            const n_draft_vocab = cur.ne[0];
            const n_outputs = cur.ne[1];

            llama.impl.assert(d2t.type == llama.impl.llama_c.GGML_TYPE_I64, src, 585, "model.d2t->type == GGML_TYPE_I64");
            llama.impl.assert(d2t.ne[0] == n_draft_vocab, src, 586, "model.d2t->ne[0] == n_draft_vocab");

            const logits: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_3d(ctx, llama.impl.llama_c.GGML_TYPE_F32, 1, n_vocab, n_outputs), -std.math.inf(f32));
            cur = llama.impl.llama_c.ggml_set_rows(ctx, logits, llama.impl.llama_c.ggml_reshape_3d(ctx, cur, 1, n_draft_vocab, n_outputs), llama.impl.llama_c.ggml_reshape_3d(ctx, d2t, n_draft_vocab, 1, 1));
            cur = llama.impl.llama_c.ggml_reshape_2d(ctx, cur, n_vocab, n_outputs);
        }
        b.cb(cur, "result_output", -1);
        b.res.t_logits = cur;

        return cur;
    }
};

/// Ports the constructor of `llama_model_dflash`'s `graph_dflash`
/// (models/dflash.cpp:600 @171527522): the plain DFlash decoder, the cache
/// injection of an embedding batch, or a token batch through the layers to
/// the logits.
fn buildGraphDflash(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const g = GraphBase.init(model, b);
    b.ubatch.assertEmbdOrToken(src, 601);
    if (b.ubatch.embd != null or b.ubatch.embd_row != null) {
        _ = g.buildInject();
        return;
    }

    const inp_tokens = g.buildInpTokens();
    const cur = g.buildLayers(inp_tokens);

    _ = g.buildLogits(cur);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
