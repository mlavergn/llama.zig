//! Kokoro: the backbone of the Kokoro TTS pipeline, the PL-BERT phoneme
//! encoder (an ALBERT model). Token and position embeddings have a small
//! width that a projection brings to `n_embd`; one layer is stored and
//! applied `n_layer` times. It has no LM head: the rest of the model is
//! inside the mmproj.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/kokoro.cpp` at v1.1.0 (`171527522`):
//! `llama_model_kokoro`'s `load_arch_hparams`, `load_arch_tensors` and
//! `build_arch_graph`, and its `graph`. Also from
//! `llama.cpp/src/models/models.h`: its members.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

/// Mirrors `llama_model_kokoro`'s members, `tok_embd_proj` and
/// `tok_embd_proj_b` (src/models/models.h:830, 831 @171527522): the
/// projection of the narrow token and position embeddings up to `n_embd`.
/// The model's contexts own the tensors.
pub const State = struct {
    tok_embd_proj: ?*llama.impl.llama_c.ggml_tensor = null,
    tok_embd_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Ports `llama_model_kokoro`'s `load_arch_hparams` (src/models/kokoro.cpp:8 @171527522).
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, for the metadata.
/// - `exc`: where a thrown error is recorded.
///
/// Return: nothing, or `error.Thrown` when a required key is missing.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    self.hparams.f_norm_eps = (try ml.meta.getKey(f32, .attention_layernorm_eps, true, exc)).?;

    self.type = .unknown;
}

/// Ports `llama_model_kokoro`'s `load_arch_tensors` (src/models/kokoro.cpp:14 @171527522).
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, for the position table's metadata.
/// - `exc`: where a thrown error is recorded.
///
/// Return: nothing, or `error.Thrown` on a missing tensor.
pub fn loadArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();

    // The width of the token and position embeddings comes from the weights.
    const pos_name = llama.arch.tensorName(.pos_embd, "weight", -1, -1);
    const n_embd_tok: i64 = if (ml.getTensorMeta(pos_name.slice())) |m| m.ne[0] else l.n_embd;

    // The converter pads the rows with zeros from n_embd_tok to n_embd:
    // token and embedding inputs must have the same width.
    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);
    // The token type embedding is folded into the positions by the converter.
    self.pos_embd = try self.createTensor(.{ .tensor = .pos_embd, .suffix = "weight" }, &.{ n_embd_tok, l.n_ctx_train }, 0, exc);

    self.tok_norm = try self.createTensor(.{ .tensor = .token_embd_norm, .suffix = "weight", .bid = 0 }, &.{n_embd_tok}, 0, exc);
    self.tok_norm_b = try self.createTensor(.{ .tensor = .token_embd_norm, .suffix = "bias", .bid = 0 }, &.{n_embd_tok}, 0, exc);

    const st = &self.kokoro;
    st.tok_embd_proj = try self.createTensor(.{ .tensor = .token_embd_proj, .suffix = "weight", .bid = 0 }, &.{ n_embd_tok, l.n_embd }, 0, exc);
    st.tok_embd_proj_b = try self.createTensor(.{ .tensor = .token_embd_proj, .suffix = "bias", .bid = 0 }, &.{l.n_embd}, 0, exc);

    // No output head, and the logits are unused; the embedding table is
    // reused so a sampler can still run.
    self.output = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, llama.loader.tensor_duplicated, exc);

    // The layers share their weights: only the first one is stored.
    {
        const layer = &self.layers[0];
        const i: i32 = 0;

        try self.createTensorQkv(layer, i, l.n_embd, l.n_embd, l.n_embd_gqa, l.n_embd_gqa, 0, exc);

        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd }, 0, exc);
        layer.wo_b = try self.createTensor(.{ .tensor = .attn_out, .suffix = "bias", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.attn_out_norm = try self.createTensor(.{ .tensor = .attn_out_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.attn_out_norm_b = try self.createTensor(.{ .tensor = .attn_out_norm, .suffix = "bias", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_up_b = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "bias", .bid = i }, &.{l.n_ff}, 0, exc);
        layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd }, 0, exc);
        layer.ffn_down_b = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "bias", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.layer_out_norm = try self.createTensor(.{ .tensor = .layer_out_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.layer_out_norm_b = try self.createTensor(.{ .tensor = .layer_out_norm, .suffix = "bias", .bid = i }, &.{l.n_embd}, 0, exc);
    }
}

/// Ports `llama_model_kokoro`'s `build_arch_graph` (src/models/kokoro.cpp:58 @171527522)
/// and the constructor of its `graph` (src/models/kokoro.cpp:62 @171527522).
///
/// Parameters:
/// - `model`: the model.
/// - `b`: the graph builder.
///
/// Return: nothing; the embeddings and logits are in `b.res`.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const st: State = model.kokoro;

    const n_embd_head: i64 = hp.nEmbdHeadV(0);
    const n_embd_tok: i64 = model.pos_embd.?.ne[0];

    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), "models/kokoro.cpp", 68, "n_embd_head == hparams.n_embd_head_k()");

    var cur: *llama.impl.llama_c.ggml_tensor = undefined;
    var inpL: *llama.impl.llama_c.ggml_tensor = undefined;

    const inp_pos = b.buildInpPos();
    const embd_pos = llama.impl.llama_c.ggml_get_rows(ctx, model.pos_embd, inp_pos);
    llama.impl.llama_c.ggml_build_forward_order(b.gf, embd_pos);

    // Token + position (+ type) embeddings, in the small width.
    inpL = b.buildInpEmbd(model.tok_embd.?);
    inpL = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, inpL, n_embd_tok, b.n_tokens, inpL.nb[1], 0));
    inpL = llama.impl.llama_c.ggml_add(ctx, inpL, embd_pos);
    b.cb(inpL, "inp_embd", -1);

    inpL = b.buildNorm(inpL, model.tok_norm, model.tok_norm_b, .norm, 0);
    b.cb(inpL, "inp_norm", 0);

    inpL = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul_mat(ctx, st.tok_embd_proj, inpL), st.tok_embd_proj_b);
    b.cb(inpL, "inp_proj", 0);

    const inp_attn = b.buildAttnInpNoCache();

    const inp_out_ids = b.buildInpOutIds();

    const layer = &model.layers[0];

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        cur = inpL;

        {
            const qkv = b.buildQkv(layer, cur, n_embd_head, b.n_head, b.n_head_kv, il);

            b.cb(qkv.q, "Qcur", il);
            b.cb(qkv.k, "Kcur", il);
            b.cb(qkv.v, "Vcur", il);

            cur = b.buildAttn(inp_attn, layer.wo, layer.wo_b, layer.wo_s, qkv.q, qkv.k, qkv.v, null, null, null, 1.0 / stdlib.libm.sqrtfInt(n_embd_head), il);
            b.cb(cur, "kqv_out", il);
        }

        if (il == b.n_layer - 1) {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
            inpL = llama.impl.llama_c.ggml_get_rows(ctx, inpL, inp_out_ids);
        }

        cur = llama.impl.llama_c.ggml_add(ctx, cur, inpL);
        cur = b.buildNorm(cur, layer.attn_out_norm, layer.attn_out_norm_b, .norm, il);

        const ffn_inp = cur;
        b.cb(ffn_inp, "ffn_inp", il);

        cur = b.buildFfn(cur, layer.ffn_up, layer.ffn_up_b, null, null, null, null, layer.ffn_down, layer.ffn_down_b, null, null, .gelu, .seq, il);
        b.cb(cur, "ffn_out", il);

        cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_inp);
        cur = b.buildNorm(cur, layer.layer_out_norm, layer.layer_out_norm_b, .norm, il);

        inpL = cur;
    }

    cur = inpL;

    b.cb(cur, "result_embd", -1);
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
