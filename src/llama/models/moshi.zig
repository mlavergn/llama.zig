//! Moshi: the backbone of the Moshi family (e.g. Hibiki) -- one position
//! per audio frame, the input rows (text + audio codes) built by mtmd, the
//! head predicting the next text token. Every layer attends to the same
//! sliding window, which the KV cache applies (`create_memory`).
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/moshi.cpp` at v1.1.0 (`171527522`):
//! `llama_model_moshi`'s `load_arch_hparams`, `load_arch_tensors` and
//! `build_arch_graph`, and its `graph`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

// Mirrors the declaration of `llama_model_moshi` (src/models/models.h:812 @171527522).

/// Ports `llama_model_moshi`'s `load_arch_hparams` (src/models/moshi.cpp:6 @171527522).
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, for the metadata.
/// - `exc`: where a thrown error is recorded.
///
/// Return: nothing, or `error.Thrown` when a required key is missing.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;

    // The window of every layer, applied by the KV cache (`create_memory`).
    hp.n_swa = (try meta.getKey(u32, .attention_sliding_window, true, exc)).?;

    self.type = switch (hp.nLayer()) {
        16 => .@"1b", // Hibiki-M
        24 => .@"2b", // Hibiki
        else => .unknown,
    };
}

/// Ports `llama_model_moshi`'s `load_arch_tensors` (src/models/moshi.cpp:19 @171527522).
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, for the head's metadata.
/// - `exc`: where a thrown error is recorded.
///
/// Return: nothing, or `error.Thrown` on a bad head size or a missing tensor.
pub fn loadArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();

    // The last vocab entries are input-only (e.g. the initial text token),
    // the head has no logits for them; a model built from metadata only has
    // no tensor to read it from.
    const out_name = llama.arch.tensorName(.output, "weight", -1, -1);
    const n_vocab_out: i64 = if (ml.getTensorMeta(out_name.slice())) |m| m.ne[1] else l.n_vocab;
    if (n_vocab_out < 1 or n_vocab_out > l.n_vocab) {
        return exc.throw(.runtime_error, "tensor 'output.weight' has invalid head size {d} (vocab size {d})", .{ n_vocab_out, l.n_vocab });
    }

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);

    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);
    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ l.n_embd, n_vocab_out }, 0, exc);

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        try self.createTensorQkv(layer, i, l.n_embd, l.n_embd, l.n_embd_gqa, l.n_embd_gqa, 0, exc);
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd }, 0, exc);

        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd }, 0, exc);
    }
}

/// Ports `llama_model_moshi`'s `build_arch_graph` (src/models/moshi.cpp:50 @171527522)
/// and the constructor of its `graph` (src/models/moshi.cpp:54 @171527522).
///
/// Parameters:
/// - `model`: the model.
/// - `b`: the graph builder.
///
/// Return: nothing; the logits and embeddings are in `b.res`.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_embd_head: i64 = hp.nEmbdHeadV(0);

    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), "models/moshi.cpp", 57, "n_embd_head == hparams.n_embd_head_k()");
    llama.impl.assert(n_embd_head == b.n_rot, "models/moshi.cpp", 58, "n_embd_head == n_rot");

    var cur: *llama.impl.llama_c.ggml_tensor = undefined;
    var inpL = b.buildInpEmbd(model.tok_embd.?);

    const inp_pos = b.buildInpPos();

    const inp_attn = b.buildAttnInpKv();

    const inp_out_ids = b.buildInpOutIds();

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];

        cur = b.buildNorm(inpL, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        {
            const qkv = b.buildQkv(layer, cur, n_embd_head, b.n_head, b.n_head_kv, il);
            var Qcur = qkv.q;
            var Kcur = qkv.k;
            const Vcur = qkv.v;

            Qcur = b.buildRope(Qcur, inp_pos, il);
            Kcur = b.buildRope(Kcur, inp_pos, il);

            b.cb(Qcur, "Qcur", il);
            b.cb(Kcur, "Kcur", il);
            b.cb(Vcur, "Vcur", il);

            cur = b.buildAttn(inp_attn, layer.wo, null, layer.wo_s, Qcur, Kcur, Vcur, null, null, null, 1.0 / stdlib.libm.sqrtfInt(n_embd_head), il);
        }

        if (il == b.n_layer - 1) {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
            inpL = llama.impl.llama_c.ggml_get_rows(ctx, inpL, inp_out_ids);
        }

        const ffn_inp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, cur, inpL);
        b.cb(ffn_inp, "ffn_inp", il);

        cur = b.buildNorm(ffn_inp, layer.ffn_norm, null, .rms, il);
        b.cb(cur, "ffn_norm", il);

        cur = b.buildFfn(cur, layer.ffn_up, null, null, layer.ffn_gate, null, null, layer.ffn_down, null, null, null, .silu, .par, il);
        b.cb(cur, "ffn_out", il);

        cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_inp);

        cur = b.buildCvec(cur, il);
        b.cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = b.buildNorm(inpL, model.output_norm, null, .rms, -1);

    b.cb(cur, "result_norm", -1);
    b.res.t_embd = cur;

    cur = b.buildLoraMm(model.output.?, cur, model.output_s);

    // The logits of the input-only tokens, padded with -inf.
    const pad = model.tok_embd.?.ne[1] - model.output.?.ne[1];
    if (pad > 0) {
        var neg_inf: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale_bias(ctx, llama.impl.llama_c.ggml_view_1d(ctx, model.output_norm, 1, 0), 0.0, -std.math.inf(f32));
        neg_inf = llama.impl.llama_c.ggml_repeat_4d(ctx, neg_inf, pad, cur.ne[1], 1, 1);
        cur = llama.impl.llama_c.ggml_concat(ctx, cur, neg_inf, 0);
    }

    b.cb(cur, "result_output", -1);
    b.res.t_logits = cur;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
