//! Domyn-Edge: interleaved sliding-window and global attention with a
//! separate RoPE pattern and a separate SWA rotation width, a weightless Q
//! norm and a weighted K norm, and sandwich norms around attention and the
//! SwiGLU FFN.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/domyn-edge.cpp` at v1.1.0
//! (`171527522`): `llama_model_domyn_edge`'s `load_arch_hparams`,
//! `load_arch_tensors`, `get_rope_params` and `build_arch_graph`, and its
//! `graph`. Also from `llama.cpp/src/models/models.h`: the declaration of
//! `llama_model_domyn_edge`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

// Mirrors the declaration of `llama_model_domyn_edge` (src/models/models.h:3582 @171527522).

/// Ports `llama_model_domyn_edge`'s `load_arch_hparams` (models/domyn-edge.cpp:3 @171527522).
///
/// Parameters:
/// - `self`: the model whose hyperparameters are read.
/// - `ml`: the loader, borrowed for the call.
/// - `exc`: receives the exception on a throw.
///
/// Return: nothing, or `error.Thrown` on a missing key or an SWA rotation
/// wider than the SWA head.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;
    hp.n_swa = (try meta.getKey(u32, .attention_sliding_window, true, exc)).?;
    // Required: the base loader defaults it to n_rot_full if the key is not
    // found.
    hp.n_rot_swa = (try meta.getKey(u32, .rope_dimension_count_swa, true, exc)).?;
    // RoPE cannot rotate more dims than the SWA head has: the CPU aborts,
    // GPU backends read past the row.
    if (hp.n_rot_swa > hp.n_embd_head_k_swa) {
        return exc.throw(.runtime_error, "invalid n_rot_swa: {d}, max {d}", .{ hp.n_rot_swa, hp.n_embd_head_k_swa });
    }

    hp.swa_type = @backingInt(llama.hparams.SwaType.standard);

    _ = try meta.getArr(u32, .attention_sliding_window_pattern, &hp.is_swa_impl, true, exc);
    _ = try meta.getArr(u32, .attention_rope_pattern, &hp.rope_pattern, true, exc);

    // Only for print_info and the saver; get_rope_params uses cparams.
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;

    self.type = switch (hp.nLayer()) {
        36 => .@"4b",
        else => .unknown,
    };
}

/// Ports `llama_model_domyn_edge`'s `load_arch_tensors` (models/domyn-edge.cpp:28 @171527522).
///
/// Parameters:
/// - `self`: the model whose tensors are created.
/// - `exc`: receives the exception on a throw.
///
/// Return: nothing, or `error.Thrown` on a missing or misshapen tensor.
pub fn loadArchTensors(self: *llama.model.Model, _: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;
    const nr = llama.loader.tensor_not_required;

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);
    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);
    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, nr, exc);

    // Without an output, the input token embedding is used.
    if (self.output == null) {
        self.output = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, llama.loader.tensor_duplicated, exc);
    }

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];
        const iu: u32 = @intCast(i);
        const n_embd_head_i: i64 = hp.nEmbdHeadK(iu);
        const n_embd_k_i: i64 = hp.nEmbdKGqa(iu);
        const n_embd_v_i: i64 = hp.nEmbdVGqa(iu);

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.attn_post_norm = try self.createTensor(.{ .tensor = .attn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        const n_embd_q_i = n_embd_head_i * l.n_head;
        try self.createTensorQkv(layer, i, l.n_embd, n_embd_q_i, n_embd_k_i, n_embd_v_i, 0, exc);
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ n_embd_head_i * l.n_head, l.n_embd }, 0, exc);

        // The K norm has a learnable weight; the Q norm does not.
        layer.attn_k_norm = try self.createTensor(.{ .tensor = .attn_k_norm, .suffix = "weight", .bid = i }, &.{n_embd_head_i}, 0, exc);

        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.ffn_post_norm = try self.createTensor(.{ .tensor = .ffn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd }, 0, exc);
    }
}

/// Ports `llama_model_domyn_edge`'s `get_rope_params` (models/domyn-edge.cpp:65 @171527522):
/// the RoPE of a layer, for the graph and the K-shift alike.
///
/// Parameters:
/// - `model`: the model.
/// - `cparams`: the context's parameters.
/// - `il`: the layer.
///
/// Return: the layer's RoPE parameters.
pub fn getRopeParams(model: *const llama.model.Model, cparams: *const llama.cparams.Cparams, il: u32) llama.model.RopeParams {
    var res = model.getRopeParamsBase(cparams, il);

    // The SWA layers use the global base and scale.
    res.freq_base = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;

    return res;
}

/// Ports `llama_model_domyn_edge`'s `build_arch_graph` (models/domyn-edge.cpp:162 @171527522).
///
/// Parameters:
/// - `model`: the model, borrowed for the build.
/// - `b`: the graph builder.
///
/// Return: nothing; the graph is in `b`.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    buildGraph(model, b);
}

/// Ports the constructor of `llama_model_domyn_edge`'s `graph`
/// (models/domyn-edge.cpp:75 @171527522).
fn buildGraph(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;

    var cur: *llama.impl.llama_c.ggml_tensor = undefined;
    var inpL: *llama.impl.llama_c.ggml_tensor = b.buildInpEmbd(model.tok_embd.?);
    const inp_pos = b.buildInpPos();

    const inp_attn = b.buildAttnInpKvIswa();

    const inp_out_ids = b.buildInpOutIds();

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const iu: u32 = @intCast(il);
        const layer = &model.layers[iu];
        const n_embd_head: i64 = hp.nEmbdHeadK(iu);
        const n_head_il: i64 = hp.nHead(iu);
        const n_head_kv_il: i64 = hp.nHeadKv(iu);
        const kq_scale: f32 = 1.0 / stdlib.libm.sqrtfInt(n_embd_head);

        var residual = inpL;

        // The pre-attention norm.
        cur = b.buildNorm(inpL, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        const qkv = b.buildQkv(layer, cur, n_embd_head, n_head_il, n_head_kv_il, il);
        var Qcur = qkv.q;
        var Kcur = qkv.k;
        const Vcur = qkv.v;

        // The Q norm: an RMS norm without a learnable weight
        // (elementwise_affine=False).
        Qcur = b.buildNorm(Qcur, null, null, .rms, il);
        b.cb(Qcur, "Qcur_normed", il);

        // The K norm: an RMS norm with a learnable weight.
        Kcur = b.buildNorm(Kcur, layer.attn_k_norm, null, .rms, il);
        b.cb(Kcur, "Kcur_normed", il);

        // build_rope applies RoPE only where the layer is a RoPE layer.
        Qcur = b.buildRope(Qcur, inp_pos, il);
        b.cb(Qcur, "Qcur_rope", il);

        Kcur = b.buildRope(Kcur, inp_pos, il);
        b.cb(Kcur, "Kcur_rope", il);

        cur = b.buildAttn(inp_attn, layer.wo, null, layer.wo_s, Qcur, Kcur, Vcur, null, null, null, kq_scale, il);
        b.cb(cur, "attn_out", il);

        // The post-attention norm, on the attention output before the
        // residual add.
        cur = b.buildNorm(cur, layer.attn_post_norm, null, .rms, il);
        b.cb(cur, "attn_post_norm", il);

        if (il == b.n_layer - 1) {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
            residual = llama.impl.llama_c.ggml_get_rows(ctx, residual, inp_out_ids);
        }

        const ffn_inp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, cur, residual);
        b.cb(ffn_inp, "ffn_inp", il);

        // The pre-FFN norm.
        cur = b.buildNorm(ffn_inp, layer.ffn_norm, null, .rms, il);
        b.cb(cur, "ffn_norm", il);

        // The SwiGLU FFN.
        cur = b.buildFfn(cur, layer.ffn_up, null, null, layer.ffn_gate, null, null, layer.ffn_down, null, null, null, .silu, .par, il);
        b.cb(cur, "ffn_out", il);

        // The post-FFN norm, on the FFN output before the residual add.
        cur = b.buildNorm(cur, layer.ffn_post_norm, null, .rms, il);
        b.cb(cur, "ffn_post_norm", il);

        cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_inp);
        inpL = b.buildCvec(cur, il);
        b.cb(inpL, "l_out", il);
    }

    cur = b.buildNorm(inpL, model.output_norm, null, .rms, -1);
    b.cb(cur, "result_norm", -1);
    b.res.t_embd = cur;

    cur = b.buildLoraMm(model.output.?, cur, model.output_s);
    b.cb(cur, "result_output", -1);
    b.res.t_logits = cur;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
