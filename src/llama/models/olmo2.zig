//! OLMo 2 and OLMo 3: post-norm decoder blocks -- RMS norms after attention
//! and after the feed-forward -- with queries and keys RMS-normed across
//! the whole projection before they are split into heads; OLMo 3 adds
//! sliding-window layers that use plain RoPE.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/olmo2.cpp` at v1.1.1 (`1579b0254`):
//! `llama_model_olmo2`'s `get_yarn_attn_factor`, `load_arch_hparams`,
//! `load_arch_tensors` and `build_arch_graph`, and its `graph<iswa>`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `llama_model_olmo2`'s `get_yarn_attn_factor` (models/olmo2.cpp:3
/// @1579b0254): old OLMo 3 converters stored the final YaRN magnitude in
/// `rope.scaling.attn_factor`, so the default magnitude is skipped for them.
///
/// Parameters:
///   - `model`: the OLMo 2 model, borrowed for the call.
///   - `cparams`: the context's parameters, borrowed for the call.
///
/// Return: the YaRN attention factor.
pub fn getYarnAttnFactor(model: *const llama.model.Model, cparams: *const llama.cparams.Cparams) f32 {
    // ref: https://github.com/ggml-org/llama.cpp/issues/33191
    const rope_attn_factor: f32 = model.hparams.rope_attn_factor;
    if (cparams.yarn_ext_factor == 0.0 or rope_attn_factor == 1.0 or
        model.hparams.rope_scaling_type_train != llama.impl.llama_c.LLAMA_ROPE_SCALING_TYPE_YARN or
        cparams.rope_scaling_type != llama.impl.llama_c.LLAMA_ROPE_SCALING_TYPE_YARN)
    {
        return model.getYarnAttnFactorBase(cparams);
    }

    llama.impl.logWarn("%s: applying legacy rope.scaling.attn_factor = %.4f as the final YaRN magnitude\n", .{ "get_yarn_attn_factor", @as(f64, rope_attn_factor) });

    return 1.0;
}

/// Ports `llama_model_olmo2`'s `load_arch_hparams` (models/olmo2.cpp:19 @1579b0254).
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;

    var found_swa = false;
    if (try meta.getKey(u32, .attention_sliding_window, false, exc)) |v| {
        hp.n_swa = v;
        found_swa = true;
    }
    if (found_swa and hp.n_swa > 0) {
        hp.swa_type = @backingInt(llama.hparams.SwaType.standard);
        try self.loadSwaPattern(ml, 4, false, exc);

        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        hp.rope_freq_scale_train_swa = 1.0; // See the graph below.
        if (try meta.getKey(f32, .rope_freq_base_swa, false, exc)) |v| hp.rope_freq_base_train_swa = v;
    } else {
        hp.swa_type = @backingInt(llama.hparams.SwaType.none);
    }

    self.type = switch (hp.nLayer()) {
        16 => .@"1b",
        32 => .@"7b",
        40 => .@"13b",
        64 => .@"32b",
        else => .unknown,
    };
}

/// Ports `llama_model_olmo2`'s `load_arch_tensors` (models/olmo2.cpp:43 @1579b0254).
pub fn loadArchTensors(self: *llama.model.Model, _: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();

    const n_embd_head: i64 = @divTrunc(l.n_embd, l.n_head);

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);

    // Output.
    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);
    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        try self.createTensorQkv(layer, i, l.n_embd, l.n_embd, l.n_embd_gqa, l.n_embd_gqa, 0, exc);
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd }, 0, exc);
        layer.attn_q_norm = try self.createTensor(.{ .tensor = .attn_q_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.attn_k_norm = try self.createTensor(.{ .tensor = .attn_k_norm, .suffix = "weight", .bid = i }, &.{l.n_head_kv * n_embd_head}, 0, exc);
        layer.attn_post_norm = try self.createTensor(.{ .tensor = .attn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd }, 0, exc);
        layer.ffn_post_norm = try self.createTensor(.{ .tensor = .ffn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
    }
}

/// Ports `llama_model_olmo2`'s `get_rope_params` (models/olmo2.cpp:70
/// @1579b0254): the global base everywhere, and on the sliding-window layers (OLMo 3) regular RoPE without YaRN.
///
/// Parameters:
/// - `model`: the model.
/// - `cparams`: the context's parameters.
/// - `il`: the layer.
///
/// Return: the layer's RoPE.
pub fn getRopeParams(model: *const llama.model.Model, cparams: *const llama.cparams.Cparams, il: u32) llama.model.RopeParams {
    var res = model.getRopeParamsBase(cparams, il);

    res.freq_base = cparams.rope_freq_base;

    // Regular RoPE on the SWA layers, without YaRN.
    if (model.hparams.isSwa(il)) {
        res.freq_scale = 1.0;
        res.ext_factor = 0.0;
        res.attn_factor = 1.0;
    }

    return res;
}

/// Ports `llama_model_olmo2`'s `build_arch_graph` (models/olmo2.cpp:85 @1579b0254).
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    if (b.hparams.swa_type == @backingInt(llama.hparams.SwaType.standard)) {
        buildGraph(true, model, b);
    } else {
        buildGraph(false, model, b);
    }
}

/// Ports the constructor of `llama_model_olmo2`'s `graph<iswa>`
/// (models/olmo2.cpp:94 @1579b0254).
fn buildGraph(comptime iswa: bool, model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_embd_head: i64 = hp.nEmbdHeadV(0);

    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), "models/olmo2.cpp", 97, "n_embd_head == hparams.n_embd_head_k()");
    llama.impl.assert(n_embd_head == b.n_rot, "models/olmo2.cpp", 98, "n_embd_head == n_rot");

    var inpL: *llama.impl.llama_c.ggml_tensor = b.buildInpEmbd(model.tok_embd.?);

    // The positions.
    const inp_pos = b.buildInpPos();

    const inp_attn = if (iswa) b.buildAttnInpKvIswa() else b.buildAttnInpKv();

    const inp_out_ids = b.buildInpOutIds();

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];
        var inpSA = inpL;

        var cur = inpL;

        // Self-attention.
        {
            // Q, K and V, contiguous and unshaped, and RoPE on Q and K.
            const qkv = b.buildQkvHeads(layer, cur, n_embd_head, b.n_head, n_embd_head, b.n_head_kv, n_embd_head, b.n_head_kv, il, false);
            var Qcur = qkv.q;
            var Kcur = qkv.k;
            var Vcur = qkv.v;
            b.cb(Qcur, "Qcur", il);
            b.cb(Kcur, "Kcur", il);
            b.cb(Vcur, "Vcur", il);

            Qcur = b.buildNorm(Qcur, layer.attn_q_norm, null, .rms, il);
            b.cb(Qcur, "Qcur_normed", il);

            Kcur = b.buildNorm(Kcur, layer.attn_k_norm, null, .rms, il);
            b.cb(Kcur, "Kcur_normed", il);

            Qcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Qcur, n_embd_head, b.n_head, b.n_tokens);
            Kcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Kcur, n_embd_head, b.n_head_kv, b.n_tokens);
            Vcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, n_embd_head, b.n_head_kv, b.n_tokens);

            Qcur = b.buildRope(Qcur, inp_pos, il);
            Kcur = b.buildRope(Kcur, inp_pos, il);
            b.cb(Qcur, "Qcur", il);
            b.cb(Kcur, "Kcur", il);
            b.cb(Vcur, "Vcur", il);

            cur = b.buildAttn(inp_attn, layer.wo, null, Qcur, Kcur, Vcur, null, null, null, 1.0 / stdlib.libm.sqrtfInt(n_embd_head), il);
        }
        if (il == b.n_layer - 1) {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
            inpSA = llama.impl.llama_c.ggml_get_rows(ctx, inpSA, inp_out_ids);
        }
        cur = b.buildNorm(cur, layer.attn_post_norm, null, .rms, il);
        b.cb(cur, "attn_post_norm", il);

        const ffn_inp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, cur, inpSA);
        b.cb(ffn_inp, "ffn_inp", il);

        // The feed-forward network.
        cur = b.buildFfn(ffn_inp, layer.ffn_up, null, layer.ffn_gate, null, layer.ffn_down, null, null, .silu, .par, il);
        b.cb(cur, "ffn_out", il);

        cur = b.buildNorm(cur, layer.ffn_post_norm, null, .rms, -1);
        b.cb(cur, "ffn_post_norm", -1);

        cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_inp);
        b.cb(cur, "ffn_out", il);

        cur = b.buildCvec(cur, il);
        b.cb(cur, "l_out", il);

        // The next layer's input.
        inpL = cur;
    }
    var cur = inpL;

    cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);

    b.cb(cur, "result_norm", -1);
    b.res.t_embd = cur;

    // The LM head.
    cur = b.buildLoraMm(model.output.?, cur);

    b.cb(cur, "result_output", -1);
    b.res.t_logits = cur;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
