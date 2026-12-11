//! CLEF-Omni: the CLEF decision head (`clef.zig`) on a Qwen3-Omni thinker
//! backbone, Qwen3-VL-MoE's (`qwen3vlmoe.zig`) run over the whole batch
//! without a memory and without its LM head -- one score per span, not
//! logits.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/clef-omni.cpp` at v1.1.1
//! (`1579b0254`): `llama_model_clef_omni`'s `load_arch_hparams`,
//! `load_arch_tensors` and `build_arch_graph`, and its `graph`. The head is
//! `llama_clef_head`, ported in `clef.zig` and kept on the `Model` as
//! `clef`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `llama_model_clef_omni`'s `load_arch_hparams` (models/clef-omni.cpp:3 @1579b0254).
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    try llama.models.qwen3vlmoe.loadArchHparams(self, ml, exc);
    try llama.models.clef.loadHeadHparams(self, ml, exc);
}

/// Ports `llama_model_clef_omni`'s `load_arch_tensors` (models/clef-omni.cpp:8 @1579b0254).
pub fn loadArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    try llama.models.qwen3vlmoe.loadArchTensors(self, ml, exc);
    try llama.models.clef.loadHeadTensors(self, ml, exc);
}

/// Ports `llama_model_clef_omni`'s `build_arch_graph` (models/clef-omni.cpp:13 @1579b0254).
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    buildGraph(model, b);
}

/// Ports the constructor of `llama_model_clef_omni`'s `graph`
/// (models/clef-omni.cpp:19 @1579b0254): `llama_model_qwen3vlmoe::graph`'s
/// backbone without the memory module; it also drops `inp_out_ids` (the
/// head reads all tokens) and `build_cvec`, as clef does. The head is always
/// evaluated, so that the graph has the same nodes for every batch.
fn buildGraph(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;

    const n_embd_head: i64 = hp.nEmbdHeadV(0);

    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), "models/clef-omni.cpp", 24, "n_embd_head == hparams.n_embd_head_k()");
    llama.impl.assert(n_embd_head == b.n_rot, "models/clef-omni.cpp", 25, "n_embd_head == n_rot");

    var inpL = b.buildInpEmbd(model.tok_embd.?);

    const inp_pos = b.buildInpPos();

    const inp_attn = llama.models.clef.buildAttnInpCausal(b);

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];
        const inpSA = inpL;

        var cur = b.buildNorm(inpL, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        const qkv = b.buildQkv(layer, cur, n_embd_head, b.n_head, b.n_head_kv, il);
        var Qcur = qkv.q;
        var Kcur = qkv.k;
        const Vcur = qkv.v;

        Qcur = b.buildNorm(Qcur, layer.attn_q_norm, null, .rms, il);
        b.cb(Qcur, "Qcur_normed", il);

        Qcur = b.buildRope(Qcur, inp_pos, il);

        Kcur = b.buildNorm(Kcur, layer.attn_k_norm, null, .rms, il);
        b.cb(Kcur, "Kcur_normed", il);

        Kcur = b.buildRope(Kcur, inp_pos, il);

        cur = b.buildAttn(inp_attn, layer.wo, layer.wo_b, Qcur, Kcur, Vcur, null, null, null, 1.0 / stdlib.libm.sqrtfInt(n_embd_head), il);

        const ffn_inp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, cur, inpSA);
        b.cb(ffn_inp, "ffn_inp", il);

        cur = b.buildNorm(ffn_inp, layer.ffn_norm, null, .rms, il);
        b.cb(cur, "ffn_norm", il);

        cur = b.buildMoeFfn(cur, .{
            .gate_inp = layer.ffn_gate_inp,
            .up_exps = layer.ffn_up_exps,
            .gate_exps = layer.ffn_gate_exps,
            .down_exps = layer.ffn_down_exps.?,
            .n_expert = b.n_expert,
            .n_expert_used = b.n_expert_used,
            .type_op = .silu,
            .norm_w = true,
            .w_scale = hp.expert_weights_scale,
            .gating_op = .softmax,
        }, il);
        b.cb(cur, "ffn_moe_out", il);

        cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_inp);
        b.cb(cur, "l_out", il);

        if (il < @as(c_int, @intCast(hp.n_deepstack_layers))) {
            const t_inp_embd: *llama.impl.llama_c.ggml_tensor = b.res.t_inp_embd.?;
            const ds: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, t_inp_embd, b.n_embd, b.n_tokens, t_inp_embd.nb[1], @as(usize, @intCast((il + 1) * b.n_embd)) * @sizeOf(f32));
            cur = llama.impl.llama_c.ggml_add(ctx, cur, ds);
            b.cb(cur, "deepstack_out", il);
        }

        inpL = cur;
    }

    var cur = b.buildNorm(inpL, model.output_norm, null, .rms, -1);
    b.cb(cur, "result_norm", -1);

    // the head is always evaluated, so that the graph has the same nodes for every batch
    cur = llama.models.clef.buildHead(&model.clef, b, cur);

    b.res.t_embd = cur;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
