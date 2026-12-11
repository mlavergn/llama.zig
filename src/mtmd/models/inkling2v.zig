//! The Inkling 2 vision encoder graph: a ViT with a CLS token, learned
//! position embeddings and 2D RoPE; the patches are merged before the
//! projector.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/inkling2v.cpp` at v1.1.1 (`1579b0254`).

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");

/// Ports `build` (inkling2v.cpp:4 @1579b0254), a member of `mtmd_graph_inkling2v`.
///
/// Parameters: `g` the graph builder over one image; `params` unused.
/// Return: the graph, owned by `g`'s context.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    _ = params;
    const ctx0 = g.ctx0;
    const model = g.model;
    const hparams = g.hparams;

    const n_pos = g.n_patches + 1;
    const pos_w = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, n_pos);
    _ = llama.impl.llama_c.ggml_set_name(pos_w, "pos_w");
    llama.impl.llama_c.ggml_set_input(pos_w);
    const pos_h = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, n_pos);
    _ = llama.impl.llama_c.ggml_set_name(pos_h, "pos_h");
    llama.impl.llama_c.ggml_set_input(pos_h);

    var cur = g.buildInp();
    g.cb(cur, "patch_embd", -1);
    cur = llama.impl.llama_c.ggml_add(ctx0, cur, g.resizePositionEmbeddings(llama.impl.llama_c.GGML_SCALE_MODE_BILINEAR));
    const cls = llama.impl.llama_c.ggml_add(ctx0, model.class_embedding, model.class_position_embedding);
    cur = llama.impl.llama_c.ggml_concat(ctx0, cls, cur, 1);
    g.cb(cur, "embeddings", -1);

    var rope: mtmd.models.kimivl.Rope2d = .{ .pos_a = pos_w, .pos_b = pos_h, .freq_base = hparams.rope_theta };
    cur = g.buildVit(cur, n_pos, .normal, hparams.ffn_op, null, .{ .ctx = &rope, .f = mtmd.models.kimivl.Rope2d.addPos }, .{});
    g.cb(cur, "encoder_out", -1);

    // remove CLS token
    cur = llama.impl.llama_c.ggml_view_2d(ctx0, cur, g.n_embd, g.n_patches, cur.?.nb[1], cur.?.nb[1]);
    cur = g.buildPatchMergePermute(cur, hparams.n_merge);
    cur = g.buildFfn(cur, model.mm_1_w, model.mm_1_b, null, null, model.mm_2_w, model.mm_2_b, .gelu_erf, -1);
    g.cb(cur, "projected", -1);
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, cur);
    return g.gf;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
