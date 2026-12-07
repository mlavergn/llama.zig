//! The Hy-V4-Flash vision encoder graph: HunyuanVL's ViT with a CPU-filled
//! position embedding, then a conv projector with an image newline per row.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/hy-v4.cpp` at v1.1.0 (`171527522`).

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");

/// Ports `build` (mtmd/models/hy-v4.cpp:3 @171527522), a member of `mtmd_graph_hy_v4`.
///
/// Parameters: `g` the graph builder over one image; `params` unused.
/// Return: the graph, owned by `g`'s context.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    _ = params;
    const ctx0 = g.ctx0;
    const model = g.model;
    const merge = g.hparams.n_merge;
    const pw = g.n_patches_x;
    const ph = g.n_patches_y;

    // filled on CPU by mtmd_subcontext::encode(), same as hunyuanvl
    const pos_embd = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, g.n_embd, ph * pw);
    _ = llama.impl.llama_c.ggml_set_name(pos_embd, "hunyuanvl_pos_embd");
    llama.impl.llama_c.ggml_set_input(pos_embd);

    const inp = g.buildInp();
    var cur = g.buildVit(inp, g.n_patches, .normal, g.hparams.ffn_op, pos_embd, null, .{});

    cur = g.buildNorm(cur, model.mm_pre_norm_w, null, .rms, g.eps, -1);

    // [C, W*H] -> [W, H, C] for conv2d
    cur = llama.impl.llama_c.ggml_reshape_3d(ctx0, cur, g.n_embd, pw, ph);
    cur = llama.impl.llama_c.ggml_permute(ctx0, cur, 2, 0, 1, 3);
    cur = llama.impl.llama_c.ggml_cont(ctx0, cur);

    cur = llama.impl.llama_c.ggml_conv_2d(ctx0, model.mm_0_w, cur, merge, merge, 0, 0, 1, 1);
    cur = llama.impl.llama_c.ggml_add(ctx0, cur, llama.impl.llama_c.ggml_reshape_3d(ctx0, model.mm_0_b, 1, 1, mtmd.graph.ne(model.mm_0_b, 0)));
    cur = llama.impl.llama_c.ggml_gelu_erf(ctx0, cur);
    cur = llama.impl.llama_c.ggml_conv_2d(ctx0, model.mm_1_w, cur, 1, 1, 0, 0, 1, 1);
    cur = llama.impl.llama_c.ggml_add(ctx0, cur, llama.impl.llama_c.ggml_reshape_3d(ctx0, model.mm_1_b, 1, 1, mtmd.graph.ne(model.mm_1_b, 0)));

    const ow = @divTrunc(pw, merge);
    const oh = @divTrunc(ph, merge);
    const idim: c_int = @intCast(mtmd.graph.ne(cur, 2));

    var nl = llama.impl.llama_c.ggml_reshape_4d(ctx0, model.image_newline, 1, 1, idim, 1);
    nl = llama.impl.llama_c.ggml_repeat_4d(ctx0, nl, 1, oh, idim, 1);
    cur = llama.impl.llama_c.ggml_concat(ctx0, cur, nl, 0);

    // [OW+1, OH, OC] -> [OC, (OW+1)*OH]
    cur = llama.impl.llama_c.ggml_permute(ctx0, cur, 1, 2, 0, 3);
    cur = llama.impl.llama_c.ggml_cont_2d(ctx0, cur, idim, (ow + 1) * oh);

    llama.impl.llama_c.ggml_build_forward_expand(g.gf, cur);
    return g.gf;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
