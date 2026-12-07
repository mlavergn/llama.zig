//! The MuseGlimmer vision encoder: a 2D-RoPE ViT with block-diagonal window
//! attention (every `sparse_factor`-th and the last layer global), a pixel
//! shuffle, the adapter MLP and the LLM's vision projection.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/muse-glimmer.cpp` at v1.1.0 (`171527522`).

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");

/// The `inp_i32` lambda (mtmd/models/muse-glimmer.cpp:21 @171527522): a named I32 input.
fn inpI32(g: *mtmd.graph.Graph, name: [*:0]const u8, n: i64) mtmd.graph.T {
    const t = llama.impl.llama_c.ggml_new_tensor_1d(g.ctx0, llama.impl.llama_c.GGML_TYPE_I32, n);
    _ = llama.impl.llama_c.ggml_set_name(t, name);
    llama.impl.llama_c.ggml_set_input(t);
    return t;
}

/// Ports `build` (mtmd/models/muse-glimmer.cpp:14 @171527522), a member of `mtmd_graph_muse_glimmer`.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    _ = params;
    const ctx0 = g.ctx0;
    const model = g.model;
    const hparams = g.hparams;
    const n_embd = g.n_embd;
    const ds = hparams.n_merge; // downsample factor (2)
    const sf = hparams.muse_glimmer_sparse_factor; // 4
    const n_tok = g.n_patches;
    const n_out = @divTrunc(g.n_patches_x, ds) * @divTrunc(g.n_patches_y, ds);
    const rope_base = hparams.rope_theta; // 10000

    const pos_w = inpI32(g, "muse_glimmer_pos_w", n_tok);
    const pos_h = inpI32(g, "muse_glimmer_pos_h", n_tok);
    const sp_perm = inpI32(g, "muse_glimmer_sp_perm", n_tok);
    const inv_perm = inpI32(g, "muse_glimmer_inv_perm", n_tok);
    const ds_perm = inpI32(g, "muse_glimmer_ds_perm", n_tok);

    // block-diagonal window mask (sparse layers), f16 with flash attn
    const sp_mask = g.buildInpAttnMask(n_tok, n_tok, 0);

    // patchify via build_inp (conv2d over raw pixels) + bilinear-resized learned pos-emb
    // pos-emb grid is resized with height and width swapped, to match the trainer reference
    const n_per_side: c_int = @intFromFloat(@sqrt(@as(f64, @floatFromInt(mtmd.graph.ne(model.position_embeddings, 1)))));
    var pos_embd = llama.impl.llama_c.ggml_reshape_3d(ctx0, model.position_embeddings, g.n_embd, n_per_side, n_per_side);
    pos_embd = llama.impl.llama_c.ggml_permute(ctx0, pos_embd, 2, 0, 1, 3);
    pos_embd = llama.impl.llama_c.ggml_interpolate(ctx0, pos_embd, g.n_patches_y, g.n_patches_x, g.n_embd, 1, llama.impl.llama_c.GGML_SCALE_MODE_BILINEAR);
    pos_embd = llama.impl.llama_c.ggml_permute(ctx0, pos_embd, 1, 2, 0, 3);
    pos_embd = llama.impl.llama_c.ggml_cont_2d(ctx0, pos_embd, g.n_embd, n_tok);

    var x = g.buildInp(); // [n_embd, n_tok, 1]
    x = llama.impl.llama_c.ggml_add(ctx0, x, pos_embd);
    g.cb(x, "after_posemb", -1);

    // group patches into pgrid x pgrid windows (sparse attention order)
    x = llama.impl.llama_c.ggml_get_rows(ctx0, x, sp_perm);
    g.cb(x, "after_sp_perm", -1);

    // per-layer mask: sparse layers get sp_mask, global layers (every sf-th and last) get none
    const attn_mask_layers = try std.heap.c_allocator.alloc(mtmd.graph.T, @intCast(g.n_layer));
    defer std.heap.c_allocator.free(attn_mask_layers);
    for (attn_mask_layers, 0..) |*m, i| {
        const il: c_int = @intCast(i);
        const is_global = (il == g.n_layer - 1) or (@rem(il + 1, sf) == 0);
        m.* = if (is_global) null else sp_mask;
    }

    // 2D RoPE: first half of head_dim uses width pos, second half uses height pos
    var rope: mtmd.models.kimivl.Rope2d = .{ .pos_a = pos_w, .pos_b = pos_h, .freq_base = rope_base };

    // pre_ln, per-layer transformer, post_ln (all inside build_vit); reference uses exact (erf) GELU
    x = g.buildVit(x, n_tok, .normal, .gelu_erf, null, .{ .ctx = &rope, .f = mtmd.models.kimivl.Rope2d.addPos }, .{ .attn_mask_layers = attn_mask_layers });

    // un-permute back to original grid order
    x = llama.impl.llama_c.ggml_get_rows(ctx0, x, inv_perm);
    g.cb(x, "after_inv_perm", -1);

    // pixel-shuffle downsample: gather f*f spatial neighbors then concat channel-outer.
    // out[c*(ds*ds)+s, o] = x[ds_perm gathered][o*(ds*ds)+s, c]
    x = llama.impl.llama_c.ggml_get_rows(ctx0, x, ds_perm); // [n_embd, n_tok], grouped
    x = llama.impl.llama_c.ggml_reshape_3d(ctx0, x, n_embd, ds * ds, n_out); // [c, s, o]
    x = llama.impl.llama_c.ggml_permute(ctx0, x, 1, 0, 2, 3); // [s, c, o]
    x = llama.impl.llama_c.ggml_cont(ctx0, x);
    x = llama.impl.llama_c.ggml_reshape_2d(ctx0, x, n_embd * ds * ds, n_out); // [6144, n_out]
    g.cb(x, "encoder_out", -1);

    // adapter (6144->4096->4096, exact GELU each) + LLM vision_projection (4096->6656)
    x = g.buildMm(model.mm_0_w, x);
    x = llama.impl.llama_c.ggml_gelu_erf(ctx0, x);
    x = g.buildMm(model.mm_1_w, x);
    x = llama.impl.llama_c.ggml_gelu_erf(ctx0, x);
    x = g.buildMm(model.mm_2_w, x); // [6656, n_out]
    g.cb(x, "projected", -1);

    llama.impl.llama_c.ggml_build_forward_expand(g.gf, x);
    return g.gf;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
