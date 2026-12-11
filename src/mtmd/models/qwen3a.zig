//! The Qwen3-ASR audio encoder: the mel spectrogram in 100-frame chunks
//! through three strided conv2d blocks, a ViT with per-chunk positions, and
//! an MLP projector.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/qwen3a.cpp` at v1.1.1 (`1579b0254`).
//! Each declaration names what it ports and the line it began at.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");

/// The `conv_block` lambda (qwen3a.cpp:35 @1579b0254) of `build`: conv
/// output `[OW, OH, C_out, n_chunks]`.
fn convBlock(ctx0: ?*llama.impl.llama_c.ggml_context, x_in: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T) mtmd.graph.T {
    var x = llama.impl.llama_c.ggml_conv_2d(ctx0, w, x_in, 2, 2, 1, 1, 1, 1);
    if (b != null) {
        x = llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_reshape_4d(ctx0, b, 1, 1, mtmd.graph.ne(x, 2), 1));
    }
    return llama.impl.llama_c.ggml_gelu_erf(ctx0, x);
}

/// Ports `qwen3a_tokens_for_frames` (mtmd-model.cpp:4774 @1579b0254), a
/// static member of `mtmd_graph_qwen3a`: audio tokens from `n_frames` mel
/// frames, 13 per 100-frame chunk, ceil^3(tail) otherwise; shared with
/// `n_output_tokens` so they cannot drift.
pub fn tokensForFrames(n_frames: i64) i64 {
    const chunk_size: i64 = 100; // n_window * 2
    const tokens_per_chunk: i64 = 13; // 100 -> 50 -> 25 -> 13 after 3x stride-2 conv2d
    const n_full = @divTrunc(n_frames, chunk_size);
    const n_tail = @rem(n_frames, chunk_size);
    // ceil(ceil(ceil(n_tail / 2) / 2) / 2), one halving per conv layer
    const n_tail_tokens: i64 = if (n_tail == 0) 0 else @divTrunc(@divTrunc(@divTrunc(n_tail + 1, 2) + 1, 2) + 1, 2);
    return n_full * tokens_per_chunk + n_tail_tokens;
}

/// Ports `build` (qwen3a.cpp:3 @1579b0254), a member of
/// `mtmd_graph_qwen3a`.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    _ = params;
    const ctx0 = g.ctx0;
    const model = g.model;
    const hparams = g.hparams;
    // Ref implementation: https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/core/transformers_backend/modeling_qwen3_asr.py

    // inp_raw: [n_frames, n_mel, 1]  (nx=n_frames, ny=n_mel)
    var inp = g.buildInpRaw(1);

    const n_mel = mtmd.graph.ne(inp, 1); // 128
    const chunk_size: i64 = 100; // n_window * 2 (n_window=50 from model config)
    const n_chunks = @divTrunc(mtmd.graph.ne(inp, 0) + chunk_size - 1, chunk_size);
    const n_pre_pad = mtmd.graph.ne(inp, 0);

    mtmd.impl.ggmlAssert(inp.?.type == llama.impl.llama_c.GGML_TYPE_F32, "qwen3a.cpp", 14, "inp->type == GGML_TYPE_F32");

    // zero-pad the last chunk to chunk_size, as the reference pads all chunks to the longest one
    if (@rem(n_pre_pad, chunk_size) > 0) {
        inp = llama.impl.llama_c.ggml_pad(ctx0, inp, @intCast(n_chunks * chunk_size - n_pre_pad), 0, 0, 0);
    }
    const n_frames = mtmd.graph.ne(inp, 0);

    // View mel spectrogram as batched 100-frame chunks: [chunk_size, n_mel, 1, n_chunks]
    inp = llama.impl.llama_c.ggml_view_4d(
        ctx0,
        inp,
        chunk_size,
        n_mel,
        1,
        n_chunks,
        @intCast(n_frames * @sizeOf(f32)), // nb[1]: stride over mel bins
        @intCast(chunk_size * @sizeOf(f32)), // nb[2]: stride for C=1 (unused)
        @intCast(chunk_size * @sizeOf(f32)), // nb[3]: stride over chunks
        0,
    );
    inp = llama.impl.llama_c.ggml_cont(ctx0, inp);
    g.cb(inp, "inp_chunks", -1);

    // 3 x conv2d + gelu
    {
        inp = convBlock(ctx0, inp, model.conv2d_1_w, model.conv2d_1_b);
        inp = convBlock(ctx0, inp, model.conv2d_2_w, model.conv2d_2_b);
        inp = convBlock(ctx0, inp, model.conv2d_3_w, model.conv2d_3_b);
        // inp: [OW=13, OH=16, OC=480, n_chunks]
        g.cb(inp, "after_conv_blocks", -1);
    }

    // permute [OW=25, OH=16, OC=480, n_chunks] -> [OH=16, OC=480, OW=25, n_chunks]
    // reshape to [OH*OC=7680, OW*n_chunks]
    // feature index h+16*c = c*16+f (matches python code)
    inp = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_permute(ctx0, inp, 2, 0, 1, 3));
    inp = llama.impl.llama_c.ggml_reshape_2d(ctx0, inp, mtmd.graph.ne(inp, 0) * mtmd.graph.ne(inp, 1), mtmd.graph.ne(inp, 2) * mtmd.graph.ne(inp, 3));

    // Project to d_model: [d_model, 25*n_chunks]
    inp = llama.impl.llama_c.ggml_mul_mat(ctx0, model.conv_out_w, inp);
    if (model.conv_out_b != null) {
        inp = llama.impl.llama_c.ggml_add(ctx0, inp, model.conv_out_b);
    }
    g.cb(inp, "after_conv_out", -1);

    const n_pos = mtmd.graph.ne(inp, 1); // 25 * n_chunks

    // Per-chunk positional embeddings: repeat pos[0:13] for each chunk
    // (position indices reset 0..12 per chunk, not sequential across chunks)
    {
        const tokens_per_chunk = @divTrunc(n_pos, n_chunks); // 13
        const pos_tmp = llama.impl.llama_c.ggml_view_2d(ctx0, model.position_embeddings, mtmd.graph.ne(model.position_embeddings, 0), tokens_per_chunk, mtmd.graph.nb(model.position_embeddings, 1), 0);
        const tgt = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, mtmd.graph.ne(model.position_embeddings, 0), n_pos);
        inp = llama.impl.llama_c.ggml_add(ctx0, inp, llama.impl.llama_c.ggml_repeat(ctx0, pos_tmp, tgt));
    }

    // drop the outputs of the padding in the last chunk
    const n_out = tokensForFrames(n_pre_pad);
    inp = llama.impl.llama_c.ggml_view_2d(ctx0, inp, mtmd.graph.ne(inp, 0), n_out, mtmd.graph.nb(inp, 1), 0);

    var cur = g.buildVit(inp, n_out, .normal, hparams.ffn_op, null, null, .{}); // pos embd already added above
    g.cb(cur, "after_transformer", -1);

    // MLP projector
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
