//! The VoxCPM2 AudioVAE encoder: the raw waveform to latent patches; LocEnc
//! then runs on the gen model (LATENT_IN), see `voxcpm2_ref_encode` in
//! `mtmd.zig`.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/voxcpm2-spkenc.cpp` at v1.1.0
//! (`171527522`), and the `mtmd_graph_voxcpm2_spkenc` declaration in
//! `llama.cpp/tools/mtmd/models/models.h`. Each declaration names what it
//! ports and the line it began at.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");

/// Ports `conv` (voxcpm2-spkenc.cpp:3 @171527522), a member of
/// `mtmd_graph_voxcpm2_spkenc`: x `[T, IC]`, causal, `pad` zeros on the
/// left; im2col in F32, the reference AudioVAE runs in FP32.
fn conv(g: *const mtmd.graph.Graph, x_in: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, stride: c_int, dilation: c_int, pad: c_int, depthwise: bool) mtmd.graph.T {
    const ctx0 = g.ctx0;
    var x = x_in;
    if (pad > 0) {
        x = llama.impl.llama_c.ggml_pad_ext(ctx0, x, pad, 0, 0, 0, 0, 0, 0, 0);
    }
    var y: mtmd.graph.T = null;
    if (depthwise) {
        const col = llama.impl.llama_c.ggml_im2col(ctx0, w, llama.impl.llama_c.ggml_reshape_4d(ctx0, x, mtmd.graph.ne(x, 0), 1, mtmd.graph.ne(x, 1), 1), stride, 0, 0, 0, dilation, 0, false, llama.impl.llama_c.GGML_TYPE_F32);
        y = llama.impl.llama_c.ggml_mul_mat(ctx0, col, w); // [T, 1, C]
        y = llama.impl.llama_c.ggml_reshape_2d(ctx0, y, mtmd.graph.ne(y, 0), mtmd.graph.ne(y, 2));
    } else {
        const col = llama.impl.llama_c.ggml_im2col(ctx0, w, x, stride, 0, 0, 0, dilation, 0, false, llama.impl.llama_c.GGML_TYPE_F32); // [IC * K, T]
        y = llama.impl.llama_c.ggml_mul_mat(
            ctx0,
            llama.impl.llama_c.ggml_reshape_2d(ctx0, col, mtmd.graph.ne(col, 0), mtmd.graph.ne(col, 1) * mtmd.graph.ne(col, 2)),
            llama.impl.llama_c.ggml_reshape_2d(ctx0, w, mtmd.graph.ne(w, 0) * mtmd.graph.ne(w, 1), mtmd.graph.ne(w, 2)),
        ); // [T, OC]
    }
    if (b != null) {
        y = llama.impl.llama_c.ggml_add(ctx0, y, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
    }
    return y;
}

/// Ports `build` (voxcpm2-spkenc.cpp:26 @171527522), a member of
/// `mtmd_graph_voxcpm2_spkenc`: the causal AudioVAE encoder, waveform to mu
/// of the latents, 4 latents per output row.
///
/// Parameters: `g` the graph builder; `params` unused.
/// Return: the graph.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    _ = params;
    const vg = mtmd.models.voxcpm2_gen;
    const ctx0 = g.ctx0;
    const m = &g.model.voxcpm2;
    var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena_state.deinit();
    const act: mtmd.models.qwen3tts_gen.Code2Wav = .{ .g = mtmd.graph.Graph.initChild(g), .arena = arena_state.allocator() };

    // the preprocessor hands over the waveform as a single-row "mel"
    const inp_raw = g.buildInpRaw(1);
    var x = llama.impl.llama_c.ggml_reshape_2d(ctx0, inp_raw, mtmd.graph.ne(inp_raw, 0), 1); // [T, 1]

    x = conv(g, x, m.enc_conv_in_w, m.enc_conv_in_b, 1, 1, @intCast(mtmd.graph.ne(m.enc_conv_in_w, 0) - 1), false);
    for (m.enc.items, 0..) |*blk, ib| {
        for (blk.res.items, 0..) |*ru, ir| {
            const dil = vg.res_dilations[ir];
            var h = act.snake(x, ru.act1_alpha, ru.act1_beta);
            h = conv(g, h, ru.conv1_w, ru.conv1_b, 1, dil, @as(c_int, @intCast(mtmd.graph.ne(ru.conv1_w, 0) - 1)) * dil, true);
            h = act.snake(h, ru.act2_alpha, ru.act2_beta);
            h = conv(g, h, ru.conv2_w, ru.conv2_b, 1, 1, 0, false);
            x = llama.impl.llama_c.ggml_add(ctx0, x, h);
        }
        x = act.snake(x, blk.snake_alpha, blk.snake_beta);
        // kernel 2 * stride, the causal padding is one stride
        const stride: c_int = @intCast(@divTrunc(mtmd.graph.ne(blk.conv_w, 0), 2));
        x = conv(g, x, blk.conv_w, blk.conv_b, stride, 1, stride, false);
        g.cb(x, "vae_enc_block", @intCast(ib));
    }
    x = conv(g, x, m.enc_mu_w, m.enc_mu_b, 1, 1, @intCast(mtmd.graph.ne(m.enc_mu_w, 0) - 1), false); // [T / hop, n_latent]

    x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x));
    x = llama.impl.llama_c.ggml_reshape_2d(ctx0, x, vg.n_latent * vg.n_patch, @divTrunc(mtmd.graph.ne(x, 1), vg.n_patch));
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, x);
    return g.gf;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
