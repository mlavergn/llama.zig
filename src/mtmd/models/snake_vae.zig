//! The snake-activated conv decoder of the DAC / Oobleck family, shared by
//! the YuE2 VAE and the MiniMax Music 3 vocoder: input convs, upsampling
//! blocks (SnakeBeta, transposed conv, three dilated residual units), then
//! a SnakeBeta and the output conv.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/snake-vae.cpp` at v1.1.1
//! (`1579b0254`) and the `mtmd_graph_snake_vae` declaration in
//! `llama.cpp/tools/mtmd/models/models.h`. Each declaration names what it
//! ports and the line it began at.
//!
//! `mtmd_graph_snake_vae` is a base class of `mtmd_graph_yue2_gen` and
//! `mtmd_graph_music3_gen`; here its members are free functions over the
//! derived builder's `graph.Graph`.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");

/// Ports `snake` (snake-vae.cpp:5 @1579b0254), a member of
/// `mtmd_graph_snake_vae`: SnakeBeta, alpha and beta folded at conversion,
/// `x + beta * sin(alpha * x)^2`.
///
/// Parameters: `g` the graph; `x` [T, C]; `s` alpha and beta, each [C].
/// Return: [T, C], in `g`'s context.
pub fn snake(g: *const mtmd.graph.Graph, x: mtmd.graph.T, s: *const mtmd.model.SnakeVae.Snake) mtmd.graph.T {
    const ctx0 = g.ctx0;
    const a = llama.impl.llama_c.ggml_reshape_2d(ctx0, s.alpha, 1, mtmd.graph.ne(s.alpha, 0));
    const b = llama.impl.llama_c.ggml_reshape_2d(ctx0, s.beta, 1, mtmd.graph.ne(s.beta, 0));

    // expand reshapes first so mul/sin/sqr/mul/add lands as consecutive nodes, letting backends fuse them
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, a);
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, b);

    const y = llama.impl.llama_c.ggml_sqr(ctx0, llama.impl.llama_c.ggml_sin(ctx0, llama.impl.llama_c.ggml_mul(ctx0, x, a)));
    return llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_mul(ctx0, y, b));
}

/// Ports `conv1d` (snake-vae.cpp:19 @1579b0254), a member of
/// `mtmd_graph_snake_vae`: a same-length conv, stride 1, im2col in F32 (the
/// reference decoders run in FP32).
///
/// Parameters: `x` [T, IC]; `w` [K, IC, OC]; `b` optional [OC]; `dilation`.
/// Return: [T, OC], in `g`'s context.
pub fn conv1d(g: *const mtmd.graph.Graph, x: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, dilation: c_int) mtmd.graph.T {
    const ctx0 = g.ctx0;
    const pad: c_int = @as(c_int, @intCast(@divTrunc(mtmd.graph.ne(w, 0) - 1, 2))) * dilation;
    const col = llama.impl.llama_c.ggml_im2col(ctx0, w, x, 1, 0, pad, 0, dilation, 0, false, llama.impl.llama_c.GGML_TYPE_F32); // [1, T, IC * K]
    var y = llama.impl.llama_c.ggml_mul_mat(
        ctx0,
        llama.impl.llama_c.ggml_reshape_2d(ctx0, col, mtmd.graph.ne(col, 0), mtmd.graph.ne(col, 1) * mtmd.graph.ne(col, 2)),
        llama.impl.llama_c.ggml_reshape_2d(ctx0, w, mtmd.graph.ne(w, 0) * mtmd.graph.ne(w, 1), mtmd.graph.ne(w, 2)),
    );
    if (b != null) {
        y = llama.impl.llama_c.ggml_add(ctx0, y, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
    }
    return y;
}

/// `build_snake_vae`'s `dilations` (snake-vae.cpp:32 @1579b0254): the
/// residual units' dilations.
const dilations = [3]c_int{ 1, 3, 9 };

/// Ports `build_snake_vae` (snake-vae.cpp:31 @1579b0254), a member of
/// `mtmd_graph_snake_vae`.
///
/// Parameters: `x` [T, n_latent]; `vae` the decoder's weights.
/// Return: [T * ratio, n_out], in `g`'s context.
pub fn buildSnakeVae(g: *const mtmd.graph.Graph, x_in: mtmd.graph.T, vae: *const mtmd.model.SnakeVae) mtmd.graph.T {
    const ctx0 = g.ctx0;
    var x = x_in;
    if (vae.in_proj_w != null) {
        x = conv1d(g, x, vae.in_proj_w, vae.in_proj_b, 1);
    }
    x = conv1d(g, x, vae.in_w, vae.in_b, 1);
    for (vae.blocks.items, 0..) |*blk, ib| {
        const stride: c_int = @intCast(@divTrunc(mtmd.graph.ne(blk.up_w, 0), 2));
        const pad: c_int = @divTrunc(stride + 1, 2); // ceil(stride / 2) of the reference
        x = snake(g, x, &blk.act);
        {
            // ConvTranspose1d as GEMM + col2im, same as qwen3tts; up_w: [K, OC, IC]
            const K = mtmd.graph.ne(blk.up_w, 0);
            const OC = mtmd.graph.ne(blk.up_w, 1);
            const w2 = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, llama.impl.llama_c.ggml_reshape_2d(ctx0, blk.up_w, K * OC, mtmd.graph.ne(blk.up_w, 2))));
            const col = llama.impl.llama_c.ggml_mul_mat(ctx0, w2, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x))); // [K * OC, T]
            x = llama.impl.llama_c.ggml_col2im_1d(ctx0, col, stride, @intCast(OC), pad);
        }
        x = llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_reshape_2d(ctx0, blk.up_b, 1, mtmd.graph.ne(blk.up_b, 0)));
        for (blk.res.items, 0..) |*ru, ir| {
            var h = snake(g, x, &ru.act1);
            h = conv1d(g, h, ru.conv1_w, ru.conv1_b, dilations[ir]);
            h = snake(g, h, &ru.act2);
            h = conv1d(g, h, ru.conv2_w, ru.conv2_b, 1);
            x = llama.impl.llama_c.ggml_add(ctx0, x, h);
        }
        g.cb(x, "vae_block", @intCast(ib));
    }
    x = snake(g, x, &vae.post);
    return conv1d(g, x, vae.out_w, vae.out_b, 1);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
