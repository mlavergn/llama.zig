//! Fish Audio S2 voice cloning: the raw 44.1 kHz reference clip through the
//! codec encoder and the RVQ, to one backbone input row per frame (and the
//! codes of the clip, read back as the gen-side reference). Activations are
//! `[C, T]`; a conv is a sum of matmuls over tap-shifted views, exact in
//! F32 with no im2col buffer.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/fish-s2-spkenc.cpp` at v1.1.1
//! (`1579b0254`) and the `mtmd_graph_fish_s2_spkenc` declaration in
//! `llama.cpp/tools/mtmd/models/models.h`. Each declaration names what it
//! ports and the line it began at.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");
const stdlib = @import("stdlib");

/// `n_enc_tfm_layer` (mtmd/models/models.h:721 @1579b0254), a static member
/// of `mtmd_graph_fish_s2_spkenc`: the codec encoder's transformer layers,
/// the rest of `model.layers` is the quantizer pre_module.
pub const n_enc_tfm_layer: c_int = 4;
/// `n_tfm_layer` (mtmd/models/models.h:722 @1579b0254), a static member of `mtmd_graph_fish_s2_spkenc`.
pub const n_tfm_layer: c_int = 12;

/// `DAC_DILATIONS` (fish-s2-spkenc.cpp:83 @1579b0254), a static local of `build`.
const dac_dilations = [_]c_int{ 1, 3, 9 };

/// Ports `conv` (fish-s2-spkenc.cpp:11 @1579b0254), a member of
/// `mtmd_graph_fish_s2_spkenc`: a causal conv, `w` taps-major
/// `[stride * IC, OC, K / stride]` (see conversion/fish_s2.py).
fn conv(g: *const mtmd.graph.Graph, x_in: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, stride: c_int, dilation: c_int) mtmd.graph.T {
    const ctx0 = g.ctx0;
    var x = x_in;
    const n_tap = mtmd.graph.ne(w, 2);
    const pad: c_int = @intCast((n_tap - 1) * stride * dilation);
    if (pad > 0) {
        x = llama.impl.llama_c.ggml_pad_ext(ctx0, x, 0, 0, pad, 0, 0, 0, 0, 0);
    }
    if (stride > 1) {
        // stride frames per column, then each tap group is one matmul
        x = llama.impl.llama_c.ggml_reshape_2d(ctx0, x, mtmd.graph.ne(x, 0) * stride, @divTrunc(mtmd.graph.ne(x, 1), stride));
    }
    const n_out = mtmd.graph.ne(x, 1) - (n_tap - 1) * dilation;
    var y: mtmd.graph.T = null;
    var k: i64 = 0;
    while (k < n_tap) : (k += 1) {
        const wk = llama.impl.llama_c.ggml_view_2d(ctx0, w, mtmd.graph.ne(w, 0), mtmd.graph.ne(w, 1), mtmd.graph.nb(w, 1), @as(usize, @intCast(k)) * mtmd.graph.nb(w, 2));
        const xk = llama.impl.llama_c.ggml_view_2d(ctx0, x, mtmd.graph.ne(x, 0), n_out, mtmd.graph.nb(x, 1), @as(usize, @intCast(k * dilation)) * mtmd.graph.nb(x, 1));
        const yk = llama.impl.llama_c.ggml_mul_mat(ctx0, wk, xk);
        y = if (y != null) llama.impl.llama_c.ggml_add(ctx0, y, yk) else yk;
    }
    return llama.impl.llama_c.ggml_add(ctx0, y, b);
}

/// Ports `snake` (fish-s2-spkenc.cpp:34 @1579b0254), a member of
/// `mtmd_graph_fish_s2_spkenc`: `x + sin(alpha * x)^2 / alpha`, `beta = 1 /
/// alpha` folded at conversion.
fn snake(g: *const mtmd.graph.Graph, x: mtmd.graph.T, alpha: mtmd.graph.T, beta: mtmd.graph.T) mtmd.graph.T {
    const ctx0 = g.ctx0;
    const s = llama.impl.llama_c.ggml_sqr(ctx0, llama.impl.llama_c.ggml_sin(ctx0, llama.impl.llama_c.ggml_mul(ctx0, x, alpha)));
    return llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_mul(ctx0, s, beta));
}

/// Ports `convnext` (fish-s2-spkenc.cpp:40 @1579b0254), a member of
/// `mtmd_graph_fish_s2_spkenc`: causal depthwise conv (`w [C, K]`) ->
/// LayerNorm -> pwconv1 -> GELU -> pwconv2 -> layer scale -> residual.
fn convnext(g: *const mtmd.graph.Graph, x: mtmd.graph.T, blk: *const mtmd.model.Code2Wav.UpsampleBlock) mtmd.graph.T {
    const ctx0 = g.ctx0;
    const n_tap = mtmd.graph.ne(blk.dwconv_w, 1);
    const n_pos = mtmd.graph.ne(x, 1);
    const xp = llama.impl.llama_c.ggml_pad_ext(ctx0, x, 0, 0, @intCast(n_tap - 1), 0, 0, 0, 0, 0);
    var h: mtmd.graph.T = null;
    var k: i64 = 0;
    while (k < n_tap) : (k += 1) {
        const wk = llama.impl.llama_c.ggml_view_1d(ctx0, blk.dwconv_w, mtmd.graph.ne(blk.dwconv_w, 0), @as(usize, @intCast(k)) * mtmd.graph.nb(blk.dwconv_w, 1));
        const xk = llama.impl.llama_c.ggml_view_2d(ctx0, xp, mtmd.graph.ne(xp, 0), n_pos, mtmd.graph.nb(xp, 1), @as(usize, @intCast(k)) * mtmd.graph.nb(xp, 1));
        const hk = llama.impl.llama_c.ggml_mul(ctx0, xk, wk);
        h = if (h != null) llama.impl.llama_c.ggml_add(ctx0, h, hk) else hk;
    }
    h = llama.impl.llama_c.ggml_add(ctx0, h, blk.dwconv_b);
    h = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul(ctx0, llama.impl.llama_c.ggml_norm(ctx0, h, 1e-6), blk.norm_w), blk.norm_b);
    h = llama.impl.llama_c.ggml_gelu_erf(ctx0, llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, blk.pw1_w, h), blk.pw1_b));
    h = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, blk.pw2_w, h), blk.pw2_b);
    return llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_mul(ctx0, h, blk.gamma));
}

/// The `build`'s `zero_state` lambda (fish-s2-spkenc.cpp:67 @1579b0254).
fn zeroState(dec: *mtmd.models.qwen3tts_gen.Code2Wav, name: []const u8, n0: i64, n1: i64) mtmd.clip.Error!void {
    const ctx0 = dec.g.ctx0;
    const t = llama.impl.llama_c.ggml_fill(ctx0, llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n0, n1), 0.0);
    try dec.state_in.put(dec.arena, name, t);
}

/// The `build`'s `transformer` lambda (fish-s2-spkenc.cpp:70 @1579b0254):
/// the windowed causal transformer on a cold start, zero state, positions
/// from 0.
fn transformer(g: *const mtmd.graph.Graph, dec: *mtmd.models.qwen3tts_gen.Code2Wav, cur_in: mtmd.graph.T, il0: c_int, il1: c_int, window: i64, norm_w: mtmd.graph.T) mtmd.clip.Error!mtmd.graph.T {
    const model = g.model;
    var cur = cur_in;
    const n_kv = mtmd.graph.ne(model.layers.items[@intCast(il0)].k_w, 1);
    try zeroState(dec, "tfm_pos", 1, 1);
    var il = il0;
    while (il < il1) : (il += 1) {
        try zeroState(dec, try mtmd.impl.stringFormat(dec.arena, "tfm_k_%d", .{il}), n_kv, window - 1);
        try zeroState(dec, try mtmd.impl.stringFormat(dec.arena, "tfm_v_%d", .{il}), n_kv, window - 1);
        cur = dec.tfmLayerForward(cur, &model.layers.items[@intCast(il)], il, window);
    }
    return llama.impl.llama_c.ggml_mul(g.ctx0, llama.impl.llama_c.ggml_rms_norm(g.ctx0, cur, g.hparams.wav_tfm_eps), norm_w);
}

/// The `build`'s `page` lambda (fish-s2-spkenc.cpp:117 @1579b0254): page
/// `gi` of a merged 3D table.
fn page(ctx0: ?*llama.impl.llama_c.ggml_context, t: mtmd.graph.T, gi: i64) mtmd.graph.T {
    return llama.impl.llama_c.ggml_view_2d(ctx0, t, mtmd.graph.ne(t, 0), mtmd.graph.ne(t, 1), mtmd.graph.nb(t, 1), @as(usize, @intCast(gi)) * mtmd.graph.nb(t, 2));
}

/// The `build`'s `vq` lambda (fish-s2-spkenc.cpp:110 @1579b0254): the
/// nearest entry by cosine similarity, then the entry through out_proj is
/// removed from the residual.
fn vq(ctx0: ?*llama.impl.llama_c.ggml_context, z: *mtmd.graph.T, in_w: mtmd.graph.T, in_b: mtmd.graph.T, cb_norm: mtmd.graph.T, table: mtmd.graph.T) mtmd.graph.T {
    var e = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, in_w, z.*), in_b);
    e = llama.impl.llama_c.ggml_l2_norm(ctx0, e, 1e-12);
    const idx = llama.impl.llama_c.ggml_argmax(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, cb_norm, e));
    z.* = llama.impl.llama_c.ggml_sub(ctx0, z.*, llama.impl.llama_c.ggml_get_rows(ctx0, table, idx));
    return idx;
}

/// Ports `build` (fish-s2-spkenc.cpp:58 @1579b0254), a member of
/// `mtmd_graph_fish_s2_spkenc`, for `mtmd_get_graph_builder`'s
/// `PROJECTOR_TYPE_FISH_S2_SPKENC` arm (mtmd-graph.cpp:980 @1579b0254):
/// encoder, quantizer pre_module, RVQ, then the backbone rows.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    _ = params;
    const ctx0 = g.ctx0;
    const model = g.model;
    const hparams = g.hparams;
    const c2w = &model.c2w;

    var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // the preprocessor hands over the waveform as a single-row "mel", [n_samples, 1] is also [1, n_samples]
    const inp_raw = g.buildInpRaw(1);
    var x = llama.impl.llama_c.ggml_reshape_2d(ctx0, inp_raw, 1, mtmd.graph.ne(inp_raw, 0));

    // windowed causal transformer on a cold start: zero state, positions from 0
    var dec: mtmd.models.qwen3tts_gen.Code2Wav = .{ .g = mtmd.graph.Graph.initChild(g), .arena = arena };

    // encoder: entry conv, 4x (3 residual units, Snake, strided conv), transformer, Snake, post conv
    x = conv(g, x, c2w.dac_entry_w, c2w.dac_entry_b, 1, 1);
    for (c2w.dac.items) |*blk| {
        for (blk.res.items, 0..) |*res, ir| {
            var h = snake(g, x, res.act1_alpha, res.act1_beta);
            h = conv(g, h, res.conv1_w, res.conv1_b, 1, dac_dilations[ir]);
            h = snake(g, h, res.act2_alpha, res.act2_beta);
            h = conv(g, h, res.conv2_w, res.conv2_b, 1, 1);
            x = llama.impl.llama_c.ggml_add(ctx0, x, h);
        }
        x = snake(g, x, blk.snake_alpha, blk.snake_beta);
        x = conv(g, x, blk.conv_w, blk.conv_b, @intCast(@divTrunc(mtmd.graph.ne(blk.conv_w, 0), mtmd.graph.ne(x, 0))), 1);
    }
    x = try transformer(g, &dec, x, 0, n_enc_tfm_layer, 512, model.post_ln_w);
    x = snake(g, x, c2w.dac_post_snake_alpha, c2w.dac_post_snake_beta);
    x = conv(g, x, c2w.dac_post_conv_w, c2w.dac_post_conv_b, 1, 1);
    g.cb(x, "codec_enc", -1);

    // quantizer: 2x (strided conv + ConvNeXt), transformer
    for (c2w.upsample.items) |*down| {
        x = conv(g, x, down.conv_w, down.conv_b, @intCast(@divTrunc(mtmd.graph.ne(down.conv_w, 0), mtmd.graph.ne(x, 0))), 1);
        x = convnext(g, x, down);
    }
    var z = try transformer(g, &dec, x, n_enc_tfm_layer, @intCast(model.layers.items.len), 128, c2w.tfm_output_norm_w);
    g.cb(z, "codec_latent", -1);

    const n_cb = mtmd.graph.ne(model.gen_code_embd_w, 2);
    const idx = try arena.alloc(mtmd.graph.T, @intCast(n_cb));
    idx[0] = vq(ctx0, &z, c2w.quant_first_in_w, c2w.quant_first_in_b, c2w.quant_first_cb_norm_w, c2w.quant_first_cb_w);
    var gi: i64 = 1;
    while (gi < n_cb) : (gi += 1) {
        const rb = c2w.quant_rest_in_b;
        const in_b = llama.impl.llama_c.ggml_view_1d(ctx0, rb, mtmd.graph.ne(rb, 0), @as(usize, @intCast(gi - 1)) * mtmd.graph.nb(rb, 1));
        idx[@intCast(gi)] = vq(ctx0, &z, page(ctx0, c2w.quant_rest_in_w, gi - 1), in_b, page(ctx0, c2w.quant_rest_cb_norm_w, gi - 1), page(ctx0, c2w.quant_rest_cb_w, gi - 1));
    }
    // codes of the clip, read back as the gen-side reference
    for (idx, 0..) |t, k| {
        _ = llama.impl.llama_c.ggml_set_name(t, (try mtmd.impl.stringFormat(arena, "out_ref_code_%zu", .{k})).ptr);
        llama.impl.llama_c.ggml_set_output(t);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, t);
    }

    var out: mtmd.graph.T = null;
    if (hparams.spkenc_drama3_rows) {
        // drama3 backbone row: (E_lm[semantic] + E_cb[1][code 1]) / sqrt(2), see mtmd_graph_drama3_gen::build_tower()
        out = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_get_rows(ctx0, model.gen_code_out_embd_w, idx[0]), llama.impl.llama_c.ggml_get_rows(ctx0, page(ctx0, model.gen_code_embd_w, 1), idx[1]));
        out = llama.impl.llama_c.ggml_scale(ctx0, out, 1.0 / @sqrt(@as(f32, 2.0)));
    } else {
        // backbone row: (E_lm[semantic] + sum of E_cb[g][code g]) / sqrt(n_cb + 1), same as fish_s2_gen
        out = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_get_rows(ctx0, model.gen_code_out_embd_w, idx[0]), llama.impl.llama_c.ggml_get_rows(ctx0, page(ctx0, model.gen_code_embd_w, 0), idx[0]));
        gi = 1;
        while (gi < n_cb) : (gi += 1) {
            out = llama.impl.llama_c.ggml_add(ctx0, out, llama.impl.llama_c.ggml_get_rows(ctx0, page(ctx0, model.gen_code_embd_w, gi), idx[@intCast(gi)]));
        }
        out = llama.impl.llama_c.ggml_scale(ctx0, out, 1.0 / stdlib.libm.sqrtfInt(n_cb + 1));
    }
    g.cb(out, "spk_rows", -1);
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, out);

    return g.gf;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
