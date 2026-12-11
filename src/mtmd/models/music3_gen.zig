//! The MiniMax Music 3 generator's mtmd graphs; the flow-matching loop is
//! `mtmd.zig`'s `genWavMusic3`:
//!
//! - GEN_CODE: the depth decoder of one frame: backbone hidden rows (cond,
//!   then uncond with guidance) and the semantic code to the 8 codes, the
//!   next backbone input and the condition row (the 8 hidden states of the
//!   frame mixed)
//! - FLOW_COND: the condition rows of a window to the DiT condition,
//!   resampled to the latent rate
//! - FLOW_STEP: one DiT pass, cond and uncond rows as a batch of 2
//! - GEN_WAV: the DAC decoder, latent rows to interleaved stereo PCM
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/music3-gen.cpp` at v1.1.1
//! (`1579b0254`), the `mtmd_graph_music3_gen` declaration in
//! `llama.cpp/tools/mtmd/models/models.h`, and the
//! `PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN` arm of `mtmd_get_graph_builder`
//! (`llama.cpp/tools/mtmd/mtmd-graph.cpp`). Each declaration names what it
//! ports and the line it began at.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");
const stdlib = @import("stdlib");

/// `n_latent` (mtmd/models/models.h:818 @1579b0254): two channels of 64.
pub const n_latent: c_int = 128;
/// `n_channels` (mtmd/models/models.h:819 @1579b0254).
pub const n_channels: c_int = 2;
/// `vae_ratio` (mtmd/models/models.h:820 @1579b0254): output samples per latent frame.
pub const vae_ratio: c_int = 512;
/// `dit_d_head` (mtmd/models/models.h:821 @1579b0254).
pub const dit_d_head: c_int = 64;
/// `dit_n_rot` (mtmd/models/models.h:822 @1579b0254): partial rotary.
pub const dit_n_rot: c_int = 32;
/// `dit_theta` (mtmd/models/models.h:823 @1579b0254).
pub const dit_theta: f32 = 10000.0;
/// `dit_eps` (mtmd/models/models.h:824 @1579b0254).
pub const dit_eps: f32 = 1e-5;
/// `top_k` (mtmd/models/models.h:825 @1579b0254).
pub const top_k: c_int = 50;
/// `depth_cfg` (mtmd/models/models.h:828 @1579b0254): sampling and flow
/// matching of the reference (encoders.py, denoise.py).
pub const depth_cfg: f32 = 1.5;
/// `dit_cfg` (mtmd/models/models.h:829 @1579b0254).
pub const dit_cfg: f32 = 1.7;
/// `flow_steps` (mtmd/models/models.h:830 @1579b0254).
pub const flow_steps: c_int = 30;
/// `n_overlap` (mtmd/models/models.h:831 @1579b0254): latent frames shared by
/// neighboring windows.
pub const n_overlap: c_int = 172;

/// Ports `latent_frames` (music3-gen.cpp:6 @1579b0254), a static member of
/// `mtmd_graph_music3_gen`: the latent frames of a window of `n_frames`, see
/// MiniMaxMusic3ConditionEncoder of the reference.
///
/// Parameters: `n_frames` backbone frames.
/// Return: at least 1.
pub fn latentFrames(n_frames: i64) i64 {
    const n: f64 = @as(f64, @floatFromInt(n_frames)) * 44100.0 / 24000.0 * 960.0 / 512.0;
    return @max(1, @as(i64, @intFromFloat(n)));
}

/// The builder's parameters, as `mtmd_get_graph_builder` derives them.
const Builder = struct {
    g: *mtmd.graph.Graph,
    gen_process: mtmd.impl.GenProcessType,
    n_rows: c_int, // GEN_CODE: backbone rows, FLOW_COND: frames, FLOW_STEP and GEN_WAV: latent frames
    n_out: c_int, // FLOW_COND: latent frames
    cfg_scale: f32,
    temp: f32,

    /// The `build_depth`'s `project` lambda (music3-gen.cpp:33
    /// @1579b0254): [n_embd, 1, B], the codes are the same in all rows.
    fn project(self: *const Builder, x: mtmd.graph.T) mtmd.graph.T {
        const g = self.g;
        const ctx0 = g.ctx0;
        const B: i64 = self.n_rows;
        var y = g.buildMm(g.model.gen_code_proj_in_w, x);
        y = llama.impl.llama_c.ggml_reshape_3d(ctx0, y, g.n_embd, 1, mtmd.graph.ne(y, 1));
        return if (mtmd.graph.ne(y, 2) == B) y else llama.impl.llama_c.ggml_repeat_4d(ctx0, y, g.n_embd, 1, B, 1);
    }

    /// Ports `build_depth` (music3-gen.cpp:13 @1579b0254), a member of
    /// `mtmd_graph_music3_gen`: one frame of the depth decoder
    /// (RVQDepthDecoder); row 0 is the backbone hidden, row p > 0 the
    /// embedding of code p - 1. Each step reruns the 4 layers over the rows
    /// so far (at most 8, no KV cache), like the reference.
    fn buildDepth(self: *const Builder) ?*llama.impl.llama_c.ggml_cgraph {
        const g = self.g;
        const ctx0 = g.ctx0;
        const model = g.model;
        const n_embd: i64 = g.n_embd;
        const n_cb = mtmd.graph.ne(model.gen_code_head_w, 2); // residual codebooks
        const n_voc = mtmd.graph.ne(model.gen_code_head_w, 1);
        const B: i64 = self.n_rows; // cond, then uncond with guidance

        const inp_h = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_embd, B);
        _ = llama.impl.llama_c.ggml_set_name(inp_h, "inp_feats");
        llama.impl.llama_c.ggml_set_input(inp_h);

        const code0 = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, 1);
        _ = llama.impl.llama_c.ggml_set_name(code0, "inp_code0");
        llama.impl.llama_c.ggml_set_input(code0);

        const inp_rand = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_cb);
        _ = llama.impl.llama_c.ggml_set_name(inp_rand, "inp_rand");
        llama.impl.llama_c.ggml_set_input(inp_rand);

        const cg: mtmd.models.qwen3tts_gen.CodeGen = .{ .g = mtmd.graph.Graph.initChild(g), .top_k = top_k, .top_p = 1.0 };

        const e0 = llama.impl.llama_c.ggml_get_rows(ctx0, model.gen_code_out_embd_w, code0);
        var seq = llama.impl.llama_c.ggml_concat(ctx0, self.project(inp_h), self.project(e0), 1);

        var out_codes = code0;
        var hiddens = llama.impl.llama_c.ggml_view_2d(ctx0, inp_h, n_embd, 1, mtmd.graph.nb(inp_h, 1), 0); // cond row of each step
        var embd_sum = e0;

        var gi: i64 = 0;
        while (gi < n_cb) : (gi += 1) {
            const n_pos = gi + 2;

            const ones = llama.impl.llama_c.ggml_fill(ctx0, llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_pos, n_pos), 1.0);
            var opts: mtmd.graph.VitOpts = .{};
            opts.attn_mask = llama.impl.llama_c.ggml_log(ctx0, llama.impl.llama_c.ggml_tri(ctx0, ones, llama.impl.llama_c.GGML_TRI_TYPE_LOWER_DIAG)); // 0 = keep, -inf = masked
            if (g.flash_attn_type == .enabled) {
                opts.attn_mask = llama.impl.llama_c.ggml_cast(ctx0, opts.attn_mask, llama.impl.llama_c.GGML_TYPE_F16);
            }
            const pos = llama.impl.llama_c.ggml_view_2d(ctx0, model.position_embeddings, n_embd, n_pos, mtmd.graph.nb(model.position_embeddings, 1), 0);

            const out = g.buildVit(seq, n_pos, .rms, .silu, pos, null, opts); // [n_embd, n_pos, B]
            const last = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, out, n_embd, B, mtmd.graph.nb(out, 2), @as(usize, @intCast(n_pos - 1)) * mtmd.graph.nb(out, 1)));
            hiddens = llama.impl.llama_c.ggml_concat(ctx0, hiddens, llama.impl.llama_c.ggml_view_2d(ctx0, last, n_embd, 1, mtmd.graph.nb(last, 1), 0), 1);

            const head = llama.impl.llama_c.ggml_view_2d(ctx0, model.gen_code_head_w, n_embd, n_voc, mtmd.graph.nb(model.gen_code_head_w, 1), @as(usize, @intCast(gi)) * mtmd.graph.nb(model.gen_code_head_w, 2));
            var logits = llama.impl.llama_c.ggml_mul_mat(ctx0, head, last); // [n_voc, B]
            if (B > 1) {
                const cond = llama.impl.llama_c.ggml_view_1d(ctx0, logits, n_voc, 0);
                const uncond = llama.impl.llama_c.ggml_view_1d(ctx0, logits, n_voc, mtmd.graph.nb(logits, 1));
                logits = llama.impl.llama_c.ggml_add(ctx0, uncond, llama.impl.llama_c.ggml_scale(ctx0, llama.impl.llama_c.ggml_sub(ctx0, cond, uncond), self.cfg_scale));
            }

            var code: mtmd.graph.T = undefined;
            if (self.temp > 0.0) {
                const rnd = llama.impl.llama_c.ggml_view_1d(ctx0, inp_rand, 1, @as(usize, @intCast(gi)) * mtmd.graph.nb(inp_rand, 0));
                code = cg.doSampling(llama.impl.llama_c.ggml_scale(ctx0, logits, 1.0 / self.temp), rnd);
            } else {
                code = llama.impl.llama_c.ggml_argmax(ctx0, logits);
            }
            code = llama.impl.llama_c.ggml_reshape_1d(ctx0, code, 1);
            out_codes = llama.impl.llama_c.ggml_concat(ctx0, out_codes, code, 0);

            const table = llama.impl.llama_c.ggml_view_2d(ctx0, model.gen_code_embd_w, n_embd, n_voc, mtmd.graph.nb(model.gen_code_embd_w, 1), @as(usize, @intCast(gi)) * mtmd.graph.nb(model.gen_code_embd_w, 2));
            const e = llama.impl.llama_c.ggml_get_rows(ctx0, table, code);
            embd_sum = llama.impl.llama_c.ggml_add(ctx0, embd_sum, e);
            if (gi + 1 < n_cb) {
                seq = llama.impl.llama_c.ggml_concat(ctx0, seq, self.project(e), 1);
            }
        }

        _ = llama.impl.llama_c.ggml_set_name(out_codes, "out_codes");
        llama.impl.llama_c.ggml_set_output(out_codes);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, out_codes);

        // condition row of the frame: the 8 hidden states mixed by the condition encoder weights
        const cond_row = llama.impl.llama_c.ggml_mul_mat(ctx0, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, hiddens)), model.music3.cond_layer_w);
        _ = llama.impl.llama_c.ggml_set_name(cond_row, "out_feats");
        llama.impl.llama_c.ggml_set_output(cond_row);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, cond_row);

        // backbone input of the next frame: (E_lm[semantic] + sum of E_cb[g][code g]) / sqrt(n_cb + 1), must be the last node
        const out_embd = llama.impl.llama_c.ggml_scale(ctx0, embd_sum, 1.0 / stdlib.libm.sqrtfInt(n_cb + 1));
        g.cb(out_embd, "gen_audio_out", -1);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, out_embd);
        return g.gf;
    }

    /// Ports `build_cond` (music3-gen.cpp:105 @1579b0254), a member of
    /// `mtmd_graph_music3_gen`: frame rows [n_embd, n_rows] -> conv k = 3 ->
    /// nearest resampling to n_out latent frames.
    fn buildCond(self: *const Builder) ?*llama.impl.llama_c.ggml_cgraph {
        const g = self.g;
        const ctx0 = g.ctx0;
        const m = &g.model.music3;

        const inp = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, g.n_embd, self.n_rows);
        _ = llama.impl.llama_c.ggml_set_name(inp, "inp_feats");
        llama.impl.llama_c.ggml_set_input(inp);

        const idx = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, self.n_out);
        _ = llama.impl.llama_c.ggml_set_name(idx, "inp_idx");
        llama.impl.llama_c.ggml_set_input(idx);

        var x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, inp)); // [T, n_embd]
        x = mtmd.models.snake_vae.conv1d(g, x, m.cond_w, m.cond_b, 1);
        x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x)); // [n_cond, T]
        x = llama.impl.llama_c.ggml_get_rows(ctx0, x, idx);
        _ = llama.impl.llama_c.ggml_set_name(x, "out_feats");
        llama.impl.llama_c.ggml_set_output(x);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, x);
        return g.gf;
    }

    /// Ports `build_dit` (music3-gen.cpp:128 @1579b0254), a member of
    /// `mtmd_graph_music3_gen`: one velocity pass of the DiT over a window,
    /// the cond and uncond (zero condition) inputs as a batch of 2. The input
    /// rows are [latent, zeros, condition], the time embedding is prepended
    /// as one extra token.
    fn buildDit(self: *const Builder) ?*llama.impl.llama_c.ggml_cgraph {
        const g = self.g;
        const ctx0 = g.ctx0;
        const m = &g.model.music3;
        const n_rows: i64 = self.n_rows;
        const n_in = mtmd.graph.ne(m.pre_w, 0);
        const n_dit = mtmd.graph.ne(m.proj_in_w, 1);
        const n_head = @divTrunc(n_dit, dit_d_head);
        const n_pos = n_rows + 1;
        const B: i64 = 2;

        const inp = llama.impl.llama_c.ggml_new_tensor_3d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_in, n_rows, B);
        _ = llama.impl.llama_c.ggml_set_name(inp, "inp_feats");
        llama.impl.llama_c.ggml_set_input(inp);

        const inp_t = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, 1);
        _ = llama.impl.llama_c.ggml_set_name(inp_t, "inp_t");
        llama.impl.llama_c.ggml_set_input(inp_t);

        var x = llama.impl.llama_c.ggml_add(ctx0, inp, g.buildMm(m.pre_w, inp));
        x = g.buildMm(m.proj_in_w, x); // [n_dit, n_rows, B]

        // time token: Fourier features -> linear -> silu -> linear
        const ang = llama.impl.llama_c.ggml_mul(ctx0, m.time_freq, inp_t);
        var temb = llama.impl.llama_c.ggml_concat(ctx0, llama.impl.llama_c.ggml_cos(ctx0, ang), llama.impl.llama_c.ggml_sin(ctx0, ang), 0);
        temb = llama.impl.llama_c.ggml_silu(ctx0, llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.time_in_w, temb), m.time_in_b));
        temb = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.time_out_w, temb), m.time_out_b);
        temb = llama.impl.llama_c.ggml_repeat_4d(ctx0, llama.impl.llama_c.ggml_reshape_3d(ctx0, temb, n_dit, 1, 1), n_dit, 1, B, 1);
        x = llama.impl.llama_c.ggml_concat(ctx0, temb, x, 1); // [n_dit, n_pos, B]
        x = llama.impl.llama_c.ggml_reshape_2d(ctx0, x, n_dit, n_pos * B);

        const pos = llama.impl.llama_c.ggml_cast(ctx0, llama.impl.llama_c.ggml_arange(ctx0, 0.0, @floatFromInt(n_pos), 1.0), llama.impl.llama_c.GGML_TYPE_I32);
        const kq: f32 = 1.0 / stdlib.libm.sqrtfInt(dit_d_head);

        for (m.dit.items, 0..) |*layer, il_u| {
            const il: c_int = @intCast(il_u);

            var h = g.buildNorm(x, layer.ln_1_w, layer.ln_1_b, .normal, dit_eps, il);
            var q = llama.impl.llama_c.ggml_reshape_4d(ctx0, g.buildMm(layer.q_w, h), dit_d_head, n_head, n_pos, B);
            var k = llama.impl.llama_c.ggml_reshape_4d(ctx0, g.buildMm(layer.k_w, h), dit_d_head, n_head, n_pos, B);
            const v = llama.impl.llama_c.ggml_reshape_4d(ctx0, g.buildMm(layer.v_w, h), dit_d_head, n_head, n_pos, B);

            // only the first dit_n_rot dims of each head rotate
            q = llama.impl.llama_c.ggml_rope_ext(ctx0, q, pos, null, dit_n_rot, llama.impl.llama_c.GGML_ROPE_TYPE_NEOX, 0, dit_theta, 1.0, 0.0, 1.0, 0.0, 0.0);
            k = llama.impl.llama_c.ggml_rope_ext(ctx0, k, pos, null, dit_n_rot, llama.impl.llama_c.GGML_ROPE_TYPE_NEOX, 0, dit_theta, 1.0, 0.0, 1.0, 0.0, 0.0);

            x = llama.impl.llama_c.ggml_add(ctx0, x, g.buildAttn(layer.o_w, null, q, k, v, null, kq, il, null));

            h = g.buildNorm(x, layer.ln_2_w, layer.ln_2_b, .normal, dit_eps, il);
            h = g.buildFfn(h, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b, layer.ff_down_w, layer.ff_down_b, .silu, il);
            x = llama.impl.llama_c.ggml_add(ctx0, x, h);
        }

        // drop the time token
        x = llama.impl.llama_c.ggml_reshape_3d(ctx0, x, n_dit, n_pos, B);
        x = llama.impl.llama_c.ggml_view_3d(ctx0, x, n_dit, n_rows, B, mtmd.graph.nb(x, 1), mtmd.graph.nb(x, 2), mtmd.graph.nb(x, 1));
        x = g.buildMm(m.proj_out_w, llama.impl.llama_c.ggml_cont(ctx0, x));
        x = llama.impl.llama_c.ggml_add(ctx0, x, g.buildMm(m.post_w, x)); // [n_latent, n_rows, B]

        // classifier-free guidance
        const cond = llama.impl.llama_c.ggml_view_2d(ctx0, x, n_latent, n_rows, mtmd.graph.nb(x, 1), 0);
        const uncond = llama.impl.llama_c.ggml_view_2d(ctx0, x, n_latent, n_rows, mtmd.graph.nb(x, 1), mtmd.graph.nb(x, 2));
        x = llama.impl.llama_c.ggml_add(ctx0, uncond, llama.impl.llama_c.ggml_scale(ctx0, llama.impl.llama_c.ggml_sub(ctx0, cond, uncond), self.cfg_scale));
        _ = llama.impl.llama_c.ggml_set_name(x, "out_feats");
        llama.impl.llama_c.ggml_set_output(x);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, x);
        return g.gf;
    }

    /// Ports `build_vocoder` (music3-gen.cpp:195 @1579b0254), a member of
    /// `mtmd_graph_music3_gen`: the two channels are decoded as two mono
    /// streams of n_latent / 2 channels, then tanh.
    fn buildVocoder(self: *const Builder) ?*llama.impl.llama_c.ggml_cgraph {
        const g = self.g;
        const ctx0 = g.ctx0;
        const n_rows: i64 = self.n_rows;

        const inp = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_latent, n_rows);
        _ = llama.impl.llama_c.ggml_set_name(inp, "inp_feats");
        llama.impl.llama_c.ggml_set_input(inp);

        const x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, inp)); // [T, n_latent]
        const n_half: i64 = @divTrunc(n_latent, n_channels);
        var out: mtmd.graph.T = null;
        var c: i64 = 0;
        while (c < n_channels) : (c += 1) {
            const xc = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, x, n_rows, n_half, mtmd.graph.nb(x, 1), @as(usize, @intCast(c * n_half)) * mtmd.graph.nb(x, 1)));
            const y = llama.impl.llama_c.ggml_tanh(ctx0, mtmd.models.snake_vae.buildSnakeVae(g, xc, &g.model.snake_vae)); // [T * ratio, 1]
            out = if (out != null) llama.impl.llama_c.ggml_concat(ctx0, out, y, 1) else y;
        }

        out = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, out)); // interleaved
        _ = llama.impl.llama_c.ggml_set_name(out, "out_audio");
        llama.impl.llama_c.ggml_set_output(out);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, out);
        return g.gf;
    }
};

/// Ports `build` (music3-gen.cpp:216 @1579b0254), a member of
/// `mtmd_graph_music3_gen`, with the builder's parameters derived as
/// `mtmd_get_graph_builder`'s `PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN` arm does
/// (mtmd-graph.cpp:1096 @1579b0254).
///
/// Parameters: `g` the graph to build; `params` the encode, null on
/// reserve (GEN_CODE with one row).
/// Return: the graph, owned by `g`.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const gen_process: mtmd.impl.GenProcessType = if (params) |p| p.gen_process else .gen_code;
    // row size of the input of each process; the reserve pass builds GEN_CODE with one row
    var n_col: usize = @intCast(g.model.hparams.n_embd);
    if (gen_process == .flow_step) {
        n_col = 2 * @as(usize, @intCast(mtmd.graph.ne(g.model.music3.pre_w, 0)));
    } else if (gen_process == .gen_wav) {
        n_col = n_latent;
    }
    var n_rows: c_int = 1;
    if (params) |p| if (p.feats) |feats| {
        mtmd.impl.ggmlAssert(feats.items.len != 0 and feats.items.len % n_col == 0, "mtmd-graph.cpp", 1109, "!params->feats->empty() && params->feats->size() % n_col == 0");
        n_rows = @intCast(feats.items.len / n_col);
    };
    const b: Builder = .{
        .g = g,
        .gen_process = gen_process,
        .n_rows = n_rows,
        .n_out = if (gen_process == .flow_cond) @intCast(latentFrames(n_rows)) else 0,
        .cfg_scale = if (params) |p| p.cfg_scale else 1.0,
        .temp = if (params) |p| p.temp else 1.0,
    };
    return switch (b.gen_process) {
        .gen_code => b.buildDepth(),
        .flow_cond => b.buildCond(),
        .flow_step => b.buildDit(),
        .gen_wav => b.buildVocoder(),
        else => mtmd.impl.abort("music3-gen.cpp", 222, "minimax_music3: unsupported gen process"),
    };
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
