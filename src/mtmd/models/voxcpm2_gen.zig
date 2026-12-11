//! VoxCPM2 generation. The residual LM runs on a llama_context of the gen
//! state, see `mtmd_gen_code_voxcpm2` in `mtmd.zig`:
//!
//! - RES_INP: backbone row to FSQ'd hidden state, residual LM input row,
//!   stop score
//! - GEN_CODE: LocDiT flow matching with CFG-Zero* to the next patch, then
//!   LocEnc to the next backbone input row
//! - LATENT_IN: LocEnc, latent patches to backbone input rows (voice
//!   reference)
//! - GEN_WAV: the causal AudioVAE decoder, latent patches to PCM
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/voxcpm2-gen.cpp` at v1.1.1
//! (`1579b0254`), the `mtmd_graph_voxcpm2_gen` declaration in
//! `llama.cpp/tools/mtmd/models/models.h`, and the
//! `PROJECTOR_TYPE_VOXCPM2_GEN` arm of `mtmd_get_graph_builder`
//! (`llama.cpp/tools/mtmd/mtmd-graph.cpp`). Each declaration names what it
//! ports and the line it began at.

const std = @import("std");
const llama = @import("llama");
const stdlib = @import("stdlib");
const mtmd = @import("../module.zig");

/// `n_latent` (mtmd/models/models.h:860 @1579b0254), a member of `mtmd_graph_voxcpm2_gen`: feat_dim.
pub const n_latent = 64;
/// `n_patch` (mtmd/models/models.h:861 @1579b0254): latents per backbone row.
pub const n_patch = 4;
/// `n_dit_tok` (mtmd/models/models.h:862 @1579b0254): lm, res, time, cond patch, noisy patch.
pub const n_dit_tok = 3 + 2 * n_patch;
/// `head_dim` (mtmd/models/models.h:863 @1579b0254): kv_channels.
pub const head_dim = 128;
/// `rope_theta` (mtmd/models/models.h:864 @1579b0254).
pub const rope_theta: f32 = 10000.0;
/// `rope_n_ctx_orig` (mtmd/models/models.h:865 @1579b0254).
pub const rope_n_ctx_orig = 32768;
/// `fsq_scale` (mtmd/models/models.h:866 @1579b0254).
pub const fsq_scale: f32 = 9.0;
/// `n_steps_default` (mtmd/models/models.h:867 @1579b0254): inference_timesteps.
pub const n_steps_default = 10;
/// `n_steps_max` (mtmd/models/models.h:868 @1579b0254).
pub const n_steps_max = 32;
/// `cfg_default` (mtmd/models/models.h:869 @1579b0254): cfg_value.
pub const cfg_default: f32 = 2.0;
/// `n_ctx_res` (mtmd/models/models.h:870 @1579b0254): residual LM positions
/// of one sequence, max_length of the reference.
pub const n_ctx_res = 8192;
/// `dec_ratio` (mtmd/models/models.h:871 @1579b0254): decoder samples per latent.
pub const dec_ratio = 1920;
/// `res_dilations` (mtmd/models/models.h:872 @1579b0254).
pub const res_dilations = [3]c_int{ 1, 3, 9 };

/// `M_PI`.
const m_pi: f64 = 3.14159265358979323846;

fn oom() noreturn {
    mtmd.impl.abort("voxcpm2-gen.cpp", 0, "out of memory");
}

/// Ports `t_span` (voxcpm2-gen.cpp:6 @1579b0254), a member of
/// `mtmd_graph_voxcpm2_gen`: linspace(1, 0) with sway sampling (coef 1), see
/// UnifiedCFM.forward().
///
/// Parameters: `gpa` allocates the result; `n_steps` > 0.
/// Return: `n_steps + 1` values from 1 to 0, owned by the caller.
pub fn tSpan(gpa: std.mem.Allocator, n_steps: c_int) error{OutOfMemory}![]f32 {
    const t = try gpa.alloc(f32, @intCast(n_steps + 1));
    var i: c_int = 0;
    while (i <= n_steps) : (i += 1) {
        const x = 1.0 - @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_steps));
        t[@intCast(i)] = @floatCast(x + stdlib.libm.cos(m_pi / 2.0 * x) - 1.0 + x);
    }
    return t;
}

/// Ports `time_embd` (voxcpm2-gen.cpp:16 @1579b0254), a member of
/// `mtmd_graph_voxcpm2_gen`: SinusoidalPosEmb with scale 1000, `[sin, cos]`,
/// the frequency step divides by `half - 1`.
///
/// Parameters: `gpa` allocates the result; `n_steps`; `n_embd`.
/// Return: `[n_embd, n_steps]`, owned by the caller.
pub fn timeEmbd(gpa: std.mem.Allocator, n_steps: c_int, n_embd: c_int) error{OutOfMemory}![]f32 {
    const t = try tSpan(gpa, n_steps);
    defer gpa.free(t);
    const half = @divTrunc(n_embd, 2);
    const ne: usize = @intCast(n_embd);
    const hu: usize = @intCast(half);
    const out = try gpa.alloc(f32, ne * @as(usize, @intCast(n_steps)));
    @memset(out, 0.0);
    for (0..@intCast(n_steps)) |st| {
        for (0..hu) |j| {
            const a = 1000.0 * @as(f64, t[st]) * stdlib.libm.exp(-stdlib.libm.log(10000.0) * @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(half - 1)));
            out[st * ne + j] = @floatCast(stdlib.libm.sin(a));
            out[st * ne + hu + j] = @floatCast(stdlib.libm.cos(a));
        }
    }
    return out;
}

/// Ports `list_voxcpm2_state_slots` (voxcpm2-gen.cpp:193 @1579b0254): the
/// left contexts of the causal AudioVAE decoder. The caller frees the slice
/// with `dispatch.freeSlots`.
///
/// Parameters: `hparams` unused; `model` borrowed.
/// Return: the slots, owned by the caller.
pub fn listStateSlots(hparams: *const mtmd.model.Hparams, model: *const mtmd.model.Model) mtmd.clip.Error![]mtmd.models.dispatch.StateSlot {
    _ = hparams;
    const m = &model.voxcpm2;
    var slots: std.ArrayList(mtmd.models.dispatch.StateSlot) = .empty;
    errdefer {
        for (slots.items) |sl| std.heap.c_allocator.free(sl.name);
        slots.deinit(std.heap.c_allocator);
    }
    const a = std.heap.c_allocator;
    try slots.append(a, .{ .name = try a.dupeSentinel(u8, "in_dw", 0), .ne0 = mtmd.graph.ne(m.dec_in_dw_w, 0) - 1, .ne1 = mtmd.graph.ne(m.dec_in_dw_w, 2) });
    for (m.dec.items, 0..) |*blk, ib| {
        try slots.append(a, .{ .name = try std.fmt.allocPrintSentinel(a, "up{d}", .{ib}, 0), .ne0 = @divTrunc(mtmd.graph.ne(blk.conv_w, 0), 2), .ne1 = mtmd.graph.ne(blk.conv_w, 1) });
        for (blk.res.items, 0..) |*ru, ir| {
            try slots.append(a, .{ .name = try std.fmt.allocPrintSentinel(a, "up{d}_res{d}", .{ ib, ir }, 0), .ne0 = (mtmd.graph.ne(ru.conv1_w, 0) - 1) * res_dilations[ir], .ne1 = mtmd.graph.ne(ru.conv1_w, 2) });
        }
    }
    try slots.append(a, .{ .name = try a.dupeSentinel(u8, "out", 0), .ne0 = mtmd.graph.ne(m.dec_out_w, 0) - 1, .ne1 = mtmd.graph.ne(m.dec_out_w, 1) });
    return slots.toOwnedSlice(a);
}

/// Ports `mtmd_graph_voxcpm2_gen` (mtmd/models/models.h:854 @1579b0254):
/// the builder's parameters beside the parent graph.
const Gen = struct {
    g: *mtmd.graph.Graph,
    arena: std.mem.Allocator,
    gen_process: mtmd.impl.GenProcessType,
    n_rows: c_int,
    audio_row: bool,
    n_steps: c_int,
    cfg_scale: f32,

    /// Ports `inp_pos` (voxcpm2-gen.cpp:30 @1579b0254), a member of `mtmd_graph_voxcpm2_gen`.
    fn inpPos(self: *const Gen, name: [*:0]const u8, n: i64) mtmd.graph.T {
        const pos = llama.impl.llama_c.ggml_new_tensor_1d(self.g.ctx0, llama.impl.llama_c.GGML_TYPE_I32, n);
        _ = llama.impl.llama_c.ggml_set_name(pos, name);
        llama.impl.llama_c.ggml_set_input(pos);
        return pos;
    }

    /// Ports `tfm` (voxcpm2-gen.cpp:37 @1579b0254), a member of
    /// `mtmd_graph_voxcpm2_gen`: bidirectional MiniCPM layers, x `[n_embd,
    /// n_tok, n_seq]`.
    fn tfm(self: *const Gen, x_in: mtmd.graph.T, layers: []const mtmd.model.Layer, norm_w: mtmd.graph.T, pos: mtmd.graph.T) mtmd.graph.T {
        const g = self.g;
        const ctx0 = g.ctx0;
        const hparams = g.hparams;
        var x = x_in;
        const n_tok = mtmd.graph.ne(x, 1);
        const n_seq = mtmd.graph.ne(x, 2);
        const n_head: i64 = hparams.n_head;
        const n_head_kv: i64 = hparams.n_head_kv;
        const kq_scale = 1.0 / @sqrt(@as(f32, head_dim));
        const factors = g.model.voxcpm2.rope_factors;

        for (layers, 0..) |*layer, ilu| {
            const il: c_int = @intCast(ilu);
            var cur = g.buildNorm(x, layer.ln_1_w, null, .rms, hparams.eps, il);

            var q = llama.impl.llama_c.ggml_reshape_4d(ctx0, g.buildMm(layer.q_w, cur), head_dim, n_head, n_tok, n_seq);
            var k = llama.impl.llama_c.ggml_reshape_4d(ctx0, g.buildMm(layer.k_w, cur), head_dim, n_head_kv, n_tok, n_seq);
            const v = llama.impl.llama_c.ggml_reshape_4d(ctx0, g.buildMm(layer.v_w, cur), head_dim, n_head_kv, n_tok, n_seq);
            q = llama.impl.llama_c.ggml_rope_ext(ctx0, q, pos, factors, head_dim, llama.impl.llama_c.GGML_ROPE_TYPE_NEOX, rope_n_ctx_orig, rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);
            k = llama.impl.llama_c.ggml_rope_ext(ctx0, k, pos, factors, head_dim, llama.impl.llama_c.GGML_ROPE_TYPE_NEOX, rope_n_ctx_orig, rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);

            cur = g.buildAttn(layer.o_w, null, q, k, v, null, kq_scale, il, null);
            x = llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_reshape_3d(ctx0, cur, mtmd.graph.ne(cur, 0), n_tok, n_seq));

            cur = g.buildNorm(x, layer.ln_2_w, null, .rms, hparams.eps, il);
            cur = g.buildFfn(cur, layer.ff_up_w, null, layer.ff_gate_w, null, layer.ff_down_w, null, .silu, il);
            x = llama.impl.llama_c.ggml_add(ctx0, x, cur);
        }
        return g.buildNorm(x, norm_w, null, .rms, hparams.eps, -1);
    }

    /// Ports `loc_enc` (voxcpm2-gen.cpp:66 @1579b0254), a member of
    /// `mtmd_graph_voxcpm2_gen`: each patch gets the special token in front,
    /// its output is the summary of the patch. `[n_latent, n_patch * n]` to
    /// `[n_text_embd, n]`.
    fn locEnc(self: *const Gen, latents: mtmd.graph.T, n: i64) mtmd.graph.T {
        const g = self.g;
        const ctx0 = g.ctx0;
        const m = &g.model.voxcpm2;
        const n_embd: i64 = g.hparams.n_embd;

        var x = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.enc_in_w, latents), m.enc_in_b);
        x = llama.impl.llama_c.ggml_reshape_3d(ctx0, x, n_embd, n_patch, n);
        const special = llama.impl.llama_c.ggml_repeat(ctx0, llama.impl.llama_c.ggml_reshape_3d(ctx0, m.enc_special, n_embd, 1, 1), llama.impl.llama_c.ggml_view_3d(ctx0, x, n_embd, 1, n, mtmd.graph.nb(x, 1), mtmd.graph.nb(x, 2), 0));
        x = llama.impl.llama_c.ggml_concat(ctx0, special, x, 1); // [n_embd, 1 + n_patch, n]
        x = self.tfm(x, m.enc_layers.items, m.enc_norm_w, self.inpPos("inp_pos_enc", 1 + n_patch));
        x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, x, n_embd, n, mtmd.graph.nb(x, 2), 0));
        g.cb(x, "loc_enc_out", -1);
        return llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.enc_to_lm_w, x), m.enc_to_lm_b);
    }

    /// Ports `build_res_inp` (voxcpm2-gen.cpp:81 @1579b0254), a member of `mtmd_graph_voxcpm2_gen`.
    fn buildResInp(self: *const Gen) void {
        const g = self.g;
        const ctx0 = g.ctx0;
        const m = &g.model.voxcpm2;
        const n_text = mtmd.graph.ne(m.fusion_b, 0);

        var h = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_text, self.n_rows);
        _ = llama.impl.llama_c.ggml_set_name(h, "inp_raw");
        llama.impl.llama_c.ggml_set_input(h);
        var x: mtmd.graph.T = null;
        if (self.audio_row) {
            x = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_text, self.n_rows);
            _ = llama.impl.llama_c.ggml_set_name(x, "inp_feats");
            llama.impl.llama_c.ggml_set_input(x);
            // FSQ: tanh, then round to the grid of 1/9
            var q = llama.impl.llama_c.ggml_tanh(ctx0, llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.fsq_in_w, h), m.fsq_in_b));
            q = llama.impl.llama_c.ggml_scale(ctx0, llama.impl.llama_c.ggml_round(ctx0, llama.impl.llama_c.ggml_scale(ctx0, q, fsq_scale)), 1.0 / fsq_scale);
            h = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.fsq_out_w, q), m.fsq_out_b);
        } else {
            x = llama.impl.llama_c.ggml_scale(ctx0, h, 0.0); // a text row has no input row
        }

        // logit(stop) - logit(continue), only the row of the next frame needs it
        if (self.n_rows == 1) {
            var sc = llama.impl.llama_c.ggml_silu(ctx0, llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.stop_proj_w, h), m.stop_proj_b));
            sc = g.buildMm(m.stop_head_w, sc);
            sc = llama.impl.llama_c.ggml_sub(ctx0, llama.impl.llama_c.ggml_view_1d(ctx0, sc, 1, llama.impl.llama_c.ggml_element_size(sc)), llama.impl.llama_c.ggml_view_1d(ctx0, sc, 1, 0));
            _ = llama.impl.llama_c.ggml_set_name(sc, "out_eos_score");
            llama.impl.llama_c.ggml_set_output(sc);
            llama.impl.llama_c.ggml_build_forward_expand(g.gf, sc);
        }

        // residual LM input rows, then the (FSQ'd) hidden states
        const r = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.fusion_w, llama.impl.llama_c.ggml_concat(ctx0, h, x, 0)), m.fusion_b);
        const out = llama.impl.llama_c.ggml_concat(ctx0, r, h, 1);
        _ = llama.impl.llama_c.ggml_set_name(out, "out_feats");
        llama.impl.llama_c.ggml_set_output(out);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, out);
    }

    /// Ports `build_flow` (voxcpm2-gen.cpp:120 @1579b0254), a member of
    /// `mtmd_graph_voxcpm2_gen`: Euler solver from noise (t = 1) to the
    /// patch (t = 0), see UnifiedCFM.solve_euler().
    fn buildFlow(self: *const Gen) void {
        const g = self.g;
        const ctx0 = g.ctx0;
        const m = &g.model.voxcpm2;
        const n_text = mtmd.graph.ne(m.fusion_b, 0);
        const n_embd: i64 = g.hparams.n_embd;

        // FSQ'd hidden state, then the residual LM output
        const inp = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_text, 2);
        _ = llama.impl.llama_c.ggml_set_name(inp, "inp_raw");
        llama.impl.llama_c.ggml_set_input(inp);
        const cond = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_latent, n_patch);
        _ = llama.impl.llama_c.ggml_set_name(cond, "inp_cond");
        llama.impl.llama_c.ggml_set_input(cond);
        const noise = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_latent, n_patch);
        _ = llama.impl.llama_c.ggml_set_name(noise, "inp_noise");
        llama.impl.llama_c.ggml_set_input(noise);
        var temb = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_embd, self.n_steps);
        _ = llama.impl.llama_c.ggml_set_name(temb, "inp_temb");
        llama.impl.llama_c.ggml_set_input(temb);
        const pos = self.inpPos("inp_pos_dit", n_dit_tok);

        const mu_lm = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.lm_to_dit_w, llama.impl.llama_c.ggml_view_1d(ctx0, inp, n_text, 0)), m.lm_to_dit_b);
        const mu_res = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.res_to_dit_w, llama.impl.llama_c.ggml_view_1d(ctx0, inp, n_text, mtmd.graph.nb(inp, 1))), m.res_to_dit_b);
        const mu = llama.impl.llama_c.ggml_concat(ctx0, llama.impl.llama_c.ggml_reshape_2d(ctx0, mu_lm, n_embd, 1), llama.impl.llama_c.ggml_reshape_2d(ctx0, mu_res, n_embd, 1), 1);
        const mu_0 = llama.impl.llama_c.ggml_scale(ctx0, mu, 0.0); // the unconditional branch has mu = 0

        temb = llama.impl.llama_c.ggml_silu(ctx0, llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.time0_w, temb), m.time0_b));
        temb = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.time1_w, temb), m.time1_b);
        const cond_tok = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.dit_cond_w, cond), m.dit_cond_b);

        const t = tSpan(self.arena, self.n_steps) catch oom();
        // CFG-Zero*: the first steps keep x as is
        const n_zero: c_int = @max(1, @as(c_int, @intFromFloat(@as(f64, @floatFromInt(self.n_steps + 1)) * 0.04)));

        var x = noise;
        var st: c_int = n_zero;
        while (st < self.n_steps) : (st += 1) {
            const su: usize = @intCast(st);
            const t_tok = llama.impl.llama_c.ggml_view_2d(ctx0, temb, n_embd, 1, mtmd.graph.nb(temb, 1), su * mtmd.graph.nb(temb, 1));
            const x_tok = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.dit_in_w, x), m.dit_in_b);
            const tail = llama.impl.llama_c.ggml_concat(ctx0, llama.impl.llama_c.ggml_concat(ctx0, t_tok, cond_tok, 1), x_tok, 1);
            var h = llama.impl.llama_c.ggml_concat(
                ctx0,
                llama.impl.llama_c.ggml_reshape_3d(ctx0, llama.impl.llama_c.ggml_concat(ctx0, mu, tail, 1), n_embd, n_dit_tok, 1),
                llama.impl.llama_c.ggml_reshape_3d(ctx0, llama.impl.llama_c.ggml_concat(ctx0, mu_0, tail, 1), n_embd, n_dit_tok, 1),
                2,
            );
            h = self.tfm(h, g.model.layers.items, g.model.post_ln_w, pos);
            h = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_3d(ctx0, h, n_embd, n_patch, 2, mtmd.graph.nb(h, 1), mtmd.graph.nb(h, 2), @as(usize, n_dit_tok - n_patch) * mtmd.graph.nb(h, 1)));
            h = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(m.dit_out_w, h), m.dit_out_b); // [n_latent, n_patch, 2]

            // guided velocity, the unconditional one is scaled by its projection on the conditional one
            const v_c = llama.impl.llama_c.ggml_view_2d(ctx0, h, n_latent, n_patch, mtmd.graph.nb(h, 1), 0);
            const v_u = llama.impl.llama_c.ggml_view_2d(ctx0, h, n_latent, n_patch, mtmd.graph.nb(h, 1), mtmd.graph.nb(h, 2));
            const sst = llama.impl.llama_c.ggml_div(ctx0, llama.impl.llama_c.ggml_sum(ctx0, llama.impl.llama_c.ggml_mul(ctx0, v_c, v_u)), llama.impl.llama_c.ggml_scale_bias(ctx0, llama.impl.llama_c.ggml_sum(ctx0, llama.impl.llama_c.ggml_sqr(ctx0, v_u)), 1.0, 1e-8));
            const v_s = llama.impl.llama_c.ggml_mul(ctx0, v_u, sst);
            const v = llama.impl.llama_c.ggml_add(ctx0, v_s, llama.impl.llama_c.ggml_scale(ctx0, llama.impl.llama_c.ggml_sub(ctx0, v_c, v_s), self.cfg_scale));
            x = llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_scale(ctx0, v, t[su + 1] - t[su]));
        }
        mtmd.impl.ggmlAssert(x != noise, "voxcpm2-gen.cpp", 174, "x != noise && \"voxcpm2: not enough flow steps\"");
        _ = llama.impl.llama_c.ggml_set_name(x, "out_feats");
        llama.impl.llama_c.ggml_set_output(x);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, x);

        // next backbone input row, the last node
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, self.locEnc(x, 1));
    }

    /// Ports `build_latent_in` (voxcpm2-gen.cpp:183 @1579b0254), a member of `mtmd_graph_voxcpm2_gen`.
    fn buildLatentIn(self: *const Gen) void {
        const g = self.g;
        const inp = llama.impl.llama_c.ggml_new_tensor_2d(g.ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_latent, @as(i64, n_patch) * self.n_rows);
        _ = llama.impl.llama_c.ggml_set_name(inp, "inp_feats");
        llama.impl.llama_c.ggml_set_input(inp);
        const out = self.locEnc(inp, self.n_rows);
        _ = llama.impl.llama_c.ggml_set_name(out, "out_feats");
        llama.impl.llama_c.ggml_set_output(out);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, out);
    }

    /// Ports `build_dec` (voxcpm2-gen.cpp:212 @1579b0254), a member of
    /// `mtmd_graph_voxcpm2_gen`: the causal AudioVAE decoder, the conv
    /// states carry the left context between calls.
    fn buildDec(self: *const Gen) mtmd.clip.Error!void {
        const g = self.g;
        const ctx0 = g.ctx0;
        const m = &g.model.voxcpm2;
        const arena = self.arena;

        const inp = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_latent, @as(i64, n_patch) * self.n_rows);
        _ = llama.impl.llama_c.ggml_set_name(inp, "inp_feats");
        llama.impl.llama_c.ggml_set_input(inp);

        var dec: mtmd.models.qwen3tts_gen.Code2Wav = .{ .g = mtmd.graph.Graph.initChild(g), .arena = arena };
        {
            const slots = try listStateSlots(g.hparams, g.model);
            defer mtmd.models.dispatch.freeSlots(slots);
            for (slots) |sl| {
                const t = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, sl.ne0, sl.ne1);
                _ = llama.impl.llama_c.ggml_set_name(t, (try std.fmt.allocPrintSentinel(arena, "state_in_{s}", .{sl.name}, 0)).ptr);
                llama.impl.llama_c.ggml_set_input(t);
                try dec.state_in.put(arena, try arena.dupe(u8, sl.name), t);
            }
        }

        var x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, inp)); // [T, n_latent]
        x = dec.causalConv1dDw(x, m.dec_in_dw_w, m.dec_in_dw_b, "in_dw", 1);
        x = dec.causalConv1d(x, m.dec_in_w, m.dec_in_b, 1, "");
        for (m.dec.items, 0..) |*blk, ib| {
            const name = try std.fmt.allocPrintSentinel(arena, "up{d}", .{ib}, 0);
            const n_ch = mtmd.graph.ne(m.dec_sr_scale.items[ib], 0);

            // sample-rate conditioning, the row of the output rate is picked at conversion
            x = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul(ctx0, x, llama.impl.llama_c.ggml_reshape_2d(ctx0, m.dec_sr_scale.items[ib], 1, n_ch)), llama.impl.llama_c.ggml_reshape_2d(ctx0, m.dec_sr_bias.items[ib], 1, n_ch));
            x = dec.snake(x, blk.snake_alpha, blk.snake_beta);
            x = dec.causalConvTranspose1d(x, blk.conv_w, blk.conv_b, @intCast(@divTrunc(mtmd.graph.ne(blk.conv_w, 0), 2)), name);
            for (blk.res.items, 0..) |*ru, ir| {
                var h = dec.snake(x, ru.act1_alpha, ru.act1_beta);
                h = dec.causalConv1dDw(h, ru.conv1_w, ru.conv1_b, try std.fmt.allocPrintSentinel(arena, "{s}_res{d}", .{ name, ir }, 0), res_dilations[ir]);
                h = dec.snake(h, ru.act2_alpha, ru.act2_beta);
                h = dec.causalConv1d(h, ru.conv2_w, ru.conv2_b, 1, "");
                x = llama.impl.llama_c.ggml_add(ctx0, x, h);
            }
            g.cb(x, "vae_block", @intCast(ib));
        }
        x = dec.snake(x, m.dec_post_alpha, m.dec_post_beta);
        x = dec.causalConv1d(x, m.dec_out_w, m.dec_out_b, 1, "out");
        x = llama.impl.llama_c.ggml_tanh(ctx0, llama.impl.llama_c.ggml_reshape_1d(ctx0, x, mtmd.graph.ne(x, 0)));
        _ = llama.impl.llama_c.ggml_set_name(x, "out_audio");
        llama.impl.llama_c.ggml_set_output(x);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, x);

        for (dec.state_out.items) |so| {
            _ = llama.impl.llama_c.ggml_set_name(so.t, (try std.fmt.allocPrintSentinel(arena, "state_out_{s}", .{so.name}, 0)).ptr);
            llama.impl.llama_c.ggml_set_output(so.t);
            llama.impl.llama_c.ggml_build_forward_expand(g.gf, so.t);
        }
    }
};

/// Ports `build` (voxcpm2-gen.cpp:264 @1579b0254), a member of
/// `mtmd_graph_voxcpm2_gen`, with the builder's parameters derived as
/// `mtmd_get_graph_builder`'s `PROJECTOR_TYPE_VOXCPM2_GEN` arm does
/// (mtmd-graph.cpp:1067 @1579b0254).
///
/// Parameters: `g` the graph builder; `params` the encode params, null on
/// the reserve pass (one frame of the flow).
/// Return: the graph.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    // the default (warmup) graph is one frame of the flow
    const gen_process: mtmd.impl.GenProcessType = if (params) |p| p.gen_process else .gen_code;
    var n_rows: c_int = 1;
    if (gen_process == .res_inp) {
        // hidden states in img, the input rows of audio rows in feats
        n_rows = g.img.ny();
    } else if (params != null and params.?.feats != null and gen_process != .gen_code) {
        const f = params.?.feats.?.items;
        mtmd.impl.ggmlAssert(f.len != 0 and f.len % (n_latent * n_patch) == 0, "mtmd-graph.cpp", 1077, "!params->feats->empty() && params->feats->size() % (g::n_latent * g::n_patch) == 0");
        n_rows = @intCast(f.len / (n_latent * n_patch));
    }
    const audio_row = gen_process == .res_inp and params.?.feats != null;
    const n_steps: c_int = if (params != null and params.?.n_steps > 0) params.?.n_steps else n_steps_default;
    const cfg_scale: f32 = if (params != null and params.?.cfg_scale > 0.0) params.?.cfg_scale else cfg_default;

    var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena_state.deinit();
    const self: Gen = .{ .g = g, .arena = arena_state.allocator(), .gen_process = gen_process, .n_rows = n_rows, .audio_row = audio_row, .n_steps = n_steps, .cfg_scale = cfg_scale };

    switch (gen_process) {
        .res_inp => self.buildResInp(),
        .gen_code => self.buildFlow(),
        .latent_in => self.buildLatentIn(),
        .gen_wav => try self.buildDec(),
        else => mtmd.impl.abort("voxcpm2-gen.cpp", 270, "voxcpm2: unknown gen_process"),
    }
    return g.gf;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the sway-sampled steps go from 1 to 0" {
    const t = try tSpan(std.testing.allocator, 10);
    defer std.testing.allocator.free(t);
    try std.testing.expectEqual(@as(f32, 1.0), t[0]);
    try std.testing.expectEqual(@as(f32, 0.0), t[10]);
}
