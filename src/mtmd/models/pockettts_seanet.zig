//! The SEANet convolution stack of the mimi codec, shared by the pocket-tts
//! voice encoder and the mimi decoder. Tensors are T-first, `[T, C]`; the
//! convs are causal, taking their left context from a state slot, or from
//! padding on a cold start.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/pockettts-seanet.cpp` at v1.1.0
//! (`171527522`), and the `mtmd_graph_pockettts_seanet` declaration in
//! `llama.cpp/tools/mtmd/models/models.h`. Each declaration names what it
//! ports and the line it began at.
//!
//! Upstream's class is a `mtmd_graph` copied from its parent whose `build`
//! aborts; here it is a struct over a `graph.Graph.initChild` of the parent.
//! `state_in` is a `std::map` read only through `at()` and `empty()`, so a
//! hash map stands in; `state_out` is a vector the caller iterates in
//! insertion order, and stays a list. The C++ methods are `const` over a
//! `mutable state_out`; here they take the builder by pointer.

const std = @import("std");
const llama = @import("llama");
const stdlib = @import("stdlib");
const mtmd = @import("../module.zig");

/// One `state_out` entry: a slot name and the tensor holding its new state.
pub const StateOut = struct { name: [:0]const u8, t: mtmd.graph.T };

/// Ports `div_ceil` (pockettts-seanet.cpp:8 @171527522).
fn divCeil(a: i64, b: i64) i64 {
    return @divTrunc(a, b) + @as(i64, if (@rem(a, b) != 0) 1 else 0);
}

/// Ports `mtmd_graph_pockettts_seanet` (mtmd/models/models.h:547
/// @171527522): stateless
/// unless `state_in` is populated, when the convs carry left context instead
/// of padding.
pub const Seanet = struct {
    g: mtmd.graph.Graph,
    /// owns the slot names this builder makes; must outlive `state_out`
    arena: std.mem.Allocator,
    /// per-call streaming state, keyed by slot name (see
    /// `pockettts_gen.listStateSlots`)
    state_in: std.StringHashMapUnmanaged(mtmd.graph.T) = .empty,
    state_out: std.ArrayList(StateOut) = .empty,
    /// qwen3tts reference codes: the output is quantized, so the im2col is F32 (the kernels must be F32 too)
    f32_im2col: bool = false,
    /// qwen3tts reference codes: pad_replicate also repeats the last frame on the right, like MimiConv1d
    pad_replicate_end: bool = false,

    /// Ports the constructor `mtmd_graph_pockettts_seanet`
    /// (mtmd/models/models.h:548 @171527522): shares the parent's context and graph.
    ///
    /// Parameters:
    ///   - `parent`: the graph builder whose context this one shares.
    ///   - `arena`: allocates the state maps and the slot names; freed by the
    ///     caller after the graph is built.
    ///
    /// Return: the builder; it owns nothing the arena does not.
    pub fn init(parent: *const mtmd.graph.Graph, arena: std.mem.Allocator) Seanet {
        return .{ .g = mtmd.graph.Graph.initChild(parent), .arena = arena };
    }

    /// Ports `state_in.at(name)`; a missing key is an uncaught
    /// `std::out_of_range` upstream.
    ///
    /// Parameters:
    ///   - `name`: the slot name.
    ///
    /// Return: the slot's input tensor.
    pub fn stateAt(self: *const Seanet, name: []const u8) mtmd.graph.T {
        return self.state_in.get(name) orelse mtmd.impl.abortUncaught("std::out_of_range", "map::at:  key not found");
    }

    /// Ports `state_in[name] = t`.
    ///
    /// Parameters:
    ///   - `name`: the slot name, copied into the arena.
    ///   - `t`: the slot's input tensor.
    pub fn putState(self: *Seanet, name: []const u8, t: mtmd.graph.T) void {
        const key = self.arena.dupe(u8, name) catch oom();
        self.state_in.put(self.arena, key, t) catch oom();
    }

    /// Ports `state_out.push_back({name, t})`.
    ///
    /// Parameters:
    ///   - `name`: the slot name, copied into the arena.
    ///   - `t`: the tensor holding the slot's next state.
    pub fn pushState(self: *Seanet, name: []const u8, t: mtmd.graph.T) void {
        const owned = self.arena.dupeSentinel(u8, name, 0) catch oom();
        self.state_out.append(self.arena, .{ .name = owned, .t = t }) catch oom();
    }

    /// Ports `conv1d` (pockettts-seanet.cpp:14 @171527522), a member of
    /// `mtmd_graph_pockettts_seanet`: x `[T, IC]`, w `[K, IC, OC]` to
    /// `[T / stride, OC]`. The convs are causal, so the whole `K - stride`
    /// padding goes on the left.
    ///
    /// Parameters:
    ///   - `x_in`, `w`, `b`: input, kernel, optional bias.
    ///   - `stride`, `dilation`: the conv's.
    ///   - `pad_replicate`: repeat the first frame instead of zero-padding.
    ///   - `state_name`: the slot carrying the left context, or `""`.
    ///
    /// Return: the conv's output, in the graph's context.
    pub fn conv1d(self: *Seanet, x_in: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, stride: c_int, dilation: c_int, pad_replicate: bool, state_name: []const u8) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        var x = x_in;
        const k_size = (mtmd.graph.ne(w, 0) - 1) * dilation + 1;
        const p_total = k_size - stride;

        // trailing padding so the last frame is not dropped, see pad_for_conv1d() in conv.py
        const n_frames = divCeil(mtmd.graph.ne(x, 0) - k_size + p_total, stride);
        const ideal_len = n_frames * stride + k_size - p_total;
        const p_extra = ideal_len - mtmd.graph.ne(x, 0);

        if (state_name.len != 0 and p_total > 0) {
            // streaming: the left context is the tail of the previous call
            const left = self.stateAt(state_name); // [p_total, IC]
            x = llama.impl.llama_c.ggml_concat(ctx0, left, x, 0);
            self.pushState(state_name, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, x, p_total, mtmd.graph.ne(x, 1), mtmd.graph.nb(x, 1), @as(usize, @intCast(mtmd.graph.ne(x, 0) - p_total)) * mtmd.graph.nb(x, 0))));
        } else if (pad_replicate and p_total > 0) {
            // the resamplers repeat the first frame instead of zero-padding
            const first = llama.impl.llama_c.ggml_view_2d(ctx0, x, 1, mtmd.graph.ne(x, 1), mtmd.graph.nb(x, 1), 0);
            const left = llama.impl.llama_c.ggml_repeat_4d(ctx0, first, p_total, mtmd.graph.ne(x, 1), 1, 1);
            x = llama.impl.llama_c.ggml_concat(ctx0, left, x, 0);
            if (self.pad_replicate_end and p_extra > 0) {
                const last = llama.impl.llama_c.ggml_view_2d(ctx0, x, 1, mtmd.graph.ne(x, 1), mtmd.graph.nb(x, 1), @as(usize, @intCast(mtmd.graph.ne(x, 0) - 1)) * mtmd.graph.nb(x, 0));
                const right = llama.impl.llama_c.ggml_repeat_4d(ctx0, last, p_extra, mtmd.graph.ne(x, 1), 1, 1);
                x = llama.impl.llama_c.ggml_concat(ctx0, x, right, 0);
            } else {
                x = llama.impl.llama_c.ggml_pad_ext(ctx0, x, 0, @intCast(p_extra), 0, 0, 0, 0, 0, 0);
            }
        } else {
            x = llama.impl.llama_c.ggml_pad_ext(ctx0, x, @intCast(p_total), @intCast(p_extra), 0, 0, 0, 0, 0, 0);
        }

        var y: mtmd.graph.T = undefined;
        if (self.f32_im2col) {
            // ggml_conv_1d() with an F32 im2col, the kernel must be F32
            const col = llama.impl.llama_c.ggml_im2col(ctx0, w, x, stride, 0, 0, 0, dilation, 0, false, llama.impl.llama_c.GGML_TYPE_F32);
            y = llama.impl.llama_c.ggml_mul_mat(ctx0, llama.impl.llama_c.ggml_reshape_2d(ctx0, col, mtmd.graph.ne(col, 0), mtmd.graph.ne(col, 2) * mtmd.graph.ne(col, 1)), llama.impl.llama_c.ggml_reshape_2d(ctx0, w, mtmd.graph.ne(w, 0) * mtmd.graph.ne(w, 1), mtmd.graph.ne(w, 2)));
        } else {
            y = llama.impl.llama_c.ggml_conv_1d(ctx0, w, x, stride, 0, dilation);
        }
        y = llama.impl.llama_c.ggml_reshape_2d(ctx0, y, mtmd.graph.ne(y, 0), mtmd.graph.ne(y, 1));
        if (b != null) {
            y = llama.impl.llama_c.ggml_add(ctx0, y, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
        }
        return y;
    }

    /// Ports `conv_transpose1d` (pockettts-seanet.cpp:65 @171527522), a
    /// member of `mtmd_graph_pockettts_seanet`: x `[T, IC]`, w `[K, OC/groups,
    /// IC]` to `[T * stride, OC]`. The `K - stride` overlap tail belongs to
    /// the next call: added to its head when streaming, else dropped.
    ///
    /// Parameters:
    ///   - `x`, `w`, `b`: input, kernel, optional bias.
    ///   - `stride`: the conv's.
    ///   - `state_name`: the slot carrying the overlap tail, or `""`.
    ///
    /// Return: the conv's output, in the graph's context.
    pub fn convTranspose1d(self: *Seanet, x: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, stride: c_int, state_name: []const u8) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const K = mtmd.graph.ne(w, 0);
        const Tn = mtmd.graph.ne(x, 0);
        const p_total = K - stride;
        const depthwise = mtmd.graph.ne(w, 1) == 1 and mtmd.graph.ne(w, 2) > 1;
        const OC = if (depthwise) mtmd.graph.ne(w, 2) else mtmd.graph.ne(w, 1);
        const emit_len = Tn * stride;

        // one column per input step, holding the [K, OC] window that col2im scatter-adds at t * stride
        var col: mtmd.graph.T = undefined;
        if (depthwise) {
            // one group per channel: a batched matmul over the channels scales the kernel by each step
            const krn = llama.impl.llama_c.ggml_reshape_3d(ctx0, w, 1, K, OC); // [1, K, OC]
            const xs = llama.impl.llama_c.ggml_reshape_3d(ctx0, x, 1, Tn, OC); // [1, T, OC]
            col = llama.impl.llama_c.ggml_mul_mat(ctx0, krn, xs); // [K, T, OC]
            col = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_permute(ctx0, col, 0, 2, 1, 3)); // [K, OC, T]
            col = llama.impl.llama_c.ggml_reshape_2d(ctx0, col, K * OC, Tn);
        } else {
            var w2 = llama.impl.llama_c.ggml_reshape_2d(ctx0, w, K * OC, mtmd.graph.ne(w, 2));
            w2 = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, w2)); // [IC, K * OC]
            const xt = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x)); // [IC, T]
            col = llama.impl.llama_c.ggml_mul_mat(ctx0, w2, xt);
        }
        const full = llama.impl.llama_c.ggml_col2im_1d(ctx0, col, stride, @intCast(OC), 0); // [emit_len + p_total, OC]

        var out: mtmd.graph.T = undefined;
        if (state_name.len == 0 or p_total == 0) {
            out = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, full, emit_len, mtmd.graph.ne(full, 1), mtmd.graph.nb(full, 1), 0));
        } else {
            // overlap-add the tail the previous call held back
            const prev = self.stateAt(state_name); // [p_total, OC]
            const head = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, full, p_total, mtmd.graph.ne(full, 1), mtmd.graph.nb(full, 1), 0), prev);
            if (emit_len > p_total) {
                const rest = llama.impl.llama_c.ggml_view_2d(ctx0, full, emit_len - p_total, mtmd.graph.ne(full, 1), mtmd.graph.nb(full, 1), @as(usize, @intCast(p_total)) * mtmd.graph.nb(full, 0));
                out = llama.impl.llama_c.ggml_concat(ctx0, head, rest, 0);
            } else {
                out = head;
            }
            self.pushState(state_name, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, full, p_total, mtmd.graph.ne(full, 1), mtmd.graph.nb(full, 1), @as(usize, @intCast(emit_len)) * mtmd.graph.nb(full, 0))));
        }

        if (b != null) {
            out = llama.impl.llama_c.ggml_add(ctx0, out, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
        }
        return out;
    }

    /// Ports `res_unit` (pockettts-seanet.cpp:116 @171527522), a member of
    /// `mtmd_graph_pockettts_seanet`.
    ///
    /// Parameters:
    ///   - `x`: input, `[T, C]`.
    ///   - `stage`: the SEANet stage whose residual convs to apply.
    ///   - `dilation`: the first conv's.
    ///   - `state_prefix`: the first conv's state slot, or `""`.
    ///
    /// Return: `x` plus the residual branch.
    pub fn resUnit(self: *Seanet, x: mtmd.graph.T, stage: *const mtmd.model.Seanet.Stage, dilation: c_int, state_prefix: []const u8) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        var h = llama.impl.llama_c.ggml_elu(ctx0, x);
        h = self.conv1d(h, stage.res_conv1_w, stage.res_conv1_b, 1, dilation, false, state_prefix);
        h = llama.impl.llama_c.ggml_elu(ctx0, h);
        // the second conv is pointwise, it needs no left context
        h = self.conv1d(h, stage.res_conv2_w, stage.res_conv2_b, 1, 1, false, "");
        return llama.impl.llama_c.ggml_add(ctx0, x, h);
    }

    /// Ports `encode` (pockettts-seanet.cpp:126 @171527522), a member of
    /// `mtmd_graph_pockettts_seanet`: x `[T, C]` to `[T / hop, dim]`,
    /// streaming when `state_in` is populated.
    ///
    /// Parameters:
    ///   - `x`: the waveform, `[T, C]`.
    ///
    /// Return: the encoded frames.
    pub fn encode(self: *Seanet, x: mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const hparams = self.g.hparams;
        const seanet = &self.g.model.seanet;
        const stream = self.state_in.count() != 0;

        var cur = self.conv1d(x, seanet.conv_in_w, seanet.conv_in_b, 1, 1, false, if (stream) "enc_in" else "");
        self.g.cb(cur, "seanet_enc_in", -1);

        var i: c_int = 0;
        while (i < hparams.seanet_n_stage) : (i += 1) {
            const stage = &seanet.stages.items[@intCast(i)];
            const stride = hparams.seanet_ratios.items[@intCast(i)];

            cur = self.resUnit(cur, stage, 1, if (stream) self.idName("enc_res_", i) else "");
            cur = llama.impl.llama_c.ggml_elu(ctx0, cur);
            cur = self.conv1d(cur, stage.scale_conv_w, stage.scale_conv_b, stride, 1, false, if (stream) self.idName("enc_down_", i) else "");
            self.g.cb(cur, "seanet_enc_stage", i);
        }

        cur = llama.impl.llama_c.ggml_elu(ctx0, cur);
        cur = self.conv1d(cur, seanet.conv_out_w, seanet.conv_out_b, 1, 1, false, if (stream) "enc_out" else "");
        self.g.cb(cur, "seanet_enc_out", -1);

        return cur;
    }

    /// Ports `decode` (pockettts-seanet.cpp:154 @171527522), a member of
    /// `mtmd_graph_pockettts_seanet`: x `[T, dim]` to `[T * hop, 1]`,
    /// streaming when `state_in` is populated.
    ///
    /// Parameters:
    ///   - `x`: the frames, `[T, dim]`.
    ///
    /// Return: the waveform.
    pub fn decode(self: *Seanet, x: mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const hparams = self.g.hparams;
        const seanet = &self.g.model.seanet;
        const stream = self.state_in.count() != 0;

        var cur = self.conv1d(x, seanet.conv_in_w, seanet.conv_in_b, 1, 1, false, if (stream) "dec_in" else "");
        self.g.cb(cur, "seanet_dec_in", -1);

        var i: c_int = 0;
        while (i < hparams.seanet_n_stage) : (i += 1) {
            const stage = &seanet.stages.items[@intCast(i)];
            // the decoder mirrors the encoder, so the ratios are walked backwards
            const stride = hparams.seanet_ratios.items[@intCast(hparams.seanet_n_stage - 1 - i)];

            cur = llama.impl.llama_c.ggml_elu(ctx0, cur);
            const up_name = if (stream) self.idName("dec_up_", i) else "";
            cur = self.convTranspose1d(cur, stage.scale_conv_w, stage.scale_conv_b, stride, up_name);
            const res_name = if (stream) self.idName("dec_res_", i) else "";
            cur = self.resUnit(cur, stage, 1, res_name);
            self.g.cb(cur, "seanet_dec_stage", i);
        }

        cur = llama.impl.llama_c.ggml_elu(ctx0, cur);
        cur = self.conv1d(cur, seanet.conv_out_w, seanet.conv_out_b, 1, 1, false, if (stream) "dec_out" else "");
        self.g.cb(cur, "seanet_dec_out", -1);

        return cur;
    }

    /// Ports `transformer` (pockettts-seanet.cpp:186 @171527522), a member of
    /// `mtmd_graph_pockettts_seanet`: pre-norm blocks with layer scale on
    /// both residual paths (see mimi_transformer.py), causal over a window of
    /// `mimi_tfm_context` frames, streaming through the slots `pos`,
    /// `tfm_k_<il>`, `tfm_v_<il>`.
    ///
    /// Parameters:
    ///   - `cur_in`: `[dim, n_pos]`.
    ///   - `layers`: the transformer layers.
    ///   - `n_head`, `eps`: the transformer's.
    ///
    /// Return: `[dim, n_pos]`.
    pub fn transformer(self: *Seanet, cur_in: mtmd.graph.T, layers: []const mtmd.model.Layer, n_head: c_int, eps: f32) mtmd.graph.T {
        const g = &self.g;
        const ctx0 = g.ctx0;
        const hparams = g.hparams;
        var cur = cur_in;
        const n_pos = mtmd.graph.ne(cur, 1);
        const d_head = @divTrunc(mtmd.graph.ne(cur, 0), n_head);
        const prefix: i64 = hparams.mimi_tfm_context - 1;
        const n_kv = prefix + n_pos;
        const scale: f32 = 1.0 / stdlib.libm.sqrtfInt(d_head);

        // positions continue across calls, the counter lives in the state
        const base = llama.impl.llama_c.ggml_reshape_1d(ctx0, self.stateAt("pos"), 1);
        const inp_pos = llama.impl.llama_c.ggml_cast(ctx0, llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_arange(ctx0, 0.0, @floatFromInt(n_pos), 1.0), base), llama.impl.llama_c.GGML_TYPE_I32);
        self.pushState("pos", llama.impl.llama_c.ggml_scale_bias(ctx0, self.stateAt("pos"), 1.0, @floatFromInt(n_pos)));

        // banded causal mask over [cached prefix | this chunk]
        // the last factor masks out cache rows that hold no real frame yet
        const pos_k = llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_arange(ctx0, 0.0, @floatFromInt(n_kv), 1.0), n_kv, 1);
        const pos_q = llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_arange(ctx0, @floatFromInt(prefix), @floatFromInt(prefix + n_pos), 1.0), 1, n_pos);
        const diff = llama.impl.llama_c.ggml_sub(ctx0, llama.impl.llama_c.ggml_repeat_4d(ctx0, pos_q, n_kv, n_pos, 1, 1), pos_k);

        var keep = llama.impl.llama_c.ggml_mul(
            ctx0,
            llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, diff, 1.0, 0.5)), // delta >= 0
            llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, diff, -1.0, @as(f32, @floatFromInt(hparams.mimi_tfm_context)) - 0.5)), // delta < context
        );
        keep = llama.impl.llama_c.ggml_mul(ctx0, keep, llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, llama.impl.llama_c.ggml_add(ctx0, pos_k, base), 1.0, 0.5 - @as(f32, @floatFromInt(prefix)))));
        var kq_mask = llama.impl.llama_c.ggml_reshape_4d(ctx0, llama.impl.llama_c.ggml_log(ctx0, keep), n_kv, n_pos, 1, 1);
        if (g.flash_attn_type == .enabled) kq_mask = llama.impl.llama_c.ggml_cast(ctx0, kq_mask, llama.impl.llama_c.GGML_TYPE_F16);

        for (layers, 0..) |*layer, il_u| {
            const il: c_int = @intCast(il_u);
            var inp = cur;

            cur = g.buildNorm(cur, layer.ln_1_w, layer.ln_1_b, .normal, eps, il);

            var Qcur = g.buildMm(layer.q_w, cur);
            var Kcur = g.buildMm(layer.k_w, cur);
            const Vcur = g.buildMm(layer.v_w, cur);

            Qcur = llama.impl.llama_c.ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
            Kcur = llama.impl.llama_c.ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);

            Qcur = llama.impl.llama_c.ggml_rope_ext(ctx0, Qcur, inp_pos, null, @intCast(d_head), llama.impl.llama_c.GGML_ROPE_TYPE_NORMAL, 0, hparams.rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);
            Kcur = llama.impl.llama_c.ggml_rope_ext(ctx0, Kcur, inp_pos, null, @intCast(d_head), llama.impl.llama_c.GGML_ROPE_TYPE_NORMAL, 0, hparams.rope_theta, 1.0, 0.0, 1.0, 0.0, 0.0);

            // prepend the cached window, then keep this chunk's tail for the next call
            const k_name = self.idName("tfm_k_", il);
            const v_name = self.idName("tfm_v_", il);
            const k_full = llama.impl.llama_c.ggml_concat(ctx0, self.stateAt(k_name), llama.impl.llama_c.ggml_reshape_2d(ctx0, Kcur, d_head * n_head, n_pos), 1);
            const v_full = llama.impl.llama_c.ggml_concat(ctx0, self.stateAt(v_name), Vcur, 1);
            self.pushState(k_name, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, k_full, mtmd.graph.ne(k_full, 0), prefix, mtmd.graph.nb(k_full, 1), @as(usize, @intCast(n_pos)) * mtmd.graph.nb(k_full, 1))));
            self.pushState(v_name, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, v_full, mtmd.graph.ne(v_full, 0), prefix, mtmd.graph.nb(v_full, 1), @as(usize, @intCast(n_pos)) * mtmd.graph.nb(v_full, 1))));

            const q_cur = llama.impl.llama_c.ggml_reshape_4d(ctx0, Qcur, d_head, n_head, n_pos, 1);
            const k_cur = llama.impl.llama_c.ggml_reshape_4d(ctx0, k_full, d_head, n_head, n_kv, 1);
            const v_cur = llama.impl.llama_c.ggml_reshape_4d(ctx0, v_full, d_head, n_head, n_kv, 1);

            cur = g.buildAttn(layer.o_w, null, q_cur, k_cur, v_cur, kq_mask, scale, il, null);
            cur = llama.impl.llama_c.ggml_mul(ctx0, cur, layer.ls_1_w);
            cur = llama.impl.llama_c.ggml_add(ctx0, cur, inp);

            inp = cur;
            cur = g.buildNorm(cur, layer.ln_2_w, layer.ln_2_b, .normal, eps, il);
            cur = g.buildFfn(cur, layer.ff_up_w, null, null, null, layer.ff_down_w, null, .gelu, il);
            cur = llama.impl.llama_c.ggml_mul(ctx0, cur, layer.ls_2_w);
            cur = llama.impl.llama_c.ggml_add(ctx0, cur, inp);
        }
        return cur;
    }

    /// Ports `mimi_decode` (pockettts-seanet.cpp:261 @171527522), a member of
    /// `mtmd_graph_pockettts_seanet`: upsample, transformer, SEANet decoder.
    ///
    /// Parameters:
    ///   - `x`: `[dim, n_frames]`.
    ///   - `n_head`, `eps`: the transformer's.
    ///
    /// Return: `[n_samples, 1]`.
    pub fn mimiDecode(self: *Seanet, x: mtmd.graph.T, n_head: c_int, eps: f32) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const model = self.g.model;
        // model frame rate -> encoder frame rate, depthwise transposed conv
        var cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x));
        cur = self.convTranspose1d(cur, model.gen_upsample_w, null, self.g.hparams.mimi_downsample, "up");
        self.g.cb(cur, "mimi_upsample", -1);

        cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur));
        cur = self.transformer(cur, model.gen_tfm_layers.items, n_head, eps);
        self.g.cb(cur, "mimi_dec_tfm", -1);

        cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur));
        return self.decode(cur);
    }

    /// Ports `state_inputs` (pockettts-seanet.cpp:275 @171527522), a member
    /// of `mtmd_graph_pockettts_seanet`: the `state_in_<slot>` inputs.
    ///
    /// Parameters:
    ///   - `slots`: the slots, borrowed for the call.
    pub fn stateInputs(self: *Seanet, slots: []const mtmd.models.dispatch.StateSlot) void {
        const ctx0 = self.g.ctx0;
        for (slots) |slot| {
            const t = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, slot.ne0, slot.ne1);
            const name = std.fmt.allocPrintSentinel(self.arena, "state_in_{s}", .{slot.name}, 0) catch oom();
            _ = llama.impl.llama_c.ggml_set_name(t, name.ptr);
            llama.impl.llama_c.ggml_set_input(t);
            self.putState(slot.name, t);
        }
    }

    /// Ports `state_outputs` (pockettts-seanet.cpp:284 @171527522), a member
    /// of `mtmd_graph_pockettts_seanet`: the `state_out_<slot>` outputs
    /// written by the graph, expanded into `graph`.
    ///
    /// Parameters:
    ///   - `graph`: the graph to expand them into.
    pub fn stateOutputs(self: *const Seanet, graph: ?*llama.impl.llama_c.ggml_cgraph) void {
        for (self.state_out.items) |s| {
            const name = std.fmt.allocPrintSentinel(self.arena, "state_out_{s}", .{s.name}, 0) catch oom();
            _ = llama.impl.llama_c.ggml_set_name(s.t, name.ptr);
            llama.impl.llama_c.ggml_set_output(s.t);
            llama.impl.llama_c.ggml_build_forward_expand(graph, s.t);
        }
    }

    /// `prefix + std::to_string(i)`, in the arena.
    fn idName(self: *const Seanet, comptime prefix: []const u8, i: c_int) []const u8 {
        return std.fmt.allocPrint(self.arena, prefix ++ "{d}", .{i}) catch oom();
    }
};

fn oom() noreturn {
    mtmd.impl.abort("pockettts-seanet.cpp", 0, "out of memory");
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "divCeil truncates like C" {
    try std.testing.expectEqual(@as(i64, 3), divCeil(7, 3));
    try std.testing.expectEqual(@as(i64, 2), divCeil(6, 3));
    try std.testing.expectEqual(@as(i64, 1), divCeil(-2, 3)); // C: -2/3 = 0, -2%3 = -2 -> 0 + 1
}
