//! The gated delta net: linear attention with a per-head state, shared by
//! the architectures built on it.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/delta-net-base.cpp` at v1.1.1
//! (`1579b0254`): every member of `llm_build_delta_net_base`. Also from `llama.cpp/src/models/models.h`:
//! `build_gdn_l2_norm`.
//!
//! The C++ makes these members of a subclass of `llm_graph_context`; here
//! they are functions over the builder.

const std = @import("std");
const llama = @import("../module.zig");

/// The output and the new state.
pub const OutState = struct { out: *llama.impl.llama_c.ggml_tensor, state: *llama.impl.llama_c.ggml_tensor };

/// Ports `build_gdn_l2_norm` (src/models/models.h:14 @1579b0254): the L2 norm the
/// gated delta nets apply to `q` and `k`, as an RMS norm over `eps / n`
/// scaled by `1 / sqrt(n)` (upstream PR 28068), `n` the row length.
pub fn buildGdnL2Norm(ctx: *llama.impl.llama_c.ggml_context, x: *llama.impl.llama_c.ggml_tensor, eps: f32) *llama.impl.llama_c.ggml_tensor {
    const n: f32 = @floatFromInt(x.ne[0]);

    return llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, x, eps / n), 1.0 / @sqrt(n));
}

/// The shape checks of `build_delta_net`, whose first `GGML_ASSERT` is on
/// `line` of delta-net-base.cpp.
fn checkShapes(q: *const llama.impl.llama_c.ggml_tensor, k: *const llama.impl.llama_c.ggml_tensor, v: *const llama.impl.llama_c.ggml_tensor, g: *const llama.impl.llama_c.ggml_tensor, b: *const llama.impl.llama_c.ggml_tensor, s: *const llama.impl.llama_c.ggml_tensor, comptime line: c_int) void {
    const S_k = q.ne[0];
    const H_k = q.ne[1];
    const n_tokens = q.ne[2];
    const n_seqs = q.ne[3];
    const S_v = v.ne[0];
    const H_v = v.ne[1];
    llama.impl.assert(S_k == S_v, "delta-net-base.cpp", line, "S_k == S_v");
    llama.impl.assert(@rem(H_v, H_k) == 0, "delta-net-base.cpp", line + 1, "H_v % H_k == 0");
    llama.impl.assert(q.ne[0] == S_k and q.ne[1] == H_k and q.ne[2] == n_tokens and q.ne[3] == n_seqs, "delta-net-base.cpp", line + 3, "q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs");
    llama.impl.assert(k.ne[0] == S_k and k.ne[1] == H_k and k.ne[2] == n_tokens and k.ne[3] == n_seqs, "delta-net-base.cpp", line + 4, "k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs");
    llama.impl.assert(v.ne[0] == S_v and v.ne[1] == H_v and v.ne[2] == n_tokens and v.ne[3] == n_seqs, "delta-net-base.cpp", line + 5, "v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs");
    llama.impl.assert(g.ne[0] == 1 or g.ne[0] == S_v, "delta-net-base.cpp", line + 7, "g->ne[0] == 1   || g->ne[0] == S_v");
    llama.impl.assert(g.ne[1] == H_v and g.ne[2] == n_tokens and g.ne[3] == n_seqs, "delta-net-base.cpp", line + 8, "g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs");
    llama.impl.assert(b.ne[0] == 1 and b.ne[1] == H_v and b.ne[2] == n_tokens and b.ne[3] == n_seqs, "delta-net-base.cpp", line + 9, "b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs");
    llama.impl.assert(s.ne[0] == S_v and s.ne[1] == S_v and s.ne[2] == H_v and s.ne[3] == n_seqs, "delta-net-base.cpp", line + 10, "s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs");
}

/// Ports `llm_build_delta_net_base`'s `build_delta_net` (delta-net-base.cpp:8
/// @1579b0254): the fused operator with no pending inputs, whose output
/// carries the final state.
///
/// Parameters:
/// - `self`: the graph builder.
/// - `q`, `k`, `v`, `g`, `b`: the delta net's inputs, `[S, H, n_tokens, n_seqs]`.
/// - `s`: the state, `[S_v, S_v, H_v, n_seqs]`.
///
/// Return: the output and the new state, both views of one result.
pub fn buildDeltaNet(self: *const llama.graph.Builder, q: *llama.impl.llama_c.ggml_tensor, k: *llama.impl.llama_c.ggml_tensor, v: *llama.impl.llama_c.ggml_tensor, g: *llama.impl.llama_c.ggml_tensor, b: *llama.impl.llama_c.ggml_tensor, s: *llama.impl.llama_c.ggml_tensor) OutState {
    const ctx = self.ctx0;
    const n_tokens = q.ne[2];
    const n_seqs = q.ne[3];
    const S_v = v.ne[0];
    const H_v = v.ne[1];

    checkShapes(q, k, v, g, b, s, 23);

    // The output carries the final state.
    const result: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, null, null, null, null, false);
    const output: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, result, S_v, H_v, n_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(result.*.type, S_v), llama.impl.llama_c.ggml_row_size(result.*.type, S_v * H_v), llama.impl.llama_c.ggml_row_size(result.*.type, S_v * H_v * n_tokens), 0);
    const new_state: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, result, S_v, S_v, H_v, n_seqs, llama.impl.llama_c.ggml_row_size(result.*.type, S_v), llama.impl.llama_c.ggml_row_size(result.*.type, S_v * S_v), llama.impl.llama_c.ggml_row_size(result.*.type, S_v * S_v * H_v), llama.impl.llama_c.ggml_row_size(result.*.type, S_v * H_v * n_tokens * n_seqs));

    return .{ .out = output, .state = new_state };
}

/// Ports `llm_build_delta_net_base`'s `build_conv_state` (delta-net-base.cpp:53
/// @1579b0254): the convolution's input with the saved state in front, and
/// the state written back through `build_conv_state_store`; under
/// `rs_replay`, `build_conv_state_replay`'s.
///
/// Parameters:
/// - `self`: the graph builder.
/// - `inp`: the recurrent input.
/// - `conv_states_all`: the layer's conv state rows.
/// - `qkv_mixed_`: the new inputs, `[qkv_dim, n_seq_tokens, n_seqs]`.
/// - `conv_kernel_size`, `conv_channels`: the conv's shape.
/// - `il`: the layer.
///
/// Return: the conv input, `[kernel_size + n_seq_tokens - 1, channels, n_seqs]`, a graph node.
pub fn buildConvState(self: *const llama.graph.Builder, inp: *const llama.graph.InpRs, conv_states_all: *llama.impl.llama_c.ggml_tensor, qkv_mixed_: *llama.impl.llama_c.ggml_tensor, conv_kernel_size: i64, conv_channels: i64, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = self.ctx0;
    const n_seqs: i64 = self.ubatch.n_seqs;

    if (self.cparams.rs_replay) {
        return buildConvStateReplay(self, inp, conv_states_all, qkv_mixed_, conv_kernel_size - 1, conv_channels, il, null, 0);
    }

    var conv_states = self.buildRs(inp, conv_states_all, @intCast(self.hparams.nEmbdR()), @intCast(n_seqs), null);
    self.cb(conv_states, "conv_states", il);

    conv_states = llama.impl.llama_c.ggml_reshape_3d(ctx, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    self.cb(conv_states, "conv_states_reshaped", il);

    const qkv_mixed = llama.impl.llama_c.ggml_transpose(ctx, qkv_mixed_);
    self.cb(qkv_mixed, "qkv_mixed_transposed", il);

    const conv_input: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, conv_states, qkv_mixed, 0);
    self.cb(conv_input, "conv_input", il);

    self.buildConvStateStore(inp, conv_states_all, conv_input, conv_kernel_size - 1, 0);

    return conv_input;
}

/// Ports `llm_build_delta_net_base`'s `build_kda_conv1d`
/// (delta-net-base.cpp:84 @1579b0254): one of the Q, K and V short convs of
/// a KDA layer, whose histories share one conv state row; `qkv` picks the
/// third.
///
/// Parameters:
/// - `self`: the graph builder.
/// - `inp`: the recurrent input.
/// - `conv_states_all`: the layer's conv state rows.
/// - `conv_states_seq`: the rows of the ubatch's cells (`build_rs`).
/// - `qkv`: 0, 1 or 2, the third of the row.
/// - `x_proj`: the projected input, `[d_inner, n_tokens]`.
/// - `conv_w`: the conv weight.
/// - `d_conv`, `head_dim`, `n_heads`, `n_seq_tokens`, `n_seqs`: the shapes.
/// - `il`: the layer.
///
/// Return: the conv output after SiLU, `[head_dim, n_heads, n_seq_tokens, n_seqs]`.
pub fn buildKdaConv1d(self: *const llama.graph.Builder, inp: *const llama.graph.InpRs, conv_states_all: *llama.impl.llama_c.ggml_tensor, conv_states_seq: *llama.impl.llama_c.ggml_tensor, qkv: i64, x_proj: *llama.impl.llama_c.ggml_tensor, conv_w: *llama.impl.llama_c.ggml_tensor, d_conv: i64, head_dim: i64, n_heads: i64, n_seq_tokens: i64, n_seqs: i64, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = self.ctx0;
    const d_inner = head_dim * n_heads;
    const conv_state_size = (d_conv - 1) * d_inner;
    const n_embd_r_total = 3 * conv_state_size;

    const x_3d: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, x_proj, d_inner, n_seq_tokens, n_seqs);

    var conv_x: *llama.impl.llama_c.ggml_tensor = undefined;
    if (self.cparams.rs_replay) {
        // The row holds the q, k and v conv histories one after the other.
        conv_x = buildConvStateReplay(self, inp, conv_states_all, x_3d, d_conv - 1, d_inner, il, conv_states_seq, qkv);
    } else {
        const es = llama.impl.llama_c.ggml_element_size(conv_states_seq);
        const conv_state: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, conv_states_seq, d_conv - 1, d_inner, n_seqs, @as(usize, @intCast(d_conv - 1)) * es, @as(usize, @intCast(n_embd_r_total)) * es, @as(usize, @intCast(qkv * conv_state_size)) * es);

        conv_x = llama.impl.llama_c.ggml_concat(ctx, conv_state, llama.impl.llama_c.ggml_transpose(ctx, x_3d), 0);

        self.buildConvStateStore(inp, conv_states_all, conv_x, d_conv - 1, llama.impl.llama_c.ggml_row_size(conv_states_all.*.type, qkv * conv_state_size));
    }

    const conv_weight: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, conv_w, d_conv, d_inner);
    var conv_out = llama.impl.llama_c.ggml_ssm_conv(ctx, conv_x, conv_weight);
    conv_out = llama.impl.llama_c.ggml_reshape_2d(ctx, conv_out, d_inner, self.n_tokens);
    conv_out = llama.impl.llama_c.ggml_silu(ctx, conv_out);

    return llama.impl.llama_c.ggml_reshape_4d(ctx, conv_out, head_dim, n_heads, n_seq_tokens, n_seqs);
}

/// Ports `rs_replay_keep` (delta-net-base.cpp:133 @1579b0254): whether a
/// ubatch is short enough to be rolled back, so its inputs stay pending
/// (`2 <= n_seq_tokens <= n_rs_seq + 1`); must match the rule in
/// `llama_memory_recurrent::find_slot`.
fn rsReplayKeep(cparams: *const llama.cparams.Cparams, n_seq_tokens: i64) bool {
    return n_seq_tokens >= 2 and n_seq_tokens <= @as(i64, cparams.n_rs_seq) + 1;
}

/// Ports `llm_build_delta_net_base`'s `build_conv_state_replay`
/// (delta-net-base.cpp:137 @1579b0254): the conv input under `rs_replay` --
/// the window after the kept pending tokens, then the new tokens -- with the
/// new tokens kept pending behind the committed window, or the last
/// `n_conv` columns committed. Every ubatch builds the same nodes, so the
/// allocation planned at reserve time stays valid.
///
/// Parameters:
/// - `self`: the graph builder.
/// - `inp`: the recurrent input.
/// - `conv_states_all`: the layer's conv state rows, each holding one or
///   more histories `[channels, n_conv + n_pend]`.
/// - `x`: the new conv inputs, `[channels, n_seq_tokens, n_seqs]`.
/// - `n_conv`: the window's columns.
/// - `channels`: the conv's channels.
/// - `il`: the layer.
/// - `hist_rows_`: the rows of the ubatch's cells (`build_rs`) shared by the
///   histories; null gathers them.
/// - `blk`: which history of the row.
///
/// Return: the conv input, `[n_conv + n_seq_tokens, channels, n_seqs]`.
pub fn buildConvStateReplay(self: *const llama.graph.Builder, inp: *const llama.graph.InpRs, conv_states_all: *llama.impl.llama_c.ggml_tensor, x: *llama.impl.llama_c.ggml_tensor, n_conv: i64, channels: i64, il: c_int, hist_rows_: ?*llama.impl.llama_c.ggml_tensor, blk: i64) *llama.impl.llama_c.ggml_tensor {
    const ctx = self.ctx0;
    const mctx_cur = inp.mctx;

    const kv_head: usize = mctx_cur.getHead();

    const n_hist: i64 = n_conv + @as(i64, self.cparams.n_rs_seq) + 1;
    const n_seqs: i64 = self.ubatch.n_seqs;
    const n_seq_tokens: i64 = self.ubatch.n_seq_tokens;

    llama.impl.assert(@rem(conv_states_all.ne[0], channels * n_hist) == 0, "delta-net-base.cpp", 154, "conv_states_all->ne[0] % (channels*n_hist) == 0");
    const n_blk = @divTrunc(conv_states_all.ne[0], channels * n_hist);

    llama.impl.assert(blk >= 0 and blk < n_blk, "delta-net-base.cpp", 157, "blk >= 0 && blk < n_blk");
    llama.impl.assert(x.ne[0] == channels and x.ne[1] == n_seq_tokens and x.ne[2] == n_seqs, "delta-net-base.cpp", 158, "x->ne[0] == channels && x->ne[1] == n_seq_tokens && x->ne[2] == n_seqs");
    llama.impl.assert(n_conv <= inp.n_conv, "delta-net-base.cpp", 159, "n_conv <= inp->n_conv");

    const hist_rows = hist_rows_ orelse self.buildRs(inp, conv_states_all, @intCast(conv_states_all.ne[0]), @intCast(n_seqs), null);
    llama.impl.assert(hist_rows.ne[0] == conv_states_all.ne[0] and hist_rows.ne[1] == n_seqs, "delta-net-base.cpp", 164, "hist_rows->ne[0] == conv_states_all->ne[0] && hist_rows->ne[1] == n_seqs");

    // Channels first: [window | pending], the histories of a row one after
    // the other.
    var hist: *llama.impl.llama_c.ggml_tensor = undefined;
    if (n_blk == 1) {
        hist = llama.impl.llama_c.ggml_reshape_3d(ctx, hist_rows, channels, n_hist, n_seqs);
    } else {
        hist = llama.impl.llama_c.ggml_reshape_4d(ctx, hist_rows, channels, n_hist, n_blk, n_seqs);
        hist = llama.impl.llama_c.ggml_view_3d(ctx, hist, channels, n_hist, n_seqs, hist.nb[1], hist.nb[3], @as(usize, @intCast(blk)) * hist.nb[2]);
    }
    self.cb(hist, "conv_hist", il);

    const win_cols = if (n_conv == inp.rep_cols_r.?.ne[0]) inp.rep_cols_r else inp.rep_cols_p;
    llama.impl.assert(win_cols != null and win_cols.?.ne[0] == n_conv, "delta-net-base.cpp", 177, "win_cols && win_cols->ne[0] == n_conv");

    // [channels, n_conv + n_seq_tokens]: the window after the kept pending
    // tokens, then the new tokens (built channels first, a transposed concat
    // is much slower than a concat and a transpose).
    const cols: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_get_rows(ctx, hist, win_cols.?), x, 1);

    const conv_input: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_transpose(ctx, cols));
    self.cb(conv_input, "conv_input", il);

    // Keep: the new tokens stay pending behind the committed window, else
    // commit the last n_conv columns.
    const n_dst: i64 = if (rsReplayKeep(self.cparams, n_seq_tokens)) n_conv + n_seq_tokens else n_conv;

    const tail: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, cols, channels, n_dst, n_seqs, cols.nb[1], cols.nb[2], @as(usize, @intCast(n_conv + n_seq_tokens - n_dst)) * cols.nb[1]);
    // The rows as [channels, n_blk*n_hist, cells], so that the view of the
    // ubatch cells keeps their strides (-sm tensor).
    const hist_all: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, conv_states_all, channels, n_blk * n_hist, conv_states_all.ne[1]);
    const hist_dst: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, hist_all, channels, n_dst, n_seqs, hist_all.nb[1], hist_all.nb[2], kv_head * hist_all.nb[2] + @as(usize, @intCast(blk * n_hist)) * hist_all.nb[1]);
    llama.impl.llama_c.ggml_build_forward_expand(self.gf, llama.impl.llama_c.ggml_cpy(ctx, tail, hist_dst));

    return conv_input;
}

/// Ports `llm_build_delta_net_base`'s `build_recurrent_attn_replay`
/// (delta-net-base.cpp:200 @1579b0254): the delta net under `rs_replay` --
/// the op replays the kept pending inputs, then runs the new tokens -- with
/// the state after the replay (keep) or the final state committed, and the
/// new tokens' inputs stored as pending.
///
/// Parameters:
/// - `self`: the graph builder.
/// - `inp`: the recurrent input.
/// - `ssm_states_all`: the layer's state rows.
/// - `q`, `k`, `v`, `g`, `b`: the delta net's inputs.
/// - `s`: the state, `[S_v, S_v, H_v, n_seqs]`.
/// - `il`: the layer.
///
/// Return: the output, `[S_v, H_v, n_seq_tokens, n_seqs]`.
pub fn buildRecurrentAttnReplay(self: *const llama.graph.Builder, inp: *const llama.graph.InpRs, ssm_states_all: *llama.impl.llama_c.ggml_tensor, q: *llama.impl.llama_c.ggml_tensor, k: *llama.impl.llama_c.ggml_tensor, v: *llama.impl.llama_c.ggml_tensor, g: *llama.impl.llama_c.ggml_tensor, b: *llama.impl.llama_c.ggml_tensor, s: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = self.ctx0;
    const mctx_cur = inp.mctx;

    const kv_head: usize = mctx_cur.getHead();

    const n_pend: i64 = @as(i64, self.cparams.n_rs_seq) + 1;
    const n_seqs: i64 = self.ubatch.n_seqs;
    const n_seq_tokens: i64 = self.ubatch.n_seq_tokens;

    const S_k = k.ne[0];
    const H_k = k.ne[1];
    const S_v = v.ne[0];
    const H_v = v.ne[1];
    const g0 = g.ne[0];

    const n_embd_s: i64 = self.hparams.nEmbdS();
    const row_size = llama.impl.llama_c.ggml_row_size(ssm_states_all.*.type, n_embd_s);

    // The pending inputs of the cells: k [S_k, H_k, n_pend], v [S_v, H_v,
    // n_pend], gb [g0, H_v, 2*n_pend] (the gates, then the betas). The views
    // of the ubatch cells keep the strides of these 4D views, so that -sm
    // tensor can split them by heads.
    const spk: *llama.impl.llama_c.ggml_tensor = mctx_cur.getSpkL(il).?;
    const spv: *llama.impl.llama_c.ggml_tensor = mctx_cur.getSpvL(il).?;
    const spgb: *llama.impl.llama_c.ggml_tensor = mctx_cur.getSpgbL(il).?;

    const ck: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, spk, S_k, H_k, n_pend, spk.ne[1]);
    const cv: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, spv, S_v, H_v, n_pend, spv.ne[1]);
    const cgb: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, spgb, g0, H_v, 2 * n_pend, spgb.ne[1]);

    const Gather = struct {
        fn gather(bld: *const llama.graph.Builder, in: *const llama.graph.InpRs, rows: *llama.impl.llama_c.ggml_tensor, c: *llama.impl.llama_c.ggml_tensor, ns: i64) *llama.impl.llama_c.ggml_tensor {
            // The gdn op can store the new inputs into these rows while it
            // replays them, so it reads a copy.
            return llama.impl.llama_c.ggml_reshape_4d(bld.ctx0, bld.buildRsGathered(in, rows, @intCast(rows.ne[0]), @intCast(ns), null, true), c.ne[0], c.ne[1], c.ne[2], ns);
        }
    };

    const pk = Gather.gather(self, inp, spk, ck, n_seqs);
    const pv = Gather.gather(self, inp, spv, cv, n_seqs);
    const pgb = Gather.gather(self, inp, spgb, cgb, n_seqs);

    const keep = rsReplayKeep(self.cparams, n_seq_tokens);

    const state_dst: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, ssm_states_all, n_embd_s, n_seqs, ssm_states_all.nb[1], kv_head * row_size);

    // The gdn op replays the kept pending tokens, then runs the new tokens.
    const result: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, pk, pv, pgb, inp.rep_n, keep);

    const output: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, result, S_v, H_v, n_seq_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(result.*.type, S_v), llama.impl.llama_c.ggml_row_size(result.*.type, S_v * H_v), llama.impl.llama_c.ggml_row_size(result.*.type, S_v * H_v * n_seq_tokens), 0);
    self.cb(output, "attn_output", il);

    // Keep: the state after the replay, else the final state.
    const new_state: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, result, n_embd_s, n_seqs, llama.impl.llama_c.ggml_row_size(result.*.type, n_embd_s), llama.impl.llama_c.ggml_row_size(result.*.type, S_v * H_v * n_seq_tokens * n_seqs));
    llama.impl.llama_c.ggml_build_forward_expand(self.gf, llama.impl.llama_c.ggml_cpy(ctx, new_state, state_dst));

    // The inputs of the new tokens, stored as pending; only used when keep,
    // a longer ubatch stores its first n_pend tokens.
    const n_st = @min(n_seq_tokens, n_pend);
    const Store = struct {
        fn store(bld: *const llama.graph.Builder, xs: *llama.impl.llama_c.ggml_tensor, c: *llama.impl.llama_c.ggml_tensor, t0: i64, nst: i64, ns: i64, head: usize) void {
            const x_st: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(bld.ctx0, xs, xs.ne[0], xs.ne[1], nst, ns, xs.nb[1], xs.nb[2], xs.nb[3], 0);
            const dst: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(bld.ctx0, c, xs.ne[0], xs.ne[1], nst, ns, c.nb[1], c.nb[2], c.nb[3], head * c.nb[3] + @as(usize, @intCast(t0)) * c.nb[2]);
            llama.impl.llama_c.ggml_build_forward_expand(bld.gf, llama.impl.llama_c.ggml_cpy(bld.ctx0, x_st, dst));
        }
    };
    Store.store(self, k, ck, 0, n_st, n_seqs, kv_head);
    Store.store(self, v, cv, 0, n_st, n_seqs, kv_head);
    Store.store(self, g, cgb, 0, n_st, n_seqs, kv_head);
    Store.store(self, b, cgb, n_pend, n_st, n_seqs, kv_head);

    return output;
}

/// Ports `llm_build_delta_net_base`'s `build_recurrent_attn`
/// (delta-net-base.cpp:287 @1579b0254): the delta net over the saved state,
/// with the new state written back; under `rs_replay`,
/// `build_recurrent_attn_replay`.
///
/// Parameters:
/// - `self`: the graph builder.
/// - `inp`: the recurrent input.
/// - `ssm_states_all`: the layer's state rows.
/// - `q`, `k`, `v`, `g`, `b`: the delta net's inputs.
/// - `s`: the state, `[S_v, S_v, H_v, n_seqs]`.
/// - `il`: the layer.
///
/// Return: the output, `[S_v, H_v, n_seq_tokens, n_seqs]`.
pub fn buildRecurrentAttn(self: *const llama.graph.Builder, inp: *const llama.graph.InpRs, ssm_states_all: *llama.impl.llama_c.ggml_tensor, q: *llama.impl.llama_c.ggml_tensor, k: *llama.impl.llama_c.ggml_tensor, v: *llama.impl.llama_c.ggml_tensor, g: *llama.impl.llama_c.ggml_tensor, b: *llama.impl.llama_c.ggml_tensor, s: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    if (self.cparams.rs_replay) {
        return buildRecurrentAttnReplay(self, inp, ssm_states_all, q, k, v, g, b, s, il);
    }

    const ctx = self.ctx0;

    // A rollback replays the kept tokens, the gdn op does not write state
    // snapshots.
    llama.impl.assert(self.cparams.n_rs_seq == 0, "delta-net-base.cpp", 302, "cparams.n_rs_seq == 0");

    const kv_head: usize = inp.mctx.getHead();
    const n_seqs = s.ne[3];
    const n_embd_s: i64 = self.hparams.nEmbdS();

    const attn_out = buildDeltaNet(self, q, k, v, g, b, s);
    self.cb(attn_out.out, "attn_output", il);
    self.cb(attn_out.state, "new_state", il);

    llama.impl.llama_c.ggml_build_forward_expand(self.gf, llama.impl.llama_c.ggml_cpy(ctx, attn_out.state, llama.impl.llama_c.ggml_view_2d(ctx, ssm_states_all, n_embd_s, n_seqs, ssm_states_all.nb[1], kv_head * @as(usize, @intCast(n_embd_s)) * llama.impl.llama_c.ggml_element_size(ssm_states_all))));

    return attn_out.out;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
