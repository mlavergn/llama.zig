//! DFlash2: a DFlash draft with a causal conv around each attention and FFN
//! block, and a selector that scores the transitions between neighbouring
//! block positions' top-k candidates for a walk on the CPU.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/dflash2.cpp` at v1.1.1 (`1579b0254`):
//! `llama_model_dflash`'s `load_tensors_dflash2`, `load_tensors_dflash2_conv`,
//! `build_dflash2_conv` and `graph_dflash2`, and `build_dflash2_selector`.
//! The class is `dflash.zig`'s.

const std = @import("std");
const llama = @import("../module.zig");

const src = "models/dflash2.cpp";

/// Ports `llama_model_dflash`'s `load_tensors_dflash2` (models/dflash2.cpp:5
/// @1579b0254): the selector's tensors, after checking its metadata, and
/// the convs.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on missing metadata or a missing tensor.
pub fn loadTensorsDflash2(self: *llama.model.Model, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;

    const rank: i64 = hp.dflash_selector_rank;
    if (rank <= 0 or hp.dflash_block_size <= 0 or hp.dflash_selector_top_k <= 0 or
        hp.dflash_conv_kernel_size <= 0 or hp.dflash_conv_group_size <= 0)
    {
        return exc.throw(.runtime_error, "DFlash2 model is missing conv/selector metadata", .{});
    }
    // `uint32_t` arithmetic in the C++, compared as `int64_t`.
    if (l.n_embd < @as(i64, hp.dflash_selector_top_k *% (hp.dflash_selector_top_k +% 1))) {
        return exc.throw(.runtime_error, "DFlash2 hidden size is too small for the selector lattice", .{});
    }

    self.dflash_selector_prev = try self.createTensor(.{ .tensor = .dflash_selector_prev, .suffix = "weight" }, &.{ rank, l.n_vocab }, 0, exc);
    self.dflash_selector_next = try self.createTensor(.{ .tensor = .dflash_selector_next, .suffix = "weight" }, &.{ rank, l.n_vocab }, 0, exc);
    self.dflash_selector_hidden = try self.createTensor(.{ .tensor = .dflash_selector_hidden, .suffix = "weight" }, &.{ l.n_embd, rank }, 0, exc);

    try loadTensorsDflash2Conv(self, exc);

    llama.impl.logInfo("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", .{ "load_tensors_dflash2", hp.dflash_conv_kernel_size, hp.dflash_conv_group_size, hp.dflash_selector_rank, hp.dflash_selector_top_k });
}

/// Ports `llama_model_dflash`'s `load_tensors_dflash2_conv`
/// (models/dflash2.cpp:28 @1579b0254): every layer's attention and FFN conv
/// tensors, when the draft's metadata has a conv.
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `exc`: where a throw is recorded.
///
/// Return: `error.Thrown` on a group size that does not divide the width,
/// or a missing tensor.
pub fn loadTensorsDflash2Conv(self: *llama.model.Model, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;

    const conv_meta = hp.dflash_conv_kernel_size > 0 and hp.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (@rem(l.n_embd, @as(i64, hp.dflash_conv_group_size)) != 0) {
        return exc.throw(.runtime_error, "DFlash hidden size must be divisible by conv_group_size", .{});
    }

    const kernel: i64 = hp.dflash_conv_kernel_size;
    const groups: i64 = @divTrunc(l.n_embd, @as(i64, hp.dflash_conv_group_size));
    const projected = 2 * kernel * groups;

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        layer.dflash_attn_conv_base = try self.createTensor(.{ .tensor = .dflash_attn_conv_base, .bid = i }, &.{ l.n_embd, kernel, 2 }, 0, exc);
        layer.dflash_attn_conv_proj = try self.createTensor(.{ .tensor = .dflash_attn_conv_proj, .suffix = "weight", .bid = i }, &.{ l.n_embd, projected }, 0, exc);
        layer.dflash_ffn_conv_base = try self.createTensor(.{ .tensor = .dflash_ffn_conv_base, .bid = i }, &.{ l.n_embd, kernel, 2 }, 0, exc);
        layer.dflash_ffn_conv_proj = try self.createTensor(.{ .tensor = .dflash_ffn_conv_proj, .suffix = "weight", .bid = i }, &.{ l.n_embd, projected }, 0, exc);
    }
}

/// Ports `llama_model_dflash`'s `build_dflash2_conv` (models/dflash2.cpp:53
/// @1579b0254): DFlash2's
/// causal convolution within each block, its `kernel_size` taps weighted by
/// a static base plus the token's own dynamic coefficients, one weight per
/// group of `group_size` channels. `side` picks the input (0) or output (1)
/// half of `dynamic` and `base`. Run by the base layers of DFlash2 and
/// LiliCorr drafts.
///
/// Parameters:
/// - `b`: the graph builder.
/// - `hidden_`: the input, `[n_embd, n_tokens]`.
/// - `dynamic_`: the tokens' dynamic coefficients.
/// - `base_`: the static base taps.
/// - `side`: 0 for the input half, 1 for the output half.
///
/// Return: the convolved input, a graph node.
pub fn buildDflash2Conv(b: *const llama.graph.Builder, hidden_: *llama.impl.llama_c.ggml_tensor, dynamic_: ?*llama.impl.llama_c.ggml_tensor, base_: ?*llama.impl.llama_c.ggml_tensor, side: c_int) *llama.impl.llama_c.ggml_tensor {
    const hp = b.hparams;
    var hidden = hidden_;
    const hidden_size: i64 = hidden.ne[0];
    const n_tokens: i64 = hidden.ne[1];
    const n_blocks: i64 = b.ubatch.n_seqs_unq;
    const kernel_size: i64 = hp.dflash_conv_kernel_size;
    const group_size: i64 = hp.dflash_conv_group_size;
    const n_groups = @divTrunc(hidden_size, group_size);

    llama.impl.assert(n_blocks > 0 and @rem(n_tokens, n_blocks) == 0, src, 67, "n_blocks > 0 && n_tokens % n_blocks == 0");
    llama.impl.assert(dynamic_ != null and base_ != null and side >= 0 and side < 2, src, 68, "dynamic && base && side >= 0 && side < 2");
    var dynamic = dynamic_.?;
    const base = base_.?;

    const block_size = @divTrunc(n_tokens, n_blocks);
    const ctx = b.ctx0;
    // ggml_cont copies even a tensor that is already contiguous.
    if (!llama.impl.llama_c.ggml_is_contiguous(hidden) or hidden.ne[1] != n_tokens) {
        hidden = llama.impl.llama_c.ggml_cont_2d(ctx, hidden, hidden_size, n_tokens);
    }
    if (!llama.impl.llama_c.ggml_is_contiguous(dynamic) or dynamic.ne[1] != n_tokens) {
        dynamic = llama.impl.llama_c.ggml_cont_2d(ctx, dynamic, dynamic.ne[0], n_tokens);
    }
    const blocks: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, hidden, hidden_size, block_size, n_blocks);
    const coeffs: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, dynamic, n_groups, kernel_size, 2, n_tokens);
    const side_u: usize = @intCast(side);
    const coeffs_side: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, coeffs, n_groups, kernel_size, n_tokens, coeffs.nb[1], coeffs.nb[3], side_u * coeffs.nb[2]);

    var coeff_all: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, coeffs_side);
    coeff_all = llama.impl.llama_c.ggml_reshape_4d(ctx, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = llama.impl.llama_c.ggml_repeat_4d(ctx, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    const base_side: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, llama.impl.llama_c.ggml_view_1d(ctx, base, hidden_size * kernel_size, side_u * base.nb[2]), group_size, n_groups, kernel_size, 1);

    const weight_all: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, coeff_all, base_side);

    // Taps at or past `block_size` only read the left padding and add
    // nothing.
    const n_taps = @min(kernel_size, block_size);

    var result: ?*llama.impl.llama_c.ggml_tensor = null;
    var tap: i64 = 0;
    while (tap < n_taps) : (tap += 1) {
        var values: *llama.impl.llama_c.ggml_tensor = blocks;
        if (tap > 0) {
            const previous: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, blocks, hidden_size, block_size - tap, n_blocks, blocks.nb[1], blocks.nb[2], 0);
            values = llama.impl.llama_c.ggml_pad_ext(ctx, previous, 0, 0, @intCast(tap), 0, 0, 0, 0, 0);
        }
        values = llama.impl.llama_c.ggml_reshape_2d(ctx, values, hidden_size, n_tokens);

        const weight: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_4d(ctx, weight_all, group_size, n_groups, 1, n_tokens, weight_all.nb[1], weight_all.nb[2], weight_all.nb[3], @as(usize, @intCast(tap)) * weight_all.nb[2])), hidden_size, n_tokens);

        const term: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, weight, values);
        result = if (result) |r| llama.impl.llama_c.ggml_add(ctx, r, term) else term;
    }
    // A zero-tap kernel, or an empty block, returns null in the C++; the
    // loader refuses the one and the splitter the other.
    return result.?;
}

/// Ports `build_dflash2_selector` (models/dflash2.cpp:120 @1579b0254):
/// DFlash2's selector, the top-k candidates at every block position and
/// the pairwise transition scores between neighbouring positions' sets,
/// packed into the nextn output slot for the walk on the CPU.
fn buildDflash2Selector(b: *const llama.graph.Builder, model: *const llama.model.Model, tokens_: ?*llama.impl.llama_c.ggml_tensor) void {
    const ctx = b.ctx0;
    const res = b.res;

    const hp = b.hparams;
    const n_tokens: i64 = b.n_tokens;
    const n_embd: i64 = b.n_embd;

    const top_k: i64 = hp.dflash_selector_top_k;
    const rank: i64 = hp.dflash_selector_rank;
    const n_blocks: i64 = b.ubatch.n_seqs_unq;
    llama.impl.assert(n_blocks > 0 and @rem(n_tokens, n_blocks) == 0, src, 131, "n_blocks > 0 && n_tokens % n_blocks == 0");
    llama.impl.assert(res.t_logits.?.ne[1] == n_tokens, src, 132, "res->t_logits->ne[1] == n_tokens");
    const tokens = tokens_ orelse return;

    const t_logits = res.t_logits.?;
    const tokens_per_block = @divTrunc(n_tokens, n_blocks);
    const block_size: i64 = @min(tokens_per_block, @as(i64, hp.dflash_block_size));
    const row_used = top_k + top_k * top_k;

    const candidates: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_top_k(ctx, t_logits, @intCast(top_k));
    const logits_rows: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, t_logits, 1, t_logits.ne[0], n_tokens);
    const unary: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, logits_rows, candidates), top_k, n_tokens);
    const gate = b.buildLoraMm(model.dflash_selector_hidden.?, res.t_embd.?);

    // Everything below indexes [.., tokens_per_block, n_blocks]: the block
    // position varies fastest, the sequences are the outer dimension.
    const sel: Selector = .{
        .b = b,
        .model = model,
        .top_k = top_k,
        .rank = rank,
        .n_blocks = n_blocks,
        .n_embd = n_embd,
        .row_used = row_used,
        .cand_blk = llama.impl.llama_c.ggml_reshape_3d(ctx, candidates, top_k, tokens_per_block, n_blocks),
        .unary_blk = llama.impl.llama_c.ggml_reshape_3d(ctx, unary, top_k, tokens_per_block, n_blocks),
        .gate_blk = llama.impl.llama_c.ggml_reshape_3d(ctx, gate, rank, tokens_per_block, n_blocks),
    };

    var packed_: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_3d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        const anchor_ids: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont_1d(ctx, llama.impl.llama_c.ggml_view_2d(ctx, tokens, 1, n_blocks, @as(usize, @intCast(tokens_per_block)) * tokens.nb[0], 0), n_blocks);
        packed_ = llama.impl.llama_c.ggml_concat(ctx, packed_, sel.scoreRun(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        const cand_blk = sel.cand_blk;
        const prev_ids: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_1d(ctx, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, cand_blk, top_k, block_size - 2, n_blocks, cand_blk.nb[1], cand_blk.nb[2], cand_blk.nb[1])), top_k * (block_size - 2) * n_blocks);
        packed_ = llama.impl.llama_c.ggml_concat(ctx, packed_, sel.scoreRun(2, block_size - 2, prev_ids), 1);
    }

    packed_ = llama.impl.llama_c.ggml_reshape_2d(ctx, packed_, n_embd, block_size * n_blocks);
    b.cb(packed_, "dflash2_lattice", -1);
    res.t_h_nextn = packed_;
    llama.impl.llama_c.ggml_build_forward_expand(b.gf, packed_);
}

/// What `build_dflash2_selector`'s `score_run` lambda captures.
const Selector = struct {
    b: *const llama.graph.Builder,
    model: *const llama.model.Model,
    top_k: i64,
    rank: i64,
    n_blocks: i64,
    n_embd: i64,
    row_used: i64,
    cand_blk: *llama.impl.llama_c.ggml_tensor,
    unary_blk: *llama.impl.llama_c.ggml_tensor,
    gate_blk: *llama.impl.llama_c.ggml_tensor,

    /// Ports `build_dflash2_selector`'s `score_run` (models/dflash2.cpp:155
    /// @1579b0254): a position's score reads only the candidate sets at
    /// pos - 1 and pos, so a run of positions has no internal dependency
    /// and scores in one batched matmul.
    fn scoreRun(self: *const Selector, beg_pos: i64, n_pos: i64, pred_ids: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
        const ctx = self.b.ctx0;
        const top_k = self.top_k;
        const rank = self.rank;
        const n_blocks = self.n_blocks;
        const cand_blk = self.cand_blk;
        const unary_blk = self.unary_blk;
        const gate_blk = self.gate_blk;
        const beg: usize = @intCast(beg_pos);

        const cand_run: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, cand_blk, top_k, n_pos, n_blocks, cand_blk.nb[1], cand_blk.nb[2], beg * cand_blk.nb[1]));
        const unary_run: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, unary_blk, top_k, n_pos, n_blocks, unary_blk.nb[1], unary_blk.nb[2], beg * unary_blk.nb[1]));
        const gate_run: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, gate_blk, rank, n_pos, n_blocks, gate_blk.nb[1], gate_blk.nb[2], beg * gate_blk.nb[1]));

        const n_pred = @divTrunc(pred_ids.ne[0], n_pos * n_blocks);

        const successor: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, self.model.dflash_selector_next, llama.impl.llama_c.ggml_reshape_1d(ctx, cand_run, top_k * n_pos * n_blocks)), rank, top_k, n_pos, n_blocks);
        const predecessor: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, self.model.dflash_selector_prev, pred_ids), rank, n_pred, n_pos, n_blocks);

        const gate_bcast: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, gate_run, rank, 1, n_pos, n_blocks);
        const cond: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, predecessor, llama.impl.llama_c.ggml_repeat(ctx, gate_bcast, predecessor));
        var score: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, successor, cond);
        if (n_pred == 1) {
            score = llama.impl.llama_c.ggml_repeat_4d(ctx, score, top_k, top_k, n_pos, n_blocks);
        }
        const unary_bcast: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, unary_run, top_k, 1, n_pos, n_blocks);
        score = llama.impl.llama_c.ggml_add(ctx, score, llama.impl.llama_c.ggml_repeat(ctx, unary_bcast, score));
        const hp = self.b.hparams;
        if (hp.dflash_softcap_post and hp.f_final_logit_softcapping > 0.0) {
            const cap = hp.f_final_logit_softcapping;
            score = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_tanh(ctx, llama.impl.llama_c.ggml_scale(ctx, score, 1.0 / cap)), cap);
        }

        const row: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_cast(ctx, cand_run, llama.impl.llama_c.GGML_TYPE_F32), llama.impl.llama_c.ggml_reshape_3d(ctx, score, top_k * top_k, n_pos, n_blocks), 0);
        return llama.impl.llama_c.ggml_pad(ctx, row, @intCast(self.n_embd - self.row_used), 0, 0, 0);
    }
};

/// Ports the constructor of `llama_model_dflash`'s `graph_dflash2`
/// (models/dflash2.cpp:215 @1579b0254): the DFlash2 decoder, the cache
/// injection of an embedding batch, or a token batch through the layers to
/// the logits and the selector's lattice.
///
/// Parameters:
/// - `model`: the draft.
/// - `b`: the graph builder.
///
/// Return: nothing; the graph is built into `b`.
pub fn buildGraphDflash2(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const g = llama.models.dflash.GraphBase.init(model, b);
    b.ubatch.assertEmbdOrToken(src, 216);
    if (b.ubatch.embd != null or b.ubatch.embd_row != null) {
        _ = g.buildInject();
        return;
    }

    const inp_tokens = g.buildInpTokens();
    const cur = g.buildLayers(inp_tokens);

    _ = g.buildLogits(cur);

    buildDflash2Selector(b, model, inp_tokens);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
