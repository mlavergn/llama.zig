//! Tiny-Voca: one transformer stack of the tiny-voca TTS model,
//! bidirectional, with no KV cache. The text model is the phoneme encoder,
//! whose input rows the audio pipeline builds (token + stress + voice);
//! mtmd runs the prosody and acoustic stacks of the mmproj with this
//! architecture too. A block is `x + attn(LN(x))`, then
//! `x + up/down(gelu(dwconv(LN(x))))`, with a LayerNorm at the end.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/tiny-voca.cpp` at v1.1.0 (`171527522`):
//! `llama_model_tiny_voca`'s `load_arch_hparams`, `load_arch_tensors` and
//! `build_arch_graph`, its `graph`, and `llm_graph_input_tiny_voca_conv`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

const src = "models/tiny-voca.cpp";

fn oom() noreturn {
    llama.impl.abort(src, 0, "out of memory");
}

// Mirrors the declaration of `llama_model_tiny_voca` (src/models/models.h:840 @171527522).

/// Ports `llama_model_tiny_voca`'s `load_arch_hparams` (src/models/tiny-voca.cpp:10 @171527522).
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, for the metadata.
/// - `exc`: where a thrown error is recorded.
///
/// Return: nothing, or `error.Thrown` when a required key is missing.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    self.hparams.f_norm_eps = (try ml.meta.getKey(f32, .attention_layernorm_eps, true, exc)).?;

    self.type = .unknown;
}

/// Ports `llama_model_tiny_voca`'s `load_arch_tensors` (src/models/tiny-voca.cpp:16 @171527522).
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `exc`: where a thrown error is recorded.
///
/// Return: nothing, or `error.Thrown` on a missing tensor.
pub fn loadArchTensors(self: *llama.model.Model, _: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);

    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);
    self.output_norm_b = try self.createTensor(.{ .tensor = .output_norm, .suffix = "bias" }, &.{l.n_embd}, 0, exc);

    // No output head, and the logits are unused; the embedding table is
    // reused so a sampler can still run.
    self.output = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, llama.loader.tensor_duplicated, exc);

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.attn_norm_b = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "bias", .bid = i }, &.{l.n_embd}, 0, exc);

        try self.createTensorQkv(layer, i, l.n_embd, l.n_embd, l.n_embd_gqa, l.n_embd_gqa, 0, exc);

        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_embd }, 0, exc);
        layer.wo_b = try self.createTensor(.{ .tensor = .attn_out, .suffix = "bias", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.ffn_norm_b = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "bias", .bid = i }, &.{l.n_embd}, 0, exc);

        // The depthwise conv over time, 7 taps.
        layer.ssm_conv1d = try self.createTensor(.{ .tensor = .ssm_conv1d, .suffix = "weight", .bid = i }, &.{ 7, l.n_embd }, 0, exc);
        layer.ssm_conv1d_b = try self.createTensor(.{ .tensor = .ssm_conv1d, .suffix = "bias", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, 0, exc);
        layer.ffn_up_b = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "bias", .bid = i }, &.{l.n_ff}, 0, exc);
        layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd }, 0, exc);
        layer.ffn_down_b = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "bias", .bid = i }, &.{l.n_embd}, 0, exc);
    }
}

/// Ports `llm_graph_input_tiny_voca_conv` (src/models/tiny-voca.cpp:55
/// @171527522): the row of each tap of the depthwise conv -- for token t and
/// tap k, the token of the same sequence at `pos(t) + k - pad`, or the zero
/// row `n_tokens` past the edges, so sequences that share a ubatch do not
/// mix.
pub const InpConv = struct {
    /// I32 `[d_conv * n_tokens]`.
    idx: ?*llama.impl.llama_c.ggml_tensor = null,
    d_conv: c_int,

    /// A token's sequence and position, the key of `row_of`.
    const SeqPos = struct { seq: llama.impl.llama_c.llama_seq_id, pos: llama.impl.llama_c.llama_pos };

    /// Ports `llm_graph_input_tiny_voca_conv`'s `set_input` (src/models/tiny-voca.cpp:60 @171527522).
    ///
    /// Parameters:
    /// - `self`: the input.
    /// - `ubatch_`: the ubatch; its positions and sequences are read.
    ///
    /// Return: nothing.
    pub fn setInput(self: *InpConv, ubatch_: ?*const llama.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const n_tokens: i64 = ubatch.n_tokens;
        const d_conv: i64 = self.d_conv;
        const pad: c_int = @divTrunc(self.d_conv - 1, 2);
        llama.impl.assert(ubatch.pos != null and ubatch.seq_id != null, src, 63, "ubatch->pos && ubatch->seq_id");

        // A key read twice keeps its last row, as `std::map`'s `operator[]`
        // does; the map is only looked up, so its order is no part of the
        // contract.
        var row_of: std.AutoHashMapUnmanaged(SeqPos, i32) = .empty;
        defer row_of.deinit(std.heap.c_allocator);
        var i: i64 = 0;
        while (i < n_tokens) : (i += 1) {
            const ui: usize = @intCast(i);
            row_of.put(std.heap.c_allocator, .{ .seq = ubatch.seq_id[ui][0], .pos = ubatch.pos[ui] }, @intCast(i)) catch oom();
        }

        const rows = std.heap.c_allocator.alloc(i32, @intCast(n_tokens * d_conv)) catch oom();
        defer std.heap.c_allocator.free(rows);
        i = 0;
        while (i < n_tokens) : (i += 1) {
            const ui: usize = @intCast(i);
            var k: c_int = 0;
            while (k < self.d_conv) : (k += 1) {
                const it = row_of.get(.{ .seq = ubatch.seq_id[ui][0], .pos = ubatch.pos[ui] + k - pad });
                rows[@intCast(i * d_conv + k)] = it orelse @intCast(n_tokens);
            }
        }
        llama.impl.llama_c.ggml_backend_tensor_set(self.idx, rows.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.idx));
    }
};

/// Ports `llama_model_tiny_voca`'s `build_arch_graph` (src/models/tiny-voca.cpp:82 @171527522)
/// and the constructor of its `graph` (src/models/tiny-voca.cpp:86 @171527522).
///
/// Parameters:
/// - `model`: the model.
/// - `b`: the graph builder.
///
/// Return: nothing; the embeddings and logits are in `b.res`.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_embd = b.n_embd;
    const n_tokens = b.n_tokens;
    const n_embd_head: i64 = hp.nEmbdHeadV(0);

    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), src, 89, "n_embd_head == hparams.n_embd_head_k()");
    var cur: *llama.impl.llama_c.ggml_tensor = undefined;
    var inpL = b.buildInpEmbd(model.tok_embd.?);

    const inp_pos = b.buildInpPos();

    const inp_attn = b.buildAttnInpNoCache();

    const inp_out_ids = b.buildInpOutIds();

    const d_conv: c_int = @intCast(model.layers[0].ssm_conv1d.?.ne[0]);
    const inp_conv = std.heap.c_allocator.create(InpConv) catch oom();
    inp_conv.* = .{ .d_conv = d_conv };
    inp_conv.idx = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, @as(i64, d_conv) * n_tokens);
    llama.impl.llama_c.ggml_set_input(inp_conv.idx);
    const conv_idx = inp_conv.idx;
    _ = b.res.addInput(InpConv, inp_conv);

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];

        cur = b.buildNorm(inpL, layer.attn_norm, layer.attn_norm_b, .norm, il);
        b.cb(cur, "attn_norm", il);

        {
            const qkv = b.buildQkv(layer, cur, n_embd_head, b.n_head, b.n_head_kv, il);
            var Qcur = qkv.q;
            var Kcur = qkv.k;
            const Vcur = qkv.v;

            Qcur = b.buildRope(Qcur, inp_pos, il);
            Kcur = b.buildRope(Kcur, inp_pos, il);

            b.cb(Qcur, "Qcur", il);
            b.cb(Kcur, "Kcur", il);
            b.cb(Vcur, "Vcur", il);

            cur = b.buildAttn(inp_attn, layer.wo, layer.wo_b, layer.wo_s, Qcur, Kcur, Vcur, null, null, null, 1.0 / stdlib.libm.sqrtfInt(n_embd_head), il);
            b.cb(cur, "kqv_out", il);
        }

        const ffn_inp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, cur, inpL);
        b.cb(ffn_inp, "ffn_inp", il);

        cur = b.buildNorm(ffn_inp, layer.ffn_norm, layer.ffn_norm_b, .norm, il);
        b.cb(cur, "ffn_norm", il);

        // The same-length depthwise conv over the positions of each
        // sequence: gather the taps, weight them, sum.
        {
            var x: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_pad(ctx, cur, 0, 1, 0, 0); // [n_embd, n_tokens + 1], last row 0
            x = llama.impl.llama_c.ggml_get_rows(ctx, x, conv_idx); // [n_embd, d_conv * n_tokens]
            x = llama.impl.llama_c.ggml_reshape_3d(ctx, x, n_embd, d_conv, n_tokens);
            const w = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_transpose(ctx, layer.ssm_conv1d)); // [n_embd, d_conv]
            x = llama.impl.llama_c.ggml_mul(ctx, x, llama.impl.llama_c.ggml_reshape_3d(ctx, w, n_embd, d_conv, 1));
            x = llama.impl.llama_c.ggml_sum_rows(ctx, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, x, 1, 0, 2, 3))); // [1, n_embd, n_tokens]
            cur = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_reshape_2d(ctx, x, n_embd, n_tokens), layer.ssm_conv1d_b);
            b.cb(cur, "dwconv", il);
        }

        cur = b.buildFfn(cur, layer.ffn_up, layer.ffn_up_b, null, null, null, null, layer.ffn_down, layer.ffn_down_b, null, null, .gelu_erf, .seq, il);
        b.cb(cur, "ffn_out", il);

        cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_inp);

        inpL = cur;
    }

    cur = b.buildNorm(inpL, model.output_norm, model.output_norm_b, .norm, -1);

    cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);

    b.cb(cur, "result_embd", -1);
    b.res.t_embd = cur;

    cur = b.buildLoraMm(model.output.?, cur, null);

    b.cb(cur, "result_output", -1);
    b.res.t_logits = cur;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
