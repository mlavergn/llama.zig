//! Inkling2: SWA and full-attention layers with no RoPE -- a per-head
//! relative-position bias carries the positions, log-scaled on the full
//! layers -- causal short convolutions on K, V and both sublayer outputs,
//! attention over the depth (block attention residuals) in place of plain
//! residuals, and a SiTU mixture of experts. `inkling2_loop.zig` builds the
//! looped variant on the helpers here.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/inkling2.cpp` at v1.1.1 (`1579b0254`):
//! `llama_model_inkling2`'s `load_arch_hparams`, `load_arch_tensors` and
//! `build_arch_graph`, and its `graph` with the helpers it declares. Also
//! from `llama.cpp/src/models/models.h`: `graph_nodes_per_tensor`,
//! `n_layer_phys`, the loop controllers and `loop_layer`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

const src = "models/inkling2.cpp";

fn oom() noreturn {
    llama.impl.abort(src, 0, "out of memory");
}

// Mirrors the message controllers of the q, k, v and ffn inputs of a looped
// layer, `LOOP_CTRL_Q` to `LOOP_CTRL_COUNT` (src/models/models.h:2677
// @1579b0254).
pub const loop_ctrl_q: usize = 0;
pub const loop_ctrl_k: usize = 1;
pub const loop_ctrl_v: usize = 2;
pub const loop_ctrl_ffn: usize = 3;
pub const loop_ctrl_count: usize = 4;

/// Mirrors `llama_model_inkling2`'s `loop_layer` (src/models/models.h:2679
/// @1579b0254): the message query and the controllers of one looped layer
/// (inkling2_loop), whose tensors the model owns.
pub const LoopLayer = struct {
    msg_query: ?*llama.impl.llama_c.ggml_tensor = null,
    ctrl_down: [loop_ctrl_count]?*llama.impl.llama_c.ggml_tensor = @splat(null),
    ctrl_gain: [loop_ctrl_count]?*llama.impl.llama_c.ggml_tensor = @splat(null),
    ctrl_forget: [loop_ctrl_count]?*llama.impl.llama_c.ggml_tensor = @splat(null),
};

/// Ports `llama_model_inkling2`'s `graph_nodes_per_tensor`
/// (src/models/models.h:2671 @1579b0254).
///
/// Parameters:
/// - `model`: the model; unread.
///
/// Return: the graph size budget, in nodes per model tensor.
pub fn graphNodesPerTensor(model: *const llama.model.Model) u32 {
    _ = model;
    return 32;
}

/// Ports `llama_model_inkling2`'s virtual `n_layer_phys`
/// (src/models/models.h:2674 @1579b0254) and inkling2_loop's override
/// (src/models/models.h:2735 @1579b0254): the layers stored in the file.
fn nLayerPhys(model: *const llama.model.Model) u32 {
    if (model.arch == .inkling2_loop) return @intCast(llama.models.inkling2_loop.state(model).n_phys);
    return model.hparams.nLayer();
}

/// Ports `llama_model_inkling2`'s `load_arch_hparams` (models/inkling2.cpp:4 @1579b0254).
///
/// Parameters:
/// - `self`: the model whose hyperparameters are read.
/// - `ml`: the loader, borrowed.
/// - `exc`: where a throw is recorded.
///
/// Return: nothing, or `error.Thrown` where the C++ throws.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;
    hp.f_qk_clip = (try meta.getKey(f32, .attention_qk_clip, true, exc)).?;
    hp.attn_res_block_size = (try meta.getKey(u32, .attn_res_block_size, true, exc)).?;
    hp.n_shortconv_l_cache = (try meta.getKey(u32, .shortconv_l_cache, true, exc)).?;

    // The relative-position bias, and the log-scaled positions of the
    // full-attention layers.
    hp.n_relative = (try meta.getKey(u32, .attention_relative_length, true, exc)).?;
    hp.n_relative_extent = (try meta.getKey(u32, .attention_relative_extent, true, exc)).?;
    hp.f_relative_clip = (try meta.getKey(f32, .attention_relative_clip, true, exc)).?;
    hp.n_log_scale_floor = (try meta.getKey(u32, .attention_log_scale_floor, true, exc)).?;
    hp.f_log_scale_alpha = (try meta.getKey(f32, .attention_log_scale_alpha, true, exc)).?;

    // The embedding and output tensors are padded past the vocabulary.
    hp.n_vocab_padded = (try meta.getKey(u32, .vocab_size, true, exc)).?;
    hp.n_vocab_unpadded = (try meta.getKey(u32, .vocab_size_unpadded, true, exc)).?;

    // MoE.
    _ = try meta.getKeyOrArr(u32, .expert_feed_forward_length, &hp.n_ff_exp_arr, hp.n_layer_all, true, exc);

    hp.situ_beta = (try meta.getKey(f32, .activation_situ_beta, true, exc)).?;
    hp.situ_linear_beta = (try meta.getKey(f32, .activation_situ_linear_beta, true, exc)).?;
    if (try meta.getKey(f32, .expert_weights_scale, false, exc)) |v| hp.expert_weights_scale = v;

    hp.f_final_logit_softcapping = 0.0;
    if (try meta.getKey(f32, .final_logit_softcapping, false, exc)) |v| hp.f_final_logit_softcapping = v;

    // The sliding window.
    hp.n_swa = (try meta.getKey(u32, .attention_sliding_window, true, exc)).?;
    _ = try meta.getArr(u32, .attention_sliding_window_pattern, &hp.is_swa_impl, true, exc);

    const n_pattern: u32 = (try meta.getArrN(.attention_sliding_window_pattern, true, exc)).?;

    const i32_max: u32 = std.math.maxInt(i32);
    if (n_pattern != hp.nLayer() or hp.n_relative == 0 or hp.n_relative_extent == 0 or hp.n_swa == 0 or
        hp.attn_res_block_size == 0 or hp.n_log_scale_floor == 0 or hp.n_shortconv_l_cache < 2 or
        hp.n_shortconv_l_cache > 64 or hp.n_relative_extent > i32_max or hp.n_swa > i32_max or
        hp.n_vocab_unpadded == 0 or hp.n_vocab_unpadded > hp.n_vocab_padded)
    {
        return exc.throw(.runtime_error, "inkling2: invalid dimensions, vocabulary, or layer pattern", .{});
    }

    for ([_]f32{ hp.f_norm_rms_eps, hp.f_qk_clip, hp.f_relative_clip, hp.situ_beta, hp.situ_linear_beta }) |value| {
        if (!std.math.isFinite(value) or value <= 0.0) {
            return exc.throw(.runtime_error, "inkling2: normalization, clipping and scaling parameters must be finite and positive", .{});
        }
    }

    if (!std.math.isFinite(hp.f_log_scale_alpha) or hp.f_log_scale_alpha < 0.0) {
        return exc.throw(.runtime_error, "inkling2: invalid logarithmic scale", .{});
    }

    hp.swa_type = @backingInt(llama.hparams.SwaType.standard);
    hp.expert_router_f32 = true;
    hp.expert_weights_norm_eps = 1e-20;

    // No RoPE, the relative-position bias carries the positions.
    @memset(&hp.rope_pattern, 0);

    // The convolution state keeps K, V, the attention output and the FFN
    // output of the widest layer.
    var n_channels_max: u64 = 0;

    var il: u32 = 0;
    while (il < hp.nLayer()) : (il += 1) {
        if (hp.nHeadKv(il) == 0 or hp.nHead(il) % hp.nHeadKv(il) != 0 or
            hp.nEmbdHeadK(il) != hp.nEmbdHeadV(il) or hp.nExpertUsed(il) == 0 or
            hp.nExpertUsed(il) > hp.n_expert or hp.nFfExp(il) == 0)
        {
            return exc.throw(.runtime_error, "inkling2: invalid attention or expert dimensions", .{});
        }

        n_channels_max = @max(n_channels_max, 2 * @as(u64, hp.nEmbdKGqa(il)) + 2 * @as(u64, hp.n_embd));
    }

    if (n_channels_max *% (hp.n_shortconv_l_cache - 1) > std.math.maxInt(u32)) {
        return exc.throw(.runtime_error, "inkling2: convolution state is too large", .{});
    }

    hp.n_sconv_channels = @truncate(n_channels_max);

    self.type = .unknown;
}

/// Ports `llama_model_inkling2`'s `load_arch_tensors` (models/inkling2.cpp:84 @1579b0254).
///
/// Parameters:
/// - `self`: the model whose tensors are created.
/// - `ml`: the loader; unread here.
/// - `exc`: where a throw is recorded.
///
/// Return: nothing, or `error.Thrown` where the C++ throws.
pub fn loadArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    _ = ml;
    const hp = &self.hparams;
    const nr = llama.loader.tensor_not_required;

    if (hp.n_vocab_unpadded != self.vocab.nTokens()) {
        return exc.throw(.runtime_error, "inkling2: tokenizer size must equal the unpadded vocabulary size", .{});
    }

    const n_embd: i64 = hp.n_embd;
    const n_expert: i64 = hp.n_expert;
    const n_vocab_padded: i64 = hp.n_vocab_padded;
    const n_rel: i64 = hp.n_relative;
    const n_conv: i64 = hp.n_shortconv_l_cache;

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ n_embd, n_vocab_padded }, 0, exc);
    self.tok_norm = try self.createTensor(.{ .tensor = .token_embd_norm, .suffix = "weight", .bid = 0 }, &.{n_embd}, 0, exc);

    // Output.
    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ n_embd, n_vocab_padded }, 0, exc);
    self.prec_policy.setAcc(self.output, llama.impl.llama_c.GGML_PREC_F32);
    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{n_embd}, 0, exc);
    self.output_res_query = try self.createTensor(.{ .tensor = .output_res_query, .suffix = "weight" }, &.{n_embd}, llama.loader.tensor_no_scale, exc);

    const n_phys = nLayerPhys(self);
    var iu: u32 = 0;
    while (iu < n_phys) : (iu += 1) {
        const i: i32 = @intCast(iu);
        const layer = &self.layers[iu];

        const n_head: i64 = hp.nHead(iu);
        const n_head_kv: i64 = hp.nHeadKv(iu);
        const n_embd_head: i64 = hp.nEmbdHeadK(iu);
        const n_ff_exp: i64 = hp.nFfExp(iu);
        const n_extent: i64 = if (hp.isSwa(iu)) hp.n_swa else hp.n_relative_extent;

        // Attention.
        layer.wq = try self.createTensor(.{ .tensor = .attn_q, .suffix = "weight", .bid = i }, &.{ n_embd, n_embd_head * n_head }, 0, exc);
        layer.wk = try self.createTensor(.{ .tensor = .attn_k, .suffix = "weight", .bid = i }, &.{ n_embd, n_embd_head * n_head_kv }, 0, exc);
        layer.wv = try self.createTensor(.{ .tensor = .attn_v, .suffix = "weight", .bid = i }, &.{ n_embd, n_embd_head * n_head_kv }, 0, exc);
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ n_embd_head * n_head, n_embd }, 0, exc);
        layer.wqkv_gate = try self.createTensor(.{ .tensor = .attn_gate, .suffix = "weight", .bid = i }, &.{ n_embd, n_embd_head * n_head }, 0, exc);

        layer.attn_q_clip = try self.createTensor(.{ .tensor = .attn_q_clip, .suffix = "weight", .bid = i }, &.{ n_embd_head, n_head }, 0, exc);
        layer.attn_sink_proj = try self.createTensor(.{ .tensor = .attn_sink_proj, .suffix = "weight", .bid = i }, &.{ n_embd, n_head }, 0, exc);

        // The relative-position bias.
        layer.attn_rel = try self.createTensor(.{ .tensor = .attn_rel, .suffix = "weight", .bid = i }, &.{ n_embd, n_rel * n_head }, 0, exc);
        layer.attn_rel_bias = try self.createTensor(.{ .tensor = .attn_rel_bias, .suffix = "weight", .bid = i }, &.{ n_rel, n_extent }, llama.loader.tensor_no_scale, exc);
        layer.attn_rel_clip = try self.createTensor(.{ .tensor = .attn_rel_clip, .suffix = "weight", .bid = i }, &.{ n_rel, n_head }, 0, exc);

        // The short convolutions.
        layer.attn_k_conv = try self.createTensor(.{ .tensor = .attn_k_conv, .suffix = "weight", .bid = i }, &.{ n_conv, n_embd_head * n_head_kv }, 0, exc);
        layer.attn_v_conv = try self.createTensor(.{ .tensor = .attn_v_conv, .suffix = "weight", .bid = i }, &.{ n_conv, n_embd_head * n_head_kv }, 0, exc);
        layer.attn_post_conv = try self.createTensor(.{ .tensor = .attn_post_conv, .suffix = "weight", .bid = i }, &.{ n_conv, n_embd }, 0, exc);
        layer.ffn_post_conv = try self.createTensor(.{ .tensor = .ffn_post_conv, .suffix = "weight", .bid = i }, &.{ n_conv, n_embd }, 0, exc);

        if (hp.isSwa(iu)) {
            layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
        } else {
            // Full-attention layers: separate Q, K and V input norms, and
            // input-dependent taps for the K and V convolutions.
            layer.attn_q_inp_norm = try self.createTensor(.{ .tensor = .attn_q_inp_norm, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
            layer.attn_k_inp_norm = try self.createTensor(.{ .tensor = .attn_k_inp_norm, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
            layer.attn_v_inp_norm = try self.createTensor(.{ .tensor = .attn_v_inp_norm, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
            layer.attn_k_conv_proj = try self.createTensor(.{ .tensor = .attn_k_conv_proj, .suffix = "weight", .bid = i }, &.{ n_embd, n_conv * n_head_kv }, 0, exc);
            layer.attn_v_conv_proj = try self.createTensor(.{ .tensor = .attn_v_conv_proj, .suffix = "weight", .bid = i }, &.{ n_embd, n_conv * n_head_kv }, 0, exc);
        }

        // The block attention residuals.
        if (i > 0) {
            layer.attn_res_query = try self.createTensor(.{ .tensor = .attn_res_query, .suffix = "weight", .bid = i }, &.{ n_embd, if (hp.isSwa(iu)) 1 else 3 }, llama.loader.tensor_no_scale, exc);
        }
        layer.ffn_res_query = try self.createTensor(.{ .tensor = .ffn_res_query, .suffix = "weight", .bid = i }, &.{n_embd}, llama.loader.tensor_no_scale, exc);

        // MoE.
        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{n_embd}, 0, exc);
        layer.ffn_gate_inp = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "weight", .bid = i }, &.{ n_embd, n_expert }, 0, exc);
        layer.ffn_exp_probs_b = try self.createTensor(.{ .tensor = .ffn_exp_probs_b, .suffix = "bias", .bid = i }, &.{n_expert}, nr, exc);
        layer.ffn_gate_up_exps = try self.createTensor(.{ .tensor = .ffn_gate_up_exps, .suffix = "weight", .bid = i }, &.{ n_embd, 2 * n_ff_exp, n_expert }, 0, exc);
        layer.ffn_down_exps = try self.createTensor(.{ .tensor = .ffn_down_exps, .suffix = "weight", .bid = i }, &.{ n_ff_exp, n_embd, n_expert }, 0, exc);
    }
}

/// Ports `llama_model_inkling2`'s `build_arch_graph` (models/inkling2.cpp:160
/// @1579b0254) and the constructor of its `graph` (models/inkling2.cpp:470
/// @1579b0254).
///
/// Parameters:
/// - `model`: the model, borrowed.
/// - `b`: the graph builder.
/// - `params`: the graph parameters; unread.
///
/// Return: nothing; the graph is in `b`'s result.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, params: *const llama.graph.Params) void {
    _ = params;
    var g: Graph = .{ .model = model, .b = b };
    defer g.deinit();

    var cur = g.buildInputs();

    var blocks: std.ArrayList(*llama.impl.llama_c.ggml_tensor) = .empty;
    defer blocks.deinit(std.heap.c_allocator);
    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        // DSpark target features: the partial block at the layer input.
        b.res.t_layer_inp[@intCast(il)] = cur;
        cur = g.buildLayer(il, il, cur, &blocks, null, null);
    }

    g.buildOutput(cur, blocks.items);
}

/// Mirrors `llama_model_inkling2`'s `graph` (src/models/models.h:2686
/// @1579b0254): the builder with the helpers the plain and the looped graph
/// share, the hybrid input, the log-scaled positions, and the per-graph
/// caches of `mix_stack` and the zero sinks. Its constructor without a body
/// (`no_build`) is a `Graph` whose caller builds its own.
pub const Graph = struct {
    model: *const llama.model.Model,
    b: *const llama.graph.Builder,

    inp: ?*llama.graph.InpMemHybridIswaRel = null,
    recr: ?*llama.graph.InpRs = null,

    inp_out_ids: ?*llama.impl.llama_c.ggml_tensor = null,
    /// The log-scaled positions.
    tau: ?*llama.impl.llama_c.ggml_tensor = null,

    /// The normalized state stacks of `mix`, keyed by their tensors.
    mix_stacks: std.ArrayList(MixStack) = .empty,
    /// The zero sinks, by head count.
    zero_sinks: std.ArrayList(ZeroSinks) = .empty,

    const MixStack = struct { key: []*llama.impl.llama_c.ggml_tensor, val: *llama.impl.llama_c.ggml_tensor };
    const ZeroSinks = struct { n_head: i64, val: *llama.impl.llama_c.ggml_tensor };

    /// Frees the caches.
    ///
    /// Return: nothing.
    pub fn deinit(self: *Graph) void {
        for (self.mix_stacks.items) |e| std.heap.c_allocator.free(e.key);
        self.mix_stacks.deinit(std.heap.c_allocator);
        self.zero_sinks.deinit(std.heap.c_allocator);
    }

    /// Ports `llama_model_inkling2::graph`'s `clip` (models/inkling2.cpp:165
    /// @1579b0254): each row scaled down to an L2 norm of at most
    /// `threshold`, after the optional per-channel scale.
    ///
    /// Return: the clipped tensor, a graph node.
    pub fn clip(self: *const Graph, cur_: *llama.impl.llama_c.ggml_tensor, scale: ?*llama.impl.llama_c.ggml_tensor, threshold: f32) *llama.impl.llama_c.ggml_tensor {
        const ctx = self.b.ctx0;
        var cur = cur_;
        if (scale) |s| {
            cur = llama.impl.llama_c.ggml_mul(ctx, cur, s);
        }

        // x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, eps) = x/max(|x|, eps).
        return llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_l2_norm(ctx, cur, threshold), threshold);
    }

    /// Ports `llama_model_inkling2::graph`'s `mix_stack`
    /// (models/inkling2.cpp:176 @1579b0254): the normalized states of
    /// `list`, last first: `[norm(l_n-1), ..., norm(l_0)]`. The stacks are
    /// kept per graph, so each block is normalized and copied once.
    fn mixStack(self: *Graph, list: []const *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
        for (self.mix_stacks.items) |e| {
            if (std.mem.eql(*llama.impl.llama_c.ggml_tensor, e.key, list)) return e.val;
        }

        const ctx = self.b.ctx0;
        var res: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_rms_norm(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, list[list.len - 1], self.b.n_embd, 1, self.b.n_tokens), 1e-6);
        if (list.len > 1) {
            res = llama.impl.llama_c.ggml_concat(ctx, res, self.mixStack(list[0 .. list.len - 1]), 1);
        }

        const key = std.heap.c_allocator.dupe(*llama.impl.llama_c.ggml_tensor, list) catch oom();
        self.mix_stacks.append(std.heap.c_allocator, .{ .key = key, .val = res }) catch oom();
        return res;
    }

    /// Ports `llama_model_inkling2::graph`'s `mix` (models/inkling2.cpp:191
    /// @1579b0254): attention over the depth, mixing the earlier block
    /// outputs and `cur` with learned queries.
    ///
    /// Parameters:
    /// - `blocks`: the earlier block outputs, oldest first.
    /// - `cur`: the current state, `[n_embd, n_tokens]`.
    /// - `query`: the queries, `[n_embd, n_queries]`.
    ///
    /// Return: the mix, `[n_queries, n_embd, n_tokens]`.
    pub fn mix(self: *Graph, blocks: []const *llama.impl.llama_c.ggml_tensor, cur: *llama.impl.llama_c.ggml_tensor, query: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
        const ctx = self.b.ctx0;
        const n_embd = self.b.n_embd;
        const n_tokens = self.b.n_tokens;

        // [norm(b_n-1), ..., norm(b_0), norm(cur)]
        var states = self.mixStack(&.{cur});
        if (blocks.len != 0) {
            states = llama.impl.llama_c.ggml_concat(ctx, self.mixStack(blocks), states, 1);
        }

        // One token needs no copy of the queries.
        const queries: *llama.impl.llama_c.ggml_tensor = if (n_tokens == 1) query else llama.impl.llama_c.ggml_repeat(ctx, query, llama.impl.llama_c.ggml_new_tensor_3d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_embd, query.ne[1], n_tokens));

        var scores: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, states, queries);
        scores = llama.impl.llama_c.ggml_soft_max_ext(ctx, scores, null, 1.0 / stdlib.libm.sqrtfInt(n_embd), 0.0);

        return llama.impl.llama_c.ggml_mul_mat(ctx, scores, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_transpose(ctx, states))); // [n_queries, n_embd, n_tokens]
    }

    /// Ports `llama_model_inkling2::graph`'s `convolve`
    /// (models/inkling2.cpp:210 @1579b0254): a causal short convolution with
    /// a residual; `dynamic` adds input-dependent taps per head. The last
    /// `n_conv - 1` inputs of each sequence live in the recurrent state at
    /// channel offset `offset`.
    ///
    /// Return: the output, `[n_channels, n_tokens]`.
    pub fn convolve(self: *const Graph, cur: *llama.impl.llama_c.ggml_tensor, weight: ?*llama.impl.llama_c.ggml_tensor, dynamic_: ?*llama.impl.llama_c.ggml_tensor, state: *llama.impl.llama_c.ggml_tensor, history: *llama.impl.llama_c.ggml_tensor, inp: *const llama.graph.InpRs, offset: i64) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const n_conv: i64 = b.hparams.n_shortconv_l_cache;
        const n_channels = cur.ne[0];
        const n_seq_tokens: i64 = b.ubatch.n_seq_tokens;
        const n_seqs: i64 = b.ubatch.n_seqs;
        const n_tokens = b.n_tokens;
        const offset_u: usize = @intCast(offset);

        // The taps input first and the result right after the state store,
        // so the conv ops are consecutive and backends can fuse them.
        if (dynamic_) |dyn| {
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, dyn);
        }

        const past = llama.impl.llama_c.ggml_view_3d(ctx, history, n_conv - 1, n_channels, n_seqs, history.nb[1], history.nb[2], offset_u * history.nb[1]);

        var x: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_transpose(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, cur, n_channels, n_seq_tokens, n_seqs));
        x = llama.impl.llama_c.ggml_concat(ctx, past, x, 0);

        b.buildConvStateStore(inp, state, x, n_conv - 1, offset_u * @as(usize, @intCast(n_conv - 1)) * llama.impl.llama_c.ggml_element_size(state));

        var out: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_ssm_conv(ctx, x, weight);
        out = llama.impl.llama_c.ggml_reshape_2d(ctx, out, n_channels, n_tokens);

        if (dynamic_) |dyn| {
            const n_heads = @divTrunc(dyn.ne[0], n_conv);

            const dynamic: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, dyn, n_conv, n_heads, n_tokens);

            var lag: i64 = 0;
            while (lag < n_conv) : (lag += 1) {
                const tap = llama.impl.llama_c.ggml_view_3d(ctx, dynamic, 1, n_heads, n_tokens, dynamic.nb[1], dynamic.nb[2], @as(usize, @intCast(lag)) * dynamic.nb[0]);
                var window: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, x, n_seq_tokens, n_channels, n_seqs, x.nb[1], x.nb[2], @as(usize, @intCast(n_conv - 1 - lag)) * x.nb[0]);

                window = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_transpose(ctx, window));
                window = llama.impl.llama_c.ggml_reshape_3d(ctx, window, @divTrunc(n_channels, n_heads), n_heads, n_tokens);

                const term = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_mul(ctx, window, tap), n_channels, n_tokens);

                out = llama.impl.llama_c.ggml_add(ctx, out, term);
            }
        }

        const k: i64 = if (dynamic_ != null) 2 else 1;
        out = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_add(ctx, cur, out), 1.0 / stdlib.libm.sqrtfInt(k * n_conv + 1));
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, out);

        return out;
    }

    /// Ports `llama_model_inkling2::graph`'s `control`
    /// (models/inkling2.cpp:263 @1579b0254): a cross-pass message mixed into
    /// a looped layer input, `(1 - forget)*cur + gain*message`, both gated
    /// on `cur` and `message`.
    ///
    /// Return: the controlled input, `[n_embd, n_tokens]`.
    pub fn control(self: *const Graph, cur: *llama.impl.llama_c.ggml_tensor, message: *llama.impl.llama_c.ggml_tensor, loop: *const LoopLayer, ctrl: usize) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const n_embd = b.n_embd;
        const n_tokens = b.n_tokens;

        // cur and message as two rows of one rms_norm, then side by side:
        // [norm(cur); norm(message)].
        var gate: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens), llama.impl.llama_c.ggml_reshape_3d(ctx, message, n_embd, 1, n_tokens), 1);
        gate = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, gate, 1e-6), 2 * n_embd, n_tokens);
        gate = b.buildLoraMm(loop.ctrl_down[ctrl].?, gate);

        const gain = llama.impl.llama_c.ggml_tanh(ctx, b.buildLoraMm(loop.ctrl_gain[ctrl].?, gate));
        const forget = llama.impl.llama_c.ggml_tanh(ctx, b.buildLoraMm(loop.ctrl_forget[ctrl].?, gate));

        return llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_sub(ctx, cur, llama.impl.llama_c.ggml_mul(ctx, forget, cur)), llama.impl.llama_c.ggml_mul(ctx, gain, message));
    }

    /// Ports `llama_model_inkling2::graph`'s `build_inputs`
    /// (models/inkling2.cpp:275 @1579b0254): the inputs and the token
    /// embeddings.
    ///
    /// Return: the embeddings, `[n_embd, n_tokens]`.
    pub fn buildInputs(self: *Graph) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;

        const inp = b.buildInpMemHybridIswaRel(hp.n_relative_extent, hp.n_swa);
        self.inp = inp;
        self.recr = inp.getRecr();

        const inp_pos = b.buildInpPos();
        self.inp_out_ids = b.buildInpOutIds();

        var cur = b.buildInpEmbd(self.model.tok_embd.?);

        // Raw embeddings input (encoded image embeddings) is not normalized.
        if (b.ubatch.token != null) {
            cur = b.buildNorm(cur, self.model.tok_norm, null, .rms, -1);
        }

        // The log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)),
        // which multiply q and r of the full-attention layers.
        var tau: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale_bias(ctx, llama.impl.llama_c.ggml_cast(ctx, inp_pos, llama.impl.llama_c.GGML_TYPE_F32), 1.0, 1.0);
        tau = llama.impl.llama_c.ggml_log(ctx, llama.impl.llama_c.ggml_clamp(ctx, llama.impl.llama_c.ggml_scale(ctx, tau, 1.0 / @as(f32, @floatFromInt(hp.n_log_scale_floor))), 1.0, std.math.inf(f32)));
        tau = llama.impl.llama_c.ggml_reshape_3d(ctx, llama.impl.llama_c.ggml_scale_bias(ctx, tau, hp.f_log_scale_alpha, 1.0), 1, 1, b.n_tokens);
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, tau);
        self.tau = tau;

        return cur;
    }

    /// Ports `llama_model_inkling2::graph`'s `build_layer`
    /// (models/inkling2.cpp:298 @1579b0254): cache slot `il` of physical
    /// layer `ip`.
    ///
    /// Parameters:
    /// - `il`: the cache slot.
    /// - `ip`: the physical layer, which decides where a block starts.
    /// - `cur_`: the layer input, `[n_embd, n_tokens]`.
    /// - `blocks`: the block outputs so far; a starting block is appended.
    /// - `messages`: `[loop_ctrl_count, n_embd, n_tokens]`, mixed into the
    ///   inputs, or null; null exactly when `loop` is.
    /// - `loop`: the looped layer's controllers, or null.
    ///
    /// Return: the layer output, `[n_embd, n_tokens]`.
    pub fn buildLayer(self: *Graph, il: c_int, ip: c_int, cur_: *llama.impl.llama_c.ggml_tensor, blocks: *std.ArrayList(*llama.impl.llama_c.ggml_tensor), messages: ?*llama.impl.llama_c.ggml_tensor, loop: ?*const LoopLayer) *llama.impl.llama_c.ggml_tensor {
        llama.impl.assert((messages == null) == (loop == null), src, 300, "!messages == !loop");

        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const ilu: u32 = @intCast(il);
        const layer = &self.model.layers[ilu];
        const n_embd = b.n_embd;
        const n_tokens = b.n_tokens;
        const recr = self.recr.?;
        var cur = cur_;

        const is_swa = hp.isSwa(ilu);
        const n_head: i64 = hp.nHead(ilu);
        const n_head_kv: i64 = hp.nHeadKv(ilu);
        const n_embd_head: i64 = hp.nEmbdHeadK(ilu);
        const n_embd_k_gqa = n_embd_head * n_head_kv;

        const state: *llama.impl.llama_c.ggml_tensor = recr.mctx.getRL(il);
        var history: *llama.impl.llama_c.ggml_tensor = b.buildRs(recr, state, @intCast(hp.nEmbdR()), @intCast(b.ubatch.n_seqs), null);
        history = llama.impl.llama_c.ggml_reshape_3d(ctx, history, hp.n_shortconv_l_cache - 1, hp.n_sconv_channels, b.ubatch.n_seqs);

        const inpSA = cur;

        // The attention inputs: SWA layers mix one, full-attention layers
        // one each for Q, K and V.
        var inputs = [3]*llama.impl.llama_c.ggml_tensor{ cur, cur, cur };
        if (layer.attn_res_query) |q| {
            const mixed = self.mix(blocks.items, cur, q);
            for (0..3) |j| {
                const off: usize = if (is_swa) 0 else j;
                inputs[j] = llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, mixed, 1, n_embd, n_tokens, mixed.nb[1], mixed.nb[2], off * mixed.nb[0])), n_embd, n_tokens);
            }
        }

        if (messages) |msgs| {
            // The messages make the Q, K and V inputs of a SWA layer differ.
            for (0..3) |j| {
                inputs[j] = self.control(inputs[j], messageOf(b, msgs, loop_ctrl_q + j), loop.?, loop_ctrl_q + j);
            }
        }

        if (is_swa and messages != null) {
            for (0..3) |j| {
                inputs[j] = b.buildNorm(inputs[j], layer.attn_norm, null, .rms, il);
            }
        } else if (is_swa) {
            inputs[0] = b.buildNorm(inputs[0], layer.attn_norm, null, .rms, il);
            inputs[1] = inputs[0];
            inputs[2] = inputs[0];
        } else {
            inputs[0] = b.buildNorm(inputs[0], layer.attn_q_inp_norm, null, .rms, il);
            inputs[1] = b.buildNorm(inputs[1], layer.attn_k_inp_norm, null, .rms, il);
            inputs[2] = b.buildNorm(inputs[2], layer.attn_v_inp_norm, null, .rms, il);
        }

        // Self-attention.
        {
            var Qcur = b.buildLoraMm(layer.wq.?, inputs[0]);
            const k_in = b.buildLoraMm(layer.wk.?, inputs[1]);
            const k_dyn: ?*llama.impl.llama_c.ggml_tensor = if (is_swa) null else b.buildLoraMm(layer.attn_k_conv_proj.?, inputs[1]);
            var Kcur = self.convolve(k_in, layer.attn_k_conv, k_dyn, state, history, recr, 0);
            const v_in = b.buildLoraMm(layer.wv.?, inputs[2]);
            const v_dyn: ?*llama.impl.llama_c.ggml_tensor = if (is_swa) null else b.buildLoraMm(layer.attn_v_conv_proj.?, inputs[2]);
            var Vcur = self.convolve(v_in, layer.attn_v_conv, v_dyn, state, history, recr, n_embd_k_gqa);
            var Rcur = b.buildLoraMm(layer.attn_rel.?, inputs[0]);

            Qcur = self.clip(llama.impl.llama_c.ggml_reshape_3d(ctx, Qcur, n_embd_head, n_head, n_tokens), layer.attn_q_clip, hp.f_qk_clip);
            Kcur = self.clip(llama.impl.llama_c.ggml_reshape_3d(ctx, Kcur, n_embd_head, n_head_kv, n_tokens), null, hp.f_qk_clip);
            Vcur = llama.impl.llama_c.ggml_rms_norm(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, n_embd_head, n_head_kv, n_tokens), hp.f_norm_rms_eps);
            Rcur = self.clip(llama.impl.llama_c.ggml_reshape_3d(ctx, Rcur, hp.n_relative, n_head, n_tokens), layer.attn_rel_clip, hp.f_relative_clip);

            if (!is_swa) {
                Qcur = llama.impl.llama_c.ggml_mul(ctx, Qcur, self.tau);
                Rcur = llama.impl.llama_c.ggml_mul(ctx, Rcur, self.tau);
            }

            b.cb(Qcur, "Qcur", il);
            b.cb(Kcur, "Kcur", il);
            b.cb(Vcur, "Vcur", il);
            b.cb(Rcur, "Rcur", il);

            const sink_logits = b.buildLoraMm(layer.attn_sink_proj.?, inputs[0]);

            var bias: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, llama.impl.llama_c.ggml_pad(ctx, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);

            // The sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t)))
            // = exp(s)/(exp(t) + sum(exp(s))), with a zero sink.
            bias = llama.impl.llama_c.ggml_sub(ctx, bias, llama.impl.llama_c.ggml_reshape_3d(ctx, sink_logits, 1, n_head, n_tokens));

            // One zero tensor per head count for the whole graph.
            const sinks = self.zeroSinks(n_head);

            cur = b.buildAttnIswaRel(self.inp.?, null, null, Qcur, Kcur, Vcur, bias, sinks, 1.0 / stdlib.libm.sqrtfInt(n_embd_head), il);

            cur = llama.impl.llama_c.ggml_mul(ctx, cur, llama.impl.llama_c.ggml_sigmoid(ctx, b.buildLoraMm(layer.wqkv_gate.?, inputs[0])));
            cur = self.convolve(b.buildLoraMm(layer.wo.?, cur), layer.attn_post_conv, null, state, history, recr, 2 * n_embd_k_gqa);
            b.cb(cur, "attn_out", il);
        }

        // The first layer of each block starts a new residual stream, the
        // earlier one joins the mixed blocks.
        if (@mod(ip, @as(c_int, @intCast(hp.attn_res_block_size))) == 0) {
            blocks.append(std.heap.c_allocator, inpSA) catch oom();
        } else {
            cur = llama.impl.llama_c.ggml_add(ctx, inpSA, cur);
            // right after the conv, so backends can fuse the add into it
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, cur);
        }

        const ffn_inp = cur;
        b.cb(ffn_inp, "ffn_inp", il);

        // MoE.
        cur = llama.impl.llama_c.ggml_reshape_2d(ctx, self.mix(blocks.items, cur, layer.ffn_res_query.?), n_embd, n_tokens);
        if (messages) |msgs| {
            cur = self.control(cur, messageOf(b, msgs, loop_ctrl_ffn), loop.?, loop_ctrl_ffn);
        }
        cur = b.buildNorm(cur, layer.ffn_norm, null, .rms, il);

        cur = b.buildMoeFfn(cur, .{
            .gate_inp = layer.ffn_gate_inp,
            .up_exps = null,
            .gate_exps = null,
            .down_exps = layer.ffn_down_exps.?,
            .exp_probs_b = layer.ffn_exp_probs_b,
            .n_expert = hp.n_expert,
            .n_expert_used = hp.nExpertUsed(ilu),
            .type_op = .situ,
            .norm_w = true,
            .w_scale = hp.expert_weights_scale,
            .gating_op = .sigmoid,
            .gate_up_exps = layer.ffn_gate_up_exps,
        }, il);

        cur = self.convolve(cur, layer.ffn_post_conv, null, state, history, recr, 2 * n_embd_k_gqa + n_embd);
        b.cb(cur, "ffn_out", il);

        cur = llama.impl.llama_c.ggml_add(ctx, ffn_inp, cur);
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, cur);
        b.cb(cur, "l_out", il);

        return cur;
    }

    /// The `message` lambda of `build_layer`: the message of controller
    /// `ctrl`, `[n_embd, n_tokens]`.
    fn messageOf(b: *const llama.graph.Builder, messages: *llama.impl.llama_c.ggml_tensor, ctrl: usize) *llama.impl.llama_c.ggml_tensor {
        const ctx = b.ctx0;
        return llama.impl.llama_c.ggml_reshape_2d(ctx, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, messages, 1, b.n_embd, b.n_tokens, messages.nb[1], messages.nb[2], ctrl * messages.nb[0])), b.n_embd, b.n_tokens);
    }

    /// The `zero_sinks[n_head]` lookup of `build_layer`: one zero tensor per
    /// head count, made on first use.
    fn zeroSinks(self: *Graph, n_head: i64) *llama.impl.llama_c.ggml_tensor {
        for (self.zero_sinks.items) |e| {
            if (e.n_head == n_head) return e.val;
        }
        const ctx = self.b.ctx0;
        const zero: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_head), 0.0);
        self.zero_sinks.append(std.heap.c_allocator, .{ .n_head = n_head, .val = zero }) catch oom();
        return zero;
    }

    /// Ports `llama_model_inkling2::graph`'s `build_output`
    /// (models/inkling2.cpp:440 @1579b0254): the final depth mix, the norm,
    /// the head and the unpadded logits.
    ///
    /// Return: nothing; the outputs are in the builder's result.
    pub fn buildOutput(self: *Graph, cur_: *llama.impl.llama_c.ggml_tensor, blocks: []const *llama.impl.llama_c.ggml_tensor) void {
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const model = self.model;

        var cur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, self.mix(blocks, cur_, model.output_res_query.?), b.n_embd, b.n_tokens);
        cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);

        // DSpark target features: the last one is the final norm output of
        // every token.
        b.res.t_layer_inp[@intCast(b.n_layer)] = cur;

        if (self.inp_out_ids) |ids| {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, ids);
        }

        b.cb(cur, "result_norm", -1);
        b.res.t_embd = cur;

        // lm_head
        cur = b.buildLoraMm(model.output.?, cur);

        if (hp.f_final_logit_softcapping != 0.0) {
            const cap = hp.f_final_logit_softcapping;

            cur = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_tanh(ctx, llama.impl.llama_c.ggml_scale(ctx, cur, 1.0 / cap)), cap);
        }

        // Drop the padded vocabulary.
        cur = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, cur, hp.n_vocab_unpadded, cur.ne[1], cur.nb[1], 0));

        b.cb(cur, "result_output", -1);
        b.res.t_logits = cur;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
