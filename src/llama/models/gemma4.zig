//! Gemma 4: Gemma 3's sandwich of RMS norms with per-layer head sizes for
//! the sliding-window and global layers, proportional RoPE on the global
//! ones, an RMS-normed V that falls back to K when the file has no V
//! projection, Gemma 3n's per-layer token embeddings, an optional mixture of
//! experts beside the dense feed-forward, a per-layer output scale, and the
//! last layers reading the KV cache of earlier ones.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/gemma4.cpp` at v1.1.0 (`171527522`):
//! `llama_model_gemma4`'s `load_arch_hparams`, `load_arch_tensors` and
//! `build_arch_graph`, its `graph` and the graph's helpers,
//! `llm_graph_input_gemma4_prune` and `llm_graph_input_gemma4_ple`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `llama_model_gemma4`'s `load_arch_hparams` (models/gemma4.cpp:4 @171527522).
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.swa_type = @backingInt(llama.hparams.SwaType.standard);
    _ = try meta.getArr(u32, .attention_sliding_window_pattern, &hp.is_swa_impl, true, exc);

    var n_kv_shared_layers: u32 = 0;
    if (try meta.getKey(u32, .attention_shared_kv_layers, false, exc)) |v| n_kv_shared_layers = v;

    // `uint32_t - int32_t` is unsigned in the C++, then narrowed.
    hp.n_layer_kv_from_start = @bitCast(hp.n_layer_all -% n_kv_shared_layers);
    hp.f_attention_scale = 1.0; // Gemma4 uses self.scaling = 1.0 (no pre-attn scaling)

    // Shared layers read the KV of the last layer with its own KV and the
    // same SWA type.
    llama.impl.assert(hp.n_layer_kv_from_start >= 2, "models/gemma4.cpp", 15, "hparams.n_layer_kv_from_start >= 2");
    {
        var il: u32 = @bitCast(hp.n_layer_kv_from_start);
        while (il < hp.n_layer_all) : (il += 1) {
            hp.kv_source_impl[il] = @bitCast(hp.n_layer_kv_from_start -% @as(i32, if (hp.isSwa(il)) 2 else 1));
        }
    }

    if (try meta.getKey(f32, .rope_freq_base_swa, false, exc)) |v| hp.rope_freq_base_train_swa = v;
    _ = try meta.getKeyOrArr(u32, .expert_feed_forward_length, &hp.n_ff_exp_arr, hp.n_layer_all, false, exc);
    hp.n_swa = (try meta.getKey(u32, .attention_sliding_window, true, exc)).?;
    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;
    hp.n_embd_per_layer = (try meta.getKey(u32, .embedding_length_per_layer, true, exc)).?;
    hp.n_embd_head_k_swa = (try meta.getKey(u32, .attention_key_length_swa, true, exc)).?;
    hp.n_embd_head_v_swa = (try meta.getKey(u32, .attention_value_length_swa, true, exc)).?;
    if (try meta.getKey(f32, .final_logit_softcapping, false, exc)) |v| hp.f_final_logit_softcapping = v;

    // With causal attention off, only the SWA layers attend bidirectionally
    // and the dense layers stay causal (HF's `use_bidirectional_attention ==
    // "vision"`); E2B and E4B are always causal, bypassing this.
    hp.non_causal_type = 1; // LLAMA_NON_CAUSAL_TYPE_SWA_ONLY

    self.type = switch (hp.nLayer()) {
        30 => .@"26b_a4b",
        35 => .e2b,
        42 => .e4b,
        60 => .@"31b",
        else => .unknown,
    };
}

/// Ports `llama_model_gemma4`'s `load_arch_tensors` (models/gemma4.cpp:43 @171527522).
pub fn loadArchTensors(self: *llama.model.Model, _: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;
    const nr = llama.loader.tensor_not_required;

    const n_embd_per_layer: i64 = hp.n_embd_per_layer;
    const n_ff_exp: i64 = hp.nFfExp(0);

    if (l.n_embd_head_k != l.n_embd_head_v) {
        return exc.throw(.runtime_error, "Gemma 4 requires n_embd_head_k == n_embd_head_v", .{});
    }
    if (hp.n_embd_head_k_swa != hp.n_embd_head_v_swa) {
        return exc.throw(.runtime_error, "Gemma 4 requires n_embd_head_k_swa == n_embd_head_v_swa", .{});
    }

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);

    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, nr, exc);
    // Without an output, the input token embedding is used.
    if (self.output == null) {
        self.output = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, llama.loader.tensor_duplicated, exc);
    }

    if (n_embd_per_layer > 0) {
        self.per_layer_tok_embd = try self.createTensor(.{ .tensor = .per_layer_token_embd, .suffix = "weight" }, &.{ n_embd_per_layer * l.n_layer, l.n_vocab }, llama.loader.tensor_read_lazy, exc);
        self.per_layer_model_proj = try self.createTensor(.{ .tensor = .per_layer_model_proj, .suffix = "weight", .bid = 0 }, &.{ l.n_embd, n_embd_per_layer * l.n_layer }, 0, exc);
        self.per_layer_proj_norm = try self.createTensor(.{ .tensor = .per_layer_proj_norm, .suffix = "weight", .bid = 0 }, &.{n_embd_per_layer}, 0, exc);
    }

    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);

    var rope_freqs_flag: u32 = 0;

    var i: i32 = 0;
    while (i < l.n_layer) : (i += 1) {
        const layer = &self.layers[@intCast(i)];
        const iu: u32 = @intCast(i);
        const n_head: i64 = hp.nHead(iu);
        const n_embd_head: i64 = hp.nEmbdHeadK(iu);
        const n_embd_k: i64 = hp.nEmbdKGqa(iu);
        const n_embd_v: i64 = hp.nEmbdVGqa(iu);
        const kv_flags: u32 = if (hp.hasKv(iu)) 0 else nr;

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        // use_alternative_attention: v_proj is optional, and k_proj is used
        // in its absence.
        layer.wqkv = try self.createTensor(.{ .tensor = .attn_qkv, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_embd_head * n_head + n_embd_k + n_embd_v }, nr | llama.loader.tensor_skip_if_virtual, exc);
        if (layer.wqkv == null) {
            layer.wq = try self.createTensor(.{ .tensor = .attn_q, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_embd_head * n_head }, 0, exc);
            layer.wk = try self.createTensor(.{ .tensor = .attn_k, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_embd_k }, kv_flags, exc);
            layer.wv = try self.createTensor(.{ .tensor = .attn_v, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_embd_v }, nr, exc);
        }
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ n_embd_head * n_head, l.n_embd }, 0, exc);

        layer.attn_q_norm = try self.createTensor(.{ .tensor = .attn_q_norm, .suffix = "weight", .bid = i }, &.{n_embd_head}, 0, exc);
        layer.attn_k_norm = try self.createTensor(.{ .tensor = .attn_k_norm, .suffix = "weight", .bid = i }, &.{n_embd_head}, kv_flags, exc);
        layer.attn_post_norm = try self.createTensor(.{ .tensor = .attn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        layer.out_scale = try self.createTensor(.{ .tensor = .layer_out_scale, .suffix = "weight", .bid = i }, &.{1}, nr, exc);

        if (!hp.isSwa(iu)) {
            // Full-attention layers use rope_freqs for proportional RoPE.
            layer.rope_freqs = try self.createTensor(.{ .tensor = .rope_freqs, .suffix = "weight", .bid = i }, &.{@divTrunc(n_embd_head, 2)}, rope_freqs_flag, exc);
            rope_freqs_flag = llama.loader.tensor_duplicated;
        }

        // use_double_wide_mlp
        const n_ff_cur: i64 = hp.nFf(iu);

        // Expert layers use the normal FFN as the shared expert, as the
        // Python code does.
        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_cur }, 0, exc);
        layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_cur }, 0, exc);
        layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ n_ff_cur, l.n_embd }, 0, exc);
        layer.ffn_post_norm = try self.createTensor(.{ .tensor = .ffn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

        // The MoE router.
        layer.ffn_gate_inp = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_expert }, nr, exc);
        const has_expert = layer.ffn_gate_inp != null;

        // Norms.
        if (has_expert) {
            layer.ffn_gate_inp_s = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "scale", .bid = i }, &.{l.n_embd}, 0, exc);

            layer.ffn_pre_norm_2 = try self.createTensor(.{ .tensor = .ffn_pre_norm_2, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
            layer.ffn_post_norm_1 = try self.createTensor(.{ .tensor = .ffn_post_norm_1, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
            layer.ffn_post_norm_2 = try self.createTensor(.{ .tensor = .ffn_post_norm_2, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);

            // The MoE FFN.
            layer.ffn_gate_up_exps = try self.createTensor(.{ .tensor = .ffn_gate_up_exps, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_exp * 2, l.n_expert }, nr, exc);

            if (layer.ffn_gate_up_exps == null) {
                layer.ffn_gate_exps = try self.createTensor(.{ .tensor = .ffn_gate_exps, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_exp, l.n_expert }, 0, exc);
                layer.ffn_up_exps = try self.createTensor(.{ .tensor = .ffn_up_exps, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_exp, l.n_expert }, 0, exc);
            }

            layer.ffn_down_exps = try self.createTensor(.{ .tensor = .ffn_down_exps, .suffix = "weight", .bid = i }, &.{ n_ff_exp, l.n_embd, l.n_expert }, 0, exc);

            // The per-expert scale is loaded as down_exps_s by the shared
            // pass after this one.
        }

        // Per-layer embeddings.
        if (n_embd_per_layer > 0) {
            layer.per_layer_inp_gate = try self.createTensor(.{ .tensor = .per_layer_inp_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_embd_per_layer }, 0, exc);
            layer.per_layer_proj = try self.createTensor(.{ .tensor = .per_layer_proj, .suffix = "weight", .bid = i }, &.{ n_embd_per_layer, l.n_embd }, 0, exc);
            layer.per_layer_post_norm = try self.createTensor(.{ .tensor = .per_layer_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, 0, exc);
        }
    }
}

/// Ports `llama_model_gemma4`'s `build_arch_graph` (models/gemma4.cpp:150 @171527522).
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    const g: Graph = .{ .model = model, .b = b, .n_embd_per_layer = b.hparams.n_embd_per_layer };
    g.build();
}

/// Ports `gemma4_view_2d_slice` (models/gemma4.cpp:155 @171527522): the 2D
/// slice of a 3D tensor at `idx` along its third dimension.
fn view2dSlice(ctx: *llama.impl.llama_c.ggml_context, x: *llama.impl.llama_c.ggml_tensor, idx: c_int) *llama.impl.llama_c.ggml_tensor {
    llama.impl.assert(idx < @as(c_int, @intCast(x.ne[2])), "models/gemma4.cpp", 156, "idx < (int) x->ne[2]");
    return llama.impl.llama_c.ggml_view_2d(ctx, x, x.ne[0], x.ne[1], x.nb[1], @as(usize, @intCast(idx)) * x.nb[2]);
}

/// Ports `llm_graph_input_gemma4_ple` (models/gemma4.cpp:512 @171527522):
/// the per-layer embeddings' token ids, which also prefetch the rows they
/// select when the per-layer table may be prefetched.
const InpPle = struct {
    /// I32 `[n_tokens]`, or null on the multimodal path.
    tokens: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[1]`, the padding token's id on the multimodal path, or null.
    token0: ?*llama.impl.llama_c.ggml_tensor = null,

    model: *const llama.model.Model,

    /// Ports `llm_graph_input_gemma4_ple`'s `set_input`
    /// (models/gemma4.cpp:516 @171527522).
    pub fn setInput(self: *InpPle, ubatch_: ?*const llama.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const ple = self.model.per_layer_tok_embd.?;

        const prefetch = self.model.canPrefetch(ple);

        if (ubatch.token != null) {
            if (prefetch) {
                llama.impl.prefetchRows(ple, ubatch.token, ubatch.n_tokens);
            }
            llama.impl.llama_c.ggml_backend_tensor_set(self.tokens, ubatch.token, 0, ubatch.n_tokens * llama.impl.llama_c.ggml_element_size(self.tokens));
        } else {
            const padding: i32 = 0;
            if (prefetch) {
                // [TAG_GEMMA4_IMG_PADDING]
                llama.impl.prefetchRows(ple, @ptrCast(&padding), 1);
            }
            llama.impl.llama_c.ggml_backend_tensor_set(self.token0, &padding, 0, llama.impl.llama_c.ggml_element_size(self.token0));
        }
    }

    /// Ports `llm_graph_input_gemma4_ple`'s `can_reuse`
    /// (models/gemma4.cpp:536 @171527522).
    pub fn canReuse(self: *InpPle, params: *const llama.graph.Params) bool {
        if (params.ubatch.token != null) {
            const t = self.tokens orelse return false;
            return t.ne[0] == params.ubatch.n_tokens;
        }
        return self.tokens == null;
    }
};

fn oom() noreturn {
    llama.impl.abort("models/gemma4.cpp", 0, "out of memory");
}

/// Ports `llm_graph_input_gemma4_prune` (models/gemma4.cpp:160 @171527522):
/// the rows the KV-shared layers keep, per mask slice the slice's output
/// tokens padded to the most outputs any slice has, and the masks of just
/// those rows, gathered on the host from the full masks.
const InpPrune = struct {
    n_slices: i64,
    n_slice_tokens: i64,
    n_slice_outputs: i64,

    /// The full masks the rows are gathered from, filled by the attention
    /// input before this one.
    full_mask: ?*llama.impl.llama_c.ggml_tensor = null,
    full_mask_swa: ?*llama.impl.llama_c.ggml_tensor = null,
    /// `[n_kv, n_slice_outputs, 1, n_slices]`.
    out_mask: ?*llama.impl.llama_c.ggml_tensor = null,
    out_mask_swa: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_slices * n_slice_outputs]`, the rows taken.
    inp_prune_ids: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_outputs]`, the taken rows that are real outputs.
    inp_prune_keep: ?*llama.impl.llama_c.ggml_tensor = null,

    /// Ports `llm_graph_input_gemma4_prune`'s `set_input`
    /// (models/gemma4.cpp:607 @171527522).
    pub fn setInput(self: *InpPrune, ubatch_: ?*const llama.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const n_slices: usize = @intCast(self.n_slices);
        const n_slice_tokens: i32 = @intCast(self.n_slice_tokens);
        const n_slice_outputs: i32 = @intCast(self.n_slice_outputs);

        var take: std.ArrayList(i32) = .empty;
        defer take.deinit(std.heap.c_allocator);
        var keep: std.ArrayList(i32) = .empty;
        defer keep.deinit(std.heap.c_allocator);

        var s: i32 = 0;
        while (s < n_slices) : (s += 1) {
            const first = take.items.len;
            var t: i32 = 0;
            while (t < n_slice_tokens) : (t += 1) {
                const i = s * n_slice_tokens + t;
                if (ubatch.output[@intCast(i)] != 0) {
                    take.append(std.heap.c_allocator, i) catch oom();
                }
            }
            const n_ids: i32 = @intCast(take.items.len - first);

            var j: i32 = 0;
            while (j < n_ids) : (j += 1) {
                keep.append(std.heap.c_allocator, s * n_slice_outputs + j) catch oom();
            }

            const dummy: i32 = if (n_ids == 0) s * n_slice_tokens else take.items[take.items.len - 1];
            take.appendNTimes(std.heap.c_allocator, dummy, @intCast(n_slice_outputs - n_ids)) catch oom();
        }

        const prune_ids = self.inp_prune_ids.?;
        llama.impl.assert(take.items.len == @as(usize, @intCast(prune_ids.ne[0])), "models/gemma4.cpp", 632, "take.size() == size_t(inp_prune_ids->ne[0])");
        if (take.items.len != 0) {
            llama.impl.llama_c.ggml_backend_tensor_set(prune_ids, take.items.ptr, 0, take.items.len * @sizeOf(i32));
        }

        copyMask(take.items, self.full_mask.?, self.out_mask.?);
        copyMask(take.items, self.full_mask_swa.?, self.out_mask_swa.?);

        if (keep.items.len != 0) {
            llama.impl.llama_c.ggml_backend_tensor_set(self.inp_prune_keep, keep.items.ptr, 0, keep.items.len * @sizeOf(i32));
        }
    }

    /// The `copy_mask` lambda of `set_input`: the rows `take` of `full`
    /// into `out`.
    fn copyMask(take: []const i32, full: *const llama.impl.llama_c.ggml_tensor, out: *llama.impl.llama_c.ggml_tensor) void {
        if (take.len == 0 or out.buffer == null) {
            return;
        }

        llama.impl.assert(full.buffer != null and llama.impl.llama_c.ggml_backend_buffer_is_host(full.buffer), "models/gemma4.cpp", 643, "full->buffer && ggml_backend_buffer_is_host(full->buffer)");
        const row_bytes: usize = @as(usize, @intCast(full.ne[0])) * llama.impl.llama_c.ggml_element_size(full);
        const src: [*]const u8 = @ptrCast(full.data.?);
        const packed_ = std.heap.c_allocator.alloc(u8, take.len * row_bytes) catch oom();
        defer std.heap.c_allocator.free(packed_);

        for (take, 0..) |row, j| {
            @memcpy(packed_[j * row_bytes ..][0..row_bytes], src[@as(usize, @intCast(row)) * row_bytes ..][0..row_bytes]);
        }

        llama.impl.llama_c.ggml_backend_tensor_set(out, packed_.ptr, 0, packed_.len);
    }

    /// Ports `llm_graph_input_gemma4_prune`'s `can_reuse`
    /// (models/gemma4.cpp:667 @171527522).
    pub fn canReuse(self: *InpPrune, params: *const llama.graph.Params) bool {
        const ubatch = &params.ubatch;

        if (@as(i64, ubatch.n_tokens) != self.n_slices * self.n_slice_tokens or ubatch.output == null) {
            return false;
        }

        return maxOutputsPerSlice(ubatch, self.n_slices, self.n_slice_tokens) == self.n_slice_outputs;
    }

    /// Ports `llm_graph_input_gemma4_prune`'s `max_outputs_per_slice`
    /// (models/gemma4.cpp:677 @171527522).
    ///
    /// Parameters:
    /// - `ubatch`: the ubatch whose output flags are counted.
    /// - `n_slices`, `n_slice_tokens`: the mask's slices and tokens per slice.
    ///
    /// Return: the most output tokens any slice holds.
    pub fn maxOutputsPerSlice(ubatch: *const llama.batch.Ubatch, n_slices: i64, n_slice_tokens: i64) i64 {
        var res: i64 = 0;

        var s: i32 = 0;
        while (s < n_slices) : (s += 1) {
            var m: i64 = 0;
            var t: i32 = 0;
            while (t < n_slice_tokens) : (t += 1) {
                const i = s * @as(i32, @intCast(n_slice_tokens)) + t;
                if (ubatch.output[@intCast(i)] != 0) {
                    m += 1;
                }
            }
            res = @max(res, m);
        }
        return res;
    }
};

/// Ports `llama_model_gemma4`'s `graph` (src/models/models.h:995 @171527522).
const Graph = struct {
    model: *const llama.model.Model,
    b: *const llama.graph.Builder,
    n_embd_per_layer: i64,

    /// Ports the constructor of `llama_model_gemma4`'s `graph`
    /// (models/gemma4.cpp:183 @171527522).
    fn build(self: *const Graph) void {
        const model = self.model;
        const b = self.b;
        const ctx = b.ctx0;
        const hp = b.hparams;
        const cp = b.cparams;
        const n_tokens = b.n_tokens;

        // The PLE first, to guarantee it is done in the host buffer
        // (ref: https://github.com/ggml-org/llama.cpp/pull/30160).
        var inp_per_layer: ?*llama.impl.llama_c.ggml_tensor = null;
        if (model.per_layer_tok_embd != null) {
            const ipl = self.buildInpPerLayer();
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, ipl);
            inp_per_layer = ipl;
        }

        // Important: do not normalize weights for raw embeddings input (i.e.
        // encoded image embeddings): `build_inp_embd` scales the token rows only.
        var inpL: *llama.impl.llama_c.ggml_tensor = b.buildInpEmbdScaled(model.tok_embd.?, stdlib.libm.sqrtfInt(b.n_embd));
        b.cb(inpL, "inp_scaled", -1);

        // The positions.
        var inp_pos = b.buildInpPos();

        var inp_attn = b.buildAttnInpKvIswa();

        var inp_attn_prune = inp_attn.*;

        if (inp_per_layer) |ipl_| {
            // per_layer_input_scale (1/sqrt(2)) from project_per_layer_inputs
            // is folded into tok_embd_scale.
            const tok_embd_scale = stdlib.libm.sqrtfInt(self.n_embd_per_layer) / @sqrt(@as(f32, 2.0));

            var ipl: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, ipl_, tok_embd_scale);
            ipl = llama.impl.llama_c.ggml_reshape_3d(ctx, ipl, self.n_embd_per_layer, b.n_layer, ipl.ne[1]);

            // inp_per_layer has shape [n_embd_per_layer, n_tokens, n_layer].
            inp_per_layer = self.projectPerLayerInputs(inpL, ipl);
        }

        const needs_unmasked_nextn = cp.embeddings_nextn and !cp.embeddings_nextn_masked;

        // KV-shared layers do not write to the KV cache, so the non-output
        // token rows are pruned before the first KV-shared layer.
        var prune_shared = !needs_unmasked_nextn and
            hp.n_layer_kv_from_start > 0 and hp.n_layer_kv_from_start < b.n_layer and
            !cp.embeddings;
        {
            var jl: i64 = hp.n_layer_kv_from_start;
            while (prune_shared and jl <= b.n_layer) : (jl += 1) {
                const ju: usize = @intCast(jl);
                prune_shared = !(ju < cp.embeddings_layer_inp.len and cp.embeddings_layer_inp[ju]);
            }
        }

        var n_rows: i64 = n_tokens;

        var inp_prune_ids: ?*llama.impl.llama_c.ggml_tensor = null;
        var inp_prune_keep: ?*llama.impl.llama_c.ggml_tensor = null;
        const inp_out_ids: ?*llama.impl.llama_c.ggml_tensor = if (prune_shared) null else b.buildInpOutIds();

        var il: c_int = 0;
        while (il < b.n_layer) : (il += 1) {
            if (prune_shared and il == hp.n_layer_kv_from_start) {
                const full: *llama.impl.llama_c.ggml_tensor = inp_attn.self_attn_mask.raw.?;
                const full_swa: *llama.impl.llama_c.ggml_tensor = inp_attn.self_attn_mask_swa.raw.?;

                const n_slices = full.ne[3];
                const n_slice_tokens = full.ne[1];
                const n_slice_outputs = InpPrune.maxOutputsPerSlice(b.ubatch, n_slices, n_slice_tokens);

                n_rows = n_slices * n_slice_outputs;

                const prune_input = std.heap.c_allocator.create(InpPrune) catch oom();
                prune_input.* = .{ .n_slices = n_slices, .n_slice_tokens = n_slice_tokens, .n_slice_outputs = n_slice_outputs };
                prune_input.full_mask = full;
                prune_input.full_mask_swa = full_swa;
                prune_input.out_mask = llama.impl.llama_c.ggml_new_tensor_4d(ctx, full.type, full.ne[0], n_slice_outputs, 1, n_slices);
                prune_input.out_mask_swa = llama.impl.llama_c.ggml_new_tensor_4d(ctx, full_swa.type, full_swa.ne[0], n_slice_outputs, 1, n_slices);
                prune_input.inp_prune_ids = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, n_rows);
                prune_input.inp_prune_keep = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, b.n_outputs);

                llama.impl.llama_c.ggml_set_input(prune_input.out_mask);
                llama.impl.llama_c.ggml_set_input(prune_input.out_mask_swa);
                llama.impl.llama_c.ggml_set_input(prune_input.inp_prune_ids);
                llama.impl.llama_c.ggml_set_input(prune_input.inp_prune_keep);

                inp_prune_ids = prune_input.inp_prune_ids;
                inp_prune_keep = prune_input.inp_prune_keep;

                inpL = llama.impl.llama_c.ggml_get_rows(ctx, inpL, inp_prune_ids);
                inp_pos = llama.impl.llama_c.ggml_reshape_1d(ctx, llama.impl.llama_c.ggml_get_rows(ctx, llama.impl.llama_c.ggml_reshape_2d(ctx, inp_pos, 1, n_tokens), inp_prune_ids), n_rows);

                inp_attn_prune.self_attn_mask.raw = prune_input.out_mask;
                inp_attn_prune.self_attn_mask_swa.raw = prune_input.out_mask_swa;
                inp_attn = &inp_attn_prune;

                _ = b.res.addInput(InpPrune, prune_input);
            }

            const layer = &model.layers[@intCast(il)];
            const ilu: u32 = @intCast(il);
            const n_embd_head: i64 = hp.nEmbdHeadK(ilu);
            llama.impl.assert(n_embd_head == hp.nEmbdHeadV(ilu), "models/gemma4.cpp", 274, "n_embd_head == hparams.n_embd_head_v(il)");

            const n_head: i64 = hp.nHead(ilu);
            const n_head_kv: i64 = hp.nHeadKv(ilu);

            b.res.t_layer_inp[@intCast(il)] = inpL;

            // Norm.
            var cur = b.buildNorm(inpL, layer.attn_norm, null, .rms, il);
            b.cb(cur, "attn_norm", il);

            // The Q projection, shared by the KV and the non-KV layers, to
            // mirror Gemma4Attention in the PyTorch code.
            var qkv_fused: ?*llama.impl.llama_c.ggml_tensor = null;
            var Qcur: *llama.impl.llama_c.ggml_tensor = undefined;
            if (layer.wqkv) |wqkv| {
                const f = b.buildLoraMm(wqkv, cur, layer.wqkv_s);
                qkv_fused = f;
                b.cb(f, "wqkv", il);
                const q_dim = n_embd_head * n_head;
                Qcur = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, f, q_dim, n_rows, f.nb[1], 0));
            } else {
                Qcur = b.buildLoraMm(layer.wq.?, cur, layer.wq_s);
            }
            {
                b.cb(Qcur, "Qcur", il);

                Qcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Qcur, n_embd_head, n_head, n_rows);

                Qcur = b.buildNorm(Qcur, layer.attn_q_norm, null, .rms, il);
                b.cb(Qcur, "Qcur_normed", il);

                Qcur = b.buildRope(Qcur, inp_pos, il);
                b.cb(Qcur, "Qcur_pos", il);
            }

            // Self-attention.
            if (hp.hasKv(ilu)) {
                var Kcur: *llama.impl.llama_c.ggml_tensor = undefined;
                var Vcur: *llama.impl.llama_c.ggml_tensor = undefined;
                if (qkv_fused) |f| {
                    const q_dim = n_embd_head * n_head;
                    const k_dim = n_embd_head * n_head_kv;
                    const v_dim = n_embd_head * n_head_kv;
                    const esize = llama.impl.llama_c.ggml_element_size(f);
                    Kcur = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, f, k_dim, n_tokens, f.nb[1], @as(usize, @intCast(q_dim)) * esize));
                    Vcur = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_2d(ctx, f, v_dim, n_tokens, f.nb[1], @as(usize, @intCast(q_dim + k_dim)) * esize));
                } else {
                    Kcur = b.buildLoraMm(layer.wk.?, cur, layer.wk_s);
                    // Without a v_proj, Kcur is Vcur.
                    Vcur = if (layer.wv) |wv| b.buildLoraMm(wv, cur, layer.wv_s) else Kcur;
                }
                b.cb(Kcur, "Kcur", il);
                b.cb(Vcur, "Vcur", il);

                Kcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Kcur, n_embd_head, n_head_kv, n_tokens);
                Vcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, n_embd_head, n_head_kv, n_tokens);

                Kcur = b.buildNorm(Kcur, layer.attn_k_norm, null, .rms, il);
                Vcur = llama.impl.llama_c.ggml_rms_norm(ctx, Vcur, hp.f_norm_rms_eps);

                b.cb(Kcur, "Kcur_normed", il);
                b.cb(Vcur, "Vcur_normed", il);

                Kcur = b.buildRope(Kcur, inp_pos, il);

                b.cb(Kcur, "Kcur_pos", il);

                cur = b.buildAttn(inp_attn, layer.wo, null, layer.wo_s, Qcur, Kcur, Vcur, null, null, null, hp.f_attention_scale, il);
            } else {
                // Reuse the KV cache of earlier layers.
                cur = b.buildAttn(inp_attn, layer.wo, null, layer.wo_s, Qcur, null, null, null, null, null, hp.f_attention_scale, il);
            }

            // Keep all rows when extracting unmasked nextn embeddings: the
            // MTP target needs the hidden state for every token.
            if (!prune_shared and il == b.n_layer - 1 and b.cropBeforeNextn(inp_out_ids)) {
                cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
                inpL = llama.impl.llama_c.ggml_get_rows(ctx, inpL, inp_out_ids);
            }
            cur = b.buildNorm(cur, layer.attn_post_norm, null, .rms, il);
            b.cb(cur, "attn_post_norm", il);

            const attn_out: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, cur, inpL);
            b.cb(attn_out, "attn_out", il);

            // The feed-forward network.
            const is_moe_layer = layer.ffn_gate_inp != null;
            if (is_moe_layer) {
                // The MLP, as the shared expert.
                var cur_mlp = b.buildNorm(attn_out, layer.ffn_norm, null, .rms, il);
                b.cb(cur_mlp, "ffn_norm_1", il);

                cur_mlp = b.buildFfn(cur_mlp, layer.ffn_up, null, layer.ffn_up_s, layer.ffn_gate, null, layer.ffn_gate_s, layer.ffn_down, null, layer.ffn_down_s, null, .gelu, .par, il);
                cur_mlp = b.buildNorm(cur_mlp, layer.ffn_post_norm_1, null, .rms, il);
                b.cb(cur_mlp, "ffn_mlp", il);

                // The expert FFN.
                var cur_moe = b.buildNorm(attn_out, layer.ffn_pre_norm_2, null, .rms, il);
                b.cb(cur_moe, "ffn_norm_2", il);

                // Custom MoE logits: the router works on attn_out, not cur.
                var tmp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_rms_norm(ctx, attn_out, hp.f_norm_rms_eps);
                tmp = llama.impl.llama_c.ggml_scale(ctx, tmp, 1.0 / stdlib.libm.sqrtfInt(b.n_embd));
                tmp = llama.impl.llama_c.ggml_mul(ctx, tmp, layer.ffn_gate_inp_s);
                const logits = b.buildLoraMm(layer.ffn_gate_inp.?, tmp, null); // [n_expert, n_rows]
                b.cb(logits, "ffn_moe_logits", il);

                cur_moe = b.buildMoeFfn(cur_moe, .{
                    .gate_inp = null,
                    .up_exps = layer.ffn_up_exps,
                    .gate_exps = layer.ffn_gate_exps,
                    .down_exps = layer.ffn_down_exps.?,
                    .exp_probs_b = null, // not used by Gemma 4
                    .n_expert = b.n_expert,
                    .n_expert_used = b.n_expert_used,
                    .type_op = .gelu,
                    .norm_w = true,
                    .w_scale = 1.0,
                    .gating_op = .softmax,
                    .probs_in = logits,
                    .gate_up_exps = layer.ffn_gate_up_exps,
                }, il);
                cur_moe = b.buildNorm(cur_moe, layer.ffn_post_norm_2, null, .rms, il);
                b.cb(cur_moe, "ffn_moe", il);

                cur = llama.impl.llama_c.ggml_add(ctx, cur_mlp, cur_moe);
                b.cb(cur, "ffn_moe_combined", il);
            } else {
                cur = b.buildNorm(attn_out, layer.ffn_norm, null, .rms, il);
                b.cb(cur, "ffn_norm", il);

                cur = b.buildFfn(cur, layer.ffn_up, null, layer.ffn_up_s, layer.ffn_gate, null, layer.ffn_gate_s, layer.ffn_down, null, layer.ffn_down_s, null, .gelu, .par, il);
                b.cb(cur, "ffn_out", il);
            }
            cur = b.buildNorm(cur, layer.ffn_post_norm, null, .rms, -1);
            b.cb(cur, "ffn_post_norm", il);

            // The residual connection.
            cur = llama.impl.llama_c.ggml_add(ctx, cur, attn_out);

            // The per-layer embedding.
            if (inp_per_layer) |ipl| {
                const pe_in = cur;
                b.cb(cur, "pe_in", il);

                cur = b.buildLoraMm(layer.per_layer_inp_gate.?, cur, null); // [n_embd_per_layer, n_rows]
                cur = llama.impl.llama_c.ggml_gelu(ctx, cur);

                var inp_this_layer = view2dSlice(ctx, ipl, il); // [n_embd_per_layer, n_tokens]

                if (prune_shared and !hp.hasKv(ilu)) {
                    inp_this_layer = llama.impl.llama_c.ggml_get_rows(ctx, inp_this_layer, inp_prune_ids);
                } else if (il == b.n_layer - 1 and b.cropBeforeNextn(inp_out_ids)) {
                    inp_this_layer = llama.impl.llama_c.ggml_get_rows(ctx, inp_this_layer, inp_out_ids);
                }

                cur = llama.impl.llama_c.ggml_mul(ctx, cur, inp_this_layer);
                cur = b.buildLoraMm(layer.per_layer_proj.?, cur, null); // [n_embd, n_rows]
                cur = b.buildNorm(cur, layer.per_layer_post_norm, null, .rms, il);
                b.cb(cur, "per_layer_embd_out", il);

                // The residual connection.
                cur = llama.impl.llama_c.ggml_add(ctx, pe_in, cur);
            }

            // layer_scalar
            if (layer.out_scale) |s| {
                cur = llama.impl.llama_c.ggml_mul(ctx, cur, s);
                b.cb(cur, "out_scaled", il);
            }

            cur = b.buildCvec(cur, il);
            b.cb(cur, "l_out", il);

            // The next layer's input.
            inpL = cur;
        }
        var cur = inpL;
        if (prune_shared) {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_prune_keep);
        }

        cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);

        // Expose the post-output-norm hidden state (the LM head's input) so
        // MTP draft contexts can read it through
        // llama_get_embeddings_nextn_ith() as the recurrent h input. This
        // matches the reference (transformers/vLLM/SGLang), which feeds the
        // drafter the target's post-final-norm hidden state.
        b.cb(cur, "h_nextn", -1);
        b.res.t_h_nextn = cur;

        if (b.cropAfterNextn(inp_out_ids)) {
            cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
        }

        b.cb(cur, "result_norm", -1);
        b.res.t_embd = cur;

        // The LM head.
        cur = b.buildLoraMm(model.output.?, cur, model.output_s);

        if (hp.f_final_logit_softcapping != 0.0) {
            cur = llama.impl.llama_c.ggml_scale(ctx, cur, 1.0 / hp.f_final_logit_softcapping);
            cur = llama.impl.llama_c.ggml_tanh(ctx, cur);
            cur = llama.impl.llama_c.ggml_scale(ctx, cur, hp.f_final_logit_softcapping);
        }

        b.cb(cur, "result_output", -1);
        b.res.t_logits = cur;
    }

    /// Ports `llama_model_gemma4`'s `graph`'s `build_inp_per_layer`
    /// (models/gemma4.cpp:548 @171527522): equivalent to the Python code's
    /// `get_per_layer_inputs()`. In a mixed ubatch the embedding rows carry
    /// token id 0, the padding row the multimodal path below reads.
    ///
    /// Return: `[n_embd_per_layer * n_layer, n_tokens]` (one row on the
    /// multimodal path), which the graph scales and reshapes.
    fn buildInpPerLayer(self: *const Graph) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const model = self.model;

        const inp = std.heap.c_allocator.create(InpPle) catch llama.impl.abort("models/gemma4.cpp", 549, "out of memory");
        inp.* = .{ .model = model };

        var inp_per_layer: *llama.impl.llama_c.ggml_tensor = undefined;
        // A mixed ubatch's embedding rows have token id 0, the same padding
        // row as below.
        // TODO: use ggml_build_forward_select
        if (b.ubatch.token != null) {
            inp.tokens = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, b.ubatch.n_tokens);
            llama.impl.llama_c.ggml_set_input(inp.tokens);
            b.res.t_inp_tokens = inp.tokens;

            inp_per_layer = llama.impl.llama_c.ggml_get_rows(ctx, model.per_layer_tok_embd, inp.tokens);
            b.cb(inp_per_layer, "inp_per_layer_selected", -1);
        } else {
            // The multimodal embedding path uses the padding token's (ID 0)
            // embedding.
            // TODO: verify if this is the correct behavior in transformers
            // implementation.

            // [TAG_GEMMA4_IMG_PADDING]
            inp.token0 = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, 1);
            llama.impl.llama_c.ggml_set_input(inp.token0);
            b.res.t_inp_tokens = inp.token0;

            inp_per_layer = llama.impl.llama_c.ggml_get_rows(ctx, model.per_layer_tok_embd, inp.token0);
            b.cb(inp_per_layer, "inp_per_layer_multimodal", -1);
        }
        _ = b.res.addInput(InpPle, inp);
        return inp_per_layer;
    }

    /// Ports `llama_model_gemma4`'s `graph`'s `project_per_layer_inputs`
    /// (models/gemma4.cpp:582 @171527522): equivalent to the Python code's
    /// `project_per_layer_inputs()`, the per-layer inputs with `n_layer` as
    /// the last dimension, from `inp_batch` `[n_embd, n_tokens]` and
    /// `build_inp_per_layer`'s `[n_embd_per_layer, n_layer, n_tokens]`.
    ///
    /// Return: `[n_embd_per_layer, n_tokens, n_layer]`.
    fn projectPerLayerInputs(self: *const Graph, inp_batch: *llama.impl.llama_c.ggml_tensor, inp_per_layer_: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
        const b = self.b;
        const ctx = b.ctx0;
        const per_layer_projection_scale = 1.0 / stdlib.libm.sqrtfInt(b.n_embd);
        const per_layer_input_scale = 1.0 / @sqrt(@as(f32, 2.0));

        // This product is computed in the input layer, i.e. on the CPU.
        // per_layer_input_scale is folded into proj_norm_w, and
        // per_layer_projection_scale into proj_eps.
        const proj_norm_w: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale(ctx, self.model.per_layer_proj_norm, per_layer_input_scale);
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, proj_norm_w);

        var per_layer_proj: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, self.model.per_layer_model_proj, inp_batch);
        per_layer_proj = llama.impl.llama_c.ggml_reshape_3d(ctx, per_layer_proj, self.n_embd_per_layer, b.n_layer, b.n_tokens);

        const proj_eps = b.hparams.f_norm_rms_eps / (per_layer_projection_scale * per_layer_projection_scale);
        per_layer_proj = llama.impl.llama_c.ggml_rms_norm(ctx, per_layer_proj, proj_eps);
        per_layer_proj = llama.impl.llama_c.ggml_mul(ctx, per_layer_proj, proj_norm_w);
        b.cb(per_layer_proj, "per_layer_proj", -1);

        var inp_per_layer: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, per_layer_proj, inp_per_layer_);
        b.cb(inp_per_layer, "inp_per_layer", -1);

        // Permute to [n_embd_per_layer, n_tokens, n_layer].
        inp_per_layer = llama.impl.llama_c.ggml_permute(ctx, inp_per_layer, 0, 2, 1, 3);
        return inp_per_layer;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
