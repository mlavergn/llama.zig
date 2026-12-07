//! HY-V4-Flash: HY-V4's independent hyper-connections, gated MLA and
//! sinks, plus sparse and sliding-window layers over one MLA geometry,
//! sandwich norms, and routed experts at `n_expert_latent` instead of
//! `n_embd`. The sparse layers pick their context with a pooled lightning
//! indexer -- the best scored pools of `kpool` cells plus the token's own
//! pool -- and an optional Engram n-gram table writes into the residual
//! streams before some layers' attention.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/hy-v4-flash.cpp` at v1.1.0
//! (`171527522`): the rope and view helpers, `llama_model_hy_v4_flash`'s
//! `load_arch_hparams`, `load_arch_tensors`, `engram_index`, `engram_hash`
//! and `build_arch_graph`, `llm_graph_input_hy_v4_flash`,
//! `llm_graph_input_pool`, and its `graph` with the hyper-connection,
//! Engram, indexer, attention and MoE builders. Also from
//! `llama.cpp/src/models/models.h`: the declaration of
//! `llama_model_hy_v4_flash` and its `graph_nodes_per_tensor`. The memory
//! these graphs read is `kv_cache_dsa_iswa.zig`'s.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

const src = "models/hy-v4-flash.cpp";

fn oom() noreturn {
    llama.impl.abort(src, 0, "out of memory");
}

/// Ports `HY_V4_FLASH_ENGRAM_DEAD` (models/hy-v4-flash.cpp:13 @171527522): a
/// token that cannot be hashed -- outside the map, or an embedding (image)
/// position.
const engram_dead: i64 = -1;

/// Ports `HY_V4_FLASH_ENGRAM_EPS` (models/hy-v4-flash.cpp:16 @171527522): the
/// reference Engram norms leave eps unset, so they use the fp32 machine
/// epsilon, not `rms_norm_eps`.
const engram_eps: f32 = 1.1920929e-07;

/// `LLAMA_MAX_PLE_HEADS` (llama-hparams.h:14 @171527522).
const max_ple_heads: usize = 64;

// -----------------------------------------------------------------------------
// Helpers

/// Ports `hy_v4_flash_rope_to_neox` (models/hy-v4-flash.cpp:20 @171527522):
/// the weights keep the reference's interleaved rope pairs, the M-RoPE
/// kernels need NeoX halves; q and k get the same reorder, so their dot
/// product does not change.
fn ropeToNeox(ctx: *llama.impl.llama_c.ggml_context, x_: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
    const n_rot = x_.ne[0];
    var x: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_4d(ctx, llama.impl.llama_c.ggml_cont(ctx, x_), 2, @divTrunc(n_rot, 2), x_.ne[1], x_.ne[2]);
    x = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, x, 1, 0, 2, 3));
    return llama.impl.llama_c.ggml_reshape_3d(ctx, x, n_rot, x.ne[2], x.ne[3]);
}

/// Ports `hy_v4_flash_pos` (models/hy-v4-flash.cpp:28 @171527522): IMROPE
/// rotates the last pairs with the 4th position, the reference uses t
/// there.
fn mropePos(ctx: *llama.impl.llama_c.ggml_context, pos: *llama.impl.llama_c.ggml_tensor, n_tokens: i64) *llama.impl.llama_c.ggml_tensor {
    return llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_view_1d(ctx, pos, 3 * n_tokens, 0), llama.impl.llama_c.ggml_view_1d(ctx, pos, n_tokens, 0), 0);
}

/// Ports `hy_v4_flash_elem_offset` (models/hy-v4-flash.cpp:32 @171527522).
fn elemOffset(t: *const llama.impl.llama_c.ggml_tensor, i: i64) usize {
    return llama.impl.llama_c.ggml_row_size(t.type, i);
}

/// Ports `hy_v4_flash_view_1d` (models/hy-v4-flash.cpp:36 @171527522):
/// `ne0` elements from element `j0`.
fn view1d(ctx: *llama.impl.llama_c.ggml_context, t: *llama.impl.llama_c.ggml_tensor, ne0: i64, j0: i64) *llama.impl.llama_c.ggml_tensor {
    return llama.impl.llama_c.ggml_view_1d(ctx, t, ne0, elemOffset(t, j0));
}

/// Ports `hy_v4_flash_view_2d` (models/hy-v4-flash.cpp:40 @171527522):
/// `ne0` by `ne1` from element `j0` of each row.
fn view2d(ctx: *llama.impl.llama_c.ggml_context, t: *llama.impl.llama_c.ggml_tensor, ne0: i64, ne1: i64, j0: i64) *llama.impl.llama_c.ggml_tensor {
    return llama.impl.llama_c.ggml_view_2d(ctx, t, ne0, ne1, t.nb[1], elemOffset(t, j0));
}

// -----------------------------------------------------------------------------
// Loading

/// Ports `llama_model_hy_v4_flash`'s `load_arch_hparams`
/// (models/hy-v4-flash.cpp:44 @171527522).
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `ml`: the loader, for its metadata.
/// - `exc`: receives what is thrown.
///
/// Return: nothing, or `error.Thrown` on missing or inconsistent metadata.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;

    hp.f_norm_rms_eps = (try meta.getKey(f32, .attention_layernorm_rms_eps, true, exc)).?;
    if (try meta.getKey(u32, .leading_dense_block_count, false, exc)) |v| hp.n_layer_dense_lead = v;
    hp.n_lora_q = (try meta.getKey(u32, .attention_q_lora_rank, true, exc)).?;
    hp.n_lora_kv = (try meta.getKey(u32, .attention_kv_lora_rank, true, exc)).?;
    hp.n_embd_head_k_mla_impl = (try meta.getKey(u32, .attention_key_length_mla, true, exc)).?;
    hp.n_embd_head_v_mla_impl = (try meta.getKey(u32, .attention_value_length_mla, true, exc)).?;
    _ = try meta.getKeyOrArr(u32, .expert_feed_forward_length, &hp.n_ff_exp_arr, hp.n_layer_all, true, exc);
    hp.n_expert_shared = (try meta.getKey(u32, .expert_shared_count, true, exc)).?;
    if (try meta.getKey(f32, .expert_weights_scale, false, exc)) |v| hp.expert_weights_scale = v;
    if (try meta.getKey(bool, .expert_weights_norm, false, exc)) |v| hp.expert_weights_norm = v;
    if (try meta.getKey(u32, .expert_gating_func, false, exc)) |v| hp.expert_gating_func = v;
    if (try meta.getKey(u32, .expert_latent_length, false, exc)) |v| hp.n_expert_latent = v;

    // Routed experts only; the shared and dense FFNs are not clamped.
    _ = try meta.getKeyOrArr(f32, .swiglu_clamp_exp, &hp.swiglu_clamp_exp, hp.n_layer_all, false, exc);

    hp.dsv4_hc_mult = (try meta.getKey(u32, .hyper_connection_count, true, exc)).?;
    hp.dsv4_hc_eps = (try meta.getKey(f32, .hyper_connection_epsilon, true, exc)).?;
    hp.hc_magnitude = (try meta.getKey(f32, .hyper_connection_magnitude, true, exc)).?;

    hp.swa_type = @backingInt(llama.hparams.SwaType.standard);
    hp.n_swa = (try meta.getKey(u32, .attention_sliding_window, true, exc)).?;
    hp.rope_freq_base_train_swa = (try meta.getKey(f32, .rope_freq_base_swa, true, exc)).?;
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
    _ = try meta.getArr(u32, .attention_sliding_window_pattern, &hp.is_swa_impl, true, exc);

    // The sections are only used by the VL path (M-RoPE), a text-only file
    // runs the normal rope.
    _ = try meta.getKeyOrArr(c_int, .rope_dimension_sections, &hp.rope_sections, 4, false, exc);
    if (hp.useMrope()) {
        const s = &hp.rope_sections;
        if (s[0] < 0 or s[1] < 0 or s[2] < 0 or s[3] < 0 or 2 * (@as(i64, s[0]) + s[1] + s[2] + s[3]) != @as(i64, hp.nRot(0))) {
            return exc.throw(.runtime_error, "hy_v4_flash: rope sections must sum to n_rot / 2", .{});
        }
    }

    // The sparse layers select their context with a pooled indexer.
    hp.indexer_top_k = (try meta.getKey(u32, .attention_indexer_top_k, true, exc)).?;
    {
        hp.indexer_n_head = (try meta.getKey(u32, .attention_indexer_head_count, true, exc)).?;
        hp.indexer_head_size = (try meta.getKey(u32, .attention_indexer_key_length, true, exc)).?;
        hp.indexer_kpool = (try meta.getKey(u32, .attention_indexer_kpool, true, exc)).?;
        if (try meta.getKey(bool, .attention_indexer_kpool_select_tail, false, exc)) |v| hp.indexer_kpool_select_tail = v;
        _ = try meta.getKeyOrArr(u32, .attention_indexer_types, &hp.is_indexer_full_impl, hp.nLayer(), false, exc);

        // indexer.types says which layers own an indexer, none means no
        // indexer.
        var any = false;
        var il: u32 = 0;
        while (il < hp.nLayer()) : (il += 1) {
            any = any or hp.isIndexerFull(il);
        }

        if (!any) {
            return exc.throw(.runtime_error, "hy_v4_flash: no layer owns an indexer", .{});
        } else {
            if (hp.indexer_kpool < 2 or hp.indexer_top_k % hp.indexer_kpool != 0) {
                return exc.throw(.runtime_error, "hy_v4_flash: indexer top_k {d} must be a multiple of the pool size {d}", .{ hp.indexer_top_k, hp.indexer_kpool });
            }
            if (hp.indexer_kpool_select_tail and hp.indexer_top_k / hp.indexer_kpool < 2) {
                return exc.throw(.runtime_error, "hy_v4_flash: indexer top_k must reserve at least one history group and one tail group", .{});
            }
            // The indexer cache mirrors the full-attention child, so a
            // window layer cannot own one.
            il = 0;
            while (il < hp.nLayer()) : (il += 1) {
                if (!hp.isIndexerFull(il)) {
                    continue;
                }
                if (hp.isSwa(il)) {
                    return exc.throw(.runtime_error, "hy_v4_flash: layer {d} is a sliding-window layer and cannot own an indexer", .{il});
                }
                // The indexer splits each head into a nope front and a rope
                // tail, so the tail must fit.
                if (hp.nRot(il) >= hp.indexer_head_size) {
                    return exc.throw(.runtime_error, "hy_v4_flash: layer {d} indexer key length {d} must be larger than the rope dimension {d}", .{ il, hp.indexer_head_size, hp.nRot(il) });
                }
            }
        }
    }

    llama.impl.assert(hp.isMla(), src, 125, "hparams.is_mla()");

    if (!hp.isSwaAny()) {
        return exc.throw(.runtime_error, "hy_v4_flash: no sliding-window layer, expected a hybrid stack", .{});
    }

    // Both layer types share one MLA geometry, only the head count differs.
    var n_embd_head_k_mla_swa: u32 = 0;
    var n_embd_head_v_mla_swa: u32 = 0;
    if (try meta.getKey(u32, .attention_key_length_mla_swa, false, exc)) |v| n_embd_head_k_mla_swa = v;
    if (try meta.getKey(u32, .attention_value_length_mla_swa, false, exc)) |v| n_embd_head_v_mla_swa = v;

    if ((n_embd_head_k_mla_swa != 0 and n_embd_head_k_mla_swa != hp.nEmbdHeadKMla()) or
        (n_embd_head_v_mla_swa != 0 and n_embd_head_v_mla_swa != hp.nEmbdHeadVMla()))
    {
        return exc.throw(.runtime_error, "hy_v4_flash: needs one MLA geometry for both layer types, but the sliding-window layers declare key/value {d}/{d} against {d}/{d}", .{ n_embd_head_k_mla_swa, n_embd_head_v_mla_swa, hp.nEmbdHeadKMla(), hp.nEmbdHeadVMla() });
    }

    // MLA runs as MQA: one latent row per token.
    {
        var il: u32 = 0;
        while (il < hp.nLayer()) : (il += 1) {
            if (hp.nHeadKv(il) != 1) {
                return exc.throw(.runtime_error, "hy_v4_flash: layer {d} has n_head_kv {d}, expected 1 for MLA", .{ il, hp.nHeadKv(il) });
            }
        }
    }

    // Engram is optional: deepseek41 n-gram hash tables, one module per
    // Engram layer. The multipliers, primes and offsets are flat
    // [module][...] arrays, so their lengths give the module count.
    const e_layers: []u32 = (try meta.getArrList(u32, .ple_layers, false, exc)) orelse &.{};
    defer if (e_layers.len > 0) std.heap.c_allocator.free(e_layers);
    if (e_layers.len > 0) {
        hp.ple_ngram_size = (try meta.getKey(u32, .ple_ngram_size, true, exc)).?;
        hp.ple_heads_per_ngram = (try meta.getKey(u32, .ple_heads_per_ngram, true, exc)).?;
        hp.ple_head_dim = (try meta.getKey(u32, .embedding_length_per_layer, true, exc)).?;
        var mult: ?[]u64 = (try meta.getArrList(u64, .ple_layer_multipliers, true, exc)).?;
        // Moved into the model at the end, as the C++ moves the vector.
        defer if (mult) |m| std.heap.c_allocator.free(m);
        const offsets = (try meta.getArrList(u64, .ple_head_offsets, true, exc)).?;
        defer std.heap.c_allocator.free(offsets);
        const primes = (try meta.getArrList(u64, .ple_head_vocab_sizes, true, exc)).?;
        defer std.heap.c_allocator.free(primes);
        hp.engram_pad_id = (try meta.getKey(u32, .engram_pad_token_id, true, exc)).?;
        const token_map = (try meta.getArrList(i32, .engram_token_map, true, exc)).?;
        self.engram_token_map.deinit(std.heap.c_allocator);
        self.engram_token_map = .fromOwnedSlice(token_map);

        const n_e: usize = e_layers.len;
        const n_gram: usize = hp.ple_ngram_size;
        const n_cols: usize = if (n_gram >= 2) (n_gram - 1) *% hp.ple_heads_per_ngram else 0;
        if (n_cols == 0 or hp.ple_head_dim == 0 or
            mult.?.len != n_e *% n_gram or primes.len != n_e *% n_cols or offsets.len != n_e *% n_cols or
            primes.len > max_ple_heads or
            hp.engram_pad_id >= token_map.len)
        {
            return exc.throw(.runtime_error, "hy_v4_flash engram metadata is inconsistent", .{});
        }
        for (e_layers, 0..) |layer, e| {
            if (layer >= hp.nLayer() or (e > 0 and layer <= e_layers[e - 1])) {
                return exc.throw(.runtime_error, "hy_v4_flash engram layer {d} is out of range or out of order", .{layer});
            }
            hp.is_ple_impl[layer / 64] |= @as(u64, 1) << @intCast(layer % 64);
        }
        for (0..n_e * n_cols) |c| {
            // A bucket count of 0 traps in the hash; row ids are int32.
            if (primes[c] < 2 or offsets[c] > @as(u64, std.math.maxInt(i32)) or primes[c] > @as(u64, std.math.maxInt(i32)) - offsets[c]) {
                return exc.throw(.runtime_error, "hy_v4_flash engram head {d}: bucket range out of range", .{c});
            }
            hp.ple_head_offsets[c] = @truncate(offsets[c]);
            hp.ple_head_vocab_sizes[c] = @truncate(primes[c]);
        }
        self.engram_multipliers.deinit(std.heap.c_allocator);
        self.engram_multipliers = .fromOwnedSlice(mult.?);
        mult = null;
        hp.ple_n_heads = @intCast(n_cols);
        hp.ple_n_modules = @intCast(n_e);
    }

    self.type = .unknown;
}

/// Ports `llama_model_hy_v4_flash`'s `load_arch_tensors`
/// (models/hy-v4-flash.cpp:203 @171527522).
///
/// Parameters:
/// - `self`: the model being loaded.
/// - `exc`: receives what is thrown.
///
/// Return: nothing, or `error.Thrown` when a tensor is missing or misshapen.
pub fn loadArchTensors(self: *llama.model.Model, _: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const l = self.loadLocals();
    const hp = &self.hparams;
    const nr = llama.loader.tensor_not_required;

    const n_embd_head_k_mla: i64 = hp.nEmbdHeadKMla();
    const n_embd_head_v_mla: i64 = hp.nEmbdHeadVMla();
    const n_embd_head_qk_rope: i64 = hp.nRot(0);
    const n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;
    llama.impl.assert(n_embd_head_qk_nope >= 1, src, 210, "n_embd_head_qk_nope >= 1");

    const q_lora_rank: i64 = hp.n_lora_q;
    const kv_lora_rank: i64 = hp.n_lora_kv;
    const n_ff_exp: i64 = hp.nFfExp(0);
    const n_expert_shared: i64 = hp.n_expert_shared;
    const hc: i64 = hp.dsv4_hc_mult;
    const n_embd_latent: i64 = if (hp.n_expert_latent != 0) hp.n_expert_latent else l.n_embd;

    self.tok_embd = try self.createTensor(.{ .tensor = .token_embd, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);
    self.output_norm = try self.createTensor(.{ .tensor = .output_norm, .suffix = "weight" }, &.{l.n_embd}, 0, exc);
    self.output = try self.createTensor(.{ .tensor = .output, .suffix = "weight" }, &.{ l.n_embd, l.n_vocab }, 0, exc);

    self.hc_head_fn = try self.createTensor(.{ .tensor = .hc_head_fn, .suffix = "weight" }, &.{ hc * l.n_embd, hc }, 0, exc);
    self.hc_head_base = try self.createTensor(.{ .tensor = .hc_head_base, .suffix = "weight" }, &.{hc}, 0, exc);
    self.hc_head_scale = try self.createTensor(.{ .tensor = .hc_head_scale, .suffix = "weight" }, &.{1}, 0, exc);

    const ple_n_heads: i64 = hp.ple_n_heads;
    const ple_head_dim: i64 = hp.ple_head_dim;
    if (ple_n_heads > 0) {
        // All modules share one table, so the row count is the end of the
        // last bucket.
        var n_rows: i64 = 0;
        for (0..@as(usize, hp.ple_n_modules) * @as(usize, @intCast(ple_n_heads))) |c| {
            n_rows = @max(n_rows, @as(i64, hp.ple_head_offsets[c]) + hp.ple_head_vocab_sizes[c]);
        }
        // 118 GiB at the full size: read lazily, so only the rows a batch
        // hashes to are faulted in.
        self.per_layer_tok_embd = try self.createTensor(.{ .tensor = .per_layer_token_embd, .suffix = "weight" }, &.{ ple_head_dim, n_rows }, llama.loader.tensor_read_lazy, exc);
    }

    // The MTP block is a sparse layer after the trunk, without
    // hyper-connections.
    var i: i32 = 0;
    while (i < l.n_layer_all) : (i += 1) {
        const ui: u32 = @intCast(i);
        const layer = &self.layers[ui];
        const is_nextn = i >= l.n_layer;

        // The MTP block is not supported yet, its tensors are skipped.
        const flags: u32 = if (is_nextn) llama.loader.tensor_skip | nr else 0;

        // The sliding-window layers carry more heads over the same latent
        // geometry.
        const n_head_l: i64 = hp.nHead(ui);

        layer.attn_norm = try self.createTensor(.{ .tensor = .attn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, flags, exc);
        layer.attn_sinks = try self.createTensor(.{ .tensor = .attn_sinks, .suffix = "weight", .bid = i }, &.{n_head_l}, flags, exc);

        layer.wq_a = try self.createTensor(.{ .tensor = .attn_q_a, .suffix = "weight", .bid = i }, &.{ l.n_embd, q_lora_rank }, flags, exc);
        layer.attn_q_a_norm = try self.createTensor(.{ .tensor = .attn_q_a_norm, .suffix = "weight", .bid = i }, &.{q_lora_rank}, flags, exc);
        layer.wq_b = try self.createTensor(.{ .tensor = .attn_q_b, .suffix = "weight", .bid = i }, &.{ q_lora_rank, n_head_l * n_embd_head_k_mla }, flags, exc);
        layer.wkv_a_mqa = try self.createTensor(.{ .tensor = .attn_kv_a_mqa, .suffix = "weight", .bid = i }, &.{ l.n_embd, kv_lora_rank + n_embd_head_qk_rope }, flags, exc);
        layer.attn_kv_a_norm = try self.createTensor(.{ .tensor = .attn_kv_a_norm, .suffix = "weight", .bid = i }, &.{kv_lora_rank}, flags, exc);
        layer.wk_b = try self.createTensor(.{ .tensor = .attn_k_b, .suffix = "weight", .bid = i }, &.{ n_embd_head_qk_nope, kv_lora_rank, n_head_l }, flags, exc);
        layer.wv_b = try self.createTensor(.{ .tensor = .attn_v_b, .suffix = "weight", .bid = i }, &.{ kv_lora_rank, n_embd_head_v_mla, n_head_l }, flags, exc);
        layer.wo = try self.createTensor(.{ .tensor = .attn_out, .suffix = "weight", .bid = i }, &.{ n_head_l * n_embd_head_v_mla, l.n_embd }, flags, exc);
        layer.wqkv_gate = try self.createTensor(.{ .tensor = .attn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_head_l * n_embd_head_v_mla }, flags, exc);
        layer.attn_post_norm = try self.createTensor(.{ .tensor = .attn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, flags, exc);

        if (!is_nextn) {
            layer.hc_attn_fn = try self.createTensor(.{ .tensor = .hc_attn_fn, .suffix = "weight", .bid = i }, &.{ hc * l.n_embd, 2 * hc }, flags, exc);
            layer.hc_attn_base = try self.createTensor(.{ .tensor = .hc_attn_base, .suffix = "weight", .bid = i }, &.{2 * hc}, flags, exc);
            layer.hc_attn_scale = try self.createTensor(.{ .tensor = .hc_attn_scale, .suffix = "weight", .bid = i }, &.{2}, flags, exc);
            layer.hc_ffn_fn = try self.createTensor(.{ .tensor = .hc_ffn_fn, .suffix = "weight", .bid = i }, &.{ hc * l.n_embd, 2 * hc }, flags, exc);
            layer.hc_ffn_base = try self.createTensor(.{ .tensor = .hc_ffn_base, .suffix = "weight", .bid = i }, &.{2 * hc}, flags, exc);
            layer.hc_ffn_scale = try self.createTensor(.{ .tensor = .hc_ffn_scale, .suffix = "weight", .bid = i }, &.{2}, flags, exc);
        } else {
            // The draft block folds the next token's embedding into the
            // trunk's final hidden state.
            layer.nextn.enorm = try self.createTensor(.{ .tensor = .nextn_enorm, .suffix = "weight", .bid = i }, &.{l.n_embd}, flags, exc);
            layer.nextn.hnorm = try self.createTensor(.{ .tensor = .nextn_hnorm, .suffix = "weight", .bid = i }, &.{l.n_embd}, flags, exc);
            layer.nextn.eh_proj = try self.createTensor(.{ .tensor = .nextn_eh_proj, .suffix = "weight", .bid = i }, &.{ 2 * l.n_embd, l.n_embd }, flags, exc);
            layer.nextn.shared_head_norm = try self.createTensor(.{ .tensor = .nextn_shared_head_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, flags, exc);
        }

        layer.ffn_norm = try self.createTensor(.{ .tensor = .ffn_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, flags, exc);
        layer.ffn_post_norm = try self.createTensor(.{ .tensor = .ffn_post_norm, .suffix = "weight", .bid = i }, &.{l.n_embd}, flags, exc);

        // `is_indexer_full()` only covers the trunk, and the draft block
        // always owns an indexer.
        if (is_nextn or hp.isIndexerFull(ui)) {
            const n_idx: i64 = hp.indexer_head_size;
            const n_idx_head: i64 = hp.indexer_n_head;
            const kpool: i64 = hp.indexer_kpool;

            layer.indexer_attn_k = try self.createTensor(.{ .tensor = .indexer_attn_k, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_idx }, flags, exc);
            layer.indexer_k_norm = try self.createTensor(.{ .tensor = .indexer_k_norm, .suffix = "weight", .bid = i }, &.{n_idx}, flags, exc);
            // The pool averages a projection of the normed key, weighted by
            // another projection of it.
            layer.indexer_kpool_value = try self.createTensor(.{ .tensor = .indexer_kpool_value, .suffix = "weight", .bid = i }, &.{ n_idx, n_idx }, flags, exc);
            layer.indexer_kpool_gate = try self.createTensor(.{ .tensor = .indexer_kpool_gate, .suffix = "weight", .bid = i }, &.{ n_idx, n_idx }, flags, exc);
            layer.indexer_kpool_ape = try self.createTensor(.{ .tensor = .indexer_kpool_ape, .suffix = "weight", .bid = i }, &.{ n_idx, kpool }, flags, exc);
            layer.indexer_comp_norm = try self.createTensor(.{ .tensor = .indexer_compressor_norm, .suffix = "weight", .bid = i }, &.{n_idx}, flags, exc);
            layer.indexer_attn_q_b = try self.createTensor(.{ .tensor = .indexer_attn_q_b, .suffix = "weight", .bid = i }, &.{ q_lora_rank, n_idx * n_idx_head }, flags, exc);
            layer.indexer_proj = try self.createTensor(.{ .tensor = .indexer_proj, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_idx_head }, flags, exc);
        }

        if (!is_nextn and engramIndex(self, i) >= 0) {
            // The hc key projections and the value projection fused into
            // one matmul, as deepseek41, plus a bias.
            layer.engram_kv = try self.createTensor(.{ .tensor = .engram_kv, .suffix = "weight", .bid = i }, &.{ ple_n_heads * ple_head_dim, l.n_embd * (hc + 1) }, flags, exc);
            layer.engram_kv_b = try self.createTensor(.{ .tensor = .engram_kv_b, .suffix = "weight", .bid = i }, &.{ l.n_embd, hc + 1 }, flags, exc);
            layer.engram_gate = try self.createTensor(.{ .tensor = .engram_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, hc }, flags, exc);
            layer.engram_lookup_norm = try self.createTensor(.{ .tensor = .engram_lookup_norm, .suffix = "weight", .bid = i }, &.{ ple_head_dim, ple_n_heads }, flags, exc);
            layer.engram_pre_gamma = try self.createTensor(.{ .tensor = .engram_pre_gamma, .suffix = "weight", .bid = i }, &.{l.n_embd}, flags, exc);
            layer.engram_hc_scale = try self.createTensor(.{ .tensor = .engram_hc_scale, .suffix = "weight", .bid = i }, &.{ l.n_embd, hc }, flags, exc);
        }

        if (!is_nextn and i < @as(i32, @intCast(hp.n_layer_dense_lead))) {
            layer.ffn_gate = try self.createTensor(.{ .tensor = .ffn_gate, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, flags, exc);
            layer.ffn_down = try self.createTensor(.{ .tensor = .ffn_down, .suffix = "weight", .bid = i }, &.{ l.n_ff, l.n_embd }, flags, exc);
            layer.ffn_up = try self.createTensor(.{ .tensor = .ffn_up, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_ff }, flags, exc);
        } else {
            if (l.n_expert == 0 or l.n_expert_used == 0) {
                return exc.throw(.runtime_error, "hy_v4_flash: n_expert and n_expert_used must be > 0", .{});
            }

            layer.ffn_gate_inp = try self.createTensor(.{ .tensor = .ffn_gate_inp, .suffix = "weight", .bid = i }, &.{ l.n_embd, l.n_expert }, flags, exc);
            layer.ffn_exp_probs_b = try self.createTensor(.{ .tensor = .ffn_exp_probs_b, .suffix = "bias", .bid = i }, &.{l.n_expert}, nr | flags, exc);

            if (hp.n_expert_latent != 0) {
                layer.ffn_routed_down = try self.createTensor(.{ .tensor = .ffn_routed_down, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_embd_latent }, flags, exc);
                layer.ffn_routed_up = try self.createTensor(.{ .tensor = .ffn_routed_up, .suffix = "weight", .bid = i }, &.{ n_embd_latent, l.n_embd }, flags, exc);
            }

            layer.ffn_gate_exps = try self.createTensor(.{ .tensor = .ffn_gate_exps, .suffix = "weight", .bid = i }, &.{ n_embd_latent, n_ff_exp, l.n_expert }, flags, exc);
            layer.ffn_up_exps = try self.createTensor(.{ .tensor = .ffn_up_exps, .suffix = "weight", .bid = i }, &.{ n_embd_latent, n_ff_exp, l.n_expert }, flags, exc);
            layer.ffn_down_exps = try self.createTensor(.{ .tensor = .ffn_down_exps, .suffix = "weight", .bid = i }, &.{ n_ff_exp, n_embd_latent, l.n_expert }, flags, exc);

            layer.ffn_gate_shexp = try self.createTensor(.{ .tensor = .ffn_gate_shexp, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_exp * n_expert_shared }, flags, exc);
            layer.ffn_down_shexp = try self.createTensor(.{ .tensor = .ffn_down_shexp, .suffix = "weight", .bid = i }, &.{ n_ff_exp * n_expert_shared, l.n_embd }, flags, exc);
            layer.ffn_up_shexp = try self.createTensor(.{ .tensor = .ffn_up_shexp, .suffix = "weight", .bid = i }, &.{ l.n_embd, n_ff_exp * n_expert_shared }, flags, exc);
        }
    }
}

/// Ports `llama_model_hy_v4_flash`'s `graph_nodes_per_tensor`
/// (src/models/models.h:2491 @171527522).
///
/// Return: the graph size budget, 32 nodes per model tensor.
pub fn graphNodesPerTensor(_: *const llama.model.Model) u32 {
    return 32;
}

/// Ports `llama_model_hy_v4_flash`'s `engram_index`
/// (models/hy-v4-flash.cpp:337 @171527522): -1 when the layer has no Engram
/// module, else its index among the Engram layers.
fn engramIndex(model: *const llama.model.Model, il: i32) i32 {
    const hp = &model.hparams;
    if (hp.ple_n_heads == 0 or !hp.isPle(@intCast(il))) {
        return -1;
    }
    var e: i32 = 0;
    var j: i32 = 0;
    while (j < il) : (j += 1) {
        e += @intFromBool(hp.isPle(@intCast(j)));
    }
    return e;
}

/// Ports `llama_model_hy_v4_flash`'s `engram_hash`
/// (models/hy-v4-flash.cpp:348 @171527522): the n-gram hash of module `e`,
/// one row id and one validity per (token, column). A short history is
/// padded with the pad id; only an embedding position is invalid.
fn engramHash(model: *const llama.model.Model, e: usize, ubatch: *const llama.batch.Ubatch, prev: []const i32, ids: []i32, valid: []f32) void {
    const hp = &model.hparams;
    const n_gram: usize = hp.ple_ngram_size;
    const n_prev: usize = n_gram - 1;
    const n_head: usize = hp.ple_heads_per_ngram;
    const n_cols: usize = hp.ple_n_heads;

    const mult = model.engram_multipliers.items[e * n_gram ..];
    const primes = hp.ple_head_vocab_sizes[e * n_cols ..];
    const offs = hp.ple_head_offsets[e * n_cols ..];
    const token_map = model.engram_token_map.items;
    const pad: i64 = token_map[hp.engram_pad_id];

    // The `cid` lambda.
    const Cid = struct {
        fn of(map: []const i32, t: i32) i64 {
            return if (t < 0 or t >= @as(i32, @intCast(map.len))) engram_dead else map[@intCast(t)];
        }
    };

    const toks = std.heap.c_allocator.alloc(u64, n_gram) catch oom();
    defer std.heap.c_allocator.free(toks);

    for (0..ubatch.n_tokens) |i| {
        const is_embd = ubatch.token == null or (ubatch.isMixed() and ubatch.type[i] != 0);
        var c: i64 = if (is_embd) engram_dead else Cid.of(token_map, ubatch.token[i]);
        const dead = c == engram_dead;
        toks[0] = @bitCast(if (dead) pad else c);
        for (1..n_gram) |s| {
            c = if (@as(i64, ubatch.pos[i]) - @as(i64, @intCast(s)) < 0) engram_dead else Cid.of(token_map, prev[i * n_prev + (n_prev - s)]);
            toks[s] = @bitCast(if (c == engram_dead) pad else c);
        }

        var rolling: u64 = toks[0] *% mult[0];
        for (1..n_gram) |o| {
            rolling ^= toks[o] *% mult[o];
            for (0..n_head) |h| {
                const col = (o - 1) * n_head + h;
                ids[i * n_cols + col] = @bitCast(@as(u32, @truncate(rolling % primes[col] +% offs[col])));
                valid[i * n_cols + col] = if (dead) 0.0 else 1.0;
            }
        }
    }
}

/// Ports `llama_model_hy_v4_flash`'s `build_arch_graph`
/// (models/hy-v4-flash.cpp:450 @171527522).
///
/// Parameters:
/// - `model`: the model.
/// - `b`: the graph builder.
/// - `params`: the graph's parameters.
///
/// Return: nothing; the graph is built into `b`.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, params: *const llama.graph.Params) void {
    if (params.gtype == .decoder_mtp) {
        // The C++ throws here. The port's builders have no error path, so
        // the context must throw it before any build gets this far.
        llama.impl.abort(src, 452, "hy_v4_flash: the MTP block is not supported yet");
    }
    buildGraph(model, b);
}

// -----------------------------------------------------------------------------
// Graph inputs

/// Ports `llm_graph_input_hy_v4_flash` (models/hy-v4-flash.cpp:394
/// @171527522): the Engram row ids and their validity are host-side, so
/// they are graph inputs rather than computed.
const InpEngram = struct {
    engram_ids: std.ArrayList(*llama.impl.llama_c.ggml_tensor) = .empty,
    engram_valid: std.ArrayList(*llama.impl.llama_c.ggml_tensor) = .empty,

    model: *const llama.model.Model,
    mctx: *const llama.kv_cache.KvCacheContext,

    pub fn deinit(self: *InpEngram) void {
        self.engram_ids.deinit(std.heap.c_allocator);
        self.engram_valid.deinit(std.heap.c_allocator);
    }

    /// Ports `llm_graph_input_hy_v4_flash`'s `set_input`
    /// (models/hy-v4-flash.cpp:409 @171527522).
    pub fn setInput(self: *InpEngram, ubatch_: ?*const llama.batch.Ubatch) void {
        if (self.engram_ids.items.len == 0) {
            return;
        }
        const ubatch = ubatch_.?;
        const hp = &self.model.hparams;

        // A token shared by several sequences has the same history in each,
        // so its first one resolves it.
        var prev: std.ArrayList(i32) = .empty;
        defer prev.deinit(std.heap.c_allocator);
        self.mctx.getPrevTokens(ubatch, hp.ple_ngram_size - 1, &prev);

        // Every module is hashed before the first gather, so a lazily read
        // table gets one batched readahead; `all` is the modules' ids back
        // to back.
        const n_ids: usize = @as(usize, ubatch.n_tokens) * hp.ple_n_heads;
        const n_e = self.engram_ids.items.len;
        const all = std.heap.c_allocator.alloc(i32, n_e * n_ids) catch oom();
        defer std.heap.c_allocator.free(all);
        const valid = std.heap.c_allocator.alloc(f32, n_e * n_ids) catch oom();
        defer std.heap.c_allocator.free(valid);
        for (0..n_e) |e| {
            engramHash(self.model, e, ubatch, prev.items, all[e * n_ids ..][0..n_ids], valid[e * n_ids ..][0..n_ids]);
        }
        if (self.model.canPrefetch(self.model.per_layer_tok_embd)) {
            llama.impl.prefetchRows(self.model.per_layer_tok_embd, all.ptr, all.len);
        }
        for (0..n_e) |e| {
            if (self.engram_ids.items[e].buffer != null) {
                llama.impl.llama_c.ggml_backend_tensor_set(self.engram_ids.items[e], all[e * n_ids ..].ptr, 0, n_ids * @sizeOf(i32));
            }
            if (self.engram_valid.items[e].buffer != null) {
                llama.impl.llama_c.ggml_backend_tensor_set(self.engram_valid.items[e], valid[e * n_ids ..].ptr, 0, n_ids * @sizeOf(f32));
            }
        }
    }

    /// Ports `llm_graph_input_hy_v4_flash`'s `can_reuse`
    /// (models/hy-v4-flash.cpp:439 @171527522): the memory context is
    /// rebuilt for every batch, so it is re-fetched, as deepseek41 does.
    pub fn canReuse(self: *InpEngram, params: *const llama.graph.Params) bool {
        self.mctx = params.mctx.?.cast(llama.kv_cache_dsa_iswa.DsaIswaContext).getDsa().getMla();

        var res = true;
        for (self.engram_ids.items) |t| {
            res = res and t.ne[0] == @as(i64, self.model.hparams.ple_n_heads) * @as(i64, params.ubatch.n_tokens);
        }
        return res;
    }
};

/// Ports `llama_model_hy_v4_flash`'s `llm_graph_input_pool`
/// (models/hy-v4-flash.cpp:633 @171527522): the pools of the indexer,
/// rebuilt from the cells of the indexer cache for every ubatch.
const InpPool = struct {
    /// I32 `[kpool, n_pool]`.
    pool_idxs: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_pool*n_pos_per_embd]`.
    pool_pos: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F16 `[n_pool, n_tokens]`.
    pool_mask: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[kpool, n_tokens]`.
    tail_idxs: ?*llama.impl.llama_c.ggml_tensor = null,

    mctx: *const llama.kv_cache.KvCacheContext,
    kpool: u32,

    /// Ports `llm_graph_input_pool`'s `set_input` (models/hy-v4-flash.cpp:638 @171527522).
    pub fn setInput(self: *InpPool, ubatch: ?*const llama.batch.Ubatch) void {
        self.mctx.setInputKpool(self.pool_idxs.?, self.pool_pos.?, self.pool_mask.?, self.tail_idxs.?, ubatch.?, self.kpool);
    }

    /// Ports `llm_graph_input_pool`'s `can_reuse` (models/hy-v4-flash.cpp:642 @171527522).
    pub fn canReuse(self: *InpPool, params: *const llama.graph.Params) bool {
        self.mctx = params.mctx.?.cast(llama.kv_cache_dsa_iswa.DsaIswaContext).getDsa().getLid();

        var res = true;
        res = res and self.pool_idxs.?.ne[1] == nPool(self.mctx, params.cparams.n_seq_max, self.kpool);
        res = res and self.tail_idxs.?.ne[1] == params.ubatch.n_tokens;
        return res;
    }

    /// Ports `llm_graph_input_pool`'s `n_pool` (models/hy-v4-flash.cpp:652
    /// @171527522): every cell can start a pool, plus one misaligned pool
    /// per sequence.
    fn nPool(mctx: *const llama.kv_cache.KvCacheContext, n_seq_max: u32, kpool: u32) i64 {
        return mctx.getNKv() / kpool +% n_seq_max;
    }
};

// -----------------------------------------------------------------------------
// Engram and hyper-connections

/// Ports `llama_model_hy_v4_flash`'s graph's `build_engram`
/// (models/hy-v4-flash.cpp:457 @171527522): Engram adds its delta to the hc
/// streams before the attention.
fn buildEngram(b: *const llama.graph.Builder, model: *const llama.model.Model, x: *llama.impl.llama_c.ggml_tensor, rows: *llama.impl.llama_c.ggml_tensor, valid: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const layer = &model.layers[@intCast(il)];
    const hc: i64 = hp.dsv4_hc_mult;
    const nt = x.ne[2];
    const n_cols: i64 = hp.ple_n_heads;
    const head_dim: i64 = hp.ple_head_dim;
    const n_embd = b.n_embd;
    const inf = std.math.inf(f32);

    llama.impl.assert(rows.ne[0] == head_dim and rows.ne[1] == n_cols and rows.ne[2] == nt, src, 469, "rows->ne[0] == head_dim && rows->ne[1] == n_cols && rows->ne[2] == nt");

    // Unlike deepseek41, each looked-up row is RMS-normed and scaled by its
    // head weight.
    var r: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_rms_norm(ctx, rows, engram_eps);
    r = llama.impl.llama_c.ggml_mul(ctx, r, layer.engram_lookup_norm);
    r = llama.impl.llama_c.ggml_mul(ctx, r, llama.impl.llama_c.ggml_reshape_3d(ctx, valid, 1, n_cols, nt));
    r = llama.impl.llama_c.ggml_reshape_2d(ctx, r, head_dim * n_cols, nt);
    b.cb(r, "engram_rows_normed", il);

    // The fused key/value projection has a bias.
    var kv = b.buildLoraMm(layer.engram_kv.?, r, null);
    kv = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, kv, n_embd, hc + 1, nt), layer.engram_kv_b);
    b.cb(kv, "engram_kv", il);

    const key: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, kv, n_embd, hc, nt, kv.nb[1], kv.nb[2], 0));
    const value: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_view_3d(ctx, kv, n_embd, 1, nt, kv.nb[1], kv.nb[2], @as(usize, @intCast(hc)) * kv.nb[1]));

    // The gate is deepseek41's: engram_gate folds norm_key.w * norm_query.w.
    const engram_gate = layer.engram_gate.?;
    const egate: *llama.impl.llama_c.ggml_tensor = if (llama.impl.llama_c.ggml_is_quantized(engram_gate.type)) llama.impl.llama_c.ggml_cast(ctx, engram_gate, llama.impl.llama_c.GGML_TYPE_F32) else engram_gate;
    var dot: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, x, engram_eps), llama.impl.llama_c.ggml_rms_norm(ctx, key, engram_eps)), egate);
    dot = llama.impl.llama_c.ggml_scale(ctx, llama.impl.llama_c.ggml_sum_rows(ctx, dot), 1.0 / stdlib.libm.sqrtfInt(n_embd));
    b.cb(dot, "engram_dot", il);

    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1 as in
    // copysign.
    const mag: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_sqrt(ctx, llama.impl.llama_c.ggml_clamp(ctx, llama.impl.llama_c.ggml_abs(ctx, dot), 1e-6, inf));
    const sign: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_scale_bias(ctx, llama.impl.llama_c.ggml_step(ctx, llama.impl.llama_c.ggml_neg(ctx, dot)), -2.0, 1.0);
    const gate: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_sigmoid(ctx, llama.impl.llama_c.ggml_mul(ctx, mag, sign));
    b.cb(gate, "engram_gate", il);

    // The delta is the normed value scaled by a learned gamma.
    const signal: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_rms_norm(ctx, value, engram_eps), layer.engram_pre_gamma);
    // The per-hc offset is additive and per channel.
    const scale: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_repeat_4d(ctx, gate, n_embd, hc, nt, 1), layer.engram_hc_scale);
    b.cb(scale, "engram_scale", il);

    var delta: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_repeat_4d(ctx, signal, n_embd, hc, nt, 1), scale);

    // The whole delta of a token without a valid n-gram is masked, as the
    // bias still reaches the value path.
    var any: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_sum_rows(ctx, llama.impl.llama_c.ggml_reshape_2d(ctx, valid, n_cols, nt));
    any = llama.impl.llama_c.ggml_step(ctx, any);
    delta = llama.impl.llama_c.ggml_mul(ctx, delta, llama.impl.llama_c.ggml_reshape_3d(ctx, any, 1, 1, nt));
    b.cb(delta, "engram_delta", il);

    return llama.impl.llama_c.ggml_add(ctx, x, delta);
}

/// Ports `llama_model_hy_v4_flash`'s graph's `build_hc_reduce`
/// (models/hy-v4-flash.cpp:516 @171527522): the hc streams `x[:, i, :]`
/// weighted by `w[i, :]` and summed, `[n_embd, n_tokens]`.
fn buildHcReduce(b: *const llama.graph.Builder, x: *llama.impl.llama_c.ggml_tensor, weights: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const hc: i64 = b.hparams.dsv4_hc_mult;
    const nt = x.ne[2];
    llama.impl.assert(x.ne[0] == b.n_embd, src, 522, "x->ne[0] == n_embd");
    llama.impl.assert(x.ne[1] == hc, src, 523, "x->ne[1] == hc");

    // The fused node is registered per layer, so the head reduce (il < 0)
    // keeps the loop.
    if (b.cparams.fused_dsv4_hc_pre and il >= 0) {
        const result: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_dsv4_hc_pre(ctx, x, weights);
        b.res.addFusedNode(.{ .op = .dsv4_hc_pre, .tensor = result, .il = il });
        return result;
    }

    var result: ?*llama.impl.llama_c.ggml_tensor = null;
    var ih: i64 = 0;
    while (ih < hc) : (ih += 1) {
        const uih: usize = @intCast(ih);
        const xh: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, x, b.n_embd, nt, x.nb[2], uih * x.nb[1]);
        const wh: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, weights, 1, nt, weights.nb[1], uih * weights.nb[0]);
        const cur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, xh, wh);
        result = if (result) |r| llama.impl.llama_c.ggml_add(ctx, r, cur) else cur;
    }
    return result.?;
}

/// Mirrors the graph's `hc_pre` (src/models/models.h:2506 @171527522): iHC,
/// the same layout as hy_v4.
const HcPre = struct {
    /// The collapsed stream.
    cur: *llama.impl.llama_c.ggml_tensor,
    /// The per-stream post gates, for `build_hc_post`.
    post: *llama.impl.llama_c.ggml_tensor,
};

/// Ports `llama_model_hy_v4_flash`'s graph's `build_hc_pre`
/// (models/hy-v4-flash.cpp:543 @171527522): an iHC's mixes -- the pre
/// weights it reduces the streams with, and the post weights, scaled by
/// `hc_magnitude`, for `build_hc_post`.
fn buildHcPre(b: *const llama.graph.Builder, x: *llama.impl.llama_c.ggml_tensor, hc_fn: *llama.impl.llama_c.ggml_tensor, hc_scale: *llama.impl.llama_c.ggml_tensor, hc_base: *llama.impl.llama_c.ggml_tensor, il: c_int) HcPre {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const hc: i64 = hp.dsv4_hc_mult;
    const nt = x.ne[2];
    llama.impl.assert(x.ne[0] == b.n_embd and x.ne[1] == hc, src, 551, "x->ne[0] == n_embd && x->ne[1] == hc");

    const flat: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, x, hc * b.n_embd, nt);
    const flat_norm: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_rms_norm(ctx, flat, hp.f_norm_rms_eps);
    const mixes: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, hc_fn, flat_norm);
    b.cb(mixes, "hc_mixes", il);

    const scale_pre = view1d(ctx, hc_scale, 1, 0);
    const scale_post = view1d(ctx, hc_scale, 1, 1);
    const base_pre = view1d(ctx, hc_base, hc, 0);
    const base_post = view1d(ctx, hc_base, hc, hc);

    var pre = view2d(ctx, mixes, hc, nt, 0);
    pre = llama.impl.llama_c.ggml_mul(ctx, pre, scale_pre);
    pre = llama.impl.llama_c.ggml_add(ctx, pre, base_pre);
    pre = llama.impl.llama_c.ggml_sigmoid(ctx, pre);
    pre = llama.impl.llama_c.ggml_scale_bias(ctx, pre, 1.0, hp.dsv4_hc_eps);
    b.cb(pre, "hc_pre", il);

    var post = view2d(ctx, mixes, hc, nt, hc);
    post = llama.impl.llama_c.ggml_mul(ctx, post, scale_post);
    post = llama.impl.llama_c.ggml_add(ctx, post, base_post);
    post = llama.impl.llama_c.ggml_sigmoid(ctx, post);
    post = llama.impl.llama_c.ggml_scale(ctx, post, hp.hc_magnitude);
    post = llama.impl.llama_c.ggml_scale_bias(ctx, post, 1.0, hp.dsv4_hc_eps);
    b.cb(post, "hc_post_gate", il);

    return .{ .cur = buildHcReduce(b, x, pre, il), .post = post };
}

/// Ports `llama_model_hy_v4_flash`'s graph's `build_hc_post`
/// (models/hy-v4-flash.cpp:581 @171527522): the block's output spread over
/// the streams by `post` and added to the residual streams. The comb is the
/// identity here: each stream keeps its own residual, hy_v4 has no
/// cross-stream mix.
///
/// Return: `[n_embd, hc, n_tokens]`.
fn buildHcPost(b: *const llama.graph.Builder, x: *llama.impl.llama_c.ggml_tensor, residual: *llama.impl.llama_c.ggml_tensor, post: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const hc: i64 = b.hparams.dsv4_hc_mult;
    const nt = x.ne[1];
    llama.impl.assert(x.ne[0] == b.n_embd, src, 588, "x->ne[0] == n_embd");
    llama.impl.assert(residual.ne[1] == hc, src, 589, "residual->ne[1] == hc");

    if (b.cparams.fused_dsv4_hc_post) {
        const result: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_dsv4_hc_post(ctx, x, residual, post, null);
        b.res.addFusedNode(.{ .op = .dsv4_hc_post, .tensor = result, .il = il });
        return result;
    }

    var out: ?*llama.impl.llama_c.ggml_tensor = null;
    var i: i64 = 0;
    while (i < hc) : (i += 1) {
        const ui: usize = @intCast(i);
        const res_i: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, residual, b.n_embd, nt, residual.nb[2], ui * residual.nb[1]);
        const post_i: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, post, 1, nt, post.nb[1], ui * post.nb[0]);
        var cur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, res_i, llama.impl.llama_c.ggml_mul(ctx, x, post_i));
        cur = llama.impl.llama_c.ggml_reshape_3d(ctx, cur, b.n_embd, 1, nt);
        out = if (out) |o| llama.impl.llama_c.ggml_concat(ctx, o, cur, 1) else cur;
    }

    return out.?;
}

/// Ports `llama_model_hy_v4_flash`'s graph's `build_hc_head`
/// (models/hy-v4-flash.cpp:610 @171527522): the streams reduced to one for
/// the output head.
fn buildHcHead(b: *const llama.graph.Builder, x: *llama.impl.llama_c.ggml_tensor, hc_fn: *llama.impl.llama_c.ggml_tensor, hc_scale: *llama.impl.llama_c.ggml_tensor, hc_base: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const hc: i64 = hp.dsv4_hc_mult;
    const nt = x.ne[2];

    const flat: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, x, hc * b.n_embd, nt);
    const flat_norm: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_rms_norm(ctx, flat, hp.f_norm_rms_eps);
    const mixes: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, hc_fn, flat_norm);
    b.cb(mixes, "hc_head_mixes", -1);

    var pre: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul(ctx, mixes, hc_scale);
    pre = llama.impl.llama_c.ggml_add(ctx, pre, hc_base);
    pre = llama.impl.llama_c.ggml_sigmoid(ctx, pre);
    pre = llama.impl.llama_c.ggml_scale_bias(ctx, pre, 1.0, hp.dsv4_hc_eps);
    b.cb(pre, "hc_head_pre", -1);

    return buildHcReduce(b, x, pre, -1);
}

// -----------------------------------------------------------------------------
// The pooled indexer

/// Ports `llama_model_hy_v4_flash`'s graph's `build_inp_pool`
/// (models/hy-v4-flash.cpp:665 @171527522).
fn buildInpPool(b: *const llama.graph.Builder, inp_attn: *llama.graph.InpAttnKDsaIswa) *InpPool {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const mctx_lid = inp_attn.getDsa().mctx.getLid();

    const kpool: u32 = hp.indexer_kpool;
    const n_pool: i64 = InpPool.nPool(mctx_lid, b.cparams.n_seq_max, kpool);

    const inp = std.heap.c_allocator.create(InpPool) catch oom();
    inp.* = .{ .mctx = mctx_lid, .kpool = kpool };

    inp.pool_idxs = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_I32, kpool, n_pool);
    inp.pool_pos = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, n_pool * hp.nPosPerEmbd());
    inp.pool_mask = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F16, n_pool, b.n_tokens);
    inp.tail_idxs = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_I32, kpool, b.n_tokens);

    llama.impl.llama_c.ggml_set_input(inp.pool_idxs);
    llama.impl.llama_c.ggml_set_input(inp.pool_pos);
    llama.impl.llama_c.ggml_set_input(inp.pool_mask);
    llama.impl.llama_c.ggml_set_input(inp.tail_idxs);

    return b.res.addInput(InpPool, inp);
}

/// Ports `llama_model_hy_v4_flash`'s graph's `build_indexer_rope`
/// (models/hy-v4-flash.cpp:688 @171527522): rotates only the trailing
/// `n_rot` of each indexer head, leaving the head's front untouched.
fn buildIndexerRope(b: *const llama.graph.Builder, x: *llama.impl.llama_c.ggml_tensor, pos: *llama.impl.llama_c.ggml_tensor, n_idx: i64, freq_base: f32, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_rot = b.n_rot;
    const n_nope = n_idx - n_rot;
    llama.impl.assert(n_nope > 0, src, 691, "n_nope > 0");

    const front: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, x, n_nope, x.ne[1], x.ne[2], x.nb[1], x.nb[2], 0);
    var back: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, x, n_rot, x.ne[1], x.ne[2], x.nb[1], x.nb[2], llama.impl.llama_c.ggml_row_size(x.type, n_nope));

    // The same base the layer's own attention uses, so a cparams override
    // reaches the indexer too.
    if (hp.useMrope()) {
        var sections: [4]c_int = hp.rope_sections;

        back = llama.impl.llama_c.ggml_rope_multi(ctx, ropeToNeox(ctx, back), pos, null, @intCast(n_rot), &sections, b.rope_type, b.n_ctx_orig, freq_base, b.freq_scale, b.ext_factor, b.attn_factor, b.beta_fast, b.beta_slow);
    } else {
        back = llama.impl.llama_c.ggml_rope_ext(ctx, llama.impl.llama_c.ggml_cont(ctx, back), pos, null, @intCast(n_rot), b.rope_type, b.n_ctx_orig, freq_base, b.freq_scale, b.ext_factor, b.attn_factor, b.beta_fast, b.beta_slow);
    }
    b.cb(back, "indexer_rope", il);

    return llama.impl.llama_c.ggml_concat(ctx, llama.impl.llama_c.ggml_cont(ctx, front), back, 0);
}

/// Ports `llama_model_hy_v4_flash`'s graph's `build_pool_select`
/// (models/hy-v4-flash.cpp:715 @171527522): the kq_mask of the sparse
/// layer, opened on the best scored pools of the token's sequence plus the
/// token's own pool.
fn buildPoolSelect(
    b: *const llama.graph.Builder,
    cur: *llama.impl.llama_c.ggml_tensor,
    qr: *llama.impl.llama_c.ggml_tensor,
    inp_pos: *llama.impl.llama_c.ggml_tensor,
    freq_base: f32,
    layer: *const llama.model.Layer,
    inp_attn: *llama.graph.InpAttnKDsaIswa,
    inp_pool: *InpPool,
    kq_mask: *llama.impl.llama_c.ggml_tensor,
    il: c_int,
) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_tokens = b.n_tokens;
    const inp_dsa = inp_attn.getDsa();
    const mctx_lid = inp_dsa.mctx.getLid();

    const n_idx_head: i64 = hp.indexer_n_head;
    const n_idx: i64 = hp.indexer_head_size;
    const kpool: i64 = hp.indexer_kpool;
    const n_pool: i64 = inp_pool.pool_idxs.?.ne[1];
    const n_kv: i64 = mctx_lid.getNKv();

    // The query comes from the q lora residual of the main attention.
    var iq = b.buildLoraMm(layer.indexer_attn_q_b.?, qr, null);
    iq = llama.impl.llama_c.ggml_reshape_3d(ctx, iq, n_idx, n_idx_head, n_tokens);
    iq = buildIndexerRope(b, iq, inp_pos, n_idx, freq_base, il);
    b.cb(iq, "indexer_q", il);

    // Key side: a weight-only RMSNorm, unlike glm5-next's LayerNorm with a
    // bias this model lacks.
    var ik = b.buildLoraMm(layer.indexer_attn_k.?, cur, null);
    ik = b.buildNorm(ik, layer.indexer_k_norm, null, .rms, il);
    b.cb(ik, "indexer_k", il);

    // The value and the gate are linear in the token's key, so the cache
    // holds them and the pools are built from them.
    const iv = b.buildLoraMm(layer.indexer_kpool_value.?, ik, null);
    const ig = b.buildLoraMm(layer.indexer_kpool_gate.?, ik, null);
    b.cb(ig, "indexer_gate", il);

    const packed_: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, llama.impl.llama_c.ggml_concat(ctx, iv, ig, 0), 2 * n_idx, 1, n_tokens);
    llama.impl.llama_c.ggml_build_forward_expand(b.gf, mctx_lid.cpyK(ctx, packed_, inp_dsa.getKIdxsLid(), il));

    // The members of every pool, from the cache this ubatch just wrote to.
    var k_lid = mctx_lid.getK(ctx, il);
    llama.impl.assert(k_lid.ne[0] == 2 * n_idx and k_lid.ne[1] == 1 and k_lid.ne[2] == n_kv and k_lid.ne[3] == 1, src, 750, "k_lid->ne[0] == 2*n_idx && k_lid->ne[1] == 1 && k_lid->ne[2] == n_kv && k_lid->ne[3] == 1");
    k_lid = llama.impl.llama_c.ggml_view_2d(ctx, k_lid, 2 * n_idx, n_kv, k_lid.nb[2], 0);

    var rows: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_get_rows(ctx, k_lid, llama.impl.llama_c.ggml_reshape_1d(ctx, inp_pool.pool_idxs, kpool * n_pool));
    rows = llama.impl.llama_c.ggml_reshape_3d(ctx, rows, 2 * n_idx, kpool, n_pool);

    var pv: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, rows, n_idx, kpool, n_pool, rows.nb[1], rows.nb[2], 0);
    const pg: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, rows, n_idx, kpool, n_pool, rows.nb[1], rows.nb[2], llama.impl.llama_c.ggml_row_size(rows.type, n_idx));

    // A per channel softmax over the members of the gate plus the member's
    // position bias, then the weighted sum of the values.
    var logits: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, pg, layer.indexer_kpool_ape);
    logits = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, logits, 1, 0, 2, 3)); // [kpool, n_idx, n_pool]
    // The pool axis folded into rows: soft_max maps ne[2] to a CUDA
    // gridDim.y that caps at 65535.
    var probs: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_soft_max(ctx, llama.impl.llama_c.ggml_reshape_2d(ctx, logits, kpool, n_idx * n_pool));
    probs = llama.impl.llama_c.ggml_reshape_3d(ctx, probs, kpool, n_idx, n_pool);

    pv = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_permute(ctx, pv, 1, 0, 2, 3));
    var pooled: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_sum_rows(ctx, llama.impl.llama_c.ggml_mul(ctx, probs, pv)); // [1, n_idx, n_pool]
    pooled = llama.impl.llama_c.ggml_reshape_2d(ctx, pooled, n_idx, n_pool);

    // The pooled key is normed, then rotated at the position of its first
    // member.
    pooled = b.buildNorm(pooled, layer.indexer_comp_norm, null, .rms, il);
    pooled = buildIndexerRope(b, llama.impl.llama_c.ggml_reshape_3d(ctx, pooled, n_idx, 1, n_pool), inp_pool.pool_pos.?, n_idx, freq_base, il);
    b.cb(pooled, "indexer_pool_k", il);

    var weights = b.buildLoraMm(layer.indexer_proj.?, cur, null);
    weights = llama.impl.llama_c.ggml_scale(ctx, weights, 1.0 / stdlib.libm.sqrtfInt(n_idx * n_idx_head));
    b.cb(weights, "indexer_weights", il);

    const score: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_lightning_indexer(ctx, iq, pooled, weights, inp_pool.pool_mask);
    b.cb(score, "indexer_score", il);

    // The token's own pool is always kept, so it does not take a pick.
    const n_top_pool: i64 = @min(n_pool, @divTrunc(@as(i64, hp.indexer_top_k), kpool) - @intFromBool(hp.indexer_kpool_select_tail));
    const top_k: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_top_k(ctx, score, @intCast(n_top_pool)); // [n_top_pool, n_tokens], unordered

    const tail: ?*llama.impl.llama_c.ggml_tensor = if (hp.indexer_kpool_select_tail) inp_pool.tail_idxs else null;

    if (b.cparams.fused_top_k_mask) {
        // A pick scored -inf (another sequence, a later or unused pool) is
        // dropped.
        const sel: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_top_k_mask(ctx, kq_mask, top_k, score, inp_pool.pool_idxs, tail);
        b.res.addFusedNode(.{ .op = .top_k_mask, .tensor = sel, .il = il });
        b.cb(sel, "indexer_sel", il);

        return sel;
    }

    // Without the fused op, the picks are expanded to their cells. A pick
    // scored -inf is only taken once every visible pool is, so its cells are
    // either hidden by the kq_mask or already kept.
    var cells: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_get_rows(ctx, inp_pool.pool_idxs, llama.impl.llama_c.ggml_reshape_1d(ctx, llama.impl.llama_c.ggml_cont(ctx, top_k), n_top_pool * n_tokens)); // [kpool, n_top_pool*n_tokens]
    cells = llama.impl.llama_c.ggml_reshape_2d(ctx, cells, kpool * n_top_pool, n_tokens);
    if (tail) |t| {
        cells = llama.impl.llama_c.ggml_concat(ctx, cells, t, 0);
    }

    const sel = b.buildTopKMask(kq_mask, cells, il);
    b.cb(sel, "indexer_sel", il);

    return sel;
}

// -----------------------------------------------------------------------------
// Attention and MoE

/// Ports `llama_model_hy_v4_flash`'s graph's `build_attention`
/// (models/hy-v4-flash.cpp:813 @171527522): gated MLA as MQA, over the SWA
/// cache on the sliding-window layers and over the cells of the picked
/// pools on the sparse ones.
fn buildAttention(b: *const llama.graph.Builder, model: *const llama.model.Model, inp_attn: *llama.graph.InpAttnKDsaIswa, inp_pool: *InpPool, cur: *llama.impl.llama_c.ggml_tensor, inp_pos: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const uil: u32 = @intCast(il);
    const layer = &model.layers[uil];
    const n_tokens = b.n_tokens;

    const n_head_l: i64 = hp.nHead(uil);
    const n_head_lu: usize = @intCast(n_head_l);
    const n_embd_head_k: i64 = hp.nEmbdHeadKMla();
    const n_embd_head_qk_rope: i64 = hp.nRot(0);
    const n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const kv_lora_rank: u32 = hp.n_lora_kv;

    const kq_scale: f32 = 1.0 / stdlib.libm.sqrtfInt(n_embd_head_k);
    const freq_base_l = model.getRopeFreqBase(b.cparams, uil);

    var qr = b.buildLoraMm(layer.wq_a.?, cur, null);
    qr = b.buildNorm(qr, layer.attn_q_a_norm, null, .rms, il);
    b.cb(qr, "q_resid", il);

    const q = b.buildLoraMm(layer.wq_b.?, qr, null);

    var q_nope: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, q, n_embd_head_qk_nope, n_head_l, n_tokens, llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_k), llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_k) * n_head_lu, 0);
    var q_pe: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, q, n_embd_head_qk_rope, n_head_l, n_tokens, llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_k), llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_k) * n_head_lu, llama.impl.llama_c.ggml_row_size(q.type, n_embd_head_qk_nope));

    const kv_cmpr_pe = b.buildLoraMm(layer.wkv_a_mqa.?, cur, null);
    var kv_cmpr: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_2d(ctx, kv_cmpr_pe, kv_lora_rank, n_tokens, llama.impl.llama_c.ggml_row_size(kv_cmpr_pe.type, kv_lora_rank + n_embd_head_qk_rope), 0);
    var k_pe: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_3d(ctx, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens, llama.impl.llama_c.ggml_row_size(kv_cmpr_pe.type, kv_lora_rank + n_embd_head_qk_rope), llama.impl.llama_c.ggml_row_size(kv_cmpr_pe.type, kv_lora_rank + n_embd_head_qk_rope), llama.impl.llama_c.ggml_row_size(kv_cmpr_pe.type, kv_lora_rank));

    if (hp.useMrope()) {
        q_pe = ropeToNeox(ctx, q_pe);
        k_pe = ropeToNeox(ctx, k_pe);
    }
    q_pe = b.buildRope(q_pe, inp_pos, il);
    b.cb(q_pe, "q_pe", il);
    k_pe = b.buildRope(k_pe, inp_pos, il);
    b.cb(k_pe, "k_pe", il);

    kv_cmpr = b.buildNorm(kv_cmpr, layer.attn_kv_a_norm, null, .rms, il);
    b.cb(kv_cmpr, "kv_cmpr", il);

    q_nope = llama.impl.llama_c.ggml_permute(ctx, q_nope, 0, 2, 1, 3);
    var q_nope_absorbed: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_mul_mat(ctx, layer.wk_b, q_nope);
    q_nope_absorbed = llama.impl.llama_c.ggml_permute(ctx, q_nope_absorbed, 0, 2, 1, 3);

    // The rope goes last so `build_rope_shift()` can shift the cache in
    // place.
    const Qcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, q_nope_absorbed, q_pe, 0);

    kv_cmpr = llama.impl.llama_c.ggml_reshape_3d(ctx, kv_cmpr, kv_lora_rank, 1, n_tokens);
    const Kcur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_concat(ctx, kv_cmpr, k_pe, 0);
    const Vcur = kv_cmpr;

    var attn: *llama.impl.llama_c.ggml_tensor = undefined;

    if (hp.isSwa(uil)) {
        attn = b.buildAttn(inp_attn.getSwa(), null, null, null, Qcur, Kcur, Vcur, null, layer.attn_sinks, layer.wv_b, kq_scale, il);
    } else {
        // As `build_attn` of the DSA input, with the cells of the picked
        // pools instead of a top-k of cells.
        const inp_dsa = inp_attn.getDsa();
        const mctx_mla = inp_dsa.mctx.getMla();

        llama.impl.llama_c.ggml_build_forward_expand(b.gf, Qcur);
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, Vcur);
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, Kcur);
        llama.impl.llama_c.ggml_build_forward_expand(b.gf, mctx_mla.cpyK(ctx, Kcur, inp_dsa.getKIdxsMla(), il));

        const sel = buildPoolSelect(b, cur, qr, inp_pos, freq_base_l, layer, inp_attn, inp_pool, inp_dsa.self_attn_mask_mla.raw.?, il);

        const n_sel: i64 = hp.indexer_top_k;

        const k = mctx_mla.getK(ctx, il);
        const v: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_view_4d(ctx, k, kv_lora_rank, k.ne[1], k.ne[2], k.ne[3], k.nb[1], k.nb[2], k.nb[3], 0);

        attn = b.buildAttnMha(Qcur, k, v, null, sel, null, layer.attn_sinks, layer.wv_b, n_sel, kq_scale, il);
    }
    b.cb(attn, "attn_kqv", il);

    var gate = b.buildLoraMm(layer.wqkv_gate.?, cur, null);
    gate = llama.impl.llama_c.ggml_sigmoid(ctx, gate);
    attn = llama.impl.llama_c.ggml_mul(ctx, attn, gate);
    b.cb(attn, "attn_gated", il);

    var out = b.buildLoraMm(layer.wo.?, attn, null);
    out = b.buildNorm(out, layer.attn_post_norm, null, .rms, il);
    b.cb(out, "attn_out", il);

    return out;
}

/// Ports `llama_model_hy_v4_flash`'s graph's `build_latent_moe`
/// (models/hy-v4-flash.cpp:914 @171527522): the routed experts run at
/// `n_expert_latent`, the router and the shared expert at `n_embd`.
fn buildLatentMoe(b: *const llama.graph.Builder, model: *const llama.model.Model, cur: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const layer = &model.layers[@intCast(il)];

    // The router scores the full-width input, the experts take the latent
    // one.
    const logits = b.buildLoraMm(layer.ffn_gate_inp.?, cur, null);
    b.cb(logits, "ffn_moe_logits", il);

    const routed_in = if (layer.ffn_routed_down) |w| b.buildLoraMm(w, cur, null) else cur;

    var moe_out = b.buildMoeFfn(routed_in, .{
        .gate_inp = null,
        .up_exps = layer.ffn_up_exps,
        .gate_exps = layer.ffn_gate_exps,
        .down_exps = layer.ffn_down_exps.?,
        .exp_probs_b = layer.ffn_exp_probs_b,
        .n_expert = b.n_expert,
        .n_expert_used = b.n_expert_used,
        .type_op = .silu,
        .norm_w = hp.expert_weights_norm,
        .w_scale = hp.expert_weights_scale,
        .gating_op = @fromBackingInt(@intCast(hp.expert_gating_func)),
        .probs_in = logits,
    }, il);
    b.cb(moe_out, "ffn_moe_out", il);

    if (layer.ffn_routed_up) |w| {
        moe_out = b.buildLoraMm(w, moe_out, null);
        b.cb(moe_out, "ffn_moe_up", il);
    }

    const shexp = b.buildFfn(cur, layer.ffn_up_shexp, null, null, layer.ffn_gate_shexp, null, null, layer.ffn_down_shexp, null, null, null, .silu, .par, il);
    b.cb(shexp, "ffn_shexp", il);

    return llama.impl.llama_c.ggml_add(ctx, moe_out, shexp);
}

// -----------------------------------------------------------------------------
// The graph

/// Ports the constructor of `llama_model_hy_v4_flash`'s `graph`
/// (models/hy-v4-flash.cpp:957 @171527522).
fn buildGraph(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const hc: i64 = hp.dsv4_hc_mult;
    const n_tokens = b.n_tokens;

    var cur: *llama.impl.llama_c.ggml_tensor = undefined;

    var inp_pos = b.buildInpPos();
    if (hp.useMrope()) {
        inp_pos = mropePos(ctx, inp_pos, n_tokens);
    }

    // The sparse layers are in the DSA cache with their indexer, the
    // sliding-window layers in the SWA cache.
    const inp_attn = b.buildAttnInpKDsaIswa();

    const inp_pool = buildInpPool(b, inp_attn);

    const inp_out_ids = b.buildInpOutIds();

    // The Engram gathers go before the token embeddings, so the mixed embd
    // copies after them land on the GPU and the host split keeps only small
    // single threaded lookups.
    const inp_eng = std.heap.c_allocator.create(InpEngram) catch oom();
    inp_eng.* = .{ .model = model, .mctx = inp_attn.getDsa().mctx.getMla() };
    var engram_rows: std.ArrayList(*llama.impl.llama_c.ggml_tensor) = .empty;
    defer engram_rows.deinit(std.heap.c_allocator);
    var engram_valid: std.ArrayList(*llama.impl.llama_c.ggml_tensor) = .empty;
    defer engram_valid.deinit(std.heap.c_allocator);
    {
        var il: c_int = 0;
        while (b.ubatch.token != null and hp.ple_n_heads > 0 and il < b.n_layer) : (il += 1) {
            if (!hp.isPle(@intCast(il))) {
                continue;
            }
            const n_cols: i64 = hp.ple_n_heads;

            var name_buf: [64]u8 = undefined;

            const ids: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, n_cols * n_tokens);
            llama.impl.llama_c.ggml_set_input(ids);
            const ids_name = std.fmt.bufPrintSentinel(&name_buf, "engram_ids-{d}", .{il}, 0) catch unreachable;
            _ = llama.impl.llama_c.ggml_set_name(ids, ids_name.ptr);
            inp_eng.engram_ids.append(std.heap.c_allocator, ids) catch oom();

            const valid: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_cols * n_tokens);
            llama.impl.llama_c.ggml_set_input(valid);
            const valid_name = std.fmt.bufPrintSentinel(&name_buf, "engram_valid-{d}", .{il}, 0) catch unreachable;
            _ = llama.impl.llama_c.ggml_set_name(valid, valid_name.ptr);
            inp_eng.engram_valid.append(std.heap.c_allocator, valid) catch oom();
            engram_valid.append(std.heap.c_allocator, valid) catch oom();

            var rows: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_get_rows(ctx, model.per_layer_tok_embd, ids);
            rows = llama.impl.llama_c.ggml_reshape_3d(ctx, rows, hp.ple_head_dim, n_cols, n_tokens);
            b.cb(rows, "engram_rows", il);
            llama.impl.llama_c.ggml_build_forward_expand(b.gf, rows);
            engram_rows.append(std.heap.c_allocator, rows) catch oom();
        }
    }
    _ = b.res.addInput(InpEngram, inp_eng);

    const inp = b.buildInpEmbd(model.tok_embd.?);

    // One embedding feeds hc parallel residual streams.
    var inpL: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_3d(ctx, inp, b.n_embd, 1, n_tokens);
    inpL = llama.impl.llama_c.ggml_repeat_4d(ctx, inpL, b.n_embd, hc, n_tokens, 1);
    b.cb(inpL, "hc_init", -1);

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];

        // Engram writes into the streams before the attention pre-mix reads
        // them.
        const e = engramIndex(model, il);
        if (e >= 0 and engram_rows.items.len > 0) {
            inpL = buildEngram(b, model, inpL, engram_rows.items[@intCast(e)], engram_valid.items[@intCast(e)], il);
            b.cb(inpL, "engram_out", il);
        }

        var residual = inpL;
        const attn_hc = buildHcPre(b, inpL, layer.hc_attn_fn.?, layer.hc_attn_scale.?, layer.hc_attn_base.?, il);
        cur = b.buildNorm(attn_hc.cur, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        cur = buildAttention(b, model, inp_attn, inp_pool, cur, inp_pos, il);

        inpL = buildHcPost(b, cur, residual, attn_hc.post, il);
        b.cb(inpL, "hc_attn_out", il);

        residual = inpL;
        const ffn_hc = buildHcPre(b, inpL, layer.hc_ffn_fn.?, layer.hc_ffn_scale.?, layer.hc_ffn_base.?, il);
        cur = b.buildNorm(ffn_hc.cur, layer.ffn_norm, null, .rms, il);
        b.cb(cur, "ffn_norm", il);

        if (@as(u32, @intCast(il)) < hp.n_layer_dense_lead) {
            cur = b.buildFfn(cur, layer.ffn_up, null, null, layer.ffn_gate, null, null, layer.ffn_down, null, null, null, .silu, .par, il);
        } else {
            cur = buildLatentMoe(b, model, cur, il);
        }

        cur = b.buildNorm(cur, layer.ffn_post_norm, null, .rms, il);
        b.cb(cur, "ffn_out", il);

        inpL = buildHcPost(b, cur, residual, ffn_hc.post, il);
        b.cb(inpL, "l_out", il);
    }

    // The output rows are pruned after all streams, or after the nextn state
    // when it needs every row.
    if (b.cropBeforeNextn(inp_out_ids)) {
        var flat: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_reshape_2d(ctx, inpL, b.n_embd * hc, n_tokens);
        flat = llama.impl.llama_c.ggml_get_rows(ctx, flat, inp_out_ids);
        inpL = llama.impl.llama_c.ggml_reshape_3d(ctx, flat, b.n_embd, hc, b.n_outputs);
    }

    cur = buildHcHead(b, inpL, model.hc_head_fn.?, model.hc_head_scale.?, model.hc_head_base.?);
    b.cb(cur, "hc_head", -1);

    cur = b.buildNorm(cur, model.output_norm, null, .rms, -1);

    // The draft block reads this state through its hnorm.
    b.cb(cur, "h_nextn", -1);
    b.res.t_h_nextn = cur;

    if (b.cropAfterNextn(inp_out_ids)) {
        cur = llama.impl.llama_c.ggml_get_rows(ctx, cur, inp_out_ids);
    }
    b.cb(cur, "result_norm", -1);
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
