//! Building a model's compute graph for one ubatch, and feeding it.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-graph.h` -- the graph enums, `llama_cross`,
//!   `llm_graph_input_i` and the inputs below, `llm_graph_params`,
//!   `llm_graph_result` and `llm_graph_context`
//! - `llama.cpp/src/llama-graph.cpp` -- their bodies, for the inputs and
//!   builders the ported architectures reach, and
//!   `llama_relative_position_bucket`
//! - `llama.cpp/src/llama-impl.h` -- `llama_mul_mat_hadamard`
//!
//! All at v1.1.1 (`1579b0254`).
//!
//! # Scope
//!
//! The C++ has an input class and a `build_attn` overload for every kind of
//! memory; here are the ones a KV cache, a recurrent memory and their
//! hybrid need -- `embd`, `embd_h`, `pos`, `out_ids`, `mean`, `cls`, `rs`,
//! `attn_kv`, `mem_hybrid` and `sampling` -- with the shared builders over
//! them. The SWA, DSA, MSA and DeepSeek-V4 variants, the relative-position
//! hybrid iSWA input (Inkling) and the benchmark-only random MoE ids come
//! with the architectures and options that use them.
//!
//! # Inputs are an interface
//!
//! `llm_graph_input_i` is an abstract base the result owns a list of. Here
//! an input is a pointer and a table of three functions; `Input.of` builds
//! the table from a type's own `setInput`, `canReuse` and `destroy`.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");

fn oom() noreturn {
    mod.impl.abort("llama-graph.cpp", 0, "out of memory");
}

/// `LLAMA_MAX_LAYERS` (llama-hparams.h:11 @1579b0254).
/// Mirrors `llm_graph_type` (llama-graph.h:43 @1579b0254).
pub const GraphType = enum(c_int) {
    default,
    encoder,
    decoder,
    decoder_mtp,
};

/// Mirrors `llm_fused_op` (llama-graph.h:50 @1579b0254).
pub const FusedOp = enum(c_int) {
    flash_attn,
    flash_attn_kv_rows,
    dsv4_hc_pre,
    dsv4_hc_comb,
    dsv4_hc_post,
    top_k_mask,
};

/// Mirrors `llm_ffn_op_type` (llama-graph.h:59 @1579b0254).
pub const FfnOp = enum(c_int) {
    none = 0,
    silu,
    gelu,
    gelu_erf,
    relu,
    relu_sqr,
    swiglu,
    geglu,
    geglu_erf,
    reglu,
    swiglu_oai_moe,
    situ,
};

/// Mirrors `llm_ffn_gate_type` (llama-graph.h:74 @1579b0254).
pub const FfnGate = enum(c_int) {
    seq,
    par,
};

/// Mirrors `llm_norm_type` (llama-graph.h:79 @1579b0254).
pub const NormType = enum(c_int) {
    norm,
    rms,
    group,
};

/// Mirrors `llama_cross` (llama-graph.h:86 @1579b0254): the encoder's
/// output, for a decoder's cross-attention.
pub const Cross = struct {
    n_embd: i64 = 0,
    n_enc: i64 = 0,
    /// The encoder's output embeddings, copied to host memory -- the C++'s
    /// TODO: this needs more work to be correct
    /// (https://github.com/ggml-org/llama.cpp/pull/11213#discussion_r1969892524).
    v_embd: std.ArrayList(f32) = .empty,
    /// Per encoder token, the sequences it belongs to, which the decoder's
    /// cross-attention mask is built from. The C++'s `std::set`, kept
    /// sorted; only membership is ever asked.
    seq_ids_enc: std.ArrayList(std.ArrayList(i32)) = .empty,

    pub fn deinit(self: *Cross) void {
        self.v_embd.deinit(std.heap.c_allocator);
        for (self.seq_ids_enc.items) |*s| s.deinit(std.heap.c_allocator);
        self.seq_ids_enc.deinit(std.heap.c_allocator);
    }

    /// Whether encoder token `j` belongs to `seq_id`.
    pub fn hasSeq(self: *const Cross, j: usize, seq_id: i32) bool {
        return std.sort.binarySearch(i32, self.seq_ids_enc.items[j].items, seq_id, struct {
            fn order(ctx: i32, x: i32) std.math.Order {
                return std.math.order(ctx, x);
            }
        }.order) != null;
    }

    /// `seq_ids_enc[j].insert(seq_id)`.
    pub fn insertSeq(self: *Cross, j: usize, seq_id: i32) void {
        const set = &self.seq_ids_enc.items[j];
        var at: usize = 0;
        while (at < set.items.len and set.items[at] < seq_id) at += 1;
        if (at < set.items.len and set.items[at] == seq_id) return;
        set.insert(std.heap.c_allocator, at, seq_id) catch oom();
    }
};

// -----------------------------------------------------------------------------
// Inputs

/// Mirrors `llm_graph_input_i` (llama-graph.h:108 @1579b0254).
pub const Input = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        setInput: *const fn (ptr: *anyopaque, ubatch: ?*const mod.batch.Ubatch) void,
        canReuse: *const fn (ptr: *anyopaque, params: *const Params) bool,
        destroy: *const fn (ptr: *anyopaque) void,
    };

    /// The interface over a heap-allocated `T`. `T` provides
    /// `setInput(*T, ?*const Ubatch)` and may provide
    /// `canReuse(*T, *const Params) bool`; without it, the base's answer
    /// is false.
    pub fn of(comptime T: type, p: *T) Input {
        const Gen = struct {
            fn setInput(ptr: *anyopaque, ubatch: ?*const mod.batch.Ubatch) void {
                T.setInput(@ptrCast(@alignCast(ptr)), ubatch);
            }
            fn canReuse(ptr: *anyopaque, params: *const Params) bool {
                if (@hasDecl(T, "canReuse")) return T.canReuse(@ptrCast(@alignCast(ptr)), params);
                return false;
            }
            fn destroy(ptr: *anyopaque) void {
                const self: *T = @ptrCast(@alignCast(ptr));
                if (@hasDecl(T, "deinit")) self.deinit();
                std.heap.c_allocator.destroy(self);
            }
            const vtable: VTable = .{ .setInput = setInput, .canReuse = canReuse, .destroy = destroy };
        };
        return .{ .ptr = p, .vtable = &Gen.vtable };
    }
};

/// Mirrors `llm_attn_mask` (llama-graph.h:382 @1579b0254): a KQ mask and
/// the optional per-sequence cell rows of a unified cache
/// (`ggml_flash_attn_ext_rows`). The mask has two shapes:
/// `[n_kv_rows, n_batch/n_slices, 1, n_slices]` with `rows`, and
/// `[n_kv, n_batch/n_stream, 1, n_stream]` without.
pub const AttnMask = struct {
    raw: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_kv_rows, n_slices]`.
    rows: ?*mod.impl.llama_c.ggml_tensor = null,
    n_kv: u32 = 0,
    /// Fill every token of a sequence with the mask row of its first token
    /// (DSpark's draft blocks).
    block_uniform: bool = false,
};

/// `LLAMA_GRAPH_INPUT_DEBUG`, read in `llm_graph_input_i`'s constructor
/// (llama-graph.h:108 @1579b0254).
fn inputDebug() c_int {
    const v = stdlib.env.getenv("LLAMA_GRAPH_INPUT_DEBUG") orelse return 0;
    return stdlib.num.atoiC(v);
}

/// Ports `llm_graph_input_embd` (llama-graph.h:134 @1579b0254).
pub const InpEmbd = struct {
    /// I32 `[n_batch]`.
    tokens: ?*mod.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_embd, n_batch]`.
    embd: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_tok_rows]`, the mixed path: the token rows' ids.
    mixed_tokens: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I64 `[n_tok_rows]`, the mixed path: the token rows' batch indices.
    mixed_slots: ?*mod.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_embd, n_batch]`, the mixed path: the embedding rows, the
    /// token rows overwritten.
    mixed_embd: ?*mod.impl.llama_c.ggml_tensor = null,
    /// F32 `[1, n_batch]`: `scale_tok` for a token row, 1 for an embedding.
    scale_rows: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_batch]`, the embedding row path: rows of `ctx_other`'s layer
    /// input device buffer.
    embd_rows: ?*mod.impl.llama_c.ggml_tensor = null,

    scale_tok: f32 = 1.0,

    n_embd: i64,

    /// Ports `llm_graph_input_embd`'s `set_input` (llama-graph.cpp:136 @1579b0254).
    pub fn setInput(self: *InpEmbd, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        if (ubatch.token != null) {
            const n_tokens: usize = ubatch.n_tokens;
            mod.impl.llama_c.ggml_backend_tensor_set(self.tokens, ubatch.token, 0, n_tokens * mod.impl.llama_c.ggml_element_size(self.tokens));
        }

        if (ubatch.embd_row != null and self.embd_rows != null) {
            const n_tokens: usize = ubatch.n_tokens;
            mod.impl.llama_c.ggml_backend_tensor_set(self.embd_rows, ubatch.embd_row, 0, n_tokens * mod.impl.llama_c.ggml_element_size(self.embd_rows));
        }
        if (ubatch.embd != null and self.embd != null and !ubatch.isMixed()) {
            mod.impl.assert(self.n_embd == self.embd.?.ne[0], "llama-graph.cpp", 150, "n_embd == embd->ne[0]");
            const n_tokens: usize = ubatch.n_tokens;
            mod.impl.llama_c.ggml_backend_tensor_set(self.embd, ubatch.embd, 0, n_tokens * @as(usize, @intCast(self.n_embd)) * mod.impl.llama_c.ggml_element_size(self.embd));
        }

        if (ubatch.isMixed() and self.embd != null) {
            mod.impl.assert(self.mixed_tokens != null and self.mixed_slots != null and self.mixed_embd != null, "llama-graph.cpp", 158, "mixed_tokens && mixed_slots && mixed_embd && \"mixed token/embd ubatch is not supported here\"");

            var ids: std.ArrayList(i32) = .empty;
            defer ids.deinit(std.heap.c_allocator);
            var slots: std.ArrayList(i64) = .empty;
            defer slots.deinit(std.heap.c_allocator);
            for (0..ubatch.n_tokens) |i| {
                if (ubatch.type[i] == 0) {
                    ids.append(std.heap.c_allocator, ubatch.token[i]) catch oom();
                    slots.append(std.heap.c_allocator, @intCast(i)) catch oom();
                }
            }
            mod.impl.assert(@as(i64, @intCast(ids.items.len)) == self.mixed_tokens.?.ne[0], "llama-graph.cpp", 168, "(int64_t) ids.size() == mixed_tokens->ne[0]");
            mod.impl.assert(self.n_embd == self.mixed_embd.?.ne[0], "llama-graph.cpp", 169, "n_embd == mixed_embd->ne[0]");

            mod.impl.llama_c.ggml_backend_tensor_set(self.mixed_tokens, if (ids.items.len == 0) null else ids.items.ptr, 0, mod.impl.llama_c.ggml_nbytes(self.mixed_tokens));
            mod.impl.llama_c.ggml_backend_tensor_set(self.mixed_slots, if (slots.items.len == 0) null else slots.items.ptr, 0, mod.impl.llama_c.ggml_nbytes(self.mixed_slots));
            mod.impl.llama_c.ggml_backend_tensor_set(self.mixed_embd, ubatch.embd, 0, mod.impl.llama_c.ggml_nbytes(self.mixed_embd));
        }

        if (self.scale_rows != null) {
            const n_tokens: usize = ubatch.n_tokens;

            const data = std.heap.c_allocator.alloc(f32, n_tokens) catch oom();
            defer std.heap.c_allocator.free(data);
            for (0..n_tokens) |i| {
                const is_embd = ubatch.token == null or (ubatch.isMixed() and ubatch.type[i] != 0);
                data[i] = if (is_embd) 1.0 else self.scale_tok;
            }
            mod.impl.llama_c.ggml_backend_tensor_set(self.scale_rows, data.ptr, 0, mod.impl.llama_c.ggml_nbytes(self.scale_rows));
        }
    }

    /// Ports `llm_graph_input_embd`'s `can_reuse` (llama-graph.cpp:200 @1579b0254).
    pub fn canReuse(self: *InpEmbd, params: *const Params) bool {
        var res = true;
        res = res and ((params.ubatch.token == null) or (self.tokens != null and self.tokens.?.ne[0] == params.ubatch.n_tokens));
        res = res and ((params.ubatch.embd == null) or (self.embd != null and self.embd.?.ne[1] == params.ubatch.n_tokens));
        res = res and ((self.mixed_tokens == null) or self.mixed_tokens.?.ne[0] == nTokRows(&params.ubatch));
        res = res and ((self.mixed_embd == null) or self.mixed_embd.?.ne[1] == params.ubatch.n_tokens);
        res = res and ((self.scale_rows == null) or self.scale_rows.?.ne[1] == params.ubatch.n_tokens);
        res = res and ((params.ubatch.embd_row == null) or (self.embd_rows != null and self.embd_rows.?.ne[0] == params.ubatch.n_tokens));
        return res;
    }
};

/// Ports `llm_graph_input_batch_idxs` (llama-graph.h:176 @1579b0254): the
/// original batch index of each ubatch token, the destination rows of a
/// `set_rows`.
pub const InpBatchIdxs = struct {
    /// I64 `[n_batch]`.
    idxs: ?*mod.impl.llama_c.ggml_tensor = null,

    /// Ports `llm_graph_input_batch_idxs`'s `set_input` (llama-graph.cpp:254 @1579b0254).
    pub fn setInput(self: *InpBatchIdxs, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const n_tokens: usize = ubatch.n_tokens;

        mod.impl.assert(ubatch.data != null and ubatch.data.?.batch_idxs.items.len == n_tokens, "llama-graph.cpp", 257, "ubatch->data && ubatch->data->batch_idxs.size() == (size_t) n_tokens");
        const t = self.idxs.?;
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(t.buffer), "llama-graph.cpp", 258, "ggml_backend_buffer_is_host(idxs->buffer)");

        const data: [*]i64 = @ptrCast(@alignCast(t.data));
        for (0..n_tokens) |i| {
            data[i] = ubatch.data.?.batch_idxs.items[i];
        }
    }

    /// Ports `llm_graph_input_batch_idxs`'s `can_reuse` (llama-graph.cpp:266 @1579b0254).
    pub fn canReuse(self: *InpBatchIdxs, params: *const Params) bool {
        return self.idxs.?.ne[0] == params.ubatch.n_tokens;
    }
};

/// Ports `llm_graph_n_tok_rows` (llama-graph.cpp:189 @1579b0254): the token
/// rows of the mixed path; a ubatch that is not mixed is sized for the
/// worst case, all of them.
fn nTokRows(ubatch: *const mod.batch.Ubatch) i64 {
    if (!ubatch.isMixed()) {
        return ubatch.n_tokens;
    }
    var n: i64 = 0;
    for (0..ubatch.n_tokens) |i| {
        n += @intFromBool(ubatch.type[i] == 0);
    }
    return n;
}

/// Ports `llm_graph_input_embd_h` (llama-graph.h:157 @1579b0254): the MTP
/// head's token embeddings, and the hidden states fed from the ubatch's
/// `embd_state` or gathered from `ctx_state_src`'s `h_nextn` device buffer.
pub const InpEmbdH = struct {
    tokens: ?*mod.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_embd, n_batch]`.
    embd: ?*mod.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_embd_state, n_batch]`, the host input or the rows gathered
    /// with `h_rows`.
    h: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_batch]`, rows of the `h_nextn` device buffer of
    /// `ctx_state_src`, null on the host path.
    h_rows: ?*mod.impl.llama_c.ggml_tensor = null,
    n_embd: i64,
    n_embd_state: i64,

    /// Ports `llm_graph_input_embd_h`'s `set_input` (llama-graph.cpp:213 @1579b0254).
    pub fn setInput(self: *InpEmbdH, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        ubatch.assertEmbdOrToken("llama-graph.cpp", 214);
        const n_tokens: usize = ubatch.n_tokens;
        const n_embd: usize = @intCast(self.n_embd);
        if (ubatch.token != null) {
            mod.impl.llama_c.ggml_backend_tensor_set(self.tokens, ubatch.token, 0, n_tokens * mod.impl.llama_c.ggml_element_size(self.tokens));
        } else {
            // Multimodal embeddings come through here.
            mod.impl.assert(ubatch.embd != null, "llama-graph.cpp", 222, "ubatch->embd");
            mod.impl.assert(self.n_embd == self.embd.?.ne[0], "llama-graph.cpp", 223, "n_embd == embd->ne[0]");
            mod.impl.llama_c.ggml_backend_tensor_set(self.embd, ubatch.embd, 0, n_tokens * n_embd * mod.impl.llama_c.ggml_element_size(self.embd));
        }

        if (self.h_rows) |h_rows| {
            mod.impl.assert(ubatch.data != null and ubatch.data.?.embd_state_row.items.len == n_tokens, "llama-graph.cpp", 229, "ubatch->data && ubatch->data->embd_state_row.size() == (size_t) n_tokens");
            mod.impl.llama_c.ggml_backend_tensor_set(h_rows, ubatch.data.?.embd_state_row.items.ptr, 0, n_tokens * mod.impl.llama_c.ggml_element_size(h_rows));
            return;
        }

        mod.impl.assert(ubatch.embd_state != null, "llama-graph.cpp", 234, "ubatch->embd_state && \"this graph requires a state embedding, see llama_batch_ext_set_embd_state()\"");
        mod.impl.assert(self.n_embd_state == self.h.?.ne[0], "llama-graph.cpp", 235, "n_embd_state == h->ne[0]");

        const n_embd_state: usize = @intCast(self.n_embd_state);
        mod.impl.llama_c.ggml_backend_tensor_set(self.h, ubatch.embd_state, 0, n_tokens * n_embd_state * mod.impl.llama_c.ggml_element_size(self.h));
    }

    /// Ports `llm_graph_input_embd_h`'s `can_reuse` (llama-graph.cpp:240 @1579b0254).
    pub fn canReuse(self: *InpEmbdH, params: *const Params) bool {
        var res = true;
        res = res and ((params.ubatch.token == null) or (self.tokens != null and self.tokens.?.ne[0] == params.ubatch.n_tokens));
        res = res and ((params.ubatch.embd == null) or (self.embd != null and self.embd.?.ne[1] == params.ubatch.n_tokens));
        res = res and ((params.ubatch.embd_state == null) or (self.h != null and self.h.?.ne[1] == params.ubatch.n_tokens));

        const has_rows = params.ubatch.data != null and params.ubatch.data.?.embd_state_row.items.len != 0;
        res = res and (has_rows == (self.h_rows != null));
        res = res and (!has_rows or self.h_rows.?.ne[0] == params.ubatch.n_tokens);
        return res;
    }
};

/// Ports `llm_graph_input_pos` (llama-graph.h:188 @1579b0254).
pub const InpPos = struct {
    /// I32 `[n_batch]`.
    pos: ?*mod.impl.llama_c.ggml_tensor = null,
    n_pos_per_embd: u32 = 1,
    /// A `llama_rope_section_order`.
    rope_section_order: c_int = mod.hparams.RopeSectionOrder.tyxz,

    /// Ports `llm_graph_input_pos`'s `set_input` (llama-graph.cpp:270 @1579b0254).
    /// The batch allocator has already expanded a text token's position to
    /// M-RoPE's `[p, p, p, 0]`; an embedding's `[t, y, x, z]` is reordered
    /// into the model's section order.
    pub fn setInput(self: *InpPos, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        if (ubatch.pos == null or self.pos == null) return;
        const n_tokens: usize = ubatch.n_tokens;

        const has_embd = ubatch.isMixed() or ubatch.token == null;
        if (self.rope_section_order == mod.hparams.RopeSectionOrder.tyxz or !has_embd) {
            mod.impl.llama_c.ggml_backend_tensor_set(self.pos, ubatch.pos, 0, n_tokens * self.n_pos_per_embd * mod.impl.llama_c.ggml_element_size(self.pos));
            return;
        }

        // the input is always [t, y, x, z]; token entries are expanded by
        // the batch to [p, p, p, 0]
        mod.impl.assert(self.n_pos_per_embd == 4, "llama-graph.cpp", 282, "n_pos_per_embd == 4");

        // the slot index per section, slots t = 0, y = 1, x = 2, z = 3
        var slot_of_section = [4]usize{ 0, 1, 2, 3 };
        switch (self.rope_section_order) {
            mod.hparams.RopeSectionOrder.tyxz => {},
            mod.hparams.RopeSectionOrder.zyxt => slot_of_section = .{ 3, 1, 2, 0 },
            else => mod.impl.abort("llama-graph.cpp", 289, "unsupported rope section order"),
        }

        const pos_data = std.heap.c_allocator.alloc(mod.impl.llama_c.llama_pos, n_tokens * self.n_pos_per_embd) catch oom();
        defer std.heap.c_allocator.free(pos_data);
        for (0..n_tokens) |i| {
            const is_embd = if (ubatch.isMixed()) ubatch.type[i] != 0 else true;
            for (0..4) |s_| {
                const slot = if (is_embd) slot_of_section[s_] else s_;
                pos_data[s_ * n_tokens + i] = ubatch.pos[slot * n_tokens + i];
            }
        }
        mod.impl.llama_c.ggml_backend_tensor_set(self.pos, pos_data.ptr, 0, pos_data.len * mod.impl.llama_c.ggml_element_size(self.pos));
    }

    /// Ports `llm_graph_input_pos`'s `can_reuse` (llama-graph.cpp:304 @1579b0254).
    pub fn canReuse(self: *InpPos, params: *const Params) bool {
        return self.pos.?.ne[0] == @as(i64, params.ubatch.n_tokens) * self.n_pos_per_embd;
    }
};

/// Ports `llm_graph_input_attn_temp` (llama-graph.h:205 @1579b0254):
/// Llama 4's attention temperature tuning, a per-token scale on Q, and its
/// power form.
pub const InpAttnTemp = struct {
    /// F32 `[1, 1, n_batch]`.
    attn_scale: ?*mod.impl.llama_c.ggml_tensor = null,
    n_attn_temp_floor_scale: u32,
    f_attn_temp_scale: f32,
    f_attn_temp_offset: f32,
    attn_temp_pow: bool = false,

    /// Ports `llm_graph_input_attn_temp`'s `set_input` (llama-graph.cpp:312
    /// @1579b0254). The C++ takes the logarithm and what follows it in
    /// double, and its compiler may contract the multiply-add there; no
    /// fixture sets a temperature scale, so nothing yet says which.
    pub fn setInput(self: *InpAttnTemp, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        if (ubatch.pos == null or self.attn_scale == null) return;
        const n_tokens: usize = ubatch.n_tokens;

        mod.impl.assert(self.f_attn_temp_scale != 0.0, "llama-graph.cpp", 316, "f_attn_temp_scale != 0.0f");
        mod.impl.assert(self.n_attn_temp_floor_scale != 0, "llama-graph.cpp", 317, "n_attn_temp_floor_scale != 0");

        const attn_scale_data = std.heap.c_allocator.alloc(f32, n_tokens) catch oom();
        defer std.heap.c_allocator.free(attn_scale_data);
        if (self.attn_temp_pow) {
            // (1 + (pos + offset) / length) ^ power
            for (attn_scale_data, 0..) |*d, i| {
                const pos: f64 = @floatFromInt(ubatch.pos[i]);
                const x = (pos + @as(f64, self.f_attn_temp_offset)) / @as(f64, @floatFromInt(self.n_attn_temp_floor_scale));
                d.* = @floatCast(cExp(@as(f64, self.f_attn_temp_scale) * cLog1p(x)));
            }
        } else {
            for (attn_scale_data, 0..) |*d, i| {
                const pos: f32 = @floatFromInt(ubatch.pos[i]);
                const floored: f32 = @floor((pos + self.f_attn_temp_offset) / @as(f32, @floatFromInt(self.n_attn_temp_floor_scale)));
                d.* = @floatCast(cLog(@as(f64, floored) + 1.0) * @as(f64, self.f_attn_temp_scale) + 1.0);
            }
        }

        mod.impl.llama_c.ggml_backend_tensor_set(self.attn_scale, attn_scale_data.ptr, 0, n_tokens * mod.impl.llama_c.ggml_element_size(self.attn_scale));
    }

    /// Ports `llm_graph_input_attn_temp`'s `can_reuse` (llama-graph.cpp:340
    /// @1579b0254): only the power form opts in; the log form keeps no reuse.
    pub fn canReuse(self: *InpAttnTemp, params: *const Params) bool {
        const t = self.attn_scale orelse return false;
        return self.attn_temp_pow and t.ne[2] == params.ubatch.n_tokens;
    }
};

/// `std::log` on a double: libm's `log`, as the C++ calls it.
const cLog = @extern(*const fn (f64) callconv(.c) f64, .{ .name = "log" });
/// `std::log1p` on a double.
const cLog1p = @extern(*const fn (f64) callconv(.c) f64, .{ .name = "log1p" });
/// `std::exp` on a double.
const cExp = @extern(*const fn (f64) callconv(.c) f64, .{ .name = "exp" });

/// Ports `llm_graph_input_out_ids` (llama-graph.h:251 @1579b0254).
pub const InpOutIds = struct {
    /// I32 `[n_outputs]`.
    out_ids: ?*mod.impl.llama_c.ggml_tensor = null,
    n_outputs: u32,

    /// Ports `llm_graph_input_out_ids`'s `set_input` (llama-graph.cpp:368 @1579b0254).
    pub fn setInput(self: *InpOutIds, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        mod.impl.assert(self.out_ids != null, "llama-graph.cpp", 369, "out_ids");
        const n_tokens: u32 = ubatch.n_tokens;
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(self.out_ids.?.buffer), "llama-graph.cpp", 373, "ggml_backend_buffer_is_host(out_ids->buffer)");
        const data: [*]i32 = @ptrCast(@alignCast(self.out_ids.?.data));
        if (self.n_outputs == n_tokens) {
            for (0..n_tokens) |i| data[i] = @intCast(i);
            return;
        }
        mod.impl.assert(ubatch.output != null, "llama-graph.cpp", 384, "ubatch->output");
        var n_outputs: usize = 0;
        for (0..n_tokens) |i| {
            if (ubatch.output[i] != 0) {
                data[n_outputs] = @intCast(i);
                n_outputs += 1;
            }
        }
    }

    /// Ports `llm_graph_input_out_ids`'s `can_reuse` (llama-graph.cpp:395 @1579b0254).
    pub fn canReuse(self: *InpOutIds, params: *const Params) bool {
        return self.n_outputs == params.n_outputs;
    }
};

/// Ports `llm_graph_input_moe_ids` (llama-graph.h:272 @1579b0254): random
/// expert ids for the MoE GEMMs, for benchmarks only
/// (`LLAMA_MOE_RANDOM_ROUTING`).
pub const InpMoeIds = struct {
    /// I32 `[n_expert_used_max, n_tokens]`.
    ids: ?*mod.impl.llama_c.ggml_tensor = null,
    n_expert: i64,

    /// Ports `llm_graph_input_moe_ids`'s `set_input` (llama-graph.cpp:403
    /// @1579b0254): `n_used` distinct experts per token by a partial
    /// Fisher-Yates shuffle, seeded from the position, so each step gets new
    /// ids, also when the graph is rebuilt.
    pub fn setInput(self: *InpMoeIds, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const ids = self.ids.?;
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(ids.buffer), "llama-graph.cpp", 404, "ggml_backend_buffer_is_host(ids->buffer)");

        const n_used: usize = @intCast(ids.ne[0]);
        const n_tokens: usize = @intCast(ids.ne[1]);

        // seed from the position: new ids for each step, also when the graph
        // is rebuilt
        var rng = stdlib.libcxx.Mt19937.init(if (ubatch.pos != null) @bitCast(ubatch.pos[0]) else 0);

        const n_expert: usize = @intCast(self.n_expert);
        const perm = std.heap.c_allocator.alloc(i32, n_expert) catch oom();
        defer std.heap.c_allocator.free(perm);
        for (perm, 0..) |*p, i| p.* = @intCast(i);

        const data: [*]i32 = @ptrCast(@alignCast(ids.data));

        // partial Fisher-Yates: n_used distinct experts per token
        for (0..n_tokens) |i| {
            for (0..n_used) |j| {
                const k = j + @as(usize, rng.next()) % (n_expert - j);
                std.mem.swap(i32, &perm[j], &perm[k]);
                data[i * n_used + j] = perm[j];
            }
        }
    }

    /// Ports `llm_graph_input_moe_ids`'s `can_reuse` (llama-graph.cpp:426 @1579b0254).
    pub fn canReuse(self: *InpMoeIds, params: *const Params) bool {
        var res = true;

        res = res and self.ids.?.ne[1] == params.ubatch.n_tokens;

        return res;
    }
};

/// `LLAMA_MAX_POOL_SPANS` (llama-graph.h:287 @1579b0254): the most spans
/// pooled in one ubatch.
pub const max_pool_spans = 64;

/// Ports `llm_graph_pools_spans` (llama-graph.cpp:434 @1579b0254).
///
/// Return: whether the context pools spans instead of sequences.
pub fn poolsSpans(cparams: *const mod.cparams.Cparams) bool {
    return cparams.embeddings and (cparams.pooling_type == mod.impl.llama_c.LLAMA_POOLING_TYPE_MEAN or
        cparams.pooling_type == mod.impl.llama_c.LLAMA_POOLING_TYPE_CLS or
        cparams.pooling_type == mod.impl.llama_c.LLAMA_POOLING_TYPE_LAST);
}

/// Ports `llm_graph_n_pooled` (llama-graph.cpp:441 @1579b0254).
///
/// Return: the number of pooled rows, fixed when pooling spans to avoid a
/// realloc.
pub fn nPooled(cparams: *const mod.cparams.Cparams, ubatch: *const mod.batch.Ubatch) i64 {
    return if (poolsSpans(cparams)) @max(@as(i64, max_pool_spans), @as(i64, cparams.n_seq_max)) else ubatch.n_seqs_unq;
}

/// Ports `llm_graph_pooling_spans` (llama-graph.cpp:445 @1579b0254).
///
/// Return: the spans to pool, empty if pooling per sequence; owned by the
/// caller.
pub fn poolingSpans(cparams: *const mod.cparams.Cparams, ubatch: *const mod.batch.Ubatch) std.ArrayList(mod.batch.UbatchSpan) {
    return if (poolsSpans(cparams)) mod.batch.ubatchGetSpans(std.heap.c_allocator, ubatch) else .empty;
}

/// Ports `llm_graph_input_mean` (llama-graph.h:298 @1579b0254).
pub const InpMean = struct {
    /// F32 `[n_batch, n_batch]`.
    mean: ?*mod.impl.llama_c.ggml_tensor = null,
    cparams: mod.cparams.Cparams,

    /// Ports `llm_graph_input_mean`'s `set_input` (llama-graph.cpp:449 @1579b0254).
    pub fn setInput(self: *InpMean, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        if (!(self.cparams.embeddings and (self.cparams.pooling_type == mod.impl.llama_c.LLAMA_POOLING_TYPE_MEAN or
            self.cparams.pooling_type == mod.impl.llama_c.LLAMA_POOLING_TYPE_RANK))) return;

        const n_tokens: usize = ubatch.n_tokens;
        const n_seq_tokens: usize = ubatch.n_seq_tokens;
        const n_seqs_unq: usize = ubatch.n_seqs_unq;

        mod.impl.assert(self.mean != null, "llama-graph.cpp", 458, "mean");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(self.mean.?.buffer), "llama-graph.cpp", 459, "ggml_backend_buffer_is_host(mean->buffer)");

        const data: [*]f32 = @ptrCast(@alignCast(self.mean.?.data));

        @memset(@as([*]u8, @ptrCast(self.mean.?.data))[0..mod.impl.llama_c.ggml_nbytes(self.mean)], 0);

        {
            var spans = poolingSpans(&self.cparams, ubatch);
            defer spans.deinit(std.heap.c_allocator);
            if (spans.items.len != 0) {
                mod.impl.assert(@as(i64, @intCast(spans.items.len)) <= self.mean.?.ne[1], "llama-graph.cpp", 467, "(int64_t) spans.size() <= mean->ne[1]");
                for (spans.items, 0..) |sp, si| {
                    var i: i32 = sp.start;
                    while (i < sp.end) : (i += 1) {
                        data[si * n_tokens + @as(usize, @intCast(i))] = 1.0 / @as(f32, @floatFromInt(sp.end - sp.start));
                    }
                }
                return;
            }
        }

        const sums = std.heap.c_allocator.alloc(u64, n_seqs_unq) catch oom();
        defer std.heap.c_allocator.free(sums);
        @memset(sums, 0);
        var i: usize = 0;
        while (i < n_tokens) : (i += n_seq_tokens) {
            for (0..@intCast(ubatch.n_seq_id[i])) |s| {
                const seq_id = ubatch.seq_id[i][s];
                const seq_idx: usize = @intCast(ubatch.seq_idx[@intCast(seq_id)]);
                sums[seq_idx] += ubatch.n_seq_tokens;
            }
        }

        const div = std.heap.c_allocator.alloc(f32, n_seqs_unq) catch oom();
        defer std.heap.c_allocator.free(div);
        for (div, sums) |*d, sum| d.* = if (sum > 0) 1.0 / @as(f32, @floatFromInt(sum)) else 0.0;

        i = 0;
        while (i < n_tokens) : (i += n_seq_tokens) {
            for (0..@intCast(ubatch.n_seq_id[i])) |s| {
                const seq_id = ubatch.seq_id[i][s];
                const seq_idx: usize = @intCast(ubatch.seq_idx[@intCast(seq_id)]);
                for (0..n_seq_tokens) |j| data[seq_idx * n_tokens + i + j] = div[seq_idx];
            }
        }
    }
};

/// Ports `llm_graph_input_cls` (llama-graph.h:310 @1579b0254).
pub const InpCls = struct {
    /// I32 `[n_batch]`.
    cls: ?*mod.impl.llama_c.ggml_tensor = null,
    cparams: mod.cparams.Cparams,
    arch: mod.arch_table.Arch,

    /// Ports `llm_graph_input_cls`'s `set_input` (llama-graph.cpp:507 @1579b0254).
    pub fn setInput(self: *InpCls, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const n_tokens: usize = ubatch.n_tokens;
        const n_seqs_unq: usize = ubatch.n_seqs_unq;
        const pt = self.cparams.pooling_type;
        if (!(self.cparams.embeddings and (pt == mod.impl.llama_c.LLAMA_POOLING_TYPE_CLS or pt == mod.impl.llama_c.LLAMA_POOLING_TYPE_RANK or pt == mod.impl.llama_c.LLAMA_POOLING_TYPE_LAST))) return;

        mod.impl.assert(self.cls != null, "llama-graph.cpp", 516, "cls");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(self.cls.?.buffer), "llama-graph.cpp", 517, "ggml_backend_buffer_is_host(cls->buffer)");

        const data: [*]u32 = @ptrCast(@alignCast(self.cls.?.data));

        const last = pt == mod.impl.llama_c.LLAMA_POOLING_TYPE_LAST or
            (pt == mod.impl.llama_c.LLAMA_POOLING_TYPE_RANK and self.cparams.causal_attn);

        @memset(@as([*]u8, @ptrCast(self.cls.?.data))[0..mod.impl.llama_c.ggml_nbytes(self.cls)], 0);

        {
            var spans = poolingSpans(&self.cparams, ubatch);
            defer spans.deinit(std.heap.c_allocator);
            if (spans.items.len != 0) {
                mod.impl.assert(@as(i64, @intCast(spans.items.len)) <= self.cls.?.ne[0], "llama-graph.cpp", 530, "(int64_t) spans.size() <= cls->ne[0]");
                for (spans.items, 0..) |sp, si| {
                    data[si] = @intCast(if (last) sp.end - 1 else sp.start);
                }
                return;
            }
        }

        const target_pos = std.heap.c_allocator.alloc(c_int, n_seqs_unq) catch oom();
        defer std.heap.c_allocator.free(target_pos);
        @memset(target_pos, -1);
        const target_row = std.heap.c_allocator.alloc(c_int, n_seqs_unq) catch oom();
        defer std.heap.c_allocator.free(target_row);
        @memset(target_row, -1);

        for (0..n_tokens) |i| {
            const pos = ubatch.pos[i];
            for (0..@intCast(ubatch.n_seq_id[i])) |s| {
                const seq_id = ubatch.seq_id[i][s];
                const seq_idx: usize = @intCast(ubatch.seq_idx[@intCast(seq_id)]);
                if (target_pos[seq_idx] == -1 or (last and pos >= target_pos[seq_idx]) or (!last and pos < target_pos[seq_idx])) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = @intCast(i);
                }
            }
        }

        for (0..n_seqs_unq) |s| {
            if (target_row[s] >= 0) data[s] = @intCast(target_row[s]);
        }
    }
};

/// Ports `llm_graph_input_rs` (llama-graph.h:323 @1579b0254): which
/// recurrent states each sequence copies from.
pub const InpRs = struct {
    /// I32 `[n_rs]`.
    s_copy: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_seqs]`.
    s_copy_main: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_rs - 1]`.
    s_copy_tail: ?*mod.impl.llama_c.ggml_tensor = null,

    /// rs_replay: the ubatch first replays the kept pending tokens of the
    /// last ubatch (none is a no-op).
    has_rep: bool = false,
    /// Conv window columns, the widest conv of the model.
    n_conv: i64 = 0,
    /// Pending slots per sequence.
    n_pend: i64 = 0,
    /// I32 `[n_seqs]`, the kept pending tokens.
    rep_n: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_conv, n_seqs]`, the conv history columns of the window after
    /// the kept tokens.
    rep_cols: ?*mod.impl.llama_c.ggml_tensor = null,
    /// Views of `rep_cols` for the delta-net conv and the PLE conv windows,
    /// computed once per graph and shared across layers.
    rep_cols_r: ?*mod.impl.llama_c.ggml_tensor = null,
    rep_cols_p: ?*mod.impl.llama_c.ggml_tensor = null,

    mctx: *const mod.memory_recurrent.RecurrentContext,
    head: u32 = 0,
    rs_z: i32 = 0,

    /// The states are read from the cache, see
    /// `RecurrentContext.getRsInPlace`.
    rs_in_place: bool = false,

    /// I32 `[n_rs]` or `[0]`: the rows to gather, shared by all layers;
    /// empty when `rs_in_place`.
    s_copy_rows: ?*mod.impl.llama_c.ggml_tensor = null,

    /// Ports `llm_graph_input_rs`'s `set_input` (llama-graph.cpp:566 @1579b0254).
    pub fn setInput(self: *InpRs, ubatch: ?*const mod.batch.Ubatch) void {
        const n_rs = self.mctx.getNRs();
        if (self.s_copy) |s_copy| {
            mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(s_copy.buffer), "llama-graph.cpp", 570, "ggml_backend_buffer_is_host(s_copy->buffer)");
            const data: [*]i32 = @ptrCast(@alignCast(s_copy.data));
            // Copy destinations are always between head and head + n.
            for (0..n_rs) |i| data[i] = self.mctx.sCopy(@intCast(i));
        }

        self.setInputRep(self.mctx, ubatch);
    }

    /// Ports `llm_graph_input_rs`'s `set_input_rep` (llama-graph.cpp:582
    /// @1579b0254): the kept pending tokens each sequence replays, and the
    /// conv history columns of the window after them -- the conv history is
    /// `[window | pending]`.
    ///
    /// Parameters:
    /// - `mctx`: the recurrent context the ubatch runs in; borrowed.
    pub fn setInputRep(self: *const InpRs, mctx: *const mod.memory_recurrent.RecurrentContext, ubatch: ?*const mod.batch.Ubatch) void {
        if (!self.has_rep) {
            return;
        }

        const n_seqs: usize = ubatch.?.n_seqs;

        const reps: [*]i32 = @ptrCast(@alignCast(self.rep_n.?.data));
        const cols: [*]i32 = @ptrCast(@alignCast(self.rep_cols.?.data));

        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(self.rep_n.?.buffer), "llama-graph.cpp", 592, "ggml_backend_buffer_is_host(rep_n->buffer)");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(self.rep_cols.?.buffer), "llama-graph.cpp", 593, "ggml_backend_buffer_is_host(rep_cols->buffer)");

        const n_conv: usize = @intCast(self.n_conv);
        for (0..n_seqs) |s| {
            const n_rep: i64 = mctx.getRsRep(@intCast(s));
            mod.impl.assert(n_rep <= self.n_pend, "llama-graph.cpp", 597, "n_rep <= n_pend");

            reps[s] = @truncate(n_rep);

            // the conv history is [window | pending]: the window after the
            // kept tokens
            for (0..n_conv) |c| {
                cols[s * n_conv + c] = @truncate(n_rep + @as(i64, @intCast(c)));
            }
        }
    }

    /// Ports `llm_graph_input_rs`'s `can_reuse` (llama-graph.cpp:608 @1579b0254).
    pub fn canReuse(self: *InpRs, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.memory_recurrent.RecurrentContext);
        self.mctx = mctx;
        var res = true;
        res = res and self.s_copy.?.ne[0] == mctx.getNRs();
        res = res and self.s_copy_main.?.ne[0] == params.ubatch.n_seqs;
        res = res and self.head == mctx.getHead();
        res = res and self.rs_z == mctx.getRsZ();
        res = res and self.rs_in_place == mctx.getRsInPlace();
        return res;
    }
};

/// Ports `llm_graph_input_pos_bucket` (llama-graph.h:223 @1579b0254): the
/// relative-position buckets of an encoder's tokens, among themselves.
pub const InpPosBucket = struct {
    /// I32 `[n_batch, n_batch]`.
    pos_bucket: ?*mod.impl.llama_c.ggml_tensor = null,
    hparams: *const mod.hparams.Hparams,

    /// Ports `llm_graph_input_pos_bucket`'s `set_input` (llama-graph.cpp:345 @1579b0254).
    pub fn setInput(self: *InpPosBucket, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const pb = self.pos_bucket orelse return;
        const n_tokens: usize = ubatch.n_tokens;

        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(pb.buffer), "llama-graph.cpp", 349, "ggml_backend_buffer_is_host(pos_bucket->buffer)");
        // The C++'s TODO: use ubatch->n_seqs instead of failing.
        mod.impl.assert(!ubatch.equalSeqs(), "llama-graph.cpp", 350, "!ubatch->equal_seqs()");

        const data: [*]i32 = @ptrCast(@alignCast(pb.data));

        for (0..n_tokens) |j| {
            for (0..n_tokens) |i| {
                data[j * n_tokens + i] = relativePositionBucket(ubatch.pos[i], ubatch.pos[j], self.hparams.n_rel_attn_bkts, true);
            }
        }
    }
};

/// Ports `llm_graph_input_pos_bucket_kv` (llama-graph.h:235 @1579b0254): the
/// relative-position buckets of a decoder's tokens against its KV cache.
pub const InpPosBucketKv = struct {
    /// I32 `[n_kv, n_batch]`.
    pos_bucket: ?*mod.impl.llama_c.ggml_tensor = null,
    hparams: *const mod.hparams.Hparams,
    mctx: *const mod.kv_cache.KvCacheContext,

    /// Ports `llm_graph_input_pos_bucket_kv`'s `set_input` (llama-graph.cpp:362 @1579b0254).
    pub fn setInput(self: *InpPosBucketKv, ubatch: ?*const mod.batch.Ubatch) void {
        if (self.pos_bucket) |pb| self.mctx.setInputPosBucket(pb, ubatch.?);
    }
};

/// Ports `llm_graph_input_cross_embd` (llama-graph.h:365 @1579b0254): the
/// encoder's output, as the decoder's cross-attention reads it.
pub const InpCrossEmbd = struct {
    /// F32 `[n_embd, n_outputs_enc]`.
    cross_embd: ?*mod.impl.llama_c.ggml_tensor = null,
    cross: *const Cross,

    /// Ports `llm_graph_input_cross_embd`'s `set_input` (llama-graph.cpp:626 @1579b0254).
    pub fn setInput(self: *InpCrossEmbd, _: ?*const mod.batch.Ubatch) void {
        const ce = self.cross_embd orelse return;
        if (self.cross.v_embd.items.len == 0) return;
        std.debug.assert(ce.type == mod.impl.llama_c.GGML_TYPE_F32);
        mod.impl.llama_c.ggml_backend_tensor_set(ce, self.cross.v_embd.items.ptr, 0, mod.impl.llama_c.ggml_nbytes(ce));
    }
};

/// Ports `llm_graph_input_attn_cross` (llama-graph.h:711 @1579b0254): which
/// encoder tokens each decoder token may attend, by sequence.
pub const InpAttnCross = struct {
    /// The mask, F32/F16 `[n_outputs_enc, n_batch, 1, 1]`.
    cross_attn_mask: AttnMask = .{},
    cross: *const Cross,

    fn fillMask(self: *const InpAttnCross, comptime T: type, data: [*]T, n_enc: usize, ubatch: *const mod.batch.Ubatch) void {
        const n_tokens: usize = ubatch.n_tokens;
        for (0..n_tokens) |i| {
            mod.impl.assert(self.cross.seq_ids_enc.items.len != 0, "llama-graph.cpp", 1286, "!cross->seq_ids_enc.empty() && \"llama_encode must be called first\"");
            for (0..n_enc) |j| {
                var f: f32 = -std.math.inf(f32);

                var s: usize = 0;
                while (s < ubatch.n_seq_id[i]) : (s += 1) {
                    const seq_id = ubatch.seq_id[i][s];
                    if (self.cross.hasSeq(j, seq_id)) f = 0.0;
                }

                data[i * n_enc + j] = if (T == u16) mod.impl.llama_c.ggml_fp32_to_fp16(f) else f;
            }
        }
    }

    /// Ports `llm_graph_input_attn_cross`'s `set_input` (llama-graph.cpp:1274 @1579b0254).
    pub fn setInput(self: *InpAttnCross, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        mod.impl.assert(self.cross_attn_mask.raw != null, "llama-graph.cpp", 1275, "cross_attn_mask.raw");
        const m = self.cross_attn_mask.raw.?;

        const n_enc: usize = @intCast(m.ne[0]);

        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(m.buffer), "llama-graph.cpp", 1280, "ggml_backend_buffer_is_host(cross_attn_mask.raw->buffer)");
        // The C++'s TODO: use ubatch->n_seqs instead of failing.
        mod.impl.assert(!ubatch.equalSeqs(), "llama-graph.cpp", 1281, "!ubatch->equal_seqs()");

        if (m.type == mod.impl.llama_c.GGML_TYPE_F16) {
            self.fillMask(u16, @ptrCast(@alignCast(m.data)), n_enc, ubatch);
        } else {
            self.fillMask(f32, @ptrCast(@alignCast(m.data)), n_enc, ubatch);
        }
    }
};

/// Ports `print_mask` (llama-graph.cpp:637 @1579b0254): the top-left 20 by
/// 20 corner of an attention mask, at debug level.
fn printMask(comptime T: type, data: [*]const T, n_tokens: i64, n_kv: i64, n_swa: i64, swa_type: mod.hparams.SwaType) void {
    const func = "print_mask";
    mod.impl.logDebug("%s: === Attention mask ===\n", .{func});
    const swa_type_str: [*:0]const u8 = switch (swa_type) {
        .none => "LLAMA_SWA_TYPE_NONE",
        .standard => "LLAMA_SWA_TYPE_STANDARD",
        .chunked => "LLAMA_SWA_TYPE_CHUNKED",
        .symmetric => "LLAMA_SWA_TYPE_SYMMETRIC",
        else => "unknown",
    };

    mod.impl.logDebug("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", .{ func, @as(c_int, @truncate(n_swa)), @as(c_int, @truncate(n_kv)), swa_type_str });
    mod.impl.logDebug("%s: '0' = can attend, '\u{221e}' = masked\n", .{func});
    mod.impl.logDebug("%s: Rows = query tokens, Columns = key/value tokens\n\n", .{func});

    mod.impl.logDebug("    ", .{});
    var j: c_int = 0;
    while (j < @min(20, n_kv)) : (j += 1) mod.impl.logDebug("%2d", .{j});
    mod.impl.logDebug("\n", .{});

    var i: c_int = 0;
    while (i < @min(20, n_tokens)) : (i += 1) {
        mod.impl.logDebug(" %2d ", .{i});
        j = 0;
        while (j < @min(20, n_kv)) : (j += 1) {
            const raw = data[@intCast(@as(i64, i) * n_kv + j)];
            const val: f32 = if (T == u16) mod.impl.llama_c.ggml_fp16_to_fp32(raw) else raw;
            if (val == -std.math.inf(f32)) {
                mod.impl.logDebug(" \u{221e}", .{});
            } else {
                mod.impl.logDebug(" 0", .{});
            }
        }
        mod.impl.logDebug("\n", .{});
    }
}

/// Ports `llm_graph_input_attn_no_cache` (llama-graph.h:391 @1579b0254): the
/// masks of attention within the batch, for a model without a KV cache.
/// There, the number of KV values is the number of tokens in the batch.
pub const InpAttnNoCache = struct {
    /// F32/F16 `[n_kv, n_batch/n_stream, 1, n_stream]`, `n_kv` the batch's
    /// tokens padded to 256.
    self_attn_mask: AttnMask = .{},
    self_attn_mask_swa: AttnMask = .{},
    hparams: *const mod.hparams.Hparams,
    cparams: mod.cparams.Cparams,
    /// `llm_graph_input_i`'s `debug`.
    debug: c_int,

    /// The `fill_mask` lambda of `set_input`. `scope` is the ubatch's
    /// attention scopes, or null.
    fn fillMask(self: *const InpAttnNoCache, comptime T: type, data: [*]T, ne: usize, ubatch: *const mod.batch.Ubatch, n_swa: u32, swa_type: mod.hparams.SwaType, causal: bool, scope: ?[*]const i32) void {
        const n_tokens: i64 = ubatch.n_tokens;
        const n_kv: i64 = self.self_attn_mask.raw.?.ne[0];
        const cast = struct {
            fn f(v: f32) T {
                return if (T == u16) mod.impl.llama_c.ggml_fp32_to_fp16(v) else v;
            }
        }.f;

        @memset(data[0..ne], cast(-std.math.inf(f32)));

        var j1: usize = 0;
        while (j1 < n_tokens) : (j1 += 1) {
            const s1 = ubatch.seq_id[j1][0];
            const p1 = ubatch.pos[j1];
            const g1: i32 = if (scope) |g| g[j1] else 0;

            const idst: u64 = j1 * @as(u64, @intCast(n_kv));

            var j0: usize = 0;
            while (j0 < n_tokens) : (j0 += 1) {
                const s0 = ubatch.seq_id[j0][0];
                const p0 = ubatch.pos[j0];
                const g0: i32 = if (scope) |g| g[j0] else 0;

                // Mask different sequences.
                if (s0 != s1) continue;

                // Mask other scopes, see `llama_batch_ext_set_attn_scope`.
                if (g0 != 0 and g1 != 0 and g0 != g1) continue;

                // Mask future tokens.
                if (causal and p0 > p1) continue;

                // Apply SWA, if any.
                if (mod.hparams.Hparams.isMaskedSwa(n_swa, swa_type, p0, p1)) continue;

                data[idst + j0] = cast(if (self.hparams.use_alibi) -@as(f32, @floatFromInt(@abs(p0 - p1))) else 0.0);
            }
        }

        if (self.debug != 0) printMask(T, data, n_tokens, n_kv, n_swa, swa_type);
    }

    fn fill(self: *const InpAttnNoCache, m: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch, n_swa: u32, swa_type: mod.hparams.SwaType, causal: bool, scope: ?[*]const i32) void {
        const ne: usize = @intCast(mod.impl.llama_c.ggml_nelements(m));
        if (m.type == mod.impl.llama_c.GGML_TYPE_F16) {
            self.fillMask(u16, @ptrCast(@alignCast(m.data)), ne, ubatch, n_swa, swa_type, causal, scope);
        } else {
            self.fillMask(f32, @ptrCast(@alignCast(m.data)), ne, ubatch, n_swa, swa_type, causal, scope);
        }
    }

    /// Ports `llm_graph_input_attn_no_cache`'s `set_input` (llama-graph.cpp:672
    /// @1579b0254): only the full-attention mask hides the other attention
    /// scopes from a scope.
    pub fn setInput(self: *InpAttnNoCache, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        // see llama_non_causal_type
        const causal = self.cparams.causal_attn;
        const causal_swa = self.cparams.causal_attn or self.hparams.non_causal_type == mod.hparams.non_causal_type_dense_only;

        mod.impl.assert(self.self_attn_mask.raw != null, "llama-graph.cpp", 725, "self_attn_mask.raw");
        const m = self.self_attn_mask.raw.?;
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(m.buffer), "llama-graph.cpp", 726, "ggml_backend_buffer_is_host(self_attn_mask.raw->buffer)");
        self.fill(m, ubatch, 0, .none, causal, ubatch.attn_scope);

        const swa_type: mod.hparams.SwaType = @fromBackingInt(@intCast(self.hparams.swa_type));
        if (swa_type != .none) {
            mod.impl.assert(self.self_attn_mask_swa.raw != null, "llama-graph.cpp", 734, "self_attn_mask_swa.raw");
            const ms = self.self_attn_mask_swa.raw.?;
            mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(ms.buffer), "llama-graph.cpp", 735, "ggml_backend_buffer_is_host(self_attn_mask_swa.raw->buffer)");
            self.fill(ms, ubatch, self.hparams.n_swa, swa_type, causal_swa, null);
        }
    }
};

/// Ports `llm_graph_input_attn_kv` (llama-graph.h:409 @1579b0254).
pub const InpAttnKv = struct {
    /// I64 `[n_batch]`.
    self_k_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I64 `[n_batch]` or `[n_batch*n_embd_v_gqa]`.
    self_v_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    self_attn_mask: AttnMask = .{},
    /// Per model layer; assumes `v_rot^2 == I`. Borrowed from the cache.
    self_k_rot: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    self_v_rot: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    hparams: *const mod.hparams.Hparams,
    cparams: mod.cparams.Cparams,
    mctx: *const mod.kv_cache.KvCacheContext,

    pub fn getKIdxs(self: *const InpAttnKv) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs.?;
    }
    pub fn getVIdxs(self: *const InpAttnKv) *mod.impl.llama_c.ggml_tensor {
        return self.self_v_idxs.?;
    }

    /// Ports `llm_graph_input_attn_kv`'s `set_input` (llama-graph.cpp:744 @1579b0254).
    pub fn setInput(self: *InpAttnKv, ubatch: ?*const mod.batch.Ubatch) void {
        // the idxs are left unallocated when training bypasses the KV cache
        if (self.self_k_idxs) |t| {
            if (t.buffer != null) self.mctx.setInputKIdxs(t, ubatch.?);
        }
        if (self.self_v_idxs) |t| {
            if (t.buffer != null) self.mctx.setInputVIdxs(t, ubatch.?);
        }
        // The mask is left unallocated when the graph only stores K/V
        // without attending (DFlash's KV-injection pass).
        if (self.self_attn_mask.raw) |m| {
            if (m.buffer != null) self.mctx.setInputAttnMask(&self.self_attn_mask, ubatch.?, self.cparams.causal_attn);
        }
    }

    /// Ports `llm_graph_input_attn_kv`'s `can_reuse` (llama-graph.cpp:760 @1579b0254).
    pub fn canReuse(self: *InpAttnKv, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.kv_cache.KvCacheContext);
        self.mctx = mctx;
        var res = true;
        res = res and self.self_k_idxs.?.ne[0] == params.ubatch.n_tokens;
        res = res and canReuseAttnMask(&self.self_attn_mask, mctx, &params.ubatch, &params.cparams);
        return res;
    }
};

/// Ports `llm_graph_input_attn_kv_msa` (llama-graph.h:542 @1579b0254): the
/// standard K/V attention input against an MSA cache's base cache, plus the
/// destination indices for its indexer key cache. The C++ derives from
/// `llm_graph_input_attn_kv`; here that is `base`, which `build_attn`
/// attends through.
pub const InpAttnKvMsa = struct {
    base: InpAttnKv,
    /// I64 `[n_batch]`, or null when MSA is off.
    self_k_idxs_idx: ?*mod.impl.llama_c.ggml_tensor = null,
    mctx_msa: *const mod.kv_cache_msa.MsaContext,

    pub fn getKIdxsIdx(self: *const InpAttnKvMsa) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs_idx.?;
    }

    /// Ports `llm_graph_input_attn_kv_msa`'s `set_input` (llama-graph.cpp:805 @1579b0254).
    pub fn setInput(self: *InpAttnKvMsa, ubatch: ?*const mod.batch.Ubatch) void {
        self.base.setInput(ubatch);

        if (self.self_k_idxs_idx) |t| self.mctx_msa.getIdx().setInputKIdxs(t, ubatch.?);
    }

    /// Ports `llm_graph_input_attn_kv_msa`'s `can_reuse` (llama-graph.cpp:813 @1579b0254).
    pub fn canReuse(self: *InpAttnKvMsa, params: *const Params) bool {
        self.mctx_msa = params.mctx.?.cast(mod.kv_cache_msa.MsaContext);

        // The parent operates on the base cache's context.
        self.base.mctx = self.mctx_msa.getBase();

        var res = true;

        res = res and self.base.self_k_idxs.?.ne[0] == params.ubatch.n_tokens;
        if (self.self_k_idxs_idx) |t| res = res and t.ne[0] == params.ubatch.n_tokens;

        res = canReuseAttnMask(&self.base.self_attn_mask, self.base.mctx, &params.ubatch, &params.cparams) and res;

        return res;
    }
};

/// Ports `llm_graph_input_attn_k` (llama-graph.h:448 @1579b0254): a cache
/// that stores K alone, MLA's compressed latent, from which V is a view.
pub const InpAttnK = struct {
    /// I64 `[n_batch]`.
    self_k_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    self_attn_mask: AttnMask = .{},
    hparams: *const mod.hparams.Hparams,
    cparams: mod.cparams.Cparams,
    mctx: *const mod.kv_cache.KvCacheContext,

    pub fn getKIdxs(self: *const InpAttnK) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs.?;
    }

    /// Ports `llm_graph_input_attn_k`'s `set_input` (llama-graph.cpp:775 @1579b0254).
    pub fn setInput(self: *InpAttnK, ubatch: ?*const mod.batch.Ubatch) void {
        self.mctx.setInputKIdxs(self.self_k_idxs.?, ubatch.?);
        self.mctx.setInputAttnMask(&self.self_attn_mask, ubatch.?, self.cparams.causal_attn);
    }

    /// Ports `llm_graph_input_attn_k`'s `can_reuse` (llama-graph.cpp:781 @1579b0254).
    pub fn canReuse(self: *InpAttnK, params: *const Params) bool {
        self.mctx = params.mctx.?.cast(mod.kv_cache.KvCacheContext);
        return self.canReuseImpl(params);
    }

    /// Ports `llm_graph_input_attn_k`'s `can_reuse_impl` (llama-graph.cpp:787
    /// @1579b0254): `can_reuse` without re-binding the memory context.
    pub fn canReuseImpl(self: *const InpAttnK, params: *const Params) bool {
        var res = true;
        res = res and self.self_k_idxs.?.ne[0] == params.ubatch.n_tokens;
        res = canReuseAttnMask(&self.self_attn_mask, self.mctx, &params.ubatch, &params.cparams) and res;
        return res;
    }
};

/// Ports `llm_graph_input_attn_k_dsa` (llama-graph.h:479 @1579b0254): a
/// K-only MLA cache, as `llm_graph_input_attn_k`, beside the lightning
/// indexer's key cache, with the indexer's Hadamard rotations.
pub const InpAttnKDsa = struct {
    /// I64 `[n_batch]`.
    self_k_idxs_mla: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I64 `[n_batch]`.
    self_k_idxs_lid: ?*mod.impl.llama_c.ggml_tensor = null,
    self_attn_mask_mla: AttnMask = .{},
    self_attn_mask_lid: AttnMask = .{},
    /// Per model layer, borrowed from the indexer cache.
    self_k_rot_lid: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    hparams: *const mod.hparams.Hparams,
    cparams: mod.cparams.Cparams,
    mctx: *const mod.kv_cache_dsa.DsaContext,

    pub fn getKIdxsMla(self: *const InpAttnKDsa) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs_mla.?;
    }
    pub fn getKIdxsLid(self: *const InpAttnKDsa) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs_lid.?;
    }

    /// Ports `llm_graph_input_attn_k_dsa`'s `set_input` (llama-graph.cpp:831 @1579b0254).
    pub fn setInput(self: *InpAttnKDsa, ubatch: ?*const mod.batch.Ubatch) void {
        self.mctx.getMla().setInputKIdxs(self.self_k_idxs_mla.?, ubatch.?);

        // left unallocated when the top-k layers use the indexer mask
        if (self.self_attn_mask_mla.raw.?.buffer != null) {
            self.mctx.getMla().setInputAttnMask(&self.self_attn_mask_mla, ubatch.?, self.cparams.causal_attn);
        }

        self.mctx.getLid().setInputKIdxs(self.self_k_idxs_lid.?, ubatch.?);

        self.mctx.getLid().setInputAttnMask(&self.self_attn_mask_lid, ubatch.?, self.cparams.causal_attn);
    }

    /// Ports `llm_graph_input_attn_k_dsa`'s `can_reuse` (llama-graph.cpp:844 @1579b0254).
    pub fn canReuse(self: *InpAttnKDsa, params: *const Params) bool {
        self.mctx = params.mctx.?.cast(mod.kv_cache_dsa.DsaContext);
        return self.canReuseImpl(params);
    }

    /// Ports `llm_graph_input_attn_k_dsa`'s `can_reuse_impl` (llama-graph.cpp:850
    /// @1579b0254): `can_reuse` without re-binding the memory context.
    pub fn canReuseImpl(self: *const InpAttnKDsa, params: *const Params) bool {
        var res = true;
        res = res and self.self_k_idxs_mla.?.ne[0] == params.ubatch.n_tokens;
        res = res and self.self_k_idxs_lid.?.ne[0] == params.ubatch.n_tokens;
        res = canReuseAttnMask(&self.self_attn_mask_mla, self.mctx.getMla(), &params.ubatch, &params.cparams) and res;
        res = canReuseAttnMask(&self.self_attn_mask_lid, self.mctx.getLid(), &params.ubatch, &params.cparams) and res;
        return res;
    }
};

/// Ports `llm_graph_input_attn_k_dsa_iswa` (llama-graph.h:516 @1579b0254):
/// the DSA input for the full-attention layers and a K-only input for the
/// SWA layers. It owns both.
pub const InpAttnKDsaIswa = struct {
    inp_dsa: *InpAttnKDsa,
    inp_swa: *InpAttnK,
    mctx: *const mod.kv_cache_dsa_iswa.DsaIswaContext,

    pub fn getDsa(self: *const InpAttnKDsaIswa) *InpAttnKDsa {
        return self.inp_dsa;
    }
    pub fn getSwa(self: *const InpAttnKDsaIswa) *InpAttnK {
        return self.inp_swa;
    }

    pub fn deinit(self: *InpAttnKDsaIswa) void {
        std.heap.c_allocator.destroy(self.inp_dsa);
        std.heap.c_allocator.destroy(self.inp_swa);
    }

    /// Ports `llm_graph_input_attn_k_dsa_iswa`'s `set_input` (llama-graph.cpp:862 @1579b0254).
    pub fn setInput(self: *InpAttnKDsaIswa, ubatch: ?*const mod.batch.Ubatch) void {
        self.inp_dsa.setInput(ubatch);
        self.inp_swa.setInput(ubatch);
    }

    /// Ports `llm_graph_input_attn_k_dsa_iswa`'s `can_reuse` (llama-graph.cpp:867
    /// @1579b0254): re-binds both halves to the new context.
    pub fn canReuse(self: *InpAttnKDsaIswa, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.kv_cache_dsa_iswa.DsaIswaContext);
        self.mctx = mctx;

        self.inp_dsa.mctx = mctx.getDsa();
        self.inp_swa.mctx = mctx.getSwa();

        var res = true;
        res = self.inp_dsa.canReuseImpl(params) and res;
        res = self.inp_swa.canReuseImpl(params) and res;
        return res;
    }
};

/// Ports `llm_graph_input_attn_kv_iswa` (llama-graph.h:561 @1579b0254): the
/// indices, masks and rotations of both halves of an iSWA cache.
pub const InpAttnKvIswa = struct {
    /// I64 `[n_batch]`.
    self_k_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I64 `[n_batch]` or `[n_batch*n_embd_v_gqa]`.
    self_v_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I64 `[n_batch]`.
    self_k_idxs_swa: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I64 `[n_batch]` or `[n_batch*n_embd_v_gqa]`.
    self_v_idxs_swa: ?*mod.impl.llama_c.ggml_tensor = null,
    self_attn_mask: AttnMask = .{},
    self_attn_mask_swa: AttnMask = .{},
    /// Per model layer, borrowed from the caches.
    self_k_rot: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    self_v_rot: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    self_k_rot_swa: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    self_v_rot_swa: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    hparams: *const mod.hparams.Hparams,
    cparams: mod.cparams.Cparams,
    mctx: *const mod.kv_cache_iswa.IswaContext,

    pub fn getKIdxs(self: *const InpAttnKvIswa) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs.?;
    }
    pub fn getVIdxs(self: *const InpAttnKvIswa) *mod.impl.llama_c.ggml_tensor {
        return self.self_v_idxs.?;
    }
    pub fn getKIdxsSwa(self: *const InpAttnKvIswa) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs_swa.?;
    }
    pub fn getVIdxsSwa(self: *const InpAttnKvIswa) *mod.impl.llama_c.ggml_tensor {
        return self.self_v_idxs_swa.?;
    }

    fn allocated(t: ?*mod.impl.llama_c.ggml_tensor) ?*mod.impl.llama_c.ggml_tensor {
        const x = t orelse return null;
        return if (x.buffer != null) x else null;
    }

    /// Ports `llm_graph_input_attn_kv_iswa`'s `set_input` (llama-graph.cpp:881
    /// @1579b0254): each half's tensors are set only when allocated, since a
    /// model may have no layers on one side of the window.
    pub fn setInput(self: *InpAttnKvIswa, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const base = self.mctx.getBase();
        const swa = self.mctx.getSwa();

        if (allocated(self.self_k_idxs)) |t| {
            base.setInputKIdxs(t, ubatch);
            if (self.self_v_idxs) |v| base.setInputVIdxs(v, ubatch);
        }

        // The mask guards on its own buffer: shared cells leave the indices
        // unbacked while the mask stays live.
        base.setInputAttnMask(&self.self_attn_mask, ubatch, self.cparams.causal_attn);

        if (allocated(self.self_k_idxs_swa)) |t| {
            swa.setInputKIdxs(t, ubatch);
            if (self.self_v_idxs_swa) |v| swa.setInputVIdxs(v, ubatch);
        }

        swa.setInputAttnMask(&self.self_attn_mask_swa, ubatch, self.cparams.causal_attn);
    }

    /// Ports `llm_graph_input_attn_kv_iswa`'s `can_reuse` (llama-graph.cpp:904 @1579b0254).
    pub fn canReuse(self: *InpAttnKvIswa, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.kv_cache_iswa.IswaContext);
        self.mctx = mctx;

        var res = true;

        // The C++'s TODO leaves the V indices unchecked, here as there.
        if (allocated(self.self_k_idxs)) |t| res = res and t.ne[0] == params.ubatch.n_tokens;
        if (allocated(self.self_attn_mask.raw) != null) res = canReuseAttnMask(&self.self_attn_mask, mctx.getBase(), &params.ubatch, &params.cparams) and res;
        if (allocated(self.self_k_idxs_swa)) |t| res = res and t.ne[0] == params.ubatch.n_tokens;
        if (allocated(self.self_attn_mask_swa.raw) != null) res = canReuseAttnMask(&self.self_attn_mask_swa, mctx.getSwa(), &params.ubatch, &params.cparams) and res;

        return res;
    }
};

/// Ports `llm_graph_input_attn_k_iswa` (llama-graph.h:602 @1579b0254): the
/// indices, masks and rotations of both halves of a K-only iSWA cache,
/// whose K serves as V too (MLA-style attention).
pub const InpAttnKIswa = struct {
    /// I64 `[n_batch]`.
    self_k_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I64 `[n_batch]`.
    self_k_idxs_swa: ?*mod.impl.llama_c.ggml_tensor = null,
    self_attn_mask: AttnMask = .{},
    self_attn_mask_swa: AttnMask = .{},
    /// Per model layer, borrowed from the caches.
    self_k_rot: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    self_k_rot_swa: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    hparams: *const mod.hparams.Hparams,
    cparams: mod.cparams.Cparams,
    mctx: *const mod.kv_cache_iswa.IswaContext,

    pub fn getKIdxs(self: *const InpAttnKIswa) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs.?;
    }
    pub fn getKIdxsSwa(self: *const InpAttnKIswa) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs_swa.?;
    }

    fn allocated(t: ?*mod.impl.llama_c.ggml_tensor) ?*mod.impl.llama_c.ggml_tensor {
        const x = t orelse return null;
        return if (x.buffer != null) x else null;
    }

    /// Ports `llm_graph_input_attn_k_iswa`'s `set_input` (llama-graph.cpp:934
    /// @1579b0254): either half's tensors may be unallocated when the model
    /// has no layers on that side of the window.
    pub fn setInput(self: *InpAttnKIswa, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const base = self.mctx.getBase();
        const swa = self.mctx.getSwa();

        if (allocated(self.self_k_idxs)) |t| base.setInputKIdxs(t, ubatch);

        // The mask guards on its own buffer: shared cells leave the indices
        // unbacked while the mask stays live.
        base.setInputAttnMask(&self.self_attn_mask, ubatch, self.cparams.causal_attn);

        if (allocated(self.self_k_idxs_swa)) |t| swa.setInputKIdxs(t, ubatch);

        swa.setInputAttnMask(&self.self_attn_mask_swa, ubatch, self.cparams.causal_attn);
    }

    /// Ports `llm_graph_input_attn_k_iswa`'s `can_reuse` (llama-graph.cpp:951 @1579b0254).
    pub fn canReuse(self: *InpAttnKIswa, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.kv_cache_iswa.IswaContext);
        self.mctx = mctx;

        var res = true;

        if (allocated(self.self_k_idxs)) |t| res = res and t.ne[0] == params.ubatch.n_tokens;
        if (allocated(self.self_attn_mask.raw) != null) res = canReuseAttnMask(&self.self_attn_mask, mctx.getBase(), &params.ubatch, &params.cparams) and res;
        if (allocated(self.self_k_idxs_swa)) |t| res = res and t.ne[0] == params.ubatch.n_tokens;
        if (allocated(self.self_attn_mask_swa.raw) != null) res = canReuseAttnMask(&self.self_attn_mask_swa, mctx.getSwa(), &params.ubatch, &params.cparams) and res;

        return res;
    }
};

/// Ports `llm_graph_input_dsv4_raw` (llama-graph.h:638 @1579b0254): DSV4's
/// raw inputs are SWA-only, but their mask may be stream-shaped, so raw K
/// can be concatenated with the compressed K in one attention op. It is
/// not an input of its own; `InpDsv4` owns and sets it.
pub const InpDsv4Raw = struct {
    /// I64 `[n_batch]`.
    self_k_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    self_attn_mask: AttnMask = .{},
    /// Per model layer, borrowed from the raw cache.
    self_k_rot: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
    cparams: mod.cparams.Cparams,
    mctx: *const mod.kv_cache_dsv4.RawContext,

    pub fn getKIdxs(self: *const InpDsv4Raw) *mod.impl.llama_c.ggml_tensor {
        return self.self_k_idxs.?;
    }

    /// Ports `llm_graph_input_dsv4_raw`'s `set_input` (llama-graph.cpp:1220 @1579b0254).
    pub fn setInput(self: *InpDsv4Raw, ubatch: ?*const mod.batch.Ubatch) void {
        if (self.self_k_idxs) |t| {
            if (t.buffer != null) self.mctx.setInputKIdxs(t);
        }
        if (self.self_attn_mask.raw) |m| {
            if (m.buffer != null) self.mctx.setInputAttnMask(&self.self_attn_mask, ubatch.?, self.cparams.causal_attn);
        }
    }
};

/// Mirrors `llm_graph_input_dsv4`'s `comp_input` (llama-graph.h:664
/// @1579b0254): one compressor's plan, as graph inputs. A plan's empty
/// index list is no tensor at all.
pub const InpDsv4Comp = struct {
    /// I32 `[n_state]`.
    state_pos: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_state_persist]`.
    state_persist_src_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_state_persist]`.
    state_persist_dst_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_state_restore]`.
    state_restore_src_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_state_restore]`.
    state_restore_dst_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_state_snapshot]`.
    state_snapshot_src_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_state_snapshot]`.
    state_snapshot_dst_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[ratio*n_state_write]`.
    state_read_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I64 `[n_state_write]`.
    state_write_idxs: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_state_write]`.
    state_write_pos: ?*mod.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_kv, n_batch/n_stream, 1, n_stream]`.
    kq_mask: ?*mod.impl.llama_c.ggml_tensor = null,
    /// Per model layer, borrowed from the compressed cache.
    k_rot: []const ?*mod.impl.llama_c.ggml_tensor = &.{},
};

/// Ports `dsv4_set_i64` and `dsv4_set_i32` (llama-graph.cpp:979, 988
/// @1579b0254): an allocated index input from its plan list.
fn dsv4SetIdx(comptime T: type, dst_: ?*mod.impl.llama_c.ggml_tensor, src: []const T, comptime line: c_int) void {
    const dst = dst_ orelse return;
    if (dst.buffer == null) return;

    mod.impl.assert(dst.ne[0] == @as(i64, @intCast(src.len)), "llama-graph.cpp", line, "dst->ne[0] == (int64_t) src.size()");
    mod.impl.llama_c.ggml_backend_tensor_set(dst, src.ptr, 0, src.len * mod.impl.llama_c.ggml_element_size(dst));
}

/// Ports `dsv4_set_kq_mask` (llama-graph.cpp:997 @1579b0254): each query
/// token sees its completed compressed rows and none past them.
fn dsv4SetKqMask(dst_: ?*mod.impl.llama_c.ggml_tensor, plan: *const mod.kv_cache_dsv4.CompPlan, n_tokens: u32, n_stream: i64) void {
    const dst = dst_ orelse return;
    if (dst.buffer == null) return;

    mod.impl.assert(dst.type == mod.impl.llama_c.GGML_TYPE_F32 or dst.type == mod.impl.llama_c.GGML_TYPE_F16, "llama-graph.cpp", 1006, "dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16");
    mod.impl.assert(n_stream > 0, "llama-graph.cpp", 1007, "n_stream > 0");
    mod.impl.assert(@rem(@as(i64, n_tokens), n_stream) == 0, "llama-graph.cpp", 1008, "n_tokens%n_stream == 0");
    mod.impl.assert(dst.ne[0] == plan.n_kv, "llama-graph.cpp", 1009, "dst->ne[0] == plan.n_kv");
    mod.impl.assert(dst.ne[1] == @divTrunc(@as(i64, n_tokens), n_stream), "llama-graph.cpp", 1010, "dst->ne[1] == (int64_t) n_tokens/n_stream");
    mod.impl.assert(dst.ne[2] == 1, "llama-graph.cpp", 1011, "dst->ne[2] == 1");
    mod.impl.assert(dst.ne[3] == n_stream, "llama-graph.cpp", 1012, "dst->ne[3] == n_stream");
    mod.impl.assert(@as(i64, @intCast(plan.n_visible.items.len)) == @as(i64, n_tokens), "llama-graph.cpp", 1013, "(int64_t) plan.n_visible.size() == (int64_t) n_tokens");
    mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(dst.buffer), "llama-graph.cpp", 1014, "ggml_backend_buffer_is_host(dst->buffer)");

    const ne0: usize = @intCast(dst.ne[0]);
    if (dst.type == mod.impl.llama_c.GGML_TYPE_F32) {
        const data: [*]f32 = @ptrCast(@alignCast(dst.data));
        for (0..n_tokens) |i| {
            const n_visible = plan.n_visible.items[i];
            for (0..ne0) |j| data[i * ne0 + j] = if (@as(i64, @intCast(j)) < n_visible) 0.0 else -std.math.inf(f32);
        }
    } else if (dst.type == mod.impl.llama_c.GGML_TYPE_F16) {
        const data: [*]u16 = @ptrCast(@alignCast(dst.data));
        const fp16_ninf: u16 = mod.impl.llama_c.ggml_fp32_to_fp16(-std.math.inf(f32));
        const fp16_zero: u16 = mod.impl.llama_c.ggml_fp32_to_fp16(0.0);
        for (0..n_tokens) |i| {
            const n_visible = plan.n_visible.items[i];
            for (0..ne0) |j| data[i * ne0 + j] = if (@as(i64, @intCast(j)) < n_visible) fp16_zero else fp16_ninf;
        }
    }
}

/// Ports `dsv4_build_raw_kq_mask` (llama-graph.cpp:1041 @1579b0254).
fn dsv4BuildRawKqMask(ctx: *mod.impl.llama_c.ggml_context, mctx: *const mod.kv_cache_dsv4.RawContext, ubatch: *const mod.batch.Ubatch, cparams: *const mod.cparams.Cparams, n_stream: i64) *mod.impl.llama_c.ggml_tensor {
    const n_kv: i64 = mctx.getNKv();
    const n_tokens: i64 = ubatch.n_tokens;

    mod.impl.assert(n_stream > 0, "llama-graph.cpp", 1050, "n_stream > 0");
    mod.impl.assert(@rem(n_tokens, n_stream) == 0, "llama-graph.cpp", 1051, "n_tokens%n_stream == 0");

    const ty: mod.impl.llama_c.enum_ggml_type = if (cparams.flash_attn) mod.impl.llama_c.GGML_TYPE_F16 else mod.impl.llama_c.GGML_TYPE_F32;

    const res: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_4d(ctx, ty, n_kv, @divTrunc(n_tokens, n_stream), 1, n_stream);
    mod.impl.llama_c.ggml_set_input(res);
    _ = mod.impl.llama_c.ggml_set_name(res, "attn_inp_kq_mask");
    return res;
}

/// Ports `dsv4_can_reuse_raw_kq_mask` (llama-graph.cpp:1062 @1579b0254).
fn dsv4CanReuseRawKqMask(kq_mask: *const mod.impl.llama_c.ggml_tensor, mctx: *const mod.kv_cache_dsv4.RawContext, ubatch: *const mod.batch.Ubatch, n_stream: i64) bool {
    const n_kv: i64 = mctx.getNKv();
    const n_tokens: i64 = ubatch.n_tokens;

    mod.impl.assert(n_stream > 0, "llama-graph.cpp", 1070, "n_stream > 0");

    var res = true;
    res = res and (kq_mask.ne[0] == n_kv);
    res = res and (kq_mask.ne[1] == @divTrunc(n_tokens, n_stream));
    res = res and (kq_mask.ne[2] == 1);
    res = res and (kq_mask.ne[3] == n_stream);
    return res;
}

/// Ports `dsv4_set_comp_inputs` (llama-graph.cpp:1104 @1579b0254).
fn dsv4SetCompInputs(inp: *const InpDsv4Comp, plan: *const mod.kv_cache_dsv4.CompPlan, name: [*:0]const u8, debug: bool, n_tokens: u32, n_stream: i64) void {
    dsv4SetIdx(i32, inp.state_pos, plan.state_pos.items, 993);
    dsv4SetIdx(i32, inp.state_persist_src_idxs, plan.state_persist_src_idxs.items, 993);
    dsv4SetIdx(i32, inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.items, 993);
    dsv4SetIdx(i32, inp.state_restore_src_idxs, plan.state_restore_src_idxs.items, 993);
    dsv4SetIdx(i32, inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.items, 993);
    dsv4SetIdx(i32, inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.items, 993);
    dsv4SetIdx(i32, inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.items, 993);
    dsv4SetIdx(i32, inp.state_read_idxs, plan.state_read_idxs.items, 993);
    dsv4SetIdx(i64, inp.state_write_idxs, plan.state_write_idxs.items, 984);
    dsv4SetIdx(i32, inp.state_write_pos, plan.state_write_pos.items, 953);
    dsv4SetKqMask(inp.kq_mask, plan, n_tokens, n_stream);

    if (debug or mod.kv_cache_dsv4.compressDebug()) {
        const persist = mod.kv_cache_dsv4.planPositions(plan.state_persist_dst_idxs.items);
        defer std.heap.c_allocator.free(persist);
        const write_pos = mod.kv_cache_dsv4.planPositions(plan.state_write_pos.items);
        defer std.heap.c_allocator.free(write_pos);
        mod.impl.logInfo("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n", .{ "dsv4_set_comp_inputs", name, n_tokens, @as(c_int, @truncate(n_stream)), persist.ptr, write_pos.ptr });
    }
}

/// Ports `dsv4_can_reuse_tensor_1d` (llama-graph.cpp:1131 @1579b0254).
fn dsv4CanReuseTensor1d(t: ?*mod.impl.llama_c.ggml_tensor, ne0: usize) bool {
    if (t) |x| return x.ne[0] == @as(i64, @intCast(ne0));
    return ne0 == 0;
}

/// Ports `dsv4_can_reuse_kq_mask` (llama-graph.cpp:1135 @1579b0254).
fn dsv4CanReuseKqMask(t: ?*mod.impl.llama_c.ggml_tensor, plan: *const mod.kv_cache_dsv4.CompPlan, n_tokens: u32, n_stream: i64) bool {
    if (plan.n_kv == 0) return t == null;

    mod.impl.assert(n_stream > 0, "llama-graph.cpp", 1144, "n_stream > 0");

    const x = t orelse return false;
    return x.ne[0] == plan.n_kv and
        x.ne[1] == @divTrunc(@as(i64, n_tokens), n_stream) and
        x.ne[2] == 1 and
        x.ne[3] == n_stream;
}

/// Ports `dsv4_can_reuse_comp_input` (llama-graph.cpp:1153 @1579b0254).
fn dsv4CanReuseCompInput(inp: *const InpDsv4Comp, plan: *const mod.kv_cache_dsv4.CompPlan, n_tokens: u32, n_stream: i64) bool {
    var res = true;
    res = res and dsv4CanReuseTensor1d(inp.state_pos, plan.state_pos.items.len);
    res = res and dsv4CanReuseTensor1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.items.len);
    res = res and dsv4CanReuseTensor1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.items.len);
    res = res and dsv4CanReuseTensor1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.items.len);
    res = res and dsv4CanReuseTensor1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.items.len);
    res = res and dsv4CanReuseTensor1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.items.len);
    res = res and dsv4CanReuseTensor1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.items.len);
    res = res and dsv4CanReuseTensor1d(inp.state_read_idxs, plan.state_read_idxs.items.len);
    res = res and dsv4CanReuseTensor1d(inp.state_write_idxs, plan.state_write_idxs.items.len);
    res = res and dsv4CanReuseTensor1d(inp.state_write_pos, plan.state_write_pos.items.len);
    res = res and dsv4CanReuseKqMask(inp.kq_mask, plan, n_tokens, n_stream);
    return res;
}

/// Ports `dsv4_build_input_1d` (llama-graph.cpp:1174 @1579b0254): no
/// tensor for an empty list.
fn dsv4BuildInput1d(ctx: *mod.impl.llama_c.ggml_context, ty: mod.impl.llama_c.enum_ggml_type, ne0: usize, comptime prefix: []const u8, name: []const u8, comptime suffix: []const u8) ?*mod.impl.llama_c.ggml_tensor {
    if (ne0 == 0) return null;

    const res: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_1d(ctx, ty, @intCast(ne0));
    mod.impl.llama_c.ggml_set_input(res);
    var buf: [64]u8 = undefined;
    const full = std.mem.printSentinel(&buf, prefix ++ "{s}" ++ suffix, .{name}, 0) catch unreachable;
    _ = mod.impl.llama_c.ggml_set_name(res, full.ptr);
    return res;
}

/// Ports `dsv4_build_comp_inputs` (llama-graph.cpp:1190 @1579b0254): the
/// mask is f16 for flash attention, and always for the lightning indexer.
fn dsv4BuildCompInputs(ctx: *mod.impl.llama_c.ggml_context, inp: *InpDsv4Comp, plan: *const mod.kv_cache_dsv4.CompPlan, name: []const u8, cparams: *const mod.cparams.Cparams, n_stream: i64) void {
    inp.state_pos = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, plan.state_pos.items.len, "dsv4_", name, "_state_pos");
    inp.state_persist_src_idxs = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, plan.state_persist_src_idxs.items.len, "dsv4_", name, "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, plan.state_persist_dst_idxs.items.len, "dsv4_", name, "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, plan.state_restore_src_idxs.items.len, "dsv4_", name, "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, plan.state_restore_dst_idxs.items.len, "dsv4_", name, "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, plan.state_snapshot_src_idxs.items.len, "dsv4_", name, "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, plan.state_snapshot_dst_idxs.items.len, "dsv4_", name, "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, plan.state_read_idxs.items.len, "dsv4_", name, "_state_read_idxs");
    inp.state_write_idxs = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I64, plan.state_write_idxs.items.len, "dsv4_", name, "_state_write_idxs");
    inp.state_write_pos = dsv4BuildInput1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, plan.state_write_pos.items.len, "dsv4_", name, "_state_write_pos");

    if (plan.n_kv > 0) {
        const n_tokens: i64 = @intCast(plan.n_visible.items.len);

        mod.impl.assert(n_stream > 0, "llama-graph.cpp", 1211, "n_stream > 0");
        mod.impl.assert(@rem(n_tokens, n_stream) == 0, "llama-graph.cpp", 1212, "n_tokens%n_stream == 0");

        const is_lid = std.mem.eql(u8, name, "lid");
        const use_f16 = is_lid or cparams.flash_attn;
        const m: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_4d(ctx, if (use_f16) mod.impl.llama_c.GGML_TYPE_F16 else mod.impl.llama_c.GGML_TYPE_F32, plan.n_kv, @divTrunc(n_tokens, n_stream), 1, n_stream);
        inp.kq_mask = m;
        mod.impl.llama_c.ggml_set_input(m);
        var buf: [64]u8 = undefined;
        const full = std.mem.printSentinel(&buf, "dsv4_{s}_kq_mask", .{name}, 0) catch unreachable;
        _ = mod.impl.llama_c.ggml_set_name(m, full.ptr);
    }
}

/// Ports `llm_graph_input_dsv4` (llama-graph.h:662 @1579b0254): the raw
/// cache's inputs and each compressor's plan.
pub const InpDsv4 = struct {
    inp_raw: *InpDsv4Raw,
    inp_csa: InpDsv4Comp = .{},
    inp_hca: InpDsv4Comp = .{},
    inp_lid: InpDsv4Comp = .{},
    cparams: mod.cparams.Cparams,
    mctx: *const mod.kv_cache_dsv4.Dsv4Context,
    /// `LLAMA_GRAPH_INPUT_DEBUG`, as the base input reads it.
    debug: c_int = 0,

    pub fn getRaw(self: *const InpDsv4) *InpDsv4Raw {
        return self.inp_raw;
    }
    pub fn getCsa(self: *const InpDsv4) *const InpDsv4Comp {
        return &self.inp_csa;
    }
    pub fn getHca(self: *const InpDsv4) *const InpDsv4Comp {
        return &self.inp_hca;
    }
    pub fn getLid(self: *const InpDsv4) *const InpDsv4Comp {
        return &self.inp_lid;
    }

    pub fn deinit(self: *InpDsv4) void {
        std.heap.c_allocator.destroy(self.inp_raw);
    }

    /// Ports `llm_graph_input_dsv4`'s `set_input` (llama-graph.cpp:1230 @1579b0254).
    pub fn setInput(self: *InpDsv4, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const plan_csa = self.mctx.getCsaPlanFor(ubatch);
        const plan_hca = self.mctx.getHcaPlanFor(ubatch);
        const plan_lid = self.mctx.getLidPlanFor(ubatch);
        const n_stream = plan_csa.n_stream;

        self.inp_raw.mctx = self.mctx.getRaw();
        self.inp_raw.setInput(ubatch);

        dsv4SetCompInputs(&self.inp_csa, plan_csa, "csa", self.debug > 0, ubatch.n_tokens, n_stream);
        dsv4SetCompInputs(&self.inp_hca, plan_hca, "hca", self.debug > 0, ubatch.n_tokens, n_stream);
        dsv4SetCompInputs(&self.inp_lid, plan_lid, "lid", self.debug > 0, ubatch.n_tokens, n_stream);
    }

    /// Ports `llm_graph_input_dsv4`'s `can_reuse` (llama-graph.cpp:1244 @1579b0254).
    pub fn canReuse(self: *InpDsv4, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.kv_cache_dsv4.Dsv4Context);

        self.mctx = mctx;
        self.inp_raw.mctx = mctx.getRaw();

        var res = true;

        const plan_csa = mctx.getCsaPlanFor(&params.ubatch);
        const plan_hca = mctx.getHcaPlanFor(&params.ubatch);
        const plan_lid = mctx.getLidPlanFor(&params.ubatch);
        const n_stream = plan_csa.n_stream;

        const raw_ctx = mctx.getRaw();
        self.inp_raw.mctx = raw_ctx;

        if (self.inp_raw.self_k_idxs) |t| {
            if (t.buffer != null) res = res and t.ne[0] == raw_ctx.getNWrite();
        }
        if (self.inp_raw.self_attn_mask.raw) |m| {
            if (m.buffer != null) res = res and dsv4CanReuseRawKqMask(m, raw_ctx, &params.ubatch, n_stream);
        }

        res = res and dsv4CanReuseCompInput(&self.inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
        res = res and dsv4CanReuseCompInput(&self.inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
        res = res and dsv4CanReuseCompInput(&self.inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);

        return res;
    }
};

/// Ports `llm_graph_input_mem_hybrid` (llama-graph.h:724 @1579b0254).
pub const InpMemHybrid = struct {
    inp_attn: *InpAttnKv,
    inp_rs: *InpRs,
    cparams: mod.cparams.Cparams,
    mctx: *const mod.memory_hybrid.HybridContext,

    pub fn getAttn(self: *const InpMemHybrid) *InpAttnKv {
        return self.inp_attn;
    }
    pub fn getRecr(self: *const InpMemHybrid) *InpRs {
        return self.inp_rs;
    }

    pub fn deinit(self: *InpMemHybrid) void {
        std.heap.c_allocator.destroy(self.inp_attn);
        std.heap.c_allocator.destroy(self.inp_rs);
    }

    /// Ports `llm_graph_input_mem_hybrid`'s `set_input` (llama-graph.cpp:1310 @1579b0254).
    pub fn setInput(self: *InpMemHybrid, ubatch: ?*const mod.batch.Ubatch) void {
        const attn = self.mctx.getAttn();
        attn.setInputKIdxs(self.inp_attn.self_k_idxs.?, ubatch.?);
        attn.setInputVIdxs(self.inp_attn.self_v_idxs.?, ubatch.?);
        // kv_rows and the mask stay unallocated if all attention layers have
        // their own (e.g. qwen4exp QSA)
        attn.setInputAttnMask(&self.inp_attn.self_attn_mask, ubatch.?, self.cparams.causal_attn);

        const recr = self.mctx.getRecr();
        const n_rs = recr.getNRs();
        if (self.inp_rs.s_copy) |s_copy| {
            mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(s_copy.buffer), "llama-graph.cpp", 1320, "ggml_backend_buffer_is_host(inp_rs->s_copy->buffer)");
            const data: [*]i32 = @ptrCast(@alignCast(s_copy.data));
            for (0..n_rs) |i| data[i] = recr.sCopy(@intCast(i));
        }

        self.inp_rs.setInputRep(recr, ubatch);
    }

    /// Ports `llm_graph_input_mem_hybrid`'s `can_reuse` (llama-graph.cpp:1332 @1579b0254).
    pub fn canReuse(self: *InpMemHybrid, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.memory_hybrid.HybridContext);
        self.mctx = mctx;
        const recr = mctx.getRecr();
        var res = true;
        res = res and self.inp_attn.self_k_idxs.?.ne[0] == params.ubatch.n_tokens;
        res = res and canReuseAttnMask(&self.inp_attn.self_attn_mask, mctx.getAttn(), &params.ubatch, &params.cparams);
        res = res and self.inp_rs.s_copy.?.ne[0] == recr.getNRs();
        res = res and self.inp_rs.s_copy_main.?.ne[0] == params.ubatch.n_seqs;
        res = res and self.inp_rs.head == recr.getHead();
        res = res and self.inp_rs.rs_z == recr.getRsZ();
        res = res and self.inp_rs.rs_in_place == recr.getRsInPlace();
        return res;
    }
};

/// Ports `llm_graph_input_mem_hybrid_iswa` (llama-graph.h:780 @1579b0254):
/// a hybrid memory's inputs with an iSWA attention half.
pub const InpMemHybridIswa = struct {
    inp_attn: *InpAttnKvIswa,
    inp_rs: *InpRs,
    cparams: mod.cparams.Cparams,
    mctx: *const mod.memory_hybrid_iswa.HybridIswaContext,

    pub fn getAttn(self: *const InpMemHybridIswa) *InpAttnKvIswa {
        return self.inp_attn;
    }
    pub fn getRecr(self: *const InpMemHybridIswa) *InpRs {
        return self.inp_rs;
    }

    pub fn deinit(self: *InpMemHybridIswa) void {
        std.heap.c_allocator.destroy(self.inp_attn);
        std.heap.c_allocator.destroy(self.inp_rs);
    }

    /// Ports `llm_graph_input_mem_hybrid_iswa`'s `set_input`
    /// (llama-graph.cpp:1403 @1579b0254): each half's tensors are set only
    /// when allocated, since a model may have no layers on one side of the
    /// window.
    pub fn setInput(self: *InpMemHybridIswa, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const attn_ctx = self.mctx.getAttn();
        const inp_attn = self.inp_attn;

        if (InpAttnKvIswa.allocated(inp_attn.self_k_idxs)) |t| {
            attn_ctx.getBase().setInputKIdxs(t, ubatch);
            attn_ctx.getBase().setInputVIdxs(inp_attn.self_v_idxs.?, ubatch);
        }

        if (InpAttnKvIswa.allocated(inp_attn.self_attn_mask.raw) != null) attn_ctx.getBase().setInputAttnMask(&inp_attn.self_attn_mask, ubatch, self.cparams.causal_attn);

        if (InpAttnKvIswa.allocated(inp_attn.self_k_idxs_swa)) |t| {
            attn_ctx.getSwa().setInputKIdxs(t, ubatch);
            attn_ctx.getSwa().setInputVIdxs(inp_attn.self_v_idxs_swa.?, ubatch);
        }

        if (InpAttnKvIswa.allocated(inp_attn.self_attn_mask_swa.raw) != null) attn_ctx.getSwa().setInputAttnMask(&inp_attn.self_attn_mask_swa, ubatch, self.cparams.causal_attn);

        const recr = self.mctx.getRecr();
        const n_rs = recr.getNRs();
        if (self.inp_rs.s_copy) |s_copy| {
            mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(s_copy.buffer), "llama-graph.cpp", 1429, "ggml_backend_buffer_is_host(inp_rs->s_copy->buffer)");
            const data: [*]i32 = @ptrCast(@alignCast(s_copy.data));
            // Copy destinations are always between head and head + n.
            for (0..n_rs) |i| data[i] = recr.sCopy(@intCast(i));
        }

        self.inp_rs.setInputRep(recr, ubatch);
    }

    /// Ports `llm_graph_input_mem_hybrid_iswa`'s `can_reuse`
    /// (llama-graph.cpp:1441 @1579b0254). Unlike the plain iSWA input's,
    /// the masks are checked whether or not they are allocated.
    pub fn canReuse(self: *InpMemHybridIswa, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.memory_hybrid_iswa.HybridIswaContext);
        self.mctx = mctx;
        const attn_ctx = mctx.getAttn();
        const recr = mctx.getRecr();
        const inp_attn = self.inp_attn;

        var res = true;

        // The C++'s TODO leaves the V indices unchecked, here as there.
        if (InpAttnKvIswa.allocated(inp_attn.self_k_idxs)) |t| res = res and t.ne[0] == params.ubatch.n_tokens;
        res = canReuseAttnMask(&inp_attn.self_attn_mask, attn_ctx.getBase(), &params.ubatch, &params.cparams) and res;
        if (InpAttnKvIswa.allocated(inp_attn.self_k_idxs_swa)) |t| res = res and t.ne[0] == params.ubatch.n_tokens;
        res = canReuseAttnMask(&inp_attn.self_attn_mask_swa, attn_ctx.getSwa(), &params.ubatch, &params.cparams) and res;

        res = res and self.inp_rs.s_copy.?.ne[0] == recr.getNRs();
        res = res and self.inp_rs.s_copy_main.?.ne[0] == params.ubatch.n_seqs;
        res = res and self.inp_rs.head == recr.getHead();
        res = res and self.inp_rs.rs_z == recr.getRsZ();
        res = res and self.inp_rs.rs_in_place == recr.getRsInPlace();
        return res;
    }
};

/// Ports `llm_graph_input_mem_hybrid_iswa_rel` (llama-graph.h:811
/// @1579b0254): a hybrid iSWA memory with a per-head attention bias that
/// depends on the distance from the query to the cell (Inkling). The KQ
/// masks are always dense (no kv_rows) and are filled from the same cells
/// as the distances, so the bias gathered by distance lines up with the
/// mask.
pub const InpMemHybridIswaRel = struct {
    inp_attn: *InpAttnKvIswa,
    inp_rs: *InpRs,

    /// I32 `[n_kv, n_batch]`: the distance from the token to the cell,
    /// `extent` for the empty, future and more distant cells.
    self_rel_pos: ?*mod.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_kv_swa, n_batch]`.
    self_rel_pos_swa: ?*mod.impl.llama_c.ggml_tensor = null,

    /// The distance the bias tables of the full layers stop at.
    extent: u32,
    /// The distance the bias tables of the SWA layers stop at.
    extent_swa: u32,

    cparams: mod.cparams.Cparams,
    mctx: *const mod.memory_hybrid_iswa.HybridIswaContext,

    pub fn getAttn(self: *const InpMemHybridIswaRel) *InpAttnKvIswa {
        return self.inp_attn;
    }
    pub fn getRecr(self: *const InpMemHybridIswaRel) *InpRs {
        return self.inp_rs;
    }

    pub fn deinit(self: *InpMemHybridIswaRel) void {
        std.heap.c_allocator.destroy(self.inp_attn);
        std.heap.c_allocator.destroy(self.inp_rs);
    }

    /// Ports `llm_graph_input_mem_hybrid_iswa_rel`'s `set_input`
    /// (llama-graph.cpp:1477 @1579b0254): each half's tensors are set only
    /// when allocated, since a model may have no layers on one side of the
    /// window.
    pub fn setInput(self: *InpMemHybridIswaRel, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const attn_ctx = self.mctx.getAttn();
        const inp_attn = self.inp_attn;

        // base tensors may not be allocated if there are no non-SWA
        // attention layers
        if (InpAttnKvIswa.allocated(inp_attn.self_k_idxs)) |t| {
            attn_ctx.getBase().setInputKIdxs(t, ubatch);
            attn_ctx.getBase().setInputVIdxs(inp_attn.self_v_idxs.?, ubatch);
        }

        if (InpAttnKvIswa.allocated(inp_attn.self_attn_mask.raw) != null) {
            attn_ctx.getBase().setInputAttnMask(&inp_attn.self_attn_mask, ubatch, self.cparams.causal_attn);
        }

        if (self.self_rel_pos.?.buffer != null) {
            attn_ctx.getBase().setInputRelativePos(self.self_rel_pos.?, ubatch, self.extent);
        }

        // swa tensors may not be allocated if there are no SWA attention
        // layers
        if (InpAttnKvIswa.allocated(inp_attn.self_k_idxs_swa)) |t| {
            attn_ctx.getSwa().setInputKIdxs(t, ubatch);
            attn_ctx.getSwa().setInputVIdxs(inp_attn.self_v_idxs_swa.?, ubatch);
        }

        if (InpAttnKvIswa.allocated(inp_attn.self_attn_mask_swa.raw) != null) {
            attn_ctx.getSwa().setInputAttnMask(&inp_attn.self_attn_mask_swa, ubatch, self.cparams.causal_attn);
        }

        if (self.self_rel_pos_swa.?.buffer != null) {
            attn_ctx.getSwa().setInputRelativePos(self.self_rel_pos_swa.?, ubatch, self.extent_swa);
        }

        const recr = self.mctx.getRecr();
        const n_rs = recr.getNRs();
        if (self.inp_rs.s_copy) |s_copy| {
            mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(s_copy.buffer), "llama-graph.cpp", 1511, "ggml_backend_buffer_is_host(inp_rs->s_copy->buffer)");
            const data: [*]i32 = @ptrCast(@alignCast(s_copy.data));
            // Copy destinations are always between head and head + n.
            for (0..n_rs) |i| data[i] = recr.sCopy(@intCast(i));
        }

        self.inp_rs.setInputRep(recr, ubatch);
    }

    /// Ports `llm_graph_input_mem_hybrid_iswa_rel`'s `can_reuse`
    /// (llama-graph.cpp:1523 @1579b0254). The masks are always dense, see
    /// `Builder.buildInpMemHybridIswaRel`.
    pub fn canReuse(self: *InpMemHybridIswaRel, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.memory_hybrid_iswa.HybridIswaContext);
        self.mctx = mctx;
        const attn_ctx = mctx.getAttn();
        const recr = mctx.getRecr();
        const inp_attn = self.inp_attn;

        var res = true;

        // base tensors may not be allocated if there are no non-SWA
        // attention layers
        if (InpAttnKvIswa.allocated(inp_attn.self_k_idxs)) |t| res = res and t.ne[0] == params.ubatch.n_tokens;

        res = canReuseKqMask(inp_attn.self_attn_mask.raw.?, attn_ctx.getBase(), &params.ubatch, &params.cparams) and res;

        res = res and self.self_rel_pos.?.ne[0] == attn_ctx.getBase().getNKv();
        res = res and self.self_rel_pos.?.ne[1] == params.ubatch.n_tokens;

        // swa tensors may not be allocated if there are no SWA attention
        // layers
        if (InpAttnKvIswa.allocated(inp_attn.self_k_idxs_swa)) |t| res = res and t.ne[0] == params.ubatch.n_tokens;

        res = canReuseKqMask(inp_attn.self_attn_mask_swa.raw.?, attn_ctx.getSwa(), &params.ubatch, &params.cparams) and res;

        res = res and self.self_rel_pos_swa.?.ne[0] == attn_ctx.getSwa().getNKv();
        res = res and self.self_rel_pos_swa.?.ne[1] == params.ubatch.n_tokens;

        res = res and self.inp_rs.s_copy.?.ne[0] == recr.getNRs();

        res = res and self.inp_rs.s_copy_main.?.ne[0] == params.ubatch.n_seqs;

        res = res and self.inp_rs.head == recr.getHead();
        res = res and self.inp_rs.rs_z == recr.getRsZ();
        res = res and self.inp_rs.rs_in_place == recr.getRsInPlace();

        return res;
    }
};

/// Ports `llm_graph_input_mem_hybrid_k` (llama-graph.h:752 @1579b0254): a
/// hybrid memory whose attention half is a K-only (MLA) cache.
pub const InpMemHybridK = struct {
    inp_attn: *InpAttnK,
    inp_rs: *InpRs,
    cparams: mod.cparams.Cparams,
    mctx: *const mod.memory_hybrid.HybridContext,

    pub fn getAttn(self: *const InpMemHybridK) *InpAttnK {
        return self.inp_attn;
    }
    pub fn getRecr(self: *const InpMemHybridK) *InpRs {
        return self.inp_rs;
    }

    pub fn deinit(self: *InpMemHybridK) void {
        std.heap.c_allocator.destroy(self.inp_attn);
        std.heap.c_allocator.destroy(self.inp_rs);
    }

    /// Ports `llm_graph_input_mem_hybrid_k`'s `set_input` (llama-graph.cpp:1358 @1579b0254).
    pub fn setInput(self: *InpMemHybridK, ubatch: ?*const mod.batch.Ubatch) void {
        const attn = self.mctx.getAttn();
        attn.setInputKIdxs(self.inp_attn.self_k_idxs.?, ubatch.?);
        // left unallocated if all attention layers have their own (e.g. glm5-next DSA)
        if (self.inp_attn.self_attn_mask.raw.?.buffer != null) {
            attn.setInputAttnMask(&self.inp_attn.self_attn_mask, ubatch.?, self.cparams.causal_attn);
        }

        const recr = self.mctx.getRecr();
        const n_rs = recr.getNRs();
        if (self.inp_rs.s_copy) |s_copy| {
            mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(s_copy.buffer), "llama-graph.cpp", 1369, "ggml_backend_buffer_is_host(inp_rs->s_copy->buffer)");
            const data: [*]i32 = @ptrCast(@alignCast(s_copy.data));
            for (0..n_rs) |i| data[i] = recr.sCopy(@intCast(i));
        }

        self.inp_rs.setInputRep(recr, ubatch);
    }

    /// Ports `llm_graph_input_mem_hybrid_k`'s `can_reuse` (llama-graph.cpp:1381 @1579b0254).
    pub fn canReuse(self: *InpMemHybridK, params: *const Params) bool {
        const mctx = params.mctx.?.cast(mod.memory_hybrid.HybridContext);
        self.mctx = mctx;
        const recr = mctx.getRecr();
        var res = true;
        res = res and self.inp_attn.self_k_idxs.?.ne[0] == params.ubatch.n_tokens;
        res = res and canReuseAttnMask(&self.inp_attn.self_attn_mask, mctx.getAttn(), &params.ubatch, &params.cparams);
        res = res and self.inp_rs.s_copy.?.ne[0] == recr.getNRs();
        res = res and self.inp_rs.s_copy_main.?.ne[0] == params.ubatch.n_seqs;
        res = res and self.inp_rs.head == recr.getHead();
        res = res and self.inp_rs.rs_z == recr.getRsZ();
        res = res and self.inp_rs.rs_in_place == recr.getRsInPlace();
        return res;
    }
};

/// Ports `llm_graph_input_sampling` (llama-graph.h:850 @1579b0254).
pub const InpSampling = struct {
    samplers: SamplerMap,

    pub fn deinit(self: *InpSampling) void {
        self.samplers.deinit();
    }

    /// Ports `llm_graph_input_sampling`'s `set_input` (llama-graph.cpp:1565
    /// @1579b0254): only the samplers of the ubatch's outputs.
    ///
    /// The C++ walks a `std`'s `unordered_set` of the active sequences; each
    /// sampler's `backend_set_input` touches only its own state, so the
    /// order is not observable, and this walks them in sequence order.
    pub fn setInput(self: *InpSampling, ubatch_: ?*const mod.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        var active = std.bit_set.StaticBitSet(mod.cparams.max_seq).empty;
        for (0..ubatch.n_tokens) |i| {
            if (ubatch.output[i] != 0) active.set(@intCast(ubatch.seq_id[i][0]));
        }
        var it = active.iterator(.{});
        while (it.next()) |seq_id| {
            const sampler = self.samplers.get(@intCast(seq_id)) orelse continue;
            if (sampler.*.iface.*.backend_set_input) |f| f(sampler);
        }
    }

    /// Ports `llm_graph_input_sampling`'s `can_reuse` (llama-graph.cpp:1588 @1579b0254).
    pub fn canReuse(self: *InpSampling, params: *const Params) bool {
        if (self.samplers.items.items.len != params.samplers.items.items.len) return false;
        for (params.samplers.items.items) |e| {
            if (self.samplers.get(e.seq_id) != e.sampler) return false;
        }
        return true;
    }
};

/// `std::map<llama_seq_id, llama_sampler *>`: kept sorted by sequence.
pub const SamplerMap = struct {
    items: std.ArrayList(Entry) = .empty,

    pub const Entry = struct { seq_id: i32, sampler: *mod.impl.llama_c.llama_sampler };

    /// Return: a copy, the caller's to `deinit`.
    pub fn clone(self: *const SamplerMap) SamplerMap {
        var out: SamplerMap = .{};
        out.items.appendSlice(std.heap.c_allocator, self.items.items) catch oom();
        return out;
    }

    /// Return: nothing.
    pub fn deinit(self: *SamplerMap) void {
        self.items.deinit(std.heap.c_allocator);
    }

    /// Return: the sampler for `seq_id`, or null.
    pub fn get(self: *const SamplerMap, seq_id: i32) ?*mod.impl.llama_c.llama_sampler {
        for (self.items.items) |e| if (e.seq_id == seq_id) return e.sampler;
        return null;
    }

    /// Sets or replaces `seq_id`'s sampler.
    ///
    /// Return: nothing.
    pub fn put(self: *SamplerMap, seq_id: i32, sampler: *mod.impl.llama_c.llama_sampler) void {
        var pos: usize = 0;
        while (pos < self.items.items.len) : (pos += 1) {
            if (self.items.items[pos].seq_id == seq_id) {
                self.items.items[pos].sampler = sampler;
                return;
            }
            if (self.items.items[pos].seq_id > seq_id) break;
        }
        self.items.insert(std.heap.c_allocator, pos, .{ .seq_id = seq_id, .sampler = sampler }) catch oom();
    }

    /// Removes `seq_id`'s sampler, if any.
    ///
    /// Return: whether there was one.
    pub fn remove(self: *SamplerMap, seq_id: i32) bool {
        for (self.items.items, 0..) |e, i| {
            if (e.seq_id == seq_id) {
                _ = self.items.orderedRemove(i);
                return true;
            }
        }
        return false;
    }

    /// Ports `llm_graph_params`'s `samplers_equal` (llama-graph.h:903 @1579b0254).
    pub fn eql(lhs: *const SamplerMap, rhs: *const SamplerMap) bool {
        if (lhs.items.items.len != rhs.items.items.len) return false;
        for (lhs.items.items) |e| {
            if (rhs.get(e.seq_id) != e.sampler) return false;
        }
        return true;
    }
};

/// Ports `build_attn_inp_kq_mask` (llama-graph.cpp:33 @1579b0254);
/// `force_f16` is the C++'s defaulted argument, false at its default.
fn buildAttnInpKqMask(ctx: *mod.impl.llama_c.ggml_context, mctx: *const mod.kv_cache.KvCacheContext, ubatch: *const mod.batch.Ubatch, cparams: *const mod.cparams.Cparams, force_f16: bool) *mod.impl.llama_c.ggml_tensor {
    const n_kv: i64 = mctx.getNKv();
    const n_tokens: i64 = ubatch.n_tokens;
    const n_stream: i64 = if (cparams.kv_unified) 1 else ubatch.n_seqs_unq;
    // Flash attention and the lightning indexer require an f16 mask.
    const ty: mod.impl.llama_c.enum_ggml_type = if (cparams.flash_attn or force_f16) mod.impl.llama_c.GGML_TYPE_F16 else mod.impl.llama_c.GGML_TYPE_F32;
    const res = mod.impl.llama_c.ggml_new_tensor_4d(ctx, ty, n_kv, @divTrunc(n_tokens, n_stream), 1, n_stream);
    mod.impl.llama_c.ggml_set_input(res);
    _ = mod.impl.llama_c.ggml_set_name(res, "attn_inp_kq_mask");
    return res;
}

/// Ports `can_reuse_kq_mask` (llama-graph.cpp:53 @1579b0254).
fn canReuseKqMask(kq_mask: *const mod.impl.llama_c.ggml_tensor, mctx: *const mod.kv_cache.KvCacheContext, ubatch: *const mod.batch.Ubatch, cparams: *const mod.cparams.Cparams) bool {
    const n_kv: i64 = mctx.getNKv();
    const n_tokens: i64 = ubatch.n_tokens;
    const n_stream: i64 = if (cparams.kv_unified) 1 else ubatch.n_seqs_unq;
    var res = true;
    res = res and (kq_mask.ne[0] == n_kv);
    res = res and (kq_mask.ne[1] == @divTrunc(n_tokens, n_stream));
    res = res and (kq_mask.ne[2] == 1);
    res = res and (kq_mask.ne[3] == n_stream);
    return res;
}

/// Ports `can_reuse_attn_mask` (llama-graph.cpp:72 @1579b0254).
fn canReuseAttnMask(attn_mask: *const AttnMask, mctx: *const mod.kv_cache.KvCacheContext, ubatch: *const mod.batch.Ubatch, cparams: *const mod.cparams.Cparams) bool {
    const n_kv_rows: u32 = if (cparams.fused_kv_rows) mctx.getNKvRows() else 0;
    const n_slices = mod.kv_cache.KvCache.getNKvSlices(ubatch);
    const n_tokens: i64 = ubatch.n_tokens;

    // The current ubatch uses rows only when rows are enabled and it can
    // split into streams.
    const use_rows = n_kv_rows > 0 and n_slices > 0;

    // The previous mask and the current ubatch must agree on the layout.
    if (use_rows != (attn_mask.rows != null)) {
        return false;
    }

    if (!use_rows) {
        return canReuseKqMask(attn_mask.raw.?, mctx, ubatch, cparams);
    }

    const rows = attn_mask.rows.?;
    const raw = attn_mask.raw.?;
    var res = true;
    res = res and attn_mask.n_kv == mctx.getNKv();
    res = res and rows.ne[0] == n_kv_rows;
    res = res and rows.ne[1] == n_slices;
    res = res and raw.ne[0] == n_kv_rows;
    res = res and raw.ne[1] == @divTrunc(n_tokens, n_slices);
    res = res and raw.ne[3] == n_slices;

    return res;
}

/// Ports `build_attn_inp_attn_mask` (llama-graph.cpp:105 @1579b0254): the KQ
/// mask over the cell lists of kv_rows, or over the whole cache when kv_rows
/// are not used.
fn buildAttnInpAttnMask(ctx: *mod.impl.llama_c.ggml_context, mctx: *const mod.kv_cache.KvCacheContext, ubatch: *const mod.batch.Ubatch, cparams: *const mod.cparams.Cparams) AttnMask {
    var attn_mask: AttnMask = .{};

    attn_mask.n_kv = mctx.getNKv();

    const n_kv_rows: u32 = if (cparams.fused_kv_rows) mctx.getNKvRows() else 0;

    if (n_kv_rows == 0) {
        attn_mask.rows = null;
        attn_mask.raw = buildAttnInpKqMask(ctx, mctx, ubatch, cparams, false);
    } else {
        const n_slices = mod.kv_cache.KvCache.getNKvSlices(ubatch);

        const rows = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_I32, n_kv_rows, n_slices);
        mod.impl.llama_c.ggml_set_input(rows);
        _ = mod.impl.llama_c.ggml_set_name(rows, "attn_inp_kv_rows");
        attn_mask.rows = rows;

        const raw = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F16, n_kv_rows, ubatch.n_tokens / n_slices, 1, n_slices);
        mod.impl.llama_c.ggml_set_input(raw);
        _ = mod.impl.llama_c.ggml_set_name(raw, "attn_inp_kq_mask");
        attn_mask.raw = raw;
    }

    return attn_mask;
}

// -----------------------------------------------------------------------------
// Parameters and results

/// The `llm_graph_cb` callback (llama-graph.h:873 @1579b0254): called on
/// every named tensor as the graph is built.
pub const Callback = struct {
    ctx: ?*anyopaque = null,
    func: ?*const fn (ctx: ?*anyopaque, ubatch: *const mod.batch.Ubatch, cur: *mod.impl.llama_c.ggml_tensor, name: [*:0]const u8, il: c_int) void = null,
};

/// Mirrors `llm_graph_params` (llama-graph.h:877 @1579b0254). The
/// hyperparameters, precision policy and Hadamard folds are the model's.
pub const Params = struct {
    model: *const mod.model.Model,
    cparams: mod.cparams.Cparams = .{},
    /// A copy, holding a reference to the ubatch's data.
    ubatch: mod.batch.Ubatch = .{},
    gtype: GraphType = .default,
    sched: mod.impl.llama_c.ggml_backend_sched_t = null,
    backend_cpu: mod.impl.llama_c.ggml_backend_t = null,
    cvec: ?*const mod.adapter.Cvec = null,
    loras: ?*const mod.adapter.Loras = null,
    mctx: ?mod.memory.Context = null,
    cross: ?*const Cross = null,
    moe_cache: ?*const mod.moe_cache.MoeCache = null,
    /// This context's layer input device buffer (written).
    layer_inp_dev: ?*mod.impl.llama_c.ggml_tensor = null,
    /// `ctx_other`'s layer input device buffer (read).
    layer_inp_src: ?*mod.impl.llama_c.ggml_tensor = null,
    /// This context's `h_nextn` device buffer (written).
    h_nextn_dev: ?*mod.impl.llama_c.ggml_tensor = null,
    /// `ctx_state_src`'s `h_nextn` device buffer (read).
    h_nextn_src: ?*mod.impl.llama_c.ggml_tensor = null,
    w_scales: ?*const mod.model.WeightScales = null,
    samplers: SamplerMap = .{},
    n_outputs: u32 = 0,
    cb: Callback = .{},
    res: ?*Result = null,

    /// Return: a copy that owns its own references, for `set_params`.
    pub fn clone(self: *const Params) Params {
        var out = self.*;
        out.ubatch.retain();
        out.samplers = self.samplers.clone();
        return out;
    }

    /// Releases what `clone` took.
    ///
    /// Return: nothing.
    pub fn deinit(self: *Params) void {
        self.ubatch.release();
        self.samplers.deinit();
    }

    /// Ports `llm_graph_params`'s `allow_reuse` (llama-graph.h:926 @1579b0254):
    /// whether `other` would build a graph of the same topology.
    pub fn allowReuse(self: *const Params, other: *const Params) bool {
        const u = &self.ubatch;
        const o = &other.ubatch;
        var can_reuse_ubatch =
            u.equalSeqs() == o.equalSeqs() and
            u.n_tokens == o.n_tokens and
            u.n_seq_tokens == o.n_seq_tokens and
            u.n_seqs == o.n_seqs and
            u.n_seqs_unq == o.n_seqs_unq and
            u.isMixed() == o.isMixed() and
            ((u.token == null and o.token == null) or
                (u.embd == null and o.embd == null) or
                (u.token != null and o.token != null and u.embd != null and o.embd != null)) and
            ((u.embd_state == null) == (o.embd_state == null)) and
            ((u.embd_row == null) == (o.embd_row == null));

        // With equal_seqs splits, the participating sequences must match.
        if (can_reuse_ubatch and u.equalSeqs()) {
            if (u.data == null) {
                can_reuse_ubatch = false;
            } else {
                for (0..u.n_seqs_unq) |s| {
                    can_reuse_ubatch = can_reuse_ubatch and u.seq_id_unq[s] == o.seq_id_unq[s];
                }
            }
        }
        if (!can_reuse_ubatch) return false;
        if (self.n_outputs != other.n_outputs) return false;
        if (!SamplerMap.eql(&self.samplers, &other.samplers)) return false;
        if (self.samplers.items.items.len > 0) {
            if (u.data == null or o.data == null) return false;
            // The outputs must be the same for all samplers.
            for (0..u.n_tokens) |i| {
                if (u.output[i] != o.output[i] or u.seq_id[i][0] != o.seq_id[i][0]) return false;
            }
        }
        if (self.cparams.nextn_layer_offset != other.cparams.nextn_layer_offset) return false;
        return self.cparams.embeddings == other.cparams.embeddings and
            self.cparams.embeddings_nextn == other.cparams.embeddings_nextn and
            self.cparams.embeddings_nextn_masked == other.cparams.embeddings_nextn_masked and
            self.cparams.causal_attn == other.cparams.causal_attn and
            self.layer_inp_dev == other.layer_inp_dev and
            self.layer_inp_src == other.layer_inp_src and
            self.h_nextn_dev == other.h_nextn_dev and
            self.h_nextn_src == other.h_nextn_src and
            self.model == other.model and
            self.gtype == other.gtype and
            self.cvec == other.cvec and
            self.loras == other.loras and
            self.cross == other.cross;
    }
};

/// Mirrors `llm_graph_fused_node` (llama-graph.h:1005 @1579b0254).
pub const FusedNode = struct {
    op: FusedOp,
    tensor: *mod.impl.llama_c.ggml_tensor,
    il: c_int,
};

/// Ports `llm_graph_result` (llama-graph.h:1011 @1579b0254): a built graph,
/// its inputs, and the tensors the context reads back.
pub const Result = struct {
    const HdmdKey = struct { cur: *const mod.impl.llama_c.ggml_tensor, rot: *const mod.impl.llama_c.ggml_tensor };

    t_inp_tokens: ?*mod.impl.llama_c.ggml_tensor = null,
    /// `[n_embd_inp, n_tokens]`.
    t_inp_embd: ?*mod.impl.llama_c.ggml_tensor = null,
    t_logits: ?*mod.impl.llama_c.ggml_tensor = null,
    t_embd: ?*mod.impl.llama_c.ggml_tensor = null,
    t_embd_pooled: ?*mod.impl.llama_c.ggml_tensor = null,
    /// `[n_embd_out or 1, n_pooled]`, one row per span.
    t_embd_span: ?*mod.impl.llama_c.ggml_tensor = null,
    /// `[n_embd, n_outputs]`: the hidden state before the output norm.
    t_h_nextn: ?*mod.impl.llama_c.ggml_tensor = null,
    t_layer_inp: [mod.hparams.max_layers + 1]?*mod.impl.llama_c.ggml_tensor = @splat(null),
    t_sampled: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    t_sampled_probs: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    t_sampled_logits: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    t_candidates: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    /// Every sampling chain's tensors, active or not, kept alive as outputs.
    t_sampling_all: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    /// `[0]` is the `LLAMA_MOE_RANDOM_ROUTING` input, the rest are views of
    /// it.
    t_moe_ids: std.ArrayList(*mod.impl.llama_c.ggml_tensor) = .empty,

    inputs: std.ArrayList(Input) = .empty,
    fused_nodes: std.ArrayList(FusedNode) = .empty,

    /// The Hadamard-transformed activations, keyed by input and rotation:
    /// the folded weights that read one activation share one transform.
    hdmd_inputs: std.AutoHashMapUnmanaged(HdmdKey, *mod.impl.llama_c.ggml_tensor) = .empty,

    ctx_compute: ?*mod.impl.llama_c.ggml_context = null,
    /// The memory the compute context lives in.
    buf_compute_meta: []u8 = &.{},
    gf: ?*mod.impl.llama_c.ggml_cgraph = null,
    max_nodes: i64,

    /// The previous graph's parameters, for deciding on reuse.
    params: ?Params = null,
    debug: c_int = 0,

    /// Ports the constructor of `llm_graph_result` (llama-graph.cpp:1606 @1579b0254).
    ///
    /// Return: the result, the caller's to `destroy`.
    pub fn create(max_nodes: i64) *Result {
        const self = std.heap.c_allocator.create(Result) catch oom();
        self.* = .{ .max_nodes = max_nodes };
        self.reset();
        if (stdlib.env.getenv("LLAMA_GRAPH_RESULT_DEBUG")) |v| self.debug = stdlib.num.atoiC(v);
        return self;
    }

    /// Return: nothing.
    pub fn destroy(self: *Result) void {
        self.clearInputs();
        self.inputs.deinit(std.heap.c_allocator);
        self.fused_nodes.deinit(std.heap.c_allocator);
        self.hdmd_inputs.deinit(std.heap.c_allocator);
        self.t_sampled.deinit(std.heap.c_allocator);
        self.t_sampled_probs.deinit(std.heap.c_allocator);
        self.t_sampled_logits.deinit(std.heap.c_allocator);
        self.t_candidates.deinit(std.heap.c_allocator);
        self.t_sampling_all.deinit(std.heap.c_allocator);
        self.t_moe_ids.deinit(std.heap.c_allocator);
        if (self.ctx_compute) |ctx| mod.impl.llama_c.ggml_free(ctx);
        std.heap.c_allocator.free(self.buf_compute_meta);
        if (self.params) |*p| p.deinit();
        std.heap.c_allocator.destroy(self);
    }

    fn clearInputs(self: *Result) void {
        for (self.inputs.items) |inp| inp.vtable.destroy(inp.ptr);
        self.inputs.clearRetainingCapacity();
    }

    /// Ports `llm_graph_result`'s `get_max_nodes` (llama-graph.cpp:1613 @1579b0254).
    pub fn getMaxNodes(self: *const Result) i64 {
        return self.max_nodes;
    }

    pub fn getCtx(self: *const Result) *mod.impl.llama_c.ggml_context {
        return self.ctx_compute.?;
    }
    pub fn getGf(self: *const Result) *mod.impl.llama_c.ggml_cgraph {
        return self.gf.?;
    }
    pub fn getLogits(self: *const Result) ?*mod.impl.llama_c.ggml_tensor {
        return self.t_logits;
    }
    pub fn getEmbd(self: *const Result) ?*mod.impl.llama_c.ggml_tensor {
        return self.t_embd;
    }
    pub fn getEmbdPooled(self: *const Result) ?*mod.impl.llama_c.ggml_tensor {
        return self.t_embd_pooled;
    }

    pub fn getEmbdSpan(self: *const Result) ?*mod.impl.llama_c.ggml_tensor {
        return self.t_embd_span;
    }
    pub fn getHNextn(self: *const Result) ?*mod.impl.llama_c.ggml_tensor {
        return self.t_h_nextn;
    }
    pub fn getInpTokens(self: *const Result) ?*mod.impl.llama_c.ggml_tensor {
        return self.t_inp_tokens;
    }

    /// Ports `llm_graph_result`'s `set_max_nodes` (llama-graph.cpp:1617 @1579b0254).
    pub fn setMaxNodes(self: *Result, max_nodes: i64) void {
        self.max_nodes = max_nodes;
    }

    /// Ports `llm_graph_result`'s `reset` (llama-graph.cpp:1621 @1579b0254).
    pub fn reset(self: *Result) void {
        self.t_inp_tokens = null;
        self.t_inp_embd = null;
        self.t_logits = null;
        self.t_embd = null;
        self.t_embd_pooled = null;
        self.t_embd_span = null;
        self.t_h_nextn = null;
        self.t_layer_inp = @splat(null);
        self.t_sampled.clearRetainingCapacity();
        self.t_sampled_probs.clearRetainingCapacity();
        self.t_sampled_logits.clearRetainingCapacity();
        self.t_candidates.clearRetainingCapacity();
        self.t_sampling_all.clearRetainingCapacity();
        self.t_moe_ids.clearRetainingCapacity();

        if (self.params) |*p| p.deinit();
        self.params = null;

        self.clearInputs();
        self.fused_nodes.clearRetainingCapacity();
        self.hdmd_inputs.clearRetainingCapacity();

        if (self.ctx_compute) |ctx| mod.impl.llama_c.ggml_free(ctx);
        self.ctx_compute = null;

        const n_nodes: usize = @intCast(self.max_nodes);
        const meta_size = mod.impl.llama_c.ggml_tensor_overhead() * n_nodes + mod.impl.llama_c.ggml_graph_overhead_custom(n_nodes, false);
        if (meta_size != self.buf_compute_meta.len) {
            // a fresh allocation, never zeroed or copied: that would make
            // the whole reserve's pages resident
            std.heap.c_allocator.free(self.buf_compute_meta);
            self.buf_compute_meta = std.heap.c_allocator.alloc(u8, meta_size) catch oom();
        }

        self.ctx_compute = mod.impl.llama_c.ggml_init(.{
            .mem_size = self.buf_compute_meta.len,
            .mem_buffer = self.buf_compute_meta.ptr,
            .no_alloc = true,
        });
        self.gf = mod.impl.llama_c.ggml_new_graph_custom(self.ctx_compute, n_nodes, false);
    }

    /// Ports `llm_graph_result`'s `set_inputs` (llama-graph.cpp:1664 @1579b0254).
    pub fn setInputs(self: *Result, ubatch: ?*const mod.batch.Ubatch) void {
        for (self.inputs.items) |inp| inp.vtable.setInput(inp.ptr, ubatch);
    }

    /// Ports `llm_graph_result`'s `set_outputs` (llama-graph.cpp:1670 @1579b0254):
    /// layer inputs written to the device buffer are not outputs.
    pub fn setOutputs(self: *Result, params: *const Params) void {
        if (self.t_logits) |t| mod.impl.llama_c.ggml_set_output(t);
        if (self.t_embd) |t| mod.impl.llama_c.ggml_set_output(t);
        if (self.t_embd_pooled) |t| mod.impl.llama_c.ggml_set_output(t);
        if (self.t_embd_span) |t| mod.impl.llama_c.ggml_set_output(t);
        if (self.t_h_nextn) |t| mod.impl.llama_c.ggml_set_output(t);
        for (params.cparams.embeddings_layer_inp, 0..) |want, il| {
            if (params.cparams.embeddings_layer_inp_dev) break;
            if (want) {
                mod.impl.assert(self.t_layer_inp[il] != null, "llama-graph.cpp", 1690, "t_layer_inp[il] != nullptr && \"layer input tensor is null\"");
                mod.impl.llama_c.ggml_set_output(self.t_layer_inp[il]);
            }
        }
        // the chains are read on the host after compute, so keep every one alive
        for (self.t_sampling_all.items) |t| if (t) |x| mod.impl.llama_c.ggml_set_output(x);
    }

    /// Ports `llm_graph_result`'s `can_reuse` (llama-graph.cpp:1703 @1579b0254):
    /// whether this graph can serve `params` once its inputs are updated.
    pub fn canReuse(self: *Result, params: *const Params) bool {
        const prev = if (self.params) |*p| p else return false;
        if (!prev.allowReuse(params)) {
            if (self.debug > 1) mod.impl.logDebug("%s: cannot reuse graph due to incompatible graph parameters\n", .{"can_reuse"});
            return false;
        }
        if (self.debug > 1) mod.impl.logDebug("%s: checking compatibility of %d inputs:\n", .{ "can_reuse", @as(c_int, @intCast(self.inputs.items.len)) });
        var res = true;
        for (self.inputs.items) |inp| {
            const cur = inp.vtable.canReuse(inp.ptr, params);
            if (self.debug > 1) mod.impl.logDebug("%s: can_reuse = %d\n", .{ "placeholder", @as(c_int, @intFromBool(cur)) });
            res = res and cur;
        }
        if (self.debug > 0) mod.impl.logDebug("%s: can reuse graph = %d\n", .{ "can_reuse", @as(c_int, @intFromBool(res)) });
        return res;
    }

    /// Ports `llm_graph_result`'s `add_input` (llama-graph.cpp:1735 @1579b0254):
    /// the result takes ownership.
    ///
    /// Return: `p`.
    pub fn addInput(self: *Result, comptime T: type, p: *T) *T {
        self.inputs.append(std.heap.c_allocator, Input.of(T, p)) catch oom();
        return p;
    }

    /// Ports `llm_graph_result`'s `add_fused_node` (llama-graph.cpp:1740 @1579b0254).
    pub fn addFusedNode(self: *Result, node: FusedNode) void {
        self.fused_nodes.append(std.heap.c_allocator, node) catch oom();
    }

    /// Ports `llm_graph_result`'s `get_hdmd_input` (llama-graph.cpp:1744
    /// @1579b0254).
    ///
    /// Return: the transform of `cur` by `rot` already built, or null.
    pub fn getHdmdInput(self: *const Result, cur: *const mod.impl.llama_c.ggml_tensor, rot: *const mod.impl.llama_c.ggml_tensor) ?*mod.impl.llama_c.ggml_tensor {
        return self.hdmd_inputs.get(.{ .cur = cur, .rot = rot });
    }

    /// Ports `llm_graph_result`'s `set_hdmd_input` (llama-graph.cpp:1749
    /// @1579b0254).
    pub fn setHdmdInput(self: *Result, cur: *const mod.impl.llama_c.ggml_tensor, rot: *const mod.impl.llama_c.ggml_tensor, res: *mod.impl.llama_c.ggml_tensor) void {
        self.hdmd_inputs.put(std.heap.c_allocator, .{ .cur = cur, .rot = rot }, res) catch oom();
    }

    /// Ports `llm_graph_result`'s `set_params` (llama-graph.cpp:1753 @1579b0254):
    /// keep a copy of the parameters the graph was built with.
    pub fn setParams(self: *Result, params: *const Params) void {
        if (self.params) |*p| p.deinit();
        self.params = params.clone();
    }
};

/// Ports `llama_mul_mat_hadamard` (llama-impl.h:57 @1579b0254).
pub fn mulMatHadamard(ctx: *mod.impl.llama_c.ggml_context, cur: *mod.impl.llama_c.ggml_tensor, rot: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
    const n = rot.ne[0];
    var res: *mod.impl.llama_c.ggml_tensor = if (!mod.impl.llama_c.ggml_is_contiguous(cur))
        mod.impl.llama_c.ggml_cont_2d(ctx, cur, n, @divTrunc(mod.impl.llama_c.ggml_nelements(cur), n))
    else
        mod.impl.llama_c.ggml_reshape_2d(ctx, cur, n, @divTrunc(mod.impl.llama_c.ggml_nelements(cur), n));
    res = mod.impl.llama_c.ggml_mul_mat(ctx, rot, res);
    mod.impl.llama_c.ggml_mul_mat_set_hint(res, mod.impl.llama_c.GGML_HINT_SRC0_IS_HADAMARD);
    res = mod.impl.llama_c.ggml_reshape_4d(ctx, res, cur.ne[0], cur.ne[1], cur.ne[2], cur.ne[3]);
    return res;
}

/// Ports `llama_relative_position_bucket` (llama-graph.cpp:4878 @1579b0254).
///
/// The C++ computes the large-distance bucket for every position, and for
/// a distance of 0 that is `floorf(-inf)` converted to `int32_t`, which is
/// undefined; the value is then never used. It is computed here only where
/// it is used, which gives the same answers.
pub fn relativePositionBucket(x: i32, y: i32, n_buckets_: u64, bidirectional: bool) i32 {
    // Move to hparams if a T5 variant appears with a different value.
    const max_distance: i64 = 128;
    var n_buckets = n_buckets_;
    if (bidirectional) n_buckets >>= 1;
    const max_exact: i64 = @intCast(n_buckets >> 1);

    var relative_position: i32 = x -% y;
    var relative_bucket: i32 = 0;
    if (bidirectional) {
        relative_bucket +%= @as(i32, @truncate(@as(i64, @bitCast(@as(u64, @intFromBool(relative_position > 0)) *% n_buckets))));
        relative_position = @intCast(@abs(relative_position));
    } else {
        relative_position = -@min(relative_position, 0);
    }

    if (relative_position < max_exact) return relative_bucket +% relative_position;

    // `logf` of a double narrows it; the product is a float; the division
    // by `log` is in double; `floorf` narrows again.
    const lf = stdlib.libm.logf(@floatCast(1.0 * @as(f64, @floatFromInt(relative_position)) / @as(f64, @floatFromInt(max_exact))));
    const prod: f32 = lf * @as(f32, @floatFromInt(n_buckets -% @as(u64, @intCast(max_exact))));
    const v: f64 = @as(f64, @floatFromInt(max_exact)) + @as(f64, prod) / stdlib.libm.log(1.0 * @as(f64, @floatFromInt(max_distance)) / @as(f64, @floatFromInt(max_exact)));
    var relative_position_if_large: i32 = @intFromFloat(@floor(@as(f32, @floatCast(v))));
    relative_position_if_large = @min(relative_position_if_large, @as(i32, @truncate(@as(i64, @bitCast(n_buckets -% 1)))));
    return relative_bucket +% relative_position_if_large;
}

// -----------------------------------------------------------------------------
// Building

/// `llm_graph_get_rows_fn` (llama-graph.h:1110 @1579b0254): how `build_rs`
/// gathers the states a ubatch reads. The C++'s is a `std::function`, and
/// Mamba's capture what the scan reads; `context` is that capture.
pub const GetRowsFn = struct {
    context: ?*const anyopaque = null,
    func: *const fn (context: ?*const anyopaque, ctx: *mod.impl.llama_c.ggml_context, states: *mod.impl.llama_c.ggml_tensor, ids: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor,

    /// Return: the gathered states, or whatever the closure builds from them.
    pub fn call(self: GetRowsFn, ctx: *mod.impl.llama_c.ggml_context, states: *mod.impl.llama_c.ggml_tensor, ids: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        return self.func(self.context, ctx, states, ids);
    }
};

/// `build_rs`'s default, `ggml_get_rows` itself.
const ggml_get_rows_fn: GetRowsFn = .{ .func = ggmlGetRows };

fn ggmlGetRows(_: ?*const anyopaque, ctx: *mod.impl.llama_c.ggml_context, states: *mod.impl.llama_c.ggml_tensor, ids: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
    return mod.impl.llama_c.ggml_get_rows(ctx, states, ids);
}

/// Mirrors `llm_graph_qkv` (llama-graph.h:1112 @1579b0254).
pub const Qkv = struct {
    /// `[n_embd_head, n_head, n_tokens]`.
    q: *mod.impl.llama_c.ggml_tensor,
    /// `[n_embd_head, n_head_kv, n_tokens]`.
    k: *mod.impl.llama_c.ggml_tensor,
    /// `[n_embd_head, n_head_kv, n_tokens]`.
    v: *mod.impl.llama_c.ggml_tensor,
};

/// Ports `llm_graph_context` (llama-graph.h:1123 @1579b0254): the state an
/// architecture's graph is built with, and the builders it shares.
pub const Builder = struct {
    model: *const mod.model.Model,
    hparams: *const mod.hparams.Hparams,
    cparams: *const mod.cparams.Cparams,
    ubatch: *const mod.batch.Ubatch,

    prec_policy: *const mod.model.PrecPolicy,

    n_embd: i64,
    n_layer: i64,
    n_layer_nextn: i64,
    n_rot: i64,
    /// The user's context size, which can differ from `n_ctx_train`.
    n_ctx: i64,
    n_head: i64,
    n_head_kv: i64,
    n_embd_head_k: i64,
    n_embd_k_gqa: i64,
    n_embd_head_v: i64,
    n_embd_v_gqa: i64,
    n_expert: i64,
    n_expert_used: i64,

    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    norm_eps: f32,
    norm_rms_eps: f32,

    n_tokens: i64,
    n_outputs: i64,
    /// For YaRN.
    n_ctx_orig: i32,

    pooling_type: mod.impl.llama_c.enum_llama_pooling_type,
    rope_type: mod.impl.llama_c.enum_llama_rope_type,

    sched: mod.impl.llama_c.ggml_backend_sched_t,
    backend_cpu: mod.impl.llama_c.ggml_backend_t,

    cvec: ?*const mod.adapter.Cvec,
    loras: ?*const mod.adapter.Loras,
    mctx: ?mod.memory.Context,
    cross: ?*const Cross,
    moe_cache: ?*const mod.moe_cache.MoeCache,
    hdmd: ?*const mod.model.Hadamard,

    /// This context's layer input device buffer (written).
    layer_inp_dev: ?*mod.impl.llama_c.ggml_tensor,
    /// `ctx_other`'s layer input device buffer (read).
    layer_inp_src: ?*mod.impl.llama_c.ggml_tensor,
    /// This context's `h_nextn` device buffer (written).
    h_nextn_dev: ?*mod.impl.llama_c.ggml_tensor,
    /// `ctx_state_src`'s `h_nextn` device buffer (read).
    h_nextn_src: ?*mod.impl.llama_c.ggml_tensor,
    w_scales: ?*const mod.model.WeightScales,

    samplers: *const SamplerMap,

    cb_func: Callback,
    res: *Result,
    ctx0: *mod.impl.llama_c.ggml_context,
    gf: *mod.impl.llama_c.ggml_cgraph,

    /// Ports the constructor of `llm_graph_context` (llama-graph.cpp:1761
    /// @1579b0254): the hyperparameters and precision policy are the
    /// model's, and so are the Hadamard folds when it has any.
    ///
    /// Parameters:
    /// - `params`: what the graph is built from; borrowed for the builder's
    ///   lifetime, as the C++ holds references into it.
    ///
    /// Return: the builder.
    pub fn init(params: *const Params) Builder {
        const hp = &params.model.hparams;
        const cp = &params.cparams;
        const res = params.res.?;
        res.setParams(params);
        return .{
            .model = params.model,
            .hparams = hp,
            .cparams = cp,
            .ubatch = &params.ubatch,
            .prec_policy = &params.model.prec_policy,
            .n_embd = hp.n_embd,
            .n_layer = hp.nLayer(),
            .n_layer_nextn = hp.n_layer_nextn,
            .n_rot = hp.nRot(0),
            .n_ctx = cp.n_ctx,
            .n_head = hp.nHead(0),
            .n_head_kv = hp.nHeadKv(0),
            .n_embd_head_k = hp.nEmbdHeadK(0),
            .n_embd_k_gqa = hp.nEmbdKGqa(0),
            .n_embd_head_v = hp.nEmbdHeadV(0),
            .n_embd_v_gqa = hp.nEmbdVGqa(0),
            .n_expert = hp.n_expert,
            .n_expert_used = hp.nExpertUsed(0),
            .freq_base = cp.rope_freq_base,
            .freq_scale = cp.rope_freq_scale,
            .ext_factor = cp.yarn_ext_factor,
            .attn_factor = cp.yarn_attn_factor,
            .beta_fast = cp.yarn_beta_fast,
            .beta_slow = cp.yarn_beta_slow,
            .norm_eps = hp.f_norm_eps,
            .norm_rms_eps = hp.f_norm_rms_eps,
            .n_tokens = params.ubatch.n_tokens,
            .n_outputs = params.n_outputs,
            .n_ctx_orig = @bitCast(cp.n_ctx_orig_yarn),
            .pooling_type = cp.pooling_type,
            .rope_type = hp.rope_type,
            .sched = params.sched,
            .backend_cpu = params.backend_cpu,
            .cvec = params.cvec,
            .loras = params.loras,
            .mctx = params.mctx,
            .cross = params.cross,
            .moe_cache = params.moe_cache,
            .hdmd = if (params.model.hdmd.rot.count() == 0) null else &params.model.hdmd,
            .layer_inp_dev = params.layer_inp_dev,
            .layer_inp_src = params.layer_inp_src,
            .h_nextn_dev = params.h_nextn_dev,
            .h_nextn_src = params.h_nextn_src,
            .w_scales = params.w_scales,
            .samplers = &params.samplers,
            .cb_func = params.cb,
            .res = res,
            .ctx0 = res.getCtx(),
            .gf = res.getGf(),
        };
    }

    /// Ports `llm_graph_context`'s `cb` (llama-graph.cpp:1814 @1579b0254).
    pub fn cb(self: *const Builder, cur: *mod.impl.llama_c.ggml_tensor, name: [*:0]const u8, il: c_int) void {
        if (self.cb_func.func) |f| f(self.cb_func.ctx, self.ubatch, cur, name, il);
    }

    /// Ports `llm_graph_context`'s `crop_before_nextn` (llama-graph.h:1195
    /// @1579b0254).
    ///
    /// Return: whether the last layer must be narrowed to the output rows
    /// before the NextN hidden state is captured.
    pub fn cropBeforeNextn(self: *const Builder, inp_out_ids: ?*const mod.impl.llama_c.ggml_tensor) bool {
        return inp_out_ids != null and (!self.cparams.embeddings_nextn or self.cparams.embeddings_nextn_masked);
    }

    /// Ports `llm_graph_context`'s `crop_after_nextn` (llama-graph.h:1200
    /// @1579b0254).
    ///
    /// Return: whether the NextN hidden state must be narrowed to the
    /// output rows after it is captured.
    pub fn cropAfterNextn(self: *const Builder, inp_out_ids: ?*const mod.impl.llama_c.ggml_tensor) bool {
        return inp_out_ids != null and self.cparams.embeddings_nextn and !self.cparams.embeddings_nextn_masked;
    }

    /// Ports `llm_graph_context`'s `build_cvec` (llama-graph.cpp:1822 @1579b0254).
    pub fn buildCvec(self: *const Builder, cur: *mod.impl.llama_c.ggml_tensor, il: c_int) *mod.impl.llama_c.ggml_tensor {
        return self.cvec.?.applyTo(self.ctx0, cur, il);
    }

    fn lorasOf(self: *const Builder) []const mod.adapter.Loras.Entry {
        return if (self.loras) |l| l.items.items else &.{};
    }

    /// Ports `build_rope_impl` (llama-graph.cpp:1859 @1579b0254).
    fn buildRopeImpl(ctx: *mod.impl.llama_c.ggml_context, cur: *mod.impl.llama_c.ggml_tensor, pos: ?*mod.impl.llama_c.ggml_tensor, hparams: *const mod.hparams.Hparams, rp: mod.model.RopeParams) *mod.impl.llama_c.ggml_tensor {
        if (rp.n_rot == 0) {
            return cur;
        }

        if ((rp.type & mod.impl.llama_c.GGML_ROPE_TYPE_MROPE) != 0) {
            var sections: [mod.impl.llama_c.GGML_MROPE_SECTIONS]c_int = hparams.rope_sections;

            return mod.impl.llama_c.ggml_rope_multi(ctx, cur, pos, rp.factors, rp.n_rot, &sections, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
        }

        return mod.impl.llama_c.ggml_rope_ext(ctx, cur, pos, rp.factors, rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    /// Ports `llm_graph_context`'s `build_rope` (llama-graph.cpp:1878
    /// @1579b0254): the RoPE of layer `il`.
    ///
    /// Return: the rotated `cur`, or `cur` as is if the layer has none.
    pub fn buildRope(self: *const Builder, cur: *mod.impl.llama_c.ggml_tensor, pos: ?*mod.impl.llama_c.ggml_tensor, il: c_int) *mod.impl.llama_c.ggml_tensor {
        return buildRopeImpl(self.ctx0, cur, pos, self.hparams, self.model.getRopeParams(self.cparams, @intCast(il)));
    }

    /// Ports `llm_graph_context`'s `build_rope_indexer` (llama-graph.cpp:1882
    /// @1579b0254): `buildRope` for the lightning indexer's keys.
    pub fn buildRopeIndexer(self: *const Builder, cur: *mod.impl.llama_c.ggml_tensor, pos: ?*mod.impl.llama_c.ggml_tensor, il: c_int) *mod.impl.llama_c.ggml_tensor {
        const rp = self.model.getRopeParamsIndexer(self.cparams, @intCast(il));

        const res = buildRopeImpl(self.ctx0, cur, pos, self.hparams, rp);

        return if (rp.n_rot > 0 and rp.n_offs > 0) mod.impl.llama_c.ggml_rope_set_offset(res, rp.n_offs) else res;
    }

    /// Ports `llm_graph_context`'s `build_hadamard_input` (llama-graph.cpp:1828
    /// @1579b0254): the activation-side transform of a Hadamard-folded
    /// weight, if `w` is one -- the tiled-to-grouped head permutation, the
    /// signs, then the rotation -- built once per input and rotation.
    ///
    /// Return: the transformed input, or `cur`.
    pub fn buildHadamardInput(self: *const Builder, w: *mod.impl.llama_c.ggml_tensor, cur: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        const hdmd = self.hdmd orelse return cur;
        const t = hdmd.rot.get(w) orelse return cur;
        if (self.res.getHdmdInput(cur, t.rot)) |x| {
            return x;
        }
        const ctx = self.ctx0;
        var x = cur;
        if (t.perm_rep > 1) {
            // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order
            x = if (mod.impl.llama_c.ggml_is_contiguous(x)) x else mod.impl.llama_c.ggml_cont(ctx, x);
            const ne1 = x.ne[1];
            const ne2 = x.ne[2];
            const ne3 = x.ne[3];
            x = mod.impl.llama_c.ggml_reshape_4d(ctx, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1 * ne2 * ne3);
            x = mod.impl.llama_c.ggml_cont(ctx, mod.impl.llama_c.ggml_permute(ctx, x, 0, 2, 1, 3));
            x = mod.impl.llama_c.ggml_reshape_4d(ctx, x, t.perm_hd * t.perm_nk * t.perm_rep, ne1, ne2, ne3);
        }
        if (t.signs) |signs| {
            x = mod.impl.llama_c.ggml_mul(ctx, x, signs);
        }
        x = mulMatHadamard(ctx, x, t.rot);
        self.res.setHdmdInput(cur, t.rot, x);
        return x;
    }

    /// Ports `llm_graph_context`'s `get_weight_scale` (llama-graph.cpp:1890
    /// @1579b0254).
    ///
    /// Return: the scale tensor of a weight, from the target model for
    /// weights shared from it; null if it has none.
    pub fn getWeightScale(self: *const Builder, w: *const mod.impl.llama_c.ggml_tensor) ?*mod.impl.llama_c.ggml_tensor {
        var s = if (self.w_scales) |ws| ws.get(w) else null;
        // weights shared from the target model
        if (s == null and self.cparams.ctx_other != null) {
            s = @as(*const mod.context.Context, @ptrCast(@alignCast(self.cparams.ctx_other.?))).model.w_scales.get(w);
        }
        return s;
    }

    /// Ports `llm_graph_context`'s `get_input_scale` (llama-graph.cpp:1899
    /// @1579b0254).
    ///
    /// Return: the input scale tensor of a weight, as `getWeightScale`
    /// finds it.
    pub fn getInputScale(self: *const Builder, w: *const mod.impl.llama_c.ggml_tensor) ?*mod.impl.llama_c.ggml_tensor {
        var s = if (self.w_scales) |ws| ws.getInput(w) else null;
        // weights shared from the target model
        if (s == null and self.cparams.ctx_other != null) {
            s = @as(*const mod.context.Context, @ptrCast(@alignCast(self.cparams.ctx_other.?))).model.w_scales.getInput(w);
        }
        return s;
    }

    /// Ports `llm_graph_context`'s `build_lora_mm` (llama-graph.cpp:1908
    /// @1579b0254): a matrix product, with the Hadamard transform of a
    /// folded weight, the weight and input scales, the model's precision
    /// policy and every active LoRA's delta. A folded weight reads the
    /// transformed input; a LoRA delta lives in the primal basis and reads
    /// `cur`.
    pub fn buildLoraMm(self: *const Builder, w: *mod.impl.llama_c.ggml_tensor, cur: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        const cur_mm = self.buildHadamardInput(w, cur);
        var res = mod.impl.llama_c.ggml_mul_mat_ext(self.ctx0, w, cur_mm, self.getWeightScale(w), self.getInputScale(w));
        if (w.type == mod.impl.llama_c.GGML_TYPE_NVFP4) _ = mod.impl.llama_c.ggml_prec_set_acc(res, mod.impl.llama_c.GGML_PREC_BF16);
        _ = self.prec_policy.apply(res, w);
        for (self.lorasOf()) |lora| {
            const lw = lora.lora.getWeight(w) orelse continue;
            const scale = lw.getScale(lora.lora.alpha, lora.scale);
            var ab_cur = mod.impl.llama_c.ggml_mul_mat(self.ctx0, lw.b, mod.impl.llama_c.ggml_mul_mat(self.ctx0, lw.a, cur));
            ab_cur = mod.impl.llama_c.ggml_scale(self.ctx0, ab_cur, scale);
            res = mod.impl.llama_c.ggml_add(self.ctx0, res, ab_cur);
        }
        return res;
    }

    /// Mirrors `llm_graph_amax_src1` (llama-graph.h:1118 @1579b0254).
    pub const AmaxSrc1 = struct {
        /// `cur` rescaled.
        res: *mod.impl.llama_c.ggml_tensor,
        /// The scale to undo on the matmul result.
        scale_s: ?*mod.impl.llama_c.ggml_tensor,
    };

    /// Ports `llm_graph_context`'s `build_amax_src1_f16` (llama-graph.cpp:1942
    /// @1579b0254): rescale `cur`, the src1 of a matmul, by a power of two
    /// computed from its maximum absolute, keeping both individual values
    /// and Q8 activation block sums within F16 range.
    pub fn buildAmaxSrc1F16(self: *const Builder, cur: *mod.impl.llama_c.ggml_tensor) AmaxSrc1 {
        const ctx = self.ctx0;
        const n_embd = cur.ne[0];

        // amax = max|cur| along the rows for each [expert, token] -> [1, n_expert, n_tokens]
        const ab: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_abs(ctx, cur);
        const amax: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_pool_1d(ctx, ab, mod.impl.llama_c.GGML_OP_POOL_MAX, @intCast(n_embd), @intCast(n_embd), 0);

        // ref: https://github.com/ggml-org/llama.cpp/pull/26223
        const k_log2_e: f32 = 1.4426950408889634; // 1 / ln(2)
        const k_ln_2: f32 = 0.6931471805599453;

        // note: this can technically be 1.0/32768.0, but we leave x32
        // headroom for the F16 sums of 32 values in Q8 activation blocks
        var e: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_scale(ctx, amax, 1.0 / 1024.0);
        e = mod.impl.llama_c.ggml_log(ctx, e);
        e = mod.impl.llama_c.ggml_scale(ctx, e, k_log2_e);
        e = mod.impl.llama_c.ggml_ceil(ctx, e);
        e = mod.impl.llama_c.ggml_clamp(ctx, e, 0.0, 127.0);
        e = mod.impl.llama_c.ggml_scale(ctx, e, k_ln_2);
        e = mod.impl.llama_c.ggml_exp(ctx, e);

        return .{ .res = mod.impl.llama_c.ggml_div(ctx, cur, e), .scale_s = e };
    }

    /// `build_lora_mm_id` with `slots` at its default, null.
    pub fn buildLoraMmId(self: *const Builder, w: *mod.impl.llama_c.ggml_tensor, cur: *mod.impl.llama_c.ggml_tensor, ids: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        return self.buildLoraMmIdSlots(w, cur, ids, null, true);
    }

    /// Ports `llm_graph_context`'s `build_lora_mm_id` (llama-graph.cpp:1979
    /// @1579b0254), with the weight and input scales of `w`, if any. With
    /// `slots` set, the experts are selected by `slots` instead of
    /// `ids`, from the MoE cache if `cached` (see `MoeCache.buildLookup`).
    /// As in `buildLoraMm`, the folded weight reads the transformed input
    /// and the delta `cur`.
    pub fn buildLoraMmIdSlots(self: *const Builder, w: *mod.impl.llama_c.ggml_tensor, cur: *mod.impl.llama_c.ggml_tensor, ids: *mod.impl.llama_c.ggml_tensor, slots: ?*mod.impl.llama_c.ggml_tensor, cached: bool) *mod.impl.llama_c.ggml_tensor {
        const w_s = self.getWeightScale(w);
        const x_s = self.getInputScale(w);
        const cur_mm = self.buildHadamardInput(w, cur);
        // the experts in the MoE cache are selected by their slots
        var res = if (slots) |sl|
            mod.impl.llama_c.ggml_mul_mat_id_ext(
                self.ctx0,
                if (cached) self.moe_cache.?.getExperts(w) else w,
                cur_mm,
                sl,
                if (w_s != null) (if (cached) self.moe_cache.?.getScales(w, .weight) else w_s) else null,
                if (x_s != null) (if (cached) self.moe_cache.?.getScales(w, .input) else x_s) else null,
            )
        else
            mod.impl.llama_c.ggml_mul_mat_id_ext(self.ctx0, w, cur_mm, ids, w_s, x_s);
        if (w.type == mod.impl.llama_c.GGML_TYPE_NVFP4) _ = mod.impl.llama_c.ggml_prec_set_acc(res, mod.impl.llama_c.GGML_PREC_BF16);
        // after the NVFP4 default, so that the policy can request a higher
        // precision
        _ = self.prec_policy.apply(res, w);
        for (self.lorasOf()) |lora| {
            const lw = lora.lora.getWeight(w) orelse continue;
            const alpha = lora.lora.alpha;
            const rank: f32 = @floatFromInt(lw.b.?.ne[0]);
            const scale = if (alpha != 0) lora.scale * alpha / rank else lora.scale;
            var ab_cur = mod.impl.llama_c.ggml_mul_mat_id(self.ctx0, lw.b, mod.impl.llama_c.ggml_mul_mat_id(self.ctx0, lw.a, cur, ids), ids);
            ab_cur = mod.impl.llama_c.ggml_scale(self.ctx0, ab_cur, scale);
            res = mod.impl.llama_c.ggml_add(self.ctx0, res, ab_cur);
        }
        return res;
    }

    /// Ports `llm_graph_context`'s `build_norm` (llama-graph.cpp:2026 @1579b0254).
    pub fn buildNorm(self: *const Builder, cur_: *mod.impl.llama_c.ggml_tensor, mw: ?*mod.impl.llama_c.ggml_tensor, mb: ?*mod.impl.llama_c.ggml_tensor, ty: NormType, il: c_int) *mod.impl.llama_c.ggml_tensor {
        var cur = cur_;
        switch (ty) {
            .norm => cur = mod.impl.llama_c.ggml_norm(self.ctx0, cur, self.hparams.f_norm_eps),
            .rms => cur = mod.impl.llama_c.ggml_rms_norm(self.ctx0, cur, self.hparams.f_norm_rms_eps),
            .group => {
                cur = mod.impl.llama_c.ggml_reshape_3d(self.ctx0, cur, cur.ne[0], 1, cur.ne[1]);
                cur = mod.impl.llama_c.ggml_group_norm(self.ctx0, cur, @intCast(self.hparams.n_norm_groups), self.hparams.f_norm_group_eps);
                cur = mod.impl.llama_c.ggml_reshape_2d(self.ctx0, cur, cur.ne[0], cur.ne[2]);
            },
        }
        if (mw != null or mb != null) self.cb(cur, "norm", il);
        if (mw) |w| {
            cur = mod.impl.llama_c.ggml_mul(self.ctx0, cur, w);
            if (mb != null) self.cb(cur, "norm_w", il);
        }
        if (mb) |b| cur = mod.impl.llama_c.ggml_add(self.ctx0, cur, b);
        return cur;
    }

    /// Ports `llm_graph_context`'s `build_qkv` (llama-graph.cpp:2062 @1579b0254):
    /// the Q, K and V projections, fused or separate, biased and clamped
    /// where the model says, every head `n_embd_head` wide.
    pub fn buildQkv(self: *const Builder, layer: *const mod.model.Layer, cur: *mod.impl.llama_c.ggml_tensor, n_embd_head: i64, n_head: i64, n_head_kv: i64, il: c_int) Qkv {
        return self.buildQkvHeads(layer, cur, n_embd_head, n_head, n_embd_head, n_head_kv, n_embd_head, n_head_kv, il, true);
    }

    /// Ports `llm_graph_context`'s `build_qkv` overload with separate Q, K
    /// and V head shapes (llama-graph.cpp:2076 @1579b0254). With `reshape`
    /// false it returns contiguous 2-d projections before any clamp or
    /// reshape, and names none of them.
    pub fn buildQkvHeads(
        self: *const Builder,
        layer: *const mod.model.Layer,
        cur: *mod.impl.llama_c.ggml_tensor,
        n_embd_head_q: i64,
        n_head_q: i64,
        n_embd_head_k: i64,
        n_head_k: i64,
        n_embd_head_v: i64,
        n_head_v: i64,
        il: c_int,
        reshape: bool,
    ) Qkv {
        const ctx = self.ctx0;
        const n_embd_q = n_embd_head_q * n_head_q;
        const n_embd_k = n_embd_head_k * n_head_k;
        const clamp = self.hparams.f_clamp_kqv;
        var q: *mod.impl.llama_c.ggml_tensor = undefined;
        var k: *mod.impl.llama_c.ggml_tensor = undefined;
        var v: *mod.impl.llama_c.ggml_tensor = undefined;

        if (layer.wqkv) |wqkv| {
            var qkv = self.buildLoraMm(wqkv, cur);
            self.cb(qkv, "wqkv", il);
            if (layer.wqkv_b) |b| {
                qkv = mod.impl.llama_c.ggml_add(ctx, qkv, b);
                self.cb(qkv, "wqkv_b", il);
            } else if (layer.wq_b != null and layer.wk_b != null and layer.wv_b != null) {
                // Fused weights may coexist with separate Q/K/V biases in
                // legacy or custom GGUFs.
                const qkv_b = mod.impl.llama_c.ggml_concat(ctx, mod.impl.llama_c.ggml_concat(ctx, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
                qkv = mod.impl.llama_c.ggml_add(ctx, qkv, qkv_b);
                self.cb(qkv, "wqkv_b", il);
            }
            if (reshape and clamp > 0.0) {
                qkv = mod.impl.llama_c.ggml_clamp(ctx, qkv, -clamp, clamp);
                self.cb(qkv, "wqkv_clamped", il);
            }
            if (reshape) {
                q = mod.impl.llama_c.ggml_view_3d(ctx, qkv, n_embd_head_q, n_head_q, self.n_tokens, mod.impl.llama_c.ggml_row_size(qkv.type, n_embd_head_q), qkv.nb[1], 0);
                k = mod.impl.llama_c.ggml_view_3d(ctx, qkv, n_embd_head_k, n_head_k, self.n_tokens, mod.impl.llama_c.ggml_row_size(qkv.type, n_embd_head_k), qkv.nb[1], mod.impl.llama_c.ggml_row_size(qkv.type, n_embd_q));
                v = mod.impl.llama_c.ggml_view_3d(ctx, qkv, n_embd_head_v, n_head_v, self.n_tokens, mod.impl.llama_c.ggml_row_size(qkv.type, n_embd_head_v), qkv.nb[1], mod.impl.llama_c.ggml_row_size(qkv.type, n_embd_q + n_embd_k));
            } else {
                q = mod.impl.llama_c.ggml_view_2d(ctx, qkv, n_embd_q, self.n_tokens, qkv.nb[1], 0);
                k = mod.impl.llama_c.ggml_view_2d(ctx, qkv, n_embd_k, self.n_tokens, qkv.nb[1], mod.impl.llama_c.ggml_row_size(qkv.type, n_embd_q));
                v = mod.impl.llama_c.ggml_view_2d(ctx, qkv, n_embd_head_v * n_head_v, self.n_tokens, qkv.nb[1], mod.impl.llama_c.ggml_row_size(qkv.type, n_embd_q + n_embd_k));
            }
            if (!reshape) {
                q = mod.impl.llama_c.ggml_cont(ctx, q);
                k = mod.impl.llama_c.ggml_cont(ctx, k);
                v = mod.impl.llama_c.ggml_cont(ctx, v);
            }
        } else {
            q = self.buildLoraMm(layer.wq.?, cur);
            if (reshape) self.cb(q, "Qcur", il);
            if (layer.wq_b) |b| {
                q = mod.impl.llama_c.ggml_add(ctx, q, b);
                if (reshape) self.cb(q, "Qcur", il);
            }
            if (reshape and clamp > 0.0) {
                q = mod.impl.llama_c.ggml_clamp(ctx, q, -clamp, clamp);
                self.cb(q, "Qcur_clamped", il);
            }
            k = self.buildLoraMm(layer.wk.?, cur);
            if (reshape) self.cb(k, "Kcur", il);
            if (layer.wk_b) |b| {
                k = mod.impl.llama_c.ggml_add(ctx, k, b);
                if (reshape) self.cb(k, "Kcur", il);
            }
            if (reshape and clamp > 0.0) {
                k = mod.impl.llama_c.ggml_clamp(ctx, k, -clamp, clamp);
                self.cb(k, "Kcur_clamped", il);
            }
            v = self.buildLoraMm(layer.wv.?, cur);
            if (reshape) self.cb(v, "Vcur", il);
            if (layer.wv_b) |b| {
                v = mod.impl.llama_c.ggml_add(ctx, v, b);
                if (reshape) self.cb(v, "Vcur", il);
            }
            if (reshape and clamp > 0.0) {
                v = mod.impl.llama_c.ggml_clamp(ctx, v, -clamp, clamp);
                self.cb(v, "Vcur_clamped", il);
            }
            if (reshape) {
                q = mod.impl.llama_c.ggml_reshape_3d(ctx, q, n_embd_head_q, n_head_q, self.n_tokens);
                k = mod.impl.llama_c.ggml_reshape_3d(ctx, k, n_embd_head_k, n_head_k, self.n_tokens);
                v = mod.impl.llama_c.ggml_reshape_3d(ctx, v, n_embd_head_v, n_head_v, self.n_tokens);
            }
        }
        if (reshape) {
            self.cb(q, "Qcur", il);
            self.cb(k, "Kcur", il);
            self.cb(v, "Vcur", il);
        }
        return .{ .q = q, .k = k, .v = v };
    }

    /// Ports `llm_graph_context`'s `build_ffn` (llama-graph.cpp:2191
    /// @1579b0254). Each projection's weight scale is applied by
    /// `buildLoraMm`.
    pub fn buildFfn(
        self: *const Builder,
        cur_: *mod.impl.llama_c.ggml_tensor,
        up: ?*mod.impl.llama_c.ggml_tensor,
        up_b: ?*mod.impl.llama_c.ggml_tensor,
        gate: ?*mod.impl.llama_c.ggml_tensor,
        gate_b: ?*mod.impl.llama_c.ggml_tensor,
        down: ?*mod.impl.llama_c.ggml_tensor,
        down_b: ?*mod.impl.llama_c.ggml_tensor,
        act_scales: ?*mod.impl.llama_c.ggml_tensor,
        type_op: FfnOp,
        type_gate_: FfnGate,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        var cur = cur_;
        var type_gate = type_gate_;

        var tmp = if (up) |u| self.buildLoraMm(u, cur) else cur;
        self.cb(tmp, "ffn_up", il);
        if (up_b) |b| {
            tmp = mod.impl.llama_c.ggml_add(ctx, tmp, b);
            self.cb(tmp, "ffn_up_b", il);
        }

        if (gate) |g| {
            switch (type_gate) {
                .seq => {
                    cur = self.buildLoraMm(g, tmp);
                    self.cb(cur, "ffn_gate", il);
                },
                .par => {
                    cur = self.buildLoraMm(g, cur);
                    self.cb(cur, "ffn_gate", il);
                },
            }
            if (gate_b) |b| {
                cur = mod.impl.llama_c.ggml_add(ctx, cur, b);
                self.cb(cur, "ffn_gate_b", il);
            }
        } else {
            cur = tmp;
        }

        switch (type_op) {
            .silu => silu: {
                if (gate != null and type_gate == .par) {
                    if (il >= 0) {
                        const limit = self.hparams.swiglu_clamp_shexp[@intCast(il)];
                        const eps: f32 = 1e-6;
                        if (limit > eps) {
                            if (self.model.arch == .deepseek4 or self.model.arch == .deepseek41 or self.model.arch == .glm5_next or (self.model.arch == .dflash and self.hparams.dsv4_hc_mult > 0)) {
                                cur = mod.impl.llama_c.ggml_swiglu_clamp(ctx, cur, tmp, limit);
                            } else {
                                tmp = mod.impl.llama_c.ggml_clamp(ctx, tmp, -limit, limit);
                                self.cb(tmp, "ffn_up_clamped", il);
                                var gate_act = mod.impl.llama_c.ggml_silu(ctx, cur);
                                self.cb(gate_act, "ffn_silu", il);
                                gate_act = mod.impl.llama_c.ggml_clamp(ctx, gate_act, -std.math.inf(f32), limit);
                                self.cb(gate_act, "ffn_silu_clamped", il);
                                cur = mod.impl.llama_c.ggml_mul(ctx, gate_act, tmp);
                            }
                            self.cb(cur, "ffn_swiglu_limited", il);
                            type_gate = .seq;
                            break :silu;
                        }
                    }
                    cur = mod.impl.llama_c.ggml_swiglu_split(ctx, cur, tmp);
                    self.cb(cur, "ffn_swiglu", il);
                    type_gate = .seq;
                } else {
                    cur = mod.impl.llama_c.ggml_silu(ctx, cur);
                    self.cb(cur, "ffn_silu", il);
                }
            },
            .gelu => {
                if (gate != null and type_gate == .par) {
                    cur = mod.impl.llama_c.ggml_geglu_split(ctx, cur, tmp);
                    self.cb(cur, "ffn_geglu", il);
                    type_gate = .seq;
                } else {
                    cur = mod.impl.llama_c.ggml_gelu(ctx, cur);
                    self.cb(cur, "ffn_gelu", il);
                    if (act_scales) |s| {
                        cur = mod.impl.llama_c.ggml_div(ctx, cur, s);
                        self.cb(cur, "ffn_act", il);
                    }
                }
            },
            .gelu_erf => {
                if (gate != null and type_gate == .par) {
                    cur = mod.impl.llama_c.ggml_geglu_erf_split(ctx, cur, tmp);
                    self.cb(cur, "ffn_geglu_erf", il);
                    type_gate = .seq;
                } else {
                    cur = mod.impl.llama_c.ggml_gelu_erf(ctx, cur);
                    self.cb(cur, "ffn_gelu_erf", il);
                    if (act_scales) |s| {
                        cur = mod.impl.llama_c.ggml_div(ctx, cur, s);
                        self.cb(cur, "ffn_act", il);
                    }
                }
            },
            .relu => {
                if (gate != null and type_gate == .par) {
                    cur = mod.impl.llama_c.ggml_reglu_split(ctx, cur, tmp);
                    self.cb(cur, "ffn_reglu", il);
                    type_gate = .seq;
                } else {
                    cur = mod.impl.llama_c.ggml_relu(ctx, cur);
                    self.cb(cur, "ffn_relu", il);
                }
            },
            .relu_sqr => {
                cur = mod.impl.llama_c.ggml_relu(ctx, cur);
                self.cb(cur, "ffn_relu", il);
                cur = mod.impl.llama_c.ggml_sqr(ctx, cur);
                self.cb(cur, "ffn_sqr(relu)", il);
            },
            .swiglu => {
                cur = mod.impl.llama_c.ggml_swiglu(ctx, cur);
                self.cb(cur, "ffn_swiglu", il);
            },
            .swiglu_oai_moe => {
                if (gate != null and type_gate == .par) {
                    // The same alpha and limit as gpt-oss.
                    cur = mod.impl.llama_c.ggml_swiglu_oai(ctx, cur, tmp, 1.702, 7.0);
                    self.cb(cur, "ffn_swiglu_oai", il);
                    type_gate = .seq;
                } else {
                    mod.impl.abort("llama-graph.cpp", 2324, "LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
                }
            },
            .geglu => {
                cur = mod.impl.llama_c.ggml_geglu(ctx, cur);
                self.cb(cur, "ffn_geglu", il);
            },
            .geglu_erf => {
                cur = mod.impl.llama_c.ggml_geglu_erf(ctx, cur);
                self.cb(cur, "ffn_geglu_erf", il);
            },
            .reglu => {
                cur = mod.impl.llama_c.ggml_reglu(ctx, cur);
                self.cb(cur, "ffn_reglu", il);
            },
            .situ => mod.impl.abort("llama-graph.cpp", 2342, "not yet supported"),
            .none => mod.impl.abort("llama-graph.cpp", 2344, "fatal error"),
        }

        if (gate != null and type_gate == .par) {
            cur = mod.impl.llama_c.ggml_mul(ctx, cur, tmp);
            self.cb(cur, "ffn_gate_par", il);
        }

        if (down) |d| {
            cur = self.buildLoraMm(d, cur);
        }
        if (down_b != null) self.cb(cur, "ffn_down", il);
        if (down_b) |b| cur = mod.impl.llama_c.ggml_add(ctx, cur, b);
        return cur;
    }

    /// The arguments past `cur` of `build_moe_ffn`, which has two
    /// overloads. The shorter `build_moe_ffn` (llama-graph.cpp:2367
    /// @1579b0254) has no biases and forwards `nullptr` for them; here the
    /// defaults are that `nullptr`, and the trailing defaults are the C++'s.
    /// The experts' scales are the ones the model loaded (`buildLoraMmId`).
    pub const MoeFfn = struct {
        gate_inp: ?*mod.impl.llama_c.ggml_tensor,
        gate_inp_b: ?*mod.impl.llama_c.ggml_tensor = null,
        up_exps: ?*mod.impl.llama_c.ggml_tensor,
        up_exps_b: ?*mod.impl.llama_c.ggml_tensor = null,
        gate_exps: ?*mod.impl.llama_c.ggml_tensor,
        gate_exps_b: ?*mod.impl.llama_c.ggml_tensor = null,
        down_exps: *mod.impl.llama_c.ggml_tensor,
        down_exps_b: ?*mod.impl.llama_c.ggml_tensor = null,
        exp_probs_b: ?*mod.impl.llama_c.ggml_tensor = null,
        n_expert: i64,
        n_expert_used: i64,
        type_op: FfnOp,
        norm_w: bool,
        w_scale: f32,
        gating_op: mod.hparams.ExpertGatingFunc,
        probs_in: ?*mod.impl.llama_c.ggml_tensor = null,
        gate_up_exps: ?*mod.impl.llama_c.ggml_tensor = null,
        gate_up_exps_b: ?*mod.impl.llama_c.ggml_tensor = null,
        selected_experts_in: ?*mod.impl.llama_c.ggml_tensor = null,
        post_exp_norm: ?*mod.impl.llama_c.ggml_tensor = null,
        post_exp_norm_eps: f32 = 1e-5,
    };

    /// The `build_experts` lambda of `build_moe_ffn` (llama-graph.cpp:2409
    /// @1579b0254): the experts selected by `mm_ids`, up to the down
    /// projection, from the MoE cache if `cached`; `ids` are the selected
    /// experts, for the biases and scales.
    fn buildMoeExperts(self: *const Builder, a: *const MoeFfn, cur_: *mod.impl.llama_c.ggml_tensor, ids: *mod.impl.llama_c.ggml_tensor, mm_ids: ?*mod.impl.llama_c.ggml_tensor, cached: bool, il: c_int) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        const hp = self.hparams;
        var cur = cur_;
        var up: *mod.impl.llama_c.ggml_tensor = undefined;

        if (a.gate_up_exps) |gue| {
            // Merged gate and up: one mul_mat_id, split into two views.
            var gate_up = self.buildLoraMmIdSlots(gue, cur, ids, mm_ids, cached); // [n_ff*2, n_expert_used, n_tokens]
            self.cb(gate_up, "ffn_moe_gate_up", il);

            if (a.gate_up_exps_b) |b| {
                gate_up = mod.impl.llama_c.ggml_add_id(ctx, gate_up, b, ids);
                self.cb(gate_up, "ffn_moe_gate_up_biased", il);
            }

            const n_ff = @divTrunc(gate_up.ne[0], 2);
            cur = mod.impl.llama_c.ggml_view_3d(ctx, gate_up, n_ff, gate_up.ne[1], gate_up.ne[2], gate_up.nb[1], gate_up.nb[2], 0);
            self.cb(cur, "ffn_moe_gate", il);
            up = mod.impl.llama_c.ggml_view_3d(ctx, gate_up, n_ff, gate_up.ne[1], gate_up.ne[2], gate_up.nb[1], gate_up.nb[2], @as(usize, @intCast(n_ff)) * gate_up.nb[0]);
            self.cb(up, "ffn_moe_up", il);
        } else {
            // Separate gate and up.
            up = self.buildLoraMmIdSlots(a.up_exps.?, cur, ids, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
            self.cb(up, "ffn_moe_up", il);

            if (a.up_exps_b) |b| {
                up = mod.impl.llama_c.ggml_add_id(ctx, up, b, ids);
                self.cb(up, "ffn_moe_up_biased", il);
            }

            if (a.gate_exps) |g| {
                cur = self.buildLoraMmIdSlots(g, cur, ids, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
                self.cb(cur, "ffn_moe_gate", il);
            } else {
                cur = up;
            }

            if (a.gate_exps_b) |b| {
                cur = mod.impl.llama_c.ggml_add_id(ctx, cur, b, ids);
                self.cb(cur, "ffn_moe_gate_biased", il);
            }
        }

        const has_gate = a.gate_exps != null or a.gate_up_exps != null;

        switch (a.type_op) {
            .silu => silu: {
                if (a.gate_exps != null and il >= 0) {
                    const limit = hp.swiglu_clamp_exp[@intCast(il)];
                    const eps: f32 = 1e-6;
                    if (limit > eps) {
                        if (self.model.arch == .maple or self.model.arch == .deepseek4 or self.model.arch == .deepseek41 or self.model.arch == .glm5_next or (self.model.arch == .dflash and hp.dsv4_hc_mult > 0) or self.model.arch == .hy_v4 or self.model.arch == .hy_v4_flash) {
                            cur = mod.impl.llama_c.ggml_swiglu_clamp(ctx, cur, up, limit);
                        } else {
                            up = mod.impl.llama_c.ggml_clamp(ctx, up, -limit, limit);
                            self.cb(up, "ffn_moe_up_clamped", il);
                            var gate_act: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_silu(ctx, cur);
                            self.cb(gate_act, "ffn_moe_silu", il);
                            gate_act = mod.impl.llama_c.ggml_clamp(ctx, gate_act, -std.math.inf(f32), limit);
                            self.cb(gate_act, "ffn_moe_silu_clamped", il);
                            cur = mod.impl.llama_c.ggml_mul(ctx, gate_act, up);
                        }
                        self.cb(cur, "ffn_moe_swiglu_limited", il);
                        break :silu;
                    }
                }

                if (has_gate) {
                    cur = mod.impl.llama_c.ggml_swiglu_split(ctx, cur, up);
                    self.cb(cur, "ffn_moe_swiglu", il);
                } else {
                    cur = mod.impl.llama_c.ggml_silu(ctx, cur);
                    self.cb(cur, "ffn_moe_silu", il);
                }
            },
            .situ => {
                // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                mod.impl.assert(has_gate, "llama-graph.cpp", 2686, "has_gate");
                const beta = hp.situ_beta;
                const lb = hp.situ_linear_beta;

                var act: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_scale(ctx, mod.impl.llama_c.ggml_tanh(ctx, mod.impl.llama_c.ggml_scale(ctx, cur, 1.0 / beta)), beta);
                act = mod.impl.llama_c.ggml_mul(ctx, act, mod.impl.llama_c.ggml_sigmoid(ctx, cur));
                if (lb > 0.0) up = mod.impl.llama_c.ggml_scale(ctx, mod.impl.llama_c.ggml_tanh(ctx, mod.impl.llama_c.ggml_scale(ctx, up, 1.0 / lb)), lb);
                cur = mod.impl.llama_c.ggml_mul(ctx, act, up);
                self.cb(cur, "ffn_moe_situ", il);
            },
            .gelu => {
                if (has_gate) {
                    cur = mod.impl.llama_c.ggml_geglu_split(ctx, cur, up);
                    self.cb(cur, "ffn_moe_geglu", il);
                } else {
                    cur = mod.impl.llama_c.ggml_gelu(ctx, cur);
                    self.cb(cur, "ffn_moe_gelu", il);
                }
            },
            .swiglu_oai_moe => {
                // The C++'s TODO: move these to the hparams.
                const alpha: f32 = 1.702;
                const limit: f32 = 7.0;
                cur = mod.impl.llama_c.ggml_swiglu_oai(ctx, cur, up, alpha, limit);
                self.cb(cur, "ffn_moe_swiglu_oai", il);
            },
            .relu => {
                if (has_gate) {
                    cur = mod.impl.llama_c.ggml_reglu_split(ctx, cur, up);
                    self.cb(cur, "ffn_moe_reglu", il);
                } else {
                    cur = mod.impl.llama_c.ggml_relu(ctx, cur);
                    self.cb(cur, "ffn_moe_relu", il);
                }
            },
            .relu_sqr => {
                // The C++'s TODO: gated squared ReLU.
                if (has_gate) mod.impl.abort("llama-graph.cpp", 2725, "fatal error: gated squared relu not implemented");
                cur = mod.impl.llama_c.ggml_relu(ctx, cur);
                cur = mod.impl.llama_c.ggml_sqr(ctx, cur);
                self.cb(cur, "ffn_moe_relu_sqr", il);
            },
            else => mod.impl.abort("llama-graph.cpp", 2732, "fatal error"),
        }

        // The C++'s TODO: this graph-level rescaling should only be applied
        // when the corresponding backend does not support
        // ggml_prec_set_src(experts, GGML_PREC_BF16, 1). The amax op cannot
        // be split across devices, so these architectures are denied
        // -sm tensor [TAG_MOE_AMAX_SCALE].
        const use_amax = mod.arch.mmidDownBf16(self.model.arch) and self.prec_policy.getSrc1(a.down_exps) != mod.impl.llama_c.GGML_PREC_BF16;

        var amax_scale_s: ?*mod.impl.llama_c.ggml_tensor = null;
        if (use_amax) {
            const amax_src1 = self.buildAmaxSrc1F16(cur);
            cur = amax_src1.res;
            amax_scale_s = amax_src1.scale_s;
        }

        var experts: *mod.impl.llama_c.ggml_tensor = self.buildLoraMmIdSlots(a.down_exps, cur, ids, mm_ids, cached); // [n_embd, n_expert_used, n_tokens]
        self.cb(experts, "ffn_moe_down", il);

        if (amax_scale_s) |s| experts = mod.impl.llama_c.ggml_mul(ctx, experts, s);

        return experts;
    }

    /// Ports `llm_graph_context`'s `build_moe_ffn` (llama-graph.cpp:2409
    /// @1579b0254): route each token to its top experts, run them, and sum
    /// their outputs by the router's weights. With `moe_random_routing`
    /// (benchmarks only), the expert GEMMs use random ids instead of the
    /// router's.
    ///
    /// Return: `[n_embd, n_tokens]`, contiguous.
    pub fn buildMoeFfn(self: *const Builder, cur_: *mod.impl.llama_c.ggml_tensor, a: MoeFfn, il: c_int) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        const hp = self.hparams;
        var cur = cur_;
        const n_embd = cur.ne[0];
        const n_tokens = cur.ne[1];
        // Llama 4 applies the sigmoid-ed weights before the FFN.
        const weight_before_ffn = self.model.arch == .llama4;

        var logits: *mod.impl.llama_c.ggml_tensor = undefined;
        if (a.probs_in) |p| {
            logits = p;
        } else {
            logits = self.buildLoraMm(a.gate_inp.?, cur); // [n_expert, n_tokens]
            self.cb(logits, "ffn_moe_logits", il);
        }

        if (a.gate_inp_b) |b| {
            logits = mod.impl.llama_c.ggml_add(ctx, logits, b);
            self.cb(logits, "ffn_moe_logits_biased", il);
        }

        var probs: *mod.impl.llama_c.ggml_tensor = switch (a.gating_op) {
            .softmax => mod.impl.llama_c.ggml_soft_max(ctx, logits), // [n_expert, n_tokens]
            .sigmoid => mod.impl.llama_c.ggml_sigmoid(ctx, logits), // [n_expert, n_tokens]
            .softmax_weight => logits, // [n_expert, n_tokens]
            .sqrt_softplus => mod.impl.llama_c.ggml_sqrt(ctx, mod.impl.llama_c.ggml_softplus(ctx, logits)), // [n_expert, n_tokens]
            else => mod.impl.abort("llama-graph.cpp", 2471, "fatal error"),
        };
        self.cb(probs, "ffn_moe_probs", il);

        // The expert-selection bias of DeepSeek V3: the probabilities stay
        // unbiased, since they become the expert weights.
        var selection_probs = probs;
        if (a.exp_probs_b) |b| {
            selection_probs = mod.impl.llama_c.ggml_add(ctx, probs, b);
            self.cb(selection_probs, "ffn_moe_probs_biased", il);
        }

        // Llama 4 has no exp_probs_b, and its sigmoid comes after the top-k.
        if (self.model.arch == .llama4) selection_probs = logits;

        if (self.model.arch == .grovemoe) {
            selection_probs = mod.impl.llama_c.ggml_sigmoid(ctx, logits); // [n_expert, n_tokens]
            self.cb(selection_probs, "ffn_moe_probs_biased", il);
        }

        // Select the top n_group_used expert groups.
        if (hp.n_expert_groups > 1 and n_tokens > 0) {
            const n_exp_per_group = @divTrunc(a.n_expert, @as(i64, hp.n_expert_groups));

            // Organize the experts into n_expert_groups.
            const selection_groups: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_reshape_3d(ctx, selection_probs, n_exp_per_group, hp.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

            var group_scores: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_argsort_top_k(ctx, selection_groups, 2); // [2, n_expert_groups, n_tokens]
            group_scores = mod.impl.llama_c.ggml_get_rows(ctx, mod.impl.llama_c.ggml_reshape_4d(ctx, selection_groups, 1, selection_groups.ne[0], selection_groups.ne[1], selection_groups.ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

            // The top n_group_used expert groups.
            group_scores = mod.impl.llama_c.ggml_sum_rows(ctx, mod.impl.llama_c.ggml_reshape_3d(ctx, group_scores, group_scores.ne[1], group_scores.ne[2], group_scores.ne[3])); // [1, n_expert_groups, n_tokens]
            group_scores = mod.impl.llama_c.ggml_reshape_2d(ctx, group_scores, group_scores.ne[1], group_scores.ne[2]); // [n_expert_groups, n_tokens]

            const expert_groups: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_argsort_top_k(ctx, group_scores, @intCast(hp.n_group_used)); // [n_group_used, n_tokens]
            self.cb(expert_groups, "ffn_moe_group_topk", il);

            // Mask out the other groups.
            selection_probs = mod.impl.llama_c.ggml_get_rows(ctx, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
            selection_probs = mod.impl.llama_c.ggml_set_rows(ctx, mod.impl.llama_c.ggml_fill(ctx, selection_groups, -std.math.inf(f32)), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
            selection_probs = mod.impl.llama_c.ggml_reshape_2d(ctx, selection_probs, a.n_expert, n_tokens); // [n_expert, n_tokens]
            self.cb(selection_probs, "ffn_moe_probs_masked", il);
        }

        // Select the experts.
        var selected_experts: *mod.impl.llama_c.ggml_tensor = undefined;
        if (a.selected_experts_in) |s| {
            selected_experts = s;
        } else {
            selected_experts = mod.impl.llama_c.ggml_argsort_top_k(ctx, selection_probs, @intCast(a.n_expert_used)); // [n_expert_used, n_tokens]
            const argsort: *mod.impl.llama_c.ggml_tensor = selected_experts.src[0];
            self.cb(argsort, "ffn_moe_argsort", il);
        }
        self.cb(selected_experts, "ffn_moe_topk", il);

        if (self.model.arch == .grovemoe and a.n_expert != hp.n_expert) {
            // The C++'s TODO: a scalar division once ggml has one.
            const f_sel: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_cast(ctx, selected_experts, mod.impl.llama_c.GGML_TYPE_F32);
            selected_experts = mod.impl.llama_c.ggml_cast(ctx, mod.impl.llama_c.ggml_scale(ctx, f_sel, 1.0 / @as(f32, @floatFromInt(hp.n_group_experts))), mod.impl.llama_c.GGML_TYPE_I32);
            probs = mod.impl.llama_c.ggml_reshape_3d(ctx, probs, 1, hp.n_expert, n_tokens);
        } else {
            probs = mod.impl.llama_c.ggml_reshape_3d(ctx, probs, 1, a.n_expert, n_tokens);
        }

        var weights: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_rows(ctx, probs, selected_experts); // [1, n_expert_used, n_tokens]
        self.cb(weights, "ffn_moe_weights", il);

        if (a.gating_op == .softmax_weight) {
            weights = mod.impl.llama_c.ggml_reshape_2d(ctx, weights, a.n_expert_used, n_tokens);
            weights = mod.impl.llama_c.ggml_soft_max(ctx, weights); // [n_expert_used, n_tokens]
            weights = mod.impl.llama_c.ggml_reshape_3d(ctx, weights, 1, a.n_expert_used, n_tokens);
            self.cb(weights, "ffn_moe_weights_softmax", il);
        }

        if (a.norm_w) {
            weights = mod.impl.llama_c.ggml_reshape_2d(ctx, weights, a.n_expert_used, n_tokens);

            var weights_sum: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_sum_rows(ctx, weights); // [1, n_tokens]
            self.cb(weights_sum, "ffn_moe_weights_sum", il);

            if (self.model.arch == .deepseek41) {
                // model.py Gate.forward: weights / (sum + 1e-20); the sum can
                // fall below the F16 clamp below
                weights_sum = mod.impl.llama_c.ggml_scale_bias(ctx, weights_sum, 1.0, 1e-20);
            } else if (hp.expert_weights_norm_eps > 0.0) {
                weights_sum = mod.impl.llama_c.ggml_scale_bias(ctx, weights_sum, 1.0, hp.expert_weights_norm_eps);
            } else {
                // Avoid a division by zero: clamp to the smallest normal F16.
                weights_sum = mod.impl.llama_c.ggml_clamp(ctx, weights_sum, 6.103515625e-5, std.math.inf(f32));
            }
            self.cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

            weights = mod.impl.llama_c.ggml_div(ctx, weights, weights_sum); // [n_expert_used, n_tokens]
            self.cb(weights, "ffn_moe_weights_norm", il);

            weights = mod.impl.llama_c.ggml_reshape_3d(ctx, weights, 1, a.n_expert_used, n_tokens);
        }
        if (a.w_scale != 0.0 and a.w_scale != 1.0) {
            weights = mod.impl.llama_c.ggml_scale(ctx, weights, a.w_scale);
            self.cb(weights, "ffn_moe_weights_scaled", il);
        }

        // Early, so that the top-k MoE fusion can see it.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, weights);

        // benchmark only: the expert GEMMs use random ids, the router above
        // is not changed
        if (self.cparams.moe_random_routing and a.n_expert == hp.n_expert and a.n_expert_used <= hp.nExpertUsedMax() and n_tokens <= self.ubatch.n_tokens) {
            // fused top-k kernels write the router ids together with the
            // weights, so keep the ids alive until here; the empty get_rows
            // is skipped by the backends, it only adds this dependency
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, mod.impl.llama_c.ggml_get_rows(ctx, weights, mod.impl.llama_c.ggml_view_2d(ctx, selected_experts, 0, n_tokens, selected_experts.nb[1], 0)));

            selected_experts = self.buildInpMoeIds(a.n_expert_used, n_tokens);

            // host experts: compute the ids on the device, as the router ids
            // are, because the MoE cache and the expert copy read them there
            if (a.down_exps.buffer != null and mod.impl.llama_c.ggml_backend_buffer_is_host(a.down_exps.buffer)) {
                selected_experts = mod.impl.llama_c.ggml_cont(ctx, selected_experts);
            }
        }

        // compute the expert input before the slot lookup, so that the
        // scheduler prefetches it for the CPU part (the router can read a
        // different tensor)
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, cur);

        // the experts of host-resident layers may be read from the MoE cache
        // (see `MoeCache.buildLookup`)
        const cache: mod.moe_cache.Lookup = if (self.moe_cache) |mc|
            mc.buildLookup(self, .{ .il = il, .up_exps = a.up_exps, .gate_exps = a.gate_exps, .down_exps = a.down_exps, .gate_up_exps = a.gate_up_exps, .weight_before_ffn = weight_before_ffn }, selected_experts)
        else
            .{};

        cur = mod.impl.llama_c.ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);

        if (weight_before_ffn) {
            // Repeat cur to [n_embd, n_expert_used, n_tokens].
            const repeated: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_repeat_4d(ctx, cur, n_embd, a.n_expert_used, n_tokens, 1);
            cur = mod.impl.llama_c.ggml_mul(ctx, repeated, weights);
            self.cb(cur, "ffn_moe_weighted", il);
        }

        // the lambda's captures, for the MoE cache's callback
        const Closure = struct {
            b: *const Builder,
            a: *const MoeFfn,
            il: c_int,

            fn call(x: *mod.impl.llama_c.ggml_tensor, ids: *mod.impl.llama_c.ggml_tensor, mm_ids: ?*mod.impl.llama_c.ggml_tensor, cached: bool, user_data: ?*anyopaque) *mod.impl.llama_c.ggml_tensor {
                const c: *const @This() = @ptrCast(@alignCast(user_data.?));
                return c.b.buildMoeExperts(c.a, x, ids, mm_ids, cached, c.il);
            }
        };
        var closure: Closure = .{ .b = self, .a = &a, .il = il };

        var experts = if (cache.slots == null)
            self.buildMoeExperts(&a, cur, selected_experts, null, true, il)
        else
            self.moe_cache.?.buildExperts(self, cache, cur, selected_experts, Closure.call, &closure);

        if (a.down_exps_b) |b| {
            experts = mod.impl.llama_c.ggml_add_id(ctx, experts, b, selected_experts);
            self.cb(experts, "ffn_moe_down_biased", il);
        }

        // an expert output can be scaled by a norm weight, then normalized,
        // before the router weights apply
        // ergo: each expert has its own norm weight [n_embd, n_expert],
        // applied after the norm
        if (a.post_exp_norm != null and self.model.arch != .ergo) {
            experts = mod.impl.llama_c.ggml_mul(ctx, experts, a.post_exp_norm);
            experts = mod.impl.llama_c.ggml_rms_norm(ctx, experts, a.post_exp_norm_eps);
            self.cb(experts, "ffn_moe_post_exp_norm", il);
        } else if (a.post_exp_norm) |n| {
            mod.impl.assert(n.ne[1] == a.n_expert, "llama-graph.cpp", 2777, "post_exp_norm->ne[1] == n_expert");
            var ids_e: *mod.impl.llama_c.ggml_tensor = if (mod.impl.llama_c.ggml_is_contiguous(selected_experts)) selected_experts else mod.impl.llama_c.ggml_cont(ctx, selected_experts);
            ids_e = mod.impl.llama_c.ggml_reshape_1d(ctx, ids_e, a.n_expert_used * n_tokens);
            var norm_w: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_rows(ctx, n, ids_e); // [n_embd, n_expert_used * n_tokens]
            norm_w = mod.impl.llama_c.ggml_reshape_3d(ctx, norm_w, experts.ne[0], a.n_expert_used, n_tokens);
            experts = mod.impl.llama_c.ggml_rms_norm(ctx, experts, a.post_exp_norm_eps);
            experts = mod.impl.llama_c.ggml_mul(ctx, experts, norm_w);
            self.cb(experts, "ffn_moe_post_exp_norm", il);
        }

        if (!weight_before_ffn) {
            experts = mod.impl.llama_c.ggml_mul(ctx, experts, weights);
            self.cb(experts, "ffn_moe_weighted", il);
        }

        mod.impl.llama_c.ggml_build_forward_expand(self.gf, experts);

        std.debug.assert(a.n_expert_used > 0);

        // The views go into the graph before the adds. Aggregated over the
        // layer's own `n_expert_used`, not the argument, so a warmup -- which
        // routes to every expert -- does not add a node per expert, and a
        // Puzzle-style model with per-layer counts sums the right number.
        // ref: https://github.com/ggml-org/llama.cpp/pull/14753
        const n_expert_used_il = hp.nExpertUsed(@intCast(il));
        var cur_experts: [mod.hparams.max_experts]*mod.impl.llama_c.ggml_tensor = undefined;
        for (0..n_expert_used_il) |i| {
            cur_experts[i] = mod.impl.llama_c.ggml_view_2d(ctx, experts, n_embd, n_tokens, experts.nb[2], i * experts.nb[1]);
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, cur_experts[i]);
        }

        var moe_out = cur_experts[0];
        for (1..n_expert_used_il) |i| {
            moe_out = mod.impl.llama_c.ggml_add(ctx, moe_out, cur_experts[i]);
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, moe_out);
        }

        // A single expert's view is not contiguous.
        if (n_expert_used_il == 1) moe_out = mod.impl.llama_c.ggml_cont(ctx, moe_out);

        self.cb(moe_out, "ffn_moe_out", il);

        return moe_out;
    }

    // -------------------------------------------------------------------------
    // Inputs

    /// `build_inp_embd` with `tok_scale` at its default, 1.
    pub fn buildInpEmbd(self: *const Builder, tok_embd: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        return self.buildInpEmbdScaled(tok_embd, 1.0);
    }

    /// The token rows' embeddings from their `GET_ROWS`, with the inverse
    /// Hadamard transform of a latent table, the LoRA deltas and padding:
    /// `build_inp_embd`'s `build_tok` lambda.
    fn buildTok(self: *const Builder, tok_embd: *mod.impl.llama_c.ggml_tensor, cur_: *mod.impl.llama_c.ggml_tensor, ids: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        const n_embd_inp: i64 = self.hparams.nEmbdInp();
        const n_embd: i64 = self.hparams.n_embd;
        var cur = cur_;
        // a Hadamard-latent table stores rotated rows: restore the primal
        // basis, h = s * (H z)
        if (self.hdmd) |hdmd| {
            if (hdmd.inv.get(tok_embd)) |t| {
                cur = mulMatHadamard(ctx, cur, t.rot);
                if (t.signs) |signs| {
                    cur = mod.impl.llama_c.ggml_mul(ctx, cur, signs);
                }
            }
        }
        for (self.lorasOf()) |lora| {
            const lw = lora.lora.getWeight(tok_embd) orelse continue;
            const scale = lw.getScale(lora.lora.alpha, lora.scale);
            const delta = mod.impl.llama_c.ggml_scale(ctx, mod.impl.llama_c.ggml_mul_mat(ctx, lw.b, mod.impl.llama_c.ggml_get_rows(ctx, lw.a, ids)), scale);
            cur = mod.impl.llama_c.ggml_add(ctx, cur, delta);
        }
        if (n_embd_inp != n_embd) cur = mod.impl.llama_c.ggml_pad(ctx, cur, @intCast(@as(i64, self.hparams.nEmbdInp()) - n_embd), 0, 0, 0);
        return cur;
    }

    /// Ports `llm_graph_context`'s `build_inp_embd` (llama-graph.cpp:2829
    /// @1579b0254): the token embeddings, the embeddings given, or -- for a
    /// mixed ubatch -- the given ones with the token rows written over them,
    /// chosen by the batch at compute time. The `GET_ROWS` of the token
    /// paths are ordered to the front of the graph, so the embeddings stay
    /// in the host buffer and the lookups run before anything else.
    ///
    /// Parameters:
    /// - `tok_embd`: the token embedding table.
    /// - `tok_scale`: a scale for the token rows only.
    ///
    /// Return: `[n_embd, n_tokens]`.
    pub fn buildInpEmbdScaled(self: *const Builder, tok_embd: *mod.impl.llama_c.ggml_tensor, tok_scale: f32) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        const n_embd_inp: i64 = self.hparams.nEmbdInp();
        const n_embd: i64 = self.hparams.n_embd;

        const inp = std.heap.c_allocator.create(InpEmbd) catch oom();
        inp.* = .{ .n_embd = n_embd_inp };

        // the mixed path: set_rows the token rows into a copy of the
        // embedding rows, with inputs of its own, as select branches must
        // not share tensors
        const has_mixed = mod.arch.supportsMixedBatch(self.model.arch) and self.cparams.ctx_type == mod.impl.llama_c.LLAMA_CONTEXT_TYPE_DEFAULT;

        const n_tok_rows: i64 = if (has_mixed) nTokRows(self.ubatch) else 0;

        // the input tensors
        inp.tokens = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, self.ubatch.n_tokens);
        self.cb(inp.tokens.?, "inp_tokens", -1);
        mod.impl.llama_c.ggml_set_input(inp.tokens);
        self.res.t_inp_tokens = inp.tokens;

        inp.embd = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_F32, n_embd_inp, self.ubatch.n_tokens);
        self.cb(inp.embd.?, "inp_embd", -1);
        mod.impl.llama_c.ggml_set_input(inp.embd);

        if (has_mixed) {
            inp.mixed_tokens = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, n_tok_rows);
            self.cb(inp.mixed_tokens.?, "inp_mixed_tokens", -1);
            mod.impl.llama_c.ggml_set_input(inp.mixed_tokens);
        }

        // the embeddings of the three paths: the token ids through
        // `tok_embd`, the raw embeddings, and both mixed
        const embd0: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_rows(ctx, tok_embd, inp.tokens);
        mod.impl.llama_c.ggml_build_forward_order(self.gf, embd0);

        const embd1: *mod.impl.llama_c.ggml_tensor = inp.embd.?;

        var embd2: ?*mod.impl.llama_c.ggml_tensor = null;
        if (has_mixed) {
            embd2 = mod.impl.llama_c.ggml_get_rows(ctx, tok_embd, inp.mixed_tokens);
            mod.impl.llama_c.ggml_build_forward_order(self.gf, embd2);
        }

        // Select one of the three inputs, by the batch's contents.
        var inps: [3]?*mod.impl.llama_c.ggml_tensor = .{ null, null, null };

        // The token embeddings path.
        inps[0] = self.buildTok(tok_embd, embd0, inp.tokens.?);

        // The vector embeddings path.
        inps[1] = embd1;

        if (has_mixed) {
            inp.mixed_slots = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I64, n_tok_rows);
            self.cb(inp.mixed_slots.?, "inp_mixed_slots", -1);
            mod.impl.llama_c.ggml_set_input(inp.mixed_slots);

            inp.mixed_embd = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_F32, n_embd_inp, self.ubatch.n_tokens);
            self.cb(inp.mixed_embd.?, "inp_mixed_embd", -1);
            mod.impl.llama_c.ggml_set_input(inp.mixed_embd);

            // set_rows writes into its destination, so it gets a copy
            const embd_mixed = self.buildTok(tok_embd, embd2.?, inp.mixed_tokens.?);
            inps[2] = mod.impl.llama_c.ggml_set_rows(ctx, mod.impl.llama_c.ggml_dup(ctx, inp.mixed_embd), embd_mixed, inp.mixed_slots);
        }

        const idx: c_int = if (self.ubatch.isMixed()) 2 else if (self.ubatch.token != null) 0 else 1;

        var cur = mod.impl.llama_c.ggml_build_forward_select(self.gf, @ptrCast(&inps), if (has_mixed) 3 else 2, idx);
        if (n_embd_inp != n_embd) cur = mod.impl.llama_c.ggml_view_2d(ctx, cur, n_embd, self.n_tokens, cur.*.nb[1], 0);

        self.res.t_inp_embd = cur;

        // For deepstack models only the token inputs (text) are scaled; raw
        // embeddings are taken to be multimodal inputs.
        const scale_tok_only = self.hparams.f_embedding_scale != 0.0 and self.hparams.n_deepstack_layers > 0;

        // Granite
        if (self.hparams.f_embedding_scale != 0.0 and !scale_tok_only) {
            if (!mod.impl.llama_c.ggml_is_contiguous(cur)) cur = mod.impl.llama_c.ggml_cont(ctx, cur);
            cur = mod.impl.llama_c.ggml_scale(ctx, cur, self.hparams.f_embedding_scale);
        }

        // Scale the token rows only, after the select, so the graph is the
        // same whatever the batch holds.
        inp.scale_tok = tok_scale * (if (scale_tok_only) self.hparams.f_embedding_scale else 1.0);
        if (inp.scale_tok != 1.0) {
            inp.scale_rows = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_F32, 1, self.ubatch.n_tokens);
            self.cb(inp.scale_rows.?, "inp_scale_rows", -1);
            mod.impl.llama_c.ggml_set_input(inp.scale_rows);

            if (!mod.impl.llama_c.ggml_is_contiguous(cur)) cur = mod.impl.llama_c.ggml_cont(ctx, cur);
            cur = mod.impl.llama_c.ggml_mul(ctx, cur, inp.scale_rows);
        }

        self.cb(cur, "embd", -1);
        _ = self.res.addInput(InpEmbd, inp);

        // The embeddings are materialized in the graph immediately.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, cur);
        return cur;
    }

    /// Ports `llm_graph_context`'s `build_inp_embd_state` (llama-graph.cpp:2999
    /// @1579b0254): the state input of an MTP graph, rows of the `h_nextn`
    /// device buffer of `ctx_state_src`, or uploaded from `ubatch.embd_state`.
    pub fn buildInpEmbdState(self: *const Builder, inp: *InpEmbdH, n_embd_state: i64) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        if (self.ubatch.data != null and self.ubatch.data.?.embd_state_row.items.len != 0) {
            mod.impl.assert(self.h_nextn_src != null and self.h_nextn_src.?.ne[0] == n_embd_state, "llama-graph.cpp", 3001, "h_nextn_src != nullptr && h_nextn_src->ne[0] == n_embd_state");

            const h_rows = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, self.n_tokens);
            mod.impl.llama_c.ggml_set_input(h_rows);
            _ = mod.impl.llama_c.ggml_set_name(h_rows, "mtp_h_rows");
            inp.h_rows = h_rows;

            return mod.impl.llama_c.ggml_get_rows(ctx, self.h_nextn_src, h_rows);
        }

        const h = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_F32, n_embd_state, self.n_tokens);
        mod.impl.llama_c.ggml_set_input(h);
        _ = mod.impl.llama_c.ggml_set_name(h, "mtp_h_input");

        return h;
    }

    /// Ports `llm_graph_context`'s `build_inp_pos` (llama-graph.cpp:3017 @1579b0254).
    pub fn buildInpPos(self: *const Builder) *mod.impl.llama_c.ggml_tensor {
        const inp = std.heap.c_allocator.create(InpPos) catch oom();
        inp.* = .{ .n_pos_per_embd = self.hparams.nPosPerEmbd(), .rope_section_order = self.hparams.rope_section_order };
        inp.pos = mod.impl.llama_c.ggml_new_tensor_1d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, self.n_tokens * self.hparams.nPosPerEmbd());
        mod.impl.llama_c.ggml_set_input(inp.pos);
        self.cb(inp.pos.?, "inp_pos", -1);
        _ = self.res.addInput(InpPos, inp);
        return inp.pos.?;
    }

    /// Ports `llm_graph_context`'s `build_inp_attn_scale` (llama-graph.cpp:3031
    /// @1579b0254): Llama 4's temperature-tuning scale, `[1, 1, n_tokens]`
    /// so it broadcasts over Q.
    pub fn buildInpAttnScale(self: *const Builder) *mod.impl.llama_c.ggml_tensor {
        const hp = self.hparams;
        const inp = std.heap.c_allocator.create(InpAttnTemp) catch oom();
        inp.* = .{
            .n_attn_temp_floor_scale = hp.n_attn_temp_floor_scale,
            .f_attn_temp_scale = hp.f_attn_temp_scale,
            .f_attn_temp_offset = hp.f_attn_temp_offset,
            .attn_temp_pow = hp.attn_temp_pow,
        };

        // This needs to be 1x1xN for broadcasting.
        inp.attn_scale = mod.impl.llama_c.ggml_new_tensor_3d(self.ctx0, mod.impl.llama_c.GGML_TYPE_F32, 1, 1, self.n_tokens);
        mod.impl.llama_c.ggml_set_input(inp.attn_scale);
        self.cb(inp.attn_scale.?, "inp_attn_scale", -1);

        _ = self.res.addInput(InpAttnTemp, inp);
        return inp.attn_scale.?;
    }

    /// Ports `llm_graph_context`'s `build_inp_out_ids` (llama-graph.cpp:3046
    /// @1579b0254). Always built, even when every token is an output, so the
    /// graph's topology does not depend on the output count.
    pub fn buildInpOutIds(self: *const Builder) *mod.impl.llama_c.ggml_tensor {
        const inp = std.heap.c_allocator.create(InpOutIds) catch oom();
        inp.* = .{ .n_outputs = @intCast(self.n_outputs) };
        inp.out_ids = mod.impl.llama_c.ggml_new_tensor_1d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, self.n_outputs);
        mod.impl.llama_c.ggml_set_input(inp.out_ids);
        _ = mod.impl.llama_c.ggml_set_name(inp.out_ids, "out_ids");
        _ = self.res.addInput(InpOutIds, inp);
        return inp.out_ids.?;
    }

    /// Ports `llm_graph_context`'s `build_inp_mean` (llama-graph.cpp:3068 @1579b0254).
    pub fn buildInpMean(self: *const Builder) *mod.impl.llama_c.ggml_tensor {
        const inp = std.heap.c_allocator.create(InpMean) catch oom();
        inp.* = .{ .cparams = self.cparams.* };
        inp.mean = mod.impl.llama_c.ggml_new_tensor_2d(self.ctx0, mod.impl.llama_c.GGML_TYPE_F32, self.n_tokens, nPooled(self.cparams, self.ubatch));
        mod.impl.llama_c.ggml_set_input(inp.mean);
        _ = mod.impl.llama_c.ggml_set_name(inp.mean, "mean");
        _ = self.res.addInput(InpMean, inp);
        return inp.mean.?;
    }

    /// Ports `llm_graph_context`'s `build_inp_cls` (llama-graph.cpp:3082 @1579b0254).
    pub fn buildInpCls(self: *const Builder) *mod.impl.llama_c.ggml_tensor {
        const inp = std.heap.c_allocator.create(InpCls) catch oom();
        inp.* = .{ .cparams = self.cparams.*, .arch = self.model.arch };
        inp.cls = mod.impl.llama_c.ggml_new_tensor_1d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, nPooled(self.cparams, self.ubatch));
        mod.impl.llama_c.ggml_set_input(inp.cls);
        _ = mod.impl.llama_c.ggml_set_name(inp.cls, "cls");
        _ = self.res.addInput(InpCls, inp);
        return inp.cls.?;
    }

    /// Ports `llm_graph_context`'s `build_inp_moe_ids` (llama-graph.cpp:3096
    /// @1579b0254): the random expert ids of `LLAMA_MOE_RANDOM_ROUTING`, one
    /// input `[n_expert_used_max, n_tokens]` per graph and a view of it per
    /// other shape, since each distinct tensor is copied to the device on
    /// each ubatch.
    ///
    /// Parameters:
    /// - `n_used`: the experts per token.
    /// - `n_rows`: the tokens.
    ///
    /// Return: I32 `[n_used, n_rows]`, owned by the graph.
    pub fn buildInpMoeIds(self: *const Builder, n_used: i64, n_rows: i64) *mod.impl.llama_c.ggml_tensor {
        const ts = &self.res.t_moe_ids;

        if (ts.items.len == 0) {
            const inp = std.heap.c_allocator.create(InpMoeIds) catch oom();
            inp.* = .{ .n_expert = self.hparams.n_expert };

            const cur: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_2d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, self.hparams.nExpertUsedMax(), self.n_tokens);
            inp.ids = cur;
            mod.impl.llama_c.ggml_set_input(cur);
            self.cb(cur, "inp_moe_ids", -1);

            ts.append(std.heap.c_allocator, cur) catch oom();

            _ = self.res.addInput(InpMoeIds, inp);
        }

        // one tensor per shape: each distinct tensor is copied to the device
        // on each ubatch
        for (ts.items) |t| {
            if (t.ne[0] == n_used and t.ne[1] == n_rows) {
                return t;
            }
        }

        const t0 = ts.items[0];
        ts.append(std.heap.c_allocator, mod.impl.llama_c.ggml_view_2d(self.ctx0, t0, n_used, n_rows, t0.nb[1], 0)) catch oom();

        return ts.items[ts.items.len - 1];
    }

    // -------------------------------------------------------------------------
    // Attention

    /// `build_attn_mha` with `k_scale` and `v_scale` at their defaults,
    /// null.
    pub fn buildAttnMha(self: *const Builder, q_: *mod.impl.llama_c.ggml_tensor, k_: *mod.impl.llama_c.ggml_tensor, v_: *mod.impl.llama_c.ggml_tensor, kq_mask: ?*mod.impl.llama_c.ggml_tensor, kv_rows: ?*mod.impl.llama_c.ggml_tensor, bias: ?*mod.impl.llama_c.ggml_tensor, bias_idxs: ?*mod.impl.llama_c.ggml_tensor, sinks: ?*mod.impl.llama_c.ggml_tensor, v_mla: ?*mod.impl.llama_c.ggml_tensor, n_kv_max: i64, kq_scale: f32, il: c_int) *mod.impl.llama_c.ggml_tensor {
        return self.buildAttnMhaScaled(q_, k_, v_, kq_mask, kv_rows, bias, bias_idxs, sinks, v_mla, n_kv_max, kq_scale, il, null, null);
    }

    /// Ports `llm_graph_context`'s `build_attn_mha` (llama-graph.cpp:3197 @1579b0254).
    ///
    /// `kv_rows`, `[n_kv, n_stream]`, lists the cells each stream attends,
    /// K and V then being shared by the streams (flash attention only).
    /// `n_kv_max` bounds the finite entries of every mask row, letting a
    /// backend run flash attention over them alone; 0 for a dense mask.
    ///
    /// Parameters:
    /// - `bias`: `[n_bins, n_head_q, n_tokens]` with `bias_idxs`, a per-head
    ///   attention bias by bin; or a dense `[n_kv, n_tokens, n_head_kv,
    ///   n_stream]` bias, which flash attention does not take; or null.
    /// - `bias_idxs`: the bin of each mask entry, `[n_kv, n_tokens]`.
    ///   Without flash attention the bias gathered by bin is added to the
    ///   mask.
    /// - `k_scale`, `v_scale`: the dequantization scales of the K and V
    ///   cache, or null.
    pub fn buildAttnMhaScaled(self: *const Builder, q_: *mod.impl.llama_c.ggml_tensor, k_: *mod.impl.llama_c.ggml_tensor, v_: *mod.impl.llama_c.ggml_tensor, kq_mask_: ?*mod.impl.llama_c.ggml_tensor, kv_rows: ?*mod.impl.llama_c.ggml_tensor, bias: ?*mod.impl.llama_c.ggml_tensor, bias_idxs: ?*mod.impl.llama_c.ggml_tensor, sinks: ?*mod.impl.llama_c.ggml_tensor, v_mla: ?*mod.impl.llama_c.ggml_tensor, n_kv_max: i64, kq_scale: f32, il: c_int, k_scale_: ?*mod.impl.llama_c.ggml_tensor, v_scale_: ?*mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        var q = q_;
        var k = k_;
        var v = v_;
        var kq_mask = kq_mask_;
        var k_scale = k_scale_;
        var v_scale = v_scale_;
        const v_trans = v.nb[1] > v.nb[2];

        // Split the batch into streams if needed.
        const n_stream = if (kv_rows) |r| r.ne[1] else k.ne[3];
        // The stream dimension steps over one stream's tokens, ne[2]/n_stream
        // rows of stride nb[2]: nb[3]/n_stream is that only for a contiguous
        // q, and nope-only MLA (glm5-next) passes a permuted one.
        q = mod.impl.llama_c.ggml_view_4d(ctx, q, q.ne[0], q.ne[1], @divTrunc(q.ne[2], n_stream), n_stream, q.nb[1], q.nb[2], q.nb[2] *% @as(usize, @intCast(@divTrunc(q.ne[2], n_stream))), 0);

        q = mod.impl.llama_c.ggml_permute(ctx, q, 0, 2, 1, 3);
        k = mod.impl.llama_c.ggml_permute(ctx, k, 0, 2, 1, 3);
        v = mod.impl.llama_c.ggml_permute(ctx, v, 0, 2, 1, 3);

        var cur: *mod.impl.llama_c.ggml_tensor = undefined;
        const use_flash_attn = self.cparams.flash_attn and (bias == null or bias_idxs != null);
        mod.impl.assert(use_flash_attn or kv_rows == null, "llama-graph.cpp", 3229, "use_flash_attn || kv_rows == nullptr");
        if (use_flash_attn) {
            mod.impl.assert(bias == null or bias_idxs != null, "llama-graph.cpp", 3231, "!bias || bias_idxs");

            if (k_scale) |ks| {
                q = mod.impl.llama_c.ggml_mul(ctx, q, ks);
            }

            if (v_trans) v = mod.impl.llama_c.ggml_transpose(ctx, v);
            // Without a KV cache, as in a non-causal embedding model.
            if (k.type == mod.impl.llama_c.GGML_TYPE_F32) k = mod.impl.llama_c.ggml_cast(ctx, k, mod.impl.llama_c.GGML_TYPE_F16);
            if (v.type == mod.impl.llama_c.GGML_TYPE_F32) v = mod.impl.llama_c.ggml_cast(ctx, v, mod.impl.llama_c.GGML_TYPE_F16);

            const softcap: f32 = if (self.hparams.attn_soft_cap) self.hparams.f_attn_logit_softcapping else 0.0;
            if (kv_rows) |rows| {
                cur = mod.impl.llama_c.ggml_flash_attn_ext_rows(ctx, q, k, v, kq_mask, rows, kq_scale, self.hparams.f_max_alibi_bias, softcap);
            } else {
                cur = mod.impl.llama_c.ggml_flash_attn_ext(ctx, q, k, v, kq_mask, kq_scale, self.hparams.f_max_alibi_bias, softcap);
            }
            self.res.addFusedNode(.{ .op = if (kv_rows != null) .flash_attn_kv_rows else .flash_attn, .tensor = cur, .il = il });

            mod.impl.llama_c.ggml_flash_attn_ext_set_bias(cur, bias, bias_idxs);
            mod.impl.llama_c.ggml_flash_attn_ext_set_sinks(cur, sinks);
            mod.impl.assert(n_kv_max >= 0 and n_kv_max <= std.math.maxInt(i32), "llama-graph.cpp", 3261, "n_kv_max >= 0 && n_kv_max <= INT32_MAX");
            mod.impl.llama_c.ggml_flash_attn_ext_set_n_kv_max(cur, @intCast(n_kv_max));
            _ = mod.impl.llama_c.ggml_prec_set_acc(cur, mod.impl.llama_c.GGML_PREC_F32);

            if (v_mla) |vm| {
                // As a matrix-matrix product with n_tokens in dimension 1;
                // the permutations only reinterpret the data.
                cur = mod.impl.llama_c.ggml_permute(ctx, cur, 0, 2, 1, 3);
                cur = self.buildLoraMm(vm, cur);
                self.cb(cur, "fattn_mla", il);
                cur = mod.impl.llama_c.ggml_permute(ctx, cur, 0, 2, 1, 3);
                cur = mod.impl.llama_c.ggml_cont(ctx, cur);
            }
            cur = mod.impl.llama_c.ggml_reshape_2d(ctx, cur, cur.ne[0] * cur.ne[1], cur.ne[2] * cur.ne[3]);
            if (v_scale) |vs| {
                cur = mod.impl.llama_c.ggml_mul(ctx, cur, vs);
            }
        } else {
            // add the bias to the mask
            if (bias) |bs| {
                var bias_dense: *mod.impl.llama_c.ggml_tensor = bs;
                if (bias_idxs) |idxs| {
                    // convert the indexed bias to dense
                    const bias_table: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_cont(ctx, mod.impl.llama_c.ggml_permute(ctx, bs, 1, 0, 2, 3));
                    bias_dense = mod.impl.llama_c.ggml_get_rows(ctx, bias_table, idxs);
                    bias_dense = mod.impl.llama_c.ggml_reshape_4d(ctx, bias_dense, q.ne[2], idxs.ne[0], q.ne[1], n_stream);
                    bias_dense = mod.impl.llama_c.ggml_permute(ctx, bias_dense, 2, 0, 1, 3);
                }
                bias_dense = mod.impl.llama_c.ggml_cast(ctx, bias_dense, kq_mask.?.type);
                self.cb(bias_dense, "kq_bias", il);
                kq_mask = mod.impl.llama_c.ggml_add(ctx, bias_dense, kq_mask);
                self.cb(kq_mask.?, "kq_mask_bias", il);
            }
            // A cache without an exported scale uses a unit scale.
            if ((mod.impl.llama_c.ggml_needs_scale(k.type) and k_scale == null) or (mod.impl.llama_c.ggml_needs_scale(v.type) and v_scale == null)) {
                const unit_scale = mod.impl.llama_c.ggml_fill(ctx, mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_F32, 1), 1.0);
                if (mod.impl.llama_c.ggml_needs_scale(k.type) and k_scale == null) {
                    k_scale = unit_scale;
                }
                if (mod.impl.llama_c.ggml_needs_scale(v.type) and v_scale == null) {
                    v_scale = unit_scale;
                }
            }
            var kq = mod.impl.llama_c.ggml_mul_mat_ext(ctx, k, q, k_scale, null);
            self.cb(kq, "kq", il);
            _ = mod.impl.llama_c.ggml_prec_set_acc(kq, mod.impl.llama_c.GGML_PREC_BF16);

            if (self.model.arch == .grok) {
                // kq = 30 * tanh(kq / 30), after the output multiplier.
                kq = mod.impl.llama_c.ggml_tanh(ctx, mod.impl.llama_c.ggml_scale(ctx, kq, self.hparams.f_attn_out_scale / self.hparams.f_attn_logit_softcapping));
                self.cb(kq, "kq_tanh", il);
                kq = mod.impl.llama_c.ggml_scale(ctx, kq, self.hparams.f_attn_logit_softcapping);
                self.cb(kq, "kq_scaled", il);
            }
            if (self.hparams.attn_soft_cap) {
                kq = mod.impl.llama_c.ggml_scale(ctx, kq, 1.0 / self.hparams.f_attn_logit_softcapping);
                self.cb(kq, "kq_scaled_1", il);
                kq = mod.impl.llama_c.ggml_tanh(ctx, kq);
                self.cb(kq, "kq_tanh", il);
                kq = mod.impl.llama_c.ggml_scale(ctx, kq, self.hparams.f_attn_logit_softcapping);
                self.cb(kq, "kq_scaled_2", il);
            }

            kq = mod.impl.llama_c.ggml_soft_max_ext(ctx, kq, kq_mask, kq_scale, self.hparams.f_max_alibi_bias);
            mod.impl.llama_c.ggml_soft_max_add_sinks(kq, sinks);
            self.cb(kq, "kq_soft_max", il);

            if (!v_trans) {
                // Avoid this branch.
                v = mod.impl.llama_c.ggml_cont(ctx, mod.impl.llama_c.ggml_transpose(ctx, v));
                self.cb(v, "v_cont", il);
            }

            var kqv = mod.impl.llama_c.ggml_mul_mat_ext(ctx, v, kq, v_scale, null);
            self.cb(kqv, "kqv", il);

            // MLA with absorption decompresses from MQA back to MHA.
            if (v_mla) |vm| {
                kqv = self.buildLoraMm(vm, kqv);
                self.cb(kqv, "kqv_mla", il);
            }

            cur = mod.impl.llama_c.ggml_permute(ctx, kqv, 0, 2, 1, 3);
            // Recombine the streams.
            cur = mod.impl.llama_c.ggml_cont_2d(ctx, cur, cur.ne[0] * cur.ne[1], cur.ne[2] * cur.ne[3]);

            if (!self.cparams.offload_kqv) {
                // Every node between the KV store and the output runs on the CPU.
                mod.impl.llama_c.ggml_backend_sched_set_tensor_backend(self.sched, cur, self.backend_cpu);
            }
        }

        mod.impl.llama_c.ggml_build_forward_expand(self.gf, cur);
        return cur;
    }

    /// Ports `build_attn_inp_kv_impl` (llama-graph.cpp:3459 @1579b0254).
    fn buildAttnInpKvImpl(self: *const Builder, mctx_cur: *const mod.kv_cache.KvCacheContext) *InpAttnKv {
        const inp = std.heap.c_allocator.create(InpAttnKv) catch oom();
        inp.* = .{ .hparams = self.hparams, .cparams = self.cparams.*, .mctx = mctx_cur };
        mod.impl.assert(@as(mod.hparams.SwaType, @fromBackingInt(@intCast(self.hparams.swa_type))) == .none, "llama-graph.cpp", 3469, "hparams.swa_type == LLAMA_SWA_TYPE_NONE && \"Use llama_kv_cache_iswa for SWA\"");
        inp.self_k_idxs = mctx_cur.buildInputKIdxs(self.ctx0, self.ubatch);
        inp.self_v_idxs = mctx_cur.buildInputVIdxs(self.ctx0, self.ubatch);
        inp.self_attn_mask = buildAttnInpAttnMask(self.ctx0, mctx_cur, self.ubatch, self.cparams);
        inp.self_k_rot = mctx_cur.getKRot();
        inp.self_v_rot = mctx_cur.getVRot();
        return inp;
    }

    /// Ports `llm_graph_context`'s `build_attn_inp_kv` (llama-graph.cpp:3483 @1579b0254).
    pub fn buildAttnInpKv(self: *const Builder) *InpAttnKv {
        const mctx_cur = self.mctx.?.cast(mod.kv_cache.KvCacheContext);
        return self.res.addInput(InpAttnKv, self.buildAttnInpKvImpl(mctx_cur));
    }

    /// Ports `llm_graph_context`'s `build_attn_inp_kv_msa` (llama-graph.cpp:4078
    /// @1579b0254): the base cache's input, and the indexer cache's
    /// destination indices when MSA is on.
    pub fn buildAttnInpKvMsa(self: *const Builder, msa_enabled: bool) *InpAttnKvMsa {
        const mctx_cur = self.mctx.?.cast(mod.kv_cache_msa.MsaContext);

        const inp = std.heap.c_allocator.create(InpAttnKvMsa) catch oom();
        inp.* = .{ .base = .{ .hparams = self.hparams, .cparams = self.cparams.*, .mctx = mctx_cur.getBase() }, .mctx_msa = mctx_cur };

        const mctx_base = mctx_cur.getBase();
        const mctx_idx = mctx_cur.getIdx();

        {
            mod.impl.assert(@as(mod.hparams.SwaType, @fromBackingInt(@intCast(self.hparams.swa_type))) == .none, "llama-graph.cpp", 4087, "hparams.swa_type == LLAMA_SWA_TYPE_NONE && \"Use llama_kv_cache_iswa for SWA\"");

            inp.base.self_k_idxs = mctx_base.buildInputKIdxs(self.ctx0, self.ubatch);
            inp.base.self_v_idxs = mctx_base.buildInputVIdxs(self.ctx0, self.ubatch);

            inp.base.self_attn_mask.raw = buildAttnInpKqMask(self.ctx0, mctx_base, self.ubatch, self.cparams, false);
        }

        inp.base.self_k_rot = mctx_base.getKRot();
        inp.base.self_v_rot = mctx_base.getVRot();

        if (msa_enabled) {
            inp.self_k_idxs_idx = mctx_idx.buildInputKIdxs(self.ctx0, self.ubatch);
        }

        return self.res.addInput(InpAttnKvMsa, inp);
    }

    /// `llm_graph_context`'s `build_attn`: the C++ overloads it on the
    /// input's type, and this dispatches the same way, so an architecture
    /// built for either memory calls it alike.
    ///
    /// Return: the attention output, projected by `wo` when given.
    pub fn buildAttn(
        self: *const Builder,
        inp: anytype,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur: *mod.impl.llama_c.ggml_tensor,
        k_cur: ?*mod.impl.llama_c.ggml_tensor,
        v_cur: ?*mod.impl.llama_c.ggml_tensor,
        kq_b: ?*mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        v_mla: ?*mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        return switch (@TypeOf(inp)) {
            *InpAttnKv => self.buildAttnKv(inp, wo, wo_b, q_cur, k_cur.?, v_cur.?, kq_b, sinks, v_mla, kq_scale, il),
            *InpAttnNoCache => self.buildAttnNoCache(inp, wo, wo_b, q_cur, k_cur.?, v_cur.?, kq_b, sinks, v_mla, kq_scale, il),
            *InpAttnK => self.buildAttnK(inp, wo, wo_b, q_cur, k_cur.?, v_cur.?, kq_b, sinks, v_mla, kq_scale, il),
            *InpAttnCross => self.buildAttnCross(inp, wo, wo_b, q_cur, k_cur.?, v_cur.?, kq_b, sinks, v_mla, kq_scale, il),
            *InpAttnKvIswa => self.buildAttnKvIswa(inp, wo, wo_b, q_cur, k_cur, v_cur, kq_b, sinks, v_mla, kq_scale, il),
            // `llm_graph_input_attn_kv_msa` derives from `llm_graph_input_attn_kv`.
            *InpAttnKvMsa => self.buildAttnKv(&inp.base, wo, wo_b, q_cur, k_cur.?, v_cur.?, kq_b, sinks, v_mla, kq_scale, il),
            *InpAttnKIswa => self.buildAttnKIswa(inp, wo, wo_b, q_cur, k_cur, v_cur.?, kq_b, sinks, v_mla, kq_scale, il),
            *InpAttnKDsa => @compileError("the DSA overload of build_attn takes the indexer's top_k: call buildAttnDsa"),
            *InpMemHybridIswaRel => @compileError("the relative-position overload of build_attn takes a bias table: call buildAttnIswaRel"),
            else => @compileError("build_attn has no overload for " ++ @typeName(@TypeOf(inp))),
        };
    }

    /// Ports `build_attn_scale_kv_inputs` (llama-graph.cpp:3491 @1579b0254):
    /// for a scaled (FP8) cache, store K/s and V/s; `build_attn_mha` applies
    /// the dequant scales.
    fn buildAttnScaleKvInputs(ctx: *mod.impl.llama_c.ggml_context, mctx: *const mod.kv_cache.KvCacheContext, k: *?*mod.impl.llama_c.ggml_tensor, v: *?*mod.impl.llama_c.ggml_tensor, il: c_int) void {
        if (k.*) |kk| {
            if (mctx.getKScale(il)) |scale| {
                k.* = mod.impl.llama_c.ggml_div(ctx, kk, scale);
            }
        }

        if (v.*) |vv| {
            if (mctx.getVScale(il)) |scale| {
                v.* = mod.impl.llama_c.ggml_div(ctx, vv, scale);
            }
        }
    }

    /// Ports `llm_graph_context`'s `build_attn` over a KV cache
    /// (llama-graph.cpp:3510 @1579b0254): store K and V, attend, project.
    /// Training bypasses the cache -- gradients cannot flow through it --
    /// and attends the ubatch's own K and V.
    fn buildAttnKv(
        self: *const Builder,
        inp: *InpAttnKv,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur_: *mod.impl.llama_c.ggml_tensor,
        k_cur_: *mod.impl.llama_c.ggml_tensor,
        v_cur_: *mod.impl.llama_c.ggml_tensor,
        kq_b: ?*mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        v_mla: ?*mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        mod.impl.assert(v_mla == null, "llama-graph.cpp", 3522, "v_mla == nullptr");
        var q_cur = q_cur_;
        var k_cur = k_cur_;
        var v_cur = v_cur_;

        const ilu: usize = @intCast(il);
        if (inp.self_k_rot[ilu]) |r| {
            q_cur = mulMatHadamard(ctx, q_cur, r);
            k_cur = mulMatHadamard(ctx, k_cur, r);
        }
        if (inp.self_v_rot[ilu]) |r| v_cur = mulMatHadamard(ctx, v_cur, r);

        const mctx_cur = inp.mctx;

        {
            var k_opt: ?*mod.impl.llama_c.ggml_tensor = k_cur;
            var v_opt: ?*mod.impl.llama_c.ggml_tensor = v_cur;
            buildAttnScaleKvInputs(ctx, mctx_cur, &k_opt, &v_opt, il);
            k_cur = k_opt.?;
            v_cur = v_opt.?;
        }

        // Added together so they are not reordered, which reduces the
        // number of splits; k last, so RoPE can fuse into the cache write.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, q_cur);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, v_cur);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, k_cur);

        var k: *mod.impl.llama_c.ggml_tensor = undefined;
        var v: *mod.impl.llama_c.ggml_tensor = undefined;
        if (self.cparams.training) {
            mod.impl.assert(mctx_cur.getNKv() == self.n_tokens, "llama-graph.cpp", 3549, "mctx_cur->get_n_kv() == n_tokens");
            k = k_cur;
            v = v_cur;
        } else {
            // Store to the KV cache.
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, mctx_cur.cpyK(ctx, k_cur, inp.getKIdxs(), il));
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, mctx_cur.cpyV(ctx, v_cur, inp.getVIdxs(), il));
            k = mctx_cur.getK(ctx, il);
            v = mctx_cur.getV(ctx, il);
        }

        const kq_mask = inp.self_attn_mask.raw;
        const kv_rows = inp.self_attn_mask.rows;

        var cur = self.buildAttnMhaScaled(q_cur, k, v, kq_mask, kv_rows, kq_b, null, sinks, v_mla, 0, kq_scale, il, mctx_cur.getKScale(il), mctx_cur.getVScale(il));
        self.cb(cur, "kqv_out", il);

        if (inp.self_v_rot[ilu]) |r| cur = mulMatHadamard(ctx, cur, r);

        if (wo) |w| cur = self.buildLoraMm(w, cur);
        if (wo_b) |b| cur = mod.impl.llama_c.ggml_add(ctx, cur, b);
        return cur;
    }

    /// Ports `llm_graph_context`'s `build_attn_inp_no_cache` (llama-graph.cpp:3374
    /// @1579b0254).
    pub fn buildAttnInpNoCache(self: *const Builder) *InpAttnNoCache {
        const inp = std.heap.c_allocator.create(InpAttnNoCache) catch oom();
        inp.* = .{ .hparams = self.hparams, .cparams = self.cparams.*, .debug = inputDebug() };

        // Flash attention needs an F16 mask.
        const type_mask: mod.impl.llama_c.enum_ggml_type = if (self.cparams.flash_attn) mod.impl.llama_c.GGML_TYPE_F16 else mod.impl.llama_c.GGML_TYPE_F32;

        // Without a KV cache, the KV values are the tokens of the batch,
        // padded as the KV cache pads them (`llama_kv_cache::get_n_kv`).
        const n_kv: i64 = @divTrunc(self.n_tokens + 255, 256) * 256;

        inp.self_attn_mask.raw = mod.impl.llama_c.ggml_new_tensor_4d(self.ctx0, type_mask, n_kv, self.n_tokens, 1, 1);
        mod.impl.llama_c.ggml_set_input(inp.self_attn_mask.raw);
        self.cb(inp.self_attn_mask.raw.?, "self_kq_mask", -1);

        if (@as(mod.hparams.SwaType, @fromBackingInt(@intCast(self.hparams.swa_type))) != .none) {
            inp.self_attn_mask_swa.raw = mod.impl.llama_c.ggml_new_tensor_4d(self.ctx0, type_mask, n_kv, self.n_tokens, 1, 1);
            mod.impl.llama_c.ggml_set_input(inp.self_attn_mask_swa.raw);
        } else {
            inp.self_attn_mask_swa.raw = null;
        }

        return self.res.addInput(InpAttnNoCache, inp);
    }

    /// Ports `llm_graph_context`'s `build_attn` without a cache
    /// (llama-graph.cpp:3397 @1579b0254): attention within the batch, its
    /// KV values padded to the mask's.
    fn buildAttnNoCache(
        self: *const Builder,
        inp: *InpAttnNoCache,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur: *mod.impl.llama_c.ggml_tensor,
        k_cur: *mod.impl.llama_c.ggml_tensor,
        v_cur: *mod.impl.llama_c.ggml_tensor,
        kq_b: ?*mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        v_mla: ?*mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        // Added together so they are not reordered, which reduces the
        // number of splits.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, q_cur);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, k_cur);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, v_cur);

        const is_swa = self.hparams.isSwa(@intCast(il));

        const kq_mask = if (is_swa) inp.self_attn_mask_swa.raw else inp.self_attn_mask.raw;
        const kv_rows = if (is_swa) inp.self_attn_mask_swa.rows else inp.self_attn_mask.rows;

        // [TAG_NO_CACHE_PAD] The C++'s TODO: with equal sequences the three
        // tensors could be split into a stream each, which may not be worth it
        // (https://github.com/ggml-org/llama.cpp/pull/15636).

        const q = q_cur;
        var k = k_cur;
        var v = v_cur;

        // the KV values and the KQ bias are padded with zeros up to the KV
        // dimension of the mask
        const n_kv_pad: c_int = @intCast(kq_mask.?.ne[0] - k.ne[2]);

        k = mod.impl.llama_c.ggml_pad(self.ctx0, k, 0, 0, n_kv_pad, 0);
        v = mod.impl.llama_c.ggml_pad(self.ctx0, v, 0, 0, n_kv_pad, 0);

        const kq_b_pad: ?*mod.impl.llama_c.ggml_tensor = if (kq_b) |b| mod.impl.llama_c.ggml_pad(self.ctx0, b, n_kv_pad, 0, 0, 0) else null;

        var cur = self.buildAttnMha(q, k, v, kq_mask, kv_rows, kq_b_pad, null, sinks, v_mla, 0, kq_scale, il);
        self.cb(cur, "kqv_out", il);

        if (wo) |w| cur = self.buildLoraMm(w, cur);

        if (wo_b) |b| cur = mod.impl.llama_c.ggml_add(self.ctx0, cur, b);

        return cur;
    }

    /// Ports `build_attn_inp_k_impl` (llama-graph.cpp:3588 @1579b0254).
    fn buildAttnInpKImpl(self: *const Builder, mctx_cur: *const mod.kv_cache.KvCacheContext) *InpAttnK {
        const inp = std.heap.c_allocator.create(InpAttnK) catch oom();
        inp.* = .{ .hparams = self.hparams, .cparams = self.cparams.*, .mctx = mctx_cur };

        mod.impl.assert(@as(mod.hparams.SwaType, @fromBackingInt(@intCast(self.hparams.swa_type))) == .none, "llama-graph.cpp", 3598, "hparams.swa_type == LLAMA_SWA_TYPE_NONE && \"Use llama_kv_cache_iswa for SWA\"");

        inp.self_k_idxs = mctx_cur.buildInputKIdxs(self.ctx0, self.ubatch);

        inp.self_attn_mask.raw = buildAttnInpKqMask(self.ctx0, mctx_cur, self.ubatch, self.cparams, false);

        return inp;
    }

    /// Ports `llm_graph_context`'s `build_attn_inp_k` (llama-graph.cpp:3608 @1579b0254).
    pub fn buildAttnInpK(self: *const Builder) *InpAttnK {
        const mctx_cur = self.mctx.?.cast(mod.kv_cache.KvCacheContext);
        return self.res.addInput(InpAttnK, self.buildAttnInpKImpl(mctx_cur));
    }

    /// Ports `llm_graph_context`'s `build_attn` over a K-only cache
    /// (llama-graph.cpp:3616 @1579b0254): V is a view of the cached K, as
    /// wide as `v_cur`.
    fn buildAttnK(
        self: *const Builder,
        inp: *InpAttnK,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur: *mod.impl.llama_c.ggml_tensor,
        k_cur: *mod.impl.llama_c.ggml_tensor,
        v_cur: *mod.impl.llama_c.ggml_tensor,
        kq_b: ?*mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        v_mla: ?*mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;

        // Added together so they are not reordered, which reduces the
        // number of splits; k last, so RoPE can fuse into the cache write.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, q_cur);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, v_cur);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, k_cur);

        const mctx_cur = inp.mctx;

        // Store to the KV cache.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, mctx_cur.cpyK(ctx, k_cur, inp.getKIdxs(), il));

        const kq_mask = inp.self_attn_mask.raw;
        const kv_rows = inp.self_attn_mask.rows;

        const q = q_cur;
        const k = mctx_cur.getK(ctx, il);
        const v: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_view_4d(ctx, k, v_cur.ne[0], k.ne[1], k.ne[2], k.ne[3], k.nb[1], k.nb[2], k.nb[3], 0);

        var cur = self.buildAttnMha(q, k, v, kq_mask, kv_rows, kq_b, null, sinks, v_mla, 0, kq_scale, il);
        self.cb(cur, "kqv_out", il);

        if (wo) |w| cur = self.buildLoraMm(w, cur);

        if (wo_b) |b| cur = mod.impl.llama_c.ggml_add(ctx, cur, b);

        return cur;
    }

    /// Ports `llm_graph_context`'s `build_fused_top_k_mask`
    /// (llama-graph.cpp:3665 @1579b0254): `ggml_top_k_mask` with `top_k`
    /// viewed in the row layout of `kq_mask`.
    ///
    /// Parameters:
    /// - `kq_mask`: `[n_kv, n_tokens/n_stream, 1, n_stream]`.
    /// - `top_k`: `[n_top, n_tokens]`.
    pub fn buildFusedTopKMask(self: *const Builder, kq_mask: *mod.impl.llama_c.ggml_tensor, top_k_: *mod.impl.llama_c.ggml_tensor, il: c_int) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        const top_k: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_reshape_4d(ctx, top_k_, top_k_.ne[0], kq_mask.ne[1], kq_mask.ne[2], kq_mask.ne[3]);

        const cur: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_top_k_mask(ctx, kq_mask, top_k, null, null, null);
        self.res.addFusedNode(.{ .op = .top_k_mask, .tensor = cur, .il = il });

        return cur;
    }

    /// Ports `llm_graph_context`'s `build_top_k_mask` (llama-graph.cpp:3677
    /// @1579b0254): `kq_mask` with only the cells named by `top_k` left
    /// visible, for sparse attention.
    ///
    /// Parameters:
    /// - `kq_mask`: `[n_kv, n_tokens/n_stream, 1, n_stream]`.
    /// - `top_k`: `[n_top, n_tokens]`.
    pub fn buildTopKMask(self: *const Builder, kq_mask: *mod.impl.llama_c.ggml_tensor, top_k: *mod.impl.llama_c.ggml_tensor, il: c_int) *mod.impl.llama_c.ggml_tensor {
        if (self.cparams.fused_top_k_mask) {
            return self.buildFusedTopKMask(kq_mask, top_k, il);
        }

        const ctx = self.ctx0;
        // A new KQ mask, filled with -INFINITY.
        var kq_mask_all: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_fill(ctx, kq_mask, -std.math.inf(f32));

        // Reshaped into rows of size 1:
        // `[n_kv, n_batch, 1, n_stream]` -> `[1, n_kv, n_batch, n_stream]`.
        kq_mask_all = mod.impl.llama_c.ggml_view_4d(ctx, kq_mask_all, 1, kq_mask_all.ne[0], kq_mask_all.ne[1], kq_mask_all.ne[3], kq_mask_all.nb[0], kq_mask_all.nb[1], kq_mask_all.nb[2], 0);

        // The top-k indices reshaped:
        // `[n_top_k, n_batch, 1, n_stream]` -> `[n_top_k, n_batch, n_stream, 1]`.
        const top_k_3d: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_view_4d(ctx, top_k, top_k.ne[0], top_k.ne[1], top_k.ne[3], 1, top_k.nb[1], top_k.nb[2], @as(usize, @intCast(top_k.ne[3])) * top_k.nb[3], 0);

        // Zeros in rows of size 1, `[1, n_top_k, n_batch, n_stream]`: the
        // values that unmask the top-k elements.
        var zeros: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, 1, top_k_3d.ne[0], top_k_3d.ne[1], top_k_3d.ne[2]);
        zeros = mod.impl.llama_c.ggml_fill(ctx, zeros, 0.0);

        // Unmask the elements at the top-k indices:
        // `ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])`.
        var kq_mask_top_k: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_set_rows(ctx, kq_mask_all, zeros, top_k_3d);

        // Restore the KQ mask's shape:
        // `[1, n_kv, n_batch, n_stream]` -> `[n_kv, n_batch, 1, n_stream]`.
        kq_mask_top_k = mod.impl.llama_c.ggml_view_4d(ctx, kq_mask_top_k, kq_mask_top_k.ne[1], kq_mask_top_k.ne[2], 1, kq_mask_top_k.ne[3], kq_mask_top_k.nb[2], kq_mask_top_k.nb[3], kq_mask_top_k.nb[3], 0);

        // Combined with the original KQ mask.
        return mod.impl.llama_c.ggml_add(ctx, kq_mask_top_k, kq_mask);
    }

    /// Ports `llm_graph_context`'s `build_attn` over a DSA cache
    /// (llama-graph.cpp:3712 @1579b0254): the K-only attention of
    /// `build_attn` over `llm_graph_input_attn_k`, with the mask narrowed to
    /// the keys the lightning indexer chose.
    ///
    /// Parameters:
    /// - `k_cur`, `v_cur`: null for a layer that reads another layer's KV
    ///   cache; without `v_cur`, V is as wide as `v_mla`'s rows.
    /// - `top_k`: `[n_indexer_top_k, n_tokens]`, the chosen key positions.
    ///
    /// Return: the attention output, projected by `wo` when given.
    pub fn buildAttnDsa(
        self: *const Builder,
        inp: *InpAttnKDsa,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur: *mod.impl.llama_c.ggml_tensor,
        k_cur: ?*mod.impl.llama_c.ggml_tensor,
        v_cur: ?*mod.impl.llama_c.ggml_tensor,
        kq_b: ?*mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        v_mla: ?*mod.impl.llama_c.ggml_tensor,
        top_k: *mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;

        // Added together so they are not reordered, which reduces the
        // number of splits; k last, so RoPE can fuse into the cache write.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, q_cur);

        if (v_cur) |t| {
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, t);
        }

        if (k_cur) |t| {
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, t);
        }

        const mctx_cur = inp.mctx.getMla();

        // Store to the KV cache; k_cur is null for layers that reuse the KV
        // cache of another layer.
        if (k_cur) |t| {
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, mctx_cur.cpyK(ctx, t, inp.getKIdxsMla(), il));
        }

        // top_k indexes the cells, and the indexer mask of the same type is
        // built the same way: let's use it, so when no other layer reads the
        // MLA mask it is not allocated
        var kq_mask = inp.self_attn_mask_mla.raw.?;
        if (inp.self_attn_mask_lid.raw.?.type == kq_mask.type) {
            kq_mask = inp.self_attn_mask_lid.raw.?;
        }

        const kq_mask_top_k = self.buildTopKMask(kq_mask, top_k, il);

        const q = q_cur;
        const k = mctx_cur.getK(ctx, il);

        // MLA: V is a view of the first n_embd_v elements of K.
        const n_embd_v = if (v_cur) |t| t.ne[0] else v_mla.?.ne[0];
        const v: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_view_4d(ctx, k, n_embd_v, k.ne[1], k.ne[2], k.ne[3], k.nb[1], k.nb[2], k.nb[3], 0);

        var cur = self.buildAttnMha(q, k, v, kq_mask_top_k, null, kq_b, null, sinks, v_mla, top_k.ne[0], kq_scale, il);
        self.cb(cur, "kqv_out", il);

        if (wo) |w| cur = self.buildLoraMm(w, cur);

        if (wo_b) |b| cur = mod.impl.llama_c.ggml_add(ctx, cur, b);

        return cur;
    }

    /// Ports `build_attn_inp_k_dsa_impl` (llama-graph.cpp:4027 @1579b0254).
    fn buildAttnInpKDsaImpl(self: *const Builder, mctx_cur: *const mod.kv_cache_dsa.DsaContext) *InpAttnKDsa {
        const inp = std.heap.c_allocator.create(InpAttnKDsa) catch oom();
        inp.* = .{ .hparams = self.hparams, .cparams = self.cparams.*, .mctx = mctx_cur };

        {
            inp.self_k_idxs_mla = mctx_cur.getMla().buildInputKIdxs(self.ctx0, self.ubatch);

            inp.self_attn_mask_mla.raw = buildAttnInpKqMask(self.ctx0, mctx_cur.getMla(), self.ubatch, self.cparams, false);
        }

        {
            inp.self_k_idxs_lid = mctx_cur.getLid().buildInputKIdxs(self.ctx0, self.ubatch);

            inp.self_attn_mask_lid.raw = buildAttnInpKqMask(self.ctx0, mctx_cur.getLid(), self.ubatch, self.cparams, true);

            inp.self_k_rot_lid = mctx_cur.getLid().getKRot();
        }

        return inp;
    }

    /// Ports `llm_graph_context`'s `build_attn_inp_k_dsa` (llama-graph.cpp:4053 @1579b0254).
    pub fn buildAttnInpKDsa(self: *const Builder) *InpAttnKDsa {
        const mctx_cur = self.mctx.?.cast(mod.kv_cache_dsa.DsaContext);
        return self.res.addInput(InpAttnKDsa, self.buildAttnInpKDsaImpl(mctx_cur));
    }

    /// Ports `llm_graph_context`'s `build_attn_inp_k_dsa_iswa` (llama-graph.cpp:4061
    /// @1579b0254).
    pub fn buildAttnInpKDsaIswa(self: *const Builder) *InpAttnKDsaIswa {
        const mctx_cur = self.mctx.?.cast(mod.kv_cache_dsa_iswa.DsaIswaContext);

        const inp_dsa = self.buildAttnInpKDsaImpl(mctx_cur.getDsa());

        // `build_attn_inp_k_impl` rejects SWA caches, so the input is built
        // here directly.
        const inp_swa = std.heap.c_allocator.create(InpAttnK) catch oom();
        inp_swa.* = .{ .hparams = self.hparams, .cparams = self.cparams.*, .mctx = mctx_cur.getSwa() };

        inp_swa.self_k_idxs = mctx_cur.getSwa().buildInputKIdxs(self.ctx0, self.ubatch);

        inp_swa.self_attn_mask.raw = buildAttnInpKqMask(self.ctx0, mctx_cur.getSwa(), self.ubatch, self.cparams, false);

        const inp = std.heap.c_allocator.create(InpAttnKDsaIswa) catch oom();
        inp.* = .{ .inp_dsa = inp_dsa, .inp_swa = inp_swa, .mctx = mctx_cur };

        return self.res.addInput(InpAttnKDsaIswa, inp);
    }

    /// Ports `llm_graph_context`'s `build_inp_cross_embd` (llama-graph.cpp:3125
    /// @1579b0254): the encoder's output when there is one, else a tensor
    /// of its worst-case shape.
    pub fn buildInpCrossEmbd(self: *const Builder) *mod.impl.llama_c.ggml_tensor {
        const cross = self.cross.?;
        const inp = std.heap.c_allocator.create(InpCrossEmbd) catch oom();
        inp.* = .{ .cross = cross };

        // The C++'s TODO: the encoder's output tensor itself could be used
        // here once that is correct; for now only its shape is.
        const have = cross.v_embd.items.len != 0;
        const n_embd: i64 = if (have) cross.n_embd else self.hparams.nEmbdInp();
        const n_enc: i64 = if (have) cross.n_enc else self.hparams.n_ctx_train;

        const cur: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_2d(self.ctx0, mod.impl.llama_c.GGML_TYPE_F32, n_embd, n_enc);
        mod.impl.llama_c.ggml_set_input(cur);
        _ = mod.impl.llama_c.ggml_set_name(cur, "cross_embd");
        inp.cross_embd = cur;

        _ = self.res.addInput(InpCrossEmbd, inp);

        return cur;
    }

    /// Ports `llm_graph_context`'s `build_inp_pos_bucket_enc` (llama-graph.cpp:3150 @1579b0254).
    pub fn buildInpPosBucketEnc(self: *const Builder) *mod.impl.llama_c.ggml_tensor {
        const inp = std.heap.c_allocator.create(InpPosBucket) catch oom();
        inp.* = .{ .hparams = self.hparams };

        const cur: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_2d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, self.n_tokens, self.n_tokens);
        mod.impl.llama_c.ggml_set_input(cur);
        _ = mod.impl.llama_c.ggml_set_name(cur, "pos_bucket_enc");
        inp.pos_bucket = cur;

        _ = self.res.addInput(InpPosBucket, inp);

        return cur;
    }

    /// Ports `llm_graph_context`'s `build_inp_pos_bucket_dec` (llama-graph.cpp:3164 @1579b0254).
    pub fn buildInpPosBucketDec(self: *const Builder) *mod.impl.llama_c.ggml_tensor {
        const mctx_cur = self.mctx.?.cast(mod.kv_cache.KvCacheContext);

        const inp = std.heap.c_allocator.create(InpPosBucketKv) catch oom();
        inp.* = .{ .hparams = self.hparams, .mctx = mctx_cur };

        const n_kv: i64 = mctx_cur.getNKv();

        const cur: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_2d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, n_kv, self.n_tokens);
        mod.impl.llama_c.ggml_set_input(cur);
        _ = mod.impl.llama_c.ggml_set_name(cur, "pos_bucket_dec");
        inp.pos_bucket = cur;

        _ = self.res.addInput(InpPosBucketKv, inp);

        return cur;
    }

    /// Ports `llm_graph_context`'s `build_pos_bias` (llama-graph.cpp:3182
    /// @1579b0254): the learned bias of each relative-position bucket, as
    /// a `[n_kv, n_tokens, n_head]` attention bias.
    pub fn buildPosBias(self: *const Builder, pos_bucket: *mod.impl.llama_c.ggml_tensor, attn_rel_b: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        const pos_bucket_1d: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_reshape_1d(ctx, pos_bucket, pos_bucket.ne[0] * pos_bucket.ne[1]);
        self.cb(pos_bucket_1d, "pos_bucket_1d", -1);

        var pos_bias: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_rows(ctx, attn_rel_b, pos_bucket_1d);

        pos_bias = mod.impl.llama_c.ggml_reshape_3d(ctx, pos_bias, pos_bias.ne[0], pos_bucket.ne[0], pos_bucket.ne[1]);
        pos_bias = mod.impl.llama_c.ggml_permute(ctx, pos_bias, 2, 0, 1, 3);
        pos_bias = mod.impl.llama_c.ggml_cont(ctx, pos_bias);

        self.cb(pos_bias, "pos_bias", -1);

        return pos_bias;
    }

    /// Ports `llm_graph_context`'s `build_attn_inp_cross` (llama-graph.cpp:3970 @1579b0254).
    pub fn buildAttnInpCross(self: *const Builder) *InpAttnCross {
        const cross = self.cross.?;
        const inp = std.heap.c_allocator.create(InpAttnCross) catch oom();
        inp.* = .{ .cross = cross };

        const n_enc: i32 = if (cross.v_embd.items.len != 0) @intCast(cross.n_enc) else @intCast(self.hparams.n_ctx_train);

        // Flash attention needs an F16 mask.
        const type_mask: mod.impl.llama_c.enum_ggml_type = if (self.cparams.flash_attn) mod.impl.llama_c.GGML_TYPE_F16 else mod.impl.llama_c.GGML_TYPE_F32;

        inp.cross_attn_mask.raw = mod.impl.llama_c.ggml_new_tensor_4d(self.ctx0, type_mask, n_enc, self.n_tokens, 1, 1);
        mod.impl.llama_c.ggml_set_input(inp.cross_attn_mask.raw);

        return self.res.addInput(InpAttnCross, inp);
    }

    /// Ports `llm_graph_context`'s `build_attn` over the encoder's output
    /// (llama-graph.cpp:3984 @1579b0254): K and V come from the encoder,
    /// nothing is cached.
    fn buildAttnCross(
        self: *const Builder,
        inp: *InpAttnCross,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur: *mod.impl.llama_c.ggml_tensor,
        k_cur: *mod.impl.llama_c.ggml_tensor,
        v_cur: *mod.impl.llama_c.ggml_tensor,
        kq_b: ?*mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        v_mla: ?*mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        // Added together so they are not reordered, which reduces the
        // number of splits.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, q_cur);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, k_cur);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, v_cur);

        const kq_mask = inp.cross_attn_mask.raw;
        const kv_rows = inp.cross_attn_mask.rows;

        const q = q_cur;
        const k = k_cur;
        const v = v_cur;

        var cur = self.buildAttnMha(q, k, v, kq_mask, kv_rows, kq_b, null, sinks, v_mla, 0, kq_scale, il);
        self.cb(cur, "kqv_out", il);

        if (wo) |w| cur = self.buildLoraMm(w, cur);

        if (wo_b) |b| cur = mod.impl.llama_c.ggml_add(self.ctx0, cur, b);

        return cur;
    }

    /// Ports `llm_graph_context`'s `build_attn_inp_kv_iswa` (llama-graph.cpp:4108
    /// @1579b0254).
    pub fn buildAttnInpKvIswa(self: *const Builder) *InpAttnKvIswa {
        const mctx_cur = self.mctx.?.cast(mod.kv_cache_iswa.IswaContext);
        return self.res.addInput(InpAttnKvIswa, self.buildAttnInpKvIswaImpl(mctx_cur));
    }

    /// The body of `build_attn_inp_kv_iswa`.
    fn buildAttnInpKvIswaImpl(self: *const Builder, mctx_cur: *const mod.kv_cache_iswa.IswaContext) *InpAttnKvIswa {
        const inp = std.heap.c_allocator.create(InpAttnKvIswa) catch oom();
        inp.* = .{ .hparams = self.hparams, .cparams = self.cparams.*, .mctx = mctx_cur };

        {
            const base = mctx_cur.getBase();
            inp.self_k_idxs = base.buildInputKIdxs(self.ctx0, self.ubatch);
            inp.self_v_idxs = base.buildInputVIdxs(self.ctx0, self.ubatch);

            inp.self_attn_mask = buildAttnInpAttnMask(self.ctx0, base, self.ubatch, self.cparams);
        }

        {
            mod.impl.assert(@as(mod.hparams.SwaType, @fromBackingInt(@intCast(self.hparams.swa_type))) != .none, "llama-graph.cpp", 4121, "hparams.swa_type != LLAMA_SWA_TYPE_NONE && \"Use llama_kv_cache for non-SWA\"");

            const swa = mctx_cur.getSwa();
            inp.self_k_idxs_swa = swa.buildInputKIdxs(self.ctx0, self.ubatch);
            inp.self_v_idxs_swa = swa.buildInputVIdxs(self.ctx0, self.ubatch);

            inp.self_attn_mask_swa = buildAttnInpAttnMask(self.ctx0, swa, self.ubatch, self.cparams);
        }

        inp.self_k_rot = mctx_cur.getBase().getKRot();
        inp.self_v_rot = mctx_cur.getBase().getVRot();

        inp.self_k_rot_swa = mctx_cur.getSwa().getKRot();
        inp.self_v_rot_swa = mctx_cur.getSwa().getVRot();

        return inp;
    }

    /// Ports `llm_graph_context`'s `build_attn` over an iSWA cache
    /// (llama-graph.cpp:3883 @1579b0254): the layer's side of the window
    /// picks the half, and its mask.
    fn buildAttnKvIswa(
        self: *const Builder,
        inp: *InpAttnKvIswa,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur: *mod.impl.llama_c.ggml_tensor,
        k_cur: ?*mod.impl.llama_c.ggml_tensor,
        v_cur: ?*mod.impl.llama_c.ggml_tensor,
        kq_b: ?*mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        v_mla: ?*mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        const is_swa = self.hparams.isSwa(@intCast(il));

        const kq_mask = if (is_swa) inp.self_attn_mask_swa.raw else inp.self_attn_mask.raw;
        const kv_rows = if (is_swa) inp.self_attn_mask_swa.rows else inp.self_attn_mask.rows;

        return self.buildAttnIswaImpl(inp, wo, wo_b, q_cur, k_cur, v_cur, kq_mask, kv_rows, sinks, v_mla, kq_scale, il, kq_b, null);
    }

    /// Ports `build_attn_iswa_impl` (llama-graph.cpp:3779 @1579b0254): the
    /// iSWA `build_attn` with the KQ mask and `kv_rows` given by the
    /// caller, which has to keep them in sync. `k_cur` and `v_cur` are null
    /// for a layer that reads another layer's cells and stores nothing.
    /// Training attends the ubatch's own K and V, a whole sequence, and
    /// stores them only for the layers later ones read
    /// (`n_layer_kv_from_start`). `bias` and `bias_idxs` are
    /// `buildAttnMhaScaled`'s.
    fn buildAttnIswaImpl(
        self: *const Builder,
        inp: *InpAttnKvIswa,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur_: *mod.impl.llama_c.ggml_tensor,
        k_cur_: ?*mod.impl.llama_c.ggml_tensor,
        v_cur_: ?*mod.impl.llama_c.ggml_tensor,
        kq_mask: ?*mod.impl.llama_c.ggml_tensor,
        kv_rows: ?*mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        v_mla: ?*mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
        bias: ?*mod.impl.llama_c.ggml_tensor,
        bias_idxs: ?*mod.impl.llama_c.ggml_tensor,
    ) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        const is_swa = self.hparams.isSwa(@intCast(il));
        var q_cur = q_cur_;
        var k_cur = k_cur_;
        var v_cur = v_cur_;

        const ilu: usize = @intCast(il);
        const k_rot = if (is_swa) inp.self_k_rot_swa[ilu] else inp.self_k_rot[ilu];
        const v_rot = if (is_swa) inp.self_v_rot_swa[ilu] else inp.self_v_rot[ilu];

        if (k_rot) |r| {
            q_cur = mulMatHadamard(ctx, q_cur, r);
            if (k_cur) |k| k_cur = mulMatHadamard(ctx, k, r);
        }
        if (v_rot) |r| {
            if (v_cur) |v| v_cur = mulMatHadamard(ctx, v, r);
        }

        const mctx_iswa = inp.mctx;
        const mctx_cur = if (is_swa) mctx_iswa.getSwa() else mctx_iswa.getBase();

        buildAttnScaleKvInputs(ctx, mctx_cur, &k_cur, &v_cur, il);

        // Added together so they are not reordered, which reduces the
        // number of splits.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, q_cur);
        if (k_cur) |k| mod.impl.llama_c.ggml_build_forward_expand(self.gf, k);
        if (v_cur) |v| mod.impl.llama_c.ggml_build_forward_expand(self.gf, v);

        // The whole sequence fits the batch in training.
        const use_kv_cur = self.cparams.training and k_cur != null and v_cur != null;
        if (use_kv_cur) {
            mod.impl.assert(mctx_cur.getNKv() == self.n_tokens, "llama-graph.cpp", 3838, "mctx_cur->get_n_kv() == gctx.n_tokens");
        }

        const store_kv = !use_kv_cur or self.hparams.n_layer_kv_from_start >= 0;

        // Store to the KV cache, where there is anything to store.
        if (store_kv) {
            if (k_cur) |k| {
                const k_idxs = if (is_swa) inp.getKIdxsSwa() else inp.getKIdxs();
                mod.impl.llama_c.ggml_build_forward_expand(self.gf, mctx_cur.cpyK(ctx, k, k_idxs, il));
            }
        }
        if (store_kv) {
            if (v_cur) |v| {
                const v_idxs = if (is_swa) inp.getVIdxsSwa() else inp.getVIdxs();
                mod.impl.llama_c.ggml_build_forward_expand(self.gf, mctx_cur.cpyV(ctx, v, v_idxs, il));
            }
        }

        const q = q_cur;
        const k = if (use_kv_cur) k_cur.? else mctx_cur.getK(ctx, il);
        const v = if (use_kv_cur) v_cur.? else mctx_cur.getV(ctx, il);

        var cur = self.buildAttnMhaScaled(q, k, v, kq_mask, kv_rows, bias, bias_idxs, sinks, v_mla, 0, kq_scale, il, mctx_cur.getKScale(il), mctx_cur.getVScale(il));
        self.cb(cur, "kqv_out", il);

        if (v_rot) |r| cur = mulMatHadamard(ctx, cur, r);

        if (wo) |w| cur = self.buildLoraMm(w, cur);

        if (wo_b) |b| cur = mod.impl.llama_c.ggml_add(ctx, cur, b);

        return cur;
    }

    /// Ports `llm_graph_context`'s `build_attn_inp_k_iswa` (llama-graph.cpp:4138
    /// @1579b0254).
    pub fn buildAttnInpKIswa(self: *const Builder) *InpAttnKIswa {
        const mctx_cur = self.mctx.?.cast(mod.kv_cache_iswa.IswaContext);

        const inp = std.heap.c_allocator.create(InpAttnKIswa) catch oom();
        inp.* = .{ .hparams = self.hparams, .cparams = self.cparams.*, .mctx = mctx_cur };

        {
            const base = mctx_cur.getBase();
            inp.self_k_idxs = base.buildInputKIdxs(self.ctx0, self.ubatch);

            inp.self_attn_mask.raw = buildAttnInpKqMask(self.ctx0, base, self.ubatch, self.cparams, false);
        }

        {
            mod.impl.assert(@as(mod.hparams.SwaType, @fromBackingInt(@intCast(self.hparams.swa_type))) != .none, "llama-graph.cpp", 4150, "hparams.swa_type != LLAMA_SWA_TYPE_NONE && \"Use llama_kv_cache for non-SWA\"");

            const swa = mctx_cur.getSwa();
            inp.self_k_idxs_swa = swa.buildInputKIdxs(self.ctx0, self.ubatch);

            inp.self_attn_mask_swa.raw = buildAttnInpKqMask(self.ctx0, swa, self.ubatch, self.cparams, false);
        }

        inp.self_k_rot = mctx_cur.getBase().getKRot();

        inp.self_k_rot_swa = mctx_cur.getSwa().getKRot();

        return self.res.addInput(InpAttnKIswa, inp);
    }

    /// Ports `llm_graph_context`'s `build_attn` over a K-only iSWA cache
    /// (llama-graph.cpp:3903 @1579b0254): the cached K serves as V, viewed
    /// at `v_cur`'s width. `k_cur` is null for a layer that stores nothing.
    fn buildAttnKIswa(
        self: *const Builder,
        inp: *InpAttnKIswa,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur_: *mod.impl.llama_c.ggml_tensor,
        k_cur_: ?*mod.impl.llama_c.ggml_tensor,
        v_cur: *mod.impl.llama_c.ggml_tensor,
        kq_b: ?*mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        v_mla: ?*mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        const ctx = self.ctx0;
        const is_swa = self.hparams.isSwa(@intCast(il));
        var q_cur = q_cur_;
        var k_cur = k_cur_;

        const ilu: usize = @intCast(il);
        const k_rot = if (is_swa) inp.self_k_rot_swa[ilu] else inp.self_k_rot[ilu];

        if (k_rot) |r| {
            q_cur = mulMatHadamard(ctx, q_cur, r);
            if (k_cur) |k| k_cur = mulMatHadamard(ctx, k, r);
        }

        // Added together so they are not reordered, which reduces the
        // number of splits.
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, q_cur);
        if (k_cur) |k| mod.impl.llama_c.ggml_build_forward_expand(self.gf, k);

        const mctx_iswa = inp.mctx;
        const mctx_cur = if (is_swa) mctx_iswa.getSwa() else mctx_iswa.getBase();

        // Store to the KV cache, where there is anything to store.
        if (k_cur) |k| {
            const k_idxs = if (is_swa) inp.getKIdxsSwa() else inp.getKIdxs();
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, mctx_cur.cpyK(ctx, k, k_idxs, il));
        }

        const kq_mask = if (is_swa) inp.self_attn_mask_swa.raw else inp.self_attn_mask.raw;
        const kv_rows = if (is_swa) inp.self_attn_mask_swa.rows else inp.self_attn_mask.rows;

        // MLA-style attention: the cached K is used as V.
        const q = q_cur;
        const k = mctx_cur.getK(ctx, il);
        const v: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_view_4d(ctx, k, v_cur.ne[0], k.ne[1], k.ne[2], k.ne[3], k.nb[1], k.nb[2], k.nb[3], 0);

        var cur = self.buildAttnMha(q, k, v, kq_mask, kv_rows, kq_b, null, sinks, v_mla, 0, kq_scale, il);
        self.cb(cur, "kqv_out", il);

        if (k_rot) |r| cur = mulMatHadamard(ctx, cur, r);

        if (wo) |w| cur = self.buildLoraMm(w, cur);

        if (wo_b) |b| cur = mod.impl.llama_c.ggml_add(ctx, cur, b);

        return cur;
    }

    /// Ports `llm_graph_context`'s `build_inp_dsv4` (llama-graph.cpp:4164
    /// @1579b0254): the raw cache's indices, mask and rotation, then each
    /// compressor's plan as inputs.
    pub fn buildInpDsv4(self: *const Builder) *InpDsv4 {
        const mctx_cur = self.mctx.?.cast(mod.kv_cache_dsv4.Dsv4Context);
        const raw_ctx = mctx_cur.getRaw();

        const inp_raw = std.heap.c_allocator.create(InpDsv4Raw) catch oom();
        inp_raw.* = .{ .cparams = self.cparams.*, .mctx = raw_ctx };

        const n_stream = mctx_cur.getCsaPlanFor(self.ubatch).n_stream;

        mod.impl.assert(@as(mod.hparams.SwaType, @fromBackingInt(@intCast(self.hparams.swa_type))) != .none, "llama-graph.cpp", 4172, "hparams.swa_type != LLAMA_SWA_TYPE_NONE && \"DSV4 expects SWA raw cache\"");

        inp_raw.self_k_idxs = raw_ctx.buildInputKIdxs(self.ctx0, self.ubatch);
        inp_raw.self_attn_mask.raw = dsv4BuildRawKqMask(self.ctx0, raw_ctx, self.ubatch, self.cparams, n_stream);

        inp_raw.self_k_rot = raw_ctx.getKRot();
        const inp = std.heap.c_allocator.create(InpDsv4) catch oom();
        inp.* = .{ .inp_raw = inp_raw, .cparams = self.cparams.*, .mctx = mctx_cur, .debug = inputDebug() };

        dsv4BuildCompInputs(self.ctx0, &inp.inp_csa, mctx_cur.getCsaPlanFor(self.ubatch), "csa", self.cparams, n_stream);
        dsv4BuildCompInputs(self.ctx0, &inp.inp_hca, mctx_cur.getHcaPlanFor(self.ubatch), "hca", self.cparams, n_stream);
        dsv4BuildCompInputs(self.ctx0, &inp.inp_lid, mctx_cur.getLidPlanFor(self.ubatch), "lid", self.cparams, n_stream);
        inp.inp_csa.k_rot = mctx_cur.getCsa().getKRot();
        inp.inp_hca.k_rot = mctx_cur.getHca().getKRot();
        inp.inp_lid.k_rot = mctx_cur.getLid().getKRot();

        return self.res.addInput(InpDsv4, inp);
    }

    // -------------------------------------------------------------------------
    // Recurrent

    /// Ports `llm_graph_context`'s `build_rs` over explicit state indices
    /// (llama-graph.cpp:4190 @1579b0254).
    pub fn buildRsRaw(
        self: *const Builder,
        s: *mod.impl.llama_c.ggml_tensor,
        state_copy: *mod.impl.llama_c.ggml_tensor,
        state_copy_main: *mod.impl.llama_c.ggml_tensor,
        state_size: i32,
        n_seqs: i32,
        n_rs: u32,
        rs_head: u32,
        rs_size: u32,
        rs_zero: i32,
        get_state_rows: ?GetRowsFn,
        in_place: bool,
        from_cache: bool,
    ) *mod.impl.llama_c.ggml_tensor {
        _ = rs_size;
        const ctx = self.ctx0;
        const states = mod.impl.llama_c.ggml_reshape_2d(ctx, s, state_size, s.ne[1]);

        // Clear one state, which is then copied to the others cleared; a
        // no-op when the view is zero-sized.
        const has_zero: i64 = @intFromBool(rs_zero >= 0);
        const state_zero = mod.impl.llama_c.ggml_view_1d(ctx, states, state_size * has_zero, @as(usize, @intCast(@as(i64, rs_zero) * has_zero)) * states.*.nb[1]);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, mod.impl.llama_c.ggml_fill_inplace(ctx, state_zero, 0.0));

        // Copy states, the destinations all between rs_head and rs_head +
        // n_rs: one gather of states j0..n_rs (the C++'s `i0`; the
        // ubatch's, then the extra ones), sized by n_rs so the reserve
        // covers every split. {state_size, rs_size} -> {state_size, n_rs - j0}
        const j0: i64 = @as(i64, n_rs) - state_copy.ne[0];

        const states_all = mod.impl.llama_c.ggml_get_rows(ctx, states, state_copy);

        var output_states: *mod.impl.llama_c.ggml_tensor = undefined;
        if (get_state_rows) |g| {
            output_states = g.call(ctx, states, state_copy_main);
        } else if (!from_cache) {
            // rollback snapshots: the states are never in place, so the
            // readers read the gathered states directly
            output_states = mod.impl.llama_c.ggml_view_2d(ctx, states_all, state_size, n_seqs, states_all.*.nb[1], 0);
        } else {
            // move the gathered states into their cells, the readers then
            // read them from the cache; when the states are already in place
            // the gather and the move have no rows, so the graph only changes
            // in size
            const n_move: i64 = if (in_place) 0 else n_seqs;
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, mod.impl.llama_c.ggml_cpy(
                ctx,
                mod.impl.llama_c.ggml_view_2d(ctx, states_all, state_size, n_move, states_all.*.nb[1], 0),
                mod.impl.llama_c.ggml_view_2d(ctx, states, state_size, n_move, states.*.nb[1], @as(usize, rs_head) * states.*.nb[1]),
            ));
            // view of the cache: all readers must run after the move and
            // before the new states are stored over it
            output_states = mod.impl.llama_c.ggml_view_2d(ctx, states, state_size, n_seqs, states.*.nb[1], @as(usize, rs_head) * states.*.nb[1]);
        }
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, output_states);

        // Copy the extra states, which will not change further (between
        // n_seqs and n_rs).
        const states_extra = mod.impl.llama_c.ggml_view_2d(ctx, states_all, state_size, @as(i64, n_rs) - n_seqs, states_all.*.nb[1], @as(usize, @bitCast(@as(i64, n_seqs) - j0)) *% states_all.*.nb[1]);
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, mod.impl.llama_c.ggml_cpy(ctx, states_extra, mod.impl.llama_c.ggml_view_2d(ctx, s, state_size, @as(i64, n_rs) - n_seqs, s.nb[1], (@as(usize, rs_head) + @as(usize, @intCast(n_seqs))) * s.nb[1])));

        return output_states;
    }

    /// Ports `build_rs_inp_impl` (llama-graph.cpp:4248 @1579b0254): with
    /// `rs_replay`, also the replay inputs, the conv window as wide as the
    /// widest conv of the model -- the delta-net conv, or the PLE n-gram
    /// conv (qwen4exp).
    fn buildRsInpImpl(self: *const Builder, mctx_cur: *const mod.memory_recurrent.RecurrentContext) *InpRs {
        const hparams = self.hparams;
        const cparams = self.cparams;
        const inp = std.heap.c_allocator.create(InpRs) catch oom();
        inp.* = .{ .mctx = mctx_cur };
        const n_rs: i64 = mctx_cur.getNRs();
        const n_seqs: i64 = self.ubatch.n_seqs;
        inp.s_copy = mod.impl.llama_c.ggml_new_tensor_1d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, n_rs);
        mod.impl.llama_c.ggml_set_input(inp.s_copy);
        _ = mod.impl.llama_c.ggml_set_name(inp.s_copy, "rs_s_copy");
        inp.s_copy_main = mod.impl.llama_c.ggml_view_1d(self.ctx0, inp.s_copy, n_seqs, 0);
        inp.s_copy_tail = mod.impl.llama_c.ggml_view_1d(self.ctx0, inp.s_copy, n_rs - 1, inp.s_copy.?.nb[0]);
        inp.head = mctx_cur.getHead();
        inp.rs_z = mctx_cur.getRsZ();

        inp.rs_in_place = mctx_cur.getRsInPlace();
        inp.s_copy_rows = mod.impl.llama_c.ggml_view_1d(self.ctx0, inp.s_copy, if (inp.rs_in_place) 0 else n_rs, 0);

        inp.has_rep = mctx_cur.getRsReplay();
        if (inp.has_rep) {
            // the widest conv window of the model: the delta-net conv, or the
            // PLE n-gram conv (qwen4exp)
            const n_conv_r: i64 = hparams.ssm_d_conv -% 1;
            const n_conv_p: i64 = if (hparams.pleConvState() > 0) @as(i64, hparams.ple_conv_kernel -% 1) * hparams.ple_ngram_size else 0;

            inp.n_conv = @max(n_conv_r, n_conv_p);
            inp.n_pend = cparams.n_rs_seq +% 1;

            const rep_cols: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_2d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, inp.n_conv, n_seqs);
            inp.rep_cols = rep_cols;
            mod.impl.llama_c.ggml_set_input(rep_cols);
            _ = mod.impl.llama_c.ggml_set_name(rep_cols, "rs_rep_cols");

            // the `win` lambda: the first n columns of rep_cols
            const Win = struct {
                fn f(ctx: *mod.impl.llama_c.ggml_context, cols: *mod.impl.llama_c.ggml_tensor, n_conv: i64, n_s: i64, n: i64) *mod.impl.llama_c.ggml_tensor {
                    return if (n == n_conv) cols else mod.impl.llama_c.ggml_view_2d(ctx, cols, n, n_s, cols.nb[1], 0);
                }
            };

            inp.rep_cols_r = Win.f(self.ctx0, rep_cols, inp.n_conv, n_seqs, n_conv_r);
            inp.rep_cols_p = if (n_conv_p > 0) Win.f(self.ctx0, rep_cols, inp.n_conv, n_seqs, n_conv_p) else null;

            inp.rep_n = mod.impl.llama_c.ggml_new_tensor_1d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, n_seqs);
            mod.impl.llama_c.ggml_set_input(inp.rep_n);
            _ = mod.impl.llama_c.ggml_set_name(inp.rep_n, "rs_rep_n");
        }

        return inp;
    }

    /// Ports `llm_graph_context`'s `build_rs_inp` (llama-graph.cpp:4301 @1579b0254).
    pub fn buildRsInp(self: *const Builder) *InpRs {
        const mctx_cur = self.mctx.?.cast(mod.memory_recurrent.RecurrentContext);
        return self.res.addInput(InpRs, self.buildRsInpImpl(mctx_cur));
    }

    /// `build_rs` over an input with `gathered` at its default, false.
    pub fn buildRs(self: *const Builder, inp: *const InpRs, s: *mod.impl.llama_c.ggml_tensor, state_size: i32, n_seqs: i32, get_state_rows: ?GetRowsFn) *mod.impl.llama_c.ggml_tensor {
        return self.buildRsGathered(inp, s, state_size, n_seqs, get_state_rows, false);
    }

    /// Ports `llm_graph_context`'s `build_rs` over an input (llama-graph.cpp:4309
    /// @1579b0254). A custom getter reads the ubatch's states straight from
    /// the cache, so the gather skips the first state: it still holds the
    /// `n_rs - n_seqs` extra states, and copies none for a one-sequence
    /// ubatch. Otherwise the states are moved into their cells and read
    /// from the cache, unless `gathered` (always read a copy) or the context
    /// keeps rollback snapshots.
    ///
    /// The returned states can be a view of the cache, so callers must
    /// expand every reader of them before the store into `s`, and call it
    /// once per state tensor per graph.
    pub fn buildRsGathered(self: *const Builder, inp: *const InpRs, s: *mod.impl.llama_c.ggml_tensor, state_size: i32, n_seqs: i32, get_state_rows: ?GetRowsFn, gathered: bool) *mod.impl.llama_c.ggml_tensor {
        const kv_state = inp.mctx;

        const in_place = inp.rs_in_place and get_state_rows == null and !gathered;

        // the snapshot mode is fixed per context, so the graph shape is
        // stable
        const from_cache = !gathered and !kv_state.getRsSnapshots();
        // the states are read from the cache, the gather is F32
        mod.impl.assert(get_state_rows != null or !from_cache or s.type == mod.impl.llama_c.GGML_TYPE_F32, "llama-graph.cpp", 4322, "get_state_rows || !from_cache || s->type == GGML_TYPE_F32");

        const state_copy = if (get_state_rows != null) inp.s_copy_tail.? else if (from_cache) inp.s_copy_rows.? else inp.s_copy.?;
        return self.buildRsRaw(s, state_copy, inp.s_copy_main.?, state_size, n_seqs, kv_state.getNRs(), kv_state.getHead(), kv_state.getSize(), kv_state.getRsZ(), get_state_rows, in_place, from_cache);
    }

    /// Ports `llm_graph_context`'s `build_conv_state_store` (llama-graph.cpp:4333
    /// @1579b0254): store the conv history of the ubatch cells, the last
    /// `n_cols` columns of `conv_x` `{n_cols + n_seq_tokens, channels,
    /// n_seqs}`, at byte offset `offs` of each row of `s`, and with
    /// `n_rs_seq > 0` once per rollback slot of this ubatch.
    pub fn buildConvStateStore(self: *const Builder, inp: *const InpRs, s: *mod.impl.llama_c.ggml_tensor, conv_x: *mod.impl.llama_c.ggml_tensor, n_cols: i64, offs: usize) void {
        const ctx = self.ctx0;
        const mctx_cur = inp.mctx;

        const n = conv_x.ne[0] - n_cols; // n_seq_tokens
        const channels = conv_x.ne[1];
        const n_seqs = conv_x.ne[2];

        const row_size: usize = s.nb[1];
        const cell_offs: usize = @as(usize, mctx_cur.getHead()) * row_size + offs;

        if (self.cparams.n_rs_seq == 0) {
            const last = mod.impl.llama_c.ggml_view_3d(ctx, conv_x, n_cols, channels, n_seqs, conv_x.nb[1], conv_x.nb[2], mod.impl.llama_c.ggml_row_size(conv_x.type, n));

            const cell = mod.impl.llama_c.ggml_view_2d(ctx, s, n_cols * channels, n_seqs, row_size, cell_offs);

            mod.impl.llama_c.ggml_build_forward_expand(self.gf, mod.impl.llama_c.ggml_cpy(ctx, last, cell));
            return;
        }

        // [TAG_RECURRENT_ROLLBACK_SPLITS]
        // this logic assumes that the last (n_rs_seq + 1) tokens of a
        // sequence in a batch are inside the same ubatch, which
        // `split_equal()` guarantees via its n_keep_tail argument; a
        // rollback of k tokens reads slot k, and the memory allows k < n
        // only (see rs_max), so slots from n on are left unwritten
        const K: i64 = @as(i64, self.cparams.n_rs_seq) + 1;
        const Kw: i64 = @min(n, K);

        // each conv layer builds its own slot order {K-1, ..., 0}, on the
        // device of the layer, and takes its tail {Kw-1, ..., 0}; the size
        // K never depends on the ubatch, so the reserved graph covers them all
        var s_slot_rev = mod.impl.llama_c.ggml_arange(ctx, 0.0, @floatFromInt(K), 1.0);
        s_slot_rev = mod.impl.llama_c.ggml_scale_bias(ctx, s_slot_rev, -1.0, @floatFromInt(K - 1));
        s_slot_rev = mod.impl.llama_c.ggml_cast(ctx, s_slot_rev, mod.impl.llama_c.GGML_TYPE_I32);
        self.cb(s_slot_rev, "s_slot_rev", -1);

        const slot_order = mod.impl.llama_c.ggml_view_1d(ctx, s_slot_rev, Kw, mod.impl.llama_c.ggml_row_size(mod.impl.llama_c.GGML_TYPE_I32, K - Kw));

        // window w starts at column n - (Kw - 1) + w (ascending time) and is
        // rollback slot Kw - 1 - w; consecutive windows start one element
        // apart, so they overlap
        const windows = mod.impl.llama_c.ggml_view_4d(ctx, conv_x, n_cols, Kw, channels, n_seqs, mod.impl.llama_c.ggml_element_size(conv_x), conv_x.nb[1], conv_x.nb[2], mod.impl.llama_c.ggml_row_size(conv_x.type, n - (Kw - 1)));

        // [n_cols, slot, channel, seq] view of the cells of this ubatch
        const slots = mod.impl.llama_c.ggml_view_4d(ctx, s, n_cols, K, channels, n_seqs, @as(usize, mctx_cur.getSize()) * row_size, mod.impl.llama_c.ggml_row_size(s.type, n_cols), row_size, cell_offs);

        mod.impl.llama_c.ggml_build_forward_expand(self.gf, mod.impl.llama_c.ggml_set_rows(ctx, slots, windows, slot_order));
    }

    /// Ports `llm_graph_context`'s `build_rwkv_token_shift_load`
    /// (llama-graph.cpp:4394 @1579b0254): each sequence's token-shift
    /// state, `{n_embd, token_shift_count, n_seqs}`.
    pub fn buildRwkvTokenShiftLoad(self: *const Builder, inp: *const InpRs, ubatch: *const mod.batch.Ubatch, il: c_int) *mod.impl.llama_c.ggml_tensor {
        const mctx_cur = self.mctx.?.cast(mod.memory_recurrent.RecurrentContext);
        const token_shift_count: i64 = self.hparams.token_shift_count;
        const n_seqs: i64 = ubatch.n_seqs;

        const token_shift_all = mctx_cur.getRL(il);

        var token_shift = self.buildRs(inp, token_shift_all, @intCast(self.hparams.nEmbdR()), @intCast(n_seqs), null);

        token_shift = mod.impl.llama_c.ggml_reshape_3d(self.ctx0, token_shift, self.hparams.n_embd, token_shift_count, n_seqs);

        return token_shift;
    }

    /// Ports `llm_graph_context`'s `build_rwkv_token_shift_store`
    /// (llama-graph.cpp:4415 @1579b0254): the copy of the new token-shift
    /// state into the sequences' cells, for the caller to expand.
    pub fn buildRwkvTokenShiftStore(self: *const Builder, token_shift: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch, il: c_int) *mod.impl.llama_c.ggml_tensor {
        const mctx_cur = self.mctx.?.cast(mod.memory_recurrent.RecurrentContext);
        const token_shift_count: i64 = self.hparams.token_shift_count;
        const n_embd: i64 = self.hparams.n_embd;
        const n_seqs: i64 = ubatch.n_seqs;
        const kv_head: usize = mctx_cur.getHead();
        const r_l = mctx_cur.getRL(il);
        const n_embd_r: usize = self.hparams.nEmbdR();

        return mod.impl.llama_c.ggml_cpy(
            self.ctx0,
            mod.impl.llama_c.ggml_view_1d(self.ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
            mod.impl.llama_c.ggml_view_1d(self.ctx0, r_l, @as(i64, @intCast(n_embd_r)) * n_seqs, n_embd_r * kv_head * mod.impl.llama_c.ggml_element_size(r_l)),
        );
    }

    /// Ports `llm_graph_context`'s `build_inp_mem_hybrid` (llama-graph.cpp:4435 @1579b0254).
    pub fn buildInpMemHybrid(self: *const Builder) *InpMemHybrid {
        const mctx_cur = self.mctx.?.cast(mod.memory_hybrid.HybridContext);
        const inp_rs = self.buildRsInpImpl(mctx_cur.getRecr());
        const inp_attn = self.buildAttnInpKvImpl(mctx_cur.getAttn());
        const inp = std.heap.c_allocator.create(InpMemHybrid) catch oom();
        inp.* = .{ .inp_attn = inp_attn, .inp_rs = inp_rs, .cparams = self.cparams.*, .mctx = mctx_cur };
        return self.res.addInput(InpMemHybrid, inp);
    }

    /// Ports `llm_graph_context`'s `build_inp_mem_hybrid_iswa`
    /// (llama-graph.cpp:4457 @1579b0254): the recurrent input, and both
    /// halves' indices, masks (over kv_rows when they are used) and
    /// rotations for the attention.
    pub fn buildInpMemHybridIswa(self: *const Builder) *InpMemHybridIswa {
        const mctx_cur = self.mctx.?.cast(mod.memory_hybrid_iswa.HybridIswaContext);

        const inp_rs = self.buildRsInpImpl(mctx_cur.getRecr());

        // The iSWA attention input.
        const attn_ctx = mctx_cur.getAttn();

        const inp_attn = std.heap.c_allocator.create(InpAttnKvIswa) catch oom();
        inp_attn.* = .{ .hparams = self.hparams, .cparams = self.cparams.*, .mctx = attn_ctx };

        {
            const base = attn_ctx.getBase();
            inp_attn.self_k_idxs = base.buildInputKIdxs(self.ctx0, self.ubatch);
            inp_attn.self_v_idxs = base.buildInputVIdxs(self.ctx0, self.ubatch);

            inp_attn.self_attn_mask = buildAttnInpAttnMask(self.ctx0, base, self.ubatch, self.cparams);
        }

        {
            const swa = attn_ctx.getSwa();
            inp_attn.self_k_idxs_swa = swa.buildInputKIdxs(self.ctx0, self.ubatch);
            inp_attn.self_v_idxs_swa = swa.buildInputVIdxs(self.ctx0, self.ubatch);

            inp_attn.self_attn_mask_swa = buildAttnInpAttnMask(self.ctx0, swa, self.ubatch, self.cparams);
        }

        inp_attn.self_k_rot = attn_ctx.getBase().getKRot();
        inp_attn.self_v_rot = attn_ctx.getBase().getVRot();

        inp_attn.self_k_rot_swa = attn_ctx.getSwa().getKRot();
        inp_attn.self_v_rot_swa = attn_ctx.getSwa().getVRot();

        const inp = std.heap.c_allocator.create(InpMemHybridIswa) catch oom();
        inp.* = .{ .inp_attn = inp_attn, .inp_rs = inp_rs, .cparams = self.cparams.*, .mctx = mctx_cur };
        return self.res.addInput(InpMemHybridIswa, inp);
    }

    /// Ports `llm_graph_context`'s `build_inp_mem_hybrid_iswa_rel`
    /// (llama-graph.cpp:4492 @1579b0254): `buildInpMemHybridIswa`'s inputs
    /// with dense masks -- the bias is gathered by the distance to each cell
    /// of the K/V view -- and the distances of both halves.
    ///
    /// Parameters:
    /// - `extent`, `extent_swa`: the distance the bias tables of the full
    ///   and the SWA layers stop at.
    ///
    /// Return: the input, owned by the graph.
    pub fn buildInpMemHybridIswaRel(self: *const Builder, extent: u32, extent_swa: u32) *InpMemHybridIswaRel {
        const mctx_cur = self.mctx.?.cast(mod.memory_hybrid_iswa.HybridIswaContext);

        const inp_rs = self.buildRsInpImpl(mctx_cur.getRecr());

        const attn_ctx = mctx_cur.getAttn();

        const inp_attn = std.heap.c_allocator.create(InpAttnKvIswa) catch oom();
        inp_attn.* = .{ .hparams = self.hparams, .cparams = self.cparams.*, .mctx = attn_ctx };

        // dense masks: the bias is gathered by the distance to each cell of
        // the K/V view
        {
            const base = attn_ctx.getBase();
            inp_attn.self_k_idxs = base.buildInputKIdxs(self.ctx0, self.ubatch);
            inp_attn.self_v_idxs = base.buildInputVIdxs(self.ctx0, self.ubatch);

            inp_attn.self_attn_mask.raw = buildAttnInpKqMask(self.ctx0, base, self.ubatch, self.cparams, false);
        }

        {
            const swa = attn_ctx.getSwa();
            inp_attn.self_k_idxs_swa = swa.buildInputKIdxs(self.ctx0, self.ubatch);
            inp_attn.self_v_idxs_swa = swa.buildInputVIdxs(self.ctx0, self.ubatch);

            inp_attn.self_attn_mask_swa.raw = buildAttnInpKqMask(self.ctx0, swa, self.ubatch, self.cparams, false);
        }

        inp_attn.self_k_rot = attn_ctx.getBase().getKRot();
        inp_attn.self_v_rot = attn_ctx.getBase().getVRot();

        inp_attn.self_k_rot_swa = attn_ctx.getSwa().getKRot();
        inp_attn.self_v_rot_swa = attn_ctx.getSwa().getVRot();

        const inp = std.heap.c_allocator.create(InpMemHybridIswaRel) catch oom();
        inp.* = .{ .inp_attn = inp_attn, .inp_rs = inp_rs, .extent = extent, .extent_swa = extent_swa, .cparams = self.cparams.*, .mctx = mctx_cur };

        const rel_pos: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_2d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, attn_ctx.getBase().getNKv(), self.ubatch.n_tokens);
        inp.self_rel_pos = rel_pos;
        mod.impl.llama_c.ggml_set_input(rel_pos);
        _ = mod.impl.llama_c.ggml_set_name(rel_pos, "attn_inp_rel_pos");

        const rel_pos_swa: *mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_new_tensor_2d(self.ctx0, mod.impl.llama_c.GGML_TYPE_I32, attn_ctx.getSwa().getNKv(), self.ubatch.n_tokens);
        inp.self_rel_pos_swa = rel_pos_swa;
        mod.impl.llama_c.ggml_set_input(rel_pos_swa);
        _ = mod.impl.llama_c.ggml_set_name(rel_pos_swa, "attn_inp_rel_pos_swa");

        return self.res.addInput(InpMemHybridIswaRel, inp);
    }

    /// Ports `llm_graph_context`'s `build_attn` over a hybrid iSWA memory
    /// with a relative-position bias (llama-graph.cpp:4537 @1579b0254): the
    /// iSWA attention of the layer's half, with the per-head bias of
    /// `bias` indexed by the distances of its input.
    ///
    /// Parameters:
    /// - `q_cur`: `[n_embd_head_q, n_head_q, n_tokens]`.
    /// - `k_cur`, `v_cur`: `[n_embd_head, n_head_kv, n_tokens]`, or null for
    ///   a layer that stores nothing.
    /// - `bias`: `[n_bins, n_head_q, n_tokens]`.
    /// - `sinks`: `[n_head_q]`, or null.
    ///
    /// Return: the attention output, projected by `wo` when given.
    pub fn buildAttnIswaRel(
        self: *const Builder,
        inp: *InpMemHybridIswaRel,
        wo: ?*mod.impl.llama_c.ggml_tensor,
        wo_b: ?*mod.impl.llama_c.ggml_tensor,
        q_cur: *mod.impl.llama_c.ggml_tensor,
        k_cur: ?*mod.impl.llama_c.ggml_tensor,
        v_cur: ?*mod.impl.llama_c.ggml_tensor,
        bias: *mod.impl.llama_c.ggml_tensor,
        sinks: ?*mod.impl.llama_c.ggml_tensor,
        kq_scale: f32,
        il: c_int,
    ) *mod.impl.llama_c.ggml_tensor {
        const is_swa = self.hparams.isSwa(@intCast(il));

        const inp_attn = inp.getAttn();

        const attn_mask = if (is_swa) &inp_attn.self_attn_mask_swa else &inp_attn.self_attn_mask;

        mod.impl.assert(attn_mask.rows == null, "llama-graph.cpp", 4554, "attn_mask.rows == nullptr");
        const bias_idxs = if (is_swa) inp.self_rel_pos_swa else inp.self_rel_pos;

        return self.buildAttnIswaImpl(inp_attn, wo, wo_b, q_cur, k_cur, v_cur, attn_mask.raw, null, sinks, null, kq_scale, il, bias, bias_idxs);
    }

    /// Ports `llm_graph_context`'s `build_inp_mem_hybrid_k` (llama-graph.cpp:4446 @1579b0254).
    pub fn buildInpMemHybridK(self: *const Builder) *InpMemHybridK {
        const mctx_cur = self.mctx.?.cast(mod.memory_hybrid.HybridContext);
        const inp_rs = self.buildRsInpImpl(mctx_cur.getRecr());
        const inp_attn = self.buildAttnInpKImpl(mctx_cur.getAttn());
        const inp = std.heap.c_allocator.create(InpMemHybridK) catch oom();
        inp.* = .{ .inp_attn = inp_attn, .inp_rs = inp_rs, .cparams = self.cparams.*, .mctx = mctx_cur };
        return self.res.addInput(InpMemHybridK, inp);
    }

    // -------------------------------------------------------------------------
    // Pooling, sampling, dense output

    /// Ports `llm_graph_context`'s `build_dense_out` (llama-graph.cpp:4561 @1579b0254).
    pub fn buildDenseOut(self: *const Builder, dense_2: ?*mod.impl.llama_c.ggml_tensor, dense_2_b: ?*mod.impl.llama_c.ggml_tensor, dense_3: ?*mod.impl.llama_c.ggml_tensor) void {
        if (!self.cparams.embeddings or !(dense_2 != null or dense_2_b != null or dense_3 != null)) return;
        var cur = if (self.res.t_embd_pooled) |t| t else self.res.t_embd;
        mod.impl.assert(cur != null, "llama-graph.cpp", 4569, "cur != nullptr && \"missing t_embd_pooled/t_embd\"");

        const is_span = cur == self.res.t_embd_span;

        if (dense_2) |d| cur = self.buildLoraMm(d, cur.?);
        if (dense_2_b) |b| cur = mod.impl.llama_c.ggml_add(self.ctx0, cur, b);
        if (dense_3) |d| cur = self.buildLoraMm(d, cur.?);
        self.cb(cur.?, "result_embd_pooled", -1);
        self.res.t_embd_pooled = cur;
        if (is_span) {
            self.res.t_embd_span = cur;
        }
        mod.impl.llama_c.ggml_build_forward_expand(self.gf, cur);
    }

    /// Ports `llm_graph_context`'s `build_pooling` (llama-graph.cpp:4591 @1579b0254).
    pub fn buildPooling(self: *const Builder, cls: ?*mod.impl.llama_c.ggml_tensor, cls_b: ?*mod.impl.llama_c.ggml_tensor, cls_out: ?*mod.impl.llama_c.ggml_tensor, cls_out_b: ?*mod.impl.llama_c.ggml_tensor, cls_norm: ?*mod.impl.llama_c.ggml_tensor) void {
        if (!self.cparams.embeddings) {
            // a graph without logits still computes t_embd, so that it is never empty
            if (self.res.t_logits == null and self.res.t_embd != null) {
                mod.impl.llama_c.ggml_build_forward_expand(self.gf, self.res.t_embd);
            }
            return;
        }
        const ctx = self.ctx0;
        const inp = self.res.t_embd;
        mod.impl.assert(inp != null, "llama-graph.cpp", 4619, "inp != nullptr && \"missing result_norm/result_embd tensor\"");

        var cur: *mod.impl.llama_c.ggml_tensor = undefined;
        switch (self.pooling_type) {
            mod.impl.llama_c.LLAMA_POOLING_TYPE_NONE => cur = inp.?,
            mod.impl.llama_c.LLAMA_POOLING_TYPE_MEAN => {
                const inp_mean = self.buildInpMean();
                cur = mod.impl.llama_c.ggml_mul_mat(ctx, mod.impl.llama_c.ggml_cont(ctx, mod.impl.llama_c.ggml_transpose(ctx, inp)), inp_mean);
            },
            mod.impl.llama_c.LLAMA_POOLING_TYPE_CLS, mod.impl.llama_c.LLAMA_POOLING_TYPE_LAST => {
                const inp_cls = self.buildInpCls();
                cur = mod.impl.llama_c.ggml_get_rows(ctx, inp, inp_cls);
            },
            mod.impl.llama_c.LLAMA_POOLING_TYPE_RANK => {
                // ModernBERT with classifier_pooling = "mean" pools by the mean
                // first, then applies the prediction head and classifier.
                if (self.hparams.pooling_type_cls == mod.impl.llama_c.LLAMA_POOLING_TYPE_MEAN) {
                    const inp_mean = self.buildInpMean();
                    cur = mod.impl.llama_c.ggml_mul_mat(ctx, mod.impl.llama_c.ggml_cont(ctx, mod.impl.llama_c.ggml_transpose(ctx, inp)), inp_mean);
                } else {
                    const inp_cls = self.buildInpCls();
                    cur = mod.impl.llama_c.ggml_get_rows(ctx, inp, inp_cls);
                }
                // The classification head.
                if (cls) |w| {
                    cur = self.buildLoraMm(w, cur);
                    if (cls_b) |b| cur = mod.impl.llama_c.ggml_add(ctx, cur, b);
                    cur = mod.impl.llama_c.ggml_unary(ctx, cur, @intCast(self.hparams.act_cls));
                    if (cls_norm) |n| cur = self.buildNorm(cur, n, null, .norm, -1);
                }
                // A single-layer classification head, where there is one.
                if (cls_out) |w| {
                    cur = self.buildLoraMm(w, cur);
                    if (cls_out_b) |b| cur = mod.impl.llama_c.ggml_add(ctx, cur, b);
                }
                // The Qwen3 reranker's softmax.
                if (self.model.arch == .qwen3 or self.model.arch == .qwen3vl) cur = mod.impl.llama_c.ggml_soft_max(ctx, cur);
            },
            else => mod.impl.abort("llama-graph.cpp", 4683, "unknown pooling type"),
        }

        self.cb(cur, "result_embd_pooled", -1);
        self.res.t_embd_pooled = cur;

        // a model with its own head has set it already
        if (self.res.t_embd_span == null) {
            var spans = poolingSpans(self.cparams, self.ubatch);
            defer spans.deinit(std.heap.c_allocator);
            if (spans.items.len != 0) {
                self.res.t_embd_span = cur;
            }
        }

        mod.impl.llama_c.ggml_build_forward_expand(self.gf, cur);
    }

    /// Ports `llm_graph_context`'s `build_logits` (llama-graph.cpp:4698
    /// @1579b0254): the LM head, which the architectures declare as
    /// `t_logits` without expanding it, is computed only when expanded here;
    /// a pooled embeddings context skips it.
    pub fn buildLogits(self: *const Builder) void {
        // a pooled embeddings context outputs one vector per sequence, so its graph skips the LM head
        if (self.cparams.embeddings and self.pooling_type != mod.impl.llama_c.LLAMA_POOLING_TYPE_NONE) {
            self.res.t_logits = null;
        }

        if (self.res.t_logits) |t| {
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, t);
        }
    }

    /// Ports `llm_graph_context`'s `build_layer_inp_dev` (llama-graph.cpp:4710
    /// @1579b0254): write the enabled layer inputs into `layer_inp_dev` at
    /// their batch rows, in ascending layer id order:
    /// `[layer_0 | layer_1 | ...]`.
    pub fn buildLayerInpDev(self: *const Builder) void {
        const dev = self.layer_inp_dev orelse return;
        if (!self.cparams.embeddings_layer_inp_dev) {
            return;
        }

        const ctx = self.ctx0;

        const inp = std.heap.c_allocator.create(InpBatchIdxs) catch oom();
        inp.* = .{};

        inp.idxs = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I64, self.n_tokens);
        mod.impl.llama_c.ggml_set_input(inp.idxs);

        var col: i64 = 0;
        for (self.cparams.embeddings_layer_inp, 0..) |enabled, il| {
            if (!enabled) {
                continue;
            }

            const src = self.res.t_layer_inp[il];
            mod.impl.assert(src != null, "llama-graph.cpp", 4728, "src != nullptr && \"layer input tensor is null\"");
            mod.impl.assert(src.?.ne[0] == self.n_embd, "llama-graph.cpp", 4729, "src->ne[0] == n_embd");

            const dst = mod.impl.llama_c.ggml_view_2d(ctx, dev, self.n_embd, dev.ne[1], dev.nb[1], @as(usize, @intCast(col * self.n_embd)) * mod.impl.llama_c.ggml_element_size(dev));
            mod.impl.llama_c.ggml_build_forward_expand(self.gf, mod.impl.llama_c.ggml_set_rows(ctx, dst, mod.impl.llama_c.ggml_reshape_2d(ctx, src, self.n_embd, self.n_tokens), inp.idxs));
            col += 1;
        }
        mod.impl.assert(col * self.n_embd == dev.ne[0], "llama-graph.cpp", 4735, "col*n_embd == layer_inp_dev->ne[0]");

        _ = self.res.addInput(InpBatchIdxs, inp);
    }

    /// Ports `llm_graph_context`'s `build_h_nextn_dev` (llama-graph.cpp:4740
    /// @1579b0254): write the unmasked `h_nextn` rows into `h_nextn_dev` at
    /// their batch rows.
    pub fn buildHNextnDev(self: *const Builder) void {
        const dev = self.h_nextn_dev orelse return;
        const src = self.res.t_h_nextn orelse return;

        const ctx = self.ctx0;

        // the device buffer is only enabled for the unmasked extraction,
        // which has a row per batch token
        mod.impl.assert(src.ne[0] == dev.ne[0] and mod.impl.llama_c.ggml_nrows(src) == self.n_tokens, "llama-graph.cpp", 4747, "src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens");

        const inp = std.heap.c_allocator.create(InpBatchIdxs) catch oom();
        inp.* = .{};

        inp.idxs = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I64, self.n_tokens);
        mod.impl.llama_c.ggml_set_input(inp.idxs);

        mod.impl.llama_c.ggml_build_forward_expand(self.gf, mod.impl.llama_c.ggml_set_rows(ctx, dev, mod.impl.llama_c.ggml_reshape_2d(ctx, src, src.ne[0], self.n_tokens), inp.idxs));

        _ = self.res.addInput(InpBatchIdxs, inp);
    }

    /// Ports `llm_graph_context`'s `build_sampling` (llama-graph.cpp:4759
    /// @1579b0254): the backend samplers' graph. Every sampler builds
    /// `n_outputs_max_per_seq` chains, as the reserve does, so the graph keeps
    /// its topology whatever rows the ubatch outputs: a chain without a row
    /// works on the first row and is not selected.
    pub fn buildSampling(self: *const Builder) void {
        if (self.samplers.items.items.len == 0 or self.res.t_logits == null) return;
        const ctx = self.ctx0;

        var outs: [2]*mod.impl.llama_c.ggml_tensor = undefined;
        outs[0] = self.res.t_logits.?;

        const inp_sampling = std.heap.c_allocator.create(InpSampling) catch oom();
        inp_sampling.* = .{ .samplers = self.samplers.clone() };
        _ = self.res.addInput(InpSampling, inp_sampling);

        // `std::map<llama_seq_id, std::vector<uint32_t>>`: each sequence's
        // output rows, by sequence.
        var rows_of: std.ArrayList(struct { seq_id: i32, rows: std.ArrayList(u32) }) = .empty;
        defer {
            for (rows_of.items) |*r| r.rows.deinit(std.heap.c_allocator);
            rows_of.deinit(std.heap.c_allocator);
        }
        var n_rows: u32 = 0;
        for (0..self.ubatch.n_tokens) |i| {
            if (self.ubatch.output[i] == 0) continue;
            const seq_id = self.ubatch.seq_id[i][0];
            var pos: usize = 0;
            while (pos < rows_of.items.len and rows_of.items[pos].seq_id < seq_id) pos += 1;
            if (pos == rows_of.items.len or rows_of.items[pos].seq_id != seq_id) {
                rows_of.insert(std.heap.c_allocator, pos, .{ .seq_id = seq_id, .rows = .empty }) catch oom();
            }
            rows_of.items[pos].rows.append(std.heap.c_allocator, n_rows) catch oom();
            n_rows += 1;
        }

        self.res.t_sampled.appendNTimes(std.heap.c_allocator, null, n_rows) catch oom();
        self.res.t_sampled_probs.appendNTimes(std.heap.c_allocator, null, n_rows) catch oom();
        self.res.t_sampled_logits.appendNTimes(std.heap.c_allocator, null, n_rows) catch oom();
        self.res.t_candidates.appendNTimes(std.heap.c_allocator, null, n_rows) catch oom();

        mod.impl.assert(self.res.t_logits != null, "llama-graph.cpp", 4784, "res->t_logits != nullptr && \"missing t_logits tensor\"");

        // the padding row gives the chains without a row of the ubatch a
        // valid input, even with no output at all
        const logits_t = mod.impl.llama_c.ggml_pad(ctx, self.res.t_logits, 0, 1, 0, 0);

        for (self.samplers.items.items) |e| {
            if (e.sampler.*.iface.*.backend_reset) |f| f(e.sampler);
        }

        for (self.samplers.items.items) |e| {
            var rows: []const u32 = &.{};
            for (rows_of.items) |r| {
                if (r.seq_id == e.seq_id) rows = r.rows.items;
            }

            for (0..self.cparams.n_outputs_max_per_seq) |i| {
                const active = i < rows.len;
                const row: u32 = if (active) rows[i] else 0;
                const i_out: c_int = if (active) 1 else 0;

                const logits_seq = mod.impl.llama_c.ggml_view_1d(ctx, logits_t, logits_t.*.ne[0], @as(usize, row) * logits_t.*.nb[1]);
                _ = mod.impl.llama_c.ggml_format_name(logits_seq, "logits_seq_%d_%u", e.seq_id, @as(c_uint, @intCast(i)));

                var data: mod.impl.llama_c.struct_llama_sampler_data = .{ .logits = logits_seq, .probs = null, .sampled = null, .candidates = null };
                std.debug.assert(e.sampler.*.iface.*.backend_apply != null);
                e.sampler.*.iface.*.backend_apply.?(e.sampler, ctx, self.gf, &data);

                if (data.sampled != null) self.res.t_sampling_all.append(std.heap.c_allocator, data.sampled) catch oom();
                if (data.probs != null) self.res.t_sampling_all.append(std.heap.c_allocator, data.probs) catch oom();
                if (data.logits != null) self.res.t_sampling_all.append(std.heap.c_allocator, data.logits) catch oom();
                if (data.candidates != null) self.res.t_sampling_all.append(std.heap.c_allocator, data.candidates) catch oom();

                if (data.sampled != null) {
                    if (active) self.res.t_sampled.items[row] = data.sampled;
                    outs[1] = data.sampled;
                    _ = mod.impl.llama_c.ggml_build_forward_select(self.gf, @ptrCast(&outs), outs.len, i_out);
                }
                if (data.probs != null) {
                    if (active) self.res.t_sampled_probs.items[row] = data.probs;
                    outs[1] = data.probs;
                    _ = mod.impl.llama_c.ggml_build_forward_select(self.gf, @ptrCast(&outs), outs.len, i_out);
                }
                if (data.logits != null) {
                    if (active) self.res.t_sampled_logits.items[row] = data.logits;
                    outs[1] = data.logits;
                    _ = mod.impl.llama_c.ggml_build_forward_select(self.gf, @ptrCast(&outs), outs.len, i_out);
                }
                if (data.candidates != null) {
                    if (active) self.res.t_candidates.items[row] = data.candidates;
                    outs[1] = data.candidates;
                    _ = mod.impl.llama_c.ggml_build_forward_select(self.gf, @ptrCast(&outs), outs.len, i_out);
                }
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Cross);
    std.testing.refAllDecls(Input);
    std.testing.refAllDecls(InpEmbd);
    std.testing.refAllDecls(InpEmbdH);
    std.testing.refAllDecls(InpPos);
    std.testing.refAllDecls(InpAttnTemp);
    std.testing.refAllDecls(InpOutIds);
    std.testing.refAllDecls(InpMoeIds);
    std.testing.refAllDecls(InpMean);
    std.testing.refAllDecls(InpCls);
    std.testing.refAllDecls(InpRs);
    std.testing.refAllDecls(InpAttnKv);
    std.testing.refAllDecls(InpMemHybrid);
    std.testing.refAllDecls(InpMemHybridK);
    std.testing.refAllDecls(InpMemHybridIswa);
    std.testing.refAllDecls(InpMemHybridIswaRel);
    std.testing.refAllDecls(InpSampling);
    std.testing.refAllDecls(SamplerMap);
    std.testing.refAllDecls(Callback);
    std.testing.refAllDecls(Params);
    std.testing.refAllDecls(FusedNode);
    std.testing.refAllDecls(Result);
    std.testing.refAllDecls(Qkv);
    std.testing.refAllDecls(Builder);
}
