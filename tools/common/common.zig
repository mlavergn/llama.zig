//! `common_init` and the token helpers of `common/common.cpp`.
//!
//! # Provenance
//!
//! Ports `common_init`, `common_tokenize`, `common_token_to_piece`,
//! `common_batch`, the typed decision models and the rest of what the tools
//! reach from `llama.cpp/common/common.cpp` and `llama.cpp/common/common.h`,
//! and `common_log_get_verbosity` and `common_log_default_callback` from
//! `common/log.cpp` (v1.1.1, `1579b0254`). Each declaration names what it
//! ports and the line it began at.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const builtin = @import("builtin");
const llama = @import("llama");

extern fn SetConsoleOutputCP(cp: c_uint) callconv(.winapi) c_int;
extern fn SetConsoleCP(cp: c_uint) callconv(.winapi) c_int;

/// Ports `common_log_get_verbosity` (common/log.cpp:548 @1579b0254), which
/// `log.h` exports: the `common_log` verbosity a ggml log level maps to.
pub fn logGetVerbosity(level: llama.impl.llama_c.ggml_log_level) c_int {
    return switch (level) {
        llama.impl.llama_c.GGML_LOG_LEVEL_DEBUG => mod.log.level_debug,
        llama.impl.llama_c.GGML_LOG_LEVEL_INFO => mod.log.level_trace,
        llama.impl.llama_c.GGML_LOG_LEVEL_WARN => mod.log.level_warn,
        llama.impl.llama_c.GGML_LOG_LEVEL_ERROR => mod.log.level_error,
        llama.impl.llama_c.GGML_LOG_LEVEL_CONT => mod.log.level_trace,
        else => mod.log.level_output,
    };
}

/// Ports `common_log_default_callback` (common/log.cpp:561 @1579b0254): libllama's
/// messages through `common_log`, at `common_log_get_verbosity`'s level.
pub fn defaultLogCallback(level: llama.impl.llama_c.ggml_log_level, text: [*c]const u8, _: ?*anyopaque) callconv(.c) void {
    if (logGetVerbosity(level) <= mod.log.verbosity_thold) mod.log.add(@fromBackingInt(@intCast(level)), "%s", .{text});
}

/// Ports `common_init` (common/common.cpp:406 @1579b0254).
pub fn init() void {
    if (comptime builtin.os.tag == .windows) {
        _ = SetConsoleOutputCP(65001);
        _ = SetConsoleCP(65001);
    }

    mod.log.setPrefix(true);
    mod.log.setTimestamps(true);

    llama.api.impl.llama_log_set(defaultLogCallback, null);
}

/// Ports `common_tokenize` (common/common.cpp:1873 @1579b0254).
///
/// Return: the tokens, the allocator's.
pub fn tokenize(a: std.mem.Allocator, vocab: ?*const llama.impl.llama_c.llama_vocab, text: []const u8, add_special: bool, parse_special: bool) ![]llama.impl.llama_c.llama_token {
    // upper limit for the number of tokens
    var n_tokens: c_int = @intCast(text.len + 2 * @as(usize, @intFromBool(add_special)));
    var result = try a.alloc(llama.impl.llama_c.llama_token, @intCast(n_tokens));
    n_tokens = llama.api.vocab.llama_tokenize(vocab, text.ptr, @intCast(text.len), result.ptr, @intCast(result.len), add_special, parse_special);
    if (n_tokens == std.math.minInt(i32)) {
        return mod.arg.throwStr("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
    }
    if (n_tokens < 0) {
        result = try a.realloc(result, @intCast(-n_tokens));
        const check = llama.api.vocab.llama_tokenize(vocab, text.ptr, @intCast(text.len), result.ptr, @intCast(result.len), add_special, parse_special);
        std.debug.assert(check == -n_tokens);
        return result;
    }
    return result[0..@intCast(n_tokens)];
}

/// Ports `common_token_to_piece` (common/common.cpp:1901 @1579b0254): the first
/// try fits libc++'s short-string buffer, 22 bytes.
pub fn tokenToPiece(a: std.mem.Allocator, vocab: ?*const llama.impl.llama_c.llama_vocab, token: llama.impl.llama_c.llama_token, special: bool) ![:0]u8 {
    var piece = try a.alloc(u8, 22 + 1);
    const n_chars = llama.api.vocab.llama_token_to_piece(vocab, token, piece.ptr, 22, 0, special);
    if (n_chars < 0) {
        piece = try a.realloc(piece, @intCast(-n_chars + 1));
        const check = llama.api.vocab.llama_token_to_piece(vocab, token, piece.ptr, -n_chars, 0, special);
        std.debug.assert(check == -n_chars);
        piece[@intCast(-n_chars)] = 0;
        return piece[0..@intCast(-n_chars) :0];
    }
    piece[@intCast(n_chars)] = 0;
    return piece[0..@intCast(n_chars) :0];
}

/// Ports `common_detokenize` (common/common.cpp:1923 @1579b0254): the first try
/// fits libc++'s short-string buffer, 22 bytes, or the token count.
///
/// Return: the text, the allocator's.
pub fn detokenize(a: std.mem.Allocator, vocab: ?*const llama.impl.llama_c.llama_vocab, tokens: []const llama.impl.llama_c.llama_token, special: bool) ![]u8 {
    var text = try a.alloc(u8, @max(22, tokens.len));
    var n_chars = llama.api.vocab.llama_detokenize(vocab, tokens.ptr, @intCast(tokens.len), text.ptr, @intCast(text.len), false, special);
    if (n_chars < 0) {
        text = try a.realloc(text, @intCast(-n_chars));
        n_chars = llama.api.vocab.llama_detokenize(vocab, tokens.ptr, @intCast(tokens.len), text.ptr, @intCast(text.len), false, special);
        // whitespace trimming is performed after per-token detokenization
        if (n_chars > @as(i32, @intCast(text.len))) _ = llama.impl.llama_c.ggml_abort("common.cpp", 1930, "GGML_ASSERT(%s) failed", "n_chars <= (int32_t)text.size()");
    }
    return text[0..@intCast(n_chars)];
}

/// Ports `common_model_params_to_llama` (common/common.cpp:1693 @1579b0254).
pub fn modelParamsToLlama(p: *mod.params.Params) llama.impl.llama_c.llama_model_params {
    var mparams = llama.api.model.llama_model_default_params();

    if (p.devices.items.len != 0) mparams.devices = p.devices.items.ptr;

    mparams.n_gpu_layers = p.n_gpu_layers;
    mparams.main_gpu = p.main_gpu;
    mparams.split_mode = p.split_mode;
    mparams.load_mode = p.load_mode;
    mparams.lazy_mode = p.lazy_mode;
    mparams.tensor_split = &p.tensor_split;
    mparams.check_tensors = p.check_tensors;
    mparams.use_extra_bufts = !p.no_extra_bufts;
    mparams.no_host = p.no_host;

    if (p.kv_overrides.items.len == 0) {
        mparams.kv_overrides = null;
    } else {
        std.debug.assert(p.kv_overrides.items[p.kv_overrides.items.len - 1].key[0] == 0);
        mparams.kv_overrides = p.kv_overrides.items.ptr;
    }

    if (p.tensor_buft_overrides.items.len == 0) {
        mparams.tensor_buft_overrides = null;
    } else {
        std.debug.assert(p.tensor_buft_overrides.items[p.tensor_buft_overrides.items.len - 1].pattern == null);
        mparams.tensor_buft_overrides = p.tensor_buft_overrides.items.ptr;
    }

    mparams.progress_callback = p.load_progress_callback;
    mparams.progress_callback_user_data = p.load_progress_callback_user_data;
    mparams.no_alloc = p.no_alloc;
    mparams.load_mtp = p.load_mtp or for (p.speculative.types.items) |t| {
        if (t == .draft_mtp) break true;
    } else false;

    return mparams;
}

/// `get_paths` (common/common.h:319 @1579b0254) of `model`, each path
/// NUL-terminated for the C API.
///
/// Return: owned by `a`.
pub fn modelPaths(a: std.mem.Allocator, model: *const mod.params.Model) ![]const [*:0]const u8 {
    const paths = try model.getPaths(a);
    const out = try a.alloc([*:0]const u8, paths.len);
    for (paths, 0..) |path, i| out[i] = (try a.dupeSentinel(u8, path, 0)).ptr;
    return out;
}

/// Ports `common_model_load` (common/common.cpp:1732 @1579b0254): one file
/// through `llama_model_load_from_file`, several through
/// `llama_model_load_from_splits`.
pub fn modelLoad(paths: []const [*:0]const u8, mparams: llama.impl.llama_c.llama_model_params) ?*llama.impl.llama_c.llama_model {
    if (paths.len == 1) return llama.api.llama.llama_model_load_from_file(paths[0], mparams);
    return llama.api.llama.llama_model_load_from_splits(@ptrCast(@constCast(paths.ptr)), paths.len, mparams);
}

/// Ports `common_context_params_to_llama` (common/common.cpp:1745 @1579b0254).
pub fn contextParamsToLlama(p: *const mod.params.Params) llama.impl.llama_c.llama_context_params {
    var cparams = llama.api.context.llama_context_default_params();

    cparams.n_ctx = @bitCast(p.n_ctx);
    cparams.n_seq_max = @bitCast(p.n_parallel);
    cparams.n_rs_seq = p.speculative.needNRsSeq();
    cparams.n_outputs_max = @intCast(@max(p.n_outputs_max, 0));
    cparams.n_outputs_max_per_seq = @intCast(@max(p.n_outputs_max_per_seq, 0));
    cparams.n_batch = @bitCast(p.n_batch);
    cparams.n_ubatch = @bitCast(p.n_ubatch);
    cparams.n_threads = p.cpuparams.n_threads;
    cparams.n_threads_batch = if (p.cpuparams_batch.n_threads == -1) p.cpuparams.n_threads else p.cpuparams_batch.n_threads;
    cparams.embeddings = p.embedding;
    cparams.rope_scaling_type = p.rope_scaling_type;
    cparams.rope_freq_base = p.rope_freq_base;
    cparams.rope_freq_scale = p.rope_freq_scale;
    cparams.yarn_ext_factor = p.yarn_ext_factor;
    cparams.yarn_attn_factor = p.yarn_attn_factor;
    cparams.yarn_beta_fast = p.yarn_beta_fast;
    cparams.yarn_beta_slow = p.yarn_beta_slow;
    cparams.yarn_orig_ctx = @bitCast(p.yarn_orig_ctx);
    cparams.pooling_type = p.pooling_type;
    cparams.attention_type = p.attention_type;
    cparams.flash_attn_type = p.flash_attn_type;
    cparams.cb_eval = p.cb_eval;
    cparams.cb_eval_user_data = p.cb_eval_user_data;
    cparams.offload_kqv = !p.no_kv_offload;
    cparams.no_perf = p.no_perf;
    cparams.op_offload = !p.no_op_offload;
    cparams.swa_full = p.swa_full;
    cparams.kv_unified = p.kv_unified;

    cparams.type_k = p.cache_type_k;
    cparams.type_v = p.cache_type_v;

    cparams.moe_cache_size = p.moe_cache_size;
    cparams.moe_cache_cpu_share = p.moe_cache_cpu_share;

    return cparams;
}

/// Ports `common_batch` (common/common.h:1117 @1579b0254): a wrapper around
/// `llama_batch_ext` holding its entries, which may exceed `n_batch`; render
/// them with `get` or `getSubBatch`, and decode them in chunks.
pub const Batch = struct {
    /// Ports `token` (common/common.h:1118 @1579b0254), a member of
    /// `common_batch`.
    pub const Token = struct {
        id: llama.impl.llama_c.llama_token,
        pos: [llama.impl.llama_c.GGML_MROPE_SECTIONS]llama.impl.llama_c.llama_pos, // only pos[0] is used for text tokens
        seq_id: llama.impl.llama_c.llama_seq_id, // the first sequence id, see addSeq()
        output: bool,
        embd: llama.impl.llama_c.llama_embd, // non-owning view of the data passed to addEmbd()/setEmbd(), data == null if none
        state: llama.impl.llama_c.llama_embd = .{ .data = null, .n_rows = 0, .n_embd = 0 }, // non-owning view of the data passed to setEmbdState(), data == null if none
        seq_ids_extra: std.ArrayList(llama.impl.llama_c.llama_seq_id) = .empty, // see addSeq()
        span: i32 = 0, // see llama_batch_ext_set_pool_span()
        span_type: i32 = 0, // see llama_batch_ext_set_pool_span_type()
        attn_scope: i32 = 0, // see llama_batch_ext_set_attn_scope()
        embd_row: i32 = -1, // see addEmbdRow(), -1 if none
        state_row: i32 = -1, // see setEmbdStateRow(), -1 if none
    };

    a: std.mem.Allocator,
    tokens: std.ArrayList(Token) = .empty, // mirror of the entries, tokens[i] describes batch index i
    batch: ?*llama.impl.llama_c.llama_batch_ext = null,

    n_pos: i32 = 1, // positions per embedding entry, GGML_MROPE_SECTIONS for MROPE/IMROPE

    /// A batch with no context, which `getSubBatch` refuses: upstream's
    /// default constructor.
    pub fn initEmpty(a: std.mem.Allocator) Batch {
        return .{ .a = a };
    }

    /// Ports `common_batch` (common/common.cpp:2209 @1579b0254), the
    /// constructor over a context.
    pub fn init(a: std.mem.Allocator, ctx: ?*llama.impl.llama_c.llama_context) Batch {
        const rope_type = llama.api.model.llama_model_rope_type(llama.api.context.llama_get_model(ctx));
        return .{
            .a = a,
            .batch = llama.api.batch.llama_batch_ext_init(ctx),
            .n_pos = if (rope_type == llama.impl.llama_c.LLAMA_ROPE_TYPE_MROPE or rope_type == llama.impl.llama_c.LLAMA_ROPE_TYPE_IMROPE) llama.impl.llama_c.GGML_MROPE_SECTIONS else 1,
        };
    }

    /// `llama_batch_ext_ptr`'s deleter and the vectors' destructors.
    pub fn deinit(self: *Batch) void {
        self.clear();
        self.tokens.deinit(self.a);
        if (self.batch) |b| llama.api.batch.llama_batch_ext_free(b);
        self.batch = null;
    }

    pub fn get(self: *Batch) ?*llama.impl.llama_c.llama_batch_ext {
        return self.getSubBatch(0, self.size());
    }

    /// content type of the batch, all entries carry the same combination
    pub fn hasToken(self: *const Batch) bool {
        return self.tokens.items.len != 0 and self.tokens.items[0].id != llama.impl.llama_c.LLAMA_TOKEN_NULL;
    }
    pub fn hasEmbd(self: *const Batch) bool {
        return self.tokens.items.len != 0 and self.tokens.items[0].embd.data != null;
    }

    pub fn size(self: *const Batch) i32 {
        return @intCast(self.tokens.items.len);
    }

    /// Ports `clear` (common/common.cpp:2214 @1579b0254).
    pub fn clear(self: *Batch) void {
        for (self.tokens.items) |*t| t.seq_ids_extra.deinit(self.a);
        self.tokens.clearRetainingCapacity();
    }

    /// Ports `add` (common/common.cpp:2218 @1579b0254): the batch index.
    pub fn add(self: *Batch, id: llama.impl.llama_c.llama_token, pos: llama.impl.llama_c.llama_pos, seq_id: llama.impl.llama_c.llama_seq_id, output: bool) i32 {
        self.tokens.append(self.a, .{ .id = id, .pos = .{ pos, 0, 0, 0 }, .seq_id = seq_id, .output = output, .embd = .{ .data = null, .n_rows = 0, .n_embd = 0 }, .state = .{ .data = null, .n_rows = 0, .n_embd = 0 } }) catch oom();
        return self.size() - 1;
    }

    /// Ports `add` (common/common.cpp:2223 @1579b0254), the overload with
    /// the entry shared by all of `seq_ids`, which must not be empty.
    pub fn addSeqs(self: *Batch, id: llama.impl.llama_c.llama_token, pos: llama.impl.llama_c.llama_pos, seq_ids: []const llama.impl.llama_c.llama_seq_id, output: bool) i32 {
        if (seq_ids.len == 0) _ = llama.impl.llama_c.ggml_abort("common.cpp", 2224, "GGML_ASSERT(%s) failed", "!seq_ids.empty()");

        const idx = self.add(id, pos, seq_ids[0], output);
        for (seq_ids[1..]) |s| _ = self.addSeq(idx, s);
        return idx;
    }

    /// Ports `add_seq` (common/common.cpp:2233 @1579b0254): the entry at
    /// `idx` in another sequence too; `tokens[idx].seq_id` keeps the first.
    pub fn addSeq(self: *Batch, idx: i32, seq_id: llama.impl.llama_c.llama_seq_id) bool {
        if (idx < 0 or idx >= self.size()) return false;
        self.tokens.items[@intCast(idx)].seq_ids_extra.append(self.a, seq_id) catch oom();
        return true;
    }

    /// Ports `set_output` (common/common.cpp:2241 @1579b0254).
    pub fn setOutput(self: *Batch, idx: i32, value: bool) bool {
        if (idx < 0 or idx >= self.size()) return false;
        self.tokens.items[@intCast(idx)].output = value;
        return true;
    }

    /// Ports `set_embd` (common/common.cpp:2249 @1579b0254): a token
    /// embedding for the entry at `idx`, once.
    pub fn setEmbd(self: *Batch, idx: i32, embd: llama.impl.llama_c.llama_embd) bool {
        if (idx < 0 or idx >= self.size() or self.tokens.items[@intCast(idx)].embd.data != null) return false;
        self.tokens.items[@intCast(idx)].embd = embd;
        return true;
    }

    /// Ports `set_embd_state` (common/common.cpp:2257 @1579b0254): a state
    /// embedding (the target's hidden state for MTP, say) for the entry at
    /// `idx`, once.
    pub fn setEmbdState(self: *Batch, idx: i32, state: llama.impl.llama_c.llama_embd) bool {
        if (idx < 0 or idx >= self.size() or self.tokens.items[@intCast(idx)].state.data != null) return false;
        self.tokens.items[@intCast(idx)].state = state;
        return true;
    }

    /// Ports `set_embd_state_row` (common/common.cpp:2265 @1579b0254): the
    /// state of entry `idx` is row `row` of the h_nextn device buffer of the
    /// state source context (`llama_set_ctx_state_src`), once.
    pub fn setEmbdStateRow(self: *Batch, idx: i32, row: i32) bool {
        if (idx < 0 or idx >= self.size() or row < 0) return false;
        const t = &self.tokens.items[@intCast(idx)];
        if (t.state.data != null or t.state_row >= 0) return false;
        t.state_row = row;
        return true;
    }

    /// Ports `add_embd` (common/common.cpp:2273 @1579b0254): an
    /// embedding-only entry; `pos` points to `n_pos` positions.
    pub fn addEmbd(self: *Batch, embd: llama.impl.llama_c.llama_embd, pos: [*]const llama.impl.llama_c.llama_pos, seq_id: llama.impl.llama_c.llama_seq_id, output: bool) i32 {
        var t: Token = .{ .id = llama.impl.llama_c.LLAMA_TOKEN_NULL, .pos = .{ 0, 0, 0, 0 }, .seq_id = seq_id, .output = output, .embd = embd, .state = .{ .data = null, .n_rows = 0, .n_embd = 0 } };
        for (0..@intCast(self.n_pos)) |j| t.pos[j] = pos[j];
        self.tokens.append(self.a, t) catch oom();
        return self.size() - 1;
    }

    /// Ports `add_embd_row` (common/common.cpp:2282 @1579b0254): an entry
    /// whose embedding is row `row` of the layer input device buffer of the
    /// context's `ctx_other`; `pos` points to `n_pos` positions.
    pub fn addEmbdRow(self: *Batch, row: i32, pos: [*]const llama.impl.llama_c.llama_pos, seq_id: llama.impl.llama_c.llama_seq_id, output: bool) i32 {
        var t: Token = .{ .id = llama.impl.llama_c.LLAMA_TOKEN_NULL, .pos = .{ 0, 0, 0, 0 }, .seq_id = seq_id, .output = output, .embd = .{ .data = null, .n_rows = 0, .n_embd = 0 }, .state = .{ .data = null, .n_rows = 0, .n_embd = 0 } };
        t.embd_row = row;
        for (0..@intCast(self.n_pos)) |j| t.pos[j] = pos[j];
        self.tokens.append(self.a, t) catch oom();
        return self.size() - 1;
    }

    /// Ports `get_sub_batch` (common/common.cpp:2292 @1579b0254): entries
    /// `[off, off + n)` rendered into the `llama_batch_ext`, which the next
    /// call overwrites.
    pub fn getSubBatch(self: *Batch, off: i32, n: i32) ?*llama.impl.llama_c.llama_batch_ext {
        const res = self.batch orelse {
            _ = llama.impl.llama_c.ggml_abort("common.cpp", 2293, "GGML_ASSERT(%s) failed", "batch && \"common_batch was not initialized with a context\"");
            unreachable;
        };
        if (!(off >= 0 and n >= 0 and off + n <= self.size())) _ = llama.impl.llama_c.ggml_abort("common.cpp", 2294, "GGML_ASSERT(%s) failed", "off >= 0 && n >= 0 && off + n <= size()");

        llama.api.batch.llama_batch_ext_clear(res);

        const func = "get_sub_batch";
        var i = off;
        while (i < off + n) : (i += 1) {
            const t = &self.tokens.items[@intCast(i)];

            var idx: i32 = undefined;
            if (t.id != llama.impl.llama_c.LLAMA_TOKEN_NULL) {
                idx = llama.api.batch.llama_batch_ext_add_token(res, t.seq_id, t.id);
                if (idx < 0) {
                    _ = llama.impl.llama_c.ggml_abort("common.cpp", 2306, "%s: failed to add token %d at index %d (error %d, n = %d)\n", func, t.id, i, idx, n);
                }
                _ = llama.api.batch.llama_batch_ext_set_pos(res, idx, &t.pos);
                if (t.embd.data != null and !llama.api.batch.llama_batch_ext_set_embd_token(res, idx, t.embd)) {
                    _ = llama.impl.llama_c.ggml_abort("common.cpp", 2310, "%s: failed to set the embedding of token %d at index %d\n", func, t.id, i);
                }
            } else if (t.embd_row >= 0) {
                idx = llama.api.batch.llama_batch_ext_add_embd_row(@ptrCast(res), t.seq_id, t.embd_row); // llama-ext.h: C++ linkage, reached through the port's api
                if (idx < 0) {
                    _ = llama.impl.llama_c.ggml_abort("common.cpp", 2315, "%s: failed to add embd row %d at index %d (error %d, n = %d)\n", func, t.embd_row, i, idx, n);
                }
                _ = llama.api.batch.llama_batch_ext_set_pos(res, idx, &t.pos);
            } else {
                idx = llama.api.batch.llama_batch_ext_add_embd(res, t.seq_id, t.embd);
                if (idx < 0) {
                    _ = llama.impl.llama_c.ggml_abort("common.cpp", 2321, "%s: failed to add embedding at index %d (error %d, n = %d)\n", func, i, idx, n);
                }
                _ = llama.api.batch.llama_batch_ext_set_pos(res, idx, &t.pos);
            }
            if (idx != i - off) _ = llama.impl.llama_c.ggml_abort("common.cpp", 2325, "GGML_ASSERT(%s) failed", "idx == i - off");

            for (t.seq_ids_extra.items) |seq_id| {
                if (!llama.api.batch.llama_batch_ext_add_seq(res, idx, seq_id)) {
                    _ = llama.impl.llama_c.ggml_abort("common.cpp", 2329, "%s: failed to add seq %d to the entry at index %d\n", func, seq_id, i);
                }
            }
            if (t.output) {
                _ = llama.api.batch.llama_batch_ext_set_output_logits(res, idx, true);
            }
            if (t.state.data != null) {
                _ = llama.api.batch.llama_batch_ext_set_embd_state(res, idx, t.state); // contexts without a state input ignore it
            }
            if (t.state_row >= 0 and !llama.api.batch.llama_batch_ext_set_embd_state_row(res, idx, t.state_row)) {
                _ = llama.impl.llama_c.ggml_abort("common.cpp", 2339, "%s: failed to set the state row of the entry at index %d\n", func, i);
            }
            if (t.span != 0 and !(llama.api.batch.llama_batch_ext_set_pool_span(@ptrCast(res), idx, t.span) and llama.api.batch.llama_batch_ext_set_pool_span_type(@ptrCast(res), t.span, @fromBackingInt(@intCast(@as(c_uint, @bitCast(t.span_type))))))) {
                _ = llama.impl.llama_c.ggml_abort("common.cpp", 2342, "%s: failed to set the span of the entry at index %d\n", func, i);
            }
            if (t.attn_scope != 0 and !llama.api.batch.llama_batch_ext_set_attn_scope(@ptrCast(res), idx, t.attn_scope)) {
                _ = llama.impl.llama_c.ggml_abort("common.cpp", 2345, "%s: failed to set the attention scope of the entry at index %d\n", func, i);
            }
        }

        return res;
    }
};

/// Ports `common_batch_get_one` (common/common.cpp:2352 @1579b0254): a
/// single-sequence batch of `tokens`, positions continuing from the memory,
/// output on the last.
pub fn batchGetOne(a: std.mem.Allocator, ctx: ?*llama.impl.llama_c.llama_context, tokens: []const llama.impl.llama_c.llama_token) Batch {
    var batch = Batch.init(a, ctx);

    const mem = llama.api.context.llama_get_memory(ctx);
    var pos: llama.impl.llama_c.llama_pos = llama.api.context.llama_memory_seq_pos_max(mem, 0) + 1; // -1 + 1 == 0 when the memory is empty

    for (tokens, 0..) |t, i| {
        const output = i == tokens.len - 1;
        _ = batch.add(t, pos, 0, output);
        pos += 1;
    }

    return batch;
}

/// Ports `common_replay_last_token` (common/common.cpp:2198 @1579b0254).
pub fn replayLastToken(a: std.mem.Allocator, ctx: ?*llama.impl.llama_c.llama_context, last_token: llama.impl.llama_c.llama_token, pos: i32) bool {
    var batch = Batch.init(a, ctx);
    defer batch.deinit();
    _ = batch.add(last_token, pos, 0, true);

    if (llama.api.context.llama_process(ctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        mod.log.err("%s: failed to replay last token\n", .{@as([*:0]const u8, "common_replay_last_token")});
        return false;
    }
    return true;
}

fn oom() noreturn {
    mod.ggml.oom("common.cpp");
}

// -----------------------------------------------------------------------------
// typed decision models

/// Ports `common_decision_type` (common/common.h:987 @1579b0254): typed
/// decision models, see `<arch>.decision.type` in the model metadata.
pub const DecisionType = enum(c_int) {
    none, // not a decision model
    openjev, // logits of one label token per option, read at the last prompt token
    lev, // same as openjev, noul is read from a rating scale
    kev, // dot product of the hidden states of the last token and of one end token per option
    nimble, // same as openjev, the prompt lists all the questions of the request
    laya, // score of one marker token per option, read from the embeddings output
    clef, // all questions in one prompt, score of option i read from the embeddings output at row i
    pplx_decider, // same as openjev, label codes of 1 or 2 letters
    vllm_decision2, // score of each option read from the embeddings output, the options of a question are marked in the batch
    vllm_d3, // same as pplx-decider, non-causal attention
    lfm2_d1, // same as openjev, the labels depend on the question type
    lfm2_d1_omni, // same as laya, other prompt layout
    granite_switch, // same as openjev, run by the decision aLoRA of granite switch
    h2o_lightning, // same as openjev, the labels are read after an answer prefill
    minicpm_ocr_jev, // one score per class, the pooled embeddings output of the last token
    lfm3_d1, // same as lfm2-d1, non-causal, label codes A..Z then AA, AB..
    lfm3_d1_omni, // same as lfm3-d1
    clef_omni, // same as clef, with audio input and no video input
    unknown, // a decision model of a type that is not supported
};

/// `COMMON_DECISION_LFM3_D1_SET_SIZE` (common/common.h:1010 @1579b0254):
/// lfm3-d1: max questions packed in one prompt.
pub const decision_lfm3_d1_set_size: u32 = 16;

/// Ports `COMMON_DECISION_TYPE_NAMES` (common/common.cpp:1156 @1579b0254),
/// in the `std::map`'s order, which is the enum's.
const decision_type_names = [_]struct { DecisionType, []const u8 }{
    .{ .openjev, "openjev" },
    .{ .lev, "lev" },
    .{ .kev, "kev" },
    .{ .nimble, "nimble" },
    .{ .laya, "laya" },
    .{ .clef, "clef" },
    .{ .pplx_decider, "pplx-decider" },
    .{ .vllm_decision2, "vllm-decision2" },
    .{ .vllm_d3, "vllm-d3" },
    .{ .lfm2_d1, "lfm2-d1" },
    .{ .lfm2_d1_omni, "lfm2-d1-omni" },
    .{ .granite_switch, "granite-switch" },
    .{ .h2o_lightning, "h2o-lightning" },
    .{ .minicpm_ocr_jev, "openbmb-minicpm-ocr-jev" },
    .{ .lfm3_d1, "lfm3-d1" },
    .{ .lfm3_d1_omni, "lfm3-d1-omni" },
    .{ .clef_omni, "cloudflare-clef-omni" },
    // for future models, ALWAYS add org name prefix to avoid name collisions, e.g. "orgname-modelname"
};

/// Ports `common_decision_type_from_string` (common/common.cpp:1177 @1579b0254).
fn decisionTypeFromString(str: []const u8) DecisionType {
    for (decision_type_names) |pair| {
        if (std.mem.eql(u8, pair[1], str)) return pair[0];
    }
    return .unknown;
}

/// Ports `common_get_decision_type` (common/common.cpp:1186 @1579b0254),
/// the overload over a loaded model.
pub fn getDecisionType(model: ?*const llama.impl.llama_c.llama_model) DecisionType {
    var buf: [64]u8 = undefined;
    if (llama.api.model.llama_model_meta_val_str(model, "general.architecture", &buf, buf.len) < 0) {
        return .none;
    }
    var key_buf: [80]u8 = undefined;
    const arch = std.mem.sliceTo(&buf, 0);
    const key = std.fmt.bufPrintSentinel(&key_buf, "{s}.decision.type", .{arch}, 0) catch return .none;
    if (llama.api.model.llama_model_meta_val_str(model, key.ptr, &buf, buf.len) < 0) {
        return .none;
    }
    return decisionTypeFromString(std.mem.sliceTo(&buf, 0));
}

/// Ports `common_gguf_info` (common/common.h:1015 @1579b0254): metadata of
/// a GGUF file, read without loading the model.
pub const GgufInfo = struct {
    decision_type: DecisionType = .unknown, // unknown if the file is missing, unreadable, or invalid
    n_ctx_train: u32 = 0, // 0 if unknown
    has_chat_tmpl: bool = false, // has the default tokenizer.chat_template
};

/// Ports `common_get_gguf_info` (common/common.cpp:1198 @1579b0254), which
/// replaces `common_get_decision_type` over a file name: the
/// decision type and the training context of a GGUF file, read without
/// loading the model.
pub fn getGgufInfo(fname: []const u8) GgufInfo {
    var info: GgufInfo = .{};

    const gguf_params: llama.impl.llama_c.gguf_init_params = .{ .no_alloc = true, .ctx = null };

    const fname_z = std.heap.c_allocator.dupeSentinel(u8, fname, 0) catch oom();
    defer std.heap.c_allocator.free(fname_z);
    const gguf_ctx = llama.impl.llama_c.gguf_init_from_file(fname_z.ptr, gguf_params) orelse
        return info; // missing or unreadable file
    defer llama.impl.llama_c.gguf_free(gguf_ctx);

    const arch_id = llama.impl.llama_c.gguf_find_key(gguf_ctx, "general.architecture");
    if (arch_id < 0 or llama.impl.llama_c.gguf_get_kv_type(gguf_ctx, arch_id) != llama.impl.llama_c.GGUF_TYPE_STRING) {
        return info; // no architecture in the metadata
    }
    const arch = std.mem.span(llama.impl.llama_c.gguf_get_val_str(gguf_ctx, arch_id));
    if (arch.len == 0) {
        return info;
    }

    const type_key = std.fmt.allocPrintSentinel(std.heap.c_allocator, "{s}.decision.type", .{arch}, 0) catch oom();
    defer std.heap.c_allocator.free(type_key);
    const type_id = llama.impl.llama_c.gguf_find_key(gguf_ctx, type_key.ptr);
    if (type_id < 0) {
        info.decision_type = .none;
    } else if (llama.impl.llama_c.gguf_get_kv_type(gguf_ctx, type_id) == llama.impl.llama_c.GGUF_TYPE_STRING) {
        info.decision_type = decisionTypeFromString(std.mem.span(llama.impl.llama_c.gguf_get_val_str(gguf_ctx, type_id)));
    }

    // same key and type as the model loader
    const ctx_key = std.fmt.allocPrintSentinel(std.heap.c_allocator, "{s}.context_length", .{arch}, 0) catch oom();
    defer std.heap.c_allocator.free(ctx_key);
    const ctx_id = llama.impl.llama_c.gguf_find_key(gguf_ctx, ctx_key.ptr);
    if (ctx_id >= 0 and llama.impl.llama_c.gguf_get_kv_type(gguf_ctx, ctx_id) == llama.impl.llama_c.GGUF_TYPE_UINT32) {
        info.n_ctx_train = llama.impl.llama_c.gguf_get_val_u32(gguf_ctx, ctx_id);
    }

    // same key as llama_model_chat_template(model, nullptr)
    info.has_chat_tmpl = llama.impl.llama_c.gguf_find_key(gguf_ctx, "tokenizer.chat_template") >= 0;

    return info;
}

/// `fit.Log.sink` for the tools: `cli/fit.zig`'s messages through
/// `common_log`, at the level and verbosity of the `LOG_*` macro the C uses.
pub fn fitLogSink(verbosity: i32, text: [*:0]const u8) void {
    const level: mod.log.Level = switch (verbosity) {
        mod.log.level_error => .err,
        mod.log.level_warn => .warn,
        else => .info,
    };
    if (verbosity <= mod.log.verbosity_thold) mod.log.add(level, "%s", .{text});
}

/// `fit.Log.json` for the tools: `LOG_JSON` (common/log.h:143 @1579b0254), a
/// structured record through `common_log`, written only under `--log-jsonl`.
pub fn fitLogJson(kind: [*:0]const u8, data: []const u8) void {
    mod.log.addJson(kind, data);
}

// -----------------------------------------------------------------------------
// what llama-server reaches in common.cpp

/// `COM_TRC`/`COM_ERR`'s `cmn  %12.*s: ` prefix with the caller's name.
fn comLog(comptime level: enum { trc, inf, err }, comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    const f = "cmn  %12.*s: " ++ fmt;
    const pre = .{ @as(c_int, 12), func };
    switch (level) {
        .trc => mod.log.trc(f, pre ++ args),
        .inf => mod.log.inf(f, pre ++ args),
        .err => mod.log.err(f, pre ++ args),
    }
}

/// Ports `common_params_get_system_info` (common/common.cpp:442 @1579b0254).
///
/// Return: owned by `a`.
pub fn paramsGetSystemInfo(a: std.mem.Allocator, params: *const mod.params.Params) ![:0]u8 {
    var os: std.ArrayList(u8) = .empty;
    try os.print(a, "system_info: n_threads = {d}", .{params.cpuparams.n_threads});
    if (params.cpuparams_batch.n_threads != -1) {
        try os.print(a, " (n_threads_batch = {d})", .{params.cpuparams_batch.n_threads});
    }
    try os.print(a, " / {d} | {s}", .{ stdlib.thread.hardwareConcurrency(), llama.api.llama.llama_print_system_info() });
    return a.dupeSentinel(u8, os.items, 0);
}

/// Ports `common_params_print_info` (common/common.cpp:418 @1579b0254): the
/// build, the verbosity, the devices and the system, at the trace level but
/// for the verbosity line.
pub fn paramsPrintInfo(a: std.mem.Allocator, params: *const mod.params.Params, print_devices: bool) !void {
    const func = "common_params_print_info";
    // `NDEBUG`, which `zig c++` defines in ReleaseFast and ReleaseSmall only
    const build_type: [*:0]const u8 = if (std.debug.runtime_safety) " (debug)" else "";
    comLog(.trc, func, "%s: build %d (%s) with %s for %s%s\n", .{ func, mod.build_info.build_number, mod.build_info.commit.ptr, mod.build_info.compiler.ptr, mod.build_info.build_target.ptr, build_type });

    const verbosity = mod.log.verbosity_thold;
    comLog(.inf, func, "%s: verbosity = %d (adjust with the `-lv N` CLI arg)\n", .{ func, verbosity });

    // device enumeration creates a primary context on CUDA backends, skip it when the caller does not own any device
    if (print_devices and verbosity >= mod.log.level_trace) {
        comLog(.trc, func, "%s", .{@as([*:0]const u8, "device_info:\n")});
        var i: usize = 0;
        while (i < llama.impl.llama_c.ggml_backend_dev_count()) : (i += 1) {
            const dev = llama.impl.llama_c.ggml_backend_dev_get(i);
            var free: usize = 0;
            var total: usize = 0;
            llama.impl.llama_c.ggml_backend_dev_memory(dev, &free, &total);
            comLog(.trc, func, "  - %-8s: %s (%zu MiB, %zu MiB free)\n", .{ llama.impl.llama_c.ggml_backend_dev_name(dev), llama.impl.llama_c.ggml_backend_dev_description(dev), total / 1024 / 1024, free / 1024 / 1024 });
        }
    }
    if (verbosity >= mod.log.level_trace) {
        comLog(.trc, func, "%s\n", .{(try paramsGetSystemInfo(a, params)).ptr});
    }
}

/// Ports `common_context_seq_rm_type` (common/common.h:1088 @1579b0254).
pub const SeqRmType = enum(c_int) {
    no = 0, // cannot seq_rm at all
    part = 1, // can seq_rm partial sequences
    full = 2, // can seq_rm full sequences only
    rs = 3, // can seq_rm partial sequences, bounded by n_rs_seq
};

/// Ports `common_batch_set_zero_state` (common/common.cpp:1432 @1579b0254):
/// zeros for every entry's state embedding, the dummy input of warmup and
/// probe decodes. `zeros`, allocated with `a`, is resized; it must outlive
/// the batch's use.
pub fn batchSetZeroState(a: std.mem.Allocator, batch: *Batch, model: ?*const llama.impl.llama_c.llama_model, zeros: *std.ArrayList(f32)) void {
    const n: usize = @intCast(llama.api.model.llama_model_n_embd_out(model));
    zeros.clearRetainingCapacity();
    zeros.appendNTimes(a, 0.0, n) catch oom();
    var i: i32 = 0;
    while (i < batch.size()) : (i += 1) {
        _ = batch.setEmbdState(i, .{ .data = zeros.items.ptr, .n_rows = 1, .n_embd = zeros.items.len });
    }
}

/// Ports `common_context_can_seq_rm` (common/common.cpp:1591 @1579b0254):
/// whether the context can remove part of a sequence, found by trying.
/// Clears the context's memory.
pub fn contextCanSeqRm(ctx: ?*llama.impl.llama_c.llama_context) SeqRmType {
    const func = "common_context_can_seq_rm";
    const mem = llama.api.context.llama_get_memory(ctx) orelse return .no;

    if (llama.api.context.llama_n_rs_seq(ctx) > 0) {
        comLog(.trc, func, "%s", .{@as([*:0]const u8, "the context supports bounded partial sequence removal\n")});
        return .rs;
    }

    var res: SeqRmType = .part;

    llama.api.context.llama_memory_clear(mem, true);

    // eval 2 tokens to check if the context is compatible
    var tmp = [_]llama.impl.llama_c.llama_token{ 0, 0 };

    done: {
        const ret = blk: {
            var batch = batchGetOne(std.heap.c_allocator, ctx, &tmp);
            defer batch.deinit();
            var zeros: std.ArrayList(f32) = .empty;
            defer zeros.deinit(std.heap.c_allocator);
            batchSetZeroState(std.heap.c_allocator, &batch, llama.api.context.llama_get_model(ctx), &zeros);
            break :blk llama.api.context.llama_process(ctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.get());
        };
        if (ret != 0) {
            comLog(.err, func, "llama_process() failed: %d\n", .{ret});
            res = .no;
            break :done;
        }

        // try to remove the last tokens
        if (!llama.api.context.llama_memory_seq_rm(mem, 0, 1, -1)) {
            comLog(.trc, func, "%s", .{@as([*:0]const u8, "the context does not support partial sequence removal\n")});
            res = .full;
            break :done;
        }
    }

    llama.api.context.llama_memory_clear(mem, true);
    llama.api.context.llama_synchronize(ctx);

    return res;
}

/// Ports `common_context_seq_rm` (common/common.cpp:1638 @1579b0254): aborts
/// when the memory refuses.
fn contextSeqRm(ctx: ?*llama.impl.llama_c.llama_context, seq_id: llama.impl.llama_c.llama_seq_id, p0: llama.impl.llama_c.llama_pos, p1: llama.impl.llama_c.llama_pos) void {
    const mem = llama.api.context.llama_get_memory(ctx);
    if (!llama.api.context.llama_memory_seq_rm(mem, seq_id, p0, p1)) {
        _ = llama.impl.llama_c.ggml_abort("common.cpp", 1641, "failed to remove sequence %d with p0=%d, p1=%d\n", seq_id, p0, p1);
    }
}

/// Ports `common_memory` (common/common.h:1099 @1579b0254): the target's
/// and the draft's memory, edited together.
pub const Memory = struct {
    ctx_tgt: ?*llama.impl.llama_c.llama_context = null,
    ctx_dft: ?*llama.impl.llama_c.llama_context = null,

    /// Ports `common_memory`'s `init` (common/common.cpp:1655 @1579b0254).
    pub fn init(self: *Memory, ctx_tgt: ?*llama.impl.llama_c.llama_context, ctx_dft: ?*llama.impl.llama_c.llama_context) void {
        self.ctx_tgt = ctx_tgt;
        self.ctx_dft = ctx_dft;
    }

    /// Ports `common_memory`'s `seq_rm` (common/common.cpp:1660 @1579b0254):
    /// aborts on failure.
    pub fn seqRm(self: *const Memory, seq_id: llama.impl.llama_c.llama_seq_id, p0: llama.impl.llama_c.llama_pos, p1: llama.impl.llama_c.llama_pos) void {
        contextSeqRm(self.ctx_tgt, seq_id, p0, p1);
        if (self.ctx_dft) |d| contextSeqRm(d, seq_id, p0, p1);
    }

    /// Ports `common_memory`'s `seq_cp` (common/common.cpp:1667 @1579b0254).
    pub fn seqCp(self: *const Memory, seq_id_src: llama.impl.llama_c.llama_seq_id, seq_id_dst: llama.impl.llama_c.llama_seq_id, p0: llama.impl.llama_c.llama_pos, p1: llama.impl.llama_c.llama_pos) void {
        llama.api.context.llama_memory_seq_cp(llama.api.context.llama_get_memory(self.ctx_tgt), seq_id_src, seq_id_dst, p0, p1);
        if (self.ctx_dft) |d| llama.api.context.llama_memory_seq_cp(llama.api.context.llama_get_memory(d), seq_id_src, seq_id_dst, p0, p1);
    }

    /// Ports `common_memory`'s `seq_add` (common/common.cpp:1674 @1579b0254).
    pub fn seqAdd(self: *const Memory, seq_id: llama.impl.llama_c.llama_seq_id, p0: llama.impl.llama_c.llama_pos, p1: llama.impl.llama_c.llama_pos, delta: llama.impl.llama_c.llama_pos) void {
        llama.api.context.llama_memory_seq_add(llama.api.context.llama_get_memory(self.ctx_tgt), seq_id, p0, p1, delta);
        if (self.ctx_dft) |d| llama.api.context.llama_memory_seq_add(llama.api.context.llama_get_memory(d), seq_id, p0, p1, delta);
    }
};

/// Ports `common_set_adapter_lora` (common/common.cpp:1681 @1579b0254): the
/// adapters and their scales onto the context.
pub fn setAdapterLora(a: std.mem.Allocator, ctx: ?*llama.impl.llama_c.llama_context, lora: []const mod.params.LoraInfo) !void {
    const loras = try a.alloc(?*llama.impl.llama_c.llama_adapter_lora, lora.len);
    defer a.free(loras);
    const scales = try a.alloc(f32, lora.len);
    defer a.free(scales);
    for (lora, 0..) |la, i| {
        loras[i] = la.ptr;
        scales[i] = la.scale;
    }
    // an empty `std::vector`'s `data()` is null, and libllama logs it
    _ = llama.api.adapter.llama_set_adapters_lora(ctx, if (lora.len == 0) null else loras.ptr, lora.len, if (lora.len == 0) null else scales.ptr);
}

/// Ports `common_embd_normalize` (common/common.cpp:1943 @1579b0254).
pub fn embdNormalize(inp: [*]const f32, out: [*]f32, n: c_int, embd_norm: c_int) void {
    var sum: f64 = 0.0;
    const len: usize = @intCast(@max(n, 0));

    switch (embd_norm) {
        -1 => { // no normalisation
            sum = 1.0;
        },
        0 => { // max absolute
            for (0..len) |i| {
                if (sum < @abs(inp[i])) sum = @abs(inp[i]);
            }
            sum /= 32760.0; // make an int16 range
        },
        2 => { // euclidean
            for (0..len) |i| {
                // `inp[i] * inp[i]` is a float product, widened for the sum
                sum += @as(f64, inp[i] * inp[i]);
            }
            sum = @sqrt(sum);
        },
        else => { // p-norm (euclidean is p-norm p=2)
            for (0..len) |i| {
                sum += stdlib.libm.pow(@abs(@as(f64, inp[i])), @floatFromInt(embd_norm));
            }
            sum = stdlib.libm.pow(sum, 1.0 / @as(f64, @floatFromInt(embd_norm)));
        },
    }

    const norm: f32 = if (sum > 0.0) @floatCast(1.0 / sum) else 0.0;

    for (0..len) |i| out[i] = inp[i] * norm;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
