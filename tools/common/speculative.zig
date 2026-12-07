//! `common_speculative`: speculative decoding -- the drafters a target
//! model's guesses come from, chained in order of preference, and the
//! bookkeeping around them.
//!
//! # Provenance
//!
//! Ports `llama.cpp/common/speculative.cpp` and
//! `llama.cpp/common/speculative.h` (v1.1.0, `171527522`): the type names,
//! the parameters' helpers, the four n-gram drafters, the driver and its
//! statistics. The four drafters that run a second model are
//! `speculative_draft.zig`; the n-gram stores under them are
//! `ngram_cache.zig`, `ngram_map.zig` and `ngram_mod.zig`. Each declaration
//! names what it ports and the line it began at.
//!
//! # Exceptions
//!
//! Where the C++ throws `std::runtime_error` or `std::invalid_argument`
//! these return `error.Runtime` or `error.InvalidArgument`, the text in
//! `arg.what()`; a drafter built before the throw is freed, as the C++'s
//! `unique_ptr`s free it.
//!
//! # Drafts
//!
//! A `DraftParams.result` is appended to with `std.heap.c_allocator`; the
//! caller owns the list and frees it with the same allocator. So is a
//! `DraftParams.result_q`, the candidates of each drafted token, whose inner
//! lists the drafters own until they are freed with `freeCandidates`.
//!
//! # `llama-ext.h`
//!
//! The extraction and multi-token-prediction calls are C++-linkage in
//! upstream and not in `tools_h`; `ext` reaches the port's own functions of
//! those names through libllama's module.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const llama = @import("llama");

fn assertC(ok: bool, comptime line: c_int, comptime expr: [*:0]const u8) void {
    mod.ggml.ggmlAssert(ok, "speculative.cpp", line, expr);
}

fn oom() noreturn {
    mod.ggml.oom("speculative.cpp");
}

/// The `llama-ext.h` entry points `common/speculative.cpp` calls, through
/// the port's libllama under its own `llama.h` translation.
pub const ext = struct {
    const api = llama.api;

    pub fn setEmbeddingsNextn(ctx: ?*llama.impl.llama_c.llama_context, value: bool, masked: bool) void {
        api.context.llama_set_embeddings_nextn(@ptrCast(ctx), value, masked);
    }
    pub fn setNextnLayerOffset(ctx: ?*llama.impl.llama_c.llama_context, offset: i32) void {
        api.context.llama_set_nextn_layer_offset(@ptrCast(ctx), offset);
    }
    pub fn getEmbeddingsNextn(ctx: ?*llama.impl.llama_c.llama_context) ?[*]f32 {
        return api.context.llama_get_embeddings_nextn(@ptrCast(ctx));
    }
    pub fn getEmbeddingsNextnIth(ctx: ?*llama.impl.llama_c.llama_context, i: i32) ?[*]f32 {
        return api.context.llama_get_embeddings_nextn_ith(@ptrCast(ctx), i);
    }
    pub fn setEmbeddingsLayerInp(ctx: ?*llama.impl.llama_c.llama_context, lid: u32, value: bool) void {
        api.context.llama_set_embeddings_layer_inp(@ptrCast(ctx), lid, value);
    }
    pub fn getEmbeddingsLayerInp(ctx: ?*llama.impl.llama_c.llama_context, lid: u32) ?[*]f32 {
        return api.context.llama_get_embeddings_layer_inp(@ptrCast(ctx), lid);
    }
    pub fn modelTargetLayerIds(model: ?*const llama.impl.llama_c.llama_model) [*c]const i32 {
        return api.model.llama_model_target_layer_ids(@ptrCast(model));
    }
    pub fn modelTargetLayerIdsN(model: ?*const llama.impl.llama_c.llama_model) u32 {
        return api.model.llama_model_target_layer_ids_n(@ptrCast(model));
    }
    pub fn modelDflashSelectorTopK(model: ?*const llama.impl.llama_c.llama_model) i32 {
        return api.model.llama_model_dflash_selector_top_k(@ptrCast(model));
    }
    pub fn getCtxOther(ctx: ?*llama.impl.llama_c.llama_context) ?*llama.impl.llama_c.llama_context {
        return @ptrCast(api.context.llama_get_ctx_other(@ptrCast(ctx)));
    }
    pub fn setEmbeddingsLayerInpDev(ctx: ?*llama.impl.llama_c.llama_context, value: bool) void {
        api.context.llama_set_embeddings_layer_inp_dev(@ptrCast(ctx), value);
    }
    pub fn supportsEmbdRow(ctx: ?*llama.impl.llama_c.llama_context) bool {
        return api.context.llama_supports_embd_row(@ptrCast(ctx));
    }
};

// Ports `SPC_DBG`, `SPC_TRC`, `SPC_INF`, `SPC_WRN`, `SPC_ERR`
// (speculative.cpp:23, 24, 25, 26, 27 @171527522): the `LOG_*` macros with
// the calling function's name, as `spec %12.*s: `.

pub fn spcDbg(comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    mod.log.dbg("spec %12.*s: " ++ fmt, .{ @as(c_int, 12), func } ++ args);
}
pub fn spcTrc(comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    mod.log.trc("spec %12.*s: " ++ fmt, .{ @as(c_int, 12), func } ++ args);
}
pub fn spcInf(comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    mod.log.inf("spec %12.*s: " ++ fmt, .{ @as(c_int, 12), func } ++ args);
}
pub fn spcWrn(comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    mod.log.wrn("spec %12.*s: " ++ fmt, .{ @as(c_int, 12), func } ++ args);
}
pub fn spcErr(comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    mod.log.err("spec %12.*s: " ++ fmt, .{ @as(c_int, 12), func } ++ args);
}

/// What the C++ throws out of `common_speculative_init` and its helpers.
pub const InitError = error{ Runtime, InvalidArgument, OutOfMemory };

/// `throw std::runtime_error(msg)`.
pub fn throwRuntime(msg: []const u8) InitError {
    switch (mod.arg.throwStr(msg)) {
        error.Throw => {},
    }
    return error.Runtime;
}

/// `throw std::runtime_error(string_format(fmt, args))`.
pub fn throwRuntimeFmt(comptime fmt: [*:0]const u8, args: anytype) InitError {
    mod.arg.setWhat(fmt, args);
    return error.Runtime;
}

/// `throw std::invalid_argument(string_format(fmt, args))`.
fn throwInvalid(comptime fmt: [*:0]const u8, args: anytype) InitError {
    mod.arg.setWhat(fmt, args);
    return error.InvalidArgument;
}

/// Ports `common_speculative_type_from_name_map` (speculative.cpp:72
/// @171527522), a `std::map`: sorted by name.
const type_from_name_map = [_]struct { [:0]const u8, mod.params.SpeculativeType }{
    .{ "draft-dflash", .draft_dflash },
    .{ "draft-dflash2", .draft_dflash2 },
    .{ "draft-dspark", .draft_dspark },
    .{ "draft-eagle3", .draft_eagle3 },
    .{ "draft-lilicorr", .draft_lilicorr },
    .{ "draft-mtp", .draft_mtp },
    .{ "draft-simple", .draft_simple },
    .{ "ngram-cache", .ngram_cache },
    .{ "ngram-map-k", .ngram_map_k },
    .{ "ngram-map-k4v", .ngram_map_k4v },
    .{ "ngram-mod", .ngram_mod },
    .{ "ngram-simple", .ngram_simple },
    .{ "none", .none },
};

fn findType(name: []const u8) ?mod.params.SpeculativeType {
    for (type_from_name_map) |e| {
        if (std.mem.eql(u8, e[0], name)) return e[1];
    }
    return null;
}

/// Ports `common_speculative_get_devices_str` (speculative.cpp:88
/// @171527522): the named devices, or `default`.
///
/// Return: the text, NUL-terminated, `c_allocator`'s.
pub fn devicesStr(devices: []const llama.impl.llama_c.ggml_backend_dev_t) [:0]u8 {
    var result: std.ArrayList(u8) = .empty;
    for (devices) |d| {
        if (d == null) continue;
        if (result.items.len != 0) result.appendSlice(std.heap.c_allocator, ", ") catch oom();
        result.appendSlice(std.heap.c_allocator, std.mem.span(llama.impl.llama_c.ggml_backend_dev_name(d))) catch oom();
    }
    if (result.items.len == 0) result.appendSlice(std.heap.c_allocator, "default") catch oom();
    return result.toOwnedSliceSentinel(std.heap.c_allocator, 0) catch oom();
}

/// Ports `common_speculative_are_compatible` (speculative.cpp:108
/// @171527522), exported from `speculative.h` since v0.6.0: the draft's vocabulary must be the target's, give or take
/// `SPEC_VOCAB_MAX_SIZE_DIFFERENCE` tokens at the end.
pub fn areCompatible(model_tgt: ?*const llama.impl.llama_c.llama_model, model_dft: ?*const llama.impl.llama_c.llama_model) bool {
    const func = "common_speculative_are_compatible";
    const max_size_difference = 128; // SPEC_VOCAB_MAX_SIZE_DIFFERENCE
    const check_start_token_id = 5; // SPEC_VOCAB_CHECK_START_TOKEN_ID

    const vocab_tgt = llama.api.model.llama_model_get_vocab(model_tgt);
    const vocab_dft = llama.api.model.llama_model_get_vocab(model_dft);

    const vocab_type_tgt = llama.api.vocab.llama_vocab_type(vocab_tgt);
    spcDbg(func, "vocab_type tgt: %d\n", .{@as(c_int, @intCast(vocab_type_tgt))});

    const vocab_type_dft = llama.api.vocab.llama_vocab_type(vocab_dft);
    spcDbg(func, "vocab_type dft: %d\n", .{@as(c_int, @intCast(vocab_type_dft))});

    if (vocab_type_tgt != vocab_type_dft) {
        spcWrn(func, "draft model vocab type must match target model to use speculation but " ++
            "vocab_type_dft = %d while vocab_type_tgt = %d\n", .{ @as(c_int, @intCast(vocab_type_dft)), @as(c_int, @intCast(vocab_type_tgt)) });
        return false;
    }

    if (llama.api.vocab.llama_vocab_get_add_bos(vocab_tgt) != llama.api.vocab.llama_vocab_get_add_bos(vocab_dft) or
        (llama.api.vocab.llama_vocab_get_add_bos(vocab_tgt) and llama.api.vocab.llama_vocab_bos(vocab_tgt) != llama.api.vocab.llama_vocab_bos(vocab_dft)))
    {
        spcWrn(func, "draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n", .{
            @as(c_int, @intFromBool(llama.api.vocab.llama_vocab_get_add_bos(vocab_tgt))), @as(c_int, @intFromBool(llama.api.vocab.llama_vocab_get_add_bos(vocab_dft))),
            llama.api.vocab.llama_vocab_bos(vocab_tgt),                                   llama.api.vocab.llama_vocab_bos(vocab_dft),
        });
        return false;
    }

    if (llama.api.vocab.llama_vocab_get_add_eos(vocab_tgt) != llama.api.vocab.llama_vocab_get_add_eos(vocab_dft) or
        (llama.api.vocab.llama_vocab_get_add_eos(vocab_tgt) and llama.api.vocab.llama_vocab_eos(vocab_tgt) != llama.api.vocab.llama_vocab_eos(vocab_dft)))
    {
        spcWrn(func, "draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n", .{
            @as(c_int, @intFromBool(llama.api.vocab.llama_vocab_get_add_eos(vocab_tgt))), @as(c_int, @intFromBool(llama.api.vocab.llama_vocab_get_add_eos(vocab_dft))),
            llama.api.vocab.llama_vocab_eos(vocab_tgt),                                   llama.api.vocab.llama_vocab_eos(vocab_dft),
        });
        return false;
    }

    {
        const n_vocab_tgt = llama.api.vocab.llama_vocab_n_tokens(vocab_tgt);
        const n_vocab_dft = llama.api.vocab.llama_vocab_n_tokens(vocab_dft);
        const vocab_diff = if (n_vocab_tgt > n_vocab_dft) n_vocab_tgt - n_vocab_dft else n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > max_size_difference) {
            spcDbg(func, "draft model vocab must closely match target model to use speculation but " ++
                "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n", .{ n_vocab_tgt, llama.api.vocab.llama_vocab_n_tokens(vocab_dft), vocab_diff, @as(c_int, max_size_difference) });
            return false;
        }

        var i: i32 = check_start_token_id;
        while (i < @min(n_vocab_tgt, n_vocab_dft)) : (i += 1) {
            const token_text_tgt = llama.api.vocab.llama_vocab_get_text(vocab_tgt, i);
            const token_text_dft = llama.api.vocab.llama_vocab_get_text(vocab_dft, i);

            if (std.mem.orderZ(u8, token_text_tgt, token_text_dft) != .eq) {
                if (mod.log.verbosity_thold >= mod.log.level_debug) {
                    const pt = mod.common.tokenToPiece(std.heap.c_allocator, vocab_tgt, i, true) catch oom();
                    defer std.heap.c_allocator.free(pt[0 .. pt.len + 1]);
                    const pd = mod.common.tokenToPiece(std.heap.c_allocator, vocab_dft, i, true) catch oom();
                    defer std.heap.c_allocator.free(pd[0 .. pd.len + 1]);
                    spcDbg(func, "draft model vocab must match target model to use speculation but " ++
                        "token %d content differs - target '%s', draft '%s'\n", .{ i, pt.ptr, pd.ptr });
                }
                return false;
            }
        }
    }

    return true;
}

/// Candidate distributions, one per drafted token: the C++'s
/// `std::vector<std::vector<llama_token_data>>`, over `std.heap.c_allocator`.
pub const Candidates = std.ArrayList(std.ArrayList(llama.impl.llama_c.llama_token_data));

/// Frees the inner lists of `q` past `n`, then shrinks it to `n` -- the
/// C++'s `resize` down, or `clear` at 0.
pub fn truncateCandidates(q: *Candidates, n: usize) void {
    if (n >= q.items.len) return;
    for (q.items[n..]) |*e| e.deinit(std.heap.c_allocator);
    q.shrinkRetainingCapacity(n);
}

/// The C++'s `resize(n)`: shrinks as `truncateCandidates`, or grows with
/// empty lists.
fn resizeCandidates(q: *Candidates, n: usize) void {
    if (n <= q.items.len) return truncateCandidates(q, n);
    q.appendNTimes(std.heap.c_allocator, .empty, n - q.items.len) catch oom();
}

/// Frees `q` and everything in it.
pub fn freeCandidates(q: *Candidates) void {
    truncateCandidates(q, 0);
    q.deinit(std.heap.c_allocator);
}

/// Ports `common_speculative_draft_params` (speculative.h:56 @171527522):
/// what one sequence asks of a `draft` call.
pub const DraftParams = struct {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    drafting: bool = false,

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    n_max: i32 = -1,

    pos0: llama.impl.llama_c.llama_pos = 0,
    id_last: llama.impl.llama_c.llama_token = 0,

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    prompt: []const llama.impl.llama_c.llama_token = &.{},

    // the generated draft from the last _draft() call
    result: ?*std.ArrayList(llama.impl.llama_c.llama_token) = null,

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    result_q: ?*Candidates = null,

    // the target's temp and seed, read only when the drafter samples probabilistically
    temp: f32 = 1.0,
    seed: u32 = llama.impl.llama_c.LLAMA_DEFAULT_SEED,
};

/// Ports `common_speculative_impl` (speculative.cpp:179 @171527522): what
/// every drafter shares -- its type, its limit and its statistics.
pub const Base = struct {
    type: mod.params.SpeculativeType,

    n_seq: u32,
    n_max: i32, // maximum draft length after implementation-specific limits

    n_call_begin: usize = 0, // number of times this implementation was called for refresh.
    n_call_draft: usize = 0, // number of times this implementation was called for generation.
    n_call_accept: usize = 0, // number of times this implementation was called for accumulation.

    n_gen_drafts: usize = 0, // number of times a draft or part was generated by this implementation.
    n_acc_drafts: usize = 0, // number of times a draft or part was accepted by the target model.
    n_gen_tokens: usize = 0, // number of tokens generated by this implementation.
    n_acc_tokens: usize = 0, // number of tokens accepted by the target model.

    n_acc_tokens_per_pos: std.ArrayList(usize) = .empty, // number of tokens accepted per draft position.

    gen_perf: bool = true, // whether to generate performance stats.

    t_begin_us: i64 = 0, // total time spent in refresh of this implementation in microseconds.
    t_draft_us: i64 = 0, // total time spent in generating drafts in this implementation in microseconds.
    t_accept_us: i64 = 0, // total time spent in accumulation of this implementation in microseconds.
};

/// `common_time_meas` (common/common.cpp:70 @171527522): the start, or -1
/// when disabled.
fn timeStart(disable: bool) i64 {
    return if (disable) -1 else llama.impl.llama_c.ggml_time_us();
}

/// The `common_time_meas` destructor (common/common.cpp:72 @171527522).
fn timeEnd(t_start_us: i64, t_acc: *i64) void {
    if (t_start_us >= 0) t_acc.* += llama.impl.llama_c.ggml_time_us() - t_start_us;
}

// -----------------------------------------------------------------------------
// the n-gram drafters

/// Ports `common_speculative_impl_ngram_simple` (speculative.cpp:2458
/// @171527522): self-speculation by looking the last n-gram up in the
/// history.
pub const NgramSimple = struct {
    params: mod.params.SpeculativeNgramMap,

    // shared across all sequences
    config: mod.ngram_map.SimpleConfig,

    /// Ports `common_speculative_impl_ngram_simple` (speculative.cpp:2464
    /// @171527522), the constructor.
    fn init(params: *const mod.params.Speculative, config: mod.ngram_map.SimpleConfig) NgramSimple {
        const func = "common_speculative_impl_ngram_simple";
        const p = params.ngram_simple;
        spcTrc(func, "%s", .{@as([*:0]const u8, "adding speculative implementation 'ngram-simple'\n")});
        spcTrc(func, "- size_n=%d, size_m=%d, min_hits=%d\n", .{ @as(c_int, p.size_n), @as(c_int, p.size_m), @as(c_int, p.min_hits) });
        return .{ .params = p, .config = config };
    }

    fn deinit(_: *NgramSimple) void {}

    /// Ports `begin` (speculative.cpp:2476 @171527522): nothing to do.
    fn begin(_: *NgramSimple, _: *Base, _: llama.impl.llama_c.llama_seq_id, _: []const llama.impl.llama_c.llama_token) void {}

    /// Ports `process` (speculative.cpp:2480 @171527522): nothing to do.
    fn process(_: *NgramSimple, _: *Base, _: *const mod.common.Batch) bool {
        return true;
    }

    /// Ports `draft` (speculative.cpp:2485 @171527522).
    fn draft(self: *NgramSimple, base: *Base, dparams: []DraftParams) void {
        std.debug.assert(dparams.len == base.n_seq);
        for (dparams) |*dp| {
            if (!dp.drafting) continue;
            var r = mod.ngram_map.simpleDraft(std.heap.c_allocator, self.config, dp.prompt, dp.id_last) catch oom();
            defer r.deinit(std.heap.c_allocator);
            dp.result.?.clearRetainingCapacity();
            dp.result.?.appendSlice(std.heap.c_allocator, r.items) catch oom();
        }
    }

    /// Ports `accept` (speculative.cpp:2498 @171527522): nothing to do.
    fn accept(_: *NgramSimple, _: *Base, _: llama.impl.llama_c.llama_seq_id, _: u16, _: bool) void {}
};

/// Ports `common_speculative_impl_ngram_map_k` (speculative.cpp:2503
/// @171527522): `ngram-map-k` and `ngram-map-k4v`, one map per sequence.
pub const NgramMapK = struct {
    // n_seq configs
    config: []mod.ngram_map.Map,

    /// Ports `common_speculative_impl_ngram_map_k` (speculative.cpp:2507
    /// @171527522), the constructor: `n_seq` copies of `config`.
    fn init(base: *const Base, config: *const mod.ngram_map.Map) NgramMapK {
        const func = "common_speculative_impl_ngram_map_k";
        const maps = std.heap.c_allocator.alloc(mod.ngram_map.Map, base.n_seq) catch oom();
        for (maps) |*m| m.* = config.clone(std.heap.c_allocator) catch oom();

        spcTrc(func, "adding speculative implementation '%s'\n", .{typeToStr(base.type).ptr});
        spcTrc(func, "- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n", .{ @as(c_int, config.size_key), @as(c_int, config.size_value), @as(c_int, @intFromBool(config.key_only)), @as(c_int, config.min_hits) });
        return .{ .config = maps };
    }

    fn deinit(self: *NgramMapK) void {
        for (self.config) |*m| m.deinit();
        std.heap.c_allocator.free(self.config);
    }

    /// Ports `begin` (speculative.cpp:2522 @171527522).
    fn begin(self: *NgramMapK, base: *Base, seq_id: llama.impl.llama_c.llama_seq_id, prompt: []const llama.impl.llama_c.llama_token) void {
        assertC(seq_id < @as(llama.impl.llama_c.llama_seq_id, @intCast(base.n_seq)), 2523, "seq_id < (llama_seq_id) n_seq");

        mod.ngram_map.begin(&self.config[@intCast(seq_id)], prompt);
    }

    /// Ports `process` (speculative.cpp:2528 @171527522): nothing to do.
    fn process(_: *NgramMapK, _: *Base, _: *const mod.common.Batch) bool {
        return true;
    }

    /// Ports `draft` (speculative.cpp:2533 @171527522).
    fn draft(self: *NgramMapK, base: *Base, dparams: []DraftParams) void {
        std.debug.assert(dparams.len == base.n_seq);
        for (dparams, 0..) |*dp, s| {
            if (!dp.drafting) continue;
            mod.ngram_map.draft(&self.config[s], dp.prompt, dp.id_last, dp.result.?) catch oom();
        }
    }

    /// Ports `accept` (speculative.cpp:2546 @171527522).
    fn accept(self: *NgramMapK, _: *Base, seq_id: llama.impl.llama_c.llama_seq_id, n_accepted: u16, is_other: bool) void {
        assertC(seq_id < @as(llama.impl.llama_c.llama_seq_id, @intCast(self.config.len)), 2547, "(seq_id < (llama_seq_id) config.size())");

        if (is_other) return;

        mod.ngram_map.accept(&self.config[@intCast(seq_id)], n_accepted);
    }
};

/// Ports `common_speculative_impl_ngram_mod` (speculative.cpp:2557
/// @171527522): one hashed n-gram table shared by every sequence.
pub const NgramMod = struct {
    params: mod.params.SpeculativeNgramMod,

    // shared across all sequences
    mod: mod.ngram_mod.Mod,

    // enable trace logging if LLAMA_TRACE is set
    verbose: bool,

    sinfos: []SeqInfo,

    /// Ports `seq_info` (speculative.cpp:2566 @171527522), a member of
    /// `common_speculative_impl_ngram_mod`.
    const SeqInfo = struct {
        // the last position in the prompt that was added to the ngram container
        i_last: usize = 0,

        // length of the last drafted n-gram (number of tokens returned by draft)
        n_draft_last: usize = 0,

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        n_low: c_int = 0,
    };

    /// Ports `common_speculative_impl_ngram_mod` (speculative.cpp:2579
    /// @171527522), the constructor.
    fn init(base: *const Base, params: *const mod.params.Speculative) NgramMod {
        const func = "common_speculative_impl_ngram_mod";
        const p = params.ngram_mod;
        const ngram = mod.ngram_mod.Mod.init(std.heap.c_allocator, @truncate(@as(u32, @bitCast(p.n_match))), 4 * 1024 * 1024) catch oom();

        spcTrc(func, "%s", .{@as([*:0]const u8, "adding speculative implementation 'ngram-mod'\n")});
        spcTrc(func, "- n_match=%d, n_max=%d, n_min=%d\n", .{ p.n_match, p.n_max, p.n_min });
        const mb: f32 = @as(f32, @floatFromInt(ngram.sizeBytes())) / 1024 / 1024;
        spcTrc(func, "- mod size=%zu (%.3f MB)\n", .{ ngram.size(), @as(f64, mb) });

        if (p.n_match < 16) {
            spcWrn(func, "ngram_mod n_match=%d is too small - poor quality is possible, " ++
                "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", .{p.n_match});
        }

        const sinfos = std.heap.c_allocator.alloc(SeqInfo, base.n_seq) catch oom();
        @memset(sinfos, .{});
        return .{ .params = p, .mod = ngram, .verbose = stdlib.env.get("LLAMA_TRACE") != null, .sinfos = sinfos };
    }

    fn deinit(self: *NgramMod) void {
        self.mod.deinit();
        std.heap.c_allocator.free(self.sinfos);
    }

    /// Ports `begin` (speculative.cpp:2602 @171527522): the prompt's
    /// n-grams into the table, which resets past a quarter full.
    fn begin(self: *NgramMod, _: *Base, seq_id: llama.impl.llama_c.llama_seq_id, prompt: []const llama.impl.llama_c.llama_token) void {
        const sinfo = &self.sinfos[@intCast(seq_id)];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const n = self.mod.getN();
        if (prompt.len < n) return;

        var i: usize = 0;
        while (i < prompt.len - n) : (i += 1) self.mod.add(prompt.ptr + i);

        sinfo.i_last = prompt.len - n;

        const f = @as(f64, @floatFromInt(self.mod.getUsed())) / @as(f64, @floatFromInt(self.mod.size()));
        spcTrc("begin", "ngram_mod occupancy = %zu/%zu (%.2f)\n", .{ self.mod.getUsed(), self.mod.size(), f });

        const f_thold = 0.25;
        if (f > f_thold) {
            spcWrn("begin", "ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", .{ f, @as(f64, f_thold) });

            self.mod.reset();
        }
    }

    /// Ports `draft_one` (speculative.cpp:2630 @171527522), a member of
    /// `common_speculative_impl_ngram_mod`.
    fn draftOne(self: *NgramMod, seq_id: usize, dparams: *DraftParams) void {
        const sinfo = &self.sinfos[seq_id];
        const result = dparams.result.?;

        const prompt = dparams.prompt;

        sinfo.n_draft_last = 0;

        const cur_len = prompt.len;
        if (cur_len < self.mod.getN()) return;

        const n = self.mod.getN();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            var i = sinfo.i_last;
            while (i < cur_len - n) : (i += 1) self.mod.add(prompt.ptr + i);

            sinfo.i_last = cur_len - n;
        }

        const n_max: usize = @intCast(self.params.n_max);
        const old = result.items.len;
        result.resize(std.heap.c_allocator, n + n_max) catch oom();
        if (result.items.len > old) @memset(result.items[old..], 0);
        for (0..n - 1) |i| result.items[i] = prompt[cur_len - n + 1 + i];
        result.items[n - 1] = dparams.id_last;

        var i: usize = 0;
        while (i < n_max) : (i += 1) {
            const token = self.mod.get(result.items.ptr + i);
            if (token == mod.ngram_mod.Mod.empty_entry) {
                if (@as(i64, @intCast(i)) < self.params.n_min) {
                    result.clearRetainingCapacity();
                    return;
                }

                result.shrinkRetainingCapacity(n + i);
                break;
            }
            result.items[n + i] = token;
        }

        // only return the m tokens that were drafted
        i = 0;
        while (n + i < result.items.len) : (i += 1) result.items[i] = result.items[n + i];
        result.shrinkRetainingCapacity(result.items.len - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.items.len;
    }

    /// Ports `process` (speculative.cpp:2686 @171527522): nothing to do.
    fn process(_: *NgramMod, _: *Base, _: *const mod.common.Batch) bool {
        return true;
    }

    /// Ports `draft` (speculative.cpp:2691 @171527522).
    fn draft(self: *NgramMod, base: *Base, dparams: []DraftParams) void {
        std.debug.assert(dparams.len == base.n_seq);
        for (dparams, 0..) |*dp, s| {
            if (!dp.drafting) continue;
            self.draftOne(s, dp);
        }
    }

    /// Ports `accept` (speculative.cpp:2704 @171527522): five rounds in a
    /// row under a quarter accepted reset the table.
    fn accept(self: *NgramMod, _: *Base, seq_id: llama.impl.llama_c.llama_seq_id, n_accepted: u16, is_other: bool) void {
        if (is_other) return;

        const sinfo = &self.sinfos[@intCast(seq_id)];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const f_acc = @as(f64, @floatFromInt(n_accepted)) / @as(f64, @floatFromInt(sinfo.n_draft_last));
            if (f_acc < 0.25) {
                sinfo.n_low += 1;
                if (sinfo.n_low >= 5) {
                    if (self.verbose) {
                        spcTrc("accept", "low acceptance streak (%d) - resetting ngram_mod\n", .{sinfo.n_low});
                    }

                    self.mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

/// Ports `common_speculative_impl_ngram_cache` (speculative.cpp:2732
/// @171527522): the three-level n-gram cache -- context, dynamic, static.
pub const NgramCache = struct {
    params: mod.params.SpeculativeNgramCache,

    n_draft: u16,

    sinfos: []SeqInfo,

    /// Ports `seq_info` (speculative.cpp:2737 @171527522), a member of
    /// `common_speculative_impl_ngram_cache`.
    const SeqInfo = struct {
        cache_size: usize = 0, // number of tokens in n-gram cache

        ngram_cache_context: mod.ngram_cache.Cache,
        ngram_cache_dynamic: mod.ngram_cache.Cache,
        ngram_cache_static: mod.ngram_cache.Cache,
    };

    /// Ports `common_speculative_impl_ngram_cache` (speculative.cpp:2747
    /// @171527522), the constructor: each sequence gets a copy of the
    /// static and dynamic caches the paths name; a dynamic cache that does
    /// not exist yet starts empty, and the destructor creates it.
    fn init(base: *const Base, params: *const mod.params.Speculative, n_draft: u16) NgramCache {
        const func = "common_speculative_impl_ngram_cache";
        const path_static = params.ngram_cache.lookup_cache_static;
        const path_dynamic = params.ngram_cache.lookup_cache_dynamic;
        spcTrc(func, "%s", .{@as([*:0]const u8, "adding speculative implementation 'ngram-cache'\n")});
        const ps = std.heap.c_allocator.dupeSentinel(u8, if (path_static.len == 0) "none" else path_static, 0) catch oom();
        defer std.heap.c_allocator.free(ps);
        const pd = std.heap.c_allocator.dupeSentinel(u8, if (path_dynamic.len == 0) "none" else path_dynamic, 0) catch oom();
        defer std.heap.c_allocator.free(pd);
        spcTrc(func, "- n_draft=%d, cache_static=%s, cache_dynamic=%s\n", .{ @as(c_int, n_draft), ps.ptr, pd.ptr });

        const sinfos = std.heap.c_allocator.alloc(SeqInfo, base.n_seq) catch oom();
        for (sinfos) |*si| si.* = .{
            .ngram_cache_context = mod.ngram_cache.Cache.init(std.heap.c_allocator) catch oom(),
            .ngram_cache_dynamic = mod.ngram_cache.Cache.init(std.heap.c_allocator) catch oom(),
            .ngram_cache_static = mod.ngram_cache.Cache.init(std.heap.c_allocator) catch oom(),
        };

        if (path_static.len != 0) {
            const path = std.heap.c_allocator.dupeSentinel(u8, path_static, 0) catch oom();
            defer std.heap.c_allocator.free(path);
            var loaded = mod.ngram_cache.load(std.heap.c_allocator, path) catch |e| switch (e) {
                error.OpenFailed => {
                    spcErr(func, "failed to open static lookup cache: %s\n", .{path.ptr});
                    _ = llama.impl.llama_c.ggml_abort("speculative.cpp", 2774, "Couldn't read static lookup cache");
                    unreachable;
                },
                error.OutOfMemory => oom(),
            };
            defer mod.ngram_cache.deinitCache(&loaded);
            for (sinfos) |*si| {
                mod.ngram_cache.deinitCache(&si.ngram_cache_static);
                si.ngram_cache_static = mod.ngram_cache.cloneCache(std.heap.c_allocator, &loaded) catch oom();
            }
        }

        if (path_dynamic.len != 0) {
            const path = std.heap.c_allocator.dupeSentinel(u8, path_dynamic, 0) catch oom();
            defer std.heap.c_allocator.free(path);
            if (mod.ngram_cache.load(std.heap.c_allocator, path)) |loaded_cache| {
                var loaded = loaded_cache;
                defer mod.ngram_cache.deinitCache(&loaded);
                for (sinfos) |*si| {
                    mod.ngram_cache.deinitCache(&si.ngram_cache_dynamic);
                    si.ngram_cache_dynamic = mod.ngram_cache.cloneCache(std.heap.c_allocator, &loaded) catch oom();
                }
            } else |e| switch (e) {
                error.OpenFailed => {
                    // std::filesystem::exists: ENOENT and ENOTDIR are an answer, any other errno an error
                    const enoent = 2;
                    const enotdir = 20;
                    var info: stdlib.fs.Info = undefined;
                    const errno = stdlib.fs.statErrno(path, true, &info);
                    if (errno == enoent or errno == enotdir) {
                        // missing file is created on destruction
                        spcWrn(func, "dynamic lookup cache file does not exist: %s, starting with empty cache\n", .{path.ptr});
                    } else {
                        spcErr(func, "failed to open dynamic lookup cache: %s\n", .{path.ptr});
                        _ = llama.impl.llama_c.ggml_abort("speculative.cpp", 2794, "Couldn't read dynamic lookup cache");
                        unreachable;
                    }
                },
                error.OutOfMemory => oom(),
            }
        }

        return .{ .params = params.ngram_cache, .n_draft = n_draft, .sinfos = sinfos };
    }

    /// Ports the destructor of `common_speculative_impl_ngram_cache` (speculative.cpp:2800
    /// @171527522): the sequences' contexts merged into the dynamic cache,
    /// which is saved, when a path names it.
    fn deinit(self: *NgramCache) void {
        if (self.params.lookup_cache_dynamic.len != 0 and self.sinfos.len != 0) {
            const dynamic_cache = &self.sinfos[0].ngram_cache_dynamic;
            for (self.sinfos) |*si| {
                mod.ngram_cache.merge(dynamic_cache, &si.ngram_cache_context) catch oom();
            }

            const path = std.heap.c_allocator.dupeSentinel(u8, self.params.lookup_cache_dynamic, 0) catch oom();
            defer std.heap.c_allocator.free(path);
            spcInf("~common_speculative_impl_ngram_cache", "saving dynamic lookup cache at %s\n", .{path.ptr});
            mod.ngram_cache.save(dynamic_cache, path);
        }

        for (self.sinfos) |*si| {
            mod.ngram_cache.deinitCache(&si.ngram_cache_context);
            mod.ngram_cache.deinitCache(&si.ngram_cache_dynamic);
            mod.ngram_cache.deinitCache(&si.ngram_cache_static);
        }
        std.heap.c_allocator.free(self.sinfos);
    }

    /// Ports `begin` (speculative.cpp:2814 @171527522).
    fn begin(self: *NgramCache, _: *Base, seq_id: llama.impl.llama_c.llama_seq_id, _: []const llama.impl.llama_c.llama_token) void {
        self.sinfos[@intCast(seq_id)].cache_size = 0;
    }

    /// Ports `draft_one` (speculative.cpp:2818 @171527522), a member of
    /// `common_speculative_impl_ngram_cache`.
    fn draftOne(self: *NgramCache, seq_id: usize, dparams: *DraftParams) void {
        const sinfo = &self.sinfos[seq_id];
        const result = dparams.result.?;

        const prompt = dparams.prompt;

        var inp: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
        defer inp.deinit(std.heap.c_allocator);
        inp.ensureTotalCapacity(std.heap.c_allocator, prompt.len + 1) catch oom();
        inp.appendSliceAssumeCapacity(prompt);
        inp.appendAssumeCapacity(dparams.id_last);

        if (sinfo.cache_size < inp.items.len) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            mod.ngram_cache.update(&sinfo.ngram_cache_context, mod.ngram_cache.ngram_min, mod.ngram_cache.ngram_max, inp.items, @intCast(inp.items.len - sinfo.cache_size), false) catch oom();
            sinfo.cache_size = inp.items.len;
        }

        result.append(std.heap.c_allocator, dparams.id_last) catch oom();

        mod.ngram_cache.draft(inp.items, result, std.heap.c_allocator, self.n_draft, mod.ngram_cache.ngram_min, mod.ngram_cache.ngram_max, &sinfo.ngram_cache_context, &sinfo.ngram_cache_dynamic, &sinfo.ngram_cache_static) catch oom();

        if (result.items.len > 0) {
            // delete first token in result (which is the id_last token)
            _ = result.orderedRemove(0);
        }
    }

    /// Ports `process` (speculative.cpp:2857 @171527522): nothing to do.
    fn process(_: *NgramCache, _: *Base, _: *const mod.common.Batch) bool {
        return true;
    }

    /// Ports `draft` (speculative.cpp:2862 @171527522).
    fn draft(self: *NgramCache, base: *Base, dparams: []DraftParams) void {
        std.debug.assert(dparams.len == base.n_seq);
        for (dparams, 0..) |*dp, s| {
            if (!dp.drafting) continue;
            self.draftOne(s, dp);
        }
    }

    /// Ports `accept` (speculative.cpp:2875 @171527522): nothing to do.
    fn accept(_: *NgramCache, _: *Base, _: llama.impl.llama_c.llama_seq_id, _: u16, _: bool) void {}
};

// -----------------------------------------------------------------------------
// the driver

/// One drafter: the C++'s `common_speculative_impl` subclasses as a tagged
/// union, its virtual calls as `switch`es.
pub const Impl = struct {
    base: Base,
    kind: Kind,

    pub const Kind = union(enum) {
        draft_simple: mod.speculative_draft.DraftSimple,
        eagle3: mod.speculative_draft.Eagle3,
        dflash: mod.speculative_draft.DFlash,
        mtp: mod.speculative_draft.Mtp,
        ngram_simple: NgramSimple,
        ngram_map_k: NgramMapK,
        ngram_mod: NgramMod,
        ngram_cache: NgramCache,
    };

    fn destroy(self: *Impl) void {
        switch (self.kind) {
            inline else => |*k| k.deinit(),
        }
        self.base.n_acc_tokens_per_pos.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    fn begin(self: *Impl, seq_id: llama.impl.llama_c.llama_seq_id, prompt: []const llama.impl.llama_c.llama_token) void {
        switch (self.kind) {
            inline else => |*k| k.begin(&self.base, seq_id, prompt),
        }
    }

    fn process(self: *Impl, batch: *const mod.common.Batch) bool {
        return switch (self.kind) {
            inline else => |*k| k.process(&self.base, batch),
        };
    }

    fn draft(self: *Impl, dparams: []DraftParams) void {
        switch (self.kind) {
            inline else => |*k| k.draft(&self.base, dparams),
        }
    }

    fn accept(self: *Impl, seq_id: llama.impl.llama_c.llama_seq_id, n_accepted: u16, is_other: bool) void {
        switch (self.kind) {
            inline else => |*k| k.accept(&self.base, seq_id, n_accepted, is_other),
        }
    }

    /// `get_state` (speculative.cpp:216 @171527522): only EAGLE3 and MTP
    /// have one.
    fn getState(self: *Impl, seq_id: llama.impl.llama_c.llama_seq_id, data: *std.ArrayList(u8)) bool {
        return switch (self.kind) {
            .eagle3 => |*k| k.getState(&self.base, seq_id, data),
            .mtp => |*k| k.getState(&self.base, seq_id, data),
            else => false,
        };
    }

    /// `set_state` (speculative.cpp:217 @171527522).
    fn setState(self: *Impl, seq_id: llama.impl.llama_c.llama_seq_id, data: []const u8) void {
        switch (self.kind) {
            .eagle3 => |*k| k.setState(&self.base, seq_id, data),
            .mtp => |*k| k.setState(&self.base, seq_id, data),
            else => {},
        }
    }
};

/// Ports `common_speculative` (speculative.cpp:2880 @171527522).
pub const Speculative = struct {
    dparams: []DraftParams,

    // list of implementations to use and their states
    impls: []*Impl,

    // which implementaion was used for a given seq_id
    impl_last: []?*Impl,

    synth_probs: std.ArrayList(f64) = .empty,
};

/// Ports `get_common_ngram_map` (speculative.cpp:2892 @171527522).
fn getCommonNgramMap(t: mod.params.SpeculativeType, config: mod.params.SpeculativeNgramMap) mod.ngram_map.Map {
    const size_key = config.size_n;
    const size_value = config.size_m;
    const key_only = t == .ngram_map_k;
    const min_hits = config.min_hits;

    return mod.ngram_map.Map.init(std.heap.c_allocator, size_key, size_value, key_only, min_hits) catch oom();
}

/// Ports `create_state_ngram_cache` (speculative.cpp:2903 @171527522).
fn createStateNgramCache(base: *const Base, params: *const mod.params.Speculative) NgramCache {
    const n_draft: u16 = 8; // TODO get from config?

    return NgramCache.init(base, params, n_draft);
}

/// Ports `common_speculative_type_name_str` (speculative.cpp:2911
/// @171527522): the types, comma-separated.
///
/// Return: the text, the allocator's.
pub fn typeNameStr(a: std.mem.Allocator, types: []const mod.params.SpeculativeType) ![:0]u8 {
    var result: std.ArrayList(u8) = .empty;
    for (types, 0..) |t, i| {
        if (i > 0) try result.append(a, ',');
        try result.appendSlice(a, typeToStr(t));
    }
    return result.toOwnedSliceSentinel(a, 0);
}

/// Ports `common_speculative_all_types_str` (speculative.cpp:2923
/// @171527522): every type, `none` included, comma-separated.
pub fn allTypesStr() [:0]const u8 {
    return comptime blk: {
        var s: [:0]const u8 = "";
        const info = @typeInfo(mod.params.SpeculativeType).@"enum";
        for (info.field_names, info.field_values, 0..) |name, value, i| {
            if (std.mem.eql(u8, name, "count")) continue;
            s = s ++ (if (i > 0) "," else "") ++ typeToStr(@fromBackingInt(@intCast(value)));
        }
        break :blk s;
    };
}

/// Ports `common_speculative_type_to_str` (speculative.cpp:2935 @171527522).
pub fn typeToStr(t: mod.params.SpeculativeType) [:0]const u8 {
    return switch (t) {
        .none => "none",
        .draft_simple => "draft-simple",
        .draft_eagle3 => "draft-eagle3",
        .draft_mtp => "draft-mtp",
        .draft_dflash => "draft-dflash",
        .draft_dspark => "draft-dspark",
        .draft_dflash2 => "draft-dflash2",
        .draft_lilicorr => "draft-lilicorr",
        .ngram_simple => "ngram-simple",
        .ngram_map_k => "ngram-map-k",
        .ngram_map_k4v => "ngram-map-k4v",
        .ngram_mod => "ngram-mod",
        .ngram_cache => "ngram-cache",
        .count => "unknown",
    };
}

/// Ports `common_speculative_types_from_names` (speculative.cpp:2954
/// @171527522): `none` anywhere means `{ none }`; an unknown name throws
/// `std::invalid_argument`.
///
/// Return: the types, the allocator's.
pub fn typesFromNames(a: std.mem.Allocator, names: []const []const u8) ![]mod.params.SpeculativeType {
    var types: std.ArrayList(mod.params.SpeculativeType) = .empty;
    errdefer types.deinit(a);
    try types.ensureTotalCapacity(a, names.len);

    for (names) |nm| {
        if (findType(nm)) |t| {
            if (t == .none) {
                types.deinit(a);
                return a.dupe(mod.params.SpeculativeType, &.{.none});
            }
            types.appendAssumeCapacity(t);
            continue;
        }
        mod.arg.setWhat("unknown speculative type: %.*s", .{ @as(c_int, @intCast(nm.len)), nm.ptr });
        return error.InvalidArgument;
    }

    return types.toOwnedSlice(a);
}

/// Ports `common_speculative_type_from_name` (speculative.cpp:2973
/// @171527522).
///
/// Return: the type, or `.count` for an unknown name.
pub fn typeFromName(name: []const u8) mod.params.SpeculativeType {
    return findType(name) orelse .count;
}

/// Ports `common_speculative_types_from_gguf` (speculative.cpp:2981
/// @171527522): the speculative type a draft model's metadata implies --
/// MTP for a model with next-token prediction layers, DFlash for any
/// `dflash` model (the head of the loaded draft picks the driver) -- or
/// none.
///
/// Return: the types, the allocator's; empty when unknown.
pub fn typesFromGguf(a: std.mem.Allocator, path: [:0]const u8) ![]mod.params.SpeculativeType {
    const gguf_ctx = llama.impl.llama_c.gguf_init_from_file(path.ptr, .{ .no_alloc = true, .ctx = null }) orelse return a.alloc(mod.params.SpeculativeType, 0);
    defer llama.impl.llama_c.gguf_free(gguf_ctx);

    const arch_id = llama.impl.llama_c.gguf_find_key(gguf_ctx, "general.architecture");
    if (arch_id < 0 or llama.impl.llama_c.gguf_get_kv_type(gguf_ctx, arch_id) != llama.impl.llama_c.GGUF_TYPE_STRING) return a.alloc(mod.params.SpeculativeType, 0);

    const arch = std.mem.span(llama.impl.llama_c.gguf_get_val_str(gguf_ctx, arch_id));
    if (!std.mem.eql(u8, arch, "dflash")) {
        const key = try std.fmt.allocPrintSentinel(a, "{s}.block_count", .{arch}, 0);
        defer a.free(key);
        const block_count = llama.impl.llama_c.gguf_get_val_u32(gguf_ctx, llama.impl.llama_c.gguf_find_key(gguf_ctx, key.ptr));

        const name = try std.fmt.allocPrintSentinel(a, "blk.{d}.nextn.eh_proj.weight", .{block_count -% 1}, 0);
        defer a.free(name);
        if (llama.impl.llama_c.gguf_find_tensor(gguf_ctx, name.ptr) >= 0) return a.dupe(mod.params.SpeculativeType, &.{.draft_mtp});

        return a.alloc(mod.params.SpeculativeType, 0);
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const t: mod.params.SpeculativeType = .draft_dflash;

    spcInf("common_speculative_types_from_gguf", "auto-detected speculative type '%s' from the draft model metadata\n", .{typeToStr(t).ptr});

    return a.dupe(mod.params.SpeculativeType, &.{t});
}

/// Ports `common_get_enabled_speculative_configs` (speculative.cpp:3016
/// @171527522): the types as a bit set.
fn getEnabledConfigs(configs: []const mod.params.SpeculativeType) u32 {
    var result: u32 = 0;
    for (configs) |t| result |= @as(u32, 1) << @intCast(@backingInt(t));
    return result;
}

/// Ports `common_speculative_n_max` (speculative.cpp:3024 @171527522), the
/// overload over parameters: the longest draft any configured type asks for.
pub fn nMaxParams(spec: *const mod.params.Speculative) i32 {
    var n_max: i32 = 0;

    for (spec.types.items) |t| {
        switch (t) {
            .draft_simple, .draft_eagle3, .draft_mtp, .draft_dflash, .draft_dspark, .draft_dflash2, .draft_lilicorr => n_max = @max(n_max, @max(0, spec.draft.n_max)),
            .ngram_simple => n_max = @max(n_max, @as(i32, spec.ngram_simple.size_m)),
            .ngram_map_k => n_max = @max(n_max, @as(i32, spec.ngram_map_k.size_m)),
            .ngram_map_k4v => n_max = @max(n_max, @as(i32, spec.ngram_map_k4v.size_m)),
            .ngram_mod => n_max = @max(n_max, @max(0, spec.ngram_mod.n_max)),
            .ngram_cache => n_max = @max(n_max, 8),
            .none, .count => {},
        }
    }

    return n_max;
}

/// Ports `common_speculative_n_max` (speculative.cpp:3062 @171527522), the
/// overload over a context: the longest draft any drafter will produce.
pub fn nMax(spec: ?*const Speculative) i32 {
    var n_max: i32 = 0;

    const s = spec orelse return n_max;

    for (s.impls) |impl| n_max = @max(n_max, @max(0, impl.base.n_max));

    return n_max;
}

/// Ports `common_speculative_synth_rates_resolve` (speculative.cpp:3076
/// @171527522): the unconditional synthetic acceptance rates, given as a
/// list or solved from a mean length by bisection.
///
/// Return: the rates, the allocator's; empty when synthetic acceptance is
/// off.
pub fn synthRatesResolve(a: std.mem.Allocator, spec: *const mod.params.Speculative, n_max: i32) InitError![]f64 {
    const has_length = spec.synth_len != -1.0;
    const has_rates = spec.synth_rates.items.len != 0;

    if (!has_length and !has_rates) return a.alloc(f64, 0);
    if (has_length and has_rates) return throwInvalid("synthetic acceptance length and rates are mutually exclusive", .{});

    if (n_max <= 0) return throwInvalid("synthetic acceptance requires at least one speculative token", .{});

    if (has_rates) {
        const rates = spec.synth_rates.items;
        if (rates.len != @as(usize, @intCast(n_max))) {
            return throwInvalid("synthetic acceptance rates must contain %d values, got %zu", .{ n_max, rates.len });
        }

        for (rates, 0..) |r, i| {
            if (!std.math.isFinite(r) or r < 0.0 or r > 1.0) {
                return throwInvalid("synthetic acceptance rates must be finite and within [0, 1]", .{});
            }
            if (i > 0 and r > rates[i - 1]) {
                return throwInvalid("synthetic acceptance rates must be monotonically non-increasing", .{});
            }
        }

        return a.dupe(f64, rates);
    }

    const length = spec.synth_len;
    const length_max = @as(f64, @floatFromInt(n_max)) + 1.0;
    if (!std.math.isFinite(length) or length < 1.0 or length > length_max) {
        return throwInvalid("synthetic acceptance length must be finite and within [1, %.0f]", .{length_max});
    }

    var p: f64 = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        var p_min: f64 = 0.0;
        var p_max: f64 = 1.0;
        for (0..32) |_| {
            const p_mid = 0.5 * (p_min + p_max);
            var sum: f64 = 0.0;
            var term = p_mid;
            var j: i32 = 0;
            while (j < n_max) : (j += 1) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    const rates = try a.alloc(f64, @intCast(n_max));
    var rate = p;
    for (rates) |*r| {
        r.* = rate;
        rate *= p;
    }

    return rates;
}

/// Ports `common_speculative_get_synth_probs` (speculative.cpp:3152
/// @171527522): the conditional synthetic acceptance probabilities.
///
/// Return: borrowed from `spec`.
pub fn getSynthProbs(spec: ?*const Speculative) []const f64 {
    assertC(spec != null, 3153, "spec");
    return spec.?.synth_probs.items;
}

/// Ports `common_base_params_to_speculative` (speculative.cpp:3157
/// @171527522): the parameters a draft model and its context load with.
///
/// Return: a copy of `params`; its lists are shared with `params`.
pub fn baseParamsToSpeculative(params: *const mod.params.Params) mod.params.Params {
    const has_draft = params.speculative.hasDft();

    const params_spec = &params.speculative.draft;
    var result = params.*;

    result.embedding = false;
    result.pooling_type = llama.impl.llama_c.LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (params_spec.devices.items.len != 0) result.devices = params_spec.devices;
        result.model = params_spec.mparams;
        result.n_gpu_layers = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        var n_devs: usize = 0;
        for (params_spec.devices.items) |d| {
            if (d != null) n_devs += 1;
        }
        if (n_devs == 1) result.split_mode = llama.impl.llama_c.LLAMA_SPLIT_MODE_LAYER;

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k = params_spec.cache_type_k;
    result.cache_type_v = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    var has_block_draft = false;
    for (params.speculative.types.items) |t| {
        if (t == .draft_dflash or
            t == .draft_dspark or
            t == .draft_dflash2 or
            t == .draft_lilicorr) has_block_draft = true;
    }
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const per_seq: i32 = @max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) result.n_outputs_max_per_seq = per_seq;
    }

    return result;
}

/// Ports `common_speculative_init_result` (speculative.h:111 @171527522):
/// the draft model and context, owned. The context frees first, as the
/// C++'s member order decides.
pub const InitResult = struct {
    model_: ?*llama.impl.llama_c.llama_model = null,
    context_: ?*llama.impl.llama_c.llama_context = null,

    /// Ports `common_speculative_init_result` (speculative.cpp:3233
    /// @171527522), the constructor: a draft model and its context, or an
    /// MTP context over the target model.
    pub fn init(params: *mod.params.Params, model_tgt: ?*llama.impl.llama_c.llama_model, ctx_tgt: ?*llama.impl.llama_c.llama_context) !InitResult {
        const func: [*:0]const u8 = "common_speculative_init_result";
        var self: InitResult = .{};
        const has_draft = params.speculative.hasDft();
        var spec_mtp = false;
        for (params.speculative.types.items) |t| {
            if (t == .draft_mtp) spec_mtp = true;
        }

        const mparams = mod.common.modelParamsToLlama(params);
        var cparams = mod.common.contextParamsToLlama(params);

        if (spec_mtp) cparams.ctx_type = llama.impl.llama_c.LLAMA_CONTEXT_TYPE_MTP;

        // the draft context holds as many tokens per sequence as the target context
        cparams.n_ctx = llama.api.context.llama_n_ctx(ctx_tgt);

        // note: for small models maybe we can set this to the maximum possible draft from all speculative types
        //       the extra memory for small models is likely negligible?
        cparams.n_rs_seq = 0;
        cparams.ctx_other = ctx_tgt;

        if (has_draft) {
            const model_path = try std.heap.c_allocator.dupeSentinel(u8, params.speculative.draft.mparams.path, 0);
            defer std.heap.c_allocator.free(model_path);
            mod.log.inf("%s: loading draft model '%s'\n", .{ func, model_path.ptr });

            var paths_arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
            defer paths_arena.deinit();
            const paths = try mod.common.modelPaths(paths_arena.allocator(), &params.speculative.draft.mparams);
            const model_dft = mod.common.modelLoad(paths, mparams) orelse {
                mod.log.err("%s: failed to load draft model, '%s'\n", .{ func, model_path.ptr });
                return self;
            };

            self.model_ = model_dft;

            const ctx_dft = llama.api.context.llama_init_from_model(model_dft, cparams) orelse {
                mod.log.err("%s: failed to create MTP context\n", .{func});
                return self;
            };

            self.context_ = ctx_dft;
        } else if (spec_mtp) {
            const model_path = try std.heap.c_allocator.dupeSentinel(u8, params.model.path, 0);
            defer std.heap.c_allocator.free(model_path);

            mod.log.inf("%s: creating MTP draft context against the target model '%s'\n", .{ func, model_path.ptr });

            const ctx_dft = llama.api.context.llama_init_from_model(model_tgt, cparams) orelse {
                mod.log.err("%s: failed to create MTP context\n", .{func});
                return self;
            };

            self.context_ = ctx_dft;
        }
        return self;
    }

    /// Ports the destructor of `common_speculative_init_result`
    /// (speculative.cpp:3293 @171527522): context, then model.
    pub fn deinit(self: *InitResult) void {
        if (self.context_) |ctx| llama.api.context.llama_free(ctx);
        if (self.model_) |m| llama.api.model.llama_model_free(m);
        self.* = .{};
    }

    /// Ports `model` (speculative.cpp:3295 @171527522), a member of
    /// `common_speculative_init_result`.
    pub fn model(self: *const InitResult) ?*llama.impl.llama_c.llama_model {
        return self.model_;
    }

    /// Ports `context` (speculative.cpp:3299 @171527522), a member of
    /// `common_speculative_init_result`.
    pub fn context(self: *const InitResult) ?*llama.impl.llama_c.llama_context {
        return self.context_;
    }
};

/// Ports `common_speculative_init_from_params` (speculative.cpp:3303
/// @171527522).
pub fn initFromParams(params: *mod.params.Params, model_tgt: ?*llama.impl.llama_c.llama_model, ctx_tgt: ?*llama.impl.llama_c.llama_context) !InitResult {
    return InitResult.init(params, model_tgt, ctx_tgt);
}

/// Ports `common_speculative_output_limits` (speculative.h:40 @171527522).
pub const OutputLimits = struct {
    total: i32,
    per_seq: i32,
};

/// Ports `common_speculative_get_output_limits` (speculative.cpp:3307
/// @171527522): how many outputs a batch and a sequence need when every
/// sequence verifies a draft of `n_draft`.
pub fn getOutputLimits(n_batch: i32, n_parallel: i32, n_draft: i32) OutputLimits {
    const per_seq: i64 = 1 + @as(i64, @max(0, n_draft));
    const total: i64 = @as(i64, n_parallel) * per_seq;

    return .{
        .total = @truncate(@min(@as(i64, n_batch), total)),
        .per_seq = @truncate(@min(@as(i64, n_batch), per_seq)),
    };
}

/// Ports `common_speculative_init` (speculative.cpp:3320 @171527522): every
/// configured drafter, in order of preference -- the n-gram ones first,
/// then those that run a model -- and the synthetic acceptance rates. The
/// DFlash family types share one draft context: at most one is accepted,
/// and the head of the loaded draft picks the driver.
///
/// Return: the context, freed with `free`; null when no drafter applies.
pub fn init(params: *mod.params.Speculative, n_seq: u32) InitError!?*Speculative {
    const func = "common_speculative_init";
    // Compute the implementations to use based on the config and their order of preference
    var configs: std.ArrayList(mod.params.SpeculativeType) = .empty; // list of speculative configs to try
    defer configs.deinit(std.heap.c_allocator);
    {
        const enabled_configs = getEnabledConfigs(params.types.items);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const dflash_configs = enabled_configs & ((@as(u32, 1) << @backingInt(mod.params.SpeculativeType.draft_dflash)) | (@as(u32, 1) << @backingInt(mod.params.SpeculativeType.draft_dspark)) |
            (@as(u32, 1) << @backingInt(mod.params.SpeculativeType.draft_dflash2)) | (@as(u32, 1) << @backingInt(mod.params.SpeculativeType.draft_lilicorr)));
        if (dflash_configs & (dflash_configs -% 1) != 0) {
            return throwRuntime("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        // when adding a new type - update here the logic above
        comptime std.debug.assert(@backingInt(mod.params.SpeculativeType.count) == 13);

        const has_ctx_dft = params.draft.ctx_dft != null;
        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        const order = [_]struct { mod.params.SpeculativeType, bool }{
            .{ .ngram_simple, true },
            .{ .ngram_map_k, true },
            .{ .ngram_map_k4v, true },
            .{ .ngram_mod, true },
            .{ .ngram_cache, true },
            .{ .draft_simple, true },
            .{ .draft_eagle3, has_ctx_dft },
            .{ .draft_mtp, has_ctx_dft },
            .{ .draft_dflash, has_ctx_dft },
            .{ .draft_dspark, has_ctx_dft },
            .{ .draft_dflash2, has_ctx_dft },
            .{ .draft_lilicorr, has_ctx_dft },
        };
        for (order) |o| {
            if (o[1] and (enabled_configs & (@as(u32, 1) << @intCast(@backingInt(o[0])))) != 0) try configs.append(std.heap.c_allocator, o[0]);
        }
    }

    var impls: std.ArrayList(*Impl) = .empty;
    errdefer {
        for (impls.items) |impl| impl.destroy();
        impls.deinit(std.heap.c_allocator);
    }

    for (configs.items) |t| {
        const impl = try std.heap.c_allocator.create(Impl);
        impl.base = .{ .type = t, .n_seq = n_seq, .n_max = 0 };
        var ok = true;
        defer if (!ok) std.heap.c_allocator.destroy(impl);
        errdefer ok = false;
        switch (t) {
            .none, .count => {
                std.heap.c_allocator.destroy(impl);
                continue;
            },
            .draft_simple => {
                impl.base.n_max = params.draft.n_max;
                impl.kind = .{ .draft_simple = try mod.speculative_draft.DraftSimple.init(&impl.base, params) };
            },
            .draft_eagle3 => {
                impl.base.n_max = params.draft.n_max;
                impl.kind = .{ .eagle3 = try mod.speculative_draft.Eagle3.init(&impl.base, params) };
            },
            .draft_mtp => {
                impl.base.n_max = params.draft.n_max;
                impl.kind = .{ .mtp = try mod.speculative_draft.Mtp.init(&impl.base, params) };
            },
            .draft_dflash, .draft_dspark, .draft_dflash2, .draft_lilicorr => {
                const type_model: mod.params.SpeculativeType = switch (llama.api.model.llama_model_dflash_variant(@ptrCast(llama.api.context.llama_get_model(params.draft.ctx_dft)))) {
                    llama.impl.llama_c.LLAMA_DFLASH_VARIANT_DFLASH => .draft_dflash,
                    llama.impl.llama_c.LLAMA_DFLASH_VARIANT_DFLASH2 => .draft_dflash2,
                    llama.impl.llama_c.LLAMA_DFLASH_VARIANT_DSPARK => .draft_dspark,
                    llama.impl.llama_c.LLAMA_DFLASH_VARIANT_LILICORR => .draft_lilicorr,
                    else => .none,
                };
                if (type_model == .none) {
                    return throwRuntimeFmt("--spec-type %s requires a DFlash draft model", .{typeToStr(t).ptr});
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (t != .draft_dflash and t != type_model) {
                    return throwRuntimeFmt("--spec-type %s does not match the draft model: use %s", .{ typeToStr(t).ptr, typeToStr(type_model).ptr });
                }

                // the implementation carries the type of the subclass upstream constructs
                impl.base.type = type_model;
                impl.base.n_max = params.draft.n_max;
                impl.kind = .{ .dflash = try mod.speculative_draft.DFlash.init(&impl.base, params, type_model) };
            },
            .ngram_simple => {
                var map = getCommonNgramMap(t, params.ngram_simple);
                defer map.deinit();

                const ngram_size_key = map.size_key;
                const mgram_size_value = map.size_value;

                const config_simple: mod.ngram_map.SimpleConfig = .{
                    .size_ngram = ngram_size_key,
                    .size_mgram = mgram_size_value,
                };
                impl.base.n_max = params.ngram_simple.size_m;
                impl.kind = .{ .ngram_simple = NgramSimple.init(params, config_simple) };
            },
            .ngram_map_k, .ngram_map_k4v => {
                var map = getCommonNgramMap(t, if (t == .ngram_map_k) params.ngram_map_k else params.ngram_map_k4v);
                defer map.deinit();
                impl.base.type = if (map.key_only) .ngram_map_k else .ngram_map_k4v;
                impl.base.n_max = map.size_value;
                impl.kind = .{ .ngram_map_k = NgramMapK.init(&impl.base, &map) };
            },
            .ngram_mod => {
                impl.base.n_max = params.ngram_mod.n_max;
                impl.kind = .{ .ngram_mod = NgramMod.init(&impl.base, params) };
            },
            .ngram_cache => {
                impl.base.n_max = 8;
                impl.kind = .{ .ngram_cache = createStateNgramCache(&impl.base, params) };
            },
        }
        try impls.append(std.heap.c_allocator, impl);
    }

    if (impls.items.len == 0) {
        spcTrc(func, "%s", .{@as([*:0]const u8, "no implementations specified for speculative decoding\n")});
        impls.deinit(std.heap.c_allocator);
        return null;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const uses_p_min = for (impls.items) |impl| {
        switch (impl.base.type) {
            .draft_dspark, .ngram_simple, .ngram_map_k, .ngram_map_k4v, .ngram_mod, .ngram_cache => {},
            else => break true,
        }
    } else false;

    if (params.draft.probabilistic and params.draft.p_min > 0.0 and uses_p_min) {
        mod.log.wrn("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n", .{ @as([*:0]const u8, func), @as(f64, params.draft.p_min) });
    }

    const result = try std.heap.c_allocator.create(Speculative);
    result.* = .{
        .dparams = try std.heap.c_allocator.alloc(DraftParams, n_seq),
        .impls = try impls.toOwnedSlice(std.heap.c_allocator),
        .impl_last = try std.heap.c_allocator.alloc(?*Impl, n_seq),
    };
    @memset(result.dparams, .{});
    @memset(result.impl_last, null);
    errdefer free(result);

    const n_max_configured = nMaxParams(params);
    const n_max_effective = nMax(result);
    const rates = try synthRatesResolve(std.heap.c_allocator, params, n_max_effective);
    defer std.heap.c_allocator.free(rates);

    var rates_str: std.ArrayList(u8) = .empty;
    defer rates_str.deinit(std.heap.c_allocator);
    try result.synth_probs.ensureTotalCapacity(std.heap.c_allocator, rates.len);
    var rate_prev: f64 = 1.0;
    var acceptance_length: f64 = 1.0;
    for (rates, 0..) |rate, i| {
        result.synth_probs.appendAssumeCapacity(if (rate_prev > 0.0) rate / rate_prev else 0.0);
        var buf: [64]u8 = undefined;
        const n = stdlib.libc.snprintf(&buf, buf.len, "%.6g", rate);
        if (i > 0) try rates_str.appendSlice(std.heap.c_allocator, ", ");
        try rates_str.appendSlice(std.heap.c_allocator, buf[0..@intCast(n)]);
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (result.synth_probs.items.len != 0) {
        spcWrn(func, "%s", .{@as([*:0]const u8, "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n")});
        if (n_max_effective != n_max_configured) {
            spcWrn(func, "synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n", .{ n_max_configured, n_max_effective });
        }
        try rates_str.append(std.heap.c_allocator, 0);
        spcInf(func, "synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n", .{ rates.len, acceptance_length, @as([*:0]const u8, @ptrCast(rates_str.items.ptr)) });
    }

    return result;
}

/// Ports `common_speculative_free` (speculative.cpp:3521 @171527522).
pub fn free(spec: ?*Speculative) void {
    const s = spec orelse return;

    for (s.impls) |impl| impl.destroy();
    std.heap.c_allocator.free(s.impls);
    std.heap.c_allocator.free(s.dparams);
    std.heap.c_allocator.free(s.impl_last);
    s.synth_probs.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(s);
}

/// Ports `common_speculative_get_draft_params` (speculative.cpp:3529
/// @171527522): the slot a caller fills before `draft`.
pub fn getDraftParams(spec: ?*Speculative, seq_id: llama.impl.llama_c.llama_seq_id) *DraftParams {
    assertC(spec != null, 3532, "spec");
    assertC(seq_id < @as(llama.impl.llama_c.llama_seq_id, @intCast(spec.?.dparams.len)), 3533, "seq_id < (llama_seq_id) spec->dparams.size()");

    return &spec.?.dparams[@intCast(seq_id)];
}

/// Ports `common_speculative_begin` (speculative.cpp:3538 @171527522):
/// optionally called once at the start of a generation.
pub fn begin(spec: ?*Speculative, seq_id: llama.impl.llama_c.llama_seq_id, prompt: []const llama.impl.llama_c.llama_token) void {
    const s = spec orelse return;

    for (s.impls) |impl| {
        const t0 = timeStart(!impl.base.gen_perf);
        impl.begin(seq_id, prompt);
        impl.base.n_call_begin += 1;
        timeEnd(t0, &impl.base.t_begin_us);
    }
}

/// Ports `common_speculative_process` (speculative.cpp:3550 @171527522):
/// the target's batch through every drafter that keeps state.
///
/// Return: false once one fails; the rest are skipped, as `&&` skips them.
pub fn process(spec: ?*Speculative, batch: *const mod.common.Batch) bool {
    var result = true;

    const s = spec orelse return result;

    for (s.impls) |impl| result = result and impl.process(batch);

    return result;
}

/// Ports `common_speculative_draft` (speculative.cpp:3564 @171527522): each
/// drafting sequence asks the drafters in order until one produces a draft.
pub fn draft(spec: ?*Speculative) void {
    const func = "common_speculative_draft";
    const s = spec orelse return;

    const dparams = s.dparams;

    {
        var n_drafting: c_int = 0;

        for (dparams) |*dp| {
            assertC(!dp.drafting or dp.result.?.items.len == 0, 3575, "!dp.drafting || dp.result->empty()");

            if (dp.drafting) n_drafting += 1;
        }

        if (n_drafting == 0) return;
    }

    for (s.impls) |impl| {
        {
            const t0 = timeStart(!impl.base.gen_perf);
            impl.draft(dparams);
            impl.base.n_call_draft += 1;
            timeEnd(t0, &impl.base.t_draft_us);
        }

        var n_drafting: c_int = 0;

        for (dparams, 0..) |*dp, seq_id| {
            if (!dp.drafting) continue;

            const result = dp.result.?;

            // a new draft has been sampled
            if (dp.drafting and result.items.len != 0) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (result.items.len != 0 and @as(i64, @intCast(result.items.len)) > dp.n_max) {
                        spcDbg(func, "truncating draft to %d tokens\n", .{dp.n_max});
                        result.shrinkRetainingCapacity(@intCast(dp.n_max));

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q) |q| {
                            if (q.items.len != 0) resizeCandidates(q, @intCast(dp.n_max));
                        }
                    }
                }

                if (result.items.len != 0) {
                    spcDbg(func, "called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n", .{ typeToStr(impl.base.type).ptr, dp.prompt.len, impl.base.n_call_draft, result.items.len });

                    // remember which implementation was used
                    s.impl_last[seq_id] = impl;

                    impl.base.n_gen_drafts += 1;
                    impl.base.n_gen_tokens += result.items.len;
                }
            }

            if (dp.drafting) n_drafting += 1;
        }

        if (n_drafting == 0) break;
    }

    // these sequences failed to generate a draft
    for (dparams) |*dp| {
        if (dp.drafting) dp.drafting = false;
    }
}

/// Ports `common_speculative_accept` (speculative.cpp:3654 @171527522):
/// `n_accepted` tokens of the last draft were accepted by the target.
pub fn accept(spec: *Speculative, seq_id: llama.impl.llama_c.llama_seq_id, n_accepted: u16) void {
    const impl = spec.impl_last[@intCast(seq_id)] orelse {
        assertC(n_accepted == 0, 3658, "n_accepted == 0");
        return;
    };

    {
        const t0 = timeStart(!impl.base.gen_perf);

        if (impl.base.n_acc_tokens_per_pos.items.len < n_accepted) {
            const old = impl.base.n_acc_tokens_per_pos.items.len;
            impl.base.n_acc_tokens_per_pos.resize(std.heap.c_allocator, n_accepted) catch oom();
            @memset(impl.base.n_acc_tokens_per_pos.items[old..], 0);
        }

        for (0..n_accepted) |i| impl.base.n_acc_tokens_per_pos.items[i] += 1;

        if (n_accepted > 0) {
            impl.base.n_acc_drafts += 1;
            impl.base.n_acc_tokens += n_accepted;
        }

        impl.accept(seq_id, n_accepted, false);
        impl.base.n_call_accept += 1;
        timeEnd(t0, &impl.base.t_accept_us);
    }

    // accept with the rest of the implementations, using is_other == true
    for (spec.impls) |impl_other| {
        if (impl_other != impl) impl_other.accept(seq_id, n_accepted, true);
    }
}

/// Ports `common_speculative_get_state` (speculative.cpp:3691 @171527522):
/// the first drafter's per-sequence state, if any has one.
///
/// Return: whether `data` was filled; grown with `c_allocator`.
pub fn getState(spec: ?*Speculative, seq_id: llama.impl.llama_c.llama_seq_id, data: *std.ArrayList(u8)) bool {
    const s = spec orelse return false;

    for (s.impls) |impl| {
        if (impl.getState(seq_id, data)) return true;
    }

    return false;
}

/// Ports `common_speculative_set_state` (speculative.cpp:3705 @171527522).
pub fn setState(spec: ?*Speculative, seq_id: llama.impl.llama_c.llama_seq_id, data: []const u8) void {
    const s = spec orelse return;

    for (s.impls) |impl| impl.setState(seq_id, data);
}

/// Ports `common_speculative_print_stats` (speculative.cpp:3715
/// @171527522): one line per drafter -- calls, drafts, tokens, the mean
/// accepted length, the acceptance rate per position, the time spent.
pub fn printStats(spec: ?*const Speculative) void {
    const s = spec orelse return;

    for (s.impls) |impl| {
        const b = &impl.base;
        var str_perf: std.ArrayList(u8) = .empty;
        defer str_perf.deinit(std.heap.c_allocator);
        if (b.gen_perf) {
            appendFmt(&str_perf, ", dur(b,g,a) = %.3f, ", .{@as(f64, @floatFromInt(b.t_begin_us)) / 1000.0});
            appendFmt(&str_perf, "%.3f, ", .{@as(f64, @floatFromInt(b.t_draft_us)) / 1000.0});
            appendFmt(&str_perf, "%.3f ms", .{@as(f64, @floatFromInt(b.t_accept_us)) / 1000.0});
        }

        var str_stats: std.ArrayList(u8) = .empty;
        defer str_stats.deinit(std.heap.c_allocator);
        if (b.n_call_accept > 0) {
            const mean = 1.0 + @as(f64, @floatFromInt(b.n_acc_tokens)) / @as(f64, @floatFromInt(b.n_call_accept));
            appendFmt(&str_stats, ", #mean acc len = %.2f, #acc rate/pos = (", .{mean});
            for (b.n_acc_tokens_per_pos.items, 0..) |n, i| {
                if (i > 0) str_stats.appendSlice(std.heap.c_allocator, ", ") catch oom();
                appendFmt(&str_stats, "%.3f", .{@as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(b.n_call_accept))});
            }
            str_stats.append(std.heap.c_allocator, ')') catch oom();
        }
        str_stats.append(std.heap.c_allocator, 0) catch oom();
        str_perf.append(std.heap.c_allocator, 0) catch oom();

        spcTrc("common_speculative_print_stats", "statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n", .{
            typeToStr(b.type).ptr,
            b.n_call_begin,
            b.n_call_draft,
            b.n_call_accept,
            b.n_gen_drafts,
            b.n_acc_drafts,
            b.n_gen_tokens,
            b.n_acc_tokens,
            @as([*:0]const u8, @ptrCast(str_stats.items.ptr)),
            @as([*:0]const u8, @ptrCast(str_perf.items.ptr)),
        });
    }
}

/// `oss << std::fixed << std::setprecision(n) << x`, which formats as
/// `printf`'s `%.nf` does.
fn appendFmt(out: *std.ArrayList(u8), comptime fmt: [*:0]const u8, args: anytype) void {
    var buf: [128]u8 = undefined;
    const n = @call(.auto, stdlib.libc.snprintf, .{ &buf, buf.len, fmt } ++ args);
    out.appendSlice(std.heap.c_allocator, buf[0..@min(@as(usize, @intCast(n)), buf.len - 1)]) catch oom();
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the type names round-trip and none ends a list" {
    try std.testing.expectEqual(mod.params.SpeculativeType.ngram_map_k4v, typeFromName("ngram-map-k4v"));
    try std.testing.expectEqual(mod.params.SpeculativeType.count, typeFromName("bogus"));
    try std.testing.expectEqualStrings("none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,draft-dspark,draft-dflash2,draft-lilicorr,ngram-simple,ngram-map-k,ngram-map-k4v,ngram-mod,ngram-cache", allTypesStr());
}

test "the output limits clamp to the batch" {
    const l = getOutputLimits(8, 4, 3);
    try std.testing.expectEqual(@as(i32, 8), l.total);
    try std.testing.expectEqual(@as(i32, 4), l.per_seq);
}

test "a synthetic length solves to rates that sum to it" {
    var p: mod.params.Speculative = .{};
    p.synth_len = 2.5;
    const rates = try synthRatesResolve(std.testing.allocator, &p, 4);
    defer std.testing.allocator.free(rates);
    var sum: f64 = 1.0;
    for (rates) |r| sum += r;
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), sum, 1e-6);
}
