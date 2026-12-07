//! Which prompt goes to which slot: the slots' prompt state, the prompt
//! cache, and slot selection.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/server/server-slot-sched.cpp` and
//! `llama.cpp/tools/server/server-slot-sched.h` at llama.cpp v1.1.0
//! (`171527522`): `server_prompt_reuse`, `server_prompt`,
//! `server_prompt_data`, `server_prompt_cache_state`, `server_prompt_cache`,
//! `server_slot_info`, `server_slot_plan` and `server_slot_sched`. Each
//! declaration names what it ports and the line it began at.
//!
//! # Ownership
//!
//! A `ServerPrompt` owns its tokens, a reference to each checkpoint
//! (`std::shared_ptr`, `task.CheckpointRef`) and its lora list (borrowed
//! adapter entries, as the C++'s vector copies them). The cache owns its
//! states; `SlotInfo` borrows a slot's prompt for one scheduling decision.

const std = @import("std");
const llama = @import("llama");
const mod = @import("module.zig");
const common_chat = @import("common_chat");
const tools_common = @import("tools_common");

const mib: f64 = 1024.0 * 1024.0;

/// Ports `SLT_TRC` and `SLT_INF` (server-common.h:30, 31 @171527522) over a
/// slot info: the message prefixed with the calling function's name, the
/// slot's id and its task's.
fn slt(comptime level: mod.common.SrvLevel, comptime func: []const u8, slot: *const SlotInfo, comptime fmt: []const u8, args: anytype) void {
    const f = "slot %12.*s: id %2d | task %d | " ++ fmt;
    const pre = .{ @as(c_int, 12), @as([*:0]const u8, func ++ ""), @as(c_int, slot.id), @as(c_int, if (slot.task) |t| t.id else -1) };
    switch (level) {
        .dbg => tools_common.log.dbg(f, pre ++ args),
        .trc => tools_common.log.trc(f, pre ++ args),
        .inf => tools_common.log.inf(f, pre ++ args),
        .wrn => tools_common.log.wrn(f, pre ++ args),
        .err => tools_common.log.err(f, pre ++ args),
    }
}

/// `(int) size_t`, as the C's casts truncate.
fn asInt(n: usize) c_int {
    return @truncate(@as(i64, @intCast(n)));
}

// -----------------------------------------------------------------------------
// server_prompt

/// Ports `server_prompt_reuse` (server-slot-sched.h:13 @171527522): what a
/// cached prompt can give to a new prompt.
pub const PromptReuse = struct {
    n_past: i32 = 0, // tokens to keep
    pos_next: llama.impl.llama_c.llama_pos = 0,

    /// restore this checkpoint first, null when the live state is used as
    /// it is. Borrowed from the prompt's `checkpoints`, valid until they
    /// change (the C++ holds a `shared_ptr`).
    ckpt: ?*const mod.task.PromptCheckpoint = null,
};

/// Ports `server_prompt` (server-slot-sched.h:21 @171527522): a prompt's
/// tokens, its checkpoints (`std::list`, kept in order) shared with the
/// prompt cache, and the lora config the tokens were processed with.
pub const ServerPrompt = struct {
    tokens: mod.tokens.ServerTokens,

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    checkpoints: std.ArrayList(*mod.task.CheckpointRef) = .empty,

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    lora: std.ArrayList(tools_common.params.LoraInfo) = .empty,

    /// Ports `clear` (server-slot-sched.h:31 @171527522): the lora config
    /// stays.
    pub fn clear(self: *ServerPrompt) void {
        self.tokens.clear();
        for (self.checkpoints.items) |ck| ck.release();
        self.checkpoints.clearRetainingCapacity();
    }

    /// Ports `n_tokens` (server-slot-sched.h:36 @171527522).
    pub fn nTokens(self: *const ServerPrompt) c_int {
        return asInt(self.tokens.size());
    }

    /// Ports `clone` (server-slot-sched.h:40 @171527522): the tokens copied,
    /// the checkpoints shared.
    ///
    /// Return: owned by the tokens' allocator.
    pub fn clone(self: *const ServerPrompt) common_chat.exception.Error!ServerPrompt {
        var out: ServerPrompt = .{ .tokens = try self.tokens.clone() };
        errdefer out.deinit();
        try out.checkpoints.ensureTotalCapacity(out.tokens.gpa, self.checkpoints.items.len);
        for (self.checkpoints.items) |ck| out.checkpoints.appendAssumeCapacity(ck.retain());
        try out.lora.appendSlice(out.tokens.gpa, self.lora.items);
        return out;
    }

    /// `lora = other`: the vector's copy assignment.
    pub fn setLora(self: *ServerPrompt, lora: []const tools_common.params.LoraInfo) common_chat.exception.Error!void {
        self.lora.clearRetainingCapacity();
        try self.lora.appendSlice(self.tokens.gpa, lora);
    }

    /// The destructor.
    pub fn deinit(self: *ServerPrompt) void {
        const gpa = self.tokens.gpa;
        for (self.checkpoints.items) |ck| ck.release();
        self.checkpoints.deinit(gpa);
        self.lora.deinit(gpa);
        self.tokens.deinit();
    }

    /// Ports `server_prompt`'s `get_reuse` (server-slot-sched.cpp:13
    /// @171527522): how much of this prompt a new one sharing `n_prefix`
    /// tokens with it keeps, and the checkpoint to restore first.
    ///
    /// Parameters:
    /// - `n_prefix`: tokens shared with the new prompt, must be > 0.
    /// - `has_new_tokens`: the new prompt is longer than `n_prefix`.
    /// - `n_swa`: 0 if a state must end right before the next token (no
    ///   SWA, or recurrent).
    /// - `pos_min`: min position of the live state.
    ///
    /// Return: `n_past == 0` without a checkpoint means that nothing can be
    /// reused; the checkpoint is borrowed from `checkpoints`.
    pub fn getReuse(self: *const ServerPrompt, n_prefix: i32, has_new_tokens: bool, n_swa: i32, pos_min: llama.impl.llama_c.llama_pos) PromptReuse {
        var res: PromptReuse = .{};
        res.n_past = n_prefix;
        res.pos_next = self.tokens.posNext(n_prefix);

        // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
        // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
        const pos_eval: llama.impl.llama_c.llama_pos = res.pos_next - @as(llama.impl.llama_c.llama_pos, if (has_new_tokens) 0 else 1);

        // a state or a checkpoint is useful when its pos_min is below this threshold
        const pos_min_thold: llama.impl.llama_c.llama_pos = @max(0, if (n_swa > 0) pos_eval - n_swa + 2 else pos_eval);

        if (pos_min < pos_min_thold) {
            return res;
        }

        // search for a context checkpoint
        var found: ?*const mod.task.PromptCheckpoint = null;
        var i = self.checkpoints.items.len;
        while (i > 0) {
            i -= 1;
            const cur = &self.checkpoints.items[i].ck;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            // (logged from std::find_if's lambda, whose __func__ is "operator()")
            mod.common.srv(.trc, "operator()", "checking checkpoint with [%d, %d] against %d...\n", .{ cur.pos_min, cur.pos_max, pos_min_thold });
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                continue;
            }
            if (cur.pos_min < pos_min_thold or cur.pos_min == 0) {
                found = cur;
                break;
            }
        }

        const cur = found orelse {
            res.n_past = 0;
            res.pos_next = 0;
            return res;
        };

        res.pos_next = @min(res.pos_next, @max(cur.pos_min + 1, cur.pos_max));
        res.n_past = @truncate(@as(i64, @intCast(@min(self.tokens.sizeUpToPos(res.pos_next), @as(usize, @bitCast(@as(i64, cur.n_tokens)))))));
        res.ckpt = cur;

        return res;
    }
};

/// Ports `server_prompt_data` (server-slot-sched.h:56 @171527522).
pub const PromptData = struct {
    main: []u8 = &.{},
    drft: []u8 = &.{},

    /// Ports `size` (server-slot-sched.h:60 @171527522).
    pub fn size(self: *const PromptData) usize {
        return self.main.len + self.drft.len;
    }
};

/// Ports `server_prompt_cache_state` (server-slot-sched.h:65 @171527522).
pub const PromptCacheState = struct {
    prompt: ServerPrompt,
    data: PromptData = .{},

    /// Ports `size` (server-slot-sched.h:69 @171527522).
    pub fn size(self: *const PromptCacheState) usize {
        var res = self.data.size();

        for (self.prompt.checkpoints.items) |ckpt| {
            res += ckpt.ck.size();
        }

        return res;
    }

    fn deinit(self: *PromptCacheState) void {
        const gpa = self.prompt.tokens.gpa;
        gpa.free(self.data.main);
        gpa.free(self.data.drft);
        self.prompt.deinit();
    }
};

/// Ports `server_prompt_cache` (server-slot-sched.h:80 @171527522): prompts
/// and their saved states, oldest first, under a byte and a token limit.
pub const PromptCache = struct {
    gpa: std.mem.Allocator,
    /// `std::list`: each state heap-allocated, so `alloc`'s pointer stays
    /// valid while others come and go.
    states: std.ArrayList(*PromptCacheState) = .empty,

    // in bytes, 0 = no limit
    limit_size: usize = 0,

    // in tokens, 0 = no limit
    limit_tokens: usize = 0,

    /// Ports the constructor of `server_prompt_cache` (server-slot-sched.h:81 @171527522).
    pub fn init(gpa: std.mem.Allocator, limit_size_mib: i32, limit_tokens: usize) PromptCache {
        return .{
            .gpa = gpa,
            .limit_size = 1024 * 1024 * @as(usize, @intCast(if (limit_size_mib < 0) 0 else limit_size_mib)),
            .limit_tokens = limit_tokens,
        };
    }

    /// The destructor: frees every state.
    pub fn deinit(self: *PromptCache) void {
        for (self.states.items) |s| self.destroyState(s);
        self.states.deinit(self.gpa);
    }

    fn destroyState(self: *PromptCache, s: *PromptCacheState) void {
        s.deinit();
        self.gpa.destroy(s);
    }

    fn popFront(self: *PromptCache) void {
        const s = self.states.orderedRemove(0);
        self.destroyState(s);
    }

    /// `states.pop_back()`: drops the newest state, the one `alloc` just made.
    pub fn popBack(self: *PromptCache) void {
        const s = self.states.pop() orelse return;
        self.destroyState(s);
    }

    /// Ports `server_prompt_cache`'s `size` (server-slot-sched.cpp:64 @171527522).
    pub fn size(self: *const PromptCache) usize {
        var res: usize = 0;

        for (self.states.items) |state| {
            res += state.size();
        }

        return res;
    }

    /// Ports `server_prompt_cache`'s `n_tokens` (server-slot-sched.cpp:74 @171527522).
    pub fn nTokens(self: *const PromptCache) usize {
        var res: usize = 0;

        for (self.states.items) |state| {
            res +%= @as(usize, @bitCast(@as(isize, state.prompt.nTokens())));
        }

        return res;
    }

    /// Ports `server_prompt_cache`'s `alloc` (server-slot-sched.cpp:84
    /// @171527522): room for a prompt's state, after dropping prompts it
    /// contains and the oldest ones over the size limit.
    ///
    /// Return: the new state, owned by the cache; null when the prompt is
    /// already cached, or too big, or memory ran out.
    pub fn alloc(self: *PromptCache, prompt: *const ServerPrompt, state_size_tgt: usize, state_size_dft: usize) common_chat.exception.Error!?*PromptCacheState {
        const func = "alloc";
        // first check if the current state is contained fully in the cache
        for (self.states.items) |s| {
            const cur_lcp_len = asInt(try s.prompt.tokens.getCommonPrefix(&prompt.tokens));

            if (cur_lcp_len == asInt(prompt.tokens.size()) and mod.common.areLoraEqual(s.prompt.lora.items, prompt.lora.items)) {
                mod.common.srv(.trc, func, "%s", .{@as([*:0]const u8, " - prompt is already in the cache, skipping\n")});
                return null;
            }
        }

        // calculate checkpoints size to see if it will fit with the prompt
        var checkpoints_size: usize = 0;
        for (prompt.checkpoints.items) |ckpt| {
            checkpoints_size += ckpt.ck.size();
        }

        const state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

        // skip over-limit entries to avoid disturbing the cache
        if (self.limit_size > 0 and state_size_new > self.limit_size) {
            mod.common.srv(.wrn, func, " - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n", .{ @as(f64, @floatFromInt(state_size_new)) / mib, @as(f64, @floatFromInt(self.limit_size)) / mib });
            return null;
        }

        // remove any cached prompts that are fully contained in the current prompt
        var i: usize = 0;
        while (i < self.states.items.len) {
            const s = self.states.items[i];
            const len = asInt(try s.prompt.tokens.getCommonPrefix(&prompt.tokens));

            if (len == asInt(s.prompt.tokens.size()) and mod.common.areLoraEqual(s.prompt.lora.items, prompt.lora.items)) {
                mod.common.srv(.trc, func, " - removing obsolete cached prompt with length %d\n", .{len});

                _ = self.states.orderedRemove(i);
                self.destroyState(s);
            } else {
                i += 1;
            }
        }

        if (self.limit_size > 0) {
            // make room before allocating the new vectors to avoid breaching the limit
            while (self.states.items.len != 0 and self.size() + state_size_new > self.limit_size) {
                mod.common.srv(.wrn, func, " - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n", .{@as(f64, @floatFromInt(self.states.items[0].size())) / mib});

                self.popFront();
            }
        }

        // check if we can allocate enough memory for the new state
        const state_data_tgt = self.gpa.alloc(u8, state_size_tgt) catch {
            return self.allocFailed();
        };
        const state_data_dft = self.gpa.alloc(u8, state_size_dft) catch {
            self.gpa.free(state_data_tgt);
            return self.allocFailed();
        };
        // common_state_data: left uninitialized, llama_state_seq_get_data_ext() fills it

        const st = self.gpa.create(PromptCacheState) catch |e| {
            self.gpa.free(state_data_tgt);
            self.gpa.free(state_data_dft);
            return e;
        };
        st.* = .{ .prompt = prompt.clone() catch |e| {
            self.gpa.destroy(st);
            self.gpa.free(state_data_tgt);
            self.gpa.free(state_data_dft);
            return e;
        }, .data = .{ .main = state_data_tgt, .drft = state_data_dft } };
        self.states.append(self.gpa, st) catch |e| {
            self.destroyState(st);
            return e;
        };

        return st;
    }

    /// The `std::bad_alloc` arm of `alloc`: shrink the limit to 40% of what
    /// is cached and trim.
    fn allocFailed(self: *PromptCache) ?*PromptCacheState {
        mod.common.srv(.err, "alloc", "failed to allocate memory for prompt cache state: %s\n", .{@as([*:0]const u8, "std::bad_alloc")});

        self.limit_size = @max(1, @as(usize, @intFromFloat(0.4 * @as(f64, @floatFromInt(self.size())))));

        mod.common.srv(.wrn, "alloc", " - cache size limit reduced to %.3f MiB\n", .{@as(f64, @floatFromInt(self.limit_size)) / mib});

        self.update();

        return null;
    }

    /// Ports `server_prompt_cache`'s `find_better` (server-slot-sched.cpp:167
    /// @171527522): the cached state that is a better starting point than
    /// `prompt` for `tokens_new` -- the most similar one that would also
    /// preserve the most context. The states made with another lora config
    /// than `lora_new` are skipped.
    ///
    /// Return: the state's index, null if none; `lcp` is its common prefix
    /// with `tokens_new`.
    pub fn findBetter(self: *const PromptCache, prompt: *const ServerPrompt, tokens_new: *const mod.tokens.ServerTokens, lora_new: []const tools_common.params.LoraInfo, lcp: *c_int) common_chat.exception.Error!?usize {
        const func = "find_better";
        // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
        const is_empty = prompt.tokens.empty() or mod.common.loraShouldClearCache(prompt.lora.items, lora_new);

        lcp.* = if (is_empty) 0 else asInt(try prompt.tokens.getCommonPrefix(tokens_new));

        var f_keep_best: f32 = if (is_empty) -1.0 else @as(f32, @floatFromInt(lcp.*)) / @as(f32, @floatFromInt(prompt.tokens.size())); // empty slot: any cache entry wins
        var f_sim_best: f32 = @as(f32, @floatFromInt(lcp.*)) / @as(f32, @floatFromInt(tokens_new.size()));

        mod.common.srv(.trc, func, " - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", .{ @as(f64, f_keep_best), @as(f64, f_sim_best) });

        var it_best: ?usize = null;

        // find the most similar cached prompt, that would also preserve the most context
        for (self.states.items, 0..) |s, idx| {
            if (mod.common.loraShouldClearCache(s.prompt.lora.items, lora_new)) {
                mod.common.srv(.trc, func, "   - prompt with length %7zu, skipping, other lora config\n", .{s.prompt.tokens.size()});
                continue;
            }

            const lcp_cur = asInt(try s.prompt.tokens.getCommonPrefix(tokens_new));

            const f_keep_cur = @as(f32, @floatFromInt(lcp_cur)) / @as(f32, @floatFromInt(s.prompt.tokens.size()));
            const f_sim_cur = @as(f32, @floatFromInt(lcp_cur)) / @as(f32, @floatFromInt(tokens_new.size()));

            mod.common.srv(.trc, func, "   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", .{ s.prompt.tokens.size(), lcp_cur, @as(f64, f_keep_cur), @as(f64, f_sim_cur) });

            // don't trash large prompts
            if (f_keep_cur < 0.25) {
                continue;
            }

            if (f_keep_best < f_keep_cur and f_sim_best < f_sim_cur) {
                f_keep_best = f_keep_cur;
                f_sim_best = f_sim_cur;
                lcp.* = lcp_cur;

                it_best = idx;
            }
        }

        if (it_best != null) {
            mod.common.srv(.trc, func, " - found better prompt with f_keep = %.3f, f_sim = %.3f\n", .{ @as(f64, f_keep_best), @as(f64, f_sim_best) });
        }

        return it_best;
    }

    /// Ports `server_prompt_cache`'s `has_better` (server-slot-sched.cpp:215 @171527522).
    pub fn hasBetter(self: *const PromptCache, prompt: *const ServerPrompt, tokens_new: *const mod.tokens.ServerTokens, lora_new: []const tools_common.params.LoraInfo) common_chat.exception.Error!bool {
        var lcp: c_int = 0;

        return (try self.findBetter(prompt, tokens_new, lora_new, &lcp)) != null;
    }

    /// Ports `server_prompt_cache`'s `load` (server-slot-sched.cpp:221
    /// @171527522): the result of `findBetter`, restored into `id_slot`
    /// and moved into `prompt`. A state that fails to restore stays in the
    /// cache.
    ///
    /// Return: false when a state failed to restore.
    pub fn load(self: *PromptCache, prompt: *ServerPrompt, tokens_new: *const mod.tokens.ServerTokens, lora_new: []const tools_common.params.LoraInfo, ctx_tgt: ?*llama.impl.llama_c.llama_context, ctx_dft: ?*llama.impl.llama_c.llama_context, id_slot: i32) common_chat.exception.Error!bool {
        const func = "load";
        var lcp_best: c_int = 0;

        const it_found = try self.findBetter(prompt, tokens_new, lora_new, &lcp_best);

        if (it_found) |bi| {
            const best = self.states.items[bi];
            const t_start = llama.impl.llama_c.ggml_time_us();

            {
                const data = best.data.main;

                const sz = data.len;
                const n = llama.api.state.llama_state_seq_set_data_ext(ctx_tgt, data.ptr, sz, id_slot, 0);
                if (n != sz) {
                    mod.common.srv(.err, func, "failed to restore state with size %zu\n", .{sz});

                    return false;
                }
            }

            {
                const data = best.data.drft;

                if (data.len != 0) {
                    tools_common.ggml.ggmlAssert(ctx_dft != null, "server-slot-sched.cpp", 248, "ctx_dft");

                    const sz = data.len;
                    const n = llama.api.state.llama_state_seq_set_data_ext(ctx_dft, data.ptr, sz, id_slot, 0);
                    if (n != sz) {
                        mod.common.srv(.wrn, func, "failed to restore state with size %zu\n", .{sz});

                        return false;
                    }
                }
            }

            mod.common.srv(.dbg, func, "%s", .{@as([*:0]const u8, "__TEST_TAG_PROMPT_CACHE_RESTORE__\n")});

            // the whole cached prompt is a prefix of the new one
            if (lcp_best == asInt(best.prompt.tokens.size())) {
                mod.common.srv(.dbg, func, "%s", .{@as([*:0]const u8, "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n")});
            }

            prompt.deinit();
            prompt.* = best.prompt;
            best.prompt = .{ .tokens = .{ .gpa = self.gpa } };

            _ = self.states.orderedRemove(bi);
            self.destroyState(best);

            mod.common.srv(.trc, func, "slot %d: prompt cache restore took %.2f ms\n", .{ id_slot, @as(f64, @floatFromInt(llama.impl.llama_c.ggml_time_us() - t_start)) / 1000.0 });
        }

        return true;
    }

    /// Ports `server_prompt_cache`'s `update` (server-slot-sched.cpp:277
    /// @171527522): drops the oldest prompts over the size limit, then over
    /// the token limit -- raised to what the size limit holds at the
    /// average size per token.
    pub fn update(self: *PromptCache) void {
        const func = "update";
        if (self.limit_size > 0) {
            while (self.states.items.len != 0 and self.size() > self.limit_size) {
                mod.common.srv(.wrn, func, " - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", .{@as(f64, @floatFromInt(self.states.items[0].size())) / mib});

                self.popFront();
            }
        }

        // average size per token
        const size_per_token: f32 = @max(1.0, @as(f32, @floatFromInt(self.size())) / @as(f32, @floatFromInt(@max(1, self.nTokens()))));

        // dynamically increase the token limit if it can fit in the memory limit
        const limit_tokens_cur: usize = if (self.limit_size > 0) @max(self.limit_tokens, @as(usize, @intFromFloat(@as(f32, @floatFromInt(self.limit_size)) / size_per_token))) else self.limit_tokens;

        if (self.limit_tokens > 0) {
            while (self.states.items.len != 0 and self.nTokens() > limit_tokens_cur) {
                mod.common.srv(.wrn, func, " - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n", .{ self.limit_tokens, limit_tokens_cur, @as(f64, @floatFromInt(self.states.items[0].size())) / mib });

                self.popFront();
            }
        }

        mod.common.srv(.trc, func, " - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n", .{ self.states.items.len, @as(f64, @floatFromInt(self.size())) / mib, @as(f64, @floatFromInt(self.limit_size)) / mib, self.limit_tokens, limit_tokens_cur });

        for (self.states.items) |state| {
            mod.common.srv(.trc, func, "   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n", .{ @as(*const anyopaque, state), state.prompt.nTokens(), state.prompt.checkpoints.items.len, @as(f64, @floatFromInt(state.size())) / mib });
        }
    }
};

// -----------------------------------------------------------------------------
// server_slot_sched

/// Ports `server_slot_info` (server-slot-sched.h:114 @171527522): what the
/// scheduler needs to know about a slot.
pub const SlotInfo = struct {
    id: c_int = -1,
    task: ?*const mod.task.Task = null, // only for logging

    is_processing: bool = false,
    t_last_used: i64 = -1,

    prompt: *const ServerPrompt,
};

/// Ports `server_slot_plan` (server-slot-sched.h:124 @171527522).
pub const SlotPlan = struct {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    id_slot: c_int = -1,

    // save the slot state to the prompt cache, then load the best match for the task
    update_cache: bool = false,
};

/// Ports `get_free_slot_infos` (server-slot-sched.cpp:314 @171527522): the
/// idle slots but `exclude_id_slot`, empty ones first, then the least
/// recently used, at most `n_slots_needed`.
///
/// Return: owned by `a`, pointing into `slots`.
fn getFreeSlotInfos(a: std.mem.Allocator, slots: []const SlotInfo, n_slots_needed: usize, exclude_id_slot: c_int) error{OutOfMemory}![]*const SlotInfo {
    var free_slots: std.ArrayList(*const SlotInfo) = .empty;
    errdefer free_slots.deinit(a);
    for (slots) |*slot| {
        if (!slot.is_processing and slot.id != exclude_id_slot) {
            try free_slots.append(a, slot);
        }
    }

    // std::stable_sort
    std.mem.sort(*const SlotInfo, free_slots.items, {}, struct {
        fn lessThan(_: void, x: *const SlotInfo, y: *const SlotInfo) bool {
            if ((x.prompt.nTokens() == 0) != (y.prompt.nTokens() == 0)) {
                return x.prompt.nTokens() == 0;
            }
            return x.t_last_used < y.t_last_used;
        }
    }.lessThan);

    free_slots.shrinkRetainingCapacity(@min(free_slots.items.len, n_slots_needed));

    return free_slots.toOwnedSlice(a);
}

/// Ports `server_slot_sched` (server-slot-sched.h:133 @171527522): decides
/// only, the caller applies the plan.
pub const SlotSched = struct {
    slot_prompt_similarity: f32 = 0.0,

    /// Ports `server_slot_sched`'s `get_free_slots` (server-slot-sched.cpp:334
    /// @171527522): idle slots that lose the least by being reused --
    /// empty slots first, then the least recently used ones.
    ///
    /// Return: the slots' ids, owned by `a`.
    pub fn getFreeSlots(self: *const SlotSched, a: std.mem.Allocator, slots: []const SlotInfo, n_slots_needed: usize, exclude_id_slot: c_int) error{OutOfMemory}![]c_int {
        _ = self;
        const infos = try getFreeSlotInfos(a, slots, n_slots_needed, exclude_id_slot);
        defer a.free(infos);
        const res = try a.alloc(c_int, infos.len);
        for (infos, 0..) |slot, i| {
            res[i] = slot.id;
        }

        return res;
    }

    /// Ports `server_slot_sched`'s `select` (server-slot-sched.cpp:343
    /// @171527522): the slot for `task` and whether the prompt cache
    /// should be updated first.
    ///
    /// Parameters:
    /// - `lora`: the lora config of the task.
    /// - `prompt_cache`: null if disabled.
    pub fn select(self: *const SlotSched, slots: []const SlotInfo, task: *const mod.task.Task, lora: []const tools_common.params.LoraInfo, prompt_cache: ?*const PromptCache) common_chat.exception.Error!SlotPlan {
        const func = "select";
        var ret: ?*const SlotInfo = null;

        var update_cache = false;

        // if a specific slot is requested, use it (still goes through cache update logic below)
        if (task.id_slot != -1 and slots.len != 0) {
            // note: allow id_slot to be out of bounds (wrap around)
            const id_slot: c_int = @intCast(@rem(@as(usize, @bitCast(@as(isize, task.id_slot))), slots.len));

            for (slots) |*slot| {
                if (slot.id == id_slot) {
                    ret = slot;
                    break;
                }
            }

            if (ret) |r| {
                // a busy slot is returned untouched, the caller defers the task
                if (r.is_processing) {
                    return .{ .id_slot = r.id, .update_cache = false };
                }

                slt(.inf, func, r, "selected slot by id (%d)\n", .{@as(c_int, task.id_slot)});
            }
        }

        // find the slot that has at least n% prompt similarity
        if (self.slot_prompt_similarity != 0.0) {
            var f_sim_best: f32 = 0;

            for (slots) |*slot| {
                if (task.id_slot != -1 and slot.id != task.id_slot) {
                    continue;
                }

                // skip the slot if it is not available
                if (slot.is_processing) {
                    slt(.trc, func, slot, " - skipping, is_processing = %d\n", .{@as(c_int, @intFromBool(slot.is_processing))});
                    continue;
                }

                const toks = &slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (toks.empty()) {
                    slt(.trc, func, slot, "%s", .{@as([*:0]const u8, " - skipping, slot is empty\n")});
                    continue;
                }

                // the task would clear this slot, its state cannot be reused with another lora config
                if (mod.common.loraShouldClearCache(slot.prompt.lora.items, lora)) {
                    slt(.trc, func, slot, "%s", .{@as([*:0]const u8, " - skipping, other lora config\n")});
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const lcp_len = try toks.getCommonPrefix(&task.tokens);
                const f_sim_cur: f32 = @as(f32, @floatFromInt(lcp_len)) / @as(f32, @floatFromInt(task.tokens.size()));

                slt(.trc, func, slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", .{ @as(f64, f_sim_cur), lcp_len, task.tokens.size(), @as(f64, self.slot_prompt_similarity) });

                // select the current slot if the criteria match
                if (f_sim_cur > f_sim_best and f_sim_cur > self.slot_prompt_similarity) {
                    f_sim_best = f_sim_cur;

                    ret = slot;
                }
            }

            if (ret) |r| {
                // empty slot: nothing to keep, avoid 0/0
                const f_keep: f32 = if (r.prompt.tokens.size() > 0)
                    (f_sim_best * @as(f32, @floatFromInt(task.tokens.size()))) / @as(f32, @floatFromInt(r.prompt.tokens.size()))
                else
                    0.0;

                if (task.id_slot == -1) {
                    slt(.inf, func, r, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n", .{ @as(f64, f_sim_best), @as(f64, self.slot_prompt_similarity), @as(f64, f_keep) });
                }

                // if we are about to lose a large portion of the existing context - save it in the prompt cache
                if (f_keep < 0.5) {
                    update_cache = true;
                }
            }
        }

        // find an empty slot, or the one that has been least recently used
        if (ret == null) {
            const free_slots = try getFreeSlotInfos(std.heap.c_allocator, slots, 1, -1);
            defer std.heap.c_allocator.free(free_slots);

            if (free_slots.len != 0) {
                ret = free_slots[0];

                slt(.inf, func, ret.?, "selected slot by LRU, n_tokens = %d, t_last = %lld\n", .{ ret.?.prompt.nTokens(), @as(c_longlong, ret.?.t_last_used) });

                update_cache = true;
            }
        }

        const r = ret orelse return .{};

        // cache prompts only for the tasks that reuse them
        if (prompt_cache == null or task.isStateless()) {
            return .{ .id_slot = r.id, .update_cache = false };
        }

        // the checks above only tell if the outgoing state is worth saving
        // the cache can still hold a better start for this task, so ask it
        update_cache = update_cache or try prompt_cache.?.hasBetter(r.prompt, &task.tokens, lora);

        return .{ .id_slot = r.id, .update_cache = update_cache };
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

/// `make_prompt` of upstream's `test_server_prompt_reuse`: 110 text tokens,
/// the position of a token its index, and checkpoints over `ranges`.
fn testPrompt(gpa: std.mem.Allocator, ranges: []const [2]llama.impl.llama_c.llama_pos) !ServerPrompt {
    var toks: [110]llama.impl.llama_c.llama_token = undefined;
    for (&toks, 0..) |*t, i| t.* = 100 + @as(llama.impl.llama_c.llama_token, @intCast(i));
    var res: ServerPrompt = .{ .tokens = try mod.tokens.ServerTokens.fromTokens(gpa, &toks, false) };
    errdefer res.deinit();
    for (ranges) |range| {
        const ckpt = try mod.task.CheckpointRef.create(gpa);
        ckpt.ck.pos_min = range[0];
        ckpt.ck.pos_max = range[1];
        ckpt.ck.n_tokens = range[1] + 1;
        res.checkpoints.append(gpa, ckpt) catch |e| {
            ckpt.release();
            return e;
        };
    }
    return res;
}

test "get_reuse with a recurrent state" {
    // a recurrent state holds one position: the live state is at 109, n_swa is 0
    var prompt = try testPrompt(std.testing.allocator, &.{ .{ 95, 95 }, .{ 99, 99 }, .{ 105, 105 } });
    defer prompt.deinit();
    const pos_min = 109;

    var res = prompt.getReuse(110, true, 0, pos_min);
    try std.testing.expect(res.ckpt == null);
    try std.testing.expectEqual(@as(i32, 110), res.n_past);

    res = prompt.getReuse(110, false, 0, pos_min);
    try std.testing.expectEqual(@as(i32, 105), res.ckpt.?.pos_max);
    try std.testing.expectEqual(@as(i32, 106), res.n_past);
    try std.testing.expectEqual(@as(i32, 106), res.pos_next);

    // the closest checkpoint before the new tokens is used, the one after them is not
    res = prompt.getReuse(104, true, 0, pos_min);
    try std.testing.expectEqual(@as(i32, 99), res.ckpt.?.pos_max);
    try std.testing.expectEqual(@as(i32, 100), res.n_past);
    try std.testing.expectEqual(@as(i32, 100), res.pos_next);

    // the state at 99 already holds the token at 99, it cannot be used to process it again
    res = prompt.getReuse(99, true, 0, pos_min);
    try std.testing.expectEqual(@as(i32, 95), res.ckpt.?.pos_max);
    try std.testing.expectEqual(@as(i32, 96), res.n_past);

    res = prompt.getReuse(50, true, 0, pos_min);
    try std.testing.expect(res.ckpt == null);
    try std.testing.expectEqual(@as(i32, 0), res.n_past);
    try std.testing.expectEqual(@as(i32, 0), res.pos_next);
}

test "get_reuse with a SWA state" {
    // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
    var prompt = try testPrompt(std.testing.allocator, &.{.{ 92, 99 }});
    defer prompt.deinit();
    const pos_min = 102;

    var res = prompt.getReuse(110, true, 8, pos_min);
    try std.testing.expect(res.ckpt == null);
    try std.testing.expectEqual(@as(i32, 110), res.n_past);

    // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
    res = prompt.getReuse(104, true, 8, pos_min);
    try std.testing.expect(res.ckpt != null);
    try std.testing.expectEqual(@as(i32, 99), res.n_past);
    try std.testing.expectEqual(@as(i32, 99), res.pos_next);

    res = prompt.getReuse(95, true, 8, pos_min);
    try std.testing.expect(res.ckpt == null);
    try std.testing.expectEqual(@as(i32, 0), res.n_past);
}

test "free slots: empty first, then least recently used" {
    const gpa = std.testing.allocator;
    var empty: ServerPrompt = .{ .tokens = .{ .gpa = gpa } };
    defer empty.deinit();
    var full = try testPrompt(gpa, &.{});
    defer full.deinit();
    const slots = [_]SlotInfo{
        .{ .id = 0, .t_last_used = 5, .prompt = &full },
        .{ .id = 1, .t_last_used = 9, .prompt = &empty },
        .{ .id = 2, .t_last_used = 1, .prompt = &full },
        .{ .id = 3, .is_processing = true, .prompt = &empty },
    };
    const sched: SlotSched = .{};
    const ids = try sched.getFreeSlots(gpa, &slots, 8, -1);
    defer gpa.free(ids);
    try std.testing.expectEqualSlices(c_int, &.{ 1, 2, 0 }, ids);
    const two = try sched.getFreeSlots(gpa, &slots, 2, 1);
    defer gpa.free(two);
    try std.testing.expectEqualSlices(c_int, &.{ 2, 0 }, two);
}
