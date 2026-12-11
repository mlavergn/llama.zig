//! A task -- what an HTTP thread hands the decode loop -- with its
//! parameters, the state an HTTP thread keeps while its results stream
//! back, a generated token's probabilities, and the prompt cache.
//!
//! # Provenance
//!
//! Ports `task_params`, `task_result_state`, `server_task`,
//! `result_prompt_progress`, `completion_token_output` and the prompt
//! cache (`server_prompt`, `server_prompt_data`,
//! `server_prompt_cache_state`, `server_prompt_cache`) from
//! `llama.cpp/tools/server/server-task.cpp` and
//! `llama.cpp/tools/server/server-task.h`; `common_grammar_value` and
//! `common_prompt_checkpoint` from
//! `llama.cpp/common/common.h` and `llama.cpp/common/common.cpp`
//! (llama.cpp v1.1.1, `1579b0254`). The result types are `result.zig`.
//! Each declaration names what it ports and the line it began at.
//!
//! # The chat parse
//!
//! A `TaskResultState` owns a copy of the request's chat
//! session (`cli/common_chat`'s `common_chat_session`), which holds the
//! request's PEG parser and everything generated so far, text and tokens;
//! `update_chat_msg` feeds it each chunk.
//!
//! # Ownership
//!
//! `TaskParams` owns nothing itself: its strings and
//! lists live in the allocator their owner gave them, which is an arena
//! (a `Task`'s, a result's), and `clone` deep-copies into another one. A
//! `Task` owns its arena, its tokens and its children; a
//! `TaskResultState` owns everything in it through the allocator `init`
//! took.

const std = @import("std");
const mtmd = @import("mtmd");
const llama = @import("llama");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const json = @import("json");
const common_chat = @import("common_chat");
const tools_common = @import("tools_common");

// -----------------------------------------------------------------------------
// common_params_sampling, as a task carries it

/// Ports `common_grammar_value` (common/common.h:219 @1579b0254).
pub fn grammarValue(s: *const tools_common.params.Sampling) []const u8 {
    return s.grammar;
}

/// `preserved_tokens.insert(tok)` on the `std::set` `Sampling` keeps sorted.
pub fn preserveToken(a: std.mem.Allocator, s: *tools_common.params.Sampling, tok: llama.impl.llama_c.llama_token) common_chat.exception.Error!void {
    var i: usize = 0;
    while (i < s.preserved_tokens.items.len) : (i += 1) {
        const t = s.preserved_tokens.items[i];
        if (t == tok) return;
        if (t > tok) break;
    }
    try s.preserved_tokens.insert(a, i, tok);
}

/// A deep copy into `a`, as a C++ copy constructor makes one: every
/// string, slice and `std.ArrayList` duplicated, recursively; numbers,
/// enums and pointers to C objects copied. Used for the sampling and
/// speculative parameters, whose members `tools/common/` owns -- a member
/// added there is copied without a change here.
pub fn deepClone(a: std.mem.Allocator, v: anytype) common_chat.exception.Error!@TypeOf(v) {
    const T = @TypeOf(v);
    switch (@typeInfo(T)) {
        .pointer => |p| {
            if (p.size != .slice) return v;
            const out = try a.alloc(p.child, v.len);
            for (v, 0..) |e, i| out[i] = try deepClone(a, e);
            return out;
        },
        .@"struct" => |st| {
            if (@hasField(T, "items") and @hasField(T, "capacity") and @hasDecl(T, "Slice")) {
                // a `std.ArrayList`
                const items = try deepClone(a, @as([]const @typeInfo(@FieldType(T, "items")).pointer.child, v.items));
                return .fromOwnedSlice(@constCast(items));
            }
            var out: T = v;
            inline for (st.field_names) |name| {
                @field(out, name) = try deepClone(a, @field(v, name));
            }
            return out;
        },
        .array => {
            var out = v;
            for (&out, v) |*o, e| o.* = try deepClone(a, e);
            return out;
        },
        else => return v,
    }
}

/// `params.speculative = params_base.speculative`: a deep copy into `a`.
fn cloneSpeculative(a: std.mem.Allocator, s: *const tools_common.params.Speculative) common_chat.exception.Error!tools_common.params.Speculative {
    return deepClone(a, s.*);
}

/// Ports `common_speculative_type_name_str` (speculative.cpp:2911 @1579b0254).
///
/// Return: owned by `a`.
pub fn speculativeTypeNameStr(a: std.mem.Allocator, types: []const tools_common.params.SpeculativeType) common_chat.exception.Error![]u8 {
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(a);

    for (types, 0..) |t, i| {
        if (i > 0) {
            try result.append(a, ',');
        }
        try result.appendSlice(a, t.toStr());
    }
    return result.toOwnedSlice(a);
}

// -----------------------------------------------------------------------------
// enums

/// Ports `server_task_type` (server-task.h:16 @1579b0254).
pub const TaskType = enum(c_int) {
    completion,
    embedding,
    rerank,
    decision,
    infill,
    transcribe_rt,
    realtime, // a conversation over /v1/realtime, see realtime.zig
    cancel,
    control,
    next_response,
    metrics,
    slot_get,
    slot_save,
    slot_restore,
    slot_erase,
    get_lora,
    set_lora,
    tts,
};

/// Ports `task_response_type` (server-task.h:38 @1579b0254).
pub const ResponseType = enum(c_int) {
    none, // llama.cpp native format
    oai_chat,
    oai_cmpl,
    oai_resp,
    oai_asr, // transcriptions API
    oai_embd,
    anthropic,
};

/// Ports `stop_type` (server-task.h:48 @1579b0254).
pub const StopType = enum(c_int) {
    none,
    eos,
    word,
    limit,
};

/// Ports `server_control_action` (server-task.h:55 @1579b0254).
pub const ControlAction = enum(c_int) {
    none,
    reasoning_end,
    audio_append, // push control_audio into the slot's audio stream
    audio_commit, // flush the audio stream, more audio can follow
    audio_end, // flush the audio stream and end it
    // realtime conversations (SERVER_TASK_TYPE_REALTIME), applied in order with the audio actions
    text_append, // append control_text to the conversation
    response_create, // generate after control_text, see control_response
    response_cancel, // stop the response being generated
    clear, // drop the conversation
};

/// Ports `server_control_response` (server-task.h:69 @1579b0254): a response
/// of a realtime conversation. Strings are the owner's arena's.
pub const ControlResponse = struct {
    out_mode: mtmd.helper_gen.OutMode = mtmd.helper_gen.OutMode.auto,
    sampling: tools_common.params.Sampling = .{}, // of the text tokens: tool call grammar and preserved tokens
    n_predict: i32 = -1, // text tokens and audio frames, -1: until the context is full
    lang: []const u8 = "", // empty: model default
    voice: []const u8 = "", // empty: model default
};

/// Ports `stop_type_to_str` (server-task.cpp:243 @1579b0254).
pub fn stopTypeToStr(ty: StopType) []const u8 {
    return switch (ty) {
        .eos => "eos",
        .word => "word",
        .limit => "limit",
        else => "none",
    };
}

// -----------------------------------------------------------------------------
// task_params

/// Ports `task_params` (server-task.h:77 @1579b0254). Strings and lists are
/// the owner's arena's.
pub const TaskParams = struct {
    stream: bool = false,
    include_usage: bool = false,
    cache_prompt: bool = true, // remember the prompt to avoid reprocessing all prompt
    return_tokens: bool = false,
    return_progress: bool = false,

    sse_ping_interval: i32 = 30, // seconds between SSE comment pings while the stream stays silent, -1 disables

    n_keep: i32 = 0, // number of tokens to keep from initial prompt
    n_discard: i32 = 0, // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    n_predict: i32 = -1, // new tokens to predict
    n_indent: i32 = 0, // minimum line indentation for the generated text in number of whitespace characters
    n_cmpl: i32 = 1, // number of completions to generate from this prompt

    n_cache_reuse: i32 = 0, // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    t_max_prompt_ms: i64 = -1, // TODO: implement
    t_max_predict_ms: i64 = -1, // if positive, limit the generation phase to this time limit

    lora: mod.common.LoraMap = .{}, // mapping adapter ID -> scale

    antiprompt: []const []const u8 = &.{},
    response_fields: []const []const u8 = &.{},

    timings_per_token: bool = false,
    post_sampling_probs: bool = false,

    sampling: tools_common.params.Sampling = .{},
    speculative: tools_common.params.Speculative = .{},

    // response formatting
    verbose: bool = false,
    res_type: ResponseType = .none,
    oaicompat_model: []const u8 = "",
    oaicompat_cmpl_id: []const u8 = "",

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    control_action: ControlAction = .none,
    control_cmpl_id: []const u8 = "",
    control_audio: []const f32 = &.{}, // PCM F32 samples for SERVER_CONTROL_ACTION_AUDIO_APPEND
    control_text: []const u8 = "", // raw text, special tokens are parsed
    control_response: ControlResponse = .{},

    // reported in generation_settings, parsing itself is owned by the chat session
    chat_format: common_chat.Format = .content_only,
    reasoning_format: common_chat.ReasoningFormat = .none,

    // message spans for checkpointing
    message_spans: common_chat.MsgSpans = .{},

    // Embeddings
    embd_normalize: i32 = 2, // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    /// `task_params()`: the C++ default member initializers, whose sampling
    /// and speculative lists are not empty -- the DRY breakers, the sampler
    /// chain and the `{ none }` speculative type -- allocated in `a`. A
    /// `TaskParams` written `.{}` has those lists empty; only a cancel or
    /// control task, whose parameters nothing reads, should be one.
    pub fn init(a: std.mem.Allocator) common_chat.exception.Error!TaskParams {
        const defaults = try tools_common.params.Params.init(a);
        return .{ .sampling = defaults.sampling, .speculative = defaults.speculative };
    }

    /// `task_params(const task_params &)`: a deep copy into `a`.
    pub fn clone(self: *const TaskParams, a: std.mem.Allocator) common_chat.exception.Error!TaskParams {
        var p = self.*;
        p.lora = try self.lora.clone(a);
        p.antiprompt = try deepClone(a, self.antiprompt);
        p.response_fields = try deepClone(a, self.response_fields);
        p.sampling = try deepClone(a, self.sampling);
        p.speculative = try cloneSpeculative(a, &self.speculative);
        p.oaicompat_model = try a.dupe(u8, self.oaicompat_model);
        p.oaicompat_cmpl_id = try a.dupe(u8, self.oaicompat_cmpl_id);
        p.control_cmpl_id = try a.dupe(u8, self.control_cmpl_id);
        p.control_audio = try a.dupe(f32, self.control_audio);
        p.control_text = try a.dupe(u8, self.control_text);
        p.control_response = try deepClone(a, self.control_response);
        p.message_spans = .{ .spans = .fromOwnedSlice(try a.dupe(common_chat.MsgSpan, self.message_spans.spans.items)) };
        return p;
    }

    /// Ports `format_logit_bias` (server-task.cpp:19 @1579b0254), a member of `task_params`.
    ///
    /// Return: owned by `a`.
    pub fn formatLogitBias(self: *const TaskParams, a: std.mem.Allocator, logit_bias: []const llama.impl.llama_c.llama_logit_bias) common_chat.exception.Error!json.Value {
        _ = self;
        var data = json.Value.emptyArray();
        errdefer data.deinit(a);
        for (logit_bias) |lb| {
            var o = mod.common.Obj.init(a);
            errdefer o.deinit();
            try o.put("bias", lb.bias);
            try o.put("token", lb.token);
            try data.pushBack(a, o.done());
        }
        return data;
    }

    /// Ports `to_json` (server-task.cpp:30 @1579b0254), a member of
    /// `task_params`: the request's settings as `/completion` echoes them
    /// back; `only_metrics` leaves out the lists and the grammar.
    ///
    /// Return: owned by `a`.
    pub fn toJson(self: *const TaskParams, a: std.mem.Allocator, only_metrics: bool) common_chat.exception.Error!json.Value {
        const sampling = &self.sampling;
        var samplers = try a.alloc([]const u8, sampling.samplers.items.len);
        defer a.free(samplers);
        for (sampling.samplers.items, 0..) |s, i| samplers[i] = s.toStr();

        var lora = json.Value.emptyArray();
        defer lora.deinit(a);
        for (self.lora.entries.items) |it| {
            var o = mod.common.Obj.init(a);
            errdefer o.deinit();
            try o.put("id", it.id);
            try o.put("scale", it.scale);
            try lora.pushBack(a, o.done());
        }

        const spec_types = try speculativeTypeNameStr(a, self.speculative.types.items);
        defer a.free(spec_types);

        var o = mod.common.Obj.init(a);
        errdefer o.deinit();

        if (only_metrics) {
            try o.put("seed", sampling.seed);
            try o.put("temperature", sampling.temp);
            try o.put("dynatemp_range", sampling.dynatemp_range);
            try o.put("dynatemp_exponent", sampling.dynatemp_exponent);
            try o.put("top_k", sampling.top_k);
            try o.put("top_p", sampling.top_p);
            try o.put("min_p", sampling.min_p);
            try o.put("top_n_sigma", sampling.top_n_sigma);
            try o.put("xtc_probability", sampling.xtc_probability);
            try o.put("xtc_threshold", sampling.xtc_threshold);
            try o.put("typical_p", sampling.typ_p);
            try o.put("repeat_last_n", sampling.penalty_last_n);
            try o.put("repeat_penalty", sampling.penalty_repeat);
            try o.put("presence_penalty", sampling.penalty_present);
            try o.put("frequency_penalty", sampling.penalty_freq);
            try o.put("dry_multiplier", sampling.dry_multiplier);
            try o.put("dry_base", sampling.dry_base);
            try o.put("dry_allowed_length", sampling.dry_allowed_length);
            try o.put("dry_penalty_last_n", sampling.dry_penalty_last_n);
            try o.put("mirostat", sampling.mirostat);
            try o.put("mirostat_tau", sampling.mirostat_tau);
            try o.put("mirostat_eta", sampling.mirostat_eta);
            try o.put("adaptive_target", sampling.adaptive_target);
            try o.put("adaptive_decay", sampling.adaptive_decay);
            try o.put("max_tokens", self.n_predict);
            try o.put("n_predict", self.n_predict); // TODO: deduplicate?
            try o.put("n_keep", self.n_keep);
            try o.put("n_discard", self.n_discard);
            try o.put("ignore_eos", sampling.ignore_eos);
            try o.put("stream", self.stream);
            try o.put("n_probs", sampling.n_probs);
            try o.put("min_keep", sampling.min_keep);
            try o.put("chat_format", self.chat_format.name());
            try o.put("reasoning_format", self.reasoning_format.name());
            try o.put("reasoning_in_content", self.stream and self.reasoning_format == .deepseek_legacy);
            try o.put("generation_prompt", sampling.generation_prompt);
            try o.put("samplers", @as([]const []const u8, samplers));
            try o.put("speculative.types", spec_types);
            try o.put("timings_per_token", self.timings_per_token);
            try o.put("post_sampling_probs", self.post_sampling_probs);
            try o.put("backend_sampling", sampling.backend_sampling);
            try o.put("lora", try lora.clone(a));
            return o.done();
        }

        var grammar_triggers = json.Value.emptyArray();
        defer grammar_triggers.deinit(a);
        for (sampling.grammar_triggers.items) |trigger| {
            const ct: mod.common.GrammarTrigger = .{ .type = @backingInt(trigger.type), .value = trigger.value, .token = trigger.token };
            try grammar_triggers.pushBack(a, try ct.toJson(a));
        }

        try o.put("seed", sampling.seed);
        try o.put("temperature", sampling.temp);
        try o.put("dynatemp_range", sampling.dynatemp_range);
        try o.put("dynatemp_exponent", sampling.dynatemp_exponent);
        try o.put("top_k", sampling.top_k);
        try o.put("top_p", sampling.top_p);
        try o.put("min_p", sampling.min_p);
        try o.put("top_n_sigma", sampling.top_n_sigma);
        try o.put("xtc_probability", sampling.xtc_probability);
        try o.put("xtc_threshold", sampling.xtc_threshold);
        try o.put("typical_p", sampling.typ_p);
        try o.put("repeat_last_n", sampling.penalty_last_n);
        try o.put("repeat_penalty", sampling.penalty_repeat);
        try o.put("presence_penalty", sampling.penalty_present);
        try o.put("frequency_penalty", sampling.penalty_freq);
        try o.put("dry_multiplier", sampling.dry_multiplier);
        try o.put("dry_base", sampling.dry_base);
        try o.put("dry_allowed_length", sampling.dry_allowed_length);
        try o.put("dry_penalty_last_n", sampling.dry_penalty_last_n);
        try o.put("dry_sequence_breakers", sampling.dry_sequence_breakers.items);
        try o.put("mirostat", sampling.mirostat);
        try o.put("mirostat_tau", sampling.mirostat_tau);
        try o.put("mirostat_eta", sampling.mirostat_eta);
        try o.put("adaptive_target", sampling.adaptive_target);
        try o.put("adaptive_decay", sampling.adaptive_decay);
        try o.put("stop", self.antiprompt);
        try o.put("max_tokens", self.n_predict);
        try o.put("n_predict", self.n_predict); // TODO: deduplicate?
        try o.put("n_keep", self.n_keep);
        try o.put("n_discard", self.n_discard);
        try o.put("ignore_eos", sampling.ignore_eos);
        try o.put("stream", self.stream);
        try o.put("logit_bias", try self.formatLogitBias(a, sampling.logit_bias.items));
        try o.put("n_probs", sampling.n_probs);
        try o.put("min_keep", sampling.min_keep);
        try o.put("grammar", grammarValue(sampling));
        try o.put("grammar_lazy", sampling.grammar_lazy);
        try o.put("grammar_triggers", try grammar_triggers.clone(a));
        try o.put("preserved_tokens", sampling.preserved_tokens.items);
        try o.put("chat_format", self.chat_format.name());
        try o.put("reasoning_format", self.reasoning_format.name());
        try o.put("reasoning_in_content", self.stream and self.reasoning_format == .deepseek_legacy);
        try o.put("generation_prompt", sampling.generation_prompt);
        try o.put("samplers", @as([]const []const u8, samplers));
        try o.put("speculative.types", spec_types);
        try o.put("timings_per_token", self.timings_per_token);
        try o.put("post_sampling_probs", self.post_sampling_probs);
        try o.put("backend_sampling", sampling.backend_sampling);
        try o.put("lora", try lora.clone(a));
        return o.done();
    }
};

// -----------------------------------------------------------------------------
// task_result_state

/// Ports `task_result_state` (server-task.h:136 @1579b0254): what an HTTP
/// thread tracks across a task's streamed results -- the text so far, the
/// message parsed from it, tool-call ids, and the Responses and Anthropic
/// streams' block state.
pub const TaskResultState = struct {
    gpa: std.mem.Allocator,

    // tracking diffs for partial tool calls (kept, as upstream keeps it; unused there too)
    diffs: std.ArrayList(common_chat.MsgDiff) = .empty,
    chat_session: Session, // owns all parsing for this generation
    chat_msg: common_chat.Msg = .{},
    generated_tool_call_ids: std.ArrayList([]const u8) = .empty,
    /// `std::unordered_set<size_t>`, only ever tested and inserted into.
    sent_tool_call_names: std.AutoHashMapUnmanaged(usize, void) = .empty,

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    thinking_block_started: bool = false,
    text_block_started: bool = false,

    // for OpenAI Responses streaming API
    oai_resp_created: bool = false,
    oai_resp_id: []const u8 = "",
    oai_resp_reasoning_id: []const u8 = "",
    oai_resp_message_id: []const u8 = "",
    oai_resp_fc_id: []const u8 = "", // function call ID for current args delta

    /// The chat session a state owns.
    pub const Session = common_chat.session.Session;

    /// Ports the constructor of `task_result_state` (server-task.cpp:151 @1579b0254):
    /// a copy of the request's chat session (null: the default one, which
    /// parses everything as content), its message so far, and fresh
    /// Responses ids.
    pub fn init(gpa: std.mem.Allocator, session: ?*const Session) common_chat.exception.Error!TaskResultState {
        var self: TaskResultState = .{
            .gpa = gpa,
            .chat_session = if (session) |ss| try ss.clone(gpa) else try Session.initEmpty(gpa),
        };
        errdefer self.deinit(gpa);
        self.chat_msg = try self.chat_session.msg().clone(gpa);
        self.oai_resp_id = try prefixed(gpa, "resp_");
        self.oai_resp_reasoning_id = try prefixed(gpa, "rs_");
        self.oai_resp_message_id = try prefixed(gpa, "msg_");
        self.oai_resp_fc_id = try gpa.dupe(u8, "");
        return self;
    }

    fn prefixed(gpa: std.mem.Allocator, prefix: []const u8) common_chat.exception.Error![]u8 {
        const r = try mod.common.randomString(gpa);
        defer gpa.free(r);
        return std.mem.concat(gpa, u8, &.{ prefix, r });
    }

    /// Frees everything; the `gpa` argument is the queue's, the same one.
    pub fn deinit(self: *TaskResultState, gpa: std.mem.Allocator) void {
        _ = gpa;
        const a = self.gpa;
        self.diffs.deinit(a);
        self.chat_session.deinit();
        self.chat_msg.deinit(a);
        for (self.generated_tool_call_ids.items) |s| a.free(s);
        self.generated_tool_call_ids.deinit(a);
        self.sent_tool_call_names.deinit(a);
        a.free(self.oai_resp_id);
        a.free(self.oai_resp_reasoning_id);
        a.free(self.oai_resp_message_id);
        a.free(self.oai_resp_fc_id);
    }

    /// `oai_resp_fc_id = id`.
    pub fn setFcId(self: *TaskResultState, id: []const u8) common_chat.exception.Error!void {
        try common_chat.Msg.setField(self.gpa, &self.oai_resp_fc_id, id);
    }

    fn genId(_: void, a: std.mem.Allocator) anyerror![]const u8 {
        return mod.common.genToolCallId(a);
    }

    /// Ports `update_chat_msg` (server-task.cpp:159 @1579b0254), a member of
    /// `task_result_state`: feeds the new text and tokens to the chat
    /// session (`finish` on the last), and reports what changed. With `filter_tool_calls`
    /// a tool call's name is held back until its arguments start (or the
    /// stream ends), and each later delta carries only arguments.
    ///
    /// Parameters:
    /// - `out_a`: owns the strings of the diffs added to `diffs`.
    /// - `diffs`: replaced when not filtering, appended to when filtering.
    ///
    /// Return: the message parsed so far, borrowed from the state.
    pub fn updateChatMsg(
        self: *TaskResultState,
        out_a: std.mem.Allocator,
        added: *const common_chat.input.Input,
        is_partial: bool,
        diffs: *std.ArrayList(common_chat.MsgDiff),
        filter_tool_calls: bool,
    ) common_chat.exception.Error!*const common_chat.Msg {
        const gpa = self.gpa;
        var msg_prv_copy = try self.chat_msg.clone(gpa);
        defer msg_prv_copy.deinit(gpa);
        var new_msg = try (if (is_partial) try self.chat_session.feed(added) else try self.chat_session.finish(added)).clone(gpa);
        if (new_msg.empty()) {
            new_msg.deinit(gpa);
            return &self.chat_msg;
        }
        {
            errdefer new_msg.deinit(gpa);
            new_msg.setToolCallIds(gpa, &self.generated_tool_call_ids, {}, genId) catch return error.OutOfMemory;
        }
        self.chat_msg.deinit(gpa);
        self.chat_msg = new_msg;
        var all_diffs = try common_chat.msg.computeDiffs(gpa, &msg_prv_copy, &self.chat_msg);
        defer all_diffs.deinit(gpa);

        if (!filter_tool_calls) {
            diffs.clearRetainingCapacity();
            for (all_diffs.items) |d| try diffs.append(out_a, try cloneDiff(out_a, d));
        } else {
            const calls = self.chat_msg.tool_calls.items;
            for (all_diffs.items) |d_in| {
                var d = d_in;
                // If this is a new type of delta, flush all currently pending tool call names
                for (calls, 0..) |tc, i| {
                    if (self.sent_tool_call_names.contains(i) or tc.name.len == 0) {
                        continue;
                    }
                    if (d.tool_call_index != i or d.tool_call_delta.arguments.len != 0) {
                        var header: common_chat.MsgDiff = .{};
                        header.tool_call_index = i;
                        header.tool_call_delta.id = tc.id;
                        header.tool_call_delta.name = tc.name;
                        try diffs.append(out_a, try cloneDiff(out_a, header));
                        try self.sent_tool_call_names.put(gpa, i, {});
                    }
                }

                if (d.tool_call_index == common_chat.msg.npos) {
                    try diffs.append(out_a, try cloneDiff(out_a, d));
                } else {
                    const i = d.tool_call_index;
                    if (self.sent_tool_call_names.contains(i)) {
                        if (d.tool_call_delta.arguments.len != 0) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id = "";
                            try diffs.append(out_a, try cloneDiff(out_a, d));
                        }
                    } else {
                        // Not sent yet.
                        if (d.tool_call_delta.arguments.len != 0 or !is_partial) {
                            d.tool_call_delta.name = calls[i].name;
                            d.tool_call_delta.id = calls[i].id;
                            try diffs.append(out_a, try cloneDiff(out_a, d));
                            try self.sent_tool_call_names.put(gpa, i, {});
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (calls, 0..) |tc, i| {
                    if (!self.sent_tool_call_names.contains(i) and tc.name.len != 0) {
                        var header: common_chat.MsgDiff = .{};
                        header.tool_call_index = i;
                        header.tool_call_delta.id = tc.id;
                        header.tool_call_delta.name = tc.name;
                        try diffs.append(out_a, try cloneDiff(out_a, header));
                        try self.sent_tool_call_names.put(gpa, i, {});
                    }
                }
            }
        }
        return &self.chat_msg;
    }
};

/// A diff whose strings `a` owns.
pub fn cloneDiff(a: std.mem.Allocator, d: common_chat.MsgDiff) common_chat.exception.Error!common_chat.MsgDiff {
    return .{
        .reasoning_content_delta = try a.dupe(u8, d.reasoning_content_delta),
        .content_delta = try a.dupe(u8, d.content_delta),
        .tool_call_index = d.tool_call_index,
        .tool_call_delta = .{
            .name = try a.dupe(u8, d.tool_call_delta.name),
            .arguments = try a.dupe(u8, d.tool_call_delta.arguments),
            .id = try a.dupe(u8, d.tool_call_delta.id),
        },
    };
}

// -----------------------------------------------------------------------------
// server_task

/// Ports `gen_audio`'s `inp` (mtmd-helper.h:436 @1579b0254), the RAII wrapper
/// of `mtmd_helper_gen_audio_inp`. A `set_*` keeps its own
/// copy; `get` hands out pointers valid as long as this is alive. Since
/// A voice is a speaker reference (a voice bitmap), not a string.
pub const TtsInp = struct {
    data: mtmd.helper_gen.Inp = undefined,
    prompt_str: [:0]const u8 = "",
    lang_str: [:0]const u8 = "",
    speaker_ref_text_str: [:0]const u8 = "",
    speaker_ref_ptr: ?*mtmd.mtmd.Bitmap = null,

    /// The C++'s default member initializer.
    pub fn init() TtsInp {
        return .{ .data = mtmd.helper_gen.mtmd_helper_gen_audio_inp_default() };
    }

    /// `set_speaker_ref`: takes the bitmap, the one it held is freed.
    pub fn setSpeakerRef(self: *TtsInp, bmp: ?*mtmd.mtmd.Bitmap) void {
        if (self.speaker_ref_ptr) |old| mtmd.mtmd.mtmd_bitmap_free(old);
        self.speaker_ref_ptr = bmp;
    }

    /// `get`.
    pub fn get(self: *TtsInp) *const mtmd.helper_gen.Inp {
        self.data.prompt = self.prompt_str.ptr;
        self.data.prompt_len = self.prompt_str.len;
        self.data.lang = if (self.lang_str.len == 0) null else self.lang_str.ptr;
        self.data.speaker_ref = self.speaker_ref_ptr;
        self.data.speaker_ref_text = if (self.speaker_ref_text_str.len == 0) null else self.speaker_ref_text_str.ptr;
        return &self.data;
    }

    /// The destructor: the strings are the task's arena's.
    pub fn deinit(self: *TtsInp) void {
        self.setSpeakerRef(null);
    }
};

/// Ports `server_task` (server-task.h:166 @1579b0254). Movable: everything it
/// owns is behind its arena pointer, its token list and its child list.
pub const Task = struct {
    /// Ports `server_task`'s `decision` (server-task.h:209 @1579b0254),
    /// used by SERVER_TASK_TYPE_DECISION: where to read the model output of
    /// each option, exactly one of the two lists is used. The lists are the
    /// task's own (`gpa`), freed by `Task.deinit`.
    pub const Decision = struct {
        labels: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // logits of these tokens, at the last prompt token
        label_groups: std.ArrayList(i32) = .empty, // if set, number of labels per output, the output is their max
        label_pos: std.ArrayList(i32) = .empty, // if set, prompt position of each output, else the last token
        markers: std.ArrayList(i32) = .empty, // embeddings[column] at these prompt positions
        column: i32 = 0,
        // if set, embeddings is [q | k], and the output is instead the scaled dot product of q[pointer] and k[marker]
        pointer: i32 = -1,
        // if set, the prompt must be the only sequence of its batch
        no_batching: bool = false,

        // if set, the outputs are the pooled embeddings of the sequence, one score per class
        pooled: bool = false,

        // joint head: span id of each prompt token, see llama_batch_ext_set_pool_span()
        span: std.ArrayList(i32) = .empty,
        // llama_pool_span_type of span k at index k - 1
        span_types: std.ArrayList(i32) = .empty,

        // one value per prompt token, see llama_batch_ext_set_attn_scope()
        attn_scope: std.ArrayList(i32) = .empty,

        /// Ports `pos_first` (server-task.h:224 @1579b0254): the first
        /// prompt position that is read, -1 if none.
        pub fn posFirst(self: *const Decision) i32 {
            var pos = self.pointer;
            for (self.markers.items) |marker| {
                pos = if (pos < 0) marker else @min(pos, marker);
            }
            for (self.span.items, 0..) |o, i| {
                if (o != 0) {
                    const ii: i32 = @intCast(i);
                    return if (pos < 0) ii else @min(pos, ii);
                }
            }
            return pos;
        }

        pub fn deinit(self: *Decision, gpa: std.mem.Allocator) void {
            self.labels.deinit(gpa);
            self.label_groups.deinit(gpa);
            self.label_pos.deinit(gpa);
            self.markers.deinit(gpa);
            self.span.deinit(gpa);
            self.span_types.deinit(gpa);
            self.attn_scope.deinit(gpa);
        }
    };

    /// Ports `server_task`'s `slot_action` (server-task.h:197 @1579b0254).
    pub const SlotAction = struct {
        id_slot: c_int = 0,
        filename: []const u8 = "",
        filepath: []const u8 = "",
    };

    id: c_int = -1, // to be filled by server_queue

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    index: usize = 0, // used when there are multiple prompts (batch request)

    // used by SERVER_TASK_TYPE_CANCEL
    id_target: c_int = -1,
    id_slot: c_int = -1,

    // used by parallel sampling (multiple completions from same prompt)
    id_parent: c_int = -1,
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    child_tasks: std.ArrayList(Task) = .empty,
    // if set on a parent, the children have their own prompt and only share its first n_tokens_shared tokens
    n_tokens_shared: i32 = 0,

    // used by SERVER_TASK_TYPE_INFERENCE
    params: TaskParams = .{},
    tokens: mod.tokens.ServerTokens = .{},

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    cli: bool = false,
    cli_prompt: []const u8 = "",
    cli_files: []const []const u8 = &.{},

    type: TaskType = .completion,

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
    slot_action: SlotAction = .{},

    // used by SERVER_TASK_TYPE_METRICS
    metrics_reset_bucket: bool = false,

    // used by SERVER_TASK_TYPE_DECISION
    decision: Decision = .{},

    // used by SERVER_TASK_TYPE_SET_LORA
    set_lora: mod.common.LoraMap = .{}, // mapping adapter ID -> scale

    // used by SERVER_TASK_TYPE_TTS
    tts_inp: TtsInp = .{},

    /// Owns `params`, the CLI strings, `slot_action`'s names and
    /// `set_lora`; null until `arenaAlloc` first runs.
    arena: ?*std.heap.ArenaAllocator = null,

    /// `server_task(type)`: a task that owns nothing yet.
    pub fn initType(ty: TaskType) Task {
        return .{ .type = ty };
    }

    /// The task's arena, made on first use with `gpa`.
    pub fn arenaAlloc(self: *Task, gpa: std.mem.Allocator) common_chat.exception.Error!std.mem.Allocator {
        if (self.arena == null) {
            const ar = try gpa.create(std.heap.ArenaAllocator);
            ar.* = .init(gpa);
            self.arena = ar;
        }
        return self.arena.?.allocator();
    }

    /// The destructor: the children, the tokens, the arena.
    pub fn deinit(self: *Task, gpa: std.mem.Allocator) void {
        for (self.child_tasks.items) |*ch| ch.deinit(gpa);
        self.child_tasks.deinit(gpa);
        self.decision.deinit(gpa);
        self.tts_inp.deinit();
        self.tokens.deinit();
        if (self.arena) |ar| {
            ar.deinit();
            gpa.destroy(ar);
        }
        self.* = .{};
    }

    /// Ports `n_tokens` (server-task.h:257 @1579b0254).
    pub fn nTokens(self: *const Task) i32 {
        return @truncate(@as(i64, @intCast(self.tokens.size())));
    }

    /// Ports `need_embd` (server-task.h:261 @1579b0254).
    pub fn needEmbd(self: *const Task) bool {
        return switch (self.type) {
            .embedding, .rerank => true,
            .decision => self.decision.markers.items.len != 0 or self.decision.span.items.len != 0 or self.decision.pooled,
            else => false,
        };
    }

    /// Ports `need_logits` (server-task.h:273 @1579b0254).
    pub fn needLogits(self: *const Task) bool {
        return switch (self.type) {
            .completion, .infill, .transcribe_rt => true,
            .decision => self.decision.labels.items.len != 0,
            else => false,
        };
    }

    /// Ports `need_sampling` (server-task.h:286 @1579b0254).
    pub fn needSampling(self: *const Task) bool {
        return switch (self.type) {
            .completion, .infill, .tts, .transcribe_rt => true,
            else => false,
        };
    }

    /// Ports `get_list_id` (server-task.h:299 @1579b0254): every task's id and
    /// its children's, in a libc++ `unordered_set` reserved for `tasks.size()`.
    pub fn getListId(gpa: std.mem.Allocator, tasks: []const Task) common_chat.exception.Error!mod.queue.IdSet {
        var ids = try mod.queue.IdSet.initCapacity(gpa, tasks.len);
        errdefer ids.deinit();
        for (tasks) |t| {
            try ids.insert(t.id);
            for (t.child_tasks.items) |child| {
                try ids.insert(child.id);
            }
        }
        return ids;
    }

    /// Ports `apply_chat_session` (server-task.h:310 @1579b0254): the
    /// session's sampling (grammar, triggers, preserved tokens, generation
    /// prompt), format, stop strings and message spans, for a templated
    /// session; an untemplated one changes nothing.
    pub fn applyChatSession(self: *Task, gpa: std.mem.Allocator, session: *const common_chat.session.Session) common_chat.exception.Error!void {
        if (!session.hasTemplate()) {
            return;
        }

        const a = try self.arenaAlloc(gpa);
        try session.applySampling(a, &self.params.sampling);
        self.params.chat_format = session.format();
        const stops = session.additionalStops();
        const antiprompt = try a.alloc([]const u8, self.params.antiprompt.len + stops.len);
        @memcpy(antiprompt[0..self.params.antiprompt.len], self.params.antiprompt);
        for (stops, 0..) |stop, i| antiprompt[self.params.antiprompt.len + i] = try a.dupe(u8, stop);
        self.params.antiprompt = antiprompt;
        self.params.message_spans = try self.tokens.findMessageSpans(a, session.messageDelimiters());
    }

    /// Ports `add_child` (server-task.h:321 @1579b0254): a copy of this task
    /// as a child, with its own sampling seed.
    pub fn addChild(self: *Task, gpa: std.mem.Allocator, id_parent: c_int, id_child: c_int) common_chat.exception.Error!void {
        var copy: Task = .{};
        errdefer copy.deinit(gpa);

        copy.id = id_child;
        copy.id_parent = id_parent;
        copy.params = try self.params.clone(try copy.arenaAlloc(gpa));
        copy.type = self.type;
        copy.tokens = try self.tokens.clone();
        copy.id_slot = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: https://github.com/ggml-org/llama.cpp/pull/18700#discussion_r2675115723
        if (copy.params.sampling.seed != llama.impl.llama_c.LLAMA_DEFAULT_SEED) {
            copy.params.sampling.seed +%= @as(u32, @truncate(self.child_tasks.items.len)) +% 1;
        }

        try self.child_tasks.append(gpa, copy);
    }

    /// Ports `is_parent` (server-task.h:340 @1579b0254).
    pub fn isParent(self: *const Task) bool {
        return self.child_tasks.items.len > 0;
    }

    /// Ports `is_child` (server-task.h:344 @1579b0254).
    pub fn isChild(self: *const Task) bool {
        return self.id_parent != -1;
    }

    /// Ports `is_stateless` (server-task.h:349 @1579b0254): embedding and
    /// rerank tasks always process their whole prompt, their state is never
    /// reused.
    pub fn isStateless(self: *const Task) bool {
        return self.type == .embedding or self.type == .rerank;
    }
};

// -----------------------------------------------------------------------------
// result_prompt_progress, completion_token_output

/// Ports `result_prompt_progress` (server-task.h:354 @1579b0254).
pub const ResultPromptProgress = struct {
    total: i32 = 0,
    cache: i32 = 0,
    processed: i32 = 0,
    time_ms: i64 = 0,

    /// Ports `result_prompt_progress`'s `to_json` (server-task.cpp:234 @1579b0254).
    pub fn toJson(self: ResultPromptProgress, a: std.mem.Allocator) common_chat.exception.Error!json.Value {
        var o = mod.common.Obj.init(a);
        errdefer o.deinit();
        try o.put("total", self.total);
        try o.put("cache", self.cache);
        try o.put("processed", self.processed);
        try o.put("time_ms", self.time_ms);
        return o.done();
    }
};

/// Ports `completion_token_output` (server-task.h:391 @1579b0254): one
/// generated token, its probability and its candidates'.
pub const CompletionTokenOutput = struct {
    /// Ports `completion_token_output`'s `prob_info` (server-task.h:395 @1579b0254).
    pub const ProbInfo = struct {
        tok: llama.impl.llama_c.llama_token = 0,
        txt: []const u8 = "",
        prob: f32 = 0,
    };

    tok: llama.impl.llama_c.llama_token = 0,
    prob: f32 = 0,
    text_to_send: []const u8 = "",

    probs: []const ProbInfo = &.{},

    /// A deep copy into `a`.
    pub fn clone(self: *const CompletionTokenOutput, a: std.mem.Allocator) common_chat.exception.Error!CompletionTokenOutput {
        var o = self.*;
        o.text_to_send = try a.dupe(u8, self.text_to_send);
        const ps = try a.alloc(ProbInfo, self.probs.len);
        for (self.probs, 0..) |p, i| ps[i] = .{ .tok = p.tok, .txt = try a.dupe(u8, p.txt), .prob = p.prob };
        o.probs = ps;
        return o;
    }

    /// Ports `completion_token_output`'s `to_json` (server-task.cpp:256 @1579b0254):
    /// the candidates, each with its text cut to whole characters.
    ///
    /// Return: owned by `a`.
    pub fn toJson(self: *const CompletionTokenOutput, a: std.mem.Allocator, post_sampling_probs: bool) common_chat.exception.Error!json.Value {
        var probs_for_token = json.Value.emptyArray();
        errdefer probs_for_token.deinit(a);
        for (self.probs) |p| {
            const txt = p.txt[0..mod.common.validateUtf8(p.txt)];
            var o = mod.common.Obj.init(a);
            errdefer o.deinit();
            try o.put("id", p.tok);
            try o.put("token", txt);
            try o.put("bytes", strToBytes(p.txt));
            try o.put(if (post_sampling_probs) "prob" else "logprob", if (post_sampling_probs) p.prob else logarithm(p.prob));
            try probs_for_token.pushBack(a, o.done());
        }
        return probs_for_token;
    }

    /// Ports `probs_vector_to_json` (server-task.cpp:274 @1579b0254), a member of `completion_token_output`.
    ///
    /// Return: owned by `a`.
    pub fn probsVectorToJson(a: std.mem.Allocator, probs: []const CompletionTokenOutput, post_sampling_probs: bool) common_chat.exception.Error!json.Value {
        var out = json.Value.emptyArray();
        errdefer out.deinit(a);
        for (probs) |*p| {
            const txt = p.text_to_send[0..mod.common.validateUtf8(p.text_to_send)];
            var o = mod.common.Obj.init(a);
            errdefer o.deinit();
            try o.put("id", p.tok);
            try o.put("token", txt);
            try o.put("bytes", strToBytes(p.text_to_send));
            try o.put(if (post_sampling_probs) "prob" else "logprob", if (post_sampling_probs) p.prob else logarithm(p.prob));
            try o.put(if (post_sampling_probs) "top_probs" else "top_logprobs", try p.toJson(a, post_sampling_probs));
            try out.pushBack(a, o.done());
        }
        return out;
    }

    /// Ports `logarithm` (server-task.cpp:296 @1579b0254), a member of
    /// `completion_token_output`: the JSON library writes -inf as null, so
    /// log(0) is the lowest float instead.
    pub fn logarithm(x: f32) f32 {
        // the JSON library converts -inf to null, so we need to prevent that
        return if (x == 0.0) -std.math.floatMax(f32) else stdlib.libm.logf(x);
    }

    /// Ports `str_to_bytes` (server-task.cpp:301 @1579b0254), a member of `completion_token_output`.
    pub fn strToBytes(str: []const u8) mod.common.Bytes {
        return .{ .s = str };
    }
};

// -----------------------------------------------------------------------------
// the prompt cache

/// Ports `common_prompt_checkpoint` (common/common.h:1344 @1579b0254), the
/// members the prompt cache reads. Its buffers are the owner's allocator's;
/// `common_state_data`'s no-init allocator is `realloc` without a fill.
pub const PromptCheckpoint = struct {
    n_tokens: i64 = 0,

    // (optional) id of the task that created the checkpoint
    id_task: c_int = -1,

    pos_min: llama.impl.llama_c.llama_pos = 0,
    pos_max: llama.impl.llama_c.llama_pos = 0,

    data_tgt: []u8 = &.{},
    data_dft: []u8 = &.{},

    // (optional) speculative-decoding implementation state stashed with the checkpoint
    data_spec: []u8 = &.{},

    /// Ports `common_prompt_checkpoint`'s `size` (common/common.cpp:2426 @1579b0254).
    pub fn size(self: *const PromptCheckpoint) usize {
        return self.data_tgt.len + self.data_dft.len + self.data_spec.len;
    }

    /// Ports `common_prompt_checkpoint`'s `empty` (common/common.cpp:2430 @1579b0254).
    pub fn empty(self: *const PromptCheckpoint) bool {
        return self.data_tgt.len == 0;
    }

    /// Ports `common_prompt_checkpoint`'s `update_pos` (common/common.cpp:2445 @1579b0254).
    pub fn updatePos(self: *PromptCheckpoint, n_tokens: i64, pos_min: llama.impl.llama_c.llama_pos, pos_max: llama.impl.llama_c.llama_pos) void {
        self.n_tokens = n_tokens;
        self.pos_min = pos_min;
        self.pos_max = pos_max;
    }

    /// Ports `common_prompt_checkpoint`'s `clear` (common/common.cpp:2434 @1579b0254).
    pub fn clear(self: *PromptCheckpoint, a: std.mem.Allocator) void {
        self.n_tokens = 0;
        self.pos_min = 0;
        self.pos_max = 0;
        a.free(self.data_tgt);
        a.free(self.data_dft);
        a.free(self.data_spec);
        self.data_tgt = &.{};
        self.data_dft = &.{};
        self.data_spec = &.{};
    }

    /// `common_prompt_checkpoint::update_tgt` and `update_dft`: the
    /// sequence's state into `buf`, resized to fit.
    fn updateBuf(buf: *[]u8, a: std.mem.Allocator, ctx: ?*llama.impl.llama_c.llama_context, seq_id: llama.impl.llama_c.llama_seq_id, flags: llama.impl.llama_c.llama_state_seq_flags, comptime line: c_int) common_chat.exception.Error!void {
        if (ctx == null) return;

        const ckpt_size = llama.api.state.llama_state_seq_get_size_ext(ctx, seq_id, flags);

        buf.* = try a.realloc(buf.*, ckpt_size);

        const n = llama.api.state.llama_state_seq_get_data_ext(ctx, buf.ptr, ckpt_size, seq_id, flags);
        if (n != ckpt_size) {
            _ = llama.impl.llama_c.ggml_abort("common.cpp", line, "checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
        }
    }

    /// Ports `common_prompt_checkpoint`'s `update_tgt` (common/common.cpp:2454 @1579b0254).
    pub fn updateTgt(self: *PromptCheckpoint, a: std.mem.Allocator, ctx: ?*llama.impl.llama_c.llama_context, seq_id: llama.impl.llama_c.llama_seq_id, flags: llama.impl.llama_c.llama_state_seq_flags) common_chat.exception.Error!void {
        try updateBuf(&self.data_tgt, a, ctx, seq_id, flags, 2468);
    }

    /// Ports `common_prompt_checkpoint`'s `update_dft` (common/common.cpp:2472 @1579b0254).
    pub fn updateDft(self: *PromptCheckpoint, a: std.mem.Allocator, ctx: ?*llama.impl.llama_c.llama_context, seq_id: llama.impl.llama_c.llama_seq_id, flags: llama.impl.llama_c.llama_state_seq_flags) common_chat.exception.Error!void {
        try updateBuf(&self.data_dft, a, ctx, seq_id, flags, 2486);
    }

    fn loadBuf(buf: []const u8, ctx: ?*llama.impl.llama_c.llama_context, seq_id: llama.impl.llama_c.llama_seq_id, flags: llama.impl.llama_c.llama_state_seq_flags) bool {
        if (ctx == null) return true;
        if (buf.len == 0) return true;
        const n = llama.api.state.llama_state_seq_set_data_ext(ctx, buf.ptr, buf.len, seq_id, flags);
        return n == buf.len;
    }

    /// Ports `common_prompt_checkpoint`'s `load_tgt` (common/common.cpp:2490 @1579b0254):
    /// false if the state could not be restored.
    pub fn loadTgt(self: *const PromptCheckpoint, ctx: ?*llama.impl.llama_c.llama_context, seq_id: llama.impl.llama_c.llama_seq_id, flags: llama.impl.llama_c.llama_state_seq_flags) bool {
        return loadBuf(self.data_tgt, ctx, seq_id, flags);
    }

    /// Ports `common_prompt_checkpoint`'s `load_dft` (common/common.cpp:2506 @1579b0254).
    pub fn loadDft(self: *const PromptCheckpoint, ctx: ?*llama.impl.llama_c.llama_context, seq_id: llama.impl.llama_c.llama_seq_id, flags: llama.impl.llama_c.llama_state_seq_flags) bool {
        return loadBuf(self.data_dft, ctx, seq_id, flags);
    }

    /// Ports `common_prompt_checkpoint`'s `clear_dft` (common/common.cpp:2526 @1579b0254).
    pub fn clearDft(self: *PromptCheckpoint, a: std.mem.Allocator) void {
        a.free(self.data_dft);
        a.free(self.data_spec);
        self.data_dft = &.{};
        self.data_spec = &.{};
    }

    pub fn deinitWith(self: *PromptCheckpoint, a: std.mem.Allocator) void {
        self.deinit(a);
    }

    fn deinit(self: *PromptCheckpoint, a: std.mem.Allocator) void {
        a.free(self.data_tgt);
        a.free(self.data_dft);
        a.free(self.data_spec);
    }
};

/// One element of `checkpoints` (server-slot-sched.h:25 @1579b0254), a member of
/// `server_prompt` (`slot_sched.zig`): a `std::shared_ptr<const common_prompt_checkpoint>`. A
/// checkpoint does not change after it is created, so the prompt cache
/// shares it with the slot instead of a copy.
/// `ck` is written only between `create` and the first `retain`, and by
/// `load_slot_checkpoints` before it hands the list to the slot.
pub const CheckpointRef = struct {
    ck: PromptCheckpoint = .{},
    refs: std.atomic.Value(usize) = .init(1),
    gpa: std.mem.Allocator,

    /// `std::make_shared<common_prompt_checkpoint>()`: one reference.
    pub fn create(gpa_: std.mem.Allocator) common_chat.exception.Error!*CheckpointRef {
        const r = try gpa_.create(CheckpointRef);
        r.* = .{ .gpa = gpa_ };
        return r;
    }

    /// Copying the `shared_ptr`.
    pub fn retain(self: *CheckpointRef) *CheckpointRef {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    /// Destroying the `shared_ptr`: the last reference frees the checkpoint.
    pub fn release(self: *CheckpointRef) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            self.ck.deinit(self.gpa);
            self.gpa.destroy(self);
        }
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "a task's child copies its parameters with a new seed" {
    const a = std.testing.allocator;
    var t = Task.initType(.completion);
    defer t.deinit(a);
    t.params.sampling.seed = 7;
    t.params.antiprompt = &.{"x"};
    try t.addChild(a, 1, 2);
    try std.testing.expectEqual(@as(u32, 8), t.child_tasks.items[0].params.sampling.seed);
    try std.testing.expectEqualStrings("x", t.child_tasks.items[0].params.antiprompt[0]);
}
