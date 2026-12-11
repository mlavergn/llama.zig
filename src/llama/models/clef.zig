//! CLEF: a decision model. A Qwen3.5 backbone run over the whole batch
//! without a memory, then a joint decision head that scores the options
//! the batch marks against their questions -- one score per span, not
//! logits. The head, `llama_clef_head`, is shared with CLEF-Omni
//! (`clef_omni.zig`), which puts it on a Qwen3-Omni thinker backbone.
//!
//! The batch says what the head reads through its pool spans
//! (`llama_batch_ext_set_pool_span`, `llama_batch_ext_set_pool_span_type`):
//! spans typed as the text of a question (of one of three types) or of an
//! option, an option belonging to the last question before it. A batch
//! with no usable spans still runs the head, over one empty question with
//! one empty option, so that the graph has the same nodes for every batch.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/clef.cpp` at v1.1.1 (`1579b0254`):
//! `llama_clef_head`'s `load_hparams`, `load_tensors`,
//! `build_attn_inp_causal`, `build`, `build_head_norm`, `build_head_attn`
//! and `build_head_ffn`; `llama_model_clef`'s `load_arch_hparams`,
//! `load_arch_tensors` and `build_arch_graph`, `clef_spans` and
//! `clef_get_spans`, the graph inputs `input_decision` and
//! `llm_graph_input_attn_clef`, and its `graph` with `build_layer_attn` and
//! `build_layer_attn_linear`; and from `llama.cpp/src/models/models.h`,
//! `llama_clef_head`.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

fn oom() noreturn {
    llama.impl.abort("models/clef.cpp", 0, "out of memory");
}

/// `LLAMA_MAX_LAYERS` (llama-hparams.h:11 @1579b0254).
const max_layers: u32 = 512;

/// Mirrors `llama_clef_head`'s `attn` (src/models/models.h:3023 @1579b0254):
/// one attention of the head, every projection with a bias.
pub const Attn = struct {
    wq: ?*llama.impl.llama_c.ggml_tensor = null,
    bq: ?*llama.impl.llama_c.ggml_tensor = null,
    wk: ?*llama.impl.llama_c.ggml_tensor = null,
    bk: ?*llama.impl.llama_c.ggml_tensor = null,
    wv: ?*llama.impl.llama_c.ggml_tensor = null,
    bv: ?*llama.impl.llama_c.ggml_tensor = null,
    wo: ?*llama.impl.llama_c.ggml_tensor = null,
    bo: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Mirrors `llama_clef_head`'s `norm` (src/models/models.h:3034 @1579b0254): a
/// LayerNorm with a bias.
pub const Norm = struct {
    w: ?*llama.impl.llama_c.ggml_tensor = null,
    b: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Mirrors `llama_clef_head`'s `head_layer` (src/models/models.h:3040
/// @1579b0254): one block of the head. The first `n_layer_routing` blocks
/// have no self-attention, and only they have `cross_norm_kv`.
pub const HeadLayer = struct {
    self_norm: Norm = .{},
    self_attn: Attn = .{},
    cross_norm: Norm = .{},
    cross_norm_kv: Norm = .{},
    cross_attn: Attn = .{},
    ffn_norm: Norm = .{},
    ffn_up: ?*llama.impl.llama_c.ggml_tensor = null,
    ffn_up_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ffn_down: ?*llama.impl.llama_c.ggml_tensor = null,
    ffn_down_b: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Ports `llama_clef_head` (src/models/models.h:3022 @1579b0254): the joint
/// decision head of clef and clef-omni, on top of the final hidden states
/// of a backbone evaluated without memory. Kept on the `Model` as `clef`,
/// which only this file and `clef_omni.zig` read or write.
pub const Head = struct {
    n_layer_routing: u32 = 0,
    n_layer_joint: u32 = 0,
    n_head_decision: u32 = 0,

    /// The routing blocks, then the joint blocks; owned.
    head_layers: []HeadLayer = &.{},

    hidden_norm: Norm = .{},
    option_summary_norm: Norm = .{},
    field_norm: Norm = .{},
    option_norm: Norm = .{},

    proj_memory: ?*llama.impl.llama_c.ggml_tensor = null,
    proj_question: ?*llama.impl.llama_c.ggml_tensor = null,
    proj_option_question: ?*llama.impl.llama_c.ggml_tensor = null,
    proj_global: ?*llama.impl.llama_c.ggml_tensor = null,
    proj_option_context: ?*llama.impl.llama_c.ggml_tensor = null,
    proj_option_lexical: ?*llama.impl.llama_c.ggml_tensor = null,
    /// The prior's scale, the joint scale and the residual gate.
    scales: ?*llama.impl.llama_c.ggml_tensor = null,
    type_embd: ?*llama.impl.llama_c.ggml_tensor = null,
    scorer: ?*llama.impl.llama_c.ggml_tensor = null,
    scorer_b: ?*llama.impl.llama_c.ggml_tensor = null,
    scorer_out: ?*llama.impl.llama_c.ggml_tensor = null,
    scorer_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    output_lexical: ?*llama.impl.llama_c.ggml_tensor = null,

    /// Frees `head_layers`.
    ///
    /// Return: nothing.
    pub fn deinit(self: *Head) void {
        if (self.head_layers.len != 0) std.heap.c_allocator.free(self.head_layers);
        self.* = .{};
    }
};

/// Ports `llama_clef_head`'s `load_hparams` (models/clef.cpp:8 @1579b0254),
/// into the model's `clef`.
pub fn loadHeadHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const meta = &ml.meta;
    const hp = &self.hparams;
    const st = &self.clef;

    st.n_layer_routing = (try meta.getKey(u32, .decision_routing_block_count, true, exc)).?;
    st.n_layer_joint = (try meta.getKey(u32, .decision_block_count, true, exc)).?;
    st.n_head_decision = (try meta.getKey(u32, .decision_head_count, true, exc)).?;

    if (st.n_head_decision == 0 or st.n_layer_routing > max_layers or st.n_layer_joint > max_layers) {
        return exc.throw(.runtime_error, "invalid size of the decision head", .{});
    }

    // Used by the head.
    hp.f_norm_eps = (try meta.getKey(f32, .attention_layernorm_eps, true, exc)).?;

    // the output is one score per span, see llama_batch_ext_set_pool_span_type()
    hp.n_embd_out_impl = 1;
}

/// Ports `llama_model_clef`'s `load_arch_hparams` (models/clef.cpp:24 @1579b0254).
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    try llama.models.qwen35.loadArchHparams(self, ml, exc);
    try loadHeadHparams(self, ml, exc);
}

/// The `load_norm` lambda of `llama_clef_head`'s `load_tensors`.
fn loadNorm(self: *llama.model.Model, n: *Norm, ty: llama.arch_table.Tensor, size: i64, il: i32, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    n.w = try self.createTensor(.{ .tensor = ty, .suffix = "weight", .bid = il }, &.{size}, 0, exc);
    n.b = try self.createTensor(.{ .tensor = ty, .suffix = "bias", .bid = il }, &.{size}, 0, exc);
}

/// The `load_attn` lambda of `llama_clef_head`'s `load_tensors`.
fn loadAttn(self: *llama.model.Model, a: *Attn, q: llama.arch_table.Tensor, k: llama.arch_table.Tensor, v: llama.arch_table.Tensor, o: llama.arch_table.Tensor, n_embd_h: i64, il: i32, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    a.wq = try self.createTensor(.{ .tensor = q, .suffix = "weight", .bid = il }, &.{ n_embd_h, n_embd_h }, 0, exc);
    a.bq = try self.createTensor(.{ .tensor = q, .suffix = "bias", .bid = il }, &.{n_embd_h}, 0, exc);
    a.wk = try self.createTensor(.{ .tensor = k, .suffix = "weight", .bid = il }, &.{ n_embd_h, n_embd_h }, 0, exc);
    a.bk = try self.createTensor(.{ .tensor = k, .suffix = "bias", .bid = il }, &.{n_embd_h}, 0, exc);
    a.wv = try self.createTensor(.{ .tensor = v, .suffix = "weight", .bid = il }, &.{ n_embd_h, n_embd_h }, 0, exc);
    a.bv = try self.createTensor(.{ .tensor = v, .suffix = "bias", .bid = il }, &.{n_embd_h}, 0, exc);
    a.wo = try self.createTensor(.{ .tensor = o, .suffix = "weight", .bid = il }, &.{ n_embd_h, n_embd_h }, 0, exc);
    a.bo = try self.createTensor(.{ .tensor = o, .suffix = "bias", .bid = il }, &.{n_embd_h}, 0, exc);
}

/// Ports `llama_clef_head`'s `load_tensors` (models/clef.cpp:29 @1579b0254),
/// into the model's `clef`, through the model's `create_tensor`.
pub fn loadHeadTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    const n_embd: i64 = self.hparams.n_embd;
    const st = &self.clef;

    const name_memory = (llama.loader.Tn{ .tensor = .decision_proj_memory, .suffix = "weight" }).str();
    const name_ffn = (llama.loader.Tn{ .tensor = .dec_ffn_up, .suffix = "weight", .bid = 0 }).str();
    const w_memory = ml.getWeight(name_memory.slice());
    const w_ffn = ml.getWeight(name_ffn.slice());
    if (w_memory == null or w_ffn == null) {
        return exc.throw(.runtime_error, "the decision head is missing", .{});
    }
    const n_embd_h: i64 = w_memory.?.tensor.ne[1];
    const n_ff_h: i64 = w_ffn.?.tensor.ne[1];

    if (@rem(n_embd_h, @as(i64, st.n_head_decision)) != 0) {
        return exc.throw(.runtime_error, "invalid width of the decision head", .{});
    }

    const n_head_layers = st.n_layer_routing + st.n_layer_joint;
    if (st.head_layers.len != 0) std.heap.c_allocator.free(st.head_layers);
    st.head_layers = std.heap.c_allocator.alloc(HeadLayer, n_head_layers) catch oom();
    @memset(st.head_layers, .{});

    for (st.head_layers, 0..) |*layer, i| {
        const il: i32 = @intCast(i);

        if (il < st.n_layer_routing) {
            try loadNorm(self, &layer.cross_norm_kv, .dec_cross_attn_norm_kv, n_embd_h, il, exc);
        } else {
            try loadNorm(self, &layer.self_norm, .dec_attn_norm, n_embd_h, il, exc);
            try loadAttn(self, &layer.self_attn, .dec_attn_q, .dec_attn_k, .dec_attn_v, .dec_attn_out, n_embd_h, il, exc);
        }

        try loadNorm(self, &layer.cross_norm, .dec_cross_attn_norm, n_embd_h, il, exc);
        try loadAttn(self, &layer.cross_attn, .dec_cross_attn_q, .dec_cross_attn_k, .dec_cross_attn_v, .dec_cross_attn_out, n_embd_h, il, exc);

        try loadNorm(self, &layer.ffn_norm, .dec_ffn_norm, n_embd_h, il, exc);
        layer.ffn_up = try self.createTensor(.{ .tensor = .dec_ffn_up, .suffix = "weight", .bid = il }, &.{ n_embd_h, n_ff_h }, 0, exc);
        layer.ffn_up_b = try self.createTensor(.{ .tensor = .dec_ffn_up, .suffix = "bias", .bid = il }, &.{n_ff_h}, 0, exc);
        layer.ffn_down = try self.createTensor(.{ .tensor = .dec_ffn_down, .suffix = "weight", .bid = il }, &.{ n_ff_h, n_embd_h }, 0, exc);
        layer.ffn_down_b = try self.createTensor(.{ .tensor = .dec_ffn_down, .suffix = "bias", .bid = il }, &.{n_embd_h}, 0, exc);
    }

    try loadNorm(self, &st.hidden_norm, .decision_hidden_norm, n_embd, -1, exc);
    try loadNorm(self, &st.option_summary_norm, .decision_option_summary_norm, n_embd_h, -1, exc);
    try loadNorm(self, &st.field_norm, .decision_field_norm, n_embd_h, -1, exc);
    try loadNorm(self, &st.option_norm, .decision_option_norm, n_embd_h, -1, exc);

    st.output_lexical = try self.createTensor(.{ .tensor = .output_lexical, .suffix = "weight" }, &.{ n_embd, self.vocab.nTokens() }, llama.loader.tensor_not_required, exc);

    if (st.output_lexical == null) {
        st.output_lexical = self.tok_embd;
    }

    st.proj_memory = try self.createTensor(.{ .tensor = .decision_proj_memory, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);
    st.proj_question = try self.createTensor(.{ .tensor = .decision_proj_question, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);
    st.proj_option_question = try self.createTensor(.{ .tensor = .decision_proj_option_question, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);
    st.proj_global = try self.createTensor(.{ .tensor = .decision_proj_global, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);
    st.proj_option_context = try self.createTensor(.{ .tensor = .decision_proj_option_context, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);
    st.proj_option_lexical = try self.createTensor(.{ .tensor = .decision_proj_option_lexical, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);

    st.scales = try self.createTensor(.{ .tensor = .decision_scales }, &.{3}, 0, exc);
    st.type_embd = try self.createTensor(.{ .tensor = .token_types, .suffix = "weight" }, &.{ n_embd_h, 3 }, 0, exc);

    st.scorer = try self.createTensor(.{ .tensor = .decision_scorer, .suffix = "weight" }, &.{ 4 * n_embd_h, n_embd_h }, 0, exc);
    st.scorer_b = try self.createTensor(.{ .tensor = .decision_scorer, .suffix = "bias" }, &.{n_embd_h}, 0, exc);
    st.scorer_out = try self.createTensor(.{ .tensor = .decision_scorer_out, .suffix = "weight" }, &.{ n_embd_h, 1 }, 0, exc);
    st.scorer_out_b = try self.createTensor(.{ .tensor = .decision_scorer_out, .suffix = "bias" }, &.{1}, 0, exc);
}

/// Ports `llama_model_clef`'s `load_arch_tensors` (models/clef.cpp:113 @1579b0254).
pub fn loadArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    try llama.models.qwen35.loadArchTensors(self, ml, exc);
    try loadHeadTensors(self, ml, exc);
}

/// Ports `llama_model_clef`'s `build_arch_graph` (models/clef.cpp:118 @1579b0254).
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    buildGraph(model, b);
}

// -----------------------------------------------------------------------------
// The spans the head reads

/// Ports `clef_spans` (models/clef.cpp:123 @1579b0254): the spans the head
/// reads, `[start, end)` in ubatch token indices.
const Spans = struct {
    const Question = struct {
        /// noul, choice or score.
        type: i32,
        start: i32,
        end: i32,
    };
    const Option = struct {
        question: i32,
        start: i32,
        end: i32,
    };

    questions: std.ArrayList(Question) = .empty,
    options: std.ArrayList(Option) = .empty,
    /// The option index of each span, -1 if not an option.
    span_option: std.ArrayList(i32) = .empty,
    valid: bool = false,

    fn deinit(self: *Spans) void {
        self.questions.deinit(std.heap.c_allocator);
        self.options.deinit(std.heap.c_allocator);
        self.span_option.deinit(std.heap.c_allocator);
    }
};

/// Ports `clef_get_spans` (models/clef.cpp:142 @1579b0254): the spans of the
/// batch (see `llama_batch_ext_set_pool_span_type`). Without usable spans,
/// one empty question and one empty option.
///
/// Return: the spans, which the caller deinits.
fn getSpans(ubatch: *const llama.batch.Ubatch) Spans {
    var res: Spans = .{};
    var has_option: std.ArrayList(bool) = .empty;
    defer has_option.deinit(std.heap.c_allocator);

    var spans = llama.batch.ubatchGetSpans(std.heap.c_allocator, ubatch);
    defer spans.deinit(std.heap.c_allocator);

    // The C++'s TODO: support multiple sequences.
    var ok = spans.items.len != 0 and ubatch.token != null and ubatch.n_seqs_unq == 1;

    var i: usize = 0;
    while (ok and i < spans.items.len) : (i += 1) {
        const span = spans.items[i];
        switch (span.type) {
            @backingInt(llama.batch.SpanType.decision_question_noul), @backingInt(llama.batch.SpanType.decision_question_choice), @backingInt(llama.batch.SpanType.decision_question_score) => {
                res.questions.append(std.heap.c_allocator, .{ .type = span.type - @backingInt(llama.batch.SpanType.decision_question_noul), .start = span.start, .end = span.end }) catch oom();
                res.span_option.append(std.heap.c_allocator, -1) catch oom();
                has_option.append(std.heap.c_allocator, false) catch oom();
            },
            @backingInt(llama.batch.SpanType.decision_option) => {
                ok = res.questions.items.len != 0;
                if (ok) {
                    res.span_option.append(std.heap.c_allocator, @intCast(res.options.items.len)) catch oom();
                    res.options.append(std.heap.c_allocator, .{ .question = @as(i32, @intCast(res.questions.items.len)) - 1, .start = span.start, .end = span.end }) catch oom();
                    has_option.items[has_option.items.len - 1] = true;
                }
            },
            else => ok = false,
        }
    }

    // The head reads the spans' token ids: they cannot be embeddings.
    var j: u32 = 0;
    while (ok and ubatch.isMixed() and j < ubatch.n_tokens) : (j += 1) {
        ok = ubatch.type[j] == 0 or ubatch.span[j] == 0;
    }

    // Each question needs an option.
    res.valid = ok and res.questions.items.len != 0 and std.mem.indexOfScalar(bool, has_option.items, false) == null;
    if (!res.valid) {
        res.questions.clearRetainingCapacity();
        res.options.clearRetainingCapacity();
        res.questions.append(std.heap.c_allocator, .{ .type = 0, .start = 0, .end = 0 }) catch oom();
        res.options.append(std.heap.c_allocator, .{ .question = 0, .start = 0, .end = 0 }) catch oom();
        res.span_option.clearRetainingCapacity();
        res.span_option.appendNTimes(std.heap.c_allocator, -1, spans.items.len) catch oom();
    }
    return res;
}

/// Ports `clef_n_questions` (models/clef.cpp:193 @1579b0254): the head
/// always has the most spans a ubatch can hold, so its graph depends only on
/// `n_tokens`. Each span has a token or more and each question has an
/// option, so there is always a spare question for the padding options.
fn nQuestions(n_tokens: i64) usize {
    return @intCast(@divTrunc(n_tokens, 2) + 1);
}

/// Ports `clef_n_options` (models/clef.cpp:194 @1579b0254).
fn nOptions(n_tokens: i64) usize {
    return @intCast(@max(n_tokens - 1, 1));
}

/// Ports `llama_clef_head`'s `input_decision` (models/clef.cpp:197
/// @1579b0254): the pooling matrices and indices computed from the spans.
const InpDecision = struct {
    /// I32 `[n_tokens]`.
    tokens: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_tokens, n_questions]`: the mean over each question's span.
    pool_q: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_tokens, n_options]`: the mean over each option's span.
    pool_o: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_questions]`.
    question_type: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_options]`.
    option_question: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_options, n_questions]`: 0 where the option belongs to the
    /// question, -inf elsewhere.
    option_mask: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F32 `[n_questions, n_questions]`: -inf for the padding questions.
    question_mask: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F32 `[1]`, added to the scores: 0, or NaN on unusable input.
    status: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_tokens]`, `n_tokens` being the most spans.
    span_option: ?*llama.impl.llama_c.ggml_tensor = null,

    n_tokens: i64,
    n_questions: usize,
    n_options: usize,

    /// Ports `input_decision`'s constructor (models/clef.cpp:199 @1579b0254).
    fn init(ubatch: *const llama.batch.Ubatch) InpDecision {
        const n_tokens: i64 = ubatch.n_tokens;
        return .{ .n_tokens = n_tokens, .n_questions = nQuestions(n_tokens), .n_options = nOptions(n_tokens) };
    }

    /// Ports `input_decision`'s `set_input` (models/clef.cpp:202 @1579b0254).
    pub fn setInput(self: *InpDecision, ubatch_: ?*const llama.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const n_tokens: usize = @intCast(self.n_tokens);
        const nq = self.n_questions;
        const no = self.n_options;

        // A batch of embeddings has no token ids, and no usable spans.
        const no_tokens = std.heap.c_allocator.alloc(i32, if (ubatch.token != null) 0 else n_tokens) catch oom();
        defer std.heap.c_allocator.free(no_tokens);
        @memset(no_tokens, 0);
        const tok_src: *const anyopaque = if (ubatch.token != null) @ptrCast(ubatch.token) else @ptrCast(no_tokens.ptr);
        llama.impl.llama_c.ggml_backend_tensor_set(self.tokens, tok_src, 0, n_tokens * @sizeOf(i32));

        var spans = getSpans(ubatch);
        defer spans.deinit();
        const n_q_used: i32 = @intCast(spans.questions.items.len);
        llama.impl.assert(@as(usize, @intCast(n_q_used)) < nq and spans.options.items.len <= no, "models/clef.cpp", 209, "(size_t) n_q_used < n_questions && spans.options.size() <= n_options");
        llama.impl.assert(spans.span_option.items.len <= n_tokens, "models/clef.cpp", 210, "spans.span_option.size() <= (size_t) n_tokens");

        // The padding options belong to the first padding question, the
        // questions do not read the padding questions.
        spans.questions.appendNTimes(std.heap.c_allocator, .{ .type = 0, .start = 0, .end = 0 }, nq - spans.questions.items.len) catch oom();
        spans.options.appendNTimes(std.heap.c_allocator, .{ .question = n_q_used, .start = 0, .end = 0 }, no - spans.options.items.len) catch oom();

        const q_mask = std.heap.c_allocator.alloc(f32, nq * nq) catch oom();
        defer std.heap.c_allocator.free(q_mask);
        @memset(q_mask, 0.0);
        for (0..nq) |i| {
            @memset(q_mask[i * nq + @as(usize, @intCast(n_q_used)) .. (i + 1) * nq], -std.math.inf(f32));
        }
        llama.impl.llama_c.ggml_backend_tensor_set(self.question_mask, q_mask.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.question_mask));

        // scores are NaN if the spans cannot be used
        const status_data: f32 = if (spans.valid or ubatch.span == null) 0.0 else std.math.nan(f32);
        llama.impl.llama_c.ggml_backend_tensor_set(self.status, &status_data, 0, llama.impl.llama_c.ggml_nbytes(self.status));

        // row n_options is 0, used by non-option and padding spans
        const n_opt: i32 = @intCast(no);
        const span_option_data = std.heap.c_allocator.alloc(i32, n_tokens) catch oom();
        defer std.heap.c_allocator.free(span_option_data);
        @memset(span_option_data, n_opt);
        for (spans.span_option.items, 0..) |so, i| {
            span_option_data[i] = if (so < 0) n_opt else so;
        }
        llama.impl.llama_c.ggml_backend_tensor_set(self.span_option, span_option_data.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.span_option));

        const pool_q_data = std.heap.c_allocator.alloc(f32, n_tokens * nq) catch oom();
        defer std.heap.c_allocator.free(pool_q_data);
        @memset(pool_q_data, 0.0);
        const types = std.heap.c_allocator.alloc(i32, nq) catch oom();
        defer std.heap.c_allocator.free(types);
        for (spans.questions.items, 0..) |q, i| {
            var j = q.start;
            while (j < q.end) : (j += 1) {
                pool_q_data[i * n_tokens + @as(usize, @intCast(j))] = 1.0 / @as(f32, @floatFromInt(q.end - q.start));
            }
            types[i] = q.type;
        }

        const pool_o_data = std.heap.c_allocator.alloc(f32, n_tokens * no) catch oom();
        defer std.heap.c_allocator.free(pool_o_data);
        @memset(pool_o_data, 0.0);
        const owner = std.heap.c_allocator.alloc(i32, no) catch oom();
        defer std.heap.c_allocator.free(owner);
        const mask = std.heap.c_allocator.alloc(f32, no * nq) catch oom();
        defer std.heap.c_allocator.free(mask);
        @memset(mask, -std.math.inf(f32));
        for (spans.options.items, 0..) |o, i| {
            var j = o.start;
            while (j < o.end) : (j += 1) {
                pool_o_data[i * n_tokens + @as(usize, @intCast(j))] = 1.0 / @as(f32, @floatFromInt(o.end - o.start));
            }
            owner[i] = o.question;
            mask[@as(usize, @intCast(o.question)) * no + i] = 0.0;
        }
        // A padding question reads all options, a row of -inf gives NaN.
        @memset(mask[@as(usize, @intCast(n_q_used)) * no ..], 0.0);

        llama.impl.llama_c.ggml_backend_tensor_set(self.pool_q, pool_q_data.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.pool_q));
        llama.impl.llama_c.ggml_backend_tensor_set(self.pool_o, pool_o_data.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.pool_o));
        llama.impl.llama_c.ggml_backend_tensor_set(self.question_type, types.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.question_type));
        llama.impl.llama_c.ggml_backend_tensor_set(self.option_question, owner.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.option_question));
        llama.impl.llama_c.ggml_backend_tensor_set(self.option_mask, mask.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.option_mask));
    }

    /// Ports `input_decision`'s `can_reuse` (models/clef.cpp:264 @1579b0254):
    /// `set_input` computes the values again, so only the shapes must match.
    pub fn canReuse(self: *InpDecision, params: *const llama.graph.Params) bool {
        return params.ubatch.n_tokens == @as(u32, @intCast(self.n_tokens));
    }
};

/// Ports `llm_graph_input_attn_clef` (models/clef.cpp:344 @1579b0254): a
/// causal mask by batch order, since the tokens of an image share one
/// position. The C++ derives from `llm_graph_input_attn_no_cache` and
/// overrides `set_input`; here the base is a member the attention reads.
const InpAttnClef = struct {
    base: llama.graph.InpAttnNoCache,

    fn fillMask(comptime T: type, data: [*]T, ubatch: *const llama.batch.Ubatch, n_kv: usize, zero: T, ninf: T) void {
        const n_tokens: usize = ubatch.n_tokens;
        for (0..n_tokens) |j1| {
            for (0..n_kv) |j0| {
                const visible = j0 <= j1 and ubatch.seq_id[j0][0] == ubatch.seq_id[j1][0];
                data[j1 * n_kv + j0] = if (visible) zero else ninf;
            }
        }
    }

    /// Ports `llm_graph_input_attn_clef`'s `set_input` (models/clef.cpp:348
    /// @1579b0254): the mask is `n_kv` wide, padded past the batch.
    pub fn setInput(self: *InpAttnClef, ubatch_: ?*const llama.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        const m = self.base.self_attn_mask.raw.?;
        const n_kv: usize = @intCast(m.ne[0]);
        llama.impl.assert(llama.impl.llama_c.ggml_backend_buffer_is_host(m.buffer), "models/clef.cpp", 361, "ggml_backend_buffer_is_host(self_attn_mask.raw->buffer)");
        if (m.type == llama.impl.llama_c.GGML_TYPE_F16) {
            fillMask(u16, @ptrCast(@alignCast(m.data)), ubatch, n_kv, llama.impl.llama_c.ggml_fp32_to_fp16(0.0), llama.impl.llama_c.ggml_fp32_to_fp16(-std.math.inf(f32)));
        } else {
            fillMask(f32, @ptrCast(@alignCast(m.data)), ubatch, n_kv, 0.0, -std.math.inf(f32));
        }
    }
};

// -----------------------------------------------------------------------------
// The graph

/// Ports `llama_clef_head`'s `build_attn_inp_causal` (models/clef.cpp:371
/// @1579b0254): `build_attn_inp_no_cache` with a causal mask even when the
/// batch takes the encoder path, for the attention layers of the backbone.
pub fn buildAttnInpCausal(b: *const llama.graph.Builder) *llama.graph.InpAttnNoCache {
    const inp = std.heap.c_allocator.create(InpAttnClef) catch oom();
    inp.* = .{ .base = .{ .hparams = b.hparams, .cparams = b.cparams.*, .debug = 0 } };

    const type_mask: llama.impl.llama_c.enum_ggml_type = if (b.cparams.flash_attn) llama.impl.llama_c.GGML_TYPE_F16 else llama.impl.llama_c.GGML_TYPE_F32;

    // `GGML_PAD(n_tokens, 256)`.
    const n_kv: i64 = @divTrunc(b.n_tokens + 255, 256) * 256;
    inp.base.self_attn_mask.raw = llama.impl.llama_c.ggml_new_tensor_4d(b.ctx0, type_mask, n_kv, b.n_tokens, 1, 1);
    llama.impl.llama_c.ggml_set_input(inp.base.self_attn_mask.raw);
    b.cb(inp.base.self_attn_mask.raw.?, "self_kq_mask", -1);

    return &b.res.addInput(InpAttnClef, inp).base;
}

/// Ports the constructor of `llama_model_clef`'s `graph`
/// (models/clef.cpp:285 @1579b0254): the backbone is
/// `llama_model_qwen35::graph`'s without the memory module, and the head is
/// always evaluated.
fn buildGraph(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const n_embd_head: i64 = hp.nEmbdHeadV(0);

    llama.impl.assert(n_embd_head == hp.nEmbdHeadK(0), "models/clef.cpp", 289, "n_embd_head == hparams.n_embd_head_k()");

    var inpL = b.buildInpEmbd(model.tok_embd.?);

    const inp_pos = b.buildInpPos();

    const inp_attn = buildAttnInpCausal(b);

    var il: c_int = 0;
    while (il < b.n_layer) : (il += 1) {
        const layer = &model.layers[@intCast(il)];
        const inpSA = inpL;

        var cur = b.buildNorm(inpL, layer.attn_norm, null, .rms, il);
        b.cb(cur, "attn_norm", il);

        if (hp.isRecr(@intCast(il))) {
            cur = buildLayerAttnLinear(model, b, cur, il);
        } else {
            cur = buildLayerAttn(model, b, inp_attn, cur, inp_pos, il);
        }

        cur = llama.impl.llama_c.ggml_add(ctx, cur, inpSA);
        b.cb(cur, "attn_residual", il);

        const ffn_residual = cur;

        cur = b.buildNorm(cur, layer.attn_post_norm, null, .rms, il);
        b.cb(cur, "attn_post_norm", il);

        cur = b.buildFfn(cur, layer.ffn_up, null, layer.ffn_gate, null, layer.ffn_down, null, null, .silu, .par, il);
        b.cb(cur, "ffn_out", il);

        cur = llama.impl.llama_c.ggml_add(ctx, cur, ffn_residual);
        b.cb(cur, "l_out", il);

        inpL = cur;
    }

    var cur = b.buildNorm(inpL, model.output_norm, null, .rms, -1);
    b.cb(cur, "result_norm", -1);

    // The head is always evaluated, so that the graph has the same nodes for every batch.
    cur = buildHead(&model.clef, b, cur);

    b.res.t_embd = cur;
}

/// Ports `llama_model_clef::graph`'s `build_layer_attn` (models/clef.cpp:383
/// @1579b0254): Qwen3.5's gated full attention, over the batch alone.
fn buildLayerAttn(model: *const llama.model.Model, b: *const llama.graph.Builder, inp: *llama.graph.InpAttnNoCache, cur_: *llama.impl.llama_c.ggml_tensor, inp_pos: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const layer = &model.layers[@intCast(il)];
    const hp = b.hparams;
    const n_embd_head: i64 = hp.nEmbdHeadV(0);
    const n_head = b.n_head;
    const n_head_kv = b.n_head_kv;
    const n_tokens = b.n_tokens;

    // The Q projection outputs the query and the gate.
    const qkv = b.buildQkvHeads(layer, cur_, n_embd_head * 2, n_head, n_embd_head, n_head_kv, n_embd_head, n_head_kv, il, false);
    const Qcur_full = qkv.q;
    var Kcur = qkv.k;
    var Vcur = qkv.v;

    const es = llama.impl.llama_c.ggml_element_size(Qcur_full);
    const head_sz: usize = @intCast(n_embd_head);
    var Qcur = llama.impl.llama_c.ggml_view_3d(ctx, Qcur_full, n_embd_head, n_head, n_tokens, es * head_sz * 2, es * head_sz * 2 * @as(usize, @intCast(n_head)), 0);

    Qcur = b.buildNorm(Qcur, layer.attn_q_norm, null, .rms, il);
    b.cb(Qcur, "Qcur_normed", il);

    Kcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = b.buildNorm(Kcur, layer.attn_k_norm, null, .rms, il);
    b.cb(Kcur, "Kcur_normed", il);

    var gate = llama.impl.llama_c.ggml_view_3d(ctx, Qcur_full, n_embd_head, n_head, n_tokens, es * head_sz * 2, es * head_sz * 2 * @as(usize, @intCast(n_head)), es * head_sz);
    gate = llama.impl.llama_c.ggml_cont_2d(ctx, gate, n_embd_head * n_head, n_tokens);

    Vcur = llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, n_embd_head, n_head_kv, n_tokens);

    Qcur = b.buildRope(Qcur, inp_pos, il);
    Kcur = b.buildRope(Kcur, inp_pos, il);

    const kq_scale: f32 = if (hp.f_attention_scale == 0.0) 1.0 / stdlib.libm.sqrtfInt(n_embd_head) else hp.f_attention_scale;

    var cur = b.buildAttn(inp, null, null, Qcur, Kcur, Vcur, null, null, null, kq_scale, il);
    b.cb(cur, "attn_pregate", il);

    cur = llama.impl.llama_c.ggml_mul(ctx, cur, llama.impl.llama_c.ggml_sigmoid(ctx, gate));

    cur = b.buildLoraMm(layer.wo.?, cur);
    b.cb(cur, "attn_output", il);

    return cur;
}

/// Ports `llama_model_clef::graph`'s `build_layer_attn_linear`
/// (models/clef.cpp:435 @1579b0254): the gated delta net over the whole
/// batch, its conv and recurrent states starting from zero and not kept.
fn buildLayerAttnLinear(model: *const llama.model.Model, b: *const llama.graph.Builder, cur_: *llama.impl.llama_c.ggml_tensor, il: c_int) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const layer = &model.layers[@intCast(il)];
    const hp = b.hparams;
    const n_tokens = b.n_tokens;

    const d_inner: i64 = hp.ssm_d_inner;
    const head_k_dim: i64 = hp.ssm_d_state;
    const num_k_heads: i64 = hp.ssm_n_group;
    const num_v_heads: i64 = hp.ssm_dt_rank;
    const head_v_dim: i64 = @divTrunc(d_inner, num_v_heads);
    const n_seqs: i64 = 1;

    var qkv_mixed = b.buildLoraMm(layer.wqkv.?, cur_);
    qkv_mixed = llama.impl.llama_c.ggml_reshape_3d(ctx, qkv_mixed, qkv_mixed.ne[0], n_tokens, n_seqs);

    const z = b.buildLoraMm(layer.wqkv_gate.?, cur_);

    var beta = b.buildLoraMm(layer.ssm_beta.?, cur_);
    beta = llama.impl.llama_c.ggml_reshape_4d(ctx, beta, 1, num_v_heads, n_tokens, n_seqs);
    beta = llama.impl.llama_c.ggml_sigmoid(ctx, beta);

    var alpha = b.buildLoraMm(layer.ssm_alpha.?, cur_);
    alpha = llama.impl.llama_c.ggml_reshape_3d(ctx, alpha, num_v_heads, n_tokens, n_seqs);

    var gate = llama.impl.llama_c.ggml_softplus(ctx, llama.impl.llama_c.ggml_add(ctx, alpha, layer.ssm_dt));
    gate = llama.impl.llama_c.ggml_mul(ctx, gate, layer.ssm_a);
    gate = llama.impl.llama_c.ggml_reshape_4d(ctx, gate, 1, num_v_heads, n_tokens, n_seqs);

    const conv_kernel_size = layer.ssm_conv1d.?.ne[0];
    const conv_channels = d_inner + 2 * num_k_heads * head_k_dim;

    const conv_states = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_3d(ctx, llama.impl.llama_c.GGML_TYPE_F32, conv_kernel_size - 1, conv_channels, n_seqs), 0.0);
    const conv_input = llama.impl.llama_c.ggml_concat(ctx, conv_states, llama.impl.llama_c.ggml_transpose(ctx, qkv_mixed), 0);

    const conv_out = llama.impl.llama_c.ggml_silu(ctx, llama.impl.llama_c.ggml_ssm_conv(ctx, conv_input, layer.ssm_conv1d));
    b.cb(conv_out, "conv_output_silu", il);

    const qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    const ty = conv_out.*.type;
    const nb1_qkv = llama.impl.llama_c.ggml_row_size(ty, qkv_dim);
    const nb2_qkv = nb1_qkv * @as(usize, @intCast(n_tokens));

    var q_conv = llama.impl.llama_c.ggml_view_4d(ctx, conv_out, head_k_dim, num_k_heads, n_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(ty, head_k_dim), nb1_qkv, nb2_qkv, 0);
    var k_conv = llama.impl.llama_c.ggml_view_4d(ctx, conv_out, head_k_dim, num_k_heads, n_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(ty, head_k_dim), nb1_qkv, nb2_qkv, @as(usize, @intCast(head_k_dim * num_k_heads)) * llama.impl.llama_c.ggml_element_size(conv_out));
    const v_conv = llama.impl.llama_c.ggml_view_4d(ctx, conv_out, head_v_dim, num_v_heads, n_tokens, n_seqs, llama.impl.llama_c.ggml_row_size(ty, head_v_dim), nb1_qkv, nb2_qkv, llama.impl.llama_c.ggml_row_size(ty, 2 * head_k_dim * num_k_heads));

    q_conv = llama.models.delta_net.buildGdnL2Norm(ctx, q_conv, hp.f_norm_rms_eps);
    k_conv = llama.models.delta_net.buildGdnL2Norm(ctx, k_conv, hp.f_norm_rms_eps);

    const state = llama.impl.llama_c.ggml_fill(ctx, llama.impl.llama_c.ggml_new_tensor_4d(ctx, llama.impl.llama_c.GGML_TYPE_F32, head_v_dim, head_v_dim, num_v_heads, n_seqs), 0.0);

    var output = llama.models.delta_net.buildDeltaNet(b, q_conv, k_conv, v_conv, gate, beta, state).out;
    b.cb(output, "attn_output", il);

    // The gated normalization.
    const z_4d = llama.impl.llama_c.ggml_reshape_4d(ctx, z, head_v_dim, num_v_heads, n_tokens, n_seqs);
    output = b.buildNorm(output, layer.ssm_norm, null, .rms, il);
    output = llama.impl.llama_c.ggml_mul(ctx, output, llama.impl.llama_c.ggml_silu(ctx, z_4d));

    output = llama.impl.llama_c.ggml_reshape_3d(ctx, output, head_v_dim * num_v_heads, n_tokens, n_seqs);

    const cur = b.buildLoraMm(layer.ssm_out.?, output);
    b.cb(cur, "linear_attn_out", il);

    return llama.impl.llama_c.ggml_reshape_2d(ctx, cur, b.n_embd, n_tokens);
}

/// Ports `llama_clef_head`'s `build_head_norm` (models/clef.cpp:506
/// @1579b0254).
fn buildHeadNorm(b: *const llama.graph.Builder, cur: *llama.impl.llama_c.ggml_tensor, n: *const Norm) *llama.impl.llama_c.ggml_tensor {
    return b.buildNorm(cur, n.w, n.b, .norm, -1);
}

/// Ports `llama_clef_head`'s `build_head_attn` (models/clef.cpp:511
/// @1579b0254): multi-head attention of `q` `[n_embd_h, n_q]` over `kv`
/// `[n_embd_h, n_kv]`, with `kq_mask` `[n_kv, n_q]` or none.
fn buildHeadAttn(st: *const Head, b: *const llama.graph.Builder, q: *llama.impl.llama_c.ggml_tensor, kv: *llama.impl.llama_c.ggml_tensor, a: *const Attn, kq_mask: ?*llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const n_embd_h = q.ne[0];
    const n_head_h: i64 = st.n_head_decision;
    const d_head = @divTrunc(n_embd_h, n_head_h);
    const n_q = q.ne[1];
    const n_kv = kv.ne[1];

    var Qcur = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(a.wq.?, q), a.bq);
    var Kcur = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(a.wk.?, kv), a.bk);
    var Vcur = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(a.wv.?, kv), a.bv);

    Qcur = llama.impl.llama_c.ggml_permute(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, Qcur, d_head, n_head_h, n_q), 0, 2, 1, 3); // [d_head, n_q,  n_head]
    Kcur = llama.impl.llama_c.ggml_permute(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, Kcur, d_head, n_head_h, n_kv), 0, 2, 1, 3); // [d_head, n_kv, n_head]
    Vcur = llama.impl.llama_c.ggml_permute(ctx, llama.impl.llama_c.ggml_reshape_3d(ctx, Vcur, d_head, n_head_h, n_kv), 1, 2, 0, 3); // [n_kv, d_head, n_head]
    Vcur = llama.impl.llama_c.ggml_cont(ctx, Vcur);

    var kq = llama.impl.llama_c.ggml_mul_mat(ctx, Kcur, Qcur); // [n_kv, n_q, n_head]
    kq = llama.impl.llama_c.ggml_soft_max_ext(ctx, kq, kq_mask, 1.0 / stdlib.libm.sqrtfInt(d_head), 0.0);

    var cur = llama.impl.llama_c.ggml_mul_mat(ctx, Vcur, kq); // [d_head, n_q, n_head]
    cur = llama.impl.llama_c.ggml_cont_2d(ctx, llama.impl.llama_c.ggml_permute(ctx, cur, 0, 2, 1, 3), n_embd_h, n_q);

    return llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(a.wo.?, cur), a.bo);
}

/// Ports `llama_clef_head`'s `build_head_ffn` (models/clef.cpp:538
/// @1579b0254).
fn buildHeadFfn(b: *const llama.graph.Builder, cur_: *llama.impl.llama_c.ggml_tensor, layer: *const HeadLayer) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    var cur = buildHeadNorm(b, cur_, &layer.ffn_norm);
    cur = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(layer.ffn_up.?, cur), layer.ffn_up_b);
    cur = llama.impl.llama_c.ggml_gelu_erf(ctx, cur);
    return llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(layer.ffn_down.?, cur), layer.ffn_down_b);
}

/// Ports `llama_clef_head`'s `build` (models/clef.cpp:548 @1579b0254),
/// `JointSchemaHead` in the model repository's `joint_schema_model.py`:
/// sets `t_embd_span` to the score of each span (see
/// `llama_batch_ext_set_pool_span_type`).
///
/// Parameters:
/// - `hidden`: `[n_embd, n_tokens]`.
///
/// Return: `[1, n_tokens]`, unused without spans.
pub fn buildHead(st: *const Head, b: *const llama.graph.Builder, hidden_: *llama.impl.llama_c.ggml_tensor) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;

    const n_embd = hidden_.ne[0];
    const n_tokens = hidden_.ne[1];

    const inp = std.heap.c_allocator.create(InpDecision) catch oom();
    inp.* = InpDecision.init(b.ubatch);
    _ = b.res.addInput(InpDecision, inp);

    const n_questions: i64 = @intCast(inp.n_questions);
    const n_options: i64 = @intCast(inp.n_options);

    inp.tokens = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, n_tokens);
    inp.pool_q = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_tokens, n_questions);
    inp.pool_o = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_tokens, n_options);
    inp.question_type = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, n_questions);
    inp.option_question = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, n_options);
    inp.option_mask = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_options, n_questions);
    inp.question_mask = llama.impl.llama_c.ggml_new_tensor_2d(ctx, llama.impl.llama_c.GGML_TYPE_F32, n_questions, n_questions);
    inp.status = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_F32, 1);
    for ([_]?*llama.impl.llama_c.ggml_tensor{ inp.tokens, inp.pool_q, inp.pool_o, inp.question_type, inp.option_question, inp.option_mask, inp.question_mask, inp.status }) |t| {
        llama.impl.llama_c.ggml_set_input(t);
    }
    inp.span_option = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, n_tokens);
    llama.impl.llama_c.ggml_set_input(inp.span_option);

    const hidden = buildHeadNorm(b, hidden_, &st.hidden_norm);

    const memory = b.buildLoraMm(st.proj_memory.?, hidden); // [n_embd_h, n_tokens]

    const n_embd_h = memory.*.ne[0];

    // The hidden state of the last token.
    const global = llama.impl.llama_c.ggml_view_2d(ctx, hidden, n_embd, 1, hidden.nb[1], @as(usize, @intCast(n_tokens - 1)) * hidden.nb[1]);

    // The mean of the hidden states over each span.
    const hidden_t = llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_transpose(ctx, hidden));
    const question = llama.impl.llama_c.ggml_mul_mat(ctx, hidden_t, inp.pool_q); // [n_embd, n_questions]
    const opt_ctx = llama.impl.llama_c.ggml_mul_mat(ctx, hidden_t, inp.pool_o); // [n_embd, n_options]

    // The mean of the output embeddings of each option's tokens.
    var lexical = llama.impl.llama_c.ggml_get_rows(ctx, st.output_lexical, inp.tokens);
    lexical = llama.impl.llama_c.ggml_mul_mat(ctx, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_transpose(ctx, lexical)), inp.pool_o); // [n_embd, n_options]

    // One query per option.
    var options = b.buildLoraMm(st.proj_option_context.?, opt_ctx);
    options = llama.impl.llama_c.ggml_add(ctx, options, b.buildLoraMm(st.proj_option_lexical.?, lexical));
    options = llama.impl.llama_c.ggml_add(ctx, options, llama.impl.llama_c.ggml_get_rows(ctx, b.buildLoraMm(st.proj_option_question.?, question), inp.option_question));

    // The options read the prompt.
    var il: u32 = 0;
    while (il < st.n_layer_routing) : (il += 1) {
        const layer = &st.head_layers[il];

        const cur = buildHeadAttn(st, b, buildHeadNorm(b, options, &layer.cross_norm), buildHeadNorm(b, memory, &layer.cross_norm_kv), &layer.cross_attn, null);
        options = llama.impl.llama_c.ggml_add(ctx, options, cur);
        options = llama.impl.llama_c.ggml_add(ctx, options, buildHeadFfn(b, options, layer));
    }
    b.cb(options, "decision_options", -1);

    // One vector per question: its text, a summary of its options, the end
    // of the prompt and its type.
    var fields = b.buildLoraMm(st.proj_question.?, question); // [n_embd_h, n_questions]
    {
        // Each question weights its own options.
        var weights = llama.impl.llama_c.ggml_mul_mat(ctx, options, fields); // [n_options, n_questions]
        weights = llama.impl.llama_c.ggml_scale(ctx, weights, 1.0 / stdlib.libm.sqrtfInt(n_embd_h));
        weights = llama.impl.llama_c.ggml_soft_max(ctx, llama.impl.llama_c.ggml_add(ctx, weights, inp.option_mask));

        const summary = llama.impl.llama_c.ggml_mul_mat(ctx, llama.impl.llama_c.ggml_cont(ctx, llama.impl.llama_c.ggml_transpose(ctx, options)), weights);

        fields = llama.impl.llama_c.ggml_add(ctx, fields, buildHeadNorm(b, summary, &st.option_summary_norm));
        fields = llama.impl.llama_c.ggml_add(ctx, fields, b.buildLoraMm(st.proj_global.?, global));
        fields = llama.impl.llama_c.ggml_add(ctx, fields, llama.impl.llama_c.ggml_get_rows(ctx, st.type_embd, inp.question_type));
    }

    // The questions read each other and the prompt.
    il = st.n_layer_routing;
    while (il < st.head_layers.len) : (il += 1) {
        const layer = &st.head_layers[il];

        var cur = buildHeadNorm(b, fields, &layer.self_norm);
        fields = llama.impl.llama_c.ggml_add(ctx, fields, buildHeadAttn(st, b, cur, cur, &layer.self_attn, inp.question_mask));

        cur = buildHeadNorm(b, fields, &layer.cross_norm);
        fields = llama.impl.llama_c.ggml_add(ctx, fields, buildHeadAttn(st, b, cur, memory, &layer.cross_attn, null));

        fields = llama.impl.llama_c.ggml_add(ctx, fields, buildHeadFfn(b, fields, layer));
    }
    fields = buildHeadNorm(b, fields, &st.field_norm);
    b.cb(fields, "decision_fields", -1);

    const eps: f32 = 1e-12;

    // The prior: each option's output embeddings against its question and
    // the end of the prompt.
    var anchor = llama.impl.llama_c.ggml_l2_norm(ctx, llama.impl.llama_c.ggml_add(ctx, question, global), eps);
    anchor = llama.impl.llama_c.ggml_get_rows(ctx, anchor, inp.option_question);
    const prior = llama.impl.llama_c.ggml_sum_rows(ctx, llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_l2_norm(ctx, lexical, eps), anchor)); // [1, n_options]

    // The joint score: each option against its question's vector.
    options = buildHeadNorm(b, options, &st.option_norm);
    const field = llama.impl.llama_c.ggml_get_rows(ctx, fields, inp.option_question); // [n_embd_h, n_options]

    const cosine = llama.impl.llama_c.ggml_sum_rows(ctx, llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_l2_norm(ctx, field, eps), llama.impl.llama_c.ggml_l2_norm(ctx, options, eps)));

    var features = llama.impl.llama_c.ggml_concat(ctx, field, options, 0);
    features = llama.impl.llama_c.ggml_concat(ctx, features, llama.impl.llama_c.ggml_mul(ctx, field, options), 0);
    features = llama.impl.llama_c.ggml_concat(ctx, features, llama.impl.llama_c.ggml_abs(ctx, llama.impl.llama_c.ggml_sub(ctx, field, options)), 0);

    var residual = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(st.scorer.?, features), st.scorer_b);
    residual = llama.impl.llama_c.ggml_gelu_erf(ctx, residual);
    residual = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(st.scorer_out.?, residual), st.scorer_out_b); // [1, n_options]

    const joint = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul(ctx, cosine, scaleAt(b, st, 1)), residual);

    var cur: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul(ctx, prior, scaleAt(b, st, 0)), llama.impl.llama_c.ggml_mul(ctx, joint, scaleAt(b, st, 2)));

    // one row per span: the score of an option, 0 for a question
    {
        var span: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_pad(ctx, cur, 0, 1, 0, 0);
        span = llama.impl.llama_c.ggml_get_rows(ctx, span, inp.span_option);
        span = llama.impl.llama_c.ggml_add(ctx, span, inp.status);
        b.cb(span, "result_decision", -1);

        b.res.t_embd_span = span;

        llama.impl.llama_c.ggml_build_forward_expand(b.gf, span);
    }

    // unused without spans, kept so the graph is never empty
    cur = llama.impl.llama_c.ggml_pad(ctx, cur, 0, @intCast(n_tokens - cur.ne[1]), 0, 0);
    cur = llama.impl.llama_c.ggml_add(ctx, cur, inp.status);

    return cur;
}

/// The `scale` lambda of `build_head`: element `i` of `scales`.
fn scaleAt(b: *const llama.graph.Builder, st: *const Head, i: usize) *llama.impl.llama_c.ggml_tensor {
    return llama.impl.llama_c.ggml_view_1d(b.ctx0, st.scales, 1, i * llama.impl.llama_c.ggml_element_size(st.scales));
}

/// Ports `llama_model_qwen35`'s `graph_nodes_per_tensor` (src/models/models.h:2980
/// @1579b0254), which `llama_model_clef` inherits: the graph size budget, in nodes per model tensor.
///
/// Return: 32.
pub fn graphNodesPerTensor(_: *const llama.model.Model) u32 {
    return 32;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "a batch without spans falls back to one empty question and option" {
    var ub: llama.batch.Ubatch = .{};
    var spans = getSpans(&ub);
    defer spans.deinit();
    try std.testing.expect(!spans.valid);
    try std.testing.expectEqual(@as(usize, 1), spans.questions.items.len);
    try std.testing.expectEqual(@as(usize, 1), spans.options.items.len);
}

test "a question with its options makes valid spans" {
    var tok = [_]i32{ 5, 6, 7, 8, 9, 10, 11 };
    var span = [_]i32{ 0, 1, 1, 0, 2, 0, 3 };
    var span_type = [_]i32{ 0, 2, 2, 0, 4, 0, 4 };
    var ub: llama.batch.Ubatch = .{ .n_tokens = tok.len, .n_seqs_unq = 1, .token = &tok, .span = &span, .span_type = &span_type };
    var spans = getSpans(&ub);
    defer spans.deinit();
    try std.testing.expect(spans.valid);
    try std.testing.expectEqual(@as(usize, 1), spans.questions.items.len);
    try std.testing.expectEqual(@as(i32, 1), spans.questions.items[0].type);
    try std.testing.expectEqual(@as(i32, 1), spans.questions.items[0].start);
    try std.testing.expectEqual(@as(i32, 3), spans.questions.items[0].end);
    try std.testing.expectEqual(@as(usize, 2), spans.options.items.len);
    try std.testing.expectEqual(@as(i32, 6), spans.options.items[1].start);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1 }, spans.span_option.items);
}

test "an option before any question, or a question without one, is unusable" {
    var tok = [_]i32{ 1, 2, 3 };
    var span = [_]i32{ 1, 0, 2 };
    var type1 = [_]i32{ 4, 0, 1 };
    var ub: llama.batch.Ubatch = .{ .n_tokens = tok.len, .n_seqs_unq = 1, .token = &tok, .span = &span, .span_type = &type1 };
    var spans = getSpans(&ub);
    try std.testing.expect(!spans.valid);
    spans.deinit();
    var type2 = [_]i32{ 1, 0, 3 };
    ub.span_type = &type2;
    spans = getSpans(&ub);
    defer spans.deinit();
    try std.testing.expect(!spans.valid);
}
