//! vLLM Decision 2.0: a decision model. A Qwen3 backbone, then a head that
//! scores each option the batch marks against the batch's one question --
//! one score per option, not logits.
//!
//! The batch says what the head reads through its pool spans
//! (`llama_batch_ext_set_pool_span`, `llama_batch_ext_set_pool_span_type`),
//! as for CLEF (`clef.zig`): spans typed as the text of a question or of an
//! option. The head reads the hidden state of the last entry of each span,
//! so those entries must be outputs, and outputs one row per span. A batch
//! with no usable spans still runs the head, over one option at output row
//! 0, so that the graph has the same nodes for every batch.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/vllm-decision2.cpp` at v1.1.1
//! (`1579b0254`): `llama_model_vllm_decision2`'s `load_arch_hparams`,
//! `load_arch_tensors` and `build_arch_graph`, `decision2_rows` and
//! `decision2_get_rows`, the graph input `input_decision`, and its `graph`
//! with `build_head`; and from `llama.cpp/src/models/models.h`,
//! `llama_model_vllm_decision2`'s members.

const std = @import("std");
const llama = @import("../module.zig");
const stdlib = @import("stdlib");

fn oom() noreturn {
    llama.impl.abort("models/vllm-decision2.cpp", 0, "out of memory");
}

/// The members `llama_model_vllm_decision2` adds to its base
/// (src/models/models.h:628 @1579b0254), kept on the `Model` as
/// `vllm_decision2`, which only this file reads or writes. The tensors are
/// the model's; the state owns nothing.
pub const State = struct {
    option_norm: ?*llama.impl.llama_c.ggml_tensor = null,
    option_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    query_norm: ?*llama.impl.llama_c.ggml_tensor = null,
    query_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    key: ?*llama.impl.llama_c.ggml_tensor = null,
    query: ?*llama.impl.llama_c.ggml_tensor = null,
    option_mlp: ?*llama.impl.llama_c.ggml_tensor = null,
    option_mlp_b: ?*llama.impl.llama_c.ggml_tensor = null,
    query_mlp: ?*llama.impl.llama_c.ggml_tensor = null,
    scorer_out: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Ports `llama_model_vllm_decision2`'s `load_arch_hparams`
/// (models/vllm-decision2.cpp:7 @1579b0254).
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    try llama.models.qwen3.loadArchHparams(self, ml, exc);

    const hp = &self.hparams;

    // Used by the head.
    hp.f_norm_eps = (try ml.meta.getKey(f32, .attention_layernorm_eps, true, exc)).?;

    // the output is one score per span, see llama_batch_ext_set_pool_span_type()
    hp.n_embd_out_impl = 1;
}

/// Ports `llama_model_vllm_decision2`'s `load_arch_tensors`
/// (models/vllm-decision2.cpp:17 @1579b0254).
pub fn loadArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    try llama.models.qwen3.loadArchTensors(self, ml, exc);

    const l = self.loadLocals();
    const n_embd = l.n_embd;
    const st = &self.vllm_decision2;

    const name_key = (llama.loader.Tn{ .tensor = .decision_key, .suffix = "weight" }).str();
    const w_key = ml.getWeight(name_key.slice()) orelse {
        return exc.throw(.runtime_error, "the decision head is missing", .{});
    };
    const n_embd_h: i64 = w_key.tensor.ne[1];

    st.option_norm = try self.createTensor(.{ .tensor = .decision_option_norm, .suffix = "weight" }, &.{n_embd}, 0, exc);
    st.option_norm_b = try self.createTensor(.{ .tensor = .decision_option_norm, .suffix = "bias" }, &.{n_embd}, 0, exc);
    st.query_norm = try self.createTensor(.{ .tensor = .decision_query_norm, .suffix = "weight" }, &.{n_embd}, 0, exc);
    st.query_norm_b = try self.createTensor(.{ .tensor = .decision_query_norm, .suffix = "bias" }, &.{n_embd}, 0, exc);

    st.key = try self.createTensor(.{ .tensor = .decision_key, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);
    st.query = try self.createTensor(.{ .tensor = .decision_query, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);
    st.option_mlp = try self.createTensor(.{ .tensor = .decision_option_mlp, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);
    st.option_mlp_b = try self.createTensor(.{ .tensor = .decision_option_mlp, .suffix = "bias" }, &.{n_embd_h}, 0, exc);
    st.query_mlp = try self.createTensor(.{ .tensor = .decision_query_mlp, .suffix = "weight" }, &.{ n_embd, n_embd_h }, 0, exc);
    st.scorer_out = try self.createTensor(.{ .tensor = .decision_scorer_out, .suffix = "weight" }, &.{ n_embd_h, 1 }, 0, exc);
}

/// Ports `llama_model_vllm_decision2`'s `build_arch_graph`
/// (models/vllm-decision2.cpp:41 @1579b0254).
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, _: *const llama.graph.Params) void {
    buildGraph(model, b);
}

// -----------------------------------------------------------------------------
// The rows the head reads

/// Ports `decision2_rows` (models/vllm-decision2.cpp:46 @1579b0254): the
/// output rows the head reads, the last token of each option span and the
/// last token of the question span.
const Rows = struct {
    options: std.ArrayList(i32) = .empty,
    /// The option index of each span, -1 if not an option.
    span_option: std.ArrayList(i32) = .empty,
    query: i32 = 0,
    valid: bool = false,

    fn deinit(self: *Rows) void {
        self.options.deinit(std.heap.c_allocator);
        self.span_option.deinit(std.heap.c_allocator);
    }
};

/// Ports `decision2_get_rows` (models/vllm-decision2.cpp:55 @1579b0254): the
/// rows of the batch's spans (see `llama_batch_ext_set_pool_span_type`).
/// Without usable spans, one option at row 0.
///
/// Return: the rows, which the caller deinits.
fn getRows(ubatch: *const llama.batch.Ubatch) Rows {
    var res: Rows = .{};

    const n_tokens: i32 = @intCast(ubatch.n_tokens);
    var spans = llama.batch.ubatchGetSpans(std.heap.c_allocator, ubatch);
    defer spans.deinit(std.heap.c_allocator);
    var ok = spans.items.len != 0 and ubatch.n_seqs_unq == 1;

    // The output row of each token, -1 if the token has no output.
    const rows = std.heap.c_allocator.alloc(i32, @intCast(n_tokens)) catch oom();
    defer std.heap.c_allocator.free(rows);
    @memset(rows, -1);
    {
        var n: i32 = 0;
        for (rows, 0..) |*r, i| {
            if (ubatch.output[i] != 0) {
                r.* = n;
                n += 1;
            }
        }
    }

    var n_questions: i32 = 0;
    for (spans.items) |span| {
        const row = rows[@intCast(span.end - 1)];
        switch (span.type) {
            @backingInt(llama.batch.SpanType.decision_question_noul), @backingInt(llama.batch.SpanType.decision_question_choice), @backingInt(llama.batch.SpanType.decision_question_score) => {
                res.query = row;
                res.span_option.append(std.heap.c_allocator, -1) catch oom();
                n_questions += 1;
            },
            @backingInt(llama.batch.SpanType.decision_option) => {
                res.span_option.append(std.heap.c_allocator, @intCast(res.options.items.len)) catch oom();
                res.options.append(std.heap.c_allocator, row) catch oom();
            },
            else => ok = false,
        }
        ok = ok and row >= 0;
    }

    res.valid = ok and n_questions == 1 and res.options.items.len != 0;
    if (!res.valid) {
        res.options.clearRetainingCapacity();
        res.options.append(std.heap.c_allocator, 0) catch oom();
        res.span_option.clearRetainingCapacity();
        res.span_option.appendNTimes(std.heap.c_allocator, -1, spans.items.len) catch oom();
        res.query = 0;
    }
    return res;
}

/// Ports `decision2_n_options` (models/vllm-decision2.cpp:101 @1579b0254):
/// with no spans (e.g. reserve), the most options a batch can hold.
fn nOptions(ubatch: *const llama.batch.Ubatch, n_outputs: u32) usize {
    if (ubatch.span != null) {
        var rows = getRows(ubatch);
        defer rows.deinit();
        return rows.options.items.len;
    }
    return @max(n_outputs, 1);
}

/// Ports `input_decision` (models/vllm-decision2.cpp:105 @1579b0254), a
/// class of `llama_model_vllm_decision2`: the rows the head reads.
const InpDecision = struct {
    /// I32 `[n_options]`.
    options: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[1]`.
    query: ?*llama.impl.llama_c.ggml_tensor = null,
    /// F32 `[1]`, added to the scores: 0, or NaN on invalid input.
    status: ?*llama.impl.llama_c.ggml_tensor = null,
    /// I32 `[n_tokens]`, `n_tokens` being the most spans.
    span_option: ?*llama.impl.llama_c.ggml_tensor = null,

    n_tokens: i64,
    n_options: usize,

    /// Ports `input_decision`'s constructor (models/vllm-decision2.cpp:107
    /// @1579b0254).
    fn init(ubatch: *const llama.batch.Ubatch, n_outputs: u32) InpDecision {
        return .{ .n_tokens = ubatch.n_tokens, .n_options = nOptions(ubatch, n_outputs) };
    }

    /// Ports `input_decision`'s `set_input` (models/vllm-decision2.cpp:110
    /// @1579b0254).
    pub fn setInput(self: *InpDecision, ubatch_: ?*const llama.batch.Ubatch) void {
        const ubatch = ubatch_.?;
        var rows = getRows(ubatch);
        defer rows.deinit();
        llama.impl.assert(rows.options.items.len <= self.n_options and rows.span_option.items.len <= @as(usize, @intCast(self.n_tokens)), "models/vllm-decision2.cpp", 112, "rows.options.size() <= n_options && rows.span_option.size() <= (size_t) n_tokens");
        rows.options.appendNTimes(std.heap.c_allocator, 0, self.n_options - rows.options.items.len) catch oom();

        // scores are NaN if the spans cannot be used
        const status_data: f32 = if (rows.valid or ubatch.span == null) 0.0 else std.math.nan(f32);

        llama.impl.llama_c.ggml_backend_tensor_set(self.options, rows.options.items.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.options));
        llama.impl.llama_c.ggml_backend_tensor_set(self.query, &rows.query, 0, llama.impl.llama_c.ggml_nbytes(self.query));
        llama.impl.llama_c.ggml_backend_tensor_set(self.status, &status_data, 0, llama.impl.llama_c.ggml_nbytes(self.status));

        // row n_options is 0, used by non-option and padding spans
        const n_opt: i32 = @intCast(self.n_options);
        const span_option_data = std.heap.c_allocator.alloc(i32, @intCast(self.n_tokens)) catch oom();
        defer std.heap.c_allocator.free(span_option_data);
        @memset(span_option_data, n_opt);
        for (rows.span_option.items, 0..) |so, i| {
            span_option_data[i] = if (so < 0) n_opt else so;
        }
        llama.impl.llama_c.ggml_backend_tensor_set(self.span_option, span_option_data.ptr, 0, llama.impl.llama_c.ggml_nbytes(self.span_option));
    }

    /// Ports `input_decision`'s `can_reuse` (models/vllm-decision2.cpp:130
    /// @1579b0254): `set_input` computes the values again, so only the
    /// shapes must match.
    pub fn canReuse(self: *InpDecision, params: *const llama.graph.Params) bool {
        return params.ubatch.n_tokens == @as(u32, @intCast(self.n_tokens)) and nOptions(&params.ubatch, params.n_outputs) == self.n_options;
    }
};

// -----------------------------------------------------------------------------
// The graph

/// Ports the constructor of `llama_model_vllm_decision2`'s `graph`
/// (models/vllm-decision2.cpp:144 @1579b0254): Qwen3's backbone, then the
/// head, which is always evaluated so that the graph has the same nodes for
/// every batch.
fn buildGraph(model: *const llama.model.Model, b: *const llama.graph.Builder) void {
    const ctx = b.ctx0;

    const inp_decision = std.heap.c_allocator.create(InpDecision) catch oom();
    inp_decision.* = InpDecision.init(b.ubatch, @intCast(b.n_outputs));
    _ = b.res.addInput(InpDecision, inp_decision);

    var cur = llama.models.qwen3.buildBackbone(model, b);

    cur = buildHead(model, b, cur, inp_decision);

    // one row per span: the score of an option, 0 for a question
    {
        var span: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_pad(ctx, cur, 0, 1, 0, 0);
        span = llama.impl.llama_c.ggml_get_rows(ctx, span, inp_decision.span_option);
        span = llama.impl.llama_c.ggml_add(ctx, span, inp_decision.status);
        b.cb(span, "result_decision", -1);

        b.res.t_embd_span = span;

        llama.impl.llama_c.ggml_build_forward_expand(b.gf, span);
    }

    // unused without spans, kept so the graph is never empty
    cur = llama.impl.llama_c.ggml_pad(ctx, cur, 0, @intCast(b.n_outputs - cur.ne[1]), 0, 0);
    cur = llama.impl.llama_c.ggml_add(ctx, cur, inp_decision.status);

    b.res.t_embd = cur;

    llama.impl.llama_c.ggml_build_forward_expand(b.gf, cur);
}

/// Ports `llama_model_vllm_decision2::graph`'s `build_head`
/// (models/vllm-decision2.cpp:176 @1579b0254).
///
/// Parameters:
/// - `hidden`: `[n_embd, n_outputs]`.
///
/// Return: one score per option, `[1, n_options]`.
fn buildHead(model: *const llama.model.Model, b: *const llama.graph.Builder, hidden: *llama.impl.llama_c.ggml_tensor, inp: *InpDecision) *llama.impl.llama_c.ggml_tensor {
    const ctx = b.ctx0;
    const st = &model.vllm_decision2;

    inp.options = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, @intCast(inp.n_options));
    inp.query = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, 1);
    inp.status = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_F32, 1);
    for ([_]?*llama.impl.llama_c.ggml_tensor{ inp.options, inp.query, inp.status }) |t| {
        llama.impl.llama_c.ggml_set_input(t);
    }
    inp.span_option = llama.impl.llama_c.ggml_new_tensor_1d(ctx, llama.impl.llama_c.GGML_TYPE_I32, inp.n_tokens);
    llama.impl.llama_c.ggml_set_input(inp.span_option);

    var options: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_get_rows(ctx, hidden, inp.options); // [n_embd, n_options]
    var query: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_get_rows(ctx, hidden, inp.query); // [n_embd, 1]

    options = b.buildNorm(options, st.option_norm, st.option_norm_b, .norm, -1);
    query = b.buildNorm(query, st.query_norm, st.query_norm_b, .norm, -1);

    // The scaled dot product of the option key and the query.
    const k: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(st.key.?, options); // [n_embd_h, n_options]
    const q: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(st.query.?, query); // [n_embd_h, 1]
    var bilinear: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_sum_rows(ctx, llama.impl.llama_c.ggml_mul(ctx, k, q));
    bilinear = llama.impl.llama_c.ggml_scale(ctx, bilinear, 1.0 / stdlib.libm.sqrtfInt(k.ne[0])); // [1, n_options]

    var mlp: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, b.buildLoraMm(st.option_mlp.?, options), st.option_mlp_b);
    mlp = llama.impl.llama_c.ggml_add(ctx, mlp, b.buildLoraMm(st.query_mlp.?, query));
    mlp = llama.impl.llama_c.ggml_gelu_erf(ctx, mlp);
    const nonlinear: *llama.impl.llama_c.ggml_tensor = b.buildLoraMm(st.scorer_out.?, mlp); // [1, n_options]

    const scores: *llama.impl.llama_c.ggml_tensor = llama.impl.llama_c.ggml_add(ctx, bilinear, nonlinear);
    b.cb(scores, "decision_scores", -1);
    return scores;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
