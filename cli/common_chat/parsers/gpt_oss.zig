//! gpt-oss's Harmony format: `<|start|>assistant<|channel|>analysis|commentary|final<|message|>...<|end|>`,
//! tool calls addressed `to=functions.NAME` in the role or the channel
//! header.
//!
//! # Provenance
//!
//! Ports `llama.cpp/common/parsers/gpt-oss.cpp` (llama.cpp v1.1.1,
//! `1579b0254`). The parser is built in the order clang evaluates the C++
//! expressions, left to right, since a parser's id is its position.

const std = @import("std");
const common_chat = @import("../module.zig");
const json = @import("json");
const peg = @import("peg");

const Build = struct {
    a: std.mem.Allocator,
    inputs: *const common_chat.template.GenerationParams,
    has_tools: bool,
    has_response_format: bool,
    extract_reasoning: bool,
    cb: *common_chat.chat_peg.ChatBuilder = undefined,
    channel: peg.ParserId = undefined,
    constraint: peg.ParserId = undefined,
    in_role: peg.ParserId = undefined,
    in_channel: peg.ParserId = undefined,

    fn parser(self: *Build, p: *common_chat.chat_peg.ChatBuilder) peg.Error!peg.ParserId {
        self.cb = p;
        const b = &p.b;
        const start_assistant = try b.plus(try b.token("<|start|>"), try b.literal("assistant"));
        const start = try b.rule("start", start_assistant, false);
        const end = try b.rule("end", try b.token("<|end|>"), false);
        const content = try b.rule("message-content", try b.untilParser(try b.token("<|end|>")), false);
        self.channel = try b.plus(try b.token("<|channel|>"), try b.orr(try b.literal("commentary"), try b.literal("analysis")));
        const constrain_type = try b.chars("[A-Za-z0-9_-]", 1, -1);
        self.constraint = try b.optional(try b.plus(try b.plus(try b.chars("[ ]", 1, -1), try b.optional(try b.token("<|constrain|>"))), constrain_type));
        const channel = self.channel;
        const constraint = self.constraint;

        // Occasionally, gpt-oss-20b will prefix channels with this commentary
        const stray_commentary = try b.optional(try b.plus(try b.plus(try b.token("<|channel|>"), try b.literal("commentary")), try b.optional(try b.literal(" to=assistant"))));
        const start_analysis = try b.plus(try b.plus(try b.plus(stray_commentary, try b.token("<|channel|>")), try b.literal("analysis")), try b.token("<|message|>"));

        if (self.extract_reasoning) {
            _ = try b.rule("analysis", try b.plus(try b.plus(start_analysis, try p.reasoning(content)), end), false);
        } else {
            _ = try b.rule("analysis", try p.content(try b.plus(try b.plus(start_analysis, content), end)), false);
        }

        const analysis = try b.ref("analysis");
        var pre = try b.plus(try b.token("<|channel|>"), try b.literal("commentary"));
        pre = try b.plus(pre, try b.token("<|message|>"));
        pre = try b.plus(pre, try p.content(content));
        const preamble = try b.rule("preamble", try b.plus(pre, end), false);
        var fin = try b.plus(stray_commentary, try b.token("<|channel|>"));
        fin = try b.plus(fin, try b.literal("final"));
        fin = try b.plus(fin, constraint);
        fin = try b.plus(fin, try b.token("<|message|>"));
        const final_msg = try b.rule("final", try b.plus(fin, try p.content(content)), false);

        // Consume any unsolicited tool calls, e.g. builtin functions
        const unsolicited_body = try b.plus(try b.plus(try b.plus(try b.optional(channel), try b.literal(" to=")), content), end);
        const unsolicited = try b.rule("unsolicited", try b.atomic(unsolicited_body), false);

        const any = try b.rule("any", try b.orr(preamble, analysis), false);

        if (self.has_response_format) {
            var rf = try b.plus(try b.token("<|channel|>"), try b.literal("final"));
            rf = try b.plus(rf, constraint);
            rf = try b.plus(rf, try b.token("<|message|>"));
            rf = try b.plus(rf, try p.content(try b.schemaJson(try b.json(), "response-format-schema", &self.inputs.json_schema, false)));
            const response_format = try b.rule("response-format", rf, false);

            return b.plus(try b.plus(try b.zeroOrMore(try b.plus(start, analysis)), start), response_format);
        }

        if (self.has_tools and self.inputs.tool_choice.mode != .none) {
            self.in_role = try b.choiceEmpty();
            self.in_channel = try b.choiceEmpty();
            common_chat.parsers.foreachFunction(&self.inputs.tools, self, tool) catch |e| return common_chat.util.toPeg(e);

            // The recipient prefix is the trigger, so the grammar constrains the name that follows it
            const to_functions = try p.toolOpen(try b.literal(" to=functions."));
            const tool_call = try b.choice(&.{
                try b.triggerRuleStartRest("tool-call-in-role", try b.plus(start_assistant, to_functions), self.in_role),
                try b.triggerRuleStartRest("tool-call-in-channel", try b.plus(try b.plus(start_assistant, channel), to_functions), self.in_channel),
            });

            if (self.inputs.tool_choice.mode == .required) {
                return b.plus(try b.zeroOrMore(try b.plus(start, any)), tool_call);
            }

            return b.plus(try b.zeroOrMore(try b.plus(start, any)), try b.orr(tool_call, try b.plus(start, final_msg)));
        }

        return b.plus(try b.plus(try b.zeroOrMore(try b.plus(start, any)), start), try b.orr(final_msg, unsolicited));
    }

    fn tool(self: *Build, tool_index: usize, t: *json.Value) common_chat.exception.Error!void {
        self.toolPeg(tool_index, t) catch |e| return common_chat.util.fromPeg(e);
    }

    fn toolPeg(self: *Build, tool_index: usize, t: *json.Value) peg.Error!void {
        const p = self.cb;
        const b = &p.b;
        const function = t.at("function") catch |e| return common_chat.util.toPeg(common_chat.util.fromJson(e));
        const name = common_chat.parsers.functionName(t) catch |e| return common_chat.util.toPeg(e);
        const params = common_chat.msg.toolParameters(self.a, function) catch |e| return common_chat.util.toPeg(e);

        const func_name = try p.toolName(try b.literal(name));
        const constraint = self.constraint;
        const schema_name = try common_chat.parsers.indexName(self.a, "tool-", tool_index, "-schema");
        const args = try p.toolArgs(try b.schemaJson(try b.json(), schema_name, &params, false));

        // recipient in role header
        //   <|start|>assistant to=functions.NAME<|channel|>(commentary|analysis)[constraint]<|message|>ARGS
        const role_open = try b.plus(try b.plus(try b.plus(func_name, self.channel), constraint), try b.token("<|message|>"));
        try b.orAssign(&self.in_role, try b.rule(try common_chat.parsers.indexName(self.a, "tool-", tool_index, "-in-role"), try b.plus(try b.atomic(role_open), args), false));

        // recipient in channel header
        //   <|start|>assistant<|channel|>(commentary|analysis) to=functions.NAME[constraint]<|message|>ARGS
        const channel_open = try b.plus(try b.plus(func_name, constraint), try b.token("<|message|>"));
        try b.orAssign(&self.in_channel, try b.rule(try common_chat.parsers.indexName(self.a, "tool-", tool_index, "-in-channel"), try b.plus(try b.atomic(channel_open), args), false));
    }
};

/// The messages with each one's `reasoning_content` also as `thinking`, as
/// the gpt-oss template reads it, and the content of a message with tool
/// calls dropped. Part of `common_chat_params_init_gpt_oss`.
fn adjustMessages(a: std.mem.Allocator, messages: *const json.Value) common_chat.exception.Error!json.Value {
    var adjusted = json.Value.emptyArray();
    var it = @constCast(messages).items();
    while (it.next()) |item| {
        var msg = try item.value.clone(a);
        if (msg.contains("reasoning_content") and (msg.at("reasoning_content") catch |err| switch (err) {
            error.OutOfMemory, error.JsonError => unreachable,
        }).isString()) {
            const reasoning = try (msg.at("reasoning_content") catch |err| switch (err) {
                error.OutOfMemory, error.JsonError => unreachable,
            }).clone(a);
            msg.set(a, "thinking", reasoning) catch |e| return common_chat.util.fromJson(e);
            if (msg.contains("tool_calls")) {
                const tool_calls = msg.at("tool_calls") catch |err| switch (err) {
                    error.OutOfMemory, error.JsonError => unreachable,
                };
                if (tool_calls.isArray() and !tool_calls.empty()) {
                    msg.erase(a, "content") catch |e| return common_chat.util.fromJson(e);
                }
            }
        }
        adjusted.pushBack(a, msg) catch |e| return common_chat.util.fromJson(e);
    }
    return adjusted;
}

/// Ports `common_chat_params_init_gpt_oss` (parsers/gpt-oss.cpp:3 @1579b0254).
///
/// Return: owned by the arena `a`.
pub fn init(a: std.mem.Allocator, tmpl: *const common_chat.template.Template, inputs: *const common_chat.template.GenerationParams) common_chat.exception.Error!common_chat.params.ChatParams {
    var data: common_chat.params.ChatParams = .{};

    // Copy reasoning to the "thinking" field as expected by the gpt-oss template
    const adjusted_messages = try adjustMessages(a, &inputs.messages);

    var prompt = try common_chat.template.directApplyImpl(a, tmpl, inputs, &adjusted_messages, null, null);

    // Check if we need to replace the return token with end token during
    // inference and without generation prompt. For more details see:
    // https://github.com/ggml-org/llama.cpp/issues/15417
    if (inputs.is_inference and !inputs.add_generation_prompt) {
        const return_token = "<|return|>";
        const end_token = "<|end|>";
        try prompt.replaceLast(a, return_token, end_token);
    }

    data.prompt = prompt;
    data.generation_prompt = try common_chat.template.generationPromptImpl(a, tmpl, inputs, &adjusted_messages, null, null);
    try data.message_delimiters.add(a, .assistant, "<|start|>assistant");
    try data.message_delimiters.add(a, .user, "<|start|>user");
    try data.message_delimiters.add(a, .system, "<|start|>developer");
    try data.message_delimiters.add(a, .system, "<|start|>system");
    try data.message_delimiters.add(a, .tool, "<|start|>functions");

    data.format = .peg_native;
    data.supports_thinking = true;

    data.thinking_start_tag = "<|channel|>analysis<|message|>";
    try data.thinking_end_tags.append(a, "<|end|>");

    // These special tokens are required to parse properly
    try data.preserved_tokens.appendSlice(a, &.{ "<|channel|>", "<|constrain|>", "<|message|>", "<|start|>", "<|end|>" });

    // Adjust prompt for continuation
    if (inputs.hasContinuation()) {
        const m = &inputs.continue_msg;

        data.generation_prompt = try std.mem.concat(a, u8, &.{ "<|start|>assistant<|channel|>analysis<|message|>", m.reasoning_content });
        if (inputs.continue_final_message == .content) {
            data.generation_prompt = try std.mem.concat(a, u8, &.{ data.generation_prompt, "<|end|><|start|>assistant<|channel|>final<|message|>", try m.renderContent(a, "\n\n") });
        }

        try data.prompt.append(a, data.generation_prompt, false);
    }

    const has_tools = common_chat.parsers.hasTools(&inputs.tools);
    const has_response_format = !inputs.json_schema.isNull() and inputs.json_schema.isObject();
    const include_grammar = has_response_format or (has_tools and inputs.tool_choice.mode != .none);
    const extract_reasoning = inputs.reasoning_format != .none;

    var build: Build = .{
        .a = a,
        .inputs = inputs,
        .has_tools = has_tools,
        .has_response_format = has_response_format,
        .extract_reasoning = extract_reasoning,
    };
    data.parser = common_chat.chat_peg.buildChatPegParserTokens(a, inputs.specials, &build, Build.parser) catch |e| return common_chat.util.fromPeg(e);
    const arena = &data.parser.?;

    if (include_grammar) {
        // The grammar scans for the triggers itself, so the sampler runs it from the first token
        data.grammar_lazy = false;
        data.grammar = try common_chat.parsers.grammar(a, arena, !has_response_format and inputs.tool_choice.mode == .auto);
    }

    return data;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "openai-gpt-oss-120b.jinja applies with a tool and builds a parser and a grammar" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "llama.cpp/models/templates/openai-gpt-oss-120b.jinja", a, .limited(1 << 20));
    var t = try common_chat.template.Template.init(std.testing.allocator, src, "<s>", "</s>");
    defer t.deinit();
    var p: common_chat.template.GenerationParams = .{ .add_generation_prompt = true };
    p.messages = try json.parse(a, "[{\"role\":\"user\",\"content\":\"hi\"}]");
    p.tools = try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]");
    const data = try init(a, &t, &p);
    try std.testing.expectEqual(.peg_native, data.format);
    try std.testing.expect(data.prompt.parts.items.len > 0);
    try std.testing.expect(data.parser != null);
    try std.testing.expect(data.grammar.len > 0);
}
