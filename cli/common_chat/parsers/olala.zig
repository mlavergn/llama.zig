//! Olala: an assistant turn is a sequence of channels, each
//! `<|channel_start|>{name}<|content|>{text}<|channel_end|>` -- analysis
//! (reasoning), final (answer), then tools when the model calls some, as
//! `<toolcalls><call id="{id}"><name>{name}</name><arguments>{json}</arguments></call>...</toolcalls>`.
//! The generation prompt opens the analysis channel, and closes it right
//! away when reasoning is disabled.
//!
//! # Provenance
//!
//! Ports `llama.cpp/common/parsers/olala.cpp` (llama.cpp v1.1.1,
//! `1579b0254`). The parser is built in the order clang evaluates the C++
//! expressions, left to right, since a parser's id is its position.

const std = @import("std");
const common_chat = @import("../module.zig");
const json = @import("json");
const peg = @import("peg");

/// The lambda `build_chat_peg_parser` runs, and the state its
/// `foreach_function` callback shares.
const Build = struct {
    a: std.mem.Allocator,
    inputs: *const common_chat.template.GenerationParams,
    has_tools: bool,
    has_response_format: bool,
    extract_reasoning: bool,

    cb: *common_chat.chat_peg.ChatBuilder = undefined,
    channel_start: peg.ParserId = undefined,
    open_content: peg.ParserId = undefined,
    tool_choice: peg.ParserId = undefined,

    /// The lambda `open`: a channel's opener.
    fn open(self: *Build, name: []const u8) peg.Error!peg.ParserId {
        const b = &self.cb.b;
        return b.plus(try b.plus(self.channel_start, try b.literal(name)), self.open_content);
    }

    fn parser(self: *Build, p: *common_chat.chat_peg.ChatBuilder) peg.Error!peg.ParserId {
        self.cb = p;
        const b = &p.b;
        self.channel_start = try b.token("<|channel_start|>");
        const channel_end = try b.token("<|channel_end|>");
        self.open_content = try b.token("<|content|>");

        const start = try b.plus(try b.token("<|im_start|>"), try b.literal("assistant"));
        const text = try b.untilParser(try b.token("<|channel_end|>"));

        if (self.has_response_format) {
            // The answer must be bare JSON, so the analysis channel is consumed even when it is not extracted
            const reasoning = if (self.extract_reasoning) try p.reasoning(text) else text;
            const response = try p.content(try b.schemaJson(try b.json(), "response-format-schema", &self.inputs.json_schema, false));
            var out = try b.plus(start, try self.open("analysis"));
            out = try b.plus(out, reasoning);
            out = try b.plus(out, channel_end);
            const final_rule = try b.rule("response-format", try b.plus(try b.plus(try self.open("final"), response), channel_end), false);
            return b.plus(out, final_rule);
        }

        // Without extraction the analysis channel stays in the content with its markers
        const analysis_body = if (self.extract_reasoning)
            try b.plus(try b.plus(try self.open("analysis"), try p.reasoning(text)), channel_end)
        else
            try p.content(try b.plus(try b.plus(try self.open("analysis"), text), channel_end));
        const analysis = try b.rule("analysis", analysis_body, false);
        const final_msg = try b.rule("final", try b.plus(try b.plus(try self.open("final"), try p.content(text)), channel_end), false);

        if (self.has_tools and self.inputs.tool_choice.mode != .none) {
            self.tool_choice = try b.choiceEmpty();
            common_chat.parsers.foreachFunction(&self.inputs.tools, self, tool) catch |e| return common_chat.util.toPeg(e);

            // The tools channel opener is the trigger, tool markup written in the answer stays content
            const min_calls: c_int = if (self.inputs.tool_choice.mode == .required) 1 else 0;
            const max_calls: c_int = if (self.inputs.parallel_tool_calls) -1 else 1;
            const tools_start = try self.open("tools");
            var rest = try b.plus(try b.space(), try b.literal("<toolcalls>"));
            rest = try b.plus(rest, try b.space());
            rest = try b.plus(rest, try b.repeat(try b.plus(self.tool_choice, try b.space()), min_calls, max_calls));
            rest = try b.plus(rest, try b.literal("</toolcalls>"));
            rest = try b.plus(rest, try b.space());
            rest = try b.plus(rest, channel_end);
            const tools = try b.triggerRuleStartRest("tools", tools_start, rest);

            if (self.inputs.tool_choice.mode == .required) {
                return b.plus(try b.plus(try b.plus(start, analysis), try b.optional(final_msg)), tools);
            }
            const head = try b.plus(start, analysis);
            return b.plus(head, try b.orr(tools, try b.plus(final_msg, try b.optional(tools))));
        }

        return b.plus(try b.plus(start, analysis), final_msg);
    }

    fn tool(self: *Build, tool_index: usize, t: *json.Value) common_chat.exception.Error!void {
        const function = t.at("function") catch |e| return common_chat.util.fromJson(e);
        const name = try common_chat.parsers.functionName(t);
        const schema = try common_chat.msg.toolParameters(self.a, function);
        const rule = self.buildTool(tool_index, name, &schema) catch |e| return common_chat.util.fromPeg(e);
        self.cb.b.orAssign(&self.tool_choice, rule) catch |e| return common_chat.util.fromPeg(e);
    }

    fn buildTool(self: *Build, tool_index: usize, name: []const u8, schema: *const json.Value) peg.Error!peg.ParserId {
        const p = self.cb;
        const b = &p.b;
        var head = try b.plus(try b.literal("<call id=\""), try p.toolId(try b.until("\"")));
        head = try b.plus(head, try b.literal("\">"));
        head = try b.plus(head, try b.space());
        head = try b.plus(head, try b.literal("<name>"));
        head = try b.plus(head, try p.toolName(try b.literal(name)));
        head = try b.plus(head, try b.literal("</name>"));
        head = try b.plus(head, try b.space());
        head = try b.plus(head, try b.literal("<arguments>"));
        var call = try p.toolOpen(head);
        const schema_name = try common_chat.parsers.indexName(self.a, "tool-", tool_index, "-schema");
        call = try b.plus(call, try p.toolArgs(try b.schemaJson(try b.json(), schema_name, schema, false)));
        const close = try b.plus(try b.plus(try b.literal("</arguments>"), try b.space()), try b.literal("</call>"));
        call = try b.plus(call, try p.toolClose(close));
        return b.rule(try common_chat.parsers.indexName(self.a, "tool-", tool_index, ""), try p.tool(call), false);
    }
};

/// Ports `common_chat_params_init_olala` (parsers/olala.cpp:7 @1579b0254).
///
/// Return: owned by the arena `a`.
pub fn init(a: std.mem.Allocator, tmpl: *const common_chat.template.Template, inputs: *const common_chat.template.GenerationParams) common_chat.exception.Error!common_chat.params.ChatParams {
    var data: common_chat.params.ChatParams = .{};

    data.prompt = try common_chat.template.directApplyImpl(a, tmpl, inputs, null, null, null);
    data.generation_prompt = try common_chat.template.generationPromptImpl(a, tmpl, inputs, null, null, null);
    data.format = .peg_native;
    data.supports_thinking = true;

    data.thinking_start_tag = "<|channel_start|>analysis<|content|>";
    try data.thinking_end_tags.append(a, "<|channel_end|>");

    try data.preserved_tokens.appendSlice(a, &.{ "<|im_start|>", "<|im_end|>", "<|channel_start|>", "<|channel_end|>", "<|content|>" });

    try data.message_delimiters.add(a, .assistant, "<|im_start|>assistant");
    try data.message_delimiters.add(a, .user, "<|im_start|>user");
    try data.message_delimiters.add(a, .system, "<|im_start|>system");
    try data.message_delimiters.add(a, .system, "<|im_start|>developer");
    try data.message_delimiters.add(a, .tool, "<|im_start|>tool");

    if (inputs.hasContinuation()) {
        const m = &inputs.continue_msg;

        data.generation_prompt = try std.mem.concat(a, u8, &.{ "<|im_start|>assistant<|channel_start|>analysis<|content|>", m.reasoning_content });
        if (inputs.continue_final_message == .content) {
            data.generation_prompt = try std.mem.concat(a, u8, &.{ data.generation_prompt, "<|channel_end|><|channel_start|>final<|content|>", try m.renderContent(a, "\n\n") });
        }

        try data.prompt.append(a, data.generation_prompt, false);
    }

    const extract_reasoning = inputs.reasoning_format != .none;
    const has_tools = common_chat.parsers.hasTools(&inputs.tools);
    const has_response_format = !inputs.json_schema.isNull() and inputs.json_schema.isObject();
    const include_grammar = has_response_format or (has_tools and inputs.tool_choice.mode != .none);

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
        // The grammar scans for the trigger itself, so the sampler runs it from the first token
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

test "OVHaiLLM-Olala-v1.0-mini.jinja applies with a tool and builds a parser and a grammar" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "llama.cpp/models/templates/OVHaiLLM-Olala-v1.0-mini.jinja", a, .limited(1 << 20));
    var t = try common_chat.template.Template.init(std.testing.allocator, src, "<s>", "</s>");
    defer t.deinit();
    var p: common_chat.template.GenerationParams = .{ .add_generation_prompt = true };
    p.messages = try json.parse(a, "[{\"role\":\"user\",\"content\":\"hi\"}]");
    p.tools = try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]");
    const data = try init(a, &t, &p);
    try std.testing.expectEqual(.peg_native, data.format);
    try std.testing.expect(!data.grammar_lazy);
    try std.testing.expect(data.parser.?.hasRule("tool-0"));
    try std.testing.expect(data.grammar.len > 0);
}
