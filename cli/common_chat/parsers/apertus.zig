//! Apertus 1.5: `<|inner_prefix|>...<|inner_suffix|>` reasoning and
//! `<|tools_prefix|>[{"name": {...}}]<|tools_suffix|>` JSON tool calls,
//! over assistant history rebuilt into the typed blocks the template
//! expects.
//!
//! # Provenance
//!
//! Ports `llama.cpp/common/parsers/apertus.cpp` (llama.cpp v1.1.1,
//! `1579b0254`). The parser is built in the order clang evaluates the C++
//! expressions, left to right, since a parser's id is its position.

const std = @import("std");
const common_chat = @import("../module.zig");
const json = @import("json");
const peg = @import("peg");

const ASSISTANT_START = "<|assistant_start|>";
const INNER_START = "<|inner_prefix|>";
const INNER_END = "<|inner_suffix|>";
const TOOLS_START = "<|tools_prefix|>";
const TOOLS_END = "<|tools_suffix|>";

/// The lambda `build_chat_peg_parser` runs, and the state its
/// `foreach_function` callback shares.
const Build = struct {
    a: std.mem.Allocator,
    inputs: *const common_chat.template.GenerationParams,
    has_tools: bool,
    has_response_format: bool,
    extract_reasoning: bool,

    cb: *common_chat.chat_peg.ChatBuilder = undefined,
    tool_choice: peg.ParserId = undefined,

    fn parser(self: *Build, p: *common_chat.chat_peg.ChatBuilder) peg.Error!peg.ParserId {
        self.cb = p;
        const b = &p.b;
        const generation_prompt = try b.literal(ASSISTANT_START);
        const end = try b.end();

        var reasoning = try b.eps();
        if (self.extract_reasoning) {
            const block = try b.plus(try b.plus(try b.literal(INNER_START), try p.reasoning(try b.until(INNER_END))), try b.literal(INNER_END));
            reasoning = try b.optional(block);
        }

        if (self.has_response_format) {
            const head = try b.plus(generation_prompt, reasoning);
            const answer = try p.content(try b.schemaJson(try b.json(), "response-format-schema", &self.inputs.json_schema, false));
            return b.plus(try b.plus(head, answer), end);
        }

        if (!self.has_tools) {
            return b.plus(try b.plus(try b.plus(generation_prompt, reasoning), try p.content(try b.rest())), end);
        }

        self.tool_choice = try b.choiceEmpty();
        common_chat.parsers.foreachFunction(&self.inputs.tools, self, tool) catch |e| return common_chat.util.toPeg(e);
        var tool_calls = self.tool_choice;
        if (self.inputs.parallel_tool_calls) {
            const more = try b.plus(try b.plus(try b.plus(try b.space(), try b.literal(",")), try b.space()), self.tool_choice);
            try b.plusAssign(&tool_calls, try b.zeroOrMore(more));
        }
        // Allow the EOG token once the tool-call JSON is complete.
        const suffix = try b.optional(try b.literal(TOOLS_END));
        var section = try b.plus(try b.literal(TOOLS_START), try b.space());
        section = try b.plus(section, try b.literal("["));
        section = try b.plus(section, try b.space());
        section = try b.plus(section, tool_calls);
        section = try b.plus(section, try b.space());
        section = try b.plus(section, try b.literal("]"));
        section = try b.plus(section, try b.space());
        section = try b.plus(section, suffix);
        const tool_section = try b.triggerRule("tool-call", section);

        const content_before = try p.content(try b.until(TOOLS_START));
        const content_after = try p.content(try b.rest());
        const tools = if (self.inputs.tool_choice.mode == .required) tool_section else try b.optional(tool_section);
        var out = try b.plus(generation_prompt, reasoning);
        out = try b.plus(out, content_before);
        out = try b.plus(out, tools);
        out = try b.plus(out, content_after);
        return b.plus(out, end);
    }

    fn tool(self: *Build, tool_index: usize, t: *json.Value) common_chat.exception.Error!void {
        _ = tool_index;
        const function = t.at("function") catch |e| return common_chat.util.fromJson(e);
        const name = try common_chat.parsers.functionName(t);
        const params = try common_chat.msg.toolParameters(self.a, function);
        const rule = self.buildTool(name, &params) catch |e| return common_chat.util.fromPeg(e);
        self.cb.b.orAssign(&self.tool_choice, rule) catch |e| return common_chat.util.fromPeg(e);
    }

    fn buildTool(self: *Build, name: []const u8, params: *const json.Value) peg.Error!peg.ParserId {
        const p = self.cb;
        const b = &p.b;
        // Do not emit a prefix name before the complete JSON key arrives.
        var key = try b.plus(try p.toolOpen(try b.literal("{")), try b.space());
        key = try b.plus(key, try b.literal("\""));
        key = try b.plus(key, try p.toolName(try b.literal(name)));
        key = try b.plus(key, try b.literal("\""));
        key = try b.plus(key, try b.space());
        key = try b.plus(key, try b.literal(":"));
        key = try b.atomic(key);
        var call = try b.plus(key, try b.space());
        const schema_name = try std.mem.concat(self.a, u8, &.{ "tool-", name, "-schema" });
        call = try b.plus(call, try p.toolArgs(try b.schemaJson(try b.json(), schema_name, params, false)));
        call = try b.plus(call, try b.space());
        call = try b.plus(call, try p.toolClose(try b.literal("}")));
        return b.rule(try std.mem.concat(self.a, u8, &.{ "tool-", name }), try p.tool(call), false);
    }
};

/// The `{"type": <ty>, "text": <text>}` block pushed onto the rebuilt content.
fn textBlock(a: std.mem.Allocator, ty: []const u8, text: []const u8) common_chat.exception.Error!json.Value {
    var v = json.Value.emptyObject();
    v.set(a, "type", try json.Value.from(a, ty)) catch |e| return common_chat.util.fromJson(e);
    v.set(a, "text", try json.Value.from(a, text)) catch |e| return common_chat.util.fromJson(e);
    return v;
}

/// Ports `apertus_1_5_adjust_messages` (parsers/apertus.cpp:4 @1579b0254):
/// assistant history normalized to `content.blocks`, since the template
/// rejects mixed string and block formats.
///
/// Return: owned by the arena `a`.
fn adjustMessages(a: std.mem.Allocator, messages: *const json.Value) common_chat.exception.Error!json.Value {
    var adjusted = json.Value.emptyArray();
    var it = @constCast(messages).items();
    while (it.next()) |item| {
        const message = item.value;
        const role = message.value("role", []const u8, "") catch |e| return common_chat.util.fromJson(e);
        if (!std.mem.eql(u8, role, "assistant")) {
            adjusted.pushBack(a, try message.clone(a)) catch |e| return common_chat.util.fromJson(e);
            continue;
        }

        var blocks = json.Value.emptyArray();

        if (message.contains("reasoning_content")) {
            const rc = message.at("reasoning_content") catch |e| return common_chat.util.fromJson(e);
            if (rc.isString() and rc.string.len != 0) {
                blocks.pushBack(a, try textBlock(a, "thoughts", rc.string)) catch |e| return common_chat.util.fromJson(e);
            }
        }

        if (message.contains("content")) {
            const c = message.at("content") catch |e| return common_chat.util.fromJson(e);
            if (c.isString() and c.string.len != 0) {
                blocks.pushBack(a, try textBlock(a, "response", c.string)) catch |e| return common_chat.util.fromJson(e);
            }
        }

        if (message.contains("tool_calls")) {
            const tc = message.at("tool_calls") catch |e| return common_chat.util.fromJson(e);
            if (tc.isArray() and !tc.empty()) {
                var calls = json.Value.emptyObject();
                calls.set(a, "type", try json.Value.from(a, "tool_calls")) catch |e| return common_chat.util.fromJson(e);
                calls.set(a, "calls", try tc.clone(a)) catch |e| return common_chat.util.fromJson(e);
                blocks.pushBack(a, calls) catch |e| return common_chat.util.fromJson(e);
            }
        }

        var converted = try message.clone(a);
        var content = json.Value.emptyObject();
        content.set(a, "blocks", blocks) catch |e| return common_chat.util.fromJson(e);
        converted.set(a, "content", content) catch |e| return common_chat.util.fromJson(e);
        converted.erase(a, "reasoning_content") catch |e| return common_chat.util.fromJson(e);
        converted.erase(a, "tool_calls") catch |e| return common_chat.util.fromJson(e);
        adjusted.pushBack(a, converted) catch |e| return common_chat.util.fromJson(e);
    }
    return adjusted;
}

/// Ports `common_chat_params_init_apertus_1_5` (parsers/apertus.cpp:58
/// @1579b0254).
///
/// Return: owned by the arena `a`.
pub fn init(a: std.mem.Allocator, tmpl: *const common_chat.template.Template, inputs: *const common_chat.template.GenerationParams) common_chat.exception.Error!common_chat.params.ChatParams {
    var data: common_chat.params.ChatParams = .{};

    const adjusted_messages = try adjustMessages(a, &inputs.messages);
    data.prompt = try common_chat.template.directApplyImpl(a, tmpl, inputs, &adjusted_messages, null, null);
    data.generation_prompt = try common_chat.template.generationPromptImpl(a, tmpl, inputs, &adjusted_messages, null, null);
    data.format = .peg_native;
    data.supports_thinking = true;
    data.thinking_start_tag = INNER_START;
    try data.thinking_end_tags.append(a, INNER_END);
    try data.preserved_tokens.appendSlice(a, &.{ INNER_START, INNER_END, TOOLS_START, TOOLS_END });
    try data.message_delimiters.add(a, .assistant, ASSISTANT_START);
    try data.message_delimiters.add(a, .tool, "<|tool_output_start|>");
    try data.message_delimiters.add(a, .user, "<|user_start|>");
    try data.message_delimiters.add(a, .system, "<|system_start|>");

    if (inputs.hasContinuation()) {
        const m = &inputs.continue_msg;

        var gp: std.ArrayList(u8) = .empty;
        try gp.appendSlice(a, ASSISTANT_START);
        if (m.reasoning_content.len != 0) {
            try gp.appendSlice(a, INNER_START);
            try gp.appendSlice(a, m.reasoning_content);
            if (inputs.continue_final_message == .content) {
                try gp.appendSlice(a, INNER_END);
            }
        }
        if (inputs.continue_final_message == .content) {
            try gp.appendSlice(a, try m.renderContent(a, "\n\n"));
        }
        data.generation_prompt = gp.items;

        try data.prompt.append(a, data.generation_prompt, false);
    }

    const has_tools = common_chat.parsers.hasTools(&inputs.tools) and inputs.tool_choice.mode != .none;
    const has_response_format = common_chat.parsers.hasResponseFormat(&inputs.json_schema);
    const extract_reasoning = inputs.reasoning_format != .none;
    const include_grammar = has_response_format or has_tools;

    var build: Build = .{
        .a = a,
        .inputs = inputs,
        .has_tools = has_tools,
        .has_response_format = has_response_format,
        .extract_reasoning = extract_reasoning,
    };
    data.parser = common_chat.chat_peg.buildChatPegParser(a, &build, Build.parser) catch |e| return common_chat.util.fromPeg(e);
    const arena = &data.parser.?;

    if (include_grammar) {
        data.grammar_lazy = !(has_response_format or inputs.tool_choice.mode == .required);
        data.grammar = try common_chat.parsers.grammar(a, arena, data.grammar_lazy);

        if (has_tools and data.grammar_lazy) {
            data.grammar_triggers = .empty;
            try data.addWordTrigger(a, TOOLS_START);
        }
    }

    return data;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "Apertus 1.5 rebuilds assistant history as blocks" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var msgs = try json.parse(a, "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"x\",\"reasoning_content\":\"r\",\"tool_calls\":[{\"id\":\"1\"}]}]");
    const adj = try adjustMessages(a, &msgs);
    const out = try json.dump(a, &adj, -1);
    try std.testing.expectEqualStrings("[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":{\"blocks\":[{\"type\":\"thoughts\",\"text\":\"r\"},{\"type\":\"response\",\"text\":\"x\"},{\"type\":\"tool_calls\",\"calls\":[{\"id\":\"1\"}]}]}}]", out);
}

test "swiss-ai-Apertus-v1.5.jinja applies with a tool and builds a parser and a grammar" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "llama.cpp/models/templates/swiss-ai-Apertus-v1.5.jinja", a, .limited(1 << 20));
    var t = try common_chat.template.Template.init(std.testing.allocator, src, "<s>", "</s>");
    defer t.deinit();
    var p: common_chat.template.GenerationParams = .{ .add_generation_prompt = true };
    p.messages = try json.parse(a, "[{\"role\":\"user\",\"content\":\"hi\"}]");
    p.tools = try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]");
    const data = try init(a, &t, &p);
    try std.testing.expectEqual(.peg_native, data.format);
    try std.testing.expect(data.grammar_lazy);
    try std.testing.expect(data.parser.?.hasRule("tool-get-weather"));
    try std.testing.expect(data.grammar.len > 0);
}
