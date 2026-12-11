//! Muse Glimmer: an assistant turn as messages
//! `<|start|>assistant to=<recipient><|message|>{content}{END}` -- `to=self`
//! for chain of thought ending `<|eom|>`, `to=user` for the answer ending
//! `<|eot|>`, and ATEM markup on a tool's turn.
//!
//! # Provenance
//!
//! Ports `llama.cpp/common/parsers/muse-glimmer.cpp` (llama.cpp v1.1.1,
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
    include_grammar: bool,
    cb: *common_chat.chat_peg.ChatBuilder = undefined,
    string_value: peg.ParserId = undefined,
    tool_choice: peg.ParserId = undefined,
    name: []const u8 = "",
    tool_index: usize = 0,
    arg_rules: std.ArrayList(peg.ParserId) = .empty,
    start_token: peg.ParserId = undefined,
    message: peg.ParserId = undefined,

    fn parser(self: *Build, p: *common_chat.chat_peg.ChatBuilder) peg.Error!peg.ParserId {
        self.cb = p;
        const b = &p.b;
        self.start_token = try b.token("<|start|>");
        self.message = try b.token("<|message|>");
        const eom = try b.token("<|eom|>");
        const start = try b.rule("start", try b.plus(self.start_token, try b.literal("assistant")), false);
        const message = self.message;

        if (!self.extract_reasoning and !self.include_grammar) {
            return b.plus(start, try p.content(try b.rest()));
        }

        if (self.extract_reasoning) {
            _ = try b.rule("analysis", try b.plus(try b.plus(try b.plus(try b.literal(" to=self"), message), try p.reasoning(try b.untilParser(eom))), eom), false);
        } else {
            _ = try b.rule("analysis", try b.plus(try b.plus(try b.plus(try b.literal(" to=self"), message), try p.content(try b.untilParser(eom))), eom), false);
        }
        const analysis = try b.ref("analysis");

        const recipient = try b.optional(try b.literal(" to=user"));
        const final_msg = try b.rule("final", try b.plus(try b.plus(recipient, message), try p.content(try b.untilParser(eom))), false);

        if (self.has_response_format) {
            const response_json = try p.content(try b.schemaJson(try b.json(), "response-format-schema", &self.inputs.json_schema, false));
            const head = try b.plus(recipient, message);
            var fenced = try b.plus(try b.literal("```json"), try b.space());
            fenced = try b.plus(fenced, response_json);
            fenced = try b.plus(fenced, try b.space());
            fenced = try b.plus(fenced, try b.literal("```"));
            const response_format = try b.rule("response-format", try b.plus(head, try b.orr(fenced, response_json)), false);

            return b.plus(try b.plus(try b.zeroOrMore(try b.plus(start, analysis)), start), response_format);
        }

        if (self.has_tools and self.inputs.tool_choice.mode != .none) {
            self.string_value = try b.throughOne(try p.toolArgStringValue(try b.until("</atem:parameter>")), try p.toolArgClose(try b.literal("</atem:parameter>")));

            self.tool_choice = try b.choiceEmpty();
            common_chat.parsers.foreachFunction(&self.inputs.tools, self, tool) catch |e| return common_chat.util.toPeg(e);

            const more = if (self.inputs.parallel_tool_calls) try b.zeroOrMore(try b.plus(eom, self.tool_choice)) else try b.eps();
            const tool_calls = try b.rule("tool-calls", try b.plus(self.tool_choice, more), false);

            if (self.inputs.tool_choice.mode == .required) {
                return b.plus(try b.zeroOrMore(try b.plus(start, analysis)), tool_calls);
            }
            const trailing_calls = try b.optional(try b.plus(eom, tool_calls));
            return b.plus(try b.zeroOrMore(try b.plus(start, analysis)), try b.orr(tool_calls, try b.plus(try b.plus(start, final_msg), trailing_calls)));
        }

        return b.plus(try b.plus(try b.zeroOrMore(try b.plus(start, analysis)), start), final_msg);
    }

    fn tool(self: *Build, tool_index: usize, t: *json.Value) common_chat.exception.Error!void {
        self.tool_index = tool_index;
        const function = t.at("function") catch |e| return common_chat.util.fromJson(e);
        self.name = try common_chat.parsers.functionName(t);
        self.arg_rules = .empty;
        try common_chat.parsers.foreachParameter(self.a, function, self, param);
        const tool_parser = self.buildTool() catch |e| return common_chat.util.fromPeg(e);
        self.cb.b.orAssign(&self.tool_choice, tool_parser) catch |e| return common_chat.util.fromPeg(e);
    }

    /// `open + body` of the tool lambda: the header naming the tool as the
    /// recipient, then the rule of its ATEM call.
    fn buildTool(self: *Build) peg.Error!peg.ParserId {
        const p = self.cb;
        const b = &p.b;
        var args = try b.eps();
        if (self.arg_rules.items.len != 0) {
            args = try b.zeroOrMore(try b.plus(try b.choice(self.arg_rules.items), try b.space()));
        }
        const open = try p.toolOpen(try b.plus(try b.plus(try b.plus(self.start_token, try b.literal("assistant to=")), try p.toolName(try b.literal(self.name))), self.message));
        var head = try b.plus(try b.literal("<atem:function_calls>"), try b.space());
        head = try b.plus(head, try b.literal(try std.mem.concat(self.a, u8, &.{ "<atem:invoke name=\"", self.name, "\">" })));
        head = try b.plus(head, try b.space());
        head = try b.shl(head, try p.toolArgs(args));
        const close = try b.plus(try b.plus(try b.literal("</atem:invoke>"), try b.space()), try b.literal("</atem:function_calls>"));
        const body = try b.rule(try common_chat.parsers.indexName(self.a, "tool-", self.tool_index, ""), try b.shl(head, try p.toolClose(close)), false);
        return b.plus(open, body);
    }

    fn param(self: *Build, param_index: usize, prop: *const json.schema.Property, doc: *peg.SharedDoc) common_chat.exception.Error!void {
        const r = self.buildParam(param_index, prop, doc) catch |e| return common_chat.util.fromPeg(e);
        try self.arg_rules.append(self.a, r);
    }

    fn buildParam(self: *Build, param_index: usize, prop: *const json.schema.Property, doc: *peg.SharedDoc) peg.Error!peg.ParserId {
        const p = self.cb;
        const b = &p.b;
        var value_parser = try b.eps();
        if (prop.schema.mayBeString() catch |e| return peg.errors.fromSchema(e)) {
            value_parser = self.string_value;
        } else {
            const schema_name = try common_chat.parsers.argName(self.a, self.tool_index, param_index, "-schema");
            value_parser = try b.plus(try p.toolArgJsonValue(try b.schemaDoc(try b.json(), schema_name, doc, prop.schema, false)), try p.toolArgClose(try b.literal("</atem:parameter>")));
        }
        var open = try b.plus(try b.literal("<atem:parameter name=\""), try p.toolArgName(try b.literal(prop.name)));
        open = try b.plus(open, try b.literal("\">"));
        return p.toolArg(try b.plus(try p.toolArgOpen(open), value_parser));
    }
};

/// Ports `common_chat_params_init_muse_glimmer` (parsers/muse-glimmer.cpp:10 @1579b0254).
/// The generation prompt is just `<|start|>assistant`; the model emits its
/// own ` to=...<|message|>`.
///
/// Return: owned by the arena `a`.
pub fn init(a: std.mem.Allocator, tmpl: *const common_chat.template.Template, inputs: *const common_chat.template.GenerationParams) common_chat.exception.Error!common_chat.params.ChatParams {
    var data: common_chat.params.ChatParams = .{};

    data.prompt = try common_chat.template.directApplyImpl(a, tmpl, inputs, null, null, null);
    data.generation_prompt = "<|start|>assistant";
    data.format = .peg_native;
    data.supports_thinking = true;

    try data.preserved_tokens.appendSlice(a, &.{
        "<|start|>",             "<|message|>",    "<|eom|>",
        // ATEM tool-call markup emitted on " to=<tool>" turns.
        "<atem:function_calls>", "<atem:invoke",   "<atem:parameter",
        "</atem:parameter>",     "</atem:invoke>", "</atem:function_calls>",
    });

    try data.message_delimiters.add(a, .assistant, "<|start|>assistant");
    try data.message_delimiters.add(a, .user, "<|start|>user");
    try data.message_delimiters.add(a, .system, "<|start|>system");
    try data.message_delimiters.add(a, .tool, "<|start|>tool");

    if (inputs.hasContinuation()) {
        const m = &inputs.continue_msg;
        var gp: std.ArrayList(u8) = .empty;
        try gp.appendSlice(a, "<|start|>assistant to=self<|message|>");
        try gp.appendSlice(a, m.reasoning_content);
        if (inputs.continue_final_message == .content) {
            try gp.appendSlice(a, "<|eom|><|start|>assistant to=user<|message|>");
            try gp.appendSlice(a, try m.renderContent(a, "\n\n"));
        }
        data.generation_prompt = gp.items;
        try data.prompt.append(a, data.generation_prompt, false);
    }

    const extract_reasoning = inputs.reasoning_format != .none;

    const has_tools = common_chat.parsers.hasTools(&inputs.tools);
    const has_response_format = !inputs.json_schema.isNull() and inputs.json_schema.isObject();
    // Constrained grammar whenever tools are offered or a response format is requested.
    const include_grammar = has_response_format or (has_tools and inputs.tool_choice.mode != .none);

    var build: Build = .{
        .a = a,
        .inputs = inputs,
        .has_tools = has_tools,
        .has_response_format = has_response_format,
        .extract_reasoning = extract_reasoning,
        .include_grammar = include_grammar,
    };
    data.parser = common_chat.chat_peg.buildChatPegParserTokens(a, inputs.specials, &build, Build.parser) catch |e| return common_chat.util.fromPeg(e);
    const arena = &data.parser.?;

    if (include_grammar) {
        // Every message starts with a recipient header, so the grammar is not lazy.
        // The model cannot generate a recipient that is not self, user, or a tool.
        data.grammar_lazy = false;
        data.grammar = try common_chat.parsers.grammar(a, arena, false);
    }

    return data;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "Muse Glimmer builds a tool parser" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var t = try common_chat.template.Template.init(std.testing.allocator, "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor %}", "", "");
    defer t.deinit();
    var p: common_chat.template.GenerationParams = .{};
    p.messages = try json.parse(a, "[{\"role\":\"user\",\"content\":\"hi\"}]");
    p.tools = try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"},\"y\":{\"type\":\"string\"}}}}}]");
    const data = try init(a, &t, &p);
    // every message starts with a recipient header: no triggers, not lazy
    try std.testing.expectEqual(@as(usize, 0), data.grammar_triggers.items.len);
    try std.testing.expect(!data.grammar_lazy);
    try std.testing.expect(data.grammar.len != 0);
}
