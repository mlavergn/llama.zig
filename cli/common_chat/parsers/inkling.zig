//! Inkling 1 and 2: the assistant turn is a list of blocks, each closed by
//! `<|end_message|>` -- `<|message_model|><|content_thinking|>...`,
//! `<|message_model|><|content_text|>...` and
//! `<|message_model|>NAME<|content_invoke_tool_json|>{"name":...,"args":{...}}`.
//!
//! # Provenance
//!
//! Ports `llama.cpp/common/parsers/inkling.cpp` (llama.cpp v1.1.1,
//! `1579b0254`): `is_inkling_template`, `inkling_split_media` and
//! `common_chat_params_init_inkling`. The parser is built in the order clang
//! evaluates the C++ expressions, left to right, since a parser's id is its
//! position.

const std = @import("std");
const common_chat = @import("../module.zig");
const json = @import("json");
const peg = @import("peg");

const HEADER = "<|message_model|>";
const THINK = "<|content_thinking|>";
const TEXT = "<|content_text|>";
const TOOL_JSON = "<|content_invoke_tool_json|>";
const END = "<|end_message|>";

/// Ports `is_inkling_template` (parsers/inkling.cpp:3 @1579b0254).
pub fn isInklingTemplate(src: []const u8) bool {
    return common_chat.util.contains(src, "<|message_user|>") and common_chat.util.contains(src, "<|content_image|>");
}

/// Ports `inkling_split_media` (parsers/inkling.cpp:10 @1579b0254): the
/// template makes one message block per content part, but a media marker
/// comes inside the text of a message, so each marker gets a block of its
/// own:
/// `<header><|content_text|>{media}text<|end_message|>` becomes
/// `<header>{media}<|end_message|><header><|content_text|>text<|end_message|>`.
///
/// Parameters:
/// - `a`: the arena the prompt's parts live in.
/// - `prompt`: rewritten in place.
fn splitMedia(a: std.mem.Allocator, prompt: *common_chat.prompt.Prompt) std.mem.Allocator.Error!void {
    const MEDIA_BEG = "<__media_";
    const MEDIA_END = "__>";

    const parts = prompt.parts.items;
    var out: std.ArrayList(common_chat.prompt.PromptPart) = .empty;
    for (parts, 0..) |part, i| {
        const in_text_block = part.is_input and std.mem.indexOf(u8, part.text, MEDIA_BEG) != null and
            out.items.len != 0 and !out.items[out.items.len - 1].is_input and std.mem.endsWith(u8, out.items[out.items.len - 1].text, TEXT) and
            i + 1 < parts.len and !parts[i + 1].is_input and std.mem.startsWith(u8, parts[i + 1].text, END);
        const header_pos: ?usize = if (in_text_block) std.mem.lastIndexOf(u8, out.items[out.items.len - 1].text, "<|message_") else null;
        const hp = header_pos orelse {
            try out.append(a, part);
            continue;
        };
        const back_text = out.items[out.items.len - 1].text;
        const header = back_text[hp .. back_text.len - TEXT.len];

        var rest = part.text;
        var first = true;
        while (rest.len != 0) : (first = false) {
            const beg = std.mem.indexOf(u8, rest, MEDIA_BEG);
            const end: ?usize = if (beg) |bp| std.mem.indexOfPos(u8, rest, bp, MEDIA_END) else null;
            const is_media = beg != null and beg.? == 0 and end != null;
            const len = if (is_media) end.? + MEDIA_END.len else if (end == null) rest.len else beg.?;
            if (!first) {
                try out.append(a, .{ .text = try std.mem.concat(a, u8, &.{ END, header, if (is_media) "" else TEXT }), .is_input = false });
            } else if (is_media) {
                // mtmd opens the media block
                const last = &out.items[out.items.len - 1];
                last.text = last.text[0 .. last.text.len - TEXT.len];
            }
            try out.append(a, .{ .text = rest[0..len], .is_input = true });
            rest = rest[len..];
        }
    }
    prompt.parts = out;
}

const Build = struct {
    a: std.mem.Allocator,
    inputs: *const common_chat.template.GenerationParams,
    has_response_format: bool,
    use_tools: bool,
    extract_reasoning: bool,
    cb: *common_chat.chat_peg.ChatBuilder = undefined,
    end: peg.ParserId = undefined,
    header: peg.ParserId = undefined,
    tool_json: peg.ParserId = undefined,
    tool_choice: peg.ParserId = undefined,

    fn parser(self: *Build, p: *common_chat.chat_peg.ChatBuilder) peg.Error!peg.ParserId {
        self.cb = p;
        const b = &p.b;
        self.header = try b.token(HEADER);
        self.end = try b.token(END);
        const header = self.header;
        const end = self.end;

        const think = try b.token(THINK);
        const thinking = try b.rule("thinking", if (self.extract_reasoning)
            try b.plus(try b.plus(think, try p.reasoning(try b.untilParser(end))), end)
        else
            try b.plus(try b.atomic(try p.content(think)), try p.content(try b.plus(try b.untilParser(end), end))), false);
        const text = try b.rule("text", try b.plus(try b.plus(try b.token(TEXT), try p.content(try b.untilParser(end))), end), false);

        if (self.has_response_format) {
            const response_format = try b.rule("response-format", try p.content(try b.schemaJson(try b.json(), "response-format-schema", &self.inputs.json_schema, false)), false);
            var r = try b.plus(try b.zeroOrMore(try b.plus(header, thinking)), header);
            r = try b.plus(r, try b.token(TEXT));
            r = try b.plus(r, response_format);
            return b.plus(r, end);
        }

        const blocks = try b.zeroOrMore(try b.plus(header, try b.orr(thinking, text)));

        if (!self.use_tools) {
            return blocks;
        }

        // the call takes the name in the JSON
        self.tool_json = try b.token(TOOL_JSON);
        const tool_json = self.tool_json;

        if (self.inputs.tool_choice.mode == .required) {
            self.tool_choice = try b.choiceEmpty();
            common_chat.parsers.foreachFunction(&self.inputs.tools, self, tool) catch |e| return common_chat.util.toPeg(e);

            const calls = if (self.inputs.parallel_tool_calls)
                try b.plus(self.tool_choice, try b.zeroOrMore(try b.plus(header, self.tool_choice)))
            else
                self.tool_choice;
            return b.plus(try b.plus(blocks, header), calls);
        }

        const name = try b.untilParser(tool_json);
        const body = try self.toolBody(try b.stringContent('"'));
        const next = try b.rule("tool-call", try b.plus(header, try p.tool(try b.plus(try b.plus(name, tool_json), body))), false);
        const more = if (self.inputs.parallel_tool_calls) try b.zeroOrMore(next) else try b.eps();
        const calls = try b.plus(try b.plus(header, name), try b.triggerRuleStartRest("tool-calls", tool_json, try b.plus(body, more)));

        return b.plus(blocks, try b.optional(calls));
    }

    /// The `tool_body` lambda: `{"name": "<json_name>", "args": {...}}`
    /// then the end of the block.
    fn toolBody(self: *Build, json_name: peg.ParserId) peg.Error!peg.ParserId {
        const p = self.cb;
        const b = &p.b;
        var r = try p.toolOpen(try b.literal("{"));
        r = try b.shl(r, try b.jsonMember("name", try b.plus(try b.plus(try b.literal("\""), try p.toolName(json_name)), try b.literal("\""))));
        r = try b.shl(r, try b.literal(","));
        r = try b.shl(r, try b.jsonMember("args", try p.toolArgs(try b.json())));
        return b.shl(r, try b.plus(try p.toolClose(try b.literal("}")), self.end));
    }

    fn tool(self: *Build, tool_index: usize, t: *json.Value) common_chat.exception.Error!void {
        self.toolPeg(tool_index, t) catch |e| return common_chat.util.fromPeg(e);
    }

    fn toolPeg(self: *Build, tool_index: usize, t: *json.Value) peg.Error!void {
        const p = self.cb;
        const b = &p.b;
        const name = common_chat.parsers.functionName(t) catch |e| return common_chat.util.toPeg(e);
        const name_value = try json.Value.initString(self.a, name);
        const quoted = json.dump(self.a, &name_value, -1) catch |e| return peg.errors.fromJson(e);

        // The research model does not generate a tool name before the tool call token
        const json_name = try b.literal(quoted[1 .. quoted.len - 1]);
        const call = try b.plus(try b.plus(try b.optional(try b.literal(name)), self.tool_json), try self.toolBody(json_name));
        try b.orAssign(&self.tool_choice, try b.rule(try common_chat.parsers.indexName(self.a, "tool-", tool_index, ""), try p.tool(call), false));
    }
};

/// Ports `common_chat_params_init_inkling` (parsers/inkling.cpp:52 @1579b0254).
///
/// Return: owned by the arena `a`.
pub fn init(a: std.mem.Allocator, tmpl: *const common_chat.template.Template, inputs: *const common_chat.template.GenerationParams) common_chat.exception.Error!common_chat.params.ChatParams {
    var data: common_chat.params.ChatParams = .{};

    data.prompt = try common_chat.template.directApplyImpl(a, tmpl, inputs, null, null, null);
    data.generation_prompt = try common_chat.template.generationPromptImpl(a, tmpl, inputs, null, null, null);
    data.format = .peg_native;
    data.supports_thinking = true;

    try splitMedia(a, &data.prompt);

    try data.preserved_tokens.appendSlice(a, &.{ HEADER, THINK, TEXT, TOOL_JSON, END });

    data.thinking_start_tag = THINK;
    try data.thinking_end_tags.append(a, END);

    try data.message_delimiters.add(a, .assistant, HEADER);
    try data.message_delimiters.add(a, .user, "<|message_user|>");
    try data.message_delimiters.add(a, .system, "<|message_system|>");
    try data.message_delimiters.add(a, .tool, "<|message_tool|>");

    if (inputs.hasContinuation()) {
        const m = &inputs.continue_msg;

        var gp: std.ArrayList(u8) = .empty;
        if (m.reasoning_content.len != 0) {
            try gp.appendSlice(a, HEADER ++ THINK);
            try gp.appendSlice(a, m.reasoning_content);
        }
        if (inputs.continue_final_message == .content) {
            if (gp.items.len != 0) try gp.appendSlice(a, END);
            try gp.appendSlice(a, HEADER ++ TEXT);
            try gp.appendSlice(a, try m.renderContent(a, "\n\n"));
        }
        data.generation_prompt = gp.items;

        try data.prompt.append(a, data.generation_prompt, false);
    }

    const has_tools = common_chat.parsers.hasTools(&inputs.tools);
    const has_response_format = !inputs.json_schema.isNull() and inputs.json_schema.isObject();
    const use_tools = has_tools and inputs.tool_choice.mode != .none;
    const extract_reasoning = inputs.reasoning_format != .none;

    var build: Build = .{
        .a = a,
        .inputs = inputs,
        .has_response_format = has_response_format,
        .use_tools = use_tools,
        .extract_reasoning = extract_reasoning,
    };
    data.parser = common_chat.chat_peg.buildChatPegParserTokens(a, inputs.specials, &build, Build.parser) catch |e| return common_chat.util.fromPeg(e);
    const arena = &data.parser.?;

    if (has_response_format or use_tools) {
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

test "a media marker inside a text block gets a block of its own" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var prompt: common_chat.prompt.Prompt = .{};
    try prompt.parts.append(a, .{ .text = "<|message_user|>" ++ TEXT });
    try prompt.parts.append(a, .{ .text = "<__media_0__>look", .is_input = true });
    try prompt.parts.append(a, .{ .text = END });
    try splitMedia(a, &prompt);
    try std.testing.expectEqualStrings("<|message_user|><__media_0__>" ++ END ++ "<|message_user|>" ++ TEXT ++ "look" ++ END, try prompt.str(a));
    try std.testing.expect(isInklingTemplate("<|message_user|> <|content_image|>"));
}
