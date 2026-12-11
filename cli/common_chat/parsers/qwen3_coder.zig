//! Qwen3-Coder's XML tool calls, shared by Nemotron Nano 3, Qwen3.5, Qwen4 and
//! StepFun-3.5-Flash: `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`.
//!
//! # Provenance
//!
//! Ports `llama.cpp/common/parsers/qwen3-coder.cpp` (llama.cpp v1.1.1,
//! `1579b0254`). The parser is built in the order clang evaluates the C++
//! expressions, left to right, since a parser's id is its position.

const std = @import("std");
const common_chat = @import("../module.zig");
const json = @import("json");
const peg = @import("peg");

const gen_prefix = "<|im_start|>assistant\n";

const Build = struct {
    a: std.mem.Allocator,
    inputs: *const common_chat.template.GenerationParams,
    supports_reasoning: bool,
    extract_reasoning: bool,
    has_response_format: bool,
    has_tools: bool,
    is_qwen3_coder: bool,

    // per tool, while its parameters are visited
    cb: *common_chat.chat_peg.ChatBuilder = undefined,
    name: []const u8 = "",
    tool_index: usize = 0,
    arg_close: peg.ParserId = undefined,
    arg_string: peg.ParserId = undefined,
    required_args: std.ArrayList(peg.ParserId) = .empty,
    optional_args: std.ArrayList(peg.ParserId) = .empty,
    tool_choice: peg.ParserId = undefined,
    more: peg.ParserId = undefined,
    starts: peg.ParserId = undefined,
    tool_calls: peg.ParserId = undefined,

    fn parser(self: *Build, p: *common_chat.chat_peg.ChatBuilder) peg.Error!peg.ParserId {
        self.cb = p;
        const b = &p.b;
        const generation_prompt = try b.literal(gen_prefix);

        // The template strips the newline before </think>, so leave it out of the reasoning
        const think_end = try b.orr(try b.plus(try b.literal("\n"), try b.token("</think>")), try b.token("</think>"));
        const think_body = try b.untilParser(try b.orr(think_end, try b.token("<tool_call>")));
        const think_close = try b.orr(think_end, try b.peek(try b.token("<tool_call>")));

        const reasoning_extracted = try b.optional(try b.plus(try b.plus(try b.plus(try b.token("<think>"), try b.space()), try p.reasoning(think_body)), think_close));
        const reasoning_skipped = try b.optional(try b.plus(try b.plus(try b.plus(try b.token("<think>"), try b.space()), think_body), think_close));

        var reasoning = try b.eps();
        if (self.supports_reasoning and self.extract_reasoning) {
            reasoning = reasoning_extracted;
        }

        // Response format parser
        if (self.has_response_format) {
            // The answer must be bare JSON, so the think block is consumed even when it is not extracted
            if (self.supports_reasoning and !self.extract_reasoning) {
                reasoning = reasoning_skipped;
            }
            const content = try p.content(try b.schemaJson(try b.json(), "response-format", &self.inputs.json_schema, false));
            return b.plus(generation_prompt, try b.shl(reasoning, content));
        }

        // Tool call parser
        if (self.has_tools and self.inputs.tool_choice.mode != .none) {
            self.arg_close = try p.toolArgClose(try b.literal("\n</parameter>\n"));
            self.arg_string = try b.rule("xml-arg-string", try b.throughOne(try p.toolArgStringValue(try b.until("\n</parameter>\n")), self.arg_close), false);

            const min_calls: c_int = if (self.inputs.tool_choice.mode == .required) 1 else 0;

            self.more = if (self.inputs.parallel_tool_calls) try b.zeroOrMore(try b.ref("tool-call")) else try b.eps();
            self.starts = try b.token("<tool_call>");
            self.tool_calls = try b.choiceEmpty();

            self.tool_choice = try b.choiceEmpty();
            common_chat.parsers.foreachFunction(&self.inputs.tools, self, tool) catch |e| return common_chat.util.toPeg(e);

            const tool_call_body = try b.plus(try b.plus(self.tool_choice, try b.token("</tool_call>")), try b.space());
            _ = try b.rule("tool-call", try b.plus(try b.plus(try b.token("<tool_call>"), try b.literal("\n")), tool_call_body), false);

            try b.orAssign(&self.tool_calls, try b.triggerRuleStartRest("tool-calls", try b.token("<tool_call>"), try b.plus(try b.plus(try b.literal("\n"), tool_call_body), self.more)));

            // The templates separate content from the tool calls with one or two newlines,
            // stop the content before them
            const content_end = try b.orr(try b.orr(try b.plus(try b.literal("\n\n"), self.starts), try b.plus(try b.literal("\n"), self.starts)), self.starts);

            return b.plus(generation_prompt, try b.shl(try b.shl(reasoning, try p.content(try b.untilParser(content_end))), try b.repeat(self.tool_calls, min_calls, 1)));
        }

        // Content only parser
        return b.plus(generation_prompt, try b.shl(reasoning, try p.content(try b.rest())));
    }

    fn tool(self: *Build, tool_index: usize, t: *json.Value) common_chat.exception.Error!void {
        self.tool_index = tool_index;
        const p = self.cb;
        const b = &p.b;
        const function = t.at("function") catch |e| return common_chat.util.fromJson(e);
        self.name = try common_chat.parsers.functionName(t);
        self.required_args = .empty;
        self.optional_args = .empty;

        try common_chat.parsers.foreachParameter(self.a, function, self, param);

        // Accept required arguments in any order, as Qwen does not always adhere to the
        // order provided.
        var args = p.permute(try common_chat.parsers.indexName(self.a, "tool-", self.tool_index, "-args"), self.required_args.items) catch |e| return common_chat.util.fromPeg(e);
        if (self.optional_args.items.len != 0) {
            args = b.plus(args, b.zeroOrMore(b.choice(self.optional_args.items) catch |e| return common_chat.util.fromPeg(e)) catch |e| return common_chat.util.fromPeg(e)) catch |e| return common_chat.util.fromPeg(e);
        }

        self.buildFunc(args) catch |e| return common_chat.util.fromPeg(e);
    }

    /// The opener and body of one tool: its rule in `tool_choice`, and for
    /// Qwen3-Coder, which sometimes omits `<tool_call>`, a trigger on the
    /// full `<function=name>` opener -- never on `<function` alone, which
    /// occurs in normal content (`#include <functional>`).
    fn buildFunc(self: *Build, args: peg.ParserId) peg.Error!void {
        const p = self.cb;
        const b = &p.b;
        const opener = try p.toolOpen(try b.plusLit(try b.litPlus("<function=", try p.toolName(try b.literal(self.name))), ">"));
        const body = try b.plus(try b.plus(try b.literal("\n"), try p.toolArgs(args)), try p.toolClose(try b.literal("</function>\n")));

        try b.orAssign(&self.tool_choice, try b.rule(try common_chat.parsers.indexName(self.a, "tool-", self.tool_index, ""), try p.tool(try b.plus(opener, body)), false));

        if (self.is_qwen3_coder) {
            const rest = try b.plus(try b.plus(try b.plus(body, try b.token("</tool_call>")), try b.space()), self.more);
            try b.orAssign(&self.tool_calls, try b.triggerRuleStartRest(try common_chat.parsers.indexName(self.a, "tool-calls-", self.tool_index, ""), opener, rest));
            try b.orAssign(&self.starts, opener);
        }
    }

    fn param(self: *Build, param_index: usize, prm: *const json.schema.Property, doc: *peg.SharedDoc) common_chat.exception.Error!void {
        const r = self.buildParam(param_index, prm, doc) catch |e| return common_chat.util.fromPeg(e);
        try (if (prm.required) &self.required_args else &self.optional_args).append(self.a, r);
    }

    fn buildParam(self: *Build, param_index: usize, prm: *const json.schema.Property, doc: *peg.SharedDoc) peg.Error!peg.ParserId {
        const p = self.cb;
        const b = &p.b;
        const rule_name = try common_chat.parsers.argName(self.a, self.tool_index, param_index, "");

        const arg_open = try p.toolArgOpen(try b.plusLit(try b.litPlus("<parameter=", try p.toolArgName(try b.literal(prm.name))), ">\n"));

        const types = prm.schema.valueTypes() catch |e| return peg.errors.fromSchema(e);

        var arg_value = try b.eps();
        if (!types.has(.string)) {
            const schema_name = try std.mem.concat(self.a, u8, &.{ rule_name, "-schema" });
            arg_value = try b.plus(try p.toolArgJsonValue(try b.schemaDoc(try b.json(), schema_name, doc, prm.schema, false)), self.arg_close);
        } else if (types.isOnly(.string)) {
            arg_value = self.arg_string;
        } else {
            // The string alternative accepts any text, so the grammar only keeps the raw string
            // rule. The parser still tries the JSON alternatives first to type the value.
            var json_value = try b.choiceEmpty();
            if (types.has(.object)) try b.orAssign(&json_value, try b.jsonObject());
            if (types.has(.array)) try b.orAssign(&json_value, try b.jsonArray());
            if (types.has(.number) or types.has(.integer)) try b.orAssign(&json_value, try b.jsonNumber());
            if (types.has(.boolean)) try b.orAssign(&json_value, try b.jsonBool());
            if (types.has(.null)) try b.orAssign(&json_value, try b.jsonNull());
            const typed = try b.atomic(try b.plus(try p.toolArgJsonValue(json_value), self.arg_close));
            arg_value = try b.gbnf(try b.orr(typed, self.arg_string), "xml-arg-string");
        }

        return b.rule(rule_name, try p.toolArg(try b.plus(arg_open, arg_value)), false);
    }
};

/// Ports `common_chat_params_init_qwen3_coder` (qwen3-coder.cpp:3 @1579b0254).
///
/// Return: owned by the arena `a`.
pub fn init(a: std.mem.Allocator, tmpl: *const common_chat.template.Template, inputs: *const common_chat.template.GenerationParams) common_chat.exception.Error!common_chat.params.ChatParams {
    var data: common_chat.params.ChatParams = .{};

    data.prompt = try common_chat.template.directApplyImpl(a, tmpl, inputs, null, null, null);
    data.generation_prompt = try common_chat.template.generationPromptImpl(a, tmpl, inputs, null, null, null);
    data.format = .peg_native;

    const supports_reasoning = common_chat.util.contains(tmpl.source(), "<think>");

    data.supports_thinking = supports_reasoning;
    try data.preserved_tokens.appendSlice(a, &.{ "<tool_call>", "</tool_call>" });

    const is_qwen3_coder = !supports_reasoning;

    // Compact reasoning: "<think>" + reasoning + "</think>" + content with no separators (Qwen4), unlike the
    // "<think>\n...\n</think>\n\n" of Qwen3.5. The template shows it when thinking is turned off.
    var compact_think = false;
    if (supports_reasoning) {
        var probe: common_chat.template.GenerationParams = .{};
        probe.messages = json.parse(a, "[{\"role\":\"user\",\"content\":\"x\"}]") catch |e| return common_chat.util.fromJson(e);
        probe.add_generation_prompt = true;
        probe.enable_thinking = false;
        if (common_chat.template.generationPrompt(a, tmpl, &probe)) |gp| {
            compact_think = std.mem.endsWith(u8, gp, "<think></think>");
        } else |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            // a template that cannot render without thinking keeps the default layout
        }
    }

    if (supports_reasoning) {
        data.thinking_start_tag = "<think>";
        // Support both </think> and <tool_call> as reasoning end sequences.
        // The newline variant comes first so it is included in the forced message
        // <function= is omitted, as it is a workaround for Qwen3-Coder which is not a thinking model
        try data.thinking_end_tags.appendSlice(a, &.{ "\n</think>", "</think>", "<tool_call>" });
        if (compact_think) {
            data.thinking_end_tags = .empty;
            try data.thinking_end_tags.appendSlice(a, &.{ "</think>", "<tool_call>" });
        }
        try data.preserved_tokens.appendSlice(a, &.{ "<think>", "</think>" });
    }

    try data.message_delimiters.add(a, .assistant, "<|im_start|>assistant");
    try data.message_delimiters.add(a, .tool, "<|im_start|>user\n<tool_response>"); // Qwen3-Coder, Qwen3.5, Nemotron Nano 3
    try data.message_delimiters.add(a, .tool, "<|im_start|>tool_response"); // StepFun-3.5-Flash
    try data.message_delimiters.add(a, .tool, "<|im_start|>tool\n"); // Qwen4
    try data.message_delimiters.add(a, .user, "<|im_start|>user");
    try data.message_delimiters.add(a, .system, "<|im_start|>system");

    const has_tools = common_chat.parsers.hasTools(&inputs.tools);
    const has_response_format = common_chat.parsers.hasResponseFormat(&inputs.json_schema);
    const extract_reasoning = inputs.reasoning_format != .none;
    const include_grammar = has_response_format or (has_tools and inputs.tool_choice.mode != .none);

    if (inputs.hasContinuation()) {
        const m = &inputs.continue_msg;

        var gp: std.ArrayList(u8) = .empty;
        try gp.appendSlice(a, gen_prefix);
        if (supports_reasoning) {
            try gp.appendSlice(a, if (compact_think) "<think>" else "<think>\n");
            try gp.appendSlice(a, m.reasoning_content);
            if (inputs.continue_final_message == .content) {
                try gp.appendSlice(a, if (compact_think) "</think>" else "\n</think>\n\n");
            }
        }
        if (inputs.continue_final_message == .content) {
            try gp.appendSlice(a, try m.renderContent(a, "\n\n"));
        }
        data.generation_prompt = gp.items;
        try data.prompt.append(a, data.generation_prompt, false);
    }

    var build: Build = .{
        .a = a,
        .inputs = inputs,
        .supports_reasoning = supports_reasoning,
        .extract_reasoning = extract_reasoning,
        .has_response_format = has_response_format,
        .has_tools = has_tools,
        .is_qwen3_coder = is_qwen3_coder,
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
