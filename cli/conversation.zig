//! The chat side of `llama-cli`: a conversation rendered through the model's
//! template by `cli/common_chat/`, each reply read back by the parser the
//! template asked for, and the reasoning shown apart from the answer.
//!
//! # Provenance
//!
//! **Mostly not a port.** Upstream's `llama-cli` (v1.1.1, `1579b0254`) is a
//! client of a `llama-server` it runs in-process: it posts the conversation
//! to `/v1/chat/completions` and prints the `reasoning_content` and `content`
//! deltas of the stream (`llama.cpp/tools/cli/cli-context.cpp`). This file
//! does in one process what that pair does across HTTP:
//!
//! - **the request**: what upstream's server makes of a body holding only
//!   `messages` -- `Chat.init` and `Chat.inputs`, after
//!   `oaicompat_chat_params_parse` (tools/server/server-common.cpp:1490 @1579b0254)
//!   and the chat options `load_model` (tools/server/server-context.cpp:1239 @1579b0254)
//!   sets from the command line, applied through a `common_chat_session`;
//! - **the stream**: every piece of reply fed to the session, which parses it
//!   partially, and diffed against the last message, then parsed whole at
//!   the end -- `Reply`, after `update_chat_msg`
//!   (tools/server/server-task.cpp:159 @1579b0254);
//! - **the display**: `ui::assistant_turn`, whose port is `Display`.
//!
//! One deliberate difference: upstream's server tokenizes the rendered
//! prompt whole with `parse_special`, so a message spelling a control token
//! becomes one. This tokenizes every input part of the session's prompt
//! (`common_chat_prompt`, whose parts carry the marks) with
//! `parse_special` off.
//!
//! # Behaviour
//!
//! This is the contract `testing/harness/conversation_ref.cpp` reimplements and
//! `make cnv-diff` holds the two to.
//!
//! Templates:
//!
//! - Source: `--chat-template`, else `--chat-template-file`, else the
//!   model's `tokenizer.chat_template`, else ChatML. One that does not
//!   parse is an error before the first turn.
//! - Bindings: those of upstream's `common_chat_template_direct_apply_impl`
//!   -- `messages`, `bos_token`, `eos_token`, `enable_thinking`, `datetime`,
//!   `date_string`, every kwarg, `add_generation_prompt` true, the
//!   `preserve_thinking` family from `preserve_reasoning`.
//! - `enable_thinking` is on when the template supports thinking, unless
//!   `--reasoning off`; an `enable_thinking` kwarg overrides it.
//! - Tokenized with `add_special` false (the template writes the opening).
//!   Input parts with `parse_special` off, template parts with it on: a
//!   message spelling `<|im_start|>` reaches the model as its characters.
//!
//! Turns (`-cnv`, stdin until EOF):
//!
//! - A turn is one trimmed line; blank lines are skipped. `-p` seeds the
//!   first turn.
//! - Every turn re-renders the whole history; the common token prefix with
//!   the cache is kept. Where `llama_memory_seq_rm` refuses (recurrent and
//!   hybrid models), the cache is cleared and re-decoded.
//! - `> ` on stderr marks a turn. `/exit` ends, `/clear` drops the history
//!   (keeping the system prompt), `/regen` answers the last turn again; any
//!   other `/word` is text.
//! - `LLAMAZIG_CNV_TRACE` writes `[turn: kept K, decoding S]` to stderr.
//!
//! Replies, as upstream's `ui::assistant_turn` shows its server's stream:
//!
//! - A control token prints its spelling only when the parser preserved it.
//!   Text ending inside a UTF-8 character is held until whole.
//! - The parser's `additional_stops` end the reply and are not shown; text
//!   that could start one is held, and dropped if the reply ends.
//! - After each piece the reply so far is parsed partially
//!   (`common_chat_parse`) and the new reasoning and answer shown; at the end
//!   it is parsed whole. `--skip-chat-parsing` reads everything as answer;
//!   `--reasoning-format none` leaves thinking in the answer. Tool calls are
//!   parsed, not shown.
//! - Reasoning opens with `\n[Start thinking]\n\n`; the answer begins after a
//!   newline if needed and `[End thinking]\n\n`. A final newline if the last
//!   text lacked one. `--color` greys the reasoning (`\e[90m` ... `\e[0m`).
//! - A reply that does not parse prints `Error: <message>` (red under
//!   `--color`), stops, and what was shown joins the history.
//! - History keeps the answer and, apart, `reasoning_content`.
//! - `--reasoning-budget N >= 0` with a parser that names an end tag runs
//!   upstream's budget sampler before the chain: N tokens after the start
//!   tag, then `--reasoning-budget-message` and the end tag are forced.
//! - Grammars: `-j`/`-jf`'s schema reaches the template as the request's
//!   `json_schema` (`{}` as any object). The template's own grammar, when
//!   it makes one, replaces the command line's and is fed the generation
//!   prompt first; when it makes none a schema's grammar is dropped.
//!   `--grammar` and `--grammar-file` apply as given, restarted each turn.

const std = @import("std");
const mod = @import("module.zig");
const llama = @import("llama");
const common_chat = @import("common_chat");
const json = @import("json");

/// Failures of the chat layer, told apart from the session's.
pub const Error = error{
    /// The template's render could not be matched with its trust marks.
    MarkingLost,
    /// The template produced nothing from a non-empty conversation; see
    /// `chat.Error.EmptyRender`.
    EmptyRender,
    /// The template could not be loaded or applied; `last_error` says why.
    ChatFailed,
};

/// The `what()` of the last `ChatFailed`, or of a kwarg that did not parse.
pub var last_error: std.ArrayList(u8) = .empty;

/// Where `last_error` lives: it outlives every chat.
fn fail(e: anyerror) anyerror {
    if (e == error.OutOfMemory) return e;
    setError(common_chat.what(e)) catch return error.OutOfMemory;
    return Error.ChatFailed;
}

fn setError(text: []const u8) !void {
    last_error.clearRetainingCapacity();
    try last_error.appendSlice(std.heap.smp_allocator, text);
}

// -----------------------------------------------------------------------------
// The kwargs

/// Replays the command line's writes to upstream's `default_template_kwargs`
/// -- a `std::map` from a name to the JSON text of its value -- and adds the
/// `preserve_reasoning` default added when nothing set it, at the end of
/// `common_params_parse_ex` (common/arg.cpp:789 @1579b0254).
///
/// Parameters:
/// - `a`: owns the result; an arena in practice.
/// - `ops`: `Args.kwargOps()`, in command-line order.
///
/// Return: the map's entries, one per name, the last write winning. On a
/// `--chat-template-kwargs` value that is not JSON, `error.JsonError` with
/// the parser's `what()` in `last_error`.
pub fn resolveKwargs(a: std.mem.Allocator, ops: []const mod.args.KwargOp) ![]common_chat.templates.KwArg {
    var map: std.ArrayList(common_chat.templates.KwArg) = .empty;
    for (ops) |op| switch (op) {
        .object => |text| {
            var v = json.parse(a, text) catch |e| {
                if (e == error.OutOfMemory) return e;
                try setError(json.what());
                return e;
            };
            var it = v.items();
            while (it.next()) |item| try put(a, &map, try a.dupe(u8, item.key), try json.dump(a, item.value, -1));
        },
        .set => |kv| try put(a, &map, kv.key, kv.value),
        .effort => |level| {
            if (std.mem.eql(u8, level, "default")) {
                for (map.items, 0..) |kv, i| if (std.mem.eql(u8, kv.key, "reasoning_effort")) {
                    _ = map.orderedRemove(i);
                    break;
                };
            } else {
                const v = try json.Value.from(a, level);
                try put(a, &map, "reasoning_effort", try json.dump(a, &v, -1));
            }
        },
    };
    if (find(map.items, "preserve_reasoning") == null) try put(a, &map, "preserve_reasoning", "true");
    return map.items;
}

fn put(a: std.mem.Allocator, map: *std.ArrayList(common_chat.templates.KwArg), key: []const u8, value: []const u8) !void {
    for (map.items) |*kv| if (std.mem.eql(u8, kv.key, key)) {
        kv.value = value;
        return;
    };
    try map.append(a, .{ .key = key, .value = value });
}

fn find(map: []const common_chat.templates.KwArg, key: []const u8) ?[]const u8 {
    for (map) |kv| if (std.mem.eql(u8, kv.key, key)) return kv.value;
    return null;
}

// -----------------------------------------------------------------------------
// The display

/// Ports `assistant_turn` (tools/cli/cli-ui.h:187 @1579b0254), in namespace
/// `ui`, with the part of `console` it drives: reasoning opens with
/// `[Start thinking]` and closes with `[End thinking]` when the answer
/// begins, and under `--color` is written grey -- the markers too -- as
/// `DISPLAY_TYPE_REASONING`'s colour in `set_display` (common/console.cpp:174 @1579b0254).
pub const Display = struct {
    out: *std.Io.Writer,
    /// `console`'s `advanced_display`: whether set_display writes anything.
    color: bool,
    /// `console`'s `current_display`, which outlives a turn.
    current: Kind = .reset,
    /// The turn's state, as `assistant_turn` holds it.
    mode: Mode = .content,
    trailing_newline: bool = true,
    is_inside_reasoning: bool = false,

    /// `assistant_display_mode`.
    pub const Mode = enum { reasoning, content };

    /// The `display_type`s a reply can switch to.
    pub const Kind = enum { reset, reasoning, err };

    /// The `assistant_turn` constructor.
    pub fn begin(self: *Display) !void {
        self.mode = .content;
        self.trailing_newline = true;
        self.is_inside_reasoning = false;
        try self.setDisplay(.reset);
    }

    /// Ports `assistant_turn`'s `push` (tools/cli/cli-ui.h:198 @1579b0254).
    pub fn push(self: *Display, m: Mode, buffer: []const u8) !void {
        if (m != self.mode) {
            try self.addNewlineIfNeeded();
            switch (m) {
                .content => {
                    if (self.is_inside_reasoning) {
                        try self.log("[End thinking]\n\n");
                        self.is_inside_reasoning = false;
                    }
                    try self.setDisplay(.reset);
                },
                .reasoning => {
                    try self.setDisplay(.reasoning);
                    self.is_inside_reasoning = true;
                    try self.log("\n[Start thinking]\n\n");
                },
            }
        }
        self.mode = m;
        if (buffer.len == 0) return;
        self.trailing_newline = buffer[buffer.len - 1] == '\n';
        try self.log(buffer);
        try self.out.flush();
    }

    /// The `assistant_turn` destructor.
    pub fn end(self: *Display) !void {
        try self.setDisplay(.reset);
        try self.addNewlineIfNeeded();
    }

    /// Ports `assistant_turn`'s `add_newline_if_needed` (tools/cli/cli-ui.h:226 @1579b0254).
    fn addNewlineIfNeeded(self: *Display) !void {
        if (!self.trailing_newline) {
            try self.log("\n");
            try self.out.flush();
        }
    }

    /// Ports `ui`'s `show_error` (tools/cli/cli-ui.h:234 @1579b0254) as a reply
    /// shows it: `console::error`, in red under `--color`, the colour before
    /// it restored.
    pub fn showError(self: *Display, title: []const u8) !void {
        const prev = self.current;
        try self.setDisplay(.err);
        try self.log("Error: ");
        try self.log(title);
        try self.log("\n");
        try self.setDisplay(prev);
        try self.out.flush();
    }

    /// `console::log("%s", s)`: up to the first NUL, as `c_str()` reads.
    fn log(self: *Display, s: []const u8) !void {
        const end_at = std.mem.findScalar(u8, s, 0) orelse s.len;
        try self.out.writeAll(s[0..end_at]);
    }

    /// Ports `console`'s `set_display` (common/console.cpp:174 @1579b0254) for
    /// the three kinds a reply uses.
    fn setDisplay(self: *Display, kind: Kind) !void {
        if (!self.color or self.current == kind) return;
        try self.out.writeAll(switch (kind) {
            .reset => "\x1b[0m",
            .reasoning => "\x1b[90m",
            .err => "\x1b[1m\x1b[31m",
        });
        self.current = kind;
        try self.out.flush();
    }
};

// -----------------------------------------------------------------------------
// The reply

/// One reply, read as the server's stream would carry it: each piece is fed
/// to the chat session, which parses the reply so far as a partial message,
/// and the difference from the last message is shown; `finish` parses it
/// whole. The reasoning and the answer shown are what the history keeps, as
/// `generate_completion` (tools/cli/cli-context.cpp:350 @1579b0254)
/// collects them.
pub const Reply = struct {
    gpa: std.mem.Allocator,
    display: *Display,
    /// `task_result_state::chat_session`: owns the reply so far.
    session: *common_chat.session.Session,
    /// The last message shown: `task_result_state::chat_msg`.
    msg: common_chat.Msg = .{},
    /// What the display was given: `generated_content`.
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    /// Set once a parse has failed and the error has been shown.
    failed: bool = false,

    /// Parameters:
    /// - `session`: the chat session; must outlive the reply.
    pub fn init(gpa: std.mem.Allocator, display: *Display, session: *common_chat.session.Session) !Reply {
        return .{ .gpa = gpa, .display = display, .session = session, .msg = try session.msg().clone(gpa) };
    }

    pub fn deinit(self: *Reply) void {
        self.msg.deinit(self.gpa);
        self.content.deinit(self.gpa);
        self.reasoning.deinit(self.gpa);
    }

    /// The `Session.Sink` this reply is.
    pub fn sink(self: *Reply) mod.session.Sink {
        return .{ .ctx = self, .text = onText };
    }

    fn onText(ctx: *anyopaque, text: *const common_chat.input.Input) anyerror!bool {
        const self: *Reply = @ptrCast(@alignCast(ctx));
        return self.update(text, true);
    }

    /// The final, whole parse.
    pub fn finish(self: *Reply) !bool {
        if (self.failed) return false;
        const none = common_chat.input.Input.init(self.gpa);
        return self.update(&none, false);
    }

    /// Ports `task_result_state`'s `update_chat_msg`
    /// (tools/server/server-task.cpp:159 @1579b0254) and what
    /// `generate_completion` does with the diffs: a reasoning delta, then a
    /// content delta, each shown when not empty; tool call deltas reach
    /// nobody, as upstream's CLI reads neither. A parse that throws ends the
    /// stream with its error, as the server's stream does.
    ///
    /// Parameters:
    /// - `added`: the new text, with the token that produced each piece.
    ///   Parsers match special tokens by id: without them a `</think>` is
    ///   never seen and the answer reads as reasoning.
    ///
    /// Return: false when the parse failed.
    fn update(self: *Reply, added: *const common_chat.input.Input, is_partial: bool) !bool {
        const parsed = (if (is_partial) self.session.feed(added) else self.session.finish(added)) catch |e| {
            if (e == error.OutOfMemory) return e;
            return self.reject(e);
        };
        if (parsed.empty()) return true;
        var new_msg = try parsed.clone(self.gpa);
        defer new_msg.deinit(self.gpa);
        var diffs = common_chat.msg.computeDiffs(self.gpa, &self.msg, &new_msg) catch |e| {
            if (e == error.OutOfMemory) return e;
            return self.reject(e);
        };
        defer diffs.deinit(self.gpa);
        for (diffs.items) |d| {
            if (d.reasoning_content_delta.len != 0) {
                try self.reasoning.appendSlice(self.gpa, d.reasoning_content_delta);
                try self.display.push(.reasoning, d.reasoning_content_delta);
            }
            if (d.content_delta.len != 0) {
                try self.content.appendSlice(self.gpa, d.content_delta);
                try self.display.push(.content, d.content_delta);
            }
        }
        // After the deltas are shown: they borrow from both messages.
        std.mem.swap(common_chat.Msg, &self.msg, &new_msg);
        return true;
    }

    fn reject(self: *Reply, e: anyerror) !bool {
        self.failed = true;
        try self.display.showError(common_chat.what(e));
        return false;
    }
};

// -----------------------------------------------------------------------------
// The conversation

/// The `json_schema` `oaicompat_chat_params_parse`
/// (tools/server/server-common.cpp:1490 @1579b0254) puts in the request:
/// the command line's schema, since the request names none, re-dumped; an
/// empty object meaning any object.
///
/// Parameters:
/// - `a`: owns the result.
/// - `text`: `-j`'s or `-jf`'s schema, already parsed once, or "".
///
/// Return: the schema's JSON, or "" for none.
fn requestSchema(a: std.mem.Allocator, text: []const u8) ![]const u8 {
    if (text.len == 0) return "";
    const v = json.parse(a, text) catch |e| return fail(e);
    if (v.isObject() and v.empty()) return "{\"type\":\"object\"}";
    return json.dump(a, &v, -1) catch |e| return fail(e);
}

/// The template's grammar as `common_sampler_init` (common/sampling.cpp:191
/// @1579b0254) builds it from the server task's sampling: lazy behind the
/// template's triggers when it says so, otherwise fed the generation
/// prompt's tokens, as a tool-call grammar is.
///
/// Return: the sampler, owned by the caller; `Error.GrammarFailed` when the
/// grammar does not parse.
fn templateGrammar(a: std.mem.Allocator, session: *mod.session.Session, cs: *const common_chat.session.Session) !*llama.api.types.llama_sampler {
    var trigger_patterns: std.ArrayList(?[*:0]const u8) = .empty;
    var trigger_tokens: std.ArrayList(llama.api.types.llama_token) = .empty;
    for (cs.grammar_triggers.items) |trigger| {
        switch (trigger.type) {
            .word => try trigger_patterns.append(a, (try a.dupeSentinel(u8, common_chat.util.regexEscape(a, trigger.value) catch |e| return fail(e), 0)).ptr),
            .pattern => try trigger_patterns.append(a, (try a.dupeSentinel(u8, trigger.value, 0)).ptr),
            .pattern_full => {
                const pattern = trigger.value;
                var anchored: []const u8 = "^$";
                if (pattern.len != 0) {
                    anchored = try std.mem.concat(a, u8, &.{
                        if (pattern[0] != '^') "^" else "",
                        pattern,
                        if (pattern[pattern.len - 1] != '$') "$" else "",
                    });
                }
                try trigger_patterns.append(a, (try a.dupeSentinel(u8, anchored, 0)).ptr);
            },
            .token => try trigger_tokens.append(a, trigger.token),
        }
    }

    const text = try a.dupeSentinel(u8, cs.grammar(), 0);
    const grmr = if (cs.grammar_lazy)
        llama.sampler.grammar.llama_sampler_init_grammar_lazy_patterns(session.vocab, text.ptr, "root", @ptrCast(trigger_patterns.items.ptr), trigger_patterns.items.len, trigger_tokens.items.ptr, trigger_tokens.items.len)
    else
        llama.sampler.grammar.llama_sampler_init_grammar(session.vocab, text.ptr, "root");
    const g = grmr orelse return mod.session.Error.GrammarFailed;
    if (cs.grammar_lazy) return g;

    // the generation prompt's tokens, less a leading one some tokenizers add
    // as a space before a special token
    const gp = cs.generationPrompt();
    if (gp.len != 0) {
        const ids = try session.tokenizeText(gp, .{ .add_special = false, .parse_special = true });
        defer session.allocator.free(ids);
        for (ids, 0..) |id, i| {
            if (i == 0) {
                var buf: [256]u8 = undefined;
                const n = llama.api.vocab.llama_token_to_piece(session.vocab, id, &buf, buf.len, 0, true);
                const first: u8 = if (n > 0) buf[0] else 0;
                if (std.ascii.isWhitespace(first) and !std.ascii.isWhitespace(gp[0])) continue;
            }
            llama.sampler.core.llama_sampler_accept(g, id);
        }
    }
    return g;
}

/// A conversation: the templates, the server's chat options, and the history.
pub const Chat = struct {
    gpa: std.mem.Allocator,
    /// Owns the kwargs and anything else that lives as long as the chat.
    arena: std.heap.ArenaAllocator,
    tmpls: common_chat.templates.Templates,
    settings: *const mod.args.Args,
    kwargs: []const common_chat.templates.KwArg,
    /// `server_chat_params::enable_thinking`: on unless `--reasoning off`,
    /// and only for a template that thinks.
    enable_thinking: bool,
    /// The system prompt, re-added by `/clear`.
    system: []const u8,
    /// The request's `json_schema`, from `requestSchema`: "" for none.
    json_schema: []const u8,
    history: std.ArrayList(common_chat.Msg) = .empty,

    /// Loads the templates and works out the chat options, as the server does
    /// when it loads a model.
    ///
    /// Parameters:
    /// - `gpa`: owns the chat; release with `deinit`.
    /// - `settings`: the command line; must outlive the chat.
    /// - `kwargs`: from `resolveKwargs`; must outlive the chat.
    /// - `model`: the loaded model, for its templates and BOS and EOS.
    /// - `override`: `--chat-template`'s text or `--chat-template-file`'s
    ///   contents, or "" for the model's own.
    /// - `system`: the system prompt, or "".
    ///
    /// Return: `Error.ChatFailed` with `last_error` set when the template
    /// does not load.
    pub fn init(
        gpa: std.mem.Allocator,
        settings: *const mod.args.Args,
        kwargs: []const common_chat.templates.KwArg,
        model: *const llama.api.types.llama_model,
        override: []const u8,
        system: []const u8,
    ) !Chat {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const info = common_chat.templates.modelInfo(a, model) catch |e| return fail(e);
        var tmpls = common_chat.templates.init(gpa, &info, override, "", "") catch |e| return fail(e);
        errdefer tmpls.deinit();
        const supports = common_chat.templates.supportEnableThinking(gpa, &tmpls) catch |e| return fail(e);
        var self: Chat = .{
            .gpa = gpa,
            .arena = arena,
            .tmpls = tmpls,
            .settings = settings,
            .kwargs = kwargs,
            .enable_thinking = settings.enable_reasoning != 0 and supports,
            .system = try a.dupe(u8, system),
            .json_schema = try requestSchema(a, settings.json_schema),
        };
        try self.addSystem();
        return self;
    }

    pub fn deinit(self: *Chat) void {
        self.clearHistory();
        self.history.deinit(self.gpa);
        self.tmpls.deinit();
        self.arena.deinit();
    }

    fn clearHistory(self: *Chat) void {
        for (self.history.items) |*m| m.deinit(self.gpa);
        self.history.clearRetainingCapacity();
    }

    /// `add_system_prompt` (tools/cli/cli-context.cpp:278 @1579b0254).
    fn addSystem(self: *Chat) !void {
        if (self.system.len != 0) try self.push("system", self.system, "");
    }

    /// `/clear`: the history dropped and the system prompt added again.
    pub fn clear(self: *Chat) !void {
        self.clearHistory();
        try self.addSystem();
    }

    /// Adds a user turn.
    pub fn addUser(self: *Chat, text: []const u8) !void {
        try self.push("user", text, "");
    }

    /// `/regen`: drops the last reply.
    ///
    /// Return: false when the history does not end in one.
    pub fn dropReply(self: *Chat) bool {
        const last = self.history.getLastOrNull() orelse return false;
        if (!std.mem.eql(u8, last.role, "assistant")) return false;
        var m = self.history.pop().?;
        m.deinit(self.gpa);
        return true;
    }

    fn push(self: *Chat, role: []const u8, content: []const u8, reasoning: []const u8) !void {
        var m: common_chat.Msg = .{};
        errdefer m.deinit(self.gpa);
        m.role = try self.gpa.dupe(u8, role);
        m.content = try dumpSafeText(self.gpa, content);
        m.reasoning_content = try dumpSafeText(self.gpa, reasoning);
        try self.history.append(self.gpa, m);
    }

    /// What reaches upstream's server of a message's text: the request body
    /// goes out as `body.dump_safe()` (`generate_completion`,
    /// tools/cli/cli-context.cpp:350 @1579b0254), so invalid UTF-8 in a
    /// prompt or a file arrives as U+FFFD where it once threw.
    ///
    /// Return: owned by `gpa`.
    fn dumpSafeText(gpa: std.mem.Allocator, text: []const u8) ![]u8 {
        if (std.unicode.utf8ValidateSlice(text)) return gpa.dupe(u8, text);
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        const v = try json.Value.from(a, text);
        const dumped = try json.dumpSafe(a, &v, -1);
        const back = try json.parse(a, dumped);
        return gpa.dupe(u8, back.string);
    }

    /// The request `oaicompat_chat_params_parse` (tools/server/server-common.cpp:1490
    /// @1579b0254) builds for a body of `messages` alone: no tools, the
    /// command line's schema, a generation prompt, the server's reasoning
    /// format, its thinking switch -- which an `enable_thinking` kwarg
    /// overrides -- and its kwargs.
    fn inputs(self: *const Chat) !common_chat.templates.TemplatesInputs {
        var enable_thinking = self.enable_thinking;
        if (find(self.kwargs, "enable_thinking")) |v| {
            if (std.mem.eql(u8, v, "true")) {
                enable_thinking = true;
            } else if (std.mem.eql(u8, v, "false")) {
                enable_thinking = false;
            } else if (v.len != 0 and v[0] == '"') {
                try setError("invalid type for \"enable_thinking\" (expected boolean, got string)");
                return Error.ChatFailed;
            }
        }
        const caps = common_chat.templates.getCaps(&self.tmpls);
        return .{
            .messages = self.history.items,
            .add_generation_prompt = true,
            .use_jinja = true,
            .parallel_tool_calls = common_chat.templates.capsValue(caps, "supports_parallel_tool_calls"),
            .reasoning_format = self.settings.reasoning_format,
            .enable_thinking = enable_thinking,
            .chat_template_kwargs = self.kwargs,
            .force_pure_content = self.settings.skip_chat_parsing,
            .json_schema = self.json_schema,
        };
    }

    /// The grammar the server task samples a turn with once
    /// `apply_sampling` (chat.cpp:2056 @1579b0254) of `common_chat_session` has
    /// run on the command line's: the template's own when it made one; none
    /// when it did not and the command line's came from a schema; else the
    /// command line's `--grammar`.
    ///
    /// Return: `.turn` owns a sampler the caller frees.
    fn turnGrammar(self: *const Chat, a: std.mem.Allocator, session: *mod.session.Session, cs: *const common_chat.session.Session) !mod.session.TurnGrammar {
        if (!cs.hasTemplate()) return .session;
        if (cs.grammar().len != 0) return .{ .turn = try templateGrammar(a, session, cs) };
        if (self.settings.json_schema.len != 0) return .none;
        return .session;
    }

    /// One reply to the conversation as it stands, shown on `display` and
    /// added to the history.
    ///
    /// Parameters:
    /// - `session`: the loaded model.
    /// - `display`: where the reply goes.
    /// - `echo`: when not null, the rendered prompt is written there first --
    ///   the one-shot path's `--display-prompt`.
    ///
    /// Return: the number of tokens generated; `session.last_stop` says why
    /// the reply ended.
    pub fn reply(self: *Chat, session: *mod.session.Session, display: *Display, echo: ?*std.Io.Writer) !usize {
        var arena_state = std.heap.ArenaAllocator.init(self.gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();

        const in = try self.inputs();
        // `oaicompat_chat_params_parse`'s session, over the model's vocabulary
        var chat_session = common_chat.session.Session.init(self.gpa, &self.tmpls, @ptrCast(session.vocab), &in, .{}) catch |e| return fail(e);
        defer chat_session.deinit();

        const prompt = chat_session.prompt();
        const prompt_text = try prompt.str(a);
        if (prompt_text.len == 0 and self.history.items.len != 0) return Error.EmptyRender;
        const segments = try segmentsFor(a, prompt);
        if (echo) |w| {
            try w.writeAll(prompt_text);
            try w.flush();
        }

        const rbudget = try self.budget(a, session, &chat_session);
        defer if (rbudget) |rb| llama.sampler.core.llama_sampler_free(rb);
        const grammar = try self.turnGrammar(a, session, &chat_session);
        defer if (grammar == .turn) llama.sampler.core.llama_sampler_free(grammar.turn);

        var r = try Reply.init(self.gpa, display, &chat_session);
        defer r.deinit();
        try display.begin();
        const n = session.generateTurn(segments, .{
            // the session's token-level `preserved_tokens`: a preserved
            // token counts only when it is one token
            .preserved = chat_session.preserved_tokens.items,
            .stops = chat_session.additionalStops(),
            .rbudget = rbudget,
            .grammar = grammar,
        }, r.sink()) catch |e| {
            try display.end();
            return e;
        };
        _ = try r.finish();
        try display.end();

        try self.push("assistant", r.content.items, r.reasoning.items);
        return n;
    }

    /// The reasoning budget sampler `common_sampler_init`
    /// (common/sampling.cpp:191 @1579b0254) builds from the server task's
    /// budget fields: only for a template with an end-of-thinking tag, only
    /// when there is a budget (or a lazy grammar), and fed the generation
    /// prompt's tokens so a template that opens the block itself starts it
    /// counting.
    ///
    /// Return: the sampler, or null.
    fn budget(self: *const Chat, a: std.mem.Allocator, session: *mod.session.Session, cs: *const common_chat.session.Session) !?*llama.api.types.llama_sampler {
        if (cs.thinkingEndTags().len == 0) return null;
        const n_budget = self.settings.reasoning_budget;
        if (!(cs.grammar_lazy or n_budget >= 0)) return null;

        const tok = struct {
            fn run(al: std.mem.Allocator, s: *mod.session.Session, text: []const u8) ![]llama.api.types.llama_token {
                const ids = try s.tokenizeText(text, .{ .add_special = false, .parse_special = true });
                defer s.allocator.free(ids);
                return al.dupe(llama.api.types.llama_token, ids);
            }
        }.run;

        const start = try tok(a, session, cs.thinkingStartTag());
        var ends: std.ArrayList([]const llama.api.types.llama_token) = .empty;
        for (cs.thinkingEndTags()) |tag| {
            if (tag.len != 0) try ends.append(a, try tok(a, session, tag));
        }
        if (start.len == 0 or ends.items.len == 0) return null;

        var forced: std.ArrayList(llama.api.types.llama_token) = .empty;
        if (self.settings.reasoning_budget_message.len != 0) {
            try forced.appendSlice(a, try tok(a, session, self.settings.reasoning_budget_message));
        }
        try forced.appendSlice(a, ends.items[0]);

        const rb = mod.reasoning_budget.init(
            session.vocab,
            &.{start},
            ends.items,
            forced.items,
            if (n_budget < 0) std.math.maxInt(i32) else n_budget,
            .idle,
        ) catch return error.OutOfMemory;

        // The generation prompt's tokens, less a leading one some tokenizers
        // add as a space before a special token.
        const gp = cs.generationPrompt();
        if (gp.len != 0) {
            const ids = try tok(a, session, gp);
            for (ids, 0..) |id, i| {
                if (i == 0) {
                    var buf: [256]u8 = undefined;
                    const n = llama.api.vocab.llama_token_to_piece(session.vocab, id, &buf, buf.len, 0, true);
                    const first: u8 = if (n > 0) buf[0] else 0;
                    if (std.ascii.isWhitespace(first) and !std.ascii.isWhitespace(gp[0])) continue;
                }
                llama.sampler.core.llama_sampler_accept(rb, id);
            }
        }
        return rb;
    }
};

/// The rendered prompt split into runs of one trust level: its parts, a
/// template part trusted -- special tokens parsed -- and an input part not.
///
/// Return: segments borrowing from `prompt`, allocated in `a`.
fn segmentsFor(a: std.mem.Allocator, prompt: *const common_chat.prompt.Prompt) ![]mod.chat.Segment {
    var out: std.ArrayList(mod.chat.Segment) = .empty;
    for (prompt.parts.items) |part| {
        if (part.text.len == 0) continue;
        try out.append(a, .{ .text = part.text, .trusted = !part.is_input });
    }
    return out.items;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the display brackets reasoning as upstream's assistant_turn does" {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var d: Display = .{ .out = &w, .color = false };
    try d.begin();
    try d.push(.reasoning, "hmm");
    try d.push(.reasoning, " ok");
    try d.push(.content, "Paris.");
    try d.end();
    try std.testing.expectEqualStrings("\n[Start thinking]\n\nhmm ok\n[End thinking]\n\nParis.\n", w.buffered());
}

test "a reply with no answer never closes its thinking, and colour is grey" {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var d: Display = .{ .out = &w, .color = true };
    try d.begin();
    try d.push(.reasoning, "x\n");
    try d.end();
    try std.testing.expectEqualStrings("\x1b[90m\n[Start thinking]\n\nx\n\x1b[0m", w.buffered());
}

test "kwargs replay in order, the last write wins, and preserve_reasoning defaults on" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const ops = [_]mod.args.KwargOp{
        .{ .object = "{\"enable_thinking\": false, \"x\": [1, \"a\"]}" },
        .{ .set = .{ .key = "enable_thinking", .value = "true" } },
        .{ .effort = "high" },
        .{ .effort = "default" },
    };
    const kw = try resolveKwargs(a, &ops);
    try std.testing.expectEqual(@as(usize, 3), kw.len);
    try std.testing.expectEqualStrings("true", find(kw, "enable_thinking").?);
    try std.testing.expectEqualStrings("[1,\"a\"]", find(kw, "x").?);
    try std.testing.expectEqualStrings("true", find(kw, "preserve_reasoning").?);
    try std.testing.expect(find(kw, "reasoning_effort") == null);
}

test "the stop-string search holds back a partial stop and cuts at a full one" {
    const stops = [_][]const u8{"</s>"};
    try std.testing.expectEqual(@as(?usize, 5), mod.session.findStop(&stops, "hello</", 2, false));
    try std.testing.expectEqual(@as(?usize, 5), mod.session.findStop(&stops, "hello</s>", 2, true));
    try std.testing.expectEqual(@as(?usize, null), mod.session.findStop(&stops, "hello", 2, false));
    try std.testing.expectEqual(@as(usize, 1), mod.session.validUtf8Len("a\xc3"));
}
