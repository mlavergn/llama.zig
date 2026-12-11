//! A model's chat templates, and applying them: a conversation into a
//! prompt, with the grammar, triggers and parser its reply is read with.
//!
//! # Provenance
//!
//! Ports the template half of `llama.cpp/common/chat.cpp` (llama.cpp v1.1.1,
//! `1579b0254`): `common_chat_templates` and its init, free, source and
//! explicit flag; `common_chat_templates_inputs`; `common_chat_verify_template`;
//! `common_chat_format_single` and `common_chat_format_example`;
//! `common_chat_templates_get_caps`;
//! `common_chat_templates_support_enable_thinking`;
//! `common_chat_get_asr_prompt`; `common_chat_get_tts_prompt` and
//! `common_chat_template_render`; the `workaround` namespace;
//! `common_chat_try_specialized_template`; and
//! `common_chat_templates_apply` with its Jinja and legacy arms. From
//! `llama.cpp/common/common.cpp`, `common_token_to_piece`. Each declaration
//! names what it ports and the line it began at.
//!
//! # Ownership
//!
//! `Templates` owns its two templates, released with `deinit`. Every other
//! function takes an arena `a` and returns what it built in it.
//!
//! # libllama
//!
//! The model is reached through libllama's port, `@import("llama").api`,
//! never a `llama_*` C symbol: in a harness the C symbols are upstream's.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const json = @import("json");
const peg = @import("peg");

/// One `chat_template_kwargs` entry: a name and the JSON text of its value.
pub const KwArg = struct { key: []const u8, value: []const u8 };

/// Ports `common_chat_templates_inputs` (chat.h:285 @1579b0254). Everything
/// is borrowed for the duration of the call it is passed to.
pub const TemplatesInputs = struct {
    messages: []const mod.msg.Msg = &.{},
    grammar: []const u8 = "",
    json_schema: []const u8 = "",
    add_generation_prompt: bool = true,
    continue_final_message: mod.msg.Continuation = .none,
    use_jinja: bool = true,
    // Parameters below only supported when use_jinja is true
    tools: []const mod.msg.Tool = &.{},
    tool_choice: mod.msg.ToolChoice = .{},
    parallel_tool_calls: bool = false,
    reasoning_format: mod.msg.ReasoningFormat = .none, // TODO: refactor this to "bool enable_thinking"
    enable_thinking: bool = true,
    /// A `std`'s `map`: iterated sorted by key, which `applyJinja` does whatever
    /// order this is in. A repeated key is the map's one entry, the last.
    chat_template_kwargs: []const KwArg = &.{},
    add_bos: bool = false,
    add_eos: bool = false,
    force_pure_content: bool = false,
};

/// What `common_chat_templates_init` reads off a model: its templates and
/// its vocabulary's BOS and EOS. A field is null where libllama has none.
pub const ModelInfo = struct {
    /// `llama_model_chat_template(model, nullptr)`
    chat_template: ?[]const u8 = null,
    /// `llama_model_chat_template(model, "tool_use")`
    tool_use_template: ?[]const u8 = null,
    /// `llama_model_chat_template(model, "tts")`
    tts_template: ?[]const u8 = null,
    /// `common_token_to_piece(vocab, llama_vocab_bos(vocab), true)`; null
    /// for `LLAMA_TOKEN_NULL`
    bos: ?[]const u8 = null,
    eos: ?[]const u8 = null,
    add_bos: bool = false,
    add_eos: bool = false,
    /// the `llama_model *`, read for its special tokens and its tts
    /// dictionaries; null in a hand-built info, which has neither
    model: ?*const anyopaque = null,
};

/// Ports `common_token_to_piece` (common/common.cpp:1901 @1579b0254), the
/// `special` arm: a token's text through libllama's port.
///
/// Return: owned by `a`.
fn tokenToPiece(a: std.mem.Allocator, vocab: anytype, token: i32) mod.exception.Error![]u8 {
    const api = @import("llama").api;
    var buf = try a.alloc(u8, 16);
    var n = api.vocab.llama_token_to_piece(vocab, token, buf.ptr, @intCast(buf.len), 0, true);
    if (n < 0) {
        buf = try a.alloc(u8, @intCast(-n));
        const check = api.vocab.llama_token_to_piece(vocab, token, buf.ptr, @intCast(buf.len), 0, true);
        @import("llama").impl.assert(check == -n, "common/common.cpp", 1908, "check == -n_chars");
        n = check;
    }
    return buf[0..@intCast(n)];
}

/// Reads a loaded model's `ModelInfo` through libllama's port.
///
/// Parameters:
/// - `a`: owns the strings returned.
/// - `model`: a `llama_model *`, from whichever `llama.h` import the
///   caller has; it is only passed through.
pub fn modelInfo(a: std.mem.Allocator, model: *const anyopaque) mod.exception.Error!ModelInfo {
    const api = @import("llama").api;
    const ModelPtr = @typeInfo(@TypeOf(api.model.llama_model_chat_template)).@"fn".param_types[0].?;
    const m: ModelPtr = @ptrCast(@alignCast(model));
    var info: ModelInfo = .{};
    if (api.model.llama_model_chat_template(m, null)) |s| info.chat_template = try a.dupe(u8, std.mem.span(@as([*:0]const u8, @ptrCast(s))));
    if (api.model.llama_model_chat_template(m, "tool_use")) |s| info.tool_use_template = try a.dupe(u8, std.mem.span(@as([*:0]const u8, @ptrCast(s))));
    if (api.model.llama_model_chat_template(m, "tts")) |s| info.tts_template = try a.dupe(u8, std.mem.span(@as([*:0]const u8, @ptrCast(s))));
    const vocab = api.model.llama_model_get_vocab(m);
    const bos = api.vocab.llama_vocab_bos(vocab);
    const eos = api.vocab.llama_vocab_eos(vocab);
    if (bos != -1) info.bos = try tokenToPiece(a, vocab, bos);
    if (eos != -1) info.eos = try tokenToPiece(a, vocab, eos);
    info.add_bos = api.vocab.llama_vocab_get_add_bos(vocab);
    info.add_eos = api.vocab.llama_vocab_get_add_eos(vocab);
    info.model = model;
    return info;
}

/// `llama_model *` of `ModelInfo.model`, typed as libllama's port takes it.
fn modelPtr(model: *const anyopaque) @typeInfo(@TypeOf(@import("llama").api.model.llama_model_chat_template)).@"fn".param_types[0].? {
    return @ptrCast(@alignCast(model));
}

/// The tts dictionaries of `common_chat_templates_init`: listed by name in
/// `tokenizer.tts_dicts`, each its `tokenizer.tts_dict.<name>.keys` and
/// `.values`; one whose arrays differ in length is skipped with an error.
///
/// Return: the dictionaries, owned by `a`.
fn readTtsDicts(a: std.mem.Allocator, model: *const anyopaque) mod.exception.Error!mod.tts_norm.TtsDicts {
    const api = @import("llama").api;
    const m = modelPtr(model);
    const Entry = struct { name: []const u8, keys: std.ArrayList([]const u8) = .empty, values: std.ArrayList([]const u8) = .empty };
    // a `std::map`: sorted by name, `operator[]` reusing an entry
    var entries: std.ArrayList(Entry) = .empty;
    const span = struct {
        fn f(p: [*c]const u8) []const u8 {
            return if (p == null) "" else std.mem.span(@as([*:0]const u8, @ptrCast(p)));
        }
    }.f;
    var i: i32 = 0;
    while (i < api.model.llama_model_meta_arr_n(m, "tokenizer.tts_dicts")) : (i += 1) {
        const name = try a.dupe(u8, span(api.model.llama_model_meta_arr_str(m, "tokenizer.tts_dicts", i)));
        const key = try std.fmt.allocPrintSentinel(a, "tokenizer.tts_dict.{s}.keys", .{name}, 0);
        const val_key = try std.fmt.allocPrintSentinel(a, "tokenizer.tts_dict.{s}.values", .{name}, 0);
        const n = api.model.llama_model_meta_arr_n(m, key.ptr);
        if (n < 0 or api.model.llama_model_meta_arr_n(m, val_key.ptr) != n) {
            mod.log.err("{s}: the tts dictionary '{s}' has no value for each of its keys (ignoring it)\n", .{ "common_chat_templates_init", name });
            continue;
        }
        var at: usize = 0;
        while (at < entries.items.len and std.mem.order(u8, entries.items[at].name, name) == .lt) at += 1;
        if (at == entries.items.len or !std.mem.eql(u8, entries.items[at].name, name)) try entries.insert(a, at, .{ .name = name });
        const dict = &entries.items[at];
        var j: i32 = 0;
        while (j < n) : (j += 1) {
            try dict.keys.append(a, try a.dupe(u8, span(api.model.llama_model_meta_arr_str(m, key.ptr, j))));
            try dict.values.append(a, try a.dupe(u8, span(api.model.llama_model_meta_arr_str(m, val_key.ptr, j))));
        }
    }
    const out = try a.alloc(mod.tts_norm.TtsDicts.Entry, entries.items.len);
    for (entries.items, out) |e, *o| o.* = .{ .name = e.name, .dict = .{ .keys = e.keys.items, .values = e.values.items } };
    return .{ .entries = out };
}

/// Ports `CHATML_TEMPLATE_SRC` (chat.cpp:845 @1579b0254).
pub const chatml_template_src =
    "{%- for message in messages -%}\n" ++
    "  {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}\n" ++
    "{%- endfor -%}\n" ++
    "{%- if add_generation_prompt -%}\n" ++
    "  {{- '<|im_start|>assistant\n' -}}\n" ++
    "{%- endif -%}";

/// Ports `common_chat_templates` (chat.cpp:314 @1579b0254).
pub const Templates = struct {
    gpa: std.mem.Allocator,
    add_bos: bool,
    add_eos: bool,
    /// Model had builtin template or template overridden was specified.
    has_explicit_template: bool,
    /// the vocabulary's special tokens, which the parsers built from these
    /// templates borrow; null without a model
    specials: ?*peg.arena.Tokens = null,
    /// always set (defaults to chatml)
    template_default: mod.template.Template,
    template_tool_use: ?mod.template.Template,
    /// the prompt of a text to speak
    template_tts: ?mod.template.Template = null,
    /// dictionaries of the model for tts_dict(), by name; null without a
    /// model
    tts_dicts: ?mod.tts_norm.TtsDicts = null,
    /// what `tts_dicts` holds
    dicts_mem: ?std.heap.ArenaAllocator = null,

    /// Ports `common_chat_templates_free` (chat.cpp:853 @1579b0254).
    pub fn deinit(self: *Templates) void {
        self.template_default.deinit();
        if (self.template_tool_use) |*t| t.deinit();
        if (self.template_tts) |*t| t.deinit();
        if (self.specials) |t| t.destroy();
        if (self.dicts_mem) |*m| m.deinit();
        self.* = undefined;
    }
};

/// Ports `common_chat_templates_set_specials` (chat.cpp:857 @1579b0254):
/// overrides the special tokens, for testing.
///
/// Parameters:
/// - `specials`: taken over, freed with the templates; null is none.
pub fn setSpecials(tmpls: *Templates, specials: ?*peg.arena.Tokens) void {
    if (tmpls.specials) |t| t.destroy();
    tmpls.specials = specials;
}

/// Ports `common_chat_templates_init` (chat.cpp:1003 @1579b0254): the model's
/// templates, or the override, with the vocabulary's BOS, EOS and special
/// tokens, a known template bug patched, and the model's tts dictionaries.
///
/// Parameters:
/// - `gpa`: owns the result; release with `Templates.deinit`.
/// - `model`: what the model holds, or null without one -- which, like
///   upstream's `GGML_ASSERT(model != nullptr)`, needs an override.
/// - `chat_template_override`: a template's source, or "" for the model's.
///
/// Return: `error.RuntimeError` when the default template does not parse,
/// its `what()` "std::exception", as the C++'s `throw e;` of a
/// `const std::exception &` slices it.
pub fn init(gpa: std.mem.Allocator, model: ?*const ModelInfo, chat_template_override: []const u8, bos_token_override: []const u8, eos_token_override: []const u8) mod.exception.Error!Templates {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var default_template_src: []const u8 = "";
    var template_tool_use_src: []const u8 = "";

    var has_explicit_template = chat_template_override.len != 0;
    if (chat_template_override.len == 0) {
        @import("llama").impl.assert(model != null, "common/chat.cpp", 1012, "model != nullptr");
        const info = model.?;
        if (info.chat_template) |s| {
            default_template_src = s;
            has_explicit_template = true;
        }
        if (info.tool_use_template) |s| {
            template_tool_use_src = s;
            has_explicit_template = true;
        }
    } else {
        default_template_src = chat_template_override;
    }
    if (default_template_src.len == 0 or std.mem.eql(u8, default_template_src, "chatml")) {
        if (template_tool_use_src.len != 0) {
            default_template_src = template_tool_use_src;
        } else {
            default_template_src = chatml_template_src;
        }
    }

    // TODO @ngxson : this is a temporary hack to prevent chat template from throwing an error
    // Ref: https://github.com/ggml-org/llama.cpp/pull/15230#issuecomment-3173959633
    if (mod.util.contains(default_template_src, "<|channel|>") and
        // search for the error message and patch it
        mod.util.contains(default_template_src, "in message.content or"))
    {
        default_template_src = try stdlib.strings.replaceAll(a, default_template_src, "{%- if \"<|channel|>analysis<|message|>\" in message.content or " ++
            "\"<|channel|>final<|message|>\" in message.content %}", "{%- if false %}");
    }

    var token_bos = bos_token_override;
    var token_eos = eos_token_override;
    var add_bos = false;
    var add_eos = false;
    var specials: ?*peg.arena.Tokens = null;
    errdefer if (specials) |t| t.destroy();
    if (model) |info| {
        token_bos = try vocabToken(info.bos, "BOS", "bos_token", default_template_src, template_tool_use_src);
        token_eos = try vocabToken(info.eos, "EOS", "eos_token", default_template_src, template_tool_use_src);
        add_bos = info.add_bos;
        add_eos = info.add_eos;
        if (info.model) |m| {
            const api = @import("llama").api;
            specials = peg.arena.Tokens.fromVocab(gpa, api.model.llama_model_get_vocab(modelPtr(m))) catch |e| return mod.util.fromPeg(e);
        }
    }

    const template_default = mod.template.Template.init(gpa, default_template_src, token_bos, token_eos) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        mod.log.err("{s}: error: {s}\n", .{ "common_chat_templates_init", mod.exception.what(e) });
        mod.log.err("{s}: failed to initialize chat template\n", .{"common_chat_templates_init"});
        mod.log.err("{s}: please consider disabling jinja via --no-jinja, or using another chat template\n", .{"common_chat_templates_init"});
        return mod.exception.throw(error.RuntimeError, "std::exception", .{});
    };
    var tmpls: Templates = .{
        .gpa = gpa,
        .add_bos = add_bos,
        .add_eos = add_eos,
        .has_explicit_template = has_explicit_template,
        .specials = specials,
        .template_default = template_default,
        .template_tool_use = null,
    };
    specials = null;
    errdefer tmpls.deinit();
    if (template_tool_use_src.len != 0) {
        tmpls.template_tool_use = mod.template.Template.init(gpa, template_tool_use_src, token_bos, token_eos) catch |e| blk: {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            mod.log.err("{s}: failed to parse tool use chat template (ignoring it): {s}\n", .{ "common_chat_templates_init", mod.exception.what(e) });
            break :blk null;
        };
    }
    // task templates of the model, kept with a chat template override
    if (model) |info| {
        if (info.tts_template) |src| {
            tmpls.template_tts = mod.template.Template.init(gpa, src, token_bos, token_eos) catch |e| blk: {
                if (e == error.OutOfMemory) return error.OutOfMemory;
                mod.log.err("{s}: failed to parse the tts chat template (ignoring it): {s}\n", .{ "common_chat_templates_init", mod.exception.what(e) });
                break :blk null;
            };
        }
        // dictionaries for tts_dict(), listed by name in tokenizer.tts_dicts
        if (info.model) |m| {
            tmpls.dicts_mem = .init(gpa);
            tmpls.tts_dicts = try readTtsDicts(tmpls.dicts_mem.?.allocator(), m);
        }
    }
    return tmpls;
}

/// `get_token` in `common_chat_templates_init`: the piece, or "" with a
/// warning where a template names a token the vocabulary lacks.
fn vocabToken(piece: ?[]const u8, name: []const u8, jinja_variable_name: []const u8, default_src: []const u8, tool_use_src: []const u8) mod.exception.Error![]const u8 {
    if (piece) |p| return p;
    if (mod.util.contains(default_src, jinja_variable_name) or mod.util.contains(tool_use_src, jinja_variable_name)) {
        mod.log.wrn("common_chat_templates_init: warning: vocab does not have a {s} token, jinja template won't work as intended.\n", .{name});
    }
    return "";
}

/// Ports `common_chat_templates_was_explicit` (chat.cpp:861 @1579b0254).
pub fn wasExplicit(tmpls: *const Templates) bool {
    return tmpls.has_explicit_template;
}

/// Ports `common_chat_templates_source` (chat.cpp:990 @1579b0254): the
/// default template's source, or the `tool_use` one's ("" without one).
pub fn source(tmpls: *const Templates, variant: []const u8) []const u8 {
    if (variant.len != 0) {
        if (std.mem.eql(u8, variant, "tool_use")) {
            if (tmpls.template_tool_use) |*t| return t.source();
            return "";
        }
        mod.log.dbg("{s}: unknown template variant: {s}\n", .{ "common_chat_templates_source", variant });
    }
    return tmpls.template_default.source();
}

/// The boolean half of `common_chat_templates_get_caps` (chat.cpp:2093
/// @1579b0254): the tool-use template's capabilities when there is one, the
/// default's otherwise, sorted by name as the `std`'s `map` is.
pub fn getCaps(tmpls: *const Templates) [9]mod.caps.Caps.Entry {
    return capsOf(tmpls).toMap();
}

/// take the more expressive template when available
fn capsOf(tmpls: *const Templates) *const mod.caps.Caps {
    if (tmpls.template_tool_use) |*t| return &t.caps;
    return &tmpls.template_default.caps;
}

/// Ports `common_chat_templates_get_caps` (chat.cpp:2093 @1579b0254) whole:
/// `getCaps`'s members, then `reasoning_effort_levels` and
/// `reasoning_effort_rejected`.
///
/// Return: an object owned by `a`.
pub fn getCapsJson(a: std.mem.Allocator, tmpls: *const Templates) mod.exception.Error!json.Value {
    const caps = capsOf(tmpls);
    var result = json.Value.emptyObject();
    for (caps.toMap()) |e| try result.set(a, e.name, .{ .boolean = e.value });
    var levels = json.Value.emptyArray();
    for (caps.reasoning_effort_levels) |l| try levels.pushBack(a, try json.Value.from(a, l));
    try result.set(a, "reasoning_effort_levels", levels);
    var rejected = json.Value.emptyArray();
    for (caps.reasoning_effort_rejected) |l| try rejected.pushBack(a, try json.Value.from(a, l));
    try result.set(a, "reasoning_effort_rejected", rejected);
    return result;
}

/// `caps[name]` of `getCaps`: false for a name it lacks, as `std`'s `map`'s
/// `operator[]` default-inserts.
pub fn capsValue(entries: [9]mod.caps.Caps.Entry, name: []const u8) bool {
    for (entries) |e| if (std.mem.eql(u8, e.name, name)) return e.value;
    return false;
}

/// Ports `common_chat_templates_support_enable_thinking` (chat.cpp:389
/// @1579b0254): whether one user turn applied with thinking on reports
/// that the template thinks.
pub fn supportEnableThinking(gpa: std.mem.Allocator, tmpls: *const Templates) mod.exception.Error!bool {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const msg: mod.msg.Msg = .{ .role = "user", .content = "test" };
    const inputs: TemplatesInputs = .{
        .messages = &.{msg},
        .enable_thinking = true,
        .add_generation_prompt = true,
        .reasoning_format = .deepseek,
    };
    const params = try apply(a, tmpls, &inputs);
    return params.supports_thinking;
}

/// Ports `common_chat_prompt_preset` (chat.h:520 @1579b0254).
pub const PromptPreset = struct {
    system: []const u8,
    user: []const u8,
    has_language: bool = false, // the preset already handles the language, do not append it
    has_context: bool = false, // the preset already handles the context, use preset.user
    media_first: bool = false, // the media goes before the user text
    needs_audio_length: bool = false, // the user text depends on the audio length, call again with it
};

/// Ports `common_chat_template_render` (chat.cpp:866 @1579b0254): a task
/// template (e.g. "tts") rendered with the given variables, and the text
/// normalization helpers `tts_norm_scan()`, `tts_norm_sub()`, `tts_dict()`
/// and `tts_g2p()`.
///
/// Return: the text, owned by `a`.
fn templateRender(a: std.mem.Allocator, tmpl: *const mod.template.Template, vars: *const json.Value, tts_dicts: ?*const mod.tts_norm.TtsDicts, g2p: ?mod.tts_norm.G2p) mod.exception.Error![]u8 {
    var r: mod.template.Render = undefined;
    r.init(a, false);
    defer r.deinit();
    // text normalization helpers: tts_norm_scan(), tts_norm_sub(), tts_dict() and tts_g2p(), see docs/tts-norm-patterns.md
    try mod.tts_norm.addBuiltins(r.alloc(), &r, mod.template.Render.set);
    try r.bindJson(vars, false);
    try r.set("bos_token", try r.string(tmpl.bosToken()));
    try r.set("eos_token", try r.string(tmpl.eosToken()));
    const scope = mod.tts_norm.Scope.enter(tts_dicts, g2p);
    defer scope.leave();
    return r.run(tmpl, a);
}

/// Ports `is_vibevoice_asr_template` (chat.cpp:889 @1579b0254):
/// VibeVoice-ASR, the default system prompt of the template the converter
/// writes.
fn isVibevoiceAsrTemplate(src: []const u8) bool {
    return mod.util.contains(src, "transcribes audio input into text output in JSON format");
}

/// Ports `is_qwen3_asr_template` (chat.cpp:894 @1579b0254): Qwen3-ASR,
/// the template marks the transcript boundary with `<asr_text>`.
fn isQwen3AsrTemplate(src: []const u8) bool {
    return std.mem.indexOf(u8, src, "<asr_text>") != null;
}

/// Ports `is_lfm3_template` (chat.cpp:879 @1579b0254): LFM3 format
/// detection, the template renders deferred tools inside
/// `<additional_tools>...</additional_tools>`.
fn isLfm3Template(src: []const u8) bool {
    return mod.util.contains(src, "<additional_tools>");
}

/// Ports `lfm3_language_name` (chat.cpp:899 @1579b0254): LFM3-Audio, a
/// language code to its name; an unknown code is kept as given.
fn lfm3LanguageName(a: std.mem.Allocator, language: []const u8) mod.exception.Error![]const u8 {
    const names = [_]struct { []const u8, []const u8 }{
        .{ "ar", "Arabic" },   .{ "da", "Danish" },  .{ "de", "German" },  .{ "el", "Greek" },  .{ "en", "English" },
        .{ "es", "Spanish" },  .{ "fi", "Finnish" }, .{ "fr", "French" },  .{ "he", "Hebrew" }, .{ "it", "Italian" },
        .{ "ja", "Japanese" }, .{ "ko", "Korean" },  .{ "nl", "Dutch" },   .{ "pl", "Polish" }, .{ "pt", "Portuguese" },
        .{ "sv", "Swedish" },  .{ "tr", "Turkish" }, .{ "zh", "Chinese" },
    };
    // `string_lower` (chat.cpp:883 @1579b0254): std::tolower, ASCII in the "C" locale
    const code = try std.ascii.allocLowerString(a, language);
    for (names) |n| {
        if (std.mem.eql(u8, n[0], code)) return n[1];
    }
    return language;
}

/// Ports `lfm3_asr_system_prompt` (chat.cpp:911 @1579b0254): LFM3-Audio, no
/// language lets the model detect it.
///
/// Return: owned by `a`.
fn lfm3AsrSystemPrompt(a: std.mem.Allocator, language: []const u8) mod.exception.Error![]const u8 {
    if (language.len == 0) return "Perform ASR.";
    return std.mem.concat(a, u8, &.{ "Perform ASR in ", try lfm3LanguageName(a, language), "." });
}

/// Ports `common_chat_get_asr_prompt` (chat.cpp:918 @1579b0254).
///
/// Parameters:
/// - `a`: owns what the preset holds.
/// - `tmpls`: the templates, or null.
/// - `language`: the requested language, or "".
/// - `audio_length`: in seconds, 0 if unknown.
/// - `context`: extra info from the user (names, hotwords), used only by
///   some presets, see `has_context`.
pub fn getAsrPrompt(a: std.mem.Allocator, tmpls: ?*const Templates, language: []const u8, audio_length: f64, context: []const u8) mod.exception.Error!PromptPreset {
    if (tmpls) |t| {
        const src = t.template_default.source();
        if (mod.parsers.lfm2.isLfm2Template(src)) {
            return .{ .system = "Perform ASR.", .user = "" };
        } else if (isLfm3Template(src)) {
            return .{ .system = try lfm3AsrSystemPrompt(a, language), .user = "", .has_language = true };
        } else if (isVibevoiceAsrTemplate(src)) {
            // without the audio length the model does not know where the audio ends and loops
            const keys = "transcribe it with these keys: Start time, End time, Speaker ID, Content";
            var num: [64]u8 = undefined;
            const n = stdlib.libc.snprintf(&num, num.len, "%.2f", audio_length);
            const len_text = num[0..@intCast(@min(@max(n, 0), num.len - 1))];
            var preset: PromptPreset = .{ .system = "", .user = "", .media_first = true, .needs_audio_length = true };
            if (context.len == 0) {
                preset.user = try std.mem.concat(a, u8, &.{ "\nThis is a ", len_text, " seconds audio, please ", keys });
            } else {
                // string_format's %s stops at a NUL
                const ctx_text = context[0 .. std.mem.indexOfScalar(u8, context, 0) orelse context.len];
                preset.user = try std.mem.concat(a, u8, &.{ "\nThis is a ", len_text, " seconds audio, with extra info: ", ctx_text, "\n\nPlease ", keys });
                preset.has_context = true;
            }
            return preset;
        } else if (isQwen3AsrTemplate(src)) {
            // Context belongs in the system turn and the user turn is audio only.
            // Language is detected from the audio, so do not append it to the user text.
            return .{ .system = try a.dupe(u8, context), .user = "", .has_context = true, .has_language = true };
        }
    }
    return .{ .system = "", .user = "Transcribe audio to text" };
}

/// Ports `common_chat_get_tts_prompt` (chat.cpp:957 @1579b0254): the prompt
/// of the model's "tts" chat template for the text to speak; language and
/// voice are optional, the template defines their defaults.
///
/// Parameters:
/// - `a`: owns the result.
/// - `tmpls`: the templates, or null.
/// - `text`, `language`, `voice`: what the template is given.
/// - `g2p`: the letter-to-sound model of the template's `tts_g2p()`
///   (e.g. `mtmd_gen_audio_g2p`), or null.
///
/// Return: the prompt, empty if the model has no such template.
pub fn getTtsPrompt(a: std.mem.Allocator, tmpls: ?*const Templates, text: []const u8, language: []const u8, voice: []const u8, g2p: ?mod.tts_norm.G2p) mod.exception.Error![]const u8 {
    const t = tmpls orelse return "";
    const tts = if (t.template_tts) |*x| x else return "";
    var message = json.Value.emptyObject();
    try message.set(a, "role", try json.Value.from(a, "user"));
    try message.set(a, "content", try json.Value.from(a, text));
    var messages = json.Value.emptyArray();
    try messages.pushBack(a, message);
    var vars = json.Value.emptyObject();
    try vars.set(a, "messages", messages);
    try vars.set(a, "language", try json.Value.from(a, language));
    try vars.set(a, "voice", try json.Value.from(a, voice));
    return templateRender(a, tts, &vars, if (t.tts_dicts) |*d| d else null, g2p);
}

/// Ports `common_chat_get_speech_system_prompt` (chat.cpp:969 @1579b0254):
/// the system prompt line for the speech language and voice (LFM3-Audio),
/// with the voices of its "tts" template.
///
/// Parameters:
/// - `a`: owns the result.
/// - `tmpls`: the templates, or null.
/// - `language`, `voice`: the requested language and voice, or "".
///
/// Return: the line, empty when the model does not use one.
pub fn getSpeechSystemPrompt(a: std.mem.Allocator, tmpls: ?*const Templates, language: []const u8, voice: []const u8) mod.exception.Error![]const u8 {
    const t = tmpls orelse return "";
    if (!isLfm3Template(t.template_default.source())) return "";
    // same voices as the "tts" template
    const v = try std.ascii.allocLowerString(a, voice);
    const has_voice = std.mem.eql(u8, v, "female") or std.mem.eql(u8, v, "male");
    if (language.len == 0 and !has_voice) return "";
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "Speak");
    if (language.len != 0) {
        try out.appendSlice(a, " in ");
        try out.appendSlice(a, try lfm3LanguageName(a, language));
    }
    if (has_voice) {
        try out.appendSlice(a, " using a ");
        try out.appendSlice(a, v);
        try out.appendSlice(a, " voice");
    }
    try out.append(a, '.');
    return out.items;
}

/// Ports `common_chat_verify_template` (chat.cpp:768 @1579b0254): whether
/// one user turn applies, through Jinja or through libllama's built-in
/// template families.
pub fn verifyTemplate(gpa: std.mem.Allocator, tmpl: []const u8, use_jinja: bool) mod.exception.Error!bool {
    if (use_jinja) {
        verifyJinja(gpa, tmpl) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            mod.log.err("{s}: failed to apply template: {s}\n", .{ "common_chat_verify_template", mod.exception.what(e) });
            return false;
        };
        return true;
    }
    const api = @import("llama").api;
    const Message = std.meta.Child(@typeInfo(@TypeOf(api.llama.llama_chat_apply_template)).@"fn".param_types[1].?);
    const chat = [_]Message{.{ .role = "user", .content = "test" }};
    const z = try gpa.dupeSentinel(u8, tmpl, 0);
    defer gpa.free(z);
    const res = api.llama.llama_chat_apply_template(z.ptr, &chat, 1, true, null, 0);
    return res >= 0;
}

/// The `try` block of `common_chat_verify_template`'s Jinja arm.
fn verifyJinja(gpa: std.mem.Allocator, tmpl: []const u8) mod.exception.Error!void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var tmpls = try init(gpa, null, tmpl, "", "");
    defer tmpls.deinit();
    const msg: mod.msg.Msg = .{ .role = "user", .content = "test" };
    const inputs: TemplatesInputs = .{ .messages = &.{msg} };
    _ = try apply(arena_state.allocator(), &tmpls, &inputs);
}

/// Ports `common_chat_format_single` (chat.cpp:794 @1579b0254): what adding
/// `new_msg` to `past_msg` adds to the rendered conversation.
///
/// Return: owned by the arena `a`.
pub fn formatSingle(a: std.mem.Allocator, tmpls: *const Templates, past_msg: []const mod.msg.Msg, new_msg: mod.msg.Msg, add_ass: bool, use_jinja: bool) mod.exception.Error![]const u8 {
    var inputs: TemplatesInputs = .{
        .use_jinja = use_jinja,
        .add_bos = tmpls.add_bos,
        .add_eos = tmpls.add_eos,
    };
    var fmt_past_msg: []const u8 = "";
    if (past_msg.len != 0) {
        inputs.messages = past_msg;
        inputs.add_generation_prompt = false;
        fmt_past_msg = try (try apply(a, tmpls, &inputs)).prompt.str(a);
    }
    var ss: std.ArrayList(u8) = .empty;
    // if the past_msg ends with a newline, we must preserve it in the formatted version
    if (add_ass and fmt_past_msg.len != 0 and fmt_past_msg[fmt_past_msg.len - 1] == '\n') {
        try ss.appendSlice(a, "\n");
    }
    // format chat with new_msg
    const all = try a.alloc(mod.msg.Msg, past_msg.len + 1);
    @memcpy(all[0..past_msg.len], past_msg);
    all[past_msg.len] = new_msg;
    inputs.messages = all;
    inputs.add_generation_prompt = add_ass;
    const fmt_new_msg = try (try apply(a, tmpls, &inputs)).prompt.str(a);
    // get the diff part
    try ss.appendSlice(a, try mod.util.substr(fmt_new_msg, fmt_past_msg.len, fmt_new_msg.len -% fmt_past_msg.len));
    return ss.items;
}

/// Ports `common_chat_format_example` (chat.cpp:824 @1579b0254): a short
/// fixed conversation rendered, for the log.
///
/// Return: owned by the arena `a`.
pub fn formatExample(a: std.mem.Allocator, tmpls: *const Templates, use_jinja: bool, chat_template_kwargs: []const KwArg) mod.exception.Error![]const u8 {
    const msgs = [_]mod.msg.Msg{
        .{ .role = "system", .content = "You are a helpful assistant" },
        .{ .role = "user", .content = "Hello" },
        .{ .role = "assistant", .content = "Hi there" },
        .{ .role = "user", .content = "How are you?" },
    };
    const inputs: TemplatesInputs = .{
        .use_jinja = use_jinja,
        .add_bos = tmpls.add_bos,
        .add_eos = tmpls.add_eos,
        .chat_template_kwargs = chat_template_kwargs,
        .messages = &msgs,
    };
    return (try apply(a, tmpls, &inputs)).prompt.str(a);
}

// -----------------------------------------------------------------------------
// workaround

/// `j == "s"`.
fn isStr(v: *const json.Value, s: []const u8) bool {
    return v.isString() and std.mem.eql(u8, v.string, s);
}

/// Ports `workaround`'s `map_developer_role_to_system` (chat.cpp:1283 @1579b0254).
fn mapDeveloperRoleToSystem(a: std.mem.Allocator, messages: *json.Value) mod.exception.Error!void {
    var it = messages.items();
    while (it.next()) |item| {
        const message = item.value;
        if (message.contains("role")) {
            const role = message.index(a, "role") catch |e| return mod.util.fromJson(e);
            if (isStr(role, "developer")) role.assign(a, try json.Value.from(a, "system"));
        }
    }
}

/// Ports `workaround`'s `system_message_not_supported` (chat.cpp:1295
/// @1579b0254): a leading system message merged into the next one, or
/// dropped when it is alone.
fn systemMessageNotSupported(a: std.mem.Allocator, messages: *json.Value) mod.exception.Error!void {
    if (messages.empty()) return;
    const first = messages.front() catch |e| return mod.util.fromJson(e);
    const role = first.at("role") catch |e| return mod.util.fromJson(e);
    if (!isStr(role, "system")) return;
    if (messages.size() > 1) {
        mod.log.dbg("Merging system prompt into next message\n", .{});
        const first_content = (first.at("content") catch |e| return mod.util.fromJson(e)).get([]const u8) catch |e| return mod.util.fromJson(e);
        const second = messages.indexAt(a, 1) catch |e| return mod.util.fromJson(e);
        const second_content = (second.at("content") catch |e| return mod.util.fromJson(e)).get([]const u8) catch |e| return mod.util.fromJson(e);
        const merged = try std.mem.concat(a, u8, &.{ first_content, "\n", second_content });
        const slot = second.index(a, "content") catch |e| return mod.util.fromJson(e);
        slot.assign(a, try json.Value.from(a, merged));
        messages.eraseIndex(a, 0) catch |e| return mod.util.fromJson(e);
    } else {
        mod.log.wrn("Removing system prompt due to template not supporting system role\n", .{});
        messages.eraseIndex(a, 0) catch |e| return mod.util.fromJson(e);
    }
}

/// Ports `workaround`'s `requires_non_null_content` (chat.cpp:1311 @1579b0254).
fn requiresNonNullContent(a: std.mem.Allocator, messages: *json.Value) mod.exception.Error!void {
    @import("llama").impl.assert(messages.isArray(), "common/chat.cpp", 1312, "messages.is_array()");
    var it = messages.items();
    while (it.next()) |item| {
        const message = item.value;
        if (message.contains("tool_calls") and !message.contains("content")) {
            const slot = message.index(a, "content") catch |e| return mod.util.fromJson(e);
            slot.assign(a, try json.Value.from(a, ""));
        }
    }
}

/// Ports `workaround`'s `func_args_not_string` (chat.cpp:1320 @1579b0254): a
/// tool call's string arguments parsed, for a template that reads them as
/// an object.
fn funcArgsNotString(a: std.mem.Allocator, messages: *json.Value) mod.exception.Error!void {
    @import("llama").impl.assert(messages.isArray(), "common/chat.cpp", 1321, "messages.is_array()");
    var it = messages.items();
    while (it.next()) |item| {
        const message = item.value;
        if (!message.contains("tool_calls")) continue;
        const tool_calls = message.index(a, "tool_calls") catch |e| return mod.util.fromJson(e);
        var calls = tool_calls.items();
        while (calls.next()) |call| {
            const tool_call = call.value;
            if (!tool_call.contains("function")) continue;
            const function = tool_call.index(a, "function") catch |e| return mod.util.fromJson(e);
            if (!function.contains("arguments")) continue;
            const args = function.index(a, "arguments") catch |e| return mod.util.fromJson(e);
            if (args.isString()) {
                const parsed = json.parse(a, args.string) catch |e| {
                    return mod.exception.throw(error.RuntimeError, "Failed to parse tool call arguments as JSON: {s}", .{mod.exception.what(mod.util.fromJson(e))});
                };
                args.assign(a, parsed);
            }
        }
    }
}

/// Ports `workaround`'s `trim_all_content` (chat.cpp:1345 @1579b0254): each
/// message's content, reasoning and text parts trimmed.
///
/// Return: copies owned by `a`.
fn trimAllContent(a: std.mem.Allocator, messages: []const mod.msg.Msg) mod.exception.Error![]mod.msg.Msg {
    const helpers = mod.autoparser.helpers;
    const out = try a.alloc(mod.msg.Msg, messages.len);
    for (messages, out) |m, *o| {
        o.* = m;
        o.content = helpers.trimWhitespace(m.content);
        o.reasoning_content = helpers.trimWhitespace(m.reasoning_content);
        o.content_parts = .empty;
        for (m.content_parts.items) |part| {
            var p = part;
            if (std.mem.eql(u8, part.type, "text")) p.text = helpers.trimWhitespace(part.text);
            try o.content_parts.append(a, p);
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// apply

/// Ports `common_chat_params_init_lfm2_tokens` (chat.cpp:1369 @1579b0254).
fn initLfm2Tokens(a: std.mem.Allocator, tmpl: *const mod.template.Template, inputs: *const mod.template.GenerationParams) mod.exception.Error!mod.params.ChatParams {
    return mod.parsers.lfm2.init(a, tmpl, inputs, true);
}

/// Ports `common_chat_params_init_lfm2_5` (chat.cpp:1373 @1579b0254).
fn initLfm25(a: std.mem.Allocator, tmpl: *const mod.template.Template, inputs: *const mod.template.GenerationParams) mod.exception.Error!mod.params.ChatParams {
    return mod.parsers.lfm2.init(a, tmpl, inputs, false);
}

/// Ports `common_chat_template_detect_params_init` (chat.cpp:1379
/// @1579b0254): the dedicated handler for a template, picked from its
/// source, or null for the autoparser. Order matters: the first match
/// wins, and later checks assume the earlier ones did not match.
pub fn detectParamsInit(src: []const u8) ?mod.template.ParamsInitFn {
    const has = mod.util.contains;
    if (has(src, "You are Apertus 1.5 Omni") and
        has(src, "<|inner_prefix|>") and
        has(src, "<|tools_prefix|>"))
    {
        mod.log.dbg("Using specialized template: Apertus 1.5\n", .{});
        return mod.parsers.apertus.init;
    }

    // Ministral/Mistral Large 3 - uses special reasoning structure fixes, can't use autoparser
    // Note: Mistral Small 3.2 uses [CALL_ID] which Ministral doesn't have, so we can distinguish them
    if (has(src, "[SYSTEM_PROMPT]") and has(src, "[TOOL_CALLS]") and
        has(src, "[ARGS]") and !has(src, "[CALL_ID]"))
    {
        mod.log.dbg("Using specialized template: Ministral/Magistral Large 3\n", .{});
        return mod.parsers.ministral3.init;
    }

    // LLM-jp-4.1 - GPT-OSS dialect (spaces after special tokens, <|end|>-separated parallel calls)
    if (has(src, "chat_format=llm-jp-harmony-v1")) {
        mod.log.dbg("Using specialized template: LLM-jp Harmony v1\n", .{});
        return mod.parsers.llm_jp_harmony.init;
    }

    // Harmony XML tool calls, checked before the GPT-OSS JSON calls
    if (has(src, "<|channel|>") and has(src, "<|constrain|>xml") and has(src, "rfl:parameter")) {
        mod.log.dbg("Using specialized template: Harmony XML\n", .{});
        return mod.parsers.harmony_xml.init;
    }

    // GPT-OSS - has unique channel-based structure that needs dedicated handler
    if (has(src, "<|channel|>")) {
        mod.log.dbg("Using specialized template: GPT-OSS\n", .{});
        return mod.parsers.gpt_oss.init;
    }

    // Muse Spark shares the Muse recipient protocol and adds a commentary recipient.
    if (has(src, "to=commentary") and has(src, "<|eom|>")) {
        mod.log.dbg("Using specialized template: Muse Spark\n", .{});
        return mod.parsers.muse_spark.init;
    }

    // Muse Glimmer format using " to=<recipient>" recipients and <|eom|>/<|eot|> message terminators.
    if (has(src, "<atem:function_calls>") and has(src, "<|eom|>")) {
        mod.log.dbg("Using specialized template: Muse Glimmer\n", .{});
        return mod.parsers.muse_glimmer.init;
    }

    // Olala: <|channel_start|>{analysis,final,tools}<|content|>...<|channel_end|>, XML tool calls with JSON arguments
    if (has(src, "<|channel_start|>") and has(src, "<toolcalls>")) {
        mod.log.dbg("Using specialized template: Olala\n", .{});
        return mod.parsers.olala.init;
    }

    // Functionary v3.2 - uses recipient-based format with >>>recipient\n{content}
    // Detection: template has ">>>all" for content and ">>>" prefix for tool calls
    if (has(src, ">>>all") and has(src, ">>>${recipient}")) {
        mod.log.dbg("Using specialized template: Functionary v3.2\n", .{});
        return mod.parsers.functionary_v3_2.init;
    }

    // Kimi K2 Thinking - uses unique tool call ID format: functions.<name>:<index>
    // Detection: template has "<|tool_calls_section_begin|>" and "functions." prefix in tool call IDs
    if (has(src, "<|tool_calls_section_begin|>") and
        has(src, "<|tool_call_begin|>"))
    {
        mod.log.dbg("Using specialized template: Kimi K2 Thinking\n", .{});
        return mod.parsers.kimi_k2.init;
    }

    // Kimi K3 - the <|open|>/<|close|>/<|end_of_msg|> markers are unique to it
    if (has(src, "<|open|>") and has(src, "<|close|>") and
        has(src, "<|end_of_msg|>"))
    {
        mod.log.dbg("Using specialized template: Kimi K3\n", .{});
        return mod.parsers.kimi_k3.init;
    }

    // K2 Horizon - <|ifm|im_start|> turns, <ifm|think*> reasoning picked by reasoning_effort and
    // <ifm|tool_calls> sections; the three think tag pairs defeat the autoparser's reasoning detection
    if (has(src, "<|ifm|im_start|>") and
        has(src, "<ifm|tool_calls>"))
    {
        mod.log.dbg("Using specialized template: K2 Horizon\n", .{});
        return mod.parsers.k2_horizon.init;
    }

    // Ling 3.0 / Bailing V3 - <role>X</role> sections with <arg_key>/<arg_value> tagged
    // tool calls. <role> sections are unique to this family among the tagged-arg templates.
    if (has(src, "<role>ASSISTANT</role>") and
        has(src, "<arg_key>"))
    {
        mod.log.dbg("Using specialized template: Ling 3.0 (Bailing V3)\n", .{});
        return mod.parsers.ling3.init;
    }

    // Cohere2 MoE / North Code - marker-wrapped format with <|START_TEXT|> content and
    // <|START_ACTION|> JSON tool calls. <|START_TEXT|> is unique to this template (the older
    // Command-R templates use <|START_RESPONSE|>).
    if (has(src, "<|START_TEXT|>") and
        has(src, "<|START_ACTION|>"))
    {
        mod.log.dbg("Using specialized template: Cohere2 MoE\n", .{});
        return mod.parsers.cohere2moe.init;
    }

    if (mod.parsers.lfm2.isLfm2Template(src)) {
        mod.log.dbg("Using specialized template: LFM2\n", .{});
        return initLfm2Tokens;
    }

    // LFM2.5 format detection: template uses plain "List of tools: [...]" with no special tokens
    if (has(src, "List of tools: ") and
        !has(src, "<|tool_list_start|>"))
    {
        mod.log.dbg("Using specialized template: LFM2.5\n", .{});
        return initLfm25;
    }

    // GigaChatV3 format detection
    if (has(src, "<|role_sep|>") and
        has(src, "<|message_sep|>") and
        !has(src, "<|function_call|>"))
    {
        mod.log.dbg("Using specialized template: GigaChatV3\n", .{});
        return mod.parsers.gigachat_v3.init;
    }

    // MiniMax-M3: the namespace token "]<]minimax[>[" collides with the autoparser's
    // markup delimiters, so detect the template and use a dedicated parser.
    if (has(src, "]<]minimax[>[") and
        has(src, "<tool_call>") and
        has(src, "<invoke name="))
    {
        mod.log.dbg("Using specialized template: MiniMax-M3\n", .{});
        return mod.parsers.minimax_m3.init;
    }

    // DeepSeek V3.2/V4 format detection: template defines dsml_token and uses it for tool calls.
    // The template source contains the token as a variable assignment, not as a literal in markup.
    // V3.2 names the tool call block "function_calls", V4 names it "tool_calls".
    // V4.1 tag names have a leading space and its template does not name the dsml_token variable.
    if ((has(src, "dsml_token") and
        has(src, "DSML") and
        (has(src, "function_calls") or
            has(src, "tool_calls"))) or
        has(src, "｜DSML｜ calls>"))
    {
        mod.log.dbg("Using specialized template: DeepSeek V3.2/V4/V4.1\n", .{});
        return mod.parsers.deepseek.init;
    }

    // Gemma4 format detection
    if (has(src, "'<|tool_call>call:'")) {
        mod.log.dbg("Using specialized template: Gemma4\n", .{});
        return mod.parsers.gemma4.init;
    }

    // MiniCPM5 - XML tool calls with <function name="..."><param name="...">...</param></function>
    if (has(src, "Tool usage guidelines:") and
        has(src, "<function name=\"") and
        has(src, "<param name=\""))
    {
        mod.log.dbg("Using specialized template: MiniCPM5\n", .{});
        return mod.parsers.minicpm5.init;
    }

    // TranslateGemma - user content must follow a custom schema with language codes
    if (has(src, "[source_lang_code]") and
        has(src, "[target_lang_code]"))
    {
        mod.log.dbg("Using specialized template: TranslateGemma\n", .{});
        return mod.parsers.translate_gemma.init;
    }

    // Qwen3-Coder XML tool calls, also used by Nemotron Nano 3, Qwen3.5 and StepFun-3.5-Flash
    if (has(src, "<tool_call>") and
        has(src, "<function=") and
        has(src, "<parameter=") and
        // Exclude models that don't use \n between tags
        !has(src, "'<tool_call><function=' ~ tool_call.name ~ '>'"))
    {
        mod.log.dbg("Using specialized template: Qwen3-Coder\n", .{});
        return mod.parsers.qwen3_coder.init;
    }

    // Inkling 1 and 2
    if (mod.parsers.inkling.isInklingTemplate(src)) {
        mod.log.dbg("Using specialized template: Inkling\n", .{});
        return mod.parsers.inkling.init;
    }

    return null;
}

/// Ports `common_chat_try_specialized_template` (chat.cpp:1593
/// @1579b0254): the template's dedicated handler, run, when it has one.
///
/// Return: null when it has none.
pub fn trySpecializedTemplate(a: std.mem.Allocator, tmpl: *const mod.template.Template, params: *const mod.template.GenerationParams) mod.exception.Error!?mod.params.ChatParams {
    const init_fn = tmpl.params_init orelse return null;
    return try init_fn(a, tmpl, params);
}

/// `std::map<std::string, std::string>`'s iteration: by key, bytewise; a
/// repeated key keeps its last value.
fn sortedKwargs(a: std.mem.Allocator, kwargs: []const KwArg) mod.exception.Error![]KwArg {
    const out = try a.alloc(KwArg, kwargs.len);
    var n: usize = 0;
    outer: for (kwargs) |kv| {
        for (out[0..n]) |*e| if (std.mem.eql(u8, e.key, kv.key)) {
            e.value = kv.value;
            continue :outer;
        };
        out[n] = kv;
        n += 1;
    }
    const sorted = out[0..n];
    std.mem.sort(KwArg, sorted, {}, struct {
        fn lt(_: void, x: KwArg, y: KwArg) bool {
            return std.mem.order(u8, x.key, y.key) == .lt;
        }
    }.lt);
    return sorted;
}

/// Ports `common_chat_templates_apply_jinja` (chat.cpp:1602 @1579b0254).
fn applyJinja(a: std.mem.Allocator, tmpls: *const Templates, inputs: *const TemplatesInputs) mod.exception.Error!mod.params.ChatParams {
    var params: mod.template.GenerationParams = .{};
    params.tools = try mod.msg.toolsToJsonOaicompat(a, inputs.tools);
    const tmpl = if (params.tools.isArray() and tmpls.template_tool_use != null) &tmpls.template_tool_use.? else &tmpls.template_default;
    const src = tmpl.source();
    const caps = tmpl.originalCaps();
    var messages_to_render = inputs.messages;
    if (mod.util.contains(src, "You have access to the following functions in JSONSchema format")) {
        // StepFun: trim message contents (including typed content parts) before rendering,
        // otherwise leftover whitespace drives the model into reasoning loops (issue #24181)
        messages_to_render = try trimAllContent(a, inputs.messages);
    }
    params.messages = if (mod.util.contains(src, "｜DSML｜ calls>"))
        try mod.msg.renderMessagesToJsonDeepseekV41(a, messages_to_render, caps.contentCaps())
    else
        try mod.msg.renderMessagesToJson(a, messages_to_render, caps.contentCaps());
    params.tool_choice = inputs.tool_choice;
    params.reasoning_format = inputs.reasoning_format;
    params.enable_thinking = inputs.enable_thinking;
    params.grammar = inputs.grammar;
    params.add_generation_prompt = inputs.add_generation_prompt;
    params.add_bos = tmpls.add_bos;
    params.add_eos = tmpls.add_eos;
    params.specials = tmpls.specials;

    params.continue_final_message = inputs.continue_final_message;
    if (params.continue_final_message != .none) {
        params.add_generation_prompt = false;

        if (inputs.messages.len != 0) {
            // Render messages[:-1] and store continuation message separately
            params.continue_msg = inputs.messages[inputs.messages.len - 1];
            params.messages.eraseIndex(a, params.messages.size() - 1) catch |e| return mod.util.fromJson(e);
        }

        if (params.continue_final_message == .auto and inputs.messages.len != 0) {
            // Resolve based on message content
            params.continue_final_message = .content;
            if (params.continue_msg.reasoning_content.len != 0 and
                params.continue_msg.content.len == 0 and
                params.continue_msg.content_parts.items.len == 0)
            {
                params.continue_final_message = .reasoning;
            }
        }
    }

    if (!mod.util.contains(src, "<|channel|>")) {
        // map developer to system for all models except for GPT-OSS
        try mapDeveloperRoleToSystem(a, &params.messages);
    }

    if (!caps.supports_system_role) {
        try systemMessageNotSupported(a, &params.messages);
    }

    if (caps.supports_tool_calls) {
        // some templates will require the content field in tool call messages
        // to still be non-null, this puts an empty string everywhere where the
        // content field is null
        try requiresNonNullContent(a, &params.messages);
    }

    if (caps.supports_object_arguments) {
        try funcArgsNotString(a, &params.messages);
    }

    params.extra_context = try mod.template.extraContext(a);
    for (try sortedKwargs(a, inputs.chat_template_kwargs)) |el| {
        const slot = params.extra_context.index(a, el.key) catch |e| return mod.util.fromJson(e);
        slot.assign(a, json.parse(a, el.value) catch |e| return mod.util.fromJson(e));
    }

    if (inputs.json_schema.len != 0) {
        params.json_schema = json.parse(a, inputs.json_schema) catch |e| return mod.util.fromJson(e);
    }

    params.parallel_tool_calls = inputs.parallel_tool_calls;

    if (params.tools.isArray()) {
        if (params.tool_choice.mode != .none and params.grammar.len != 0) {
            return mod.exception.throw(error.RuntimeError, "Cannot specify grammar with tools", .{});
        }
        if (caps.supports_tool_calls and !caps.supports_tools) {
            mod.log.wrn("Template supports tool calls but does not natively describe tools. The fallback behaviour used may " ++
                "produce bad results, inspect prompt w/ --verbose & consider overriding the template.\n", .{});
        }
    }

    if (inputs.force_pure_content) {
        mod.log.wrn("Forcing pure content template, will not render reasoning or tools separately.", .{});
        // Create the result structure
        var data: mod.params.ChatParams = .{};
        var params_copy = params;
        params_copy.reasoning_format = .none;
        data.prompt = try mod.template.directApplyImpl(a, tmpl, &params_copy, null, null, null);
        data.generation_prompt = try mod.template.generationPromptImpl(a, tmpl, &params, null, null, null);
        data.format = .peg_native;
        data.parser = mod.chat_peg.buildChatPegParser(a, data.generation_prompt, pureContentParser) catch |e| return mod.util.fromPeg(e);
        return data;
    }

    if (try trySpecializedTemplate(a, tmpl, &params)) |result| {
        return result;
    }

    const ap = tmpl.analysis orelse {
        return mod.exception.throw(error.InvalidArgument, "Unable to generate parser for this template. Automatic parser generation failed: {s}", .{tmpl.analysis_error});
    };

    return autoParse(a, tmpl, &params, ap) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return mod.exception.rethrow(error.InvalidArgument, e, "Unable to generate parser for this template. Automatic parser generation failed: ", "");
    };
}

/// `p.literal(data.generation_prompt) << p.content(p.rest())`.
fn pureContentParser(generation_prompt: []const u8, p: *mod.chat_peg.ChatBuilder) peg.Error!peg.ParserId {
    return p.b.shl(try p.b.literal(generation_prompt), try p.content(try p.b.rest()));
}

/// The `try` block of `common_chat_templates_apply_jinja`: the differential
/// auto-parser, the message delimiters it found and the thinking tags.
fn autoParse(a: std.mem.Allocator, tmpl: *const mod.template.Template, params: *const mod.template.GenerationParams, ap: *const mod.autoparser.Autoparser) mod.exception.Error!mod.params.ChatParams {
    mod.log.dbg("{s}: using differential autoparser\n", .{"common_chat_templates_apply_jinja"});
    var auto_params = try mod.autoparser.generateParserAnalyzed(a, tmpl, params, ap);

    var delimiters: mod.msg.MsgDelimiters = .{};
    if (ap.assistant_start.len != 0) {
        try delimiters.add(a, .assistant, ap.assistant_start);
    }
    if (ap.user_start.len != 0) {
        try delimiters.add(a, .user, ap.user_start);
    }

    auto_params.message_delimiters = delimiters;

    auto_params.supports_thinking = ap.reasoning.mode != .NONE;
    if (auto_params.supports_thinking) {
        auto_params.thinking_start_tag = mod.autoparser.helpers.trimWhitespace(ap.reasoning.start);
        const end_tag = mod.autoparser.helpers.trimWhitespace(ap.reasoning.end);
        if (end_tag.len != 0) {
            auto_params.thinking_end_tags = .empty;
            try auto_params.thinking_end_tags.append(a, end_tag);
        }
    }
    const arena = &auto_params.parser.?;
    if (mod.log.debugEnabled()) {
        const dumped = arena.dump(a, arena.root) catch |e| return mod.util.fromPeg(e);
        // `%s` of each `c_str()`: up to its first NUL
        mod.log.dbg("{s}: generated parser:\n{s}\n\nparser generation prompt: {s}\n", .{ "common_chat_templates_apply_jinja", std.mem.sliceTo(dumped, 0), std.mem.sliceTo(auto_params.generation_prompt, 0) });
    }
    return auto_params;
}

/// Ports `common_chat_templates_apply_legacy` (chat.cpp:1750 @1579b0254):
/// the conversation through libllama's built-in template families, and the
/// grammar from the JSON schema.
fn applyLegacy(a: std.mem.Allocator, tmpls: *const Templates, inputs: *const TemplatesInputs) mod.exception.Error!mod.params.ChatParams {
    const api = @import("llama").api;
    const Message = std.meta.Child(@typeInfo(@TypeOf(api.llama.llama_chat_apply_template)).@"fn".param_types[1].?);
    var alloc_size: usize = 0;
    const chat = try a.alloc(Message, inputs.messages.len);
    const contents = try a.alloc([:0]u8, inputs.messages.len);

    for (inputs.messages, 0..) |msg, i| {
        var content: std.ArrayList(u8) = .empty;
        try content.appendSlice(a, msg.content);
        for (msg.content_parts.items) |part| {
            if (!std.mem.eql(u8, part.type, "text") and !std.mem.eql(u8, part.type, "media_marker")) {
                mod.log.wrn("Ignoring non-text content part: {s}\n", .{part.type});
                continue;
            }
            if (content.items.len != 0) {
                try content.appendSlice(a, "\n");
            }
            try content.appendSlice(a, part.text);
        }
        contents[i] = try content.toOwnedSliceSentinel(a, 0);
    }
    for (contents, 0..) |content, i| {
        const msg = inputs.messages[i];
        chat[i] = .{ .role = (try a.dupeSentinel(u8, msg.role, 0)).ptr, .content = content.ptr };
        const msg_size = msg.role.len + content.len;
        alloc_size += msg_size + (msg_size / 4); // == msg_size * 1.25 but avoiding float ops
    }

    var buf = try a.alloc(u8, alloc_size);

    // run the first time to get the total output length
    const src = try a.dupeSentinel(u8, tmpls.template_default.source(), 0);
    var res = api.llama.llama_chat_apply_template(src.ptr, chat.ptr, chat.len, inputs.add_generation_prompt, buf.ptr, @intCast(buf.len));

    // error: chat template is not supported
    if (res < 0) {
        // if the custom "tmpl" is not supported, we throw an error
        // this is a bit redundant (for good), since we're not sure if user validated the custom template with llama_chat_verify_template()
        return mod.exception.throw(error.RuntimeError, "this custom template is not supported, try using --jinja", .{});
    }

    // if it turns out that our buffer is too small, we resize it
    if (@as(usize, @intCast(res)) > buf.len) {
        buf = try a.alloc(u8, @intCast(res));
        res = api.llama.llama_chat_apply_template(src.ptr, chat.ptr, chat.len, inputs.add_generation_prompt, buf.ptr, @intCast(buf.len));
    }

    // for safety, we check the result again
    if (res < 0 or @as(usize, @intCast(res)) > buf.len) {
        return mod.exception.throw(error.RuntimeError, "failed to apply chat template, try using --jinja", .{});
    }

    var params: mod.params.ChatParams = .{};
    params.prompt = try mod.prompt.Prompt.fromText(a, buf[0..@intCast(res)]);
    if (inputs.json_schema.len != 0) {
        const schema = json.parse(a, inputs.json_schema) catch |e| return mod.util.fromJson(e);
        params.grammar = json.schema_to_grammar.jsonSchemaToGrammar(a, &schema, false) catch |e| return mod.util.fromSchema(e);
    } else {
        params.grammar = inputs.grammar;
    }
    return params;
}

/// Ports `common_chat_templates_apply` (chat.cpp:1815 @1579b0254): the
/// conversation rendered, and how to read the reply.
///
/// Parameters:
/// - `a`: an arena; the result and every temporary are its.
/// - `tmpls`: from `init`.
/// - `inputs`: borrowed for the call.
pub fn apply(a: std.mem.Allocator, tmpls: *const Templates, inputs: *const TemplatesInputs) mod.exception.Error!mod.params.ChatParams {
    return if (inputs.use_jinja) applyJinja(a, tmpls, inputs) else applyLegacy(a, tmpls, inputs);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the kwargs map iterates by key, the last of a repeat winning" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const s = try sortedKwargs(arena_state.allocator(), &.{ .{ .key = "b", .value = "1" }, .{ .key = "a", .value = "2" }, .{ .key = "b", .value = "3" } });
    try std.testing.expectEqual(@as(usize, 2), s.len);
    try std.testing.expectEqualStrings("a", s[0].key);
    try std.testing.expectEqualStrings("3", s[1].value);
}
