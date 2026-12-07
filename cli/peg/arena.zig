//! The PEG engine: the parser variants, the arena that holds them, the parse
//! context and its AST, and the executor that runs a parser over input --
//! fully or partially, a stream that may not have ended yet.
//!
//! # Provenance
//!
//! Ports the parser types, `common_peg_ast_arena`, `common_peg_parse_context`,
//! `common_peg_arena` and `parser_executor` from
//! `llama.cpp/common/peg-parser.h` and `llama.cpp/common/peg-parser.cpp`
//! (llama.cpp v1.1.0, `171527522`). Each declaration names what it ports and
//! the line it began at. The builder is `builder.zig`, the GBNF export
//! `gbnf.zig`, the serialization `serialize.zig`.
//!
//! # Ownership
//!
//! An `Arena` owns its parsers and everything they hold, in one arena
//! allocator; the rule map is libc++'s `std::unordered_map` layout
//! (`libcxx.StringMap`), because `to_json` writes the rules in its
//! iteration order and `build_grammar` adds them in it. A `ParseContext`
//! owns a copy of its input, the AST, and the scratch lists results carry;
//! an AST node's `text` is a slice of the context's input, as the C++'s is a
//! `std::string_view` of it.
//!
//! `std::visit` over the variant is a `switch` over `Parser`, whose tags are
//! in the variant's order.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const json = @import("json");

/// Ports `common_peg_parser_id` (peg-parser.h:22 @171527522).
pub const ParserId = usize;
/// Ports `COMMON_PEG_INVALID_PARSER_ID` (peg-parser.h:23 @171527522).
pub const invalid_parser_id: ParserId = std.math.maxInt(usize);
/// Ports `common_peg_ast_id` (peg-parser.h:25 @171527522).
pub const AstId = usize;
/// Ports `COMMON_PEG_INVALID_AST_ID` (peg-parser.h:26 @171527522).
pub const invalid_ast_id: AstId = std.math.maxInt(usize);

/// Ports `common_peg_parse_result_type` (peg-parser.h:70 @171527522).
pub const ResultType = enum(c_int) {
    fail = 0,
    success = 1,
    need_more_input = 2,

    /// Ports `common_peg_parse_result_type_name` (peg-parser.cpp:23 @171527522).
    pub fn name(self: ResultType) []const u8 {
        return switch (self) {
            .fail => "fail",
            .success => "success",
            .need_more_input => "need_more_input",
        };
    }
};

/// Ports `common_peg_parse_flags` (peg-parser.h:165 @171527522), as a bit
/// set.
pub const Flags = struct {
    pub const none: u32 = 0;
    pub const lenient: u32 = 1 << 0;
    pub const debug: u32 = 1 << 1;
    pub const complete: u32 = 1 << 2;
};

/// Ports `RULE_RECURSIVE_LIMIT` (peg-parser.cpp:17 @171527522): the parser
/// runs with a lower limit than `COMMON_RECURSIVE_LIMIT`.
const rule_recursive_limit: c_int = 64;

/// Ports `common_peg_invalid_utf8` (peg-parser.h:79 @171527522): a run of
/// input bytes that does not decode as UTF-8, by its position in the input.
pub const InvalidUtf8 = struct {
    pos: usize,
    len: usize,
};

/// Ports `common_peg_ast_node` (peg-parser.h:84 @171527522).
pub const AstNode = struct {
    id: AstId,
    rule: []const u8,
    tag: []const u8,
    start: usize,
    end: usize,
    /// a slice of the parse context's input
    text: []const u8,
    children: []const AstId,
    is_partial: bool = false,
    /// the invalid UTF-8 inside the node, in ascending order
    invalid_utf8: []const InvalidUtf8 = &.{},

    /// Ports `sanitized_text` (peg-parser.cpp:171 @171527522), a member of
    /// `common_peg_ast_node`: the text with every invalid run replaced by
    /// U+FFFD.
    ///
    /// Parameters:
    /// - `gpa`: allocates the result.
    ///
    /// Return: owned by the caller.
    pub fn sanitizedText(self: *const AstNode, gpa: std.mem.Allocator) std.mem.Allocator.Error![]u8 {
        if (self.invalid_utf8.len == 0) return gpa.dupe(u8, self.text);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.ensureTotalCapacity(gpa, self.text.len + 2 * self.invalid_utf8.len);
        var seg_start = self.start;
        for (self.invalid_utf8) |invalid| {
            try out.appendSlice(gpa, self.text[seg_start - self.start ..][0 .. invalid.pos - seg_start]);
            try out.appendSlice(gpa, "\xEF\xBF\xBD");
            seg_start = invalid.pos + invalid.len;
        }
        try out.appendSlice(gpa, self.text[seg_start - self.start ..][0 .. self.end - seg_start]);
        return out.toOwnedSlice(gpa);
    }
};

/// Ports `common_peg_ast_arena` (peg-parser.h:106 @171527522): the nodes a
/// parse produced, by id.
pub const AstArena = struct {
    gpa: std.mem.Allocator,
    nodes: std.ArrayList(AstNode) = .empty,
    /// the nodes' names and child lists
    mem: std.heap.ArenaAllocator,

    /// Return: an empty arena; `deinit` frees it.
    pub fn init(gpa: std.mem.Allocator) AstArena {
        return .{ .gpa = gpa, .mem = .init(gpa) };
    }

    /// Frees every node.
    pub fn deinit(self: *AstArena) void {
        self.nodes.deinit(self.gpa);
        self.mem.deinit();
    }

    /// Ports `add_node` (peg-parser.h:109 @171527522), a member of
    /// `common_peg_ast_arena`. The names, the child list and the invalid
    /// runs are copied.
    ///
    /// Return: the new node's id.
    pub fn addNode(
        self: *AstArena,
        rule: []const u8,
        tag: []const u8,
        start: usize,
        end: usize,
        text: []const u8,
        children: []const AstId,
        is_partial: bool,
        invalid_utf8: []const InvalidUtf8,
    ) mod.errors.Error!AstId {
        const a = self.mem.allocator();
        const id = self.nodes.items.len;
        try self.nodes.append(self.gpa, .{
            .id = id,
            .rule = try a.dupe(u8, rule),
            .tag = try a.dupe(u8, tag),
            .start = start,
            .end = end,
            .text = text,
            .children = try a.dupe(AstId, children),
            .is_partial = is_partial,
            .invalid_utf8 = try a.dupe(InvalidUtf8, invalid_utf8),
        });
        return id;
    }

    /// Ports `get` (peg-parser.h:124 @171527522), a member of
    /// `common_peg_ast_arena`: `nodes_.at(id)`.
    ///
    /// Return: borrowed until the next `addNode` or `clear`; `OutOfRange`
    /// past the end.
    pub fn get(self: *const AstArena, id: AstId) mod.errors.Error!*const AstNode {
        if (id >= self.nodes.items.len) return mod.errors.outOfRange();
        return &self.nodes.items[id];
    }

    /// Ports `find_by_tag` (peg-parser.cpp:139 @171527522): the first
    /// descendant with `tag`, depth first, `max_depth` levels down.
    ///
    /// Return: its id, or `invalid_ast_id`.
    pub fn findByTag(self: *const AstArena, parent: *const AstNode, tag: []const u8, max_depth: c_int) mod.errors.Error!AstId {
        for (parent.children) |child_id| {
            const child = try self.get(child_id);
            if (std.mem.eql(u8, child.tag, tag)) return child_id;
            if (max_depth > 1) {
                const r = try self.findByTag(child, tag, max_depth - 1);
                if (r != invalid_ast_id) return r;
            }
        }
        return invalid_ast_id;
    }

    /// Ports `find_by_rule` (peg-parser.cpp:155 @171527522): as `findByTag`,
    /// matching the rule name.
    ///
    /// Return: its id, or `invalid_ast_id`.
    pub fn findByRule(self: *const AstArena, parent: *const AstNode, rule: []const u8, max_depth: c_int) mod.errors.Error!AstId {
        for (parent.children) |child_id| {
            const child = try self.get(child_id);
            if (std.mem.eql(u8, child.rule, rule)) return child_id;
            if (max_depth > 1) {
                const r = try self.findByRule(child, rule, max_depth - 1);
                if (r != invalid_ast_id) return r;
            }
        }
        return invalid_ast_id;
    }

    /// Ports `visit` (peg-parser.cpp:190 @171527522), the overload taking an
    /// id: the node, then its children, depth first, and no recursion: the
    /// AST is several nodes deep per level of the input.
    ///
    /// Parameters:
    /// - `id`: where to start; `invalid_ast_id` visits nothing.
    /// - `ctx`, `f`: the visitor, called with each node.
    pub fn visit(self: *const AstArena, id: AstId, ctx: anytype, comptime f: fn (@TypeOf(ctx), *const AstNode) mod.errors.Error!void) mod.errors.Error!void {
        const a = std.heap.smp_allocator;
        var stack: std.ArrayList(AstId) = .empty;
        defer stack.deinit(a);
        try stack.append(a, id);
        while (stack.pop()) |cur| {
            if (cur == invalid_ast_id) continue;
            const node = try self.get(cur);
            try f(ctx, node);
            var i = node.children.len;
            while (i > 0) {
                i -= 1;
                try stack.append(a, node.children[i]);
            }
        }
    }

    /// Ports `visit` (peg-parser.cpp:205 @171527522), the overload taking a
    /// result: every node it carries.
    pub fn visitResult(self: *const AstArena, result: *const ParseResult, ctx: anytype, comptime f: fn (@TypeOf(ctx), *const AstNode) mod.errors.Error!void) mod.errors.Error!void {
        for (result.nodes) |node| try self.visit(node, ctx, f);
    }

    /// Ports `size` (peg-parser.h:129 @171527522).
    pub fn size(self: *const AstArena) usize {
        return self.nodes.items.len;
    }

    /// Ports `clear` (peg-parser.h:131 @171527522).
    pub fn clear(self: *AstArena) void {
        self.nodes.clearRetainingCapacity();
        _ = self.mem.reset(.retain_capacity);
    }

    /// Ports `dump` (peg-parser.cpp:1043 @171527522): every node and, under
    /// it, its children, indented -- so a node appears once for itself and
    /// once more under each ancestor.
    ///
    /// Return: owned by the caller.
    pub fn dump(self: *const AstArena, gpa: std.mem.Allocator) mod.errors.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (self.nodes.items) |*node| try self.bfsNode(gpa, &out, node, 0);
        return out.toOwnedSlice(gpa);
    }

    /// Ports `bfs_node` (peg-parser.cpp:1026 @171527522).
    fn bfsNode(self: *const AstArena, gpa: std.mem.Allocator, out: *std.ArrayList(u8), node: *const AstNode, indent: c_int) mod.errors.Error!void {
        var i: c_int = 0;
        while (i < indent) : (i += 1) try out.appendSlice(gpa, "  ");
        try out.print(gpa, "NODE {d}", .{node.id});
        if (node.rule.len > 0) try out.print(gpa, " (rule {s})", .{node.rule});
        if (node.tag.len > 0) try out.print(gpa, " (tag {s})", .{node.tag});
        try out.print(gpa, " ['{s}']\n", .{node.text});
        for (node.children) |child| try self.bfsNode(gpa, out, try self.get(child), indent + 1);
    }
};

/// Ports `common_peg_parse_result` (peg-parser.h:139 @171527522).
pub const ParseResult = struct {
    type: ResultType = .fail,
    start: usize = 0,
    end: usize = 0,
    /// borrowed from the parse context's scratch space
    nodes: []const AstId = &.{},
    /// the invalid UTF-8 this result consumed, carried up to the enclosing
    /// AST nodes; borrowed from the parse context's scratch space
    invalid_utf8: []const InvalidUtf8 = &.{},

    fn at(t: ResultType, start: usize) ParseResult {
        return .{ .type = t, .start = start, .end = start };
    }

    fn span(t: ResultType, start: usize, end: usize) ParseResult {
        return .{ .type = t, .start = start, .end = end };
    }

    pub fn fail(self: ParseResult) bool {
        return self.type == .fail;
    }

    pub fn needMoreInput(self: ParseResult) bool {
        return self.type == .need_more_input;
    }

    pub fn success(self: ParseResult) bool {
        return self.type == .success;
    }
};

/// Ports `common_peg_token` (peg-parser.h:192 @171527522).
pub const Token = struct {
    text: []const u8,
    attr: c_int,
};

/// Ports `common_peg_tokens` (peg-parser.h:197 @171527522): the control
/// and user-defined tokens of a vocabulary, by id and by text, which
/// `Builder.token` matches as single tokens. Copied by value in the C++;
/// here it never changes once built, so one owner (the chat templates)
/// holds it and builders and arenas borrow it.
pub const Tokens = struct {
    gpa: std.mem.Allocator,
    tokens: std.AutoHashMapUnmanaged(i32, Token) = .empty,
    ids: std.StringHashMapUnmanaged(i32) = .empty,
    mem: std.heap.ArenaAllocator,

    /// An empty table, as `common_peg_tokens()` is.
    ///
    /// Return: the table, freed with `destroy`.
    pub fn initEmpty(gpa: std.mem.Allocator) mod.errors.Error!*Tokens {
        const self = try gpa.create(Tokens);
        self.* = .{ .gpa = gpa, .mem = .init(gpa) };
        return self;
    }

    /// Ports `common_peg_tokens` (peg-parser.cpp:211 @171527522), the
    /// constructor taking a vocabulary: every token whose attributes have
    /// `LLAMA_TOKEN_ATTR_CONTROL` or `LLAMA_TOKEN_ATTR_USER_DEFINED`. The
    /// first id of a text wins, as `emplace` keeps the first.
    ///
    /// Parameters:
    /// - `gpa`: owns the table.
    /// - `vocab`: the model's vocabulary, borrowed for the call.
    ///
    /// Return: the table, freed with `destroy`.
    pub fn fromVocab(gpa: std.mem.Allocator, vocab: ?*const @import("llama").impl.llama_c.struct_llama_vocab) mod.errors.Error!*Tokens {
        const api = @import("llama").api;
        const c = @import("llama").impl.llama_c;
        const self = try initEmpty(gpa);
        errdefer self.destroy();
        const a = self.mem.allocator();
        const n_tokens = api.vocab.llama_vocab_n_tokens(vocab);
        var id: i32 = 0;
        while (id < n_tokens) : (id += 1) {
            const attr: c_int = @intCast(api.vocab.llama_vocab_get_attr(vocab, id));
            if (attr & (@as(c_int, c.LLAMA_TOKEN_ATTR_CONTROL) | @as(c_int, c.LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0) {
                const text = try a.dupe(u8, std.mem.span(@as([*:0]const u8, @ptrCast(api.vocab.llama_vocab_get_text(vocab, id)))));
                const by_text = try self.ids.getOrPut(gpa, text);
                if (!by_text.found_existing) by_text.value_ptr.* = id;
                const by_id = try self.tokens.getOrPut(gpa, id);
                if (!by_id.found_existing) by_id.value_ptr.* = .{ .text = text, .attr = attr };
            }
        }
        return self;
    }

    /// Adds `text` as token `id` unless either is known: what a test's
    /// hand-built table holds.
    pub fn put(self: *Tokens, text: []const u8, id: i32, attr: c_int) mod.errors.Error!void {
        const t = try self.mem.allocator().dupe(u8, text);
        const by_text = try self.ids.getOrPut(self.gpa, t);
        if (!by_text.found_existing) by_text.value_ptr.* = id;
        const by_id = try self.tokens.getOrPut(self.gpa, id);
        if (!by_id.found_existing) by_id.value_ptr.* = .{ .text = t, .attr = attr };
    }

    /// Frees the table.
    pub fn destroy(self: *Tokens) void {
        self.tokens.deinit(self.gpa);
        self.ids.deinit(self.gpa);
        self.mem.deinit();
        self.gpa.destroy(self);
    }

    /// Ports `token_id` (peg-parser.cpp:223 @171527522).
    ///
    /// Return: the id of the special token `text`, or -1
    /// (`LLAMA_TOKEN_NULL`) when it is not one.
    pub fn tokenId(self: ?*const Tokens, text: []const u8) i32 {
        const t = self orelse return -1;
        return t.ids.get(text) orelse -1;
    }
};

/// Ports `common_peg_parse_context` (peg-parser.h:208 @171527522).
pub const ParseContext = struct {
    gpa: std.mem.Allocator,
    input: []u8, // [h,   e,  l,  l,  o,  _,  w,  o,  r,  l,  d]
    /// One entry per input byte: the token that begins there, -1
    /// (`LLAMA_TOKEN_NULL`) inside a token's text; empty when the input
    /// came without tokens. The token parsers and the `until` matcher read
    /// it.
    tokens: []i32 = &.{}, // [id, -1, -1, -1, -1, id, -1, -1, -1, -1, -1]
    flags: u32,
    ast: AstArena,
    parse_depth: c_int = 0,
    rule_depth: []c_int = &.{}, // index: rule child id
    /// the node lists results carry
    scratch: std.heap.ArenaAllocator,

    /// Ports `common_peg_parse_context` (peg-parser.h:220 @171527522), the
    /// constructor taking input, which it copies.
    ///
    /// Return: the context; `deinit` frees it.
    pub fn init(gpa: std.mem.Allocator, input: []const u8, flags: u32) mod.errors.Error!ParseContext {
        return .{
            .gpa = gpa,
            .input = try gpa.dupe(u8, input),
            .flags = flags,
            .ast = .init(gpa),
            .scratch = .init(gpa),
        };
    }

    /// Ports `common_peg_parse_context` (peg-parser.h:223 @171527522), the
    /// constructor taking input and its tokens, both copied: `tokens` is
    /// empty or one per input byte, a `GGML_ASSERT` kept in every build
    /// mode.
    ///
    /// Return: the context; `deinit` frees it.
    pub fn initTokens(gpa: std.mem.Allocator, input: []const u8, tokens: []const i32, flags: u32) mod.errors.Error!ParseContext {
        @import("llama").impl.assert(tokens.len == 0 or tokens.len == input.len, "common/peg-parser.h", 225, "this->tokens.empty() || this->tokens.size() == this->input.size()");
        var self = try init(gpa, input, flags);
        errdefer self.deinit();
        self.tokens = try gpa.dupe(i32, tokens);
        return self;
    }

    /// Frees the input copy, the AST and the scratch space.
    pub fn deinit(self: *ParseContext) void {
        self.gpa.free(self.rule_depth);
        self.gpa.free(self.tokens);
        self.gpa.free(self.input);
        self.ast.deinit();
        self.scratch.deinit();
    }

    pub fn isLenient(self: *const ParseContext) bool {
        return self.flags & Flags.lenient != 0;
    }

    pub fn isDebug(self: *const ParseContext) bool {
        return self.flags & Flags.debug != 0;
    }

    pub fn isComplete(self: *const ParseContext) bool {
        return self.flags & Flags.complete != 0;
    }
};

/// Ports `char_range` (peg-parser.h:283 @171527522), a member of
/// `common_peg_chars_parser`.
pub const CharRange = struct {
    start: u32,
    end: u32,

    pub fn contains(self: CharRange, cp: u32) bool {
        return cp >= self.start and cp <= self.end;
    }
};

/// A schema document several parsers -- and arenas -- may share, as the
/// C++ shares a `common_chat_schema_document_ptr`.
pub const SharedDoc = struct {
    gpa: std.mem.Allocator,
    doc: json.schema.Document,
    refs: usize = 1,

    /// Parses `value` into a document of its own, held once.
    ///
    /// Return: the document, released with `release`.
    pub fn fromJson(gpa: std.mem.Allocator, value: *const json.Value) mod.errors.Error!*SharedDoc {
        const doc = json.schema.fromJsonSchema(gpa, value) catch |e| return mod.errors.fromSchema(e);
        const self = try gpa.create(SharedDoc);
        self.* = .{ .gpa = gpa, .doc = doc };
        return self;
    }

    pub fn retain(self: *SharedDoc) *SharedDoc {
        self.refs += 1;
        return self;
    }

    pub fn release(self: *SharedDoc) void {
        self.refs -= 1;
        if (self.refs > 0) return;
        self.doc.deinit();
        self.gpa.destroy(self);
    }
};

/// Ports `common_peg_until_branch` (peg-parser.h:301 @171527522): a
/// delimiter an until parser stops at, and the parser that follows it when
/// the delimiter is consumed.
pub const UntilBranch = struct {
    delimiter: ParserId,
    rest: ParserId = invalid_parser_id,
};

/// Ports `common_peg_parser_variant` (peg-parser.h:352 @171527522), each
/// arm one of the variant's structs, in its order.
pub const Parser = union(enum) {
    /// `common_peg_epsilon_parser`
    epsilon,
    /// `common_peg_start_parser`
    start,
    /// `common_peg_end_parser`
    end,
    /// `common_peg_literal_parser`
    literal: []const u8,
    /// `common_peg_token_parser`
    token: struct { token: i32, piece: []const u8 },
    /// `common_peg_token_not_parser`: one token that is none of these
    token_not: []const i32,
    /// `common_peg_sequence_parser`
    sequence: []ParserId,
    /// `common_peg_choice_parser`
    choice: []ParserId,
    /// `common_peg_repetition_parser`; a max of -1 is unbounded
    repetition: struct { child: ParserId, min_count: c_int, max_count: c_int },
    /// `common_peg_and_parser`
    and_: ParserId,
    /// `common_peg_not_parser`
    not_: ParserId,
    /// `common_peg_any_parser`
    any,
    /// `common_peg_space_parser`
    space,
    /// `common_peg_chars_parser`
    chars: Chars,
    /// `common_peg_string_parser`
    string: u8,
    /// `common_peg_until_parser`
    until: Until,
    /// `common_peg_schema_parser`
    schema: Schema,
    /// `common_peg_rule_parser`
    rule: Rule,
    /// `common_peg_ref_parser`
    ref: []const u8,
    /// `common_peg_atomic_parser`
    atomic: ParserId,
    /// `common_peg_tag_parser`
    tag: struct { child: ParserId, tag: []const u8 },
    /// `common_peg_gbnf_parser`
    gbnf: struct { child: ParserId, grammar: []const u8 },

    /// Ports `common_peg_until_parser` (peg-parser.h:306 @171527522). The
    /// matcher is owned by the arena's allocator, freed with the arena.
    pub const Until = struct {
        branches: []UntilBranch,
        /// consume the first delimiter and parse the rest of its branch
        include: bool = false,
        /// with include, the input may end before any delimiter
        optional: bool = false,
        /// with include, parsed up to the delimiter
        content: ParserId = invalid_parser_id,
        /// each pattern valued by its branch
        matcher: *json.trie.Trie,
    };

    /// Ports `common_peg_rule_parser` (peg-parser.h:324 @171527522).
    pub const Rule = struct {
        name: []const u8,
        child: ParserId,
        trigger: bool,
        /// set when the rule has a start and rest, the lazy grammar scans
        /// for the start
        start: ParserId = invalid_parser_id,
        rest: ParserId = invalid_parser_id,
    };

    /// Ports `common_peg_chars_parser` (peg-parser.h:282 @171527522).
    pub const Chars = struct {
        pattern: []const u8,
        ranges: []const CharRange,
        negated: bool,
        min_count: c_int,
        max_count: c_int,
    };

    /// Ports `common_peg_schema_parser` (peg-parser.h:314 @171527522). A
    /// deserialized one has neither document nor node.
    pub const Schema = struct {
        child: ParserId,
        name: []const u8,
        doc: ?*SharedDoc = null,
        node: ?*const json.schema.Node = null,
        raw: bool,
    };

    /// The single child of the arms that have one.
    pub fn childPtr(self: *Parser) ?*ParserId {
        return switch (self.*) {
            .repetition => |*p| &p.child,
            .and_, .not_, .atomic => |*c| c,
            .tag => |*p| &p.child,
            .gbnf => |*p| &p.child,
            .rule => |*p| &p.child,
            .schema => |*p| &p.child,
            else => null,
        };
    }
};

/// Ports `common_peg_arena` (peg-parser.h:377 @171527522): the parsers, the
/// named rules, the root and the special tokens.
pub const Arena = struct {
    gpa: std.mem.Allocator,
    parsers: std.ArrayList(Parser) = .empty,
    rules: stdlib.libcxx.StringMap(ParserId),
    root: ParserId = invalid_parser_id,
    /// `tokens_`, borrowed: the table outlives the arena; null is an empty
    /// table
    tokens_: ?*const Tokens = null,
    /// every string and list the parsers hold
    mem: std.heap.ArenaAllocator,

    /// Return: an empty arena; `deinit` frees it.
    pub fn init(gpa: std.mem.Allocator) mod.errors.Error!Arena {
        return .{ .gpa = gpa, .rules = try .init(gpa), .mem = .init(gpa) };
    }

    /// Frees every parser and releases the schema documents they hold.
    pub fn deinit(self: *Arena) void {
        for (self.parsers.items) |p| switch (p) {
            .schema => |s| if (s.doc) |d| d.release(),
            .until => |u| {
                u.matcher.deinit();
                self.gpa.destroy(u.matcher);
            },
            else => {},
        };
        self.parsers.deinit(self.gpa);
        self.rules.deinit();
        self.mem.deinit();
    }

    /// The C++ copy of a `common_peg_arena`: every parser's payload copied
    /// into a new arena, the schema documents shared, the rules inserted in
    /// the source's iteration order. libc++'s copy of an `unordered_map`
    /// rehashes to the source's bucket count first, which this does not;
    /// the order only matters to a grammar built from the copy, and nothing
    /// builds one from a copy.
    ///
    /// Return: owned by `gpa`; `deinit` frees it.
    pub fn clone(self: *const Arena, gpa: std.mem.Allocator) mod.errors.Error!Arena {
        var out = try Arena.init(gpa);
        errdefer out.deinit();
        const a = out.alloc();
        try out.parsers.ensureTotalCapacity(gpa, self.parsers.items.len);
        for (self.parsers.items) |p| {
            const q: Parser = switch (p) {
                .epsilon, .start, .end, .any, .space, .string, .repetition, .and_, .not_, .atomic => p,
                .literal => |l| .{ .literal = try a.dupe(u8, l) },
                .token => |t| .{ .token = .{ .token = t.token, .piece = try a.dupe(u8, t.piece) } },
                .token_not => |t| .{ .token_not = try a.dupe(i32, t) },
                .sequence => |c| .{ .sequence = try a.dupe(ParserId, c) },
                .choice => |c| .{ .choice = try a.dupe(ParserId, c) },
                .chars => |c| .{ .chars = .{
                    .pattern = try a.dupe(u8, c.pattern),
                    .ranges = try a.dupe(CharRange, c.ranges),
                    .negated = c.negated,
                    .min_count = c.min_count,
                    .max_count = c.max_count,
                } },
                .until => |u| blk: {
                    const m = try gpa.create(json.trie.Trie);
                    errdefer gpa.destroy(m);
                    m.* = try u.matcher.clone(gpa);
                    break :blk .{ .until = .{
                        .branches = try a.dupe(UntilBranch, u.branches),
                        .include = u.include,
                        .optional = u.optional,
                        .content = u.content,
                        .matcher = m,
                    } };
                },
                .schema => |sc| .{ .schema = .{
                    .child = sc.child,
                    .name = try a.dupe(u8, sc.name),
                    .doc = if (sc.doc) |d| d.retain() else null,
                    .node = sc.node,
                    .raw = sc.raw,
                } },
                .rule => |r| .{ .rule = .{ .name = try a.dupe(u8, r.name), .child = r.child, .trigger = r.trigger, .start = r.start, .rest = r.rest } },
                .ref => |r| .{ .ref = try a.dupe(u8, r) },
                .tag => |t| .{ .tag = .{ .child = t.child, .tag = try a.dupe(u8, t.tag) } },
                .gbnf => |g| .{ .gbnf = .{ .child = g.child, .grammar = try a.dupe(u8, g.grammar) } },
            };
            out.parsers.appendAssumeCapacity(q);
        }
        var it = self.rules.iterator();
        while (it.next()) |e| try out.addRule(e.key, e.value.*);
        out.root = self.root;
        out.tokens_ = self.tokens_;
        return out;
    }

    /// Ports `tokens` (peg-parser.h:396 @171527522).
    ///
    /// Return: borrowed for the arena's life; null is an empty table.
    pub fn tokens(self: *const Arena) ?*const Tokens {
        return self.tokens_;
    }

    /// The allocator parser payloads live in; never stored, since an arena
    /// moves.
    pub fn alloc(self: *Arena) std.mem.Allocator {
        return self.mem.allocator();
    }

    /// Ports `get` (peg-parser.h:384 @171527522), a member of
    /// `common_peg_arena`: `parsers_.at(id)`.
    ///
    /// Return: borrowed until the next `addParser`; `OutOfRange` past the
    /// end.
    pub fn get(self: *const Arena, id: ParserId) mod.errors.Error!*Parser {
        if (id >= self.parsers.items.len) return mod.errors.outOfRange();
        return &self.parsers.items[id];
    }

    /// Ports `size` (peg-parser.h:387 @171527522), a member of `common_peg_arena`.
    pub fn size(self: *const Arena) usize {
        return self.parsers.items.len;
    }

    /// Ports `empty` (peg-parser.h:388 @171527522), a member of `common_peg_arena`.
    pub fn empty(self: *const Arena) bool {
        return self.parsers.items.len == 0;
    }

    /// Ports `add_parser` (peg-parser.cpp:296 @171527522).
    ///
    /// Return: the new parser's id.
    pub fn addParser(self: *Arena, parser: Parser) mod.errors.Error!ParserId {
        const id = self.parsers.items.len;
        try self.parsers.append(self.gpa, parser);
        return id;
    }

    /// Ports `add_rule` (peg-parser.cpp:302 @171527522): `rules_[name] = id`.
    pub fn addRule(self: *Arena, name: []const u8, id: ParserId) mod.errors.Error!void {
        const slot = try self.rules.getOrPut(name, id);
        slot.value.* = id;
    }

    /// Ports `get_rule` (peg-parser.cpp:306 @171527522).
    ///
    /// Return: the rule's parser id; `RuntimeError` when there is none.
    pub fn getRule(self: *const Arena, name: []const u8) mod.errors.Error!ParserId {
        if (self.rules.get(name)) |id| return id.*;
        return mod.errors.raise(error.RuntimeError, &.{ "Rule not found: ", name });
    }

    /// Ports `has_rule` (peg-parser.h:391 @171527522).
    pub fn hasRule(self: *const Arena, name: []const u8) bool {
        return self.rules.get(name) != null;
    }

    /// Ports `parse` (peg-parser.cpp:1000 @171527522), the overload taking
    /// the root.
    ///
    /// Return: the result; its node list is borrowed from `ctx`.
    pub fn parse(self: *const Arena, ctx: *ParseContext, start: usize) mod.errors.Error!ParseResult {
        if (self.root == invalid_parser_id) return mod.errors.raise(error.RuntimeError, &.{"No root parser set"});

        // Initialize rule depth for all parsers
        ctx.gpa.free(ctx.rule_depth);
        ctx.rule_depth = &.{};
        ctx.rule_depth = try ctx.gpa.alloc(c_int, self.parsers.items.len);
        @memset(ctx.rule_depth, 0);

        return self.parseAt(self.root, ctx, start);
    }

    /// Ports `parse` (peg-parser.cpp:1011 @171527522), the overload taking
    /// an id.
    pub fn parseAt(self: *const Arena, id: ParserId, ctx: *ParseContext, start: usize) mod.errors.Error!ParseResult {
        const parser = try self.get(id);
        var exec: Executor = .{ .arena = self, .ctx = ctx, .start_pos = start };
        return exec.run(parser.*);
    }

    /// Ports `resolve_ref` (peg-parser.cpp:1018 @171527522).
    fn resolveRef(self: *Arena, id: ParserId) mod.errors.Error!ParserId {
        const parser = try self.get(id);
        return switch (parser.*) {
            .ref => |name| self.getRule(name),
            else => id,
        };
    }

    /// Ports `resolve_refs` (peg-parser.cpp:1051 @171527522): every child
    /// that is a reference becomes the rule it names, and so does the root.
    pub fn resolveRefs(self: *Arena) mod.errors.Error!void {
        for (0..self.parsers.items.len) |i| {
            switch (self.parsers.items[i]) {
                .sequence, .choice => |children| for (children) |*c| {
                    c.* = try self.resolveRef(c.*);
                },
                .until => |*u| {
                    if (u.content != invalid_parser_id) u.content = try self.resolveRef(u.content);
                    for (u.branches) |*branch| {
                        branch.delimiter = try self.resolveRef(branch.delimiter);
                        if (branch.rest != invalid_parser_id) branch.rest = try self.resolveRef(branch.rest);
                    }
                },
                .rule => |*r| {
                    r.child = try self.resolveRef(r.child);
                    if (r.start != invalid_parser_id) {
                        r.start = try self.resolveRef(r.start);
                        r.rest = try self.resolveRef(r.rest);
                    }
                },
                else => if (self.parsers.items[i].childPtr()) |c| {
                    c.* = try self.resolveRef(c.*);
                },
            }
        }
        if (self.root != invalid_parser_id) self.root = try self.resolveRef(self.root);
    }

    /// Ports `dump` (peg-parser.cpp:1114 @171527522): a parser as text, a
    /// parser met twice on the way down printed as `[cycle]`.
    ///
    /// Return: owned by the caller.
    pub fn dump(self: *const Arena, gpa: std.mem.Allocator, id: ParserId) mod.errors.Error![]u8 {
        var visited: std.AutoHashMapUnmanaged(ParserId, void) = .empty;
        defer visited.deinit(gpa);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try self.dumpImpl(gpa, &out, id, &visited);
        return out.toOwnedSlice(gpa);
    }

    /// Ports `dump_impl` (peg-parser.cpp:1119 @171527522).
    fn dumpImpl(self: *const Arena, gpa: std.mem.Allocator, out: *std.ArrayList(u8), id: ParserId, visited: *std.AutoHashMapUnmanaged(ParserId, void)) mod.errors.Error!void {
        if (visited.contains(id)) return out.appendSlice(gpa, "[cycle]");
        try visited.put(gpa, id, {});
        const parser = try self.get(id);
        switch (parser.*) {
            .epsilon => try out.appendSlice(gpa, "Epsilon"),
            .start => try out.appendSlice(gpa, "Start"),
            .end => try out.appendSlice(gpa, "End"),
            .literal => |l| try out.print(gpa, "Literal({s})", .{l}),
            .token => |t| try out.print(gpa, "Token({s}, {d})", .{ t.piece, t.token }),
            .token_not => |toks| {
                try out.appendSlice(gpa, "TokenNot(");
                for (toks, 0..) |t, i| {
                    if (i > 0) try out.appendSlice(gpa, ", ");
                    try out.print(gpa, "{d}", .{t});
                }
                try out.appendSlice(gpa, ")");
            },
            .sequence, .choice => |children| {
                try out.appendSlice(gpa, if (parser.* == .sequence) "Sequence(" else "Choice(");
                for (children, 0..) |c, i| {
                    if (i > 0) try out.appendSlice(gpa, ", ");
                    try self.dumpImpl(gpa, out, c, visited);
                }
                try out.appendSlice(gpa, ")");
            },
            .repetition => |p| {
                try out.appendSlice(gpa, "Repetition(");
                try self.dumpImpl(gpa, out, p.child, visited);
                if (p.max_count == -1) {
                    try out.print(gpa, ", {d}, unbounded)", .{p.min_count});
                } else {
                    try out.print(gpa, ", {d}, {d})", .{ p.min_count, p.max_count });
                }
            },
            .and_ => |c| try self.dumpWrapped(gpa, out, "And(", c, visited),
            .not_ => |c| try self.dumpWrapped(gpa, out, "Not(", c, visited),
            .atomic => |c| try self.dumpWrapped(gpa, out, "Atomic(", c, visited),
            .gbnf => |p| {
                try out.print(gpa, "Gbnf({s}, ", .{p.grammar});
                try self.dumpImpl(gpa, out, p.child, visited);
                try out.appendSlice(gpa, ")");
            },
            .any => try out.appendSlice(gpa, "Any"),
            .space => try out.appendSlice(gpa, "Space"),
            .chars => |p| {
                if (p.max_count == -1) {
                    try out.print(gpa, "CharRepeat({s}, {d}, unbounded)", .{ p.pattern, p.min_count });
                } else {
                    try out.print(gpa, "CharRepeat({s}, {d}, {d})", .{ p.pattern, p.min_count, p.max_count });
                }
            },
            .string => |d| try out.print(gpa, "String({c})", .{d}),
            .until => |p| {
                // the branches are dumped first, as the C++ builds them
                // before the content
                var branches: std.ArrayList(u8) = .empty;
                defer branches.deinit(gpa);
                for (p.branches, 0..) |branch, i| {
                    if (i > 0) try branches.appendSlice(gpa, " | ");
                    try self.dumpImpl(gpa, &branches, branch.delimiter, visited);
                    if (branch.rest != invalid_parser_id) {
                        try branches.append(gpa, ' ');
                        try self.dumpImpl(gpa, &branches, branch.rest, visited);
                    }
                }
                try out.appendSlice(gpa, "Until(");
                if (p.include) {
                    try self.dumpImpl(gpa, out, p.content, visited);
                    try out.print(gpa, ", {s}{s})", .{ branches.items, if (p.optional) ", optional" else "" });
                } else {
                    try out.print(gpa, "{s})", .{branches.items});
                }
            },
            .schema => |p| {
                try out.appendSlice(gpa, "Schema(");
                try self.dumpImpl(gpa, out, p.child, visited);
                try out.print(gpa, ", {s})", .{if (p.node) |n| json.schema.kindName(n.kind()) else "null"});
            },
            .rule => |p| {
                try out.print(gpa, "Rule({s}, ", .{p.name});
                try self.dumpImpl(gpa, out, p.child, visited);
                try out.appendSlice(gpa, ")");
            },
            .ref => |name| try out.print(gpa, "Ref({s})", .{name}),
            .tag => |p| {
                try out.print(gpa, "Tag({s}, ", .{p.tag});
                try self.dumpImpl(gpa, out, p.child, visited);
                try out.appendSlice(gpa, ")");
            },
        }
    }

    fn dumpWrapped(self: *const Arena, gpa: std.mem.Allocator, out: *std.ArrayList(u8), open: []const u8, child: ParserId, visited: *std.AutoHashMapUnmanaged(ParserId, void)) mod.errors.Error!void {
        try out.appendSlice(gpa, open);
        try self.dumpImpl(gpa, out, child, visited);
        try out.appendSlice(gpa, ")");
    }
};

/// A `std::set<size_t>` of trie nodes: ascending, no duplicates.
pub const NodeSet = std.ArrayList(usize);

fn nodeSetInsert(a: std.mem.Allocator, set: *NodeSet, node: usize) mod.errors.Error!void {
    var at: usize = 0;
    while (at < set.items.len and set.items[at] < node) at += 1;
    if (at < set.items.len and set.items[at] == node) return;
    try set.insert(a, at, node);
}

/// Ports `insert_delimiter` (peg-parser.cpp:230 @171527522): every
/// delimiter parser `id` matches inserted into `trie`, starting from each
/// node of `from`. A choice adds the delimiters of each branch; a sequence
/// joins every combination of its children; tags and atomics are seen
/// through. Anything else throws `invalid_argument`.
///
/// Parameters:
/// - `a`: allocates the sets; a scratch arena.
/// - `trie`: grown in place.
/// - `arena`: holds the parsers.
/// - `id`: the delimiter parser.
/// - `from`: the nodes to start from, borrowed.
///
/// Return: the end nodes, allocated with `a`.
pub fn insertDelimiter(a: std.mem.Allocator, trie: *json.trie.Trie, arena: *const Arena, id: ParserId, from: []const usize) mod.errors.Error!NodeSet {
    const parser = try arena.get(id);
    switch (parser.*) {
        .tag => |t| return insertDelimiter(a, trie, arena, t.child, from),
        .atomic => |c| return insertDelimiter(a, trie, arena, c, from),
        .literal => |lit| {
            var ends: NodeSet = .empty;
            for (from) |start_node| {
                var node = start_node;
                var pos: usize = 0;
                while (pos < lit.len) {
                    const r = json.trie.parseUtf8Codepoint(lit, pos);
                    if (r.status != .success) break;
                    node = try trie.extend(node, .codepoint(r.codepoint));
                    pos += r.bytes_consumed;
                }
                try nodeSetInsert(a, &ends, node);
            }
            return ends;
        },
        .token => |t| {
            var ends: NodeSet = .empty;
            for (from) |node| try nodeSetInsert(a, &ends, try trie.extend(node, .token(t.token)));
            return ends;
        },
        .choice => |children| {
            var ends: NodeSet = .empty;
            for (children) |child| {
                const sub = try insertDelimiter(a, trie, arena, child, from);
                for (sub.items) |n| try nodeSetInsert(a, &ends, n);
            }
            return ends;
        },
        .sequence => |children| {
            var cur: NodeSet = .empty;
            try cur.appendSlice(a, from);
            for (children) |child| cur = try insertDelimiter(a, trie, arena, child, cur.items);
            return cur;
        },
        else => return mod.errors.raise(error.InvalidArgument, &.{"a delimiter may only be a sequence of literals, tokens, and choices of them, possibly wrapped in tags and atomics"}),
    }
}

/// `string_join` (common.cpp), appended.
pub fn joinTo(gpa: std.mem.Allocator, out: *std.ArrayList(u8), parts: []const []const u8, sep: []const u8) mod.errors.Error!void {
    for (parts, 0..) |p, i| {
        if (i > 0) try out.appendSlice(gpa, sep);
        try out.appendSlice(gpa, p);
    }
}

/// `std::isspace` in the `"C"` locale.
pub fn isCSpace(c: u8) bool {
    return c == ' ' or (c >= '\t' and c <= '\r');
}

/// Ports `is_hex_digit` (peg-parser.cpp:32 @171527522).
pub fn isHexDigit(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

/// `debug_indent`'s spaces, for any depth a stack can reach.
const spaces: [1 << 16]u8 = @splat(' ');

/// Ports `parser_executor` (peg-parser.cpp:314 @171527522): one parser run
/// at one position.
const Executor = struct {
    arena: *const Arena,
    ctx: *ParseContext,
    start_pos: usize,

    fn res(t: ResultType, start: usize) ParseResult {
        return ParseResult.at(t, start);
    }

    fn span(t: ResultType, start: usize, end: usize) ParseResult {
        return ParseResult.span(t, start, end);
    }

    fn withNodes(self: *Executor, t: ResultType, start: usize, end: usize, nodes: []const AstId, invalid_utf8: []const InvalidUtf8) mod.errors.Error!ParseResult {
        _ = self;
        return .{ .type = t, .start = start, .end = end, .nodes = nodes, .invalid_utf8 = invalid_utf8 };
    }

    fn scratch(self: *Executor) std.mem.Allocator {
        return self.ctx.scratch.allocator();
    }

    fn run(self: *Executor, parser: Parser) mod.errors.Error!ParseResult {
        return switch (parser) {
            .epsilon => res(.success, self.start_pos),
            .start => res(if (self.start_pos == 0) .success else .fail, self.start_pos),
            .end => res(if (self.start_pos >= self.ctx.input.len) .success else .fail, self.start_pos),
            .literal => |l| self.literal(l),
            .token => |t| self.token(t.token),
            .token_not => |t| self.tokenNot(t),
            .sequence => |c| self.sequence(c),
            .choice => |c| self.choice(c),
            .repetition => |p| self.repetition(p.child, p.min_count, p.max_count),
            .and_ => |c| self.andParser(c),
            .not_ => |c| self.notParser(c),
            .any => self.any(),
            .space => self.space(),
            .chars => |p| self.chars(p),
            .string => |d| self.string(d),
            .until => |u| self.until(u),
            .schema => |p| self.arena.parseAt(p.child, self.ctx, self.start_pos),
            .rule => |p| self.rule(p.child, p.name),
            .tag => |p| self.tagged(p.child, p.tag),
            .ref => |name| self.ref(name),
            .atomic => |c| self.atomic(c),
            .gbnf => |p| self.arena.parseAt(p.child, self.ctx, self.start_pos),
        };
    }

    /// Ports `debug_indent` (peg-parser.cpp:322 @171527522).
    fn indent(self: *const Executor) []const u8 {
        const n: usize = @intCast(@max(self.ctx.parse_depth, 0) * 2);
        return spaces[0..@min(n, spaces.len)];
    }

    /// Ports `debug_input_snippet` (peg-parser.cpp:324 @171527522).
    fn snippet(self: *const Executor, gpa: std.mem.Allocator, pos: usize) mod.errors.Error![]u8 {
        const len = 60;
        const input = self.ctx.input;
        if (pos >= input.len) return gpa.dupe(u8, "<EOF>");
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (input[pos..@min(pos + len, input.len)]) |c| switch (c) {
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => try out.append(gpa, c),
        };
        if (pos + len < input.len) try out.appendSlice(gpa, "...");
        return out.toOwnedSlice(gpa);
    }

    fn dumpOf(self: *const Executor, id: ParserId) mod.errors.Error![]u8 {
        return self.arena.dump(std.heap.smp_allocator, id);
    }

    /// Ports the executor's arm for `common_peg_literal_parser` (peg-parser.cpp:366 @171527522).
    fn literal(self: *Executor, lit: []const u8) ParseResult {
        var pos = self.start_pos;
        const input = self.ctx.input;
        for (lit) |c| {
            if (pos >= input.len) {
                if (!self.ctx.isLenient()) return res(.fail, self.start_pos);
                return span(.need_more_input, self.start_pos, pos);
            }
            if (input[pos] != c) return res(.fail, self.start_pos);
            pos += 1;
        }
        return span(.success, self.start_pos, pos);
    }

    /// Ports the executor's arm for `common_peg_token_parser` (peg-parser.cpp:384 @171527522):
    /// the token at the position, with the rest of its piece.
    fn token(self: *Executor, tok: i32) ParseResult {
        const ctx = self.ctx;
        if (self.start_pos >= ctx.input.len) {
            if (!ctx.isLenient()) return res(.fail, self.start_pos);
            return res(.need_more_input, self.start_pos);
        }
        if (self.start_pos >= ctx.tokens.len or ctx.tokens[self.start_pos] != tok) return res(.fail, self.start_pos);
        return span(.success, self.start_pos, self.pieceEnd());
    }

    /// Ports the executor's arm for `common_peg_token_not_parser` (peg-parser.cpp:405 @171527522):
    /// one token that is not in the set.
    fn tokenNot(self: *Executor, toks: []const i32) ParseResult {
        const ctx = self.ctx;
        if (self.start_pos >= ctx.input.len) {
            if (!ctx.isLenient()) return res(.fail, self.start_pos);
            return res(.need_more_input, self.start_pos);
        }
        if (self.start_pos >= ctx.tokens.len or ctx.tokens[self.start_pos] == -1 or
            std.mem.indexOfScalar(i32, toks, ctx.tokens[self.start_pos]) != null)
        {
            return res(.fail, self.start_pos);
        }
        return span(.success, self.start_pos, self.pieceEnd());
    }

    /// The rest of the piece that starts at `start_pos`: up to the next
    /// token or the end of the input. The C++ reads `ctx.tokens[pos]` for
    /// every `pos` below the input's size; a token map is as long as the
    /// input whenever a token matched.
    fn pieceEnd(self: *const Executor) usize {
        const ctx = self.ctx;
        var pos = self.start_pos + 1;
        while (pos < ctx.input.len and ctx.tokens[pos] == -1) pos += 1;
        return pos;
    }

    /// Ports the executor's arm for `common_peg_sequence_parser` (peg-parser.cpp:427 @171527522).
    fn sequence(self: *Executor, children: []const ParserId) mod.errors.Error!ParseResult {
        const ctx = self.ctx;
        const a = std.heap.smp_allocator;
        if (ctx.isDebug()) {
            const s = try self.snippet(a, self.start_pos);
            defer a.free(s);
            try mod.errors.logDbg("{s}SEQ start at {d} '{s}' ({d} children)\n", .{ self.indent(), self.start_pos, std.mem.sliceTo(s, 0), children.len });
        }
        ctx.parse_depth += 1;

        var pos = self.start_pos;
        var nodes: std.ArrayList(AstId) = .empty;
        var invalid_utf8: std.ArrayList(InvalidUtf8) = .empty;
        for (children, 0..) |child_id, i| {
            if (ctx.isDebug()) {
                const d = try self.dumpOf(child_id);
                defer a.free(d);
                try mod.errors.eprint("{s}SEQ child {d}: {s}\n", .{ self.indent(), i, std.mem.sliceTo(d, 0) });
            }
            const result = try self.arena.parseAt(child_id, ctx, pos);
            if (ctx.isDebug()) {
                try mod.errors.eprint("{s}SEQ child {d}: {s} at {d}->{d}\n", .{ self.indent(), i, result.type.name(), result.start, result.end });
            }
            if (result.fail()) {
                ctx.parse_depth -= 1;
                if (ctx.isDebug()) try mod.errors.eprint("{s}SEQ -> FAIL\n", .{self.indent()});
                return span(.fail, self.start_pos, result.end);
            }
            if (result.nodes.len > 0) try nodes.appendSlice(self.scratch(), result.nodes);
            try invalid_utf8.appendSlice(self.scratch(), result.invalid_utf8);
            if (result.needMoreInput()) {
                ctx.parse_depth -= 1;
                if (ctx.isDebug()) try mod.errors.eprint("{s}SEQ -> NEED_MORE\n", .{self.indent()});
                return self.withNodes(.need_more_input, self.start_pos, result.end, nodes.items, invalid_utf8.items);
            }
            pos = result.end;
        }
        ctx.parse_depth -= 1;
        if (ctx.isDebug()) try mod.errors.eprint("{s}SEQ -> SUCCESS at {d}->{d}\n", .{ self.indent(), self.start_pos, pos });
        return self.withNodes(.success, self.start_pos, pos, nodes.items, invalid_utf8.items);
    }

    /// Ports the executor's arm for `common_peg_choice_parser` (peg-parser.cpp:481 @171527522).
    fn choice(self: *Executor, children: []const ParserId) mod.errors.Error!ParseResult {
        const ctx = self.ctx;
        const a = std.heap.smp_allocator;
        if (ctx.isDebug()) {
            const s = try self.snippet(a, self.start_pos);
            defer a.free(s);
            try mod.errors.eprint("{s}CHOICE start at {d} '{s}' ({d} options)\n", .{ self.indent(), self.start_pos, std.mem.sliceTo(s, 0), children.len });
        }
        ctx.parse_depth += 1;
        const pos = self.start_pos;
        for (children, 0..) |child_id, i| {
            if (ctx.isDebug()) {
                const d = try self.dumpOf(child_id);
                defer a.free(d);
                try mod.errors.eprint("{s}CHOICE option {d}: {s}\n", .{ self.indent(), i, std.mem.sliceTo(d, 0) });
            }
            const result = try self.arena.parseAt(child_id, ctx, pos);
            if (ctx.isDebug()) try mod.errors.eprint("{s}CHOICE option {d}: {s}\n", .{ self.indent(), i, result.type.name() });
            if (!result.fail()) {
                ctx.parse_depth -= 1;
                if (ctx.isDebug()) try mod.errors.eprint("{s}CHOICE -> {s} (option {d})\n", .{ self.indent(), result.type.name(), i });
                return result;
            }
        }
        ctx.parse_depth -= 1;
        if (ctx.isDebug()) try mod.errors.eprint("{s}CHOICE -> FAIL (no options matched)\n", .{self.indent()});
        return res(.fail, self.start_pos);
    }

    /// Ports the executor's arm for `common_peg_repetition_parser` (peg-parser.cpp:516 @171527522).
    fn repetition(self: *Executor, child: ParserId, min_count: c_int, max_count: c_int) mod.errors.Error!ParseResult {
        const ctx = self.ctx;
        const a = std.heap.smp_allocator;
        if (ctx.isDebug()) {
            const s = try self.snippet(a, self.start_pos);
            defer a.free(s);
            try mod.errors.eprint("{s}REPEAT start at {d} '{s}' (min={d}, max={d})\n", .{ self.indent(), self.start_pos, std.mem.sliceTo(s, 0), min_count, max_count });
        }
        ctx.parse_depth += 1;

        var pos = self.start_pos;
        var match_count: c_int = 0;
        var nodes: std.ArrayList(AstId) = .empty;
        var invalid_utf8: std.ArrayList(InvalidUtf8) = .empty;
        while (max_count == -1 or match_count < max_count) {
            if (pos >= ctx.input.len) {
                if (ctx.isDebug()) try mod.errors.eprint("{s}REPEAT: at end of input, count={d}\n", .{ self.indent(), match_count });
                break;
            }
            const result = try self.arena.parseAt(child, ctx, pos);
            if (ctx.isDebug()) {
                try mod.errors.eprint("{s}REPEAT iter {d}: {s} at {d}->{d}, nodes={d}\n", .{ self.indent(), match_count, result.type.name(), result.start, result.end, result.nodes.len });
                const d = try self.dumpOf(child);
                defer a.free(d);
                try mod.errors.eprint("{s}REPEAT CHILD: {s}\n", .{ self.indent(), std.mem.sliceTo(d, 0) });
            }
            if (result.success()) {
                if (result.end == pos) {
                    if (ctx.isDebug()) try mod.errors.eprint("{s}  REPEAT: empty match, stopping\n", .{self.indent()});
                    break;
                }
                if (result.nodes.len > 0) try nodes.appendSlice(self.scratch(), result.nodes);
                try invalid_utf8.appendSlice(self.scratch(), result.invalid_utf8);
                pos = result.end;
                match_count += 1;
                continue;
            }
            if (result.needMoreInput()) {
                if (result.nodes.len > 0) try nodes.appendSlice(self.scratch(), result.nodes);
                try invalid_utf8.appendSlice(self.scratch(), result.invalid_utf8);
                ctx.parse_depth -= 1;
                if (ctx.isDebug()) try mod.errors.eprint("{s}REPEAT -> NEED_MORE (count={d}, nodes={d})\n", .{ self.indent(), match_count, nodes.items.len });
                return self.withNodes(.need_more_input, self.start_pos, result.end, nodes.items, invalid_utf8.items);
            }
            if (ctx.isDebug()) try mod.errors.eprint("{s}REPEAT: child failed, stopping\n", .{self.indent()});
            break;
        }

        if (min_count > 0 and match_count < min_count) {
            ctx.parse_depth -= 1;
            if (pos >= ctx.input.len and ctx.isLenient()) {
                if (ctx.isDebug()) try mod.errors.eprint("{s}REPEAT -> NEED_MORE (not enough matches: {d} < {d})\n", .{ self.indent(), match_count, min_count });
                return self.withNodes(.need_more_input, self.start_pos, pos, nodes.items, invalid_utf8.items);
            }
            if (ctx.isDebug()) try mod.errors.eprint("{s}REPEAT -> FAIL (not enough matches: {d} < {d})\n", .{ self.indent(), match_count, min_count });
            return span(.fail, self.start_pos, pos);
        }

        ctx.parse_depth -= 1;
        if (ctx.isDebug()) try mod.errors.eprint("{s}REPEAT -> SUCCESS (count={d}, nodes={d})\n", .{ self.indent(), match_count, nodes.items.len });
        return self.withNodes(.success, self.start_pos, pos, nodes.items, invalid_utf8.items);
    }

    /// Ports the executor's arm for `common_peg_and_parser` (peg-parser.cpp:610 @171527522).
    fn andParser(self: *Executor, child: ParserId) mod.errors.Error!ParseResult {
        const result = try self.arena.parseAt(child, self.ctx, self.start_pos);
        return res(result.type, self.start_pos);
    }

    /// Ports the executor's arm for `common_peg_not_parser` (peg-parser.cpp:616 @171527522).
    fn notParser(self: *Executor, child: ParserId) mod.errors.Error!ParseResult {
        const result = try self.arena.parseAt(child, self.ctx, self.start_pos);
        if (result.success()) return res(.fail, self.start_pos);
        if (result.needMoreInput()) return res(.need_more_input, self.start_pos);
        return res(.success, self.start_pos);
    }

    /// Ports the executor's arm for `common_peg_any_parser` (peg-parser.cpp:633 @171527522):
    /// one UTF-8 code point.
    fn any(self: *Executor) ParseResult {
        const r = json.trie.parseUtf8Codepoint(self.ctx.input, self.start_pos);
        switch (r.status) {
            .incomplete => return res(if (self.ctx.isLenient()) .need_more_input else .fail, self.start_pos),
            .invalid => return res(.fail, self.start_pos),
            .success => return span(.success, self.start_pos, self.start_pos + r.bytes_consumed),
        }
    }

    /// Ports the executor's arm for `common_peg_space_parser` (peg-parser.cpp:649 @171527522).
    fn space(self: *Executor) ParseResult {
        var pos = self.start_pos;
        while (pos < self.ctx.input.len and isCSpace(self.ctx.input[pos])) pos += 1;
        return span(.success, self.start_pos, pos);
    }

    /// Ports the executor's arm for `common_peg_chars_parser` (peg-parser.cpp:663 @171527522).
    fn chars(self: *Executor, p: Parser.Chars) ParseResult {
        const ctx = self.ctx;
        var pos = self.start_pos;
        var match_count: c_int = 0;
        while (p.max_count == -1 or match_count < p.max_count) {
            const r = json.trie.parseUtf8Codepoint(ctx.input, pos);
            if (r.status == .incomplete) {
                if (match_count >= p.min_count) return span(.success, self.start_pos, pos);
                if (!ctx.isLenient()) return res(.fail, self.start_pos);
                return span(.need_more_input, self.start_pos, pos);
            }
            if (r.status == .invalid) {
                if (match_count >= p.min_count) return span(.success, self.start_pos, pos);
                return res(.fail, self.start_pos);
            }
            var matches = false;
            for (p.ranges) |range| {
                if (range.contains(r.codepoint)) {
                    matches = true;
                    break;
                }
            }
            if (p.negated) matches = !matches;
            if (!matches) break;
            pos += r.bytes_consumed;
            match_count += 1;
        }
        if (match_count < p.min_count) {
            if (pos >= ctx.input.len and ctx.isLenient()) return span(.need_more_input, self.start_pos, pos);
            return span(.fail, self.start_pos, pos);
        }
        return span(.success, self.start_pos, pos);
    }

    /// Ports `handle_escape_sequence` (peg-parser.cpp:727 @171527522).
    fn handleEscapeSequence(ctx: *ParseContext, start: usize, pos: *usize, delimiter: u8) ParseResult {
        const save = pos.*;
        pos.* += 1;
        if (pos.* >= ctx.input.len) {
            if (!ctx.isLenient()) return res(.fail, start);
            pos.* = save;
            return span(.need_more_input, start, pos.*);
        }
        const c = ctx.input[pos.*];
        if (c == delimiter or c == '\\' or c == '/' or c == 'b' or c == 'f' or c == 'n' or c == 'r' or c == 't') {
            pos.* += 1;
            return span(.success, start, pos.*);
        }
        if (c == 'u') {
            const result = handleUnicodeEscape(ctx, start, pos);
            if (result.needMoreInput()) {
                pos.* = save;
                return span(.need_more_input, start, pos.*);
            }
            return result;
        }
        return res(.fail, start);
    }

    /// Ports `handle_unicode_escape` (peg-parser.cpp:758 @171527522).
    fn handleUnicodeEscape(ctx: *ParseContext, start: usize, pos: *usize) ParseResult {
        pos.* += 1;
        for (0..4) |_| {
            if (pos.* >= ctx.input.len) {
                if (!ctx.isLenient()) return res(.fail, start);
                return span(.need_more_input, start, pos.*);
            }
            if (!isHexDigit(ctx.input[pos.*])) return res(.fail, start);
            pos.* += 1;
        }
        return span(.success, start, pos.*);
    }

    /// Ports the executor's arm for `common_peg_string_parser` (peg-parser.cpp:775 @171527522):
    /// string content up to an unescaped delimiter, which it leaves.
    fn string(self: *Executor, delimiter: u8) ParseResult {
        const ctx = self.ctx;
        var pos = self.start_pos;
        while (pos < ctx.input.len) {
            const c = ctx.input[pos];
            if (c == delimiter) return span(.success, self.start_pos, pos);
            if (c == '\\') {
                const result = handleEscapeSequence(ctx, self.start_pos, &pos, delimiter);
                if (!result.success()) return result;
            } else {
                const r = json.trie.parseUtf8Codepoint(ctx.input, pos);
                if (r.status == .incomplete) {
                    if (!ctx.isLenient()) return res(.fail, self.start_pos);
                    return span(.need_more_input, self.start_pos, pos);
                }
                if (r.status == .invalid) return res(.fail, self.start_pos);
                pos += r.bytes_consumed;
            }
        }
        if (!ctx.isLenient()) return span(.fail, self.start_pos, pos);
        return span(.need_more_input, self.start_pos, pos);
    }

    /// Ports the executor's arm for `common_peg_until_parser` (peg-parser.cpp:817 @171527522):
    /// everything before the first delimiter, or before a delimiter's prefix
    /// at the end of the input. Bytes that do not decode are consumed and
    /// recorded -- a delimiter cannot start inside them -- except a sequence
    /// cut short by the end of a lenient parse's input, which may still
    /// arrive. A token a delimiter names is read as one symbol.
    fn until(self: *Executor, p: Parser.Until) mod.errors.Error!ParseResult {
        if (p.include) return self.parseThrough(p);
        const ctx = self.ctx;
        const matcher = p.matcher;
        var pos = self.start_pos;
        var last_valid_pos = self.start_pos;
        var invalid_utf8: std.ArrayList(InvalidUtf8) = .empty;
        while (pos < ctx.input.len) {
            const step = matcher.next(ctx.input, ctx.tokens, pos);
            if (step.status == .incomplete and ctx.isLenient()) {
                return self.withNodes(.need_more_input, self.start_pos, last_valid_pos, &.{}, invalid_utf8.items);
            }
            if (step.status != .success) {
                try invalid_utf8.append(self.scratch(), .{ .pos = pos, .len = step.bytes_consumed });
                pos += step.bytes_consumed;
                last_valid_pos = pos;
                continue;
            }
            switch (matcher.checkAtTokens(ctx.input, ctx.tokens, pos)) {
                .complete_match => return self.withNodes(.success, self.start_pos, pos, &.{}, invalid_utf8.items),
                // Found a partial match extending to end of input, return everything before it.
                // On a complete input the delimiter can no longer form, so the bytes belong to the text
                .partial_match => if (!ctx.isComplete()) return self.withNodes(.success, self.start_pos, pos, &.{}, invalid_utf8.items),
                .no_match => {},
            }
            pos += step.bytes_consumed;
            last_valid_pos = pos;
        }
        if (last_valid_pos == ctx.input.len and ctx.isLenient()) return self.withNodes(.need_more_input, self.start_pos, last_valid_pos, &.{}, invalid_utf8.items);
        return self.withNodes(.success, self.start_pos, last_valid_pos, &.{}, invalid_utf8.items);
    }

    /// Ports `parse_through` (peg-parser.cpp:872 @171527522): the content,
    /// then the first branch whose delimiter and rest follow it, as
    /// `C (D1 R1 | D2 R2 | ...)`.
    fn parseThrough(self: *Executor, p: Parser.Until) mod.errors.Error!ParseResult {
        const ctx = self.ctx;
        const content = try self.arena.parseAt(p.content, ctx, self.start_pos);
        if (content.fail() or content.needMoreInput()) return content;

        const pos = content.end;
        for (p.branches) |branch| {
            var nodes: std.ArrayList(AstId) = .empty;
            try nodes.appendSlice(self.scratch(), content.nodes);
            var invalid_utf8: std.ArrayList(InvalidUtf8) = .empty;
            try invalid_utf8.appendSlice(self.scratch(), content.invalid_utf8);
            var end = pos;
            var matched = true;

            for ([_]ParserId{ branch.delimiter, branch.rest }) |id| {
                if (id == invalid_parser_id) continue;
                const result = try self.arena.parseAt(id, ctx, end);
                if (result.fail()) {
                    matched = false;
                    break;
                }
                try nodes.appendSlice(self.scratch(), result.nodes);
                try invalid_utf8.appendSlice(self.scratch(), result.invalid_utf8);
                end = result.end;
                if (result.needMoreInput()) {
                    return self.withNodes(.need_more_input, self.start_pos, end, nodes.items, invalid_utf8.items);
                }
            }
            if (matched) return self.withNodes(.success, self.start_pos, end, nodes.items, invalid_utf8.items);
        }

        if (p.optional and pos == ctx.input.len) {
            const t: ResultType = if (ctx.isLenient()) .need_more_input else .success;
            return self.withNodes(t, self.start_pos, pos, content.nodes, content.invalid_utf8);
        }
        return span(.fail, self.start_pos, pos);
    }

    /// Ports the executor's arms for `common_peg_rule_parser` (peg-parser.cpp:917 @171527522)
    /// and `common_peg_tag_parser` (peg-parser.cpp:951 @171527522): the
    /// child, and a node for it unless it failed; the node and the result
    /// both carry the child's invalid UTF-8.
    fn named(self: *Executor, child: ParserId, rule_name: []const u8, tag: []const u8) mod.errors.Error!ParseResult {
        const ctx = self.ctx;
        const result = try self.arena.parseAt(child, ctx, self.start_pos);
        if (result.fail()) return result;
        var text: []const u8 = "";
        if (result.start < ctx.input.len) {
            const n = result.end -% result.start;
            text = ctx.input[result.start..][0..@min(n, ctx.input.len - result.start)];
        }
        const node_id = try ctx.ast.addNode(rule_name, tag, result.start, result.end, text, result.nodes, result.needMoreInput(), result.invalid_utf8);
        const nodes = try self.scratch().alloc(AstId, 1);
        nodes[0] = node_id;
        return .{ .type = result.type, .start = result.start, .end = result.end, .nodes = nodes, .invalid_utf8 = result.invalid_utf8 };
    }

    /// The depth check of the executor's arm for `common_peg_rule_parser`
    /// (peg-parser.cpp:917 @171527522): only rules recurse, a recursive rule
    /// is entered once per input level. The C leaves the count raised on a
    /// throw, and `parse` zeroes it again.
    fn rule(self: *Executor, child: ParserId, name: []const u8) mod.errors.Error!ParseResult {
        const depth = &self.ctx.rule_depth[child];
        if (depth.* >= rule_recursive_limit) {
            return mod.errors.raise(error.InvalidArgument, &.{"input is nested more than 64 levels deep"});
        }
        depth.* += 1;
        defer depth.* -= 1;
        return self.named(child, name, "");
    }

    fn tagged(self: *Executor, child: ParserId, tag: []const u8) mod.errors.Error!ParseResult {
        if (self.ctx.isDebug()) try mod.errors.eprint("{s}TAG: {s}\n", .{ self.indent(), std.mem.sliceTo(tag, 0) });
        return self.named(child, "", tag);
    }

    /// Ports the executor's arm for `common_peg_ref_parser` (peg-parser.cpp:981 @171527522).
    fn ref(self: *Executor, name: []const u8) mod.errors.Error!ParseResult {
        const rule_id = try self.arena.getRule(name);
        return self.arena.parseAt(rule_id, self.ctx, self.start_pos);
    }

    /// Ports the executor's arm for `common_peg_atomic_parser` (peg-parser.cpp:986 @171527522):
    /// a partial match carries no nodes.
    fn atomic(self: *Executor, child: ParserId) mod.errors.Error!ParseResult {
        var result = try self.arena.parseAt(child, self.ctx, self.start_pos);
        if (result.needMoreInput()) result.nodes = &.{};
        return result;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "a literal parses fully, partially, or not at all" {
    const a = std.testing.allocator;
    var arena = try Arena.init(a);
    defer arena.deinit();
    const lit = try arena.addParser(.{ .literal = "hello" });
    const tag = try arena.addParser(.{ .tag = .{ .child = lit, .tag = "greeting" } });
    arena.root = tag;

    var full = try ParseContext.init(a, "hello world", Flags.none);
    defer full.deinit();
    const r1 = try arena.parse(&full, 0);
    try std.testing.expect(r1.success());
    try std.testing.expectEqual(@as(usize, 5), r1.end);
    try std.testing.expectEqualStrings("hello", (try full.ast.get(r1.nodes[0])).text);

    var part = try ParseContext.init(a, "hel", Flags.lenient);
    defer part.deinit();
    const r2 = try arena.parse(&part, 0);
    try std.testing.expect(r2.needMoreInput());
    try std.testing.expect((try part.ast.get(r2.nodes[0])).is_partial);

    var none = try ParseContext.init(a, "hel", Flags.none);
    defer none.deinit();
    try std.testing.expect((try arena.parse(&none, 0)).fail());
}
