//! A PEG arena as GBNF: every rule reachable from the root -- or, lazily,
//! from the trigger rules -- written through the JSON schema converter's
//! grammar builder, with `until` parsers and the scan for trigger starts
//! emitted as the DFA of an Aho-Corasick automaton.
//!
//! # Provenance
//!
//! Ports `common_peg_arena::build_grammar`, `collect_reachable` and the
//! GBNF helpers `gbnf_escape_char_class`, `gbnf_char_class`,
//! `gbnf_token_set`, `gbnf_ac_symbols`, `gbnf_ac_grammar`,
//! `gbnf_excluding_grammar` and `gbnf_including_grammar`
//! from `llama.cpp/common/peg-parser.cpp` (llama.cpp v1.1.0, `171527522`).
//! Each declaration names what it ports and the line it began at.
//!
//! The rules go to the builder in the rule map's iteration order -- libc++'s
//! `std::unordered_map`, reproduced by `libcxx.StringMap` -- which decides
//! which of two colliding names keeps its own.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const json = @import("json");

/// Ports `gbnf_escape_char_class` (peg-parser.cpp:1666 @171527522).
fn escapeCharClass(out: *std.ArrayList(u8), a: std.mem.Allocator, c: u32) mod.errors.Error!void {
    if (c == '-' or c == ']' or c == '[' or c == '\\') return out.appendSlice(a, &.{ '\\', @intCast(c) });
    if (c == '\n') return out.appendSlice(a, "\\n");
    if (c == '\t') return out.appendSlice(a, "\\t");
    if (c == '\r') return out.appendSlice(a, "\\r");
    if (c >= 0x20 and c <= 0x7e) return out.append(a, @intCast(c));
    if (c <= 0xff) return out.print(a, "\\x{X:0>2}", .{c});
    if (c <= 0xffff) return out.print(a, "\\u{X:0>4}", .{c});
    return out.print(a, "\\U{X:0>8}", .{c});
}

/// Ports `gbnf_char_class` (peg-parser.cpp:1716 @171527522).
fn charClass(a: std.mem.Allocator, chars: []const u32, negate: bool) mod.errors.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, if (negate) "[^" else "[");
    for (chars) |ch| try escapeCharClass(&out, a, ch);
    try out.append(a, ']');
    return out.items;
}

/// Ports `gbnf_token_set` (peg-parser.cpp:1725 @171527522): a token set
/// such as `<[1,5-9]>`, consecutive ids collapsed into ranges.
fn tokenSet(a: std.mem.Allocator, tokens: []const u32, negate: bool) mod.errors.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, if (negate) "!<[" else "<[");
    var i: usize = 0;
    while (i < tokens.len) {
        var j = i;
        while (j + 1 < tokens.len and tokens[j + 1] == tokens[j] +% 1) j += 1;
        if (i != 0) try out.append(a, ',');
        try out.print(a, "{d}", .{tokens[i]});
        if (j > i) try out.print(a, "-{d}", .{tokens[j]});
        i = j + 1;
    }
    try out.appendSlice(a, "]>");
    return out.items;
}

/// Ports `gbnf_ac_symbols` (peg-parser.cpp:1742 @171527522): the symbols
/// on the transitions out of an automaton state, code points and tokens
/// kept apart.
const Symbols = struct {
    chars: std.ArrayList(u32) = .empty,
    tokens: std.ArrayList(u32) = .empty,

    fn add(self: *Symbols, a: std.mem.Allocator, sym: json.trie.Trie.Symbol) mod.errors.Error!void {
        try (if (sym.isToken()) &self.tokens else &self.chars).append(a, sym.value);
    }

    /// One alternative for the code points and one for the tokens, each
    /// followed by `next` when it is not empty.
    fn alternatives(self: *const Symbols, a: std.mem.Allocator, out: *std.ArrayList([]const u8), next: []const u8) mod.errors.Error!void {
        const tail = if (next.len == 0) "" else try std.fmt.allocPrint(a, " {s}", .{next});
        if (self.chars.items.len != 0) try out.append(a, try std.fmt.allocPrint(a, "{s}{s}", .{ try charClass(a, self.chars.items, false), tail }));
        if (self.tokens.items.len != 0) try out.append(a, try std.fmt.allocPrint(a, "{s}{s}", .{ try tokenSet(a, self.tokens.items, false), tail }));
    }
};

/// A `std::map<size_t, gbnf_ac_symbols>`: kept sorted by destination.
const SymbolMap = struct {
    entries: std.ArrayList(struct { dest: usize, symbols: Symbols }) = .empty,

    fn at(self: *SymbolMap, a: std.mem.Allocator, dest: usize) mod.errors.Error!*Symbols {
        var i: usize = 0;
        while (i < self.entries.items.len and self.entries.items[i].dest < dest) i += 1;
        if (i == self.entries.items.len or self.entries.items[i].dest != dest) {
            try self.entries.insert(a, i, .{ .dest = dest, .symbols = .{} });
        }
        return &self.entries.items[i].symbols;
    }
};

fn stateName(a: std.mem.Allocator, prefix: []const u8, s: usize) mod.errors.Error![]const u8 {
    if (s == 0) return prefix;
    if (s < 10) return std.fmt.allocPrint(a, "{s}-0{d}", .{ prefix, s });
    return std.fmt.allocPrint(a, "{s}-{d}", .{ prefix, s });
}

/// What `gbnf_including_grammar` adds to `gbnf_excluding_grammar`'s
/// arguments: the rest rule of each pattern value, and whether the input
/// may end before any pattern.
const Including = struct {
    rests: []const []const u8,
    optional: bool,
};

/// Ports `gbnf_ac_grammar` (peg-parser.cpp:1764 @171527522), with the rule
/// bodies of `gbnf_excluding_grammar` (peg-parser.cpp:1843 @171527522) and
/// `gbnf_including_grammar` (peg-parser.cpp:1871 @171527522), the latter
/// when `including` is set: one rule per non-matching state of the
/// automaton over `trie`. `opaque` is every token a token rule of the
/// grammar names: char rules never match one, so the fallback allows the
/// others by id.
///
/// Return: the start state's rule name, allocated with `a`.
fn acGrammar(a: std.mem.Allocator, builder: *json.schema_to_grammar.GrammarBuilder, prefix: []const u8, trie: *const json.trie.Trie, opaque_tokens: []const u32, including: ?Including) mod.errors.Error![]const u8 {
    var ac = try json.trie.AhoCorasick.fromTrie(try trie.clone(a));
    defer ac.deinit();

    // With only tokens in the alphabet, the grammar can step a whole token at a time
    var token_only = true;
    for (ac.alphabet) |sym| token_only = token_only and sym.isToken();

    for (0..ac.numStates()) |q| {
        if (ac.isTerminal(q)) continue; // match states

        var buckets: SymbolMap = .{};
        var completing_to: SymbolMap = .{}; // completing symbols by the match state they reach
        var completing: Symbols = .{}; // symbols that complete a delimiter
        var specific: Symbols = .{}; // symbols with an explicit transition
        for (ac.alphabet) |sym| {
            const d = ac.next(q, sym);
            if (ac.isTerminal(d)) {
                try completing.add(a, sym);
                try (try completing_to.at(a, d)).add(a, sym);
                try specific.add(a, sym);
            } else if (d != 0) {
                try (try buckets.at(a, d)).add(a, sym); // specific non-root destination
                try specific.add(a, sym);
            }
        }

        // every other symbol goes back to the start
        var fallback: std.ArrayList(u8) = .empty;
        if (token_only) {
            try fallback.appendSlice(a, try tokenSet(a, specific.tokens.items, true));
        } else {
            const base = if (specific.chars.items.len == 0) "." else try charClass(a, specific.chars.items, true);
            // Char rules never match a token named by a token rule, so allow the other named tokens by name
            var others: std.ArrayList(u32) = .empty;
            for (opaque_tokens) |t| {
                if (std.mem.indexOfScalar(u32, specific.tokens.items, t) == null) try others.append(a, t);
            }
            if (others.items.len != 0) {
                try fallback.print(a, "({s} | {s})", .{ base, try tokenSet(a, others.items, false) });
            } else {
                try fallback.appendSlice(a, base);
            }
        }
        try fallback.print(a, " {s}", .{try stateName(a, prefix, 0)});

        var rhs: std.ArrayList(u8) = .empty;
        if (including) |inc| {
            var alts: std.ArrayList([]const u8) = .empty;
            var terminating: Symbols = .{}; // symbols that complete a pattern with no rest
            for (completing_to.entries.items) |e| {
                // every pattern ending at a match state, the longest and the ones reached by suffix links
                var rest: std.ArrayList([]const u8) = .empty;
                var terminal = false;
                var st = e.dest;
                while (st != 0) : (st = ac.fail[st]) {
                    const pattern = ac.t.nodes.items[st].pattern;
                    if (pattern < 0) continue;
                    const r = inc.rests[@intCast(pattern)];
                    if (r.len == 0) {
                        terminal = true;
                    } else {
                        const seen = for (rest.items) |x| {
                            if (std.mem.eql(u8, x, r)) break true;
                        } else false;
                        if (!seen) try rest.append(a, r);
                    }
                }
                if (rest.items.len != 0) {
                    var next: []const u8 = rest.items[0];
                    if (rest.items.len != 1) {
                        var joined: std.ArrayList(u8) = .empty;
                        try joined.append(a, '(');
                        try mod.arena.joinTo(a, &joined, rest.items, " | ");
                        try joined.append(a, ')');
                        next = joined.items;
                    }
                    try e.symbols.alternatives(a, &alts, next);
                }
                if (terminal) {
                    try terminating.chars.appendSlice(a, e.symbols.chars.items);
                    try terminating.tokens.appendSlice(a, e.symbols.tokens.items);
                }
            }
            try terminating.alternatives(a, &alts, "");
            for (buckets.entries.items) |e| try e.symbols.alternatives(a, &alts, try stateName(a, prefix, e.dest));
            // every other symbol keeps scanning from the start state
            try alts.append(a, fallback.items);
            if (inc.optional) try rhs.appendSlice(a, "| ");
            try mod.arena.joinTo(a, &rhs, alts.items, " | ");
        } else {
            // every state accepts and completing symbols get no alternative, so a forbidden string never matches
            try rhs.appendSlice(a, "|");
            for (buckets.entries.items) |e| {
                var alts: std.ArrayList([]const u8) = .empty;
                try e.symbols.alternatives(a, &alts, try stateName(a, prefix, e.dest));
                for (alts.items) |alt| try rhs.print(a, " {s} |", .{alt});
            }
            try rhs.print(a, " {s}", .{fallback.items});
        }
        _ = builder.addRule(try stateName(a, prefix, q), rhs.items) catch |e| return mod.errors.fromSchema(e);
    }

    return stateName(a, prefix, 0);
}

/// Ports `common_peg_reachable` (peg-parser.cpp:1933 @171527522): the rules
/// and the tokens named by token rules that a grammar reaches.
const Reachable = struct {
    rules: std.StringHashMapUnmanaged(void) = .empty,
    /// ascending, as the `std::set<uint32_t>`
    tokens: std.ArrayList(u32) = .empty,

    fn addToken(self: *Reachable, a: std.mem.Allocator, t: i32) mod.errors.Error!void {
        const v: u32 = @bitCast(t);
        var at: usize = 0;
        while (at < self.tokens.items.len and self.tokens.items[at] < v) at += 1;
        if (at < self.tokens.items.len and self.tokens.items[at] == v) return;
        try self.tokens.insert(a, at, v);
    }
};

/// Ports `collect_reachable` (peg-parser.cpp:1938 @171527522): every rule
/// reachable from `root`, references followed, and every token a token
/// parser on the way names.
fn collectReachable(a: std.mem.Allocator, arena: *const mod.arena.Arena, root: mod.arena.ParserId, reachable: *Reachable) mod.errors.Error!void {
    var visited: std.StringHashMapUnmanaged(void) = .empty;
    try collectVisit(a, arena, root, reachable, &visited);
}

fn collectVisit(a: std.mem.Allocator, arena: *const mod.arena.Arena, id: mod.arena.ParserId, reachable: *Reachable, visited: *std.StringHashMapUnmanaged(void)) mod.errors.Error!void {
    const parser = try arena.get(id);
    switch (parser.*) {
        .epsilon, .start, .end, .literal, .chars, .space, .any, .string => {},
        .token => |t| try reachable.addToken(a, t.token),
        .token_not => |toks| for (toks) |t| try reachable.addToken(a, t),
        .until => |u| {
            // The delimiters name their tokens in the grammar
            if (u.content != mod.arena.invalid_parser_id) try collectVisit(a, arena, u.content, reachable, visited);
            for (u.branches) |branch| {
                try collectVisit(a, arena, branch.delimiter, reachable, visited);
                if (branch.rest != mod.arena.invalid_parser_id) try collectVisit(a, arena, branch.rest, reachable, visited);
            }
        },
        .sequence, .choice => |children| for (children) |c| try collectVisit(a, arena, c, reachable, visited),
        .rule => |p| {
            if (!visited.contains(p.name)) {
                try visited.put(a, p.name, {});
                try reachable.rules.put(a, p.name, {});
                try collectVisit(a, arena, p.child, reachable, visited);
            }
        },
        .ref => |name| try collectVisit(a, arena, try arena.getRule(name), reachable, visited),
        else => try collectVisit(a, arena, parser.childPtr().?.*, reachable, visited),
    }
}

/// Builds `common_peg_arena::build_grammar`'s `to_gbnf` and its two
/// lambdas over one arena and builder.
const Generator = struct {
    a: std.mem.Allocator,
    arena: *const mod.arena.Arena,
    builder: *json.schema_to_grammar.GrammarBuilder,
    reachable: *const Reachable,

    /// `schema_delegates`: a raw string value is parsed by the child rather
    /// than constrained by the schema.
    fn schemaDelegates(s: mod.arena.Parser.Schema) mod.errors.Error!bool {
        const node = s.node orelse return true;
        return s.raw and (node.mayBeString() catch |e| return mod.errors.fromSchema(e));
    }

    /// `effective_parser`: through tags, atomics and delegating schemas.
    fn effective(self: *const Generator, id_in: mod.arena.ParserId) mod.errors.Error!*const mod.arena.Parser {
        var id = id_in;
        while (true) {
            const p = try self.arena.get(id);
            switch (p.*) {
                .tag => |t| id = t.child,
                .atomic => |c| id = c,
                .schema => |s| if (try schemaDelegates(s)) {
                    id = s.child;
                } else return p,
                else => return p,
            }
        }
    }

    fn isGroup(p: *const mod.arena.Parser) bool {
        return p.* == .choice or p.* == .sequence;
    }

    fn repeatSuffix(self: *const Generator, base: []const u8, min: c_int, max: c_int) mod.errors.Error![]const u8 {
        const a = self.a;
        if (min == 0 and max == 1) return std.fmt.allocPrint(a, "{s}?", .{base});
        if (min == 0 and max == -1) return std.fmt.allocPrint(a, "{s}*", .{base});
        if (min == 1 and max == -1) return std.fmt.allocPrint(a, "{s}+", .{base});
        if (max == -1) return std.fmt.allocPrint(a, "{s}{{{d},}}", .{ base, min });
        if (min == max) {
            if (min == 1) return base;
            return std.fmt.allocPrint(a, "{s}{{{d}}}", .{ base, min });
        }
        return std.fmt.allocPrint(a, "{s}{{{d},{d}}}", .{ base, min, max });
    }

    /// `to_gbnf`: one parser as a GBNF expression.
    fn toGbnf(self: *const Generator, id: mod.arena.ParserId) mod.errors.Error![]const u8 {
        const a = self.a;
        const parser = try self.arena.get(id);
        switch (parser.*) {
            .epsilon, .start, .end => return "",
            .literal => |l| return json.schema_to_grammar.gbnfFormatLiteral(a, l) catch |e| return mod.errors.fromSchema(e),
            .token => |t| return std.fmt.allocPrint(a, "<[{d}]>", .{t.token}),
            .token_not => |toks| {
                const ids = try a.alloc(u32, toks.len);
                for (toks, ids) |t, *v| v.* = @bitCast(t);
                return tokenSet(a, ids, true);
            },
            .sequence => |children| {
                var s: std.ArrayList(u8) = .empty;
                for (children) |child| {
                    const child_gbnf = try self.toGbnf(child);
                    if (child_gbnf.len == 0) continue;
                    if (s.items.len > 0) try s.append(a, ' ');
                    if (isGroup(try self.effective(child))) {
                        try s.print(a, "({s})", .{child_gbnf});
                    } else {
                        try s.appendSlice(a, child_gbnf);
                    }
                }
                return s.items;
            },
            .choice => |children| {
                var s: std.ArrayList(u8) = .empty;
                for (children) |child| {
                    if (s.items.len > 0) try s.appendSlice(a, " | ");
                    const child_gbnf = try self.toGbnf(child);
                    if ((try self.effective(child)).* == .choice) {
                        try s.print(a, "({s})", .{child_gbnf});
                    } else {
                        try s.appendSlice(a, child_gbnf);
                    }
                }
                return s.items;
            },
            .repetition => |p| {
                var child_gbnf = try self.toGbnf(p.child);
                if (isGroup(try self.effective(p.child))) child_gbnf = try std.fmt.allocPrint(a, "({s})", .{child_gbnf});
                return self.repeatSuffix(child_gbnf, p.min_count, p.max_count);
            },
            .and_, .not_ => return "",
            .any => return ".",
            .space => return "space",
            .chars => |p| return self.repeatSuffix(p.pattern, p.min_count, p.max_count),
            .string => |d| return std.fmt.allocPrint(a, "( [^{c}\\\\] | \"\\\\\" ( [{c}\\\\/ bfnrt] | \"u\" [0-9a-fA-F]{{4}} ) )*", .{ d, d }),
            .until => |p| {
                const prefix = try std.fmt.allocPrint(a, "until-{d}", .{id});
                if (!p.include) {
                    if (p.branches.len == 0) return ".*";
                    return acGrammar(a, self.builder, prefix, p.matcher, self.reachable.tokens.items, null);
                }
                const branch_rests = try a.alloc([]const u8, p.branches.len);
                for (p.branches, branch_rests, 0..) |branch, *r, b| {
                    r.* = if (branch.rest == mod.arena.invalid_parser_id) "" else blk: {
                        const rhs = try self.toGbnf(branch.rest);
                        break :blk self.builder.addRule(try std.fmt.allocPrint(a, "{s}-rest-{d}", .{ prefix, b }), rhs) catch |e| return mod.errors.fromSchema(e);
                    };
                }
                return acGrammar(a, self.builder, prefix, p.matcher, self.reachable.tokens.items, .{ .rests = branch_rests, .optional = p.optional });
            },
            .schema => |p| {
                if (try schemaDelegates(p)) return self.toGbnf(p.child);
                return self.builder.addSchema(p.name, p.node.?) catch |e| return mod.errors.fromSchema(e);
            },
            .rule => |p| return p.name,
            .ref => |name| return name,
            .tag => |p| return self.toGbnf(p.child),
            .atomic => |c| return self.toGbnf(c),
            .gbnf => |p| return p.grammar,
        }
    }
};

/// Ports `build_grammar` (peg-parser.cpp:2011 @171527522), a member of
/// `common_peg_arena`: every reachable rule, then `root` -- the root parser,
/// or, lazily, the trigger rules: as alternatives, or, when they were built
/// from a start and a rest, a scan for any start that then constrains its
/// rest.
///
/// Parameters:
/// - `arena`: the parsers.
/// - `builder`: the grammar being assembled.
/// - `lazy`: start from the trigger rules rather than the root.
pub fn buildGrammar(arena: *const mod.arena.Arena, builder: *json.schema_to_grammar.GrammarBuilder, lazy: bool) mod.errors.Error!void {
    var scratch = std.heap.ArenaAllocator.init(arena.gpa);
    defer scratch.deinit();
    const a = scratch.allocator();
    var reachable: Reachable = .{};
    const gen: Generator = .{ .a = a, .arena = arena, .builder = builder, .reachable = &reachable };

    // Trigger rules, sorted for a predictable order
    var trigger_rules: std.ArrayList(*const mod.arena.Parser.Rule) = .empty;
    var it = arena.rules.iterator();
    while (it.next()) |e| {
        const parser = try arena.get(e.value.*);
        if (parser.* == .rule and parser.rule.trigger) try trigger_rules.append(a, &parser.rule);
    }
    std.mem.sort(*const mod.arena.Parser.Rule, trigger_rules.items, {}, struct {
        fn lt(_: void, x: *const mod.arena.Parser.Rule, y: *const mod.arena.Parser.Rule) bool {
            return stdlib.strings.lessThan({}, x.name, y.name);
        }
    }.lt);

    // A lazy grammar scans for the starts when the trigger rules were built from a start and rest
    var scans = false;
    for (trigger_rules.items) |r| scans = scans or r.start != mod.arena.invalid_parser_id;
    if (scans) {
        for (trigger_rules.items) |r| {
            if (r.start == mod.arena.invalid_parser_id) return mod.errors.raise(error.RuntimeError, &.{ "trigger rule without a start in a scanning grammar: ", r.name });
        }
    }

    if (lazy and scans) {
        for (trigger_rules.items) |r| {
            try collectReachable(a, arena, r.start, &reachable);
            try collectReachable(a, arena, r.rest, &reachable);
        }
    } else if (lazy) {
        for (trigger_rules.items) |r| try collectReachable(a, arena, try arena.getRule(r.name), &reachable);
    } else {
        try collectReachable(a, arena, arena.root, &reachable);
    }

    var it2 = arena.rules.iterator();
    while (it2.next()) |e| {
        if (!reachable.rules.contains(e.key)) continue;
        const parser = try arena.get(e.value.*);
        if (parser.* == .rule) {
            const rhs = try gen.toGbnf(parser.rule.child);
            _ = builder.addRule(parser.rule.name, rhs) catch |err| return mod.errors.fromSchema(err);
        }
    }

    if (lazy and scans) {
        // The root scans for a trigger start and then constrains its rest
        var starts = try json.trie.Trie.initEmpty(a);
        var rests: std.ArrayList([]const u8) = .empty;
        for (trigger_rules.items) |r| {
            const value: i32 = @intCast(rests.items.len);
            const rhs = try gen.toGbnf(r.rest);
            try rests.append(a, builder.addRule(try std.fmt.allocPrint(a, "{s}-rest", .{r.name}), rhs) catch |err| return mod.errors.fromSchema(err));
            const ends = try mod.arena.insertDelimiter(a, &starts, arena, r.start, &.{0});
            for (ends.items) |end_node| {
                const owner = starts.mark(end_node, value);
                if (owner != value) {
                    return mod.errors.raise(error.RuntimeError, &.{ "trigger rules ", trigger_rules.items[@intCast(owner)].name, " and ", r.name, " must not share a start" });
                }
            }
        }
        const rhs = try acGrammar(a, builder, "trigger", &starts, reachable.tokens.items, .{ .rests = rests.items, .optional = true });
        _ = builder.addRule("root", rhs) catch |err| return mod.errors.fromSchema(err);
    } else if (lazy) {
        // Generate root rule from trigger rules only
        var names: std.ArrayList([]const u8) = .empty;
        for (trigger_rules.items) |r| try names.append(a, r.name);
        var rhs: std.ArrayList(u8) = .empty;
        try mod.arena.joinTo(a, &rhs, names.items, " | ");
        _ = builder.addRule("root", rhs.items) catch |err| return mod.errors.fromSchema(err);
    } else if (arena.root != mod.arena.invalid_parser_id) {
        const rhs = try gen.toGbnf(arena.root);
        _ = builder.addRule("root", rhs) catch |err| return mod.errors.fromSchema(err);
    }
}

/// `build_grammar([&](const common_grammar_builder & b) { arena.build_grammar(b, lazy); })`:
/// the whole grammar, through `json-schema-to-grammar.cpp`'s `build_grammar`.
///
/// Parameters:
/// - `gpa`: allocates the result.
/// - `arena`: the parsers.
/// - `lazy`: start from the trigger rules.
/// - `options`: the converter's, `dotall` for patterns.
///
/// Return: the grammar, owned by the caller.
pub fn grammar(gpa: std.mem.Allocator, arena: *const mod.arena.Arena, lazy: bool, options: json.schema_to_grammar.Options) mod.errors.Error![]u8 {
    const Ctx = struct {
        arena: *const mod.arena.Arena,
        lazy: bool,
        err: ?mod.errors.Error = null,

        fn cb(self: *@This(), b: *json.schema_to_grammar.GrammarBuilder) json.schema.Error!void {
            buildGrammar(self.arena, b, self.lazy) catch |e| {
                self.err = e;
                return error.RuntimeError;
            };
        }
    };
    var ctx: Ctx = .{ .arena = arena, .lazy = lazy };
    return json.schema_to_grammar.buildGrammar(gpa, options, &ctx, Ctx.cb) catch |e| {
        // an error of ours already carries its text; one of the
        // converter's carries `json.schema.what()`
        if (ctx.err) |ours| return ours;
        return mod.errors.fromSchema(e);
    };
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "an until parser is the complement of its delimiters' automaton" {
    const a = std.testing.allocator;
    var arena = try mod.builder.buildPegParser(a, {}, struct {
        fn f(_: void, b: *mod.builder.Builder) mod.errors.Error!mod.arena.ParserId {
            return b.plus(try b.until("ab"), try b.literal("ab"));
        }
    }.f);
    defer arena.deinit();
    const g = try grammar(a, &arena, false, .{});
    defer a.free(g);
    try std.testing.expectEqualStrings(
        \\root ::= until-1 "ab"
        \\space ::= | " " | "\n"{1,2} [ \t]{0,20}
        \\until-1 ::= | [a] until-1-01 | [^a] until-1
        \\until-1-01 ::= | [a] until-1-01 | [^ab] until-1
        \\
    , g);
}
