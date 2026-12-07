//! `common_trie`: a trie over Unicode code points and token ids, and the two UTF-8
//! helpers it is built with.
//!
//! # Provenance
//!
//! Ports `common_trie` from `llama.cpp/common/trie.h` and
//! `llama.cpp/common/trie.cpp`, and `common_parse_utf8_codepoint` and
//! `common_unicode_cpt_to_utf8` from `llama.cpp/common/unicode.cpp`
//! (llama.cpp v1.1.0, `171527522`). Each declaration names what it ports
//! and the line it began at.
//!
//! # Scope
//!
//! All of `trie.cpp`: what `json-schema-to-grammar.cpp`'s `_not_strings`
//! reaches -- building the trie and walking its nodes -- and what the PEG
//! parser does (`cli/peg/`): `check_at` for `until`, and the Aho-Corasick
//! automaton its GBNF export emits.
//!
//! A node's children are a `std::map<symbol, size_t>`, iterated in key
//! order (code points before tokens), and `_not_strings` writes them in
//! that order; here they are a list kept sorted the same way.

const std = @import("std");

/// Ports `utf8_parse_result` (common/unicode.h:10 @171527522). `bytes_consumed`
/// is also set when decoding fails: it is then the
/// length of the valid prefix, at least one byte, which the PEG `until`
/// consumes as one invalid run.
pub const Utf8Parse = struct {
    pub const Status = enum { success, incomplete, invalid };

    codepoint: u32 = 0,
    bytes_consumed: usize = 0,
    status: Status,
};

/// Ports `common_parse_utf8_codepoint` (common/unicode.cpp:17 @171527522). It
/// checks the lead byte's shape and the continuation bytes' tags and nothing
/// else: overlong forms, surrogates and lead bytes up to 0xF7 decode. A
/// longer sequence is checked one byte at a time, so a bad continuation byte
/// is reported as `invalid` before a short input is `incomplete`.
///
/// Parameters:
/// - `input`: the text.
/// - `offset`: where the code point starts.
///
/// Return: the code point and its length, or why there is none and the
/// length of the valid prefix (zero only at the end of the input).
pub fn parseUtf8Codepoint(input: []const u8, offset: usize) Utf8Parse {
    if (offset >= input.len) return .{ .status = .incomplete };
    const b0: u32 = input[offset];
    if (b0 & 0x80 == 0) return .{ .status = .success, .codepoint = b0, .bytes_consumed = 1 };
    if (b0 & 0x40 == 0) return .{ .status = .invalid, .bytes_consumed = 1 };
    if (b0 & 0x20 == 0) {
        if (offset + 1 >= input.len) return .{ .status = .incomplete, .bytes_consumed = 1 };
        const b1: u32 = input[offset + 1];
        if (b1 & 0xc0 != 0x80) return .{ .status = .invalid, .bytes_consumed = 1 };
        return .{ .status = .success, .codepoint = ((b0 & 0x1f) << 6) | (b1 & 0x3f), .bytes_consumed = 2 };
    }
    if (b0 & 0x10 == 0) {
        if (checkContinuation(input, offset, 3)) |bad| return bad;
        const b1: u32 = input[offset + 1];
        const b2: u32 = input[offset + 2];
        return .{ .status = .success, .codepoint = ((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f), .bytes_consumed = 3 };
    }
    if (b0 & 0x08 == 0) {
        if (checkContinuation(input, offset, 4)) |bad| return bad;
        const b1: u32 = input[offset + 1];
        const b2: u32 = input[offset + 2];
        const b3: u32 = input[offset + 3];
        return .{
            .status = .success,
            .codepoint = ((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f),
            .bytes_consumed = 4,
        };
    }
    return .{ .status = .invalid, .bytes_consumed = 1 };
}

/// The `for (size_t i = 1; i < n; i++)` loop the three- and four-byte arms
/// of `parseUtf8Codepoint` above each spell out.
///
/// Return: null when all `n - 1` continuation bytes are present and tagged,
/// otherwise the failure and the valid prefix's length.
fn checkContinuation(input: []const u8, offset: usize, n: usize) ?Utf8Parse {
    var i: usize = 1;
    while (i < n) : (i += 1) {
        if (offset + i >= input.len) return .{ .status = .incomplete, .bytes_consumed = i };
        if (input[offset + i] & 0xc0 != 0x80) return .{ .status = .invalid, .bytes_consumed = i };
    }
    return null;
}

/// Ports `common_unicode_cpt_to_utf8` (common/unicode.cpp:99 @171527522).
///
/// Parameters:
/// - `cpt`: the code point.
/// - `buf`: receives the bytes.
///
/// Return: the encoded bytes, a slice of `buf`, or `error.InvalidCodepoint`
/// above U+10FFFF, where the C++ throws `std::invalid_argument("invalid
/// codepoint")`.
pub fn cptToUtf8(cpt: u32, buf: *[4]u8) error{InvalidCodepoint}![]const u8 {
    if (cpt <= 0x7f) {
        buf[0] = @intCast(cpt);
        return buf[0..1];
    }
    if (cpt <= 0x7ff) {
        buf[0] = @intCast(0xc0 | ((cpt >> 6) & 0x1f));
        buf[1] = @intCast(0x80 | (cpt & 0x3f));
        return buf[0..2];
    }
    if (cpt <= 0xffff) {
        buf[0] = @intCast(0xe0 | ((cpt >> 12) & 0x0f));
        buf[1] = @intCast(0x80 | ((cpt >> 6) & 0x3f));
        buf[2] = @intCast(0x80 | (cpt & 0x3f));
        return buf[0..3];
    }
    if (cpt <= 0x10ffff) {
        buf[0] = @intCast(0xf0 | ((cpt >> 18) & 0x07));
        buf[1] = @intCast(0x80 | ((cpt >> 12) & 0x3f));
        buf[2] = @intCast(0x80 | ((cpt >> 6) & 0x3f));
        buf[3] = @intCast(0x80 | (cpt & 0x3f));
        return buf[0..4];
    }
    return error.InvalidCodepoint;
}

/// Ports `common_trie` (trie.h:14 @171527522).
pub const Trie = struct {
    /// Ports `symbol` (trie.h:16 @171527522), a member of `common_trie`: a
    /// code point or a token id, ordered kind first, as the `std::map` of
    /// a node's children orders them.
    pub const Symbol = struct {
        pub const Kind = enum(u8) { codepoint, token };

        kind: Kind = .codepoint,
        value: u32 = 0,

        pub fn codepoint(cpt: u32) Symbol {
            return .{ .kind = .codepoint, .value = cpt };
        }

        pub fn token(id: i32) Symbol {
            return .{ .kind = .token, .value = @bitCast(id) };
        }

        pub fn isToken(self: Symbol) bool {
            return self.kind == .token;
        }

        pub fn lessThan(self: Symbol, other: Symbol) bool {
            if (self.kind != other.kind) return @backingInt(self.kind) < @backingInt(other.kind);
            return self.value < other.value;
        }

        pub fn eql(self: Symbol, other: Symbol) bool {
            return self.kind == other.kind and self.value == other.value;
        }
    };

    /// Ports `step` (trie.h:35 @171527522), a member of `common_trie`.
    pub const Step = struct {
        status: Utf8Parse.Status,
        symbol: Symbol,
        bytes_consumed: usize,
    };

    /// One child edge: the symbol and the node it leads to.
    pub const Edge = struct { sym: Symbol, child: usize };

    /// Ports `node` (trie.h:41 @171527522), a member of `common_trie`.
    pub const Node = struct {
        /// sorted by `sym`, as the `std::map` iterates
        children: std.ArrayList(Edge) = .empty,
        /// index of the pattern ending here, -1 if none
        pattern: i32 = -1,

        pub fn find(self: *const Node, sym: Symbol) ?usize {
            for (self.children.items) |e| {
                if (e.sym.eql(sym)) return e.child;
            }
            return null;
        }
    };

    allocator: std.mem.Allocator,
    nodes: std.ArrayList(Node) = .empty,
    /// every token id a pattern uses, ascending as the `std::set` holds them
    tokens: std.ArrayList(i32) = .empty,
    n_patterns: i32 = 0,

    /// Ports `common_trie` (trie.h:51 @171527522), the default constructor:
    /// a root alone.
    ///
    /// Return: the trie, freed with `deinit`.
    pub fn initEmpty(allocator: std.mem.Allocator) error{OutOfMemory}!Trie {
        var t: Trie = .{ .allocator = allocator };
        errdefer t.deinit();
        _ = try t.createNode();
        return t;
    }

    /// Ports `common_trie` (trie.h:55 @171527522), the constructor taking
    /// words: a root, then every word inserted in order.
    ///
    /// Parameters:
    /// - `allocator`: owns the nodes.
    /// - `words`: inserted in order.
    ///
    /// Return: the trie, freed with `deinit`.
    pub fn init(allocator: std.mem.Allocator, words: []const []const u8) error{OutOfMemory}!Trie {
        var t = try initEmpty(allocator);
        errdefer t.deinit();
        for (words) |w| _ = try t.insertWord(w);
        return t;
    }

    /// Frees the nodes.
    pub fn deinit(self: *Trie) void {
        for (self.nodes.items) |*n| n.children.deinit(self.allocator);
        self.nodes.deinit(self.allocator);
        self.tokens.deinit(self.allocator);
    }

    /// A deep copy, as the C++ copies a `common_trie`.
    ///
    /// Return: owned by `allocator`; `deinit` frees it.
    pub fn clone(self: *const Trie, allocator: std.mem.Allocator) error{OutOfMemory}!Trie {
        var t: Trie = .{ .allocator = allocator, .n_patterns = self.n_patterns };
        errdefer t.deinit();
        try t.nodes.ensureTotalCapacityPrecise(allocator, self.nodes.items.len);
        for (self.nodes.items) |n| {
            t.nodes.appendAssumeCapacity(.{ .pattern = n.pattern });
            t.nodes.items[t.nodes.items.len - 1].children = try n.children.clone(allocator);
        }
        t.tokens = try self.tokens.clone(allocator);
        return t;
    }

    /// Whether a pattern uses token `id`: `tokens.find(id) != tokens.end()`.
    pub fn hasToken(self: *const Trie, id: i32) bool {
        return std.sort.binarySearch(i32, self.tokens.items, id, struct {
            fn order(k: i32, x: i32) std.math.Order {
                return std.math.order(k, x);
            }
        }.order) != null;
    }

    /// Ports `match_result` (trie.h:61 @171527522), a member of `common_trie`.
    pub const MatchResult = enum { no_match, partial_match, complete_match };

    /// Ports `next` (trie.cpp:7 @171527522), a member of `common_trie`: the
    /// symbol at `pos` -- a whole token, up to the next token boundary, when
    /// a pattern uses the token that starts there, else one code point.
    ///
    /// Parameters:
    /// - `sv`: the text.
    /// - `token_map`: one token id per byte, -1 inside a token's text; empty
    ///   when the text came without tokens.
    /// - `pos`: where to read.
    ///
    /// Return: the symbol, how many bytes it spans, and the decode status.
    pub fn next(self: *const Trie, sv: []const u8, token_map: []const i32, pos: usize) Step {
        if (self.tokens.items.len != 0 and pos < token_map.len) {
            const id = token_map[pos];
            if (id >= 0 and self.hasToken(id)) {
                var end = pos + 1;
                while (end < token_map.len and token_map[end] < 0) end += 1;
                return .{ .status = .success, .symbol = .token(id), .bytes_consumed = end - pos };
            }
        }
        const r = parseUtf8Codepoint(sv, pos);
        return .{ .status = r.status, .symbol = .codepoint(r.codepoint), .bytes_consumed = r.bytes_consumed };
    }

    /// Ports `check_at` (trie.cpp:23 @171527522), the overload without
    /// tokens.
    pub fn checkAt(self: *const Trie, sv: []const u8, start_pos: usize) MatchResult {
        return self.checkAtTokens(sv, &.{}, start_pos);
    }

    /// Ports `check_at` (trie.cpp:27 @171527522), the overload taking a
    /// token map: whether a pattern starts at `start_pos` -- complete as
    /// soon as one ends, partial when the input ends inside the trie. A code
    /// point that fails to decode ends the walk as the end of input does.
    ///
    /// Parameters:
    /// - `sv`: the text.
    /// - `token_map`: as `next`'s.
    /// - `start_pos`: where to look.
    ///
    /// Return: the match.
    pub fn checkAtTokens(self: *const Trie, sv: []const u8, token_map: []const i32, start_pos: usize) MatchResult {
        var current: usize = 0;
        var pos = start_pos;
        while (pos < sv.len) {
            const step = self.next(sv, token_map, pos);
            if (step.status != .success) break;
            current = self.nodes.items[current].find(step.symbol) orelse return .no_match;
            pos += step.bytes_consumed;
            if (self.nodes.items[current].pattern >= 0) return .complete_match;
        }
        if (current != 0) return .partial_match;
        return .no_match;
    }

    /// Ports `create_node` (trie.h:86 @171527522).
    fn createNode(self: *Trie) error{OutOfMemory}!usize {
        const index = self.nodes.items.len;
        try self.nodes.append(self.allocator, .{});
        return index;
    }

    /// Ports `insert` (trie.cpp:64 @171527522), the overload taking a
    /// string: its code points up to the first that fails to decode.
    ///
    /// Return: the word's pattern index.
    pub fn insertWord(self: *Trie, word: []const u8) error{OutOfMemory}!i32 {
        var symbols: std.ArrayList(Symbol) = .empty;
        defer symbols.deinit(self.allocator);
        var pos: usize = 0;
        while (pos < word.len) {
            const r = parseUtf8Codepoint(word, pos);
            if (r.status != .success) break;
            try symbols.append(self.allocator, .codepoint(r.codepoint));
            pos += r.bytes_consumed;
        }
        return self.insertSymbols(symbols.items);
    }

    /// Ports `insert` (trie.cpp:79 @171527522), the overload taking
    /// symbols.
    ///
    /// Return: the pattern index; a duplicate keeps the first one's.
    pub fn insertSymbols(self: *Trie, symbols: []const Symbol) error{OutOfMemory}!i32 {
        var current: usize = 0;
        for (symbols) |ch| current = try self.extend(current, ch);
        const pattern = self.mark(current, self.n_patterns);
        if (pattern == self.n_patterns) self.n_patterns += 1;
        return pattern;
    }

    /// Ports `extend` (trie.cpp:91 @171527522): the child of `node` on
    /// `ch`, created when missing; a token symbol joins `tokens`.
    ///
    /// Return: the child's index.
    pub fn extend(self: *Trie, node: usize, ch: Symbol) error{OutOfMemory}!usize {
        if (ch.isToken()) {
            const id: i32 = @bitCast(ch.value);
            var at: usize = 0;
            while (at < self.tokens.items.len and self.tokens.items[at] < id) at += 1;
            if (at == self.tokens.items.len or self.tokens.items[at] != id) try self.tokens.insert(self.allocator, at, id);
        }
        if (self.nodes.items[node].find(ch)) |child| return child;
        const child = try self.createNode();
        const kids = &self.nodes.items[node].children;
        var at: usize = 0;
        while (at < kids.items.len and kids.items[at].sym.lessThan(ch)) at += 1;
        try kids.insert(self.allocator, at, .{ .sym = ch, .child = child });
        return child;
    }

    /// Ports `mark` (trie.cpp:104 @171527522): `node` ends a pattern valued
    /// `value`, unless it already ends one.
    ///
    /// Return: the value the node now holds.
    pub fn mark(self: *Trie, node: usize, value: i32) i32 {
        if (self.nodes.items[node].pattern < 0) self.nodes.items[node].pattern = value;
        return self.nodes.items[node].pattern;
    }
};

/// Ports `common_aho_corasick` (trie.h:94 @171527522): the automaton over a
/// trie's patterns, with failure links, the longest pattern ending at each
/// state, and every symbol that has a transition.
pub const AhoCorasick = struct {
    t: Trie,
    /// failure links
    fail: []usize,
    /// states in breadth-first order
    order: []usize,
    /// the longest pattern ending at each state, -1 if none
    match: []i32,
    /// every symbol with a transition, ascending, as `std::set` holds it
    alphabet: []Trie.Symbol,

    /// Ports `common_aho_corasick` (trie.h:103 @171527522), the constructor
    /// taking strings: the trie of `strings` and its automaton.
    ///
    /// Parameters:
    /// - `allocator`: owns everything.
    /// - `strings`: the patterns, inserted in order.
    ///
    /// Return: the automaton, freed with `deinit`.
    pub fn init(allocator: std.mem.Allocator, strings: []const []const u8) error{OutOfMemory}!AhoCorasick {
        return fromTrie(try Trie.init(allocator, strings));
    }

    /// Ports `common_aho_corasick` (trie.cpp:111 @171527522), the
    /// constructor taking a trie, which it takes over.
    ///
    /// Return: the automaton, freed with `deinit`; the trie is freed on
    /// failure.
    pub fn fromTrie(trie: Trie) error{OutOfMemory}!AhoCorasick {
        var t = trie;
        errdefer t.deinit();
        const allocator = t.allocator;
        const nodes = t.nodes.items;
        const n = nodes.len;

        const fail = try allocator.alloc(usize, n);
        errdefer allocator.free(fail);
        @memset(fail, 0);
        var order: std.ArrayList(usize) = .empty;
        errdefer order.deinit(allocator);
        try order.ensureTotalCapacityPrecise(allocator, n);

        // a FIFO over `order` itself: every state is queued exactly once
        var queue: std.ArrayList(usize) = .empty;
        defer queue.deinit(allocator);
        try queue.append(allocator, 0);
        var head: usize = 0;
        while (head < queue.items.len) {
            const u = queue.items[head];
            head += 1;
            order.appendAssumeCapacity(u);
            for (nodes[u].children.items) |e| {
                const v = e.child;
                if (u != 0) {
                    var f = fail[u];
                    while (f != 0 and nodes[f].find(e.sym) == null) f = fail[f];
                    const it = nodes[f].find(e.sym);
                    fail[v] = if (it != null and it.? != v) it.? else 0;
                }
                try queue.append(allocator, v);
            }
        }

        const match = try allocator.alloc(i32, n);
        errdefer allocator.free(match);
        @memset(match, -1);
        for (order.items) |u| {
            match[u] = if (nodes[u].pattern >= 0) nodes[u].pattern else if (u != 0) match[fail[u]] else -1;
        }

        var alphabet: std.ArrayList(Trie.Symbol) = .empty;
        errdefer alphabet.deinit(allocator);
        for (nodes) |node| {
            for (node.children.items) |e| {
                var at: usize = 0;
                while (at < alphabet.items.len and alphabet.items[at].lessThan(e.sym)) at += 1;
                if (at < alphabet.items.len and alphabet.items[at].eql(e.sym)) continue;
                try alphabet.insert(allocator, at, e.sym);
            }
        }

        return .{
            .t = t,
            .fail = fail,
            .order = try order.toOwnedSlice(allocator),
            .match = match,
            .alphabet = try alphabet.toOwnedSlice(allocator),
        };
    }

    /// Frees the trie and the tables.
    pub fn deinit(self: *AhoCorasick) void {
        const a = self.t.allocator;
        a.free(self.fail);
        a.free(self.order);
        a.free(self.match);
        a.free(self.alphabet);
        self.t.deinit();
    }

    /// Ports `num_states` (trie.h:106 @171527522).
    pub fn numStates(self: *const AhoCorasick) usize {
        return self.t.nodes.items.len;
    }

    /// Ports `is_terminal` (trie.h:107 @171527522).
    pub fn isTerminal(self: *const AhoCorasick, s: usize) bool {
        return self.match[s] >= 0;
    }

    /// Ports `match_pattern` (trie.h:110 @171527522).
    pub fn matchPattern(self: *const AhoCorasick, s: usize) i32 {
        return self.match[s];
    }

    /// Ports `next` (trie.cpp:150 @171527522): the transition on `ch`,
    /// following failure links until one exists.
    ///
    /// Return: the next state; the root when nothing matches.
    pub fn next(self: *const AhoCorasick, state_in: usize, ch: Trie.Symbol) usize {
        const nodes = self.t.nodes.items;
        var state = state_in;
        while (state != 0 and nodes[state].find(ch) == null) state = self.fail[state];
        return nodes[state].find(ch) orelse 0;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the trie keeps children in code point order and stops at bad UTF-8" {
    var t = try Trie.init(std.testing.allocator, &.{ "b", "a\xc3\xa9", "a", "x\xff" });
    defer t.deinit();
    const root = t.nodes.items[0];
    try std.testing.expectEqual(@as(usize, 3), root.children.items.len);
    try std.testing.expectEqual(@as(u32, 'a'), root.children.items[0].sym.value);
    try std.testing.expectEqual(@as(u32, 'x'), root.children.items[2].sym.value);
    const a = t.nodes.items[root.children.items[0].child];
    try std.testing.expectEqual(@as(i32, 2), a.pattern);
    try std.testing.expectEqual(@as(u32, 0xe9), a.children.items[0].sym.value);
    var buf: [4]u8 = undefined;
    try std.testing.expectEqualStrings("\xf4\x8f\xbf\xbf", try cptToUtf8(0x10ffff, &buf));
    try std.testing.expectError(error.InvalidCodepoint, cptToUtf8(0x110000, &buf));
}

test "check_at and the automaton" {
    var t = try Trie.init(std.testing.allocator, &.{ "</a>", "</b" });
    defer t.deinit();
    try std.testing.expectEqual(Trie.MatchResult.complete_match, t.checkAt("x</a>", 1));
    try std.testing.expectEqual(Trie.MatchResult.partial_match, t.checkAt("x</", 1));
    try std.testing.expectEqual(Trie.MatchResult.no_match, t.checkAt("x</c", 1));
    try std.testing.expectEqual(Trie.MatchResult.no_match, t.checkAt("x", 1));

    var ac = try AhoCorasick.init(std.testing.allocator, &.{ "he", "she", "hers" });
    defer ac.deinit();
    var s: usize = 0;
    for ("ushe") |c| s = ac.next(s, .codepoint(c));
    // "she" ends here, and through its failure link so does "he"
    try std.testing.expectEqual(@as(i32, 1), ac.matchPattern(s));
    for (ac.alphabet, "ehrs") |sym, c| try std.testing.expectEqual(@as(u32, c), sym.value);
}

test "a token symbol spans its piece in a token map" {
    var t = try Trie.initEmpty(std.testing.allocator);
    defer t.deinit();
    var node = try t.extend(0, .codepoint('a'));
    node = try t.extend(node, .token(7));
    try std.testing.expectEqual(@as(i32, 3), t.mark(node, 3));
    try std.testing.expect(t.hasToken(7));
    // "a<x>" with token 7 at byte 1
    const map = [_]i32{ -1, 7, -1, -1 };
    try std.testing.expectEqual(Trie.MatchResult.complete_match, t.checkAtTokens("a<x>", &map, 0));
    try std.testing.expectEqual(Trie.MatchResult.no_match, t.checkAt("a<x>", 0));
    const step = t.next("a<x>", &map, 1);
    try std.testing.expectEqual(@as(usize, 3), step.bytes_consumed);
}
