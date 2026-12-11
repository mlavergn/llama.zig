//! The grammar runtime: pushdown stacks over parsed rules, constraining
//! which tokens the sampler may choose.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/llama-grammar.cpp` and `llama-grammar.h`
//! (v1.1.1, `1579b0254`). Each declaration below names the C++ it replaces
//! and the line it began at.
//!
//! # Contract
//!
//! `llama-grammar.cpp` exports nothing with C linkage; its only caller is
//! the sampler, through the five `llama_grammar_*_impl` functions. Those
//! and the types they share are what this file provides, to
//! `sampler/grammar.zig`. The rest of `llama-grammar.h` -- `accept_str`,
//! `get_rules`, the rule-array `init_impl` overload, `print` -- serves
//! upstream's tests, which this project does not build.
//!
//! # Pointers into rules
//!
//! As in the C++, a stack is a list of pointers to elements inside the rules
//! it walks. The rules are allocated once per grammar, never resized, and
//! shared by reference count between a grammar and its clones (upstream's
//! `std::shared_ptr<const llama_grammar_rules>`), so the pointers stay valid
//! in every copy.
//!
//! # Order
//!
//! `llama_grammar_advance_stack` dedups through an `std::set` ordered by
//! pointer address. Only membership is read, so a hash set stands in; the
//! **order stacks are produced in** -- a LIFO work list -- is kept, because
//! it is the order every later step walks them in.
//!
//! # Termination where the C++ throws
//!
//! An empty stack set after accepting a token throws `std::runtime_error`
//! out through `llama_sampler_accept`, a C entry point, and terminates. Here
//! it terminates through `impl.throwRuntime` with the same text.

const std = @import("std");
const llama = @import("../module.zig");

const src = "llama-grammar.cpp";

const ElemPtr = [*]const llama.grammar.parser.Element;

/// Ports `llama_grammar_stack` (llama-grammar.h:73 @1579b0254).
pub const Stack = std.ArrayList(ElemPtr);
/// Ports `llama_grammar_stacks` (llama-grammar.h:76 @1579b0254).
pub const Stacks = std.ArrayList(Stack);

/// Ports `llama_partial_utf8` (llama-grammar.h:59 @1579b0254).
pub const PartialUtf8 = struct {
    value: u32 = 0,
    /// Bytes still to come; -1 marks an invalid sequence.
    n_remain: c_int = 0,
};

/// Ports `llama_grammar_candidate` (llama-grammar.h:64 @1579b0254).
const Candidate = struct {
    index: usize,
    code_points: [*]const u32,
    partial_utf8: PartialUtf8,
    id: llama.impl.llama_c.llama_token,
    /// Named by a token rule, so char rules never match it.
    opaque_: bool,
};

fn oom() noreturn {
    llama.impl.abort(src, 0, "out of memory");
}

fn freeStacks(stacks: *Stacks) void {
    for (stacks.items) |*s| s.deinit(std.heap.c_allocator);
    stacks.deinit(std.heap.c_allocator);
}

fn copyStack(s: []const ElemPtr) Stack {
    var out: Stack = .empty;
    out.appendSlice(std.heap.c_allocator, s) catch oom();
    return out;
}

/// `std::find(stacks.begin(), stacks.end(), stack) != stacks.end()`.
fn containsStack(stacks: []const Stack, s: []const ElemPtr) bool {
    for (stacks) |t| {
        if (std.mem.eql(ElemPtr, t.items, s)) return true;
    }
    return false;
}

/// Ports `llama_grammar_trigger_pattern` (llama-grammar.h:133 @1579b0254).
pub const TriggerPattern = struct {
    pattern: []u8,
    re: llama.regex.Regex,

    /// Ports `llama_grammar_trigger_pattern`'s `find` (llama-grammar.cpp:442 @1579b0254).
    ///
    /// A pattern that starts with `^` and ends with `$` is tried only as a
    /// whole-input match; any other is searched for.
    ///
    /// Parameters:
    /// - `input`: the buffered text.
    ///
    /// Return: where the grammar should start reading -- the first non-empty
    /// capture group, else the whole match -- or null for no match.
    pub fn find(self: *const TriggerPattern, input: []const u8) ?usize {
        if (self.pattern.len != 0 and self.pattern[0] == '^' and self.pattern[self.pattern.len - 1] == '$') {
            var m = llama.regex.Match.init();
            defer m.deinit();
            if (self.re.match(input, &m)) {
                return findStartPos(&m);
            }
            // some regex implementations match ^/$ at line breaks
            return null;
        }

        var m = llama.regex.Match.init();
        defer m.deinit();
        if (self.re.search(input, &m)) {
            return findStartPos(&m);
        }

        return null;
    }

    fn findStartPos(m: *const llama.regex.Match) usize {
        var i: usize = 1;
        while (i < m.size()) : (i += 1) {
            if (m.length(i) > 0) return m.position(i);
        }
        return m.position(0);
    }

    fn deinit(self: *TriggerPattern) void {
        std.heap.c_allocator.free(self.pattern);
        self.re.deinit();
    }

    fn clone(self: *const TriggerPattern) TriggerPattern {
        return .{
            .pattern = std.heap.c_allocator.dupe(u8, self.pattern) catch oom(),
            .re = self.re.clone(),
        };
    }
};

/// Ports `llama_grammar`'s `token_pos` (llama-grammar.h:142 @1579b0254).
const TokenPos = struct {
    token: llama.impl.llama_c.llama_token,
    start: usize,
    end: usize,
};

/// The `std::shared_ptr<const llama_grammar_rules>` a grammar and its clones
/// hold: the rules with an atomic count of their holders.
const SharedRules = struct {
    refs: std.atomic.Value(usize),
    /// Owned; never resized, so the stacks' pointers into it stay valid.
    rules: [][]llama.grammar.parser.Element,

    fn create(rules: [][]llama.grammar.parser.Element) *SharedRules {
        const r = std.heap.c_allocator.create(SharedRules) catch oom();
        r.* = .{ .refs = .init(1), .rules = rules };
        return r;
    }

    fn retain(self: *SharedRules) *SharedRules {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    fn release(self: *SharedRules) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        freeRules(self.rules);
        std.heap.c_allocator.destroy(self);
    }
};

/// Ports `llama_grammar` (llama-grammar.h:140 @1579b0254).
pub const Grammar = struct {
    vocab: ?*const llama.impl.llama_c.struct_llama_vocab,

    /// Shared with every clone.
    shared_rules: *SharedRules,
    stacks: Stacks,

    /// The tail of a UTF-8 sequence the last token left unfinished.
    partial_utf8: PartialUtf8,

    lazy: bool = false,
    awaiting_trigger: bool = false,
    trigger_buffer: std.ArrayList(u8) = .empty,
    trigger_buffer_positions: std.ArrayList(TokenPos) = .empty,
    trigger_tokens: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    trigger_patterns: std.ArrayList(TriggerPattern) = .empty,

    /// Token ids named by token rules, as sorted inclusive ranges. Char rules
    /// never match these tokens.
    opaque_tokens: std.ArrayList([2]u32) = .empty,

    fn rules(self: *const Grammar) []const []llama.grammar.parser.Element {
        return self.shared_rules.rules;
    }
};

fn freeRules(rules: [][]llama.grammar.parser.Element) void {
    for (rules) |r| std.heap.c_allocator.free(r);
    std.heap.c_allocator.free(rules);
}

/// Ports `llama_grammar_decode_utf8` (llama-grammar.cpp:37 @1579b0254).
///
/// Decodes `src_bytes` -- up to its first NUL, as the C++ reads it through
/// `c_str()` -- continuing any sequence `partial_start` left open.
///
/// Parameters:
/// - `src_bytes`: the text.
/// - `partial_start`: the unfinished sequence carried in.
/// - `out`: receives the code points and a terminating 0.
///
/// Return: the sequence left unfinished at the end.
pub fn decodeUtf8(src_bytes: []const u8, partial_start: PartialUtf8, out: *std.ArrayList(u32)) PartialUtf8 {
    const lookup = [_]c_int{ 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4 };
    out.clearRetainingCapacity();
    out.ensureTotalCapacity(std.heap.c_allocator, src_bytes.len + 1) catch oom();

    var pos: usize = 0;
    const at = struct {
        fn f(b: []const u8, p: usize) u8 {
            return if (p < b.len) b[p] else 0;
        }
    }.f;

    var value: u32 = partial_start.value;
    var n_remain: c_int = partial_start.n_remain;

    while (at(src_bytes, pos) != 0 and n_remain > 0) {
        const next_byte = at(src_bytes, pos);
        if ((next_byte >> 6) != 2) {
            out.append(std.heap.c_allocator, 0) catch oom();
            return .{ .value = 0, .n_remain = -1 };
        }
        value = (value << 6) + (next_byte & 0x3F);
        pos += 1;
        n_remain -= 1;
    }

    if (partial_start.n_remain > 0 and n_remain == 0) {
        out.append(std.heap.c_allocator, value) catch oom();
    }

    while (at(src_bytes, pos) != 0) {
        const first_byte = at(src_bytes, pos);
        const highbits = first_byte >> 4;
        n_remain = lookup[highbits] - 1;

        if (n_remain < 0) {
            out.clearRetainingCapacity();
            out.append(std.heap.c_allocator, 0) catch oom();
            return .{ .value = 0, .n_remain = n_remain };
        }

        const mask: u8 = @truncate((@as(u32, 1) << @intCast(7 - n_remain)) - 1);
        value = first_byte & mask;

        pos += 1;
        while (at(src_bytes, pos) != 0 and n_remain > 0) {
            value = (value << 6) + (at(src_bytes, pos) & 0x3F);
            pos += 1;
            n_remain -= 1;
        }
        if (n_remain == 0) {
            out.append(std.heap.c_allocator, value) catch oom();
        }
    }
    out.append(std.heap.c_allocator, 0) catch oom();

    return .{ .value = value, .n_remain = n_remain };
}

/// Ports `llama_grammar_is_end_of_sequence` (llama-grammar.cpp:826 @1579b0254).
fn isEndOfSequence(pos: ElemPtr) bool {
    return switch (pos[0].type) {
        .end, .alt => true,
        else => false,
    };
}

/// Ports `llama_grammar_match_char` (llama-grammar.cpp:836 @1579b0254).
///
/// Return: whether `chr` satisfies the char range at `pos_in`, and the
/// element after the range.
fn matchChar(pos_in: ElemPtr, chr: u32) struct { bool, ElemPtr } {
    var pos = pos_in;
    var found = false;
    const is_positive_char = pos[0].type == .char or pos[0].type == .char_any;

    llama.impl.assert(is_positive_char or pos[0].type == .char_not, src, 842, "is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT");

    while (true) {
        if (pos[1].type == .char_rng_upper) {
            found = found or (pos[0].value <= chr and chr <= pos[1].value);
            pos += 2;
        } else if (pos[0].type == .char_any) {
            found = true;
            pos += 1;
        } else {
            found = found or pos[0].value == chr;
            pos += 1;
        }
        if (pos[0].type != .char_alt) break;
    }

    return .{ found == is_positive_char, pos };
}

/// Ports `llama_grammar_match_partial_char` (llama-grammar.cpp:866 @1579b0254).
///
/// Return: whether some completion of `partial_utf8` could satisfy the range.
fn matchPartialChar(pos_in: ElemPtr, partial_utf8: PartialUtf8) bool {
    var pos = pos_in;
    const is_positive_char = pos[0].type == .char or pos[0].type == .char_any;
    llama.impl.assert(is_positive_char or pos[0].type == .char_not, src, 870, "is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT");

    const partial_value = partial_utf8.value;
    const n_remain = partial_utf8.n_remain;

    if (n_remain < 0 or (n_remain == 1 and partial_value < 2)) return false;

    const shift: u5 = @intCast(n_remain * 6);
    var low: u32 = partial_value << shift;
    const high: u32 = low | ((@as(u32, 1) << shift) - 1);

    if (low == 0) {
        if (n_remain == 2) {
            low = 1 << 11;
        } else if (n_remain == 3) {
            low = 1 << 16;
        }
    }

    while (true) {
        if (pos[1].type == .char_rng_upper) {
            if (pos[0].value <= high and low <= pos[1].value) return is_positive_char;
            pos += 2;
        } else if (pos[0].type == .char_any) {
            return true;
        } else {
            if (low <= pos[0].value and pos[0].value <= high) return is_positive_char;
            pos += 1;
        }
        if (pos[0].type != .char_alt) break;
    }

    return !is_positive_char;
}

/// Ports `llama_grammar_match_token` (llama-grammar.cpp:916 @1579b0254).
///
/// Return: whether `token` satisfies the token set at `pos_in` (regular or
/// inverse), and the element after the set.
fn matchToken(pos_in: ElemPtr, token: llama.impl.llama_c.llama_token) struct { bool, ElemPtr } {
    var pos = pos_in;
    const is_positive_token = pos[0].type == .token;

    llama.impl.assert(is_positive_token or pos[0].type == .token_not, src, 921, "is_positive_token || pos->type == LLAMA_GRETYPE_TOKEN_NOT");

    const id: u32 = @bitCast(token);

    var found = false;
    while (true) {
        if (pos[1].type == .token_rng_upper) {
            // inclusive range, e.g. <[1-5]>
            found = found or (pos[0].value <= id and id <= pos[1].value);
            pos += 2;
        } else {
            found = found or pos[0].value == id;
            pos += 1;
        }
        if (pos[0].type != .token_alt) break;
    }

    return .{ found == is_positive_token, pos };
}

/// Orders ranges as `std::pair<uint32_t, uint32_t>`'s `operator<` does.
fn rangeLessThan(_: void, a: [2]u32, b: [2]u32) bool {
    return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1]);
}

/// Ports `llama_grammar_opaque_tokens` (llama-grammar.cpp:941 @1579b0254):
/// every token id a token rule names, merged into sorted inclusive ranges.
///
/// Parameters:
/// - `rules`: the grammar's rules.
/// - `merged`: receives the ranges.
///
/// Return: nothing.
fn opaqueTokens(rules: []const []llama.grammar.parser.Element, merged: *std.ArrayList([2]u32)) void {
    var ranges: std.ArrayList([2]u32) = .empty;
    defer ranges.deinit(std.heap.c_allocator);
    for (rules) |rule| {
        for (0..rule.len) |i| {
            const ty = rule[i].type;
            if (ty == .token or ty == .token_not or ty == .token_alt) {
                const is_range = i + 1 < rule.len and rule[i + 1].type == .token_rng_upper;
                ranges.append(std.heap.c_allocator, .{ rule[i].value, if (is_range) rule[i + 1].value else rule[i].value }) catch oom();
            }
        }
    }
    // A pair sorts the same by any correct sort: equal pairs are identical.
    std.mem.sort([2]u32, ranges.items, {}, rangeLessThan);
    for (ranges.items) |r| {
        if (merged.items.len != 0 and @as(u64, r[0]) <= @as(u64, merged.items[merged.items.len - 1][1]) + 1) {
            const back = &merged.items[merged.items.len - 1];
            back[1] = @max(back[1], r[1]);
        } else {
            merged.append(std.heap.c_allocator, r) catch oom();
        }
    }
}

/// Ports `llama_grammar_is_opaque` (llama-grammar.cpp:964 @1579b0254).
///
/// Parameters:
/// - `grammar`: the grammar.
/// - `token`: the token.
///
/// Return: true if a token rule names the token; char rules do not match it.
pub fn isOpaque(grammar: *const Grammar, token: llama.impl.llama_c.llama_token) bool {
    const id: u32 = @bitCast(token);
    const ranges = grammar.opaque_tokens.items;
    // std::upper_bound(..., std::make_pair(id, UINT32_MAX))
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (rangeLessThan({}, .{ id, std.math.maxInt(u32) }, ranges[mid])) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo != 0 and ranges[lo - 1][1] >= id;
}

/// Hashes a stack by its pointers, for `advanceStack`'s `seen` set.
const StackSetCtx = struct {
    pub fn hash(_: StackSetCtx, k: []const ElemPtr) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(k));
    }
    pub fn eql(_: StackSetCtx, a: []const ElemPtr, b: []const ElemPtr) bool {
        return std.mem.eql(ElemPtr, a, b);
    }
};

/// Ports `llama_grammar_advance_stack` (llama-grammar.cpp:972 @1579b0254).
///
/// Expands `stack` through rule references until every resulting stack is
/// empty or has a terminal on top, appending the new ones to `new_stacks`.
fn advanceStack(rules: []const []llama.grammar.parser.Element, stack: []const ElemPtr, new_stacks: *Stacks) void {
    var todo: Stacks = .empty;
    defer freeStacks(&todo);
    todo.append(std.heap.c_allocator, copyStack(stack)) catch oom();

    var seen: std.HashMapUnmanaged([]const ElemPtr, void, StackSetCtx, 80) = .empty;
    defer {
        var it = seen.keyIterator();
        while (it.next()) |k| std.heap.c_allocator.free(k.*);
        seen.deinit(std.heap.c_allocator);
    }

    while (todo.items.len != 0) {
        var curr_stack = todo.pop().?;

        if (seen.contains(curr_stack.items)) {
            curr_stack.deinit(std.heap.c_allocator);
            continue;
        }
        const key = std.heap.c_allocator.dupe(ElemPtr, curr_stack.items) catch oom();
        seen.put(std.heap.c_allocator, key, {}) catch oom();

        if (curr_stack.items.len == 0) {
            if (!containsStack(new_stacks.items, curr_stack.items)) {
                new_stacks.append(std.heap.c_allocator, curr_stack) catch oom();
            } else {
                curr_stack.deinit(std.heap.c_allocator);
            }
            continue;
        }

        const pos = curr_stack.items[curr_stack.items.len - 1];

        switch (pos[0].type) {
            .rule_ref => {
                const rule_id: usize = pos[0].value;
                var subpos: ElemPtr = rules[rule_id].ptr;
                while (true) {
                    // The stack without its top...
                    var next_stack = copyStack(curr_stack.items[0 .. curr_stack.items.len - 1]);
                    if (!isEndOfSequence(pos + 1)) {
                        // ...then what follows the reference, if anything...
                        next_stack.append(std.heap.c_allocator, pos + 1) catch oom();
                    }
                    if (!isEndOfSequence(subpos)) {
                        // ...then this alternative, if it is non-empty.
                        next_stack.append(std.heap.c_allocator, subpos) catch oom();
                    }
                    todo.append(std.heap.c_allocator, next_stack) catch oom();
                    while (!isEndOfSequence(subpos)) subpos += 1;
                    if (subpos[0].type == .alt) {
                        subpos += 1;
                    } else {
                        break;
                    }
                }
                curr_stack.deinit(std.heap.c_allocator);
            },
            .char, .char_not, .char_any, .token, .token_not => {
                if (!containsStack(new_stacks.items, curr_stack.items)) {
                    new_stacks.append(std.heap.c_allocator, curr_stack) catch oom();
                } else {
                    curr_stack.deinit(std.heap.c_allocator);
                }
            },
            // end of alternate, middle of a char range or of a token set: a
            // stack is never left on those
            else => llama.impl.abort(src, 1050, "fatal error"),
        }
    }
}

/// Ports `llama_grammar_left_factor` (llama-grammar.cpp:1065 @1579b0254).
///
/// Left-factors rules to reduce redundant parallel stacks. When a rule has
/// four or more alternates sharing a common element prefix -- inline, or
/// across rules each alternate references alone -- the prefix is extracted
/// so the parser walks it once: `rule = prefix rule'`, with
/// `rule' = suffix_1 | suffix_2 | ...` appended as a new rule.
///
/// Parameters:
/// - `rules`: the rules, each ending in END; rules it replaces are freed and
///   new ones appended.
///
/// Return: nothing.
fn leftFactor(rules: *std.ArrayList([]llama.grammar.parser.Element)) void {
    const Elem = llama.grammar.parser.Element;
    const Alt = struct { rule_idx: usize, start: usize, end: usize };

    const n_rules_original = rules.items.len;

    var alt_ranges: std.ArrayList([2]usize) = .empty;
    defer alt_ranges.deinit(std.heap.c_allocator);
    var resolved: std.ArrayList(Alt) = .empty;
    defer resolved.deinit(std.heap.c_allocator);

    // Original rules factor at most once; generated rules do not resolve references.
    // Each new suffix removes a non-empty prefix.
    var changed = true;
    while (changed) {
        changed = false;
        const n_rules = rules.items.len;

        for (0..n_rules) |ri| {
            const rule = rules.items[ri];

            // Split rule into alternates
            alt_ranges.clearRetainingCapacity();
            var alt_start: usize = 0;
            for (0..rule.len) |j| {
                if (rule[j].type == .alt or rule[j].type == .end) {
                    alt_ranges.append(std.heap.c_allocator, .{ alt_start, j }) catch oom();
                    alt_start = j + 1;
                }
            }

            if (alt_ranges.items.len < 4) continue;

            // Resolve each alternate: a single RULE_REF to a one-alternate
            // rule stands for that rule's elements.
            resolved.clearRetainingCapacity();
            resolved.ensureTotalCapacity(std.heap.c_allocator, alt_ranges.items.len) catch oom();
            var all_single_refs = true;

            for (alt_ranges.items) |ar| {
                const astart = ar[0];
                const aend = ar[1];
                const len = aend - astart;
                // Resolving references in generated suffixes can expand recursive rules forever.
                if (ri < n_rules_original and len == 1 and rule[astart].type == .rule_ref) {
                    const ref_id: usize = rule[astart].value;
                    if (ref_id < rules.items.len) {
                        const ref_rule = rules.items[ref_id];
                        var ref_end: usize = 0;
                        for (0..ref_rule.len) |k| {
                            if (ref_rule[k].type == .alt or ref_rule[k].type == .end) {
                                ref_end = k;
                                break;
                            }
                        }
                        const single_alt = ref_rule[ref_end].type == .end;
                        if (single_alt) {
                            resolved.appendAssumeCapacity(.{ .rule_idx = ref_id, .start = 0, .end = ref_end });
                            continue;
                        }
                    }
                }
                all_single_refs = false;
                resolved.appendAssumeCapacity(.{ .rule_idx = ri, .start = astart, .end = aend });
            }

            if (!all_single_refs) {
                resolved.clearRetainingCapacity();
                for (alt_ranges.items) |ar| {
                    resolved.appendAssumeCapacity(.{ .rule_idx = ri, .start = ar[0], .end = ar[1] });
                }
            }

            var prefix_len: usize = 0;
            var prefix_match = true;
            while (prefix_match) {
                const first = resolved.items[0];
                if (first.start + prefix_len >= first.end) break;
                const ref_elem = rules.items[first.rule_idx][first.start + prefix_len];

                for (resolved.items[1..]) |alt| {
                    if (alt.start + prefix_len >= alt.end) {
                        prefix_match = false;
                        break;
                    }
                    const e = rules.items[alt.rule_idx][alt.start + prefix_len];
                    if (!(e.type == ref_elem.type and e.value == ref_elem.value)) {
                        prefix_match = false;
                        break;
                    }
                }
                if (prefix_match) prefix_len += 1;
            }

            // Keep the prefix boundary outside character classes.
            for (resolved.items) |alt| {
                const r = rules.items[alt.rule_idx];
                while (prefix_len > 0) {
                    const ty = r[alt.start + prefix_len].type;
                    if (ty != .char_alt and ty != .char_rng_upper) break;
                    prefix_len -= 1;
                }
            }
            if (prefix_len == 0) continue;

            const suffix_choice_id: u32 = @intCast(rules.items.len);
            var suffix_choice: std.ArrayList(Elem) = .empty;

            for (resolved.items, 0..) |alt, ai| {
                if (ai > 0) {
                    suffix_choice.append(std.heap.c_allocator, .{ .type = .alt, .value = 0 }) catch oom();
                }
                suffix_choice.appendSlice(std.heap.c_allocator, rules.items[alt.rule_idx][alt.start + prefix_len .. alt.end]) catch oom();
            }
            suffix_choice.append(std.heap.c_allocator, .{ .type = .end, .value = 0 }) catch oom();

            var new_rule: std.ArrayList(Elem) = .empty;
            const first = resolved.items[0];
            new_rule.appendSlice(std.heap.c_allocator, rules.items[first.rule_idx][first.start .. first.start + prefix_len]) catch oom();
            new_rule.append(std.heap.c_allocator, .{ .type = .rule_ref, .value = suffix_choice_id }) catch oom();
            new_rule.append(std.heap.c_allocator, .{ .type = .end, .value = 0 }) catch oom();

            rules.append(std.heap.c_allocator, suffix_choice.toOwnedSlice(std.heap.c_allocator) catch oom()) catch oom();
            std.heap.c_allocator.free(rules.items[ri]);
            rules.items[ri] = new_rule.toOwnedSlice(std.heap.c_allocator) catch oom();
            changed = true;
        }
    }
}

/// Ports `llama_grammar_detect_left_recursion` (llama-grammar.cpp:1209 @1579b0254).
///
/// Return: whether the rule is left-recursive, or `error.TooDeep` where the
/// C++ throws "grammar rules are chained more than 256 levels deep".
fn detectLeftRecursion(rules: []const []llama.grammar.parser.Element, rule_index: usize, rules_visited: []bool, rules_in_progress: []bool, rules_may_be_empty: []bool, depth: u32) error{TooDeep}!bool {
    if (rules_in_progress[rule_index]) return true;
    if (depth > llama.grammar.parser.GRAMMAR_RECURSIVE_LIMIT) return error.TooDeep;

    rules_in_progress[rule_index] = true;

    const rule = rules[rule_index];

    // Can the rule produce the empty string?
    var at_rule_start = true;
    for (0..rule.len) |i| {
        if (isEndOfSequence(rule[i..].ptr)) {
            if (at_rule_start) {
                rules_may_be_empty[rule_index] = true;
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }

    // Recurse into the leftmost non-terminals, and the next one while the
    // previous may be empty.
    var recurse_into_nonterminal = true;
    for (0..rule.len) |i| {
        if (rule[i].type == .rule_ref and recurse_into_nonterminal) {
            if (try detectLeftRecursion(rules, rule[i].value, rules_visited, rules_in_progress, rules_may_be_empty, depth + 1)) {
                return true;
            }
            if (!rules_may_be_empty[rule[i].value]) {
                recurse_into_nonterminal = false;
            }
        } else if (isEndOfSequence(rule[i..].ptr)) {
            recurse_into_nonterminal = true;
        } else {
            recurse_into_nonterminal = false;
        }
    }

    rules_in_progress[rule_index] = false;
    rules_visited[rule_index] = true;

    return false;
}

/// Ports `llama_grammar_accept_chr` (llama-grammar.cpp:1274 @1579b0254).
fn acceptChr(g: *Grammar, stack: []const ElemPtr, chr: u32, new_stacks: *Stacks) void {
    if (stack.len == 0) return;

    const pos = stack[stack.len - 1];

    // A token rule is not advanced by characters.
    if (pos[0].type == .token or pos[0].type == .token_not) return;

    const matched, const next = matchChar(pos, chr);
    if (matched) {
        var new_stack = copyStack(stack[0 .. stack.len - 1]);
        defer new_stack.deinit(std.heap.c_allocator);
        if (!isEndOfSequence(next)) {
            new_stack.append(std.heap.c_allocator, next) catch oom();
        }
        advanceStack(g.rules(), new_stack.items, new_stacks);
    }
}

/// Ports `llama_grammar_reject_step` (llama-grammar.cpp:1313 @1579b0254):
/// checks the code point at `depth` of each candidate (an index into
/// `candidates`) against the stack.
///
/// Parameters:
/// - `cur`: the indices of the candidates to check.
/// - `rejects`: receives those the stack rejects here.
/// - `next`: receives those that matched.
/// - `next_stacks`: receives the stacks that follow.
///
/// Return: true when some may match, so `next` and `next_stacks` are to be
/// walked at the next code point.
fn rejectStep(
    rules: []const []llama.grammar.parser.Element,
    stack: []const ElemPtr,
    candidates: []const Candidate,
    depth: usize,
    cur: []const u32,
    rejects: *std.ArrayList(u32),
    next: *std.ArrayList(u32),
    next_stacks: *Stacks,
) bool {
    rejects.ensureTotalCapacity(std.heap.c_allocator, cur.len) catch oom();

    if (stack.len == 0) {
        for (cur) |i| {
            const tok = candidates[i];
            if (tok.code_points[depth] != 0 or tok.partial_utf8.n_remain != 0) {
                rejects.appendAssumeCapacity(i);
            }
        }
        return false;
    }

    const stack_pos = stack[stack.len - 1];

    // A token rule on top: only the token id matters.
    if (stack_pos[0].type == .token or stack_pos[0].type == .token_not) {
        for (cur) |i| {
            const tok = candidates[i];
            if (depth > 0) {
                // Char rules already consumed part of this token, so it cannot
                // match by id: accept it only if they consumed all of it and
                // did not end in a partial sequence.
                if (tok.code_points[depth] != 0 or tok.partial_utf8.n_remain != 0) {
                    rejects.appendAssumeCapacity(i);
                }
            } else if (tok.partial_utf8.n_remain < 0 or !matchToken(stack_pos, tok.id)[0]) {
                rejects.appendAssumeCapacity(i);
            }
        }
        return false;
    }

    next.ensureTotalCapacity(std.heap.c_allocator, cur.len) catch oom();

    for (cur) |i| {
        const tok = candidates[i];
        if (tok.opaque_) {
            // a token named by a token rule only matches token rules
            rejects.appendAssumeCapacity(i);
        } else if (tok.code_points[depth] == 0) {
            if (tok.partial_utf8.n_remain != 0 and !matchPartialChar(stack_pos, tok.partial_utf8)) {
                rejects.appendAssumeCapacity(i);
            }
        } else if (matchChar(stack_pos, tok.code_points[depth])[0]) {
            next.appendAssumeCapacity(i);
        } else {
            rejects.appendAssumeCapacity(i);
        }
    }

    const stack_pos_after = matchChar(stack_pos, 0)[1];

    var stack_after = copyStack(stack[0 .. stack.len - 1]);
    defer stack_after.deinit(std.heap.c_allocator);
    if (!isEndOfSequence(stack_pos_after)) {
        stack_after.append(std.heap.c_allocator, stack_pos_after) catch oom();
    }
    advanceStack(rules, stack_after.items, next_stacks);

    return true;
}

/// One level of `rejectCandidates`, which checks the candidates that reach
/// its code point against its stacks in turn: `level` in
/// `llama_grammar_reject_candidates`.
const RejectLevel = struct {
    stacks: []const Stack,
    /// The stacks this level owns; the first level's are the caller's.
    owned: Stacks = .empty,
    /// The stack in progress.
    i: usize = 0,
    /// The candidates rejected by `stacks[0..i]`.
    cur: std.ArrayList(u32),
    /// The rejects of `stacks[i]` at this code point.
    rejects: std.ArrayList(u32) = .empty,

    fn deinit(self: *RejectLevel) void {
        freeStacks(&self.owned);
        self.cur.deinit(std.heap.c_allocator);
        self.rejects.deinit(std.heap.c_allocator);
    }
};

/// Ports `llama_grammar_reject_candidates` (llama-grammar.cpp:1388 @1579b0254):
/// the candidates no stack accepts, each stack narrowing the rejects of the
/// previous one. No recursion: a level per code point, and a token from the
/// GGUF can be long.
///
/// `llama_grammar_reject_candidates_for_stack` (llama-grammar.cpp:1448
/// @1579b0254) is this over one stack and serves upstream's tests, which this
/// project does not build; it is not ported.
///
/// Return: the candidates no stack accepts; owned by the caller.
fn rejectCandidates(rules: []const []llama.grammar.parser.Element, stacks: []const Stack, candidates: []const Candidate) std.ArrayList(Candidate) {
    llama.impl.assert(stacks.len != 0, src, 1392, "!stacks.empty()");

    var all: std.ArrayList(u32) = .empty;
    all.ensureTotalCapacity(std.heap.c_allocator, candidates.len) catch oom();
    for (0..candidates.len) |i| all.appendAssumeCapacity(@intCast(i));

    var levels: std.ArrayList(RejectLevel) = .empty;
    defer {
        for (levels.items) |*lv| lv.deinit();
        levels.deinit(std.heap.c_allocator);
    }
    levels.append(std.heap.c_allocator, .{ .stacks = stacks, .cur = all }) catch oom();

    while (true) {
        const lv = &levels.items[levels.items.len - 1];

        if (lv.i == lv.stacks.len or lv.cur.items.len == 0) {
            if (levels.items.len == 1) break;
            // the rejects at the next code point belong to stacks[i] of the
            // parent level
            const parent = &levels.items[levels.items.len - 2];
            parent.rejects.appendSlice(std.heap.c_allocator, lv.cur.items) catch oom();
            lv.deinit();
            levels.items.len -= 1;
            parent.cur.deinit(std.heap.c_allocator);
            parent.cur = parent.rejects;
            parent.rejects = .empty;
            parent.i += 1;
            continue;
        }

        var rejects: std.ArrayList(u32) = .empty;
        var next: std.ArrayList(u32) = .empty;
        var next_stacks: Stacks = .empty;

        if (!rejectStep(rules, lv.stacks[lv.i].items, candidates, levels.items.len - 1, lv.cur.items, &rejects, &next, &next_stacks)) {
            next.deinit(std.heap.c_allocator);
            lv.cur.deinit(std.heap.c_allocator);
            lv.cur = rejects;
            lv.i += 1;
            continue;
        }

        llama.impl.assert(next_stacks.items.len != 0, src, 1435, "!next_stacks.empty()");
        lv.rejects.deinit(std.heap.c_allocator);
        lv.rejects = rejects;
        levels.append(std.heap.c_allocator, .{ .stacks = next_stacks.items, .owned = next_stacks, .cur = next }) catch oom();
    }

    var rejects: std.ArrayList(Candidate) = .empty;
    rejects.ensureTotalCapacity(std.heap.c_allocator, levels.items[0].cur.items.len) catch oom();
    for (levels.items[0].cur.items) |i| rejects.appendAssumeCapacity(candidates[i]);
    return rejects;
}

/// Ports the grammar-text overload of `llama_grammar_init_impl`
/// (llama-grammar.cpp:1550 @1579b0254).
///
/// Parameters:
/// - `vocab`: the vocabulary; borrowed for the grammar's lifetime.
/// - `grammar_str`: the GBNF text.
/// - `grammar_root`: the start symbol.
/// - `lazy`: wait for a trigger before constraining.
/// - `trigger_patterns`: regexes, compiled with ECMAScript semantics; an
///   invalid one terminates, as the C++'s `std::regex` constructor throws.
/// - `trigger_tokens`: tokens that trigger immediately.
///
/// Return: the grammar, or null after logging why it could not be built.
pub fn initImpl(
    vocab: ?*const llama.impl.llama_c.struct_llama_vocab,
    grammar_str: [*:0]const u8,
    grammar_root: [*:0]const u8,
    lazy: bool,
    trigger_patterns: []const [*:0]const u8,
    trigger_tokens: []const llama.impl.llama_c.llama_token,
) ?*Grammar {
    var p = llama.grammar.parser.Parser.init(vocab);
    defer p.deinit();

    if (!p.parse(grammar_str) or p.rules.items.len == 0) {
        llama.impl.logError("failed to parse grammar\n", .{});
        return null;
    }

    const start_rule_index: usize = p.symbol_ids.get(std.mem.span(grammar_root)) orelse {
        llama.impl.logError("grammar does not contain a '%s' symbol\n", .{grammar_root});
        return null;
    };

    const n_rules = p.rules.items.len;

    // Copy each rule up to its END, then END.
    var rules_list: std.ArrayList([]llama.grammar.parser.Element) = .empty;
    rules_list.ensureTotalCapacity(std.heap.c_allocator, n_rules) catch oom();
    for (p.rules.items) |r| {
        var n: usize = 0;
        while (r.items[n].type != .end) n += 1;
        const copy = std.heap.c_allocator.alloc(llama.grammar.parser.Element, n + 1) catch oom();
        @memcpy(copy[0..n], r.items[0..n]);
        copy[n] = .{ .type = .end, .value = 0 };
        rules_list.appendAssumeCapacity(copy);
    }

    // Left-factor rules to reduce redundant parallel stacks.
    leftFactor(&rules_list);
    const vec_rules = rules_list.toOwnedSlice(std.heap.c_allocator) catch oom();

    // Left recursion would make `advanceStack` loop (post-factoring rule count).
    {
        const n_rules_total = vec_rules.len;
        const rules_visited = std.heap.c_allocator.alloc(bool, n_rules_total) catch oom();
        defer std.heap.c_allocator.free(rules_visited);
        const rules_in_progress = std.heap.c_allocator.alloc(bool, n_rules_total) catch oom();
        defer std.heap.c_allocator.free(rules_in_progress);
        const rules_may_be_empty = std.heap.c_allocator.alloc(bool, n_rules_total) catch oom();
        defer std.heap.c_allocator.free(rules_may_be_empty);
        @memset(rules_visited, false);
        @memset(rules_in_progress, false);
        @memset(rules_may_be_empty, false);
        for (0..n_rules_total) |i| {
            if (rules_visited[i]) continue;
            const recursive = detectLeftRecursion(vec_rules, i, rules_visited, rules_in_progress, rules_may_be_empty, 0) catch {
                llama.impl.logError("unsupported grammar: %s\n", .{std.fmt.comptimePrint("grammar rules are chained more than {d} levels deep", .{llama.grammar.parser.GRAMMAR_RECURSIVE_LIMIT}).ptr});
                freeRules(vec_rules);
                return null;
            };
            if (recursive) {
                llama.impl.logError("unsupported grammar, left recursion detected for nonterminal at index %zu\n", .{i});
                freeRules(vec_rules);
                return null;
            }
        }
    }

    // One initial stack per alternative of the start rule.
    var stacks: Stacks = .empty;
    var pos: ElemPtr = vec_rules[start_rule_index].ptr;
    while (true) {
        var stack: Stack = .empty;
        defer stack.deinit(std.heap.c_allocator);
        if (!isEndOfSequence(pos)) {
            stack.append(std.heap.c_allocator, pos) catch oom();
        }
        advanceStack(vec_rules, stack.items, &stacks);
        while (!isEndOfSequence(pos)) pos += 1;
        if (pos[0].type == .alt) {
            pos += 1;
        } else {
            break;
        }
    }

    var opaque_tokens: std.ArrayList([2]u32) = .empty;
    opaqueTokens(vec_rules, &opaque_tokens);

    const g = std.heap.c_allocator.create(Grammar) catch oom();
    g.* = .{
        .vocab = vocab,
        .shared_rules = SharedRules.create(vec_rules),
        .stacks = stacks,
        .partial_utf8 = .{},
        .lazy = lazy,
        .awaiting_trigger = lazy,
        .opaque_tokens = opaque_tokens,
    };
    g.trigger_tokens.appendSlice(std.heap.c_allocator, trigger_tokens) catch oom();
    for (trigger_patterns) |pat| {
        const text = std.mem.span(pat);
        const re = llama.regex.Regex.compile(text) catch |err| llama.regex.throwRegexError(err);
        g.trigger_patterns.append(std.heap.c_allocator, .{
            .pattern = std.heap.c_allocator.dupe(u8, text) catch oom(),
            .re = re,
        }) catch oom();
    }
    return g;
}

/// Ports `llama_grammar_free_impl` (llama-grammar.cpp:1668 @1579b0254).
///
/// Parameters:
/// - `g`: the grammar, or null.
///
/// Return: nothing.
pub fn freeImpl(g: ?*Grammar) void {
    const grammar = g orelse return;
    grammar.shared_rules.release();
    freeStacks(&grammar.stacks);
    grammar.trigger_buffer.deinit(std.heap.c_allocator);
    grammar.trigger_buffer_positions.deinit(std.heap.c_allocator);
    grammar.trigger_tokens.deinit(std.heap.c_allocator);
    for (grammar.trigger_patterns.items) |*tp| tp.deinit();
    grammar.trigger_patterns.deinit(std.heap.c_allocator);
    grammar.opaque_tokens.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(grammar);
}

/// Ports `llama_grammar_clone_impl` (llama-grammar.cpp:1676 @1579b0254).
///
/// The copy constructor: the rules are shared, so the stacks' pointers stay
/// valid in the copy; everything else is copied.
///
/// Parameters:
/// - `grammar`: the grammar to copy.
///
/// Return: the copy, freed with `freeImpl`.
pub fn cloneImpl(grammar: *const Grammar) *Grammar {
    var stacks: Stacks = .empty;
    stacks.ensureTotalCapacity(std.heap.c_allocator, grammar.stacks.items.len) catch oom();
    for (grammar.stacks.items) |st| stacks.appendAssumeCapacity(copyStack(st.items));

    const result = std.heap.c_allocator.create(Grammar) catch oom();
    result.* = .{
        .vocab = grammar.vocab,
        .shared_rules = grammar.shared_rules.retain(),
        .stacks = stacks,
        .partial_utf8 = grammar.partial_utf8,
        .lazy = grammar.lazy,
        .awaiting_trigger = grammar.awaiting_trigger,
    };
    result.trigger_buffer.appendSlice(std.heap.c_allocator, grammar.trigger_buffer.items) catch oom();
    result.trigger_buffer_positions.appendSlice(std.heap.c_allocator, grammar.trigger_buffer_positions.items) catch oom();
    result.trigger_tokens.appendSlice(std.heap.c_allocator, grammar.trigger_tokens.items) catch oom();
    for (grammar.trigger_patterns.items) |*tp| {
        result.trigger_patterns.append(std.heap.c_allocator, tp.clone()) catch oom();
    }
    result.opaque_tokens.appendSlice(std.heap.c_allocator, grammar.opaque_tokens.items) catch oom();
    return result;
}

/// `vocab->token_to_piece(id)`: the cached piece, which the C API returns
/// with `lstrip = 0, special = true`.
fn tokenToPiece(vocab: ?*const llama.impl.llama_c.struct_llama_vocab, token: llama.impl.llama_c.llama_token, buf: *std.ArrayList(u8)) []const u8 {
    if (buf.items.len < 64) buf.resize(std.heap.c_allocator, 64) catch oom();
    var n = llama.api.vocab.llama_token_to_piece(vocab, token, buf.items.ptr, @intCast(buf.items.len), 0, true);
    if (n < 0) {
        buf.resize(std.heap.c_allocator, @intCast(-n)) catch oom();
        n = llama.api.vocab.llama_token_to_piece(vocab, token, buf.items.ptr, @intCast(buf.items.len), 0, true);
    }
    return buf.items[0..@intCast(n)];
}

/// Ports `llama_grammar_apply_impl` (llama-grammar.cpp:1680 @1579b0254).
///
/// Sets every candidate the grammar cannot continue with to -inf. EOG is
/// allowed only when some stack is complete.
///
/// Parameters:
/// - `grammar`: the grammar.
/// - `cur_p`: the candidates.
///
/// Return: nothing.
pub fn applyImpl(grammar: *const Grammar, cur_p: *llama.impl.llama_c.llama_token_data_array) void {
    llama.impl.assert(grammar.vocab != null, src, 1681, "grammar.vocab != nullptr");

    if (grammar.awaiting_trigger) return;

    var allow_eog = false;
    for (grammar.stacks.items) |s| {
        if (s.items.len == 0) {
            allow_eog = true;
            break;
        }
    }

    // Each decoded piece is its own allocation, so the candidates' pointers
    // into them stay valid as more are added.
    var candidates_decoded: std.ArrayList(std.ArrayList(u32)) = .empty;
    defer {
        for (candidates_decoded.items) |*d| d.deinit(std.heap.c_allocator);
        candidates_decoded.deinit(std.heap.c_allocator);
    }
    candidates_decoded.ensureTotalCapacity(std.heap.c_allocator, cur_p.size) catch oom();

    var candidates_grammar: std.ArrayList(Candidate) = .empty;
    defer candidates_grammar.deinit(std.heap.c_allocator);
    candidates_grammar.ensureTotalCapacity(std.heap.c_allocator, cur_p.size) catch oom();

    var piece_buf: std.ArrayList(u8) = .empty;
    defer piece_buf.deinit(std.heap.c_allocator);

    for (0..cur_p.size) |i| {
        const id = cur_p.data[i].id;
        const piece = tokenToPiece(grammar.vocab, id, &piece_buf);

        if (llama.api.vocab.llama_vocab_is_eog(grammar.vocab, id)) {
            if (!allow_eog) cur_p.data[i].logit = -std.math.inf(f32);
        } else if (piece.len == 0 or piece[0] == 0) {
            cur_p.data[i].logit = -std.math.inf(f32);
        } else {
            var decoded: std.ArrayList(u32) = .empty;
            const partial = decodeUtf8(piece, grammar.partial_utf8, &decoded);
            candidates_decoded.appendAssumeCapacity(decoded);
            candidates_grammar.appendAssumeCapacity(.{
                .index = i,
                .code_points = candidates_decoded.items[candidates_decoded.items.len - 1].items.ptr,
                .partial_utf8 = partial,
                .id = id,
                .opaque_ = isOpaque(grammar, id),
            });
        }
    }

    var rejects = rejectCandidates(grammar.rules(), grammar.stacks.items, candidates_grammar.items);
    defer rejects.deinit(std.heap.c_allocator);
    for (rejects.items) |reject| {
        cur_p.data[reject.index].logit = -std.math.inf(f32);
    }
}

/// Ports `llama_grammar_accept_impl` (llama-grammar.cpp:1724 @1579b0254).
///
/// While a lazy grammar waits, tokens are buffered; a trigger token, or a
/// trigger pattern matching the buffer, starts it, replaying the buffered
/// text from where the match says the grammar begins.
///
/// Parameters:
/// - `grammar`: the grammar.
/// - `token`: the token chosen.
///
/// Return: nothing.
pub fn acceptImpl(grammar: *Grammar, token: llama.impl.llama_c.llama_token) void {
    llama.impl.assert(grammar.vocab != null, src, 1725, "grammar.vocab != nullptr");

    var piece_buf: std.ArrayList(u8) = .empty;
    defer piece_buf.deinit(std.heap.c_allocator);
    const piece = tokenToPiece(grammar.vocab, token, &piece_buf);

    if (grammar.awaiting_trigger) {
        if (std.mem.findScalar(llama.impl.llama_c.llama_token, grammar.trigger_tokens.items, token) != null) {
            grammar.awaiting_trigger = false;
            grammar.trigger_buffer.clearRetainingCapacity();
            acceptToken(grammar, token, piece);
            const z = std.heap.c_allocator.dupeSentinel(u8, piece, 0) catch oom();
            defer std.heap.c_allocator.free(z);
            llama.impl.logDebug("Grammar triggered on token %u (`%s`)", .{ @as(c_uint, @bitCast(token)), z.ptr });
            return;
        } else {
            const start_pos = grammar.trigger_buffer.items.len;
            grammar.trigger_buffer_positions.append(std.heap.c_allocator, .{ .token = token, .start = start_pos, .end = start_pos + piece.len }) catch oom();
            grammar.trigger_buffer.appendSlice(std.heap.c_allocator, piece) catch oom();

            for (grammar.trigger_patterns.items) |*trigger_pattern| {
                if (trigger_pattern.find(grammar.trigger_buffer.items)) |start| {
                    grammar.awaiting_trigger = false;

                    // Replay the tokens that overlap [start, end).
                    for (grammar.trigger_buffer_positions.items) |tp| {
                        if (tp.end <= start) continue;

                        const piece_start = if (tp.start < start) start else tp.start;
                        const piece_len = tp.end - piece_start;
                        const tok_piece = std.heap.c_allocator.dupe(u8, grammar.trigger_buffer.items[piece_start .. piece_start + piece_len]) catch oom();
                        defer std.heap.c_allocator.free(tok_piece);
                        acceptToken(grammar, tp.token, tok_piece);
                    }

                    const constrained_str = std.heap.c_allocator.dupeSentinel(u8, grammar.trigger_buffer.items[start..], 0) catch oom();
                    defer std.heap.c_allocator.free(constrained_str);
                    grammar.trigger_buffer.clearRetainingCapacity();
                    grammar.trigger_buffer_positions.clearRetainingCapacity();
                    llama.impl.logDebug("Grammar triggered on regex: '%s'\n", .{constrained_str.ptr});
                    return;
                }
            }
            const z = std.heap.c_allocator.dupeSentinel(u8, piece, 0) catch oom();
            defer std.heap.c_allocator.free(z);
            llama.impl.logDebug("Grammar still awaiting trigger after token %d (`%s`)\n", .{ token, z.ptr });
            return;
        }
    }

    if (llama.api.vocab.llama_vocab_is_eog(grammar.vocab, token)) {
        for (grammar.stacks.items) |s| {
            if (s.items.len == 0) return;
        }
        llama.impl.abort(src, 1777, "fatal error");
    }

    acceptToken(grammar, token, piece);
}

/// Ports `llama_grammar_accept_token` (llama-grammar.cpp:1798 @1579b0254).
///
/// Advances every stack over `piece` (or over the token itself, for a token
/// rule on top) and keeps the distinct survivors.
///
/// Parameters:
/// - `grammar`: the grammar.
/// - `token`: the token.
/// - `piece`: its text, possibly a suffix of it when replaying a trigger.
///
/// Return: nothing; terminates if no stack survives.
pub fn acceptToken(grammar: *Grammar, token: llama.impl.llama_c.llama_token, piece: []const u8) void {
    var code_points: std.ArrayList(u32) = .empty;
    defer code_points.deinit(std.heap.c_allocator);
    const partial = decodeUtf8(piece, grammar.partial_utf8, &code_points);

    // The mask rejects a piece that does not continue a partial character, so
    // accepting one has to fail too.
    if (partial.n_remain < 0) {
        var msg: std.ArrayList(u8) = .empty;
        defer msg.deinit(std.heap.c_allocator);
        msg.print(std.heap.c_allocator, "Invalid UTF-8 continuation in piece: {s} ({d})", .{ piece, token }) catch oom();
        llama.impl.throwRuntime(src, 1802, msg.items);
    }

    const is_opaque = isOpaque(grammar, token);

    var stacks_new: Stacks = .empty;
    stacks_new.ensureTotalCapacity(std.heap.c_allocator, grammar.stacks.items.len) catch oom();

    for (grammar.stacks.items) |stack| {
        if (stack.items.len == 0) continue;

        const pos = stack.items[stack.items.len - 1];

        if (pos[0].type == .token or pos[0].type == .token_not) {
            const matched, const next = matchToken(pos, token);
            if (matched) {
                var new_stack = copyStack(stack.items[0 .. stack.items.len - 1]);
                defer new_stack.deinit(std.heap.c_allocator);
                if (!isEndOfSequence(next)) {
                    new_stack.append(std.heap.c_allocator, next) catch oom();
                }
                advanceStack(grammar.rules(), new_stack.items, &stacks_new);
            }
        } else if (!is_opaque) {
            var current_stacks: Stacks = .empty;
            defer freeStacks(&current_stacks);
            current_stacks.append(std.heap.c_allocator, copyStack(stack.items)) catch oom();

            for (code_points.items[0 .. code_points.items.len - 1]) |cp| {
                var next_stacks: Stacks = .empty;

                for (current_stacks.items) |cur_stack| {
                    acceptChr(grammar, cur_stack.items, cp, &next_stacks);
                }

                freeStacks(&current_stacks);
                current_stacks = next_stacks;
                if (current_stacks.items.len == 0) break;
            }

            for (current_stacks.items) |surviving| {
                if (!containsStack(stacks_new.items, surviving.items)) {
                    stacks_new.append(std.heap.c_allocator, copyStack(surviving.items)) catch oom();
                }
            }
        }
    }

    freeStacks(&grammar.stacks);
    grammar.stacks = stacks_new;
    grammar.partial_utf8 = partial;

    if (grammar.stacks.items.len == 0) {
        var msg: std.ArrayList(u8) = .empty;
        defer msg.deinit(std.heap.c_allocator);
        msg.print(std.heap.c_allocator, "Unexpected empty grammar stack after accepting piece: {s} ({d})", .{ piece, token }) catch oom();
        llama.impl.throwRuntime(src, 1854, msg.items);
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "decoding carries an unfinished sequence into the next piece" {
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(std.heap.c_allocator);
    // "é" is C3 A9; split across two pieces.
    const p1 = decodeUtf8("a\xC3", .{}, &out);
    try std.testing.expectEqual(@as(c_int, 1), p1.n_remain);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 0 }, out.items);
    const p2 = decodeUtf8("\xA9b", p1, &out);
    try std.testing.expectEqual(@as(c_int, 0), p2.n_remain);
    try std.testing.expectEqualSlices(u32, &.{ 0xE9, 'b', 0 }, out.items);
}

test "a token set matches its ids and ranges, inverted for token_not" {
    const E = llama.grammar.parser.Element;
    const set = [_]E{ .{ .type = .token, .value = 1 }, .{ .type = .token_rng_upper, .value = 5 }, .{ .type = .token_alt, .value = 9 }, .{ .type = .end, .value = 0 } };
    for ([_]i32{ 1, 3, 5, 9 }) |id| {
        const ok, const next = matchToken(&set, id);
        try std.testing.expect(ok);
        try std.testing.expectEqual(@as(ElemPtr, set[3..].ptr), next);
    }
    try std.testing.expect(!matchToken(&set, 6)[0]);
    const inv = [_]E{ .{ .type = .token_not, .value = 7 }, .{ .type = .end, .value = 0 } };
    try std.testing.expect(matchToken(&inv, 6)[0]);
    try std.testing.expect(!matchToken(&inv, 7)[0]);
}

test "opaque token ranges merge and are found by upper bound" {
    const E = llama.grammar.parser.Element;
    var r0 = [_]E{ .{ .type = .token, .value = 10 }, .{ .type = .token_rng_upper, .value = 12 }, .{ .type = .token_alt, .value = 13 }, .{ .type = .end, .value = 0 } };
    var r1 = [_]E{ .{ .type = .token_not, .value = 3 }, .{ .type = .end, .value = 0 } };
    const rules = [_][]E{ &r0, &r1 };
    var g: Grammar = undefined;
    g.opaque_tokens = .empty;
    defer g.opaque_tokens.deinit(std.heap.c_allocator);
    opaqueTokens(&rules, &g.opaque_tokens);
    try std.testing.expectEqualSlices([2]u32, &.{ .{ 3, 3 }, .{ 10, 13 } }, g.opaque_tokens.items);
    try std.testing.expect(isOpaque(&g, 3));
    try std.testing.expect(isOpaque(&g, 11));
    try std.testing.expect(!isOpaque(&g, 4));
    try std.testing.expect(!isOpaque(&g, 14));
}

test "four alternates with a common prefix are left-factored" {
    var p = llama.grammar.parser.Parser.init(null);
    defer p.deinit();
    try std.testing.expect(p.parse("root ::= \"ab1\" | \"ab2\" | \"ab3\" | \"ab4\""));
    var rules: std.ArrayList([]llama.grammar.parser.Element) = .empty;
    for (p.rules.items) |r| rules.append(std.heap.c_allocator, std.heap.c_allocator.dupe(llama.grammar.parser.Element, r.items) catch unreachable) catch unreachable;
    leftFactor(&rules);
    const owned = rules.toOwnedSlice(std.heap.c_allocator) catch unreachable;
    defer freeRules(owned);
    try std.testing.expectEqual(@as(usize, 2), owned.len);
    // root = "ab" root', root' = "1" | "2" | "3" | "4"
    try std.testing.expectEqual(@as(usize, 4), owned[0].len);
    try std.testing.expectEqual(@as(u32, 'a'), owned[0][0].value);
    try std.testing.expectEqual(@as(u32, 'b'), owned[0][1].value);
    try std.testing.expectEqual(llama.grammar.parser.GreType.rule_ref, owned[0][2].type);
    try std.testing.expectEqual(@as(u32, 1), owned[0][2].value);
    try std.testing.expectEqual(@as(usize, 8), owned[1].len);
}
