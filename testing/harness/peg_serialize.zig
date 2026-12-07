//! A PEG arena as JSON, for comparing two arenas in `make peg-diff` and
//! `make chat-parse-diff`.
//!
//! **Not a port.** Upstream's `common_peg_arena` once serialized itself with
//! `save` (peg-parser.cpp) so a chat template's parser could travel as a
//! string; it no longer does, and the port has no serializer (`cli/peg/`).
//! The gates compare whole arenas, so this keeps that form, and
//! `harness_peg_save` in `testing/harness/peg_rec.h` writes the same for upstream's
//! arena through its public members. Changes from the old form: the rule
//! map, whose libc++ iteration order no caller can see any more, is written
//! sorted by name; the parsers added since (`token`, `token_not`, the
//! `until` branches, a rule's start and rest) are written member by member,
//! an `until`'s matcher left out, as it is built from its delimiters.

const std = @import("std");
const json = @import("json");
const peg = @import("peg");

fn je(e: json.Error) peg.errors.Error {
    return peg.errors.fromJson(e);
}

fn str(gpa: std.mem.Allocator, s: []const u8) peg.errors.Error!json.Value {
    return json.Value.initString(gpa, s) catch |e| je(e);
}

fn put(gpa: std.mem.Allocator, o: *json.Value, key: []const u8, v: json.Value) peg.errors.Error!void {
    var val = v;
    o.set(gpa, key, val) catch |e| {
        val.deinit(gpa);
        return je(e);
    };
}

fn idArray(gpa: std.mem.Allocator, ids: []const peg.arena.ParserId) peg.errors.Error!json.Value {
    var arr = json.Value.emptyArray();
    errdefer arr.deinit(gpa);
    for (ids) |id| arr.pushBack(gpa, .{ .number_unsigned = id }) catch |e| return je(e);
    return arr;
}

fn typed(gpa: std.mem.Allocator, t: []const u8) peg.errors.Error!json.Value {
    var o = json.Value.emptyObject();
    errdefer o.deinit(gpa);
    try put(gpa, &o, "type", try str(gpa, t));
    return o;
}

/// One parser, as the old `serialize_parser_variant` wrote it.
///
/// Return: owned by the caller.
fn serializeParser(gpa: std.mem.Allocator, parser: *const peg.arena.Parser) peg.errors.Error!json.Value {
    const name: []const u8 = switch (parser.*) {
        .epsilon => "epsilon",
        .start => "start",
        .end => "end",
        .literal => "literal",
        .token => "token",
        .token_not => "token_not",
        .sequence => "sequence",
        .choice => "choice",
        .repetition => "repetition",
        .and_ => "and",
        .not_ => "not",
        .any => "any",
        .space => "space",
        .chars => "chars",
        .string => "string",
        .until => "until",
        .schema => "schema",
        .rule => "rule",
        .ref => "ref",
        .atomic => "atomic",
        .tag => "tag",
        .gbnf => "gbnf",
    };
    var o = try typed(gpa, name);
    errdefer o.deinit(gpa);
    switch (parser.*) {
        .epsilon, .start, .end, .any, .space => {},
        .literal => |l| try put(gpa, &o, "literal", try str(gpa, l)),
        .token => |t| {
            try put(gpa, &o, "token", .{ .number_integer = t.token });
            try put(gpa, &o, "piece", try str(gpa, t.piece));
        },
        .token_not => |ts| {
            var arr = json.Value.emptyArray();
            errdefer arr.deinit(gpa);
            for (ts) |t| arr.pushBack(gpa, .{ .number_integer = t }) catch |e| return je(e);
            try put(gpa, &o, "tokens", arr);
        },
        .sequence, .choice => |c| try put(gpa, &o, "children", try idArray(gpa, c)),
        .repetition => |p| {
            try put(gpa, &o, "child", .{ .number_unsigned = p.child });
            try put(gpa, &o, "min_count", .{ .number_integer = p.min_count });
            try put(gpa, &o, "max_count", .{ .number_integer = p.max_count });
        },
        .and_, .not_, .atomic => |c| try put(gpa, &o, "child", .{ .number_unsigned = c }),
        .chars => |p| {
            var ranges = json.Value.emptyArray();
            errdefer ranges.deinit(gpa);
            for (p.ranges) |r| {
                var ro = json.Value.emptyObject();
                errdefer ro.deinit(gpa);
                try put(gpa, &ro, "start", .{ .number_unsigned = r.start });
                try put(gpa, &ro, "end", .{ .number_unsigned = r.end });
                ranges.pushBack(gpa, ro) catch |e| return je(e);
            }
            try put(gpa, &o, "pattern", try str(gpa, p.pattern));
            try put(gpa, &o, "ranges", ranges);
            try put(gpa, &o, "negated", .{ .boolean = p.negated });
            try put(gpa, &o, "min_count", .{ .number_integer = p.min_count });
            try put(gpa, &o, "max_count", .{ .number_integer = p.max_count });
        },
        .string => |d| try put(gpa, &o, "delimiter", try str(gpa, &.{d})),
        .until => |u| {
            // the matcher is built from the branches' delimiters: not written
            var branches = json.Value.emptyArray();
            errdefer branches.deinit(gpa);
            for (u.branches) |b| {
                var bo = json.Value.emptyObject();
                errdefer bo.deinit(gpa);
                try put(gpa, &bo, "delimiter", .{ .number_unsigned = b.delimiter });
                try put(gpa, &bo, "rest", .{ .number_unsigned = b.rest });
                branches.pushBack(gpa, bo) catch |e| return je(e);
            }
            try put(gpa, &o, "branches", branches);
            try put(gpa, &o, "include", .{ .boolean = u.include });
            try put(gpa, &o, "optional", .{ .boolean = u.optional });
            try put(gpa, &o, "content", .{ .number_unsigned = u.content });
        },
        .schema => |p| {
            try put(gpa, &o, "child", .{ .number_unsigned = p.child });
            try put(gpa, &o, "name", try str(gpa, p.name));
            try put(gpa, &o, "raw", .{ .boolean = p.raw });
        },
        .rule => |p| {
            try put(gpa, &o, "name", try str(gpa, p.name));
            try put(gpa, &o, "child", .{ .number_unsigned = p.child });
            try put(gpa, &o, "trigger", .{ .boolean = p.trigger });
            try put(gpa, &o, "start", .{ .number_unsigned = p.start });
            try put(gpa, &o, "rest", .{ .number_unsigned = p.rest });
        },
        .ref => |n| try put(gpa, &o, "name", try str(gpa, n)),
        .tag => |p| {
            try put(gpa, &o, "child", .{ .number_unsigned = p.child });
            try put(gpa, &o, "tag", try str(gpa, p.tag));
        },
        .gbnf => |p| {
            try put(gpa, &o, "child", .{ .number_unsigned = p.child });
            try put(gpa, &o, "grammar", try str(gpa, p.grammar));
        },
    }
    return o;
}

/// The arena, as the old `to_json` wrote it, its rules sorted by name.
///
/// Return: owned by the caller.
pub fn toJson(gpa: std.mem.Allocator, arena: *const peg.arena.Arena) peg.errors.Error!json.Value {
    var parsers = json.Value.emptyArray();
    errdefer parsers.deinit(gpa);
    for (arena.parsers.items) |*p| parsers.pushBack(gpa, try serializeParser(gpa, p)) catch |e| return je(e);

    const Entry = struct { key: []const u8, id: peg.arena.ParserId };
    var entries: std.ArrayList(Entry) = .empty;
    defer entries.deinit(gpa);
    var it = arena.rules.iterator();
    while (it.next()) |e| try entries.append(gpa, .{ .key = e.key, .id = e.value.* });
    std.mem.sort(Entry, entries.items, {}, struct {
        fn lt(_: void, x: Entry, y: Entry) bool {
            return std.mem.order(u8, x.key, y.key) == .lt;
        }
    }.lt);
    var rules = json.Value.emptyObject();
    errdefer rules.deinit(gpa);
    for (entries.items) |e| try put(gpa, &rules, e.key, .{ .number_unsigned = e.id });

    var o = json.Value.emptyObject();
    errdefer o.deinit(gpa);
    try put(gpa, &o, "parsers", parsers);
    try put(gpa, &o, "rules", rules);
    try put(gpa, &o, "root", .{ .number_unsigned = arena.root });
    return o;
}

/// The old `save`: `to_json().dump()`.
///
/// Return: owned by the caller; `JsonError` when a string in it is not
/// UTF-8.
pub fn save(gpa: std.mem.Allocator, arena: *const peg.arena.Arena) peg.errors.Error![]u8 {
    var v = try toJson(gpa, arena);
    defer v.deinit(gpa);
    return json.dump(gpa, &v, -1) catch |e| je(e);
}
