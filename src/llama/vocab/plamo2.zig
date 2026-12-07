//! The PLaMo-2 and PLaMo-3 tokenizer: a suffix table over the vocabulary,
//! then a dynamic program for the cheapest segmentation, with byte fallback.
//! PLaMo-3 first cuts the text into segments -- `<|plamo:...|>`
//! markers, runs of a repeated character or of spaces, and U+EE00 -- and
//! runs the program on each.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/llama-vocab.cpp` at v1.1.0 (`171527522`).
//!
//! The C++ builds its table from `std::unordered_map`s, but iterates only
//! one of them, and only to collect its keys, which it then sorts by their
//! reversed bytes: distinct strings under a total order. So no hash order
//! reaches the result, and plain Zig maps stand in for them. Where the C++
//! reads a map with `operator[]`, which inserts 0 for a missing key, so
//! does this.

const std = @import("std");
const llama = @import("../module.zig");

fn oom() noreturn {
    llama.impl.abort("llama-vocab.cpp", 0, "out of memory");
}

const table_piece_length = 0;
const table_token_id = 1;
const table_score = 2;
const table_piece_id = 3;

const path_token_length = 0;
const path_token_id = 1;
const path_num_tokens = 2;

const invalid_score: i32 = -20000000;
const unknown_score: i32 = -10000000;

/// Ports `llm_tokenizer_plamo2` (llama-vocab.cpp:1477 @171527522).
pub const Tokenizer = struct {
    /// `pre_segment_`: true for PLaMo-3.
    pre_segment: bool,
    /// `bytes_`: the token for each byte value.
    bytes: [256]llama.vocab.Token,
    /// `to_suffix_id_`: (code point, piece id) to suffix id.
    to_suffix_id: std.AutoHashMapUnmanaged(i64, i32) = .empty,
    /// `table_`: [piece_length, token_id, score, piece_id] rows.
    table: std.ArrayList([4]i32) = .empty,

    /// Ports `llm_tokenizer_plamo2`'s constructor and `build`.
    ///
    /// Suffixes and pieces are views into the vocabulary's token texts, as
    /// upstream's `std::string_view`s are, cut at code point boundaries by
    /// lead-byte length.
    ///
    /// Parameters:
    /// - `vocab`: the vocabulary.
    /// - `pre_segment`: whether to pre-segment (PLaMo-3).
    /// - `exc`: receives what is thrown.
    ///
    /// Return: the tokenizer, or `error.Thrown` -- a byte with no token.
    pub fn init(vocab: *const llama.vocab.Vocab, pre_segment: bool, exc: *llama.impl.Exception) llama.impl.Thrown!Tokenizer {
        var t: Tokenizer = .{ .pre_segment = pre_segment, .bytes = @splat(0) };
        errdefer t.deinit();

        var arena_state = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        // Suffixes and pieces are views into the token texts of the vocab, so no strings are built
        var suffix_to_score: std.StringHashMapUnmanaged(f32) = .empty;
        var token_to_id: std.StringHashMapUnmanaged(llama.vocab.Token) = .empty;

        const n = vocab.nTokens();
        suffix_to_score.ensureTotalCapacity(arena, n *% 4) catch oom();
        token_to_id.ensureTotalCapacity(arena, n) catch oom();

        var token_id: u32 = 0;
        while (token_id < n) : (token_id += 1) {
            const tid: llama.vocab.Token = @intCast(token_id);
            const entry = try vocab.getTokenData(tid, exc);
            const text = vocab.text(tid);
            (token_to_id.getOrPut(arena, text) catch oom()).value_ptr.* = tid;

            // Handle byte tokens
            if (vocab.isByte(tid)) {
                if (text.len == 6 and std.mem.eql(u8, text[0..3], "<0x") and text[5] == '>') {
                    if (std.ascii.isHex(text[3]) and std.ascii.isHex(text[4])) {
                        const byte_val = std.fmt.parseInt(u8, text[3..5], 16) catch unreachable;
                        t.bytes[byte_val] = tid;
                    }
                }
                continue;
            }

            // Add token and all its suffixes to suffix_to_score
            (suffix_to_score.getOrPut(arena, text) catch oom()).value_ptr.* = entry.score;
            var i: usize = if (text.len == 0) 0 else nextCpt(text, 0);
            while (i < text.len) : (i = nextCpt(text, i)) {
                const g = suffix_to_score.getOrPut(arena, text[i..]) catch oom();
                if (!g.found_existing) g.value_ptr.* = std.math.nan(f32);
            }
        }

        // Check that all byte tokens are set
        for (t.bytes, 0..) |b, i| {
            if (b == 0) return exc.throw(.runtime_error, "Byte token for <0x{d}> is not set", .{i});
        }

        // Build suffix list in lexicographical order of reversed strings
        var suffixes: std.ArrayList([]const u8) = .empty;
        suffixes.ensureTotalCapacity(arena, suffix_to_score.count() + 1) catch oom();
        var kit = suffix_to_score.keyIterator();
        while (kit.next()) |k| suffixes.appendAssumeCapacity(k.*);
        suffixes.appendAssumeCapacity(""); // Empty suffix
        std.mem.sort([]const u8, suffixes.items, {}, reversedLess);

        // Byte length of each prefix of the suffix, by code point
        var prefix_ends: std.ArrayList(usize) = .empty;

        // Build suffix_to_id and to_suffix_id_
        var suffix_to_id: std.StringHashMapUnmanaged(i32) = .empty;
        suffix_to_id.ensureTotalCapacity(arena, @intCast(suffixes.items.len)) catch oom();
        var num_pieces: i32 = 0;

        for (suffixes.items) |suffix| {
            (suffix_to_id.getOrPut(arena, suffix) catch oom()).value_ptr.* = num_pieces;
            if (suffix.len != 0) {
                getPrefixEnds(arena, suffix, &prefix_ends);
                const first_cpts = llama.unicode.cptsFromUtf8(suffix[0..prefix_ends.items[0]]);
                const first_cpt = first_cpts[0];
                std.heap.c_allocator.free(first_cpts);

                const rid = suffix_to_id.getOrPut(arena, suffix[prefix_ends.items[0]..]) catch oom();
                if (!rid.found_existing) rid.value_ptr.* = 0;
                const piece_code: i64 = (@as(i64, first_cpt) << 32) | @as(i64, rid.value_ptr.*);
                (t.to_suffix_id.getOrPut(std.heap.c_allocator, piece_code) catch oom()).value_ptr.* = num_pieces;

                // Count number of pieces for this suffix
                var pieces_for_suffix: i32 = 1; // sentinel row
                for (prefix_ends.items) |end| {
                    if (suffix_to_score.contains(suffix[0..end])) pieces_for_suffix += 1;
                }
                num_pieces += pieces_for_suffix;
            } else {
                num_pieces += 1; // Empty suffix contributes one piece (sentinel row)
            }
        }

        // Build flattened table
        t.table.appendNTimes(std.heap.c_allocator, .{ 0, 0, 0, 0 }, @intCast(num_pieces)) catch oom();
        var table_idx: usize = 0;

        for (suffixes.items) |suffix| {
            // Add all prefixes of the suffix to the table (in decreasing order of length)
            getPrefixEnds(arena, suffix, &prefix_ends);
            var piece_length: usize = prefix_ends.items.len;
            while (piece_length > 0) : (piece_length -= 1) {
                const piece = suffix[0..prefix_ends.items[piece_length - 1]];
                const score = suffix_to_score.get(piece) orelse continue;

                const row = &t.table.items[table_idx];
                row[table_piece_length] = @intCast(piece_length);
                row[table_token_id] = token_to_id.get(piece) orelse -1;
                row[table_score] = if (std.math.isFinite(score)) @intFromFloat(@round(@as(f64, score) * 1e4)) else invalid_score;
                const pid = suffix_to_id.getOrPut(arena, piece) catch oom();
                if (!pid.found_existing) pid.value_ptr.* = 0;
                row[table_piece_id] = pid.value_ptr.*;

                table_idx += 1;
            }

            // Add sentinel row
            const row = &t.table.items[table_idx];
            row[table_piece_length] = 1;
            row[table_token_id] = -1;
            row[table_score] = unknown_score;
            table_idx += 1;
        }

        return t;
    }

    /// Return: nothing.
    pub fn deinit(self: *Tokenizer) void {
        self.to_suffix_id.deinit(std.heap.c_allocator);
        self.table.deinit(std.heap.c_allocator);
    }

    /// Ports `llm_tokenizer_plamo2`'s `encode` (llama-vocab.cpp:1618
    /// @171527522), appending to `output` as the session does.
    ///
    /// Return: nothing; `error.Thrown` is not raised but kept for the
    /// tokenizers' common shape.
    pub fn encode(self: *const Tokenizer, text: []const u8, output: *std.ArrayList(llama.vocab.Token), exc: *llama.impl.Exception) llama.impl.Thrown!void {
        _ = exc;
        const unicode_data = llama.unicode.cptsFromUtf8(text);
        defer std.heap.c_allocator.free(unicode_data);
        // The PLaMo-3 tokenizer keeps a leading U+FEFF in the input.
        if (!self.pre_segment) {
            const skip: usize = @intFromBool(unicode_data.len != 0 and unicode_data[0] == 0xFEFF);
            self.encodeCpts(unicode_data[skip..], output);
            return;
        }

        const n = unicode_data.len;
        const cut = std.heap.c_allocator.alloc(bool, n + 1) catch oom();
        defer std.heap.c_allocator.free(cut);
        @memset(cut, false);

        // pass 1: <|plamo:...|>
        {
            const prefix = [_]u32{ '<', '|', 'p', 'l', 'a', 'm', 'o', ':' };
            const prefix_len = prefix.len;
            var i: usize = 0;
            while (i + prefix_len <= n) {
                if (!std.mem.eql(u32, &prefix, unicode_data[i..][0..prefix_len])) {
                    i += 1;
                    continue;
                }
                // An empty body is valid.
                var j = i + prefix_len;
                // Treat U+001C..U+001F as whitespace (equivalent to Python \s).
                while (j < n and j - (i + prefix_len) < 64 and unicode_data[j] != '|' and
                    (unicode_data[j] < 0x1C or unicode_data[j] > 0x1F) and
                    !llama.unicode.cptFlagsFromCpt(unicode_data[j]).is_whitespace)
                {
                    j += 1;
                }
                if (j + 1 < n and unicode_data[j] == '|' and unicode_data[j + 1] == '>') {
                    cut[i] = true;
                    cut[j + 2] = true;
                    i = j + 2;
                } else {
                    i += 1;
                }
            }
        }

        // pass 2: runs of repeated characters / spaces (a run never crosses a boundary from pass 1)
        {
            var i: usize = 0;
            while (i < n) {
                const ch = unicode_data[i];
                var run: usize = 1;
                while (i + run < n and unicode_data[i + run] == ch and !cut[i + run]) run += 1;

                const is_repeated_chars = ch != '\n' and run >= 4;
                const is_spaces = ch == ' ' and run >= 2;
                if (is_repeated_chars or is_spaces) {
                    cut[i] = true;
                    cut[i + run] = true;
                }

                // a run that does not match cannot match at any later position either (it only gets shorter)
                i += run;
            }
        }

        var seg_start: usize = 0;
        var seg_end: usize = 0;
        while (seg_end <= n) : (seg_end += 1) {
            // U+EE00 is the tokenizer's private-use boundary marker; literal occurrences split segments and are not emitted.
            const is_boundary = seg_end < n and unicode_data[seg_end] == 0xEE00;
            if (seg_end == n or cut[seg_end] or is_boundary) {
                if (seg_start < seg_end) self.encodeCpts(unicode_data[seg_start..seg_end], output);
                seg_start = seg_end + @intFromBool(is_boundary);
            }
        }
    }

    /// Ports `llm_tokenizer_plamo2`'s `encode_cpts` (llama-vocab.cpp:1700
    /// @171527522): the dynamic program over one run of code points,
    /// appending to `output`.
    fn encodeCpts(self: *const Tokenizer, unicode_data: []const u32, output: *std.ArrayList(llama.vocab.Token)) void {
        if (unicode_data.len == 0) return;

        const data_len = unicode_data.len;

        // Initialize scores array (dynamic programming)
        const scores = std.heap.c_allocator.alloc(i64, data_len + 1) catch oom();
        defer std.heap.c_allocator.free(scores);
        @memset(scores, @as(i64, 1) << 60);
        scores[data_len] = 0;

        // Path array to track best tokenization
        const path = std.heap.c_allocator.alloc([3]i32, data_len + 1) catch oom();
        defer std.heap.c_allocator.free(path);
        @memset(path, .{ 0, 0, 0 });

        const table = self.table.items;
        var suffix_id: i32 = 0;

        // Process from end to beginning
        var ii: isize = @as(isize, @intCast(data_len)) - 1;
        while (ii >= 0) : (ii -= 1) {
            const i: usize = @intCast(ii);
            const ch = unicode_data[i];

            // Find next suffix ID
            var p: usize = @intCast(suffix_id);
            while (p < table.len) : (p += 1) {
                const piece_code: i64 = (@as(i64, ch) << 32) | @as(i64, table[p][table_piece_id]);
                suffix_id = self.to_suffix_id.get(piece_code) orelse 0;
                if (suffix_id > 0 or table[p][table_score] == unknown_score) break;
            }

            // Update best path
            p = @intCast(suffix_id);
            while (p < table.len) : (p += 1) {
                const score = table[p][table_score];
                if (score > invalid_score) {
                    const piece_length: usize = @intCast(table[p][table_piece_length]);
                    const s: i64 = scores[i + piece_length] - score;
                    if (s < scores[i]) {
                        scores[i] = s;
                        path[i][path_token_length] = @intCast(piece_length);
                        path[i][path_token_id] = table[p][table_token_id];
                        path[i][path_num_tokens] = path[i + piece_length][path_num_tokens] + 1;
                        if (score == unknown_score) {
                            // Add UTF-8 byte count
                            path[i][path_num_tokens] += @as(i32, @intFromBool(ch >= 0x80)) + @intFromBool(ch >= 0x800) + @intFromBool(ch >= 0x10000);
                        }
                    }
                }
                if (score == unknown_score) break;
            }
        }

        // Decode the best path
        output.ensureUnusedCapacity(std.heap.c_allocator, @intCast(path[0][path_num_tokens])) catch oom();
        var pos: usize = 0;
        while (pos < data_len) {
            if (path[pos][path_token_id] >= 0) {
                output.append(std.heap.c_allocator, path[pos][path_token_id]) catch oom();
            } else {
                // Fall back to byte tokens
                const ch = unicode_data[pos];
                const s: u32 = 1 + @as(u32, @intFromBool(ch >= 0x80)) + @intFromBool(ch >= 0x800) + @intFromBool(ch >= 0x10000);
                var i: u32 = 0;
                while (i < s) : (i += 1) {
                    var b: u8 = undefined;
                    if (s == 1) {
                        b = @truncate(ch);
                    } else if (i == 0) {
                        b = @truncate((@as(u32, 0xF00) >> @intCast(s)) & 0xFF);
                    } else {
                        b = 0x80;
                    }
                    const idx = b | @as(u8, @truncate((ch >> @intCast((s - i - 1) * 6)) & 0x3F));
                    output.append(std.heap.c_allocator, self.bytes[idx]) catch oom();
                }
            }
            pos += @intCast(path[pos][path_token_length]);
        }
    }
};

/// `std`'s `string` comparison of the reversed strings: bytewise, unsigned.
fn reversedLess(_: void, a: []const u8, b: []const u8) bool {
    var i: usize = 0;
    while (i < a.len and i < b.len) : (i += 1) {
        const x = a[a.len - 1 - i];
        const y = b[b.len - 1 - i];
        if (x != y) return x < y;
    }
    return a.len < b.len;
}

/// `next_cpt` in `llm_tokenizer_plamo2`'s `build`: the byte offset of the
/// code point after the one at `offset`, by its lead byte's length.
fn nextCpt(s: []const u8, offset: usize) usize {
    return offset + @min(s.len - offset, llama.unicode.lenUtf8(s[offset]));
}

/// `get_prefix_ends` in `llm_tokenizer_plamo2`'s `build`: the byte length of
/// each prefix of `suffix`, by code point.
fn getPrefixEnds(arena: std.mem.Allocator, suffix: []const u8, prefix_ends: *std.ArrayList(usize)) void {
    prefix_ends.clearRetainingCapacity();
    var i: usize = 0;
    while (i < suffix.len) {
        i = nextCpt(suffix, i);
        prefix_ends.append(arena, i) catch oom();
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "suffixes order by their reversed bytes" {
    try std.testing.expect(reversedLess({}, "", "a"));
    try std.testing.expect(reversedLess({}, "ba", "ab"));
    try std.testing.expect(!reversedLess({}, "ab", "ba"));
    try std.testing.expect(reversedLess({}, "a", "ba"));
}
