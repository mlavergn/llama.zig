//! The bookkeeping behind a KV cache: which cells are used, at which
//! position, by which sequences.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/llama-kv-cells.h` at v1.1.0 (`171527522`):
//! `llama_kv_cell_ext`, `llama_kv_rows_slice` and `llama_kv_cells`.
//!
//! # The ordered containers
//!
//! The C++ keeps `used` in a `std::set<uint32_t>` and each sequence's cells
//! in a `std::set<std::pair<llama_pos, uint32_t>>` ordered by position, then
//! cell, and asks of them their size, smallest and largest key, and an
//! `upper_bound`. Here `used` is a bit per cell with a count, and each
//! sequence's cells a sorted array of (position, cell) pairs: positions
//! arrive mostly in increasing order, so an insertion is almost always an
//! append. The answers are the same; only the asymptotics of a removal from
//! the middle differ.

const std = @import("std");
const mod = @import("module.zig");

/// `LLAMA_MAX_SEQ` (llama-cparams.h:8 @171527522).
pub const max_seq = 256;

/// `std::bitset<LLAMA_MAX_SEQ>`: which sequences hold a cell.
pub const SeqSet = std.bit_set.StaticBitSet(max_seq);

fn oom() noreturn {
    mod.impl.abort("llama-kv-cells.h", 0, "out of memory");
}

/// Mirrors `llama_kv_cell_ext` (llama-kv-cells.h:45 @171527522): the 2D
/// position M-RoPE models give a cell, and the token it holds. It travels
/// in a saved state as its raw bytes.
pub const CellExt = extern struct {
    x: i32 = 0,
    y: i32 = 0,
    /// `LLAMA_TOKEN_NULL` when the cell came from an embedding (multimodal)
    /// input; the n-gram embeddings hash it.
    tok: i32 = -1,

    /// Ports `llama_kv_cell_ext`'s `is_2d_gt` (llama-kv-cells.h:55 @171527522).
    pub fn is2dGt(self: CellExt, ox: i32, oy: i32) bool {
        return (self.y > oy) or (self.y == oy and self.x > ox);
    }
};

comptime {
    // `static_assert(std::is_trivially_copyable_v<llama_kv_cell_ext>)`: the
    // state format is these 12 bytes.
    std.debug.assert(@sizeOf(CellExt) == 12);
}

/// Mirrors `llama_kv_rows_slice` (llama-kv-cells.h:67 @171527522): the data
/// of one slice of a ubatch, used to build the cell rows of the kv_rows
/// attention (`ggml_flash_attn_ext_rows`).
pub const RowsSlice = struct {
    /// The sequences whose cells form the list of the slice. Up to
    /// `LLAMA_MAX_SEQ`, borrowed from the ubatch or the slice's own storage.
    seq_ids: std.ArrayList(i32) = .empty,
    /// The smallest position of the cells the SWA does not mask, -1 when
    /// every cell is kept.
    p_min: i32 = -1,

    pub fn deinit(self: *RowsSlice) void {
        self.seq_ids.deinit(std.heap.c_allocator);
    }
};

/// A sequence's cells as (position, cell) pairs, ordered by position, then
/// cell: `std::set<std::pair<llama_pos, uint32_t>>`.
const PosSet = struct {
    pub const Key = struct {
        pos: i32,
        cell: u32,

        fn lessThan(a: Key, b: Key) bool {
            return a.pos < b.pos or (a.pos == b.pos and a.cell < b.cell);
        }
    };

    items: std.ArrayList(Key) = .empty,

    /// The first index whose key is not less than `k`: `lower_bound`.
    fn lowerBound(self: *const PosSet, k: Key) usize {
        const keys = self.items.items;
        // Fast path: positions mostly arrive in order.
        if (keys.len > 0 and Key.lessThan(keys[keys.len - 1], k)) return keys.len;
        var lo: usize = 0;
        var hi: usize = keys.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (Key.lessThan(keys[mid], k)) lo = mid + 1 else hi = mid;
        }
        return lo;
    }

    /// The first index whose key is greater than `k`: `upper_bound`.
    fn upperBound(self: *const PosSet, k: Key) usize {
        const keys = self.items.items;
        var lo: usize = 0;
        var hi: usize = keys.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (!Key.lessThan(k, keys[mid])) lo = mid + 1 else hi = mid;
        }
        return lo;
    }

    /// `insert`: a key already present is left alone.
    fn insert(self: *PosSet, k: Key) void {
        const at = self.lowerBound(k);
        const keys = self.items.items;
        if (at < keys.len and keys[at].pos == k.pos and keys[at].cell == k.cell) return;
        self.items.insert(std.heap.c_allocator, at, k) catch oom();
    }

    /// `erase`: a key that is absent is left alone, as the C++'s is once
    /// its `assert(n == 1)` compiles out.
    fn erase(self: *PosSet, k: Key) void {
        const at = self.lowerBound(k);
        const keys = self.items.items;
        if (at < keys.len and keys[at].pos == k.pos and keys[at].cell == k.cell) _ = self.items.orderedRemove(at);
    }
};

/// A (position, cell) pair of a sequence, as `seqPosGet` returns them.
pub const PosCell = PosSet.Key;

/// Ports `llama_kv_cells` (llama-kv-cells.h:76 @171527522).
pub const KvCells = struct {
    has_shift: bool = false,
    /// `used`: a bit per cell, and how many are set.
    used: std.DynamicBitSetUnmanaged = .{},
    n_used: u32 = 0,
    pos: std.ArrayList(i32) = .empty,
    ext: std.ArrayList(CellExt) = .empty,
    /// The shifts applied since the last `resetShift`.
    shift: std.ArrayList(i32) = .empty,
    /// Which sequences occupy each cell.
    seq: std.ArrayList(SeqSet) = .empty,
    /// One (position, cell) pair per cell holding the sequence, ordered by
    /// position: the cell is part of the key because a position can occur
    /// more than once in a sequence, through a cache reuse (rm + add) or
    /// the repeated positions of some vision models' embeddings.
    seq_pos: [max_seq]PosSet = @splat(.{}),
    /// Bit `i` of `seq_bits[s]` is set when cell `i` carries sequence `s`
    /// (the transpose of `seq`), used to build the cell lists. Allocated on
    /// the sequence's first cell, so the copies `cpRange` and `cpIdxs` make
    /// never allocate it.
    seq_bits: [max_seq]std.ArrayList(u64) = @splat(.empty),

    /// Return: nothing.
    pub fn deinit(self: *KvCells) void {
        self.used.deinit(std.heap.c_allocator);
        self.pos.deinit(std.heap.c_allocator);
        self.ext.deinit(std.heap.c_allocator);
        self.shift.deinit(std.heap.c_allocator);
        self.seq.deinit(std.heap.c_allocator);
        for (&self.seq_pos) |*sp| sp.items.deinit(std.heap.c_allocator);
        for (&self.seq_bits) |*sb| sb.deinit(std.heap.c_allocator);
    }

    fn usedInsert(self: *KvCells, i: u32) void {
        if (!self.used.isSet(i)) {
            self.used.set(i);
            self.n_used += 1;
        }
    }

    fn usedErase(self: *KvCells, i: u32) void {
        if (self.used.isSet(i)) {
            self.used.unset(i);
            self.n_used -= 1;
        }
    }

    /// Ports `llama_kv_cells`'s `reset` (llama-kv-cells.h:80 @171527522).
    pub fn reset(self: *KvCells) void {
        @memset(self.pos.items, -1);
        @memset(self.ext.items, .{});
        @memset(self.shift.items, 0);
        @memset(self.seq.items, SeqSet.empty);
        self.has_shift = false;
        self.used.unsetAll();
        self.n_used = 0;
        for (&self.seq_pos) |*sp| sp.items.clearRetainingCapacity();
        for (&self.seq_bits) |*sb| @memset(sb.items, 0);
    }

    /// Ports `llama_kv_cells`'s `reset_shift` (llama-kv-cells.h:98 @171527522).
    pub fn resetShift(self: *KvCells) void {
        self.has_shift = false;
        @memset(self.shift.items, 0);
    }

    /// Ports `llama_kv_cells`'s `size` (llama-kv-cells.h:106 @171527522).
    pub fn size(self: *const KvCells) u32 {
        return @intCast(self.pos.items.len);
    }

    /// Ports `llama_kv_cells`'s `resize` (llama-kv-cells.h:110 @171527522).
    pub fn resize(self: *KvCells, n: u32) void {
        self.pos.resize(std.heap.c_allocator, n) catch oom();
        self.ext.resize(std.heap.c_allocator, n) catch oom();
        self.shift.resize(std.heap.c_allocator, n) catch oom();
        self.seq.resize(std.heap.c_allocator, n) catch oom();
        self.used.resize(std.heap.c_allocator, n, false) catch oom();
        for (&self.seq_bits) |*sb| sb.clearRetainingCapacity();
        self.reset();
    }

    /// Ports `llama_kv_cells`'s `is_empty` (llama-kv-cells.h:123 @171527522).
    pub fn isEmpty(self: *const KvCells, i: u32) bool {
        return self.pos.items[i] == -1;
    }

    /// Ports `llama_kv_cells`'s `get_used` (llama-kv-cells.h:130 @171527522).
    pub fn getUsed(self: *const KvCells) u32 {
        return self.n_used;
    }

    /// Ports `llama_kv_cells`'s `used_min` (llama-kv-cells.h:136 @171527522):
    /// the first used cell, or 0 when none is.
    pub fn usedMin(self: *const KvCells) u32 {
        if (self.n_used == 0) return 0;
        return @intCast(self.used.findFirstSet().?);
    }

    /// Ports `llama_kv_cells`'s `used_max_p1` (llama-kv-cells.h:142 @171527522):
    /// one past the last used cell, or 0 when none is.
    pub fn usedMaxP1(self: *const KvCells) u32 {
        if (self.n_used == 0) return 0;
        return @intCast(self.used.findLastSet().? + 1);
    }

    /// Ports `llama_kv_cells`'s `get_has_shift` (llama-kv-cells.h:146 @171527522).
    pub fn getHasShift(self: *const KvCells) bool {
        return self.has_shift;
    }

    /// Ports `llama_kv_cells`'s `cp` over a range (llama-kv-cells.h:171
    /// @171527522): cells `[i, i + n)`, for saving the state.
    ///
    /// Return: the copy, the caller's to `deinit`.
    pub fn cpRange(self: *const KvCells, i: u32, n: u32) KvCells {
        var res: KvCells = .{};
        res.resize(n);
        for (0..n) |j| {
            const idx = i + j;
            res.pos.items[j] = self.pos.items[idx];
            res.ext.items[j] = self.ext.items[idx];
            res.seq.items[j] = self.seq.items[idx];
            std.debug.assert(self.shift.items[idx] == 0);
        }
        return res;
    }

    /// Ports `llama_kv_cells`'s `cp` over indices (llama-kv-cells.h:192
    /// @171527522).
    ///
    /// Return: the copy, the caller's to `deinit`.
    pub fn cpIdxs(self: *const KvCells, idxs: []const u32) KvCells {
        var res: KvCells = .{};
        res.resize(@intCast(idxs.len));
        for (idxs, 0..) |idx, j| {
            res.pos.items[j] = self.pos.items[idx];
            res.ext.items[j] = self.ext.items[idx];
            res.seq.items[j] = self.seq.items[idx];
            std.debug.assert(self.shift.items[idx] == 0);
        }
        return res;
    }

    fn setOne(self: *KvCells, idx: u32, other: *const KvCells, j: usize) void {
        if (self.pos.items[idx] == -1 and other.pos.items[j] != -1) self.usedInsert(idx);
        if (self.pos.items[idx] != -1 and other.pos.items[j] == -1) self.usedErase(idx);
        if (self.pos.items[idx] != -1) self.seqPosRm(idx);
        self.pos.items[idx] = other.pos.items[j];
        self.ext.items[idx] = other.ext.items[j];
        self.seq.items[idx] = other.seq.items[j];
        if (self.pos.items[idx] != -1) self.seqPosAdd(idx);
        std.debug.assert(self.shift.items[idx] == 0);
    }

    /// Ports `llama_kv_cells`'s `set` over a range (llama-kv-cells.h:211
    /// @171527522): cells `[i, i + other.size())` take `other`'s state.
    pub fn setRange(self: *KvCells, i: u32, other: *const KvCells) void {
        for (0..other.pos.items.len) |j| self.setOne(i + @as(u32, @intCast(j)), other, j);
    }

    /// Ports `llama_kv_cells`'s `set` over indices (llama-kv-cells.h:242
    /// @171527522).
    pub fn setIdxs(self: *KvCells, idxs: []const u32, other: *const KvCells) void {
        std.debug.assert(idxs.len == other.pos.items.len);
        for (idxs, 0..) |idx, j| self.setOne(idx, other, j);
    }

    /// Ports `llama_kv_cells`'s `rm` (llama-kv-cells.h:273 @171527522): clear a
    /// non-empty cell.
    pub fn rm(self: *KvCells, i: u32) void {
        std.debug.assert(self.pos.items[i] != -1);
        self.seqPosRm(i);
        self.seq.items[i] = SeqSet.empty;
        self.pos.items[i] = -1;
        self.ext.items[i] = .{};
        self.shift.items[i] = 0;
        self.usedErase(i);
    }

    /// Ports `llama_kv_cells`'s `seq_rm` (llama-kv-cells.h:289 @171527522).
    ///
    /// Return: true when the cell becomes empty.
    pub fn seqRm(self: *KvCells, i: u32, seq_id: i32) bool {
        const s: usize = @intCast(seq_id);
        std.debug.assert(self.seq.items[i].isSet(s));
        std.debug.assert(self.pos.items[i] != -1);
        self.seq.items[i].unset(s);
        self.seqPosDec(s, i);
        if (self.seq.items[i].count() == 0) {
            self.pos.items[i] = -1;
            self.ext.items[i] = .{};
            self.shift.items[i] = 0;
            self.usedErase(i);
            return true;
        }
        return false;
    }

    /// Ports `llama_kv_cells`'s `seq_rm` over positions (llama-kv-cells.h:313
    /// @171527522): remove `seq_id` from its cells at positions in
    /// `[p0, p1)`, walking only the sequence's own cells.
    ///
    /// Parameters:
    /// - `seq_id`: the sequence, in `[0, LLAMA_MAX_SEQ)`.
    /// - `p0`, `p1`: the half-open position range.
    ///
    /// Return: the lowest index of a cell that becomes empty, or `size()`
    /// when none does.
    pub fn seqRmRange(self: *KvCells, seq_id: i32, p0: i32, p1: i32) u32 {
        std.debug.assert(seq_id >= 0 and seq_id < max_seq);

        var res: u32 = self.size();

        const sp = &self.seq_pos[@intCast(seq_id)];
        const it = sp.lowerBound(.{ .pos = p0, .cell = 0 });
        // `seqRm(i, seq_id)` erases the entry at `it`, so the next one moves
        // into its place: the C++ advances its iterator before the erase.
        while (it < sp.items.items.len and sp.items.items[it].pos < p1) {
            const i = sp.items.items[it].cell;
            if (self.seqRm(i, seq_id)) {
                res = @min(res, i);
            }
        }

        return res;
    }

    /// Ports `llama_kv_cells`'s `seq_keep` (llama-kv-cells.h:333 @171527522).
    ///
    /// Return: true when the cell becomes empty, i.e. did not hold `seq_id`.
    pub fn seqKeep(self: *KvCells, i: u32, seq_id: i32) bool {
        const s: usize = @intCast(seq_id);
        if (self.seq.items[i].isSet(s)) {
            self.seqPosRm(i);
            self.seq.items[i] = SeqSet.empty;
            self.seq.items[i].set(s);
            self.seqPosInc(s, i);
            return false;
        }
        if (self.seq.items[i].count() != 0) {
            self.seqPosRm(i);
            self.seq.items[i] = SeqSet.empty;
            self.pos.items[i] = -1;
            self.ext.items[i] = .{};
            self.shift.items[i] = 0;
            self.usedErase(i);
            return true;
        }
        std.debug.assert(self.pos.items[i] == -1);
        return false;
    }

    /// Ports `llama_kv_cells`'s `seq_count` (llama-kv-cells.h:365 @171527522).
    pub fn seqCount(self: *const KvCells, i: u32) c_int {
        std.debug.assert(self.pos.items[i] != -1);
        return @intCast(self.seq.items[i].count());
    }

    /// Ports `llama_kv_cells`'s `seq_get_all` (llama-kv-cells.h:373
    /// @171527522): every sequence the cell is visible to.
    pub fn seqGetAll(self: *const KvCells, i: u32) SeqSet {
        return self.seq.items[i];
    }

    /// Ports `llama_kv_cells`'s `seq_has` (llama-kv-cells.h:380 @171527522).
    pub fn seqHas(self: *const KvCells, i: u32, seq_id: i32) bool {
        std.debug.assert(seq_id >= 0);
        return self.seq.items[i].isSet(@intCast(seq_id));
    }

    /// Ports `llama_kv_cells`'s `seq_pos_get` (llama-kv-cells.h:388
    /// @171527522).
    ///
    /// Return: the sequence's (position, cell) pairs, ordered by position,
    /// then cell; borrowed until the cells next change.
    pub fn seqPosGet(self: *const KvCells, seq_id: i32) []const PosCell {
        std.debug.assert(seq_id >= 0 and seq_id < max_seq);
        return self.seq_pos[@intCast(seq_id)].items.items;
    }

    /// Ports `llama_kv_cells`'s `seq_pos_tok_le` (llama-kv-cells.h:399
    /// @171527522): the token of the sequence's cell at the largest
    /// position at or before `p`, the highest cell among equal positions;
    /// `LLAMA_TOKEN_NULL` when there is none. The n-gram input embeddings
    /// recover a ubatch's preceding tokens with it.
    pub fn seqPosTokLe(self: *const KvCells, seq_id: i32, p: i32) i32 {
        std.debug.assert(seq_id >= 0 and seq_id < max_seq);
        const sp = &self.seq_pos[@intCast(seq_id)];
        const it = sp.upperBound(.{ .pos = p, .cell = std.math.maxInt(u32) });
        if (it == 0) return -1;
        return self.ext.items[sp.items.items[it - 1].cell].tok;
    }

    /// Ports `llama_kv_cells`'s `seq_add` (llama-kv-cells.h:414 @171527522).
    pub fn seqAdd(self: *KvCells, i: u32, seq_id: i32) void {
        const s: usize = @intCast(seq_id);
        std.debug.assert(self.pos.items[i] != -1);
        std.debug.assert(!self.seq.items[i].isSet(s));
        self.seq.items[i].set(s);
        self.seqPosInc(s, i);
    }

    /// Ports `llama_kv_cells`'s `seq_get` (llama-kv-cells.h:425 @171527522): the
    /// one sequence of a cell with exactly one.
    pub fn seqGet(self: *const KvCells, i: u32) i32 {
        std.debug.assert(self.seq.items[i].count() == 1);
        if (self.seq.items[i].findFirstSet()) |s| return @intCast(s);
        return -1;
    }

    /// Ports `llama_kv_cells`'s `seq_n_cells` (llama-kv-cells.h:438
    /// @171527522): the number of cells that contain `seq_id`.
    pub fn seqNCells(self: *const KvCells, seq_id: i32) u32 {
        std.debug.assert(seq_id >= 0 and seq_id < max_seq);
        return @intCast(self.seq_pos[@intCast(seq_id)].items.items.len);
    }

    /// Ports `llama_kv_cells`'s `seq_n_cells` over positions
    /// (llama-kv-cells.h:446 @171527522): the number of cells that contain
    /// `seq_id` at a position `>= p_min`.
    pub fn seqNCellsFrom(self: *const KvCells, seq_id: i32, p_min: i32) u32 {
        std.debug.assert(seq_id >= 0 and seq_id < max_seq);
        const sp = &self.seq_pos[@intCast(seq_id)];
        return @intCast(sp.items.items.len - sp.lowerBound(.{ .pos = p_min, .cell = 0 }));
    }

    /// Ports `llama_kv_cells`'s `get_seq_cells` (llama-kv-cells.h:459
    /// @171527522): per slice, the list of the cells that contain any of
    /// its sequences, in cell order, at most `n_per_seq` long and padded
    /// with -1; a slice's cells below its `p_min` are skipped.
    pub fn getSeqCells(self: *const KvCells, slices: []const RowsSlice, data: [*]i32, n_per_seq: i64) void {
        std.debug.assert(slices.len >= 1);

        const n_per: usize = @intCast(n_per_seq);
        const n_words: u32 = (self.usedMaxP1() + 63) / 64;

        for (slices, 0..) |*slice, s| {
            const pm = slice.p_min;

            const dst = data[s * n_per ..][0..n_per];
            var at: usize = 0;

            for (0..n_words) |w| {
                var word: u64 = 0;
                for (slice.seq_ids.items) |seq_id| {
                    const bits = self.seq_bits[@intCast(seq_id)].items;
                    if (w < bits.len) {
                        word |= bits[w];
                    }
                }

                var b = word;
                while (b != 0) : (b &= b - 1) {
                    const i: u32 = @intCast(64 * w + @ctz(b));
                    if (self.pos.items[i] >= pm) {
                        mod.impl.assert(at < n_per, "llama-kv-cells.h", 484, "dst < end");
                        dst[at] = @intCast(i);
                        at += 1;
                    }
                }
            }

            @memset(dst[at..], -1);
        }
    }

    /// Ports `llama_kv_cells`'s `seq_pos_min` (llama-kv-cells.h:496 @171527522):
    /// -1 when the sequence is absent.
    pub fn seqPosMin(self: *const KvCells, seq_id: i32) i32 {
        const sp = &self.seq_pos[@intCast(seq_id)];
        if (sp.items.items.len == 0) return -1;
        return sp.items.items[0].pos;
    }

    /// Ports `llama_kv_cells`'s `seq_pos_max` (llama-kv-cells.h:509 @171527522):
    /// -1 when the sequence is absent.
    pub fn seqPosMax(self: *const KvCells, seq_id: i32) i32 {
        const sp = &self.seq_pos[@intCast(seq_id)];
        if (sp.items.items.len == 0) return -1;
        return sp.items.items[sp.items.items.len - 1].pos;
    }

    /// Ports `llama_kv_cells`'s `pos_get` (llama-kv-cells.h:521 @171527522).
    pub fn posGet(self: *const KvCells, i: u32) i32 {
        std.debug.assert(self.pos.items[i] != -1);
        return self.pos.items[i];
    }

    /// Ports `llama_kv_cells`'s `ext_get` (llama-kv-cells.h:528 @171527522).
    pub fn extGet(self: *const KvCells, i: u32) CellExt {
        std.debug.assert(self.pos.items[i] != -1);
        return self.ext.items[i];
    }

    /// Ports `llama_kv_cells`'s `get_shift` (llama-kv-cells.h:536 @171527522).
    pub fn getShift(self: *const KvCells, i: u32) i32 {
        std.debug.assert(self.pos.items[i] != -1);
        return self.shift.items[i];
    }

    /// Ports `llama_kv_cells`'s `pos_in` (llama-kv-cells.h:544 @171527522):
    /// whether the cell's position is in `[p0, p1)`.
    pub fn posIn(self: *const KvCells, i: u32, p0: i32, p1: i32) bool {
        return self.pos.items[i] >= p0 and self.pos.items[i] < p1;
    }

    /// Ports `llama_kv_cells`'s `pos_set` (llama-kv-cells.h:553 @171527522): the
    /// position of an empty cell.
    pub fn posSet(self: *KvCells, i: u32, p: i32) void {
        std.debug.assert(self.pos.items[i] == -1);
        std.debug.assert(self.seq.items[i].count() == 0);
        self.pos.items[i] = p;
        self.usedInsert(i);
    }

    /// Ports `llama_kv_cells`'s `ext_set` (llama-kv-cells.h:563 @171527522).
    pub fn extSet(self: *KvCells, i: u32, p: CellExt) void {
        self.ext.items[i] = p;
    }

    /// Ports `llama_kv_cells`'s `pos_add` (llama-kv-cells.h:571 @171527522):
    /// shift a cell's position, emptying it when it goes negative.
    ///
    /// Return: true when the cell becomes empty.
    pub fn posAdd(self: *KvCells, i: u32, d: i32) bool {
        std.debug.assert(self.pos.items[i] != -1);
        self.seqPosRm(i);
        self.pos.items[i] +%= d;
        self.shift.items[i] +%= d;
        self.has_shift = true;
        if (self.pos.items[i] < 0) {
            self.seq.items[i] = SeqSet.empty;
            self.pos.items[i] = -1;
            self.shift.items[i] = 0;
            self.usedErase(i);
            return true;
        }
        self.seqPosAdd(i);
        return false;
    }

    /// Ports `llama_kv_cells`'s `pos_div` (llama-kv-cells.h:600 @171527522).
    pub fn posDiv(self: *KvCells, i: u32, d: c_int) void {
        std.debug.assert(self.pos.items[i] != -1);
        const p_old = self.pos.items[i];
        self.seqPosRm(i);
        self.pos.items[i] = @divTrunc(self.pos.items[i], d);
        self.shift.items[i] +%= p_old -% self.pos.items[i];
        self.seqPosAdd(i);
        self.has_shift = true;
    }

    /// Ports `llama_kv_cells`'s `seq_pos_dec` (llama-kv-cells.h:663 @171527522).
    fn seqPosDec(self: *KvCells, s: usize, i: u32) void {
        self.seq_pos[s].erase(.{ .pos = self.pos.items[i], .cell = i });

        self.seq_bits[s].items[i / 64] &= ~(@as(u64, 1) << @intCast(i % 64));
    }

    /// Ports `llama_kv_cells`'s `seq_pos_inc` (llama-kv-cells.h:671 @171527522).
    fn seqPosInc(self: *KvCells, s: usize, i: u32) void {
        self.seq_pos[s].insert(.{ .pos = self.pos.items[i], .cell = i });

        if (self.seq_bits[s].items.len == 0) {
            self.seq_bits[s].appendNTimes(std.heap.c_allocator, 0, (self.pos.items.len + 63) / 64) catch oom();
        }

        self.seq_bits[s].items[i / 64] |= @as(u64, 1) << @intCast(i % 64);
    }

    /// Ports `llama_kv_cells`'s `seq_pos_rm` (llama-kv-cells.h:682 @171527522).
    fn seqPosRm(self: *KvCells, i: u32) void {
        var it = self.seq.items[i].iterator(.{});
        while (it.next()) |s| self.seqPosDec(s, i);
    }

    /// Ports `llama_kv_cells`'s `seq_pos_add` (llama-kv-cells.h:691 @171527522).
    fn seqPosAdd(self: *KvCells, i: u32) void {
        var it = self.seq.items[i].iterator(.{});
        while (it.next()) |s| self.seqPosInc(s, i);
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(CellExt);
    std.testing.refAllDecls(KvCells);
}

test "positions count per sequence and min/max follow removals" {
    var cells: KvCells = .{};
    defer cells.deinit();
    cells.resize(8);
    cells.posSet(0, 5);
    cells.seqAdd(0, 1);
    cells.posSet(3, 2);
    cells.seqAdd(3, 1);
    cells.posSet(4, 5);
    cells.seqAdd(4, 1);
    try std.testing.expectEqual(@as(i32, 2), cells.seqPosMin(1));
    try std.testing.expectEqual(@as(i32, 5), cells.seqPosMax(1));
    try std.testing.expectEqual(@as(u32, 0), cells.usedMin());
    try std.testing.expectEqual(@as(u32, 5), cells.usedMaxP1());
    _ = cells.seqRm(0, 1);
    try std.testing.expectEqual(@as(i32, 5), cells.seqPosMax(1));
    _ = cells.seqRm(4, 1);
    try std.testing.expectEqual(@as(i32, 2), cells.seqPosMax(1));
    try std.testing.expectEqual(@as(u32, 1), cells.getUsed());
    try std.testing.expectEqual(@as(i32, -1), cells.seqPosMin(0));
}

test "pos_add past zero empties the cell; pos_div truncates" {
    var cells: KvCells = .{};
    defer cells.deinit();
    cells.resize(2);
    cells.posSet(0, 3);
    cells.seqAdd(0, 0);
    try std.testing.expect(cells.posAdd(0, -4));
    try std.testing.expect(cells.isEmpty(0));
    cells.posSet(1, 7);
    cells.seqAdd(1, 0);
    cells.posDiv(1, 2);
    try std.testing.expectEqual(@as(i32, 3), cells.posGet(1));
    try std.testing.expectEqual(@as(i32, 4), cells.getShift(1));
}

test "seq_pos_tok_le finds the nearest cell at or before a position" {
    var cells: KvCells = .{};
    defer cells.deinit();
    cells.resize(6);
    // Two cells share position 4; the higher index wins.
    for ([_]struct { u32, i32, i32 }{ .{ 0, 1, 10 }, .{ 2, 4, 11 }, .{ 5, 4, 12 }, .{ 3, 7, 13 } }) |e| {
        cells.posSet(e[0], e[1]);
        cells.extSet(e[0], .{ .tok = e[2] });
        cells.seqAdd(e[0], 0);
    }
    try std.testing.expectEqual(@as(i32, -1), cells.seqPosTokLe(0, 0));
    try std.testing.expectEqual(@as(i32, 10), cells.seqPosTokLe(0, 3));
    try std.testing.expectEqual(@as(i32, 12), cells.seqPosTokLe(0, 4));
    try std.testing.expectEqual(@as(i32, 13), cells.seqPosTokLe(0, 100));
    // Removing one of the shared positions keeps the other.
    _ = cells.seqRm(5, 0);
    try std.testing.expectEqual(@as(i32, 11), cells.seqPosTokLe(0, 6));
    try std.testing.expectEqual(@as(i32, 7), cells.seqPosMax(0));
    try std.testing.expectEqual(@as(i32, -1), cells.seqPosTokLe(1, 6));
}
