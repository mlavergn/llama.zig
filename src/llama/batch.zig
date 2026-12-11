//! Batches: the extended batch, sanitizing one and splitting it into
//! ubatches.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-batch.h`   -- `llama_ubatch`, `llama_batch_ext`,
//!   `llama_batch_allocr`, `llama_batch_compat`
//! - `llama.cpp/src/llama-batch.cpp` -- their bodies, `llama_batch_get_one`,
//!   `llama_batch_init` and `llama_batch_free`, and the `llama_batch_ext_*`
//!   C API's bodies
//! - `llama.cpp/src/llama-cparams.h` -- `LLAMA_MAX_SEQ`
//!
//! All at v1.1.1 (`1579b0254`). Each declaration below names the source file
//! and line it came from. The C entry points are `api/batch.zig`'s.
//!
//! # The extended batch's sequence sets
//!
//! A `llama_batch_ext` entry keeps its sequence ids in a
//! `std::unordered_set<llama_seq_id>`, and `llama_batch_allocr::init` copies
//! them out in its iteration order -- the order `seq_id[i]` then has, whose
//! first element decides coupling, `split_equal`'s sequential test and
//! `llama_batch_compat`'s generated positions. `SeqIdSet` keeps the ids in
//! insertion order and replays that order through `libcxx.I32Map`, which
//! lays the table out as libc++ does (`std::hash<int>` is the value
//! sign-extended). libc++ 22's copy constructor keeps a table's layout, so
//! the C++'s copies of an entry change nothing.
//!
//! # What the C++ leaves to libc++, and why none of it is reproduced
//!
//! Three containers here have an iteration order or layout the standard
//! leaves to the library, and each was checked for whether anything reads it:
//!
//! - **`seq_set_map`, a `std::unordered_map<std::bitset<256>, ...>`, is never
//!   iterated.** It is written at one site and otherwise only looked up by
//!   key (`split_equal`'s five lookups) or cleared, so libc++'s bucket order
//!   and `std::hash<std::bitset>` are unobservable. A Zig hash map keyed on
//!   the 256-bit mask stands in for it.
//! - **`seq_pos[s]`, a `std::set<llama_pos>`, is read only through `empty`,
//!   `size`, `begin` and `rbegin`** -- a distinct count, a minimum and a
//!   maximum. A sorted, de-duplicated list gives all four.
//! - **`used` and `seq_cpl` are `std::vector<bool>`**, read element by
//!   element. Plain `bool`s and bit masks.
//!
//! # Sharing a ubatch's data
//!
//! `llama_ubatch` is copied by value all over libllama, and its arrays live in
//! a `data_t` held by `std`'s `shared_ptr`. `Ubatch` keeps the C++'s fields and
//! makes the reference count explicit: `retain` and `release` stand where the
//! copy constructor and destructor of the `shared_ptr` would run.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");

fn oom() noreturn {
    mod.impl.abort("llama-batch.cpp", 0, "out of memory");
}

/// Ports `LLAMA_MAX_SEQ` (llama-cparams.h:8 @1579b0254).
pub const max_seq: u32 = 256;

/// Ports `llama_batch_allocr`'s `seq_set_t`, `std::bitset<LLAMA_MAX_SEQ>`:
/// bit `s` is sequence `s`.
pub const SeqSet = u256;

fn bit(s: mod.impl.llama_c.llama_seq_id) SeqSet {
    return @as(SeqSet, 1) << @intCast(s);
}

/// A `std`'s `vector`'s `data()` for a vector that has only ever been resized:
/// null while it is empty, as libc++'s is before its first allocation. The
/// debug log prints these pointers, so null is observable.
fn dataPtr(comptime T: type, list: *std.ArrayList(T)) [*c]T {
    return if (list.items.len == 0) null else list.items.ptr;
}

fn cInt(v: u32) c_int {
    return @bitCast(v);
}

// -----------------------------------------------------------------------------
// llama_ubatch

/// Mirrors `llama_pool_span_type` (llama-ext.h:140 @1579b0254): the role of a
/// span, read by a decision head (clef, vllm-decision2).
pub const SpanType = enum(c_int) {
    /// Pooled with the context pooling type.
    default = 0,
    /// Text of a question.
    decision_question_noul = 1,
    decision_question_choice = 2,
    decision_question_score = 3,
    /// Text of an option.
    decision_option = 4,
};

/// Mirrors `llama_ubatch_span` (llama-batch.h:93 @1579b0254): a span of a
/// ubatch, see `llama_batch_ext_set_pool_span`.
pub const UbatchSpan = struct {
    id: i32,
    /// See `SpanType`.
    type: i32,
    /// `[start, end)` in ubatch token indices.
    start: i32,
    end: i32,
};

/// Ports `llama_ubatch_get_spans` (llama-batch.cpp:15 @1579b0254).
///
/// Return: the spans of the ubatch, in the order of their first token;
/// owned by the caller.
pub fn ubatchGetSpans(allocator: std.mem.Allocator, ubatch: *const Ubatch) std.ArrayList(UbatchSpan) {
    var res: std.ArrayList(UbatchSpan) = .empty;
    if (ubatch.span == null) {
        return res;
    }

    const n_tokens: i32 = @bitCast(ubatch.n_tokens);
    var i: i32 = 0;
    while (i < n_tokens) {
        var end = i + 1;
        while (end < n_tokens and ubatch.span[@intCast(end)] == ubatch.span[@intCast(i)]) {
            end += 1;
        }
        if (ubatch.span[@intCast(i)] != 0) {
            res.append(allocator, .{ .id = ubatch.span[@intCast(i)], .type = ubatch.span_type[@intCast(i)], .start = i, .end = end }) catch oom();
        }
        i = end;
    }

    return res;
}

/// Ports `llama_ubatch`'s `data_t` (llama-batch.h:67 @1579b0254): the arrays a
/// `Ubatch` built by the allocator points into, with the reference count
/// `std`'s `shared_ptr` keeps beside them.
pub const UbatchData = struct {
    /// The `shared_ptr`'s use count.
    refs: std.atomic.Value(u32) = .init(1),

    token: std.ArrayList(mod.impl.llama_c.llama_token) = .empty,
    embd: std.ArrayList(f32) = .empty,
    embd_state: std.ArrayList(f32) = .empty,
    embd_row: std.ArrayList(i32) = .empty,
    /// The state is this row of `ctx_state_src`'s `h_nextn` device buffer,
    /// empty if none.
    embd_state_row: std.ArrayList(i32) = .empty,
    pos: std.ArrayList(mod.impl.llama_c.llama_pos) = .empty,
    n_seq_id: std.ArrayList(i32) = .empty,
    /// These point into `seq_id_data`.
    seq_id: std.ArrayList([*c]mod.impl.llama_c.llama_seq_id) = .empty,
    seq_id_unq: std.ArrayList(mod.impl.llama_c.llama_seq_id) = .empty,
    seq_idx: std.ArrayList(i32) = .empty,
    output: std.ArrayList(i8) = .empty,
    /// Mixed ubatches only: 1 for an embedding row, 0 for a token.
    type: std.ArrayList(i8) = .empty,
    /// Each token's index in the original batch.
    batch_idxs: std.ArrayList(i32) = .empty,
    span: std.ArrayList(i32) = .empty,
    span_type: std.ArrayList(i32) = .empty,
    attn_scope: std.ArrayList(i32) = .empty,

    seq_id_data: std.ArrayList(mod.impl.llama_c.llama_seq_id) = .empty,

    /// `std::make_shared<llama_ubatch::data_t>()`.
    ///
    /// Return: empty data holding one reference.
    fn create() *UbatchData {
        const d = std.heap.c_allocator.create(UbatchData) catch oom();
        d.* = .{};
        return d;
    }

    fn destroy(self: *UbatchData) void {
        self.token.deinit(std.heap.c_allocator);
        self.embd.deinit(std.heap.c_allocator);
        self.embd_state.deinit(std.heap.c_allocator);
        self.embd_row.deinit(std.heap.c_allocator);
        self.embd_state_row.deinit(std.heap.c_allocator);
        self.pos.deinit(std.heap.c_allocator);
        self.n_seq_id.deinit(std.heap.c_allocator);
        self.seq_id.deinit(std.heap.c_allocator);
        self.seq_id_unq.deinit(std.heap.c_allocator);
        self.seq_idx.deinit(std.heap.c_allocator);
        self.output.deinit(std.heap.c_allocator);
        self.type.deinit(std.heap.c_allocator);
        self.batch_idxs.deinit(std.heap.c_allocator);
        self.span.deinit(std.heap.c_allocator);
        self.span_type.deinit(std.heap.c_allocator);
        self.attn_scope.deinit(std.heap.c_allocator);
        self.seq_id_data.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }
};

/// Ports `llama_ubatch` (llama-batch.h:17 @1579b0254).
///
/// A value type, as in the C++, and default-initializable to the empty
/// ubatch the splitters return when the batch is consumed. Its pointers
/// point into `data` when it is set, and otherwise into memory someone else
/// owns -- the input batch, for the ubatch `initBatch` prints.
///
/// **A plain copy is a borrow.** A copy that outlives the ubatch it was taken
/// from must call `retain` on the source and store the copy, and
/// `release` it when done -- what the C++'s `shared_ptr` copy constructor and
/// destructor do.
pub const Ubatch = struct {
    /// A boolean, kept as `uint32_t` as the C++ does for alignment.
    b_equal_seqs: u32 = 0,

    /// Total tokens, `n_seq_tokens * n_seqs`.
    n_tokens: u32 = 0,
    /// Tokens per sequence set.
    n_seq_tokens: u32 = 0,
    /// Sequence sets in the ubatch.
    n_seqs: u32 = 0,
    /// Unique sequence ids in the ubatch.
    n_seqs_unq: u32 = 0,
    /// Position inputs for each token or embedding.
    n_pos: u32 = 0,

    /// `[n_tokens]`, or null for an embeddings batch.
    token: [*c]mod.impl.llama_c.llama_token = null,
    /// `[n_embd * n_tokens]`, or null for a token batch.
    embd: [*c]f32 = null,
    /// `[n_embd_state * n_tokens]`: the hidden state carried over from a
    /// previous stage (MTP), or null.
    embd_state: [*c]f32 = null,
    /// `[n_tokens]`: the embedding is this row of `ctx_other`'s layer input
    /// device buffer, or null.
    embd_row: [*c]i32 = null,
    /// `[n_tokens * n_pos]`.
    pos: [*c]mod.impl.llama_c.llama_pos = null,
    /// `[n_tokens]`.
    n_seq_id: [*c]i32 = null,
    /// `[n_tokens]`, each `[n_seq_id[i]]`.
    seq_id: [*c][*c]mod.impl.llama_c.llama_seq_id = null,
    /// `[n_seqs_unq]`: the unique sequence ids.
    seq_id_unq: [*c]mod.impl.llama_c.llama_seq_id = null,
    /// `[LLAMA_MAX_SEQ]`: each sequence's index in `seq_id_unq`, or -1.
    seq_idx: [*c]i32 = null,
    /// `[n_tokens]`.
    output: [*c]i8 = null,
    /// `[n_tokens]`, mixed ubatches only: 0 for a token, 1 for an embedding.
    type: [*c]i8 = null,
    /// `[n_tokens]`, or null when no entry has one: see
    /// `llama_batch_ext_set_pool_span`.
    span: [*c]i32 = null,
    /// `[n_tokens]`, or null when no entry has a span.
    span_type: [*c]i32 = null,
    /// `[n_tokens]`, or null when no entry has one: see
    /// `llama_batch_ext_set_attn_scope`.
    attn_scope: [*c]i32 = null,

    /// The arrays above, when this ubatch owns them.
    data: ?*UbatchData = null,

    /// Ports `llama_ubatch`'s `equal_seqs` (llama-batch.h:18 @1579b0254).
    ///
    /// Return: whether every sequence set has `n_seq_tokens` tokens.
    pub fn equalSeqs(self: *const Ubatch) bool {
        return self.b_equal_seqs != 0;
    }

    /// Ports `llama_ubatch`'s `is_pos_2d` (llama-batch.h:27 @1579b0254).
    ///
    /// Return: whether positions are M-RoPE's, three or more per token.
    pub fn isPos2d(self: *const Ubatch) bool {
        return self.n_pos >= 3;
    }

    /// Ports `llama_ubatch`'s `is_mixed` (llama-batch.h:33 @1579b0254).
    ///
    /// Return: whether `type` picks a token or an embedding per row, with
    /// `n_pos` position sections for every row.
    pub fn isMixed(self: *const Ubatch) bool {
        return self.type != null;
    }

    /// Ports `ASSERT_EMBD_OR_TOKEN` (llama-batch.h:104 @1579b0254): aborts
    /// when a mixed ubatch reaches code that takes only tokens or only
    /// embeddings.
    ///
    /// Parameters:
    /// - `file`, `line`: the call site, for the abort message.
    ///
    /// Return: nothing.
    pub fn assertEmbdOrToken(self: *const Ubatch, comptime file: [:0]const u8, comptime line: c_int) void {
        mod.impl.assert(!self.isMixed(), file, line, "!(ubatch).is_mixed() && \"mixed token/embd ubatch is not supported here\"");
    }

    /// Takes a reference to `data`, as copying the C++'s `shared_ptr` does.
    /// The caller then stores a by-value copy and `release`s that copy.
    ///
    /// Return: nothing.
    pub fn retain(self: *const Ubatch) void {
        if (self.data) |d| _ = d.refs.fetchAdd(1, .monotonic);
    }

    /// Drops one reference to `data`, freeing it with the last one, as the
    /// `shared_ptr`'s destructor does; `data` is null afterwards. The
    /// pointers are left as they were and dangle once the data is freed.
    ///
    /// Return: nothing.
    pub fn release(self: *Ubatch) void {
        const d = self.data orelse return;
        self.data = null;
        if (d.refs.fetchSub(1, .acq_rel) == 1) d.destroy();
    }
};

// -----------------------------------------------------------------------------
// The memory module, as far as the allocator asks it

/// What `llama_batch_allocr`'s `init` asks of `llama_memory_i`: the first and
/// last position each sequence holds, -1 for an empty sequence.
///
/// The memory modules are not ported yet; this is the two-method slice of
/// the interface the allocator reads, so it can be gated now.
pub const MemoryPos = struct {
    ctx: *anyopaque,
    seq_pos_min: *const fn (ctx: *anyopaque, seq_id: mod.impl.llama_c.llama_seq_id) mod.impl.llama_c.llama_pos,
    seq_pos_max: *const fn (ctx: *anyopaque, seq_id: mod.impl.llama_c.llama_seq_id) mod.impl.llama_c.llama_pos,

    fn posMin(self: MemoryPos, s: mod.impl.llama_c.llama_seq_id) mod.impl.llama_c.llama_pos {
        return self.seq_pos_min(self.ctx, s);
    }

    fn posMax(self: MemoryPos, s: mod.impl.llama_c.llama_seq_id) mod.impl.llama_c.llama_pos {
        return self.seq_pos_max(self.ctx, s);
    }
};

/// `llama_batch_allocr`'s `pos_set_t`, `std::set<llama_pos>`, read only
/// through `empty`, `size`, `begin` and `rbegin`: a sorted list without
/// duplicates.
const PosSet = struct {
    items: std.ArrayList(mod.impl.llama_c.llama_pos) = .empty,

    fn insert(self: *PosSet, p: mod.impl.llama_c.llama_pos) void {
        var lo: usize = 0;
        var hi: usize = self.items.items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.items.items[mid] < p) lo = mid + 1 else hi = mid;
        }
        if (lo < self.items.items.len and self.items.items[lo] == p) return;
        self.items.insert(std.heap.c_allocator, lo, p) catch oom();
    }
};

// -----------------------------------------------------------------------------
// llama_batch_allocr

/// Ports `llama_batch_allocr` (llama-batch.h:180 @1579b0254): converts a
/// `llama_batch_ext` into the flat `llama_batch` it keeps, sanitizes it,
/// and splits it into ubatches.
pub const BatchAllocr = struct {
    batch: mod.impl.llama_c.llama_batch = .{},

    /// Only for debugging.
    vocab: ?*const mod.vocab.Vocab = null,

    n_pos_per_embd: u32,

    /// Whether a batch may mix token and embedding entries.
    allow_mixed: bool = false,

    n_embd: u32 = 0,
    n_embd_state: u32 = 0,
    n_seq_max: u32 = 0,
    n_outputs: u32 = 0,

    /// The token ids built from the extended batch.
    token_vec: std.ArrayList(mod.impl.llama_c.llama_token) = .empty,
    /// The embeddings built from the extended batch.
    embd_vec: std.ArrayList(f32) = .empty,
    /// Mixed batches only: 1 for an embedding entry, 0 for a token.
    is_embd_vec: std.ArrayList(i8) = .empty,
    /// The state embeddings built from the extended batch, which
    /// `llama_batch` has no slot for.
    state_vec: std.ArrayList(f32) = .empty,
    /// The embedding rows built from the extended batch, which `llama_batch`
    /// has no slot for.
    embd_row_vec: std.ArrayList(i32) = .empty,
    /// The state rows built from the extended batch, which `llama_batch`
    /// has no slot for.
    state_row_vec: std.ArrayList(i32) = .empty,
    /// Flat storage the `seq_id` pointers point into.
    seq_id_data: std.ArrayList(mod.impl.llama_c.llama_seq_id) = .empty,

    pos: std.ArrayList(mod.impl.llama_c.llama_pos) = .empty,
    n_seq_id: std.ArrayList(i32) = .empty,
    seq_id: std.ArrayList([*c]mod.impl.llama_c.llama_seq_id) = .empty,
    seq_id_unq: std.ArrayList(mod.impl.llama_c.llama_seq_id) = .empty,
    seq_idx: std.ArrayList(i32) = .empty,
    output: std.ArrayList(i8) = .empty,
    /// Empty when no entry has one.
    span: std.ArrayList(i32) = .empty,
    n_spans: u32 = 0,
    /// Empty when no entry has a span.
    span_type: std.ArrayList(i32) = .empty,
    /// Empty when no entry has one.
    attn_scope: std.ArrayList(i32) = .empty,

    /// Whether any token in the batch belongs to more than one sequence.
    has_cpl: bool = false,

    /// `seq_pos[s]`: the positions in sequence `s`.
    seq_pos: [max_seq]PosSet = @splat(.{}),
    /// `seq_cpl[s0]` bit `s1`: sequence `s0` is coupled to `s1`.
    seq_cpl: [max_seq]SeqSet = @splat(0),

    /// `seq_set[i]`: the sequence set of token `i`.
    seq_set: std.ArrayList(SeqSet) = .empty,
    /// The indices at which each sequence set appears.
    seq_set_map: std.AutoHashMapUnmanaged(SeqSet, std.ArrayList(i32)) = .empty,

    /// Batch indices of the outputs, in the order the splits met them.
    out_ids: std.ArrayList(i32) = .empty,

    n_used: u32 = 0,

    /// `used[i]`: token `i` went into an earlier ubatch.
    used: std.ArrayList(bool) = .empty,

    debug: c_int = 0,

    /// Ports the constructor of `llama_batch_allocr` (llama-batch.cpp:36
    /// @1579b0254), which reads `LLAMA_BATCH_DEBUG` once, here.
    ///
    /// Parameters:
    /// - `n_pos_per_embd`: positions per token, 4 for M-RoPE.
    /// - `allow_mixed`: whether a batch may mix token and embedding entries.
    ///
    /// Return: an allocator with no batch; free it with `deinit`.
    pub fn init(n_pos_per_embd: u32, allow_mixed: bool) BatchAllocr {
        var self: BatchAllocr = .{ .n_pos_per_embd = n_pos_per_embd, .allow_mixed = allow_mixed };
        self.debug = if (stdlib.env.getenv("LLAMA_BATCH_DEBUG")) |v| stdlib.num.atoiC(v) else 0;
        self.seq_idx.appendNTimes(std.heap.c_allocator, -1, max_seq) catch oom();
        return self;
    }

    /// Return: nothing.
    pub fn deinit(self: *BatchAllocr) void {
        self.token_vec.deinit(std.heap.c_allocator);
        self.embd_vec.deinit(std.heap.c_allocator);
        self.is_embd_vec.deinit(std.heap.c_allocator);
        self.state_vec.deinit(std.heap.c_allocator);
        self.embd_row_vec.deinit(std.heap.c_allocator);
        self.state_row_vec.deinit(std.heap.c_allocator);
        self.seq_id_data.deinit(std.heap.c_allocator);
        self.span.deinit(std.heap.c_allocator);
        self.span_type.deinit(std.heap.c_allocator);
        self.attn_scope.deinit(std.heap.c_allocator);
        self.pos.deinit(std.heap.c_allocator);
        self.n_seq_id.deinit(std.heap.c_allocator);
        self.seq_id.deinit(std.heap.c_allocator);
        self.seq_id_unq.deinit(std.heap.c_allocator);
        self.seq_idx.deinit(std.heap.c_allocator);
        self.output.deinit(std.heap.c_allocator);
        for (&self.seq_pos) |*p| p.items.deinit(std.heap.c_allocator);
        self.seq_set.deinit(std.heap.c_allocator);
        self.clearSeqSetMap();
        self.seq_set_map.deinit(std.heap.c_allocator);
        self.out_ids.deinit(std.heap.c_allocator);
        self.used.deinit(std.heap.c_allocator);
    }

    fn clearSeqSetMap(self: *BatchAllocr) void {
        var it = self.seq_set_map.valueIterator();
        while (it.next()) |v| v.deinit(std.heap.c_allocator);
        self.seq_set_map.clearRetainingCapacity();
    }

    /// Ports `llama_batch_allocr`'s `init` (llama-batch.cpp:49 @1579b0254):
    /// converts the extended batch into the flat batch this allocator keeps,
    /// validates it, and checks it against the memory the extended batch
    /// names.
    ///
    /// Parameters:
    /// - `batch_inp`: the batch; read only during the call.
    /// - `vocab`: the vocabulary, for the debug log; borrowed until the next
    ///   `initBatch` or `deinit`.
    /// - `output_all`: every token is an output.
    ///
    /// Return: whether the batch is valid; what is wrong is logged.
    pub fn initBatch(self: *BatchAllocr, batch_inp: *const BatchExt, vocab: *const mod.vocab.Vocab, output_all: bool) bool {
        const f = "init";
        self.clear();

        self.vocab = vocab;
        self.n_embd = @truncate(if (batch_inp.n_embd > 0) batch_inp.n_embd else batch_inp.n_embd_inp);
        self.n_embd_state = @truncate(batch_inp.n_embd_state);
        self.n_seq_max = @bitCast(batch_inp.n_seq_max);

        const toks = batch_inp.tokens.items;
        const n_tok: i32 = @truncate(@as(isize, @bitCast(toks.len)));

        mod.impl.assert(n_tok > 0, "llama-batch.cpp", 62, "n_tok > 0");
        const n_tokens: usize = @intCast(n_tok);

        if (self.n_seq_max > max_seq) {
            mod.impl.logError("%s: n_seq_max = %d > %d\n", .{ f, cInt(self.n_seq_max), cInt(max_seq) });
            return false;
        }

        const mem = batch_inp.mem;
        const n_seq_max = self.n_seq_max;

        //
        // the content types: an entry carries a token id, an embedding, or
        // both; all carry the same, or tokens and embeddings mix; a state
        // embedding (MTP hook batches) is set on every entry or on none; an
        // embedding row (an embedding read from a device buffer) is set on
        // every entry or on none, with no token id or embedding
        //

        var n_tok_only: i32 = 0;
        var n_embd_only: i32 = 0;
        var n_both: i32 = 0;

        const has_state = toks[0].has_state;
        const has_row = toks[0].embd_row >= 0;
        const has_state_row = toks[0].state_row >= 0;

        if (has_state and has_state_row) {
            mod.impl.logError("%s: the entries have a state embedding and a state row\n", .{f});
            return false;
        }

        for (toks, 0..) |*t, i| {
            const is_tok = t.id != null_token;
            const is_emb = t.has_embd;
            const is_row = t.embd_row >= 0;

            if (is_row != has_row) {
                mod.impl.logError("%s: all entries in the batch must have the same embd row presence\n", .{f});
                return false;
            }

            if (is_row) {
                if (is_tok or is_emb) {
                    mod.impl.logError("%s: entry %d has an embd row and a token id or embedding\n", .{ f, @as(i32, @intCast(i)) });
                    return false;
                }
            } else if (!is_tok and !is_emb) {
                mod.impl.logError("%s: entry %d has neither a token id nor an embedding\n", .{ f, @as(i32, @intCast(i)) });
                return false;
            }

            if (t.has_state != has_state) {
                mod.impl.logError("%s: all entries in the batch must have the same state embedding presence\n", .{f});
                return false;
            }

            if ((t.state_row >= 0) != has_state_row) {
                mod.impl.logError("%s: all entries in the batch must have the same state row presence\n", .{f});
                return false;
            }

            n_tok_only += @intFromBool(is_tok and !is_emb);
            n_embd_only += @intFromBool(is_emb and !is_tok);
            n_both += @intFromBool(is_tok and is_emb);
        }

        if (n_both > 0 and n_both != n_tok) {
            mod.impl.logError("%s: entries with both a token id and an embedding cannot be mixed with other entries\n", .{f});
            return false;
        }

        const mixed = n_tok_only > 0 and n_embd_only > 0;

        if (mixed and !self.allow_mixed) {
            mod.impl.logError("%s: this model or context does not support batches mixing token and embedding entries\n", .{f});
            return false;
        }

        const has_token = n_tok_only > 0 or n_both > 0;
        const has_embd = n_embd_only > 0 or n_both > 0;

        if (mixed) {
            self.is_embd_vec.resize(std.heap.c_allocator, n_tokens) catch oom();
            for (toks, 0..) |*t, i| self.is_embd_vec.items[i] = @intFromBool(t.has_embd);
        }

        //
        // the flat token and embedding arrays
        //

        if (has_token) {
            self.token_vec.resize(std.heap.c_allocator, n_tokens) catch oom();
            for (toks, 0..) |*t, i| {
                if (mixed and self.is_embd_vec.items[i] != 0) {
                    self.token_vec.items[i] = 0; // a placeholder
                    continue;
                }
                const id = t.id;
                if (id < 0 or id >= batch_inp.n_vocab) {
                    mod.impl.logError("%s: invalid token[%d] = %d\n", .{ f, @as(i32, @intCast(i)), id });
                    return false;
                }
                self.token_vec.items[i] = id;
            }
        }

        const n_embd: usize = self.n_embd;
        if (mixed) {
            self.embd_vec.appendNTimes(std.heap.c_allocator, 0, n_tokens * n_embd) catch oom();
            for (toks, 0..) |*t, i| {
                if (self.is_embd_vec.items[i] != 0) {
                    @memcpy(self.embd_vec.items[i * n_embd ..][0..n_embd], batch_inp.embd.items[t.embd_off..][0..n_embd]);
                }
            }
        } else if (has_embd) {
            // as the entries filled it, which is the entries' order only
            // when each one's embedding was set in turn, as the C++ copies
            self.embd_vec.appendSlice(std.heap.c_allocator, batch_inp.embd.items) catch oom();
        }

        if (has_state) {
            // as the entries filled it, as for the embeddings
            self.state_vec.appendSlice(std.heap.c_allocator, batch_inp.state.items) catch oom();
        }

        if (has_row) {
            self.embd_row_vec.resize(std.heap.c_allocator, n_tokens) catch oom();
            for (toks, 0..) |*t, i| self.embd_row_vec.items[i] = t.embd_row;
        }

        if (has_state_row) {
            self.state_row_vec.resize(std.heap.c_allocator, n_tokens) catch oom();
            for (toks, 0..) |*t, i| self.state_row_vec.items[i] = t.state_row;
        }

        //
        // the flat positions, section-major: pos[j*n_tok + i] is section j of
        // entry i; a token entry is [p, p, p, 0] (M-RoPE's text position),
        // an embedding entry its positions as they are
        //

        const n_pos: usize = self.n_pos_per_embd;
        self.pos.resize(std.heap.c_allocator, n_tokens * n_pos) catch oom();
        for (toks, 0..) |*tok, i| {
            const expand = tok.id != null_token;
            for (0..n_pos) |j| {
                var p = tok.pos[j];
                if (expand) {
                    p = if (j < 3) tok.pos[0] else 0;
                }
                self.pos.items[j * n_tokens + i] = p;
            }
        }

        //
        // n_seq_id and seq_id
        //

        self.n_seq_id.resize(std.heap.c_allocator, n_tokens) catch oom();
        self.seq_id.resize(std.heap.c_allocator, n_tokens + 1) catch oom();
        self.seq_id.items[n_tokens] = null;

        {
            var total: usize = 0;
            for (toks) |*t| total += t.seq_ids.count();
            self.seq_id_data.ensureTotalCapacity(std.heap.c_allocator, total) catch oom();

            for (toks) |*t| {
                const n = t.seq_ids.count();
                const dst = self.seq_id_data.addManyAsSliceAssumeCapacity(n);
                t.seq_ids.ordered(dst);
            }

            var off: usize = 0;
            for (toks, 0..) |*t, i| {
                self.n_seq_id.items[i] = @intCast(t.seq_ids.count());
                self.seq_id.items[i] = self.seq_id_data.items.ptr + off;
                off += @intCast(self.n_seq_id.items[i]);

                var s: i32 = 0;
                while (s < self.n_seq_id.items[i]) : (s += 1) {
                    const id = self.seq_id.items[i][@intCast(s)];
                    if (id < 0 or id >= @as(mod.impl.llama_c.llama_seq_id, @bitCast(n_seq_max))) {
                        mod.impl.logError("%s: invalid seq_id[%d][%d] = %d >= %d\n", .{ f, @as(i32, @intCast(i)), s, id, cInt(n_seq_max) });
                        return false;
                    }
                }
            }
        }

        //
        // the output flags
        //

        {
            self.output.resize(std.heap.c_allocator, n_tokens) catch oom();
            for (toks, 0..) |*t, i| self.output.items[i] = @intFromBool(t.output);

            if (output_all) {
                var warn = false;
                for (self.output.items) |o| {
                    if (o == 0) {
                        warn = true;
                        break;
                    }
                }
                if (warn) {
                    mod.impl.logWarn("%s: embeddings required but some input tokens were not marked as outputs -> overriding\n", .{f});
                    @memset(self.output.items, 1);
                }
            }
        }

        // kept empty when no entry has one
        for (toks, 0..) |*t, i| {
            if (t.span != 0) {
                if (self.span.items.len < n_tokens) {
                    self.span.appendNTimes(std.heap.c_allocator, 0, n_tokens - self.span.items.len) catch oom();
                }
                if (self.span_type.items.len < n_tokens) {
                    self.span_type.appendNTimes(std.heap.c_allocator, @intCast(@backingInt(SpanType.default)), n_tokens - self.span_type.items.len) catch oom();
                }
                self.span.items[i] = t.span;
                if (batch_inp.span_types.get(t.span)) |ty| {
                    self.span_type.items[i] = ty;
                }
            }
            if (t.attn_scope != 0) {
                if (self.attn_scope.items.len < n_tokens) {
                    self.attn_scope.appendNTimes(std.heap.c_allocator, 0, n_tokens - self.attn_scope.items.len) catch oom();
                }
                self.attn_scope.items[i] = t.attn_scope;
            }
        }

        // a span is one run of entries in one sequence
        if (self.span.items.len != 0) {
            var seen: std.AutoHashMapUnmanaged(i32, void) = .empty;
            defer seen.deinit(std.heap.c_allocator);
            for (0..n_tokens) |i| {
                if (self.span.items[i] == 0) {
                    continue;
                }
                if (i > 0 and self.span.items[i - 1] == self.span.items[i]) {
                    if (!toks[i].seq_ids.eql(&toks[i - 1].seq_ids)) {
                        mod.impl.logError("%s: the entries of span %d are not in the same sequence\n", .{ f, self.span.items[i] });
                        return false;
                    }
                    continue;
                }
                const gop = seen.getOrPut(std.heap.c_allocator, self.span.items[i]) catch oom();
                if (gop.found_existing) {
                    mod.impl.logError("%s: the entries of span %d are not next to each other\n", .{ f, self.span.items[i] });
                    return false;
                }
            }
            self.n_spans = seen.count();
        }

        //
        // the flat batch, over the arrays above
        //

        self.batch.n_tokens = n_tok;
        self.batch.token = if (has_token) dataPtr(mod.impl.llama_c.llama_token, &self.token_vec) else null;
        self.batch.embd = if (has_embd) dataPtr(f32, &self.embd_vec) else null;
        self.batch.pos = dataPtr(mod.impl.llama_c.llama_pos, &self.pos);
        self.batch.n_seq_id = dataPtr(i32, &self.n_seq_id);
        self.batch.seq_id = dataPtr([*c]mod.impl.llama_c.llama_seq_id, &self.seq_id);
        self.batch.logits = dataPtr(i8, &self.output);

        //
        // compute stats
        //

        for (0..n_tokens) |i| {
            self.n_outputs += @intFromBool(self.batch.logits[i] != 0);
        }

        self.has_cpl = false;

        // coupled sequences: pairs that share at least one token
        for (0..n_tokens) |i| {
            var s: usize = 0;
            while (s < self.batch.n_seq_id[i]) : (s += 1) {
                const s1 = self.batch.seq_id[i][s];

                self.seq_pos[@intCast(s1)].insert(self.batch.pos[i]);

                if (s > 0) {
                    // s1 is coupled to s0; the other direction is not tracked
                    const s0 = self.batch.seq_id[i][0];
                    self.seq_cpl[@intCast(s1)] |= bit(s0);

                    self.has_cpl = true;
                }
            }
        }

        // each token's sequence set, and the unique sequence ids
        {
            var seq_set_unq: SeqSet = 0;

            for (0..n_tokens) |i| {
                var cur: SeqSet = 0;
                var s: usize = 0;
                while (s < self.batch.n_seq_id[i]) : (s += 1) {
                    const seq_id = self.batch.seq_id[i][s];
                    cur |= bit(seq_id);
                    seq_set_unq |= bit(seq_id);
                }

                self.seq_set.append(std.heap.c_allocator, cur) catch oom();
                const gop = self.seq_set_map.getOrPut(std.heap.c_allocator, cur) catch oom();
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                gop.value_ptr.append(std.heap.c_allocator, @intCast(i)) catch oom();
            }

            for (0..n_seq_max) |s| {
                if (seq_set_unq & bit(@intCast(s)) != 0) {
                    self.seq_idx.items[s] = @intCast(self.seq_id_unq.items.len);
                    self.seq_id_unq.append(std.heap.c_allocator, @intCast(s)) catch oom();
                }
            }
        }

        if (self.debug > 0) {
            mod.impl.logDebug("%s: input batch info:\n", .{f});

            const ubatch: Ubatch = .{
                .b_equal_seqs = 0,
                .n_tokens = @intCast(self.batch.n_tokens),
                .n_seq_tokens = 1,
                .n_seqs = @intCast(self.batch.n_tokens),
                .n_seqs_unq = @intCast(self.seq_id_unq.items.len),
                .n_pos = self.n_pos_per_embd,
                .token = self.batch.token,
                .embd = self.batch.embd,
                .embd_state = dataPtr(f32, &self.state_vec),
                .embd_row = dataPtr(i32, &self.embd_row_vec),
                .pos = self.batch.pos,
                .n_seq_id = self.batch.n_seq_id,
                .seq_id = self.batch.seq_id,
                .seq_id_unq = self.seq_id_unq.items.ptr,
                .seq_idx = self.seq_idx.items.ptr,
                .output = self.batch.logits,
                .type = dataPtr(i8, &self.is_embd_vec),
                .span = dataPtr(i32, &self.span),
                .span_type = dataPtr(i32, &self.span_type),
                .attn_scope = dataPtr(i32, &self.attn_scope),
                .data = null,
            };

            self.ubatchPrint(&ubatch, self.debug);

            mod.impl.logDebug("%s:   seq       = [\n", .{f});
            var ss: std.ArrayList(u8) = .empty;
            defer ss.deinit(std.heap.c_allocator);
            for (0..max_seq) |s0| {
                if (self.seq_pos[s0].items.items.len == 0) continue;

                ss.clearRetainingCapacity();
                for (0..max_seq) |s1| {
                    if (self.seq_cpl[s0] & bit(@intCast(s1)) != 0) {
                        ss.print(std.heap.c_allocator, "{d} ", .{s1}) catch oom();
                    }
                }
                if (ss.items.len == 0) ss.append(std.heap.c_allocator, '-') catch oom();
                ss.append(std.heap.c_allocator, 0) catch oom();

                const s: mod.impl.llama_c.llama_seq_id = @intCast(s0);
                mod.impl.logDebug("%s:  %4d: pos = [%4d, %4d], cpl = %s\n", .{ f, s, self.seqPosMin(s), self.seqPosMax(s), @as([*:0]const u8, @ptrCast(ss.items.ptr)) });
            }
            mod.impl.logDebug("%s:   ]\n", .{f});
        }

        //
        // consistency checks
        //

        if (self.n_pos_per_embd > 1) {
            // in a mixed batch, the first entry of each sequence picks the rule
            var seq_first_embd: [max_seq]i8 = @splat(if (self.batch.token != null) 0 else 1);
            if (mixed) {
                var seen: [max_seq]bool = @splat(false);
                for (0..n_tokens) |i| {
                    var s: usize = 0;
                    while (s < self.batch.n_seq_id[i]) : (s += 1) {
                        const sid: usize = @intCast(self.batch.seq_id[i][s]);
                        if (!seen[sid]) {
                            seen[sid] = true;
                            seq_first_embd[sid] = self.is_embd_vec.items[i];
                        }
                    }
                }
            }

            // M-RoPE: positions may jump forward, and need not be continuous
            for (0..n_seq_max) |su| {
                if (self.seq_pos[su].items.items.len == 0) continue;
                const s: mod.impl.llama_c.llama_seq_id = @intCast(su);

                const p0: mod.impl.llama_c.llama_pos = if (mem) |m| m.posMax(s) else -1;

                if (seq_first_embd[su] == 0) {
                    if (p0 >= 0 and p0 >= self.seqPosMin(s)) {
                        mod.impl.logError(
                            "%s: the tokens of sequence %d in the input batch have inconsistent sequence positions:\n" ++
                                " - the last position stored in the memory module of the context (i.e. the KV cache) for sequence %d is X = %d\n" ++
                                " - the tokens for sequence %d in the input batch have a starting position of Y = %d\n" ++
                                " for M-RoPE, it is required that the position satisfies: X < Y\n",
                            .{ f, s, s, p0, s, self.seqPosMin(s) },
                        );
                        return false;
                    }
                } else {
                    // embedding inputs can have overlapping positions
                    if (p0 >= 0 and p0 > self.seqPosMin(s)) {
                        mod.impl.logError(
                            "%s: the tokens of sequence %d in the input batch have inconsistent sequence positions:\n" ++
                                " - the last position stored in the memory module of the context (i.e. the KV cache) for sequence %d is X = %d\n" ++
                                " - the tokens for sequence %d in the input batch have a starting position of Y = %d\n" ++
                                " for M-RoPE, it is required that the position satisfies: X <= Y\n",
                            .{ f, s, s, p0, s, self.seqPosMin(s) },
                        );
                        return false;
                    }
                }
            }
        } else {
            for (0..n_seq_max) |su| {
                if (self.seq_pos[su].items.items.len == 0) continue;
                const s: mod.impl.llama_c.llama_seq_id = @intCast(su);

                const p0: mod.impl.llama_c.llama_pos = if (mem) |m| m.posMax(s) else -1;

                if (p0 >= 0) {
                    if (self.seqPosMin(s) != p0 + 1) {
                        mod.impl.logError(
                            "%s: the tokens of sequence %d in the input batch have inconsistent sequence positions:\n" ++
                                " - the last position stored in the memory module of the context (i.e. the KV cache) for sequence %d is X = %d\n" ++
                                " - the tokens for sequence %d in the input batch have a starting position of Y = %d\n" ++
                                " it is required that the sequence positions remain consecutive: Y = X + 1\n",
                            .{ f, s, s, p0, s, self.seqPosMin(s) },
                        );
                        return false;
                    }
                }

                if (self.seqPosMax(s) - self.seqPosMin(s) + 1 > @as(c_int, @intCast(self.seq_pos[su].items.items.len))) {
                    mod.impl.logError("%s: sequence %d positions are not continuous\n", .{ f, s });
                    return false;
                }
            }
        }

        if (mem) |m| {
            for (0..n_seq_max) |s0| {
                for (0..n_seq_max) |s1| {
                    if (self.seq_cpl[s0] & bit(@intCast(s1)) != 0) {
                        const a: mod.impl.llama_c.llama_seq_id = @intCast(s0);
                        const b: mod.impl.llama_c.llama_seq_id = @intCast(s1);
                        if (m.posMin(a) != m.posMin(b) or m.posMax(a) != m.posMax(b)) {
                            mod.impl.logError("%s: sequence %d is coupled to %d in the input batch, but have divereged\n", .{ f, a, b });
                            return false;
                        }
                    }
                }
            }
        }

        // disallow partial sequence sub-sets, and decreasing positions within
        // a sequence (the C++'s comment has a diagram of each)
        {
            var cur_seq_set: [max_seq]SeqSet = @splat(0);
            for (0..n_seq_max) |s| cur_seq_set[s] = ~@as(SeqSet, 0);

            var cur_seq_pos: [max_seq]mod.impl.llama_c.llama_pos = @splat(-1);

            for (0..n_tokens) |i| {
                const pos = self.batch.pos[i];

                var s: usize = 0;
                while (s < self.batch.n_seq_id[i]) : (s += 1) {
                    const seq_id = self.batch.seq_id[i][s];
                    const sid: usize = @intCast(seq_id);

                    cur_seq_set[sid] &= self.seq_set.items[i];

                    if (cur_seq_set[sid] == 0) {
                        mod.impl.logError("%s: sequence %d belongs to incompatible sequence sets (not allowed)\n", .{ f, seq_id });
                        return false;
                    }

                    if (pos < cur_seq_pos[sid]) {
                        mod.impl.logError("%s: sequence %d positions are decreasing (not allowed)\n", .{ f, seq_id });
                        return false;
                    }

                    cur_seq_pos[sid] = pos;
                }
            }
        }

        self.splitReset();

        return true;
    }

    /// Ports `llama_batch_allocr`'s `ubatch_reserve` (llama-batch.cpp:592
    /// @1579b0254): a well-defined ubatch of `n_seqs` sequences of
    /// `n_seq_tokens` tokens, all zero, for sizing compute buffers. It clears
    /// the allocator's batch.
    ///
    /// Parameters:
    /// - `n_seq_tokens`: tokens per sequence.
    /// - `n_seqs`: sequences, at most `LLAMA_MAX_SEQ`.
    ///
    /// Return: the ubatch, holding one reference the caller must `release`.
    pub fn ubatchReserve(self: *BatchAllocr, n_seq_tokens: u32, n_seqs: u32) Ubatch {
        const n_tokens = n_seq_tokens *% n_seqs;

        self.clear();
        self.splitReset();

        const n_pos_all: usize = @as(usize, n_tokens) * self.n_pos_per_embd;

        const udata = UbatchData.create();

        udata.token.appendNTimes(std.heap.c_allocator, 0, n_tokens) catch oom();
        udata.pos.appendNTimes(std.heap.c_allocator, 0, n_pos_all) catch oom();
        udata.n_seq_id.appendNTimes(std.heap.c_allocator, 0, n_tokens) catch oom();
        udata.seq_id.appendNTimes(std.heap.c_allocator, null, n_tokens) catch oom();
        udata.seq_idx.appendNTimes(std.heap.c_allocator, -1, max_seq) catch oom();
        udata.output.appendNTimes(std.heap.c_allocator, 0, n_tokens) catch oom();

        for (0..n_seqs) |s| {
            udata.seq_idx.items[s] = @intCast(s);
            udata.seq_id_unq.append(std.heap.c_allocator, @intCast(s)) catch oom();
        }

        return .{
            .b_equal_seqs = 1,
            .n_tokens = n_tokens,
            .n_seq_tokens = n_seq_tokens,
            .n_seqs = n_seqs,
            .n_seqs_unq = n_seqs,
            .n_pos = self.n_pos_per_embd,
            .token = dataPtr(mod.impl.llama_c.llama_token, &udata.token),
            .embd = null,
            .pos = dataPtr(mod.impl.llama_c.llama_pos, &udata.pos),
            .n_seq_id = dataPtr(i32, &udata.n_seq_id),
            .seq_id = dataPtr([*c]mod.impl.llama_c.llama_seq_id, &udata.seq_id),
            .seq_id_unq = dataPtr(mod.impl.llama_c.llama_seq_id, &udata.seq_id_unq),
            .seq_idx = dataPtr(i32, &udata.seq_idx),
            .output = dataPtr(i8, &udata.output),
            .type = null,
            .span = null,
            .span_type = null,
            .attn_scope = null,
            .data = udata,
        };
    }

    /// Ports `llama_batch_allocr`'s `get_batch` (llama-batch.cpp:645 @1579b0254).
    ///
    /// Return: the sanitized batch, borrowed from the allocator.
    pub fn getBatch(self: *const BatchAllocr) *const mod.impl.llama_c.llama_batch {
        return &self.batch;
    }

    /// Ports `llama_batch_allocr`'s `get_n_tokens` (llama-batch.cpp:649 @1579b0254).
    ///
    /// Return: the batch's token count.
    pub fn getNTokens(self: *const BatchAllocr) u32 {
        return @bitCast(self.batch.n_tokens);
    }

    /// Ports `llama_batch_allocr`'s `get_n_outputs` (llama-batch.cpp:653 @1579b0254).
    ///
    /// Return: how many tokens are outputs.
    pub fn getNOutputs(self: *const BatchAllocr) u32 {
        return self.n_outputs;
    }

    /// Ports `llama_batch_allocr`'s `get_n_used` (llama-batch.cpp:657 @1579b0254).
    ///
    /// Return: how many tokens the splits since `splitReset` took.
    pub fn getNUsed(self: *const BatchAllocr) u32 {
        return self.n_used;
    }

    /// Ports `llama_batch_allocr`'s `has_spans` (llama-batch.cpp:661 @1579b0254).
    pub fn hasSpans(self: *const BatchAllocr) bool {
        return self.span.items.len != 0;
    }

    /// Ports `llama_batch_allocr`'s `get_n_spans` (llama-batch.cpp:665 @1579b0254).
    pub fn getNSpans(self: *const BatchAllocr) u32 {
        return self.n_spans;
    }

    /// Ports `llama_batch_allocr`'s `get_out_ids` (llama-batch.cpp:669 @1579b0254).
    ///
    /// Return: the output indices in the order the splits met them; the
    /// list is the allocator's, and the caller may change it, as the C++'s
    /// non-const reference allows.
    pub fn getOutIds(self: *BatchAllocr) *std.ArrayList(i32) {
        return &self.out_ids;
    }

    /// Ports `llama_batch_allocr`'s `seq_pos_min` (llama-batch.cpp:673 @1579b0254).
    ///
    /// Parameters:
    /// - `seq_id`: the sequence, in `[0, LLAMA_MAX_SEQ)`.
    ///
    /// Return: its smallest position in the batch, or -1 when it has none.
    pub fn seqPosMin(self: *const BatchAllocr, seq_id: mod.impl.llama_c.llama_seq_id) mod.impl.llama_c.llama_pos {
        const p = self.seq_pos[@intCast(seq_id)].items.items;
        return if (p.len == 0) -1 else p[0];
    }

    /// Ports `llama_batch_allocr`'s `seq_pos_max` (llama-batch.cpp:677 @1579b0254).
    ///
    /// Parameters:
    /// - `seq_id`: the sequence, in `[0, LLAMA_MAX_SEQ)`.
    ///
    /// Return: its largest position in the batch, or -1 when it has none.
    pub fn seqPosMax(self: *const BatchAllocr, seq_id: mod.impl.llama_c.llama_seq_id) mod.impl.llama_c.llama_pos {
        const p = self.seq_pos[@intCast(seq_id)].items.items;
        return if (p.len == 0) -1 else p[p.len - 1];
    }

    /// Ports `llama_batch_allocr`'s `split_reset` (llama-batch.cpp:681
    /// @1579b0254): call once before splitting.
    ///
    /// Return: nothing.
    pub fn splitReset(self: *BatchAllocr) void {
        self.out_ids.clearRetainingCapacity();

        self.n_used = 0;

        self.used.clearRetainingCapacity();
        self.used.appendNTimes(std.heap.c_allocator, false, self.getNTokens()) catch oom();
    }

    /// Ports `llama_batch_allocr`'s `split_simple` (llama-batch.cpp:690
    /// @1579b0254): the next `n_ubatch` unused tokens, in batch order, as
    /// sequence sets of one token each.
    ///
    /// Parameters:
    /// - `n_ubatch`: the most tokens to take.
    ///
    /// Return: the ubatch, holding one reference the caller must `release`;
    /// empty when the batch is consumed.
    pub fn splitSimple(self: *BatchAllocr, n_ubatch: u32) Ubatch {
        const used = self.used.items;

        // the first unused token
        var cur_idx: usize = 0;
        while (cur_idx < used.len and used[cur_idx]) cur_idx += 1;

        if (cur_idx >= used.len) return .{};

        var idxs: std.ArrayList(i32) = .empty;
        defer idxs.deinit(std.heap.c_allocator);

        while (true) {
            idxs.append(std.heap.c_allocator, @intCast(cur_idx)) catch oom();

            used[cur_idx] = true;
            self.n_used += 1;

            cur_idx += 1;

            if (cur_idx >= used.len) break;

            if (idxs.items.len >= n_ubatch) break;
        }

        return self.ubatchAdd(idxs.items, @intCast(idxs.items.len), false);
    }

    fn seqSetIdxs(self: *BatchAllocr, set: SeqSet) []i32 {
        return self.seq_set_map.getPtr(set).?.items;
    }

    /// Ports `llama_batch_allocr`'s `split_equal` (llama-batch.cpp:724
    /// @1579b0254): ubatches of non-overlapping sequence sets with the same
    /// number of tokens each.
    ///
    /// Parameters:
    /// - `n_ubatch`: the most tokens to take -- though when more than
    ///   `n_ubatch` sequence sets qualify, `n_ubatch + 1` sets of one token
    ///   are taken, as in the C++.
    /// - `sequential`: the sets' first sequence ids must increase by one; not
    ///   allowed with coupled sequences, which logs an error.
    /// - `n_keep_tail`: the fewest trailing tokens of a sequence that must
    ///   land in one ubatch; 0 for no constraint, else below `n_ubatch`.
    ///
    /// Return: the ubatch, holding one reference the caller must `release`;
    /// empty when the batch is consumed or the split is refused.
    pub fn splitEqual(self: *BatchAllocr, n_ubatch: u32, sequential: bool, n_keep_tail: u32) Ubatch {
        if (sequential and self.has_cpl) {
            mod.impl.logError("%s: sequential split is not supported when there are coupled sequences in the input batch (you may need to use the -kvu flag)\n", .{"split_equal"});
            return .{};
        }

        const used = self.used.items;

        var cur_seq_set: std.ArrayList(SeqSet) = .empty;
        defer cur_seq_set.deinit(std.heap.c_allocator);

        var last_seq_id: mod.impl.llama_c.llama_seq_id = -1;

        // the non-overlapping sequence sets in this ubatch
        for (0..@as(usize, @intCast(self.batch.n_tokens))) |i| {
            if (used[i]) continue;

            var add = true;

            for (cur_seq_set.items) |s| {
                if (s & self.seq_set.items[i] != 0) {
                    add = false;
                    break;
                }
            }

            // accept only increasing sequence ids
            if (sequential) {
                add = add and (cur_seq_set.items.len == 0 or self.batch.seq_id[i][0] == last_seq_id + 1);
            }

            if (add) {
                cur_seq_set.append(std.heap.c_allocator, self.seq_set.items[i]) catch oom();

                last_seq_id = self.batch.seq_id[i][0];

                if (cur_seq_set.items.len > n_ubatch) break;
            }
        }

        var n_seqs: u32 = @intCast(cur_seq_set.items.len);

        if (n_seqs == 0) return .{};

        // each sequence set's current batch index
        const cur_idx = std.heap.c_allocator.alloc(i32, n_seqs) catch oom();
        defer std.heap.c_allocator.free(cur_idx);
        @memset(cur_idx, 0);

        for (0..n_seqs) |s| {
            const list = self.seqSetIdxs(cur_seq_set.items[s]);
            while (used[@intCast(list[@intCast(cur_idx[s])])]) cur_idx[s] += 1;
        }

        // each sequence set's batch indices, concatenated at the end
        const idxs_per_seq = std.heap.c_allocator.alloc(std.ArrayList(i32), n_seqs) catch oom();
        @memset(idxs_per_seq, .empty);
        defer {
            for (idxs_per_seq) |*l| l.deinit(std.heap.c_allocator);
            std.heap.c_allocator.free(idxs_per_seq);
        }

        while (true) {
            // expand only while every set has another unused token
            var can_expand = true;

            for (0..n_seqs) |s| {
                if (cur_idx[s] >= @as(i32, @intCast(self.seqSetIdxs(cur_seq_set.items[s]).len))) {
                    can_expand = false;
                    break;
                }
            }

            if (!can_expand) break;

            for (0..n_seqs) |s| {
                const idx = self.seqSetIdxs(cur_seq_set.items[s])[@intCast(cur_idx[s])];

                idxs_per_seq[s].append(std.heap.c_allocator, idx) catch oom();

                used[@intCast(idx)] = true;
                self.n_used += 1;

                cur_idx[s] += 1;
            }

            if ((idxs_per_seq[0].items.len + 1) * n_seqs > n_ubatch) break;
        }

        // with n_keep_tail, keep only the sets that finish here or leave at
        // least n_keep_tail tokens for later, so no set's trailing
        // n_keep_tail tokens are split across ubatches
        if (n_keep_tail > 0) {
            mod.impl.assert(n_ubatch > n_keep_tail, "llama-batch.cpp", 823, "n_ubatch > n_keep_tail");

            const Remaining = struct {
                fn of(a: *BatchAllocr, sets: []const SeqSet, idx: []const i32, s: usize) u32 {
                    return @truncate(a.seqSetIdxs(sets[s]).len -% @as(usize, @intCast(idx[s])));
                }
            };

            // the longest prefix of sets that satisfy it, keeping the
            // sequence ids sequential
            var n_keep: u32 = 0;
            while (n_keep < n_seqs) {
                const remaining = Remaining.of(self, cur_seq_set.items, cur_idx, n_keep);

                if (remaining != 0 and remaining < n_keep_tail) break;

                n_keep += 1;
            }

            // every set violates it: resolve the first and emit it alone
            if (n_keep == 0) {
                const idxs = &idxs_per_seq[0];

                const seq_idxs = self.seqSetIdxs(cur_seq_set.items[0]);

                if (idxs.items.len + Remaining.of(self, cur_seq_set.items, cur_idx, 0) <= n_ubatch) {
                    // extend the set to completion
                    while (Remaining.of(self, cur_seq_set.items, cur_idx, 0) > 0) {
                        const idx = seq_idxs[@intCast(cur_idx[0])];

                        idxs.append(std.heap.c_allocator, idx) catch oom();

                        used[@intCast(idx)] = true;
                        self.n_used += 1;

                        cur_idx[0] += 1;
                    }
                } else {
                    // truncate it so that at least n_keep_tail tokens remain
                    while (Remaining.of(self, cur_seq_set.items, cur_idx, 0) < n_keep_tail) {
                        used[@intCast(idxs.items[idxs.items.len - 1])] = false;
                        self.n_used -%= 1;

                        _ = idxs.pop();

                        cur_idx[0] -= 1;
                    }
                }

                n_keep = 1;
            }

            // return the deferred sets' tokens to the pool
            for (n_keep..n_seqs) |s| {
                for (idxs_per_seq[s].items) |idx| {
                    used[@intCast(idx)] = false;
                    self.n_used -%= 1;
                }
            }

            n_seqs = n_keep;
        }

        // concatenate the per-set lists
        var idxs: std.ArrayList(i32) = .empty;
        defer idxs.deinit(std.heap.c_allocator);

        for (0..n_seqs) |s| {
            idxs.appendSlice(std.heap.c_allocator, idxs_per_seq[s].items) catch oom();
        }

        return self.ubatchAdd(idxs.items, n_seqs, true);
    }

    /// Ports `llama_batch_allocr`'s `split_seq` (llama-batch.cpp:895
    /// @1579b0254): one sequence set per ubatch, taking later tokens whose
    /// set is a subset of the current one.
    ///
    /// Parameters:
    /// - `n_ubatch`: the most tokens to take.
    ///
    /// Return: the ubatch, holding one reference the caller must `release`;
    /// empty when the batch is consumed.
    pub fn splitSeq(self: *BatchAllocr, n_ubatch: u32) Ubatch {
        const used = self.used.items;

        // the first unused token
        var cur_idx: u32 = 0;
        while (cur_idx < used.len and used[cur_idx]) cur_idx += 1;

        if (cur_idx >= used.len) return .{};

        // the starting sequence set; later tokens join only if theirs is a
        // subset of the current one
        var cur_seq_set = self.seq_set.items[cur_idx];

        var idxs: std.ArrayList(i32) = .empty;
        defer idxs.deinit(std.heap.c_allocator);

        while (true) {
            idxs.append(std.heap.c_allocator, @intCast(cur_idx)) catch oom();

            used[cur_idx] = true;
            self.n_used += 1;

            if (idxs.items.len >= n_ubatch) break;

            while (true) {
                cur_idx += 1;
                if (!(cur_idx < self.getNTokens() and (used[cur_idx] or ((cur_seq_set & self.seq_set.items[cur_idx]) != self.seq_set.items[cur_idx])))) break;
            }

            if (cur_idx == self.getNTokens()) break;

            cur_seq_set = self.seq_set.items[cur_idx];
        }

        return self.ubatchAdd(idxs.items, 1, true);
    }

    /// Ports `llama_batch_allocr`'s `clear` (llama-batch.cpp:937 @1579b0254).
    /// `has_cpl`, `used`, `out_ids` and `n_used` survive it, as in the C++.
    fn clear(self: *BatchAllocr) void {
        self.n_outputs = 0;

        self.batch = .{};

        self.token_vec.clearRetainingCapacity();
        self.embd_vec.clearRetainingCapacity();
        self.is_embd_vec.clearRetainingCapacity();
        self.state_vec.clearRetainingCapacity();
        self.embd_row_vec.clearRetainingCapacity();
        self.state_row_vec.clearRetainingCapacity();
        self.seq_id_data.clearRetainingCapacity();
        self.pos.clearRetainingCapacity();
        self.n_seq_id.clearRetainingCapacity();
        self.seq_id.clearRetainingCapacity();
        self.seq_id_unq.clearRetainingCapacity();
        self.output.clearRetainingCapacity();
        self.span.clearRetainingCapacity();
        self.n_spans = 0;
        self.span_type.clearRetainingCapacity();
        self.attn_scope.clearRetainingCapacity();

        for (&self.seq_pos) |*p| p.items.clearRetainingCapacity();

        self.seq_cpl = @splat(0);

        self.seq_set.clearRetainingCapacity();

        self.clearSeqSetMap();

        @memset(self.seq_idx.items, -1);
    }

    /// Ports `llama_batch_allocr`'s `ubatch_add` (llama-batch.cpp:974
    /// @1579b0254): copies the tokens at `idxs` into a new ubatch and
    /// records its outputs in `out_ids`. From a mixed batch, a ubatch whose
    /// rows are all of one kind is a plain token or embedding ubatch.
    fn ubatchAdd(self: *BatchAllocr, idxs: []const i32, n_seqs: u32, equal_seqs: bool) Ubatch {
        const n_tokens: u32 = @intCast(idxs.len);

        const udata = UbatchData.create();

        const mixed_batch = self.is_embd_vec.items.len != 0;

        var n_embd_rows: u32 = 0;
        if (mixed_batch) {
            for (idxs) |idx| n_embd_rows += @intCast(self.is_embd_vec.items[@intCast(idx)]);
        }
        const mixed = mixed_batch and n_embd_rows > 0 and n_embd_rows < n_tokens;
        const use_token = self.batch.token != null and !(mixed_batch and n_embd_rows == n_tokens);
        const use_embd = self.batch.embd != null and !(mixed_batch and n_embd_rows == 0);
        const has_state = self.state_vec.items.len != 0;
        const has_row = self.embd_row_vec.items.len != 0;
        const has_srow = self.state_row_vec.items.len != 0;

        const n_embd_all: usize = if (use_embd) @as(usize, n_tokens) * self.n_embd else 0;
        const n_state_all: usize = if (has_state) @as(usize, n_tokens) * self.n_embd_state else 0;
        const n_pos_all: usize = @as(usize, n_tokens) * self.n_pos_per_embd;

        udata.token.appendNTimes(std.heap.c_allocator, 0, n_tokens) catch oom();
        udata.embd.appendNTimes(std.heap.c_allocator, 0, n_embd_all) catch oom();
        udata.embd_state.appendNTimes(std.heap.c_allocator, 0, n_state_all) catch oom();
        udata.embd_row.appendNTimes(std.heap.c_allocator, 0, if (has_row) n_tokens else 0) catch oom();
        udata.embd_state_row.appendNTimes(std.heap.c_allocator, 0, if (has_srow) n_tokens else 0) catch oom();
        udata.pos.appendNTimes(std.heap.c_allocator, 0, n_pos_all) catch oom();
        udata.n_seq_id.appendNTimes(std.heap.c_allocator, 0, n_tokens) catch oom();
        udata.seq_id.appendNTimes(std.heap.c_allocator, null, n_tokens) catch oom();
        udata.seq_idx.appendNTimes(std.heap.c_allocator, -1, max_seq) catch oom();
        udata.output.appendNTimes(std.heap.c_allocator, 0, n_tokens) catch oom();
        udata.type.appendNTimes(std.heap.c_allocator, 0, if (mixed) n_tokens else 0) catch oom();
        udata.span.appendNTimes(std.heap.c_allocator, 0, if (self.span.items.len == 0) 0 else n_tokens) catch oom();
        udata.span_type.appendNTimes(std.heap.c_allocator, 0, if (self.span.items.len == 0) 0 else n_tokens) catch oom();
        udata.attn_scope.appendNTimes(std.heap.c_allocator, 0, if (self.attn_scope.items.len == 0) 0 else n_tokens) catch oom();

        udata.batch_idxs.appendSlice(std.heap.c_allocator, idxs) catch oom();
        udata.seq_id_data.ensureTotalCapacity(std.heap.c_allocator, n_tokens) catch oom();

        var seq_set_unq: SeqSet = 0;

        const n_embd: usize = self.n_embd;
        const batch_n_tokens: usize = @intCast(self.batch.n_tokens);

        for (idxs, 0..) |idx_i, i| {
            const idx: usize = @intCast(idx_i);

            if (use_token) {
                udata.token.items[i] = self.batch.token[idx];
            }

            if (use_embd) {
                @memcpy(udata.embd.items[i * n_embd ..][0..n_embd], self.batch.embd[idx * n_embd ..][0..n_embd]);
            }

            if (mixed) {
                udata.type.items[i] = self.is_embd_vec.items[idx];
            }

            if (has_state) {
                const n_embd_state: usize = self.n_embd_state;
                @memcpy(udata.embd_state.items[i * n_embd_state ..][0..n_embd_state], self.state_vec.items[idx * n_embd_state ..][0..n_embd_state]);
            }

            if (has_row) {
                udata.embd_row.items[i] = self.embd_row_vec.items[idx];
            }

            if (has_srow) {
                udata.embd_state_row.items[i] = self.state_row_vec.items[idx];
            }

            for (0..self.n_pos_per_embd) |j| {
                udata.pos.items[j * n_tokens + i] = self.batch.pos[j * batch_n_tokens + idx];
            }

            udata.n_seq_id.items[i] = self.batch.n_seq_id[idx];
            udata.output.items[i] = self.batch.logits[idx];

            if (self.span.items.len != 0) {
                udata.span.items[i] = self.span.items[idx];
                udata.span_type.items[i] = self.span_type.items[idx];
            }
            if (self.attn_scope.items.len != 0) {
                udata.attn_scope.items[i] = self.attn_scope.items[idx];
            }

            var s: usize = 0;
            while (s < udata.n_seq_id.items[i]) : (s += 1) {
                const seq_id = self.batch.seq_id[idx][s];

                udata.seq_id_data.append(std.heap.c_allocator, seq_id) catch oom();
                seq_set_unq |= bit(seq_id);
            }

            if (udata.output.items[i] != 0) {
                self.out_ids.append(std.heap.c_allocator, idx_i) catch oom();
            }
        }

        var seq_id_ptr: [*c]mod.impl.llama_c.llama_seq_id = udata.seq_id_data.items.ptr;
        for (0..idxs.len) |i| {
            udata.seq_id.items[i] = seq_id_ptr;
            seq_id_ptr += @as(usize, @intCast(udata.n_seq_id.items[i]));
        }

        for (0..self.n_seq_max) |s| {
            if (seq_set_unq & bit(@intCast(s)) != 0) {
                udata.seq_idx.items[s] = @intCast(udata.seq_id_unq.items.len);
                udata.seq_id_unq.append(std.heap.c_allocator, @intCast(s)) catch oom();
            }
        }

        const res: Ubatch = .{
            .b_equal_seqs = @intFromBool(equal_seqs),
            .n_tokens = n_tokens,
            .n_seq_tokens = n_tokens / n_seqs,
            .n_seqs = n_seqs,
            .n_seqs_unq = @intCast(udata.seq_id_unq.items.len),
            .n_pos = self.n_pos_per_embd,
            .token = if (use_token) dataPtr(mod.impl.llama_c.llama_token, &udata.token) else null,
            .embd = if (use_embd) dataPtr(f32, &udata.embd) else null,
            .embd_state = if (has_state) dataPtr(f32, &udata.embd_state) else null,
            .embd_row = if (has_row) dataPtr(i32, &udata.embd_row) else null,
            .pos = dataPtr(mod.impl.llama_c.llama_pos, &udata.pos),
            .n_seq_id = dataPtr(i32, &udata.n_seq_id),
            .seq_id = dataPtr([*c]mod.impl.llama_c.llama_seq_id, &udata.seq_id),
            .seq_id_unq = dataPtr(mod.impl.llama_c.llama_seq_id, &udata.seq_id_unq),
            .seq_idx = dataPtr(i32, &udata.seq_idx),
            .output = dataPtr(i8, &udata.output),
            .type = if (mixed) dataPtr(i8, &udata.type) else null,
            .span = dataPtr(i32, &udata.span),
            .span_type = dataPtr(i32, &udata.span_type),
            .attn_scope = dataPtr(i32, &udata.attn_scope),
            .data = udata,
        };

        if (self.debug > 0) {
            mod.impl.logDebug("%s: added ubatch to split:\n", .{"ubatch_add"});

            self.ubatchPrint(&res, self.debug);
        }

        return res;
    }

    /// Ports `llama_batch_allocr`'s `ubatch_print` (llama-batch.cpp:1121
    /// @1579b0254), for `LLAMA_BATCH_DEBUG`.
    fn ubatchPrint(self: *const BatchAllocr, ubatch: *const Ubatch, debug: c_int) void {
        if (debug <= 0) return;
        const f = "ubatch_print";

        mod.impl.logDebug("%s:   equal_seqs   = %d\n", .{ f, @as(c_int, @intFromBool(ubatch.equalSeqs())) });
        mod.impl.logDebug("%s:   n_tokens     = %d\n", .{ f, cInt(ubatch.n_tokens) });
        mod.impl.logDebug("%s:   n_seq_tokens = %d\n", .{ f, cInt(ubatch.n_seq_tokens) });
        mod.impl.logDebug("%s:   n_seqs       = %d\n", .{ f, cInt(ubatch.n_seqs) });
        mod.impl.logDebug("%s:   n_seqs_unq   = %d\n", .{ f, cInt(ubatch.n_seqs_unq) });

        var ss_seq_id_unq: std.ArrayList(u8) = .empty;
        defer ss_seq_id_unq.deinit(std.heap.c_allocator);
        var ss_seq_idx: std.ArrayList(u8) = .empty;
        defer ss_seq_idx.deinit(std.heap.c_allocator);

        ss_seq_id_unq.appendSlice(std.heap.c_allocator, "[ ") catch oom();
        ss_seq_idx.append(std.heap.c_allocator, '[') catch oom();

        for (0..ubatch.n_seqs_unq) |s| {
            ss_seq_id_unq.print(std.heap.c_allocator, "{d} ", .{ubatch.seq_id_unq[s]}) catch oom();
        }

        for (0..max_seq) |s| {
            if (ubatch.seq_idx[s] >= 0) {
                ss_seq_idx.print(std.heap.c_allocator, "{d}", .{@rem(ubatch.seq_idx[s], 10)}) catch oom();
            } else {
                ss_seq_idx.append(std.heap.c_allocator, '.') catch oom();
            }
        }

        ss_seq_id_unq.appendSlice(std.heap.c_allocator, "]\x00") catch oom();
        ss_seq_idx.appendSlice(std.heap.c_allocator, "]\x00") catch oom();

        mod.impl.logDebug("%s:   token      = %p\n", .{ f, @as(?*anyopaque, @ptrCast(ubatch.token)) });
        mod.impl.logDebug("%s:   embd       = %p\n", .{ f, @as(?*anyopaque, @ptrCast(ubatch.embd)) });
        mod.impl.logDebug("%s:   embd_state = %p\n", .{ f, @as(?*anyopaque, @ptrCast(ubatch.embd_state)) });
        mod.impl.logDebug("%s:   embd_row   = %p\n", .{ f, @as(?*anyopaque, @ptrCast(ubatch.embd_row)) });
        mod.impl.logDebug("%s:   pos        = %p\n", .{ f, @as(?*anyopaque, @ptrCast(ubatch.pos)) });
        mod.impl.logDebug("%s:   n_seq_id   = %p\n", .{ f, @as(?*anyopaque, @ptrCast(ubatch.n_seq_id)) });
        mod.impl.logDebug("%s:   seq_id     = %p\n", .{ f, @as(?*anyopaque, @ptrCast(ubatch.seq_id)) });
        mod.impl.logDebug("%s:   seq_id_unq = %s\n", .{ f, @as([*:0]const u8, @ptrCast(ss_seq_id_unq.items.ptr)) });
        mod.impl.logDebug("%s:   seq_idx    = %s\n", .{ f, @as([*:0]const u8, @ptrCast(ss_seq_idx.items.ptr)) });
        mod.impl.logDebug("%s:   output     = %p\n", .{ f, @as(?*anyopaque, @ptrCast(ubatch.output)) });
        mod.impl.logDebug("%s:   type       = %p\n", .{ f, @as(?*anyopaque, @ptrCast(ubatch.type)) });
        mod.impl.logDebug("%s:   n_outputs  = %d\n", .{ f, cInt(self.n_outputs) });

        var seq_id_max: mod.impl.llama_c.llama_seq_id = 0;
        for (0..ubatch.n_tokens) |i| {
            var s: usize = 0;
            while (s < ubatch.n_seq_id[i]) : (s += 1) {
                seq_id_max = @max(seq_id_max, ubatch.seq_id[i][s]);
            }
        }
        seq_id_max += 1;

        const marks = std.heap.c_allocator.alloc(i8, @intCast(seq_id_max)) catch oom();
        defer std.heap.c_allocator.free(marks);
        var ss: std.ArrayList(u8) = .empty;
        defer ss.deinit(std.heap.c_allocator);
        var piece: std.ArrayList(u8) = .empty;
        defer piece.deinit(std.heap.c_allocator);

        mod.impl.logDebug("%s:   token     = [\n", .{f});
        for (0..ubatch.n_tokens) |i| {
            @memset(marks, 0);

            var s: usize = 0;
            while (s < ubatch.n_seq_id[i]) : (s += 1) {
                marks[@intCast(ubatch.seq_id[i][s])] = 1;
            }

            ss.clearRetainingCapacity();
            for (marks, 0..) |m, k| {
                if (m != 0) {
                    ss.print(std.heap.c_allocator, "{d}", .{k % 10}) catch oom();
                } else {
                    ss.append(std.heap.c_allocator, '.') catch oom();
                }
            }
            ss.append(std.heap.c_allocator, 0) catch oom();
            const ss_z: [*:0]const u8 = @ptrCast(ss.items.ptr);

            const ii: c_int = @intCast(i);
            if (ubatch.token != null and !(ubatch.isMixed() and ubatch.type[i] != 0)) {
                var exc: mod.impl.Exception = .{};
                const text = self.vocab.?.cachedPiece(ubatch.token[i], &exc) catch exc.terminate("llama-batch.cpp", 1193);
                piece.clearRetainingCapacity();
                piece.appendSlice(std.heap.c_allocator, text) catch oom();
                piece.append(std.heap.c_allocator, 0) catch oom();

                mod.impl.logDebug("%s:  %4d: id = %6d (%16s), pos = %4d, n_seq_id = %2d, seq_id = [%s], output = %d\n", .{
                    f,               ii,
                    ubatch.token[i], @as([*:0]const u8, @ptrCast(piece.items.ptr)),
                    ubatch.pos[i],   ubatch.n_seq_id[i],
                    ss_z,            @as(c_int, ubatch.output[i]),
                });
            } else {
                mod.impl.logDebug("%s:  %4d: [embd], pos = %4d, n_seq_id = %2d, seq_id = [%s], output = %d\n", .{
                    f, ii, ubatch.pos[i], ubatch.n_seq_id[i], ss_z, @as(c_int, ubatch.output[i]),
                });
            }
        }
        mod.impl.logDebug("%s:   ]\n", .{f});
    }
};

// -----------------------------------------------------------------------------
// llama_batch_ext

/// `LLAMA_TOKEN_NULL`.
pub const null_token: mod.impl.llama_c.llama_token = -1;

/// `GGML_MROPE_SECTIONS`: the positions an entry holds.
pub const mrope_sections = 4;

/// A `llama_batch_ext` entry's `std::unordered_set<llama_seq_id>`: the ids
/// in insertion order, without duplicates, from which `ordered` replays
/// libc++'s iteration order.
pub const SeqIdSet = struct {
    items: std.ArrayList(mod.impl.llama_c.llama_seq_id) = .empty,

    fn deinit(self: *SeqIdSet) void {
        self.items.deinit(std.heap.c_allocator);
    }

    /// `insert(s)`: a no-op when `s` is already present.
    fn insert(self: *SeqIdSet, s: mod.impl.llama_c.llama_seq_id) void {
        for (self.items.items) |x| if (x == s) return;
        self.items.append(std.heap.c_allocator, s) catch oom();
    }

    /// `operator==` of two `unordered_set`s: the same ids, in any order.
    pub fn eql(self: *const SeqIdSet, other: *const SeqIdSet) bool {
        if (self.items.items.len != other.items.items.len) return false;
        outer: for (self.items.items) |x| {
            for (other.items.items) |y| if (x == y) continue :outer;
            return false;
        }
        return true;
    }

    /// `size()`.
    pub fn count(self: *const SeqIdSet) usize {
        return self.items.items.len;
    }

    /// The set in libc++'s iteration order.
    ///
    /// Parameters:
    /// - `out`: `count()` slots to fill.
    ///
    /// Return: nothing.
    pub fn ordered(self: *const SeqIdSet, out: []mod.impl.llama_c.llama_seq_id) void {
        const items = self.items.items;
        if (items.len <= 1) {
            @memcpy(out, items);
            return;
        }
        var m = stdlib.libcxx.I32Map(void).init(std.heap.c_allocator) catch oom();
        defer m.deinit();
        for (items) |s| m.put(s, {}) catch oom();
        var it = m.iterator();
        var k: usize = 0;
        while (it.next()) |e| : (k += 1) out[k] = e.key;
    }
};

/// Ports `llama_batch_ext_select_n_embd_inp` (llama-batch.cpp:1270
/// @1579b0254): the width of a batch's embedding rows. DFlash batches carry
/// the fused target features at the encoder's input width, the rest token
/// embeddings; the context type no longer matters.
///
/// Parameters:
/// - `ctx_type`: the context's type, unused.
/// - `arch`: the model's architecture.
/// - `hparams`: the model's hyperparameters.
///
/// Return: the row width, in floats.
pub fn selectNEmbdInp(ctx_type: mod.impl.llama_c.enum_llama_context_type, arch: mod.arch_table.Arch, hparams: *const mod.hparams.Hparams) usize {
    _ = ctx_type;
    if (arch == .dflash) {
        return hparams.nEmbdInpEnc();
    }
    return hparams.nEmbdInp();
}

/// Ports `llama_batch_ext_select_n_embd_state` (llama-batch.cpp:1278
/// @1579b0254): the width of a batch's state embedding rows. An MTP context
/// takes the target model's hidden state, a LiliCorr model its token
/// embeddings, an Inkling2 DSpark rnn head `n_embd`; 0 takes none.
///
/// Parameters:
/// - `ctx_type`: the context's type.
/// - `hparams`: the model's hyperparameters.
///
/// Return: the row width, in floats, or 0.
pub fn selectNEmbdState(ctx_type: mod.impl.llama_c.enum_llama_context_type, hparams: *const mod.hparams.Hparams) usize {
    if (ctx_type == mod.impl.llama_c.LLAMA_CONTEXT_TYPE_MTP) {
        return hparams.nEmbdOut();
    }
    // TODO: this probably should become a function of `llm_arch`
    if (hparams.lilicorr_candidate_topk > 0) {
        return hparams.nEmbdInp();
    }
    if (hparams.dspark_f_rnn) {
        // Inkling2 DSpark rnn head: f_rnn on the anchor row, [uniform |
        // 1/temp] on the draft rows
        return hparams.n_embd;
    }
    return 0;
}

/// Ports `llama_batch_ext` (llama-batch.h:115 @1579b0254): the extended
/// batch, a list of entries each carrying a token id, an embedding or both,
/// its sequences, positions and output flag. The handle behind
/// `struct llama_batch_ext *`.
pub const BatchExt = struct {
    /// The most entries the batch holds.
    n_tokens_max: usize,
    /// The decoder's embedding row width.
    n_embd_inp: usize,
    /// The encoder's embedding row width (eagle3 and DFlash features).
    n_embd_inp_enc: usize,
    /// The state embedding row width, 0 when the context takes no state.
    n_embd_state: usize = 0,
    /// The most sequences.
    n_seq_max: mod.impl.llama_c.llama_seq_id,
    /// The memory, for position inference; null for none.
    mem: ?MemoryPos,
    /// One past the largest token id accepted.
    n_vocab: mod.impl.llama_c.llama_token,
    n_pos_per_embd: usize,

    /// This batch's embedding row width, set by the first `setTokenEmbd`:
    /// `n_embd_inp` or `n_embd_inp_enc`, checked against the graph's input
    /// by encode and decode.
    n_embd: usize = 0,

    tokens: std.ArrayList(Entry) = .empty,
    embd: std.ArrayList(f32) = .empty,
    state: std.ArrayList(f32) = .empty,
    /// Span id -> `llama_pool_span_type`, default if missing. Only looked
    /// up, so the hash order is no part of the contract.
    span_types: std.AutoHashMapUnmanaged(i32, i32) = .empty,

    /// Ports `llama_batch_ext`'s `token` (llama-batch.h:129 @1579b0254).
    pub const Entry = struct {
        id: mod.impl.llama_c.llama_token = null_token,
        /// Whether `embd_off` is set.
        has_embd: bool = false,
        /// The offset of the entry's embedding in `embd`.
        embd_off: usize = 0,
        /// Whether `state_off` is set.
        has_state: bool = false,
        /// The offset of the entry's state embedding in `state`.
        state_off: usize = 0,
        /// The row of `ctx_other`'s layer input device buffer used as the
        /// embedding, -1 for none.
        embd_row: i32 = -1,
        /// The row of `ctx_state_src`'s `h_nextn` device buffer used as the
        /// state, -1 for none.
        state_row: i32 = -1,
        output: bool = false,
        /// See `llama_batch_ext_set_pool_span`.
        span: i32 = 0,
        /// See `llama_batch_ext_set_attn_scope`.
        attn_scope: i32 = 0,
        seq_ids: SeqIdSet = .{},
        pos: [mrope_sections]mod.impl.llama_c.llama_pos = .{ 0, 0, 0, 0 },
    };

    /// Ports the test constructor of `llama_batch_ext` (llama-batch.cpp:1305
    /// @1579b0254), which takes no state embedding; `Context.batchExtCreate`
    /// ports the context constructor (llama-batch.cpp:1293 @1579b0254) and
    /// sets `n_embd_state` after this.
    ///
    /// Return: an empty batch on the heap; free it with `destroy`.
    pub fn create(
        n_tokens_max: usize,
        n_embd_inp: usize,
        n_embd_inp_enc: usize,
        n_seq_max: mod.impl.llama_c.llama_seq_id,
        mem: ?MemoryPos,
        n_vocab: mod.impl.llama_c.llama_token,
        n_pos_per_embd: usize,
    ) *BatchExt {
        const self = std.heap.c_allocator.create(BatchExt) catch oom();
        self.* = .{
            .n_tokens_max = n_tokens_max,
            .n_embd_inp = n_embd_inp,
            .n_embd_inp_enc = n_embd_inp_enc,
            .n_seq_max = n_seq_max,
            .mem = mem,
            .n_vocab = n_vocab,
            .n_pos_per_embd = n_pos_per_embd,
        };
        return self;
    }

    /// Frees the batch, as `delete` does.
    ///
    /// Return: nothing.
    pub fn destroy(self: *BatchExt) void {
        self.clear();
        self.tokens.deinit(std.heap.c_allocator);
        self.embd.deinit(std.heap.c_allocator);
        self.state.deinit(std.heap.c_allocator);
        self.span_types.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `llama_batch_ext`'s `clear` (llama-batch.cpp:1324 @1579b0254).
    ///
    /// Return: nothing.
    pub fn clear(self: *BatchExt) void {
        for (self.tokens.items) |*t| t.seq_ids.deinit();
        self.tokens.clearRetainingCapacity();
        self.embd.clearRetainingCapacity();
        self.state.clearRetainingCapacity();
        self.span_types.clearRetainingCapacity();
        self.n_embd = 0;
    }

    fn validIdx(self: *const BatchExt, idx: i32) bool {
        return idx >= 0 and idx < @as(i32, @truncate(@as(isize, @bitCast(self.tokens.items.len))));
    }

    /// Ports `llama_batch_ext`'s `add_token` (llama-batch.cpp:1332
    /// @1579b0254): an entry in one sequence, with no position yet.
    ///
    /// Return: its index, -1 when the batch is full, -3 for an invalid
    /// sequence id.
    pub fn addToken(self: *BatchExt, seq_id: mod.impl.llama_c.llama_seq_id) i32 {
        if (self.tokens.items.len >= self.n_tokens_max) {
            return -1; // size limit reached
        }
        if (seq_id < 0 or seq_id >= self.n_seq_max) {
            return -3; // invalid sequence id
        }

        var t: Entry = .{};
        t.seq_ids.insert(seq_id);

        self.tokens.append(std.heap.c_allocator, t) catch oom();

        return @truncate(@as(isize, @bitCast(self.tokens.items.len - 1)));
    }

    /// Ports `llama_batch_ext`'s `add_seq` (llama-batch.cpp:1349 @1579b0254).
    ///
    /// Return: false for an invalid index or sequence id.
    pub fn addSeq(self: *BatchExt, idx: i32, seq_id: mod.impl.llama_c.llama_seq_id) bool {
        if (!self.validIdx(idx)) {
            return false;
        }
        if (seq_id < 0 or seq_id >= self.n_seq_max) {
            return false;
        }

        self.tokens.items[@intCast(idx)].seq_ids.insert(seq_id);

        return true;
    }

    /// Ports `llama_batch_ext`'s `set_token_id` (llama-batch.cpp:1364
    /// @1579b0254).
    ///
    /// Return: false for an invalid index or token id.
    pub fn setTokenId(self: *BatchExt, idx: i32, id: mod.impl.llama_c.llama_token) bool {
        if (!self.validIdx(idx)) {
            return false;
        }
        if (id < 0 or id >= self.n_vocab) {
            return false;
        }
        self.tokens.items[@intCast(idx)].id = id;
        return true;
    }

    /// Ports `llama_batch_ext`'s `set_token_embd` (llama-batch.cpp:1375
    /// @1579b0254): the entry's embedding, `n_rows * n_embd` floats, which
    /// must be the batch's row width -- the first one sets it.
    ///
    /// Return: false for an invalid index, a null or mis-sized embedding, or
    /// an entry that has one already.
    pub fn setTokenEmbd(self: *BatchExt, idx: i32, embd_in: mod.impl.llama_c.struct_llama_embd) bool {
        const f = "set_token_embd";
        if (!self.validIdx(idx)) {
            return false;
        }
        if (embd_in.data == null) {
            return false;
        }

        const n_total = embd_in.n_rows *% embd_in.n_embd;
        if (self.n_embd == 0) {
            if (n_total != self.n_embd_inp and n_total != self.n_embd_inp_enc) {
                mod.impl.logError("%s: embedding size mismatch, got %zu rows x %zu = %zu, expected %zu or %zu\n", .{ f, embd_in.n_rows, embd_in.n_embd, n_total, self.n_embd_inp, self.n_embd_inp_enc });
                return false;
            }
            self.n_embd = n_total;
        } else if (n_total != self.n_embd) {
            mod.impl.logError("%s: embedding size mismatch, got %zu rows x %zu = %zu, expected %zu\n", .{ f, embd_in.n_rows, embd_in.n_embd, n_total, self.n_embd });
            return false;
        }

        const t = &self.tokens.items[@intCast(idx)];

        if (t.has_embd) {
            mod.impl.logError("%s: embedding for token %d is already set\n", .{ f, idx });
            return false;
        }

        t.has_embd = true;
        t.embd_off = self.embd.items.len;
        self.embd.appendSlice(std.heap.c_allocator, embd_in.data[0..n_total]) catch oom();

        return true;
    }

    /// Ports `llama_batch_ext`'s `set_token_state` (llama-batch.cpp:1411
    /// @1579b0254): the entry's state embedding, `n_embd_state` floats.
    ///
    /// Return: false for an invalid index, a null or mis-sized state, a
    /// context that takes none, or an entry that has one already.
    pub fn setTokenState(self: *BatchExt, idx: i32, state_in: mod.impl.llama_c.struct_llama_embd) bool {
        const f = "set_token_state";
        if (!self.validIdx(idx)) {
            return false;
        }
        if (state_in.data == null) {
            return false;
        }
        if (self.n_embd_state == 0) {
            return false; // this context does not take state embeddings
        }

        const n_total = state_in.n_rows *% state_in.n_embd;
        if (n_total != self.n_embd_state) {
            mod.impl.logError("%s: state size mismatch, got %zu rows x %zu = %zu, expected %zu\n", .{ f, state_in.n_rows, state_in.n_embd, n_total, self.n_embd_state });
            return false;
        }

        const t = &self.tokens.items[@intCast(idx)];

        if (t.has_state) {
            mod.impl.logError("%s: state for token %d is already set\n", .{ f, idx });
            return false;
        }

        t.has_state = true;
        t.state_off = self.state.items.len;
        self.state.appendSlice(std.heap.c_allocator, state_in.data[0..n_total]) catch oom();

        return true;
    }

    /// Ports `llama_batch_ext`'s `set_token_embd_row` (llama-batch.cpp:1443
    /// @1579b0254): the entry's embedding is row `row` of `ctx_other`'s
    /// layer input device buffer.
    ///
    /// Return: false for an invalid index, a negative row, or an entry with
    /// a token id, an embedding or a row already.
    pub fn setTokenEmbdRow(self: *BatchExt, idx: i32, row: i32) bool {
        const f = "set_token_embd_row";
        if (!self.validIdx(idx)) {
            return false;
        }
        if (row < 0) {
            return false;
        }

        const t = &self.tokens.items[@intCast(idx)];

        if (t.id != null_token or t.has_embd or t.embd_row >= 0) {
            mod.impl.logError("%s: entry %d already has a token id, an embedding or an embd row\n", .{ f, idx });
            return false;
        }

        t.embd_row = row;

        return true;
    }

    /// Ports `llama_batch_ext`'s `set_token_state_row` (llama-batch.cpp:1463
    /// @1579b0254): the entry's state is row `row` of `ctx_state_src`'s
    /// `h_nextn` device buffer.
    ///
    /// Return: false for an invalid index, a negative row, or an entry with
    /// a state embedding or a state row already.
    pub fn setTokenStateRow(self: *BatchExt, idx: i32, row: i32) bool {
        const f = "set_token_state_row";
        if (!self.validIdx(idx) or row < 0) {
            return false;
        }

        const t = &self.tokens.items[@intCast(idx)];

        if (t.has_state or t.state_row >= 0) {
            mod.impl.logError("%s: entry %d already has a state embedding or a state row\n", .{ f, idx });
            return false;
        }

        t.state_row = row;

        return true;
    }

    /// Ports `llama_batch_ext`'s `set_token_pos` (llama-batch.cpp:1480
    /// @1579b0254): one position for an entry with a token id, and
    /// `n_pos_per_embd` for an embedding.
    ///
    /// Return: false for an invalid index or a null `pos_in`.
    pub fn setTokenPos(self: *BatchExt, idx: i32, pos_in: [*c]const mod.impl.llama_c.llama_pos) bool {
        if (!self.validIdx(idx)) {
            return false;
        }
        if (pos_in == null) {
            return false;
        }

        const t = &self.tokens.items[@intCast(idx)];

        const n_pos: usize = if (t.id != null_token) 1 else self.n_pos_per_embd;
        for (0..n_pos) |i| {
            t.pos[i] = pos_in[i];
        }

        return true;
    }

    /// Ports `llama_batch_ext`'s `set_output` (llama-batch.cpp:1498
    /// @1579b0254).
    ///
    /// Return: false for an invalid index.
    pub fn setOutput(self: *BatchExt, idx: i32, output_last: bool) bool {
        if (!self.validIdx(idx)) {
            return false;
        }
        self.tokens.items[@intCast(idx)].output = output_last;
        return true;
    }

    /// Ports `llama_batch_ext`'s `set_span` (llama-batch.cpp:1506 @1579b0254).
    ///
    /// Return: false for an invalid index or a negative span.
    pub fn setSpan(self: *BatchExt, idx: i32, span: i32) bool {
        if (!self.validIdx(idx) or span < 0) {
            return false;
        }
        self.tokens.items[@intCast(idx)].span = span;
        return true;
    }

    /// Ports `llama_batch_ext`'s `set_span_type` (llama-batch.cpp:1514
    /// @1579b0254).
    ///
    /// Return: false for a span id that is not positive or an unknown type.
    pub fn setSpanType(self: *BatchExt, span: i32, ty: i32) bool {
        if (span <= 0 or ty < @backingInt(SpanType.default) or ty > @backingInt(SpanType.decision_option)) {
            return false;
        }
        self.span_types.put(std.heap.c_allocator, span, ty) catch oom();
        return true;
    }

    /// Ports `llama_batch_ext`'s `set_attn_scope` (llama-batch.cpp:1522
    /// @1579b0254): entries packed after a shared prefix in one sequence; 0
    /// is seen by all, scope k > 0 is hidden from other scopes.
    ///
    /// Return: false for an invalid index or a negative scope.
    pub fn setAttnScope(self: *BatchExt, idx: i32, scope: i32) bool {
        if (!self.validIdx(idx) or scope < 0) {
            return false;
        }
        self.tokens.items[@intCast(idx)].attn_scope = scope;
        return true;
    }
};

/// Ports `llama_batch_compat`'s `init` (llama-batch.cpp:1623 @1579b0254):
/// fills an extended batch from a `llama_batch`, generating what the old API
/// leaves out -- one sequence 0, positions continuing from the memory along
/// each entry's first sequence, and the last entry as the only output.
///
/// Parameters:
/// - `dst`: the batch to append to.
/// - `batch_inp`: the old batch; read only during the call.
/// - `n_embd_row_in`: the width of its embedding rows, 0 for the decoder's.
///
/// Return: nothing.
pub fn compatInit(dst: *BatchExt, batch_inp: mod.impl.llama_c.llama_batch, n_embd_row_in: usize) void {
    const n_embd_row = if (n_embd_row_in == 0) dst.n_embd_inp else n_embd_row_in;

    // a batch can carry both, the MTP hook batches for one
    const has_token = batch_inp.token != null;
    const has_embd = batch_inp.embd != null;

    const default_seq_id: mod.impl.llama_c.llama_seq_id = 0;

    // positions continue from the memory when batch_inp.pos is null
    const n_seq_max: usize = @intCast(@max(dst.n_seq_max, 0));
    const pos_next = std.heap.c_allocator.alloc(mod.impl.llama_c.llama_pos, n_seq_max) catch oom();
    defer std.heap.c_allocator.free(pos_next);
    for (0..n_seq_max) |s| {
        const p_max: mod.impl.llama_c.llama_pos = if (dst.mem) |m| m.posMax(@intCast(s)) else -1;
        pos_next[s] = p_max + 1;
    }

    var i: i32 = 0;
    while (i < batch_inp.n_tokens) : (i += 1) {
        const iu: usize = @intCast(i);
        const n_sid: i32 = if (batch_inp.n_seq_id != null) batch_inp.n_seq_id[iu] else 1;
        const sids: [*c]const mod.impl.llama_c.llama_seq_id = if (batch_inp.seq_id != null) batch_inp.seq_id[iu] else &default_seq_id;

        var t: BatchExt.Entry = .{};

        var s: i32 = 0;
        while (s < n_sid) : (s += 1) {
            t.seq_ids.insert(sids[@intCast(s)]);
        }

        if (batch_inp.pos != null) {
            if (has_token) {
                // a token batch: one position per token
                t.pos[0] = batch_inp.pos[iu];
            } else {
                // an embedding batch (M-RoPE): section-major, pos[j*n_tokens + i]
                for (0..dst.n_pos_per_embd) |j| {
                    t.pos[j] = batch_inp.pos[@as(usize, @intCast(@as(i32, @intCast(j)) * batch_inp.n_tokens + i))];
                }
            }
        } else {
            // from the first sequence id; one out of range makes the C++
            // index past its vector, and the batch fails validation anyway
            const sid = sids[0];
            if (sid >= 0 and @as(usize, @intCast(sid)) < n_seq_max) {
                t.pos[0] = pos_next[@intCast(sid)];
                pos_next[@intCast(sid)] += 1;
            }
        }

        if (has_token) {
            t.id = batch_inp.token[iu];
        }

        // legacy MTP hook batches carry the hidden state next to the token ids
        if (has_embd and has_token and dst.n_embd_state > 0) {
            t.has_state = true;
            t.state_off = dst.state.items.len;
            const src = batch_inp.embd + iu * dst.n_embd_state;
            dst.state.appendSlice(std.heap.c_allocator, src[0..dst.n_embd_state]) catch oom();
        } else if (has_embd) {
            t.has_embd = true;
            t.embd_off = dst.embd.items.len;
            const src = batch_inp.embd + iu * n_embd_row;
            dst.embd.appendSlice(std.heap.c_allocator, src[0..n_embd_row]) catch oom();
            dst.n_embd = n_embd_row;
        }

        // without a logits array, only the last token is an output
        t.output = if (batch_inp.logits != null) batch_inp.logits[iu] != 0 else i == batch_inp.n_tokens - 1;

        dst.tokens.append(std.heap.c_allocator, t) catch oom();
    }
}

// -----------------------------------------------------------------------------
// The C interface

/// Ports `llama_batch_get_one` (llama-batch.cpp:1209 @1579b0254): a batch of
/// one sequence over `tokens`, everything else left for `initBatch` to fill.
///
/// Parameters:
/// - `tokens`: the tokens; borrowed by the batch.
/// - `n_tokens`: how many.
///
/// Return: the batch; it owns nothing.
pub fn batchGetOne(tokens: [*c]mod.impl.llama_c.llama_token, n_tokens: i32) mod.impl.llama_c.llama_batch {
    return .{
        .n_tokens = n_tokens,
        .token = tokens,
        .embd = null,
        .pos = null,
        .n_seq_id = null,
        .seq_id = null,
        .logits = null,
    };
}

fn usz(n: i32) usize {
    return @bitCast(@as(isize, n));
}

fn cMalloc(comptime T: type, n: usize) [*c]T {
    return @ptrCast(@alignCast(std.c.malloc(n)));
}

/// Ports `llama_batch_init` (llama-batch.cpp:1223 @1579b0254): a batch whose
/// arrays are `malloc`ed for `n_tokens_alloc` tokens, with `n_tokens` 0.
///
/// Parameters:
/// - `n_tokens_alloc`: the capacity, in tokens.
/// - `embd`: non-zero for an embeddings batch of this width, and then no
///   token array.
/// - `n_seq_max`: the sequence ids each token can hold.
///
/// Return: the batch; free it with `batchFree`, or the C's
/// `llama_batch_free`, since both use `malloc`.
pub fn batchInit(n_tokens_alloc: i32, embd: i32, n_seq_max: i32) mod.impl.llama_c.llama_batch {
    var batch: mod.impl.llama_c.llama_batch = .{};

    const n = usz(n_tokens_alloc);
    if (embd != 0) {
        batch.embd = cMalloc(f32, @sizeOf(f32) *% n *% usz(embd));
    } else {
        batch.token = cMalloc(mod.impl.llama_c.llama_token, @sizeOf(mod.impl.llama_c.llama_token) *% n);
    }

    batch.pos = cMalloc(mod.impl.llama_c.llama_pos, @sizeOf(mod.impl.llama_c.llama_pos) *% n);
    batch.n_seq_id = cMalloc(i32, @sizeOf(i32) *% n);
    batch.seq_id = cMalloc([*c]mod.impl.llama_c.llama_seq_id, @sizeOf([*c]mod.impl.llama_c.llama_seq_id) *% (n +% 1));
    var i: i32 = 0;
    while (i < n_tokens_alloc) : (i += 1) {
        batch.seq_id[usz(i)] = cMalloc(mod.impl.llama_c.llama_seq_id, @sizeOf(mod.impl.llama_c.llama_seq_id) *% usz(n_seq_max));
    }
    batch.seq_id[n] = null;

    batch.logits = cMalloc(i8, @sizeOf(i8) *% n);

    return batch;
}

/// Ports `llama_batch_free` (llama-batch.cpp:1253 @1579b0254).
///
/// Parameters:
/// - `batch`: a batch from `batchInit`, or the C's `llama_batch_init`.
///
/// Return: nothing.
pub fn batchFree(batch: mod.impl.llama_c.llama_batch) void {
    if (batch.token != null) std.c.free(@ptrCast(batch.token));
    if (batch.embd != null) std.c.free(@ptrCast(batch.embd));
    if (batch.pos != null) std.c.free(@ptrCast(batch.pos));
    if (batch.n_seq_id != null) std.c.free(@ptrCast(batch.n_seq_id));
    if (batch.seq_id != null) {
        var i: usize = 0;
        while (batch.seq_id[i] != null) : (i += 1) {
            std.c.free(@ptrCast(batch.seq_id[i]));
        }
        std.c.free(@ptrCast(batch.seq_id));
    }
    if (batch.logits != null) std.c.free(@ptrCast(batch.logits));
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(UbatchData);
    std.testing.refAllDecls(Ubatch);
    std.testing.refAllDecls(MemoryPos);
    std.testing.refAllDecls(BatchAllocr);
}

test "the empty ubatch is all zeros and null" {
    const u: Ubatch = .{};
    try std.testing.expectEqual(@as(u32, 0), u.n_tokens);
    try std.testing.expect(u.token == null and u.data == null);
    try std.testing.expect(!u.equalSeqs());
    try std.testing.expect(!u.isPos2d());
}

test "a retained copy outlives the release of its source" {
    var a = BatchAllocr.init(1, false);
    defer a.deinit();

    var u = a.ubatchReserve(3, 2);
    try std.testing.expectEqual(@as(u32, 6), u.n_tokens);
    try std.testing.expectEqual(@as(u32, 2), u.n_seqs_unq);
    try std.testing.expectEqual(@as(i32, 1), u.seq_idx[1]);
    try std.testing.expectEqual(@as(i32, -1), u.seq_idx[2]);

    u.retain();
    var copy = u;
    u.release();
    try std.testing.expect(u.data == null);
    try std.testing.expectEqual(@as(mod.impl.llama_c.llama_seq_id, 1), copy.seq_id_unq[1]);
    copy.release();
}

test "the position set keeps a sorted distinct list" {
    var p: PosSet = .{};
    defer p.items.deinit(std.heap.c_allocator);
    for ([_]mod.impl.llama_c.llama_pos{ 5, 1, 3, 5, 1, 9 }) |v| p.insert(v);
    try std.testing.expectEqualSlices(mod.impl.llama_c.llama_pos, &.{ 1, 3, 5, 9 }, p.items.items);
}

test "batchInit and batchFree pair up" {
    const b = batchInit(4, 0, 2);
    defer batchFree(b);
    try std.testing.expect(b.token != null and b.embd == null);
    try std.testing.expect(b.seq_id[4] == null and b.seq_id[3] != null);

    const e = batchGetOne(b.token, 4);
    try std.testing.expectEqual(@as(i32, 4), e.n_tokens);
    try std.testing.expect(e.pos == null and e.logits == null);
}
