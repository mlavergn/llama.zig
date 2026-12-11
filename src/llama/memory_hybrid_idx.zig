//! A hybrid memory with a third cache: one indexer row per token, for the
//! k-pool DSA indexers of glm5-next and qwen4exp.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-memory-hybrid-idx.h` -- `llama_memory_hybrid_idx`
//!   and `llama_memory_hybrid_idx_context`
//! - `llama.cpp/src/llama-memory-hybrid-idx.cpp` -- their bodies,
//!   `kpool_layout`, `kpool_state`, `kpool_access`, `kpool_pad`,
//!   `kpool_rank` and `llama_memory_hybrid_idx_ns`
//!
//! All at v1.1.1 (`1579b0254`).
//!
//! # A side buffer over the attention cells
//!
//! The indexer cache has the attention cache's size, padding, streams and
//! slots, so cell `j` is one token in both. It never searches for cells of
//! its own: a batch takes the attention cache's slot infos, and a restore
//! takes the cells the attention restore chose (`[TAG_HYBRID_IDX_SINFO]`).
//!
//! # Pools
//!
//! A k-pool indexer caches, per token, its key (and glm5-next's gate) and,
//! in the last member's row of each complete pool of `kpool` tokens, the
//! pooled key. The memory keeps which cells make up which pool
//! (`KpoolLayout`), extended as ubatches append and rebuilt for a sequence
//! after an edit staled it (`mem_idx_stale`); each batch context works out
//! which pools its current ubatch must re-pool (`KpoolState`) and fills the
//! graph's inputs from both (`setInputKpool`).
//!
//! # Inheritance
//!
//! The C++ derives both classes from `llama_memory_hybrid` and
//! `llama_memory_hybrid_context`, and the graph `static_cast`s the context
//! to its base. Here the memory holds the hybrid memory it extends, and the
//! context embeds a `HybridContext` as `base`: the `memory.Context` it hands
//! out points at `base`, so the graph's `cast(HybridContext)` works
//! unchanged, and `fromBase` recovers the extension, the C++'s downcast.

const std = @import("std");
const mod = @import("module.zig");

/// `LLAMA_MAX_SEQ` (llama-cparams.h:8 @1579b0254).
fn oom() noreturn {
    mod.impl.abort("llama-memory-hybrid-idx.cpp", 0, "out of memory");
}

fn deinitSinfos(list: *std.ArrayList(mod.kv_cache.SlotInfo)) void {
    for (list.items) |*si| si.deinit();
    list.deinit(std.heap.c_allocator);
}

fn cloneSinfos(list: []const mod.kv_cache.SlotInfo) std.ArrayList(mod.kv_cache.SlotInfo) {
    var out: std.ArrayList(mod.kv_cache.SlotInfo) = .empty;
    out.ensureTotalCapacity(std.heap.c_allocator, list.len) catch oom();
    for (list) |*si| out.appendAssumeCapacity(si.clone());
    return out;
}

/// Ports `llama_memory_hybrid_idx`'s `POS_CLEAN` (llama-memory-hybrid-idx.h:101
/// @1579b0254): no pooled key is stale.
pub const pos_clean: i32 = std.math.maxInt(i32);

/// Ports `llama_memory_hybrid_idx`'s `stale_pos_t`: per sequence, the
/// position its pooled keys are stale from.
pub const StalePos = [mod.kv_cells.max_seq]i32;

/// Ports `llama_memory_hybrid_idx`'s `stale_pos_clean`
/// (llama-memory-hybrid-idx.h:103 @1579b0254).
pub fn stalePosClean() StalePos {
    return @splat(pos_clean);
}

fn lessPosCell(a: mod.kv_cells.PosCell, b: mod.kv_cells.PosCell) bool {
    return a.pos < b.pos or (a.pos == b.pos and a.cell < b.cell);
}

/// `std::lower_bound` over (position, cell) pairs.
fn lowerBoundPosCell(cells: []const mod.kv_cells.PosCell, k: mod.kv_cells.PosCell) usize {
    var lo: usize = 0;
    var hi: usize = cells.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (lessPosCell(cells[mid], k)) lo = mid + 1 else hi = mid;
    }
    return lo;
}

/// `std::upper_bound` over (position, cell) pairs.
fn upperBoundPosCell(cells: []const mod.kv_cells.PosCell, k: mod.kv_cells.PosCell) usize {
    var lo: usize = 0;
    var hi: usize = cells.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (!lessPosCell(k, cells[mid])) lo = mid + 1 else hi = mid;
    }
    return lo;
}

/// `std::vector<uint32_t>::resize(n, 0)`: new elements are 0, old ones
/// kept.
fn resizeU32(list: *std.ArrayList(u32), n: usize) void {
    if (list.items.len < n) {
        list.appendNTimes(std.heap.c_allocator, 0, n - list.items.len) catch oom();
    } else {
        list.shrinkRetainingCapacity(n);
    }
}

/// Ports `kpool_pad` (llama-memory-hybrid-idx.cpp:365 @1579b0254): the
/// padded pool count, whose last pool is always unused.
fn kpoolPad(n_pool: u32) u32 {
    return @max(64, (n_pool +% 1 +% 63) / 64 * 64);
}

/// Ports `kpool_rank` (llama-memory-hybrid-idx.cpp:371 @1579b0254): the rank
/// of (pos, cell) among a sequence's cells, ordered by position then cell,
/// or -1 when absent. In order mode the rank alone places a token: cells
/// sharing a position (an M-RoPE image) have distinct ranks.
fn kpoolRank(cells: []const mod.kv_cells.PosCell, pos: i32, cell: u32) i64 {
    const it = lowerBoundPosCell(cells, .{ .pos = pos, .cell = cell });
    return if (it != cells.len and cells[it].cell == cell and cells[it].pos == pos) @intCast(it) else -1;
}

/// Ports `llama_memory_hybrid_idx`'s `kpool_layout` (llama-memory-hybrid-idx.cpp:334
/// @1579b0254): which cells of each sequence make up which pool of `kpool`
/// consecutive positions (or cells, in order mode), for the whole cache. It
/// outlives the batch: pools are fixed by positions relative to the
/// sequence's first, so a ubatch only ever appends to it.
pub const KpoolLayout = struct {
    pub const Seq = struct {
        pos_min: i32 = 0,
        /// The stream holding this sequence's cells.
        strm: u32 = 0,
        /// (position, stream-local cell) pairs, ordered by position.
        cells: std.ArrayList(mod.kv_cells.PosCell) = .empty,
        /// Each pool's first index into `cells`.
        pools: std.ArrayList(u32) = .empty,
        /// Where the pool scan stopped, so an append resumes there.
        j_next: usize = 0,

        fn deinit(self: *Seq) void {
            self.cells.deinit(std.heap.c_allocator);
            self.pools.deinit(std.heap.c_allocator);
        }

        /// `seq()`: back to the default.
        fn reset(self: *Seq) void {
            self.deinit();
            self.* = .{};
        }
    };

    seqs: [mod.kv_cells.max_seq]Seq = @splat(.{}),
    n_pool_real: u32 = 0,

    fn deinit(self: *KpoolLayout) void {
        for (&self.seqs) |*sq| sq.deinit();
    }
};

/// Ports `llama_memory_hybrid_idx_context`'s `kpool_state`
/// (llama-memory-hybrid-idx.cpp:351 @1579b0254): which pools of the layout
/// the current ubatch must re-pool, in the layout's pool order.
const KpoolState = struct {
    is_new: std.ArrayList(u32) = .empty,
    /// Per global cell, the generation that last marked a pool with that
    /// rep.
    rep_gen: std.ArrayList(u32) = .empty,
    generation: u32 = 0,
    n_pool_real: u32 = 0,
    /// The pools of the ubatch's sequences, the only ones the indexer
    /// scores.
    n_pool_ub: u32 = 0,
    n_new: u32 = 0,
    /// The new pool list's size in the graph, stable across decode steps.
    n_new_g: u32 = 1,

    fn deinit(self: *KpoolState) void {
        self.is_new.deinit(std.heap.c_allocator);
        self.rep_gen.deinit(std.heap.c_allocator);
    }
};

/// Ports `llama_memory_hybrid_idx` (llama-memory-hybrid-idx.h:17 @1579b0254).
pub const MemoryHybridIdx = struct {
    /// The `llama_memory_hybrid` this extends.
    base: *mod.memory_hybrid.MemoryHybrid,
    /// The indexer cache holds one key head per layer, so it needs its own
    /// hparams, and the cache keeps a pointer to what it is given: this
    /// struct is heap-allocated and does not move.
    hparams_idx: mod.hparams.Hparams,
    /// Null when the model carries no indexer.
    mem_idx: ?*mod.kv_cache.KvCache = null,

    /// Null until the first `kpoolLayoutUpdate`.
    kpool_lay: ?*KpoolLayout = null,

    /// Per sequence, the position its pooled keys are stale from.
    mem_idx_stale: StalePos = stalePosClean(),

    /// Ports the constructor of `llama_memory_hybrid_idx`
    /// (llama-memory-hybrid-idx.cpp:19 @1579b0254): the hybrid memory, and
    /// the indexer cache when `filter_idx` is given (`func != null`). The
    /// indexer is MQA with one key head of `indexer_head_size`, as
    /// `llama_kv_cache_dsa` shapes its own -- `indexer_kpool_row` heads
    /// wide for a k-pool indexer, which caches its per-token rows and the
    /// pooled key side by side (glm5-next: key | gate | pooled, qwen4exp:
    /// key | pooled) -- and has no RoPE: its keys are cached raw and rotated
    /// after pooling, so a K-shift must not rotate them. It is made to look
    /// like an MLA cache so no V is stored.
    ///
    /// Return: the memory, the caller's to `destroy`, or `error.Thrown`.
    pub fn create(
        model: *const mod.model.Model,
        no_alloc: bool,
        type_k: mod.impl.llama_c.enum_ggml_type,
        type_v: mod.impl.llama_c.enum_ggml_type,
        v_trans: bool,
        kv_size: u32,
        n_swa: u32,
        swa_type: mod.hparams.SwaType,
        type_r: mod.impl.llama_c.enum_ggml_type,
        type_s: mod.impl.llama_c.enum_ggml_type,
        rs_size: u32,
        n_seq_max: u32,
        n_rs_seq: u32,
        rs_replay: bool,
        offload: bool,
        unified: bool,
        filter_attn: mod.memory.LayerFilter,
        filter_recr: mod.memory.LayerFilter,
        filter_idx: mod.memory.LayerFilter,
        exc: *mod.impl.Exception,
    ) mod.impl.Thrown!*MemoryHybridIdx {
        const base = try mod.memory_hybrid.MemoryHybrid.create(model, no_alloc, type_k, type_v, v_trans, kv_size, n_swa, swa_type, type_r, type_s, rs_size, n_seq_max, n_rs_seq, rs_replay, offload, unified, filter_attn, filter_recr, exc);
        errdefer base.destroy();

        const self = std.heap.c_allocator.create(MemoryHybridIdx) catch oom();
        errdefer std.heap.c_allocator.destroy(self);
        self.* = .{ .base = base, .hparams_idx = model.hparams };

        if (filter_idx.func != null) {
            const hp = &model.hparams;
            @memset(&self.hparams_idx.n_head_kv_arr, 1);
            self.hparams_idx.n_embd_head_k_full = hp.indexer_head_size *% (if (hp.indexer_kpool > 0) hp.indexer_kpool_row else 1);
            self.hparams_idx.rope_type = mod.impl.llama_c.LLAMA_ROPE_TYPE_NONE;
            // MLA-shaped, so the cache stores no V tensors.
            self.hparams_idx.n_embd_head_k_mla_impl = hp.indexer_head_size;
            self.hparams_idx.n_embd_head_v_mla_impl = hp.indexer_head_size;

            mod.impl.logInfo("%s: creating indexer KV cache, size = %u cells\n", .{ "operator()", kv_size });

            self.mem_idx = try mod.kv_cache.KvCache.createTagged(model, no_alloc, &self.hparams_idx, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max, n_swa, swa_type, null, filter_idx, .{}, .{}, "idx_", false, exc);
        }
        return self;
    }

    /// Return: nothing.
    pub fn destroy(self: *MemoryHybridIdx) void {
        if (self.kpool_lay) |l| {
            l.deinit();
            std.heap.c_allocator.destroy(l);
        }
        if (self.mem_idx) |m| m.destroy();
        self.base.destroy();
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `llama_memory_hybrid_idx`'s `init_batch`
    /// (llama-memory-hybrid-idx.cpp:74 @1579b0254): `llama_memory_hybrid`'s,
    /// repeated because the indexer needs the attention slot infos the base
    /// context hides.
    pub fn initBatch(self: *MemoryHybridIdx, balloc: *mod.batch.BatchAllocr, n_ubatch: u32, embd_all: bool) *HybridIdxContext {
        const func = "init_batch";
        blk: {
            balloc.splitReset();
            var ubatches: std.ArrayList(mod.batch.Ubatch) = .empty;
            while (true) {
                var ub: mod.batch.Ubatch = undefined;
                if (embd_all) {
                    // All outputs: split by sequence.
                    ub = balloc.splitSeq(n_ubatch);
                } else {
                    // A unified KV cache splits non-sequentially; each
                    // sequence's last 1 + n_rs_seq tokens stay together
                    // ([TAG_RECURRENT_ROLLBACK_SPLITS]).
                    const unified = self.getMemAttn().getNStream() == 1;
                    const n_rs_seq = self.getMemRecr().n_rs_seq;
                    ub = balloc.splitEqual(n_ubatch, !unified, if (n_rs_seq > 0) n_rs_seq + 1 else 0);
                }
                if (ub.n_tokens == 0) break;
                ubatches.append(std.heap.c_allocator, ub) catch oom();
            }

            if (balloc.getNUsed() < balloc.getNTokens()) {
                // No suitable split.
                mod.memory_hybrid.releaseAll(&ubatches);
                break :blk;
            }

            // The recurrent batches first.
            if (!self.getMemRecr().prepare(ubatches.items)) {
                mod.impl.logError("%s: failed to prepare recurrent ubatches\n", .{func});
                mod.memory_hybrid.releaseAll(&ubatches);
                return HybridIdxContext.createStatus(.failed_prepare);
            }

            // Then the attention cache.
            var heads_attn = self.getMemAttn().prepare(ubatches.items) orelse {
                mod.impl.logError("%s: failed to prepare attention ubatches\n", .{func});
                mod.memory_hybrid.releaseAll(&ubatches);
                return HybridIdxContext.createStatus(.failed_prepare);
            };
            if (heads_attn.items.len == 0) {
                heads_attn.deinit(std.heap.c_allocator);
                mod.impl.logError("%s: failed to prepare attention ubatches\n", .{func});
                mod.memory_hybrid.releaseAll(&ubatches);
                return HybridIdxContext.createStatus(.failed_prepare);
            }

            // The indexer takes the attention cache's slot layout: one of
            // its own could drift from it.
            const heads_idx: std.ArrayList(mod.kv_cache.SlotInfo) = if (self.mem_idx != null) cloneSinfos(heads_attn.items) else .empty;

            return HybridIdxContext.createBatch(self, heads_attn, heads_idx, ubatches);
        }
        return HybridIdxContext.createStatus(.failed_prepare);
    }

    /// Ports `llama_memory_hybrid_idx`'s `init_full` (llama-memory-hybrid-idx.cpp:139 @1579b0254).
    pub fn initFull(self: *MemoryHybridIdx) *HybridIdxContext {
        return HybridIdxContext.createFull(self);
    }

    /// Ports `llama_memory_hybrid_idx`'s `init_update` (llama-memory-hybrid-idx.cpp:143 @1579b0254).
    pub fn initUpdate(self: *MemoryHybridIdx, lctx: *anyopaque, optimize: bool) *HybridIdxContext {
        return HybridIdxContext.createUpdate(self, lctx, optimize);
    }

    /// `llama_memory_hybrid`'s `get_can_shift`, which this does not override.
    pub fn getCanShift(self: *const MemoryHybridIdx) bool {
        return self.base.getCanShift();
    }

    /// Ports `llama_memory_hybrid_idx`'s `clear` (llama-memory-hybrid-idx.cpp:147 @1579b0254).
    pub fn clear(self: *MemoryHybridIdx, data: bool) void {
        self.base.clear(data);
        if (self.mem_idx) |m| {
            m.clear(data);
            self.memIdxStaleSet(-1, 0);
        }
    }

    /// Ports `llama_memory_hybrid_idx`'s `mem_idx_stale_set`
    /// (llama-memory-hybrid-idx.cpp:158 @1579b0254): a pooled key is valid
    /// only while the grouping that produced it holds, and grouping is
    /// relative to the sequence, so an edit at `p0` leaves every pool ending
    /// before it alone. `seq_id < 0` stales every sequence.
    fn memIdxStaleSet(self: *MemoryHybridIdx, seq_id: i32, p0_: i32) void {
        const p0 = @max(p0_, 0);

        if (seq_id < 0) {
            for (&self.mem_idx_stale) |*p| p.* = @min(p.*, p0);
            return;
        }

        mod.impl.assert(seq_id < mod.kv_cells.max_seq, "llama-memory-hybrid-idx.cpp", 169, "seq_id < (llama_seq_id) LLAMA_MAX_SEQ");

        const s: usize = @intCast(seq_id);
        self.mem_idx_stale[s] = @min(self.mem_idx_stale[s], p0);
    }

    /// Ports `llama_memory_hybrid_idx`'s `mem_idx_stale_pos`
    /// (llama-memory-hybrid-idx.cpp:175 @1579b0254): the position an edit at
    /// `p0` stales the sequence from -- 0 at or below its first position,
    /// which moves `pos_min` and regroups the whole of it.
    fn memIdxStalePos(self: *const MemoryHybridIdx, seq_id: i32, p0: i32) i32 {
        if (seq_id < 0 or p0 <= self.mem_idx.?.seqPosMin(seq_id)) return 0;
        return p0;
    }

    /// Ports `llama_memory_hybrid_idx`'s `seq_rm` (llama-memory-hybrid-idx.cpp:183
    /// @1579b0254): in `llama_memory_hybrid`'s order, the recurrent cache
    /// first, since it may refuse.
    pub fn seqRm(self: *MemoryHybridIdx, seq_id: i32, p0: i32, p1: i32) bool {
        if (!self.getMemRecr().seqRm(seq_id, p0, p1)) return false;

        if (self.mem_idx) |m| {
            const stale = self.memIdxStalePos(seq_id, p0);
            _ = m.seqRm(seq_id, p0, p1);
            self.memIdxStaleSet(seq_id, stale);
        }

        return self.getMemAttn().seqRm(seq_id, p0, p1);
    }

    /// Ports `llama_memory_hybrid_idx`'s `seq_cp` (llama-memory-hybrid-idx.cpp:198
    /// @1579b0254): only whole sequences are copied, as the recurrent state
    /// ignores the range and a shared cell holds a single pool grouping. The
    /// destination gets the source's pools, rep rows included: the source
    /// keeps its pooled keys, the destination rebuilds its layout and
    /// re-pools into the same rows.
    pub fn seqCp(self: *MemoryHybridIdx, a: i32, b: i32, p0: i32, p1: i32) void {
        mod.impl.assert(p0 <= 0 and p1 < 0, "llama-memory-hybrid-idx.cpp", 200, "p0 <= 0 && p1 < 0 && \"partial seq_cp is not supported\"");

        self.base.seqCp(a, b, p0, p1);
        if (self.mem_idx) |m| {
            m.seqCp(a, b, p0, p1);
            self.memIdxStaleSet(b, 0);
        }
    }

    /// Ports `llama_memory_hybrid_idx`'s `seq_keep` (llama-memory-hybrid-idx.cpp:212
    /// @1579b0254): every other sequence loses its cells, so their layouts
    /// rebuild.
    pub fn seqKeep(self: *MemoryHybridIdx, seq_id: i32) void {
        self.base.seqKeep(seq_id);
        if (self.mem_idx) |m| {
            m.seqKeep(seq_id);
            self.memIdxStaleSet(-1, 0);
        }
    }

    /// Ports `llama_memory_hybrid_idx`'s `seq_add` (llama-memory-hybrid-idx.cpp:222
    /// @1579b0254): a negative shift moves cells below `p0`, which regroup
    /// as well.
    pub fn seqAdd(self: *MemoryHybridIdx, seq_id: i32, p0: i32, p1: i32, shift: i32) void {
        self.base.seqAdd(seq_id, p0, p1, shift);
        if (self.mem_idx) |m| {
            const stale = self.memIdxStalePos(seq_id, if (shift < 0) p0 +% shift else p0);
            m.seqAdd(seq_id, p0, p1, shift);
            self.memIdxStaleSet(seq_id, stale);
        }
    }

    /// Ports `llama_memory_hybrid_idx`'s `seq_div` (llama-memory-hybrid-idx.cpp:233 @1579b0254).
    pub fn seqDiv(self: *MemoryHybridIdx, seq_id: i32, p0: i32, p1: i32, d: c_int) void {
        self.base.seqDiv(seq_id, p0, p1, d);
        if (self.mem_idx) |m| {
            m.seqDiv(seq_id, p0, p1, d);
            self.memIdxStaleSet(seq_id, 0);
        }
    }

    /// `llama_memory_hybrid`'s `seq_pos_min`, which this does not override.
    pub fn seqPosMin(self: *const MemoryHybridIdx, seq_id: i32) i32 {
        return self.base.seqPosMin(seq_id);
    }

    /// `llama_memory_hybrid`'s `seq_pos_max`, which this does not override.
    pub fn seqPosMax(self: *const MemoryHybridIdx, seq_id: i32) i32 {
        return self.base.seqPosMax(seq_id);
    }

    /// Ports `llama_memory_hybrid_idx`'s `memory_breakdown`
    /// (llama-memory-hybrid-idx.cpp:242 @1579b0254): the indexer's bytes
    /// added to the hybrid memory's, per buffer type.
    pub fn memoryBreakdown(self: *const MemoryHybridIdx, out: *std.ArrayList(mod.memory.BuftSize)) void {
        self.base.memoryBreakdown(out);
        if (self.mem_idx) |m| m.memoryBreakdown(out);
    }

    /// Ports `llama_memory_hybrid_idx`'s `state_write`
    /// (llama-memory-hybrid-idx.cpp:254 @1579b0254): the indexer section
    /// goes last, a pure suffix ([TAG_HYBRID_IDX_STATE]); the indexer cache
    /// has the attention cache's SWA type, so both skip a partial state
    /// alike.
    pub fn stateWrite(self: *const MemoryHybridIdx, w: mod.io.Writer, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        try self.base.stateWrite(w, seq_id, flags, exc);
        if (self.mem_idx) |m| try m.stateWrite(w, seq_id, flags, exc);
    }

    /// Ports `llama_memory_hybrid_idx`'s `state_read`
    /// (llama-memory-hybrid-idx.cpp:263 @1579b0254): `llama_memory_hybrid`'s,
    /// with the indexer restored into the cells the attention restore chose
    /// ([TAG_HYBRID_IDX_SINFO]). A failure drops what was being restored
    /// from all three caches, a state they agree on, and rethrows.
    pub fn stateRead(self: *MemoryHybridIdx, r: mod.io.Reader, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        var sinfos_attn: std.ArrayList(mod.kv_cache.SlotInfo) = .empty;
        defer deinitSinfos(&sinfos_attn);

        self.stateReadInner(r, seq_id, flags, &sinfos_attn, exc) catch |err| {
            self.stateDrop(seq_id);
            return err;
        };
    }

    fn stateReadInner(self: *MemoryHybridIdx, r: mod.io.Reader, seq_id: i32, flags: u32, sinfos_attn: *std.ArrayList(mod.kv_cache.SlotInfo), exc: *mod.impl.Exception) mod.impl.Thrown!void {
        // the indexer cache has the SWA type of the attention cache, so both
        // read the same partial state
        try self.getMemAttn().stateReadSinfo(r, seq_id, flags, if (self.mem_idx != null) sinfos_attn else null, null, exc);

        try self.getMemRecr().stateRead(r, seq_id, flags, exc);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order.
        if (self.mem_idx) |m| {
            try m.stateReadSinfo(r, seq_id, flags, null, sinfos_attn.items, exc);
            // a restore that rewrites cells does it behind the pool
            // layout's back
            if (sinfos_attn.items.len != 0) {
                self.memIdxStaleSet(seq_id, 0);
            }
        }
    }

    /// Ports `llama_memory_hybrid_idx`'s `state_drop`
    /// (llama-memory-hybrid-idx.cpp:296 @1579b0254): forget `seq_id` in
    /// every cache at once, or the whole context when it is negative --
    /// directly, not through `seqRm`, which the recurrent cache may refuse
    /// and leave only the other two cleared.
    fn stateDrop(self: *MemoryHybridIdx, seq_id: i32) void {
        if (seq_id < 0) {
            self.clear(true);
            return;
        }
        self.getMemAttn().stateClear(seq_id);
        _ = self.getMemRecr().seqRm(seq_id, -1, -1);
        if (self.mem_idx) |m| {
            m.stateClear(seq_id);
            self.memIdxStaleSet(seq_id, 0);
        }
    }

    /// `llama_memory_hybrid`'s `get_mem_attn`.
    pub fn getMemAttn(self: *const MemoryHybridIdx) *mod.kv_cache.KvCache {
        return self.base.getMemAttn();
    }

    /// `llama_memory_hybrid`'s `get_mem_recr`.
    pub fn getMemRecr(self: *const MemoryHybridIdx) *mod.memory_recurrent.MemoryRecurrent {
        return self.base.getMemRecr();
    }

    /// Ports `llama_memory_hybrid_idx`'s `get_mem_idx` (llama-memory-hybrid-idx.cpp:313
    /// @1579b0254): null when the model carries no indexer.
    pub fn getMemIdx(self: *const MemoryHybridIdx) ?*mod.kv_cache.KvCache {
        return self.mem_idx;
    }

    /// Ports `llama_memory_hybrid_idx`'s `get_kpool` (llama-memory-hybrid-idx.h:83
    /// @1579b0254): the model's indexer pool size.
    pub fn getKpool(self: *const MemoryHybridIdx) u32 {
        return self.hparams_idx.indexer_kpool;
    }

    /// Ports `llama_memory_hybrid_idx`'s `get_kpool_by_order`
    /// (llama-memory-hybrid-idx.h:86 @1579b0254): whether a pool is `kpool`
    /// consecutive cells in sequence order (qwen4exp) rather than `kpool`
    /// consecutive positions.
    pub fn getKpoolByOrder(self: *const MemoryHybridIdx) bool {
        return self.hparams_idx.indexer_kpool_by_order;
    }

    /// Ports `llama_memory_hybrid_idx`'s `mem_idx_stale_get` (llama-memory-hybrid-idx.h:109 @1579b0254).
    pub fn memIdxStaleGet(self: *const MemoryHybridIdx) *const StalePos {
        return &self.mem_idx_stale;
    }

    /// Ports `llama_memory_hybrid_idx`'s `mem_idx_stale_clear` (llama-memory-hybrid-idx.h:110 @1579b0254).
    pub fn memIdxStaleClear(self: *MemoryHybridIdx) void {
        self.mem_idx_stale = stalePosClean();
    }

    /// Ports `llama_memory_hybrid_idx`'s `kpool_layout_get`
    /// (llama-memory-hybrid-idx.cpp:380 @1579b0254).
    pub fn kpoolLayoutGet(self: *const MemoryHybridIdx) *const KpoolLayout {
        mod.impl.assert(self.kpool_lay != null, "llama-memory-hybrid-idx.cpp", 381, "kpool_lay != nullptr");
        return self.kpool_lay.?;
    }

    /// Ports `llama_memory_hybrid_idx`'s `kpool_layout_update`
    /// (llama-memory-hybrid-idx.cpp:388 @1579b0254): extend each sequence's
    /// pools with the cells appended since -- an edit after the sequence's
    /// first position keeps every cell and pool before the stale position --
    /// or rebuild them for a new sequence, an edit at or before its first
    /// position, or cells that no longer add up.
    ///
    /// Return: the layout, borrowed from the memory.
    pub fn kpoolLayoutUpdate(self: *MemoryHybridIdx) *const KpoolLayout {
        mod.impl.assert(self.mem_idx != null, "llama-memory-hybrid-idx.cpp", 389, "mem_idx != nullptr");
        const m = self.mem_idx.?;

        if (self.kpool_lay == null) {
            const l = std.heap.c_allocator.create(KpoolLayout) catch oom();
            l.* = .{};
            self.kpool_lay = l;
        }
        const lay = self.kpool_lay.?;

        const kpool = self.getKpool();
        const n_stream_kv = m.getNStream();
        const unified = n_stream_kv == 1;

        lay.n_pool_real = 0;

        for (0..mod.kv_cells.max_seq) |su| {
            const s: i32 = @intCast(su);
            const sq = &lay.seqs[su];

            // A cache that is not unified gives each sequence its own
            // stream, with stream-local cell indices.
            if (!unified and su >= n_stream_kv) {
                sq.reset();
                continue;
            }

            const cells = m.getCells(if (unified) 0 else s);
            const sp = cells.seqPosGet(s);

            sq.strm = if (unified) 0 else m.getStream(s);

            // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
            // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
            const stale = self.mem_idx_stale[su];
            var keep = sq.cells.items.len != 0 and sp.len != 0 and sq.pos_min == sp[0].pos and stale > sq.pos_min;
            if (keep) {
                if (stale != pos_clean) {
                    const cut = lowerBoundPosCell(sq.cells.items, .{ .pos = stale, .cell = 0 });
                    sq.cells.shrinkRetainingCapacity(cut);
                    while (sq.pools.items.len != 0 and sq.pools.items[sq.pools.items.len - 1] +% kpool > sq.cells.items.len) {
                        _ = sq.pools.pop();
                    }
                    sq.j_next = if (sq.pools.items.len == 0) 0 else sq.pools.items[sq.pools.items.len - 1] +% kpool;
                }
                const it = if (stale == pos_clean) upperBoundPosCell(sp, sq.cells.items[sq.cells.items.len - 1]) else lowerBoundPosCell(sp, .{ .pos = stale, .cell = 0 });
                sq.cells.appendSlice(std.heap.c_allocator, sp[it..]) catch oom();
                keep = sq.cells.items.len == sp.len;
            }

            // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
            if (!keep) {
                sq.cells.clearRetainingCapacity();
                sq.cells.appendSlice(std.heap.c_allocator, sp) catch oom();
                sq.pools.clearRetainingCapacity();
                sq.j_next = 0;
                sq.pos_min = if (sp.len == 0) 0 else sp[0].pos;
            }

            // Pools start at the first valid token.
            var j = sq.j_next;
            const n = sq.cells.items.len;
            if (self.hparams_idx.indexer_kpool_by_order) {
                // Consecutive cells in sequence order, whatever their positions.
                while (j + kpool <= n) : (j += kpool) {
                    sq.pools.append(std.heap.c_allocator, @intCast(j)) catch oom();
                }
            } else {
                while (j + kpool <= n) {
                    const p0 = sq.cells.items[j].pos;
                    if (@rem(p0 -% sq.pos_min, @as(i32, @bitCast(kpool))) != 0) {
                        j += 1;
                        continue;
                    }
                    var ok = true;
                    var k: u32 = 1;
                    while (k < kpool) : (k += 1) {
                        if (sq.cells.items[j + k].pos != p0 +% @as(i32, @bitCast(k))) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        sq.pools.append(std.heap.c_allocator, @intCast(j)) catch oom();
                        j += kpool;
                    } else {
                        j += 1;
                    }
                }
            }
            sq.j_next = j;

            lay.n_pool_real +%= @intCast(sq.pools.items.len);
        }

        return lay;
    }

    // -------------------------------------------------------------------------
    // The memory interface

    pub fn memoryOf(self: *MemoryHybridIdx) mod.memory.Memory {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: mod.memory.Memory.VTable = .{
        .initBatch = struct {
            fn f(p: *anyopaque, b: *mod.batch.BatchAllocr, n: u32, e: bool) mod.memory.Context {
                return from(p).initBatch(b, n, e).contextOf();
            }
        }.f,
        .initFull = struct {
            fn f(p: *anyopaque) mod.memory.Context {
                return from(p).initFull().contextOf();
            }
        }.f,
        .initUpdate = struct {
            fn f(p: *anyopaque, l: *anyopaque, o: bool) mod.memory.Context {
                return from(p).initUpdate(l, o).contextOf();
            }
        }.f,
        .getCanShift = struct {
            fn f(p: *anyopaque) bool {
                return from(p).getCanShift();
            }
        }.f,
        .clear = struct {
            fn f(p: *anyopaque, d: bool) void {
                from(p).clear(d);
            }
        }.f,
        .seqRm = struct {
            fn f(p: *anyopaque, s: i32, p0: i32, p1: i32) bool {
                return from(p).seqRm(s, p0, p1);
            }
        }.f,
        .seqCp = struct {
            fn f(p: *anyopaque, a: i32, b: i32, p0: i32, p1: i32) void {
                from(p).seqCp(a, b, p0, p1);
            }
        }.f,
        .seqKeep = struct {
            fn f(p: *anyopaque, s: i32) void {
                from(p).seqKeep(s);
            }
        }.f,
        .seqAdd = struct {
            fn f(p: *anyopaque, s: i32, p0: i32, p1: i32, sh: i32) void {
                from(p).seqAdd(s, p0, p1, sh);
            }
        }.f,
        .seqDiv = struct {
            fn f(p: *anyopaque, s: i32, p0: i32, p1: i32, d: c_int) void {
                from(p).seqDiv(s, p0, p1, d);
            }
        }.f,
        .seqPosMin = struct {
            fn f(p: *anyopaque, s: i32) i32 {
                return from(p).seqPosMin(s);
            }
        }.f,
        .seqPosMax = struct {
            fn f(p: *anyopaque, s: i32) i32 {
                return from(p).seqPosMax(s);
            }
        }.f,
        .memoryBreakdown = struct {
            fn f(p: *anyopaque, out: *std.ArrayList(mod.memory.BuftSize)) void {
                from(p).memoryBreakdown(out);
            }
        }.f,
        .stateWrite = struct {
            fn f(p: *anyopaque, w: mod.io.Writer, s: i32, fl: u32, e: *mod.impl.Exception) mod.impl.Thrown!void {
                return from(p).stateWrite(w, s, fl, e);
            }
        }.f,
        .stateRead = struct {
            fn f(p: *anyopaque, r: mod.io.Reader, s: i32, fl: u32, e: *mod.impl.Exception) mod.impl.Thrown!void {
                return from(p).stateRead(r, s, fl, e);
            }
        }.f,
        .destroy = struct {
            fn f(p: *anyopaque) void {
                from(p).destroy();
            }
        }.f,
    };

    fn from(p: *anyopaque) *MemoryHybridIdx {
        return @ptrCast(@alignCast(p));
    }
};

/// Ports `llama_memory_hybrid_idx_ns` (llama-memory-hybrid-idx.cpp:322
/// @1579b0254): the streams in each ubatch's slot info, `get_k`/`get_v`'s
/// `ns`.
fn streamsPerUbatch(sinfos: []const mod.kv_cache.SlotInfo) std.ArrayList(u32) {
    var res: std.ArrayList(u32) = .empty;
    res.ensureTotalCapacity(std.heap.c_allocator, sinfos.len) catch oom();
    for (sinfos) |*si| res.appendAssumeCapacity(si.s1 - si.s0 + 1);
    return res;
}

/// Ports `llama_memory_hybrid_idx_context`'s `kpool_access`
/// (llama-memory-hybrid-idx.h:137 @1579b0254): the indexer storage of one
/// layer seen two ways -- the per-token part of each row (glm5-next: key |
/// gate, qwen4exp: key) and the pooled key after it.
pub const KpoolAccess = struct {
    ctx: *mod.impl.llama_c.ggml_context,
    key_gate: *mod.impl.llama_c.ggml_tensor,
    pooled: *mod.impl.llama_c.ggml_tensor,

    /// Ports the constructor of `kpool_access`
    /// (llama-memory-hybrid-idx.cpp:587 @1579b0254).
    fn init(ctx: *mod.impl.llama_c.ggml_context, k: *mod.impl.llama_c.ggml_tensor, n_embd: i64) KpoolAccess {
        const n_tok = k.ne[0] - n_embd;
        mod.impl.assert(n_tok > 0 and @rem(n_tok, n_embd) == 0, "llama-memory-hybrid-idx.cpp", 590, "n_tok > 0 && n_tok % n_embd == 0");

        const n_cells = k.ne[1] * k.ne[2];

        // Pool indices can refer to other streams, so these are views of
        // the whole storage.
        return .{
            .ctx = ctx,
            .key_gate = mod.impl.llama_c.ggml_view_2d(ctx, k, n_tok, n_cells, k.nb[1], 0),
            .pooled = mod.impl.llama_c.ggml_view_2d(ctx, k, n_embd, n_cells, k.nb[1], mod.impl.llama_c.ggml_row_size(k.type, n_tok)),
        };
    }

    /// Ports `kpool_access`'s `gather_key_gate` (llama-memory-hybrid-idx.cpp:600 @1579b0254).
    pub fn gatherKeyGate(self: KpoolAccess, idxs: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        return mod.impl.llama_c.ggml_get_rows(self.ctx, self.key_gate, idxs);
    }

    /// Ports `kpool_access`'s `scatter_pooled` (llama-memory-hybrid-idx.cpp:604 @1579b0254).
    pub fn scatterPooled(self: KpoolAccess, values: *mod.impl.llama_c.ggml_tensor, idxs: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        return mod.impl.llama_c.ggml_set_rows(self.ctx, self.pooled, values, idxs);
    }

    /// Ports `kpool_access`'s `gather_pooled` (llama-memory-hybrid-idx.cpp:608 @1579b0254).
    pub fn gatherPooled(self: KpoolAccess, idxs: *mod.impl.llama_c.ggml_tensor) *mod.impl.llama_c.ggml_tensor {
        return mod.impl.llama_c.ggml_get_rows(self.ctx, self.pooled, idxs);
    }
};

/// Ports `llama_memory_hybrid_idx_context` (llama-memory-hybrid-idx.h:135
/// @1579b0254).
pub const HybridIdxContext = struct {
    /// The `llama_memory_hybrid_idx_context`'s base. The `memory.Context`
    /// points here.
    base: mod.memory_hybrid.HybridContext,
    mem: ?*MemoryHybridIdx = null,
    /// Streams per ubatch, read from the slot infos before `ctx_idx` takes
    /// them.
    ns_ubatch: std.ArrayList(u32) = .empty,
    /// Each ubatch's indexer cells, kept for pools in cache order
    /// (qwen4exp): token `s*n + i` of ubatch `u` sits in cell `idxs[s][i]`
    /// of stream `strm[s]` of `sinfos_kpool[u]`, and several cells can
    /// share a position.
    sinfos_kpool: std.ArrayList(mod.kv_cache.SlotInfo) = .empty,
    /// Null unless the model has an indexer.
    ctx_idx: ?*mod.kv_cache.KvCacheContext = null,
    /// The base's ubatch cursor, private there.
    i_cur: usize = 0,

    /// Which pools this ubatch must re-pool; null until built.
    kpool_st: ?*KpoolState = null,
    /// The ubatch `kpool_st` was built for, against reads before `apply`.
    i_kpool: usize = std.math.maxInt(usize),

    /// The positions each sequence must re-pool from, cleared only after
    /// the first ubatch succeeds.
    mem_idx_stale_batch: StalePos = stalePosClean(),

    /// Ports the status constructor of `llama_memory_hybrid_idx_context`
    /// (llama-memory-hybrid-idx.cpp:482 @1579b0254).
    pub fn createStatus(status: mod.memory.Status) *HybridIdxContext {
        const self = std.heap.c_allocator.create(HybridIdxContext) catch oom();
        self.* = .{ .base = mod.memory_hybrid.HybridContext.initStatus(status) };
        return self;
    }

    /// Ports the full-memory constructor of `llama_memory_hybrid_idx_context`
    /// (llama-memory-hybrid-idx.cpp:485 @1579b0254). Graph reservation walks
    /// a full context, and qwen4exp builds the sparse attention only when
    /// the indexer context is set: without it the reserved worst case would
    /// be the dense graph. The pool counts are sized for every pool the
    /// cache can hold.
    pub fn createFull(mem: *MemoryHybridIdx) *HybridIdxContext {
        const self = std.heap.c_allocator.create(HybridIdxContext) catch oom();
        self.* = .{ .base = mod.memory_hybrid.HybridContext.initFull(mem.base), .mem = mem };
        if (mem.getMemIdx()) |m| {
            self.ns_ubatch.append(std.heap.c_allocator, m.getNStream()) catch oom();
            self.ctx_idx = mod.kv_cache.KvCacheContext.createFull(m);
        }
        if (self.kpoolTrack()) {
            _ = mem.kpoolLayoutUpdate();
            var st = self.kpoolBuildSizes();
            const idx = mem.getMemIdx().?;
            const n_pool_max: u64 = @as(u64, idx.getSize() / mem.getKpool()) * idx.getNSeqMax();
            mod.impl.assert(n_pool_max <= std.math.maxInt(u32) - 64, "llama-memory-hybrid-idx.cpp", 499, "n_pool_max <= UINT32_MAX - 64");
            st.n_pool_real = @max(st.n_pool_real, @as(u32, @intCast(n_pool_max)));
            st.n_pool_ub = st.n_pool_real;
            st.n_new = st.n_pool_real;
            st.n_new_g = @max(st.n_new, 1);
            const p = std.heap.c_allocator.create(KpoolState) catch oom();
            p.* = st;
            self.kpool_st = p;
            self.i_kpool = 0;
        }
        return self;
    }

    /// Ports the update constructor of `llama_memory_hybrid_idx_context`
    /// (llama-memory-hybrid-idx.cpp:509 @1579b0254): `update` applies a
    /// pending cross-stream `seq_cp`, without which the copy keeps stale
    /// indexer keys.
    pub fn createUpdate(mem: *MemoryHybridIdx, lctx: *anyopaque, optimize: bool) *HybridIdxContext {
        const self = std.heap.c_allocator.create(HybridIdxContext) catch oom();
        self.* = .{ .base = mod.memory_hybrid.HybridContext.initUpdate(mem.base, lctx, optimize), .mem = mem };
        if (mem.getMemIdx()) |m| self.ctx_idx = m.initUpdate(lctx, optimize);
        return self;
    }

    /// Ports the batch constructor of `llama_memory_hybrid_idx_context`
    /// (llama-memory-hybrid-idx.cpp:519 @1579b0254): takes the three lists;
    /// the base and the indexer each get their own copy of the ubatches,
    /// and a sequence edit since the last batch forces its touched
    /// positions to re-pool.
    pub fn createBatch(mem: *MemoryHybridIdx, sinfos_attn: std.ArrayList(mod.kv_cache.SlotInfo), sinfos_idx: std.ArrayList(mod.kv_cache.SlotInfo), ubatches: std.ArrayList(mod.batch.Ubatch)) *HybridIdxContext {
        const self = std.heap.c_allocator.create(HybridIdxContext) catch oom();
        const ns = streamsPerUbatch(sinfos_idx.items);
        const sinfos_kpool: std.ArrayList(mod.kv_cache.SlotInfo) = if (mem.getMemIdx() != null and mem.getKpool() > 0 and mem.getKpoolByOrder()) cloneSinfos(sinfos_idx.items) else .empty;
        var ctx_idx: ?*mod.kv_cache.KvCacheContext = null;
        if (mem.getMemIdx()) |m| {
            ctx_idx = mod.kv_cache.KvCacheContext.createBatch(m, sinfos_idx, mod.memory_hybrid.retainedCopy(ubatches.items));
        } else {
            var unused = sinfos_idx;
            deinitSinfos(&unused);
        }
        self.* = .{
            .base = mod.memory_hybrid.HybridContext.initBatch(mem.base, sinfos_attn, ubatches),
            .mem = mem,
            .ns_ubatch = ns,
            .sinfos_kpool = sinfos_kpool,
            .ctx_idx = ctx_idx,
            .mem_idx_stale_batch = mem.memIdxStaleGet().*,
        };
        return self;
    }

    /// Return: nothing.
    pub fn destroy(self: *HybridIdxContext) void {
        if (self.ctx_idx) |x| x.destroy();
        if (self.kpool_st) |st| {
            st.deinit();
            std.heap.c_allocator.destroy(st);
        }
        deinitSinfos(&self.sinfos_kpool);
        self.ns_ubatch.deinit(std.heap.c_allocator);
        self.base.deinit();
        std.heap.c_allocator.destroy(self);
    }

    /// The extension behind a hybrid context, the C++'s
    /// `static_cast<const llama_memory_hybrid_idx_context *>`: valid only
    /// for a context `MemoryHybridIdx` made, as qwen4exp's and glm5-next's
    /// always are.
    pub fn fromBase(base: *const mod.memory_hybrid.HybridContext) *const HybridIdxContext {
        return @alignCast(@fieldParentPtr("base", base));
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `next`
    /// (llama-memory-hybrid-idx.cpp:537 @1579b0254): the staleness is
    /// cleared only after a successful first ubatch.
    pub fn next(self: *HybridIdxContext) bool {
        if (self.i_cur == 0) {
            if (self.mem) |m| m.memIdxStaleClear();
        }
        if (self.ctx_idx) |x| _ = x.next();
        self.i_cur += 1;
        return self.base.next();
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `apply`
    /// (llama-memory-hybrid-idx.cpp:552 @1579b0254): `&`, so the indexer
    /// applies whatever the base answered; then the pool layout takes this
    /// ubatch's cells, and the state what it must re-pool.
    pub fn apply(self: *HybridIdxContext) bool {
        var res = self.base.apply();
        if (self.ctx_idx) |x| res = @intFromBool(res) & @intFromBool(x.apply()) != 0;

        if (res and self.kpoolTrack()) {
            _ = self.mem.?.kpoolLayoutUpdate();
            if (self.kpool_st == null) {
                const p = std.heap.c_allocator.create(KpoolState) catch oom();
                p.* = .{};
                self.kpool_st = p;
            }
            self.kpoolBuildState(self.getUbatch());
            self.i_kpool = self.i_cur;
        }

        return res;
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `kpool_track`
    /// (llama-memory-hybrid-idx.cpp:572 @1579b0254): whether this context
    /// tracks k-pool states, derived from the memory rather than cached.
    fn kpoolTrack(self: *const HybridIdxContext) bool {
        const m = self.mem orelse return false;
        return m.getMemIdx() != null and m.getKpool() > 0 and self.ns_ubatch.items.len != 0;
    }

    /// `llama_memory_hybrid_context`'s `get_status`.
    pub fn getStatus(self: *const HybridIdxContext) mod.memory.Status {
        return self.base.getStatus();
    }

    /// `llama_memory_hybrid_context`'s `get_ubatch`.
    pub fn getUbatch(self: *const HybridIdxContext) *const mod.batch.Ubatch {
        return self.base.getUbatch();
    }

    /// `llama_memory_hybrid_context`'s `get_attn`.
    pub fn getAttn(self: *const HybridIdxContext) *const mod.kv_cache.KvCacheContext {
        return self.base.getAttn();
    }

    /// `llama_memory_hybrid_context`'s `get_recr`.
    pub fn getRecr(self: *const HybridIdxContext) *const mod.memory_recurrent.RecurrentContext {
        return self.base.getRecr();
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `get_idx`
    /// (llama-memory-hybrid-idx.cpp:577 @1579b0254): null with no indexer.
    pub fn getIdx(self: *const HybridIdxContext) ?*const mod.kv_cache.KvCacheContext {
        return self.ctx_idx;
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `get_n_stream`
    /// (llama-memory-hybrid-idx.cpp:581 @1579b0254): the streams in the
    /// current slot info, `get_k`/`get_v`'s `ns`; 1 when unified.
    pub fn getNStream(self: *const HybridIdxContext) u32 {
        mod.impl.assert(self.i_cur < self.ns_ubatch.items.len, "llama-memory-hybrid-idx.cpp", 582, "i_cur < ns_ubatch.size()");
        return self.ns_ubatch.items[self.i_cur];
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `get_kpool_access`
    /// (llama-memory-hybrid-idx.cpp:612 @1579b0254).
    pub fn getKpoolAccess(self: *const HybridIdxContext, ctx: *mod.impl.llama_c.ggml_context, il: i32, n_embd: i64) KpoolAccess {
        mod.impl.assert(self.mem != null and self.mem.?.getMemIdx() != null, "llama-memory-hybrid-idx.cpp", 614, "mem != nullptr && mem->get_mem_idx() != nullptr");
        return KpoolAccess.init(ctx, self.mem.?.getMemIdx().?.getKStorage(il), n_embd);
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `kpool_build_sizes`
    /// (llama-memory-hybrid-idx.cpp:622 @1579b0254): the sizes alone, for
    /// the full context, so `getNKpool` works during graph reserve.
    fn kpoolBuildSizes(self: *const HybridIdxContext) KpoolState {
        const lay = self.mem.?.kpoolLayoutGet();
        return .{ .n_pool_real = lay.n_pool_real };
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `kpool_build_state`
    /// (llama-memory-hybrid-idx.cpp:640 @1579b0254): which pools this ubatch
    /// must re-pool. `cpy_k` writes each token's key | gate into its row,
    /// pooled slots zeroed; this marks the pools the ubatch touches or
    /// completes as new -- one pool every `kpool` tokens during decode; the
    /// graph pools only those and scatters each result into the pooled
    /// slot of its pool's last member, then gathers every pool through
    /// `pool_cells`. A sequence edit stales the pools from the edited
    /// position on, and the next batch's first ubatch rebuilds them from
    /// the key | gate rows, which are still valid.
    ///
    /// A pool is marked once per rep: sequences sharing cells (a `seq_cp`,
    /// or tokens decoded for several sequences) share their pools, whose
    /// one pooled row they all read through `pool_cells`, so the scatter's
    /// rows stay unique.
    fn kpoolBuildState(self: *HybridIdxContext, ubatch: *const mod.batch.Ubatch) void {
        const mem = self.mem.?;
        const lay = mem.kpoolLayoutGet();
        const st = self.kpool_st.?;

        const idx = mem.getMemIdx().?;
        const kv_size: u32 = idx.getSize();
        const kpool = mem.getKpool();

        st.n_pool_real = lay.n_pool_real;
        st.n_new = 0;
        st.generation +%= 1;
        if (st.generation == 0) {
            @memset(st.is_new.items, 0);
            @memset(st.rep_gen.items, 0);
            st.generation = 1;
        }
        resizeU32(&st.is_new, lay.n_pool_real);
        resizeU32(&st.rep_gen, @as(usize, kv_size) * idx.getNStream());

        var pool_start: [mod.kv_cells.max_seq]u32 = undefined;

        const Mark = struct {
            st: *KpoolState,
            lay: *const KpoolLayout,
            pool_start: *const [mod.kv_cells.max_seq]u32,
            kv_size: u32,
            kpool: u32,

            fn mark(m: @This(), s: usize, k: usize) void {
                const sq = &m.lay.seqs[s];
                const rep: usize = @as(usize, sq.strm) * m.kv_size + sq.cells.items[sq.pools.items[k] + m.kpool - 1].cell;
                if (m.st.rep_gen.items[rep] != m.st.generation) {
                    m.st.rep_gen.items[rep] = m.st.generation;
                    m.st.is_new.items[m.pool_start[s] + k] = m.st.generation;
                    m.st.n_new += 1;
                }
            }
        };
        const marker: Mark = .{ .st = st, .lay = lay, .pool_start = &pool_start, .kv_size = kv_size, .kpool = kpool };

        var ip: u32 = 0;
        for (0..mod.kv_cells.max_seq) |su| {
            const sq = &lay.seqs[su];
            pool_start[su] = ip;
            ip += @intCast(sq.pools.items.len);

            // A sequence edit stales only the pools ending after it.
            const stale_from: i32 = if (self.i_cur == 0) self.mem_idx_stale_batch[su] else pos_clean;
            if (stale_from == pos_clean) continue;

            // `lower_bound`: the first pool whose last member is not before it
            var lo: usize = 0;
            var hi: usize = sq.pools.items.len;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (sq.cells.items[sq.pools.items[mid] + kpool - 1].pos < stale_from) lo = mid + 1 else hi = mid;
            }
            for (lo..sq.pools.items.len) |pi| marker.mark(su, pi);
        }
        mod.impl.assert(ip == st.is_new.items.len, "llama-memory-hybrid-idx.cpp", 691, "ip == st.is_new.size()");

        // the indexer scores only the pools of the ubatch's sequences
        st.n_pool_ub = 0;
        for (0..ubatch.n_seqs_unq) |i| {
            st.n_pool_ub +%= @intCast(lay.seqs[@intCast(ubatch.seq_id_unq[i])].pools.items.len);
        }

        // In order mode a token's cell gives its rank, and the rank its
        // pool: positions cannot, as an image shares one.
        const by_order = mem.getKpoolByOrder();
        const sinfo: ?*const mod.kv_cache.SlotInfo = if (by_order) &self.sinfos_kpool.items[self.i_cur] else null;
        const n_tps: u32 = if (sinfo) |si| @intCast(si.size()) else 0;

        for (0..ubatch.n_tokens) |i| {
            const p = ubatch.pos[i];
            var k: usize = 0;
            while (k < ubatch.n_seq_id[i]) : (k += 1) {
                const s: usize = @intCast(ubatch.seq_id[i][k]);
                const sq = &lay.seqs[s];
                if (by_order) {
                    const r = kpoolRank(sq.cells.items, p, sinfo.?.idxs.items[i / n_tps].items[i % n_tps]);
                    mod.impl.assert(r >= 0, "llama-memory-hybrid-idx.cpp", 711, "r >= 0");
                    const pool: usize = @as(usize, @intCast(r)) / kpool;
                    if (pool < sq.pools.items.len) marker.mark(s, pool);
                    continue;
                }
                // `upper_bound`: the first pool starting after p
                var lo: usize = 0;
                var hi: usize = sq.pools.items.len;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (!(p < sq.cells.items[sq.pools.items[mid]].pos)) lo = mid + 1 else hi = mid;
                }
                if (lo == 0) continue;
                const it = lo - 1;
                if (p <= sq.cells.items[sq.pools.items[it] + kpool - 1].pos) {
                    marker.mark(s, it);
                }
            }
        }

        // A ubatch touches at most t_s/kpool + 1 pools per sequence: pad to
        // that bound so the graph keeps its shape as the count moves, but
        // never past n_pool_max, the most the reserve sized for.
        const n_pool_max: u32 = kv_size / kpool *% idx.getNSeqMax();
        const bound: u32 = ubatch.n_tokens / kpool +% ubatch.n_seqs_unq;
        st.n_new_g = @max(@max(st.n_new, 1), @min(@min(bound, kpoolPad(st.n_pool_real) - 1), n_pool_max));
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `kpool_cur`
    /// (llama-memory-hybrid-idx.cpp:736 @1579b0254).
    fn kpoolCur(self: *const HybridIdxContext) *const KpoolState {
        mod.impl.assert(self.kpool_st != null and self.i_kpool == self.i_cur, "llama-memory-hybrid-idx.cpp", 737, "kpool_st != nullptr && i_kpool == i_cur && \"k-pool state read before apply()\"");
        return self.kpool_st.?;
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `get_n_kpool`
    /// (llama-memory-hybrid-idx.cpp:742 @1579b0254): the padded count of
    /// the pools of the ubatch's sequences, whose last pool is always
    /// unused.
    pub fn getNKpool(self: *const HybridIdxContext) u32 {
        return kpoolPad(self.kpoolCur().n_pool_ub);
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `get_n_kpool_new`
    /// (llama-memory-hybrid-idx.cpp:746 @1579b0254): the pools to re-pool
    /// this ubatch, padded to a stable bound and never below 1.
    pub fn getNKpoolNew(self: *const HybridIdxContext) u32 {
        return self.kpoolCur().n_new_g;
    }

    /// Ports `llama_memory_hybrid_idx_context`'s `set_input_kpool`
    /// (llama-memory-hybrid-idx.cpp:750 @1579b0254): the k-pool indexer's
    /// inputs for the current ubatch, every cell index stream-local, the
    /// padding at the `n_kv` sentinel row; only the pools of the ubatch's
    /// sequences are scored.
    ///
    /// - `pool_cells` I32 `[n_pool]`: each scored pool's rep cell, where its
    ///   pooled key lives
    /// - `pool_idxs` I32 `[kpool, n_pool]`: each pool's member cells
    /// - `pool_mask` F32/F16 `[n_pool, n_tokens]`: 0 where a pool is visible
    ///   to a token -- of its sequence and ending at or before it
    /// - `tail_idxs` I32 `[kpool - 1, n_tokens]`: the cells of each token's
    ///   incomplete trailing pool
    /// - `sel_mask` F32 `[n_sel, 1, 1, n_tokens]`, optional: 0 for the live
    ///   selection slots, -inf for the dead ones
    /// - `new_pool_idxs` I32 `[kpool, n_new_g]`, `new_pool_rep` I64
    ///   `[n_new_g]`: the pools to re-pool and the rows to scatter them to
    /// - `new_pool_pos` I32 `[4*n_new_g]`, optional: each new pool's first
    ///   member's M-RoPE position, for keys rotated at pooling time
    pub fn setInputKpool(
        self: *const HybridIdxContext,
        pool_cells: *mod.impl.llama_c.ggml_tensor,
        pool_idxs: *mod.impl.llama_c.ggml_tensor,
        pool_mask: *mod.impl.llama_c.ggml_tensor,
        tail_idxs: *mod.impl.llama_c.ggml_tensor,
        sel_mask: ?*mod.impl.llama_c.ggml_tensor,
        new_pool_idxs: *mod.impl.llama_c.ggml_tensor,
        new_pool_rep: ?*mod.impl.llama_c.ggml_tensor,
        ubatch: *const mod.batch.Ubatch,
        new_pool_pos: ?*mod.impl.llama_c.ggml_tensor,
    ) void {
        const f = "llama-memory-hybrid-idx.cpp";
        mod.impl.assert(self.mem != null and self.mem.?.getMemIdx() != null, f, 753, "mem != nullptr && mem->get_mem_idx() != nullptr");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(pool_cells.buffer), f, 754, "ggml_backend_buffer_is_host(pool_cells->buffer)");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(pool_idxs.buffer), f, 755, "ggml_backend_buffer_is_host(pool_idxs->buffer)");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(pool_mask.buffer), f, 756, "ggml_backend_buffer_is_host(pool_mask->buffer)");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(tail_idxs.buffer), f, 757, "ggml_backend_buffer_is_host(tail_idxs->buffer)");

        const mem = self.mem.?;
        const m_idx = mem.getMemIdx().?;
        const kpool = mem.getKpool();
        const n_kv = self.getIdx().?.getNKv();

        const st = self.kpoolCur();
        const lay = mem.kpoolLayoutGet();

        const n_tokens: u32 = ubatch.n_tokens;
        const n_pool: u32 = @intCast(pool_cells.ne[0]);
        const n_new = st.n_new;
        // the graph always pools at least one entry, padded to a stable
        // bound (see `kpoolBuildState`)
        const n_new_g = st.n_new_g;

        const by_order = mem.getKpoolByOrder();

        mod.impl.assert(n_pool == kpoolPad(st.n_pool_ub), f, 773, "n_pool == kpool_pad(st.n_pool_ub)");
        mod.impl.assert(st.is_new.items.len == st.n_pool_real, f, 774, "st.is_new.size() == st.n_pool_real");
        mod.impl.assert(pool_mask.ne[0] == n_pool and pool_mask.ne[1] == n_tokens, f, 775, "pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens");
        mod.impl.assert(tail_idxs.ne[0] == @as(i64, kpool) - 1 and tail_idxs.ne[1] == n_tokens, f, 776, "tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens");
        mod.impl.assert(pool_idxs.ne[0] == kpool and pool_idxs.ne[1] == n_pool, f, 777, "pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(new_pool_idxs.buffer), f, 778, "ggml_backend_buffer_is_host(new_pool_idxs->buffer)");
        mod.impl.assert(mod.impl.llama_c.ggml_nelements(new_pool_idxs) == kpool * n_new_g, f, 779, "ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g");
        // the graph always scatters the fresh pooled keys back into the cache
        mod.impl.assert(new_pool_rep != null and mod.impl.llama_c.ggml_backend_buffer_is_host(new_pool_rep.?.buffer), f, 781, "new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer)");
        mod.impl.assert(new_pool_rep.?.ne[0] == n_new_g, f, 782, "new_pool_rep->ne[0] == (int64_t) n_new_g");
        if (new_pool_pos) |npp| {
            mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(npp.buffer), f, 784, "ggml_backend_buffer_is_host(new_pool_pos->buffer)");
            mod.impl.assert(npp.ne[0] == 4 * @as(i64, n_new_g), f, 785, "new_pool_pos->ne[0] == 4*(int64_t) n_new_g");
        }

        const kv_size: u32 = m_idx.getSize();
        const n_stream_kv: u32 = m_idx.getNStream();

        const Gcell = struct {
            fn of(sq: *const KpoolLayout.Seq, size: u32, cell: u32) i64 {
                return @as(i64, sq.strm) * size + cell;
            }
        };

        // The sequences of this ubatch: only their pools are scored.
        var seq_in_ub: [mod.kv_cells.max_seq]bool = @splat(false);
        for (0..n_tokens) |i| {
            var k: usize = 0;
            while (k < ubatch.n_seq_id[i]) : (k += 1) seq_in_ub[@intCast(ubatch.seq_id[i][k])] = true;
        }

        // A cell of this ubatch, written before any read, so the padded
        // pools read a finite K row.
        var dummy_cell: i64 = 0;
        {
            const s: usize = @intCast(ubatch.seq_id[0][0]);
            const sq = &lay.seqs[s];
            const it = lowerBoundPosCell(sq.cells.items, .{ .pos = ubatch.pos[0], .cell = 0 });
            mod.impl.assert(it != sq.cells.items.len and sq.cells.items[it].pos == ubatch.pos[0], f, 809, "it != sq.cells.end() && it->first == ubatch->pos[0]");
            dummy_cell = Gcell.of(sq, kv_size, sq.cells.items[it].cell);
        }

        // In order mode a token sees the pools and the tail up to its own
        // rank in the sequence, which its cell pins down.
        var rank: std.ArrayList(i64) = .empty;
        defer rank.deinit(std.heap.c_allocator);
        if (by_order) {
            const sinfo = &self.sinfos_kpool.items[self.i_cur];
            const n_tps: u32 = @intCast(sinfo.size());

            rank.resize(std.heap.c_allocator, n_tokens) catch oom();
            for (0..n_tokens) |i| {
                rank.items[i] = kpoolRank(lay.seqs[@intCast(ubatch.seq_id[i][0])].cells.items, ubatch.pos[i], sinfo.idxs.items[i / n_tps].items[i % n_tps]);
                mod.impl.assert(rank.items[i] >= 0, f, 822, "rank[i] >= 0");
            }
        }

        // Padding and absent cells point at the n_kv sentinel row, one past
        // the live cells.
        const sentinel: i32 = @bitCast(n_kv);

        var gm: ?[*]f32 = null;
        var n_sel: u32 = 0;
        // Pools per token in the selection.
        var n_top: u32 = 0;
        if (sel_mask) |g| {
            mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(g.buffer), f, 833, "ggml_backend_buffer_is_host(sel_mask->buffer)");
            mod.impl.assert(g.type == mod.impl.llama_c.GGML_TYPE_F32, f, 834, "sel_mask->type == GGML_TYPE_F32");
            mod.impl.assert(g.ne[3] == n_tokens and g.ne[1] == 1 and g.ne[2] == 1, f, 835, "sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1");
            n_sel = @intCast(g.ne[0]);
            // the tail slots, when selected, are the n_sel % kpool != 0 remainder
            n_top = n_sel / kpool;
            mod.impl.assert(n_sel % kpool == 0 or n_sel % kpool == kpool - 1, f, 839, "n_sel % kpool == 0 || n_sel % kpool == kpool - 1");
            gm = @ptrCast(@alignCast(g.data));
        }

        // pools are laid out per sequence
        var seq_pool_start: [mod.kv_cells.max_seq]u32 = @splat(0);
        var pool_end: std.ArrayList(i32) = .empty;
        defer pool_end.deinit(std.heap.c_allocator);
        pool_end.ensureTotalCapacity(std.heap.c_allocator, n_pool) catch oom();

        const pcell: [*]i32 = @ptrCast(@alignCast(pool_cells.data));
        const pidx: [*]i32 = @ptrCast(@alignCast(pool_idxs.data));
        const nidx: [*]i32 = @ptrCast(@alignCast(new_pool_idxs.data));
        const nrep: [*]i64 = @ptrCast(@alignCast(new_pool_rep.?.data));
        const npos: ?[*]i32 = if (new_pool_pos) |npp| @ptrCast(@alignCast(npp.data)) else null;

        if (npos) |np| @memset(np[0 .. 4 * @as(usize, n_new_g)], 0);

        // the reps of all pools, the padded new entries must not write them
        const n_cells: i64 = @as(i64, kv_size) * n_stream_kv;
        var is_rep: std.ArrayList(u8) = .empty;
        defer is_rep.deinit(std.heap.c_allocator);
        if (n_new_g > n_new) is_rep.appendNTimes(std.heap.c_allocator, 0, @intCast(n_cells)) catch oom();

        var i_new: u32 = 0;
        var ip_all: u32 = 0;
        for (0..mod.kv_cells.max_seq) |su| {
            const sq = &lay.seqs[su];
            seq_pool_start[su] = @intCast(pool_end.items.len);

            for (sq.pools.items) |j| {
                defer ip_all += 1;

                // The pooled key lives in the last member's row.
                const rep = sq.cells.items[j + kpool - 1].cell;
                if (is_rep.items.len != 0) {
                    is_rep.items[@intCast(Gcell.of(sq, kv_size, rep))] = 1;
                }

                if (st.is_new.items[ip_all] == st.generation) {
                    mod.impl.assert(i_new < n_new, f, 878, "i_new < n_new");
                    for (0..kpool) |k| {
                        nidx[@as(usize, i_new) * kpool + k] = @intCast(Gcell.of(sq, kv_size, sq.cells.items[j + k].cell));
                    }
                    nrep[i_new] = Gcell.of(sq, kv_size, rep);
                    if (npos) |np| {
                        // a pooled key is rotated to its first member's M-RoPE position
                        const cl = sq.cells.items[j].cell;
                        const e = m_idx.getCells(@intCast(su)).extGet(cl);
                        np[0 * @as(usize, n_new_g) + i_new] = sq.cells.items[j].pos;
                        np[1 * @as(usize, n_new_g) + i_new] = e.y;
                        np[2 * @as(usize, n_new_g) + i_new] = e.x;
                        np[3 * @as(usize, n_new_g) + i_new] = sq.cells.items[j].pos;
                    }
                    i_new += 1;
                }

                if (!seq_in_ub[su]) continue;

                const ipu: u32 = @intCast(pool_end.items.len);
                mod.impl.assert(ipu + 1 < n_pool, f, 900, "ip + 1 < n_pool");

                pcell[ipu] = @intCast(Gcell.of(sq, kv_size, rep));
                for (0..kpool) |k| {
                    pidx[@as(usize, ipu) * kpool + k] = @intCast(sq.cells.items[j + k].cell);
                }

                pool_end.appendAssumeCapacity(sq.cells.items[j + kpool - 1].pos);
            }
        }
        mod.impl.assert(i_new == n_new, f, 910, "i_new == n_new");
        mod.impl.assert(ip_all == st.n_pool_real and pool_end.items.len == st.n_pool_ub, f, 911, "ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub");

        // Padded entries re-pool cells whose pooled slot is never read (only
        // complete pools' reps are), each its own cell: entries sharing one
        // would write it from several threads in the scatter.
        if (n_new_g > n_new) {
            var pad_cell: i64 = 0;
            var i = n_new;
            while (i < n_new_g) : ({
                i += 1;
                pad_cell += 1;
            }) {
                while (pad_cell < n_cells and is_rep.items[@intCast(pad_cell)] != 0) pad_cell += 1;
                mod.impl.assert(pad_cell < n_cells, f, 921, "pad_cell < n_cells");
                for (0..kpool) |k| nidx[@as(usize, i) * kpool + k] = @intCast(pad_cell);
                nrep[i] = pad_cell;
            }
        }

        const n_pool_real: u32 = @intCast(pool_end.items.len);
        {
            var ipu = n_pool_real;
            while (ipu < n_pool) : (ipu += 1) {
                // pool_cells always addresses the K storage
                pcell[ipu] = @intCast(dummy_cell);
                for (0..kpool) |k| pidx[@as(usize, ipu) * kpool + k] = sentinel;
            }
        }

        // A pool is visible when it belongs to the token's sequence and
        // ends at or before it.
        const Fill = struct {
            fn run(comptime T: type, data: [*]T, ctx: anytype) void {
                const keep: T = if (T == u16) mod.impl.llama_c.ggml_fp32_to_fp16(0.0) else 0.0;
                const drop: T = if (T == u16) mod.impl.llama_c.ggml_fp32_to_fp16(-std.math.inf(f32)) else -std.math.inf(f32);

                for (0..ctx.n_tokens) |i| {
                    const s: usize = @intCast(ctx.ubatch.seq_id[i][0]);
                    const p = ctx.ubatch.pos[i];

                    const row = data + i * ctx.n_pool;
                    @memset(row[0..ctx.n_pool], drop);

                    const p0 = ctx.seq_pool_start[s];
                    const p1 = p0 + @as(u32, @intCast(ctx.lay.seqs[s].pools.items.len));
                    var nv: u32 = undefined;
                    if (ctx.by_order) {
                        nv = @min(p1 - p0, @as(u32, @intCast(@divTrunc(ctx.rank[i] + 1, ctx.kpool))));
                    } else {
                        // `upper_bound` of p over pool_end[p0, p1)
                        var lo: usize = p0;
                        var hi: usize = p1;
                        while (lo < hi) {
                            const mid = lo + (hi - lo) / 2;
                            if (!(p < ctx.pool_end[mid])) lo = mid + 1 else hi = mid;
                        }
                        nv = @intCast(lo - p0);
                    }
                    @memset(row[p0 .. p0 + nv], keep);

                    // The finite visible pools take the first min(nv, n_top)
                    // ranked slots.
                    if (ctx.gm) |g| {
                        const nvc = @min(nv, ctx.n_top);
                        const grow = g + i * ctx.n_sel;
                        @memset(grow[0 .. @as(usize, nvc) * ctx.kpool_u], 0.0);
                        @memset(grow[@as(usize, nvc) * ctx.kpool_u .. @as(usize, ctx.n_top) * ctx.kpool_u], -std.math.inf(f32));
                    }
                }
            }
        };
        const fill_ctx = .{
            .n_tokens = @as(usize, n_tokens),
            .ubatch = ubatch,
            .n_pool = @as(usize, n_pool),
            .seq_pool_start = &seq_pool_start,
            .lay = lay,
            .by_order = by_order,
            .rank = rank.items,
            .kpool = @as(i64, kpool),
            .kpool_u = @as(usize, kpool),
            .pool_end = pool_end.items,
            .gm = gm,
            .n_top = n_top,
            .n_sel = @as(usize, n_sel),
        };
        if (pool_mask.type == mod.impl.llama_c.GGML_TYPE_F16) {
            Fill.run(u16, @ptrCast(@alignCast(pool_mask.data)), fill_ctx);
        } else {
            Fill.run(f32, @ptrCast(@alignCast(pool_mask.data)), fill_ctx);
        }

        const tidx: [*]i32 = @ptrCast(@alignCast(tail_idxs.data));
        for (0..n_tokens) |i| {
            const s: usize = @intCast(ubatch.seq_id[i][0]);
            const p = ubatch.pos[i];
            const sq = &lay.seqs[s];

            const n_tail: u32 = if (by_order)
                @intCast(@rem(rank.items[i] + 1, @as(i64, kpool)))
            else
                @bitCast(@rem(p -% sq.pos_min +% 1, @as(i32, @bitCast(kpool))));

            for (0..kpool - 1) |k| {
                var cell: i32 = sentinel;
                var real = false;
                if (k < n_tail and by_order) {
                    const cl = sq.cells.items[@intCast(rank.items[i] - @as(i64, @intCast(k)))].cell;
                    cell = @intCast(cl);
                    real = true;
                } else if (k < n_tail) {
                    const pt = p -% @as(i32, @intCast(k));
                    const it = lowerBoundPosCell(sq.cells.items, .{ .pos = pt, .cell = 0 });
                    if (it != sq.cells.items.len and sq.cells.items[it].pos == pt) {
                        const cl = sq.cells.items[it].cell;
                        cell = @intCast(cl);
                        real = true;
                    }
                }
                tidx[i * (kpool - 1) + k] = cell;

                if (gm) |g| {
                    if (n_sel % kpool != 0) {
                        g[i * n_sel + @as(usize, n_top) * kpool + k] = if (real) 0.0 else -std.math.inf(f32);
                    }
                }
            }
        }
    }

    /// The `memory.Context`, pointing at `base` so the graph's
    /// `cast(HybridContext)` sees the base.
    pub fn contextOf(self: *HybridIdxContext) mod.memory.Context {
        return .{ .ptr = &self.base, .vtable = &ctx_vtable };
    }

    const ctx_vtable: mod.memory.Context.VTable = .{
        .next = struct {
            fn f(p: *anyopaque) bool {
                return cast(p).next();
            }
        }.f,
        .apply = struct {
            fn f(p: *anyopaque) bool {
                return cast(p).apply();
            }
        }.f,
        .getUbatch = struct {
            fn f(p: *anyopaque) *const mod.batch.Ubatch {
                return cast(p).getUbatch();
            }
        }.f,
        .getStatus = struct {
            fn f(p: *anyopaque) mod.memory.Status {
                return cast(p).getStatus();
            }
        }.f,
        .destroy = struct {
            fn f(p: *anyopaque) void {
                cast(p).destroy();
            }
        }.f,
    };

    fn cast(p: *anyopaque) *HybridIdxContext {
        const base: *mod.memory_hybrid.HybridContext = @ptrCast(@alignCast(p));
        return @alignCast(@fieldParentPtr("base", base));
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(MemoryHybridIdx);
    std.testing.refAllDecls(HybridIdxContext);
    std.testing.refAllDecls(KpoolAccess);
}

test "a context's base pointer recovers the extension" {
    const ctx = HybridIdxContext.createStatus(.failed_prepare);
    const mc = ctx.contextOf();
    try std.testing.expect(mc.cast(mod.memory_hybrid.HybridContext) == &ctx.base);
    try std.testing.expect(HybridIdxContext.fromBase(mc.cast(mod.memory_hybrid.HybridContext)) == ctx);
    try std.testing.expectEqual(mod.memory.Status.failed_prepare, mc.getStatus());
    mc.destroy();
}

test "a pool count pads to 64 past one spare pool" {
    try std.testing.expectEqual(@as(u32, 64), kpoolPad(0));
    try std.testing.expectEqual(@as(u32, 64), kpoolPad(63));
    try std.testing.expectEqual(@as(u32, 128), kpoolPad(64));
}

test "a rank is the index of the exact pair, or -1" {
    const cells = [_]mod.kv_cells.PosCell{ .{ .pos = 0, .cell = 3 }, .{ .pos = 1, .cell = 1 }, .{ .pos = 1, .cell = 4 } };
    try std.testing.expectEqual(@as(i64, 2), kpoolRank(&cells, 1, 4));
    try std.testing.expectEqual(@as(i64, -1), kpoolRank(&cells, 1, 2));
}
