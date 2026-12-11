//! The recurrent memory: one state per sequence, for Mamba-, RWKV- and
//! gated-delta-net layers.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-memory-recurrent.h` -- `llama_memory_recurrent`,
//!   its `mem_cell`, and `llama_memory_recurrent_context`
//! - `llama.cpp/src/llama-memory-recurrent.cpp` -- their bodies
//!
//! All at v1.1.1 (`1579b0254`).
//!
//! # A cell's sequences
//!
//! `mem_cell`'s `seq_id` is a `std::set<llama_seq_id>`; every id is below
//! `LLAMA_MAX_SEQ`, so here it is a bitset, whose ascending iteration is the
//! set's order.
//!
//! # What the reference compiles out
//!
//! `find_slot` cross-checks every tail under `#ifndef NDEBUG`, logging what
//! it finds wrong. The reference is built with `NDEBUG`, so the check is
//! not here.

const std = @import("std");
const mod = @import("module.zig");

fn oom() noreturn {
    mod.impl.abort("llama-memory-recurrent.cpp", 0, "out of memory");
}

const SeqSet = std.bit_set.StaticBitSet(mod.cparams.max_seq);

/// Mirrors `llama_memory_recurrent`'s `mem_cell` (llama-memory-recurrent.h:93 @1579b0254).
pub const MemCell = struct {
    pos: i32 = -1,
    /// Where the state is copied from.
    src: i32 = -1,
    /// Like `src`, but only for setting the inputs, so a state copies once.
    src0: i32 = -1,
    tail: i32 = -1,
    /// The largest rollback whose snapshot the last ubatch guarantees: a
    /// ubatch of n <= n_rs_seq + 1 tokens writes snapshots 0..n-1, a longer
    /// one only the final state (`ggml_ssm_scan`).
    rs_max: u32 = 0,
    /// `rs_replay`: the valid tokens in the pending rows.
    rs_pend: u32 = 0,
    /// `rs_replay`: the pending tokens the current ubatch replays.
    rs_rep: u32 = 0,
    seq_id: SeqSet = SeqSet.empty,

    pub fn hasSeqId(self: *const MemCell, id: i32) bool {
        if (id < 0 or id >= mod.cparams.max_seq) return false;
        return self.seq_id.isSet(@intCast(id));
    }
    pub fn isEmpty(self: *const MemCell) bool {
        return self.seq_id.count() == 0;
    }
};

/// Ports `llama_memory_recurrent` (llama-memory-recurrent.h:17 @1579b0254).
pub const MemoryRecurrent = struct {
    /// Where the batch will be placed in the cache.
    head: u32 = 0,
    /// Cells, shared across all sequences.
    size: u32 = 0,
    /// Cells with at least one sequence.
    used: u32 = 0,
    n_rs_seq: u32 = 0,
    rs_idx: std.ArrayList(u32) = .empty,
    /// Deferred commit: keep one state plane plus the inputs of the last
    /// ubatch, and replay the accepted part in the next ubatch.
    rs_replay: bool = false,
    n: u32 = 0,
    rs_z: i32 = -1,

    cells: std.ArrayList(MemCell) = .empty,
    r_l: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    s_l: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    /// A second conv history, PLE's, which must stay replicated across
    /// devices and so cannot share the r row.
    p_l: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    /// `rs_replay`'s pending gated-delta-net inputs: k, v, and the gates
    /// then the betas.
    spk_l: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    spv_l: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    spgb_l: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,

    hparams: *const mod.hparams.Hparams,
    n_seq_max: u32 = 1,
    ctxs_bufs: mod.memory.Bufs,

    /// Ports the constructor of `llama_memory_recurrent`
    /// (llama-memory-recurrent.cpp:20 @1579b0254). An empty memory -- a
    /// filter that kept no layer -- disables rollback snapshots; the C++
    /// does so by assigning its `n_rs_seq` and `rs_replay` parameters,
    /// which shadow the members, so only the size line below shows it and
    /// the members keep the values set from what was asked for.
    ///
    /// Return: the memory, the caller's to `destroy`, or `error.Thrown`.
    pub fn create(
        model: *const mod.model.Model,
        no_alloc: bool,
        type_r: mod.impl.llama_c.enum_ggml_type,
        type_s: mod.impl.llama_c.enum_ggml_type,
        offload: bool,
        mem_size: u32,
        n_seq_max: u32,
        n_rs_seq: u32,
        rs_replay: bool,
        filter: mod.memory.LayerFilter,
        exc: *mod.impl.Exception,
    ) mod.impl.Thrown!*MemoryRecurrent {
        const func = "llama_memory_recurrent";
        const self = std.heap.c_allocator.create(MemoryRecurrent) catch oom();
        self.* = .{ .hparams = &model.hparams, .n_seq_max = n_seq_max, .ctxs_bufs = .{ .no_alloc = no_alloc } };
        errdefer self.destroy();
        const hparams = self.hparams;
        const n_layer: i32 = @intCast(hparams.nLayer());

        self.head = 0;
        self.size = mem_size;
        self.used = 0;
        self.n_rs_seq = n_rs_seq;
        self.rs_replay = rs_replay and n_rs_seq > 0;
        self.rs_idx.appendNTimes(std.heap.c_allocator, 0, n_seq_max) catch oom();
        self.cells.appendNTimes(std.heap.c_allocator, .{}, mem_size) catch oom();

        // One context per buffer type, ordered by the buffer type's name.
        var ctx_map: std.ArrayList(struct { buft: mod.impl.llama_c.ggml_backend_buffer_type_t, ctx: *mod.impl.llama_c.ggml_context }) = .empty;
        var n_moved: usize = 0;
        defer {
            for (ctx_map.items[n_moved..]) |e| mod.impl.llama_c.ggml_free(e.ctx);
            ctx_map.deinit(std.heap.c_allocator);
        }

        self.r_l.appendNTimes(std.heap.c_allocator, null, @intCast(n_layer)) catch oom();
        self.s_l.appendNTimes(std.heap.c_allocator, null, @intCast(n_layer)) catch oom();
        self.p_l.appendNTimes(std.heap.c_allocator, null, @intCast(n_layer)) catch oom();
        self.spk_l.appendNTimes(std.heap.c_allocator, null, @intCast(n_layer)) catch oom();
        self.spv_l.appendNTimes(std.heap.c_allocator, null, @intCast(n_layer)) catch oom();
        self.spgb_l.appendNTimes(std.heap.c_allocator, null, @intCast(n_layer)) catch oom();

        var i: i32 = 0;
        while (i < n_layer) : (i += 1) {
            if (filter.func != null and !filter.call(i)) {
                mod.impl.logDebug("%s: layer %3d: skipped\n", .{ func, i });
                continue;
            }
            var dev_name: [*:0]const u8 = "CPU";
            var buft = mod.impl.llama_c.ggml_backend_cpu_buffer_type();
            if (offload) {
                const dev = model.devLayer(@intCast(i));
                buft = mod.impl.llama_c.ggml_backend_dev_buffer_type(dev);
                dev_name = mod.impl.llama_c.ggml_backend_dev_name(dev);
            }
            mod.impl.logDebug("%s, layer %3d: dev = %s\n", .{ func, i, dev_name });

            const ctx = ctxForBuft(&ctx_map, buft, n_layer, hparams.pleConvState() > 0) orelse
                return exc.throw(.runtime_error, "failed to create ggml context for rs cache", .{});

            // rs_replay: r is the conv history [channels, d_conv - 1 + n_pend], the window then the pending columns,
            // and spk, spv, spgb hold the gdn k, v, gate and beta of up to n_pend pending tokens
            const n_pend: i64 = @as(i64, n_rs_seq) + 1;
            // `ssm_d_conv - 1` is unsigned arithmetic in the C++, widened after
            const n_ch: i64 = @divTrunc(@as(i64, hparams.nEmbdR()), @max(@as(i64, 1), @as(i64, hparams.ssm_d_conv -% 1)));
            const n_embd_r: i64 = if (self.rs_replay) n_ch * (@as(i64, hparams.ssm_d_conv -% 1) + n_pend) else hparams.nEmbdR();

            const n_rows: i64 = @as(u32, mem_size *% (if (self.rs_replay) 1 else 1 +% n_rs_seq));
            const r = mod.impl.llama_c.ggml_new_tensor_2d(ctx, type_r, n_embd_r, n_rows);
            const s = mod.impl.llama_c.ggml_new_tensor_2d(ctx, type_s, hparams.nEmbdS(), n_rows);
            _ = mod.impl.llama_c.ggml_format_name(r, "cache_r_l%d", i);
            _ = mod.impl.llama_c.ggml_format_name(s, "cache_s_l%d", i);
            self.r_l.items[@intCast(i)] = r;
            self.s_l.items[@intCast(i)] = s;

            if (self.rs_replay) {
                // k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend]: separate rows, so that a split by heads
                // is one axis of each (-sm tensor). The gate is a scalar per head (g0 = 1), or per key dim for KDA (g0 = S_v)
                const kda = hparams.n_embd_head_kda != 0;
                const n_k: i64 = if (kda) @as(i64, hparams.n_embd_head_kda) * hparams.nHead(0) else @as(i64, hparams.ssm_d_state) * hparams.ssm_n_group;
                const n_v: i64 = if (kda) n_k else hparams.ssm_d_inner;
                const n_gb: i64 = if (kda) n_k else hparams.ssm_dt_rank;
                const spk = mod.impl.llama_c.ggml_new_tensor_2d(ctx, type_s, n_k * n_pend, mem_size);
                const spv = mod.impl.llama_c.ggml_new_tensor_2d(ctx, type_s, n_v * n_pend, mem_size);
                const spgb = mod.impl.llama_c.ggml_new_tensor_2d(ctx, type_s, n_gb * 2 * n_pend, mem_size);
                _ = mod.impl.llama_c.ggml_format_name(spk, "cache_spk_l%d", i);
                _ = mod.impl.llama_c.ggml_format_name(spv, "cache_spv_l%d", i);
                _ = mod.impl.llama_c.ggml_format_name(spgb, "cache_spgb_l%d", i);
                self.spk_l.items[@intCast(i)] = spk;
                self.spv_l.items[@intCast(i)] = spv;
                self.spgb_l.items[@intCast(i)] = spgb;
            }

            // The PLE history needs its own row: the meta backend must
            // mirror it while the delta-net conv state beside it is split.
            if (hparams.pleConvState() > 0 and hparams.isPle(@intCast(i))) {
                // rs_replay: [channels, window + n_pend], like r
                const n_win_p: i64 = @as(i64, hparams.ple_conv_kernel -% 1) * hparams.ple_ngram_size;
                const n_embd_p: i64 = if (self.rs_replay) @divTrunc(@as(i64, hparams.pleConvState()), n_win_p) * (n_win_p + n_pend) else hparams.pleConvState();

                const p = mod.impl.llama_c.ggml_new_tensor_2d(ctx, type_r, n_embd_p, n_rows);
                _ = mod.impl.llama_c.ggml_format_name(p, "cache_ple_r_l%d", i);
                self.p_l.items[@intCast(i)] = p;
            }
        }

        // Allocate the tensors and clear the buffers, so the padding holds
        // no NaNs.
        for (ctx_map.items) |e| {
            const buf = try self.ctxs_bufs.emplace(e.ctx, e.buft, "rs cache", exc);
            n_moved += 1;
            mod.impl.logInfo("%s: %10s RS buffer size = %8.2f MiB\n", .{ func, mod.impl.llama_c.ggml_backend_buffer_name(buf), @as(f64, @floatFromInt(mod.impl.llama_c.ggml_backend_buffer_get_size(buf))) / 1024.0 / 1024.0 });
        }

        var n_rs_seq_shown = n_rs_seq;
        var rs_replay_shown = rs_replay;
        if (self.isEmpty()) {
            if (n_rs_seq_shown > 0) {
                n_rs_seq_shown = 0;
                rs_replay_shown = false;
                mod.impl.logInfo("%s: disabling rollback snapshots because the memory module is empty\n", .{func});
            }
        }

        {
            const memory_size_r = self.sizeRBytes();
            const memory_size_s = self.sizeSBytes();
            const memory_size_p = self.sizePBytes();
            mod.impl.logInfo("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs %2u rs_seq%s), R (%s): %7.2f MiB, S (%s): %7.2f MiB, P (%s): %7.2f MiB\n", .{
                func,
                @as(f64, @as(f32, @floatFromInt(memory_size_r + memory_size_s + memory_size_p)) / (1024.0 * 1024.0)),
                mem_size,
                n_layer,
                n_seq_max,
                n_rs_seq_shown,
                @as([*:0]const u8, if (rs_replay_shown) " replay" else ""),
                mod.impl.llama_c.ggml_type_name(type_r),
                @as(f64, @as(f32, @floatFromInt(memory_size_r)) / (1024.0 * 1024.0)),
                mod.impl.llama_c.ggml_type_name(type_s),
                @as(f64, @as(f32, @floatFromInt(memory_size_s)) / (1024.0 * 1024.0)),
                mod.impl.llama_c.ggml_type_name(type_r),
                @as(f64, @as(f32, @floatFromInt(memory_size_p)) / (1024.0 * 1024.0)),
            });
        }
        return self;
    }

    /// `ctx_for_buft`: r and s per layer, the three pending rows of
    /// `rs_replay`, plus the separate PLE conv row where the model has one.
    fn ctxForBuft(map: anytype, buft: mod.impl.llama_c.ggml_backend_buffer_type_t, n_layer: i32, has_ple: bool) ?*mod.impl.llama_c.ggml_context {
        const name = std.mem.span(mod.impl.llama_c.ggml_backend_buft_name(buft));
        var pos: usize = 0;
        while (pos < map.items.len) : (pos += 1) {
            const order = std.mem.order(u8, std.mem.span(mod.impl.llama_c.ggml_backend_buft_name(map.items[pos].buft)), name);
            if (order == .eq) return map.items[pos].ctx;
            if (order == .gt) break;
        }
        const n_per_layer: usize = if (has_ple) 6 else 5;
        const ctx = mod.impl.llama_c.ggml_init(.{ .mem_size = n_per_layer * @as(usize, @intCast(n_layer)) * mod.impl.llama_c.ggml_tensor_overhead(), .mem_buffer = null, .no_alloc = true }) orelse return null;
        map.insert(std.heap.c_allocator, pos, .{ .buft = buft, .ctx = ctx }) catch oom();
        return ctx;
    }

    /// Return: nothing.
    pub fn destroy(self: *MemoryRecurrent) void {
        self.ctxs_bufs.deinit();
        self.rs_idx.deinit(std.heap.c_allocator);
        self.cells.deinit(std.heap.c_allocator);
        self.r_l.deinit(std.heap.c_allocator);
        self.s_l.deinit(std.heap.c_allocator);
        self.p_l.deinit(std.heap.c_allocator);
        self.spk_l.deinit(std.heap.c_allocator);
        self.spv_l.deinit(std.heap.c_allocator);
        self.spgb_l.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `llama_memory_recurrent`'s `clear` (llama-memory-recurrent.cpp:179 @1579b0254).
    pub fn clear(self: *MemoryRecurrent, data: bool) void {
        for (self.cells.items[0..self.size]) |*cell| {
            cell.pos = -1;
            cell.seq_id = SeqSet.empty;
            cell.src = -1;
            cell.tail = -1;
            cell.rs_max = 0;
            cell.rs_pend = 0;
            cell.rs_rep = 0;
        }
        self.head = 0;
        self.used = 0;
        if (data) {
            for (self.ctxs_bufs.bufs.items) |e| mod.impl.llama_c.ggml_backend_buffer_clear(e.buf, 0);
        }
        @memset(self.rs_idx.items, 0);
    }

    /// Ports `llama_memory_recurrent`'s `seq_rm` (llama-memory-recurrent.cpp:202 @1579b0254).
    pub fn seqRm(self: *MemoryRecurrent, seq_id: i32, p0_: i32, p1_: i32) bool {
        var new_head = self.size;
        const p0 = if (p0_ < 0) 0 else p0_;
        const p1 = if (p1_ < 0) std.math.maxInt(i32) else p1_;

        if (@as(u32, @bitCast(seq_id)) >= self.n_seq_max) {
            mod.impl.logError("%s: invalid seq_id (%d) - larger than n_seq_max (%d)\n", .{ "seq_rm", seq_id, self.n_seq_max });
            return false;
        }

        const rm_all = p0 == 0 and p1 == std.math.maxInt(i32);
        if (rm_all) self.setRsIdx(seq_id, 0);

        // A Mamba or RWKV state cannot be partly erased at the end: the
        // states of earlier tokens are not kept.
        if (seq_id >= @as(i64, self.size)) return false;
        if (0 <= seq_id) {
            const tail_id = &self.cells.items[@intCast(seq_id)].tail;
            if (tail_id.* >= 0) {
                const cell = &self.cells.items[@intCast(tail_id.*)];
                // A partial rollback through a snapshot, bounded by the
                // snapshots of the last ubatch.
                if (0 < p0 and p0 <= cell.pos and p1 > cell.pos) {
                    // A cell shared by several sequences cannot move back
                    // for only one of them.
                    if (cell.seq_id.count() > 1) {
                        return false;
                    }
                    // The filter kept no layer (an MTP draft context, say),
                    // so only the position moves back.
                    if (self.isEmpty()) {
                        cell.pos = p0 - 1;
                        return true;
                    }
                    const rollback = cell.pos - (p0 - 1);
                    // A pending rollback is single-use.
                    const pending = self.rs_idx.items[@intCast(seq_id)] != 0;
                    if (!pending and rollback >= 1 and rollback <= @as(i32, @bitCast(cell.rs_max))) {
                        if (self.rs_replay) {
                            // The next ubatch replays only the kept pending tokens.
                            cell.rs_pend -%= @bitCast(rollback);
                            cell.rs_max = 0;
                        } else {
                            self.setRsIdx(seq_id, @intCast(rollback));
                        }
                        cell.pos = p0 - 1;
                        return true;
                    }
                    return false;
                }
                // Invalidate the tails about to be cleared.
                if (p0 <= cell.pos and cell.pos < p1) tail_id.* = -1;
            }
        } else {
            // A negative seq_id: the range covers everything or nothing.
            if (p0 != p1 and (p0 != 0 or p1 != std.math.maxInt(i32))) return false;
        }

        for (self.cells.items[0..self.size], 0..) |*cell, i| {
            if (cell.pos >= p0 and cell.pos < p1) {
                if (seq_id < 0) {
                    cell.seq_id = SeqSet.empty;
                } else if (cell.hasSeqId(seq_id)) {
                    cell.seq_id.unset(@intCast(seq_id));
                } else {
                    continue;
                }
                if (cell.isEmpty()) {
                    // Keep count of the used cells.
                    if (cell.pos >= 0) self.used -%= 1;
                    cell.pos = -1;
                    cell.src = -1;
                    if (new_head == self.size) new_head = @intCast(i);
                }
            }
        }
        // A freed slot is where the next search starts.
        if (new_head != self.size and new_head < self.head) self.head = new_head;
        return true;
    }

    /// Ports `llama_memory_recurrent`'s `seq_cp` (llama-memory-recurrent.cpp:305 @1579b0254).
    pub fn seqCp(self: *MemoryRecurrent, seq_id_src: i32, seq_id_dst: i32, p0: i32, p1: i32) void {
        _ = p0;
        _ = p1;
        if (seq_id_src == seq_id_dst) return;
        if (@as(u32, @bitCast(seq_id_dst)) < self.size and @as(u32, @bitCast(seq_id_src)) < self.size) {
            const tail_src = &self.cells.items[@intCast(seq_id_src)];
            const tail_dst = &self.cells.items[@intCast(seq_id_dst)];
            if (tail_dst.tail >= 0) {
                // Clear the destination sequence.
                const cell_dst = &self.cells.items[@intCast(tail_dst.tail)];
                cell_dst.seq_id.unset(@intCast(seq_id_dst));
                tail_dst.tail = -1;
                if (cell_dst.isEmpty()) {
                    cell_dst.pos = -1;
                    cell_dst.src = -1;
                    self.used -%= 1;
                }
            }
            if (tail_src.tail >= 0) {
                const cell_src = &self.cells.items[@intCast(tail_src.tail)];
                cell_src.seq_id.set(@intCast(seq_id_dst));
                tail_dst.tail = tail_src.tail;
            }
        }
    }

    /// Ports `llama_memory_recurrent`'s `seq_keep` (llama-memory-recurrent.cpp:342 @1579b0254).
    pub fn seqKeep(self: *MemoryRecurrent, seq_id: i32) void {
        var new_head = self.size;
        for (self.cells.items[0..self.size], 0..) |*cell, i| {
            if (@as(i32, @intCast(i)) != seq_id) cell.tail = -1;
            if (!cell.hasSeqId(seq_id)) {
                if (cell.pos >= 0) self.used -%= 1;
                cell.pos = -1;
                cell.src = -1;
                cell.seq_id = SeqSet.empty;
                if (new_head == self.size) new_head = @intCast(i);
            } else {
                cell.seq_id = SeqSet.empty;
                cell.seq_id.set(@intCast(seq_id));
            }
        }
        if (new_head != self.size and new_head < self.head) self.head = new_head;
    }

    /// Ports `llama_memory_recurrent`'s `seq_add` (llama-memory-recurrent.cpp:374
    /// @1579b0254): only the position moves.
    pub fn seqAdd(self: *MemoryRecurrent, seq_id: i32, p0_: i32, p1_: i32, shift: i32) void {
        if (shift == 0) return;
        const p0 = if (p0_ < 0) 0 else p0_;
        const p1 = if (p1_ < 0) std.math.maxInt(i32) else p1_;
        if (p0 == p1) return;
        if (0 <= seq_id and seq_id < @as(i64, self.size)) {
            const tail_id = self.cells.items[@intCast(seq_id)].tail;
            if (tail_id >= 0) {
                const cell = &self.cells.items[@intCast(tail_id)];
                if (cell.hasSeqId(seq_id) and p0 <= cell.pos and cell.pos < p1) cell.pos +%= shift;
            }
        }
    }

    /// Ports `llama_memory_recurrent`'s `seq_div` (llama-memory-recurrent.cpp:404 @1579b0254).
    pub fn seqDiv(self: *MemoryRecurrent, seq_id: i32, p0_: i32, p1_: i32, d: c_int) void {
        if (d == 1) return;
        const p0 = if (p0_ < 0) 0 else p0_;
        const p1 = if (p1_ < 0) std.math.maxInt(i32) else p1_;
        if (p0 == p1) return;
        if (0 <= seq_id and seq_id < @as(i64, self.size)) {
            const tail_id = self.cells.items[@intCast(seq_id)].tail;
            if (tail_id >= 0) {
                const cell = &self.cells.items[@intCast(tail_id)];
                if (cell.hasSeqId(seq_id) and p0 <= cell.pos and cell.pos < p1) cell.pos = @divTrunc(cell.pos, d);
            }
        }
    }

    /// Ports `llama_memory_recurrent`'s `seq_pos_min` (llama-memory-recurrent.cpp:434 @1579b0254).
    pub fn seqPosMin(self: *const MemoryRecurrent, seq_id: i32) i32 {
        var result: i32 = std.math.maxInt(i32);
        for (self.cells.items[0..self.size]) |*cell| {
            if (cell.hasSeqId(seq_id)) result = @min(result, cell.pos);
        }
        if (result == std.math.maxInt(i32)) result = -1;
        return result;
    }

    /// Ports `llama_memory_recurrent`'s `seq_pos_max` (llama-memory-recurrent.cpp:450 @1579b0254).
    pub fn seqPosMax(self: *const MemoryRecurrent, seq_id: i32) i32 {
        var result: i32 = -1;
        for (self.cells.items[0..self.size]) |*cell| {
            if (cell.hasSeqId(seq_id)) result = @max(result, cell.pos);
        }
        return result;
    }

    /// Ports `llama_memory_recurrent`'s `set_rs_idx` (llama-memory-recurrent.cpp:462 @1579b0254).
    pub fn setRsIdx(self: *MemoryRecurrent, seq_id: i32, idx: u32) void {
        if (seq_id < 0) {
            @memset(self.rs_idx.items, 0);
            return;
        }
        std.debug.assert(self.n_seq_max == self.rs_idx.items.len);
        mod.impl.assert(@as(u32, @bitCast(seq_id)) < self.n_seq_max, "llama-memory-recurrent.cpp", 470, "(uint32_t) seq_id < n_seq_max");
        mod.impl.assert(idx <= self.n_rs_seq, "llama-memory-recurrent.cpp", 471, "idx <= n_rs_seq");
        self.rs_idx.items[@intCast(seq_id)] = idx;
    }

    /// Ports `llama_memory_recurrent`'s `memory_breakdown` (llama-memory-recurrent.cpp:476 @1579b0254).
    pub fn memoryBreakdown(self: *const MemoryRecurrent, out: *std.ArrayList(mod.memory.BuftSize)) void {
        self.ctxs_bufs.memoryBreakdown(out);
    }

    /// Ports `llama_memory_recurrent`'s `init_batch` (llama-memory-recurrent.cpp:480 @1579b0254).
    pub fn initBatch(self: *MemoryRecurrent, balloc: *mod.batch.BatchAllocr, n_ubatch: u32, embd_all: bool) *RecurrentContext {
        blk: {
            balloc.splitReset();
            var ubatches: std.ArrayList(mod.batch.Ubatch) = .empty;
            while (true) {
                // All outputs: split by sequence. Otherwise a sequential
                // equal split, keeping each sequence's last 1 + n_rs_seq
                // tokens together so the rollback snapshots stay valid.
                const ub = if (embd_all)
                    balloc.splitSeq(n_ubatch)
                else
                    balloc.splitEqual(n_ubatch, true, if (self.n_rs_seq > 0) self.n_rs_seq + 1 else 0);
                if (ub.n_tokens == 0) break;
                ubatches.append(std.heap.c_allocator, ub) catch oom();
            }
            if (balloc.getNUsed() < balloc.getNTokens() or !self.prepare(ubatches.items)) {
                for (ubatches.items) |*u| u.release();
                ubatches.deinit(std.heap.c_allocator);
                break :blk;
            }
            return RecurrentContext.createBatch(self, ubatches);
        }
        return RecurrentContext.createStatus(.failed_prepare);
    }

    /// Ports `llama_memory_recurrent`'s `init_full` (llama-memory-recurrent.cpp:522 @1579b0254).
    pub fn initFull(self: *MemoryRecurrent) *RecurrentContext {
        return RecurrentContext.createFull(self);
    }

    /// Ports `llama_memory_recurrent`'s `init_update` (llama-memory-recurrent.cpp:526
    /// @1579b0254): a recurrent memory never updates.
    pub fn initUpdate(self: *MemoryRecurrent, lctx: *anyopaque, optimize: bool) *RecurrentContext {
        _ = self;
        _ = lctx;
        _ = optimize;
        return RecurrentContext.createStatus(.no_update);
    }

    /// Ports `llama_memory_recurrent`'s `prepare` (llama-memory-recurrent.cpp:533
    /// @1579b0254): try every ubatch on a copy of the state, then restore it.
    pub fn prepare(self: *MemoryRecurrent, ubatches: []const mod.batch.Ubatch) bool {
        const org_cells = std.heap.c_allocator.dupe(MemCell, self.cells.items) catch oom();
        defer std.heap.c_allocator.free(org_cells);
        const org_used = self.used;
        const org_head = self.head;
        var success = true;
        for (ubatches) |*ub| {
            if (!self.findSlot(ub)) {
                success = false;
                break;
            }
        }
        @memcpy(self.cells.items, org_cells);
        self.used = org_used;
        self.head = org_head;
        return success;
    }

    /// Ports `llama_memory_recurrent`'s `find_slot` (llama-memory-recurrent.cpp:557
    /// @1579b0254): every sequence gets a cell of its own, contiguous for
    /// the ubatch, and each cell records where its state comes from.
    pub fn findSlot(self: *MemoryRecurrent, ubatch: *const mod.batch.Ubatch) bool {
        const n_seq_tokens = ubatch.n_seq_tokens;
        const n_seqs = ubatch.n_seqs;
        const size = self.size;
        const cells = self.cells.items;

        // With enough unused cells before the head, search from the start.
        if (self.head > self.used + 2 * n_seqs) self.head = 0;

        // Each cell stores a whole sequence's state; a slot is always
        // contiguous, and only equal-length sequences can share a ubatch.
        mod.impl.assert(ubatch.equalSeqs(), "llama-memory-recurrent.cpp", 572, "ubatch.equal_seqs()");

        var min: i32 = @as(i32, @intCast(size)) - 1;
        var max: i32 = 0;

        // Everything fits if every seq_id is below the size.
        for (0..n_seqs) |s| {
            const i = s * n_seq_tokens;
            const n_seq_id: u32 = @intCast(ubatch.n_seq_id[i]);
            for (0..n_seq_id) |j| {
                const seq_id = ubatch.seq_id[i][j];
                if (seq_id < 0 or @as(u32, @bitCast(seq_id)) >= size) {
                    mod.impl.logError("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", .{ "find_slot", seq_id, self.n_seq_max });
                    return false;
                }
                if (j > 0) {
                    const seq = &cells[@intCast(seq_id)];
                    if (seq.tail >= 0) {
                        // Clear cells of sequences that become shared.
                        const cell = &cells[@intCast(seq.tail)];
                        cell.seq_id.unset(@intCast(seq_id));
                        seq.tail = -1;
                        if (cell.isEmpty()) {
                            cell.pos = -1;
                            cell.src = -1;
                            self.used -%= 1;
                        }
                    }
                }
            }
        }

        // The next empty cell.
        var next_empty_cell: u32 = self.head;
        for (0..size) |_| {
            if (next_empty_cell >= size) next_empty_cell -= size;
            if (cells[next_empty_cell].isEmpty()) break;
            next_empty_cell += 1;
        }

        // The usable cell range.
        for (0..n_seqs) |s| {
            const i = s * n_seq_tokens;
            const seq_id = ubatch.seq_id[i][0];
            const seq_meta = &cells[@intCast(seq_id)];
            var has_cell = false;
            if (seq_meta.tail >= 0) {
                const cell = &cells[@intCast(seq_meta.tail)];
                mod.impl.assert(cell.hasSeqId(seq_id), "llama-memory-recurrent.cpp", 648, "cell.has_seq_id(seq_id)");
                // Does this sequence own the cell?
                if (cell.seq_id.count() == 1) has_cell = true;
            }
            if (!has_cell) {
                const empty_cell = &cells[next_empty_cell];
                mod.impl.assert(empty_cell.isEmpty(), "llama-memory-recurrent.cpp", 654, "empty_cell.is_empty()");
                // Copy the old tail into the empty cell.
                if (seq_meta.tail >= 0) {
                    const orig_cell = &cells[@intCast(seq_meta.tail)];
                    empty_cell.pos = orig_cell.pos;
                    empty_cell.src = orig_cell.src;
                    empty_cell.rs_pend = orig_cell.rs_pend;
                    orig_cell.seq_id.unset(@intCast(seq_id));
                    empty_cell.seq_id.set(@intCast(seq_id)); // overwritten below
                    mod.impl.assert(!orig_cell.isEmpty(), "llama-memory-recurrent.cpp", 663, "!orig_cell.is_empty()");
                }
                seq_meta.tail = @intCast(next_empty_cell);
                // The next empty cell.
                if (s + 1 < n_seqs) {
                    for (0..size) |_| {
                        next_empty_cell += 1;
                        if (next_empty_cell >= size) next_empty_cell -= size;
                        if (cells[next_empty_cell].isEmpty()) break;
                    }
                }
            }
            if (min > seq_meta.tail) min = seq_meta.tail;
            if (max < seq_meta.tail) max = seq_meta.tail;
        }

        // Gather and reorder.
        for (0..n_seqs) |s| {
            const i = s * n_seq_tokens;
            const dst_id: i32 = @as(i32, @intCast(s)) + min;
            const src_id = cells[@intCast(ubatch.seq_id[i][0])].tail;
            if (dst_id != src_id) {
                const dst_cell = &cells[@intCast(dst_id)];
                const src_cell = &cells[@intCast(src_id)];
                std.mem.swap(i32, &dst_cell.pos, &src_cell.pos);
                std.mem.swap(i32, &dst_cell.src, &src_cell.src);
                std.mem.swap(u32, &dst_cell.rs_max, &src_cell.rs_max);
                std.mem.swap(u32, &dst_cell.rs_pend, &src_cell.rs_pend);
                std.mem.swap(SeqSet, &dst_cell.seq_id, &src_cell.seq_id);
                // The cell moved out only gets its final state copied, its
                // rollback snapshots stay behind.
                if (!self.rs_replay) {
                    src_cell.rs_max = 0;
                }
                // Swap the tails.
                for (cells[0..size]) |*cl| {
                    if (cl.tail == src_id) {
                        cl.tail = dst_id;
                    } else if (cl.tail == dst_id) {
                        cl.tail = src_id;
                    }
                }
            }
        }

        // Update the used sequences' positions.
        for (0..n_seqs) |s| {
            const i = s * n_seq_tokens;
            const last_pos = ubatch.pos[i + n_seq_tokens - 1];
            const cell_id: i32 = @as(i32, @intCast(s)) + min;
            const cell = &cells[@intCast(cell_id)];
            if (ubatch.n_pos == 1 and cell.pos >= 0 and last_pos != cell.pos + @as(i32, @intCast(n_seq_tokens))) {
                // A position that backtracks or skips cannot clear the
                // state mid-batch.
                mod.impl.logWarn("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n", .{ "find_slot", last_pos, cell.pos, ubatch.seq_id[i][0], n_seq_tokens });
            }
            cell.pos = last_pos;
            cell.rs_max = if (n_seq_tokens <= self.n_rs_seq +% 1) n_seq_tokens -% 1 else 0;
            if (self.rs_replay) {
                // Replay what the last ubatch left pending, then keep this
                // ubatch pending if it can be rolled back.
                cell.rs_rep = if (cell.src >= 0) cell.rs_pend else 0;
                cell.rs_pend = if (cell.rs_max > 0) n_seq_tokens else 0;
            }
            cell.seq_id = SeqSet.empty;
            for (0..@intCast(ubatch.n_seq_id[i])) |j| {
                const seq_id = ubatch.seq_id[i][j];
                cell.seq_id.set(@intCast(seq_id));
                cells[@intCast(seq_id)].tail = cell_id;
            }
        }

        // The first cell no source refers to, used as the zeroed state.
        {
            const refcounts = std.heap.c_allocator.alloc(i32, size) catch oom();
            defer std.heap.c_allocator.free(refcounts);
            @memset(refcounts, 0);
            for (cells[0..size]) |*cl| {
                if (cl.src >= 0) refcounts[@intCast(cl.src)] += 1;
            }
            self.rs_z = -1;
            var i: i32 = min;
            while (i <= max) : (i += 1) {
                if (refcounts[@intCast(i)] == 0) {
                    self.rs_z = i;
                    break;
                }
            }
            i = min;
            while (i <= max) : (i += 1) {
                const cl = &cells[@intCast(i)];
                if (cl.src < 0) {
                    mod.impl.assert(self.rs_z >= 0, "llama-memory-recurrent.cpp", 760, "rs_z >= 0");
                    cl.src0 = self.rs_z;
                } else {
                    // Stage the sources, so seq_* still behave and the
                    // inputs can still read them.
                    cl.src0 = cl.src;
                }
                // Avoid moving or clearing twice.
                cl.src = i;
            }
        }

        // The used range is head to head + n.
        self.head = @intCast(min);
        self.n = @intCast(max - min + 1);
        var used: u32 = 0;
        for (cells) |*cl| {
            if (!cl.isEmpty()) used += 1;
        }
        self.used = used;

        // A sanity check.
        return self.n >= n_seqs;
    }

    /// Ports `llama_memory_recurrent`'s `get_can_shift` (llama-memory-recurrent.cpp:781
    /// @1579b0254): shifting a position is trivial here.
    pub fn getCanShift(_: *const MemoryRecurrent) bool {
        return true;
    }

    /// Ports `llama_memory_recurrent`'s `is_empty` (llama-memory-recurrent.cpp:786
    /// @1579b0254): no layers, which a layer filter can leave.
    fn isEmpty(self: *const MemoryRecurrent) bool {
        return self.ctxs_bufs.bufs.items.len == 0;
    }

    /// Ports `llama_memory_recurrent`'s `total_size` (llama-memory-recurrent.cpp:792 @1579b0254).
    pub fn totalSize(self: *const MemoryRecurrent) usize {
        var size: usize = 0;
        for (self.ctxs_bufs.bufs.items) |e| size += mod.impl.llama_c.ggml_backend_buffer_get_size(e.buf);
        return size;
    }

    /// Ports `llama_memory_recurrent`'s `size_r_bytes` (llama-memory-recurrent.cpp:801 @1579b0254).
    fn sizeRBytes(self: *const MemoryRecurrent) usize {
        var size: usize = 0;
        for (self.r_l.items) |r| if (r) |t| {
            size += mod.impl.llama_c.ggml_nbytes(t);
        };
        return size;
    }

    /// Ports `llama_memory_recurrent`'s `size_s_bytes` (llama-memory-recurrent.cpp:814
    /// @1579b0254): the S rows, and `rs_replay`'s pending rows with them.
    fn sizeSBytes(self: *const MemoryRecurrent) usize {
        var size: usize = 0;
        for (self.s_l.items) |s| if (s) |t| {
            size += mod.impl.llama_c.ggml_nbytes(t);
        };
        for ([_][]const ?*mod.impl.llama_c.ggml_tensor{ self.spk_l.items, self.spv_l.items, self.spgb_l.items }) |sp| {
            for (sp) |s| if (s) |t| {
                size += mod.impl.llama_c.ggml_nbytes(t);
            };
        }
        return size;
    }

    /// Ports `llama_memory_recurrent`'s `size_p_bytes` (llama-memory-recurrent.cpp:834 @1579b0254).
    fn sizePBytes(self: *const MemoryRecurrent) usize {
        var size: usize = 0;
        for (self.p_l.items) |p| if (p) |t| {
            size += mod.impl.llama_c.ggml_nbytes(t);
        };
        return size;
    }

    /// Ports `llama_memory_recurrent`'s `state_write` (llama-memory-recurrent.cpp:846 @1579b0254).
    pub fn stateWrite(self: *const MemoryRecurrent, w: mod.io.Writer, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        var cell_ranges: std.ArrayList([2]u32) = .empty;
        defer cell_ranges.deinit(std.heap.c_allocator);
        // The logical source row ranges.
        var cell_ranges_data: std.ArrayList([2]u32) = .empty;
        defer cell_ranges_data.deinit(std.heap.c_allocator);
        var cell_count: u32 = 0;
        const size = self.size;

        // The ranges of cells holding the sequence, or any when -1.
        var cell_range_begin: u32 = size;
        for (self.cells.items[0..size], 0..) |*cell, i_| {
            const i: u32 = @intCast(i_);
            if ((seq_id == -1 and !cell.isEmpty()) or cell.hasSeqId(seq_id)) {
                cell_count += 1;
                var rs_idx_cur: u32 = 0;
                if (self.n_rs_seq != 0) {
                    if (seq_id != -1) {
                        mod.impl.assert(seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.rs_idx.items.len, "llama-memory-recurrent.cpp", 865, "seq_id >= 0 && (size_t) seq_id < rs_idx.size()");
                        rs_idx_cur = self.rs_idx.items[@intCast(seq_id)];
                    } else {
                        var has_rs_idx = false;
                        var it = cell.seq_id.iterator(.{});
                        while (it.next()) |cell_seq_id| {
                            mod.impl.assert(cell_seq_id < self.rs_idx.items.len, "llama-memory-recurrent.cpp", 870, "cell_seq_id >= 0 && (size_t) cell_seq_id < rs_idx.size()");
                            const seq_rs_idx = self.rs_idx.items[cell_seq_id];
                            if (!has_rs_idx) {
                                rs_idx_cur = seq_rs_idx;
                                has_rs_idx = true;
                            } else if (rs_idx_cur != seq_rs_idx) {
                                mod.impl.abort("llama-memory-recurrent.cpp", 877, "cannot write shared recurrent state with different rollback indices");
                            }
                        }
                    }
                }

                const cell_id: u32 = rs_idx_cur *% size +% @as(u32, @bitCast(if (cell.src >= 0) cell.src else @as(i32, @intCast(i))));
                const n_data = cell_ranges_data.items.len;
                if (n_data == 0 or cell_ranges_data.items[n_data - 1][1] != cell_id) {
                    cell_ranges_data.append(std.heap.c_allocator, .{ cell_id, cell_id + 1 }) catch oom();
                } else {
                    cell_ranges_data.items[n_data - 1][1] += 1;
                }
                if (cell_range_begin == size) cell_range_begin = i;
            } else if (cell_range_begin != size) {
                cell_ranges.append(std.heap.c_allocator, .{ cell_range_begin, i }) catch oom();
                cell_range_begin = size;
            }
        }
        if (cell_range_begin != size) cell_ranges.append(std.heap.c_allocator, .{ cell_range_begin, size }) catch oom();

        if (flags & mod.impl.llama_c.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE != 0 and cell_ranges.items.len > 1) {
            mod.impl.abort("llama-memory-recurrent.cpp", 905, "cannot save/load multiple ranges of cells to/from device memory\n");
        }

        var check: u32 = 0;
        for (cell_ranges.items) |r| check += r[1] - r[0];
        mod.impl.assert(cell_count == check, "llama-memory-recurrent.cpp", 913, "cell_count == cell_count_check");
        check = 0;
        for (cell_ranges_data.items) |r| check += r[1] - r[0];
        mod.impl.assert(cell_count == check, "llama-memory-recurrent.cpp", 919, "cell_count == cell_count_check");

        try w.writeValue(cell_count, exc);
        try self.stateWriteMeta(w, cell_ranges.items, seq_id, exc);
        try self.stateWriteData(w, cell_ranges_data.items, exc);
    }

    /// Ports `llama_memory_recurrent`'s `state_read` (llama-memory-recurrent.cpp:927
    /// @1579b0254). A failed restore zeroes the rows it may have written,
    /// from the head `stateReadMeta` left, valid only when that succeeded.
    pub fn stateRead(self: *MemoryRecurrent, r: mod.io.Reader, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        _ = flags;
        const cell_count = try r.readValue(u32, exc);
        const meta_read = try self.stateReadMeta(r, cell_count, seq_id, exc);
        const cell_head = self.head;
        var res = meta_read;
        if (res) {
            // The C++ catches any exception from reading the data.
            var inner: mod.impl.Exception = .{};
            res = self.stateReadData(r, cell_count, &inner) catch false;
        }
        if (!res) {
            self.stateClear(seq_id, cell_head, if (meta_read) cell_count else 0);
            return exc.throw(.runtime_error, "failed to restore kv cache", .{});
        }
        if (self.n_rs_seq != 0) self.setRsIdx(seq_id, 0);
    }

    /// Ports `llama_memory_recurrent`'s `state_clear` (llama-memory-recurrent.cpp:1367
    /// @1579b0254): forget the sequence and zero the r, s and p rows a failed
    /// restore of `cell_count` cells from `cell_head` wrote, mirroring
    /// `stateReadData`'s writes. The transposed s layout needs nothing:
    /// `stateReadData` refuses it before any write.
    fn stateClear(self: *MemoryRecurrent, seq_id: i32, cell_head: u32, cell_count: u32) void {
        // the C++'s TODO: `seq_id < 0` and `seq_id == -1` are handled
        // inconsistently [TAG_LLAMA_SEQ_ID_NEG]
        if (seq_id == -1) {
            self.clear(true);
            return;
        }

        _ = self.seqRm(seq_id, -1, -1);

        if (cell_count == 0) return;

        const n_layer = self.hparams.nLayer();
        for (0..n_layer) |il| {
            if (self.r_l.items[il]) |t| {
                const row = t.nb[1];
                mod.impl.llama_c.ggml_backend_tensor_memset(t, 0, cell_head * row, cell_count * row);
            }
            if (self.s_l.items[il]) |t| {
                const row = mod.impl.llama_c.ggml_row_size(t.type, self.hparams.nEmbdS());
                mod.impl.llama_c.ggml_backend_tensor_memset(t, 0, cell_head * row, cell_count * row);
            }
            if (self.p_l.items[il]) |t| {
                const row = t.nb[1];
                mod.impl.llama_c.ggml_backend_tensor_memset(t, 0, cell_head * row, cell_count * row);
            }
        }
    }

    /// Ports `llama_memory_recurrent`'s `state_write_meta` (llama-memory-recurrent.cpp:958 @1579b0254).
    fn stateWriteMeta(self: *const MemoryRecurrent, w: mod.io.Writer, cell_ranges: []const [2]u32, seq_id: i32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        for (cell_ranges) |range| {
            var i = range[0];
            while (i < range[1]) : (i += 1) {
                const cell = &self.cells.items[i];
                const n_seq_id: u32 = if (seq_id == -1) @intCast(cell.seq_id.count()) else 0;
                try w.writeValue(cell.pos, exc);
                try w.writeValue(n_seq_id, exc);
                if (n_seq_id != 0) {
                    var it = cell.seq_id.iterator(.{});
                    while (it.next()) |sid| try w.writeValue(@as(i32, @intCast(sid)), exc);
                }
                if (self.rs_replay) try w.writeValue(cell.rs_pend, exc);
            }
        }
    }

    /// Ports `llama_memory_recurrent`'s `state_write_data` (llama-memory-recurrent.cpp:981
    /// @1579b0254). The S tensor is never transposed, so that arm of the
    /// C++ is unreachable and not here. A layer's PLE conv history, a
    /// second recurrent row, travels right after its R rows; `rs_replay`'s
    /// pending rows come last.
    fn stateWriteData(self: *const MemoryRecurrent, w: mod.io.Writer, cell_ranges: []const [2]u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const s_trans: u32 = 0;
        const n_layer: u32 = self.hparams.nLayer();
        try w.writeValue(s_trans, exc);
        try w.writeValue(n_layer, exc);

        // All the R tensors first, a row per cell.
        for (self.r_l.items[0..n_layer], self.p_l.items[0..n_layer]) |rl, pl| {
            const r = rl orelse continue;
            const r_type_i: i32 = @intCast(r.type);
            try w.writeValue(r_type_i, exc);
            const r_size_row: u64 = r.nb[1];
            try w.writeValue(r_size_row, exc);
            for (cell_ranges) |range| {
                const range_size: usize = range[1] - range[0];
                try w.writeTensor(r, range[0] * r_size_row, range_size * r_size_row, exc);
            }

            if (pl) |p| {
                const p_size_row: u64 = p.nb[1];
                try w.writeValue(p_size_row, exc);
                for (cell_ranges) |range| {
                    const range_size: usize = range[1] - range[0];
                    try w.writeTensor(p, range[0] * p_size_row, range_size * p_size_row, exc);
                }
            }
        }
        for (self.s_l.items[0..n_layer]) |sl| {
            const s = sl orelse continue;
            const s_type_i: i32 = @intCast(s.type);
            try w.writeValue(s_type_i, exc);
            const s_size_row: u64 = mod.impl.llama_c.ggml_row_size(s.type, self.hparams.nEmbdS());
            try w.writeValue(s_size_row, exc);
            for (cell_ranges) |range| {
                const range_size: usize = range[1] - range[0];
                try w.writeTensor(s, range[0] * s_size_row, range_size * s_size_row, exc);
            }
        }

        // rs_replay pending inputs travel with their cells
        if (self.rs_replay) {
            for (0..n_layer) |il| {
                for ([_]?*mod.impl.llama_c.ggml_tensor{ self.spk_l.items[il], self.spv_l.items[il], self.spgb_l.items[il] }) |tn| {
                    const t = tn orelse continue;
                    const size_row: u64 = t.nb[1];
                    try w.writeValue(size_row, exc);
                    for (cell_ranges) |range| {
                        try w.writeTensor(t, range[0] * size_row, (range[1] - range[0]) * size_row, exc);
                    }
                }
            }
        }
    }

    /// Ports `llama_memory_recurrent`'s `state_read_meta` (llama-memory-recurrent.cpp:1092 @1579b0254).
    fn stateReadMeta(self: *MemoryRecurrent, r: mod.io.Reader, cell_count: u32, dest_seq_id_: i32, exc: *mod.impl.Exception) mod.impl.Thrown!bool {
        const func = "state_read_meta";
        var dest_seq_id = dest_seq_id_;
        if (dest_seq_id != -1) {
            // A single sequence.
            if (cell_count > self.size) {
                mod.impl.logError("%s: not enough cells in kv cache\n", .{func});
                return false;
            }

            _ = self.seqRm(dest_seq_id, -1, -1);
            if (cell_count == 0) return true;

            var balloc = mod.batch.BatchAllocr.init(self.hparams.nPosPerEmbd(), false);
            defer balloc.deinit();
            var ubatch = balloc.ubatchReserve(cell_count, 1);
            defer ubatch.release();

            const rs_pend = std.heap.c_allocator.alloc(u32, cell_count) catch oom();
            defer std.heap.c_allocator.free(rs_pend);
            @memset(rs_pend, 0);

            for (0..cell_count) |i| {
                const pos = try r.readValue(i32, exc);
                const n_seq_id = try r.readValue(u32, exc);
                if (n_seq_id != 0) {
                    mod.impl.logError("%s: invalid seq_id-agnostic kv cell\n", .{func});
                    return false;
                }
                if (self.rs_replay) rs_pend[i] = try r.readValue(u32, exc);
                ubatch.pos[i] = pos;
            }
            ubatch.n_seq_id[0] = 1;
            ubatch.seq_id[0] = @ptrCast(&dest_seq_id);

            if (!self.findSlot(&ubatch)) {
                mod.impl.logError("%s: failed to find available cells in kv cache\n", .{func});
                return false;
            }

            // One contiguous block from head, with the right positions.
            mod.impl.assert(self.head + cell_count <= self.size, "llama-memory-recurrent.cpp", 1140, "head + cell_count <= size");
            mod.impl.assert(self.cells.items[self.head].pos == ubatch.pos[0], "llama-memory-recurrent.cpp", 1141, "cells[head].pos == ubatch.pos[0]");
            mod.impl.assert(self.cells.items[self.head + cell_count - 1].pos == ubatch.pos[cell_count - 1], "llama-memory-recurrent.cpp", 1142, "cells[head + cell_count - 1].pos == ubatch.pos[cell_count - 1]");
            mod.impl.assert(self.cells.items[self.head].hasSeqId(dest_seq_id), "llama-memory-recurrent.cpp", 1143, "cells[head].has_seq_id(dest_seq_id)");
            mod.impl.assert(self.cells.items[self.head + cell_count - 1].hasSeqId(dest_seq_id), "llama-memory-recurrent.cpp", 1144, "cells[head + cell_count - 1].has_seq_id(dest_seq_id)");

            for (0..cell_count) |i| {
                self.cells.items[self.head + i].rs_pend = rs_pend[i];
                self.cells.items[self.head + i].rs_max = 0;
            }
        } else {
            // The whole cache.
            if (cell_count > self.size) {
                mod.impl.logError("%s: not enough cells in kv cache\n", .{func});
                return false;
            }
            self.clear(true);
            for (0..cell_count) |i| {
                const cell = &self.cells.items[i];
                const pos = try r.readValue(i32, exc);
                const n_seq_id = try r.readValue(u32, exc);
                cell.pos = pos;
                for (0..n_seq_id) |_| {
                    const seq_id = try r.readValue(i32, exc);
                    if (seq_id < 0 or @as(u32, @bitCast(seq_id)) >= self.n_seq_max) {
                        mod.impl.logError("%s: invalid seq_id, %d is out of range [0, %u)\n", .{ func, seq_id, self.n_seq_max });
                        return false;
                    }
                    cell.seq_id.set(@intCast(seq_id));
                    const tail = &self.cells.items[@intCast(seq_id)].tail;
                    if (tail.* != -1) {
                        mod.impl.logError("%s: duplicate tail for seq_id %d in cell %d and %d\n", .{ func, seq_id, @as(c_int, @intCast(i)), tail.* });
                        return false;
                    }
                    tail.* = @intCast(i);
                }
                if (self.rs_replay) cell.rs_pend = try r.readValue(u32, exc);
            }
            self.head = 0;
            self.used = cell_count;
        }

        for (0..cell_count) |i| {
            const cell_id = self.head + @as(u32, @intCast(i));
            // The restored states keep themselves.
            self.cells.items[cell_id].src = @intCast(cell_id);
        }
        return true;
    }

    /// Ports `llama_memory_recurrent`'s `state_read_data` (llama-memory-recurrent.cpp:1208 @1579b0254).
    fn stateReadData(self: *MemoryRecurrent, r: mod.io.Reader, cell_count: u32, exc: *mod.impl.Exception) mod.impl.Thrown!bool {
        const func = "state_read_data";
        const s_trans = try r.readValue(u32, exc);
        const n_layer = try r.readValue(u32, exc);

        if (n_layer != self.hparams.nLayer()) {
            mod.impl.logError("%s: mismatched layer count (%u instead of %u)\n", .{ func, n_layer, self.hparams.nLayer() });
            return false;
        }
        if (cell_count > self.size) {
            mod.impl.logError("%s: not enough cells in kv cache to restore state (%u > %u)\n", .{ func, cell_count, self.size });
            return false;
        }
        if (s_trans != 0) {
            mod.impl.logError("%s: incompatible s transposition\n", .{func});
            return false;
        }

        // Each layer's R rows, one contiguous block.
        for (self.r_l.items[0..n_layer], self.p_l.items[0..n_layer], 0..) |rl, pl, il| {
            const t = rl orelse continue;
            const r_type_i_ref = try r.readValue(i32, exc);
            const r_type_i: i32 = @intCast(t.type);
            if (r_type_i != r_type_i_ref) {
                mod.impl.logError("%s: mismatched r type (%d != %d, layer %d)\n", .{ func, r_type_i, r_type_i_ref, @as(c_int, @intCast(il)) });
                return false;
            }
            const r_size_row_ref = try r.readValue(u64, exc);
            const r_size_row: usize = t.nb[1];
            if (r_size_row != r_size_row_ref) {
                mod.impl.logError("%s: mismatched r row size (%zu != %zu, layer %d)\n", .{ func, r_size_row, @as(usize, @intCast(r_size_row_ref)), @as(c_int, @intCast(il)) });
                return false;
            }
            if (cell_count != 0) try r.readTensor(t, self.head * r_size_row, cell_count * r_size_row, exc);

            if (pl) |p| {
                const p_size_row_ref = try r.readValue(u64, exc);
                const p_size_row: usize = p.nb[1];
                if (p_size_row != p_size_row_ref) {
                    mod.impl.logError("%s: mismatched ple row size (%zu != %zu, layer %d)\n", .{ func, p_size_row, @as(usize, @intCast(p_size_row_ref)), @as(c_int, @intCast(il)) });
                    return false;
                }
                if (cell_count != 0) try r.readTensor(p, self.head * p_size_row, cell_count * p_size_row, exc);
            }
        }

        for (self.s_l.items[0..n_layer], 0..) |sl, il| {
            const t = sl orelse continue;
            const s_type_i_ref = try r.readValue(i32, exc);
            const s_type_i: i32 = @intCast(t.type);
            if (s_type_i != s_type_i_ref) {
                mod.impl.logError("%s: mismatched s type (%d != %d, layer %d)\n", .{ func, s_type_i, s_type_i_ref, @as(c_int, @intCast(il)) });
                return false;
            }
            const s_size_row_ref = try r.readValue(u64, exc);
            const s_size_row = mod.impl.llama_c.ggml_row_size(t.type, self.hparams.nEmbdS());
            if (s_size_row != s_size_row_ref) {
                mod.impl.logError("%s: mismatched s row size (%zu != %zu, layer %d)\n", .{ func, s_size_row, @as(usize, @intCast(s_size_row_ref)), @as(c_int, @intCast(il)) });
                return false;
            }
            if (cell_count != 0) try r.readTensor(t, self.head * s_size_row, cell_count * s_size_row, exc);
        }

        if (self.rs_replay) {
            for (0..n_layer) |il| {
                for ([_]?*mod.impl.llama_c.ggml_tensor{ self.spk_l.items[il], self.spv_l.items[il], self.spgb_l.items[il] }) |tn| {
                    const t = tn orelse continue;
                    const size_row_ref = try r.readValue(u64, exc);
                    if (size_row_ref != t.nb[1]) {
                        mod.impl.logError("%s: mismatched pending row size (%zu != %zu, layer %d)\n", .{ func, t.nb[1], @as(usize, @intCast(size_row_ref)), @as(c_int, @intCast(il)) });
                        return false;
                    }
                    if (cell_count != 0) try r.readTensor(t, self.head * t.nb[1], cell_count * t.nb[1], exc);
                }
            }
        }
        return true;
    }

    // -------------------------------------------------------------------------
    // The memory interface

    pub fn memoryOf(self: *MemoryRecurrent) mod.memory.Memory {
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

    fn from(p: *anyopaque) *MemoryRecurrent {
        return @ptrCast(@alignCast(p));
    }
};

/// Ports `llama_memory_recurrent_context` (llama-memory-recurrent.h:161 @1579b0254).
pub const RecurrentContext = struct {
    status: mod.memory.Status,
    mem: ?*MemoryRecurrent = null,
    i_next: usize = 0,
    ubatches: std.ArrayList(mod.batch.Ubatch) = .empty,
    is_full: bool = false,

    /// Ports the status constructor of `llama_memory_recurrent_context` (llama-memory-recurrent.cpp:1404 @1579b0254).
    pub fn createStatus(status: mod.memory.Status) *RecurrentContext {
        const self = std.heap.c_allocator.create(RecurrentContext) catch oom();
        self.* = .{ .status = status };
        return self;
    }

    /// Ports the full-memory constructor of `llama_memory_recurrent_context` (llama-memory-recurrent.cpp:1406 @1579b0254).
    pub fn createFull(mem: *MemoryRecurrent) *RecurrentContext {
        const self = std.heap.c_allocator.create(RecurrentContext) catch oom();
        self.* = .{ .status = .success, .mem = mem, .is_full = true };
        return self;
    }

    /// Ports the batch constructor of `llama_memory_recurrent_context` (llama-memory-recurrent.cpp:1410 @1579b0254).
    pub fn createBatch(mem: *MemoryRecurrent, ubatches: std.ArrayList(mod.batch.Ubatch)) *RecurrentContext {
        const self = std.heap.c_allocator.create(RecurrentContext) catch oom();
        self.* = .{ .status = .success, .mem = mem, .ubatches = ubatches };
        return self;
    }

    /// Return: nothing.
    pub fn destroy(self: *RecurrentContext) void {
        for (self.ubatches.items) |*u| u.release();
        self.ubatches.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `llama_memory_recurrent_context`'s `next` (llama-memory-recurrent.cpp:1416 @1579b0254).
    pub fn next(self: *RecurrentContext) bool {
        std.debug.assert(self.status == .success);
        self.i_next += 1;
        return self.i_next < self.ubatches.items.len;
    }

    /// Ports `llama_memory_recurrent_context`'s `apply` (llama-memory-recurrent.cpp:1426 @1579b0254).
    pub fn apply(self: *RecurrentContext) bool {
        std.debug.assert(!mod.memory.statusIsFail(self.status));
        // No ubatches: an update, which a recurrent memory never performs.
        if (self.ubatches.items.len == 0) {
            std.debug.assert(self.status == .no_update);
            return true;
        }
        _ = self.mem.?.findSlot(&self.ubatches.items[self.i_next]);
        return true;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_status` (llama-memory-recurrent.cpp:1442 @1579b0254).
    pub fn getStatus(self: *const RecurrentContext) mod.memory.Status {
        return self.status;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_ubatch` (llama-memory-recurrent.cpp:1446 @1579b0254).
    pub fn getUbatch(self: *const RecurrentContext) *const mod.batch.Ubatch {
        std.debug.assert(self.status == .success);
        return &self.ubatches.items[self.i_next];
    }

    /// Ports `llama_memory_recurrent_context`'s `get_n_rs` (llama-memory-recurrent.cpp:1452 @1579b0254).
    pub fn getNRs(self: *const RecurrentContext) u32 {
        return if (self.is_full) self.mem.?.size else self.mem.?.n;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_head` (llama-memory-recurrent.cpp:1456 @1579b0254).
    pub fn getHead(self: *const RecurrentContext) u32 {
        return if (self.is_full) 0 else self.mem.?.head;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_rs_z` (llama-memory-recurrent.cpp:1460 @1579b0254).
    pub fn getRsZ(self: *const RecurrentContext) i32 {
        return if (self.is_full) 0 else self.mem.?.rs_z;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_rs_in_place`
    /// (llama-memory-recurrent.cpp:1464 @1579b0254): whether every state of
    /// the ubatch is read from its own cell.
    pub fn getRsInPlace(self: *const RecurrentContext) bool {
        const mem = self.mem.?;
        // rollback snapshots, zeroed states and extra states go through the
        // gather
        if (self.is_full or self.getRsSnapshots() or mem.rs_z >= 0 or mem.n != self.getUbatch().n_seqs) {
            return false;
        }

        var i: u32 = 0;
        while (i < mem.n) : (i += 1) {
            // s_copy() would also reset the rollback idx, which set_input
            // reads later
            if (mem.cells.items[mem.head + i].src0 != @as(i32, @bitCast(mem.head + i))) {
                return false;
            }
        }

        return true;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_size` (llama-memory-recurrent.cpp:1480 @1579b0254).
    pub fn getSize(self: *const RecurrentContext) u32 {
        return self.mem.?.size;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_r_l` (llama-memory-recurrent.cpp:1484 @1579b0254).
    pub fn getRL(self: *const RecurrentContext, il: i32) *mod.impl.llama_c.ggml_tensor {
        return self.mem.?.r_l.items[@intCast(il)].?;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_s_l` (llama-memory-recurrent.cpp:1488 @1579b0254).
    pub fn getSL(self: *const RecurrentContext, il: i32) *mod.impl.llama_c.ggml_tensor {
        return self.mem.?.s_l.items[@intCast(il)].?;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_p_l` (llama-memory-recurrent.cpp:1492
    /// @1579b0254): the layer's PLE conv history row, null where it has none.
    pub fn getPL(self: *const RecurrentContext, il: i32) ?*mod.impl.llama_c.ggml_tensor {
        return self.mem.?.p_l.items[@intCast(il)];
    }

    /// Ports `llama_memory_recurrent_context`'s `get_spk_l` (llama-memory-recurrent.cpp:1496
    /// @1579b0254): the layer's pending k rows under `rs_replay`, else null.
    pub fn getSpkL(self: *const RecurrentContext, il: i32) ?*mod.impl.llama_c.ggml_tensor {
        return self.mem.?.spk_l.items[@intCast(il)];
    }

    /// Ports `llama_memory_recurrent_context`'s `get_spv_l` (llama-memory-recurrent.cpp:1500
    /// @1579b0254): the layer's pending v rows under `rs_replay`, else null.
    pub fn getSpvL(self: *const RecurrentContext, il: i32) ?*mod.impl.llama_c.ggml_tensor {
        return self.mem.?.spv_l.items[@intCast(il)];
    }

    /// Ports `llama_memory_recurrent_context`'s `get_spgb_l` (llama-memory-recurrent.cpp:1504
    /// @1579b0254): the layer's pending gate and beta rows under
    /// `rs_replay`, else null.
    pub fn getSpgbL(self: *const RecurrentContext, il: i32) ?*mod.impl.llama_c.ggml_tensor {
        return self.mem.?.spgb_l.items[@intCast(il)];
    }

    /// Ports `llama_memory_recurrent_context`'s `get_rs_replay` (llama-memory-recurrent.cpp:1508 @1579b0254).
    pub fn getRsReplay(self: *const RecurrentContext) bool {
        return self.mem.?.rs_replay;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_rs_snapshots`
    /// (llama-memory-recurrent.cpp:1512 @1579b0254): rollback keeps
    /// per-sequence snapshots, so the states are never in place; `rs_replay`
    /// keeps one state plane, so its states can be in place like without
    /// rollback.
    pub fn getRsSnapshots(self: *const RecurrentContext) bool {
        return self.mem.?.n_rs_seq != 0 and !self.mem.?.rs_replay;
    }

    /// Ports `llama_memory_recurrent_context`'s `get_rs_rep` (llama-memory-recurrent.cpp:1517
    /// @1579b0254): the pending tokens ubatch sequence `i` replays.
    pub fn getRsRep(self: *const RecurrentContext, i: c_int) u32 {
        return if (self.is_full) 0 else self.mem.?.cells.items[@as(u32, @intCast(i)) + self.mem.?.head].rs_rep;
    }

    /// Ports `llama_memory_recurrent_context`'s `s_copy` (llama-memory-recurrent.cpp:1521
    /// @1579b0254): where cell `i` of the range copies its state from. A
    /// pending rollback is consumed here, so the C++'s `const` method writes.
    pub fn sCopy(self: *const RecurrentContext, i: c_int) i32 {
        const mem = self.mem.?;
        const cell_idx: u32 = @as(u32, @intCast(i)) + mem.head;
        const src0 = mem.cells.items[cell_idx].src0;
        if (mem.n_rs_seq == 0) return src0;
        var idx: u32 = 0;
        if (mem.cells.items[cell_idx].seq_id.findFirstSet()) |seq| {
            if (seq < mem.rs_idx.items.len) {
                idx = mem.rs_idx.items[seq];
                // Reset the rollback index.
                mem.rs_idx.items[seq] = 0;
            }
        }
        return @as(i32, @bitCast(idx *% mem.size)) +% src0;
    }

    pub fn contextOf(self: *RecurrentContext) mod.memory.Context {
        return .{ .ptr = self, .vtable = &ctx_vtable };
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

    fn cast(p: *anyopaque) *RecurrentContext {
        return @ptrCast(@alignCast(p));
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(MemCell);
    std.testing.refAllDecls(MemoryRecurrent);
    std.testing.refAllDecls(RecurrentContext);
}
