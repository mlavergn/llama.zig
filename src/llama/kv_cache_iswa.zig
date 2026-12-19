//! An interleaved sliding-window KV cache: a full-size cache for the
//! layers that attend globally and a window-sized one for the layers that
//! attend within the window, driven as one.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-kv-cache-iswa.h` -- `llama_kv_cache_iswa` and
//!   `llama_kv_cache_iswa_context`
//! - `llama.cpp/src/llama-kv-cache-iswa.cpp` -- their bodies
//!
//! All at v1.1.1 (`1579b0254`).

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const ggml = @import("ggml");

fn oom() noreturn {
    mod.impl.abort("llama-kv-cache-iswa.cpp", 0, "out of memory");
}

/// The chained filter of the constructor's two lambdas: the caller's
/// filter, then the layer's side of the window. It lives on the
/// constructor's stack, as the C++'s by-reference captures do; the caches
/// read their filter only while they are built.
const ChainedFilter = struct {
    hparams: *const mod.hparams.Hparams,
    outer: mod.memory.LayerFilter,
    swa: bool,

    fn call(ctx: ?*const anyopaque, il: i32) bool {
        const self: *const ChainedFilter = @ptrCast(@alignCast(ctx.?));
        if (self.outer.func != null and !self.outer.call(il)) return false;
        return self.hparams.isSwa(@intCast(il)) == self.swa;
    }

    fn filter(self: *const ChainedFilter) mod.memory.LayerFilter {
        return .{ .ctx = self, .func = call };
    }
};

/// Ports `llama_kv_cache_iswa` (llama-kv-cache-iswa.h:14 @1579b0254): two
/// `llama_kv_cache`s, the first for the non-SWA layers and the second for
/// the SWA layers.
pub const KvCacheIswa = struct {
    unified: bool,
    kv_base: *mod.kv_cache.KvCache,
    kv_swa: *mod.kv_cache.KvCache,

    /// Ports the constructor of `llama_kv_cache_iswa` that takes the
    /// hyperparameters (llama-kv-cache-iswa.cpp:34 @1579b0254); the one
    /// that does not (llama-kv-cache-iswa.cpp:14 @1579b0254) passes the
    /// model's, which is `hparams = null` here.
    ///
    /// Parameters:
    /// - `mem_other`: another iSWA cache whose cells this one shares, or null.
    /// - `filter`: chained before the split by `is_swa`; empty selects every layer.
    ///
    /// Return: the cache, the caller's to `destroy`, or `error.Thrown`.
    pub fn create(
        model: *const mod.model.Model,
        no_alloc: bool,
        hparams_: ?*const mod.hparams.Hparams,
        type_k: ggml.types.ggml_type,
        type_v: ggml.types.ggml_type,
        v_trans: bool,
        offload: bool,
        swa_full: bool,
        unified: bool,
        kv_size: u32,
        n_seq_max: u32,
        n_ubatch: u32,
        mem_other: ?mod.memory.Memory,
        filter: mod.memory.LayerFilter,
        reuse: mod.memory.LayerMap,
        share: mod.memory.LayerMap,
        exc: *mod.impl.Exception,
    ) mod.impl.Thrown!*KvCacheIswa {
        const func = "llama_kv_cache_iswa";
        const hparams = hparams_ orelse &model.hparams;

        // Chain the filters. Both test `is_swa` on the model's own
        // hyperparameters, as the C++'s lambdas do.
        const filter_base: ChainedFilter = .{ .hparams = &model.hparams, .outer = filter, .swa = false };
        const filter_swa: ChainedFilter = .{ .hparams = &model.hparams, .outer = filter, .swa = true };

        const size_base = kv_size;

        // The SWA cache is always padded to 256, for performance
        // (https://github.com/ggml-org/llama.cpp/issues/17037).
        const want_swa: u32 = hparams.n_swa *% (if (unified) n_seq_max else 1) +% n_ubatch;
        var size_swa: u32 = stdlib.num.pad(u32, @min(size_base, want_swa), 256);

        // A full-size SWA cache is as large as the base one.
        if (swa_full) {
            mod.impl.logWarn("%s: using full-size SWA cache (ref: %s)\n", .{ func, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055" });
            size_swa = size_base;
        }

        mod.impl.logInfo("%s: creating non-SWA KV cache, size = %u cells\n", .{ func, size_base });

        var mem_other_base: ?*mod.kv_cache.KvCache = null;
        var mem_other_swa: ?*mod.kv_cache.KvCache = null;
        if (mem_other) |o| {
            mem_other_base = o.cast(KvCacheIswa).getBase();
            mem_other_swa = o.cast(KvCacheIswa).getSwa();
        }

        const kv_base = try mod.kv_cache.KvCache.create(model, no_alloc, hparams, type_k, type_v, v_trans, offload, unified, size_base, n_seq_max, 0, .none, mem_other_base, filter_base.filter(), reuse, share, exc);
        errdefer kv_base.destroy();

        mod.impl.logInfo("%s: creating     SWA KV cache, size = %u cells\n", .{ func, size_swa });

        const swa_type: mod.hparams.SwaType = @fromBackingInt(@intCast(hparams.swa_type));
        const kv_swa = try mod.kv_cache.KvCache.create(model, no_alloc, hparams, type_k, type_v, v_trans, offload, unified, size_swa, n_seq_max, hparams.n_swa, swa_type, mem_other_swa, filter_swa.filter(), reuse, share, exc);

        const self = std.heap.c_allocator.create(KvCacheIswa) catch oom();
        self.* = .{ .unified = unified, .kv_base = kv_base, .kv_swa = kv_swa };
        return self;
    }

    /// Return: nothing.
    pub fn destroy(self: *KvCacheIswa) void {
        self.kv_base.destroy();
        self.kv_swa.destroy();
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `llama_kv_cache_iswa`'s `clear` (llama-kv-cache-iswa.cpp:108 @1579b0254).
    pub fn clear(self: *KvCacheIswa, data: bool) void {
        self.kv_base.clear(data);
        self.kv_swa.clear(data);
    }

    /// Ports `llama_kv_cache_iswa`'s `seq_rm` (llama-kv-cache-iswa.cpp:113
    /// @1579b0254): both halves, whatever the first answers.
    pub fn seqRm(self: *KvCacheIswa, seq_id: i32, p0: i32, p1: i32) bool {
        var res = true;
        res = res and self.kv_base.seqRm(seq_id, p0, p1);
        res = self.kv_swa.seqRm(seq_id, p0, p1) and res;
        return res;
    }

    /// Ports `llama_kv_cache_iswa`'s `seq_cp` (llama-kv-cache-iswa.cpp:122 @1579b0254).
    pub fn seqCp(self: *KvCacheIswa, seq_id_src: i32, seq_id_dst: i32, p0: i32, p1: i32) void {
        self.kv_base.seqCp(seq_id_src, seq_id_dst, p0, p1);
        self.kv_swa.seqCp(seq_id_src, seq_id_dst, p0, p1);
    }

    /// Ports `llama_kv_cache_iswa`'s `seq_keep` (llama-kv-cache-iswa.cpp:127 @1579b0254).
    pub fn seqKeep(self: *KvCacheIswa, seq_id: i32) void {
        self.kv_base.seqKeep(seq_id);
        self.kv_swa.seqKeep(seq_id);
    }

    /// Ports `llama_kv_cache_iswa`'s `seq_add` (llama-kv-cache-iswa.cpp:132 @1579b0254).
    pub fn seqAdd(self: *KvCacheIswa, seq_id: i32, p0: i32, p1: i32, shift: i32) void {
        self.kv_base.seqAdd(seq_id, p0, p1, shift);
        self.kv_swa.seqAdd(seq_id, p0, p1, shift);
    }

    /// Ports `llama_kv_cache_iswa`'s `seq_div` (llama-kv-cache-iswa.cpp:137 @1579b0254).
    pub fn seqDiv(self: *KvCacheIswa, seq_id: i32, p0: i32, p1: i32, d: c_int) void {
        self.kv_base.seqDiv(seq_id, p0, p1, d);
        self.kv_swa.seqDiv(seq_id, p0, p1, d);
    }

    /// Ports `llama_kv_cache_iswa`'s `seq_pos_min` (llama-kv-cache-iswa.cpp:142
    /// @1579b0254): the base cache is a superset of the SWA cache, so the
    /// SWA cache answers.
    pub fn seqPosMin(self: *const KvCacheIswa, seq_id: i32) i32 {
        return self.kv_swa.seqPosMin(seq_id);
    }

    /// Ports `llama_kv_cache_iswa`'s `seq_pos_max` (llama-kv-cache-iswa.cpp:147 @1579b0254).
    pub fn seqPosMax(self: *const KvCacheIswa, seq_id: i32) i32 {
        return self.kv_swa.seqPosMax(seq_id);
    }

    /// Ports `llama_kv_cache_iswa`'s `memory_breakdown` (llama-kv-cache-iswa.cpp:151 @1579b0254).
    pub fn memoryBreakdown(self: *const KvCacheIswa, out: *std.ArrayList(mod.memory.BuftSize)) void {
        self.kv_base.memoryBreakdown(out);
        self.kv_swa.memoryBreakdown(out);
    }

    /// Ports `llama_kv_cache_iswa`'s `init_batch` (llama-kv-cache-iswa.cpp:159
    /// @1579b0254): a simple split when the cache is unified, then an equal
    /// split -- a sequence split under `embd_all`, which keeps each sequence
    /// whole; each must place every ubatch in both caches.
    pub fn initBatch(self: *KvCacheIswa, balloc: *mod.batch.BatchAllocr, n_ubatch: u32, embd_all: bool) *IswaContext {
        // First the simple split, which needs a unified cache.
        if (self.unified) {
            if (self.tryPrepare(balloc, n_ubatch, false, false)) |ctx| return ctx;
        }

        // Then the equal split.
        if (self.tryPrepare(balloc, n_ubatch, true, embd_all)) |ctx| return ctx;

        // The C++'s TODO: try other splitting strategies, once the batches
        // are flexible enough for it.
        return IswaContext.createStatus(.failed_prepare);
    }

    /// One `do { ... } while (false)` block of `init_batch`.
    fn tryPrepare(self: *KvCacheIswa, balloc: *mod.batch.BatchAllocr, n_ubatch: u32, equal: bool, embd_all: bool) ?*IswaContext {
        balloc.splitReset();

        var ubatches: std.ArrayList(mod.batch.Ubatch) = .empty;
        while (true) {
            const ub = if (!equal) balloc.splitSimple(n_ubatch) else if (embd_all) balloc.splitSeq(n_ubatch) else balloc.splitEqual(n_ubatch, !self.unified, 0);
            if (ub.n_tokens == 0) break;
            ubatches.append(std.heap.c_allocator, ub) catch oom();
        }

        if (balloc.getNUsed() < balloc.getNTokens()) {
            // No suitable split.
            releaseAll(&ubatches);
            return null;
        }

        var sinfos_base = self.kv_base.prepare(ubatches.items) orelse {
            releaseAll(&ubatches);
            return null;
        };
        if (sinfos_base.items.len == 0) {
            sinfos_base.deinit(std.heap.c_allocator);
            releaseAll(&ubatches);
            return null;
        }

        var sinfos_swa = self.kv_swa.prepare(ubatches.items) orelse {
            freeSlotInfos(&sinfos_base);
            releaseAll(&ubatches);
            return null;
        };
        if (sinfos_swa.items.len == 0) {
            sinfos_swa.deinit(std.heap.c_allocator);
            freeSlotInfos(&sinfos_base);
            releaseAll(&ubatches);
            return null;
        }

        std.debug.assert(sinfos_base.items.len == sinfos_swa.items.len);

        return IswaContext.createBatch(self, sinfos_base, sinfos_swa, ubatches);
    }

    /// Ports `llama_kv_cache_iswa`'s `init_full` (llama-kv-cache-iswa.cpp:243 @1579b0254).
    pub fn initFull(self: *KvCacheIswa) *IswaContext {
        return IswaContext.createFull(self);
    }

    /// Ports `llama_kv_cache_iswa`'s `init_update` (llama-kv-cache-iswa.cpp:247 @1579b0254).
    pub fn initUpdate(self: *KvCacheIswa, lctx: *anyopaque, optimize: bool) *IswaContext {
        return IswaContext.createUpdate(self, lctx, optimize);
    }

    /// Ports `llama_kv_cache_iswa`'s `get_can_shift` (llama-kv-cache-iswa.cpp:251
    /// @1579b0254): only when both can and the two are the same size.
    pub fn getCanShift(self: *const KvCacheIswa) bool {
        return self.kv_base.getCanShift() and
            self.kv_swa.getCanShift() and
            self.kv_base.getSize() == self.kv_swa.getSize();
    }

    /// Ports `llama_kv_cache_iswa`'s `state_write` (llama-kv-cache-iswa.cpp:257
    /// @1579b0254): the base cache, which skips itself for a partial state,
    /// then the SWA one.
    pub fn stateWrite(self: *const KvCacheIswa, w: mod.io.Writer, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        try self.kv_base.stateWrite(w, seq_id, flags, exc);
        try self.kv_swa.stateWrite(w, seq_id, flags, exc);
    }

    /// Ports `llama_kv_cache_iswa`'s `state_read` (llama-kv-cache-iswa.cpp:262 @1579b0254).
    pub fn stateRead(self: *KvCacheIswa, r: mod.io.Reader, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        try self.kv_base.stateRead(r, seq_id, flags, exc);
        try self.kv_swa.stateRead(r, seq_id, flags, exc);
    }

    /// Ports `llama_kv_cache_iswa`'s `get_base` (llama-kv-cache-iswa.cpp:267 @1579b0254).
    pub fn getBase(self: *const KvCacheIswa) *mod.kv_cache.KvCache {
        return self.kv_base;
    }

    /// Ports `llama_kv_cache_iswa`'s `get_swa` (llama-kv-cache-iswa.cpp:271 @1579b0254).
    pub fn getSwa(self: *const KvCacheIswa) *mod.kv_cache.KvCache {
        return self.kv_swa;
    }

    // -------------------------------------------------------------------------
    // The memory interface

    pub fn memoryOf(self: *KvCacheIswa) mod.memory.Memory {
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

    fn from(p: *anyopaque) *KvCacheIswa {
        return @ptrCast(@alignCast(p));
    }
};

fn releaseAll(list: *std.ArrayList(mod.batch.Ubatch)) void {
    for (list.items) |*u| u.release();
    list.deinit(std.heap.c_allocator);
}

fn freeSlotInfos(list: *std.ArrayList(mod.kv_cache.SlotInfo)) void {
    for (list.items) |*si| si.deinit();
    list.deinit(std.heap.c_allocator);
}

fn retainedCopy(list: []const mod.batch.Ubatch) std.ArrayList(mod.batch.Ubatch) {
    var out: std.ArrayList(mod.batch.Ubatch) = .empty;
    out.ensureTotalCapacity(std.heap.c_allocator, list.len) catch oom();
    for (list) |u| {
        u.retain();
        out.appendAssumeCapacity(u);
    }
    return out;
}

/// Ports `llama_kv_cache_iswa_context` (llama-kv-cache-iswa.h:100 @1579b0254).
pub const IswaContext = struct {
    /// The index of the next ubatch to process.
    i_next: usize = 0,
    ubatches: std.ArrayList(mod.batch.Ubatch) = .empty,
    ctx_base: ?*mod.kv_cache.KvCacheContext = null,
    ctx_swa: ?*mod.kv_cache.KvCacheContext = null,
    status: mod.memory.Status,

    /// Ports the error constructor of `llama_kv_cache_iswa_context`
    /// (llama-kv-cache-iswa.cpp:279 @1579b0254).
    pub fn createStatus(status: mod.memory.Status) *IswaContext {
        const self = std.heap.c_allocator.create(IswaContext) catch oom();
        self.* = .{ .status = status };
        return self;
    }

    /// Ports the full-cache constructor of `llama_kv_cache_iswa_context`
    /// (llama-kv-cache-iswa.cpp:288 @1579b0254).
    pub fn createFull(kv: *KvCacheIswa) *IswaContext {
        const self = std.heap.c_allocator.create(IswaContext) catch oom();
        const b = kv.getBase().initFull();
        const s = kv.getSwa().initFull();
        self.* = .{ .ctx_base = b, .ctx_swa = s, .status = mod.memory.statusCombine(b.getStatus(), s.getStatus()) };
        return self;
    }

    /// Ports the update constructor of `llama_kv_cache_iswa_context`
    /// (llama-kv-cache-iswa.cpp:281 @1579b0254).
    pub fn createUpdate(kv: *KvCacheIswa, lctx: *anyopaque, optimize: bool) *IswaContext {
        const self = std.heap.c_allocator.create(IswaContext) catch oom();
        const b = kv.getBase().initUpdate(lctx, optimize);
        const s = kv.getSwa().initUpdate(lctx, optimize);
        self.* = .{ .ctx_base = b, .ctx_swa = s, .status = mod.memory.statusCombine(b.getStatus(), s.getStatus()) };
        return self;
    }

    /// Ports the batch constructor of `llama_kv_cache_iswa_context`
    /// (llama-kv-cache-iswa.cpp:297 @1579b0254): each half gets its own copy
    /// of the ubatches, as the C++ copies them.
    pub fn createBatch(kv: *KvCacheIswa, sinfos_base: std.ArrayList(mod.kv_cache.SlotInfo), sinfos_swa: std.ArrayList(mod.kv_cache.SlotInfo), ubatches: std.ArrayList(mod.batch.Ubatch)) *IswaContext {
        const self = std.heap.c_allocator.create(IswaContext) catch oom();
        const b = mod.kv_cache.KvCacheContext.createBatch(kv.getBase(), sinfos_base, retainedCopy(ubatches.items));
        const s = mod.kv_cache.KvCacheContext.createBatch(kv.getSwa(), sinfos_swa, retainedCopy(ubatches.items));
        self.* = .{ .ubatches = ubatches, .ctx_base = b, .ctx_swa = s, .status = mod.memory.statusCombine(b.getStatus(), s.getStatus()) };
        return self;
    }

    /// Return: nothing.
    pub fn destroy(self: *IswaContext) void {
        releaseAll(&self.ubatches);
        if (self.ctx_base) |b| b.destroy();
        if (self.ctx_swa) |s| s.destroy();
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `llama_kv_cache_iswa_context`'s `next` (llama-kv-cache-iswa.cpp:311 @1579b0254).
    pub fn next(self: *IswaContext) bool {
        std.debug.assert(self.status == .success);
        _ = self.ctx_base.?.next();
        _ = self.ctx_swa.?.next();
        self.i_next += 1;
        return self.i_next < self.ubatches.items.len;
    }

    /// Ports `llama_kv_cache_iswa_context`'s `apply` (llama-kv-cache-iswa.cpp:324
    /// @1579b0254): both halves apply, whatever the first answers.
    pub fn apply(self: *IswaContext) bool {
        std.debug.assert(!mod.memory.statusIsFail(self.status));
        var res = true;
        res = res and self.ctx_base.?.apply();
        res = self.ctx_swa.?.apply() and res;
        return res;
    }

    /// Ports `llama_kv_cache_iswa_context`'s `get_status` (llama-kv-cache-iswa.cpp:335 @1579b0254).
    pub fn getStatus(self: *const IswaContext) mod.memory.Status {
        return self.status;
    }

    /// Ports `llama_kv_cache_iswa_context`'s `get_ubatch` (llama-kv-cache-iswa.cpp:339 @1579b0254).
    pub fn getUbatch(self: *const IswaContext) *const mod.batch.Ubatch {
        std.debug.assert(self.status == .success);
        return &self.ubatches.items[self.i_next];
    }

    /// Ports `llama_kv_cache_iswa_context`'s `get_base` (llama-kv-cache-iswa.cpp:345 @1579b0254).
    pub fn getBase(self: *const IswaContext) *const mod.kv_cache.KvCacheContext {
        std.debug.assert(self.status == .success);
        return self.ctx_base.?;
    }

    /// Ports `llama_kv_cache_iswa_context`'s `get_swa` (llama-kv-cache-iswa.cpp:351 @1579b0254).
    pub fn getSwa(self: *const IswaContext) *const mod.kv_cache.KvCacheContext {
        std.debug.assert(self.status == .success);
        return self.ctx_swa.?;
    }

    pub fn contextOf(self: *IswaContext) mod.memory.Context {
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

    fn cast(p: *anyopaque) *IswaContext {
        return @ptrCast(@alignCast(p));
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(KvCacheIswa);
    std.testing.refAllDecls(IswaContext);
}

test "the SWA cache rounds up to 256 cells" {
    try std.testing.expectEqual(@as(u32, 256), stdlib.num.pad(u32, 1, 256));
    try std.testing.expectEqual(@as(u32, 256), stdlib.num.pad(u32, 256, 256));
    try std.testing.expectEqual(@as(u32, 512), stdlib.num.pad(u32, 257, 256));
}
