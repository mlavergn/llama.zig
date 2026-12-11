//! The KV cache: the keys and values of every attention layer, per cell.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-kv-cache.h` -- `llama_kv_cache` with its
//!   `stream_copy_info` and `slot_info`, and `llama_kv_cache_context`
//! - `llama.cpp/src/llama-kv-cache.cpp` -- their bodies, `ggml_gen_hadamard`,
//!   `get_kv_rows_slices`, `args_set_input_attn_mask`,
//!   `set_input_attn_mask_impl` and `llm_graph_input_k_shift`
//!
//! All at v1.1.1 (`1579b0254`). The cell bookkeeping is `kv_cells.zig`'s.
//!
//! # Shared cells
//!
//! A cache built with `mem_other` views another cache's cells and tensors
//! (`[TAG_KV_CACHE_SHARE_CELLS]`); the C++ shares the cells through a
//! `std`'s `shared_ptr`. Here the cells live in a reference-counted `Shared`
//! the owning cache allocates and the viewing one retains.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");

fn oom() noreturn {
    mod.impl.abort("llama-kv-cache.cpp", 0, "out of memory");
}

fn swaType(hp: *const mod.hparams.Hparams) mod.hparams.SwaType {
    return @fromBackingInt(@intCast(hp.swa_type));
}

/// Ports `ggml_is_power_of_2` (llama-kv-cache.cpp:17 @1579b0254).
fn isPowerOf2(n: c_int) bool {
    return (n & (n - 1)) == 0;
}

/// Ports `ggml_gen_hadamard` (llama-kv-cache.cpp:23 @1579b0254): the
/// orthonormal Walsh-Hadamard rotation of size `n`, whose square is the
/// identity. The C++ handles a non-F32 tensor that it never creates; the
/// matrix is always F32 here.
fn genHadamard(data: []f32, n: usize) void {
    std.debug.assert(isPowerOf2(@intCast(n)));
    data[0] = @floatCast(1.0 / @as(f64, stdlib.libm.sqrtfInt(n)));
    var s: usize = 1;
    while (s < n) : (s *= 2) {
        for (0..s) |i| {
            for (0..s) |j| {
                const val = data[i * n + j];
                data[(i + s) * n + j] = val;
                data[i * n + (j + s)] = val;
                data[(i + s) * n + (j + s)] = -val;
            }
        }
    }
}

/// `LLAMA_NON_CAUSAL_TYPE_SWA_ONLY` and `LLAMA_NON_CAUSAL_TYPE_SWA_FULL`,
/// of `llama_non_causal_type` (llama-hparams.h:33 @1579b0254): with a
/// non-causal context, whether only the SWA layers drop causality, and
/// whether SWA still applies within the current ubatch.
const non_causal_type_swa_only: c_int = 1;
const non_causal_type_swa_full: c_int = 2;

/// Mirrors `llama_kv_cache`'s `stream_copy_info` (llama-kv-cache.h:22 @1579b0254):
/// stream copies queued for the next update.
pub const StreamCopyInfo = struct {
    ssrc: std.ArrayList(u32) = .empty,
    sdst: std.ArrayList(u32) = .empty,

    pub fn empty(self: *const StreamCopyInfo) bool {
        std.debug.assert(self.ssrc.items.len == self.sdst.items.len);
        return self.ssrc.items.len == 0;
    }

    pub fn deinit(self: *StreamCopyInfo) void {
        self.ssrc.deinit(std.heap.c_allocator);
        self.sdst.deinit(std.heap.c_allocator);
    }
};

/// Mirrors `llama_kv_cache`'s `slot_info` (llama-kv-cache.h:34 @1579b0254):
/// where a ubatch's tokens go, per stream.
pub const SlotInfo = struct {
    s0: u32 = 0,
    s1: u32 = 0,
    /// `[ns]`.
    strm: std.ArrayList(i32) = .empty,
    /// `[ns]`.
    idxs: std.ArrayList(std.ArrayList(u32)) = .empty,

    pub fn deinit(self: *SlotInfo) void {
        self.strm.deinit(std.heap.c_allocator);
        for (self.idxs.items) |*v| v.deinit(std.heap.c_allocator);
        self.idxs.deinit(std.heap.c_allocator);
    }

    /// Return: a deep copy, the caller's to `deinit`.
    pub fn clone(self: *const SlotInfo) SlotInfo {
        var out: SlotInfo = .{ .s0 = self.s0, .s1 = self.s1 };
        out.strm.appendSlice(std.heap.c_allocator, self.strm.items) catch oom();
        for (self.idxs.items) |v| {
            var copy: std.ArrayList(u32) = .empty;
            copy.appendSlice(std.heap.c_allocator, v.items) catch oom();
            out.idxs.append(std.heap.c_allocator, copy) catch oom();
        }
        return out;
    }

    /// Ports `slot_info`'s `head` (llama-kv-cache.h:45 @1579b0254).
    pub fn head(self: *const SlotInfo) u32 {
        mod.impl.assert(self.idxs.items.len == 1, "llama-kv-cache.h", 46, "idxs.size() == 1");
        mod.impl.assert(self.idxs.items[0].items.len != 0, "llama-kv-cache.h", 47, "!idxs[0].empty()");
        return self.idxs.items[0].items[0];
    }

    /// Ports `slot_info`'s `resize` (llama-kv-cache.h:54 @1579b0254).
    pub fn resize(self: *SlotInfo, n: usize) void {
        self.strm.resize(std.heap.c_allocator, n) catch oom();
        while (self.idxs.items.len > n) {
            var v = self.idxs.pop().?;
            v.deinit(std.heap.c_allocator);
        }
        while (self.idxs.items.len < n) self.idxs.append(std.heap.c_allocator, .empty) catch oom();
    }

    /// Ports `slot_info`'s `size` (llama-kv-cache.h:57 @1579b0254).
    pub fn size(self: *const SlotInfo) usize {
        mod.impl.assert(self.idxs.items.len == self.strm.items.len, "llama-kv-cache.h", 58, "idxs.size() == strm.size()");
        mod.impl.assert(self.idxs.items.len != 0, "llama-kv-cache.h", 59, "!idxs.empty()");
        return self.idxs.items[0].items.len;
    }

    /// Ports `slot_info`'s `n_stream` (llama-kv-cache.h:64 @1579b0254).
    pub fn nStream(self: *const SlotInfo) usize {
        return self.strm.items.len;
    }

    /// Ports `slot_info`'s `empty` (llama-kv-cache.h:68 @1579b0254).
    pub fn isEmpty(self: *const SlotInfo) bool {
        return self.idxs.items.len == 0;
    }

    /// Ports `slot_info`'s `clear` (llama-kv-cache.h:72 @1579b0254).
    pub fn clear(self: *SlotInfo) void {
        for (self.idxs.items) |*v| v.deinit(std.heap.c_allocator);
        self.idxs.clearRetainingCapacity();
    }

    /// Ports `slot_info`'s `is_contiguous` (llama-kv-cache.h:77 @1579b0254).
    pub fn isContiguous(self: *const SlotInfo) bool {
        if (self.idxs.items.len == 0 or self.idxs.items[0].items.len == 0) return true;
        if (self.idxs.items.len > 1) return false;
        const h = self.idxs.items[0].items[0];
        for (self.idxs.items[0].items, 0..) |idx, i| {
            if (idx != h + i) return false;
        }
        return true;
    }
};

/// `kv_layer` (llama-kv-cache.h:278 @1579b0254): one layer's K and V,
/// their dequant scales, their per-stream views, and their Hadamard
/// rotations.
const KvLayer = struct {
    il: u32,
    k: *mod.impl.llama_c.ggml_tensor,
    v: ?*mod.impl.llama_c.ggml_tensor,
    k_scale: ?*mod.impl.llama_c.ggml_tensor = null,
    v_scale: ?*mod.impl.llama_c.ggml_tensor = null,
    k_stream: std.ArrayList(*mod.impl.llama_c.ggml_tensor) = .empty,
    v_stream: std.ArrayList(?*mod.impl.llama_c.ggml_tensor) = .empty,
    k_rot: ?*mod.impl.llama_c.ggml_tensor = null,
    v_rot: ?*mod.impl.llama_c.ggml_tensor = null,
};

/// The cells, shared between a cache and the caches viewing it.
const Shared = struct {
    refs: u32 = 1,
    cells: std.ArrayList(mod.kv_cells.KvCells) = .empty,
};

/// Ports `llama_kv_cache` (llama-kv-cache.h:20 @1579b0254).
pub const KvCache = struct {
    model: *const mod.model.Model,
    hparams: *const mod.hparams.Hparams,

    /// Whether the value tensor is transposed.
    v_trans: bool = true,
    n_seq_max: u32 = 1,
    n_stream: u32 = 1,
    n_swa: u32 = 0,

    /// Lightning indexer keys are rotated with the indexer RoPE parameters.
    is_indexer: bool = false,

    /// The K and V Hadamard rotation sizes, 0 for none (`LLAMA_ATTN_ROT_DISABLE`).
    n_rot_k: u32 = 0,
    n_rot_v: u32 = 0,
    n_embd_head_k_all: i32 = 0,
    n_embd_head_v_all: i32 = 0,
    /// The Hadamard matrices by size, kept in host memory.
    attn_rot_hadamard: std.AutoHashMapUnmanaged(i64, []f32) = .empty,
    /// The rotation matrices' buffers, kept apart from the mutable KV
    /// buffers.
    attn_rot_bufs: mod.memory.Bufs,
    /// `get_k_rot()` and `get_v_rot()`, built once: each layer's rotation by
    /// model layer, `[n_layer_all]`.
    k_rot_il: []?*mod.impl.llama_c.ggml_tensor = &.{},
    v_rot_il: []?*mod.impl.llama_c.ggml_tensor = &.{},

    debug: c_int = 0,
    swa_type: mod.hparams.SwaType = .none,

    /// One context and buffer per buffer type, in the buffer types' name order.
    ctxs_bufs: mod.memory.Bufs,

    v_heads: std.ArrayList(u32) = .empty,
    other: ?*KvCache = null,
    shared: *Shared,

    seq_to_stream: std.ArrayList(u32) = .empty,
    sc_info: StreamCopyInfo = .{},

    layers: std.ArrayList(KvLayer) = .empty,
    /// `map_layer_ids`: a model layer to its index in `layers`.
    map_layer_ids: std.AutoHashMapUnmanaged(i32, i32) = .empty,

    fn cells(self: *const KvCache) []mod.kv_cells.KvCells {
        return self.shared.cells.items;
    }

    /// Ports the constructor of `llama_kv_cache` (llama-kv-cache.cpp:65
    /// @1579b0254) at its defaults `name_tag = ""`, `is_indexer = false`.
    ///
    /// Parameters mirror the C++'s; `filter`, `reuse` and `share` may be
    /// empty.
    ///
    /// Return: the cache, the caller's to `destroy`, or `error.Thrown`.
    pub fn create(
        model: *const mod.model.Model,
        no_alloc: bool,
        hparams: *const mod.hparams.Hparams,
        type_k: mod.impl.llama_c.enum_ggml_type,
        type_v: mod.impl.llama_c.enum_ggml_type,
        v_trans: bool,
        offload: bool,
        unified: bool,
        kv_size_: u32,
        n_seq_max: u32,
        n_swa: u32,
        swa_type: mod.hparams.SwaType,
        mem_other: ?*KvCache,
        filter: mod.memory.LayerFilter,
        reuse: mod.memory.LayerMap,
        share: mod.memory.LayerMap,
        exc: *mod.impl.Exception,
    ) mod.impl.Thrown!*KvCache {
        return createTagged(model, no_alloc, hparams, type_k, type_v, v_trans, offload, unified, kv_size_, n_seq_max, n_swa, swa_type, mem_other, filter, reuse, share, "", false, exc);
    }

    /// Ports the constructor of `llama_kv_cache` (llama-kv-cache.cpp:65
    /// @1579b0254) with its `name_tag` and `is_indexer`: a model can hold
    /// more than one cache, so the tag keeps the tensor names unique
    /// (`cache_<tag>k_l<il>`); an indexer cache's keys are rotated with
    /// the indexer RoPE parameters.
    ///
    /// Return: the cache, the caller's to `destroy`, or `error.Thrown`.
    pub fn createTagged(
        model: *const mod.model.Model,
        no_alloc: bool,
        hparams: *const mod.hparams.Hparams,
        type_k: mod.impl.llama_c.enum_ggml_type,
        type_v: mod.impl.llama_c.enum_ggml_type,
        v_trans: bool,
        offload: bool,
        unified: bool,
        kv_size_: u32,
        n_seq_max: u32,
        n_swa: u32,
        swa_type: mod.hparams.SwaType,
        mem_other: ?*KvCache,
        filter: mod.memory.LayerFilter,
        reuse: mod.memory.LayerMap,
        share: mod.memory.LayerMap,
        name_tag: [*:0]const u8,
        is_indexer: bool,
        exc: *mod.impl.Exception,
    ) mod.impl.Thrown!*KvCache {
        const func = "llama_kv_cache";
        var kv_size = kv_size_;
        const self = std.heap.c_allocator.create(KvCache) catch oom();
        self.* = .{
            .model = model,
            .hparams = hparams,
            .v_trans = v_trans,
            .n_seq_max = n_seq_max,
            .n_stream = if (unified) 1 else n_seq_max,
            .n_swa = n_swa,
            .is_indexer = is_indexer,
            .attn_rot_bufs = .{ .no_alloc = no_alloc },
            .swa_type = swa_type,
            .ctxs_bufs = .{ .no_alloc = no_alloc },
            .other = mem_other,
            .shared = undefined,
        };
        if (mem_other) |o| {
            o.shared.refs += 1;
            self.shared = o.shared;
        } else {
            self.shared = std.heap.c_allocator.create(Shared) catch oom();
            self.shared.* = .{};
        }
        errdefer self.destroy();

        // Shared cells view the source's tensors, so their count follows
        // the source's allocation.
        if (self.other) |o| {
            const size_other = o.getSize();
            if (kv_size != size_other) {
                mod.impl.logWarn("%s: kv_size = %u overridden to %u to match the shared source cache\n", .{ func, kv_size, size_other });
                kv_size = size_other;
            }
        }

        const n_layer = hparams.n_layer_all;
        const n_stream = self.n_stream;

        // One context per buffer type, ordered by the buffer type's name.
        var ctx_map: std.ArrayList(struct { buft: mod.impl.llama_c.ggml_backend_buffer_type_t, ctx: *mod.impl.llama_c.ggml_context }) = .empty;
        // The contexts not yet handed to `ctxs_bufs` are freed with the map,
        // as the C++'s `ggml_context_ptr`s are.
        var n_moved: usize = 0;
        defer {
            for (ctx_map.items[n_moved..]) |e| mod.impl.llama_c.ggml_free(e.ctx);
            ctx_map.deinit(std.heap.c_allocator);
        }

        mod.impl.assert(n_stream == 1 or n_stream == n_seq_max, "llama-kv-cache.cpp", 135, "n_stream == 1 || n_stream == n_seq_max");

        self.v_heads.appendNTimes(std.heap.c_allocator, 0, n_stream) catch oom();

        // A viewing cache shares the source's cells; the C++ resizes them
        // through the shared vector all the same.
        const old_len = self.shared.cells.items.len;
        if (n_stream < old_len) {
            for (self.shared.cells.items[n_stream..]) |*cl| cl.deinit();
        }
        self.shared.cells.resize(std.heap.c_allocator, n_stream) catch oom();
        if (n_stream > old_len) {
            for (self.shared.cells.items[old_len..]) |*cl| cl.* = .{};
        }
        for (self.shared.cells.items) |*cl| cl.resize(kv_size);

        // By default, every sequence maps to stream 0.
        self.seq_to_stream.appendNTimes(std.heap.c_allocator, 0, mod.cparams.max_seq) catch oom();
        if (n_stream > 1) {
            self.seq_to_stream.shrinkRetainingCapacity(n_stream);
            for (self.seq_to_stream.items, 0..) |*s, i| s.* = @intCast(i);
        }

        // [TAG_V_CACHE_VARIABLE]
        if (v_trans and hparams.isNEmbdVGqaVariable()) {
            mod.impl.logWarn("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n", .{ func, hparams.nEmbdVGqaMax() });
        }

        const is_mla = hparams.isMla();

        var il: u32 = 0;
        while (il < n_layer) : (il += 1) {
            if (!hparams.hasKv(il)) {
                mod.impl.logDebug("%s: layer %3d: does not have KV cache\n", .{ func, il });
                continue;
            }
            if (filter.func != null and !filter.call(@intCast(il))) {
                mod.impl.logDebug("%s: layer %3d: filtered\n", .{ func, il });
                continue;
            }
            if (share.func != null and self.other != null) {
                const il_share = share.call(@intCast(il));
                if (il_share >= 0) {
                    const o = self.other.?;
                    // `map_layer_ids[il_share]` is `operator[]`: a layer the
                    // other cache lacks is inserted as 0, and layer 0 shared.
                    const slot = o.map_layer_ids.getOrPut(std.heap.c_allocator, il_share) catch oom();
                    if (!slot.found_existing) slot.value_ptr.* = 0;
                    const layer_share = o.layers.items[@intCast(slot.value_ptr.*)];
                    mod.impl.logWarn("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", .{ func, il, il_share, layer_share.k.data, if (layer_share.v) |v| v.data else null });
                    self.map_layer_ids.put(std.heap.c_allocator, @intCast(il), @intCast(self.layers.items.len)) catch oom();
                    var copy: KvLayer = .{ .il = il, .k = layer_share.k, .v = layer_share.v, .k_scale = layer_share.k_scale, .v_scale = layer_share.v_scale };
                    copy.k_stream.appendSlice(std.heap.c_allocator, layer_share.k_stream.items) catch oom();
                    copy.v_stream.appendSlice(std.heap.c_allocator, layer_share.v_stream.items) catch oom();
                    self.layers.append(std.heap.c_allocator, copy) catch oom();
                    continue;
                }
            }

            const hk: i32 = @intCast(hparams.nEmbdHeadK(il));
            if (self.n_embd_head_k_all == 0) {
                self.n_embd_head_k_all = hk;
            } else if (self.n_embd_head_k_all > 0 and self.n_embd_head_k_all != hk) {
                self.n_embd_head_k_all = -1;
            }
            if (!is_mla) {
                const hv: i32 = @intCast(hparams.nEmbdHeadV(il));
                if (self.n_embd_head_v_all == 0) {
                    self.n_embd_head_v_all = hv;
                } else if (self.n_embd_head_v_all > 0 and self.n_embd_head_v_all != hv) {
                    self.n_embd_head_v_all = -1;
                }
            }

            // [TAG_V_CACHE_VARIABLE]
            const n_embd_k_gqa: i64 = hparams.nEmbdKGqa(il);
            const n_embd_v_gqa: i64 = if (!v_trans) hparams.nEmbdVGqa(il) else hparams.nEmbdVGqaMax();

            var dev_name: [*:0]const u8 = "CPU";
            var buft = mod.impl.llama_c.ggml_backend_cpu_buffer_type();
            if (offload) {
                const dev = model.devLayer(il);
                buft = mod.impl.llama_c.ggml_backend_dev_buffer_type(dev);
                dev_name = mod.impl.llama_c.ggml_backend_dev_name(dev);
            }

            mod.impl.logDebug("%s: layer %3d: dev = %s\n", .{ func, il, dev_name });

            const ctx = ctxForBuft(&ctx_map, buft, n_stream, n_layer) orelse
                return exc.throw(.runtime_error, "failed to create ggml context for kv cache", .{});

            const has_v = !is_mla;
            const k = mod.impl.llama_c.ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream);
            const v: ?*mod.impl.llama_c.ggml_tensor = if (has_v) mod.impl.llama_c.ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) else null;

            _ = mod.impl.llama_c.ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
            if (v) |t| _ = mod.impl.llama_c.ggml_format_name(t, "cache_%sv_l%d", name_tag, il);

            var layer: KvLayer = .{ .il = il, .k = k, .v = v, .k_scale = model.layers[il].k_cache_s, .v_scale = model.layers[il].v_cache_s };
            var s: u32 = 0;
            while (s < n_stream) : (s += 1) {
                layer.k_stream.append(std.heap.c_allocator, mod.impl.llama_c.ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k.*.nb[1], s * k.*.nb[2])) catch oom();
                layer.v_stream.append(std.heap.c_allocator, if (v) |t| mod.impl.llama_c.ggml_view_2d(ctx, t, n_embd_v_gqa, kv_size, t.*.nb[1], s * t.*.nb[2]) else null) catch oom();
            }

            self.map_layer_ids.put(std.heap.c_allocator, @intCast(il), @intCast(self.layers.items.len)) catch oom();
            self.layers.append(std.heap.c_allocator, layer) catch oom();
        }

        if (reuse.func != null) {
            mod.impl.logDebug("%s: reusing layers:\n", .{func});
            il = 0;
            while (il < n_layer) : (il += 1) {
                const il_reuse = reuse.call(@intCast(il));
                if (il_reuse < 0) {
                    mod.impl.logDebug("%s: - layer %3d: no reuse\n", .{ func, il });
                    continue;
                }
                if (filter.func != null and !filter.call(@intCast(il))) {
                    mod.impl.logDebug("%s: - layer %3d: filtered\n", .{ func, il });
                    continue;
                }
                mod.impl.assert(self.map_layer_ids.contains(il_reuse), "llama-kv-cache.cpp", 268, "map_layer_ids.find(il_reuse) != map_layer_ids.end()");
                self.map_layer_ids.put(std.heap.c_allocator, @intCast(il), self.map_layer_ids.get(il_reuse).?) catch oom();
                mod.impl.logDebug("%s: - layer %3d: reuse layer %d, is_swa = %d\n", .{ func, il, il_reuse, @as(c_int, @intFromBool(hparams.isSwa(il))) });
            }
        }

        // Allocate the tensors and clear the buffers, so the padding holds
        // no NaNs.
        for (ctx_map.items) |e| {
            const buf = try self.ctxs_bufs.emplace(e.ctx, e.buft, "kv cache", exc);
            n_moved += 1;
            mod.impl.logInfo("%s: %10s KV buffer size = %8.2f MiB\n", .{ func, mod.impl.llama_c.ggml_backend_buffer_name(buf), @as(f64, @floatFromInt(mod.impl.llama_c.ggml_backend_buffer_get_size(buf))) / 1024.0 / 1024.0 });
        }

        {
            const memory_size_k = self.sizeKBytes();
            const memory_size_v = self.sizeVBytes();
            mod.impl.logInfo("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", .{
                func,
                @as(f64, @as(f32, @floatFromInt(memory_size_k + memory_size_v)) / (1024.0 * 1024.0)),
                kv_size,
                @as(c_int, @intCast(self.layers.items.len)),
                n_seq_max,
                n_stream,
                mod.impl.llama_c.ggml_type_name(type_k),
                @as(f64, @as(f32, @floatFromInt(memory_size_k)) / (1024.0 * 1024.0)),
                mod.impl.llama_c.ggml_type_name(type_v),
                @as(f64, @as(f32, @floatFromInt(memory_size_v)) / (1024.0 * 1024.0)),
            });
        }

        // [TAG_KV_CACHE_SHARE_CELLS]
        if (self.other) |o| {
            self.n_embd_head_k_all = o.n_embd_head_k_all;
            self.n_embd_head_v_all = o.n_embd_head_v_all;
            self.n_rot_k = o.n_rot_k;
            self.n_rot_v = o.n_rot_v;
        } else {
            // two knobs turn the same thing off: the environment variable,
            // for the whole process, and the model setting, for the contexts
            // of one model (see `llama_model_set_attn_rot`)
            const env_rot_disable = stdlib.env.getenv("LLAMA_ATTN_ROT_DISABLE");

            const attn_rot_disable = !model.attn_rot or (if (env_rot_disable) |v| stdlib.num.atoiC(v) != 0 else false);
            if (attn_rot_disable) {
                mod.impl.logInfo("%s: attention rotation force disabled (%s)\n", .{ func, @as([*:0]const u8, if (model.attn_rot) "LLAMA_ATTN_ROT_DISABLE" else "llama_model_set_attn_rot") });
            }

            var attn_rot_k = !attn_rot_disable and self.n_embd_head_k_all > 0 and mod.impl.llama_c.ggml_is_quantized(type_k) and hparams.nEmbdHeadK(0) % 64 == 0;

            // always create Hadamard rotation tensors for lightning indexer keys
            if (model.lidKHdmd() and hparams.n_embd_head_k_full == hparams.indexer_head_size) {
                attn_rot_k = true;
            }

            const attn_rot_v = !attn_rot_disable and self.n_embd_head_v_all > 0 and mod.impl.llama_c.ggml_is_quantized(type_v) and hparams.nEmbdHeadV(0) % 64 == 0;

            if (attn_rot_k) {
                // the C++'s TODO: is the smallest rotation better for K too?
                self.n_rot_k = 64;
                const all: u32 = @bitCast(self.n_embd_head_k_all);
                while (all % (2 *% self.n_rot_k) == 0) self.n_rot_k *%= 2;
            }
            if (attn_rot_v) {
                // the smallest rotation for V
                self.n_rot_v = 64;
            }
        }

        mod.impl.logInfo("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", .{ func, self.n_rot_k, self.n_embd_head_k_all });
        mod.impl.logInfo("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", .{ func, self.n_rot_v, self.n_embd_head_v_all });

        // Precompute the Hadamard matrices, in host memory.
        if (self.n_rot_k != 0 or self.n_rot_v != 0) {
            var n: i64 = 64;
            while (n <= @max(self.n_embd_head_k_all, self.n_embd_head_v_all)) : (n *= 2) {
                const nn: usize = @intCast(n);
                const data = std.heap.c_allocator.alloc(f32, nn * nn) catch oom();
                @memset(data, 0);
                genHadamard(data, nn);
                self.attn_rot_hadamard.put(std.heap.c_allocator, n, data) catch oom();
            }
        }

        try self.initRotation(name_tag, exc);

        if (stdlib.env.getenv("LLAMA_KV_CACHE_DEBUG")) |v| self.debug = stdlib.num.atoiC(v);
        return self;
    }

    /// Ports `llama_kv_cache`'s `init_rotation` (llama-kv-cache.cpp:376
    /// @1579b0254): a copy of each rotation in a buffer of the type its
    /// layer's cache lives in, so no rotation travels host to device per
    /// graph. Also builds `k_rot_il` and `v_rot_il`, which `get_k_rot` and
    /// `get_v_rot` return.
    ///
    /// Return: nothing, or `error.Thrown`.
    fn initRotation(self: *KvCache, name_tag: [*:0]const u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        defer self.buildRotIndex();

        if (!(self.n_rot_k != 0 or self.n_rot_v != 0) or self.layers.items.len == 0) {
            return;
        }

        // The C++'s `std::map` keyed by the buffer type's address.
        var ctx_map: std.ArrayList(struct { buft: mod.impl.llama_c.ggml_backend_buffer_type_t, ctx: *mod.impl.llama_c.ggml_context }) = .empty;
        var n_moved: usize = 0;
        defer {
            for (ctx_map.items[n_moved..]) |e| mod.impl.llama_c.ggml_free(e.ctx);
            ctx_map.deinit(std.heap.c_allocator);
        }

        for (self.layers.items) |*layer| {
            for ([_]bool{ true, false }) |is_k| {
                const n_rot = if (is_k) self.n_rot_k else self.n_rot_v;
                const cache: ?*mod.impl.llama_c.ggml_tensor = if (is_k) layer.k else layer.v;
                if (n_rot == 0 or cache == null) {
                    continue;
                }

                const buft = mod.impl.llama_c.ggml_backend_buffer_get_type(cache.?.buffer);
                var pos: usize = 0;
                while (pos < ctx_map.items.len and @intFromPtr(ctx_map.items[pos].buft) < @intFromPtr(buft)) pos += 1;
                if (pos == ctx_map.items.len or ctx_map.items[pos].buft != buft) {
                    const ctx = mod.impl.llama_c.ggml_init(.{
                        .mem_size = 2 * self.layers.items.len * mod.impl.llama_c.ggml_tensor_overhead(),
                        .mem_buffer = null,
                        .no_alloc = true,
                    }) orelse return exc.throw(.runtime_error, "failed to create ggml context for rotation matrices", .{});
                    ctx_map.insert(std.heap.c_allocator, pos, .{ .buft = buft, .ctx = ctx }) catch oom();
                }
                const ctx = ctx_map.items[pos].ctx;

                const rot = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_F32, n_rot, n_rot);
                _ = mod.impl.llama_c.ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, @as([*:0]const u8, if (is_k) "k" else "v"), layer.il);
                if (is_k) layer.k_rot = rot else layer.v_rot = rot;
            }
        }

        for (ctx_map.items) |e| {
            const buf = try self.attn_rot_bufs.emplace(e.ctx, e.buft, "rotation matrices", exc);
            n_moved += 1;
            mod.impl.llama_c.ggml_backend_buffer_set_usage(buf, mod.impl.llama_c.GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            mod.impl.logInfo("%s: %10s rotation buffer size = %8.2f MiB\n", .{ "init_rotation", mod.impl.llama_c.ggml_backend_buffer_name(buf), @as(f64, @floatFromInt(mod.impl.llama_c.ggml_backend_buffer_get_size(buf))) / 1024.0 / 1024.0 });
        }

        if (!self.attn_rot_bufs.no_alloc) {
            for (self.layers.items) |*layer| {
                for ([_]?*mod.impl.llama_c.ggml_tensor{ layer.k_rot, layer.v_rot }) |t_| {
                    if (t_) |t| {
                        // `attn_rot_hadamard.at()`: every rotation size was precomputed.
                        const m = self.attn_rot_hadamard.get(t.ne[0]).?;
                        mod.impl.llama_c.ggml_backend_tensor_set(t, m.ptr, 0, mod.impl.llama_c.ggml_nbytes(t));
                    }
                }
            }
        }
    }

    fn buildRotIndex(self: *KvCache) void {
        const n_layer = self.hparams.n_layer_all;
        self.k_rot_il = std.heap.c_allocator.alloc(?*mod.impl.llama_c.ggml_tensor, n_layer) catch oom();
        self.v_rot_il = std.heap.c_allocator.alloc(?*mod.impl.llama_c.ggml_tensor, n_layer) catch oom();
        @memset(self.k_rot_il, null);
        @memset(self.v_rot_il, null);
        var it = self.map_layer_ids.iterator();
        while (it.next()) |e| {
            const il: usize = @intCast(e.key_ptr.*);
            const layer = &self.layers.items[@intCast(e.value_ptr.*)];
            self.k_rot_il[il] = layer.k_rot;
            self.v_rot_il[il] = layer.v_rot;
        }
    }

    fn ctxForBuft(map: anytype, buft: mod.impl.llama_c.ggml_backend_buffer_type_t, n_stream: u32, n_layer: u32) ?*mod.impl.llama_c.ggml_context {
        const name = std.mem.span(mod.impl.llama_c.ggml_backend_buft_name(buft));
        var pos: usize = 0;
        while (pos < map.items.len) : (pos += 1) {
            const order = std.mem.order(u8, std.mem.span(mod.impl.llama_c.ggml_backend_buft_name(map.items[pos].buft)), name);
            if (order == .eq) return map.items[pos].ctx;
            if (order == .gt) break;
        }
        const ctx = mod.impl.llama_c.ggml_init(.{
            .mem_size = 2 * (1 + @as(usize, n_stream)) * n_layer * mod.impl.llama_c.ggml_tensor_overhead(),
            .mem_buffer = null,
            .no_alloc = true,
        }) orelse return null;
        map.insert(std.heap.c_allocator, pos, .{ .buft = buft, .ctx = ctx }) catch oom();
        return ctx;
    }

    /// Frees the cache: its buffers, and the cells when it was their last
    /// holder.
    ///
    /// Return: nothing.
    pub fn destroy(self: *KvCache) void {
        self.ctxs_bufs.deinit();
        self.attn_rot_bufs.deinit();
        if (self.k_rot_il.len != 0) std.heap.c_allocator.free(self.k_rot_il);
        if (self.v_rot_il.len != 0) std.heap.c_allocator.free(self.v_rot_il);
        var it = self.attn_rot_hadamard.valueIterator();
        while (it.next()) |v| std.heap.c_allocator.free(v.*);
        self.attn_rot_hadamard.deinit(std.heap.c_allocator);
        self.v_heads.deinit(std.heap.c_allocator);
        self.shared.refs -= 1;
        if (self.shared.refs == 0) {
            for (self.shared.cells.items) |*cl| cl.deinit();
            self.shared.cells.deinit(std.heap.c_allocator);
            std.heap.c_allocator.destroy(self.shared);
        }
        self.seq_to_stream.deinit(std.heap.c_allocator);
        self.sc_info.deinit();
        for (self.layers.items) |*l| {
            l.k_stream.deinit(std.heap.c_allocator);
            l.v_stream.deinit(std.heap.c_allocator);
        }
        self.layers.deinit(std.heap.c_allocator);
        self.map_layer_ids.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `llama_kv_cache`'s `clear` (llama-kv-cache.cpp:424 @1579b0254).
    pub fn clear(self: *KvCache, data: bool) void {
        for (0..self.n_stream) |s| {
            self.cells()[s].reset();
            self.v_heads.items[s] = 0;
        }
        if (data) {
            for (self.ctxs_bufs.bufs.items) |e| mod.impl.llama_c.ggml_backend_buffer_clear(e.buf, 0);
        }
    }

    /// Ports `llama_kv_cache`'s `seq_rm` (llama-kv-cache.cpp:437 @1579b0254).
    pub fn seqRm(self: *KvCache, seq_id: i32, p0_: i32, p1_: i32) bool {
        // [TAG_KV_CACHE_SHARE_CELLS]
        if (self.other != null) return true;

        mod.impl.assert(seq_id == -1 or (seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len), "llama-kv-cache.cpp", 444, "seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size())");

        const p0 = if (p0_ < 0) 0 else p0_;
        const p1 = if (p1_ < 0) std.math.maxInt(i32) else p1_;

        if (seq_id >= 0) {
            const strm = self.seq_to_stream.items[@intCast(seq_id)];
            const cl = &self.cells()[strm];
            const head = &self.v_heads.items[strm];
            const new_head: u32 = cl.seqRmRange(seq_id, p0, p1);
            // A freed slot is where the next search starts.
            if (new_head != cl.size() and new_head < head.*) head.* = new_head;
        } else {
            // Match any sequence.
            for (0..self.n_stream) |s| {
                const cl = &self.cells()[s];
                const head = &self.v_heads.items[s];
                var new_head: u32 = cl.size();
                for (0..cl.size()) |i_| {
                    const i: u32 = @intCast(i_);
                    if (!cl.posIn(i, p0, p1)) continue;
                    cl.rm(i);
                    if (new_head == cl.size()) new_head = i;
                }
                if (new_head != cl.size() and new_head < head.*) head.* = new_head;
            }
        }
        return true;
    }

    /// Ports `llama_kv_cache`'s `seq_cp` (llama-kv-cache.cpp:494 @1579b0254).
    pub fn seqCp(self: *KvCache, seq_id_src: i32, seq_id_dst: i32, p0_: i32, p1_: i32) void {
        if (self.other != null) return;

        mod.impl.assert(seq_id_src >= 0 and @as(usize, @intCast(seq_id_src)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 500, "seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size()");
        mod.impl.assert(seq_id_dst >= 0 and @as(usize, @intCast(seq_id_dst)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 501, "seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size()");

        const s0 = self.seq_to_stream.items[@intCast(seq_id_src)];
        const s1 = self.seq_to_stream.items[@intCast(seq_id_dst)];

        if (s0 == s1) {
            // In the same stream only the metadata changes.
            const cl = &self.cells()[s0];
            if (seq_id_src == seq_id_dst) return;
            const p0 = if (p0_ < 0) 0 else p0_;
            const p1 = if (p1_ < 0) std.math.maxInt(i32) else p1_;
            for (0..cl.size()) |i_| {
                const i: u32 = @intCast(i_);
                if (!cl.posIn(i, p0, p1)) continue;
                if (cl.seqHas(i, seq_id_src)) cl.seqAdd(i, seq_id_dst);
            }
            return;
        }

        // A copy across streams copies the buffer data too.
        var is_full = true;
        const size: i32 = @intCast(self.getSize());
        if (p0_ > 0 and p0_ + 1 < size) is_full = false;
        if (p1_ > 0 and p1_ + 1 < size) is_full = false;
        mod.impl.assert(is_full, "llama-kv-cache.cpp", 549, "is_full && \"seq_cp() is only supported for full KV buffers\"");

        // The buffer copy happens on the next update.
        self.sc_info.ssrc.append(std.heap.c_allocator, s0) catch oom();
        self.sc_info.sdst.append(std.heap.c_allocator, s1) catch oom();

        const src = &self.cells()[s0];
        const dst = &self.cells()[s1];
        dst.reset();
        for (0..src.size()) |i_| {
            const i: u32 = @intCast(i_);
            if (src.seqHas(i, seq_id_src)) {
                var pos = src.posGet(i);
                const shift = src.getShift(i);
                const ext = src.extGet(i);
                if (shift != 0) {
                    pos -= shift;
                    std.debug.assert(pos >= 0);
                }
                dst.posSet(i, pos);
                dst.seqAdd(i, seq_id_dst);
                if (shift != 0) _ = dst.posAdd(i, shift);
                dst.extSet(i, ext);
            }
        }
        self.v_heads.items[s1] = self.v_heads.items[s0];
    }

    /// Ports `llama_kv_cache`'s `seq_keep` (llama-kv-cache.cpp:586 @1579b0254).
    pub fn seqKeep(self: *KvCache, seq_id: i32) void {
        if (self.other != null) return;
        mod.impl.assert(seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 592, "seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()");
        const strm = self.seq_to_stream.items[@intCast(seq_id)];
        const cl = &self.cells()[strm];
        const head = &self.v_heads.items[strm];
        var new_head: u32 = cl.size();
        for (0..cl.size()) |i_| {
            const i: u32 = @intCast(i_);
            if (cl.seqKeep(i, seq_id)) {
                if (new_head == cl.size()) new_head = i;
            }
        }
        if (new_head != cl.size() and new_head < head.*) head.* = new_head;
    }

    /// Ports `llama_kv_cache`'s `seq_add` (llama-kv-cache.cpp:613 @1579b0254).
    pub fn seqAdd(self: *KvCache, seq_id: i32, p0_: i32, p1_: i32, shift: i32) void {
        if (self.other != null) return;
        mod.impl.assert(seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 619, "seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()");
        mod.impl.assert(self.hparams.nPosPerEmbd() == 1, "llama-kv-cache.cpp", 620, "hparams.n_pos_per_embd() == 1 && \"seq_add() is only supported for n_pos_per_embd() == 1\"");

        const strm = self.seq_to_stream.items[@intCast(seq_id)];
        const cl = &self.cells()[strm];
        const head = &self.v_heads.items[strm];

        if (shift == 0) return;

        var new_head: u32 = cl.size();
        const p0 = if (p0_ < 0) 0 else p0_;
        const p1 = if (p1_ < 0) std.math.maxInt(i32) else p1_;

        // No range: return before looping over every cell.
        if (p0 == p1) return;

        for (0..cl.size()) |i_| {
            const i: u32 = @intCast(i_);
            if (!cl.posIn(i, p0, p1)) continue;
            if (cl.seqHas(i, seq_id)) {
                if (cl.posAdd(i, shift)) {
                    if (new_head == cl.size()) new_head = i;
                }
            }
        }
        // A freed slot is where the next search starts; else the beginning.
        head.* = if (new_head != cl.size()) new_head else 0;
    }

    /// Ports `llama_kv_cache`'s `seq_div` (llama-kv-cache.cpp:663 @1579b0254).
    pub fn seqDiv(self: *KvCache, seq_id: i32, p0_: i32, p1_: i32, d: c_int) void {
        if (self.other != null) return;
        mod.impl.assert(seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 669, "seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()");
        mod.impl.assert(self.hparams.nPosPerEmbd() == 1, "llama-kv-cache.cpp", 670, "hparams.n_pos_per_embd() == 1 && \"seq_div() is only supported for n_pos_per_embd() == 1\"");

        const cl = &self.cells()[self.seq_to_stream.items[@intCast(seq_id)]];
        if (d == 1) return;
        const p0 = if (p0_ < 0) 0 else p0_;
        const p1 = if (p1_ < 0) std.math.maxInt(i32) else p1_;
        if (p0 == p1) return;
        for (0..cl.size()) |i_| {
            const i: u32 = @intCast(i_);
            if (!cl.posIn(i, p0, p1)) continue;
            if (cl.seqHas(i, seq_id)) cl.posDiv(i, d);
        }
    }

    /// Ports `llama_kv_cache`'s `seq_pos_min` (llama-kv-cache.cpp:702 @1579b0254).
    pub fn seqPosMin(self: *const KvCache, seq_id: i32) i32 {
        if (self.other) |o| return o.seqPosMin(seq_id);
        mod.impl.assert(seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 708, "seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()");
        return self.cells()[self.seq_to_stream.items[@intCast(seq_id)]].seqPosMin(seq_id);
    }

    /// Ports `llama_kv_cache`'s `seq_pos_max` (llama-kv-cache.cpp:715 @1579b0254).
    pub fn seqPosMax(self: *const KvCache, seq_id: i32) i32 {
        if (self.other) |o| return o.seqPosMax(seq_id);
        mod.impl.assert(seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 721, "seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()");
        return self.cells()[self.seq_to_stream.items[@intCast(seq_id)]].seqPosMax(seq_id);
    }

    /// Ports `llama_kv_cache`'s `memory_breakdown` (llama-kv-cache.cpp:728
    /// @1579b0254): the KV buffers and the rotation buffers.
    pub fn memoryBreakdown(self: *const KvCache, out: *std.ArrayList(mod.memory.BuftSize)) void {
        self.ctxs_bufs.memoryBreakdown(out);
        self.attn_rot_bufs.memoryBreakdown(out);
    }

    /// Ports `llama_kv_cache`'s `init_batch` (llama-kv-cache.cpp:738 @1579b0254):
    /// split the batch and find a slot for every ubatch. With several
    /// streams and `embd_all` (every token an output, or non-causal
    /// attention), each sequence stays whole in one ubatch.
    pub fn initBatch(self: *KvCache, balloc: *mod.batch.BatchAllocr, n_ubatch: u32, embd_all: bool) *KvCacheContext {
        blk: {
            balloc.splitReset();
            var ubatches: std.ArrayList(mod.batch.Ubatch) = .empty;
            while (true) {
                const ub = if (self.n_stream == 1) balloc.splitSimple(n_ubatch) else if (embd_all) balloc.splitSeq(n_ubatch) else balloc.splitEqual(n_ubatch, true, 0);
                if (ub.n_tokens == 0) break;
                ubatches.append(std.heap.c_allocator, ub) catch oom();
            }
            if (balloc.getNUsed() < balloc.getNTokens()) {
                // No suitable split.
                releaseUbatches(&ubatches);
                break :blk;
            }
            const sinfos = self.prepare(ubatches.items) orelse {
                releaseUbatches(&ubatches);
                break :blk;
            };
            return KvCacheContext.createBatch(self, sinfos, ubatches);
        }
        return KvCacheContext.createStatus(.failed_prepare);
    }

    /// Ports `llama_kv_cache`'s `init_full` (llama-kv-cache.cpp:773 @1579b0254).
    pub fn initFull(self: *KvCache) *KvCacheContext {
        return KvCacheContext.createFull(self);
    }

    /// Ports `llama_kv_cache`'s `init_update` (llama-kv-cache.cpp:777 @1579b0254).
    pub fn initUpdate(self: *KvCache, lctx: *anyopaque, optimize: bool) *KvCacheContext {
        _ = optimize;
        const do_shift = self.getHasShift();
        const sc = self.sc_info;
        self.sc_info = .{};
        return KvCacheContext.createUpdate(self, lctx, do_shift, sc);
    }

    /// Ports `llama_kv_cache`'s `prepare` (llama-kv-cache.cpp:785 @1579b0254):
    /// place every ubatch in turn to find their slots, then put the cells
    /// back as they were.
    ///
    /// Return: the slots, the caller's; null when one does not fit.
    pub fn prepare(self: *KvCache, ubatches: []const mod.batch.Ubatch) ?std.ArrayList(SlotInfo) {
        var res: std.ArrayList(SlotInfo) = .empty;

        const State = struct {
            sinfo: SlotInfo,
            v_heads_old: std.ArrayList(u32),
            v_cells: std.ArrayList(mod.kv_cells.KvCells),
        };
        var states: std.ArrayList(State) = .empty;
        defer {
            for (states.items) |*st| {
                st.sinfo.deinit();
                st.v_heads_old.deinit(std.heap.c_allocator);
                for (st.v_cells.items) |*cl| cl.deinit();
                st.v_cells.deinit(std.heap.c_allocator);
            }
            states.deinit(std.heap.c_allocator);
        }

        var success = true;
        for (ubatches) |*ubatch| {
            // Only find a slot; do not modify the cells yet.
            var sinfo_new = self.findSlot(ubatch, false);
            if (sinfo_new.isEmpty()) {
                sinfo_new.deinit();
                success = false;
                break;
            }
            res.append(std.heap.c_allocator, sinfo_new) catch oom();

            // Remember the old state of the cells.
            var st: State = .{ .sinfo = sinfo_new.clone(), .v_heads_old = .empty, .v_cells = .empty };
            st.v_heads_old.appendSlice(std.heap.c_allocator, self.v_heads.items) catch oom();
            for (0..sinfo_new.nStream()) |s| {
                const cl = &self.cells()[@intCast(sinfo_new.strm.items[s])];
                st.v_cells.append(std.heap.c_allocator, cl.cpIdxs(sinfo_new.idxs.items[s].items)) catch oom();
            }
            states.append(std.heap.c_allocator, st) catch oom();

            // Now place the ubatch.
            self.applyUbatch(&sinfo_new, ubatch);
        }

        mod.impl.assert(states.items.len != 0 or !success, "llama-kv-cache.cpp", 829, "!states.empty() || !success");

        // Restore the cells, most recent first.
        var i = states.items.len;
        while (i > 0) {
            i -= 1;
            const st = &states.items[i];
            for (0..st.sinfo.nStream()) |s| {
                const strm: usize = @intCast(st.sinfo.strm.items[s]);
                self.cells()[strm].setIdxs(st.sinfo.idxs.items[s].items, &st.v_cells.items[s]);
                self.v_heads.items[strm] = st.v_heads_old.items[strm];
            }
        }

        if (!success) {
            for (res.items) |*si| si.deinit();
            res.deinit(std.heap.c_allocator);
            return null;
        }
        return res;
    }

    /// Ports `llama_kv_cache`'s `update` (llama-kv-cache.cpp:851 @1579b0254):
    /// pending stream copies, then a K-shift if positions moved.
    ///
    /// Return: whether a graph was computed.
    pub fn update(self: *KvCache, lctx_: *anyopaque, do_shift: bool, sc_info: *const StreamCopyInfo) bool {
        if (self.other != null) return true;
        const lctx: *mod.context.Context = @ptrCast(@alignCast(lctx_));
        var updated = false;
        const sched = lctx.getSched();

        if (!sc_info.empty()) {
            std.debug.assert(self.n_stream > 1);
            lctx.synchronize();
            for (sc_info.ssrc.items, sc_info.sdst.items) |ssrc, sdst| {
                std.debug.assert(ssrc < self.n_stream and sdst < self.n_stream and ssrc != sdst);
                mod.impl.logDebug("%s: copying KV buffer: stream %d to stream %d\n", .{ "update", ssrc, sdst });
                for (self.layers.items) |*layer| {
                    mod.impl.llama_c.ggml_backend_tensor_copy(layer.k_stream.items[ssrc], layer.k_stream.items[sdst]);
                    if (layer.v_stream.items[ssrc] != null) mod.impl.llama_c.ggml_backend_tensor_copy(layer.v_stream.items[ssrc], layer.v_stream.items[sdst]);
                }
            }
        }

        if (do_shift) {
            if (!self.getCanShift()) mod.impl.abort("llama-kv-cache.cpp", 893, "The current KV cache / model configuration does not support K-shift");
            mod.impl.logDebug("%s: applying K-shift\n", .{"update"});

            const has_rope = for (self.layers.items) |*layer| {
                if (self.hparams.hasRope(layer.il)) break true;
            } else false;
            if (self.hparams.rope_type != mod.impl.llama_c.LLAMA_ROPE_TYPE_NONE and has_rope) {
                mod.impl.llama_c.ggml_backend_sched_reset(sched);
                const res = lctx.getGfResReserve();
                res.reset();
                const gf = self.buildGraphShift(res, lctx);
                if (!mod.impl.llama_c.ggml_backend_sched_alloc_graph(sched, gf)) {
                    mod.impl.logError("%s: failed to allocate compute graph for K-shift\n", .{"update"});
                    return updated;
                }
                res.setInputs(null);
                if (lctx.graphCompute(gf, false) != mod.impl.llama_c.GGML_STATUS_SUCCESS) {
                    mod.impl.logError("%s: failed to compute K-shift\n", .{"update"});
                    return updated;
                }
                updated = true;
            }
            for (self.cells()[0..self.n_stream]) |*cl| cl.resetShift();
        }
        return updated;
    }

    /// Ports `llama_kv_cache`'s `find_slot` (llama-kv-cache.cpp:935 @1579b0254).
    ///
    /// Return: the slot; empty when the ubatch does not fit.
    pub fn findSlot(self: *const KvCache, ubatch: *const mod.batch.Ubatch, cont: bool) SlotInfo {
        if (self.debug > 0) self.debugCells(ubatch);

        var n_tokens: u32 = ubatch.n_tokens;
        var n_seqs: u32 = 1;
        if (self.n_stream > 1) {
            mod.impl.assert(n_tokens % ubatch.n_seqs_unq == 0, "llama-kv-cache.cpp", 1007, "n_tokens % ubatch.n_seqs_unq == 0");
            n_seqs = ubatch.n_seqs_unq;
            n_tokens = n_tokens / n_seqs;
        }

        var res: SlotInfo = .{ .s0 = mod.cparams.max_seq, .s1 = 0 };
        res.resize(n_seqs);

        for (0..n_seqs) |s| {
            const seq_id = ubatch.seq_id_unq[s];
            if (self.n_stream > 1) {
                mod.impl.assert(ubatch.n_seq_id[s * n_tokens] == 1, "llama-kv-cache.cpp", 1026, "ubatch.n_seq_id[s*n_tokens]    == 1");
                mod.impl.assert(ubatch.seq_id[s * n_tokens][0] == seq_id, "llama-kv-cache.cpp", 1027, "ubatch.seq_id  [s*n_tokens][0] == seq_id");
            }
            const strm = self.seq_to_stream.items[@intCast(seq_id)];
            res.s0 = @min(res.s0, strm);
            res.s1 = @max(res.s1, strm);
            res.strm.items[s] = @intCast(strm);
            res.idxs.items[s].ensureTotalCapacity(std.heap.c_allocator, n_tokens) catch oom();

            const cl = &self.cells()[strm];
            var head_cur = self.v_heads.items[strm];

            // With enough unused cells before the head, search from the start.
            if (head_cur > cl.getUsed() + 2 * n_tokens) head_cur = 0;

            if (n_tokens > cl.size()) {
                mod.impl.logError("%s: n_tokens = %d > size = %u\n", .{ "find_slot", n_tokens, cl.size() });
                res.deinit();
                return .{};
            }

            var n_tested: u32 = 0;
            // A continuous slot tests all tokens from the head; otherwise one by one.
            const n_test: u32 = if (cont) n_tokens else 1;

            while (true) {
                if (head_cur + n_test > cl.size()) {
                    n_tested += cl.size() - head_cur;
                    head_cur = 0;
                    continue;
                }
                for (0..n_test) |_| {
                    const idx = head_cur;
                    head_cur += 1;
                    n_tested += 1;

                    // A cell is usable when empty, or held by one sequence
                    // whose SWA masks it, or shared by several sequences
                    // (e.g. after llama_memory_seq_cp in a unified cache)
                    // and masked by the SWA of all of them.
                    var can_use = cl.isEmpty(idx);
                    if (!can_use and cl.seqCount(idx) == 1) {
                        const pos_cell = cl.posGet(idx);
                        const seq_id_cell = cl.seqGet(idx);
                        if (mod.hparams.Hparams.isMaskedSwa(self.n_swa, self.swa_type, pos_cell, cl.seqPosMax(seq_id_cell) + 1)) can_use = true;
                    } else if (!can_use and self.n_swa > 0 and self.swa_type != .none) {
                        const pos_cell = cl.posGet(idx);
                        const seq_set = cl.seqGetAll(idx);

                        // SWA mask
                        can_use = true;

                        var seq_id_cell: u32 = 0;
                        while (seq_id_cell < mod.cparams.max_seq) : (seq_id_cell += 1) {
                            if (seq_set.isSet(seq_id_cell) and
                                !mod.hparams.Hparams.isMaskedSwa(self.n_swa, self.swa_type, pos_cell, cl.seqPosMax(@intCast(seq_id_cell)) + 1))
                            {
                                can_use = false;
                                break;
                            }
                        }
                    }
                    if (can_use) {
                        res.idxs.items[s].append(std.heap.c_allocator, idx) catch oom();
                    } else if (cont) {
                        break;
                    }
                }
                if (res.idxs.items[s].items.len == n_tokens) break;
                if (cont) res.idxs.items[s].clearRetainingCapacity();
                if (n_tested >= cl.size()) {
                    res.deinit();
                    return .{};
                }
            }
            // No suitable slot.
            if (res.idxs.items[s].items.len < n_tokens) {
                res.deinit();
                return .{};
            }
        }
        std.debug.assert(res.s1 >= res.s0);
        return res;
    }

    fn debugCells(self: *const KvCache, ubatch: *const mod.batch.Ubatch) void {
        var ss: std.ArrayList(u8) = .empty;
        defer ss.deinit(std.heap.c_allocator);
        for (0..ubatch.n_seqs_unq) |s| {
            const seq_id = ubatch.seq_id_unq[s];
            const stream_id = self.seq_to_stream.items[@intCast(seq_id)];
            const cl = &self.cells()[stream_id];
            const head_cur = self.v_heads.items[stream_id];

            mod.impl.logDebug("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n", .{
                "find_slot", stream_id, cl.usedMaxP1(), cl.getUsed(), head_cur, self.getSize(), self.n_swa,
            });

            if ((self.debug == 2 and self.n_swa > 0) or self.debug > 2) {
                ss.clearRetainingCapacity();
                for (0..cl.size()) |i_| {
                    const i: u32 = @intCast(i_);
                    if (cl.isEmpty(i)) {
                        ss.append(std.heap.c_allocator, '.') catch oom();
                    } else if (cl.seqCount(i) == 1) {
                        ss.print(std.heap.c_allocator, "{d}", .{cl.seqGet(i)}) catch oom();
                    } else {
                        ss.append(std.heap.c_allocator, 'M') catch oom();
                    }
                    if (i % 256 == 255) ss.appendSlice(std.heap.c_allocator, " *\n") catch oom();
                }
                ss.append(std.heap.c_allocator, 0) catch oom();
                mod.impl.logDebug("\n%s\n", .{@as([*:0]const u8, @ptrCast(ss.items.ptr))});
            }

            if ((self.debug == 2 and self.n_swa > 0) or self.debug > 2) {
                ss.clearRetainingCapacity();
                for (0..cl.size()) |i_| {
                    const i: u32 = @intCast(i_);
                    const start = ss.items.len;
                    if (cl.isEmpty(i)) {
                        ss.append(std.heap.c_allocator, '.') catch oom();
                    } else {
                        ss.print(std.heap.c_allocator, "{d}", .{cl.posGet(i)}) catch oom();
                    }
                    const n = ss.items.len - start;
                    if (n < 5) ss.appendNTimes(std.heap.c_allocator, ' ', 5 - n) catch oom();
                    if (i % 256 == 255) ss.appendSlice(std.heap.c_allocator, " *") catch oom();
                    if (i % 64 == 63) ss.append(std.heap.c_allocator, '\n') catch oom();
                }
                ss.append(std.heap.c_allocator, 0) catch oom();
                mod.impl.logDebug("\n%s\n", .{@as([*:0]const u8, @ptrCast(ss.items.ptr))});
            }

            for (0..mod.cparams.max_seq) |sq| {
                const sid: i32 = @intCast(sq);
                if (cl.seqPosMin(sid) < 0) continue;
                mod.impl.logDebug("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", .{ "find_slot", stream_id, sid, cl.seqPosMin(sid), sid, cl.seqPosMax(sid) });
            }
        }
    }

    /// Ports `llama_kv_cache`'s `apply_ubatch` (llama-kv-cache.cpp:1150 @1579b0254).
    pub fn applyUbatch(self: *KvCache, sinfo: *const SlotInfo, ubatch: *const mod.batch.Ubatch) void {
        if (self.other != null) return;

        // The largest position of each sequence this ubatch overwrites;
        // always empty without SWA.
        var seq_pos_max_rm: [mod.cparams.max_seq]i32 = @splat(-1);

        std.debug.assert(ubatch.n_tokens == sinfo.nStream() * sinfo.size());

        for (0..sinfo.nStream()) |s| {
            for (0..sinfo.size()) |ii| {
                const i = s * sinfo.size() + ii;
                const cl = &self.cells()[@intCast(sinfo.strm.items[s])];
                const idx = sinfo.idxs.items[s].items[ii];

                if (!cl.isEmpty(idx)) {
                    // the cell can be shared by several sequences (see
                    // find_slot)
                    const seq_set = cl.seqGetAll(idx);
                    const pos = cl.posGet(idx);

                    var seq_id: u32 = 0;
                    while (seq_id < mod.cparams.max_seq) : (seq_id += 1) {
                        if (seq_set.isSet(seq_id)) {
                            seq_pos_max_rm[seq_id] = @max(seq_pos_max_rm[seq_id], pos);
                        }
                    }

                    cl.rm(idx);
                }

                cl.posSet(idx, ubatch.pos[i]);

                const hp = self.hparams;
                if (ubatch.isPos2d() or ubatch.token != null or hp.ple_n_heads > 0) {
                    var ext: mod.kv_cells.CellExt = .{};
                    if (ubatch.isPos2d()) {
                        ext.x = ubatch.pos[i + ubatch.n_tokens * 2];
                        ext.y = ubatch.pos[i + ubatch.n_tokens];
                    }
                    const is_embd = ubatch.token == null or (ubatch.isMixed() and ubatch.type[i] != 0);
                    if (!is_embd) {
                        ext.tok = ubatch.token[i];
                    } else if (hp.ple_n_heads > 0) {
                        // An embedding (multimodal) batch has no token ids;
                        // the PLE layers want one all the same.
                        ext.tok = hp.ple_embd_token;
                    }
                    cl.extSet(idx, ext);
                }

                for (0..@intCast(ubatch.n_seq_id[i])) |sq| cl.seqAdd(idx, ubatch.seq_id[i][sq]);
            }
        }

        // Keep every position in [pos_min, pos_max] of each sequence present:
        // purge positions below the ones overwritten.
        for (0..mod.cparams.max_seq) |s| {
            if (seq_pos_max_rm[s] == -1) continue;
            mod.impl.assert(s < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 1224, "s < seq_to_stream.size()");
            const cl = &self.cells()[self.seq_to_stream.items[s]];
            if (cl.seqPosMin(@intCast(s)) <= seq_pos_max_rm[s]) {
                mod.impl.logDebug("%s: purging positions [%d, %d] of sequence %d from KV cache\n", .{ "apply_ubatch", cl.seqPosMin(@intCast(s)), seq_pos_max_rm[s], @as(c_int, @intCast(s)) });
                _ = self.seqRm(@intCast(s), cl.seqPosMin(@intCast(s)), seq_pos_max_rm[s] + 1);
            }
        }

        // Move the head past the slot.
        for (0..sinfo.nStream()) |s| {
            const idxs = sinfo.idxs.items[s].items;
            self.v_heads.items[@intCast(sinfo.strm.items[s])] = idxs[idxs.len - 1] + 1;
        }
    }

    /// Ports `llama_kv_cache`'s `get_can_shift` (llama-kv-cache.cpp:1244 @1579b0254).
    pub fn getCanShift(self: *const KvCache) bool {
        // Step35's per-layer RoPE dims break the single global n_rot.
        if (self.model.arch == .step35) return false;
        if (self.hparams.nPosPerEmbd() > 1) return false;
        return true;
    }

    /// Ports `llama_kv_cache`'s `get_size` (llama-kv-cache.cpp:1255 @1579b0254).
    pub fn getSize(self: *const KvCache) u32 {
        return self.cells()[self.seq_to_stream.items[0]].size();
    }

    /// Ports `llama_kv_cache`'s `get_n_seq_max` (llama-kv-cache.cpp:1261 @1579b0254).
    pub fn getNSeqMax(self: *const KvCache) u32 {
        return self.n_seq_max;
    }

    /// Ports `llama_kv_cache`'s `get_n_stream` (llama-kv-cache.cpp:1265 @1579b0254).
    pub fn getNStream(self: *const KvCache) u32 {
        return self.n_stream;
    }

    /// Ports `llama_kv_cache`'s `get_has_shift` (llama-kv-cache.cpp:1269 @1579b0254).
    pub fn getHasShift(self: *const KvCache) bool {
        var result = false;
        for (self.cells()[0..self.n_stream]) |*cl| result = result or cl.getHasShift();
        return result;
    }

    /// Ports `llama_kv_cache`'s `type_k` (llama-kv-cache.cpp:1279 @1579b0254).
    pub fn typeK(self: *const KvCache) mod.impl.llama_c.enum_ggml_type {
        return self.layers.items[0].k.type;
    }

    /// Ports `llama_kv_cache`'s `type_v` (llama-kv-cache.cpp:1283 @1579b0254).
    pub fn typeV(self: *const KvCache) mod.impl.llama_c.enum_ggml_type {
        return self.layers.items[0].v.?.type;
    }

    /// Ports `llama_kv_cache`'s `get_layer_ids` (llama-kv-cache.cpp:1287
    /// @1579b0254): the model layers the cache holds, in its order.
    ///
    /// Return: the ids, the caller's to free.
    pub fn getLayerIds(self: *const KvCache) std.ArrayList(u32) {
        var res: std.ArrayList(u32) = .empty;
        res.ensureTotalCapacity(std.heap.c_allocator, self.layers.items.len) catch oom();
        for (self.layers.items) |*layer| res.appendAssumeCapacity(layer.il);
        return res;
    }

    /// Ports `llama_kv_cache`'s `get_k_storage` (llama-kv-cache.cpp:1298 @1579b0254).
    pub fn getKStorage(self: *const KvCache, il: i32) *mod.impl.llama_c.ggml_tensor {
        return self.layers.items[@intCast(self.map_layer_ids.get(il).?)].k;
    }

    /// Ports `llama_kv_cache`'s `get_cells` (llama-kv-cache.cpp:1304 @1579b0254).
    pub fn getCells(self: *const KvCache, seq_id: i32) *const mod.kv_cells.KvCells {
        mod.impl.assert(seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 1305, "seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()");
        return &self.cells()[self.seq_to_stream.items[@intCast(seq_id)]];
    }

    /// Ports `llama_kv_cache`'s `get_stream` (llama-kv-cache.cpp:1310 @1579b0254).
    ///
    /// Return: the stream holding `seq_id`'s cells.
    pub fn getStream(self: *const KvCache, seq_id: i32) u32 {
        mod.impl.assert(seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 1311, "seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()");
        return self.seq_to_stream.items[@intCast(seq_id)];
    }

    /// Ports `llama_kv_cache`'s `get_n_kv` (llama-kv-cache.cpp:1316 @1579b0254):
    /// the cells to attend over, padded so the graph stays constant.
    pub fn getNKv(self: *const KvCache, sinfo: *const SlotInfo) u32 {
        var result: u32 = 0;
        const n_pad: u32 = 256;
        for (0..sinfo.nStream()) |s| {
            const cl = &self.cells()[@intCast(sinfo.strm.items[s])];
            const padded = (cl.usedMaxP1() + n_pad - 1) / n_pad * n_pad;
            result = @max(@min(cl.size(), @max(n_pad, padded)), result);
        }
        return result;
    }

    /// Ports `llama_kv_cache`'s `get_n_kv_slices` (llama-kv-cache.cpp:1332
    /// @1579b0254): attention over the cells of each sequence of the ubatch
    /// instead of the whole cache (`ggml_flash_attn_ext_rows`). The ubatch
    /// splits into slices of tokens with one sequence each; when it cannot
    /// (interleaved or coupled sequences), it is one slice over the cells
    /// of all its sequences.
    pub fn getNKvSlices(ubatch: *const mod.batch.Ubatch) u32 {
        if (ubatch.n_seqs_unq == 1) {
            return 1;
        }

        // Each sequence set of an equal split is a single sequence.
        if (ubatch.equalSeqs() and ubatch.n_seqs == ubatch.n_seqs_unq) {
            return ubatch.n_seqs;
        }

        // Runs of equal length with a single sequence each, as one token
        // per sequence or the drafts of several slots; there are n_seqs_unq
        // runs, so each run has a different sequence.
        if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
            const n_tps = ubatch.n_tokens / ubatch.n_seqs_unq;

            var is_runs = true;
            var i: u32 = 0;
            while (i < ubatch.n_tokens and is_runs) : (i += 1) {
                is_runs = ubatch.n_seq_id[i] == 1 and ubatch.seq_id[i][0] == ubatch.seq_id[i - i % n_tps][0];
            }

            if (is_runs) {
                return ubatch.n_seqs_unq;
            }
        }

        // No per-sequence slices: one slice over the cells of all the
        // sequences of the ubatch.
        return 1;
    }

    /// Ports `llama_kv_cache`'s `get_n_kv_rows` (llama-kv-cache.cpp:1395
    /// @1579b0254): the padded length of the longest cell list of the
    /// slices; 0 when kv_rows are not used (several streams).
    pub fn getNKvRows(self: *const KvCache, ubatch: *const mod.batch.Ubatch) u32 {
        if (self.n_stream != 1) {
            return 0;
        }

        const n_slices = getNKvSlices(ubatch);

        const cl = &self.cells()[0];

        const n_pad_cur: u32 = 256;

        var n_max: u32 = 0;

        var slices = getKvRowsSlices(ubatch, n_slices, self.n_swa, self.swa_type);
        defer freeRowsSlices(&slices);

        for (slices.items) |*slice| {
            // A cell several sequences of the slice share counts once per
            // sequence; an upper bound is enough.
            var n: u32 = 0;
            for (slice.seq_ids.items) |seq_id| {
                n +%= if (slice.p_min < 0) cl.seqNCells(seq_id) else cl.seqNCellsFrom(seq_id, slice.p_min);
            }

            n_max = @max(n_max, @min(n, cl.usedMaxP1()));
        }

        // Padded as n_kv, so the graph can be reused; never 0, which means
        // kv_rows are not used (the sequences have no cells yet in a cache
        // that shares the cells of another one, say).
        const padded = (n_max + n_pad_cur - 1) / n_pad_cur * n_pad_cur;
        return @min(@max(n_pad_cur, padded), self.getSize());
    }

    fn layerAt(self: *const KvCache, il: i32) *const KvLayer {
        const ikv = self.map_layer_ids.get(il) orelse mod.impl.abort("llama-kv-cache.cpp", 1426, "map::at:  key not found");
        return &self.layers.items[@intCast(ikv)];
    }

    /// Ports `llama_kv_cache`'s `get_k` (llama-kv-cache.cpp:1425 @1579b0254).
    pub fn getK(self: *const KvCache, ctx: *mod.impl.llama_c.ggml_context, il: i32, n_kv: u32, sinfo: *const SlotInfo) *mod.impl.llama_c.ggml_tensor {
        const k = self.layerAt(il).k;
        const kv_size: u64 = self.getSize();
        const n_embd_k_gqa: u64 = @intCast(k.ne[0]);
        const ns: u32 = sinfo.s1 - sinfo.s0 + 1;
        const ilu: u32 = @intCast(il);
        return mod.impl.llama_c.ggml_view_4d(ctx, k, self.hparams.nEmbdHeadK(ilu), self.hparams.nHeadKv(ilu), n_kv, ns, mod.impl.llama_c.ggml_row_size(k.type, self.hparams.nEmbdHeadK(ilu)), mod.impl.llama_c.ggml_row_size(k.type, @intCast(n_embd_k_gqa)), mod.impl.llama_c.ggml_row_size(k.type, @intCast(n_embd_k_gqa * kv_size)), mod.impl.llama_c.ggml_row_size(k.type, @intCast(n_embd_k_gqa * kv_size)) * sinfo.s0);
    }

    /// Ports `llama_kv_cache`'s `get_v` (llama-kv-cache.cpp:1445 @1579b0254).
    pub fn getV(self: *const KvCache, ctx: *mod.impl.llama_c.ggml_context, il: i32, n_kv: u32, sinfo: *const SlotInfo) *mod.impl.llama_c.ggml_tensor {
        const v = self.layerAt(il).v.?;
        const kv_size: u64 = self.getSize();
        const n_embd_v_gqa: u64 = @intCast(v.ne[0]);
        const ns: u32 = sinfo.s1 - sinfo.s0 + 1;
        const ilu: u32 = @intCast(il);
        const hv = self.hparams.nEmbdHeadV(ilu);
        if (!self.v_trans) {
            // v->nb[1] <= v->nb[2]
            return mod.impl.llama_c.ggml_view_4d(ctx, v, hv, self.hparams.nHeadKv(ilu), n_kv, ns, mod.impl.llama_c.ggml_row_size(v.type, hv), mod.impl.llama_c.ggml_row_size(v.type, @intCast(n_embd_v_gqa)), mod.impl.llama_c.ggml_row_size(v.type, @intCast(n_embd_v_gqa * kv_size)), mod.impl.llama_c.ggml_row_size(v.type, @intCast(n_embd_v_gqa * kv_size)) * sinfo.s0);
        }
        // v->nb[1] > v->nb[2]
        return mod.impl.llama_c.ggml_view_4d(ctx, v, n_kv, self.hparams.nHeadKv(ilu), hv, ns, mod.impl.llama_c.ggml_row_size(v.type, @intCast(kv_size * hv)), mod.impl.llama_c.ggml_row_size(v.type, @intCast(kv_size)), mod.impl.llama_c.ggml_row_size(v.type, @intCast(kv_size * n_embd_v_gqa)), mod.impl.llama_c.ggml_row_size(v.type, @intCast(kv_size * n_embd_v_gqa)) * sinfo.s0);
    }

    /// Ports `llama_kv_cache`'s `get_k_scale` (llama-kv-cache.cpp:1477 @1579b0254).
    ///
    /// Return: layer `il`'s K dequant scale for a scaled cache type, else null.
    pub fn getKScale(self: *const KvCache, il: i32) ?*mod.impl.llama_c.ggml_tensor {
        if (!mod.impl.llama_c.ggml_needs_scale(self.typeK())) {
            return null;
        }
        return self.layerAt(il).k_scale;
    }

    /// Ports `llama_kv_cache`'s `get_v_scale` (llama-kv-cache.cpp:1487 @1579b0254).
    pub fn getVScale(self: *const KvCache, il: i32) ?*mod.impl.llama_c.ggml_tensor {
        if (!mod.impl.llama_c.ggml_needs_scale(self.typeV())) {
            return null;
        }
        return self.layerAt(il).v_scale;
    }

    /// Ports `llama_kv_cache`'s `cpy_k` (llama-kv-cache.cpp:1497 @1579b0254):
    /// store the current K values into the cache.
    pub fn cpyK(self: *const KvCache, ctx: *mod.impl.llama_c.ggml_context, k_cur_: *mod.impl.llama_c.ggml_tensor, k_idxs: *mod.impl.llama_c.ggml_tensor, il: i32, sinfo: *const SlotInfo) *mod.impl.llama_c.ggml_tensor {
        _ = sinfo;
        var k = self.layerAt(il).k;
        const n_embd_head = k_cur_.ne[0];
        const n_head = k_cur_.ne[1];
        const n_tokens = k_cur_.ne[2];
        const n_embd_gqa = n_embd_head * n_head;

        // Dims 0 and 1 merge.
        mod.impl.assert(mod.impl.llama_c.ggml_row_size(k_cur_.type, n_embd_head) == k_cur_.nb[1], "llama-kv-cache.cpp", 1512, "ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]");
        const k_cur = mod.impl.llama_c.ggml_view_2d(ctx, k_cur_, n_embd_gqa, n_tokens, k_cur_.nb[2], 0);

        const n_stream = k.ne[2];
        if (n_stream > 1) {
            const kv_size: i64 = self.getSize();
            // The indices are global across streams.
            k = mod.impl.llama_c.ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size * n_stream);
        }
        return mod.impl.llama_c.ggml_set_rows(ctx, k, k_cur, k_idxs);
    }

    /// Ports `llama_kv_cache`'s `cpy_v` (llama-kv-cache.cpp:1532 @1579b0254).
    pub fn cpyV(self: *const KvCache, ctx: *mod.impl.llama_c.ggml_context, v_cur_: *mod.impl.llama_c.ggml_tensor, v_idxs: *mod.impl.llama_c.ggml_tensor, il: i32, sinfo: *const SlotInfo) *mod.impl.llama_c.ggml_tensor {
        _ = sinfo;
        var v = self.layerAt(il).v.?;
        var v_cur = v_cur_;
        const n_embd_head = v_cur.ne[0];
        const n_head = v_cur.ne[1];
        const n_tokens = v_cur.ne[2];
        const n_embd_gqa = n_embd_head * n_head;

        mod.impl.assert(mod.impl.llama_c.ggml_row_size(v_cur.type, n_embd_head) == v_cur.nb[1], "llama-kv-cache.cpp", 1546, "ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]");

        const n_stream = v.ne[2];

        // With FA, the V cache is not transposed.
        if (!self.v_trans) {
            v_cur = mod.impl.llama_c.ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur.nb[2], 0);
            if (n_stream > 1) {
                const kv_size: i64 = self.getSize();
                v = mod.impl.llama_c.ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size * n_stream);
            }
            return mod.impl.llama_c.ggml_set_rows(ctx, v, v_cur, v_idxs);
        }

        if (mod.impl.llama_c.ggml_row_size(v_cur.type, n_embd_gqa) == v_cur.nb[2]) {
            // Dims 0, 1 and 2 merge.
            v_cur = mod.impl.llama_c.ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
        } else {
            v_cur = mod.impl.llama_c.ggml_cont_2d(ctx, v_cur, n_embd_gqa, n_tokens);
        }

        // [TAG_V_CACHE_VARIABLE]
        if (n_embd_gqa < v.ne[0]) v_cur = mod.impl.llama_c.ggml_pad(ctx, v_cur, @intCast(v.ne[0] - n_embd_gqa), 0, 0, 0);

        // Each row of the indices is a single head element.
        const v_view = mod.impl.llama_c.ggml_reshape_2d(ctx, v, 1, mod.impl.llama_c.ggml_nelements(v));
        v_cur = mod.impl.llama_c.ggml_reshape_2d(ctx, v_cur, 1, mod.impl.llama_c.ggml_nelements(v_cur));
        return mod.impl.llama_c.ggml_set_rows(ctx, v_view, v_cur, v_idxs);
    }

    /// Ports `llama_kv_cache`'s `build_input_k_idxs` (llama-kv-cache.cpp:1588 @1579b0254).
    pub fn buildInputKIdxs(self: *const KvCache, ctx: *mod.impl.llama_c.ggml_context, ubatch: *const mod.batch.Ubatch) *mod.impl.llama_c.ggml_tensor {
        _ = self;
        const k_idxs = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I64, ubatch.n_tokens);
        mod.impl.llama_c.ggml_set_input(k_idxs);
        _ = mod.impl.llama_c.ggml_set_name(k_idxs, "attn_inp_k_idxs");
        return k_idxs;
    }

    /// Ports `llama_kv_cache`'s `build_input_v_idxs` (llama-kv-cache.cpp:1599 @1579b0254).
    pub fn buildInputVIdxs(self: *const KvCache, ctx: *mod.impl.llama_c.ggml_context, ubatch: *const mod.batch.Ubatch) *mod.impl.llama_c.ggml_tensor {
        const n_tokens: i64 = ubatch.n_tokens;
        const v_idxs = if (!self.v_trans)
            mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I64, n_tokens)
        else
            mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I64, n_tokens * self.hparams.nEmbdVGqaMax());
        mod.impl.llama_c.ggml_set_input(v_idxs);
        _ = mod.impl.llama_c.ggml_set_name(v_idxs, "attn_inp_v_idxs");
        return v_idxs;
    }

    /// Ports `llama_kv_cache`'s `get_k_rot` (llama-kv-cache.cpp:1616
    /// @1579b0254): each model layer's K rotation, null where it has none.
    ///
    /// Return: `[n_layer_all]`, borrowed until the cache is destroyed.
    pub fn getKRot(self: *const KvCache) []const ?*mod.impl.llama_c.ggml_tensor {
        return self.k_rot_il;
    }

    /// Ports `llama_kv_cache`'s `get_v_rot` (llama-kv-cache.cpp:1624
    /// @1579b0254): each model layer's V rotation, null where it has none.
    ///
    /// Return: `[n_layer_all]`, borrowed until the cache is destroyed.
    pub fn getVRot(self: *const KvCache) []const ?*mod.impl.llama_c.ggml_tensor {
        return self.v_rot_il;
    }

    /// Ports `llama_kv_cache`'s `set_input_k_idxs` (llama-kv-cache.cpp:1632 @1579b0254).
    pub fn setInputKIdxs(self: *const KvCache, dst: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch, sinfo: *const SlotInfo) void {
        mod.impl.assert(ubatch.n_tokens == sinfo.size() * sinfo.nStream(), "llama-kv-cache.cpp", 1634, "n_tokens == (int64_t) sinfo.size()*sinfo.n_stream()");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(dst.buffer), "llama-kv-cache.cpp", 1636, "ggml_backend_buffer_is_host(dst->buffer)");
        const data: [*]i64 = @ptrCast(@alignCast(dst.data));
        for (0..sinfo.nStream()) |s| {
            const offs: i64 = @as(i64, sinfo.strm.items[s]) * self.getSize();
            for (0..sinfo.size()) |i| data[s * sinfo.size() + i] = offs + sinfo.idxs.items[s].items[i];
        }
    }

    /// Ports `llama_kv_cache`'s `set_input_v_idxs` (llama-kv-cache.cpp:1648 @1579b0254).
    pub fn setInputVIdxs(self: *const KvCache, dst: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch, sinfo: *const SlotInfo) void {
        mod.impl.assert(ubatch.n_tokens == sinfo.size() * sinfo.nStream(), "llama-kv-cache.cpp", 1650, "n_tokens == (int64_t) sinfo.size()*sinfo.n_stream()");
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(dst.buffer), "llama-kv-cache.cpp", 1652, "ggml_backend_buffer_is_host(dst->buffer)");
        const data: [*]i64 = @ptrCast(@alignCast(dst.data));
        if (!self.v_trans) {
            for (0..sinfo.nStream()) |s| {
                const offs: i64 = @as(i64, sinfo.strm.items[s]) * self.getSize();
                for (0..sinfo.size()) |i| data[s * sinfo.size() + i] = offs + sinfo.idxs.items[s].items[i];
            }
        } else {
            // The V cache is transposed without flash attention.
            const kv_size: i64 = self.getSize();
            const n_embd_v_gqa: usize = self.hparams.nEmbdVGqaMax();
            for (0..sinfo.nStream()) |s| {
                const offs: i64 = @as(i64, sinfo.strm.items[s]) * kv_size * @as(i64, @intCast(n_embd_v_gqa));
                for (0..sinfo.size()) |i| {
                    for (0..n_embd_v_gqa) |j| {
                        data[s * sinfo.size() * n_embd_v_gqa + i * n_embd_v_gqa + j] = offs + @as(i64, @intCast(j)) * kv_size + sinfo.idxs.items[s].items[i];
                    }
                }
            }
        }
    }

    /// Ports `llama_kv_cache`'s `set_input_k_shift` (llama-kv-cache.cpp:1681 @1579b0254).
    pub fn setInputKShift(self: *const KvCache, dst: *mod.impl.llama_c.ggml_tensor) void {
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(dst.buffer), "llama-kv-cache.cpp", 1682, "ggml_backend_buffer_is_host(dst->buffer)");
        const data: [*]i32 = @ptrCast(@alignCast(dst.data));
        for (0..self.n_stream) |s| {
            const cl = &self.cells()[s];
            for (0..cl.size()) |i_| {
                const i: u32 = @intCast(i_);
                data[s * cl.size() + i] = if (cl.isEmpty(i)) 0 else cl.getShift(i);
            }
        }
    }

    /// Ports `llama_kv_cache`'s `set_input_attn_mask` (llama-kv-cache.cpp:1922
    /// @1579b0254): the cell rows of each slice, when kv_rows are used, and
    /// the mask, dispatching to `set_input_attn_mask_impl`
    /// (llama-kv-cache.cpp:1914 @1579b0254) over the element type and the
    /// four flags. Either tensor left unallocated is not set.
    pub fn setInputAttnMask(self: *const KvCache, attn_mask: *const mod.graph.AttnMask, ubatch: *const mod.batch.Ubatch, causal_attn_: bool) void {
        // The cell rows of each slice.
        if (attn_mask.rows) |rows_t| {
            if (rows_t.buffer != null) {
                mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(rows_t.buffer), "llama-kv-cache.cpp", 1925, "ggml_backend_buffer_is_host(attn_mask.rows->buffer)");
                mod.impl.assert(self.n_stream == 1, "llama-kv-cache.cpp", 1926, "n_stream == 1");

                const n_rows = rows_t.ne[0];
                const n_slices: u32 = @intCast(rows_t.ne[1]);

                const cl = &self.cells()[0];
                const data: [*]i32 = @ptrCast(@alignCast(rows_t.data));

                var slices = getKvRowsSlices(ubatch, n_slices, self.n_swa, self.swa_type);
                defer freeRowsSlices(&slices);
                cl.getSeqCells(slices.items, data, n_rows);
            }
        }

        // The mask is left unallocated when the graph only stores K/V
        // without attending.
        const dst = attn_mask.raw orelse return;
        if (dst.buffer == null) return;

        const rows: ?[*]const i32 = if (attn_mask.rows) |r| (if (r.buffer != null) @ptrCast(@alignCast(r.data)) else null) else null;

        const n_tokens: i64 = ubatch.n_tokens;

        const n_kv = dst.ne[0];
        // The streams in the current ubatch.
        const n_stream = dst.ne[3];

        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(dst.buffer), "llama-kv-cache.cpp", 1947, "ggml_backend_buffer_is_host(dst->buffer)");

        if (rows != null) {
            mod.impl.assert(attn_mask.rows.?.ne[0] == n_kv and attn_mask.rows.?.ne[1] == n_stream, "llama-kv-cache.cpp", 1950, "attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream");
        }

        mod.impl.assert(@rem(n_tokens, n_stream) == 0, "llama-kv-cache.cpp", 1953, "n_tokens%n_stream == 0");

        // See `llama_non_causal_type`: with SWA_ONLY only the SWA cache, or
        // the SWA layers of a single cache, become non-causal.
        var causal_attn = causal_attn_;
        if (!causal_attn and self.hparams.non_causal_type == non_causal_type_swa_only) {
            causal_attn = self.swa_type == .none;
        }
        if (!causal_attn and self.hparams.non_causal_type == mod.hparams.non_causal_type_dense_only) {
            causal_attn = self.swa_type != .none;
        }

        const args: MaskArgs = .{
            .hparams = self.hparams,
            .ubatch = ubatch,
            .cells = self.cells(),
            .seq_to_stream = self.seq_to_stream.items,
            .n_swa = self.n_swa,
            .swa_type = self.swa_type,
            .n_kv = n_kv,
            .n_stream = n_stream,
            .n_tps = @divTrunc(n_tokens, n_stream),
            .rows = rows,
            .block_uniform = attn_mask.block_uniform,
        };
        const swa = self.swa_type != .none;
        const is_2d = ubatch.isPos2d();
        const alibi = self.hparams.use_alibi;
        if (dst.type == mod.impl.llama_c.GGML_TYPE_F16) {
            maskDispatch(u16, args, @ptrCast(@alignCast(dst.data)), causal_attn, swa, is_2d, alibi);
        } else {
            maskDispatch(f32, args, @ptrCast(@alignCast(dst.data)), causal_attn, swa, is_2d, alibi);
        }
    }

    /// Ports `llama_kv_cache`'s `set_input_pos_bucket` (llama-kv-cache.cpp:1995 @1579b0254).
    pub fn setInputPosBucket(self: *const KvCache, dst: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch) void {
        const n_tokens: usize = ubatch.n_tokens;
        mod.impl.assert(self.n_stream == 1, "llama-kv-cache.cpp", 1998, "n_stream == 1 && \"TODO: support multiple streams\"");
        const cl = &self.cells()[0];
        mod.impl.assert(mod.impl.llama_c.ggml_backend_buffer_is_host(dst.buffer), "llama-kv-cache.cpp", 2001, "ggml_backend_buffer_is_host(dst->buffer)");
        mod.impl.assert(!ubatch.equalSeqs(), "llama-kv-cache.cpp", 2002, "!ubatch->equal_seqs()");
        const data: [*]i32 = @ptrCast(@alignCast(dst.data));
        const n_kv: usize = @intCast(dst.ne[0]);
        for (0..n_tokens) |i| {
            for (0..n_kv) |j| {
                // An empty cell's position is irrelevant; attention masks it.
                const p0: i32 = if (cl.isEmpty(@intCast(j))) -1 else cl.posGet(@intCast(j));
                data[i * n_kv + j] = mod.graph.relativePositionBucket(p0, ubatch.pos[i], self.hparams.n_rel_attn_bkts, false);
            }
        }
    }

    /// Ports `llama_kv_cache`'s `set_input_kpool` (llama-kv-cache.cpp:2020
    /// @1579b0254): the pools of `kpool` consecutive tokens of each sequence
    /// of the ubatch, in the order of their positions, for a pooled indexer
    /// (hy_v4_flash). They are rebuilt from the cells for every ubatch, so no
    /// sequence edit can leave them stale.
    ///
    /// Parameters:
    /// - `pool_idxs`: `[kpool, n_pool]` I32, the member cells of each
    ///   complete pool, cell 0 for an unused one.
    /// - `pool_pos`: `[n_pool*n_pos_per_embd]` I32, the position of each
    ///   pool's first member, where the pooled key is rotated.
    /// - `pool_mask`: `[n_pool, n_tokens]` F16, 0 for a pool of the token's
    ///   sequence that ends before the token's own pool, else -inf.
    /// - `tail_idxs`: `[kpool, n_tokens]` I32, the cells of the token's own
    ///   pool, the token's cell for the members it does not have yet.
    /// - `sinfo`: the ubatch's slot, one stream.
    /// - `n_kv`: the cells the graph sees.
    ///
    /// Return: nothing.
    pub fn setInputKpool(
        self: *const KvCache,
        pool_idxs: *mod.impl.llama_c.ggml_tensor,
        pool_pos: *mod.impl.llama_c.ggml_tensor,
        pool_mask: *mod.impl.llama_c.ggml_tensor,
        tail_idxs: *mod.impl.llama_c.ggml_tensor,
        ubatch: *const mod.batch.Ubatch,
        sinfo: *const SlotInfo,
        kpool: u32,
        n_kv: u32,
    ) void {
        const gpa = std.heap.c_allocator;
        const c = mod.impl.llama_c;
        mod.impl.assert(self.n_stream == 1, "llama-kv-cache.cpp", 2022, "n_stream == 1 && \"TODO: support multiple streams\"");
        mod.impl.assert(pool_idxs.ne[0] == kpool and tail_idxs.ne[0] == kpool, "llama-kv-cache.cpp", 2023, "pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool");
        mod.impl.assert(pool_mask.type == c.GGML_TYPE_F16, "llama-kv-cache.cpp", 2024, "pool_mask->type == GGML_TYPE_F16");
        mod.impl.assert(sinfo.idxs.items.len == 1 and sinfo.idxs.items[0].items.len == ubatch.n_tokens, "llama-kv-cache.cpp", 2025, "sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens");

        const cl = &self.cells()[0];

        const n_tokens: i64 = ubatch.n_tokens;
        const n_pool: i64 = pool_idxs.ne[1];
        const n_planes: u32 = self.hparams.nPosPerEmbd();
        mod.impl.assert(pool_mask.ne[0] == n_pool and pool_pos.ne[0] == n_pool * n_planes and n_kv <= cl.size(), "llama-kv-cache.cpp", 2032, "pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size()");

        // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
        // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
        // sequences that share a prefix share its pools, a lone sequence has nothing to share
        var idxs: std.ArrayList(i32) = .empty;
        defer idxs.deinit(gpa);
        var first: std.ArrayList(i32) = .empty;
        defer first.deinit(gpa);
        // `std::map<std::vector<int32_t>, int32_t>`: only its lookups are
        // observable, so a hash map over the members' bytes, kept in an arena.
        var keys = std.heap.ArenaAllocator.init(gpa);
        defer keys.deinit();
        var pool_of: std.StringHashMapUnmanaged(i32) = .empty;
        defer pool_of.deinit(gpa);
        const dedup = ubatch.n_seqs_unq > 1;

        const n_seqs_unq: usize = ubatch.n_seqs_unq;

        // the pool of each group of each sequence
        const seq_pools = gpa.alloc(std.ArrayList(i32), n_seqs_unq) catch oom();
        @memset(seq_pools, .empty);
        // the cells of each sequence in order, and the rank of each cell in its sequence
        const order = gpa.alloc(std.ArrayList(i32), n_seqs_unq) catch oom();
        @memset(order, .empty);
        const rank = gpa.alloc(std.ArrayList(i32), n_seqs_unq) catch oom();
        @memset(rank, .empty);
        defer {
            for (seq_pools) |*v| v.deinit(gpa);
            for (order) |*v| v.deinit(gpa);
            for (rank) |*v| v.deinit(gpa);
            gpa.free(seq_pools);
            gpa.free(order);
            gpa.free(rank);
        }

        const PosCellPair = struct {
            pos: i32,
            cell: i32,
            fn lessThan(_: void, a: @This(), b: @This()) bool {
                return a.pos < b.pos or (a.pos == b.pos and a.cell < b.cell);
            }
        };
        var seq_cells: std.ArrayList(PosCellPair) = .empty;
        defer seq_cells.deinit(gpa);
        for (0..n_seqs_unq) |s| {
            const seq_id = ubatch.seq_id_unq[s];

            seq_cells.clearRetainingCapacity();
            for (0..n_kv) |j_| {
                const j: u32 = @intCast(j_);
                if (!cl.isEmpty(j) and cl.seqHas(j, seq_id)) {
                    seq_cells.append(gpa, .{ .pos = cl.posGet(j), .cell = @intCast(j) }) catch oom();
                }
            }
            // the pairs are distinct, so any sort gives the C++'s order
            if (!std.sort.isSorted(PosCellPair, seq_cells.items, {}, PosCellPair.lessThan)) {
                std.mem.sort(PosCellPair, seq_cells.items, {}, PosCellPair.lessThan);
            }

            const ord = &order[s];
            const rnk = &rank[s];
            ord.resize(gpa, seq_cells.items.len) catch oom();
            rnk.clearRetainingCapacity();
            rnk.appendNTimes(gpa, -1, n_kv) catch oom();
            for (seq_cells.items, 0..) |sc, r| {
                ord.items[r] = sc.cell;
                rnk.items[@intCast(ord.items[r])] = @intCast(r);
            }

            var g: usize = 0;
            while ((g + 1) * kpool <= ord.items.len) : (g += 1) {
                const members = ord.items[g * kpool ..][0..kpool];
                var k: i32 = @intCast(first.items.len);
                if (dedup) {
                    const gop = pool_of.getOrPut(gpa, std.mem.sliceAsBytes(members)) catch oom();
                    if (gop.found_existing) {
                        k = gop.value_ptr.*;
                    } else {
                        gop.key_ptr.* = keys.allocator().dupe(u8, std.mem.sliceAsBytes(members)) catch oom();
                        gop.value_ptr.* = k;
                    }
                }
                if (k == @as(i32, @intCast(first.items.len))) {
                    idxs.appendSlice(gpa, members) catch oom();
                    first.append(gpa, members[0]) catch oom();
                }
                seq_pools[s].append(gpa, k) catch oom();
            }
        }

        if (@as(i64, @intCast(first.items.len)) > n_pool) {
            c.ggml_abort("llama-kv-cache.cpp", 2090, "the ubatch has %zu pools, the graph has room for %lld", first.items.len, @as(c_longlong, n_pool));
        }

        const n_pool_u: usize = @intCast(n_pool);
        const n_tokens_u: usize = @intCast(n_tokens);

        // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
        const pool_idxs_data = gpa.alloc(i32, kpool * n_pool_u) catch oom();
        defer gpa.free(pool_idxs_data);
        @memset(pool_idxs_data, 0);
        @memcpy(pool_idxs_data[0..idxs.items.len], idxs.items);

        // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
        const pool_pos_data = gpa.alloc(i32, n_pool_u * n_planes) catch oom();
        defer gpa.free(pool_pos_data);
        @memset(pool_pos_data, 0);
        for (first.items, 0..) |f, k| {
            const t = cl.posGet(@intCast(f));
            pool_pos_data[k] = t;
            if (n_planes == 4) {
                const e = cl.extGet(@intCast(f));
                pool_pos_data[1 * n_pool_u + k] = e.y;
                pool_pos_data[2 * n_pool_u + k] = e.x;
                pool_pos_data[3 * n_pool_u + k] = t;
            }
        }

        const pool_mask_data = gpa.alloc(u16, n_pool_u * n_tokens_u) catch oom();
        defer gpa.free(pool_mask_data);
        @memset(pool_mask_data, c.ggml_fp32_to_fp16(-std.math.inf(f32)));
        const tail_idxs_data = gpa.alloc(i32, kpool * n_tokens_u) catch oom();
        defer gpa.free(tail_idxs_data);
        @memset(tail_idxs_data, 0);

        const zero: u16 = c.ggml_fp32_to_fp16(0.0);
        for (0..n_tokens_u) |i| {
            // a token shared by several sequences has the same history in each, so its first one stands for all
            const seq_id = ubatch.seq_id[i][0];
            const s: usize = @intCast(ubatch.seq_idx[@intCast(seq_id)]);
            const r: i32 = rank[s].items[sinfo.idxs.items[0].items[i]];
            mod.impl.assert(r >= 0, "llama-kv-cache.cpp", 2119, "r >= 0");
            const group: i32 = @divTrunc(r, @as(i32, @intCast(kpool)));

            // the token sees the full pools of its sequence before its own
            var g: usize = 0;
            while (g < group) : (g += 1) {
                pool_mask_data[i * n_pool_u + @as(usize, @intCast(seq_pools[s].items[g]))] = zero;
            }

            // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
            for (0..kpool) |m| {
                const rm: i32 = group * @as(i32, @intCast(kpool)) + @as(i32, @intCast(m));
                tail_idxs_data[i * kpool + m] = if (rm <= r) order[s].items[@intCast(rm)] else @intCast(sinfo.idxs.items[0].items[i]);
            }
        }

        c.ggml_backend_tensor_set(pool_idxs, pool_idxs_data.ptr, 0, c.ggml_nbytes(pool_idxs));
        c.ggml_backend_tensor_set(pool_pos, pool_pos_data.ptr, 0, c.ggml_nbytes(pool_pos));
        c.ggml_backend_tensor_set(pool_mask, pool_mask_data.ptr, 0, c.ggml_nbytes(pool_mask));
        c.ggml_backend_tensor_set(tail_idxs, tail_idxs_data.ptr, 0, c.ggml_nbytes(tail_idxs));
    }

    /// Ports `llama_kv_cache`'s `has_cell_ext` (llama-kv-cache.cpp:2140
    /// @1579b0254): whether `llama_kv_cell_ext` holds what a state save and
    /// restore must keep -- M-RoPE's 2D position, or the token the PLE and
    /// Engram n-gram hashes need.
    pub fn hasCellExt(self: *const KvCache) bool {
        return self.hparams.nPosPerEmbd() > 1 or self.hparams.ple_n_heads > 0;
    }

    /// Ports `llama_kv_cache`'s `set_input_relative_pos` (llama-kv-cache.cpp:2145
    /// @1579b0254): each token's distance to each cell of its stream,
    /// `extent` for an empty cell, a cell ahead of the token, or one at
    /// `extent` or farther.
    ///
    /// Parameters:
    /// - `dst`: `[n_kv, n_tokens]` I32.
    /// - `extent`: the first distance not told apart.
    ///
    /// Return: nothing.
    pub fn setInputRelativePos(self: *const KvCache, dst: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch, extent: u32) void {
        const gpa = std.heap.c_allocator;
        mod.impl.assert(dst.type == mod.impl.llama_c.GGML_TYPE_I32, "llama-kv-cache.cpp", 2146, "dst->type == GGML_TYPE_I32");
        const n_kv: usize = @intCast(dst.ne[0]);
        const data = gpa.alloc(i32, n_kv * ubatch.n_tokens) catch oom();
        defer gpa.free(data);
        for (0..ubatch.n_tokens) |i| {
            const cl = &self.cells()[self.seq_to_stream.items[@intCast(ubatch.seq_id[i][0])]];
            for (0..n_kv) |j| {
                const distance: i64 = if (cl.isEmpty(@intCast(j))) -1 else @as(i64, ubatch.pos[i]) - cl.posGet(@intCast(j));
                data[i * n_kv + j] = @intCast(if (distance >= 0 and distance < extent) distance else @as(i64, extent));
            }
        }
        mod.impl.llama_c.ggml_backend_tensor_set(dst, data.ptr, 0, mod.impl.llama_c.ggml_nbytes(dst));
    }

    /// Ports `llama_kv_cache`'s `get_prev_tokens` (llama-kv-cache.cpp:2159
    /// @1579b0254): for every token of the ubatch, the ids of the `n`
    /// tokens before it in its sequence, `LLAMA_TOKEN_NULL` where there are
    /// none. `apply_ubatch` has already stored this ubatch, so the cells
    /// cover its own tokens too; the nearest cell at or before a position
    /// resolves M-RoPE's shared positions. The n-gram input embeddings use
    /// it.
    ///
    /// Parameters:
    /// - `res`: replaced with `n_tokens * n` ids, token-major.
    ///
    /// Return: nothing.
    pub fn getPrevTokens(self: *const KvCache, ubatch: *const mod.batch.Ubatch, n: u32, res: *std.ArrayList(i32)) void {
        const n_tokens: u32 = ubatch.n_tokens;

        res.clearRetainingCapacity();
        res.appendNTimes(std.heap.c_allocator, -1, @as(usize, n_tokens) * n) catch oom();

        if (n == 0) return;

        // An embedding (multimodal) ubatch can repeat one position for a
        // whole image, so positions do not give the token order: resolve
        // its predecessors by ubatch order instead. The C++ keys an
        // `unordered_map` by sequence and only looks it up.
        var ord: std.ArrayList(u32) = .empty;
        defer ord.deinit(std.heap.c_allocator);
        var seq_idx: [mod.cparams.max_seq]std.ArrayList(u32) = @splat(.empty);
        defer for (&seq_idx) |*v| v.deinit(std.heap.c_allocator);

        // A mixed ubatch, likewise.
        const by_order = ubatch.token == null or ubatch.isMixed();

        if (by_order) {
            ord.resize(std.heap.c_allocator, n_tokens) catch oom();
            for (0..n_tokens) |i| {
                const v = &seq_idx[@intCast(ubatch.seq_id[i][0])];
                ord.items[i] = @intCast(v.items.len);
                v.append(std.heap.c_allocator, @intCast(i)) catch oom();
            }
        }

        for (0..n_tokens) |i| {
            // A token of more than one sequence has an ambiguous history;
            // the n-gram architectures reject such batches.
            const seq_id = ubatch.seq_id[i][0];

            for (0..n) |j| {
                const d: i32 = @intCast(n - j);

                var p: i32 = undefined;
                if (by_order) {
                    const v = seq_idx[@intCast(seq_id)].items;
                    const k: i64 = @as(i64, ord.items[i]) - d;
                    // k >= 0: an earlier token of this ubatch; else before the chunk.
                    p = if (k >= 0) ubatch.pos[v[@intCast(k)]] else ubatch.pos[v[0]] +% @as(i32, @intCast(k));
                } else {
                    p = ubatch.pos[i] -% d;
                }

                if (p < 0) continue;

                res.items[i * n + j] = self.cells()[self.seq_to_stream.items[@intCast(seq_id)]].seqPosTokLe(seq_id, p);
            }
        }
    }

    /// Ports `llama_kv_cache`'s `total_size` (llama-kv-cache.cpp:2218 @1579b0254).
    pub fn totalSize(self: *const KvCache) usize {
        var size: usize = 0;
        for (self.ctxs_bufs.bufs.items) |e| size += mod.impl.llama_c.ggml_backend_buffer_get_size(e.buf);
        return size;
    }

    /// Ports `llama_kv_cache`'s `size_k_bytes` (llama-kv-cache.cpp:2228 @1579b0254).
    fn sizeKBytes(self: *const KvCache) usize {
        var size: usize = 0;
        for (self.layers.items) |l| size += mod.impl.llama_c.ggml_nbytes(l.k);
        return size;
    }

    /// Ports `llama_kv_cache`'s `size_v_bytes` (llama-kv-cache.cpp:2238 @1579b0254).
    fn sizeVBytes(self: *const KvCache) usize {
        var size: usize = 0;
        for (self.layers.items) |l| size += if (l.v) |v| mod.impl.llama_c.ggml_nbytes(v) else 0;
        return size;
    }

    /// Ports `llama_kv_cache`'s `build_rope_shift` (llama-kv-cache.cpp:2248
    /// @1579b0254): re-rotate layer `il`'s cached keys `k` by `shift`, with
    /// the layer's RoPE -- the indexer's for an indexer cache.
    fn buildRopeShift(self: *const KvCache, cparams: *const mod.cparams.Cparams, ctx: *mod.impl.llama_c.ggml_context, k: *mod.impl.llama_c.ggml_tensor, shift: *mod.impl.llama_c.ggml_tensor, rot: ?*mod.impl.llama_c.ggml_tensor, il: u32) *mod.impl.llama_c.ggml_tensor {
        const rp = if (self.is_indexer) self.model.getRopeParamsIndexer(cparams, il) else self.model.getRopeParams(cparams, il);

        // For M-RoPE the whole vector rotates on a shift; a normal RoPE with
        // the NEOX ordering does it (@ngxson's workaround, ref:
        // https://github.com/ggml-org/llama.cpp/pull/13870).
        const rope_type: c_int = if (rp.type == mod.impl.llama_c.LLAMA_ROPE_TYPE_MROPE or rp.type == mod.impl.llama_c.LLAMA_ROPE_TYPE_IMROPE) mod.impl.llama_c.LLAMA_ROPE_TYPE_NEOX else rp.type;

        const n_head_kv: i64 = self.hparams.nHeadKv(il);
        const n_embd_k_gqa: i64 = self.hparams.nEmbdKGqa(il);
        const n_embd_head_k: i64 = self.hparams.nEmbdHeadK(il);
        const n_cells: i64 = @divTrunc(mod.impl.llama_c.ggml_nelements(k), n_embd_k_gqa);

        if (!mod.impl.llama_c.ggml_is_quantized(k.type) and !mod.impl.llama_c.ggml_needs_scale(k.type) and rot == null and rp.k_norm == null) {
            // only the n_rot dimensions rotate
            const k_rope = mod.impl.llama_c.ggml_view_3d(ctx, k, rp.n_rot, n_head_kv, n_cells, mod.impl.llama_c.ggml_row_size(k.type, n_embd_head_k), mod.impl.llama_c.ggml_row_size(k.type, n_embd_k_gqa), mod.impl.llama_c.ggml_row_size(k.type, rp.n_offs));

            return mod.impl.llama_c.ggml_rope_ext_inplace(ctx, k_rope, shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
        }

        // convert to f32 -> RoPE -> convert back, on whole rows as a head is
        // not always a multiple of the block size
        var tmp = mod.impl.llama_c.ggml_reshape_3d(ctx, mod.impl.llama_c.ggml_cast(ctx, k, mod.impl.llama_c.GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

        // rotate back
        if (rot) |r| {
            tmp = mod.graph.mulMatHadamard(ctx, tmp, r);
        }

        // the RMS norm commutes with RoPE, but the weight does not
        if (rp.k_norm) |kn| {
            tmp = mod.impl.llama_c.ggml_div(ctx, tmp, kn);
        }

        tmp = mod.impl.llama_c.ggml_rope_ext(ctx, tmp, shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
        if (rp.n_offs > 0) {
            tmp = mod.impl.llama_c.ggml_rope_set_offset(tmp, rp.n_offs);
        }

        if (rp.k_norm) |kn| {
            tmp = mod.impl.llama_c.ggml_mul(ctx, tmp, kn);
        }

        // rotate fwd
        if (rot) |r| {
            tmp = mod.graph.mulMatHadamard(ctx, tmp, r);
        }

        return mod.impl.llama_c.ggml_cpy(ctx, tmp, k);
    }

    /// Ports `llama_kv_cache`'s `build_graph_shift` (llama-kv-cache.cpp:2336 @1579b0254).
    fn buildGraphShift(self: *const KvCache, res: *mod.graph.Result, lctx: *mod.context.Context) *mod.impl.llama_c.ggml_cgraph {
        mod.impl.assert(self.other == null, "llama-kv-cache.cpp", 2338, "!other");
        const ctx = res.getCtx();
        const gf = res.getGf();

        const inp = std.heap.c_allocator.create(InpKShift) catch oom();
        inp.* = .{ .kv_self = self };
        inp.k_shift = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, @as(i64, self.getSize()) * self.n_stream);
        mod.impl.llama_c.ggml_set_input(inp.k_shift);

        const cparams = lctx.getCparams();
        for (self.layers.items) |*layer| {
            const il = layer.il;
            if (!self.hparams.hasRope(il)) continue;

            const cur = self.buildRopeShift(cparams, ctx, layer.k, inp.k_shift.?, layer.k_rot, il);
            mod.impl.llama_c.ggml_build_forward_expand(gf, cur);
        }
        _ = res.addInput(InpKShift, inp);
        return gf;
    }

    /// Ports `llama_kv_cache`'s `state_write` (llama-kv-cache.cpp:2367 @1579b0254).
    /// A partial state holds only the SWA caches, so a cache without SWA
    /// writes nothing under `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`.
    pub fn stateWrite(self: *const KvCache, w: mod.io.Writer, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        if (self.other != null) return;

        if ((flags & mod.impl.llama_c.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0 and self.swa_type == .none) {
            return;
        }
        try w.writeValue(self.n_stream, exc);
        for (0..self.n_stream) |s| {
            var cr: CellRanges = .{ .strm = @intCast(s) };
            defer cr.data.deinit(std.heap.c_allocator);
            var cell_count: u32 = 0;
            const cl = &self.cells()[s];

            // The ranges of cells holding the sequence, or any when -1.
            var cell_range_begin: u32 = cl.size();
            for (0..cl.size()) |i_| {
                const i: u32 = @intCast(i_);
                var add_cell = !cl.isEmpty(i) and (seq_id == -1 or cl.seqHas(i, seq_id));
                // A cell the SWA masks is not saved.
                if (add_cell and seq_id != -1) {
                    add_cell = !mod.hparams.Hparams.isMaskedSwa(self.n_swa, self.swa_type, cl.posGet(i), cl.seqPosMax(seq_id));
                }
                if (add_cell) {
                    cell_count += 1;
                    if (cell_range_begin == cl.size()) cell_range_begin = i;
                } else if (cell_range_begin != cl.size()) {
                    cr.data.append(std.heap.c_allocator, .{ cell_range_begin, i }) catch oom();
                    cell_range_begin = cl.size();
                }
            }
            if (cell_range_begin != cl.size()) cr.data.append(std.heap.c_allocator, .{ cell_range_begin, cl.size() }) catch oom();

            var check: u32 = 0;
            for (cr.data.items) |r| check += r[1] - r[0];
            mod.impl.assert(cell_count == check, "llama-kv-cache.cpp", 2425, "cell_count == cell_count_check");

            try w.writeValue(cell_count, exc);
            if (cell_count == 0) continue;
            try self.stateWriteMeta(w, &cr, seq_id, exc);
            try self.stateWriteData(w, &cr, exc);
        }
    }

    const CellRanges = struct {
        strm: u32,
        /// `[from, to)`.
        data: std.ArrayList([2]u32) = .empty,
    };

    /// Ports `llama_kv_cache`'s `state_read` (llama-kv-cache.cpp:2439 @1579b0254).
    pub fn stateRead(self: *KvCache, r: mod.io.Reader, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        return self.stateReadSinfo(r, seq_id, flags, null, null, exc);
    }

    /// Ports `llama_kv_cache`'s `state_read_sinfo` (llama-kv-cache.cpp:2443
    /// @1579b0254): `state_read`, plus the cells the restored tokens went
    /// to. A cache mirroring another (the qwen4exp indexer) must not search
    /// for cells of its own: two searches agree only by luck.
    ///
    /// Parameters:
    /// - `sinfos_out`: when set, replaced with the layout used, one entry
    ///   per stream; a stream with no cells leaves an empty one. The
    ///   caller's to `deinit`.
    /// - `sinfos_in`: when set, the layout to use instead of searching, one
    ///   entry per stream, each holding the blob's cell count.
    ///
    /// Return: nothing, or `error.Thrown`.
    pub fn stateReadSinfo(self: *KvCache, r: mod.io.Reader, seq_id: i32, flags: u32, sinfos_out: ?*std.ArrayList(SlotInfo), sinfos_in: ?[]const SlotInfo, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        if (self.other != null) return;

        if ((flags & mod.impl.llama_c.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0 and self.swa_type == .none) {
            return;
        }
        mod.impl.assert(seq_id == -1 or (seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len), "llama-kv-cache.cpp", 2459, "seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size())");

        if (sinfos_out) |out| {
            for (out.items) |*si| si.deinit();
            out.clearRetainingCapacity();
            out.appendNTimes(std.heap.c_allocator, .{}, self.n_stream) catch oom();
        }

        if (sinfos_in) |in| {
            if (in.len != self.n_stream) return exc.throw(.runtime_error, "failed to restore kv cache: mirrored slot layout has the wrong stream count", .{});
        }

        const n_stream_cur = try r.readValue(u32, exc);
        if (n_stream_cur != self.n_stream) return exc.throw(.runtime_error, "n_stream mismatch", .{});

        // A whole-context restore replaces every stream: empty the cache
        // once here, since `clear` resets all streams at once.
        if (seq_id == -1) self.clear(true);

        for (0..self.n_stream) |s| {
            const cell_count = try r.readValue(u32, exc);
            if (cell_count == 0) {
                // A mirrored cache must be empty here too, or the two no
                // longer agree cell for cell.
                if (sinfos_in) |in| {
                    if (!in[s].isEmpty()) return exc.throw(.runtime_error, "failed to restore kv cache: mirrored cache holds cells this one does not", .{});
                }
                continue;
            }
            const strm: u32 = if (seq_id == -1) @intCast(s) else self.seq_to_stream.items[@intCast(seq_id)];

            var sinfo: SlotInfo = .{};
            defer sinfo.deinit();

            var res = try self.stateReadMeta(r, strm, cell_count, &sinfo, seq_id, if (sinfos_in) |in| &in[s] else null, exc);
            if (res) {
                // The C++ catches any exception from reading the data.
                var inner: mod.impl.Exception = .{};
                res = self.stateReadData(r, strm, cell_count, &sinfo, &inner) catch false;
            }
            if (!res) {
                self.stateClearSinfo(seq_id, strm, &sinfo);
                return exc.throw(.runtime_error, "failed to restore kv cache", .{});
            }

            if (sinfos_out) |out| {
                out.items[s] = sinfo;
                sinfo = .{};
            }
        }
    }

    /// Ports `llama_kv_cache`'s `state_clear` (llama-kv-cache.cpp:2999
    /// @1579b0254): undo a `state_read` of `seq_id`, -1 for the whole cache,
    /// that another memory module failed to complete. A cell another
    /// sequence still uses keeps its data.
    ///
    /// Return: nothing.
    pub fn stateClear(self: *KvCache, seq_id: i32) void {
        if (seq_id == -1) {
            self.clear(true);
            return;
        }

        mod.impl.assert(seq_id >= 0 and @as(usize, @intCast(seq_id)) < self.seq_to_stream.items.len, "llama-kv-cache.cpp", 3005, "seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()");

        const strm = self.seq_to_stream.items[@intCast(seq_id)];
        const cl = &self.cells()[strm];

        var sinfo: SlotInfo = .{ .s0 = strm, .s1 = strm };
        defer sinfo.deinit();
        sinfo.resize(1);
        sinfo.strm.items[0] = @intCast(strm);

        var i: u32 = 0;
        while (i < cl.size()) : (i += 1) {
            if (cl.seqHas(i, seq_id) and cl.seqCount(i) == 1) {
                sinfo.idxs.items[0].append(std.heap.c_allocator, i) catch oom();
            }
        }

        self.stateClearSinfo(seq_id, strm, &sinfo);
    }

    /// Ports `llama_kv_cache`'s `state_clear` over a slot info
    /// (llama-kv-cache.cpp:3028 @1579b0254): forget the sequence, and zero
    /// the K and V of the cells a failed restore wrote -- attention can
    /// still read the data of free cells. The ranges cleared mirror
    /// `stateReadData`'s writes.
    fn stateClearSinfo(self: *KvCache, seq_id: i32, strm: u32, sinfo: *const SlotInfo) void {
        if (seq_id == -1) {
            self.clear(true);
            return;
        }

        _ = self.seqRm(seq_id, -1, -1);

        if (sinfo.isEmpty() or sinfo.size() == 0) return;

        const cl = &self.cells()[strm];

        const cell_count: usize = sinfo.size();
        const contiguous = sinfo.isContiguous();
        const idxs = sinfo.idxs.items[0].items;

        for (self.layers.items) |*layer| {
            const il = layer.il;
            const n_embd_k_gqa = self.hparams.nEmbdKGqa(il);
            const k = layer.k_stream.items[strm];
            const k_size_row = mod.impl.llama_c.ggml_row_size(k.type, n_embd_k_gqa);

            if (contiguous) {
                mod.impl.llama_c.ggml_backend_tensor_memset(k, 0, sinfo.head() * k_size_row, cell_count * k_size_row);
            } else {
                for (idxs) |idx| mod.impl.llama_c.ggml_backend_tensor_memset(k, 0, idx * k_size_row, k_size_row);
            }
        }

        for (self.layers.items) |*layer| {
            const il = layer.il;
            const n_embd_v_gqa = self.hparams.nEmbdVGqa(il);
            const v = layer.v_stream.items[strm] orelse continue;

            if (!self.v_trans) {
                const v_size_row = mod.impl.llama_c.ggml_row_size(v.type, n_embd_v_gqa);
                if (contiguous) {
                    mod.impl.llama_c.ggml_backend_tensor_memset(v, 0, sinfo.head() * v_size_row, cell_count * v_size_row);
                } else {
                    for (idxs) |idx| mod.impl.llama_c.ggml_backend_tensor_memset(v, 0, idx * v_size_row, v_size_row);
                }
            } else {
                const v_size_el = mod.impl.llama_c.ggml_type_size(v.type);
                const n_cells: usize = cl.size();
                if (contiguous) {
                    const h: usize = sinfo.head();
                    for (0..n_embd_v_gqa) |j| mod.impl.llama_c.ggml_backend_tensor_memset(v, 0, (h + j * n_cells) * v_size_el, cell_count * v_size_el);
                } else {
                    for (0..n_embd_v_gqa) |j| {
                        for (idxs) |idx| mod.impl.llama_c.ggml_backend_tensor_memset(v, 0, (idx + j * n_cells) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }

    /// Ports `llama_kv_cache`'s `state_write_meta` (llama-kv-cache.cpp:2517 @1579b0254).
    fn stateWriteMeta(self: *const KvCache, w: mod.io.Writer, cr: *const CellRanges, seq_id: i32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const cl = &self.cells()[cr.strm];
        var seq_ids: std.ArrayList(i32) = .empty;
        defer seq_ids.deinit(std.heap.c_allocator);
        for (cr.data.items) |range| {
            var i = range[0];
            while (i < range[1]) : (i += 1) {
                seq_ids.clearRetainingCapacity();
                var cur: i32 = 0;
                while (cur < @as(i32, @intCast(self.n_seq_max))) : (cur += 1) {
                    if (cur == seq_id or seq_id == -1) {
                        if (cl.seqHas(i, cur)) seq_ids.append(std.heap.c_allocator, cur) catch oom();
                    }
                }
                const pos = cl.posGet(i);
                const n_seq_id: u32 = @intCast(seq_ids.items.len);
                try w.writeValue(pos, exc);
                try w.writeValue(n_seq_id, exc);
                if (self.hasCellExt()) try w.writeValue(cl.extGet(i), exc);
                for (seq_ids.items) |sid| try w.writeValue(sid, exc);
            }
        }
    }

    /// Ports `llama_kv_cache`'s `state_write_data` (llama-kv-cache.cpp:2550
    /// @1579b0254). Since v0.6.0 the rotation sizes follow the layer count.
    fn stateWriteData(self: *const KvCache, w: mod.io.Writer, cr: *const CellRanges, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const cl = &self.cells()[cr.strm];
        const v_trans: u32 = @intFromBool(self.v_trans);
        const n_layer: u32 = @intCast(self.layers.items.len);
        try w.writeValue(v_trans, exc);
        try w.writeValue(n_layer, exc);
        try w.writeValue(self.n_rot_k, exc);
        try w.writeValue(self.n_rot_v, exc);

        // All the keys first, a row per cell, a range at a time.
        for (self.layers.items) |*layer| {
            const n_embd_k_gqa: i64 = self.hparams.nEmbdKGqa(layer.il);
            const k = layer.k_stream.items[cr.strm];
            const k_type_i: i32 = @intCast(k.type);
            try w.writeValue(k_type_i, exc);
            const k_size_row: u64 = mod.impl.llama_c.ggml_row_size(k.type, n_embd_k_gqa);
            try w.writeValue(k_size_row, exc);
            for (cr.data.items) |range| {
                const range_size: usize = range[1] - range[0];
                try w.writeTensor(k, range[0] * k_size_row, range_size * k_size_row, exc);
            }
        }

        if (!self.v_trans) {
            for (self.layers.items) |*layer| {
                const n_embd_v_gqa: i64 = self.hparams.nEmbdVGqa(layer.il);
                const v = layer.v_stream.items[cr.strm] orelse continue;
                const v_type_i: i32 = @intCast(v.type);
                try w.writeValue(v_type_i, exc);
                const v_size_row: u64 = mod.impl.llama_c.ggml_row_size(v.type, n_embd_v_gqa);
                try w.writeValue(v_size_row, exc);
                for (cr.data.items) |range| {
                    const range_size: usize = range[1] - range[0];
                    try w.writeTensor(v, range[0] * v_size_row, range_size * v_size_row, exc);
                }
            }
        } else {
            // Transposed: each row's elements for every range.
            const kv_size: u32 = cl.size();
            for (self.layers.items) |*layer| {
                const n_embd_v_gqa: u32 = self.hparams.nEmbdVGqa(layer.il);
                const v = layer.v_stream.items[cr.strm] orelse continue;
                const v_type_i: i32 = @intCast(v.type);
                try w.writeValue(v_type_i, exc);
                const v_size_el: u32 = @intCast(mod.impl.llama_c.ggml_type_size(v.type));
                try w.writeValue(v_size_el, exc);
                try w.writeValue(n_embd_v_gqa, exc);
                for (0..n_embd_v_gqa) |j| {
                    for (cr.data.items) |range| {
                        const range_size: usize = range[1] - range[0];
                        const src_offset = (range[0] + j * kv_size) * v_size_el;
                        try w.writeTensor(v, src_offset, range_size * v_size_el, exc);
                    }
                }
            }
        }
    }

    /// Ports `llama_kv_cache`'s `state_read_meta` (llama-kv-cache.cpp:2651
    /// @1579b0254). `sinfo_in`, when set, replaces the `find_slot`: the
    /// caller gives the cells.
    ///
    /// Return: false on an inconsistency, which the C++ logs; `error.Thrown`
    /// when the stream runs out.
    fn stateReadMeta(self: *KvCache, r: mod.io.Reader, strm: u32, cell_count: u32, sinfo: *SlotInfo, dest_seq_id_: i32, sinfo_in: ?*const SlotInfo, exc: *mod.impl.Exception) mod.impl.Thrown!bool {
        const func = "state_read_meta";
        var dest_seq_id = dest_seq_id_;
        const cl = &self.cells()[strm];
        const head = &self.v_heads.items[strm];

        if (dest_seq_id != -1) {
            // A single sequence.
            if (cell_count > cl.size()) {
                mod.impl.logError("%s: not enough cells in kv cache\n", .{func});
                return false;
            }

            _ = self.seqRm(dest_seq_id, -1, -1);

            var balloc = mod.batch.BatchAllocr.init(self.hparams.nPosPerEmbd(), false);
            defer balloc.deinit();
            var ubatch = balloc.ubatchReserve(cell_count, 1);
            defer ubatch.release();
            ubatch.seq_id_unq[0] = dest_seq_id;

            // The ext as it was saved, put back after `applyUbatch`.
            var exts: std.ArrayList(mod.kv_cells.CellExt) = .empty;
            defer exts.deinit(std.heap.c_allocator);
            if (self.hasCellExt()) exts.appendNTimes(std.heap.c_allocator, .{}, cell_count) catch oom();

            for (0..cell_count) |i| {
                const pos = try r.readValue(i32, exc);
                const n_seq_id = try r.readValue(u32, exc);
                if (n_seq_id != 1) {
                    mod.impl.logError("%s: invalid seq_id-agnostic kv cell\n", .{func});
                    return false;
                }
                if (self.hasCellExt()) {
                    const ext = try r.readValue(mod.kv_cells.CellExt, exc);
                    if (self.hparams.nPosPerEmbd() > 1) {
                        ubatch.pos[i + ubatch.n_tokens] = ext.y;
                        ubatch.pos[i + ubatch.n_tokens * 2] = ext.x;
                    }
                    // `applyUbatch` restores ext.tok from the ubatch's tokens.
                    ubatch.token[i] = ext.tok;
                    exts.items[i] = ext;
                }
                // Read the sequence id and discard it: dest_seq_id replaces it.
                _ = try r.readValue(i32, exc);
                ubatch.pos[i] = pos;
                ubatch.n_seq_id[i] = @intCast(n_seq_id);
                ubatch.seq_id[i] = @ptrCast(&dest_seq_id);
            }

            if (sinfo_in) |in| {
                // This cache mirrors another: it takes that cache's layout
                // instead of searching for its own cells.
                if (in.isEmpty() or in.nStream() != 1 or in.idxs.items[0].items.len != cell_count) {
                    mod.impl.logError("%s: mirrored slot layout holds %d cells, this cache restores %d\n", .{ func, @as(c_int, if (in.isEmpty()) 0 else @intCast(in.idxs.items[0].items.len)), cell_count });
                    return false;
                }

                sinfo.deinit();
                sinfo.* = in.clone();

                // The layout is cell indices: it means the same in both
                // caches only while their streams line up.
                sinfo.s0 = strm;
                sinfo.s1 = strm;
                sinfo.strm.items[0] = @intCast(strm);

                // `seqRm` above freed exactly the cells this sequence held;
                // anything else in the way is a cache already drifted, which
                // this restore must not hide.
                for (0..cell_count) |i| {
                    const idx = sinfo.idxs.items[0].items[i];
                    if (idx >= cl.size() or !cl.isEmpty(idx)) {
                        mod.impl.logError("%s: cell %u of the mirrored slot layout is not free\n", .{ func, idx });
                        return false;
                    }
                }
            } else {
                sinfo.* = self.findSlot(&ubatch, false);
                if (sinfo.isEmpty()) {
                    mod.impl.logError("%s: failed to find %d available cells in kv cache\n", .{ func, cell_count });
                    return false;
                }
            }

            // `applyUbatch` rebuilds the ext from the ubatch; only ext.tok
            // and M-RoPE's 2D position round-trip through it.
            self.applyUbatch(sinfo, &ubatch);

            // That ubatch is built with this cache's own n_pos_per_embd: a
            // cache without M-RoPE mirroring one with it (the qwen4exp QSA
            // indexer) would drop x and y. Put the saved ext back, as the
            // whole-context path does.
            for (exts.items, 0..) |ext, i| cl.extSet(sinfo.idxs.items[0].items[i], ext);

            mod.impl.logDebug("%s: cell_count = %d, dest_seq_id = %d\n", .{ func, cell_count, dest_seq_id });

            // Every cell was allocated with the right sequence and position.
            mod.impl.assert(sinfo.nStream() == 1, "llama-kv-cache.cpp", 2763, "sinfo.n_stream() == 1");
            mod.impl.assert(sinfo.idxs.items[0].items.len == cell_count, "llama-kv-cache.cpp", 2764, "sinfo.idxs[0].size() == cell_count");
            for (0..cell_count) |i| {
                const idx = sinfo.idxs.items[0].items[i];
                mod.impl.assert(cl.posGet(idx) == ubatch.pos[i], "llama-kv-cache.cpp", 2767, "cells.pos_get(idx) == ubatch.pos[i]");
                mod.impl.assert(cl.seqHas(idx, dest_seq_id), "llama-kv-cache.cpp", 2768, "cells.seq_has(idx, dest_seq_id)");
            }
        } else {
            // The whole cache.
            if (cell_count > cl.size()) {
                mod.impl.logError("%s: not enough cells in kv cache\n", .{func});
                return false;
            }

            // The cells go in from 0, so a mirrored cache lands on the same
            // ones as long as it restores the same count.
            if (sinfo_in) |in| {
                if (in.isEmpty() or in.nStream() != 1 or in.idxs.items[0].items.len != cell_count) {
                    mod.impl.logError("%s: mirrored slot layout holds %d cells, this cache restores %d\n", .{ func, @as(c_int, if (in.isEmpty()) 0 else @intCast(in.idxs.items[0].items.len)), cell_count });
                    return false;
                }
            }

            for (0..cell_count) |i_| {
                const i: u32 = @intCast(i_);
                const pos = try r.readValue(i32, exc);
                const n_seq_id = try r.readValue(u32, exc);
                cl.posSet(i, pos);
                if (self.hasCellExt()) cl.extSet(i, try r.readValue(mod.kv_cells.CellExt, exc));
                for (0..n_seq_id) |_| {
                    const seq_id = try r.readValue(i32, exc);
                    if (seq_id < 0 or @as(u32, @bitCast(seq_id)) >= self.n_seq_max) {
                        mod.impl.logError("%s: invalid seq_id, %d is out of range [0, %u)\n", .{ func, seq_id, self.n_seq_max });
                        return false;
                    }
                    cl.seqAdd(i, seq_id);
                }
            }
            // A contiguous slot for the whole cache.
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.resize(1);
            sinfo.strm.items[0] = @intCast(strm);
            sinfo.idxs.items[0].resize(std.heap.c_allocator, cell_count) catch oom();
            for (sinfo.idxs.items[0].items, 0..) |*x, i| x.* = @intCast(i);
            head.* = 0;
        }
        return true;
    }

    /// Ports `llama_kv_cache`'s `state_read_data` (llama-kv-cache.cpp:2829
    /// @1579b0254): the scatter reads are batched per contiguous run of
    /// destination cells, `[from, to)` as the cell ranges are.
    fn stateReadData(self: *KvCache, r: mod.io.Reader, strm: u32, cell_count: u32, sinfo: *const SlotInfo, exc: *mod.impl.Exception) mod.impl.Thrown!bool {
        const func = "state_read_data";
        const cl = &self.cells()[strm];

        var runs: std.ArrayList([2]u32) = .empty;
        defer runs.deinit(std.heap.c_allocator);
        if (cell_count > 0) {
            const idxs = sinfo.idxs.items[0].items;
            var i_0: u32 = 0;
            while (i_0 < cell_count) {
                var i_1 = i_0 + 1;
                while (i_1 < cell_count and idxs[i_1] == idxs[i_1 - 1] +% 1) i_1 += 1;
                runs.append(std.heap.c_allocator, .{ idxs[i_0], idxs[i_1 - 1] +% 1 }) catch oom();
                i_0 = i_1;
            }
        }

        const v_trans = try r.readValue(u32, exc);
        const n_layer = try r.readValue(u32, exc);
        const n_rot_k_ref = try r.readValue(u32, exc);
        const n_rot_v_ref = try r.readValue(u32, exc);

        if (n_layer != self.layers.items.len) {
            mod.impl.logError("%s: mismatched layer count (%u instead of %u)\n", .{ func, n_layer, @as(u32, @intCast(self.layers.items.len)) });
            return false;
        }
        if (cell_count > cl.size()) {
            mod.impl.logError("%s: not enough cells in kv cache to restore state (%u > %u)\n", .{ func, cell_count, cl.size() });
            return false;
        }
        if (self.v_trans != (v_trans != 0)) {
            mod.impl.logError("%s: incompatible V transposition\n", .{func});
            return false;
        }
        if (n_rot_k_ref != self.n_rot_k) {
            mod.impl.logError("%s: incompatible key rotation (%u instead of %u)\n", .{ func, n_rot_k_ref, self.n_rot_k });
            return false;
        }
        if (n_rot_v_ref != self.n_rot_v) {
            mod.impl.logError("%s: incompatible value rotation (%u instead of %u)\n", .{ func, n_rot_v_ref, self.n_rot_v });
            return false;
        }

        // Each layer's keys, a row per cell.
        for (self.layers.items) |*layer| {
            const il = layer.il;
            const n_embd_k_gqa: i64 = self.hparams.nEmbdKGqa(il);
            const k = layer.k_stream.items[strm];
            const k_type_i_ref = try r.readValue(i32, exc);
            const k_type_i: i32 = @intCast(k.type);
            if (k_type_i != k_type_i_ref) {
                mod.impl.logError("%s: mismatched key type (%d != %d, layer %d)\n", .{ func, k_type_i, k_type_i_ref, il });
                return false;
            }
            const k_size_row_ref = try r.readValue(u64, exc);
            const k_size_row = mod.impl.llama_c.ggml_row_size(k.type, n_embd_k_gqa);
            if (k_size_row != k_size_row_ref) {
                mod.impl.logError("%s: mismatched key row size (%zu != %zu, layer %d)\n", .{ func, k_size_row, @as(usize, @intCast(k_size_row_ref)), il });
                return false;
            }
            for (runs.items) |run| try r.readTensor(k, @as(usize, run[0]) * k_size_row, @as(usize, run[1] - run[0]) * k_size_row, exc);
        }

        if (!self.v_trans) {
            for (self.layers.items) |*layer| {
                const il = layer.il;
                const n_embd_v_gqa: i64 = self.hparams.nEmbdVGqa(il);
                const v = layer.v_stream.items[strm] orelse continue;
                const v_type_i_ref = try r.readValue(i32, exc);
                const v_type_i: i32 = @intCast(v.type);
                if (v_type_i != v_type_i_ref) {
                    mod.impl.logError("%s: mismatched value type (%d != %d, layer %d)\n", .{ func, v_type_i, v_type_i_ref, il });
                    return false;
                }
                const v_size_row_ref = try r.readValue(u64, exc);
                const v_size_row = mod.impl.llama_c.ggml_row_size(v.type, n_embd_v_gqa);
                if (v_size_row != v_size_row_ref) {
                    mod.impl.logError("%s: mismatched value row size (%zu != %zu, layer %d)\n", .{ func, v_size_row, @as(usize, @intCast(v_size_row_ref)), il });
                    return false;
                }
                for (runs.items) |run| try r.readTensor(v, @as(usize, run[0]) * v_size_row, @as(usize, run[1] - run[0]) * v_size_row, exc);
            }
        } else {
            // Each layer's values, transposed.
            for (self.layers.items) |*layer| {
                const il = layer.il;
                const n_embd_v_gqa: u32 = self.hparams.nEmbdVGqa(il);
                const v = layer.v_stream.items[strm] orelse continue;
                const v_type_i_ref = try r.readValue(i32, exc);
                const v_type_i: i32 = @intCast(v.type);
                if (v_type_i != v_type_i_ref) {
                    mod.impl.logError("%s: mismatched value type (%d != %d, layer %d)\n", .{ func, v_type_i, v_type_i_ref, il });
                    return false;
                }
                const v_size_el_ref = try r.readValue(u32, exc);
                const v_size_el = mod.impl.llama_c.ggml_type_size(v.type);
                if (v_size_el != v_size_el_ref) {
                    mod.impl.logError("%s: mismatched value element size (%zu != %zu, layer %d)\n", .{ func, v_size_el, @as(usize, v_size_el_ref), il });
                    return false;
                }
                const n_embd_v_gqa_ref = try r.readValue(u32, exc);
                if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                    mod.impl.logError("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", .{ func, n_embd_v_gqa, n_embd_v_gqa_ref, il });
                    return false;
                }
                for (0..n_embd_v_gqa) |j| {
                    for (runs.items) |run| try r.readTensor(v, (@as(usize, run[0]) + j * cl.size()) * v_size_el, @as(usize, run[1] - run[0]) * v_size_el, exc);
                }
            }
        }
        return true;
    }

    // -------------------------------------------------------------------------
    // The memory interface

    pub fn memoryOf(self: *KvCache) mod.memory.Memory {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: mod.memory.Memory.VTable = .{
        .initBatch = vtInitBatch,
        .initFull = vtInitFull,
        .initUpdate = vtInitUpdate,
        .getCanShift = vtGetCanShift,
        .clear = vtClear,
        .seqRm = vtSeqRm,
        .seqCp = vtSeqCp,
        .seqKeep = vtSeqKeep,
        .seqAdd = vtSeqAdd,
        .seqDiv = vtSeqDiv,
        .seqPosMin = vtSeqPosMin,
        .seqPosMax = vtSeqPosMax,
        .memoryBreakdown = vtMemoryBreakdown,
        .stateWrite = vtStateWrite,
        .stateRead = vtStateRead,
        .destroy = vtDestroy,
    };

    fn from(p: *anyopaque) *KvCache {
        return @ptrCast(@alignCast(p));
    }
    fn vtInitBatch(p: *anyopaque, balloc: *mod.batch.BatchAllocr, n_ubatch: u32, embd_all: bool) mod.memory.Context {
        return from(p).initBatch(balloc, n_ubatch, embd_all).contextOf();
    }
    fn vtInitFull(p: *anyopaque) mod.memory.Context {
        return from(p).initFull().contextOf();
    }
    fn vtInitUpdate(p: *anyopaque, lctx: *anyopaque, optimize: bool) mod.memory.Context {
        return from(p).initUpdate(lctx, optimize).contextOf();
    }
    fn vtGetCanShift(p: *anyopaque) bool {
        return from(p).getCanShift();
    }
    fn vtClear(p: *anyopaque, data: bool) void {
        from(p).clear(data);
    }
    fn vtSeqRm(p: *anyopaque, seq_id: i32, p0: i32, p1: i32) bool {
        return from(p).seqRm(seq_id, p0, p1);
    }
    fn vtSeqCp(p: *anyopaque, a: i32, b: i32, p0: i32, p1: i32) void {
        from(p).seqCp(a, b, p0, p1);
    }
    fn vtSeqKeep(p: *anyopaque, seq_id: i32) void {
        from(p).seqKeep(seq_id);
    }
    fn vtSeqAdd(p: *anyopaque, seq_id: i32, p0: i32, p1: i32, shift: i32) void {
        from(p).seqAdd(seq_id, p0, p1, shift);
    }
    fn vtSeqDiv(p: *anyopaque, seq_id: i32, p0: i32, p1: i32, d: c_int) void {
        from(p).seqDiv(seq_id, p0, p1, d);
    }
    fn vtSeqPosMin(p: *anyopaque, seq_id: i32) i32 {
        return from(p).seqPosMin(seq_id);
    }
    fn vtSeqPosMax(p: *anyopaque, seq_id: i32) i32 {
        return from(p).seqPosMax(seq_id);
    }
    fn vtMemoryBreakdown(p: *anyopaque, out: *std.ArrayList(mod.memory.BuftSize)) void {
        from(p).memoryBreakdown(out);
    }
    fn vtStateWrite(p: *anyopaque, w: mod.io.Writer, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        return from(p).stateWrite(w, seq_id, flags, exc);
    }
    fn vtStateRead(p: *anyopaque, r: mod.io.Reader, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        return from(p).stateRead(r, seq_id, flags, exc);
    }
    fn vtDestroy(p: *anyopaque) void {
        from(p).destroy();
    }
};

fn releaseUbatches(list: *std.ArrayList(mod.batch.Ubatch)) void {
    for (list.items) |*u| u.release();
    list.deinit(std.heap.c_allocator);
}

/// Mirrors `llm_graph_input_k_shift` (llama-kv-cache.cpp:2316 @1579b0254).
const InpKShift = struct {
    /// I32 `[kv_size*n_stream]`.
    k_shift: ?*mod.impl.llama_c.ggml_tensor = null,
    kv_self: *const KvCache,

    /// Ports `llm_graph_input_k_shift`'s `set_input` (llama-kv-cache.cpp:2328
    /// @1579b0254): a shift the scheduler gave no buffer is not set.
    pub fn setInput(self: *InpKShift, _: ?*const mod.batch.Ubatch) void {
        if (self.k_shift) |t| {
            if (t.buffer != null) self.kv_self.setInputKShift(t);
        }
    }
};

/// Ports `get_kv_rows_slices` (llama-kv-cache.cpp:1362 @1579b0254): per
/// slice, the sequences whose cells form its list, and the smallest
/// position the SWA does not mask.
///
/// Return: the slices, the caller's to free with `freeRowsSlices`.
fn getKvRowsSlices(ubatch: *const mod.batch.Ubatch, n_slices: u32, n_swa: u32, swa_type: mod.hparams.SwaType) std.ArrayList(mod.kv_cells.RowsSlice) {
    var res: std.ArrayList(mod.kv_cells.RowsSlice) = .empty;
    res.appendNTimes(std.heap.c_allocator, .{}, n_slices) catch oom();

    if (n_slices == 1) {
        res.items[0].seq_ids.appendSlice(std.heap.c_allocator, ubatch.seq_id_unq[0..ubatch.n_seqs_unq]) catch oom();
    } else {
        const n_tps = ubatch.n_tokens / n_slices;

        for (0..n_slices) |s| {
            res.items[s].seq_ids.append(std.heap.c_allocator, ubatch.seq_id[s * n_tps][0]) catch oom();
        }
    }

    // The cells below these positions are masked by the SWA for every
    // token of the slice, only for SWA types that mask more cells as the
    // token's position grows.
    if (n_swa == 0 or (swa_type != .standard and swa_type != .chunked)) {
        return res;
    }

    const n_tps = ubatch.n_tokens / n_slices;
    const swa: i32 = @bitCast(n_swa);

    for (0..n_slices) |s| {
        var p = ubatch.pos[s * n_tps];
        for (1..n_tps) |i| {
            p = @min(p, ubatch.pos[s * n_tps + i]);
        }

        res.items[s].p_min = if (swa_type == .standard) p -% swa +% 1 else @divTrunc(p, swa) *% swa;
    }

    return res;
}

fn freeRowsSlices(list: *std.ArrayList(mod.kv_cells.RowsSlice)) void {
    for (list.items) |*sl| sl.deinit();
    list.deinit(std.heap.c_allocator);
}

// -----------------------------------------------------------------------------
// The KQ mask

/// Mirrors `args_set_input_attn_mask` (llama-kv-cache.cpp:1695 @1579b0254).
const MaskArgs = struct {
    hparams: *const mod.hparams.Hparams,
    ubatch: *const mod.batch.Ubatch,
    cells: []const mod.kv_cells.KvCells,
    seq_to_stream: []const u32,
    n_swa: u32,
    swa_type: mod.hparams.SwaType,
    n_kv: i64,
    n_stream: i64,
    n_tps: i64,
    /// The cell of each mask column per stream, null when the columns are
    /// the cells.
    rows: ?[*]const i32 = null,
    /// Every token of a sequence reuses the mask row of its first one
    /// (DSpark's draft blocks).
    block_uniform: bool = false,
};

fn maskDispatch(comptime T: type, args: MaskArgs, data: [*]T, causal: bool, swa: bool, is_2d: bool, alibi: bool) void {
    inline for (.{ false, true }) |cz| {
        inline for (.{ false, true }) |sw| {
            inline for (.{ false, true }) |d2| {
                inline for (.{ false, true }) |al| {
                    if (causal == cz and swa == sw and is_2d == d2 and alibi == al) {
                        return setInputAttnMaskImpl(T, cz, sw, d2, al, args, data);
                    }
                }
            }
        }
    }
}

fn maskCast(comptime T: type, v: f32) T {
    if (T == u16) return mod.impl.llama_c.ggml_fp32_to_fp16(v);
    return v;
}

/// Ports `set_input_attn_mask_impl` (llama-kv-cache.cpp:1717 @1579b0254).
///
/// For tokens of the same sequence the mask is mostly the same, so the row
/// of the first token of each sequence is copied and only the cells near
/// the batch's positions are revisited -- not with ALiBi. With `rows`, a
/// column is a cell of the stream's list rather than the cell itself.
fn setInputAttnMaskImpl(comptime T: type, comptime causal: bool, comptime swa: bool, comptime is_2d: bool, comptime alibi: bool, args: MaskArgs, data: [*]T) void {
    const ubatch = args.ubatch;
    const n_kv: usize = @intCast(args.n_kv);
    const n_tps: usize = @intCast(args.n_tps);
    const mask_keep = maskCast(T, 0.0);
    const mask_drop = maskCast(T, -std.math.inf(f32));

    // The smallest position of each sequence in the batch.
    var seq_pos_min: [mod.cparams.max_seq]i32 = @splat(std.math.maxInt(i32));
    // The first token of each sequence, for mask rows shared within a
    // sequence.
    var seq_first: [mod.cparams.max_seq]u32 = @splat(ubatch.n_tokens);
    for (0..ubatch.n_tokens) |i| {
        const seq_id: usize = @intCast(ubatch.seq_id[i][0]);
        seq_pos_min[seq_id] = @min(seq_pos_min[seq_id], ubatch.pos[i]);
        seq_first[seq_id] = @min(seq_first[seq_id], @as(u32, @intCast(i)));
    }

    // Per stream: each sequence's source row and its revisited cells. The
    // C++ keys `std`'s `unordered_map`s by sequence and only looks them up.
    var seq_srct: [mod.cparams.max_seq]?u32 = undefined;
    var seq_idxs: [mod.cparams.max_seq]std.ArrayList(u32) = @splat(.empty);
    defer for (&seq_idxs) |*v| v.deinit(std.heap.c_allocator);

    for (0..@intCast(args.n_stream)) |s| {
        seq_srct = @splat(null);
        for (&seq_idxs) |*v| v.clearRetainingCapacity();

        const rows: ?[*]const i32 = if (args.rows) |r| r + s * n_kv else null;

        for (0..n_tps) |ii| {
            const i = s * n_tps + ii;
            const seq_id = ubatch.seq_id[i][0];
            const sid: usize = @intCast(seq_id);
            const cl = &args.cells[args.seq_to_stream[sid]];

            // Shared mask rows: every query of the sequence uses the row of
            // its first token.
            const iq: usize = if (args.block_uniform) seq_first[sid] else i;

            var p0: i32 = -1;
            const p1 = ubatch.pos[iq];

            // For M-RoPE.
            const p1_x: i32 = if (is_2d) ubatch.pos[iq + ubatch.n_tokens * 2] else 0;
            const p1_y: i32 = if (is_2d) ubatch.pos[iq + ubatch.n_tokens] else 0;

            const idst = n_kv * i;
            var prev = false;
            const idxs = &seq_idxs[sid];

            if (!alibi) {
                if (seq_srct[sid]) |srct| {
                    const idst_prev = n_kv * srct;
                    @memcpy(data[idst .. idst + n_kv], data[idst_prev .. idst_prev + n_kv]);
                    prev = true;
                } else {
                    idxs.clearRetainingCapacity();
                    idxs.ensureTotalCapacity(std.heap.c_allocator, ubatch.n_tokens + args.n_swa + 32) catch oom();
                    seq_srct[sid] = @intCast(i);
                }
            }

            var jj: usize = 0;
            while (jj < n_kv) : (jj += 1) {
                // The column of the mask.
                var col: u32 = @intCast(jj);
                // An existing mask for this sequence: update only its cells.
                if (!alibi and prev) {
                    if (jj >= idxs.items.len) break;
                    col = idxs.items[jj];
                }

                // The cell of the column, negative for padding.
                const jc: i32 = if (rows) |r| r[col] else @intCast(col);

                const keep: bool = blk: {
                    if (jc < 0) break :blk false;
                    const j: u32 = @intCast(jc);
                    if (cl.isEmpty(j)) break :blk false;
                    // Mask a token of another sequence.
                    if (!cl.seqHas(j, seq_id)) break :blk false;
                    p0 = cl.posGet(j);
                    if (!alibi and !prev) {
                        // Record every cell with p0 >= seq_pos_min - n_swa - 32.
                        if (p0 +% @as(i32, @intCast(args.n_swa + 32)) >= seq_pos_min[sid]) idxs.append(std.heap.c_allocator, col) catch oom();
                    }
                    if (causal) {
                        // Mask future tokens.
                        if (p0 > p1) break :blk false;
                        // The M-RoPE causal mask.
                        if (is_2d and p0 == p1) {
                            if (cl.extGet(j).is2dGt(p1_x, p1_y)) break :blk false;
                        }
                    }
                    if (swa) {
                        // See `llama_non_causal_type`: SWA_FULL applies no
                        // SWA between tokens of the current ubatch.
                        const in_span = !causal and args.hparams.non_causal_type == non_causal_type_swa_full and p0 >= seq_pos_min[sid];
                        if (!in_span and mod.hparams.Hparams.isMaskedSwa(args.n_swa, args.swa_type, p0, p1)) break :blk false;
                    }
                    break :blk true;
                };

                if (!keep) {
                    data[idst + col] = mask_drop;
                } else if (alibi) {
                    data[idst + col] = maskCast(T, @floatFromInt(-@as(i32, @intCast(@abs(p0 - p1)))));
                } else {
                    data[idst + col] = mask_keep;
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// The per-batch context

/// Ports `llama_kv_cache_context` (llama-kv-cache.h:387 @1579b0254).
pub const KvCacheContext = struct {
    status: mod.memory.Status,
    kv: ?*KvCache = null,
    lctx: ?*anyopaque = null,
    do_shift: bool = false,
    sc_info: StreamCopyInfo = .{},
    i_cur: usize = 0,
    sinfos: std.ArrayList(SlotInfo) = .empty,
    ubatches: std.ArrayList(mod.batch.Ubatch) = .empty,
    n_kv: u32 = 0,
    /// See `KvCache.getNKvRows`.
    n_kv_rows: u32 = 0,

    /// Ports the status constructor of `llama_kv_cache_context`
    /// (llama-kv-cache.cpp:3109 @1579b0254).
    pub fn createStatus(status: mod.memory.Status) *KvCacheContext {
        const self = std.heap.c_allocator.create(KvCacheContext) catch oom();
        self.* = .{ .status = status };
        return self;
    }

    /// Ports the full-cache constructor of `llama_kv_cache_context`
    /// (llama-kv-cache.cpp:3111 @1579b0254): a dummy slot, enough to build
    /// the worst-case graph.
    pub fn createFull(kv: *KvCache) *KvCacheContext {
        const self = std.heap.c_allocator.create(KvCacheContext) catch oom();
        self.* = .{ .status = .success, .kv = kv };
        self.n_kv = kv.getSize();

        // The worst case for graph reservation: only a unified cache splits
        // into per-sequence lists.
        self.n_kv_rows = if (kv.getNStream() == 1) self.n_kv else 0;
        const n_stream = kv.getNStream();
        var si: SlotInfo = .{ .s0 = 0, .s1 = n_stream - 1 };
        si.idxs.resize(std.heap.c_allocator, n_stream) catch oom();
        for (0..n_stream) |s| {
            si.strm.append(std.heap.c_allocator, @intCast(s)) catch oom();
            si.idxs.items[s] = .empty;
            si.idxs.items[s].append(std.heap.c_allocator, 0) catch oom();
        }
        self.sinfos.append(std.heap.c_allocator, si) catch oom();
        return self;
    }

    /// Ports the update constructor of `llama_kv_cache_context`
    /// (llama-kv-cache.cpp:3131 @1579b0254).
    pub fn createUpdate(kv: *KvCache, lctx: *anyopaque, do_shift: bool, sc_info: StreamCopyInfo) *KvCacheContext {
        const self = std.heap.c_allocator.create(KvCacheContext) catch oom();
        self.* = .{ .status = .success, .kv = kv, .lctx = lctx, .do_shift = do_shift, .sc_info = sc_info };
        if (!do_shift and self.sc_info.empty()) self.status = .no_update;
        return self;
    }

    /// Ports the batch constructor of `llama_kv_cache_context`
    /// (llama-kv-cache.cpp:3141 @1579b0254): takes both lists.
    pub fn createBatch(kv: *KvCache, sinfos: std.ArrayList(SlotInfo), ubatches: std.ArrayList(mod.batch.Ubatch)) *KvCacheContext {
        const self = std.heap.c_allocator.create(KvCacheContext) catch oom();
        self.* = .{ .status = .success, .kv = kv, .sinfos = sinfos, .ubatches = ubatches };
        return self;
    }

    /// Return: nothing.
    pub fn destroy(self: *KvCacheContext) void {
        self.sc_info.deinit();
        for (self.sinfos.items) |*si| si.deinit();
        self.sinfos.deinit(std.heap.c_allocator);
        releaseUbatches(&self.ubatches);
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `llama_kv_cache_context`'s `next` (llama-kv-cache.cpp:3149 @1579b0254).
    pub fn next(self: *KvCacheContext) bool {
        std.debug.assert(self.status == .success);
        self.i_cur += 1;
        return self.i_cur < self.ubatches.items.len;
    }

    /// Ports `llama_kv_cache_context`'s `apply` (llama-kv-cache.cpp:3159 @1579b0254).
    pub fn apply(self: *KvCacheContext) bool {
        std.debug.assert(!mod.memory.statusIsFail(self.status));
        // No ubatches: a cache update.
        if (self.ubatches.items.len == 0) {
            _ = self.kv.?.update(self.lctx.?, self.do_shift, &self.sc_info);
            return true;
        }
        self.kv.?.applyUbatch(&self.sinfos.items[self.i_cur], &self.ubatches.items[self.i_cur]);
        self.n_kv = self.kv.?.getNKv(&self.sinfos.items[self.i_cur]);
        self.n_kv_rows = self.kv.?.getNKvRows(&self.ubatches.items[self.i_cur]);
        return true;
    }

    /// Ports `llama_kv_cache_context`'s `get_status` (llama-kv-cache.cpp:3176 @1579b0254).
    pub fn getStatus(self: *const KvCacheContext) mod.memory.Status {
        return self.status;
    }

    /// Ports `llama_kv_cache_context`'s `get_ubatch` (llama-kv-cache.cpp:3180 @1579b0254).
    pub fn getUbatch(self: *const KvCacheContext) *const mod.batch.Ubatch {
        std.debug.assert(self.status == .success);
        return &self.ubatches.items[self.i_cur];
    }

    /// Ports `llama_kv_cache_context`'s `get_n_kv` (llama-kv-cache.cpp:3186 @1579b0254).
    pub fn getNKv(self: *const KvCacheContext) u32 {
        return self.n_kv;
    }

    /// Ports `llama_kv_cache_context`'s `get_n_kv_rows` (llama-kv-cache.cpp:3190 @1579b0254).
    pub fn getNKvRows(self: *const KvCacheContext) u32 {
        return self.n_kv_rows;
    }

    pub fn typeK(self: *const KvCacheContext) mod.impl.llama_c.enum_ggml_type {
        return self.kv.?.typeK();
    }
    pub fn typeV(self: *const KvCacheContext) mod.impl.llama_c.enum_ggml_type {
        return self.kv.?.typeV();
    }

    fn sinfo(self: *const KvCacheContext) *const SlotInfo {
        return &self.sinfos.items[self.i_cur];
    }

    pub fn getK(self: *const KvCacheContext, ctx: *mod.impl.llama_c.ggml_context, il: i32) *mod.impl.llama_c.ggml_tensor {
        return self.kv.?.getK(ctx, il, self.n_kv, self.sinfo());
    }
    pub fn getV(self: *const KvCacheContext, ctx: *mod.impl.llama_c.ggml_context, il: i32) *mod.impl.llama_c.ggml_tensor {
        return self.kv.?.getV(ctx, il, self.n_kv, self.sinfo());
    }
    /// Ports `llama_kv_cache_context`'s `get_k_scale` (llama-kv-cache.cpp:3210 @1579b0254).
    pub fn getKScale(self: *const KvCacheContext, il: i32) ?*mod.impl.llama_c.ggml_tensor {
        return self.kv.?.getKScale(il);
    }
    /// Ports `llama_kv_cache_context`'s `get_v_scale` (llama-kv-cache.cpp:3214 @1579b0254).
    pub fn getVScale(self: *const KvCacheContext, il: i32) ?*mod.impl.llama_c.ggml_tensor {
        return self.kv.?.getVScale(il);
    }
    pub fn cpyK(self: *const KvCacheContext, ctx: *mod.impl.llama_c.ggml_context, k_cur: *mod.impl.llama_c.ggml_tensor, k_idxs: *mod.impl.llama_c.ggml_tensor, il: i32) *mod.impl.llama_c.ggml_tensor {
        return self.kv.?.cpyK(ctx, k_cur, k_idxs, il, self.sinfo());
    }
    pub fn cpyV(self: *const KvCacheContext, ctx: *mod.impl.llama_c.ggml_context, v_cur: *mod.impl.llama_c.ggml_tensor, v_idxs: *mod.impl.llama_c.ggml_tensor, il: i32) *mod.impl.llama_c.ggml_tensor {
        return self.kv.?.cpyV(ctx, v_cur, v_idxs, il, self.sinfo());
    }
    pub fn buildInputKIdxs(self: *const KvCacheContext, ctx: *mod.impl.llama_c.ggml_context, ubatch: *const mod.batch.Ubatch) *mod.impl.llama_c.ggml_tensor {
        return self.kv.?.buildInputKIdxs(ctx, ubatch);
    }
    pub fn buildInputVIdxs(self: *const KvCacheContext, ctx: *mod.impl.llama_c.ggml_context, ubatch: *const mod.batch.Ubatch) *mod.impl.llama_c.ggml_tensor {
        return self.kv.?.buildInputVIdxs(ctx, ubatch);
    }
    /// Ports `llama_kv_cache_context`'s `get_k_rot` (llama-kv-cache.cpp:3234 @1579b0254).
    pub fn getKRot(self: *const KvCacheContext) []const ?*mod.impl.llama_c.ggml_tensor {
        return self.kv.?.getKRot();
    }
    /// Ports `llama_kv_cache_context`'s `get_v_rot` (llama-kv-cache.cpp:3238 @1579b0254).
    pub fn getVRot(self: *const KvCacheContext) []const ?*mod.impl.llama_c.ggml_tensor {
        return self.kv.?.getVRot();
    }
    pub fn setInputKShift(self: *const KvCacheContext, dst: *mod.impl.llama_c.ggml_tensor) void {
        self.kv.?.setInputKShift(dst);
    }
    pub fn setInputKIdxs(self: *const KvCacheContext, dst: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch) void {
        self.kv.?.setInputKIdxs(dst, ubatch, self.sinfo());
    }
    pub fn setInputVIdxs(self: *const KvCacheContext, dst: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch) void {
        self.kv.?.setInputVIdxs(dst, ubatch, self.sinfo());
    }
    /// Ports `llama_kv_cache_context`'s `set_input_attn_mask` (llama-kv-cache.cpp:3254 @1579b0254).
    pub fn setInputAttnMask(self: *const KvCacheContext, attn_mask: *const mod.graph.AttnMask, ubatch: *const mod.batch.Ubatch, causal_attn: bool) void {
        self.kv.?.setInputAttnMask(attn_mask, ubatch, causal_attn);
    }
    pub fn setInputPosBucket(self: *const KvCacheContext, dst: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch) void {
        self.kv.?.setInputPosBucket(dst, ubatch);
    }
    /// Ports `llama_kv_cache_context`'s `set_input_kpool`
    /// (llama-kv-cache.cpp:3262 @1579b0254); see `KvCache.setInputKpool`.
    pub fn setInputKpool(self: *const KvCacheContext, pool_idxs: *mod.impl.llama_c.ggml_tensor, pool_pos: *mod.impl.llama_c.ggml_tensor, pool_mask: *mod.impl.llama_c.ggml_tensor, tail_idxs: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch, kpool: u32) void {
        self.kv.?.setInputKpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, self.sinfo(), kpool, self.n_kv);
    }
    /// Ports `llama_kv_cache_context`'s `set_input_relative_pos`
    /// (llama-kv-cache.cpp:3267 @1579b0254); see `KvCache.setInputRelativePos`.
    pub fn setInputRelativePos(self: *const KvCacheContext, dst: *mod.impl.llama_c.ggml_tensor, ubatch: *const mod.batch.Ubatch, extent: u32) void {
        self.kv.?.setInputRelativePos(dst, ubatch, extent);
    }

    /// Ports `llama_kv_cache_context`'s `get_prev_tokens`
    /// (llama-kv-cache.cpp:3271 @1579b0254); see `KvCache.getPrevTokens`.
    pub fn getPrevTokens(self: *const KvCacheContext, ubatch: *const mod.batch.Ubatch, n: u32, res: *std.ArrayList(i32)) void {
        self.kv.?.getPrevTokens(ubatch, n, res);
    }

    pub fn contextOf(self: *KvCacheContext) mod.memory.Context {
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

    fn cast(p: *anyopaque) *KvCacheContext {
        return @ptrCast(@alignCast(p));
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(StreamCopyInfo);
    std.testing.refAllDecls(SlotInfo);
    std.testing.refAllDecls(KvCache);
    std.testing.refAllDecls(KvCacheContext);
}

test "the Hadamard matrix squares to the identity" {
    var m: [16]f32 = @splat(0);
    genHadamard(&m, 4);
    for (0..4) |i| {
        for (0..4) |j| {
            var acc: f32 = 0;
            for (0..4) |k| acc += m[i * 4 + k] * m[k * 4 + j];
            try std.testing.expectApproxEqAbs(@as(f32, if (i == j) 1 else 0), acc, 1e-6);
        }
    }
}
