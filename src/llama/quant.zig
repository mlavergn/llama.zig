//! Model quantization: read a GGUF, choose each tensor's type, convert it,
//! and write the result.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-quant.cpp` -- the whole file: the tensor
//!   categories, `tensor_allows_quantization`, the type-selection rules,
//!   the fallback for shapes a type cannot hold, the threaded conversion,
//!   the imatrix and prune handling, `llama_model_quantize_impl`, and the
//!   helpers `llama-ext.h` declares for the type-selection test;
//!   `target_bpw_type`, the search for a size or bpw target, is
//!   `quant_bpw.zig`'s
//! - `llama.cpp/src/llama-ext.h` -- `llama_quant_model_desc`
//! - `llama.cpp/src/llama-impl.cpp` -- `llama_format_tensor_shape`
//!
//! All at v1.1.1 (`1579b0254`). The C entry points are `api/quant.zig`'s.
//!
//! # The contract
//!
//! `llama-quant.o` exports two C functions, `llama_model_quantize` and
//! `llama_model_quantize_default_params`, and six C++-linkage helpers that
//! only `tests/test-quant-type-selection.cpp` calls. Those six are ported
//! too, as plain Zig functions, because they are what lets the
//! type-selection rules be diffed on every architecture: a file can only be
//! quantized end to end where the model's `load_arch_hparams` is ported,
//! and the helpers build their model from a descriptor instead.
//!
//! # What the C++ leaves to its platform
//!
//! - **The load mode is `LLAMA_LOAD_MODE_MMAP` on Linux and Windows and
//!   `LLAMA_LOAD_MODE_NONE` elsewhere**, the two arms of
//!   `llama_model_quantize_impl`'s `#if`: tensors are read from the mapping
//!   or into a buffer, a slab of at most `max_buf_size` bytes at a time.
//! - **Data is loaded through the weight itself**, `load_data_range`, so a
//!   block `prune_layers` renames keeps its own data.
//! - **Threads only split the work.** Every row is converted on its own,
//!   so the bytes do not depend on how many threads there are.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const builtin = @import("builtin");

/// Ports `LLAMA_QUANT_MAX_BUF_SIZE` (llama-quant.cpp:53 @1579b0254): the
/// most tensor data kept in memory while quantizing one tensor.
pub const max_buf_size_default: usize = 8 * 1024 * 1024 * 1024;

fn oom() noreturn {
    mod.impl.abort("llama-quant.cpp", 0, "out of memory");
}

fn nameOf(t: *const mod.impl.llama_c.ggml_tensor) [:0]const u8 {
    return std.mem.sliceTo(@as([*:0]const u8, @ptrCast(&t.name)), 0);
}

fn typeName(ty: mod.impl.llama_c.enum_ggml_type) [*:0]const u8 {
    return mod.impl.llama_c.ggml_type_name(ty);
}

fn contains(haystack: []const u8, needle: []const u8) bool {
    return std.mem.find(u8, haystack, needle) != null;
}

/// A key's name for the gguf API, NUL-terminated.
const KeyZ = struct {
    buf: [mod.arch.max_name + 1]u8 = undefined,

    fn init(a: mod.arch_table.Arch, kv: mod.arch_table.Kv) KeyZ {
        var self: KeyZ = .{};
        const n = mod.arch.kvName(a, kv, null);
        @memcpy(self.buf[0..n.len], n.slice());
        self.buf[n.len] = 0;
        return self;
    }

    fn ptr(self: *const KeyZ) [*:0]const u8 {
        return @ptrCast(&self.buf);
    }
};

// -----------------------------------------------------------------------------
// Tensor categories

/// Mirrors `tensor_category` (llama-quant.cpp:35 @1579b0254).
pub const Category = enum {
    token_embd,
    attention_q,
    attention_v,
    attention_k,
    attention_qkv,
    attention_kv_b,
    attention_output,
    attention_gate,
    ffn_up,
    ffn_gate,
    ffn_down,
    ffn_latent,
    output,
    other,
};

/// Ports `tensor_name_match_token_embd` (llama-quant.cpp:105 @1579b0254).
///
/// Parameters:
/// - `name`: the tensor's name.
///
/// Return: whether it is a token embedding table.
pub fn nameMatchTokenEmbd(name: []const u8) bool {
    return std.mem.eql(u8, name, "token_embd.weight") or std.mem.eql(u8, name, "per_layer_token_embd.weight");
}

/// Ports `tensor_name_match_output_weight` (llama-quant.cpp:110 @1579b0254).
///
/// Parameters:
/// - `name`: the tensor's name.
///
/// Return: whether it is the output head.
pub fn nameMatchOutputWeight(name: []const u8) bool {
    return std.mem.eql(u8, name, "output.weight");
}

/// The pattern of `tensor_name_match_unused_kv`'s static regex.
const unused_kv_pattern = "^blk\\.(\\d+)\\.attn_[kv]\\.weight$";

/// Ports `tensor_name_match_unused_kv` (llama-quant.cpp:115 @1579b0254):
/// layers sharing the KV cache of an earlier layer never run their own
/// `attn_k`/`attn_v`.
fn nameMatchUnusedKv(re: *const mod.regex.Regex, tensor_name: []const u8, n_unused_from: c_int, exc: *mod.impl.Exception) mod.impl.Thrown!bool {
    if (n_unused_from < 0) return false;

    var m = mod.regex.Match.init();
    defer m.deinit();
    if (re.tryMatch(tensor_name, &m) catch |e| return exc.throw(.runtime_error, "{s}", .{mod.regex.errorText(e)})) {
        return try stoi(tensor_name[m.position(1)..][0..m.length(1)], exc) >= n_unused_from;
    }

    return false;
}

/// Ports `tensor_get_category` (llama-quant.cpp:127 @1579b0254).
///
/// Parameters:
/// - `name`: the tensor's name.
///
/// Return: its broad category.
pub fn getCategory(name: []const u8) Category {
    if (nameMatchOutputWeight(name)) return .output;
    if (nameMatchTokenEmbd(name)) return .token_embd;
    // attn_qkv_gate is [attn_qkv | attn_gate] in one weight, the qkv rows decide its type
    if (contains(name, "attn_qkv.weight") or contains(name, "attn_qkv_gate.weight")) return .attention_qkv;
    if (contains(name, "attn_kv_b.weight")) return .attention_kv_b;
    if (contains(name, "attn_v.weight")) return .attention_v;
    if (contains(name, "attn_k.weight")) return .attention_k;
    if (contains(name, "attn_q.weight")) return .attention_q;
    if (contains(name, "attn_output.weight")) return .attention_output;
    if (contains(name, "ffn_up")) return .ffn_up;
    if (contains(name, "ffn_gate")) return .ffn_gate;
    if (contains(name, "ffn_latent")) return .ffn_latent;
    if (contains(name, "attn_gate.weight")) return .attention_gate;
    if (contains(name, "ffn_down")) return .ffn_down;
    return .other;
}

/// Ports `tensor_is_expert` (llama-quant.cpp:147 @1579b0254): whether the
/// tensor is a MoE expert tensor, used by `GGML_OP_MUL_MAT_ID`.
fn isExpert(name: []const u8) bool {
    return contains(name, "_exps.") or contains(name, "_chexps.");
}

/// Ports `category_is_attn_v` (llama-quant.cpp:153 @1579b0254): the
/// attention-v-like tensors, more sensitive to quantization.
///
/// Parameters:
/// - `cat`: the category.
///
/// Return: whether it is attention-v-like.
pub fn categoryIsAttnV(cat: Category) bool {
    return cat == .attention_v or cat == .attention_qkv or cat == .attention_kv_b;
}

// -----------------------------------------------------------------------------
// Quantization state

/// One compiled `tt_overrides` entry: `tensor_type_pattern`.
pub const Pattern = struct {
    /// The pattern's text, borrowed from the parameters.
    pattern: [*:0]const u8,
    re: mod.regex.Regex,
    type: mod.impl.llama_c.enum_ggml_type,
};

/// Ports `quantize_state_impl` (llama-quant.cpp:158 @1579b0254).
pub const State = struct {
    model: *const mod.model.Model,
    params: *const mod.impl.llama_c.llama_model_quantize_params,

    n_attention_wv: c_int = 0,
    n_ffn_down: c_int = 0,
    n_ffn_gate: c_int = 0,
    n_ffn_up: c_int = 0,
    i_attention_wv: c_int = 0,
    i_ffn_down: c_int = 0,
    i_ffn_gate: c_int = 0,
    i_ffn_up: c_int = 0,
    n_fallback: c_int = 0,
    has_imatrix: bool = false,

    /// Tied until `output.weight` is seen.
    has_tied_embeddings: bool = true,
    has_activations: bool = false,

    /// The tensor-type overrides, compiled once and queried through
    /// `tensorTypeOverrideFor`.
    tensor_type_patterns: std.ArrayList(Pattern) = .empty,
    /// The types `target_exclude` bars from the target search.
    ignored_types: [mod.impl.llama_c.GGML_TYPE_COUNT]bool = @splat(false),
    has_ignored_types: bool = false,

    /// Ports the constructor of `quantize_state_impl` (llama-quant.cpp:188
    /// @1579b0254): every override pattern is compiled, in order, and the
    /// first that fails throws its `regex_error`; then the excluded types,
    /// up to `GGML_TYPE_COUNT`, are marked.
    ///
    /// Parameters:
    /// - `model`: the model; borrowed for the state's life.
    /// - `params`: the parameters; borrowed for the state's life.
    /// - `exc`: receives what is thrown.
    ///
    /// Return: the state; free it with `deinit`.
    pub fn init(model: *const mod.model.Model, params: *const mod.impl.llama_c.llama_model_quantize_params, exc: *mod.impl.Exception) mod.impl.Thrown!State {
        var self: State = .{ .model = model, .params = params };
        errdefer self.deinit();
        if (params.tt_overrides != null) {
            var o = params.tt_overrides;
            while (o[0].pattern != null) : (o += 1) {
                const re = mod.regex.Regex.compile(std.mem.span(o[0].pattern)) catch |e|
                    return exc.throw(.runtime_error, "{s}", .{mod.regex.errorText(e)});
                self.tensor_type_patterns.append(std.heap.c_allocator, .{ .pattern = o[0].pattern, .re = re, .type = o[0].type }) catch oom();
            }
        }

        if (params.target_exclude != null) {
            var t = params.target_exclude;
            while (t[0] != mod.impl.llama_c.GGML_TYPE_COUNT) : (t += 1) {
                const v: c_int = @bitCast(t[0]);
                if (v >= 0 and v < mod.impl.llama_c.GGML_TYPE_COUNT) {
                    self.ignored_types[@intCast(v)] = true;
                    self.has_ignored_types = true;
                }
            }
        }
        return self;
    }

    /// Return: nothing.
    pub fn deinit(self: *State) void {
        for (self.tensor_type_patterns.items) |*p| p.re.deinit();
        self.tensor_type_patterns.deinit(std.heap.c_allocator);
    }

    /// Whether `target_exclude` bars `t`: `ignored_types[t]`.
    ///
    /// Parameters:
    /// - `t`: a type below `GGML_TYPE_COUNT`.
    ///
    /// Return: whether it is barred.
    pub fn ignored(self: *const State, t: mod.impl.llama_c.enum_ggml_type) bool {
        return self.ignored_types[@intCast(t)];
    }
};

/// Ports `tensor_type_override_for` (llama-quant.cpp:208 @1579b0254): the
/// first `--tensor-type` pattern that `regex_search` finds in the name.
///
/// Parameters:
/// - `qs`: the state holding the compiled patterns.
/// - `tensor_name`: the tensor's name.
/// - `exc`: receives a search's `regex_error`.
///
/// Return: the override, or `GGML_TYPE_COUNT` when there is none.
pub fn tensorTypeOverrideFor(qs: *const State, tensor_name: []const u8, exc: *mod.impl.Exception) mod.impl.Thrown!mod.impl.llama_c.enum_ggml_type {
    if (qs.tensor_type_patterns.items.len == 0) return mod.impl.llama_c.GGML_TYPE_COUNT;

    for (qs.tensor_type_patterns.items) |*p| {
        var m = mod.regex.Match.init();
        defer m.deinit();
        if (p.re.trySearch(tensor_name, &m) catch |e| return exc.throw(.runtime_error, "{s}", .{mod.regex.errorText(e)})) return p.type;
    }

    return mod.impl.llama_c.GGML_TYPE_COUNT;
}

/// Mirrors `tensor_metadata` (llama-quant.cpp:220 @1579b0254).
const Metadata = struct {
    name: [:0]u8 = undefined,
    target_type: mod.impl.llama_c.enum_ggml_type = 0,
    category: Category = .other,
    remapped_imatrix_name: []u8 = &[_]u8{},
    allows_quantization: bool = false,
    requires_imatrix: bool = false,

    fn deinit(self: *Metadata) void {
        std.heap.c_allocator.free(self.name);
        std.heap.c_allocator.free(self.remapped_imatrix_name);
    }
};

// -----------------------------------------------------------------------------
// Layer remapping for prune_layers

const blk_pattern = "blk\\.(\\d+)\\.";

/// `std::stoi` on a run of digits: `stoi: out of range` past `INT_MAX`.
fn stoi(digits: []const u8, exc: *mod.impl.Exception) mod.impl.Thrown!c_int {
    return switch (stdlib.num.stoi(digits)) {
        .ok => |v| v,
        .no_conversion => exc.throw(.invalid_argument, "stoi: no conversion", .{}),
        .out_of_range => exc.throw(.out_of_range, "stoi: out of range", .{}),
    };
}

/// The `std::map<int, std::string>` `remap_layer` fills: sorted by key.
pub const LayerMap = struct {
    keys: std.ArrayList(c_int) = .empty,
    vals: std.ArrayList([]u8) = .empty,

    fn deinit(self: *LayerMap) void {
        for (self.vals.items) |v| std.heap.c_allocator.free(v);
        self.keys.deinit(std.heap.c_allocator);
        self.vals.deinit(std.heap.c_allocator);
    }

    fn get(self: *const LayerMap, k: c_int) ?[]const u8 {
        for (self.keys.items, 0..) |key, i| if (key == k) return self.vals.items[i];
        return null;
    }

    fn put(self: *LayerMap, k: c_int, v: []u8) void {
        var at: usize = 0;
        while (at < self.keys.items.len and self.keys.items[at] < k) at += 1;
        self.keys.insert(std.heap.c_allocator, at, k) catch oom();
        self.vals.insert(std.heap.c_allocator, at, v) catch oom();
    }

    fn empty(self: *const LayerMap) bool {
        return self.keys.items.len == 0;
    }
};

/// Ports `remap_layer` (llama-quant.cpp:60 @1579b0254).
///
/// Return: the new name, owned by the caller: empty when the block is
/// pruned, `orig_name` when nothing moves.
fn remapLayer(re: *const mod.regex.Regex, orig_name: []const u8, prune: []const c_int, mapped: *LayerMap, next_id: *c_int, exc: *mod.impl.Exception) mod.impl.Thrown![]u8 {
    if (prune.len == 0) return std.heap.c_allocator.dupe(u8, orig_name) catch oom();

    var m = mod.regex.Match.init();
    defer m.deinit();
    if (re.trySearch(orig_name, &m) catch |e| return exc.throw(.runtime_error, "{s}", .{mod.regex.errorText(e)})) {
        const pos = m.position(1);
        const len = m.length(1);
        const blk = try stoi(orig_name[pos..][0..len], exc);

        if (mapped.get(blk) != null) {
            // Already mapped, do nothing.
        } else if (std.mem.findScalar(c_int, prune, blk) != null) {
            mapped.put(blk, std.heap.c_allocator.dupe(u8, "") catch oom());
        } else if (blk < prune[0]) {
            mapped.put(blk, std.fmt.allocPrint(std.heap.c_allocator, "{d}", .{blk}) catch oom());
            next_id.* = blk + 1;
        } else {
            mapped.put(blk, std.fmt.allocPrint(std.heap.c_allocator, "{d}", .{next_id.*}) catch oom());
            next_id.* += 1;
        }

        const to = mapped.get(blk).?;
        if (to.len == 0) return std.heap.c_allocator.dupe(u8, "") catch oom();
        return std.mem.concat(std.heap.c_allocator, u8, &.{ orig_name[0..pos], to, orig_name[pos + len ..] }) catch oom();
    }

    return std.heap.c_allocator.dupe(u8, orig_name) catch oom();
}

/// Ports `remap_imatrix` (llama-quant.cpp:86 @1579b0254).
///
/// Parameters:
/// - `re`: the compiled `blk_pattern`.
/// - `orig_name`: the tensor's name in the output.
/// - `mapped`: the block renumbering `remapLayer` filled.
/// - `exc`: receives a search's `regex_error`.
///
/// Return: the name the imatrix knows the tensor by, owned by the caller.
pub fn remapImatrix(re: *const mod.regex.Regex, orig_name: [:0]const u8, mapped: *const LayerMap, exc: *mod.impl.Exception) mod.impl.Thrown![]u8 {
    if (mapped.empty()) return std.heap.c_allocator.dupe(u8, orig_name) catch oom();

    var m = mod.regex.Match.init();
    defer m.deinit();
    if (re.trySearch(orig_name, &m) catch |e| return exc.throw(.runtime_error, "{s}", .{mod.regex.errorText(e)})) {
        const pos = m.position(1);
        const len = m.length(1);
        const blk = orig_name[pos..][0..len];

        for (mapped.keys.items, mapped.vals.items) |k, v| {
            if (std.mem.eql(u8, v, blk)) {
                return std.fmt.allocPrint(std.heap.c_allocator, "{s}{d}{s}", .{ orig_name[0..pos], k, orig_name[pos + len ..] }) catch oom();
            }
        }
        mod.impl.llama_c.ggml_abort("llama-quant.cpp", 98, "\n%s: imatrix mapping error for %s\n", "remap_imatrix", orig_name.ptr);
    }

    return std.heap.c_allocator.dupe(u8, orig_name) catch oom();
}

// -----------------------------------------------------------------------------
// Dequantization

/// Ports `llama_tensor_dequantize_impl` (llama-quant.cpp:230 @1579b0254):
/// `nelements` of `type` at `data` as f32 in `f32_output`, split across
/// `nthread` threads.
fn dequantize(ty: mod.impl.llama_c.enum_ggml_type, data: *const anyopaque, f32_output: [*]f32, nelements: usize, nthread: c_int, exc: *mod.impl.Exception) mod.impl.Thrown!void {
    const qtype = mod.impl.llama_c.ggml_get_type_traits(ty);
    if (mod.impl.llama_c.ggml_is_quantized(ty) or mod.impl.llama_c.ggml_needs_scale(ty)) {
        if (qtype.*.to_float == null) {
            return exc.throw(.runtime_error, "type {s} unsupported for integer quantization: no dequantization available", .{typeName(ty)});
        }
    } else if (ty != mod.impl.llama_c.GGML_TYPE_F16 and ty != mod.impl.llama_c.GGML_TYPE_BF16) {
        return exc.throw(.runtime_error, "cannot dequantize/convert tensor type {s}", .{typeName(ty)});
    }

    if (nthread < 2) {
        convertRun(ty, qtype.*.to_float, @ptrCast(data), f32_output, @intCast(nelements));
        return;
    }

    const block_size: usize = if (ty == mod.impl.llama_c.GGML_TYPE_F16 or ty == mod.impl.llama_c.GGML_TYPE_BF16)
        1
    else
        @intCast(mod.impl.llama_c.ggml_blck_size(ty));
    const block_size_bytes = mod.impl.llama_c.ggml_type_size(ty);

    mod.impl.assert(nelements % block_size == 0, "llama-quant.cpp", 261, "nelements % block_size == 0");
    const nt: usize = @intCast(nthread);
    const nblocks = nelements / block_size;
    const blocks_per_thread = nblocks / nt;
    const spare_blocks = nblocks - blocks_per_thread * nt;

    var in_buff_offs: usize = 0;
    var out_buff_offs: usize = 0;

    const workers = std.heap.c_allocator.alloc(std.Thread, nt) catch oom();
    defer std.heap.c_allocator.free(workers);
    const base: [*]const u8 = @ptrCast(data);
    for (0..nt) |tnum| {
        const thr_blocks = blocks_per_thread + (if (tnum == nt - 1) spare_blocks else 0);
        const thr_elems = thr_blocks * block_size;
        const thr_block_bytes = thr_blocks * block_size_bytes;
        workers[tnum] = std.Thread.spawn(.{}, convertRun, .{
            // The lambda takes `int nels`.
            ty, qtype.*.to_float, base + in_buff_offs, f32_output + out_buff_offs, @as(i64, @as(c_int, @truncate(@as(i64, @bitCast(thr_elems))))),
        }) catch oom();
        in_buff_offs += thr_block_bytes;
        out_buff_offs += thr_elems;
    }
    for (workers) |w| w.join();
}

/// The `compute` lambda of `llama_tensor_dequantize_impl`
/// (llama-quant.cpp:230 @1579b0254).
fn convertRun(ty: mod.impl.llama_c.enum_ggml_type, to_float: mod.impl.llama_c.ggml_to_float_t, inbuf: [*]const u8, outbuf: [*]f32, nels: i64) void {
    if (ty == mod.impl.llama_c.GGML_TYPE_F16) {
        mod.impl.llama_c.ggml_fp16_to_fp32_row(@ptrCast(@alignCast(inbuf)), outbuf, nels);
    } else if (ty == mod.impl.llama_c.GGML_TYPE_BF16) {
        mod.impl.llama_c.ggml_bf16_to_fp32_row(@ptrCast(@alignCast(inbuf)), outbuf, nels);
    } else {
        to_float.?(inbuf, outbuf, nels);
    }
}

// -----------------------------------------------------------------------------
// Which tensors are quantized

/// Ports `tensor_allows_quantization` (llama-quant.cpp:288 @1579b0254).
///
/// Parameters:
/// - `params`: the quantization parameters.
/// - `a`: the model's architecture.
/// - `tensor`: the tensor.
///
/// Return: whether the tensor may be quantized.
pub fn tensorAllowsQuantization(params: *const mod.impl.llama_c.llama_model_quantize_params, a: mod.arch_table.Arch, tensor: *const mod.impl.llama_c.ggml_tensor) bool {
    if (params.only_copy) return false;

    // Only 2D+ tensors (matrices, experts, conv kernels).
    if (mod.impl.llama_c.ggml_n_dims(tensor) < 2) return false;

    const name = nameOf(tensor);

    // `name.rfind("weight") == name.size() - 6`, with `npos` and the
    // unsigned subtraction both as the C++ has them: a name shorter than
    // six bytes compares equal.
    const at = std.mem.findLast(u8, name, "weight") orelse std.math.maxInt(usize);
    var allowed = at == name.len -% 6;

    allowed = allowed and !contains(name, "_norm.weight");
    allowed = allowed and (params.quantize_output_tensor or !std.mem.eql(u8, name, "output.weight"));
    allowed = allowed and !contains(name, "ffn_gate_inp.weight");
    allowed = allowed and !contains(name, "ffn_gate_tid2eid.weight");

    // The Engram gate is an elementwise weight (ggml_mul), not a matmul operand.
    allowed = allowed and !contains(name, "engram_gate.weight");

    // hy_v4_flash: these are ggml_add operands.
    if (a == .hy_v4_flash) {
        allowed = allowed and !contains(name, "engram_kv_b.weight");
        allowed = allowed and !contains(name, "engram_hc_scale.weight");
        allowed = allowed and !contains(name, "indexer_compressor_ape.weight");
    }

    allowed = allowed and !contains(name, "altup");
    allowed = allowed and !contains(name, "laurel");
    allowed = allowed and !contains(name, "per_layer_model_proj");

    // Limite: very small gates and dense connection mixers.
    if (a == .limite) {
        allowed = allowed and !contains(name, "attn_gate.weight");
        allowed = allowed and !contains(name, "attn_ve_gate.weight");
        allowed = allowed and !contains(name, "mudd_");
    }

    // inkling2: short conv kernels, clip scales, residual mix queries, the
    // relative bias projection and the loop tensors.
    if (a == .inkling2 or a == .inkling2_loop) {
        allowed = allowed and !contains(name, "_conv.weight");
        allowed = allowed and !contains(name, "_clip.weight");
        allowed = allowed and !contains(name, "_res_query.weight");
        allowed = allowed and !contains(name, "attn_rel_bias.weight");
        allowed = allowed and !contains(name, ".loop_");
    }

    // zaya1: the top-1 router and the grouped conv kernels stay F32.
    if (a == .zaya1) {
        allowed = allowed and !contains(name, "ffn_router_");
        allowed = allowed and !contains(name, "cca_conv_grp");
    }

    // Positional embeddings and token types (BERT).
    const pos_embd = mod.arch.tensorName(.pos_embd, "weight", -1, -1);
    const token_types = mod.arch.tensorName(.token_types, "weight", -1, -1);
    allowed = allowed and !std.mem.eql(u8, name, pos_embd.slice());
    allowed = allowed and !std.mem.eql(u8, name, token_types.slice());

    allowed = allowed and !contains(name, "ssm_conv1d");
    allowed = allowed and !contains(name, "shortconv.conv.weight");

    // LFM3-VL's depthwise conv kernels: CONV_2D_DW takes F32 kernels.
    allowed = allowed and !contains(name, "conv2d_spatial.weight");

    // LFM3-Audio's encoder convs, depthwise convs and the codec FSQ.
    allowed = allowed and !std.mem.startsWith(u8, name, "a.conv1d.");
    allowed = allowed and !contains(name, "conv_dw");
    allowed = allowed and !std.mem.startsWith(u8, name, "a.gen.wav.quant.");

    allowed = allowed and !contains(name, "indexer.k_proj.weight");
    allowed = allowed and !contains(name, "indexer.q_proj.weight");

    // Metis16: small control tensors that steer every layer; the stream and
    // hc_ tables (ne[0] = 4) would fall back to F16. The C++ tests the first
    // two with `rfind(prefix, 0) == npos`, which is "does not start with".
    if (a == .metis16) {
        allowed = allowed and !std.mem.startsWith(u8, name, "depth_mem_");
        allowed = allowed and !std.mem.startsWith(u8, name, "cont_");
        inline for (.{ "stream_embd", "attn_pass_lora", "ffn_exp_embd", "hc_" }) |s|
            allowed = allowed and !contains(name, s);
    }

    // kimi-k31: the indexer picks the top-k cells, so keep its projections
    // accurate.
    if (a == .kimi_k31) {
        inline for (.{ "indexer.attn_q_b", "indexer.attn_k", "indexer.proj" }) |s|
            allowed = allowed and !contains(name, s);
    }

    // GLM5-Next
    if (a == .glm5_next) {
        inline for (.{
            "hc_",                     "indexer.attn_q_b",       "indexer.attn_k",  "indexer.proj",
            "indexer_compressor_gate", "indexer_compressor_ape", "ssm_f_a.weight",  "ssm_f_b.weight",
            "ssm_g_a.weight",          "ssm_g_b.weight",         "ssm_beta.weight", "attn_kv_a_mqa.weight",
            "attn_k_b.weight",         "attn_v_b.weight",
        }) |s| allowed = allowed and !contains(name, s);
    }

    // xing4_0: do not quantize the MHC hyper-connection gate matrices (the
    // 1D hc_*_base / hc_*_scale tensors are already excluded by the
    // n_dims < 2 rule).
    if (a == .xing4_0) {
        allowed = allowed and !contains(name, "hc_");
    }

    // raon1_mini: mHC selectors and small RDA gate projections.
    if (a == .raon1_mini) {
        inline for (.{ "hc_", "ssm_f_a.weight", "ssm_f_b.weight", "ssm_beta.weight", "ssm_rda.weight" }) |s|
            allowed = allowed and !contains(name, s);
    }

    // the decision head of vllm-decision2 is small and computed in F32
    if (a == .vllm_decision2) {
        allowed = allowed and !std.mem.startsWith(u8, name, "decision.");
    }

    inline for (.{
        "time_mix_first.weight",    "time_mix_w0.weight",       "time_mix_w1.weight",         "time_mix_w2.weight",
        "time_mix_v0.weight",       "time_mix_v1.weight",       "time_mix_v2.weight",         "time_mix_a0.weight",
        "time_mix_a1.weight",       "time_mix_a2.weight",       "time_mix_g1.weight",         "time_mix_g2.weight",
        "time_mix_decay_w1.weight", "time_mix_decay_w2.weight", "time_mix_lerp_fused.weight",
    }) |s| allowed = allowed and !contains(name, s);

    allowed = allowed and !contains(name, "attn_rel_b.weight");

    inline for (.{ ".position_embd", "sam.pos_embd", "sam.neck.", "sam.net_", ".rel_pos", ".patch_embd", ".patch_merger" }) |s|
        allowed = allowed and !contains(name, s);

    allowed = allowed and !contains(name, "a.rvq.codebook");
    allowed = allowed and !contains(name, "mm.a.code_embd");

    return allowed;
}

// -----------------------------------------------------------------------------
// Type selection

/// Ports `fallback_type_for` (llama-quant.cpp:461 @1579b0254): the
/// block-size-32 substitute for a target type a tensor's rows cannot hold.
///
/// Parameters:
/// - `target_type`: the type.
/// - `exc`: receives the throw for a type above 32 with no substitute.
///
/// Return: the substitute, or `GGML_TYPE_COUNT` for a 32-block type, which
/// has nothing smaller to demote to.
pub fn fallbackTypeFor(target_type: mod.impl.llama_c.enum_ggml_type, exc: *mod.impl.Exception) mod.impl.Thrown!mod.impl.llama_c.enum_ggml_type {
    return switch (target_type) {
        // Block size 256 on the left, 32 on the right.
        mod.impl.llama_c.GGML_TYPE_IQ1_S,
        mod.impl.llama_c.GGML_TYPE_IQ1_M,
        mod.impl.llama_c.GGML_TYPE_IQ2_XXS,
        mod.impl.llama_c.GGML_TYPE_IQ2_XS,
        mod.impl.llama_c.GGML_TYPE_IQ2_S,
        mod.impl.llama_c.GGML_TYPE_IQ3_XXS,
        mod.impl.llama_c.GGML_TYPE_IQ3_S,
        mod.impl.llama_c.GGML_TYPE_IQ4_XS,
        => mod.impl.llama_c.GGML_TYPE_IQ4_NL,
        mod.impl.llama_c.GGML_TYPE_Q2_0,
        mod.impl.llama_c.GGML_TYPE_Q2_K,
        mod.impl.llama_c.GGML_TYPE_Q3_K,
        mod.impl.llama_c.GGML_TYPE_TQ1_0,
        mod.impl.llama_c.GGML_TYPE_TQ2_0,
        => mod.impl.llama_c.GGML_TYPE_Q4_0,
        mod.impl.llama_c.GGML_TYPE_Q4_K => mod.impl.llama_c.GGML_TYPE_Q5_0,
        mod.impl.llama_c.GGML_TYPE_Q5_K => mod.impl.llama_c.GGML_TYPE_Q5_1,
        mod.impl.llama_c.GGML_TYPE_Q6_K => mod.impl.llama_c.GGML_TYPE_Q8_0,
        else => if (mod.impl.llama_c.ggml_blck_size(target_type) <= 32)
            mod.impl.llama_c.GGML_TYPE_COUNT
        else
            exc.throw(.runtime_error, "no tensor type fallback is defined for type {s}", .{typeName(target_type)}),
    };
}

/// Ports `tensor_type_fallback` (llama-quant.cpp:487 @1579b0254): a type
/// whose block the tensor's rows can hold, F16 when the substitute cannot
/// either.
///
/// Parameters:
/// - `qs`: the state; its fallback count advances on a fallback.
/// - `t`: the tensor.
/// - `target_type`: the type wanted.
/// - `exc`: receives what `fallbackTypeFor` throws.
///
/// Return: the type to write.
pub fn typeFallback(qs: *State, t: *const mod.impl.llama_c.ggml_tensor, target_type: mod.impl.llama_c.enum_ggml_type, exc: *mod.impl.Exception) mod.impl.Thrown!mod.impl.llama_c.enum_ggml_type {
    const ncols = t.ne[0];
    const qk_k = mod.impl.llama_c.ggml_blck_size(target_type);
    // This tensor's shape is compatible with this quant.
    if (@rem(ncols, qk_k) == 0) return target_type;
    qs.n_fallback += 1;
    mod.impl.logWarn("warning: %-36s - ncols %6lld not divisible by %3lld (required for type %7s) ", .{
        @as([*:0]const u8, @ptrCast(&t.name)), @as(c_longlong, ncols), @as(c_longlong, qk_k), typeName(target_type),
    });

    var fallback_type = try fallbackTypeFor(target_type, exc);
    if (fallback_type == mod.impl.llama_c.GGML_TYPE_COUNT or @rem(ncols, mod.impl.llama_c.ggml_blck_size(fallback_type)) != 0) {
        // The substitute does not fit either: most likely the first
        // dimension is not divisible by 32.
        mod.impl.logWarn("(WARNING: must use F16 due to unusual shape) ", .{});
        fallback_type = mod.impl.llama_c.GGML_TYPE_F16;
    }
    mod.impl.logWarn("-> falling back to %7s\n", .{typeName(fallback_type)});

    return fallback_type;
}

/// The `use_more_bits` lambda of `llama_tensor_get_type_impl`
/// (llama-quant.cpp:517 @1579b0254), with C's truncating division.
fn useMoreBits(i_layer: c_int, n_layers: c_int) bool {
    return i_layer < @divTrunc(n_layers, 8) or i_layer >= @divTrunc(7 * n_layers, 8) or
        @rem(i_layer - @divTrunc(n_layers, 8), 3) == 2;
}

/// The `layer_info` lambda of `llama_tensor_get_type_impl`
/// (llama-quant.cpp:517 @1579b0254): with experts, the layer is read from
/// the name.
fn layerInfo(n_expert: c_int, i_layer_in: c_int, n_layer: c_int, name: [:0]const u8, exc: *mod.impl.Exception) mod.impl.Thrown![2]c_int {
    var i_layer = i_layer_in;
    if (n_expert > 1) {
        if (stdlib.libc.sscanf(name.ptr, "blk.%d.", &i_layer) != 1) {
            // the blocks of a decision head use their own numbering, block N
            // is treated like backbone layer N
            if (stdlib.libc.sscanf(name.ptr, "dec.blk.%d.", &i_layer) == 1) {
                return .{ i_layer, n_layer };
            }
            return exc.throw(.runtime_error, "Failed to determine layer for tensor {s}", .{name});
        }
        if (i_layer < 0 or i_layer >= n_layer) {
            return exc.throw(.runtime_error, "Bad layer {d} for tensor {s}. Must be in [0, {d})", .{ i_layer, name, n_layer });
        }
    }
    return .{ i_layer, n_layer };
}

/// Ports `bits_per_weight` (llama-quant.cpp:512 @1579b0254).
fn bitsPerWeight(t: mod.impl.llama_c.enum_ggml_type) f64 {
    return 8.0 * @as(f64, @floatFromInt(mod.impl.llama_c.ggml_type_size(t))) / @as(f64, @floatFromInt(mod.impl.llama_c.ggml_blck_size(t)));
}

/// Ports `llama_tensor_get_type_impl` (llama-quant.cpp:517 @1579b0254): the
/// standard mixture for a file type, by category, layer and architecture.
fn getTypeImpl(qs: *State, new_type_in: mod.impl.llama_c.enum_ggml_type, tensor: *const mod.impl.llama_c.ggml_tensor, ftype: mod.impl.llama_c.enum_llama_ftype, category: Category, exc: *mod.impl.Exception) mod.impl.Thrown!mod.impl.llama_c.enum_ggml_type {
    var new_type = new_type_in;
    const name = nameOf(tensor);
    const a = qs.model.arch;
    const hp = &qs.model.hparams;

    const n_expert: c_int = @max(1, @as(c_int, @bitCast(hp.n_expert)));

    const F = struct {
        fn in(f: mod.impl.llama_c.enum_llama_ftype, comptime list: anytype) bool {
            inline for (list) |x| if (f == x) return true;
            return false;
        }
    };

    // GLM5-Next keeps these at Q8_0 or above by default.
    if (a == .glm5_next and (contains(name, "attn_q_a") or contains(name, "attn_q_b") or contains(name, "nextn.eh_proj"))) {
        switch (new_type) {
            mod.impl.llama_c.GGML_TYPE_F32, mod.impl.llama_c.GGML_TYPE_BF16, mod.impl.llama_c.GGML_TYPE_F16 => {},
            else => return mod.impl.llama_c.GGML_TYPE_Q8_0,
        }
    }

    // raon1_mini: at Q6_K and Q8_0, where the floors below do not apply, the
    // MLA latent projections keep their source precision (quantizing them
    // costs +5.8% mean KL in Q8_0 for 44 MB). --pure and --tensor-type
    // bypass this, as they do the floors.
    if (a == .raon1_mini and (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q6_K or ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q8_0) and
        (contains(name, "attn_kv_a_mqa.weight") or contains(name, "attn_k_b.weight") or contains(name, "attn_v_b.weight")))
    {
        return tensor.type;
    }

    // bumping to q8_0 is preferred since these tensors are not really big
    // The C++'s TODO: nemotron 3 super shares ffn_latent and afmoe,
    // bailingmoe3, dots3note, hy-v4, kimi-k3 and laguna share attn_gate.
    // Widening the guard is likely a win there too, but it changes their
    // files, so it wants a perplexity comparison per architecture first.
    if (a == .muse_spark and (category == .ffn_latent or category == .attention_gate)) {
        if (mod.impl.llama_c.ggml_is_quantized(new_type) and bitsPerWeight(new_type) < bitsPerWeight(mod.impl.llama_c.GGML_TYPE_Q8_0)) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q8_0;
        }
    }

    if (category == .output or (qs.has_tied_embeddings and category == .token_embd)) {
        // Tied embeddings take the output tensor's quantization.
        if (qs.params.output_tensor_type < mod.impl.llama_c.GGML_TYPE_COUNT) {
            new_type = qs.params.output_tensor_type;
        } else {
            const nx = tensor.ne[0];
            const qk_k = mod.impl.llama_c.ggml_blck_size(new_type);

            if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_MXFP4_MOE) {
                new_type = mod.impl.llama_c.GGML_TYPE_Q8_0;
            } else if (a == .falcon or @rem(nx, qk_k) != 0) {
                new_type = mod.impl.llama_c.GGML_TYPE_Q8_0;
            } else if (F.in(ftype, .{
                mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XXS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS,
                mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_S,   mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S,  mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_M,
                mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_M,
            })) {
                new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
            } else if (new_type != mod.impl.llama_c.GGML_TYPE_Q8_0) {
                new_type = mod.impl.llama_c.GGML_TYPE_Q6_K;
            }
        }
    } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_MXFP4_MOE) {
        // MoE tensors to MXFP4, the rest to Q8_0.
        if (isExpert(name)) {
            new_type = mod.impl.llama_c.GGML_TYPE_MXFP4;
        } else {
            new_type = mod.impl.llama_c.GGML_TYPE_Q8_0;
        }
    } else if (category == .token_embd) {
        if (qs.params.token_embedding_type < mod.impl.llama_c.GGML_TYPE_COUNT) {
            new_type = qs.params.token_embedding_type;
        } else {
            if (F.in(ftype, .{ mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XXS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_M })) {
                new_type = mod.impl.llama_c.GGML_TYPE_Q2_K;
            } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S or ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_M) {
                new_type = mod.impl.llama_c.GGML_TYPE_IQ3_S;
            } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS) {
                new_type = mod.impl.llama_c.GGML_TYPE_IQ3_S;
            } else if (F.in(ftype, .{ mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ1_0, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ2_0, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_0 })) {
                new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
            }
        }
    } else if (F.in(ftype, .{
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XXS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_S,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S,   mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_M,  mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_M,
    })) {
        const is_s_or_m = ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S or ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_M;
        if (categoryIsAttnV(category)) {
            if (hp.nGqa(0) >= 4 or hp.n_expert >= 4) {
                new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
            } else {
                new_type = if (is_s_or_m) mod.impl.llama_c.GGML_TYPE_IQ3_S else mod.impl.llama_c.GGML_TYPE_Q2_K;
            }
            qs.i_attention_wv += 1;
        } else if (hp.n_expert == 8 and category == .attention_k) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
        } else if (category == .ffn_down) {
            if (qs.i_ffn_down < @divTrunc(qs.n_ffn_down, 8)) {
                new_type = if (is_s_or_m) mod.impl.llama_c.GGML_TYPE_IQ3_S else mod.impl.llama_c.GGML_TYPE_Q2_K;
            }
            qs.i_ffn_down += 1;
        } else if (category == .attention_output) {
            if (hp.n_expert == 8) {
                new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
            } else {
                if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_S or ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_M) {
                    new_type = mod.impl.llama_c.GGML_TYPE_IQ2_XXS;
                } else if (is_s_or_m) {
                    new_type = mod.impl.llama_c.GGML_TYPE_IQ3_S;
                }
            }
        }
    } else if (categoryIsAttnV(category)) {
        if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K) {
            new_type = if (hp.nGqa(0) >= 4) mod.impl.llama_c.GGML_TYPE_Q4_K else mod.impl.llama_c.GGML_TYPE_Q3_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K_S and hp.nGqa(0) >= 4) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS) {
            new_type = if (hp.nGqa(0) >= 4) mod.impl.llama_c.GGML_TYPE_Q4_K else if (!qs.has_imatrix) mod.impl.llama_c.GGML_TYPE_IQ3_S else mod.impl.llama_c.GGML_TYPE_IQ3_XXS;
        } else if ((ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS or ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_S) and hp.nGqa(0) >= 4) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_M) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M) {
            new_type = if (qs.i_attention_wv < 2) mod.impl.llama_c.GGML_TYPE_Q5_K else mod.impl.llama_c.GGML_TYPE_Q4_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_L) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
        } else if ((ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_NL or ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_XS) and hp.nGqa(0) >= 4) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
        } else if ((ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M or ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_M) and
            useMoreBits(qs.i_attention_wv, qs.n_attention_wv))
        {
            new_type = mod.impl.llama_c.GGML_TYPE_Q6_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_S and qs.i_attention_wv < 4) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
        }
        if (qs.model.type == .@"70b") {
            // Eight heads share attn_v in the 70B model, so it is 8x
            // smaller than attn_q: more bits cost almost nothing.
            if (new_type == mod.impl.llama_c.GGML_TYPE_Q3_K or new_type == mod.impl.llama_c.GGML_TYPE_Q4_K) new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
        }
        if (hp.n_expert == 8) {
            // For the 8-expert model, Q8_0 trades just ~128MB.
            new_type = mod.impl.llama_c.GGML_TYPE_Q8_0;
        }
        qs.i_attention_wv += 1;
    } else if (category == .attention_k) {
        if (hp.n_expert == 8) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q8_0;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS) {
            new_type = mod.impl.llama_c.GGML_TYPE_IQ3_XXS;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS) {
            new_type = mod.impl.llama_c.GGML_TYPE_IQ2_S;
        }
    } else if (category == .attention_q) {
        if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS) {
            new_type = mod.impl.llama_c.GGML_TYPE_IQ3_XXS;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS) {
            new_type = mod.impl.llama_c.GGML_TYPE_IQ2_S;
        }
    } else if (category == .ffn_down) {
        const info = try layerInfo(n_expert, qs.i_ffn_down, qs.n_ffn_down, name, exc);
        const i_layer = info[0];
        const n_layer = info[1];
        if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q3_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K_S) {
            if (i_layer < @divTrunc(n_layer, 8)) new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS and !qs.has_imatrix) {
            new_type = if (i_layer < @divTrunc(n_layer, 8)) mod.impl.llama_c.GGML_TYPE_Q4_K else mod.impl.llama_c.GGML_TYPE_Q3_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M) {
            new_type = if (i_layer < @divTrunc(n_layer, 16))
                mod.impl.llama_c.GGML_TYPE_Q5_K
            else if (a != .falcon or useMoreBits(i_layer, n_layer))
                mod.impl.llama_c.GGML_TYPE_Q4_K
            else
                mod.impl.llama_c.GGML_TYPE_Q3_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_M and (i_layer < @divTrunc(n_layer, 8) or
            (hp.n_expert == 8 and useMoreBits(i_layer, n_layer))))
        {
            new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_L) {
            new_type = if (a == .falcon) mod.impl.llama_c.GGML_TYPE_Q4_K else mod.impl.llama_c.GGML_TYPE_Q5_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M) {
            if (a == .falcon) {
                new_type = if (i_layer < @divTrunc(n_layer, 16))
                    mod.impl.llama_c.GGML_TYPE_Q6_K
                else if (useMoreBits(i_layer, n_layer))
                    mod.impl.llama_c.GGML_TYPE_Q5_K
                else
                    mod.impl.llama_c.GGML_TYPE_Q4_K;
            } else {
                if (useMoreBits(i_layer, n_layer)) new_type = mod.impl.llama_c.GGML_TYPE_Q6_K;
            }
        } else if (i_layer < @divTrunc(n_layer, 8) and
            (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_NL or ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_XS) and !qs.has_imatrix)
        {
            new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_M and useMoreBits(i_layer, n_layer)) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q6_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_S and a != .falcon and i_layer < @divTrunc(n_layer, 8)) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
        } else if ((ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_0 or ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_0) and
            qs.has_imatrix and i_layer < @divTrunc(n_layer, 8))
        {
            // Guard the first ffn_down layers, only with an imatrix.
            new_type = if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_0) mod.impl.llama_c.GGML_TYPE_Q4_1 else mod.impl.llama_c.GGML_TYPE_Q5_1;
        }
        qs.i_ffn_down += 1;
    } else if (category == .attention_output) {
        if (a != .falcon) {
            if (hp.n_expert == 8) {
                if (F.in(ftype, .{
                    mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K,   mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS,
                    mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_NL,
                    mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_S,
                    mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_M,  mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_XS,
                })) {
                    new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
                }
            } else {
                if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K) {
                    new_type = mod.impl.llama_c.GGML_TYPE_Q3_K;
                } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS) {
                    new_type = mod.impl.llama_c.GGML_TYPE_IQ3_S;
                } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M) {
                    new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
                } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_L) {
                    new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
                } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_M) {
                    new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
                }
            }
        } else {
            if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_L) new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
        }
    } else if (category == .attention_qkv) {
        if (F.in(ftype, .{ mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_L, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_M })) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q4_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q5_K;
        } else if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_M) {
            new_type = mod.impl.llama_c.GGML_TYPE_Q6_K;
        }
    } else if (category == .ffn_gate) {
        const info = try layerInfo(n_expert, qs.i_ffn_gate, qs.n_ffn_gate, name, exc);
        const i_layer = info[0];
        const n_layer = info[1];
        if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS and (i_layer >= @divTrunc(n_layer, 8) and i_layer < @divTrunc(7 * n_layer, 8))) {
            new_type = mod.impl.llama_c.GGML_TYPE_IQ3_XXS;
        }
        qs.i_ffn_gate += 1;
    } else if (category == .ffn_up) {
        const info = try layerInfo(n_expert, qs.i_ffn_up, qs.n_ffn_up, name, exc);
        const i_layer = info[0];
        const n_layer = info[1];
        if (ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS and (i_layer >= @divTrunc(n_layer, 8) and i_layer < @divTrunc(7 * n_layer, 8))) {
            new_type = mod.impl.llama_c.GGML_TYPE_IQ3_XXS;
        }
        qs.i_ffn_up += 1;
    }

    // raon1_mini: the dense attention projections and the shared expert
    // carry most of the low-bit loss, attn_output and attn_gate most of all.
    // Only raised to a floor, after the counters above moved, so the rest of
    // the mixture does not change.
    if (a == .raon1_mini and mod.impl.llama_c.ggml_is_quantized(new_type)) {
        const k_4_5 = F.in(ftype, .{
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M,
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_M,
        });
        // IQ4_XS/NL and the 1-3 bit K and IQ mixtures (not Q2_0, TQ1_0,
        // TQ2_0 or Q1_0).
        const low = F.in(ftype, .{
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_XS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_NL,
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M,
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_L, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS,
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_S,
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_M,  mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K,
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XXS,
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XS, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S,
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_M,  mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_S,
            mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_M,
        });
        var floor_type: mod.impl.llama_c.enum_ggml_type = mod.impl.llama_c.GGML_TYPE_COUNT;
        if (category == .attention_output or category == .attention_gate) {
            floor_type = if (k_4_5) mod.impl.llama_c.GGML_TYPE_Q8_0 else if (low) mod.impl.llama_c.GGML_TYPE_Q6_K else mod.impl.llama_c.GGML_TYPE_COUNT;
        } else if (contains(name, "attn_q_a.weight") or contains(name, "attn_q_b.weight") or
            contains(name, "attn_k_b.weight") or contains(name, "attn_kv_a_mqa.weight") or
            contains(name, "attn_v_b.weight") or contains(name, "_shexp.weight"))
        {
            floor_type = if (k_4_5 or low) mod.impl.llama_c.GGML_TYPE_Q6_K else mod.impl.llama_c.GGML_TYPE_COUNT;
        } else if (category == .attention_q or category == .attention_k or category == .attention_v or contains(name, "ssm_g.weight")) {
            floor_type = if (k_4_5) mod.impl.llama_c.GGML_TYPE_Q6_K else mod.impl.llama_c.GGML_TYPE_COUNT;
        }
        if (floor_type != mod.impl.llama_c.GGML_TYPE_COUNT and bitsPerWeight(new_type) < bitsPerWeight(floor_type)) {
            new_type = floor_type;
        }
    }

    return new_type;
}

/// Ports `llama_tensor_get_type` (llama-quant.cpp:786 @1579b0254): the type
/// a tensor is written as -- the user's overrides, else the mixture, then
/// the fallback for its shape. With a size or bpw target every tensor keeps
/// its type here; `target_bpw_type` chooses later.
fn getType(qs: *State, params: *const mod.impl.llama_c.llama_model_quantize_params, tensor: *const mod.impl.llama_c.ggml_tensor, default_type: mod.impl.llama_c.enum_ggml_type, category: Category, exc: *mod.impl.Exception) mod.impl.Thrown!mod.impl.llama_c.enum_ggml_type {
    if (params.target_bpw != -1.0 or params.target_size != -1) return tensor.type;
    if (!tensorAllowsQuantization(params, qs.model.arch, tensor)) return tensor.type;
    if (params.token_embedding_type < mod.impl.llama_c.GGML_TYPE_COUNT and category == .token_embd) {
        // `per_layer_token_embd` follows `--token-embedding-type` by default,
        // but it is a large separate table, so an explicit `--tensor-type`
        // may name it.
        const named = std.mem.eql(u8, nameOf(tensor), "per_layer_token_embd.weight") and
            try tensorTypeOverrideFor(qs, nameOf(tensor), exc) != mod.impl.llama_c.GGML_TYPE_COUNT;
        if (!named) return params.token_embedding_type;
    }
    if (params.output_tensor_type < mod.impl.llama_c.GGML_TYPE_COUNT and category == .output) return params.output_tensor_type;

    var new_type = default_type;

    if (mod.impl.llama_c.ggml_is_quantized(default_type)) {
        // The user's tensor types come first.
        const manual_type = try tensorTypeOverrideFor(qs, nameOf(tensor), exc);
        const manual = manual_type != mod.impl.llama_c.GGML_TYPE_COUNT;
        if (manual and manual_type != new_type) {
            mod.impl.logWarn("%s: %-36s - applying manual override: %s -> %s\n", .{
                "llama_tensor_get_type", @as([*:0]const u8, @ptrCast(&tensor.name)), typeName(new_type), typeName(manual_type),
            });
            new_type = manual_type;
        }

        // Otherwise the standard logic.
        if (!manual and !params.pure) {
            new_type = try getTypeImpl(qs, new_type, tensor, params.ftype, category, exc);
        }

        new_type = try typeFallback(qs, tensor, new_type, exc);
    }

    return new_type;
}

// -----------------------------------------------------------------------------
// Quantization

/// What `llama_tensor_quantize_impl`'s threads share.
const QuantizeJob = struct {
    counter: std.atomic.Value(i64) = .init(0),
    new_size: std.atomic.Value(usize) = .init(0),
    valid: std.atomic.Value(bool) = .init(true),
    new_type: mod.impl.llama_c.enum_ggml_type,
    f32_data: [*]const f32,
    new_data: [*]u8,
    chunk_size: i64,
    first_row: i64,
    nrows: i64,
    nrows_per_expert: i64,
    n_per_row: i64,
    row_size: usize,
    imatrix: ?[*]const f32,

    /// The `imatrix_for_row` lambda of `llama_tensor_quantize_impl`
    /// (llama-quant.cpp:827 @1579b0254): each expert has its own slice.
    fn imatrixForRow(imatrix: ?[*]const f32, row_global: i64, nrows_per_expert: i64, n_per_row: i64) ?[*]const f32 {
        const im = imatrix orelse return null;
        return im + @as(usize, @intCast(@divTrunc(row_global, nrows_per_expert) * n_per_row));
    }

    /// The `compute` lambda of `llama_tensor_quantize_impl`
    /// (llama-quant.cpp:827 @1579b0254). The C++ takes its rows -- up to a
    /// chunk, never past an expert boundary -- and adds its total under a
    /// mutex; a compare-and-swap on the counter and an atomic add are the
    /// same exchange.
    fn run(job: *QuantizeJob) void {
        const nrows_per_chunk = @divTrunc(job.chunk_size, job.n_per_row);
        var local_size: usize = 0;
        while (true) {
            var row = job.counter.load(.seq_cst);
            var this_nrow: i64 = undefined;
            while (true) {
                if (row >= job.nrows) break;
                const row_global = job.first_row + row;
                // Stop at the expert boundary.
                this_nrow = @min(@min(job.nrows - row, nrows_per_chunk), job.nrows_per_expert - @rem(row_global, job.nrows_per_expert));
                row = job.counter.cmpxchgWeak(row, row + this_nrow, .seq_cst, .seq_cst) orelse break;
            }
            if (row >= job.nrows) {
                if (local_size > 0) _ = job.new_size.fetchAdd(local_size, .seq_cst);
                break;
            }
            const row_global = job.first_row + row;

            const this_data = job.new_data + @as(usize, @intCast(row)) * job.row_size;
            const this_size = mod.impl.llama_c.ggml_quantize_chunk(job.new_type, job.f32_data + @as(usize, @intCast(row * job.n_per_row)), this_data, 0, this_nrow, job.n_per_row, imatrixForRow(job.imatrix, row_global, job.nrows_per_expert, job.n_per_row));
            local_size += this_size;

            // Validate the quantized data.
            if (!mod.impl.llama_c.ggml_validate_row_data(job.new_type, this_data, this_size)) {
                job.valid.store(false, .seq_cst);
                break;
            }
        }
    }
};

/// Ports `llama_tensor_quantize_impl` (llama-quant.cpp:827 @1579b0254):
/// rows `[first_row, first_row + nrows)`, indexed across every expert's
/// matrix, of `f32_data` as `new_type`, chunk by chunk on `nthread`
/// threads. A chunk never crosses an expert boundary, since each expert has
/// its own imatrix slice.
///
/// Parameters:
/// - `f32_data`: the slab's rows, its first at `first_row`.
/// - `new_data`: receives the slab's quantized rows.
/// - `nrows_per_expert`: the rows of one expert's matrix, `ne[1]`.
///
/// Return: the size written, or `error.Thrown` when validation fails.
fn quantizeRows(new_type: mod.impl.llama_c.enum_ggml_type, f32_data: [*]const f32, new_data: [*]u8, chunk_size: i64, first_row: i64, nrows: i64, nrows_per_expert: i64, n_per_row: i64, imatrix: ?[*]const f32, nthread: i64, exc: *mod.impl.Exception) mod.impl.Thrown!usize {
    const row_size = mod.impl.llama_c.ggml_row_size(new_type, n_per_row);

    if (nthread < 2) {
        var new_size: usize = 0;
        var row: i64 = 0;
        while (row < nrows) {
            const row_global = first_row + row;
            const this_nrow = @min(nrows - row, nrows_per_expert - @rem(row_global, nrows_per_expert));
            const this_data = new_data + @as(usize, @intCast(row)) * row_size;
            const this_size = mod.impl.llama_c.ggml_quantize_chunk(new_type, f32_data + @as(usize, @intCast(row * n_per_row)), this_data, 0, this_nrow, n_per_row, QuantizeJob.imatrixForRow(imatrix, row_global, nrows_per_expert, n_per_row));
            if (!mod.impl.llama_c.ggml_validate_row_data(new_type, this_data, this_size)) {
                return exc.throw(.runtime_error, "quantized data validation failed", .{});
            }
            new_size += this_size;
            row += this_nrow;
        }
        return new_size;
    }

    var job: QuantizeJob = .{
        .new_type = new_type,
        .f32_data = f32_data,
        .new_data = new_data,
        .chunk_size = chunk_size,
        .first_row = first_row,
        .nrows = nrows,
        .nrows_per_expert = nrows_per_expert,
        .n_per_row = n_per_row,
        .row_size = row_size,
        .imatrix = imatrix,
    };
    const workers = std.heap.c_allocator.alloc(std.Thread, @intCast(nthread - 1)) catch oom();
    defer std.heap.c_allocator.free(workers);
    for (workers) |*w| w.* = std.Thread.spawn(.{}, QuantizeJob.run, .{&job}) catch oom();
    job.run();
    for (workers) |w| w.join();
    if (!job.valid.load(.seq_cst)) {
        return exc.throw(.runtime_error, "quantized data validation failed", .{});
    }
    return job.new_size.load(.seq_cst);
}

/// Ports `tensor_requires_imatrix` (llama-quant.cpp:3136 @1579b0254).
///
/// Parameters:
/// - `tensor_name`: the tensor's name.
/// - `dst_type`: the type it is written as.
/// - `ftype`: the file type.
///
/// Return: whether quantizing it needs an imatrix.
pub fn requiresImatrix(tensor_name: []const u8, dst_type: mod.impl.llama_c.enum_ggml_type, ftype: mod.impl.llama_c.enum_llama_ftype) bool {
    if (nameMatchTokenEmbd(tensor_name) or nameMatchOutputWeight(tensor_name)) return false;
    return switch (dst_type) {
        mod.impl.llama_c.GGML_TYPE_IQ3_XXS,
        mod.impl.llama_c.GGML_TYPE_IQ2_XXS,
        mod.impl.llama_c.GGML_TYPE_IQ2_XS,
        mod.impl.llama_c.GGML_TYPE_IQ2_S,
        mod.impl.llama_c.GGML_TYPE_IQ1_M,
        mod.impl.llama_c.GGML_TYPE_IQ1_S,
        => true,
        // Only Q2_K tensors in a Q2_K_S file need one.
        mod.impl.llama_c.GGML_TYPE_Q2_K => ftype == mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K_S,
        else => false,
    };
}

/// Ports `llama_ftype_get_default_type` (llama-quant.cpp:3156 @1579b0254).
///
/// Parameters:
/// - `ftype`: the file type.
///
/// Return: its default tensor type, `GGML_TYPE_COUNT` when there is none.
pub fn ftypeGetDefaultType(ftype: mod.impl.llama_c.enum_llama_ftype) mod.impl.llama_c.enum_ggml_type {
    return switch (ftype) {
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_0 => mod.impl.llama_c.GGML_TYPE_Q4_0,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_1 => mod.impl.llama_c.GGML_TYPE_Q4_1,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_0 => mod.impl.llama_c.GGML_TYPE_Q5_0,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_1 => mod.impl.llama_c.GGML_TYPE_Q5_1,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q8_0 => mod.impl.llama_c.GGML_TYPE_Q8_0,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_F16 => mod.impl.llama_c.GGML_TYPE_F16,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_BF16 => mod.impl.llama_c.GGML_TYPE_BF16,
        mod.impl.llama_c.LLAMA_FTYPE_ALL_F32 => mod.impl.llama_c.GGML_TYPE_F32,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q1_0 => mod.impl.llama_c.GGML_TYPE_Q1_0,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_0 => mod.impl.llama_c.GGML_TYPE_Q2_0,

        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_MXFP4_MOE => mod.impl.llama_c.GGML_TYPE_MXFP4,

        // K-quants
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K => mod.impl.llama_c.GGML_TYPE_Q2_K,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS => mod.impl.llama_c.GGML_TYPE_IQ3_S,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_L => mod.impl.llama_c.GGML_TYPE_Q3_K,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M => mod.impl.llama_c.GGML_TYPE_Q4_K,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_M => mod.impl.llama_c.GGML_TYPE_Q5_K,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q6_K => mod.impl.llama_c.GGML_TYPE_Q6_K,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ1_0 => mod.impl.llama_c.GGML_TYPE_TQ1_0,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ2_0 => mod.impl.llama_c.GGML_TYPE_TQ2_0,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XXS => mod.impl.llama_c.GGML_TYPE_IQ2_XXS,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XS => mod.impl.llama_c.GGML_TYPE_IQ2_XS,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S => mod.impl.llama_c.GGML_TYPE_IQ2_XS,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_M => mod.impl.llama_c.GGML_TYPE_IQ2_S,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS => mod.impl.llama_c.GGML_TYPE_IQ3_XXS,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_S => mod.impl.llama_c.GGML_TYPE_IQ1_S,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_M => mod.impl.llama_c.GGML_TYPE_IQ1_M,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_NL => mod.impl.llama_c.GGML_TYPE_IQ4_NL,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_XS => mod.impl.llama_c.GGML_TYPE_IQ4_XS,
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_S, mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_M => mod.impl.llama_c.GGML_TYPE_IQ3_S,

        else => mod.impl.llama_c.GGML_TYPE_COUNT,
    };
}

/// Ports `init_quantize_state_counters` (llama-quant.cpp:3203 @1579b0254).
fn initCounters(qs: *State, names: []const []const u8, categories: []Category) void {
    for (names, categories) |name, *cat_out| {
        const cat = getCategory(name);
        cat_out.* = cat;
        if (categoryIsAttnV(cat)) qs.n_attention_wv += 1;
        if (cat == .output) qs.has_tied_embeddings = false;
    }
    const n: c_int = @bitCast(qs.model.hparams.n_layer_all);
    qs.n_ffn_down = n;
    qs.n_ffn_gate = n;
    qs.n_ffn_up = n;
}

/// Ports `llama_format_tensor_shape` for a tensor (llama-impl.cpp:132 @1579b0254).
fn formatTensorShape(t: *const mod.impl.llama_c.ggml_tensor, buf: *[256]u8) [*:0]const u8 {
    var len: usize = @intCast(stdlib.libc.snprintf(buf, buf.len, "%6lld", @as(c_longlong, t.ne[0])));
    var i: usize = 1;
    while (i < mod.impl.llama_c.GGML_MAX_DIMS) : (i += 1) {
        len += @intCast(stdlib.libc.snprintf(buf[len..].ptr, buf.len - len, ", %6lld", @as(c_longlong, t.ne[i])));
    }
    return @ptrCast(buf);
}

// -----------------------------------------------------------------------------
// The output file

/// The `std::ofstream` of `llama_model_quantize_impl`, with
/// `exceptions(failbit)` set: a file that cannot be opened throws libc++'s
/// `ios_base::failure` the moment the mask is set.
const OutFile = struct {
    fp: ?*anyopaque = null,

    fn open(path: [*:0]const u8, exc: *mod.impl.Exception) mod.impl.Thrown!OutFile {
        const fp = stdlib.libc.fopen(path, "wb") orelse
            return exc.throw(.runtime_error, "ios_base::clear: unspecified iostream_category error", .{});
        return .{ .fp = fp };
    }

    fn isOpen(self: *const OutFile) bool {
        return self.fp != null;
    }

    fn write(self: *OutFile, data: [*]const u8, n: usize) void {
        if (n != 0) _ = stdlib.libc.fwrite(data, 1, n, self.fp);
    }

    /// Ports `zeros` (llama-quant.cpp:55 @1579b0254).
    fn zeros(self: *OutFile, n: usize) void {
        const z: [4096]u8 = @splat(0);
        var left = n;
        while (left > 0) {
            const k = @min(left, z.len);
            self.write(&z, k);
            left -= k;
        }
    }

    fn seekStart(self: *OutFile) void {
        _ = stdlib.libc.fseek(self.fp, 0, std.c.SEEK.SET);
    }

    fn close(self: *OutFile) void {
        if (self.fp) |fp| _ = stdlib.libc.fclose(fp);
        self.fp = null;
    }
};

// -----------------------------------------------------------------------------
// The driver

/// The `load_range` lambda of `llama_model_quantize_impl`
/// (llama-quant.cpp:3214 @1579b0254): a byte range of the current tensor,
/// read into `read_data` without mmap.
fn loadRange(ml: *const mod.loader.Loader, weight: *const mod.loader.Weight, read_data: *std.ArrayList(u8), offs: usize, size: usize, exc: *mod.impl.Exception) mod.impl.Thrown!?*const anyopaque {
    if (!ml.use_mmap and read_data.items.len < size) read_data.resize(std.heap.c_allocator, size) catch oom();
    // `std::vector::data()` of an empty vector is null.
    const buf: ?*anyopaque = if (read_data.capacity == 0) null else @ptrCast(read_data.items.ptr);
    return ml.loadDataRange(weight, offs, size, buf, exc);
}

fn mib(n: usize) f64 {
    return @as(f64, @floatFromInt(n)) / 1024.0 / 1024.0;
}

/// Fills one side-data map from a `name`-terminated list, `emplace` keeping
/// the first of a repeated name.
fn fillSideData(map: *mod.quant_bpw.SideData, list: [*c]const mod.impl.llama_c.llama_model_imatrix_data) void {
    var p = list;
    while (p[0].name != null) : (p += 1) {
        const data: []const f32 = if (p[0].size == 0) &.{} else p[0].data[0..p[0].size];
        _ = map.getOrPut(std.mem.span(p[0].name), data) catch oom();
    }
}

/// Throws on the first non-finite value, in the map's iteration order.
fn checkFinite(map: *const mod.quant_bpw.SideData, comptime what: []const u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
    var it = map.iterator();
    while (it.next()) |kv| {
        for (kv.value.*) |f| {
            if (!std.math.isFinite(f)) {
                var buf: [64]u8 = undefined;
                _ = stdlib.libc.snprintf(&buf, buf.len, "%f", @as(f64, f));
                return exc.throw(.runtime_error, what ++ " non-finite value {s}\n", .{std.mem.sliceTo(&buf, 0)});
            }
        }
    }
}

/// Ports `llama_model_quantize_impl` (llama-quant.cpp:3214 @1579b0254).
///
/// Parameters:
/// - `fname_inp`: the model to read.
/// - `fname_out`: the file to write, or the prefix of the splits with
///   `keep_split`.
/// - `params`: the parameters.
/// - `exc`: receives what is thrown.
///
/// Return: nothing, or `error.Thrown`.
pub fn quantize(fname_inp: [:0]const u8, fname_out: [:0]const u8, params: *const mod.impl.llama_c.llama_model_quantize_params, exc: *mod.impl.Exception) mod.impl.Thrown!void {
    var ftype: mod.impl.llama_c.enum_llama_ftype = params.ftype;

    var nthread: c_int = params.nthread;
    if (nthread <= 0) nthread = @intCast(stdlib.thread.hardwareConcurrency());

    const default_type = ftypeGetDefaultType(ftype);
    if (default_type == mod.impl.llama_c.GGML_TYPE_COUNT) {
        return exc.throw(.runtime_error, "invalid output file type {d}\n", .{@as(c_int, @bitCast(ftype))});
    }

    // mmap consistently increases speed on Linux, and also on Windows with a
    // hot cache; it may cause a slowdown on macOS.
    const load_mode = if (builtin.os.tag == .linux or builtin.os.tag == .windows) mod.impl.llama_c.LLAMA_LOAD_MODE_MMAP else mod.impl.llama_c.LLAMA_LOAD_MODE_NONE;

    var splits: std.ArrayList([:0]const u8) = .empty;
    defer {
        for (splits.items) |sp| std.heap.c_allocator.free(sp);
        splits.deinit(std.heap.c_allocator);
    }
    var ml = try mod.loader.Loader.init(.{ .path = fname_inp }, &splits, load_mode, true, false, true, params.kv_overrides, exc);
    defer ml.deinit();
    try ml.initMappings(false, null, exc);

    var model = try mod.model.Model.create(&ml, mod.model.defaultParams(), exc);
    defer model.deinit();

    model.loadHparams(&ml, exc) catch |e| switch (e) {
        error.Thrown => return error.Thrown,
        error.Unported => return exc.throw(.runtime_error, "load_arch_hparams is not ported for architecture '{s}'", .{model.archName()}),
    };
    model.loadStats(&ml);

    var qs = try State.init(&model, params, exc);
    defer qs.deinit();

    if (params.only_copy) ftype = ml.ftype;

    // The `std::unordered_map<std::string, std::vector<float>>`s, iterated
    // in libc++'s order by the finiteness checks.
    var vdata = mod.quant_bpw.SideData.init(std.heap.c_allocator) catch oom();
    defer vdata.deinit();
    var adata = mod.quant_bpw.SideData.init(std.heap.c_allocator) catch oom();
    defer adata.deinit();
    var sdata = mod.quant_bpw.SideData.init(std.heap.c_allocator) catch oom();
    defer sdata.deinit();
    var values_data: ?*const mod.quant_bpw.SideData = null;
    var activations_data: ?*const mod.quant_bpw.SideData = null;
    var statistics_data: ?*const mod.quant_bpw.SideData = null;
    var sschema: std.ArrayList([*:0]const u8) = .empty;
    defer sschema.deinit(std.heap.c_allocator);
    var stats_schema: ?[]const [*:0]const u8 = null;
    if (params.imatrix != null) {
        fillSideData(&vdata, params.imatrix);
        values_data = &vdata;
        mod.impl.logInfo("%s: have importance matrix data with %d entries", .{ "llama_model_quantize_impl", @as(c_int, @intCast(vdata.count())) });
        qs.has_imatrix = true;
        try checkFinite(&vdata, "imatrix contains", exc);
    }
    if (params.activations != null) {
        fillSideData(&adata, params.activations);
        activations_data = &adata;
        mod.impl.logInfo(" - %d activations", .{@as(c_int, @intCast(adata.count()))});
        qs.has_activations = true;
        try checkFinite(&adata, "activations contain", exc);
    }
    if (params.statistics != null) {
        fillSideData(&sdata, params.statistics);
        if (params.stats_schema != null) {
            var sp = params.stats_schema;
            while (sp[0] != null) : (sp += 1) sschema.append(std.heap.c_allocator, sp[0]) catch oom();
            stats_schema = sschema.items;
        }
        statistics_data = &sdata;
        mod.impl.logInfo(" and %d statistics", .{@as(c_int, @intCast(sdata.count()))});
    }
    mod.impl.logInfo("\n", .{});

    const alignment: usize = mod.impl.llama_c.GGUF_DEFAULT_ALIGNMENT;
    const ctx_out = mod.impl.llama_c.gguf_init_empty().?;
    var ctx_out_owned = true;
    defer if (ctx_out_owned) mod.impl.llama_c.gguf_free(ctx_out);

    var prune_list: std.ArrayList(c_int) = .empty;
    defer prune_list.deinit(std.heap.c_allocator);
    if (params.prune_layers != null) {
        var p = params.prune_layers;
        while (p[0] != -1) : (p += 1) prune_list.append(std.heap.c_allocator, p[0]) catch oom();
    }

    const a = ml.meta.arch;

    // The input's key-value pairs.
    mod.impl.llama_c.gguf_set_kv(ctx_out, ml.meta.ctx);
    mod.impl.llama_c.gguf_set_val_u32(ctx_out, KeyZ.init(a, .general_quantization_version).ptr(), mod.impl.llama_c.GGML_QNT_VERSION);
    mod.impl.llama_c.gguf_set_val_u32(ctx_out, KeyZ.init(a, .general_file_type).ptr(), ftype);

    // No split metadata.
    _ = mod.impl.llama_c.gguf_remove_key(ctx_out, KeyZ.init(a, .split_no).ptr());
    _ = mod.impl.llama_c.gguf_remove_key(ctx_out, KeyZ.init(a, .split_count).ptr());
    _ = mod.impl.llama_c.gguf_remove_key(ctx_out, KeyZ.init(a, .split_tensors_count).ptr());

    if (params.kv_overrides != null) {
        var o = params.kv_overrides;
        while (o[0].key[0] != 0) : (o += 1) {
            const key: [*:0]const u8 = @ptrCast(&o[0].key);
            switch (o[0].tag) {
                mod.impl.llama_c.LLAMA_KV_OVERRIDE_TYPE_FLOAT => mod.impl.llama_c.gguf_set_val_f32(ctx_out, key, @floatCast(o[0].unnamed_0.val_f64)),
                // Written as UINT32 (llama.cpp#14182).
                mod.impl.llama_c.LLAMA_KV_OVERRIDE_TYPE_INT => mod.impl.llama_c.gguf_set_val_u32(ctx_out, key, @truncate(@abs(o[0].unnamed_0.val_i64))),
                mod.impl.llama_c.LLAMA_KV_OVERRIDE_TYPE_BOOL => mod.impl.llama_c.gguf_set_val_bool(ctx_out, key, o[0].unnamed_0.val_bool),
                mod.impl.llama_c.LLAMA_KV_OVERRIDE_TYPE_STR => mod.impl.llama_c.gguf_set_val_str(ctx_out, key, @ptrCast(&o[0].unnamed_0.val_str)),
                else => mod.impl.logWarn("%s: unknown KV override type for key %s\n", .{ "llama_model_quantize_impl", key }),
            }
        }
    }

    // The first layer without its own KV cache.
    var n_unused_kv_from: c_int = -1;
    {
        const n_block: u32 = (try ml.meta.getKey(u32, .block_count, false, exc)) orelse 0;
        const n_shared: u32 = (try ml.meta.getKey(u32, .attention_shared_kv_layers, false, exc)) orelse 0;
        if (n_shared > 0 and n_shared <= n_block) n_unused_kv_from = @bitCast(n_block - n_shared);
    }

    var re_blk = mod.regex.Regex.compile(blk_pattern) catch unreachable;
    defer re_blk.deinit();
    var re_unused_kv = mod.regex.Regex.compile(unused_kv_pattern) catch unreachable;
    defer re_unused_kv.deinit();

    var mapped: LayerMap = .{};
    defer mapped.deinit();
    var blk_id: c_int = 0;

    // The list of weights, and the names of those no layer runs.
    var tensors: std.ArrayList(*mod.loader.Weight) = .empty;
    defer tensors.deinit(std.heap.c_allocator);
    var unused_kv_tensors: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var ki = unused_kv_tensors.keyIterator();
        while (ki.next()) |k| std.heap.c_allocator.free(k.*);
        unused_kv_tensors.deinit(std.heap.c_allocator);
    }
    tensors.ensureTotalCapacity(std.heap.c_allocator, ml.weights.items.len) catch oom();
    for (ml.weights.items) |*w| {
        const orig = std.heap.c_allocator.dupeSentinel(u8, nameOf(w.tensor), 0) catch oom();
        defer std.heap.c_allocator.free(orig);
        const remapped = try remapLayer(&re_blk, orig, prune_list.items, &mapped, &blk_id, exc);
        defer std.heap.c_allocator.free(remapped);
        if (remapped.len == 0) {
            mod.impl.logDebug("%s: pruning tensor %s\n", .{ "llama_model_quantize_impl", orig.ptr });
            continue;
        }
        if (!std.mem.eql(u8, remapped, orig)) {
            const z = std.heap.c_allocator.dupeSentinel(u8, remapped, 0) catch oom();
            defer std.heap.c_allocator.free(z);
            _ = mod.impl.llama_c.ggml_set_name(w.tensor, z.ptr);
            mod.impl.logDebug("%s: tensor %s remapped to %s\n", .{ "llama_model_quantize_impl", orig.ptr, mod.impl.llama_c.ggml_get_name(w.tensor) });
        }
        if (try nameMatchUnusedKv(&re_unused_kv, orig, n_unused_kv_from, exc)) {
            const gop = unused_kv_tensors.getOrPut(std.heap.c_allocator, remapped) catch oom();
            if (!gop.found_existing) gop.key_ptr.* = std.heap.c_allocator.dupe(u8, remapped) catch oom();
        }

        tensors.appendAssumeCapacity(w);
    }
    if (prune_list.items.len != 0) {
        mod.impl.llama_c.gguf_set_val_u32(ctx_out, KeyZ.init(a, .block_count).ptr(), @bitCast(blk_id));
    }

    // keep_split needs the weights in split order.
    if (params.keep_split) {
        stdlib.libcxx.sort(*mod.loader.Weight, tensors.items, {}, struct {
            fn lt(_: void, x: *mod.loader.Weight, y: *mod.loader.Weight) bool {
                if (x.idx == y.idx) return x.offs < y.offs;
                return x.idx < y.idx;
            }
        }.lt);
    }

    // Each tensor's metadata, computed once.
    const metadata = std.heap.c_allocator.alloc(Metadata, tensors.items.len) catch oom();
    for (metadata) |*m| m.* = .{};
    defer {
        for (metadata) |*m| m.deinit();
        std.heap.c_allocator.free(metadata);
    }
    const names = std.heap.c_allocator.alloc([]const u8, tensors.items.len) catch oom();
    defer std.heap.c_allocator.free(names);
    const categories = std.heap.c_allocator.alloc(Category, tensors.items.len) catch oom();
    defer std.heap.c_allocator.free(categories);
    for (tensors.items, metadata, names) |w, *m, *n| {
        m.name = std.heap.c_allocator.dupeSentinel(u8, nameOf(w.tensor), 0) catch oom();
        n.* = m.name;
    }

    initCounters(&qs, names, categories);
    for (metadata, categories) |*m, cat| m.category = cat;

    var idx: c_int = 0;
    var n_split: u16 = 1;

    // The split indices are assumed contiguous.
    if (params.keep_split) {
        for (tensors.items) |w| n_split = @max(w.idx +% 1, n_split);
    }
    const ctx_outs = std.heap.c_allocator.alloc(?*mod.impl.llama_c.gguf_context, n_split) catch oom();
    for (ctx_outs) |*x| x.* = null;
    defer {
        for (ctx_outs) |x| if (x) |ctx| mod.impl.llama_c.gguf_free(ctx);
        std.heap.c_allocator.free(ctx_outs);
    }
    ctx_outs[0] = ctx_out;
    ctx_out_owned = false;

    // For dry_run.
    var will_require_imatrix = false;

    // The preliminary pass over every weight.
    for (tensors.items, metadata) |w, *m| {
        const tensor = w.tensor;

        const i_split: u16 = if (params.keep_split) w.idx else 0;
        if (ctx_outs[i_split] == null) ctx_outs[i_split] = mod.impl.llama_c.gguf_init_empty();
        mod.impl.llama_c.gguf_add_tensor(ctx_outs[i_split], tensor);

        m.allows_quantization = tensorAllowsQuantization(params, model.arch, tensor);

        if (m.allows_quantization) {
            m.target_type = try getType(&qs, params, tensor, default_type, m.category, exc);
        } else {
            m.target_type = tensor.type;
        }

        if (m.allows_quantization and unused_kv_tensors.contains(m.name)) {
            m.target_type = try typeFallback(&qs, tensor, mod.impl.llama_c.GGML_TYPE_Q4_0, exc);
            mod.impl.logInfo("%s: unused tensor (%s shares an earlier layer's kv cache) - converting to %s\n", .{
                "llama_model_quantize_impl", m.name.ptr, typeName(m.target_type),
            });
        }

        if (m.target_type != tensor.type and mod.impl.llama_c.ggml_needs_scale(m.target_type)) {
            return exc.throw(.runtime_error, "cannot quantize {s} to {s}: this type needs a weight scale that llama-quantize does not compute", .{ m.name, typeName(m.target_type) });
        }

        m.requires_imatrix = requiresImatrix(nameOf(tensor), m.target_type, ftype);

        if (params.imatrix != null) {
            m.remapped_imatrix_name = try remapImatrix(&re_blk, nameOf(tensor), &mapped, exc);
        } else if (m.allows_quantization and m.requires_imatrix) {
            if (params.dry_run) {
                will_require_imatrix = true;
            } else {
                mod.impl.logError("\n============================================================================\n" ++
                    " ERROR: this quantization requires an importance matrix!\n" ++
                    "        - offending tensor: %s\n" ++
                    "        - target type: %s\n" ++
                    "============================================================================\n\n", .{ m.name.ptr, typeName(m.target_type) });
                return exc.throw(.runtime_error, "this quantization requires an imatrix!", .{});
            }
        }
    }

    // Missing imatrix coverage, reported early.
    if (values_data) |vd| {
        var no_imatrix: std.ArrayList([:0]const u8) = .empty;
        defer no_imatrix.deinit(std.heap.c_allocator);
        for (metadata) |*m| {
            if (!m.allows_quantization or unused_kv_tensors.contains(m.name)) continue;
            if (nameMatchTokenEmbd(m.name) or nameMatchOutputWeight(m.name)) continue;
            if (vd.get(m.remapped_imatrix_name) == null) no_imatrix.append(std.heap.c_allocator, m.name) catch oom();
        }

        if (no_imatrix.items.len != 0) {
            mod.impl.logWarn("%s: %zu quantizable tensors have no imatrix data:\n", .{ "llama_model_quantize_impl", no_imatrix.items.len });
            for (no_imatrix.items) |name| mod.impl.logWarn("%s:     %s\n", .{ "llama_model_quantize_impl", name.ptr });
        }
    }

    // Split info.
    if (n_split > 1) {
        for (ctx_outs, 0..) |ctx, i| {
            mod.impl.llama_c.gguf_set_val_u16(ctx, KeyZ.init(a, .split_no).ptr(), @intCast(i));
            mod.impl.llama_c.gguf_set_val_u16(ctx, KeyZ.init(a, .split_count).ptr(), n_split);
            mod.impl.llama_c.gguf_set_val_i32(ctx, KeyZ.init(a, .split_tensors_count).ptr(), @intCast(tensors.items.len));
        }
    }

    var total_size_org: usize = 0;
    var total_size_new: usize = 0;

    var read_data: std.ArrayList(u8) = .empty;
    defer read_data.deinit(std.heap.c_allocator);
    var work: std.ArrayList(u8) = .empty;
    defer work.deinit(std.heap.c_allocator);
    var f32_conv_buf: std.ArrayList(f32) = .empty;
    defer f32_conv_buf.deinit(std.heap.c_allocator);

    const max_buf_size: usize = if (params.max_buf_size != 0) params.max_buf_size else max_buf_size_default;

    var bpw_overrides: mod.quant_bpw.TypeMap = .empty;
    defer bpw_overrides.deinit(std.heap.c_allocator);
    if ((params.target_bpw != -1.0 or params.target_size != -1) and !params.only_copy) {
        if (params.imatrix == null) {
            return exc.throw(.runtime_error, "--target-bpw/--target-size require an imatrix but none was provided\n", .{});
        }
        if (params.pure) {
            mod.impl.logWarn("%s: --target-bpw/--target-size specified with --pure, ignoring --pure\n", .{"llama_model_quantize_impl"});
        }
        if (params.target_size >= 0) {
            mod.impl.logInfo("%s: computing tensor quantization mix to achieve file size %.2f MiB\n", .{ "llama_model_quantize_impl", @as(f64, @floatFromInt(params.target_size)) / 1024.0 / 1024.0 });
        } else {
            mod.impl.logInfo("%s: computing tensor quantization mix to achieve %.4f bpw\n", .{ "llama_model_quantize_impl", @as(f64, params.target_bpw) });
        }

        if (qs.has_ignored_types) {
            var barred: std.ArrayList(u8) = .empty;
            defer barred.deinit(std.heap.c_allocator);
            for (qs.ignored_types, 0..) |ig, i| {
                if (ig) {
                    if (barred.items.len != 0) barred.appendSlice(std.heap.c_allocator, ", ") catch oom();
                    barred.appendSlice(std.heap.c_allocator, std.mem.span(typeName(@intCast(i)))) catch oom();
                }
            }
            barred.append(std.heap.c_allocator, 0) catch oom();

            mod.impl.logInfo("%s: --target-exclude ignores quant types: %s\n", .{ "llama_model_quantize_impl", @as([*:0]const u8, @ptrCast(barred.items.ptr)) });

            // Pinned types take precedence over ignored ones.
            for (qs.tensor_type_patterns.items) |*p| {
                if (p.type < mod.impl.llama_c.GGML_TYPE_COUNT and qs.ignored(p.type)) {
                    mod.impl.logWarn("%s: --tensor-type pattern '%s' pins type %s which is ignored by --target-exclude, keeping the pinned type\n", .{
                        "llama_model_quantize_impl", p.pattern, typeName(p.type),
                    });
                }
            }

            const type_flags = [_]struct { [*:0]const u8, mod.impl.llama_c.enum_ggml_type }{
                .{ "--token-embedding-type", params.token_embedding_type },
                .{ "--output-tensor-type", params.output_tensor_type },
            };
            for (type_flags) |tf| {
                if (tf[1] < mod.impl.llama_c.GGML_TYPE_COUNT and qs.ignored(tf[1])) {
                    mod.impl.logWarn("%s: %s pins type %s which is ignored by --target-exclude, keeping the pinned type\n", .{ "llama_model_quantize_impl", tf[0], typeName(tf[1]) });
                }
            }
        }

        // The tensor types fixed by --tensor-type and the embedding and
        // output flags.
        var locked_tensors: mod.quant_bpw.TypeMap = .empty;
        defer locked_tensors.deinit(std.heap.c_allocator);
        for (tensors.items, metadata) |w, *m| {
            if (!m.allows_quantization) continue;
            const name = nameOf(w.tensor);
            var locked = try tensorTypeOverrideFor(&qs, name, exc);
            if (m.category == .token_embd) {
                const named = locked != mod.impl.llama_c.GGML_TYPE_COUNT and std.mem.eql(u8, name, "per_layer_token_embd.weight");
                if (params.token_embedding_type < mod.impl.llama_c.GGML_TYPE_COUNT and !named) {
                    locked = params.token_embedding_type;
                } else if (locked == mod.impl.llama_c.GGML_TYPE_COUNT and qs.has_tied_embeddings and params.output_tensor_type < mod.impl.llama_c.GGML_TYPE_COUNT) {
                    // Tied embeddings take the output type, as in
                    // llama_tensor_get_type_impl.
                    locked = params.output_tensor_type;
                }
            } else if (m.category == .output and params.output_tensor_type < mod.impl.llama_c.GGML_TYPE_COUNT) {
                locked = params.output_tensor_type;
            }

            if (locked != mod.impl.llama_c.GGML_TYPE_COUNT) locked_tensors.put(std.heap.c_allocator, name, locked) catch oom();
        }

        // No budget for the KV tensors no layer runs.
        for (metadata) |*m| {
            if (m.allows_quantization and unused_kv_tensors.contains(m.name)) locked_tensors.put(std.heap.c_allocator, m.name, m.target_type) catch oom();
        }

        // The types that meet the size or bpw target.
        const lt: ?*const mod.quant_bpw.TypeMap = if (locked_tensors.count() == 0) null else &locked_tensors;
        bpw_overrides = try mod.quant_bpw.targetBpwType(&ml, &qs, tensors.items, &mapped, &re_blk, values_data, activations_data, statistics_data, stats_schema, lt, nthread, exc);
        for (tensors.items, metadata) |w, *m| {
            const name = nameOf(w.tensor);
            if (bpw_overrides.get(name)) |t| {
                m.target_type = t;
                m.requires_imatrix = requiresImatrix(name, m.target_type, ftype);
            }
        }
    }

    var cur_split: c_int = -1;
    var fout: OutFile = .{};
    defer fout.close();

    const Files = struct {
        /// The `close_ofstream` lambda: the metadata goes in front, now
        /// that every tensor's offset is known.
        fn close(f: *OutFile, ctxs: []?*mod.impl.llama_c.gguf_context, cur: c_int) void {
            if (!f.isOpen()) return;
            f.seekStart();
            const ctx = ctxs[@intCast(cur)];
            const data = std.heap.c_allocator.alloc(u8, mod.impl.llama_c.gguf_get_meta_size(ctx)) catch oom();
            defer std.heap.c_allocator.free(data);
            mod.impl.llama_c.gguf_get_meta_data(ctx, data.ptr);
            f.write(data.ptr, data.len);
            f.close();
        }

        /// The `new_ofstream` lambda.
        fn open(f: *OutFile, ctxs: []?*mod.impl.llama_c.gguf_context, cur: *c_int, index: c_int, out: [:0]const u8, keep_split: bool, n: u16, exc_: *mod.impl.Exception) mod.impl.Thrown!void {
            cur.* = index;
            mod.impl.assert(ctxs[@intCast(index)] != null, "llama-quant.cpp", 3584, "ctx_outs[cur_split] && \"Find uninitialized gguf_context\"");
            var path_buf: ?[]u8 = null;
            defer if (path_buf) |b| std.heap.c_allocator.free(b);
            var fname: [*:0]const u8 = out.ptr;
            if (keep_split) {
                // `fname_out.size() + sizeof("-00000-of-00000.gguf")`, NUL
                // included.
                const b = std.heap.c_allocator.alloc(u8, out.len + "-00000-of-00000.gguf".len + 1) catch oom();
                @memset(b, 0);
                path_buf = b;
                _ = mod.api.llama.llama_split_path(b.ptr, b.len, out.ptr, index, n);
                fname = @ptrCast(b.ptr);
            }
            f.* = try OutFile.open(fname, exc_);
            const meta_size = mod.impl.llama_c.gguf_get_meta_size(ctxs[@intCast(index)]);
            // A placeholder for the metadata.
            f.zeros(meta_size);
        }
    };

    // No output file for dry_run.
    if (!params.dry_run) try Files.open(&fout, ctx_outs, &cur_split, 0, fname_out, params.keep_split, n_split, exc);

    // The main pass.
    for (tensors.items, metadata) |weight, *tm| {
        if (params.abort_callback) |cb| {
            if (cb(params.abort_callback_data)) return exc.throw(.runtime_error, "interrupted", .{});
        }
        const tensor = weight.tensor;

        if (!params.dry_run and (weight.idx != cur_split and params.keep_split)) {
            Files.close(&fout, ctx_outs, cur_split);
            try Files.open(&fout, ctx_outs, &cur_split, weight.idx, fname_out, params.keep_split, n_split, exc);
        }

        const tensor_size = mod.impl.llama_c.ggml_nbytes(tensor);

        idx += 1;
        var shape: [256]u8 = undefined;
        mod.impl.logInfo("[%4d/%4d] %-36s - [%s], type = %6s, ", .{
            idx, ml.n_tensors, mod.impl.llama_c.ggml_get_name(tensor), formatTensorShape(tensor, &shape), typeName(tensor.type),
        });

        const cur_type = tensor.type;
        const new_type = tm.target_type;

        // Already the type chosen: nothing to do.
        const do_quantize = cur_type != new_type;

        var new_size: usize = undefined;

        if (params.dry_run) {
            // The size the quantization would have, without quantizing.
            if (do_quantize) {
                new_size = @as(usize, @intCast(mod.impl.llama_c.ggml_nrows(tensor))) * mod.impl.llama_c.ggml_row_size(new_type, tensor.ne[0]);
                mod.impl.logInfo("size = %.2f MiB -> %.2f MiB (%s)\n", .{ mib(tensor_size), mib(new_size), typeName(new_type) });
                if (!will_require_imatrix and tm.requires_imatrix) will_require_imatrix = true;
            } else {
                new_size = tensor_size;
                mod.impl.logInfo("size = %.2f MiB\n", .{mib(new_size)});
            }
            total_size_org += tensor_size;
            total_size_new += new_size;
            continue;
        }

        if (!do_quantize) {
            new_size = tensor_size;
            mod.impl.logInfo("size = %.2f MiB\n", .{mib(tensor_size)});

            // Copy in slabs of whole rows, so that each slab can be validated.
            const row_size = mod.impl.llama_c.ggml_row_size(tensor.type, tensor.ne[0]);
            const slab_size = @max(row_size, (max_buf_size / row_size) * row_size);

            var offs: usize = 0;
            while (offs < tensor_size) : (offs += slab_size) {
                const size = @min(slab_size, tensor_size - offs);
                fout.write(@ptrCast((try loadRange(&ml, weight, &read_data, offs, size, exc)).?), size);
            }
        } else {
            var imatrix: ?[*]const f32 = null;
            if (values_data) |vd| {
                if (vd.get(tm.remapped_imatrix_name)) |entry| {
                    const want: usize = @intCast(tensor.ne[0] * tensor.ne[2] * tensor.ne[3]);
                    if (entry.*.len == want) {
                        imatrix = entry.*.ptr;
                    } else {
                        const got: c_int = @truncate(@as(i64, @intCast(entry.*.len)));
                        const size_int: c_int = @as(c_int, @truncate(tensor.ne[0])) *% @as(c_int, @truncate(tensor.ne[2])) *% @as(c_int, @truncate(tensor.ne[3]));
                        mod.impl.logInfo("\n====== %s: imatrix size %d is different from tensor size %d for %s\n", .{
                            "llama_model_quantize_impl", got, size_int, mod.impl.llama_c.ggml_get_name(tensor),
                        });
                        // An old split Mixtral with a new imatrix lands
                        // here; tok_embd always does, and is let through.
                        if (!nameMatchTokenEmbd(nameOf(tensor))) {
                            return exc.throw(.runtime_error, "imatrix size {d} is different from tensor size {d} for {s}", .{ got, size_int, nameOf(tensor) });
                        }
                    }
                } else {
                    mod.impl.logInfo("\n====== %s: did not find imatrix data for %s\n", .{ "llama_model_quantize_impl", mod.impl.llama_c.ggml_get_name(tensor) });
                }
            }
            if (imatrix == null and tm.requires_imatrix) {
                mod.impl.logError("\n\n============================================================\n", .{});
                mod.impl.logError("Missing importance matrix for tensor %s in a very low-bit quantization\n", .{mod.impl.llama_c.ggml_get_name(tensor)});
                mod.impl.logError("The result will be garbage, so bailing out\n", .{});
                mod.impl.logError("============================================================\n\n", .{});
                return exc.throw(.runtime_error, "Missing importance matrix for tensor {s} in a very low-bit quantization", .{nameOf(tensor)});
            }

            if (mod.impl.llama_c.ggml_is_quantized(tensor.type) and !params.allow_requantize) {
                return exc.throw(.runtime_error, "requantizing from type {s} is disabled", .{typeName(tensor.type)});
            }

            mod.impl.logInfo("converting to %7s ", .{typeName(new_type)});
            _ = stdlib.libc.fflush(mod.impl.cStdout());
            // and what a tool wrote through `stdlib.stdio`
            stdlib.stdio.stdout().flush();

            const n_per_row = tensor.ne[0];
            const nrows_per_expert = tensor.ne[1];
            const nrows_total = mod.impl.llama_c.ggml_nrows(tensor);

            const row_size_src = mod.impl.llama_c.ggml_row_size(tensor.type, n_per_row);
            const row_size_dst = mod.impl.llama_c.ggml_row_size(new_type, n_per_row);

            // The rows go in slabs, so that the buffers stay below
            // `max_buf_size`.
            const bytes_per_row = row_size_src + row_size_dst + (if (tensor.type == mod.impl.llama_c.GGML_TYPE_F32) 0 else @as(usize, @intCast(n_per_row)) * @sizeOf(f32));
            const nrows_slab: i64 = @max(1, @min(nrows_total, @as(i64, @bitCast(max_buf_size / bytes_per_row))));

            const min_chunk_size: i64 = 32 * 512;
            const chunk_size: i64 = if (n_per_row >= min_chunk_size) n_per_row else n_per_row * @divTrunc(min_chunk_size + n_per_row - 1, n_per_row);

            // Rows across all experts in one pass, to keep every thread busy.
            new_size = 0;
            var ir: i64 = 0;
            while (ir < nrows_total) : (ir += nrows_slab) {
                const nrows_cur = @min(nrows_slab, nrows_total - ir);
                const nelements_cur = nrows_cur * n_per_row;
                const nrows_cur_u: usize = @intCast(nrows_cur);

                const src = try loadRange(&ml, weight, &read_data, @as(usize, @intCast(ir)) * row_size_src, nrows_cur_u * row_size_src, exc);

                var f32_data: [*]const f32 = undefined;
                if (tensor.type == mod.impl.llama_c.GGML_TYPE_F32) {
                    f32_data = @ptrCast(@alignCast(src));
                } else {
                    if (f32_conv_buf.items.len < @as(usize, @intCast(nelements_cur))) f32_conv_buf.resize(std.heap.c_allocator, @intCast(nelements_cur)) catch oom();
                    try dequantize(tensor.type, src.?, f32_conv_buf.items.ptr, @intCast(nelements_cur), nthread, exc);
                    f32_data = f32_conv_buf.items.ptr;
                }

                if (work.items.len < nrows_cur_u * row_size_dst) work.resize(std.heap.c_allocator, nrows_cur_u * row_size_dst) catch oom();

                const nchunk = @divTrunc(nelements_cur + chunk_size - 1, chunk_size);
                const nthread_use: i64 = if (nthread > 1) @max(1, @min(@as(i64, nthread), nchunk)) else 1;

                const size_cur = try quantizeRows(new_type, f32_data, work.items.ptr, chunk_size, ir, nrows_cur, nrows_per_expert, n_per_row, imatrix, nthread_use, exc);

                fout.write(work.items.ptr, size_cur);
                new_size += size_cur;
            }
            mod.impl.logInfo("size = %.2f MiB -> %.2f MiB\n", .{ mib(tensor_size), mib(new_size) });
        }
        total_size_org += tensor_size;
        total_size_new += new_size;

        // The metadata, as we go.
        const ctx = ctx_outs[@intCast(cur_split)];
        mod.impl.llama_c.gguf_set_tensor_type(ctx, tm.name.ptr, new_type);
        mod.impl.assert(mod.impl.llama_c.gguf_get_tensor_size(ctx, mod.impl.llama_c.gguf_find_tensor(ctx, tm.name.ptr)) == new_size, "llama-quant.cpp", 3752, "gguf_get_tensor_size(ctx_outs[cur_split].get(), gguf_find_tensor(ctx_outs[cur_split].get(), metadata[i].name.c_str())) == new_size");

        // The data is already written; add the padding.
        fout.zeros(std.mem.alignForward(usize, new_size, alignment) - new_size);

        // Unmap the tensor to free memory.
        if (ml.use_mmap) ml.unmapWeight(weight);
    }

    if (!params.dry_run) Files.close(&fout, ctx_outs, cur_split);

    const n_elements: f64 = @floatFromInt(ml.n_elements);
    mod.impl.logInfo("%s: model size  = %8.2f MiB (%7.4f BPW)\n", .{ "llama_model_quantize_impl", mib(total_size_org), @as(f64, @floatFromInt(total_size_org)) * 8.0 / n_elements });
    mod.impl.logInfo("%s: quant size  = %8.2f MiB (%7.4f BPW)\n", .{ "llama_model_quantize_impl", mib(total_size_new), @as(f64, @floatFromInt(total_size_new)) * 8.0 / n_elements });

    if (params.imatrix == null and params.dry_run and will_require_imatrix) {
        mod.impl.logWarn("%s: WARNING: dry run completed successfully, but actually completing this quantization will require an imatrix!\n", .{"llama_model_quantize_impl"});
    }

    if (qs.n_fallback > 0) {
        mod.impl.logWarn("%s: WARNING: %d of %d tensor(s) required fallback quantization\n", .{ "llama_model_quantize_impl", qs.n_fallback, ml.n_tensors });
    }
}

/// Ports `llama_model_quantize_default_params` (llama-quant.cpp:3777 @1579b0254).
///
/// Return: the default parameters.
pub fn defaultParams() mod.impl.llama_c.llama_model_quantize_params {
    return .{
        .nthread = 0,
        .ftype = mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q8_0,
        .output_tensor_type = mod.impl.llama_c.GGML_TYPE_COUNT,
        .token_embedding_type = mod.impl.llama_c.GGML_TYPE_COUNT,
        .allow_requantize = false,
        .quantize_output_tensor = true,
        .only_copy = false,
        .pure = false,
        .keep_split = false,
        .dry_run = false,
        .imatrix = null,
        .kv_overrides = null,
        .tt_overrides = null,
        .prune_layers = null,
        .max_buf_size = max_buf_size_default,
        .activations = null,
        .statistics = null,
        .stats_schema = null,
        .target_bpw = -1.0,
        .target_size = -1,
        .state_file = null,
        .target_exclude = null,
        .abort_callback = null,
        .abort_callback_data = null,
    };
}

// -----------------------------------------------------------------------------
// The type-selection helpers of llama-ext.h

/// Mirrors `llama_quant_model_desc` (llama-ext.h:57 @1579b0254).
pub const ModelDesc = extern struct {
    architecture: [*:0]const u8,
    n_embd: u32,
    n_ff: u32,
    n_layer: u32,
    n_head: u32,
    n_head_kv: u32,
    n_expert: u32,
    n_embd_head_k: u32,
    n_embd_head_v: u32,
};

/// Ports `llama_quant_init` (llama-quant.cpp:3819 @1579b0254).
///
/// Parameters:
/// - `model`: the model; borrowed for the state's life.
/// - `params`: the parameters; borrowed for the state's life.
/// - `exc`: receives a pattern's `regex_error`.
///
/// Return: the state, owned by the caller; free it with `quantFree`.
pub fn quantInit(model: *const mod.model.Model, params: *const mod.impl.llama_c.llama_model_quantize_params, exc: *mod.impl.Exception) mod.impl.Thrown!*State {
    const qs = std.heap.c_allocator.create(State) catch oom();
    errdefer std.heap.c_allocator.destroy(qs);
    qs.* = try State.init(model, params, exc);
    return qs;
}

/// Ports `llama_quant_free` (llama-quant.cpp:3823 @1579b0254), which takes
/// the state `const`, as `delete` may.
///
/// Return: nothing.
pub fn quantFree(qs: *const State) void {
    const m = @constCast(qs);
    m.deinit();
    std.heap.c_allocator.destroy(m);
}

/// Ports `llama_quant_model_from_metadata` (llama-quant.cpp:3827 @1579b0254):
/// a model with only what type selection reads.
///
/// Parameters:
/// - `desc`: the descriptor.
/// - `exc`: receives what `llama_model_create` throws.
///
/// Return: the model, owned by the caller; free it with `deinit` and
/// `allocator.destroy`.
pub fn modelFromMetadata(desc: *const ModelDesc, exc: *mod.impl.Exception) mod.impl.Thrown!*mod.model.Model {
    const a = mod.arch.archFromString(std.mem.span(desc.architecture));
    const m = std.heap.c_allocator.create(mod.model.Model) catch oom();
    errdefer std.heap.c_allocator.destroy(m);
    m.* = try mod.model.Model.createArch(a, mod.model.defaultParams(), exc);
    m.arch = a;

    // Only LLM_TYPE_70B matters to the rules.
    if (m.arch == .llama and desc.n_layer == 80 and desc.n_head != desc.n_head_kv) m.type = .@"70b";

    const hp = &m.hparams;
    hp.n_embd = desc.n_embd;
    hp.n_embd_head_k_full = desc.n_embd_head_k;
    hp.n_embd_head_v_full = desc.n_embd_head_v;
    hp.n_layer_all = desc.n_layer;
    mod.impl.assert(desc.n_layer > 0 and desc.n_layer <= 512, "llama-quant.cpp", 3840, "desc->n_layer > 0 && desc->n_layer <= LLAMA_MAX_LAYERS");
    hp.n_expert = desc.n_expert;

    for (0..desc.n_layer) |i| {
        hp.n_head_arr[i] = desc.n_head;
        hp.n_head_kv_arr[i] = desc.n_head_kv;
        hp.n_ff_arr[i] = desc.n_ff;
    }
    return m;
}

/// Ports `llama_quant_tensor_allows_quantization` (llama-quant.cpp:3852
/// @1579b0254).
///
/// Return: whether `tensor` may be quantized under `qs`'s parameters.
pub fn quantTensorAllowsQuantization(qs: *const State, tensor: *const mod.impl.llama_c.ggml_tensor) bool {
    return tensorAllowsQuantization(qs.params, qs.model.arch, tensor);
}

/// Ports `llama_quant_compute_types` (llama-quant.cpp:3856 @1579b0254): the
/// type each tensor would get, with the state reset first.
///
/// Parameters:
/// - `qs`: the state; its counters are reset and advanced.
/// - `ftype`: the file type, in place of the parameters'.
/// - `tensors`: the tensors, in file order.
/// - `result_types`: receives one type per tensor.
/// - `exc`: receives what type selection throws.
///
/// Return: nothing, or `error.Thrown`.
pub fn quantComputeTypes(qs: *State, ftype: mod.impl.llama_c.enum_llama_ftype, tensors: []const *mod.impl.llama_c.ggml_tensor, result_types: []mod.impl.llama_c.enum_ggml_type, exc: *mod.impl.Exception) mod.impl.Thrown!void {
    qs.n_attention_wv = 0;
    qs.n_ffn_down = 0;
    qs.n_ffn_gate = 0;
    qs.n_ffn_up = 0;
    qs.i_attention_wv = 0;
    qs.i_ffn_down = 0;
    qs.i_ffn_gate = 0;
    qs.i_ffn_up = 0;
    qs.n_fallback = 0;
    qs.has_imatrix = false;
    qs.has_tied_embeddings = true;

    const names = std.heap.c_allocator.alloc([]const u8, tensors.len) catch oom();
    defer std.heap.c_allocator.free(names);
    const categories = std.heap.c_allocator.alloc(Category, tensors.len) catch oom();
    defer std.heap.c_allocator.free(categories);
    for (tensors, names) |t, *n| n.* = nameOf(t);

    initCounters(qs, names, categories);

    // The caller's parameters with the requested file type.
    var local_params = qs.params.*;
    local_params.ftype = ftype;

    const default_type = ftypeGetDefaultType(ftype);

    for (tensors, categories, result_types) |t, cat, *r| {
        r.* = try getType(qs, &local_params, t, default_type, cat, exc);
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(State);
}

test "categories follow the C++'s precedence" {
    try std.testing.expectEqual(Category.output, getCategory("output.weight"));
    try std.testing.expectEqual(Category.token_embd, getCategory("per_layer_token_embd.weight"));
    try std.testing.expectEqual(Category.attention_qkv, getCategory("blk.0.attn_qkv.weight"));
    try std.testing.expectEqual(Category.attention_v, getCategory("blk.0.attn_v.weight"));
    try std.testing.expectEqual(Category.ffn_up, getCategory("blk.0.ffn_up_exps.weight"));
    try std.testing.expectEqual(Category.ffn_gate, getCategory("blk.0.ffn_gate_inp.weight"));
    try std.testing.expectEqual(Category.other, getCategory("blk.0.attn_norm.weight"));
}

test "use_more_bits truncates as C does" {
    // (0 - 32/8) % 3 is -1 in C, never 2.
    try std.testing.expect(useMoreBits(0, 32));
    try std.testing.expect(!useMoreBits(5, 32));
    try std.testing.expect(useMoreBits(6, 32));
    try std.testing.expect(useMoreBits(28, 32));
}

test "default types" {
    try std.testing.expectEqual(@as(mod.impl.llama_c.enum_ggml_type, mod.impl.llama_c.GGML_TYPE_IQ2_XS), ftypeGetDefaultType(mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S));
    try std.testing.expectEqual(@as(mod.impl.llama_c.enum_ggml_type, mod.impl.llama_c.GGML_TYPE_COUNT), ftypeGetDefaultType(mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_NVFP4));
}
