//! Opening a model: its metadata, its file type, and its tensors.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-model-loader.cpp` -- `llama_file_version_name`,
//!   `llama_ftype_name`, `llama_get_list_splits`, `weight_buft_supported`,
//!   `select_weight_buft`, and every member of `llama_model_loader`
//! - `llama.cpp/src/llama-model-loader.h` -- `llama_fver`,
//!   `llama_tensor_weight`, `weight_name_comparer`, the `TENSOR_*` flags,
//!   `lazy_read`, `ctx_key` and its comparator, and `buft_list_t`
//! - `llama.cpp/src/llama-arch.h` -- `LLM_TN_IMPL`
//! - `llama.cpp/src/llama-impl.cpp` -- `replace_all`, `gguf_data_to_str`
//!   and `gguf_kv_to_str`
//!
//! All at v1.1.1 (`1579b0254`). The typed getters the constructor and the
//! model use are `gguf_meta.zig`'s.
//!
//! # Scope
//!
//! All of `llama_model_loader`: the metadata half, everything up to and
//! including `print_info`, which is what loading hyperparameters needs; and
//! the tensor half -- creating each weight's metadata in the context of the
//! buffer type chosen for it, mapping the files, and loading the data.
//! `llama_file` and the mappings are `mmap.zig`'s.
//!
//! # The weights' order is the C++ map's
//!
//! `weights_map` is a `std`'s `map` under `weight_name_comparer`: by the
//! block index `sscanf` reads from `blk.%d.`, then by name. The file type
//! is guessed from it in that order, and the first type to reach the
//! highest count wins a tie, so the order is part of the answer. `Weight`s
//! are sorted the same way here, and the block index is read by libc's own
//! `sscanf` so its edge cases are the C++'s.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");

const MiB: usize = 1024 * 1024;
const GiB: usize = 1024 * MiB;

/// Mirrors `llama_fver` (llama-model-loader.h:22 @1579b0254).
pub const FileVersion = enum(u32) {
    v1 = 1,
    v2 = 2,
    v3 = 3,
    _,
};

/// Ports `llama_file_version_name` (llama-model-loader.cpp:22 @1579b0254).
pub fn fileVersionName(version: FileVersion) [:0]const u8 {
    return switch (version) {
        .v1 => "GGUF V1 (support until nov 2023)",
        .v2 => "GGUF V2",
        .v3 => "GGUF V3 (latest)",
        _ => "unknown",
    };
}

/// Ports `llama_ftype_name` (llama-model-loader.cpp:34 @1579b0254): the
/// name, with `(guessed) ` in front when `LLAMA_FTYPE_GUESSED` is set.
pub fn ftypeName(ftype: c_uint) [:0]const u8 {
    const prefixed: [:0]const u8 = switch (ftype & ~@as(c_uint, mod.impl.llama_c.LLAMA_FTYPE_GUESSED)) {
        mod.impl.llama_c.LLAMA_FTYPE_ALL_F32 => "(guessed) all F32",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_F16 => "(guessed) F16",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_BF16 => "(guessed) BF16",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q1_0 => "(guessed) Q1_0",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_0 => "(guessed) Q2_0",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_F8_E4M3 => "(guessed) F8_E4M3",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_0 => "(guessed) Q4_0",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_1 => "(guessed) Q4_1",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_0 => "(guessed) Q5_0",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_1 => "(guessed) Q5_1",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q8_0 => "(guessed) Q8_0",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_MXFP4_MOE => "(guessed) MXFP4 MoE",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_NVFP4 => "(guessed) NVFP4",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K => "(guessed) Q2_K - Medium",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K_S => "(guessed) Q2_K - Small",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_S => "(guessed) Q3_K - Small",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M => "(guessed) Q3_K - Medium",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_L => "(guessed) Q3_K - Large",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_S => "(guessed) Q4_K - Small",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M => "(guessed) Q4_K - Medium",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_S => "(guessed) Q5_K - Small",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_M => "(guessed) Q5_K - Medium",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q6_K => "(guessed) Q6_K",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ1_0 => "(guessed) TQ1_0 - 1.69 bpw ternary",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ2_0 => "(guessed) TQ2_0 - 2.06 bpw ternary",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XXS => "(guessed) IQ2_XXS - 2.0625 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XS => "(guessed) IQ2_XS - 2.3125 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S => "(guessed) IQ2_S - 2.5 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_M => "(guessed) IQ2_M - 2.7 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS => "(guessed) IQ3_XS - 3.3 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS => "(guessed) IQ3_XXS - 3.0625 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_S => "(guessed) IQ1_S - 1.5625 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_M => "(guessed) IQ1_M - 1.75 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_NL => "(guessed) IQ4_NL - 4.5 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_XS => "(guessed) IQ4_XS - 4.25 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_S => "(guessed) IQ3_S - 3.4375 bpw",
        mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_M => "(guessed) IQ3_S mix - 3.66 bpw",
        else => "(guessed) unknown, may not work",
    };
    const guessed_prefix_len = "(guessed) ".len;
    return if (ftype & mod.impl.llama_c.LLAMA_FTYPE_GUESSED != 0) prefixed else prefixed[guessed_prefix_len..];
}

// -----------------------------------------------------------------------------
// Metadata as text

fn oom() noreturn {
    mod.impl.abort("llama-model-loader.cpp", 0, "out of memory");
}

fn appendPrint(out: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) void {
    out.print(std.heap.c_allocator, fmt, args) catch oom();
}

/// `snprintf` with a C format, appended; for the conversions whose exact
/// digits only libc can promise, `%f` above all.
fn appendC(out: *std.ArrayList(u8), comptime fmt: [:0]const u8, args: anytype) void {
    var buf: [512]u8 = undefined;
    const n = @call(.auto, stdlib.libc.snprintf, .{ &buf, buf.len, fmt.ptr } ++ args);
    out.appendSlice(std.heap.c_allocator, buf[0..@min(@as(usize, @intCast(n)), buf.len - 1)]) catch oom();
}

/// Ports `gguf_data_to_str` (llama-impl.cpp:141 @1579b0254): one element
/// as `std`'s `to_string` writes it, so a float has six decimals.
fn dataToStr(out: *std.ArrayList(u8), ty: mod.impl.llama_c.enum_gguf_type, data: ?*const anyopaque, i: usize) void {
    const p: [*]const u8 = @ptrCast(data.?);
    switch (ty) {
        mod.impl.llama_c.GGUF_TYPE_UINT8 => appendPrint(out, "{d}", .{p[i]}),
        mod.impl.llama_c.GGUF_TYPE_INT8 => appendPrint(out, "{d}", .{@as([*]const i8, @ptrCast(p))[i]}),
        mod.impl.llama_c.GGUF_TYPE_UINT16 => appendPrint(out, "{d}", .{@as([*]align(1) const u16, @ptrCast(p))[i]}),
        mod.impl.llama_c.GGUF_TYPE_INT16 => appendPrint(out, "{d}", .{@as([*]align(1) const i16, @ptrCast(p))[i]}),
        mod.impl.llama_c.GGUF_TYPE_UINT32 => appendPrint(out, "{d}", .{@as([*]align(1) const u32, @ptrCast(p))[i]}),
        mod.impl.llama_c.GGUF_TYPE_INT32 => appendPrint(out, "{d}", .{@as([*]align(1) const i32, @ptrCast(p))[i]}),
        mod.impl.llama_c.GGUF_TYPE_UINT64 => appendPrint(out, "{d}", .{@as([*]align(1) const u64, @ptrCast(p))[i]}),
        mod.impl.llama_c.GGUF_TYPE_INT64 => appendPrint(out, "{d}", .{@as([*]align(1) const i64, @ptrCast(p))[i]}),
        mod.impl.llama_c.GGUF_TYPE_FLOAT32 => appendC(out, "%f", .{@as(f64, @as([*]align(1) const f32, @ptrCast(p))[i])}),
        mod.impl.llama_c.GGUF_TYPE_FLOAT64 => appendC(out, "%f", .{@as([*]align(1) const f64, @ptrCast(p))[i]}),
        mod.impl.llama_c.GGUF_TYPE_BOOL => appendPrint(out, "{s}", .{if (@as([*]const i8, @ptrCast(p))[i] != 0) "true" else "false"}),
        else => appendPrint(out, "unknown type {d}", .{ty}),
    }
}

/// Ports `gguf_kv_to_str` (llama-impl.cpp:158 @1579b0254).
///
/// Parameters:
/// - `ctx`: the metadata.
/// - `i`: the key's index.
/// - `max_len`: arrays are rendered only until the result is longer than
///   this; `std.math.maxInt(usize)`, the C++'s default, renders all of them.
/// - `out`: receives the text, into an empty list.
///
/// Return: nothing.
pub fn kvToStr(ctx: *const mod.impl.llama_c.gguf_context, i: i64, max_len: usize, out: *std.ArrayList(u8)) void {
    const ty = mod.impl.llama_c.gguf_get_kv_type(ctx, i);
    switch (ty) {
        mod.impl.llama_c.GGUF_TYPE_STRING => out.appendSlice(std.heap.c_allocator, mod.gguf_meta.cString(mod.impl.llama_c.gguf_get_val_str(ctx, i))) catch oom(),
        mod.impl.llama_c.GGUF_TYPE_ARRAY => {
            const arr_type = mod.impl.llama_c.gguf_get_arr_type(ctx, i);
            const arr_n: usize = mod.impl.llama_c.gguf_get_arr_n(ctx, i);
            const data = if (arr_type == mod.impl.llama_c.GGUF_TYPE_STRING) null else mod.impl.llama_c.gguf_get_arr_data(ctx, i);
            out.append(std.heap.c_allocator, '[') catch oom();
            var j: usize = 0;
            while (j < arr_n and out.items.len <= max_len) : (j += 1) {
                if (j > 0) out.appendSlice(std.heap.c_allocator, ", ") catch oom();
                if (arr_type == mod.impl.llama_c.GGUF_TYPE_STRING) {
                    const str = mod.gguf_meta.cString(mod.impl.llama_c.gguf_get_arr_str(ctx, i, @intCast(j)));
                    out.append(std.heap.c_allocator, '"') catch oom();
                    for (str) |ch| {
                        if (ch == '\\' or ch == '"') out.append(std.heap.c_allocator, '\\') catch oom();
                        out.append(std.heap.c_allocator, ch) catch oom();
                    }
                    out.append(std.heap.c_allocator, '"') catch oom();
                } else if (arr_type == mod.impl.llama_c.GGUF_TYPE_ARRAY) {
                    out.appendSlice(std.heap.c_allocator, "???") catch oom();
                } else {
                    dataToStr(out, arr_type, data, j);
                }
            }
            if (j == arr_n) out.append(std.heap.c_allocator, ']') catch oom();
        },
        else => dataToStr(out, ty, mod.impl.llama_c.gguf_get_val_data(ctx, i), 0),
    }
}

// -----------------------------------------------------------------------------
// Weights

/// Ports `llama_tensor_weight` (llama-model-loader.h:32 @1579b0254).
pub const Weight = struct {
    /// Which file the data is in.
    idx: u16,
    /// The data's offset in that file.
    offs: usize,
    tensor: *mod.impl.llama_c.ggml_tensor,
    /// `sscanf(name, "blk.%d.", &layer)`, -1 where it reads nothing.
    layer: c_int,

    /// Ports the constructor of `llama_tensor_weight` (llama-model-loader.h:38
    /// @1579b0254): the tensor's offset, checked against the file's size.
    fn init(file: *const mod.mmap.File, idx: u16, gguf_ctx: *const mod.impl.llama_c.gguf_context, tensor: *mod.impl.llama_c.ggml_tensor, exc: *mod.impl.Exception) mod.impl.Thrown!Weight {
        const tname = mod.gguf_meta.cString(mod.impl.llama_c.ggml_get_name(tensor));
        const tensor_idx = mod.impl.llama_c.gguf_find_tensor(gguf_ctx, mod.impl.llama_c.ggml_get_name(tensor));
        if (tensor_idx < 0) return exc.throw(.runtime_error, "tensor '{s}' not found in the model", .{tname});
        const offs = mod.impl.llama_c.gguf_get_data_offset(gguf_ctx) +% mod.impl.llama_c.gguf_get_tensor_offset(gguf_ctx, tensor_idx);
        const nbytes = mod.impl.llama_c.ggml_nbytes(tensor);
        if (offs +% nbytes < offs or offs +% nbytes > file.size) {
            return exc.throw(.runtime_error, "tensor '{s}' data is not within the file bounds, model is corrupted or incomplete", .{tname});
        }
        return .{ .idx = idx, .offs = offs, .tensor = tensor, .layer = blockOf(mod.impl.llama_c.ggml_get_name(tensor)) };
    }

    fn name(self: *const Weight) []const u8 {
        return mod.gguf_meta.cString(mod.impl.llama_c.ggml_get_name(self.tensor));
    }

    /// Ports `weight_name_comparer` (llama-model-loader.h:52 @1579b0254).
    fn lessThan(_: void, a: Weight, b: Weight) bool {
        if (a.layer != b.layer) return a.layer < b.layer;
        return std.mem.order(u8, a.name(), b.name()) == .lt;
    }
};

fn blockOf(name: [*c]const u8) c_int {
    var layer: c_int = -1;
    _ = stdlib.libc.sscanf(name, "blk.%d.", &layer);
    return layer;
}

// -----------------------------------------------------------------------------
// Lazy reads

/// Ports `lazy_read` (llama-model-loader.h:88 @1579b0254): the tensors
/// flagged `TENSOR_READ_LAZY` that are read row by row on demand rather than
/// loaded whole -- per-layer embeddings, say, kept on disk. It needs mmap.
pub const LazyRead = struct {
    /// Set by the caller before the `createTensor` calls.
    mode: mod.impl.llama_c.enum_llama_lazy_mode = mod.impl.llama_c.LLAMA_LAZY_MODE_OFF,

    /// `ranges`, a `std::map` by file index: each file's lazy byte ranges,
    /// in the order they were added.
    ranges: std.ArrayList(FileRanges) = .empty,
    /// `tensors`: the lazy tensors' names, owned.
    tensors: std.StringHashMapUnmanaged(void) = .empty,

    const FileRanges = struct { idx: u32, ranges: mod.mmap.Ranges };

    /// Below this a tensor is not read lazily under `LLAMA_LAZY_MODE_AUTO`:
    /// a lazy read has a cost that only a large tensor repays.
    const auto_min_size: usize = 4 * 1024 * 1024 * 1024;

    /// Ports `lazy_read`'s `add` (llama-model-loader.cpp:1185 @1579b0254):
    /// whether this tensor is read lazily.
    ///
    /// Parameters:
    /// - `name`: the tensor's name.
    /// - `t`: the tensor's metadata.
    /// - `w`: its weight, to record it as well; null only to ask.
    ///
    /// Return: whether the tensor is lazy.
    pub fn add(self: *LazyRead, name: []const u8, t: *const mod.impl.llama_c.ggml_tensor, w: ?*const Weight) bool {
        if (self.mode == mod.impl.llama_c.LLAMA_LAZY_MODE_OFF) return false;

        // Do not lazy-read small tensors: it has significant overhead and is
        // not worth it.
        const nbytes = mod.impl.llama_c.ggml_nbytes(t);
        if (self.mode != mod.impl.llama_c.LLAMA_LAZY_MODE_ON and nbytes <= auto_min_size) return false;

        if (!mod.mmap.Mmap.supported) {
            mod.impl.logWarn("%s: mmap is not available, so tensor %.*s (size = %zu MiB) is loaded into RAM in full\n", .{
                "add", @as(c_int, @intCast(name.len)), name.ptr, nbytes / 1024 / 1024,
            });
            return false;
        }

        if (w) |weight| {
            self.rangesFor(weight.idx).append(std.heap.c_allocator, .{ weight.offs, weight.offs +% nbytes }) catch oom();
            if (!self.tensors.contains(name)) {
                self.tensors.put(std.heap.c_allocator, std.heap.c_allocator.dupe(u8, name) catch oom(), {}) catch oom();
            }

            mod.impl.logInfo("%s: tensor %.*s (size = %zu MiB) lazy read enabled\n", .{
                "add", @as(c_int, @intCast(name.len)), name.ptr, nbytes / 1024 / 1024,
            });
        }

        return true;
    }

    /// `ranges[idx]`: the list for file `idx`, created empty, in key order.
    fn rangesFor(self: *LazyRead, idx: u32) *mod.mmap.Ranges {
        var pos: usize = 0;
        while (pos < self.ranges.items.len) : (pos += 1) {
            if (self.ranges.items[pos].idx == idx) return &self.ranges.items[pos].ranges;
            if (self.ranges.items[pos].idx > idx) break;
        }
        self.ranges.insert(std.heap.c_allocator, pos, .{ .idx = idx, .ranges = .empty }) catch oom();
        return &self.ranges.items[pos].ranges;
    }

    /// Ports `lazy_read`'s `any` (llama-model-loader.h:96 @1579b0254).
    ///
    /// Return: whether any tensor was recorded lazy.
    pub fn any(self: *const LazyRead) bool {
        return self.ranges.items.len != 0;
    }

    /// Ports `lazy_read`'s `has` (llama-model-loader.h:100 @1579b0254).
    ///
    /// Return: whether `t`, by name, was recorded lazy.
    pub fn has(self: *const LazyRead, t: *const mod.impl.llama_c.ggml_tensor) bool {
        return self.tensors.contains(mod.gguf_meta.cString(mod.impl.llama_c.ggml_get_name(t)));
    }

    /// Ports `lazy_read`'s `for_file` (llama-model-loader.h:104 @1579b0254).
    ///
    /// Return: file `idx`'s lazy ranges, empty when it has none; borrowed
    /// until the next `add` or `deinit`.
    pub fn forFile(self: *const LazyRead, idx: u32) []const [2]usize {
        for (self.ranges.items) |e| if (e.idx == idx) return e.ranges.items;
        return &.{};
    }

    /// Ports `lazy_read`'s `buft` (llama-model-loader.cpp:1177 @1579b0254):
    /// lazy tensors are gathered on the host, so no offload setting applies
    /// to them.
    ///
    /// Return: the CPU device's buffer type, or `error.Thrown` when there is
    /// no CPU device.
    pub fn buft(exc: *mod.impl.Exception) mod.impl.Thrown!mod.impl.llama_c.ggml_backend_buffer_type_t {
        const cpu_dev = mod.impl.llama_c.ggml_backend_dev_by_type(mod.impl.llama_c.GGML_BACKEND_DEVICE_TYPE_CPU) orelse
            return exc.throw(.runtime_error, "no CPU backend found", .{});
        return mod.impl.llama_c.ggml_backend_dev_buffer_type(cpu_dev);
    }

    /// Return: nothing.
    pub fn deinit(self: *LazyRead) void {
        for (self.ranges.items) |*e| e.ranges.deinit(std.heap.c_allocator);
        self.ranges.deinit(std.heap.c_allocator);
        var it = self.tensors.keyIterator();
        while (it.next()) |k| std.heap.c_allocator.free(k.*);
        self.tensors.deinit(std.heap.c_allocator);
    }
};

// -----------------------------------------------------------------------------
// The loader

/// Ports `llama_model_loader` (llama-model-loader.h:30 @1579b0254).
pub const Loader = struct {
    n_kv: c_int = 0,
    n_tensors: c_int = 0,
    n_created: c_int = 0,
    n_elements: u64 = 0,
    n_bytes: usize = 0,

    use_mmap: bool = false,
    use_direct_io: bool = false,
    check_tensors: bool = false,
    no_alloc: bool = false,
    load_mtp: bool = false,

    /// `lazy`: which tensors are read on demand. The caller sets
    /// `lazy.mode` before the `createTensor` calls.
    lazy: LazyRead = .{},

    files: std.ArrayList(mod.mmap.File) = .empty,
    ftype: c_uint = 0,
    fver: FileVersion = .v3,

    /// `weights_map`, in `weight_name_comparer` order once construction is
    /// done.
    weights: std.ArrayList(Weight) = .empty,

    /// The metadata with the caller's overrides, for the typed getters.
    meta: mod.gguf_meta.Meta,
    /// `metadata_ptr`: the metadata when this loader opened it.
    owned: ?*mod.impl.llama_c.gguf_context = null,
    /// The tensor-metadata contexts, one per file.
    contexts: std.ArrayList(*mod.impl.llama_c.ggml_context) = .empty,

    arch_name: std.ArrayList(u8) = .empty,

    /// The type counts `guessFtype` leaves for `dumpMetadata`.
    n_type_counts: [mod.impl.llama_c.GGML_TYPE_COUNT]u32 = @splat(0),

    // The tensor half.

    /// `weights_map`'s lookup: a weight's name to its index in `weights`.
    weight_index: std.StringHashMapUnmanaged(usize) = .empty,
    /// The caller's buffer-type overrides, null-pattern terminated, or null.
    tensor_buft_overrides: ?[*]const mod.impl.llama_c.llama_model_tensor_buft_override = null,
    /// How a model built from metadata alone gets its tensors' data.
    set_tensor_data: mod.impl.llama_c.llama_model_set_tensor_data_t = null,
    set_tensor_data_ud: ?*anyopaque = null,

    /// `mappings`: one per file once `initMappings` has run with mmap on.
    mappings: std.ArrayList(mod.mmap.Mmap) = .empty,
    size_done: usize = 0,
    size_data: usize = 0,
    /// `mmaps_used`: the byte range of each mapping that tensors use.
    mmaps_used: std.ArrayList([2]usize) = .empty,

    /// `ctx_map`: one tensor context per buffer type and laziness, kept in
    /// `ctx_key_comparator`'s order -- every non-lazy context before every
    /// lazy one, each group by buffer-type name.
    ctx_map: std.ArrayList(CtxEntry) = .empty,

    n_tensors_moved: usize = 0,
    first_tensor_moved_name: std.ArrayList(u8) = .empty,
    first_tensor_moved_type_name: [*:0]const u8 = "",
    first_moved_from_buft: mod.impl.llama_c.ggml_backend_buffer_type_t = null,
    first_moved_to_buft: mod.impl.llama_c.ggml_backend_buffer_type_t = null,

    /// `matmul_weight_bufts` (llama-model-loader.h:167 @1579b0254): the
    /// buffer types of the matmul weights, by name; their scales are placed
    /// with them. Keys are owned.
    matmul_weight_bufts: std.StringHashMapUnmanaged(mod.impl.llama_c.ggml_backend_buffer_type_t) = .empty,

    /// Mirrors `ctx_key` (llama-model-loader.h:150 @1579b0254): lazy
    /// tensors need a context of their own.
    pub const CtxKey = struct {
        buft: mod.impl.llama_c.ggml_backend_buffer_type_t,
        lazy: bool,

        /// Ports `ctx_key_comparator` (llama-model-loader.h:155 @1579b0254):
        /// not lazy before lazy, then by buffer-type name, so two buffer
        /// types with one name are one key.
        pub fn order(lhs: CtxKey, rhs: CtxKey) std.math.Order {
            if (lhs.lazy != rhs.lazy) return if (!lhs.lazy) .lt else .gt;
            return std.mem.order(u8, std.mem.span(mod.impl.llama_c.ggml_backend_buft_name(lhs.buft)), std.mem.span(mod.impl.llama_c.ggml_backend_buft_name(rhs.buft)));
        }
    };

    /// An entry of `ctx_map`. The model takes `ctx` when it allocates the
    /// buffers, and nulls it here.
    pub const CtxEntry = struct {
        key: CtxKey,
        ctx: ?*mod.impl.llama_c.ggml_context,
    };

    /// Where the model comes from: exactly one of these.
    pub const Source = union(enum) {
        metadata: *mod.impl.llama_c.gguf_context,
        path: [:0]const u8,
        file: *mod.impl.llama_c.FILE,
    };

    /// Ports the constructor of `llama_model_loader` (llama-model-loader.cpp:537
    /// @1579b0254), up to `print_info`.
    ///
    /// Parameters:
    /// - `source`: the metadata, a path, or an open file.
    /// - `splits`: the paths the caller gave -- the numbered splits when
    ///   they do not follow the naming scheme or live in different
    ///   directories, and any extra files past them -- else empty. Borrowed,
    ///   and left as it was.
    /// - `load_mode`: the load mode, for `use_mmap` and `use_direct_io`.
    /// - `check_tensors`, `no_alloc`, `load_mtp`: stored.
    /// - `overrides`: the caller's metadata overrides, or null.
    /// - `exc`: receives what is thrown.
    ///
    /// Return: the loader, or `error.Thrown`; free it with `deinit`.
    pub fn init(
        source: Source,
        splits: *std.ArrayList([:0]const u8),
        load_mode: mod.impl.llama_c.enum_llama_load_mode,
        check_tensors: bool,
        no_alloc: bool,
        load_mtp: bool,
        overrides: ?[*]const mod.impl.llama_c.llama_model_kv_override,
        exc: *mod.impl.Exception,
    ) mod.impl.Thrown!Loader {
        const trace: c_int = if (stdlib.env.getenv("LLAMA_TRACE")) |t| stdlib.num.atoiC(t) else 0;

        var self: Loader = .{ .meta = mod.gguf_meta.Meta.init(undefined, .unknown, overrides) };
        errdefer self.deinit();

        self.use_mmap = load_mode == mod.impl.llama_c.LLAMA_LOAD_MODE_MMAP or load_mode == mod.impl.llama_c.LLAMA_LOAD_MODE_MMAP_MLOCK or
            load_mode == mod.impl.llama_c.LLAMA_LOAD_MODE_AUTO;
        self.use_direct_io = load_mode == mod.impl.llama_c.LLAMA_LOAD_MODE_DIRECT_IO;

        const fname: []const u8 = switch (source) {
            .path => |p| p,
            else => "",
        };

        switch (source) {
            .path => |path| {
                var ctx: ?*mod.impl.llama_c.ggml_context = null;
                self.owned = mod.impl.llama_c.gguf_init_from_file(path.ptr, .{ .no_alloc = true, .ctx = &ctx }) orelse
                    return exc.throw(.runtime_error, "llama_model_loader: failed to load model from {s}", .{path});
                self.meta.ctx = self.owned.?;
                try self.readArch(exc);

                self.files.append(std.heap.c_allocator, try mod.mmap.File.open(path, "rb", self.use_direct_io, exc)) catch oom();
                self.contexts.append(std.heap.c_allocator, ctx.?) catch oom();
                try self.addWeights(ctx.?, 0, self.meta.ctx, false, 0, path, exc);

                try self.loadSplits(path, splits.items, exc);
            },
            .file => |fp| {
                var ctx: ?*mod.impl.llama_c.ggml_context = null;
                self.owned = mod.impl.llama_c.gguf_init_from_file_ptr(fp, .{ .no_alloc = true, .ctx = &ctx }) orelse
                    return exc.throw(.runtime_error, "llama_model_loader: failed to load model from file pointer", .{});
                self.meta.ctx = self.owned.?;

                // mmap places tensors at their file offsets, so an embedded GGUF must be aligned in the file too.
                // From `llama_model_loader` (llama-model-loader.cpp:537 @1579b0254).
                const tensor_align = mod.impl.llama_c.ggml_backend_buft_get_alignment(mod.impl.llama_c.ggml_backend_cpu_buffer_type());
                if (self.use_mmap and mod.impl.llama_c.gguf_get_data_offset(self.meta.ctx) % tensor_align != 0) {
                    return exc.throw(.runtime_error, "llama_model_loader: GGUF data section at file offset {d} is not {d} byte aligned, cannot mmap", .{ mod.impl.llama_c.gguf_get_data_offset(self.meta.ctx), tensor_align });
                }

                try self.readArch(exc);

                self.files.append(std.heap.c_allocator, try mod.mmap.File.borrow(fp, exc)) catch oom();
                self.contexts.append(std.heap.c_allocator, ctx.?) catch oom();
                try self.addWeights(ctx.?, 0, self.meta.ctx, false, 0, "(file*)", exc);
            },
            .metadata => |m| {
                self.meta.ctx = m;
                try self.readArch(exc);
            },
        }

        std.sort.pdq(Weight, self.weights.items, {}, Weight.lessThan);
        for (self.weights.items, 0..) |*w, i| self.weight_index.put(std.heap.c_allocator, w.name(), i) catch oom();

        self.n_kv = @truncate(mod.impl.llama_c.gguf_get_n_kv(self.meta.ctx));
        self.n_tensors = @intCast(self.weights.items.len);
        self.fver = @fromBackingInt(@intCast(mod.impl.llama_c.gguf_get_version(self.meta.ctx)));

        const shown: []const u8 = if (fname.len == 0) "(file*)" else fname;
        mod.impl.logInfo("%s: loaded meta data with %d key-value pairs and %d tensors from %.*s (version %s)\n", .{
            "llama_model_loader", self.n_kv, self.n_tensors, @as(c_int, @intCast(shown.len)), shown.ptr, fileVersionName(self.fver).ptr,
        });

        try self.guessFtype(trace, exc);
        self.dumpMetadata();

        if (self.use_mmap and !mod.mmap.Mmap.supported) {
            mod.impl.logWarn("%s: mmap is not supported on this platform\n", .{"llama_model_loader"});
            self.use_mmap = false;
        }

        self.check_tensors = check_tensors;
        self.no_alloc = no_alloc;
        self.load_mtp = load_mtp;
        return self;
    }

    /// `get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false)`,
    /// then `llm_kv = LLM_KV(llm_arch_from_string(arch_name))`.
    fn readArch(self: *Loader, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        if (try self.meta.getKey([]const u8, .general_architecture, false, exc)) |name| {
            self.arch_name.clearRetainingCapacity();
            self.arch_name.appendSlice(std.heap.c_allocator, name) catch oom();
        }
        self.meta.arch = mod.arch.archFromString(self.arch_name.items);
    }

    /// `ggml_get_first_tensor` over `ctx`, each tensor checked for a duplicate
    /// name and given a weight in the last file. A duplicate is allowed only
    /// where `allow_override` is set and the earlier weight is in one of the
    /// first `n_backbone_files` files: it is then replaced.
    fn addWeights(self: *Loader, ctx: *mod.impl.llama_c.ggml_context, idx: u16, gguf_ctx: *const mod.impl.llama_c.gguf_context, allow_override: bool, n_backbone_files: usize, fname_split: [:0]const u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        var cur = mod.impl.llama_c.ggml_get_first_tensor(ctx);
        while (cur) |t| : (cur = mod.impl.llama_c.ggml_get_next_tensor(ctx, t)) {
            const name = mod.gguf_meta.cString(mod.impl.llama_c.ggml_get_name(t));
            for (self.weights.items, 0..) |*w, i| {
                if (!std.mem.eql(u8, w.name(), name)) continue;
                // only override tensors of the model, not of another extra shard
                if (!allow_override or w.idx >= n_backbone_files)
                    return exc.throw(.runtime_error, "invalid model: tensor '{s}' is duplicated", .{name});
                mod.impl.logInfo("%s: tensor '%s' overridden by %s\n", .{ "llama_model_loader", mod.impl.llama_c.ggml_get_name(t), fname_split.ptr });
                self.n_elements -%= @bitCast(mod.impl.llama_c.ggml_nelements(w.tensor));
                self.n_bytes -%= mod.impl.llama_c.ggml_nbytes(w.tensor);
                _ = self.weights.orderedRemove(i);
                break;
            }
            self.n_elements +%= @bitCast(mod.impl.llama_c.ggml_nelements(t));
            self.n_bytes +%= mod.impl.llama_c.ggml_nbytes(t);
            const w = try Weight.init(&self.files.items[self.files.items.len - 1], idx, gguf_ctx, t, exc);
            self.weights.append(std.heap.c_allocator, w) catch oom();
        }
    }

    /// The split half of the constructor of `llama_model_loader`
    /// (llama-model-loader.cpp:537 @1579b0254): the numbered splits, each
    /// checked for its index, then any extra files given past them -- an
    /// external per-layer embedding table among them, which may replace the
    /// model's own and may stand in for a numbered split that is missing or
    /// holds only that table.
    ///
    /// Parameters:
    /// - `fname`: the main file, already loaded.
    /// - `splits`: the paths the caller gave, possibly empty; borrowed.
    /// - `exc`: receives what is thrown.
    ///
    /// Return: nothing, or `error.Thrown`.
    fn loadSplits(self: *Loader, fname: [:0]const u8, splits: []const [:0]const u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        // `paths`, every entry owned here.
        var paths: std.ArrayList([:0]const u8) = .empty;
        defer {
            for (paths.items) |p| std.heap.c_allocator.free(p);
            paths.deinit(std.heap.c_allocator);
        }
        for (splits) |s| paths.append(std.heap.c_allocator, std.heap.c_allocator.dupeSentinel(u8, s, 0) catch oom()) catch oom();

        var n_backbone: usize = 1;
        const kv_split_no = mod.arch.kvName(self.meta.arch, .split_no, null);
        const n_split = (try self.meta.getKey(u16, .split_count, false, exc)) orelse 0;

        if (n_split > 1) {
            const idx0 = (try self.meta.getKeyNamed(u16, kv_split_no.slice(), true, exc)).?;
            if (idx0 != 0) {
                return exc.throw(.runtime_error, "illegal split file idx: {d} (file: {s}), model must be loaded with the first split", .{ idx0, fname });
            }

            const prefix = std.heap.c_allocator.alloc(u8, fname.len + 1) catch oom();
            defer std.heap.c_allocator.free(prefix);
            @memset(prefix, 0);
            if (paths.items.len == 0 or mod.api.llama.llama_split_prefix(prefix.ptr, prefix.len, fname.ptr, idx0, n_split) != 0) {
                var backbone: std.ArrayList([:0]const u8) = .empty;
                defer backbone.deinit(std.heap.c_allocator);
                errdefer for (backbone.items) |p| std.heap.c_allocator.free(p);
                try listSplits(fname, idx0, n_split, &backbone, exc);
                var extras: std.ArrayList([:0]const u8) = .empty;
                defer extras.deinit(std.heap.c_allocator);
                for (paths.items) |path| {
                    const found = for (backbone.items) |*b| {
                        if (std.mem.eql(u8, fileName(b.*), fileName(path))) break b;
                    } else null;
                    if (found) |b| {
                        std.heap.c_allocator.free(b.*);
                        b.* = path; // given path wins, splits can be in different dirs
                    } else {
                        extras.append(std.heap.c_allocator, path) catch oom();
                    }
                }
                paths.clearRetainingCapacity();
                paths.appendSlice(std.heap.c_allocator, backbone.items) catch oom();
                paths.appendSlice(std.heap.c_allocator, extras.items) catch oom();
                backbone.clearRetainingCapacity();
            } else if (paths.items.len != n_split) {
                return exc.throw(.runtime_error, "invalid split count, given: {d} splits, but expected {d}", .{ paths.items.len, n_split });
            }
            n_backbone = n_split;
        } else if (paths.items.len == 0) {
            paths.append(std.heap.c_allocator, std.heap.c_allocator.dupeSentinel(u8, fname, 0) catch oom()) catch oom();
        }

        if (paths.items.len > std.math.maxInt(u16)) {
            return exc.throw(.runtime_error, "too many model files", .{});
        }
        const has_extras = paths.items.len > n_backbone;

        var zkey_no: [mod.arch.max_name + 1]u8 = undefined;
        @memcpy(zkey_no[0..kv_split_no.len], kv_split_no.slice());
        zkey_no[kv_split_no.len] = 0;
        const kv_split_count = mod.arch.kvName(self.meta.arch, .split_count, null);
        var zkey_count: [mod.arch.max_name + 1]u8 = undefined;
        @memcpy(zkey_count[0..kv_split_count.len], kv_split_count.slice());
        zkey_count[kv_split_count.len] = 0;
        const kv_split_tensors = mod.arch.kvName(self.meta.arch, .split_tensors_count, null);
        var zkey_tensors: [mod.arch.max_name + 1]u8 = undefined;
        @memcpy(zkey_tensors[0..kv_split_tensors.len], kv_split_tensors.slice());
        zkey_tensors[kv_split_tensors.len] = 0;

        // special case for PLE-only GGUFs: no need to follow the exact split
        // numbering (allow flexibility)
        var skip_shard_order_validation = false;
        for (paths.items[n_backbone..]) |path| {
            const probe = mod.impl.llama_c.gguf_init_from_file(path.ptr, .{ .no_alloc = true, .ctx = null });
            defer if (probe) |p| mod.impl.llama_c.gguf_free(p);
            skip_shard_order_validation = skip_shard_order_validation or (probe != null and isPleOnly(probe.?));
        }

        var n_skipped: usize = 0;
        var n_backbone_files: usize = 1;
        var n_backbone_tensors: c_int = @intCast(mod.impl.llama_c.gguf_get_n_tensors(self.meta.ctx));
        var idx: usize = 1;
        while (idx < paths.items.len) : (idx += 1) {
            const fname_split = paths.items[idx];
            if (skip_shard_order_validation and idx < n_backbone) {
                const f = mod.impl.llama_c.ggml_fopen(fname_split.ptr, "rb");
                if (f == null) {
                    mod.impl.logInfo("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", .{ "llama_model_loader", fname_split.ptr });
                    n_skipped += 1;
                    continue;
                }
                _ = stdlib.libc.fclose(f);
            }
            var ctx: ?*mod.impl.llama_c.ggml_context = null;
            const split_gguf = mod.impl.llama_c.gguf_init_from_file(fname_split.ptr, .{ .no_alloc = true, .ctx = &ctx }) orelse
                return exc.throw(.runtime_error, "llama_model_loader: failed to load GGUF split from {s}", .{fname_split});
            defer mod.impl.llama_c.gguf_free(split_gguf);
            // `ctx_ptr`: freed here unless `contexts` takes it.
            var ctx_owned: ?*mod.impl.llama_c.ggml_context = ctx;
            defer if (ctx_owned) |x| mod.impl.llama_c.ggml_free(x);

            var allow_override_tensor = false;
            if (idx < n_backbone) {
                const kid = mod.impl.llama_c.gguf_find_key(split_gguf, &zkey_no);
                if (kid < 0) return exc.throw(.runtime_error, "missing key {s} in GGUF split {s}", .{ kv_split_no.slice(), fname_split });
                if (mod.impl.llama_c.gguf_get_kv_type(split_gguf, kid) != mod.impl.llama_c.GGUF_TYPE_UINT16) {
                    return exc.throw(.runtime_error, "invalid type for {s} in GGUF split {s}", .{ kv_split_no.slice(), fname_split });
                }
                const idx_gguf = mod.impl.llama_c.gguf_get_val_u16(split_gguf, kid);
                if (idx_gguf != idx) {
                    return exc.throw(.runtime_error, "invalid split file idx: {d} (file: {s}), expected {d}", .{ idx_gguf, fname_split, idx });
                }
                if (skip_shard_order_validation and isPleOnly(split_gguf)) {
                    mod.impl.logInfo("%s: skipping GGUF split %s, per-layer embedding table given separately\n", .{ "llama_model_loader", fname_split.ptr });
                    n_skipped += 1;
                    continue;
                }
                n_backbone_tensors += @intCast(mod.impl.llama_c.gguf_get_n_tensors(split_gguf));
            } else {
                // an external PLE table replaces the one in the model, if any
                allow_override_tensor = isPleOnly(split_gguf);
                const numbered = mod.impl.llama_c.gguf_find_key(split_gguf, &zkey_no) >= 0 or
                    mod.impl.llama_c.gguf_find_key(split_gguf, &zkey_count) >= 0 or
                    mod.impl.llama_c.gguf_find_key(split_gguf, &zkey_tensors) >= 0;
                const note: [*:0]const u8 = if (numbered) " (declared split numbering ignored)" else "";
                mod.impl.logInfo("%s: appended extra GGUF shard %s%s\n", .{ "llama_model_loader", fname_split.ptr, note });
            }

            self.files.append(std.heap.c_allocator, try mod.mmap.File.open(fname_split, "rb", self.use_direct_io, exc)) catch oom();
            self.contexts.append(std.heap.c_allocator, ctx.?) catch oom();
            ctx_owned = null;
            if (idx < n_backbone) n_backbone_files = self.files.items.len;

            // skipped splits are not in files, so idx != file index
            const file_idx: u16 = @intCast(self.files.items.len - 1);
            try self.addWeights(ctx.?, file_idx, split_gguf, allow_override_tensor, n_backbone_files, fname_split, exc);
        }

        if (n_skipped > 0) {
            // the external table can only replace one tensor of the numbered set
            const declared_tensors = (try self.meta.getKey(c_int, .split_tensors_count, true, exc)).?;
            if (n_skipped != 1 or n_backbone_tensors + 1 != declared_tensors) {
                return exc.throw(.runtime_error, "incomplete model: {d} split(s) skipped, {d} of {d} tensors found in the split files", .{ n_skipped, n_backbone_tensors, declared_tensors });
            }
        }
        if (n_split > 1 or has_extras) {
            const required = n_split > 1 and !has_extras;
            const declared_tensors = (try self.meta.getKey(c_int, .split_tensors_count, required, exc)) orelse
                @as(c_int, @intCast(mod.impl.llama_c.gguf_get_n_tensors(self.meta.ctx)));
            if (declared_tensors != @as(c_int, @intCast(self.weights.items.len))) {
                if (required) {
                    return exc.throw(.runtime_error, "corrupted model: {d} tensors expected but {d} found", .{ declared_tensors, self.weights.items.len });
                }
                mod.impl.logInfo("%s: using %zu registered tensors instead of %d declared tensors\n", .{ "llama_model_loader", self.weights.items.len, declared_tensors });
            }
        }
        if (self.files.items.len > 1) {
            mod.impl.logInfo("%s: additional %zu GGUFs metadata loaded.\n", .{ "llama_model_loader", self.files.items.len - 1 });
        }
    }

    /// `is_ple_only` in the constructor of `llama_model_loader`
    /// (llama-model-loader.cpp:537 @1579b0254): a GGUF holding nothing but
    /// `per_layer_token_embd.weight`.
    fn isPleOnly(ctx: *const mod.impl.llama_c.gguf_context) bool {
        return mod.impl.llama_c.gguf_get_n_tensors(ctx) == 1 and std.mem.eql(u8, mod.gguf_meta.cString(mod.impl.llama_c.gguf_get_tensor_name(ctx, 0)), "per_layer_token_embd.weight");
    }

    /// `file_name` in the constructor of `llama_model_loader`
    /// (llama-model-loader.cpp:537 @1579b0254): what follows the last `/` or
    /// `\`.
    fn fileName(path: []const u8) []const u8 {
        const at = std.mem.findLastAny(u8, path, "/\\") orelse return path;
        return path[at + 1 ..];
    }

    /// The file-type guess and its override, from the constructor of
    /// `llama_model_loader` (llama-model-loader.cpp:537 @1579b0254).
    fn guessFtype(self: *Loader, trace: c_int, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        var n_type: [mod.impl.llama_c.GGML_TYPE_COUNT]u32 = @splat(0);
        var n_type_max: u32 = 0;
        var type_max: mod.impl.llama_c.enum_ggml_type = mod.impl.llama_c.GGML_TYPE_F32;

        for (self.weights.items) |*w| {
            const ty = w.tensor.type;
            n_type[@intCast(ty)] += 1;
            if (n_type_max < n_type[@intCast(ty)]) {
                n_type_max = n_type[@intCast(ty)];
                type_max = ty;
            }
            if (trace > 0) {
                const sid: c_int = w.idx;
                var shape: [256]u8 = undefined;
                mod.impl.logInfo("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", .{
                    "llama_model_loader",                sid,                                                                                                     mod.impl.llama_c.ggml_get_name(w.tensor), mod.impl.llama_c.ggml_type_name(ty),
                    formatTensorShape(w.tensor, &shape), @as(f64, @floatCast(@as(f32, @floatFromInt(mod.impl.llama_c.ggml_nbytes(w.tensor))) / 1024.0 / 1024.0)),
                });
            }
        }

        self.ftype = switch (type_max) {
            mod.impl.llama_c.GGML_TYPE_F32 => mod.impl.llama_c.LLAMA_FTYPE_ALL_F32,
            mod.impl.llama_c.GGML_TYPE_F16 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_F16,
            mod.impl.llama_c.GGML_TYPE_BF16 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_BF16,
            mod.impl.llama_c.GGML_TYPE_Q4_0 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_0,
            mod.impl.llama_c.GGML_TYPE_Q4_1 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_1,
            mod.impl.llama_c.GGML_TYPE_Q5_0 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_0,
            mod.impl.llama_c.GGML_TYPE_Q5_1 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_1,
            mod.impl.llama_c.GGML_TYPE_Q8_0 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q8_0,
            mod.impl.llama_c.GGML_TYPE_Q2_K => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K,
            mod.impl.llama_c.GGML_TYPE_Q3_K => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M,
            mod.impl.llama_c.GGML_TYPE_Q4_K => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M,
            mod.impl.llama_c.GGML_TYPE_Q5_K => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_M,
            mod.impl.llama_c.GGML_TYPE_Q6_K => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q6_K,
            mod.impl.llama_c.GGML_TYPE_TQ1_0 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ1_0,
            mod.impl.llama_c.GGML_TYPE_TQ2_0 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ2_0,
            mod.impl.llama_c.GGML_TYPE_IQ2_XXS => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XXS,
            mod.impl.llama_c.GGML_TYPE_IQ2_XS => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XS,
            mod.impl.llama_c.GGML_TYPE_IQ2_S => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S,
            mod.impl.llama_c.GGML_TYPE_IQ3_XXS => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS,
            mod.impl.llama_c.GGML_TYPE_IQ1_S => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_S,
            mod.impl.llama_c.GGML_TYPE_IQ1_M => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_M,
            mod.impl.llama_c.GGML_TYPE_IQ4_NL => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_NL,
            mod.impl.llama_c.GGML_TYPE_IQ4_XS => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_XS,
            mod.impl.llama_c.GGML_TYPE_IQ3_S => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_S,
            mod.impl.llama_c.GGML_TYPE_NVFP4 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_NVFP4,
            mod.impl.llama_c.GGML_TYPE_Q1_0 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q1_0,
            mod.impl.llama_c.GGML_TYPE_Q2_0 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_0,
            mod.impl.llama_c.GGML_TYPE_F8_E4M3 => mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_F8_E4M3,
            else => blk: {
                mod.impl.logWarn("%s: unknown type %s\n", .{ "llama_model_loader", mod.impl.llama_c.ggml_type_name(type_max) });
                break :blk mod.impl.llama_c.LLAMA_FTYPE_ALL_F32;
            },
        };

        // This is a way to mark that the file type was guessed.
        self.ftype |= mod.impl.llama_c.LLAMA_FTYPE_GUESSED;

        if (try self.meta.getKey(u32, .general_file_type, false, exc)) |v| self.ftype = v;

        self.n_type_counts = n_type;
    }

    /// The metadata dump and the type counts, from the constructor of
    /// `llama_model_loader` (llama-model-loader.cpp:537 @1579b0254).
    fn dumpMetadata(self: *Loader) void {
        const ctx = self.meta.ctx;
        mod.impl.logInfo("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", .{"llama_model_loader"});

        var i: c_int = 0;
        while (i < self.n_kv) : (i += 1) {
            const name = mod.impl.llama_c.gguf_get_key(ctx, i);
            const ty = mod.impl.llama_c.gguf_get_kv_type(ctx, i);
            var type_name: [128]u8 = undefined;
            const tn: [*:0]const u8 = if (ty == mod.impl.llama_c.GGUF_TYPE_ARRAY) blk: {
                _ = stdlib.libc.snprintf(&type_name, type_name.len, "%s[%s,%zu]", mod.impl.llama_c.gguf_type_name(ty), mod.impl.llama_c.gguf_type_name(mod.impl.llama_c.gguf_get_arr_type(ctx, i)), mod.impl.llama_c.gguf_get_arr_n(ctx, i));
                break :blk @ptrCast(&type_name);
            } else mod.impl.llama_c.gguf_type_name(ty);

            var value: std.ArrayList(u8) = .empty;
            defer value.deinit(std.heap.c_allocator);
            const max_value_len = 40;
            kvToStr(ctx, i, max_value_len, &value);
            if (value.items.len > max_value_len) {
                value.shrinkRetainingCapacity(max_value_len - 3);
                value.appendSlice(std.heap.c_allocator, "...") catch oom();
            }
            mod.impl.replaceAll(&value, "\n", "\\n");

            mod.impl.logInfo("%s: - kv %3d: %42s %-16s = %.*s\n", .{
                "llama_model_loader", i, name, tn, @as(c_int, @intCast(value.items.len)), value.items.ptr,
            });
        }

        // `std::map<ggml_type, uint32_t>`: in type order, the zeros skipped.
        for (self.n_type_counts, 0..) |n, ty| {
            if (n == 0) continue;
            mod.impl.logInfo("%s: - type %4s: %4d tensors\n", .{ "llama_model_loader", mod.impl.llama_c.ggml_type_name(@intCast(ty)), @as(c_int, @bitCast(n)) });
        }
    }

    /// Return: nothing.
    pub fn deinit(self: *Loader) void {
        for (self.mappings.items) |*m| m.deinit();
        self.mappings.deinit(std.heap.c_allocator);
        self.mmaps_used.deinit(std.heap.c_allocator);
        self.lazy.deinit();
        for (self.ctx_map.items) |e| if (e.ctx) |ctx| mod.impl.llama_c.ggml_free(ctx);
        self.ctx_map.deinit(std.heap.c_allocator);
        self.first_tensor_moved_name.deinit(std.heap.c_allocator);
        {
            var it = self.matmul_weight_bufts.keyIterator();
            while (it.next()) |k| std.heap.c_allocator.free(k.*);
            self.matmul_weight_bufts.deinit(std.heap.c_allocator);
        }
        self.weight_index.deinit(std.heap.c_allocator);
        for (self.files.items) |*f| f.close();
        self.files.deinit(std.heap.c_allocator);
        for (self.contexts.items) |ctx| mod.impl.llama_c.ggml_free(ctx);
        self.contexts.deinit(std.heap.c_allocator);
        self.weights.deinit(std.heap.c_allocator);
        if (self.owned) |m| mod.impl.llama_c.gguf_free(m);
        self.meta.deinit();
        self.arch_name.deinit(std.heap.c_allocator);
    }

    /// Ports `llama_model_loader`'s `get_arch_name` (llama-model-loader.cpp:927
    /// @1579b0254).
    pub fn getArchName(self: *const Loader) []const u8 {
        return self.arch_name.items;
    }

    /// Ports `llama_model_loader`'s `get_arch` (llama-model-loader.cpp:931
    /// @1579b0254).
    pub fn getArch(self: *const Loader) mod.arch_table.Arch {
        return self.meta.arch;
    }

    /// Ports `llama_model_loader`'s `ftype_name` (llama-model-loader.cpp:2065
    /// @1579b0254).
    pub fn ftypeNameOf(self: *const Loader) [:0]const u8 {
        return ftypeName(self.ftype);
    }

    /// Ports `llama_model_loader`'s `print_info` (llama-model-loader.cpp:2069
    /// @1579b0254).
    pub fn printInfo(self: *const Loader) void {
        mod.impl.logInfo("%s: file format = %s\n", .{ "print_info", fileVersionName(self.fver).ptr });
        mod.impl.logInfo("%s: file type   = %s\n", .{ "print_info", ftypeName(self.ftype).ptr });
        const bytes: f64 = @floatFromInt(self.n_bytes);
        const bpw = bytes * 8.0 / @as(f64, @floatFromInt(self.n_elements));
        if (self.n_bytes < GiB) {
            mod.impl.logInfo("%s: file size   = %.2f MiB (%.2f BPW) \n", .{ "print_info", bytes / 1024.0 / 1024.0, bpw });
        } else {
            mod.impl.logInfo("%s: file size   = %.2f GiB (%.2f BPW) \n", .{ "print_info", bytes / 1024.0 / 1024.0 / 1024.0, bpw });
        }
    }

    // -------------------------------------------------------------------------
    // The tensor half

    /// Ports `llama_model_loader`'s `get_weight` (llama-model-loader.cpp:935
    /// @1579b0254).
    ///
    /// Return: the weight, borrowed from the loader, or null.
    pub fn getWeight(self: *const Loader, name: []const u8) ?*Weight {
        const i = self.weight_index.get(name) orelse return null;
        return &self.weights.items[i];
    }

    /// Ports `llama_model_loader`'s `require_weight` (llama-model-loader.cpp:944
    /// @1579b0254).
    pub fn requireWeight(self: *const Loader, name: []const u8, exc: *mod.impl.Exception) mod.impl.Thrown!*Weight {
        return self.getWeight(name) orelse exc.throw(.runtime_error, "require_weight: tensor '{s}' not found", .{name});
    }

    /// Ports `llama_model_loader`'s `get_tensor_meta` (llama-model-loader.cpp:952
    /// @1579b0254).
    pub fn getTensorMeta(self: *const Loader, name: []const u8) ?*mod.impl.llama_c.ggml_tensor {
        const w = self.getWeight(name) orelse return null;
        return w.tensor;
    }

    /// Ports `llama_model_loader`'s `check_tensor_dims` (llama-model-loader.cpp:968
    /// @1579b0254).
    ///
    /// Return: the tensor's metadata; null when it is absent and not
    /// required; `error.Thrown` when it is absent and required, or its
    /// shape is not `ne`.
    pub fn checkTensorDims(self: *const Loader, name: []const u8, ne: []const i64, required: bool, allow_reshape: bool, exc: *mod.impl.Exception) mod.impl.Thrown!?*mod.impl.llama_c.ggml_tensor {
        const cur = self.getTensorMeta(name) orelse {
            if (!required) return null;
            return exc.throw(.runtime_error, "check_tensor_dims: tensor '{s}' not found", .{name});
        };

        var is_ok = true;
        if (allow_reshape) {
            const ncur = mod.impl.llama_c.ggml_nelements(cur);
            var nexp: i64 = 1;
            for (ne) |n| nexp *%= n;
            if (ncur != nexp) is_ok = false;
        } else {
            for (0..mod.impl.llama_c.GGML_MAX_DIMS) |i| {
                if ((i < ne.len and ne[i] != cur.ne[i]) or (i >= ne.len and cur.ne[i] != 1)) {
                    is_ok = false;
                    break;
                }
            }
        }

        if (!is_ok) {
            var want: [256]u8 = undefined;
            var got: [256]u8 = undefined;
            return exc.throw(.runtime_error, "check_tensor_dims: tensor '{s}' has wrong shape; expected {s}, got {s}", .{
                name, formatShape(ne, &want), std.mem.span(formatTensorShape(cur, &got)),
            });
        }
        return cur;
    }

    /// Ports `llama_model_loader`'s `create_tensor` (llama-model-loader.cpp:1213
    /// @1579b0254): the tensor's metadata in the context of the buffer type
    /// it will live in, with that buffer type chosen here. A tensor flagged
    /// `tensor_read_lazy` that `lazy` takes goes in the CPU buffer type, in
    /// a context of its own.
    ///
    /// Parameters:
    /// - `hparams`: the model's hyperparameters, for the op probes.
    /// - `buft_list_cpu`, `buft_list_input`, `buft_list_output`,
    ///   `buft_list_layer`: where each kind of tensor may live; the last is
    ///   null for a tensor with no block.
    /// - `tn`: the tensor's name.
    /// - `ne`: the expected shape.
    /// - `flags`: `tensor_not_required` and the rest.
    /// - `exc`: receives what is thrown.
    ///
    /// Return: the tensor, owned by its context; null when it is optional
    /// and absent, or skipped; `error.Thrown` where the C++ throws.
    pub fn createTensor(
        self: *Loader,
        hparams: *const mod.hparams.Hparams,
        buft_list_cpu: *const BuftList,
        buft_list_input: *const BuftList,
        buft_list_output: *const BuftList,
        buft_list_layer: ?*const BuftList,
        tn: Tn,
        ne: []const i64,
        flags: u32,
        exc: *mod.impl.Exception,
    ) mod.impl.Thrown!?*mod.impl.llama_c.ggml_tensor {
        const name = tn.str();
        if (self.files.items.len == 0) {
            if (flags & tensor_skip_if_virtual != 0) return null;
            var ty: mod.impl.llama_c.enum_ggml_type = mod.impl.llama_c.GGML_TYPE_F32;
            var zname: [mod.arch.max_name + 1]u8 = undefined;
            const nm = zeroTerminate(&zname, name.slice());
            const tid = mod.impl.llama_c.gguf_find_tensor(self.meta.ctx, nm);
            if (tid != -1) ty = mod.impl.llama_c.gguf_get_tensor_type(self.meta.ctx, tid);

            // For tensors that are not required some of the dimensions can be invalid.
            if (flags & tensor_not_required != 0) {
                for (ne) |n| if (n <= 0) return null;
            }

            var t_meta: mod.impl.llama_c.ggml_tensor = std.mem.zeroes(mod.impl.llama_c.ggml_tensor);
            t_meta.type = ty;
            for (0..mod.impl.llama_c.GGML_MAX_DIMS) |dim| {
                t_meta.ne[dim] = if (dim < ne.len) ne[dim] else 1;
                mod.impl.assert(t_meta.ne[dim] >= 1, "llama-model-loader.cpp", 1474, "t_meta.ne[dim] >= 1");
                if (dim == 0) {
                    t_meta.nb[dim] = mod.impl.llama_c.ggml_type_size(ty);
                } else if (dim == 1) {
                    t_meta.nb[dim] = mod.impl.llama_c.ggml_row_size(ty, t_meta.ne[dim - 1]);
                } else {
                    t_meta.nb[dim] = t_meta.nb[dim - 1] *% @as(usize, @bitCast(t_meta.ne[dim - 1]));
                }
                mod.impl.assert(t_meta.nb[dim] >= 1, "llama-model-loader.cpp", 1482, "t_meta.nb[dim] >= 1");
            }
            _ = mod.impl.llama_c.ggml_set_name(&t_meta, nm);

            // `is_lazy` is never set on this path.
            const buft = try self.buftForTensor(hparams, buft_list_cpu, buft_list_input, buft_list_output, buft_list_layer, tn, &t_meta, flags, false, exc);
            mod.impl.assert(buft != null, "llama-model-loader.cpp", 1487, "buft != nullptr");
            const ctx = try self.ctxForBuft(hparams, buft, false, exc);
            const ret = mod.impl.llama_c.ggml_dup_tensor(ctx, &t_meta);
            _ = mod.impl.llama_c.ggml_set_name(ret, nm);
            return ret;
        }

        mod.impl.logDebug("%s: loading tensor %.*s\n", .{ "create_tensor", @as(c_int, @intCast(name.len)), &name.buf });
        const cur = (try self.checkTensorDims(name.slice(), ne, flags & tensor_not_required == 0, flags & tensor_allow_reshape != 0, exc)) orelse return null;

        var is_lazy = false;
        if (flags & tensor_read_lazy != 0) {
            // The decision must not depend on the load mode, or the
            // memory-fit pass (no_alloc, no mmap) would decide differently.
            const w: ?*const Weight = if (self.no_alloc) null else try self.requireWeight(name.slice(), exc);
            is_lazy = self.lazy.add(name.slice(), cur, w);
        }

        var t_meta: mod.impl.llama_c.ggml_tensor = cur.*;
        if (flags & tensor_allow_reshape != 0) {
            for (0..mod.impl.llama_c.GGML_MAX_DIMS) |dim| {
                t_meta.ne[dim] = if (dim < ne.len) ne[dim] else 1;
                if (dim == 0) {
                    t_meta.nb[dim] = mod.impl.llama_c.ggml_type_size(t_meta.type);
                } else if (dim == 1) {
                    t_meta.nb[dim] = mod.impl.llama_c.ggml_row_size(t_meta.type, t_meta.ne[dim - 1]);
                } else {
                    t_meta.nb[dim] = @as(usize, @bitCast(t_meta.ne[dim - 1])) *% t_meta.nb[dim - 1];
                }
            }
        }

        mod.impl.assert(mod.impl.llama_c.ggml_nbytes(&t_meta) == mod.impl.llama_c.ggml_nbytes(cur), "llama-model-loader.cpp", 1519, "ggml_nbytes(&t_meta) == ggml_nbytes(cur)");

        const buft = (try self.buftForTensor(hparams, buft_list_cpu, buft_list_input, buft_list_output, buft_list_layer, tn, &t_meta, flags, is_lazy, exc)) orelse return null;
        const ctx = try self.ctxForBuft(hparams, buft, is_lazy, exc);

        // If duplicated, check if the original tensor was allocated in the
        // same buffer type context and avoid creating a new one.
        var zname: [mod.arch.max_name + 1]u8 = undefined;
        const nm = zeroTerminate(&zname, name.slice());
        if (flags & tensor_duplicated != 0) {
            if (mod.impl.llama_c.ggml_get_tensor(ctx, nm)) |t| return t;
        }

        const duplicated = flags & tensor_duplicated != 0;
        const tensor = mod.impl.llama_c.ggml_dup_tensor(ctx, &t_meta);
        _ = mod.impl.llama_c.ggml_set_name(tensor, mod.impl.llama_c.ggml_get_name(&t_meta));

        if (duplicated) {
            self.size_data +%= mod.impl.llama_c.ggml_nbytes(&t_meta);
        } else {
            self.n_created += 1;
        }
        return tensor;
    }

    /// `ctx_for_buft`, the first lambda of `create_tensor`
    /// (llama-model-loader.cpp:1213 @1579b0254): one context per buffer
    /// type and laziness, created on first use.
    fn ctxForBuft(self: *Loader, hparams: *const mod.hparams.Hparams, buft: mod.impl.llama_c.ggml_backend_buffer_type_t, is_lazy: bool, exc: *mod.impl.Exception) mod.impl.Thrown!*mod.impl.llama_c.ggml_context {
        const key: CtxKey = .{ .buft = buft, .lazy = is_lazy };
        var pos: usize = 0;
        while (pos < self.ctx_map.items.len) : (pos += 1) {
            const order = CtxKey.order(self.ctx_map.items[pos].key, key);
            if (order == .eq) return self.ctx_map.items[pos].ctx.?;
            if (order == .gt) break;
        }

        var max_n_tensors: c_int = self.n_tensors;
        max_n_tensors += 1; // duplicated output tensor
        max_n_tensors +%= @as(c_int, @bitCast(hparams.nLayer() *% 2)); // duplicated rope freq tensors
        if (self.files.items.len == 0) {
            max_n_tensors +%= @as(c_int, @bitCast(hparams.nLayer() *% 256));
        }
        const ctx_size = mod.impl.llama_c.ggml_tensor_overhead() *% @as(usize, @intCast(max_n_tensors));
        const ctx = mod.impl.llama_c.ggml_init(.{ .mem_size = ctx_size, .mem_buffer = null, .no_alloc = true }) orelse
            return exc.throw(.runtime_error, "failed to create ggml context", .{});
        self.ctx_map.insert(std.heap.c_allocator, pos, .{ .key = key, .ctx = ctx }) catch oom();
        return ctx;
    }

    /// `buft_for_tensor`, the second lambda of `create_tensor`
    /// (llama-model-loader.cpp:1213 @1579b0254): which buffer type a
    /// tensor goes in; a lazy one, past the checks, goes in the CPU's.
    fn buftForTensor(
        self: *Loader,
        hparams: *const mod.hparams.Hparams,
        buft_list_cpu: *const BuftList,
        buft_list_input: *const BuftList,
        buft_list_output: *const BuftList,
        buft_list_layer: ?*const BuftList,
        tn: Tn,
        t_meta_: ?*mod.impl.llama_c.ggml_tensor,
        flags: u32,
        is_lazy: bool,
        exc: *mod.impl.Exception,
    ) mod.impl.Thrown!mod.impl.llama_c.ggml_backend_buffer_type_t {
        const name = tn.str();
        const t_meta = t_meta_ orelse {
            if (flags & tensor_not_required != 0) return null;
            return exc.throw(.runtime_error, "missing tensor '{s}'", .{name.slice()});
        };

        // Some models use the token embedding tensor as the output; loaded
        // as the output, it is a duplicate.
        var tn_tensor = tn.tensor;
        if (tn.tensor == .token_embd and flags & tensor_duplicated != 0) tn_tensor = .output;

        var inner: mod.impl.Exception = .{};
        const info = mod.arch.tensorInfoFor(tn_tensor, &inner) catch
            return exc.throw(.runtime_error, "missing tensor info mapping for {s}", .{name.slice()});

        // Skip unused tensors.
        if (info.op == mod.impl.llama_c.GGML_OP_NONE or flags & tensor_skip != 0) {
            const nbytes = mod.impl.llama_c.ggml_nbytes(t_meta);
            mod.impl.logWarn("model has unused tensor %.*s (size = %zu bytes) -- ignoring\n", .{ @as(c_int, @intCast(name.len)), &name.buf, nbytes });
            self.size_data -%= nbytes;
            self.n_created += 1;
            return null;
        }

        const is_matmul = info.op == mod.impl.llama_c.GGML_OP_MUL_MAT or info.op == mod.impl.llama_c.GGML_OP_MUL_MAT_ID;
        const is_matmul_weight = is_matmul and tn.suffix != null and std.mem.eql(u8, tn.suffix.?, "weight") and flags & tensor_no_scale == 0;
        const is_matmul_scale = is_matmul and tn.suffix != null and
            (std.mem.eql(u8, tn.suffix.?, "scale") or std.mem.eql(u8, tn.suffix.?, "input_scale"));

        if (flags & tensor_no_scale != 0 and mod.impl.llama_c.ggml_needs_scale(t_meta.type)) {
            return exc.throw(.runtime_error, "tensor '{s}' takes no weight scale, so type {s} is not supported; re-convert the model", .{
                name.slice(), std.mem.span(mod.impl.llama_c.ggml_type_name(t_meta.type)),
            });
        }

        // The scale is a source of the matmul, so it goes where the weight is.
        if (is_matmul_scale) {
            const wname = mod.arch.tensorName(tn.tensor, "weight", tn.bid, tn.xid);
            if (self.matmul_weight_bufts.get(wname.slice())) |wbuft| {
                const dev = mod.impl.llama_c.ggml_backend_buft_get_device(wbuft);
                // CPU extra buffers (repack, AMX, KleidiAI) only hold the
                // layouts of their weights.
                if (dev != null and mod.impl.llama_c.ggml_backend_dev_type(dev) == mod.impl.llama_c.GGML_BACKEND_DEVICE_TYPE_CPU and !mod.impl.llama_c.ggml_backend_buft_is_host(wbuft)) {
                    return mod.impl.llama_c.ggml_backend_dev_buffer_type(dev);
                }
                return wbuft;
            }
        }

        // Tensors with a "bias" suffix are always used with ADD or ADD_ID;
        // embedded-adapter ".lora_a"/".lora_b" tensors with MUL_MAT_ID.
        var op: mod.impl.llama_c.enum_ggml_op = undefined;
        if (tn.suffix != null and std.mem.eql(u8, tn.suffix.?, "bias")) {
            op = if (info.op == mod.impl.llama_c.GGML_OP_MUL_MAT_ID) mod.impl.llama_c.GGML_OP_ADD_ID else mod.impl.llama_c.GGML_OP_ADD;
        } else if (is_matmul_scale) {
            // A scale without a weight.
            op = mod.impl.llama_c.GGML_OP_MUL;
        } else if (hparams.router_layer >= 0 and tn.suffix != null and
            (std.mem.eql(u8, tn.suffix.?, "lora_a") or std.mem.eql(u8, tn.suffix.?, "lora_b")))
        {
            op = mod.impl.llama_c.GGML_OP_MUL_MAT_ID;
        } else {
            op = info.op;
        }

        // Sanity checks.
        if (info.layer == .input or info.layer == .output) {
            if (tn.bid != -1) mod.impl.llama_c.ggml_abort("llama-model-loader.cpp", 1326, "input/output layer tensor %.*s used with a layer number", @as(c_int, @intCast(name.len)), &name.buf);
        } else {
            if (tn.bid == -1) mod.impl.llama_c.ggml_abort("llama-model-loader.cpp", 1330, "repeating layer tensor %.*s used without a layer number", @as(c_int, @intCast(name.len)), &name.buf);
        }

        var scale_meta: ?*const mod.impl.llama_c.ggml_tensor = null;
        var user_scale_meta: mod.impl.llama_c.ggml_tensor = std.mem.zeroes(mod.impl.llama_c.ggml_tensor);
        if (is_matmul_weight and (op == mod.impl.llama_c.GGML_OP_MUL_MAT or op == mod.impl.llama_c.GGML_OP_MUL_MAT_ID)) {
            const scale_name = mod.arch.tensorName(tn.tensor, "scale", tn.bid, tn.xid);
            scale_meta = self.getTensorMeta(scale_name.slice());
            if (scale_meta == null and self.files.items.len == 0) {
                var zs: [mod.arch.max_name + 1]u8 = undefined;
                const tid = mod.impl.llama_c.gguf_find_tensor(self.meta.ctx, zeroTerminate(&zs, scale_name.slice()));
                if (tid != -1) {
                    user_scale_meta.type = mod.impl.llama_c.gguf_get_tensor_type(self.meta.ctx, tid);
                    @memcpy(&user_scale_meta.ne, mod.impl.llama_c.gguf_get_tensor_ne(self.meta.ctx, tid)[0..mod.impl.llama_c.GGML_MAX_DIMS]);
                    scale_meta = &user_scale_meta;
                }
            }
            if (scale_meta == null and mod.impl.llama_c.ggml_needs_scale(t_meta.type)) {
                return exc.throw(.runtime_error, "tensor '{s}' of type {s} requires a weight scale, but '{s}' is missing; re-convert the model", .{
                    name.slice(), std.mem.span(mod.impl.llama_c.ggml_type_name(t_meta.type)), scale_name.slice(),
                });
            }
            if (scale_meta) |sm| {
                if (op == mod.impl.llama_c.GGML_OP_MUL_MAT and !mod.impl.llama_c.ggml_is_scalar(sm) and
                    !(mod.impl.llama_c.ggml_is_vector(sm) and sm.ne[0] == t_meta.ne[1]))
                {
                    return exc.throw(.runtime_error, "weight scale tensor '{s}' must be scalar or have one value per output channel", .{scale_name.slice()});
                }
                if (op == mod.impl.llama_c.GGML_OP_MUL_MAT_ID and !mod.impl.llama_c.ggml_is_scalar(sm) and
                    !(mod.impl.llama_c.ggml_is_vector(sm) and sm.ne[0] == t_meta.ne[2]) and
                    !(sm.ne[0] == t_meta.ne[1] and sm.ne[1] == t_meta.ne[2] and sm.ne[2] == 1 and sm.ne[3] == 1))
                {
                    return exc.throw(.runtime_error, "weight scale tensor '{s}' must be scalar, per expert or per output channel and expert", .{scale_name.slice()});
                }
            }
        }

        if (is_lazy) {
            const lazy_buft = try LazyRead.buft(exc);
            if (is_matmul_weight) self.putMatmulWeightBuft(name.slice(), lazy_buft);
            return lazy_buft;
        }

        // Select the buffer type for this tensor.
        const buft_list: *const BuftList = switch (info.layer) {
            .input => buft_list_input,
            .output => buft_list_output,
            .repeating => blk: {
                mod.impl.assert(buft_list_layer != null, "llama-model-loader.cpp", 1379, "buft_list_layer != nullptr");
                break :blk buft_list_layer.?;
            },
        };

        var buft: mod.impl.llama_c.ggml_backend_buffer_type_t = null;

        // Check overrides.
        if (self.tensor_buft_overrides) |overrides_| {
            var overrides = overrides_;
            while (overrides[0].pattern != null) : (overrides += 1) {
                var re = mod.regex.Regex.compile(std.mem.span(overrides[0].pattern)) catch |e|
                    return exc.throw(.runtime_error, "{s}", .{mod.regex.errorText(e)});
                defer re.deinit();
                var m = mod.regex.Match.init();
                defer m.deinit();
                if (re.search(name.slice(), &m)) {
                    if (overrides[0].buft == mod.impl.llama_c.ggml_backend_cpu_buffer_type()) {
                        // When overriding to a CPU buffer, consider the extra buffer types.
                        buft = try selectWeightBuft(hparams, t_meta, scale_meta, op, buft_list_cpu, exc);
                        if (self.use_mmap and !warned_cpu_override) {
                            warned_cpu_override = true;
                            mod.impl.logWarn("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n", .{});
                        }
                    } else {
                        buft = overrides[0].buft;
                    }
                    mod.impl.logDebug("tensor %.*s (%zu MiB %s) buffer type overridden to %s\n", .{
                        @as(c_int, @intCast(name.len)),                                                                 &name.buf,
                        mod.impl.llama_c.ggml_nbytes(t_meta) / 1024 / 1024,                                             mod.impl.llama_c.ggml_type_name(t_meta.type),
                        if (buft != null) mod.impl.llama_c.ggml_backend_buft_name(buft) else @as([*c]const u8, "none"),
                    });
                    break;
                }
            }
        }

        if (buft == null) {
            buft = try selectWeightBuft(hparams, t_meta, scale_meta, op, buft_list, exc);
            if (buft == null) return exc.throw(.runtime_error, "failed to find a compatible buffer type for tensor {s}", .{name.slice()});
        }

        // Avoid using a host buffer when using mmap.
        const buft_dev = mod.impl.llama_c.ggml_backend_buft_get_device(buft);
        if (self.use_mmap and buft_dev != null and buft == mod.impl.llama_c.ggml_backend_dev_host_buffer_type(buft_dev)) {
            const cpu_dev = mod.impl.llama_c.ggml_backend_dev_by_type(mod.impl.llama_c.GGML_BACKEND_DEVICE_TYPE_CPU) orelse
                return exc.throw(.runtime_error, "no CPU backend found", .{});
            buft = mod.impl.llama_c.ggml_backend_dev_buffer_type(cpu_dev);
        }

        if (buft != buft_list.items[0].buft) {
            if (self.n_tensors_moved == 0) {
                self.first_tensor_moved_name.clearRetainingCapacity();
                self.first_tensor_moved_name.appendSlice(std.heap.c_allocator, mod.gguf_meta.cString(&t_meta.name)) catch oom();
                self.first_tensor_moved_type_name = mod.impl.llama_c.ggml_type_name(t_meta.type);
                self.first_moved_from_buft = buft_list.items[0].buft;
                self.first_moved_to_buft = buft;
            }
            self.n_tensors_moved += 1;
        }

        if (is_matmul_weight) self.putMatmulWeightBuft(name.slice(), buft);

        return buft;
    }

    /// `matmul_weight_bufts[name] = buft`.
    fn putMatmulWeightBuft(self: *Loader, name: []const u8, buft: mod.impl.llama_c.ggml_backend_buffer_type_t) void {
        const gop = self.matmul_weight_bufts.getOrPut(std.heap.c_allocator, name) catch oom();
        if (!gop.found_existing) gop.key_ptr.* = std.heap.c_allocator.dupe(u8, name) catch oom();
        gop.value_ptr.* = buft;
    }

    /// Ports `llama_model_loader`'s `done_getting_tensors`
    /// (llama-model-loader.cpp:1550 @1579b0254).
    ///
    /// Return: nothing, or `error.Thrown` when a weight that needs a scale
    /// has none or the count is wrong.
    pub fn doneGettingTensors(self: *const Loader, partial: bool, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        {
            var created: std.StringHashMapUnmanaged(void) = .empty;
            defer created.deinit(std.heap.c_allocator);
            for (self.ctx_map.items) |e| {
                var t: ?*mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_first_tensor(e.ctx.?);
                while (t) |cur| : (t = mod.impl.llama_c.ggml_get_next_tensor(e.ctx.?, cur)) {
                    created.put(std.heap.c_allocator, mod.gguf_meta.cString(&cur.name), {}) catch oom();
                }
            }
            for (self.ctx_map.items) |e| {
                var t: ?*mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_first_tensor(e.ctx.?);
                while (t) |cur| : (t = mod.impl.llama_c.ggml_get_next_tensor(e.ctx.?, cur)) {
                    if (!mod.impl.llama_c.ggml_needs_scale(cur.type)) continue;
                    const tname = mod.gguf_meta.cString(&cur.name);
                    var buf: [mod.impl.llama_c.GGML_MAX_NAME + 8]u8 = undefined;
                    const base = if (tname.len > 7 and std.mem.endsWith(u8, tname, ".weight")) tname[0 .. tname.len - 7] else tname;
                    const scale_name = std.fmt.bufPrint(&buf, "{s}.scale", .{base}) catch unreachable;
                    if (!created.contains(scale_name)) {
                        return exc.throw(.runtime_error, "tensor '{s}' of type {s} requires a weight scale, but '{s}' is missing or not used by this architecture; re-convert the model", .{
                            tname, std.mem.span(mod.impl.llama_c.ggml_type_name(cur.type)), scale_name,
                        });
                    }
                }
            }
        }

        if (self.n_created > self.n_tensors) {
            return exc.throw(.runtime_error, "done_getting_tensors: too many tensors created; expected {d}, got {d}", .{ self.n_tensors, self.n_created });
        }
        if (self.n_created < self.n_tensors) {
            if (!partial) {
                return exc.throw(.runtime_error, "done_getting_tensors: wrong number of tensors; expected {d}, got {d}", .{ self.n_tensors, self.n_created });
            }
            mod.impl.logInfo("%s: partial load \xe2\x80\x94 used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n", .{
                "done_getting_tensors", self.n_created, self.n_tensors,
            });
        }
        if (self.n_tensors_moved > 0) {
            mod.impl.logDebug("%s: tensor '%.*s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n", .{
                "done_getting_tensors",
                @as(c_int, @intCast(self.first_tensor_moved_name.items.len)),
                self.first_tensor_moved_name.items.ptr,
                self.first_tensor_moved_type_name,
                self.n_tensors_moved - 1,
                mod.impl.llama_c.ggml_backend_buft_name(self.first_moved_from_buft),
                mod.impl.llama_c.ggml_backend_buft_name(self.first_moved_to_buft),
            });
        }
    }

    /// Ports `llama_model_loader`'s `init_mappings` (llama-model-loader.cpp:1591
    /// @1579b0254). Lazy tensors need the mappings too, so the files are
    /// mapped whenever any tensor is lazy, mmap or not -- but prefetched only
    /// with mmap, and never over the lazy ranges.
    ///
    /// Parameters:
    /// - `prefetch`: advise the kernel the whole file will be needed.
    /// - `mlock_mmaps`: receives one lock per mapping, or null for none.
    /// - `exc`: receives what is thrown.
    ///
    /// Return: nothing, or `error.Thrown` when a file cannot be mapped.
    pub fn initMappings(self: *Loader, prefetch: bool, mlock_mmaps: ?*std.ArrayList(*mod.mmap.Mlock), exc: *mod.impl.Exception) mod.impl.Thrown!void {
        // Lazy reads need mmap too; this maps the files for them whatever
        // the load mode.
        if (self.use_mmap or self.lazy.any()) {
            self.mappings.ensureTotalCapacity(std.heap.c_allocator, self.files.items.len) catch oom();
            self.mmaps_used.ensureTotalCapacity(std.heap.c_allocator, self.files.items.len) catch oom();
            for (self.files.items, 0..) |*file, idx| {
                var is_numa = false;
                if (mod.impl.llama_c.ggml_backend_dev_by_type(mod.impl.llama_c.GGML_BACKEND_DEVICE_TYPE_CPU)) |dev| {
                    const reg = mod.impl.llama_c.ggml_backend_dev_backend_reg(dev);
                    const is_numa_fn: ?*const fn () callconv(.c) bool = @ptrCast(@alignCast(mod.impl.llama_c.ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa")));
                    if (is_numa_fn) |f| is_numa = f();
                }

                const prefetch_size: usize = if (prefetch and self.use_mmap) std.math.maxInt(usize) else 0;

                const mapping = try mod.mmap.Mmap.init(file, prefetch_size, is_numa, self.lazy.forFile(@intCast(idx)), exc);
                self.mmaps_used.append(std.heap.c_allocator, .{ mapping.size, 0 }) catch oom();
                if (mlock_mmaps) |locks| {
                    const lock = std.heap.c_allocator.create(mod.mmap.Mlock) catch oom();
                    lock.* = .{};
                    lock.init(mapping.addr);
                    locks.append(std.heap.c_allocator, lock) catch oom();
                }
                self.mappings.append(std.heap.c_allocator, mapping) catch oom();
            }
        }

        // Compute the total size of all tensors for progress reporting.
        for (self.weights.items) |*w| self.size_data +%= mod.impl.llama_c.ggml_nbytes(w.tensor);
    }

    /// Ports `llama_model_loader`'s `get_mapping_ranges`
    /// (llama-model-loader.cpp:1671 @1579b0254): the sorted, non-overlapping
    /// byte ranges of file `idx` that back `ctx`'s tensors. The ranges of the
    /// other contexts not yet taken by the model are left out, so that a
    /// buffer wrapping them does not pin data this context never reads
    /// (lazy tensors, experts kept on the CPU); a weight mapped in several
    /// contexts, as a duplicated token embedding is, is not foreign.
    ///
    /// Return: the ranges, the caller's to free with `impl.allocator`.
    pub fn getMappingRanges(self: *const Loader, idx: u32, ctx: *mod.impl.llama_c.ggml_context) []MappingRange {
        mod.impl.assert(idx < self.mappings.items.len, "llama-model-loader.cpp", 1672, "idx < mappings.size()");

        var own: std.AutoHashMapUnmanaged(*const Weight, void) = .empty;
        defer own.deinit(std.heap.c_allocator);
        var own_ranges: std.ArrayList(MappingRange) = .empty;
        defer own_ranges.deinit(std.heap.c_allocator);
        var other: std.ArrayList(MappingRange) = .empty;
        defer other.deinit(std.heap.c_allocator);

        var t: ?*mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_first_tensor(ctx);
        while (t) |tensor| : (t = mod.impl.llama_c.ggml_get_next_tensor(ctx, tensor)) {
            const w = self.getWeight(mod.gguf_meta.cString(mod.impl.llama_c.ggml_get_name(tensor))) orelse continue;
            if (w.idx != idx) continue;
            own.put(std.heap.c_allocator, w, {}) catch oom();
            own_ranges.append(std.heap.c_allocator, .{ .first = w.offs, .last = w.offs +% mod.impl.llama_c.ggml_nbytes(tensor) }) catch oom();
        }

        // a context the model already took is null here, as the C++'s
        // moved-from pointer is
        for (self.ctx_map.items) |e| {
            const octx = e.ctx orelse continue;
            if (octx == ctx) continue;
            var ot: ?*mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_first_tensor(octx);
            while (ot) |tensor| : (ot = mod.impl.llama_c.ggml_get_next_tensor(octx, tensor)) {
                const w = self.getWeight(mod.gguf_meta.cString(mod.impl.llama_c.ggml_get_name(tensor))) orelse continue;
                if (w.idx != idx or own.contains(w)) continue;
                other.append(std.heap.c_allocator, .{ .first = w.offs, .last = w.offs +% mod.impl.llama_c.ggml_nbytes(tensor) }) catch oom();
            }
        }

        const own_merged = mergeRanges(own_ranges.items);
        defer std.heap.c_allocator.free(own_merged);
        const other_merged = mergeRanges(other.items);
        defer std.heap.c_allocator.free(other_merged);
        return subRanges(own_merged, other_merged);
    }

    /// Ports `llama_model_loader`'s `unmap_weight` (llama-model-loader.cpp:1706
    /// @1579b0254).
    pub fn unmapWeight(self: *Loader, w: *const Weight) void {
        if (!self.use_mmap) return;
        self.mappings.items[w.idx].unmapFragment(w.offs, w.offs +% mod.impl.llama_c.ggml_nbytes(w.tensor));
    }

    /// Ports `llama_model_loader`'s `load_data_range` (llama-model-loader.cpp:1711
    /// @1579b0254): a byte range of a weight's data, which does not go
    /// through a backend.
    ///
    /// Parameters:
    /// - `w`: the weight.
    /// - `offs`, `size`: the range, within the weight's data.
    /// - `buf`: where to read it without mmap, at least `size` bytes;
    ///   unused with mmap.
    /// - `exc`: receives what is thrown.
    ///
    /// Return: with mmap, a pointer into the mapping, valid while it is
    /// mapped; otherwise `buf`. `error.Thrown` when reading fails or the
    /// data is invalid.
    pub fn loadDataRange(self: *const Loader, w: *const Weight, offs: usize, size: usize, buf: ?*anyopaque, exc: *mod.impl.Exception) mod.impl.Thrown!?*const anyopaque {
        mod.impl.assert(offs +% size <= mod.impl.llama_c.ggml_nbytes(w.tensor), "llama-model-loader.cpp", 1712, "offs + size <= ggml_nbytes(w.tensor)");

        var data: ?*const anyopaque = buf;

        if (self.use_mmap) {
            data = @ptrFromInt(@intFromPtr(self.mappings.items[w.idx].addr) + w.offs + offs);
        } else {
            mod.impl.assert(buf != null, "llama-model-loader.cpp", 1719, "buf != nullptr");
            mod.impl.assert(w.idx < self.files.items.len, "llama-model-loader.cpp", 1720, "w.idx < files.size()");
            const file = &self.files.items[w.idx];
            try file.seek(w.offs + offs, std.c.SEEK.SET, exc);
            try file.readRaw(buf.?, size, exc);
        }

        if (self.check_tensors and !mod.impl.llama_c.ggml_validate_row_data(w.tensor.type, data, size)) {
            return exc.throw(.runtime_error, "tensor '{s}' has invalid data", .{mod.gguf_meta.cString(mod.impl.llama_c.ggml_get_name(w.tensor))});
        }

        return data;
    }

    /// Ports `llama_model_loader`'s `load_all_data` (llama-model-loader.cpp:1733
    /// @1579b0254): every tensor of `ctx` gets its data, from the mapping --
    /// with mmap, or for a lazy tensor -- or from the file. Without mmap the
    /// staged tensors go first, biggest first, so the largest staging buffer
    /// is allocated while the fewest weights are resident.
    ///
    /// The C++ validates tensors on `std`'s `async` threads and reports them in
    /// launch order after loading; here they are validated in that order
    /// after loading, which logs and throws exactly the same.
    ///
    /// Parameters:
    /// - `ctx`: the tensors to load.
    /// - `bufs`: the context's buffers; a tensor read from a mapping goes in
    ///   the one whose range holds its data.
    /// - `lmlocks`: one lock per file to grow as mapped tensors are used, or
    ///   null.
    /// - `progress_callback`, `progress_callback_user_data`: progress, or
    ///   null.
    /// - `exc`: receives what is thrown.
    ///
    /// Return: false when the progress callback cancelled, or `error.Thrown`.
    pub fn loadAllData(
        self: *Loader,
        ctx: *mod.impl.llama_c.ggml_context,
        bufs: []const mod.impl.llama_c.ggml_backend_buffer_t,
        lmlocks: ?*std.ArrayList(*mod.mmap.Mlock),
        progress_callback: mod.impl.llama_c.llama_progress_callback,
        progress_callback_user_data: ?*anyopaque,
        exc: *mod.impl.Exception,
    ) mod.impl.Thrown!bool {
        if (self.files.items.len == 0) {
            var t: ?*mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_first_tensor(ctx);
            while (t) |tensor| : (t = mod.impl.llama_c.ggml_get_next_tensor(ctx, tensor)) self.set_tensor_data.?(tensor, self.set_tensor_data_ud);
            return true;
        }
        mod.impl.assert(self.size_data != 0, "llama-model-loader.cpp", 1745, "size_data != 0 && \"call init_mappings() first\"");

        var validation: std.ArrayList(Validation) = .empty;
        defer validation.deinit(std.heap.c_allocator);

        // 4 staging buffers for async uploads, each sized 1MB.
        const n_buffers = 4;

        var alignment: usize = 1;
        for (self.files.items) |*file| alignment = @max(file.readAlignment(), alignment);

        const buffer_size: usize = if (alignment != 1) mod.mmap.direct_io_buffer_size + 2 * alignment else 1 * 1024 * 1024;

        var host_buffers: std.ArrayList(mod.impl.llama_c.ggml_backend_buffer_t) = .empty;
        defer host_buffers.deinit(std.heap.c_allocator);
        var events: std.ArrayList(mod.impl.llama_c.ggml_backend_event_t) = .empty;
        defer events.deinit(std.heap.c_allocator);
        var host_ptrs: std.ArrayList(?*anyopaque) = .empty;
        defer host_ptrs.deinit(std.heap.c_allocator);
        var buffer_idx: usize = 0;
        const upload_backend = self.uploadBackend(bufs, n_buffers, buffer_size, &host_buffers, &events, &host_ptrs);

        if (upload_backend != null) {
            mod.impl.logDebug("%s: using async uploads for device %s, buffer type %s, backend %s\n", .{
                "load_all_data",
                mod.impl.llama_c.ggml_backend_dev_name(mod.impl.llama_c.ggml_backend_get_device(upload_backend)),
                mod.impl.llama_c.ggml_backend_buft_name(mod.impl.llama_c.ggml_backend_buffer_get_type(bufs[0])),
                mod.impl.llama_c.ggml_backend_name(upload_backend),
            });
        }

        var tensors: std.ArrayList(*mod.impl.llama_c.ggml_tensor) = .empty;
        defer tensors.deinit(std.heap.c_allocator);
        var t: ?*mod.impl.llama_c.ggml_tensor = mod.impl.llama_c.ggml_get_first_tensor(ctx);
        while (t) |cur| : (t = mod.impl.llama_c.ggml_get_next_tensor(ctx, cur)) tensors.append(std.heap.c_allocator, cur) catch oom();

        // Without mmap, tensors in non-host buffers are staged through a
        // temporary buffer sized like the tensor: `std::stable_sort`.
        if (!self.use_mmap) std.sort.block(*mod.impl.llama_c.ggml_tensor, tensors.items, {}, stagedBiggestFirst);

        // Staging buffer for non-host buffers without async uploads, reused
        // because a fresh allocation per tensor page faults on every load.
        // Allocated from the CPU buffer type, which uses vm_allocate on
        // Apple platforms, so freeing it returns its pages to the OS right
        // away.
        var read_buf: mod.impl.llama_c.ggml_backend_buffer_t = null;
        defer if (read_buf != null) mod.impl.llama_c.ggml_backend_buffer_free(read_buf);
        for (tensors.items) |cur| {
            // This can happen with split experts models.
            const weight = self.getWeight(mod.gguf_meta.cString(mod.impl.llama_c.ggml_get_name(cur))) orelse continue;

            if (progress_callback) |cb| {
                if (!cb(@as(f32, @floatFromInt(self.size_done)) / @as(f32, @floatFromInt(self.size_data)), progress_callback_user_data)) {
                    self.freeUploads(&events, &host_buffers, upload_backend);
                    return false;
                }
            }

            const n_size = mod.impl.llama_c.ggml_nbytes(cur);

            const from_mapping = self.use_mmap or self.lazy.has(cur);

            if (from_mapping) {
                const mapping = &self.mappings.items[weight.idx];
                const data: [*]u8 = @ptrFromInt(@intFromPtr(mapping.addr) + weight.offs);

                // the tensors of a file can be spread across several
                // buffers: the one holding this tensor's data
                var buf_mmap: mod.impl.llama_c.ggml_backend_buffer_t = null;
                for (bufs) |buf| {
                    const base: ?[*]const u8 = @ptrCast(mod.impl.llama_c.ggml_backend_buffer_get_base(buf));
                    if (base) |b| {
                        if (@intFromPtr(b) <= @intFromPtr(data) and @intFromPtr(data) + n_size <= @intFromPtr(b) + mod.impl.llama_c.ggml_backend_buffer_get_size(buf)) {
                            buf_mmap = buf;
                            break;
                        }
                    }
                }

                if (self.check_tensors) validation.append(std.heap.c_allocator, .{ .tensor = cur, .data = data, .size = n_size }) catch oom();

                mod.impl.assert(buf_mmap != null or cur.data != null, "llama-model-loader.cpp", 1904, "buf_mmap || cur->data");
                if (buf_mmap != null and cur.data == null) {
                    _ = mod.impl.llama_c.ggml_backend_tensor_alloc(buf_mmap, cur, data);
                    // Locking a lazy tensor would fault all of it in, which
                    // is what lazy avoids.
                    if (lmlocks) |locks| if (!self.lazy.has(cur)) locks.items[weight.idx].growTo(weight.offs + n_size);

                    const used = &self.mmaps_used.items[weight.idx];
                    used[0] = @min(used[0], weight.offs);
                    used[1] = @max(used[1], weight.offs + n_size);
                } else {
                    mod.impl.llama_c.ggml_backend_tensor_set(cur, data, 0, n_size);
                }
            } else {
                const file = &self.files.items[weight.idx];
                if (mod.impl.llama_c.ggml_backend_buffer_is_host(cur.buffer)) {
                    try file.seek(weight.offs, std.c.SEEK.SET, exc);
                    try file.readRaw(cur.data.?, n_size, exc);
                    if (self.check_tensors) validation.append(std.heap.c_allocator, .{ .tensor = cur, .data = @ptrCast(cur.data.?), .size = n_size }) catch oom();
                } else if (upload_backend != null) {
                    // Load the tensor in chunks to pinned memory and upload
                    // the buffers asynchronously.
                    const offset = weight.offs;
                    alignment = file.readAlignment();
                    const aligned_offset = offset & ~(alignment - 1);
                    const offset_from_alignment = offset - aligned_offset;
                    try file.seek(aligned_offset, std.c.SEEK.SET, exc);

                    const read_start = aligned_offset;
                    const read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    var bytes_read: usize = 0;
                    var data_read: usize = 0;
                    while (bytes_read < read_end - read_start) {
                        const read_size = @min(buffer_size, read_end - read_start - bytes_read);
                        const ptr_dest_aligned = (@intFromPtr(host_ptrs.items[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        mod.impl.llama_c.ggml_backend_event_synchronize(events.items[buffer_idx]);
                        try file.readRawUnsafe(@ptrFromInt(ptr_dest_aligned), read_size, exc);

                        var ptr_data = ptr_dest_aligned;
                        var data_to_copy = read_size;
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        mod.impl.llama_c.ggml_backend_tensor_set_async(upload_backend, cur, @ptrFromInt(ptr_data), data_read, data_to_copy);
                        mod.impl.llama_c.ggml_backend_event_record(events.items[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        buffer_idx += 1;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    // With direct IO, read the aligned range around the
                    // tensor and use the data inside it, so no bounce
                    // buffer is needed.
                    const align_ = file.readAlignment();
                    const aligned_offset = weight.offs & ~(align_ - 1);
                    const pad = weight.offs - aligned_offset;
                    const read_size = (pad + n_size + align_ - 1) & ~(align_ - 1);
                    const buf_size = read_size + align_ - 1;

                    // Tensors come biggest first: shrink the buffer when it
                    // gets too large, so peak memory stays close to one
                    // tensor.
                    const read_buf_size: usize = if (read_buf != null) mod.impl.llama_c.ggml_backend_buffer_get_size(read_buf) else 0;
                    if (read_buf == null or read_buf_size < buf_size or read_buf_size > 2 * buf_size) {
                        // free the old buffer first, so only one is alive
                        if (read_buf != null) mod.impl.llama_c.ggml_backend_buffer_free(read_buf);
                        read_buf = mod.impl.llama_c.ggml_backend_buft_alloc_buffer(mod.impl.llama_c.ggml_backend_cpu_buffer_type(), buf_size);
                        if (read_buf == null) {
                            return exc.throw(.runtime_error, "failed to allocate a {d}-byte staging buffer", .{buf_size});
                        }
                    }
                    const read_dst: [*]u8 = @ptrFromInt((@intFromPtr(mod.impl.llama_c.ggml_backend_buffer_get_base(read_buf)) + align_ - 1) & ~(align_ - 1)); // GGML_PAD
                    try file.seek(aligned_offset, std.c.SEEK.SET, exc);
                    try file.readRawUnsafe(read_dst, read_size, exc);

                    const data = read_dst + pad;
                    mod.impl.llama_c.ggml_backend_tensor_set(cur, data, 0, n_size);
                    if (self.check_tensors and !mod.impl.llama_c.ggml_validate_row_data(cur.type, data, n_size)) {
                        return exc.throw(.runtime_error, "tensor '{s}' has invalid data", .{mod.gguf_meta.cString(mod.impl.llama_c.ggml_get_name(cur))});
                    }
                }
            }

            self.size_done += n_size;
        }

        // Free temporary resources used for async uploads.
        self.freeUploads(&events, &host_buffers, upload_backend);

        // Check validation results.
        var validation_failed = false;
        for (validation.items) |v| {
            if (!mod.impl.llama_c.ggml_validate_row_data(v.tensor.type, v.data, v.size)) {
                mod.impl.logError("%s: tensor '%s' has invalid data\n", .{ "load_all_data", mod.impl.llama_c.ggml_get_name(v.tensor) });
                validation_failed = true;
            }
        }
        if (validation_failed) return exc.throw(.runtime_error, "found tensors with invalid data", .{});

        // Check if this is the last call and do final cleanup.
        if (self.size_done >= self.size_data) {
            // Unmap offloaded tensors and metadata.
            if (self.use_mmap) {
                for (self.mappings.items, 0..) |*mapping, idx| {
                    const used = self.mmaps_used.items[idx];
                    mapping.unmapFragment(0, used[0]);
                    if (used[1] != 0) mapping.unmapFragment(used[1], mapping.size);
                }
            }
            if (progress_callback) |cb| {
                // Even though the model is done loading, cancellation is
                // still honoured, since allocations need freeing.
                return cb(1.0, progress_callback_user_data);
            }
        }
        return true;
    }

    const Validation = struct { tensor: *mod.impl.llama_c.ggml_tensor, data: *const anyopaque, size: usize };

    /// The `std::stable_sort` comparator of `load_all_data`
    /// (llama-model-loader.cpp:1733 @1579b0254): staged tensors -- in a
    /// non-host buffer -- before the rest, and among them the bigger first.
    fn stagedBiggestFirst(_: void, a: *mod.impl.llama_c.ggml_tensor, b: *mod.impl.llama_c.ggml_tensor) bool {
        const staged_a = a.buffer != null and !mod.impl.llama_c.ggml_backend_buffer_is_host(a.buffer);
        const staged_b = b.buffer != null and !mod.impl.llama_c.ggml_backend_buffer_is_host(b.buffer);
        if (staged_a != staged_b) return staged_a;
        return staged_a and mod.impl.llama_c.ggml_nbytes(a) > mod.impl.llama_c.ggml_nbytes(b);
    }

    /// The `upload_backend` lambda of `load_all_data`
    /// (llama-model-loader.cpp:1733 @1579b0254): a backend for async
    /// uploads from pinned memory, when nothing is mapped and the device
    /// supports it; else null.
    fn uploadBackend(
        self: *const Loader,
        bufs: []const mod.impl.llama_c.ggml_backend_buffer_t,
        n_buffers: usize,
        buffer_size: usize,
        host_buffers: *std.ArrayList(mod.impl.llama_c.ggml_backend_buffer_t),
        events: *std.ArrayList(mod.impl.llama_c.ggml_backend_event_t),
        host_ptrs: *std.ArrayList(?*anyopaque),
    ) mod.impl.llama_c.ggml_backend_t {
        const func = "load_all_data";
        if (self.use_mmap or self.check_tensors) return null;
        const buf = (if (bufs.len == 0) null else bufs[0]) orelse {
            mod.impl.logDebug("%s: no buffer found for async uploads\n", .{func});
            return null;
        };
        const buft = mod.impl.llama_c.ggml_backend_buffer_get_type(buf);
        const dev = mod.impl.llama_c.ggml_backend_buft_get_device(buft) orelse {
            mod.impl.logDebug("%s: no device found for buffer type %s for async uploads\n", .{ func, mod.impl.llama_c.ggml_backend_buft_name(buft) });
            return null;
        };
        if (buft != mod.impl.llama_c.ggml_backend_dev_buffer_type(dev)) {
            mod.impl.logDebug("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", .{ func, mod.impl.llama_c.ggml_backend_buft_name(buft), mod.impl.llama_c.ggml_backend_dev_name(dev) });
            return null;
        }
        var props: mod.impl.llama_c.ggml_backend_dev_props = undefined;
        mod.impl.llama_c.ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async or !props.caps.host_buffer or !props.caps.events) {
            mod.impl.logDebug("%s: device %s does not support async, host buffers or events\n", .{ func, mod.impl.llama_c.ggml_backend_dev_name(dev) });
            return null;
        }
        const host_buft = mod.impl.llama_c.ggml_backend_dev_host_buffer_type(dev) orelse {
            mod.impl.logDebug("%s: no host buffer type found for device %s\n", .{ func, mod.impl.llama_c.ggml_backend_dev_name(dev) });
            return null;
        };
        for (0..n_buffers) |_| {
            const hbuf = mod.impl.llama_c.ggml_backend_buft_alloc_buffer(host_buft, buffer_size) orelse {
                mod.impl.logDebug("%s: failed to allocate host buffer for async uploads for device %s\n", .{ func, mod.impl.llama_c.ggml_backend_dev_name(dev) });
                return null;
            };
            host_buffers.append(std.heap.c_allocator, hbuf) catch oom();
            host_ptrs.append(std.heap.c_allocator, mod.impl.llama_c.ggml_backend_buffer_get_base(hbuf)) catch oom();
            const event = mod.impl.llama_c.ggml_backend_event_new(dev) orelse {
                mod.impl.logDebug("%s: failed to create event for async uploads for device %s\n", .{ func, mod.impl.llama_c.ggml_backend_dev_name(dev) });
                return null;
            };
            events.append(std.heap.c_allocator, event) catch oom();
        }
        const backend = mod.impl.llama_c.ggml_backend_dev_init(dev, null) orelse {
            mod.impl.logDebug("%s: failed to initialize backend for device %s for async uploads\n", .{ func, mod.impl.llama_c.ggml_backend_dev_name(dev) });
            return null;
        };
        return backend;
    }

    fn freeUploads(_: *const Loader, events: *std.ArrayList(mod.impl.llama_c.ggml_backend_event_t), host_buffers: *std.ArrayList(mod.impl.llama_c.ggml_backend_buffer_t), upload_backend: mod.impl.llama_c.ggml_backend_t) void {
        for (events.items) |event| {
            mod.impl.llama_c.ggml_backend_event_synchronize(event);
            mod.impl.llama_c.ggml_backend_event_free(event);
        }
        events.clearRetainingCapacity();
        for (host_buffers.items) |buf| mod.impl.llama_c.ggml_backend_buffer_free(buf);
        host_buffers.clearRetainingCapacity();
        mod.impl.llama_c.ggml_backend_free(upload_backend);
    }
};

// -----------------------------------------------------------------------------
// Creating tensors

/// `llama_model_loader`'s `TENSOR_NOT_REQUIRED` (llama-model-loader.h:65 @1579b0254).
pub const tensor_not_required: u32 = 1 << 0;
/// `llama_model_loader`'s `TENSOR_DUPLICATED` (llama-model-loader.h:66 @1579b0254).
pub const tensor_duplicated: u32 = 1 << 1;
/// `llama_model_loader`'s `TENSOR_SKIP` (llama-model-loader.h:67 @1579b0254).
pub const tensor_skip: u32 = 1 << 2;
/// `llama_model_loader`'s `TENSOR_SKIP_IF_VIRTUAL` (llama-model-loader.h:68 @1579b0254).
pub const tensor_skip_if_virtual: u32 = 1 << 3;
/// `llama_model_loader`'s `TENSOR_ALLOW_RESHAPE` (llama-model-loader.h:69 @1579b0254).
pub const tensor_allow_reshape: u32 = 1 << 4;
/// `llama_model_loader`'s `TENSOR_READ_LAZY` (llama-model-loader.h:70 @1579b0254):
/// read rows on demand instead of loading the whole tensor; needs mmap.
pub const tensor_read_lazy: u32 = 1 << 5;
/// `llama_model_loader`'s `TENSOR_NO_SCALE` (llama-model-loader.h:71 @1579b0254):
/// this weight takes no dequantization scale.
pub const tensor_no_scale: u32 = 1 << 6;

/// Mirrors `LLM_TN_IMPL` (llama-arch.h:1004 @1579b0254): a tensor's name
/// before it is formatted.
pub const Tn = struct {
    tensor: mod.arch_table.Tensor,
    suffix: ?[]const u8 = null,
    bid: i32 = -1,
    xid: i32 = -1,

    /// Return: the formatted name, `LLM_TN_IMPL`'s `str`.
    pub fn str(self: Tn) mod.arch.Name {
        return mod.arch.tensorName(self.tensor, self.suffix, self.bid, self.xid);
    }
};

/// One entry of `buft_list_t` (llama-model-loader.h:20 @1579b0254): a device and a
/// buffer type on it.
pub const BuftEntry = struct {
    dev: mod.impl.llama_c.ggml_backend_dev_t,
    buft: mod.impl.llama_c.ggml_backend_buffer_type_t,
};

/// `buft_list_t`, in preference order.
pub const BuftList = std.ArrayList(BuftEntry);

/// Mirrors `mapping_range` (llama-model-loader.h:248 @1579b0254), a struct
/// of `llama_model_loader`: a byte range within a mapped file.
pub const MappingRange = struct {
    /// Inclusive.
    first: usize,
    /// Exclusive.
    last: usize,
};

/// Ports `merge_ranges` (llama-model-loader.cpp:1633 @1579b0254): a list of
/// `[first, last)` ranges as a sorted, non-overlapping list.
///
/// Return: the ranges, the caller's to free with `impl.allocator`.
fn mergeRanges(ranges_in: []const MappingRange) []MappingRange {
    const ranges = std.heap.c_allocator.dupe(MappingRange, ranges_in) catch oom();
    defer std.heap.c_allocator.free(ranges);
    // `std::sort` on `first` alone: ranges with one `first` merge into one,
    // whatever their order
    std.mem.sort(MappingRange, ranges, {}, struct {
        fn lt(_: void, a: MappingRange, b: MappingRange) bool {
            return a.first < b.first;
        }
    }.lt);

    var res: std.ArrayList(MappingRange) = .empty;
    for (ranges) |range| {
        if (res.items.len != 0 and range.first <= res.items[res.items.len - 1].last) {
            const back = &res.items[res.items.len - 1];
            back.last = @max(back.last, range.last);
        } else {
            res.append(std.heap.c_allocator, range) catch oom();
        }
    }
    return res.toOwnedSlice(std.heap.c_allocator) catch oom();
}

/// Ports `sub_ranges` (llama-model-loader.cpp:1649 @1579b0254): the sorted,
/// non-overlapping ranges `sub` subtracted from `a`.
///
/// Return: the ranges, the caller's to free with `impl.allocator`.
fn subRanges(a: []const MappingRange, sub: []const MappingRange) []MappingRange {
    var res: std.ArrayList(MappingRange) = .empty;
    for (a) |x| {
        var cur = x.first;
        for (sub) |y| {
            if (y.last <= cur or y.first >= x.last) {
                continue;
            }
            if (y.first > cur) {
                res.append(std.heap.c_allocator, .{ .first = cur, .last = y.first }) catch oom();
            }
            cur = @max(cur, y.last);
        }
        if (cur < x.last) {
            res.append(std.heap.c_allocator, .{ .first = cur, .last = x.last }) catch oom();
        }
    }
    return res.toOwnedSlice(std.heap.c_allocator) catch oom();
}

var warned_cpu_override = false;

fn zeroTerminate(buf: []u8, s: []const u8) [*:0]const u8 {
    @memcpy(buf[0..s.len], s);
    buf[s.len] = 0;
    return @ptrCast(buf.ptr);
}

/// Ports `weight_buft_supported` (llama-model-loader.cpp:1015 @1579b0254):
/// whether `dev` can run `op` on the weight `w` held in `buft`, asked with
/// a representative op node.
///
/// Return: the answer, or `error.Thrown` when no context can be made.
pub fn weightBuftSupported(hparams: *const mod.hparams.Hparams, w: *mod.impl.llama_c.ggml_tensor, scale_meta: ?*const mod.impl.llama_c.ggml_tensor, op: mod.impl.llama_c.enum_ggml_op, buft: mod.impl.llama_c.ggml_backend_buffer_type_t, dev: mod.impl.llama_c.ggml_backend_dev_t, exc: *mod.impl.Exception) mod.impl.Thrown!bool {
    if (op == mod.impl.llama_c.GGML_OP_NONE) return true;

    const ctx = mod.impl.llama_c.ggml_init(.{ .mem_size = mod.impl.llama_c.ggml_tensor_overhead() * 8, .mem_buffer = null, .no_alloc = true }) orelse
        return exc.throw(.runtime_error, "failed to create ggml context", .{});
    defer mod.impl.llama_c.ggml_free(ctx);

    const op_tensor: *mod.impl.llama_c.ggml_tensor = switch (op) {
        mod.impl.llama_c.GGML_OP_GET_ROWS => blk: {
            const b = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, 512);
            break :blk mod.impl.llama_c.ggml_get_rows(ctx, w, b);
        },
        mod.impl.llama_c.GGML_OP_SET_ROWS => blk: {
            // w holds the row indices (e.g. d2t)
            const a = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_F32, 1, w.ne[0]);
            const b = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_F32, 1, w.ne[0]);
            break :blk mod.impl.llama_c.ggml_set_rows(ctx, a, b, w);
        },
        mod.impl.llama_c.GGML_OP_MUL_MAT => blk: {
            const b = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, w.ne[0], 512, w.ne[2], w.ne[3]);
            const sc: ?*mod.impl.llama_c.ggml_tensor = if (scale_meta) |sm| mod.impl.llama_c.ggml_new_tensor(ctx, mod.impl.llama_c.GGML_TYPE_F32, mod.impl.llama_c.GGML_MAX_DIMS, &sm.ne) else null;
            break :blk mod.impl.llama_c.ggml_mul_mat_ext(ctx, w, b, sc, null);
        },
        mod.impl.llama_c.GGML_OP_MUL_MAT_ID => blk: {
            // Used for either MoE expert routing or embedded adapter routing.
            const n_ids_used: c_int = if (hparams.router_layer >= 0) 1 else @bitCast(hparams.nExpertUsedMax());
            mod.impl.assert(n_ids_used > 0, "llama-model-loader.cpp", 1058, "n_ids_used > 0");
            const b = mod.impl.llama_c.ggml_new_tensor_3d(ctx, mod.impl.llama_c.GGML_TYPE_F32, w.ne[0], n_ids_used, 512);
            const ids = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_I32, n_ids_used, 512);
            const sc: ?*mod.impl.llama_c.ggml_tensor = if (scale_meta) |sm| mod.impl.llama_c.ggml_new_tensor(ctx, mod.impl.llama_c.GGML_TYPE_F32, mod.impl.llama_c.GGML_MAX_DIMS, &sm.ne) else null;
            break :blk mod.impl.llama_c.ggml_mul_mat_id_ext(ctx, w, b, ids, sc, null);
        },
        mod.impl.llama_c.GGML_OP_ADD => blk: {
            const a = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, w.ne[0], w.ne[1], w.ne[2], w.ne[3]);
            break :blk mod.impl.llama_c.ggml_add(ctx, a, w);
        },
        mod.impl.llama_c.GGML_OP_ADD_ID => blk: {
            const n_expert_used: c_int = @bitCast(hparams.nExpertUsedMax());
            mod.impl.assert(n_expert_used > 0, "llama-model-loader.cpp", 1072, "n_expert_used > 0");
            const a = mod.impl.llama_c.ggml_new_tensor_3d(ctx, mod.impl.llama_c.GGML_TYPE_F32, w.ne[0], n_expert_used, 512);
            const cc = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_I32, n_expert_used, 512);
            break :blk mod.impl.llama_c.ggml_add_id(ctx, a, w, cc);
        },
        mod.impl.llama_c.GGML_OP_MUL => blk: {
            const a = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, w.ne[0], w.ne[1], w.ne[2], w.ne[3]);
            break :blk mod.impl.llama_c.ggml_mul(ctx, a, w);
        },
        mod.impl.llama_c.GGML_OP_DIV => blk: {
            const a = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_F32, w.ne[0]);
            break :blk mod.impl.llama_c.ggml_div(ctx, a, w);
        },
        mod.impl.llama_c.GGML_OP_ROPE => blk: {
            const n_embd_head: c_int = @bitCast(hparams.nEmbdHeadV(0));
            const n_head: c_int = @bitCast(hparams.nHead(0));
            const a = mod.impl.llama_c.ggml_new_tensor_3d(ctx, mod.impl.llama_c.GGML_TYPE_F32, n_embd_head, n_head, 512);
            const b = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, 512);
            break :blk mod.impl.llama_c.ggml_rope_ext(ctx, a, b, w, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        },
        mod.impl.llama_c.GGML_OP_SSM_CONV => blk: {
            const n_seq_tokens: i64 = 512;
            const n_seqs: i64 = 3;
            const conv_x = mod.impl.llama_c.ggml_new_tensor_3d(ctx, mod.impl.llama_c.GGML_TYPE_F32, w.ne[0] - 1 + n_seq_tokens, w.ne[1], n_seqs);
            break :blk mod.impl.llama_c.ggml_ssm_conv(ctx, conv_x, w);
        },
        mod.impl.llama_c.GGML_OP_SSM_SCAN => blk: {
            // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2.
            const d_state: i64 = if (w.ne[0] == 1) hparams.ssm_d_state else w.ne[0];
            const n_head = w.ne[1];
            const head_dim = @divTrunc(@as(i64, hparams.ssm_d_inner), n_head);
            const n_group: i64 = if (hparams.ssm_n_group != 0) hparams.ssm_n_group else 1;
            const n_seq_tokens: i64 = 512;
            const n_seqs: i64 = 3;
            const s = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
            const x = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
            const dt = mod.impl.llama_c.ggml_new_tensor_3d(ctx, mod.impl.llama_c.GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
            const B = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
            const C = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
            const ids = mod.impl.llama_c.ggml_new_tensor_1d(ctx, mod.impl.llama_c.GGML_TYPE_I32, n_seqs);
            break :blk mod.impl.llama_c.ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, 1);
        },
        mod.impl.llama_c.GGML_OP_RWKV_WKV6 => blk: {
            const S: i64 = 123;
            const H: i64 = 123;
            const n_tokens: i64 = 123;
            const n_seqs: i64 = 123;
            const k = mod.impl.llama_c.ggml_new_tensor_3d(ctx, mod.impl.llama_c.GGML_TYPE_F32, S, H, n_tokens);
            const v = mod.impl.llama_c.ggml_new_tensor_3d(ctx, mod.impl.llama_c.GGML_TYPE_F32, S, H, n_tokens);
            const r = mod.impl.llama_c.ggml_new_tensor_3d(ctx, mod.impl.llama_c.GGML_TYPE_F32, S, H, n_tokens);
            const td = mod.impl.llama_c.ggml_new_tensor_3d(ctx, mod.impl.llama_c.GGML_TYPE_F32, S, H, n_tokens);
            const state = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, S, n_seqs, S, H);
            break :blk mod.impl.llama_c.ggml_rwkv_wkv6(ctx, k, v, r, w, td, state);
        },
        mod.impl.llama_c.GGML_OP_IM2COL => blk: {
            const n_embd_inp: i64 = hparams.nEmbdInp();
            const b = mod.impl.llama_c.ggml_new_tensor_4d(ctx, mod.impl.llama_c.GGML_TYPE_F32, n_embd_inp, w.ne[1], 1, 1);
            break :blk mod.impl.llama_c.ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, mod.impl.llama_c.GGML_TYPE_F16);
        },
        mod.impl.llama_c.GGML_OP_SCALE => mod.impl.llama_c.ggml_scale(ctx, w, 1.0),
        else => mod.impl.llama_c.ggml_abort("llama-model-loader.cpp", 1150, "%s: missing test for op %s for tensor %s", "weight_buft_supported", mod.impl.llama_c.ggml_op_name(op), &w.name),
    };

    // A temporary dummy buffer for the weight, so that supports_op can
    // check the buffer type.
    mod.impl.assert(w.buffer == null, "llama-model-loader.cpp", 1154, "w->buffer == nullptr");
    w.buffer = mod.impl.llama_c.ggml_backend_buft_alloc_buffer(buft, 0);
    const op_supported = mod.impl.llama_c.ggml_backend_dev_supports_op(dev, op_tensor);
    mod.impl.llama_c.ggml_backend_buffer_free(w.buffer);
    w.buffer = null;
    return op_supported;
}

/// Ports `select_weight_buft` (llama-model-loader.cpp:1164 @1579b0254): the
/// first buffer type in the list that can use the tensor.
///
/// Return: the buffer type, null when none can, or `error.Thrown`.
pub fn selectWeightBuft(hparams: *const mod.hparams.Hparams, tensor: *mod.impl.llama_c.ggml_tensor, scale_meta: ?*const mod.impl.llama_c.ggml_tensor, op: mod.impl.llama_c.enum_ggml_op, buft_list: *const BuftList, exc: *mod.impl.Exception) mod.impl.Thrown!mod.impl.llama_c.ggml_backend_buffer_type_t {
    mod.impl.assert(buft_list.items.len != 0, "llama-model-loader.cpp", 1165, "!buft_list->empty()");
    for (buft_list.items) |cur| {
        if (try weightBuftSupported(hparams, tensor, scale_meta, op, cur.buft, cur.dev, exc)) return cur.buft;
    }
    return null;
}

/// Ports `llama_format_tensor_shape` for a shape (llama-impl.cpp:123 @1579b0254).
fn formatShape(ne: []const i64, buf: *[256]u8) []const u8 {
    var len: usize = @intCast(stdlib.libc.snprintf(buf, buf.len, "%6lld", @as(c_longlong, ne[0])));
    for (ne[1..]) |n| {
        len += @intCast(stdlib.libc.snprintf(buf[len..].ptr, buf.len - len, ", %6lld", @as(c_longlong, n)));
    }
    return buf[0..len];
}

/// Ports `llama_get_list_splits` (llama-model-loader.cpp:84 @1579b0254),
/// through the public `llama_split_prefix` and `llama_split_path`. The
/// buffer is the path's length: every split's name is as long.
fn listSplits(path: [:0]const u8, idx: u16, n_split: u16, out: *std.ArrayList([:0]const u8), exc: *mod.impl.Exception) mod.impl.Thrown!void {
    const buf = std.heap.c_allocator.alloc(u8, path.len + 1) catch oom();
    defer std.heap.c_allocator.free(buf);
    @memset(buf, 0);
    const ret = mod.api.llama.llama_split_prefix(buf.ptr, buf.len, path.ptr, idx, n_split);
    if (ret == 0) return exc.throw(.runtime_error, "invalid split file name: {s}", .{path});
    const prefix = std.heap.c_allocator.dupeSentinel(u8, buf[0..@intCast(ret)], 0) catch oom();
    defer std.heap.c_allocator.free(prefix);
    if (prefix.len == 0) return exc.throw(.runtime_error, "invalid split file: {s}", .{path});

    var i: c_int = 0;
    while (i < n_split) : (i += 1) {
        const n = mod.api.llama.llama_split_path(buf.ptr, buf.len, prefix.ptr, i, n_split);
        out.append(std.heap.c_allocator, std.heap.c_allocator.dupeSentinel(u8, buf[0..@intCast(n)], 0) catch oom()) catch oom();
    }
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
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Weight);
    std.testing.refAllDecls(Loader);
    std.testing.refAllDecls(Tn);
    std.testing.refAllDecls(BuftEntry);
    std.testing.refAllDecls(MappingRange);
}

test "a guessed file type carries the prefix and a stored one does not" {
    try std.testing.expectEqualStrings("(guessed) Q4_K - Medium", ftypeName(mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M | mod.impl.llama_c.LLAMA_FTYPE_GUESSED));
    try std.testing.expectEqualStrings("Q4_K - Medium", ftypeName(mod.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M));
    try std.testing.expectEqualStrings("unknown, may not work", ftypeName(999));
}

test "replace_all leaves an empty search alone and replaces every match" {
    var s: std.ArrayList(u8) = .empty;
    defer s.deinit(std.heap.c_allocator);
    try s.appendSlice(std.heap.c_allocator, "a\"b\"\\");
    mod.impl.replaceAll(&s, "", "x");
    try std.testing.expectEqualStrings("a\"b\"\\", s.items);
    mod.impl.replaceAll(&s, "\\", "\\\\");
    mod.impl.replaceAll(&s, "\"", "\\\"");
    try std.testing.expectEqualStrings("a\\\"b\\\"\\\\", s.items);
}

test "the block index is sscanf's" {
    try std.testing.expectEqual(@as(c_int, 12), blockOf("blk.12.attn_q.weight"));
    try std.testing.expectEqual(@as(c_int, -1), blockOf("output.weight"));
    try std.testing.expectEqual(@as(c_int, -3), blockOf("blk.-3.x"));
}

test "lazy_read decides by mode and size, and records only with a weight" {
    const ctx = mod.impl.llama_c.ggml_init(.{ .mem_size = mod.impl.llama_c.ggml_tensor_overhead() * 4, .mem_buffer = null, .no_alloc = true }).?;
    defer mod.impl.llama_c.ggml_free(ctx);
    const t = mod.impl.llama_c.ggml_new_tensor_2d(ctx, mod.impl.llama_c.GGML_TYPE_F32, 64, 16);
    _ = mod.impl.llama_c.ggml_set_name(t, "per_layer_token_embd.weight");
    const w: Weight = .{ .idx = 1, .offs = 4096, .tensor = t, .layer = -1 };

    var lazy: LazyRead = .{};
    defer lazy.deinit();
    try std.testing.expect(!lazy.add("per_layer_token_embd.weight", t, &w));
    lazy.mode = mod.impl.llama_c.LLAMA_LAZY_MODE_AUTO;
    // 4 KiB is far below the 4 GiB AUTO wants.
    try std.testing.expect(!lazy.add("per_layer_token_embd.weight", t, &w));
    lazy.mode = mod.impl.llama_c.LLAMA_LAZY_MODE_ON;
    // Asked without a weight: lazy, but nothing recorded.
    try std.testing.expect(lazy.add("per_layer_token_embd.weight", t, null));
    try std.testing.expect(!lazy.any());
    try std.testing.expect(!lazy.has(t));
    try std.testing.expect(lazy.add("per_layer_token_embd.weight", t, &w));
    try std.testing.expect(lazy.any());
    try std.testing.expect(lazy.has(t));
    try std.testing.expectEqualSlices([2]usize, &.{.{ 4096, 4096 + 64 * 16 * 4 }}, lazy.forFile(1));
    try std.testing.expectEqual(@as(usize, 0), lazy.forFile(0).len);
}
