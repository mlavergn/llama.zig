//! Compares `src/llama/context.zig` and everything a decode reaches --
//! the batch splitter, the memory modules, the graph builder and Qwen3.5's
//! graph -- with llama.cpp's `llama-context.cpp` and its callees.
//!
//! **Not a port.** The harness behind `testing/scripts/context-diff`. It loads one
//! model twice in one process, through the C++ in `libllama.a` and through
//! the port, and for every case runs the same script twice: once through
//! `llama.h`, once through the port's `api` functions of the same names.
//! Each side writes a transcript, and the two must be identical:
//!
//! - **everything logged**, from `llama_init_from_model` to `llama_free`
//!   -- the context's parameters, the fused-op resolution, the reserve's
//!   node and split counts, the compute buffer sizes, every error;
//! - **every graph node computed**, through `cb_eval`: its name, op, type,
//!   shape, strides, `op_params`, sources by name and op, and a hash of
//!   its data -- which also fixes the node order;
//! - every return value, every logit and embedding row's bits, the memory's
//!   positions per sequence after each step, and the perf counters that
//!   are not times.
//!
//! The script decodes a prompt, then greedy steps from its own logits, a
//! batch with every output, interleaved sequences, the memory API on them,
//! errors the C++ reports, and the same again after a clear, so the graph
//! is reused where the C++ reuses it.
//!
//! Usage: context_diff <model.gguf> [--quick] [--model <config>] [--case <substring>]
//!   [--case-exact <name>] [--skip-case <name>] [--list-cases]
//!   [--hadamard | --hadamard-tied] [--section-order <tyxz|zyxt>] [--target <model.gguf>]
//!
//! `moe-cache-cpu`, `moe-cache` with `moe_cache_cpu_share`
//! (`MOE_CACHE_CPU_SHARE`, default 0.5), explicit like `moe-cache`.
//!
//! The `moe-cache` and `host-experts` configurations run
//! only when named with `--model` (they need a MoE model; deepseek2-moe's
//! 64 experts exercise the LRU, `MOE_CACHE_SIZE` sets the budget);
//! `--hadamard` derives `prism.hadamard` metadata onto the model (version
//! 1, explicit signs, latent token embedding), `--hadamard-tied` the tied
//! version 2 without `output.weight`; `--section-order` sets the M-RoPE
//! section order; `--target` gives every context a target's context as
//! `ctx_other`.

const std = @import("std");
const input_tensor_order = @import("input_tensor_order.zig");
const llama = @import("llama");
const derive_hadamard = @import("derive_hadamard.zig");
const ggml = @import("ggml");
const reference = @import("ref.zig");

// The reference links against this harness's ggml.
comptime {
    _ = @import("ggml_api.zig");
}

/// The reference's side, for the functions that take a side as a namespace
/// (`A`, `S`, `MA`): its C functions by name, typed as the port declares them.
const Ref = struct {
    pub const llama_batch_ext_add_embd = reference.c("llama_batch_ext_add_embd");
    pub const llama_batch_ext_add_token = reference.c("llama_batch_ext_add_token");
    pub const llama_batch_ext_clear = reference.c("llama_batch_ext_clear");
    pub const llama_batch_ext_free = reference.c("llama_batch_ext_free");
    pub const llama_batch_ext_init = reference.c("llama_batch_ext_init");
    pub const llama_batch_ext_set_embd_state = reference.c("llama_batch_ext_set_embd_state");
    pub const llama_batch_ext_set_output_embd = reference.c("llama_batch_ext_set_output_embd");
    pub const llama_batch_ext_set_output_logits = reference.c("llama_batch_ext_set_output_logits");
    pub const llama_batch_ext_set_pos = reference.c("llama_batch_ext_set_pos");
    pub const llama_decode = reference.c("llama_decode");
    pub const llama_encode = reference.c("llama_encode");
    pub const llama_free = reference.c("llama_free");
    pub const llama_get_causal_attn = reference.c("llama_get_causal_attn");
    pub const llama_get_embeddings = reference.c("llama_get_embeddings");
    pub const llama_get_embeddings_ith = reference.c("llama_get_embeddings_ith");
    pub const llama_get_embeddings_nextn_rows = reference.c("llama_get_embeddings_nextn_rows");
    pub const llama_get_embeddings_seq = reference.c("llama_get_embeddings_seq");
    pub const llama_get_logits = reference.c("llama_get_logits");
    pub const llama_get_logits_ith = reference.c("llama_get_logits_ith");
    pub const llama_get_memory = reference.c("llama_get_memory");
    pub const llama_init_from_model = reference.c("llama_init_from_model");
    pub const llama_memory_can_shift = reference.c("llama_memory_can_shift");
    pub const llama_memory_clear = reference.c("llama_memory_clear");
    pub const llama_memory_seq_add = reference.c("llama_memory_seq_add");
    pub const llama_memory_seq_cp = reference.c("llama_memory_seq_cp");
    pub const llama_memory_seq_keep = reference.c("llama_memory_seq_keep");
    pub const llama_memory_seq_pos_max = reference.c("llama_memory_seq_pos_max");
    pub const llama_memory_seq_pos_min = reference.c("llama_memory_seq_pos_min");
    pub const llama_memory_seq_rm = reference.c("llama_memory_seq_rm");
    pub const llama_model_has_decoder = reference.c("llama_model_has_decoder");
    pub const llama_model_has_encoder = reference.c("llama_model_has_encoder");
    pub const llama_model_meta_val_str = reference.c("llama_model_meta_val_str");
    pub const llama_model_n_embd = reference.c("llama_model_n_embd");
    pub const llama_model_n_embd_inp = reference.c("llama_model_n_embd_inp");
    pub const llama_model_n_embd_out = reference.c("llama_model_n_embd_out");
    pub const llama_model_n_layer = reference.c("llama_model_n_layer");
    pub const llama_model_rope_type = reference.c("llama_model_rope_type");
    pub const llama_n_batch = reference.c("llama_n_batch");
    pub const llama_n_ctx = reference.c("llama_n_ctx");
    pub const llama_n_ctx_seq = reference.c("llama_n_ctx_seq");
    pub const llama_n_rs_seq = reference.c("llama_n_rs_seq");
    pub const llama_n_seq_max = reference.c("llama_n_seq_max");
    pub const llama_n_threads = reference.c("llama_n_threads");
    pub const llama_n_threads_batch = reference.c("llama_n_threads_batch");
    pub const llama_n_ubatch = reference.c("llama_n_ubatch");
    pub const llama_perf_context = reference.c("llama_perf_context");
    pub const llama_pooling_type = reference.c("llama_pooling_type");
    pub const llama_process = reference.c("llama_process");
    pub const llama_set_causal_attn = reference.c("llama_set_causal_attn");
    pub const llama_set_ctx_state_src = reference.c("llama_set_ctx_state_src");
    pub const llama_set_embeddings = reference.c("llama_set_embeddings");
    pub const llama_set_embeddings_nextn = reference.c("llama_set_embeddings_nextn");
    pub const llama_set_embeddings_nextn_dev = reference.c("llama_set_embeddings_nextn_dev");
    pub const llama_set_embeddings_nextn_rows = reference.c("llama_set_embeddings_nextn_rows");
    pub const llama_state_get_data = reference.c("llama_state_get_data");
    pub const llama_state_get_size = reference.c("llama_state_get_size");
    pub const llama_state_load_file = reference.c("llama_state_load_file");
    pub const llama_state_save_file = reference.c("llama_state_save_file");
    pub const llama_state_seq_get_data = reference.c("llama_state_seq_get_data");
    pub const llama_state_seq_get_data_ext = reference.c("llama_state_seq_get_data_ext");
    pub const llama_state_seq_get_size = reference.c("llama_state_seq_get_size");
    pub const llama_state_seq_get_size_ext = reference.c("llama_state_seq_get_size_ext");
    pub const llama_state_seq_load_file = reference.c("llama_state_seq_load_file");
    pub const llama_state_seq_save_file = reference.c("llama_state_seq_save_file");
    pub const llama_state_seq_set_data = reference.c("llama_state_seq_set_data");
    pub const llama_state_seq_set_data_ext = reference.c("llama_state_seq_set_data_ext");
    pub const llama_state_set_data = reference.c("llama_state_set_data");
};

/// `llama_batch_ext_set_pool_span`, `llama_batch_ext_set_pool_span_type`
/// and `llama_get_embeddings_pool_span` in `llama-ref.o`, which
/// `llama-ext.h` declares with C++ linkage: the names are `nm`'s (the enum
/// is passed as its `unsigned int`).
extern fn _Z29llama_batch_ext_set_pool_spanP15llama_batch_extii(b: ?*llama.api.types.llama_batch_ext, idx: i32, span: i32) bool;
extern fn _Z34llama_batch_ext_set_pool_span_typeP15llama_batch_exti20llama_pool_span_type(b: ?*llama.api.types.llama_batch_ext, span: i32, ty: c_uint) bool;
extern fn _Z30llama_get_embeddings_pool_spanP13llama_contexti(ctx: ?*llama.api.types.llama_context, span: i32) ?[*]f32;

/// `llama_model_set_attn_rot` and `llama_memory_get_buffers` in
/// `llama-ref.o`, both `llama-ext.h`'s, so C++ linkage: the names are
/// `nm`'s. The second returns a `std::vector<ggml_backend_buffer_t>`, which
/// the aarch64 and x86_64 ABIs return through a hidden pointer as they
/// return any 24-byte struct; its storage is freed with `operator delete`.
extern fn _Z24llama_model_set_attn_rotP11llama_modelb(model: ?*llama.api.types.llama_model, value: bool) void;
const StdVector = extern struct { begin: [*c]ggml.backend.ggml_backend_buffer_t, end: [*c]ggml.backend.ggml_backend_buffer_t, cap: [*c]ggml.backend.ggml_backend_buffer_t };
extern fn _Z24llama_memory_get_buffersP14llama_memory_i(mem: llama.api.types.llama_memory_t) StdVector;
extern fn _ZdlPv(p: ?*anyopaque) void;
// The NextN, layer input and embedding row entry points are in
// `llama.h`, so the reference's are `c.*`.

/// The architectures whose graph records its layers' inputs, the ones a
/// `llama_set_embeddings_layer_inp` request does not abort on: every
/// `res->t_layer_inp` in upstream's `src/models/`.
const layer_inp_archs = [_][]const u8{ "bailingmoe3", "deepseek4", "deepseek41", "flint", "gemma4", "granite", "granite_swa", "granitemoe", "granitehybrid", "graniteswitch", "hunyuan_vl", "k2-horizon", "lfm2", "llama", "maion-coder", "mimo2", "minicpm", "minimax-m2", "minimax-01", "muse-glimmer", "muse-spark", "nanbeige", "nemotron_h", "gpt-oss", "qwen3", "qwen35", "qwen35moe", "qwen3moe", "qwen3next", "qwen4exp", "sensenova_u1" };

/// Both sides' `llama_memory_get_buffers`, as the buffer names and sizes
/// in the order returned -- which is the buffers' address order, so only
/// a count and a sorted multiset are compared.
fn noteMemoryBuffers(comptime A: type, mem: llama.api.types.llama_memory_t) void {
    if (mem == null) return;
    var names: std.ArrayList([]const u8) = .empty;
    defer {
        for (names.items) |n| std.heap.c_allocator.free(n);
        names.deinit(std.heap.c_allocator);
    }
    if (A == Ref) {
        const v = _Z24llama_memory_get_buffersP14llama_memory_i(mem);
        const n: usize = (@intFromPtr(v.end) - @intFromPtr(v.begin)) / @sizeOf(ggml.backend.ggml_backend_buffer_t);
        for (0..n) |i| names.append(std.heap.c_allocator, std.fmt.allocPrint(std.heap.c_allocator, "{s}:{d}", .{ std.mem.span(reference.c("ggml_backend_buffer_name")(v.begin[i])), reference.c("ggml_backend_buffer_get_size")(v.begin[i]) }) catch unreachable) catch unreachable;
        if (v.begin != null) _ZdlPv(@ptrCast(v.begin));
    } else {
        const bufs = llama.api.context.llama_memory_get_buffers(mem, std.heap.c_allocator) catch unreachable;
        defer std.heap.c_allocator.free(bufs);
        for (bufs) |buf| names.append(std.heap.c_allocator, std.fmt.allocPrint(std.heap.c_allocator, "{s}:{d}", .{ std.mem.span(reference.c("ggml_backend_buffer_name")(buf)), reference.c("ggml_backend_buffer_get_size")(buf) }) catch unreachable) catch unreachable;
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    note("memory buffers {d}", .{names.items.len});
    for (names.items) |n| note("  buffer {s}", .{n});
}

var checks: usize = 0;
var failures: usize = 0;

// -----------------------------------------------------------------------------
// The transcript

var rec: ?*std.ArrayList(u8) = null;
var hash_nodes = true;
var n_nodes_seen: usize = 0;

/// CONTEXT_DIFF_LIVE=1 echoes the port's transcript to stderr as it is
/// written, to find where a crashing run stopped.
var live = false;
var stream_out = false;

fn flushStream() void {
    if (!stream_out) return;
    const r = rec orelse return;
    _ = std.c.write(1, r.items.ptr, r.items.len);
    r.clearRetainingCapacity();
}

fn note(comptime fmt: []const u8, args: anytype) void {
    if (live and std.mem.eql(u8, side, "port")) std.debug.print(fmt ++ "\n", args);
    const r = rec orelse return;
    r.print(std.heap.c_allocator, fmt ++ "\n", args) catch unreachable;
    flushStream();
}

fn logCb(level: ggml.types.ggml_log_level, text: [*c]const u8, _: ?*anyopaque) callconv(.c) void {
    const r = rec orelse return;
    // A warning level is recorded, which the text alone cannot show.
    if (level == ggml.types.GGML_LOG_LEVEL_WARN) r.appendSlice(std.heap.c_allocator, "[W] ") catch unreachable;
    r.appendSlice(std.heap.c_allocator, std.mem.span(@as([*:0]const u8, @ptrCast(text)))) catch unreachable;
}

fn hashBytes(p: [*]const u8, n: usize) u64 {
    return std.hash.Wyhash.hash(0, p[0..n]);
}

var scratch: std.ArrayList(u8) = .empty;

/// The bytes of a node's output that its op writes: all of them, except
/// for GATED_DELTA_NET with more snapshot slots than tokens. That op keeps
/// K state snapshots after its attention rows, and token t writes slot
/// n_tokens - 1 - t, so "when n_tokens < K only slots 0..n_tokens-1 are
/// written; older slots are caller-owned" -- upstream's
/// `ggml_compute_forward_gated_delta_net_one_chunk` (ops.cpp:11135
/// @cd959bae9). The rest is the allocator's leftovers. A one-token decode
/// under `n_rs_seq 4` hashed them, and on the GB10 the port then differed
/// from itself run to run while every node that reads the output matched.
/// Only the written prefix is hashed.
fn writtenBytes(t: *const ggml.types.ggml_tensor) usize {
    const n = reference.c("ggml_nbytes")(t);
    // SSM_SCAN's result is `y` then K state snapshots, snapshot-major
    // (ggml.c:5729 @171527522), of which a ubatch shorter than K writes only
    // the first min(n_seq_tokens, K) -- mamba-base.cpp:255's `n_written`.
    // The rest is unwritten, so on the CPU it differs run to run.
    if (t.op == ggml.types.GGML_OP_SSM_SCAN) {
        const k: i64 = t.op_params[0];
        const s: *const ggml.types.ggml_tensor = t.src[0];
        const x: *const ggml.types.ggml_tensor = t.src[1];
        const ids: *const ggml.types.ggml_tensor = t.src[6];
        const n_seq_tokens = x.ne[2];
        if (k <= 1 or n_seq_tokens >= k) return n;
        const elems = reference.c("ggml_nelements")(x) + n_seq_tokens * s.ne[0] * s.ne[1] * s.ne[2] * ids.ne[0];
        return @intCast(elems * @sizeOf(f32));
    }
    if (t.op != ggml.types.GGML_OP_GATED_DELTA_NET) return n;
    const k: i64 = t.op_params[0];
    const v: *const ggml.types.ggml_tensor = t.src[2];
    const s_v = v.ne[0];
    const h = v.ne[1];
    const n_tokens = v.ne[2];
    const n_seqs = v.ne[3];
    if (k <= 1 or n_tokens >= k) return n;
    const elems = s_v * h * n_tokens * n_seqs + n_tokens * s_v * s_v * h * n_seqs;
    return @intCast(elems * @sizeOf(f32));
}

/// SET_ROWS writes only the rows `src[1]` names, into a destination that is
/// usually a whole buffer: a KV cache, which is cleared when it is made, or
/// the layer-input device buffer, which is not (see `nodeCb`).
/// So hash each written row, in the order upstream's loop writes them, with
/// its index value folded in -- a row written to the wrong place still
/// differs. The indexing is upstream's
/// `ggml_compute_forward_set_rows_impl` (ops.cpp:5430 @cd959bae9).
fn setRowsHash(t: *const ggml.types.ggml_tensor) u64 {
    const src0: *const ggml.types.ggml_tensor = t.src[0];
    const src1: *const ggml.types.ggml_tensor = t.src[1];
    const rs = reference.c("ggml_row_size")(t.type, t.ne[0]);
    scratch.resize(std.heap.c_allocator, rs) catch unreachable;
    var h = std.hash.Wyhash.init(0);
    var j03: i64 = 0;
    while (j03 < src0.ne[3]) : (j03 += 1) {
        var j02: i64 = 0;
        while (j02 < src0.ne[2]) : (j02 += 1) {
            var i: i64 = 0;
            while (i < src0.ne[1]) : (i += 1) {
                const off1 = @as(usize, @intCast(i)) * src1.nb[0] +
                    @as(usize, @intCast(@mod(j02, src1.ne[1]))) * src1.nb[1] +
                    @as(usize, @intCast(@mod(j03, src1.ne[2]))) * src1.nb[2];
                var j1: i64 = 0;
                if (src1.type == ggml.types.GGML_TYPE_I64) {
                    reference.c("ggml_backend_tensor_get")(src1, &j1, off1, 8);
                } else {
                    var v: i32 = 0;
                    reference.c("ggml_backend_tensor_get")(src1, &v, off1, 4);
                    j1 = v;
                }
                h.update(std.mem.asBytes(&j1));
                if (j1 < 0 or j1 >= t.ne[1]) continue;
                const off = @as(usize, @intCast(j1)) * t.nb[1] + @as(usize, @intCast(j02)) * t.nb[2] + @as(usize, @intCast(j03)) * t.nb[3];
                reference.c("ggml_backend_tensor_get")(t, scratch.items.ptr, off, rs);
                h.update(scratch.items[0..rs]);
            }
        }
    }
    return h.final();
}

fn tensorHash(t: *const ggml.types.ggml_tensor) u64 {
    if (t.op == ggml.types.GGML_OP_SET_ROWS) return setRowsHash(t);
    const n = writtenBytes(t);
    scratch.resize(std.heap.c_allocator, n) catch unreachable;
    reference.c("ggml_backend_tensor_get")(t, scratch.items.ptr, 0, n);
    return hashBytes(scratch.items.ptr, n);
}

fn nodeCb(t: [*c]ggml.types.ggml_tensor, ask: bool, _: ?*anyopaque) callconv(.c) bool {
    // Without hashing, each node's structure is recorded when the scheduler
    // asks, and declining keeps the graph whole.
    if (ask and hash_nodes) return true;
    const node: *ggml.types.ggml_tensor = t;
    n_nodes_seen += 1;
    const r = rec orelse return hash_nodes;
    r.print(std.heap.c_allocator, "node {s} {s} {s} [{d},{d},{d},{d}] [{d},{d},{d},{d}] p", .{
        std.mem.sliceTo(&node.name, 0),
        reference.c("ggml_op_desc")(node),
        reference.c("ggml_type_name")(node.type),
        node.ne[0],
        node.ne[1],
        node.ne[2],
        node.ne[3],
        node.nb[0],
        node.nb[1],
        node.nb[2],
        node.nb[3],
    }) catch unreachable;
    for (node.op_params) |w| r.print(std.heap.c_allocator, " {x}", .{@as(u32, @bitCast(w))}) catch unreachable;
    r.appendSlice(std.heap.c_allocator, " src") catch unreachable;
    for (node.src) |s| {
        if (s == null) continue;
        const src: *ggml.types.ggml_tensor = s;
        r.print(std.heap.c_allocator, " {s}:{s}", .{ std.mem.sliceTo(&src.name, 0), reference.c("ggml_op_desc")(src) }) catch unreachable;
    }
    if (node.view_src != null) {
        const v: *ggml.types.ggml_tensor = node.view_src;
        r.print(std.heap.c_allocator, " view {s}+{d}", .{ std.mem.sliceTo(&v.name, 0), node.view_offs }) catch unreachable;
    }
    if (ask) {
        r.print(std.heap.c_allocator, " flags {x}\n", .{node.flags}) catch unreachable;
        flushStream();
        return false;
    }
    // A node without GGML_TENSOR_FLAG_COMPUTE -- an unselected branch of
    // `ggml_build_forward_select`, such as the mixed-batch input when
    // the ubatch is not mixed -- is skipped by every backend (ggml-cpu.c:3137,
    // ggml-metal-ops.cpp:218 @cd959bae9): its bytes are the allocator's
    // leftovers on either side. The flags above are compared, so a node one
    // side computes and the other does not still differs.
    if ((node.flags & ggml.types.GGML_TENSOR_FLAG_COMPUTE) == 0) {
        r.print(std.heap.c_allocator, " flags {x} h -\n", .{node.flags}) catch unreachable;
        return true;
    }
    // An op that computes nothing (`ggml_op_is_empty`, ggml-impl.h) writes
    // no bytes: its data is whatever its source holds, which the node that
    // wrote it already hashed -- or, before anything has, the allocator's
    // leftovers. The layer-input device buffer is allocated without a
    // clear, by `layer_inp_dev_alloc` (llama-context.cpp:1481 @cd959bae9),
    // and read through a VIEW before its SET_ROWS, so on the GB10's CPU the reference differed from
    // itself run to run on `bailingmoe3-moe`'s "layer inputs, device".
    switch (node.op) {
        ggml.types.GGML_OP_NONE, ggml.types.GGML_OP_RESHAPE, ggml.types.GGML_OP_VIEW, ggml.types.GGML_OP_PERMUTE, ggml.types.GGML_OP_TRANSPOSE => {
            r.print(std.heap.c_allocator, " flags {x} h view\n", .{node.flags}) catch unreachable;
            return true;
        },
        else => {},
    }
    r.print(std.heap.c_allocator, " flags {x} h {x}\n", .{ node.flags, tensorHash(node) }) catch unreachable;
    return true;
}

/// Lines whose figures move with time or with what the process has
/// allocated, and not with what either side computed.
fn normalize(log: []const u8) std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, log, '\n');
    var first = true;
    while (lines.next()) |line| {
        // Metal compiles a pipeline the first time anything in the
        // process uses it, which is whichever side ran first.
        if (std.mem.startsWith(u8, line, "ggml_metal_library_compile_pipeline:")) continue;
        if (!first) out.append(std.heap.c_allocator, '\n') catch unreachable;
        first = false;
        if (std.mem.find(u8, line, "reserve took ")) |at| {
            out.appendSlice(std.heap.c_allocator, line[0 .. at + "reserve took ".len]) catch unreachable;
            out.appendSlice(std.heap.c_allocator, "N ms") catch unreachable;
            if (std.mem.find(u8, line, ", sched copies")) |rest| out.appendSlice(std.heap.c_allocator, line[rest..]) catch unreachable;
            continue;
        }
        if (std.mem.find(u8, line, "available_memory_kb: ")) |at| {
            // CUDA on a unified-memory device reads the system's free
            // memory from /proc/meminfo, which moves between any two reads.
            out.appendSlice(std.heap.c_allocator, line[0 .. at + "available_memory_kb: ".len]) catch unreachable;
            out.appendSlice(std.heap.c_allocator, "N") catch unreachable;
            continue;
        }
        if (std.mem.find(u8, line, " MiB free")) |end| {
            // A device's free memory moves with what the process holds.
            var start = end;
            while (start > 0 and std.ascii.isDigit(line[start - 1])) start -= 1;
            out.appendSlice(std.heap.c_allocator, line[0..start]) catch unreachable;
            out.appendSlice(std.heap.c_allocator, "N") catch unreachable;
            out.appendSlice(std.heap.c_allocator, line[end..]) catch unreachable;
            continue;
        }
        if (std.mem.startsWith(u8, line, "ggml_metal_log_allocated_size:")) {
            if (std.mem.findScalar(u8, line, '(')) |open| {
                out.appendSlice(std.heap.c_allocator, line[0..open]) catch unreachable;
                out.appendSlice(std.heap.c_allocator, "(N)") catch unreachable;
                continue;
            }
        }
        out.appendSlice(std.heap.c_allocator, line) catch unreachable;
    }
    const sorted = input_tensor_order.sortRuns(std.heap.c_allocator, out.items);
    out.deinit(std.heap.c_allocator);
    return sorted;
}

fn firstDiff(name: []const u8, a: []const u8, b: []const u8) bool {
    var ia = std.mem.splitScalar(u8, a, '\n');
    var ib = std.mem.splitScalar(u8, b, '\n');
    var line: usize = 1;
    while (true) : (line += 1) {
        const la = ia.next();
        const lb = ib.next();
        if (la == null and lb == null) return true;
        checks += 1;
        if (la == null or lb == null or !std.mem.eql(u8, la.?, lb.?)) {
            failures += 1;
            std.debug.print("FAIL {s}: transcript line {d}:\n    ref  '{s}'\n    port '{s}'\n", .{ name, line, la orelse "<end>", lb orelse "<end>" });
            return false;
        }
    }
}

// -----------------------------------------------------------------------------
// The script

const Case = struct {
    name: []const u8,
    edit: *const fn (*llama.api.types.llama_context_params) void,
    /// The memory API and the interleaved sequences need n_seq_max >= 2.
    multi_seq: bool = false,
    /// Whether the C++ itself runs it under `LLAMA_SPLIT_MODE_TENSOR`.
    /// With the KV cache on the host the meta backend asserts on the
    /// attention's split axes (ggml-backend-meta.cpp:826).
    tensor_ok: bool = true,
    /// Whether the C++ itself runs it on a model without memory -- an
    /// encoder, an embedding or a diffusion model -- whose decode is an
    /// encode: that asserts the batch fits one ubatch
    /// (llama-context.cpp:1426) and that no output limit is below it
    /// (llama-context.cpp:2189).
    memoryless_ok: bool = true,
    /// Asks for every layer's input (`llama_set_embeddings_layer_inp`,
    /// DSpark's target features, `res->t_layer_inp`) and compares them after
    /// the prompt. Only on `layer_inp_archs`: on the others the C++ asserts.
    layer_inp: bool = false,
    /// With `layer_inp`: the layer inputs go to the context's layer
    /// input device buffer (`llama_set_embeddings_layer_inp_dev`), written by
    /// `set_rows` nodes the node hashes see, and are not read back.
    layer_inp_dev: bool = false,
    /// With `layer_inp`: ask for at most this many layers' inputs, the
    /// first ones. Under `LLAMA_SPLIT_MODE_TENSOR` the device buffer is a
    /// one-tensor meta buffer, whose per-tensor view headroom is 16
    /// (ggml-backend-meta.cpp:1810 @cd959bae9), and `build_layer_inp_dev`
    /// makes one view of it per layer: every layer of Qwen3.5 (24) makes
    /// the meta backend assert in the C++ itself.
    layer_inp_max: u32 = std.math.maxInt(u32),
    /// Turns the KV cache's attention rotation off on the model before the
    /// context is made, through `llama_model_set_attn_rot`, and
    /// back on after.
    attn_rot_off: bool = false,
    /// Runs `sharedHistory` instead of the script.
    shared_history: bool = false,
    /// Only when named exactly: the script means nothing on most models.
    explicit: bool = false,
};

const prompt_text = "The quick brown fox jumps over the lazy dog. In 1492, Columbus sailed the ocean blue; the capital of France is";

fn argmax(row: [*]const f32, n: usize) i32 {
    var best: usize = 0;
    for (1..n) |i| {
        if (row[i] > row[best]) best = i;
    }
    return @intCast(best);
}

fn batchAdd(b: *llama.api.types.llama_batch, tok: i32, pos: i32, seqs: []const i32, logits: bool) void {
    const i: usize = @intCast(b.n_tokens);
    b.token[i] = tok;
    b.pos[i] = pos;
    b.n_seq_id[i] = @intCast(seqs.len);
    for (seqs, 0..) |s, k| b.seq_id[i][k] = s;
    b.logits[i] = @intFromBool(logits);
    b.n_tokens += 1;
}

// The speculative drafts, eagle3 and DFlash. `has_encoder` is true for
// them, but their encoder reads the target model's features as embeddings,
// not tokens, so the T5 encode below would hand both sides a token batch for
// an embedding input and crash both -- which compared nothing, and read as
// matching crashes. They are driven the way `common/speculative.cpp` drives
// them instead: an embedding batch of n_embd_inp_enc features encoded first;
// eagle3's decoder batches carry the g embeddings beside the tokens; and a
// DFlash round ends by injecting target features into the cache -- the
// raw n_embd_inp_enc-wide ones, which the decoder fuses -- and
// decoding a token over them. A DFlash draft without `fc.weight`, whose
// layers each mix the target features themselves (Inkling2's DSpark,
// `build_inject_ctx_mix`, models/dflash.cpp:390 @171527522), is not encoded:
// its encoder graph would multiply by the missing fc on both sides, and
// common/speculative.cpp only injects.
var model_path: [:0]const u8 = "";
const DraftKind = enum { none, eagle3, dflash };
const Draft = struct { kind: DraftKind = .none, n_enc: usize = 0, n_embd: usize = 0, encodes: bool = true };

fn metaStr(comptime MA: type, model: ?*llama.api.types.llama_model, key: [*:0]const u8, buf: []u8) []const u8 {
    const n = MA.llama_model_meta_val_str(@ptrCast(model), key, buf.ptr, buf.len);
    if (n < 0) return "";
    return buf[0..@min(@as(usize, @intCast(n)), buf.len - 1)];
}

fn draftOf(comptime MA: type, model: ?*llama.api.types.llama_model) Draft {
    var buf: [256]u8 = undefined;
    const arch = metaStr(MA, model, "general.architecture", &buf);
    const n_embd: usize = @intCast(MA.llama_model_n_embd(@ptrCast(model)));
    if (std.mem.eql(u8, arch, "eagle3")) {
        const v = metaStr(MA, model, "eagle3.target_hidden_size", &buf);
        const h = std.fmt.parseInt(usize, v, 10) catch 0;
        return .{ .kind = .eagle3, .n_enc = 3 * h, .n_embd = n_embd };
    }
    if (std.mem.eql(u8, arch, "dflash")) {
        // Arrays are not in the model's string metadata, so the target
        // layer count is read from the file.
        const g = reference.c("gguf_init_from_file")(model_path.ptr, .{ .no_alloc = true, .ctx = null }) orelse return .{};
        defer reference.c("gguf_free")(g);
        const k = reference.c("gguf_find_key")(g, "dflash.target_layers");
        if (k < 0) return .{};
        const n: usize = reference.c("gguf_get_arr_n")(g, k);
        const encodes = reference.c("gguf_find_tensor")(g, "fc.weight") >= 0;
        return .{ .kind = .dflash, .n_enc = n * n_embd, .n_embd = n_embd, .encodes = encodes };
    }
    return .{};
}

/// Deterministic features: small, varied, the same on both sides.
fn fillFeatures(dst: []f32, salt: usize) void {
    for (dst, 0..) |*v, i| {
        const x: f32 = @floatFromInt((i * 2654435761 + salt * 40503) % 2003);
        v.* = (x - 1001.0) / 1001.0;
    }
}

fn draftBatch(n: usize, width: usize, pos0: i32, logits: bool, salt: usize) llama.api.types.llama_batch {
    var eb = reference.c("llama_batch_init")(@intCast(n), @intCast(width), 1);
    eb.n_tokens = @intCast(n);
    fillFeatures(eb.embd[0 .. n * width], salt);
    for (0..n) |i| {
        eb.pos[i] = pos0 + @as(i32, @intCast(i));
        eb.n_seq_id[i] = 1;
        eb.seq_id[i][0] = 0;
        eb.logits[i] = @intFromBool(logits);
    }
    return eb;
}

fn layerInpArch(arch: []const u8) bool {
    for (layer_inp_archs) |a| {
        if (std.mem.eql(u8, a, arch)) return true;
    }
    return false;
}

/// DeepSeek-V4.1's Engram hashes the n-gram ending at each token, so
/// `dsv41_shared_history_ok` refuses a token shared by sequences that disagree
/// on its predecessors, in the cache or in the batch, and lets those that
/// agree through. No other case decodes a token with two sequences over
/// diverged histories.
fn sharedHistory(comptime A: type, ctx: ?*llama.api.types.llama_context, t: []const i32) void {
    const Row = struct { tok: i32, pos: i32, seqs: []const i32 };
    const S = struct {
        fn decode(what: []const u8, x: ?*llama.api.types.llama_context, rows: []const Row) void {
            var b = reference.c("llama_batch_init")(@intCast(rows.len), 0, 2);
            defer reference.c("llama_batch_free")(b);
            b.n_tokens = @intCast(rows.len);
            for (rows, 0..) |r, i| {
                b.token[i] = r.tok;
                b.pos[i] = r.pos;
                b.n_seq_id[i] = @intCast(r.seqs.len);
                for (r.seqs, 0..) |sq, j| b.seq_id[i][j] = sq;
                b.logits[i] = @intFromBool(i + 1 == rows.len);
            }
            note("{s}: {d}", .{ what, A.llama_decode(x, b) });
        }
    };
    const s0 = &[_]i32{0};
    const s1 = &[_]i32{1};
    const both = &[_]i32{ 0, 1 };
    S.decode("seq 0", ctx, &.{ .{ .tok = t[0], .pos = 0, .seqs = s0 }, .{ .tok = t[1], .pos = 1, .seqs = s0 }, .{ .tok = t[2], .pos = 2, .seqs = s0 } });
    S.decode("seq 1", ctx, &.{ .{ .tok = t[3], .pos = 0, .seqs = s1 }, .{ .tok = t[4], .pos = 1, .seqs = s1 }, .{ .tok = t[5], .pos = 2, .seqs = s1 } });
    S.decode("cached histories differ", ctx, &.{.{ .tok = t[6], .pos = 3, .seqs = both }});
    S.decode("batch histories differ", ctx, &.{ .{ .tok = t[6], .pos = 3, .seqs = s0 }, .{ .tok = t[7], .pos = 3, .seqs = s1 }, .{ .tok = t[8], .pos = 4, .seqs = both } });
    A.llama_memory_clear(A.llama_get_memory(ctx), true);
    S.decode("shared prompt", ctx, &.{ .{ .tok = t[0], .pos = 0, .seqs = both }, .{ .tok = t[1], .pos = 1, .seqs = both }, .{ .tok = t[2], .pos = 2, .seqs = both } });
    S.decode("cached histories agree", ctx, &.{.{ .tok = t[3], .pos = 3, .seqs = both }});
    S.decode("batch histories agree", ctx, &.{ .{ .tok = t[4], .pos = 4, .seqs = s0 }, .{ .tok = t[4], .pos = 4, .seqs = s1 }, .{ .tok = t[5], .pos = 5, .seqs = both } });
}

/// Whether the model configuration under test has `no_alloc` set.
var model_no_alloc = false;

/// The architectures whose token embeddings upstream cannot read back:
/// DeepSeek V4 and Qwen4-Exp declare their output embedding
/// `dsv4_hc_mult * n_embd` wide (models/deepseek4.cpp:45 @cd959bae9,
/// models/qwen4exp.cpp:54 @cd959bae9) while the `t_embd` their graph returns
/// is `result_norm`, `n_embd` wide, so `llama_context::decode`'s extraction
/// reads past it and `ggml_backend_tensor_get_async` aborts (ggml-backend.cpp:479
/// @cd959bae9) -- in upstream alone, on upstream's own ggml, because of
/// the embeddings toggle below. The script skips only that toggle on
/// them, so the rest of every case still runs on these fixtures.
const embd_out_wider_archs = [_][]const u8{ "deepseek4", "qwen4exp" };
var embd_out_wider = false;

/// The architectures whose memory is `llama_kv_cache_dsv4`
/// (llama-model.cpp:3174 @cd959bae9). It keeps one raw KV stream per
/// sequence (llama-kv-cache-dsv4.cpp:1259 @cd959bae9), so with more than one
/// sequence its `seq_to_stream` holds exactly `n_seq_max` entries, and
/// `state_write` (llama-kv-cache-dsv4.cpp:1728 @cd959bae9) hands any other id
/// to `seq_pos_max`, which asserts (llama-kv-cache.cpp:735 @cd959bae9) -- in
/// upstream alone, where the other memories answer an out-of-range sequence
/// with an empty state. `saveState` leaves its `seq 3` probe out there.
const dsv4_cache_archs = [_][]const u8{ "deepseek4", "deepseek41" };
var dsv4_cache = false;

extern fn context_ref_breakdown(ctx: ?*const llama.api.types.llama_context, bufts: [*]ggml.backend.ggml_backend_buffer_type_t, sizes: [*]usize, cap: usize) usize;

/// `llama_get_memory_breakdown`, by buffer type name, which unlike the
/// `std::map`'s pointer keys is the same on both sides.
fn noteBreakdown(comptime A: type, ctx: ?*llama.api.types.llama_context) void {
    const Row = struct {
        name: []const u8,
        v: [3]usize,
        fn less(_: void, a: @This(), b: @This()) bool {
            return std.mem.lessThan(u8, a.name, b.name);
        }
    };
    var rows: [16]Row = undefined;
    var n: usize = 0;
    if (A == Ref) {
        var bufts: [16]ggml.backend.ggml_backend_buffer_type_t = undefined;
        var sizes: [48]usize = undefined;
        n = context_ref_breakdown(ctx, &bufts, &sizes, 16);
        for (0..n) |i| rows[i] = .{ .name = std.mem.span(reference.c("ggml_backend_buft_name")(bufts[i])), .v = sizes[3 * i ..][0..3].* };
    } else {
        const mb = llama.api.context.llama_get_memory_breakdown(ctx, std.heap.c_allocator) catch unreachable;
        defer std.heap.c_allocator.free(mb);
        n = mb.len;
        for (mb, 0..) |e, i| rows[i] = .{ .name = std.mem.span(reference.c("ggml_backend_buft_name")(e.buft)), .v = .{ e.model, e.context, e.compute } };
    }
    std.mem.sort(Row, rows[0..n], {}, Row.less);
    note("memory breakdown: {d} buffer types", .{n});
    for (rows[0..n]) |r| note("  {s}: model {d} context {d} compute {d}", .{ r.name, r.v[0], r.v[1], r.v[2] });
}

/// Run the script through `A`, which is `c` (the C++) or `api` (the port).
/// Whether the model configuration being run is `LLAMA_SPLIT_MODE_TENSOR`:
/// there the C++'s `llama_context::output_embd_spans` reads each span's
/// row at an offset, which the meta backend's `get_tensor_async` refuses
/// (ggml-backend-meta.cpp:2148 @1579b0254, `GGML_ASSERT(offset == 0)`), so a
/// pooled-span decode aborts in upstream itself: the ext batch then carries
/// no spans.
var split_tensor = false;

fn script(comptime A: type, comptime S: type, model: ?*llama.api.types.llama_model, cs: Case, tokens: []const i32, n_vocab: usize, n_embd: usize) void {
    var params = reference.c("llama_context_default_params")();
    params.cb_eval = nodeCb;
    params.cb_eval_user_data = null;
    params.no_perf = true;
    cs.edit(&params);
    if (model_ctx_edit) |e| e(&params);

    // `--target`: a target model's context as `ctx_other`, which a DFlash
    // draft without its own output head reads its head from (#30111).
    const target_model: ?*llama.api.types.llama_model = if (A == Ref) target_ref else @ptrCast(target_port);
    var target_ctx: ?*llama.api.types.llama_context = null;
    if (target_model) |tm| {
        var tp = reference.c("llama_context_default_params")();
        tp.n_ctx = 512;
        target_ctx = A.llama_init_from_model(tm, tp);
        note("target context: {}", .{target_ctx != null});
        params.ctx_other = target_ctx;
    }
    defer if (target_ctx) |tc| A.llama_free(tc);

    if (cs.attn_rot_off) {
        if (A == Ref) _Z24llama_model_set_attn_rotP11llama_modelb(model, false) else llama.api.model.llama_model_set_attn_rot(model, false);
    }
    defer if (cs.attn_rot_off) {
        if (A == Ref) _Z24llama_model_set_attn_rotP11llama_modelb(model, true) else llama.api.model.llama_model_set_attn_rot(model, true);
    };

    const ctx = A.llama_init_from_model(model, params) orelse {
        note("init failed", .{});
        return;
    };
    defer A.llama_free(ctx);

    note("n_ctx {d} n_ctx_seq {d} n_batch {d} n_ubatch {d} n_seq_max {d} n_rs_seq {d} pooling {d} threads {d}/{d}", .{
        A.llama_n_ctx(ctx),           A.llama_n_ctx_seq(ctx), A.llama_n_batch(ctx),      A.llama_n_ubatch(ctx),
        A.llama_n_seq_max(ctx),       A.llama_n_rs_seq(ctx),  A.llama_pooling_type(ctx), A.llama_n_threads(ctx),
        A.llama_n_threads_batch(ctx),
    });
    const mem = A.llama_get_memory(ctx);
    note("memory {} can_shift {}", .{ mem != null, A.llama_memory_can_shift(mem) });

    // A model with `no_alloc` has no tensor data to decode with; what
    // its memories report is the point.
    if (model_no_alloc) {
        noteBreakdown(A, ctx);
        return;
    }
    if (cs.shared_history) {
        sharedHistory(A, ctx, tokens);
        return;
    }

    const MAl = if (A == Ref) Ref else llama.api.model;
    const n_layer_inp: u32 = if (cs.layer_inp) @min(cs.layer_inp_max, @as(u32, @intCast(MAl.llama_model_n_layer(@ptrCast(model))))) else 0;
    const n_embd_row: usize = @intCast(MAl.llama_model_n_embd(@ptrCast(model)));
    for (0..n_layer_inp) |lid| {
        if (A == Ref) reference.c("llama_set_embeddings_layer_inp")(ctx, @intCast(lid), true) else llama.api.context.llama_set_embeddings_layer_inp(ctx, @intCast(lid), true);
    }
    if (cs.layer_inp_dev) {
        if (A == Ref) reference.c("llama_set_embeddings_layer_inp_dev")(ctx, true) else llama.api.context.llama_set_embeddings_layer_inp_dev(ctx, true);
    }

    const embeddings = params.embeddings;
    const pooled = embeddings and A.llama_pooling_type(ctx) != llama.api.types.LLAMA_POOLING_TYPE_NONE;
    const n_batch: usize = A.llama_n_batch(ctx);
    var b = reference.c("llama_batch_init")(@intCast(@max(n_batch, tokens.len + 8)), 0, 4);
    defer reference.c("llama_batch_free")(b);

    const MAd = if (A == Ref) Ref else llama.api.model;
    const draft = draftOf(MAd, model);
    var g_embd: []f32 = &.{};
    if (draft.kind == .eagle3) {
        g_embd = std.heap.c_allocator.alloc(f32, @as(usize, @intCast(@max(n_batch, tokens.len + 8))) * draft.n_embd) catch unreachable;
        fillFeatures(g_embd, 7);
        b.embd = g_embd.ptr;
    }
    defer {
        b.embd = null;
        if (g_embd.len > 0) std.heap.c_allocator.free(g_embd);
    }

    const Out = struct {
        fn row(comptime what: []const u8, p: ?[*]f32, n: usize, i: i32) void {
            if (p) |r| {
                note(what ++ " {d}: {x}", .{ i, hashBytes(@ptrCast(r), n * @sizeOf(f32)) });
            } else {
                note(what ++ " {d}: null", .{i});
            }
        }
    };

    const State = struct {
        fn positions(m: llama.api.types.llama_memory_t, n_seq: i32) void {
            var s: i32 = 0;
            while (s < n_seq) : (s += 1) note("seq {d}: [{d}, {d}]", .{ s, A.llama_memory_seq_pos_min(m, s), A.llama_memory_seq_pos_max(m, s) });
        }
    };

    const n_seq: i32 = @intCast(A.llama_n_seq_max(ctx));

    // An encoder-decoder model (T5) decodes against what the encoder made
    // of the prompt, and a decode before any encode asserts "llama_encode
    // must be called first" on both sides -- which compared nothing of
    // either graph. So each round encodes the prompt first, as upstream's
    // own test-llama-archs does, and the decoder then reads it.
    const MA = if (A == Ref) Ref else llama.api.model;
    const enc_dec = draft.kind == .none and MA.llama_model_has_encoder(@ptrCast(model)) and MA.llama_model_has_decoder(@ptrCast(model));

    for (0..2) |round| {
        note("round {d}", .{round});
        // A pooled encode asserts on both sides: the encoder graph has no
        // t_embd to pool.
        if (draft.kind != .none and draft.encodes and !pooled) {
            const n_enc_tok = @min(tokens.len, @as(usize, A.llama_n_ubatch(ctx)));
            const eb = draftBatch(n_enc_tok, draft.n_enc, 0, true, round);
            defer reference.c("llama_batch_free")(eb);
            note("draft encode {d}x{d}: {d}", .{ n_enc_tok, draft.n_enc, A.llama_encode(ctx, eb) });
        }
        if (enc_dec) {
            b.n_tokens = 0;
            for (tokens, 0..) |t, i| batchAdd(&b, t, @intCast(i), &.{0}, true);
            const er = A.llama_encode(ctx, b);
            note("encode: {d}", .{er});
            if (er != 0) return;
            if (A.llama_get_embeddings(ctx)) |e| note("encoder embd: {x}", .{hashBytes(@ptrCast(e), tokens.len * n_embd * @sizeOf(f32))});
        }
        // The prompt, logits on the last token only (every token when
        // computing embeddings).
        b.n_tokens = 0;
        for (tokens, 0..) |t, i| batchAdd(&b, t, @intCast(i), &.{0}, i + 1 == tokens.len);
        var ret = A.llama_decode(ctx, b);
        note("decode prompt: {d}", .{ret});
        if (ret != 0) return;
        // A pooled embeddings context has no LM head, so no
        // logits buffer (#30255, #30445)
        note("logits buffer: {}", .{A.llama_get_logits(ctx) != null});
        // On the device, the rows are not copied out: the C++ asserts on a
        // read.
        for (0..if (cs.layer_inp_dev) 0 else n_layer_inp) |lid| {
            const row: [*c]f32 = if (A == Ref) reference.c("llama_get_embeddings_layer_inp")(ctx, @intCast(lid)) else llama.api.context.llama_get_embeddings_layer_inp(ctx, @intCast(lid));
            Out.row("layer_inp", row, tokens.len * n_embd_row, @intCast(lid));
        }
        // `llama_memory_get_buffers`, on a memory holding the
        // prompt: an empty one reports none.
        if (round == 0) noteMemoryBuffers(A, mem);

        var next: i32 = 0;
        if (embeddings) {
            if (pooled) {
                Out.row("embd_seq", A.llama_get_embeddings_seq(ctx, 0), n_embd, 0);
            } else {
                var i: i32 = 0;
                while (i < tokens.len) : (i += 1) Out.row("embd", A.llama_get_embeddings_ith(ctx, i), n_embd, i);
            }
            next = tokens[tokens.len - 1];
        } else {
            const last = A.llama_get_logits_ith(ctx, -1);
            Out.row("logits", last, n_vocab, -1);
            if (last) |r| next = argmax(r, n_vocab);
            Out.row("logits", A.llama_get_logits_ith(ctx, @intCast(tokens.len - 1)), n_vocab, @intCast(tokens.len - 1));
            // Rows that were not output, and past the batch.
            Out.row("logits", A.llama_get_logits_ith(ctx, 0), n_vocab, 0);
            Out.row("logits", A.llama_get_logits_ith(ctx, @intCast(tokens.len + 5)), n_vocab, @intCast(tokens.len + 5));
            Out.row("logits", A.llama_get_logits_ith(ctx, -2), n_vocab, -2);
        }
        State.positions(mem, n_seq);

        // The state after the prompt, every way it can be taken.
        var saved: std.ArrayList(u8) = .empty;
        defer saved.deinit(std.heap.c_allocator);
        const first_next = next;
        if (round == 0) saveState(S, ctx, tokens, &saved, !(dsv4_cache and n_seq > 1));

        // Greedy steps, one token at a time.
        var pos: i32 = @intCast(tokens.len);
        for (0..3) |_| {
            b.n_tokens = 0;
            batchAdd(&b, next, pos, &.{0}, true);
            ret = A.llama_decode(ctx, b);
            note("decode step {d}: {d}", .{ pos, ret });
            if (ret != 0) return;
            if (embeddings) {
                Out.row("embd", A.llama_get_embeddings_ith(ctx, 0), n_embd, 0);
            } else {
                const r = A.llama_get_logits_ith(ctx, 0);
                Out.row("logits", r, n_vocab, 0);
                if (r) |row| next = argmax(row, n_vocab);
                note("token {d}", .{next});
            }
            pos += 1;
        }

        // A batch with every output.
        b.n_tokens = 0;
        for (0..5) |k| batchAdd(&b, tokens[k], pos + @as(i32, @intCast(k)), &.{0}, true);
        ret = A.llama_decode(ctx, b);
        note("decode all-out: {d}", .{ret});
        if (ret != 0) return;
        pos += 5;
        if (!embeddings) {
            for (0..5) |k| Out.row("logits", A.llama_get_logits_ith(ctx, @intCast(k)), n_vocab, @intCast(k));
            if (A.llama_get_logits(ctx)) |all| note("logits all: {x}", .{hashBytes(@ptrCast(all), 5 * n_vocab * @sizeOf(f32))});
        }
        State.positions(mem, n_seq);

        // The extended batch through `llama_process` -- tokens
        // with pool spans typed for a decision head, then tokens and
        // embeddings mixed, which an architecture that picks weights by the
        // input kind refuses.
        if (draft.kind == .none) {
            const AB = if (A == Ref) Ref else llama.api.batch;
            note("causal_attn {}", .{A.llama_get_causal_attn(ctx)});
            const eb = AB.llama_batch_ext_init(ctx) orelse {
                note("batch_ext_init failed", .{});
                return;
            };
            defer AB.llama_batch_ext_free(eb);
            const n_pos: usize = if (MA.llama_model_rope_type(@ptrCast(model)) == llama.api.types.LLAMA_ROPE_TYPE_MROPE or MA.llama_model_rope_type(@ptrCast(model)) == llama.api.types.LLAMA_ROPE_TYPE_IMROPE) 4 else 1;
            // a question span (1), then two option spans (2, 3)
            const spans = [_]i32{ 1, 1, 0, 2, 2, 0, 3 };
            const span_types = [_]u32{ 0, 1, 4, 4 };
            for (0..7) |k| {
                const idx = AB.llama_batch_ext_add_token(eb, 0, tokens[(k + 2) % tokens.len]);
                const p = [_]i32{ pos + @as(i32, @intCast(k)), 0, 0, 0 };
                _ = AB.llama_batch_ext_set_pos(eb, idx, &p);
                // The question's last token and every option token are
                // outputs: vllm-decision2's head reads the output
                // row of each span's last token, so the question's must be
                // one; the separator at k = 2 is not, which keeps the batch
                // at five outputs for "n_outputs_max 5".
                _ = AB.llama_batch_ext_set_output_logits(eb, idx, k != 0 and k != 2);
                if (split_tensor) {
                    // see `split_tensor`
                } else if (A == Ref) {
                    _ = _Z29llama_batch_ext_set_pool_spanP15llama_batch_extii(eb, idx, spans[k]);
                } else {
                    _ = llama.api.batch.llama_batch_ext_set_pool_span(eb, idx, spans[k]);
                }
            }
            for (1..span_types.len) |sp| {
                if (A == Ref) {
                    _ = _Z34llama_batch_ext_set_pool_span_typeP15llama_batch_exti20llama_pool_span_type(eb, @intCast(sp), span_types[sp]);
                } else {
                    _ = llama.api.batch.llama_batch_ext_set_pool_span_type(eb, @intCast(sp), @fromBackingInt(span_types[sp]));
                }
            }
            ret = A.llama_process(ctx, llama.api.types.LLAMA_PROCESS_TYPE_DECODE, eb);
            note("process ext: {d}", .{ret});
            if (ret == 0) {
                pos += 7;
                if (embeddings) {
                    if (!pooled) for (0..7) |k| Out.row("embd", A.llama_get_embeddings_ith(ctx, @intCast(k)), n_embd, @intCast(k));
                    // the result of each span: n_embd_out pooled values, or
                    // one score for an option span of a decision head. The
                    // row is as wide as the pooled tensor, which the API
                    // does not say: a hyper-connection model (qwen4exp,
                    // DeepSeek V4) pools n_embd values though its n_embd_out
                    // is wider, so no more than n_embd are read.
                    const n_span: usize = @intCast(@min(MA.llama_model_n_embd_out(@ptrCast(model)), MA.llama_model_n_embd(@ptrCast(model))));
                    for (1..span_types.len) |sp| {
                        const v = if (A == Ref) _Z30llama_get_embeddings_pool_spanP13llama_contexti(ctx, @intCast(sp)) else llama.api.context.llama_get_embeddings_pool_span(ctx, @intCast(sp));
                        Out.row("embd_span", v, n_span, @intCast(sp));
                    }
                } else {
                    for (0..7) |k| Out.row("logits", A.llama_get_logits_ith(ctx, @intCast(k)), n_vocab, @intCast(k));
                }
            }
            State.positions(mem, n_seq);

            AB.llama_batch_ext_clear(eb);
            const n_embd_inp: usize = @intCast(MA.llama_model_n_embd_inp(@ptrCast(model)));
            const rows = std.heap.c_allocator.alloc(f32, 2 * n_embd_inp) catch unreachable;
            defer std.heap.c_allocator.free(rows);
            fillFeatures(rows, 31 + round);
            for (0..5) |k| {
                const as_embd = k == 1 or k == 2;
                const idx = if (as_embd)
                    AB.llama_batch_ext_add_embd(eb, 0, .{ .data = rows.ptr + (k - 1) * n_embd_inp, .n_rows = 1, .n_embd = n_embd_inp })
                else
                    AB.llama_batch_ext_add_token(eb, 0, tokens[k]);
                const pk = pos + @as(i32, @intCast(k));
                // distinct y and x, so a section order that swaps
                // them shows
                const p = if (n_pos > 1 and as_embd) [_]i32{ pk, pk + 1, pk + 2, 0 } else [_]i32{ pk, 0, 0, 0 };
                _ = AB.llama_batch_ext_set_pos(eb, idx, &p);
                _ = AB.llama_batch_ext_set_output_embd(eb, idx, true);
            }
            ret = A.llama_process(ctx, llama.api.types.LLAMA_PROCESS_TYPE_DECODE, eb);
            note("process mixed: {d}", .{ret});
            if (ret == 0) {
                pos += 5;
                if (embeddings) {
                    if (!pooled) for (0..5) |k| Out.row("embd", A.llama_get_embeddings_ith(ctx, @intCast(k)), n_embd, @intCast(k));
                } else {
                    for (0..5) |k| Out.row("logits", A.llama_get_logits_ith(ctx, @intCast(k)), n_vocab, @intCast(k));
                }
            }
            note("process type 7: {d}", .{A.llama_process(ctx, 7, eb)});
            State.positions(mem, n_seq);

            // Entries whose embedding is a row of ctx_other's layer
            // input device buffer, which only a DFlash/DSpark decoder over a
            // target with that buffer reads; everywhere else decode and
            // encode refuse the batch before touching the memory.
            {
                const supports = if (A == Ref) reference.c("llama_supports_embd_row")(ctx) else llama.api.context.llama_supports_embd_row(ctx);
                note("supports embd row: {}", .{supports});
                AB.llama_batch_ext_clear(eb);
                for (0..3) |k| {
                    const idx = if (A == Ref) reference.c("llama_batch_ext_add_embd_row")(eb, 0, @intCast(k)) else llama.api.batch.llama_batch_ext_add_embd_row(eb, 0, @intCast(k));
                    note("add embd row {d}: {d}", .{ k, idx });
                    if (idx < 0) continue;
                    const pk = pos + @as(i32, @intCast(k));
                    const p = [_]i32{ pk, pk, pk, 0 };
                    _ = AB.llama_batch_ext_set_pos(eb, idx, &p);
                    _ = AB.llama_batch_ext_set_output_logits(eb, idx, true);
                }
                note("process embd rows: {d}", .{A.llama_process(ctx, llama.api.types.LLAMA_PROCESS_TYPE_DECODE, eb)});
                note("encode embd rows: {d}", .{A.llama_process(ctx, llama.api.types.LLAMA_PROCESS_TYPE_ENCODE, eb)});
                State.positions(mem, n_seq);
            }
            // The cells the mixed batch wrote -- a row's token id among them,
            // which an embedding row must not carry.
            {
                const ssz = S.llama_state_seq_get_size(ctx, 0);
                const sbuf = std.heap.c_allocator.alloc(u8, @max(ssz, 1)) catch unreachable;
                defer std.heap.c_allocator.free(sbuf);
                const sn = S.llama_state_seq_get_data(ctx, sbuf.ptr, ssz, 0);
                note("state after mixed: {d} {x}", .{ sn, hashBytes(sbuf.ptr, sn) });
            }
        }

        if (round == 0) {
            restoreState(S, ctx, tokens, saved.items);
            State.positions(mem, n_seq);
            // The first step again, on the restored state.
            b.n_tokens = 0;
            batchAdd(&b, first_next, @intCast(tokens.len), &.{0}, true);
            note("decode after restore: {d}", .{A.llama_decode(ctx, b)});
            if (!embeddings) Out.row("logits", A.llama_get_logits_ith(ctx, 0), n_vocab, 0);
            State.positions(mem, n_seq);
            pos = @intCast(tokens.len + 1);
        }

        // Rolling back the last tokens: refused by a recurrent memory
        // without n_rs_seq, which must leave it unchanged.
        const rm_tail = A.llama_memory_seq_rm(mem, 0, pos - 2, -1);
        note("seq_rm tail: {}", .{rm_tail});
        State.positions(mem, n_seq);
        // A memory that removed the tail continues after what it kept, or
        // every later batch on sequence 0 is refused for a position gap
        // (a plain KV cache did, and the interleaved and copy steps below
        // had never run on one).
        if (rm_tail) pos = A.llama_memory_seq_pos_max(mem, 0) + 1;

        if (cs.multi_seq and n_seq >= 2) {
            // Two sequences in one batch, interleaved, and a token shared
            // by both.
            // Sequence 1 starts fresh beside sequence 0 (or 2, where there
            // is one), each at its own positions.
            const other: i32 = if (n_seq >= 3) 2 else 0;
            var other_pos: i32 = if (other == 0) pos else 0;
            b.n_tokens = 0;
            // The lower sequence id first: `split_equal` takes only
            // increasing ids into one ubatch, so with sequence 1 first it
            // splits by sequence anyway and cannot be told from
            // `split_seq` (the `embd_all` split; an injection that
            // dropped it escaped).
            const one_first = other > 1;
            for (0..6) |k| {
                const first = (k % 2 == 0) == one_first;
                // Outputs from the second token: the memory splits the
                // batch by sequence, so they come back out of order.
                if (first) {
                    batchAdd(&b, tokens[k], @intCast(k / 2), &.{1}, k >= 1);
                } else {
                    batchAdd(&b, tokens[k], other_pos, &.{other}, k >= 1);
                    other_pos += 1;
                }
            }
            ret = A.llama_decode(ctx, b);
            note("decode interleaved: {d}", .{ret});
            if (ret == 0) {
                for (0..6) |k| Out.row("logits", A.llama_get_logits_ith(ctx, @intCast(k)), n_vocab, @intCast(k));
            }
            if (other == 0) pos = other_pos;
            State.positions(mem, n_seq);

            // Sequences 0 and 2 as runs, three tokens each and
            // then one token each, which a unified cache with flash
            // attention splits into one cell list per sequence
            // (`get_n_kv_slices`'s runs) for `ggml_flash_attn_ext_rows`;
            // the interleaved batch above is one slice over both.
            if (other != 0) {
                for ([_]usize{ 3, 1 }) |run| {
                    b.n_tokens = 0;
                    for (0..run) |k| {
                        batchAdd(&b, tokens[(k + 9) % tokens.len], pos + @as(i32, @intCast(k)), &.{0}, true);
                    }
                    for (0..run) |k| {
                        batchAdd(&b, tokens[(k + 13) % tokens.len], other_pos + @as(i32, @intCast(k)), &.{other}, true);
                    }
                    ret = A.llama_decode(ctx, b);
                    note("decode runs of {d}: {d}", .{ run, ret });
                    if (ret == 0) {
                        pos += @intCast(run);
                        other_pos += @intCast(run);
                        for (0..2 * run) |k| Out.row("logits", A.llama_get_logits_ith(ctx, @intCast(k)), n_vocab, @intCast(k));
                    }
                    State.positions(mem, n_seq);
                }
            }

            seqStateOnDevice(A, S, ctx, mem, 1, tokens);
            State.positions(mem, n_seq);
            // A token on the restored sequence.
            b.n_tokens = 0;
            batchAdd(&b, tokens[6], 3, &.{1}, true);
            ret = A.llama_decode(ctx, b);
            note("decode on restored seq: {d}", .{ret});
            if (ret == 0) Out.row("logits", A.llama_get_logits_ith(ctx, 0), n_vocab, 0);

            A.llama_memory_seq_cp(mem, 0, 1, -1, -1);
            note("seq_cp 0 -> 1", .{});
            State.positions(mem, n_seq);
            // A recurrent cell shared by several sequences cannot
            // roll back for one of them (with n_rs_seq it otherwise could).
            note("seq_rm 0 tail while shared: {}", .{A.llama_memory_seq_rm(mem, 0, pos - 1, -1)});
            State.positions(mem, n_seq);
            b.n_tokens = 0;
            batchAdd(&b, tokens[7], pos, &.{1}, true);
            ret = A.llama_decode(ctx, b);
            note("decode after cp: {d}", .{ret});
            if (ret == 0) Out.row("logits", A.llama_get_logits_ith(ctx, 0), n_vocab, 0);

            note("seq_rm 1 all: {}", .{A.llama_memory_seq_rm(mem, 1, -1, -1)});
            A.llama_memory_seq_keep(mem, 0);
            note("seq_keep 0", .{});
            State.positions(mem, n_seq);
            // Shifting asserts on a model that cannot shift, M-RoPE included.
            if (A.llama_memory_can_shift(mem)) {
                A.llama_memory_seq_add(mem, 0, 0, -1, 0);
                State.positions(mem, n_seq);
            }

            // A sequence past n_seq_max, and a bad token: rejected.
            b.n_tokens = 0;
            batchAdd(&b, tokens[0], 0, &.{n_seq + 3}, true);
            note("decode bad seq: {d}", .{A.llama_decode(ctx, b)});
        }

        b.n_tokens = 0;
        batchAdd(&b, @intCast(n_vocab + 10), pos, &.{0}, true);
        note("decode bad token: {d}", .{A.llama_decode(ctx, b)});
        b.n_tokens = 0;
        batchAdd(&b, tokens[0], 1, &.{0}, true);
        note("decode position gap: {d}", .{A.llama_decode(ctx, b)});

        if (draft.kind == .dflash) {
            const p0: i32 = A.llama_memory_seq_pos_max(mem, 0) + 1;
            // The injection carries the raw target features,
            // n_embd_inp_enc wide, and the decoder fuses them itself
            // (common/speculative.cpp, `batch_inject`).
            const ib = draftBatch(4, draft.n_enc, p0, false, 11 + round);
            defer reference.c("llama_batch_free")(ib);
            note("draft inject: {d}", .{A.llama_decode(ctx, ib)});
            State.positions(mem, n_seq);
            b.n_tokens = 0;
            batchAdd(&b, tokens[3], p0 + 4, &.{0}, true);
            const ret_i = A.llama_decode(ctx, b);
            note("decode over injected: {d}", .{ret_i});
            if (ret_i == 0) Out.row("logits", A.llama_get_logits_ith(ctx, 0), n_vocab, 0);

            // The same injection read from the target's layer input
            // device buffer (`llama_set_embeddings_layer_inp_dev`, rows added
            // with `llama_batch_ext_add_embd_row`), as common/speculative.cpp
            // drives a DFlash draft whose target writes its features on the
            // device. As many target layers as the draft's features hold.
            if (target_ctx) |tc| {
                const tm = target_model.?;
                const t_embd: usize = @intCast(MA.llama_model_n_embd(@ptrCast(tm)));
                const t_layer: usize = @intCast(MA.llama_model_n_layer(@ptrCast(tm)));
                const n_li = draft.n_enc / t_embd;
                if (draft.n_enc % t_embd == 0 and n_li >= 1 and n_li <= t_layer + 1) {
                    for (0..n_li) |lid| {
                        if (A == Ref) reference.c("llama_set_embeddings_layer_inp")(tc, @intCast(lid), true) else llama.api.context.llama_set_embeddings_layer_inp(tc, @intCast(lid), true);
                    }
                    if (A == Ref) reference.c("llama_set_embeddings_layer_inp_dev")(tc, true) else llama.api.context.llama_set_embeddings_layer_inp_dev(tc, true);
                    A.llama_memory_clear(A.llama_get_memory(tc), true);
                    var tb = reference.c("llama_batch_init")(8, 0, 1);
                    defer reference.c("llama_batch_free")(tb);
                    for (0..4) |k| batchAdd(&tb, tokens[k], @intCast(k), &.{0}, k == 3);
                    note("target decode, layer inputs on the device: {d}", .{A.llama_decode(tc, tb)});
                    const supports = if (A == Ref) reference.c("llama_supports_embd_row")(ctx) else llama.api.context.llama_supports_embd_row(ctx);
                    note("draft supports embd row: {}", .{supports});
                    const AB = if (A == Ref) Ref else llama.api.batch;
                    if (AB.llama_batch_ext_init(ctx)) |rb| {
                        defer AB.llama_batch_ext_free(rb);
                        const q0: i32 = A.llama_memory_seq_pos_max(mem, 0) + 1;
                        for (0..4) |k| {
                            const idx = if (A == Ref) reference.c("llama_batch_ext_add_embd_row")(rb, 0, @intCast(k)) else llama.api.batch.llama_batch_ext_add_embd_row(rb, 0, @intCast(k));
                            const p = [_]i32{ q0 + @as(i32, @intCast(k)), 0, 0, 0 };
                            _ = AB.llama_batch_ext_set_pos(rb, idx, &p);
                            _ = AB.llama_batch_ext_set_output_logits(rb, idx, false);
                        }
                        note("draft inject rows: {d}", .{A.llama_process(ctx, llama.api.types.LLAMA_PROCESS_TYPE_DECODE, rb)});
                        State.positions(mem, n_seq);
                        b.n_tokens = 0;
                        batchAdd(&b, tokens[5], q0 + 4, &.{0}, true);
                        const ret_r = A.llama_decode(ctx, b);
                        note("decode over injected rows: {d}", .{ret_r});
                        if (ret_r == 0) Out.row("logits", A.llama_get_logits_ith(ctx, 0), n_vocab, 0);
                    }
                    if (A == Ref) reference.c("llama_set_embeddings_layer_inp_dev")(tc, false) else llama.api.context.llama_set_embeddings_layer_inp_dev(tc, false);
                } else {
                    note("draft features {d} are not a whole number of target layers of {d}", .{ draft.n_enc, t_embd });
                }
            }

            // The LiliCorr head builds only for a token ubatch with
            // state embeddings of `block_size` tokens per sequence: one
            // drafting block as common/speculative.cpp:1297 makes it, every
            // entry with a state row, NextN embeddings on, outputs off.
            var vb: [64]u8 = undefined;
            if (metaStr(MA, model, "lilicorr.candidate_topk", &vb).len != 0 and ret_i == 0) {
                const block_size = std.fmt.parseInt(usize, metaStr(MA, model, "dflash.block_size", &vb), 10) catch 0;
                const n_state: usize = @intCast(MA.llama_model_n_embd_inp(@ptrCast(model)));
                const AB = if (A == Ref) Ref else llama.api.batch;
                if (A == Ref) reference.c("llama_set_embeddings_nextn")(ctx, true, false) else llama.api.context.llama_set_embeddings_nextn(ctx, true, false);
                const state = std.heap.c_allocator.alloc(f32, @max(block_size, 1) * n_state) catch unreachable;
                defer std.heap.c_allocator.free(state);
                fillFeatures(state, 17 + round);
                if (AB.llama_batch_ext_init(ctx)) |lb| {
                    defer AB.llama_batch_ext_free(lb);
                    const q0: i32 = A.llama_memory_seq_pos_max(mem, 0) + 1;
                    var ok = true;
                    for (0..block_size) |k| {
                        const idx = AB.llama_batch_ext_add_token(lb, 0, if (k == 0) tokens[3] else tokens[(k + 4) % tokens.len]);
                        const p = [_]i32{ q0 + @as(i32, @intCast(k)), 0, 0, 0 };
                        _ = AB.llama_batch_ext_set_pos(lb, idx, &p);
                        _ = AB.llama_batch_ext_set_output_logits(lb, idx, false);
                        ok = ok and AB.llama_batch_ext_set_embd_state(lb, idx, .{ .data = state.ptr + k * n_state, .n_rows = 1, .n_embd = n_state });
                    }
                    note("lilicorr block {d}: state set {}", .{ block_size, ok });
                    const rc = A.llama_process(ctx, llama.api.types.LLAMA_PROCESS_TYPE_DECODE, lb);
                    note("lilicorr process: {d}", .{rc});
                    if (rc == 0) {
                        const e = if (A == Ref) reference.c("llama_get_embeddings_nextn")(ctx) else llama.api.context.llama_get_embeddings_nextn(ctx);
                        if (e) |r| note("lilicorr lattice: {x}", .{hashBytes(@ptrCast(r), block_size * n_embd * @sizeOf(f32))}) else note("lilicorr lattice: null", .{});
                    }
                }
                if (A == Ref) reference.c("llama_set_embeddings_nextn")(ctx, false, true) else llama.api.context.llama_set_embeddings_nextn(ctx, false, true);
                State.positions(mem, n_seq);
            }

            // The DSpark RNN head over a context state (Inkling2's f_rnn,
            // `has_markov_context`) runs only for a token block whose
            // entries carry n_embd-wide state rows, as common/speculative.cpp
            // drafts one (common_speculative_impl_draft_dspark::draft): the
            // anchor's row the context state, each drafted row its uniform
            // and 1/temp. The graph then draws the block itself and packs
            // [token, k, ids, probs] per row into the NextN embeddings
            // (`build_dspark_markov_head`, models/dspark.cpp:232 @171527522).
            if (std.mem.eql(u8, metaStr(MA, model, "dflash.has_markov_context", &vb), "true") and ret_i == 0) {
                const block_size = std.fmt.parseInt(usize, metaStr(MA, model, "dflash.block_size", &vb), 10) catch 0;
                const AB = if (A == Ref) Ref else llama.api.batch;
                if (A == Ref) reference.c("llama_set_embeddings_nextn")(ctx, true, false) else llama.api.context.llama_set_embeddings_nextn(ctx, true, false);
                const state = std.heap.c_allocator.alloc(f32, @max(block_size, 1) * n_embd) catch unreachable;
                defer std.heap.c_allocator.free(state);
                @memset(state, 0);
                fillFeatures(state[0..n_embd], 19 + round);
                for (1..block_size) |k| {
                    // a uniform in [0, 1), and the draw at temperature 0.8 (the
                    // graph reads 1/temp from the first drafted row only)
                    state[k * n_embd] = @as(f32, @floatFromInt((k * 7 + round * 3) % 16)) / 16.0;
                    state[k * n_embd + 1] = 1.25;
                }
                if (AB.llama_batch_ext_init(ctx)) |rb| {
                    defer AB.llama_batch_ext_free(rb);
                    const q0: i32 = A.llama_memory_seq_pos_max(mem, 0) + 1;
                    var ok = true;
                    for (0..block_size) |k| {
                        const idx = AB.llama_batch_ext_add_token(rb, 0, if (k == 0) tokens[3] else tokens[(k + 4) % tokens.len]);
                        const p = [_]i32{ q0 + @as(i32, @intCast(k)), 0, 0, 0 };
                        _ = AB.llama_batch_ext_set_pos(rb, idx, &p);
                        _ = AB.llama_batch_ext_set_output_logits(rb, idx, true);
                        ok = ok and AB.llama_batch_ext_set_embd_state(rb, idx, .{ .data = state.ptr + k * n_embd, .n_rows = 1, .n_embd = n_embd });
                    }
                    note("dspark rnn block {d}: state set {}", .{ block_size, ok });
                    const rc = A.llama_process(ctx, llama.api.types.LLAMA_PROCESS_TYPE_DECODE, rb);
                    note("dspark rnn process: {d}", .{rc});
                    if (rc == 0) {
                        const e = if (A == Ref) reference.c("llama_get_embeddings_nextn")(ctx) else llama.api.context.llama_get_embeddings_nextn(ctx);
                        if (e) |r| note("dspark rnn draws: {x}", .{hashBytes(@ptrCast(r), block_size * n_embd * @sizeOf(f32))}) else note("dspark rnn draws: null", .{});
                        for (0..block_size) |k| Out.row("logits", A.llama_get_logits_ith(ctx, @intCast(k)), n_vocab, @intCast(k));
                    }
                }
                if (A == Ref) reference.c("llama_set_embeddings_nextn")(ctx, false, true) else llama.api.context.llama_set_embeddings_nextn(ctx, false, true);
                State.positions(mem, n_seq);
            }
        }

        // `check_causal_attn_toggle` (tests/test-llama-archs.cpp:892
        // @cd959bae9): non-causal decodes of n_ubatch/2 and n_ubatch tokens,
        // a flip that must not need a scheduler reserve.
        if (round == 1 and draft.kind == .none) {
            const AB = if (A == Ref) Ref else llama.api.batch;
            var cpos: i32 = A.llama_memory_seq_pos_max(mem, 0) + 1;
            // n_ubatch, or what the context still has room for
            const room = @as(i32, @intCast(A.llama_n_ctx(ctx))) - cpos;
            const n_ub: i32 = @min(@as(i32, @intCast(A.llama_n_ubatch(ctx))), @divTrunc(room * 2, 3));
            if (n_ub >= 2) {
                A.llama_set_causal_attn(ctx, false);
                note("causal_attn {}", .{A.llama_get_causal_attn(ctx)});
                for ([_]i32{ @divTrunc(n_ub, 2), n_ub }) |nt| {
                    const tb = AB.llama_batch_ext_init(ctx) orelse break;
                    defer AB.llama_batch_ext_free(tb);
                    for (0..@intCast(nt)) |k| {
                        const idx = AB.llama_batch_ext_add_token(tb, 0, tokens[k % tokens.len]);
                        const p = [_]i32{ cpos, 0, 0, 0 };
                        cpos += 1;
                        _ = AB.llama_batch_ext_set_pos(tb, idx, &p);
                        // the last token only: "n_outputs_max 5" caps them
                        _ = AB.llama_batch_ext_set_output_logits(tb, idx, @as(i32, @intCast(k)) + 1 == nt);
                    }
                    const rc = A.llama_process(ctx, llama.api.types.LLAMA_PROCESS_TYPE_DECODE, tb);
                    note("process non-causal {d}: {d}", .{ nt, rc });
                    if (rc != 0) break;
                    if (embeddings) {
                        if (!pooled) Out.row("embd", A.llama_get_embeddings_ith(ctx, nt - 1), n_embd, nt - 1);
                    } else {
                        Out.row("logits", A.llama_get_logits_ith(ctx, nt - 1), n_vocab, nt - 1);
                    }
                }
                A.llama_set_causal_attn(ctx, true);
                State.positions(mem, n_seq);
            }
        }

        // The h_nextn device buffer (a8fad21e9), as common/speculative.cpp
        // drives it on a target: refused while the extraction is off or
        // masked, then the unmasked rows of a decode written to the device
        // (build_h_nextn_dev) and read back, a host-set row read back, and
        // the state source refused by a context that is not MTP.
        if (round == 1 and draft.kind == .none and !enc_dec and !embeddings) {
            const AB = if (A == Ref) Ref else llama.api.batch;
            const AC = if (A == Ref) Ref else llama.api.context;
            note("nextn_dev off: {}", .{AC.llama_set_embeddings_nextn_dev(ctx, true)});
            AC.llama_set_embeddings_nextn(ctx, true, true);
            note("nextn_dev masked: {}", .{AC.llama_set_embeddings_nextn_dev(ctx, true)});
            AC.llama_set_embeddings_nextn(ctx, true, false);
            const dev = AC.llama_set_embeddings_nextn_dev(ctx, true);
            note("nextn_dev unmasked: {}", .{dev});
            note("state src self: {}", .{AC.llama_set_ctx_state_src(ctx, ctx)});
            note("state src null: {}", .{AC.llama_set_ctx_state_src(ctx, null)});
            const n_out: usize = @intCast(MA.llama_model_n_embd_out(@ptrCast(model)));
            const rows = std.heap.c_allocator.alloc(f32, 4 * @max(n_out, 1)) catch unreachable;
            defer std.heap.c_allocator.free(rows);
            note("nextn rows out of range: {}", .{AC.llama_get_embeddings_nextn_rows(ctx, -1, 1, rows.ptr)});
            // the rows a graph without an h_nextn tensor never writes would
            // otherwise be whatever the allocation held
            if (dev) {
                fillFeatures(rows, 29);
                note("nextn rows preset: {}", .{AC.llama_set_embeddings_nextn_rows(ctx, 0, 4, rows.ptr)});
            }
            var hpos: i32 = A.llama_memory_seq_pos_max(mem, 0) + 1;
            const nt: usize = @intCast(@min(@as(i32, 3), @as(i32, @intCast(A.llama_n_ctx(ctx))) - hpos));
            if (AB.llama_batch_ext_init(ctx)) |hb| {
                defer AB.llama_batch_ext_free(hb);
                for (0..nt) |k| {
                    const idx = AB.llama_batch_ext_add_token(hb, 0, tokens[(k + 2) % tokens.len]);
                    const p = [_]i32{ hpos, 0, 0, 0 };
                    hpos += 1;
                    _ = AB.llama_batch_ext_set_pos(hb, idx, &p);
                    _ = AB.llama_batch_ext_set_output_logits(hb, idx, k + 1 == nt);
                }
                const rc = if (nt > 0) A.llama_process(ctx, llama.api.types.LLAMA_PROCESS_TYPE_DECODE, hb) else -99;
                note("process nextn_dev: {d}", .{rc});
                if (rc == 0 and dev) {
                    const ok = AC.llama_get_embeddings_nextn_rows(ctx, 0, @intCast(nt), rows.ptr);
                    note("nextn rows: {} {x}", .{ ok, hashBytes(@ptrCast(rows.ptr), nt * n_out * @sizeOf(f32)) });
                    fillFeatures(rows[0..n_out], 23);
                    const row_host: i64 = @intCast(n_batch);
                    note("nextn host row set: {}", .{AC.llama_set_embeddings_nextn_rows(ctx, row_host, 1, rows.ptr)});
                    @memset(rows, 0);
                    note("nextn host row get: {} {x}", .{ AC.llama_get_embeddings_nextn_rows(ctx, row_host, 1, rows.ptr), hashBytes(@ptrCast(rows.ptr), n_out * @sizeOf(f32)) });
                }
            }
            note("nextn_dev off again: {}", .{AC.llama_set_embeddings_nextn_dev(ctx, false)});
            AC.llama_set_embeddings_nextn(ctx, false, true);
            State.positions(mem, n_seq);
        }

        // A failed sequence restore zeroes the K/V and
        // recurrent rows it wrote -- attention still reads free cells -- and
        // a hybrid memory undoes its attention half when the recurrent half
        // fails: a restore cut in the middle and one cut at its tail, each
        // followed by a decode over the cleared sequence.
        if (draft.kind == .none and !enc_dec) {
            const ssz = S.llama_state_seq_get_size(ctx, 0);
            const sbuf = std.heap.c_allocator.alloc(u8, @max(ssz, 1)) catch unreachable;
            defer std.heap.c_allocator.free(sbuf);
            const sn = S.llama_state_seq_get_data(ctx, sbuf.ptr, ssz, 0);
            for ([_]usize{ sn / 2, sn -| 16 }) |cut| {
                note("seq set cut at {d}/{d}: {d}", .{ cut, sn, S.llama_state_seq_set_data(ctx, sbuf.ptr, cut, 0) });
                State.positions(mem, n_seq);
                b.n_tokens = 0;
                batchAdd(&b, tokens[1], A.llama_memory_seq_pos_max(mem, 0) + 1, &.{0}, true);
                const rc = A.llama_decode(ctx, b);
                note("decode after cut restore: {d}", .{rc});
                if (rc == 0 and !embeddings) Out.row("logits", A.llama_get_logits_ith(ctx, 0), n_vocab, 0);
                note("seq set full: {d}", .{S.llama_state_seq_set_data(ctx, sbuf.ptr, sn, 0)});
            }
        }

        A.llama_memory_clear(mem, true);
        note("cleared", .{});
        State.positions(mem, n_seq);
    }

    // A pooled context has no LM head while it computes
    // embeddings, so toggling them off changes the graph and must reserve
    // again and grow the output buffer for logits.
    if (pooled and draft.kind == .none and !enc_dec) {
        A.llama_set_embeddings(ctx, false);
        b.n_tokens = 0;
        batchAdd(&b, tokens[2], A.llama_memory_seq_pos_max(mem, 0) + 1, &.{0}, true);
        var rc = A.llama_decode(ctx, b);
        note("decode, embeddings off: {d}", .{rc});
        if (rc == 0) Out.row("logits", A.llama_get_logits_ith(ctx, -1), n_vocab, -1);
        A.llama_set_embeddings(ctx, true);
        b.n_tokens = 0;
        batchAdd(&b, tokens[3], A.llama_memory_seq_pos_max(mem, 0) + 1, &.{0}, true);
        rc = A.llama_decode(ctx, b);
        note("decode, embeddings on: {d}", .{rc});
        if (rc == 0) Out.row("embd_seq", A.llama_get_embeddings_seq(ctx, 0), n_embd, 0);
    }

    // A real K-shift, so `update` and
    // its shift graph run with something pending. On a model with no RoPE
    // layer it builds no graph (`--model no-rope`).
    if (mem != null and A.llama_memory_can_shift(mem) and draft.kind == .none and !enc_dec) {
        // the sequence restores above can leave it short, so give it the positions
        if (A.llama_memory_seq_pos_max(mem, 0) <= 4) {
            b.n_tokens = 0;
            const p0 = A.llama_memory_seq_pos_max(mem, 0) + 1;
            for (0..6) |k| batchAdd(&b, tokens[k % tokens.len], p0 + @as(i32, @intCast(k)), &.{0}, k == 5);
            note("decode before the shift: {d}", .{A.llama_decode(ctx, b)});
        }
        const pos_end = A.llama_memory_seq_pos_max(mem, 0);
        if (pos_end > 4) {
            const removed = A.llama_memory_seq_rm(mem, 0, 1, 3);
            note("seq_rm for the shift: {}", .{removed});
            if (removed) {
                A.llama_memory_seq_add(mem, 0, 3, -1, -2);
                b.n_tokens = 0;
                batchAdd(&b, tokens[1], A.llama_memory_seq_pos_max(mem, 0) + 1, &.{0}, true);
                const rc = A.llama_decode(ctx, b);
                note("decode after the shift: {d}", .{rc});
                if (rc == 0 and !embeddings) Out.row("logits", A.llama_get_logits_ith(ctx, -1), n_vocab, -1);
            }
        }
    }

    // With pooling NONE the toggle changes the reserve graph too --
    // it outputs every token -- so it must reserve again.
    if (!pooled and !embeddings and mem != null and draft.kind == .none and !enc_dec and !embd_out_wider) {
        A.llama_set_embeddings(ctx, true);
        b.n_tokens = 0;
        batchAdd(&b, tokens[2], A.llama_memory_seq_pos_max(mem, 0) + 1, &.{0}, true);
        var rc = A.llama_decode(ctx, b);
        note("decode, embeddings toggled on: {d}", .{rc});
        if (rc == 0) Out.row("embd", A.llama_get_embeddings_ith(ctx, -1), n_embd, -1);
        A.llama_set_embeddings(ctx, false);
        b.n_tokens = 0;
        batchAdd(&b, tokens[3], A.llama_memory_seq_pos_max(mem, 0) + 1, &.{0}, true);
        rc = A.llama_decode(ctx, b);
        note("decode, embeddings toggled off: {d}", .{rc});
        if (rc == 0) Out.row("logits", A.llama_get_logits_ith(ctx, -1), n_vocab, -1);
    }

    // `llama_memory_get_buffers`: the buffers a state write of the
    // memory touches.
    noteMemoryBuffers(A, mem);

    const perf = A.llama_perf_context(ctx);
    note("perf n_p_eval {d} n_eval {d} n_reused {d} n_reallocs_same {d} n_reallocs_diff {d}", .{ perf.n_p_eval, perf.n_eval, perf.n_reused, perf.n_reallocs_same, perf.n_reallocs_diff });
}

/// `--target`'s model on each side.
var target_ref: ?*llama.api.types.llama_model = null;
var target_port: ?*llama.model.Model = null;

/// The model configuration's own context edit, applied after the case's:
/// the MoE cache needs both an override and a context parameter.
var model_ctx_edit: ?*const fn (*llama.api.types.llama_context_params) void = null;

// -----------------------------------------------------------------------------
// State

/// Which side is running, for its files.
var side: []const u8 = "ref";
var tmp_dir: []const u8 = ".";

fn sidePath(buf: []u8, what: []const u8) [:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "{s}/{s}.{s}", .{ tmp_dir, side, what }, 0) catch unreachable;
}

fn fileHash(path: [:0]const u8) u64 {
    const data = std.Io.Dir.cwd().readFileAlloc(std.Io.Threaded.global_single_threaded.io(), path, std.heap.page_allocator, .unlimited) catch return 0;
    defer std.heap.page_allocator.free(data);
    return std.hash.Wyhash.hash(0, data);
}

fn saveState(comptime S: type, ctx: anytype, tokens: []const i32, saved: *std.ArrayList(u8), probe_seq3: bool) void {
    const sz = S.llama_state_get_size(ctx);
    note("state size {d}", .{sz});
    saved.resize(std.heap.c_allocator, sz) catch unreachable;
    const n = S.llama_state_get_data(ctx, saved.items.ptr, sz);
    note("state get {d} h {x}", .{ n, hashBytes(saved.items.ptr, n) });
    var small: [64]u8 = undefined;
    note("state get into 64 bytes: {d}", .{S.llama_state_get_data(ctx, &small, small.len)});

    var seq: std.ArrayList(u8) = .empty;
    defer seq.deinit(std.heap.c_allocator);
    const ssz = S.llama_state_seq_get_size(ctx, 0);
    seq.resize(std.heap.c_allocator, ssz) catch unreachable;
    const sn = S.llama_state_seq_get_data(ctx, seq.items.ptr, ssz, 0);
    note("seq 0 state size {d} get {d} h {x}", .{ ssz, sn, hashBytes(seq.items.ptr, sn) });
    if (probe_seq3) note("seq 3 state size {d}", .{S.llama_state_seq_get_size(ctx, 3)});
    const psz = S.llama_state_seq_get_size_ext(ctx, 0, llama.api.types.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    note("seq 0 partial state size {d}", .{psz});

    var pb: [512]u8 = undefined;
    const session = sidePath(&pb, "session");
    note("save file: {}", .{S.llama_state_save_file(ctx, session.ptr, tokens.ptr, tokens.len)});
    note("session file h {x}", .{fileHash(session)});
    var pb2: [512]u8 = undefined;
    const seqfile = sidePath(&pb2, "seq");
    note("seq save file: {d}", .{S.llama_state_seq_save_file(ctx, seqfile.ptr, 0, tokens.ptr, tokens.len)});
    note("seq file h {x}", .{fileHash(seqfile)});
    var pb3: [512]u8 = undefined;
    note("save to a missing directory: {}", .{S.llama_state_save_file(ctx, std.fmt.bufPrintSentinel(&pb3, "{s}/no/such/dir/session", .{tmp_dir}, 0) catch unreachable, tokens.ptr, tokens.len)});
}

fn restoreState(comptime S: type, ctx: anytype, tokens: []const i32, saved: []const u8) void {
    // A truncated buffer reads what fits, and the tensors it queued are
    // still written.
    note("state set truncated: {d}", .{S.llama_state_set_data(ctx, saved.ptr, saved.len / 2)});
    var bad: std.ArrayList(u8) = .empty;
    defer bad.deinit(std.heap.c_allocator);
    bad.appendSlice(std.heap.c_allocator, saved) catch unreachable;
    bad.items[4] ^= 0x20;
    note("state set, wrong arch: {d}", .{S.llama_state_set_data(ctx, bad.items.ptr, bad.items.len)});

    var pb: [512]u8 = undefined;
    const session = sidePath(&pb, "session");
    var out: [256]i32 = undefined;
    var n_out: usize = 0;
    note("load file, small capacity: {}", .{S.llama_state_load_file(ctx, session.ptr, &out, 3, &n_out)});
    var pbm: [512]u8 = undefined;
    note("load missing file: {}", .{S.llama_state_load_file(ctx, std.fmt.bufPrintSentinel(&pbm, "{s}/missing", .{tmp_dir}, 0) catch unreachable, &out, out.len, &n_out)});
    n_out = 0;
    note("load file: {} n {d} tokens {x}", .{ S.llama_state_load_file(ctx, session.ptr, &out, out.len, &n_out), n_out, hashBytes(@ptrCast(&out), n_out * 4) });
    _ = tokens;

    var pb2: [512]u8 = undefined;
    const seqfile = sidePath(&pb2, "seq");
    n_out = 0;
    note("seq load file, count only: {d} n {d}", .{ S.llama_state_seq_load_file(ctx, seqfile.ptr, 0, null, 0, &n_out), n_out });
    note("seq load file into a session: {d}", .{S.llama_state_seq_load_file(ctx, session.ptr, 0, &out, out.len, &n_out)});
    note("seq load file: {d} n {d}", .{ S.llama_state_seq_load_file(ctx, seqfile.ptr, 0, &out, out.len, &n_out), n_out });

    note("state set: {d}", .{S.llama_state_set_data(ctx, saved.ptr, saved.len)});
}

/// One sequence copied on the device, then restored from it.
fn seqStateOnDevice(comptime A: type, comptime S: type, ctx: anytype, mem: llama.api.types.llama_memory_t, seq_id: i32, tokens: []const i32) void {
    const flags = llama.api.types.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
    const sz = S.llama_state_seq_get_size_ext(ctx, seq_id, flags);
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.heap.c_allocator);
    buf.resize(std.heap.c_allocator, sz) catch unreachable;
    const n = S.llama_state_seq_get_data_ext(ctx, buf.items.ptr, sz, seq_id, flags);
    note("seq {d} on-device size {d} get {d} h {x}", .{ seq_id, sz, n, hashBytes(buf.items.ptr, n) });
    // Twice: the second reuses the buffers the first allocated.
    const n2 = S.llama_state_seq_get_data_ext(ctx, buf.items.ptr, sz, seq_id, flags);
    note("seq {d} on-device again {d}", .{ seq_id, n2 });
    // Removed, overwritten by another decode, removed again, then
    // restored from the device copy: a restore that copies nothing shows.
    note("seq {d} rm: {}", .{ seq_id, A.llama_memory_seq_rm(mem, seq_id, -1, -1) });
    {
        var ob = reference.c("llama_batch_init")(8, 0, 1);
        defer reference.c("llama_batch_free")(ob);
        for (0..4) |k| batchAdd(&ob, tokens[tokens.len - 1 - k], @intCast(k), &.{seq_id}, k == 3);
        note("seq {d} overwrite: {d}", .{ seq_id, A.llama_decode(ctx, ob) });
        note("seq {d} rm again: {}", .{ seq_id, A.llama_memory_seq_rm(mem, seq_id, -1, -1) });
    }
    note("seq {d} after rm: [{d}, {d}]", .{ seq_id, A.llama_memory_seq_pos_min(mem, seq_id), A.llama_memory_seq_pos_max(mem, seq_id) });
    note("seq {d} on-device set {d}", .{ seq_id, S.llama_state_seq_set_data_ext(ctx, buf.items.ptr, n, seq_id, flags) });
    note("seq {d} restored: [{d}, {d}]", .{ seq_id, A.llama_memory_seq_pos_min(mem, seq_id), A.llama_memory_seq_pos_max(mem, seq_id) });
    // Host flags on the same metadata.
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(std.heap.c_allocator);
    const hsz = S.llama_state_seq_get_size(ctx, seq_id);
    host.resize(std.heap.c_allocator, hsz) catch unreachable;
    const hn = S.llama_state_seq_get_data(ctx, host.items.ptr, hsz, seq_id);
    note("seq {d} host get {d} h {x}", .{ seq_id, hn, hashBytes(host.items.ptr, hn) });
    host.items[0] ^= 1;
    note("seq {d} set, wrong magic: {d}", .{ seq_id, S.llama_state_seq_set_data(ctx, host.items.ptr, hn, seq_id) });
    host.items[0] ^= 1;
    _ = A.llama_memory_seq_rm(mem, seq_id, -1, -1);
    note("seq {d} set: {d}", .{ seq_id, S.llama_state_seq_set_data(ctx, host.items.ptr, hn, seq_id) });
}

// -----------------------------------------------------------------------------
// The cases

const Edits = struct {
    fn none(_: *llama.api.types.llama_context_params) void {}
    fn faOff(p: *llama.api.types.llama_context_params) void {
        p.flash_attn_type = llama.api.types.LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    fn faOn(p: *llama.api.types.llama_context_params) void {
        p.flash_attn_type = llama.api.types.LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    fn smallUbatch(p: *llama.api.types.llama_context_params) void {
        p.n_batch = 64;
        p.n_ubatch = 7;
    }
    fn twoSeqs(p: *llama.api.types.llama_context_params) void {
        p.n_seq_max = 2;
        p.n_ctx = 1024;
    }
    /// Every token an output with a stream per sequence, which
    /// splits by sequence (`init_batch`'s `embd_all`).
    fn twoSeqsEmbd(p: *llama.api.types.llama_context_params) void {
        twoSeqs(p);
        p.embeddings = true;
        p.pooling_type = llama.api.types.LLAMA_POOLING_TYPE_NONE;
    }
    fn threeSeqsUnified(p: *llama.api.types.llama_context_params) void {
        p.n_seq_max = 3;
        p.kv_unified = true;
    }
    fn rsSeq(p: *llama.api.types.llama_context_params) void {
        p.n_rs_seq = 4;
        p.n_seq_max = 2;
    }
    fn embd(p: *llama.api.types.llama_context_params) void {
        p.embeddings = true;
        p.pooling_type = llama.api.types.LLAMA_POOLING_TYPE_NONE;
    }
    fn embdMean(p: *llama.api.types.llama_context_params) void {
        p.embeddings = true;
        p.pooling_type = llama.api.types.LLAMA_POOLING_TYPE_MEAN;
    }
    fn embdLast(p: *llama.api.types.llama_context_params) void {
        p.embeddings = true;
        p.pooling_type = llama.api.types.LLAMA_POOLING_TYPE_LAST;
    }
    fn quantKv(p: *llama.api.types.llama_context_params) void {
        p.type_k = ggml.types.GGML_TYPE_Q8_0;
        p.type_v = ggml.types.GGML_TYPE_Q8_0;
    }
    fn quantVNoFa(p: *llama.api.types.llama_context_params) void {
        p.type_v = ggml.types.GGML_TYPE_Q4_0;
        p.flash_attn_type = llama.api.types.LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    fn noOffloadKqv(p: *llama.api.types.llama_context_params) void {
        p.offload_kqv = false;
    }
    fn noOpOffload(p: *llama.api.types.llama_context_params) void {
        p.op_offload = false;
    }
    fn oneThread(p: *llama.api.types.llama_context_params) void {
        p.n_threads = 1;
        p.n_threads_batch = 1;
    }
    /// n_batch is clamped to n_ctx before n_ctx pads up to 256.
    fn tinyCtx(p: *llama.api.types.llama_context_params) void {
        p.n_ctx = 40;
        p.n_batch = 4096;
        p.n_ubatch = 32;
    }
    fn ropeOverride(p: *llama.api.types.llama_context_params) void {
        p.rope_freq_base = 20000.0;
        p.rope_freq_scale = 0.5;
        p.rope_scaling_type = llama.api.types.LLAMA_ROPE_SCALING_TYPE_YARN;
        p.yarn_orig_ctx = 2048;
    }
    fn nonCausal(p: *llama.api.types.llama_context_params) void {
        p.attention_type = llama.api.types.LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    }
    fn outputsMax(p: *llama.api.types.llama_context_params) void {
        // The script's widest batch outputs five.
        p.n_outputs_max = 5;
    }
    fn badBatch(p: *llama.api.types.llama_context_params) void {
        p.n_batch = 0;
        p.n_ubatch = 0;
    }
    fn tooManySeqs(p: *llama.api.types.llama_context_params) void {
        p.n_seq_max = 300;
    }
};

const cases = [_]Case{
    .{ .name = "default", .edit = Edits.none },
    .{ .name = "flash attention off", .edit = Edits.faOff },
    .{ .name = "flash attention on", .edit = Edits.faOn },
    .{ .name = "n_ubatch 7", .edit = Edits.smallUbatch, .memoryless_ok = false },
    .{ .name = "two sequences", .edit = Edits.twoSeqs, .multi_seq = true },
    .{ .name = "two sequences, embeddings", .edit = Edits.twoSeqsEmbd, .multi_seq = true },
    .{ .name = "shared history", .edit = Edits.twoSeqs, .multi_seq = true, .shared_history = true, .explicit = true },
    .{ .name = "three sequences, unified", .edit = Edits.threeSeqsUnified, .multi_seq = true },
    .{ .name = "n_rs_seq 4", .edit = Edits.rsSeq, .multi_seq = true },
    .{ .name = "embeddings", .edit = Edits.embd },
    .{ .name = "embeddings, mean", .edit = Edits.embdMean },
    .{ .name = "embeddings, last", .edit = Edits.embdLast },
    .{ .name = "q8_0 cache", .edit = Edits.quantKv },
    .{ .name = "q8_0 cache, attn rot off", .edit = Edits.quantKv, .attn_rot_off = true },
    .{ .name = "q4_0 V without FA", .edit = Edits.quantVNoFa },
    .{ .name = "no KQV offload", .edit = Edits.noOffloadKqv, .tensor_ok = false },
    .{ .name = "no op offload", .edit = Edits.noOpOffload },
    .{ .name = "one thread", .edit = Edits.oneThread },
    .{ .name = "n_ctx 40", .edit = Edits.tinyCtx },
    .{ .name = "rope override, yarn", .edit = Edits.ropeOverride },
    .{ .name = "non-causal", .edit = Edits.nonCausal },
    .{ .name = "n_outputs_max 5", .edit = Edits.outputsMax, .memoryless_ok = false },
    .{ .name = "n_batch 0", .edit = Edits.badBatch },
    .{ .name = "n_seq_max 300", .edit = Edits.tooManySeqs },
    .{ .name = "layer inputs", .edit = Edits.none, .layer_inp = true },
    .{ .name = "layer inputs, device", .edit = Edits.none, .layer_inp = true, .layer_inp_dev = true, .tensor_ok = false },
    .{ .name = "layer inputs, device, 8", .edit = Edits.none, .layer_inp = true, .layer_inp_dev = true, .layer_inp_max = 8 },
};

const ModelCfg = struct {
    name: []const u8,
    edit: *const fn (*llama.api.types.llama_model_params) void,
    /// Context parameters every case of this configuration gets, after the
    /// case's own.
    ctx_edit: ?*const fn (*llama.api.types.llama_context_params) void = null,
    /// Only for an explicit `--model`: a configuration the model at hand
    /// may not support (the MoE cache needs a MoE model).
    explicit: bool = false,
    /// `no_alloc`: only the context's construction and memory breakdown.
    no_alloc: bool = false,
    /// Whether `cb_eval` asks for every node. The meta device cannot
    /// compute a graph the scheduler has cut at every node -- the C++
    /// asserts `i_start == cgraph->n_nodes` -- so under tensor
    /// parallelism only what the graph outputs is compared.
    nodes: bool = true,
};

const ModelEdits = struct {
    fn gpu(_: *llama.api.types.llama_model_params) void {}
    fn cpu(p: *llama.api.types.llama_model_params) void {
        p.n_gpu_layers = 0;
    }
    fn partial(p: *llama.api.types.llama_model_params) void {
        p.n_gpu_layers = 10;
    }
    /// Two layers on the GPU: a fixture's split falls among its layers, so
    /// DeepSeek-V4.1's KV sources and readers land on different devices and
    /// the mirrors are built.
    fn partial2(p: *llama.api.types.llama_model_params) void {
        p.n_gpu_layers = 2;
    }
    /// A six-layer fixture split at layer 3: DeepSeek-V4.1's KV source layer 2
    /// and layer 3, which reads it, land on different devices, the only case
    /// with a compressed-KV mirror (`get_comp_read_layer`). Four layers offload
    /// the last three and the output.
    fn split3(p: *llama.api.types.llama_model_params) void {
        p.n_gpu_layers = 4;
    }
    var overrides: [2]llama.api.types.llama_model_tensor_buft_override = undefined;
    /// The norm weights in host memory: the case where `graph_get_cb`'s
    /// pinning of a layer's norm to the layer's device decides where it
    /// runs.
    fn normOnCpu(p: *llama.api.types.llama_model_params) void {
        overrides[0] = .{ .pattern = "attn_norm|post_attention_norm", .buft = reference.c("ggml_backend_cpu_buffer_type")() };
        overrides[1] = .{ .pattern = null, .buft = null };
        p.tensor_buft_overrides = &overrides;
    }
    var tensor_devices: [3]ggml.backend.ggml_backend_dev_t = .{ null, null, null };
    /// `LLAMA_SPLIT_MODE_TENSOR` over the GPU and the CPU: a meta device,
    /// with every weight and cache tensor sliced by
    /// `llama_meta_device_get_split_state`. The multi-GPU path, on the two
    /// devices this machine has.
    /// The GB10's CUDA device is integrated (`IGPU`), so a `GPU` lookup
    /// alone found nothing there and left an empty list.
    fn tensorSplit(p: *llama.api.types.llama_model_params) void {
        tensor_devices[0] = reference.c("ggml_backend_dev_by_type")(ggml.backend.GGML_BACKEND_DEVICE_TYPE_GPU) orelse
            reference.c("ggml_backend_dev_by_type")(ggml.backend.GGML_BACKEND_DEVICE_TYPE_IGPU);
        tensor_devices[1] = reference.c("ggml_backend_dev_by_type")(ggml.backend.GGML_BACKEND_DEVICE_TYPE_CPU);
        p.devices = &tensor_devices;
        p.split_mode = llama.api.types.LLAMA_SPLIT_MODE_TENSOR;
    }
    var split_ratio: [16]f32 = .{ 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    /// The same, uneven: a quarter on the CPU.
    fn tensorSplitUneven(p: *llama.api.types.llama_model_params) void {
        tensorSplit(p);
        p.tensor_split = &split_ratio;
    }
    var expert_overrides: [2]llama.api.types.llama_model_tensor_buft_override = undefined;
    /// The experts in host memory, as `--cpu-moe` puts them: the layers
    /// the MoE cache caches on the GPU.
    var no_rope_overrides: [2]llama.api.types.llama_model_kv_override = undefined;
    /// A Granite with `rope_finetuned` off has no layer with RoPE, so
    /// a K-shift has nothing to rotate and must build no graph.
    fn noRope(p: *llama.api.types.llama_model_params) void {
        no_rope_overrides = std.mem.zeroes(@TypeOf(no_rope_overrides));
        const key = "granite.rope.scaling.finetuned";
        @memcpy(no_rope_overrides[0].key[0..key.len], key);
        no_rope_overrides[0].tag = llama.api.types.LLAMA_KV_OVERRIDE_TYPE_BOOL;
        p.kv_overrides = &no_rope_overrides;
    }
    /// What `common_fit_params` measures with: dummy buffers, no mapping.
    fn noAlloc(p: *llama.api.types.llama_model_params) void {
        p.no_alloc = true;
        p.load_mode = llama.api.types.LLAMA_LOAD_MODE_NONE;
    }
    fn noAllocHostExperts(p: *llama.api.types.llama_model_params) void {
        noAlloc(p);
        hostExperts(p);
    }
    fn hostExperts(p: *llama.api.types.llama_model_params) void {
        expert_overrides[0] = .{ .pattern = "\\.ffn_(up|down|gate|gate_up)_exps", .buft = reference.c("ggml_backend_cpu_buffer_type")() };
        expert_overrides[1] = .{ .pattern = null, .buft = null };
        p.tensor_buft_overrides = &expert_overrides;
    }
    /// A MoE cache too small for every expert, so the SLRU evicts, and
    /// ubatches of two tokens, so the cache is used: it reads the cache
    /// only for 32 tokens or fewer. `upstream`'s own test uses the same
    /// n_ubatch (tests/test-llama-archs.cpp:805 @cd959bae9).
    fn moeCacheCtx(p: *llama.api.types.llama_context_params) void {
        p.moe_cache_size = moe_cache_size;
        // non-causal attention needs the whole batch in one ubatch (the
        // C++ asserts it, llama-context.cpp:1898), so that case keeps its
        // ubatch, and its large batches read the cache through
        // `copy_experts` instead
        if (p.attention_type != llama.api.types.LLAMA_ATTENTION_TYPE_NON_CAUSAL and p.n_batch != 0) p.n_ubatch = 2;
    }
    /// The budget: `MOE_CACHE_SIZE` bytes, or 1 MiB.
    var moe_cache_size: usize = 1 << 20;
    /// `moeCacheCtx` with part of the misses computed on the CPU (e95426f16):
    /// `MOE_CACHE_CPU_SHARE`, or one half.
    /// The zero slots the CPU part keeps beside the cached ones need room:
    /// at least 2 MiB, so deepseek2-moe's cache still holds a token's
    /// experts.
    fn moeCacheCpuCtx(p: *llama.api.types.llama_context_params) void {
        moeCacheCtx(p);
        p.moe_cache_size = @max(moe_cache_size, 2 << 20);
        p.moe_cache_cpu_share = moe_cache_cpu_share;
    }
    var moe_cache_cpu_share: f32 = 0.5;

    var proxy_devices: [2]ggml.backend.ggml_backend_dev_t = .{ null, null };
    /// Every layer on testing/harness/proxy_dev.c's device, which declines the
    /// fused Gated Delta Net.
    fn proxy(p: *llama.api.types.llama_model_params) void {
        proxy_devices[0] = harness_proxy_device();
        p.devices = &proxy_devices;
    }
};

extern fn harness_proxy_device() ggml.backend.ggml_backend_dev_t;

extern fn _Z33llama_meta_device_get_split_statePK11ggml_tensorPv(tensor: ?*const ggml.types.ggml_tensor, ud: ?*anyopaque) ggml.backend.ggml_backend_meta_split_state;

/// Every weight's split state and the memory tensors', for 2 to 4 devices,
/// from `llama_meta_device_get_split_state` and the port's: the slicing a
/// multi-GPU machine would use, compared without one.
fn splitStates(rm: *llama.api.types.llama_model, pm: *llama.model.Model) void {
    const before = failures;
    var n: usize = 0;
    const hp = &pm.hparams;
    // The memory tensors, named as the caches name them.
    const ctx = reference.c("ggml_init")(.{ .mem_size = 4 * hp.n_layer_all * reference.c("ggml_tensor_overhead")(), .mem_buffer = null, .no_alloc = true }).?;
    defer reference.c("ggml_free")(ctx);
    var extra: std.ArrayList(*ggml.types.ggml_tensor) = .empty;
    defer extra.deinit(std.heap.c_allocator);
    for (0..hp.n_layer_all) |il| {
        const l: u32 = @intCast(il);
        if (hp.isRecr(l)) {
            const r = reference.c("ggml_new_tensor_1d")(ctx, ggml.types.GGML_TYPE_F32, hp.nEmbdR());
            _ = reference.c("ggml_format_name")(r, "cache_r_l%d", @as(c_int, @intCast(il)));
            const sx = reference.c("ggml_new_tensor_1d")(ctx, ggml.types.GGML_TYPE_F32, hp.nEmbdS());
            _ = reference.c("ggml_format_name")(sx, "cache_s_l%d", @as(c_int, @intCast(il)));
            extra.appendSlice(std.heap.c_allocator, &.{ r, sx }) catch unreachable;
        } else {
            const k = reference.c("ggml_new_tensor_2d")(ctx, ggml.types.GGML_TYPE_F16, hp.nEmbdKGqa(l), 256);
            _ = reference.c("ggml_format_name")(k, "cache_k_l%d", @as(c_int, @intCast(il)));
            const v = reference.c("ggml_new_tensor_2d")(ctx, ggml.types.GGML_TYPE_F16, hp.nEmbdVGqa(l), 256);
            _ = reference.c("ggml_format_name")(v, "cache_v_l%d", @as(c_int, @intCast(il)));
            extra.appendSlice(std.heap.c_allocator, &.{ k, v }) catch unreachable;
        }
    }
    var n_devices: usize = 2;
    while (n_devices <= 4) : (n_devices += 1) {
        var ref_ud: llama.meta_split.Userdata = .{ .n_devices = n_devices, .model = @ptrCast(@alignCast(rm)) };
        var port_ud: llama.meta_split.Userdata = .{ .n_devices = n_devices, .model = pm };
        const lists = [_][]const *ggml.types.ggml_tensor{ pm.tensors_by_name.items, extra.items };
        for (lists) |list| for (list) |t| {
            const a = _Z33llama_meta_device_get_split_statePK11ggml_tensorPv(t, &ref_ud);
            const b = llama.meta_split.getSplitState(t, &port_ud);
            n += 1;
            checks += 1;
            if (!std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&b))) {
                failures += 1;
                if (failures - before <= 5) {
                    std.debug.print("FAIL split state {s}, {d} devices: ref axis {d} n_segments {d} ne {any} nr {any}\n                                   port axis {d} n_segments {d} ne {any} nr {any}\n", .{
                        std.mem.sliceTo(&t.name, 0), n_devices, a.axis, a.n_segments, a.ne[0..8], a.nr[0..4], b.axis, b.n_segments, b.ne[0..8], b.nr[0..4],
                    });
                }
            }
        };
    }
    std.debug.print("  {s:<40} {s:<4} {d:>7} tensors\n", .{ "split states", if (failures == before) "ok" else "FAIL", n });
}

// -----------------------------------------------------------------------------
// prism.hadamard

/// `--section-order <order>`: `src` with `<arch>.rope.section_order` set
/// (MiniCPM-V 4.7's `zyxt`), written to `dst`, for an M-RoPE model:
/// the embedding rows of the mixed batches then have their positions
/// reordered into the model's section order.
fn deriveSectionOrder(src: [:0]const u8, dst: [:0]const u8, order: []const u8) void {
    var data_ctx: ?*ggml.types.ggml_context = null;
    const g = reference.c("gguf_init_from_file")(src.ptr, .{ .no_alloc = false, .ctx = &data_ctx }) orelse @panic("cannot read the model for --section-order");
    defer reference.c("gguf_free")(g);
    defer reference.c("ggml_free")(data_ctx);
    const out = reference.c("gguf_init_empty")().?;
    defer reference.c("gguf_free")(out);
    reference.c("gguf_set_kv")(out, g);
    var ti: i64 = 0;
    while (ti < reference.c("gguf_get_n_tensors")(g)) : (ti += 1) {
        reference.c("gguf_add_tensor")(out, reference.c("ggml_get_tensor")(data_ctx.?, reference.c("gguf_get_tensor_name")(g, ti)).?);
    }
    const arch_k = reference.c("gguf_find_key")(g, "general.architecture");
    var kb: [96]u8 = undefined;
    var vb: [16]u8 = undefined;
    const key = std.fmt.bufPrintSentinel(&kb, "{s}.rope.section_order", .{std.mem.span(reference.c("gguf_get_val_str")(g, arch_k))}, 0) catch unreachable;
    const val = std.fmt.bufPrintSentinel(&vb, "{s}", .{order}, 0) catch unreachable;
    reference.c("gguf_set_val_str")(out, key.ptr, val.ptr);
    if (!reference.c("gguf_write_to_file")(out, dst.ptr, false)) @panic("cannot write the --section-order model");
    std.debug.print("  --section-order: {s} = {s}, written to {s}\n", .{ key, val, dst });
}

const model_cfgs = [_]ModelCfg{
    .{ .name = "gpu", .edit = ModelEdits.gpu },
    .{ .name = "cpu", .edit = ModelEdits.cpu },
    .{ .name = "partial", .edit = ModelEdits.partial },
    .{ .name = "proxy", .edit = ModelEdits.proxy },
    .{ .name = "split3", .edit = ModelEdits.split3, .explicit = true },
    .{ .name = "norm-on-cpu", .edit = ModelEdits.normOnCpu },
    .{ .name = "tensor", .edit = ModelEdits.tensorSplit, .nodes = false },
    .{ .name = "tensor-uneven", .edit = ModelEdits.tensorSplitUneven, .nodes = false },
    .{ .name = "moe-cache", .edit = ModelEdits.hostExperts, .ctx_edit = ModelEdits.moeCacheCtx, .explicit = true },
    .{ .name = "moe-cache-cpu", .edit = ModelEdits.hostExperts, .ctx_edit = ModelEdits.moeCacheCpuCtx, .explicit = true },
    .{ .name = "host-experts", .edit = ModelEdits.hostExperts, .explicit = true },
    .{ .name = "partial-2", .edit = ModelEdits.partial2, .explicit = true },
    .{ .name = "no-rope", .edit = ModelEdits.noRope, .explicit = true },
    .{ .name = "no-alloc", .edit = ModelEdits.noAlloc, .explicit = true, .no_alloc = true },
    .{ .name = "no-alloc-moe-cache", .edit = ModelEdits.noAllocHostExperts, .ctx_edit = ModelEdits.moeCacheCtx, .explicit = true, .no_alloc = true },
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: context_diff <model.gguf> [--quick] [--model gpu|cpu|partial|proxy] [--case substring]\n", .{});
        std.process.exit(2);
    }
    var path = try std.heap.c_allocator.dupeSentinel(u8, args[1], 0);
    var hadamard = false;
    var hadamard_tied = false;
    var section_order: ?[]const u8 = null;
    var target_path: ?[:0]const u8 = null;
    var quick = false;
    var only: ?[]const u8 = null;
    var only_exact = false;
    var skip_case: ?[]const u8 = null;
    var only_model: ?[]const u8 = null;
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--quick")) quick = true;
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            only_model = args[i + 1];
            i += 1;
        }
        if (std.mem.eql(u8, args[i], "--case") and i + 1 < args.len) {
            only = args[i + 1];
            i += 1;
        }
        // The exact name, for running one case alone.
        if (std.mem.eql(u8, args[i], "--case-exact") and i + 1 < args.len) {
            only = args[i + 1];
            only_exact = true;
            i += 1;
        }
        // One case left out, by exact name: the C++ itself is
        // nondeterministic there (testing/scripts/arch-model-diff's list says why).
        if (std.mem.eql(u8, args[i], "--skip-case") and i + 1 < args.len) {
            skip_case = args[i + 1];
            i += 1;
        }
        // The model with prism.hadamard metadata added, see derive_hadamard.zig.
        if (std.mem.eql(u8, args[i], "--hadamard")) hadamard = true;
        // A target model for a draft that needs one (see `script`).
        if (std.mem.eql(u8, args[i], "--target") and i + 1 < args.len) {
            target_path = try std.heap.c_allocator.dupeSentinel(u8, args[i + 1], 0);
            i += 1;
        }
        if (std.mem.eql(u8, args[i], "--section-order") and i + 1 < args.len) {
            section_order = args[i + 1];
            i += 1;
        }
        if (std.mem.eql(u8, args[i], "--hadamard-tied")) {
            hadamard = true;
            hadamard_tied = true;
        }
        // The case names, one a line, for a script that runs them one by one.
        if (std.mem.eql(u8, args[i], "--list-cases")) {
            for (cases) |cs| std.debug.print("{s}\n", .{cs.name});
            std.process.exit(0);
        }
    }

    // CONTEXT_DIFF_OUT=<dir> keeps both transcripts of every case.
    const out_dir: ?[]const u8 = if (std.c.getenv("CONTEXT_DIFF_OUT")) |d| std.mem.span(d) else null;
    // CONTEXT_DIFF_TMP=<dir> holds the state files each side writes.
    if (std.c.getenv("CONTEXT_DIFF_TMP")) |d| tmp_dir = std.mem.span(d);
    if (hadamard) {
        const dst = try std.fmt.allocPrintSentinel(std.heap.c_allocator, "{s}/hadamard.gguf", .{tmp_dir}, 0);
        derive_hadamard.deriveHadamard(path, dst, hadamard_tied);
        path = dst;
    }
    if (section_order) |so| {
        const dst = try std.fmt.allocPrintSentinel(std.heap.c_allocator, "{s}/section-order.gguf", .{tmp_dir}, 0);
        deriveSectionOrder(path, dst, so);
        path = dst;
    }
    model_path = path;
    live = std.c.getenv("CONTEXT_DIFF_LIVE") != null;
    const port_first = std.c.getenv("CONTEXT_DIFF_PORT_FIRST") != null;

    if (std.c.getenv("MOE_CACHE_SIZE")) |v| ModelEdits.moe_cache_size = std.fmt.parseInt(usize, std.mem.span(v), 10) catch ModelEdits.moe_cache_size;
    if (std.c.getenv("MOE_CACHE_CPU_SHARE")) |v| ModelEdits.moe_cache_cpu_share = std.fmt.parseFloat(f32, std.mem.span(v)) catch ModelEdits.moe_cache_cpu_share;

    reference.c("llama_log_set")(logCb, null);

    llama.api.impl.llama_log_set(logCb, null);
    reference.c("ggml_log_set")(logCb, null);
    reference.c("llama_backend_init")();

    // CONTEXT_DIFF_SIDE=ref|port loads and runs that side alone: a side
    // that aborts while loading must not take the other's run with it,
    // or a port load abort reads as the C++'s.
    const side_only: ?[]const u8 = if (std.c.getenv("CONTEXT_DIFF_SIDE")) |one| std.mem.span(one) else null;
    const load_ref = side_only == null or !std.mem.eql(u8, side_only.?, "port");
    const load_port = side_only == null or std.mem.eql(u8, side_only.?, "port");

    for (model_cfgs) |mc| {
        if (only_model) |o| {
            if (!std.mem.eql(u8, mc.name, o)) continue;
        } else if (mc.explicit or (quick and !std.mem.eql(u8, mc.name, "gpu"))) continue;
        model_ctx_edit = mc.ctx_edit;
        model_no_alloc = mc.no_alloc;
        var mp = reference.c("llama_model_default_params")();
        mc.edit(&mp);
        // What each side logs while loading, compared below.
        var ref_load: std.ArrayList(u8) = .empty;
        defer ref_load.deinit(std.heap.c_allocator);
        var port_load: std.ArrayList(u8) = .empty;
        defer port_load.deinit(std.heap.c_allocator);
        rec = &ref_load;
        const rm_opt: ?*llama.api.types.llama_model = if (!load_ref) null else reference.c("llama_model_load_from_file")(path.ptr, mp) orelse {
            // The last lines say why, as for the port below.
            var lines = std.mem.splitBackwardsScalar(u8, std.mem.trimEnd(u8, ref_load.items, "\n"), '\n');
            var tail: [3][]const u8 = undefined;
            var n: usize = 0;
            while (n < tail.len) : (n += 1) tail[n] = lines.next() orelse break;
            std.debug.print("FAIL: the C++ cannot load {s}\n", .{path});
            while (n > 0) : (n -= 1) std.debug.print("    ref: {s}\n", .{tail[n - 1]});
            std.process.exit(1);
        };
        defer if (rm_opt) |m| reference.c("llama_model_free")(m);
        var splits: std.ArrayList([:0]const u8) = .empty;
        defer {
            for (splits.items) |s| std.heap.c_allocator.free(s);
            splits.deinit(std.heap.c_allocator);
        }
        rec = &port_load;
        const pm_opt: ?*llama.model.Model = if (!load_port) null else llama.model.loadFromFileImpl(.{ .path = path }, &splits, null, null, mp) orelse {
            // The last lines say why: an architecture without a ported
            // `load_arch_hparams` stops with a message naming it, which is
            // how `testing/scripts/arch-model-diff` tells unported from broken.
            var lines = std.mem.splitBackwardsScalar(u8, std.mem.trimEnd(u8, port_load.items, "\n"), '\n');
            var tail: [3][]const u8 = undefined;
            var n: usize = 0;
            while (n < tail.len) : (n += 1) tail[n] = lines.next() orelse break;
            std.debug.print("FAIL: the port cannot load {s}\n", .{path});
            while (n > 0) : (n -= 1) std.debug.print("    port: {s}\n", .{tail[n - 1]});
            std.process.exit(1);
        };
        defer if (pm_opt) |m| llama.model.destroy(m);
        if (target_path) |tpath| {
            var tsplits: std.ArrayList([:0]const u8) = .empty;
            defer {
                for (tsplits.items) |ts| std.heap.c_allocator.free(ts);
                tsplits.deinit(std.heap.c_allocator);
            }
            var tlog: std.ArrayList(u8) = .empty;
            defer tlog.deinit(std.heap.c_allocator);
            rec = &tlog;
            if (load_ref) target_ref = reference.c("llama_model_load_from_file")(tpath.ptr, mp);
            if (load_port) target_port = llama.model.loadFromFileImpl(.{ .path = tpath }, &tsplits, null, null, mp);
            rec = null;
            if ((load_ref and target_ref == null) or (load_port and target_port == null)) {
                std.debug.print("FAIL: cannot load the target {s}\n", .{tpath});
                std.process.exit(1);
            }
        }
        defer {
            if (target_ref) |m| reference.c("llama_model_free")(m);
            if (target_port) |m| llama.model.destroy(m);
            target_ref = null;
            target_port = null;
        }
        rec = null;
        if (load_ref and load_port) {
            var rn = normalize(ref_load.items);
            defer rn.deinit(std.heap.c_allocator);
            var pn = normalize(port_load.items);
            defer pn.deinit(std.heap.c_allocator);
            var nb: [64]u8 = undefined;
            const before = failures;
            _ = firstDiff(try std.fmt.bufPrint(&nb, "{s}: load", .{mc.name}), rn.items, pn.items);
            std.debug.print("  {s:<40} {s:<4} {d:>7} lines\n", .{ try std.fmt.bufPrint(&nb, "{s}: load", .{mc.name}), if (failures == before) "ok" else "FAIL", std.mem.count(u8, rn.items, "\n") });
        }

        if (load_ref and load_port and std.mem.startsWith(u8, mc.name, "tensor")) splitStates(rm_opt.?, pm_opt.?);

        // Whichever side is loaded answers for the vocabulary.
        const VA = struct {
            fn vocabOf(r: ?*llama.api.types.llama_model, p_: ?*llama.model.Model) ?*const llama.api.types.llama_vocab {
                return if (r) |m| reference.c("llama_model_get_vocab")(m) else llama.api.model.llama_model_get_vocab(@ptrCast(p_.?));
            }
            fn nTokens(r: bool, v: ?*const llama.api.types.llama_vocab) i32 {
                return if (r) reference.c("llama_vocab_n_tokens")(v) else llama.api.vocab.llama_vocab_n_tokens(v);
            }
            fn vtype(r: bool, v: ?*const llama.api.types.llama_vocab) llama.api.types.llama_vocab_type {
                return if (r) reference.c("llama_vocab_type")(v) else llama.api.vocab.llama_vocab_type(v);
            }
        };
        const rm: *llama.api.types.llama_model = if (rm_opt) |m| m else @ptrCast(pm_opt.?);
        const pm: *llama.model.Model = if (pm_opt) |m| m else undefined;
        const vocab = VA.vocabOf(rm_opt, pm_opt);
        const n_vocab: usize = @intCast(VA.nTokens(load_ref, vocab));
        var tokens: [256]i32 = undefined;
        // `testing/scripts/arch-model-diff`'s fixtures have no tokenizer
        // (`no_vocab`), so they get a fixed sequence of ids instead, spread
        // over the whole vocabulary.
        const nt: c_int = if (VA.vtype(load_ref, vocab) == llama.api.types.LLAMA_VOCAB_TYPE_NONE) blk: {
            const n = 24;
            for (0..n) |k| tokens[k] = @intCast((k * 37 + 11) % n_vocab);
            break :blk n;
        } else if (load_ref)
            reference.c("llama_tokenize")(vocab, prompt_text, prompt_text.len, &tokens, tokens.len, true, false)
        else
            llama.api.vocab.llama_tokenize(vocab, prompt_text, prompt_text.len, &tokens, tokens.len, true, false);
        if (nt <= 8) {
            std.debug.print("FAIL: tokenizing the prompt gave {d}\n", .{nt});
            std.process.exit(1);
        }
        const n_embd: usize = @intCast(if (load_ref) reference.c("llama_model_n_embd_out")(rm) else llama.api.model.llama_model_n_embd_out(rm));
        var arch_buf: [256]u8 = undefined;
        const model_arch = if (load_ref) metaStr(Ref, rm, "general.architecture", &arch_buf) else metaStr(llama.api.model, rm, "general.architecture", &arch_buf);
        embd_out_wider = for (embd_out_wider_archs) |a| {
            if (std.mem.eql(u8, a, model_arch)) break true;
        } else false;
        dsv4_cache = for (dsv4_cache_archs) |a| {
            if (std.mem.eql(u8, a, model_arch)) break true;
        } else false;

        // A first context initializes what each backend initializes once
        // per process, which logs.
        var memoryless = false;
        {
            var p = reference.c("llama_context_default_params")();
            p.n_ctx = 256;
            // A port-only run must not run the C++ at all, or a fixture the
            // C++ aborts on would abort here and read as the port's abort.
            if (!load_ref) {
                if (llama.api.context.llama_init_from_model(@ptrCast(pm), p)) |ctx| {
                    memoryless = llama.api.context.llama_get_memory(ctx) == null;
                    llama.api.context.llama_free(ctx);
                }
            } else if (reference.c("llama_init_from_model")(rm, p)) |ctx| {
                memoryless = reference.c("llama_get_memory")(ctx) == null;
                reference.c("llama_free")(ctx);
            }
        }
        var skipped: usize = 0;

        for (cases) |cs| {
            if (only) |o| {
                if (only_exact and !std.mem.eql(u8, cs.name, o)) continue;
                if (!only_exact and std.mem.find(u8, cs.name, o) == null) continue;
            }
            if (cs.explicit and !only_exact) continue;
            if (quick and !std.mem.eql(u8, cs.name, "default") and !cs.multi_seq) continue;
            if (!cs.tensor_ok and std.mem.startsWith(u8, mc.name, "tensor")) continue;
            split_tensor = std.mem.startsWith(u8, mc.name, "tensor");
            if (cs.layer_inp and !layerInpArch(model_arch)) continue;
            if (skip_case) |sk| if (std.mem.eql(u8, cs.name, sk)) {
                skipped += 1;
                continue;
            };
            if (!cs.memoryless_ok and memoryless) {
                skipped += 1;
                continue;
            }
            var ref: std.ArrayList(u8) = .empty;
            defer ref.deinit(std.heap.c_allocator);
            var port: std.ArrayList(u8) = .empty;
            defer port.deinit(std.heap.c_allocator);

            hash_nodes = mc.nodes;
            n_nodes_seen = 0;
            rec = &ref;
            // CONTEXT_DIFF_PORT_FIRST=1 runs the port's side first, to tell
            // a fault from an order dependence.
            var ref_nodes: usize = 0;
            // CONTEXT_DIFF_SIDE=ref|port runs one side and writes its
            // transcript to stdout as it goes, for a side that crashes.
            if (std.c.getenv("CONTEXT_DIFF_SIDE")) |one| {
                const which = std.mem.span(one);
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(std.heap.c_allocator);
                rec = &buf;
                side = which;
                stream_out = true;
                if (std.mem.eql(u8, which, "port")) {
                    script(llama.api.context, llama.api.state, @ptrCast(pm), cs, tokens[0..@intCast(nt)], n_vocab, n_embd);
                } else {
                    script(Ref, Ref, rm, cs, tokens[0..@intCast(nt)], n_vocab, n_embd);
                }
                rec = null;
                continue;
            }
            if (port_first) {
                rec = &port;
                side = "port";
                script(llama.api.context, llama.api.state, @ptrCast(pm), cs, tokens[0..@intCast(nt)], n_vocab, n_embd);
                n_nodes_seen = 0;
            }
            rec = &ref;
            side = "ref";
            script(Ref, Ref, rm, cs, tokens[0..@intCast(nt)], n_vocab, n_embd);
            ref_nodes = n_nodes_seen;
            if (!port_first) {
                n_nodes_seen = 0;
                rec = &port;
                side = "port";
                script(llama.api.context, llama.api.state, @ptrCast(pm), cs, tokens[0..@intCast(nt)], n_vocab, n_embd);
            }
            rec = null;

            var rn = normalize(ref.items);
            defer rn.deinit(std.heap.c_allocator);
            var pn = normalize(port.items);
            defer pn.deinit(std.heap.c_allocator);

            if (out_dir) |d| {
                var pb: [512]u8 = undefined;
                const ref_path = try std.fmt.bufPrint(&pb, "{s}/{s}-{s}.ref", .{ d, mc.name, cs.name });
                try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = ref_path, .data = rn.items });
                const port_path = try std.fmt.bufPrint(&pb, "{s}/{s}-{s}.port", .{ d, mc.name, cs.name });
                try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = port_path, .data = pn.items });
            }

            var name_buf: [128]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "{s}: {s}", .{ mc.name, cs.name });
            const before = failures;
            checks += 1;
            // An encoder refuses a batch wider than n_ubatch (v1.1.0,
            // `llama_context::encode`, llama-context.cpp:1895 @171527522: -1 where v1.0.0
            // asserted), so the C++ computes nothing there by design.
            const encoder_refused = std.mem.find(u8, ref.items, "the encoder reads the batch in one pass") != null;
            if (ref_nodes == 0 and !model_no_alloc and !encoder_refused and std.mem.find(u8, ref.items, "init failed") == null) {
                failures += 1;
                std.debug.print("FAIL {s}: the C++ computed no node\n", .{name});
            }
            _ = firstDiff(name, rn.items, pn.items);
            const lines = std.mem.count(u8, rn.items, "\n");
            std.debug.print("  {s:<40} {s:<4} {d:>7} lines {d:>7} nodes\n", .{ name, if (failures == before) "ok" else "FAIL", lines, ref_nodes });
        }
        if (skipped != 0) std.debug.print("  {s}: {d} cases skipped: the C++ asserts on them for a model without memory, or is nondeterministic there\n", .{ mc.name, skipped });
    }

    std.debug.print("context-diff: {d} checks, {d} failures\n", .{ checks, failures });
    if (failures != 0) std.process.exit(1);
}
