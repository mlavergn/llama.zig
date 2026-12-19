//! Inkling2-Loop: Inkling2 with a looped core. The cache slots after the
//! physical layers repeat the core `[core_start, core_end)` for each later
//! pass, sharing its weights; every later pass restarts from the prelude
//! output and mixes a message from the previous pass into each core layer's
//! inputs.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/inkling2-loop.cpp` at v1.1.1
//! (`1579b0254`): `llama_model_inkling2_loop`'s `layer_phys`,
//! `load_arch_hparams`, `load_arch_tensors`, `post_arch_tensors` and
//! `build_arch_graph`, and its `graph`. Also from
//! `llama.cpp/src/models/models.h`: its members and `n_layer_phys`.

const std = @import("std");
const llama = @import("../module.zig");
const ggml = @import("ggml");

const src = "models/inkling2-loop.cpp";

fn oom() noreturn {
    llama.impl.abort(src, 0, "out of memory");
}

/// Mirrors `llama_model_inkling2_loop`'s members, with their defaults --
/// `n_phys`, `core_start`, `core_end`, `n_passes`, `gate_rank`, `varying`
/// and `loop_layers` (src/models/models.h:2738, 2739, 2740, 2741, 2742,
/// 2743, 2746 @1579b0254) -- which only this file and `inkling2.zig` read
/// or write. The loop layers' tensors are the model's; the list is owned.
pub const State = struct {
    n_phys: c_int = 0,
    core_start: u32 = 0,
    core_end: u32 = 0,
    n_passes: u32 = 0,
    gate_rank: u32 = 0,
    /// Trained for a varying number of passes.
    varying: bool = false,

    /// Indexed by physical layer - core_start.
    loop_layers: std.ArrayList(llama.models.inkling2.LoopLayer) = .empty,

    /// Frees the loop layer list.
    ///
    /// Return: nothing.
    pub fn deinit(self: *State) void {
        self.loop_layers.deinit(std.heap.c_allocator);
        self.* = .{};
    }
};

/// The model's `State`.
///
/// Parameters:
/// - `model`: an inkling2_loop model, borrowed.
///
/// Return: its members, borrowed for the model's lifetime.
pub fn state(model: *const llama.model.Model) *const State {
    return &model.inkling2_loop;
}

fn stateMut(model: *llama.model.Model) *State {
    return &model.inkling2_loop;
}

/// Ports `llama_model_inkling2_loop`'s `layer_phys`
/// (models/inkling2-loop.cpp:3 @1579b0254): the physical layer of cache
/// slot `il`.
///
/// Parameters:
/// - `st`: the model's members.
/// - `il`: the cache slot.
///
/// Return: the physical layer.
pub fn layerPhys(st: *const State, il: c_int) c_int {
    if (il < st.n_phys) return il;
    const core: c_int = @intCast(st.core_end - st.core_start);
    return @as(c_int, @intCast(st.core_start)) + @rem(il - st.n_phys, core);
}

/// Ports `llama_model_inkling2_loop`'s `load_arch_hparams`
/// (models/inkling2-loop.cpp:7 @1579b0254): Inkling2's, then the loop's
/// keys, and the hyperparameter arrays expanded to the cache slots.
///
/// Parameters:
/// - `self`: the model whose hyperparameters are read.
/// - `ml`: the loader, borrowed.
/// - `exc`: where a throw is recorded.
///
/// Return: nothing, or `error.Thrown` where the C++ throws.
pub fn loadArchHparams(self: *llama.model.Model, ml: *const llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    try llama.models.inkling2.loadArchHparams(self, ml, exc);

    const meta = &ml.meta;
    const hp = &self.hparams;
    const st = stateMut(self);

    st.core_start = (try meta.getKey(u32, .loop_start, true, exc)).?;
    st.core_end = (try meta.getKey(u32, .loop_end, true, exc)).?;
    st.n_passes = (try meta.getKey(u32, .loop_count, true, exc)).?;
    st.gate_rank = (try meta.getKey(u32, .loop_gate_rank, true, exc)).?;
    if (try meta.getKey(bool, .loop_varying, false, exc)) |v| st.varying = v;

    st.n_phys = @intCast(hp.nLayer());
    const block: u32 = hp.attn_res_block_size;
    // A fixed loop needs at least 2 passes, a variable loop at least 1.
    const min_passes: u32 = if (st.varying) 1 else 2;
    if (st.n_passes < min_passes or st.gate_rank == 0 or st.core_start == 0 or st.core_start >= st.core_end or st.core_end > @as(u32, @intCast(st.n_phys)) or
        st.core_start % block != 0 or st.core_end % block != 0 or hp.n_layer_nextn != 0)
    {
        return exc.throw(.runtime_error, "inkling2_loop: invalid loop core [{d}, {d}) with block size {d}, {d} passes or gate rank {d} for {d} layers", .{ st.core_start, st.core_end, block, st.n_passes, st.gate_rank, st.n_phys });
    }
    const n_slot: usize = @as(usize, @intCast(st.n_phys)) + @as(usize, st.n_passes - 1) * (st.core_end - st.core_start);
    if (n_slot > llama.hparams.max_layers) {
        return exc.throw(.runtime_error, "inkling2_loop: {d} cache slots exceed the maximum of {d}", .{ n_slot, llama.hparams.max_layers });
    }

    // Expand to the cache slots before load_tensors() allocates the layers
    // and the memory.
    hp.n_layer_all = @intCast(n_slot);
    var il: c_int = st.n_phys;
    while (il < @as(c_int, @intCast(n_slot))) : (il += 1) {
        const i: usize = @intCast(il);
        const p: usize = @intCast(layerPhys(st, il));
        hp.n_head_arr[i] = hp.n_head_arr[p];
        hp.n_head_kv_arr[i] = hp.n_head_kv_arr[p];
        hp.n_ff_arr[i] = hp.n_ff_arr[p];
        hp.n_ff_exp_arr[i] = hp.n_ff_exp_arr[p];
        hp.n_expert_used_arr[i] = hp.n_expert_used_arr[p];
        hp.is_swa_impl[i] = hp.is_swa_impl[p];
        hp.is_recr_impl[i] = hp.is_recr_impl[p];
    }
}

/// Ports `llama_model_inkling2_loop`'s `load_arch_tensors`
/// (models/inkling2-loop.cpp:43 @1579b0254): Inkling2's for the physical
/// layers, then the message queries and controllers of the core layers.
///
/// Parameters:
/// - `self`: the model whose tensors are created.
/// - `ml`: the loader.
/// - `exc`: where a throw is recorded.
///
/// Return: nothing, or `error.Thrown` where the C++ throws.
pub fn loadArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    try llama.models.inkling2.loadArchTensors(self, ml, exc);

    const st = stateMut(self);
    const n_embd: i64 = self.hparams.n_embd;
    const rank: i64 = st.gate_rank;
    const n_ctrl = llama.models.inkling2.loop_ctrl_count;
    const down = [n_ctrl]llama.arch_table.Tensor{ .loop_q_ctrl_down, .loop_k_ctrl_down, .loop_v_ctrl_down, .loop_ffn_ctrl_down };
    const gain = [n_ctrl]llama.arch_table.Tensor{ .loop_q_ctrl_gain, .loop_k_ctrl_gain, .loop_v_ctrl_gain, .loop_ffn_ctrl_gain };
    const forget = [n_ctrl]llama.arch_table.Tensor{ .loop_q_ctrl_forget, .loop_k_ctrl_forget, .loop_v_ctrl_forget, .loop_ffn_ctrl_forget };

    st.loop_layers.resize(std.heap.c_allocator, st.core_end - st.core_start) catch oom();
    @memset(st.loop_layers.items, .{});
    var il: u32 = st.core_start;
    while (il < st.core_end) : (il += 1) {
        const bid: i32 = @intCast(il);
        const l = &st.loop_layers.items[il - st.core_start];
        // The q, k, v and ffn message queries.
        l.msg_query = try self.createTensor(.{ .tensor = .loop_msg_query, .suffix = "weight", .bid = bid }, &.{ n_embd, @intCast(n_ctrl) }, llama.loader.tensor_no_scale, exc);
        for (0..n_ctrl) |c| {
            l.ctrl_down[c] = try self.createTensor(.{ .tensor = down[c], .suffix = "weight", .bid = bid }, &.{ 2 * n_embd, rank }, 0, exc);
            l.ctrl_gain[c] = try self.createTensor(.{ .tensor = gain[c], .suffix = "weight", .bid = bid }, &.{ rank, n_embd }, 0, exc);
            l.ctrl_forget[c] = try self.createTensor(.{ .tensor = forget[c], .suffix = "weight", .bid = bid }, &.{ rank, n_embd }, 0, exc);
        }
    }
}

/// Ports `llama_model_inkling2_loop`'s `post_arch_tensors`
/// (models/inkling2-loop.cpp:65 @1579b0254): the later cache slots share
/// the physical weights; each keeps its own KV and conv state.
///
/// Parameters:
/// - `self`: the model.
/// - `ml`: the loader; unread.
/// - `exc`: unused; nothing throws.
///
/// Return: nothing.
pub fn postArchTensors(self: *llama.model.Model, ml: *llama.loader.Loader, exc: *llama.impl.Exception) llama.impl.Thrown!void {
    _ = ml;
    _ = exc;
    const st = state(self);
    var il: c_int = st.n_phys;
    while (il < @as(c_int, @intCast(self.hparams.nLayer()))) : (il += 1) {
        self.layers[@intCast(il)] = self.layers[@intCast(layerPhys(st, il))];
    }
}

/// Ports `llama_model_inkling2`'s `graph_nodes_per_tensor`
/// (src/models/models.h:2671 @1579b0254), which `llama_model_inkling2_loop`
/// inherits.
///
/// Parameters:
/// - `model`: the model; unread.
///
/// Return: the graph size budget, in nodes per model tensor.
pub fn graphNodesPerTensor(model: *const llama.model.Model) u32 {
    return llama.models.inkling2.graphNodesPerTensor(model);
}

/// Ports `llama_model_inkling2_loop`'s `build_arch_graph`
/// (models/inkling2-loop.cpp:72 @1579b0254) and the constructor of its
/// `graph` (models/inkling2-loop.cpp:76 @1579b0254): the prelude, the core
/// once plainly and once per later pass with the previous pass's messages,
/// and the coda.
///
/// Parameters:
/// - `model`: the model, borrowed.
/// - `b`: the graph builder.
/// - `params`: the graph parameters; unread.
///
/// Return: nothing; the graph is in `b`'s result.
pub fn buildArchGraph(model: *const llama.model.Model, b: *const llama.graph.Builder, params: *const llama.graph.Params) void {
    _ = params;
    const T = *ggml.types.ggml_tensor;
    const m = state(model);
    const start: c_int = @intCast(m.core_start);
    const end: c_int = @intCast(m.core_end);

    var g: llama.models.inkling2.Graph = .{ .model = model, .b = b };
    defer g.deinit();

    var cur = g.buildInputs();
    var blocks: std.ArrayList(T) = .empty;
    defer blocks.deinit(std.heap.c_allocator);

    // DSpark target features are indexed by layer visit, not by cache slot.
    var visit: usize = 0;

    var il: c_int = 0;
    while (il < start) : (il += 1) {
        b.res.t_layer_inp[visit] = cur;
        visit += 1;
        cur = g.buildLayer(il, il, cur, &blocks, null, null);
    }

    // Every pass starts from the prelude output.
    const prelude = cur;
    const prelude_blocks = std.heap.c_allocator.dupe(T, blocks.items) catch oom();
    defer std.heap.c_allocator.free(prelude_blocks);

    var bank: std.ArrayList(T) = .empty;
    defer bank.deinit(std.heap.c_allocator);

    var pass: u32 = 0;
    while (pass < m.n_passes) : (pass += 1) {
        // The bank of the previous pass: its blocks after the first core
        // block, and its output.
        bank.clearRetainingCapacity();
        var bank_out: ?T = null;
        if (pass > 0) {
            bank.appendSlice(std.heap.c_allocator, blocks.items[prelude_blocks.len + 1 ..]) catch oom();
            bank_out = cur;
            cur = prelude;
            blocks.clearRetainingCapacity();
            blocks.appendSlice(std.heap.c_allocator, prelude_blocks) catch oom();
        }
        var ip: c_int = start;
        while (ip < end) : (ip += 1) {
            const slot: c_int = if (pass == 0) ip else m.n_phys + @as(c_int, @intCast(pass - 1)) * (end - start) + (ip - start);
            b.res.t_layer_inp[visit] = cur;
            visit += 1;
            if (pass == 0) {
                cur = g.buildLayer(slot, ip, cur, &blocks, null, null);
                continue;
            }
            const loop = &m.loop_layers.items[@intCast(ip - start)];
            const messages = g.mix(bank.items, bank_out.?, loop.msg_query.?);
            cur = g.buildLayer(slot, ip, cur, &blocks, messages, loop);
        }
    }

    il = end;
    while (il < m.n_phys) : (il += 1) {
        b.res.t_layer_inp[visit] = cur;
        visit += 1;
        cur = g.buildLayer(il, il, cur, &blocks, null, null);
    }
    llama.impl.assert(visit == b.n_layer, src, 121, "visit == n_layer");
    g.buildOutput(cur, blocks.items);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "layer_phys repeats the core after the physical layers" {
    const st: State = .{ .n_phys = 8, .core_start = 2, .core_end = 6, .n_passes = 3 };
    try std.testing.expectEqual(@as(c_int, 5), layerPhys(&st, 5));
    try std.testing.expectEqual(@as(c_int, 2), layerPhys(&st, 8));
    try std.testing.expectEqual(@as(c_int, 5), layerPhys(&st, 11));
    try std.testing.expectEqual(@as(c_int, 2), layerPhys(&st, 12));
}
