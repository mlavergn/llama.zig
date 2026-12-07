//! The VibeVoice-ASR audio tower: two causal
//! ConvNeXt pyramids (acoustic and semantic) over the raw 24 kHz waveform.
//! Each is a VAE tokenizer encoder; its latents go through their own
//! connector and the two are summed. Tensors are T-first `[T, C]` around the
//! convs and C-first `[C, T]` in the blocks.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/vibevoice-asr.cpp` and its
//! `mtmd_graph_vibevoice_asr` declaration in `models/models.h`, at v1.1.0
//! (`171527522`).
//!
//! The encoder streams: every causal conv's left context comes from a named
//! state input and its tail goes out as a state output. `state_in` is a
//! `std::map` read only through `at()`, so a hash map stands in;
//! `state_out` is a vector, iterated in insertion order, and stays a list.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");

/// Ports `cnx_slot` (vibevoice-asr.cpp:9 @171527522): `e<e>_<kind>_<i>`.
fn cnxSlot(gpa: std.mem.Allocator, e: c_int, kind: [*:0]const u8, i: c_int) mtmd.clip.Error![:0]u8 {
    return mtmd.impl.stringFormat(gpa, "e%d_%s_%d", .{ e, kind, i });
}

/// Ports `list_vibevoice_asr_state_slots` (vibevoice-asr.cpp:13 @171527522):
/// the left contexts of the causal convs of both encoders.
///
/// Parameters: `hparams` and `model` of the audio tower, borrowed.
/// Return: the slots; the caller frees them with `dispatch.freeSlots`.
pub fn listStateSlots(hparams: *const mtmd.model.Hparams, model: *const mtmd.model.Model) mtmd.clip.Error![]mtmd.models.dispatch.StateSlot {
    const gpa = std.heap.c_allocator;
    var slots: std.ArrayList(mtmd.models.dispatch.StateSlot) = .empty;
    errdefer {
        for (slots.items) |sl| gpa.free(sl.name);
        slots.deinit(gpa);
    }
    try slots.append(gpa, .{ .name = try gpa.dupeSentinel(u8, "pos", 0), .ne0 = 1, .ne1 = 1 }); // unused, set_enc_state_in() expects it
    const n_stage: c_int = @intCast(hparams.audio_patch_sizes.items.len);
    var e: c_int = 0;
    while (e < 2) : (e += 1) {
        const enc = &model.cnx_enc[@intCast(e)];
        var i: c_int = 0;
        while (i <= n_stage) : (i += 1) {
            const stride: i64 = if (i < n_stage) hparams.audio_patch_sizes.items[@intCast(i)] else 1;
            const w = enc.conv_w.items[@intCast(i)];
            try slots.append(gpa, .{ .name = try cnxSlot(gpa, e, "conv", i), .ne0 = mtmd.graph.ne(w, 0) - stride, .ne1 = mtmd.graph.ne(w, 1) });
        }
        for (enc.blocks.items, 0..) |*blk, il| {
            const w = blk.conv_w;
            try slots.append(gpa, .{ .name = try cnxSlot(gpa, e, "dw", @intCast(il)), .ne0 = mtmd.graph.ne(w, 0) - 1, .ne1 = mtmd.graph.ne(w, 1) });
        }
    }
    return slots.toOwnedSlice(gpa);
}

/// A named `state_out` entry.
const StateOut = struct { name: [:0]const u8, t: mtmd.graph.T };

/// The members `mtmd_graph_vibevoice_asr` adds to `mtmd_graph`
/// (mtmd/models/models.h:312 @171527522): the state tensors.
const Builder = struct {
    g: *mtmd.graph.Graph,
    arena: std.mem.Allocator,
    state_in: std.StringHashMapUnmanaged(mtmd.graph.T) = .empty,
    state_out: std.ArrayList(StateOut) = .empty,

    /// `std::map::at` on a missing key: an uncaught `std::out_of_range`.
    fn at(self: *const Builder, name: []const u8) mtmd.graph.T {
        return self.state_in.get(name) orelse mtmd.impl.abortUncaught("std::out_of_range", "map::at:  key not found");
    }

    /// Ports `with_left_ctx` (vibevoice-asr.cpp:32 @171527522), a member of
    /// `mtmd_graph_vibevoice_asr`: `x: [T, C] -> [left + T, C]`, the left
    /// context from the state, its new value the tail.
    fn withLeftCtx(self: *Builder, x_in: mtmd.graph.T, name: [:0]const u8) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const left = self.at(name);
        const x = llama.impl.llama_c.ggml_concat(ctx0, left, x_in, 0);
        const tail = llama.impl.llama_c.ggml_view_2d(ctx0, x, mtmd.graph.ne(left, 0), mtmd.graph.ne(x, 1), mtmd.graph.nb(x, 1), @as(usize, @intCast(mtmd.graph.ne(x, 0) - mtmd.graph.ne(left, 0))) * mtmd.graph.nb(x, 0));
        try self.state_out.append(self.arena, .{ .name = name, .t = llama.impl.llama_c.ggml_cont(ctx0, tail) });
        return x;
    }

    /// Ports `causal_conv` (vibevoice-asr.cpp:40 @171527522), a member of
    /// `mtmd_graph_vibevoice_asr`: `x: [T, IC], w: [K, IC, OC] -> [T / stride, OC]`.
    fn causalConv(self: *Builder, x_in: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, stride: c_int, name: [:0]const u8) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const x = try self.withLeftCtx(x_in, name);
        var y = llama.impl.llama_c.ggml_conv_1d(ctx0, w, x, stride, 0, 1);
        y = llama.impl.llama_c.ggml_reshape_2d(ctx0, y, mtmd.graph.ne(y, 0), mtmd.graph.ne(y, 1));
        return llama.impl.llama_c.ggml_add(ctx0, y, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
    }

    /// Ports `encode` (vibevoice-asr.cpp:48 @171527522), a member of
    /// `mtmd_graph_vibevoice_asr`: `x: [T, 1] -> [C_latent, T / hop]`.
    fn encode(self: *Builder, e: c_int, x: mtmd.graph.T) mtmd.clip.Error!mtmd.graph.T {
        const g = self.g;
        const ctx0 = g.ctx0;
        const hparams = g.hparams;
        const enc = &g.model.cnx_enc[@intCast(e)];
        const n_stage: c_int = @intCast(hparams.audio_patch_sizes.items.len);

        var cur = x;
        var bid: c_int = 0;
        var stage: c_int = 0;
        while (stage < n_stage) : (stage += 1) {
            const su: usize = @intCast(stage);
            cur = try self.causalConv(cur, enc.conv_w.items[su], enc.conv_b.items[su], hparams.audio_patch_sizes.items[su], try cnxSlot(self.arena, e, "conv", stage));
            cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur));
            g.cb(cur, "stage_in", stage);

            const n_pos = mtmd.graph.ne(cur, 1);
            var i: c_int = 0;
            while (i < hparams.audio_depths.items[su]) : ({
                i += 1;
                bid += 1;
            }) {
                const layer = &enc.blocks.items[@intCast(bid)];

                // causal depthwise conv mixer
                var h = g.buildNorm(cur, layer.ln_1_w, null, .rms, hparams.eps, bid);
                h = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, h));
                h = try self.withLeftCtx(h, try cnxSlot(self.arena, e, "dw", bid));
                h = llama.impl.llama_c.ggml_reshape_3d(ctx0, h, mtmd.graph.ne(h, 0), mtmd.graph.ne(h, 1), 1);
                h = llama.impl.llama_c.ggml_ssm_conv(ctx0, h, layer.conv_w);
                h = llama.impl.llama_c.ggml_reshape_2d(ctx0, h, mtmd.graph.ne(h, 0), n_pos);
                h = llama.impl.llama_c.ggml_add(ctx0, h, layer.conv_b);
                cur = llama.impl.llama_c.ggml_add(ctx0, cur, llama.impl.llama_c.ggml_mul(ctx0, h, layer.ls_1_w));

                h = g.buildNorm(cur, layer.ln_2_w, null, .rms, hparams.eps, bid);
                h = g.buildFfn(h, layer.ff_up_w, layer.ff_up_b, null, null, layer.ff_down_w, layer.ff_down_b, .gelu_erf, bid);
                cur = llama.impl.llama_c.ggml_add(ctx0, cur, llama.impl.llama_c.ggml_mul(ctx0, h, layer.ls_2_w));
                g.cb(cur, "block_out", bid);
            }

            cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur));
        }

        const nu: usize = @intCast(n_stage);
        cur = try self.causalConv(cur, enc.conv_w.items[nu], enc.conv_b.items[nu], 1, try cnxSlot(self.arena, e, "conv", n_stage));
        return llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur));
    }
};

/// The `drop_ctx` lambda (vibevoice-asr.cpp:108 @171527522) of `build`: the
/// leading context frames only warm up the causal convs.
fn dropCtx(ctx0: ?*llama.impl.llama_c.ggml_context, t: mtmd.graph.T, n_frames: i64, n_ctx: i64) mtmd.graph.T {
    return llama.impl.llama_c.ggml_view_2d(ctx0, t, mtmd.graph.ne(t, 0), n_frames - n_ctx, mtmd.graph.nb(t, 1), @as(usize, @intCast(n_ctx)) * mtmd.graph.nb(t, 1));
}

/// Ports `build` (vibevoice-asr.cpp:90 @171527522), a member of
/// `mtmd_graph_vibevoice_asr`.
///
/// Parameters: `g` the graph builder over one chunk of raw samples; `params` unused.
/// Return: the graph, owned by `g`'s context.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    _ = params;
    const ctx0 = g.ctx0;
    const model = g.model;
    const hparams = g.hparams;

    const hop: i64 = hparams.audioSamplesPerToken();
    const nx: i64 = g.img.nx();
    const n_frames = @divTrunc(nx, hop);
    const n_ctx = @divTrunc(@as(i64, g.img.audio_n_ctx), hop);
    mtmd.impl.ggmlAssert(@rem(nx, hop) == 0 and @rem(@as(i64, g.img.audio_n_ctx), hop) == 0 and n_ctx < n_frames, "vibevoice-asr.cpp", 94, "img.nx() % hop == 0 && img.audio_n_ctx % hop == 0 && n_ctx < n_frames");

    var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var b: Builder = .{ .g = g, .arena = arena };
    {
        const slots = try listStateSlots(hparams, model);
        defer mtmd.models.dispatch.freeSlots(slots);
        for (slots) |slot| {
            const t = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, slot.ne0, slot.ne1);
            const name = try mtmd.impl.stringFormat(arena, "state_in_%s", .{slot.name.ptr});
            _ = llama.impl.llama_c.ggml_set_name(t, name.ptr);
            llama.impl.llama_c.ggml_set_input(t);
            try b.state_in.put(arena, try arena.dupe(u8, slot.name), t);
        }
    }
    try b.state_out.append(arena, .{ .name = "pos", .t = llama.impl.llama_c.ggml_scale_bias(ctx0, b.at("pos"), 1.0, @floatFromInt(n_frames)) });

    var inp = g.buildInpRaw(1);
    inp = llama.impl.llama_c.ggml_reshape_2d(ctx0, inp, nx, 1);

    // the reference adds VAE noise to the acoustic latents, skipped here to keep the output deterministic
    var acoustic = dropCtx(ctx0, try b.encode(0, inp), n_frames, n_ctx);
    var semantic = dropCtx(ctx0, try b.encode(1, inp), n_frames, n_ctx);
    g.cb(acoustic, "acoustic_latents", -1);
    g.cb(semantic, "semantic_latents", -1);

    acoustic = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(model.mm_0_w, acoustic), model.mm_0_b);
    acoustic = g.buildNorm(acoustic, model.mm_norm_pre_w, null, .rms, 1e-6, -1);
    acoustic = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(model.mm_1_w, acoustic), model.mm_1_b);

    semantic = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(model.mm_2_w, semantic), model.mm_2_b);
    semantic = g.buildNorm(semantic, model.mm_norm_mid_w, null, .rms, 1e-6, -1);
    semantic = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(model.mm_3_w, semantic), model.mm_3_b);

    const cur = llama.impl.llama_c.ggml_add(ctx0, acoustic, semantic);
    g.cb(cur, "projected", -1);

    // the embeddings must stay the last node
    for (b.state_out.items) |so| {
        const name = try mtmd.impl.stringFormat(arena, "state_out_%s", .{so.name.ptr});
        _ = llama.impl.llama_c.ggml_set_name(so.t, name.ptr);
        llama.impl.llama_c.ggml_set_output(so.t);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, so.t);
    }

    llama.impl.llama_c.ggml_build_forward_expand(g.gf, cur);
    return g.gf;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
