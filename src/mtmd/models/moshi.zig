//! The Moshi family (e.g. Hibiki), see conversion/moshi.py. The encoder
//! (audio stream) runs the streaming mimi encoder, its RVQ and the backbone
//! embeddings of the input codes; GEN_CODE runs the depformer, the codes of
//! one frame from the backbone hidden state and the text token, then their
//! embedding; GEN_WAV is the RVQ decode and the streaming mimi decoder.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/moshi.cpp` at v1.1.0 (`171527522`),
//! the `mtmd_graph_moshi` and `mtmd_graph_moshi_gen` declarations in
//! `llama.cpp/tools/mtmd/models/models.h`, and the `PROJECTOR_TYPE_MOSHI_GEN`
//! arm of `mtmd_get_graph_builder` (`llama.cpp/tools/mtmd/mtmd-graph.cpp`).
//! Each declaration names what it ports and the line it began at.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");

/// `n_samples_per_frame` (mtmd/models/models.h:629 @171527522), a member of
/// `mtmd_graph_moshi`: 80 ms at 24 kHz.
pub const n_samples_per_frame = 1920;

/// `mimi_n_layer` (mtmd/models/models.h:643 @171527522), a member of `mtmd_graph_moshi_gen`.
pub const mimi_n_layer = 8;
/// `mimi_n_head` (mtmd/models/models.h:644 @171527522), a member of `mtmd_graph_moshi_gen`.
pub const mimi_n_head = 8;
/// `mimi_eps` (mtmd/models/models.h:645 @171527522), a member of `mtmd_graph_moshi_gen`.
pub const mimi_eps: f32 = 1e-5;
/// `n_q_max` (mtmd/models/models.h:646 @171527522), a member of `mtmd_graph_moshi_gen`.
pub const n_q_max = 32;

fn oom() noreturn {
    mtmd.impl.abort("moshi.cpp", 0, "out of memory");
}

/// Ports `moshi_slice` (mtmd/models/moshi.cpp:10 @171527522): 2D slice `i` of a tensor
/// stacked on dim 2.
fn moshiSlice(ctx0: ?*llama.impl.llama_c.ggml_context, w: mtmd.graph.T, i: i64) mtmd.graph.T {
    return llama.impl.llama_c.ggml_view_2d(ctx0, w, mtmd.graph.ne(w, 0), mtmd.graph.ne(w, 1), mtmd.graph.nb(w, 1), @as(usize, @intCast(i)) * mtmd.graph.nb(w, 2));
}

fn slot(name: []const u8, ne0: i64, ne1: i64) mtmd.clip.Error!mtmd.models.dispatch.StateSlot {
    return .{ .name = try std.heap.c_allocator.dupeSentinel(u8, name, 0), .ne0 = ne0, .ne1 = ne1 };
}

/// Ports `list_moshi_state_slots` (mtmd/models/moshi.cpp:14 @171527522): the streaming
/// mimi encoder's state, "pos" leads. The caller frees the slice with
/// `dispatch.freeSlots`.
///
/// Parameters: `hparams`, `model` borrowed.
/// Return: the slots, owned by the caller.
pub fn listStateSlots(hparams: *const mtmd.model.Hparams, model: *const mtmd.model.Model) mtmd.clip.Error![]mtmd.models.dispatch.StateSlot {
    var slots: std.ArrayList(mtmd.models.dispatch.StateSlot) = .empty;
    errdefer {
        for (slots.items) |sl| std.heap.c_allocator.free(sl.name);
        slots.deinit(std.heap.c_allocator);
    }
    const seanet = &model.seanet;
    var buf: [64]u8 = undefined;

    try slots.append(std.heap.c_allocator, try slot("pos", 1, 1));

    const n_embd_a = mtmd.graph.ne(model.layers.items[0].q_w, 1);
    const prefix: i64 = hparams.mimi_tfm_context - 1;
    for (0..model.layers.items.len) |il| {
        try slots.append(std.heap.c_allocator, try slot(std.fmt.bufPrint(&buf, "tfm_k_{d}", .{il}) catch unreachable, n_embd_a, prefix));
        try slots.append(std.heap.c_allocator, try slot(std.fmt.bufPrint(&buf, "tfm_v_{d}", .{il}) catch unreachable, n_embd_a, prefix));
    }

    // left context of the causal convs, [kernel - stride, in channels]
    try slots.append(std.heap.c_allocator, try slot("enc_in", mtmd.graph.ne(seanet.conv_in_w, 0) - 1, mtmd.graph.ne(seanet.conv_in_w, 1)));
    var i: usize = 0;
    while (i < @as(usize, @intCast(hparams.seanet_n_stage))) : (i += 1) {
        const stage = &seanet.stages.items[i];
        try slots.append(std.heap.c_allocator, try slot(std.fmt.bufPrint(&buf, "enc_res_{d}", .{i}) catch unreachable, mtmd.graph.ne(stage.res_conv1_w, 0) - 1, mtmd.graph.ne(stage.res_conv1_w, 1)));
        try slots.append(std.heap.c_allocator, try slot(std.fmt.bufPrint(&buf, "enc_down_{d}", .{i}) catch unreachable, mtmd.graph.ne(stage.scale_conv_w, 0) - hparams.seanet_ratios.items[i], mtmd.graph.ne(stage.scale_conv_w, 1)));
    }
    try slots.append(std.heap.c_allocator, try slot("enc_out", mtmd.graph.ne(seanet.conv_out_w, 0) - 1, mtmd.graph.ne(seanet.conv_out_w, 1)));
    try slots.append(std.heap.c_allocator, try slot("down", mtmd.graph.ne(model.downsample_w, 0) - hparams.mimi_downsample, mtmd.graph.ne(model.downsample_w, 1)));

    return slots.toOwnedSlice(std.heap.c_allocator);
}

/// Ports `build` (mtmd/models/moshi.cpp:41 @171527522), a member of `mtmd_graph_moshi`:
/// waveform of whole frames to `[n_embd, n_q, n_frames + 1]`, the embedding
/// of each input code, then of the initial codes.
///
/// Parameters: `g` the graph builder; `params` unused.
/// Return: the graph.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    _ = params;
    const ctx0 = g.ctx0;
    const model = g.model;
    const hparams = g.hparams;
    var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // the waveform comes in as a single-row "mel", [n_samples, 1]
    const inp_raw = g.buildInpRaw(1);
    var cur = llama.impl.llama_c.ggml_reshape_2d(ctx0, inp_raw, mtmd.graph.ne(inp_raw, 0), mtmd.graph.ne(inp_raw, 1));
    mtmd.impl.ggmlAssert(@rem(mtmd.graph.ne(cur, 0), n_samples_per_frame) == 0, "moshi.cpp", 45, "cur->ne[0] % n_samples_per_frame == 0");

    // the graph always streams, a zero state encodes a clip from its start
    var seanet: mtmd.models.pockettts_seanet.Seanet = .init(g, arena);
    {
        const slots = try listStateSlots(hparams, model);
        defer mtmd.models.dispatch.freeSlots(slots);
        seanet.stateInputs(slots);
    }
    const pos_in = seanet.stateAt("pos");

    cur = seanet.encode(cur);
    g.cb(cur, "mimi_enc", -1);

    cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur));
    cur = seanet.transformer(cur, model.layers.items, hparams.n_head, hparams.eps);
    g.cb(cur, "mimi_enc_tfm", -1);

    // the downsample conv repeats the first frame on its left at the stream start, the state is zero then
    cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur));
    {
        const n_left = mtmd.graph.ne(seanet.stateAt("down"), 0);
        const first = llama.impl.llama_c.ggml_repeat_4d(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, cur, 1, mtmd.graph.ne(cur, 1), mtmd.graph.nb(cur, 1), 0), n_left, mtmd.graph.ne(cur, 1), 1, 1);
        const is_first = llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, pos_in, -1.0, 0.5));
        seanet.putState("down", llama.impl.llama_c.ggml_add(ctx0, seanet.stateAt("down"), llama.impl.llama_c.ggml_mul(ctx0, first, is_first)));
    }
    cur = seanet.conv1d(cur, model.downsample_w, null, hparams.mimi_downsample, 1, false, "down");
    g.cb(cur, "mimi_downsample", -1);

    seanet.stateOutputs(g.gf);

    // split RVQ: the semantic codebook, then the residual acoustic ones, all from the same latent
    cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur)); // [512, n_frames]
    const c2w = &model.c2w;
    const n_frames = mtmd.graph.ne(cur, 1);
    const n_q = mtmd.graph.ne(model.mm_a_code_embd, 2);
    const n_embd = mtmd.graph.ne(model.mm_a_code_embd, 0);

    const codes = try mtmd.models.qwen3tts_gen.rvqEncode(arena, ctx0, g.buildMm(c2w.quant_first_in_w, cur), c2w.quant_first_cb_w, g.buildMm(c2w.quant_rest_in_w, cur), c2w.quant_rest_cb_w);
    mtmd.impl.ggmlAssert(@as(i64, @intCast(codes.len)) == n_q, "moshi.cpp", 81, "(int64_t) codes.size() == n_q");

    // [n_embd, n_frames, n_q] -> [n_embd, n_q, n_frames]
    var embd: mtmd.graph.T = null;
    var k: i64 = 0;
    while (k < n_q) : (k += 1) {
        g.cb(codes[@intCast(k)], "in_code", @intCast(k));
        var e = llama.impl.llama_c.ggml_get_rows(ctx0, moshiSlice(ctx0, model.mm_a_code_embd, k), codes[@intCast(k)]);
        e = llama.impl.llama_c.ggml_reshape_3d(ctx0, e, n_embd, n_frames, 1);
        embd = if (embd != null) llama.impl.llama_c.ggml_concat(ctx0, embd, e, 2) else e;
    }
    embd = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_permute(ctx0, embd, 0, 2, 1, 3));

    // the initial code is the last entry of every table
    const code_initial: f32 = @floatFromInt(mtmd.graph.ne(model.mm_a_code_embd, 1) - 1);
    const idx_initial = llama.impl.llama_c.ggml_cast(ctx0, llama.impl.llama_c.ggml_arange(ctx0, code_initial, code_initial + 1.0, 1.0), llama.impl.llama_c.GGML_TYPE_I32);
    var init: mtmd.graph.T = null;
    k = 0;
    while (k < n_q) : (k += 1) {
        const e = llama.impl.llama_c.ggml_get_rows(ctx0, moshiSlice(ctx0, model.mm_a_code_embd, k), idx_initial);
        init = if (init != null) llama.impl.llama_c.ggml_concat(ctx0, init, e, 1) else e;
    }
    embd = llama.impl.llama_c.ggml_concat(ctx0, embd, llama.impl.llama_c.ggml_reshape_3d(ctx0, init, n_embd, n_q, 1), 2);

    embd = llama.impl.llama_c.ggml_reshape_2d(ctx0, embd, n_embd, n_q * (n_frames + 1));
    g.cb(embd, "moshi_in_embd", -1);
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, embd);

    return g.gf;
}

/// Ports `mtmd_graph_moshi_gen` (mtmd/models/models.h:637 @171527522): the
/// builder's parameters beside the parent graph.
const Gen = struct {
    g: *mtmd.graph.Graph,
    gen_process: mtmd.impl.GenProcessType,
    fb_only: bool,
    n_frames: c_int,
    top_k: c_int,
    temp: f32,

    /// Ports `dep_step` (mtmd/models/moshi.cpp:111 @171527522), a member of
    /// `mtmd_graph_moshi_gen`: one depformer step, input row x `[n_dep, 1]`;
    /// the K/V of the steps so far grow by one row per layer.
    fn depStep(self: *const Gen, x_in: mtmd.graph.T, iw: i64, k_all: []mtmd.graph.T, v_all: []mtmd.graph.T) mtmd.graph.T {
        const g = self.g;
        const ctx0 = g.ctx0;
        const n_head = g.n_head;
        var x = x_in;
        const n_dep = mtmd.graph.ne(x, 0);
        const d_head = @divTrunc(n_dep, n_head);

        for (g.model.layers.items, 0..) |*layer, il| {
            const inp = x;

            var cur = llama.impl.llama_c.ggml_mul(ctx0, llama.impl.llama_c.ggml_rms_norm(ctx0, x, g.eps), layer.ln_1_w);
            const q = llama.impl.llama_c.ggml_mul_mat(ctx0, moshiSlice(ctx0, layer.q_w, iw), cur);
            const k = llama.impl.llama_c.ggml_mul_mat(ctx0, moshiSlice(ctx0, layer.k_w, iw), cur);
            const v = llama.impl.llama_c.ggml_mul_mat(ctx0, moshiSlice(ctx0, layer.v_w, iw), cur);

            // no positional embedding, causal over the steps of this frame
            k_all[il] = if (k_all[il] != null) llama.impl.llama_c.ggml_concat(ctx0, k_all[il], k, 1) else k;
            v_all[il] = if (v_all[il] != null) llama.impl.llama_c.ggml_concat(ctx0, v_all[il], v, 1) else v;
            const n_kv = mtmd.graph.ne(k_all[il], 1);

            cur = g.buildAttn(
                null,
                null,
                llama.impl.llama_c.ggml_reshape_4d(ctx0, q, d_head, n_head, 1, 1),
                llama.impl.llama_c.ggml_reshape_4d(ctx0, k_all[il], d_head, n_head, n_kv, 1),
                llama.impl.llama_c.ggml_reshape_4d(ctx0, v_all[il], d_head, n_head, n_kv, 1),
                null,
                1.0 / @sqrt(@as(f32, @floatFromInt(d_head))),
                @intCast(il),
                null,
            );
            x = llama.impl.llama_c.ggml_add(ctx0, inp, llama.impl.llama_c.ggml_mul_mat(ctx0, moshiSlice(ctx0, layer.o_w, iw), cur));

            cur = llama.impl.llama_c.ggml_mul(ctx0, llama.impl.llama_c.ggml_rms_norm(ctx0, x, g.eps), layer.ln_2_w);
            cur = llama.impl.llama_c.ggml_swiglu_split(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, moshiSlice(ctx0, layer.ff_gate_w, iw), cur), llama.impl.llama_c.ggml_mul_mat(ctx0, moshiSlice(ctx0, layer.ff_up_w, iw), cur));
            x = llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_mul_mat(ctx0, moshiSlice(ctx0, layer.ff_down_w, iw), cur));
        }
        return x;
    }

    /// Ports `feedback` (mtmd/models/moshi.cpp:145 @171527522), a member of
    /// `mtmd_graph_moshi_gen`: the backbone input of the next frame, the sum
    /// of the embeddings of the generated codes.
    fn feedback(self: *const Gen, codes: []const mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        var fb: mtmd.graph.T = null;
        for (codes, 0..) |code, k| {
            const e = llama.impl.llama_c.ggml_get_rows(ctx0, moshiSlice(ctx0, self.g.model.gen_code_out_embd_w, @intCast(k)), code);
            fb = if (fb != null) llama.impl.llama_c.ggml_add(ctx0, fb, e) else e;
        }
        return fb;
    }

    /// Ports `build` (mtmd/models/moshi.cpp:154 @171527522), a member of `mtmd_graph_moshi_gen`.
    fn build(self: *const Gen) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
        const g = self.g;
        const ctx0 = g.ctx0;
        const model = g.model;
        const hparams = g.hparams;
        const n_q = mtmd.graph.ne(model.gen_code_head_w, 2);
        var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        if (self.gen_process == .gen_wav) {
            // codebook-major: row k holds codebook k of every frame
            const inp_codes = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, self.n_frames, n_q);
            _ = llama.impl.llama_c.ggml_set_name(inp_codes, "inp_codes");
            llama.impl.llama_c.ggml_set_input(inp_codes);

            // RVQ decode: output_proj(sum of the codebook entries) of the semantic and acoustic parts
            const c2w = &model.c2w;
            var rest: mtmd.graph.T = null;
            var k: i64 = 1;
            while (k < n_q) : (k += 1) {
                const e = llama.impl.llama_c.ggml_get_rows(ctx0, moshiSlice(ctx0, c2w.quant_rest_cb_w, k - 1), codesOf(ctx0, inp_codes, self.n_frames, k));
                rest = if (rest != null) llama.impl.llama_c.ggml_add(ctx0, rest, e) else e;
            }
            var cur = g.buildMm(c2w.quant_first_out_w, llama.impl.llama_c.ggml_get_rows(ctx0, c2w.quant_first_cb_w, codesOf(ctx0, inp_codes, self.n_frames, 0)));
            cur = llama.impl.llama_c.ggml_add(ctx0, cur, g.buildMm(c2w.quant_rest_out_w, rest));
            g.cb(cur, "rvq_decode", -1);

            var seanet: mtmd.models.pockettts_seanet.Seanet = .init(g, arena);
            {
                const slots = try mtmd.models.pockettts_gen.listStateSlots(hparams, model);
                defer mtmd.models.dispatch.freeSlots(slots);
                seanet.stateInputs(slots);
            }

            cur = seanet.mimiDecode(cur, mimi_n_head, mimi_eps);

            seanet.stateOutputs(g.gf);

            cur = llama.impl.llama_c.ggml_reshape_1d(ctx0, cur, mtmd.graph.ne(cur, 0));
            _ = llama.impl.llama_c.ggml_set_name(cur, "out_audio");
            llama.impl.llama_c.ggml_set_output(cur);
            llama.impl.llama_c.ggml_build_forward_expand(g.gf, cur);
            return g.gf;
        }

        // GEN_CODE with all codes known: only their embedding
        if (self.fb_only) {
            const inp_codes = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, n_q);
            _ = llama.impl.llama_c.ggml_set_name(inp_codes, "inp_codes");
            llama.impl.llama_c.ggml_set_input(inp_codes);

            const codes = arena.alloc(mtmd.graph.T, @intCast(n_q)) catch oom();
            for (codes, 0..) |*code, k| code.* = llama.impl.llama_c.ggml_view_1d(ctx0, inp_codes, 1, k * @sizeOf(i32));
            const fb = self.feedback(codes);
            g.cb(fb, "gen_audio_out", -1);
            llama.impl.llama_c.ggml_build_forward_expand(g.gf, fb);
            return g.gf;
        }

        // the backbone hidden state arrives as the single batch entry
        const h = llama.impl.llama_c.ggml_reshape_2d(ctx0, g.buildInpRaw(1), g.n_mmproj_embd, 1);

        const inp_code0 = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, 1); // the sampled text token
        _ = llama.impl.llama_c.ggml_set_name(inp_code0, "inp_code0");
        llama.impl.llama_c.ggml_set_input(inp_code0);

        const inp_rand = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_q);
        _ = llama.impl.llama_c.ggml_set_name(inp_rand, "inp_rand");
        llama.impl.llama_c.ggml_set_input(inp_rand);

        const cg: mtmd.models.qwen3tts_gen.CodeGen = .{ .g = mtmd.graph.Graph.initChild(g), .top_k = self.top_k, .top_p = 1.0 };

        // steps past the last weight set reuse it
        const n_w = mtmd.graph.ne(model.gen_code_proj_in_w, 2);

        const n_layer = model.layers.items.len;
        const k_all = arena.alloc(mtmd.graph.T, n_layer) catch oom();
        const v_all = arena.alloc(mtmd.graph.T, n_layer) catch oom();
        @memset(k_all, null);
        @memset(v_all, null);
        var codes: std.ArrayList(mtmd.graph.T) = .empty;
        var out_codes = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, 1, n_q);

        var k: i64 = 0;
        while (k < n_q) : (k += 1) {
            const iw = @min(k, n_w - 1);

            // the previous token: the text token, then the codes of this frame
            const prev = if (k == 0) llama.impl.llama_c.ggml_get_rows(ctx0, model.gen_code_tok_embd_w, inp_code0) else llama.impl.llama_c.ggml_get_rows(ctx0, moshiSlice(ctx0, model.gen_code_embd_w, k - 1), codes.items[codes.items.len - 1]);
            var x = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, moshiSlice(ctx0, model.gen_code_proj_in_w, iw), h), prev);

            x = self.depStep(x, iw, k_all, v_all);

            var logits = llama.impl.llama_c.ggml_mul_mat(ctx0, moshiSlice(ctx0, model.gen_code_head_w, k), x);
            g.cb(logits, "dep_logits", @intCast(k));

            var code: mtmd.graph.T = undefined;
            if (self.temp <= 0.0) {
                code = llama.impl.llama_c.ggml_argmax(ctx0, logits);
            } else {
                if (self.temp != 1.0) {
                    logits = llama.impl.llama_c.ggml_scale(ctx0, logits, 1.0 / self.temp);
                }
                code = cg.doSampling(logits, llama.impl.llama_c.ggml_view_1d(ctx0, inp_rand, 1, @as(usize, @intCast(k)) * @sizeOf(f32)));
            }
            codes.append(arena, code) catch oom();
            out_codes = cg.cacheSet(out_codes, @intCast(k), code);
        }

        out_codes = llama.impl.llama_c.ggml_cont(ctx0, out_codes);
        _ = llama.impl.llama_c.ggml_set_name(out_codes, "out_codes");
        llama.impl.llama_c.ggml_set_output(out_codes);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, out_codes);

        const fb = self.feedback(codes.items);
        g.cb(fb, "gen_audio_out", -1);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, fb);

        return g.gf;
    }

    /// The `codes_of` lambda of `build`: codebook `k` of every frame.
    fn codesOf(ctx0: ?*llama.impl.llama_c.ggml_context, inp_codes: mtmd.graph.T, n_frames: c_int, k: i64) mtmd.graph.T {
        return llama.impl.llama_c.ggml_view_1d(ctx0, inp_codes, n_frames, @as(usize, @intCast(k)) * mtmd.graph.nb(inp_codes, 1));
    }
};

/// Ports `mtmd_graph_moshi_gen`'s `build`, with the builder's parameters
/// derived as `mtmd_get_graph_builder`'s `PROJECTOR_TYPE_MOSHI_GEN` arm does
/// (mtmd-graph.cpp:1011 @171527522).
///
/// Parameters: `g` the graph builder; `params` the encode params, null on
/// the reserve pass.
/// Return: the graph.
pub fn buildGen(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const gen_process: mtmd.impl.GenProcessType = if (params) |p| p.gen_process else .gen_code;
    const n_q = mtmd.graph.ne(g.model.gen_code_head_w, 2);
    const has_codes = params != null and params.?.codes != null;
    if (has_codes) {
        mtmd.impl.ggmlAssert(params.?.codes.?.items.len % @as(usize, @intCast(n_q)) == 0, "mtmd-graph.cpp", 1017, "params->codes->size() % (size_t) n_q == 0");
    }
    const n_frames: c_int = if (has_codes) @intCast(params.?.codes.?.items.len / @as(usize, @intCast(n_q))) else 1;
    const top_k: c_int = if (params) |p| p.top_k else 250;
    const temp: f32 = if (params) |p| p.temp else 0.8;
    const fb_only = gen_process == .gen_code and has_codes;
    const self: Gen = .{ .g = g, .gen_process = gen_process, .fb_only = fb_only, .n_frames = n_frames, .top_k = top_k, .temp = temp };
    return self.build();
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
