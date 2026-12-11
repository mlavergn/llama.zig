//! The zonos3 TTS generator: GEN_CODE is the 10 codebook heads of the
//! backbone hidden state (or the backbone row of a sampled frame), GEN_WAV
//! the ZAC codec decoder up to the iSTFT spectra, streaming through state
//! slots (conv history, windowed attention K/V, the frame counter).
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/zonos3-gen.cpp` at v1.1.1
//! (`1579b0254`), the `mtmd_graph_zonos3_gen` declaration in
//! `llama.cpp/tools/mtmd/models/models.h`, and the
//! `PROJECTOR_TYPE_ZONOS3_GEN` arm of `mtmd_get_graph_builder`
//! (`llama.cpp/tools/mtmd/mtmd-graph.cpp`). Each declaration names what it
//! ports and the line it began at.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");
const stdlib = @import("stdlib");

/// `n_codebooks` (mtmd/models/models.h:739 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const n_codebooks: c_int = 10;
/// `n_cb_vocab` (mtmd/models/models.h:740 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const n_cb_vocab: c_int = 4096;
/// `softcap` (mtmd/models/models.h:741 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const softcap: f32 = 15.0;

// ZAC decoder, fixed by the codec config
/// `n_stages` (mtmd/models/models.h:744 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const n_stages: c_int = 5;
/// `stage_ctx` (mtmd/models/models.h:745 @1579b0254), a static member of
/// `mtmd_graph_zonos3_gen`: the attention window of each stage.
pub const stage_ctx = [_]c_int{ 150, 300, 480, 480, 480 };
/// `head_dim` (mtmd/models/models.h:746 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const head_dim: c_int = 64;
/// `ln_eps` (mtmd/models/models.h:747 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const ln_eps: f32 = 1e-5;
/// `convnext_eps` (mtmd/models/models.h:748 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const convnext_eps: f32 = 1e-6;
/// `hop` (mtmd/models/models.h:749 @1579b0254), a static member of `mtmd_graph_zonos3_gen`: at 44160 Hz.
pub const hop: c_int = 184;
/// `n_fft` (mtmd/models/models.h:750 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const n_fft = [_]c_int{ 736, 2208 };
/// `rs_orig` (mtmd/models/models.h:751 @1579b0254), a static member of `mtmd_graph_zonos3_gen`: 44160 -> 44100 Hz.
pub const rs_orig: c_int = 736;
/// `rs_new` (mtmd/models/models.h:752 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const rs_new: c_int = 735;
/// `samples_per_frame` (mtmd/models/models.h:753 @1579b0254), a static member of `mtmd_graph_zonos3_gen`.
pub const samples_per_frame: c_int = 2940;

fn pushSlot(slots: *std.ArrayList(mtmd.models.dispatch.StateSlot), comptime fmt: [*:0]const u8, args: anytype, ne0: i64, ne1: i64) mtmd.clip.Error!void {
    const name = try mtmd.impl.stringFormat(std.heap.c_allocator, fmt, args);
    errdefer std.heap.c_allocator.free(name);
    try slots.append(std.heap.c_allocator, .{ .name = name, .ne0 = ne0, .ne1 = ne1 });
}

/// Ports `list_zonos3_gen_state_slots` (zonos3-gen.cpp:34 @1579b0254): the
/// frame counter, the causal conv histories and the windowed attention K/V
/// of the ZAC decoder. The caller frees the slice with `dispatch.freeSlots`.
pub fn listStateSlots(hparams: *const mtmd.model.Hparams, model: *const mtmd.model.Model) mtmd.clip.Error![]mtmd.models.dispatch.StateSlot {
    _ = hparams;
    const z = &model.zonos3;
    var slots: std.ArrayList(mtmd.models.dispatch.StateSlot) = .empty;
    errdefer {
        for (slots.items) |s| std.heap.c_allocator.free(s.name);
        slots.deinit(std.heap.c_allocator);
    }
    try pushSlot(&slots, "pos", .{}, 1, 1);
    for (z.sem.items, 0..) |*b, i| {
        try pushSlot(&slots, "sem_conv_%zu", .{i}, mtmd.graph.ne(b.dw_w, 0) - 1, mtmd.graph.ne(b.dw_w, 1));
    }
    for (z.stages.items, 0..) |*st, s| {
        const d: i64 = if (st.layers.items.len == 0) 0 else mtmd.graph.ne(st.layers.items[0].wo_w, 1);
        for (0..st.layers.items.len) |il| {
            try pushSlot(&slots, "tfm_k_%zu_%zu", .{ s, il }, d, stage_ctx[s] - 1);
            try pushSlot(&slots, "tfm_v_%zu_%zu", .{ s, il }, d, stage_ctx[s] - 1);
        }
    }
    for (z.head.items, 0..) |*b, i| {
        try pushSlot(&slots, "head_conv_%zu", .{i}, mtmd.graph.ne(b.dw_w, 0) - 1, mtmd.graph.ne(b.dw_w, 1));
    }
    return slots.toOwnedSlice(std.heap.c_allocator);
}

/// Ports `zonos3_layer_norm` (zonos3-gen.cpp:56 @1579b0254).
fn layerNorm(ctx: ?*llama.impl.llama_c.ggml_context, x: mtmd.graph.T, w: mtmd.graph.T, b: mtmd.graph.T, eps: f32) mtmd.graph.T {
    return llama.impl.llama_c.ggml_add(ctx, llama.impl.llama_c.ggml_mul(ctx, llama.impl.llama_c.ggml_norm(ctx, x, eps), w), b);
}

const NamedT = struct { name: [:0]const u8, t: mtmd.graph.T };

/// Ports `mtmd_graph_zonos3_gen` (mtmd/models/models.h:734 @1579b0254): the
/// builder's parameters, as `mtmd_get_graph_builder` derives them, and the
/// GEN_WAV state maps.
const Builder = struct {
    g: *mtmd.graph.Graph,
    gen_process: mtmd.impl.GenProcessType,
    all_known: bool, // GEN_CODE: only the backbone row
    n_frames: c_int, // GEN_WAV
    arena: std.mem.Allocator,

    state_in: std.StringHashMapUnmanaged(mtmd.graph.T) = .empty,
    state_out: std.ArrayList(NamedT) = .empty,

    fn stateIn(self: *const Builder, name: []const u8) mtmd.graph.T {
        return self.state_in.get(name) orelse mtmd.impl.abortUncaught("std::out_of_range", "map::at:  key not found");
    }

    /// Ports `build_gen_code` (zonos3-gen.cpp:4 @1579b0254), a member of
    /// `mtmd_graph_zonos3_gen`: hidden state -> logits of the 10 codebooks
    /// (out_feats), or codes -> backbone row (graph output).
    fn buildGenCode(self: *Builder) ?*llama.impl.llama_c.ggml_cgraph {
        const g = self.g;
        const ctx0 = g.ctx0;
        const model = g.model;
        const embd_w = model.gen_code_out_embd_w; // [n_embd, n_vocab * n_codebooks]
        const n_vocab = @divTrunc(mtmd.graph.ne(embd_w, 1), n_codebooks);

        if (!self.all_known) {
            const h = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, g.n_mmproj_embd);
            _ = llama.impl.llama_c.ggml_set_name(h, "inp_raw");
            llama.impl.llama_c.ggml_set_input(h);

            var logits = llama.impl.llama_c.ggml_mul_mat(ctx0, model.gen_code_head_w, h);
            logits = llama.impl.llama_c.ggml_scale(ctx0, llama.impl.llama_c.ggml_tanh(ctx0, llama.impl.llama_c.ggml_scale(ctx0, logits, 1.0 / softcap)), softcap);
            logits = llama.impl.llama_c.ggml_reshape_2d(ctx0, logits, n_vocab, n_codebooks);
            _ = llama.impl.llama_c.ggml_set_name(logits, "out_feats");
            llama.impl.llama_c.ggml_set_output(logits);
            llama.impl.llama_c.ggml_build_forward_expand(g.gf, logits);
        }

        const inp_codes = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, n_codebooks);
        _ = llama.impl.llama_c.ggml_set_name(inp_codes, "inp_codes");
        llama.impl.llama_c.ggml_set_input(inp_codes);

        var embd = llama.impl.llama_c.ggml_get_rows(ctx0, embd_w, inp_codes); // [n_embd, n_codebooks]
        embd = llama.impl.llama_c.ggml_sum_rows(ctx0, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, embd)));
        embd = llama.impl.llama_c.ggml_reshape_2d(ctx0, embd, g.n_mmproj_embd, 1);
        g.cb(embd, "gen_embd", -1);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, embd);

        return g.gf;
    }

    /// Ports `convnext` (zonos3-gen.cpp:61 @1579b0254), a member of
    /// `mtmd_graph_zonos3_gen`: a causal ConvNeXt block, the conv history
    /// kept in the state.
    fn convnext(self: *Builder, x: mtmd.graph.T, b: *const mtmd.model.Zonos3Wav.Convnext, state_name: [:0]const u8) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const C = mtmd.graph.ne(x, 0);
        const Tn = mtmd.graph.ne(x, 1);
        const K = mtmd.graph.ne(b.dw_w, 0);

        const hist = self.stateIn(state_name); // [K - 1, C]
        const xt = llama.impl.llama_c.ggml_concat(ctx0, hist, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x)), 0); // [K - 1 + T, C]
        try self.state_out.append(self.arena, .{ .name = state_name, .t = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, xt, K - 1, C, mtmd.graph.nb(xt, 1), @as(usize, @intCast(Tn)) * mtmd.graph.nb(xt, 0))) });

        var h = llama.impl.llama_c.ggml_ssm_conv(ctx0, llama.impl.llama_c.ggml_reshape_3d(ctx0, xt, K - 1 + Tn, C, 1), b.dw_w); // [C, T, 1]
        h = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_reshape_2d(ctx0, h, C, Tn), b.dw_b);
        h = layerNorm(ctx0, h, b.norm_w, b.norm_b, convnext_eps);
        h = llama.impl.llama_c.ggml_gelu_erf(ctx0, llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, b.pw1_w, h), b.pw1_b));
        h = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, b.pw2_w, h), b.pw2_b);
        return llama.impl.llama_c.ggml_add(ctx0, x, h);
    }

    /// The `section` lambda of `moss_layer`: the `i`th third of `qkv` as heads.
    fn section(ctx0: ?*llama.impl.llama_c.ggml_context, qkv: mtmd.graph.T, n_head: i64, N: i64, d: i64, i: i64) mtmd.graph.T {
        return llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_3d(ctx0, qkv, head_dim, n_head, N, llama.impl.llama_c.ggml_row_size(qkv.?.type, head_dim), mtmd.graph.nb(qkv, 1), llama.impl.llama_c.ggml_row_size(qkv.?.type, i * d)));
    }

    /// Ports `moss_layer` (zonos3-gen.cpp:79 @1579b0254), a member of
    /// `mtmd_graph_zonos3_gen`: a windowed causal MOSS layer, adapted from
    /// qwen3tts code2wav `tfm_layer_forward()`.
    fn mossLayer(self: *Builder, x_in: mtmd.graph.T, l: *const mtmd.model.Zonos3Wav.Layer, s: usize, il: usize, base: mtmd.graph.T) mtmd.clip.Error!mtmd.graph.T {
        const g = self.g;
        const ctx0 = g.ctx0;
        var x = x_in;
        const d = mtmd.graph.ne(x, 0);
        const N = mtmd.graph.ne(x, 1);
        const n_head = @divTrunc(d, head_dim);
        const W: i64 = stage_ctx[s];
        const prefix = W - 1;
        const n_kv = prefix + N;
        const k_name = try mtmd.impl.stringFormat(self.arena, "tfm_k_%zu_%zu", .{ s, il });
        const v_name = try mtmd.impl.stringFormat(self.arena, "tfm_v_%zu_%zu", .{ s, il });

        var h = layerNorm(ctx0, x, l.norm1_w, l.norm1_b, ln_eps);
        const qkv = llama.impl.llama_c.ggml_mul_mat(ctx0, l.qkv_w, h); // [3d, N]

        const pos = llama.impl.llama_c.ggml_cast(ctx0, llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_arange(ctx0, 0.0, @floatFromInt(N), 1.0), base), llama.impl.llama_c.GGML_TYPE_I32);
        const q = llama.impl.llama_c.ggml_rope_ext(ctx0, section(ctx0, qkv, n_head, N, d, 0), pos, null, head_dim, llama.impl.llama_c.GGML_ROPE_TYPE_NORMAL, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
        const k = llama.impl.llama_c.ggml_rope_ext(ctx0, section(ctx0, qkv, n_head, N, d, 1), pos, null, head_dim, llama.impl.llama_c.GGML_ROPE_TYPE_NORMAL, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0);
        const v = section(ctx0, qkv, n_head, N, d, 2);

        const k_full = llama.impl.llama_c.ggml_concat(ctx0, self.stateIn(k_name), llama.impl.llama_c.ggml_reshape_2d(ctx0, k, d, N), 1); // [d, n_kv]
        const v_full = llama.impl.llama_c.ggml_concat(ctx0, self.stateIn(v_name), llama.impl.llama_c.ggml_reshape_2d(ctx0, v, d, N), 1);
        try self.state_out.append(self.arena, .{ .name = k_name, .t = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, k_full, d, prefix, mtmd.graph.nb(k_full, 1), @as(usize, @intCast(N)) * mtmd.graph.nb(k_full, 1))) });
        try self.state_out.append(self.arena, .{ .name = v_name, .t = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, v_full, d, prefix, mtmd.graph.nb(v_full, 1), @as(usize, @intCast(N)) * mtmd.graph.nb(v_full, 1))) });

        // key j is visible to query i iff 0 <= (prefix + i) - j < W and j >= prefix - base (cold start)
        const pos_k = llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_arange(ctx0, 0.0, @floatFromInt(n_kv), 1.0), n_kv, 1);
        const pos_q = llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_arange(ctx0, @floatFromInt(prefix), @floatFromInt(prefix + N), 1.0), 1, N);
        const diff = llama.impl.llama_c.ggml_sub(ctx0, llama.impl.llama_c.ggml_repeat_4d(ctx0, pos_q, n_kv, N, 1, 1), pos_k); // [n_kv, N]
        var keep = llama.impl.llama_c.ggml_mul(ctx0, llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, diff, 1.0, 0.5)), llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, diff, -1.0, @as(f32, @floatFromInt(W)) - 0.5)));
        keep = llama.impl.llama_c.ggml_mul(ctx0, keep, llama.impl.llama_c.ggml_step(ctx0, llama.impl.llama_c.ggml_scale_bias(ctx0, llama.impl.llama_c.ggml_add(ctx0, pos_k, base), 1.0, 0.5 - @as(f32, @floatFromInt(prefix)))));
        var mask = llama.impl.llama_c.ggml_reshape_4d(ctx0, llama.impl.llama_c.ggml_log(ctx0, keep), n_kv, N, 1, 1); // 0 = keep, -inf = masked
        if (g.flash_attn_type == .enabled) {
            mask = llama.impl.llama_c.ggml_cast(ctx0, mask, llama.impl.llama_c.GGML_TYPE_F16);
        }

        const attn = g.buildAttn(
            l.wo_w,
            null,
            llama.impl.llama_c.ggml_reshape_4d(ctx0, q, head_dim, n_head, N, 1),
            llama.impl.llama_c.ggml_reshape_4d(ctx0, k_full, head_dim, n_head, n_kv, 1),
            llama.impl.llama_c.ggml_reshape_4d(ctx0, v_full, head_dim, n_head, n_kv, 1),
            mask,
            1.0 / stdlib.libm.sqrtfInt(head_dim),
            @intCast(il),
            null,
        );
        x = llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_mul(ctx0, attn, l.attn_scale));

        h = layerNorm(ctx0, x, l.norm2_w, l.norm2_b, ln_eps);
        h = llama.impl.llama_c.ggml_mul_mat(ctx0, l.ffn2_w, llama.impl.llama_c.ggml_gelu_erf(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, l.ffn1_w, h)));
        return llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_mul(ctx0, h, l.ffn_scale));
    }

    /// Ports `build_gen_wav` (zonos3-gen.cpp:129 @1579b0254), a member of
    /// `mtmd_graph_zonos3_gen`: codes to the iSTFT spectra of both branches.
    fn buildGenWav(self: *Builder) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
        const g = self.g;
        const ctx0 = g.ctx0;
        const model = g.model;
        const z = &model.zonos3;
        const arena = self.arena;
        const Tn: i64 = self.n_frames;

        {
            const slots = try listStateSlots(g.hparams, model);
            defer mtmd.models.dispatch.freeSlots(slots);
            for (slots) |slot| {
                const t = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, slot.ne0, slot.ne1);
                _ = llama.impl.llama_c.ggml_set_name(t, (try mtmd.impl.stringFormat(arena, "state_in_%s", .{slot.name.ptr})).ptr);
                llama.impl.llama_c.ggml_set_input(t);
                try self.state_in.put(arena, try arena.dupe(u8, slot.name), t);
            }
        }

        // codebook-major, residual codes are rows of the merged table
        const inp_codes = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, Tn * n_codebooks);
        _ = llama.impl.llama_c.ggml_set_name(inp_codes, "inp_codes");
        llama.impl.llama_c.ggml_set_input(inp_codes);
        const codes_es: usize = llama.impl.llama_c.ggml_element_size(inp_codes);

        // 1 for a known residual code, 0 for a missing one (early decode of a frame), codebook-major
        const inp_keep = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, Tn * (n_codebooks - 1));
        _ = llama.impl.llama_c.ggml_set_name(inp_keep, "inp_keep");
        llama.impl.llama_c.ggml_set_input(inp_keep);
        const keep_es: usize = llama.impl.llama_c.ggml_element_size(inp_keep);
        const tu: usize = @intCast(Tn);

        var x = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_get_rows(ctx0, z.sem_table, llama.impl.llama_c.ggml_view_1d(ctx0, inp_codes, Tn, 0)), z.sem_bias); // [semantic_dim, T]
        for (z.sem.items, 0..) |*b, i| {
            x = try self.convnext(x, b, try mtmd.impl.stringFormat(arena, "sem_conv_%zu", .{i}));
        }
        x = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, z.sem_out_w, x), z.sem_out_b); // [latent, T]
        var cbi: usize = 1;
        while (cbi < n_codebooks) : (cbi += 1) {
            const bias = llama.impl.llama_c.ggml_view_1d(ctx0, z.res_bias, mtmd.graph.ne(z.res_bias, 0), (cbi - 1) * mtmd.graph.nb(z.res_bias, 1));
            const keep = llama.impl.llama_c.ggml_view_2d(ctx0, inp_keep, 1, Tn, keep_es, (cbi - 1) * tu * keep_es);
            const codes = llama.impl.llama_c.ggml_view_1d(ctx0, inp_codes, Tn, cbi * tu * codes_es);
            x = llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_mul(ctx0, llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_get_rows(ctx0, z.res_table, codes), bias), keep));
        }
        g.cb(x, "zac_latent", -1);

        const frames = llama.impl.llama_c.ggml_reshape_1d(ctx0, self.stateIn("pos"), 1);
        var cpf: c_int = 1; // positions per frame
        var s: usize = 0;
        while (s < n_stages) : (s += 1) {
            const st = &z.stages.items[s];
            x = llama.impl.llama_c.ggml_mul_mat(ctx0, st.in_w, x);
            const base = llama.impl.llama_c.ggml_scale(ctx0, frames, @floatFromInt(cpf));
            for (st.layers.items, 0..) |*l, il| {
                x = try self.mossLayer(x, l, s, il, base);
            }
            if (st.out_w != null) {
                x = llama.impl.llama_c.ggml_mul_mat(ctx0, st.out_w, x);
            }
            if (s + 1 < n_stages) {
                // patch up x2: out[ch, 2t + j] = in[2ch + j, t]
                const C = mtmd.graph.ne(x, 0);
                const N = mtmd.graph.ne(x, 1);
                x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_permute(ctx0, llama.impl.llama_c.ggml_reshape_3d(ctx0, x, 2, @divTrunc(C, 2), N), 1, 0, 2, 3));
                x = llama.impl.llama_c.ggml_reshape_2d(ctx0, x, @divTrunc(C, 2), 2 * N);
                cpf *= 2;
            }
            g.cb(x, "zac_stage_out", @intCast(s));
        }
        try self.state_out.append(arena, .{ .name = "pos", .t = llama.impl.llama_c.ggml_scale_bias(ctx0, self.stateIn("pos"), 1.0, @floatFromInt(Tn)) });

        for (z.head.items, 0..) |*b, i| {
            x = try self.convnext(x, b, try mtmd.impl.stringFormat(arena, "head_conv_%zu", .{i}));
        }
        x = layerNorm(ctx0, x, z.head_norm_w, z.head_norm_b, convnext_eps);
        const spec = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, z.head_out_w, x), z.head_out_b); // [n_fft0 + 2 + n_fft1 + 2, 16T]
        _ = llama.impl.llama_c.ggml_set_name(spec, "out_feats");
        llama.impl.llama_c.ggml_set_output(spec);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, spec);

        for (self.state_out.items) |slot| {
            _ = llama.impl.llama_c.ggml_set_name(slot.t, (try mtmd.impl.stringFormat(arena, "state_out_%s", .{slot.name.ptr})).ptr);
            llama.impl.llama_c.ggml_set_output(slot.t);
            llama.impl.llama_c.ggml_build_forward_expand(g.gf, slot.t);
        }
        return g.gf;
    }
};

/// Ports `build` (zonos3-gen.cpp:205 @1579b0254), a member of
/// `mtmd_graph_zonos3_gen`, with the builder's parameters derived as
/// `mtmd_get_graph_builder`'s `PROJECTOR_TYPE_ZONOS3_GEN` arm does
/// (mtmd-graph.cpp:1057 @1579b0254).
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const gen_process: mtmd.impl.GenProcessType = if (params) |p| p.gen_process else .gen_code;
    const n_cb: i64 = n_codebooks;
    // GEN_CODE with codes: only the backbone row of that frame is needed
    const all_known = params != null and params.?.codes != null and gen_process == .gen_code;
    const n_frames: c_int = if (params != null and params.?.codes != null and gen_process == .gen_wav)
        @intCast(@divTrunc(@as(i64, @intCast(params.?.codes.?.items.len)), n_cb))
    else
        1;

    var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena_state.deinit();

    var b: Builder = .{
        .g = g,
        .gen_process = gen_process,
        .all_known = all_known,
        .n_frames = n_frames,
        .arena = arena_state.allocator(),
    };
    return if (gen_process == .gen_wav) b.buildGenWav() else b.buildGenCode();
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
