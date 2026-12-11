//! The Fish Audio S2 TTS generator: GEN_CODE is the fast AR (the backbone
//! hidden state and the semantic code to the other codes of the frame and
//! the next backbone input, greedy as the reference), GEN_WAV the Fish DAC
//! decoder shared with drama-3.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/fish-s2-gen.cpp` at v1.1.1
//! (`1579b0254`), the `mtmd_graph_fish_s2_gen` declaration in
//! `llama.cpp/tools/mtmd/models/models.h` (a `mtmd_graph_drama3_gen`), and
//! the `PROJECTOR_TYPE_FISH_S2_GEN` case of `mtmd_get_graph_builder`
//! (`llama.cpp/tools/mtmd/mtmd-graph.cpp`). Each declaration names what it
//! ports and the line it began at. `build_codec` is `drama3_gen.Builder`'s.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `build_fast_ar` (fish-s2-gen.cpp:8 @1579b0254), a member of
/// `mtmd_graph_fish_s2_gen`: one frame, backbone hidden + semantic code to
/// the codes of this frame + the next backbone input. Fast AR row 0 is the
/// backbone hidden, row `p > 0` the embedding of code `p - 1`, picking code
/// `p`.
fn buildFastAr(b: *const mtmd.models.drama3_gen.Builder) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const g = b.g;
    const ctx0 = g.ctx0;
    const model = g.model;
    const hparams = g.hparams;
    const n_cb = mtmd.graph.ne(model.gen_code_embd_w, 2);
    const n_embd_cb = mtmd.graph.ne(model.gen_code_embd_w, 0);
    const n_embd = mtmd.graph.ne(model.gen_code_tok_embd_w, 0);
    const n_kv = mtmd.graph.ne(model.layers.items[0].k_w, 1);
    const n_layer = model.layers.items.len;

    const h = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, g.n_mmproj_embd);
    _ = llama.impl.llama_c.ggml_set_name(h, "inp_raw");
    llama.impl.llama_c.ggml_set_input(h);

    const inp_code0 = llama.impl.llama_c.ggml_new_tensor_1d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, 1);
    _ = llama.impl.llama_c.ggml_set_name(inp_code0, "inp_code0");
    llama.impl.llama_c.ggml_set_input(inp_code0);

    const cg: mtmd.models.qwen3tts_gen.CodeGen = .{ .g = mtmd.graph.Graph.initChild(g), .top_k = b.top_k, .top_p = b.top_p };

    const k_cache = try b.arena.alloc(mtmd.graph.T, n_layer);
    const v_cache = try b.arena.alloc(mtmd.graph.T, n_layer);
    for (0..n_layer) |il| {
        k_cache[il] = llama.impl.llama_c.ggml_fill(ctx0, llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_kv, n_cb), 0.0);
        v_cache[il] = llama.impl.llama_c.ggml_fill(ctx0, llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_kv, n_cb), 0.0);
    }

    var out_codes = cg.cacheSet(llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_I32, 1, n_cb), 0, inp_code0);

    var p: c_int = 0;
    while (p < n_cb) : (p += 1) {
        var cur = h;
        if (p > 0) {
            const code = llama.impl.llama_c.ggml_view_1d(ctx0, out_codes, 1, @as(usize, @intCast(p - 1)) * mtmd.graph.nb(out_codes, 1));
            cur = llama.impl.llama_c.ggml_reshape_1d(ctx0, llama.impl.llama_c.ggml_get_rows(ctx0, model.gen_code_tok_embd_w, code), n_embd);
        }
        const kq_mask = cg.causalMaskRow(n_cb, p);
        const inp_pos = cg.constI32(k_cache[0], @floatFromInt(p));
        for (0..n_layer) |il| {
            cur = cg.layerForward(cur, &model.layers.items[il], inp_pos, kq_mask, &k_cache[il], &v_cache[il], n_cb, p, @intCast(il));
        }
        if (p == 0) {
            continue; // only fills the KV
        }
        cur = llama.impl.llama_c.ggml_mul(ctx0, llama.impl.llama_c.ggml_rms_norm(ctx0, cur, hparams.eps), model.gen_code_norm_w);
        const logits = llama.impl.llama_c.ggml_mul_mat(ctx0, model.gen_code_head_w, cur);
        out_codes = cg.cacheSet(out_codes, p, llama.impl.llama_c.ggml_argmax(ctx0, logits));
    }

    out_codes = llama.impl.llama_c.ggml_cont(ctx0, out_codes);
    _ = llama.impl.llama_c.ggml_set_name(out_codes, "out_codes");
    llama.impl.llama_c.ggml_set_output(out_codes);
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, out_codes);

    // backbone input of the next row: (E_lm[semantic] + sum of E_cb[g][code g]) / sqrt(n_cb + 1)
    const ew = model.gen_code_embd_w;
    var out_embd = llama.impl.llama_c.ggml_get_rows(ctx0, model.gen_code_out_embd_w, inp_code0);
    var gi: i64 = 0;
    while (gi < n_cb) : (gi += 1) {
        const table = llama.impl.llama_c.ggml_view_2d(ctx0, ew, n_embd_cb, mtmd.graph.ne(ew, 1), mtmd.graph.nb(ew, 1), @as(usize, @intCast(gi)) * mtmd.graph.nb(ew, 2));
        const code = llama.impl.llama_c.ggml_view_1d(ctx0, out_codes, 1, @as(usize, @intCast(gi)) * mtmd.graph.nb(out_codes, 1));
        out_embd = llama.impl.llama_c.ggml_add(ctx0, out_embd, llama.impl.llama_c.ggml_get_rows(ctx0, table, code));
    }
    out_embd = llama.impl.llama_c.ggml_scale(ctx0, out_embd, 1.0 / stdlib.libm.sqrtfInt(n_cb + 1));
    g.cb(out_embd, "gen_audio_out", -1);
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, out_embd);

    return g.gf;
}

/// Ports `build` (fish-s2-gen.cpp:72 @1579b0254), a member of
/// `mtmd_graph_fish_s2_gen`, with the parameters `mtmd_get_graph_builder`'s
/// shared `PROJECTOR_TYPE_DRAMA3_GEN` / `PROJECTOR_TYPE_FISH_S2_GEN` case
/// derives (mtmd-graph.cpp:1118 @1579b0254).
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const gen_process: mtmd.impl.GenProcessType = if (params) |p| p.gen_process else .gen_code;
    const n_cb = mtmd.graph.ne(g.model.gen_code_embd_w, 2);
    const n_frames: c_int = if (params != null and params.?.codes != null) @intCast(@divTrunc(@as(i64, @intCast(params.?.codes.?.items.len)), n_cb)) else 1;

    var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena_state.deinit();

    const b: mtmd.models.drama3_gen.Builder = .{
        .g = g,
        .gen_process = gen_process,
        .gen_state = if (params) |p| p.gen_state else null,
        .n_frames = n_frames,
        .top_k = if (params) |p| p.top_k else 30,
        .top_p = if (params) |p| p.top_p else 0.9,
        .temp = if (params) |p| p.temp else 1.0,
        .arena = arena_state.allocator(),
    };
    return if (gen_process == .gen_wav) b.buildCodec() else buildFastAr(&b);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
