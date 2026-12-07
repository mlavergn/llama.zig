//! The YuE2 generator's mtmd graphs; the NAR transformer itself runs on a
//! llama context (`mtmd.zig`'s `genFlowYue2`):
//!
//! - LATENT_IN: latent rows to backbone embd rows
//! - LATENT_OUT: backbone hidden rows to velocity rows
//! - GEN_WAV: the Oobleck VAE decoder, latent rows to interleaved stereo PCM
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/yue2-gen.cpp` at v1.1.0
//! (`171527522`), the `mtmd_graph_yue2_gen` declaration in
//! `llama.cpp/tools/mtmd/models/models.h`, and the `PROJECTOR_TYPE_YUE2_GEN`
//! arm of `mtmd_get_graph_builder` (`llama.cpp/tools/mtmd/mtmd-graph.cpp`).
//! Each declaration names what it ports and the line it began at.

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");

/// `n_latent` (mtmd/models/models.h:792 @171527522), a static member of `mtmd_graph_yue2_gen`.
pub const n_latent: c_int = 64;
/// `n_freq` (mtmd/models/models.h:793 @171527522): the time embedder input.
pub const n_freq: c_int = 256;
/// `n_channels` (mtmd/models/models.h:794 @171527522).
pub const n_channels: c_int = 2;
/// `vae_ratio` (mtmd/models/models.h:795 @171527522): output samples per latent frame.
pub const vae_ratio: c_int = 1920;
/// `vae_trim` (mtmd/models/models.h:796 @171527522): a decode of n frames has
/// `vae_ratio * n - vae_trim` samples.
pub const vae_trim: c_int = 64;
/// `rope_theta` (mtmd/models/models.h:797 @171527522).
pub const rope_theta: f32 = 1000000.0;
/// `n_ctx_max` (mtmd/models/models.h:798 @171527522): the AR prefix and the NAR rows of one chunk.
pub const n_ctx_max: c_int = 24576;
/// `ode_steps` (mtmd/models/models.h:799 @171527522): midpoint solver.
pub const ode_steps: c_int = 32;

/// Ports `build` (yue2-gen.cpp:3 @171527522), a member of
/// `mtmd_graph_yue2_gen`, with the builder's parameters derived as
/// `mtmd_get_graph_builder`'s `PROJECTOR_TYPE_YUE2_GEN` arm does
/// (mtmd-graph.cpp:1085 @171527522).
///
/// Parameters: `g` the graph to build; `params` the encode, null on
/// reserve.
/// Return: the graph, owned by `g`.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const gen_process: mtmd.impl.GenProcessType = if (params) |p| p.gen_process else .latent_in;
    var n_rows: c_int = 1;
    if (params) |p| if (p.feats) |feats| {
        const n_col: usize = if (gen_process == .latent_out) @intCast(mtmd.graph.ne(g.model.yue2.out_w, 0)) else n_latent;
        mtmd.impl.ggmlAssert(feats.items.len != 0 and feats.items.len % n_col == 0, "mtmd-graph.cpp", 1091, "!params->feats->empty() && params->feats->size() % n_col == 0");
        n_rows = @intCast(feats.items.len / n_col);
    };

    const ctx0 = g.ctx0;
    const y = &g.model.yue2;

    if (gen_process == .latent_in or gen_process == .latent_out) {
        const is_in = gen_process == .latent_in;
        const w = if (is_in) y.inp_w else y.out_w;
        const b = if (is_in) y.inp_b else y.out_b;
        var cur = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, mtmd.graph.ne(w, 0), n_rows);
        _ = llama.impl.llama_c.ggml_set_name(cur, "inp_feats");
        llama.impl.llama_c.ggml_set_input(cur);
        cur = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(w, cur), b);
        _ = llama.impl.llama_c.ggml_set_name(cur, "out_feats");
        llama.impl.llama_c.ggml_set_output(cur);
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, cur);
        return g.gf;
    }

    mtmd.impl.ggmlAssert(gen_process == .gen_wav, "yue2-gen.cpp", 20, "gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV");

    const inp = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, n_latent, n_rows);
    _ = llama.impl.llama_c.ggml_set_name(inp, "inp_feats");
    llama.impl.llama_c.ggml_set_input(inp);

    var x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, inp)); // [T, n_latent]
    x = mtmd.models.snake_vae.buildSnakeVae(g, x, &g.model.snake_vae); // [T, n_channels]

    x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x)); // interleaved
    _ = llama.impl.llama_c.ggml_set_name(x, "out_audio");
    llama.impl.llama_c.ggml_set_output(x);
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, x);
    return g.gf;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
