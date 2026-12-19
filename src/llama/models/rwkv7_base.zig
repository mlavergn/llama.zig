//! The RWKV-7 blocks RWKV-7 and ARWKV-7 share: the time mix, with its
//! low-rank decay, in-context learning rate and value residual, and
//! RWKV-7's channel mix.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/src/models/rwkv7-base.cpp` at v1.1.1
//! (`1579b0254`): `llm_build_rwkv7_base`'s `build_rwkv7_channel_mix` and
//! `build_rwkv7_time_mix`. Its constructor only stores the model, which the
//! port passes to each function instead.

const std = @import("std");
const llama = @import("../module.zig");
const ggml = @import("ggml");

/// A C++ `double` literal passed for a `float` parameter: rounded to
/// double first, then to float, as the C++ converts it.
fn doubleToFloat(comptime x: f64) f32 {
    return @floatCast(x);
}

/// Ports `llm_build_rwkv7_base`'s `build_rwkv7_channel_mix`
/// (models/rwkv7-base.cpp:8 @1579b0254): the squared-ReLU feed-forward.
pub fn buildRwkv7ChannelMix(b: *const llama.graph.Builder, layer: *const llama.model.Layer, cur_: *ggml.types.ggml_tensor, x_prev: *ggml.types.ggml_tensor, arch: llama.arch_table.Arch) *ggml.types.ggml_tensor {
    const ctx = b.ctx0;
    var cur = cur_;
    const sx: *ggml.types.ggml_tensor = ggml.ops.ggml_sub(ctx, x_prev, cur);
    switch (arch) {
        .rwkv7 => {
            const xk: *ggml.types.ggml_tensor = ggml.ops.ggml_add(ctx, ggml.ops.ggml_mul(ctx, sx, layer.channel_mix_lerp_k.?), cur);

            const k: *ggml.types.ggml_tensor = ggml.ops.ggml_sqr(ctx, ggml.ops.ggml_relu(ctx, b.buildLoraMm(layer.channel_mix_key.?, xk)));

            cur = b.buildLoraMm(layer.channel_mix_value.?, k);
        },
        else => llama.impl.abort("models/rwkv7-base.cpp", 24, "fatal error"),
    }
    return cur;
}

/// Ports `llm_build_rwkv7_base`'s `build_rwkv7_time_mix`
/// (models/rwkv7-base.cpp:29 @1579b0254): the WKV-7 recurrence.
/// `first_layer_value` is the first layer's value, set by the first call
/// and mixed back into every later layer's.
pub fn buildRwkv7TimeMix(model: *const llama.model.Model, b: *const llama.graph.Builder, inp: *const llama.graph.InpRs, cur_: *ggml.types.ggml_tensor, x_prev: *ggml.types.ggml_tensor, first_layer_value: *?*ggml.types.ggml_tensor, ubatch: *const llama.batch.Ubatch, il: c_int) *ggml.types.ggml_tensor {
    const ctx = b.ctx0;
    const hp = b.hparams;
    const mctx_cur = b.mctx.?.cast(llama.memory_recurrent.RecurrentContext);

    const n_tokens: i64 = ubatch.n_tokens;
    const n_seqs: i64 = ubatch.n_seqs;
    const n_embd: i64 = hp.n_embd;
    const head_size: i64 = hp.wkv_head_size;
    const head_count: i64 = @divTrunc(n_embd, head_size);
    const n_seq_tokens: i64 = ubatch.n_seq_tokens;

    const kv_head: usize = mctx_cur.getHead();

    const layer = &model.layers[@intCast(il)];

    const has_gating = layer.time_mix_g1 != null and layer.time_mix_g2 != null;

    const f32_size: usize = @sizeOf(f32);
    const tok: usize = @intCast(n_embd * n_tokens);

    var sx: *ggml.types.ggml_tensor = ggml.ops.ggml_sub(ctx, x_prev, cur_);
    const dummy: *ggml.types.ggml_tensor = ggml.context.ggml_new_tensor_4d(ctx, ggml.types.GGML_TYPE_F32, n_embd, n_seq_tokens, n_seqs, if (has_gating) 6 else 5);
    sx = ggml.ops.ggml_repeat(ctx, sx, dummy);

    const xxx: *ggml.types.ggml_tensor = ggml.ops.ggml_add(ctx, ggml.ops.ggml_mul(ctx, sx, layer.time_mix_lerp_fused.?), cur_);

    const xr: *ggml.types.ggml_tensor = ggml.ops.ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx.nb[1], 0);
    const xw: *ggml.types.ggml_tensor = ggml.ops.ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx.nb[1], tok * f32_size);
    const xk: *ggml.types.ggml_tensor = ggml.ops.ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx.nb[1], tok * 2 * f32_size);
    const xv: *ggml.types.ggml_tensor = ggml.ops.ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx.nb[1], tok * 3 * f32_size);
    const xa: *ggml.types.ggml_tensor = ggml.ops.ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx.nb[1], tok * 4 * f32_size);
    const xg: ?*ggml.types.ggml_tensor = if (has_gating) ggml.ops.ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx.nb[1], tok * 5 * f32_size) else null;

    var r = b.buildLoraMm(layer.time_mix_receptance.?, xr);
    var w: *ggml.types.ggml_tensor = ggml.ops.ggml_add(ctx, b.buildLoraMm(layer.time_mix_w2.?, ggml.ops.ggml_tanh(ctx, b.buildLoraMm(layer.time_mix_w1.?, xw))), layer.time_mix_w0.?);
    w = ggml.ops.ggml_exp(ctx, ggml.ops.ggml_scale(ctx, ggml.ops.ggml_sigmoid(ctx, w), doubleToFloat(-0.606531)));

    var k = b.buildLoraMm(layer.time_mix_key.?, xk);
    var v = b.buildLoraMm(layer.time_mix_value.?, xv);
    if (first_layer_value.* == null) {
        first_layer_value.* = v;
    } else {
        // Add the first layer's value as a residual connection.
        v = ggml.ops.ggml_add(ctx, v, ggml.ops.ggml_mul(ctx, ggml.ops.ggml_sub(ctx, first_layer_value.*.?, v), ggml.ops.ggml_sigmoid(ctx, ggml.ops.ggml_add(ctx, b.buildLoraMm(layer.time_mix_v2.?, b.buildLoraMm(layer.time_mix_v1.?, xv)), layer.time_mix_v0.?))));
    }
    var g: ?*ggml.types.ggml_tensor = null;
    if (layer.time_mix_g1 != null and layer.time_mix_g2 != null) {
        g = b.buildLoraMm(layer.time_mix_g2.?, ggml.ops.ggml_sigmoid(ctx, b.buildLoraMm(layer.time_mix_g1.?, xg.?)));
    }
    var a: *ggml.types.ggml_tensor = ggml.ops.ggml_sigmoid(ctx, ggml.ops.ggml_add(ctx, b.buildLoraMm(layer.time_mix_a2.?, b.buildLoraMm(layer.time_mix_a1.?, xa)), layer.time_mix_a0.?));

    var kk: *ggml.types.ggml_tensor = ggml.ops.ggml_reshape_3d(ctx, ggml.ops.ggml_mul(ctx, k, layer.time_mix_k_k.?), head_size, head_count, n_tokens);
    kk = ggml.ops.ggml_l2_norm(ctx, kk, doubleToFloat(1e-12));

    const ka: *ggml.types.ggml_tensor = ggml.ops.ggml_mul(ctx, k, layer.time_mix_k_a.?);
    k = ggml.ops.ggml_add(ctx, k, ggml.ops.ggml_sub(ctx, ggml.ops.ggml_mul(ctx, a, ka), ka));

    r = ggml.ops.ggml_reshape_3d(ctx, r, head_size, head_count, n_tokens);
    w = ggml.ops.ggml_reshape_3d(ctx, w, head_size, head_count, n_tokens);
    k = ggml.ops.ggml_reshape_3d(ctx, k, head_size, head_count, n_tokens);
    v = ggml.ops.ggml_reshape_3d(ctx, v, head_size, head_count, n_tokens);
    a = ggml.ops.ggml_reshape_3d(ctx, a, head_size, head_count, n_tokens);

    const s_l = mctx_cur.getSL(il);
    const n_embd_s: usize = hp.nEmbdS();
    var wkv_state = b.buildRs(inp, s_l, @intCast(n_embd_s), @intCast(n_seqs), null);

    const wkv_output: *ggml.types.ggml_tensor = ggml.ops.ggml_rwkv_wkv7(ctx, r, w, k, v, ggml.ops.ggml_neg(ctx, kk), ggml.ops.ggml_mul(ctx, kk, a), wkv_state);
    var cur: *ggml.types.ggml_tensor = ggml.ops.ggml_view_1d(ctx, wkv_output, n_embd * n_tokens, 0);
    wkv_state = ggml.ops.ggml_view_1d(ctx, wkv_output, n_embd * head_size * n_seqs, tok * f32_size);

    ggml.graph.ggml_build_forward_expand(b.gf, ggml.ops.ggml_cpy(ctx, wkv_state, ggml.ops.ggml_view_1d(ctx, s_l, @as(i64, @intCast(n_embd_s)) * n_seqs, n_embd_s * kv_head * ggml.types.ggml_element_size(s_l))));

    if (layer.time_mix_ln != null and layer.time_mix_ln_b != null) {
        // A group norm with head_count groups.
        cur = ggml.ops.ggml_reshape_3d(ctx, cur, @divTrunc(n_embd, head_count), head_count, n_tokens);
        cur = ggml.ops.ggml_norm(ctx, cur, 64e-5);

        // Back to regular vectors.
        cur = ggml.ops.ggml_reshape_2d(ctx, cur, n_embd, n_tokens);
        cur = ggml.ops.ggml_add(ctx, ggml.ops.ggml_mul(ctx, cur, layer.time_mix_ln.?), layer.time_mix_ln_b.?);
    } else {
        cur = ggml.ops.ggml_reshape_2d(ctx, cur, n_embd, n_tokens);
    }
    const rk: *ggml.types.ggml_tensor = ggml.ops.ggml_sum_rows(ctx, ggml.ops.ggml_mul(ctx, ggml.ops.ggml_mul(ctx, k, r), ggml.ops.ggml_reshape_2d(ctx, layer.time_mix_r_k.?, head_size, head_count)));
    cur = ggml.ops.ggml_add(ctx, cur, ggml.ops.ggml_reshape_2d(ctx, ggml.ops.ggml_mul(ctx, v, rk), n_embd, n_tokens));

    if (has_gating) {
        cur = ggml.ops.ggml_mul(ctx, cur, g.?);
    }
    cur = b.buildLoraMm(layer.time_mix_output.?, cur);

    return ggml.ops.ggml_reshape_3d(ctx, cur, n_embd, n_seq_tokens, n_seqs);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
