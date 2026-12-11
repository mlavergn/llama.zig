//! `GGML_OP_GATED_DELTA_NET`: the gated delta rule recurrence of Qwen3.5's
//! linear-attention layers (and Kimi's KDA variant, a per-channel gate),
//! plus the entry point the compute loop's fusion uses to write the
//! recurrent-state snapshots straight into the cache.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/gated_delta_net.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/gated_delta_net.cuh` at v1.1.1
//! (`1579b0254`). The kernel, `gated_delta_net_cuda`, stays CUDA. Each
//! warp owns four state columns (#30087), and a long non-KDA
//! prefill goes to the chunked kernel in `gated_delta_net_mma.zig` first
//! (#29353).

const ggml = @import("../module.zig");
/// Ports `ggml_cuda_gated_delta_net_fused_cache` (gated_delta_net.cuh:5
/// @1579b0254): the fused kernel's recurrent-state output. Strides in
/// elements; the per-sequence stride is always `D`, set in-kernel.
pub const FusedCache = struct {
    /// Rollback slot 0.
    data: ?*f32,
    /// Between rollback slots (0 when K == 1).
    slot_stride: i64,

    /// rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    in_dst: [4]?*f32 = @splat(null),
    /// Token stride in elements.
    in_nb2: [4]i64 = @splat(0),
    /// Seq stride in elements.
    in_nb3: [4]i64 = @splat(0),
};

/// Ports `gdn_replay_args` (gated_delta_net.cu:10 @1579b0254): the pending
/// tokens to run before the new ones (see `ggml_gated_delta_net_ext`),
/// passed to the kernel by value.
const ReplayArgs = extern struct {
    /// [S_v, H_k, n_pend, n_seqs]
    pk: ?*const f32 = null,
    /// [S_v, H, n_pend, n_seqs]
    pv: ?*const f32 = null,
    /// [g0, H, 2*n_pend, n_seqs], gates then betas
    pgb: ?*const f32 = null,
    /// [n_seqs]
    n_rep: ?*const i32 = null,
    // head, token and seq strides in floats
    sk1: i64 = 0,
    sk2: i64 = 0,
    sk3: i64 = 0,
    sv1: i64 = 0,
    sv2: i64 = 0,
    sv3: i64 = 0,
    sg1: i64 = 0,
    sg2: i64 = 0,
    sg3: i64 = 0,
    n_pend: c_int = 0,
    /// write the state after the replay, not the final one
    keep: bool = false,

    /// optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    st: [4]?*f32 = @splat(null),
    /// token stride in floats
    st2: [4]i64 = @splat(0),
    /// seq stride in floats
    st3: [4]i64 = @splat(0),
};

comptime {
    // Four pointers, nine int64_t, an int and a bool padded to 8, then four
    // pointers and eight int64_t: what the kernel reads by offset.
    if (@sizeOf(ReplayArgs) != 208 or @offsetOf(ReplayArgs, "n_pend") != 104 or @offsetOf(ReplayArgs, "keep") != 108 or @offsetOf(ReplayArgs, "st") != 112) {
        @compileError("gdn_replay_args: a field is not where the kernel reads it");
    }
}

/// An `int64_t` into a `dim3` member, which is `unsigned int`.
fn dim(x: i64) u32 {
    return @truncate(@as(u64, @bitCast(x)));
}

/// Ports `gdn_cols_per_warp` (gated_delta_net.cu:7 @1579b0254): the state
/// columns one warp owns, and the kernel's defaulted fourth template
/// argument.
const gdn_cols_per_warp = 4;

/// Ports `launch_gated_delta_net` (gated_delta_net.cu:277 @1579b0254).
fn launchGatedDeltaNet(
    comptime kda: bool,
    comptime keep_rs_t: bool,
    comptime replay: bool,
    q_d: ?*const anyopaque,
    k_d: ?*const anyopaque,
    v_d: ?*const anyopaque,
    g_d: ?*const anyopaque,
    b_d: ?*const anyopaque,
    s_d: ?*const anyopaque,
    dst_d: ?*anyopaque,
    state_d: ?*anyopaque,
    S_v: i64,
    H: i64,
    n_tokens: i64,
    n_seqs: i64,
    sq1: i64,
    sq2: i64,
    sq3: i64,
    sv1: i64,
    sv2: i64,
    sv3: i64,
    sb1: i64,
    sb2: i64,
    sb3: i64,
    neqk1: i64,
    rq3: i64,
    scale: f32,
    state_slot_stride: i64,
    K: c_int,
    rep: *const ReplayArgs,
    stream: ggml.cuda.common.cuda_c.cudaStream_t,
) void {
    //TODO: Add chunked kernel for even faster pre-fill
    const warp_size: c_int = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const nsm: c_int = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].nsm;
    const cols_per_warp = gdn_cols_per_warp;
    var num_warps: c_int = 4;
    while (num_warps > 1 and H * n_seqs * @divTrunc(S_v, cols_per_warp * num_warps) < nsm) {
        num_warps = @divTrunc(num_warps, 2);
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    const grid_dims: ggml.cuda.kernels.Dim3 = .{ .x = dim(H), .y = dim(n_seqs), .z = dim(@divTrunc(S_v + cols_per_warp * num_warps - 1, cols_per_warp * num_warps)) };
    const block_dims: ggml.cuda.kernels.Dim3 = .{ .x = if (warp_size <= S_v) @bitCast(warp_size) else dim(S_v), .y = @bitCast(num_warps), .z = 1 };

    const neqk1_magic = ggml.cuda.common.initFastdivValues(@bitCast(neqk1));
    const rq3_magic = ggml.cuda.common.initFastdivValues(@bitCast(rq3));

    const params: ggml.cuda.kernels.LaunchParams = .{ .grid = grid_dims, .block = block_dims, .shmem = 0, .stream = stream };
    const args = .{
        q_d,      k_d,    v_d,         g_d,       b_d,   s_d,               dst_d, state_d, H,
        n_tokens, n_seqs, sq1,         sq2,       sq3,   sv1,               sv2,   sv3,     sb1,
        sb2,      sb3,    neqk1_magic, rq3_magic, scale, state_slot_stride, K,     rep.*,
    };
    switch (S_v) {
        inline 16, 32, 64, 128 => |s| ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get("gated_delta_net", ggml.cuda.kernels.tmpl("gated_delta_net_cuda", &.{ ggml.cuda.kernels.int(s), ggml.cuda.kernels.boolean(kda), ggml.cuda.kernels.boolean(keep_rs_t), ggml.cuda.kernels.boolean(replay), ggml.cuda.kernels.int(gdn_cols_per_warp) })), params, args),
        else => ggml.impl.abort("fatal error"),
    }
}

/// Ports `ggml_cuda_gdn_mma_args_from_tensor` (gated_delta_net.cu:337
/// @1579b0254): the chunked kernel's arguments; `state_out` is the
/// caller's.
fn gdnMmaArgsFromTensor(dst: *const ggml.impl.ggml_c.ggml_tensor) ggml.cuda.gated_delta_net_mma.Args {
    const q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const k = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const v = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);
    const g = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[3]);
    const beta = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[4]);
    const state = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[5]);

    const S_v = v.ne[0];
    const H = v.ne[1];
    const f = @sizeOf(f32);
    return .{
        .q = @ptrCast(@alignCast(q.data)),
        .k = @ptrCast(@alignCast(k.data)),
        .v = @ptrCast(@alignCast(v.data)),
        .g = @ptrCast(@alignCast(g.data)),
        .beta = @ptrCast(@alignCast(beta.data)),
        .state = @ptrCast(@alignCast(state.data)),
        .dst = @ptrCast(@alignCast(dst.data)),
        .state_out = null,
        .H = H,
        .H_k = q.ne[1],
        .n_tokens = v.ne[2],
        .n_seqs = v.ne[3],
        .rq3 = @divTrunc(v.ne[3], q.ne[3]),
        .sq1 = @intCast(q.nb[1] / f),
        .sq2 = @intCast(q.nb[2] / f),
        .sq3 = @intCast(q.nb[3] / f),
        .sv1 = @intCast(v.nb[1] / f),
        .sv2 = @intCast(v.nb[2] / f),
        .sv3 = @intCast(v.nb[3] / f),
        .sb1 = @intCast(beta.nb[1] / f),
        .sb2 = @intCast(beta.nb[2] / f),
        .sb3 = @intCast(beta.nb[3] / f),
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(S_v))),
        .eligible = g.ne[0] == 1 and ggml.impl.getOpParamsI32(dst, 0) < v.ne[2] and S_v == 128 and q.ne[0] == 128,
    };
}

/// Ports `ggml_cuda_op_gated_delta_net_impl` (gated_delta_net.cu:375
/// @1579b0254): with `src[6..9]` set (`ggml_gated_delta_net_ext`), the
/// pending tokens are replayed into the state before the new ones.
fn opGatedDeltaNetImpl(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor, cache: ?*const FusedCache) void {
    const src_q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const src_k = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const src_v = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);
    const src_g = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[3]);
    const src_beta = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[4]);
    const src_state = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[5]);

    const neq1 = src_q.ne[1];
    const neq3 = src_q.ne[3];
    const nek3 = src_k.ne[3];
    const nbq1 = src_q.nb[1];
    const nbq2 = src_q.nb[2];
    const nbq3 = src_q.nb[3];
    const nek1 = src_k.ne[1];
    const nev0 = src_v.ne[0];
    const nev1 = src_v.ne[1];
    const nev2 = src_v.ne[2];
    const nev3 = src_v.ne[3];
    const nbv1 = src_v.nb[1];
    const nbv2 = src_v.nb[2];
    const nbv3 = src_v.nb[3];
    const nbb1 = src_beta.nb[1];
    const nbb2 = src_beta.nb[2];
    const nbb3 = src_beta.nb[3];

    const S_v = nev0;
    const H = nev1;
    const n_tokens = nev2;
    const n_seqs = nev3;

    const kda = src_g.ne[0] == S_v;

    ggml.impl.assert(neq1 == nek1, "neq1 == nek1");
    const neqk1 = neq1;

    ggml.impl.assert(neq3 > 0 and nev3 >= neq3 and @rem(nev3, neq3) == 0, "neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0");
    ggml.impl.assert(nek3 == neq3, "nek3 == neq3");
    const rq3 = @divTrunc(nev3, neq3);

    const q_d: ?*const anyopaque = src_q.data;
    const k_d: ?*const anyopaque = src_k.data;
    const v_d: ?*const anyopaque = src_v.data;
    const g_d: ?*const anyopaque = src_g.data;
    const b_d: ?*const anyopaque = src_beta.data;

    const s_d: ?*const anyopaque = src_state.data;
    const dst_d: [*]f32 = @ptrCast(@alignCast(dst.data));

    ggml.impl.assert(ggml.types.ggml_is_contiguous_rows(src_q), "ggml_is_contiguous_rows(src_q)");
    ggml.impl.assert(ggml.types.ggml_is_contiguous_rows(src_k), "ggml_is_contiguous_rows(src_k)");
    ggml.impl.assert(ggml.types.ggml_is_contiguous_rows(src_v), "ggml_is_contiguous_rows(src_v)");
    ggml.impl.assert(ggml.types.ggml_are_same_stride(src_q, src_k), "ggml_are_same_stride(src_q, src_k)");
    ggml.impl.assert(src_g.ne[0] == 1 or kda, "src_g->ne[0] == 1 || kda");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src_g), "ggml_is_contiguous(src_g)");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src_beta), "ggml_is_contiguous(src_beta)");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src_state), "ggml_is_contiguous(src_state)");

    // strides in floats (beta strides used for both g and beta offset computation)
    const sq1: i64 = @intCast(nbq1 / @sizeOf(f32));
    const sq2: i64 = @intCast(nbq2 / @sizeOf(f32));
    const sq3: i64 = @intCast(nbq3 / @sizeOf(f32));
    const sv1: i64 = @intCast(nbv1 / @sizeOf(f32));
    const sv2: i64 = @intCast(nbv2 / @sizeOf(f32));
    const sv3: i64 = @intCast(nbv3 / @sizeOf(f32));
    const sb1: i64 = @intCast(nbb1 / @sizeOf(f32));
    const sb2: i64 = @intCast(nbb2 / @sizeOf(f32));
    const sb3: i64 = @intCast(nbb3 / @sizeOf(f32));

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(S_v)));

    const stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const K = ggml.impl.getOpParamsI32(dst, 0);
    const keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    var state_d: ?*anyopaque = dst_d + @as(usize, @intCast(S_v * H * n_tokens * n_seqs));
    var state_slot_stride: i64 = S_v * S_v * H * n_seqs;
    if (cache) |fc| {
        state_d = fc.data;
        state_slot_stride = fc.slot_stride;
    }

    const src_pend: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[6];

    var rep: ReplayArgs = .{};
    if (src_pend) |pend| {
        const src_pv = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[7]);
        const src_pgb = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[8]);

        ggml.impl.assert(K == 1, "K == 1");
        rep.pk = @ptrCast(@alignCast(pend.data));
        rep.pv = @ptrCast(@alignCast(src_pv.data));
        rep.pgb = @ptrCast(@alignCast(src_pgb.data));
        rep.n_rep = @ptrCast(@alignCast(ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[9]).data));
        rep.sk1 = @intCast(pend.nb[1] / @sizeOf(f32));
        rep.sk2 = @intCast(pend.nb[2] / @sizeOf(f32));
        rep.sk3 = @intCast(pend.nb[3] / @sizeOf(f32));
        rep.sv1 = @intCast(src_pv.nb[1] / @sizeOf(f32));
        rep.sv2 = @intCast(src_pv.nb[2] / @sizeOf(f32));
        rep.sv3 = @intCast(src_pv.nb[3] / @sizeOf(f32));
        rep.sg1 = @intCast(src_pgb.nb[1] / @sizeOf(f32));
        rep.sg2 = @intCast(src_pgb.nb[2] / @sizeOf(f32));
        rep.sg3 = @intCast(src_pgb.nb[3] / @sizeOf(f32));
        rep.n_pend = ggml.impl.getOpParamsI32(dst, 1);
        rep.keep = ggml.impl.getOpParamsI32(dst, 2) != 0;
        if (cache) |fc| {
            for (0..4) |i| {
                rep.st[i] = fc.in_dst[i];
                rep.st2[i] = fc.in_nb2[i];
                rep.st3[i] = fc.in_nb3[i];
            }
        }
    }

    // GDN_LAUNCH_N / GDN_LAUNCH: every argument but the template's, the
    // token count and the replay arguments.
    const L = struct {
        q_d: ?*const anyopaque,
        k_d: ?*const anyopaque,
        v_d: ?*const anyopaque,
        g_d: ?*const anyopaque,
        b_d: ?*const anyopaque,
        s_d: ?*const anyopaque,
        dst_d: ?*anyopaque,
        state_d: ?*anyopaque,
        S_v: i64,
        H: i64,
        n_seqs: i64,
        sq1: i64,
        sq2: i64,
        sq3: i64,
        sv1: i64,
        sv2: i64,
        sv3: i64,
        sb1: i64,
        sb2: i64,
        sb3: i64,
        neqk1: i64,
        rq3: i64,
        scale: f32,
        state_slot_stride: i64,
        K: c_int,
        stream: ggml.cuda.common.cuda_c.cudaStream_t,

        fn n(l: @This(), comptime KDA: bool, comptime KEEP: bool, comptime REPLAY: bool, N_TOKENS: i64, REP: *const ReplayArgs) void {
            launchGatedDeltaNet(KDA, KEEP, REPLAY, l.q_d, l.k_d, l.v_d, l.g_d, l.b_d, l.s_d, l.dst_d, l.state_d, l.S_v, l.H, N_TOKENS, l.n_seqs, l.sq1, l.sq2, l.sq3, l.sv1, l.sv2, l.sv3, l.sb1, l.sb2, l.sb3, l.neqk1, l.rq3, l.scale, l.state_slot_stride, l.K, REP, l.stream);
        }
    };
    const l: L = .{ .q_d = q_d, .k_d = k_d, .v_d = v_d, .g_d = g_d, .b_d = b_d, .s_d = s_d, .dst_d = @ptrCast(dst_d), .state_d = state_d, .S_v = S_v, .H = H, .n_seqs = n_seqs, .sq1 = sq1, .sq2 = sq2, .sq3 = sq3, .sv1 = sv1, .sv2 = sv2, .sv3 = sv3, .sb1 = sb1, .sb2 = sb2, .sb3 = sb3, .neqk1 = neqk1, .rq3 = rq3, .scale = scale, .state_slot_stride = state_slot_stride, .K = K, .stream = stream };

    if (src_pend == null) {
        var mma_args = gdnMmaArgsFromTensor(dst);
        mma_args.state_out = @ptrCast(@alignCast(state_d));
        if (ggml.cuda.gated_delta_net_mma.launch(ctx.device, &mma_args, stream)) {
            return;
        }
    } else if (!rep.keep and rep.st[0] == null) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        var mma_args = gdnMmaArgsFromTensor(dst);
        mma_args.state = @ptrCast(@alignCast(state_d));
        mma_args.state_out = @ptrCast(@alignCast(state_d));
        if (ggml.cuda.gated_delta_net_mma.supported(ctx.device, &mma_args)) {
            var rep_only = rep;
            rep_only.keep = true;
            l.n(false, false, true, 0, &rep_only);
            _ = ggml.cuda.gated_delta_net_mma.launch(ctx.device, &mma_args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            l.n(true, true, false, n_tokens, &rep);
        } else if (src_pend != null) {
            l.n(true, false, true, n_tokens, &rep);
        } else {
            l.n(true, false, false, n_tokens, &rep);
        }
    } else {
        if (keep_rs) {
            l.n(false, true, false, n_tokens, &rep);
        } else if (src_pend != null) {
            l.n(false, false, true, n_tokens, &rep);
        } else {
            l.n(false, false, false, n_tokens, &rep);
        }
    }
}

/// Ports `ggml_cuda_op_gated_delta_net` (gated_delta_net.cu:532 @1579b0254).
pub fn opGatedDeltaNet(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    opGatedDeltaNetImpl(ctx, dst, null);
}

/// Ports `ggml_cuda_op_gated_delta_net_fused_cache` (gated_delta_net.cu:536
/// @1579b0254): the same op, writing the snapshot(s) into the cache
/// instead of `dst`.
pub fn opGatedDeltaNetFusedCache(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor, cache: FusedCache) void {
    opGatedDeltaNetImpl(ctx, dst, &cache);
}
