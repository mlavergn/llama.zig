//! The zonos3 speaker encoder: MECT-B2 and ASTP pooling (ownmect_s2) over
//! a kaldi fbank of the reference clip, then the speaker projection of the
//! backbone, giving the speaker row of the prompt.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/zonos3-spkenc.cpp` at v1.1.0
//! (`171527522`) and the `mtmd_graph_zonos3_spkenc` declaration in
//! `llama.cpp/tools/mtmd/models/models.h`. Each declaration names what it
//! ports and the line it began at. Upstream ports it from the reference
//! ggml runtime (spk-encoder.cpp).

const std = @import("std");
const llama = @import("llama");
const mtmd = @import("../module.zig");
const stdlib = @import("stdlib");

/// `kHidden` (zonos3-spkenc.cpp:8 @171527522).
const k_hidden: i64 = 64;
/// `kFeat` (zonos3-spkenc.cpp:9 @171527522).
const k_feat: i64 = 2560;
/// `kHeads` (zonos3-spkenc.cpp:10 @171527522).
const k_heads: i64 = 4;
/// `kExperts` (zonos3-spkenc.cpp:11 @171527522).
const k_experts: c_int = 4;
/// `kPosK` (zonos3-spkenc.cpp:12 @171527522).
const k_pos_k: c_int = 113;

/// Ports `mect_block` (zonos3-spkenc.cpp:15 @171527522): per block, cnn
/// depth, stride f, stride t.
const MectBlock = struct { cnn: c_int, s_f: c_int, s_t: c_int };

/// Ports `mect_b2` (zonos3-spkenc.cpp:16 @171527522).
const mect_b2 = [_][]const MectBlock{
    &.{ .{ .cnn = 3, .s_f = 1, .s_t = 1 }, .{ .cnn = 3, .s_f = 1, .s_t = 1 } },
    &.{ .{ .cnn = 3, .s_f = 2, .s_t = 1 }, .{ .cnn = 3, .s_f = 1, .s_t = 2 }, .{ .cnn = 3, .s_f = 1, .s_t = 2 }, .{ .cnn = 3, .s_f = 1, .s_t = 2 } },
    &.{ .{ .cnn = 3, .s_f = 2, .s_t = 1 }, .{ .cnn = 3, .s_f = 1, .s_t = 2 }, .{ .cnn = 3, .s_f = 1, .s_t = 2 }, .{ .cnn = 3, .s_f = 1, .s_t = 2 }, .{ .cnn = 3, .s_f = 1, .s_t = 2 } },
    &.{ .{ .cnn = 3, .s_f = 2, .s_t = 1 }, .{ .cnn = 2, .s_f = 1, .s_t = 2 }, .{ .cnn = 2, .s_f = 1, .s_t = 2 } },
};

/// Ports `mtmd_graph_zonos3_spkenc` (mtmd/models/models.h:407 @171527522):
/// the graph and the arena its tensor names are built in.
const Builder = struct {
    g: *mtmd.graph.Graph,
    arena: std.mem.Allocator,

    fn key(self: *const Builder, comptime fmt: []const u8, args: anytype) mtmd.clip.Error![]const u8 {
        return std.fmt.allocPrint(self.arena, "a.spk." ++ fmt, args);
    }

    /// Ports `W` (zonos3-spkenc.cpp:28 @171527522), a member of
    /// `mtmd_graph_zonos3_spkenc`: `zonos3_spk.at()`.
    fn w(self: *const Builder, comptime fmt: []const u8, args: anytype) mtmd.clip.Error!mtmd.graph.T {
        const k = try self.key(fmt, args);
        return self.g.model.zonos3_spk.get(k) orelse mtmd.impl.abortUncaught("std::out_of_range", "map::at:  key not found");
    }

    /// Ports `has` (zonos3-spkenc.cpp:32 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn has(self: *const Builder, comptime fmt: []const u8, args: anytype) mtmd.clip.Error!bool {
        return self.g.model.zonos3_spk.contains(try self.key(fmt, args));
    }

    /// Ports `chan` (zonos3-spkenc.cpp:37 @171527522), a member of
    /// `mtmd_graph_zonos3_spkenc`: `[C]` as a per-channel broadcast over a
    /// `[T, F, C]` activation.
    fn chan(self: *const Builder, v: mtmd.graph.T) mtmd.graph.T {
        return llama.impl.llama_c.ggml_reshape_4d(self.g.ctx0, v, 1, 1, mtmd.graph.ne(v, 0), 1);
    }

    /// Ports `bn` (zonos3-spkenc.cpp:41 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn bn(self: *const Builder, x: mtmd.graph.T, p: []const u8) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        return llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul(ctx0, x, self.chan(try self.w("{s}.scale", .{p}))), self.chan(try self.w("{s}.shift", .{p})));
    }

    /// Ports `conv` (zonos3-spkenc.cpp:45 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn conv(self: *const Builder, x: mtmd.graph.T, p: []const u8, s_t: c_int, s_f: c_int, bias: bool, pad: c_int) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const y = llama.impl.llama_c.ggml_conv_2d_direct(ctx0, try self.w("{s}.weight", .{p}), x, s_t, s_f, pad, pad, 1, 1);
        return if (bias) llama.impl.llama_c.ggml_add(ctx0, y, self.chan(try self.w("{s}.bias", .{p}))) else y;
    }

    /// Ports `grouped3x3` (zonos3-spkenc.cpp:51 @171527522), a member of
    /// `mtmd_graph_zonos3_spkenc`: a grouped 3x3 conv as one depthwise conv
    /// per input slot of a group.
    fn grouped3x3(self: *const Builder, x: mtmd.graph.T, p: []const u8, s_t: c_int, s_f: c_int) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        var n_slot: c_int = 0;
        while (try self.has("{s}.w{d}", .{ p, n_slot })) {
            n_slot += 1;
        }
        const Tn = mtmd.graph.ne(x, 0);
        const F = mtmd.graph.ne(x, 1);
        const IC = mtmd.graph.ne(x, 2);
        const OC = mtmd.graph.ne(try self.w("{s}.w0", .{p}), 3);
        const G = @divTrunc(IC, n_slot);
        const B = @divTrunc(OC, G);
        const x4 = llama.impl.llama_c.ggml_reshape_4d(ctx0, x, Tn, F, n_slot, G);
        var y: mtmd.graph.T = null;
        var j: c_int = 0;
        while (j < n_slot) : (j += 1) {
            var xj = x;
            if (n_slot > 1 or B > 1) {
                const slot = llama.impl.llama_c.ggml_view_4d(ctx0, x4, Tn, F, 1, G, mtmd.graph.nb(x4, 1), mtmd.graph.nb(x4, 2), mtmd.graph.nb(x4, 3), @as(usize, @intCast(j)) * mtmd.graph.nb(x4, 2));
                xj = llama.impl.llama_c.ggml_reshape_3d(ctx0, llama.impl.llama_c.ggml_repeat_4d(ctx0, slot, Tn, F, B, G), Tn, F, OC);
            }
            const t = llama.impl.llama_c.ggml_conv_2d_dw_direct(ctx0, try self.w("{s}.w{d}", .{ p, j }), xj, s_t, s_f, 1, 1, 1, 1);
            y = if (y != null) llama.impl.llama_c.ggml_add(ctx0, y, t) else t;
        }
        return y;
    }

    /// Ports `res_block` (zonos3-spkenc.cpp:76 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn resBlock(self: *const Builder, x: mtmd.graph.T, q: []const u8, s_f: c_int, s_t: c_int) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const a = self.arena;
        var t = try self.grouped3x3(x, try std.fmt.allocPrint(a, "{s}conv1", .{q}), s_t, s_f);
        t = llama.impl.llama_c.ggml_relu(ctx0, try self.bn(try self.conv(t, try std.fmt.allocPrint(a, "{s}pw1", .{q}), 1, 1, true, 0), try std.fmt.allocPrint(a, "{s}bn1", .{q})));
        t = try self.grouped3x3(t, try std.fmt.allocPrint(a, "{s}conv2", .{q}), 1, 1);
        t = llama.impl.llama_c.ggml_relu(ctx0, try self.bn(try self.conv(t, try std.fmt.allocPrint(a, "{s}pw2", .{q}), 1, 1, true, 0), try std.fmt.allocPrint(a, "{s}bn2", .{q})));
        var sc = x;
        if (try self.has("{s}sc.weight", .{q})) {
            sc = try self.bn(try self.conv(x, try std.fmt.allocPrint(a, "{s}sc", .{q}), s_t, s_f, false, 0), try std.fmt.allocPrint(a, "{s}sc.bn", .{q}));
        }
        return llama.impl.llama_c.ggml_add(ctx0, t, sc);
    }

    /// Ports `linear` (zonos3-spkenc.cpp:88 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn linear(self: *const Builder, x: mtmd.graph.T, p: []const u8) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        return llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, try self.w("{s}.weight", .{p}), x), try self.w("{s}.bias", .{p}));
    }

    /// Ports `layer_norm` (zonos3-spkenc.cpp:92 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn layerNorm(self: *const Builder, x: mtmd.graph.T, p: []const u8) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        return llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul(ctx0, llama.impl.llama_c.ggml_norm(ctx0, x, 1e-6), try self.w("{s}.weight", .{p})), try self.w("{s}.bias", .{p}));
    }

    /// Ports `flatten` (zonos3-spkenc.cpp:97 @171527522), a member of
    /// `mtmd_graph_zonos3_spkenc`: `[T, F, C]` -> `[F*C, T]`, `k = f*C + c`.
    fn flatten(self: *const Builder, x: mtmd.graph.T) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const Tn = mtmd.graph.ne(x, 0);
        const F = mtmd.graph.ne(x, 1);
        const C = mtmd.graph.ne(x, 2);
        return llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_permute(ctx0, x, 2, 1, 0, 3)), F * C, Tn);
    }

    /// Ports `unflatten` (zonos3-spkenc.cpp:102 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn unflatten(self: *const Builder, x: mtmd.graph.T, F: i64, C: i64) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        return llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_permute(ctx0, llama.impl.llama_c.ggml_reshape_3d(ctx0, x, C, F, mtmd.graph.ne(x, 1)), 2, 1, 0, 3));
    }

    /// The `heads` lambda of `attention`: `[64, T]` -> `[hd, T, n_head]`.
    fn heads(self: *const Builder, z: mtmd.graph.T, hd: i64, Tn: i64) mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        return llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_permute(ctx0, llama.impl.llama_c.ggml_reshape_3d(ctx0, z, hd, k_heads, Tn), 0, 2, 1, 3));
    }

    /// Ports `attention` (zonos3-spkenc.cpp:106 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn attention(self: *const Builder, h: mtmd.graph.T, p: []const u8) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const a = self.arena;
        const Tn = mtmd.graph.ne(h, 1);
        const hd: i64 = @divTrunc(k_hidden, k_heads);
        const q = llama.impl.llama_c.ggml_scale(ctx0, try self.linear(h, try std.fmt.allocPrint(a, "{s}attn.q", .{p})), 1.0 / stdlib.libm.sqrtfInt(hd));
        const k = try self.linear(h, try std.fmt.allocPrint(a, "{s}attn.k", .{p}));
        const v = try self.linear(h, try std.fmt.allocPrint(a, "{s}attn.v", .{p}));
        const qp = self.heads(q, hd, Tn);
        const kp = self.heads(k, hd, Tn);
        const vt = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_permute(ctx0, self.heads(v, hd, Tn), 1, 0, 2, 3)); // [T, hd, n_head]
        // queries in blocks, so long clips do not need a T x T score matrix per head
        var o: mtmd.graph.T = null;
        var start: i64 = 0;
        while (start < Tn) : (start += 512) {
            const nq = @min(512, Tn - start);
            const qb = llama.impl.llama_c.ggml_view_3d(ctx0, qp, hd, nq, k_heads, mtmd.graph.nb(qp, 1), mtmd.graph.nb(qp, 2), @as(usize, @intCast(start)) * mtmd.graph.nb(qp, 1));
            const score = llama.impl.llama_c.ggml_soft_max(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, kp, qb)); // [T, nq, n_head]
            var ob = llama.impl.llama_c.ggml_mul_mat(ctx0, vt, score); // [hd, nq, n_head]
            ob = llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_permute(ctx0, ob, 0, 2, 1, 3)), k_hidden, nq);
            o = if (o != null) llama.impl.llama_c.ggml_concat(ctx0, o, ob, 1) else ob;
        }
        return self.linear(o, try std.fmt.allocPrint(a, "{s}attn.o", .{p}));
    }

    /// Ports `moe_ffn` (zonos3-spkenc.cpp:132 @171527522), a member of
    /// `mtmd_graph_zonos3_spkenc`: soft MoE, all experts run, weighted by
    /// the router.
    fn moeFfn(self: *const Builder, h: mtmd.graph.T, p: []const u8) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const r = llama.impl.llama_c.ggml_soft_max(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, try self.w("{s}moe.gate.weight", .{p}), h)); // [n_expert, T]
        const e = llama.impl.llama_c.ggml_gelu(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, try self.w("{s}moe.experts.weight", .{p}), h)); // [64 * n_expert, T]
        var mix: mtmd.graph.T = null;
        var i: usize = 0;
        while (i < k_experts) : (i += 1) {
            const ei = llama.impl.llama_c.ggml_view_2d(ctx0, e, k_hidden, mtmd.graph.ne(e, 1), mtmd.graph.nb(e, 1), i * @as(usize, @intCast(k_hidden)) * llama.impl.llama_c.ggml_element_size(e));
            const ri = llama.impl.llama_c.ggml_view_2d(ctx0, r, 1, mtmd.graph.ne(r, 1), mtmd.graph.nb(r, 1), i * llama.impl.llama_c.ggml_element_size(r));
            const t = llama.impl.llama_c.ggml_mul(ctx0, ei, ri);
            mix = if (mix != null) llama.impl.llama_c.ggml_add(ctx0, mix, t) else t;
        }
        return self.linear(llama.impl.llama_c.ggml_gelu(ctx0, mix), try std.fmt.allocPrint(self.arena, "{s}ffn_out", .{p}));
    }

    /// Ports `pos_conv` (zonos3-spkenc.cpp:145 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn posConv(self: *const Builder, h: mtmd.graph.T, p: []const u8) mtmd.clip.Error!mtmd.graph.T {
        const ctx0 = self.g.ctx0;
        const Tn = mtmd.graph.ne(h, 1);
        var ht = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, h)); // [T, 64]
        ht = llama.impl.llama_c.ggml_pad_ext(ctx0, ht, @divTrunc(k_pos_k, 2), @divTrunc(k_pos_k, 2), 0, 0, 0, 0, 0, 0); // [T + K - 1, 64]
        var acc = llama.impl.llama_c.ggml_ssm_conv(ctx0, llama.impl.llama_c.ggml_reshape_3d(ctx0, ht, mtmd.graph.ne(ht, 0), k_hidden, 1), try self.w("{s}pos.dw.weight", .{p})); // [64, T, 1]
        acc = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_reshape_2d(ctx0, acc, k_hidden, Tn), try self.w("{s}pos.dw.bias", .{p}));
        acc = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul(ctx0, acc, try self.w("{s}pos.bn.scale", .{p})), try self.w("{s}pos.bn.shift", .{p}));
        acc = llama.impl.llama_c.ggml_gelu_erf(ctx0, acc);
        return self.linear(acc, try std.fmt.allocPrint(self.arena, "{s}pos.pw", .{p}));
    }

    /// Ports `build` (zonos3-spkenc.cpp:156 @171527522), a member of `mtmd_graph_zonos3_spkenc`.
    fn build(self: *const Builder) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
        const g = self.g;
        const ctx0 = g.ctx0;
        const a = self.arena;
        const Tn: i64 = g.img.nx();
        const n_mel: i64 = g.img.ny();

        const inp = llama.impl.llama_c.ggml_new_tensor_4d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, Tn, n_mel, 1, 1);
        _ = llama.impl.llama_c.ggml_set_name(inp, "inp_raw");
        llama.impl.llama_c.ggml_set_input(inp);

        var x = try self.bn(try self.conv(inp, "fe.head.conv", 1, 1, true, 1), "fe.head.bn"); // [T, F, C]
        var xf = self.flatten(x);
        var feats: std.ArrayList(mtmd.graph.T) = .empty;
        for (mect_b2, 0..) |stage, s| {
            for (stage, 0..) |b, k| {
                const p = try std.fmt.allocPrint(a, "fe.b{d}.{d}.", .{ s + 1, k });
                var y = x;
                var r: c_int = 0;
                while (r < b.cnn) : (r += 1) {
                    y = try self.resBlock(y, try std.fmt.allocPrint(a, "{s}cnn.{d}.", .{ p, r }), if (r == 0) b.s_f else 1, if (r == 0) b.s_t else 1);
                }
                if (try self.has("{s}reduce.weight", .{p})) {
                    y = try self.bn(try self.conv(y, try std.fmt.allocPrint(a, "{s}reduce", .{p}), 1, 1, true, 0), try std.fmt.allocPrint(a, "{s}reduce.bn", .{p}));
                }
                const F2 = mtmd.graph.ne(y, 1);
                const C2 = mtmd.graph.ne(y, 2);
                const x2 = self.flatten(y); // [2560, T']
                var h = try self.layerNorm(try self.linear(x2, try std.fmt.allocPrint(a, "{s}rproj", .{p})), try std.fmt.allocPrint(a, "{s}rproj.ln", .{p}));
                h = llama.impl.llama_c.ggml_add(ctx0, h, try self.posConv(h, p));
                h = try self.layerNorm(llama.impl.llama_c.ggml_add(ctx0, h, try self.attention(h, p)), try std.fmt.allocPrint(a, "{s}ln1", .{p}));
                h = try self.layerNorm(llama.impl.llama_c.ggml_add(ctx0, h, try self.moeFfn(h, p)), try std.fmt.allocPrint(a, "{s}ln2", .{p}));
                var e = llama.impl.llama_c.ggml_add(ctx0, try self.linear(h, try std.fmt.allocPrint(a, "{s}eproj", .{p})), x2);
                if (b.s_t > 1) {
                    // nearest upsampling back to the input frames
                    const Tp = mtmd.graph.ne(e, 1);
                    e = llama.impl.llama_c.ggml_repeat_4d(ctx0, llama.impl.llama_c.ggml_reshape_3d(ctx0, e, k_feat, 1, Tp), k_feat, b.s_t, Tp, 1);
                    e = llama.impl.llama_c.ggml_view_2d(ctx0, llama.impl.llama_c.ggml_reshape_2d(ctx0, e, k_feat, @as(i64, b.s_t) * Tp), k_feat, Tn, mtmd.graph.nb(e, 1), 0);
                }
                xf = llama.impl.llama_c.ggml_add(ctx0, e, xf);
                x = self.unflatten(xf, F2, C2);
            }
            try feats.append(a, xf);
        }

        const dense = try self.w("fe.dense_w", .{}); // [2560, n_stage]
        var fused: mtmd.graph.T = null;
        for (feats.items, 0..) |f, s| {
            const t = llama.impl.llama_c.ggml_mul(ctx0, f, llama.impl.llama_c.ggml_view_2d(ctx0, dense, k_feat, 1, mtmd.graph.nb(dense, 1), s * mtmd.graph.nb(dense, 1)));
            fused = if (fused != null) llama.impl.llama_c.ggml_add(ctx0, fused, t) else t;
        }

        // ASTP: attention-weighted mean and std over time
        const att = try self.linear(llama.impl.llama_c.ggml_tanh(ctx0, try self.linear(fused, "pool.l1")), "pool.l2"); // [2560, T]
        const alpha = llama.impl.llama_c.ggml_soft_max(ctx0, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, att))); // [T, 2560]
        const xt = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, fused)); // [T, 2560]
        const mean = llama.impl.llama_c.ggml_sum_rows(ctx0, llama.impl.llama_c.ggml_mul(ctx0, alpha, xt)); // [1, 2560]
        const sq = llama.impl.llama_c.ggml_sum_rows(ctx0, llama.impl.llama_c.ggml_mul(ctx0, alpha, llama.impl.llama_c.ggml_mul(ctx0, xt, xt)));
        const variance = llama.impl.llama_c.ggml_sub(ctx0, sq, llama.impl.llama_c.ggml_mul(ctx0, mean, mean));
        const stdv = llama.impl.llama_c.ggml_sqrt(ctx0, llama.impl.llama_c.ggml_clamp(ctx0, variance, 1e-7, 3.0e38));
        var pooled = llama.impl.llama_c.ggml_concat(ctx0, llama.impl.llama_c.ggml_reshape_2d(ctx0, mean, k_feat, 1), llama.impl.llama_c.ggml_reshape_2d(ctx0, stdv, k_feat, 1), 0);
        pooled = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul(ctx0, pooled, try self.w("bn.scale", .{})), try self.w("bn.shift", .{}));
        const spk = llama.impl.llama_c.ggml_mul_mat(ctx0, try self.w("linear.weight", .{}), pooled); // [192, 1], not normalized
        g.cb(spk, "spk_embd", -1);

        const out = try self.linear(spk, "proj"); // speaker row of the prompt
        llama.impl.llama_c.ggml_build_forward_expand(g.gf, out);
        return g.gf;
    }
};

/// Ports `build` (zonos3-spkenc.cpp:156 @171527522), a member of
/// `mtmd_graph_zonos3_spkenc`, for `mtmd_get_graph_builder`'s
/// `PROJECTOR_TYPE_ZONOS3_SPKENC` arm (mtmd-graph.cpp:972 @171527522).
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    _ = params;
    var arena_state: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena_state.deinit();
    const b: Builder = .{ .g = g, .arena = arena_state.allocator() };
    return b.build();
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
