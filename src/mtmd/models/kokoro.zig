//! Kokoro: the StyleTTS2 prosody predictor and the iSTFTNet decoder. One
//! utterance runs the three graphs of `Stage`; the LSTMs, the alignment, the
//! harmonic source and the ISTFT run on the host in between.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/kokoro.cpp` at v1.1.0 (`171527522`),
//! `mtmd_graph_kokoro` of `llama.cpp/tools/mtmd/models/models.h`, the
//! `PROJECTOR_TYPE_KOKORO` arm of `mtmd_get_graph_builder`
//! (`llama.cpp/tools/mtmd/mtmd-graph.cpp`) and `mtmd_subcontext::encode_kokoro`
//! (`llama.cpp/tools/mtmd/mtmd-subcontext.cpp`). Each declaration names what
//! it ports and the line it began at.
//!
//! Tensors keep the names of the reference modules (`a.gen.<module>.*`) and
//! are looked up by name in `Model.cbx_tensors`. The graphs keep activations
//! as `[T, C]`, the layout of the conv ops.

const std = @import("std");
const llama = @import("llama");
const stdlib = @import("stdlib");
const mtmd = @import("../module.zig");

const T = mtmd.graph.T;

const n_hidden: c_int = 512; // Ports `KOKORO_N_HIDDEN` (mtmd/models/kokoro.cpp:13 @171527522)
const n_harm: c_int = 9; // Ports `KOKORO_N_HARM` (mtmd/models/kokoro.cpp:14 @171527522): fundamental + 8 overtones
const ups: c_int = 300; // Ports `KOKORO_UPS` (mtmd/models/kokoro.cpp:15 @171527522): samples per F0 step
const n_fft: c_int = 20; // Ports `KOKORO_N_FFT` (mtmd/models/kokoro.cpp:16 @171527522)
const hop_len: c_int = 5; // Ports `KOKORO_HOP` (mtmd/models/kokoro.cpp:17 @171527522)
const sample_rate: f32 = 24000.0; // Ports `KOKORO_SR` (mtmd/models/kokoro.cpp:18 @171527522)

/// `(float) M_PI`.
const pi_f: f32 = 3.14159265358979323846;

/// Ports `stage_type` (mtmd/models/models.h:262 @171527522), a member of
/// `mtmd_graph_kokoro`.
pub const Stage = enum(c_int) {
    text = 0, // tokens -> text encoder CNN
    f0n = 1, // shared LSTM output -> F0 and energy curves
    dec = 2, // aligned features + source STFT -> STFT coefficients
    _,
};

/// `n_style` (mtmd/models/models.h:267 @171527522), a member of
/// `mtmd_graph_kokoro`: a voice row is the decoder style, then the predictor
/// style.
pub const n_style: c_int = 128;

/// Ports `mtmd_graph_kokoro` (mtmd/models/models.h:261 @171527522): the
/// graph of one stage.
const Builder = struct {
    g: *mtmd.graph.Graph,
    stage: Stage,
    n_tok: c_int = 0,
    n_frames: c_int = 0,
    n_har: c_int = 0,

    /// Ports `tensor` (mtmd/models/kokoro.cpp:20 @171527522), a member of `mtmd_graph_kokoro`.
    fn tensor(self: *const Builder, comptime fmt: []const u8, args: anytype) mtmd.clip.Error!T {
        var buf: [256]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch return mtmd.clip.throwStr("kokoro: tensor name too long");
        const t = self.g.model.cbx_tensors.get(name) orelse null;
        if (t == null) {
            var mbuf: [300]u8 = undefined;
            return mtmd.clip.throwStr(std.fmt.bufPrint(&mbuf, "kokoro: missing tensor {s}", .{name}) catch "kokoro: missing tensor");
        }
        return t;
    }

    /// Ports `has_tensor` (mtmd/models/kokoro.cpp:28 @171527522), a member of `mtmd_graph_kokoro`.
    fn hasTensor(self: *const Builder, comptime fmt: []const u8, args: anytype) bool {
        var buf: [256]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch return false;
        return self.g.model.cbx_tensors.contains(name);
    }

    /// Ports `conv` (mtmd/models/kokoro.cpp:33 @171527522), a member of
    /// `mtmd_graph_kokoro`: `x [T, IC] -> [T_out, OC]`, with the bias if the
    /// module has one.
    fn conv(self: *const Builder, name: []const u8, x: T, stride: c_int, pad: c_int, dil: c_int) mtmd.clip.Error!T {
        const ctx0 = self.g.ctx0;
        var y = llama.impl.llama_c.ggml_conv_1d(ctx0, try self.tensor("{s}.weight", .{name}), x, stride, pad, dil);
        if (self.hasTensor("{s}.bias", .{name})) {
            const b = try self.tensor("{s}.bias", .{name});
            y = llama.impl.llama_c.ggml_add(ctx0, y, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
        }
        return y;
    }

    /// Ports `adain` (mtmd/models/kokoro.cpp:43 @171527522), a member of
    /// `mtmd_graph_kokoro`: AdaIN1d, instance norm over time, then scale and
    /// shift from the style.
    fn adain(self: *const Builder, name: []const u8, x: T, style: T) mtmd.clip.Error!T {
        const ctx0 = self.g.ctx0;
        const n_ch = mtmd.graph.ne(x, 1);
        const h = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul_mat(ctx0, try self.tensor("{s}.fc.weight", .{name}), style), try self.tensor("{s}.fc.bias", .{name}));
        const gamma = llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_view_1d(ctx0, h, n_ch, 0), 1, n_ch);
        const beta = llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_view_1d(ctx0, h, n_ch, @as(usize, @intCast(n_ch)) * llama.impl.llama_c.ggml_element_size(h)), 1, n_ch);
        const xn = llama.impl.llama_c.ggml_norm(ctx0, x, 1e-5);
        return llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_add(ctx0, xn, llama.impl.llama_c.ggml_mul(ctx0, xn, gamma)), beta);
    }

    /// Ports `snake` (mtmd/models/kokoro.cpp:53 @171527522), a member of
    /// `mtmd_graph_kokoro`: `x + sin^2(alpha x) / alpha`, alpha per channel.
    fn snake(self: *const Builder, name: []const u8, x: T) mtmd.clip.Error!T {
        const ctx0 = self.g.ctx0;
        var alpha = try self.tensor("{s}", .{name});
        alpha = llama.impl.llama_c.ggml_reshape_2d(ctx0, alpha, 1, mtmd.graph.ne(alpha, 0));
        var sx = llama.impl.llama_c.ggml_sin(ctx0, llama.impl.llama_c.ggml_mul(ctx0, x, alpha));
        sx = llama.impl.llama_c.ggml_div(ctx0, llama.impl.llama_c.ggml_mul(ctx0, sx, sx), alpha);
        return llama.impl.llama_c.ggml_add(ctx0, x, sx);
    }

    /// Ports `interleave` (mtmd/models/kokoro.cpp:62 @171527522), a member of
    /// `mtmd_graph_kokoro`: `a [T, C]` and `b [T, C]` -> `[2T, C]` with `a`
    /// on the even steps.
    fn interleave(self: *const Builder, a: T, b: T) T {
        const ctx0 = self.g.ctx0;
        const n_t = mtmd.graph.ne(a, 0);
        const n_ch = mtmd.graph.ne(a, 1);
        const ab = llama.impl.llama_c.ggml_concat(ctx0, llama.impl.llama_c.ggml_reshape_3d(ctx0, llama.impl.llama_c.ggml_cont(ctx0, a), 1, n_t, n_ch), llama.impl.llama_c.ggml_reshape_3d(ctx0, llama.impl.llama_c.ggml_cont(ctx0, b), 1, n_t, n_ch), 0);
        return llama.impl.llama_c.ggml_reshape_2d(ctx0, llama.impl.llama_c.ggml_cont(ctx0, ab), 2 * n_t, n_ch);
    }

    /// Ports `adain_resblk` (mtmd/models/kokoro.cpp:70 @171527522), a member of
    /// `mtmd_graph_kokoro`: AdainResBlk1d, `upsample` doubles the length.
    fn adainResblk(self: *const Builder, name: []const u8, x: T, style: T, upsample: bool) mtmd.clip.Error!T {
        const ctx0 = self.g.ctx0;
        const n_t = mtmd.graph.ne(x, 0);
        const n_ch = mtmd.graph.ne(x, 1);
        var nb: [256]u8 = undefined;

        var r = try self.adain(try cat(&nb, name, ".norm1"), x, style);
        r = llama.impl.llama_c.ggml_leaky_relu(ctx0, r, 0.2, false);
        if (upsample) {
            // depthwise ConvTranspose1d(kernel 3, stride 2, padding 1, output_padding 1), weight stored as [C, 3]:
            // y[2i] = w1 x[i], y[2i+1] = w2 x[i] + w0 x[i+1]
            const w = try self.tensor("{s}.pool.weight", .{name});
            const b = try self.tensor("{s}.pool.bias", .{name});
            const tap = struct {
                fn f(c: ?*llama.impl.llama_c.ggml_context, wt: T, nc: i64, k: usize) T {
                    return llama.impl.llama_c.ggml_reshape_2d(c, llama.impl.llama_c.ggml_view_1d(c, wt, nc, k * @as(usize, @intCast(nc)) * llama.impl.llama_c.ggml_element_size(wt)), 1, nc);
                }
            }.f;
            var next = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, r, n_t - 1, n_ch, mtmd.graph.nb(r, 1), llama.impl.llama_c.ggml_element_size(r)));
            next = llama.impl.llama_c.ggml_pad(ctx0, next, 1, 0, 0, 0);
            const even = llama.impl.llama_c.ggml_mul(ctx0, r, tap(ctx0, w, n_ch, 1));
            const odd = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul(ctx0, r, tap(ctx0, w, n_ch, 2)), llama.impl.llama_c.ggml_mul(ctx0, next, tap(ctx0, w, n_ch, 0)));
            r = llama.impl.llama_c.ggml_add(ctx0, self.interleave(even, odd), llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, n_ch));
        }
        r = try self.conv(try cat(&nb, name, ".conv1"), r, 1, 1, 1);
        r = try self.adain(try cat(&nb, name, ".norm2"), r, style);
        r = llama.impl.llama_c.ggml_leaky_relu(ctx0, r, 0.2, false);
        r = try self.conv(try cat(&nb, name, ".conv2"), r, 1, 1, 1);

        var sc = if (upsample) self.interleave(x, x) else x;
        if (self.hasTensor("{s}.conv1x1.weight", .{name})) {
            sc = try self.conv(try cat(&nb, name, ".conv1x1"), sc, 1, 0, 1);
        }
        return llama.impl.llama_c.ggml_scale(ctx0, llama.impl.llama_c.ggml_add(ctx0, r, sc), @as(f32, @floatCast(std.math.sqrt1_2)));
    }

    /// Ports `gen_resblock` (mtmd/models/kokoro.cpp:102 @171527522), a member of
    /// `mtmd_graph_kokoro`: AdaINResBlock1 of the generator, three units with
    /// dilations 1/3/5 on convs1.
    fn genResblock(self: *const Builder, name: []const u8, x_in: T, style: T) mtmd.clip.Error!T {
        const ctx0 = self.g.ctx0;
        const dil = [3]c_int{ 1, 3, 5 };
        var x = x_in;
        var nb: [256]u8 = undefined;
        for (0..3) |j| {
            const k: c_int = @intCast(mtmd.graph.ne(try self.tensor("{s}.convs1.{d}.weight", .{ name, j }), 0));
            var xt = try self.adain(try catN(&nb, name, ".adain1.", j), x, style);
            xt = try self.snake(try catN(&nb, name, ".alpha1.", j), xt);
            xt = try self.conv(try catN(&nb, name, ".convs1.", j), xt, 1, @divTrunc(k * dil[j] - dil[j], 2), dil[j]);
            xt = try self.adain(try catN(&nb, name, ".adain2.", j), xt, style);
            xt = try self.snake(try catN(&nb, name, ".alpha2.", j), xt);
            xt = try self.conv(try catN(&nb, name, ".convs2.", j), xt, 1, @divTrunc(k - 1, 2), 1);
            x = llama.impl.llama_c.ggml_add(ctx0, xt, x);
        }
        return x;
    }

    /// Ports `input` (mtmd/models/kokoro.cpp:118 @171527522), a member of `mtmd_graph_kokoro`.
    fn input(self: *const Builder, name: [*:0]const u8, typ: llama.impl.llama_c.ggml_type, ne0: i64, ne1: i64) T {
        const t = llama.impl.llama_c.ggml_new_tensor_2d(self.g.ctx0, typ, ne0, ne1);
        _ = llama.impl.llama_c.ggml_set_name(t, name);
        llama.impl.llama_c.ggml_set_input(t);
        return t;
    }

    /// Ports `output` (mtmd/models/kokoro.cpp:125 @171527522), a member of `mtmd_graph_kokoro`.
    fn output(self: *const Builder, name: [*:0]const u8, t: T) ?*llama.impl.llama_c.ggml_cgraph {
        _ = llama.impl.llama_c.ggml_set_name(t, name);
        llama.impl.llama_c.ggml_set_output(t);
        llama.impl.llama_c.ggml_build_forward_expand(self.g.gf, t);
        return self.g.gf;
    }

    /// Ports `build_text` (mtmd/models/kokoro.cpp:133 @171527522), a member of
    /// `mtmd_graph_kokoro`: tokens -> text encoder CNN output `[C, n_tok]`.
    fn buildText(self: *const Builder) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
        const ctx0 = self.g.ctx0;
        var tokens = self.input("inp_tokens", llama.impl.llama_c.GGML_TYPE_I32, self.n_tok, 1);
        tokens = llama.impl.llama_c.ggml_reshape_1d(ctx0, tokens, self.n_tok);

        var x = llama.impl.llama_c.ggml_get_rows(ctx0, try self.tensor("a.gen.text.embedding.weight", .{}), tokens); // [C, T]
        var i: usize = 0;
        while (self.hasTensor("a.gen.text.cnn.{d}.0.weight", .{i})) : (i += 1) {
            var qb: [128]u8 = undefined;
            const q = std.fmt.bufPrint(&qb, "a.gen.text.cnn.{d}", .{i}) catch unreachable;
            var nb: [256]u8 = undefined;
            const k: c_int = @intCast(mtmd.graph.ne(try self.tensor("{s}.0.weight", .{q}), 0));
            x = try self.conv(try cat(&nb, q, ".0"), llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x)), 1, @divTrunc(k - 1, 2), 1);
            // LayerNorm over the channels
            x = llama.impl.llama_c.ggml_norm(ctx0, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x)), 1e-5);
            x = llama.impl.llama_c.ggml_add(ctx0, llama.impl.llama_c.ggml_mul(ctx0, x, try self.tensor("{s}.1.gamma", .{q})), try self.tensor("{s}.1.beta", .{q}));
            x = llama.impl.llama_c.ggml_leaky_relu(ctx0, x, 0.2, false);
        }
        return self.output("out_text", x);
    }

    /// Ports `build_f0n` (mtmd/models/kokoro.cpp:152 @171527522), a member of
    /// `mtmd_graph_kokoro`: shared LSTM output `[C, n_frames]` -> F0 and
    /// energy curves, 2 steps per frame.
    fn buildF0n(self: *const Builder) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
        const ctx0 = self.g.ctx0;
        const inp = self.input("inp_x", llama.impl.llama_c.GGML_TYPE_F32, n_hidden, self.n_frames);
        var style = self.input("inp_style", llama.impl.llama_c.GGML_TYPE_F32, n_style, 1);
        style = llama.impl.llama_c.ggml_reshape_1d(ctx0, style, n_style);
        const x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, inp));

        for ([_][]const u8{ "F0", "N" }) |curve| {
            var cur = x;
            for (0..3) |i| {
                var qb: [128]u8 = undefined;
                const q = std.fmt.bufPrint(&qb, "a.gen.pred.{s}.{d}", .{ curve, i }) catch unreachable;
                cur = try self.adainResblk(q, cur, style, self.hasTensor("{s}.pool.weight", .{q}));
            }
            var pb: [128]u8 = undefined;
            cur = try self.conv(std.fmt.bufPrint(&pb, "a.gen.pred.{s}_proj", .{curve}) catch unreachable, cur, 1, 0, 1);
            _ = llama.impl.llama_c.ggml_set_name(cur, if (curve[0] == 'F') "out_f0" else "out_n");
            llama.impl.llama_c.ggml_set_output(cur);
            llama.impl.llama_c.ggml_build_forward_expand(self.g.gf, cur);
        }
        return self.g.gf;
    }

    /// Ports `build_dec` (mtmd/models/kokoro.cpp:174 @171527522), a member of
    /// `mtmd_graph_kokoro`: aligned text features, F0, energy and the source
    /// STFT -> conv_post output `[n_fft + 2, n_har]`.
    fn buildDec(self: *const Builder) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
        const ctx0 = self.g.ctx0;
        const p = "a.gen.dec.";
        var asr = self.input("inp_asr", llama.impl.llama_c.GGML_TYPE_F32, n_hidden, self.n_frames);
        var f0 = self.input("inp_f0", llama.impl.llama_c.GGML_TYPE_F32, 2 * @as(i64, self.n_frames), 1);
        var en = self.input("inp_n", llama.impl.llama_c.GGML_TYPE_F32, 2 * @as(i64, self.n_frames), 1);
        var har = self.input("inp_har", llama.impl.llama_c.GGML_TYPE_F32, n_fft + 2, self.n_har);
        var style = self.input("inp_style", llama.impl.llama_c.GGML_TYPE_F32, n_style, 1);
        style = llama.impl.llama_c.ggml_reshape_1d(ctx0, style, n_style);
        asr = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, asr));
        har = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, har));

        f0 = try self.conv(p ++ "F0_conv", f0, 2, 1, 1);
        en = try self.conv(p ++ "N_conv", en, 2, 1, 1);

        var x = llama.impl.llama_c.ggml_concat(ctx0, llama.impl.llama_c.ggml_concat(ctx0, asr, f0, 1), en, 1);
        x = try self.adainResblk(p ++ "encode", x, style, false);

        const asr_res = try self.conv(p ++ "asr_res.0", asr, 1, 0, 1);
        var i: usize = 0;
        while (self.hasTensor(p ++ "decode.{d}.conv1.weight", .{i})) : (i += 1) {
            var qb: [128]u8 = undefined;
            const q = std.fmt.bufPrint(&qb, p ++ "decode.{d}", .{i}) catch unreachable;
            x = llama.impl.llama_c.ggml_concat(ctx0, llama.impl.llama_c.ggml_concat(ctx0, llama.impl.llama_c.ggml_concat(ctx0, x, asr_res, 1), f0, 1), en, 1);
            x = try self.adainResblk(q, x, style, self.hasTensor("{s}.pool.weight", .{q}));
        }

        const g = p ++ "generator.";
        var n_ups: usize = 0;
        while (self.hasTensor(g ++ "ups.{d}.weight", .{n_ups})) n_ups += 1;
        for (0..n_ups) |iu| {
            const up_w = try self.tensor(g ++ "ups.{d}.weight", .{iu});
            const up_b = try self.tensor(g ++ "ups.{d}.bias", .{iu});
            // the transposed conv has kernel 2 * stride and torch padding stride / 2
            const stride: c_int = @intCast(@divTrunc(mtmd.graph.ne(up_w, 0), 2));
            const trim: c_int = @divTrunc(stride, 2);

            x = llama.impl.llama_c.ggml_leaky_relu(ctx0, x, 0.1, false);

            // the source STFT is brought to the rate of this stage
            const src_w = try self.tensor(g ++ "noise_convs.{d}.weight", .{iu});
            const src_k: c_int = @intCast(mtmd.graph.ne(src_w, 0));
            const src_s: c_int = if (src_k > 1) @divTrunc(src_k, 2) else 1;
            var sb: [128]u8 = undefined;
            var src = try self.conv(std.fmt.bufPrint(&sb, g ++ "noise_convs.{d}", .{iu}) catch unreachable, har, src_s, if (src_k > 1) @divTrunc(src_s + 1, 2) else 0, 1);
            src = try self.genResblock(std.fmt.bufPrint(&sb, g ++ "noise_res.{d}", .{iu}) catch unreachable, src, style);

            x = llama.impl.llama_c.ggml_conv_transpose_1d(ctx0, up_w, x, stride, 0, 1);
            x = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_view_2d(ctx0, x, mtmd.graph.ne(x, 0) - 2 * trim, mtmd.graph.ne(x, 1), mtmd.graph.nb(x, 1), @as(usize, @intCast(trim)) * llama.impl.llama_c.ggml_element_size(x)));
            x = llama.impl.llama_c.ggml_add(ctx0, x, llama.impl.llama_c.ggml_reshape_2d(ctx0, up_b, 1, mtmd.graph.ne(up_b, 0)));
            if (iu == n_ups - 1) {
                x = llama.impl.llama_c.ggml_pad_reflect_1d(ctx0, x, 1, 0);
            }
            x = llama.impl.llama_c.ggml_add(ctx0, x, src);

            var acc: T = null;
            for (0..3) |j| {
                const r = try self.genResblock(std.fmt.bufPrint(&sb, g ++ "resblocks.{d}", .{iu * 3 + j}) catch unreachable, x, style);
                acc = if (acc != null) llama.impl.llama_c.ggml_add(ctx0, acc, r) else r;
            }
            x = llama.impl.llama_c.ggml_scale(ctx0, acc, 1.0 / 3.0);
        }
        x = llama.impl.llama_c.ggml_leaky_relu(ctx0, x, 0.01, false);
        x = try self.conv(g ++ "conv_post", x, 1, 3, 1);
        return self.output("out_spec", llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, x)));
    }

    /// Ports `build` (mtmd/models/kokoro.cpp:240 @171527522), a member of `mtmd_graph_kokoro`.
    fn build(self: *const Builder) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
        return switch (self.stage) {
            .text => self.buildText(),
            .f0n => self.buildF0n(),
            .dec => self.buildDec(),
            _ => llama.impl.llama_c.ggml_abort("kokoro.cpp", 246, "invalid kokoro stage"),
        };
    }
};

/// `a + b` into `buf`, as `std::string` concatenation builds the module names.
fn cat(buf: []u8, a: []const u8, b: []const u8) mtmd.clip.Error![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ a, b }) catch mtmd.clip.throwStr("kokoro: tensor name too long");
}

/// `a + b + std::to_string(j)` into `buf`.
fn catN(buf: []u8, a: []const u8, b: []const u8, j: usize) mtmd.clip.Error![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}{d}", .{ a, b, j }) catch mtmd.clip.throwStr("kokoro: tensor name too long");
}

/// The mtmd_get_graph_builder arm `PROJECTOR_TYPE_KOKORO`
/// (mtmd-graph.cpp:1144 @171527522) and the builder's build(): without a
/// stage (warmup), a short decoder graph, 2 frames, 600 samples each, one
/// STFT row per 5 samples.
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const io: ?*const mtmd.clip.KokoroIo = if (params) |p| p.kokoro else null;
    const b: Builder = if (io) |x|
        .{ .g = g, .stage = @fromBackingInt(@intCast(x.stage)), .n_tok = x.n_tok, .n_frames = x.n_frames, .n_har = x.n_har }
    else
        .{ .g = g, .stage = .dec, .n_tok = 0, .n_frames = 2, .n_har = 241 };
    return b.build();
}

// -----------------------------------------------------------------------------
// host side

/// Ports `kokoro_read` (mtmd/models/kokoro.cpp:253 @171527522). The caller frees the slice.
fn read(model: *const mtmd.model.Model, name: []const u8, n_expect: usize) mtmd.clip.Error![]f32 {
    const v = try std.heap.c_allocator.alloc(f32, n_expect);
    @memset(v, 0);
    if (mtmd.clip.cbxReadTensor(model, name, v.ptr, v.len) != n_expect) {
        std.heap.c_allocator.free(v);
        var mbuf: [300]u8 = undefined;
        return mtmd.clip.throwStr(std.fmt.bufPrint(&mbuf, "kokoro: unexpected tensor {s}", .{name}) catch "kokoro: unexpected tensor");
    }
    return v;
}

/// Ports `kokoro_sigmoid` (mtmd/models/kokoro.cpp:261 @171527522).
inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + stdlib.libm.expf(-x));
}

/// Ports `kokoro_matvec` (mtmd/models/kokoro.cpp:266 @171527522): `y = W x`, `W`
/// row-major `[n_out, n_in]`, eight partial sums then the tail.
///
/// The eight partial sums are fused, as the reference's `fmla.4s` pair is.
/// The tail `sum += row[i] * x[i]` is a strict reduction the reference
/// compiler vectorizes in order: a whole group of four products rounded
/// (`fmul.4s`) and added one at a time, the `rem % 4` past it scalar and
/// fused (`fmadd`). Read off the reference `kokoro.o`'s disassembly.
fn matvec(w: []const f32, x: []const f32, n_out: usize, n_in: usize, y: []f32) void {
    for (0..n_out) |o| {
        const row = w[o * n_in ..];
        var acc: [8]f32 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= n_in) : (i += 8) {
            for (0..8) |k| acc[k] = @mulAdd(f32, row[i + k], x[i + k], acc[k]);
        }
        var sum: f32 = 0.0;
        const rem = n_in - i;
        const split = i + (rem - rem % 4);
        while (i < split) : (i += 1) sum += row[i] * x[i];
        while (i < n_in) : (i += 1) sum = @mulAdd(f32, row[i], x[i], sum);
        for (0..8) |k| sum += acc[k];
        y[o] = sum;
    }
}

/// Ports `kokoro_lstm` (mtmd/models/kokoro.cpp:288 @171527522): a bidirectional
/// single-layer LSTM (torch layout, gates i f g o), `x [n_t, n_in]` ->
/// `y [n_t, 2 * n_h]`.
fn lstm(model: *const mtmd.model.Model, name: []const u8, x: []const f32, n_t: usize, n_in: usize, y: *std.ArrayList(f32)) mtmd.clip.Error!void {
    const n_h: usize = @intCast(@divTrunc(n_hidden, 2));
    y.clearRetainingCapacity();
    try y.appendNTimes(std.heap.c_allocator, 0.0, n_t * 2 * n_h);
    const gi = try std.heap.c_allocator.alloc(f32, 4 * n_h);
    defer std.heap.c_allocator.free(gi);
    const gh = try std.heap.c_allocator.alloc(f32, 4 * n_h);
    defer std.heap.c_allocator.free(gh);
    const h = try std.heap.c_allocator.alloc(f32, n_h);
    defer std.heap.c_allocator.free(h);
    const c = try std.heap.c_allocator.alloc(f32, n_h);
    defer std.heap.c_allocator.free(c);
    var nb: [256]u8 = undefined;
    for (0..2) |dir| {
        const sfx: []const u8 = if (dir == 0) "" else "_reverse";
        const w_ih = try read(model, std.fmt.bufPrint(&nb, "{s}.weight_ih_l0{s}", .{ name, sfx }) catch unreachable, 4 * n_h * n_in);
        defer std.heap.c_allocator.free(w_ih);
        const w_hh = try read(model, std.fmt.bufPrint(&nb, "{s}.weight_hh_l0{s}", .{ name, sfx }) catch unreachable, 4 * n_h * n_h);
        defer std.heap.c_allocator.free(w_hh);
        const bias = try read(model, std.fmt.bufPrint(&nb, "{s}.bias_l0{s}", .{ name, sfx }) catch unreachable, 4 * n_h);
        defer std.heap.c_allocator.free(bias);
        @memset(h, 0.0);
        @memset(c, 0.0);
        for (0..n_t) |s| {
            const t = if (dir == 0) s else n_t - 1 - s;
            matvec(w_ih, x[t * n_in ..], 4 * n_h, n_in, gi);
            matvec(w_hh, h, 4 * n_h, n_h, gh);
            const out = y.items[t * 2 * n_h + dir * n_h ..];
            for (0..n_h) |j| {
                const ig = sigmoid(gi[j] + gh[j] + bias[j]);
                const fg = sigmoid(gi[n_h + j] + gh[n_h + j] + bias[n_h + j]);
                const gg = stdlib.libm.tanhf(gi[2 * n_h + j] + gh[2 * n_h + j] + bias[2 * n_h + j]);
                const og = sigmoid(gi[3 * n_h + j] + gh[3 * n_h + j] + bias[3 * n_h + j]);
                c[j] = @mulAdd(f32, fg, c[j], ig * gg);
                h[j] = og * stdlib.libm.tanhf(c[j]);
                out[j] = h[j];
            }
        }
    }
}

/// Ports `kokoro_align` (mtmd/models/kokoro.cpp:319 @171527522): rows of `x` repeated by
/// their duration, `[n_tok, n_ch]` -> `[n_frames, n_ch]`. The caller owns the
/// list.
fn alignRows(x: []const f32, dur: []const i32, n_ch: usize) mtmd.clip.Error!std.ArrayList(f32) {
    var y: std.ArrayList(f32) = .empty;
    errdefer y.deinit(std.heap.c_allocator);
    for (dur, 0..) |d, t| {
        var r: i32 = 0;
        while (r < d) : (r += 1) try y.appendSlice(std.heap.c_allocator, x[t * n_ch .. (t + 1) * n_ch]);
    }
    return y;
}

/// Ports `prosody` (mtmd/models/kokoro.cpp:329 @171527522), a member of
/// `mtmd_graph_kokoro`: `bert [n_tok, n_embd]`, `text_cnn [n_tok, 512]`,
/// `style` the predictor style; fills `shared` and `asr` as `[n_frames,
/// 512]`.
///
/// Parameters: `model` the gen-audio mmproj; the arrays borrowed; `speed`
/// divides the durations; `shared` and `asr` replaced.
/// Return: `n_frames`.
pub fn prosody(model: *const mtmd.model.Model, bert: []const f32, n_embd_in: c_int, text_cnn: []const f32, n_tok_in: c_int, style: []const f32, speed: f32, shared: *std.ArrayList(f32), asr: *std.ArrayList(f32)) mtmd.clip.Error!c_int {
    const n_h: usize = @intCast(n_hidden);
    const ns: usize = @intCast(n_style);
    const n_cat = n_h + ns;
    const n_embd: usize = @intCast(n_embd_in);
    const n_tok: usize = @intCast(n_tok_in);
    var nb: [256]u8 = undefined;

    // bert_encoder, then each row is followed by the style
    const enc_w = try read(model, "a.gen.bert_enc.weight", n_h * n_embd);
    defer std.heap.c_allocator.free(enc_w);
    const enc_b = try read(model, "a.gen.bert_enc.bias", n_h);
    defer std.heap.c_allocator.free(enc_b);
    const x = try std.heap.c_allocator.alloc(f32, n_tok * n_cat);
    defer std.heap.c_allocator.free(x);
    @memset(x, 0.0);
    for (0..n_tok) |t| {
        const row = x[t * n_cat ..];
        matvec(enc_w, bert[t * n_embd ..], n_h, n_embd, row);
        for (0..n_h) |j| row[j] += enc_b[j];
        @memcpy(row[n_h..n_cat], style[0..ns]);
    }

    // DurationEncoder: LSTM, AdaLayerNorm, style again
    var y: std.ArrayList(f32) = .empty;
    defer y.deinit(std.heap.c_allocator);
    const gamma_beta = try std.heap.c_allocator.alloc(f32, 2 * n_h);
    defer std.heap.c_allocator.free(gamma_beta);
    @memset(gamma_beta, 0.0);
    var il: usize = 0;
    while (model.cbx_tensors.contains(std.fmt.bufPrint(&nb, "a.gen.pred.text_encoder.lstms.{d}.weight_ih_l0", .{2 * il}) catch unreachable)) : (il += 1) {
        var lb: [128]u8 = undefined;
        try lstm(model, std.fmt.bufPrint(&lb, "a.gen.pred.text_encoder.lstms.{d}", .{2 * il}) catch unreachable, x, n_tok, n_cat, &y);
        var normb: [128]u8 = undefined;
        const norm = std.fmt.bufPrint(&normb, "a.gen.pred.text_encoder.lstms.{d}.fc", .{2 * il + 1}) catch unreachable;
        const fc_w = try read(model, try cat(&nb, norm, ".weight"), 2 * n_h * ns);
        defer std.heap.c_allocator.free(fc_w);
        const fc_b = try read(model, try cat(&nb, norm, ".bias"), 2 * n_h);
        defer std.heap.c_allocator.free(fc_b);
        matvec(fc_w, style, 2 * n_h, ns, gamma_beta);
        for (0..n_tok) |t| {
            const src = y.items[t * n_h ..];
            const dst = x[t * n_cat ..];
            var mean: f64 = 0.0;
            var variance: f64 = 0.0;
            for (0..n_h) |j| mean += src[j];
            mean /= @floatFromInt(n_h);
            // a strict reduction over a constant 512: the reference vectorizes it in order,
            // every product rounded (`fmul.2d`), no scalar tail (read off its `kokoro.o`)
            for (0..n_h) |j| {
                const d = @as(f64, src[j]) - mean;
                variance += d * d;
            }
            const scale = 1.0 / @sqrt(variance / @as(f64, @floatFromInt(n_h)) + 1e-5);
            for (0..n_h) |j| {
                const v: f32 = @floatCast((@as(f64, src[j]) - mean) * scale);
                dst[j] = @mulAdd(f32, 1.0 + gamma_beta[j] + fc_b[j], v, gamma_beta[n_h + j]) + fc_b[n_h + j];
            }
        }
    }

    // durations: frames per token
    try lstm(model, "a.gen.pred.lstm", x, n_tok, n_cat, &y);
    const proj = (model.cbx_tensors.get("a.gen.pred.duration_proj.linear_layer.weight") orelse return mtmd.clip.throwStr("map::at:  key not found")).?;
    const n_bins: usize = @intCast(proj.ne[1]);
    const proj_w = try read(model, "a.gen.pred.duration_proj.linear_layer.weight", n_bins * n_h);
    defer std.heap.c_allocator.free(proj_w);
    const proj_b = try read(model, "a.gen.pred.duration_proj.linear_layer.bias", n_bins);
    defer std.heap.c_allocator.free(proj_b);
    const dur = try std.heap.c_allocator.alloc(i32, n_tok);
    defer std.heap.c_allocator.free(dur);
    const logits = try std.heap.c_allocator.alloc(f32, n_bins);
    defer std.heap.c_allocator.free(logits);
    var n_frames: c_int = 0;
    for (0..n_tok) |t| {
        matvec(proj_w, y.items[t * n_h ..], n_bins, n_h, logits);
        var sum: f32 = 0.0;
        for (0..n_bins) |j| sum += sigmoid(logits[j] + proj_b[j]);
        // round half to even, like torch.round
        dur[t] = @max(1, @as(i32, @intFromFloat(stdlib.libm.nearbyintf(sum / speed))));
        n_frames += dur[t];
    }

    {
        var aligned = try alignRows(x, dur, n_cat);
        defer aligned.deinit(std.heap.c_allocator);
        try lstm(model, "a.gen.pred.shared", aligned.items, @intCast(n_frames), n_cat, shared);
    }

    // text encoder: its LSTM runs on the CNN output
    try lstm(model, "a.gen.text.lstm", text_cnn[0 .. n_tok * n_h], n_tok, n_h, &y);
    const a = try alignRows(y.items, dur, n_h);
    asr.deinit(std.heap.c_allocator);
    asr.* = a;
    return n_frames;
}

/// Ports `har_source` (mtmd/models/kokoro.cpp:404 @171527522), a member of
/// `mtmd_graph_kokoro`: the hn-nsf source of `f0 [2 * n_frames]`, then its
/// STFT as `[n_har, 22]` rows of magnitudes and phases.
///
/// Parameters: `model` the mmproj; `f0` borrowed; `rng` the gen state's
/// engine; `har` replaced.
/// Return: `n_har`.
pub fn harSource(model: *const mtmd.model.Model, f0: []const f32, rng: *stdlib.libcxx.Mt19937, har: *std.ArrayList(f32)) mtmd.clip.Error!c_int {
    const n_f0: c_int = @intCast(f0.len);
    const n_wav: i64 = @as(i64, n_f0) * ups;
    const nh: usize = @intCast(n_harm);
    const lin_w = try read(model, "a.gen.dec.generator.m_source.l_linear.weight", nh);
    defer std.heap.c_allocator.free(lin_w);
    const lin_b = try read(model, "a.gen.dec.generator.m_source.l_linear.bias", 1);
    defer std.heap.c_allocator.free(lin_b);

    // SineGen: the phase adds up at the F0 rate, then it is interpolated to the sample rate
    // the reference also adds a random start phase, but its own downsampling drops it
    const phase = try std.heap.c_allocator.alloc(f32, f0.len * nh);
    defer std.heap.c_allocator.free(phase);
    for (0..nh) |h| {
        var cum: f32 = 0.0;
        for (0..f0.len) |i| {
            var rad = f0[i] * @as(f32, @floatFromInt(h + 1)) / sample_rate;
            rad -= @floor(rad);
            cum += rad;
            phase[i * nh + h] = cum * 2.0 * pi_f * @as(f32, ups);
        }
    }
    var gauss: stdlib.libcxx.NormalF32 = .{ .mean = 0.0, .stddev = 1.0 };
    const src = try std.heap.c_allocator.alloc(f32, @intCast(n_wav));
    defer std.heap.c_allocator.free(src);
    var t: i64 = 0;
    while (t < n_wav) : (t += 1) {
        const pos = @max(@as(f32, 0.0), (@as(f32, @floatFromInt(t)) + 0.5) / @as(f32, ups) - 0.5);
        const j0: c_int = @min(@as(c_int, @intFromFloat(pos)), n_f0 - 1);
        const j1: c_int = @min(j0 + 1, n_f0 - 1);
        const frac = pos - @as(f32, @floatFromInt(j0));
        const uv: f32 = if (f0[@intCast(@divTrunc(t, ups))] > 10.0) 1.0 else 0.0; // voiced threshold
        const namp = @mulAdd(f32, uv, 0.003, (1.0 - uv) * 0.1 / 3.0);
        var merged = lin_b[0];
        const p0 = phase[@as(usize, @intCast(j0)) * nh ..];
        const p1 = phase[@as(usize, @intCast(j1)) * nh ..];
        for (0..nh) |h| {
            const ph = @mulAdd(f32, 1.0 - frac, p0[h], frac * p1[h]);
            const s = 0.1 * stdlib.libm.sinf(ph);
            const g = gauss.next(rng);
            merged = @mulAdd(f32, lin_w[h], @mulAdd(f32, s, uv, namp * g), merged);
        }
        src[@intCast(t)] = stdlib.libm.tanhf(merged);
    }

    // STFT: periodic hann window, centered with reflect padding
    const nf: usize = @intCast(n_fft);
    const n_bins: usize = nf / 2 + 1;
    const n_har: c_int = @intCast(@divTrunc(n_wav, hop_len) + 1);
    var win: [@intCast(n_fft)]f32 = undefined;
    var tab_cos: [@intCast(n_fft)]f32 = undefined;
    var tab_sin: [@intCast(n_fft)]f32 = undefined;
    fillTables(&win, &tab_cos, &tab_sin);
    try har.resize(std.heap.c_allocator, @as(usize, @intCast(n_har)) * 2 * n_bins);
    for (0..@intCast(n_har)) |fr| {
        var frame: [@intCast(n_fft)]f32 = undefined;
        for (0..nf) |i| {
            var idx: i64 = @as(i64, @intCast(fr)) * hop_len - @divTrunc(n_fft, 2) + @as(i64, @intCast(i));
            if (idx < 0) idx = -idx;
            if (idx >= n_wav) idx = 2 * (n_wav - 1) - idx;
            frame[i] = src[@intCast(idx)] * win[i];
        }
        const out = har.items[fr * 2 * n_bins ..];
        for (0..n_bins) |k| {
            var re: f32 = 0.0;
            var im: f32 = 0.0;
            for (0..nf) |i| {
                const a = (k * i) % nf;
                re = @mulAdd(f32, frame[i], tab_cos[a], re);
                im = @mulAdd(f32, -frame[i], tab_sin[a], im);
            }
            out[k] = @sqrt(@mulAdd(f32, re, re, im * im));
            out[n_bins + k] = stdlib.libm.atan2f(im, re);
        }
    }
    return n_har;
}

/// The window and the twiddle tables of `har_source` and `istft`:
/// `0.5f - 0.5f * cosf(a)`, `cosf(a)`, `sinf(a)` on one argument, the pair
/// as clang emits it.
fn fillTables(win: []f32, tab_cos: []f32, tab_sin: []f32) void {
    for (0..@intCast(n_fft)) |i| {
        const a = 2.0 * pi_f * @as(f32, @floatFromInt(i)) / @as(f32, n_fft);
        const sc = stdlib.libm.sinCos(a);
        win[i] = @mulAdd(f32, -0.5, sc.cos, 0.5);
        tab_cos[i] = sc.cos;
        tab_sin[i] = sc.sin;
    }
}

/// Ports `istft` (mtmd/models/kokoro.cpp:477 @171527522), a member of
/// `mtmd_graph_kokoro`: conv_post rows `[n_frames, 22]` -> waveform,
/// magnitude `exp(x)`, phase `sin(x)`, hann overlap-add.
///
/// Parameters: `spec` borrowed; `audio` replaced.
/// Return: an allocation failure, else nothing.
pub fn istft(spec: []const f32, audio: *std.ArrayList(f32)) mtmd.clip.Error!void {
    const nf: usize = @intCast(n_fft);
    const n_bins: usize = nf / 2 + 1;
    const n_frames: c_int = @intCast(spec.len / (2 * n_bins));
    const n_out: i64 = @as(i64, n_frames - 1) * hop_len;
    var win: [@intCast(n_fft)]f32 = undefined;
    var tab_cos: [@intCast(n_fft)]f32 = undefined;
    var tab_sin: [@intCast(n_fft)]f32 = undefined;
    fillTables(&win, &tab_cos, &tab_sin);
    const n_acc: usize = @intCast(n_out + n_fft);
    const acc = try std.heap.c_allocator.alloc(f32, n_acc);
    defer std.heap.c_allocator.free(acc);
    @memset(acc, 0.0);
    const wsum = try std.heap.c_allocator.alloc(f32, n_acc);
    defer std.heap.c_allocator.free(wsum);
    @memset(wsum, 0.0);
    var fr: usize = 0;
    while (fr < @as(usize, @intCast(@max(n_frames, 0)))) : (fr += 1) {
        const row = spec[fr * 2 * n_bins ..];
        var re: [@intCast(@divTrunc(n_fft, 2) + 1)]f32 = undefined;
        var im: [@intCast(@divTrunc(n_fft, 2) + 1)]f32 = undefined;
        for (0..n_bins) |k| {
            const mag = stdlib.libm.expf(row[k]);
            const ph = stdlib.libm.sinf(row[n_bins + k]);
            const sc = stdlib.libm.sinCos(ph);
            re[k] = mag * sc.cos;
            im[k] = mag * sc.sin;
        }
        for (0..nf) |i| {
            var v: f32 = 0.0;
            for (0..n_bins) |k| {
                const a = (k * i) % nf;
                const w: f32 = if (k == 0 or k == nf / 2) 1.0 else 2.0;
                v = @mulAdd(f32, w, @mulAdd(f32, re[k], tab_cos[a], -(im[k] * tab_sin[a])), v);
            }
            const o = fr * @as(usize, @intCast(hop_len)) + i;
            acc[o] = @mulAdd(f32, v / @as(f32, n_fft), win[i], acc[o]);
            wsum[o] = @mulAdd(f32, win[i], win[i], wsum[o]);
        }
    }
    try audio.resize(std.heap.c_allocator, @intCast(@max(n_out, 0)));
    for (audio.items, 0..) |*a, i| {
        const j = i + nf / 2; // drop the centering pad
        a.* = if (wsum[j] > 1e-11) acc[j] / wsum[j] else 0.0;
    }
}

// -----------------------------------------------------------------------------
// mtmd_subcontext

/// Ports `encode_kokoro` (mtmd-subcontext.cpp:528 @171527522), a member of
/// `mtmd_subcontext`: GEN_WAV, codes are the phoneme tokens, feats the voice
/// row followed by the backbone state of each token; the three graphs and
/// the host stages between them.
///
/// Parameters: `ctx` the gen-audio subcontext; `params` as `encode` takes
/// them, `out_audio` receiving the PCM.
/// Return: false on a bad input or a failed stage.
pub fn encode(ctx: *mtmd.clip.Ctx, params: *mtmd.clip.EncodeParams) mtmd.clip.Error!bool {
    const func = "encode_kokoro";
    const model = ctx.model;
    const n_embd = mtmd.clip.nMmprojEmbd(model);
    const ns: usize = @intCast(n_style);
    if (params.gen_process != .gen_wav or params.codes == null or params.feats == null or params.gen_state == null or params.out_audio == null) {
        mtmd.impl.logErr("%s: kokoro takes the phoneme tokens and their backbone states\n", .{func});
        return false;
    }
    const tokens = params.codes.?;
    const feats = params.feats.?.items;
    const n_tok: c_int = @intCast(tokens.items.len);
    if (n_tok < 2 or feats.len != 2 * ns + @as(usize, @intCast(n_tok)) * @as(usize, @intCast(n_embd))) {
        mtmd.impl.logErr("%s: expected a voice row of %d values, then %d values for each of the %d tokens\n", .{ func, 2 * n_style, n_embd, n_tok });
        return false;
    }
    const embedding = (model.cbx_tensors.get("a.gen.text.embedding.weight") orelse return mtmd.clip.throwStr("map::at:  key not found")).?;
    const n_vocab = embedding.ne[1];
    for (tokens.items) |t| {
        if (t < 0 or t >= n_vocab) {
            mtmd.impl.logErr("%s: phoneme token out of range (%d, vocabulary size %lld)\n", .{ func, t, @as(c_longlong, n_vocab) });
            return false;
        }
    }
    var style_dec: std.ArrayList(f32) = .empty;
    defer style_dec.deinit(std.heap.c_allocator);
    try style_dec.appendSlice(std.heap.c_allocator, feats[0..ns]);
    var style_pred: std.ArrayList(f32) = .empty;
    defer style_pred.deinit(std.heap.c_allocator);
    try style_pred.appendSlice(std.heap.c_allocator, feats[ns .. 2 * ns]);
    const bert = feats[2 * ns ..];

    var text_cnn: std.ArrayList(f32) = .empty;
    defer text_cnn.deinit(std.heap.c_allocator);
    {
        const io: mtmd.clip.KokoroIo = .{ .stage = @backingInt(Stage.text), .n_tok = n_tok, .tokens = tokens, .out0 = &text_cnn };
        if (!try run(ctx, params, &io)) return false;
    }

    var shared: std.ArrayList(f32) = .empty;
    defer shared.deinit(std.heap.c_allocator);
    var asr: std.ArrayList(f32) = .empty;
    defer asr.deinit(std.heap.c_allocator);
    const n_frames = try prosody(model, bert, n_embd, text_cnn.items, n_tok, style_pred.items, params.speed, &shared, &asr);

    var f0: std.ArrayList(f32) = .empty;
    defer f0.deinit(std.heap.c_allocator);
    var en: std.ArrayList(f32) = .empty;
    defer en.deinit(std.heap.c_allocator);
    {
        const io: mtmd.clip.KokoroIo = .{ .stage = @backingInt(Stage.f0n), .n_frames = n_frames, .x = &shared, .style = &style_pred, .out0 = &f0, .out1 = &en };
        if (!try run(ctx, params, &io)) return false;
    }

    var har: std.ArrayList(f32) = .empty;
    defer har.deinit(std.heap.c_allocator);
    var spec: std.ArrayList(f32) = .empty;
    defer spec.deinit(std.heap.c_allocator);
    {
        const n_har = try harSource(model, f0.items, &params.gen_state.?.rng, &har);
        const io: mtmd.clip.KokoroIo = .{ .stage = @backingInt(Stage.dec), .n_frames = n_frames, .n_har = n_har, .x = &asr, .style = &style_dec, .f0 = &f0, .en = &en, .har = &har, .out0 = &spec };
        if (!try run(ctx, params, &io)) return false;
    }
    try istft(spec.items, params.out_audio.?);
    return true;
}

/// The lambda of encode_kokoro `run` (mtmd-subcontext.cpp:553 @171527522):
/// one stage through `encode`, on a copy of the params.
fn run(ctx: *mtmd.clip.Ctx, params: *const mtmd.clip.EncodeParams, io: *const mtmd.clip.KokoroIo) mtmd.clip.Error!bool {
    var p = params.*;
    p.kokoro = io;
    p.out_audio = null;
    return mtmd.clip.encode(ctx, &p);
}

/// The `PROJECTOR_TYPE_KOKORO` arm of `mtmd_subcontext::encode`'s inputs
/// (mtmd-subcontext.cpp:1645 @171527522).
pub fn setInputs(st: *const mtmd.clip.EncodeState) void {
    const io = st.params.kokoro;
    mtmd.impl.ggmlAssert(io != null, "mtmd-subcontext.cpp", 1648, "io");
    const x = io.?;
    switch (@as(Stage, @fromBackingInt(@intCast(x.stage)))) {
        .text => st.setInputI32("inp_tokens", x.tokens.?.items),
        .f0n => {
            st.setInputF32("inp_x", x.x.?.items);
            st.setInputF32("inp_style", x.style.?.items);
        },
        .dec => {
            st.setInputF32("inp_asr", x.x.?.items);
            st.setInputF32("inp_style", x.style.?.items);
            st.setInputF32("inp_f0", x.f0.?.items);
            st.setInputF32("inp_n", x.en.?.items);
            st.setInputF32("inp_har", x.har.?.items);
        },
        _ => {},
    }
}

/// The kokoro outputs of mtmd_subcontext::encode, its
/// `PROJECTOR_TYPE_KOKORO` branch (mtmd-subcontext.cpp:2622 @171527522):
/// each stage's tensors read into the io's buffers.
pub fn readOutputs(params: *const mtmd.clip.EncodeParams, gf: ?*llama.impl.llama_c.ggml_cgraph) mtmd.clip.Error!void {
    const io = params.kokoro.?;
    switch (@as(Stage, @fromBackingInt(@intCast(io.stage)))) {
        .text => try readOut(gf, "out_text", io.out0),
        .f0n => {
            try readOut(gf, "out_f0", io.out0);
            try readOut(gf, "out_n", io.out1);
        },
        .dec => try readOut(gf, "out_spec", io.out0),
        _ => {},
    }
}

/// The `read` lambda of the kokoro outputs (mtmd-subcontext.cpp:2624 @171527522).
fn readOut(gf: ?*llama.impl.llama_c.ggml_cgraph, name: [*:0]const u8, out: ?*std.ArrayList(f32)) mtmd.clip.Error!void {
    const t = llama.impl.llama_c.ggml_graph_get_tensor(gf, name);
    mtmd.impl.ggmlAssert(t != null and out != null, "mtmd-subcontext.cpp", 2626, "t != nullptr && out != nullptr");
    try out.?.resize(std.heap.c_allocator, @intCast(llama.impl.llama_c.ggml_nelements(t)));
    llama.impl.llama_c.ggml_backend_tensor_get(t, out.?.items.ptr, 0, llama.impl.llama_c.ggml_nbytes(t));
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
