//! tiny-voca: the small graphs around the frame stacks (the stacks run on
//! libllama, see `mtmd.zig`'s `genWavTinyVoca`), the harmonic plus noise
//! synthesis, and the unknown-word model of the phonemizer.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/models/tiny-voca.cpp` at v1.1.1 (`1579b0254`),
//! `mtmd_graph_tiny_voca` of `llama.cpp/tools/mtmd/models/models.h` and the
//! `PROJECTOR_TYPE_TINY_VOCA` arm of `mtmd_get_graph_builder`
//! (`llama.cpp/tools/mtmd/mtmd-graph.cpp`). Each declaration names what it
//! ports and the line it began at.
//!
//! LATENT_IN: token states `[n_embd, n_rows]` -> duration outputs `[2, n_rows]`.
//! LATENT_OUT: acoustic states `[n_embd, n_rows]` -> source-filter params
//! `[n_voc, n_rows]`.

const std = @import("std");
const llama = @import("llama");
const stdlib = @import("stdlib");
const mtmd = @import("../module.zig");

const T = mtmd.graph.T;

/// `M_PI`.
const m_pi: f64 = 3.14159265358979323846;

/// The constants of mtmd_graph_tiny_voca, from `n_prosody_layer`
/// (mtmd/models/models.h:915 @1579b0254) through n_g2p_symbol.
pub const n_prosody_layer: c_int = 2;
pub const n_acoustic_layer: c_int = 5;
pub const n_max_frames: c_int = 3000;
pub const hop: c_int = 256; // samples per frame
pub const n_cep_causal: c_int = 80;
pub const n_cep_anti: c_int = 16;
pub const n_noise_cep: c_int = 32;
pub const harm_fft: c_int = 512;
pub const harm_hop: c_int = 128;
pub const harm_steps: c_int = @divTrunc(hop, harm_hop);
pub const noise_fft: c_int = 256;
pub const noise_hop: c_int = 64;
pub const noise_steps: c_int = @divTrunc(hop, noise_hop);
pub const n_voc: c_int = n_cep_causal + n_cep_anti + harm_steps + n_noise_cep + noise_steps;
pub const rope_theta: f32 = 10000.0;
pub const sample_rate: f32 = 24000.0;
pub const harmonic_limit: f32 = 0.47; // highest harmonic, relative to the sample rate
pub const f0_ref: f32 = 200.0; // Hz, log F0 is predicted relative to it
pub const f0_min: f32 = 50.0;
pub const f0_max: f32 = 600.0;
pub const max_dur: f32 = 400.0; // frames per token before the speed
pub const n_g2p_slot: c_int = 2; // positions per letter
pub const n_g2p_letter: c_int = 27;
pub const n_g2p_symbol: c_int = 69;

/// Ports `conv3` (mtmd/models/tiny-voca.cpp:11 @1579b0254), a member of
/// `mtmd_graph_tiny_voca`: same-length conv with 3 taps; `x: [T, IC]`, `w:
/// [3, IC, OC]`, returns `[T, OC]`.
fn conv3(g: *const mtmd.graph.Graph, x: T, w: T, b: T) T {
    const ctx0 = g.ctx0;
    const col = llama.impl.llama_c.ggml_im2col(ctx0, w, x, 1, 0, 1, 0, 1, 0, false, llama.impl.llama_c.GGML_TYPE_F32);
    const y = llama.impl.llama_c.ggml_mul_mat(ctx0, llama.impl.llama_c.ggml_reshape_2d(ctx0, col, mtmd.graph.ne(col, 0), mtmd.graph.ne(col, 1) * mtmd.graph.ne(col, 2)), llama.impl.llama_c.ggml_reshape_2d(ctx0, w, mtmd.graph.ne(w, 0) * mtmd.graph.ne(w, 1), mtmd.graph.ne(w, 2)));
    return llama.impl.llama_c.ggml_add(ctx0, y, llama.impl.llama_c.ggml_reshape_2d(ctx0, b, 1, mtmd.graph.ne(b, 0)));
}

/// Ports `build` (mtmd/models/tiny-voca.cpp:19 @1579b0254), a member of
/// `mtmd_graph_tiny_voca`, with `gen_process` and `n_rows` derived as
/// mtmd_get_graph_builder's `PROJECTOR_TYPE_TINY_VOCA` arm does
/// (mtmd-graph.cpp:1151 @1579b0254).
pub fn build(g: *mtmd.graph.Graph, params: ?*const mtmd.clip.EncodeParams) mtmd.clip.Error!?*llama.impl.llama_c.ggml_cgraph {
    const ctx0 = g.ctx0;
    const tv = &g.model.tiny_voca;
    const gen_process: mtmd.impl.GenProcessType = if (params) |p| p.gen_process else .latent_out;
    var n_rows: c_int = 1;
    if (params != null and params.?.feats != null) {
        const feats = params.?.feats.?.items;
        const n_embd: usize = @intCast(g.hparams.n_embd);
        mtmd.impl.ggmlAssert(feats.len != 0 and feats.len % n_embd == 0, "mtmd-graph.cpp", 1157, "!params->feats->empty() && params->feats->size() % n_embd == 0");
        n_rows = @intCast(feats.len / n_embd);
    }

    const inp = llama.impl.llama_c.ggml_new_tensor_2d(ctx0, llama.impl.llama_c.GGML_TYPE_F32, g.hparams.n_embd, n_rows);
    _ = llama.impl.llama_c.ggml_set_name(inp, "inp_feats");
    llama.impl.llama_c.ggml_set_input(inp);

    var cur: T = undefined;
    if (gen_process == .latent_in) {
        // duration predictor: (conv, gelu, layer norm) x 2, then a linear layer
        cur = llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, inp));
        cur = conv3(g, cur, tv.dur_conv1_w, tv.dur_conv1_b);
        cur = llama.impl.llama_c.ggml_gelu_erf(ctx0, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur)));
        cur = g.buildNorm(cur, tv.dur_norm1_w, tv.dur_norm1_b, .normal, g.eps, -1);
        cur = conv3(g, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur)), tv.dur_conv2_w, tv.dur_conv2_b);
        cur = llama.impl.llama_c.ggml_gelu_erf(ctx0, llama.impl.llama_c.ggml_cont(ctx0, llama.impl.llama_c.ggml_transpose(ctx0, cur)));
        cur = g.buildNorm(cur, tv.dur_norm2_w, tv.dur_norm2_b, .normal, g.eps, -1);
        cur = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(tv.dur_out_w, cur), tv.dur_out_b);
    } else {
        mtmd.impl.ggmlAssert(gen_process == .latent_out, "tiny-voca.cpp", 38, "gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT");
        const h = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(tv.harm_w, inp), tv.harm_b);
        const n = llama.impl.llama_c.ggml_add(ctx0, g.buildMm(tv.noise_w, inp), tv.noise_b);
        cur = llama.impl.llama_c.ggml_concat(ctx0, h, n, 0);
    }
    _ = llama.impl.llama_c.ggml_set_name(cur, "out_feats");
    llama.impl.llama_c.ggml_set_output(cur);
    llama.impl.llama_c.ggml_build_forward_expand(g.gf, cur);
    return g.gf;
}

// -----------------------------------------------------------------------------
// host: harmonic plus noise synthesis, see SourceFilter in the reference (model.py)

/// Ports `tiny_voca_pulse_train` (mtmd/models/tiny-voca.cpp:54 @1579b0254): a
/// band-limited pulse train with unit power, F0 given per frame and
/// interpolated in the log domain. `out` is replaced.
fn pulseTrain(f0: []const f32, out: *std.ArrayList(f32)) mtmd.clip.Error!void {
    const n_frames: usize = f0.len;
    const hu: usize = @intCast(hop);
    const knots = try std.heap.c_allocator.alloc(f64, n_frames + 1);
    defer std.heap.c_allocator.free(knots);
    for (0..n_frames) |i| knots[i] = stdlib.libm.log(maxD(f0[i], 1.0));
    knots[n_frames] = knots[n_frames - 1];

    try out.resize(std.heap.c_allocator, n_frames * hu);
    var acc: f64 = 0.0;
    const two_pi: f64 = 2.0 * m_pi;
    for (0..n_frames * hu) |n| {
        const low = n / hu;
        const w = @as(f64, @floatFromInt(n - low * hu)) / @as(f64, @floatFromInt(hu));
        const freq = stdlib.libm.exp(@mulAdd(f64, knots[low], 1.0 - w, knots[low + 1] * w));
        acc += freq / @as(f64, sample_rate);
        const theta = @rem(two_pi * acc, two_pi);
        const harmonics = maxD(@as(f64, harmonic_limit) * @as(f64, sample_rate) / freq, 1.0);
        const whole = @floor(harmonics);
        const denom = 2.0 * stdlib.libm.sin(theta / 2.0);
        const core = if (@abs(denom) < 1e-7) whole else stdlib.libm.sin((whole + 0.5) * theta) / denom - 0.5;
        const wave = @mulAdd(f64, harmonics - whole, stdlib.libm.cos((whole + 1.0) * theta), core);
        out.items[n] = @floatCast(wave * @sqrt(2.0 / harmonics));
    }
}

/// `std::max(a, b)` on doubles as libc++ writes it: `a < b ? b : a`.
inline fn maxD(a: f64, b: f64) f64 {
    return if (a < b) b else a;
}

/// `std::clamp(v, lo, hi)` as libc++ writes it: a NaN passes through.
inline fn clampF(v: f32, lo: f32, hi: f32) f32 {
    return if (v < lo) lo else if (hi < v) hi else v;
}

/// Ports `tiny_voca_filter` (mtmd/models/tiny-voca.cpp:82 @1579b0254): a time-varying
/// filter, the STFT of the source (center, zero padding) times
/// `exp(rfft(cepstrum))` of each frame, then the ISTFT. `cep.cep(j, buf)`
/// writes the `n_fft` cepstrum of STFT frame `j`; the source gets `n_fft / 2`
/// trailing zeros first. `out` is replaced.
fn filter(src: []const f32, n_fft_in: c_int, hop_in: c_int, cep: anytype, out: *std.ArrayList(f32)) mtmd.clip.Error!void {
    const n_fft: usize = @intCast(n_fft_in);
    const hp: usize = @intCast(hop_in);
    const n_bins = n_fft / 2 + 1;
    const n_src = src.len;
    const n_pad = n_src + n_fft / 2; // length given to the STFT
    const n_stft = 1 + n_pad / hp; // frames, center = true
    const n_full = n_pad + n_fft; // with the center padding

    var cache: mtmd.audio.Cache = .{};
    defer cache.deinit();
    try cache.fillSinCosTable(@intCast(n_fft));
    try cache.fillHannWindow(@intCast(n_fft), true);
    const win = cache.hann_window.items;

    const a = std.heap.c_allocator;
    const x = try a.alloc(f32, n_full);
    defer a.free(x);
    @memset(x, 0.0);
    @memcpy(x[n_fft / 2 ..][0..n_src], src);

    const ola = try a.alloc(f32, n_full);
    defer a.free(ola);
    @memset(ola, 0.0);
    const env = try a.alloc(f32, n_full);
    defer a.free(env);
    @memset(env, 0.0);
    const fin = try a.alloc(f32, 8 * n_fft);
    defer a.free(fin);
    const fout = try a.alloc(f32, 8 * n_fft);
    defer a.free(fout);
    const rin = try a.alloc(f32, 8 * n_fft);
    defer a.free(rin);
    const rout = try a.alloc(f32, 8 * n_fft);
    defer a.free(rout);
    const cbuf = try a.alloc(f32, n_fft);
    defer a.free(cbuf);
    const resp = try a.alloc(f32, 2 * n_bins);
    defer a.free(resp);
    for ([_][]f32{ fin, fout, rin, rout, cbuf, resp }) |b| @memset(b, 0.0);

    for (0..n_stft) |j| {
        // response of this frame
        @memset(cbuf, 0.0);
        cep.cep(@intCast(j), cbuf);
        @memcpy(rin[0..n_fft], cbuf);
        mtmd.audio.audioFft(&cache, rin.ptr, @intCast(n_fft), rout.ptr);
        for (0..n_bins) |k| {
            const mag = stdlib.libm.expf(clampF(rout[2 * k], -14.0, 6.0));
            const sc = stdlib.libm.sinCos(rout[2 * k + 1]);
            resp[2 * k + 0] = mag * sc.cos;
            resp[2 * k + 1] = mag * sc.sin;
        }

        // spectrum of the source frame
        const seg = x[j * hp ..];
        for (0..n_fft) |i| fin[i] = seg[i] * win[i];
        mtmd.audio.audioFft(&cache, fin.ptr, @intCast(n_fft), fout.ptr);

        // filtered spectrum, mirrored for the complex inverse FFT; irfft ignores the imaginary parts of DC and Nyquist
        for (0..n_bins) |k| {
            const fa = fout[2 * k];
            const fb = fout[2 * k + 1];
            const c = resp[2 * k];
            const d = resp[2 * k + 1];
            rin[2 * k + 0] = @mulAdd(f32, fa, c, -(fb * d));
            rin[2 * k + 1] = if (k == 0 or k == n_fft / 2) 0.0 else @mulAdd(f32, fa, d, fb * c);
        }
        var k: usize = 1;
        while (k < n_fft - n_bins + 1) : (k += 1) {
            rin[2 * (n_fft - k) + 0] = rin[2 * k + 0];
            rin[2 * (n_fft - k) + 1] = -rin[2 * k + 1];
        }
        mtmd.audio.audioIfft(&cache, rin.ptr, @intCast(n_fft), rout.ptr);

        const o = ola[j * hp ..];
        const e = env[j * hp ..];
        for (0..n_fft) |i| {
            o[i] = @mulAdd(f32, rout[2 * i], win[i], o[i]);
            e[i] = @mulAdd(f32, win[i], win[i], e[i]);
        }
    }

    try out.resize(a, n_src);
    for (0..n_src) |i| {
        const kk = i + n_fft / 2; // drop the center padding
        out.items[i] = if (env[kk] > 1e-11) ola[kk] / env[kk] else 0.0;
    }
}

/// The lambda of synth `lifter` (mtmd/models/tiny-voca.cpp:153 @1579b0254):
/// coefficient `i` scaled by `1 / (1 + i / 4)`, the gain (coefficient 0) by 2.
inline fn lifter(i: c_int, first: c_int) f32 {
    return if (i == 0 and first == 0) 2.0 else 1.0 / (1.0 + @as(f32, @floatFromInt(i + first)) / 4.0);
}

/// The lambda of synth `harm_cep` (mtmd/models/tiny-voca.cpp:157 @1579b0254): the
/// harmonic envelope interpolated between frames, one gain per sub-frame.
const HarmCep = struct {
    voc: []const f32,
    n_frames: i64,

    fn cep(self: *const HarmCep, j: i64, buf: []f32) void {
        const split = n_cep_causal + n_cep_anti;
        const nv: usize = @intCast(n_voc);
        const s = @min(j, harm_steps * self.n_frames - 1);
        const here = self.voc[@as(usize, @intCast(@divTrunc(s, harm_steps))) * nv ..];
        const next = self.voc[@as(usize, @intCast(@min(@divTrunc(s + 1, harm_steps), self.n_frames - 1))) * nv ..];
        var i: c_int = 0;
        while (i < n_cep_causal) : (i += 1) {
            const iu: usize = @intCast(i);
            buf[iu] = 0.5 * (here[iu] + next[iu]) * lifter(i, 0);
        }
        buf[0] += here[@intCast(split + @as(c_int, @intCast(@rem(s, harm_steps))))];
        i = 0;
        while (i < n_cep_anti) : (i += 1) {
            const iu: usize = @intCast(i);
            const c: usize = @intCast(n_cep_causal);
            buf[@as(usize, @intCast(harm_fft - 1 - i))] = 0.5 * (here[c + iu] + next[c + iu]) * lifter(i, 1);
        }
    }
};

/// The lambda of synth `noise_cep` (mtmd/models/tiny-voca.cpp:170 @1579b0254): one
/// noise envelope per frame, one gain per sub-frame.
const NoiseCep = struct {
    voc: []const f32,
    n_frames: i64,

    fn cep(self: *const NoiseCep, j: i64, buf: []f32) void {
        const split = n_cep_causal + n_cep_anti;
        const nv: usize = @intCast(n_voc);
        const s = @min(j, noise_steps * self.n_frames - 1);
        const row = self.voc[@as(usize, @intCast(@divTrunc(s, noise_steps))) * nv + @as(usize, @intCast(split + harm_steps)) ..];
        var i: c_int = 0;
        while (i < n_noise_cep) : (i += 1) {
            const iu: usize = @intCast(i);
            buf[iu] = row[iu] * lifter(i, 0);
        }
        buf[0] += row[@intCast(n_noise_cep + @as(c_int, @intCast(@rem(s, noise_steps))))];
    }
};

/// Ports `synth` (mtmd/models/tiny-voca.cpp:148 @1579b0254), a member of
/// `mtmd_graph_tiny_voca`: frame params `[n_frames, n_voc]` and F0
/// `[n_frames]` in Hz -> waveform `[n_frames * hop]`.
///
/// Parameters: `voc`, `f0` borrowed; `rng` the gen state's engine; `audio`
/// replaced.
/// Return: an allocation failure, else nothing.
pub fn synth(voc: []const f32, f0: []const f32, rng: *stdlib.libcxx.Mt19937, audio: *std.ArrayList(f32)) mtmd.clip.Error!void {
    const n_frames: i64 = @intCast(f0.len);
    mtmd.impl.ggmlAssert(n_frames > 0 and voc.len == @as(usize, @intCast(n_frames * n_voc)), "tiny-voca.cpp", 150, "n_frames > 0 && voc.size() == (size_t) (n_frames * n_voc)");

    const harm: HarmCep = .{ .voc = voc, .n_frames = n_frames };
    const noise_c: NoiseCep = .{ .voc = voc, .n_frames = n_frames };

    var pulses: std.ArrayList(f32) = .empty;
    defer pulses.deinit(std.heap.c_allocator);
    const noise = try std.heap.c_allocator.alloc(f32, @intCast(n_frames * hop));
    defer std.heap.c_allocator.free(noise);
    var harm_out: std.ArrayList(f32) = .empty;
    defer harm_out.deinit(std.heap.c_allocator);
    var noise_out: std.ArrayList(f32) = .empty;
    defer noise_out.deinit(std.heap.c_allocator);
    try pulseTrain(f0, &pulses);
    var dist: stdlib.libcxx.NormalF32 = .{ .mean = 0.0, .stddev = 1.0 };
    for (noise) |*v| v.* = dist.next(rng);
    try filter(pulses.items, harm_fft, harm_hop, &harm, &harm_out);
    try filter(noise, noise_fft, noise_hop, &noise_c, &noise_out);

    try audio.resize(std.heap.c_allocator, pulses.items.len);
    for (audio.items, 0..) |*o, i| o.* = harm_out.items[i] + noise_out.items[i];
}

// -----------------------------------------------------------------------------
// host: unknown-word model of the phonemizer, see g2p.py of dizione

/// Ports `tiny_voca_g2p_letters` (mtmd/models/tiny-voca.cpp:198 @1579b0254).
const g2p_letters = "abcdefghijklmnopqrstuvwxyz'";

/// Ports `tiny_voca_g2p_symbols` (mtmd/models/tiny-voca.cpp:199 @1579b0254).
const g2p_symbols = [_][]const u8{
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2",
    "B",   "CH",  "D",   "DH",  "EH0", "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2", "F",   "G",   "HH",  "IH0", "IH1",
    "IH2", "IY0", "IY1", "IY2", "JH",  "K",   "L",   "M",   "N",   "NG",  "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P",   "R",
    "S",   "SH",  "T",   "TH",  "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "V",   "W",   "Y",   "Z",   "ZH",
};

comptime {
    std.debug.assert(g2p_symbols.len == n_g2p_symbol);
}

/// Ports `tiny_voca_gru` (mtmd/models/tiny-voca.cpp:209 @1579b0254): one direction of a
/// GRU layer over `x [n, n_in]` -> `y [n, n_hidden]`, written at column
/// `offset` of rows of width `stride`. The products are summed in double and
/// rounded once.
fn gru(g: *const mtmd.model.TinyVoca.G2pGru, x: []const f32, n: usize, n_in: usize, n_hidden: usize, reverse: bool, y: []f32, offset: usize, stride: usize) mtmd.clip.Error!void {
    const h3 = 3 * n_hidden;
    const inp = try std.heap.c_allocator.alloc(f32, n * h3);
    defer std.heap.c_allocator.free(inp);
    for (0..n) |t| {
        for (0..h3) |r| {
            const w = g.w_ih.items[r * n_in ..];
            const xt = x[t * n_in ..];
            var acc: f64 = 0.0;
            for (0..n_in) |c| acc = @mulAdd(f64, w[c], xt[c], acc);
            inp[t * h3 + r] = @as(f32, @floatCast(acc)) + g.b_ih.items[r];
        }
    }
    const state = try std.heap.c_allocator.alloc(f32, n_hidden);
    defer std.heap.c_allocator.free(state);
    @memset(state, 0.0);
    const rec = try std.heap.c_allocator.alloc(f32, h3);
    defer std.heap.c_allocator.free(rec);
    for (0..n) |s| {
        const t = if (reverse) n - 1 - s else s;
        for (0..h3) |r| {
            const w = g.w_hh.items[r * n_hidden ..];
            var acc: f64 = 0.0;
            for (0..n_hidden) |c| acc = @mulAdd(f64, w[c], state[c], acc);
            rec[r] = @as(f32, @floatCast(acc)) + g.b_hh.items[r];
        }
        const in = inp[t * h3 ..];
        for (0..n_hidden) |k| {
            const reset = 1.0 / (1.0 + stdlib.libm.expf(-(in[k] + rec[k])));
            const update = 1.0 / (1.0 + stdlib.libm.expf(-(in[n_hidden + k] + rec[n_hidden + k])));
            const cand = stdlib.libm.tanhf(@mulAdd(f32, reset, rec[2 * n_hidden + k], in[2 * n_hidden + k]));
            state[k] = @mulAdd(f32, 1.0 - update, cand, update * state[k]);
        }
        @memcpy(y[t * stride + offset ..][0..n_hidden], state);
    }
}

/// Ports `g2p` (mtmd/models/tiny-voca.cpp:246 @1579b0254), a member of
/// `mtmd_graph_tiny_voca`: letters (a-z and ') -> CMUdict phonemes separated
/// by spaces; other characters are skipped.
///
/// Parameters: `tv` the mmproj's tables; `word` borrowed.
/// Return: the phonemes, owned by the caller (empty without a g2p model).
pub fn g2p(tv: *const mtmd.model.TinyVoca, word: []const u8) mtmd.clip.Error![]u8 {
    const a = std.heap.c_allocator;
    const w: usize = @intCast(tv.g2p_n_width);
    const h: usize = @intCast(tv.g2p_n_hidden);
    if (w == 0 or tv.g2p_layers.items.len == 0) return a.alloc(u8, 0);
    var ids: std.ArrayList(usize) = .empty;
    defer ids.deinit(a);
    for (word) |c| {
        const lower = std.ascii.toLower(c);
        if (c != 0) {
            if (std.mem.indexOfScalar(u8, g2p_letters, lower)) |p| try ids.append(a, p + 1);
        }
    }
    if (ids.items.len == 0) return a.alloc(u8, 0);

    // each letter takes n_g2p_slot positions: its embedding plus the embedding of the slot
    const ns: usize = @intCast(n_g2p_slot);
    const n = ids.items.len * ns;
    var x = try a.alloc(f32, n * w);
    defer a.free(x);
    for (ids.items, 0..) |id, l| {
        for (0..ns) |s| {
            const row = x[(l * ns + s) * w ..];
            for (0..w) |c| row[c] = tv.g2p_embd.items[id * w + c] + tv.g2p_slot.items[s * w + c];
        }
    }
    var n_in: usize = w;
    var il: usize = 0;
    while (il + 1 < tv.g2p_layers.items.len) : (il += 2) {
        const y = try a.alloc(f32, n * 2 * h);
        @memset(y, 0.0);
        errdefer a.free(y);
        try gru(&tv.g2p_layers.items[il], x, n, n_in, h, false, y, 0, 2 * h);
        try gru(&tv.g2p_layers.items[il + 1], x, n, n_in, h, true, y, h, 2 * h);
        a.free(x);
        x = y;
        n_in = 2 * h;
    }

    // CTC, read greedily: a label repeated or the blank (0) is no new symbol
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var prev: usize = 0;
    for (0..n) |t| {
        var best: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (0..@as(usize, @intCast(n_g2p_symbol)) + 1) |k| {
            const wr = tv.g2p_out_w.items[k * n_in ..];
            var sum: f64 = 0.0;
            for (0..n_in) |c| sum = @mulAdd(f64, wr[c], x[t * n_in + c], sum);
            const acc = @as(f32, @floatCast(sum)) + tv.g2p_out_b.items[k];
            if (acc > best_v) {
                best_v = acc;
                best = k;
            }
        }
        if (best != prev and best != 0) {
            if (out.items.len != 0) try out.append(a, ' ');
            try out.appendSlice(a, g2p_symbols[best - 1]);
        }
        prev = best;
    }
    return out.toOwnedSlice(a);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
