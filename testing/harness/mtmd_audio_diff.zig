//! `make mtmd-audio-diff`: `src/mtmd/audio.zig` against upstream's
//! `tools/mtmd/mtmd-audio.cpp`, compiled unmodified beside it
//! (`testing/harness/mtmd_audio_ref.cpp`), in one process.
//!
//! Every preprocessor runs on both sides over the same PCM and hparams, and
//! everything it returns must agree **on bits** -- through its
//! two public stages: what `preprocess` returns (each entry's shape, whether
//! it is a placeholder, its floats if not, the samples kept for the log-mel
//! graph and `needs_compute`), then the same after `compute`, which runs the
//! graph (`mtmd_audio_log_mel`) on a CPU scheduler, and its ok flag -- and
//! every log line either side wrote. A mel's `n_len_org` no longer leaves a
//! preprocessor, so it is not compared. Cases alternate between one thread
//! and four. The streaming inverse STFT runs a
//! sequence of frames, a flush, a reset and more frames. Signals: silence,
//! sine sweeps, white noise, impulses, a hard-clipped square, large
//! amplitudes; lengths from a handful of samples to past 60 s, at every
//! chunk boundary of the class plus or minus one.
//!
//! **Not a port.** Usage: `zig-out/bin/mtmd-audio-diff [--quick] [filter]`.

const std = @import("std");
const stdlib = @import("stdlib");
const llama = @import("llama");
const mtmd_audio = @import("mtmd_audio");
const ggml = @import("ggml");
const reference = @import("ref.zig");

// The reference links against this harness's ggml.
comptime {
    _ = @import("ggml_api.zig");
}

extern fn ref_audio_hparams_new() ?*anyopaque;
extern fn ref_audio_hparams_free(hp: ?*anyopaque) void;
extern fn ref_audio_hparams_set(hp: ?*anyopaque, n_mel_bins: c_int, n_fft: c_int, window_len: c_int, hop_len: c_int, sample_rate: c_int, chunk_len: c_int, mimi_downsample: c_int) void;
extern fn ref_audio_hparams_set_parakeet(hp: ?*anyopaque, mel_filters: [*]const f32, n_filters: usize, window: [*]const f32, n_window: usize) void;
extern fn ref_audio_hparams_set_patches(hp: ?*anyopaque, sizes: [*]const i32, n: usize) void;
extern fn ref_mel_frame_new(n_fft: c_int, window: c_int, n_mel: c_int, sample_rate: c_int) ?*anyopaque;
extern fn ref_mel_frame_free(cache: ?*anyopaque) void;
extern fn ref_mel_frame_run(cache: ?*anyopaque, samples: [*]const f32, n_fft: c_int, n_mel: c_int, out: [*]f32) void;
extern fn ref_audio_set_log(cb: ?*const fn (c_int, [*c]const u8, ?*anyopaque) callconv(.c) void, ud: ?*anyopaque) void;
extern fn ref_audio_proc_new(kind: c_int, hp: ?*anyopaque, n_threads: c_int) ?*anyopaque;
extern fn ref_audio_proc_new_flag(kind: c_int, hp: ?*anyopaque, flag: c_int, n_threads: c_int) ?*anyopaque;
extern fn ref_audio_proc_free(r: ?*anyopaque) void;
extern fn ref_audio_proc_run(r: ?*anyopaque, samples: [*]const f32, n: usize, out: *?*anyopaque, out_len: *usize) c_int;
extern fn ref_istft_new(n_fft: c_int, hop: c_int) ?*anyopaque;
extern fn ref_istft_free(s: ?*anyopaque) void;
extern fn ref_istft_reset(s: ?*anyopaque) void;
extern fn ref_istft_frame(s: ?*anyopaque, spec: [*]const f32, out: [*]f32) usize;
extern fn ref_istft_flush(s: ?*anyopaque, out: [*]f32) usize;
extern fn ref_audio_embd_pad_rows(embd: [*]f32, n_tokens: usize, n_embd_row: usize, n_embd_out: usize) void;

// -----------------------------------------------------------------------------
// logs

var log_ref: std.ArrayList(u8) = .empty;
var log_port: std.ArrayList(u8) = .empty;

fn logRef(level: c_int, text: [*c]const u8, _: ?*anyopaque) callconv(.c) void {
    log_ref.print(std.heap.c_allocator, "[{d}] {s}", .{ level, std.mem.span(text) }) catch {};
}

fn logPort(level: ggml.types.ggml_log_level, text: [*c]const u8, _: ?*anyopaque) callconv(.c) void {
    log_port.print(std.heap.c_allocator, "[{d}] {s}", .{ @as(c_int, @intCast(level)), std.mem.span(text) }) catch {};
}

// -----------------------------------------------------------------------------
// configurations

/// One preprocessor configuration: the hparams both sides get.
const Config = struct {
    name: []const u8,
    kind: mtmd_audio.Kind,
    n_mel: c_int,
    n_fft: c_int,
    window: c_int,
    hop: c_int,
    sr: c_int,
    chunk_len: c_int = 0,
    mimi_downsample: c_int = 0,
    /// The chunk length in samples each class splits at, for the boundary
    /// lengths; 0 for none.
    chunk_samples: usize = 0,
    /// `audio_patch_sizes` (muse-spark).
    patches: []const i32 = &.{},
    /// chatterbox_ref's `is_mtl`.
    is_mtl: bool = false,
};

const configs = [_]Config{
    .{ .name = "whisper-80", .kind = .whisper, .n_mel = 80, .n_fft = 400, .window = 400, .hop = 160, .sr = 16000, .chunk_samples = 480000 },
    .{ .name = "whisper-128-win300", .kind = .whisper, .n_mel = 128, .n_fft = 400, .window = 300, .hop = 160, .sr = 16000, .chunk_samples = 480000 },
    .{ .name = "whisper-nfft512", .kind = .whisper, .n_mel = 64, .n_fft = 512, .window = 400, .hop = 160, .sr = 16000, .chunk_samples = 480000 },
    .{ .name = "conformer", .kind = .conformer, .n_mel = 128, .n_fft = 512, .window = 400, .hop = 160, .sr = 16000 },
    .{ .name = "granite", .kind = .granite_speech, .n_mel = 160, .n_fft = 512, .window = 400, .hop = 160, .sr = 16000 },
    .{ .name = "gemma4a", .kind = .gemma4a, .n_mel = 128, .n_fft = 512, .window = 320, .hop = 160, .sr = 16000, .chunk_samples = 480000 },
    .{ .name = "gemma4ua", .kind = .gemma4ua, .n_mel = 640, .n_fft = 0, .window = 0, .hop = 0, .sr = 16000, .chunk_samples = 640 },
    .{ .name = "qwen3a", .kind = .qwen3a, .n_mel = 128, .n_fft = 400, .window = 400, .hop = 160, .sr = 16000, .chunk_samples = 800 * 160 },
    .{ .name = "dots3note-60s", .kind = .dots3note, .n_mel = 128, .n_fft = 400, .window = 400, .hop = 160, .sr = 16000, .chunk_len = 60, .chunk_samples = 960000 },
    .{ .name = "dots3note-1s", .kind = .dots3note, .n_mel = 80, .n_fft = 400, .window = 400, .hop = 160, .sr = 16000, .chunk_len = 1, .chunk_samples = 16000 },
    .{ .name = "mimo-audio", .kind = .mimo_audio, .n_mel = 128, .n_fft = 960, .window = 960, .hop = 240, .sr = 24000 },
    .{ .name = "qwen3tts-spk", .kind = .qwen3tts_spk, .n_mel = 128, .n_fft = 1024, .window = 1024, .hop = 256, .sr = 24000 },
    .{ .name = "qwen3tts-spk-odd", .kind = .qwen3tts_spk, .n_mel = 40, .n_fft = 600, .window = 480, .hop = 150, .sr = 12000 },
    .{ .name = "pockettts", .kind = .pockettts, .n_mel = 0, .n_fft = 0, .window = 0, .hop = 0, .sr = 24000, .mimi_downsample = 16, .chunk_samples = 1920 },
    .{ .name = "parakeet-80", .kind = .parakeet, .n_mel = 80, .n_fft = 512, .window = 400, .hop = 160, .sr = 16000 },
    .{ .name = "parakeet-128-win512", .kind = .parakeet, .n_mel = 128, .n_fft = 512, .window = 512, .hop = 160, .sr = 16000 },
    .{ .name = "nemotron-transcribe", .kind = .nemotron_transcribe, .n_mel = 128, .n_fft = 512, .window = 400, .hop = 160, .sr = 16000 },
    .{ .name = "nemotron-tr-odd", .kind = .nemotron_transcribe, .n_mel = 40, .n_fft = 400, .window = 300, .hop = 150, .sr = 12000 },
    // the conformer's, cut at 30 s (the chunk) and padded to 0.5 s;
    // the odd one's hop does not divide its padded lengths
    .{ .name = "d1omni", .kind = .d1omni, .n_mel = 128, .n_fft = 512, .window = 400, .hop = 160, .sr = 16000, .chunk_samples = 480000 },
    .{ .name = "d1omni-odd", .kind = .d1omni, .n_mel = 64, .n_fft = 400, .window = 300, .hop = 150, .sr = 12000, .chunk_samples = 360000 },
    .{ .name = "lfm3a", .kind = .lfm3a, .n_mel = 128, .n_fft = 400, .window = 400, .hop = 160, .sr = 16000 },
    .{ .name = "lfm3a-odd", .kind = .lfm3a, .n_mel = 32, .n_fft = 512, .window = 300, .hop = 150, .sr = 12000 },
    .{ .name = "muse-spark", .kind = .muse_spark_audio, .n_mel = 1, .n_fft = 0, .window = 0, .hop = 0, .sr = 24000, .patches = &.{ 4, 5, 6 } },
    .{ .name = "muse-spark-one", .kind = .muse_spark_audio, .n_mel = 1, .n_fft = 0, .window = 0, .hop = 0, .sr = 24000, .patches = &.{7} },
    // chatterbox's five-entry reference front-end, its clip_ctx
    // hparams (the turbo variant loudness-normalizes; the t3 cap is 15 s or 6 s)
    .{ .name = "chatterbox-ref-turbo", .kind = .chatterbox_ref, .n_mel = 80, .n_fft = 512, .window = 400, .hop = 160, .sr = 16000, .chunk_samples = 160000 },
    .{ .name = "chatterbox-ref-mtl", .kind = .chatterbox_ref, .n_mel = 80, .n_fft = 512, .window = 400, .hop = 160, .sr = 16000, .chunk_samples = 96000, .is_mtl = true },
};

// -----------------------------------------------------------------------------
// signals

const Signal = enum { silence, sweep, noise, impulses, square_clip, loud };

fn makeSignal(sig: Signal, n: usize, sr: c_int, seed: u64) ![]f32 {
    const s = try std.heap.c_allocator.alloc(f32, n);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    const fsr: f64 = @floatFromInt(@max(sr, 1));
    for (s, 0..) |*v, i| {
        const t: f64 = @as(f64, @floatFromInt(i)) / fsr;
        v.* = switch (sig) {
            .silence => 0,
            .sweep => @floatCast(0.5 * @sin(2.0 * std.math.pi * (100.0 * t + 1500.0 * t * t))),
            .noise => r.float(f32) * 2 - 1,
            .impulses => if (i % 997 == 0) 1.0 else if (i % 1301 == 7) -0.75 else 0.0,
            .square_clip => if (@sin(2.0 * std.math.pi * 440.0 * t) >= 0) 1.0 else -1.0,
            .loud => (r.float(f32) * 2 - 1) * 3000.0,
        };
    }
    return s;
}

// -----------------------------------------------------------------------------
// the port's result, in the shim's blob format

fn put64(blob: *std.ArrayList(u8), v: i64) !void {
    try blob.appendSlice(std.heap.c_allocator, std.mem.asBytes(&v));
}

/// `put_out` of `testing/harness/mtmd_audio_ref.cpp`.
fn putOut(blob: *std.ArrayList(u8), o: *const mtmd_audio.PreprocOut) !void {
    try put64(blob, @intCast(o.entries.items.len));
    for (o.entries.items) |*e| {
        try put64(blob, e.nx());
        try put64(blob, e.ny());
        try put64(blob, @intFromBool(e.isPlaceholder()));
        try put64(blob, @intCast(e.roBuf().len));
        try blob.appendSlice(std.heap.c_allocator, std.mem.sliceAsBytes(e.roBuf()));
    }
    try put64(blob, @intCast(o.samples.items.len));
    try blob.appendSlice(std.heap.c_allocator, std.mem.sliceAsBytes(o.samples.items));
    try put64(blob, @intFromBool(o.needsCompute()));
}

// The port's CPU scheduler, built as the shim builds its own.
var port_sched: ggml.backend.ggml_backend_sched_t = null;

fn portSched() ggml.backend.ggml_backend_sched_t {
    if (port_sched == null) {
        var cpu = reference.c("ggml_backend_init_by_type")(ggml.backend.GGML_BACKEND_DEVICE_TYPE_CPU, null);
        var buft = reference.c("ggml_backend_get_default_buffer_type")(cpu);
        port_sched = reference.c("ggml_backend_sched_new")(&cpu, &buft, 1, 8192, false, true);
    }
    return port_sched;
}

var n_cases: usize = 0;
var n_checks: usize = 0;
var n_fail: usize = 0;

fn fail(comptime fmt: []const u8, args: anytype) void {
    n_fail += 1;
    if (n_fail <= 40) std.debug.print("FAIL " ++ fmt ++ "\n", args);
}

/// Where two blobs first differ, as a float index past the headers.
fn compareBlobs(name: []const u8, len: usize, sig: Signal, ref: []const u8, port: []const u8) void {
    n_checks += ref.len / 4;
    if (std.mem.eql(u8, ref, port)) return;
    var i: usize = 0;
    while (i < @min(ref.len, port.len) and ref[i] == port[i]) i += 1;
    fail("{s} n={d} {s}: blobs differ at byte {d} (ref {d} bytes, port {d})", .{ name, len, @tagName(sig), i, ref.len, port.len });
    if (i + 4 <= @min(ref.len, port.len)) {
        const a = i & ~@as(usize, 3);
        const rv: f32 = @bitCast(std.mem.readInt(u32, ref[a..][0..4], .little));
        const pv: f32 = @bitCast(std.mem.readInt(u32, port[a..][0..4], .little));
        std.debug.print("     ref {e} ({x:0>8})  port {e} ({x:0>8})\n", .{ rv, @as(u32, @bitCast(rv)), pv, @as(u32, @bitCast(pv)) });
    }
}

fn runCase(cfg: *const Config, hp_port: *const mtmd_audio.deps.model.Hparams, hp_ref: ?*anyopaque, len: usize, sig: Signal) !void {
    n_cases += 1;
    const samples = try makeSignal(sig, len, cfg.sr, @as(u64, len) *% 2654435761 +% @backingInt(sig));
    defer std.heap.c_allocator.free(samples);

    log_ref.clearRetainingCapacity();
    log_port.clearRetainingCapacity();

    const n_threads: c_int = if (n_cases % 2 == 0) 4 else 1;

    // reference
    const r = if (cfg.kind == .chatterbox_ref)
        ref_audio_proc_new_flag(@backingInt(cfg.kind), hp_ref, @intFromBool(cfg.is_mtl), n_threads)
    else
        ref_audio_proc_new(@backingInt(cfg.kind), hp_ref, n_threads);
    defer ref_audio_proc_free(r);
    var blob: ?*anyopaque = null;
    var blob_len: usize = 0;
    const ok_ref = ref_audio_proc_run(r, samples.ptr, samples.len, &blob, &blob_len) != 0;
    defer std.c.free(blob);
    const ref_bytes = @as([*]const u8, @ptrCast(blob.?))[0..blob_len];

    // port
    var p = mtmd_audio.Preprocessor.init(cfg.kind, hp_port);
    p.is_mtl = cfg.is_mtl;
    p.mel_config.n_threads = n_threads;
    p.mel_config.sched = portSched();
    defer p.deinit();
    try p.initialize();
    var o = try p.preprocess(samples);
    defer o.deinit();
    var port_blob: std.ArrayList(u8) = .empty;
    defer port_blob.deinit(std.heap.c_allocator);
    try putOut(&port_blob, &o);
    const ok_port = try p.compute(&o);
    try putOut(&port_blob, &o);
    const port_bytes = port_blob.items;

    n_checks += 1;
    if (ok_ref != ok_port) fail("{s} n={d} {s}: ok ref={} port={}", .{ cfg.name, len, @tagName(sig), ok_ref, ok_port });
    compareBlobs(cfg.name, len, sig, ref_bytes, port_bytes);
    n_checks += 1;
    if (!std.mem.eql(u8, log_ref.items, log_port.items)) {
        fail("{s} n={d} {s}: logs differ", .{ cfg.name, len, @tagName(sig) });
        std.debug.print("     ref:  {s}\n     port: {s}\n", .{ log_ref.items, log_port.items });
    }
}

fn lengths(cfg: *const Config, quick: bool, out: *std.ArrayList(usize)) !void {
    const base = [_]usize{ 0, 1, 2, 5, 37, 159, 160, 161, 199, 200, 201, 255, 256, 257, 383, 384, 385, 400, 401, 511, 512, 513, 1000, 4801, 16000, 23999, 24001 };
    for (base) |l| try out.append(std.heap.c_allocator, l);
    if (cfg.n_fft > 0) {
        const nf: usize = @intCast(cfg.n_fft);
        for ([_]usize{ nf / 2 - 1, nf / 2, nf / 2 + 1, nf - 1, nf, nf + 1, 2 * nf + 3 }) |l| try out.append(std.heap.c_allocator, l);
    }
    const sr: usize = @intCast(cfg.sr);
    try out.append(std.heap.c_allocator, 3 * sr + 7);
    if (!quick) {
        try out.append(std.heap.c_allocator, 17 * sr + 123);
        if (cfg.chunk_samples > 0) {
            const cs = cfg.chunk_samples;
            for ([_]usize{ cs - 1, cs, cs + 1, 2 * cs - 1, 2 * cs, 2 * cs + 1 }) |l| try out.append(std.heap.c_allocator, l);
        }
        // past 30 s (pockettts truncates there) and past 60 s
        try out.append(std.heap.c_allocator, 31 * sr + 11);
        if (cfg.kind != .whisper and cfg.kind != .dots3note) try out.append(std.heap.c_allocator, 61 * sr + 5);
    }
}

fn parakeetTables(n_mel: c_int, n_fft: c_int, window: c_int) !struct { []f32, []f32 } {
    const bins: usize = @intCast(@divTrunc(n_fft, 2) + 1);
    const filt = try std.heap.c_allocator.alloc(f32, @as(usize, @intCast(n_mel)) * bins);
    var rng = std.Random.DefaultPrng.init(0x5eed);
    for (filt) |*v| v.* = if (rng.random().float(f32) < 0.7) 0.0 else rng.random().float(f32) * 0.01;
    const win = try std.heap.c_allocator.alloc(f32, @intCast(window));
    for (win, 0..) |*v, i| {
        const x = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(window));
        v.* = @floatCast(0.5 - 0.5 * @cos(2.0 * std.math.pi * x) + 0.001 * @as(f64, @floatFromInt(i % 3)));
    }
    return .{ filt, win };
}

fn runConfig(cfg: *const Config, quick: bool) !void {
    var hp: mtmd_audio.deps.model.Hparams = .{
        .n_mel_bins = cfg.n_mel,
        .audio_n_fft = cfg.n_fft,
        .audio_window_len = cfg.window,
        .audio_hop_len = cfg.hop,
        .audio_sample_rate = cfg.sr,
        .audio_chunk_len = cfg.chunk_len,
        .mimi_downsample = cfg.mimi_downsample,
    };
    const hp_ref = ref_audio_hparams_new();
    defer ref_audio_hparams_free(hp_ref);
    ref_audio_hparams_set(hp_ref, cfg.n_mel, cfg.n_fft, cfg.window, cfg.hop, cfg.sr, cfg.chunk_len, cfg.mimi_downsample);
    defer hp.audio_patch_sizes.deinit(std.heap.c_allocator);
    if (cfg.patches.len != 0) {
        try hp.audio_patch_sizes.appendSlice(std.heap.c_allocator, cfg.patches);
        ref_audio_hparams_set_patches(hp_ref, cfg.patches.ptr, cfg.patches.len);
    }
    var tables: ?struct { []f32, []f32 } = null;
    defer if (tables) |t| {
        std.heap.c_allocator.free(t[0]);
        std.heap.c_allocator.free(t[1]);
    };
    if (cfg.kind == .parakeet or cfg.kind == .nemotron_transcribe) {
        tables = try parakeetTables(cfg.n_mel, cfg.n_fft, cfg.window);
        try hp.mel_filters.appendSlice(std.heap.c_allocator, tables.?[0]);
        try hp.window.appendSlice(std.heap.c_allocator, tables.?[1]);
        ref_audio_hparams_set_parakeet(hp_ref, tables.?[0].ptr, tables.?[0].len, tables.?[1].ptr, tables.?[1].len);
    }
    defer {
        hp.mel_filters.deinit(std.heap.c_allocator);
        hp.window.deinit(std.heap.c_allocator);
    }

    var lens: std.ArrayList(usize) = .empty;
    defer lens.deinit(std.heap.c_allocator);
    try lengths(cfg, quick, &lens);
    const before = n_fail;
    for (lens.items) |len| {
        // the conformer and parakeet normalize per feature and need two
        // valid frames; upstream asserts (conformer) or divides by zero
        if (cfg.kind == .conformer and len < 2 * @as(usize, @intCast(cfg.hop))) continue;
        // qwen3tts reflects past its start below the pad (upstream reads out of bounds)
        if (cfg.kind == .qwen3tts_spk and len > 0 and len < @as(usize, @intCast(@divTrunc(cfg.n_fft - cfg.hop, 2))) + 1) continue;
        const sigs: []const Signal = if (len > 200000) &.{ .noise, .sweep } else &.{ .silence, .sweep, .noise, .impulses, .square_clip, .loud };
        for (sigs) |sig| try runCase(cfg, &hp, hp_ref, len, sig);
    }
    std.debug.print("{s:<22} {s}\n", .{ cfg.name, if (n_fail == before) "ok" else "FAIL" });
}

/// `mtmd_audio_log_mel_frame`: one log10-mel frame from `n_fft` samples, over
/// a cache built as the Voxtral Realtime stream builds it.
fn runMelFrame(n_fft: c_int, n_mel: c_int, sr: c_int) !void {
    const c_ref = ref_mel_frame_new(n_fft, n_fft, n_mel, sr);
    defer ref_mel_frame_free(c_ref);
    var cache: mtmd_audio.Cache = .{};
    defer cache.deinit();
    try cache.fillSinCosTable(@bitCast(n_fft));
    try cache.fillHannWindow(@bitCast(n_fft), true);
    try cache.fillMelFilterbankMatrix(n_mel, n_fft, sr, 0.0, -1.0, true, 1.0, false);

    const nm: usize = @intCast(n_mel);
    const a = try std.heap.c_allocator.alloc(f32, nm);
    defer std.heap.c_allocator.free(a);
    const b = try std.heap.c_allocator.alloc(f32, nm);
    defer std.heap.c_allocator.free(b);
    const before = n_fail;
    var seed: u64 = 1;
    for ([_]Signal{ .silence, .sweep, .noise, .impulses, .square_clip, .loud }) |sig| {
        for (0..16) |_| {
            seed += 1;
            n_cases += 1;
            const s = try makeSignal(sig, @intCast(n_fft), sr, seed);
            defer std.heap.c_allocator.free(s);
            ref_mel_frame_run(c_ref, s.ptr, n_fft, n_mel, a.ptr);
            try mtmd_audio.logMelFrame(&cache, s.ptr, n_fft, n_mel, b.ptr);
            n_checks += nm;
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b))) {
                fail("mel frame n_fft={d} n_mel={d} {s}: differs", .{ n_fft, n_mel, @tagName(sig) });
            }
        }
    }
    std.debug.print("mel frame {d:>4}/{d:<4}     {s}\n", .{ @as(u32, @intCast(n_fft)), @as(u32, @intCast(n_mel)), if (n_fail == before) "ok" else "FAIL" });
}

fn runIstft(n_fft: c_int, hop: c_int, n_frames: usize) !void {
    n_cases += 1;
    const s_ref = ref_istft_new(n_fft, hop);
    defer ref_istft_free(s_ref);
    var s_port = try mtmd_audio.StreamingIstft.init(n_fft, hop);
    defer s_port.deinit();

    const bins: usize = @intCast(@divTrunc(n_fft, 2) + 1);
    const spec = try std.heap.c_allocator.alloc(f32, bins * 2);
    defer std.heap.c_allocator.free(spec);
    const out_ref = try std.heap.c_allocator.alloc(f32, @intCast(n_fft * 4));
    defer std.heap.c_allocator.free(out_ref);
    var rng = std.Random.DefaultPrng.init(@intCast(n_fft * 31 + hop));
    const before = n_fail;

    for (0..2) |round| {
        for (0..n_frames) |f| {
            for (spec) |*v| v.* = (rng.random().float(f32) * 2 - 1) * @as(f32, @floatFromInt(f % 5 + 1));
            const n_ref = ref_istft_frame(s_ref, spec.ptr, out_ref.ptr);
            var o = try s_port.processFrame(spec.ptr);
            defer o.deinit(std.heap.c_allocator);
            n_checks += n_ref + 1;
            if (n_ref != o.items.len or !std.mem.eql(u8, std.mem.sliceAsBytes(out_ref[0..n_ref]), std.mem.sliceAsBytes(o.items))) {
                fail("istft n_fft={d} hop={d} round {d} frame {d}: differs (ref {d} samples, port {d})", .{ n_fft, hop, round, f, n_ref, o.items.len });
            }
        }
        const n_ref = ref_istft_flush(s_ref, out_ref.ptr);
        var o = try s_port.flush();
        defer o.deinit(std.heap.c_allocator);
        n_checks += n_ref + 1;
        if (n_ref != o.items.len or !std.mem.eql(u8, std.mem.sliceAsBytes(out_ref[0..n_ref]), std.mem.sliceAsBytes(o.items))) {
            fail("istft n_fft={d} hop={d} round {d}: flush differs", .{ n_fft, hop, round });
        }
        // mid-stream reset after the first round: frames then flush again
        ref_istft_reset(s_ref);
        s_port.reset();
    }
    std.debug.print("istft {d:>5}/{d:<4}         {s}\n", .{ @as(u32, @intCast(n_fft)), @as(u32, @intCast(hop)), if (n_fail == before) "ok" else "FAIL" });
}

/// `mtmd_audio_embd_pad_rows` (v1.1.1): the audio rows of a deepstack
/// omni model widened to the vision rows, zeros after each.
fn runPadRows(n_tokens: usize, n_embd_row: usize, n_embd_out: usize) !void {
    n_cases += 1;
    const out_ref = try std.heap.c_allocator.alloc(f32, n_tokens * n_embd_out);
    defer std.heap.c_allocator.free(out_ref);
    var port: std.ArrayList(f32) = .empty;
    defer port.deinit(std.heap.c_allocator);
    var rng = std.Random.DefaultPrng.init(n_tokens * 131 + n_embd_row * 7 + n_embd_out);
    for (0..n_tokens * n_embd_row) |i| {
        const v = rng.random().float(f32) * 2 - 1;
        out_ref[i] = v;
        try port.append(std.heap.c_allocator, v);
    }
    // what the slots past the rows held before, on both sides: the padding
    // must overwrite it
    for (out_ref[n_tokens * n_embd_row ..]) |*v| v.* = std.math.nan(f32);
    try port.ensureTotalCapacity(std.heap.c_allocator, n_tokens * n_embd_out);
    for (port.allocatedSlice()[port.items.len..]) |*v| v.* = std.math.nan(f32);
    ref_audio_embd_pad_rows(out_ref.ptr, n_tokens, n_embd_row, n_embd_out);
    try mtmd_audio.embdPadRows(&port, n_tokens, n_embd_row, n_embd_out);
    n_checks += out_ref.len + 1;
    const ok = port.items.len == out_ref.len and std.mem.eql(u8, std.mem.sliceAsBytes(out_ref), std.mem.sliceAsBytes(port.items));
    if (!ok) fail("pad rows {d}x{d}->{d}: differs", .{ n_tokens, n_embd_row, n_embd_out });
    std.debug.print("pad rows {d:>3}x{d:<3}->{d:<5} {s}\n", .{ n_tokens, n_embd_row, n_embd_out, if (ok) "ok" else "FAIL" });
}

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var quick = false;
    var filter: ?[]const u8 = null;
    for (args[1..]) |a| {
        if (std.mem.eql(u8, a, "--quick")) quick = true else filter = a;
    }

    ref_audio_set_log(logRef, null);
    mtmd_audio.deps.impl.g_logger_state.log_callback = logPort;

    for (&configs) |*cfg| {
        if (filter) |f| if (std.mem.indexOf(u8, cfg.name, f) == null) continue;
        try runConfig(cfg, quick);
    }
    if (filter == null or std.mem.indexOf(u8, "mel frame", filter.?) != null) {
        for ([_][3]c_int{ .{ 400, 128, 16000 }, .{ 400, 32, 16000 }, .{ 512, 80, 24000 } }) |m| try runMelFrame(m[0], m[1], m[2]);
    }
    if (filter == null or std.mem.indexOf(u8, "istft", filter.?) != null) {
        for ([_][2]c_int{ .{ 16, 4 }, .{ 20, 5 }, .{ 100, 25 }, .{ 1024, 256 }, .{ 1920, 480 }, .{ 30, 30 }, .{ 25, 7 } }) |cf| try runIstft(cf[0], cf[1], 40);
    }

    if (filter == null or std.mem.indexOf(u8, "pad rows", filter.?) != null) {
        for ([_][3]usize{ .{ 0, 4, 8 }, .{ 1, 2, 8 }, .{ 3, 4, 4 }, .{ 5, 3, 12 }, .{ 13, 256, 512 }, .{ 7, 64, 256 } }) |pr| try runPadRows(pr[0], pr[1], pr[2]);
    }

    if (n_fail != 0) {
        std.debug.print("FAIL: {d} of {d} checks over {d} cases differ\n", .{ n_fail, n_checks, n_cases });
        return 1;
    }
    std.debug.print("PASS: {d} cases, {d} checks identical on bits\n", .{ n_cases, n_checks });
    return 0;
}
