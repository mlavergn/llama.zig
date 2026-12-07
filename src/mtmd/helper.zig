//! libmtmd's helpers: loading a bitmap from a file or buffer, evaluating
//! chunks into a llama context, and the helpers' own logger.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/mtmd-helper.cpp` and
//! `llama.cpp/tools/mtmd/mtmd-helper-common.h`, plus the C types of
//! `llama.cpp/tools/mtmd/mtmd-helper.h`, at v1.1.0 (`171527522`). Each
//! declaration names what it ports and the line it began at.
//!
//! # The build ported
//!
//! The reference builds without `MTMD_VIDEO`, as `llama.cpp.zmake` does, so
//! there is no built-in video decoder (`mtmd-helper-video-ffmpeg.cpp`, which
//! runs ffmpeg/ffprobe, is not compiled): a video, or a webp image, decodes
//! only through an application's `mtmd_helper_video_decoder`. The vendored
//! decoders upstream compiles into this file -- stb_image, miniaudio, the
//! SHA-256 of `vendor/hash` -- are `vendor/` and `std.crypto`.

const std = @import("std");
const mod = @import("module.zig");
const llama = @import("llama");
const stdlib = @import("stdlib");
const builtin = @import("builtin");

const is_windows = builtin.os.tag == .windows;
const win32 = struct {
    extern "kernel32" fn MultiByteToWideChar(code_page: c_uint, flags: u32, mbs: [*]const u8, mbs_len: c_int, wcs: ?[*]u16, wcs_len: c_int) callconv(.winapi) c_int;
};

const seek_set: c_int = 0;
const seek_end: c_int = 2;

// -----------------------------------------------------------------------------
// mtmd-helper.h

/// Ports `mtmd_helper_bitmap_wrapper` (mtmd-helper.h:78 @171527522).
pub const BitmapWrapper = extern struct {
    bitmap: ?*mod.mtmd.Bitmap,
    video_ctx: ?*anyopaque,
};

/// Ports `mtmd_helper_embd_batch` (mtmd-helper.h:187 @171527522): one decoded sub-batch of embeddings, passed to
/// `mtmd_helper_post_decode_callback`.
pub const EmbdBatchView = extern struct {
    n_tokens: i32,
    embd: ?[*]const f32, // [n_tokens, n_embd]
    n_embd: i32,
    pos: ?[*]const llama.impl.llama_c.llama_pos, // [n_pos, n_tokens], section-major
    n_pos: i32, // 4 for M-RoPE models, 1 otherwise
    seq_id: llama.impl.llama_c.llama_seq_id,
};

/// Ports `mtmd_helper_post_decode_callback` (mtmd-helper.h:196 @171527522):
/// it takes the sub-batch's view, not a `llama_batch`.
pub const PostDecodeCallback = ?*const fn (?*const EmbdBatchView, ?*anyopaque) callconv(.c) i32;

/// Ports `mtmd_helper_video_info` (mtmd-helper.h:221 @171527522).
pub const VideoInfo = extern struct {
    width: u32,
    height: u32,
    fps: f32,
    n_frames: i32,
};

/// Ports `mtmd_helper_video_stream_info` (mtmd-helper.h:26 @171527522):
/// what a video decoder reports when it opens a video.
pub const VideoStreamInfo = extern struct {
    width: u32, // as displayed (rotation and pixel aspect ratio applied)
    height: u32,
    fps: f32,
    n_frames: i32, // -1 if unknown
    duration: f32, // in seconds, -1 if unknown
};

/// Ports `mtmd_helper_video_decoder` (mtmd-helper.h:36 @171527522): an
/// application's video decoder. Call order: open, start, read_audio,
/// read_frame..., close.
pub const VideoDecoder = extern struct {
    // path and/or buf is set; buf is only valid during the call
    // returns the decoder state, NULL on failure
    open: ?*const fn (user_data: ?*anyopaque, path: ?[*:0]const u8, buf: ?[*]const u8, len: usize, info: *VideoStreamInfo) callconv(.c) ?*anyopaque,
    // optional: called once with the size read_frame() will ask for
    // if fps > 0, a decoder that resamples to fps itself sets *fps_picked; otherwise the helper picks frames by index
    start: ?*const fn (state: ?*anyopaque, width: u32, height: u32, fps: f32, fps_picked: *bool) callconv(.c) bool,
    // next frame in presentation order, as RGB24 scaled to width x height (same on every call)
    // rgb == NULL skips the frame; returns false at the end of the stream or on error
    read_frame: ?*const fn (state: ?*anyopaque, rgb: ?[*]u8, width: u32, height: u32) callconv(.c) bool,
    // optional: the soundtrack as mono F32 PCM at sample_rate, starting at the first video frame
    // the samples are valid until the next call to the decoder; NULL if there is no soundtrack
    read_audio: ?*const fn (state: ?*anyopaque, sample_rate: c_int, n_samples: *usize) callconv(.c) ?[*]const f32,
    close: ?*const fn (state: ?*anyopaque) callconv(.c) void,
    user_data: ?*anyopaque,
};

/// Ports `mtmd_helper_video_init_params` (mtmd-helper.h:54 @171527522).
pub const VideoInitParams = extern struct {
    fps_target: f32, // desired output fps; <= 0 means use the video's native fps, defaulted to 4.0f
    ffmpeg_bin_dir: ?[*:0]const u8, // directory containing ffmpeg/ffprobe binaries; NULL means search PATH
    timestamp_interval_ms: i64, // interval for adding timestamp as text chunk (example: "[10m50.5s]"); <= 0 means no timestamp, defaulted to 5000ms
    no_soundtrack: bool, // frames only, also for models that hear the soundtrack of a video (LFM3-Omni)
    decoder: ?*const VideoDecoder, // NULL means ffmpeg (requires MTMD_VIDEO)
};

/// Ports `mtmd_helper_media_type` (mtmd-helper.h:110 @171527522).
pub const MediaType = enum(c_int) { unknown, image, audio, video };

/// Ports `mtmd_helper_media_meta` (mtmd-helper.h:117 @171527522).
pub const MediaMeta = extern struct {
    type: MediaType,
    width: u32, // image, video (frame size)
    height: u32,
    sample_rate: i32, // audio, at the source rate
    duration: f32, // audio, video: in seconds, -1 if unknown
    n_frames: i32, // video: -1 if unknown
};

/// Ports `mtmd_helper_cap` (mtmd-helper.h:253 @171527522).
pub const Cap = extern struct {
    chat: bool, // false for tts-only models (no chat template) and realtime transcription models (token delay)

    // input capabilities
    vision: bool,
    audio: bool,
    video: bool, // built-in decoder only (MTMD_VIDEO), a custom decoder is not counted

    // realtime capabilities
    audio_stream: bool, // realtime transcription, see mtmd_audio_stream_init()
    audio_duplex: bool, // full duplex (e.g. Hibiki): the model speaks while it listens, see the moshi pipeline of mtmd_helper_gen_audio

    // output capabilities
    text_gen: bool, // false for an audio-only model (tts-only, no chat template)
    audio_gen: bool,
    audio_gen_spk_ref: bool, // accepts a speaker reference audio for voice cloning
};

/// Ports `mtmd_helper_init_opt` (mtmd-helper.h:66 @171527522): the options
/// of `mtmd_helper_bitmap_init_from_*()`.
pub const InitOpt = extern struct {
    video_params: VideoInitParams,
};

// -----------------------------------------------------------------------------
// mtmd-helper-common.h: logging

fn defaultCallback(level: llama.impl.llama_c.enum_ggml_log_level, text: [*c]const u8, user_data: ?*anyopaque) callconv(.c) void {
    _ = level;
    _ = user_data;
    const f = stdlib.stdio.cStream(.stderr);
    _ = stdlib.libc.fputs(text, f);
    _ = stdlib.libc.fflush(f);
}

/// Ports `mtmd_helper_logger` (mtmd-helper-common.h:21 @171527522): the
/// helpers' logger, separate from libmtmd's.
pub const Logger = struct {
    default_callback: llama.impl.llama_c.ggml_log_callback = defaultCallback,
    log_callback: llama.impl.llama_c.ggml_log_callback = defaultCallback,
    log_callback_user_data: ?*anyopaque = null,

    /// `log` (mtmd-helper-common.h:52 @171527522): format into 128 bytes,
    /// or a heap buffer when that is too short.
    pub fn log(self: *const Logger, level: llama.impl.llama_c.enum_ggml_log_level, comptime fmt: [*:0]const u8, args: anytype) void {
        var buffer: [128]u8 = undefined;
        const len = @call(.auto, stdlib.libc.snprintf, .{ &buffer, buffer.len, fmt } ++ args);
        const cb = self.log_callback orelse return;
        if (len < 128) {
            cb(level, @ptrCast(&buffer), self.log_callback_user_data);
        } else {
            const n: usize = @intCast(len);
            const buffer2 = std.heap.c_allocator.alloc(u8, n + 1) catch return;
            defer std.heap.c_allocator.free(buffer2);
            @memset(buffer2, 0);
            _ = @call(.auto, stdlib.libc.snprintf, .{ buffer2.ptr, n + 1, fmt } ++ args);
            buffer2[n] = 0;
            cb(level, @ptrCast(buffer2.ptr), self.log_callback_user_data);
        }
    }
};

/// `g_logger` (mtmd-helper-common.h:61 @171527522): one instance for both
/// helper translation units.
pub var g_logger: Logger = .{};

pub fn logDbg(comptime fmt: [*:0]const u8, args: anytype) void {
    g_logger.log(llama.impl.llama_c.GGML_LOG_LEVEL_DEBUG, fmt, args);
}
pub fn logInf(comptime fmt: [*:0]const u8, args: anytype) void {
    g_logger.log(llama.impl.llama_c.GGML_LOG_LEVEL_INFO, fmt, args);
}
pub fn logWrn(comptime fmt: [*:0]const u8, args: anytype) void {
    g_logger.log(llama.impl.llama_c.GGML_LOG_LEVEL_WARN, fmt, args);
}
pub fn logErr(comptime fmt: [*:0]const u8, args: anytype) void {
    g_logger.log(llama.impl.llama_c.GGML_LOG_LEVEL_ERROR, fmt, args);
}

// -----------------------------------------------------------------------------
// mtmd-helper-common.h: the embedding batch

/// Ports `decode_embd_batch` (mtmd-helper-common.h:83 @171527522): precomputed
/// embeddings and their positions, rendered into a `llama_batch_ext` one
/// sub-batch at a time.
pub const EmbdBatch = struct {
    n_pos_per_embd: c_int,
    n_mmproj_embd: c_int,
    n_tokens: i32,
    embd: ?[*]const f32, // [n_tokens, n_mmproj_embd], not owned
    pos: std.ArrayList(llama.impl.llama_c.llama_pos) = .empty, // [n_pos_per_embd, n_tokens], section-major
    pos_view: std.ArrayList(llama.impl.llama_c.llama_pos) = .empty, // sliced positions of the last get_view()
    logits: std.ArrayList(i8) = .empty,
    seq_id: llama.impl.llama_c.llama_seq_id = 0,

    batch: ?*llama.impl.llama_c.struct_llama_batch_ext = null, // rendered sub-batch, see render()

    /// The constructor `decode_embd_batch` (mtmd-helper-common.h:95 @171527522).
    /// Heap-allocated, as the callers hold it by pointer.
    pub fn create(embd: ?[*]const f32, n_tokens: i32, n_pos_per_embd: c_int, n_mmproj_embd: c_int) *EmbdBatch {
        mod.impl.ggmlAssert(n_tokens > 0 and n_pos_per_embd > 0 and n_mmproj_embd > 0, "mtmd-helper-common.h", 97, "n_tokens > 0 && n_pos_per_embd > 0 && n_mmproj_embd > 0");
        const self = std.heap.c_allocator.create(EmbdBatch) catch oom();
        self.* = .{ .n_pos_per_embd = n_pos_per_embd, .n_mmproj_embd = n_mmproj_embd, .n_tokens = n_tokens, .embd = embd };
        const n: usize = @intCast(n_tokens);
        resizeZero(llama.impl.llama_c.llama_pos, &self.pos, n * @as(usize, @intCast(n_pos_per_embd)));
        resizeZero(i8, &self.logits, n);
        return self;
    }

    /// The destructor: `batch`'s `llama_batch_ext_ptr` frees it.
    pub fn destroy(self: *EmbdBatch) void {
        if (self.batch) |b| llama.api.batch.llama_batch_ext_free(b);
        self.pos.deinit(std.heap.c_allocator);
        self.pos_view.deinit(std.heap.c_allocator);
        self.logits.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    /// `set_position_normal` (mtmd-helper-common.h:102 @171527522).
    pub fn setPositionNormal(self: *EmbdBatch, pos_0: llama.impl.llama_c.llama_pos, seq_id: llama.impl.llama_c.llama_seq_id) void {
        self.seq_id = seq_id;
        var i: i32 = 0;
        while (i < self.n_tokens) : (i += 1) {
            self.pos.items[@intCast(i)] = pos_0 +% i;
        }
    }

    /// `set_position_mrope_2d` (mtmd-helper-common.h:110 @171527522): M-RoPE
    /// for image.
    pub fn setPositionMrope2d(self: *EmbdBatch, rel_pos: []const mod.mtmd.DecoderPos, seq_id: llama.impl.llama_c.llama_seq_id) void {
        mod.impl.ggmlAssert(self.n_pos_per_embd == 4, "mtmd-helper-common.h", 111, "n_pos_per_embd == 4");
        mod.impl.ggmlAssert(rel_pos.len != 0 and @as(i32, @truncate(@as(isize, @intCast(rel_pos.len)))) == self.n_tokens, "mtmd-helper-common.h", 112, "!rel_pos.empty() && (int32_t)rel_pos.size() == n_tokens");
        self.seq_id = seq_id;
        const n: usize = @intCast(self.n_tokens);
        for (0..n) |idx| {
            self.pos.items[idx] = @bitCast(rel_pos[idx].t);
            self.pos.items[idx + n] = @bitCast(rel_pos[idx].y);
            self.pos.items[idx + n * 2] = @bitCast(rel_pos[idx].x);
            self.pos.items[idx + n * 3] = @bitCast(rel_pos[idx].z);
        }
    }

    /// `set_position_mrope_1d` (mtmd-helper-common.h:125 @171527522): M-RoPE
    /// for audio.
    pub fn setPositionMrope1d(self: *EmbdBatch, pos_0: llama.impl.llama_c.llama_pos, seq_id: llama.impl.llama_c.llama_seq_id) void {
        mod.impl.ggmlAssert(self.n_pos_per_embd == 4, "mtmd-helper-common.h", 126, "n_pos_per_embd == 4");
        self.seq_id = seq_id;
        const n: usize = @intCast(self.n_tokens);
        for (0..n) |idx| {
            const p = pos_0 +% @as(i32, @intCast(idx));
            self.pos.items[idx] = p;
            self.pos.items[idx + n] = p;
            self.pos.items[idx + n * 2] = p;
            self.pos.items[idx + n * 3] = p;
        }
    }

    /// `get_view` (mtmd-helper-common.h:139 @171527522): describes the
    /// entries `[offset, offset + n)` with section-major positions, copied
    /// into `pos_view`; valid until the next call.
    pub fn getView(self: *EmbdBatch, offset: c_int, n: c_int) EmbdBatchView {
        mod.impl.ggmlAssert(offset >= 0 and n > 0 and offset + n <= self.n_tokens, "mtmd-helper-common.h", 140, "offset >= 0 && n > 0 && offset + n <= n_tokens");
        const off: usize = @intCast(offset);
        const nn: usize = @intCast(n);
        self.pos_view.clearRetainingCapacity();
        self.pos_view.ensureTotalCapacity(std.heap.c_allocator, nn * @as(usize, @intCast(self.n_pos_per_embd))) catch oom();
        var j: usize = 0;
        while (j < @as(usize, @intCast(self.n_pos_per_embd))) : (j += 1) {
            const src = j * @as(usize, @intCast(self.n_tokens)) + off;
            self.pos_view.appendSliceAssumeCapacity(self.pos.items[src..][0..nn]);
        }
        return .{
            .n_tokens = n,
            .embd = if (self.embd) |e| e + off * @as(usize, @intCast(self.n_mmproj_embd)) else null,
            .n_embd = self.n_mmproj_embd,
            .pos = self.pos_view.items.ptr,
            .n_pos = self.n_pos_per_embd,
            .seq_id = self.seq_id,
        };
    }

    /// `render` (mtmd-helper-common.h:158 @171527522): the entries
    /// `[offset, offset + n)` as a batch this object owns, ready for
    /// `llama_process`.
    pub fn render(self: *EmbdBatch, lctx: ?*llama.impl.llama_c.struct_llama_context, offset: c_int, n: c_int) ?*llama.impl.llama_c.struct_llama_batch_ext {
        mod.impl.ggmlAssert(offset >= 0 and n > 0 and offset + n <= self.n_tokens, "mtmd-helper-common.h", 159, "offset >= 0 && n > 0 && offset + n <= n_tokens");
        if (self.batch == null) {
            self.batch = llama.api.batch.llama_batch_ext_init(lctx);
        }
        llama.api.batch.llama_batch_ext_clear(self.batch);
        const n_tokens: usize = @intCast(self.n_tokens);
        var i: usize = @intCast(offset);
        while (i < @as(usize, @intCast(offset + n))) : (i += 1) {
            const e: llama.impl.llama_c.struct_llama_embd = .{
                .data = if (self.embd) |p| p + i * @as(usize, @intCast(self.n_mmproj_embd)) else null,
                .n_rows = 1,
                .n_embd = @intCast(self.n_mmproj_embd),
            };
            const idx = llama.api.batch.llama_batch_ext_add_embd(self.batch, self.seq_id, e);
            mod.impl.ggmlAssert(idx >= 0, "mtmd-helper-common.h", 167, "idx >= 0");

            var p = [_]llama.impl.llama_c.llama_pos{ 0, 0, 0, 0 }; // GGML_MROPE_SECTIONS
            var j: usize = 0;
            while (j < @as(usize, @intCast(self.n_pos_per_embd))) : (j += 1) {
                p[j] = self.pos.items[j * n_tokens + i];
            }
            _ = llama.api.batch.llama_batch_ext_set_pos(self.batch, idx, &p);

            if (self.logits.items[i] != 0) {
                _ = llama.api.batch.llama_batch_ext_set_output_logits(self.batch, idx, true);
            }
        }
        return self.batch;
    }
};

fn oom() noreturn {
    mod.impl.abortUncaught("std::bad_alloc", "std::bad_alloc");
}

fn resizeZero(comptime T: type, list: *std.ArrayList(T), n: usize) void {
    const old = list.items.len;
    list.resize(std.heap.c_allocator, n) catch oom();
    if (n > old) @memset(list.items[old..], std.mem.zeroes(T));
}

// -----------------------------------------------------------------------------
// mtmd-helper.cpp

/// Ports `mtmd_helper_log_set` (mtmd-helper.cpp:49 @171527522): the
/// helpers' logger and libmtmd's together.
pub fn mtmd_helper_log_set(log_callback_in: llama.impl.llama_c.ggml_log_callback, user_data: ?*anyopaque) callconv(.c) void {
    const log_callback = log_callback_in orelse g_logger.default_callback;
    g_logger.log_callback = log_callback;
    g_logger.log_callback_user_data = user_data;
    mod.mtmd.mtmd_log_set(log_callback, user_data);
}

/// Ports `mtmd_helper_get_n_tokens` (mtmd-helper.cpp:62 @171527522).
pub fn mtmd_helper_get_n_tokens(chunks: *const mod.mtmd.InputChunks) callconv(.c) usize {
    var n_tokens: usize = 0;
    var i: usize = 0;
    while (i < mod.mtmd.mtmd_input_chunks_size(chunks)) : (i += 1) {
        const chunk = mod.mtmd.mtmd_input_chunks_get(chunks, i).?;
        n_tokens +%= mod.mtmd.mtmd_input_chunk_get_n_tokens(chunk);
    }
    return n_tokens;
}

/// Ports `mtmd_helper_get_n_pos` (mtmd-helper.cpp:71 @171527522).
pub fn mtmd_helper_get_n_pos(chunks: *const mod.mtmd.InputChunks) callconv(.c) llama.impl.llama_c.llama_pos {
    var n_pos: llama.impl.llama_c.llama_pos = 0;
    var i: usize = 0;
    while (i < mod.mtmd.mtmd_input_chunks_size(chunks)) : (i += 1) {
        const chunk = mod.mtmd.mtmd_input_chunks_get(chunks, i).?;
        n_pos +%= mod.mtmd.mtmd_input_chunk_get_n_pos(chunk);
    }
    return n_pos;
}

/// Ports `mtmd_helper_image_get_decoder_pos` (mtmd-helper.cpp:80 @171527522).
pub fn mtmd_helper_image_get_decoder_pos(chunks: *const mod.mtmd.ImageTokens, pos_0: llama.impl.llama_c.llama_pos, out_pos: [*]mod.mtmd.DecoderPos) callconv(.c) void {
    const n_tokens = mod.mtmd.mtmd_image_tokens_get_n_tokens(chunks);
    for (0..n_tokens) |i| out_pos[i] = mod.mtmd.mtmd_image_tokens_get_decoder_pos(chunks, pos_0, i);
}

/// Ports `mtmd_helper_decode_image_chunk` (mtmd-helper.cpp:111 @171527522):
/// decodes media embeddings already computed, in batches of `n_batch`.
/// `scope_non_causal` (mtmd-helper.cpp:88 @171527522) is the `defer`.
pub fn mtmd_helper_decode_image_chunk(
    ctx: *mod.mtmd.Context,
    lctx: ?*llama.impl.llama_c.struct_llama_context,
    chunk: *const mod.mtmd.InputChunk,
    encoded_embd: ?[*]f32,
    n_past_in: llama.impl.llama_c.llama_pos,
    seq_id: llama.impl.llama_c.llama_seq_id,
    n_batch: i32,
    new_n_past: *llama.impl.llama_c.llama_pos,
    callback: PostDecodeCallback,
    user_data: ?*anyopaque,
) callconv(.c) i32 {
    var n_past = n_past_in;
    mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper.cpp", 122, "n_batch > 0");
    const chunk_type = mod.mtmd.mtmd_input_chunk_get_type(chunk);
    const name: [*:0]const u8 = if (chunk_type == .image) "image" else "audio";
    if (chunk_type == .text) {
        logErr("failed to decode chunk: input chunk not of image/audio type\n", .{});
        return -1;
    }

    const model = llama.api.context.llama_get_model(lctx);
    const n_mmproj_embd = llama.api.model.llama_model_n_embd_inp(model);
    const n_pos_per_embd: c_int = if (mod.mtmd.mtmd_decode_use_mrope(ctx)) 4 else 1;

    const n_tokens: i32 = @truncate(@as(isize, @bitCast(mod.mtmd.mtmd_input_chunk_get_n_tokens(chunk))));
    var i_batch: i32 = 0;
    const n_img_batches: i32 = @divTrunc(n_tokens + n_batch - 1, n_batch);
    const batch_embd = EmbdBatch.create(encoded_embd, n_tokens, n_pos_per_embd, n_mmproj_embd);
    defer batch_embd.destroy();

    if (mod.mtmd.mtmd_decode_use_mrope(ctx)) {
        if (chunk_type == .image) {
            const image_tokens = mod.mtmd.mtmd_input_chunk_get_tokens_image(chunk) orelse {
                logErr("failed to decode chunk: image tokens are null\n", .{});
                return -1;
            };
            const n_img_tokens = mod.mtmd.mtmd_image_tokens_get_n_tokens(image_tokens);
            const rel_pos = std.heap.c_allocator.alloc(mod.mtmd.DecoderPos, n_img_tokens) catch oom();
            defer std.heap.c_allocator.free(rel_pos);
            @memset(rel_pos, std.mem.zeroes(mod.mtmd.DecoderPos));
            mtmd_helper_image_get_decoder_pos(image_tokens, n_past, rel_pos.ptr);
            batch_embd.setPositionMrope2d(rel_pos, seq_id);
        } else if (chunk_type == .audio) {
            batch_embd.setPositionMrope1d(n_past, seq_id);
        } else {
            mod.impl.abort("mtmd-helper.cpp", 153, "invalid chunk type for M-RoPE");
        }
    } else {
        batch_embd.setPositionNormal(n_past, seq_id);
    }

    const use_non_causal = mod.mtmd.mtmd_decode_use_non_causal(ctx, chunk);
    // TODO @ngxson : need to make sure only one image is processed at a time, and n_ubatch must be enough to hold the image
    if (use_non_causal) llama.api.context.llama_set_causal_attn(lctx, false);
    defer if (use_non_causal) llama.api.context.llama_set_causal_attn(lctx, true);

    while (i_batch < n_img_batches) { // split into batches
        const pos_offset = i_batch * n_batch;
        const n_tokens_batch = @min(n_batch, n_tokens - pos_offset);

        logInf("decoding %s batch %d/%d, n_tokens_batch = %d\n", .{ name, i_batch + 1, n_img_batches, n_tokens_batch });

        const t1 = llama.impl.llama_c.ggml_time_ms();
        var ret = llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch_embd.render(lctx, pos_offset, n_tokens_batch));
        if (ret != 0) {
            logErr("failed to decode %s\n", .{name});
            return ret;
        }

        if (callback) |cb| {
            const view = batch_embd.getView(pos_offset, n_tokens_batch);
            ret = cb(&view, user_data);
            if (ret != 0) {
                logErr("post-decode callback failed\n", .{});
                return ret;
            }
        }

        logInf("%s decoded (batch %d/%d) in %lld ms\n", .{ name, i_batch + 1, n_img_batches, @as(c_longlong, llama.impl.llama_c.ggml_time_ms() - t1) });

        i_batch += 1;
    }

    n_past +%= mod.mtmd.mtmd_input_chunk_get_n_pos(chunk);
    new_n_past.* = n_past;

    return 0;
}

/// Ports `mtmd_helper_eval_chunk_single` (mtmd-helper.cpp:195 @171527522):
/// a text chunk goes through a `llama_batch_ext`.
pub fn mtmd_helper_eval_chunk_single(
    ctx: *mod.mtmd.Context,
    lctx: ?*llama.impl.llama_c.struct_llama_context,
    chunk: *const mod.mtmd.InputChunk,
    n_past_in: llama.impl.llama_c.llama_pos,
    seq_id: llama.impl.llama_c.llama_seq_id,
    n_batch: i32,
    logits_last: bool,
    new_n_past: *llama.impl.llama_c.llama_pos,
) callconv(.c) i32 {
    var n_past = n_past_in;
    mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper.cpp", 203, "n_batch > 0");
    var ret: i32 = undefined;
    const chunk_type = mod.mtmd.mtmd_input_chunk_get_type(chunk);

    if (chunk_type == .text) {
        var n_tokens: usize = 0;
        const tokens = mod.mtmd.mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);
        // LOG_INF("decoding text chunk, n_tokens = %zu\n", n_tokens);
        const text_batch = llama.api.batch.llama_batch_ext_init(lctx);
        defer llama.api.batch.llama_batch_ext_free(text_batch);
        var i: usize = 0;
        while (i < n_tokens) { // split into batches
            llama.api.batch.llama_batch_ext_clear(text_batch);
            var n_added: i32 = 0;
            var idx: i32 = -1;
            while (i < n_tokens and n_added < n_batch) : (i += 1) {
                idx = llama.api.batch.llama_batch_ext_add_token(text_batch, seq_id, tokens.?[i]);
                mod.impl.ggmlAssert(idx >= 0, "mtmd-helper.cpp", 219, "idx >= 0");
                const pos: llama.impl.llama_c.llama_pos = n_past;
                n_past +%= 1;
                _ = llama.api.batch.llama_batch_ext_set_pos(text_batch, idx, &pos);
                n_added += 1;
            }
            const is_last_token = (i == n_tokens);
            if (logits_last and is_last_token) {
                _ = llama.api.batch.llama_batch_ext_set_output_logits(text_batch, idx, true);
            }
            ret = llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, text_batch);
            if (ret != 0) {
                logErr("failed to decode text\n", .{});
                return ret;
            }
            new_n_past.* +%= n_added;
        }
    } else if (chunk_type == .image or chunk_type == .audio) {
        const name: [*:0]const u8 = if (chunk_type == .image) "image" else "audio";
        const t0 = llama.impl.llama_c.ggml_time_ms();

        logInf("encoding %s slice...\n", .{name});

        ret = mod.mtmd.mtmd_encode_chunk(ctx, chunk);
        if (ret != 0) {
            logErr("failed to encode %s slice\n", .{name});
            return ret;
        }

        logInf("%s slice encoded in %lld ms\n", .{ name, @as(c_longlong, llama.impl.llama_c.ggml_time_ms() - t0) });

        const embd = mod.mtmd.mtmd_get_output_embd(ctx);
        ret = mtmd_helper_decode_image_chunk(ctx, lctx, chunk, embd, n_past, seq_id, n_batch, new_n_past, null, null);
        if (ret != 0) {
            logErr("failed to decode %s\n", .{name});
            return ret;
        }
    } else {
        mod.impl.abort("mtmd-helper.cpp", 257, "chunk type not supported");
    }

    return 0;
}

/// Ports `mtmd_helper_eval_chunks` (mtmd-helper.cpp:263 @171527522).
pub fn mtmd_helper_eval_chunks(
    ctx: *mod.mtmd.Context,
    lctx: ?*llama.impl.llama_c.struct_llama_context,
    chunks: *const mod.mtmd.InputChunks,
    n_past_in: llama.impl.llama_c.llama_pos,
    seq_id: llama.impl.llama_c.llama_seq_id,
    n_batch: i32,
    logits_last: bool,
    new_n_past: *llama.impl.llama_c.llama_pos,
) callconv(.c) i32 {
    var n_past = n_past_in;
    const n_chunks = mod.mtmd.mtmd_input_chunks_size(chunks);
    if (n_chunks == 0) {
        logWrn("no chunks to eval\n", .{});
        return 0;
    }

    for (0..n_chunks) |i| {
        const chunk_logits_last = (i == n_chunks - 1) and logits_last;
        const chunk = mod.mtmd.mtmd_input_chunks_get(chunks, i).?;

        const res = mtmd_helper_eval_chunk_single(ctx, lctx, chunk, n_past, seq_id, n_batch, chunk_logits_last, &n_past);
        if (res != 0) {
            logErr("failed to eval chunk %zu\n", .{i});
            return res;
        }
        new_n_past.* = n_past;
    }

    return 0;
}

/// Ports `is_audio_file` (mtmd-helper.cpp:294 @171527522), a member of `audio_helpers`.
fn isAudioFile(buf: []const u8) bool {
    if (buf.len < 12) return false;

    // RIFF ref: https://en.wikipedia.org/wiki/Resource_Interchange_File_Format
    // WAV ref: https://www.mmsp.ece.mcgill.ca/Documents/AudioFormats/WAVE/WAVE.html
    const is_wav = std.mem.eql(u8, buf[0..4], "RIFF") and std.mem.eql(u8, buf[8..12], "WAVE");
    const is_mp3 = buf.len >= 3 and (std.mem.eql(u8, buf[0..3], "ID3") or
        // Check for MPEG sync word (simplified check)
        (buf[0] == 0xFF and (buf[1] & 0xE0) == 0xE0));
    const is_flac = std.mem.eql(u8, buf[0..4], "fLaC");

    return is_wav or is_mp3 or is_flac;
}

/// `decode_audio_from_buf` (mtmd-helper.cpp:313 @171527522), a member of `audio_helpers`,
/// which is miniaudio's decoder, in `vendor/`.
fn decodeAudioFromBuf(buf: []const u8, target_sample_rate: c_int, out: *std.ArrayList(f32)) bool {
    return mod.vendor.miniaudio.decodeAudioFromBuf(std.heap.c_allocator, buf, target_sample_rate, out);
}

/// Ports `mtmd_helper_resampler_init` (mtmd-helper.cpp:360 @171527522).
pub fn mtmd_helper_resampler_init(rate_in: i32, rate_out: i32) callconv(.c) ?*mod.vendor.miniaudio.HelperResampler {
    if (rate_in <= 0 or rate_out <= 0) {
        logErr("%s: invalid sample rate %d -> %d\n", .{ "mtmd_helper_resampler_init", rate_in, rate_out });
        return null;
    }
    return mod.vendor.miniaudio.HelperResampler.create(std.heap.c_allocator, @intCast(rate_in), @intCast(rate_out)) catch oom() orelse {
        // unreachable with both rates positive, as `ma_resampler_init` is
        logErr("%s: failed to initialize the resampler %d -> %d\n", .{ "mtmd_helper_resampler_init", rate_in, rate_out });
        return null;
    };
}

/// Ports `mtmd_helper_resampler_free` (mtmd-helper.cpp:381 @171527522).
pub fn mtmd_helper_resampler_free(ctx: ?*mod.vendor.miniaudio.HelperResampler) callconv(.c) void {
    const r = ctx orelse return;
    r.destroy(std.heap.c_allocator);
}

/// Ports `mtmd_helper_resampler_process` (mtmd-helper.cpp:391 @171527522):
/// `*out` stays valid until the next call; returns the samples written.
pub fn mtmd_helper_resampler_process(ctx: *mod.vendor.miniaudio.HelperResampler, in: ?[*]const f32, n_in: usize, out: *?[*]const f32) callconv(.c) i64 {
    return ctx.process(std.heap.c_allocator, in, n_in, out) catch oom();
}

/// SHA-256 of `buf` in lowercase hex: `hash_sha256_hex` (vendor/hash/hash.cpp:25
/// @171527522), the standard digest.
fn sha256Hex(buf: []const u8) [64:0]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf, &digest, .{});
    var out: [64:0]u8 = undefined;
    const hex = "0123456789abcdef";
    for (digest, 0..) |b, i| {
        out[2 * i] = hex[b >> 4];
        out[2 * i + 1] = hex[b & 0xf];
    }
    out[64] = 0;
    return out;
}

/// Ports `is_webp_file` (mtmd-helper.cpp:422 @171527522).
fn isWebpFile(buf: []const u8) bool {
    // WEBP ref: https://developers.google.com/speed/webp/docs/riff_container
    return buf.len >= 12 and std.mem.eql(u8, buf[0..4], "RIFF") and std.mem.eql(u8, buf[8..12], "WEBP");
}

/// Ports `mtmd_helper_bitmap_init_impl` (mtmd-helper.cpp:433 @171527522):
/// audio by its magic bytes, else an image stb_image can read, else a webp
/// or a video through the application's video decoder. The ID is the
/// buffer's SHA-256 unless `placeholder`. `ctx` may be null, as the C's
/// pointer may: only audio and video read it, and the server's decision
/// API passes none for a vocab-only model.
fn bitmapInitImpl(ctx: ?*const mod.mtmd.Context, fname: ?[*:0]const u8, buf_ptr: ?[*]const u8, len: usize, placeholder: bool, opt: InitOpt) BitmapWrapper {
    const buf: []const u8 = if (len == 0) &.{} else buf_ptr.?[0..len];
    // calculate the hash if needed
    var id_buf: [64:0]u8 = undefined;
    var id: ?[*:0]const u8 = null;

    if (!placeholder) {
        // use sha256 to prevent cache poisoning
        id_buf = sha256Hex(buf);
        id = &id_buf;
    }

    if (isAudioFile(buf)) {
        var pcmf32: std.ArrayList(f32) = .empty;
        defer pcmf32.deinit(std.heap.c_allocator);
        const sample_rate = mod.mtmd.mtmd_get_audio_sample_rate(ctx.?);
        if (sample_rate < 0) {
            logErr("This model does not support audio input\n", .{});
            return .{ .bitmap = null, .video_ctx = null };
        }
        if (!decodeAudioFromBuf(buf, sample_rate, &pcmf32)) {
            logErr("Unable to read WAV audio file from buffer\n", .{});
            return .{ .bitmap = null, .video_ctx = null };
        }
        const result = mod.mtmd.mtmd_bitmap_init_from_audio(pcmf32.items.len, if (placeholder) null else pcmf32.items.ptr);
        mod.mtmd.mtmd_bitmap_set_id(result, id);
        return .{ .bitmap = result, .video_ctx = null };
    }

    // otherwise, we assume it's an image
    switch (mod.vendor.stb_image.loadFromMemory(std.heap.c_allocator, buf, 3)) {
        .ok => |img| {
            defer std.heap.c_allocator.free(img.pixels);
            const result = mod.mtmd.mtmd_bitmap_init(@bitCast(img.x), @bitCast(img.y), if (placeholder) null else img.pixels.ptr);
            mod.mtmd.mtmd_bitmap_set_id(result, id);
            return .{ .bitmap = result, .video_ctx = null };
        },
        // otherwise, fallthrough to video decoding (if supported)
        .failed => {},
    }

    // stb_image does not support webp; decode it with the video decoder as a single frame
    if (isWebpFile(buf)) {
        const result = decodeStillImage(fname, buf_ptr, len, placeholder, &opt.video_params) orelse {
            logErr("%s: failed to decode webp buffer\n", .{"mtmd_helper_bitmap_init_impl"});
            return .{ .bitmap = null, .video_ctx = null };
        };
        mod.mtmd.mtmd_bitmap_set_id(result, id);
        return .{ .bitmap = result, .video_ctx = null };
    }

    // last try: load as video
    const video_ctx = videoInit(ctx, fname, buf_ptr, len, &opt.video_params) orelse {
        logErr("%s: failed to decode buffer as either image/audio/video\n", .{"mtmd_helper_bitmap_init_impl"});
        return .{ .bitmap = null, .video_ctx = null };
    };
    videoSetId(video_ctx, if (id) |p| std.mem.span(p) else ""); // propagate the hash to the frames
    const result = mod.mtmd.mtmd_bitmap_init_lazy(ctx, id, video_ctx, videoLazyCallback);
    mod.mtmd.mtmd_bitmap_set_is_video(result, true);
    return .{ .bitmap = result, .video_ctx = video_ctx };
}

/// Ports `mtmd_helper_bitmap_init_from_buf` (mtmd-helper.cpp:511 @171527522).
pub fn mtmd_helper_bitmap_init_from_buf(ctx: ?*const mod.mtmd.Context, buf_ptr: ?[*]const u8, len: usize, placeholder: bool, opt: InitOpt) callconv(.c) BitmapWrapper {
    return bitmapInitImpl(ctx, null, buf_ptr, len, placeholder, opt);
}

/// Ports `mtmd_helper_bitmap_init_from_file` (mtmd-helper.cpp:516 @171527522).
pub fn mtmd_helper_bitmap_init_from_file(ctx: *const mod.mtmd.Context, fname: [*:0]const u8, placeholder: bool, opt: InitOpt) callconv(.c) BitmapWrapper {
    const f = openFile(fname) orelse return .{ .bitmap = null, .video_ctx = null };

    _ = stdlib.libc.fseek(f, 0, seek_end);
    const file_size = stdlib.libc.ftell(f);
    _ = stdlib.libc.fseek(f, 0, seek_set);
    if (file_size < 0) {
        logErr("Failed to get file size of %s\n", .{fname});
        _ = stdlib.libc.fclose(f);
        return .{ .bitmap = null, .video_ctx = null };
    }
    const buf = std.heap.c_allocator.alloc(u8, @intCast(file_size)) catch oom();
    defer std.heap.c_allocator.free(buf);
    @memset(buf, 0);

    const n_read = stdlib.libc.fread(buf.ptr, 1, buf.len, f);
    _ = stdlib.libc.fclose(f);
    if (n_read != buf.len) {
        logErr("Failed to read entire file %s", .{fname});
        return .{ .bitmap = null, .video_ctx = null };
    }

    return bitmapInitImpl(ctx, fname, buf.ptr, buf.len, placeholder, opt);
}

/// `fopen(fname, "rb")`, or on Windows `_wfopen` of the UTF-16 name. Logs
/// and returns null where the C++ does.
fn openFile(fname: [*:0]const u8) ?*anyopaque {
    if (comptime is_windows) {
        const cp_utf8: c_uint = 65001;
        var wlen = win32.MultiByteToWideChar(cp_utf8, 0, fname, -1, null, 0);
        if (wlen == 0) {
            logErr("Unable to convert filename to UTF-16: %s\n", .{fname});
            return null;
        }
        const wfname = std.heap.c_allocator.alloc(u16, @intCast(wlen)) catch oom();
        defer std.heap.c_allocator.free(wfname);
        @memset(wfname, 0);
        wlen = win32.MultiByteToWideChar(cp_utf8, 0, fname, -1, wfname.ptr, wlen);
        if (wlen == 0) {
            logErr("Unable to convert filename to UTF-16: %s\n", .{fname});
            return null;
        }
        const f = stdlib.libc._wfopen(@ptrCast(wfname.ptr), std.unicode.utf8ToUtf16LeStringLiteral("rb"));
        if (f == null) logErr("Unable to open file %s: %s\n", .{ fname, stdlib.errno.strerror(std.c._errno().*) });
        return f;
    }
    const f = stdlib.libc.fopen(fname, "rb");
    if (f == null) logErr("Unable to open file %s: %s\n", .{ fname, stdlib.errno.strerror(std.c._errno().*) });
    return f;
}

// -----------------------------------------------------------------------------
// Video input helpers

/// Ports `mtmd_strdup` (mtmd-helper.cpp:566 @171527522): a `malloc`ed copy,
/// which mtmd frees with `free`; null when out of memory.
fn mtmdStrdup(s: []const u8) ?[*:0]u8 {
    const p: [*]u8 = @ptrCast(std.c.malloc(s.len + 1) orelse return null);
    @memcpy(p[0..s.len], s);
    p[s.len] = 0;
    return @ptrCast(p);
}

/// `nearbyint` under the default rounding mode, half to even.
fn nearbyint(x: f64) f64 {
    return stdlib.libm.nearbyint(x);
}

/// `(int32_t)` of a float or double: truncation, saturating as aarch64's
/// `fcvtzs` does; a NaN gives 0.
fn toI32(x: f64) i32 {
    if (std.math.isNan(x)) return 0;
    if (x >= 2147483647.0) return std.math.maxInt(i32);
    if (x <= -2147483648.0) return std.math.minInt(i32);
    return @intFromFloat(x);
}

/// `(size_t)` of a non-negative double, saturating; a NaN gives 0.
fn toUsize(x: f64) usize {
    if (std.math.isNan(x) or x <= 0) return 0;
    if (x >= 18446744073709551615.0) return std.math.maxInt(usize);
    return @intFromFloat(x);
}

/// Ports `mtmd_helper_video_seq` (mtmd-helper.h:518 @171527522) and
/// `mtmd_helper_video` (mtmd-helper.cpp:810 @171527522): a video read through
/// a decoder, served one frame or timestamp at a time; the C API's
/// `mtmd_helper_video *`. Heap-allocated with `create`, freed with `destroy`.
pub const Video = struct {
    fps_target: f32 = 0.0,
    info: VideoInfo = std.mem.zeroes(VideoInfo),
    id: std.ArrayList(u8) = .empty,

    src_alive: bool = false,
    current_frame: i32 = 0,

    prompt_start: []const u8 = "Video:",
    timestamp_interval_ms: i32 = 5000,
    next_timestamp_ms: f32 = 0.0,

    tmpl: mod.mtmd.VideoTemplate = .default,

    target_frames: i32 = 0,
    out_width: i32 = 0,
    out_height: i32 = 0,

    frame_indices: std.ArrayList(i32) = .empty,
    next_index: usize = 0,
    src_frame: i32 = 0,
    src_fps: f64 = 0.0,

    frame_buf: std.ArrayList(u8) = .empty,
    pending_text: std.ArrayList(u8) = .empty,
    pending_frame: ?*mod.mtmd.Bitmap = null,

    n_src_frames: i32 = 0,
    audio_rate: c_int = 0,
    soundtrack: std.ArrayList(f32) = .empty,
    pending_audio: ?*mod.mtmd.Bitmap = null,
    start_emitted: bool = false,

    // mtmd_helper_video
    dec: VideoDecoder = std.mem.zeroes(VideoDecoder),
    state: ?*anyopaque = null,

    fn create() *Video {
        const self = std.heap.c_allocator.create(Video) catch oom();
        self.* = .{};
        return self;
    }

    /// The destructors: that of `mtmd_helper_video` (mtmd-helper.cpp:814
    /// @171527522) closes the decoder, then that of `mtmd_helper_video_seq`
    /// (mtmd-helper.cpp:575 @171527522) frees the pending bitmaps.
    fn destroy(self: *Video) void {
        if (self.state != null) self.dec.close.?(self.state);
        mod.mtmd.mtmd_bitmap_free(self.pending_frame);
        mod.mtmd.mtmd_bitmap_free(self.pending_audio);
        self.id.deinit(std.heap.c_allocator);
        self.frame_indices.deinit(std.heap.c_allocator);
        self.frame_buf.deinit(std.heap.c_allocator);
        self.pending_text.deinit(std.heap.c_allocator);
        self.soundtrack.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `read_raw_frame` (mtmd-helper.cpp:820 @171527522), a member of
    /// `mtmd_helper_video`.
    fn readRawFrame(self: *Video) bool {
        return self.dec.read_frame.?(self.state, self.frame_buf.items.ptr, self.info.width, self.info.height);
    }

    /// Ports `skip_raw_frame` (mtmd-helper.cpp:824 @171527522), a member of
    /// `mtmd_helper_video`.
    fn skipRawFrame(self: *Video) bool {
        return self.dec.read_frame.?(self.state, null, self.info.width, self.info.height);
    }

    /// Ports `start` (mtmd-helper.cpp:828 @171527522), a member of
    /// `mtmd_helper_video`.
    fn start(self: *Video, src: *const VideoStreamInfo, fps: f32) bool {
        var fps_picked = false;
        if (self.dec.start) |start_fn| {
            if (!start_fn(self.state, self.info.width, self.info.height, fps, &fps_picked)) {
                logErr("%s: the video decoder failed to start\n", .{"start"});
                return false;
            }
        }
        if (fps > 0.0 and !fps_picked) self.sampleByIndex(src);
        return true;
    }

    /// Ports `load_soundtrack` (mtmd-helper.cpp:840 @171527522), a member of
    /// `mtmd_helper_video`.
    fn loadSoundtrack(self: *Video, mctx: *const mod.mtmd.Context) void {
        const rate = mod.mtmd.mtmd_get_audio_sample_rate(mctx);
        const read_audio = self.dec.read_audio orelse return;
        if (self.tmpl != .lfm3_omni or self.frame_indices.items.len == 0 or rate <= 0) return;
        var n: usize = 0;
        const pcm = read_audio(self.state, rate, &n);
        self.setSoundtrack(pcm, n, rate);
    }

    /// Ports `ts_per_n_frames` (mtmd-helper.cpp:580 @171527522), a member of
    /// `mtmd_helper_video_seq`.
    fn tsPerNFrames(self: *const Video) i32 {
        return if (self.tmpl == .lfm3 or self.tmpl == .lfm3_omni or self.tmpl == .qwen3vl) 2 else 0;
    }

    /// Ports `configure` (mtmd-helper.cpp:584 @171527522), a member of
    /// `mtmd_helper_video_seq`.
    fn configure(self: *Video, cfg: mod.mtmd.VideoConfig, src: *const VideoStreamInfo, fps_target_arg: f32) void {
        self.tmpl = cfg.tmpl;
        var width = src.width;
        var height = src.height;
        var duration = src.duration;
        if (duration < 0.0 and src.n_frames > 0) {
            duration = @as(f32, @floatFromInt(src.n_frames)) / src.fps;
        }

        // the model's recommended sampling rate wins over the generic default
        self.fps_target = if (cfg.fps > 0.0) cfg.fps else if (fps_target_arg > 0.0) fps_target_arg else src.fps;

        if (cfg.n_frames > 0 and duration > 0.0) {
            const n = cfg.n_frames;
            self.target_frames = n;
            self.fps_target = @as(f32, @floatFromInt(n)) / duration;

            // same frames as the reference processors: round(linspace(0, n_frames - 1, n))
            const step: f64 = if (n > 1) @as(f64, @floatFromInt(src.n_frames - 1)) / @as(f64, @floatFromInt(n - 1)) else 0.0;
            self.frame_indices.resize(std.heap.c_allocator, @intCast(n)) catch oom();
            for (self.frame_indices.items, 0..) |*fi, i| {
                fi.* = toI32(nearbyint(@as(f64, @floatFromInt(i)) * step));
            }
            self.src_fps = src.fps;
            self.n_src_frames = src.n_frames;

            if (cfg.frame_width > 0 and cfg.frame_height > 0 and
                (cfg.frame_width != @as(i32, @bitCast(width)) or cfg.frame_height != @as(i32, @bitCast(height))))
            {
                self.out_width = cfg.frame_width;
                self.out_height = cfg.frame_height;
            }
        }

        if (self.out_width > 0 and self.out_height > 0) {
            width = @intCast(self.out_width);
            height = @intCast(self.out_height);
        }

        self.info.width = width;
        self.info.height = height;
        self.info.fps = self.fps_target;
        logDbg("%s: %ux%u fps=%.2f duration=%.2fs n_frames=%d target_frames=%d\n", .{
            "configure",        width,        height,             @as(f64, self.fps_target),
            @as(f64, duration), src.n_frames, self.target_frames,
        });
        self.info.n_frames = if (self.target_frames > 0)
            self.target_frames
        else if (duration > 0.0)
            toI32(@mulAdd(f32, duration, self.fps_target, 0.5))
        else
            -1;
        resizeZero(u8, &self.frame_buf, @as(usize, width) * height * 3);
    }

    /// Ports `sample_by_index` (mtmd-helper.cpp:633 @171527522), a member of
    /// `mtmd_helper_video_seq`: pick the frames of `fps_target` by index,
    /// for a source that yields every frame.
    fn sampleByIndex(self: *Video, src: *const VideoStreamInfo) void {
        if (self.frame_indices.items.len != 0 or src.fps <= 0.0) return;
        const n_src: i32 = if (src.n_frames > 0)
            src.n_frames
        else if (src.duration > 0.0)
            toI32(nearbyint(src.duration * src.fps))
        else
            0;
        if (self.info.n_frames <= 0 or n_src <= 0) {
            // unknown length: keep every frame
            self.fps_target = src.fps;
            self.info.fps = src.fps;
            return;
        }
        self.frame_indices.resize(std.heap.c_allocator, @intCast(self.info.n_frames)) catch oom();
        for (self.frame_indices.items, 0..) |*fi, i| {
            fi.* = @min(n_src - 1, toI32(@as(f64, @floatFromInt(i)) * src.fps / self.fps_target));
        }
        self.src_fps = src.fps;
        self.n_src_frames = n_src;
    }

    /// Ports `set_soundtrack` (mtmd-helper.cpp:653 @171527522), a member of
    /// `mtmd_helper_video_seq`: `pcm` is mono, starting at the first frame.
    fn setSoundtrack(self: *Video, pcm: ?[*]const f32, n: usize, rate: c_int) void {
        if (pcm == null or n == 0) {
            logWrn("%s: the video has no soundtrack\n", .{"set_soundtrack"});
            return;
        }
        // keep only the span of the video stream: n_frames / fps seconds from its first frame
        const len = toUsize(nearbyint(@as(f64, @floatFromInt(self.n_src_frames)) / self.src_fps * @as(f64, @floatFromInt(rate))));
        self.audio_rate = rate;
        self.soundtrack.clearRetainingCapacity();
        self.soundtrack.appendSlice(std.heap.c_allocator, pcm.?[0..@min(n, len)]) catch oom();
    }

    /// Ports `soundtrack_slice` (mtmd-helper.cpp:665 @171527522), a member of
    /// `mtmd_helper_video_seq`: the soundtrack of the group of frames that
    /// ends with frame `idx`, null if the soundtrack has ended.
    fn soundtrackSlice(self: *const Video, idx: i32) ?*mod.mtmd.Bitmap {
        const ts_per_n_frames = self.tsPerNFrames();
        const group = @divTrunc(idx, ts_per_n_frames);
        const n_groups = @divTrunc(@as(i32, @intCast(self.frame_indices.items.len)) + ts_per_n_frames - 1, ts_per_n_frames);
        const begin: usize = if (group == 0) 0 else self.groupStart(group);
        const end: usize = if (group == n_groups - 1) self.soundtrack.items.len else self.groupStart(group + 1);
        if (begin >= end) return null;
        const slice = mod.mtmd.mtmd_bitmap_init_from_audio(end - begin, self.soundtrack.items.ptr + begin);
        if (self.id.items.len != 0) {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(std.heap.c_allocator);
            buf.print(std.heap.c_allocator, "{s}+audio{d}\x00", .{ self.id.items, group }) catch oom();
            mod.mtmd.mtmd_bitmap_set_id(slice, @ptrCast(buf.items.ptr));
        }
        return slice;
    }

    /// `soundtrack_slice`'s `group_start` lambda (mtmd-helper.cpp:669 @171527522).
    fn groupStart(self: *const Video, g: i32) usize {
        const t = @as(f64, @floatFromInt(self.frame_indices.items[@intCast(g * self.tsPerNFrames())])) / self.src_fps;
        return @min(self.soundtrack.items.len, toUsize(nearbyint(t * @as(f64, @floatFromInt(self.audio_rate)))));
    }

    /// Ports `read_next_frame` (mtmd-helper.cpp:685 @171527522), a member of
    /// `mtmd_helper_video_seq`.
    fn readNextFrame(self: *Video) ?*mod.mtmd.Bitmap {
        if (!self.src_alive) return null;

        if (self.frame_indices.items.len != 0) {
            if (self.next_index >= self.frame_indices.items.len) return null;
            // skip to the wanted source frame; a repeated index reuses the frame in frame_buf
            const want = self.frame_indices.items[self.next_index];
            while (self.src_frame <= want) {
                const ok = if (self.src_frame < want) self.skipRawFrame() else self.readRawFrame();
                if (!ok) {
                    self.src_alive = false;
                    return null;
                }
                self.src_frame += 1;
            }
            self.next_index += 1;
        } else if (!self.readRawFrame()) {
            self.src_alive = false;
            return null;
        }

        logDbg("%s: frame %d read OK\n", .{ "read_next_frame", self.current_frame });
        const frame = mod.mtmd.mtmd_bitmap_init(self.info.width, self.info.height, self.frame_buf.items.ptr);
        mod.mtmd.mtmd_bitmap_set_mergeable(frame, true);
        mod.mtmd.mtmd_bitmap_set_is_video(frame, true);
        if (self.id.items.len != 0) {
            // each frame gets a unique id in the form of {hash}+{frame}, so that it can be identified in cache
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(std.heap.c_allocator);
            buf.print(std.heap.c_allocator, "{s}+{d}\x00", .{ self.id.items, self.current_frame }) catch oom();
            mod.mtmd.mtmd_bitmap_set_id(frame, @ptrCast(buf.items.ptr));
        }
        self.current_frame += 1;
        return frame;
    }

    /// Ports `read_next` (mtmd-helper.cpp:720 @171527522), a member of
    /// `mtmd_helper_video_seq`.
    fn readNext(self: *Video, out_bitmap: *?*mod.mtmd.Bitmap, out_text: *?[*:0]u8) i32 {
        out_bitmap.* = null;
        out_text.* = null;

        if (self.pending_text.items.len != 0) {
            out_text.* = mtmdStrdup(self.pending_text.items);
            self.pending_text.clearRetainingCapacity();
            return if (out_text.* != null) 0 else -2;
        }

        if (self.pending_frame) |f| {
            out_bitmap.* = f;
            self.pending_frame = null;
            return 0;
        }

        if (self.pending_audio) |a| {
            out_bitmap.* = a;
            self.pending_audio = null;
            return 0;
        }

        logDbg("%s: proc_alive=%d start_emitted=%d current_frame=%d\n", .{ "read_next", @as(c_int, @intFromBool(self.src_alive)), @as(c_int, @intFromBool(self.start_emitted)), self.current_frame });

        if (!self.src_alive) return if (self.current_frame == 0) -2 else -1;

        if (!self.start_emitted) {
            self.start_emitted = true;
            // model templates have no prompt prefix, the video begin/end tokens are added by mtmd_tokenize
            if (self.tmpl == .default and self.prompt_start.len != 0) {
                out_text.* = mtmdStrdup(self.prompt_start);
                return if (out_text.* != null) 0 else -2;
            }
        }

        const frame = self.readNextFrame() orelse return -1;

        const ts_per_n_frames = self.tsPerNFrames();
        if (ts_per_n_frames > 0) {
            // emit the group timestamp before the group's first frame; the value is the
            // midpoint time of the group, matching HF processors that stamp each temporal group
            const idx = self.current_frame - 1; // read_next_frame() already incremented
            // the soundtrack of a group follows its last frame
            const group_ends = @rem(idx, ts_per_n_frames) == ts_per_n_frames - 1 or idx + 1 == @as(i32, @intCast(self.frame_indices.items.len));
            if (self.soundtrack.items.len != 0 and self.frame_indices.items.len != 0 and group_ends) {
                self.pending_audio = self.soundtrackSlice(idx);
            }
            if (@rem(idx, ts_per_n_frames) == 0) {
                var ts_buf: [64]u8 = undefined;
                var ts_s: f64 = @mulAdd(f64, 0.5, @floatFromInt(ts_per_n_frames - 1), @floatFromInt(idx)) / @as(f64, self.info.fps);
                if (self.frame_indices.items.len != 0) {
                    // stamp from the source frames; a short last group repeats its last frame
                    const first: usize = @intCast(idx);
                    const last = @min(first + @as(usize, @intCast(ts_per_n_frames)) - 1, self.frame_indices.items.len - 1);
                    ts_s = (@as(f64, @floatFromInt(self.frame_indices.items[first])) / self.src_fps + @as(f64, @floatFromInt(self.frame_indices.items[last])) / self.src_fps) / 2.0;
                }
                const n = stdlib.libc.snprintf(&ts_buf, ts_buf.len, "<%.1f seconds>", ts_s);
                self.pending_frame = frame;
                out_text.* = mtmdStrdup(ts_buf[0..@min(@as(usize, @intCast(n)), ts_buf.len - 1)]);
                return if (out_text.* != null) 0 else -2;
            }
            out_bitmap.* = frame;
            return 0;
        }

        out_bitmap.* = frame;

        if (self.timestamp_interval_ms > 0) {
            // current_frame was already incremented by read_next_frame(); undo for elapsed calc
            const elapsed_ms = @as(f32, @floatFromInt(self.current_frame - 1)) / self.info.fps * 1000.0;
            if (elapsed_ms >= self.next_timestamp_ms) {
                var ts_buf: [32]u8 = undefined;
                const elapsed_s = elapsed_ms / 1000.0;
                const minutes: c_int = toI32(elapsed_s / 60);
                const seconds = @mulAdd(f32, -@as(f32, @floatFromInt(minutes)), 60.0, elapsed_s);
                const n = stdlib.libc.snprintf(&ts_buf, ts_buf.len, "[%dm%.2fs]", minutes, @as(f64, seconds));
                self.pending_text.clearRetainingCapacity();
                self.pending_text.appendSlice(std.heap.c_allocator, ts_buf[0..@min(@as(usize, @intCast(n)), ts_buf.len - 1)]) catch oom();
                self.next_timestamp_ms += @floatFromInt(self.timestamp_interval_ms);
            }
        }

        return 0;
    }
};

/// Ports `video_builtin_decoder` (mtmd-helper.cpp:851 @171527522), its
/// `#else` arm: no built-in decoder without `MTMD_VIDEO`.
fn videoBuiltinDecoder() ?*const VideoDecoder {
    return null;
}

/// Ports `video_open` (mtmd-helper.cpp:859 @171527522): the video opened by
/// the application's decoder (the built-in one is not compiled), `src`
/// filled. The caller owns the result.
fn videoOpen(path: ?[*:0]const u8, buf: ?[*]const u8, len: usize, params: *const VideoInitParams, src: *VideoStreamInfo) ?*Video {
    var dec = params.decoder;
    var user_data: ?*anyopaque = if (dec) |d| d.user_data else null;
    if (dec == null) {
        dec = videoBuiltinDecoder();
        if (dec == null) {
            logErr("%s: video is not supported in this build (MTMD_VIDEO is set to OFF) and no decoder is given\n", .{"video_open"});
            return null;
        }
        user_data = @ptrCast(@constCast(params.ffmpeg_bin_dir));
    }

    if (dec.?.open == null or dec.?.read_frame == null or dec.?.close == null) {
        logErr("%s: the video decoder must have open, read_frame and close\n", .{"video_open"});
        return null;
    }

    const ctx = Video.create();
    ctx.dec = dec.?.*;

    src.* = .{ .width = 0, .height = 0, .fps = 0.0, .n_frames = -1, .duration = -1.0 };
    ctx.state = ctx.dec.open.?(user_data, path, buf, len, src);
    if (ctx.state == null or src.width == 0 or src.height == 0 or src.fps <= 0.0) {
        logErr("%s: the video decoder failed to open the video\n", .{"video_open"});
        ctx.destroy();
        return null;
    }
    return ctx;
}

/// Ports `video_init` (mtmd-helper.cpp:890 @171527522). `mctx` is read only
/// once the decoder has opened the video, as in the C.
fn videoInit(mctx_opt: ?*const mod.mtmd.Context, path: ?[*:0]const u8, buf: ?[*]const u8, len: usize, params: *const VideoInitParams) ?*Video {
    var src: VideoStreamInfo = undefined;
    const ctx = videoOpen(path, buf, len, params, &src) orelse return null;
    const mctx = mctx_opt.?;

    ctx.timestamp_interval_ms = @truncate(params.timestamp_interval_ms);
    ctx.configure(mod.mtmd.mtmd_get_video_config(mctx, @bitCast(src.width), @bitCast(src.height), src.n_frames, src.fps), &src, params.fps_target);
    if (!ctx.start(&src, if (ctx.frame_indices.items.len == 0) ctx.fps_target else 0.0)) {
        ctx.destroy();
        return null;
    }
    if (!params.no_soundtrack) ctx.loadSoundtrack(mctx);
    ctx.src_alive = true;
    return ctx;
}

/// Ports `decode_still_image` (mtmd-helper.cpp:910 @171527522): one frame
/// through the video decoder, for webp.
fn decodeStillImage(path: ?[*:0]const u8, buf: ?[*]const u8, len: usize, placeholder: bool, params: *const VideoInitParams) ?*mod.mtmd.Bitmap {
    // an application's decoder may not read images, prefer the built-in one
    var still_params = params.*;
    if (videoBuiltinDecoder() != null) still_params.decoder = null;
    var src: VideoStreamInfo = undefined;
    const vctx = videoOpen(path, buf, len, &still_params, &src) orelse return null;
    defer vctx.destroy();
    if (placeholder) return mod.mtmd.mtmd_bitmap_init(src.width, src.height, null);
    // still image: the fps filter would output no frame, so disable it
    vctx.configure(.{ .tmpl = .default, .fps = 0.0, .n_frames = 0, .frame_width = 0, .frame_height = 0 }, &src, 0.0);
    if (!vctx.start(&src, 0.0)) return null;
    vctx.src_alive = true;
    const frame = vctx.readNextFrame();
    if (frame) |f| {
        mod.mtmd.mtmd_bitmap_set_mergeable(f, false);
        mod.mtmd.mtmd_bitmap_set_is_video(f, false);
    }
    return frame;
}

/// Ports `mtmd_helper_video_set_id` (mtmd-helper.cpp:939 @171527522).
fn videoSetId(vctx: *Video, id: []const u8) void {
    vctx.id.clearRetainingCapacity();
    vctx.id.appendSlice(std.heap.c_allocator, id) catch oom();
}

/// The lazy bitmap's callback in `mtmd_helper_bitmap_init_impl`
/// (mtmd-helper.cpp:433 @171527522): the next chunk of the video.
fn videoLazyCallback(_: usize, user_data: ?*anyopaque, out_bitmap: *?*mod.mtmd.Bitmap, out_text: *?[*:0]u8) callconv(.c) c_int {
    var text: ?[*:0]u8 = null;
    const ret = mtmd_helper_video_read_next(user_data, out_bitmap, &text);
    out_text.* = text; // heap-allocated by read_next; freed automatically by mtmd
    return ret;
}

/// Ports `mtmd_helper_get_media_meta` (mtmd-helper.cpp:943 @171527522): the
/// metadata of a media file in a buffer, from its headers only.
///
/// Parameters: `buf`/`len` the file, borrowed; `opt` the video decoder;
/// `out` written.
/// Return: 0 on success, 1 if the format is not recognized.
pub fn mtmd_helper_get_media_meta(buf_ptr: ?[*]const u8, len: usize, opt: InitOpt, out: *MediaMeta) callconv(.c) i32 {
    out.* = .{ .type = .unknown, .width = 0, .height = 0, .sample_rate = 0, .duration = -1.0, .n_frames = -1 };
    const buf: []const u8 = if (len == 0) &.{} else buf_ptr.?[0..len];

    if (isAudioFile(buf)) {
        // zero channels and rate: the source format, so the length comes from the header (or an mp3 frame scan)
        // (the port's decoder mixes to mono, which does not change the length in frames)
        var dec = mod.vendor.miniaudio.Decoder.initMemory(std.heap.c_allocator, buf, 0) orelse return 1;
        defer dec.deinit();
        const n = dec.lengthInPcmFrames();
        if (dec.output_sample_rate > 0) {
            out.duration = @floatCast(@as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(dec.output_sample_rate)));
        }
        out.type = .audio;
        out.sample_rate = @bitCast(dec.output_sample_rate);
        return 0;
    }

    if (len <= std.math.maxInt(c_int)) {
        if (mod.vendor.stb_image.infoFromMemory(std.heap.c_allocator, buf)) |info| {
            out.type = .image;
            out.width = @bitCast(info.x);
            out.height = @bitCast(info.y);
            return 0;
        }
    }

    // webp (not read by stb_image) and video go through the video decoder
    var params = opt.video_params;
    const is_webp = isWebpFile(buf);
    if (is_webp and videoBuiltinDecoder() != null) params.decoder = null; // see decode_still_image()
    var src: VideoStreamInfo = undefined;
    const vctx = videoOpen(null, buf_ptr, len, &params, &src) orelse return 1;
    vctx.destroy();
    out.type = if (is_webp) .image else .video;
    out.width = src.width;
    out.height = src.height;
    if (!is_webp) {
        out.duration = src.duration;
        out.n_frames = src.n_frames;
    }
    return 0;
}

/// Ports `mtmd_helper_video_init_params_default` (mtmd-helper.cpp:991
/// @171527522).
pub fn mtmd_helper_video_init_params_default() callconv(.c) VideoInitParams {
    return .{ .fps_target = 4.0, .ffmpeg_bin_dir = null, .timestamp_interval_ms = 5000, .no_soundtrack = false, .decoder = null };
}

/// Ports `mtmd_helper_init_opt_default` (mtmd-helper.cpp:1001 @171527522).
pub fn mtmd_helper_init_opt_default() callconv(.c) InitOpt {
    return .{ .video_params = mtmd_helper_video_init_params_default() };
}

/// Ports `mtmd_helper_video_init` (mtmd-helper.cpp:1007 @171527522). The
/// handle is a `Video`, opaque to C.
pub fn mtmd_helper_video_init(mctx: ?*const mod.mtmd.Context, path: ?[*:0]const u8, params: VideoInitParams) callconv(.c) ?*anyopaque {
    return videoInit(mctx, path, null, 0, &params);
}

/// Ports `mtmd_helper_video_init_from_buf` (mtmd-helper.cpp:1014 @171527522).
pub fn mtmd_helper_video_init_from_buf(mctx: ?*const mod.mtmd.Context, buf: ?[*]const u8, len: usize, params: VideoInitParams) callconv(.c) ?*anyopaque {
    return videoInit(mctx, null, buf, len, &params);
}

/// Ports `mtmd_helper_video_free` (mtmd-helper.cpp:1021 @171527522).
pub fn mtmd_helper_video_free(ctx: ?*anyopaque) callconv(.c) void {
    const v: *Video = @ptrCast(@alignCast(ctx orelse return));
    v.destroy();
}

/// Ports `mtmd_helper_video_get_info` (mtmd-helper.cpp:1025 @171527522).
pub fn mtmd_helper_video_get_info(ctx: ?*const anyopaque) callconv(.c) VideoInfo {
    const v: *const Video = @ptrCast(@alignCast(ctx.?));
    return v.info;
}

/// Ports `mtmd_helper_video_read_next` (mtmd-helper.cpp:1029 @171527522).
pub fn mtmd_helper_video_read_next(ctx: ?*anyopaque, out_bitmap: *?*mod.mtmd.Bitmap, out_text: *?[*:0]u8) callconv(.c) i32 {
    const v: *Video = @ptrCast(@alignCast(ctx orelse return -2));
    return v.readNext(out_bitmap, out_text);
}

/// Ports `mtmd_helper_get_capabilities` (mtmd-helper.cpp:1035 @171527522):
/// `mctx` can be null (text-only model).
pub fn mtmd_helper_get_capabilities(model: ?*const llama.impl.llama_c.struct_llama_model, mctx: ?*const mod.mtmd.Context) callconv(.c) Cap {
    var cap = std.mem.zeroes(Cap);
    cap.chat = true;
    cap.text_gen = true;
    const m = mctx orelse return cap;

    cap.vision = mod.mtmd.mtmd_support_vision(m);
    cap.audio = mod.mtmd.mtmd_support_audio(m);
    cap.audio_stream = mod.mtmd.mtmd_support_audio_stream(m);
    cap.video = cap.vision and videoBuiltinDecoder() != null;
    const gen_audio_type = mod.mtmd.mtmd_gen_audio_get_info(m).type;
    cap.audio_gen = gen_audio_type != .none;
    cap.audio_gen_spk_ref = gen_audio_type == .qwen3tts or gen_audio_type == .pockettts;
    cap.audio_duplex = cap.audio_stream and gen_audio_type == .moshi;

    // a tts model without a chat template only outputs audio, it cannot be used for chat
    // neither can a realtime transcription model (e.g. Voxtral Realtime): its text follows the audio by a token delay
    cap.text_gen = !cap.audio_gen or llama.api.model.llama_model_chat_template(model, null) != null;
    cap.chat = cap.text_gen and llama.api.model.llama_model_n_tokens_delay(model) == 0;

    return cap;
}

/// Ports `mtmd_helper_model_can_chat` (mtmd-helper.cpp:1061 @171527522).
pub fn mtmd_helper_model_can_chat(lctx: ?*const llama.impl.llama_c.struct_llama_context, mctx: ?*const mod.mtmd.Context) callconv(.c) bool {
    return mtmd_helper_get_capabilities(llama.api.context.llama_get_model(lctx), mctx).chat;
}

/// Ports `mtmd_helper_support_video` (mtmd-helper.cpp:1065 @171527522): no
/// built-in decoder in this build.
pub fn mtmd_helper_support_video(ctx: ?*const mod.mtmd.Context) callconv(.c) bool {
    return mod.mtmd.mtmd_support_vision(ctx.?) and videoBuiltinDecoder() != null;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the SHA-256 id is the standard digest in lowercase hex" {
    const h = sha256Hex("abc");
    try std.testing.expectEqualStrings("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", &h);
}

test "audio magic bytes" {
    try std.testing.expect(isAudioFile("RIFF\x00\x00\x00\x00WAVEfmt "));
    try std.testing.expect(isAudioFile("ID3\x04\x00\x00\x00\x00\x00\x00\x00\x00"));
    try std.testing.expect(isAudioFile("fLaC\x00\x00\x00\x00\x00\x00\x00\x00"));
    try std.testing.expect(!isAudioFile("RIFF\x00\x00\x00\x00WEBPVP8 "));
    try std.testing.expect(!isAudioFile("fLaC"));
}
