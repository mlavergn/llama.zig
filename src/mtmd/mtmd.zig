//! libmtmd's public API: the context, bitmaps, tokenizing a prompt with
//! media markers into chunks, encoding them, and audio generation.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/mtmd.cpp`, the C types of
//! `llama.cpp/tools/mtmd/mtmd.h` and `mtmd_input_part` of
//! `llama.cpp/tools/mtmd/mtmd-internal.h`, at v1.1.1 (`1579b0254`). Each
//! declaration names what it ports and the line it began at.
//!
//! # The C ABI
//!
//! Every `mtmd_*` function is a `pub` Zig function with the C signature and
//! no export, as `src/llama/api/` is: `exports.zig` exports them, and the
//! in-process harnesses call them beside upstream's libmtmd, which defines
//! the same names. libllama is reached through the port's `api`, never the
//! C symbols, for the same reason.
//!
//! `mtmd.h`'s structs are declared here by hand rather than imported:
//! importing `mtmd.h` would import `llama.h` a second time, and two imports
//! give two incompatible `*llama_model`.
//!
//! # Not ported
//!
//! The debugging entry points (`mtmd_debug_encode_image` and its three
//! siblings, mtmd.cpp:3888-3994) take `std::vector`s, have C++ linkage and
//! no caller outside upstream's `tools/mtmd/debug/`.

const std = @import("std");
const mod = @import("module.zig");
const llama = @import("llama");
const stdlib = @import("stdlib");

const token_null: llama.impl.llama_c.llama_token = -1; // LLAMA_TOKEN_NULL

// chatterbox's host voice encoder and perceiver (cbx_ref_cond)

/// `MTMD_SERIALIZATION_VERSION` (mtmd.cpp:52 @1579b0254).
const serialization_version: u64 = 5;

/// `MTMD_SERIALIZATION_VERSION_MIN` (mtmd.cpp:55 @1579b0254): the oldest
/// compat version that can be loaded.
const serialization_version_min: u64 = 2;

// -----------------------------------------------------------------------------
// mtmd.h

/// Ports `mtmd_input_chunk_type` (mtmd.h:54 @1579b0254).
pub const ChunkType = enum(c_int) { text, image, audio, _ };
const chunk_type_count: u32 = 3;

/// Ports `mtmd_input_text` (mtmd.h:78 @1579b0254).
pub const InputText = extern struct {
    text: ?[*]const u8,
    text_len: usize,
    add_special: bool,
    parse_special: bool,
};

/// Ports `mtmd_input_part` (mtmd.h:85 @1579b0254).
pub const InputPart = extern struct {
    // only text or bitmap can be set, not both
    text: ?*const InputText,
    bitmap: ?*const Bitmap,
};

pub const ProgressCallback = ?*const fn (f32, ?*anyopaque) callconv(.c) bool;

/// Ports `mtmd_context_params` (mtmd.h:108 @1579b0254).
pub const ContextParams = extern struct {
    use_gpu: bool,
    device: llama.impl.llama_c.ggml_backend_dev_t,
    print_timings: bool,
    n_threads: c_int,
    image_marker: ?[*:0]const u8, // deprecated, use media_marker instead
    media_marker: ?[*:0]const u8,
    flash_attn_type: llama.impl.llama_c.enum_llama_flash_attn_type,
    warmup: bool, // whether to run a warmup encode pass after initialization
    image_min_tokens: c_int,
    image_max_tokens: c_int,
    cb_eval: llama.impl.llama_c.ggml_backend_sched_eval_callback,
    cb_eval_user_data: ?*anyopaque,
    batch_max_tokens: i32,
    progress_callback: ProgressCallback,
    progress_callback_user_data: ?*anyopaque,
};

/// Ports `mtmd_bitmap_lazy_callback` (mtmd.h:242 @1579b0254).
pub const LazyCallback = ?*const fn (usize, ?*anyopaque, *?*Bitmap, *?[*:0]u8) callconv(.c) c_int;

/// Ports `mtmd_decoder_pos` (mtmd.h:308 @1579b0254).
pub const DecoderPos = extern struct { t: u32, x: u32, y: u32, z: u32 };

/// Ports `mtmd_caps` (mtmd.h:396 @1579b0254).
pub const Caps = extern struct { inp_vision: bool, inp_audio: bool, gen_audio: bool };

/// Ports `mtmd_gen_audio_type` (mtmd.h:469 @1579b0254).
pub const GenAudioType = enum(c_int) { none, qwen3tts, pockettts, soprano, lfm3a, chatterbox, drama3, zonos3, yue2, minimax_music3, fish_s2, moshi, kokoro, tiny_voca, voxcpm2 };

/// Ports `mtmd_gen_audio_info` (mtmd.h:487 @1579b0254).
pub const GenAudioInfo = extern struct {
    type: GenAudioType,
    sample_rate: i32, // in Hz, for example 24000 for qwen3tts
    n_channels: i32, // 1 = mono, 2 = stereo (mtmd_gen_out::audio is interleaved)
    model_variant: ?[*:0]const u8, // name of the weight variant, can be nullptr if not applicable
    n_voices: i32, // predefined voices, see mtmd_gen_audio_voice_name()
};

/// Ports `mtmd_gen_process_type` (mtmd.h:513 @1579b0254).
pub const GenProcessType = enum(c_int) { gen_code, gen_wav, _ };

/// Ports `mtmd_gen_inp` (mtmd.h:523 @1579b0254).
pub const GenInp = extern struct {
    type: GenProcessType,
    code0: i32,
    embd: ?[*]f32,
    top_k: i32,
    top_p: f32,
    temp: f32,
    penalty_repeat: f32, // repetition penalty of the sampled codes, <= 1 is off
    penalty_last_n: i32, // frames the repetition penalty looks back on
    codes: ?[*]i32,
    n_codes: usize,
    feats: ?[*]const f32,
    n_feats: usize,
    speed: f32, // kokoro: speaking speed, > 0 (default: 1.0)

    // voxcpm2 GEN_CODE: embd is the hidden state of a backbone row and feats its input row (n_text_embd elements, null for a text row)
    //                   code0 >= 0 makes the next frame; code0 < 0 for prompt rows, the residual LM only reads them,
    //                   n_codes of them (1 if 0) in embd and feats, all text rows or all audio rows
    // yue2 GEN_CODE: n_codes is the frame count, codes is not read (the backbone state holds them)
    // backbone_state: llama_state_seq_get_data() of the backbone_n_past positions (prompt, codes, end token)
    backbone_state: ?[*]const u8,
    backbone_state_size: usize,
    backbone_n_past: i32,

    // flow matching: steps of the ODE solver, <= 0 = model default (yue2 GEN_CODE: 32, minimax_music3 GEN_WAV: 30, voxcpm2 GEN_CODE: 10)
    n_steps: i32,

    // minimax_music3 GEN_CODE: feats holds the backbone hidden rows, cond then uncond with guidance
    // classifier-free guidance scale, <= 0 = model default (minimax_music3 residual codes: 1.5, voxcpm2 GEN_CODE: 2.0)
    cfg_scale: f32,
};

/// Ports `mtmd_gen_out` (mtmd.h:564 @1579b0254).
pub const GenOut = extern struct {
    codes: ?[*]const i32,
    n_codes: usize,
    feats: ?[*]const f32,
    n_feats: usize,
    embd: ?[*]const f32,
    is_eos: bool,
    audio: ?[*]const f32,
    n_samples: usize, // total over all channels
};

/// Ports `mtmd_gen_state_params` (mtmd.h:581 @1579b0254).
pub const GenStateParams = extern struct { seed: u32 };

// -----------------------------------------------------------------------------
// helpers

/// A `std::string` that hands out `c_str()`: the text and a NUL past it.
pub const Str = struct {
    buf: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *Str) void {
        self.buf.deinit(std.heap.c_allocator);
    }

    pub fn slice(self: *const Str) []const u8 {
        return if (self.buf.items.len == 0) "" else self.buf.items[0 .. self.buf.items.len - 1];
    }

    pub fn cStr(self: *const Str) [*:0]const u8 {
        return if (self.buf.items.len == 0) "" else @ptrCast(self.buf.items.ptr);
    }

    pub fn set(self: *Str, s: []const u8) !void {
        self.buf.clearRetainingCapacity();
        if (s.len == 0) return;
        try self.buf.ensureTotalCapacity(std.heap.c_allocator, s.len + 1);
        self.buf.appendSliceAssumeCapacity(s);
        self.buf.appendAssumeCapacity(0);
    }

    pub fn clone(self: *const Str) !Str {
        var out: Str = .{};
        try out.set(self.slice());
        return out;
    }
};

/// `std::vector::data()`: null for a vector that never allocated, as
/// libc++ returns it.
fn dataPtr(comptime T: type, list: *const std.ArrayList(T)) ?[*]T {
    return if (list.capacity == 0) null else list.items.ptr;
}

/// `std::vector::resize`: new elements are zero, old ones kept.
fn resizeZero(comptime T: type, list: *std.ArrayList(T), n: usize) !void {
    const old = list.items.len;
    try list.resize(std.heap.c_allocator, n);
    if (n > old) @memset(list.items[old..], std.mem.zeroes(T));
}

/// `e.what()` of an error caught where the C++ catches `std::exception`.
fn whatOf(e: anyerror) [*:0]const u8 {
    return if (e == error.OutOfMemory) "std::bad_alloc" else mod.clip.what().ptr;
}

/// `size_t += int`: the int converts to `size_t` first.
fn addInt(a: usize, b: c_int) usize {
    return a +% @as(usize, @bitCast(@as(isize, b)));
}

// -----------------------------------------------------------------------------
// serialization

/// Ports `mtmd_serialization` (mtmd.cpp:57 @1579b0254): a byte buffer
/// written and read in native byte order.
const Ser = struct {
    version: u64 = serialization_version,
    data: std.ArrayList(u8) = .empty,
    read_pos: usize = 0, // cursor used when reading

    /// for writing
    fn initWrite(version: u64) !Ser {
        var self: Ser = .{ .version = version };
        try self.write(u64, version);
        return self;
    }

    /// for reading
    fn initRead(version: u64, buf: []const u8) mod.clip.Error!Ser {
        var self: Ser = .{};
        errdefer self.deinit();
        try self.data.appendSlice(std.heap.c_allocator, buf);
        const ver_in = try self.read(u64);
        if (ver_in < serialization_version_min or ver_in > version) return mod.clip.throwStr("version mismatch");
        self.version = ver_in;
        return self;
    }

    fn deinit(self: *Ser) void {
        self.data.deinit(std.heap.c_allocator);
    }

    fn write(self: *Ser, comptime T: type, value: T) !void {
        if (T == bool) return self.write(u8, if (value) 1 else 0);
        try self.data.appendSlice(std.heap.c_allocator, std.mem.asBytes(&value));
    }

    fn read(self: *Ser, comptime T: type) mod.clip.Error!T {
        if (T == bool) return (try self.read(u8)) != 0;
        if (self.read_pos + @sizeOf(T) > self.data.items.len) return mod.clip.throwStr("read OOB");
        var value: T = undefined;
        @memcpy(std.mem.asBytes(&value), self.data.items[self.read_pos..][0..@sizeOf(T)]);
        self.read_pos += @sizeOf(T);
        return value;
    }

    fn writeString(self: *Ser, s: []const u8) !void {
        try self.write(u64, s.len);
        try self.data.appendSlice(std.heap.c_allocator, s);
    }

    fn readString(self: *Ser, out: *Str) mod.clip.Error!void {
        const len = try self.read(u64);
        if (self.read_pos +% len > self.data.items.len) return mod.clip.throwStr("read_string OOB");
        try out.set(self.data.items[self.read_pos..][0..@intCast(len)]);
        self.read_pos += @intCast(len);
    }

    fn remaining(self: *const Ser) usize {
        return self.data.items.len - self.read_pos;
    }
};

/// Ports `serialize` (mtmd.cpp:128 @1579b0254), a member of `mtmd_image_f32`. `buf` is
/// intentionally not serialized: a loaded image is always a placeholder.
fn serializeImage(img: *const mod.impl.ImageF32, ser: *Ser) !void {
    try ser.write(bool, img.add_viewsep);
    try ser.write(bool, img.add_newline);
    try ser.write(i32, img.lead_pad);
    try ser.write(i32, @backingInt(img.suffix_type));
    try ser.write(i32, img.anyres.grid_x);
    try ser.write(i32, img.anyres.grid_y);
    try ser.write(i32, img.anyres.orig_nx);
    try ser.write(i32, img.anyres.orig_ny);
    try ser.write(i32, img.nx_);
    try ser.write(i32, img.ny_);
    try ser.write(i32, img.audio_n_ctx);
}

/// Ports `deserialize` (mtmd.cpp:143 @1579b0254), a member of `mtmd_image_f32`.
fn deserializeImage(img: *mod.impl.ImageF32, ser: *Ser) mod.clip.Error!void {
    img.add_viewsep = try ser.read(bool);
    img.add_newline = try ser.read(bool);
    img.lead_pad = try ser.read(i32);
    if (ser.version >= 3) {
        const suffix_raw = try ser.read(i32);
        if (suffix_raw < 0 or suffix_raw >= @backingInt(mod.impl.SuffixType.count)) return mod.clip.throwStr("invalid suffix type");
        img.suffix_type = @fromBackingInt(suffix_raw);
        img.anyres.grid_x = try ser.read(i32);
        img.anyres.grid_y = try ser.read(i32);
        img.anyres.orig_nx = try ser.read(i32);
        img.anyres.orig_ny = try ser.read(i32);
    }
    img.nx_ = try ser.read(i32);
    img.ny_ = try ser.read(i32);
    if (ser.version >= 5) {
        img.audio_n_ctx = try ser.read(i32);
        if (img.audio_n_ctx < 0 or img.audio_n_ctx > img.nx_) return mod.clip.throwStr("invalid audio_n_ctx");
    }
    img.buf.clearRetainingCapacity(); // always a placeholder after loading
}

/// Ports `serialize` (mtmd.cpp:169 @1579b0254), a member of `mtmd_image_f32_batch`.
fn serializeBatch(b: *const mod.impl.ImageF32Batch, ser: *Ser) !void {
    try ser.write(bool, b.is_audio);
    try ser.write(u64, b.entries.items.len);
    for (b.entries.items) |*e| try serializeImage(e, ser);
}

/// Ports `deserialize` (mtmd.cpp:177 @1579b0254), a member of `mtmd_image_f32_batch`.
fn deserializeBatch(b: *mod.impl.ImageF32Batch, ser: *Ser) mod.clip.Error!void {
    b.is_audio = try ser.read(bool);
    const n = try ser.read(u64);
    const min_entry_bytes = @sizeOf(u8) * 2 + @sizeOf(i32) * 2;
    if (n > ser.remaining() / min_entry_bytes) return mod.clip.throwStr("entries count exceeds buffer size");
    for (b.entries.items) |*e| e.deinit();
    b.entries.clearRetainingCapacity();
    try b.entries.ensureTotalCapacity(std.heap.c_allocator, @intCast(n));
    var i: u64 = 0;
    while (i < n) : (i += 1) {
        var entry: mod.impl.ImageF32 = .{};
        try deserializeImage(&entry, ser);
        b.entries.appendAssumeCapacity(entry);
    }
}

// -----------------------------------------------------------------------------
// bitmaps, tokens and chunks

/// A `std::shared_ptr<const mtmd_gen_ref>`: shared by the voice bitmap, the
/// track it tokenizes to, and every copy of either; `refs` counts the owners.
pub const SharedGenRef = struct {
    refs: std.atomic.Value(usize) = .init(1),
    ref: mod.impl.GenRef = .{},

    /// `std::make_shared<const mtmd_gen_ref>(r)`.
    fn make(r: *const mod.impl.GenRef) !*SharedGenRef {
        const self = try std.heap.c_allocator.create(SharedGenRef);
        self.* = .{};
        errdefer std.heap.c_allocator.destroy(self);
        self.ref = try r.clone();
        return self;
    }

    fn retain(self: *SharedGenRef) *SharedGenRef {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    fn release(self: *SharedGenRef) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        self.ref.deinit();
        std.heap.c_allocator.destroy(self);
    }
};

/// Ports `mtmd_bitmap` (mtmd.cpp:198 @1579b0254). An image is RGB
/// interleaved, `nx * ny * 3` bytes; audio is `nx` F32 samples and `ny = 1`;
/// a voice is `ny` F32 rows of `nx`. No data marks a placeholder.
pub const Bitmap = struct {
    nx: u32 = 0,
    ny: u32 = 0,
    id: Str = .{}, // optional user-defined id, for ex: can be set to image hash, useful for KV cache tracking
    is_audio: bool = false, // true if the bitmap is audio
    is_voice: bool = false,
    gen_ref: ?*SharedGenRef = null, // gen-side reference of a predefined voice, if any
    mergeable: bool = false, // [QWEN_VIDEO] set only on frames of the same video
    is_video: bool = false, // see mtmd_bitmap_set_is_video()
    transcript: Str = .{}, // see mtmd_bitmap_set_transcript()

    // lazy-loaded bitmap
    lazy_callback: LazyCallback = null,
    lazy_user_data: ?*anyopaque = null,

    data: std.ArrayList(u8) = .empty,

    /// The image constructor `mtmd_bitmap` (mtmd.cpp:213 @1579b0254).
    fn createImage(data: ?[*]const u8, nx: u32, ny: u32) !*Bitmap {
        const self = try std.heap.c_allocator.create(Bitmap);
        self.* = .{ .nx = nx, .ny = ny, .is_audio = false };
        if (data) |d| try self.data.appendSlice(std.heap.c_allocator, d[0 .. @as(usize, nx) * ny * 3]);
        return self;
    }

    /// The audio constructor `mtmd_bitmap` (mtmd.cpp:222 @1579b0254).
    fn createAudio(data: ?[*]const u8, n_samples: u32) !*Bitmap {
        const self = try std.heap.c_allocator.create(Bitmap);
        self.* = .{ .nx = n_samples, .ny = 1, .is_audio = true };
        if (data) |d| try self.data.appendSlice(std.heap.c_allocator, d[0 .. @as(usize, n_samples) * @sizeOf(f32)]);
        return self;
    }

    /// Ports `init_voice` (mtmd.cpp:231 @1579b0254), a member of `mtmd_bitmap`.
    fn initVoice(name: []const u8, voice: *const mod.impl.GenVoice, n_embd: u32) !*Bitmap {
        const rows = voice.rows.items;
        const n_rows: u32 = @intCast(rows.len / n_embd);
        const self = try createImage(null, n_embd, n_rows);
        errdefer self.destroy();
        self.is_voice = true;
        if (voice.ref.tokens.items.len != 0) self.gen_ref = try SharedGenRef.make(&voice.ref);
        try self.id.set(name);
        try self.data.appendSlice(std.heap.c_allocator, std.mem.sliceAsBytes(rows[0 .. @as(usize, n_embd) * n_rows]));
        return self;
    }

    fn destroy(self: *Bitmap) void {
        if (self.gen_ref) |g| g.release();
        self.transcript.deinit();
        self.id.deinit();
        self.data.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    pub fn isPlaceholder(self: *const Bitmap) bool {
        return self.data.items.len == 0;
    }

    /// `is_video_frame` (mtmd.cpp:256 @1579b0254).
    fn isVideoFrame(self: *const Bitmap) bool {
        return self.mergeable and self.is_video;
    }

    /// `can_merge_with` (mtmd.cpp:260 @1579b0254): [QWEN_VIDEO] can
    /// (temporal) merge if both are images with same size.
    fn canMergeWith(self: *const Bitmap, other: *const Bitmap) bool {
        return self.mergeable and other.mergeable and
            !self.is_audio and !other.is_audio and
            self.nx == other.nx and self.ny == other.ny;
    }
};

/// Ports `mtmd_pos_type` (mtmd.cpp:272 @1579b0254): position indexing for
/// the decoder model.
pub const PosType = enum(u32) {
    normal, // number of positions equals to number of tokens
    mrope, // qwen-vl mrope style, each image takes max(t,h,w) position indexes
    hunyuanvl, // HunyuanVL mrope + BOI/EOI/newline layout with XD-RoPE dim-3
    sensenova_u1, // U1 uses zero-based H/W and one temporal position per image
    canvas, // MiniCPM-V 4.7: overview + slices in one chunk, sharing one 2D canvas (see ImageTokens.canvasTileGrid)
    _,
};
const pos_type_count: u32 = 5;

/// Ports `mtmd_image_tokens` (mtmd.cpp:282 @1579b0254).
pub const ImageTokens = struct {
    nx: u32 = 0, // number of tokens in x direction
    ny: u32 = 0, // number of tokens in y direction
    pos: PosType = .normal,
    image_idx: u32 = 0, // 0-based position of this image among image chunks in the prompt(used by pos == MTMD_POS_TYPE_HUNYUANVL)
    n_temporal_merge: u32 = 1, // for qwen-vl style temporal merge
    batch_f32: mod.impl.ImageF32Batch = .{}, // preprocessed image patches
    id: Str = .{}, // optional user-defined ID, useful for KV cache tracking

    fn destroy(self: *ImageTokens) void {
        self.batch_f32.deinit();
        self.id.deinit();
        std.heap.c_allocator.destroy(self);
    }

    /// `n_tokens` (mtmd.cpp:288 @1579b0254).
    pub fn nTokens(self: *const ImageTokens) u32 {
        if (self.pos == .hunyuanvl) {
            // [BOI] [row0 tokens + newline] ... [row(ny-1) tokens + newline] [EOI]
            return (self.nx +% 1) *% self.ny +% 2;
        }
        if (self.pos == .canvas) {
            var n: u32 = 0;
            for (self.batch_f32.entries.items, 0..) |*e, k| {
                const g = self.canvasTileGrid(k);
                n +%= g[0] *% g[1] +% @as(u32, @intCast(mod.impl.suffixRows(e.suffix_type).len));
            }
            return n;
        }
        var nz: u32 = @truncate(self.batch_f32.entries.items.len);
        if (self.n_temporal_merge > 1) {
            // [QWEN_VIDEO] this logic is quite ugly, it's mostly to make qwen-vl temporal merge work, can be improved in the future
            if (nz % self.n_temporal_merge != 0) {
                nz = nz / self.n_temporal_merge + 1;
            } else {
                nz = nz / self.n_temporal_merge;
            }
        }
        return self.nx *% self.ny *% nz;
    }

    /// true if one of entries in batch_f32 is a placeholder
    fn isPlaceholder(self: *const ImageTokens) bool {
        for (self.batch_f32.entries.items) |*e| if (e.isPlaceholder()) return true;
        return false;
    }

    /// `canvas_tile_grid` (mtmd.cpp:328 @1579b0254): for `.canvas`, the
    /// entries are [overview, slices row by row] and nx/ny is the token grid
    /// of the last entry; the token grid (w, h) of entry `k`, scaled from its
    /// pixel size.
    fn canvasTileGrid(self: *const ImageTokens, k: usize) [2]u32 {
        const entries = self.batch_f32.entries.items;
        const ref = &entries[entries.len - 1];
        const e = &entries[k];
        return .{
            (@as(u32, @bitCast(e.nx())) *% self.nx) / @as(u32, @bitCast(ref.nx())),
            (@as(u32, @bitCast(e.ny())) *% self.ny) / @as(u32, @bitCast(ref.ny())),
        };
    }

    /// `can_batch_with` (mtmd.cpp:334 @1579b0254): a canvas chunk holds a
    /// whole image group, its layout is not given by nx/ny alone.
    fn canBatchWith(self: *const ImageTokens, other: *const ImageTokens) bool {
        return self.nx == other.nx and self.ny == other.ny and self.pos == other.pos and self.pos != .canvas;
    }

    fn cloneAlloc(self: *const ImageTokens) !*ImageTokens {
        const out = try std.heap.c_allocator.create(ImageTokens);
        out.* = .{
            .nx = self.nx,
            .ny = self.ny,
            .pos = self.pos,
            .image_idx = self.image_idx,
            .n_temporal_merge = self.n_temporal_merge,
        };
        out.batch_f32 = try self.batch_f32.clone();
        out.id = try self.id.clone();
        return out;
    }

    /// `serialize` (mtmd.cpp:351 @1579b0254).
    fn serialize(self: *const ImageTokens, ser: *Ser) !void {
        try ser.write(u32, self.nx);
        try ser.write(u32, self.ny);
        try ser.write(u32, @backingInt(self.pos));
        try ser.write(u32, self.image_idx);
        try ser.write(u32, self.n_temporal_merge);
        try ser.writeString(self.id.slice());
        try serializeBatch(&self.batch_f32, ser);
    }

    /// `deserialize` (mtmd.cpp:361 @1579b0254).
    fn deserialize(self: *ImageTokens, ser: *Ser) mod.clip.Error!void {
        self.nx = try ser.read(u32);
        self.ny = try ser.read(u32);
        const pos_raw = try ser.read(u32);
        if (pos_raw >= pos_type_count) return mod.clip.throwStr("invalid pos type");
        self.pos = @fromBackingInt(@intCast(pos_raw));
        self.image_idx = try ser.read(u32);
        self.n_temporal_merge = try ser.read(u32);
        try ser.readString(&self.id);
        try deserializeBatch(&self.batch_f32, ser);
    }
};

/// Ports `mtmd_audio_source_ptr` (mtmd.cpp:378 @1579b0254), a
/// `std::shared_ptr<mtmd_audio_preproc_out>`: the mel of a clip is computed by
/// its first encode, its chunks share the result. `refs` counts the owners.
pub const AudioSource = struct {
    refs: std.atomic.Value(usize) = .init(1),
    out: mod.audio.PreprocOut = .{},

    fn create() !*AudioSource {
        const self = try std.heap.c_allocator.create(AudioSource);
        self.* = .{};
        return self;
    }

    fn ref(self: *AudioSource) *AudioSource {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    fn unref(self: *AudioSource) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        self.out.deinit();
        std.heap.c_allocator.destroy(self);
    }
};

/// Ports `mtmd_audio_track` (mtmd.cpp:382 @1579b0254): an audio track split
/// across chunks (e.g. the soundtrack of a video): it is encoded once, as one
/// clip, and every chunk takes its rows of it. Shared as the C++'s `shared_ptr`
/// shares it, `refs` counting the owners.
pub const AudioTrack = struct {
    refs: std.atomic.Value(usize) = .init(1),
    batch_f32: mod.impl.ImageF32Batch = .{}, // the mel of the whole track
    source: ?*AudioSource = null,
    n_tokens: u32 = 0,
    embd: std.ArrayList(f32) = .empty, // filled by the first encode
    gen_ref: ?*SharedGenRef = null, // gen-side reference of a predefined voice, if any

    fn ref(self: *AudioTrack) *AudioTrack {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    fn unref(self: *AudioTrack) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        if (self.gen_ref) |g| g.release();
        self.embd.deinit(std.heap.c_allocator);
        if (self.source) |src| src.unref();
        self.batch_f32.deinit();
        std.heap.c_allocator.destroy(self);
    }
};

/// Ports `mtmd_audio_tokens` (mtmd.cpp:390 @1579b0254).
pub const AudioTokens = struct {
    n_tokens: u32 = 0, // number of tokens
    batch_f32: mod.impl.ImageF32Batch = .{}, // preprocessed image patches
    id: Str = .{}, // optional user-defined ID, useful for KV cache tracking

    source: ?*AudioSource = null, // if set, batch_f32 has the shape of the mel of chunk source_idx
    source_idx: u32 = 0,

    // a slice of a track: the rows [row_begin, row_begin + n_tokens) of it, batch_f32 is unused
    track: ?*AudioTrack = null,
    row_begin: u32 = 0,

    fn destroy(self: *AudioTokens) void {
        if (self.track) |t| t.unref();
        if (self.source) |src| src.unref();
        self.batch_f32.deinit();
        self.id.deinit();
        std.heap.c_allocator.destroy(self);
    }

    /// true if one of entries in batch_f32 is a placeholder
    fn isPlaceholder(self: *const AudioTokens) bool {
        if (self.source != null or (self.track != null and self.track.?.source != null)) {
            return false;
        }
        if (self.track) |t| {
            if (t.batch_f32.entries.items.len == 0) return t.embd.items.len == 0; // a voice: its rows are not serialized
        }
        const batch = if (self.track) |t| &t.batch_f32 else &self.batch_f32;
        for (batch.entries.items) |*e| if (e.isPlaceholder()) return true;
        return false;
    }

    fn cloneAlloc(self: *const AudioTokens) !*AudioTokens {
        const out = try std.heap.c_allocator.create(AudioTokens);
        out.* = .{ .n_tokens = self.n_tokens, .row_begin = self.row_begin, .source_idx = self.source_idx };
        out.batch_f32 = try self.batch_f32.clone();
        out.id = try self.id.clone();
        if (self.source) |src| out.source = src.ref();
        if (self.track) |t| out.track = t.ref();
        return out;
    }

    /// `serialize` (mtmd.cpp:430 @1579b0254).
    fn serialize(self: *const AudioTokens, ser: *Ser) !void {
        try ser.write(u32, self.n_tokens);
        try ser.writeString(self.id.slice());
        try serializeBatch(&self.batch_f32, ser);
        // a slice keeps its own copy of the track
        try ser.write(bool, self.track != null);
        if (self.track) |t| {
            try ser.write(u32, self.row_begin);
            try ser.write(u32, t.n_tokens);
            try serializeBatch(&t.batch_f32, ser);
        }
    }

    /// `deserialize` (mtmd.cpp:443 @1579b0254).
    fn deserialize(self: *AudioTokens, ser: *Ser) mod.clip.Error!void {
        self.n_tokens = try ser.read(u32);
        try ser.readString(&self.id);
        try deserializeBatch(&self.batch_f32, ser);
        if (self.track) |t| t.unref();
        self.track = null;
        if (ser.version >= 4 and try ser.read(bool)) {
            self.row_begin = try ser.read(u32);
            const t = try std.heap.c_allocator.create(AudioTrack);
            t.* = .{};
            self.track = t;
            t.n_tokens = try ser.read(u32);
            try deserializeBatch(&t.batch_f32, ser);
        }
        if (self.source) |src| src.unref();
        self.source = null;
    }
};

/// Ports `mtmd_input_chunk` (mtmd.cpp:459 @1579b0254).
pub const InputChunk = struct {
    type: ChunkType = .text,
    tokens_text: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    tokens_image: ?*ImageTokens = null,
    tokens_audio: ?*AudioTokens = null,

    fn deinit(self: *InputChunk) void {
        self.tokens_text.deinit(std.heap.c_allocator);
        if (self.tokens_image) |t| t.destroy();
        if (self.tokens_audio) |t| t.destroy();
        self.* = .{};
    }

    /// `can_batch_with` (mtmd.cpp:465 @1579b0254).
    fn canBatchWith(self: *const InputChunk, other: *const InputChunk) bool {
        if (self.type != other.type) return false;
        if (self.tokens_image != null and other.tokens_image != null) {
            return self.tokens_image.?.canBatchWith(other.tokens_image.?);
        }
        // TODO: allow batching audio chunks of the same size
        return false;
    }

    /// `is_placeholder` (mtmd.cpp:479 @1579b0254).
    fn isPlaceholder(self: *const InputChunk) bool {
        if (self.type == .image) {
            return self.tokens_image != null and self.tokens_image.?.isPlaceholder();
        } else if (self.type == .audio) {
            return self.tokens_audio != null and self.tokens_audio.?.isPlaceholder();
        }
        return false;
    }

    /// `serialize` (mtmd.cpp:488 @1579b0254).
    fn serialize(self: *const InputChunk, ser: *Ser) !void {
        try ser.write(u32, @bitCast(@backingInt(self.type)));

        try ser.write(u64, self.tokens_text.items.len);
        for (self.tokens_text.items) |tok| try ser.write(i32, tok);

        try ser.write(bool, self.tokens_image != null);
        if (self.tokens_image) |t| try t.serialize(ser);

        try ser.write(bool, self.tokens_audio != null);
        if (self.tokens_audio) |t| try t.serialize(ser);
    }

    /// `deserialize` (mtmd.cpp:507 @1579b0254).
    fn deserialize(self: *InputChunk, ser: *Ser) mod.clip.Error!void {
        const type_raw = try ser.read(u32);
        if (type_raw >= chunk_type_count) return mod.clip.throwStr("invalid chunk type");
        self.type = @fromBackingInt(@intCast(@as(c_int, @intCast(type_raw))));

        const n_tokens_text = try ser.read(u64);
        // reject before resize() so a tiny corrupted/malicious buffer can't force a huge allocation
        if (n_tokens_text > ser.remaining() / @sizeOf(i32)) return mod.clip.throwStr("tokens_text length exceeds buffer size");
        try resizeZero(llama.impl.llama_c.llama_token, &self.tokens_text, @intCast(n_tokens_text));
        for (self.tokens_text.items) |*t| t.* = try ser.read(i32);

        if (try ser.read(bool)) {
            const t = try std.heap.c_allocator.create(ImageTokens);
            t.* = .{};
            if (self.tokens_image) |old| old.destroy();
            self.tokens_image = t;
            try t.deserialize(ser);
        } else if (self.tokens_image) |old| {
            old.destroy();
            self.tokens_image = null;
        }

        if (try ser.read(bool)) {
            const t = try std.heap.c_allocator.create(AudioTokens);
            t.* = .{};
            if (self.tokens_audio) |old| old.destroy();
            self.tokens_audio = t;
            try t.deserialize(ser);
        } else if (self.tokens_audio) |old| {
            old.destroy();
            self.tokens_audio = null;
        }

        // catch buffers where the declared type doesn't match which payload is actually present,
        // so a mismatched chunk can't slip through and null-deref/abort later in an accessor
        if (self.type == .image and self.tokens_image == null) return mod.clip.throwStr("type is IMAGE but tokens_image is missing");
        if (self.type == .audio and self.tokens_audio == null) return mod.clip.throwStr("type is AUDIO but tokens_audio is missing");
    }
};

/// Ports `mtmd_input_chunks` (mtmd.cpp:549 @1579b0254).
pub const InputChunks = struct {
    entries: std.ArrayList(InputChunk) = .empty,

    fn clear(self: *InputChunks) void {
        for (self.entries.items) |*e| e.deinit();
        self.entries.clearRetainingCapacity();
    }

    fn deinit(self: *InputChunks) void {
        self.clear();
        self.entries.deinit(std.heap.c_allocator);
    }
};

/// Ports `mtmd_batch` (mtmd.cpp:553 @1579b0254).
pub const Batch = struct {
    ctx: *Context,
    entries: std.ArrayList(*const InputChunk) = .empty,
    output_embd: std.ArrayList(f32) = .empty, // aggregated output embedding for the whole batch

    fn nTokens(self: *const Batch) i32 {
        var n: i32 = 0;
        for (self.entries.items) |chunk| {
            n = @truncate(@as(isize, n) +% @as(isize, @bitCast(mtmd_input_chunk_get_n_tokens(chunk))));
        }
        return n;
    }
};

/// Ports `mtmd_slice_tmpl` (mtmd.cpp:569 @1579b0254): where some llava-uhd
/// models put special tokens around image embeddings.
const SliceTmpl = enum { none, minicpmv_2_5, minicpmv_2_6, llama4, idefics3, lfm2, step3vl };

/// Ports `mtmd_default_marker` (mtmd.cpp:579 @1579b0254).
pub fn mtmd_default_marker() callconv(.c) [*:0]const u8 {
    return "<__media__>";
}

/// Ports `mtmd_to_flash_attn_type` (mtmd.cpp:583 @1579b0254).
fn toFlashAttnType(t: llama.impl.llama_c.enum_llama_flash_attn_type) mod.impl.FlashAttnType {
    return switch (t) {
        llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_AUTO => .auto,
        llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_DISABLED => .disabled,
        llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_ENABLED => .enabled,
        else => .auto,
    };
}

/// Ports `mtmd_context_params_default` (mtmd.cpp:592 @1579b0254).
pub fn mtmd_context_params_default() callconv(.c) ContextParams {
    return .{
        .use_gpu = true,
        .device = null,
        .print_timings = true,
        .n_threads = 4,
        .image_marker = null,
        .media_marker = mtmd_default_marker(),
        .flash_attn_type = llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_AUTO,
        .warmup = true,
        .image_min_tokens = -1,
        .image_max_tokens = -1,
        .cb_eval = null,
        .cb_eval_user_data = null,
        .batch_max_tokens = 1024,
        .progress_callback = null,
        .progress_callback_user_data = null,
    };
}

// -----------------------------------------------------------------------------
// the context

/// Ports `cbx_is_mtl` (mtmd.cpp:614 @1579b0254): chatterbox multilingual
/// has a perceiver in its conditioning encoder (speaker encoding context).
fn cbxIsMtl(model: *const mod.model.Model) bool {
    return mod.clip.cbxReadTensor(model, "a.cenc.perceiver.pre_attention_query", null, 0) > 0;
}

/// Ports `mtmd_owned_llama_source` (mtmd.cpp:620 @1579b0254): a stage of the
/// mmproj that is a libllama text model, its layers stored under a prefix
/// with the libllama names. libllama loads them from a synthetic GGUF that
/// holds the arch hparams; the tensor data is read from the mmproj file.
///
/// The C++'s `set_tensor_data` throws on a bad tensor, and libllama's loader
/// catches it and fails the load. A C callback cannot unwind, so the first
/// failure is kept in `failed` and every later tensor is skipped; the caller
/// fails the load once libllama returns.
const OwnedLlamaSource = struct {
    f: ?*std.c.FILE = null,
    tensors: std.StringHashMapUnmanaged(struct { off: usize, size: usize }) = .empty, // name in the synthetic model -> offset and size in the mmproj, keys owned
    failed: bool = false,
    what: [256]u8 = undefined,
    what_len: usize = 0,

    fn deinit(self: *OwnedLlamaSource) void {
        var it = self.tensors.keyIterator();
        while (it.next()) |k| std.heap.c_allocator.free(k.*);
        self.tensors.deinit(std.heap.c_allocator);
        if (self.f) |f| _ = std.c.fclose(f);
    }

    fn fail(self: *OwnedLlamaSource, comptime fmt: [*:0]const u8, args: anytype) void {
        if (self.failed) return;
        self.failed = true;
        const n = @call(.auto, stdlib.libc.snprintf, .{ &self.what, self.what.len, fmt } ++ args);
        self.what_len = @min(@as(usize, @intCast(@max(n, 0))), self.what.len - 1);
    }
};

/// Ports `mtmd_owned_llama_set_tensor_data` (mtmd.cpp:625 @1579b0254): reads
/// a tensor of the synthetic model from the mmproj, or gives an optional
/// tensor libllama creates by itself a neutral value (scale = 1, dense_2 =
/// identity, others = 0). Any other missing tensor is an error: a weight left
/// at 0 gives wrong output without any error.
fn ownedLlamaSetTensorData(t: ?*llama.impl.llama_c.ggml_tensor, user_data: ?*anyopaque) callconv(.c) void {
    const src: *OwnedLlamaSource = @ptrCast(@alignCast(user_data.?));
    if (src.failed) return;
    const tensor = t.?;
    const nbytes = llama.impl.llama_c.ggml_nbytes(tensor);
    const buf = std.heap.c_allocator.alloc(u8, nbytes) catch oom();
    defer std.heap.c_allocator.free(buf);
    @memset(buf, 0);
    const name = std.mem.sliceTo(&tensor.name, 0);
    if (src.tensors.get(name)) |ent| {
        if (ent.size != buf.len) {
            src.fail("unexpected size of %s", .{&tensor.name});
            return;
        }
        if (stdlib.libc.fseeko(src.f, @intCast(ent.off), 0) != 0 or std.c.fread(buf.ptr, 1, buf.len, src.f.?) != buf.len) {
            src.fail("failed to read %s", .{&tensor.name});
            return;
        }
    } else {
        // optional tensors that libllama creates by itself, give them neutral values (scale = 1, dense_2 = identity, others = 0)
        // any other missing tensor is an error: a weight left at 0 gives wrong output without any error
        // (e.g. a model built from metadata has separate q, k, v and no fused qkv)
        const optional = std.mem.endsWith(u8, name, "scale") or std.mem.endsWith(u8, name, ".bias") or std.mem.eql(u8, name, "dense_2.weight") or
            std.mem.eql(u8, name, "cls.output.weight") or // Qwen3 reranking head, unused by YuE2 NAR
            std.mem.eql(u8, name, "rope_freqs.weight") or // granite, voxcpm2 residual LM
            std.mem.eql(u8, name, "token_embd.weight") or std.mem.eql(u8, name, "output.weight"); // inputs are embedding rows, outputs are hidden states
        if (!optional or tensor.type != llama.impl.llama_c.GGML_TYPE_F32) {
            src.fail("tensor %s is missing from the mmproj", .{&tensor.name});
            return;
        }
        const w: [*]f32 = @ptrCast(@alignCast(buf.ptr));
        const n: usize = @intCast(llama.impl.llama_c.ggml_nelements(tensor));
        if (std.mem.endsWith(u8, name, "scale") or std.mem.eql(u8, name, "rope_freqs.weight")) {
            @memset(w[0..n], 1.0);
        } else if (std.mem.eql(u8, name, "dense_2.weight")) {
            mod.impl.ggmlAssert(tensor.ne[0] == tensor.ne[1], "mtmd.cpp", 657, "t->ne[0] == t->ne[1]");
            const ne0: usize = @intCast(tensor.ne[0]);
            for (0..ne0) |i| w[i * ne0 + i] = 1.0;
        }
    }
    llama.impl.llama_c.ggml_backend_tensor_set(tensor, buf.ptr, 0, buf.len);
}

/// `llama_arch_kv_name(arch, kv).c_str()`: the arch-resolved GGUF key of a
/// KV id, NUL terminated, for the synthetic GGUFs of the owned llama stages.
pub const ArchKey = struct {
    buf: [llama.arch.max_name + 1:0]u8 = undefined,

    pub fn init(arch: llama.arch_table.Arch, kv: llama.arch_table.Kv) ArchKey {
        const name = llama.api.model.llama_arch_kv_name(arch, kv);
        var k: ArchKey = .{};
        @memcpy(k.buf[0..name.len], name.slice());
        k.buf[name.len] = 0;
        return k;
    }

    pub fn ptr(self: *const ArchKey) [*:0]const u8 {
        return @ptrCast(&self.buf);
    }
};

/// Ports `mtmd_owned_llama_load` (mtmd.cpp:667 @1579b0254): the layers of an
/// owned llama stage, the tensors `<prefix>blk.*` and `<prefix>output_norm.*`
/// of the mmproj, loaded by libllama with the hparams in `gdst`.
///
/// Parameters: `fname` the mmproj path; `device` the device to place the
/// layers on (null or CPU keeps them on the CPU); `gdst` the synthetic GGUF,
/// borrowed and extended with the tensor infos; `prefix` their name prefix;
/// `n_tensors` receives their count.
/// Return: the model, owned by the caller (`llama_model_free`).
pub fn ownedLlamaLoad(fname: [*:0]const u8, device: llama.impl.llama_c.ggml_backend_dev_t, gdst: ?*llama.impl.llama_c.struct_gguf_context, prefix: []const u8, n_tensors: *usize) mod.clip.Error!*llama.impl.llama_c.struct_llama_model {
    var meta: ?*llama.impl.llama_c.ggml_context = null;
    const gparams: llama.impl.llama_c.struct_gguf_init_params = .{ .no_alloc = true, .ctx = &meta };
    const gsrc = llama.impl.llama_c.gguf_init_from_file(fname, gparams);
    defer if (meta != null) llama.impl.llama_c.ggml_free(meta);
    defer if (gsrc != null) llama.impl.llama_c.gguf_free(gsrc);
    if (gsrc == null) {
        return mod.clip.throwErr("failed to read %s", .{fname});
    }

    var src: OwnedLlamaSource = .{};
    defer src.deinit();
    var blk_prefix: std.ArrayList(u8) = .empty;
    defer blk_prefix.deinit(std.heap.c_allocator);
    try blk_prefix.print(std.heap.c_allocator, "{s}blk.", .{prefix});
    var norm_prefix: std.ArrayList(u8) = .empty;
    defer norm_prefix.deinit(std.heap.c_allocator);
    try norm_prefix.print(std.heap.c_allocator, "{s}output_norm.", .{prefix});
    var i: i64 = 0;
    while (i < llama.impl.llama_c.gguf_get_n_tensors(gsrc)) : (i += 1) {
        const name = std.mem.span(llama.impl.llama_c.gguf_get_tensor_name(gsrc, i));
        if (!std.mem.startsWith(u8, name, blk_prefix.items) and !std.mem.startsWith(u8, name, norm_prefix.items)) {
            continue;
        }
        // the synthetic model only takes the type from here, the shapes come from the hparams
        var t = llama.impl.llama_c.ggml_get_tensor(meta, name.ptr).*;
        var sub: [llama.impl.llama_c.GGML_MAX_NAME]u8 = @splat(0);
        const rest = name[prefix.len..];
        @memcpy(sub[0..@min(rest.len, sub.len - 1)], rest[0..@min(rest.len, sub.len - 1)]);
        _ = llama.impl.llama_c.ggml_set_name(&t, &sub);
        llama.impl.llama_c.gguf_add_tensor(gdst, &t);
        const key = try std.heap.c_allocator.dupe(u8, std.mem.sliceTo(&t.name, 0));
        const gop = try src.tensors.getOrPut(std.heap.c_allocator, key);
        if (gop.found_existing) std.heap.c_allocator.free(key);
        gop.value_ptr.* = .{ .off = llama.impl.llama_c.gguf_get_data_offset(gsrc) + llama.impl.llama_c.gguf_get_tensor_offset(gsrc, i), .size = llama.impl.llama_c.ggml_nbytes(&t) };
    }
    n_tensors.* = src.tensors.count();
    src.f = std.c.fopen(fname, "rb");
    if (src.f == null) {
        return mod.clip.throwErr("failed to open %s", .{fname});
    }

    var mparams = llama.api.model.llama_model_default_params();
    var devs: [2]llama.impl.llama_c.ggml_backend_dev_t = .{ device, null };
    if (device != null and llama.impl.llama_c.ggml_backend_dev_type(device) != llama.impl.llama_c.GGML_BACKEND_DEVICE_TYPE_CPU) {
        mparams.devices = &devs;
        mparams.n_gpu_layers = -1;
    } else {
        mparams.n_gpu_layers = 0;
    }
    const model = llama.api.llama.llama_model_init_from_user(gdst, ownedLlamaSetTensorData, &src, mparams);
    if (model != null and src.failed) {
        // the C++ throw inside libllama's loader fails the load
        llama.api.model.llama_model_free(model);
        mod.impl.logErr("%s: error loading model: %.*s\n", .{ "mtmd_owned_llama_load", @as(c_int, @intCast(src.what_len)), &src.what });
        return mod.clip.throwErr("failed to load the layers under %.*s", .{ @as(c_int, @intCast(prefix.len)), prefix.ptr });
    }
    return model orelse mod.clip.throwErr("failed to load the layers under %.*s", .{ @as(c_int, @intCast(prefix.len)), prefix.ptr });
}

/// Ports `mtmd_yue2_nar_load` (mtmd.cpp:711 @1579b0254): the yue2 NAR
/// layers, a qwen3 text model under `a.gen.nar.`.
///
/// Parameters: `fname` the mmproj path; `device` where the layers go;
/// `hparams` the gen model's hparams.
/// Return: the model, owned by the caller (`llama_model_free`).
fn yue2NarLoad(fname: [*:0]const u8, device: llama.impl.llama_c.ggml_backend_dev_t, hparams: *const mod.model.Hparams) mod.clip.Error!*llama.impl.llama_c.struct_llama_model {
    const arch: llama.arch_table.Arch = .qwen3;
    const gdst = llama.impl.llama_c.gguf_init_empty();
    defer llama.impl.llama_c.gguf_free(gdst);
    const K = struct {
        fn key(kv: llama.arch_table.Kv) ArchKey {
            return ArchKey.init(.qwen3, kv);
        }
    };
    const g = mod.models.yue2_gen;
    llama.impl.llama_c.gguf_set_val_str(gdst, K.key(.general_architecture).ptr(), llama.api.model.llama_arch_name(arch).ptr);
    llama.impl.llama_c.gguf_set_val_str(gdst, K.key(.tokenizer_model).ptr(), "none");
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.vocab_size).ptr(), 1);
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.context_length).ptr(), g.n_ctx_max);
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.embedding_length).ptr(), @bitCast(hparams.n_embd));
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.feed_forward_length).ptr(), @bitCast(hparams.n_ff));
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.block_count).ptr(), @bitCast(hparams.n_layer));
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.attention_head_count).ptr(), @bitCast(hparams.n_head));
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.attention_head_count_kv).ptr(), @bitCast(hparams.n_head_kv));
    llama.impl.llama_c.gguf_set_val_f32(gdst, K.key(.attention_layernorm_rms_eps).ptr(), hparams.eps);
    llama.impl.llama_c.gguf_set_val_f32(gdst, K.key(.rope_freq_base).ptr(), g.rope_theta);

    var n_tensors: usize = 0;
    const model = try ownedLlamaLoad(fname, device, gdst, "a.gen.nar.", &n_tensors);
    if (n_tensors != @as(usize, @intCast(hparams.n_layer)) * 11 + 1) {
        llama.api.model.llama_model_free(model);
        return mod.clip.throwStr("yue2: unexpected NAR tensors in the mmproj");
    }
    return model;
}

/// Ports `mtmd_voxcpm2_res_load` (mtmd.cpp:764 @1579b0254): the voxcpm2
/// residual LM, a granite text model with RoPE off under `a.gen.res.`; its
/// sizes come from the tensor shapes.
///
/// Parameters: `fname` the mmproj path; `device` where the layers go;
/// `hparams` the gen model's hparams.
/// Return: the model, owned by the caller (`llama_model_free`).
fn voxcpm2ResLoad(fname: [*:0]const u8, device: llama.impl.llama_c.ggml_backend_dev_t, hparams: *const mod.model.Hparams) mod.clip.Error!*llama.impl.llama_c.struct_llama_model {
    const g = mod.models.voxcpm2_gen;
    var meta: ?*llama.impl.llama_c.ggml_context = null;
    const gparams: llama.impl.llama_c.struct_gguf_init_params = .{ .no_alloc = true, .ctx = &meta };
    const gsrc = llama.impl.llama_c.gguf_init_from_file(fname, gparams);
    defer if (meta != null) llama.impl.llama_c.ggml_free(meta);
    defer if (gsrc != null) llama.impl.llama_c.gguf_free(gsrc);
    if (gsrc == null) {
        return mod.clip.throwErr("failed to read %s", .{fname});
    }
    const Shape = struct {
        fn get(m: ?*llama.impl.llama_c.ggml_context, name: [*:0]const u8) mod.clip.Error!*const llama.impl.llama_c.ggml_tensor {
            return llama.impl.llama_c.ggml_get_tensor(m, name) orelse mod.clip.throwErr("voxcpm2: missing tensor %s", .{name});
        }
    };
    var n_layer: u32 = 0;
    while (true) {
        var nb: [64]u8 = undefined;
        const name = std.fmt.bufPrintSentinel(&nb, "a.gen.res.blk.{d}.attn_norm.weight", .{n_layer}, 0) catch unreachable;
        if (llama.impl.llama_c.ggml_get_tensor(meta, name.ptr) == null) break;
        n_layer += 1;
    }
    const q = try Shape.get(meta, "a.gen.res.blk.0.attn_q.weight");
    const k = try Shape.get(meta, "a.gen.res.blk.0.attn_k.weight");
    const gate = try Shape.get(meta, "a.gen.res.blk.0.ffn_gate.weight");
    if (@rem(q.ne[1], g.head_dim) != 0 or @rem(k.ne[1], g.head_dim) != 0) {
        return mod.clip.throwErr("voxcpm2: the residual LM heads are not of size %d", .{@as(c_int, g.head_dim)});
    }

    const arch: llama.arch_table.Arch = .granite;
    const dst = llama.impl.llama_c.gguf_init_empty();
    defer llama.impl.llama_c.gguf_free(dst);
    const K = struct {
        fn key(kv: llama.arch_table.Kv) ArchKey {
            return ArchKey.init(.granite, kv);
        }
    };
    llama.impl.llama_c.gguf_set_val_str(dst, K.key(.general_architecture).ptr(), llama.api.model.llama_arch_name(arch).ptr);
    llama.impl.llama_c.gguf_set_val_str(dst, K.key(.tokenizer_model).ptr(), "none");
    llama.impl.llama_c.gguf_set_val_u32(dst, K.key(.vocab_size).ptr(), 1);
    llama.impl.llama_c.gguf_set_val_u32(dst, K.key(.context_length).ptr(), g.n_ctx_res);
    llama.impl.llama_c.gguf_set_val_u32(dst, K.key(.embedding_length).ptr(), @intCast(q.ne[0]));
    llama.impl.llama_c.gguf_set_val_u32(dst, K.key(.feed_forward_length).ptr(), @intCast(gate.ne[1]));
    llama.impl.llama_c.gguf_set_val_u32(dst, K.key(.block_count).ptr(), n_layer);
    llama.impl.llama_c.gguf_set_val_u32(dst, K.key(.attention_head_count).ptr(), @intCast(@divTrunc(q.ne[1], g.head_dim)));
    llama.impl.llama_c.gguf_set_val_u32(dst, K.key(.attention_head_count_kv).ptr(), @intCast(@divTrunc(k.ne[1], g.head_dim)));
    llama.impl.llama_c.gguf_set_val_u32(dst, K.key(.attention_key_length).ptr(), g.head_dim); // kv_channels, may differ from n_embd / n_head
    llama.impl.llama_c.gguf_set_val_u32(dst, K.key(.attention_value_length).ptr(), g.head_dim);
    llama.impl.llama_c.gguf_set_val_f32(dst, K.key(.attention_layernorm_rms_eps).ptr(), hparams.eps);
    llama.impl.llama_c.gguf_set_val_f32(dst, K.key(.logit_scale).ptr(), 1.0);
    llama.impl.llama_c.gguf_set_val_bool(dst, K.key(.rope_scaling_finetuned).ptr(), false);

    var n_tensors: usize = 0;
    const model = try ownedLlamaLoad(fname, device, dst, "a.gen.res.", &n_tensors);
    if (n_tensors != @as(usize, n_layer) * 9 + 1) {
        llama.api.model.llama_model_free(model);
        return mod.clip.throwStr("voxcpm2: unexpected residual LM tensors in the mmproj");
    }
    return model;
}

/// Ports `mtmd_tiny_voca_stack_load` (mtmd.cpp:737 @1579b0254): a tiny-voca
/// frame stack (prosody or acoustic), the same arch as the text model, under
/// `prefix`.
///
/// Parameters: `fname` the mmproj path; `device` where the layers go;
/// `hparams` the gen model's hparams; `prefix` the tensor prefix; `n_layer`
/// the stack's depth.
/// Return: the model, owned by the caller (`llama_model_free`).
fn tinyVocaStackLoad(fname: [*:0]const u8, device: llama.impl.llama_c.ggml_backend_dev_t, hparams: *const mod.model.Hparams, prefix: [:0]const u8, n_layer: c_int) mod.clip.Error!*llama.impl.llama_c.struct_llama_model {
    const arch: llama.arch_table.Arch = .tiny_voca;
    const gdst = llama.impl.llama_c.gguf_init_empty();
    defer llama.impl.llama_c.gguf_free(gdst);
    const K = struct {
        fn key(kv: llama.arch_table.Kv) ArchKey {
            return ArchKey.init(.tiny_voca, kv);
        }
    };
    const g = mod.models.tiny_voca;
    llama.impl.llama_c.gguf_set_val_str(gdst, K.key(.general_architecture).ptr(), llama.api.model.llama_arch_name(arch).ptr);
    llama.impl.llama_c.gguf_set_val_str(gdst, K.key(.tokenizer_model).ptr(), "none");
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.vocab_size).ptr(), 1);
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.context_length).ptr(), g.n_max_frames);
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.embedding_length).ptr(), @bitCast(hparams.n_embd));
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.feed_forward_length).ptr(), @bitCast(hparams.n_ff));
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.block_count).ptr(), @bitCast(n_layer));
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.attention_head_count).ptr(), @bitCast(hparams.n_head));
    llama.impl.llama_c.gguf_set_val_u32(gdst, K.key(.attention_head_count_kv).ptr(), @bitCast(hparams.n_head));
    llama.impl.llama_c.gguf_set_val_f32(gdst, K.key(.attention_layernorm_eps).ptr(), hparams.eps);
    llama.impl.llama_c.gguf_set_val_f32(gdst, K.key(.rope_freq_base).ptr(), g.rope_theta);
    llama.impl.llama_c.gguf_set_val_bool(gdst, K.key(.attention_causal).ptr(), false);

    var n_tensors: usize = 0;
    const model = try ownedLlamaLoad(fname, device, gdst, prefix, &n_tensors);
    if (n_tensors != @as(usize, @intCast(n_layer)) * 18 + 2) {
        llama.api.model.llama_model_free(model);
        return mod.clip.throwErr("tiny_voca: unexpected tensors under %s in the mmproj", .{prefix.ptr});
    }
    return model;
}

/// Ports `mtmd_context` (mtmd.cpp:819 @1579b0254).
pub const Context = struct {
    // must outlive the subcontexts below
    models: mod.clip.Models = .{},
    backends: ?*mod.clip.Backends = null, // shared by the subcontexts

    // held by every public function that runs a graph, the internals never lock
    compute_mutex: stdlib.sync.Mutex = .{},

    ctx_v: ?*mod.clip.Ctx = null, // vision
    ctx_a: ?*mod.clip.Ctx = null, // audio
    out_embd: std.ArrayList(f32) = .empty, // image embedding vector

    // generation context
    ctx_gen_a: ?*mod.clip.Ctx = null, // audio

    // yue2: the NAR layers, run on a llama_context of their own, see mtmd_gen_flow_yue2()
    yue2_nar: ?*llama.impl.llama_c.struct_llama_model = null,
    yue2_flash_attn: llama.impl.llama_c.enum_llama_flash_attn_type = llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_AUTO,

    // voxcpm2: the residual LM, each gen state has a llama_context of it, see mtmd_gen_code_voxcpm2()
    voxcpm2_res: ?*llama.impl.llama_c.struct_llama_model = null,
    voxcpm2_flash_attn: llama.impl.llama_c.enum_llama_flash_attn_type = llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_AUTO,

    // tiny-voca: the frame stacks, run on llama_contexts of their own, see mtmd_gen_wav_tiny_voca()
    tiny_voca_prosody: ?*llama.impl.llama_c.struct_llama_model = null,
    tiny_voca_acoustic: ?*llama.impl.llama_c.struct_llama_model = null,
    tiny_voca_flash_attn: llama.impl.llama_c.enum_llama_flash_attn_type = llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_AUTO,

    // gen-side reference data of the last encoded chunk (chatterbox), see mtmd_gen_state_set_ref()
    gen_ref: mod.impl.GenRef = .{},

    print_timings: bool = false,
    n_threads: c_int = 0,
    media_marker: Str = .{},
    n_embd_text: c_int = -1, // -1 means llm context not provided, skip checking this
    vocab: ?*const llama.impl.llama_c.struct_llama_vocab = null, // can be nullptr if text_model is not provided
    text_model: ?*const llama.impl.llama_c.struct_llama_model = null, // for the token embeddings of mtmd_audio_stream
    // The C++ leaves this indeterminate without a text model; `normal` is
    // what fresh heap memory gives.
    pos_type: PosType = .normal,

    // these are not token, but strings used to mark the beginning and end of image/audio embeddings
    img_beg: []const u8 = "",
    img_end: []const u8 = "",
    aud_beg: []const u8 = "",
    aud_end: []const u8 = "",
    vid_beg: []const u8 = "", // wraps a whole video (lazy bitmap with is_video)
    vid_end: []const u8 = "",

    // for llava-uhd style models, we need special tokens in-between slices
    // minicpmv calls them "slices", llama 4 calls them "tiles"
    slice_tmpl: SliceTmpl = .none,
    tok_ov_img_start: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // overview image
    tok_ov_img_end: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // overview image
    tok_slices_start: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // start of all slices
    tok_slices_end: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // end of all slices
    tok_sli_img_start: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // single slice start
    tok_sli_img_end: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // single slice end
    tok_sli_img_mid: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // between 2 slices
    tok_row_end: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // end of row
    tok_row_end_trail: bool = false,
    ov_img_first: bool = false,

    // MiniCPM-V 4.6/4.7 prepends an <image_id>N</image_id> tag before <image>
    has_prompt_img_id: bool = false,

    // Kimi-K3.1 writes the original image size after img_beg
    has_prompt_img_size: bool = false,

    // string template for slice image delimiters with row/col (idefics3)
    sli_img_start_tmpl: ?[*:0]const u8 = null,

    audio_preproc: ?mod.audio.Preprocessor = null,
    image_preproc: ?mod.image.Preprocessor = null,

    // batching
    batch_max_tokens: i32 = 0,

    /// The constructor `mtmd_context` (mtmd.cpp:897 @1579b0254). A throw leaks the clip
    /// contexts as the C++'s does -- its destructor never runs for an
    /// object whose constructor threw, and the pointers are raw -- so that
    /// freeing them logs nothing upstream does not.
    fn create(mmproj_fname: [*:0]const u8, text_model: ?*const llama.impl.llama_c.struct_llama_model, ctx_params: *const ContextParams, no_alloc: bool) mod.clip.Error!*Context {
        const self = try std.heap.c_allocator.create(Context);
        self.* = .{};
        // errdefers run last-registered first: the members go before the
        // object that holds them
        errdefer std.heap.c_allocator.destroy(self);
        errdefer self.deinitMembers();

        self.print_timings = ctx_params.print_timings;
        self.n_threads = ctx_params.n_threads;
        // `std::string(nullptr)` is undefined; an absent marker reads as empty.
        try self.media_marker.set(if (ctx_params.media_marker) |m| std.mem.span(m) else "");
        self.n_embd_text = if (text_model != null) llama.api.model.llama_model_n_embd_inp(text_model) else -1;
        self.vocab = if (text_model != null) llama.api.model.llama_model_get_vocab(text_model) else null;
        self.text_model = text_model;
        self.batch_max_tokens = ctx_params.batch_max_tokens;

        if (ctx_params.image_marker != null) {
            return mod.clip.throwStr("custom image_marker is not supported anymore, use media_marker instead");
        }

        if (self.media_marker.slice().len == 0) {
            return mod.clip.throwStr("media_marker must not be empty");
        }

        if (text_model != null) {
            const decoder_rope_type = llama.api.model.llama_model_rope_type(text_model);
            switch (decoder_rope_type) {
                llama.impl.llama_c.LLAMA_ROPE_TYPE_NONE, llama.impl.llama_c.LLAMA_ROPE_TYPE_NORM, llama.impl.llama_c.LLAMA_ROPE_TYPE_NEOX => self.pos_type = .normal,
                llama.impl.llama_c.LLAMA_ROPE_TYPE_MROPE, llama.impl.llama_c.LLAMA_ROPE_TYPE_IMROPE => self.pos_type = .mrope,
                else => return mod.clip.throwErr("unsupported decoder rope type: %d\n", .{@as(c_int, decoder_rope_type)}),
            }
        }

        const device = mod.clip.selectDevice(ctx_params.use_gpu, ctx_params.device);

        const model_params: mod.clip.ModelParams = .{
            .image_min_tokens = ctx_params.image_min_tokens,
            .image_max_tokens = ctx_params.image_max_tokens,
            .no_alloc = no_alloc,
            .progress_callback = ctx_params.progress_callback,
            .progress_callback_user_data = ctx_params.progress_callback_user_data,
        };

        const buft = if (device != null)
            llama.impl.llama_c.ggml_backend_dev_buffer_type(device)
        else
            llama.impl.llama_c.ggml_backend_dev_buffer_type(llama.impl.llama_c.ggml_backend_dev_by_type(llama.impl.llama_c.GGML_BACKEND_DEVICE_TYPE_CPU));
        self.models = try mod.clip.modelLoad(std.mem.span(mmproj_fname), &model_params, buft);

        // soprano and pocket-tts without voice cloning have no encoder
        if (self.models.v == null and self.models.a == null and self.models.gen_a == null) {
            return mod.clip.throwErr("Failed to load mmproj model from %s\n", .{mmproj_fname});
        }

        var max_nodes: c_int = 0;
        for ([_]?*mod.model.Model{ self.models.v, self.models.a, self.models.gen_a }) |m| {
            if (m) |mm| max_nodes = @max(max_nodes, mm.max_nodes);
        }

        // no_alloc only measures memory, nothing is computed
        self.backends = try mod.clip.Backends.create(device, if (no_alloc) 1 else ctx_params.n_threads, max_nodes, ctx_params.cb_eval, ctx_params.cb_eval_user_data);

        // like llama_context::sched_reserve(), each warmup reserves its graph on the shared scheduler
        const sctx_params: mod.clip.SubctxParams = .{
            .flash_attn_type = toFlashAttnType(ctx_params.flash_attn_type),
            .warmup = ctx_params.warmup,
        };
        if (self.models.v) |m| self.ctx_v = try mod.clip.Ctx.create(m, self.backends.?, sctx_params);
        if (self.models.a) |m| self.ctx_a = try mod.clip.Ctx.create(m, self.backends.?, sctx_params);
        if (self.models.gen_a) |m| self.ctx_gen_a = try mod.clip.Ctx.create(m, self.backends.?, sctx_params);
        if (self.models.gen_a != null and self.models.gen_a.?.proj_type == .yue2_gen and !no_alloc) {
            self.yue2_nar = try yue2NarLoad(mmproj_fname, device, &self.models.gen_a.?.hparams);
            self.yue2_flash_attn = ctx_params.flash_attn_type;
        }
        if (self.models.gen_a != null and self.models.gen_a.?.proj_type == .voxcpm2_gen and !no_alloc) {
            self.voxcpm2_res = try voxcpm2ResLoad(mmproj_fname, device, &self.models.gen_a.?.hparams);
            self.voxcpm2_flash_attn = ctx_params.flash_attn_type;
        }
        if (self.models.gen_a != null and self.models.gen_a.?.proj_type == .tiny_voca and !no_alloc) {
            const hp = &self.models.gen_a.?.hparams;
            self.tiny_voca_prosody = try tinyVocaStackLoad(mmproj_fname, device, hp, "a.gen.prosody.", mod.models.tiny_voca.n_prosody_layer);
            self.tiny_voca_acoustic = try tinyVocaStackLoad(mmproj_fname, device, hp, "a.gen.acoustic.", mod.models.tiny_voca.n_acoustic_layer);
            self.tiny_voca_flash_attn = ctx_params.flash_attn_type;
        }
        {
            const be = self.backends.?;
            for (be.ptrs.items, 0..) |b, i| {
                const size = llama.impl.llama_c.ggml_backend_sched_get_buffer_size(be.sched, b);
                if (size > 1) {
                    mod.impl.logInf("%s: %10s compute buffer size = %8.2f MiB\n", .{ "mtmd_context", llama.impl.llama_c.ggml_backend_buft_name(be.bufts.items[i]), @as(f64, @floatFromInt(size)) / 1024.0 / 1024.0 });
                }
            }
        }

        // if both vision and audio mmproj are present, we need to validate their n_embd
        // deepstack vision rows are wider (e.g. Qwen3-Omni); the audio rows are zero-padded to that width
        if (self.ctx_v != null and self.ctx_a != null) {
            const n_embd_v = mod.clip.nMmprojEmbd(self.ctx_v.?.model);
            const n_embd_a = mod.clip.nMmprojEmbd(self.ctx_a.?.model);
            if (n_embd_a <= 0) {
                return mod.clip.throwErr("invalid audio mmproj, its width is %d\n", .{n_embd_a});
            }
            if (@as(i64, n_embd_v) != @as(i64, n_embd_a) * (1 + @as(i64, self.ctx_v.?.model.n_deepstack_layers))) {
                return mod.clip.throwErr("mismatch between vision and audio mmproj (n_embd_v = %d, n_embd_a = %d)," ++
                    " the vision width must be the audio width times (1 + deepstack layers of the vision model)\n", .{ n_embd_v, n_embd_a });
            }
        }

        // the vision width is the row width of the context, the audio rows are padded to it
        // a gen-only mmproj is validated below
        const n_embd_mmproj = if (self.ctx_v != null or self.ctx_a != null) mod.clip.nMmprojEmbd((self.ctx_v orelse self.ctx_a.?).model) else self.n_embd_text;
        if (self.n_embd_text > 0 and self.n_embd_text != n_embd_mmproj) {
            return mod.clip.throwErr("mismatch between text model (n_embd = %d) and mmproj (n_embd = %d)\n" ++
                "hint: you may be using wrong mmproj\n", .{ self.n_embd_text, n_embd_mmproj });
        }
        if (self.ctx_gen_a) |g| {
            const n_embd_gen = mod.clip.nMmprojEmbd(g.model);
            if (self.n_embd_text > 0 and self.n_embd_text != n_embd_gen) {
                return mod.clip.throwErr("mismatch between text model (n_embd = %d) and gen-audio mmproj (n_embd = %d)\n" ++
                    "hint: you may be using wrong mmproj\n", .{ self.n_embd_text, n_embd_gen });
            }
        }
        if (self.ctx_v != null) try self.initVision();
        if (self.ctx_a != null) try self.initAudio();
        return self;
    }

    fn setTokens(list: *std.ArrayList(llama.impl.llama_c.llama_token), toks: []const llama.impl.llama_c.llama_token) !void {
        list.clearRetainingCapacity();
        try list.appendSlice(std.heap.c_allocator, toks);
    }

    /// Ports `init_vision` (mtmd.cpp:1046 @1579b0254).
    fn initVision(self: *Context) mod.clip.Error!void {
        mod.impl.ggmlAssert(self.ctx_v != null, "mtmd.cpp", 1047, "ctx_v != nullptr");
        self.image_preproc = null;

        const ctx_v = self.ctx_v.?;
        const proj = ctx_v.model.proj_type;
        const hparams = &ctx_v.model.hparams;
        var kind: mod.image.Kind = undefined;

        switch (proj) {
            .mlp, .mlp_norm, .ldp, .ldpv2, .cogvlm, .janus_pro, .glm_edge => {
                const has_pinpoints = hparams.image_res_candidates.items.len != 0;
                kind = if (has_pinpoints) .llava_uhd else .fixed_size;
            },
            .minicpmv => {
                const minicpmv_version = hparams.minicpmv_version;
                if (minicpmv_version == 2) {
                    // minicpmv 2.5 format:
                    // <image> (overview) </image><slice><image> (slice) </image><image> (slice) </image>\n ... </slice>
                    self.slice_tmpl = .minicpmv_2_5;
                    try setTokens(&self.tok_ov_img_start, &.{self.lookupToken("<image>")});
                    try setTokens(&self.tok_ov_img_end, &.{self.lookupToken("</image>")});
                    try setTokens(&self.tok_slices_start, &.{self.lookupToken("<slice>")});
                    try setTokens(&self.tok_slices_end, &.{self.lookupToken("</slice>")});
                    try setTokens(&self.tok_sli_img_start, self.tok_ov_img_start.items);
                    try setTokens(&self.tok_sli_img_end, self.tok_ov_img_end.items);
                    try setTokens(&self.tok_row_end, &.{self.lookupToken("\n")});
                    self.tok_row_end_trail = false; // no trailing end-of-row token
                    self.ov_img_first = true;
                } else if (minicpmv_version == 3 or minicpmv_version == 4 or minicpmv_version == 5 or minicpmv_version == 6 or minicpmv_version == 100045) {
                    // minicpmv 2.6 format:
                    // <image> (overview) </image><slice> (slice) </slice><slice> (slice) </slice>\n ...
                    self.slice_tmpl = .minicpmv_2_6;
                    try setTokens(&self.tok_ov_img_start, &.{self.lookupToken("<image>")});
                    try setTokens(&self.tok_ov_img_end, &.{self.lookupToken("</image>")});
                    try setTokens(&self.tok_sli_img_start, &.{self.lookupToken("<slice>")});
                    try setTokens(&self.tok_sli_img_end, &.{self.lookupToken("</slice>")});
                    try setTokens(&self.tok_row_end, &.{self.lookupToken("\n")});
                    self.tok_row_end_trail = false; // no trailing end-of-row token
                    self.ov_img_first = true;
                } else if (minicpmv_version != 0) {
                    return mod.clip.throwErr("unsupported minicpmv version: %d\n", .{minicpmv_version});
                }
                kind = .llava_uhd;
            },
            .minicpmv4_6, .minicpmv4_7, .minicpm_ocr_1_0 => {
                self.slice_tmpl = .minicpmv_2_6;
                try setTokens(&self.tok_ov_img_start, &.{self.lookupToken("<image>")});
                try setTokens(&self.tok_ov_img_end, &.{self.lookupToken("</image>")});
                try setTokens(&self.tok_sli_img_start, &.{self.lookupToken("<slice>")});
                try setTokens(&self.tok_sli_img_end, &.{self.lookupToken("</slice>")});
                try setTokens(&self.tok_row_end, &.{self.lookupToken("\n")});
                self.tok_row_end_trail = false; // no trailing end-of-row token
                self.ov_img_first = true;
                self.has_prompt_img_id = true;
                kind = if (proj == .minicpm_ocr_1_0) .minicpm_ocr_1_0 else .minicpmv;
            },
            .qwen3vl => {
                // <|vision_start|> ... (image embeddings) ... <|vision_end|>
                self.img_beg = "<|vision_start|>";
                self.img_end = "<|vision_end|>";
                kind = .qwen3vl;
            },
            .qwen2vl, .qwen25vl, .ling3vl, .mimovl, .magevl => {
                // <|vision_start|> ... (image embeddings) ... <|vision_end|>
                self.img_beg = "<|vision_start|>";
                self.img_end = "<|vision_end|>";
                kind = .dyn_size;
            },
            .minimax_m3 => {
                // ]<]start of image[>[ ... (image embeddings) ... ]<]end of image[>[
                self.img_beg = "]<]start of image[>[";
                self.img_end = "]<]end of image[>[";
                kind = .dyn_size;
            },
            .sensenova_u1 => {
                self.img_beg = "<img>";
                self.img_end = "</img>";
                kind = .dyn_size;
            },
            // `PROJECTOR_TYPE_INKLING2V` (mtmd.cpp:1151 @1579b0254)
            .inkling2v => {
                // the chat template code gives the image its own message block
                self.img_beg = "<|content_image|>";
                kind = .inkling2v;
            },
            .muse_glimmer => {
                self.img_beg = "<|image_start|>";
                self.img_end = "<|image_end|>";
                kind = .muse_glimmer;
            },
            .lfm3vl => {
                // <|vision_start|> ... (image embeddings) ... <|vision_end|>
                self.img_beg = "<|vision_start|>";
                self.img_end = "<|vision_end|>";
                self.vid_beg = self.img_beg;
                self.vid_end = self.img_end;
                kind = .lfm3vl;
            },
            .youtuvl => {
                // <|vision_start|> ... (image embeddings) ... <|vision_end|>
                self.img_beg = "<|vision_start|>";
                self.img_end = "<|vision_end|>";
                kind = .youtuvl;
            },
            .yasa2 => {
                self.img_beg = "<image>";
                self.img_end = "</image>";
                // Currently only supports single-tile preprocessing (see mtmd.cpp:728).
                kind = .fixed_size;
            },
            .gemma3, .gemma3nv => {
                // <start_of_image> ... (image embeddings) ... <end_of_image>
                self.img_beg = "<start_of_image>";
                self.img_end = "<end_of_image>";
                kind = .fixed_size;
            },
            .idefics3 => {
                self.slice_tmpl = .idefics3;
                try setTokens(&self.tok_ov_img_start, &.{ self.lookupToken("\n\n"), self.lookupToken("<fake_token_around_image>"), self.lookupToken("<global-img>") });
                try setTokens(&self.tok_ov_img_end, &.{self.lookupToken("<fake_token_around_image>")});
                try setTokens(&self.tok_row_end, &.{self.lookupToken("\n")});
                self.sli_img_start_tmpl = "<fake_token_around_image><row_%d_col_%d>";
                kind = .idefics3;
            },
            .pixtral => {
                // https://github.com/huggingface/transformers/blob/1cd110c6cb6a6237614130c470e9a902dbc1a4bd/docs/source/en/model_doc/pixtral.md
                self.img_end = "[IMG_END]";
                kind = if (hparams.image_longest_edge > 0) .longest_edge else .dyn_size;
            },
            .phi4 => {
                // Phi-4 uses media marker insertion only. Keep image boundary text empty.
                kind = .dyn_size;
            },
            .llama4 => {
                self.img_beg = "<|image_start|>";
                self.img_end = "<|image_end|>";
                mod.impl.logWrn("%s: llama 4 vision is known to have degraded quality:\n" ++
                    "    https://github.com/ggml-org/llama.cpp/pull/13282\n", .{"init_vision"});
                kind = .llava_uhd;
                self.ov_img_first = false;
            },
            .step3vl => {
                // Step3 format:
                //   <patch_start> (patch) <patch_end> [<patch_newline>]
                //   ... (all patch rows)
                //   <im_start> (overview) <im_end>
                self.slice_tmpl = .step3vl;
                try setTokens(&self.tok_ov_img_start, &.{self.lookupToken("<im_start>")});
                try setTokens(&self.tok_ov_img_end, &.{self.lookupToken("<im_end>")});
                try setTokens(&self.tok_sli_img_start, &.{self.lookupToken("<patch_start>")});
                try setTokens(&self.tok_sli_img_end, &.{self.lookupToken("<patch_end>")});
                try setTokens(&self.tok_row_end, &.{self.lookupToken("<patch_newline>")});
                self.tok_row_end_trail = false;
                self.ov_img_first = false; // patches first, overview last
                kind = .step3vl;
            },
            .internvl => {
                // <img> ... (image embeddings) ... </img>
                self.img_beg = "<img>";
                self.img_end = "</img>";
                kind = .internvl;
                self.ov_img_first = false;
            },
            .cohere2v => {
                // <|START_OF_IMG|> (tile embeddings) <|IMG_LINE_BREAK|> ... <|END_OF_IMG|>
                self.img_beg = "<|START_OF_IMG|>";
                self.img_end = "<|END_OF_IMG|>";
                try setTokens(&self.tok_sli_img_end, &.{self.lookupToken("<|IMG_LINE_BREAK|>")});
                try setTokens(&self.tok_ov_img_end, self.tok_sli_img_end.items);
                self.ov_img_first = false;
                kind = .cohere2v;
            },
            .kimivl => {
                // <|media_start|> ... (image embeddings) ... <|media_end|>
                self.img_beg = "<|media_start|>";
                self.img_end = "<|media_end|>";
                kind = .dyn_size;
            },
            .kimik25 => {
                // GLM-5.2-V reuses the Kimi-K2.5 vision encoder and projector, but marks
                // images with its own tokens, so decide based on the text model vocab
                if (self.lookupToken("<|begin_of_image|>") != token_null) {
                    self.img_beg = "<|begin_of_image|>";
                    self.img_end = "<|end_of_image|>";
                    kind = .dyn_size;
                } else {
                    // <|media_begin|> ... (image embeddings) ... <|media_end|>
                    self.img_beg = "<|media_begin|>";
                    self.img_end = "<|media_end|>";
                    kind = .kimik25;
                }
            },
            .kimik31 => {
                // <|media_begin|>image WxH<|media_content|> ... (image embeddings) ... <|media_end|>
                self.img_beg = "<|media_begin|>";
                self.img_end = "<|media_end|>";
                self.has_prompt_img_size = true;
                kind = .kimik25;
            },
            .lightonocr => {
                // <|im_start|> ... (image embeddings) ... <|im_end|>
                self.img_beg = "<|im_start|>";
                self.img_end = "<|im_end|>";
                kind = .longest_edge;
            },
            .deepseek4v => {
                // no vocab tokens are added; the start/end/newline markers are learned embeddings emitted by the encoder
                kind = .deepseek4v;
            },
            .deepseek41v => {
                // as deepseek4v: markers come from the encoder, the block is decoded causally
                kind = .deepseek41v;
            },
            .dots_ocr, .dots3note_v => {
                // <|img|> ... (image embeddings) ... <|endofimg|>
                self.img_beg = "<|img|>";
                self.img_end = "<|endofimg|>";
                kind = .dyn_size;
            },
            .nemotron_v2_vl => kind = .fixed_size,
            .nemotron_omni => {
                self.img_beg = "<img>";
                self.img_end = "</img>";
                kind = .dyn_size;
            },
            .lfm2 => {
                // multi-tile:
                //   <|image_start|>
                //     <|img_row_1_col_1|> (tile) <|img_row_1_col_2|> (tile) ...
                //     <|img_thumbnail|> (thumbnail)
                //   <|image_end|>
                // single-tile:
                //   <|image_start|> (image) <|image_end|>
                self.img_beg = "<|image_start|>";
                self.img_end = "<|image_end|>";
                self.slice_tmpl = .lfm2;
                self.sli_img_start_tmpl = "<|img_row_%d_col_%d|>";
                try setTokens(&self.tok_ov_img_start, &.{self.lookupToken("<|img_thumbnail|>")});
                self.ov_img_first = false;
                kind = .lfm2;
            },
            .d1omni_v => {
                // same tiles and thumbnail as lfm2, without separator tokens
                kind = .lfm2;
            },
            .glm4v => {
                // <|begin_of_image|> ... (image embeddings) ... <|end_of_image|>
                self.img_beg = "<|begin_of_image|>";
                self.img_end = "<|end_of_image|>";
                kind = .dyn_size;
            },
            .glm5v => {
                // <|begin_of_image|> ... (image embeddings) ... <|end_of_image|>
                self.img_beg = "<|begin_of_image|>";
                self.img_end = "<|end_of_image|>";
                kind = .glm5v;
            },
            .paddleocr => {
                // <|IMAGE_START|> ... (image embeddings) ... <|IMAGE_END|>
                self.img_beg = "<|IMAGE_START|>";
                self.img_end = "<|IMAGE_END|>";
                kind = .dyn_size;
            },
            .gemma4v, .gemma4uv => {
                // <|image> ... (image embeddings) ... <image|>
                self.img_beg = "<|image>";
                self.img_end = "<image|>";
                kind = .dyn_size;
            },
            .deepseekocr, .deepseekocr2 => {
                self.img_end = "\n"; // prevent empty batch on llama-server
                kind = .deepseekocr;
                self.ov_img_first = false;
            },
            .hunyuanvl => {
                // note: these use fullwidth ｜ (U+FF5C) and ▁ (U+2581) to match the tokenizer vocabulary
                self.img_beg = "<｜hy_place▁holder▁no▁100｜>";
                self.img_end = "<｜hy_place▁holder▁no▁101｜>";
                kind = .dyn_size;
            },
            // `PROJECTOR_TYPE_HY_V4_FLASH` (mtmd.cpp:1400 @1579b0254)
            .hy_v4_flash => {
                if (self.text_model != null and self.pos_type != .mrope) {
                    return mod.clip.throwStr("the hy_v4_flash projector needs a text model with M-RoPE rope sections");
                }
                self.img_beg = "<｜hy_image▁start:opensource｜>";
                self.img_end = "<｜hy_image▁end:opensource｜>";
                kind = .dyn_size;
            },
            .exaone4_5 => {
                // <vision> ... (image embeddings) ... </vision>
                self.img_beg = "<vision>";
                self.img_end = "</vision>";
                kind = .dyn_size;
            },
            .granite4_vision => {
                // ... (image embeddings) \n ...
                self.img_beg = "";
                self.img_end = "\n";
                kind = .granite;
            },
            else => return mod.clip.throwErr("%s: unexpected vision projector type %d\n", .{ "init_vision", @as(c_int, @backingInt(proj)) }),
        }
        self.image_preproc = mod.image.Preprocessor.init(kind, hparams, proj);
    }

    /// Ports `init_audio` (mtmd.cpp:1430 @1579b0254).
    fn initAudio(self: *Context) mod.clip.Error!void {
        mod.impl.ggmlAssert(self.ctx_a != null, "mtmd.cpp", 1431, "ctx_a != nullptr");
        if (self.audio_preproc) |*p| p.deinit();
        self.audio_preproc = null;

        const proj = self.ctx_a.?.model.proj_type;

        mod.impl.logWrn("%s: audio input is in experimental stage and may have reduced quality:\n" ++
            "    https://github.com/ggml-org/llama.cpp/discussions/13759\n", .{"init_audio"});

        // set preprocessor
        const kind: ?mod.audio.Kind = switch (proj) {
            .qwen2a, .qwen25o => blk: {
                // <|audio_bos|> ... (embeddings) ... <|audio_eos|>
                self.aud_beg = "<|audio_bos|>";
                self.aud_end = "<|audio_eos|>";
                break :blk .whisper;
            },
            // `PROJECTOR_TYPE_HIGGS_AUDIO` (mtmd.cpp:1449 @1579b0254)
            .higgs_audio => blk: {
                // the 4s chunks are joined in one <|audio_bos|> ... <|audio_eos|> span
                self.aud_beg = "<|audio_bos|>";
                self.aud_end = "<|audio_eos|>";
                break :blk .higgs_audio;
            },
            // `PROJECTOR_TYPE_VIBEVOICE_ASR` (mtmd.cpp:1456 @1579b0254)
            .vibevoice_asr => blk: {
                self.aud_beg = "<|object_ref_start|>";
                self.aud_end = "<|object_ref_end|>";
                break :blk .vibevoice_asr;
            },
            .muse_spark_audio => blk: {
                self.aud_beg = "<|soft_audio_start|>";
                self.aud_end = "<|soft_audio_end|>";
                break :blk .muse_spark_audio;
            },
            .qwen3a => blk: {
                self.aud_beg = "<|audio_start|>";
                self.aud_end = "<|audio_end|>";
                break :blk .qwen3a;
            },
            .voxtral => blk: {
                // [BEGIN_AUDIO] ... (embeddings) ...
                self.aud_beg = "[BEGIN_AUDIO]";
                break :blk .whisper;
            },
            .music_flamingo => blk: {
                // <sound> ... (embeddings) ...
                self.aud_beg = "<sound>";
                break :blk .whisper;
            },
            // audio and text share positions, only usable via mtmd_audio_stream
            .voxtral_rt => null,
            .moshi => null,
            .ultravox, .glma, .meralion => .whisper,
            .lfm2a => .conformer,
            .d1omni_a => .d1omni,
            .lfm3a => blk: {
                // LFM3-Omni wraps the audio in the image span, LFM3-Audio (no vision tower) places it bare
                if (self.ctx_v != null) {
                    self.aud_beg = self.img_beg;
                    self.aud_end = self.img_end;
                }
                break :blk .lfm3a;
            },
            .granite_speech => .granite_speech,
            .gemma4a => blk: {
                self.aud_beg = "<|audio>";
                self.aud_end = "<audio|>";
                break :blk .gemma4a;
            },
            .parakeet => .parakeet,
            .nemotron_transcribe => .nemotron_transcribe,
            .gemma4ua => blk: {
                self.aud_beg = "<|audio>";
                self.aud_end = "<audio|>";
                break :blk .gemma4ua;
            },
            .dots3note_a => blk: {
                // <|audio_comp_start|> ... (embeddings) ... <|audio_comp_end|>
                self.aud_beg = "<|audio_comp_start|>";
                self.aud_end = "<|audio_comp_end|>";
                break :blk .dots3note;
            },
            .mimo_audio => blk: {
                self.aud_beg = "<|mimo_audio_start|>";
                self.aud_end = "<|mimo_audio_end|>";
                break :blk .mimo_audio;
            },
            .qwen3tts_spkenc => .qwen3tts_spk,
            .zonos3_spkenc => .zonos3_spk,
            .pockettts_spkenc => .pockettts,
            .fish_s2_spkenc => .spk_ref,
            .chatterbox_spkenc => .chatterbox_ref,
            .voxcpm2_spkenc => .spk_ref,
            else => return mod.clip.throwErr("%s: unexpected audio projector type %d\n", .{ "init_audio", @as(c_int, @backingInt(proj)) }),
        };

        // initialize audio preprocessor
        if (kind) |k| {
            self.audio_preproc = mod.audio.Preprocessor.init(k, &self.ctx_a.?.model.hparams);
            // `mtmd_audio_preprocessor_chatterbox_ref(ctx_a, cbx_is_mtl(ctx_a))`
            if (k == .chatterbox_ref) self.audio_preproc.?.is_mtl = cbxIsMtl(self.ctx_a.?.model);
            // `mtmd_audio_preprocessor_spk_ref(ctx_a, mtmd_hparams::voxcpm2_max_spk_seconds)`
            if (proj == .voxcpm2_spkenc) self.audio_preproc.?.max_seconds = mod.model.Hparams.voxcpm2_max_spk_seconds;
            // `mtmd_audio_preprocessor_spk_ref(ctx_a, mtmd_hparams::fish_s2_max_spk_seconds)`
            if (proj == .fish_s2_spkenc) self.audio_preproc.?.max_seconds = mod.model.Hparams.fish_s2_max_spk_seconds;
            self.audio_preproc.?.mel_config.n_threads = self.n_threads;
            self.audio_preproc.?.mel_config.sched = self.backends.?.sched;
            try self.audio_preproc.?.initialize();
        }
    }

    /// Ports `get_subctx` (mtmd.cpp:1588 @1579b0254): the subcontext for a
    /// chunk's type.
    fn getSubctx(self: *const Context, chunk: *const InputChunk) ?*mod.clip.Ctx {
        if (chunk.type == .image) return self.ctx_v;
        if (chunk.type == .audio) return self.ctx_a;
        mod.impl.abort("mtmd.cpp", 1594, "unknown chunk type");
    }

    fn projTypeV(self: *const Context) mod.names.ProjectorType {
        return if (self.ctx_v) |v| v.model.proj_type else .unknown;
    }

    fn projTypeA(self: *const Context) mod.names.ProjectorType {
        return if (self.ctx_a) |a| a.model.proj_type else .unknown;
    }

    /// Ports `video_has_soundtrack` (mtmd.cpp:1606 @1579b0254): [LFM3_OMNI] the
    /// audio of a video is its soundtrack, see `MTMD_VIDEO_TEMPLATE_LFM3_OMNI`.
    fn videoHasSoundtrack(self: *const Context) bool {
        return self.projTypeV() == .lfm3vl and self.projTypeA() == .lfm3a;
    }

    /// Ports `n_embd_out` (mtmd.cpp:1610 @1579b0254).
    fn nEmbdOut(self: *const Context) mod.clip.Error!i64 {
        if (self.ctx_v) |v| return mod.clip.nMmprojEmbd(v.model);
        if (self.ctx_a) |a| return mod.clip.nMmprojEmbd(a.model);
        return mod.clip.throwStr("no mmproj model loaded");
    }

    /// The destructor of `mtmd_context`: its members in reverse order.
    fn destroy(self: *Context) void {
        self.deinitMembers();
        std.heap.c_allocator.destroy(self);
    }

    /// The members' destructors, in reverse declaration order -- also what a
    /// throwing constructor runs for the members built so far: the
    /// subcontexts, then the backends, then the models they borrow.
    fn deinitMembers(self: *Context) void {
        self.deinitPreprocAndStrings();
        llama.api.model.llama_model_free(self.tiny_voca_acoustic);
        self.tiny_voca_acoustic = null;
        llama.api.model.llama_model_free(self.tiny_voca_prosody);
        self.tiny_voca_prosody = null;
        llama.api.model.llama_model_free(self.voxcpm2_res);
        self.voxcpm2_res = null;
        llama.api.model.llama_model_free(self.yue2_nar);
        self.yue2_nar = null;
        if (self.ctx_gen_a) |x| x.destroy();
        self.ctx_gen_a = null;
        self.out_embd.deinit(std.heap.c_allocator);
        if (self.ctx_a) |x| x.destroy();
        self.ctx_a = null;
        if (self.ctx_v) |x| x.destroy();
        self.ctx_v = null;
        if (self.backends) |b| b.destroy();
        self.backends = null;
        self.models.deinit();
    }

    fn deinitPreprocAndStrings(self: *Context) void {
        if (self.audio_preproc) |*p| p.deinit();
        self.gen_ref.deinit();
        self.media_marker.deinit();
        inline for (.{ "tok_ov_img_start", "tok_ov_img_end", "tok_slices_start", "tok_slices_end", "tok_sli_img_start", "tok_sli_img_end", "tok_sli_img_mid", "tok_row_end" }) |f| {
            @field(self, f).deinit(std.heap.c_allocator);
        }
    }

    /// Ports `lookup_token` (mtmd.cpp:1621 @1579b0254): the first token
    /// whose special piece is `token_text`.
    fn lookupToken(self: *const Context, token_text: []const u8) llama.impl.llama_c.llama_token {
        // TODO @ngxson : this case is currently hit by mtmd_get_memory_usage
        const vocab = self.vocab orelse return token_null;
        const n_vocab = llama.api.vocab.llama_vocab_n_tokens(vocab);
        var piece: std.ArrayList(u8) = .empty;
        defer piece.deinit(std.heap.c_allocator);
        var i: llama.impl.llama_c.llama_token = 0;
        while (i < n_vocab) : (i += 1) {
            tokenToPiece(vocab, i, true, &piece) catch return token_null;
            if (std.mem.eql(u8, piece.items, token_text)) return i;
        }
        return token_null;
    }

    /// Ports `token_to_piece` (mtmd.cpp:1636 @1579b0254). The first try
    /// uses libc++'s short-string capacity, 22 bytes.
    fn tokenToPiece(vocab: *const llama.impl.llama_c.struct_llama_vocab, token: llama.impl.llama_c.llama_token, special: bool, piece: *std.ArrayList(u8)) !void {
        try resizeZero(u8, piece, 22); // using string internal cache
        const n_chars = llama.api.vocab.llama_token_to_piece(vocab, token, piece.items.ptr, @intCast(piece.items.len), 0, special);
        if (n_chars < 0) {
            try resizeZero(u8, piece, @intCast(-n_chars));
            const check = llama.api.vocab.llama_token_to_piece(vocab, token, piece.items.ptr, @intCast(piece.items.len), 0, special);
            mod.impl.ggmlAssert(check == -n_chars, "mtmd.cpp", 1646, "check == -n_chars");
        } else {
            piece.shrinkRetainingCapacity(@intCast(n_chars));
        }
    }
};

/// Ports `mtmd_init_from_file` (mtmd.cpp:1654 @1579b0254).
pub fn mtmd_init_from_file(mmproj_fname: [*:0]const u8, text_model: ?*const llama.impl.llama_c.struct_llama_model, ctx_params: ContextParams) callconv(.c) ?*Context {
    return Context.create(mmproj_fname, text_model, &ctx_params, false) catch |e| {
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_init_from_file", whatOf(e) });
        return null;
    };
}

/// Ports `mtmd_free` (mtmd.cpp:1665 @1579b0254).
pub fn mtmd_free(ctx: ?*Context) callconv(.c) void {
    if (ctx) |x| x.destroy();
}

// -----------------------------------------------------------------------------
// tokenizer

/// Ports `mtmd_internal_part` (mtmd-internal.h:13 @1579b0254): a bitmap, or
/// text when it is null.
pub const InternalPart = struct {
    text: []const u8,
    bitmap: ?*const Bitmap,
    // only used for text parts
    parse_special: bool = false,
};

/// Ports `mtmd_group_mergeable_bitmaps` (mtmd.cpp:1669 @1579b0254):
/// [QWEN_VIDEO] merged parts are erased from `parts`, so one group always
/// maps to one part. The caller owns the groups.
pub fn groupMergeableBitmaps(parts: *std.ArrayList(InternalPart), n_merge: c_int) !std.ArrayList(std.ArrayList(*const Bitmap)) {
    var output: std.ArrayList(std.ArrayList(*const Bitmap)) = .empty;
    errdefer freeGroups(&output);
    var i: usize = 0;
    while (i < parts.items.len) : (i += 1) {
        const bm = parts.items[i].bitmap orelse continue; // text part
        const has_next = n_merge > 1 and i + 1 < parts.items.len and parts.items[i + 1].bitmap != null;
        var group: std.ArrayList(*const Bitmap) = .empty;
        errdefer group.deinit(std.heap.c_allocator);
        if (has_next and bm.canMergeWith(parts.items[i + 1].bitmap.?)) {
            mod.impl.logDbg("%s: merging 2 frames at part index %zu and %zu\n", .{ "mtmd_group_mergeable_bitmaps", i, i + 1 });
            try group.appendSlice(std.heap.c_allocator, &.{ bm, parts.items[i + 1].bitmap.? });
            try output.append(std.heap.c_allocator, group);
            _ = parts.orderedRemove(i + 1);
            continue;
        }
        mod.impl.logDbg("%s: no merging for part index %zu\n", .{ "mtmd_group_mergeable_bitmaps", i });
        try group.append(std.heap.c_allocator, bm);
        try output.append(std.heap.c_allocator, group);
    }
    return output;
}

pub fn freeGroups(groups: *std.ArrayList(std.ArrayList(*const Bitmap))) void {
    for (groups.items) |*g| g.deinit(std.heap.c_allocator);
    groups.deinit(std.heap.c_allocator);
}

/// Ports `soundtrack` (mtmd.cpp:1703 @1579b0254), a member of `mtmd_tokenizer`:
/// [LFM3_OMNI] the audio pieces of a video are joined back and encoded as one
/// clip, each piece takes its rows.
const Soundtrack = struct {
    pieces: std.ArrayList(*const Bitmap) = .empty,
    track: ?*AudioTrack = null, // built on the first piece
    n_samples: usize = 0, // samples of the pieces added so far
    n_assigned: u32 = 0, // rows of the pieces added so far

    fn deinit(self: *Soundtrack) void {
        self.pieces.deinit(std.heap.c_allocator);
        if (self.track) |t| t.unref();
    }
};

/// Ports `mtmd_tokenizer` (mtmd.cpp:1688 @1579b0254).
const Tokenizer = struct {
    ctx: *const Context,

    input_text: []const u8, // note: can contain null bytes
    add_special: bool,
    parse_special: bool,
    vocab: ?*const llama.impl.llama_c.struct_llama_vocab,

    parts: std.ArrayList(InternalPart) = .empty,
    // these will be freed when the tokenizer finishes
    bm_from_lazy: std.ArrayList(*Bitmap) = .empty,
    text_from_lazy: std.ArrayList([*:0]u8) = .empty,

    soundtracks: std.ArrayList(Soundtrack) = .empty,
    soundtrack_of: std.AutoHashMapUnmanaged(*const Bitmap, usize) = .empty, // piece -> index in soundtracks

    cur: InputChunks = .{},
    n_images_added: u32 = 0, // 0-based index assigned to the next image chunk

    /// The constructor `mtmd_tokenizer` (mtmd.cpp:1722 @1579b0254) from a
    /// marked prompt.
    fn init(self: *Tokenizer, ctx: *const Context, text: *const InputText, bmps: []const *const Bitmap) mod.clip.Error!void {
        self.* = .{
            .ctx = ctx,
            .add_special = text.add_special,
            .parse_special = text.parse_special,
            .vocab = ctx.vocab,
            .input_text = if (text.text_len == 0) "" else text.text.?[0..text.text_len],
        };

        const marker = ctx.media_marker.slice();
        var i_bm: usize = 0;
        // split_text: "a <__media__> b <__media__> c" --> "a", "<__media__>", "b", "<__media__>", "c"
        if (self.input_text.len != 0) {
            const input = self.input_text;
            var start: usize = 0;
            while (std.mem.indexOfPos(u8, input, start, marker)) |pos| {
                if (pos > start) try self.parts.append(std.heap.c_allocator, .{ .text = input[start..pos], .bitmap = null, .parse_special = self.parse_special });
                if (i_bm >= bmps.len) {
                    return mod.clip.throwErr("number of media markers in text (%zu) exceeds number of bitmaps (%zu)", .{ i_bm + 1, bmps.len });
                }
                try self.parts.append(std.heap.c_allocator, .{ .text = "", .bitmap = bmps[i_bm] });
                i_bm += 1;
                start = pos + marker.len;
            }
            if (start < input.len) try self.parts.append(std.heap.c_allocator, .{ .text = input[start..], .bitmap = null, .parse_special = self.parse_special });
        }

        var n_markers: usize = 0;
        for (self.parts.items) |p| {
            if (p.bitmap != null) n_markers += 1;
        }
        if (n_markers != bmps.len) {
            return mod.clip.throwErr("number of media markers in text (%zu) does not match number of bitmaps (%zu)", .{ n_markers, bmps.len });
        }

        try self.expandLazyBitmaps();
    }

    /// The constructor `mtmd_tokenizer` (mtmd.cpp:1759 @1579b0254) from a
    /// list of parts. Each part has exactly one of text and bitmap set,
    /// which `mtmd_tokenize_from_parts` has checked.
    fn initParts(self: *Tokenizer, ctx: *const Context, input_parts: []const *const InputPart, add_special: bool) mod.clip.Error!void {
        self.* = .{
            .ctx = ctx,
            .add_special = add_special,
            .parse_special = true, // only used for text returned by lazy bitmaps
            .vocab = ctx.vocab,
            .input_text = "",
        };

        for (input_parts) |p| {
            if (p.text) |t| {
                const txt: []const u8 = if (t.text_len == 0) "" else t.text.?[0..t.text_len];
                try self.parts.append(std.heap.c_allocator, .{ .text = txt, .bitmap = null, .parse_special = t.parse_special });
            } else {
                try self.parts.append(std.heap.c_allocator, .{ .text = "", .bitmap = p.bitmap });
            }
        }

        try self.expandLazyBitmaps();
    }

    /// The destructor of `mtmd_tokenizer` (mtmd.cpp:1715 @1579b0254).
    fn deinit(self: *Tokenizer) void {
        for (self.bm_from_lazy.items) |b| b.destroy();
        self.bm_from_lazy.deinit(std.heap.c_allocator);
        for (self.text_from_lazy.items) |s| std.c.free(s);
        self.text_from_lazy.deinit(std.heap.c_allocator);
        for (self.soundtracks.items) |*st| st.deinit();
        self.soundtracks.deinit(std.heap.c_allocator);
        self.soundtrack_of.deinit(std.heap.c_allocator);
        self.parts.deinit(std.heap.c_allocator);
        self.cur.deinit();
    }

    /// Ports `expand_lazy_bitmaps` (mtmd.cpp:1779 @1579b0254).
    fn expandLazyBitmaps(self: *Tokenizer) mod.clip.Error!void {
        var expanded: std.ArrayList(InternalPart) = .empty;
        errdefer expanded.deinit(std.heap.c_allocator);
        try expanded.ensureTotalCapacity(std.heap.c_allocator, self.parts.items.len);
        for (self.parts.items) |p| {
            if (p.bitmap != null and p.bitmap.?.lazy_callback != null) {
                const bm = p.bitmap.?;
                mod.impl.logDbg("%s: expanding lazy bitmap\n", .{"expand_lazy_bitmaps"});
                const is_video = bm.is_video;
                if (is_video and self.ctx.vid_beg.len != 0) {
                    try expanded.append(std.heap.c_allocator, .{ .text = self.ctx.vid_beg, .bitmap = null, .parse_special = true });
                }
                var st: Soundtrack = .{};
                errdefer st.deinit();
                var i: usize = 0;
                while (true) : (i += 1) {
                    var out_str: ?[*:0]u8 = null;
                    var out_bm: ?*Bitmap = null;
                    const res = bm.lazy_callback.?(i, bm.lazy_user_data, &out_bm, &out_str);
                    if (out_bm != null and out_str != null) {
                        return mod.clip.throwStr("lazy callback cannot return both bitmap and text");
                    }
                    if (res == 0) {
                        // OK, append the returned chunk; lazy part is not yet added
                        if (out_bm) |ob| {
                            try self.bm_from_lazy.append(std.heap.c_allocator, ob); // remember to free it later
                            try expanded.append(std.heap.c_allocator, .{ .text = "", .bitmap = ob });
                            if (is_video and ob.is_audio and self.ctx.videoHasSoundtrack()) {
                                try st.pieces.append(std.heap.c_allocator, ob);
                            }
                            mod.impl.logDbg("%s: lazy callback returned bitmap with dimensions %d x %d\n", .{ "expand_lazy_bitmaps", ob.nx, ob.ny });
                        } else if (out_str) |os| {
                            try self.text_from_lazy.append(std.heap.c_allocator, os); // remember to free it later
                            try expanded.append(std.heap.c_allocator, .{ .text = std.mem.span(os), .bitmap = null, .parse_special = self.parse_special });
                            mod.impl.logDbg("%s: lazy callback returned text: %s\n", .{ "expand_lazy_bitmaps", os });
                        }
                    } else if (res == -1) {
                        // EOF: lazy part removes itself (not added to expanded)
                        if (is_video and self.ctx.vid_end.len != 0) {
                            try expanded.append(std.heap.c_allocator, .{ .text = self.ctx.vid_end, .bitmap = null, .parse_special = true });
                        }
                        break;
                    } else if (res == -2) {
                        // error
                        return mod.clip.throwStr("lazy callback returned error");
                    }
                }
                if (st.pieces.items.len != 0) {
                    for (st.pieces.items) |piece| try self.soundtrack_of.put(std.heap.c_allocator, piece, self.soundtracks.items.len);
                    try self.soundtracks.append(std.heap.c_allocator, st);
                } else {
                    st.deinit();
                }
            } else {
                try expanded.append(std.heap.c_allocator, p);
            }
        }
        self.parts.deinit(std.heap.c_allocator);
        self.parts = expanded;
    }

    /// Ports `tokenize` (mtmd.cpp:1838 @1579b0254).
    fn tokenize(self: *Tokenizer, output: *InputChunks) mod.clip.Error!i32 {
        self.cur.clear();

        // [QWEN_VIDEO] handle frame merging for models that support it (i.e. qwen-vl)
        var n_merge_frames: c_int = 1;
        if (self.ctx.ctx_v) |v| {
            n_merge_frames = mod.clip.nTemporalMerge(v.model);
            mod.impl.ggmlAssert(n_merge_frames <= 2, "mtmd.cpp", 1845, "n_merge_frames <= 2 && \"we only support merging maximum 2 images for now; open an issue if this model supports merging more\"");
        }

        var merged_bitmaps = try groupMergeableBitmaps(&self.parts, n_merge_frames);
        defer freeGroups(&merged_bitmaps);

        var i_bm: usize = 0;
        for (self.parts.items) |p| {
            if (p.bitmap != null) {
                if (i_bm >= merged_bitmaps.items.len) {
                    mod.impl.logErr("%s: error: number of bitmaps (%zu) does not match number of markers (%zu)\n", .{ "tokenize", merged_bitmaps.items.len, self.parts.items.len -% 1 });
                    return 1;
                }
                const bmps = merged_bitmaps.items[i_bm].items;
                i_bm += 1;
                const res = try self.addMedia(bmps);
                if (res != 0) return res;
            } else {
                try self.addTextStr(p.text, p.parse_special);
            }
        }

        if (self.vocab) |vocab| {
            if (self.add_special and llama.api.vocab.llama_vocab_get_add_bos(vocab)) {
                // if first chunk is text, we add BOS token to first text chunk
                // otherwise, create a new text chunk with BOS token
                const bos = llama.api.vocab.llama_vocab_bos(vocab);
                if (self.cur.entries.items.len != 0 and self.cur.entries.items[0].type == .text) {
                    try self.cur.entries.items[0].tokens_text.insert(std.heap.c_allocator, 0, bos);
                } else {
                    var bos_chunk: InputChunk = .{ .type = .text };
                    try bos_chunk.tokens_text.append(std.heap.c_allocator, bos);
                    try self.cur.entries.insert(std.heap.c_allocator, 0, bos_chunk);
                }
            }

            if (self.add_special and llama.api.vocab.llama_vocab_get_add_eos(vocab)) {
                // if last chunk is text, we add EOS token to it
                try self.addTextTokens(&.{llama.api.vocab.llama_vocab_eos(vocab)});
            }
        }

        if (i_bm != merged_bitmaps.items.len) {
            mod.impl.logErr("%s: error: number of bitmaps (%zu) does not match number of markers (%zu)\n", .{ "tokenize", merged_bitmaps.items.len, self.parts.items.len -% 1 });
            return 1;
        }

        output.deinit();
        output.* = self.cur;
        self.cur = .{};
        return 0;
    }

    /// Ports `add_text` (mtmd.cpp:1904 @1579b0254), the string overload.
    fn addTextStr(self: *Tokenizer, txt: []const u8, parse_special: bool) mod.clip.Error!void {
        const vocab = self.vocab orelse return mod.clip.throwStr("llama_vocab is not provided");
        mod.impl.logDbg("%s: %.*s\n", .{ "add_text", @as(c_int, @intCast(txt.len)), txt.ptr });
        var tokens = try tokenizeTextInternal(vocab, txt, false, parse_special);
        defer tokens.deinit(std.heap.c_allocator);
        try self.addTextTokens(tokens.items);
    }

    /// Ports `add_text` (mtmd.cpp:1913 @1579b0254), the tokens overload.
    fn addTextTokens(self: *Tokenizer, tokens: []const llama.impl.llama_c.llama_token) !void {
        if (tokens.len == 0) return;
        // if last entry is also a text chunk, add tokens to it instead of creating new chunk
        const entries = self.cur.entries.items;
        if (entries.len != 0 and entries[entries.len - 1].type == .text) {
            try entries[entries.len - 1].tokens_text.appendSlice(std.heap.c_allocator, tokens);
        } else {
            var chunk: InputChunk = .{ .type = .text };
            errdefer chunk.deinit();
            try chunk.tokens_text.appendSlice(std.heap.c_allocator, tokens);
            try self.cur.entries.append(std.heap.c_allocator, chunk);
        }
    }

    fn pushChunk(self: *Tokenizer, chunk: InputChunk) !void {
        var ch = chunk;
        errdefer ch.deinit();
        try self.cur.entries.append(std.heap.c_allocator, ch);
    }

    /// Ports `add_media` (mtmd.cpp:1934 @1579b0254).
    fn addMedia(self: *Tokenizer, bitmaps: []const *const Bitmap) mod.clip.Error!i32 {
        mod.impl.ggmlAssert(bitmaps.len != 0, "mtmd.cpp", 1935, "!bitmaps.empty()");
        const ctx = self.ctx;

        // note: only one type of media is supported per call, caller should enforce this
        if (bitmaps[0].is_voice) {
            mod.impl.ggmlAssert(bitmaps.len == 1, "mtmd.cpp", 1939, "bitmaps.size() == 1");
            return self.addVoice(bitmaps[0]);
        }
        const is_vision = !bitmaps[0].is_audio;

        if (is_vision) {
            // handle image
            const ctx_v = ctx.ctx_v orelse {
                mod.impl.logErr("%s: error: model does not support vision input\n", .{"add_media"});
                return 2;
            };

            if (ctx.img_beg.len != 0) try self.addTextStr(ctx.img_beg, true); // add image begin token
            if (ctx.has_prompt_img_size) {
                const sz = try mod.impl.stringFormat(std.heap.c_allocator, "image %ux%u<|media_content|>", .{ @as(c_uint, bitmaps[0].nx), @as(c_uint, bitmaps[0].ny) });
                defer std.heap.c_allocator.free(sz);
                try self.addTextStr(sz, true);
            }

            var preproc_out: mod.image.PreprocOut = .{};
            defer preproc_out.deinit();

            for (bitmaps) |bmp| {
                // sanity check
                mod.impl.ggmlAssert(!bmp.is_audio, "mtmd.cpp", 1965, "!bmp->is_audio");
                mod.impl.ggmlAssert(ctx.image_preproc != null, "mtmd.cpp", 1966, "ctx->image_preproc != nullptr");
                if (bmp.nx <= 0 or bmp.ny <= 0) {
                    mod.impl.logErr("%s: error: invalid bitmap dimensions: nx = %d, ny = %d\n", .{ "add_media", bmp.nx, bmp.ny });
                    return 2;
                }

                // convert mtmd_bitmap to mtmd_image_u8
                var img_u8: mod.impl.ImageU8 = .{};
                defer img_u8.deinit();
                try img_u8.setSize(.{ .width = @bitCast(bmp.nx), .height = @bitCast(bmp.ny) }, bmp.isPlaceholder());
                try img_u8.cpyBuf(bmp.data.items);

                // preprocess image
                var tmp_preproc_out = if (bmp.isVideoFrame()) try ctx.image_preproc.?.preprocessVideoFrame(&img_u8) else try ctx.image_preproc.?.preprocess(&img_u8);
                defer tmp_preproc_out.deinit();

                // move entries and grid dimensions to the "global" preproc_out
                try preproc_out.entries.appendSlice(std.heap.c_allocator, tmp_preproc_out.entries.items);
                tmp_preproc_out.entries.clearRetainingCapacity();

                // for llava-uhd style, we need to handle grid too
                if ((tmp_preproc_out.grid_x > 0 and tmp_preproc_out.grid_y > 0) or tmp_preproc_out.hasOverview()) {
                    mod.impl.ggmlAssert(bitmaps.len == 1, "mtmd.cpp", 1994, "bitmaps.size() == 1");
                    preproc_out.grid_x = tmp_preproc_out.grid_x;
                    preproc_out.grid_y = tmp_preproc_out.grid_y;
                    preproc_out.overview.deinit();
                    preproc_out.overview = tmp_preproc_out.overview;
                    tmp_preproc_out.overview = .{};
                }
            }

            mod.impl.logDbg("%s: preproc_out has %zu entries, grid_x = %d, grid_y = %d, has_overview = %d\n", .{
                "add_media",                                         preproc_out.entries.items.len, preproc_out.grid_x, preproc_out.grid_y,
                @as(c_int, @intFromBool(preproc_out.hasOverview())),
            });

            // handle llava-uhd style preprocessing
            // (output either a grid, or overview-only)
            const has_tiling_grid = (preproc_out.grid_x > 0 and preproc_out.grid_y > 0) or preproc_out.hasOverview();

            if (has_tiling_grid and ctx.projTypeV() == .minicpmv4_7) {
                mod.impl.ggmlAssert(bitmaps.len == 1, "mtmd.cpp", 2011, "bitmaps.size() == 1");
                if (ctx.has_prompt_img_id) try self.addImageId();
                try self.addTextTokens(ctx.tok_ov_img_start.items);
                // the separators after <image> are appended by clip, see add_canvas_chunk()
                try self.addCanvasChunk(&preproc_out, &bitmaps[0].id);
            } else if (has_tiling_grid) {
                // [QWEN_VIDEO] we do not support "frame merging" for llama-uhd style, so no batching for now
                mod.impl.ggmlAssert(bitmaps.len == 1, "mtmd.cpp", 2020, "bitmaps.size() == 1");

                const n_col = preproc_out.grid_x;
                const n_row = preproc_out.grid_y;

                // split batch into chunks of single images
                var chunks = try self.splitBatchToChunk(&preproc_out, &bitmaps[0].id);
                defer {
                    for (chunks.items) |*ch| ch.deinit();
                    chunks.deinit(std.heap.c_allocator);
                }
                mod.impl.ggmlAssert(chunks.items.len > 0, "mtmd.cpp", 2027, "chunks.size() > 0");

                // split_batch_to_chunk must always put the overview image first
                var ov_chunk = chunks.orderedRemove(0);
                defer ov_chunk.deinit();

                // add overview image (first)
                if (ctx.ov_img_first) {
                    if (ctx.has_prompt_img_id) try self.addImageId();
                    try self.addTextTokens(ctx.tok_ov_img_start.items);
                    try self.pushChunk(ov_chunk);
                    ov_chunk = .{};
                    try self.addTextTokens(ctx.tok_ov_img_end.items);
                }

                // add slices (or tiles)
                if (chunks.items.len != 0) {
                    mod.impl.logDbg("%s: adding %d slices (%d rows x %d cols)\n", .{ "add_media", @as(c_int, @intCast(chunks.items.len)), n_row, n_col });
                    mod.impl.ggmlAssert(@as(c_int, @intCast(chunks.items.len)) == n_row * n_col, "mtmd.cpp", 2048, "(int)chunks.size() == n_row * n_col");
                    try self.addTextTokens(ctx.tok_slices_start.items);
                    var y: c_int = 0;
                    while (y < n_row) : (y += 1) {
                        var x: c_int = 0;
                        while (x < n_col) : (x += 1) {
                            const is_last_in_row = (x == n_col - 1);
                            if (ctx.tok_sli_img_start.items.len != 0) {
                                try self.addTextTokens(ctx.tok_sli_img_start.items);
                            } else if (ctx.sli_img_start_tmpl) |tmpl| {
                                // If using a template to preceed a slice image
                                const sz: usize = @intCast(stdlib.libc.snprintf(null, 0, tmpl, y + 1, x + 1) + 1);
                                const buf = try std.heap.c_allocator.alloc(u8, sz);
                                defer std.heap.c_allocator.free(buf);
                                _ = stdlib.libc.snprintf(buf.ptr, sz, tmpl, y + 1, x + 1);
                                try self.addTextStr(buf[0 .. sz - 1], true);
                            }

                            const curr_chunk = &chunks.items[@intCast(y * n_col + x)];
                            const curr_batch = &curr_chunk.tokens_image.?.batch_f32;
                            if (curr_batch.entries.items.len != 1) {
                                return mod.clip.throwErr("%s: expect 1 image in batch_f32", .{"add_media"});
                            }

                            mod.impl.logDbg("%s: adding slice image at row %d col %d\n", .{ "add_media", y, x });
                            try self.pushChunk(curr_chunk.*);
                            curr_chunk.* = .{};

                            try self.addTextTokens(ctx.tok_sli_img_end.items);
                            if (!is_last_in_row) try self.addTextTokens(ctx.tok_sli_img_mid.items);
                        }
                        if (y != n_row - 1 or ctx.tok_row_end_trail) try self.addTextTokens(ctx.tok_row_end.items);
                    }
                    try self.addTextTokens(ctx.tok_slices_end.items);
                }

                // add overview image (last)
                if (!ctx.ov_img_first) {
                    try self.addTextTokens(ctx.tok_ov_img_start.items);
                    try self.pushChunk(ov_chunk);
                    ov_chunk = .{};
                    try self.addTextTokens(ctx.tok_ov_img_end.items);
                }
            } else {
                if (preproc_out.entries.items.len == 0) {
                    mod.impl.logErr("%s: no image tokens produced by preprocessor (ref: https://github.com/ggml-org/llama.cpp/pull/24769)\n", .{"add_media"});
                    return 2;
                }

                if (ctx.projTypeV() == .deepseek4v) {
                    // the text model perceives input in blocks of N tokens (N = COMPRESS_PAD_TO = 4, same as the CSA compress ratio)
                    // image need to be aligned to block size, while adding IMAGE_PAD embeddings to the beginning
                    const alignment: i32 = 4;
                    var n_past: usize = 0;
                    for (self.cur.entries.items) |*e| n_past +%= mtmd_input_chunk_get_n_tokens(e);
                    preproc_out.entries.items[0].lead_pad = alignment - 1 - @as(i32, @intCast(n_past % alignment));
                }

                var n_tokens: usize = 0;
                for (preproc_out.entries.items) |*e| {
                    n_tokens = addInt(n_tokens, mod.clip.nOutputTokens(ctx_v.model, e));
                    if (mod.clip.nTemporalMerge(ctx_v.model) == 2) {
                        // [QWEN_VIDEO] pair input is merged to the same embd, so only count as one image
                        break;
                    }
                }

                const image_tokens = try std.heap.c_allocator.create(ImageTokens);
                image_tokens.* = .{};
                errdefer image_tokens.destroy();

                // [QWEN_VIDEO] improve this in the future
                image_tokens.n_temporal_merge = @bitCast(mod.clip.nTemporalMerge(ctx_v.model));

                if (mtmd_decode_use_mrope(ctx)) {
                    // for Qwen2VL, we need this information for M-RoPE decoding positions
                    image_tokens.nx = @bitCast(mod.clip.nOutputTokensX(ctx_v.model, &preproc_out.entries.items[0]));
                    image_tokens.ny = @bitCast(mod.clip.nOutputTokensY(ctx_v.model, &preproc_out.entries.items[0]));
                } else {
                    // other models, we only need the total number of tokens
                    image_tokens.nx = @truncate(n_tokens);
                    image_tokens.ny = 1;
                }
                image_tokens.pos = ctx.pos_type;
                // U1 uses M-RoPE, but unlike Qwen its image H/W coordinates are
                // zero-based and the whole image occupies one temporal position.
                if (ctx.projTypeV() == .sensenova_u1) {
                    image_tokens.pos = .sensenova_u1;
                }
                // HunyuanVL wraps the image grid with BOI/EOI and adds one newline per row,
                // and uses XD-RoPE (dim-3 = image index).
                else if (ctx.projTypeV() == .hunyuanvl) {
                    image_tokens.pos = .hunyuanvl;
                    image_tokens.image_idx = self.n_images_added;
                    mod.impl.ggmlAssert(n_tokens == @as(usize, image_tokens.nTokens()), "mtmd.cpp", 2144, "n_tokens == (size_t)image_tokens->n_tokens()");
                }

                image_tokens.batch_f32.is_audio = false;
                image_tokens.batch_f32.is_video = bitmaps[0].isVideoFrame();
                image_tokens.batch_f32.entries = preproc_out.entries;
                preproc_out.entries = .empty;
                // do NOT use preproc_out from this point on, it's moved

                try image_tokens.id.set(bitmaps[0].id.slice()); // optional

                mod.impl.logDbg("image_tokens->nx = %d\n", .{image_tokens.nx});
                mod.impl.logDbg("image_tokens->ny = %d\n", .{image_tokens.ny});
                mod.impl.logDbg("batch_f32 size = %d\n", .{@as(c_int, @intCast(image_tokens.batch_f32.entries.items.len))});

                try self.pushChunk(.{ .type = .image, .tokens_image = image_tokens });
            }

            if (ctx.img_end.len != 0) try self.addTextStr(ctx.img_end, true); // add image end token

            // advance image-chunk counter so the next image gets the next XD-RoPE dim-3 slot
            self.n_images_added += 1;
        } else {
            // handle audio

            mod.impl.ggmlAssert(bitmaps.len == 1, "mtmd.cpp", 2179, "bitmaps.size() == 1"); // no batching support for now
            const bitmap = bitmaps[0];

            const ctx_a = ctx.ctx_a orelse {
                mod.impl.logErr("%s: error: model does not support audio input\n", .{"add_media"});
                return 2;
            };

            if (self.soundtrack_of.get(bitmap)) |idx| {
                return self.addSoundtrackPiece(&self.soundtracks.items[idx], bitmap);
            }

            if (bitmap.nx == 0) {
                mod.impl.logErr("%s: error: empty audio data\n", .{"add_media"});
                return 2;
            }

            if (ctx.aud_beg.len != 0) try self.addTextStr(ctx.aud_beg, true); // add audio begin token

            // sanity check
            mod.impl.ggmlAssert(ctx.audio_preproc != null, "mtmd.cpp", 2201, "ctx->audio_preproc != nullptr");

            // qwen3tts: a clip with a transcript also gives the reference codes, see mtmd_qwen3tts_ref_encode()
            var ref_wav: mod.impl.ImageF32 = .{};
            defer ref_wav.deinit();
            var with_ref_codes = ctx_a.model.proj_type == .qwen3tts_spkenc and
                ctx.ctx_gen_a != null and ctx.ctx_gen_a.?.model.hasRefEncoder() and
                bitmap.transcript.slice().len != 0;

            // preprocess audio
            const source = try AudioSource.create();
            defer source.unref();
            {
                var dummy: std.ArrayList(f32) = .empty;
                defer dummy.deinit(std.heap.c_allocator);
                var samples: []const f32 = &.{};
                if (bitmap.isPlaceholder()) {
                    // TODO @ngxson : skip underlay processing if bitmap is placeholder
                    mod.impl.ggmlAssert(bitmap.ny == 1, "mtmd.cpp", 2217, "bitmap->ny == 1");
                    try resizeZero(f32, &dummy, bitmap.nx);
                    samples = dummy.items;
                } else {
                    const buf = bitmap.data.items;
                    mod.impl.ggmlAssert(buf.len > @sizeOf(f32), "mtmd.cpp", 2224, "buf.size() > sizeof(float)");
                    mod.impl.ggmlAssert(buf.len % @sizeOf(f32) == 0, "mtmd.cpp", 2225, "buf.size() % sizeof(float) == 0");
                    samples = @as([*]const f32, @ptrCast(@alignCast(buf.ptr)))[0 .. buf.len / @sizeOf(f32)];
                }
                if (ctx.audio_preproc == null) {
                    mod.impl.logErr("%s: this model takes audio input only via mtmd_audio_stream\n", .{"add_media"});
                    return 2;
                }
                if (with_ref_codes) {
                    // a cut clip no longer matches its transcript, so a long clip gives no codes at all
                    const sample_rate: usize = @intCast(ctx.ctx_gen_a.?.model.hparams.audio_sample_rate);
                    const max_samples: usize = @as(usize, @intCast(mod.model.Hparams.qwen3tts_max_ref_seconds)) * sample_rate;
                    if (samples.len > max_samples) {
                        mod.impl.logWrn("%s: speaker reference is %.1f s, longer than %d s, the reference codes are skipped\n", .{ "add_media", @as(f64, @floatFromInt(samples.len)) / @as(f64, @floatFromInt(sample_rate)), mod.model.Hparams.qwen3tts_max_ref_seconds });
                        with_ref_codes = false;
                    } else {
                        try ref_wav.setSize(.{ .width = @intCast(samples.len), .height = 1 }, false, true);
                        try ref_wav.cpyBuf(samples);
                    }
                }
                source.out.deinit();
                source.out = try ctx.audio_preproc.?.preprocess(samples);
                if (source.out.entries.items.len == 0) {
                    mod.impl.logErr("Unable to preprocess audio\n", .{});
                    return 2;
                }
            }

            // one chunk for the five entries of a chatterbox clip, one token per talker conditioning row
            if (ctx_a.model.proj_type == .chatterbox_spkenc) {
                mod.impl.ggmlAssert(source.out.entries.items.len == 5, "mtmd.cpp", 2256, "source->entries.size() == 5");
                // mtl: spkr, perceiver query rows, emotion; turbo: spkr, t3 speech tokens
                const n_query: usize = mod.clip.cbxReadTensor(ctx_a.model, "a.cenc.perceiver.pre_attention_query", null, 0) / @as(usize, @intCast(try ctx.nEmbdOut()));
                const n_tokens: usize = if (cbxIsMtl(ctx_a.model)) 2 + n_query else 1 + @as(usize, @intCast(source.out.entries.items[2].nx())) / 4;

                const audio_tokens = try std.heap.c_allocator.create(AudioTokens);
                audio_tokens.* = .{};
                errdefer audio_tokens.destroy();
                audio_tokens.batch_f32.is_audio = true;
                // `batch_f32.entries = std::move(source->entries)`
                audio_tokens.batch_f32.entries.deinit(std.heap.c_allocator);
                audio_tokens.batch_f32.entries = source.out.entries;
                source.out.entries = .empty;
                audio_tokens.n_tokens = @truncate(n_tokens);
                try audio_tokens.id.set(bitmap.id.slice());

                try self.pushChunk(.{ .type = .audio, .tokens_audio = audio_tokens });
            } else
            // consider each mel_spec as a separate audio chunk
            for (source.out.entries.items, 0..) |*entry, i| {
                var mel_f32 = try entry.clone();
                errdefer mel_f32.deinit();

                var n_tokens = addInt(0, mod.clip.nOutputTokens(ctx_a.model, &mel_f32));

                const audio_tokens = try std.heap.c_allocator.create(AudioTokens);
                audio_tokens.* = .{};
                errdefer audio_tokens.destroy();
                audio_tokens.batch_f32.is_audio = true;
                try audio_tokens.batch_f32.entries.append(std.heap.c_allocator, mel_f32);

                // the reference waveform is a second entry, its frames follow the speaker row
                if (with_ref_codes and i == 0) {
                    const gen_hparams = &ctx.ctx_gen_a.?.model.hparams;
                    var samples_per_frame: i64 = gen_hparams.mimi_downsample;
                    for (gen_hparams.seanet_ratios.items) |ratio| samples_per_frame *= ratio;
                    n_tokens +%= @bitCast(@as(i64, @divTrunc(@as(i64, ref_wav.nx()) + samples_per_frame - 1, samples_per_frame)));
                    try audio_tokens.batch_f32.entries.append(std.heap.c_allocator, ref_wav);
                    ref_wav = .{};
                }
                audio_tokens.n_tokens = @truncate(n_tokens);
                try audio_tokens.id.set(bitmap.id.slice()); // optional
                if (source.out.needsCompute()) {
                    audio_tokens.source = source.ref();
                    audio_tokens.source_idx = @intCast(i);
                }

                mod.impl.logDbg("audio_tokens->n_tokens = %d\n", .{audio_tokens.n_tokens});

                try self.pushChunk(.{ .type = .audio, .tokens_audio = audio_tokens });
            }

            if (ctx.aud_end.len != 0) try self.addTextStr(ctx.aud_end, true); // add audio end token
        }

        return 0;
    }

    /// Ports `add_voice` (mtmd.cpp:2328 @1579b0254): a voice is a filled
    /// track, its rows are the embeddings.
    fn addVoice(self: *Tokenizer, bitmap: *const Bitmap) mod.clip.Error!i32 {
        if (bitmap.ny == 0) {
            mod.impl.logErr("%s: error: voice \"%s\" holds no embeddings\n", .{ "add_voice", bitmap.id.cStr() });
            return 2;
        }
        const track = try std.heap.c_allocator.create(AudioTrack);
        track.* = .{};
        defer track.unref();
        track.n_tokens = bitmap.ny;
        const buf = bitmap.data.items;
        const rows: [*]const f32 = @ptrCast(@alignCast(buf.ptr));
        try track.embd.appendSlice(std.heap.c_allocator, rows[0 .. buf.len / @sizeOf(f32)]);
        if (bitmap.gen_ref) |g| track.gen_ref = g.retain();

        const audio_tokens = try std.heap.c_allocator.create(AudioTokens);
        audio_tokens.* = .{};
        errdefer audio_tokens.destroy();
        audio_tokens.n_tokens = bitmap.ny;
        try audio_tokens.id.set(bitmap.id.slice());
        audio_tokens.track = track.ref();

        try self.pushChunk(.{ .type = .audio, .tokens_audio = audio_tokens });
        return 0;
    }

    /// Ports `add_soundtrack_piece` (mtmd.cpp:2354 @1579b0254): a piece of a
    /// soundtrack goes in without the audio markers, it lies inside the span of
    /// its video.
    fn addSoundtrackPiece(self: *Tokenizer, st: *Soundtrack, bitmap: *const Bitmap) mod.clip.Error!i32 {
        const ctx = self.ctx;
        if (st.track == null) {
            var samples: std.ArrayList(f32) = .empty;
            defer samples.deinit(std.heap.c_allocator);
            for (st.pieces.items) |piece| {
                if (piece.isPlaceholder()) {
                    try samples.appendNTimes(std.heap.c_allocator, 0.0, piece.nx);
                } else {
                    const data: [*]const f32 = @ptrCast(@alignCast(piece.data.items.ptr));
                    try samples.appendSlice(std.heap.c_allocator, data[0..piece.nx]);
                }
            }
            if (ctx.audio_preproc == null) {
                mod.impl.logErr("%s: unable to preprocess the soundtrack\n", .{"add_soundtrack_piece"});
                return 2;
            }
            const source = try AudioSource.create();
            defer source.unref();
            source.out = try ctx.audio_preproc.?.preprocess(samples.items);
            if (source.out.entries.items.len != 1) {
                mod.impl.logErr("%s: unable to preprocess the soundtrack\n", .{"add_soundtrack_piece"});
                return 2;
            }
            var mel_f32 = try source.out.entries.items[0].clone();
            errdefer mel_f32.deinit();
            const t = try std.heap.c_allocator.create(AudioTrack);
            t.* = .{};
            st.track = t;
            t.n_tokens = @bitCast(mod.clip.nOutputTokens(ctx.ctx_a.?.model, &mel_f32));
            if (source.out.needsCompute()) {
                t.source = source.ref();
            }
            t.batch_f32.is_audio = true;
            try t.batch_f32.entries.append(std.heap.c_allocator, mel_f32);
        }

        // rows of [begin, end): round(sample / samples per row), the last piece takes the rest of the track
        const samples_per_row: f64 = 8.0 * @as(f64, @floatFromInt(ctx.ctx_a.?.model.hparams.audio_hop_len)); // one row per 8 mel frames
        const n_tokens = st.track.?.n_tokens;
        st.n_samples += bitmap.nx;
        const begin = st.n_assigned;
        const end: u32 = if (bitmap == st.pieces.items[st.pieces.items.len - 1])
            n_tokens
        else
            std.math.clamp(@as(u32, @intFromFloat(stdlib.libm.nearbyint(@as(f64, @floatFromInt(st.n_samples)) / samples_per_row))), begin, n_tokens);
        st.n_assigned = end;
        if (end == begin) return 0;

        const audio_tokens = try std.heap.c_allocator.create(AudioTokens);
        audio_tokens.* = .{};
        errdefer audio_tokens.destroy();
        audio_tokens.n_tokens = end - begin;
        audio_tokens.track = st.track.?.ref();
        audio_tokens.row_begin = begin;
        try audio_tokens.id.set(bitmap.id.slice());
        try self.pushChunk(.{ .type = .audio, .tokens_audio = audio_tokens });
        return 0;
    }

    /// `add_text("<image_id>" + std::to_string(n_images_added) + "</image_id>", true)`,
    /// as `add_media` writes it for MiniCPM-V 4.6/4.7.
    fn addImageId(self: *Tokenizer) mod.clip.Error!void {
        var buf: [64]u8 = undefined;
        const n = stdlib.libc.snprintf(&buf, buf.len, "<image_id>%u</image_id>", self.n_images_added);
        try self.addTextStr(buf[0..@intCast(n)], true);
    }

    /// Ports `add_canvas_chunk` (mtmd.cpp:2412 @1579b0254): MiniCPM-V 4.7
    /// puts the overview and all slices in one chunk, and clip appends the
    /// separators after each tile:
    ///   [ov] </image><slice> [S00] </slice><slice> [S01] </slice>\n<slice> [S10] </slice><slice> [S11] </slice>
    /// `preproc_out`'s images are moved out.
    fn addCanvasChunk(self: *Tokenizer, preproc_out: *mod.image.PreprocOut, id: *const Str) mod.clip.Error!void {
        const ctx_v = self.ctx.ctx_v.?;
        const n_col = preproc_out.grid_x;
        const n_row = preproc_out.grid_y;
        const slices = preproc_out.entries.items;
        mod.impl.ggmlAssert(preproc_out.hasOverview(), "mtmd.cpp", 2416, "preproc_out.has_overview()");
        mod.impl.ggmlAssert(@as(c_int, @intCast(slices.len)) == n_col * n_row, "mtmd.cpp", 2417, "(int) slices.size() == n_col * n_row");

        const ov = &preproc_out.overview;
        ov.suffix_type = .minicpmv_ov;
        if (slices.len != 0) {
            ov.suffix_type = .minicpmv_ov_slice;
            ov.anyres.grid_x = n_col;
            ov.anyres.grid_y = n_row;
        }
        var y: c_int = 0;
        while (y < n_row) : (y += 1) {
            var x: c_int = 0;
            while (x < n_col) : (x += 1) {
                const suffix = &slices[@intCast(y * n_col + x)].suffix_type;
                if (y == n_row - 1 and x == n_col - 1) {
                    suffix.* = .minicpmv_last;
                } else if (x == n_col - 1) {
                    suffix.* = .minicpmv_row_end;
                } else {
                    suffix.* = .minicpmv_slice;
                }
            }
        }

        const image_tokens = try std.heap.c_allocator.create(ImageTokens);
        image_tokens.* = .{};
        errdefer image_tokens.destroy();
        image_tokens.pos = .canvas;
        try image_tokens.id.set(id.slice());
        const entries = &image_tokens.batch_f32.entries;
        try entries.ensureTotalCapacity(std.heap.c_allocator, 1 + slices.len);
        entries.appendAssumeCapacity(ov.*);
        ov.* = .{};
        for (slices) |s| entries.appendAssumeCapacity(s);
        preproc_out.entries.clearRetainingCapacity();
        // token grid of the last entry, the grids of the other entries are scaled from it
        const last = &entries.items[entries.items.len - 1];
        image_tokens.nx = @bitCast(mod.clip.nOutputTokensX(ctx_v.model, last));
        image_tokens.ny = @bitCast(mod.clip.nOutputTokensY(ctx_v.model, last));

        var n_tokens: usize = 0;
        for (entries.items) |*entry| n_tokens = addInt(n_tokens, mod.clip.nOutputTokens(ctx_v.model, entry));
        mod.impl.ggmlAssert(n_tokens == image_tokens.nTokens(), "mtmd.cpp", 2455, "n_tokens == image_tokens->n_tokens()");

        try self.pushChunk(.{ .type = .image, .tokens_image = image_tokens });
    }

    /// Ports `split_batch_to_chunk` (mtmd.cpp:2466 @1579b0254): the
    /// overview, then each slice, as image chunks of one image each.
    /// `preproc_out`'s images are moved out.
    fn splitBatchToChunk(self: *Tokenizer, preproc_out: *mod.image.PreprocOut, id: *const Str) mod.clip.Error!std.ArrayList(InputChunk) {
        var chunks: std.ArrayList(InputChunk) = .empty;
        errdefer {
            for (chunks.items) |*ch| ch.deinit();
            chunks.deinit(std.heap.c_allocator);
        }

        // overview image first
        const overview = &preproc_out.overview;
        if (overview.nx() == 0 or overview.ny() == 0) {
            return mod.clip.throwErr("%s: invalid overview image for llava-uhd style preprocessing\n", .{"split_batch_to_chunk"});
        }
        try self.processChunk(&chunks, overview, id);

        // then, process slices
        for (preproc_out.entries.items) |*entry| {
            if (entry.nx() == 0 or entry.ny() == 0) {
                return mod.clip.throwErr("%s: invalid image slice for llava-uhd style preprocessing\n", .{"split_batch_to_chunk"});
            }
            try self.processChunk(&chunks, entry, id);
        }

        return chunks;
    }

    /// `split_batch_to_chunk`'s `process_chunk` lambda (mtmd.cpp:2469
    /// @1579b0254). `img` is moved out.
    fn processChunk(self: *Tokenizer, chunks: *std.ArrayList(InputChunk), img: *mod.impl.ImageF32, id: *const Str) mod.clip.Error!void {
        const image_tokens = try std.heap.c_allocator.create(ImageTokens);
        image_tokens.* = .{};
        errdefer image_tokens.destroy();
        image_tokens.nx = @bitCast(mod.clip.nOutputTokens(self.ctx.ctx_v.?.model, img));
        image_tokens.ny = 1;
        try image_tokens.batch_f32.entries.append(std.heap.c_allocator, img.*);
        img.* = .{};
        try image_tokens.id.set(id.slice());

        mod.impl.ggmlAssert(image_tokens.nx > 0, "mtmd.cpp", 2476, "image_tokens->nx > 0");

        try chunks.append(std.heap.c_allocator, .{ .type = .image, .tokens_image = image_tokens });
    }

    /// Ports `mtmd_tokenize_text_internal` (mtmd.cpp:2527 @1579b0254),
    /// copied upstream from `common_tokenize`. The caller owns the tokens.
    fn tokenizeTextInternal(vocab: *const llama.impl.llama_c.struct_llama_vocab, text: []const u8, add_special: bool, parse_special: bool) mod.clip.Error!std.ArrayList(llama.impl.llama_c.llama_token) {
        // upper limit for the number of tokens
        var n_tokens: c_int = @truncate(@as(isize, @intCast(text.len)) + 2 * @as(isize, @intFromBool(add_special)));
        var result: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
        errdefer result.deinit(std.heap.c_allocator);
        try resizeZero(llama.impl.llama_c.llama_token, &result, @intCast(n_tokens));
        // libllama's throw (a vocabulary with no byte token for a byte) is
        // `error.Thrown` here, rethrown for `mtmd_tokenize`'s catch, as the
        // C++'s exception reaches it.
        var exc: llama.impl.Exception = .{};
        n_tokens = llama.api.vocab.tokenize(vocab, text, result.items, add_special, parse_special, &exc) catch
            return mod.clip.throwStr(exc.what());
        if (n_tokens == std.math.minInt(i32)) {
            return mod.clip.throwStr("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
        }
        if (n_tokens < 0) {
            try resizeZero(llama.impl.llama_c.llama_token, &result, @intCast(-n_tokens));
            const check = llama.api.vocab.tokenize(vocab, text, result.items, add_special, parse_special, &exc) catch
                return mod.clip.throwStr(exc.what());
            mod.impl.ggmlAssert(check == -n_tokens, "mtmd.cpp", 2545, "check == -n_tokens");
        } else {
            result.shrinkRetainingCapacity(@intCast(n_tokens));
        }
        return result;
    }
};

/// Ports `mtmd_tokenize` (mtmd.cpp:2553 @1579b0254).
pub fn mtmd_tokenize(ctx: *const Context, output: *InputChunks, text: *const InputText, bitmaps: ?[*]const *const Bitmap, n_bitmaps: usize) callconv(.c) i32 {
    var tokenizer: Tokenizer = undefined;
    const bmps: []const *const Bitmap = if (n_bitmaps == 0) &.{} else bitmaps.?[0..n_bitmaps];
    tokenizer.init(ctx, text, bmps) catch |e| {
        tokenizer.deinit();
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_tokenize", whatOf(e) });
        return 2;
    };
    defer tokenizer.deinit();
    return tokenizer.tokenize(output) catch |e| {
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_tokenize", whatOf(e) });
        return 2;
    };
}

/// Ports `mtmd_tokenize_from_parts` (mtmd.cpp:2567 @1579b0254): as
/// `mtmd_tokenize`, from a list of text and media parts in place of a
/// marked prompt. Returns 1 when a part has both or neither of text and
/// bitmap set.
pub fn mtmd_tokenize_from_parts(ctx: *const Context, output: *InputChunks, parts: ?[*]const *const InputPart, n_parts: usize, add_special: bool) callconv(.c) i32 {
    const ps: []const *const InputPart = if (n_parts == 0) &.{} else parts.?[0..n_parts];
    for (ps, 0..) |p, i| {
        if ((p.text == null) == (p.bitmap == null)) {
            mod.impl.logErr("%s: part %zu must have either text or bitmap set, not both\n", .{ "mtmd_tokenize_from_parts", i });
            return 1;
        }
        if (p.text != null and p.text.?.text == null) {
            mod.impl.logErr("%s: part %zu has null text pointer\n", .{ "mtmd_tokenize_from_parts", i });
            return 1;
        }
    }
    var tokenizer: Tokenizer = undefined;
    tokenizer.initParts(ctx, ps, add_special) catch |e| {
        tokenizer.deinit();
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_tokenize_from_parts", whatOf(e) });
        return 2;
    };
    defer tokenizer.deinit();
    return tokenizer.tokenize(output) catch |e| {
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_tokenize_from_parts", whatOf(e) });
        return 2;
    };
}

// -----------------------------------------------------------------------------
// encoding

/// Ports `mtmd_encode_impl` (mtmd.cpp:2591 @1579b0254).
fn encodeImpl(ctx: *Context, image_tokens: *const ImageTokens, out_embd: *std.ArrayList(f32)) mod.clip.Error!i32 {
    const ctx_clip = ctx.ctx_v orelse {
        mod.impl.logErr("%s: this API does not support non-vision input, please use mtmd_encode_chunk instead\n", .{"mtmd_encode_impl"});
        return 1;
    };

    const n_embd_out: c_int = @truncate(try ctx.nEmbdOut());
    const n_tokens_out = image_tokens.nTokens();
    try resizeZero(f32, out_embd, @as(usize, @bitCast(@as(isize, n_embd_out))) *% n_tokens_out);

    if (image_tokens.isPlaceholder()) {
        mod.impl.logErr("%s: image tokens batch is placeholder\n", .{"mtmd_encode_impl"});
        return 1;
    }

    if (image_tokens.pos == .canvas) {
        // the tiles differ in size, encode them one by one
        var offset: usize = 0;
        for (image_tokens.batch_f32.entries.items) |*entry| {
            var one: mod.impl.ImageF32Batch = .{};
            defer one.deinit();
            try one.entries.append(std.heap.c_allocator, try entry.clone());
            var embd: std.ArrayList(f32) = .empty;
            defer embd.deinit(std.heap.c_allocator);
            try resizeZero(f32, &embd, @as(usize, @bitCast(@as(isize, n_embd_out))) *% @as(usize, @bitCast(@as(isize, mod.clip.nOutputTokens(ctx_clip.model, entry)))));
            if (!try ctx_clip.encodeBatch(ctx.n_threads, &one, &embd)) {
                return 1;
            }
            mod.impl.ggmlAssert(offset + embd.items.len <= out_embd.items.len, "mtmd.cpp", 2617, "offset + embd.size() <= out_embd.size()");
            @memcpy(out_embd.items[offset..][0..embd.items.len], embd.items);
            offset += embd.items.len;
        }
        mod.impl.ggmlAssert(offset == out_embd.items.len, "mtmd.cpp", 2621, "offset == out_embd.size()");
        return 0;
    }

    const ok = try ctx_clip.encodeBatch(ctx.n_threads, &image_tokens.batch_f32, out_embd);
    return if (ok) 0 else 1;
}

/// Ports `mtmd_audio_batch_prepare` (mtmd.cpp:2636 @1579b0254): a copy of
/// `batch_f32`, its mel computed from `source` when there is one.
///
/// Parameters: `batch` receives the copy, owned by the caller.
/// Return: false when the mel cannot be computed.
pub fn audioBatchPrepare(ctx: *Context, batch_f32: *const mod.impl.ImageF32Batch, source: ?*AudioSource, idx: u32, batch: *mod.impl.ImageF32Batch) mod.clip.Error!bool {
    batch.deinit();
    batch.* = try batch_f32.clone();
    if (source) |src| {
        if (!try ctx.audio_preproc.?.compute(&src.out)) {
            mod.impl.logErr("%s: unable to compute the mel\n", .{"mtmd_audio_batch_prepare"});
            return false;
        }
        mod.impl.ggmlAssert(idx < src.out.entries.items.len, "mtmd.cpp", 2643, "idx < source->entries.size()");
        batch.entries.items[0].deinit();
        batch.entries.items[0] = try src.out.entries.items[idx].clone();
    }
    return true;
}

/// Ports `mtmd_audio_batch_encode` (mtmd.cpp:2649 @1579b0254): an audio
/// batch through the audio subcontext, its mel computed first when the chunk
/// shares a deferred source.
fn audioBatchEncode(ctx: *Context, batch_f32: *const mod.impl.ImageF32Batch, source: ?*AudioSource, idx: u32, out_embd: *std.ArrayList(f32)) mod.clip.Error!bool {
    var batch: mod.impl.ImageF32Batch = .{};
    defer batch.deinit();
    return try audioBatchPrepare(ctx, batch_f32, source, idx, &batch) and try ctx.ctx_a.?.encodeBatch(ctx.n_threads, &batch, out_embd);
}

/// Ports `mtmd_fish_s2_ref_encode` (mtmd.cpp:2655 @1579b0254): one
/// backbone row per reference frame; the codes go to `ctx.gen_ref`, see
/// `mtmd_gen_state_set_ref`.
fn fishS2RefEncode(ctx: *Context, audio_tokens: *const AudioTokens, out_embd: *std.ArrayList(f32)) mod.clip.Error!i32 {
    var batch: mod.impl.ImageF32Batch = .{};
    defer batch.deinit();
    if (!try audioBatchPrepare(ctx, &audio_tokens.batch_f32, audio_tokens.source, audio_tokens.source_idx, &batch)) {
        return 1;
    }
    var codes: std.ArrayList(i32) = .empty;
    defer codes.deinit(std.heap.c_allocator);
    try resizeZero(f32, out_embd, @as(usize, audio_tokens.n_tokens) *% @as(usize, @intCast(try ctx.nEmbdOut())));

    var params: mod.clip.EncodeParams = .{};
    params.imgs = &batch;
    params.n_threads = ctx.n_threads;
    params.out_embd = out_embd;
    params.out_codes = &codes;
    if (!try mod.clip.encode(ctx.ctx_a.?, &params)) {
        return 1;
    }
    const n_cb: usize = @intCast(mod.graph.ne(ctx.ctx_a.?.model.gen_code_embd_w, 2));
    if (codes.items.len != @as(usize, audio_tokens.n_tokens) *% n_cb) {
        mod.impl.logErr("%s: %zu reference codes for %u frames\n", .{ "mtmd_fish_s2_ref_encode", codes.items.len, audio_tokens.n_tokens });
        return 1;
    }
    std.mem.swap(std.ArrayList(i32), &ctx.gen_ref.tokens, &codes);
    return 0;
}

/// Ports `mtmd_qwen3tts_ref_encode` (mtmd.cpp:2682 @1579b0254): the speaker
/// row, then one talker input row per reference frame. The reference codes
/// go to `ctx.gen_ref`, so GEN_WAV continues from them (see
/// `mtmd_gen_state_set_ref`).
fn qwen3ttsRefEncode(ctx: *Context, audio_tokens: *const AudioTokens, out_embd: *std.ArrayList(f32)) mod.clip.Error!i32 {
    const func = "mtmd_qwen3tts_ref_encode";
    const n_embd: usize = @intCast(try ctx.nEmbdOut());
    const entries = audio_tokens.batch_f32.entries.items;
    mod.impl.ggmlAssert(entries.len == 2, "mtmd.cpp", 2685, "entries.size() == 2");

    var mel: mod.impl.ImageF32Batch = .{ .is_audio = true };
    defer mel.deinit();
    try mel.entries.append(std.heap.c_allocator, try entries[0].clone());

    var speaker: std.ArrayList(f32) = .empty;
    defer speaker.deinit(std.heap.c_allocator);
    try speaker.appendNTimes(std.heap.c_allocator, 0.0, n_embd);
    if (!try audioBatchEncode(ctx, &mel, audio_tokens.source, audio_tokens.source_idx, &speaker)) {
        return 1;
    }

    var wav: mod.impl.ImageF32Batch = .{ .is_audio = true };
    defer wav.deinit();
    try wav.entries.append(std.heap.c_allocator, try entries[1].clone());

    var codes: std.ArrayList(i32) = .empty;
    defer codes.deinit(std.heap.c_allocator);
    var rows: std.ArrayList(f32) = .empty;
    defer rows.deinit(std.heap.c_allocator);

    var params: mod.clip.EncodeParams = .{};
    params.imgs = &wav;
    params.n_threads = ctx.n_threads;
    params.gen_process = .tokenize;
    params.out_codes = &codes;
    params.out_code_embd = &rows;

    if (!try mod.clip.encode(ctx.ctx_gen_a.?, &params)) {
        mod.impl.logErr("%s: encode failed (reference codes)\n", .{func});
        return 1;
    }
    if (rows.items.len != @as(usize, audio_tokens.n_tokens -% 1) *% n_embd) {
        mod.impl.logErr("%s: %zu reference rows, expected %u\n", .{ func, rows.items.len / n_embd, audio_tokens.n_tokens -% 1 });
        return 1;
    }

    out_embd.clearRetainingCapacity();
    try out_embd.appendSlice(std.heap.c_allocator, speaker.items);
    try out_embd.appendSlice(std.heap.c_allocator, rows.items);
    std.mem.swap(std.ArrayList(i32), &ctx.gen_ref.tokens, &codes);
    return 0;
}

/// Ports `mtmd_encode_chunk_impl` (mtmd.cpp:2725 @1579b0254).
fn encodeChunkImpl(ctx: *Context, chunk: *const InputChunk, out_embd: *std.ArrayList(f32)) mod.clip.Error!i32 {
    ctx.gen_ref.deinit(); // see mtmd_gen_state_set_ref()
    if (chunk.type == .text) {
        mod.impl.logWrn("mtmd_encode_chunk has no effect for text chunks\n", .{});
        return 0;
    } else if (chunk.type == .image) {
        if (ctx.ctx_v == null) {
            mod.impl.logErr("%s: model does not support vision input\n", .{"mtmd_encode_chunk_impl"});
            return 1;
        }
        const t = chunk.tokens_image orelse {
            mod.impl.logErr("%s: image tokens are null\n", .{"mtmd_encode_chunk_impl"});
            return 1;
        };
        if (t.isPlaceholder()) {
            mod.impl.logErr("%s: image tokens batch is placeholder\n", .{"mtmd_encode_chunk_impl"});
            return 1;
        }
        return encodeImpl(ctx, t, out_embd);
    } else if (chunk.type == .audio) {
        const t = chunk.tokens_audio orelse {
            mod.impl.logErr("%s: audio tokens are null\n", .{"mtmd_encode_chunk_impl"});
            return 1;
        };
        if (t.isPlaceholder()) {
            mod.impl.logErr("%s: audio tokens batch is placeholder\n", .{"mtmd_encode_chunk_impl"});
            return 1;
        }
        // a filled track (e.g. a voice) needs no audio encoder
        if (ctx.ctx_a == null and (t.track == null or t.track.?.embd.items.len == 0)) {
            mod.impl.logErr("%s: model does not support audio input\n", .{"mtmd_encode_chunk_impl"});
            return 1;
        }
        if (t.track) |track| {
            if (track.embd.items.len == 0) {
                // no padding here: this path requires n_embd_out() to equal the audio width
                // (soundtrack tracks are LFM3-only today, models without deepstack vision)
                try resizeZero(f32, &track.embd, @as(usize, track.n_tokens) *% @as(usize, @bitCast(@as(isize, @truncate(try ctx.nEmbdOut())))));
                if (!try audioBatchEncode(ctx, &track.batch_f32, track.source, 0, &track.embd)) {
                    track.embd.clearRetainingCapacity();
                    return 1;
                }
            }
            const ne = track.embd.items.len / track.n_tokens;
            const off = @as(usize, t.row_begin) * ne;
            out_embd.clearRetainingCapacity();
            try out_embd.appendSlice(std.heap.c_allocator, track.embd.items[off .. off + @as(usize, t.n_tokens) * ne]);
            if (track.gen_ref) |g| try ctx.gen_ref.assign(&g.ref);
            return 0;
        }
        if (ctx.ctx_a.?.model.proj_type == .chatterbox_spkenc) {
            return cbxRefEncode(ctx, t, out_embd);
        }
        if (ctx.ctx_a.?.model.proj_type == .voxcpm2_spkenc) {
            return voxcpm2RefEncode(ctx, t, out_embd);
        }
        if (ctx.ctx_a.?.model.proj_type == .fish_s2_spkenc) {
            return fishS2RefEncode(ctx, t, out_embd);
        }
        if (ctx.ctx_a.?.model.proj_type == .qwen3tts_spkenc and t.batch_f32.entries.items.len == 2) {
            return qwen3ttsRefEncode(ctx, t, out_embd);
        }
        // the audio graph writes rows of the audio width; pad to the vision width if wider
        const n_tokens: usize = t.n_tokens;
        const n_embd_a: usize = @bitCast(@as(isize, mod.clip.nMmprojEmbd(ctx.ctx_a.?.model)));
        const n_embd_out: usize = @bitCast(@as(isize, @truncate(try ctx.nEmbdOut())));
        try resizeZero(f32, out_embd, n_tokens *% n_embd_a);
        const ok = try audioBatchEncode(ctx, &t.batch_f32, t.source, t.source_idx, out_embd);
        if (ok and n_embd_out != n_embd_a) {
            try mod.audio.embdPadRows(out_embd, n_tokens, n_embd_a, n_embd_out);
        }
        return if (ok) 0 else 1;
    }

    mod.impl.logErr("%s: unknown chunk type %d\n", .{ "mtmd_encode_chunk_impl", @as(c_int, @backingInt(chunk.type)) });
    return 1;
}

/// Ports `mtmd_encode_chunk` (mtmd.cpp:2806 @1579b0254): the non-batching
/// version, under the context's compute lock.
pub fn mtmd_encode_chunk(ctx: *Context, chunk: *const InputChunk) callconv(.c) i32 {
    ctx.compute_mutex.lock();
    defer ctx.compute_mutex.unlock();
    return encodeChunkImpl(ctx, chunk, &ctx.out_embd) catch |e| {
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_encode_chunk", whatOf(e) });
        return 1;
    };
}

/// Ports `mtmd_encode` (mtmd.cpp:2817 @1579b0254).
pub fn mtmd_encode(ctx: *Context, image_tokens: *const ImageTokens) callconv(.c) i32 {
    ctx.compute_mutex.lock();
    defer ctx.compute_mutex.unlock();
    return encodeImpl(ctx, image_tokens, &ctx.out_embd) catch |e| {
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_encode", whatOf(e) });
        return 1;
    };
}

/// Ports `mtmd_get_output_embd` (mtmd.cpp:2827 @1579b0254).
pub fn mtmd_get_output_embd(ctx: *Context) callconv(.c) ?[*]f32 {
    return dataPtr(f32, &ctx.out_embd);
}

// -----------------------------------------------------------------------------
// audio generation

/// Ports `mtmd_gen_audio_get_info` (mtmd.cpp:2835 @1579b0254).
pub fn mtmd_gen_audio_get_info(ctx: *const Context) callconv(.c) GenAudioInfo {
    var info: GenAudioInfo = .{ .type = .none, .sample_rate = 0, .n_channels = 1, .model_variant = "", .n_voices = 0 };
    const g = ctx.ctx_gen_a orelse {
        info.type = .none;
        return info;
    };
    // `Loader.getString` keeps a NUL past the string's end.
    info.model_variant = @ptrCast(g.model.hparams.gen_model_variant.ptr);
    info.n_voices = @intCast(g.model.gen_voices.count());
    switch (g.model.proj_type) {
        .qwen3tts_gen => {
            info.type = .qwen3tts;
            info.sample_rate = 24000;
        },
        .pockettts_gen => {
            info.type = .pockettts;
            info.sample_rate = 24000;
        },
        .moshi_gen => {
            info.type = .moshi;
            info.sample_rate = 24000;
        },
        .soprano => {
            info.type = .soprano;
            info.sample_rate = 32000;
        },
        .lfm3a_gen => {
            info.type = .lfm3a;
            info.sample_rate = 24000;
        },
        .chatterbox => {
            info.type = .chatterbox;
            info.sample_rate = 24000;
        },
        .drama3_gen => {
            info.type = .drama3;
            info.sample_rate = 44100;
        },
        .zonos3_gen => {
            info.type = .zonos3;
            info.sample_rate = 44100;
        },
        .yue2_gen => {
            info.type = .yue2;
            info.sample_rate = 48000;
            info.n_channels = mod.models.yue2_gen.n_channels;
        },
        .minimax_music3_gen => {
            info.type = .minimax_music3;
            info.sample_rate = 44100;
            info.n_channels = mod.models.music3_gen.n_channels;
        },
        .fish_s2_gen => {
            info.type = .fish_s2;
            info.sample_rate = 44100;
        },
        .voxcpm2_gen => {
            info.type = .voxcpm2;
            info.sample_rate = 48000;
        },
        .kokoro => {
            info.type = .kokoro;
            info.sample_rate = 24000;
        },
        .tiny_voca => {
            info.type = .tiny_voca;
            info.sample_rate = 24000;
        },
        else => info.type = .none,
    }
    return info;
}

/// Ports `mtmd_gen_audio_read_tensor` (mtmd.cpp:2913 @1579b0254): a named
/// tensor of the gen audio model as F32, returns the element count (0 if not
/// found); `out` may be null to query the size.
pub fn mtmd_gen_audio_read_tensor(ctx: *Context, name: [*:0]const u8, out: ?[*]f32, n_max: usize) callconv(.c) usize {
    const g = ctx.ctx_gen_a orelse return 0;
    return mod.clip.cbxReadTensor(g.model, std.mem.span(name), out, n_max);
}

// -----------------------------------------------------------------------------
// chatterbox speaker-clip cloning: the five entries of a CHATTERBOX_SPKENC
// chunk to talker conditioning rows and the flow decoder's reference

/// A one-entry audio batch holding a copy of `mel`, as `cbx_ref_xvec` and
/// `cbx_ref_tokenize` build it. The caller owns the batch.
fn cbxOneEntryBatch(mel: *const mod.impl.ImageF32) mod.clip.Error!mod.impl.ImageF32Batch {
    var batch: mod.impl.ImageF32Batch = .{};
    errdefer batch.deinit();
    batch.is_audio = true;
    {
        var mel_img: mod.impl.ImageF32 = .{};
        errdefer mel_img.deinit();
        try mel_img.setSize(mel.getSize(), false, true);
        try mel_img.cpyBuf(mel.buf.items);
        try batch.entries.append(std.heap.c_allocator, mel_img);
    }
    return batch;
}

/// Ports `cbx_ref_xvec` (mtmd.cpp:2921 @1579b0254): the raw 192-dim
/// CAMPPlus x-vector of the fbank entry.
fn cbxRefXvec(ctx: *Context, fbank: *const mod.impl.ImageF32, xvec: *std.ArrayList(f32)) mod.clip.Error!bool {
    var batch = try cbxOneEntryBatch(fbank);
    defer batch.deinit();
    try resizeZero(f32, xvec, 192);
    if (!try ctx.ctx_a.?.encodeBatch(ctx.n_threads, &batch, xvec)) {
        mod.impl.logErr("%s: speaker encoder failed\n", .{"cbx_ref_xvec"});
        return false;
    }
    return true;
}

/// Ports `cbx_ref_tokenize` (mtmd.cpp:2937 @1579b0254): the s3 speech
/// tokens of a log-mel entry; `rows` optionally receives their speech
/// embedding rows.
fn cbxRefTokenize(ctx: *Context, mel: *const mod.impl.ImageF32, codes: *std.ArrayList(i32), rows: ?*std.ArrayList(f32)) mod.clip.Error!i32 {
    var batch = try cbxOneEntryBatch(mel);
    defer batch.deinit();

    var out_codes: std.ArrayList(i32) = .empty;
    defer out_codes.deinit(std.heap.c_allocator);
    var out_embd: std.ArrayList(f32) = .empty;
    defer out_embd.deinit(std.heap.c_allocator);

    var params: mod.clip.EncodeParams = .{
        .imgs = &batch,
        .n_threads = ctx.n_threads,
        .gen_process = .tokenize,
        .out_codes = &out_codes,
        .out_code_embd = if (rows != null) &out_embd else null,
    };

    if (!try mod.clip.encode(ctx.ctx_gen_a.?, &params)) {
        mod.impl.logErr("%s: encode failed (tokenize)\n", .{"cbx_ref_tokenize"});
        return 1;
    }

    codes.deinit(std.heap.c_allocator);
    codes.* = out_codes;
    out_codes = .empty;
    if (rows) |r| {
        r.deinit(std.heap.c_allocator);
        r.* = out_embd;
        out_embd = .empty;
    }
    return 0;
}

/// A lambda of `cbx_ref_cond`, its `read_t` (mtmd.cpp:2974 @1579b0254): a
/// chatterbox host tensor as F32, or null if it is missing or not
/// `n_expect` long (0 accepts any non-empty size). The slice is allocated
/// from `a`.
fn cbxReadT(a: std.mem.Allocator, ctx_clip: *mod.clip.Ctx, name: []const u8, n_expect: usize) mod.clip.Error!?[]f32 {
    const n = mod.clip.cbxReadTensor(ctx_clip.model, name, null, 0);
    if (n == 0 or (n_expect > 0 and n != n_expect)) {
        return null;
    }
    const v = try a.alloc(f32, n);
    @memset(v, 0.0);
    return if (mod.clip.cbxReadTensor(ctx_clip.model, name, v.ptr, n) == n) v else null;
}

/// `sum += (x[i] - mean) * (x[i] - mean)` over a `float` row into a
/// `double`, as the reference `mtmd.o` computes `cbx_ref_cond`'s
/// `layer_norm` variance: the loop vectorizer's strict in-order reduction,
/// products rounded in whole groups of four and only the `n % 4` past the
/// last group fused (read off its disassembly at `-O2`, baseline CPU; the
/// same shape as `audio.zig`'s `strictSquareSum`).
fn cbxStrictSquareSum(row: []const f32, mean: f64) f64 {
    var sum: f64 = 0.0;
    const split = row.len - row.len % 4;
    for (row[0..split]) |v| {
        const d: f64 = @as(f64, v) - mean;
        sum += d * d;
    }
    for (row[split..]) |v| {
        const d: f64 = @as(f64, v) - mean;
        sum = @mulAdd(f64, d, d, sum);
    }
    return sum;
}

/// The perceiver's weights: the locals of `cbx_ref_cond`'s perceiver arm,
/// which opens on its `query` (mtmd.cpp:3095 @1579b0254), that its lambdas
/// capture.
const CbxPerceiver = struct {
    a: std.mem.Allocator,
    n_e: usize,
    n_head: usize,
    d_head: usize,
    ln_w: []const f32,
    ln_b: []const f32,
    wq: []const f32,
    bq: []const f32,
    wk: []const f32,
    bk: []const f32,
    wv: []const f32,
    bv: []const f32,
    wo: []const f32,
    bo: []const f32,

    /// The `layer_norm` lambda (mtmd.cpp:3115 @1579b0254).
    fn layerNorm(self: *const CbxPerceiver, in: []const f32, out: []f32) void {
        const n_e = self.n_e;
        var mean: f64 = 0.0;
        for (in[0..n_e]) |v| mean += v;
        mean /= @as(f64, @floatFromInt(n_e));
        const variance = cbxStrictSquareSum(in[0..n_e], mean);
        const sd = @sqrt(variance / @as(f64, @floatFromInt(n_e)) + 1e-5);
        for (0..n_e) |i| {
            out[i] = @floatCast(@mulAdd(f64, (@as(f64, in[i]) - mean) / sd, self.ln_w[i], self.ln_b[i]));
        }
    }

    /// The `linear` lambda (mtmd.cpp:3129 @1579b0254). The products of two
    /// `float`s in `double` are exact, so whether clang fuses the sum
    /// cannot change a bit.
    fn linear(self: *const CbxPerceiver, w: []const f32, b: []const f32, in: []const f32, n_rows: usize) mod.clip.Error![]f32 {
        const n_e = self.n_e;
        const out = try self.a.alloc(f32, n_rows * n_e);
        for (0..n_rows) |r| {
            for (0..n_e) |o| {
                var acc: f64 = b[o];
                const wr = w[o * n_e ..][0..n_e];
                const ir = in[r * n_e ..][0..n_e];
                for (wr, ir) |wv, iv| acc += @as(f64, wv) * @as(f64, iv);
                out[r * n_e + o] = @floatCast(acc);
            }
        }
        return out;
    }

    /// The `attn_block` lambda (mtmd.cpp:3144 @1579b0254): a pre-norm
    /// multi-head attention of `x1` over `x2`, plus the residual.
    fn attnBlock(self: *const CbxPerceiver, x1: []const f32, n1: usize, x2: []const f32, n2: usize) mod.clip.Error![]f32 {
        const n_e = self.n_e;
        const d_head = self.d_head;
        const nx1 = try self.a.alloc(f32, n1 * n_e);
        const nx2 = try self.a.alloc(f32, n2 * n_e);
        for (0..n1) |r| self.layerNorm(x1[r * n_e ..][0..n_e], nx1[r * n_e ..][0..n_e]);
        for (0..n2) |r| self.layerNorm(x2[r * n_e ..][0..n_e], nx2[r * n_e ..][0..n_e]);
        const q = try self.linear(self.wq, self.bq, nx1, n1);
        const k = try self.linear(self.wk, self.bk, nx2, n2);
        const v = try self.linear(self.wv, self.bv, nx2, n2);

        const ctxt = try self.a.alloc(f32, n1 * n_e);
        @memset(ctxt, 0.0);
        const sc = try self.a.alloc(f64, n2);
        @memset(sc, 0.0);
        for (0..self.n_head) |hd| {
            const off = hd * d_head;
            for (0..n1) |t| {
                var mx: f64 = -1e30;
                for (0..n2) |s| {
                    var acc: f64 = 0.0;
                    for (0..d_head) |i| {
                        acc += @as(f64, q[t * n_e + off + i]) * @as(f64, k[s * n_e + off + i]);
                    }
                    sc[s] = acc / @sqrt(@as(f64, @floatFromInt(d_head)));
                    mx = if (mx < sc[s]) sc[s] else mx;
                }
                var sum: f64 = 0.0;
                for (sc) |*e| {
                    e.* = stdlib.libm.exp(e.* - mx);
                    sum += e.*;
                }
                for (0..d_head) |i| {
                    // strided over v: clang leaves it scalar and fused (it
                    // vectorizes only a unit stride, n_e == 1)
                    var acc: f64 = 0.0;
                    for (0..n2) |s| {
                        acc = @mulAdd(f64, sc[s], @as(f64, v[s * n_e + off + i]), acc);
                    }
                    ctxt[t * n_e + off + i] = @floatCast(acc / sum);
                }
            }
        }
        const out = try self.linear(self.wo, self.bo, ctxt, n1);
        for (out, x1[0..out.len]) |*o, x| o.* += x;
        return out;
    }
};

/// Ports `cbx_ref_cond` (mtmd.cpp:2970 @1579b0254): the talker
/// conditioning rows -- the speaker row, then on mtl the perceiver block
/// and the emotion row.
fn cbxRefCond(ctx: *Context, ve_mel: *const mod.impl.ImageF32, pse: []const f32, out_rows: *std.ArrayList(f32)) mod.clip.Error!i32 {
    const func = "cbx_ref_cond";
    const ctx_clip = ctx.ctx_a.?;
    var arena: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // voice encoder (embeds_from_wavs): 3-layer lstm per 160-frame partial, the normalized partial embeddings are averaged
    const mel = ve_mel.buf.items;
    const n_mel: usize = 40;
    const n_partial: c_int = 160;
    const n_h: usize = 256;
    const step: c_int = @intCast(stdlib.libm.lround((@as(f64, 16000.0) / 1.3) / @as(f64, n_partial))); // reference rate 1.3
    if (ve_mel.nx() < n_partial or mel.len < @as(usize, @intCast(ve_mel.nx())) * n_mel) {
        mod.impl.logErr("%s: voice encoder mel too short\n", .{func});
        return 1;
    }
    const n_wins: usize = @intCast(@divTrunc(ve_mel.nx() - n_partial, step) + 1);

    var w_ih: [3][]const f32 = undefined;
    var w_hh: [3][]const f32 = undefined;
    var b_ih: [3][]const f32 = undefined;
    var b_hh: [3][]const f32 = undefined;
    for (0..3) |l| {
        const n_in: usize = if (l == 0) n_mel else n_h;
        var nb: [64]u8 = undefined;
        w_ih[l] = (try cbxReadT(a, ctx_clip, std.fmt.bufPrint(&nb, "a.ve.lstm.weight_ih_l{d}", .{l}) catch unreachable, 4 * n_h * n_in)) orelse {
            mod.impl.logErr("%s: model has no voice encoder\n", .{func});
            return 1;
        };
        w_hh[l] = (try cbxReadT(a, ctx_clip, std.fmt.bufPrint(&nb, "a.ve.lstm.weight_hh_l{d}", .{l}) catch unreachable, 4 * n_h * n_h)) orelse {
            mod.impl.logErr("%s: model has no voice encoder\n", .{func});
            return 1;
        };
        b_ih[l] = (try cbxReadT(a, ctx_clip, std.fmt.bufPrint(&nb, "a.ve.lstm.bias_ih_l{d}", .{l}) catch unreachable, 4 * n_h)) orelse {
            mod.impl.logErr("%s: model has no voice encoder\n", .{func});
            return 1;
        };
        b_hh[l] = (try cbxReadT(a, ctx_clip, std.fmt.bufPrint(&nb, "a.ve.lstm.bias_hh_l{d}", .{l}) catch unreachable, 4 * n_h)) orelse {
            mod.impl.logErr("%s: model has no voice encoder\n", .{func});
            return 1;
        };
    }
    const w_proj = (try cbxReadT(a, ctx_clip, "a.ve.proj.weight", n_h * n_h)) orelse {
        mod.impl.logErr("%s: model has no voice encoder projection\n", .{func});
        return 1;
    };
    const b_proj = (try cbxReadT(a, ctx_clip, "a.ve.proj.bias", n_h)) orelse {
        mod.impl.logErr("%s: model has no voice encoder projection\n", .{func});
        return 1;
    };

    const ve = try a.alloc(f32, n_h);
    @memset(ve, 0.0);
    const h = try a.alloc(f32, 3 * n_h);
    const cs = try a.alloc(f32, 3 * n_h);
    const x = try a.alloc(f32, n_h);
    const g = try a.alloc(f32, 4 * n_h);
    @memset(x, 0.0);
    @memset(g, 0.0);
    const e = try a.alloc(f32, n_h);
    for (0..n_wins) |p| {
        @memset(h, 0.0);
        @memset(cs, 0.0);
        for (0..@intCast(n_partial)) |t| {
            var in: []const f32 = mel[(p * @as(usize, @intCast(step)) + t) * n_mel ..][0..n_mel];
            for (0..3) |l| {
                const hl = h[l * n_h ..][0..n_h];
                const cl = cs[l * n_h ..][0..n_h];
                const n_in = in.len;
                for (0..4 * n_h) |j| {
                    // a `float` sum, widened; the products of two `float`s
                    // in `double` are exact, fused or not
                    var acc: f64 = b_ih[l][j] + b_hh[l][j];
                    const wi = w_ih[l][j * n_in ..][0..n_in];
                    for (wi, in) |wv, iv| acc += @as(f64, wv) * @as(f64, iv);
                    const wh = w_hh[l][j * n_h ..][0..n_h];
                    for (wh, hl) |wv, hv| acc += @as(f64, wv) * @as(f64, hv);
                    g[j] = @floatCast(acc);
                }
                // torch gate order: input, forget, cell, output
                for (0..n_h) |i| {
                    const gi = 1.0 / (1.0 + stdlib.libm.expf(-g[i]));
                    const gf = 1.0 / (1.0 + stdlib.libm.expf(-g[i + n_h]));
                    const gc = stdlib.libm.tanhf(g[i + 2 * n_h]);
                    const go = 1.0 / (1.0 + stdlib.libm.expf(-g[i + 3 * n_h]));
                    cl[i] = @mulAdd(f32, gf, cl[i], gi * gc);
                    x[i] = go * stdlib.libm.tanhf(cl[i]);
                }
                @memcpy(hl, x);
                in = hl;
            }
        }
        // projected, relu'd, normalized partial embedding
        var norm: f64 = 0.0;
        const hl = h[2 * n_h ..][0..n_h];
        for (0..n_h) |o| {
            var acc: f64 = b_proj[o];
            const w = w_proj[o * n_h ..][0..n_h];
            for (w, hl) |wv, hv| acc += @as(f64, wv) * @as(f64, hv);
            e[o] = @floatCast(if (acc < 0.0) 0.0 else acc);
            norm += @as(f64, e[o]) * @as(f64, e[o]);
        }
        norm = @sqrt(norm);
        for (0..n_h) |o| {
            ve[o] += @as(f32, @floatCast(@as(f64, e[o]) / norm));
        }
    }
    {
        var norm: f64 = 0.0;
        for (ve) |v| norm += @as(f64, v) * @as(f64, v);
        norm = @sqrt(norm);
        for (ve) |*v| v.* = @floatCast(@as(f64, v.*) / norm);
    }

    // speaker projection row
    const n_e: usize = @intCast(try ctx.nEmbdOut());
    const w_spkr = try cbxReadT(a, ctx_clip, "a.cenc.spkr_enc.weight", n_e * n_h);
    const b_spkr = if (w_spkr != null) try cbxReadT(a, ctx_clip, "a.cenc.spkr_enc.bias", n_e) else null;
    if (w_spkr == null or b_spkr == null) {
        mod.impl.logErr("%s: model has no speaker conditioning projection\n", .{func});
        return 1;
    }
    var rows: std.ArrayList(f32) = .empty;
    defer rows.deinit(std.heap.c_allocator);
    try rows.resize(std.heap.c_allocator, n_e);
    for (0..n_e) |o| {
        var acc: f64 = b_spkr.?[o];
        const w = w_spkr.?[o * n_h ..][0..n_h];
        for (w, ve) |wv, vv| acc += @as(f64, wv) * @as(f64, vv);
        rows.items[o] = @floatCast(acc);
    }

    // the perceiver runs its shared attention block as cross then self attention
    if (try cbxReadT(a, ctx_clip, "a.cenc.perceiver.pre_attention_query", 0)) |query| {
        const n_head: usize = 4;
        const n_ee = n_e * n_e;
        if (pse.len == 0 or pse.len % n_e != 0 or query.len % n_e != 0 or n_e % n_head != 0) {
            mod.impl.logErr("%s: reference speech embeddings required for the perceiver\n", .{func});
            return 1;
        }
        const names_ = [_]struct { []const u8, usize }{
            .{ "a.cenc.perceiver.attn.norm.weight", n_e },
            .{ "a.cenc.perceiver.attn.norm.bias", n_e },
            .{ "a.cenc.perceiver.attn.to_q.weight", n_ee },
            .{ "a.cenc.perceiver.attn.to_q.bias", n_e },
            .{ "a.cenc.perceiver.attn.to_k.weight", n_ee },
            .{ "a.cenc.perceiver.attn.to_k.bias", n_e },
            .{ "a.cenc.perceiver.attn.to_v.weight", n_ee },
            .{ "a.cenc.perceiver.attn.to_v.bias", n_e },
            .{ "a.cenc.perceiver.attn.proj_out.weight", n_ee },
            .{ "a.cenc.perceiver.attn.proj_out.bias", n_e },
            .{ "a.cenc.emotion_adv_fc.weight", n_e },
        };
        var t: [names_.len][]const f32 = undefined;
        for (names_, 0..) |nm, i| {
            t[i] = (try cbxReadT(a, ctx_clip, nm[0], nm[1])) orelse {
                mod.impl.logErr("%s: model has an incomplete perceiver\n", .{func});
                return 1;
            };
        }
        const pc: CbxPerceiver = .{
            .a = a,
            .n_e = n_e,
            .n_head = n_head,
            .d_head = n_e / n_head,
            .ln_w = t[0],
            .ln_b = t[1],
            .wq = t[2],
            .bq = t[3],
            .wk = t[4],
            .bk = t[5],
            .wv = t[6],
            .bv = t[7],
            .wo = t[8],
            .bo = t[9],
        };
        const emo = t[10];

        const n_q = query.len / n_e;
        const pre = try pc.attnBlock(query, n_q, pse, pse.len / n_e);
        const p32 = try pc.attnBlock(pre, n_q, pre, n_q);

        try rows.appendSlice(std.heap.c_allocator, p32);
        const exaggeration: f32 = 0.5; // reference default
        for (0..n_e) |i| {
            try rows.append(std.heap.c_allocator, emo[i] * exaggeration);
        }
    }

    out_rows.deinit(std.heap.c_allocator);
    out_rows.* = rows;
    rows = .empty;
    return 0;
}

/// Ports `voxcpm2_ref_encode` (mtmd.cpp:3263 @1579b0254): the AudioVAE
/// encoder of the audio model gives the latent patches, LocEnc of the gen
/// model turns them into backbone rows.
fn voxcpm2RefEncode(ctx: *Context, audio_tokens: *const AudioTokens, out_embd: *std.ArrayList(f32)) mod.clip.Error!i32 {
    const g = mod.models.voxcpm2_gen;
    const func = "voxcpm2_ref_encode";
    const gen = ctx.ctx_gen_a orelse {
        mod.impl.logErr("%s: reference encoding needs the audio generation context\n", .{func});
        return 1;
    };
    var latents: std.ArrayList(f32) = .empty;
    defer latents.deinit(std.heap.c_allocator);
    try resizeZero(f32, &latents, @as(usize, audio_tokens.n_tokens) * g.n_latent * g.n_patch);
    if (!try audioBatchEncode(ctx, &audio_tokens.batch_f32, audio_tokens.source, audio_tokens.source_idx, &latents)) {
        return 1;
    }

    // the batch entry is unused, present to satisfy the encode interface
    var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
    defer batch.deinit();
    {
        var dummy: mod.impl.ImageF32 = .{};
        errdefer dummy.deinit();
        try dummy.setSize(.{ .width = 1, .height = 1 }, false, true);
        try dummy.cpyBuf(&[_]f32{0.0});
        try batch.entries.append(std.heap.c_allocator, dummy);
    }

    var params: mod.clip.EncodeParams = .{};
    params.imgs = &batch;
    params.n_threads = ctx.n_threads;
    params.gen_process = .latent_in;
    params.feats = &latents;
    params.out_feats = out_embd;
    if (!try mod.clip.encode(gen, &params)) {
        mod.impl.logErr("%s: encode failed (LocEnc)\n", .{func});
        return 1;
    }
    return 0;
}

/// Ports `cbx_ref_encode` (mtmd.cpp:3209 @1579b0254): the talker
/// conditioning rows go to `out_embd`, the flow decoder reference to
/// `ctx.gen_ref`.
fn cbxRefEncode(ctx: *Context, audio_tokens: *const AudioTokens, out_embd: *std.ArrayList(f32)) mod.clip.Error!i32 {
    const func = "cbx_ref_encode";
    if (ctx.ctx_gen_a == null) {
        mod.impl.logErr("%s: reference encoding needs the audio generation context\n", .{func});
        return 1;
    }
    const entries = audio_tokens.batch_f32.entries.items;
    mod.impl.ggmlAssert(entries.len == 5, "mtmd.cpp", 3215, "entries.size() == 5");

    var xvec: std.ArrayList(f32) = .empty;
    defer xvec.deinit(std.heap.c_allocator);
    if (!try cbxRefXvec(ctx, &entries[0], &xvec)) {
        return 1;
    }

    var flow_codes: std.ArrayList(i32) = .empty;
    defer flow_codes.deinit(std.heap.c_allocator);
    var t3_codes: std.ArrayList(i32) = .empty;
    defer t3_codes.deinit(std.heap.c_allocator);
    var t3_rows: std.ArrayList(f32) = .empty;
    defer t3_rows.deinit(std.heap.c_allocator);
    if (try cbxRefTokenize(ctx, &entries[1], &flow_codes, null) != 0 or
        try cbxRefTokenize(ctx, &entries[2], &t3_codes, &t3_rows) != 0)
    {
        return 1;
    }

    const nx3: usize = @intCast(entries[3].nx());
    const n_feat = nx3 * 80;
    if (nx3 != 2 * flow_codes.items.len) {
        mod.impl.logErr("%s: reference mel length %d does not match %zu codes\n", .{ func, entries[3].nx(), flow_codes.items.len });
        return 1;
    }

    // [spkr, perceiver block] on mtl, [spkr, reference speech rows] on turbo
    const mtl = cbxIsMtl(ctx.ctx_a.?.model);
    var pse: std.ArrayList(f32) = .empty;
    defer pse.deinit(std.heap.c_allocator);
    if (mtl) {
        // `pse = std::move(t3_rows)`: t3_rows is left empty
        pse = t3_rows;
        t3_rows = .empty;
    }
    var rows: std.ArrayList(f32) = .empty;
    defer rows.deinit(std.heap.c_allocator);
    if (try cbxRefCond(ctx, &entries[4], pse.items, &rows) != 0) {
        return 1;
    }
    if (!mtl) {
        try rows.appendSlice(std.heap.c_allocator, t3_rows.items);
    }
    if (rows.items.len != @as(usize, audio_tokens.n_tokens) * @as(usize, @intCast(try ctx.nEmbdOut()))) {
        mod.impl.logErr("%s: unexpected number of conditioning rows\n", .{func});
        return 1;
    }

    ctx.gen_ref.tokens.deinit(std.heap.c_allocator);
    ctx.gen_ref.tokens = flow_codes;
    flow_codes = .empty;
    ctx.gen_ref.feat.clearRetainingCapacity();
    try ctx.gen_ref.feat.appendSlice(std.heap.c_allocator, entries[3].buf.items[0..n_feat]);
    ctx.gen_ref.spk.deinit(std.heap.c_allocator);
    ctx.gen_ref.spk = xvec;
    xvec = .empty;

    out_embd.deinit(std.heap.c_allocator);
    out_embd.* = rows;
    rows = .empty;
    return 0;
}

/// Ports `mtmd_gen_audio_g2p` (mtmd.cpp:3295 @1579b0254): the pronunciation
/// of a word by the mmproj's letter-to-sound model (tiny-voca: CMUdict
/// phonemes separated by spaces), for the "tts" chat template's `tts_g2p()`.
/// Runs no graph; any thread may call it.
///
/// Parameters: `word` NUL terminated; `buf` receives the NUL-terminated
/// phonemes, `buf_size` bytes.
/// Return: the length written, 0 without a model or a pronunciation, -1 if
/// `buf` is too small.
pub fn mtmd_gen_audio_g2p(ctx: ?*const Context, word: ?[*:0]const u8, buf: ?[*]u8, buf_size: usize) callconv(.c) i32 {
    const c = ctx orelse return 0;
    const sctx = c.ctx_gen_a orelse return 0;
    if (word == null or buf == null or buf_size == 0) return 0;
    var out: []u8 = &.{};
    defer std.heap.c_allocator.free(out);
    if (sctx.model.proj_type == .tiny_voca) {
        out = mod.models.tiny_voca.g2p(&sctx.model.tiny_voca, std.mem.span(word.?)) catch oom();
    }
    if (out.len + 1 > buf_size) return -1;
    @memcpy(buf.?[0..out.len], out);
    buf.?[out.len] = 0;
    return @intCast(out.len);
}

/// Ports `mtmd_gen_audio_voice_name` (mtmd.cpp:3310 @1579b0254): the name of
/// the idx-th predefined voice, null when idx is out of range.
pub fn mtmd_gen_audio_voice_name(ctx: *const Context, idx: i32) callconv(.c) ?[*:0]const u8 {
    const g = ctx.ctx_gen_a orelse return null;
    if (idx < 0) return null;
    const model = g.model;
    const voices = &model.gen_voices;
    if (idx >= @as(i32, @intCast(voices.count()))) return null;
    // the default voice goes first, the others keep their order
    var def: ?usize = null;
    for (voices.entries.items, 0..) |e, k| {
        if (std.mem.eql(u8, e.name, model.hparams.gen_default_voice)) {
            def = k;
            break;
        }
    }
    if (def != null and idx == 0) return voices.entries.items[def.?].name.ptr;
    var i: i32 = if (def != null) 1 else 0;
    for (voices.entries.items, 0..) |e, k| {
        if (k != def) {
            if (i == idx) return e.name.ptr;
            i += 1;
        }
    }
    return null;
}

/// Ports `mtmd_gen_audio_get_voice` (mtmd.cpp:3333 @1579b0254): the
/// predefined voice with this name as a voice bitmap, to pass as speaker
/// reference; null if there is no such voice, the caller must free it.
pub fn mtmd_gen_audio_get_voice(ctx: *const Context, name: ?[*:0]const u8) callconv(.c) ?*Bitmap {
    const g = ctx.ctx_gen_a orelse return null;
    const n = std.mem.span(name orelse return null);
    // the name is matched case-insensitively, as the lfm3a "tts" chat template lowers it
    for (g.model.gen_voices.entries.items) |*e| {
        if (e.name.len != n.len) continue;
        var eq = true;
        for (e.name, n) |a, b| {
            if (std.ascii.toLower(a) != std.ascii.toLower(b)) {
                eq = false;
                break;
            }
        }
        if (!eq) continue;
        return Bitmap.initVoice(e.name, &e.voice, @intCast(mod.clip.nMmprojEmbd(g.model))) catch oom();
    }
    return null;
}

/// Ports `mtmd_gen_inp_default` (mtmd.cpp:3349 @1579b0254).
pub fn mtmd_gen_inp_default(ctx: *const Context) callconv(.c) GenInp {
    var inp = std.mem.zeroes(GenInp);
    inp.type = .gen_code;
    inp.speed = 1.0;
    const g = ctx.ctx_gen_a orelse return inp;

    switch (g.model.proj_type) {
        .qwen3tts_gen => {
            // https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/blob/main/generation_config.json
            inp.top_k = 50;
            inp.top_p = 1.0;
            inp.temp = 0.9; // TODO: handle this on graph
        },
        .pockettts_gen => {
            // https://github.com/kyutai-labs/pocket-tts/blob/main/pocket_tts/default_parameters.py
            inp.top_k = 50;
            inp.top_p = 1.0;
            inp.temp = 0.3;
        },
        .soprano, .kokoro, .tiny_voca => inp.type = .gen_wav,
        .moshi_gen => {
            // lm_gen_config of the checkpoint (audio codes), the text token is sampled by the caller
            inp.top_k = 250;
            inp.top_p = 1.0;
            inp.temp = 0.8;
        },
        .voxcpm2_gen => {
            // UnifiedCFM.forward(): unit gaussian noise, see VoxCPM2Model._inference() for the steps and the guidance
            inp.temp = 1.0;
            inp.n_steps = mod.models.voxcpm2_gen.n_steps_default;
            inp.cfg_scale = mod.models.voxcpm2_gen.cfg_default;
        },
        .minimax_music3_gen => {
            // top-k 50 is fixed in the graph, like the reference
            inp.top_k = 50;
            inp.top_p = 1.0;
            inp.temp = 1.0;
        },
        .drama3_gen => {
            // codebook heads, same as the reference (sglang-omni fishaudio_drama3)
            inp.top_k = 30;
            inp.top_p = 0.9;
            inp.temp = 1.0;
        },
        .zonos3_gen => {
            // sampled in the helper, defaults of registries/generation.json
            inp.top_k = 80;
            inp.top_p = 0.69;
            inp.temp = 0.75;
            inp.penalty_repeat = 2.4;
            inp.penalty_last_n = 96;
        },
        .lfm3a_gen => {
            // MaskGIT sampling runs in the helper, with the settings of the checkpoint
            const hparams = &g.model.hparams;
            inp.top_k = hparams.gen_top_k;
            inp.top_p = 1.0;
            inp.temp = hparams.gen_temp;
            inp.penalty_repeat = hparams.gen_penalty_repeat;
            inp.penalty_last_n = hparams.gen_penalty_last_n;
        },
        else => {},
    }
    return inp;
}

/// `vector = std::move(other)`: `dst` takes `src`'s buffer.
fn moveList(comptime T: type, dst: *std.ArrayList(T), src: *std.ArrayList(T)) void {
    dst.deinit(std.heap.c_allocator);
    dst.* = src.*;
    src.* = .empty;
}

/// Ports `mtmd_gen_state` (mtmd.cpp:3423 @1579b0254).
pub const GenState = struct {
    sctx: ?*mod.clip.Ctx = null,
    gen_state: ?*mod.clip.GenState = null,

    out_codes: std.ArrayList(i32) = .empty, // this frame's 16 sampled codes (GEN_CODE)
    out_feats: std.ArrayList(f32) = .empty, // this frame's continuous features, if any (GEN_CODE)
    out_embd: std.ArrayList(f32) = .empty, // next-step hidden state fed back to backbone (GEN_CODE)
    out_audio: std.ArrayList(f32) = .empty, // decoded PCM samples for the current frame (GEN_WAV)

    // voice reference for GEN_WAV, from a speaker clip or a predefined voice (chatterbox)
    // qwen3tts: the reference codes, decoded with the first GEN_WAV call so the speech continues from them
    ref: mod.impl.GenRef = .{},
    ref_decoded: bool = false,

    // lfm3a: the codec graph yields STFT frames, the ISTFT runs on the host
    istft: ?mod.audio.StreamingIstft = null,

    // zonos3: the iSTFT head runs on the host
    zonos3_synth: ?*mod.audio.Zonos3Synth = null,

    // voxcpm2: residual LM context of the sequence (its KV keeps the previous rows), and the patch of the last frame
    voxcpm2_res: ?*llama.impl.llama_c.struct_llama_context = null,
    voxcpm2_n_past: llama.impl.llama_c.llama_pos = 0,
    voxcpm2_cond: std.ArrayList(f32) = .empty,
    // minimax_music3: tail of the previous window, the next one starts from it, see mtmd_gen_wav_music3()
    flow_prev_latent: std.ArrayList(f32) = .empty,
    flow_prev_cond: std.ArrayList(f32) = .empty,

    fn destroy(self: *GenState) void {
        self.flow_prev_cond.deinit(std.heap.c_allocator);
        self.flow_prev_latent.deinit(std.heap.c_allocator);
        self.voxcpm2_cond.deinit(std.heap.c_allocator);
        llama.api.context.llama_free(self.voxcpm2_res);
        if (self.zonos3_synth) |z| z.destroy();
        if (self.istft) |*i| i.deinit();
        self.ref.deinit();
        self.out_audio.deinit(std.heap.c_allocator);
        self.out_embd.deinit(std.heap.c_allocator);
        self.out_feats.deinit(std.heap.c_allocator);
        self.out_codes.deinit(std.heap.c_allocator);
        if (self.gen_state) |gs| gs.destroy();
        std.heap.c_allocator.destroy(self);
    }
};

/// Ports `mtmd_gen_state_params_default` (mtmd.cpp:3456 @1579b0254).
pub fn mtmd_gen_state_params_default() callconv(.c) GenStateParams {
    return .{ .seed = std.math.maxInt(u32) };
}

/// `mtmd_gen_state_init`'s body, with the C++'s exceptions as errors.
fn genStateInitImpl(ctx: *Context, params: GenStateParams) mod.clip.Error!?*GenState {
    const g = ctx.ctx_gen_a orelse {
        mod.impl.logErr("%s: model does not support audio generation\n", .{"mtmd_gen_state_init"});
        return null;
    };
    const st = try std.heap.c_allocator.create(GenState);
    st.* = .{};
    errdefer st.destroy();
    st.sctx = g;
    st.gen_state = try mod.clip.genStateInit(g, params.seed);
    if (st.gen_state == null) {
        st.destroy();
        return null;
    }
    if (g.model.proj_type == .lfm3a_gen) {
        const hparams = &g.model.hparams;
        st.istft = try mod.audio.StreamingIstft.init(hparams.audio_n_fft, hparams.audio_hop_len);
    }
    if (g.model.proj_type == .voxcpm2_gen) {
        const vg = mod.models.voxcpm2_gen;
        var cparams = llama.api.context.llama_context_default_params();
        cparams.n_ctx = vg.n_ctx_res;
        cparams.n_seq_max = 1;
        cparams.n_threads = ctx.n_threads;
        cparams.n_threads_batch = ctx.n_threads;
        cparams.embeddings = true;
        cparams.pooling_type = llama.impl.llama_c.LLAMA_POOLING_TYPE_NONE;
        cparams.flash_attn_type = ctx.voxcpm2_flash_attn;
        cparams.no_perf = true;
        if (ctx.voxcpm2_res != null) {
            st.voxcpm2_res = llama.api.context.llama_init_from_model(ctx.voxcpm2_res, cparams);
        }
        if (st.voxcpm2_res == null) {
            mod.impl.logErr("%s: cannot create the residual LM context\n", .{"mtmd_gen_state_init"});
            st.destroy();
            return null;
        }
        try st.voxcpm2_cond.appendNTimes(std.heap.c_allocator, 0.0, vg.n_latent * vg.n_patch);
    }
    return st;
}

/// Ports `mtmd_gen_state_init` (mtmd.cpp:3462 @1579b0254).
pub fn mtmd_gen_state_init(ctx: *Context, params: GenStateParams) callconv(.c) ?*GenState {
    return genStateInitImpl(ctx, params) catch mod.impl.abortUncaught("std::bad_alloc", "std::bad_alloc");
}

/// Ports `mtmd_gen_state_free` (mtmd.cpp:3500 @1579b0254).
pub fn mtmd_gen_state_free(state: ?*GenState) callconv(.c) void {
    if (state) |st| st.destroy();
}

/// Ports `gen_encode_rows` (mtmd.cpp:3637 @1579b0254): rows of `in` through
/// the gen subcontext's `proc` stage; the batch entry is an unused
/// placeholder. GEN_WAV writes PCM and updates the state, the other stages
/// write feature rows.
///
/// Parameters: `out` receives the output rows, owned by the caller.
/// Return: false when the encode fails.
pub fn genEncodeRows(ctx: *Context, state: *GenState, proc: mod.impl.GenProcessType, in: *const std.ArrayList(f32), out: *std.ArrayList(f32)) mod.clip.Error!bool {
    var dummy: mod.impl.ImageF32 = .{};
    try dummy.setSize(.{ .width = 1, .height = 1 }, false, true);
    try dummy.cpyBuf(&[_]f32{0.0});
    var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
    defer batch.deinit();
    try batch.entries.append(std.heap.c_allocator, dummy);

    var params: mod.clip.EncodeParams = .{};
    params.imgs = &batch;
    params.n_threads = ctx.n_threads;
    params.gen_process = proc;
    params.feats = in;
    if (proc == .gen_wav) {
        params.out_audio = out;
        params.gen_state = state.gen_state;
    } else {
        params.out_feats = out;
    }
    return mod.clip.encode(ctx.ctx_gen_a.?, &params);
}

/// Ports `mtmd_gen_state_reset` (mtmd.cpp:3504 @1579b0254): clears the decoder state
/// (cold start) and keeps the RNG stream.
pub fn mtmd_gen_state_reset(state: *GenState) callconv(.c) void {
    state.gen_state.?.reset();
    state.ref_decoded = false;
    if (state.istft) |*i| {
        const hparams = &state.sctx.?.model.hparams;
        i.deinit();
        i.* = mod.audio.StreamingIstft.init(hparams.audio_n_fft, hparams.audio_hop_len) catch mod.impl.abortUncaught("std::bad_alloc", "std::bad_alloc");
    }
    if (state.zonos3_synth) |z| z.destroy();
    state.zonos3_synth = null;
    if (state.voxcpm2_res) |res| {
        llama.api.context.llama_memory_clear(llama.api.context.llama_get_memory(res), true);
        state.voxcpm2_n_past = 0;
        @memset(state.voxcpm2_cond.items, 0.0);
    }
    state.flow_prev_latent.clearRetainingCapacity();
    state.flow_prev_cond.clearRetainingCapacity();
}

/// Ports `mtmd_gen_state_set_ref` (mtmd.cpp:4272 @1579b0254): copies the
/// gen-side reference data of the last `mtmd_encode_chunk()` call into the
/// state (speaker clip or predefined voice); non-zero if the last encode
/// produced no such data.
pub fn mtmd_gen_state_set_ref(ctx: *Context, state: ?*GenState) callconv(.c) i32 {
    const st = state orelse {
        mod.impl.logErr("%s: invalid gen state\n", .{"mtmd_gen_state_set_ref"});
        return 1;
    };
    if (st.sctx != ctx.ctx_gen_a) {
        mod.impl.logErr("%s: invalid gen state\n", .{"mtmd_gen_state_set_ref"});
        return 1;
    }
    if (ctx.gen_ref.tokens.items.len == 0) {
        mod.impl.logErr("%s: the last encode produced no reference data\n", .{"mtmd_gen_state_set_ref"});
        return 1;
    }
    st.ref.assign(&ctx.gen_ref) catch oom();
    st.ref_decoded = false;
    return 0;
}

/// Ports `mtmd_gen_state_get_ref_codes` (mtmd.cpp:4286 @1579b0254): the
/// codes of the reference held by the state (frame-major, e.g. drama3: 10
/// per frame), null if it has none; valid until the next
/// `mtmd_gen_state_set_ref` / `mtmd_gen_state_free` on this state.
pub fn mtmd_gen_state_get_ref_codes(state: ?*const GenState, n_codes: ?*usize) callconv(.c) ?[*]const i32 {
    if (n_codes) |n| n.* = if (state) |st| st.ref.tokens.items.len else 0;
    const st = state orelse return null;
    return if (st.ref.tokens.items.len != 0) st.ref.tokens.items.ptr else null;
}

/// Ports `mtmd_gen_wav_zonos3` (mtmd.cpp:3522 @1579b0254): zonos3 GEN_WAV,
/// the codec spectra through the host iSTFT head; `n_codes == 0` flushes
/// and resets the state.
fn genWavZonos3(ctx: *Context, state: *GenState, inp: *const GenInp, out: *GenOut) mod.clip.Error!i32 {
    const sctx = ctx.ctx_gen_a.?;
    const z = &sctx.model.zonos3;
    const g = mod.models.zonos3_gen;

    if (state.zonos3_synth == null) {
        state.zonos3_synth = try mod.audio.Zonos3Synth.create(z.mixer.items, z.resample.items, g.n_fft[0], g.n_fft[1], g.hop, g.rs_orig, g.rs_new);
    }
    const audio = &state.out_audio;
    audio.clearRetainingCapacity();

    if (inp.codes == null or inp.n_codes == 0) {
        try state.zonos3_synth.?.flush(audio);
        mtmd_gen_state_reset(state);
    } else {
        if (inp.n_codes % @as(usize, @intCast(g.n_codebooks)) != 0) {
            mod.impl.logErr("%s: expected whole frames of %d codes\n", .{ "mtmd_gen_wav_zonos3", g.n_codebooks });
            return 1;
        }
        var in_codes: std.ArrayList(i32) = .empty;
        defer in_codes.deinit(std.heap.c_allocator);
        try in_codes.appendSlice(std.heap.c_allocator, inp.codes.?[0..inp.n_codes]);
        var spec: std.ArrayList(f32) = .empty;
        defer spec.deinit(std.heap.c_allocator);

        // no hidden-state input, the batch entry is an unused placeholder
        var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
        defer batch.deinit();
        {
            var dummy: mod.impl.ImageF32 = .{};
            errdefer dummy.deinit();
            try dummy.setSize(.{ .width = 1, .height = 1 }, false, true);
            try dummy.cpyBuf(&.{0.0});
            try batch.entries.append(std.heap.c_allocator, dummy);
        }

        var params: mod.clip.EncodeParams = .{
            .imgs = &batch,
            .n_threads = ctx.n_threads,
            .gen_process = .gen_wav,
            .codes = &in_codes,
            .out_feats = &spec,
            .gen_state = state.gen_state,
        };
        if (!try mod.clip.encode(sctx, &params)) {
            mod.impl.logErr("%s: encode failed (codec)\n", .{"mtmd_gen_wav_zonos3"});
            return 1;
        }
        const n_rows: usize = @intCast((g.n_fft[0] + 2) + (g.n_fft[1] + 2));
        mod.impl.ggmlAssert(spec.items.len % n_rows == 0, "mtmd.cpp", 3565, "spec.size() % (size_t) n_rows == 0");
        try state.zonos3_synth.?.push(spec.items.ptr, @intCast(spec.items.len / n_rows), audio);
    }

    out.audio = dataPtr(f32, audio);
    out.n_samples = audio.items.len;
    return 0;
}

/// Ports `mtmd_gen_wav_lfm3a` (mtmd.cpp:3575 @1579b0254): lfm3a GEN_WAV, the ISTFT of the
/// codec output; `n_codes == 0` flushes and resets the state.
fn genWavLfm3a(ctx: *Context, state: *GenState, inp: *const GenInp, out: *GenOut) mod.clip.Error!i32 {
    const ctx_clip = ctx.ctx_gen_a.?;
    const hparams = &ctx_clip.model.hparams;

    const n_bins: usize = @intCast(@divTrunc(hparams.audio_n_fft, 2) + 1);
    const n_trim: usize = @intCast(@divTrunc(hparams.audio_n_fft - hparams.audio_hop_len, 2));

    const pcm_out = &state.out_audio;
    pcm_out.clearRetainingCapacity();

    if (inp.codes == null or inp.n_codes == 0) {
        // the tail beyond the last frame is padding, like the centered ISTFT of the reference
        var tail = try state.istft.?.flush();
        moveList(f32, pcm_out, &tail);
        pcm_out.shrinkRetainingCapacity(pcm_out.items.len - @min(pcm_out.items.len, n_trim));
        mtmd_gen_state_reset(state);
    } else {
        var in_codes: std.ArrayList(i32) = .empty;
        defer in_codes.deinit(std.heap.c_allocator);
        try in_codes.appendSlice(std.heap.c_allocator, inp.codes.?[0..inp.n_codes]);
        var feats: std.ArrayList(f32) = .empty;
        defer feats.deinit(std.heap.c_allocator);

        // no hidden-state input, the batch entry is an unused placeholder
        var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
        defer batch.deinit();
        {
            var dummy: mod.impl.ImageF32 = .{};
            errdefer dummy.deinit();
            try dummy.setSize(.{ .width = 1, .height = 1 }, false, true);
            try dummy.cpyBuf(&.{0.0});
            try batch.entries.append(std.heap.c_allocator, dummy);
        }

        var params: mod.clip.EncodeParams = .{
            .imgs = &batch,
            .n_threads = ctx.n_threads,
            .gen_process = .gen_wav,
            .codes = &in_codes,
            .out_feats = &feats,
            .gen_state = state.gen_state,
        };
        if (!try mod.clip.encode(ctx_clip, &params)) {
            mod.impl.logErr("%s: encode failed (codec)\n", .{"mtmd_gen_wav_lfm3a"});
            return 1;
        }

        // [2 * n_bins, n_stft_frames]: log magnitude, then phase
        mod.impl.ggmlAssert(feats.items.len % (2 * n_bins) == 0, "mtmd.cpp", 3616, "feats.size() % (2 * (size_t) n_bins) == 0");
        const n_frames = feats.items.len / (2 * n_bins);
        const spec = try std.heap.c_allocator.alloc(f32, 2 * n_bins);
        defer std.heap.c_allocator.free(spec);
        for (0..n_frames) |f| {
            const fr = feats.items[f * 2 * n_bins ..];
            for (0..n_bins) |j| {
                const mag = stdlib.libm.expf(fr[j]);
                // clang vectorizes this loop by two, and only there folds the
                // sin/cos pair into __sincosf_stret: the odd last bin is two
                // calls, as `mtmd.o`'s disassembly reads
                const phase = fr[n_bins + j];
                const sc: stdlib.libm.SinCos = if (j < n_bins & ~@as(usize, 1)) stdlib.libm.sinCos(phase) else .{ .sin = stdlib.libm.sinf(phase), .cos = stdlib.libm.cosf(phase) };
                spec[2 * j + 0] = mag * sc.cos;
                spec[2 * j + 1] = mag * sc.sin;
            }
            var pcm = try state.istft.?.processFrame(spec.ptr);
            defer pcm.deinit(std.heap.c_allocator);
            try pcm_out.appendSlice(std.heap.c_allocator, pcm.items);
        }
    }

    out.audio = dataPtr(f32, pcm_out);
    out.n_samples = pcm_out.items.len;
    return 0;
}

/// One `mtmd_image_f32_batch` of `n` hidden rows of `n_text` floats: the
/// `mtmd_gen_code_voxcpm2`'s `make_batch` lambda (mtmd.cpp:4026 @1579b0254).
fn voxcpm2MakeBatch(rows: [*]const f32, n_text: usize, n: usize) mod.clip.Error!mod.impl.ImageF32Batch {
    var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
    errdefer batch.deinit();
    var img: mod.impl.ImageF32 = .{};
    errdefer img.deinit();
    try img.setSize(.{ .width = @intCast(n_text), .height = @intCast(n) }, false, true);
    try img.cpyBuf(rows[0 .. n_text * n]);
    try batch.entries.append(std.heap.c_allocator, img);
    return batch;
}

/// Ports `mtmd_gen_code_voxcpm2` (mtmd.cpp:4005 @1579b0254): the backbone
/// rows go through the residual LM, then `code0 >= 0` makes the next frame;
/// see VoxCPM2Model._inference(): the prompt rows are read in batches, then
/// each frame is one call.
fn genCodeVoxcpm2(ctx: *Context, state: *GenState, inp: *const GenInp, out: *GenOut) mod.clip.Error!i32 {
    const g = mod.models.voxcpm2_gen;
    const func = "mtmd_gen_code_voxcpm2";
    const sctx = ctx.ctx_gen_a.?;
    const n_text: usize = @intCast(mod.clip.nMmprojEmbd(sctx.model));
    const prompt = inp.code0 < 0;
    const n_rows: c_int = if (prompt and inp.n_codes > 1) @intCast(inp.n_codes) else 1;
    const nr: usize = @intCast(n_rows);

    if (inp.embd == null or (inp.feats != null and inp.n_feats != n_text * nr)) {
        mod.impl.logErr("%s: voxcpm2 needs the hidden states, and the input rows for audio rows\n", .{func});
        return 1;
    }
    const n_steps: c_int = if (inp.n_steps > 0) inp.n_steps else g.n_steps_default;
    if (!prompt and (n_steps < 2 or n_steps > g.n_steps_max)) {
        mod.impl.logErr("%s: flow steps must be in [2, %d]\n", .{ func, @as(c_int, g.n_steps_max) });
        return 1;
    }
    if (state.voxcpm2_n_past + n_rows > g.n_ctx_res) {
        mod.impl.logErr("%s: the residual LM holds at most %d rows\n", .{ func, @as(c_int, g.n_ctx_res) });
        return 1;
    }

    // FSQ (audio rows), residual LM inputs, and the stop score of a single row
    var batch = try voxcpm2MakeBatch(inp.embd.?, n_text, nr);
    defer batch.deinit();
    var x_rows: std.ArrayList(f32) = .empty;
    defer x_rows.deinit(std.heap.c_allocator);
    if (inp.feats) |f| try x_rows.appendSlice(std.heap.c_allocator, f[0 .. n_text * nr]);
    var res_out: std.ArrayList(f32) = .empty; // residual LM input rows, then the (FSQ'd) hidden states
    defer res_out.deinit(std.heap.c_allocator);
    var is_eos = false;
    {
        var params: mod.clip.EncodeParams = .{};
        params.imgs = &batch;
        params.n_threads = ctx.n_threads;
        params.gen_process = .res_inp;
        params.feats = if (inp.feats != null) &x_rows else null;
        params.out_feats = &res_out;
        params.out_is_eos = &is_eos;
        if (!try mod.clip.encode(sctx, &params)) {
            mod.impl.logErr("%s: encode failed (res_inp)\n", .{func});
            return 1;
        }
    }

    // residual LM, causal over all the rows of the sequence
    const lctx = state.voxcpm2_res;
    {
        const lbatch = llama.api.batch.llama_batch_ext_init(lctx);
        defer llama.api.batch.llama_batch_ext_free(lbatch);
        var i: c_int = 0;
        while (i < n_rows) : (i += 1) {
            const row: llama.impl.llama_c.struct_llama_embd = .{ .data = res_out.items.ptr + @as(usize, @intCast(i)) * n_text, .n_rows = 1, .n_embd = n_text };
            const idx = llama.api.batch.llama_batch_ext_add_embd(lbatch, 0, row);
            if (idx < 0) {
                mod.impl.logErr("%s: failed to add a row to the batch (error %d)\n", .{ func, idx });
                return 1;
            }
            const p: llama.impl.llama_c.llama_pos = state.voxcpm2_n_past + i;
            _ = llama.api.batch.llama_batch_ext_set_pos(lbatch, idx, &p);
            _ = llama.api.batch.llama_batch_ext_set_output_embd(lbatch, idx, true); // required with embeddings on, only the last is read
        }
        if (llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, lbatch) != 0) {
            mod.impl.logErr("%s: residual LM decode failed\n", .{func});
            return 1;
        }
        state.voxcpm2_n_past += n_rows;
    }

    state.out_embd.clearRetainingCapacity();
    state.out_feats.clearRetainingCapacity();
    if (prompt) {
        return 0;
    }

    // flow matching from [FSQ'd hidden state, residual LM output], then LocEnc of the new patch
    const r = llama.api.context.llama_get_embeddings_ith(lctx, -1).?;
    var rows: std.ArrayList(f32) = .empty;
    defer rows.deinit(std.heap.c_allocator);
    try rows.appendSlice(std.heap.c_allocator, res_out.items[n_text..]);
    try rows.appendSlice(std.heap.c_allocator, r[0..n_text]);
    batch.deinit();
    batch = try voxcpm2MakeBatch(rows.items.ptr, n_text, 2);
    var next_embd: std.ArrayList(f32) = .empty;
    errdefer next_embd.deinit(std.heap.c_allocator);
    try resizeZero(f32, &next_embd, n_text);
    var patch: std.ArrayList(f32) = .empty;
    errdefer patch.deinit(std.heap.c_allocator);
    {
        var params: mod.clip.EncodeParams = .{};
        params.imgs = &batch;
        params.n_threads = ctx.n_threads;
        params.gen_process = .gen_code;
        params.feats = &state.voxcpm2_cond;
        params.temp = inp.temp;
        params.n_steps = n_steps;
        params.cfg_scale = if (inp.cfg_scale > 0.0) inp.cfg_scale else g.cfg_default;
        params.out_embd = &next_embd;
        params.out_feats = &patch;
        params.gen_state = state.gen_state;
        if (!try mod.clip.encode(sctx, &params)) {
            mod.impl.logErr("%s: encode failed (flow)\n", .{func});
            // drop the row of this frame, so the state stays as before the call
            state.voxcpm2_n_past -= n_rows;
            _ = llama.api.context.llama_memory_seq_rm(llama.api.context.llama_get_memory(lctx), 0, state.voxcpm2_n_past, -1);
            next_embd.deinit(std.heap.c_allocator);
            patch.deinit(std.heap.c_allocator);
            return 1;
        }
    }
    state.voxcpm2_cond.clearRetainingCapacity();
    try state.voxcpm2_cond.appendSlice(std.heap.c_allocator, patch.items);
    state.out_embd.deinit(std.heap.c_allocator);
    state.out_embd = next_embd;
    state.out_feats.deinit(std.heap.c_allocator);
    state.out_feats = patch;

    out.embd = state.out_embd.items.ptr;
    out.feats = state.out_feats.items.ptr;
    out.n_feats = state.out_feats.items.len;
    out.is_eos = is_eos;
    return 0;
}

/// Ports `yue2_nar_context` (mtmd.cpp:3661 @1579b0254): the NAR context,
/// the backbone keys/values, then the NAR rows of each pass. The state only
/// loads into the same KV layout, so both flash attention settings are
/// tried.
///
/// Parameters: `inp` holds the backbone state; `n_rows` NAR rows per pass.
/// Return: the context, owned by the caller (`llama_free`), or null.
fn yue2NarContext(ctx: *Context, inp: *const GenInp, n_rows: i32) ?*llama.impl.llama_c.struct_llama_context {
    const func = "yue2_nar_context";
    var cparams = llama.api.context.llama_context_default_params();
    cparams.n_ctx = @bitCast(inp.backbone_n_past + n_rows);
    cparams.n_batch = @bitCast(n_rows);
    cparams.n_ubatch = @bitCast(n_rows); // non-causal, the rows of a pass must be in one ubatch
    cparams.n_seq_max = 1;
    cparams.n_threads = ctx.n_threads;
    cparams.n_threads_batch = ctx.n_threads;
    cparams.embeddings = true;
    cparams.pooling_type = llama.impl.llama_c.LLAMA_POOLING_TYPE_NONE;
    cparams.attention_type = llama.impl.llama_c.LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    cparams.no_perf = true;

    var fa_buf: [2]llama.impl.llama_c.enum_llama_flash_attn_type = .{ ctx.yue2_flash_attn, 0 };
    var fa_types: []const llama.impl.llama_c.enum_llama_flash_attn_type = fa_buf[0..1];
    if (ctx.yue2_flash_attn == llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_AUTO) {
        fa_buf = .{ llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_ENABLED, llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_DISABLED };
        fa_types = fa_buf[0..2];
    }
    for (fa_types) |fa| {
        cparams.flash_attn_type = fa;
        const lctx = llama.api.context.llama_init_from_model(ctx.yue2_nar, cparams) orelse continue;
        if (llama.api.state.llama_state_seq_set_data(lctx, inp.backbone_state.?, inp.backbone_state_size, 0) == 0) {
            llama.api.context.llama_free(lctx);
            continue;
        }
        if (llama.api.context.llama_memory_seq_pos_max(llama.api.context.llama_get_memory(lctx), 0) != inp.backbone_n_past - 1) {
            mod.impl.logErr("%s: the backbone state does not hold %d positions\n", .{ func, inp.backbone_n_past });
            llama.api.context.llama_free(lctx);
            return null;
        }
        return lctx;
    }
    mod.impl.logErr("%s: cannot load the backbone state, the backbone context must use an F16 KV cache\n", .{func});
    return null;
}

/// The locals of `mtmd_gen_flow_yue2` its `time_embd` and `velocity`
/// lambdas capture.
const Yue2Flow = struct {
    ctx: *Context,
    state: *GenState,
    y: *const mod.model.Yue2,
    n_embd: usize,
    n_rows: usize,
    n_past: i64,
    lctx: ?*llama.impl.llama_c.struct_llama_context,
    mem: llama.impl.llama_c.llama_memory_t,
    batch: ?*llama.impl.llama_c.struct_llama_batch_ext,
    pos_embd: []const f32,
    x_rows: std.ArrayList(f32) = .empty,
    embd: std.ArrayList(f32) = .empty,
    hidden: std.ArrayList(f32) = .empty,
    vel: std.ArrayList(f32) = .empty,

    fn deinit(self: *Yue2Flow) void {
        self.vel.deinit(std.heap.c_allocator);
        self.hidden.deinit(std.heap.c_allocator);
        self.embd.deinit(std.heap.c_allocator);
        self.x_rows.deinit(std.heap.c_allocator);
    }

    /// The `mtmd_gen_flow_yue2`'s `time_embd` lambda (mtmd.cpp:3732
    /// @1579b0254): TimestepEmbedder, [cos, sin] of `t * freqs` -> linear ->
    /// silu -> linear. The second product is the loop vectorizer's strict
    /// in-order reduction (groups of products rounded, the `n % 4` tail
    /// fused) and the first stays scalar and fused (it may alias `h`), as
    /// the reference `mtmd.o` reads.
    fn timeEmbd(self: *const Yue2Flow, t: f64, o: []f32) mod.clip.Error!void {
        const g = mod.models.yue2_gen;
        const n_embd = self.n_embd;
        const y = self.y;
        const r0 = stdlib.libm.log(t / (1.0 - t));
        const raw: f64 = if (r0 < -20.0) -20.0 else if (20.0 < r0) 20.0 else r0;
        const ts = 1.0 / (1.0 + stdlib.libm.exp(-raw)); // timestep_shift = 1
        const half: usize = g.n_freq / 2;
        var f: [g.n_freq]f32 = undefined;
        for (0..half) |j| {
            const a = ts * stdlib.libm.exp(-stdlib.libm.log(10000.0) * @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(half)));
            const sc = stdlib.libm.sinCos64(a);
            f[j] = @floatCast(sc.cos);
            f[half + j] = @floatCast(sc.sin);
        }
        const h = try std.heap.c_allocator.dupe(f32, y.time0_b.items);
        defer std.heap.c_allocator.free(h);
        @memcpy(o, y.time2_b.items);
        for (0..n_embd) |r| {
            for (0..g.n_freq) |c| {
                h[r] = @mulAdd(f32, y.time0_w.items[r * g.n_freq + c], f[c], h[r]);
            }
            h[r] = h[r] / (1.0 + stdlib.libm.expf(-h[r]));
        }
        const split = n_embd - n_embd % 4;
        for (0..n_embd) |r| {
            const wr = y.time2_w.items[r * n_embd ..][0..n_embd];
            var acc = o[r];
            for (0..split) |c| acc += wr[c] * h[c];
            for (split..n_embd) |c| acc = @mulAdd(f32, wr[c], h[c], acc);
            o[r] = acc;
        }
    }

    /// The `mtmd_gen_flow_yue2`'s `velocity` lambda (mtmd.cpp:3760
    /// @1579b0254): one NAR pass at time `t` over the latents `x`.
    fn velocity(self: *Yue2Flow, x: []const f32, t: f64, v: *std.ArrayList(f32)) mod.clip.Error!bool {
        const func = "operator()";
        const g = mod.models.yue2_gen;
        const n_embd = self.n_embd;
        @memcpy(self.x_rows.items[g.n_latent..][0..x.len], x); // the start and end rows stay 0
        if (!try genEncodeRows(self.ctx, self.state, .latent_in, &self.x_rows, &self.embd)) {
            return false;
        }
        const temb = try std.heap.c_allocator.alloc(f32, n_embd);
        defer std.heap.c_allocator.free(temb);
        try self.timeEmbd(t, temb);
        llama.api.batch.llama_batch_ext_clear(self.batch);
        for (0..self.n_rows) |i| {
            for (0..n_embd) |j| {
                self.embd.items[i * n_embd + j] = self.embd.items[i * n_embd + j] + temb[j] + self.pos_embd[i * n_embd + j];
            }
            const row: llama.impl.llama_c.struct_llama_embd = .{ .data = self.embd.items.ptr + i * n_embd, .n_rows = 1, .n_embd = n_embd };
            const p: llama.impl.llama_c.llama_pos = @intCast(self.n_past + @as(i64, @intCast(i)));
            const idx = llama.api.batch.llama_batch_ext_add_embd(self.batch, 0, row);
            if (idx < 0) {
                mod.impl.logErr("%s: failed to add a row to the batch (error %d)\n", .{ func, idx });
                return false;
            }
            _ = llama.api.batch.llama_batch_ext_set_pos(self.batch, idx, &p);
            _ = llama.api.batch.llama_batch_ext_set_output_embd(self.batch, idx, true);
        }
        if (llama.api.context.llama_process(self.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, self.batch) != 0) {
            mod.impl.logErr("%s: NAR decode failed\n", .{func});
            return false;
        }
        const h = llama.api.context.llama_get_embeddings(self.lctx).?;
        self.hidden.clearRetainingCapacity();
        try self.hidden.appendSlice(std.heap.c_allocator, h[0 .. self.n_rows * n_embd]);
        _ = llama.api.context.llama_memory_seq_rm(self.mem, 0, @intCast(self.n_past), -1);
        if (!try genEncodeRows(self.ctx, self.state, .latent_out, &self.hidden, &self.vel)) {
            return false;
        }
        v.clearRetainingCapacity();
        try v.appendSlice(std.heap.c_allocator, self.vel.items[g.n_latent .. self.vel.items.len - g.n_latent]);
        return true;
    }
};

/// Ports `mtmd_gen_flow_yue2` (mtmd.cpp:3698 @1579b0254): yue2 GEN_CODE,
/// flow matching from noise to the VAE latents of one chunk (synthesize()
/// in the reference's nar.py), with a midpoint solver.
fn genFlowYue2(ctx: *Context, state: *GenState, inp: *const GenInp, out: *GenOut) mod.clip.Error!i32 {
    const func = "mtmd_gen_flow_yue2";
    const g = mod.models.yue2_gen;
    const y = &ctx.ctx_gen_a.?.model.yue2;
    const n_embd: usize = @intCast(ctx.ctx_gen_a.?.model.hparams.n_embd);

    if (ctx.yue2_nar == null or inp.n_codes == 0 or inp.backbone_state == null or inp.backbone_n_past <= 0) {
        mod.impl.logErr("%s: yue2 needs the frame count and the backbone state\n", .{func});
        return 1;
    }
    const n_frames: i64 = @intCast(inp.n_codes);
    const n_rows: i64 = n_frames + 2; // latent start, frames, latent end
    const n_past: i64 = inp.backbone_n_past;
    if (n_past + n_rows > g.n_ctx_max) {
        mod.impl.logErr("%s: song too long: %lld prompt positions + %lld frames, max %d positions\n", .{ func, @as(c_longlong, n_past), @as(c_longlong, n_frames), @as(c_int, g.n_ctx_max) });
        return 1;
    }
    const lctx = yue2NarContext(ctx, inp, @intCast(n_rows)) orelse return 1;
    defer llama.api.context.llama_free(lctx);
    const mem = llama.api.context.llama_get_memory(lctx);
    const nr: usize = @intCast(n_rows);

    // sinusoidal position of each NAR row (AudioPositionEmbedding), interleaved sin/cos
    const pos_embd = try std.heap.c_allocator.alloc(f32, nr * n_embd);
    defer std.heap.c_allocator.free(pos_embd);
    @memset(pos_embd, 0.0);
    for (0..nr) |i| {
        for (0..n_embd / 2) |j| {
            const a = @as(f64, @floatFromInt(i)) * stdlib.libm.exp(@as(f64, @floatFromInt(2 * j)) * -stdlib.libm.log(10000.0) / @as(f64, @floatFromInt(n_embd)));
            const sc = stdlib.libm.sinCos64(a);
            pos_embd[i * n_embd + 2 * j] = @floatCast(sc.sin);
            pos_embd[i * n_embd + 2 * j + 1] = @floatCast(sc.cos);
        }
    }

    const batch = llama.api.batch.llama_batch_ext_init(lctx);
    defer llama.api.batch.llama_batch_ext_free(batch);
    var fl: Yue2Flow = .{
        .ctx = ctx,
        .state = state,
        .y = y,
        .n_embd = n_embd,
        .n_rows = nr,
        .n_past = n_past,
        .lctx = lctx,
        .mem = mem,
        .batch = batch,
        .pos_embd = pos_embd,
    };
    defer fl.deinit();
    try resizeZero(f32, &fl.x_rows, nr * g.n_latent);

    var dist: mod.arms_inputs.NormalF32 = .{ .mean = 0.0, .stddev = 1.0 };
    const nx: usize = @as(usize, @intCast(n_frames)) * g.n_latent;
    var x = try std.heap.c_allocator.alloc(f32, nx);
    var x_owned = true;
    defer if (x_owned) std.heap.c_allocator.free(x);
    for (x) |*v| v.* = dist.next(&state.gen_state.?.rng);

    // midpoint solver from t = 1 (noise) to t = 0
    var v1: std.ArrayList(f32) = .empty;
    defer v1.deinit(std.heap.c_allocator);
    var v2: std.ArrayList(f32) = .empty;
    defer v2.deinit(std.heap.c_allocator);
    const mid = try std.heap.c_allocator.alloc(f32, nx);
    defer std.heap.c_allocator.free(mid);
    @memset(mid, 0.0);
    const n_steps: c_int = if (inp.n_steps > 0) inp.n_steps else g.ode_steps;
    const dt: f64 = 1.0 / @as(f64, @floatFromInt(n_steps));
    const half_dt: f32 = @floatCast(dt / 2);
    const dt_f: f32 = @floatCast(dt);
    var ok = true;
    var step: c_int = 0;
    while (step < n_steps and ok) : (step += 1) {
        const t = @mulAdd(f64, -@as(f64, @floatFromInt(step)), dt, 1.0);
        ok = try fl.velocity(x, t, &v1);
        if (ok) {
            for (0..nx) |i| mid[i] = @mulAdd(f32, -v1.items[i], half_dt, x[i]);
        }
        ok = ok and try fl.velocity(mid, t - dt / 2, &v2);
        if (ok) {
            for (0..nx) |i| x[i] = @mulAdd(f32, -v2.items[i], dt_f, x[i]);
        }
    }
    if (!ok) {
        return 1;
    }

    state.out_feats.deinit(std.heap.c_allocator);
    state.out_feats = .fromOwnedSlice(x);
    x_owned = false;
    out.feats = dataPtr(f32, &state.out_feats);
    out.n_feats = state.out_feats.items.len;
    return 0;
}

/// Ports `mtmd_gen_wav_yue2` (mtmd.cpp:3982 @1579b0254): yue2 GEN_WAV,
/// latents to interleaved stereo PCM in one VAE pass; the caller splits a
/// long song into tiles.
fn genWavYue2(ctx: *Context, state: *GenState, inp: *const GenInp, out: *GenOut) mod.clip.Error!i32 {
    const func = "mtmd_gen_wav_yue2";
    const g = mod.models.yue2_gen;
    if (inp.feats == null or inp.n_feats == 0 or inp.n_feats % g.n_latent != 0) {
        mod.impl.logErr("%s: yue2 needs whole latent frames\n", .{func});
        return 1;
    }
    var feats: std.ArrayList(f32) = .empty;
    defer feats.deinit(std.heap.c_allocator);
    try feats.appendSlice(std.heap.c_allocator, inp.feats.?[0..inp.n_feats]);
    const audio = &state.out_audio;
    if (!try genEncodeRows(ctx, state, .gen_wav, &feats, audio)) {
        mod.impl.logErr("%s: encode failed (vae)\n", .{func});
        return 1;
    }
    // std::clamp: a NaN passes through
    for (audio.items) |*v| v.* = if (v.* < -1.0) -1.0 else if (1.0 < v.*) 1.0 else v.*;

    out.audio = dataPtr(f32, audio);
    out.n_samples = audio.items.len;
    return 0;
}

/// Ports `music3_encode` (mtmd.cpp:4125 @1579b0254): one pass of a
/// minimax_music3 mtmd graph on rows of floats.
fn music3Encode(ctx: *Context, state: *GenState, params: *mod.clip.EncodeParams, in: *const std.ArrayList(f32)) mod.clip.Error!bool {
    var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
    defer batch.deinit();
    {
        var dummy: mod.impl.ImageF32 = .{};
        errdefer dummy.deinit();
        try dummy.setSize(.{ .width = 1, .height = 1 }, false, true);
        try dummy.cpyBuf(&.{0.0});
        try batch.entries.append(std.heap.c_allocator, dummy);
    }

    params.imgs = &batch;
    params.n_threads = ctx.n_threads;
    params.feats = in;
    params.gen_state = state.gen_state;
    return mod.clip.encode(ctx.ctx_gen_a.?, params);
}

/// Ports `mtmd_gen_code_music3` (mtmd.cpp:4141 @1579b0254): minimax_music3
/// GEN_CODE, the depth decoder of one frame (_generate_depth_codes() of the
/// reference's encoders.py).
fn genCodeMusic3(ctx: *Context, state: *GenState, inp: *const GenInp, out: *GenOut) mod.clip.Error!i32 {
    const func = "mtmd_gen_code_music3";
    const g = mod.models.music3_gen;
    const n_embd: usize = @intCast(mod.clip.nMmprojEmbd(ctx.ctx_gen_a.?.model));
    if (inp.feats == null or (inp.n_feats != n_embd and inp.n_feats != 2 * n_embd)) {
        mod.impl.logErr("%s: minimax_music3 needs 1 or 2 backbone hidden rows\n", .{func});
        return 1;
    }
    var rows: std.ArrayList(f32) = .empty;
    defer rows.deinit(std.heap.c_allocator);
    try rows.appendSlice(std.heap.c_allocator, inp.feats.?[0..inp.n_feats]);

    var out_embd: std.ArrayList(f32) = .empty;
    defer out_embd.deinit(std.heap.c_allocator);
    try resizeZero(f32, &out_embd, n_embd);
    var params: mod.clip.EncodeParams = .{
        .gen_process = .gen_code,
        .out_embd = &out_embd,
        .out_codes = &state.out_codes,
        .out_feats = &state.out_feats,
        .code0 = inp.code0,
        .cfg_scale = if (inp.cfg_scale > 0.0) inp.cfg_scale else g.depth_cfg,
        .temp = inp.temp,
    };
    if (!try music3Encode(ctx, state, &params, &rows)) {
        mod.impl.logErr("%s: encode failed (depth decoder)\n", .{func});
        return 1;
    }
    moveList(f32, &state.out_embd, &out_embd);

    out.embd = dataPtr(f32, &state.out_embd);
    out.codes = dataPtr(i32, &state.out_codes);
    out.n_codes = state.out_codes.items.len;
    out.feats = dataPtr(f32, &state.out_feats);
    out.n_feats = state.out_feats.items.len;
    return 0;
}

/// Ports `mtmd_gen_wav_music3` (mtmd.cpp:4175 @1579b0254): minimax_music3
/// GEN_WAV, the condition rows of one window -> flow matching -> vocoder
/// (denoise.py of the reference). A window starts from the tail of the
/// previous one, kept in the state.
fn genWavMusic3(ctx: *Context, state: *GenState, inp: *const GenInp, out: *GenOut) mod.clip.Error!i32 {
    const func = "mtmd_gen_wav_music3";
    const g = mod.models.music3_gen;
    const m = &ctx.ctx_gen_a.?.model.music3;
    const n_embd: usize = @intCast(ctx.ctx_gen_a.?.model.hparams.n_embd);
    const n_cond: usize = @intCast(mod.graph.ne(m.cond_w, 2));
    const n_in: usize = @intCast(mod.graph.ne(m.pre_w, 0)); // [latent, zeros, condition]
    const n_lc: usize = g.n_latent;
    if (inp.feats == null or inp.n_feats == 0 or inp.n_feats % n_embd != 0) {
        mod.impl.logErr("%s: minimax_music3 needs whole condition rows\n", .{func});
        return 1;
    }
    var rows: std.ArrayList(f32) = .empty;
    defer rows.deinit(std.heap.c_allocator);
    try rows.appendSlice(std.heap.c_allocator, inp.feats.?[0..inp.n_feats]);

    var cond: std.ArrayList(f32) = .empty;
    defer cond.deinit(std.heap.c_allocator);
    {
        var params: mod.clip.EncodeParams = .{ .gen_process = .flow_cond, .out_feats = &cond };
        if (!try music3Encode(ctx, state, &params, &rows)) {
            mod.impl.logErr("%s: encode failed (condition)\n", .{func});
            return 1;
        }
    }
    const n_lat = cond.items.len / n_cond;

    // the overlap takes the condition of the previous window, its latents are blended toward the previous ones
    const prev_lat = &state.flow_prev_latent;
    const prev_cond = &state.flow_prev_cond;
    const n_ov = @min(prev_lat.items.len / n_lc, n_lat);
    @memcpy(cond.items[0 .. n_ov * n_cond], prev_cond.items[0 .. n_ov * n_cond]);

    var dist: mod.arms_inputs.NormalF32 = .{ .mean = 0.0, .stddev = 1.0 };
    var x: std.ArrayList(f32) = .empty;
    defer x.deinit(std.heap.c_allocator);
    try resizeZero(f32, &x, n_lat * n_lc);
    for (x.items) |*v| v.* = dist.next(&state.gen_state.?.rng);
    const noise_ov = try std.heap.c_allocator.dupe(f32, x.items[0 .. n_ov * n_lc]);
    defer std.heap.c_allocator.free(noise_ov);

    // batch 0 is conditioned, batch 1 has a zero condition
    var dit_in: std.ArrayList(f32) = .empty;
    defer dit_in.deinit(std.heap.c_allocator);
    try resizeZero(f32, &dit_in, 2 * n_lat * n_in);
    for (0..n_lat) |i| {
        @memcpy(dit_in.items[i * n_in + 2 * n_lc ..][0..n_cond], cond.items[i * n_cond ..][0..n_cond]);
    }

    // FlowMatchEulerDiscreteScheduler with invert_sigmas: t = 1 - linspace(1, 1 / n, n), then 1
    const n_steps: c_int = if (inp.n_steps > 0) inp.n_steps else g.flow_steps;
    const ts = try std.heap.c_allocator.alloc(f32, @intCast(n_steps + 1));
    defer std.heap.c_allocator.free(ts);
    @memset(ts, 1.0);
    const nsf: f64 = @floatFromInt(n_steps);
    for (0..@intCast(n_steps)) |i| {
        const sigma: f64 = if (n_steps > 1) 1.0 + @as(f64, @floatFromInt(i)) * (1.0 / nsf - 1.0) / @as(f64, @floatFromInt(n_steps - 1)) else 1.0;
        ts[i] = 1.0 - @as(f32, @floatCast(sigma));
    }

    var vel: std.ArrayList(f32) = .empty;
    defer vel.deinit(std.heap.c_allocator);
    for (0..@intCast(n_steps)) |i| {
        const t = ts[i];
        const blend = @mulAdd(f32, -(1.0 - 1e-6), t, 1.0);
        for (0..n_ov * n_lc) |j| {
            x.items[j] = @mulAdd(f32, blend, noise_ov[j], t * prev_lat.items[j]);
        }
        for (0..2) |b| {
            for (0..n_lat) |r| {
                @memcpy(dit_in.items[(b * n_lat + r) * n_in ..][0..n_lc], x.items[r * n_lc ..][0..n_lc]);
            }
        }
        var params: mod.clip.EncodeParams = .{ .gen_process = .flow_step, .flow_t = t, .cfg_scale = g.dit_cfg, .out_feats = &vel };
        if (!try music3Encode(ctx, state, &params, &dit_in) or vel.items.len != x.items.len) {
            mod.impl.logErr("%s: encode failed (flow step %d)\n", .{ func, @as(c_int, @intCast(i)) });
            return 1;
        }
        const dt = ts[i + 1] - ts[i];
        for (x.items, vel.items) |*xv, vv| xv.* = @mulAdd(f32, dt, vv, xv.*);
    }
    @memcpy(x.items[0 .. n_ov * n_lc], prev_lat.items[0 .. n_ov * n_lc]);

    // the next window starts from latent frames [L - 2 * n_overlap, L - n_overlap) of this one
    const s0: usize = if (n_lat > 2 * @as(usize, g.n_overlap)) n_lat - 2 * @as(usize, g.n_overlap) else 0;
    const s1: usize = if (n_lat > @as(usize, g.n_overlap)) n_lat - @as(usize, g.n_overlap) else 0;
    prev_lat.clearRetainingCapacity();
    try prev_lat.appendSlice(std.heap.c_allocator, x.items[s0 * n_lc .. s1 * n_lc]);
    prev_cond.clearRetainingCapacity();
    try prev_cond.appendSlice(std.heap.c_allocator, cond.items[s0 * n_cond .. s1 * n_cond]);

    var params: mod.clip.EncodeParams = .{ .gen_process = .gen_wav, .out_audio = &state.out_audio };
    if (!try music3Encode(ctx, state, &params, &x)) {
        mod.impl.logErr("%s: encode failed (vocoder)\n", .{func});
        return 1;
    }
    out.audio = dataPtr(f32, &state.out_audio);
    out.n_samples = state.out_audio.items.len;
    return 0;
}

/// Ports `tiny_voca_stack` (mtmd.cpp:3828 @1579b0254): one pass of a
/// tiny-voca frame stack, embedding rows in -> hidden rows out, on a
/// non-causal llama_context of its own.
fn tinyVocaStack(ctx: *Context, model: ?*llama.impl.llama_c.struct_llama_model, in: []const f32, out: *std.ArrayList(f32)) mod.clip.Error!bool {
    const func = "tiny_voca_stack";
    const n_embd: usize = @intCast(llama.api.model.llama_model_n_embd(model));
    const n_rows: i32 = @intCast(in.len / n_embd);

    var cparams = llama.api.context.llama_context_default_params();
    cparams.n_ctx = @intCast(n_rows);
    cparams.n_batch = @intCast(n_rows);
    cparams.n_ubatch = @intCast(n_rows); // non-causal, all rows must be in one ubatch
    cparams.n_seq_max = 1;
    cparams.n_threads = ctx.n_threads;
    cparams.n_threads_batch = ctx.n_threads;
    cparams.embeddings = true;
    cparams.pooling_type = llama.impl.llama_c.LLAMA_POOLING_TYPE_NONE;
    cparams.attention_type = llama.impl.llama_c.LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    cparams.flash_attn_type = ctx.tiny_voca_flash_attn;
    cparams.no_perf = true;
    const lctx = llama.api.context.llama_init_from_model(model, cparams) orelse {
        mod.impl.logErr("%s: failed to create the context of a frame stack\n", .{func});
        return false;
    };
    defer llama.api.context.llama_free(lctx);

    const batch = llama.api.batch.llama_batch_ext_init(lctx);
    defer llama.api.batch.llama_batch_ext_free(batch);
    var i: i32 = 0;
    while (i < n_rows) : (i += 1) {
        const row: llama.impl.llama_c.struct_llama_embd = .{ .data = in.ptr + @as(usize, @intCast(i)) * n_embd, .n_rows = 1, .n_embd = n_embd };
        const p: llama.impl.llama_c.llama_pos = i;
        const idx = llama.api.batch.llama_batch_ext_add_embd(batch, 0, row);
        if (idx < 0) {
            mod.impl.logErr("%s: failed to add a row to the batch (error %d)\n", .{ func, idx });
            return false;
        }
        _ = llama.api.batch.llama_batch_ext_set_pos(batch, idx, &p);
        _ = llama.api.batch.llama_batch_ext_set_output_embd(batch, idx, true);
    }
    if (llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        mod.impl.logErr("%s: frame stack decode failed\n", .{func});
        return false;
    }
    const h = llama.api.context.llama_get_embeddings(lctx);
    out.clearRetainingCapacity();
    try out.appendSlice(std.heap.c_allocator, h.?[0 .. @as(usize, @intCast(n_rows)) * n_embd]);
    return true;
}

/// `std::clamp(v, lo, hi)` as libc++ writes it: a NaN passes through.
inline fn clampF32(v: f32, lo: f32, hi: f32) f32 {
    return if (v < lo) lo else if (hi < v) hi else v;
}

/// Ports `mtmd_gen_wav_tiny_voca` (mtmd.cpp:3873 @1579b0254): tiny-voca
/// GEN_WAV, phoneme tokens + encoder states -> waveform (TinyVoca.synthesize()
/// in the reference). `codes` are the tokens; `feats` the voice row (encoder
/// half, frame half), then the encoder state of each token.
fn genWavTinyVoca(ctx: *Context, state: *GenState, inp: *const GenInp, out: *GenOut) mod.clip.Error!i32 {
    const func = "mtmd_gen_wav_tiny_voca";
    const g = mod.models.tiny_voca;
    const tv = &ctx.ctx_gen_a.?.model.tiny_voca;
    const n_embd: usize = @intCast(ctx.ctx_gen_a.?.model.hparams.n_embd);
    const n_tok: usize = inp.n_codes;

    if (inp.type != .gen_wav or inp.codes == null or n_tok == 0 or inp.feats == null or inp.n_feats != (2 + n_tok) * n_embd) {
        mod.impl.logErr("%s: tiny_voca requires the phoneme tokens, the voice row and the encoder state of each token\n", .{func});
        return 1;
    }
    if (!std.math.isFinite(inp.speed) or inp.speed < 0.25 or inp.speed > 4.0) {
        mod.impl.logErr("%s: speed must be between 0.25 and 4\n", .{func});
        return 1;
    }
    const codes = inp.codes.?[0..n_tok];
    for (codes) |c| {
        if (c < 0 or c >= @as(i32, @intCast(tv.token_class.items.len))) {
            mod.impl.logErr("%s: token out of range (%d)\n", .{ func, c });
            return 1;
        }
    }
    const frame_voice = inp.feats.? + n_embd;
    var hidden: std.ArrayList(f32) = .empty;
    defer hidden.deinit(std.heap.c_allocator);
    try hidden.appendSlice(std.heap.c_allocator, inp.feats.?[2 * n_embd .. inp.n_feats]);

    var dur_out: std.ArrayList(f32) = .empty;
    defer dur_out.deinit(std.heap.c_allocator);
    if (!try genEncodeRows(ctx, state, .latent_in, &hidden, &dur_out) or dur_out.items.len != 2 * n_tok) {
        mod.impl.logErr("%s: duration predictor failed\n", .{func});
        return 1;
    }

    // frames per token: a phone lasts at least one frame, a pause token only when its presence logit is > 0
    const dur = try std.heap.c_allocator.alloc(i64, n_tok);
    defer std.heap.c_allocator.free(dur);
    var n_frames: i64 = 0;
    for (0..n_tok) |i| {
        const o0 = clampF32(dur_out.items[2 * i], 0.0, stdlib.libm.log1pf(g.max_dur));
        const r = stdlib.libm.nearbyint(@as(f64, stdlib.libm.expm1f(o0)) / @as(f64, inp.speed));
        const frames: f64 = if (1.0 < r) r else 1.0;
        const phone = tv.token_class.items[@intCast(codes[i])] > 0.0;
        dur[i] = if (phone or dur_out.items[2 * i + 1] > 0.0) @intFromFloat(frames) else 0;
        n_frames += dur[i];
    }
    if (n_frames < 1 or n_frames > g.n_max_frames) {
        mod.impl.logErr("%s: the utterance has %lld frames, it must have 1 to %d, split the text\n", .{ func, @as(c_longlong, n_frames), @as(c_int, g.n_max_frames) });
        return 1;
    }
    const nf: usize = @intCast(n_frames);

    // token states repeated by their duration, plus the position inside the token and the frame voice
    const x = try std.heap.c_allocator.alloc(f32, nf * n_embd);
    defer std.heap.c_allocator.free(x);
    const owner = try std.heap.c_allocator.alloc(usize, nf);
    defer std.heap.c_allocator.free(owner);
    {
        var f: usize = 0;
        for (0..n_tok) |i| {
            var o: i64 = 0;
            while (o < dur[i]) : ({
                o += 1;
                f += 1;
            }) {
                const rel = (@as(f32, @floatFromInt(o)) + 0.5) / @as(f32, @floatFromInt(dur[i]));
                const feat = [3]f32{ rel, 1.0 - rel, stdlib.libm.log1pf(@floatFromInt(dur[i])) / 4.0 };
                const row = x[f * n_embd ..];
                for (0..n_embd) |c| {
                    const w = tv.frame_pos_w.items[c * 3 ..];
                    const v = @mulAdd(f32, w[2], feat[2], @mulAdd(f32, w[1], feat[1], @mulAdd(f32, w[0], feat[0], hidden.items[i * n_embd + c] + tv.frame_pos_b.items[c])));
                    row[c] = v + frame_voice[c];
                }
                owner[f] = i;
            }
        }
    }

    var h_pro: std.ArrayList(f32) = .empty;
    defer h_pro.deinit(std.heap.c_allocator);
    if (!try tinyVocaStack(ctx, ctx.tiny_voca_prosody, x, &h_pro)) return 1;

    // pitch, voicing and energy; the frames of a vowel are always voiced
    const f0 = try std.heap.c_allocator.alloc(f32, nf);
    defer std.heap.c_allocator.free(f0);
    for (0..nf) |f| {
        var p: [3]f32 = undefined;
        const h = h_pro.items[f * n_embd ..][0..n_embd];
        for (0..3) |k| {
            p[k] = tinyVocaDot(tv.prosody_head_w.items[k * n_embd ..][0..n_embd], h, tv.prosody_head_b.items[k]);
        }
        if (tv.token_class.items[@intCast(codes[owner[f]])] == 2.0) {
            p[1] = if (p[1] < 2.0) 2.0 else p[1];
        }
        f0[f] = clampF32(g.f0_ref * stdlib.libm.expf(p[0]), g.f0_min, g.f0_max);

        // the acoustic stack is conditioned on the clamped pitch and energy and the hard voicing decision
        const cond = [3]f32{ clampF32(p[0], -2.0, 1.5), if (p[1] > 0.0) 1.0 else 0.0, clampF32(p[2], -4.5, 3.0) };
        const row = x[f * n_embd ..];
        for (0..n_embd) |c| {
            const w = tv.prosody_proj_w.items[c * 3 ..];
            row[c] = @mulAdd(f32, w[2], cond[2], @mulAdd(f32, w[1], cond[1], @mulAdd(f32, w[0], cond[0], h[c] + tv.prosody_proj_b.items[c])));
        }
    }

    var h_ac: std.ArrayList(f32) = .empty;
    defer h_ac.deinit(std.heap.c_allocator);
    var voc: std.ArrayList(f32) = .empty;
    defer voc.deinit(std.heap.c_allocator);
    if (!try tinyVocaStack(ctx, ctx.tiny_voca_acoustic, x, &h_ac)) return 1;
    if (!try genEncodeRows(ctx, state, .latent_out, &h_ac, &voc) or voc.items.len != nf * @as(usize, @intCast(g.n_voc))) {
        mod.impl.logErr("%s: source-filter heads failed\n", .{func});
        return 1;
    }

    try g.synth(voc.items, f0, &state.gen_state.?.rng, &state.out_audio);
    out.audio = dataPtr(f32, &state.out_audio);
    out.n_samples = state.out_audio.items.len;
    return 0;
}

/// The prosody head of mtmd_gen_wav_tiny_voca, `acc = b; acc += w[c] * h[c]`
/// over a row: its `acc` (mtmd.cpp:3948 @1579b0254), **as the reference
/// compiler emits it**: a strict reduction vectorized in order, the products
/// of whole groups of four rounded (`fmul.4s`) and added one at a time, the
/// `n % 4` past the last group scalar and fused (`fmadd`). Read off the
/// reference `mtmd.o`'s disassembly of `mtmd_gen_audio_process`.
fn tinyVocaDot(w: []const f32, h: []const f32, b: f32) f32 {
    var acc = b;
    const split = w.len - w.len % 4;
    for (w[0..split], h[0..split]) |a, v| acc += a * v;
    for (w[split..], h[split..]) |a, v| acc = @mulAdd(f32, a, v, acc);
    return acc;
}

/// Ports `mtmd_gen_audio_process_impl` (mtmd.cpp:4293 @1579b0254).
fn genAudioProcessImpl(ctx: *Context, state: ?*GenState, inp: *const GenInp, out: *GenOut) mod.clip.Error!i32 {
    const ctx_clip = ctx.ctx_gen_a orelse {
        mod.impl.logErr("%s: model does not support audio generation\n", .{"mtmd_gen_audio_process_impl"});
        return 1;
    };
    if (state == null or state.?.sctx != ctx_clip) {
        mod.impl.logErr("%s: invalid gen state\n", .{"mtmd_gen_audio_process_impl"});
        return 1;
    }
    const st = state.?;

    out.* = std.mem.zeroes(GenOut);

    if (ctx_clip.model.proj_type == .yue2_gen) {
        return if (inp.type == .gen_code) genFlowYue2(ctx, st, inp, out) else genWavYue2(ctx, st, inp, out);
    }
    if (ctx_clip.model.proj_type == .minimax_music3_gen) {
        return if (inp.type == .gen_code) genCodeMusic3(ctx, st, inp, out) else genWavMusic3(ctx, st, inp, out);
    }

    if (ctx_clip.model.proj_type == .voxcpm2_gen) {
        if (inp.type == .gen_code) {
            return genCodeVoxcpm2(ctx, st, inp, out);
        }
        const n_frame: usize = mod.models.voxcpm2_gen.n_latent * mod.models.voxcpm2_gen.n_patch;
        if (inp.feats == null or inp.n_feats == 0 or inp.n_feats % n_frame != 0 or inp.codes != null) {
            mod.impl.logErr("%s: voxcpm2 gen_wav needs whole patches of latents\n", .{"mtmd_gen_audio_process_impl"});
            return 1;
        }
    }

    if (ctx_clip.model.proj_type == .tiny_voca) {
        return genWavTinyVoca(ctx, st, inp, out);
    }

    if (ctx_clip.model.proj_type == .soprano) {
        const n_embd: usize = @bitCast(@as(isize, mod.clip.nMmprojEmbd(ctx_clip.model)));
        if (inp.type != .gen_wav or inp.feats == null or inp.n_feats < 2 * n_embd or inp.n_feats % n_embd != 0 or inp.codes != null) {
            mod.impl.logErr("%s: soprano requires at least 2 frames of features, without codes\n", .{"mtmd_gen_audio_process_impl"});
            return 1;
        }
    }

    if (ctx_clip.model.proj_type == .kokoro) {
        if (inp.type != .gen_wav or inp.codes == null or inp.n_codes == 0 or inp.feats == null or inp.n_feats == 0) {
            mod.impl.logErr("%s: kokoro requires the phoneme tokens and their features\n", .{"mtmd_gen_audio_process_impl"});
            return 1;
        }
        if (!std.math.isFinite(inp.speed) or inp.speed <= 0.0) {
            mod.impl.logErr("%s: speed must be > 0\n", .{"mtmd_gen_audio_process_impl"});
            return 1;
        }
        var in_codes: std.ArrayList(i32) = .empty;
        defer in_codes.deinit(std.heap.c_allocator);
        try in_codes.appendSlice(std.heap.c_allocator, inp.codes.?[0..inp.n_codes]);
        var in_feats: std.ArrayList(f32) = .empty;
        defer in_feats.deinit(std.heap.c_allocator);
        try in_feats.appendSlice(std.heap.c_allocator, inp.feats.?[0..inp.n_feats]);

        // the batch entry is unused, present to satisfy the encode interface
        var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
        defer batch.deinit();
        {
            var dummy: mod.impl.ImageF32 = .{};
            errdefer dummy.deinit();
            try dummy.setSize(.{ .width = 1, .height = 1 }, false, true);
            try dummy.cpyBuf(&.{0.0});
            try batch.entries.append(std.heap.c_allocator, dummy);
        }

        var params: mod.clip.EncodeParams = .{
            .imgs = &batch,
            .n_threads = ctx.n_threads,
            .gen_process = .gen_wav,
            .codes = &in_codes,
            .feats = &in_feats,
            .speed = inp.speed,
            .out_audio = &st.out_audio,
            .gen_state = st.gen_state,
        };
        if (!try mod.clip.encode(ctx_clip, &params)) {
            mod.impl.logErr("%s: encode failed (gen_wav)\n", .{"mtmd_gen_audio_process_impl"});
            return 1;
        }

        out.audio = dataPtr(f32, &st.out_audio);
        out.n_samples = st.out_audio.items.len;
        return 0;
    }

    if (inp.type == .gen_wav and ctx_clip.model.proj_type == .lfm3a_gen) {
        return genWavLfm3a(ctx, st, inp, out);
    }
    if (inp.type == .gen_wav and ctx_clip.model.proj_type == .zonos3_gen) {
        return genWavZonos3(ctx, st, inp, out);
    }

    if (inp.type == .gen_code) {
        const n_embd: usize = @bitCast(@as(isize, mod.clip.nMmprojEmbd(ctx_clip.model)));

        // the hidden state may be omitted when the graph does not use it
        var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
        defer batch.deinit();
        {
            var hidden_state: mod.impl.ImageF32 = .{};
            errdefer hidden_state.deinit();
            try hidden_state.setSize(.{ .width = @intCast(n_embd), .height = 1 }, false, true);
            if (inp.embd) |embd| {
                try hidden_state.cpyBuf(embd[0..n_embd]);
            } else {
                const zeros = try std.heap.c_allocator.alloc(f32, n_embd);
                defer std.heap.c_allocator.free(zeros);
                @memset(zeros, 0.0);
                try hidden_state.cpyBuf(zeros);
            }
            try batch.entries.append(std.heap.c_allocator, hidden_state);
        }

        var in_codes: std.ArrayList(i32) = .empty;
        defer in_codes.deinit(std.heap.c_allocator);
        if (inp.codes) |codes| try in_codes.appendSlice(std.heap.c_allocator, codes[0..inp.n_codes]);

        var out_embd: std.ArrayList(f32) = .empty;
        defer out_embd.deinit(std.heap.c_allocator);
        try resizeZero(f32, &out_embd, n_embd);
        var out_codes: std.ArrayList(i32) = .empty;
        defer out_codes.deinit(std.heap.c_allocator);
        var out_feats: std.ArrayList(f32) = .empty;
        defer out_feats.deinit(std.heap.c_allocator);
        var is_eos = false;

        var params: mod.clip.EncodeParams = .{
            .imgs = &batch,
            .n_threads = ctx.n_threads,
            .gen_process = .gen_code,
            .out_embd = &out_embd,
            .out_codes = &out_codes,
            .out_feats = &out_feats,
            .code0 = inp.code0,
            .top_k = inp.top_k,
            .top_p = inp.top_p,
            .temp = inp.temp,
            .codes = if (inp.codes != null) &in_codes else null,
            .out_is_eos = &is_eos,
            .gen_state = st.gen_state,
        };

        if (!try mod.clip.encode(ctx_clip, &params)) {
            mod.impl.logErr("%s: encode failed (gen_code)\n", .{"mtmd_gen_audio_process_impl"});
            return 1;
        }

        moveList(f32, &st.out_embd, &out_embd);
        moveList(i32, &st.out_codes, &out_codes);
        moveList(f32, &st.out_feats, &out_feats);

        out.embd = dataPtr(f32, &st.out_embd);
        out.codes = dataPtr(i32, &st.out_codes);
        out.n_codes = st.out_codes.items.len;
        out.feats = dataPtr(f32, &st.out_feats);
        out.n_feats = st.out_feats.items.len;
        out.is_eos = is_eos;
        return 0;
    }

    // MTMD_GEN_PROCESS_TYPE_GEN_WAV
    if (ctx_clip.model.proj_type == .chatterbox) {
        if (inp.codes == null or inp.n_codes == 0) {
            mod.impl.logErr("%s: codes required for gen_wav\n", .{"mtmd_gen_audio_process_impl"});
            return 1;
        }
        if (st.ref.tokens.items.len == 0) {
            mod.impl.logErr("%s: gen_wav needs a voice reference, see mtmd_gen_state_set_ref()\n", .{"mtmd_gen_audio_process_impl"});
            return 1;
        }
        var cbx_codes: std.ArrayList(i32) = .empty;
        defer cbx_codes.deinit(std.heap.c_allocator);
        try cbx_codes.appendSlice(std.heap.c_allocator, inp.codes.?[0..inp.n_codes]);

        // the batch entry is unused, present to satisfy the encode interface
        var cbx_batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
        defer cbx_batch.deinit();
        {
            var dummy: mod.impl.ImageF32 = .{};
            errdefer dummy.deinit();
            try dummy.setSize(.{ .width = 1, .height = 1 }, false, true);
            try dummy.cpyBuf(&.{0.0});
            try cbx_batch.entries.append(std.heap.c_allocator, dummy);
        }

        var cbx_params: mod.clip.EncodeParams = .{
            .imgs = &cbx_batch,
            .n_threads = ctx.n_threads,
            .gen_process = .tts,
            .codes = &cbx_codes,
            .out_audio = &st.out_audio,
            .ref = &st.ref,
            .gen_state = st.gen_state,
        };

        if (!try mod.clip.encode(ctx_clip, &cbx_params)) {
            mod.impl.logErr("%s: encode failed (gen_wav)\n", .{"mtmd_gen_audio_process_impl"});
            return 1;
        }

        out.audio = dataPtr(f32, &st.out_audio);
        out.n_samples = st.out_audio.items.len;
        return 0;
    }

    const has_codes = inp.codes != null and inp.n_codes > 0;
    const has_feats = inp.feats != null and inp.n_feats > 0;
    if (has_codes == has_feats) {
        mod.impl.logErr("%s: gen_wav requires exactly one of codes or feats\n", .{"mtmd_gen_audio_process_impl"});
        return 1;
    }
    var in_codes: std.ArrayList(i32) = .empty;
    defer in_codes.deinit(std.heap.c_allocator);
    var in_feats: std.ArrayList(f32) = .empty;
    defer in_feats.deinit(std.heap.c_allocator);
    if (has_codes) {
        try in_codes.appendSlice(std.heap.c_allocator, inp.codes.?[0..inp.n_codes]);
    } else {
        try in_feats.appendSlice(std.heap.c_allocator, inp.feats.?[0..inp.n_feats]);
    }

    // gen_wav has no hidden-state input, the batch entry is an unused placeholder
    var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
    defer batch.deinit();
    {
        var dummy: mod.impl.ImageF32 = .{};
        errdefer dummy.deinit();
        try dummy.setSize(.{ .width = 1, .height = 1 }, false, true);
        try dummy.cpyBuf(&.{0.0});
        try batch.entries.append(std.heap.c_allocator, dummy);
    }

    // qwen3tts: the first call puts the end of the reference before its codes, so the speech continues from it
    // a batch shorter than the window carries a wrong state, so the reference only fills the free part of this window
    var n_ref_used: usize = 0;
    var n_frames: usize = 0;
    if (ctx_clip.model.proj_type == .qwen3tts_gen and has_codes) {
        const n_codes: usize = @intCast(mod.graph.ne(ctx_clip.model.gen_code_head_w, 2) + 1);
        if (st.ref.tokens.items.len != 0 and !st.ref_decoded) {
            st.ref_decoded = true;
            const n_win: usize = @intCast(ctx_clip.model.hparams.wav_tfm_swa);
            const n_in = in_codes.items.len / n_codes;
            n_ref_used = @min(st.ref.tokens.items.len / n_codes, if (n_win > n_in) n_win - n_in else 0);
            const ref = st.ref.tokens.items;
            try in_codes.insertSlice(std.heap.c_allocator, 0, ref[ref.len - n_ref_used * n_codes ..]);
        }
        n_frames = in_codes.items.len / n_codes;
    }

    var params: mod.clip.EncodeParams = .{
        .imgs = &batch,
        .n_threads = ctx.n_threads,
        .gen_process = .gen_wav,
        .codes = if (has_codes) &in_codes else null,
        .feats = if (has_feats) &in_feats else null,
        .out_audio = &st.out_audio,
        .gen_state = st.gen_state,
    };

    if (!try mod.clip.encode(ctx_clip, &params)) {
        mod.impl.logErr("%s: encode failed (code2wav)\n", .{"mtmd_gen_audio_process_impl"});
        return 1;
    }

    if (n_ref_used > 0) {
        const hop = st.out_audio.items.len / n_frames;
        eraseFront(&st.out_audio, n_ref_used * hop);
    }

    out.audio = dataPtr(f32, &st.out_audio);
    out.n_samples = st.out_audio.items.len;

    return 0;
}

/// Ports `mtmd_gen_audio_process` (mtmd.cpp:4544 @1579b0254), under the
/// context's compute lock.
pub fn mtmd_gen_audio_process(ctx: *Context, state: ?*GenState, inp: *const GenInp, out: *GenOut) callconv(.c) i32 {
    ctx.compute_mutex.lock();
    defer ctx.compute_mutex.unlock();
    return genAudioProcessImpl(ctx, state, inp, out) catch |e| {
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_gen_audio_process", whatOf(e) });
        return 1;
    };
}

// -----------------------------------------------------------------------------
// batches

/// Ports `mtmd_batch_init` (mtmd.cpp:4554 @1579b0254).
pub fn mtmd_batch_init(ctx: *Context) callconv(.c) ?*Batch {
    const b = std.heap.c_allocator.create(Batch) catch mod.impl.abortUncaught("std::bad_alloc", "std::bad_alloc");
    b.* = .{ .ctx = ctx };
    return b;
}

/// Ports `mtmd_batch_free` (mtmd.cpp:4558 @1579b0254).
pub fn mtmd_batch_free(batch: ?*Batch) callconv(.c) void {
    if (batch) |b| {
        b.entries.deinit(std.heap.c_allocator);
        b.output_embd.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(b);
    }
}

/// Ports `mtmd_batch_add_chunk` (mtmd.cpp:4564 @1579b0254).
pub fn mtmd_batch_add_chunk(batch: *Batch, chunk: *const InputChunk) callconv(.c) i32 {
    if (chunk.type == .text) {
        mod.impl.logErr("%s: text chunk is not supported in batch\n", .{"mtmd_batch_add_chunk"});
        return 1;
    }

    const ctx = batch.ctx.getSubctx(chunk) orelse {
        mod.impl.logErr("%s: model does not support input chunk type %d\n", .{ "mtmd_batch_add_chunk", @as(c_int, @backingInt(chunk.type)) });
        return 1;
    };

    if (batch.entries.items.len == 0) {
        // batch must have at least one chunk
        batch.entries.append(std.heap.c_allocator, chunk) catch mod.impl.abortUncaught("std::bad_alloc", "std::bad_alloc");
        return 0;
    }

    if (!ctx.support_batch) {
        // if no batching support, batch can only have one single chunk
        return 2; // "batch too large" error code
    }

    const new_n_tokens: i32 = batch.nTokens() +% @as(i32, @truncate(@as(isize, @bitCast(mtmd_input_chunk_get_n_tokens(chunk)))));
    if (new_n_tokens > batch.ctx.batch_max_tokens) {
        return 2; // "batch too large" error code
    }

    const first_chunk = batch.entries.items[0];
    if (first_chunk.canBatchWith(chunk)) {
        batch.entries.append(std.heap.c_allocator, chunk) catch mod.impl.abortUncaught("std::bad_alloc", "std::bad_alloc");
        return 0;
    }

    return 3; // "cannot batch" error code
}

/// Ports `mtmd_batch_encode_impl` (mtmd.cpp:4601 @1579b0254).
fn batchEncodeImpl(batch: *Batch) mod.clip.Error!i32 {
    if (batch.entries.items.len == 0) {
        mod.impl.logErr("%s: batch is empty\n", .{"mtmd_batch_encode_impl"});
        return 1;
    }
    for (batch.entries.items) |chunk| {
        if (chunk.isPlaceholder()) {
            mod.impl.logErr("%s: chunk is placeholder\n", .{"mtmd_batch_encode_impl"});
            return 1;
        }
    }

    // represent the whole batch as one single chunk
    const batch_chunk = try copyChunk(batch.entries.items[0]);
    defer {
        batch_chunk.deinit();
        std.heap.c_allocator.destroy(batch_chunk);
    }
    if (batch_chunk.tokens_image) |ti| {
        const b0_f32 = &ti.batch_f32;
        // copy all entries from other chunks into the first chunk's batch_f32
        // note: skip first entry because it's already in batch_chunk
        for (batch.entries.items[1..]) |chunk| {
            mod.impl.ggmlAssert(chunk.tokens_image != null, "mtmd.cpp", 4621, "chunk->tokens_image");
            var b1_f32 = try chunk.tokens_image.?.batch_f32.clone();
            defer b1_f32.entries.deinit(std.heap.c_allocator);
            try b0_f32.entries.appendSlice(std.heap.c_allocator, b1_f32.entries.items);
        }
    } else if (batch_chunk.tokens_audio) |ta| {
        const b0_f32 = &ta.batch_f32;
        for (batch.entries.items[1..]) |chunk| {
            mod.impl.ggmlAssert(chunk.tokens_audio != null, "mtmd.cpp", 4633, "chunk->tokens_audio");
            var b1_f32 = try chunk.tokens_audio.?.batch_f32.clone();
            defer b1_f32.entries.deinit(std.heap.c_allocator);
            try b0_f32.entries.appendSlice(std.heap.c_allocator, b1_f32.entries.items);
        }
    } else {
        mod.impl.logErr("%s: unsupported chunk type\n", .{"mtmd_batch_encode_impl"});
        return 1;
    }

    mod.impl.logDbg("%s: encoding batch with %zu entries and total %zu tokens\n", .{ "mtmd_batch_encode_impl", batch.entries.items.len, mtmd_input_chunk_get_n_tokens(batch_chunk) });
    return encodeChunkImpl(batch.ctx, batch_chunk, &batch.output_embd);
}

/// Ports `mtmd_batch_encode` (mtmd.cpp:4653 @1579b0254), under the
/// context's compute lock.
pub fn mtmd_batch_encode(batch: *Batch) callconv(.c) i32 {
    batch.ctx.compute_mutex.lock();
    defer batch.ctx.compute_mutex.unlock();
    return batchEncodeImpl(batch) catch |e| {
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_batch_encode", whatOf(e) });
        return 1;
    };
}

/// Ports `mtmd_batch_get_output_embd` (mtmd.cpp:4663 @1579b0254).
pub fn mtmd_batch_get_output_embd(batch: *Batch, chunk: ?*const InputChunk) callconv(.c) ?[*]f32 {
    if (batch.output_embd.items.len == 0) {
        mod.impl.logErr("%s: batch has not been encoded yet\n", .{"mtmd_batch_get_output_embd"});
        return null;
    }
    var offset: usize = 0;
    const n_embd: usize = @bitCast(@as(isize, @intCast(batch.ctx.nEmbdOut() catch |e| mod.impl.abortUncaught("std::runtime_error", whatOf(e)))));
    for (batch.entries.items) |cc| {
        const offset_prev = offset;
        const n_tokens = mtmd_input_chunk_get_n_tokens(cc);
        offset +%= n_tokens *% n_embd;
        mod.impl.ggmlAssert(offset_prev < batch.output_embd.items.len, "mtmd.cpp", 4674, "offset_prev <  batch->output_embd.size()");
        mod.impl.ggmlAssert(offset <= batch.output_embd.items.len, "mtmd.cpp", 4675, "offset      <= batch->output_embd.size()");
        if (cc == chunk) return batch.output_embd.items.ptr + offset_prev;
    }
    return null; // not found
}

/// Ports `mtmd_decode_use_non_causal` (mtmd.cpp:4683 @1579b0254).
pub fn mtmd_decode_use_non_causal(ctx: *const Context, chunk: ?*const InputChunk) callconv(.c) bool {
    var proj_type = ctx.projTypeV();
    if (chunk != null and chunk.?.type == .audio) proj_type = ctx.projTypeA();
    return switch (proj_type) {
        .gemma4v => blk: {
            // E2B (n_embd = 1536) and E4B (n_embd = 2560) always use causal
            // note: use mmproj n_embd, because text model may not be provided (e.g. mtmd_get_memory_usage)
            const n_embd = mod.clip.nMmprojEmbd(ctx.ctx_v.?.model);
            break :blk n_embd != 1536 and n_embd != 2560;
        },
        .gemma4uv, .gemma3, .sensenova_u1, .deepseek4v => true,
        else => false,
    };
}

/// Ports `mtmd_decode_use_mrope` (mtmd.cpp:4706 @1579b0254).
pub fn mtmd_decode_use_mrope(ctx: *const Context) callconv(.c) bool {
    return ctx.pos_type == .mrope;
}

/// Ports `mtmd_support_vision` (mtmd.cpp:4710 @1579b0254).
pub fn mtmd_support_vision(ctx: *const Context) callconv(.c) bool {
    return ctx.ctx_v != null;
}

/// Ports `mtmd_support_audio` (mtmd.cpp:4714 @1579b0254).
pub fn mtmd_support_audio(ctx: *const Context) callconv(.c) bool {
    return ctx.ctx_a != null;
}

/// Ports `mtmd_get_audio_sample_rate` (mtmd.cpp:4718 @1579b0254).
pub fn mtmd_get_audio_sample_rate(ctx: *const Context) callconv(.c) c_int {
    const a = ctx.ctx_a orelse return -1;
    return a.model.hparams.audio_sample_rate;
}

/// Ports `mtmd_video_template` (mtmd.h:62 @1579b0254): how the frames and timestamps of a
/// video are laid out in the prompt.
pub const VideoTemplate = enum(c_int) {
    default, // "Video:" prefix, then a "[XmY.YYs]" timestamp every N ms
    lfm3, // "<X.X seconds>" before every group of 2 frames
    lfm3_omni, // same as LFM3, then the soundtrack of each group, as an audio bitmap after its frames
    qwen3vl, // "<X.X seconds>" before every group of 2 frames, no markers around the whole video
    _,
};

/// Ports `mtmd_video_config` (mtmd.h:169 @1579b0254): the recommended video input for
/// the current model, given the source video. Fields set to 0 mean "no
/// preference, use the caller's default".
pub const VideoConfig = extern struct {
    tmpl: VideoTemplate,
    fps: f32, // frame sampling rate
    n_frames: i32, // number of frames to sample
    frame_width: i32, // size to resize the frames to
    frame_height: i32,
};

/// Ports `mtmd_video_config_init` (mtmd.cpp:4725 @1579b0254), declared in
/// `mtmd-internal.h`: `mtmd_get_video_config()` for a given template, without
/// a context.
pub fn videoConfigInit(tmpl: VideoTemplate, preproc: ?*const mod.image.Preprocessor, src_width: i32, src_height: i32, src_n_frames: i32, src_fps: f32) VideoConfig {
    var cfg: VideoConfig = .{ .tmpl = tmpl, .fps = 0.0, .n_frames = 0, .frame_width = 0, .frame_height = 0 };
    if (tmpl == .default) return cfg;

    // matches Qwen3VLVideoProcessor and Lfm3VlVideoProcessor: 2 fps sampling with a [4, 768] frame clamp
    // LFM3-Omni samples at most 384 frames and hears the soundtrack
    cfg.fps = 2.0;
    if (src_n_frames <= 0 or src_fps <= 0.0) return cfg;

    const n_f: f64 = @as(f64, @floatFromInt(src_n_frames)) / @as(f64, src_fps) * @as(f64, cfg.fps);
    var n: i32 = @intFromFloat(n_f);
    n = std.math.clamp(n, 4, if (tmpl == .lfm3_omni) @as(i32, 384) else 768);
    n = @min(n, src_n_frames);
    cfg.n_frames = n;

    var size: mod.impl.ImageSize = .{ .width = 0, .height = 0 };
    if (preproc != null and preproc.?.getVideoFrameSize(n, src_width, src_height, &size)) {
        cfg.frame_width = size.width;
        cfg.frame_height = size.height;
    }
    return cfg;
}

/// Ports `mtmd_get_video_config` (mtmd.cpp:4753 @1579b0254): `src_n_frames` and
/// `src_fps` can be <= 0 if unknown.
pub fn mtmd_get_video_config(ctx: *const Context, src_width: i32, src_height: i32, src_n_frames: i32, src_fps: f32) callconv(.c) VideoConfig {
    var tmpl: VideoTemplate = .default;
    switch (if (ctx.ctx_v) |v| v.model.proj_type else mod.names.ProjectorType.unknown) {
        .lfm3vl => tmpl = if (ctx.videoHasSoundtrack()) .lfm3_omni else .lfm3,
        .qwen3vl => tmpl = .qwen3vl,
        else => {},
    }
    return videoConfigInit(tmpl, if (ctx.image_preproc) |*p| p else null, src_width, src_height, src_n_frames, src_fps);
}

/// Ports `mtmd_get_marker` (mtmd.cpp:4770 @1579b0254).
pub fn mtmd_get_marker(ctx: *const Context) callconv(.c) [*:0]const u8 {
    return ctx.media_marker.cStr();
}

// -----------------------------------------------------------------------------
// public API functions: mtmd_bitmap

fn oom() noreturn {
    mod.impl.abortUncaught("std::bad_alloc", "std::bad_alloc");
}

/// Ports `mtmd_bitmap_init` (mtmd.cpp:4780 @1579b0254).
pub fn mtmd_bitmap_init(nx: u32, ny: u32, data: ?[*]const u8) callconv(.c) *Bitmap {
    return Bitmap.createImage(data, nx, ny) catch oom();
}

/// Ports `mtmd_bitmap_init_from_audio` (mtmd.cpp:4787 @1579b0254). The
/// count is truncated to the bitmap's `uint32_t` as the C++'s constructor
/// truncates it.
pub fn mtmd_bitmap_init_from_audio(n_samples: usize, data: ?[*]const f32) callconv(.c) *Bitmap {
    const bitmap = Bitmap.createAudio(@ptrCast(data), @truncate(n_samples)) catch oom();
    mod.impl.ggmlAssert(bitmap.is_audio, "mtmd.cpp", 4790, "bitmap->is_audio");
    if (!bitmap.isPlaceholder()) {
        mod.impl.ggmlAssert(bitmap.data.items.len == n_samples *% @sizeOf(f32), "mtmd.cpp", 4792, "bitmap->get_ro_buf().size() == n_samples * sizeof(float)");
    }
    return bitmap;
}

/// Ports `mtmd_bitmap_get_nx` (mtmd.cpp:4797 @1579b0254).
pub fn mtmd_bitmap_get_nx(bitmap: *const Bitmap) callconv(.c) u32 {
    return bitmap.nx;
}

/// Ports `mtmd_bitmap_get_ny` (mtmd.cpp:4801 @1579b0254).
pub fn mtmd_bitmap_get_ny(bitmap: *const Bitmap) callconv(.c) u32 {
    return bitmap.ny;
}

/// Ports `mtmd_bitmap_get_data` (mtmd.cpp:4805 @1579b0254).
pub fn mtmd_bitmap_get_data(bitmap: *const Bitmap) callconv(.c) ?[*]const u8 {
    if (bitmap.isPlaceholder()) return null;
    return bitmap.data.items.ptr;
}

/// Ports `mtmd_bitmap_get_n_bytes` (mtmd.cpp:4812 @1579b0254).
pub fn mtmd_bitmap_get_n_bytes(bitmap: *const Bitmap) callconv(.c) usize {
    if (bitmap.isPlaceholder()) return 0;
    return bitmap.data.items.len;
}

/// Ports `mtmd_bitmap_is_audio` (mtmd.cpp:4819 @1579b0254).
pub fn mtmd_bitmap_is_audio(bitmap: *const Bitmap) callconv(.c) bool {
    return bitmap.is_audio;
}

/// Ports `mtmd_bitmap_is_voice` (mtmd.cpp:4823 @1579b0254).
pub fn mtmd_bitmap_is_voice(bitmap: *const Bitmap) callconv(.c) bool {
    return bitmap.is_voice;
}

/// Ports `mtmd_bitmap_get_id` (mtmd.cpp:4827 @1579b0254).
pub fn mtmd_bitmap_get_id(bitmap: *const Bitmap) callconv(.c) [*:0]const u8 {
    return bitmap.id.cStr();
}

/// Ports `mtmd_bitmap_set_id` (mtmd.cpp:4831 @1579b0254).
pub fn mtmd_bitmap_set_id(bitmap: *Bitmap, id: ?[*:0]const u8) callconv(.c) void {
    bitmap.id.set(if (id) |s| std.mem.span(s) else "") catch oom();
}

/// Ports `mtmd_bitmap_set_mergeable` (mtmd.cpp:4839 @1579b0254).
pub fn mtmd_bitmap_set_mergeable(bitmap: *Bitmap, mergeable: bool) callconv(.c) void {
    bitmap.mergeable = mergeable;
}

/// Ports `mtmd_bitmap_set_is_video` (mtmd.cpp:4843 @1579b0254). On a frame: video frames
/// must be both mergeable and is_video. On a lazy bitmap: the expanded chunks
/// are one video, wrapped by the model's video begin/end tokens.
pub fn mtmd_bitmap_set_is_video(bitmap: *Bitmap, is_video: bool) callconv(.c) void {
    bitmap.is_video = is_video;
}

/// Ports `mtmd_bitmap_set_transcript` (mtmd.cpp:4847 @1579b0254): the
/// transcript of an audio bitmap, which some TTS models use to clone the
/// speaker voice more closely (`--tts-speaker-text`); null clears it.
pub fn mtmd_bitmap_set_transcript(bitmap: *Bitmap, transcript: ?[*:0]const u8) callconv(.c) void {
    if (transcript) |t| {
        bitmap.transcript.set(std.mem.span(t)) catch oom();
    } else {
        bitmap.transcript.buf.clearRetainingCapacity();
    }
}

/// Ports `mtmd_bitmap_init_lazy` (mtmd.cpp:4855 @1579b0254).
pub fn mtmd_bitmap_init_lazy(ctx: ?*const Context, id: ?[*:0]const u8, user_data: ?*anyopaque, callback: LazyCallback) callconv(.c) *Bitmap {
    _ = ctx; // reserved for future use
    const bitmap = Bitmap.createImage(null, 0, 0) catch oom();
    bitmap.lazy_callback = callback;
    bitmap.lazy_user_data = user_data;
    mtmd_bitmap_set_id(bitmap, id);
    return bitmap;
}

/// Ports `mtmd_bitmap_free` (mtmd.cpp:4867 @1579b0254).
pub fn mtmd_bitmap_free(bitmap: ?*Bitmap) callconv(.c) void {
    if (bitmap) |b| b.destroy();
}

// -----------------------------------------------------------------------------
// mtmd_input_chunks

/// Ports `mtmd_input_chunks_init` (mtmd.cpp:4875 @1579b0254).
pub fn mtmd_input_chunks_init() callconv(.c) *InputChunks {
    const chunks = std.heap.c_allocator.create(InputChunks) catch oom();
    chunks.* = .{};
    return chunks;
}

/// Ports `mtmd_input_chunks_size` (mtmd.cpp:4879 @1579b0254).
pub fn mtmd_input_chunks_size(chunks: *const InputChunks) callconv(.c) usize {
    return chunks.entries.items.len;
}

/// Ports `mtmd_input_chunks_get` (mtmd.cpp:4883 @1579b0254).
pub fn mtmd_input_chunks_get(chunks: *const InputChunks, idx: usize) callconv(.c) ?*const InputChunk {
    if (idx >= chunks.entries.items.len) return null;
    return &chunks.entries.items[idx];
}

/// Ports `mtmd_input_chunks_free` (mtmd.cpp:4890 @1579b0254).
pub fn mtmd_input_chunks_free(chunks: ?*InputChunks) callconv(.c) void {
    if (chunks) |ch| {
        ch.deinit();
        std.heap.c_allocator.destroy(ch);
    }
}

// -----------------------------------------------------------------------------
// mtmd_input_chunk

/// Ports `mtmd_input_chunk_get_type` (mtmd.cpp:4898 @1579b0254).
pub fn mtmd_input_chunk_get_type(chunk: *const InputChunk) callconv(.c) ChunkType {
    return chunk.type;
}

/// Ports `mtmd_input_chunk_get_tokens_text` (mtmd.cpp:4902 @1579b0254).
pub fn mtmd_input_chunk_get_tokens_text(chunk: *const InputChunk, n_tokens_output: *usize) callconv(.c) ?[*]const llama.impl.llama_c.llama_token {
    if (chunk.type == .text) {
        n_tokens_output.* = chunk.tokens_text.items.len;
        return dataPtr(llama.impl.llama_c.llama_token, &chunk.tokens_text);
    }
    n_tokens_output.* = 0;
    return null;
}

/// Ports `mtmd_input_chunk_get_tokens_image` (mtmd.cpp:4911 @1579b0254).
pub fn mtmd_input_chunk_get_tokens_image(chunk: *const InputChunk) callconv(.c) ?*const ImageTokens {
    if (chunk.type == .image) return chunk.tokens_image;
    return null;
}

/// Ports `mtmd_input_chunk_get_n_tokens` (mtmd.cpp:4918 @1579b0254).
pub fn mtmd_input_chunk_get_n_tokens(chunk: *const InputChunk) callconv(.c) usize {
    return switch (chunk.type) {
        .text => chunk.tokens_text.items.len,
        .image => mtmd_image_tokens_get_n_tokens(chunk.tokens_image.?),
        .audio => chunk.tokens_audio.?.n_tokens,
        _ => mod.impl.abort("mtmd.cpp", 4926, "invalid chunk type"),
    };
}

/// Ports `mtmd_input_chunk_get_n_pos` (mtmd.cpp:4930 @1579b0254).
pub fn mtmd_input_chunk_get_n_pos(chunk: *const InputChunk) callconv(.c) llama.impl.llama_c.llama_pos {
    return switch (chunk.type) {
        .text => @truncate(@as(isize, @intCast(chunk.tokens_text.items.len))),
        .image => mtmd_image_tokens_get_n_pos(chunk.tokens_image.?),
        .audio => @bitCast(chunk.tokens_audio.?.n_tokens),
        _ => mod.impl.abort("mtmd.cpp", 4938, "invalid chunk type"),
    };
}

/// Ports `mtmd_input_chunk_get_id` (mtmd.cpp:4942 @1579b0254).
pub fn mtmd_input_chunk_get_id(chunk: *const InputChunk) callconv(.c) ?[*:0]const u8 {
    if (chunk.type == .image) return chunk.tokens_image.?.id.cStr();
    if (chunk.type == .audio) return chunk.tokens_audio.?.id.cStr();
    return null;
}

fn copyChunk(chunk: *const InputChunk) !*InputChunk {
    const copy = try std.heap.c_allocator.create(InputChunk);
    copy.* = .{ .type = chunk.type };
    errdefer {
        copy.deinit();
        std.heap.c_allocator.destroy(copy);
    }
    try copy.tokens_text.appendSlice(std.heap.c_allocator, chunk.tokens_text.items);
    // copy the image tokens
    if (chunk.tokens_image) |t| copy.tokens_image = try t.cloneAlloc();
    // copy the audio tokens
    if (chunk.tokens_audio) |t| copy.tokens_audio = try t.cloneAlloc();
    return copy;
}

/// Ports `mtmd_input_chunk_copy` (mtmd.cpp:4951 @1579b0254).
pub fn mtmd_input_chunk_copy(chunk: *const InputChunk) callconv(.c) *InputChunk {
    return copyChunk(chunk) catch oom();
}

/// Ports `mtmd_input_chunk_free` (mtmd.cpp:4971 @1579b0254).
pub fn mtmd_input_chunk_free(chunk: ?*InputChunk) callconv(.c) void {
    if (chunk) |ch| {
        ch.deinit();
        std.heap.c_allocator.destroy(ch);
    }
}

/// Ports `mtmd_input_chunk_save_impl` (mtmd.cpp:4978 @1579b0254): 0 on
/// success. The caller owns `out_buf`.
fn chunkSaveImpl(chunk: *const InputChunk, out_buf: *std.ArrayList(u8)) i32 {
    var ser = Ser.initWrite(serialization_version) catch |e| {
        mod.impl.logErr("%s: %s\n", .{ "mtmd_input_chunk_save_impl", whatOf(e) });
        return -1;
    };
    chunk.serialize(&ser) catch |e| {
        ser.deinit();
        mod.impl.logErr("%s: %s\n", .{ "mtmd_input_chunk_save_impl", whatOf(e) });
        return -1;
    };
    moveList(u8, out_buf, &ser.data);
    return 0;
}

/// Ports `mtmd_input_chunk_get_placeholder` (mtmd.cpp:4990 @1579b0254):
/// the chunk without its image or audio data.
pub fn mtmd_input_chunk_get_placeholder(chunk: *const InputChunk) callconv(.c) ?*InputChunk {
    // this is hacky, but still faster than copy the whole batch data
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.heap.c_allocator);
    if (chunkSaveImpl(chunk, &buf) != 0) return null;
    return mtmd_input_chunk_load(buf.items.ptr, buf.items.len);
}

/// Ports `mtmd_input_chunk_save` (mtmd.cpp:4999 @1579b0254).
pub fn mtmd_input_chunk_save(chunk: *const InputChunk, out_buf: ?[*]u8, out_len: usize, expected_out_len: ?*usize) callconv(.c) i32 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.heap.c_allocator);
    if (chunkSaveImpl(chunk, &buf) != 0) return -1;
    if (expected_out_len) |p| p.* = buf.items.len;
    // caller is only querying the required size
    const dst = out_buf orelse return 0;
    if (out_len < buf.items.len) {
        mod.impl.logErr("%s: out_buf is too small, need %zu bytes, got %zu\n", .{ "mtmd_input_chunk_save", buf.items.len, out_len });
        return -1;
    }
    @memcpy(dst[0..buf.items.len], buf.items);
    return 0;
}

/// Ports `mtmd_input_chunk_load` (mtmd.cpp:5019 @1579b0254).
pub fn mtmd_input_chunk_load(buf: ?[*]const u8, len: usize) callconv(.c) ?*InputChunk {
    return chunkLoad(if (len == 0) &.{} else buf.?[0..len]) catch |e| {
        mod.impl.logErr("%s: %s\n", .{ "mtmd_input_chunk_load", whatOf(e) });
        return null;
    };
}

fn chunkLoad(buf: []const u8) mod.clip.Error!*InputChunk {
    var ser = try Ser.initRead(serialization_version, buf);
    defer ser.deinit();
    const chunk = try std.heap.c_allocator.create(InputChunk);
    chunk.* = .{};
    errdefer {
        chunk.deinit();
        std.heap.c_allocator.destroy(chunk);
    }
    try chunk.deserialize(&ser);
    return chunk;
}

// -----------------------------------------------------------------------------
// mtmd_image_tokens

/// Ports `mtmd_image_tokens_get_n_tokens` (mtmd.cpp:5033 @1579b0254).
pub fn mtmd_image_tokens_get_n_tokens(image_tokens: *const ImageTokens) callconv(.c) usize {
    return image_tokens.nTokens();
}

/// Ports `mtmd_image_tokens_get_nx` (mtmd.cpp:5037 @1579b0254).
pub fn mtmd_image_tokens_get_nx(image_tokens: *const ImageTokens) callconv(.c) usize {
    return image_tokens.nx;
}

/// Ports `mtmd_image_tokens_get_ny` (mtmd.cpp:5041 @1579b0254).
pub fn mtmd_image_tokens_get_ny(image_tokens: *const ImageTokens) callconv(.c) usize {
    return image_tokens.ny;
}

/// Ports `mtmd_canvas_scale` (mtmd.cpp:5046 @1579b0254): a tile coordinate
/// mapped onto the canvas as the reference maps it,
/// `round(linspace(0, canvas - 1, grid))`, with `round()` breaking ties to
/// even.
fn canvasScale(coord: u32, grid: u32, canvas: u32) u32 {
    if (grid <= 1 or canvas <= 1) return 0;
    const v = @as(f64, @floatFromInt(coord)) * @as(f64, @floatFromInt(canvas - 1)) / @as(f64, @floatFromInt(grid - 1));
    const r: u32 = @intFromFloat(stdlib.libm.nearbyint(v));
    return @min(r, canvas - 1);
}

/// Ports `mtmd_canvas_decoder_pos` (mtmd.cpp:5057 @1579b0254): for
/// `.canvas`, every tile shares the `<image>` token before the chunk as
/// origin; the overview is stretched over the whole canvas, each slice
/// fills its own cell, and the time component is the origin, in slot z. A
/// tile takes one position in slot t (the KV cache position), the
/// separators after it take one position each.
fn canvasDecoderPos(image_tokens: *const ImageTokens, pos_0: llama.impl.llama_c.llama_pos, i_in: usize) DecoderPos {
    const entries = image_tokens.batch_f32.entries.items;
    const grid = entries[0].anyres;
    const nx = image_tokens.nx;
    const ny = image_tokens.ny;
    const gx: u32 = @bitCast(grid.grid_x);
    const gy: u32 = @bitCast(grid.grid_y);
    const canvas_w: u32 = if (grid.isTiled()) gx *% nx else nx;
    const canvas_h: u32 = if (grid.isTiled()) gy *% ny else ny;
    const base: u32 = @bitCast(pos_0 -% 1);

    var i = i_in;
    var pos: DecoderPos = undefined;
    var t: u32 = @bitCast(pos_0);
    for (entries, 0..) |*e, k| {
        const g = image_tokens.canvasTileGrid(k);
        const gw = g[0];
        const gh = g[1];
        if (i < @as(usize, gw *% gh)) {
            const row: u32 = @truncate(i / gw);
            const col: u32 = @truncate(i % gw);
            var h: u32 = undefined;
            var w: u32 = undefined;
            if (k == 0) {
                h = canvasScale(row, gh, canvas_h);
                w = canvasScale(col, gw, canvas_w);
            } else {
                const s: u32 = @truncate(k - 1);
                h = (s / gx) *% ny +% row;
                w = (s % gx) *% nx +% col;
            }
            pos.t = t;
            pos.x = base +% w;
            pos.y = base +% h;
            pos.z = base;
            return pos;
        }
        i -= gw *% gh;

        const n_sep = mod.impl.suffixRows(e.suffix_type).len;
        if (i < n_sep) {
            const p: u32 = @truncate(@as(usize, t) +% 1 +% i);
            pos = .{ .t = p, .x = p, .y = p, .z = p };
            return pos;
        }
        i -= n_sep;
        t = @truncate(@as(usize, t) +% 1 +% n_sep);
    }
    mod.impl.abort("mtmd.cpp", 5103, "token index out of range");
}

/// Ports `mtmd_image_tokens_get_decoder_pos` (mtmd.cpp:5106 @1579b0254).
/// The arithmetic is the C++'s: `llama_pos + size_t` in `size_t`,
/// truncated into each `uint32_t`.
pub fn mtmd_image_tokens_get_decoder_pos(image_tokens: *const ImageTokens, pos_0: llama.impl.llama_c.llama_pos, i: usize) callconv(.c) DecoderPos {
    var pos: DecoderPos = undefined;
    const p0: usize = @bitCast(@as(isize, pos_0));
    const p0u: u32 = @bitCast(pos_0);
    switch (image_tokens.pos) {
        .mrope => {
            pos.t = p0u;
            pos.x = @truncate(p0 +% (i % image_tokens.nx));
            pos.y = @truncate(p0 +% (i / image_tokens.nx));
            pos.z = 0; // unused for now
        },
        .normal => {
            const v: u32 = @truncate(p0 +% i);
            pos = .{ .t = v, .x = v, .y = v, .z = v };
        },
        .sensenova_u1 => {
            pos.t = p0u;
            pos.x = @truncate(i % image_tokens.nx);
            pos.y = @truncate(i / image_tokens.nx);
            pos.z = 0;
        },
        .hunyuanvl => {
            // HunyuanVL layout: [BOI] [row0 tokens + newline] ... [row(ny-1) tokens + newline] [EOI]
            // Total = 1 + ny*(nx+1) + 1. BOI and EOI use sequential positions in every dim;
            // content and row-newline tokens use (row, col) with XD-RoPE dim-3 = image_idx.
            const nx = image_tokens.nx;
            const n_total = image_tokens.nTokens();
            const v: u32 = @truncate(p0 +% i);
            if (i == 0) {
                // BOI
                pos = .{ .t = v, .x = v, .y = v, .z = v };
            } else if (i == @as(usize, n_total -% 1)) {
                // EOI
                pos = .{ .t = v, .x = v, .y = v, .z = v };
            } else {
                // content token at (row, col), or the trailing newline of a row (col == nx)
                //   section 0 = sequential, section 1 = w(col), section 2 = h(row), section 3 = image_count.
                // set_position_mrope_2d writes .y -> section 1 and .x -> section 2
                const offset: u32 = @as(u32, @truncate(i)) -% 1;
                const row = offset / (nx +% 1);
                const col = offset % (nx +% 1);
                pos.t = v;
                pos.x = row;
                pos.y = col;
                pos.z = image_tokens.image_idx;
            }
        },
        .canvas => pos = canvasDecoderPos(image_tokens, pos_0, i),
        _ => mod.impl.abort("mtmd.cpp", 5167, "invalid position type"),
    }
    return pos;
}

/// Ports `mtmd_image_tokens_get_id` (mtmd.cpp:5172 @1579b0254).
pub fn mtmd_image_tokens_get_id(image_tokens: *const ImageTokens) callconv(.c) [*:0]const u8 {
    return image_tokens.id.cStr();
}

/// Ports `mtmd_image_tokens_get_n_pos` (mtmd.cpp:5176 @1579b0254).
pub fn mtmd_image_tokens_get_n_pos(image_tokens: *const ImageTokens) callconv(.c) llama.impl.llama_c.llama_pos {
    return switch (image_tokens.pos) {
        .mrope => @bitCast(@max(image_tokens.nx, image_tokens.ny)),
        .normal => @bitCast(image_tokens.nTokens()),
        .sensenova_u1 => 1,
        // HunyuanVL: the sequential (dim-0) position advances by the full token count
        // (includes BOI/EOI and row newline tokens), not by max(nx, ny)
        .hunyuanvl => @bitCast(image_tokens.nTokens()),
        .canvas => blk: {
            // one position per tile, plus one per separator
            var n_pos: llama.impl.llama_c.llama_pos = 0;
            for (image_tokens.batch_f32.entries.items) |*entry| {
                n_pos +%= 1 +% @as(llama.impl.llama_c.llama_pos, @intCast(mod.impl.suffixRows(entry.suffix_type).len));
            }
            break :blk n_pos;
        },
        _ => mod.impl.abort("mtmd.cpp", 5198, "invalid position type"),
    };
}

// -----------------------------------------------------------------------------
// test function

/// Ports `mtmd_test_create_input_chunks` (mtmd.cpp:5204 @1579b0254).
pub fn mtmd_test_create_input_chunks() callconv(.c) ?*InputChunks {
    const chunks = mtmd_input_chunks_init();

    // create a text chunk
    var chunk_text: InputChunk = .{ .type = .text };
    chunk_text.tokens_text.appendSlice(std.heap.c_allocator, &.{ 1, 2, 3, 4, 5 }) catch oom();
    chunks.entries.append(std.heap.c_allocator, chunk_text) catch oom();

    // create an image chunk
    const image_tokens = std.heap.c_allocator.create(ImageTokens) catch oom();
    image_tokens.* = .{ .nx = 4, .ny = 4 };
    image_tokens.batch_f32.entries.appendNTimes(std.heap.c_allocator, .{}, 16) catch oom();
    image_tokens.id.set("image_1") catch oom();
    chunks.entries.append(std.heap.c_allocator, .{ .type = .image, .tokens_image = image_tokens }) catch oom();

    return chunks;
}

/// Ports `mtmd_log_set` (mtmd.cpp:5239 @1579b0254).
pub fn mtmd_log_set(log_callback: llama.impl.llama_c.ggml_log_callback, user_data: ?*anyopaque) callconv(.c) void {
    mod.impl.g_logger_state.log_callback = log_callback orelse mod.impl.logCallbackDefault;
    mod.impl.g_logger_state.log_callback_user_data = user_data;
}

/// Ports `mtmd_get_cap_from_file` (mtmd.cpp:5244 @1579b0254).
pub fn mtmd_get_cap_from_file(fname: [*:0]const u8) callconv(.c) Caps {
    const tmp = mod.clip.modelGetCaps(std.mem.span(fname)) catch |e| {
        mod.impl.logErr("%s: failed to get capabilities from file '%s': %s\n", .{ "mtmd_get_cap_from_file", fname, whatOf(e) });
        return .{ .inp_vision = false, .inp_audio = false, .gen_audio = false };
    };
    return .{ .inp_audio = tmp.has_audio, .inp_vision = tmp.has_vision, .gen_audio = tmp.has_gen_audio };
}

fn stubLogCallback(level: llama.impl.llama_c.enum_ggml_log_level, text: [*c]const u8, user_data: ?*anyopaque) callconv(.c) void {
    _ = level;
    _ = text;
    _ = user_data;
    // do nothing
}

/// Ports `mtmd_memory_usage` (mtmd.h:625 @1579b0254): what
/// `mtmd_get_memory_usage` measured. The caller owns it and calls `deinit`.
pub const MemoryUsage = struct {
    backend_mem_usage: mod.model.DevSizeMap = .{},
    /// for models that use non-causal attention, max_tokens must not exceed n_ubatch of llama_context
    image_max_tokens: c_int,
    use_non_causal: bool,

    pub fn deinit(self: *MemoryUsage) void {
        self.backend_mem_usage.deinit();
    }
};

/// Ports `mtmd_get_memory_usage` (mtmd.cpp:5369 @1579b0254): weights and
/// compute per device, measured without allocating, and the
/// image token budget and whether the model decodes images non-causally.
/// The C++ returns a struct holding a `std::map` and has C++ linkage, so
/// this is for Zig callers only; the caller owns the result, `{{}, -1,
/// false}` on failure.
pub fn getMemoryUsage(mmproj_fname: [*:0]const u8, ctx_params_in: ContextParams) MemoryUsage {
    var ctx_params = ctx_params_in;
    const saved_log_callback = mod.impl.g_logger_state.log_callback;
    const saved_log_user_data = mod.impl.g_logger_state.log_callback_user_data;

    ctx_params.progress_callback = null;

    mtmd_log_set(stubLogCallback, null); // suppress logging
    const ctx = Context.create(mmproj_fname, null, &ctx_params, true) catch |e| {
        mtmd_log_set(saved_log_callback, saved_log_user_data); // restore log callback
        mod.impl.logErr("%s: error: %s\n", .{ "mtmd_get_memory_usage", whatOf(e) });
        return .{ .image_max_tokens = -1, .use_non_causal = false };
    };
    defer ctx.destroy();
    mtmd_log_set(saved_log_callback, saved_log_user_data); // restore log callback
    // compute buffers are shared, weights are per model
    var total_mem = ctx.backends.?.getMemCompute() catch oom();
    for ([_]?*mod.model.Model{ ctx.models.v, ctx.models.a, ctx.models.gen_a }) |mm| {
        if (mm) |m| {
            for (m.mem_weights.items.items) |e| total_mem.add(e.dev, e.size) catch oom();
        }
    }
    return .{
        .backend_mem_usage = total_mem,
        .image_max_tokens = if (ctx.ctx_v) |v| mod.clip.imageMaxTokens(v.model) else -1,
        .use_non_causal = if (ctx.ctx_v != null) mtmd_decode_use_non_causal(ctx, null) else false,
    };
}

// -----------------------------------------------------------------------------
// realtime audio input

/// `std::vector::erase(begin, begin + n)`.
fn eraseFront(list: *std.ArrayList(f32), n: usize) void {
    const rest = list.items.len - n;
    std.mem.copyForwards(f32, list.items[0..rest], list.items[n..]);
    list.shrinkRetainingCapacity(rest);
}

/// Ports `mtmd_audio_stream_params` (mtmd.h:417 @1579b0254).
pub const AudioStreamParams = extern struct {
    step_ms: i32, // audio encoded per encoder call, rounded up to the model step (default: 320)

    // tokens that open the stream, they go out with the first rows (default: none)
    // with the prompt of its "asr" chat template, LFM3-Audio transcribes live
    prompt: ?[*]const llama.impl.llama_c.llama_token,
    n_prompt: usize,
};

/// Ports `mtmd_audio_stream_voxtral_rt` (mtmd.cpp:5452 @1579b0254): Voxtral
/// Realtime, a row is an audio embedding plus the embedding of the previous
/// token.
const StreamVoxtralRt = struct {
    enc_state: ?*mod.clip.EncState = null,

    n_fft: c_int = 0,
    n_frames_max: c_int = 0, // encoder frames per encode() call
    n_right_pad: c_int = 0, // silence tokens added by flush()
    log_mel_max: f32 = 0.0, // global_log_mel_max in params.json

    prefix: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // text tokens paired with the first rows

    cache: mod.audio.Cache = .{},

    mel_ctx: std.ArrayList(f32) = .empty, // last 2 mel frames, the left context of the conv stem
    tok_embd: std.ArrayList(f32) = .empty,

    fn deinit(self: *StreamVoxtralRt) void {
        if (self.enc_state) |es| es.destroy();
        self.prefix.deinit(std.heap.c_allocator);
        self.cache.deinit();
        self.mel_ctx.deinit(std.heap.c_allocator);
        self.tok_embd.deinit(std.heap.c_allocator);
    }
};

/// Ports `mtmd_audio_stream_lfm3a` (mtmd.cpp:5479 @1579b0254): LFM3-Audio, the rows
/// are plain audio embeddings of a chat turn, the model answers after the
/// audio. Live ASR (with a prompt), trained layout:
/// `<prompt> [A x 12] text<|text_end|> ... [A x r] <|mixed_end|> text<|text_end|>`.
/// Training samples are max 30 s: restart the sequence at a silent chunk after
/// 15 s, always after 30 s; the encoder keeps its state.
const StreamLfm3a = struct {
    win: c_int = 0, // samples per mel frame
    enc_state: ?*mod.clip.EncState = null,

    prompt: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // empty: the rows of a chat turn
    tok_text_end: llama.impl.llama_c.llama_token = token_null,
    tok_mixed_end: llama.impl.llama_c.llama_token = token_null,
    soft_seq_rows: i64 = 0,
    max_seq_rows: i64 = 0,

    started: bool = false,
    done: bool = false, // the text of the final chunk is complete
    in_chunk: bool = false, // the text of the last chunk is being sampled
    final_chunk: bool = false,
    chunk_has_text: bool = false,
    n_chunk_text: i32 = 0,
    n_chunk_rows: i64 = 0,
    n_seq_rows: i64 = 0, // audio rows since the sequence started
    closing: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // the tokens that close the last chunk, they go in before the next one
    tok_embd: std.ArrayList(f32) = .empty,
    // the audio markers of the model (LFM3-Omni), as rows around the audio
    beg_rows: std.ArrayList(f32) = .empty,
    end_rows: std.ArrayList(f32) = .empty,
    beg_done: bool = false,
    end_done: bool = false,

    // live ASR
    const chunk_rows: i64 = 12;
    const max_chunk_tokens: i32 = 48; // text tokens per chunk, then the chunk is closed
    const max_final_tokens: i32 = 96;

    fn deinit(self: *StreamLfm3a) void {
        if (self.enc_state) |es| es.destroy();
        self.prompt.deinit(std.heap.c_allocator);
        self.closing.deinit(std.heap.c_allocator);
        self.tok_embd.deinit(std.heap.c_allocator);
        self.beg_rows.deinit(std.heap.c_allocator);
        self.end_rows.deinit(std.heap.c_allocator);
    }
};

/// Ports `mtmd_audio_stream_moshi` (mtmd.cpp:5525 @1579b0254): the Moshi
/// family (e.g. Hibiki), full duplex, one row per 80 ms frame of input
/// audio. A row is the embeddings of the input codes (the acoustic ones lag
/// by `acoustic_delay` frames) plus the text token sampled from the previous
/// row; the codes the model generates are added by the caller, see the moshi
/// pipeline of `helper_gen.zig`.
const StreamMoshi = struct {
    /// `acoustic_delay` (mtmd.cpp:5526 @1579b0254).
    const acoustic_delay = 2;
    /// `n_frames_max` (mtmd.cpp:5527 @1579b0254): frames per encoder call.
    const n_frames_max = 4;

    enc_state: ?*mod.clip.EncState = null,

    n_q: c_int = 0,
    tok_text_start: llama.impl.llama_c.llama_token = token_null,

    codes_embd: std.ArrayList(f32) = .empty, // n_q rows per encoded frame, from frame codes_off
    codes_off: i64 = 0,
    n_frames_enc: i64 = 0,
    init_embd: std.ArrayList(f32) = .empty, // n_q rows of the initial codes
    tok_embd: std.ArrayList(f32) = .empty,

    fn deinit(self: *StreamMoshi) void {
        if (self.enc_state) |es| es.destroy();
        self.codes_embd.deinit(std.heap.c_allocator);
        self.init_embd.deinit(std.heap.c_allocator);
        self.tok_embd.deinit(std.heap.c_allocator);
    }
};

/// Ports `mtmd_audio_stream_gemma4a` (mtmd.cpp:5553 @1579b0254): Gemma 4,
/// whose audio encoder is causal; the rows are plain audio embeddings of a
/// chat turn, segment by 30 s segment, each from a zero encoder state.
const StreamGemma4a = struct {
    enc_state: ?*mod.clip.EncState = null,

    n_fft: c_int = 0,
    win: c_int = 0,
    pad_left: c_int = 0,
    seg_len: i64 = 0,
    seg_start: i64 = 0, // first sample of the current segment, n_frames counts its frames

    beg_rows: std.ArrayList(f32) = .empty,
    end_rows: std.ArrayList(f32) = .empty,
    beg_done: bool = false,
    end_done: bool = false,

    fn deinit(self: *StreamGemma4a) void {
        if (self.enc_state) |es| es.destroy();
        self.beg_rows.deinit(std.heap.c_allocator);
        self.end_rows.deinit(std.heap.c_allocator);
    }
};

/// Ports `mtmd_audio_stream_higgs_audio` (mtmd.cpp:5582 @1579b0254): Higgs
/// Audio, each 4 s chunk is encoded on its own, so a chunk goes out once it
/// is complete; a flush encodes the partial chunk as a chunk of its own (the
/// reference also cuts chunks at VAD boundaries).
const StreamHiggsAudio = struct {
    chunk_len: i64 = 0, // samples per complete chunk

    beg_rows: std.ArrayList(f32) = .empty,
    end_rows: std.ArrayList(f32) = .empty,
    beg_done: bool = false,
    end_done: bool = false,

    fn deinit(self: *StreamHiggsAudio) void {
        self.beg_rows.deinit(std.heap.c_allocator);
        self.end_rows.deinit(std.heap.c_allocator);
    }
};

/// Ports `mtmd_audio_stream_vibevoice_asr` (mtmd.cpp:5600 @1579b0254):
/// VibeVoice-ASR, whose encoder is causal: its convs keep their left context
/// in the state. The reference scales the whole clip to -25 dBFS; here the
/// gain comes from the audio pushed so far (see `audio.vibevoiceGain`).
const StreamVibevoiceAsr = struct {
    enc_state: ?*mod.clip.EncState = null,

    n_step: i64 = 0, // samples per encoder call
    n_step_max: i64 = 0, // largest call, the warmup size
    n_stat: i64 = 0, // pushed samples counted in sum_sq and peak
    sum_sq: f64 = 0.0,
    peak: f64 = 0.0,

    beg_rows: std.ArrayList(f32) = .empty,
    end_rows: std.ArrayList(f32) = .empty,
    beg_done: bool = false,
    end_done: bool = false,

    fn deinit(self: *StreamVibevoiceAsr) void {
        if (self.enc_state) |es| es.destroy();
        self.beg_rows.deinit(std.heap.c_allocator);
        self.end_rows.deinit(std.heap.c_allocator);
    }
};

/// Ports `mtmd_audio_stream` (mtmd.cpp:5407 @1579b0254): the model-independent
/// part of a stream; the C++'s three subclasses are the arms of `model`.
pub const AudioStream = struct {
    ctx: *Context,
    ctx_clip: *mod.clip.Ctx,

    // model constants
    n_mel: c_int = 0,
    hop: c_int = 0,
    n_embd: c_int = 0, // decoder embedding size
    frames_per_tok: c_int = 0, // mel frames per decoder row
    samples_per_tok: c_int = 0,
    n_step_mel: c_int = 0, // mel frames per encoder call

    // samples not yet turned into mel frames, buf[0] is at absolute index buf_pos
    buf: std.ArrayList(f32) = .empty,
    buf_pos: i64 = 0,
    n_samples: i64 = 0, // total samples pushed, including padding
    n_frames: i64 = 0, // mel frames computed so far

    mel: std.ArrayList(f32) = .empty, // pending mel frames, frame-major
    embd: std.ArrayList(f32) = .empty, // pending audio embeddings
    embd_off: usize = 0, // rows of embd already consumed
    out: std.ArrayList(f32) = .empty, // rows of the last step

    n_rows: i64 = 0, // rows produced so far
    n_rows_done: i64 = 0, // audio rows whose text has been sampled, see mtmd_audio_stream_get_n_rows()
    n_rows_flushed: i64 = 0, // audio rows up to the end of the last flush
    pending_flush: bool = false,
    ended: bool = false,
    seq_start: bool = false, // the rows of the last step start a new sequence

    model: union(enum) {
        voxtral_rt: StreamVoxtralRt,
        lfm3a: StreamLfm3a,
        gemma4a: StreamGemma4a,
        higgs_audio: StreamHiggsAudio,
        vibevoice_asr: StreamVibevoiceAsr,
        moshi: StreamMoshi,
    },

    fn destroy(self: *AudioStream) void {
        switch (self.model) {
            inline else => |*m| m.deinit(),
        }
        self.buf.deinit(std.heap.c_allocator);
        self.mel.deinit(std.heap.c_allocator);
        self.embd.deinit(std.heap.c_allocator);
        self.out.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `add_silence` (mtmd.cpp:5445 @1579b0254).
    fn addSilence(self: *AudioStream, n: i64) mod.clip.Error!void {
        try self.buf.appendNTimes(std.heap.c_allocator, 0.0, @intCast(n));
        self.n_samples += n;
    }

    /// `int(embd.size() / n_embd) - embd_off`: the rows not consumed yet.
    fn nAvail(self: *const AudioStream) i64 {
        return @as(i64, @intCast(self.embd.items.len / @as(usize, @intCast(self.n_embd)))) - @as(i64, @intCast(self.embd_off));
    }

    /// `n_avail` rows, dropping the consumed ones once in a while.
    fn dropConsumed(self: *AudioStream) void {
        if (self.embd_off >= 1024) {
            eraseFront(&self.embd, self.embd_off * @as(usize, @intCast(self.n_embd)));
            self.embd_off = 0;
        }
    }

    /// One encoder call's batch, and its result appended to `embd`.
    fn encodeMel(self: *AudioStream, data: []const f32, nx: c_int, n_out: usize, enc_state: ?*mod.clip.EncState, comptime func: [*:0]const u8) mod.clip.Error!bool {
        var img: mod.impl.ImageF32 = .{};
        errdefer img.deinit();
        try img.setSize(.{ .width = nx, .height = self.n_mel }, false, true);
        try img.cpyBuf(data);

        var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
        defer batch.deinit();
        try batch.entries.append(std.heap.c_allocator, img);

        var res: std.ArrayList(f32) = .empty;
        defer res.deinit(std.heap.c_allocator);
        try resizeZero(f32, &res, @as(usize, @intCast(self.n_embd)) * n_out);
        var params: mod.clip.EncodeParams = .{
            .n_threads = self.ctx.n_threads,
            .imgs = &batch,
            .out_embd = &res,
            .enc_state = enc_state,
        };
        if (!try mod.clip.encode(self.ctx_clip, &params)) {
            mod.impl.logErr("%s: failed to encode audio\n", .{func});
            return false;
        }
        try self.embd.appendSlice(std.heap.c_allocator, res.items);
        return true;
    }

    // ---- Moshi ----

    /// Ports `init` (mtmd.cpp:6611 @1579b0254), a member of `mtmd_audio_stream_moshi`.
    fn moshiInit(self: *AudioStream, params: *const AudioStreamParams) mod.clip.Error!bool {
        const m = &self.model.moshi;
        const func = "init";
        if (params.n_prompt > 0) {
            mod.impl.logErr("%s: moshi takes no prompt\n", .{func});
            return false;
        }
        m.n_q = @intCast(mod.graph.ne(self.ctx_clip.model.mm_a_code_embd, 2));
        self.samples_per_tok = mod.models.moshi.n_samples_per_frame;

        const name = "<|text_start|>";
        var toks: [4]llama.impl.llama_c.llama_token = undefined;
        if (llama.api.vocab.llama_tokenize(self.ctx.vocab, name, name.len, &toks, toks.len, false, true) != 1) {
            mod.impl.logErr("%s: cannot find the %s token\n", .{ func, name });
            return false;
        }
        m.tok_text_start = toks[0];

        m.enc_state = try mod.clip.encStateInit(self.ctx_clip, 0);
        return m.enc_state != null;
    }

    /// Ports `flush` (mtmd.cpp:6631 @1579b0254), a member of `mtmd_audio_stream_moshi`.
    fn moshiFlush(self: *AudioStream, end: bool) mod.clip.Error!i32 {
        // pad to a whole frame
        const n_align = @rem(self.samples_per_tok - @rem(self.n_samples, self.samples_per_tok), self.samples_per_tok);
        try self.addSilence(n_align);
        self.n_rows_flushed = @divTrunc(self.n_samples, self.samples_per_tok);
        self.ended = end;
        return 0;
    }

    /// Ports `encode` (mtmd.cpp:6641 @1579b0254), a member of
    /// `mtmd_audio_stream_moshi`: the whole frames of buf, `n_frames_max`
    /// per call.
    fn moshiEncode(self: *AudioStream) mod.clip.Error!bool {
        const m = &self.model.moshi;
        const n_embd: usize = @intCast(self.n_embd);
        const n_q: usize = @intCast(m.n_q);
        while (true) {
            const n: i64 = @min(@divTrunc(@as(i64, @intCast(self.buf.items.len)), self.samples_per_tok), StreamMoshi.n_frames_max);
            if (n <= 0) return true;
            const n_in: usize = @intCast(n * self.samples_per_tok);

            var img: mod.impl.ImageF32 = .{};
            errdefer img.deinit();
            try img.setSize(.{ .width = @intCast(n_in), .height = 1 }, false, true);
            try img.cpyBuf(self.buf.items[0..n_in]);
            var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
            defer batch.deinit();
            try batch.entries.append(std.heap.c_allocator, img);

            var res: std.ArrayList(f32) = .empty;
            defer res.deinit(std.heap.c_allocator);
            try resizeZero(f32, &res, n_embd * n_q * @as(usize, @intCast(n + 1)));
            var params: mod.clip.EncodeParams = .{
                .n_threads = self.ctx.n_threads,
                .imgs = &batch,
                .out_embd = &res,
                .enc_state = m.enc_state,
            };
            if (!try mod.clip.encode(self.ctx_clip, &params)) {
                mod.impl.logErr("%s: failed to encode audio\n", .{"encode"});
                return false;
            }
            const n_codes = n_embd * n_q * @as(usize, @intCast(n));
            try m.codes_embd.appendSlice(std.heap.c_allocator, res.items[0..n_codes]);
            m.init_embd.clearRetainingCapacity();
            try m.init_embd.appendSlice(std.heap.c_allocator, res.items[n_codes..]);
            m.n_frames_enc += n;

            eraseFront(&self.buf, n_in);
            self.buf_pos += @intCast(n_in);
        }
    }

    /// Ports `code_row` (mtmd.cpp:6676 @1579b0254), a member of `mtmd_audio_stream_moshi`.
    fn moshiCodeRow(self: *const AudioStream, frame: i64, k: c_int) []const f32 {
        const m = &self.model.moshi;
        const n_embd: usize = @intCast(self.n_embd);
        const off = (@as(usize, @intCast(frame - m.codes_off)) * @as(usize, @intCast(m.n_q)) + @as(usize, @intCast(k))) * n_embd;
        return m.codes_embd.items[off..][0..n_embd];
    }

    /// Ports `step` (mtmd.cpp:6680 @1579b0254), a member of `mtmd_audio_stream_moshi`.
    fn moshiStep(self: *AudioStream, last_token: llama.impl.llama_c.llama_token) mod.clip.Error!i32 {
        const m = &self.model.moshi;
        const n_embd: usize = @intCast(self.n_embd);
        self.n_rows_done = self.n_rows;
        self.out.clearRetainingCapacity();

        if (!try self.moshiEncode()) return -2;
        // row p goes with frame p
        if (self.n_rows >= m.n_frames_enc) return if (self.ended) -1 else 0;
        const p = self.n_rows;

        // the text of the previous row, see _get_initial_token() of the reference
        const tok = if (p == 0) m.tok_text_start else last_token;
        if (tok == token_null) {
            mod.impl.logErr("%s: the token sampled from the previous row is required\n", .{"step"});
            return -2;
        }
        try resizeZero(f32, &m.tok_embd, n_embd);
        if (llama.api.model.llama_model_get_tok_embd_rows(self.ctx.text_model, @ptrCast(&tok), 1, m.tok_embd.items.ptr) == 0) {
            return -2;
        }

        // the semantic code has no delay; a stream starts with initial codes, the first frame is never seen, like the reference
        try self.out.appendSlice(std.heap.c_allocator, m.tok_embd.items);
        var k: c_int = 0;
        while (k < m.n_q) : (k += 1) {
            const delay: i64 = if (k == 0) 0 else StreamMoshi.acoustic_delay;
            const row = if (p <= delay) m.init_embd.items[@as(usize, @intCast(k)) * n_embd ..][0..n_embd] else self.moshiCodeRow(p - delay, k);
            for (0..n_embd) |i| self.out.items[i] += row[i];
        }
        self.n_rows += 1;

        // drop the frames no row will need again
        const keep_from = @max(0, self.n_rows - StreamMoshi.acoustic_delay);
        if (keep_from - m.codes_off >= 64) {
            eraseFront(&m.codes_embd, @as(usize, @intCast(keep_from - m.codes_off)) * @as(usize, @intCast(m.n_q)) * n_embd);
            m.codes_off = keep_from;
        }
        return 1;
    }

    // ---- Voxtral Realtime ----

    /// Ports `init` (mtmd.cpp:5730 @1579b0254), a member of `mtmd_audio_stream_voxtral_rt`.
    fn voxtralInit(self: *AudioStream, params: *const AudioStreamParams) mod.clip.Error!bool {
        const m = &self.model.voxtral_rt;
        const hparams = &self.ctx_clip.model.hparams;
        const vocab = self.ctx.vocab;
        const func = "init";

        m.n_fft = hparams.audio_n_fft;

        // one decoder row per 80 ms of audio: the conv stem has stride 2, then frames are stacked
        self.frames_per_tok = 2 * hparams.proj_stack_factor;
        self.samples_per_tok = self.frames_per_tok * self.hop;
        m.n_frames_max = @divTrunc(hparams.warmup_audio_size - 2, 2);
        m.log_mel_max = 1.5;

        // the encoder works in whole decoder rows
        var n_step: c_int = @truncate(@divTrunc(@divTrunc(@as(i64, params.step_ms) * hparams.audio_sample_rate, 1000), self.hop));
        n_step = @max(n_step, self.frames_per_tok);
        n_step = @truncate(mod.graph.clipAlign(n_step, self.frames_per_tok));
        self.n_step_mel = @min(n_step, 2 * m.n_frames_max);

        if (params.n_prompt > 0) {
            mod.impl.logErr("%s: Voxtral Realtime takes no prompt\n", .{func});
            return false;
        }

        // prefix: BOS then one pad token per silence token and per delay token
        // the output lags behind the audio by n_delay rows, the text model is conditioned on the same value
        const n_delay: c_int = @bitCast(llama.api.model.llama_model_n_tokens_delay(self.ctx.text_model));
        const n_left_pad: c_int = 32;
        m.n_right_pad = n_delay + 1 + 10;
        {
            const pad_str = "[STREAMING_PAD]";
            var pad: [8]llama.impl.llama_c.llama_token = undefined;
            const n_pad = llama.api.vocab.llama_tokenize(vocab, pad_str, pad_str.len, &pad, pad.len, false, true);
            if (n_pad != 1) {
                mod.impl.logErr("%s: cannot find the %s token\n", .{ func, @as([*:0]const u8, pad_str) });
                return false;
            }
            try m.prefix.append(std.heap.c_allocator, llama.api.vocab.llama_vocab_bos(vocab));
            try m.prefix.appendNTimes(std.heap.c_allocator, pad[0], @intCast(n_left_pad + n_delay));
        }

        try m.cache.fillSinCosTable(@bitCast(m.n_fft));
        try m.cache.fillHannWindow(@bitCast(hparams.audio_window_len), true);
        try m.cache.fillMelFilterbankMatrix(self.n_mel, m.n_fft, hparams.audio_sample_rate, 0.0, -1.0, true, 1.0, false);

        m.enc_state = try mod.clip.encStateInit(self.ctx_clip, m.n_frames_max);
        if (m.enc_state == null) return false;

        // the first mel frame is centered on the first sample, so its window starts before the audio
        const half: usize = @intCast(@divTrunc(m.n_fft, 2));
        try self.buf.appendNTimes(std.heap.c_allocator, 0.0, half);
        self.buf_pos = @divTrunc(-m.n_fft, 2);
        try m.mel_ctx.appendNTimes(std.heap.c_allocator, 0.0, @intCast(2 * self.n_mel));

        // silence before the audio
        try self.addSilence(@as(i64, n_left_pad) * self.samples_per_tok);

        return true;
    }

    /// Ports `flush` (mtmd.cpp:5790 @1579b0254), a member of `mtmd_audio_stream_voxtral_rt`.
    fn voxtralFlush(self: *AudioStream, end: bool) mod.clip.Error!i32 {
        const m = &self.model.voxtral_rt;
        // align to a whole row, then add the silence the model expects after the audio
        const spt: i64 = self.samples_per_tok;
        const n_align = @rem(spt - @rem(self.n_samples, spt), spt);
        try self.addSilence(n_align + @as(i64, m.n_right_pad) * spt);
        // one row per samples_per_tok, the left padding included
        self.n_rows_flushed = @divTrunc(self.n_samples, spt);
        self.pending_flush = true;
        self.ended = end;
        return 0;
    }

    /// Ports `mtmd_audio_stream_compute_mel` (mtmd.cpp:5802 @1579b0254), its
    /// Voxtral overload: mel frame k is centered on sample k * hop, with `force`
    /// the samples past the end are taken as silence.
    fn voxtralComputeMel(self: *AudioStream, force: bool) mod.clip.Error!void {
        const m = &self.model.voxtral_rt;
        const n_fft: usize = @intCast(m.n_fft);
        const nm: usize = @intCast(self.n_mel);
        const half: i64 = @divTrunc(m.n_fft, 2);
        const window = try std.heap.c_allocator.alloc(f32, n_fft);
        defer std.heap.c_allocator.free(window);
        const frame = try std.heap.c_allocator.alloc(f32, nm);
        defer std.heap.c_allocator.free(frame);

        while (true) {
            const start = self.n_frames * self.hop - half;
            if (start + m.n_fft > self.n_samples and !(force and start + half < self.n_samples)) break;
            for (0..n_fft) |j| {
                const idx = start + @as(i64, @intCast(j)) - self.buf_pos;
                window[j] = if (idx < @as(i64, @intCast(self.buf.items.len))) self.buf.items[@intCast(idx)] else 0.0;
            }
            try mod.audio.logMelFrame(&m.cache, window.ptr, m.n_fft, self.n_mel, frame.ptr);
            for (0..nm) |i| {
                const v = stdlib.libcxx.max(f32, frame[i], m.log_mel_max - 8.0);
                try self.mel.append(std.heap.c_allocator, (v + 4.0) / 4.0);
            }
            self.n_frames += 1;
        }

        // drop the samples no frame will need again
        const keep_from = self.n_frames * self.hop - half;
        if (keep_from > self.buf_pos) {
            eraseFront(&self.buf, @intCast(keep_from - self.buf_pos));
            self.buf_pos = keep_from;
        }
    }

    /// Ports `mtmd_audio_stream_encode` (mtmd.cpp:5832 @1579b0254), its Voxtral
    /// overload.
    fn voxtralEncode(self: *AudioStream, force: bool) mod.clip.Error!bool {
        const m = &self.model.voxtral_rt;
        const nm: usize = @intCast(self.n_mel);
        while (true) {
            const n_avail: c_int = @intCast(self.mel.items.len / nm);
            var n = n_avail - @rem(n_avail, self.frames_per_tok);
            if (!force) {
                if (n_avail < self.n_step_mel) break;
                n = @min(n, self.n_step_mel);
            }
            n = @min(n, 2 * m.n_frames_max);
            if (n <= 0) break;

            // 2 context frames, then the new frames, stored mel-major
            const n_in: usize = @intCast(2 + n);
            const nu: usize = @intCast(n);
            const data = try std.heap.c_allocator.alloc(f32, nm * n_in);
            defer std.heap.c_allocator.free(data);
            for (0..nm) |mi| {
                data[mi * n_in + 0] = m.mel_ctx.items[mi];
                data[mi * n_in + 1] = m.mel_ctx.items[nm + mi];
                for (0..nu) |t| data[mi * n_in + 2 + t] = self.mel.items[t * nm + mi];
            }

            if (!try self.encodeMel(data, @intCast(n_in), nu / @as(usize, @intCast(self.frames_per_tok)), m.enc_state, "mtmd_audio_stream_encode")) return false;

            m.mel_ctx.clearRetainingCapacity();
            try m.mel_ctx.appendSlice(std.heap.c_allocator, self.mel.items[(nu - 2) * nm .. nu * nm]);
            eraseFront(&self.mel, nu * nm);
        }
        return true;
    }

    /// Ports `mtmd_audio_stream_add_rows` (mtmd.cpp:5884 @1579b0254): out rows =
    /// audio embeddings + token embeddings.
    fn voxtralAddRows(self: *AudioStream, tokens: [*]const llama.impl.llama_c.llama_token, n: usize) mod.clip.Error!bool {
        const m = &self.model.voxtral_rt;
        const n_embd: usize = @intCast(self.n_embd);
        try resizeZero(f32, &m.tok_embd, n * n_embd);
        if (llama.api.model.llama_model_get_tok_embd_rows(self.ctx.text_model, tokens, @intCast(n), m.tok_embd.items.ptr) == 0) {
            mod.impl.logErr("%s: invalid token\n", .{"mtmd_audio_stream_add_rows"});
            return false;
        }
        const audio_rows = self.embd.items[self.embd_off * n_embd ..];
        for (0..n * n_embd) |i| try self.out.append(std.heap.c_allocator, audio_rows[i] + m.tok_embd.items[i]);
        self.embd_off += n;
        self.n_rows += @intCast(n);
        return true;
    }

    /// Ports `step` (mtmd.cpp:5899 @1579b0254), a member of `mtmd_audio_stream_voxtral_rt`.
    fn voxtralStep(self: *AudioStream, last_token_in: llama.impl.llama_c.llama_token) mod.clip.Error!i32 {
        const m = &self.model.voxtral_rt;
        var last_token = last_token_in;
        const force = self.pending_flush;
        self.pending_flush = false;

        // last_token was sampled from the last row, the text of every row so far is out
        self.n_rows_done = self.n_rows;

        try self.voxtralComputeMel(force);
        if (!try self.voxtralEncode(force)) return -2;

        // drop the consumed rows once in a while
        self.dropConsumed();

        const n_avail = self.nAvail();
        self.out.clearRetainingCapacity();

        if (self.n_rows == 0) {
            // the prefix rows go out together, the caller samples from the last one
            const n_prefix: i64 = @intCast(m.prefix.items.len);
            if (n_avail < n_prefix) return if (self.ended) -1 else 0;
            if (!try self.voxtralAddRows(m.prefix.items.ptr, m.prefix.items.len)) return -2;
            return @intCast(n_prefix);
        }

        if (n_avail == 0) return if (self.ended) -1 else 0;
        if (last_token == token_null) {
            mod.impl.logErr("%s: the token sampled from the previous row is required\n", .{"step"});
            return -2;
        }
        if (!try self.voxtralAddRows(@ptrCast(&last_token), 1)) return -2;
        return 1;
    }

    // ---- LFM3-Audio ----

    /// The `find_token` lambda of `mtmd_audio_stream_lfm3a::init`.
    fn lfm3aFindToken(vocab: ?*const llama.impl.llama_c.struct_llama_vocab, piece: [:0]const u8) llama.impl.llama_c.llama_token {
        var tok: [2]llama.impl.llama_c.llama_token = undefined;
        const n = llama.api.vocab.llama_tokenize(vocab, piece.ptr, @intCast(piece.len), &tok, 2, false, true);
        return if (n == 1) tok[0] else token_null;
    }

    /// Ports `mtmd_audio_stream_marker_rows` (mtmd.cpp:5710 @1579b0254): the
    /// token embeddings of `aud_beg` / `aud_end`, the markers the tokenizer
    /// puts around an audio clip, which go around the stream as well.
    fn markerRows(self: *AudioStream, text: []const u8, rows: *std.ArrayList(f32)) mod.clip.Error!bool {
        rows.clearRetainingCapacity();
        if (text.len == 0) return true;
        const ctx = self.ctx;
        const vocab = llama.api.model.llama_model_get_vocab(ctx.text_model);
        const tokens = try std.heap.c_allocator.alloc(llama.impl.llama_c.llama_token, text.len + 4);
        defer std.heap.c_allocator.free(tokens);
        @memset(tokens, 0);
        const n = llama.api.vocab.llama_tokenize(vocab, text.ptr, @intCast(text.len), tokens.ptr, @intCast(tokens.len), false, true);
        if (n <= 0) {
            const t = try std.heap.c_allocator.dupeSentinel(u8, text, 0);
            defer std.heap.c_allocator.free(t);
            mod.impl.logErr("%s: cannot tokenize the audio marker %s\n", .{ "mtmd_audio_stream_marker_rows", t.ptr });
            return false;
        }
        try resizeZero(f32, rows, @as(usize, @intCast(n)) * @as(usize, @intCast(ctx.n_embd_text)));
        return llama.api.model.llama_model_get_tok_embd_rows(ctx.text_model, tokens.ptr, @bitCast(n), rows.items.ptr) != 0;
    }

    /// Ports `init` (mtmd.cpp:5949 @1579b0254), a member of `mtmd_audio_stream_lfm3a`.
    fn lfm3aInit(self: *AudioStream, params: *const AudioStreamParams) mod.clip.Error!bool {
        const m = &self.model.lfm3a;
        const hparams = &self.ctx_clip.model.hparams;

        // one row per 8 mel frames (three stride-2 convs), mel frames are not centered
        m.win = hparams.audio_window_len;
        self.frames_per_tok = 8;
        self.samples_per_tok = self.frames_per_tok * self.hop;

        const n_step: c_int = @truncate(@divTrunc(@divTrunc(@as(i64, params.step_ms) * hparams.audio_sample_rate, 1000), self.hop));
        self.n_step_mel = @truncate(mod.graph.clipAlign(@max(n_step, self.frames_per_tok), self.frames_per_tok));

        if (params.n_prompt > 0) {
            // live ASR, a chunk per encoder call
            self.n_step_mel = @intCast(StreamLfm3a.chunk_rows * self.frames_per_tok);
            try m.prompt.appendSlice(std.heap.c_allocator, params.prompt.?[0..params.n_prompt]);

            const vocab = llama.api.model.llama_model_get_vocab(self.ctx.text_model);
            m.tok_text_end = lfm3aFindToken(vocab, "<|text_end|>");
            m.tok_mixed_end = lfm3aFindToken(vocab, "<|mixed_end|>");
            if (m.tok_text_end == token_null or m.tok_mixed_end == token_null) {
                mod.impl.logErr("%s: the vocab lacks the tokens of LFM3-Audio live ASR\n", .{"init"});
                return false;
            }
            const sr: f64 = @floatFromInt(hparams.audio_sample_rate);
            const spt: f64 = @floatFromInt(self.samples_per_tok);
            m.soft_seq_rows = stdlib.libm.lround(15.0 * sr / spt);
            m.max_seq_rows = stdlib.libm.lround(30.0 * sr / spt);
        }

        m.enc_state = try mod.clip.encStateInit(self.ctx_clip, self.n_step_mel);
        if (m.enc_state == null) return false;

        // the markers the tokenizer puts around an audio clip go around the stream as well
        return (try self.markerRows(self.ctx.aud_beg, &m.beg_rows)) and (try self.markerRows(self.ctx.aud_end, &m.end_rows));
    }

    /// Ports `flush` (mtmd.cpp:5993 @1579b0254), a member of `mtmd_audio_stream_lfm3a`. `end`: pad
    /// the tail like `mtmd_audio_preprocessor_lfm3a`, so the rows match encoding
    /// the clip at once; otherwise only whole rows are encoded, a padded partial
    /// row would change the encoder state. Live ASR: pad the last chunk with
    /// silence, so its text comes out.
    fn lfm3aFlush(self: *AudioStream, end: bool) mod.clip.Error!i32 {
        const m = &self.model.lfm3a;
        const win: i64 = m.win;
        const hop: i64 = self.hop;
        if (end) {
            const n_padded = if (self.n_samples <= win) win else self.n_samples + @rem(hop - @rem(self.n_samples - win, hop), hop);
            try self.addSilence(n_padded - self.n_samples);
        } else if (m.prompt.items.len != 0 and self.n_samples > 0) {
            const frames_per_chunk = StreamLfm3a.chunk_rows * self.frames_per_tok;
            const n_frames_audio = if (self.n_samples <= win) 1 else @divTrunc(self.n_samples - win + hop - 1, hop) + 1;
            const n_frames_padded = @divTrunc(n_frames_audio + frames_per_chunk - 1, frames_per_chunk) * frames_per_chunk;
            try self.addSilence(win + (n_frames_padded - 1) * hop - self.n_samples);
        }
        self.n_rows_flushed = @divTrunc(if (self.n_samples >= win) @divTrunc(self.n_samples - win, hop) + 1 else 0, self.frames_per_tok);
        self.pending_flush = true;
        self.ended = end;
        return 0;
    }

    /// Ports `mtmd_audio_stream_compute_mel` (mtmd.cpp:6010 @1579b0254), its LFM3
    /// overload: mel frame k covers samples [k * hop, k * hop + win), computed
    /// with the offline preprocessor.
    fn lfm3aComputeMel(self: *AudioStream) mod.clip.Error!bool {
        const m = &self.model.lfm3a;
        const win: i64 = m.win;
        const hop: i64 = self.hop;
        const n_total: i64 = if (self.n_samples >= win) @divTrunc(self.n_samples - win, hop) + 1 else 0;
        const n_new = n_total - self.n_frames;
        if (n_new <= 0) return true;
        const start: usize = @intCast(self.n_frames * hop - self.buf_pos);
        const len: usize = @intCast(win + (n_new - 1) * hop);
        var out = try self.ctx.audio_preproc.?.preprocess(self.buf.items[start..][0..len]);
        defer out.deinit();
        if (out.entries.items.len != 1 or !try self.ctx.audio_preproc.?.compute(&out)) {
            mod.impl.logErr("%s: unable to preprocess audio\n", .{"mtmd_audio_stream_compute_mel"});
            return false;
        }
        const mel = &out.entries.items[0];
        const data = mel.roBuf();
        mod.impl.ggmlAssert(mel.nx() == n_new and mel.ny() == self.n_mel, "mtmd.cpp", 6025, "mel.nx() == n_new && mel.ny() == s->n_mel");
        const nl: usize = @intCast(mel.nx());
        for (0..nl) |t| {
            for (0..@as(usize, @intCast(self.n_mel))) |mi| try self.mel.append(std.heap.c_allocator, data[mi * nl + t]);
        }
        self.n_frames = n_total;

        const keep_from = self.n_frames * hop;
        if (keep_from > self.buf_pos) {
            eraseFront(&self.buf, @intCast(keep_from - self.buf_pos));
            self.buf_pos = keep_from;
        }
        return true;
    }

    /// Ports `mtmd_audio_stream_encode` (mtmd.cpp:6042 @1579b0254), its LFM3 overload:
    /// whole rows only, except for the last call of an ended stream; the encoder
    /// state carries the rest.
    fn lfm3aEncode(self: *AudioStream, flush: bool) mod.clip.Error!bool {
        const m = &self.model.lfm3a;
        const nm: usize = @intCast(self.n_mel);
        const n_avail: c_int = @intCast(self.mel.items.len / nm);
        var n = n_avail - @rem(n_avail, self.frames_per_tok);
        if (flush and self.ended) {
            n = n_avail;
        } else if (!flush) {
            n -= @rem(n, self.n_step_mel);
        }
        if (n <= 0) return true;

        const nu: usize = @intCast(n);
        const data = try std.heap.c_allocator.alloc(f32, nm * nu);
        defer std.heap.c_allocator.free(data);
        for (0..nm) |mi| {
            for (0..nu) |t| data[mi * nu + t] = self.mel.items[t * nm + mi];
        }

        var probe: mod.impl.ImageF32 = .{};
        defer probe.deinit();
        try probe.setSize(.{ .width = n, .height = self.n_mel }, false, true);
        const n_rows: usize = @intCast(mod.clip.nOutputTokens(self.ctx_clip.model, &probe));

        if (!try self.encodeMel(data, n, n_rows, m.enc_state, "mtmd_audio_stream_encode")) return false;
        eraseFront(&self.mel, nu * nm);
        return true;
    }

    /// Ports `step` (mtmd.cpp:6084 @1579b0254), a member of `mtmd_audio_stream_lfm3a`.
    fn lfm3aStep(self: *AudioStream, last_token: llama.impl.llama_c.llama_token) mod.clip.Error!i32 {
        const m = &self.model.lfm3a;
        const flush = self.pending_flush;
        self.pending_flush = false;

        if (!try self.lfm3aComputeMel() or !try self.lfm3aEncode(flush)) return -2;
        if (m.prompt.items.len != 0) return self.lfm3aStepLive(last_token);

        // rows carry no text, all of them go out at once and last_token is not used
        const n_embd: usize = @intCast(self.n_embd);
        const n_avail = self.nAvail();
        self.out.clearRetainingCapacity();
        if (n_avail > 0 or self.ended) {
            if (!m.beg_done) {
                m.beg_done = true;
                try self.out.appendSlice(std.heap.c_allocator, m.beg_rows.items);
            }
            try self.out.appendSlice(std.heap.c_allocator, self.embd.items[self.embd_off * n_embd ..]);
            self.embd.clearRetainingCapacity();
            self.embd_off = 0;
            if (self.ended and !m.end_done) {
                m.end_done = true;
                try self.out.appendSlice(std.heap.c_allocator, m.end_rows.items);
            }
        }
        const n_out: i64 = @intCast(self.out.items.len / n_embd);
        if (n_out == 0) return if (self.ended) -1 else 0;
        self.n_rows += n_out;
        self.n_rows_done += n_avail; // the markers are not audio rows
        return @intCast(n_out);
    }

    /// Ports `add_tokens` (mtmd.cpp:6120 @1579b0254), a member of `mtmd_audio_stream_lfm3a`.
    fn lfm3aAddTokens(self: *AudioStream, tokens: [*]const llama.impl.llama_c.llama_token, n: usize) mod.clip.Error!bool {
        if (n == 0) return true;
        const m = &self.model.lfm3a;
        try resizeZero(f32, &m.tok_embd, n * @as(usize, @intCast(self.n_embd)));
        if (llama.api.model.llama_model_get_tok_embd_rows(self.ctx.text_model, tokens, @intCast(n), m.tok_embd.items.ptr) == 0) {
            mod.impl.logErr("%s: invalid token\n", .{"add_tokens"});
            return false;
        }
        try self.out.appendSlice(std.heap.c_allocator, m.tok_embd.items);
        return true;
    }

    /// Ports `step_live` (mtmd.cpp:6134 @1579b0254), a member of `mtmd_audio_stream_lfm3a`:
    /// `last_token` continues the text of the chunk, or <|text_end|> closes it
    /// and the next 12 rows go out (the rest at the end).
    fn lfm3aStepLive(self: *AudioStream, last_token_in: llama.impl.llama_c.llama_token) mod.clip.Error!i32 {
        const m = &self.model.lfm3a;
        var last_token = last_token_in;
        self.out.clearRetainingCapacity();
        self.seq_start = false;

        // drop the consumed rows once in a while
        self.dropConsumed();

        if (m.in_chunk) {
            if (last_token == token_null) {
                mod.impl.logErr("%s: the token sampled from the previous row is required\n", .{"step_live"});
                return -2;
            }
            if (last_token != m.tok_text_end) {
                m.chunk_has_text = true;
                if (m.n_chunk_text + 1 < (if (m.final_chunk) StreamLfm3a.max_final_tokens else StreamLfm3a.max_chunk_tokens)) {
                    m.n_chunk_text += 1;
                    return if (try self.lfm3aAddTokens(@ptrCast(&last_token), 1)) 1 else -2;
                }
                // close a runaway chunk like the model should have
                try m.closing.append(std.heap.c_allocator, last_token);
            }
            // the text of the chunk is complete, its closing tokens go in before the next chunk
            m.in_chunk = false;
            self.n_rows_done += m.n_chunk_rows;
            if (m.final_chunk) m.done = true;
            try m.closing.append(std.heap.c_allocator, m.tok_text_end);
        }
        if (m.done) return -1;

        const n_avail = self.nAvail();
        const drained = self.ended and self.mel.items.len == 0;
        const final = drained and n_avail <= StreamLfm3a.chunk_rows;
        if (!final and n_avail < StreamLfm3a.chunk_rows) return 0;
        if (final and n_avail == 0 and !m.started) {
            m.done = true; // no audio at all
            return -1;
        }

        if (!m.started or m.n_seq_rows >= m.max_seq_rows or (m.n_seq_rows >= m.soft_seq_rows and !m.chunk_has_text)) {
            // the closing tokens go away with the sequence
            m.closing.clearRetainingCapacity();
            try m.closing.appendSlice(std.heap.c_allocator, m.prompt.items);
            self.seq_start = true;
            m.n_seq_rows = 0;
        }
        const n_feed: i64 = if (final) n_avail else StreamLfm3a.chunk_rows;
        if (!try self.lfm3aAddTokens(m.closing.items.ptr, m.closing.items.len)) return -2;
        m.closing.clearRetainingCapacity();
        const n_embd: usize = @intCast(self.n_embd);
        const rows = self.embd.items[self.embd_off * n_embd ..];
        try self.out.appendSlice(std.heap.c_allocator, rows[0 .. @as(usize, @intCast(n_feed)) * n_embd]);
        self.embd_off += @intCast(n_feed);
        if (final and !try self.lfm3aAddTokens(@ptrCast(&m.tok_mixed_end), 1)) return -2;

        m.started = true;
        m.in_chunk = true;
        m.final_chunk = final;
        m.chunk_has_text = false;
        m.n_chunk_text = 0;
        m.n_chunk_rows = n_feed;
        m.n_seq_rows += n_feed;
        self.n_rows += n_feed;
        return @intCast(self.out.items.len / n_embd);
    }

    // ---- Gemma 4 ----

    /// Ports `init` (mtmd.cpp:6213 @1579b0254), a member of `mtmd_audio_stream_gemma4a`.
    fn gemma4aInit(self: *AudioStream, params: *const AudioStreamParams) mod.clip.Error!bool {
        const m = &self.model.gemma4a;
        const hparams = &self.ctx_clip.model.hparams;
        const func = "init";

        if (params.n_prompt > 0) {
            mod.impl.logErr("%s: Gemma 4 takes no prompt, its audio is a chat turn\n", .{func});
            return false;
        }
        if (self.ctx.audio_preproc == null or !self.ctx.audio_preproc.?.mel_config.has_cache) {
            mod.impl.logErr("%s: the audio preprocessor is not initialized\n", .{func});
            return false;
        }

        // one row per 4 mel frames (two stride-2 convs)
        m.n_fft = hparams.audio_n_fft;
        m.win = hparams.audio_window_len;
        m.pad_left = @divTrunc(m.win, 2);
        m.seg_len = @as(i64, mod.audio.Preprocessor.gemma4a_segment_seconds) * hparams.audio_sample_rate;
        self.frames_per_tok = 4;
        self.samples_per_tok = self.frames_per_tok * self.hop;

        // whole attention blocks, so the rows match the offline path
        const n_step: c_int = @truncate(@divTrunc(@divTrunc(@as(i64, params.step_ms) * hparams.audio_sample_rate, 1000), self.hop));
        self.n_step_mel = @truncate(mod.graph.clipAlign(@max(n_step, self.frames_per_tok), @as(c_int, @intCast(mod.models.gemma4a.chunk_size)) * self.frames_per_tok));

        m.enc_state = try mod.clip.encStateInit(self.ctx_clip, self.n_step_mel);
        if (m.enc_state == null) return false;

        return (try self.markerRows(self.ctx.aud_beg, &m.beg_rows)) and (try self.markerRows(self.ctx.aud_end, &m.end_rows));
    }

    /// Ports `n_seg_frames` (mtmd.cpp:6247 @1579b0254), a member of
    /// `mtmd_audio_stream_gemma4a`: the mel frames of a segment of `n`
    /// samples; `complete`: as many as `mtmd_audio_preprocessor_gemma4a`
    /// gives, otherwise only the frames with a full window.
    fn gemma4aNSegFrames(self: *const AudioStream, n: i64, complete: bool) i64 {
        const m = &self.model.gemma4a;
        const pad_left: i64 = m.pad_left;
        const win: i64 = m.win;
        const hop: i64 = self.hop;
        if (complete) {
            return @max(0, @divTrunc(n + pad_left - (win + 1), hop) + 1);
        }
        return if (n + pad_left >= win + 1) @divTrunc(n + pad_left - (win + 1), hop) + 1 else 0;
    }

    /// Ports `compute_mel` (mtmd.cpp:6256 @1579b0254), a member of
    /// `mtmd_audio_stream_gemma4a`: frame k reads samples
    /// [k * hop - pad_left, k * hop - pad_left + n_fft) of the segment, zero
    /// outside of it; the window is zero past win, so the samples after the
    /// segment end do not count.
    fn gemma4aComputeMel(self: *AudioStream, n_seg: i64, complete: bool) mod.clip.Error!bool {
        const m = &self.model.gemma4a;
        const hop: i64 = self.hop;
        const n_total = self.gemma4aNSegFrames(n_seg, complete);
        const n_new = n_total - self.n_frames;
        if (n_new <= 0) return true;

        const first = m.seg_start + self.n_frames * hop - m.pad_left;
        const samples = try std.heap.c_allocator.alloc(f32, @intCast((n_new - 1) * hop + m.n_fft));
        defer std.heap.c_allocator.free(samples);
        @memset(samples, 0.0);
        for (samples, 0..) |*v, j| {
            const idx = first + @as(i64, @intCast(j));
            if (idx >= m.seg_start and idx < m.seg_start + n_seg) {
                mod.impl.ggmlAssert(idx >= self.buf_pos and idx - self.buf_pos < @as(i64, @intCast(self.buf.items.len)), "mtmd.cpp", 6268, "idx >= buf_pos && idx - buf_pos < (int64_t) buf.size()");
                v.* = self.buf.items[@intCast(idx - self.buf_pos)];
            }
        }

        const pp = &self.ctx.audio_preproc.?;
        const nm: usize = @intCast(self.n_mel);
        const nn: usize = @intCast(n_new);
        const frames = try std.heap.c_allocator.alloc(f32, nn * nm);
        defer std.heap.c_allocator.free(frames);
        if (!try mod.audio.logMel(&pp.mel_config, &pp.cache, samples.ptr, pp.cache.hann_window.items.ptr, n_new, frames.ptr)) {
            mod.impl.logErr("%s: unable to compute the mel spectrogram\n", .{"compute_mel"});
            return false;
        }
        for (0..nn) |t| {
            for (0..nm) |mi| try self.mel.append(std.heap.c_allocator, frames[mi * nn + t]);
        }
        self.n_frames = n_total;

        // drop the samples no frame will need again
        const keep_from = @max(m.seg_start, m.seg_start + self.n_frames * hop - m.pad_left);
        if (keep_from > self.buf_pos) {
            eraseFront(&self.buf, @intCast(keep_from - self.buf_pos));
            self.buf_pos = keep_from;
        }
        return true;
    }

    /// Ports `encode` (mtmd.cpp:6295 @1579b0254), a member of `mtmd_audio_stream_gemma4a`.
    fn gemma4aEncode(self: *AudioStream, n: c_int) mod.clip.Error!bool {
        const m = &self.model.gemma4a;
        const nm: usize = @intCast(self.n_mel);
        const nu: usize = @intCast(n);
        const data = try std.heap.c_allocator.alloc(f32, nm * nu);
        defer std.heap.c_allocator.free(data);
        for (0..nm) |mi| {
            for (0..nu) |t| data[mi * nu + t] = self.mel.items[t * nm + mi];
        }
        var probe: mod.impl.ImageF32 = .{};
        defer probe.deinit();
        try probe.setSize(.{ .width = n, .height = self.n_mel }, false, true);
        const n_out: usize = @intCast(mod.clip.nOutputTokens(self.ctx_clip.model, &probe));

        if (!try self.encodeMel(data, n, n_out, m.enc_state, "encode")) return false;
        eraseFront(&self.mel, nu * nm);
        return true;
    }

    /// Ports `flush` (mtmd.cpp:6327 @1579b0254), a member of
    /// `mtmd_audio_stream_gemma4a`: no padding here, `step` pads a segment
    /// once it is complete.
    fn gemma4aFlush(self: *AudioStream, end: bool) mod.clip.Error!i32 {
        const m = &self.model.gemma4a;
        const fpt: i64 = self.frames_per_tok;
        const n_full = @divTrunc(self.n_samples, m.seg_len);
        const n_rest = @rem(self.n_samples, m.seg_len);
        const rows_full = @divTrunc(self.gemma4aNSegFrames(m.seg_len, true) + fpt - 1, fpt);
        const rows_rest = if (end) @divTrunc(self.gemma4aNSegFrames(n_rest, true) + fpt - 1, fpt) else @divTrunc(self.gemma4aNSegFrames(n_rest, false), fpt);
        self.n_rows_flushed = n_full * rows_full + rows_rest;
        self.pending_flush = true;
        self.ended = end;
        return 0;
    }

    /// Ports `step` (mtmd.cpp:6339 @1579b0254), a member of `mtmd_audio_stream_gemma4a`.
    fn gemma4aStep(self: *AudioStream) mod.clip.Error!i32 {
        const m = &self.model.gemma4a;
        const flush = self.pending_flush;
        self.pending_flush = false;

        // whole rows only, except at the end of a segment: a partial row puts its zero padding into the state
        while (true) {
            const seg_end = m.seg_start + m.seg_len;
            const n_seg = @min(self.n_samples, seg_end) - m.seg_start;
            const complete = self.n_samples >= seg_end or self.ended;
            if (!try self.gemma4aComputeMel(n_seg, complete)) return -2;
            const n_avail: c_int = @intCast(self.mel.items.len / @as(usize, @intCast(self.n_mel)));
            var n = n_avail;
            if (!complete) {
                n -= @rem(n, self.frames_per_tok);
                if (!flush) n -= @rem(n, self.n_step_mel);
            }
            if (n > 0 and !try self.gemma4aEncode(n)) return -2;
            if (self.n_samples < seg_end) break;
            // next segment starts from a zero state
            m.seg_start = seg_end;
            self.n_frames = 0;
            llama.impl.llama_c.ggml_backend_buffer_clear(m.enc_state.?.buf, 0);
        }

        // rows carry no text, all of them go out at once and last_token is not used
        const n_embd: usize = @intCast(self.n_embd);
        const n_avail: i64 = @intCast(self.embd.items.len / n_embd);
        self.out.clearRetainingCapacity();
        if (n_avail > 0 or self.ended) {
            if (!m.beg_done) {
                m.beg_done = true;
                try self.out.appendSlice(std.heap.c_allocator, m.beg_rows.items);
            }
            try self.out.appendSlice(std.heap.c_allocator, self.embd.items);
            self.embd.clearRetainingCapacity();
            if (self.ended and !m.end_done) {
                m.end_done = true;
                try self.out.appendSlice(std.heap.c_allocator, m.end_rows.items);
            }
        }
        const n_out: i64 = @intCast(self.out.items.len / n_embd);
        if (n_out == 0) return if (self.ended) -1 else 0;
        self.n_rows += n_out;
        self.n_rows_done += n_avail; // the markers are not audio rows
        return @intCast(n_out);
    }

    // ---- shared by the streams whose rows carry no text ----

    /// Ports `mtmd_audio_stream_encode` (mtmd.cpp:6396 @1579b0254), its
    /// overload over one audio entry: `img` is moved in (left empty), the
    /// rows are appended to `embd`.
    fn encodeEntry(self: *AudioStream, img: *mod.impl.ImageF32, enc_state: ?*mod.clip.EncState) mod.clip.Error!bool {
        const n_out: usize = @intCast(mod.clip.nOutputTokens(self.ctx_clip.model, img));

        var batch: mod.impl.ImageF32Batch = .{ .is_audio = true };
        defer batch.deinit();
        try batch.entries.append(std.heap.c_allocator, img.*);
        img.* = .{};

        var res: std.ArrayList(f32) = .empty;
        defer res.deinit(std.heap.c_allocator);
        try resizeZero(f32, &res, @as(usize, @intCast(self.n_embd)) * n_out);
        var params: mod.clip.EncodeParams = .{
            .n_threads = self.ctx.n_threads,
            .imgs = &batch,
            .out_embd = &res,
            .enc_state = enc_state,
        };
        if (!try mod.clip.encode(self.ctx_clip, &params)) {
            mod.impl.logErr("%s: failed to encode audio\n", .{"mtmd_audio_stream_encode"});
            return false;
        }
        try self.embd.appendSlice(std.heap.c_allocator, res.items);
        return true;
    }

    /// Ports `mtmd_audio_stream_emit_rows` (mtmd.cpp:6418 @1579b0254): the
    /// rows carry no text, all of them go out at once between the audio
    /// markers; `last_token` is not used.
    fn emitRows(self: *AudioStream, beg_rows: []const f32, end_rows: []const f32, beg_done: *bool, end_done: *bool) mod.clip.Error!i32 {
        const n_embd: usize = @intCast(self.n_embd);
        const n_avail: i64 = @intCast(self.embd.items.len / n_embd);
        self.out.clearRetainingCapacity();
        if (n_avail > 0 or self.ended) {
            if (!beg_done.*) {
                beg_done.* = true;
                try self.out.appendSlice(std.heap.c_allocator, beg_rows);
            }
            try self.out.appendSlice(std.heap.c_allocator, self.embd.items);
            self.embd.clearRetainingCapacity();
            if (self.ended and !end_done.*) {
                end_done.* = true;
                try self.out.appendSlice(std.heap.c_allocator, end_rows);
            }
        }
        const n_out: i64 = @intCast(self.out.items.len / n_embd);
        if (n_out == 0) return if (self.ended) -1 else 0;
        self.n_rows += n_out;
        self.n_rows_done += n_avail; // the markers are not audio rows
        return @intCast(n_out);
    }

    // ---- Higgs Audio ----

    /// Ports `init` (mtmd.cpp:6447 @1579b0254), a member of `mtmd_audio_stream_higgs_audio`.
    fn higgsInit(self: *AudioStream, params: *const AudioStreamParams) mod.clip.Error!bool {
        const m = &self.model.higgs_audio;
        const hparams = &self.ctx_clip.model.hparams;
        if (params.n_prompt > 0) {
            mod.impl.logErr("%s: Higgs Audio takes no prompt, its audio is a chat turn\n", .{"init"});
            return false;
        }
        if (self.ctx.audio_preproc == null) {
            mod.impl.logErr("%s: the audio preprocessor is not initialized\n", .{"init"});
            return false;
        }
        m.chunk_len = @as(i64, hparams.audio_chunk_len) * hparams.audio_sample_rate;
        self.frames_per_tok = 8; // stride-2 conv, avgpool, stride-2 projector conv
        self.samples_per_tok = self.frames_per_tok * self.hop;
        return (try self.markerRows(self.ctx.aud_beg, &m.beg_rows)) and (try self.markerRows(self.ctx.aud_end, &m.end_rows));
    }

    /// Ports `n_chunk_rows` (mtmd.cpp:6464 @1579b0254), a member of
    /// `mtmd_audio_stream_higgs_audio`: the rows of a chunk of `n` samples,
    /// see `mtmd_audio_preprocessor_higgs_audio`.
    fn higgsNChunkRows(self: *const AudioStream, n: i64) i64 {
        const n_frames = @divTrunc(n, @as(i64, self.hop));
        if (n_frames < 3) return 0;
        return @divTrunc(@divTrunc(@divTrunc(n_frames + 1, 2), 2) + 1, 2);
    }

    /// Ports `encode` (mtmd.cpp:6472 @1579b0254), a member of `mtmd_audio_stream_higgs_audio`.
    fn higgsEncode(self: *AudioStream, n: i64) mod.clip.Error!bool {
        const pp = &self.ctx.audio_preproc.?;
        var pre = try pp.preprocess(self.buf.items[0..@intCast(n)]);
        defer pre.deinit();
        if (pre.entries.items.len == 0 or !try pp.compute(&pre)) {
            mod.impl.logErr("%s: unable to preprocess the audio\n", .{"encode"});
            return false;
        }
        for (pre.entries.items) |*entry| {
            if (!try self.encodeEntry(entry, null)) return false;
        }
        eraseFront(&self.buf, @intCast(n));
        self.buf_pos += n;
        return true;
    }

    /// Ports `flush` (mtmd.cpp:6488 @1579b0254), a member of `mtmd_audio_stream_higgs_audio`.
    fn higgsFlush(self: *AudioStream, end: bool) mod.clip.Error!i32 {
        const m = &self.model.higgs_audio;
        const n_pending = self.n_samples - self.buf_pos;
        const n_avail: i64 = @intCast(self.embd.items.len / @as(usize, @intCast(self.n_embd)));
        self.n_rows_flushed = self.n_rows_done + n_avail + @divTrunc(n_pending, m.chunk_len) * self.higgsNChunkRows(m.chunk_len) + self.higgsNChunkRows(@rem(n_pending, m.chunk_len));
        self.pending_flush = true;
        self.ended = end;
        return 0;
    }

    /// Ports `step` (mtmd.cpp:6496 @1579b0254), a member of `mtmd_audio_stream_higgs_audio`.
    fn higgsStep(self: *AudioStream) mod.clip.Error!i32 {
        const m = &self.model.higgs_audio;
        const flush = self.pending_flush;
        self.pending_flush = false;

        while (@as(i64, @intCast(self.buf.items.len)) >= m.chunk_len) {
            if (!try self.higgsEncode(m.chunk_len)) return -2;
        }
        // a tail too short for a row is kept until the next flush, or dropped at the end
        if ((flush or self.ended) and self.buf.items.len != 0) {
            const n_buf: i64 = @intCast(self.buf.items.len);
            if (self.higgsNChunkRows(n_buf) > 0) {
                if (!try self.higgsEncode(n_buf)) return -2;
            } else if (self.ended) {
                self.buf_pos += n_buf;
                self.buf.clearRetainingCapacity();
            }
        }
        return self.emitRows(m.beg_rows.items, m.end_rows.items, &m.beg_done, &m.end_done);
    }

    // ---- VibeVoice-ASR ----

    /// Ports `init` (mtmd.cpp:6523 @1579b0254), a member of `mtmd_audio_stream_vibevoice_asr`.
    fn vibevoiceInit(self: *AudioStream, params: *const AudioStreamParams) mod.clip.Error!bool {
        const m = &self.model.vibevoice_asr;
        const hparams = &self.ctx_clip.model.hparams;
        if (params.n_prompt > 0) {
            mod.impl.logErr("%s: VibeVoice-ASR takes no prompt, its audio is a chat turn\n", .{"init"});
            return false;
        }
        self.hop = hparams.audioSamplesPerToken();
        self.frames_per_tok = 1;
        self.samples_per_tok = self.hop;
        const hop: i64 = self.hop;
        m.n_step = @max(1, @divTrunc(@divTrunc(@as(i64, params.step_ms) * hparams.audio_sample_rate, 1000) + hop - 1, hop)) * hop;
        m.n_step_max = @max(m.n_step, @divTrunc(@as(i64, hparams.audio_chunk_len) * hparams.audio_sample_rate, hop) * hop);

        m.enc_state = try mod.clip.encStateInit(self.ctx_clip, 0);
        if (m.enc_state == null) return false;
        return (try self.markerRows(self.ctx.aud_beg, &m.beg_rows)) and (try self.markerRows(self.ctx.aud_end, &m.end_rows));
    }

    /// Ports `encode` (mtmd.cpp:6543 @1579b0254), a member of
    /// `mtmd_audio_stream_vibevoice_asr`: `n` is a multiple of `hop`; see
    /// `mtmd_audio_preprocessor_vibevoice_asr` for the gain.
    fn vibevoiceEncode(self: *AudioStream, n: i64) mod.clip.Error!bool {
        const m = &self.model.vibevoice_asr;
        const gain = mod.audio.vibevoiceGain(m.sum_sq, m.n_stat, m.peak);

        const nu: usize = @intCast(n);
        const data = try std.heap.c_allocator.alloc(f32, nu);
        defer std.heap.c_allocator.free(data);
        for (data, 0..) |*d, i| d.* = @floatCast(@as(f64, self.buf.items[i]) * gain);
        var img: mod.impl.ImageF32 = .{};
        defer img.deinit();
        try img.setSize(.{ .width = @intCast(n), .height = 1 }, false, true);
        try img.cpyBuf(data);
        if (!try self.encodeEntry(&img, m.enc_state)) return false;
        eraseFront(&self.buf, nu);
        self.buf_pos += n;
        return true;
    }

    /// Ports `flush` (mtmd.cpp:6561 @1579b0254), a member of `mtmd_audio_stream_vibevoice_asr`.
    fn vibevoiceFlush(self: *AudioStream, end: bool) mod.clip.Error!i32 {
        const hop: i64 = self.hop;
        self.n_rows_flushed = if (end) @divTrunc(self.n_samples + hop - 1, hop) else @divTrunc(self.n_samples, hop);
        self.pending_flush = true;
        self.ended = end;
        return 0;
    }

    /// Ports `step` (mtmd.cpp:6568 @1579b0254), a member of `mtmd_audio_stream_vibevoice_asr`.
    fn vibevoiceStep(self: *AudioStream) mod.clip.Error!i32 {
        const m = &self.model.vibevoice_asr;
        const flush = self.pending_flush;
        self.pending_flush = false;
        const hop: i64 = self.hop;

        // the padding added at the end does not count in the gain
        var i: i64 = m.n_stat - self.buf_pos;
        while (i < @as(i64, @intCast(self.buf.items.len))) : (i += 1) {
            const v: f64 = self.buf.items[@intCast(i)];
            m.sum_sq = @mulAdd(f64, v, v, m.sum_sq);
            m.peak = stdlib.libcxx.max(f64, m.peak, @abs(v));
        }
        m.n_stat = self.n_samples;
        if (self.ended and @rem(self.n_samples, hop) != 0) {
            try self.addSilence(hop - @rem(self.n_samples, hop));
            m.n_stat = self.n_samples;
        }

        // whole rows only: a partial row would put its zero padding into the state
        var n: i64 = @intCast(self.buf.items.len);
        n -= @rem(n, hop);
        if (!flush and !self.ended) {
            n -= @rem(n, m.n_step);
        }
        while (n > 0) {
            const k = @min(n, m.n_step_max);
            if (!try self.vibevoiceEncode(k)) return -2;
            n -= k;
        }
        return self.emitRows(m.beg_rows.items, m.end_rows.items, &m.beg_done, &m.end_done);
    }
};

/// Ports `mtmd_support_audio_stream` (mtmd.cpp:5625 @1579b0254).
pub fn mtmd_support_audio_stream(ctx: *const Context) callconv(.c) bool {
    const a = ctx.ctx_a orelse return false;
    if (ctx.text_model == null) return false;
    const proj = a.model.proj_type;
    return proj == .voxtral_rt or proj == .lfm3a or proj == .gemma4a or
        proj == .higgs_audio or proj == .vibevoice_asr or proj == .moshi;
}

/// Ports `mtmd_audio_stream_params_default` (mtmd.cpp:5634 @1579b0254).
pub fn mtmd_audio_stream_params_default() callconv(.c) AudioStreamParams {
    return .{ .step_ms = 320, .prompt = null, .n_prompt = 0 };
}

/// `mtmd_audio_stream_init`'s body, with the C++'s exceptions as errors.
fn audioStreamInitImpl(ctx: *Context, params: *const AudioStreamParams) mod.clip.Error!?*AudioStream {
    if (!mtmd_support_audio_stream(ctx)) {
        mod.impl.logErr("%s: the model does not support streaming audio input\n", .{"mtmd_audio_stream_init"});
        return null;
    }
    const ctx_a = ctx.ctx_a.?;
    const hparams = &ctx_a.model.hparams;

    const s = try std.heap.c_allocator.create(AudioStream);
    s.* = .{
        .ctx = ctx,
        .ctx_clip = ctx_a,
        .model = switch (ctx_a.model.proj_type) {
            .voxtral_rt => .{ .voxtral_rt = .{} },
            .lfm3a => .{ .lfm3a = .{} },
            .gemma4a => .{ .gemma4a = .{} },
            .moshi => .{ .moshi = .{} },
            .higgs_audio => .{ .higgs_audio = .{} },
            .vibevoice_asr => .{ .vibevoice_asr = .{} },
            else => mod.impl.abort("mtmd.cpp", 5657, "unsupported projector"),
        },
    };
    errdefer s.destroy();
    s.n_mel = hparams.n_mel_bins;
    s.hop = hparams.audio_hop_len;
    s.n_embd = mod.clip.nMmprojEmbd(ctx_a.model);
    if (s.n_embd != ctx.n_embd_text) {
        mod.impl.logErr("%s: mmproj embedding size %d does not match the text model (%d)\n", .{ "mtmd_audio_stream_init", s.n_embd, ctx.n_embd_text });
        s.destroy();
        return null;
    }
    const ok = switch (s.model) {
        .voxtral_rt => try s.voxtralInit(params),
        .lfm3a => try s.lfm3aInit(params),
        .gemma4a => try s.gemma4aInit(params),
        .moshi => try s.moshiInit(params),
        .higgs_audio => try s.higgsInit(params),
        .vibevoice_asr => try s.vibevoiceInit(params),
    };
    if (!ok) {
        s.destroy();
        return null;
    }
    return s;
}

/// Ports `mtmd_audio_stream_init` (mtmd.cpp:5642 @1579b0254): null on failure.
pub fn mtmd_audio_stream_init(ctx: *Context, params: AudioStreamParams) callconv(.c) ?*AudioStream {
    return audioStreamInitImpl(ctx, &params) catch |e| mod.impl.abortUncaught("std::runtime_error", whatOf(e));
}

/// Ports `mtmd_audio_stream_free` (mtmd.cpp:5674 @1579b0254).
pub fn mtmd_audio_stream_free(stream: ?*AudioStream) callconv(.c) void {
    if (stream) |s| s.destroy();
}

/// Ports `mtmd_audio_stream_push` (mtmd.cpp:5678 @1579b0254): `samples` are PCM F32
/// at `mtmd_get_audio_sample_rate()`. Returns 0 on success, 1 if the stream has
/// ended.
pub fn mtmd_audio_stream_push(s: *AudioStream, samples: ?[*]const f32, n_samples: usize) callconv(.c) i32 {
    if (s.ended) return 1;
    if (n_samples != 0) s.buf.appendSlice(std.heap.c_allocator, samples.?[0..n_samples]) catch oom();
    s.n_samples += @intCast(n_samples);
    return 0;
}

/// Ports `mtmd_audio_stream_flush` (mtmd.cpp:5687 @1579b0254): pads the stream so
/// that all pending rows can be produced. Returns 0 on success, 1 if the stream
/// has ended.
pub fn mtmd_audio_stream_flush(s: *AudioStream, end: bool) callconv(.c) i32 {
    if (s.ended) return 1;
    s.ctx.compute_mutex.lock();
    defer s.ctx.compute_mutex.unlock();
    return (switch (s.model) {
        .voxtral_rt => s.voxtralFlush(end),
        .lfm3a => s.lfm3aFlush(end),
        .gemma4a => s.gemma4aFlush(end),
        .moshi => s.moshiFlush(end),
        .higgs_audio => s.higgsFlush(end),
        .vibevoice_asr => s.vibevoiceFlush(end),
    }) catch |e| mod.impl.abortUncaught("std::runtime_error", whatOf(e));
}

/// Ports `mtmd_audio_stream_step` (mtmd.cpp:5695 @1579b0254): the next decoder rows.
/// `last_token` is the token sampled from the previous row, `LLAMA_TOKEN_NULL`
/// before the first sample. `> 0` rows ready, 0 more audio is needed, -1 end of
/// stream, -2 error.
pub fn mtmd_audio_stream_step(s: *AudioStream, last_token: llama.impl.llama_c.llama_token) callconv(.c) i32 {
    s.ctx.compute_mutex.lock();
    defer s.ctx.compute_mutex.unlock();
    return (switch (s.model) {
        .voxtral_rt => s.voxtralStep(last_token),
        .lfm3a => s.lfm3aStep(last_token),
        .gemma4a => s.gemma4aStep(),
        .moshi => s.moshiStep(last_token),
        .higgs_audio => s.higgsStep(),
        .vibevoice_asr => s.vibevoiceStep(),
    }) catch |e| mod.impl.abortUncaught("std::runtime_error", whatOf(e));
}

/// Ports `mtmd_audio_stream_get_output_embd` (mtmd.cpp:5700 @1579b0254).
pub fn mtmd_audio_stream_get_output_embd(s: *const AudioStream) callconv(.c) ?[*]const f32 {
    return dataPtr(f32, &s.out);
}

/// Ports `mtmd_audio_stream_is_seq_start` (mtmd.cpp:5704 @1579b0254).
pub fn mtmd_audio_stream_is_seq_start(s: *const AudioStream) callconv(.c) bool {
    return s.seq_start;
}

/// Ports `mtmd_audio_stream_get_n_rows` (mtmd.cpp:6599 @1579b0254): audio rows whose
/// text has been sampled, prefix rows included.
pub fn mtmd_audio_stream_get_n_rows(s: *const AudioStream) callconv(.c) i64 {
    return s.n_rows_done;
}

/// Ports `mtmd_audio_stream_get_n_rows_flushed` (mtmd.cpp:6603 @1579b0254).
pub fn mtmd_audio_stream_get_n_rows_flushed(s: *const AudioStream) callconv(.c) i64 {
    return s.n_rows_flushed;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "a chunk saves and loads as a placeholder" {
    const chunks = mtmd_test_create_input_chunks().?;
    defer mtmd_input_chunks_free(chunks);
    const img = mtmd_input_chunks_get(chunks, 1).?;
    var need: usize = 0;
    try std.testing.expectEqual(@as(i32, 0), mtmd_input_chunk_save(img, null, 0, &need));
    const buf = try std.heap.c_allocator.alloc(u8, need);
    defer std.heap.c_allocator.free(buf);
    try std.testing.expectEqual(@as(i32, 0), mtmd_input_chunk_save(img, buf.ptr, buf.len, null));
    const loaded = mtmd_input_chunk_load(buf.ptr, buf.len).?;
    defer mtmd_input_chunk_free(loaded);
    try std.testing.expectEqual(ChunkType.image, mtmd_input_chunk_get_type(loaded));
    try std.testing.expectEqual(@as(usize, 16 * 16), mtmd_input_chunk_get_n_tokens(loaded));
    try std.testing.expectEqualStrings("image_1", std.mem.span(mtmd_input_chunk_get_id(loaded).?));
    // a truncated buffer is refused, not read past; its log line is silenced
    mtmd_log_set(stubLogCallback, null);
    defer mtmd_log_set(null, null);
    try std.testing.expectEqual(@as(?*InputChunk, null), mtmd_input_chunk_load(buf.ptr, buf.len - 1));
}

test "decoder positions" {
    var t: ImageTokens = .{ .nx = 3, .ny = 2, .pos = .mrope };
    const p = mtmd_image_tokens_get_decoder_pos(&t, 10, 4);
    try std.testing.expectEqual(DecoderPos{ .t = 10, .x = 11, .y = 11, .z = 0 }, p);
    try std.testing.expectEqual(@as(llama.impl.llama_c.llama_pos, 3), mtmd_image_tokens_get_n_pos(&t));
}
