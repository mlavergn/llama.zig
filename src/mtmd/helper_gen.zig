//! libmtmd's audio-generation helpers: the Qwen3-TTS, pocket-tts, Soprano and
//! LFM3-Audio pipelines that drive a backbone and the mmproj's generator
//! frame by frame.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/mtmd-helper-gen.cpp`, the gen-audio types
//! of `llama.cpp/tools/mtmd/mtmd-helper.h` and the Fish DAC decode loop of
//! `llama.cpp/tools/mtmd/mtmd-helper-impl.h`, at v1.1.1 (`1579b0254`). Each
//! declaration names what it ports and the line it began at.
//!
//! The C++'s abstract `mtmd_gen_audio_pipeline` and its four subclasses are a
//! tagged union, `Pipeline`, dispatched where the C++ calls a virtual.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const llama = @import("llama");

const token_null: llama.impl.llama_c.llama_token = -1; // LLAMA_TOKEN_NULL

// -----------------------------------------------------------------------------
// mtmd-helper.h

/// Ports `mtmd_helper_gen_audio_outtype` (mtmd-helper.h:290 @1579b0254).
pub const OutType = enum(c_int) {
    pcm, // raw F32 PCM, channels interleaved
    wav, // WAV PCM 16-bit LE
    _,
};

/// Ports `mtmd_helper_gen_audio_out_mode` (mtmd-helper.h:295 @1579b0254): what a
/// response that continues a sequence (`n_past > 0`) outputs.
pub const OutMode = enum(c_int) {
    auto, // the model switches between text and audio itself
    text,
    audio,
    mixed, // interleaved text and audio
    _,
};

/// Ports `mtmd_helper_gen_audio_inp` (mtmd-helper.h:301 @1579b0254).
pub const Inp = extern struct {
    stream: bool, // if true, output() must be called after each step_gen()
    seq_id: llama.impl.llama_c.llama_seq_id,

    // the text to speak; for a model with a "tts" chat template (e.g. LFM3-Audio), the prompt rendered from it
    prompt: ?[*]const u8,
    prompt_len: usize,

    // > 0: continue a sequence of n_past positions with raw text (LFM3-Audio only)
    n_past: i32,
    out_mode: OutMode, // n_past > 0 only (default: auto)

    speaker_ref: ?*mod.mtmd.Bitmap, // optional, can be NULL: audio to clone, or a voice bitmap
    speaker_ref_text: ?[*:0]const u8, // optional, can be NULL: transcript of speaker_ref, for models that use it to clone the voice (e.g. Fish S2, Qwen3-TTS)
    lang: ?[*:0]const u8, // optional, can be NULL
    top_k: i32,
    top_p: f32,
    temp: f32, // audio frame temperature if the model supports it, < 0 = model default, 0 = greedy
    seed: u32, // UINT32_MAX for random (default: random)

    // delivery (only for models that support it); other models reject non-default values
    speed: f32, // speaking speed relative to a typical pace, > 0 (default: 1.0 = the model's own pace)
    loudness: f32, // target loudness in LUFS, < 0 (default: 0.0 = the model's own loudness)

    // classifier-free guidance scale of the audio codes, > 0, 1.0 = no guidance (only for models that support it)
    // default: 0.0 = the model's own; other models reject non-default values
    cfg_scale: f32,

    // steps of the flow-matching ODE solver, fewer is faster with less accurate audio (only for models that support it)
    // default: 0 = the model's own; other models reject non-default values
    flow_steps: i32,

    out_type: OutType,
};

// -----------------------------------------------------------------------------
// shared

fn oom() noreturn {
    mod.impl.abortUncaught("std::bad_alloc", "std::bad_alloc");
}

/// Ports `tts_lang_codes` and `tts_resolve_lang` (mtmd-helper-gen.cpp:28,
/// 41 @1579b0254): a `--tts-lang` code to the language name the
/// `codec_language` special tokens use, anything else unchanged.
fn ttsResolveLang(lang: []const u8) []const u8 {
    const codes = [_][2][]const u8{
        .{ "zh", "chinese" },  .{ "en", "english" },    .{ "de", "german" },
        .{ "it", "italian" },  .{ "pt", "portuguese" }, .{ "es", "spanish" },
        .{ "ja", "japanese" }, .{ "ko", "korean" },     .{ "fr", "french" },
        .{ "ru", "russian" },
    };
    for (codes) |e| if (std.mem.eql(u8, e[0], lang)) return e[1];
    return lang;
}

/// Ports `find_special_token` (mtmd-helper-gen.cpp:46 @1579b0254): the
/// first token whose text is `piece`.
fn findSpecialToken(vocab: ?*const llama.impl.llama_c.struct_llama_vocab, piece: []const u8) llama.impl.llama_c.llama_token {
    const n = llama.api.vocab.llama_vocab_n_tokens(vocab);
    var t: llama.impl.llama_c.llama_token = 0;
    while (t < n) : (t += 1) {
        const text = llama.api.vocab.llama_vocab_get_text(vocab, t);
        if (std.mem.eql(u8, piece, std.mem.span(@as([*:0]const u8, @ptrCast(text))))) return t;
    }
    return token_null;
}

/// The `buf.insert` of `put_bytes` (mtmd-helper-gen.cpp:70 @1579b0254).
fn putBytes(b: *std.ArrayList(u8), bytes: []const u8) void {
    b.appendSlice(std.heap.c_allocator, bytes) catch oom();
}

/// Ports `batch_set_tokens` (mtmd-helper-gen.cpp:56 @1579b0254): `batch`
/// cleared, then `n` tokens at positions `pos_0, pos_0 + 1, ...` of
/// `seq_id`; false (logged) when a token cannot be added.
fn batchSetTokens(batch: ?*llama.impl.llama_c.struct_llama_batch_ext, tokens: [*]const llama.impl.llama_c.llama_token, n: i32, pos_0: llama.impl.llama_c.llama_pos, seq_id: llama.impl.llama_c.llama_seq_id) bool {
    llama.api.batch.llama_batch_ext_clear(batch);
    var i: i32 = 0;
    while (i < n) : (i += 1) {
        const tok = tokens[@intCast(i)];
        const idx = llama.api.batch.llama_batch_ext_add_token(batch, seq_id, tok);
        const pos: llama.impl.llama_c.llama_pos = pos_0 + i;
        if (idx < 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: failed to add token %d to batch (error %d)\n", .{ tok, idx });
            return false;
        }
        _ = llama.api.batch.llama_batch_ext_set_pos(batch, idx, &pos);
    }
    return true;
}

/// Ports `write_wav16_header` (mtmd-helper-gen.cpp:77 @1579b0254): `data_sz ==
/// UINT32_MAX` writes the "unknown length" sentinel (streaming), as ffmpeg
/// does on a pipe; multi-channel PCM is interleaved.
fn writeWav16Header(buf: *std.ArrayList(u8), data_sz: u32, rate: i32, ch: u16) void {
    const riff_sz: u32 = if (data_sz == std.math.maxInt(u32)) std.math.maxInt(u32) else 36 +% data_sz;
    const fmt_sz: u32 = 16;
    const byte_rate: u32 = @as(u32, @bitCast(rate)) *% 2 *% ch;
    const fmt: u16 = 1;
    const alignment: u16 = 2 *% ch;
    const bits: u16 = 16;
    const rate32: u32 = @bitCast(rate);
    putBytes(buf, "RIFF");
    putBytes(buf, std.mem.asBytes(&riff_sz));
    putBytes(buf, "WAVE");
    putBytes(buf, "fmt ");
    putBytes(buf, std.mem.asBytes(&fmt_sz));
    putBytes(buf, std.mem.asBytes(&fmt));
    putBytes(buf, std.mem.asBytes(&ch));
    putBytes(buf, std.mem.asBytes(&rate32));
    putBytes(buf, std.mem.asBytes(&byte_rate));
    putBytes(buf, std.mem.asBytes(&alignment));
    putBytes(buf, std.mem.asBytes(&bits));
    putBytes(buf, "data");
    putBytes(buf, std.mem.asBytes(&data_sz));
}

/// Ports `append_wav16_pcm` (mtmd-helper-gen.cpp:89 @1579b0254): `std::lround`
/// rounds half away from zero, as `@round` does.
fn appendWav16Pcm(buf: *std.ArrayList(u8), pcm: []const f32) void {
    buf.ensureUnusedCapacity(std.heap.c_allocator, pcm.len * 2) catch oom();
    for (pcm) |v| {
        const s: i16 = @intFromFloat(@round(stdlib.libcxx.max(f32, -1.0, stdlib.libcxx.min(f32, 1.0, v)) * 32767.0));
        buf.appendSliceAssumeCapacity(std.mem.asBytes(&s));
    }
}

/// Ports `write_wav16` (mtmd-helper-gen.cpp:96 @1579b0254): 16-bit WAV of
/// `ch` interleaved channels.
fn writeWav16(buf: *std.ArrayList(u8), pcm: []const f32, rate: i32, ch: u16) bool {
    // RIFF chunk sizes are 32-bit; refuse to emit a file with a truncated header
    if (pcm.len > (@as(usize, std.math.maxInt(u32)) - 36) / 2) return false;
    writeWav16Header(buf, @truncate(pcm.len * 2), rate, ch);
    appendWav16Pcm(buf, pcm);
    return true;
}

/// What a streaming `get_output` remembers between calls.
const StreamOut = struct {
    stream: bool = false,
    pcm_sent: usize = 0, // samples already returned by get_output()
    wav_header_sent: bool = false,

    fn reset(self: *StreamOut) void {
        self.* = .{};
    }
};

/// Ports `mtmd_gen_audio_pipeline` (mtmd-helper-gen.cpp:106 @1579b0254): what
/// every pipeline holds.
const Base = struct {
    lctx: ?*llama.impl.llama_c.struct_llama_context,
    mctx: *mod.mtmd.Context,
    model: ?*const llama.impl.llama_c.struct_llama_model,
    vocab: ?*const llama.impl.llama_c.struct_llama_vocab,
    n_embd: c_int,
    info: mod.mtmd.GenAudioInfo,
    gen_state: ?*mod.mtmd.GenState = null,
    logit_bias: std.ArrayList(llama.impl.llama_c.llama_logit_bias) = .empty, // see mtmd_helper_gen_audio_get_logit_bias()

    fn init(lctx: ?*llama.impl.llama_c.struct_llama_context, mctx: *mod.mtmd.Context) Base {
        const model = llama.api.context.llama_get_model(lctx);
        return .{
            .lctx = lctx,
            .mctx = mctx,
            .model = model,
            .vocab = llama.api.model.llama_model_get_vocab(model),
            .n_embd = llama.api.model.llama_model_n_embd(model),
            .info = mod.mtmd.mtmd_gen_audio_get_info(mctx),
        };
    }

    fn deinit(self: *Base) void {
        self.dropGenState();
        self.logit_bias.deinit(std.heap.c_allocator);
    }

    /// `gen_state.reset()`.
    fn dropGenState(self: *Base) void {
        mod.mtmd.mtmd_gen_state_free(self.gen_state);
        self.gen_state = null;
    }

    /// Ports `init_gen_state` (mtmd-helper-gen.cpp:144 @1579b0254): one state per
    /// generation, so a fixed seed always gives the same output.
    fn initGenState(self: *Base, seed: u32) bool {
        var params = mod.mtmd.mtmd_gen_state_params_default();
        params.seed = seed;
        self.dropGenState();
        self.gen_state = mod.mtmd.mtmd_gen_state_init(self.mctx, params);
        if (self.gen_state == null) {
            mod.helper.logErr("mtmd_helper_gen_audio: failed to create the gen state\n", .{});
            return false;
        }
        return true;
    }

    fn nE(self: *const Base) usize {
        return @intCast(self.n_embd);
    }

    /// The token embedding matrix, F32: the shared half of `ensure_cache` and
    /// `ensure_cache` (mtmd-helper-gen.cpp:498, 859 @1579b0254), one per pipeline.
    fn loadTokEmbd(self: *const Base, tok_embd: *std.ArrayList(f32)) bool {
        const n_tok_embd = llama.api.model.llama_model_get_tok_embd(self.model, null);
        if (n_tok_embd == 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: model has no token embeddings\n", .{});
            return false;
        }
        tok_embd.resize(std.heap.c_allocator, n_tok_embd) catch oom();
        @memset(tok_embd.items, 0);
        if (llama.api.model.llama_model_get_tok_embd(self.model, tok_embd.items.ptr) != n_tok_embd) {
            mod.helper.logErr("mtmd_helper_gen_audio: token embedding copy failed\n", .{});
            return false;
        }
        return true;
    }

    /// Ports `encode_speaker` (mtmd-helper-gen.cpp:156 @1579b0254): encodes a
    /// speaker clip or a voice, `out` receives the encoder embeddings.
    fn encodeSpeaker(self: *const Base, bitmap: *mod.mtmd.Bitmap, out: *std.ArrayList(f32)) bool {
        if (!mod.mtmd.mtmd_bitmap_is_voice(bitmap) and !mod.mtmd.mtmd_support_audio(self.mctx)) {
            mod.helper.logErr("mtmd_helper_gen_audio: mmproj has no speaker/audio encoder\n", .{});
            return false;
        }
        const marker = std.mem.span(mod.mtmd.mtmd_get_marker(self.mctx));
        const text: mod.mtmd.InputText = .{ .text = marker.ptr, .text_len = marker.len, .add_special = false, .parse_special = true };
        const chunks = mod.mtmd.mtmd_input_chunks_init();
        const bptr: [1]*const mod.mtmd.Bitmap = .{bitmap};
        var ok = mod.mtmd.mtmd_tokenize(self.mctx, chunks, &text, &bptr, 1) == 0;
        if (ok) {
            ok = false;
            var i: usize = 0;
            while (i < mod.mtmd.mtmd_input_chunks_size(chunks)) : (i += 1) {
                const chunk = mod.mtmd.mtmd_input_chunks_get(chunks, i).?;
                if (mod.mtmd.mtmd_input_chunk_get_type(chunk) != .audio) continue;
                if (mod.mtmd.mtmd_encode_chunk(self.mctx, chunk) != 0) {
                    mod.helper.logErr("mtmd_helper_gen_audio: speaker encode failed\n", .{});
                    break;
                }
                const embd = mod.mtmd.mtmd_get_output_embd(self.mctx);
                const n = @as(usize, @intCast(llama.api.model.llama_model_n_embd_inp(self.model))) *% mod.mtmd.mtmd_input_chunk_get_n_tokens(chunk);
                out.clearRetainingCapacity();
                if (n != 0) out.appendSlice(std.heap.c_allocator, embd.?[0..n]) catch oom();
                ok = true;
                break;
            }
        }
        mod.mtmd.mtmd_input_chunks_free(chunks);
        return ok;
    }

    /// Ports `step_prompt` and `step_prompt` (mtmd-helper-gen.cpp:359, 723
    /// @1579b0254), the same in both pipelines: at most `n_batch` tokens of the prompt batch.
    fn stepPrompt(self: *const Base, st: *PromptState, pos: *c_int, n_batch: i32) i32 {
        mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper-gen.cpp", 360, "n_batch > 0");
        if (st.prompt_pos >= st.n_prompt) return 0;
        const n_tokens_batch = @min(n_batch, st.n_prompt - st.prompt_pos);

        const is_last_batch = (st.prompt_pos + n_tokens_batch) == st.n_prompt;
        if (is_last_batch) st.prompt_batch.?.logits.items[@intCast(st.prompt_pos + n_tokens_batch - 1)] = 1;

        if (llama.api.context.llama_process(self.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, st.prompt_batch.?.render(self.lctx, st.prompt_pos, n_tokens_batch)) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt decode failed\n", .{});
            return -1;
        }

        pos.* += n_tokens_batch;
        st.prompt_pos += n_tokens_batch;

        if (st.prompt_pos >= st.n_prompt) {
            // prompt fully processed, its embedding buffer is no longer needed
            st.dropBatch();
            st.prompt_embd_buf.clearRetainingCapacity();
            return 0;
        }
        return st.n_prompt - st.prompt_pos;
    }

    /// Ports `get_output`, `get_output` and `get_output` (mtmd-helper-gen.cpp:125,
    /// 442, 803 @1579b0254), one per pipeline but soprano's, after their flush:
    /// everything, or with `so.stream` only what is new since the last call.
    fn getOutput(self: *const Base, audio_pcm: *const std.ArrayList(f32), out_type: OutType, out_buf: *std.ArrayList(u8), so: *StreamOut, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        if (!so.stream) {
            if (out_n_samples) |p| p.* = @intCast(audio_pcm.items.len);
            if (out_type == .pcm) {
                out_data.* = if (audio_pcm.capacity == 0) null else @ptrCast(audio_pcm.items.ptr);
                out_data_len.* = audio_pcm.items.len * @sizeOf(f32);
                return 0;
            }
            out_buf.clearRetainingCapacity();
            if (!writeWav16(out_buf, audio_pcm.items, self.info.sample_rate, 1)) {
                mod.helper.logErr("mtmd_helper_gen_audio: output too large for WAV\n", .{});
                return 1;
            }
            out_data.* = if (out_buf.capacity == 0) null else out_buf.items.ptr;
            out_data_len.* = out_buf.items.len;
            return 0;
        }

        // streaming: only return audio produced since the previous call
        const n_new = audio_pcm.items.len - so.pcm_sent;
        if (out_n_samples) |p| p.* = @intCast(n_new);

        if (out_type == .pcm) {
            out_data.* = if (audio_pcm.capacity == 0) null else @ptrCast(audio_pcm.items.ptr + so.pcm_sent);
            out_data_len.* = n_new * @sizeOf(f32);
            so.pcm_sent = audio_pcm.items.len;
            return 0;
        }

        out_buf.clearRetainingCapacity();
        if (!so.wav_header_sent) {
            writeWav16Header(out_buf, std.math.maxInt(u32), self.info.sample_rate, 1);
            so.wav_header_sent = true;
        }
        appendWav16Pcm(out_buf, audio_pcm.items[so.pcm_sent..]);
        so.pcm_sent = audio_pcm.items.len;
        out_data.* = if (out_buf.capacity == 0) null else out_buf.items.ptr;
        out_data_len.* = out_buf.items.len;
        return 0;
    }

    /// `h_state_buf.assign(he, he + n_embd)` from the last output row.
    fn takeHState(self: *const Base, h_state_buf: *std.ArrayList(f32)) [*]const f32 {
        const he = llama.api.context.llama_get_embeddings_ith(self.lctx, -1);
        h_state_buf.clearRetainingCapacity();
        h_state_buf.appendSlice(std.heap.c_allocator, he.?[0..self.nE()]) catch oom();
        return h_state_buf.items.ptr;
    }
};

/// The prompt-decode state both pipelines keep.
const PromptState = struct {
    prompt_embd_buf: std.ArrayList(f32) = .empty,
    prompt_batch: ?*mod.helper.EmbdBatch = null,
    n_prompt: c_int = 0,
    prompt_pos: c_int = 0,

    fn dropBatch(self: *PromptState) void {
        if (self.prompt_batch) |b| b.destroy();
        self.prompt_batch = null;
    }

    fn reset(self: *PromptState) void {
        self.prompt_embd_buf.clearRetainingCapacity();
        self.dropBatch();
        self.n_prompt = 0;
        self.prompt_pos = 0;
    }

    fn deinit(self: *PromptState) void {
        self.dropBatch();
        self.prompt_embd_buf.deinit(std.heap.c_allocator);
    }
};

/// `vec.assign(p, p + n)`.
fn assign(comptime T: type, list: *std.ArrayList(T), p: ?[*]const T, n: usize) void {
    list.clearRetainingCapacity();
    if (n != 0) list.appendSlice(std.heap.c_allocator, p.?[0..n]) catch oom();
}

// -----------------------------------------------------------------------------
// Qwen3-TTS

/// Ports `qwen3tts_gen_audio_pipeline` (mtmd-helper-gen.cpp:199 @1579b0254):
/// the backbone samples codec 0, the code predictor gives the other 15
/// codebooks, then code2wav decodes them to PCM.
const Qwen3tts = struct {
    base: Base,

    // vocab specials fixed across the whole session, looked up once
    specials_ok: bool = false,
    codec_0: llama.impl.llama_c.llama_token = token_null,
    codec_bos: llama.impl.llama_c.llama_token = token_null,
    codec_eos: llama.impl.llama_c.llama_token = token_null,
    codec_pad: llama.impl.llama_c.llama_token = token_null,
    c_think: llama.impl.llama_c.llama_token = token_null,
    c_think_b: llama.impl.llama_c.llama_token = token_null,
    c_think_e: llama.impl.llama_c.llama_token = token_null,
    tts_pad: llama.impl.llama_c.llama_token = token_null,
    tts_bos: llama.impl.llama_c.llama_token = token_null,
    tts_eos: llama.impl.llama_c.llama_token = token_null,
    tok_embd: std.ArrayList(f32) = .empty, // whole token embedding matrix, n_vocab * n_embd

    // must match hparams.wav_tfm_swa hardcoded in mtmd-model.cpp
    window_frames: usize = 72,

    // per-generation state, cleared by reset()
    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    mrope: bool = false,
    pos: c_int = 0,
    prompt: PromptState = .{},
    top_k: i32 = 50,
    top_p: f32 = 1.0,
    codes_buf: std.ArrayList(i32) = .empty,
    next_window_frames: usize = 72, // the first window leaves room for the reference codes
    audio_pcm: std.ArrayList(f32) = .empty,
    overlay: std.ArrayList(f32) = .empty,
    h_state_buf: std.ArrayList(f32) = .empty,
    out_type: OutType = .wav,
    out_buf: std.ArrayList(u8) = .empty,
    so: StreamOut = .{},

    fn deinit(self: *Qwen3tts) void {
        self.base.deinit();
        self.tok_embd.deinit(std.heap.c_allocator);
        self.prompt.deinit();
        self.codes_buf.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.overlay.deinit(std.heap.c_allocator);
        self.h_state_buf.deinit(std.heap.c_allocator);
        self.out_buf.deinit(std.heap.c_allocator);
    }

    /// `reset` (mtmd-helper-gen.cpp:203 @1579b0254).
    fn reset(self: *Qwen3tts) void {
        self.seq_id = 0;
        self.pos = 0;
        self.codes_buf.clearRetainingCapacity();
        self.next_window_frames = self.window_frames;
        self.base.dropGenState();
        self.audio_pcm.clearRetainingCapacity();
        self.overlay.clearRetainingCapacity();
        self.h_state_buf.clearRetainingCapacity();
        self.out_buf.clearRetainingCapacity();
        self.prompt.reset();
        self.so.reset();
    }

    fn row(self: *const Qwen3tts, t: llama.impl.llama_c.llama_token) []const f32 {
        const n_e = self.base.nE();
        const k: usize = @intCast(t);
        return self.tok_embd.items[k * n_e .. (k + 1) * n_e];
    }

    /// `sum_row` and `sum_vec` (mtmd-helper-gen.cpp:258, 263 @1579b0254),
    /// appended to `dst`.
    fn pushSum(self: *const Qwen3tts, dst: *std.ArrayList(f32), a: llama.impl.llama_c.llama_token, vb: []const f32) void {
        const va = self.row(a);
        dst.ensureUnusedCapacity(std.heap.c_allocator, va.len) catch oom();
        for (va, 0..) |x, i| dst.appendAssumeCapacity(x + vb[i]);
    }

    /// The `tokenize` lambda (mtmd-helper-gen.cpp:272 @1579b0254) of
    /// `set_input`: the tokens of `text`, specials parsed, none on failure.
    /// The caller frees the slice.
    fn tokenize(self: *const Qwen3tts, text: []const u8) []llama.impl.llama_c.llama_token {
        const tokens = std.heap.c_allocator.alloc(llama.impl.llama_c.llama_token, text.len + 16) catch oom();
        @memset(tokens, 0);
        const n = llama.api.vocab.llama_tokenize(self.base.vocab, text.ptr, @truncate(@as(isize, @intCast(text.len))), tokens.ptr, @truncate(@as(isize, @intCast(tokens.len))), false, true);
        return std.heap.c_allocator.realloc(tokens, if (n < 0) 0 else @intCast(n)) catch oom();
    }

    /// `set_input` (mtmd-helper-gen.cpp:222 @1579b0254).
    fn setInput(self: *Qwen3tts, inp: *const Inp) i32 {
        self.reset();
        self.seq_id = inp.seq_id;

        if (!self.ensureCache()) return 1;

        const lang_in: []const u8 = if (inp.lang != null and inp.lang.?[0] != 0) std.mem.span(inp.lang.?) else "english";
        const lang = ttsResolveLang(lang_in);
        const piece = std.mem.concat(std.heap.c_allocator, u8, &.{ "<|codec_language_", lang, "|>" }) catch oom();
        defer std.heap.c_allocator.free(piece);
        const c_lang = findSpecialToken(self.base.vocab, piece);
        if (c_lang == token_null) {
            const lang_z = std.heap.c_allocator.dupeSentinel(u8, lang, 0) catch oom();
            defer std.heap.c_allocator.free(lang_z);
            mod.helper.logErr("mtmd_helper_gen_audio: unknown language '%s'\n", .{lang_z.ptr});
            return 1;
        }

        var speaker_embd: std.ArrayList(f32) = .empty;
        defer speaker_embd.deinit(std.heap.c_allocator);
        if (inp.speaker_ref) |sr| {
            mod.mtmd.mtmd_bitmap_set_transcript(sr, inp.speaker_ref_text);
            if (!self.base.encodeSpeaker(sr, &speaker_embd)) return 1;
        }

        const n_e = self.base.nE();

        // cloning with the reference transcript continues the reference speech, see generate_icl_prompt() upstream
        const has_ref_text = inp.speaker_ref_text != null and inp.speaker_ref_text.?[0] != 0;
        const n_ref_frames: usize = if (speaker_embd.items.len == 0) 0 else speaker_embd.items.len / n_e -% 1;
        const icl = has_ref_text and n_ref_frames > 0;
        if (has_ref_text and !icl) {
            mod.helper.logWrn("mtmd_helper_gen_audio: no reference codes (mmproj without reference encoder, or clip too long), cloning from the speaker embedding only\n", .{});
        }

        // upstream chat wrap, then slices: [0:3] role, [3:-5] utterance body
        const prompt_text: []const u8 = if (inp.prompt_len == 0) "" else inp.prompt.?[0..inp.prompt_len];
        const full = std.mem.concat(std.heap.c_allocator, u8, &.{ "<|im_start|>assistant\n", prompt_text, "<|im_end|>\n<|im_start|>assistant\n" }) catch oom();
        defer std.heap.c_allocator.free(full);
        const ids = self.tokenize(full);
        defer std.heap.c_allocator.free(ids);
        const n_ids: c_int = @intCast(ids.len);
        if (n_ids < 8) {
            mod.helper.logErr("mtmd_helper_gen_audio: tokenization failed\n", .{});
            return 1;
        }

        // the reference transcript goes before the text, with the same chat wrap minus the next turn: slices [3:-2]
        var ref_all: []llama.impl.llama_c.llama_token = &.{};
        defer std.heap.c_allocator.free(ref_all);
        var ref_ids: []const llama.impl.llama_c.llama_token = &.{};
        if (icl) {
            const ref_text = std.mem.concat(std.heap.c_allocator, u8, &.{ "<|im_start|>assistant\n", std.mem.span(inp.speaker_ref_text.?), "<|im_end|>\n" }) catch oom();
            defer std.heap.c_allocator.free(ref_text);
            ref_all = self.tokenize(ref_text);
            if (ref_all.len < 6) {
                mod.helper.logErr("mtmd_helper_gen_audio: tokenization of the reference text failed\n", .{});
                return 1;
            }
            ref_ids = ref_all[3 .. ref_all.len - 2];
        }

        // the prompt rows, flattened straight into the embedding buffer
        const buf = &self.prompt.prompt_embd_buf;
        buf.clearRetainingCapacity();
        var n_rows: c_int = 0;
        for (0..3) |i| {
            buf.appendSlice(std.heap.c_allocator, self.row(ids[i])) catch oom();
            n_rows += 1;
        }
        for ([_]llama.impl.llama_c.llama_token{ self.c_think, self.c_think_b, c_lang, self.c_think_e }) |t| {
            self.pushSum(buf, self.tts_pad, self.row(t));
            n_rows += 1;
        }
        if (speaker_embd.items.len != 0) {
            self.pushSum(buf, self.tts_pad, speaker_embd.items);
            n_rows += 1;
        }
        self.pushSum(buf, self.tts_bos, self.row(self.codec_pad));
        n_rows += 1;
        for (ref_ids) |t| {
            self.pushSum(buf, t, self.row(self.codec_pad));
            n_rows += 1;
        }
        var i: c_int = 3;
        while (i < n_ids - 5) : (i += 1) {
            self.pushSum(buf, ids[@intCast(i)], self.row(self.codec_pad));
            n_rows += 1;
        }
        self.pushSum(buf, self.tts_eos, self.row(self.codec_pad));
        self.pushSum(buf, self.tts_pad, self.row(self.codec_bos));
        n_rows += 2;
        // the reference frames, as if the talker had just spoken them
        if (icl) {
            for (0..n_ref_frames) |f| {
                self.pushSum(buf, self.tts_pad, speaker_embd.items[(f + 1) * n_e ..][0..n_e]);
                n_rows += 1;
            }
        }

        self.prompt.n_prompt = n_rows;
        std.debug.assert(buf.items.len == @as(usize, @intCast(n_rows)) * n_e);

        // the talker uses the qwen3vl interleaved mrope, all sections are equal for a text/codec stream
        const rope = llama.api.model.llama_model_rope_type(self.base.model);
        self.mrope = rope == llama.impl.llama_c.LLAMA_ROPE_TYPE_MROPE or rope == llama.impl.llama_c.LLAMA_ROPE_TYPE_IMROPE;
        const n_pos_per_embd: c_int = if (self.mrope) 4 else 1;

        self.prompt.dropBatch();
        self.prompt.prompt_batch = mod.helper.EmbdBatch.create(buf.items.ptr, n_rows, n_pos_per_embd, self.base.n_embd);
        if (self.mrope) self.prompt.prompt_batch.?.setPositionMrope1d(0, self.seq_id) else self.prompt.prompt_batch.?.setPositionNormal(0, self.seq_id);
        self.prompt.prompt_pos = 0;

        self.pos = 0;
        const def = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        self.top_k = if (inp.top_k > 0) inp.top_k else def.top_k;
        self.top_p = if (inp.top_p > 0) inp.top_p else def.top_p;
        self.out_type = inp.out_type;
        self.so.stream = inp.stream;
        if (!self.base.initGenState(inp.seed)) return 1;
        // the decoder continues from the reference codes of the encode above
        if (icl) {
            if (mod.mtmd.mtmd_gen_state_set_ref(self.base.mctx, self.base.gen_state.?) != 0) return 1;
            self.next_window_frames = self.window_frames - @min(n_ref_frames, self.window_frames - 1);
        }

        // the prompt above holds the whole text stream up to tts_eos, so every generated
        // frame adds tts_pad on top of the codes embedding
        assign(f32, &self.overlay, self.row(self.tts_pad).ptr, n_e);

        return 0;
    }

    /// `step_gen` (mtmd-helper-gen.cpp:388 @1579b0254).
    fn stepGen(self: *Qwen3tts, sampled: llama.impl.llama_c.llama_token, h_state_in: ?[*]const f32, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        if (sampled == token_null) {
            mod.helper.logErr("mtmd_helper_gen_audio: qwen3tts requires a token sampled from the backbone\n", .{});
            return 1;
        }

        // backbone signals end-of-speech with a token, no frame for this step
        if (sampled == self.codec_eos or llama.api.vocab.llama_vocab_is_eog(self.base.vocab, sampled)) {
            out_stop.* = true;
            h_state_out.* = null;
            return 0;
        }

        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_code;
        inp.code0 = sampled -% self.codec_0;
        inp.embd = @constCast(h_state_in);
        inp.top_k = self.top_k;
        inp.top_p = self.top_p;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: gen_code process failed\n", .{});
            return 1;
        }

        if (out.n_codes != 0) self.codes_buf.appendSlice(std.heap.c_allocator, out.codes.?[0..out.n_codes]) catch oom();
        if (out.n_codes > 0 and self.codes_buf.items.len / out.n_codes >= self.next_window_frames) {
            if (!self.flushGenWav()) return 1;
        }

        const n_e = self.base.nE();
        const fb = std.heap.c_allocator.alloc(f32, n_e) catch oom();
        defer std.heap.c_allocator.free(fb);
        @memcpy(fb, out.embd.?[0..n_e]);
        for (fb, 0..) |*x, k| x.* += self.overlay.items[k];

        const n_pos_per_embd: c_int = if (self.mrope) 4 else 1;
        const batch_embd = mod.helper.EmbdBatch.create(fb.ptr, 1, n_pos_per_embd, self.base.n_embd);
        defer batch_embd.destroy();
        if (self.mrope) batch_embd.setPositionMrope1d(self.pos, self.seq_id) else batch_embd.setPositionNormal(self.pos, self.seq_id);
        batch_embd.logits.items[0] = 1;
        self.pos += 1;

        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch_embd.render(self.base.lctx, 0, 1)) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return 1;
        }

        h_state_out.* = self.base.takeHState(&self.h_state_buf);
        return 0;
    }

    /// `get_output` (mtmd-helper-gen.cpp:442 @1579b0254).
    fn getOutput(self: *Qwen3tts, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        // one-shot call: force out whatever's left, regardless of window_frames
        if (!self.so.stream and !self.flushGenWav()) return 1;
        return self.base.getOutput(&self.audio_pcm, self.out_type, &self.out_buf, &self.so, out_data, out_data_len, out_n_samples);
    }

    /// `flush` (mtmd-helper-gen.cpp:493 @1579b0254).
    fn flush(self: *Qwen3tts) i32 {
        return if (self.flushGenWav()) 0 else 1;
    }

    /// `ensure_cache` (mtmd-helper-gen.cpp:498 @1579b0254).
    fn ensureCache(self: *Qwen3tts) bool {
        if (self.specials_ok) return true;
        const v = self.base.vocab;
        self.codec_0 = findSpecialToken(v, "<|codec_0|>");
        self.codec_bos = findSpecialToken(v, "<|codec_bos|>");
        self.codec_eos = findSpecialToken(v, "<|codec_eos_token|>");
        self.codec_pad = findSpecialToken(v, "<|codec_pad|>");
        self.c_think = findSpecialToken(v, "<|codec_think|>");
        self.c_think_b = findSpecialToken(v, "<|codec_think_bos|>");
        self.c_think_e = findSpecialToken(v, "<|codec_think_eos|>");
        self.tts_pad = findSpecialToken(v, "<tts_pad>");
        self.tts_bos = findSpecialToken(v, "<tts_text_bos>");
        self.tts_eos = findSpecialToken(v, "<tts_text_eod>");
        for ([_]llama.impl.llama_c.llama_token{ self.codec_0, self.codec_bos, self.codec_eos, self.codec_pad, self.c_think, self.c_think_b, self.c_think_e, self.tts_pad, self.tts_bos, self.tts_eos }) |t| {
            if (t == token_null) {
                mod.helper.logErr("mtmd_helper_gen_audio: missing a required special token in vocab\n", .{});
                return false;
            }
        }
        if (!self.base.loadTokEmbd(&self.tok_embd)) return false;
        self.specials_ok = true;
        return true;
    }

    /// `flush_gen_wav` (mtmd-helper-gen.cpp:535 @1579b0254): one GEN_WAV
    /// call over the buffered codes, state carried across batches.
    fn flushGenWav(self: *Qwen3tts) bool {
        if (self.codes_buf.items.len == 0) return true;
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_wav;
        inp.codes = self.codes_buf.items.ptr;
        inp.n_codes = self.codes_buf.items.len;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: gen_wav process failed\n", .{});
            return false;
        }
        if (out.n_samples != 0) self.audio_pcm.appendSlice(std.heap.c_allocator, out.audio.?[0..out.n_samples]) catch oom();
        self.codes_buf.clearRetainingCapacity();
        self.next_window_frames = self.window_frames;
        return true;
    }
};

// -----------------------------------------------------------------------------
// pocket-tts

/// Ports `pockettts_pack_settings` (mtmd-helper-gen.cpp:597 @1579b0254):
/// settings that live only in the reference's per-pack yaml.
const PackSettings = struct {
    frames_after_eos: c_int = 0,
    pad_short_text: bool = false,
};

/// Ports `pockettts_pack` (mtmd-helper-gen.cpp:602 @1579b0254).
fn pocketttsPack(variant: ?[*:0]const u8) PackSettings {
    const packs = [_]struct { []const u8, PackSettings }{
        .{ "english", .{ .frames_after_eos = 0, .pad_short_text = false } },
        .{ "english_2026-01", .{ .frames_after_eos = 0, .pad_short_text = true } },
        .{ "english_2026-04", .{ .frames_after_eos = 0, .pad_short_text = false } },
        .{ "french_24l", .{ .frames_after_eos = 8, .pad_short_text = false } },
        .{ "italian", .{ .frames_after_eos = 0, .pad_short_text = false } },
    };
    const v: [*:0]const u8 = variant orelse "";
    for (packs) |p| if (std.mem.eql(u8, p[0], std.mem.span(v))) return p[1];
    mod.helper.logWrn("mtmd_helper_gen_audio: no tuned settings for pocket-tts variant \"%s\"\n", .{v});
    return .{};
}

const TokenList = std.ArrayList(llama.impl.llama_c.llama_token);

fn freeLists(lists: *std.ArrayList(TokenList)) void {
    for (lists.items) |*l| l.deinit(std.heap.c_allocator);
    lists.deinit(std.heap.c_allocator);
}

/// Ports `pockettts_gen_audio_pipeline` (mtmd-helper-gen.cpp:621
/// @1579b0254): the backbone emits no token; the flow net turns each hidden
/// state into a latent, and the end-of-speech head lives in the mmproj.
const Pockettts = struct {
    base: Base,

    pack: PackSettings = .{},
    temp: f32 = -1.0, // the caller's flow noise scale, < 0 for the model default
    specials_ok: bool = false,
    bos_before_voice: llama.impl.llama_c.llama_token = token_null,
    audio_bos: llama.impl.llama_c.llama_token = token_null,
    tok_embd: std.ArrayList(f32) = .empty,

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    pos: c_int = 0,
    prompt: PromptState = .{},
    seed: u32 = std.math.maxInt(u32),
    // end-of-speech is latched, then a few more frames are generated as tail padding
    step_idx: c_int = 0,
    eos_step: c_int = -1,
    frames_after_eos: c_int = 3,
    chunks: std.ArrayList(TokenList) = .empty,
    chunk_idx: usize = 0,
    n_voice_pos: c_int = 0, // KV positions held by the voice conditioning
    chunk_budget: c_int = 0,

    // latents are decoded a window at a time, the decoder state bridges the windows
    window_frames: usize = 8,
    feats_buf: std.ArrayList(f32) = .empty,
    audio_pcm: std.ArrayList(f32) = .empty,
    h_state_buf: std.ArrayList(f32) = .empty,
    out_type: OutType = .wav,
    out_buf: std.ArrayList(u8) = .empty,
    so: StreamOut = .{},

    const max_chunk_tokens: c_int = 50; // MAX_TOKEN_PER_CHUNK in the reference
    const frame_rate: f64 = 12.5;

    fn deinit(self: *Pockettts) void {
        self.base.deinit();
        self.tok_embd.deinit(std.heap.c_allocator);
        self.prompt.deinit();
        freeLists(&self.chunks);
        self.feats_buf.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.h_state_buf.deinit(std.heap.c_allocator);
        self.out_buf.deinit(std.heap.c_allocator);
    }

    /// `reset` (mtmd-helper-gen.cpp:625 @1579b0254).
    fn reset(self: *Pockettts) void {
        self.seq_id = 0;
        self.pos = 0;
        self.feats_buf.clearRetainingCapacity();
        self.base.dropGenState();
        self.audio_pcm.clearRetainingCapacity();
        self.h_state_buf.clearRetainingCapacity();
        self.out_buf.clearRetainingCapacity();
        self.prompt.reset();
        self.step_idx = 0;
        self.eos_step = -1;
        for (self.chunks.items) |*l| l.deinit(std.heap.c_allocator);
        self.chunks.clearRetainingCapacity();
        self.chunk_idx = 0;
        self.n_voice_pos = 0;
        self.chunk_budget = 0;
        self.so.reset();
    }

    /// `set_input` (mtmd-helper-gen.cpp:648 @1579b0254).
    fn setInput(self: *Pockettts, inp: *const Inp) i32 {
        self.reset();
        self.seq_id = inp.seq_id;

        if (!self.ensureCache()) return 1;

        var voice: std.ArrayList(f32) = .empty;
        defer voice.deinit(std.heap.c_allocator);
        if (inp.speaker_ref) |sr| {
            if (!self.base.encodeSpeaker(sr, &voice)) return 1;
        }

        self.pack = pocketttsPack(self.base.info.model_variant);

        const prompt_text: []const u8 = if (inp.prompt_len == 0) "" else inp.prompt.?[0..inp.prompt_len];
        const text = prepareText(prompt_text, self.pack.pad_short_text);
        defer std.heap.c_allocator.free(text);
        if (text.len == 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: empty prompt\n", .{});
            return 1;
        }

        var ids: TokenList = .empty;
        defer ids.deinit(std.heap.c_allocator);
        ids.appendNTimes(std.heap.c_allocator, 0, text.len + 16) catch oom();
        const n_ids = llama.api.vocab.llama_tokenize(self.base.vocab, text.ptr, @truncate(@as(isize, @intCast(text.len))), ids.items.ptr, @truncate(@as(isize, @intCast(ids.items.len))), false, false);
        if (n_ids <= 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: tokenization failed\n", .{});
            return 1;
        }
        ids.shrinkRetainingCapacity(@intCast(n_ids));

        // long inputs degrade badly, so each chunk restarts from the voice conditioning
        // see split_into_best_sentences() in the reference
        freeLists(&self.chunks);
        self.chunks = self.splitChunks(ids.items);
        self.chunk_idx = 0;
        if (self.chunks.items.len > 1) {
            mod.helper.logInf("mtmd_helper_gen_audio: %d tokens split into %zu chunks\n", .{ n_ids, self.chunks.items.len });
        }

        const n_e = self.base.nE();
        const buf = &self.prompt.prompt_embd_buf;

        // sequence order is voice, then text, then the audio BOS that starts generation
        if (voice.items.len != 0) {
            mod.impl.ggmlAssert(voice.items.len % n_e == 0, "mtmd-helper-gen.cpp", 693, "voice.size() % (size_t) n_e == 0");
            if (self.bos_before_voice != token_null) self.pushEmbdRow(buf, self.bos_before_voice);
            buf.appendSlice(std.heap.c_allocator, voice.items) catch oom();
        }
        // every later chunk rewinds to here and re-prompts, so the voice stays primed
        self.n_voice_pos = @intCast(buf.items.len / n_e);

        for (self.chunks.items[0].items) |t| self.pushEmbdRow(buf, t);
        self.pushEmbdRow(buf, self.audio_bos);
        self.armChunkBudget(0);

        self.prompt.n_prompt = @intCast(buf.items.len / n_e);
        self.prompt.dropBatch();
        self.prompt.prompt_batch = mod.helper.EmbdBatch.create(buf.items.ptr, self.prompt.n_prompt, 1, self.base.n_embd);
        self.prompt.prompt_batch.?.setPositionNormal(0, self.seq_id);
        self.prompt.prompt_pos = 0;

        self.temp = inp.temp;
        self.out_type = inp.out_type;
        self.so.stream = inp.stream;
        if (!self.base.initGenState(inp.seed)) return 1;

        return 0;
    }

    /// `step_gen` (mtmd-helper-gen.cpp:750 @1579b0254). `sampled` is unused:
    /// the backbone output is continuous.
    fn stepGen(self: *Pockettts, h_state_in: ?[*]const f32, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_code;
        inp.embd = @constCast(h_state_in);
        if (self.temp >= 0.0) inp.temp = self.temp;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: flow decode failed\n", .{});
            return 1;
        }
        if (out.is_eos and self.eos_step < 0) self.eos_step = self.step_idx;
        // the frame of the stopping step is discarded, matching _autoregressive_generation().
        // the budget is the reference's fallback for a chunk whose eos head never fires
        const chunk_done = (self.eos_step >= 0 and self.step_idx >= self.eos_step + self.frames_after_eos) or
            self.step_idx >= self.chunk_budget;
        if (chunk_done) {
            if (self.eos_step < 0) {
                mod.helper.logWrn("mtmd_helper_gen_audio: chunk %zu hit its budget without end-of-speech\n", .{self.chunk_idx});
            }
            return self.finishChunk(h_state_out, out_stop);
        }

        if (out.n_feats != 0) self.feats_buf.appendSlice(std.heap.c_allocator, out.feats.?[0..out.n_feats]) catch oom();
        self.step_idx += 1;
        if (out.n_feats > 0 and self.feats_buf.items.len / out.n_feats >= self.window_frames) {
            if (!self.flushGenWav()) return 1;
        }

        const batch_embd = mod.helper.EmbdBatch.create(out.embd, 1, 1, self.base.n_embd);
        defer batch_embd.destroy();
        batch_embd.setPositionNormal(self.pos, self.seq_id);
        batch_embd.logits.items[0] = 1;
        self.pos += 1;

        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch_embd.render(self.base.lctx, 0, 1)) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return 1;
        }

        h_state_out.* = self.base.takeHState(&self.h_state_buf);
        return 0;
    }

    /// `get_output` (mtmd-helper-gen.cpp:803 @1579b0254).
    fn getOutput(self: *Pockettts, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        // one-shot call: force out whatever's left, regardless of window_frames
        if (!self.so.stream and !self.flushGenWav()) return 1;
        return self.base.getOutput(&self.audio_pcm, self.out_type, &self.out_buf, &self.so, out_data, out_data_len, out_n_samples);
    }

    /// `flush` (mtmd-helper-gen.cpp:854 @1579b0254).
    fn flush(self: *Pockettts) i32 {
        return if (self.flushGenWav()) 0 else 1;
    }

    /// `ensure_cache` (mtmd-helper-gen.cpp:859 @1579b0254).
    fn ensureCache(self: *Pockettts) bool {
        if (self.specials_ok) return true;
        // bos_before_voice is optional, some packs do not insert it
        self.bos_before_voice = findSpecialToken(self.base.vocab, "<|bos_before_voice|>");
        self.audio_bos = findSpecialToken(self.base.vocab, "<|audio_bos|>");
        if (self.audio_bos == token_null) {
            mod.helper.logErr("mtmd_helper_gen_audio: missing <|audio_bos|> in vocab\n", .{});
            return false;
        }
        if (!self.base.loadTokEmbd(&self.tok_embd)) return false;
        const n_tok_embd: u32 = @intCast(self.tok_embd.items.len);
        mod.impl.ggmlAssert(self.base.n_embd > 0 and n_tok_embd % @as(u32, @bitCast(self.base.n_embd)) == 0, "mtmd-helper-gen.cpp", 880, "n_embd > 0 && n_tok_embd % (uint32_t) n_embd == 0");
        self.specials_ok = true;
        return true;
    }

    /// `push_embd_row` (mtmd-helper-gen.cpp:886 @1579b0254): the table can
    /// be shorter than the vocab, so the row lookup is bounded.
    fn pushEmbdRow(self: *const Pockettts, dst: *std.ArrayList(f32), t: llama.impl.llama_c.llama_token) void {
        const n_e = self.base.nE();
        const n_rows = self.tok_embd.items.len / n_e;
        mod.impl.ggmlAssert(t >= 0 and @as(usize, @intCast(t)) < n_rows, "mtmd-helper-gen.cpp", 888, "t >= 0 && (size_t) t < n_rows");
        const k: usize = @intCast(t);
        dst.appendSlice(std.heap.c_allocator, self.tok_embd.items[k * n_e .. (k + 1) * n_e]) catch oom();
    }

    /// `punct_ids` (mtmd-helper-gen.cpp:896 @1579b0254): the token ids of
    /// the pieces the reference splits on, without the dummy prefix.
    fn punctIds(self: *const Pockettts, s: [:0]const u8) TokenList {
        var ids: [16]llama.impl.llama_c.llama_token = @splat(0);
        const n = llama.api.vocab.llama_tokenize(self.base.vocab, s.ptr, @intCast(s.len), &ids, ids.len, false, false);
        var out: TokenList = .empty;
        if (n <= 1) return out;
        out.appendSlice(std.heap.c_allocator, ids[1..@intCast(n)]) catch oom();
        return out;
    }

    /// `split_on` (mtmd-helper-gen.cpp:906 @1579b0254): cut after runs of
    /// boundary tokens, so punctuation stays with the sentence it ends.
    fn splitOn(ids: []const llama.impl.llama_c.llama_token, boundary: []const llama.impl.llama_c.llama_token) std.ArrayList(TokenList) {
        var out: std.ArrayList(TokenList) = .empty;
        var start: usize = 0;
        var prev_was_boundary = false;
        for (ids, 0..) |id, i| {
            const is_boundary = std.mem.indexOfScalar(llama.impl.llama_c.llama_token, boundary, id) != null;
            if (!is_boundary and prev_was_boundary) {
                var seg: TokenList = .empty;
                seg.appendSlice(std.heap.c_allocator, ids[start..i]) catch oom();
                out.append(std.heap.c_allocator, seg) catch oom();
                start = i;
            }
            prev_was_boundary = is_boundary;
        }
        var last: TokenList = .empty;
        last.appendSlice(std.heap.c_allocator, ids[start..]) catch oom();
        out.append(std.heap.c_allocator, last) catch oom();
        return out;
    }

    /// `split_chunks` (mtmd-helper-gen.cpp:923 @1579b0254).
    fn splitChunks(self: *const Pockettts, ids: []const llama.impl.llama_c.llama_token) std.ArrayList(TokenList) {
        var out: std.ArrayList(TokenList) = .empty;
        if (@as(c_int, @intCast(ids.len)) <= max_chunk_tokens) {
            var one: TokenList = .empty;
            one.appendSlice(std.heap.c_allocator, ids) catch oom();
            out.append(std.heap.c_allocator, one) catch oom();
            return out;
        }
        var eos_punct = self.punctIds(".!...?");
        defer eos_punct.deinit(std.heap.c_allocator);
        var mid_punct = self.punctIds(",;:");
        defer mid_punct.deinit(std.heap.c_allocator);

        // oversized sentences are split again on weaker punctuation, else words get skipped
        var segments: std.ArrayList(TokenList) = .empty;
        defer freeLists(&segments);
        var by_eos = splitOn(ids, eos_punct.items);
        defer by_eos.deinit(std.heap.c_allocator); // its lists move into segments
        for (by_eos.items) |seg| {
            if (@as(c_int, @intCast(seg.items.len)) <= max_chunk_tokens) {
                segments.append(std.heap.c_allocator, seg) catch oom();
                continue;
            }
            var sub = splitOn(seg.items, mid_punct.items);
            defer sub.deinit(std.heap.c_allocator);
            if (sub.items.len > 1) {
                var moved = seg;
                moved.deinit(std.heap.c_allocator);
                segments.appendSlice(std.heap.c_allocator, sub.items) catch oom();
            } else {
                for (sub.items) |*s| s.deinit(std.heap.c_allocator);
                segments.append(std.heap.c_allocator, seg) catch oom();
            }
        }

        for (segments.items) |*seg| {
            if (seg.items.len == 0) continue;
            if (out.items.len != 0 and @as(c_int, @intCast(out.items[out.items.len - 1].items.len + seg.items.len)) <= max_chunk_tokens) {
                out.items[out.items.len - 1].appendSlice(std.heap.c_allocator, seg.items) catch oom();
            } else {
                out.append(std.heap.c_allocator, seg.*) catch oom();
                seg.* = .empty; // moved
            }
        }
        if (out.items.len == 0) {
            var one: TokenList = .empty;
            one.appendSlice(std.heap.c_allocator, ids) catch oom();
            out.append(std.heap.c_allocator, one) catch oom();
        }
        for (out.items) |ch| {
            if (@as(c_int, @intCast(ch.items.len)) > max_chunk_tokens) {
                mod.helper.logWrn("mtmd_helper_gen_audio: chunk of %zu tokens exceeds the %d token budget, " ++
                    "generation may skip words\n", .{ ch.items.len, max_chunk_tokens });
            }
        }
        return out;
    }

    /// `arm_chunk_budget` (mtmd-helper-gen.cpp:971 @1579b0254):
    /// `_estimate_max_gen_len()` plus the per-chunk tail guess, in frames.
    fn armChunkBudget(self: *Pockettts, idx: usize) void {
        const n_tok: c_int = @intCast(self.chunks.items[idx].items.len);
        self.chunk_budget = @intFromFloat(@ceil((@as(f64, @floatFromInt(n_tok)) / 3.0 + 2.0) * frame_rate));
        // the pack may pin the tail, else the reference guesses it from the word count
        self.frames_after_eos = if (self.pack.frames_after_eos > 0) self.pack.frames_after_eos else if (n_tok <= 6) 5 else 3;
        self.step_idx = 0;
        self.eos_step = -1;
    }

    /// `finish_chunk` (mtmd-helper-gen.cpp:981 @1579b0254): ends the chunk
    /// and re-prompts the next on top of the voice.
    fn finishChunk(self: *Pockettts, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        if (!self.flushGenWav()) return 1;
        // the decoder restarts too, the next chunk's audio is not continuous with this one
        mod.mtmd.mtmd_gen_state_reset(self.base.gen_state.?);

        if (self.chunk_idx + 1 >= self.chunks.items.len) {
            out_stop.* = true;
            h_state_out.* = null;
            return 0;
        }
        self.chunk_idx += 1;

        // drop this chunk's text and audio, keep the voice conditioning
        _ = llama.api.context.llama_memory_seq_rm(llama.api.context.llama_get_memory(self.base.lctx), self.seq_id, self.n_voice_pos, -1);
        self.pos = self.n_voice_pos;

        const n_e = self.base.nE();
        const buf = &self.prompt.prompt_embd_buf;
        buf.clearRetainingCapacity();
        for (self.chunks.items[self.chunk_idx].items) |t| self.pushEmbdRow(buf, t);
        self.pushEmbdRow(buf, self.audio_bos);
        self.armChunkBudget(self.chunk_idx);

        const n_rows: c_int = @intCast(buf.items.len / n_e);
        mod.impl.ggmlAssert(n_rows > 0, "mtmd-helper-gen.cpp", 1008, "n_rows > 0");
        const batch = mod.helper.EmbdBatch.create(buf.items.ptr, n_rows, 1, self.base.n_embd);
        defer batch.destroy();
        batch.setPositionNormal(self.pos, self.seq_id);
        batch.logits.items[@intCast(n_rows - 1)] = 1;
        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(self.base.lctx, 0, n_rows)) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: chunk prompt decode failed\n", .{});
            return 1;
        }
        self.pos += n_rows;
        buf.clearRetainingCapacity();

        h_state_out.* = self.base.takeHState(&self.h_state_buf);
        out_stop.* = false;
        return 0;
    }

    /// `prepare_text` (mtmd-helper-gen.cpp:1027 @1579b0254): the reference's
    /// `prepare_text_prompt()` normalization. The caller owns the text.
    fn prepareText(in: []const u8, pad_short: bool) []u8 {
        var s: std.ArrayList(u8) = .empty;
        s.ensureTotalCapacity(std.heap.c_allocator, in.len + 1) catch oom();
        for (in) |ch| {
            s.appendAssumeCapacity(switch (ch) {
                '\n', '\r' => ' ',
                ';' => ',',
                else => ch,
            });
        }
        const b = std.mem.indexOfNone(u8, s.items, " ") orelse {
            s.deinit(std.heap.c_allocator);
            return std.heap.c_allocator.alloc(u8, 0) catch oom();
        };
        const e = std.mem.lastIndexOfNone(u8, s.items, " ").?;
        var out: std.ArrayList(u8) = .empty;
        out.ensureTotalCapacity(std.heap.c_allocator, e - b + 2 + 8) catch oom();
        out.appendSliceAssumeCapacity(s.items[b .. e + 1]);
        s.deinit(std.heap.c_allocator);
        if (out.items[0] >= 'a' and out.items[0] <= 'z') out.items[0] = out.items[0] - 'a' + 'A';
        const last = out.items[out.items.len - 1];
        if (std.ascii.isAlphanumeric(last)) out.appendAssumeCapacity('.'); // std::isalnum, "C" locale
        if (pad_short and countWords(out.items) < 5) {
            out.insertSlice(std.heap.c_allocator, 0, "        ") catch oom(); // std::string(8, ' ')
        }
        return out.toOwnedSlice(std.heap.c_allocator) catch oom();
    }

    /// `count_words` (mtmd-helper-gen.cpp:1058 @1579b0254).
    fn countWords(s: []const u8) c_int {
        var n: c_int = 0;
        var in_word = false;
        for (s) |ch| {
            if (ch == ' ') {
                in_word = false;
            } else if (!in_word) {
                in_word = true;
                n += 1;
            }
        }
        return n;
    }

    /// `flush_gen_wav` (mtmd-helper-gen.cpp:1073 @1579b0254): decodes the
    /// buffered latents, the mimi decoder state carrying over.
    fn flushGenWav(self: *Pockettts) bool {
        if (self.feats_buf.items.len == 0) return true;
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_wav;
        inp.feats = self.feats_buf.items.ptr;
        inp.n_feats = self.feats_buf.items.len;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: mimi decode failed\n", .{});
            return false;
        }
        if (out.n_samples != 0) self.audio_pcm.appendSlice(std.heap.c_allocator, out.audio.?[0..out.n_samples]) catch oom();
        self.feats_buf.clearRetainingCapacity();
        return true;
    }
};

// -----------------------------------------------------------------------------
// Soprano

/// Ports `soprano_gen_audio_pipeline` (mtmd-helper-gen.cpp:1726
/// @1579b0254): uses the hidden state that predicts each non-EOS token,
/// including the prompt's last state.
const Soprano = struct {
    base: Base,

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    pos: llama.impl.llama_c.llama_pos = 0,
    prompt_pos: c_int = 0,
    prompt: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    features: std.ArrayList(f32) = .empty,
    h_next: std.ArrayList(f32) = .empty,
    audio: std.ArrayList(f32) = .empty,
    wav: std.ArrayList(u8) = .empty,
    out_type: OutType = .wav,
    stream: bool = false,
    decoded: bool = false,
    sent: bool = false,

    fn deinit(self: *Soprano) void {
        self.base.deinit();
        self.prompt.deinit(std.heap.c_allocator);
        self.features.deinit(std.heap.c_allocator);
        self.h_next.deinit(std.heap.c_allocator);
        self.audio.deinit(std.heap.c_allocator);
        self.wav.deinit(std.heap.c_allocator);
    }

    /// `reset` (mtmd-helper-gen.cpp:1730 @1579b0254).
    fn reset(self: *Soprano) void {
        self.prompt.clearRetainingCapacity();
        self.features.clearRetainingCapacity();
        self.h_next.clearRetainingCapacity();
        self.audio.clearRetainingCapacity();
        self.wav.clearRetainingCapacity();
        self.pos = 0;
        self.prompt_pos = 0;
        self.decoded = false;
        self.sent = false;
    }

    /// `set_input` (mtmd-helper-gen.cpp:1742 @1579b0254).
    fn setInput(self: *Soprano, inp: *const Inp) i32 {
        self.reset();
        const lctx = self.base.lctx;
        const vocab = self.base.vocab;
        if (inp.speaker_ref != null or inp.prompt == null or inp.prompt_len == 0 or inp.prompt_len > std.math.maxInt(i32) or
            inp.seq_id < 0 or @as(u32, @bitCast(inp.seq_id)) >= llama.api.context.llama_n_seq_max(lctx))
        {
            mod.helper.logErr("mtmd_helper_gen_audio: soprano requires text, without a speaker reference\n", .{});
            return 1;
        }
        self.seq_id = inp.seq_id;
        self.out_type = inp.out_type;
        self.stream = inp.stream;
        const text = findSpecialToken(vocab, "[TEXT]");
        const start = findSpecialToken(vocab, "[START]");
        const stop = findSpecialToken(vocab, "[STOP]");
        if (text == token_null or start == token_null or stop == token_null) {
            mod.helper.logErr("mtmd_helper_gen_audio: incompatible soprano vocabulary\n", .{});
            return 1;
        }
        const prompt_len: i32 = @intCast(inp.prompt_len);
        const required = llama.api.vocab.llama_tokenize(vocab, inp.prompt, prompt_len, null, 0, false, false);
        if (required >= 0 or @as(u32, @bitCast(-required + 3)) >= llama.api.context.llama_n_ctx_seq(lctx)) {
            mod.helper.logErr("mtmd_helper_gen_audio: soprano prompt does not fit in the context\n", .{});
            return 1;
        }
        const n = -required;
        self.prompt.resize(std.heap.c_allocator, @intCast(n + 3)) catch oom();
        self.prompt.items[0] = stop;
        self.prompt.items[1] = text;
        if (llama.api.vocab.llama_tokenize(vocab, inp.prompt, prompt_len, self.prompt.items.ptr + 2, n, false, false) != n) return 1;
        self.prompt.items[self.prompt.items.len - 1] = start;
        if (!llama.api.context.llama_memory_seq_rm(llama.api.context.llama_get_memory(lctx), self.seq_id, 0, -1)) {
            mod.helper.logErr("mtmd_helper_gen_audio: cannot reset soprano sequence\n", .{});
            return 1;
        }
        if (!self.base.initGenState(inp.seed)) return 1;
        return 0;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:1782 @1579b0254).
    fn stepPrompt(self: *Soprano, n_batch: i32) i32 {
        if (n_batch <= 0 or self.prompt.items.len == 0) return -1;
        const n_prompt: c_int = @intCast(self.prompt.items.len);
        const n = @min(n_batch, n_prompt - self.prompt_pos);
        if (n == 0) return 0;
        if (!self.decode(self.prompt.items.ptr + @as(usize, @intCast(self.prompt_pos)), n)) return -1;
        self.prompt_pos += n;
        return n_prompt - self.prompt_pos;
    }

    /// `step_gen` (mtmd-helper-gen.cpp:1797 @1579b0254).
    fn stepGen(self: *Soprano, sampled_in: llama.impl.llama_c.llama_token, h_state_in: ?[*]const f32, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        const lctx = self.base.lctx;
        const vocab = self.base.vocab;
        const n_e = self.base.nE();
        var sampled = sampled_in;
        h_state_out.* = null;
        out_stop.* = false;
        if (sampled < 0 or sampled >= llama.api.vocab.llama_vocab_n_tokens(vocab) or h_state_in == null or self.prompt_pos != @as(c_int, @intCast(self.prompt.items.len)) or self.prompt.items.len == 0) return 1;
        if (llama.api.vocab.llama_vocab_is_eog(vocab, sampled) or @as(u32, @bitCast(self.pos)) >= llama.api.context.llama_n_ctx_seq(lctx)) {
            out_stop.* = true;
            return 0;
        }
        self.features.appendSlice(std.heap.c_allocator, h_state_in.?[0..n_e]) catch oom();
        if (!self.decode(@ptrCast(&sampled), 1)) {
            self.features.shrinkRetainingCapacity(self.features.items.len - n_e);
            return 1;
        }
        const h = llama.api.context.llama_get_embeddings_ith(lctx, -1) orelse return 1;
        assign(f32, &self.h_next, h, n_e);
        h_state_out.* = self.h_next.items.ptr;
        return 0;
    }

    /// `get_output` (mtmd-helper-gen.cpp:1821 @1579b0254).
    fn getOutput(self: *Soprano, sample_rate: *i32, data: *?[*]const u8, data_len: *usize, n_samples: ?*i64) i32 {
        sample_rate.* = self.base.info.sample_rate;
        data_len.* = 0;
        if (n_samples) |p| p.* = 0;
        if (self.stream) {
            // the decoder needs the whole utterance, so the audio comes out in one chunk after flush()
            if (!self.decoded or self.sent) return 0;
            self.sent = true;
        } else if (!self.decodeAudio()) {
            return 1;
        }
        if (n_samples) |p| p.* = @intCast(self.audio.items.len);
        if (self.out_type == .pcm) {
            data.* = if (self.audio.capacity == 0) null else @ptrCast(self.audio.items.ptr);
            data_len.* = self.audio.items.len * @sizeOf(f32);
        } else {
            self.wav.clearRetainingCapacity();
            if (!writeWav16(&self.wav, self.audio.items, self.base.info.sample_rate, 1)) return 1;
            data.* = if (self.wav.capacity == 0) null else self.wav.items.ptr;
            data_len.* = self.wav.items.len;
        }
        return 0;
    }

    /// `flush` (mtmd-helper-gen.cpp:1850 @1579b0254): the whole utterance is
    /// decoded at once.
    fn flush(self: *Soprano) i32 {
        return if (self.decodeAudio()) 0 else 1;
    }

    /// `decode_audio` (mtmd-helper-gen.cpp:1855 @1579b0254).
    fn decodeAudio(self: *Soprano) bool {
        if (self.decoded) return true;
        if (self.features.items.len < 2 * self.base.nE()) {
            mod.helper.logErr("mtmd_helper_gen_audio: soprano needs at least two generated frames\n", .{});
            return false;
        }
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_wav;
        inp.feats = self.features.items.ptr;
        inp.n_feats = self.features.items.len;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) return false;
        assign(f32, &self.audio, out.audio, out.n_samples);
        self.decoded = true;
        return true;
    }

    /// `decode` (mtmd-helper-gen.cpp:1876 @1579b0254).
    fn decode(self: *Soprano, tokens: [*]const llama.impl.llama_c.llama_token, n: c_int) bool {
        const batch = llama.api.batch.llama_batch_ext_init(self.base.lctx);
        defer llama.api.batch.llama_batch_ext_free(batch);
        if (!batchSetTokens(batch, tokens, n, self.pos, self.seq_id)) {
            return false;
        }
        _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, n - 1, true);
        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: soprano backbone decode failed\n", .{});
            return false;
        }
        self.pos += n;
        return true;
    }
};

// -----------------------------------------------------------------------------
// LFM3-Audio

/// `std::nth_element(..., std::greater<float>())` then `sorted[k]`: only the
/// k-th largest value is read, which any selection gives.
fn nthLargest(sorted: []f32, k: usize) f32 {
    std.mem.sort(f32, sorted, {}, std.sort.desc(f32));
    return sorted[k];
}

/// Ports `lfm3a_gen_audio_pipeline` (mtmd-helper-gen.cpp:1906 @1579b0254): LFM3-Audio
/// TTS, see generate() in the reference: each step samples a frame of codes by
/// MaskGIT and feeds its embedding back, the end-of-audio code stops.
const Lfm3a = struct {
    base: Base,

    tok_audio_start: llama.impl.llama_c.llama_token = token_null,
    tok_mixed_start: llama.impl.llama_c.llama_token = token_null,
    tok_text_end: llama.impl.llama_c.llama_token = token_null,
    tok_im_end: llama.impl.llama_c.llama_token = token_null,

    continuing: bool = false, // the prompt continues a sequence, the response follows the model's switching
    mode: GenMode = .audio,
    slots_left: c_int = 0,
    speaking: bool = false, // interleaving: the current block is audio
    text_done: bool = false, // interleaving: <|text_end|> was emitted, audio until the end-of-audio frame

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    pos: c_int = 0,
    prompt_tokens: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    prompt_pos: c_int = 0,

    temp: f32 = 0.0,
    top_k: i32 = 0,
    rep_penalty: f32 = 1.0,
    rep_window: i32 = 0, // frames
    rng: stdlib.libcxx.Mt19937 = undefined,
    logits: std.ArrayList(f32) = .empty,
    fb_buf: std.ArrayList(f32) = .empty,
    hist: std.ArrayList(i32) = .empty, // frame-major codes of the frames so far

    pending_tail: bool = false, // the ISTFT holds back the overlap of the last frame
    audio_pcm: std.ArrayList(f32) = .empty,
    h_state_buf: std.ArrayList(f32) = .empty,
    out_type: OutType = .wav,
    out_buf: std.ArrayList(u8) = .empty,
    so: StreamOut = .{},

    // checked by the converter
    /// `n_cb` (mtmd-helper-gen.cpp:2154 @1579b0254).
    const n_cb: usize = 12;
    /// `schedule` (mtmd-helper-gen.cpp:2155 @1579b0254): codebooks revealed per depthformer pass.
    const schedule = [_]c_int{ 4, 4, 4 };
    /// `n_text_block` (mtmd-helper-gen.cpp:2303 @1579b0254): interleaved_n_text.
    const n_text_block: c_int = 6;
    /// `n_audio_block` (mtmd-helper-gen.cpp:2304 @1579b0254): interleaved_n_audio.
    const n_audio_block: c_int = 12;

    /// generate() modes: text, audio until end of audio, interleaved until <|text_end|>
    const GenMode = enum { text, audio, mixed };

    fn deinit(self: *Lfm3a) void {
        self.base.deinit();
        self.prompt_tokens.deinit(std.heap.c_allocator);
        self.logits.deinit(std.heap.c_allocator);
        self.fb_buf.deinit(std.heap.c_allocator);
        self.hist.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.h_state_buf.deinit(std.heap.c_allocator);
        self.out_buf.deinit(std.heap.c_allocator);
    }

    /// `reset` (mtmd-helper-gen.cpp:1910 @1579b0254). The C++ leaves `stream`
    /// alone, `set_input` sets it next.
    fn reset(self: *Lfm3a) void {
        self.seq_id = 0;
        self.pos = 0;
        self.continuing = false;
        self.mode = .audio;
        self.slots_left = 0;
        self.speaking = false;
        self.text_done = false;
        self.prompt_tokens.clearRetainingCapacity();
        self.prompt_pos = 0;
        self.hist.clearRetainingCapacity();
        self.base.dropGenState();
        self.pending_tail = false;
        self.so.pcm_sent = 0;
        self.so.wav_header_sent = false;
        self.audio_pcm.clearRetainingCapacity();
        self.h_state_buf.clearRetainingCapacity();
        self.out_buf.clearRetainingCapacity();
    }

    /// `set_input` (mtmd-helper-gen.cpp:1930 @1579b0254).
    fn setInput(self: *Lfm3a, inp: *const Inp) i32 {
        self.reset();
        self.seq_id = inp.seq_id;

        // a voice is named in the prompt instead
        if (inp.speaker_ref) |sr| {
            if (!mod.mtmd.mtmd_bitmap_is_voice(sr)) {
                mod.helper.logWrn("mtmd_helper_gen_audio: the model has no voice conditioning, the speaker file is ignored\n", .{});
            }
        }

        // the prompt is rendered by the caller: the "tts" chat template of the model, or the next turn of a conversation
        self.continuing = inp.n_past > 0;
        self.pos = if (self.continuing) inp.n_past else 0;
        const full: []const u8 = if (inp.prompt_len == 0) "" else inp.prompt.?[0..inp.prompt_len];
        self.prompt_tokens.resize(std.heap.c_allocator, full.len + 16) catch oom();
        const n_ids = llama.api.vocab.llama_tokenize(self.base.vocab, full.ptr, @intCast(full.len), self.prompt_tokens.items.ptr, @intCast(self.prompt_tokens.items.len), false, true);
        if (n_ids <= 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: tokenization failed\n", .{});
            return 1;
        }
        self.prompt_tokens.shrinkRetainingCapacity(@intCast(n_ids));

        if (!self.findTokens()) return 1;
        // a continued response opens with the token of the asked mode, a text-only one cannot switch to audio
        if (self.continuing) {
            switch (inp.out_mode) {
                .audio => self.prompt_tokens.append(std.heap.c_allocator, self.tok_audio_start) catch oom(),
                .mixed => self.prompt_tokens.append(std.heap.c_allocator, self.tok_mixed_start) catch oom(),
                .text => {
                    self.base.logit_bias.clearRetainingCapacity();
                    self.base.logit_bias.append(std.heap.c_allocator, .{ .token = self.tok_audio_start, .bias = -std.math.inf(f32) }) catch oom();
                    self.base.logit_bias.append(std.heap.c_allocator, .{ .token = self.tok_mixed_start, .bias = -std.math.inf(f32) }) catch oom();
                },
                else => {},
            }
        }
        // the last prompt token picks the mode, see generate() of the reference
        const last = self.prompt_tokens.items[self.prompt_tokens.items.len - 1];
        self.mode = if (last == self.tok_audio_start) .audio else if (last == self.tok_mixed_start) .mixed else .text;
        self.slots_left = n_text_block;
        if (!self.continuing and self.mode != .audio) {
            mod.helper.logErr("mtmd_helper_gen_audio: the prompt must come from the \"tts\" chat template of the model\n", .{});
            return 1;
        }

        // the sampling defaults of the model, the caller can only override the temperature
        const def = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        self.temp = if (inp.temp >= 0.0) inp.temp else def.temp;
        self.top_k = def.top_k;
        self.rep_penalty = def.penalty_repeat;
        self.rep_window = def.penalty_last_n;

        self.out_type = inp.out_type;
        self.so.stream = inp.stream;
        self.rng = stdlib.libcxx.Mt19937.init(if (inp.seed == std.math.maxInt(u32)) stdlib.libcxx.randomDevice() else inp.seed);
        return if (self.base.initGenState(inp.seed)) 0 else 1;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:1988 @1579b0254).
    fn stepPrompt(self: *Lfm3a, n_batch: i32) i32 {
        mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper-gen.cpp", 1989, "n_batch > 0");
        const n_prompt: c_int = @intCast(self.prompt_tokens.items.len);
        if (self.prompt_pos >= n_prompt) return 0;
        const n = @min(n_batch, n_prompt - self.prompt_pos);
        const batch = llama.api.batch.llama_batch_ext_init(self.base.lctx);
        defer llama.api.batch.llama_batch_ext_free(batch);
        if (!batchSetTokens(batch, self.prompt_tokens.items.ptr + @as(usize, @intCast(self.prompt_pos)), n, self.pos, self.seq_id)) {
            return -1;
        }
        if (self.prompt_pos + n == n_prompt) {
            _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, n - 1, true);
        }
        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt decode failed\n", .{});
            return -1;
        }
        self.pos += n;
        self.prompt_pos += n;
        return n_prompt - self.prompt_pos;
    }

    /// `supports_continue` (mtmd-helper-gen.cpp:2011 @1579b0254).
    pub fn supportsContinue(self: *const Lfm3a) bool {
        _ = self;
        return true;
    }

    /// `next_is_text` (mtmd-helper-gen.cpp:2015 @1579b0254).
    pub fn nextIsText(self: *const Lfm3a) bool {
        return self.mode == .text or (self.mode == .mixed and !self.speaking);
    }

    /// `step_gen` (mtmd-helper-gen.cpp:2020 @1579b0254): one generate() step, a text
    /// token from the caller or an audio frame from the hidden state.
    fn stepGen(self: *Lfm3a, sampled_in: llama.impl.llama_c.llama_token, h_state_in: ?[*]const f32, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        var sampled = sampled_in;
        const interleaving = self.mode == .mixed;
        if (self.nextIsText()) {
            // <|im_end|> ends the response in any text slot, <|text_end|> outside an interleaved block too
            if (sampled == self.tok_im_end or (!interleaving and sampled == self.tok_text_end)) {
                out_stop.* = true;
                h_state_out.* = null;
                return 0;
            }
            // the switching tokens are fed back like any text token
            if (!interleaving) {
                if (sampled == self.tok_audio_start) {
                    self.mode = .audio;
                } else if (sampled == self.tok_mixed_start) {
                    self.mode = .mixed;
                    self.slots_left = n_text_block;
                    self.speaking = false;
                    self.text_done = false;
                }
            } else if (sampled == self.tok_text_end) {
                self.text_done = true;
                self.speaking = true;
            }
            if (!self.decodeToken(&sampled)) return 1;
        } else {
            var codes: [n_cb]i32 = undefined;
            var fb: ?[*]const f32 = null;
            var is_eos = false;
            if (!self.sampleFrame(h_state_in, &codes, &fb, &is_eos)) return 1;
            if (is_eos) {
                if (!self.continuing) {
                    // TTS: the end of audio ends the generation
                    out_stop.* = true;
                    h_state_out.* = null;
                    return 0;
                }
                // the segment ends, the codec tail goes out and the response continues in text
                if (self.flush() != 0) return 1;
                self.mode = .text;
            } else {
                self.hist.appendSlice(std.heap.c_allocator, &codes) catch oom();
                if (!self.decodeWav(&codes, codes.len)) return 1;
            }
            const batch_embd = mod.helper.EmbdBatch.create(fb, 1, 1, self.base.n_embd);
            defer batch_embd.destroy();
            batch_embd.setPositionNormal(self.pos, self.seq_id);
            batch_embd.logits.items[0] = 1;
            if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch_embd.render(self.base.lctx, 0, 1)) != 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
                return 1;
            }
            self.pos += 1;
        }

        // a slot emitted while interleaving counts down the block, the switching token itself does not
        if (interleaving and !self.text_done) {
            self.slots_left -= 1;
            if (self.slots_left == 0) {
                self.speaking = !self.speaking;
                self.slots_left = if (self.speaking) n_audio_block else n_text_block;
            }
        }

        h_state_out.* = self.base.takeHState(&self.h_state_buf);
        return 0;
    }

    /// `get_output` (mtmd-helper-gen.cpp:2093 @1579b0254). Streaming: every frame
    /// is decoded as it is sampled.
    fn getOutput(self: *Lfm3a, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        if (!self.so.stream and self.flush() != 0) return 1;
        return self.base.getOutput(&self.audio_pcm, self.out_type, &self.out_buf, &self.so, out_data, out_data_len, out_n_samples);
    }

    /// `flush` (mtmd-helper-gen.cpp:2142 @1579b0254): the ISTFT holds back the
    /// overlap of the last frame.
    fn flush(self: *Lfm3a) i32 {
        if (self.pending_tail) {
            if (!self.decodeWav(null, 0)) return 1;
            self.pending_tail = false;
        }
        return 0;
    }

    /// `sample_frame` (mtmd-helper-gen.cpp:2159 @1579b0254): a random order of the
    /// codebooks, revealed by the schedule; `fb` is the feedback embedding of the
    /// codes. At the end of audio every code is the end code, its feedback
    /// embedding is only built when continuing.
    fn sampleFrame(self: *Lfm3a, h_state: ?[*]const f32, codes: *[n_cb]i32, fb: *?[*]const f32, is_eos: *bool) bool {
        var order: [n_cb]c_int = undefined;
        for (&order, 0..) |*o, i| o.* = @intCast(i);
        stdlib.libcxx.shuffle(c_int, &order, &self.rng);

        @memset(codes, -1);
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_code;
        inp.embd = @constCast(h_state);
        inp.codes = codes;
        inp.n_codes = n_cb;
        var out = std.mem.zeroes(mod.mtmd.GenOut);

        var k: usize = 0;
        for (schedule) |n_pick| {
            if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0 or out.n_feats == 0 or out.n_feats % n_cb != 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: depthformer pass failed\n", .{});
                return false;
            }
            const n_vocab = out.n_feats / n_cb;
            assign(f32, &self.logits, out.feats, out.n_feats);
            var j: c_int = 0;
            while (j < n_pick) : ({
                j += 1;
                k += 1;
            }) {
                const i: usize = @intCast(order[k]);
                const l = self.logits.items[i * n_vocab ..][0..n_vocab];
                self.applyRepPenalty(l, i);
                codes[i] = self.sample(l);
            }
        }

        // the last code of every codebook ends the audio
        const eos: i32 = @intCast(self.logits.items.len / n_cb - 1);
        is_eos.* = std.mem.indexOfScalar(i32, codes, eos) != null;
        if (is_eos.*) {
            @memset(codes, eos);
            if (!self.continuing) {
                fb.* = null;
                return true;
            }
        }

        // all codes known: only the feedback embedding
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: codebook embedding failed\n", .{});
            return false;
        }
        assign(f32, &self.fb_buf, out.embd, self.base.nE());
        fb.* = self.fb_buf.items.ptr;
        return true;
    }

    /// `apply_rep_penalty` (mtmd-helper-gen.cpp:2212 @1579b0254): the CTRL penalty
    /// over the codes codebook `cb` took in the last `rep_window` frames.
    fn applyRepPenalty(self: *const Lfm3a, l: []f32, cb: usize) void {
        if (self.rep_penalty <= 1.0 or self.rep_window <= 0) return;
        const n_hist = self.hist.items.len / n_cb;
        const n_win = @min(n_hist, @as(usize, @intCast(self.rep_window)));
        const seen = std.heap.c_allocator.alloc(bool, l.len) catch oom();
        defer std.heap.c_allocator.free(seen);
        @memset(seen, false);
        var f = n_hist - n_win;
        while (f < n_hist) : (f += 1) {
            const cc = self.hist.items[f * n_cb + cb];
            if (cc >= 0 and @as(usize, @intCast(cc)) < l.len and !seen[@intCast(cc)]) {
                const i: usize = @intCast(cc);
                seen[i] = true;
                l[i] = if (l[i] > 0.0) l[i] / self.rep_penalty else l[i] * self.rep_penalty;
            }
        }
    }

    /// `sample` (mtmd-helper-gen.cpp:2229 @1579b0254).
    fn sample(self: *Lfm3a, l: []const f32) i32 {
        const n_vocab = l.len;
        if (self.temp <= 0.0) return @intCast(maxElement(l));
        // top-k keeps the codes scoring at least the k-th best, ties included
        var lmin = -std.math.inf(f32);
        if (self.top_k > 0 and @as(usize, @intCast(self.top_k)) < n_vocab) {
            const sorted = std.heap.c_allocator.dupe(f32, l) catch oom();
            defer std.heap.c_allocator.free(sorted);
            lmin = nthLargest(sorted, @intCast(self.top_k - 1));
        }
        const lmax = l[maxElement(l)];
        const prob = std.heap.c_allocator.alloc(f64, n_vocab) catch oom();
        defer std.heap.c_allocator.free(prob);
        var sum: f64 = 0.0;
        const temp: f64 = self.temp;
        for (0..n_vocab) |v| {
            prob[v] = if (l[v] < lmin) 0.0 else stdlib.libm.exp(@as(f64, l[v] - lmax) / temp);
            sum += prob[v];
        }
        var r = stdlib.libcxx.canonicalF64(&self.rng) * sum;
        for (0..n_vocab) |v| {
            r -= prob[v];
            if (r <= 0.0) return @intCast(v);
        }
        return @intCast(n_vocab - 1);
    }

    /// `std::max_element`: the first of the largest.
    fn maxElement(l: []const f32) usize {
        var best: usize = 0;
        for (l, 0..) |x, i| {
            if (l[best] < x) best = i;
        }
        return best;
    }

    /// `decode_wav` (mtmd-helper-gen.cpp:2258 @1579b0254): `n_codes == 0` flushes the
    /// ISTFT tail.
    fn decodeWav(self: *Lfm3a, codes: ?[*]const i32, n_codes: usize) bool {
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_wav;
        inp.codes = @constCast(codes);
        inp.n_codes = n_codes;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: codec decode failed\n", .{});
            return false;
        }
        if (out.n_samples != 0) self.audio_pcm.appendSlice(std.heap.c_allocator, out.audio.?[0..out.n_samples]) catch oom();
        self.pending_tail = n_codes > 0;
        return true;
    }

    /// `find_tokens` (mtmd-helper-gen.cpp:2273 @1579b0254).
    fn findTokens(self: *Lfm3a) bool {
        const v = self.base.vocab;
        self.tok_audio_start = findSpecialToken(v, "<|audio_start|>");
        self.tok_mixed_start = findSpecialToken(v, "<|mixed_start|>");
        self.tok_text_end = findSpecialToken(v, "<|text_end|>");
        self.tok_im_end = findSpecialToken(v, "<|im_end|>");
        if (self.tok_audio_start == token_null or self.tok_mixed_start == token_null or
            self.tok_text_end == token_null or self.tok_im_end == token_null)
        {
            mod.helper.logErr("mtmd_helper_gen_audio: missing LFM3-Audio control tokens in vocab\n", .{});
            return false;
        }
        return true;
    }

    /// `decode` (mtmd-helper-gen.cpp:2286 @1579b0254): one token at `pos`.
    fn decodeToken(self: *Lfm3a, token: *llama.impl.llama_c.llama_token) bool {
        const batch = llama.api.batch.llama_batch_ext_init(self.base.lctx);
        defer llama.api.batch.llama_batch_ext_free(batch);
        if (!batchSetTokens(batch, @ptrCast(token), 1, self.pos, self.seq_id)) {
            return false;
        }
        _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, 0, true);
        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return false;
        }
        self.pos += 1;
        return true;
    }
};

// -----------------------------------------------------------------------------
// Chatterbox

/// Ports `chatterbox_gen_audio_pipeline` (mtmd-helper-gen.cpp:2343
/// @1579b0254): the backbone emits s3 speech tokens, then one flow-matching
/// mel decode and the NSF-iSTFT vocoder make the PCM. The multilingual
/// variant runs cfg with an uncond sequence (text rows zeroed), paired as
/// seq_id and n_seq_max / 2 + seq_id.
const Chatterbox = struct {
    base: Base,

    // vocab and mmproj data fixed across the whole session, read once
    tok_embd: std.ArrayList(f32) = .empty,
    mtl: bool = false,
    text_pos: std.ArrayList(f32) = .empty,
    speech_pos: std.ArrayList(f32) = .empty,
    speech_base: llama.impl.llama_c.llama_token = token_null,

    // per-generation state, cleared by reset()
    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    seq_uncond: llama.impl.llama_c.llama_seq_id = 0,
    pos: llama.impl.llama_c.llama_pos = 0,
    ar_idx: c_int = 0,
    prompt_embd_buf: std.ArrayList(f32) = .empty,
    uncond_embd_buf: std.ArrayList(f32) = .empty,
    n_prompt: c_int = 0,
    prompt_pos: c_int = 0,
    cond_logits: std.ArrayList(f32) = .empty,
    codes_buf: std.ArrayList(i32) = .empty,
    decoded: bool = false,
    audio_pcm: std.ArrayList(f32) = .empty,
    h_state_buf: std.ArrayList(f32) = .empty,
    out_type: OutType = .wav,
    out_buf: std.ArrayList(u8) = .empty,
    so: StreamOut = .{},

    /// `text_start` (mtmd-helper-gen.cpp:2709 @1579b0254): start_text_token
    /// of the reference, only the multilingual prompt uses it.
    const text_start: llama.impl.llama_c.llama_token = 255;
    /// `text_stop` (mtmd-helper-gen.cpp:2710 @1579b0254).
    const text_stop: llama.impl.llama_c.llama_token = 0;

    fn deinit(self: *Chatterbox) void {
        self.base.deinit();
        self.tok_embd.deinit(std.heap.c_allocator);
        self.text_pos.deinit(std.heap.c_allocator);
        self.speech_pos.deinit(std.heap.c_allocator);
        self.prompt_embd_buf.deinit(std.heap.c_allocator);
        self.uncond_embd_buf.deinit(std.heap.c_allocator);
        self.cond_logits.deinit(std.heap.c_allocator);
        self.codes_buf.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.h_state_buf.deinit(std.heap.c_allocator);
        self.out_buf.deinit(std.heap.c_allocator);
    }

    /// `reset` (mtmd-helper-gen.cpp:2347 @1579b0254).
    fn reset(self: *Chatterbox) void {
        self.seq_id = 0;
        self.seq_uncond = 0;
        self.pos = 0;
        self.ar_idx = 0;
        self.codes_buf.clearRetainingCapacity();
        self.audio_pcm.clearRetainingCapacity();
        self.h_state_buf.clearRetainingCapacity();
        self.out_buf.clearRetainingCapacity();
        self.prompt_embd_buf.clearRetainingCapacity();
        self.uncond_embd_buf.clearRetainingCapacity();
        self.cond_logits.clearRetainingCapacity();
        self.n_prompt = 0;
        self.prompt_pos = 0;
        self.decoded = false;
        self.so.reset();
        self.base.dropGenState();
    }

    /// The `add_pos` lambda (mtmd-helper-gen.cpp:2413 @1579b0254) of set_input.
    fn addPos(self: *const Chatterbox, r: []f32, tab: *const std.ArrayList(f32), idx: usize) void {
        const n_e = self.base.nE();
        const p = tab.items[idx * n_e ..][0..n_e];
        for (r[0..n_e], p) |*x, v| x.* += v;
    }

    /// `set_input` (mtmd-helper-gen.cpp:2368 @1579b0254).
    fn setInput(self: *Chatterbox, inp: *const Inp) i32 {
        self.reset();
        self.seq_id = inp.seq_id;
        const lctx = self.base.lctx;
        const vocab = self.base.vocab;

        if (!self.ensureCache()) return 1;

        self.out_type = inp.out_type;
        self.so.stream = inp.stream;
        if (!self.base.initGenState(inp.seed)) return 1;

        if (self.mtl) {
            // the uncond sequence lives half a seq space away from the cond one
            const n_seq_max: i32 = @bitCast(llama.api.context.llama_n_seq_max(lctx));
            self.seq_uncond = @divTrunc(n_seq_max, 2) + self.seq_id;
            if (!llama.api.model.llama_model_classifier_free_guidance(llama.api.context.llama_get_model(lctx)) or self.seq_id >= @divTrunc(n_seq_max, 2)) {
                mod.helper.logErr("mtmd_helper_gen_audio: multilingual chatterbox needs a backbone with classifier_free_guidance and a paired cfg sequence " ++
                    "(n_seq_max = %d, seq_id = %d)\n", .{ n_seq_max, self.seq_id });
                return 1;
            }
        }
        const mem = llama.api.context.llama_get_memory(lctx);
        if (!llama.api.context.llama_memory_seq_rm(mem, self.seq_id, 0, -1) or (self.mtl and !llama.api.context.llama_memory_seq_rm(mem, self.seq_uncond, 0, -1))) {
            mod.helper.logErr("mtmd_helper_gen_audio: cannot reset chatterbox sequences\n", .{});
            return 1;
        }

        // the encode gives the talker conditioning rows, set_ref keeps the flow decoder reference
        const speaker_ref = inp.speaker_ref orelse {
            mod.helper.logErr("mtmd_helper_gen_audio: chatterbox requires a speaker reference or a voice\n", .{});
            return 1;
        };
        if (!self.base.encodeSpeaker(speaker_ref, &self.prompt_embd_buf) or
            mod.mtmd.mtmd_gen_state_set_ref(self.base.mctx, self.base.gen_state) != 0)
        {
            mod.helper.logErr("mtmd_helper_gen_audio: speaker reference encoding failed\n", .{});
            return 1;
        }

        const n_e = self.base.nE();

        // prompt rows: [conditioning, text, speech bos]
        // no text preprocessing here, the [SPACE] substitution and the case folding are baked in at conversion
        var txt: std.ArrayList(u8) = .empty;
        defer txt.deinit(std.heap.c_allocator);
        if (self.mtl and inp.lang != null and inp.lang.?[0] != 0) {
            // the reference prefixes the language tag, e.g. "[fr]"
            txt.append(std.heap.c_allocator, '[') catch oom();
            for (std.mem.span(inp.lang.?)) |ch| txt.append(std.heap.c_allocator, std.ascii.toLower(ch)) catch oom();
            txt.append(std.heap.c_allocator, ']') catch oom();
        }
        if (inp.prompt_len != 0) txt.appendSlice(std.heap.c_allocator, inp.prompt.?[0..inp.prompt_len]) catch oom();
        var ids: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
        defer ids.deinit(std.heap.c_allocator);
        ids.resize(std.heap.c_allocator, txt.items.len + 16) catch oom();
        txt.append(std.heap.c_allocator, 0) catch oom(); // c_str()
        const n_ids = llama.api.vocab.llama_tokenize(vocab, txt.items.ptr, @intCast(txt.items.len - 1), ids.items.ptr, @intCast(ids.items.len), false, true);
        if (n_ids < 1) {
            mod.helper.logErr("mtmd_helper_gen_audio: tokenization failed\n", .{});
            return 1;
        }
        ids.shrinkRetainingCapacity(@intCast(n_ids));
        if (self.mtl) {
            // only the multilingual prompt wraps the text in start/stop tokens
            ids.insert(std.heap.c_allocator, 0, text_start) catch oom();
            ids.append(std.heap.c_allocator, text_stop) catch oom();
            if (ids.items.len > self.text_pos.items.len / n_e) {
                mod.helper.logErr("mtmd_helper_gen_audio: prompt too long (%zu tokens, max %zu)\n", .{ ids.items.len, self.text_pos.items.len / n_e });
                return 1;
            }
        }
        const text0 = self.prompt_embd_buf.items.len / n_e;
        for (ids.items, 0..) |id, i| {
            self.prompt_embd_buf.appendSlice(std.heap.c_allocator, self.tok_embd.items[@as(usize, @intCast(id)) * n_e ..][0..n_e]) catch oom();
            if (self.mtl) self.addPos(self.prompt_embd_buf.items[(text0 + i) * n_e ..], &self.text_pos, i);
        }

        // speech bos opens the AR stream
        const bos: usize = @intCast(llama.api.vocab.llama_vocab_bos(vocab));
        self.prompt_embd_buf.appendSlice(std.heap.c_allocator, self.tok_embd.items[bos * n_e ..][0..n_e]) catch oom();
        if (self.mtl) self.addPos(self.prompt_embd_buf.items[self.prompt_embd_buf.items.len - n_e ..], &self.speech_pos, 0);
        self.ar_idx = 1;
        self.n_prompt = @intCast(self.prompt_embd_buf.items.len / n_e);

        if (self.mtl) {
            // cfg uncond prompt: text rows are zeroed but keep their learned positions, as in the reference
            self.uncond_embd_buf.clearRetainingCapacity();
            self.uncond_embd_buf.appendSlice(std.heap.c_allocator, self.prompt_embd_buf.items) catch oom();
            for (0..ids.items.len) |i| {
                const r = self.uncond_embd_buf.items[(text0 + i) * n_e ..][0..n_e];
                @memset(r, 0.0);
                self.addPos(r, &self.text_pos, i);
            }
        }

        self.prompt_pos = 0;
        return 0;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:2476 @1579b0254): the uncond
    /// prompt follows the cond one on mtl.
    fn stepPrompt(self: *Chatterbox, n_batch: i32) i32 {
        mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper-gen.cpp", 4675, "n_batch > 0");
        const n_total: c_int = if (self.mtl) 2 * self.n_prompt else self.n_prompt;
        if (self.prompt_pos >= n_total) return 0;
        const uncond = self.prompt_pos >= self.n_prompt;
        const p0 = if (uncond) self.prompt_pos - self.n_prompt else self.prompt_pos;
        const n_tokens_batch = @min(n_batch, self.n_prompt - p0);
        const last = p0 + n_tokens_batch == self.n_prompt;

        const buf = if (uncond) &self.uncond_embd_buf else &self.prompt_embd_buf;
        const batch = mod.helper.EmbdBatch.create(buf.items.ptr, self.n_prompt, 1, self.base.n_embd);
        defer batch.destroy();
        batch.setPositionNormal(0, if (uncond) self.seq_uncond else self.seq_id);
        if (last) batch.logits.items[@intCast(self.n_prompt - 1)] = 1;
        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(self.base.lctx, p0, n_tokens_batch)) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt decode failed\n", .{});
            return -1;
        }
        self.prompt_pos += n_tokens_batch;

        if (last and self.mtl) {
            if (!uncond) self.cfgRead() else self.cfgApply();
        }

        if (self.prompt_pos >= n_total) {
            self.pos = self.n_prompt;
            self.prompt_embd_buf.clearRetainingCapacity();
            self.uncond_embd_buf.clearRetainingCapacity();
            return 0;
        }
        return n_total - self.prompt_pos;
    }

    /// `step_gen` (mtmd-helper-gen.cpp:2516 @1579b0254).
    fn stepGen(self: *Chatterbox, sampled: llama.impl.llama_c.llama_token, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        const vocab = self.base.vocab;
        const n_e = self.base.nE();
        if (sampled < 0 or sampled >= llama.api.vocab.llama_vocab_n_tokens(vocab)) {
            mod.helper.logErr("mtmd_helper_gen_audio: chatterbox requires a token sampled from the backbone\n", .{});
            return 1;
        }

        // the speech stop token is the backbone eos, the multilingual speech positions end the stream too
        if (llama.api.vocab.llama_vocab_is_eog(vocab, sampled) or (self.mtl and @as(usize, @intCast(self.ar_idx)) >= self.speech_pos.items.len / n_e)) {
            out_stop.* = true;
            h_state_out.* = null;
            return 0;
        }

        // keep only the 6561 s3gen codes, dropping start/stop and oov ids
        if (sampled >= self.speech_base and sampled - self.speech_base < 6561) {
            self.codes_buf.append(std.heap.c_allocator, sampled - self.speech_base) catch oom();
        }

        const e = std.heap.c_allocator.alloc(f32, n_e) catch oom();
        defer std.heap.c_allocator.free(e);
        @memcpy(e, self.tok_embd.items[@as(usize, @intCast(sampled)) * n_e ..][0..n_e]);
        if (self.mtl) {
            // the multilingual backbone takes the token row plus the learned speech position
            self.addPos(e, &self.speech_pos, @intCast(self.ar_idx));
            self.ar_idx += 1;
        }

        if (!self.decodeOne(e.ptr, self.seq_id)) return 1;
        if (self.mtl) {
            // cfg: the sampled token feeds both branches
            self.cfgRead();
            if (!self.decodeOne(e.ptr, self.seq_uncond)) return 1;
            self.cfgApply();
        }
        self.pos += 1;

        h_state_out.* = self.base.takeHState(&self.h_state_buf);
        return 0;
    }

    /// `get_output` (mtmd-helper-gen.cpp:2565 @1579b0254): streaming, all
    /// the audio arrives after flush(), the flow decode being one-shot.
    fn getOutput(self: *Chatterbox, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        if (!self.so.stream and !self.flushGenWav()) return 1;
        return self.base.getOutput(&self.audio_pcm, self.out_type, &self.out_buf, &self.so, out_data, out_data_len, out_n_samples);
    }

    /// `flush` (mtmd-helper-gen.cpp:2613 @1579b0254).
    fn flush(self: *Chatterbox) i32 {
        return if (self.flushGenWav()) 0 else 1;
    }

    /// `decode_one` (mtmd-helper-gen.cpp:2618 @1579b0254).
    fn decodeOne(self: *Chatterbox, e: [*]const f32, seq: llama.impl.llama_c.llama_seq_id) bool {
        const batch = mod.helper.EmbdBatch.create(e, 1, 1, self.base.n_embd);
        defer batch.destroy();
        batch.setPositionNormal(self.pos, seq);
        batch.logits.items[0] = 1;
        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(self.base.lctx, 0, 1)) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: step decode failed\n", .{});
            return false;
        }
        return true;
    }

    /// `cfg_read` (mtmd-helper-gen.cpp:2631 @1579b0254): cfg of the
    /// reference, logits = cond + 0.5 * (cond - uncond).
    fn cfgRead(self: *Chatterbox) void {
        const cl = llama.api.context.llama_get_logits_ith(self.base.lctx, -1);
        assign(f32, &self.cond_logits, cl, @intCast(llama.api.vocab.llama_vocab_n_tokens(self.base.vocab)));
    }

    /// `cfg_apply` (mtmd-helper-gen.cpp:2635 @1579b0254): the mix goes into
    /// the last output row (the uncond one), the caller samples from it.
    /// Contracted, as clang emits `c + 0.5f * (c - u)`.
    fn cfgApply(self: *Chatterbox) void {
        const u = llama.api.context.llama_get_logits_ith(self.base.lctx, -1).?;
        for (self.cond_logits.items, 0..) |cv, i| u[i] = @mulAdd(f32, 0.5, cv - u[i], cv);
    }

    /// `flush_gen_wav` (mtmd-helper-gen.cpp:2643 @1579b0254): one GEN_WAV
    /// call over the whole utterance, the flow decode is not streamed.
    fn flushGenWav(self: *Chatterbox) bool {
        if (self.decoded or self.codes_buf.items.len == 0) return true;
        if (!self.mtl) {
            // turbo appends a short silence tail before vocoding
            self.codes_buf.appendNTimes(std.heap.c_allocator, 4299, 3) catch oom();
        }
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_wav;
        inp.codes = self.codes_buf.items.ptr;
        inp.n_codes = self.codes_buf.items.len;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: gen_wav decode failed\n", .{});
            return false;
        }
        assign(f32, &self.audio_pcm, out.audio, out.n_samples);
        self.decoded = true;
        return true;
    }

    /// The `read_table` lambda (mtmd-helper-gen.cpp:2684 @1579b0254) of
    /// ensure_cache.
    fn readTable(self: *Chatterbox, name: [*:0]const u8, dst: *std.ArrayList(f32)) bool {
        const n = mod.mtmd.mtmd_gen_audio_read_tensor(self.base.mctx, name, null, 0);
        dst.resize(std.heap.c_allocator, n) catch oom();
        @memset(dst.items, 0.0);
        if (n == 0 or mod.mtmd.mtmd_gen_audio_read_tensor(self.base.mctx, name, dst.items.ptr, n) != n) {
            mod.helper.logErr("mtmd_helper_gen_audio: %s read failed\n", .{name});
            return false;
        }
        return true;
    }

    /// `ensure_cache` (mtmd-helper-gen.cpp:2665 @1579b0254).
    fn ensureCache(self: *Chatterbox) bool {
        if (self.tok_embd.items.len != 0) return true;
        const vocab = self.base.vocab;
        // fused vocab layout: [text 0..speech_base) then the speech tokens
        self.speech_base = findSpecialToken(vocab, "<|speech_0|>");
        if (self.speech_base == token_null) {
            mod.helper.logErr("mtmd_helper_gen_audio: fused speech tokens not found in vocab\n", .{});
            return false;
        }

        const n_tok_embd = llama.api.model.llama_model_get_tok_embd(self.base.model, null);
        if (n_tok_embd != @as(u32, @bitCast(llama.api.vocab.llama_vocab_n_tokens(vocab))) *% @as(u32, @bitCast(self.base.n_embd))) {
            mod.helper.logErr("mtmd_helper_gen_audio: unexpected token embedding size\n", .{});
            return false;
        }
        self.tok_embd.resize(std.heap.c_allocator, n_tok_embd) catch oom();
        @memset(self.tok_embd.items, 0.0);
        _ = llama.api.model.llama_model_get_tok_embd(self.base.model, self.tok_embd.items.ptr);

        // multilingual: the learned position tables
        self.mtl = mod.mtmd.mtmd_gen_audio_read_tensor(self.base.mctx, "a.gen.t3.text_pos_emb", null, 0) > 0;
        if (self.mtl and (!self.readTable("a.gen.t3.text_pos_emb", &self.text_pos) or !self.readTable("a.gen.t3.speech_pos_emb", &self.speech_pos))) return false;
        return true;
    }
};

// -----------------------------------------------------------------------------
// Drama 3

/// Ports `drama3_gen_audio_pipeline` (mtmd-helper-gen.cpp:2735 @1579b0254):
/// the backbone samples the main token of each frame, the codebook tower
/// samples the other codes, Fish DAC makes the PCM. The tower attends over
/// the whole sequence, so it also runs on every prompt row.
const Drama3 = struct {
    base: Base,
    /// a `fish_s2_gen_audio_pipeline` (`FishS2`): its `prompt_segments`,
    /// `max_rows` and `sample_main` overrides (`fishS2PromptSegments`,
    /// `fish_s2_max_rows`, `fishS2SampleMain`)
    fish: bool = false,

    sem_begin: llama.impl.llama_c.llama_token = token_null,
    eos: llama.impl.llama_c.llama_token = token_null,

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    pos: llama.impl.llama_c.llama_pos = 0,
    prompt_tokens: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // one per prompt row, LLAMA_TOKEN_NULL for a reference frame
    ref_codes: std.ArrayList(i32) = .empty, // codes of the reference frames, n_cb per frame
    ref_embd: std.ArrayList(f32) = .empty, // backbone rows of the reference frames
    ref_begin: c_int = 0, // prompt row of the first reference frame
    prompt_pos: c_int = 0,

    rng: stdlib.libcxx.Mt19937 = undefined,
    main_logits: std.ArrayList(f32) = .empty, // see save_main_logits()
    frame: std.ArrayList(i32) = .empty, // codes of the last frame, input of the next tower row
    hist: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // last main tokens, for repetition-aware sampling
    codes_buf: std.ArrayList(i32) = .empty, // frame-major
    n_decoded: usize = 0, // frames already through the codec

    audio_pcm: std.ArrayList(f32) = .empty,
    h_state_buf: std.ArrayList(f32) = .empty,
    out_type: OutType = .wav,
    out_buf: std.ArrayList(u8) = .empty,
    so: StreamOut = .{},

    // repetition-aware sampling: if a semantic draw repeats one of the last ras_window main tokens, draw again with fixed settings
    /// `ras_window` (mtmd-helper-gen.cpp:3078 @1579b0254).
    const ras_window: usize = 16;
    /// `n_cb` (mtmd-helper-gen.cpp:3079 @1579b0254).
    const n_cb: usize = 10;
    /// `n_tower_rows` (mtmd-helper-gen.cpp:3081 @1579b0254): codebook tower KV
    /// rows, one per prompt row but the last, one per frame.
    const n_tower_rows: usize = 4096;
    /// `n_cb_vocab` (mtmd-helper-gen.cpp:3177 @1579b0254): `<|semantic:0..4095|>`.
    const n_cb_vocab: usize = 4096;

    fn deinit(self: *Drama3) void {
        self.base.deinit();
        self.prompt_tokens.deinit(std.heap.c_allocator);
        self.ref_codes.deinit(std.heap.c_allocator);
        self.ref_embd.deinit(std.heap.c_allocator);
        self.main_logits.deinit(std.heap.c_allocator);
        self.frame.deinit(std.heap.c_allocator);
        self.hist.deinit(std.heap.c_allocator);
        self.codes_buf.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.h_state_buf.deinit(std.heap.c_allocator);
        self.out_buf.deinit(std.heap.c_allocator);
    }

    /// `reset` (mtmd-helper-gen.cpp:2739 @1579b0254). The C++ leaves `stream`
    /// alone, `set_input` sets it next.
    fn reset(self: *Drama3) void {
        self.seq_id = 0;
        self.pos = 0;
        self.prompt_tokens.clearRetainingCapacity();
        self.ref_codes.clearRetainingCapacity();
        self.ref_embd.clearRetainingCapacity();
        self.ref_begin = 0;
        self.prompt_pos = 0;
        self.frame.clearRetainingCapacity();
        self.main_logits.clearRetainingCapacity();
        self.hist.clearRetainingCapacity();
        self.codes_buf.clearRetainingCapacity();
        self.n_decoded = 0;
        self.base.dropGenState();
        self.so.pcm_sent = 0;
        self.so.wav_header_sent = false;
        self.audio_pcm.clearRetainingCapacity();
        self.h_state_buf.clearRetainingCapacity();
        self.out_buf.clearRetainingCapacity();
    }

    /// `set_input` (mtmd-helper-gen.cpp:2760 @1579b0254).
    fn setInput(self: *Drama3, inp: *const Inp) i32 {
        self.reset();
        const lctx = self.base.lctx;
        const vocab = self.base.vocab;
        self.seq_id = inp.seq_id;
        self.out_type = inp.out_type;
        self.so.stream = inp.stream;

        // voice cloning: backbone rows from the codec encoder, the codes of the clip go to the gen state
        var ref_rows: std.ArrayList(f32) = .empty;
        defer ref_rows.deinit(std.heap.c_allocator);
        if (inp.speaker_ref != null and !mod.mtmd.mtmd_bitmap_is_voice(inp.speaker_ref.?) and !mod.mtmd.mtmd_support_audio(self.base.mctx)) {
            mod.helper.logWrn("mtmd_helper_gen_audio: mmproj has no speaker encoder (re-convert it for voice cloning), the speaker file is ignored\n", .{});
        } else if (inp.speaker_ref) |sr| {
            if (!self.base.encodeSpeaker(sr, &ref_rows) or !self.base.initGenState(inp.seed) or
                mod.mtmd.mtmd_gen_state_set_ref(self.base.mctx, self.base.gen_state) != 0)
            {
                return 1;
            }
        }

        self.sem_begin = findSpecialToken(vocab, "<|semantic:0|>");
        self.eos = findSpecialToken(vocab, "<|im_end|>");
        if (self.sem_begin == token_null or self.eos == token_null or
            self.sem_begin +% @as(i32, n_cb_vocab) > llama.api.vocab.llama_vocab_n_tokens(vocab))
        {
            mod.helper.logErr("mtmd_helper_gen_audio: missing semantic tokens in vocab\n", .{});
            return 1;
        }

        const text: []const u8 = if (inp.prompt_len == 0) "" else inp.prompt.?[0..inp.prompt_len];
        if (ref_rows.items.len == 0) {
            var text_buf: std.ArrayList(u8) = .empty;
            defer text_buf.deinit(std.heap.c_allocator);
            const ok = if (self.fish) blk: {
                const segs = fishS2PromptSegments(text, &text_buf);
                break :blk self.tokenizeSegments(&segs, &self.prompt_tokens);
            } else blk: {
                const segs = promptSegments(text, &text_buf);
                break :blk self.tokenizeSegments(&segs, &self.prompt_tokens);
            };
            if (!ok) return 1;
        } else if (!self.buildReferencePrompt(text, if (inp.speaker_ref_text) |t| std.mem.span(t) else "", &ref_rows)) {
            return 1;
        }
        if (self.prompt_tokens.items.len >= llama.api.context.llama_n_ctx_seq(lctx) or self.prompt_tokens.items.len > self.maxRows()) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt does not fit in the context\n", .{});
            return 1;
        }
        if (!llama.api.context.llama_memory_seq_rm(llama.api.context.llama_get_memory(lctx), self.seq_id, 0, -1)) {
            mod.helper.logErr("mtmd_helper_gen_audio: cannot reset the sequence\n", .{});
            return 1;
        }
        self.rng = stdlib.libcxx.Mt19937.init(if (inp.seed == std.math.maxInt(u32)) stdlib.libcxx.randomDevice() else inp.seed);
        return if (self.base.gen_state != null or self.base.initGenState(inp.seed)) 0 else 1;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:2806 @1579b0254): runs the tower on
    /// every prompt row to fill its KV, in small batches of rows of one kind
    /// (text tokens or reference frames), every row outputting logits.
    fn stepPrompt(self: *Drama3, n_batch: i32) i32 {
        mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper-gen.cpp", 2807, "n_batch > 0");
        const lctx = self.base.lctx;
        const n_prompt: c_int = @intCast(self.prompt_tokens.items.len);
        if (self.prompt_pos >= n_prompt) return 0;
        const speech = self.isSpeechRow(self.prompt_pos);
        var n = @min(@min(n_batch, n_prompt - self.prompt_pos), 64);
        var i: c_int = 1;
        while (i < n) : (i += 1) {
            if (self.isSpeechRow(self.prompt_pos + i) != speech) {
                n = i;
                break;
            }
        }
        var ret: i32 = 0;
        if (speech) {
            ret = self.decodeEmbdRows(self.ref_embd.items.ptr + @as(usize, @intCast(self.prompt_pos - self.ref_begin)) * self.base.nE(), n);
        } else {
            const batch = llama.api.batch.llama_batch_ext_init(lctx);
            defer llama.api.batch.llama_batch_ext_free(batch);
            if (!batchSetTokens(batch, self.prompt_tokens.items.ptr + @as(usize, @intCast(self.prompt_pos)), n, self.pos, self.seq_id)) {
                return -1;
            }
            i = 0;
            while (i < n) : (i += 1) _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, i, true);
            ret = llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch);
        }
        if (ret != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt decode failed\n", .{});
            return -1;
        }
        i = 0;
        while (i < n) : (i += 1) {
            const row = self.prompt_pos + i;
            const h = llama.api.context.llama_get_embeddings_ith(lctx, i);
            if (row == n_prompt - 1) {
                assign(f32, &self.h_state_buf, h, self.base.nE()); // first frame comes from the last prompt row
                self.saveMainLogits(i);
                break;
            }
            if (!self.runPromptTower(row, h)) return -1;
        }
        self.pos += n;
        self.prompt_pos += n;
        return n_prompt - self.prompt_pos;
    }

    /// `step_gen` (mtmd-helper-gen.cpp:2856 @1579b0254): samples the main
    /// token here, ignoring the caller's.
    fn stepGen(self: *Drama3, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        const lctx = self.base.lctx;
        h_state_out.* = null;
        out_stop.* = false;

        const main = self.sampleMain(self.main_logits.items.ptr);
        const n_rows = self.prompt_tokens.items.len -% 1 +% self.codes_buf.items.len / n_cb;
        if (main == self.eos or @as(u32, @bitCast(self.pos)) >= llama.api.context.llama_n_ctx_seq(lctx) or n_rows >= self.maxRows()) {
            out_stop.* = true;
            return 0;
        }
        self.hist.append(std.heap.c_allocator, main) catch oom();
        if (self.hist.items.len > ras_window) _ = self.hist.orderedRemove(0);

        const next_embd = self.runTower(main - self.sem_begin, self.h_state_buf.items.ptr) orelse return 1;
        self.codes_buf.appendSlice(std.heap.c_allocator, self.frame.items) catch oom();

        if (self.decodeEmbdRows(next_embd, 1) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return 1;
        }
        self.pos += 1;
        h_state_out.* = self.base.takeHState(&self.h_state_buf);
        self.saveMainLogits(-1);

        return if (self.decodeWav(false)) 0 else 1;
    }

    /// `get_output` (mtmd-helper-gen.cpp:2892 @1579b0254).
    fn getOutput(self: *Drama3, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        if (!self.so.stream and self.flush() != 0) return 1;
        return self.base.getOutput(&self.audio_pcm, self.out_type, &self.out_buf, &self.so, out_data, out_data_len, out_n_samples);
    }

    /// `flush` (mtmd-helper-gen.cpp:2940 @1579b0254).
    fn flush(self: *Drama3) i32 {
        return if (self.decodeWav(true)) 0 else 1;
    }

    /// Ports `tokenize_segments` (mtmd-helper-gen.cpp:2946 @1579b0254):
    /// each segment tokenized alone, as the reference does, appended to `out`.
    fn tokenizeSegments(self: *const Drama3, segments: []const []const u8, out: *std.ArrayList(llama.impl.llama_c.llama_token)) bool {
        for (segments) |seg| {
            const ids = std.heap.c_allocator.alloc(llama.impl.llama_c.llama_token, seg.len + 16) catch oom();
            defer std.heap.c_allocator.free(ids);
            const n = llama.api.vocab.llama_tokenize(self.base.vocab, seg.ptr, @intCast(seg.len), ids.ptr, @intCast(ids.len), false, true);
            if (n < 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: tokenization failed\n", .{});
                return false;
            }
            out.appendSlice(std.heap.c_allocator, ids[0..@intCast(n)]) catch oom();
        }
        return true;
    }

    /// Ports `speaker_tag_pos` (mtmd-helper-gen.cpp:2960 @1579b0254): the
    /// offset of the leading speaker tag `<|speaker:N|>` after optional
    /// whitespace, null without one.
    fn speakerTagPos(text: []const u8) ?usize {
        const lead = std.mem.indexOfNone(u8, text, " \t\n\r\x0c\x0b") orelse return null;
        const open = "<|speaker:";
        if (!std.mem.startsWith(u8, text[lead..], open)) return null;
        var i = lead + open.len;
        const digits = i;
        while (i < text.len and text[i] >= '0' and text[i] <= '9') i += 1;
        return if (i > digits and std.mem.startsWith(u8, text[i..], "|>")) lead else null;
    }

    /// Ports `prompt_segments` (mtmd-helper-gen.cpp:2975 @1579b0254): the
    /// reference-bracket-v1 prompt without references. `text_buf` receives
    /// the text with its speaker tag; the segments borrow it.
    fn promptSegments(text: []const u8, text_buf: *std.ArrayList(u8)) [7][]const u8 {
        text_buf.clearRetainingCapacity();
        if (speakerTagPos(text) == null) text_buf.appendSlice(std.heap.c_allocator, "<|speaker:0|> ") catch oom();
        text_buf.appendSlice(std.heap.c_allocator, text) catch oom();
        return .{
            "<|im_start|>system\n",             "convert the provided text to speech", "<|im_end|>\n",
            "<|im_start|>user\n",               text_buf.items,                        "<|im_end|>\n",
            "<|im_start|>assistant\n<|voice|>",
        };
    }

    /// Ports `max_rows` (mtmd-helper-gen.cpp:2986 @1579b0254): prompt rows
    /// but the last + generated frames; fish_s2 has no codebook tower.
    fn maxRows(self: *const Drama3) usize {
        return if (self.fish) fish_s2_max_rows else n_tower_rows;
    }

    /// Ports `decode_embd_rows` (mtmd-helper-gen.cpp:2990 @1579b0254): `n`
    /// speech rows from `pos`, every row outputting logits; a text/speech
    /// stream, so all mrope sections use the same position.
    fn decodeEmbdRows(self: *Drama3, embd: [*]const f32, n: c_int) i32 {
        const rope = llama.api.model.llama_model_rope_type(self.base.model);
        const mrope = rope == llama.impl.llama_c.LLAMA_ROPE_TYPE_MROPE or rope == llama.impl.llama_c.LLAMA_ROPE_TYPE_IMROPE;
        const batch = mod.helper.EmbdBatch.create(embd, n, if (mrope) 4 else 1, self.base.n_embd);
        defer batch.destroy();
        if (mrope) batch.setPositionMrope1d(self.pos, self.seq_id) else batch.setPositionNormal(self.pos, self.seq_id);
        for (0..@intCast(n)) |i| batch.logits.items[i] = 1;
        return llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(self.base.lctx, 0, n));
    }

    /// Ports `is_speech_row` (mtmd-helper-gen.cpp:3005 @1579b0254).
    fn isSpeechRow(self: *const Drama3, row: c_int) bool {
        return row >= self.ref_begin and @as(usize, @intCast(row - self.ref_begin)) < self.ref_embd.items.len / self.base.nE();
    }

    /// Ports `build_reference_prompt` (mtmd-helper-gen.cpp:3011 @1579b0254):
    /// reference-bracket-v1 with one reference (see vLLM-Omni
    /// fish_omni/prompt.py): the system instruction, then
    /// `"\n\n[Reference 1]\nText: <transcript>\nSpeech: "` and one row per
    /// frame of the clip. `ref_rows` is moved into `ref_embd`.
    fn buildReferencePrompt(self: *Drama3, text_in: []const u8, ref_text_in: []const u8, ref_rows: *std.ArrayList(f32)) bool {
        var n_codes: usize = 0;
        const codes = mod.mtmd.mtmd_gen_state_get_ref_codes(self.base.gen_state, &n_codes);
        const n_e = self.base.nE();
        const n_frames = ref_rows.items.len / n_e;
        if (codes == null or n_frames == 0 or n_codes != n_frames * n_cb or ref_rows.items.len != n_frames * n_e) {
            mod.helper.logErr("mtmd_helper_gen_audio: the speaker encoder gave no codes for the clip\n", .{});
            return false;
        }
        // the speaker tag follows "Text: " directly (default speaker 0), an untagged target reuses it
        var ref_text: std.ArrayList(u8) = .empty;
        defer ref_text.deinit(std.heap.c_allocator);
        var tag: []const u8 = "<|speaker:0|>";
        if (speakerTagPos(ref_text_in)) |lead| {
            ref_text.appendSlice(std.heap.c_allocator, ref_text_in[lead..]) catch oom();
            tag = ref_text.items[0..(std.mem.indexOf(u8, ref_text.items, "|>").? + 2)];
        } else {
            ref_text.appendSlice(std.heap.c_allocator, tag) catch oom();
            ref_text.append(std.heap.c_allocator, ' ') catch oom();
            ref_text.appendSlice(std.heap.c_allocator, ref_text_in) catch oom();
        }
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(std.heap.c_allocator);
        if (speakerTagPos(text_in) == null) {
            text.appendSlice(std.heap.c_allocator, tag) catch oom();
            text.append(std.heap.c_allocator, ' ') catch oom();
        }
        text.appendSlice(std.heap.c_allocator, text_in) catch oom();

        const ref_seg = std.mem.concat(std.heap.c_allocator, u8, &.{ "\n\n[Reference 1]\nText: ", ref_text.items, "\nSpeech: " }) catch oom();
        defer std.heap.c_allocator.free(ref_seg);
        var head: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
        defer head.deinit(std.heap.c_allocator);
        var tail: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
        defer tail.deinit(std.heap.c_allocator);
        if (!self.tokenizeSegments(&.{ "<|im_start|>system\n", "convert the provided text to speech reference to the following:", ref_seg }, &head) or
            !self.tokenizeSegments(&.{ "<|im_end|>\n", "<|im_start|>user\n", text.items, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>" }, &tail))
        {
            return false;
        }
        self.prompt_tokens.clearRetainingCapacity();
        self.prompt_tokens.appendSlice(std.heap.c_allocator, head.items) catch oom();
        self.prompt_tokens.appendNTimes(std.heap.c_allocator, token_null, n_frames) catch oom();
        self.prompt_tokens.appendSlice(std.heap.c_allocator, tail.items) catch oom();
        assign(i32, &self.ref_codes, codes, n_codes);
        std.mem.swap(std.ArrayList(f32), &self.ref_embd, ref_rows);
        ref_rows.clearRetainingCapacity();
        self.ref_begin = @intCast(head.items.len);
        return true;
    }

    /// Ports `run_prompt_tower` (mtmd-helper-gen.cpp:3049 @1579b0254): the
    /// tower row of a prompt row. The input frame is the codes of this row
    /// (reference frame) or none; the codes of the next row are forced when
    /// it is a reference frame.
    fn runPromptTower(self: *Drama3, row: c_int, h: ?[*]const f32) bool {
        const cur = self.isSpeechRow(row);
        const next = self.isSpeechRow(row + 1);
        if (next) {
            // [input frame, -1 for a text row | forced next frame]
            self.frame.clearRetainingCapacity();
            self.frame.appendNTimes(std.heap.c_allocator, -1, n_cb) catch oom();
            if (cur) @memcpy(self.frame.items[0..n_cb], self.refFrame(row));
            self.frame.appendSlice(std.heap.c_allocator, self.refFrame(row + 1)) catch oom();
        } else if (cur) {
            assign(i32, &self.frame, self.refFrame(row).ptr, n_cb);
        }
        const ok = self.runTower(if (next) self.frame.items[n_cb] else -1, h) != null;
        self.frame.clearRetainingCapacity();
        return ok;
    }

    /// The `ref_frame` lambda (mtmd-helper-gen.cpp:3052 @1579b0254) of
    /// `run_prompt_tower`: the codes of reference row `r`.
    fn refFrame(self: *const Drama3, r: c_int) []const i32 {
        const off = @as(usize, @intCast(r - self.ref_begin)) * n_cb;
        return self.ref_codes.items[off .. off + n_cb];
    }

    /// Ports `save_main_logits` (mtmd-helper-gen.cpp:3070 @1579b0254): copied
    /// right after our own decode, other sequences may decode on lctx before
    /// the next step_gen; the layout is eos, then semantic codes
    /// 0..n_cb_vocab-1.
    fn saveMainLogits(self: *Drama3, i: i32) void {
        const logits = llama.api.context.llama_get_logits_ith(self.base.lctx, i).?;
        self.main_logits.resize(std.heap.c_allocator, n_cb_vocab + 1) catch oom();
        self.main_logits.items[0] = logits[@intCast(self.eos)];
        const sb: usize = @intCast(self.sem_begin);
        @memcpy(self.main_logits.items[1..], logits[sb .. sb + n_cb_vocab]);
    }

    const Cand = struct { f32, c_int };

    fn candGreater(_: void, a: Cand, b: Cand) bool {
        return a[0] > b[0];
    }

    /// `draw` (mtmd-helper-gen.cpp:3084 @1579b0254): top-p keeps the token
    /// that crosses the threshold, as the reference does.
    fn draw(self: *Drama3, cand_logits: []const f32, temp: f32, top_k: i32, top_p: f32) c_int {
        const cand = std.heap.c_allocator.alloc(Cand, cand_logits.len) catch oom();
        defer std.heap.c_allocator.free(cand);
        for (cand, 0..) |*e, i| e.* = .{ cand_logits[i] / temp, @intCast(i) };
        stdlib.libcxx.sort(Cand, cand, {}, candGreater);
        const lmax = cand[0][0];
        var sum: f64 = 0.0;
        const prob = std.heap.c_allocator.alloc(f64, cand.len) catch oom();
        defer std.heap.c_allocator.free(prob);
        for (cand, 0..) |e, i| {
            prob[i] = stdlib.libm.exp(@as(f64, e[0] - lmax));
            sum += prob[i];
        }
        var n_keep = cand.len;
        if (top_k > 0) n_keep = @min(n_keep, @as(usize, @intCast(top_k)));
        var cum: f64 = 0.0;
        for (0..n_keep) |i| {
            if (cum > @as(f64, top_p) * sum) {
                n_keep = i;
                break;
            }
            cum += prob[i];
        }
        var kept: f64 = 0.0;
        for (0..n_keep) |i| kept += prob[i];
        var r = stdlib.libcxx.uniformF64(&self.rng) * kept;
        for (0..n_keep) |i| {
            r -= prob[i];
            if (r <= 0.0) return cand[i][1];
        }
        return cand[n_keep - 1][1];
    }

    /// `sample_main` (mtmd-helper-gen.cpp:3125 @1579b0254): candidates are
    /// eos, then semantic codes 1.. (the reference never samples code 0);
    /// `logits` as `save_main_logits()` saved them.
    fn sampleMain(self: *Drama3, logits: [*]const f32) llama.impl.llama_c.llama_token {
        if (self.fish) return fishS2SampleMain(self, logits);
        var cand: [n_cb_vocab]f32 = undefined;
        cand[0] = logits[0];
        for (1..n_cb_vocab) |i| cand[i] = logits[1 + i];
        const first = self.toToken(self.draw(&cand, 1.0, 0, 0.9));
        if (first != self.eos and std.mem.indexOfScalar(llama.impl.llama_c.llama_token, self.hist.items, first) != null) {
            return self.toToken(self.draw(&cand, 1.0, 30, 0.95));
        }
        return first;
    }

    fn toToken(self: *const Drama3, i: c_int) llama.impl.llama_c.llama_token {
        return if (i == 0) self.eos else self.sem_begin + i;
    }

    /// `run_tower` (mtmd-helper-gen.cpp:3141 @1579b0254): `code0 < 0` for a
    /// prompt row, else the main code of the next frame. Returns the next
    /// backbone input; the codes of the next frame go to `frame`.
    fn runTower(self: *Drama3, code0: i32, h: ?[*]const f32) ?[*]const f32 {
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_code;
        inp.code0 = code0;
        inp.embd = @constCast(h);
        inp.codes = if (self.frame.items.len == 0) null else self.frame.items.ptr;
        inp.n_codes = self.frame.items.len;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0 or (code0 >= 0 and out.n_codes != n_cb)) {
            mod.helper.logErr("mtmd_helper_gen_audio: codebook tower failed\n", .{});
            return null;
        }
        if (code0 >= 0) assign(i32, &self.frame, out.codes, out.n_codes);
        return out.embd;
    }

    /// `decode_wav` (mtmd-helper-gen.cpp:3160 @1579b0254): the codec is
    /// stateful, so frames can be decoded in pieces.
    fn decodeWav(self: *Drama3, flush_all: bool) bool {
        const n_frames = self.codes_buf.items.len / n_cb;
        return fishDacDecode(self.base.info.type, n_frames, &self.n_decoded, self.so.stream, flush_all, self, struct {
            fn decode(d: *Drama3, start: usize, n: usize) bool {
                var inp = mod.mtmd.mtmd_gen_inp_default(d.base.mctx);
                inp.type = .gen_wav;
                inp.codes = d.codes_buf.items.ptr + start * n_cb;
                inp.n_codes = n * n_cb;
                var out = std.mem.zeroes(mod.mtmd.GenOut);
                if (mod.mtmd.mtmd_gen_audio_process(d.base.mctx, d.base.gen_state, &inp, &out) != 0) {
                    mod.helper.logErr("mtmd_helper_gen_audio: codec decode failed\n", .{});
                    return false;
                }
                if (out.n_samples != 0) d.audio_pcm.appendSlice(std.heap.c_allocator, out.audio.?[0..out.n_samples]) catch oom();
                return true;
            }
        }.decode);
    }
};

/// Ports `mtmd_helper_fish_dac_decode` (mtmd-helper-impl.h:10 @1579b0254):
/// drains the complete frames in codec batches of at most 64, advancing
/// `n_decoded` past a batch only once it decodes. While streaming and not
/// flushing it waits for 7 frames (0.33 s), or 1 for Drama 3's first, so its
/// first audio comes out at once; otherwise it decodes only on a flush.
///
/// Parameters:
/// - `decode`: called as `decode(ctx, start, n)` for frames `[start, start + n)`.
///
/// Return: false when a batch failed to decode.
fn fishDacDecode(@"type": mod.mtmd.GenAudioType, n_frames: usize, n_decoded: *usize, stream: bool, flush_all: bool, ctx: anytype, comptime decode: fn (@TypeOf(ctx), usize, usize) bool) bool {
    const chunk_frames: usize = if (@"type" == .drama3 and n_decoded.* == 0) 1 else 7;
    if (!flush_all and (!stream or n_frames -% n_decoded.* < chunk_frames)) {
        return true;
    }
    while (n_decoded.* < n_frames) {
        const n = @min(n_frames - n_decoded.*, 64);
        if (!decode(ctx, n_decoded.*, n)) {
            return false;
        }
        n_decoded.* += n;
    }
    return true;
}

// -----------------------------------------------------------------------------
// ZONOS3

/// Ports `segment` (mtmd-helper-gen.cpp:3705 @1579b0254), a member of
/// `zonos3_gen_audio_pipeline`: either tokens or embedding rows.
const Zonos3Segment = struct {
    tokens: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    embd: std.ArrayList(f32) = .empty,

    /// Ports `n_rows` (mtmd-helper-gen.cpp:3708 @1579b0254), a member of `segment`.
    fn nRows(self: *const Zonos3Segment, n: c_int) usize {
        return if (self.tokens.items.len == 0) self.embd.items.len / @as(usize, @intCast(n)) else self.tokens.items.len;
    }

    fn deinit(self: *Zonos3Segment) void {
        self.tokens.deinit(std.heap.c_allocator);
        self.embd.deinit(std.heap.c_allocator);
    }
};

/// Ports `zonos3_gen_audio_pipeline` (mtmd-helper-gen.cpp:3396 @1579b0254):
/// one backbone row per frame of 10 codebooks, codebook `j` lagging `j`
/// frames.
const Zonos3 = struct {
    base: Base,

    segments: std.ArrayList(Zonos3Segment) = .empty,
    seg_idx: usize = 0,
    seg_pos: c_int = 0,

    rows: std.ArrayList(i32) = .empty, // delayed rows: silence rows, then the generated ones
    step: c_int = 0,
    eos_row: c_int = -1,
    countdown: c_int = 0,
    done: bool = false,
    n_decoded: usize = 0,
    n_codec_samples: usize = 0,
    flushed: bool = false,

    temp: f32 = 0.75,
    top_k: i32 = 80,
    top_p: f32 = 0.69,
    rep_pen: f32 = 2.4,
    rep_win: i32 = 96,
    rng: stdlib.libcxx.Mt19937 = undefined,

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    pos: llama.impl.llama_c.llama_pos = 0,
    out_type: OutType = .wav,

    h_state_buf: std.ArrayList(f32) = .empty,
    audio_pcm: std.ArrayList(f32) = .empty,
    out_buf: std.ArrayList(u8) = .empty,
    so: StreamOut = .{},

    /// `n_cb` (mtmd-helper-gen.cpp:3680 @1579b0254).
    const n_cb: usize = 10;
    /// `n_vocab` (mtmd-helper-gen.cpp:3681 @1579b0254): codes, EOA, pad.
    const n_vocab: usize = 4098;
    /// `audio_eoa` (mtmd-helper-gen.cpp:3682 @1579b0254).
    const audio_eoa: i32 = 4096;
    /// `audio_pad` (mtmd-helper-gen.cpp:3683 @1579b0254).
    const audio_pad: i32 = 4097;

    // condition_edges of params.json; speed 1 is this many UTF-8 bytes per second, the middle of the rate buckets
    /// `loudness_edges` (mtmd-helper-gen.cpp:3686 @1579b0254).
    const loudness_edges = [_]f32{ -29.778, -26.947, -25.047, -23.3, -21.743, -20.386, -19.186, -17.851, -15.967 };
    /// `rate_edges` (mtmd-helper-gen.cpp:3687 @1579b0254).
    const rate_edges = [_]f32{
        6.546,  8.182,  9.273,  10.31,  11.054, 11.667, 12.193, 12.656, 13.083, 13.476, 13.846, 14.196, 14.53,  14.887, 15.193,
        15.517, 15.865, 16.208, 16.579, 16.972, 17.411, 17.898, 18.434, 19.069, 19.818, 20.816, 22.286, 24.722, 29.25,
    };
    /// `typical_rate` (mtmd-helper-gen.cpp:3691 @1579b0254).
    const typical_rate: f32 = 15.0;

    /// `silence_frame` (mtmd-helper-gen.cpp:3694 @1579b0254): the digital
    /// silence of the ZAC codec (registries/silence_frame_*.json).
    const silence_frame = [n_cb]i32{ 1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337 };
    /// `n_prefill` (mtmd-helper-gen.cpp:3695 @1579b0254).
    const n_prefill: usize = 3;

    /// `samples_per_frame` (mtmd-helper-gen.cpp:3698 @1579b0254).
    const samples_per_frame: usize = 2940;
    /// `out_gain` (mtmd-helper-gen.cpp:3699 @1579b0254): -3 dB of headroom.
    const out_gain: f32 = 0.70794578;

    /// `rep_codebooks` (mtmd-helper-gen.cpp:3701 @1579b0254).
    const rep_codebooks: usize = 6;
    /// `max_frames` (mtmd-helper-gen.cpp:3702 @1579b0254), a static member
    /// that hides, not overrides, `max_frames()`.
    const max_frames: c_int = 2000;
    /// `stream_frames` (mtmd-helper-gen.cpp:3703 @1579b0254).
    const stream_frames: usize = 8;

    fn deinit(self: *Zonos3) void {
        self.base.deinit();
        self.clearSegments();
        self.segments.deinit(std.heap.c_allocator);
        self.rows.deinit(std.heap.c_allocator);
        self.h_state_buf.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.out_buf.deinit(std.heap.c_allocator);
    }

    fn clearSegments(self: *Zonos3) void {
        for (self.segments.items) |*seg| seg.deinit();
        self.segments.clearRetainingCapacity();
    }

    /// `supports_delivery` (mtmd-helper-gen.cpp:3400 @1579b0254).
    pub fn supportsDelivery(_: *const Zonos3) bool {
        return true;
    }

    /// Ports `reset` (mtmd-helper-gen.cpp:3402 @1579b0254), a member of
    /// `zonos3_gen_audio_pipeline`. The C++ leaves `stream` alone,
    /// `set_input` sets it next.
    fn reset(self: *Zonos3) void {
        self.seq_id = 0;
        self.pos = 0;
        self.clearSegments();
        self.seg_idx = 0;
        self.seg_pos = 0;
        self.rows.clearRetainingCapacity();
        self.step = 0;
        self.eos_row = -1;
        self.countdown = 0;
        self.done = false;
        self.n_decoded = 0;
        self.n_codec_samples = 0;
        self.flushed = false;
        self.base.dropGenState();
        self.so.pcm_sent = 0;
        self.so.wav_header_sent = false;
        self.audio_pcm.clearRetainingCapacity();
        self.h_state_buf.clearRetainingCapacity();
        self.out_buf.clearRetainingCapacity();
    }

    /// The `set_input`'s `bucket` lambda (mtmd-helper-gen.cpp:3454
    /// @1579b0254): the bucket of `v` over the checkpoint edges.
    fn bucket(buf: *[24]u8, edges: []const f32, v: f32) []const u8 {
        var n: usize = 0;
        while (n < edges.len and !(v < edges[n])) n += 1; // std::upper_bound
        return std.fmt.bufPrint(buf, "{d}", .{n}) catch unreachable;
    }

    /// Ports `set_input` (mtmd-helper-gen.cpp:3424 @1579b0254), a member of
    /// `zonos3_gen_audio_pipeline`: the prompt is `[voice rows] [condition
    /// rows] BOS text EOS [silence rows]`; the speaker CFG of the reference
    /// is omitted.
    fn setInput(self: *Zonos3, inp: *const Inp) i32 {
        self.reset();
        const mctx = self.base.mctx;
        const vocab = self.base.vocab;
        const lctx = self.base.lctx;
        self.seq_id = inp.seq_id;
        self.out_type = inp.out_type;
        self.so.stream = inp.stream;

        // settings of the reference, only the temperature can be changed
        const def = mod.mtmd.mtmd_gen_inp_default(mctx);
        self.temp = if (inp.temp >= 0.0) inp.temp else def.temp;
        self.top_k = def.top_k;
        self.top_p = def.top_p;
        self.rep_pen = def.penalty_repeat;
        self.rep_win = def.penalty_last_n;
        self.rng = stdlib.libcxx.Mt19937.init(if (inp.seed == std.math.maxInt(u32)) stdlib.libcxx.randomDevice() else inp.seed);

        if (!self.base.initGenState(inp.seed)) {
            return 1;
        }

        // prompt: [voice rows] [condition rows] BOS text EOS [silence rows]
        // the speaker CFG of the reference is omitted: it adds too much code and maintenance cost
        if (inp.speaker_ref) |sr| {
            var seg: Zonos3Segment = .{};
            if (!self.base.encodeSpeaker(sr, &seg.embd)) {
                seg.deinit();
                return 1;
            }
            self.segments.append(std.heap.c_allocator, seg) catch oom();
        }

        // condition rows: the bucket of each value over the checkpoint edges, or unknown
        var lb: [24]u8 = undefined;
        var rb: [24]u8 = undefined;
        const loudness: []const u8 = if (inp.loudness != 0.0) bucket(&lb, &loudness_edges, inp.loudness) else "unk";
        const rate: []const u8 = if (inp.speed != 1.0) bucket(&rb, &rate_edges, inp.speed * typical_rate) else "unk";
        var text: Zonos3Segment = .{};
        var nb1: [64]u8 = undefined;
        var nb2: [64]u8 = undefined;
        const names = [_][]const u8{
            std.fmt.bufPrint(&nb1, "<|loudness_{s}|>", .{loudness}) catch unreachable,
            "<|fmax_unk|>",
            std.fmt.bufPrint(&nb2, "<|speaking_rate_{s}|>", .{rate}) catch unreachable,
        };
        for (names) |name| {
            const t = findSpecialToken(vocab, name);
            if (t == token_null) {
                mod.helper.logErr("mtmd_helper_gen_audio: missing ZONOS3 token %.*s in vocab\n", .{ @as(c_int, @intCast(name.len)), name.ptr });
                text.deinit();
                return 1;
            }
            text.tokens.append(std.heap.c_allocator, t) catch oom();
        }
        const prompt: []const u8 = if (inp.prompt_len == 0) "" else inp.prompt.?[0..inp.prompt_len];
        // `prompt.c_str()` with its size: an embedded NUL is tokenized as the C++ passes it
        const ids = std.heap.c_allocator.alloc(llama.impl.llama_c.llama_token, prompt.len + 16) catch oom();
        defer std.heap.c_allocator.free(ids);
        const n_ids = llama.api.vocab.llama_tokenize(vocab, prompt.ptr, @intCast(prompt.len), ids.ptr, @intCast(ids.len), true, false);
        if (n_ids <= 2) {
            mod.helper.logErr("mtmd_helper_gen_audio: empty prompt or tokenization failed\n", .{});
            text.deinit();
            return 1;
        }
        text.tokens.appendSlice(std.heap.c_allocator, ids[0..@intCast(n_ids)]) catch oom();
        self.segments.append(std.heap.c_allocator, text) catch oom();

        // codec silence, delayed
        var silence: Zonos3Segment = .{};
        var k: usize = 0;
        while (k < n_prefill) : (k += 1) {
            var row: [n_cb]i32 = @splat(audio_pad);
            var cb: usize = 0;
            while (cb <= k and cb < n_cb) : (cb += 1) row[cb] = silence_frame[cb];
            const embd = self.embedRow(&row) orelse {
                silence.deinit();
                return 1;
            };
            silence.embd.appendSlice(std.heap.c_allocator, embd[0..self.base.nE()]) catch oom();
            self.rows.appendSlice(std.heap.c_allocator, &row) catch oom();
        }
        self.segments.append(std.heap.c_allocator, silence) catch oom();

        var n_prompt: usize = 0;
        for (self.segments.items) |*seg| n_prompt += seg.nRows(self.base.n_embd);
        if (n_prompt >= llama.api.context.llama_n_ctx_seq(lctx)) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt does not fit in the context\n", .{});
            return 1;
        }
        if (!llama.api.context.llama_memory_seq_rm(llama.api.context.llama_get_memory(lctx), self.seq_id, 0, -1)) {
            mod.helper.logErr("mtmd_helper_gen_audio: cannot reset the sequence\n", .{});
            return 1;
        }
        return 0;
    }

    /// Ports `step_prompt` (mtmd-helper-gen.cpp:3509 @1579b0254), a member of `zonos3_gen_audio_pipeline`.
    pub fn stepPrompt(self: *Zonos3, n_batch: i32) i32 {
        mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper-gen.cpp", 3510, "n_batch > 0");
        const lctx = self.base.lctx;
        const n_embd = self.base.n_embd;
        if (self.seg_idx >= self.segments.items.len) {
            return 0;
        }
        const seg = &self.segments.items[self.seg_idx];
        const n_rows: c_int = @intCast(seg.nRows(n_embd));
        const n = @min(n_batch, n_rows - self.seg_pos);
        const last = self.seg_idx + 1 == self.segments.items.len and self.seg_pos + n == n_rows;

        var ret: i32 = 0;
        if (seg.tokens.items.len != 0) {
            const batch = llama.api.batch.llama_batch_ext_init(lctx);
            defer llama.api.batch.llama_batch_ext_free(batch);
            if (!batchSetTokens(batch, seg.tokens.items.ptr + @as(usize, @intCast(self.seg_pos)), n, self.pos, self.seq_id)) {
                return -1;
            }
            if (last) {
                _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, n - 1, true);
            }
            ret = llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch);
        } else {
            const batch = mod.helper.EmbdBatch.create(seg.embd.items.ptr + @as(usize, @intCast(self.seg_pos)) * @as(usize, @intCast(n_embd)), n, 1, n_embd);
            defer batch.destroy();
            batch.setPositionNormal(self.pos, self.seq_id);
            batch.logits.items[@intCast(n - 1)] = @intFromBool(last);
            ret = llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n));
        }
        if (ret != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt decode failed\n", .{});
            return -1;
        }
        self.pos += n;
        self.seg_pos += n;
        if (self.seg_pos == n_rows) {
            self.seg_idx += 1;
            self.seg_pos = 0;
        }

        var n_left: i32 = 0;
        for (self.segments.items[self.seg_idx..], self.seg_idx..) |*sg, i| {
            n_left += @as(i32, @intCast(sg.nRows(n_embd))) - (if (i == self.seg_idx) self.seg_pos else 0);
        }
        if (n_left == 0) {
            const h = llama.api.context.llama_get_embeddings_ith(lctx, -1);
            assign(f32, &self.h_state_buf, h, self.base.nE());
        }
        return n_left;
    }

    /// Ports `step_gen` (mtmd-helper-gen.cpp:3557 @1579b0254), a member of
    /// `zonos3_gen_audio_pipeline`: samples a frame from the codebook
    /// heads, the caller's token and hidden state unused.
    fn stepGen(self: *Zonos3, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        const mctx = self.base.mctx;
        const lctx = self.base.lctx;
        h_state_out.* = null;
        out_stop.* = false;
        if (self.done) {
            out_stop.* = true;
            return 0;
        }

        var inp = mod.mtmd.mtmd_gen_inp_default(mctx);
        inp.type = .gen_code;
        inp.embd = if (self.h_state_buf.capacity == 0) null else self.h_state_buf.items.ptr;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(mctx, self.base.gen_state, &inp, &out) != 0 or out.n_feats != n_cb * n_vocab) {
            mod.helper.logErr("mtmd_helper_gen_audio: codebook heads failed\n", .{});
            return 1;
        }

        var frame: [n_cb]i32 = undefined;
        for (0..n_cb) |cb| frame[cb] = self.sample(out.feats.? + cb * n_vocab, cb);
        // codebooks whose delayed stream has not started yet are pad
        const r: c_int = @as(c_int, @intCast(n_prefill)) + self.step;
        var cb: c_int = r + 1;
        while (cb < n_cb) : (cb += 1) frame[@intCast(cb)] = audio_pad;
        self.rows.appendSlice(std.heap.c_allocator, &frame) catch oom();
        self.step += 1;

        // after EOA, n_cb + 1 more rows flush the delay
        var max_eoa: c_int = -1;
        for (frame, 0..) |c, i| {
            if (c == audio_eoa) max_eoa = @intCast(i);
        }
        if (self.eos_row < 0 and max_eoa >= 0) {
            self.eos_row = @max(0, r - max_eoa);
            self.countdown = n_cb + 1;
        }
        if (blk: {
            if (self.countdown > 0) {
                self.countdown -= 1;
                if (self.countdown == 0) break :blk true;
            }
            break :blk self.step >= max_frames or @as(u32, @bitCast(self.pos)) >= llama.api.context.llama_n_ctx_seq(lctx);
        }) {
            self.done = true;
            out_stop.* = true;
            return 0;
        }

        const next = self.embedRow(&frame) orelse return 1;
        const batch = mod.helper.EmbdBatch.create(next, 1, 1, self.base.n_embd);
        defer batch.destroy();
        batch.setPositionNormal(self.pos, self.seq_id);
        batch.logits.items[0] = 1;
        if (llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, 1)) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return 1;
        }
        self.pos += 1;
        h_state_out.* = self.base.takeHState(&self.h_state_buf);

        if (self.so.stream) {
            return if (self.decodeStream()) 0 else 1;
        }
        return 0;
    }

    /// Ports `get_output` (mtmd-helper-gen.cpp:3627 @1579b0254), a member of
    /// `zonos3_gen_audio_pipeline`: after a flush, everything, or with
    /// `stream` only the audio since the previous call.
    fn getOutput(self: *Zonos3, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        if (!self.so.stream and self.flush() != 0) {
            return 1;
        }
        return self.base.getOutput(&self.audio_pcm, self.out_type, &self.out_buf, &self.so, out_data, out_data_len, out_n_samples);
    }

    /// Ports `flush` (mtmd-helper-gen.cpp:3675 @1579b0254), a member of `zonos3_gen_audio_pipeline`.
    fn flush(self: *Zonos3) i32 {
        return if (self.decodeWav(true)) 0 else 1;
    }

    /// Ports `embed_row` (mtmd-helper-gen.cpp:3711 @1579b0254), a member of
    /// `zonos3_gen_audio_pipeline`: the backbone row of a frame of codes.
    fn embedRow(self: *Zonos3, codes: []const i32) ?[*]const f32 {
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_code;
        inp.codes = @constCast(codes.ptr);
        inp.n_codes = codes.len;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: codebook embedding failed\n", .{});
            return null;
        }
        return out.embd;
    }

    fn ordGreater(p: []const f64, a: usize, b: usize) bool {
        return p[a] > p[b];
    }

    /// Ports `sample` (mtmd-helper-gen.cpp:3725 @1579b0254), a member of
    /// `zonos3_gen_audio_pipeline`: the reference sampler
    /// (servers/ggml/src/zonos3-sampler.cpp).
    fn sample(self: *Zonos3, in: [*]const f32, cb: usize) i32 {
        var l: [n_vocab]f32 = in[0..n_vocab].*;
        l[@intCast(audio_pad)] = -std.math.inf(f32);

        if (self.rep_pen != 1.0 and cb < rep_codebooks) {
            const n_rows = self.rows.items.len / n_cb - n_prefill;
            const n_win = @min(n_rows, @as(usize, @intCast(@max(self.rep_win, 0))));
            var seen: [@intCast(audio_eoa)]bool = @splat(false);
            var f = n_prefill + n_rows - n_win;
            while (f < n_prefill + n_rows) : (f += 1) {
                const c = self.rows.items[f * n_cb + cb];
                if (c >= 0 and c < audio_eoa and !seen[@intCast(c)]) {
                    seen[@intCast(c)] = true;
                    const cu: usize = @intCast(c);
                    l[cu] = if (l[cu] > 0.0) l[cu] / self.rep_pen else l[cu] * self.rep_pen;
                }
            }
        }

        if (self.temp <= 0.0) {
            return @intCast(std.mem.indexOfMax(f32, &l)); // std::max_element: the first maximum
        }
        for (&l) |*v| v.* /= self.temp;

        var kth: f32 = -std.math.inf(f32);
        if (self.top_k > 0 and self.top_k < n_vocab) {
            // std::nth_element with std::greater: only the k-th largest value is read
            var tmp: [n_vocab]f32 = l;
            std.mem.sort(f32, &tmp, {}, std.sort.desc(f32));
            kth = tmp[@as(usize, @intCast(self.top_k)) - 1];
        }
        var idx: std.ArrayList(i32) = .empty;
        defer idx.deinit(std.heap.c_allocator);
        for (l, 0..) |v, i| {
            if (v >= kth and v > -std.math.inf(f32)) idx.append(std.heap.c_allocator, @intCast(i)) catch oom();
        }
        var lmax: f32 = -std.math.inf(f32);
        for (idx.items) |i| lmax = stdlib.libcxx.max(f32, lmax, l[@intCast(i)]);
        const p = std.heap.c_allocator.alloc(f64, idx.items.len) catch oom();
        defer std.heap.c_allocator.free(p);
        var sum: f64 = 0.0;
        for (idx.items, 0..) |i, j| {
            p[j] = stdlib.libm.exp(@as(f64, l[@intCast(i)] - lmax));
            sum += p[j];
        }
        const ord = std.heap.c_allocator.alloc(usize, idx.items.len) catch oom();
        defer std.heap.c_allocator.free(ord);
        for (ord, 0..) |*o, j| o.* = j;
        stdlib.libcxx.sort(usize, ord, @as([]const f64, p), ordGreater);
        if (self.top_p > 0.0 and self.top_p < 1.0) {
            var before: f64 = 0.0;
            for (ord) |j| {
                const pj = p[j];
                if (before > @as(f64, self.top_p) * sum) {
                    p[j] = 0.0;
                }
                before += pj;
            }
        }
        var kept: f64 = 0.0;
        for (p) |v| kept += v;
        var u = stdlib.libcxx.uniformReal(f64, &self.rng, 0.0, kept);
        for (p, 0..) |pj, j| {
            u -= pj;
            if (u <= 0.0 and pj > 0.0) {
                return idx.items[j];
            }
        }
        return idx.items[ord[0]];
    }

    /// Ports `n_ready` (mtmd-helper-gen.cpp:3801 @1579b0254), a member of
    /// `zonos3_gen_audio_pipeline`: the frames with all codebooks known.
    fn nReady(self: *const Zonos3) usize {
        const n_rows = self.rows.items.len / n_cb;
        var n: usize = if (n_rows >= n_cb) n_rows - (n_cb - 1) else 0;
        if (self.eos_row >= 0) {
            n = @min(n, @as(usize, @intCast(self.eos_row)));
        }
        return n;
    }

    /// Ports `decode_stream` (mtmd-helper-gen.cpp:3812 @1579b0254), a member
    /// of `zonos3_gen_audio_pipeline`: streaming, as the reference does for
    /// the first audio: the silence frames decoded with silence codes only,
    /// then the first generated frame from its first code alone; later
    /// chunks of complete frames grow 2, 4, 8.
    fn decodeStream(self: *Zonos3) bool {
        if (self.n_decoded == 0) {
            const n_rows = self.rows.items.len / n_cb;
            if (n_rows <= n_prefill or self.rows.items[n_prefill * n_cb] >= audio_eoa) {
                return true;
            }
            var codes: std.ArrayList(i32) = .empty;
            defer codes.deinit(std.heap.c_allocator);
            for (0..n_prefill) |_| codes.appendSlice(std.heap.c_allocator, &silence_frame) catch oom();
            for (0..n_cb) |cb| {
                const r = n_prefill + cb;
                const c: i32 = if (r < n_rows) self.rows.items[r * n_cb + cb] else -1;
                codes.append(std.heap.c_allocator, if (c >= audio_eoa) -1 else c) catch oom();
            }
            if (!self.runCodec(codes.items.ptr, codes.items.len)) {
                return false;
            }
            self.n_decoded = n_prefill + 1;
            return true;
        }
        const n_chunk = @min(stream_frames, self.n_decoded - n_prefill + 1);
        if (self.nReady() >= self.n_decoded + n_chunk) {
            return self.decodeWav(false);
        }
        return true;
    }

    /// Ports `decode_wav` (mtmd-helper-gen.cpp:3841 @1579b0254), a member of
    /// `zonos3_gen_audio_pipeline`: the silence frames are decoded too, as
    /// left context.
    fn decodeWav(self: *Zonos3, final: bool) bool {
        const n_frames = self.nReady();
        var codes: std.ArrayList(i32) = .empty;
        defer codes.deinit(std.heap.c_allocator);
        while (self.n_decoded < n_frames) {
            const n = @min(n_frames - self.n_decoded, 64);
            codes.resize(std.heap.c_allocator, n * n_cb) catch oom();
            for (0..n) |f| {
                for (0..n_cb) |cb| {
                    // EOA and pad have no codec row
                    const c = self.rows.items[(self.n_decoded + f + cb) * n_cb + cb];
                    codes.items[f * n_cb + cb] = std.math.clamp(c, 0, audio_eoa - 1);
                }
            }
            if (!self.runCodec(codes.items.ptr, codes.items.len)) {
                return false;
            }
            self.n_decoded += n;
        }
        if (final and self.done and self.n_decoded > 0 and !self.flushed) {
            self.flushed = true;
            return self.runCodec(null, 0);
        }
        return true;
    }

    /// Ports `run_codec` (mtmd-helper-gen.cpp:3866 @1579b0254), a member of
    /// `zonos3_gen_audio_pipeline`: the audio of the silence frames is
    /// dropped, then the output gain and soft limiter of the reference.
    fn runCodec(self: *Zonos3, codes: ?[*]const i32, n_codes: usize) bool {
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_wav;
        inp.codes = @constCast(codes);
        inp.n_codes = n_codes;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: codec decode failed\n", .{});
            return false;
        }
        const knee = stdlib.libm.powf(10.0, -1.0 / 20.0);
        var i: usize = 0;
        while (i < out.n_samples) : ({
            i += 1;
            self.n_codec_samples += 1;
        }) {
            if (self.n_codec_samples < n_prefill * samples_per_frame) {
                continue;
            }
            const x = out.audio.?[i] * out_gain;
            const a = @abs(x);
            self.audio_pcm.append(std.heap.c_allocator, if (a <= knee) x else std.math.copysign(@mulAdd(f32, 1.0 - knee, stdlib.libm.tanhf((a - knee) / (1.0 - knee)), knee), x)) catch oom();
        }
        return true;
    }
};

// -----------------------------------------------------------------------------
// Fish Audio S2

/// Ports `prompt_part` (mtmd-helper-gen.cpp:3323 @1579b0254), a member of
/// `fish_s2_gen_audio_pipeline`: token ids, or backbone input rows of
/// `n_embd` floats.
const FishS2Part = struct {
    tokens: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    rows: std.ArrayList(f32) = .empty,

    /// Ports `size` (mtmd-helper-gen.cpp:3326 @1579b0254), a member of `prompt_part`.
    fn size(self: *const FishS2Part, n_embd: c_int) c_int {
        return if (self.rows.items.len == 0) @intCast(self.tokens.items.len) else @intCast(self.rows.items.len / @as(usize, @intCast(n_embd)));
    }

    fn deinit(self: *FishS2Part) void {
        self.tokens.deinit(std.heap.c_allocator);
        self.rows.deinit(std.heap.c_allocator);
    }
};

/// Ports `fish_s2_gen_audio_pipeline` (mtmd-helper-gen.cpp:3208 @1579b0254):
/// Fish Audio S2 Pro, the same tokens, main-token loop and Fish DAC as
/// drama-3 (`d`, with `Drama3.fish` set for its `prompt_segments`,
/// `max_rows` and `sample_main` overrides); the fast AR only runs on
/// generated frames, so the prompt is a plain decode.
const FishS2 = struct {
    d: Drama3,
    parts: std.ArrayList(FishS2Part) = .empty,
    part_idx: usize = 0,
    part_pos: c_int = 0,

    fn deinit(self: *FishS2) void {
        self.clearParts();
        self.parts.deinit(std.heap.c_allocator);
        self.d.deinit();
    }

    fn clearParts(self: *FishS2) void {
        for (self.parts.items) |*p| p.deinit();
        self.parts.clearRetainingCapacity();
    }

    /// Ports `reset` (mtmd-helper-gen.cpp:3212 @1579b0254), a member of `fish_s2_gen_audio_pipeline`.
    fn reset(self: *FishS2) void {
        self.d.reset();
        self.clearParts();
        self.part_idx = 0;
        self.part_pos = 0;
    }

    /// Ports `set_input` (mtmd-helper-gen.cpp:3220 @1579b0254), a member of
    /// `fish_s2_gen_audio_pipeline`: voice cloning (sglang-omni
    /// fishaudio_s2_pro) is a system message with the transcript and the
    /// codec rows of the clip.
    fn setInput(self: *FishS2, inp: *const Inp) i32 {
        var ref_rows: std.ArrayList(f32) = .empty;
        defer ref_rows.deinit(std.heap.c_allocator);
        if (inp.speaker_ref) |sr| {
            if (!self.d.base.encodeSpeaker(sr, &ref_rows)) return 1;
        }
        var text_inp = inp.*;
        text_inp.speaker_ref = null;
        if (self.d.setInput(&text_inp) != 0) {
            return 1;
        }
        // `reset()` in drama3's `set_input` is virtual: the parts go too
        self.clearParts();
        self.part_idx = 0;
        self.part_pos = 0;

        const n_embd = self.d.base.n_embd;
        var n_total: usize = self.d.prompt_tokens.items.len;
        if (ref_rows.items.len != 0) {
            // optional, the reference leaves the text empty when it has none
            var ref_text: std.ArrayList(u8) = .empty;
            defer ref_text.deinit(std.heap.c_allocator);
            const given: []const u8 = if (inp.speaker_ref_text) |t| std.mem.span(t) else "";
            if (given.len != 0 and !std.mem.startsWith(u8, given, "<|speaker:")) ref_text.appendSlice(std.heap.c_allocator, "<|speaker:0|>") catch oom();
            ref_text.appendSlice(std.heap.c_allocator, given) catch oom();

            var head: FishS2Part = .{};
            var rows: FishS2Part = .{};
            var tail: FishS2Part = .{};
            if (!self.d.tokenizeSegments(&.{ "<|im_start|>system\n", "convert the provided text to speech reference to the following:\n\nText:\n", ref_text.items, "\n\nSpeech:\n" }, &head.tokens) or
                !self.d.tokenizeSegments(&.{"<|im_end|>\n"}, &tail.tokens))
            {
                head.deinit();
                tail.deinit();
                return 1;
            }
            std.mem.swap(std.ArrayList(f32), &rows.rows, &ref_rows);
            for ([_]*FishS2Part{ &head, &rows, &tail }) |part| {
                n_total += @intCast(part.size(n_embd));
                self.parts.append(std.heap.c_allocator, part.*) catch oom();
            }
        }
        if (n_total >= llama.api.context.llama_n_ctx_seq(self.d.base.lctx)) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt does not fit in the context\n", .{});
            return 1;
        }
        var text: FishS2Part = .{};
        text.tokens.appendSlice(std.heap.c_allocator, self.d.prompt_tokens.items) catch oom();
        self.parts.append(std.heap.c_allocator, text) catch oom();
        return 0;
    }

    fn stepGen(self: *FishS2, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        return self.d.stepGen(h_state_out, out_stop);
    }

    fn getOutput(self: *FishS2, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        return self.d.getOutput(out_sample_rate, out_data, out_data_len, out_n_samples);
    }

    fn flush(self: *FishS2) i32 {
        return self.d.flush();
    }

    /// Ports `step_prompt` (mtmd-helper-gen.cpp:3261 @1579b0254), a member of
    /// `fish_s2_gen_audio_pipeline`: the first frame comes from the last
    /// prompt row.
    pub fn stepPrompt(self: *FishS2, n_batch: i32) i32 {
        mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper-gen.cpp", 3262, "n_batch > 0");
        const d = &self.d;
        const lctx = d.base.lctx;
        const n_embd = d.base.n_embd;
        if (self.part_idx >= self.parts.items.len) {
            return 0;
        }
        const part = &self.parts.items[self.part_idx];
        const n_part = part.size(n_embd);
        const n = @min(n_batch, n_part - self.part_pos);
        const last = self.part_idx + 1 == self.parts.items.len and self.part_pos + n == n_part;

        var ret: i32 = 0;
        if (part.rows.items.len == 0) {
            const batch = llama.api.batch.llama_batch_ext_init(lctx);
            defer llama.api.batch.llama_batch_ext_free(batch);
            if (!batchSetTokens(batch, part.tokens.items.ptr + @as(usize, @intCast(self.part_pos)), n, d.pos, d.seq_id)) {
                return -1;
            }
            if (last) {
                _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, n - 1, true);
            }
            ret = llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch);
        } else {
            const batch = mod.helper.EmbdBatch.create(part.rows.items.ptr + @as(usize, @intCast(self.part_pos)) * @as(usize, @intCast(n_embd)), n, 1, n_embd);
            defer batch.destroy();
            batch.setPositionNormal(d.pos, d.seq_id);
            ret = llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n));
        }
        if (ret != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt decode failed\n", .{});
            return -1;
        }
        if (last) {
            const h = llama.api.context.llama_get_embeddings_ith(lctx, -1);
            assign(f32, &d.h_state_buf, h, d.base.nE());
            d.saveMainLogits(-1);
        }
        d.pos += n;
        self.part_pos += n;
        if (self.part_pos == n_part) {
            self.part_idx += 1;
            self.part_pos = 0;
        }
        var n_left: i32 = -self.part_pos;
        for (self.parts.items[self.part_idx..]) |*p| n_left += p.size(n_embd);
        return n_left;
    }
};

/// Ports `prompt_segments` (mtmd-helper-gen.cpp:3310 @1579b0254), the
/// `fish_s2_gen_audio_pipeline` override: the reference (sglang-omni
/// fishaudio_s2_pro) has no system message. `text` receives the prompt
/// with its speaker tag; the segments borrow it.
fn fishS2PromptSegments(prompt: []const u8, text: *std.ArrayList(u8)) [4][]const u8 {
    text.clearRetainingCapacity();
    if (!std.mem.startsWith(u8, prompt, "<|speaker:")) text.appendSlice(std.heap.c_allocator, "<|speaker:0|>") catch oom();
    text.appendSlice(std.heap.c_allocator, prompt) catch oom();
    return .{ "<|im_start|>user\n", text.items, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>" };
}

/// `max_rows` (mtmd-helper-gen.cpp:3320 @1579b0254), the
/// `fish_s2_gen_audio_pipeline` override: no codebook tower, only the
/// context limits the length.
const fish_s2_max_rows: usize = std.math.maxInt(usize);

const FishCand = struct { f32, llama.impl.llama_c.llama_token };

fn fishCandGreater(_: void, a: FishCand, b: FishCand) bool {
    return a[0] > b[0];
}

/// Ports `sample_main` (mtmd-helper-gen.cpp:3335 @1579b0254), the
/// `fish_s2_gen_audio_pipeline` override, as the reference samples: a
/// repetition penalty over the last `ras_window` main tokens, top-k, top-p
/// on the untempered logits (the crossing token is dropped), then the
/// temperature; a repeat within the last 4 main tokens switches to the RAS
/// settings. `logits` as `save_main_logits()` saved them.
fn fishS2SampleMain(d: *Drama3, logits: [*]const f32) llama.impl.llama_c.llama_token {
    const top_k: usize = 30;
    const rep_penalty: f32 = 1.1;
    const n_vocab: usize = Drama3.n_cb_vocab;

    const cand = std.heap.c_allocator.alloc(FishCand, n_vocab + 1) catch oom();
    defer std.heap.c_allocator.free(cand);
    cand[0] = .{ logits[0], d.eos };
    for (0..n_vocab) |i| cand[1 + i] = .{ logits[1 + i], d.sem_begin + @as(llama.impl.llama_c.llama_token, @intCast(i)) };
    for (cand) |*c| {
        if (std.mem.indexOfScalar(llama.impl.llama_c.llama_token, d.hist.items, c[1]) != null) {
            c[0] = if (c[0] < 0.0) c[0] * rep_penalty else c[0] / rep_penalty;
        }
    }

    var ras = false;
    if (d.hist.items.len >= 4) {
        var last4: [4]llama.impl.llama_c.llama_token = d.hist.items[d.hist.items.len - 4 ..][0..4].*;
        std.mem.sort(llama.impl.llama_c.llama_token, &last4, {}, std.sort.asc(llama.impl.llama_c.llama_token));
        for (0..3) |i| {
            if (last4[i] == last4[i + 1]) ras = true;
        }
    }
    const temp: f32 = if (ras) 1.0 else 0.8;
    const top_p: f32 = if (ras) 0.9 else 0.8;

    const k: usize = @min(top_k, cand.len);
    stdlib.libcxx.partialSort(FishCand, cand, k, {}, fishCandGreater);

    var prob: [top_k]f64 = undefined;
    var sum: f64 = 0.0;
    for (0..k) |i| {
        prob[i] = stdlib.libm.exp(@as(f64, cand[i][0] - cand[0][0]));
        sum += prob[i];
    }
    var n_keep = k;
    var cum: f64 = 0.0;
    for (0..k) |i| {
        cum += prob[i];
        if (i > 0 and cum > @as(f64, top_p) * sum) {
            n_keep = i;
            break;
        }
    }

    var kept: f64 = 0.0;
    for (0..n_keep) |i| {
        prob[i] = stdlib.libm.exp(@as(f64, cand[i][0] - cand[0][0]) / @as(f64, temp));
        kept += prob[i];
    }
    var r = stdlib.libcxx.uniformF64(&d.rng) * kept;
    for (0..n_keep) |i| {
        r -= prob[i];
        if (r <= 0.0) {
            return cand[i][1];
        }
    }
    return cand[n_keep - 1][1];
}

// -----------------------------------------------------------------------------
// Kokoro and tiny-voca: not autoregressive, the backbone encodes the phonemes,
// the mmproj turns its states into the whole utterance

/// `strstr(chars, text)` on a token's text: the token is one of `chars`.
fn tokenIsAny(vocab: ?*const llama.impl.llama_c.struct_llama_vocab, id: llama.impl.llama_c.llama_token, chars: []const u8) bool {
    const text = std.mem.span(@as([*:0]const u8, @ptrCast(llama.api.vocab.llama_vocab_get_text(vocab, id))));
    return text.len != 0 and std.mem.indexOf(u8, chars, text) != null;
}

/// Ports `get_output` and `get_output` (mtmd-helper-gen.cpp:1266, 1524
/// @1579b0254) of the kokoro and tiny-voca pipelines, the same in both: the
/// audio comes out in one chunk after `flush()` when streaming.
fn wholeUtteranceOutput(p: anytype, sample_rate: *i32, data: *?[*]const u8, data_len: *usize, n_samples: ?*i64) i32 {
    sample_rate.* = p.base.info.sample_rate;
    data_len.* = 0;
    if (n_samples) |n| n.* = 0;
    if (p.stream) {
        // the audio comes out in one chunk after flush()
        if (!p.decoded or p.sent) return 0;
        p.sent = true;
    } else if (!p.decodeAudio()) {
        return 1;
    }
    if (n_samples) |n| n.* = @intCast(p.audio.items.len);
    if (p.out_type == .pcm) {
        data.* = if (p.audio.capacity == 0) null else @ptrCast(p.audio.items.ptr);
        data_len.* = p.audio.items.len * @sizeOf(f32);
    } else {
        p.wav.clearRetainingCapacity();
        if (!writeWav16(&p.wav, p.audio.items, p.base.info.sample_rate, 1)) return 1;
        data.* = if (p.wav.capacity == 0) null else p.wav.items.ptr;
        data_len.* = p.wav.items.len;
    }
    return 0;
}

/// The per-segment GEN_WAV loop of the kokoro and tiny-voca pipelines'
/// `decode_audio` and `decode_audio` (mtmd-helper-gen.cpp:1324, 1668 @1579b0254).
fn decodeSegments(p: anytype) bool {
    var codes: std.ArrayList(i32) = .empty;
    defer codes.deinit(std.heap.c_allocator);
    for (p.segments.items) |*seg| {
        codes.clearRetainingCapacity();
        codes.appendSlice(std.heap.c_allocator, seg.tokens.items) catch oom();
        var inp = mod.mtmd.mtmd_gen_inp_default(p.base.mctx);
        inp.type = .gen_wav;
        inp.codes = if (codes.capacity == 0) null else codes.items.ptr;
        inp.n_codes = codes.items.len;
        inp.feats = if (seg.feats.capacity == 0) null else seg.feats.items.ptr;
        inp.n_feats = seg.feats.items.len;
        inp.speed = p.speed;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(p.base.mctx, p.base.gen_state, &inp, &out) != 0) return false;
        if (out.n_samples != 0) p.audio.appendSlice(std.heap.c_allocator, out.audio.?[0..out.n_samples]) catch oom();
    }
    return true;
}

/// The voice table `voice.<name>` of the mmproj, all of it; empty when the
/// tensor is missing or cannot be read.
fn readVoiceTable(mctx: *mod.mtmd.Context, name: [*:0]const u8, table: *std.ArrayList(f32)) bool {
    const n = mod.mtmd.mtmd_gen_audio_read_tensor(mctx, name, null, 0);
    table.clearRetainingCapacity();
    table.appendNTimes(std.heap.c_allocator, 0.0, n) catch oom();
    return mod.mtmd.mtmd_gen_audio_read_tensor(mctx, name, if (table.capacity == 0) null else table.items.ptr, table.items.len) == table.items.len;
}

/// One segment of the non-autoregressive pipelines: its tokens, and its
/// backbone input rows (tiny-voca) and conditioning features.
const PhonemeSegment = struct {
    tokens: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    embd: std.ArrayList(f32) = .empty, // encoder input rows (tiny-voca)
    feats: std.ArrayList(f32) = .empty, // the voice row, then the backbone state of each token

    fn deinit(self: *PhonemeSegment) void {
        self.tokens.deinit(std.heap.c_allocator);
        self.embd.deinit(std.heap.c_allocator);
        self.feats.deinit(std.heap.c_allocator);
    }
};

fn freeSegments(segments: *std.ArrayList(PhonemeSegment)) void {
    for (segments.items) |*s| s.deinit();
    segments.clearRetainingCapacity();
}

/// Ports `kokoro_gen_audio_pipeline` (mtmd-helper-gen.cpp:1129 @1579b0254):
/// the prompt is a phoneme string (the output of the "tts" chat template),
/// one token per character; the backbone encodes each segment once and the
/// mmproj turns its states into the whole utterance.
const Kokoro = struct {
    base: Base,

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    token_of: std.StringHashMapUnmanaged(llama.impl.llama_c.llama_token) = .empty, // keys borrowed from the vocab
    segments: std.ArrayList(PhonemeSegment) = .empty,
    n_encoded: usize = 0,
    speed: f32 = 1.0,
    audio: std.ArrayList(f32) = .empty,
    wav: std.ArrayList(u8) = .empty,
    out_type: OutType = .wav,
    stream: bool = false,
    decoded: bool = false,
    sent: bool = false,

    /// `n_voice_row` (mtmd-helper-gen.cpp:1350 @1579b0254): decoder style,
    /// then predictor style.
    const n_voice_row: usize = 256;

    fn deinit(self: *Kokoro) void {
        self.base.deinit();
        self.token_of.deinit(std.heap.c_allocator);
        freeSegments(&self.segments);
        self.segments.deinit(std.heap.c_allocator);
        self.audio.deinit(std.heap.c_allocator);
        self.wav.deinit(std.heap.c_allocator);
    }

    /// `supports_speed` (mtmd-helper-gen.cpp:1134 @1579b0254): the predicted
    /// durations are divided by the speed.
    pub fn supportsSpeed(_: *const Kokoro) bool {
        return true;
    }

    /// `reset` (mtmd-helper-gen.cpp:1136 @1579b0254).
    fn reset(self: *Kokoro) void {
        freeSegments(&self.segments);
        self.audio.clearRetainingCapacity();
        self.wav.clearRetainingCapacity();
        self.n_encoded = 0;
        self.decoded = false;
        self.sent = false;
    }

    /// `set_input` (mtmd-helper-gen.cpp:1145 @1579b0254).
    fn setInput(self: *Kokoro, inp: *const Inp) i32 {
        self.reset();
        const lctx = self.base.lctx;
        const vocab = self.base.vocab;
        if (inp.prompt == null or inp.prompt_len == 0 or inp.seq_id < 0 or @as(u32, @intCast(inp.seq_id)) >= llama.api.context.llama_n_seq_max(lctx)) {
            mod.helper.logErr("mtmd_helper_gen_audio: kokoro requires a prompt\n", .{});
            return 1;
        }
        if (inp.speaker_ref != null and !mod.mtmd.mtmd_bitmap_is_voice(inp.speaker_ref.?)) {
            mod.helper.logErr("mtmd_helper_gen_audio: kokoro has no voice cloning, use one of its voices\n", .{});
            return 1;
        }
        self.seq_id = inp.seq_id;
        self.out_type = inp.out_type;
        self.stream = inp.stream;
        self.speed = inp.speed;

        // one token per phoneme character, unknown characters are dropped like in the reference
        if (self.token_of.count() == 0) {
            var id: llama.impl.llama_c.llama_token = 0;
            while (id < llama.api.vocab.llama_vocab_n_tokens(vocab)) : (id += 1) {
                if (llama.api.vocab.llama_vocab_get_attr(vocab, id) & llama.impl.llama_c.LLAMA_TOKEN_ATTR_NORMAL != 0) {
                    const text = std.mem.span(@as([*:0]const u8, @ptrCast(llama.api.vocab.llama_vocab_get_text(vocab, id))));
                    self.token_of.put(std.heap.c_allocator, text, id) catch oom();
                }
            }
        }
        var phonemes: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
        defer phonemes.deinit(std.heap.c_allocator);
        const prompt = inp.prompt.?[0..inp.prompt_len];
        var i: usize = 0;
        while (i < prompt.len) {
            const c = prompt[i];
            const n: usize = if (c < 0x80) 1 else if (c < 0xE0) 2 else if (c < 0xF0) 3 else 4;
            if (self.token_of.get(prompt[i..@min(i + n, prompt.len)])) |tok| phonemes.append(std.heap.c_allocator, tok) catch oom();
            i += n;
        }
        if (phonemes.items.len == 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: the prompt has no phoneme the model knows\n", .{});
            return 1;
        }

        // a voice is a table of style rows, the row is picked by the number of phonemes
        const voice: ?[*:0]const u8 = if (inp.speaker_ref) |r| mod.mtmd.mtmd_bitmap_get_id(r) else mod.mtmd.mtmd_gen_audio_voice_name(self.base.mctx, 0);
        if (voice == null) {
            mod.helper.logErr("mtmd_helper_gen_audio: the model has no voice\n", .{});
            return 1;
        }
        var name: std.ArrayList(u8) = .empty;
        defer name.deinit(std.heap.c_allocator);
        name.print(std.heap.c_allocator, "voice.{s}\x00", .{voice.?}) catch oom();
        var table: std.ArrayList(f32) = .empty;
        defer table.deinit(std.heap.c_allocator);
        const read_ok = readVoiceTable(self.base.mctx, @ptrCast(name.items.ptr), &table);
        if (table.items.len < n_voice_row or table.items.len % n_voice_row != 0 or !read_ok) {
            mod.helper.logErr("mtmd_helper_gen_audio: unknown voice \"%s\"\n", .{voice.?});
            return 1;
        }

        // the backbone takes a whole segment in one batch, padded on both ends
        const n_max: usize = @min(@min(@as(usize, llama.api.context.llama_n_ctx_seq(lctx)), @as(usize, llama.api.context.llama_n_ubatch(lctx))), @as(usize, @bitCast(@as(isize, llama.api.model.llama_model_n_ctx_train(self.base.model)))));
        if (n_max < 3) {
            mod.helper.logErr("mtmd_helper_gen_audio: the context is too small\n", .{});
            return 1;
        }
        const pad = llama.api.vocab.llama_vocab_bos(vocab);
        var pos: usize = 0;
        while (pos < phonemes.items.len) {
            const len = self.splitLen(phonemes.items, pos, n_max - 2);
            var seg: PhonemeSegment = .{};
            seg.tokens.append(std.heap.c_allocator, pad) catch oom();
            seg.tokens.appendSlice(std.heap.c_allocator, phonemes.items[pos .. pos + len]) catch oom();
            seg.tokens.append(std.heap.c_allocator, pad) catch oom();
            const row = @min(len - 1, table.items.len / n_voice_row - 1);
            seg.feats.appendSlice(std.heap.c_allocator, table.items[row * n_voice_row .. (row + 1) * n_voice_row]) catch oom();
            self.segments.append(std.heap.c_allocator, seg) catch oom();
            pos += len;
            // a segment does not start with a space
            while (pos < phonemes.items.len and tokenIsAny(vocab, phonemes.items[pos], " ")) pos += 1;
        }

        if (!self.base.initGenState(inp.seed)) return 1;
        return 0;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:1228 @1579b0254): the encoder is
    /// not causal, it takes one whole segment per call.
    fn stepPrompt(self: *Kokoro, n_batch: i32) i32 {
        _ = n_batch;
        if (self.segments.items.len == 0) return -1;
        if (self.n_encoded == self.segments.items.len) return 0;
        const lctx = self.base.lctx;
        const seg = &self.segments.items[self.n_encoded];
        const n: i32 = @intCast(seg.tokens.items.len);
        const batch = llama.api.batch.llama_batch_ext_init(lctx);
        defer llama.api.batch.llama_batch_ext_free(batch);
        if (!batchSetTokens(batch, seg.tokens.items.ptr, n, 0, self.seq_id)) return -1;
        var i: i32 = 0;
        while (i < n) : (i += 1) _ = llama.api.batch.llama_batch_ext_set_output_embd(batch, i, true);
        if (llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: kokoro backbone failed\n", .{});
            return -1;
        }
        i = 0;
        while (i < n) : (i += 1) {
            const h = llama.api.context.llama_get_embeddings_ith(lctx, i) orelse return -1;
            seg.feats.appendSlice(std.heap.c_allocator, h[0..self.base.nE()]) catch oom();
        }
        self.n_encoded += 1;
        return @intCast(self.segments.items.len - self.n_encoded);
    }

    /// `step_gen` (mtmd-helper-gen.cpp:1260 @1579b0254): nothing is generated
    /// step by step.
    fn stepGen(self: *Kokoro, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        h_state_out.* = null;
        out_stop.* = true;
        return if (self.segments.items.len != 0 and self.n_encoded == self.segments.items.len) 0 else 1;
    }

    /// `get_output` (mtmd-helper-gen.cpp:1266 @1579b0254).
    fn getOutput(self: *Kokoro, sample_rate: *i32, data: *?[*]const u8, data_len: *usize, n_samples: ?*i64) i32 {
        return wholeUtteranceOutput(self, sample_rate, data, data_len, n_samples);
    }

    /// `flush` (mtmd-helper-gen.cpp:1294 @1579b0254).
    fn flush(self: *Kokoro) i32 {
        return if (self.decodeAudio()) 0 else 1;
    }

    /// `split_len` (mtmd-helper-gen.cpp:1310 @1579b0254): the length of the
    /// segment that starts at `pos`; a long text is cut at the last sentence
    /// end that fits, else at a weaker break.
    fn splitLen(self: *const Kokoro, phonemes: []const llama.impl.llama_c.llama_token, pos: usize, n_max: usize) usize {
        if (phonemes.len - pos <= n_max) return phonemes.len - pos;
        for ([_][]const u8{ "!.?\xe2\x80\xa6", ":;", ",\xe2\x80\x94", " " }) |breaks| {
            var len = n_max;
            while (len > 1) : (len -= 1) {
                if (tokenIsAny(self.base.vocab, phonemes[pos + len - 1], breaks)) return len;
            }
        }
        return n_max;
    }

    /// `decode_audio` (mtmd-helper-gen.cpp:1324 @1579b0254).
    fn decodeAudio(self: *Kokoro) bool {
        if (self.decoded) return true;
        if (self.segments.items.len == 0 or self.n_encoded != self.segments.items.len) return false;
        if (!decodeSegments(self)) return false;
        self.decoded = true;
        return true;
    }
};

/// Ports `tiny_voca_gen_audio_pipeline` (mtmd-helper-gen.cpp:1369
/// @1579b0254): the prompt is a phoneme string, symbols separated by spaces,
/// a stress mark (ˈ or ˌ) before a stressed vowel; each sentence is one
/// utterance, like the reference pipeline. A prompt without `<eos>`
/// (phonemes given by the user) is cut after each sentence mark, and a
/// missing final mark is added.
const TinyVoca = struct {
    base: Base,

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    token_of: std.StringHashMapUnmanaged(llama.impl.llama_c.llama_token) = .empty, // keys borrowed from the vocab
    tok_bos: llama.impl.llama_c.llama_token = token_null,
    tok_eos: llama.impl.llama_c.llama_token = token_null,
    tok_sp: llama.impl.llama_c.llama_token = token_null,
    tok_unk: llama.impl.llama_c.llama_token = token_null,
    tok_dot: llama.impl.llama_c.llama_token = token_null,
    explicit_ends: bool = false, // the prompt marks the end of each sentence with <eos>
    tok_emb: std.ArrayList(f32) = .empty, // [n_vocab, n_embd]
    str_emb: std.ArrayList(f32) = .empty, // [3, n_embd]
    segments: std.ArrayList(PhonemeSegment) = .empty,
    n_encoded: usize = 0,
    speed: f32 = 1.0,
    audio: std.ArrayList(f32) = .empty,
    wav: std.ArrayList(u8) = .empty,
    out_type: OutType = .wav,
    stream: bool = false,
    decoded: bool = false,
    sent: bool = false,

    const Phone = struct { tok: llama.impl.llama_c.llama_token, stress: i32 };

    fn deinit(self: *TinyVoca) void {
        self.base.deinit();
        self.token_of.deinit(std.heap.c_allocator);
        self.tok_emb.deinit(std.heap.c_allocator);
        self.str_emb.deinit(std.heap.c_allocator);
        freeSegments(&self.segments);
        self.segments.deinit(std.heap.c_allocator);
        self.audio.deinit(std.heap.c_allocator);
        self.wav.deinit(std.heap.c_allocator);
    }

    /// `supports_speed` (mtmd-helper-gen.cpp:1374 @1579b0254): the predicted
    /// durations are divided by the speed.
    pub fn supportsSpeed(_: *const TinyVoca) bool {
        return true;
    }

    /// `reset` (mtmd-helper-gen.cpp:1376 @1579b0254).
    fn reset(self: *TinyVoca) void {
        freeSegments(&self.segments);
        self.audio.clearRetainingCapacity();
        self.wav.clearRetainingCapacity();
        self.n_encoded = 0;
        self.decoded = false;
        self.sent = false;
    }

    /// `set_input` (mtmd-helper-gen.cpp:1385 @1579b0254).
    fn setInput(self: *TinyVoca, inp: *const Inp) i32 {
        self.reset();
        const lctx = self.base.lctx;
        if (inp.prompt == null or inp.prompt_len == 0 or inp.seq_id < 0 or @as(u32, @intCast(inp.seq_id)) >= llama.api.context.llama_n_seq_max(lctx)) {
            mod.helper.logErr("mtmd_helper_gen_audio: tiny-voca requires a prompt\n", .{});
            return 1;
        }
        if (inp.speaker_ref != null and !mod.mtmd.mtmd_bitmap_is_voice(inp.speaker_ref.?)) {
            mod.helper.logErr("mtmd_helper_gen_audio: tiny-voca has no voice cloning, use one of its voices\n", .{});
            return 1;
        }
        self.seq_id = inp.seq_id;
        self.out_type = inp.out_type;
        self.stream = inp.stream;
        self.speed = inp.speed;

        if (!self.loadTables()) return 1;

        const voice: ?[*:0]const u8 = if (inp.speaker_ref) |r| mod.mtmd.mtmd_bitmap_get_id(r) else mod.mtmd.mtmd_gen_audio_voice_name(self.base.mctx, 0);
        var voice_row: std.ArrayList(f32) = .empty;
        defer voice_row.deinit(std.heap.c_allocator);
        voice_row.appendNTimes(std.heap.c_allocator, 0.0, 2 * self.base.nE()) catch oom();
        var name: std.ArrayList(u8) = .empty;
        defer name.deinit(std.heap.c_allocator);
        name.print(std.heap.c_allocator, "voice.{s}\x00", .{if (voice) |v| std.mem.span(v) else ""}) catch oom();
        if (voice == null or mod.mtmd.mtmd_gen_audio_read_tensor(self.base.mctx, @ptrCast(name.items.ptr), voice_row.items.ptr, voice_row.items.len) != voice_row.items.len) {
            mod.helper.logErr("mtmd_helper_gen_audio: unknown voice \"%s\"\n", .{if (voice) |v| v else ""});
            return 1;
        }

        // symbols -> (token, stress); the begin and end tokens are added per sentence
        var phones: std.ArrayList(Phone) = .empty;
        defer phones.deinit(std.heap.c_allocator);
        self.explicit_ends = false;
        const prompt = inp.prompt.?[0..inp.prompt_len];
        var n_unknown: usize = 0;
        var i: usize = 0;
        while (i < prompt.len) {
            while (i < prompt.len and std.ascii.isWhitespace(prompt[i])) i += 1;
            var j = i;
            while (j < prompt.len and !std.ascii.isWhitespace(prompt[j])) j += 1;
            if (j == i) break;
            var sym = prompt[i..j];
            i = j;
            var stress: i32 = 0;
            if (std.mem.startsWith(u8, sym, "\xcb\x88")) { // ˈ primary
                stress = 1;
            } else if (std.mem.startsWith(u8, sym, "\xcb\x8c")) { // ˌ secondary
                stress = 2;
            }
            if (stress > 0) sym = sym[2..];
            if (std.mem.eql(u8, sym, "<eos>")) {
                // the end of a sentence, as the text was split by the template
                self.explicit_ends = true;
                phones.append(std.heap.c_allocator, .{ .tok = self.tok_eos, .stress = 0 }) catch oom();
                continue;
            }
            if (std.mem.eql(u8, sym, "<bos>") or std.mem.eql(u8, sym, "<pad>")) continue;
            if (self.token_of.get(sym)) |tok| {
                phones.append(std.heap.c_allocator, .{ .tok = tok, .stress = stress }) catch oom();
            } else {
                n_unknown += 1;
                phones.append(std.heap.c_allocator, .{ .tok = self.tok_unk, .stress = 0 }) catch oom();
            }
        }
        if (n_unknown > 0) {
            mod.helper.logWrn("mtmd_helper_gen_audio: %zu symbols of the prompt are not phonemes of the model, they are read as <unk>\n", .{n_unknown});
        }

        // cut after each sentence end, then cut long sentences at weaker breaks
        const n_max: usize = @min(@min(@as(usize, llama.api.context.llama_n_ctx_seq(lctx)), @as(usize, llama.api.context.llama_n_ubatch(lctx))), @as(usize, @bitCast(@as(isize, llama.api.model.llama_model_n_ctx_train(self.base.model)))));
        if (n_max < 8) {
            mod.helper.logErr("mtmd_helper_gen_audio: the context is too small\n", .{});
            return 1;
        }
        var pos: usize = 0;
        while (pos < phones.items.len) {
            while (pos < phones.items.len and (phones.items[pos].tok == self.tok_sp or phones.items[pos].tok == self.tok_eos)) pos += 1;
            if (pos == phones.items.len) break;
            const len = self.splitLen(phones.items, pos, n_max - 3);
            self.addSegment(phones.items, pos, len, voice_row.items);
            pos += len;
        }
        if (self.segments.items.len == 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: the prompt has no phoneme\n", .{});
            return 1;
        }

        if (!self.base.initGenState(inp.seed)) return 1;
        return 0;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:1489 @1579b0254): the encoder is
    /// not causal, it takes one whole sentence per call.
    fn stepPrompt(self: *TinyVoca, n_batch: i32) i32 {
        _ = n_batch;
        if (self.segments.items.len == 0) return -1;
        if (self.n_encoded == self.segments.items.len) return 0;
        const lctx = self.base.lctx;
        const seg = &self.segments.items[self.n_encoded];
        const n: i32 = @intCast(seg.tokens.items.len);
        const batch = mod.helper.EmbdBatch.create(seg.embd.items.ptr, n, 1, self.base.n_embd);
        defer batch.destroy();
        batch.setPositionNormal(0, self.seq_id);
        @memset(batch.logits.items, 1);
        if (llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n)) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: tiny-voca encoder failed\n", .{});
            return -1;
        }
        var i: i32 = 0;
        while (i < n) : (i += 1) {
            const h = llama.api.context.llama_get_embeddings_ith(lctx, i) orelse return -1;
            seg.feats.appendSlice(std.heap.c_allocator, h[0..self.base.nE()]) catch oom();
        }
        seg.embd.clearRetainingCapacity();
        self.n_encoded += 1;
        return @intCast(self.segments.items.len - self.n_encoded);
    }

    /// `step_gen` (mtmd-helper-gen.cpp:1518 @1579b0254): nothing is generated
    /// step by step.
    fn stepGen(self: *TinyVoca, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        h_state_out.* = null;
        out_stop.* = true;
        return if (self.segments.items.len != 0 and self.n_encoded == self.segments.items.len) 0 else 1;
    }

    /// `get_output` (mtmd-helper-gen.cpp:1524 @1579b0254).
    fn getOutput(self: *TinyVoca, sample_rate: *i32, data: *?[*]const u8, data_len: *usize, n_samples: ?*i64) i32 {
        return wholeUtteranceOutput(self, sample_rate, data, data_len, n_samples);
    }

    /// `flush` (mtmd-helper-gen.cpp:1552 @1579b0254).
    fn flush(self: *TinyVoca) i32 {
        return if (self.decodeAudio()) 0 else 1;
    }

    /// `load_tables` (mtmd-helper-gen.cpp:1563 @1579b0254): the vocabulary's
    /// token map, the special tokens, and the input tables of the mmproj.
    fn loadTables(self: *TinyVoca) bool {
        if (self.token_of.count() != 0) return true;
        const vocab = self.base.vocab;
        const n_vocab = llama.api.vocab.llama_vocab_n_tokens(vocab);
        var id: llama.impl.llama_c.llama_token = 0;
        while (id < n_vocab) : (id += 1) {
            const text = std.mem.span(@as([*:0]const u8, @ptrCast(llama.api.vocab.llama_vocab_get_text(vocab, id))));
            self.token_of.put(std.heap.c_allocator, text, id) catch oom();
        }
        self.tok_bos = self.token_of.get("<bos>") orelse token_null;
        self.tok_eos = self.token_of.get("<eos>") orelse token_null;
        self.tok_sp = self.token_of.get("<sp>") orelse token_null;
        self.tok_unk = self.token_of.get("<unk>") orelse token_null;
        self.tok_dot = self.token_of.get(".") orelse token_null;
        const ne = self.base.nE();
        self.tok_emb.resize(std.heap.c_allocator, @as(usize, @intCast(n_vocab)) * ne) catch oom();
        @memset(self.tok_emb.items, 0.0);
        self.str_emb.resize(std.heap.c_allocator, 3 * ne) catch oom();
        @memset(self.str_emb.items, 0.0);
        if (self.tok_bos == token_null or self.tok_eos == token_null or self.tok_sp == token_null or self.tok_unk == token_null or self.tok_dot == token_null or
            mod.mtmd.mtmd_gen_audio_read_tensor(self.base.mctx, "a.gen.tok_embd.weight", self.tok_emb.items.ptr, self.tok_emb.items.len) != self.tok_emb.items.len or
            mod.mtmd.mtmd_gen_audio_read_tensor(self.base.mctx, "a.gen.stress_embd.weight", self.str_emb.items.ptr, self.str_emb.items.len) != self.str_emb.items.len)
        {
            mod.helper.logErr("mtmd_helper_gen_audio: the backbone and the mmproj are not a tiny-voca pair\n", .{});
            self.token_of.clearRetainingCapacity();
            return false;
        }
        return true;
    }

    /// `split_len` (mtmd-helper-gen.cpp:1598 @1579b0254): the phones of the
    /// sentence that starts at `pos`, cut after a weaker break if it is
    /// longer than `n_max`.
    fn splitLen(self: *const TinyVoca, phones: []const Phone, pos: usize, n_max: usize) usize {
        const vocab = self.base.vocab;
        var n_left = phones.len - pos;
        if (self.explicit_ends) {
            // up to the next <eos>
            for (0..n_left) |len| {
                if (phones[pos + len].tok == self.tok_eos) {
                    n_left = len;
                    break;
                }
            }
        } else {
            var len: usize = 1;
            while (len <= @min(n_left, n_max)) : (len += 1) {
                if (tokenIsAny(vocab, phones[pos + len - 1].tok, "!.?\xe2\x80\xa6")) return len;
            }
        }
        if (n_left <= n_max) return n_left;
        for ([_][]const u8{ ":;", ",\xe2\x80\x94" }) |breaks| {
            var len = n_max;
            while (len > 1) : (len -= 1) {
                if (tokenIsAny(vocab, phones[pos + len - 1].tok, breaks)) return len;
            }
        }
        var len = n_max;
        while (len > 1) : (len -= 1) {
            if (phones[pos + len - 1].tok == self.tok_sp) return len;
        }
        return n_max;
    }

    /// `add_segment` (mtmd-helper-gen.cpp:1635 @1579b0254): `<bos> phones
    /// <eos>`; without a final mark the last word breaks off, so a full stop
    /// is added (not when the template has split the text: it adds the stop
    /// where the reference does).
    fn addSegment(self: *TinyVoca, phones: []const Phone, pos: usize, len: usize, voice_row: []const f32) void {
        const vocab = self.base.vocab;
        var seg: PhonemeSegment = .{};
        var stress: std.ArrayList(i32) = .empty;
        defer stress.deinit(std.heap.c_allocator);
        seg.tokens.append(std.heap.c_allocator, self.tok_bos) catch oom();
        stress.append(std.heap.c_allocator, 0) catch oom();
        var end = pos + len;
        while (end > pos and phones[end - 1].tok == self.tok_sp) end -= 1;
        for (phones[pos..end]) |ph| {
            seg.tokens.append(std.heap.c_allocator, ph.tok) catch oom();
            stress.append(std.heap.c_allocator, ph.stress) catch oom();
        }
        const back = seg.tokens.items[seg.tokens.items.len - 1];
        const last = llama.api.vocab.llama_vocab_get_text(vocab, back);
        if (!self.explicit_ends and (!tokenIsAny(vocab, back, "!.?\xe2\x80\xa6,;:") or last[0] == 0)) {
            seg.tokens.append(std.heap.c_allocator, self.tok_dot) catch oom();
            stress.append(std.heap.c_allocator, 0) catch oom();
        }
        seg.tokens.append(std.heap.c_allocator, self.tok_eos) catch oom();
        stress.append(std.heap.c_allocator, 0) catch oom();

        const ne = self.base.nE();
        seg.embd.resize(std.heap.c_allocator, seg.tokens.items.len * ne) catch oom();
        for (seg.tokens.items, 0..) |tok, i| {
            const t = self.tok_emb.items[@as(usize, @intCast(tok)) * ne ..];
            const s = self.str_emb.items[@as(usize, @intCast(stress.items[i])) * ne ..];
            for (0..ne) |c| seg.embd.items[i * ne + c] = t[c] + s[c] + voice_row[c];
        }
        seg.feats.appendSlice(std.heap.c_allocator, voice_row) catch oom();
        self.segments.append(std.heap.c_allocator, seg) catch oom();
    }

    /// `decode_audio` (mtmd-helper-gen.cpp:1668 @1579b0254).
    fn decodeAudio(self: *TinyVoca) bool {
        if (self.decoded) return true;
        if (self.segments.items.len == 0 or self.n_encoded != self.segments.items.len) return false;
        if (!decodeSegments(self)) return false;
        // the model can peak above 1.0, the reference scales the whole text down to a peak of 0.99
        var peak: f32 = 0.0;
        for (self.audio.items) |v| peak = if (peak < @abs(v)) @abs(v) else peak;
        if (peak > 0.99) {
            for (self.audio.items) |*v| v.* *= 0.99 / peak;
        }
        self.decoded = true;
        return true;
    }
};

/// Ports `voxcpm2_gen_audio_pipeline` (mtmd-helper-gen.cpp:5031
/// @1579b0254): the backbone emits no token, mtmd turns each hidden state
/// into a patch of AudioVAE latents; every backbone row also goes through
/// the residual LM inside mtmd, see `mtmd_gen_code_voxcpm2`.
const Voxcpm2 = struct {
    /// `min_len` (mtmd-helper-gen.cpp:5420 @1579b0254): min_len of the reference.
    const min_len = 2;
    /// `n_frame` (mtmd-helper-gen.cpp:5421 @1579b0254): latents of one frame, n_latent * n_patch.
    const n_frame: usize = 64 * 4;
    /// `stream_frames` (mtmd-helper-gen.cpp:5422 @1579b0254): frames per decoder call when streaming (0.32 s).
    const stream_frames: usize = 2;
    /// `n_ctx_res` (mtmd-helper-gen.cpp:5423 @1579b0254): rows of the residual LM.
    const n_ctx_res = 8192;

    /// Ports `prompt_row` (mtmd-helper-gen.cpp:5285 @1579b0254).
    const PromptRow = struct {
        tok: llama.impl.llama_c.llama_token, // text row
        voice: c_int, // row of the voice reference, -1 for a text row
    };

    base: Base,

    tok_audio_start: llama.impl.llama_c.llama_token = token_null,
    tok_ref_start: llama.impl.llama_c.llama_token = token_null,
    tok_ref_end: llama.impl.llama_c.llama_token = token_null,
    split_cjk: std.AutoHashMapUnmanaged(llama.impl.llama_c.llama_token, []llama.impl.llama_c.llama_token) = .empty,
    cache_ready: bool = false,

    temp: f32 = -1.0,
    cfg_scale: f32 = 0.0,
    flow_steps: i32 = 0,

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    pos: llama.impl.llama_c.llama_pos = 0,
    rows: std.ArrayList(PromptRow) = .empty,
    voice: std.ArrayList(f32) = .empty, // backbone rows of the voice reference
    prompt_pos: c_int = 0,
    n_frames: c_int = 0,
    max_len: c_int = 0,

    h_state_buf: std.ArrayList(f32) = .empty, // hidden state of the last backbone row
    embd_in: std.ArrayList(f32) = .empty, // input row of the last backbone row, empty for the text row
    latents: std.ArrayList(f32) = .empty, // frame-major
    n_decoded: usize = 0, // frames already through the decoder

    audio_pcm: std.ArrayList(f32) = .empty,
    out_type: OutType = .wav,
    out_buf: std.ArrayList(u8) = .empty,
    so: StreamOut = .{},

    fn deinit(self: *Voxcpm2) void {
        self.base.deinit();
        var it = self.split_cjk.valueIterator();
        while (it.next()) |v| std.heap.c_allocator.free(v.*);
        self.split_cjk.deinit(std.heap.c_allocator);
        self.rows.deinit(std.heap.c_allocator);
        self.voice.deinit(std.heap.c_allocator);
        self.h_state_buf.deinit(std.heap.c_allocator);
        self.embd_in.deinit(std.heap.c_allocator);
        self.latents.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.out_buf.deinit(std.heap.c_allocator);
    }

    /// `max_frames` (mtmd-helper-gen.cpp:5036 @1579b0254): step_gen() stops
    /// at the limit of the reference, which depends on the text.
    pub fn maxFrames(self: *const Voxcpm2) i32 {
        _ = self;
        return 0;
    }

    /// `supports_cfg` (mtmd-helper-gen.cpp:5037 @1579b0254).
    pub fn supportsCfg(self: *const Voxcpm2) bool {
        _ = self;
        return true;
    }

    /// `supports_flow_steps` (mtmd-helper-gen.cpp:5038 @1579b0254).
    pub fn supportsFlowSteps(self: *const Voxcpm2) bool {
        _ = self;
        return true;
    }

    /// `reset` (mtmd-helper-gen.cpp:5040 @1579b0254).
    fn reset(self: *Voxcpm2) void {
        self.seq_id = 0;
        self.pos = 0;
        self.rows.clearRetainingCapacity();
        self.voice.clearRetainingCapacity();
        self.prompt_pos = 0;
        self.n_frames = 0;
        self.max_len = 0;
        self.h_state_buf.clearRetainingCapacity();
        self.embd_in.clearRetainingCapacity();
        self.latents.clearRetainingCapacity();
        self.n_decoded = 0;
        self.base.dropGenState();
        self.audio_pcm.clearRetainingCapacity();
        self.out_buf.clearRetainingCapacity();
        self.so.pcm_sent = 0;
        self.so.wav_header_sent = false;
    }

    /// `set_input` (mtmd-helper-gen.cpp:5059 @1579b0254).
    fn setInput(self: *Voxcpm2, inp: *const Inp) i32 {
        self.reset();
        self.seq_id = inp.seq_id;
        self.out_type = inp.out_type;
        self.so.stream = inp.stream;
        self.temp = inp.temp;
        self.cfg_scale = inp.cfg_scale;
        self.flow_steps = inp.flow_steps;
        if (self.flow_steps != 0 and (self.flow_steps < 2 or self.flow_steps > 32)) {
            mod.helper.logErr("mtmd_helper_gen_audio: voxcpm2 needs flow_steps in [2, 32] (0 = model default)\n", .{});
            return 2;
        }
        if (inp.speaker_ref_text != null) {
            mod.helper.logWrn("mtmd_helper_gen_audio: voxcpm2 clones the voice without its transcript, the speaker text is ignored\n", .{});
        }
        if (!self.ensureCache()) {
            return 1;
        }

        // re.sub(r"\s+", " ", text) as in VoxCPM._generate() of core.py, a leading or trailing space is kept
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(std.heap.c_allocator);
        var space = false;
        const prompt: []const u8 = if (inp.prompt_len == 0) "" else inp.prompt.?[0..inp.prompt_len];
        for (prompt) |ch| {
            const is_space = std.ascii.isWhitespace(ch);
            if (!is_space or !space) {
                text.append(std.heap.c_allocator, if (is_space) ' ' else ch) catch oom();
            }
            space = is_space;
        }
        var ids = self.tokenize(text.items);
        defer ids.deinit(std.heap.c_allocator);
        if (ids.items.len == 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: empty prompt\n", .{});
            return 1;
        }
        // retry_badcase_ratio_threshold * text length + 10, capped by max_len of the reference
        self.max_len = @min(@as(c_int, @intCast(ids.items.len)) * 6 + 10, 4096);

        // [<|audio_prompt_start|>, voice rows, <|audio_prompt_end|>,] text, <|audio_start|>
        if (inp.speaker_ref) |ref| {
            if (!self.base.encodeSpeaker(ref, &self.voice)) {
                return 1;
            }
            self.rows.append(std.heap.c_allocator, .{ .tok = self.tok_ref_start, .voice = -1 }) catch oom();
            var i: c_int = 0;
            while (i < @as(c_int, @intCast(self.voice.items.len / self.base.nE()))) : (i += 1) {
                self.rows.append(std.heap.c_allocator, .{ .tok = token_null, .voice = i }) catch oom();
            }
            self.rows.append(std.heap.c_allocator, .{ .tok = self.tok_ref_end, .voice = -1 }) catch oom();
        }
        for (ids.items) |t| self.rows.append(std.heap.c_allocator, .{ .tok = t, .voice = -1 }) catch oom();
        self.rows.append(std.heap.c_allocator, .{ .tok = self.tok_audio_start, .voice = -1 }) catch oom();

        // the residual LM reads the prompt rows, then one row per frame after the first
        self.max_len = @min(self.max_len, n_ctx_res + 1 - @as(c_int, @intCast(self.rows.items.len)));
        if (self.max_len <= 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: the prompt is too long for the residual LM (%d rows)\n", .{@as(c_int, n_ctx_res)});
            return 1;
        }
        if (self.rows.items.len + @as(usize, @intCast(self.max_len)) >= llama.api.context.llama_n_ctx_seq(self.base.lctx)) {
            mod.helper.logWrn("mtmd_helper_gen_audio: the context may be too small for the prompt and %d frames\n", .{self.max_len});
        }
        if (!llama.api.context.llama_memory_seq_rm(llama.api.context.llama_get_memory(self.base.lctx), self.seq_id, 0, -1)) {
            mod.helper.logErr("mtmd_helper_gen_audio: cannot reset the sequence\n", .{});
            return 1;
        }
        return if (self.base.initGenState(inp.seed)) 0 else 1;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:5129 @1579b0254): the residual LM
    /// reads every prompt row but the last, which makes the first frame.
    fn stepPrompt(self: *Voxcpm2, n_batch: i32) i32 {
        mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper-gen.cpp", 5130, "n_batch > 0");
        const lctx = self.base.lctx;
        const ne = self.base.nE();
        const n_prompt: c_int = @intCast(self.rows.items.len);
        if (self.prompt_pos >= n_prompt) {
            return 0;
        }
        const rows = self.rows.items;
        const pp: usize = @intCast(self.prompt_pos);
        // a batch is either text tokens or voice rows; small batches, every row outputs its hidden state
        const is_voice = rows[pp].voice >= 0;
        var n: c_int = 0;
        while (n < @min(n_batch, 64) and self.prompt_pos + n < n_prompt and (rows[pp + @as(usize, @intCast(n))].voice >= 0) == is_voice) {
            n += 1;
        }
        const nu: usize = @intCast(n);

        if (is_voice) {
            const batch = mod.helper.EmbdBatch.create(self.voice.items.ptr + @as(usize, @intCast(rows[pp].voice)) * ne, n, 1, self.base.n_embd);
            defer batch.destroy();
            batch.setPositionNormal(self.pos, self.seq_id);
            @memset(batch.logits.items, 1);
            if (llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, n)) != 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: prompt decode failed\n", .{});
                return -1;
            }
        } else {
            const toks = std.heap.c_allocator.alloc(llama.impl.llama_c.llama_token, nu) catch oom();
            defer std.heap.c_allocator.free(toks);
            for (toks, 0..) |*t, i| t.* = rows[pp + i].tok;
            const batch = llama.api.batch.llama_batch_ext_init(lctx);
            defer llama.api.batch.llama_batch_ext_free(batch);
            if (!batchSetTokens(batch, toks.ptr, n, self.pos, self.seq_id)) {
                return -1;
            }
            var i: i32 = 0;
            while (i < n) : (i += 1) _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, i, true);
            if (llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: prompt decode failed\n", .{});
                return -1;
            }
        }

        // the rows go to the residual LM together, the first frame comes from the last prompt row
        const last = self.prompt_pos + n == n_prompt;
        const n_res: c_int = if (last) n - 1 else n;
        const h_rows = std.heap.c_allocator.alloc(f32, @as(usize, @intCast(n_res)) * ne) catch oom();
        defer std.heap.c_allocator.free(h_rows);
        var i: c_int = 0;
        while (i < n_res) : (i += 1) {
            const h = llama.api.context.llama_get_embeddings_ith(lctx, i).?;
            @memcpy(h_rows[@as(usize, @intCast(i)) * ne ..][0..ne], h[0..ne]);
        }
        if (last) {
            const h = llama.api.context.llama_get_embeddings_ith(lctx, n - 1).?;
            self.h_state_buf.clearRetainingCapacity();
            self.h_state_buf.appendSlice(std.heap.c_allocator, h[0..ne]) catch oom();
        }
        const x: ?[*]const f32 = if (is_voice) self.voice.items.ptr + @as(usize, @intCast(rows[pp].voice)) * ne else null;
        if (n_res > 0 and !self.runRow(h_rows.ptr, x, -1, null, n_res)) {
            return -1;
        }
        self.pos += n;
        self.prompt_pos += n;
        return n_prompt - self.prompt_pos;
    }

    /// `step_gen` (mtmd-helper-gen.cpp:5190 @1579b0254): the hidden state of
    /// the caller is not read, the server may decode other sequences in
    /// between.
    fn stepGen(self: *Voxcpm2, sampled: llama.impl.llama_c.llama_token, h_state_in: ?[*]const f32, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        _ = sampled;
        _ = h_state_in;
        const lctx = self.base.lctx;
        const ne = self.base.nE();
        h_state_out.* = null;
        out_stop.* = false;
        if (self.n_frames >= self.max_len or @as(u32, @bitCast(self.pos)) >= llama.api.context.llama_n_ctx_seq(lctx)) {
            out_stop.* = true;
            return 0;
        }

        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (!self.runRow(self.h_state_buf.items.ptr, if (self.embd_in.items.len == 0) null else self.embd_in.items.ptr, 0, &out, 1)) {
            return 1;
        }
        if (out.n_feats != 0) self.latents.appendSlice(std.heap.c_allocator, out.feats.?[0..out.n_feats]) catch oom();
        self.n_frames += 1;
        h_state_out.* = self.h_state_buf.items.ptr;

        // the frame of the stopping step is kept, see the loop of VoxCPM2Model._inference()
        if ((out.is_eos and self.n_frames > min_len + 1) or self.n_frames >= self.max_len) {
            out_stop.* = true;
            return 0;
        }

        self.embd_in.clearRetainingCapacity();
        self.embd_in.appendSlice(std.heap.c_allocator, out.embd.?[0..ne]) catch oom();
        const batch = mod.helper.EmbdBatch.create(self.embd_in.items.ptr, 1, 1, self.base.n_embd);
        defer batch.destroy();
        batch.setPositionNormal(self.pos, self.seq_id);
        batch.logits.items[0] = 1;
        if (llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.render(lctx, 0, 1)) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return 1;
        }
        self.pos += 1;
        h_state_out.* = self.base.takeHState(&self.h_state_buf);

        if (self.so.stream and self.latents.items.len / n_frame - self.n_decoded >= stream_frames) {
            return if (self.decodeWav()) 0 else 1;
        }
        return 0;
    }

    /// `get_output` (mtmd-helper-gen.cpp:5232 @1579b0254).
    fn getOutput(self: *Voxcpm2, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        if (!self.so.stream and self.flush() != 0) {
            return 1;
        }
        return self.base.getOutput(&self.audio_pcm, self.out_type, &self.out_buf, &self.so, out_data, out_data_len, out_n_samples);
    }

    /// `flush` (mtmd-helper-gen.cpp:5280 @1579b0254).
    fn flush(self: *Voxcpm2) i32 {
        return if (self.decodeWav()) 0 else 1;
    }

    /// `ensure_cache` (mtmd-helper-gen.cpp:5290 @1579b0254): the audio
    /// tokens, and the multi-character CJK tokens split into single
    /// characters, see mask_multichar_chinese_tokens().
    fn ensureCache(self: *Voxcpm2) bool {
        if (self.cache_ready) {
            return true;
        }
        const vocab = self.base.vocab;
        self.tok_audio_start = findSpecialToken(vocab, "<|audio_start|>");
        self.tok_ref_start = findSpecialToken(vocab, "<|audio_prompt_start|>");
        self.tok_ref_end = findSpecialToken(vocab, "<|audio_prompt_end|>");
        if (self.tok_audio_start == token_null or self.tok_ref_start == token_null or self.tok_ref_end == token_null) {
            mod.helper.logErr("mtmd_helper_gen_audio: missing voxcpm2 audio tokens in vocab\n", .{});
            return false;
        }

        // a token is split when its text without the SPM space (U+2581) is a CJK token of the vocab, each char maps to its plain token
        const spm_space = "\xe2\x96\x81";
        const n_vocab = llama.api.vocab.llama_vocab_n_tokens(vocab);
        var pieces: std.StringHashMapUnmanaged(llama.impl.llama_c.llama_token) = .empty;
        defer pieces.deinit(std.heap.c_allocator);
        var id: llama.impl.llama_c.llama_token = 0;
        while (id < n_vocab) : (id += 1) {
            const gop = pieces.getOrPut(std.heap.c_allocator, std.mem.span(llama.api.vocab.llama_vocab_get_text(vocab, id))) catch oom();
            if (!gop.found_existing) gop.value_ptr.* = id; // emplace keeps the first
        }
        var clean: std.ArrayList(u8) = .empty;
        defer clean.deinit(std.heap.c_allocator);
        id = 0;
        while (id < n_vocab) : (id += 1) {
            clean.clearRetainingCapacity();
            clean.appendSlice(std.heap.c_allocator, std.mem.span(llama.api.vocab.llama_vocab_get_text(vocab, id))) catch oom();
            while (std.mem.indexOf(u8, clean.items, spm_space)) |i| {
                clean.replaceRangeAssumeCapacity(i, spm_space.len, "");
            }
            if (clean.items.len < 6 or !isCjk(clean.items) or !pieces.contains(clean.items)) {
                continue;
            }
            var ids: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
            var i: usize = 0;
            while (i < clean.items.len) : (i += 3) {
                const t = pieces.get(clean.items[i..@min(i + 3, clean.items.len)]) orelse break;
                ids.append(std.heap.c_allocator, t) catch oom();
            }
            if (ids.items.len * 3 == clean.items.len) {
                const gop = self.split_cjk.getOrPut(std.heap.c_allocator, id) catch oom();
                if (gop.found_existing) {
                    ids.deinit(std.heap.c_allocator); // emplace keeps the first
                } else {
                    gop.value_ptr.* = ids.toOwnedSlice(std.heap.c_allocator) catch oom();
                }
            } else {
                ids.deinit(std.heap.c_allocator);
            }
        }
        self.cache_ready = true;
        return true;
    }

    /// `is_cjk` (mtmd-helper-gen.cpp:5335 @1579b0254): chars of
    /// U+4E00..U+9FFF only, each is 3 bytes in UTF-8.
    fn isCjk(s: []const u8) bool {
        if (s.len == 0 or s.len % 3 != 0) {
            return false;
        }
        var i: usize = 0;
        while (i < s.len) : (i += 3) {
            const b0 = s[i];
            const b1 = s[i + 1];
            const b2 = s[i + 2];
            if ((b0 & 0xF0) != 0xE0 or (b1 & 0xC0) != 0x80 or (b2 & 0xC0) != 0x80) {
                return false;
            }
            const cp: u32 = (@as(u32, b0 & 0x0F) << 12) | (@as(u32, b1 & 0x3F) << 6) | @as(u32, b2 & 0x3F);
            if (cp < 0x4E00 or cp > 0x9FFF) {
                return false;
            }
        }
        return true;
    }

    /// `tokenize` (mtmd-helper-gen.cpp:5355 @1579b0254): no BOS, special
    /// tokens in the text are plain text, like tokenize() of the reference.
    /// The caller owns the list.
    fn tokenize(self: *const Voxcpm2, text: []const u8) std.ArrayList(llama.impl.llama_c.llama_token) {
        var out: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
        const ids = std.heap.c_allocator.alloc(llama.impl.llama_c.llama_token, text.len + 16) catch oom();
        defer std.heap.c_allocator.free(ids);
        const n = llama.api.vocab.llama_tokenize(self.base.vocab, text.ptr, @intCast(text.len), ids.ptr, @intCast(ids.len), false, false);
        if (n < 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: tokenization failed\n", .{});
            return out;
        }
        for (ids[0..@intCast(n)]) |t| {
            if (self.split_cjk.get(t)) |parts| {
                out.appendSlice(std.heap.c_allocator, parts) catch oom();
            } else {
                out.append(std.heap.c_allocator, t) catch oom();
            }
        }
        return out;
    }

    /// `run_row` (mtmd-helper-gen.cpp:5375 @1579b0254): backbone rows
    /// through mtmd; `code0 < 0` for `n_rows` prompt rows, else one row and
    /// the next frame goes to `out`.
    fn runRow(self: *Voxcpm2, h: [*]const f32, x: ?[*]const f32, code0: i32, out: ?*mod.mtmd.GenOut, n_rows: c_int) bool {
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_code;
        inp.code0 = code0;
        inp.embd = @constCast(h);
        inp.feats = x;
        inp.n_feats = if (x != null) @as(usize, @intCast(n_rows)) * self.base.nE() else 0;
        inp.n_codes = @intCast(n_rows);
        if (self.temp >= 0.0) inp.temp = self.temp;
        if (self.flow_steps > 0) inp.n_steps = self.flow_steps;
        if (self.cfg_scale > 0.0) inp.cfg_scale = self.cfg_scale;
        var tmp = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, out orelse &tmp) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: voxcpm2 gen_code failed\n", .{});
            return false;
        }
        return true;
    }

    /// `decode_wav` (mtmd-helper-gen.cpp:5401 @1579b0254): the AudioVAE
    /// decoder is causal and keeps its state, so the latents can be decoded
    /// in pieces.
    fn decodeWav(self: *Voxcpm2) bool {
        const n_total = self.latents.items.len / n_frame;
        while (self.n_decoded < n_total) {
            const n = @min(n_total - self.n_decoded, 16);
            var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
            inp.type = .gen_wav;
            inp.feats = self.latents.items.ptr + self.n_decoded * n_frame;
            inp.n_feats = n * n_frame;
            var out = std.mem.zeroes(mod.mtmd.GenOut);
            if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: AudioVAE decode failed\n", .{});
                return false;
            }
            if (out.n_samples != 0) self.audio_pcm.appendSlice(std.heap.c_allocator, out.audio.?[0..out.n_samples]) catch oom();
            self.n_decoded += n;
        }
        return true;
    }
};

/// Ports `moshi_gen_audio_pipeline` (mtmd-helper-gen.cpp:5460 @1579b0254):
/// the Moshi family (e.g. Hibiki), full duplex. The caller drives the
/// backbone with the rows of an audio stream (`mtmd_audio_stream`); per
/// frame it decodes the stream row plus the `h_state_out` of the previous
/// step and samples the text token from it, then `stepGen` turns the text
/// token and the hidden state into the codes of the frame (depformer) and
/// decodes their audio. `h_state_out` is the backbone embedding of the
/// generated codes, to be added to the next stream row (zero before the
/// first step).
const Moshi = struct {
    /// `acoustic_delay` (mtmd-helper-gen.cpp:5465 @1579b0254): the acoustic
    /// codes lag the semantic one by this many frames, see "delays" of the
    /// checkpoint.
    const acoustic_delay = 2;
    /// `code_initial` (mtmd-helper-gen.cpp:5579 @1579b0254): the extra entry
    /// after the mimi codebook, see _get_initial_token() of the reference.
    const code_initial: i32 = 2048;

    base: Base,

    temp: f32 = 0.8,
    top_k: i32 = 250,

    n_step: i64 = 0,
    cb0_hist: std.ArrayList(i32) = .empty, // semantic codes waiting for the acoustic codes of their frame
    audio_pcm: std.ArrayList(f32) = .empty,
    pcm_sent: usize = 0,
    h_state_buf: std.ArrayList(f32) = .empty,

    fn deinit(self: *Moshi) void {
        self.base.deinit();
        self.cb0_hist.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.h_state_buf.deinit(std.heap.c_allocator);
    }

    /// `max_frames` (mtmd-helper-gen.cpp:5467 @1579b0254).
    pub fn maxFrames(self: *const Moshi) i32 {
        _ = self;
        return 0;
    }

    /// `reset` (mtmd-helper-gen.cpp:5469 @1579b0254).
    fn reset(self: *Moshi) void {
        self.n_step = 0;
        self.cb0_hist.clearRetainingCapacity();
        self.audio_pcm.clearRetainingCapacity();
        self.pcm_sent = 0;
        self.h_state_buf.clearRetainingCapacity();
        self.base.dropGenState();
    }

    /// `set_input` (mtmd-helper-gen.cpp:5478 @1579b0254).
    fn setInput(self: *Moshi, inp: *const Inp) i32 {
        self.reset();
        if (inp.prompt_len > 0 or inp.speaker_ref != null) {
            mod.helper.logErr("mtmd_helper_gen_audio: the model answers an audio stream, it takes no prompt or speaker\n", .{});
            return 2;
        }
        if (!inp.stream or inp.out_type != .pcm) {
            mod.helper.logErr("mtmd_helper_gen_audio: the model only streams PCM\n", .{});
            return 2;
        }
        const def = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        self.temp = if (inp.temp >= 0.0) inp.temp else def.temp;
        self.top_k = def.top_k;
        return if (self.base.initGenState(inp.seed)) 0 else 1;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:5494 @1579b0254).
    fn stepPrompt(self: *Moshi, n_batch: i32) i32 {
        _ = self;
        _ = n_batch;
        return 0;
    }

    /// `next_is_text` (mtmd-helper-gen.cpp:5499 @1579b0254).
    pub fn nextIsText(self: *const Moshi) bool {
        _ = self;
        return true;
    }

    /// `step_gen` (mtmd-helper-gen.cpp:5503 @1579b0254).
    fn stepGen(self: *Moshi, sampled: llama.impl.llama_c.llama_token, h_state_in: ?[*]const f32, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        const mctx = self.base.mctx;
        const ne = self.base.nE();
        out_stop.* = false;
        var inp = mod.mtmd.mtmd_gen_inp_default(mctx);
        inp.type = .gen_code;
        inp.embd = @constCast(h_state_in);
        inp.code0 = sampled;
        inp.top_k = self.top_k;
        inp.temp = self.temp;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(mctx, self.base.gen_state, &inp, &out) != 0 or out.n_codes == 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: depformer failed\n", .{});
            return 1;
        }
        const codes = std.heap.c_allocator.dupe(i32, out.codes.?[0..out.n_codes]) catch oom();
        defer std.heap.c_allocator.free(codes);
        const n_q = codes.len;
        assign(f32, &self.h_state_buf, out.embd, ne);

        // the next row is position n_step + 1, its acoustic codes are still the initial ones at the start
        if (self.n_step + 1 <= acoustic_delay) {
            const fb = std.heap.c_allocator.dupe(i32, codes) catch oom();
            defer std.heap.c_allocator.free(fb);
            @memset(fb[1..], code_initial);
            inp.codes = fb.ptr;
            inp.n_codes = fb.len;
            if (mod.mtmd.mtmd_gen_audio_process(mctx, self.base.gen_state, &inp, &out) != 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: code embedding failed\n", .{});
                return 1;
            }
            assign(f32, &self.h_state_buf, out.embd, ne);
        }

        // frame f has the semantic code of step f and the acoustic codes of step f + acoustic_delay
        self.cb0_hist.append(std.heap.c_allocator, codes[0]) catch oom();
        if (self.cb0_hist.items.len > acoustic_delay) {
            const frame = std.heap.c_allocator.dupe(i32, codes) catch oom();
            defer std.heap.c_allocator.free(frame);
            frame[0] = self.cb0_hist.items[0];
            _ = self.cb0_hist.orderedRemove(0);

            var winp = mod.mtmd.mtmd_gen_inp_default(mctx);
            winp.type = .gen_wav;
            winp.codes = frame.ptr;
            winp.n_codes = n_q;
            var wout = std.mem.zeroes(mod.mtmd.GenOut);
            if (mod.mtmd.mtmd_gen_audio_process(mctx, self.base.gen_state, &winp, &wout) != 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: mimi decode failed\n", .{});
                return 1;
            }
            if (wout.n_samples != 0) self.audio_pcm.appendSlice(std.heap.c_allocator, wout.audio.?[0..wout.n_samples]) catch oom();
        }

        self.n_step += 1;
        h_state_out.* = self.h_state_buf.items.ptr;
        return 0;
    }

    /// `get_output` (mtmd-helper-gen.cpp:5559 @1579b0254): the audio
    /// delivered by the previous call is not needed again.
    fn getOutput(self: *Moshi, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        self.audio_pcm.replaceRangeAssumeCapacity(0, self.pcm_sent, &.{});
        if (out_n_samples) |p| p.* = @intCast(self.audio_pcm.items.len);
        out_data.* = if (self.audio_pcm.capacity == 0) null else @ptrCast(self.audio_pcm.items.ptr);
        out_data_len.* = self.audio_pcm.items.len * @sizeOf(f32);
        self.pcm_sent = self.audio_pcm.items.len;
        return 0;
    }

    /// `flush` (mtmd-helper-gen.cpp:5573 @1579b0254): every frame is decoded
    /// as soon as its codes are known.
    fn flush(self: *Moshi) i32 {
        _ = self;
        return 0;
    }
};

// -----------------------------------------------------------------------------
// YuE2

/// Ports `yue2_gen_audio_pipeline` (mtmd-helper-gen.cpp:3923 @1579b0254):
/// the backbone writes an ABC score (text), then the semantic codes, both
/// sampled here like the reference (sampling.py); the NAR flow matching (in
/// mtmd, on the backbone keys/values) and the VAE then make the stereo PCM.
const Yue2 = struct {
    base: Base,

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    pos: llama.impl.llama_c.llama_pos = 0,
    prompt: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    prompt_pos: i32 = 0,
    in_codes: bool = false,
    mode_off: bool = false, // cot=off: no score
    cfg_scale: f32 = 1.0,
    flow_steps: i32 = 0, // 0 = the model default
    seq_uncond: llama.impl.llama_c.llama_seq_id = 0,
    upos: llama.impl.llama_c.llama_pos = 0,
    neg_prefix: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // EOD + instruction
    abc_tail: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // the cond tokens from <abc> on
    logits: std.ArrayList(f32) = .empty, // see save_logits()
    prefix_tok: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // the cond tokens before the first code
    latents: std.ArrayList(f32) = .empty, // of the chunks done so far
    n_nar_done: usize = 0, // codes
    n_vae_done: usize = 0, // latent frames
    scratch: ?*llama.impl.llama_c.struct_llama_context = null, // backbone keys/values of a chunk other than the first
    scratch_n_ctx: u32 = 0,
    history: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // tokens sampled in the current phase
    codes: std.ArrayList(i32) = .empty,
    done: bool = false,
    decoded: bool = false,
    rng: stdlib.libcxx.Mt19937 = undefined,

    out_type: OutType = .wav,
    stream: bool = false,
    h_state_buf: std.ArrayList(f32) = .empty,
    audio_pcm: std.ArrayList(f32) = .empty, // interleaved
    out_buf: std.ArrayList(u8) = .empty,
    pcm_sent: usize = 0,
    wav_header_sent: bool = false,

    abc_cfg: Sampling = .{ .temp = 0.7, .top_p = 0.9, .top_k = 30, .penalty = 1.005, .penalty_window = 100, .min_tokens = 32, .max_tokens = 4096 },
    code_cfg: Sampling = .{ .temp = 1.0, .top_p = 0.95, .top_k = 100, .penalty = 1.2, .penalty_window = 50, .min_tokens = 200, .max_tokens = 9000 },

    // token ids of the yue2_infer protocol (protocol.py)
    const tok_eod: llama.impl.llama_c.llama_token = 151643;
    const tok_abc_start: llama.impl.llama_c.llama_token = 151847;
    const tok_abc_end: llama.impl.llama_c.llama_token = 151848;
    const tok_music_start: llama.impl.llama_c.llama_token = 151851;
    const tok_music_end: llama.impl.llama_c.llama_token = 151852;
    const tok_codec0: llama.impl.llama_c.llama_token = 151853;
    const n_codec: i32 = 32768;

    // NAR chunks and VAE tiles, see synthesize() and decode_tiled() of the reference
    const n_ctx_max: i64 = 24576;
    const stream_chunk: usize = 750; // 30 s
    const n_latent: usize = 64;
    const vae_core: usize = 128; // frames kept per tile
    const vae_halo: usize = 16; // frames of context on each side
    const vae_ratio: usize = 1920;
    const vae_trim: usize = 64;

    /// Ports `sampling` (mtmd-helper-gen.cpp:4258 @1579b0254), a member of `yue2_gen_audio_pipeline`.
    const Sampling = struct {
        temp: f32,
        top_p: f32,
        top_k: i32,
        penalty: f32,
        penalty_window: i32,
        min_tokens: i32,
        max_tokens: i32,
    };

    const Cand = struct { f32, llama.impl.llama_c.llama_token };

    fn deinit(self: *Yue2) void {
        self.base.deinit();
        llama.api.context.llama_free(self.scratch);
        self.prompt.deinit(std.heap.c_allocator);
        self.neg_prefix.deinit(std.heap.c_allocator);
        self.abc_tail.deinit(std.heap.c_allocator);
        self.logits.deinit(std.heap.c_allocator);
        self.prefix_tok.deinit(std.heap.c_allocator);
        self.latents.deinit(std.heap.c_allocator);
        self.history.deinit(std.heap.c_allocator);
        self.codes.deinit(std.heap.c_allocator);
        self.h_state_buf.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.out_buf.deinit(std.heap.c_allocator);
    }

    pub fn supportsCfg(_: *const Yue2) bool {
        return true;
    }

    pub fn supportsFlowSteps(_: *const Yue2) bool {
        return true;
    }

    /// `max_frames`: step_gen() stops at the score and code limits of the reference.
    pub fn maxFrames(_: *const Yue2) i32 {
        return 0;
    }

    /// `check_context` (mtmd-helper-gen.cpp:3934 @1579b0254): the limits and
    /// the NAR chunks of the reference need the training context (24576
    /// positions).
    pub fn checkContext(self: *const Yue2) bool {
        if (llama.api.vocab.llama_vocab_n_tokens(self.base.vocab) < tok_codec0 + n_codec) {
            mod.helper.logErr("mtmd_helper_gen_audio: the vocab of the backbone has no yue2 codec tokens\n", .{});
            return false;
        }
        const n_ctx_train: u32 = @bitCast(llama.api.model.llama_model_n_ctx_train(self.base.model));
        if (llama.api.context.llama_n_ctx_seq(self.base.lctx) < n_ctx_train) {
            mod.helper.logErr("mtmd_helper_gen_audio: yue2 needs a context of %u positions per sequence, got %u (use the default context size)\n", .{ n_ctx_train, llama.api.context.llama_n_ctx_seq(self.base.lctx) });
            return false;
        }
        return true;
    }

    /// `reset` (mtmd-helper-gen.cpp:3948 @1579b0254).
    fn reset(self: *Yue2) void {
        self.seq_id = 0;
        self.pos = 0;
        self.prompt.clearRetainingCapacity();
        self.prompt_pos = 0;
        self.in_codes = false;
        self.mode_off = false;
        self.cfg_scale = 1.0;
        self.seq_uncond = 0;
        self.upos = 0;
        self.neg_prefix.clearRetainingCapacity();
        self.abc_tail.clearRetainingCapacity();
        self.prefix_tok.clearRetainingCapacity();
        self.history.clearRetainingCapacity();
        self.codes.clearRetainingCapacity();
        self.latents.clearRetainingCapacity();
        self.n_nar_done = 0;
        self.n_vae_done = 0;
        llama.api.context.llama_free(self.scratch);
        self.scratch = null;
        self.scratch_n_ctx = 0;
        self.done = false;
        self.decoded = false;
        self.audio_pcm.clearRetainingCapacity();
        self.h_state_buf.clearRetainingCapacity();
        self.out_buf.clearRetainingCapacity();
        self.stream = false;
        self.pcm_sent = 0;
        self.wav_header_sent = false;
        self.base.dropGenState();
    }

    /// `set_input` (mtmd-helper-gen.cpp:3979 @1579b0254).
    fn setInput(self: *Yue2, inp: *const Inp) i32 {
        self.reset();
        self.seq_id = inp.seq_id;
        self.out_type = inp.out_type;
        self.stream = inp.stream;
        self.code_cfg.temp = if (inp.temp >= 0.0) inp.temp else 1.0;
        self.flow_steps = inp.flow_steps;
        self.rng = stdlib.libcxx.Mt19937.init(if (inp.seed == std.math.maxInt(u32)) stdlib.libcxx.randomDevice() else inp.seed);
        if (!self.base.initGenState(inp.seed)) {
            return 1;
        }

        // the "tts" template renders the whole prompt, special tokens included
        const text: []const u8 = if (inp.prompt_len == 0) "" else inp.prompt.?[0..inp.prompt_len];
        self.prompt.resize(std.heap.c_allocator, text.len + 16) catch oom();
        const n = llama.api.vocab.llama_tokenize(self.base.vocab, text.ptr, @intCast(text.len), self.prompt.items.ptr, @intCast(self.prompt.items.len), false, true);
        if (n < 2 or self.prompt.items[0] != tok_eod) {
            mod.helper.logErr("mtmd_helper_gen_audio: yue2 expects the prompt of its tts template\n", .{});
            return 1;
        }
        self.prompt.shrinkRetainingCapacity(@intCast(n));
        const p = self.prompt.items;
        // cover mode and cot=off give the score in the prompt, the codes come next
        const abc = std.mem.indexOfScalar(llama.impl.llama_c.llama_token, p, tok_abc_start) orelse p.len;
        if (p[p.len - 1] == tok_music_start and abc != p.len) {
            self.in_codes = true;
            self.mode_off = p.len - abc == 3; // empty score
        } else if (p[p.len - 1] != tok_abc_start) {
            mod.helper.logErr("mtmd_helper_gen_audio: yue2 prompt must end with <abc> or <|music_start|>\n", .{});
            return 1;
        }
        assign(llama.impl.llama_c.llama_token, &self.abc_tail, p[abc..].ptr, p.len - abc);
        assign(llama.impl.llama_c.llama_token, &self.prefix_tok, p.ptr, p.len);
        if (p.len >= llama.api.context.llama_n_ctx_seq(self.base.lctx)) {
            mod.helper.logErr("mtmd_helper_gen_audio: prompt does not fit in the context\n", .{});
            return 1;
        }
        const mem = llama.api.context.llama_get_memory(self.base.lctx);
        if (!llama.api.context.llama_memory_seq_rm(mem, self.seq_id, 0, -1)) {
            mod.helper.logErr("mtmd_helper_gen_audio: cannot reset the sequence\n", .{});
            return 1;
        }

        // classifier-free guidance of the codes, defaults of the reference (protocol.py)
        self.cfg_scale = if (inp.cfg_scale > 0.0) inp.cfg_scale else if (self.mode_off) 1.01 else 1.0;
        if (self.cfg_scale != 1.0) {
            // the uncond sequence lives half a seq space away from the cond one
            const n_seq_max: i32 = @intCast(llama.api.context.llama_n_seq_max(self.base.lctx));
            self.seq_uncond = @divTrunc(n_seq_max, 2) + self.seq_id;
            if (!llama.api.model.llama_model_classifier_free_guidance(self.base.model) or self.seq_id >= @divTrunc(n_seq_max, 2)) {
                if (inp.cfg_scale > 0.0) {
                    mod.helper.logErr("mtmd_helper_gen_audio: cfg_scale needs a paired sequence (n_seq_max = %d, seq_id = %d), reconvert the model\n", .{ n_seq_max, self.seq_id });
                    return 1;
                }
                mod.helper.logWrn("mtmd_helper_gen_audio: no paired cfg sequence (n_seq_max = %d, seq_id = %d), cfg is disabled\n", .{ n_seq_max, self.seq_id });
                self.cfg_scale = 1.0;
            } else if (!llama.api.context.llama_memory_seq_rm(mem, self.seq_uncond, 0, -1)) {
                mod.helper.logErr("mtmd_helper_gen_audio: cannot reset the cfg sequence\n", .{});
                return 1;
            }
        }
        if (self.cfg_scale != 1.0) {
            // the negative prompt is the bare instruction, tokenized alone like the reference
            const j0 = std.mem.indexOf(u8, text, "<|endoftext|>");
            const j1 = std.mem.indexOfScalar(u8, text, '\n');
            if (j0 == null or j0.? != 0 or j1 == null) {
                mod.helper.logErr("mtmd_helper_gen_audio: yue2 expects the prompt of its tts template\n", .{});
                return 1;
            }
            // text.substr(13, i1 - 13): i1 < 13 throws upstream; "<|endoftext|>" is 13 bytes at 0, so i1 >= 13
            const instr = text[13..j1.?];
            self.neg_prefix.resize(std.heap.c_allocator, instr.len + 16) catch oom();
            const n_instr = llama.api.vocab.llama_tokenize(self.base.vocab, instr.ptr, @intCast(instr.len), self.neg_prefix.items.ptr + 1, @intCast(self.neg_prefix.items.len - 1), false, false);
            if (n_instr < 1) {
                mod.helper.logErr("mtmd_helper_gen_audio: tokenization failed\n", .{});
                return 1;
            }
            self.neg_prefix.items[0] = tok_eod;
            self.neg_prefix.shrinkRetainingCapacity(@as(usize, @intCast(n_instr)) + 1);
        }
        return 0;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:4060 @1579b0254).
    fn stepPrompt(self: *Yue2, n_batch: i32) i32 {
        mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper-gen.cpp", 4061, "n_batch > 0");
        const n_left: i32 = @as(i32, @intCast(self.prompt.items.len)) - self.prompt_pos;
        if (n_left <= 0) {
            return 0;
        }
        const n = @min(n_batch, n_left);
        if (!self.decode(self.prompt.items.ptr + @as(usize, @intCast(self.prompt_pos)), n)) {
            return -1;
        }
        self.prompt_pos += n;
        if (n == n_left) {
            if (self.in_codes) {
                if (!self.startUncond()) {
                    return -1;
                }
            } else {
                self.saveLogits(llama.api.context.llama_get_logits_ith(self.base.lctx, -1).?, null);
            }
        }
        return n_left - n;
    }

    /// `step_gen` (mtmd-helper-gen.cpp:4083 @1579b0254).
    fn stepGen(self: *Yue2, sampled: llama.impl.llama_c.llama_token, h_state_in: ?[*]const f32, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        _ = sampled;
        _ = h_state_in;
        h_state_out.* = null;
        out_stop.* = false;
        if (self.done) {
            out_stop.* = true;
            return 0;
        }

        const use_cfg = self.in_codes and self.cfg_scale != 1.0;
        const tok = self.sample(self.logits.items.ptr);
        var i_out: i32 = -1; // output row of the cond sequence
        if (!self.in_codes) {
            // the score ends with </abc>, or is cut at max_tokens like the reference
            if (tok == tok_abc_end or @as(i32, @intCast(self.history.items.len)) + 1 >= self.abc_cfg.max_tokens) {
                const next = [2]llama.impl.llama_c.llama_token{ tok_abc_end, tok_music_start };
                if (!self.decode(&next, 2)) {
                    return 1;
                }
                self.abc_tail.appendSlice(std.heap.c_allocator, &next) catch oom();
                self.prefix_tok.appendSlice(std.heap.c_allocator, &next) catch oom();
                self.in_codes = true;
                self.history.clearRetainingCapacity();
                if (!self.startUncond()) {
                    return 1;
                }
            } else {
                self.history.append(std.heap.c_allocator, tok) catch oom();
                self.abc_tail.append(std.heap.c_allocator, tok) catch oom();
                self.prefix_tok.append(std.heap.c_allocator, tok) catch oom();
                const one = [1]llama.impl.llama_c.llama_token{tok};
                if (!self.decode(&one, 1)) {
                    return 1;
                }
                self.saveLogits(llama.api.context.llama_get_logits_ith(self.base.lctx, -1).?, null);
            }
        } else {
            // the NAR pass also attends to <|music_end|>, the uncond sequence shares the unified KV cache
            const full = @as(i32, @intCast(self.codes.items.len)) + 1 >= self.code_cfg.max_tokens or
                self.pos + self.upos + 2 >= @as(llama.impl.llama_c.llama_pos, @bitCast(llama.api.context.llama_n_ctx_seq(self.base.lctx)));
            if (tok == tok_music_end or full) {
                const end = [1]llama.impl.llama_c.llama_token{tok_music_end};
                if (!self.decode(&end, 1)) {
                    return 1;
                }
                self.done = true;
                out_stop.* = true;
                return 0;
            }
            self.history.append(std.heap.c_allocator, tok) catch oom();
            self.codes.append(std.heap.c_allocator, tok - tok_codec0) catch oom();
            if (use_cfg) {
                // the sampled code feeds both branches, in one decode
                if (!self.decodePair(tok)) {
                    return 1;
                }
                i_out = 0;
            } else {
                const one = [1]llama.impl.llama_c.llama_token{tok};
                if (!self.decode(&one, 1)) {
                    return 1;
                }
                self.saveLogits(llama.api.context.llama_get_logits_ith(self.base.lctx, -1).?, null);
            }
        }
        const h = llama.api.context.llama_get_embeddings_ith(self.base.lctx, i_out);
        assign(f32, &self.h_state_buf, h, self.base.nE());
        h_state_out.* = self.h_state_buf.items.ptr;

        // streaming: each full chunk of codes goes through the NAR pass and the VAE right away
        if (self.stream and self.in_codes and self.codes.items.len - self.n_nar_done >= self.chunkSize()) {
            if (!self.narChunk(self.n_nar_done, self.n_nar_done + self.chunkSize(), false) or !self.vaeEmit(false)) {
                return 1;
            }
        }
        return 0;
    }

    /// `get_output` (mtmd-helper-gen.cpp:4158 @1579b0254).
    fn getOutput(self: *Yue2, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        const n_ch: u16 = @intCast(self.base.info.n_channels);

        if (!self.stream) {
            if (self.flush() != 0) {
                return 1;
            }
            if (out_n_samples) |o| o.* = @intCast(self.audio_pcm.items.len / n_ch);
            if (self.out_type == .pcm) {
                out_data.* = if (self.audio_pcm.capacity == 0) null else @ptrCast(self.audio_pcm.items.ptr);
                out_data_len.* = self.audio_pcm.items.len * @sizeOf(f32);
                return 0;
            }
            self.out_buf.clearRetainingCapacity();
            if (!writeWav16(&self.out_buf, self.audio_pcm.items, self.base.info.sample_rate, n_ch)) {
                mod.helper.logErr("mtmd_helper_gen_audio: output too large for WAV\n", .{});
                return 1;
            }
            out_data.* = if (self.out_buf.capacity == 0) null else self.out_buf.items.ptr;
            out_data_len.* = self.out_buf.items.len;
            return 0;
        }

        const n_new = self.audio_pcm.items.len - self.pcm_sent;
        if (out_n_samples) |o| o.* = @intCast(n_new / n_ch);
        if (self.out_type == .pcm) {
            out_data.* = if (self.audio_pcm.capacity == 0) null else @ptrCast(self.audio_pcm.items.ptr + self.pcm_sent);
            out_data_len.* = n_new * @sizeOf(f32);
            self.pcm_sent = self.audio_pcm.items.len;
            return 0;
        }
        self.out_buf.clearRetainingCapacity();
        if (!self.wav_header_sent) {
            writeWav16Header(&self.out_buf, std.math.maxInt(u32), self.base.info.sample_rate, n_ch);
            self.wav_header_sent = true;
        }
        appendWav16Pcm(&self.out_buf, self.audio_pcm.items[self.pcm_sent..]);
        self.pcm_sent = self.audio_pcm.items.len;
        out_data.* = if (self.out_buf.capacity == 0) null else self.out_buf.items.ptr;
        out_data_len.* = self.out_buf.items.len;
        return 0;
    }

    /// `flush` (mtmd-helper-gen.cpp:4206 @1579b0254).
    fn flush(self: *Yue2) i32 {
        if (self.decoded) {
            return 0;
        }
        if (self.codes.items.len == 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: yue2 stopped before the first code\n", .{});
            return 1;
        }
        if (!self.done) {
            // stopped by the caller: the NAR pass still needs <|music_end|>
            const end = [1]llama.impl.llama_c.llama_token{tok_music_end};
            if (!self.decode(&end, 1)) {
                return 1;
            }
            self.done = true;
        }

        // a song that fits in one chunk uses the backbone sequence itself, as it holds <|music_end|> now
        const n_codes = self.codes.items.len;
        while (self.n_nar_done < n_codes) {
            const a = self.n_nar_done;
            const b = @min(a + self.chunkSize(), n_codes);
            if (!self.narChunk(a, b, a == 0 and b == n_codes)) {
                return 1;
            }
        }
        if (!self.vaeEmit(true)) {
            return 1;
        }
        llama.api.context.llama_free(self.scratch);
        self.scratch = null;
        self.decoded = true;
        return 0;
    }

    /// `decode_ctx` (mtmd-helper-gen.cpp:4270 @1579b0254).
    fn decodeCtx(ctx: ?*llama.impl.llama_c.struct_llama_context, toks: [*]const llama.impl.llama_c.llama_token, n: i32, seq: llama.impl.llama_c.llama_seq_id, p: *llama.impl.llama_c.llama_pos) bool {
        const batch = llama.api.batch.llama_batch_ext_init(ctx);
        defer llama.api.batch.llama_batch_ext_free(batch);
        if (!batchSetTokens(batch, toks, n, p.*, seq)) {
            return false;
        }
        _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, n - 1, true);
        if (llama.api.context.llama_process(ctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return false;
        }
        p.* += n;
        return true;
    }

    /// `decode` (mtmd-helper-gen.cpp:4284 @1579b0254).
    fn decode(self: *Yue2, toks: [*]const llama.impl.llama_c.llama_token, n: i32) bool {
        return decodeCtx(self.base.lctx, toks, n, self.seq_id, &self.pos);
    }

    /// `save_logits` (mtmd-helper-gen.cpp:4291 @1579b0254): keeps the logits
    /// of the next token, as the context logits belong to the last decode of
    /// any sequence (server slots); only the window that sample() reads.
    /// With guidance: `uncond + scale * (cond - uncond)`.
    fn saveLogits(self: *Yue2, cond: [*]const f32, uncond: ?[*]const f32) void {
        const lo: usize = if (self.in_codes) tok_music_end else 0;
        const hi: usize = if (self.in_codes) tok_codec0 + n_codec else tok_abc_end + 1;
        const n_vocab: usize = @intCast(llama.api.vocab.llama_vocab_n_tokens(self.base.vocab));
        const old = self.logits.items.len;
        self.logits.resize(std.heap.c_allocator, n_vocab) catch oom();
        if (n_vocab > old) @memset(self.logits.items[old..], 0.0);
        for (lo..hi) |t| {
            self.logits.items[t] = if (uncond) |u| @mulAdd(f32, self.cfg_scale, cond[t] - u[t], u[t]) else cond[t];
        }
    }

    /// `start_uncond` (mtmd-helper-gen.cpp:4302 @1579b0254): the negative
    /// prompt of the reference (negative_prefix), the instruction then the
    /// score of the cond prompt; the logits of the cond prompt must be the
    /// last ones when this is called.
    fn startUncond(self: *Yue2) bool {
        if (self.cfg_scale == 1.0) {
            self.saveLogits(llama.api.context.llama_get_logits_ith(self.base.lctx, -1).?, null);
            return true;
        }
        const n_vocab: usize = @intCast(llama.api.vocab.llama_vocab_n_tokens(self.base.vocab));
        const cond = std.heap.c_allocator.dupe(f32, llama.api.context.llama_get_logits_ith(self.base.lctx, -1).?[0..n_vocab]) catch oom();
        defer std.heap.c_allocator.free(cond);

        var neg: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
        defer neg.deinit(std.heap.c_allocator);
        neg.appendSlice(std.heap.c_allocator, self.neg_prefix.items) catch oom();
        if (self.mode_off) {
            neg.append(std.heap.c_allocator, tok_music_start) catch oom();
        } else {
            neg.appendSlice(std.heap.c_allocator, self.abc_tail.items) catch oom();
        }
        if (self.pos + @as(llama.impl.llama_c.llama_pos, @intCast(neg.items.len)) + 2 >= @as(llama.impl.llama_c.llama_pos, @bitCast(llama.api.context.llama_n_ctx_seq(self.base.lctx)))) {
            mod.helper.logErr("mtmd_helper_gen_audio: the cfg prompt does not fit in the context\n", .{});
            return false;
        }
        const n_batch: i32 = @bitCast(llama.api.context.llama_n_batch(self.base.lctx));
        var i: usize = 0;
        while (i < neg.items.len) : (i += @intCast(n_batch)) {
            const n = @min(n_batch, @as(i32, @intCast(neg.items.len - i)));
            if (!decodeCtx(self.base.lctx, neg.items.ptr + i, n, self.seq_uncond, &self.upos)) {
                return false;
            }
        }
        self.saveLogits(cond.ptr, llama.api.context.llama_get_logits_ith(self.base.lctx, -1).?);
        return true;
    }

    /// `decode_pair` (mtmd-helper-gen.cpp:4331 @1579b0254).
    fn decodePair(self: *Yue2, tok: llama.impl.llama_c.llama_token) bool {
        const batch = llama.api.batch.llama_batch_ext_init(self.base.lctx);
        defer llama.api.batch.llama_batch_ext_free(batch);
        const seqs = [2]llama.impl.llama_c.llama_seq_id{ self.seq_id, self.seq_uncond };
        const p = [2]llama.impl.llama_c.llama_pos{ self.pos, self.upos };
        for (0..2) |i| {
            const idx = llama.api.batch.llama_batch_ext_add_token(batch, seqs[i], tok);
            if (idx < 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: failed to add token %d to batch (error %d)\n", .{ tok, idx });
                return false;
            }
            _ = llama.api.batch.llama_batch_ext_set_pos(batch, idx, &p[i]);
            _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, idx, true);
        }
        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return false;
        }
        self.pos += 1;
        self.upos += 1;
        self.saveLogits(llama.api.context.llama_get_logits_ith(self.base.lctx, 0).?, llama.api.context.llama_get_logits_ith(self.base.lctx, 1).?);
        return true;
    }

    /// `chunk_size` (mtmd-helper-gen.cpp:4356 @1579b0254): song_chunks() of
    /// the reference, each NAR chunk sees the prefix and its own codes; the
    /// reference uses the largest chunk that fits in n_ctx_max, streaming
    /// uses smaller ones.
    fn chunkSize(self: *const Yue2) usize {
        const ref: i64 = @max(1, @divTrunc(n_ctx_max - @as(i64, @intCast(self.prefix_tok.items.len)) - 3, 2));
        return @intCast(if (self.stream) @min(ref, @as(i64, stream_chunk)) else ref);
    }

    /// `nar_chunk` (mtmd-helper-gen.cpp:4362 @1579b0254): backbone
    /// keys/values of [prefix, codes[a, b), <|music_end|>] -> latents of the
    /// chunk.
    fn narChunk(self: *Yue2, a: usize, b: usize, use_main: bool) bool {
        var ctx = self.base.lctx;
        var seq = self.seq_id;
        var n_past = self.pos;
        if (!use_main) {
            // a scratch context on the backbone model, the prefix is decoded once
            const n_prefix: llama.impl.llama_c.llama_pos = @intCast(self.prefix_tok.items.len);
            const n_need: u32 = @intCast(@as(usize, @intCast(n_prefix)) + (b - a) + 1);
            if (self.scratch == null or self.scratch_n_ctx < n_need) {
                var cparams = llama.api.context.llama_context_default_params();
                cparams.n_ctx = n_need;
                cparams.n_seq_max = 1;
                cparams.n_threads = llama.api.context.llama_n_threads(self.base.lctx);
                cparams.n_threads_batch = llama.api.context.llama_n_threads_batch(self.base.lctx);
                cparams.no_perf = true;
                llama.api.context.llama_free(self.scratch);
                self.scratch = llama.api.context.llama_init_from_model(@constCast(self.base.model), cparams);
                if (self.scratch == null) {
                    mod.helper.logErr("mtmd_helper_gen_audio: cannot create the yue2 chunk context\n", .{});
                    return false;
                }
                self.scratch_n_ctx = n_need;
                var p: llama.impl.llama_c.llama_pos = 0;
                const n_batch: i32 = @bitCast(llama.api.context.llama_n_batch(self.scratch));
                var i: usize = 0;
                while (i < self.prefix_tok.items.len) : (i += @intCast(n_batch)) {
                    const n = @min(n_batch, @as(i32, @intCast(self.prefix_tok.items.len - i)));
                    if (!decodeCtx(self.scratch, self.prefix_tok.items.ptr + i, n, 0, &p)) {
                        return false;
                    }
                }
            }
            _ = llama.api.context.llama_memory_seq_rm(llama.api.context.llama_get_memory(self.scratch), 0, n_prefix, -1);
            var toks: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
            defer toks.deinit(std.heap.c_allocator);
            for (a..b) |i| toks.append(std.heap.c_allocator, self.codes.items[i] + tok_codec0) catch oom();
            toks.append(std.heap.c_allocator, tok_music_end) catch oom();
            var p: llama.impl.llama_c.llama_pos = n_prefix;
            const n_batch: i32 = @bitCast(llama.api.context.llama_n_batch(self.scratch));
            var i: usize = 0;
            while (i < toks.items.len) : (i += @intCast(n_batch)) {
                const n = @min(n_batch, @as(i32, @intCast(toks.items.len - i)));
                if (!decodeCtx(self.scratch, toks.items.ptr + i, n, 0, &p)) {
                    return false;
                }
            }
            ctx = self.scratch;
            seq = 0;
            n_past = p;
        }

        const state_size = llama.api.state.llama_state_seq_get_size(ctx, seq);
        const state = std.heap.c_allocator.alloc(u8, state_size) catch oom();
        defer std.heap.c_allocator.free(state);
        @memset(state, 0);
        if (state.len == 0 or llama.api.state.llama_state_seq_get_data(ctx, state.ptr, state.len, seq) != state.len) {
            mod.helper.logErr("mtmd_helper_gen_audio: cannot read the backbone state\n", .{});
            return false;
        }
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_code;
        inp.n_codes = b - a;
        inp.backbone_state = state.ptr;
        inp.backbone_state_size = state.len;
        inp.backbone_n_past = n_past;
        inp.n_steps = self.flow_steps;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: flow matching failed\n", .{});
            return false;
        }
        if (out.n_feats != 0) self.latents.appendSlice(std.heap.c_allocator, out.feats.?[0..out.n_feats]) catch oom();
        self.n_nar_done = b;
        return true;
    }

    /// `vae_emit` (mtmd-helper-gen.cpp:4434 @1579b0254): decodes the VAE
    /// tiles whose context on both sides is known, with the cropping of
    /// decode_tiled() of the reference.
    fn vaeEmit(self: *Yue2, final: bool) bool {
        const n_lat = self.latents.items.len / n_latent;
        while (self.n_vae_done < n_lat) {
            const start = self.n_vae_done;
            const end = @min(start + vae_core, n_lat);
            if (!final and end + vae_halo > n_lat) {
                break;
            }
            const left = if (start >= vae_halo) start - vae_halo else 0;
            const right = @min(end + vae_halo, n_lat);
            var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
            inp.type = .gen_wav;
            inp.feats = self.latents.items.ptr + left * n_latent;
            inp.n_feats = (right - left) * n_latent;
            var out = std.mem.zeroes(mod.mtmd.GenOut);
            if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: VAE decode failed\n", .{});
                return false;
            }
            // the whole song has vae_ratio * n - vae_trim samples
            const n_ch: usize = @intCast(self.base.info.n_channels);
            const crop0 = (start - left) * vae_ratio;
            const n_keep = (end - start) * vae_ratio - (if (final and end == n_lat) vae_trim else 0);
            if (out.n_samples < (crop0 + n_keep) * n_ch) {
                mod.helper.logErr("mtmd_helper_gen_audio: VAE tile is too short\n", .{});
                return false;
            }
            self.audio_pcm.appendSlice(std.heap.c_allocator, out.audio.?[crop0 * n_ch .. (crop0 + n_keep) * n_ch]) catch oom();
            self.n_vae_done = end;
        }
        return true;
    }

    /// `std::greater<std::pair<float, llama_token>>`.
    fn candGreater(_: void, a: Cand, b: Cand) bool {
        return a[0] > b[0] or (!(b[0] > a[0]) and a[1] > b[1]);
    }

    /// `sample` (mtmd-helper-gen.cpp:4468 @1579b0254): distribution() of
    /// the reference -- allowed range, no end token before min_tokens,
    /// windowed penalty, top-k, top-p.
    fn sample(self: *Yue2, logits: [*]const f32) llama.impl.llama_c.llama_token {
        const c = if (self.in_codes) self.code_cfg else self.abc_cfg;
        const end: llama.impl.llama_c.llama_token = if (self.in_codes) tok_music_end else tok_abc_end;
        const lo: llama.impl.llama_c.llama_token = if (self.in_codes) tok_codec0 else 0;
        const hi: llama.impl.llama_c.llama_token = if (self.in_codes) tok_codec0 + n_codec else tok_eod;

        var freq: std.AutoHashMapUnmanaged(llama.impl.llama_c.llama_token, c_int) = .empty;
        defer freq.deinit(std.heap.c_allocator);
        const hist = self.history.items;
        const n_win = @min(hist.len, @as(usize, @intCast(c.penalty_window)));
        for (hist[hist.len - n_win ..]) |t| {
            const gop = freq.getOrPut(std.heap.c_allocator, t) catch oom();
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
        }

        var cand: std.ArrayList(Cand) = .empty;
        defer cand.deinit(std.heap.c_allocator);
        cand.ensureTotalCapacity(std.heap.c_allocator, @as(usize, @intCast(hi - lo)) + 1) catch oom();
        const Push = struct {
            fn push(cnd: *std.ArrayList(Cand), fr: *const std.AutoHashMapUnmanaged(llama.impl.llama_c.llama_token, c_int), cfg: Sampling, lg: [*]const f32, t: llama.impl.llama_c.llama_token) void {
                var l = lg[@intCast(t)];
                if (fr.get(t)) |cnt| {
                    const alpha = stdlib.libm.powf(cfg.penalty, @floatFromInt(cnt));
                    l = if (l < 0.0) l * alpha else l / alpha;
                }
                cnd.append(std.heap.c_allocator, .{ l, t }) catch oom();
            }
        };
        var t = lo;
        while (t < hi) : (t += 1) Push.push(&cand, &freq, c, logits, t);
        if (@as(i32, @intCast(hist.len)) >= c.min_tokens) {
            Push.push(&cand, &freq, c, logits, end);
        }

        if (c.temp <= 0.0) {
            // std::max_element over the pairs: the first of the largest
            var best: usize = 0;
            for (cand.items[1..], 1..) |e, i| {
                if (candGreater({}, e, cand.items[best])) best = i;
            }
            return cand.items[best][1];
        }
        const k = @min(cand.items.len, @as(usize, @intCast(@max(c.top_k, 1))));
        stdlib.libcxx.partialSort(Cand, cand.items, k, {}, candGreater);
        cand.shrinkRetainingCapacity(k);

        const p = std.heap.c_allocator.alloc(f64, k) catch oom();
        defer std.heap.c_allocator.free(p);
        var sum: f64 = 0.0;
        for (0..k) |i| {
            p[i] = stdlib.libm.exp(@as(f64, (cand.items[i][0] - cand.items[0][0]) / c.temp));
            sum += p[i];
        }
        // keep the smallest prefix whose mass reaches top_p, the first token always stays (3 for the codes of cot=off)
        const n_keep: usize = if (self.in_codes and self.mode_off) 3 else 1;
        var before: f64 = 0.0;
        for (0..k) |i| {
            const pi = p[i];
            if (i >= n_keep and before > @as(f64, c.top_p) * sum) {
                p[i] = 0.0;
            }
            before += pi;
        }
        var kept: f64 = 0.0;
        for (p) |v| kept += v;
        var u = stdlib.libcxx.uniformReal(f64, &self.rng, 0.0, kept);
        for (0..k) |i| {
            u -= p[i];
            if (u <= 0.0 and p[i] > 0.0) {
                return cand.items[i][1];
            }
        }
        return cand.items[0][1];
    }
};

// -----------------------------------------------------------------------------
// MiniMax Music 3

/// Ports `music3_gen_audio_pipeline` (mtmd-helper-gen.cpp:4571 @1579b0254):
/// the backbone samples the semantic code of each frame with guidance, the
/// depth decoder (mtmd) the other codes; the condition rows of the frames go
/// to the flow matching and the vocoder (mtmd) in windows, like the
/// reference (diffusers pipeline).
const Music3 = struct {
    base: Base,

    seq_id: llama.impl.llama_c.llama_seq_id = 0,
    seq_uncond: llama.impl.llama_c.llama_seq_id = 0,
    use_cfg: bool = false,
    cfg_scale: f32 = 1.0,
    temp: f32 = 1.0,
    flow_steps: i32 = 0, // 0 = the model default
    pos: llama.impl.llama_c.llama_pos = 0,
    prompt: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    prompt_uncond: std.ArrayList(llama.impl.llama_c.llama_token) = .empty,
    prompt_pos: i32 = 0,
    uprompt_pos: i32 = 0,
    logits_cond: std.ArrayList(f32) = .empty, // see save_outputs()
    logits_uncond: std.ArrayList(f32) = .empty,
    h_rows: std.ArrayList(f32) = .empty, // backbone hidden of the cond, then uncond sequence
    n_gen: usize = 0, // frames sampled, the first one included
    cond_rows: std.ArrayList(f32) = .empty, // one condition row per frame, from frame n_rows_dropped
    n_rows_dropped: usize = 0,
    n_win_done: usize = 0,
    done: bool = false,
    decoded: bool = false,
    rng: stdlib.libcxx.Mt19937 = undefined,

    out_type: OutType = .wav,
    stream: bool = false,
    audio_pcm: std.ArrayList(f32) = .empty, // interleaved
    out_buf: std.ArrayList(u8) = .empty,
    pcm_sent: usize = 0,
    wav_header_sent: bool = false,

    // token ids of the checkpoint, see encoders.py of the reference
    const tok_im_start: llama.impl.llama_c.llama_token = 151644;
    const tok_audio_cfg: llama.impl.llama_c.llama_token = 151654;
    const tok_audio_start: llama.impl.llama_c.llama_token = 151669;
    const tok_audio_end: llama.impl.llama_c.llama_token = 151670;
    const tok_code0: llama.impl.llama_c.llama_token = 151675;
    const n_semantic: i32 = 16384;
    const max_prompt: i32 = 5000;
    const max_audio_frames: usize = 9000;
    const top_k: i32 = 50;

    // windows of the flow matching and their crop, see before_denoise.py and decoders.py of the reference
    const win_frames: usize = 200;
    const win_hop: usize = 100;
    const crop_left: usize = 86; // latent frames
    const crop_right: usize = 344 - 86; // latent frames
    const hop_samples: usize = 512; // samples per latent frame

    const Cand = struct { f32, usize };

    fn deinit(self: *Music3) void {
        self.base.deinit();
        self.prompt.deinit(std.heap.c_allocator);
        self.prompt_uncond.deinit(std.heap.c_allocator);
        self.logits_cond.deinit(std.heap.c_allocator);
        self.logits_uncond.deinit(std.heap.c_allocator);
        self.h_rows.deinit(std.heap.c_allocator);
        self.cond_rows.deinit(std.heap.c_allocator);
        self.audio_pcm.deinit(std.heap.c_allocator);
        self.out_buf.deinit(std.heap.c_allocator);
    }

    pub fn supportsCfg(_: *const Music3) bool {
        return true;
    }

    pub fn supportsFlowSteps(_: *const Music3) bool {
        return true;
    }

    /// `max_frames`: step_gen() stops at the frame limit of the reference.
    pub fn maxFrames(_: *const Music3) i32 {
        return 0;
    }

    /// `check_context` (mtmd-helper-gen.cpp:4581 @1579b0254).
    pub fn checkContext(self: *const Music3) bool {
        if (llama.api.vocab.llama_vocab_n_tokens(self.base.vocab) < tok_code0 + n_semantic) {
            mod.helper.logErr("mtmd_helper_gen_audio: the vocab of the backbone has no minimax_music3 audio codes\n", .{});
            return false;
        }
        return true;
    }

    /// `reset` (mtmd-helper-gen.cpp:4589 @1579b0254).
    fn reset(self: *Music3) void {
        self.seq_id = 0;
        self.seq_uncond = 0;
        self.use_cfg = false;
        self.cfg_scale = 1.0;
        self.temp = 1.0;
        self.flow_steps = 0;
        self.pos = 0;
        self.prompt.clearRetainingCapacity();
        self.prompt_uncond.clearRetainingCapacity();
        self.prompt_pos = 0;
        self.uprompt_pos = 0;
        self.logits_cond.clearRetainingCapacity();
        self.logits_uncond.clearRetainingCapacity();
        self.h_rows.clearRetainingCapacity();
        self.n_gen = 0;
        self.cond_rows.clearRetainingCapacity();
        self.n_rows_dropped = 0;
        self.n_win_done = 0;
        self.done = false;
        self.decoded = false;
        self.audio_pcm.clearRetainingCapacity();
        self.out_buf.clearRetainingCapacity();
        self.stream = false;
        self.pcm_sent = 0;
        self.wav_header_sent = false;
        self.base.dropGenState();
    }

    /// `set_input` (mtmd-helper-gen.cpp:4618 @1579b0254).
    fn setInput(self: *Music3, inp: *const Inp) i32 {
        self.reset();
        self.seq_id = inp.seq_id;
        self.out_type = inp.out_type;
        self.stream = inp.stream;
        self.temp = if (inp.temp >= 0.0) inp.temp else 1.0;
        self.flow_steps = inp.flow_steps;
        self.cfg_scale = if (inp.cfg_scale > 0.0) inp.cfg_scale else 1.5;
        self.rng = stdlib.libcxx.Mt19937.init(if (inp.seed == std.math.maxInt(u32)) stdlib.libcxx.randomDevice() else inp.seed);
        if (!self.base.initGenState(inp.seed)) {
            return 1;
        }

        // the "tts" template renders the whole prompt, special tokens included
        const text: []const u8 = if (inp.prompt_len == 0) "" else inp.prompt.?[0..inp.prompt_len];
        self.prompt.resize(std.heap.c_allocator, text.len + 16) catch oom();
        const n = llama.api.vocab.llama_tokenize(self.base.vocab, text.ptr, @intCast(text.len), self.prompt.items.ptr, @intCast(self.prompt.items.len), false, true);
        if (n < 3 or self.prompt.items[0] != tok_im_start or self.prompt.items[@intCast(n - 1)] != tok_audio_start) {
            mod.helper.logErr("mtmd_helper_gen_audio: minimax_music3 expects the prompt of its tts template\n", .{});
            return 1;
        }
        self.prompt.shrinkRetainingCapacity(@intCast(n));
        if (n > max_prompt) {
            mod.helper.logErr("mtmd_helper_gen_audio: the prompt has %d tokens, the maximum is %d\n", .{ n, max_prompt });
            return 1;
        }

        const mem = llama.api.context.llama_get_memory(self.base.lctx);
        if (!llama.api.context.llama_memory_seq_rm(mem, self.seq_id, 0, -1)) {
            mod.helper.logErr("mtmd_helper_gen_audio: cannot reset the sequence\n", .{});
            return 1;
        }
        self.use_cfg = self.cfg_scale != 1.0;
        if (self.use_cfg) {
            // the uncond sequence lives half a seq space away from the cond one
            const n_seq_max: i32 = @intCast(llama.api.context.llama_n_seq_max(self.base.lctx));
            self.seq_uncond = @divTrunc(n_seq_max, 2) + self.seq_id;
            if (!llama.api.model.llama_model_classifier_free_guidance(self.base.model) or self.seq_id >= @divTrunc(n_seq_max, 2)) {
                mod.helper.logErr("mtmd_helper_gen_audio: cfg needs a paired sequence (n_seq_max = %d, seq_id = %d), reconvert the model or use cfg_scale = 1\n", .{ n_seq_max, self.seq_id });
                return 1;
            }
            if (!llama.api.context.llama_memory_seq_rm(mem, self.seq_uncond, 0, -1)) {
                mod.helper.logErr("mtmd_helper_gen_audio: cannot reset the cfg sequence\n", .{});
                return 1;
            }
            // the uncond prompt keeps <|im_start|> and the last 2 tokens, the rest is <|audio_cfg|>
            assign(llama.impl.llama_c.llama_token, &self.prompt_uncond, self.prompt.items.ptr, self.prompt.items.len);
            @memset(self.prompt_uncond.items[1 .. self.prompt_uncond.items.len - 2], tok_audio_cfg);
        }
        if (self.nPosNeeded(n + 1) > @as(i64, llama.api.context.llama_n_ctx_seq(self.base.lctx))) {
            mod.helper.logErr("mtmd_helper_gen_audio: the prompt does not fit in the context\n", .{});
            return 1;
        }
        return 0;
    }

    /// `step_prompt` (mtmd-helper-gen.cpp:4674 @1579b0254): the cond prompt,
    /// then the uncond one with guidance.
    fn stepPrompt(self: *Music3, n_batch: i32) i32 {
        mod.impl.ggmlAssert(n_batch > 0, "mtmd-helper-gen.cpp", 4675, "n_batch > 0");
        const n_prompt: i32 = @intCast(self.prompt.items.len);
        if (self.prompt_pos < n_prompt) {
            const n = @min(n_batch, n_prompt - self.prompt_pos);
            var p: llama.impl.llama_c.llama_pos = self.prompt_pos;
            if (!self.decodeTokens(self.prompt.items.ptr + @as(usize, @intCast(self.prompt_pos)), n, self.seq_id, &p)) {
                return -1;
            }
            self.prompt_pos += n;
            if (self.prompt_pos == n_prompt) {
                self.saveOutputs(0, -1);
            }
        } else if (self.use_cfg and self.uprompt_pos < n_prompt) {
            const n = @min(n_batch, n_prompt - self.uprompt_pos);
            var p: llama.impl.llama_c.llama_pos = self.uprompt_pos;
            if (!self.decodeTokens(self.prompt_uncond.items.ptr + @as(usize, @intCast(self.uprompt_pos)), n, self.seq_uncond, &p)) {
                return -1;
            }
            self.uprompt_pos += n;
            if (self.uprompt_pos == n_prompt) {
                self.saveOutputs(1, -1);
            }
        }
        self.pos = n_prompt;
        return (n_prompt - self.prompt_pos) + (if (self.use_cfg) n_prompt - self.uprompt_pos else 0);
    }

    /// `step_gen` (mtmd-helper-gen.cpp:4703 @1579b0254). The first frame
    /// only moves the backbone past <|audio_start|>, its condition row is
    /// dropped like the reference.
    fn stepGen(self: *Music3, sampled: llama.impl.llama_c.llama_token, h_state_in: ?[*]const f32, h_state_out: *?[*]const f32, out_stop: *bool) i32 {
        _ = sampled;
        _ = h_state_in;
        h_state_out.* = null;
        out_stop.* = false;

        const n_rows = self.nFrames();
        while (!self.done and self.nFrames() == n_rows) {
            if (!self.genFrame()) {
                return 1;
            }
        }
        if (self.nFrames() == n_rows) {
            out_stop.* = true;
            return 0;
        }
        h_state_out.* = if (self.h_rows.capacity == 0) null else self.h_rows.items.ptr;
        out_stop.* = self.done;

        // a window is final once a frame past it exists, see MiniMaxMusic3PrepareChunksStep of the reference
        while (self.nFrames() > windowStart(self.n_win_done) + win_frames) {
            if (!self.runWindow(false)) {
                return 1;
            }
        }
        return 0;
    }

    /// `get_output` (mtmd-helper-gen.cpp:4732 @1579b0254).
    fn getOutput(self: *Music3, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) i32 {
        out_sample_rate.* = self.base.info.sample_rate;
        const n_ch: u16 = @intCast(self.base.info.n_channels);

        if (!self.stream) {
            if (self.flush() != 0) {
                return 1;
            }
            if (out_n_samples) |o| o.* = @intCast(self.audio_pcm.items.len / n_ch);
            if (self.out_type == .pcm) {
                out_data.* = if (self.audio_pcm.capacity == 0) null else @ptrCast(self.audio_pcm.items.ptr);
                out_data_len.* = self.audio_pcm.items.len * @sizeOf(f32);
                return 0;
            }
            self.out_buf.clearRetainingCapacity();
            if (!writeWav16(&self.out_buf, self.audio_pcm.items, self.base.info.sample_rate, n_ch)) {
                mod.helper.logErr("mtmd_helper_gen_audio: output too large for WAV\n", .{});
                return 1;
            }
            out_data.* = if (self.out_buf.capacity == 0) null else self.out_buf.items.ptr;
            out_data_len.* = self.out_buf.items.len;
            return 0;
        }

        const n_new = self.audio_pcm.items.len - self.pcm_sent;
        if (out_n_samples) |o| o.* = @intCast(n_new / n_ch);
        if (self.out_type == .pcm) {
            out_data.* = if (self.audio_pcm.capacity == 0) null else @ptrCast(self.audio_pcm.items.ptr + self.pcm_sent);
            out_data_len.* = n_new * @sizeOf(f32);
            self.pcm_sent = self.audio_pcm.items.len;
            return 0;
        }
        self.out_buf.clearRetainingCapacity();
        if (!self.wav_header_sent) {
            writeWav16Header(&self.out_buf, std.math.maxInt(u32), self.base.info.sample_rate, n_ch);
            self.wav_header_sent = true;
        }
        appendWav16Pcm(&self.out_buf, self.audio_pcm.items[self.pcm_sent..]);
        self.pcm_sent = self.audio_pcm.items.len;
        out_data.* = if (self.out_buf.capacity == 0) null else self.out_buf.items.ptr;
        out_data_len.* = self.out_buf.items.len;
        return 0;
    }

    /// `flush` (mtmd-helper-gen.cpp:4780 @1579b0254): the windows start every
    /// `win_hop` frames before `n_frames - win_hop`, the last one ends at
    /// `n_frames`.
    fn flush(self: *Music3) i32 {
        if (self.decoded) {
            return 0;
        }
        if (self.nFrames() == 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: minimax_music3 stopped before the first frame\n", .{});
            return 1;
        }
        self.done = true;
        while (self.n_win_done == 0 or windowStart(self.n_win_done) + win_hop < self.nFrames()) {
            const last = windowStart(self.n_win_done + 1) + win_hop >= self.nFrames();
            if (!self.runWindow(last)) {
                return 1;
            }
            if (last) {
                break;
            }
        }
        self.decoded = true;
        return 0;
    }

    /// `n_pos_needed` (mtmd-helper-gen.cpp:4823 @1579b0254): with guidance,
    /// both sequences share the unified KV cache.
    fn nPosNeeded(self: *const Music3, n: llama.impl.llama_c.llama_pos) i64 {
        return if (self.use_cfg) 2 * @as(i64, n) else @as(i64, n);
    }

    /// `n_frames` (mtmd-helper-gen.cpp:4827 @1579b0254).
    fn nFrames(self: *const Music3) usize {
        return self.n_rows_dropped + self.cond_rows.items.len / self.base.nE();
    }

    /// `window_start` (mtmd-helper-gen.cpp:4831 @1579b0254).
    fn windowStart(k: usize) usize {
        return k * win_hop;
    }

    /// `decode_tokens` (mtmd-helper-gen.cpp:4835 @1579b0254).
    fn decodeTokens(self: *Music3, toks: [*]const llama.impl.llama_c.llama_token, n: i32, seq: llama.impl.llama_c.llama_seq_id, p: *llama.impl.llama_c.llama_pos) bool {
        const batch = llama.api.batch.llama_batch_ext_init(self.base.lctx);
        defer llama.api.batch.llama_batch_ext_free(batch);
        if (!batchSetTokens(batch, toks, n, p.*, seq)) {
            return false;
        }
        _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, n - 1, true);
        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return false;
        }
        p.* += n;
        return true;
    }

    /// `save_outputs` (mtmd-helper-gen.cpp:4851 @1579b0254): the context
    /// outputs belong to the last decode of any sequence (server slots), ours
    /// are kept right away; only the window that sample() reads,
    /// <|audio_end|> and the semantic codes.
    fn saveOutputs(self: *Music3, row: usize, idx: i32) void {
        const lg = if (row == 0) &self.logits_cond else &self.logits_uncond;
        const l = llama.api.context.llama_get_logits_ith(self.base.lctx, idx).?;
        assign(f32, lg, l + @as(usize, @intCast(tok_audio_end)), @intCast(tok_code0 + n_semantic - tok_audio_end));
        const h = llama.api.context.llama_get_embeddings_ith(self.base.lctx, idx).?;
        const n_embd = self.base.nE();
        const want = @as(usize, if (self.use_cfg) 2 else 1) * n_embd;
        const old = self.h_rows.items.len;
        self.h_rows.resize(std.heap.c_allocator, want) catch oom();
        if (want > old) @memset(self.h_rows.items[old..], 0.0);
        @memcpy(self.h_rows.items[row * n_embd ..][0..n_embd], h[0..n_embd]);
    }

    /// `decode_embd` (mtmd-helper-gen.cpp:4861 @1579b0254): feeds the next
    /// backbone input row to both sequences.
    fn decodeEmbd(self: *Music3, embd: [*]const f32) bool {
        const batch = llama.api.batch.llama_batch_ext_init(self.base.lctx);
        defer llama.api.batch.llama_batch_ext_free(batch);
        const n_seq: usize = if (self.use_cfg) 2 else 1;
        const seqs = [2]llama.impl.llama_c.llama_seq_id{ self.seq_id, self.seq_uncond };
        for (0..n_seq) |i| {
            const row: llama.impl.llama_c.struct_llama_embd = .{ .data = embd, .n_rows = 1, .n_embd = self.base.nE() };
            const idx = llama.api.batch.llama_batch_ext_add_embd(batch, seqs[i], row);
            if (idx < 0) {
                mod.helper.logErr("mtmd_helper_gen_audio: failed to add a row to the batch (error %d)\n", .{idx});
                return false;
            }
            _ = llama.api.batch.llama_batch_ext_set_pos(batch, idx, &self.pos);
            _ = llama.api.batch.llama_batch_ext_set_output_logits(batch, idx, true);
        }
        if (llama.api.context.llama_process(self.base.lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: decode failed\n", .{});
            return false;
        }
        self.pos += 1;
        for (0..n_seq) |i| self.saveOutputs(i, @intCast(i));
        return true;
    }

    /// `std::greater<std::pair<float, size_t>>`.
    fn candGreater(_: void, a: Cand, b: Cand) bool {
        return a[0] > b[0] or (!(b[0] > a[0]) and a[1] > b[1]);
    }

    /// `sample` (mtmd-helper-gen.cpp:4887 @1579b0254): a semantic code or
    /// <|audio_end|> -- guidance on the top-k of the cond logits, then top-k
    /// sampling (SemanticGenerationStep). `std::nth_element` only picks the
    /// k-th value and the set above it, and the guided candidates are
    /// totally ordered by (value, index), so neither depends on libc++'s
    /// permutation.
    fn sample(self: *Music3) llama.impl.llama_c.llama_token {
        const n = self.logits_cond.items.len;
        var cand: std.ArrayList(Cand) = .empty;
        defer cand.deinit(std.heap.c_allocator);
        cand.ensureTotalCapacity(std.heap.c_allocator, n) catch oom();
        for (0..n) |i| {
            const t: llama.impl.llama_c.llama_token = tok_audio_end + @as(llama.impl.llama_c.llama_token, @intCast(i));
            if (t == tok_audio_end or t >= tok_code0) {
                cand.appendAssumeCapacity(.{ self.logits_cond.items[i], i });
            }
        }
        const k = @min(cand.items.len, @as(usize, top_k));
        const sorted = std.heap.c_allocator.dupe(Cand, cand.items) catch oom();
        defer std.heap.c_allocator.free(sorted);
        std.mem.sort(Cand, sorted, {}, candGreater);
        const thr = sorted[k - 1][0];

        var guided: std.ArrayList(Cand) = .empty;
        defer guided.deinit(std.heap.c_allocator);
        for (cand.items) |c| {
            if (c[0] >= thr) {
                const u = if (self.use_cfg) self.logits_uncond.items[c[1]] else c[0];
                guided.append(std.heap.c_allocator, .{ @mulAdd(f32, c[0] - u, self.cfg_scale, u), c[1] }) catch oom();
            }
        }
        std.mem.sort(Cand, guided.items, {}, candGreater);
        if (self.temp <= 0.0) {
            return tok_audio_end + @as(llama.impl.llama_c.llama_token, @intCast(guided.items[0][1]));
        }
        // values below the k-th one are masked, ties stay
        const gthr = guided.items[@min(guided.items.len, @as(usize, top_k)) - 1][0];
        var p: std.ArrayList(f64) = .empty;
        defer p.deinit(std.heap.c_allocator);
        var sum: f64 = 0.0;
        for (guided.items) |g| {
            if (g[0] < gthr) {
                break;
            }
            p.append(std.heap.c_allocator, stdlib.libm.exp(@as(f64, g[0] - guided.items[0][0]) / @as(f64, self.temp))) catch oom();
            sum += p.items[p.items.len - 1];
        }
        var u = stdlib.libcxx.uniformReal(f64, &self.rng, 0.0, sum);
        for (p.items, 0..) |pi, i| {
            u -= pi;
            if (u <= 0.0) {
                return tok_audio_end + @as(llama.impl.llama_c.llama_token, @intCast(guided.items[i][1]));
            }
        }
        return tok_audio_end + @as(llama.impl.llama_c.llama_token, @intCast(guided.items[p.items.len - 1][1]));
    }

    /// `gen_frame` (mtmd-helper-gen.cpp:4934 @1579b0254): one frame --
    /// semantic code, depth decoder, condition row, then the next backbone
    /// input.
    fn genFrame(self: *Music3) bool {
        const tok = self.sample();
        if (tok == tok_audio_end) {
            self.done = true;
            return true;
        }

        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_code;
        inp.code0 = tok - tok_code0;
        inp.feats = self.h_rows.items.ptr;
        inp.n_feats = self.h_rows.items.len;
        inp.cfg_scale = if (self.use_cfg) self.cfg_scale else 1.0;
        inp.temp = self.temp;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0 or out.n_feats != self.base.nE()) {
            mod.helper.logErr("mtmd_helper_gen_audio: depth decoder failed\n", .{});
            return false;
        }
        const first = self.n_gen == 0;
        self.n_gen += 1;
        if (!first) {
            self.cond_rows.appendSlice(std.heap.c_allocator, out.feats.?[0..out.n_feats]) catch oom();
            if (self.nFrames() >= max_audio_frames) {
                self.done = true;
                return true;
            }
        }
        if (self.nPosNeeded(self.pos + 1) > @as(i64, llama.api.context.llama_n_ctx_seq(self.base.lctx))) {
            mod.helper.logWrn("mtmd_helper_gen_audio: the context is full, the song ends at %zu frames\n", .{self.nFrames()});
            self.done = true;
            return true;
        }
        return self.decodeEmbd(out.embd.?);
    }

    /// `run_window` (mtmd-helper-gen.cpp:4969 @1579b0254): flow matching and
    /// vocoder of one window, then the crop of the reference.
    fn runWindow(self: *Music3, last: bool) bool {
        const n_embd = self.base.nE();
        const s = windowStart(self.n_win_done);
        const e = @min(s + win_frames, self.nFrames());
        var inp = mod.mtmd.mtmd_gen_inp_default(self.base.mctx);
        inp.type = .gen_wav;
        inp.feats = self.cond_rows.items.ptr + (s - self.n_rows_dropped) * n_embd;
        inp.n_feats = (e - s) * n_embd;
        inp.n_steps = self.flow_steps;
        var out = std.mem.zeroes(mod.mtmd.GenOut);
        if (mod.mtmd.mtmd_gen_audio_process(self.base.mctx, self.base.gen_state, &inp, &out) != 0) {
            mod.helper.logErr("mtmd_helper_gen_audio: flow matching failed\n", .{});
            return false;
        }
        const n_ch: usize = @intCast(self.base.info.n_channels);
        const n = out.n_samples / n_ch;
        const left: usize = if (self.n_win_done == 0) 0 else crop_left * hop_samples;
        const right: usize = if (last) 0 else crop_right * hop_samples;
        if (n < left + right) {
            mod.helper.logErr("mtmd_helper_gen_audio: window is too short\n", .{});
            return false;
        }
        self.audio_pcm.appendSlice(std.heap.c_allocator, out.audio.?[left * n_ch .. (n - right) * n_ch]) catch oom();
        self.n_win_done += 1;
        // the rows before the next window are not needed anymore
        const n_drop = @min(windowStart(self.n_win_done), self.nFrames()) - self.n_rows_dropped;
        self.cond_rows.replaceRangeAssumeCapacity(0, n_drop * n_embd, &.{});
        self.n_rows_dropped += n_drop;
        return true;
    }
};

/// The C++'s `mtmd_gen_audio_pipeline` hierarchy, one arm a subclass.
const Pipeline = union(enum) {
    qwen3tts: Qwen3tts,
    pockettts: Pockettts,
    soprano: Soprano,
    lfm3a: Lfm3a,
    chatterbox: Chatterbox,
    drama3: Drama3,
    fish_s2: FishS2,
    zonos3: Zonos3,
    kokoro: Kokoro,
    tiny_voca: TinyVoca,
    voxcpm2: Voxcpm2,
    moshi: Moshi,
    yue2: Yue2,
    minimax_music3: Music3,

    fn deinit(self: *Pipeline) void {
        switch (self.*) {
            inline else => |*p| p.deinit(),
        }
    }

    /// The virtual methods of `mtmd_gen_audio_pipeline` (mtmd-helper-gen.cpp:106
    /// @1579b0254) with a default body: a pipeline overrides one by declaring
    /// a `pub fn` of the same name over `*const Self` (`@hasDecl` sees only
    /// pub declarations), else the base class's default runs.
    fn virt(self: *const Pipeline, comptime name: []const u8, comptime default: anytype) @TypeOf(default) {
        return switch (self.*) {
            inline else => |*q| if (@hasDecl(@TypeOf(q.*), name)) @field(@TypeOf(q.*), name)(q) else default,
        };
    }

    /// `check_context` (mtmd-helper-gen.cpp:114 @1579b0254): false if the
    /// backbone context cannot run the pipeline.
    fn checkContext(self: *const Pipeline) bool {
        return self.virt("checkContext", true);
    }

    /// `max_frames` (mtmd-helper-gen.cpp:116 @1579b0254).
    fn maxFrames(self: *const Pipeline) i32 {
        return self.virt("maxFrames", @as(i32, 512));
    }

    /// `supports_continue` (mtmd-helper-gen.cpp:129 @1579b0254).
    fn supportsContinue(self: *const Pipeline) bool {
        return self.virt("supportsContinue", false);
    }

    /// `supports_delivery` (mtmd-helper-gen.cpp:131 @1579b0254).
    fn supportsDelivery(self: *const Pipeline) bool {
        return self.virt("supportsDelivery", false);
    }

    /// `supports_speed` (mtmd-helper-gen.cpp:133 @1579b0254): the base's
    /// default is `supports_delivery()`.
    fn supportsSpeed(self: *const Pipeline) bool {
        return switch (self.*) {
            inline else => |*q| if (@hasDecl(@TypeOf(q.*), "supportsSpeed")) @TypeOf(q.*).supportsSpeed(q) else self.supportsDelivery(),
        };
    }

    /// `supports_cfg` (mtmd-helper-gen.cpp:135 @1579b0254).
    fn supportsCfg(self: *const Pipeline) bool {
        return self.virt("supportsCfg", false);
    }

    /// `supports_flow_steps` (mtmd-helper-gen.cpp:137 @1579b0254).
    fn supportsFlowSteps(self: *const Pipeline) bool {
        return self.virt("supportsFlowSteps", false);
    }

    /// `next_is_text` (mtmd-helper-gen.cpp:138 @1579b0254).
    fn nextIsText(self: *const Pipeline) bool {
        return self.virt("nextIsText", false);
    }
};

/// Ports `mtmd_helper_gen_audio` (mtmd-helper-gen.cpp:5626 @1579b0254).
pub const GenAudio = struct {
    lctx: ?*llama.impl.llama_c.struct_llama_context = null,
    pipeline: ?Pipeline = null,
};

/// Ports `make_pipeline` (mtmd-helper-gen.cpp:5591 @1579b0254).
fn makePipeline(lctx: ?*llama.impl.llama_c.struct_llama_context, mctx: *mod.mtmd.Context) ?Pipeline {
    return switch (mod.mtmd.mtmd_gen_audio_get_info(mctx).type) {
        .qwen3tts => .{ .qwen3tts = .{ .base = Base.init(lctx, mctx) } },
        .pockettts => .{ .pockettts = .{ .base = Base.init(lctx, mctx) } },
        .soprano => .{ .soprano = .{ .base = Base.init(lctx, mctx) } },
        .lfm3a => .{ .lfm3a = .{ .base = Base.init(lctx, mctx) } },
        .chatterbox => .{ .chatterbox = .{ .base = Base.init(lctx, mctx) } },
        .drama3 => .{ .drama3 = .{ .base = Base.init(lctx, mctx) } },
        .kokoro => .{ .kokoro = .{ .base = Base.init(lctx, mctx) } },
        .tiny_voca => .{ .tiny_voca = .{ .base = Base.init(lctx, mctx) } },
        .moshi => .{ .moshi = .{ .base = Base.init(lctx, mctx) } },
        .voxcpm2 => .{ .voxcpm2 = .{ .base = Base.init(lctx, mctx) } },
        .yue2 => .{ .yue2 = .{ .base = Base.init(lctx, mctx) } },
        .minimax_music3 => .{ .minimax_music3 = .{ .base = Base.init(lctx, mctx) } },
        .fish_s2 => .{ .fish_s2 = .{ .d = .{ .base = Base.init(lctx, mctx), .fish = true } } },
        .zonos3 => .{ .zonos3 = .{ .base = Base.init(lctx, mctx) } },
        else => null,
    };
}

/// Ports `mtmd_helper_gen_audio_init` (mtmd-helper-gen.cpp:5631 @1579b0254):
/// null if the context cannot run the pipeline of the model (e.g. a context
/// too small).
pub fn mtmd_helper_gen_audio_init(lctx: ?*llama.impl.llama_c.struct_llama_context, mctx: *mod.mtmd.Context) callconv(.c) ?*GenAudio {
    const ctx = std.heap.c_allocator.create(GenAudio) catch oom();
    ctx.* = .{ .lctx = lctx, .pipeline = makePipeline(lctx, mctx) };
    if (ctx.pipeline) |*p| {
        if (!p.checkContext()) {
            mtmd_helper_gen_audio_free(ctx);
            return null;
        }
    }
    return ctx;
}

/// Ports `mtmd_helper_gen_audio_free` (mtmd-helper-gen.cpp:5642 @1579b0254).
pub fn mtmd_helper_gen_audio_free(ctx: ?*GenAudio) callconv(.c) void {
    const x = ctx orelse return;
    if (x.pipeline) |*p| p.deinit();
    std.heap.c_allocator.destroy(x);
}

/// Ports `mtmd_helper_gen_audio_max_frames` (mtmd-helper-gen.cpp:5646
/// @1579b0254): the frame limit for a caller that has none of its own (e.g.
/// no `-n`); 0 = `step_gen()` stops by itself.
///
/// Parameters: `ctx` may be null.
/// Return: the limit, 0 without a pipeline.
pub fn mtmd_helper_gen_audio_max_frames(ctx: ?*const GenAudio) callconv(.c) i32 {
    const x = ctx orelse return 0;
    return if (x.pipeline) |*p| p.maxFrames() else 0;
}

/// Ports `mtmd_helper_gen_audio_reset` (mtmd-helper-gen.cpp:5650 @1579b0254).
pub fn mtmd_helper_gen_audio_reset(ctx: ?*GenAudio) callconv(.c) void {
    const x = ctx orelse return;
    if (x.pipeline) |*p| switch (p.*) {
        inline else => |*q| q.reset(),
    };
}

/// Ports `mtmd_helper_gen_audio_inp_default` (mtmd-helper-gen.cpp:5656 @1579b0254).
pub fn mtmd_helper_gen_audio_inp_default() callconv(.c) Inp {
    var inp = std.mem.zeroes(Inp);
    inp.top_k = 50;
    inp.top_p = 1.0;
    inp.temp = -1.0; // model default
    inp.seed = std.math.maxInt(u32); // random
    inp.speed = 1.0;
    inp.loudness = 0.0;
    inp.cfg_scale = 0.0; // model default
    inp.flow_steps = 0; // model default
    inp.out_type = .wav;
    return inp;
}

/// Ports `mtmd_helper_gen_audio_set_input` (mtmd-helper-gen.cpp:5670
/// @1579b0254): 0 on success, 2 if the input is invalid for the model
/// (e.g. unsupported speed or loudness), 1 on other errors.
pub fn mtmd_helper_gen_audio_set_input(ctx: *GenAudio, inp: *const Inp) callconv(.c) i32 {
    const p = if (ctx.pipeline) |*p| p else {
        mod.helper.logErr("mtmd_helper_gen_audio: unsupported or missing gen-audio pipeline\n", .{});
        return 1;
    };
    if (inp.n_past > 0 and !p.supportsContinue()) {
        mod.helper.logErr("mtmd_helper_gen_audio: the pipeline cannot continue a sequence\n", .{});
        return 1;
    }
    if (!std.math.isFinite(inp.speed) or inp.speed <= 0.0 or !std.math.isFinite(inp.loudness) or inp.loudness > 0.0) {
        mod.helper.logErr("mtmd_helper_gen_audio: speed must be > 0 and loudness < 0 LUFS (0 = model default)\n", .{});
        return 2;
    }
    if (inp.speed != 1.0 and !p.supportsSpeed()) {
        mod.helper.logErr("mtmd_helper_gen_audio: the model does not support speed\n", .{});
        return 2;
    }
    if (inp.loudness != 0.0 and !p.supportsDelivery()) {
        mod.helper.logErr("mtmd_helper_gen_audio: the model does not support loudness\n", .{});
        return 2;
    }
    if (!std.math.isFinite(inp.cfg_scale) or inp.cfg_scale < 0.0) {
        mod.helper.logErr("mtmd_helper_gen_audio: cfg_scale must be > 0 (0 = model default)\n", .{});
        return 2;
    }
    if (inp.cfg_scale != 0.0 and !p.supportsCfg()) {
        mod.helper.logErr("mtmd_helper_gen_audio: the model does not support cfg_scale\n", .{});
        return 2;
    }
    if (inp.flow_steps < 0 or inp.flow_steps > 1024) {
        mod.helper.logErr("mtmd_helper_gen_audio: flow_steps must be in [1, 1024] (0 = model default)\n", .{});
        return 2;
    }
    if (inp.flow_steps != 0 and !p.supportsFlowSteps()) {
        mod.helper.logErr("mtmd_helper_gen_audio: the model does not support flow_steps\n", .{});
        return 2;
    }
    return switch (p.*) {
        .fish_s2 => |*q| blk: {
            q.d.base.logit_bias.clearRetainingCapacity();
            break :blk q.setInput(inp);
        },
        inline else => |*q| blk: {
            q.base.logit_bias.clearRetainingCapacity();
            break :blk q.setInput(inp);
        },
    };
}

/// Ports `mtmd_helper_gen_audio_step_prompt` (mtmd-helper-gen.cpp:5711
/// @1579b0254): at most `n_batch` prompt tokens, `n_batch` not above
/// `llama_n_batch()`; >0 prompt tokens remaining, 0 done, <0 an error.
/// A pipeline with its own `stepPrompt` runs it, the others (qwen3tts,
/// pocket-tts) share `Base.stepPrompt`.
pub fn mtmd_helper_gen_audio_step_prompt(ctx: *GenAudio, n_batch: i32) callconv(.c) i32 {
    const p = if (ctx.pipeline) |*p| p else return -1;
    // the context may use a smaller n_batch than requested (e.g. clamped to n_ctx), llama_process() would fail above it
    const ctx_n_batch = llama.api.context.llama_n_batch(ctx.lctx);
    if (n_batch <= 0 or @as(u32, @bitCast(n_batch)) > ctx_n_batch) {
        mod.helper.logErr("mtmd_helper_gen_audio: n_batch must be in [1, %u], got %d\n", .{ ctx_n_batch, n_batch });
        return -1;
    }
    return switch (p.*) {
        .qwen3tts => |*q| q.base.stepPrompt(&q.prompt, &q.pos, n_batch),
        .pockettts => |*q| q.base.stepPrompt(&q.prompt, &q.pos, n_batch),
        inline else => |*q| q.stepPrompt(n_batch),
    };
}

/// Ports `mtmd_helper_gen_audio_next_is_text` (mtmd-helper-gen.cpp:5723 @1579b0254).
pub fn mtmd_helper_gen_audio_next_is_text(ctx: *GenAudio) callconv(.c) bool {
    const p = if (ctx.pipeline) |*p| p else return false;
    return p.nextIsText();
}

/// Ports `mtmd_helper_gen_audio_get_logit_bias` (mtmd-helper-gen.cpp:5727 @1579b0254).
pub fn mtmd_helper_gen_audio_get_logit_bias(ctx: *GenAudio, n_bias: *usize) callconv(.c) ?[*]const llama.impl.llama_c.llama_logit_bias {
    const p = if (ctx.pipeline) |*p| p else {
        n_bias.* = 0;
        return null;
    };
    const items = switch (p.*) {
        .fish_s2 => |*q| q.d.base.logit_bias.items,
        inline else => |*q| q.base.logit_bias.items,
    };
    n_bias.* = items.len;
    return if (items.len != 0) items.ptr else null;
}

/// Ports `mtmd_helper_audio_stream_get_logit_bias` (mtmd-helper-gen.cpp:5732 @1579b0254):
/// the bias for the text a caller samples while it transcribes an audio stream
/// opened with a prompt. Writes up to `n_max` entries to `out`.
pub fn mtmd_helper_audio_stream_get_logit_bias(mctx: *const mod.mtmd.Context, model: ?*const llama.impl.llama_c.struct_llama_model, out: ?[*]llama.impl.llama_c.llama_logit_bias, n_max: i32) callconv(.c) i32 {
    var bias: [6]llama.impl.llama_c.llama_logit_bias = undefined;
    var n: usize = 0;
    if (mod.mtmd.mtmd_gen_audio_get_info(mctx).type == .lfm3a) {
        // LFM3-Audio live ASR: only <|text_end|> ends the text of a chunk, the stream adds the final <|mixed_end|>
        const vocab = llama.api.model.llama_model_get_vocab(model);
        for ([_][]const u8{ "<|mixed_end|>", "<|mixed_start|>", "<|audio_start|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>" }) |piece| {
            const tok = findSpecialToken(vocab, piece);
            if (tok != token_null) {
                bias[n] = .{ .token = tok, .bias = -std.math.inf(f32) };
                n += 1;
            }
        }
    }
    var i: i32 = 0;
    while (i < n_max and i < @as(i32, @intCast(n))) : (i += 1) out.?[@intCast(i)] = bias[@intCast(i)];
    return @intCast(n);
}

/// Ports `mtmd_helper_gen_audio_step_gen` (mtmd-helper-gen.cpp:5751
/// @1579b0254).
pub fn mtmd_helper_gen_audio_step_gen(ctx: *GenAudio, sampled: llama.impl.llama_c.llama_token, h_state_in: ?[*]const f32, h_state_out: *?[*]const f32, out_stop: ?*bool) callconv(.c) i32 {
    const p = if (ctx.pipeline) |*p| p else return 1;
    var stop = false;
    const ret = switch (p.*) {
        .qwen3tts => |*q| q.stepGen(sampled, h_state_in, h_state_out, &stop),
        .pockettts => |*q| q.stepGen(h_state_in, h_state_out, &stop),
        .soprano => |*q| q.stepGen(sampled, h_state_in, h_state_out, &stop),
        .lfm3a => |*q| q.stepGen(sampled, h_state_in, h_state_out, &stop),
        .chatterbox => |*q| q.stepGen(sampled, h_state_out, &stop),
        .drama3 => |*q| q.stepGen(h_state_out, &stop),
        .fish_s2 => |*q| q.stepGen(h_state_out, &stop),
        .zonos3 => |*q| q.stepGen(h_state_out, &stop),
        .kokoro => |*q| q.stepGen(h_state_out, &stop),
        .tiny_voca => |*q| q.stepGen(h_state_out, &stop),
        .voxcpm2 => |*q| q.stepGen(sampled, h_state_in, h_state_out, &stop),
        .moshi => |*q| q.stepGen(sampled, h_state_in, h_state_out, &stop),
        .yue2 => |*q| q.stepGen(sampled, h_state_in, h_state_out, &stop),
        .minimax_music3 => |*q| q.stepGen(sampled, h_state_in, h_state_out, &stop),
    };
    if (out_stop) |s| s.* = stop;
    return ret;
}

/// Ports `mtmd_helper_gen_audio_get_output` (mtmd-helper-gen.cpp:5765
/// @1579b0254).
pub fn mtmd_helper_gen_audio_get_output(ctx: *GenAudio, out_sample_rate: *i32, out_data: *?[*]const u8, out_data_len: *usize, out_n_samples: ?*i64) callconv(.c) i32 {
    const p = if (ctx.pipeline) |*p| p else return 1;
    return switch (p.*) {
        inline else => |*q| q.getOutput(out_sample_rate, out_data, out_data_len, out_n_samples),
    };
}

/// Ports `mtmd_helper_gen_audio_flush` (mtmd-helper-gen.cpp:5773 @1579b0254): forces any
/// buffered codes through code2wav now, regardless of `window_frames`.
pub fn mtmd_helper_gen_audio_flush(ctx: *GenAudio) callconv(.c) i32 {
    const p = if (ctx.pipeline) |*p| p else return 1;
    return switch (p.*) {
        inline else => |*q| q.flush(),
    };
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "prepare_text normalizes as the reference does" {
    const t = Pockettts.prepareText("\n hello;\rworld \n", false);
    defer std.heap.c_allocator.free(t);
    try std.testing.expectEqualStrings("Hello, world.", t);
    const p = Pockettts.prepareText("hi there", true);
    defer std.heap.c_allocator.free(p);
    try std.testing.expectEqualStrings("        Hi there.", p);
    const e = Pockettts.prepareText("   ", false);
    defer std.heap.c_allocator.free(e);
    try std.testing.expectEqual(@as(usize, 0), e.len);
}

test "split_on keeps punctuation with its sentence" {
    var out = Pockettts.splitOn(&.{ 1, 9, 9, 2, 3, 9 }, &.{9});
    defer freeLists(&out);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqualSlices(llama.impl.llama_c.llama_token, &.{ 1, 9, 9 }, out.items[0].items);
    try std.testing.expectEqualSlices(llama.impl.llama_c.llama_token, &.{ 2, 3, 9 }, out.items[1].items);
}

test "write_wav16 clamps as std::min and std::max do" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.heap.c_allocator);
    try std.testing.expect(writeWav16(&buf, &.{ 2.0, -2.0, std.math.nan(f32), 0.5 }, 24000, 1));
    try std.testing.expectEqual(@as(usize, 44 + 8), buf.items.len);
    const s = std.mem.bytesAsSlice(i16, buf.items[44..]);
    try std.testing.expectEqual(@as(i16, 32767), s[0]);
    try std.testing.expectEqual(@as(i16, -32767), s[1]);
    try std.testing.expectEqual(@as(i16, 32767), s[2]); // NaN: std::min(1, NaN) is 1
    try std.testing.expectEqual(@as(i16, 16384), s[3]); // std::lround: half away from zero
}
