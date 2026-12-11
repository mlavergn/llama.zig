//! `llama-tts`: speak a prompt through a backbone model and an mmproj that
//! generates audio.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/tools/tts/tts.cpp` at v1.1.1 (`1579b0254`). Each
//! declaration names the C++ it replaces and the line it began at.
//!
//! The C++ holds the mtmd context, the speaker bitmap and the generation
//! helper in RAII wrappers declared in that order after `llama_init`; the
//! `defer`s below free them in the reverse order the destructors run.

const std = @import("std");
const mtmd = @import("mtmd");
const llama = @import("llama");
const stdlib = @import("stdlib");
const tools_common = @import("tools_common");
const common_chat = @import("common_chat");

/// Ports `tts_timings` (tts.cpp:20 @1579b0254): a progress line every two
/// seconds.
const Timings = struct {
    t_start_us: i64,
    t_last_us: i64,

    fn init() Timings {
        const t = llama.impl.llama_c.ggml_time_us();
        return .{ .t_start_us = t, .t_last_us = t };
    }

    /// `report` (tts.cpp:24 @1579b0254), a member of `tts_timings`.
    fn report(self: *Timings, n_frames: c_int) void {
        const t_now_us = llama.impl.llama_c.ggml_time_us();
        if (t_now_us - self.t_last_us < 2000000) return;
        self.t_last_us = t_now_us;
        const t_elapsed_s = @as(f64, @floatFromInt(t_now_us - self.t_start_us)) / 1e6;
        const fps = if (t_elapsed_s > 0) @as(f64, @floatFromInt(n_frames)) / t_elapsed_s else 0.0;
        tools_common.log.inf("frames generated: %d, speed: %.2f frames/s\n", .{ n_frames, fps });
    }
};

/// Ports `print_usage` (tts.cpp:36 @1579b0254).
fn printUsage(argv: []const [:0]const u8) void {
    tools_common.log.out("\nexample usage:\n", .{});
    tools_common.log.out("\n    %s -m backbone.gguf -mm mmproj.gguf -p \"text to speak\" -o output.wav", .{argv[0].ptr});
    tools_common.log.out("\n    %s -hf user/model -p \"text to speak\" -o output.wav\n", .{argv[0].ptr});
    tools_common.log.out("\nnote: --tts-lang, --tts-voice and --tts-speaker-file may not be supported in all models", .{});
    tools_common.log.out("\n      use -n to limit the output length", .{});
    tools_common.log.out("\n      see docs/multimodal/tts.md for per-model usage notes", .{});
    tools_common.log.out("\n\n", .{});
}

fn run(init: std.process.Init, a: std.mem.Allocator, argv: []const [:0]const u8) !u8 {
    var params = try tools_common.params.Params.init(a);

    tools_common.common.init();

    if (!try tools_common.arg.parse(argv, &params, .tts, printUsage)) return 1;

    mtmd.helper.mtmd_helper_log_set(tools_common.common.defaultLogCallback, null);

    if (params.prompt.len == 0) {
        tools_common.log.err("no prompt provided, use -p \"text\"\n", .{});
        return 1;
    }
    if (params.mmproj.path.len == 0) {
        tools_common.log.err("no mmproj provided, use --mmproj\n", .{});
        return 1;
    }

    // important: keep this file as generic as possible
    //            model-specific logic should be in mtmd-helper-gen or mtmd API

    // always enable embd, so that we can pass hidden states to the audio generation helper
    params.embedding = true;

    llama.api.llama.llama_backend_init();
    llama.api.llama.llama_numa_init(params.numa);

    //
    // load backbone model and mmproj
    //

    var llama_init = try tools_common.init.initFromParams(init.gpa, &params, false);
    defer llama_init.deinit();
    const model = llama_init.model;
    const lctx = llama_init.context;
    const smpl = llama_init.sampler(0);
    if (model == null or lctx == null) {
        tools_common.log.err("failed to init model/context\n", .{});
        return 1;
    }

    const mmproj_path = try a.dupeSentinel(u8, params.mmproj.path, 0);
    var mtmd_params = mtmd.mtmd.mtmd_context_params_default();
    mtmd_params.use_gpu = params.mmproj_use_gpu;
    mtmd_params.device = params.mmproj_device;
    mtmd_params.n_threads = params.cpuparams.n_threads;
    const mctx = mtmd.mtmd.mtmd_init_from_file(mmproj_path.ptr, model, mtmd_params) orelse {
        tools_common.log.err("failed to load mmproj %s\n", .{mmproj_path.ptr});
        return 1;
    };
    defer mtmd.mtmd.mtmd_free(mctx);
    if (mtmd.mtmd.mtmd_gen_audio_get_info(mctx).type == mtmd.mtmd.GenAudioType.none) {
        tools_common.log.err("mmproj does not support audio generation\n", .{});
        return 1;
    }

    //
    // stage 0: process speaker reference file, if any
    //

    var speaker_bitmap: ?*mtmd.mtmd.Bitmap = null;
    defer if (speaker_bitmap) |bm| mtmd.mtmd.mtmd_bitmap_free(bm);
    if (params.tts_speaker_file.len != 0) {
        const speaker_file = try a.dupeSentinel(u8, params.tts_speaker_file, 0);
        const wrapper = mtmd.helper.mtmd_helper_bitmap_init_from_file(mctx, speaker_file.ptr, false, mtmd.helper.mtmd_helper_init_opt_default());
        if (wrapper.bitmap == null) {
            tools_common.log.err("failed to load speaker file %s\n", .{speaker_file.ptr});
            return 1;
        }
        speaker_bitmap = wrapper.bitmap;
    }

    // a model with predefined voices needs one, the first by default; other models name the voice in the prompt
    if (mtmd.mtmd.mtmd_gen_audio_get_info(mctx).n_voices > 0 and (params.tts_voice.len != 0 or speaker_bitmap == null)) {
        if (speaker_bitmap != null) {
            tools_common.log.err("--tts-voice and --tts-speaker-file cannot be used together\n", .{});
            return 1;
        }
        if (params.tts_voice.len == 0) {
            params.tts_voice = std.mem.span(mtmd.mtmd.mtmd_gen_audio_voice_name(mctx, 0).?);
            tools_common.log.wrn("no --tts-voice given, speaking with \"%s\"\n", .{mtmd.mtmd.mtmd_gen_audio_voice_name(mctx, 0)});
        }
        const voice_name = try a.dupeSentinel(u8, params.tts_voice, 0);
        speaker_bitmap = mtmd.mtmd.mtmd_gen_audio_get_voice(mctx, voice_name.ptr);
        if (speaker_bitmap == null) {
            tools_common.log.err("unknown voice \"%s\", the model has:", .{voice_name.ptr});
            var i: i32 = 0;
            while (true) : (i += 1) {
                const name = mtmd.mtmd.mtmd_gen_audio_voice_name(mctx, i);
                if (name == null) break;
                tools_common.log.out(" %s", .{name});
            }
            tools_common.log.out("\n", .{});
            return 1;
        }
    }

    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    var info = try common_chat.templates.modelInfo(a, @ptrCast(model.?));
    var tmpls = try common_chat.templates.init(a, &info, "", "", "");
    const G2p = struct {
        /// The `[&](const std::string & word)` lambda: the word's
        /// pronunciation by the mmproj's letter-to-sound model, empty when
        /// it has none.
        fn call(ctx: ?*anyopaque, ga: std.mem.Allocator, word: []const u8) common_chat.exception.Error![]const u8 {
            var buf: [512]u8 = undefined;
            const word_z = try ga.dupeSentinel(u8, word, 0);
            if (mtmd.mtmd.mtmd_gen_audio_g2p(@ptrCast(@alignCast(ctx.?)), word_z.ptr, &buf, buf.len) > 0) {
                return ga.dupe(u8, std.mem.sliceTo(&buf, 0));
            }
            return "";
        }
    };
    const g2p: common_chat.tts_norm.G2p = .{ .ctx = mctx, .func = G2p.call };
    var prompt_str = common_chat.templates.getTtsPrompt(a, &tmpls, params.prompt, params.tts_lang, params.tts_voice, g2p) catch |e| {
        const what = common_chat.exception.what(e);
        tools_common.log.err("failed to prepare the text to speak: %.*s\n", .{ @as(c_int, @intCast(what.len)), what.ptr });
        return 1;
    };
    if (prompt_str.len == 0) prompt_str = params.prompt;

    // `gen.valid()`: the helper is null when the context cannot run it
    const gen = mtmd.helper_gen.mtmd_helper_gen_audio_init(lctx, mctx) orelse {
        tools_common.log.err("the context cannot run the audio generation of this model\n", .{});
        return 1;
    };
    defer mtmd.helper_gen.mtmd_helper_gen_audio_free(gen);
    const prompt = try a.dupeSentinel(u8, prompt_str, 0);
    const lang = try a.dupeSentinel(u8, params.tts_lang, 0);
    var inp = mtmd.helper_gen.mtmd_helper_gen_audio_inp_default();
    inp.seq_id = 0;
    inp.prompt = prompt.ptr;
    inp.prompt_len = prompt.len;
    inp.speaker_ref = speaker_bitmap;
    const speaker_text = try a.dupeSentinel(u8, params.tts_speaker_text, 0);
    inp.speaker_ref_text = if (params.tts_speaker_text.len == 0) null else speaker_text.ptr;
    inp.lang = lang.ptr;
    inp.top_k = params.sampling.top_k;
    inp.top_p = params.sampling.top_p;
    inp.seed = params.sampling.seed;
    // without --temp the audio frames keep the model default, not the CLI default
    if ((params.sampling.user_sampling_config & tools_common.params.SamplingConfig.temp) != 0) {
        inp.temp = params.sampling.temp;
    }

    //
    // stage 1: process prompt via backbone model, generate semantic representation
    //

    if (mtmd.helper_gen.mtmd_helper_gen_audio_set_input(gen, &inp) != 0) {
        tools_common.log.err("set_input failed\n", .{});
        return 1;
    }

    const t_prompt_start_us = llama.impl.llama_c.ggml_time_us();

    while (true) {
        const ret = mtmd.helper_gen.mtmd_helper_gen_audio_step_prompt(gen, @bitCast(llama.api.context.llama_n_batch(lctx)));
        if (ret < 0) {
            tools_common.log.err("prompt processing failed\n", .{});
            return 1;
        }
        if (ret == 0) break;
    }

    // note: some pipelines ignore this token and use the hidden state instead
    const Sample = struct {
        fn semanticCode(s: ?*tools_common.sampling.Sampler, ctx: ?*llama.impl.llama_c.llama_context) !llama.impl.llama_c.llama_token {
            const t = try s.?.sample(ctx, -1, false);
            s.?.accept(t, true);
            return t;
        }
    };

    // `max_frames`: the caller's limit if > 0, else the limit of the model
    const n_model = mtmd.helper_gen.mtmd_helper_gen_audio_max_frames(gen);
    const max_new: c_int = if (params.n_predict > 0) params.n_predict else if (n_model > 0) n_model else std.math.maxInt(i32);
    var n_frames: c_int = 0;
    var sampled = try Sample.semanticCode(smpl, lctx);
    var h_state: ?[*]const f32 = llama.api.context.llama_get_embeddings_ith(lctx, -1).?;

    var timings = Timings.init();
    const t_gen_start_us = llama.impl.llama_c.ggml_time_us();

    var stop = false;
    while (!stop and n_frames < max_new) {
        var h_next: [*c]const f32 = null;

        // stage 2+3: semantic --> acoustic details --> audio waveform
        //            step_gen() runs both stages and returns new h_state for next step
        if (mtmd.helper_gen.mtmd_helper_gen_audio_step_gen(gen, sampled, h_state, &h_next, &stop) != 0) {
            tools_common.log.err("step_gen failed at frame %d\n", .{n_frames});
            return 1;
        }
        if (h_next == null) break; // stopped without generating a frame

        n_frames += 1;
        h_state = h_next;
        sampled = try Sample.semanticCode(smpl, lctx);
        timings.report(n_frames);
    }
    const t_gen_s = @as(f64, @floatFromInt(llama.impl.llama_c.ggml_time_us() - t_gen_start_us)) / 1e6;

    var sample_rate: i32 = 0;
    var data: [*c]const u8 = null;
    var data_len: usize = 0;
    var n_samples: i64 = 0;
    const t_wav_start_us = llama.impl.llama_c.ggml_time_us();
    if (mtmd.helper_gen.mtmd_helper_gen_audio_get_output(gen, &sample_rate, &data, &data_len, &n_samples) != 0) {
        tools_common.log.err("get_output failed\n", .{});
        return 1;
    }
    const t_wav_s = @as(f64, @floatFromInt(llama.impl.llama_c.ggml_time_us() - t_wav_start_us)) / 1e6;

    tools_common.log.inf("generated %d frames, %zu bytes of WAV audio (%d Hz)\n", .{ n_frames, data_len, sample_rate });

    const t_prompt_s = @as(f64, @floatFromInt(t_gen_start_us - t_prompt_start_us)) / 1e6;
    const t_total_s = t_prompt_s + t_gen_s + t_wav_s;
    const audio_s = if (sample_rate > 0) @as(f64, @floatFromInt(n_samples)) / @as(f64, @floatFromInt(sample_rate)) else 0.0;
    tools_common.log.inf("timings: prompt eval %.2fs + generation %.2fs + vocoder %.2fs = total %.2fs\n", .{ t_prompt_s, t_gen_s, t_wav_s, t_total_s });
    tools_common.log.inf("         output audio = %.2fs (audio time = %.2fx process time)\n", .{ audio_s, if (t_total_s > 0) audio_s / t_total_s else 0.0 });
    const out_file = try a.dupeSentinel(u8, params.out_file, 0);
    var f = stdlib.file.Out.create(init.io, out_file) catch {
        tools_common.log.err("failed to open %s\n", .{out_file.ptr});
        return 1;
    };
    f.write(data[0..data_len]) catch {};
    f.close(init.io);
    tools_common.log.inf("wrote %s\n", .{out_file.ptr});

    llama.api.llama.llama_backend_free();
    return 0;
}

/// Ports `main` (tts.cpp:46 @1579b0254).
pub fn main(init: std.process.Init) !u8 {
    stdlib.stdio.bufferAsC();
    stdlib.env.set(init.environ_map);
    defer stdlib.stdio.flushAll();
    const arena = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(arena);
    return run(init, arena, argv);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
