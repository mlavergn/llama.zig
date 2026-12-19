//! The C layout of every ported header declaration: each struct's size,
//! alignment and field offsets, each enum constant and macro, as the
//! headers give them.
//!
//! **Generated, not hand-written**, by `testing/scripts/gen-header-golden`
//! from `llama.cpp` at `1579b0254`, on an LP64 target. Rerun it at a sync;
//! never edit this file.

const std = @import("std");
const mtmd = @import("mtmd");

fn expectLayout(comptime T: type, size: usize, alignment: usize, comptime offsets: []const struct { []const u8, usize, usize }) !void {
    try std.testing.expectEqual(size, @sizeOf(T));
    try std.testing.expectEqual(alignment, @alignOf(T));
    try std.testing.expectEqual(offsets.len, @typeInfo(T).@"struct".field_names.len);
    inline for (offsets) |f| {
        try std.testing.expectEqual(f[1], @offsetOf(T, f[0]));
        try std.testing.expectEqual(f[2], @sizeOf(@FieldType(T, f[0])));
    }
}

test "every ported header struct has the C layout" {
    try expectLayout(mtmd.mtmd.InputText, 24, 8, &.{ .{ "text", 0, 8 }, .{ "text_len", 8, 8 }, .{ "add_special", 16, 1 }, .{ "parse_special", 17, 1 } });
    try expectLayout(mtmd.mtmd.InputPart, 16, 8, &.{ .{ "text", 0, 8 }, .{ "bitmap", 8, 8 } });
    try expectLayout(mtmd.mtmd.ContextParams, 96, 8, &.{ .{ "use_gpu", 0, 1 }, .{ "device", 8, 8 }, .{ "print_timings", 16, 1 }, .{ "n_threads", 20, 4 }, .{ "image_marker", 24, 8 }, .{ "media_marker", 32, 8 }, .{ "flash_attn_type", 40, 4 }, .{ "warmup", 44, 1 }, .{ "image_min_tokens", 48, 4 }, .{ "image_max_tokens", 52, 4 }, .{ "cb_eval", 56, 8 }, .{ "cb_eval_user_data", 64, 8 }, .{ "batch_max_tokens", 72, 4 }, .{ "progress_callback", 80, 8 }, .{ "progress_callback_user_data", 88, 8 } });
    try expectLayout(mtmd.mtmd.DecoderPos, 16, 4, &.{ .{ "t", 0, 4 }, .{ "x", 4, 4 }, .{ "y", 8, 4 }, .{ "z", 12, 4 } });
    try expectLayout(mtmd.mtmd.Caps, 3, 1, &.{ .{ "inp_vision", 0, 1 }, .{ "inp_audio", 1, 1 }, .{ "gen_audio", 2, 1 } });
    try expectLayout(mtmd.mtmd.GenAudioInfo, 32, 8, &.{ .{ "type", 0, 4 }, .{ "sample_rate", 4, 4 }, .{ "n_channels", 8, 4 }, .{ "model_variant", 16, 8 }, .{ "n_voices", 24, 4 } });
    try expectLayout(mtmd.mtmd.GenInp, 112, 8, &.{ .{ "type", 0, 4 }, .{ "code0", 4, 4 }, .{ "embd", 8, 8 }, .{ "top_k", 16, 4 }, .{ "top_p", 20, 4 }, .{ "temp", 24, 4 }, .{ "penalty_repeat", 28, 4 }, .{ "penalty_last_n", 32, 4 }, .{ "codes", 40, 8 }, .{ "n_codes", 48, 8 }, .{ "feats", 56, 8 }, .{ "n_feats", 64, 8 }, .{ "speed", 72, 4 }, .{ "backbone_state", 80, 8 }, .{ "backbone_state_size", 88, 8 }, .{ "backbone_n_past", 96, 4 }, .{ "n_steps", 100, 4 }, .{ "cfg_scale", 104, 4 } });
    try expectLayout(mtmd.mtmd.GenOut, 64, 8, &.{ .{ "codes", 0, 8 }, .{ "n_codes", 8, 8 }, .{ "feats", 16, 8 }, .{ "n_feats", 24, 8 }, .{ "embd", 32, 8 }, .{ "is_eos", 40, 1 }, .{ "audio", 48, 8 }, .{ "n_samples", 56, 8 } });
    try expectLayout(mtmd.mtmd.GenStateParams, 4, 4, &.{.{ "seed", 0, 4 }});
    try expectLayout(mtmd.mtmd.VideoConfig, 20, 4, &.{ .{ "tmpl", 0, 4 }, .{ "fps", 4, 4 }, .{ "n_frames", 8, 4 }, .{ "frame_width", 12, 4 }, .{ "frame_height", 16, 4 } });
    try expectLayout(mtmd.mtmd.AudioStreamParams, 24, 8, &.{ .{ "step_ms", 0, 4 }, .{ "prompt", 8, 8 }, .{ "n_prompt", 16, 8 } });
}

test "every ported header constant has the C value" {
    try std.testing.expectEqual(@as(i128, 3), @as(i128, mtmd.mtmd.chunk_type_count));
}

test "every ported header enum has the C enumerators, in order" {
    try std.testing.expectEqual(@as(usize, 3), @typeInfo(mtmd.mtmd.ChunkType).@"enum".field_names.len);
    try std.testing.expectEqual(@as(usize, 15), @typeInfo(mtmd.mtmd.GenAudioType).@"enum".field_names.len);
    try std.testing.expectEqual(@as(usize, 2), @typeInfo(mtmd.mtmd.GenProcessType).@"enum".field_names.len);
    try std.testing.expectEqual(@as(usize, 4), @typeInfo(mtmd.mtmd.VideoTemplate).@"enum".field_names.len);
    try std.testing.expectEqual(@as(i128, 0), @as(i128, @backingInt(mtmd.mtmd.ChunkType.text)));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, @backingInt(mtmd.mtmd.ChunkType.image)));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, @backingInt(mtmd.mtmd.ChunkType.audio)));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.none)));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.qwen3tts)));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.pockettts)));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.soprano)));
    try std.testing.expectEqual(@as(i128, 4), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.lfm3a)));
    try std.testing.expectEqual(@as(i128, 5), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.chatterbox)));
    try std.testing.expectEqual(@as(i128, 6), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.drama3)));
    try std.testing.expectEqual(@as(i128, 7), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.zonos3)));
    try std.testing.expectEqual(@as(i128, 8), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.yue2)));
    try std.testing.expectEqual(@as(i128, 9), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.minimax_music3)));
    try std.testing.expectEqual(@as(i128, 10), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.fish_s2)));
    try std.testing.expectEqual(@as(i128, 11), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.moshi)));
    try std.testing.expectEqual(@as(i128, 12), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.kokoro)));
    try std.testing.expectEqual(@as(i128, 13), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.tiny_voca)));
    try std.testing.expectEqual(@as(i128, 14), @as(i128, @backingInt(mtmd.mtmd.GenAudioType.voxcpm2)));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, @backingInt(mtmd.mtmd.GenProcessType.gen_code)));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, @backingInt(mtmd.mtmd.GenProcessType.gen_wav)));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, @backingInt(mtmd.mtmd.VideoTemplate.default)));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, @backingInt(mtmd.mtmd.VideoTemplate.lfm3)));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, @backingInt(mtmd.mtmd.VideoTemplate.lfm3_omni)));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, @backingInt(mtmd.mtmd.VideoTemplate.qwen3vl)));
}
