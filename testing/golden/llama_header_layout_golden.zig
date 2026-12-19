//! The C layout of every ported header declaration: each struct's size,
//! alignment and field offsets, each enum constant and macro, as the
//! headers give them.
//!
//! **Generated, not hand-written**, by `testing/scripts/gen-header-golden`
//! from `llama.cpp` at `1579b0254`, on an LP64 target. Rerun it at a sync;
//! never edit this file.

const std = @import("std");
const llama = @import("llama");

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
    try expectLayout(llama.api.types.llama_sampler, 16, 8, &.{ .{ "iface", 0, 8 }, .{ "ctx", 8, 8 } });
    try expectLayout(llama.api.types.llama_token_data, 12, 4, &.{ .{ "id", 0, 4 }, .{ "logit", 4, 4 }, .{ "p", 8, 4 } });
    try expectLayout(llama.api.types.llama_token_data_array, 32, 8, &.{ .{ "data", 0, 8 }, .{ "size", 8, 8 }, .{ "selected", 16, 8 }, .{ "sorted", 24, 1 } });
    try expectLayout(llama.api.types.llama_batch, 56, 8, &.{ .{ "n_tokens", 0, 4 }, .{ "token", 8, 8 }, .{ "embd", 16, 8 }, .{ "pos", 24, 8 }, .{ "n_seq_id", 32, 8 }, .{ "seq_id", 40, 8 }, .{ "logits", 48, 8 } });
    try expectLayout(llama.api.types.llama_model_kv_override, 264, 8, &.{ .{ "tag", 0, 4 }, .{ "key", 4, 128 }, .{ "unnamed_0", 136, 128 } });
    try expectLayout(llama.api.types.llama_model_tensor_buft_override, 16, 8, &.{ .{ "pattern", 0, 8 }, .{ "buft", 8, 8 } });
    try expectLayout(llama.api.types.llama_model_params, 80, 8, &.{ .{ "devices", 0, 8 }, .{ "tensor_buft_overrides", 8, 8 }, .{ "n_gpu_layers", 16, 4 }, .{ "split_mode", 20, 4 }, .{ "load_mode", 24, 4 }, .{ "lazy_mode", 28, 4 }, .{ "main_gpu", 32, 4 }, .{ "tensor_split", 40, 8 }, .{ "progress_callback", 48, 8 }, .{ "progress_callback_user_data", 56, 8 }, .{ "kv_overrides", 64, 8 }, .{ "vocab_only", 72, 1 }, .{ "check_tensors", 73, 1 }, .{ "use_extra_bufts", 74, 1 }, .{ "no_host", 75, 1 }, .{ "no_alloc", 76, 1 }, .{ "load_mtp", 77, 1 } });
    try expectLayout(llama.api.types.llama_sampler_seq_config, 16, 8, &.{ .{ "seq_id", 0, 4 }, .{ "sampler", 8, 8 } });
    try expectLayout(llama.api.types.llama_context_params, 176, 8, &.{ .{ "n_ctx", 0, 4 }, .{ "n_batch", 4, 4 }, .{ "n_ubatch", 8, 4 }, .{ "n_seq_max", 12, 4 }, .{ "n_rs_seq", 16, 4 }, .{ "n_outputs_max", 20, 4 }, .{ "n_outputs_max_per_seq", 24, 4 }, .{ "n_threads", 28, 4 }, .{ "n_threads_batch", 32, 4 }, .{ "ctx_type", 36, 4 }, .{ "rope_scaling_type", 40, 4 }, .{ "pooling_type", 44, 4 }, .{ "attention_type", 48, 4 }, .{ "flash_attn_type", 52, 4 }, .{ "rope_freq_base", 56, 4 }, .{ "rope_freq_scale", 60, 4 }, .{ "yarn_ext_factor", 64, 4 }, .{ "yarn_attn_factor", 68, 4 }, .{ "yarn_beta_fast", 72, 4 }, .{ "yarn_beta_slow", 76, 4 }, .{ "yarn_orig_ctx", 80, 4 }, .{ "cb_eval", 88, 8 }, .{ "cb_eval_user_data", 96, 8 }, .{ "type_k", 104, 4 }, .{ "type_v", 108, 4 }, .{ "moe_cache_size", 112, 8 }, .{ "moe_cache_cpu_share", 120, 4 }, .{ "abort_callback", 128, 8 }, .{ "abort_callback_data", 136, 8 }, .{ "embeddings", 144, 1 }, .{ "offload_kqv", 145, 1 }, .{ "no_perf", 146, 1 }, .{ "op_offload", 147, 1 }, .{ "swa_full", 148, 1 }, .{ "kv_unified", 149, 1 }, .{ "samplers", 152, 8 }, .{ "n_samplers", 160, 8 }, .{ "ctx_other", 168, 8 } });
    try expectLayout(llama.api.types.llama_model_tensor_override, 16, 8, &.{ .{ "pattern", 0, 8 }, .{ "type", 8, 4 } });
    try expectLayout(llama.api.types.llama_model_imatrix_data, 24, 8, &.{ .{ "name", 0, 8 }, .{ "data", 8, 8 }, .{ "size", 16, 8 } });
    try expectLayout(llama.api.types.llama_model_quantize_params, 136, 8, &.{ .{ "nthread", 0, 4 }, .{ "ftype", 4, 4 }, .{ "output_tensor_type", 8, 4 }, .{ "token_embedding_type", 12, 4 }, .{ "allow_requantize", 16, 1 }, .{ "quantize_output_tensor", 17, 1 }, .{ "only_copy", 18, 1 }, .{ "pure", 19, 1 }, .{ "keep_split", 20, 1 }, .{ "dry_run", 21, 1 }, .{ "imatrix", 24, 8 }, .{ "kv_overrides", 32, 8 }, .{ "tt_overrides", 40, 8 }, .{ "prune_layers", 48, 8 }, .{ "max_buf_size", 56, 8 }, .{ "activations", 64, 8 }, .{ "statistics", 72, 8 }, .{ "stats_schema", 80, 8 }, .{ "target_bpw", 88, 4 }, .{ "target_size", 96, 8 }, .{ "state_file", 104, 8 }, .{ "target_exclude", 112, 8 }, .{ "abort_callback", 120, 8 }, .{ "abort_callback_data", 128, 8 } });
    try expectLayout(llama.api.types.llama_logit_bias, 8, 4, &.{ .{ "token", 0, 4 }, .{ "bias", 4, 4 } });
    try expectLayout(llama.api.types.llama_sampler_chain_params, 1, 1, &.{.{ "no_perf", 0, 1 }});
    try expectLayout(llama.api.types.llama_chat_message, 16, 8, &.{ .{ "role", 0, 8 }, .{ "content", 8, 8 } });
    try expectLayout(llama.api.types.llama_embd, 24, 8, &.{ .{ "data", 0, 8 }, .{ "n_rows", 8, 8 }, .{ "n_embd", 16, 8 } });
    try expectLayout(llama.api.types.llama_sampler_data, 32, 8, &.{ .{ "logits", 0, 8 }, .{ "probs", 8, 8 }, .{ "sampled", 16, 8 }, .{ "candidates", 24, 8 } });
    try expectLayout(llama.api.types.llama_sampler_i, 96, 8, &.{ .{ "name", 0, 8 }, .{ "accept", 8, 8 }, .{ "apply", 16, 8 }, .{ "reset", 24, 8 }, .{ "clone", 32, 8 }, .{ "free", 40, 8 }, .{ "backend_init", 48, 8 }, .{ "backend_accept", 56, 8 }, .{ "backend_apply", 64, 8 }, .{ "backend_set_input", 72, 8 }, .{ "backend_reset", 80, 8 }, .{ "copy_state", 88, 8 } });
    try expectLayout(llama.api.types.llama_perf_context_data, 56, 8, &.{ .{ "t_start_ms", 0, 8 }, .{ "t_load_ms", 8, 8 }, .{ "t_p_eval_ms", 16, 8 }, .{ "t_eval_ms", 24, 8 }, .{ "n_p_eval", 32, 4 }, .{ "n_eval", 36, 4 }, .{ "n_reused", 40, 4 }, .{ "n_reallocs_same", 44, 4 }, .{ "n_reallocs_diff", 48, 4 } });
    try expectLayout(llama.api.types.llama_perf_sampler_data, 16, 8, &.{ .{ "t_sample_ms", 0, 8 }, .{ "n_sample", 8, 4 } });
    try expectLayout(llama.api.types.llama_opt_params, 48, 8, &.{ .{ "n_ctx_train", 0, 4 }, .{ "param_filter", 8, 8 }, .{ "param_filter_ud", 16, 8 }, .{ "get_opt_pars", 24, 8 }, .{ "get_opt_pars_ud", 32, 8 }, .{ "optimizer_type", 40, 4 } });
}

test "every ported header constant has the C value" {
    try std.testing.expectEqual(@as(i128, 4294967295), @as(i128, llama.api.types.LLAMA_DEFAULT_SEED));
    try std.testing.expectEqual(@as(i128, -1), @as(i128, llama.api.types.LLAMA_TOKEN_NULL));
    try std.testing.expectEqual(@as(i128, 1734833006), @as(i128, llama.api.types.LLAMA_FILE_MAGIC_GGSN));
    try std.testing.expectEqual(@as(i128, 1734833009), @as(i128, llama.api.types.LLAMA_FILE_MAGIC_GGSQ));
    try std.testing.expectEqual(@as(i128, 1734833006), @as(i128, llama.api.types.LLAMA_SESSION_MAGIC));
    try std.testing.expectEqual(@as(i128, 11), @as(i128, llama.api.types.LLAMA_SESSION_VERSION));
    try std.testing.expectEqual(@as(i128, 1734833009), @as(i128, llama.api.types.LLAMA_STATE_SEQ_MAGIC));
    try std.testing.expectEqual(@as(i128, 4), @as(i128, llama.api.types.LLAMA_STATE_SEQ_VERSION));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_VOCAB_TYPE_NONE));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_VOCAB_TYPE_SPM));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_VOCAB_TYPE_BPE));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_VOCAB_TYPE_WPM));
    try std.testing.expectEqual(@as(i128, 4), @as(i128, llama.api.types.LLAMA_VOCAB_TYPE_UGM));
    try std.testing.expectEqual(@as(i128, 5), @as(i128, llama.api.types.LLAMA_VOCAB_TYPE_RWKV));
    try std.testing.expectEqual(@as(i128, 6), @as(i128, llama.api.types.LLAMA_VOCAB_TYPE_PLAMO2));
    try std.testing.expectEqual(@as(i128, 7), @as(i128, llama.api.types.LLAMA_VOCAB_TYPE_TEST));
    try std.testing.expectEqual(@as(i128, 8), @as(i128, llama.api.types.LLAMA_VOCAB_TYPE_PLAMO3));
    try std.testing.expectEqual(@as(i128, -1), @as(i128, llama.api.types.LLAMA_ROPE_TYPE_NONE));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_ROPE_TYPE_NORM));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_ROPE_TYPE_NEOX));
    try std.testing.expectEqual(@as(i128, 8), @as(i128, llama.api.types.LLAMA_ROPE_TYPE_MROPE));
    try std.testing.expectEqual(@as(i128, 40), @as(i128, llama.api.types.LLAMA_ROPE_TYPE_IMROPE));
    try std.testing.expectEqual(@as(i128, 24), @as(i128, llama.api.types.LLAMA_ROPE_TYPE_VISION));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_TOKEN_TYPE_UNDEFINED));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_TOKEN_TYPE_NORMAL));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_TOKEN_TYPE_UNKNOWN));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_TOKEN_TYPE_CONTROL));
    try std.testing.expectEqual(@as(i128, 4), @as(i128, llama.api.types.LLAMA_TOKEN_TYPE_USER_DEFINED));
    try std.testing.expectEqual(@as(i128, 5), @as(i128, llama.api.types.LLAMA_TOKEN_TYPE_UNUSED));
    try std.testing.expectEqual(@as(i128, 6), @as(i128, llama.api.types.LLAMA_TOKEN_TYPE_BYTE));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_UNDEFINED));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_UNKNOWN));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_UNUSED));
    try std.testing.expectEqual(@as(i128, 4), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_NORMAL));
    try std.testing.expectEqual(@as(i128, 8), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_CONTROL));
    try std.testing.expectEqual(@as(i128, 16), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_USER_DEFINED));
    try std.testing.expectEqual(@as(i128, 32), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_BYTE));
    try std.testing.expectEqual(@as(i128, 64), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_NORMALIZED));
    try std.testing.expectEqual(@as(i128, 128), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_LSTRIP));
    try std.testing.expectEqual(@as(i128, 256), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_RSTRIP));
    try std.testing.expectEqual(@as(i128, 512), @as(i128, llama.api.types.LLAMA_TOKEN_ATTR_SINGLE_WORD));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_FTYPE_ALL_F32));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_F16));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q4_0));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q4_1));
    try std.testing.expectEqual(@as(i128, 7), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q8_0));
    try std.testing.expectEqual(@as(i128, 8), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q5_0));
    try std.testing.expectEqual(@as(i128, 9), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q5_1));
    try std.testing.expectEqual(@as(i128, 10), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q2_K));
    try std.testing.expectEqual(@as(i128, 11), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q3_K_S));
    try std.testing.expectEqual(@as(i128, 12), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q3_K_M));
    try std.testing.expectEqual(@as(i128, 13), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q3_K_L));
    try std.testing.expectEqual(@as(i128, 14), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q4_K_S));
    try std.testing.expectEqual(@as(i128, 15), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q4_K_M));
    try std.testing.expectEqual(@as(i128, 16), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q5_K_S));
    try std.testing.expectEqual(@as(i128, 17), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q5_K_M));
    try std.testing.expectEqual(@as(i128, 18), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q6_K));
    try std.testing.expectEqual(@as(i128, 19), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ2_XXS));
    try std.testing.expectEqual(@as(i128, 20), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ2_XS));
    try std.testing.expectEqual(@as(i128, 21), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q2_K_S));
    try std.testing.expectEqual(@as(i128, 22), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ3_XS));
    try std.testing.expectEqual(@as(i128, 23), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ3_XXS));
    try std.testing.expectEqual(@as(i128, 24), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ1_S));
    try std.testing.expectEqual(@as(i128, 25), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ4_NL));
    try std.testing.expectEqual(@as(i128, 26), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ3_S));
    try std.testing.expectEqual(@as(i128, 27), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ3_M));
    try std.testing.expectEqual(@as(i128, 28), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ2_S));
    try std.testing.expectEqual(@as(i128, 29), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ2_M));
    try std.testing.expectEqual(@as(i128, 30), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ4_XS));
    try std.testing.expectEqual(@as(i128, 31), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_IQ1_M));
    try std.testing.expectEqual(@as(i128, 32), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_BF16));
    try std.testing.expectEqual(@as(i128, 36), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_TQ1_0));
    try std.testing.expectEqual(@as(i128, 37), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_TQ2_0));
    try std.testing.expectEqual(@as(i128, 38), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_MXFP4_MOE));
    try std.testing.expectEqual(@as(i128, 39), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_NVFP4));
    try std.testing.expectEqual(@as(i128, 40), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q1_0));
    try std.testing.expectEqual(@as(i128, 41), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_Q2_0));
    try std.testing.expectEqual(@as(i128, 42), @as(i128, llama.api.types.LLAMA_FTYPE_MOSTLY_F8_E4M3));
    try std.testing.expectEqual(@as(i128, 1024), @as(i128, llama.api.types.LLAMA_FTYPE_GUESSED));
    try std.testing.expectEqual(@as(i128, -1), @as(i128, llama.api.types.LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_ROPE_SCALING_TYPE_NONE));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_ROPE_SCALING_TYPE_LINEAR));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_ROPE_SCALING_TYPE_YARN));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_ROPE_SCALING_TYPE_LONGROPE));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_ROPE_SCALING_TYPE_MAX_VALUE));
    try std.testing.expectEqual(@as(i128, -1), @as(i128, llama.api.types.LLAMA_POOLING_TYPE_UNSPECIFIED));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_POOLING_TYPE_NONE));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_POOLING_TYPE_MEAN));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_POOLING_TYPE_CLS));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_POOLING_TYPE_LAST));
    try std.testing.expectEqual(@as(i128, 4), @as(i128, llama.api.types.LLAMA_POOLING_TYPE_RANK));
    try std.testing.expectEqual(@as(i128, -1), @as(i128, llama.api.types.LLAMA_ATTENTION_TYPE_UNSPECIFIED));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_ATTENTION_TYPE_CAUSAL));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_ATTENTION_TYPE_NON_CAUSAL));
    try std.testing.expectEqual(@as(i128, -1), @as(i128, llama.api.types.LLAMA_FLASH_ATTN_TYPE_AUTO));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_FLASH_ATTN_TYPE_DISABLED));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_FLASH_ATTN_TYPE_ENABLED));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_SPLIT_MODE_NONE));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_SPLIT_MODE_LAYER));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_SPLIT_MODE_ROW));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_SPLIT_MODE_TENSOR));
    try std.testing.expectEqual(@as(i128, -1), @as(i128, llama.api.types.LLAMA_LOAD_MODE_AUTO));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_LOAD_MODE_NONE));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_LOAD_MODE_MMAP));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_LOAD_MODE_MLOCK));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_LOAD_MODE_MMAP_MLOCK));
    try std.testing.expectEqual(@as(i128, 4), @as(i128, llama.api.types.LLAMA_LOAD_MODE_DIRECT_IO));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_LAZY_MODE_OFF));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_LAZY_MODE_AUTO));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_LAZY_MODE_ON));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_CONTEXT_TYPE_DEFAULT));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_CONTEXT_TYPE_MTP));
    try std.testing.expectEqual(@as(i128, -1), @as(i128, llama.api.types.LLAMA_DFLASH_VARIANT_NONE));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_DFLASH_VARIANT_DFLASH));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_DFLASH_VARIANT_DFLASH2));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_DFLASH_VARIANT_DSPARK));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_DFLASH_VARIANT_LILICORR));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_KV_OVERRIDE_TYPE_INT));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_KV_OVERRIDE_TYPE_FLOAT));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_KV_OVERRIDE_TYPE_BOOL));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_KV_OVERRIDE_TYPE_STR));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_TOP_K));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_TOP_P));
    try std.testing.expectEqual(@as(i128, 3), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_MIN_P));
    try std.testing.expectEqual(@as(i128, 4), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY));
    try std.testing.expectEqual(@as(i128, 5), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD));
    try std.testing.expectEqual(@as(i128, 6), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_TEMP));
    try std.testing.expectEqual(@as(i128, 7), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N));
    try std.testing.expectEqual(@as(i128, 8), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT));
    try std.testing.expectEqual(@as(i128, 9), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT));
    try std.testing.expectEqual(@as(i128, 10), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU));
    try std.testing.expectEqual(@as(i128, 11), @as(i128, llama.api.types.LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_PROCESS_TYPE_ENCODE));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_PROCESS_TYPE_DECODE));
    try std.testing.expectEqual(@as(i128, 0), @as(i128, llama.api.types.LLAMA_STATE_SEQ_FLAGS_NONE));
    try std.testing.expectEqual(@as(i128, 1), @as(i128, llama.api.types.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    try std.testing.expectEqual(@as(i128, 2), @as(i128, llama.api.types.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
    try std.testing.expectEqual(@as(i128, 64), @as(i128, llama.api.types.LLAMA_DRY_MAX_SEQ_BREAKERS));
}
