//! `llama.h`'s types: its typedefs, enums, macros and structs.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/include/llama.h` at v1.1.1 (`1579b0254`); each
//! declaration cites its line. Its functions are ported beside their
//! definitions, in this directory's other files.
//!
//! The declarations keep the C ABI's shapes: enums are the integer type and
//! constants C gives them, struct fields keep `[*c]`, and the handles
//! (`llama_model`, `llama_context`, `llama_vocab`) stay opaque, as the header
//! has them; `api/` converts them to the port's structs.

const std = @import("std");
const ggml = @import("ggml");

/// Ports `LLAMA_DEFAULT_SEED` (llama.h:37 @1579b0254).
pub const LLAMA_DEFAULT_SEED: c_uint = 0xFFFFFFFF;

/// Ports `LLAMA_TOKEN_NULL` (llama.h:39 @1579b0254).
pub const LLAMA_TOKEN_NULL = -@as(c_int, 1);

/// Ports `LLAMA_FILE_MAGIC_GGSN` (llama.h:42 @1579b0254).
pub const LLAMA_FILE_MAGIC_GGSN: c_uint = 0x6767736e;

/// Ports `LLAMA_FILE_MAGIC_GGSQ` (llama.h:43 @1579b0254).
pub const LLAMA_FILE_MAGIC_GGSQ: c_uint = 0x67677371;

/// Ports `LLAMA_SESSION_MAGIC` (llama.h:45 @1579b0254).
pub const LLAMA_SESSION_MAGIC = LLAMA_FILE_MAGIC_GGSN;

/// Ports `LLAMA_SESSION_VERSION` (llama.h:46 @1579b0254).
pub const LLAMA_SESSION_VERSION = @as(c_int, 11);

/// Ports `LLAMA_STATE_SEQ_MAGIC` (llama.h:48 @1579b0254).
pub const LLAMA_STATE_SEQ_MAGIC = LLAMA_FILE_MAGIC_GGSQ;

/// Ports `LLAMA_STATE_SEQ_VERSION` (llama.h:49 @1579b0254).
pub const LLAMA_STATE_SEQ_VERSION = @as(c_int, 4);

/// Ports `struct llama_vocab` (llama.h:61 @1579b0254).
pub const llama_vocab = opaque {};

/// Ports `struct llama_model` (llama.h:62 @1579b0254).
pub const llama_model = opaque {};

/// Ports `struct llama_context` (llama.h:63 @1579b0254).
pub const llama_context = opaque {};

/// Ports `struct llama_sampler` (llama.h:64 @1579b0254).
pub const llama_sampler = extern struct {
    iface: [*c]llama_sampler_i = null,
    ctx: llama_sampler_context_t = null,
};

/// Ports `struct llama_memory_i` (llama.h:66 @1579b0254): opaque, named only
/// by the typedef below.
pub const llama_memory_i = opaque {};

/// Ports `llama_memory_t` (llama.h:66 @1579b0254).
pub const llama_memory_t = ?*llama_memory_i;

/// Ports `llama_pos` (llama.h:68 @1579b0254).
pub const llama_pos = i32;

/// Ports `llama_token` (llama.h:69 @1579b0254).
pub const llama_token = i32;

/// Ports `llama_seq_id` (llama.h:70 @1579b0254).
pub const llama_seq_id = i32;

/// Ports `enum llama_vocab_type` (llama.h:72 @1579b0254).
pub const llama_vocab_type = c_uint;
pub const LLAMA_VOCAB_TYPE_NONE: c_int = 0;
pub const LLAMA_VOCAB_TYPE_SPM: c_int = 1;
pub const LLAMA_VOCAB_TYPE_BPE: c_int = 2;
pub const LLAMA_VOCAB_TYPE_WPM: c_int = 3;
pub const LLAMA_VOCAB_TYPE_UGM: c_int = 4;
pub const LLAMA_VOCAB_TYPE_RWKV: c_int = 5;
pub const LLAMA_VOCAB_TYPE_PLAMO2: c_int = 6;
pub const LLAMA_VOCAB_TYPE_TEST: c_int = 7;
pub const LLAMA_VOCAB_TYPE_PLAMO3: c_int = 8;

/// Ports `enum llama_rope_type` (llama.h:84 @1579b0254).
pub const llama_rope_type = c_int;
pub const LLAMA_ROPE_TYPE_NONE: c_int = -1;
pub const LLAMA_ROPE_TYPE_NORM: c_int = 0;
pub const LLAMA_ROPE_TYPE_NEOX: c_int = 2;
pub const LLAMA_ROPE_TYPE_MROPE: c_int = 8;
pub const LLAMA_ROPE_TYPE_IMROPE: c_int = 40;
pub const LLAMA_ROPE_TYPE_VISION: c_int = 24;

/// Ports `enum llama_token_type` (llama.h:93 @1579b0254).
pub const llama_token_type = c_uint;
pub const LLAMA_TOKEN_TYPE_UNDEFINED: c_int = 0;
pub const LLAMA_TOKEN_TYPE_NORMAL: c_int = 1;
pub const LLAMA_TOKEN_TYPE_UNKNOWN: c_int = 2;
pub const LLAMA_TOKEN_TYPE_CONTROL: c_int = 3;
pub const LLAMA_TOKEN_TYPE_USER_DEFINED: c_int = 4;
pub const LLAMA_TOKEN_TYPE_UNUSED: c_int = 5;
pub const LLAMA_TOKEN_TYPE_BYTE: c_int = 6;

/// Ports `enum llama_token_attr` (llama.h:103 @1579b0254).
pub const llama_token_attr = c_uint;
pub const LLAMA_TOKEN_ATTR_UNDEFINED: c_int = 0;
pub const LLAMA_TOKEN_ATTR_UNKNOWN: c_int = 1;
pub const LLAMA_TOKEN_ATTR_UNUSED: c_int = 2;
pub const LLAMA_TOKEN_ATTR_NORMAL: c_int = 4;
pub const LLAMA_TOKEN_ATTR_CONTROL: c_int = 8;
pub const LLAMA_TOKEN_ATTR_USER_DEFINED: c_int = 16;
pub const LLAMA_TOKEN_ATTR_BYTE: c_int = 32;
pub const LLAMA_TOKEN_ATTR_NORMALIZED: c_int = 64;
pub const LLAMA_TOKEN_ATTR_LSTRIP: c_int = 128;
pub const LLAMA_TOKEN_ATTR_RSTRIP: c_int = 256;
pub const LLAMA_TOKEN_ATTR_SINGLE_WORD: c_int = 512;

/// Ports `enum llama_ftype` (llama.h:118 @1579b0254).
pub const llama_ftype = c_uint;
pub const LLAMA_FTYPE_ALL_F32: c_int = 0;
pub const LLAMA_FTYPE_MOSTLY_F16: c_int = 1;
pub const LLAMA_FTYPE_MOSTLY_Q4_0: c_int = 2;
pub const LLAMA_FTYPE_MOSTLY_Q4_1: c_int = 3;
pub const LLAMA_FTYPE_MOSTLY_Q8_0: c_int = 7;
pub const LLAMA_FTYPE_MOSTLY_Q5_0: c_int = 8;
pub const LLAMA_FTYPE_MOSTLY_Q5_1: c_int = 9;
pub const LLAMA_FTYPE_MOSTLY_Q2_K: c_int = 10;
pub const LLAMA_FTYPE_MOSTLY_Q3_K_S: c_int = 11;
pub const LLAMA_FTYPE_MOSTLY_Q3_K_M: c_int = 12;
pub const LLAMA_FTYPE_MOSTLY_Q3_K_L: c_int = 13;
pub const LLAMA_FTYPE_MOSTLY_Q4_K_S: c_int = 14;
pub const LLAMA_FTYPE_MOSTLY_Q4_K_M: c_int = 15;
pub const LLAMA_FTYPE_MOSTLY_Q5_K_S: c_int = 16;
pub const LLAMA_FTYPE_MOSTLY_Q5_K_M: c_int = 17;
pub const LLAMA_FTYPE_MOSTLY_Q6_K: c_int = 18;
pub const LLAMA_FTYPE_MOSTLY_IQ2_XXS: c_int = 19;
pub const LLAMA_FTYPE_MOSTLY_IQ2_XS: c_int = 20;
pub const LLAMA_FTYPE_MOSTLY_Q2_K_S: c_int = 21;
pub const LLAMA_FTYPE_MOSTLY_IQ3_XS: c_int = 22;
pub const LLAMA_FTYPE_MOSTLY_IQ3_XXS: c_int = 23;
pub const LLAMA_FTYPE_MOSTLY_IQ1_S: c_int = 24;
pub const LLAMA_FTYPE_MOSTLY_IQ4_NL: c_int = 25;
pub const LLAMA_FTYPE_MOSTLY_IQ3_S: c_int = 26;
pub const LLAMA_FTYPE_MOSTLY_IQ3_M: c_int = 27;
pub const LLAMA_FTYPE_MOSTLY_IQ2_S: c_int = 28;
pub const LLAMA_FTYPE_MOSTLY_IQ2_M: c_int = 29;
pub const LLAMA_FTYPE_MOSTLY_IQ4_XS: c_int = 30;
pub const LLAMA_FTYPE_MOSTLY_IQ1_M: c_int = 31;
pub const LLAMA_FTYPE_MOSTLY_BF16: c_int = 32;
pub const LLAMA_FTYPE_MOSTLY_TQ1_0: c_int = 36;
pub const LLAMA_FTYPE_MOSTLY_TQ2_0: c_int = 37;
pub const LLAMA_FTYPE_MOSTLY_MXFP4_MOE: c_int = 38;
pub const LLAMA_FTYPE_MOSTLY_NVFP4: c_int = 39;
pub const LLAMA_FTYPE_MOSTLY_Q1_0: c_int = 40;
pub const LLAMA_FTYPE_MOSTLY_Q2_0: c_int = 41;
pub const LLAMA_FTYPE_MOSTLY_F8_E4M3: c_int = 42;
pub const LLAMA_FTYPE_GUESSED: c_int = 1024;

/// Ports `enum llama_rope_scaling_type` (llama.h:169 @1579b0254).
pub const llama_rope_scaling_type = c_int;
pub const LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED: c_int = -1;
pub const LLAMA_ROPE_SCALING_TYPE_NONE: c_int = 0;
pub const LLAMA_ROPE_SCALING_TYPE_LINEAR: c_int = 1;
pub const LLAMA_ROPE_SCALING_TYPE_YARN: c_int = 2;
pub const LLAMA_ROPE_SCALING_TYPE_LONGROPE: c_int = 3;
pub const LLAMA_ROPE_SCALING_TYPE_MAX_VALUE: c_int = 3;

/// Ports `enum llama_pooling_type` (llama.h:178 @1579b0254).
pub const llama_pooling_type = c_int;
pub const LLAMA_POOLING_TYPE_UNSPECIFIED: c_int = -1;
pub const LLAMA_POOLING_TYPE_NONE: c_int = 0;
pub const LLAMA_POOLING_TYPE_MEAN: c_int = 1;
pub const LLAMA_POOLING_TYPE_CLS: c_int = 2;
pub const LLAMA_POOLING_TYPE_LAST: c_int = 3;
pub const LLAMA_POOLING_TYPE_RANK: c_int = 4;

/// Ports `enum llama_attention_type` (llama.h:187 @1579b0254).
pub const llama_attention_type = c_int;
pub const LLAMA_ATTENTION_TYPE_UNSPECIFIED: c_int = -1;
pub const LLAMA_ATTENTION_TYPE_CAUSAL: c_int = 0;
pub const LLAMA_ATTENTION_TYPE_NON_CAUSAL: c_int = 1;

/// Ports `enum llama_flash_attn_type` (llama.h:193 @1579b0254).
pub const llama_flash_attn_type = c_int;
pub const LLAMA_FLASH_ATTN_TYPE_AUTO: c_int = -1;
pub const LLAMA_FLASH_ATTN_TYPE_DISABLED: c_int = 0;
pub const LLAMA_FLASH_ATTN_TYPE_ENABLED: c_int = 1;

/// Ports `enum llama_split_mode` (llama.h:201 @1579b0254).
pub const llama_split_mode = c_uint;
pub const LLAMA_SPLIT_MODE_NONE: c_int = 0;
pub const LLAMA_SPLIT_MODE_LAYER: c_int = 1;
pub const LLAMA_SPLIT_MODE_ROW: c_int = 2;
pub const LLAMA_SPLIT_MODE_TENSOR: c_int = 3;

/// Ports `enum llama_load_mode` (llama.h:208 @1579b0254).
pub const llama_load_mode = c_int;
pub const LLAMA_LOAD_MODE_AUTO: c_int = -1;
pub const LLAMA_LOAD_MODE_NONE: c_int = 0;
pub const LLAMA_LOAD_MODE_MMAP: c_int = 1;
pub const LLAMA_LOAD_MODE_MLOCK: c_int = 2;
pub const LLAMA_LOAD_MODE_MMAP_MLOCK: c_int = 3;
pub const LLAMA_LOAD_MODE_DIRECT_IO: c_int = 4;

/// Ports `enum llama_lazy_mode` (llama.h:220 @1579b0254).
pub const llama_lazy_mode = c_uint;
pub const LLAMA_LAZY_MODE_OFF: c_int = 0;
pub const LLAMA_LAZY_MODE_AUTO: c_int = 1;
pub const LLAMA_LAZY_MODE_ON: c_int = 2;

/// Ports `enum llama_context_type` (llama.h:226 @1579b0254).
pub const llama_context_type = c_uint;
pub const LLAMA_CONTEXT_TYPE_DEFAULT: c_int = 0;
pub const LLAMA_CONTEXT_TYPE_MTP: c_int = 1;

/// Ports `enum llama_dflash_variant` (llama.h:232 @1579b0254).
pub const llama_dflash_variant = c_int;
pub const LLAMA_DFLASH_VARIANT_NONE: c_int = -1;
pub const LLAMA_DFLASH_VARIANT_DFLASH: c_int = 0;
pub const LLAMA_DFLASH_VARIANT_DFLASH2: c_int = 1;
pub const LLAMA_DFLASH_VARIANT_DSPARK: c_int = 2;
pub const LLAMA_DFLASH_VARIANT_LILICORR: c_int = 3;

/// Ports `struct llama_token_data` (llama.h:241 @1579b0254).
pub const llama_token_data = extern struct {
    id: llama_token = 0,
    logit: f32 = 0,
    p: f32 = 0,
};

/// Ports `struct llama_token_data_array` (llama.h:247 @1579b0254).
pub const llama_token_data_array = extern struct {
    data: [*c]llama_token_data = null,
    size: usize = 0,
    selected: i64 = 0,
    sorted: bool = false,
};

/// Ports `struct llama_batch` (llama.h:275 @1579b0254).
pub const llama_batch = extern struct {
    n_tokens: i32 = 0,
    token: [*c]llama_token = null,
    embd: [*c]f32 = null,
    pos: [*c]llama_pos = null,
    n_seq_id: [*c]i32 = null,
    seq_id: [*c][*c]llama_seq_id = null,
    logits: [*c]i8 = null,
};

/// Ports `enum llama_model_kv_override_type` (llama.h:286 @1579b0254).
pub const llama_model_kv_override_type = c_uint;
pub const LLAMA_KV_OVERRIDE_TYPE_INT: c_int = 0;
pub const LLAMA_KV_OVERRIDE_TYPE_FLOAT: c_int = 1;
pub const LLAMA_KV_OVERRIDE_TYPE_BOOL: c_int = 2;
pub const LLAMA_KV_OVERRIDE_TYPE_STR: c_int = 3;

/// Ports `enum llama_model_meta_key` (llama.h:293 @1579b0254).
pub const llama_model_meta_key = c_uint;
pub const LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE: c_int = 0;
pub const LLAMA_MODEL_META_KEY_SAMPLING_TOP_K: c_int = 1;
pub const LLAMA_MODEL_META_KEY_SAMPLING_TOP_P: c_int = 2;
pub const LLAMA_MODEL_META_KEY_SAMPLING_MIN_P: c_int = 3;
pub const LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: c_int = 4;
pub const LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD: c_int = 5;
pub const LLAMA_MODEL_META_KEY_SAMPLING_TEMP: c_int = 6;
pub const LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N: c_int = 7;
pub const LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT: c_int = 8;
pub const LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT: c_int = 9;
pub const LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU: c_int = 10;
pub const LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA: c_int = 11;

/// Ports `enum llama_process_type` (llama.h:308 @1579b0254).
pub const llama_process_type = c_uint;
pub const LLAMA_PROCESS_TYPE_ENCODE: c_int = 0;
pub const LLAMA_PROCESS_TYPE_DECODE: c_int = 1;

/// Ports `struct llama_model_kv_override` (llama.h:313 @1579b0254).
pub const llama_model_kv_override = extern struct {
    tag: llama_model_kv_override_type = std.mem.zeroes(llama_model_kv_override_type),
    key: [128]u8 = std.mem.zeroes([128]u8),
    /// The header's anonymous union, named as translate-C named it.
    unnamed_0: extern union {
        val_i64: i64,
        val_f64: f64,
        val_bool: bool,
        val_str: [128]u8,
    } = std.mem.zeroes(@FieldType(llama_model_kv_override, "unnamed_0")),
};

/// Ports `struct llama_model_tensor_buft_override` (llama.h:326 @1579b0254).
pub const llama_model_tensor_buft_override = extern struct {
    pattern: [*c]const u8 = null,
    buft: ggml.backend.ggml_backend_buffer_type_t = null,
};

/// Ports `struct llama_model_params` (llama.h:331 @1579b0254).
pub const llama_model_params = extern struct {
    devices: [*c]ggml.backend.ggml_backend_dev_t = null,
    tensor_buft_overrides: [*c]const llama_model_tensor_buft_override = null,
    n_gpu_layers: i32 = 0,
    split_mode: llama_split_mode = std.mem.zeroes(llama_split_mode),
    load_mode: llama_load_mode = std.mem.zeroes(llama_load_mode),
    lazy_mode: llama_lazy_mode = std.mem.zeroes(llama_lazy_mode),
    main_gpu: i32 = 0,
    tensor_split: [*c]const f32 = null,
    progress_callback: llama_progress_callback = null,
    progress_callback_user_data: ?*anyopaque = null,
    kv_overrides: [*c]const llama_model_kv_override = null,
    vocab_only: bool = false,
    check_tensors: bool = false,
    use_extra_bufts: bool = false,
    no_host: bool = false,
    no_alloc: bool = false,
    load_mtp: bool = false,
};

/// Ports `struct llama_sampler_seq_config` (llama.h:370 @1579b0254).
pub const llama_sampler_seq_config = extern struct {
    seq_id: llama_seq_id = 0,
    sampler: [*c]llama_sampler = null,
};

/// Ports `struct llama_context_params` (llama.h:377 @1579b0254).
pub const llama_context_params = extern struct {
    n_ctx: u32 = 0,
    n_batch: u32 = 0,
    n_ubatch: u32 = 0,
    n_seq_max: u32 = 0,
    n_rs_seq: u32 = 0,
    n_outputs_max: u32 = 0,
    n_outputs_max_per_seq: u32 = 0,
    n_threads: i32 = 0,
    n_threads_batch: i32 = 0,
    ctx_type: llama_context_type = std.mem.zeroes(llama_context_type),
    rope_scaling_type: llama_rope_scaling_type = std.mem.zeroes(llama_rope_scaling_type),
    pooling_type: llama_pooling_type = std.mem.zeroes(llama_pooling_type),
    attention_type: llama_attention_type = std.mem.zeroes(llama_attention_type),
    flash_attn_type: llama_flash_attn_type = std.mem.zeroes(llama_flash_attn_type),
    rope_freq_base: f32 = 0,
    rope_freq_scale: f32 = 0,
    yarn_ext_factor: f32 = 0,
    yarn_attn_factor: f32 = 0,
    yarn_beta_fast: f32 = 0,
    yarn_beta_slow: f32 = 0,
    yarn_orig_ctx: u32 = 0,
    cb_eval: ggml.backend.ggml_backend_sched_eval_callback = null,
    cb_eval_user_data: ?*anyopaque = null,
    type_k: ggml.types.ggml_type = std.mem.zeroes(ggml.types.ggml_type),
    type_v: ggml.types.ggml_type = std.mem.zeroes(ggml.types.ggml_type),
    moe_cache_size: usize = 0,
    moe_cache_cpu_share: f32 = 0,
    abort_callback: ggml.types.ggml_abort_callback = null,
    abort_callback_data: ?*anyopaque = null,
    embeddings: bool = false,
    offload_kqv: bool = false,
    no_perf: bool = false,
    op_offload: bool = false,
    swa_full: bool = false,
    kv_unified: bool = false,
    samplers: [*c]llama_sampler_seq_config = null,
    n_samplers: usize = 0,
    ctx_other: ?*llama_context = null,
};

/// Ports `struct llama_model_tensor_override` (llama.h:441 @1579b0254).
pub const llama_model_tensor_override = extern struct {
    pattern: [*c]const u8 = null,
    type: ggml.types.ggml_type = std.mem.zeroes(ggml.types.ggml_type),
};

/// Ports `struct llama_model_imatrix_data` (llama.h:446 @1579b0254).
pub const llama_model_imatrix_data = extern struct {
    name: [*c]const u8 = null,
    data: [*c]const f32 = null,
    size: usize = 0,
};

/// Ports `struct llama_model_quantize_params` (llama.h:453 @1579b0254).
pub const llama_model_quantize_params = extern struct {
    nthread: i32 = 0,
    ftype: llama_ftype = std.mem.zeroes(llama_ftype),
    output_tensor_type: ggml.types.ggml_type = std.mem.zeroes(ggml.types.ggml_type),
    token_embedding_type: ggml.types.ggml_type = std.mem.zeroes(ggml.types.ggml_type),
    allow_requantize: bool = false,
    quantize_output_tensor: bool = false,
    only_copy: bool = false,
    pure: bool = false,
    keep_split: bool = false,
    dry_run: bool = false,
    imatrix: [*c]const llama_model_imatrix_data = null,
    kv_overrides: [*c]const llama_model_kv_override = null,
    tt_overrides: [*c]const llama_model_tensor_override = null,
    prune_layers: [*c]const i32 = null,
    max_buf_size: usize = 0,
    activations: [*c]const llama_model_imatrix_data = null,
    statistics: [*c]const llama_model_imatrix_data = null,
    stats_schema: [*c]const [*c]const u8 = null,
    target_bpw: f32 = 0,
    target_size: i64 = 0,
    state_file: [*c]const u8 = null,
    target_exclude: [*c]const ggml.types.ggml_type = null,
    abort_callback: ggml.types.ggml_abort_callback = null,
    abort_callback_data: ?*anyopaque = null,
};

/// Ports `struct llama_logit_bias` (llama.h:480 @1579b0254).
pub const llama_logit_bias = extern struct {
    token: llama_token = 0,
    bias: f32 = 0,
};

/// Ports `struct llama_sampler_chain_params` (llama.h:485 @1579b0254).
pub const llama_sampler_chain_params = extern struct {
    no_perf: bool = false,
};

/// Ports `struct llama_chat_message` (llama.h:490 @1579b0254).
pub const llama_chat_message = extern struct {
    role: [*c]const u8 = null,
    content: [*c]const u8 = null,
};

/// Ports `struct llama_adapter_lora` (llama.h:496 @1579b0254).
pub const llama_adapter_lora = opaque {};

/// Ports `LLAMA_STATE_SEQ_FLAGS_NONE` (llama.h:926 @1579b0254).
pub const LLAMA_STATE_SEQ_FLAGS_NONE = @as(c_int, 0);

/// Ports `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` (llama.h:932 @1579b0254).
pub const LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY = @as(c_int, 1);

/// Ports `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` (llama.h:936 @1579b0254).
pub const LLAMA_STATE_SEQ_FLAGS_ON_DEVICE = @as(c_int, 2);

/// Ports `llama_state_seq_flags` (llama.h:938 @1579b0254).
pub const llama_state_seq_flags = u32;

/// Ports `struct llama_batch_ext` (llama.h:1023 @1579b0254).
pub const llama_batch_ext = opaque {};

/// Ports `struct llama_embd` (llama.h:1025 @1579b0254).
pub const llama_embd = extern struct {
    data: [*c]const f32 = null,
    n_rows: usize = 0,
    n_embd: usize = 0,
};

/// Ports `struct llama_sampler_data` (llama.h:1413 @1579b0254).
pub const llama_sampler_data = extern struct {
    logits: [*c]ggml.types.ggml_tensor = null,
    probs: [*c]ggml.types.ggml_tensor = null,
    sampled: [*c]ggml.types.ggml_tensor = null,
    candidates: [*c]ggml.types.ggml_tensor = null,
};

/// Ports `struct llama_sampler_i` (llama.h:1421 @1579b0254).
pub const llama_sampler_i = extern struct {
    name: ?*const fn (smpl: [*c]const llama_sampler) callconv(.c) [*c]const u8 = null,
    accept: ?*const fn (smpl: [*c]llama_sampler, token: llama_token) callconv(.c) void = null,
    apply: ?*const fn (smpl: [*c]llama_sampler, cur_p: [*c]llama_token_data_array) callconv(.c) void = null,
    reset: ?*const fn (smpl: [*c]llama_sampler) callconv(.c) void = null,
    clone: ?*const fn (smpl: [*c]const llama_sampler) callconv(.c) [*c]llama_sampler = null,
    free: ?*const fn (smpl: [*c]llama_sampler) callconv(.c) void = null,
    backend_init: ?*const fn (smpl: [*c]llama_sampler, buft: ggml.backend.ggml_backend_buffer_type_t, n_outputs_max_per_seq: u32) callconv(.c) bool = null,
    backend_accept: ?*const fn (smpl: [*c]llama_sampler, ctx: ?*ggml.types.ggml_context, gf: ?*ggml.types.ggml_cgraph, selected_token: [*c]ggml.types.ggml_tensor) callconv(.c) void = null,
    backend_apply: ?*const fn (smpl: [*c]llama_sampler, ctx: ?*ggml.types.ggml_context, gf: ?*ggml.types.ggml_cgraph, data: [*c]llama_sampler_data) callconv(.c) void = null,
    backend_set_input: ?*const fn (smpl: [*c]llama_sampler) callconv(.c) void = null,
    backend_reset: ?*const fn (smpl: [*c]llama_sampler) callconv(.c) void = null,
    copy_state: ?*const fn (src: [*c]const llama_sampler, dst: [*c]llama_sampler) callconv(.c) void = null,
};

/// Ports `LLAMA_DRY_MAX_SEQ_BREAKERS` (llama.h:1594 @1579b0254).
pub const LLAMA_DRY_MAX_SEQ_BREAKERS = @as(c_int, 64);

/// Ports `struct llama_perf_context_data` (llama.h:1709 @1579b0254).
pub const llama_perf_context_data = extern struct {
    t_start_ms: f64 = 0,
    t_load_ms: f64 = 0,
    t_p_eval_ms: f64 = 0,
    t_eval_ms: f64 = 0,
    n_p_eval: i32 = 0,
    n_eval: i32 = 0,
    n_reused: i32 = 0,
    n_reallocs_same: i32 = 0,
    n_reallocs_diff: i32 = 0,
};

/// Ports `struct llama_perf_sampler_data` (llama.h:1723 @1579b0254).
pub const llama_perf_sampler_data = extern struct {
    t_sample_ms: f64 = 0,
    n_sample: i32 = 0,
};

/// Ports `struct llama_opt_params` (llama.h:1748 @1579b0254).
pub const llama_opt_params = extern struct {
    n_ctx_train: u32 = 0,
    param_filter: llama_opt_param_filter = null,
    param_filter_ud: ?*anyopaque = null,
    get_opt_pars: ggml.opt.ggml_opt_get_optimizer_params = null,
    get_opt_pars_ud: ?*anyopaque = null,
    optimizer_type: ggml.opt.ggml_opt_optimizer_type = std.mem.zeroes(ggml.opt.ggml_opt_optimizer_type),
};

/// Ports `llama_model_set_tensor_data_t` (llama.h:526 @1579b0254).
pub const llama_model_set_tensor_data_t = ?*const fn (tensor: [*c]ggml.types.ggml_tensor, userdata: ?*anyopaque) callconv(.c) void;

/// Ports `llama_progress_callback` (llama.h:256 @1579b0254).
pub const llama_progress_callback = ?*const fn (progress: f32, user_data: ?*anyopaque) callconv(.c) bool;

/// Ports `llama_opt_param_filter` (llama.h:1743 @1579b0254).
pub const llama_opt_param_filter = ?*const fn (tensor: [*c]const ggml.types.ggml_tensor, userdata: ?*anyopaque) callconv(.c) bool;

/// Ports `llama_sampler_context_t` (llama.h:1411 @1579b0254).
pub const llama_sampler_context_t = ?*anyopaque;
