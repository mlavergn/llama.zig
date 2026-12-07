//! An mtmd model's hyperparameters and weights.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/mtmd/mtmd-model.h` at v1.1.0 (`171527522`) field for field. The tensor-pointer fields were extracted from the header
//! mechanically, in the header's order, so a struct here reads against the
//! C++ line by line; the rest is written by hand. Each declaration names
//! what it ports and the line it began at.

const std = @import("std");
const llama = @import("llama");
const mod = @import("module.zig");

/// Ports `ffn_op_type` (mtmd-model.h:34 @171527522).
pub const FfnOpType = enum(c_int) { gelu, gelu_erf, silu, gelu_quick, relu_sqr };

/// Ports `norm_type` (mtmd-model.h:42 @171527522).
pub const NormType = enum(c_int) { normal, rms };

/// Ports `patch_merge_type` (mtmd-model.h:47 @171527522).
pub const PatchMergeType = enum(c_int) { flat, spatial_unpad };

/// Ports `resize_algo` (mtmd-model.h:54 @171527522): the low bits
/// select the algorithm, Pillow-compatible (matching `PIL.Image.resize`);
/// `flag_torch` matches torchvision's antialiased resize of `uint8` images on
/// the CPU (int16 weights), bilinear and bicubic only. Non-exhaustive, because
/// the C ORs the flag in: `base` and `isTorch` read the two halves apart.
pub const ResizeAlgo = enum(c_int) {
    bilinear = 0,
    bicubic = 1,
    lanczos = 2,
    _,

    pub const flag_torch: c_int = 1 << 8;

    /// The algorithm without the torchvision flag.
    /// Return: bilinear, bicubic or lanczos.
    pub fn base(self: ResizeAlgo) ResizeAlgo {
        return @fromBackingInt(@backingInt(self) & ~flag_torch);
    }

    /// Return: whether `RESIZE_ALGO_FLAG_TORCH` is set.
    pub fn isTorch(self: ResizeAlgo) bool {
        return (@backingInt(self) & flag_torch) != 0;
    }
};

/// Ports `pad_style` (mtmd-model.h:66 @171527522): how `img_tool::resize`
/// pads.
pub const PadStyle = enum(c_int) {
    /// no padding; direct resize to target dimensions
    none,
    /// aspect-preserving pad (default)
    ceil,
    /// aspect-preserving pad with nearest-integer rounding (Pillow byte-parity)
    nearest,
};

/// `std::unordered_set<int32_t>`, as far as the C++ uses it: membership.
pub const IntSet = std.AutoHashMapUnmanaged(i32, void);

/// Ports `mtmd_hparams` (mtmd-model.h:72 @171527522).
pub const Hparams = struct {
    image_size: i32 = 0,
    patch_size: i32 = 0,
    n_embd: i32 = 0,
    n_ff: i32 = 0,
    projection_dim: i32 = 0,
    n_head: i32 = 0,
    n_head_kv: i32 = 0,
    // 0 = derive from n_embd; set when qkv width != n_embd
    n_embd_head: i32 = 0,
    n_layer: i32 = 0,
    n_merge: i32 = 1, // number of patch merges **per-side**

    // for preprocessor
    image_longest_edge: i32 = 0,
    image_min_pixels: i32 = -1,
    image_max_pixels: i32 = -1,
    image_resize_algo: ResizeAlgo = .bicubic,
    image_resize_pad: PadStyle = .ceil, // padding style when resizing
    image_round_half_even: bool = false, // smart_resize rounds .5 to even, like Python round() in the HF processor
    image_floor_before_align: bool = false,
    image_pad_color: [3]u8 = .{ 0, 0, 0 },

    // (preprocessor) for llava-uhd style models
    image_res_candidates: std.ArrayList(mod.impl.ImageSize) = .empty,
    preproc_min_tiles: i32 = 0,
    preproc_max_tiles: i32 = 0,
    max_slice_nums: i32 = 9, // llava-uhd slice cap; per-model, carried in the GGUF
    preproc_tile_size: i32 = 0, // local tile size (deepseek-ocr, lfm2)
    preproc_max_pixels_tolerance: f32 = 1.0,
    image_resize_algo_rf: ResizeAlgo = .bicubic,
    image_resize_algo_ov: ResizeAlgo = .bicubic,
    image_pad_rf: PadStyle = .ceil, // padding style for the refined image (e.g. llava-1.6)
    image_pad_ov: PadStyle = .none, // padding style for the overview image (e.g. llava-1.6)
    image_pad_color_rf: [3]u8 = .{ 0, 0, 0 }, // padding color for refined image
    image_pad_color_ov: [3]u8 = .{ 0, 0, 0 }, // padding color for overview image

    // uninitialized in the C++; every loader path sets both
    image_mean: [3]f32 = .{ 0, 0, 0 },
    image_std: [3]f32 = .{ 0, 0, 0 },

    // for models using dynamic image size, we need to have a smaller image size to warmup
    // otherwise, user will get OOM every time they load the model
    warmup_image_size: i32 = 0,
    warmup_audio_size: i32 = 3000,

    ffn_op: FfnOpType = .gelu,

    mm_patch_merge_type: PatchMergeType = .flat,

    eps: f32 = 1e-6,
    rope_theta: f32 = 0.0,

    swiglu_clamp: f32 = 0.0,
    n_expert_used: i32 = 0,
    feature_layers: std.ArrayList(i32) = .empty,
    attn_window_size: i32 = 0,
    n_wa_pattern: i32 = 0,
    wa_layer_indexes: IntSet = .empty, // explicit layer indexes that use full attention (for irregular patterns like YoutuVL)
    wa_pattern_mode: std.ArrayList(i32) = .empty, // mimovl: per-layer window-attention mode

    // deepseek4v: resize solver caps the LLM token count of the aligner grid
    dsv4_max_n_token: i32 = 0,
    dsv4_max_wh_ratio: i32 = 0,

    // deepseek-ocr (sam)
    sam_n_layer: i32 = 0,
    sam_n_head: i32 = 0,
    sam_n_embd: i32 = 0,

    // Granite4 Vision
    proj_spatial_offsets: std.ArrayList(i32) = .empty,
    // uninitialized in the C++
    downsample_query_side: i32 = 0,
    downsample_window_side: i32 = 0,

    // Muse Glimmer vision (per-block sparse-window pattern, learned pos-emb, patch-temporal)
    muse_glimmer_patch_temporal: i32 = 0,
    muse_glimmer_sparse_factor: i32 = 0,

    // audio
    n_mel_bins: i32 = 0, // whisper preprocessor
    proj_stack_factor: i32 = 0, // ultravox
    subsampling_factor: i32 = 0, // parakeet

    audio_chunk_size: i32 = 0,
    audio_conv_kernel_size: i32 = 0,
    audio_max_pos_emb: i32 = 0,
    audio_proj_window_size: i32 = 0,
    audio_proj_downsample_rate: i32 = 0,
    audio_proj_head_count: i32 = 0,

    // audio pyramid (muse-spark, vibevoice): widths, folded samples (vibevoice: conv strides) and blocks per stage
    audio_hidden_sizes: std.ArrayList(i32) = .empty,
    audio_patch_sizes: std.ArrayList(i32) = .empty,
    audio_depths: std.ArrayList(i32) = .empty,

    // vibevoice: leading samples of a chunk that only feed the causal convs, at least their receptive field
    audio_n_ctx: i32 = 0,

    // audio-to-mel preprocessor params
    audio_chunk_len: i32 = -1, // in seconds
    audio_sample_rate: i32 = -1,
    audio_n_fft: i32 = -1,
    audio_window_len: i32 = -1,
    audio_hop_len: i32 = -1,

    // parakeet
    mel_filters: std.ArrayList(f32) = .empty,
    window: std.ArrayList(f32) = .empty,

    // nemotron transcribe
    audio_rope_dims: i32 = 0,
    spk_n_embd: i32 = 0,
    spk_n_layer: i32 = 0,
    spk_n_head: i32 = 0,

    // mimo-audio-tokenizer: residual vector quantizer
    rvq_num_quantizers: i32 = 0,
    rvq_codebook_size: std.ArrayList(i32) = .empty, // per-quantizer bin count (ragged)

    // threshold for the "out_eos_score" graph output
    gen_eos_threshold: f32 = 0.0,

    // name of the weight variant, some pipelines tune themselves on it
    gen_model_variant: []const u8 = "",
    gen_default_voice: []const u8 = "",

    // sampling defaults of the generated audio: greedy, no top-k, no repetition penalty
    gen_temp: f32 = 0.0,
    gen_top_k: i32 = 0,
    gen_penalty_repeat: f32 = 1.0,
    gen_penalty_last_n: i32 = 0,

    // pocket-tts
    seanet_n_stage: i32 = 0,
    seanet_ratios: std.ArrayList(i32) = .empty, // encoder order (reversed compared to the config)
    mimi_downsample: i32 = 0, // encoder frame rate / model frame rate
    mimi_tfm_context: i32 = 0, // attention window of the mimi transformers, in frames
    flow_n_step: i32 = 1, // lsd_decode steps

    // qwen3tts code2wav
    wav_tfm_n_layer: i32 = 0,
    wav_tfm_n_embd: i32 = 0,
    wav_tfm_n_ff: i32 = 0,
    wav_tfm_n_head: i32 = 0,
    wav_tfm_n_head_kv: i32 = 0,
    wav_tfm_eps: f32 = 1e-5,
    wav_tfm_rope_theta: f32 = 10000.0,
    wav_upsample_n_block: i32 = 0,
    wav_dac_n_block: i32 = 0,
    wav_dac_n_res: i32 = 0,
    wav_tfm_swa: i32 = 0, // pre_transformer's KV cache size, in frames
    wav_frame_stack: i32 = 0, // lfm3a codec: decoder positions per frame

    // fish_s2_spkenc in a drama3_gen mmproj: backbone rows as drama3_gen builds them
    spkenc_drama3_rows: bool = false,

    // mimo-v2.5: LLM-side connector (input_local_transformer)
    audio_local_n_layer: i32 = 0,
    audio_local_group_size: i32 = 0,

    // legacy
    has_llava_projector: bool = false,
    minicpmv_version: c_int = 0,
    minicpmv_query_num: i32 = 0, // MiniCPM-V query number
    insert_layer_id: i32 = 0, // MiniCPM-V 4.6 ViT merger insertion layer

    // custom value provided by user, can be undefined if not set
    custom_image_min_tokens: i32 = -1,
    custom_image_max_tokens: i32 = -1,

    /// `pockettts_max_spk_seconds` (mtmd-model.h:215 @171527522), a member of `mtmd_hparams`.
    pub const pockettts_max_spk_seconds: i32 = 30;
    /// `qwen3tts_max_ref_seconds` (mtmd-model.h:217 @171527522), a member of `mtmd_hparams`:
    /// the reference encoder mask is dense, so cost is quadratic in the clip.
    pub const qwen3tts_max_ref_seconds: i32 = 30;
    /// `fish_s2_max_spk_seconds` (mtmd-model.h:219 @171527522), a member of `mtmd_hparams`:
    /// the codec encoder runs at 44.1 kHz, memory grows with the clip.
    pub const fish_s2_max_spk_seconds: i32 = 30;
    /// `voxcpm2_max_spk_seconds` (mtmd-model.h:221 @171527522), a member of `mtmd_hparams`:
    /// the AudioVAE encoder runs at 16 kHz, memory grows with the clip.
    pub const voxcpm2_max_spk_seconds: i32 = 30;

    pub fn deinit(self: *Hparams) void {
        self.image_res_candidates.deinit(std.heap.c_allocator);
        self.feature_layers.deinit(std.heap.c_allocator);
        self.wa_layer_indexes.deinit(std.heap.c_allocator);
        self.wa_pattern_mode.deinit(std.heap.c_allocator);
        self.proj_spatial_offsets.deinit(std.heap.c_allocator);
        self.mel_filters.deinit(std.heap.c_allocator);
        self.window.deinit(std.heap.c_allocator);
        self.rvq_codebook_size.deinit(std.heap.c_allocator);
        self.seanet_ratios.deinit(std.heap.c_allocator);
        self.audio_hidden_sizes.deinit(std.heap.c_allocator);
        self.audio_patch_sizes.deinit(std.heap.c_allocator);
        self.audio_depths.deinit(std.heap.c_allocator);
    }

    /// Ports `audio_samples_per_token` (mtmd-model.h:168 @171527522), a member of
    /// `mtmd_hparams`: the audio pyramid's fold, every stage multiplied.
    pub fn audioSamplesPerToken(self: *const Hparams) i32 {
        var n: i64 = 1;
        for (self.audio_patch_sizes.items) |p| {
            n *= p;
            mod.impl.ggmlAssert(n >= 1 and n <= (1 << 20), "mtmd-model.h", 172, "n >= 1 && n <= (1 << 20)");
        }
        return @intCast(n);
    }

    /// Ports `set_image_resize_algo` (mtmd-model.h:259 @171527522), a member of `mtmd_hparams`.
    pub fn setImageResizeAlgo(self: *Hparams, algo: ResizeAlgo, torch: bool) void {
        mod.impl.ggmlAssert(!(torch and algo == .lanczos), "mtmd-model.h", 260, "!(torch && algo == RESIZE_ALGO_LANCZOS) && \"torchvision has no lanczos\"");
        self.image_resize_algo = if (torch) @fromBackingInt(@backingInt(algo) | ResizeAlgo.flag_torch) else algo;
    }

    /// Ports `set_limit_image_tokens` (mtmd-model.h:264 @171527522), a member of `mtmd_hparams`.
    pub fn setLimitImageTokens(self: *Hparams, n_tokens_min: c_int, n_tokens_max: c_int) void {
        const patch_area = self.patch_size * self.patch_size * self.n_merge * self.n_merge;
        self.image_min_pixels = (if (self.custom_image_min_tokens > 0) self.custom_image_min_tokens else n_tokens_min) * patch_area;
        self.image_max_pixels = (if (self.custom_image_max_tokens > 0) self.custom_image_max_tokens else n_tokens_max) * patch_area;
        self.warmup_image_size = @intFromFloat(@sqrt(@as(f64, @floatFromInt(self.image_max_pixels))));
    }

    /// Ports `set_limit_image_tokens` (mtmd-model.h:272 @171527522), a member of `mtmd_hparams`,
    /// the overload the longest-edge preprocessor uses.
    pub fn setLimitImageTokensCustom(self: *Hparams) void {
        const patch_area = self.patch_size * self.patch_size * self.n_merge * self.n_merge;
        if (self.custom_image_min_tokens > 0) self.image_min_pixels = self.custom_image_min_tokens * patch_area;
        if (self.custom_image_max_tokens > 0) self.image_max_pixels = self.custom_image_max_tokens * patch_area;
    }

    /// Ports `set_warmup_n_tokens` (mtmd-model.h:282 @171527522), a member of `mtmd_hparams`:
    /// never more tokens than `custom_image_max_tokens` allows.
    pub fn setWarmupNTokens(self: *Hparams, n_tokens: c_int) void {
        var n_tok_per_side: c_int = @intFromFloat(@sqrt(@as(f64, @floatFromInt(n_tokens))));
        mod.impl.ggmlAssert(n_tok_per_side * n_tok_per_side == n_tokens, "mtmd-model.h", 284, "n_tok_per_side * n_tok_per_side == n_tokens && \"n_tokens must be n*n\"");
        // do not warmup with more tokens than the max allowed
        if (self.custom_image_max_tokens > 0 and n_tokens > self.custom_image_max_tokens) {
            n_tok_per_side = @max(1, @as(c_int, @intFromFloat(@sqrt(@as(f64, @floatFromInt(self.custom_image_max_tokens))))));
        }
        self.warmup_image_size = n_tok_per_side * self.patch_size * self.n_merge;
    }

    /// Ports `is_global_attn` (mtmd-model.h:295 @171527522), a member of `mtmd_hparams`, over
    /// `global_attn_indices`, the SAM ViT's {2, 5, 8, 11}.
    pub fn isGlobalAttn(self: *const Hparams, layer: i32) bool {
        _ = self;
        return layer == 2 or layer == 5 or layer == 8 or layer == 11;
    }

    /// Ports `is_feature_layer` (mtmd-model.h:307 @171527522), a member of `mtmd_hparams`.
    pub fn isFeatureLayer(self: *const Hparams, layer: i32) bool {
        return std.mem.indexOfScalar(i32, self.feature_layers.items, layer) != null;
    }
};

/// Ports `mtmd_layer` (mtmd-model.h:312 @171527522).
pub const Layer = struct {
    // layernorm 1 (or layer input norm, or pre-attention norm)
    ln_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ln_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // attention
    k_w: ?*llama.impl.llama_c.ggml_tensor = null,
    k_b: ?*llama.impl.llama_c.ggml_tensor = null,
    q_w: ?*llama.impl.llama_c.ggml_tensor = null,
    q_b: ?*llama.impl.llama_c.ggml_tensor = null,
    v_w: ?*llama.impl.llama_c.ggml_tensor = null,
    v_b: ?*llama.impl.llama_c.ggml_tensor = null,
    qkv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    qkv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    o_w: ?*llama.impl.llama_c.ggml_tensor = null,
    o_b: ?*llama.impl.llama_c.ggml_tensor = null,
    attn_sinks: ?*llama.impl.llama_c.ggml_tensor = null,
    k_norm: ?*llama.impl.llama_c.ggml_tensor = null,
    q_norm: ?*llama.impl.llama_c.ggml_tensor = null,
    k_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    q_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // lfm3: per-head sigmoid gate on the attention output
    attn_gate_w: ?*llama.impl.llama_c.ggml_tensor = null,
    attn_post_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_up_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_up_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_gate_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_gate_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_down_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_down_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // MoE FFN (dots3note vision pyramid blocks)
    ff_gate_inp_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_gate_exps_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_up_exps_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_down_exps_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_exp_probs_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // layernorm 2 (or pre-FFN norm)
    ln_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ln_2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_post_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // depthwise causal conv block (muse-spark audio), conv_norm_w is declared below
    conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // layer scale (no bias)
    ls_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ls_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ls_out_w: ?*llama.impl.llama_c.ggml_tensor = null, // gemma4
    // qwen3vl deepstack merger
    deepstack_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    deepstack_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    deepstack_fc1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    deepstack_fc1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    deepstack_fc2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    deepstack_fc2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // lfm3vl conv layers
    conv2d_in_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv2d_spatial_w: ?*llama.impl.llama_c.ggml_tensor = null, // may be null
    conv2d_out_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // sam rel_pos
    rel_pos_w: ?*llama.impl.llama_c.ggml_tensor = null,
    rel_pos_h: ?*llama.impl.llama_c.ggml_tensor = null,
    // lfm2
    ff_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_norm_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_norm_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_up_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_up_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_down_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_down_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    pos_bias_u: ?*llama.impl.llama_c.ggml_tensor = null,
    pos_bias_v: ?*llama.impl.llama_c.ggml_tensor = null,
    norm_conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    norm_conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    linear_pos_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_norm_mean: ?*llama.impl.llama_c.ggml_tensor = null, // parakeet
    conv_norm_var: ?*llama.impl.llama_c.ggml_tensor = null, // parakeet
    conv_dw_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_dw_b: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_pw1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_pw1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_pw2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_pw2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // gemma4 audio conformer per-layer
    attn_pre_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    attn_k_rel_w: ?*llama.impl.llama_c.ggml_tensor = null,
    per_dim_scale_w: ?*llama.impl.llama_c.ggml_tensor = null,
    per_dim_k_scale_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ff_post_norm_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // granite_speech conformer per-layer
    attn_rel_pos_emb: ?*llama.impl.llama_c.ggml_tensor = null,
    // granite_speech qformer cross-attention
    cross_attn_q_w: ?*llama.impl.llama_c.ggml_tensor = null,
    cross_attn_q_b: ?*llama.impl.llama_c.ggml_tensor = null,
    cross_attn_k_w: ?*llama.impl.llama_c.ggml_tensor = null,
    cross_attn_k_b: ?*llama.impl.llama_c.ggml_tensor = null,
    cross_attn_v_w: ?*llama.impl.llama_c.ggml_tensor = null,
    cross_attn_v_b: ?*llama.impl.llama_c.ggml_tensor = null,
    cross_attn_o_w: ?*llama.impl.llama_c.ggml_tensor = null,
    cross_attn_o_b: ?*llama.impl.llama_c.ggml_tensor = null,
    cross_attn_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    cross_attn_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // qwen3tts speaker encoder: SE-Res2Net block, tdnn1/tdnn2 reuse conv_pw1_w/b and conv_pw2_w/b above
    se_conv1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    se_conv1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    se_conv2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    se_conv2_b: ?*llama.impl.llama_c.ggml_tensor = null,

    res2_conv_w: std.ArrayList(?*llama.impl.llama_c.ggml_tensor) = .empty, // Res2Net hierarchical branches
    res2_conv_b: std.ArrayList(?*llama.impl.llama_c.ggml_tensor) = .empty,

    pub fn hasDeepstack(self: *const Layer) bool {
        return self.deepstack_fc1_w != null;
    }

    pub fn deinit(self: *Layer) void {
        self.res2_conv_w.deinit(std.heap.c_allocator);
        self.res2_conv_b.deinit(std.heap.c_allocator);
    }
};

/// Ports `mobilenetv5_block` (mtmd-model.h:449 @171527522): the expanded
/// MobileNetV5 block of the Gemma3n vision encoder.
pub const MobilenetV5Block = struct {
    // Stage 0 (Edge Residual)
    s0_conv_exp_w: ?*llama.impl.llama_c.ggml_tensor = null,
    s0_bn1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    s0_conv_pwl_w: ?*llama.impl.llama_c.ggml_tensor = null,
    s0_bn2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // Stage 1+ (Universal Inverted Residual)
    dw_start_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dw_start_bn_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pw_exp_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pw_exp_bn_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dw_mid_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dw_mid_bn_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pw_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pw_proj_bn_w: ?*llama.impl.llama_c.ggml_tensor = null,
    layer_scale_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // Attention (MQA) components
    attn_q_w: ?*llama.impl.llama_c.ggml_tensor = null,
    attn_k_w: ?*llama.impl.llama_c.ggml_tensor = null,
    attn_v_w: ?*llama.impl.llama_c.ggml_tensor = null,
    attn_o_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // Optional downsampling/norm in attention
    attn_k_dw_w: ?*llama.impl.llama_c.ggml_tensor = null,
    attn_k_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    attn_v_dw_w: ?*llama.impl.llama_c.ggml_tensor = null,
    attn_v_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // Block norm (often present in attention blocks)
    attn_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Ports `yasa2_block` (mtmd-model.h:487 @171527522).
pub const Yasa2Block = struct {
    dw_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dw_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
    pw1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pw1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    grn_w: ?*llama.impl.llama_c.ggml_tensor = null,
    grn_b: ?*llama.impl.llama_c.ggml_tensor = null,
    pw2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pw2_b: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Ports `yasa2_stage` (mtmd-model.h:500 @171527522).
pub const Yasa2Stage = struct {
    down_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
    down_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
    down_conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    down_conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    blocks: std.ArrayList(Yasa2Block) = .empty,
};

/// Ports `qf_block` (mtmd-model.h:510 @171527522): a QFormer projector block
/// (Granite Speech, Granite4 Vision).
pub const QfBlock = struct {
    qf_proj_query: ?*llama.impl.llama_c.ggml_tensor = null,
    qf_proj_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    qf_proj_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    qf_proj_linear_w: ?*llama.impl.llama_c.ggml_tensor = null,
    qf_proj_linear_b: ?*llama.impl.llama_c.ggml_tensor = null,
    qf_proj_post_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    qf_proj_post_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    qf_proj_img_pos: ?*llama.impl.llama_c.ggml_tensor = null, // Vision only
    qf_proj_layers: std.ArrayList(Layer) = .empty,
};

/// Ports `mtmd_seanet` (mtmd-model.h:525 @171527522): the pocket-tts SEANet
/// stack, used in both directions.
pub const Seanet = struct {
    /// Ports `stage` (mtmd-model.h:527 @171527522), a member of `mtmd_seanet`.
    pub const Stage = struct {
        res_conv1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        res_conv1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        res_conv2_w: ?*llama.impl.llama_c.ggml_tensor = null,
        res_conv2_b: ?*llama.impl.llama_c.ggml_tensor = null,
        scale_conv_w: ?*llama.impl.llama_c.ggml_tensor = null, // strided conv (encoder) or convtr (decoder)
        scale_conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    conv_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    stages: std.ArrayList(Stage) = .empty,
};

/// Ports `mtmd_cnx_encoder` (mtmd-model.h:545 @171527522): the vibevoice-asr
/// causal conv pyramid over the raw waveform; a stage is a strided conv then
/// ConvNeXt blocks (RMS norm, depthwise conv, layer scale, then RMS norm,
/// MLP, layer scale).
pub const CnxEncoder = struct {
    conv_w: std.ArrayList(?*llama.impl.llama_c.ggml_tensor) = .empty, // stem, one downsample conv per stage, head
    conv_b: std.ArrayList(?*llama.impl.llama_c.ggml_tensor) = .empty,
    blocks: std.ArrayList(Layer) = .empty, // ln_1, conv (depthwise), ls_1, ln_2, ffn_up, ffn_down, ls_2
};

/// Ports `mtmd_flow_net` (mtmd-model.h:552 @171527522): the pocket-tts
/// flow-matching decoder (SimpleMLPAdaLN).
pub const FlowNet = struct {
    /// Ports `block` (mtmd-model.h:554 @171527522), a member of `mtmd_flow_net`.
    pub const Block = struct {
        norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
        norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
        up_w: ?*llama.impl.llama_c.ggml_tensor = null,
        up_b: ?*llama.impl.llama_c.ggml_tensor = null,
        down_w: ?*llama.impl.llama_c.ggml_tensor = null,
        down_b: ?*llama.impl.llama_c.ggml_tensor = null,
        ada_w: ?*llama.impl.llama_c.ggml_tensor = null, // -> shift, scale, gate
        ada_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `time_embd` (mtmd-model.h:566 @171527522), a member of `mtmd_flow_net`.
    pub const TimeEmbd = struct {
        freqs: ?*llama.impl.llama_c.ggml_tensor = null,
        up_w: ?*llama.impl.llama_c.ggml_tensor = null,
        up_b: ?*llama.impl.llama_c.ggml_tensor = null,
        down_w: ?*llama.impl.llama_c.ggml_tensor = null,
        down_b: ?*llama.impl.llama_c.ggml_tensor = null,
        norm: ?*llama.impl.llama_c.ggml_tensor = null, // RMSNorm alpha
    };

    input_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    input_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    cond_embd_w: ?*llama.impl.llama_c.ggml_tensor = null,
    cond_embd_b: ?*llama.impl.llama_c.ggml_tensor = null,
    final_ada_w: ?*llama.impl.llama_c.ggml_tensor = null, // -> shift, scale
    final_ada_b: ?*llama.impl.llama_c.ggml_tensor = null,
    final_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    final_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    time: std.ArrayList(TimeEmbd) = .empty,
    blocks: std.ArrayList(Block) = .empty,
};

/// Ports `mtmd_code2wav` (mtmd-model.h:588 @171527522): qwen3tts RVQ codes
/// to raw PCM.
pub const Code2Wav = struct {
    /// Ports `upsample_block` (mtmd-model.h:590 @171527522), a member of `mtmd_code2wav`.
    pub const UpsampleBlock = struct {
        conv_w: ?*llama.impl.llama_c.ggml_tensor = null, // causal ConvTranspose1d, 2x
        conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
        dwconv_w: ?*llama.impl.llama_c.ggml_tensor = null, // depthwise causal conv, k=7
        dwconv_b: ?*llama.impl.llama_c.ggml_tensor = null,
        norm_w: ?*llama.impl.llama_c.ggml_tensor = null, // LayerNorm
        norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
        pw1_w: ?*llama.impl.llama_c.ggml_tensor = null, // pointwise expand
        pw1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        pw2_w: ?*llama.impl.llama_c.ggml_tensor = null, // pointwise project
        pw2_b: ?*llama.impl.llama_c.ggml_tensor = null,
        gamma: ?*llama.impl.llama_c.ggml_tensor = null, // layer scale
    };

    /// Ports `dac_res` (mtmd-model.h:605 @171527522), a member of `mtmd_code2wav`.
    pub const DacRes = struct {
        act1_alpha: ?*llama.impl.llama_c.ggml_tensor = null,
        act1_beta: ?*llama.impl.llama_c.ggml_tensor = null,
        conv1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        conv1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        act2_alpha: ?*llama.impl.llama_c.ggml_tensor = null,
        act2_beta: ?*llama.impl.llama_c.ggml_tensor = null,
        conv2_w: ?*llama.impl.llama_c.ggml_tensor = null,
        conv2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `dac_block` (mtmd-model.h:617 @171527522), a member of `mtmd_code2wav`.
    pub const DacBlock = struct {
        snake_alpha: ?*llama.impl.llama_c.ggml_tensor = null,
        snake_beta: ?*llama.impl.llama_c.ggml_tensor = null,
        conv_w: ?*llama.impl.llama_c.ggml_tensor = null, // causal ConvTranspose1d
        conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
        res: std.ArrayList(DacRes) = .empty,
    };

    // quantizer: RVQ codebook decode
    quant_first_in_w: ?*llama.impl.llama_c.ggml_tensor = null, // semantic RVQ, in_proj (1x1 conv, loaded as 2D)
    quant_first_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    quant_first_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    quant_first_cb_w: ?*llama.impl.llama_c.ggml_tensor = null, // codebook (1 layer)
    quant_rest_in_w: ?*llama.impl.llama_c.ggml_tensor = null, // acoustic RVQ
    quant_rest_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    quant_rest_cb_w: ?*llama.impl.llama_c.ggml_tensor = null, // codebooks, merged 3D [15, vocab, dim]

    // fish_s2 codec encoder: in_proj bias and l2-normalized codebooks for the nearest-entry search
    quant_first_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    quant_rest_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    quant_first_cb_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    quant_rest_cb_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,

    pre_conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pre_conv_b: ?*llama.impl.llama_c.ggml_tensor = null,

    tfm_in_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    tfm_in_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    tfm_out_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    tfm_out_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    tfm_output_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    tfm_layers: std.ArrayList(Layer) = .empty, // reuses the generic block fields

    upsample: std.ArrayList(UpsampleBlock) = .empty,

    dac_entry_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dac_entry_b: ?*llama.impl.llama_c.ggml_tensor = null,
    dac: std.ArrayList(DacBlock) = .empty,
    dac_post_snake_alpha: ?*llama.impl.llama_c.ggml_tensor = null,
    dac_post_snake_beta: ?*llama.impl.llama_c.ggml_tensor = null,
    dac_post_conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dac_post_conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Ports `mtmd_chatterbox` (mtmd-model.h:661 @171527522): chatterbox's
/// flow encoder, CFM estimator, HiFT vocoder, S3 tokenizer and CAMPPlus
/// speaker encoder.
pub const Chatterbox = struct {
    /// Ports `enc_layer` (mtmd-model.h:663 @171527522), a member of `mtmd_chatterbox`:
    /// an espnet rel-pos conformer layer of the flow encoder.
    pub const EncLayer = struct {
        norm_mha_w: ?*llama.impl.llama_c.ggml_tensor = null,
        norm_mha_b: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_q_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_q_b: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_k_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_k_b: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_v_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_v_b: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_pos_w: ?*llama.impl.llama_c.ggml_tensor = null, // linear_pos, no bias
        attn_pos_bias_u: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_pos_bias_v: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
        norm_ff_w: ?*llama.impl.llama_c.ggml_tensor = null,
        norm_ff_b: ?*llama.impl.llama_c.ggml_tensor = null,
        ffn_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        ffn_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        ffn_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
        ffn_2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `causal_block` (mtmd-model.h:686 @171527522), a member of `mtmd_chatterbox`:
    /// conv k3 left padded + layer norm.
    pub const CausalBlock = struct {
        conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
        conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
        norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
        norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `resnet` (mtmd-model.h:694 @171527522), a member of `mtmd_chatterbox`:
    /// a time conditioned resnet of the estimator.
    pub const Resnet = struct {
        block1: CausalBlock = .{},
        block2: CausalBlock = .{},
        mlp_w: ?*llama.impl.llama_c.ggml_tensor = null, // time projection (mlp.1)
        mlp_b: ?*llama.impl.llama_c.ggml_tensor = null,
        res_conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
        res_conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `tfm_block` (mtmd-model.h:704 @171527522), a member of `mtmd_chatterbox`:
    /// a diffusers style transformer block of the estimator.
    pub const TfmBlock = struct {
        norm1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        norm1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_q_w: ?*llama.impl.llama_c.ggml_tensor = null, // no bias on qkv
        attn_k_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_v_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_out_w: ?*llama.impl.llama_c.ggml_tensor = null, // to_out.0
        attn_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
        norm3_w: ?*llama.impl.llama_c.ggml_tensor = null,
        norm3_b: ?*llama.impl.llama_c.ggml_tensor = null,
        ff_in_w: ?*llama.impl.llama_c.ggml_tensor = null, // ff.net.0.proj
        ff_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
        ff_out_w: ?*llama.impl.llama_c.ggml_tensor = null, // ff.net.2
        ff_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `est_stage` (mtmd-model.h:721 @171527522), a member of `mtmd_chatterbox`:
    /// resnet, transformer stack, boundary causal conv (null on mid stages).
    pub const EstStage = struct {
        res: Resnet = .{},
        tfm: std.ArrayList(TfmBlock) = .empty,
        conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
        conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `hift_res_unit` (mtmd-model.h:729 @171527522), a member of `mtmd_chatterbox`:
    /// a snake resblock unit of the hift vocoder.
    pub const HiftResUnit = struct {
        act1_alpha: ?*llama.impl.llama_c.ggml_tensor = null,
        act2_alpha: ?*llama.impl.llama_c.ggml_tensor = null,
        conv1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        conv1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        conv2_w: ?*llama.impl.llama_c.ggml_tensor = null,
        conv2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `hift_res` (mtmd-model.h:737 @171527522), a member of `mtmd_chatterbox`.
    pub const HiftRes = struct {
        units: std.ArrayList(HiftResUnit) = .empty, // dilations 1/3/5 on conv1
    };

    /// Ports `hift_up` (mtmd-model.h:742 @171527522), a member of `mtmd_chatterbox`:
    /// conv transpose, source injection, 3 resblocks.
    pub const HiftUp = struct {
        up_w: ?*llama.impl.llama_c.ggml_tensor = null,
        up_b: ?*llama.impl.llama_c.ggml_tensor = null,
        source_down_w: ?*llama.impl.llama_c.ggml_tensor = null,
        source_down_b: ?*llama.impl.llama_c.ggml_tensor = null,
        source_res: HiftRes = .{},
        res_0: HiftRes = .{},
        res_1: HiftRes = .{},
        res_2: HiftRes = .{},
    };

    /// Ports `f0_conv` (mtmd-model.h:754 @171527522), a member of `mtmd_chatterbox`.
    pub const F0Conv = struct {
        w: ?*llama.impl.llama_c.ggml_tensor = null,
        b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `s3tok_block` (mtmd-model.h:760 @171527522), a member of `mtmd_chatterbox`:
    /// neox rope on q/k, fsmn memory on v.
    pub const S3tokBlock = struct {
        attn_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_q_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_q_b: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_k_w: ?*llama.impl.llama_c.ggml_tensor = null, // no bias
        attn_v_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_v_b: ?*llama.impl.llama_c.ggml_tensor = null,
        fsmn_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
        mlp_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
        mlp_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
        mlp_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
        mlp_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
        mlp_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
        mlp_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `bn` (mtmd-model.h:780 @171527522), a member of `mtmd_chatterbox`: a folded
    /// batchnorm (w/b stay null on the affine free variant).
    pub const Bn = struct {
        mean: ?*llama.impl.llama_c.ggml_tensor = null,
        @"var": ?*llama.impl.llama_c.ggml_tensor = null,
        w: ?*llama.impl.llama_c.ggml_tensor = null,
        b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `spk_res2d` (mtmd-model.h:788 @171527522), a member of `mtmd_chatterbox`: the
    /// shortcut is null on stride 1 blocks.
    pub const SpkRes2d = struct {
        conv1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        bn1: Bn = .{},
        conv2_w: ?*llama.impl.llama_c.ggml_tensor = null,
        bn2: Bn = .{},
        shortcut_w: ?*llama.impl.llama_c.ggml_tensor = null,
        shortcut_bn: Bn = .{},
    };

    /// Ports `spk_cam_layer` (mtmd-model.h:798 @171527522), a member of `mtmd_chatterbox`.
    pub const SpkCamLayer = struct {
        nl1_bn: Bn = .{},
        linear1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        nl2_bn: Bn = .{},
        local_w: ?*llama.impl.llama_c.ggml_tensor = null, // cam_layer.linear_local
        ctx1_w: ?*llama.impl.llama_c.ggml_tensor = null, // cam_layer.linear1
        ctx1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        ctx2_w: ?*llama.impl.llama_c.ggml_tensor = null, // cam_layer.linear2
        ctx2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    /// Ports `spk_cam_block` (mtmd-model.h:808 @171527522), a member of `mtmd_chatterbox`.
    pub const SpkCamBlock = struct {
        layers: std.ArrayList(SpkCamLayer) = .empty,
        transit_bn: Bn = .{},
        transit_w: ?*llama.impl.llama_c.ggml_tensor = null,
    };

    // flow encoder
    input_embedding_w: ?*llama.impl.llama_c.ggml_tensor = null, // flow.input_embedding
    embed_linear_w: ?*llama.impl.llama_c.ggml_tensor = null, // fenc.embed.out.0
    embed_linear_b: ?*llama.impl.llama_c.ggml_tensor = null,
    embed_norm_w: ?*llama.impl.llama_c.ggml_tensor = null, // fenc.embed.out.1
    embed_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    pre_conv1_w: ?*llama.impl.llama_c.ggml_tensor = null, // pre_lookahead_layer
    pre_conv1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    pre_conv2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pre_conv2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    enc: std.ArrayList(EncLayer) = .empty,
    up_conv_w: ?*llama.impl.llama_c.ggml_tensor = null, // fenc.up_layer.conv
    up_conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    up_embed_linear_w: ?*llama.impl.llama_c.ggml_tensor = null, // fenc.up_embed.out.0
    up_embed_linear_b: ?*llama.impl.llama_c.ggml_tensor = null,
    up_embed_norm_w: ?*llama.impl.llama_c.ggml_tensor = null, // fenc.up_embed.out.1
    up_embed_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    up_enc: std.ArrayList(EncLayer) = .empty,
    after_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    after_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    encoder_proj_w: ?*llama.impl.llama_c.ggml_tensor = null, // flow.encoder_proj
    encoder_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // cfm estimator
    time_mlp_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    time_mlp_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    time_mlp_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    time_mlp_2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    time_embed_mixer_w: ?*llama.impl.llama_c.ggml_tensor = null, // meanflow variant only
    est_down: EstStage = .{},
    est_mid: std.ArrayList(EstStage) = .empty,
    est_up: EstStage = .{},
    est_final_block: CausalBlock = .{},
    est_final_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    est_final_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // hift vocoder
    hift_pre_w: ?*llama.impl.llama_c.ggml_tensor = null,
    hift_pre_b: ?*llama.impl.llama_c.ggml_tensor = null,
    hift_ups: std.ArrayList(HiftUp) = .empty,
    hift_post_w: ?*llama.impl.llama_c.ggml_tensor = null,
    hift_post_b: ?*llama.impl.llama_c.ggml_tensor = null,
    f0_condnet: std.ArrayList(F0Conv) = .empty,
    f0_classifier_w: ?*llama.impl.llama_c.ggml_tensor = null,
    f0_classifier_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // s3 tokenizer
    s3tok_conv1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    s3tok_conv1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    s3tok_conv2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    s3tok_conv2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    s3tok_blocks: std.ArrayList(S3tokBlock) = .empty,
    s3tok_down_w: ?*llama.impl.llama_c.ggml_tensor = null, // quantizer._codebook.project_down
    s3tok_down_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // CAMPPlus speaker encoder
    spk_conv1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_bn1: Bn = .{},
    spk_layer1_0: SpkRes2d = .{},
    spk_layer1_1: SpkRes2d = .{},
    spk_layer2_0: SpkRes2d = .{},
    spk_layer2_1: SpkRes2d = .{},
    spk_conv2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_bn2: Bn = .{},
    spk_tdnn_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_tdnn_bn: Bn = .{},
    spk_block1: SpkCamBlock = .{},
    spk_block2: SpkCamBlock = .{},
    spk_block3: SpkCamBlock = .{},
    spk_out_bn: Bn = .{},
    spk_dense_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_dense_bn: Bn = .{},
    spk_affine_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_affine_b: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Ports `mtmd_zonos3_wav` (mtmd-model.h:900 @171527522): the zonos3 ZAC
/// codec decoder (`a.gen.wav.*`).
pub const Zonos3Wav = struct {
    /// Ports `convnext` (mtmd-model.h:901 @171527522), a member of `mtmd_zonos3_wav`.
    pub const Convnext = struct {
        dw_w: ?*llama.impl.llama_c.ggml_tensor = null, // [K, C]
        dw_b: ?*llama.impl.llama_c.ggml_tensor = null,
        norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
        norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
        pw1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        pw1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        pw2_w: ?*llama.impl.llama_c.ggml_tensor = null,
        pw2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };
    /// Ports `layer` (mtmd-model.h:911 @171527522), a member of `mtmd_zonos3_wav`.
    pub const Layer = struct {
        norm1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        norm1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        qkv_w: ?*llama.impl.llama_c.ggml_tensor = null,
        wo_w: ?*llama.impl.llama_c.ggml_tensor = null,
        attn_scale: ?*llama.impl.llama_c.ggml_tensor = null,
        norm2_w: ?*llama.impl.llama_c.ggml_tensor = null,
        norm2_b: ?*llama.impl.llama_c.ggml_tensor = null,
        ffn1_w: ?*llama.impl.llama_c.ggml_tensor = null,
        ffn2_w: ?*llama.impl.llama_c.ggml_tensor = null,
        ffn_scale: ?*llama.impl.llama_c.ggml_tensor = null,
    };
    /// Ports `stage` (mtmd-model.h:923 @171527522), a member of `mtmd_zonos3_wav`.
    pub const Stage = struct {
        in_w: ?*llama.impl.llama_c.ggml_tensor = null,
        out_w: ?*llama.impl.llama_c.ggml_tensor = null, // nullptr in the last stage
        layers: std.ArrayList(Zonos3Wav.Layer) = .empty,
    };

    sem_table: ?*llama.impl.llama_c.ggml_tensor = null, // folded through its out_proj
    sem_bias: ?*llama.impl.llama_c.ggml_tensor = null,
    sem: std.ArrayList(Convnext) = .empty,
    sem_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    sem_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    res_table: ?*llama.impl.llama_c.ggml_tensor = null, // merged
    res_bias: ?*llama.impl.llama_c.ggml_tensor = null, // [latent, n_codebooks - 1]

    stages: std.ArrayList(Stage) = .empty,

    head: std.ArrayList(Convnext) = .empty,
    head_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    head_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    head_out_w: ?*llama.impl.llama_c.ggml_tensor = null, // both iSTFT branches
    head_out_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // read on the host
    mixer: std.ArrayList(f32) = .empty, // [2, fir_kernel]
    resample: std.ArrayList(f32) = .empty, // [rs_new, rs_kernel_len]
    fir_kernel: i64 = 0,
    rs_new: i64 = 0,
    rs_kernel_len: i64 = 0,
};

/// Ports `mtmd_tiny_voca` (mtmd-model.h:955 @171527522): tiny-voca's
/// duration predictor and source-filter heads (graphs), and the small linear
/// layers between the stacks (host). The prosody and acoustic stacks are
/// loaded by libllama, see `mtmd_owned_llama_load`.
pub const TinyVoca = struct {
    /// Ports `g2p_gru` (mtmd-model.h:982 @171527522), a member of `mtmd_tiny_voca`.
    pub const G2pGru = struct {
        w_ih: std.ArrayList(f32) = .empty, // [3 * n_hidden, n_in]: reset, update, new
        w_hh: std.ArrayList(f32) = .empty, // [3 * n_hidden, n_hidden]
        b_ih: std.ArrayList(f32) = .empty,
        b_hh: std.ArrayList(f32) = .empty,
    };

    dur_conv1_w: ?*llama.impl.llama_c.ggml_tensor = null, // [3, n_embd, n_pred]
    dur_conv1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    dur_norm1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dur_norm1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    dur_conv2_w: ?*llama.impl.llama_c.ggml_tensor = null, // [3, n_pred, n_pred]
    dur_conv2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    dur_norm2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dur_norm2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    dur_out_w: ?*llama.impl.llama_c.ggml_tensor = null, // [n_pred, 2]: log(1 + frames), pause logit
    dur_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    harm_w: ?*llama.impl.llama_c.ggml_tensor = null, // [n_embd, n_cep_causal + n_cep_anti + harm_steps]
    harm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    noise_w: ?*llama.impl.llama_c.ggml_tensor = null, // [n_embd, n_noise_cep + noise_steps]
    noise_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // read on the host, row-major as in the reference
    token_class: std.ArrayList(f32) = .empty, // [n_vocab]: 0 = pause, 1 = consonant, 2 = vowel
    frame_pos_w: std.ArrayList(f32) = .empty, // [n_embd, 3]
    frame_pos_b: std.ArrayList(f32) = .empty, // [n_embd]
    prosody_head_w: std.ArrayList(f32) = .empty, // [3, n_embd]: log(F0 / 200 Hz), voiced logit, energy
    prosody_head_b: std.ArrayList(f32) = .empty,
    prosody_proj_w: std.ArrayList(f32) = .empty, // [n_embd, 3]
    prosody_proj_b: std.ArrayList(f32) = .empty,

    // unknown-word model of the phonemizer, run on the host by mtmd_gen_audio_g2p(): letters -> CMUdict phonemes
    // embedding (each letter takes n_slot positions), bidirectional GRU layers, CTC output read greedily
    g2p_embd: std.ArrayList(f32) = .empty, // [n_letter + 1, n_width], row 0 unused
    g2p_slot: std.ArrayList(f32) = .empty, // [n_slot, n_width]
    g2p_layers: std.ArrayList(G2pGru) = .empty, // forward, reverse, for each layer
    g2p_out_w: std.ArrayList(f32) = .empty, // [n_symbol + 1, 2 * n_hidden], output 0 is the CTC blank
    g2p_out_b: std.ArrayList(f32) = .empty,
    g2p_n_width: i64 = 0,
    g2p_n_hidden: i64 = 0,
};

/// Ports `mtmd_snake_vae` (mtmd-model.h:998 @171527522): the snake-activated
/// conv decoder of the DAC / Oobleck family (`a.gen.vae.*`): the yue2 VAE,
/// the minimax_music3 vocoder.
pub const SnakeVae = struct {
    /// Ports `snake` (mtmd-model.h:1000 @171527522), a member of `mtmd_snake_vae`:
    /// `x + beta * sin(alpha * x)^2`, alpha and beta folded at conversion.
    pub const Snake = struct {
        alpha: ?*llama.impl.llama_c.ggml_tensor = null,
        beta: ?*llama.impl.llama_c.ggml_tensor = null,
    };
    /// Ports `res_unit` (mtmd-model.h:1004 @171527522), a member of `mtmd_snake_vae`.
    pub const ResUnit = struct {
        act1: Snake = .{},
        conv1_w: ?*llama.impl.llama_c.ggml_tensor = null, // k = 7, dilated
        conv1_b: ?*llama.impl.llama_c.ggml_tensor = null,
        act2: Snake = .{},
        conv2_w: ?*llama.impl.llama_c.ggml_tensor = null, // k = 1
        conv2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    };
    /// Ports `block` (mtmd-model.h:1012 @171527522), a member of `mtmd_snake_vae`.
    pub const Block = struct {
        act: Snake = .{},
        up_w: ?*llama.impl.llama_c.ggml_tensor = null, // ConvTranspose1d, k = 2 * stride
        up_b: ?*llama.impl.llama_c.ggml_tensor = null,
        res: std.ArrayList(ResUnit) = .empty,
    };

    in_proj_w: ?*llama.impl.llama_c.ggml_tensor = null, // optional k = 1 conv before conv_in
    in_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    blocks: std.ArrayList(Block) = .empty,
    post: Snake = .{},
    out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    out_b: ?*llama.impl.llama_c.ggml_tensor = null, // optional

    /// Ports `ratio` (mtmd-model.h:1029 @171527522), a member of
    /// `mtmd_snake_vae`: output samples per latent frame.
    pub fn ratio(self: *const SnakeVae) i64 {
        var r: i64 = 1;
        for (self.blocks.items) |blk| r *= @divTrunc(blk.up_w.?.ne[0], 2);
        return r;
    }

    /// Ports `n_latent` (mtmd-model.h:1036 @171527522), a member of `mtmd_snake_vae`.
    pub fn nLatent(self: *const SnakeVae) i64 {
        return (self.in_proj_w orelse self.in_w).?.ne[1];
    }
};

/// Ports `mtmd_yue2` (mtmd-model.h:1043 @171527522): the projections of the
/// yue2 flow-matching NAR (`a.gen.nar.*`); the VAE is `Model.snake_vae`, the
/// NAR transformer layers are loaded by libllama (`mtmd_yue2_nar_load`).
pub const Yue2 = struct {
    inp_w: ?*llama.impl.llama_c.ggml_tensor = null, // latent -> backbone embd
    inp_b: ?*llama.impl.llama_c.ggml_tensor = null,
    out_w: ?*llama.impl.llama_c.ggml_tensor = null, // backbone hidden -> velocity
    out_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // time embedder MLP, read on the host
    time0_w: std.ArrayList(f32) = .empty, // [256, n_embd]
    time0_b: std.ArrayList(f32) = .empty,
    time2_w: std.ArrayList(f32) = .empty, // [n_embd, n_embd]
    time2_b: std.ArrayList(f32) = .empty,
};

/// Ports `mtmd_music3` (mtmd-model.h:1058 @171527522): the minimax_music3
/// condition encoder (`a.gen.cond.*`) and flow-matching DiT
/// (`a.gen.flow.*`); the depth decoder is the generic `a.gen.code.*` layers,
/// the vocoder is `Model.snake_vae`.
pub const Music3 = struct {
    cond_layer_w: ?*llama.impl.llama_c.ggml_tensor = null, // mix of the hidden states of a frame, softmax and scale folded in
    cond_w: ?*llama.impl.llama_c.ggml_tensor = null, // k = 3 conv
    cond_b: ?*llama.impl.llama_c.ggml_tensor = null,
    time_freq: ?*llama.impl.llama_c.ggml_tensor = null, // random Fourier features, 2 * pi folded in
    time_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    time_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    time_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    time_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    pre_w: ?*llama.impl.llama_c.ggml_tensor = null, // k = 1 conv over [latent, zeros, cond], residual
    proj_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    proj_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    post_w: ?*llama.impl.llama_c.ggml_tensor = null, // k = 1 conv, residual
    dit: std.ArrayList(Layer) = .empty,
};

/// Ports `mtmd_voxcpm2` (mtmd-model.h:1077 @171527522): voxcpm2's LocEnc,
/// LocDiT projections, FSQ, residual LM fusion, stop head and the causal
/// AudioVAE; the LocDiT layers are `Model.layers`, the residual LM layers
/// are loaded by libllama (`mtmd_voxcpm2_res_load`).
pub const Voxcpm2 = struct {
    rope_factors: ?*llama.impl.llama_c.ggml_tensor = null, // LongRoPE factors of LocEnc and LocDiT

    // LocEnc: [special token, patch latents] -> output of the special token -> backbone input row
    enc_layers: std.ArrayList(Layer) = .empty,
    enc_special: ?*llama.impl.llama_c.ggml_tensor = null,
    enc_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    enc_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    enc_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    enc_to_lm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    enc_to_lm_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // LocDiT: [lm, res, time, cond patch, noisy patch] -> velocity of the noisy patch
    dit_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dit_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    dit_cond_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dit_cond_b: ?*llama.impl.llama_c.ggml_tensor = null,
    dit_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dit_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    time0_w: ?*llama.impl.llama_c.ggml_tensor = null, // time_mlp, the constant dt term is folded into time1_b
    time0_b: ?*llama.impl.llama_c.ggml_tensor = null,
    time1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    time1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    lm_to_dit_w: ?*llama.impl.llama_c.ggml_tensor = null,
    lm_to_dit_b: ?*llama.impl.llama_c.ggml_tensor = null,
    res_to_dit_w: ?*llama.impl.llama_c.ggml_tensor = null,
    res_to_dit_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // backbone hidden state: FSQ (audio rows), residual LM input, stop head
    fsq_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    fsq_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    fsq_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    fsq_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    fusion_w: ?*llama.impl.llama_c.ggml_tensor = null,
    fusion_b: ?*llama.impl.llama_c.ggml_tensor = null,
    stop_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    stop_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    stop_head_w: ?*llama.impl.llama_c.ggml_tensor = null,

    // AudioVAE decoder (gen): depthwise conv, conv k = 1, upsample blocks with a sample-rate scale and bias, Snake, conv
    dec_in_dw_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dec_in_dw_b: ?*llama.impl.llama_c.ggml_tensor = null,
    dec_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dec_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    dec_sr_scale: std.ArrayList(?*llama.impl.llama_c.ggml_tensor) = .empty,
    dec_sr_bias: std.ArrayList(?*llama.impl.llama_c.ggml_tensor) = .empty,
    dec: std.ArrayList(Code2Wav.DacBlock) = .empty,
    dec_post_alpha: ?*llama.impl.llama_c.ggml_tensor = null,
    dec_post_beta: ?*llama.impl.llama_c.ggml_tensor = null,
    dec_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    dec_out_b: ?*llama.impl.llama_c.ggml_tensor = null,

    // AudioVAE encoder (spkenc): conv, downsample blocks (residual units, Snake, strided conv), fc_mu
    enc_conv_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    enc_conv_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    enc: std.ArrayList(Code2Wav.DacBlock) = .empty,
    enc_mu_w: ?*llama.impl.llama_c.ggml_tensor = null,
    enc_mu_b: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Ports `mtmd_vocos` (mtmd-model.h:1137 @171527522): soprano's Vocos decoder.
pub const Vocos = struct {
    input_w: ?*llama.impl.llama_c.ggml_tensor = null,
    input_b: ?*llama.impl.llama_c.ggml_tensor = null,
    norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    output_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    output_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    output_w: ?*llama.impl.llama_c.ggml_tensor = null,
    output_b: ?*llama.impl.llama_c.ggml_tensor = null,
    blocks: std.ArrayList(Code2Wav.UpsampleBlock) = .empty,
};

/// Ports `clamp_info` (mtmd-model.h:1538 @171527522), a member of `mtmd_model`: the clamp
/// bounds of a Gemma4ClippableLinear.
pub const ClampInfo = struct {
    inp_max: f32,
    inp_min: f32,
    out_max: f32,
    out_min: f32,
};

/// Ports `audio_patch` (mtmd-model.h:1189 @171527522), a member of `mtmd_model`:
/// one patch embedder per audio pyramid stage (muse-spark).
pub const AudioPatch = struct {
    proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// A `std::map<ggml_backend_dev_t, size_t>`: by device pointer, ascending.
pub const DevSizeMap = struct {
    items: std.ArrayList(struct { dev: llama.impl.llama_c.ggml_backend_dev_t, size: usize }) = .empty,

    pub fn add(self: *DevSizeMap, dev: llama.impl.llama_c.ggml_backend_dev_t, n: usize) !void {
        const key = @intFromPtr(dev);
        var i: usize = 0;
        while (i < self.items.items.len) : (i += 1) {
            const k = @intFromPtr(self.items.items[i].dev);
            if (k == key) {
                self.items.items[i].size += n;
                return;
            }
            if (k > key) break;
        }
        try self.items.insert(std.heap.c_allocator, i, .{ .dev = dev, .size = n });
    }

    pub fn clear(self: *DevSizeMap) void {
        self.items.clearRetainingCapacity();
    }

    pub fn deinit(self: *DevSizeMap) void {
        self.items.deinit(std.heap.c_allocator);
    }
};

/// Ports `mtmd_drama3_layer` (mtmd-model.h:891 @171527522): the drama3
/// tower's extra tensors around the generic block.
pub const Drama3Layer = struct {
    enorm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    hnorm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    eh_proj_w: ?*llama.impl.llama_c.ggml_tensor = null, // [code embd; hidden] -> hidden
    embd_w: ?*llama.impl.llama_c.ggml_tensor = null,
    out_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
};

/// Ports `mtmd_model` (mtmd-model.h:1150 @171527522): the weights and hparams
/// of one modality of an mmproj file, read-only once loaded. It
/// owns its weights.
pub const Model = struct {
    modality: mod.impl.Modality = .vision,
    proj_type: mod.names.ProjectorType = .mlp,
    hparams: Hparams = .{},

    // runtime requirements declared by the model, applied by mtmd_subcontext
    max_nodes: c_int = 8192,
    flash_attn_auto: bool = true, // false: MTMD_FLASH_ATTN_TYPE_AUTO resolves to disabled

    // weights
    ctx_data: ?*llama.impl.llama_c.ggml_context = null,
    buf: llama.impl.llama_c.ggml_backend_buffer_t = null,
    mem_weights: DevSizeMap = .{},

    layers: std.ArrayList(Layer) = .empty,

    // one patch embedder per audio pyramid stage (muse-spark)
    a_patches: std.ArrayList(AudioPatch) = .empty,

    n_deepstack_layers: i32 = 0, // used by Qwen3-VL, calculated from mtmd_layer

    mobilenet_blocks: std.ArrayList(MobilenetV5Block) = .empty,
    mobilenet_stage_ends: std.ArrayList(c_int) = .empty,
    yasa_stages: std.ArrayList(Yasa2Stage) = .empty,
    mm_a_local_layers: std.ArrayList(Layer) = .empty,

    // qwen3tts code2wav: RVQ codes -> raw PCM
    c2w: Code2Wav = .{},
    drama3_layers: std.ArrayList(Drama3Layer) = .empty,
    zonos3: Zonos3Wav = .{},
    yue2: Yue2 = .{},
    voxcpm2: Voxcpm2 = .{},
    music3: Music3 = .{},
    snake_vae: SnakeVae = .{}, // yue2, minimax_music3
    tiny_voca: TinyVoca = .{},
    // pocket-tts: SEANet stack, shared by the encoder (speaker path) and the decoder (gen path)
    seanet: Seanet = .{},

    // vibevoice-asr: acoustic and semantic encoders
    cnx_enc: [2]CnxEncoder = .{ .{}, .{} },
    // pocket-tts: flow-matching decoder, backbone hidden state -> next latent
    flow: FlowNet = .{},
    gen_tfm_layers: std.ArrayList(Layer) = .empty, // mimi decoder_transformer

    // chatterbox flow encoder, cfm estimator, hift vocoder, s3 tokenizer and CAMPPlus speaker encoder
    cbx: Chatterbox = .{},

    // chatterbox tensors read on the host, see cbx_read_tensor(); keys owned
    cbx_tensors: std.StringHashMapUnmanaged(?*llama.impl.llama_c.ggml_tensor) = .empty,
    zonos3_spk: std.StringHashMapUnmanaged(?*llama.impl.llama_c.ggml_tensor) = .empty, // a.spk.*, keys owned
    // predefined voices, no rows if the voice is named in the prompt (lfm3a)
    gen_voices: mod.impl.GenVoiceMap = .{},
    // soprano: Vocos decoder, hidden states -> STFT coefficients
    vocos: Vocos = .{},

    n_sam_layers: i32 = 12, // used by deepseek-ocr sam encoder
    sam_layers: std.ArrayList(Layer) = .empty,

    // nemotron transcribe: speaker expert, Sortformer head, fusion
    spk_layers: std.ArrayList(Layer) = .empty,
    spk_inp_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_pre_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_pre_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_post_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_post_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_head_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_head_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_head_up_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_head_up_b: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_head_fc1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_head_fc1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_head_fc2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_head_fc2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    fusion_asr_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    fusion_asr_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    fusion_spk_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    fusion_spk_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    fusion_spk_kernel: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_sil_emb: std.ArrayList(f32) = .empty,

    // lfm2 audio
    pre_encode_conv_X_w: [7]?*llama.impl.llama_c.ggml_tensor = @splat(null),
    pre_encode_conv_X_b: [7]?*llama.impl.llama_c.ggml_tensor = @splat(null),

    // gemma4 Gemma4ClippableLinear, by tensor name
    clamp_info_map: std.StringHashMapUnmanaged(ClampInfo) = .empty,

    // gemma4 audio conformer
    sscp_conv_w: [2]?*llama.impl.llama_c.ggml_tensor = @splat(null),
    sscp_conv_b: [2]?*llama.impl.llama_c.ggml_tensor = @splat(null),
    sscp_norm_w: [2]?*llama.impl.llama_c.ggml_tensor = @splat(null),

    // qformer projector(s)
    qf_proj_blocks: std.ArrayList(QfBlock) = .empty,

    // embeddings
    class_embedding: ?*llama.impl.llama_c.ggml_tensor = null,
    class_position_embedding: ?*llama.impl.llama_c.ggml_tensor = null,
    patch_embeddings_0: ?*llama.impl.llama_c.ggml_tensor = null,
    patch_embeddings_1: ?*llama.impl.llama_c.ggml_tensor = null, // additional patch kernel; interpretation is model-specific (Qwen2VL, Nemotron Omni)
    patch_bias: ?*llama.impl.llama_c.ggml_tensor = null,
    position_embeddings: ?*llama.impl.llama_c.ggml_tensor = null,
    rope_freqs: ?*llama.impl.llama_c.ggml_tensor = null,
    norm_embd_w: ?*llama.impl.llama_c.ggml_tensor = null,
    norm_embd_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // "indexed" patch embedding norms
    patch_norm_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    patch_norm_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    patch_norm_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    patch_norm_2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    patch_norm_3_w: ?*llama.impl.llama_c.ggml_tensor = null,
    patch_norm_3_b: ?*llama.impl.llama_c.ggml_tensor = null,
    pre_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pre_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
    post_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
    post_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_fc_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_fc_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_ffn_up_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_ffn_up_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_ffn_gate_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_ffn_gate_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_ffn_down_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_ffn_down_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_post_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_post_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // LLaVA projection
    mm_input_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_input_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_0_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_0_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_merger_fc1_w: ?*llama.impl.llama_c.ggml_tensor = null, // minimax-m3
    mm_merger_fc1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_merger_fc2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_merger_fc2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    image_newline: ?*llama.impl.llama_c.ggml_tensor = null,
    view_seperator: ?*llama.impl.llama_c.ggml_tensor = null,
    tok_embd_sep: ?*llama.impl.llama_c.ggml_tensor = null, // [n_embd_text, n_sep] rows of the text model tok_embd (MiniCPM-V 4.7)
    // Yi type models with mlp+normalization projection
    mm_1_w: ?*llama.impl.llama_c.ggml_tensor = null, // Yi type models have 0, 1, 3, 4
    mm_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_3_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_3_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_4_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_4_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_5_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_5_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_6_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_6_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // GLMV-Edge projection
    mm_model_adapter_conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_adapter_conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // MobileVLM projection
    mm_model_mlp_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_mlp_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_mlp_3_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_mlp_3_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_0_0_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_0_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_0_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_1_fc1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_1_fc1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_1_fc2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_1_fc2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_2_0_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_2_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_1_block_2_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_0_0_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_0_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_0_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_1_fc1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_1_fc1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_1_fc2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_1_fc2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_2_0_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_2_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_block_2_block_2_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // MobileVLM_V2 projection
    mm_model_mlp_0_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_mlp_0_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_mlp_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_mlp_2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_peg_0_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_peg_0_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // MINICPMV projection
    mm_model_pos_embed_k: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_query: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_proj: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_kv_proj: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_attn_q_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_attn_q_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_attn_k_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_attn_k_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_attn_v_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_attn_v_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_attn_o_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_attn_o_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_ln_q_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_ln_q_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_ln_kv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_ln_kv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_ln_post_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_model_ln_post_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // MiniCPM-V 4.6 ViT merger (window self-attention + ViT MLP downsample)
    vit_merger_ln1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_ln1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_attn_q_w: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_attn_q_b: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_attn_k_w: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_attn_k_b: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_attn_v_w: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_attn_v_b: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_attn_o_w: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_attn_o_b: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_ds_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_ds_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_ds_up_w: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_ds_up_b: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_ds_down_w: ?*llama.impl.llama_c.ggml_tensor = null,
    vit_merger_ds_down_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // gemma3
    mm_input_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_soft_emb_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // mobilenetv5 for gemma3n
    mobilenet_stem_conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mobilenet_stem_conv_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mobilenet_stem_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_post_proj_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // Multi-Scale Fusion Adapter (MSFA) components
    msfa_concat_conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    msfa_concat_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    msfa_ffn_expand_w: ?*llama.impl.llama_c.ggml_tensor = null,
    msfa_ffn_project_w: ?*llama.impl.llama_c.ggml_tensor = null,
    msfa_ffn_expand_bn: ?*llama.impl.llama_c.ggml_tensor = null,
    msfa_ffn_project_bn: ?*llama.impl.llama_c.ggml_tensor = null,
    // yasa2
    yasa_patch_w: ?*llama.impl.llama_c.ggml_tensor = null,
    yasa_patch_b: ?*llama.impl.llama_c.ggml_tensor = null,
    yasa_patch_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
    yasa_patch_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
    yasa_backbone_ln_w: ?*llama.impl.llama_c.ggml_tensor = null,
    yasa_backbone_ln_b: ?*llama.impl.llama_c.ggml_tensor = null,
    yasa_vision_pos_embed: ?*llama.impl.llama_c.ggml_tensor = null,
    // lfm3vl
    lfm3vl_embedding_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // pixtral, glm4v
    token_embd_img_break: ?*llama.impl.llama_c.ggml_tensor = null,

    // deepseek4v sentinel embeddings (image_newline is reused for IMAGE_NEW_LINE)
    token_embd_img_start: ?*llama.impl.llama_c.ggml_tensor = null,
    token_embd_img_end: ?*llama.impl.llama_c.ggml_tensor = null,
    token_embd_img_pad: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_patch_merger_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_patch_merger_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // ultravox / whisper encoder
    conv1d_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv1d_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    conv1d_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv1d_2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_norm_pre_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_norm_pre_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_norm_mid_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // mimo-audio-tokenizer: post-transformer downsample + RVQ codebook
    // higgs-audio: depthwise downsample conv of the projector
    downsample_conv_w: ?*llama.impl.llama_c.ggml_tensor = null,
    downsample_conv_b: ?*llama.impl.llama_c.ggml_tensor = null, // higgs-audio only
    downsample_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    downsample_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    rvq_codebook: ?*llama.impl.llama_c.ggml_tensor = null, // merged 3D [n_q, max_bins, dim]
    // mimo-v2.5: text-side RVQ code embedding ("text codebook")
    mm_a_code_embd: ?*llama.impl.llama_c.ggml_tensor = null, // merged 3D [n_channels, vocab, dim]
    // mimo-v2.5: LLM-side connector (input_local_transformer, separate from the
    // audio_tokenizer's own encoder `layers`)
    mm_a_local_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // qwen3a
    conv2d_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv2d_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    conv2d_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv2d_2_b: ?*llama.impl.llama_c.ggml_tensor = null,
    conv2d_3_w: ?*llama.impl.llama_c.ggml_tensor = null,
    conv2d_3_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // qwen3tts speaker encoder (ECAPA-TDNN)
    // reused tensors: stem conv is conv1d_1_w/b, feature aggregation is conv_out_w/b, output proj is mm_fc_w/b
    spk_asp_attn_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_asp_attn_b: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_asp_tdnn_w: ?*llama.impl.llama_c.ggml_tensor = null,
    spk_asp_tdnn_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // qwen3tts code_predictor
    gen_code_proj_in_w: ?*llama.impl.llama_c.ggml_tensor = null, // small_to_mtp_projection
    gen_code_proj_in_b: ?*llama.impl.llama_c.ggml_tensor = null,
    gen_code_embd_w: ?*llama.impl.llama_c.ggml_tensor = null, // per-codebook embedding, merged 3D
    gen_code_head_w: ?*llama.impl.llama_c.ggml_tensor = null, // per-codebook output head, merged 3D
    gen_code_out_embd_w: ?*llama.impl.llama_c.ggml_tensor = null, // codebook-0 embedding, fed back into the talker
    gen_code_norm_w: ?*llama.impl.llama_c.ggml_tensor = null, // final norm
    gen_code_tok_embd_w: ?*llama.impl.llama_c.ggml_tensor = null, // fish_s2: input embedding shared by all codebooks
    // lfm3a depthformer (MaskGIT)
    gen_code_head_norm_w: ?*llama.impl.llama_c.ggml_tensor = null, // per-codebook norm before the tied head, merged 2D
    gen_code_mask_embd: ?*llama.impl.llama_c.ggml_tensor = null,

    // qwen3tts reference encoder: reference clip -> RVQ codes, uses seanet and downsample_w too
    ref_enc_layers: std.ArrayList(Layer) = .empty,
    ref_quant_first_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ref_quant_first_cb: ?*llama.impl.llama_c.ggml_tensor = null,
    ref_quant_rest_in_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ref_quant_rest_cb: ?*llama.impl.llama_c.ggml_tensor = null, // acoustic codebooks, merged 3D
    // qwen3tts code2wav: RVQ codes -> raw PCM
    // pocket-tts: SEANet stack, shared by the encoder (speaker path) and the decoder (gen path)
    // pocket-tts: voice latent -> backbone embd (speaker path)
    spk_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    downsample_w: ?*llama.impl.llama_c.ggml_tensor = null,
    // pocket-tts: flow-matching decoder, backbone hidden state -> next latent
    gen_out_eos_w: ?*llama.impl.llama_c.ggml_tensor = null,
    gen_out_eos_b: ?*llama.impl.llama_c.ggml_tensor = null,
    gen_input_lin_w: ?*llama.impl.llama_c.ggml_tensor = null, // latent -> backbone embd
    gen_emb_mean: ?*llama.impl.llama_c.ggml_tensor = null,
    gen_emb_std: ?*llama.impl.llama_c.ggml_tensor = null,
    gen_quant_out_w: ?*llama.impl.llama_c.ggml_tensor = null, // latent -> decoder dim
    gen_upsample_w: ?*llama.impl.llama_c.ggml_tensor = null, // depthwise convtr, frame rate -> encoder frame rate
    // cogvlm
    mm_post_fc_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_post_fc_norm_b: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_h_to_4h_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_gate_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_4h_to_h_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_boi: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_eoi: ?*llama.impl.llama_c.ggml_tensor = null,
    // hunyuanvl perceiver
    mm_pre_norm_w: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_img_begin: ?*llama.impl.llama_c.ggml_tensor = null,
    mm_img_end: ?*llama.impl.llama_c.ggml_tensor = null,
    // deepseek ocr sam
    patch_embed_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    patch_embed_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    pos_embed: ?*llama.impl.llama_c.ggml_tensor = null,
    neck_0_w: ?*llama.impl.llama_c.ggml_tensor = null,
    neck_1_w: ?*llama.impl.llama_c.ggml_tensor = null,
    neck_1_b: ?*llama.impl.llama_c.ggml_tensor = null,
    neck_2_w: ?*llama.impl.llama_c.ggml_tensor = null,
    neck_3_w: ?*llama.impl.llama_c.ggml_tensor = null,
    neck_3_b: ?*llama.impl.llama_c.ggml_tensor = null,
    net_2: ?*llama.impl.llama_c.ggml_tensor = null,
    net_3: ?*llama.impl.llama_c.ggml_tensor = null,
    // deepseek-ocr-2
    resample_query_768: ?*llama.impl.llama_c.ggml_tensor = null,
    resample_query_1024: ?*llama.impl.llama_c.ggml_tensor = null,
    // lfm2 audio
    pre_encode_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    pre_encode_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // gemma4
    std_bias: ?*llama.impl.llama_c.ggml_tensor = null,
    std_scale: ?*llama.impl.llama_c.ggml_tensor = null,
    // Gemma4ClippableLinear
    // gemma4 audio conformer
    sscp_inp_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    sscp_inp_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    audio_out_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    audio_out_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // granite_speech encoder
    inp_proj_w: ?*llama.impl.llama_c.ggml_tensor = null,
    inp_proj_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ctc_out_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ctc_out_b: ?*llama.impl.llama_c.ggml_tensor = null,
    ctc_out_mid_w: ?*llama.impl.llama_c.ggml_tensor = null,
    ctc_out_mid_b: ?*llama.impl.llama_c.ggml_tensor = null,
    // qformer projector(s)

    /// The C++'s destructor, as far as the port owns heap memory: the weights
    /// buffer before its context, then the maps and lists.
    pub fn deinit(self: *Model) void {
        if (self.buf != null) llama.impl.llama_c.ggml_backend_buffer_free(self.buf);
        self.buf = null;
        if (self.ctx_data != null) llama.impl.llama_c.ggml_free(self.ctx_data);
        self.ctx_data = null;
        self.mem_weights.deinit();
        self.hparams.deinit();
        self.gen_voices.deinit();
        var it = self.cbx_tensors.keyIterator();
        while (it.next()) |k| std.heap.c_allocator.free(k.*);
        self.cbx_tensors.deinit(std.heap.c_allocator);
        var it2 = self.zonos3_spk.keyIterator();
        while (it2.next()) |k| std.heap.c_allocator.free(k.*);
        self.zonos3_spk.deinit(std.heap.c_allocator);
        self.spk_sil_emb.deinit(std.heap.c_allocator);
        self.drama3_layers.deinit(std.heap.c_allocator);
    }

    /// Ports `has_ref_encoder` (mtmd-model.h:1423 @171527522), a member of `mtmd_model`.
    pub fn hasRefEncoder(self: *const Model) bool {
        return self.ref_quant_rest_cb != null;
    }

    /// Ports `audio_has_avgpool` (mtmd-model.h:1565 @171527522), a member of `mtmd_model`.
    pub fn audioHasAvgpool(self: *const Model) bool {
        return self.proj_type == .qwen2a or self.proj_type == .higgs_audio or self.proj_type == .voxtral or self.proj_type == .music_flamingo;
    }

    /// Ports `audio_has_stack_frames` (mtmd-model.h:1572 @171527522), a member of `mtmd_model`.
    pub fn audioHasStackFrames(self: *const Model) bool {
        return self.proj_type == .ultravox or self.proj_type == .voxtral or self.proj_type == .meralion;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    mod.impl.refAllDeep(@This());
}
