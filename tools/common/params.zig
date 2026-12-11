//! `common_params`: what the tools' command lines set.
//!
//! # Provenance
//!
//! Ports `common_cpu_params`, `common_params_sampling`, `common_params_model`
//! and `common_params` from `llama.cpp/common/common.h` (v1.1.1,
//! `1579b0254`) -- the members the tools' options and the tools themselves
//! touch, with upstream's defaults, and the server's: its block of
//! `common_params`, `common_params_speculative` with its draft and n-gram
//! sub-structs, and the reasoning and chat-template members its options set.
//! The CLI's interactive members (`interactive`, `prompt_cache_all`, ...),
//! the debug, retrieval, passkey, diffusion and finetune members are left
//! out: no ported tool's option reaches them.
//!
//! # Ownership
//!
//! Every string and list is the arena's that `Params.init` takes: a tool
//! parses once, runs, and exits.

const std = @import("std");
const llama = @import("llama");

/// Ports `llama_example` (common/common.h:89 @1579b0254).
pub const Example = enum(c_int) {
    batched,
    debug,
    common,
    speculative,
    completion,
    cli,
    embedding,
    perplexity,
    retrieval,
    passkey,
    imatrix,
    bench,
    server,
    cvector_generator,
    export_lora,
    mtmd,
    lookup,
    parallel,
    tts,
    diffusion,
    finetune,
    fit_params,
    results,
    export_graph_ops,
    download,
    tokenize,
};

/// Ports `common_sampler_type` (common/common.h:120 @1579b0254).
pub const SamplerType = enum(c_int) {
    none = 0,
    dry = 1,
    top_k = 2,
    top_p = 3,
    min_p = 4,
    typical_p = 6,
    temperature = 7,
    xtc = 8,
    infill = 9,
    penalties = 10,
    top_n_sigma = 11,
    adaptive_p = 12,

    /// Ports `common_sampler_type_to_chr` (sampling.cpp:937 @1579b0254).
    pub fn toChr(self: SamplerType) u8 {
        return switch (self) {
            .dry => 'd',
            .top_k => 'k',
            .typical_p => 'y',
            .top_p => 'p',
            .top_n_sigma => 's',
            .min_p => 'm',
            .temperature => 't',
            .xtc => 'x',
            .infill => 'i',
            .penalties => 'e',
            .adaptive_p => 'a',
            else => '?',
        };
    }

    /// Ports `common_sampler_type_to_str` (sampling.cpp:954 @1579b0254).
    pub fn toStr(self: SamplerType) []const u8 {
        return switch (self) {
            .dry => "dry",
            .top_k => "top_k",
            .typical_p => "typ_p",
            .top_p => "top_p",
            .top_n_sigma => "top_n_sigma",
            .min_p => "min_p",
            .temperature => "temperature",
            .xtc => "xtc",
            .infill => "infill",
            .penalties => "penalties",
            .adaptive_p => "adaptive_p",
            else => "",
        };
    }
};

/// Ports `common_params_sampling_config` (common/common.h:161 @1579b0254).
pub const SamplingConfig = struct {
    pub const samplers: u64 = 1 << 0;
    pub const top_k: u64 = 1 << 1;
    pub const top_p: u64 = 1 << 2;
    pub const min_p: u64 = 1 << 3;
    pub const xtc_probability: u64 = 1 << 4;
    pub const xtc_threshold: u64 = 1 << 5;
    pub const temp: u64 = 1 << 6;
    pub const penalty_last_n: u64 = 1 << 7;
    pub const penalty_repeat: u64 = 1 << 8;
    pub const mirostat: u64 = 1 << 9;
    pub const mirostat_tau: u64 = 1 << 10;
    pub const mirostat_eta: u64 = 1 << 11;
};

/// Ports `dimre_method` (common/common.h:137 @1579b0254).
pub const DimreMethod = enum { pca, mean };

/// Ports `common_grammar_type` (common/common.h:194 @1579b0254).
pub const GrammarType = enum { none, user, output_format, tool_calls };

/// Ports `common_speculative_type` (common/common.h:176 @1579b0254).
pub const SpeculativeType = enum(c_int) {
    none, // no speculative decoding
    draft_simple, // standalone draft model speculative decoding
    draft_eagle3, // Eagle3 speculative decoding
    draft_mtp, // Multi-token prediction
    draft_dflash, // DFlash speculative decoding
    draft_dspark, // DSpark speculative decoding (DFlash + Markov head)
    draft_dflash2, // DFlash2 speculative decoding (DFlash + selector)
    draft_lilicorr, // LiliCorr speculative decoding (DFlash + scorer)
    ngram_simple, // simple self-speculative decoding based on n-grams
    ngram_map_k, // self-speculative decoding with n-gram keys only
    ngram_map_k4v, // self-speculative decoding with n-gram keys and 4 m-gram values
    ngram_mod,
    ngram_cache, // self-speculative decoding with 3-level n-gram cache
    count, // number of types, unknown type

    /// Ports `common_speculative_type_to_str` (speculative.cpp:2935 @1579b0254).
    pub fn toStr(self: SpeculativeType) []const u8 {
        return switch (self) {
            .none => "none",
            .draft_simple => "draft-simple",
            .draft_eagle3 => "draft-eagle3",
            .draft_mtp => "draft-mtp",
            .draft_dflash => "draft-dflash",
            .draft_dspark => "draft-dspark",
            .draft_dflash2 => "draft-dflash2",
            .draft_lilicorr => "draft-lilicorr",
            .ngram_simple => "ngram-simple",
            .ngram_map_k => "ngram-map-k",
            .ngram_map_k4v => "ngram-map-k4v",
            .ngram_mod => "ngram-mod",
            .ngram_cache => "ngram-cache",
            .count => "unknown",
        };
    }
};

/// Ports `common_reasoning_format` (common/common.h:448 @1579b0254).
pub const ReasoningFormat = enum(c_int) {
    none,
    auto, // Same as deepseek, using `message.reasoning_content`
    deepseek_legacy, // Extract thinking tag contents and return as `message.reasoning_content`, or leave inline in <think> tags in stream mode
    deepseek, // Extract thinking tag contents and return as `message.reasoning_content`, including in streaming deltas.
};

/// A `std::set<std::string>`: unique, in byte order, as `std::less`
/// orders them.
pub const StringSet = struct {
    items: std.ArrayList([]const u8) = .empty,

    /// `insert`: adds `s` where it sorts, unless it is there already.
    pub fn insert(self: *StringSet, a: std.mem.Allocator, s: []const u8) !void {
        var i: usize = 0;
        while (i < self.items.items.len) : (i += 1) {
            switch (std.mem.order(u8, self.items.items[i], s)) {
                .lt => {},
                .eq => return,
                .gt => break,
            }
        }
        try self.items.insert(a, i, s);
    }

    /// `empty`.
    pub fn isEmpty(self: *const StringSet) bool {
        return self.items.items.len == 0;
    }
};

/// A `std::map<std::string, std::string>`: keyed in byte order.
pub const StringMap = struct {
    pub const Entry = struct { key: []const u8, value: []const u8 };
    entries: std.ArrayList(Entry) = .empty,

    /// `operator[](key) = value`.
    pub fn put(self: *StringMap, a: std.mem.Allocator, key: []const u8, value: []const u8) !void {
        var i: usize = 0;
        while (i < self.entries.items.len) : (i += 1) {
            switch (std.mem.order(u8, self.entries.items[i].key, key)) {
                .lt => {},
                .eq => {
                    self.entries.items[i].value = value;
                    return;
                },
                .gt => break,
            }
        }
        try self.entries.insert(a, i, .{ .key = key, .value = value });
    }

    /// `count(key) != 0`.
    pub fn contains(self: *const StringMap, key: []const u8) bool {
        for (self.entries.items) |e| if (std.mem.eql(u8, e.key, key)) return true;
        return false;
    }

    /// `erase(key)`.
    pub fn erase(self: *StringMap, key: []const u8) void {
        for (self.entries.items, 0..) |e, i| if (std.mem.eql(u8, e.key, key)) {
            _ = self.entries.orderedRemove(i);
            return;
        };
    }
};

/// Ports `common_cpu_params` (common/common.h:73 @1579b0254).
pub const CpuParams = struct {
    n_threads: i32 = -1,
    cpumask: [llama.impl.llama_c.GGML_MAX_N_THREADS]bool = @splat(false), // CPU affinity mask.
    mask_valid: bool = false, // Default: any CPU
    priority: llama.impl.llama_c.ggml_sched_priority = llama.impl.llama_c.GGML_SCHED_PRIO_NORMAL,
    strict_cpu: bool = false, // Use strict CPU placement
    poll: u32 = 50, // Polling (busywait) level (0 - no polling, 100 - mostly polling)
};

/// Ports `common_adapter_lora_info` (common/common.h:55 @1579b0254).
pub const LoraInfo = struct {
    path: [:0]const u8,
    scale: f32,
    task_name: []const u8 = "",
    prompt_prefix: []const u8 = "",
    ptr: ?*llama.impl.llama_c.llama_adapter_lora = null,
};

/// Ports `common_control_vector_load_info` (common/common.h:1269 @1579b0254).
pub const ControlVectorLoadInfo = struct {
    strength: f32,
    fname: [:0]const u8,
};

/// Ports `common_grammar_trigger_type` (common/common.h:148 @1579b0254).
pub const GrammarTriggerType = enum(c_int) { token, word, pattern, pattern_full, _ };

/// Ports `common_grammar_trigger` (common/common.h:155 @1579b0254).
pub const GrammarTrigger = struct {
    type: GrammarTriggerType,
    value: []const u8 = "",
    token: llama.impl.llama_c.llama_token = llama.impl.llama_c.LLAMA_TOKEN_NULL,
};

/// Ports `common_params_sampling` (common/common.h:231 @1579b0254): the
/// members an option sets, and those the server fills in per request and
/// `common_sampler_init` reads.
pub const Sampling = struct {
    seed: u32 = llama.impl.llama_c.LLAMA_DEFAULT_SEED, // the seed used to initialize llama_sampler
    n_prev: i32 = 64, // number of previous tokens to remember
    n_probs: i32 = 0, // if greater than 0, output the probabilities of top n_probs tokens.
    min_keep: i32 = 0, // 0 = disabled, otherwise samplers should return at least min_keep tokens
    top_k: i32 = 40, // <= 0 to use vocab size
    top_p: f32 = 0.95, // 1.0 = disabled
    min_p: f32 = 0.05, // 0.0 = disabled
    xtc_probability: f32 = 0.00, // 0.0 = disabled
    xtc_threshold: f32 = 0.10, // > 0.5 disables XTC
    typ_p: f32 = 1.00, // typical_p, 1.0 = disabled
    temp: f32 = 0.80, // <= 0.0 to sample greedily, 0.0 to not output probabilities
    dynatemp_range: f32 = 0.00, // 0.0 = disabled
    dynatemp_exponent: f32 = 1.00, // controls how entropy maps to temperature in dynamic temperature sampler
    penalty_last_n: i32 = 64, // last n tokens to penalize (0 = disable penalty)
    penalty_repeat: f32 = 1.00, // 1.0 = disabled
    penalty_freq: f32 = 0.00, // 0.0 = disabled
    penalty_present: f32 = 0.00, // 0.0 = disabled
    dry_multiplier: f32 = 0.0, // 0.0 = disabled
    dry_base: f32 = 1.75, // 0.0 = disabled
    dry_allowed_length: i32 = 2, // tokens extending repetitions beyond this receive penalty
    dry_penalty_last_n: i32 = 64, // how many tokens to scan for repetitions (0 = disable penalty)
    adaptive_target: f32 = -1.0, // select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
    adaptive_decay: f32 = 0.90, // EMA decay for adaptation
    mirostat: i32 = 0, // 0 = disabled, 1 = mirostat, 2 = mirostat 2.0
    top_n_sigma: f32 = -1.00, // -1.0 = disabled
    mirostat_tau: f32 = 5.00, // target entropy
    mirostat_eta: f32 = 0.10, // learning rate
    ignore_eos: bool = false,
    no_perf: bool = false, // disable performance metrics
    timing_per_token: bool = false,
    user_sampling_config: u64 = 0, // bitfield to track user-specified samplers
    dry_sequence_breakers: std.ArrayList([]const u8) = .empty,
    samplers: std.ArrayList(SamplerType) = .empty,
    grammar_type: GrammarType = .none,
    grammar: []const u8 = "",
    grammar_lazy: bool = false,
    grammar_triggers: std.ArrayList(GrammarTrigger) = .empty, // optional triggers (for lazy grammars)
    json_schema: []const u8 = "", // schema the output-format grammar was built from, applied through the chat template
    preserved_tokens: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // a `std::set`: kept sorted, unique
    logit_bias: std.ArrayList(llama.impl.llama_c.llama_logit_bias) = .empty, // logit biases to apply
    logit_bias_eog: std.ArrayList(llama.impl.llama_c.llama_logit_bias) = .empty, // pre-calculated logit biases for EOG tokens

    // The assistant generation prompt already prefilled into the prompt.
    // Fed to the grammar sampler (to advance past pre-existing tokens) and used
    // to determine the reasoning budget sampler's initial state.
    // Only applied when the grammar is of output-format or tool-calls type.
    generation_prompt: []const u8 = "",

    // reasoning budget sampler parameters
    // these are populated by the server/CLI based on chat template params
    reasoning_budget_tokens: i32 = -1, // -1 = disabled, >= 0 = token budget
    reasoning_budget_start: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // start tag token sequence
    reasoning_budget_end: std.ArrayList(std.ArrayList(llama.impl.llama_c.llama_token)) = .empty, // end tag token sequences; the first tag is used as the forcing sequence
    reasoning_budget_forced: std.ArrayList(llama.impl.llama_c.llama_token) = .empty, // forced sequence (message + first end tag)
    reasoning_budget_message: []const u8 = "", // message injected before end tag when budget exhausted
    reasoning_control: bool = false, // create the budget sampler on demand so reasoning can be ended at runtime

    backend_sampling: bool = false,
};

/// Ports `common_params_model` (common/common.h:310 @1579b0254).
pub const Model = struct {
    path: []const u8 = "", // model local path
    url: []const u8 = "", // model url to download
    hf_repo: []const u8 = "", // HF repo
    hf_file: []const u8 = "", // HF file
    docker_repo: []const u8 = "", // Docker repo

    shards: std.ArrayList([]const u8) = .empty,

    /// Ports `get_paths` (common/common.h:319 @1579b0254), a member of
    /// `common_params_model`: the path, then every shard not already in the
    /// list.
    ///
    /// Return: owned by `a`; the strings are borrowed from `self`.
    pub fn getPaths(self: *const Model, a: std.mem.Allocator) std.mem.Allocator.Error![]const []const u8 {
        var paths: std.ArrayList([]const u8) = .empty;
        try paths.append(a, self.path);
        for (self.shards.items) |shard| {
            const seen = for (paths.items) |p| {
                if (std.mem.eql(u8, p, shard)) break true;
            } else false;
            if (!seen) try paths.append(a, shard);
        }
        return paths.items;
    }

    /// Ports `get_name` (common/common.h:329 @1579b0254), a member of
    /// `common_params_model`.
    ///
    /// Return: the repository if there is one, else the path; borrowed.
    pub fn getName(self: *const Model) []const u8 {
        if (self.hf_repo.len != 0) return self.hf_repo;
        if (self.docker_repo.len != 0) return self.docker_repo;
        return self.path;
    }

    /// Ports `empty` (common/common.h:339 @1579b0254), a member of
    /// `common_params_model`.
    pub fn empty(self: *const Model) bool {
        return self.getName().len == 0;
    }
};

/// Ports `common_params_speculative_draft` (common/common.h:345 @1579b0254):
/// draft-model-based speculative decoding parameters. `ctx_tgt` and
/// `ctx_dft` are the server's to set, later.
pub const SpeculativeDraft = struct {
    n_max: i32 = 3, // maximum number of tokens to draft during speculative decoding
    n_min: i32 = 0, // minimum number of draft tokens to use for speculative decoding

    p_split: f32 = 0.1, // speculative decoding split probability
    p_min: f32 = 0.0, // minimum speculative decoding probability (greedy)

    backend_sampling: bool = true, // offload draft sampling to the backend (default: on)

    probabilistic: bool = false, // sample the draft and verify by rejection, instead of argmax and match

    mparams: Model = .{},

    ctx_tgt: ?*llama.impl.llama_c.llama_context = null,
    ctx_dft: ?*llama.impl.llama_c.llama_context = null,

    n_gpu_layers: i32 = -1, // number of layers to store in VRAM for the draft model (-1 - use default)

    n_ubatch: i32 = 0, // physical batch size of the draft context (0 - use the target's n_ubatch)

    cache_type_k: llama.impl.llama_c.ggml_type = llama.impl.llama_c.GGML_TYPE_F16, // KV cache data type for the K
    cache_type_v: llama.impl.llama_c.ggml_type = llama.impl.llama_c.GGML_TYPE_F16, // KV cache data type for the V

    cpuparams: CpuParams = .{},
    cpuparams_batch: CpuParams = .{},

    devices: std.ArrayList(llama.impl.llama_c.ggml_backend_dev_t) = .empty, // devices to use for offloading

    tensor_buft_overrides: std.ArrayList(llama.impl.llama_c.llama_model_tensor_buft_override) = .empty,
};

/// Ports `common_params_speculative_ngram_mod` (common/common.h:376 @1579b0254).
pub const SpeculativeNgramMod = struct {
    n_match: i32 = 24,

    n_max: i32 = 64,
    n_min: i32 = 48,
};

/// Ports `common_params_speculative_ngram_map` (common/common.h:383 @1579b0254).
pub const SpeculativeNgramMap = struct {
    size_n: u16 = 12, // ngram size for lookup
    size_m: u16 = 48, // mgram size for speculative tokens
    min_hits: u16 = 1, // minimum hits at ngram/mgram lookup for mgram to be proposed
};

/// Ports `common_params_speculative_ngram_cache` (common/common.h:389 @1579b0254).
pub const SpeculativeNgramCache = struct {
    lookup_cache_static: []const u8 = "", // path of static ngram cache file for lookup decoding
    lookup_cache_dynamic: []const u8 = "", // path of dynamic ngram cache file for lookup decoding
};

/// Ports `common_params_speculative` (common/common.h:394 @1579b0254).
/// `types` starts as `{ none }`, set by `Params.init`.
pub const Speculative = struct {
    types: std.ArrayList(SpeculativeType) = .empty,

    synth_len: f64 = -1.0,
    synth_rates: std.ArrayList(f64) = .empty,

    // used by Simple, MTP, Eagle3, etc. - all methods that require some kind of draft model
    draft: SpeculativeDraft = .{},

    ngram_mod: SpeculativeNgramMod = .{},
    ngram_simple: SpeculativeNgramMap = .{},
    ngram_map_k: SpeculativeNgramMap = .{},
    ngram_map_k4v: SpeculativeNgramMap = .{},

    ngram_cache: SpeculativeNgramCache = .{},

    /// Ports `has_dft` (common/common.h:410 @1579b0254), a member of
    /// `common_params_speculative`: whether a draft model is named.
    pub fn hasDft(self: *const Speculative) bool {
        return !self.draft.mparams.empty();
    }

    /// Ports `has_synth` (common/common.h:414 @1579b0254), a member of
    /// `common_params_speculative`.
    pub fn hasSynth(self: *const Speculative) bool {
        return self.synth_len != -1.0 or self.synth_rates.items.len != 0;
    }

    /// Ports `need_n_rs_seq` (common/common.h:418 @1579b0254), a member of
    /// `common_params_speculative`.
    ///
    /// Return: `draft.n_max` when a type keeps recurrent state per draft
    /// position, else 0 -- the C's `uint32_t` conversion of it.
    pub fn needNRsSeq(self: *const Speculative) u32 {
        for (self.types.items) |t| {
            if (t == .draft_mtp or
                t == .draft_eagle3 or
                t == .draft_dflash or
                t == .draft_dspark or
                t == .draft_dflash2 or
                t == .draft_lilicorr) return @bitCast(self.draft.n_max);
        }
        return 0;
    }
};

/// Ports `common_params` (common/common.h:477 @1579b0254), the members the tools'
/// options and the tools themselves reach.
pub const Params = struct {
    arena: std.mem.Allocator,

    n_predict: i32 = -1, // max. number of new tokens to predict, -1 == no limit
    n_ctx: i32 = 0, // context size, 0 == context the model was trained with
    n_batch: i32 = 2048, // logical batch size for prompt processing
    n_ubatch: i32 = 512, // physical batch size for prompt processing
    n_keep: i32 = 0, // number of tokens to keep from initial prompt
    n_chunks: i32 = -1, // max number of chunks to process (-1 = unlimited)
    n_parallel: i32 = 1, // number of parallel sequences to decode
    n_sequences: i32 = 1, // number of sequences to decode
    n_outputs_max: i32 = 0, // max outputs in a batch (0 = n_batch)
    n_outputs_max_per_seq: i32 = 1, // max outputs per sequence
    rope_freq_base: f32 = 0.0, // RoPE base frequency
    rope_freq_scale: f32 = 0.0, // RoPE frequency scaling factor
    yarn_ext_factor: f32 = -1.0, // YaRN extrapolation mix factor
    yarn_attn_factor: f32 = -1.0, // YaRN magnitude scaling factor
    yarn_beta_fast: f32 = -1.0, // YaRN low correction dim
    yarn_beta_slow: f32 = -1.0, // YaRN high correction dim
    yarn_orig_ctx: i32 = 0, // YaRN original context length

    devices: std.ArrayList(llama.impl.llama_c.ggml_backend_dev_t) = .empty, // devices to use for offloading

    n_gpu_layers: i32 = -1, // number of layers to store in VRAM, -1 is auto, <= -2 is all
    main_gpu: i32 = 0, // the GPU that is used for scratch and small tensors
    tensor_split: [128]f32 = @splat(0), // how split tensors should be distributed across GPUs
    fit_params: bool = true, // whether to fit unset model/context parameters to free device memory
    fit_params_print: bool = false, // print the estimated required memory to run the model
    fit_params_min_ctx: i32 = 4096, // minimum context size to set when trying to reduce memory use
    fit_params_target: std.ArrayList(usize) = .empty, // margin per device, set by `init`

    split_mode: llama.impl.llama_c.llama_split_mode = llama.impl.llama_c.LLAMA_SPLIT_MODE_LAYER, // how to split the model across GPUs
    load_mode: llama.impl.llama_c.llama_load_mode = llama.impl.llama_c.LLAMA_LOAD_MODE_AUTO, // how to load the model

    lazy_mode: llama.impl.llama_c.llama_lazy_mode = llama.impl.llama_c.LLAMA_LAZY_MODE_AUTO, // on-demand reading of tensors marked by the arch

    cpuparams: CpuParams = .{},
    cpuparams_batch: CpuParams = .{},

    cb_eval: llama.impl.llama_c.ggml_backend_sched_eval_callback = null,
    cb_eval_user_data: ?*anyopaque = null,

    numa: llama.impl.llama_c.ggml_numa_strategy = llama.impl.llama_c.GGML_NUMA_STRATEGY_DISABLED,

    rope_scaling_type: llama.impl.llama_c.llama_rope_scaling_type = llama.impl.llama_c.LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
    pooling_type: llama.impl.llama_c.enum_llama_pooling_type = llama.impl.llama_c.LLAMA_POOLING_TYPE_UNSPECIFIED, // pooling type for embeddings
    attention_type: llama.impl.llama_c.llama_attention_type = llama.impl.llama_c.LLAMA_ATTENTION_TYPE_UNSPECIFIED, // attention type for embeddings
    flash_attn_type: llama.impl.llama_c.llama_flash_attn_type = llama.impl.llama_c.LLAMA_FLASH_ATTN_TYPE_AUTO, // whether to use Flash Attention

    sampling: Sampling = .{},
    speculative: Speculative = .{},

    model: Model = .{},

    model_alias: StringSet = .{}, // model aliases
    model_tags: StringSet = .{}, // model tags (informational, not used for routing)
    hf_token: []const u8 = "", // HF token (aka bearer token)
    prompt: []const u8 = "",
    prompt_file: []const u8 = "", // store the external prompt file name
    input_prefix: []const u8 = "", // string to prefix user inputs with
    input_suffix: []const u8 = "", // string to suffix user inputs with
    logits_file: []const u8 = "", // file for saving *all* logits
    path_prompts_log_dir: []const u8 = "", // directory with logged prompts

    in_files: std.ArrayList([]const u8) = .empty, // all input files
    antiprompt: std.ArrayList([]const u8) = .empty, // strings upon which more user input is prompted (a.k.a. reverse prompts)
    kv_overrides: std.ArrayList(llama.impl.llama_c.llama_model_kv_override) = .empty,
    tensor_buft_overrides: std.ArrayList(llama.impl.llama_c.llama_model_tensor_buft_override) = .empty,

    lora_init_without_apply: bool = false, // only load lora to memory, but do not apply it to ctx
    lora_adapters: std.ArrayList(LoraInfo) = .empty, // lora adapter path with user defined scale

    control_vectors: std.ArrayList(ControlVectorLoadInfo) = .empty, // control vector with user defined scale

    verbosity: i32 = 3, // LOG_LEVEL_INFO
    control_vector_layer_start: i32 = -1, // layer range for control vector
    control_vector_layer_end: i32 = -1, // layer range for control vector
    offline: bool = false,

    ppl_stride: i32 = 0, // stride for perplexity calculations
    ppl_output_type: i32 = 0, // = 0 -> ppl output is as usual, = 1 -> ppl output is num_tokens, ppl, one per line
    hellaswag: bool = false, // compute HellaSwag score over random tasks from datafile supplied in prompt
    hellaswag_tasks: usize = 400, // number of tasks to use when computing the HellaSwag score

    winogrande: bool = false, // compute Winogrande score over random tasks from datafile supplied in prompt
    winogrande_tasks: usize = 0, // number of tasks to use when computing the Winogrande score

    multiple_choice: bool = false, // compute TruthfulQA score over random tasks from datafile supplied in prompt
    multiple_choice_tasks: usize = 0, // number of tasks to use when computing the TruthfulQA score

    kl_divergence: bool = false, // compute KL divergence

    check: bool = false, // check rather than generate results for llama-results

    usage: bool = false, // print usage
    completion: bool = false, // print source-able completion script
    use_color: bool = false, // use color to distinguish generations and inputs
    special: bool = false, // enable special token output

    escape: bool = true, // escape "\n", "\r", "\t", "\'", "\"", and "\\"
    cont_batching: bool = true, // insert new sequences for decoding on-the-fly
    no_perf: bool = false, // disable performance metrics
    ctx_shift: bool = false, // context shift on infinite text generation
    swa_full: bool = false, // use full-size SWA cache
    kv_unified: bool = false, // enable unified KV cache

    verbose_prompt: bool = false, // print prompt tokens before generation
    no_kv_offload: bool = false, // disable KV offloading
    warmup: bool = true, // warmup run
    check_tensors: bool = false, // validate tensor data
    no_op_offload: bool = false, // globally disable offload host tensor operations to device
    no_extra_bufts: bool = false, // disable extra buffer types (used for weight repacking)
    no_host: bool = false, // bypass host buffer allowing extra buffers to be used
    load_mtp: bool = false, // load MTP/NextN layers

    cache_type_k: llama.impl.llama_c.ggml_type = llama.impl.llama_c.GGML_TYPE_F16, // KV cache data type for the K
    cache_type_v: llama.impl.llama_c.ggml_type = llama.impl.llama_c.GGML_TYPE_F16, // KV cache data type for the V

    moe_cache_size: usize = 0, // GPU cache size in bytes for the MoE experts kept in the CPU, split among the GPUs like the layers
    moe_cache_cpu_share: f32 = 0.0, // share of the MoE cache misses computed on the CPU instead of uploaded

    mmproj: Model = .{},
    mmproj_use_gpu: bool = true, // use GPU for multimodal model
    mmproj_device: llama.impl.llama_c.ggml_backend_dev_t = null, // GPU device to use for multimodal model
    image_min_tokens: c_int = -1,
    image_max_tokens: c_int = -1,
    mtmd_batch_max_tokens: c_int = 1024,
    no_mmproj: bool = false, // explicitly disable multimodal model
    image: std.ArrayList([]const u8) = .empty, // path to image file(s)

    // for video input
    video_fps: f32 = 4.0,
    video_timestamp_interval_ms: i64 = 5000,
    video_ffmpeg_bin_dir: []const u8 = "",

    system_prompt: []const u8 = "",
    simple_io: bool = false, // improves compatibility with subprocesses and limited consoles

    tts_lang: []const u8 = "",
    tts_voice: []const u8 = "",
    tts_speaker_file: []const u8 = "",
    tts_speaker_text: []const u8 = "",

    embedding: bool = false, // get only sentence embedding
    embd_normalize: i32 = 2, // normalisation for embeddings (-1=none, 0=max absolute int16, 1=taxicab, 2=euclidean, >2=p-norm)

    // server params
    port: i32 = 9931, // server listens on this network port
    reuse_port: bool = false, // allow multiple sockets to bind to the same port
    timeout_read: i32 = 3600, // http read timeout in seconds
    timeout_write: i32 = 3600, // http write timeout in seconds
    sse_ping_interval: i32 = 30, // SSE ping interval in seconds
    n_threads_http: i32 = -1, // number of threads to process HTTP requests (TODO: support threadpool)
    n_cache_reuse: i32 = 0, // min chunk size to reuse from the cache via KV shifting
    cache_prompt: bool = true, // whether to enable prompt caching
    cache_idle_slots: bool = true, // save and clear idle slots upon starting a new task
    n_ctx_checkpoints: i32 = 32, // max number of context checkpoints per slot
    kv_unified_per_slot: i32 = 0, // max context per parallel slot; 0 = unset
    checkpoint_min_step: i32 = 8192, // minimum spacing between context checkpoints
    cache_ram_mib: i32 = 8192, // -1 = no limit, 0 - disable, 1 = 1 MiB, etc.
    cache_ram_explicit: bool = false, // set by --cache-ram, decision models disable the cache otherwise

    // llama-connect params
    server_connect: bool = false,
    server_connect_code: []const u8 = "",

    public_path: []const u8 = "",
    api_prefix: []const u8 = "",
    chat_template: []const u8 = "",
    hostnames: std.ArrayList([]const u8) = .empty, // {"127.0.0.1"}, set by init
    use_jinja: bool = true,

    // server CORS params
    cors_origins: []const u8 = "*",
    cors_methods: []const u8 = "GET, POST, DELETE, OPTIONS",
    cors_headers: []const u8 = "*",
    cors_credentials: bool = true,
    cors_origins_explicit: bool = false, // for --agent option

    enable_chat_template: bool = true,
    force_pure_content_parser: bool = false,
    reasoning_format: ReasoningFormat = .deepseek,
    enable_reasoning: c_int = -1, // -1 = auto, 0 = disable, 1 = enable
    prefill_assistant: bool = true, // if true, any trailing assistant message will be prefilled into the response
    sleep_idle_seconds: c_int = -1, // if >0, server will sleep after this many seconds of idle time

    api_keys: std.ArrayList([]const u8) = .empty,

    ssl_file_key: []const u8 = "",
    ssl_file_cert: []const u8 = "",

    default_template_kwargs: StringMap = .{},
    preserve_reasoning_specified: bool = false,

    // CLI params
    server_base: []const u8 = "", // if set, connect to this server instead of starting a new one

    // UI configs
    ui: bool = true,
    ui_agent: bool = false, // agent mode in Llama Chat, no server tools and no MCP proxy
    ui_mcp_proxy: bool = false,
    ui_mcp_proxy_allow_private_urls: bool = false, // allow the MCP CORS proxy to reach local or private addresses
    ui_config_json: []const u8 = "",

    // "advanced" endpoints are disabled by default for better security
    endpoint_slots: bool = true,
    endpoint_props: bool = false, // only control POST requests, not GET
    endpoint_metrics: bool = false,

    // enable built-in tools
    server_tools: std.ArrayList([]const u8) = .empty,
    server_tools_runtime: []const u8 = "",
    server_tools_allow_unauth: bool = false, // allow tools/MCP on a non-loopback address without API key

    // MCP server configs (Cursor-compatible JSON)
    mcp_servers_config: []const u8 = "", // path to JSON file with MCP server definitions
    mcp_servers_json: []const u8 = "", // inline JSON with MCP server definitions

    // router server configs
    models_dir: []const u8 = "", // directory containing models for the router server
    models_preset: []const u8 = "", // directory containing model presets for the router server
    models_max: c_int = 4, // maximum number of models to load simultaneously
    models_memory_margin: c_int = 0, // MiB of device memory to keep free when loading models (0 = no memory accounting)
    models_autoload: bool = true, // automatically load models when requested via the router server
    models_preset_hf: []const u8 = "", // show a warning about remote presets on router loaded (if not empty)

    log_json: bool = false,

    slot_save_path: []const u8 = "",
    media_path: []const u8 = "", // path to directory for loading media files
    media_allow_private_urls: bool = false, // allow http(s) media URLs on local or private addresses

    slot_prompt_similarity: f32 = 0.1,

    is_pp_shared: bool = false,
    is_tg_separate: bool = false,

    n_pp: std.ArrayList(i32) = .empty,
    n_tg: std.ArrayList(i32) = .empty,
    n_pl: std.ArrayList(i32) = .empty,

    n_out_freq: i32 = 10, // output the imatrix every n_out_freq iterations
    n_save_freq: i32 = 0, // save the imatrix every n_save_freq iterations
    i_chunk: i32 = 0, // start processing from this chunk
    imat_dat: i8 = 0, // whether the legacy imatrix.dat format should be output (gguf <= 0 < dat)

    process_output: bool = false, // collect data for the output tensor
    compute_ppl: bool = true, // whether to compute perplexity
    show_statistics: bool = false, // show imatrix statistics per tensor
    activation_statistics: bool = false, // generate data to calculate activation based statistics
    parse_special: bool = false, // whether to parse special tokens during imatrix tokenization

    n_pca_batch: c_int = 100,
    n_pca_iterations: c_int = 1000,
    cvector_dimre_method: DimreMethod = .pca,
    cvector_positive_file: []const u8 = "tools/cvector-generator/positive.txt",
    cvector_negative_file: []const u8 = "tools/cvector-generator/negative.txt",

    spm_infill: bool = false, // suffix/prefix/middle pattern for infill

    batched_bench_output_jsonl: bool = false,

    tokenize_ids: bool = false, // if true, only print the token IDs
    tokenize_stdin: bool = false, // if true, read the prompt from stdin
    tokenize_no_bos: bool = false, // if true, do not add the BOS token
    tokenize_show_count: bool = false, // if true, print the total token count

    out_file: []const u8 = "", // output filename for all example programs
    no_alloc: bool = false, // Don't allocate model buffers

    load_progress_callback: llama.impl.llama_c.llama_progress_callback = null,
    load_progress_callback_user_data: ?*anyopaque = null,

    /// The C++ default member initialisers that are not constants: the
    /// sampler chain, the DRY breakers, one fit margin per device, and the
    /// speculative types' `{ none }`.
    ///
    /// Return: the defaults, owning `arena`'s lists.
    pub fn init(arena: std.mem.Allocator) !Params {
        var p: Params = .{ .arena = arena };
        try p.sampling.dry_sequence_breakers.appendSlice(arena, &.{ "\n", ":", "\"", "*" });
        try p.sampling.samplers.appendSlice(arena, &.{
            .penalties, .dry,   .top_n_sigma, .top_k,       .typical_p,
            .top_p,     .min_p, .xtc,         .temperature,
        });
        try p.fit_params_target.appendNTimes(arena, 1024 * 1024 * 1024, llama.api.llama.llama_max_devices());
        try p.speculative.types.append(arena, .none);
        try p.hostnames.append(arena, "127.0.0.1");
        return p;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
