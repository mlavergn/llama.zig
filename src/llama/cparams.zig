//! A context's resolved parameters.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-cparams.h` -- `LLAMA_MAX_SEQ` and `llama_cparams`
//! - `llama.cpp/src/llama-cparams.cpp` -- `llama_max_parallel_sequences`
//!
//! All at v1.1.1 (`1579b0254`).

const std = @import("std");
const mod = @import("module.zig");
const ggml = @import("ggml");

/// `LLAMA_MAX_SEQ` (llama-cparams.h:8 @1579b0254).
pub const max_seq: u32 = 256;

/// Ports `llama_max_parallel_sequences` (llama-cparams.cpp:3 @1579b0254).
pub fn maxParallelSequences() usize {
    return max_seq;
}

/// Mirrors `llama_cparams` (llama-cparams.h:10 @1579b0254).
pub const Cparams = struct {
    /// Context size used during inference.
    n_ctx: u32 = 0,
    /// Context for a single sequence.
    n_ctx_seq: u32 = 0,
    n_batch: u32 = 0,
    n_ubatch: u32 = 0,
    n_seq_max: u32 = 0,
    /// Recurrent-state snapshots per sequence, for rollback.
    n_rs_seq: u32 = 0,
    /// Roll back by replaying kept tokens instead of keeping `n_rs_seq`
    /// snapshots.
    rs_replay: bool = false,
    /// The most outputs the context supports.
    n_outputs_max: u32 = 0,
    n_outputs_max_per_seq: u32 = 0,
    n_threads: i32 = 0,
    n_threads_batch: i32 = 0,

    nextn_layer_offset: i32 = 0,

    rope_freq_base: f32 = 0,
    rope_freq_scale: f32 = 0,

    n_ctx_orig_yarn: u32 = 0,
    yarn_ext_factor: f32 = 0,
    yarn_attn_factor: f32 = 0,
    yarn_beta_fast: f32 = 0,
    yarn_beta_slow: f32 = 0,

    embeddings: bool = false,
    /// Also extract the hidden state before the final output norm.
    embeddings_nextn: bool = false,
    /// Extract it only for rows where `batch.logits != 0`.
    embeddings_nextn_masked: bool = false,
    causal_attn: bool = false,
    offload_kqv: bool = false,
    flash_attn: bool = false,
    auto_fa: bool = false,
    fused_dsv4_hc_pre: bool = false,
    fused_dsv4_hc_comb: bool = false,
    fused_dsv4_hc_post: bool = false,
    auto_fhc: bool = false,
    /// Use the fused top-k sparse attention mask.
    fused_top_k_mask: bool = false,
    auto_ftkm: bool = false,
    /// A unified cache attends to the cells of each sequence only
    /// (`ggml_flash_attn_ext_rows`).
    fused_kv_rows: bool = false,
    auto_fkvr: bool = false,
    no_perf: bool = false,
    op_offload: bool = false,
    kv_unified: bool = false,
    /// A quantized K or V cache: the cache may rotate Q/K/V and the
    /// attention output.
    kv_quantized: bool = false,
    pipeline_parallel: bool = false,
    /// Set by `llama_opt_init`.
    training: bool = false,
    /// Benchmark only: random expert ids in the MoE GEMMs.
    moe_random_routing: bool = false,

    /// The device cache in bytes for the experts kept in host memory, 0
    /// for none.
    moe_cache_size: usize = 0,
    /// The share of the MoE cache misses computed on the CPU instead of
    /// uploaded.
    moe_cache_cpu_share: f32 = 0,

    /// `std::vector<bool>`, `[n_layer()]`: extract each layer's input
    /// embeddings. Shares its storage across copies: the C++ copies the
    /// vector into every graph's parameters, and nothing writes it after
    /// the context is built.
    embeddings_layer_inp: []const bool = &.{},
    /// Write the enabled layer inputs to a device buffer instead of host
    /// memory.
    embeddings_layer_inp_dev: bool = false,
    /// Write the unmasked `h_nextn` rows to a device buffer instead of host
    /// memory, see `llama_set_embeddings_nextn_dev`.
    embeddings_nextn_dev: bool = false,

    ctx_type: mod.api.types.llama_context_type = 0,
    /// The RoPE scaling the context resolved: the parameter, or the
    /// model's trained one when unspecified.
    rope_scaling_type: mod.api.types.llama_rope_scaling_type = 0,
    pooling_type: mod.api.types.llama_pooling_type = 0,

    cb_eval: ggml.backend.ggml_backend_sched_eval_callback = null,
    cb_eval_user_data: ?*anyopaque = null,

    /// The other context, `llama_context *`, opaque here.
    ctx_other: ?*anyopaque = null,

    /// The context whose `h_nextn` device buffer holds the state rows of a
    /// batch, see `llama_set_ctx_state_src`; `llama_context *`, opaque here.
    ctx_state_src: ?*anyopaque = null,
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
