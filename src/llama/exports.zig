//! Exports `llama.h`: the step that makes this library libllama.
//!
//! **Not a port.** Every `llama_*` function in `api/` is a `pub` Zig
//! function with the C signature and no export, so the in-process harnesses
//! can call it beside the C++ that defines the same name. Importing this
//! file exports all of them by name, which is libllama's single swap at
//! `llama.h`. Only `lib.zig` imports it, and `module.zig` forces `lib.zig`
//! only when libllama is the compilation root or under test, so a harness
//! importing the module gets none of these.

const std = @import("std");
const mod = @import("module.zig");

/// Entry points `api/` ports from `llama-ext.h`, which declares them with
/// C++ linkage: they are no part of `llama.h`'s C contract, and the
/// reference exports none of them by these names.
const ext_only = [_][]const u8{
    "llama_arch_all",
    "llama_arch_from_string",
    "llama_arch_kv_name",
    "llama_arch_name",
    "llama_arch_supports_mixed_batch",
    "llama_arch_supports_save",
    "llama_arch_supports_sm_tensor",
    "llama_batch_ext_set_attn_scope",
    "llama_batch_ext_set_pool_span",
    "llama_batch_ext_set_pool_span_type",
    "llama_get_embeddings_pool_span",
    "llama_get_memory_breakdown",
    "llama_memory_get_buffers",
    "llama_memory_get_tensors",
    "llama_model_classifier_free_guidance",
    "llama_model_decision_label",
    "llama_model_get_device",
    "llama_model_get_tok_embd",
    "llama_model_get_tok_embd_rows",
    "llama_model_n_devices",
    "llama_model_n_expert",
    "llama_model_n_tokens_delay",
    "llama_model_set_attn_rot",
};

fn isExtOnly(name: []const u8) bool {
    for (ext_only) |e| if (std.mem.eql(u8, e, name)) return true;
    return false;
}

comptime {
    @setEvalBranchQuota(100_000);
    for (@typeInfo(mod.api).@"struct".decl_names) |file_name| {
        const file = @field(mod.api, file_name);
        if (@TypeOf(file) != type) continue;
        for (@typeInfo(file).@"struct".decl_names) |name| {
            if (!std.mem.startsWith(u8, name, "llama_")) continue;
            if (isExtOnly(name)) continue;
            const f = @field(file, name);
            if (@typeInfo(@TypeOf(f)) != .@"fn") continue;
            @export(&f, .{ .name = name });
        }
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
