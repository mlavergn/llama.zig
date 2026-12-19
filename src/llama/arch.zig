//! Architecture, metadata-key and tensor names.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-arch.cpp` -- `LLM_KV::operator()`,
//!   `LLM_TN_IMPL::str`, `llm_arch_all`, `llm_arch_name`,
//!   `llm_arch_from_string`, `llm_tensor_info_for`, the six architecture
//!   predicates and `llama_arch_supports_save`
//! - `llama.cpp/src/llama-arch.h` -- `LLM_KV`, `LLM_TN_IMPL`
//!
//! All at v1.1.1 (`1579b0254`). The four tables those functions read are
//! generated into `arch_table.zig`.
//!
//! # Formatting
//!
//! The C++ formats a name with `vsnprintf`: a key's format takes the
//! architecture name for its one `%s`, a tensor's takes the block and
//! expert indices for up to two `%d`. `testing/scripts/gen-arch` refuses a table
//! entry with any other conversion, so substituting those two by hand here
//! is the whole of `vsnprintf` these strings can reach.

const std = @import("std");
const mod = @import("module.zig");
const ggml = @import("ggml");

/// Longest name either formatter can produce with a `suffix` of
/// `max_suffix` bytes: every format and architecture name is shorter than
/// 64, and an `i32` prints in 11.
pub const max_name = 64 + 64 + 2 * 11 + 1 + max_suffix;
/// The longest suffix a name may carry; upstream's are `weight`, `bias`
/// and the like.
pub const max_suffix = 64;

comptime {
    for (mod.arch_table.arch_names) |n| if (n.?.len >= 64) @compileError("arch name too long");
    for (mod.arch_table.kv_names) |n| if (n.?.len >= 64) @compileError("key format too long");
    for (mod.arch_table.tensor_names) |n| if (n) |s| if (s.len >= 64) @compileError("tensor format too long");
}

/// A formatted name, held inline so a caller needs no allocator.
pub const Name = struct {
    buf: [max_name]u8 = undefined,
    len: usize = 0,

    /// Return: the name, borrowed from `self`.
    pub fn slice(self: *const Name) []const u8 {
        return self.buf[0..self.len];
    }

    fn append(self: *Name, s: []const u8) void {
        @memcpy(self.buf[self.len..][0..s.len], s);
        self.len += s.len;
    }
};

/// Ports `LLM_KV` (llama-arch.h:986 @1579b0254) and its call operator,
/// `LLM_KV::operator()` (llama-arch.cpp:1422 @1579b0254): the key's format
/// with the architecture name for its `%s`, then `.suffix` if there is one.
///
/// Every `llm_arch` and every `llm_kv` is in its map, so the two `at`
/// calls cannot throw for a value of these enums.
///
/// Parameters:
/// - `arch`: the architecture whose name the key takes.
/// - `kv`: the key.
/// - `suffix`: appended after a `.`, or null; at most `max_suffix` bytes.
///
/// Return: the key's name.
pub fn kvName(arch: mod.arch_table.Arch, kv: mod.arch_table.Kv, suffix: ?[]const u8) Name {
    var out: Name = .{};
    const f = mod.arch_table.kv_names[@intCast(@backingInt(kv))].?;
    const a = mod.arch_table.arch_names[@intCast(@backingInt(arch))].?;
    if (std.mem.find(u8, f, "%s")) |at| {
        out.append(f[0..at]);
        out.append(a);
        out.append(f[at + 2 ..]);
    } else {
        out.append(f);
    }
    if (suffix) |s| {
        std.debug.assert(s.len <= max_suffix);
        out.append(".");
        out.append(s);
    }
    return out;
}

/// Ports `LLM_TN_IMPL`'s `str` (llama-arch.cpp:1436 @1579b0254): the tensor's
/// format with `bid` for its first `%d` and `xid` for its second, then
/// `.suffix` if there is one. A tensor with no name aborts, as the C++ does.
///
/// Parameters:
/// - `tensor`: the tensor.
/// - `suffix`: appended after a `.`, or null; at most `max_suffix` bytes.
/// - `bid`: the block index, -1 when there is none.
/// - `xid`: the expert index, -1 when there is none.
///
/// Return: the tensor's name.
pub fn tensorName(tensor: mod.arch_table.Tensor, suffix: ?[]const u8, bid: i32, xid: i32) Name {
    const f = mod.arch_table.tensor_names[@intCast(@backingInt(tensor))] orelse
        ggml.runtime.ggml_abort("llama-arch.cpp", 1438, "unknown tensor name for tensor id %d", @as(c_int, @backingInt(tensor)));
    var out: Name = .{};
    const args = [2]i32{ bid, xid };
    var next: usize = 0;
    var i: usize = 0;
    while (i < f.len) {
        if (f[i] == '%' and i + 1 < f.len and f[i + 1] == 'd') {
            var num: [16]u8 = undefined;
            out.append(std.mem.print(&num, "{d}", .{args[next]}) catch unreachable);
            next += 1;
            i += 2;
        } else {
            out.append(f[i .. i + 1]);
            i += 1;
        }
    }
    if (suffix) |s| {
        std.debug.assert(s.len <= max_suffix);
        out.append(".");
        out.append(s);
    }
    return out;
}

/// Ports `llm_arch_all` (llama-arch.cpp:1450 @1579b0254): every
/// architecture, in the map's key order.
///
/// Return: the list, static.
pub fn archAll() []const mod.arch_table.Arch {
    return comptime std.enums.values(mod.arch_table.Arch);
}

/// Ports `llm_arch_name` (llama-arch.cpp:1459 @1579b0254).
///
/// Return: the architecture's name, static.
pub fn archName(arch: mod.arch_table.Arch) [:0]const u8 {
    return mod.arch_table.arch_names[@intCast(@backingInt(arch))] orelse "unknown";
}

/// Ports `llm_arch_from_string` (llama-arch.cpp:1467 @1579b0254): the first
/// architecture in key order whose name is `name`.
///
/// Return: the architecture, or `.unknown`.
pub fn archFromString(name: []const u8) mod.arch_table.Arch {
    for (mod.arch_table.arch_names, 0..) |n, i| {
        if (n) |s| if (std.mem.eql(u8, s, name)) return @fromBackingInt(@intCast(i));
    }
    return .unknown;
}

/// Ports `llm_tensor_info_for` (llama-arch.cpp:1477 @1579b0254).
///
/// Parameters:
/// - `tensor`: the tensor.
/// - `exc`: receives what is thrown.
///
/// Return: the tensor's info, or `error.Thrown` with `std::out_of_range`
/// for one `LLM_TENSOR_INFOS` lacks, as `map::at` throws.
pub fn tensorInfoFor(tensor: mod.arch_table.Tensor, exc: *mod.impl.Exception) mod.impl.Thrown!mod.arch_table.TensorInfo {
    return mod.arch_table.tensor_infos[@intCast(@backingInt(tensor))] orelse
        exc.throw(.out_of_range, "map::at:  key not found", .{});
}

/// Ports `llm_arch_is_recurrent` (llama-arch.cpp:1481 @1579b0254).
pub fn isRecurrent(arch: mod.arch_table.Arch) bool {
    return switch (arch) {
        .mamba, .mamba2, .rwkv6, .rwkv6qwen2, .rwkv7, .arwkv7 => true,
        else => false,
    };
}

/// Ports `llm_arch_is_hybrid` (llama-arch.cpp:1495 @1579b0254).
pub fn isHybrid(arch: mod.arch_table.Arch) bool {
    return switch (arch) {
        .jamba,
        .falcon_h1,
        .plamo2,
        .granite_hybrid,
        .lfm2,
        .lfm2moe,
        .lfm3,
        .zaya1,
        .nemotron_h,
        .nemotron_h_moe,
        .metis16,
        .qwen3next,
        .kimi_linear,
        .bailingmoe3,
        .kimi_k3,
        .kimi_k31,
        .raon1_mini,
        .glm5_next,
        .qwen35,
        .qwen35moe,
        .clover_moe,
        .qwen4exp,
        .deepseek4,
        .deepseek41,
        .minimax_01,
        .zonos3,
        .inkling2,
        .inkling2_loop,
        => true,
        else => false,
    };
}

/// Ports `llm_arch_is_diffusion` (llama-arch.cpp:1531 @1579b0254).
pub fn isDiffusion(arch: mod.arch_table.Arch) bool {
    return switch (arch) {
        .dream, .llada, .llada_moe, .rnd1 => true,
        else => false,
    };
}

/// Ports `llm_arch_supports_rs_rollback` (llama-arch.cpp:1543 @1579b0254).
pub fn supportsRsRollback(arch: mod.arch_table.Arch) bool {
    return switch (arch) {
        .kimi_k3, .kimi_k31, .raon1_mini, .qwen35, .qwen35moe, .clover_moe, .qwen4exp, .deepseek4, .deepseek41, .glm5_next, .nemotron_h, .nemotron_h_moe, .lfm2, .lfm2moe, .lfm3, .bailingmoe3, .inkling2, .inkling2_loop => true,
        else => false,
    };
}

/// Ports `llm_arch_supports_mixed_batch` (llama-arch.cpp:1570 @1579b0254):
/// whether a batch may mix token and embedding entries. The architectures
/// it refuses pick weights, routing or the input's meaning per ubatch from
/// whether the input is tokens or embeddings.
pub fn supportsMixedBatch(arch: mod.arch_table.Arch) bool {
    return switch (arch) {
        .cogvlm, .deepseek4, .deepseek41, .granite_switch, .eagle3, .dflash, .gemma4_assistant, .limite, .inkling2, .inkling2_loop => false,
        else => true,
    };
}

/// Ports `llm_arch_supports_sm_tensor` (llama-arch.cpp:1588 @1579b0254).
pub fn supportsSmTensor(arch: mod.arch_table.Arch) bool {
    return switch (arch) {
        .apertus,
        .clover_moe,
        .zaya1,
        .grok,
        .mpt,
        .bloom, // ALiBi
        .jais, // ALiBi
        .refact, // ALiBi
        .plamo2,
        .minicpm3,
        .gemma3n,
        .mamba,
        .mamba2,
        .jamba,
        .falcon_h1,
        .inkling2,
        .inkling2_loop,
        .olmo2,
        .olmoe,
        .deepseek2,
        .deepseek32,
        .hy_v4,
        .hy_v4_flash,
        .dots3note,
        .xing4_0,
        .glm_dsa,
        .bitnet,
        .t5,
        .nemotron_h,
        .nemotron_h_moe,
        .granite_hybrid,
        .minimax_01,
        .minimax_m2,
        .minimax_m3,
        .mistral4,
        .mistral_large4,
        .mellum, // [TAG_MOE_AMAX_SCALE]
        .flint, // [TAG_MOE_AMAX_SCALE]
        .laguna, // [TAG_MOE_AMAX_SCALE]
        .kimi_linear,
        .bailingmoe3,
        .kimi_k3,
        .kimi_k31,
        .raon1_mini,
        .qwen3tts,
        .limite,
        => false,
        else => true,
    };
}

/// Ports `llm_arch_mmid_down_bf16` (llama-arch.cpp:1642 @1579b0254): the
/// architectures whose expert down projection takes BF16 activations once
/// `LLAMA_MOE_AMAX_SKIP` turns the MoE amax rescaling off.
///
/// Parameters:
/// - `arch`: the model's architecture.
///
/// Return: whether `load_prec_policy` sets BF16 on `ffn_down_exps`.
pub fn mmidDownBf16(arch: mod.arch_table.Arch) bool {
    return switch (arch) {
        .mistral4, .mellum, .flint, .laguna => true,
        else => false,
    };
}

/// Ports `llama_arch_supports_save` (llama-arch.cpp:1654 @1579b0254), the
/// C++'s temporary function for better error messages. Clef's, clef-omni's
/// and vllm-decision2's head tensors are not saved, nor inkling2-loop's
/// loop tensors (its cache slots are expanded at load).
///
/// Return: whether the saver can write a model of `arch`.
pub fn supportsSave(arch: mod.arch_table.Arch) bool {
    return switch (arch) {
        .sensenova_u1, .gemma3n, .bitnet, .t5, .step35, .clef, .clef_omni, .inkling2_loop, .vllm_decision2 => false,
        else => true,
    };
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "a key takes the architecture name and an optional suffix" {
    try std.testing.expectEqualStrings("qwen35.context_length", kvName(.qwen35, .context_length, null).slice());
    try std.testing.expectEqualStrings("general.architecture", kvName(.qwen35, .general_architecture, null).slice());
    try std.testing.expectEqualStrings("llama.context_length.x", kvName(.llama, .context_length, "x").slice());
}

test "a tensor name takes the block and expert indices" {
    try std.testing.expectEqualStrings("token_embd.weight", tensorName(.token_embd, "weight", -1, -1).slice());
    try std.testing.expectEqualStrings("blk.3.attn_norm.weight", tensorName(.attn_norm, "weight", 3, -1).slice());
    try std.testing.expectEqualStrings("blk.-1.attn_norm", tensorName(.attn_norm, null, -1, -1).slice());
}

test "an architecture round-trips through its name" {
    for (archAll()) |a| {
        if (a == .unknown) continue;
        try std.testing.expectEqual(a, archFromString(archName(a)));
    }
    try std.testing.expectEqual(mod.arch_table.Arch.unknown, archFromString("no-such-arch"));
}

test "a tensor without an info throws out_of_range" {
    var exc: mod.impl.Exception = .{};
    try std.testing.expectError(error.Thrown, tensorInfoFor(.attn_rot_embd, &exc));
    try std.testing.expectEqualStrings("map::at:  key not found", exc.what());
}
