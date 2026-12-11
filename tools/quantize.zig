//! `llama-quantize`: quantize a GGUF model to another type.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/tools/quantize/quantize.cpp` at v1.1.1
//! (`1579b0254`). Each declaration names the C++ it replaces and the line it
//! began at. The quantizing itself is libllama's `llama_model_quantize`,
//! ported and gated by `testing/scripts/quant-diff`; this is the command line
//! around it.
//!
//! # Map order
//!
//! `values_data`, `activations_data` and `statistics_data` are
//! `std::unordered_map`s in the C, and only their sizes and contents by name
//! reach libllama -- which looks entries up by name --
//! so their order is not reproduced. What is printed walks
//! `common_imatrix::entries`, a `std::map`, in name order.

const std = @import("std");
const llama = @import("llama");
const stdlib = @import("stdlib");
const builtin = @import("builtin");
const tools_common = @import("tools_common");

/// Mirrors `tensor_type_option` (quantize/quantize.cpp:24 @1579b0254).
const TensorTypeOption = struct {
    name: [:0]u8,
    type: llama.impl.llama_c.ggml_type = llama.impl.llama_c.GGML_TYPE_COUNT,
};

/// Mirrors `quant_option` (quantize/quantize.cpp:29 @1579b0254).
const QuantOption = struct {
    name: []const u8,
    ftype: llama.impl.llama_c.llama_ftype,
    desc: [*:0]const u8,
};

/// Ports `QUANT_OPTIONS` (quantize/quantize.cpp:35 @1579b0254).
const quant_options = [_]QuantOption{
    .{ .name = "Q1_0", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q1_0, .desc = " 1.125 bpw quantization" },
    .{ .name = "Q2_0", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_0, .desc = " 2.25 bpw quantization (group 64)" },
    .{ .name = "Q4_0", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_0, .desc = " 4.34G, +0.4685 ppl @ Llama-3-8B" },
    .{ .name = "Q4_1", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_1, .desc = " 4.78G, +0.4511 ppl @ Llama-3-8B" },
    .{ .name = "MXFP4_MOE", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_MXFP4_MOE, .desc = " MXFP4 MoE" },
    .{ .name = "Q5_0", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_0, .desc = " 5.21G, +0.1316 ppl @ Llama-3-8B" },
    .{ .name = "Q5_1", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_1, .desc = " 5.65G, +0.1062 ppl @ Llama-3-8B" },
    .{ .name = "IQ2_XXS", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XXS, .desc = " 2.06 bpw quantization" },
    .{ .name = "IQ2_XS", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_XS, .desc = " 2.31 bpw quantization" },
    .{ .name = "IQ2_S", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_S, .desc = " 2.5  bpw quantization" },
    .{ .name = "IQ2_M", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ2_M, .desc = " 2.7  bpw quantization" },
    .{ .name = "IQ1_S", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_S, .desc = " 1.56 bpw quantization" },
    .{ .name = "IQ1_M", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ1_M, .desc = " 1.75 bpw quantization" },
    .{ .name = "TQ1_0", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ1_0, .desc = " 1.69 bpw ternarization" },
    .{ .name = "TQ2_0", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_TQ2_0, .desc = " 2.06 bpw ternarization" },
    .{ .name = "Q2_K", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K, .desc = " 2.96G, +3.5199 ppl @ Llama-3-8B" },
    .{ .name = "Q2_K_S", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q2_K_S, .desc = " 2.96G, +3.1836 ppl @ Llama-3-8B" },
    .{ .name = "IQ3_XXS", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XXS, .desc = " 3.06 bpw quantization" },
    .{ .name = "IQ3_S", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_S, .desc = " 3.44 bpw quantization" },
    .{ .name = "IQ3_M", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_M, .desc = " 3.66 bpw quantization mix" },
    .{ .name = "Q3_K", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M, .desc = "alias for Q3_K_M" },
    .{ .name = "IQ3_XS", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ3_XS, .desc = " 3.3 bpw quantization" },
    .{ .name = "Q3_K_S", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_S, .desc = " 3.41G, +1.6321 ppl @ Llama-3-8B" },
    .{ .name = "Q3_K_M", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_M, .desc = " 3.74G, +0.6569 ppl @ Llama-3-8B" },
    .{ .name = "Q3_K_L", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q3_K_L, .desc = " 4.03G, +0.5562 ppl @ Llama-3-8B" },
    .{ .name = "IQ4_NL", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_NL, .desc = " 4.50 bpw non-linear quantization" },
    .{ .name = "IQ4_XS", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_IQ4_XS, .desc = " 4.25 bpw non-linear quantization" },
    .{ .name = "Q4_K", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M, .desc = "alias for Q4_K_M" },
    .{ .name = "Q4_K_S", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_S, .desc = " 4.37G, +0.2689 ppl @ Llama-3-8B" },
    .{ .name = "Q4_K_M", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q4_K_M, .desc = " 4.58G, +0.1754 ppl @ Llama-3-8B" },
    .{ .name = "Q5_K", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_M, .desc = "alias for Q5_K_M" },
    .{ .name = "Q5_K_S", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_S, .desc = " 5.21G, +0.1049 ppl @ Llama-3-8B" },
    .{ .name = "Q5_K_M", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q5_K_M, .desc = " 5.33G, +0.0569 ppl @ Llama-3-8B" },
    .{ .name = "Q6_K", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q6_K, .desc = " 6.14G, +0.0217 ppl @ Llama-3-8B" },
    .{ .name = "Q8_0", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_Q8_0, .desc = " 7.96G, +0.0026 ppl @ Llama-3-8B" },
    .{ .name = "F16", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_F16, .desc = "14.00G, +0.0020 ppl @ Mistral-7B" },
    .{ .name = "BF16", .ftype = llama.impl.llama_c.LLAMA_FTYPE_MOSTLY_BF16, .desc = "14.00G, -0.0050 ppl @ Mistral-7B" },
    .{ .name = "F32", .ftype = llama.impl.llama_c.LLAMA_FTYPE_ALL_F32, .desc = "26.00G              @ 7B" },
    // Note: Ensure COPY comes after F32 to avoid ftype 0 from matching.
    .{ .name = "COPY", .ftype = llama.impl.llama_c.LLAMA_FTYPE_ALL_F32, .desc = "only copy tensors, no quantizing" },
};

/// One line of the type list `usage` prints, named so its `:` is not read
/// as a citation.
const type_line = "%-7.*s : %s\n";

/// `LLM_KV_QUANTIZE_IMATRIX_FILE`, `LLM_KV_QUANTIZE_IMATRIX_DATASET`,
/// `LLM_KV_QUANTIZE_IMATRIX_N_ENTRIES`, `LLM_KV_QUANTIZE_IMATRIX_N_CHUNKS`
/// (quantize/quantize.cpp:78, 79, 80, 81 @1579b0254).
const kv_imatrix_file = "quantize.imatrix.file";
const kv_imatrix_dataset = "quantize.imatrix.dataset";
const kv_imatrix_n_entries = "quantize.imatrix.entries_count";
const kv_imatrix_n_chunks = "quantize.imatrix.chunks_count";

/// Ports `striequals` (quantize/quantize.cpp:83 @1579b0254).
fn striequals(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(a, b);
}

/// Ports `try_parse_ftype` (quantize/quantize.cpp:93 @1579b0254): a name, case
/// folded, or the ftype's number, the first option with it.
fn tryParseFtype(arena: std.mem.Allocator, ftype_str_in: [:0]const u8, ftype: *llama.impl.llama_c.llama_ftype, ftype_str_out: *[]const u8) !bool {
    const ftype_str = try arena.dupeSentinel(u8, ftype_str_in, 0);
    for (ftype_str) |*ch| ch.* = std.ascii.toUpper(ch.*);
    for (quant_options) |it| {
        if (striequals(it.name, ftype_str)) {
            ftype.* = it.ftype;
            ftype_str_out.* = it.name;
            return true;
        }
    }
    switch (stdlib.num.stoi(ftype_str)) {
        .ok => |ftype_int| for (quant_options) |it| {
            if (it.ftype == ftype_int) {
                ftype.* = it.ftype;
                ftype_str_out.* = it.name;
                return true;
            }
        },
        // stoi failed
        else => {},
    }
    return false;
}

/// Ports `usage` (quantize/quantize.cpp:123 @1579b0254).
fn usage(executable: [*:0]const u8) noreturn {
    tools_common.io.printf("usage: %s [--help] [--allow-requantize] [--leave-output-tensor] [--pure] [--imatrix] [--include-weights]\n", .{executable});
    tools_common.io.printf("       [--exclude-weights] [--output-tensor-type] [--token-embedding-type] [--tensor-type] [--tensor-type-file] [--prune-layers]\n", .{});
    tools_common.io.printf("       [--keep-split] [--override-kv] [--dry-run] [--max-buffer-size] [--target-bpw] [--target-size] [--target-exclude] [--state-file]\n", .{});
    tools_common.io.printf("       model-f32.gguf [model-quant.gguf] type [nthreads]\n\n", .{});
    tools_common.io.printf("  --allow-requantize\n", .{});
    tools_common.io.printf("                                      allow requantizing tensors that have already been quantized\n", .{});
    tools_common.io.printf("                                      WARNING: this can severely reduce quality compared to quantizing\n", .{});
    tools_common.io.printf("                                               from 16bit or 32bit!\n", .{});
    tools_common.io.printf("  --leave-output-tensor\n", .{});
    tools_common.io.printf("                                      leave output.weight un(re)quantized\n", .{});
    tools_common.io.printf("                                      increases model size but may also increase quality, especially when requantizing\n", .{});
    tools_common.io.printf("  --pure\n", .{});
    tools_common.io.printf("                                      disable k-quant mixtures and quantize all tensors to the same type\n", .{});
    tools_common.io.printf("  --imatrix file_name\n", .{});
    tools_common.io.printf("                                      use data in file_name as importance matrix for quant optimizations\n", .{});
    tools_common.io.printf("  --include-weights tensor_name\n", .{});
    tools_common.io.printf("                                      use importance matrix for this/these tensor(s)\n", .{});
    tools_common.io.printf("  --exclude-weights tensor_name\n", .{});
    tools_common.io.printf("                                      do not use importance matrix for this/these tensor(s)\n", .{});
    tools_common.io.printf("  --output-tensor-type ggml_type\n", .{});
    tools_common.io.printf("                                      use this ggml_type for the output.weight tensor\n", .{});
    tools_common.io.printf("  --token-embedding-type ggml_type\n", .{});
    tools_common.io.printf("                                      use this ggml_type for the token embeddings tensor\n", .{});
    tools_common.io.printf("  --tensor-type tensor_name=ggml_type\n", .{});
    tools_common.io.printf("                                      quantize this tensor to this ggml_type\n", .{});
    tools_common.io.printf("                                      this is an advanced option to selectively quantize tensors; may be specified multiple times.\n", .{});
    tools_common.io.printf("                                      example: --tensor-type attn_q=q8_0\n", .{});
    tools_common.io.printf("  --tensor-type-file tensor_types.txt\n", .{});
    tools_common.io.printf("                                      list of tensors to quantize to a specific ggml_type\n", .{});
    tools_common.io.printf("                                      this is an advanced option to selectively quantize a long list of tensors.\n", .{});
    tools_common.io.printf("                                      the file should use the same format as above, separated by spaces or newlines.\n", .{});
    tools_common.io.printf("  --prune-layers L0,L1,L2...\n", .{});
    tools_common.io.printf("                                      comma-separated list of layer numbers to prune from the model\n", .{});
    tools_common.io.printf("                                      WARNING: this is an advanced option, use with care.\n", .{});
    tools_common.io.printf("  --keep-split\n", .{});
    tools_common.io.printf("                                      generate quantized model in the same shards as input\n", .{});
    tools_common.io.printf("  --override-kv KEY=TYPE:VALUE\n", .{});
    tools_common.io.printf("                                      override model metadata by key in the quantized model; may be specified multiple times.\n", .{});
    tools_common.io.printf("                                      WARNING: this is an advanced option, use with care.\n", .{});
    tools_common.io.printf("  --dry-run\n", .{});
    tools_common.io.printf("                                      calculate and show the final quantization size without performing quantization\n", .{});
    tools_common.io.printf("                                      example: llama-quantize --dry-run model-f32.gguf Q4_K\n", .{});
    tools_common.io.printf("  --max-buffer-size MiB\n", .{});
    tools_common.io.printf("                                      max amount of tensor rows kept in memory while quantizing one tensor (default: 8192)\n", .{});
    tools_common.io.printf("                                      lower it to quantize models with very large tensors on a machine with little RAM\n\n", .{});
    tools_common.io.printf("  --target-bpw n\n", .{});
    tools_common.io.printf("                                      target a bits per weight (bpw); must be a number between 0.0 and 16.0, 0 means the smallest possible model\n", .{});
    tools_common.io.printf("                                      advanced option to automatically select quantization types to achieve a total bits per weight (bpw) target\n\n", .{});
    tools_common.io.printf("  --target-size n\n", .{});
    tools_common.io.printf("                                      target a file size; must be 0 or more, 0 means the smallest possible model\n", .{});
    tools_common.io.printf("                                      advanced option to automatically select quantization types to achieve a total file size\n", .{});
    tools_common.io.printf("                                      allowed units: b, k|kib, m|mib, g|gib, t|tib; defaults to b (bytes) if none is provided\n\n", .{});
    tools_common.io.printf("  --state-file [filename]\n", .{});
    tools_common.io.printf("                                      file name to use/save; if none is provided, the default name will be used\n\n", .{});
    tools_common.io.printf("  --target-exclude type[,type...]\n", .{});
    tools_common.io.printf("                                      comma-separated ggml_type (names or ordinals) that automatic quant type selection must ignore\n", .{});
    tools_common.io.printf("                                      advanced option for --target-bpw/--target-size; may be specified multiple times\n\n", .{});
    tools_common.io.printf("note: --include-weights and --exclude-weights cannot be used together\n", .{});
    tools_common.io.printf("      --target-bpw and --target-size cannot be used together\n", .{});
    tools_common.io.printf("      --exclude-weights excludes tensor NAMES, while --target-exclude excludes quant TYPES\n\n", .{});
    tools_common.io.printf("-----------------------------------------------------------------------------\n", .{});
    tools_common.io.printf(" allowed quantization types\n", .{});
    tools_common.io.printf("-----------------------------------------------------------------------------\n\n", .{});
    for (quant_options) |it| {
        if (!std.mem.eql(u8, it.name, "COPY")) {
            tools_common.io.printf("  %2d  or  ", .{@as(c_int, @intCast(it.ftype))});
        } else {
            tools_common.io.printf("          ", .{});
        }
        tools_common.io.printf(type_line, .{ @as(c_int, @intCast(it.name.len)), it.name.ptr, it.desc });
    }
    stdlib.stdio.exit(1);
}

/// `values_data`, `activations_data`, `statistics_data`: name to the
/// vectors handed to libllama.
const ImatrixData = std.StringArrayHashMapUnmanaged([]f32);

/// The three maps `load_imatrix` fills and `prepare_imatrix` filters, and
/// the statistics' column names.
const ImatrixMaps = struct {
    values: ImatrixData = .empty,
    activations: ImatrixData = .empty,
    statistics: ImatrixData = .empty,
    stats_schema: std.ArrayList([]const u8) = .empty,
};

/// `map[name]`, made if it was not there: the key owned by `a`.
fn slotFor(a: std.mem.Allocator, map: *ImatrixData, name: []const u8) !*[]f32 {
    const gop = try map.getOrPut(a, name);
    if (!gop.found_existing) {
        gop.key_ptr.* = try a.dupe(u8, name);
        gop.value_ptr.* = &.{};
    }
    return gop.value_ptr;
}

/// Ports `load_imatrix` (quantize/quantize.cpp:198 @1579b0254).
fn loadImatrix(a: std.mem.Allocator, imatrix_file: [:0]const u8, imatrix_datasets: *std.ArrayList([]const u8), maps: *ImatrixMaps) !c_int {
    const func = "load_imatrix";
    var loaded = try tools_common.imatrix_loader.Imatrix.init(a);
    if (!try tools_common.imatrix_loader.load(imatrix_file, &loaded)) {
        tools_common.io.eprintf("%s: failed to load imatrix from '%s'\n", .{ func, imatrix_file.ptr });
        stdlib.stdio.exit(1);
    }

    if (!loaded.is_legacy and !loaded.has_metadata) {
        tools_common.io.eprintf("%s: missing imatrix metadata in file %s\n", .{ func, imatrix_file.ptr });
        stdlib.stdio.exit(1);
    }

    const names = try loaded.sortedNames(a);
    for (names) |name| {
        const entry = loaded.entries.get(name).?;
        const ncounts: i64 = @intCast(entry.counts.items.len);
        if (ncounts == 0) {
            tools_common.io.eprintf("%s: no counts for entry '%.*s', skipping\n", .{ func, @as(c_int, @intCast(name.len)), name.ptr });
            continue;
        }

        const nsums: i64 = @intCast(entry.sums.items.len);
        if (nsums == 0) continue;
        const ne0: i64 = @divTrunc(nsums, ncounts);

        const values = try a.alloc(f32, @intCast(nsums));
        @memset(values, 0);
        (try slotFor(a, &maps.values, name)).* = values;

        if (!loaded.is_legacy) {
            var j: i64 = 0;
            while (j < ncounts) : (j += 1) {
                const count: f32 = @floatFromInt(entry.counts.items[@intCast(j)]);
                var i: i64 = 0;
                while (i < ne0) : (i += 1) {
                    const k: usize = @intCast(j * ne0 + i);
                    values[k] = if (count > 0.0) entry.sums.items[k] / count else 1;
                }
            }
        } else {
            const ncall = entry.counts.items[0];
            for (values, entry.sums.items) |*dst, v| dst.* = if (ncall > 0) v / @as(f32, @floatFromInt(ncall)) else v;
        }

        if (entry.activations.items.len != 0) {
            const activations = try a.alloc(f32, entry.activations.items.len);
            @memset(activations, 0);
            (try slotFor(a, &maps.activations, name)).* = activations;
            if (!loaded.is_legacy) {
                var j: i64 = 0;
                while (j < ncounts) : (j += 1) {
                    const count: f32 = @floatFromInt(entry.counts.items[@intCast(j)]);
                    var i: i64 = 0;
                    while (i < ne0) : (i += 1) {
                        const k: usize = @intCast(j * ne0 + i);
                        activations[k] = if (count > 0.0) entry.activations.items[k] / count else 0;
                    }
                }
            } else {
                const ncall = entry.counts.items[0];
                for (activations, entry.activations.items) |*dst, v| dst.* = if (ncall > 0) v / @as(f32, @floatFromInt(ncall)) else v;
            }
        }

        if (entry.stats.items.len != 0) {
            (try slotFor(a, &maps.statistics, name)).* = try a.dupe(f32, entry.stats.items);
        }
    }

    imatrix_datasets.* = loaded.datasets;
    loaded.datasets = .empty;
    maps.stats_schema = loaded.stats_schema;
    loaded.stats_schema = .empty;

    if (imatrix_datasets.items.len != 0) {
        const d0 = imatrix_datasets.items[0];
        tools_common.io.printf("%s: imatrix datasets=['%.*s'", .{ func, @as(c_int, @intCast(d0.len)), d0.ptr });
        for (imatrix_datasets.items[1..]) |d| tools_common.io.printf(", '%.*s'", .{ @as(c_int, @intCast(d.len)), d.ptr });
        tools_common.io.printf("]\n", .{});
    }

    tools_common.io.printf("%s: loaded %d importance matrix entries from %s computed on %d chunks\n", .{
        func, @as(c_int, @intCast(maps.values.count())), imatrix_file.ptr, loaded.chunk_count,
    });

    return loaded.chunk_count;
}

/// Erases every entry of `map` whose name contains `name`.
fn eraseMatching(map: *ImatrixData, name: []const u8) void {
    var i: usize = 0;
    while (i < map.count()) {
        if (std.mem.indexOf(u8, map.keys()[i], name) != null) {
            map.orderedRemoveAt(i);
        } else {
            i += 1;
        }
    }
}

/// `tmp.emplace(std::move(e))` for each entry of `map` whose name contains
/// `name`: the first insertion wins.
fn keepMatching(a: std.mem.Allocator, tmp: *ImatrixData, map: *const ImatrixData, name: []const u8) !void {
    for (map.keys(), map.values()) |k, v| {
        if (std.mem.indexOf(u8, k, name) != null) {
            const gop = try tmp.getOrPut(a, k);
            if (!gop.found_existing) gop.value_ptr.* = v;
        }
    }
}

/// Ports `prepare_imatrix` (quantize/quantize.cpp:309 @1579b0254).
fn prepareImatrix(a: std.mem.Allocator, imatrix_file: [:0]const u8, imatrix_dataset: *std.ArrayList([]const u8), included_weights: []const [:0]const u8, excluded_weights: []const [:0]const u8, maps: *ImatrixMaps) !c_int {
    var m_last_call: c_int = -1;
    if (imatrix_file.len != 0) m_last_call = try loadImatrix(a, imatrix_file, imatrix_dataset, maps);
    if (maps.values.count() == 0) return m_last_call;
    for (excluded_weights) |name| {
        eraseMatching(&maps.values, name);
        eraseMatching(&maps.activations, name);
        eraseMatching(&maps.statistics, name);
    }
    if (included_weights.len != 0) {
        var tmp_values: ImatrixData = .empty;
        var tmp_activations: ImatrixData = .empty;
        var tmp_statistics: ImatrixData = .empty;
        for (included_weights) |name| {
            try keepMatching(a, &tmp_values, &maps.values, name);
            try keepMatching(a, &tmp_activations, &maps.activations, name);
            try keepMatching(a, &tmp_statistics, &maps.statistics, name);
        }
        maps.values = tmp_values;
        maps.activations = tmp_activations;
        maps.statistics = tmp_statistics;
    }

    return m_last_call;
}

/// Ports `parse_ggml_type` (quantize/quantize.cpp:384 @1579b0254).
fn parseGgmlType(arg: [*:0]const u8) llama.impl.llama_c.ggml_type {
    var i: c_int = 0;
    while (i < llama.impl.llama_c.GGML_TYPE_COUNT) : (i += 1) {
        const t: llama.impl.llama_c.ggml_type = @intCast(i);
        const name = llama.impl.llama_c.ggml_type_name(t);
        if (name != null and striequals(std.mem.span(name), std.mem.span(arg))) return t;
    }
    tools_common.io.eprintf("\n%s: invalid ggml_type '%s'\n\n", .{ "parse_ggml_type", arg });
    return llama.impl.llama_c.GGML_TYPE_COUNT;
}

/// Ports `parse_tensor_type` (quantize/quantize.cpp:396 @1579b0254).
fn parseTensorType(a: std.mem.Allocator, data: [:0]const u8, tensor_type: *std.ArrayList(TensorTypeOption)) !bool {
    const func = "parse_tensor_type";
    const sep_idx = std.mem.indexOfScalar(u8, data, '=') orelse {
        tools_common.io.printf("\n%s: malformed tensor type '%s'\n\n", .{ func, data.ptr });
        return false;
    };

    const tn_len = sep_idx;
    if (tn_len == 0) {
        tools_common.io.printf("\n%s: missing tensor name\n\n", .{func});
        return false;
    }
    if (data.len - sep_idx == 1) {
        tools_common.io.printf("\n%s: missing quantization type\n\n", .{func});
        return false;
    }

    const tn = try a.dupeSentinel(u8, data[0..tn_len], 0);
    for (tn) |*ch| ch.* = std.ascii.toLower(ch.*);
    const qt = data[sep_idx + 1 ..];
    const opt: TensorTypeOption = .{ .name = tn, .type = parseGgmlType(qt.ptr) };
    try tensor_type.append(a, opt);
    if (opt.type == llama.impl.llama_c.GGML_TYPE_COUNT) {
        tools_common.io.printf("\n%s: invalid quantization type '%s'\n\n", .{ func, qt.ptr });
        return false;
    }

    return true;
}

/// Ports `parse_tensor_type_file` (quantize/quantize.cpp:428 @1579b0254): each
/// white-space-separated word of the file, as `file >> arg` reads them.
fn parseTensorTypeFile(a: std.mem.Allocator, std_io: std.Io, filename: [:0]const u8, tensor_type: *std.ArrayList(TensorTypeOption)) !bool {
    const text = stdlib.file.readText(std_io, a, filename) catch |e| {
        tools_common.io.printf("\n%s: failed to open file '%s': %s\n\n", .{ "parse_tensor_type_file", filename.ptr, stdlib.errno.text(e) });
        return false;
    };
    defer a.free(text);

    var words = std.mem.tokenizeAny(u8, text, &std.ascii.whitespace);
    while (words.next()) |word| {
        const arg = try a.dupeSentinel(u8, word, 0);
        if (!try parseTensorType(a, arg, tensor_type)) return false;
    }

    return true;
}

/// Ports `parse_layer_prune` (quantize/quantize.cpp:445 @1579b0254).
fn parseLayerPrune(a: std.mem.Allocator, data: [:0]const u8, prune_layers: *std.ArrayList(i32)) !bool {
    const func = "parse_layer_prune";
    var block_ids = try stdlib.strings.split(a, data, ',');
    defer block_ids.deinit(a);
    for (block_ids.items) |block_id| {
        const z = try a.dupeSentinel(u8, block_id, 0);
        const id: c_int = switch (stdlib.num.stoi(z)) {
            .ok => |v| v,
            else => -1,
        };
        if (id < 0) {
            tools_common.io.printf("\n%s: invalid layer id '%s'\n\n", .{ func, z.ptr });
            return false;
        }
        try prune_layers.append(a, id);
    }

    std.mem.sort(i32, prune_layers.items, {}, std.sort.asc(i32));
    // `std::unique`, then erase the tail
    var w: usize = 0;
    for (prune_layers.items, 0..) |v, i| {
        if (i == 0 or v != prune_layers.items[w - 1]) {
            prune_layers.items[w] = v;
            w += 1;
        }
    }
    prune_layers.shrinkRetainingCapacity(w);
    return true;
}

/// Ports `parse_target_bpw` (quantize/quantize.cpp:471 @1579b0254):
/// `std::stof`, its two throws caught alike.
fn parseTargetBpw(data: [:0]const u8, target_bpw: *f32) bool {
    const func = "parse_target_bpw";
    const p = stdlib.num.strtof(data);
    if (p.end == 0 or p.range) {
        tools_common.io.printf("\n%s: '%s' is not valid. Target bits per weight (bpw) must be a number between 0.0 and 16.0\n\n", .{ func, data.ptr });
        return false;
    }
    target_bpw.* = p.value;
    if (!std.math.isFinite(target_bpw.*) or target_bpw.* < 0.0 or target_bpw.* > 16.0) {
        tools_common.io.printf("\n%s: target bits per weight (bpw) must be a number between 0.0 and 16.0\n\n", .{func});
        return false;
    }

    return true;
}

/// Ports `parse_target_size` (quantize/quantize.cpp:492 @1579b0254): a
/// number of bytes with an optional unit.
fn parseTargetSize(a: std.mem.Allocator, data: [:0]const u8, target_size: *i64) !bool {
    const func = "parse_target_size";
    const p = stdlib.num.strtod(data);
    const val = p.value;
    if (p.end == 0 or !std.math.isFinite(val) or val < 0) {
        tools_common.io.printf("\n%s: invalid target file size '%s'\n\n", .{ func, data.ptr });
        return false;
    }

    const suffix = try a.dupeSentinel(u8, data[p.end..], 0);
    for (suffix) |*ch| ch.* = std.ascii.toLower(ch.*);

    var mul: i64 = 0;
    if (suffix.len == 0 or std.mem.eql(u8, suffix, "b")) {
        mul = 1;
    } else if (std.mem.eql(u8, suffix, "k") or std.mem.eql(u8, suffix, "kib")) {
        mul = 1024;
    } else if (std.mem.eql(u8, suffix, "m") or std.mem.eql(u8, suffix, "mib")) {
        mul = 1024 * 1024;
    } else if (std.mem.eql(u8, suffix, "g") or std.mem.eql(u8, suffix, "gib")) {
        mul = 1024 * 1024 * 1024;
    } else if (std.mem.eql(u8, suffix, "t") or std.mem.eql(u8, suffix, "tib")) {
        mul = 1024 * 1024 * 1024 * 1024;
    } else {
        tools_common.io.printf("\n%s: invalid unit '%s' in '%s'. Allowed: b, k or kib, m or mib, g or gib, t or tib\n\n", .{ func, suffix.ptr, data.ptr });
        return false;
    }

    const mul_f: f64 = @floatFromInt(mul);
    if (val * mul_f >= @as(f64, @floatFromInt(std.math.maxInt(i64)))) {
        tools_common.io.printf("\n%s: invalid target file size '%s'\n\n", .{ func, data.ptr });
        return false;
    }

    target_size.* = @intFromFloat(val * mul_f);
    return true;
}

/// Ports `parse_target_exclude` (quantize/quantize.cpp:533 @1579b0254): type
/// names, case folded, or their ordinals; each kept once.
fn parseTargetExclude(a: std.mem.Allocator, data: [:0]const u8, target_exclude: *std.ArrayList(llama.impl.llama_c.ggml_type)) !bool {
    const func = "parse_target_exclude";
    var tokens = try stdlib.strings.split(a, data, ',');
    defer tokens.deinit(a);
    for (tokens.items) |token| {
        var t: llama.impl.llama_c.ggml_type = llama.impl.llama_c.GGML_TYPE_COUNT;
        var i: c_int = 0;
        while (i < llama.impl.llama_c.GGML_TYPE_COUNT) : (i += 1) {
            const name = llama.impl.llama_c.ggml_type_name(@intCast(i));
            if (name != null and striequals(std.mem.span(name), token)) {
                t = @intCast(i);
                break;
            }
        }

        if (t == llama.impl.llama_c.GGML_TYPE_COUNT) {
            var numeric = token.len != 0;
            for (token) |ch| {
                if (!std.ascii.isDigit(ch)) numeric = false;
            }
            const ordinal: c_long = if (numeric) stdlib.num.strtol(token, 10).value else -1;
            if (ordinal >= 0 and ordinal < llama.impl.llama_c.GGML_TYPE_COUNT) t = @intCast(ordinal);
        }

        if (t == llama.impl.llama_c.GGML_TYPE_COUNT) {
            tools_common.io.printf("\n%s: invalid quant type '%.*s' for --target-exclude\n\n", .{ func, @as(c_int, @intCast(token.len)), token.ptr });
            return false;
        }

        if (std.mem.indexOfScalar(llama.impl.llama_c.ggml_type, target_exclude.items, t) == null) {
            try target_exclude.append(a, t);
        }
    }

    return true;
}

/// Ports `get_ftype` (quantize/quantize.cpp:571 @1579b0254): the type of
/// the first `quant_bpw` key not below `bpw` (`std::map::lower_bound`).
fn getFtype(bpw: f32) [:0]const u8 {
    const quant_bpw = [_]struct { f32, [:0]const u8 }{
        .{ 1.5625, "IQ1_S" },
        .{ 1.7500, "IQ1_M" },
        .{ 2.0625, "IQ2_XXS" },
        .{ 2.3125, "IQ2_XS" },
        .{ 2.5625, "IQ2_S" },
        .{ 2.6250, "Q2_K" },
        .{ 3.0625, "IQ3_XXS" },
        .{ 3.4375, "Q3_K" },
        .{ 4.2500, "IQ4_XS" },
        .{ 4.5000, "Q4_K" },
        .{ 5.5000, "Q5_K" },
        .{ 6.5625, "Q6_K" },
        .{ 8.5000, "Q8_0" },
        .{ 16.0000, "F16" },
    };
    for (quant_bpw) |e| {
        if (!(e[0] < bpw)) return e[1];
    }
    // `end()->second`: unreachable, `parse_target_bpw` caps `bpw` at 16
    return quant_bpw[quant_bpw.len - 1][1];
}

/// Ports `interrupt_signal` (quantize/quantize.cpp:592 @1579b0254): the first
/// signal that asked to stop, 0 for none.
var interrupt_signal = std.atomic.Value(c_int).init(0);

/// Ports `signal_handler` (quantize/quantize.cpp:596 @1579b0254): try to
/// save the state checkpoint if interrupted while scoring.
fn signalHandler(signo: c_int) void {
    _ = interrupt_signal.cmpxchgStrong(0, signo, .seq_cst, .seq_cst);
}

fn posixSignalHandler(signo: std.posix.SIG) callconv(.c) void {
    signalHandler(@intCast(@backingInt(signo)));
}

/// The Windows arm of the handler, upstream's `console_ctrl_handler` lambda
/// in `llama_quantize`: Ctrl+C as `SIGINT` (2).
fn consoleCtrlHandler(ctrl_type: u32) callconv(.winapi) c_int {
    const ctrl_c_event: u32 = 0;
    if (ctrl_type == ctrl_c_event) {
        signalHandler(2);
        return 1;
    }
    return 0;
}

const win32 = struct {
    extern "kernel32" fn SetConsoleCtrlHandler(handler: ?*const fn (u32) callconv(.winapi) c_int, add: c_int) callconv(.winapi) c_int;
};

/// Ports `is_interrupted` (quantize/quantize.cpp:602 @1579b0254).
fn isInterrupted(_: ?*anyopaque) callconv(.c) bool {
    return interrupt_signal.load(.seq_cst) != 0;
}

/// The C's `strncpy(dst, src, 127); dst[127] = 0` into a `char[128]`.
fn copyStr128(dst: *[128]u8, src: []const u8) void {
    @memset(dst, 0);
    const n = @min(src.len, 127);
    @memcpy(dst[0..n], src[0..n]);
}

/// `std::filesystem::path(p).filename().string()`: what follows the last
/// separator, empty after a trailing one; on Windows `\\` separates too, and
/// a drive's `C:` is the root name.
fn pathFilename(p: []const u8) []const u8 {
    var start: usize = 0;
    if (comptime builtin.os.tag == .windows) {
        if (p.len >= 2 and p[1] == ':' and std.ascii.isAlphabetic(p[0])) start = 2;
    }
    var i = p.len;
    while (i > start) : (i -= 1) {
        const ch = p[i - 1];
        if (ch == '/' or (builtin.os.tag == .windows and ch == '\\')) break;
    }
    return p[i..];
}

/// `{name, data, size}` for each entry of `map`, then the `{nullptr,
/// nullptr, 0}` terminator; the names are copied NUL-terminated into `a`.
fn appendImatrixData(a: std.mem.Allocator, out: *std.ArrayList(llama.impl.llama_c.llama_model_imatrix_data), map: *const ImatrixData) !void {
    for (map.keys(), map.values()) |k, v| {
        try out.append(a, .{ .name = (try a.dupeSentinel(u8, k, 0)).ptr, .data = v.ptr, .size = v.len });
    }
    try out.append(a, .{ .name = null, .data = null, .size = 0 }); // array terminator
}

/// Ports `llama_quantize` (quantize/quantize.cpp:607 @1579b0254).
fn quantize(a: std.mem.Allocator, std_io: std.Io, argv_in: []const [:0]const u8) !u8 {
    const func = "llama_quantize";
    var argv = argv_in;
    const exe = argv[0].ptr;
    if (argv.len < 3) usage(exe);

    var params = llama.api.quant.llama_model_quantize_default_params();

    var arg_idx: usize = 1;
    var imatrix_file: [:0]const u8 = "";
    var included_weights: std.ArrayList([:0]const u8) = .empty;
    var excluded_weights: std.ArrayList([:0]const u8) = .empty;
    var kv_overrides: std.ArrayList(llama.impl.llama_c.llama_model_kv_override) = .empty;
    var tensor_type_opts: std.ArrayList(TensorTypeOption) = .empty;
    var prune_layers: std.ArrayList(i32) = .empty;
    var target_exclude: std.ArrayList(llama.impl.llama_c.ggml_type) = .empty;
    var target_bpw: f32 = -1.0;
    var target_size: i64 = -1;

    while (arg_idx < argv.len and std.mem.startsWith(u8, argv[arg_idx], "--")) : (arg_idx += 1) {
        const arg = argv[arg_idx];
        const last = arg_idx == argv.len - 1;
        if (std.mem.eql(u8, arg, "--leave-output-tensor")) {
            params.quantize_output_tensor = false;
        } else if (std.mem.eql(u8, arg, "--output-tensor-type")) {
            if (last) usage(exe);
            arg_idx += 1;
            params.output_tensor_type = parseGgmlType(argv[arg_idx].ptr);
            if (params.output_tensor_type == llama.impl.llama_c.GGML_TYPE_COUNT) usage(exe);
        } else if (std.mem.eql(u8, arg, "--token-embedding-type")) {
            if (last) usage(exe);
            arg_idx += 1;
            params.token_embedding_type = parseGgmlType(argv[arg_idx].ptr);
            if (params.token_embedding_type == llama.impl.llama_c.GGML_TYPE_COUNT) usage(exe);
        } else if (std.mem.eql(u8, arg, "--tensor-type")) {
            if (last) usage(exe);
            arg_idx += 1;
            if (!try parseTensorType(a, argv[arg_idx], &tensor_type_opts)) usage(exe);
        } else if (std.mem.eql(u8, arg, "--tensor-type-file")) {
            if (last) usage(exe);
            arg_idx += 1;
            if (!try parseTensorTypeFile(a, std_io, argv[arg_idx], &tensor_type_opts)) usage(exe);
        } else if (std.mem.eql(u8, arg, "--target-bpw")) {
            if (last) usage(exe);
            arg_idx += 1;
            if (!parseTargetBpw(argv[arg_idx], &target_bpw)) usage(exe);
        } else if (std.mem.eql(u8, arg, "--target-size")) {
            if (last) usage(exe);
            arg_idx += 1;
            if (!try parseTargetSize(a, argv[arg_idx], &target_size)) usage(exe);
        } else if (std.mem.eql(u8, arg, "--target-exclude")) {
            if (last) usage(exe);
            arg_idx += 1;
            if (!try parseTargetExclude(a, argv[arg_idx], &target_exclude)) usage(exe);
        } else if (std.mem.eql(u8, arg, "--state-file")) {
            if (arg_idx + 1 < argv.len and (argv[arg_idx + 1].len == 0 or argv[arg_idx + 1][0] != '-')) {
                arg_idx += 1;
                params.state_file = argv[arg_idx].ptr;
            } else {
                params.state_file = "";
            }
        } else if (std.mem.eql(u8, arg, "--prune-layers")) {
            if (last) usage(exe);
            arg_idx += 1;
            if (!try parseLayerPrune(a, argv[arg_idx], &prune_layers)) usage(exe);
        } else if (std.mem.eql(u8, arg, "--override-kv")) {
            if (last) usage(exe);
            arg_idx += 1;
            if (!try tools_common.arg.parseKvOverride(argv[arg_idx], &kv_overrides, a)) usage(exe);
        } else if (std.mem.eql(u8, arg, "--dry-run")) {
            params.dry_run = true;
        } else if (std.mem.eql(u8, arg, "--allow-requantize")) {
            params.allow_requantize = true;
        } else if (std.mem.eql(u8, arg, "--pure")) {
            params.pure = true;
        } else if (std.mem.eql(u8, arg, "--imatrix")) {
            if (last) usage(exe);
            arg_idx += 1;
            imatrix_file = argv[arg_idx];
        } else if (std.mem.eql(u8, arg, "--include-weights")) {
            if (last) usage(exe);
            arg_idx += 1;
            try included_weights.append(a, argv[arg_idx]);
        } else if (std.mem.eql(u8, arg, "--exclude-weights")) {
            if (last) usage(exe);
            arg_idx += 1;
            try excluded_weights.append(a, argv[arg_idx]);
        } else if (std.mem.eql(u8, arg, "--keep-split")) {
            params.keep_split = true;
        } else if (std.mem.eql(u8, arg, "--max-buffer-size")) {
            if (last) usage(exe);
            arg_idx += 1;
            const mib = stdlib.num.atoi(argv[arg_idx]);
            if (mib <= 0) {
                tools_common.io.eprintf("%s: invalid --max-buffer-size '%s'\n", .{ func, argv[arg_idx].ptr });
                return 1;
            }
            params.max_buf_size = @as(usize, @intCast(mib)) * 1024 * 1024;
        } else {
            usage(exe);
        }
    }

    if (argv.len - arg_idx < 2) {
        tools_common.io.printf("%s: bad arguments\n", .{exe});
        usage(exe);
    }
    if (included_weights.items.len != 0 and excluded_weights.items.len != 0) usage(exe);
    if (target_bpw != -1.0 and target_size != -1) usage(exe);

    var imatrix_datasets: std.ArrayList([]const u8) = .empty;
    var maps: ImatrixMaps = .{};
    const m_last_call = try prepareImatrix(a, imatrix_file, &imatrix_datasets, included_weights.items, excluded_weights.items, &maps);

    var vdata: std.ArrayList(llama.impl.llama_c.llama_model_imatrix_data) = .empty;
    var adata: std.ArrayList(llama.impl.llama_c.llama_model_imatrix_data) = .empty;
    var sdata: std.ArrayList(llama.impl.llama_c.llama_model_imatrix_data) = .empty;
    var sschema: std.ArrayList(?[*:0]const u8) = .empty;
    var tto: std.ArrayList(llama.impl.llama_c.llama_model_tensor_override) = .empty;

    if (maps.values.count() != 0) {
        try appendImatrixData(a, &vdata, &maps.values);
        params.imatrix = vdata.items.ptr;
        {
            var kvo = std.mem.zeroes(llama.impl.llama_c.llama_model_kv_override);
            @memcpy(kvo.key[0..kv_imatrix_file.len], kv_imatrix_file);
            kvo.tag = llama.impl.llama_c.LLAMA_KV_OVERRIDE_TYPE_STR;
            const fname_imatrix = pathFilename(imatrix_file);
            copyStr128(&kvo.unnamed_0.val_str, fname_imatrix);
            try kv_overrides.append(a, kvo);
        }
        if (imatrix_datasets.items.len != 0) {
            var kvo = std.mem.zeroes(llama.impl.llama_c.llama_model_kv_override);
            // TODO: list multiple datasets when there are more than one
            @memcpy(kvo.key[0..kv_imatrix_dataset.len], kv_imatrix_dataset);
            kvo.tag = llama.impl.llama_c.LLAMA_KV_OVERRIDE_TYPE_STR;
            const fname_dataset = pathFilename(imatrix_datasets.items[0]);
            copyStr128(&kvo.unnamed_0.val_str, fname_dataset[0 .. std.mem.indexOfScalar(u8, fname_dataset, 0) orelse fname_dataset.len]);
            try kv_overrides.append(a, kvo);
        }
        {
            var kvo = std.mem.zeroes(llama.impl.llama_c.llama_model_kv_override);
            @memcpy(kvo.key[0..kv_imatrix_n_entries.len], kv_imatrix_n_entries);
            kvo.tag = llama.impl.llama_c.LLAMA_KV_OVERRIDE_TYPE_INT;
            kvo.unnamed_0.val_i64 = @intCast(maps.values.count());
            try kv_overrides.append(a, kvo);
        }
        if (m_last_call > 0) {
            var kvo = std.mem.zeroes(llama.impl.llama_c.llama_model_kv_override);
            @memcpy(kvo.key[0..kv_imatrix_n_chunks.len], kv_imatrix_n_chunks);
            kvo.tag = llama.impl.llama_c.LLAMA_KV_OVERRIDE_TYPE_INT;
            kvo.unnamed_0.val_i64 = m_last_call;
            try kv_overrides.append(a, kvo);
        }
    }
    if (maps.activations.count() != 0) {
        try appendImatrixData(a, &adata, &maps.activations);
        params.activations = adata.items.ptr;
    }
    if (maps.statistics.count() != 0) {
        try appendImatrixData(a, &sdata, &maps.statistics);
        params.statistics = sdata.items.ptr;
        for (maps.stats_schema.items) |name| try sschema.append(a, (try a.dupeSentinel(u8, name, 0)).ptr);
        try sschema.append(a, null); // array terminator
        params.stats_schema = @ptrCast(sschema.items.ptr);
    }
    if (kv_overrides.items.len != 0) {
        try kv_overrides.append(a, std.mem.zeroes(llama.impl.llama_c.llama_model_kv_override));
        params.kv_overrides = kv_overrides.items.ptr;
    }
    if (tensor_type_opts.items.len != 0) {
        for (tensor_type_opts.items) |tt| try tto.append(a, .{ .pattern = tt.name.ptr, .type = tt.type });
        try tto.append(a, .{ .pattern = null, .type = llama.impl.llama_c.GGML_TYPE_COUNT }); // array terminator
        params.tt_overrides = tto.items.ptr;
    }
    if (target_exclude.items.len != 0) {
        try target_exclude.append(a, llama.impl.llama_c.GGML_TYPE_COUNT); // array terminator
        params.target_exclude = target_exclude.items.ptr;
    }
    if (prune_layers.items.len != 0) {
        try prune_layers.append(a, -1); // array terminator
        params.prune_layers = prune_layers.items.ptr;
    }
    if (target_bpw != -1.0) params.target_bpw = target_bpw;
    if (target_size != -1) params.target_size = target_size;

    llama.api.llama.llama_backend_init();

    // parse command line arguments
    const fname_inp = argv[arg_idx];
    arg_idx += 1;
    var fname_out: []const u8 = "";

    var ftype_str: []const u8 = "";
    const suffix = ".gguf";
    if (try tryParseFtype(a, argv[arg_idx], &params.ftype, &ftype_str)) {
        // argv[arg_idx] is the ftype directly: <input> <ftype>
        if (!params.dry_run) {
            var fpath: []const u8 = "";
            if (std.mem.lastIndexOfAny(u8, fname_inp, "/\\")) |pos| fpath = fname_inp[0 .. pos + 1];

            // export as [inp path]/ggml-model-[ftype]. Only add extension if there is no splitting
            fname_out = try std.mem.concat(a, u8, &.{ fpath, "ggml-model-", ftype_str, if (params.keep_split) "" else suffix });
        }
        arg_idx += 1;
        if (std.mem.eql(u8, ftype_str, "COPY")) params.only_copy = true;
    } else {
        // argv[arg_idx] is not a valid ftype, so treat it as output path: <input> <output> <ftype>
        fname_out = argv[arg_idx];
        if (params.keep_split and std.mem.indexOf(u8, fname_out, suffix) != null) {
            fname_out = fname_out[0 .. fname_out.len - suffix.len];
        }
        arg_idx += 1;

        // If --target-bpw or --target-size are set, select a quantization type and ignore any user specified type
        if (params.target_bpw != -1.0 or params.target_size != -1) {
            const ftype: [:0]const u8 = if (params.target_bpw != -1.0) getFtype(params.target_bpw) else "F16";
            var tmp_argv: std.ArrayList([:0]const u8) = .empty;
            try tmp_argv.appendSlice(a, argv);
            if (argv.len == arg_idx) {
                try tmp_argv.append(a, ftype);
            } else {
                tmp_argv.items[arg_idx] = ftype;
            }
            argv = tmp_argv.items;
        } else if (argv.len <= arg_idx) {
            tools_common.io.eprintf("%s: missing ftype\n", .{func});
            return 1;
        }
        if (!try tryParseFtype(a, argv[arg_idx], &params.ftype, &ftype_str)) {
            tools_common.io.eprintf("%s: invalid ftype '%s'\n", .{ func, argv[arg_idx].ptr });
            return 1;
        }
        if (std.mem.eql(u8, ftype_str, "COPY")) params.only_copy = true;
        arg_idx += 1;
    }

    // parse nthreads
    if (argv.len > arg_idx) {
        switch (stdlib.num.stoi(argv[arg_idx])) {
            .ok => |n| params.nthread = n,
            else => |e| {
                tools_common.io.eprintf("%s: invalid nthread '%s' (%s)\n", .{ func, argv[arg_idx].ptr, e.what() });
                return 1;
            },
        }
    }

    const out_z = try a.dupeSentinel(u8, fname_out, 0);
    const ftype_z = try a.dupeSentinel(u8, ftype_str, 0);
    if (!params.dry_run) {
        if (stdlib.fs.equivalent(fname_inp, out_z)) {
            tools_common.io.eprintf("%s: error: input and output files are the same: '%s'\n", .{ func, fname_inp.ptr });
            return 1;
        }
    }

    tools_common.build_info.print(llama.api.llama.llama_version(), stdlib.stdio.stderr());

    if (params.dry_run) {
        tools_common.io.eprintf("%s: calculating quantization size for '%s' as %s", .{ func, fname_inp.ptr, ftype_z.ptr });
    } else {
        tools_common.io.eprintf("%s: quantizing '%s' to '%s' as %s", .{ func, fname_inp.ptr, out_z.ptr, ftype_z.ptr });
    }

    if (params.nthread > 0) tools_common.io.eprintf(" using %d threads", .{params.nthread});
    tools_common.io.eprintf("\n", .{});

    // handle SIGINT and SIGTERM
    {
        if (comptime builtin.os.tag != .windows) {
            var sigint_action: std.posix.Sigaction = .{
                .handler = .{ .handler = posixSignalHandler },
                .mask = std.posix.sigemptyset(),
                .flags = std.posix.SA.RESTART,
            };
            std.posix.sigaction(std.posix.SIG.INT, &sigint_action, null);
            std.posix.sigaction(std.posix.SIG.TERM, &sigint_action, null);
        } else {
            _ = win32.SetConsoleCtrlHandler(consoleCtrlHandler, 1);
        }
        params.abort_callback = isInterrupted;
    }

    const t_main_start_us = llama.api.llama.llama_time_us();

    var t_quantize_us: i64 = 0;

    // load the model
    {
        const t_start_us = llama.api.llama.llama_time_us();

        if (llama.api.quant.llama_model_quantize(fname_inp.ptr, out_z.ptr, &params) != 0) {
            tools_common.io.eprintf("%s: failed to quantize model from '%s'\n", .{ func, fname_inp.ptr });
            const signo = interrupt_signal.load(.seq_cst);
            if (comptime builtin.os.tag != .windows) {
                // ensure that a calling shell or script stops too...
                if (signo != 0) {
                    _ = stdlib.libc.signal(signo, 0); // SIG_DFL
                    std.posix.raise(@fromBackingInt(@intCast(signo))) catch {};
                }
            }
            // ...as a shell reports a process that the signal killed
            return if (signo != 0) @intCast(128 + signo) else 1;
        }

        t_quantize_us = llama.api.llama.llama_time_us() - t_start_us;
    }

    // report timing
    {
        const t_main_end_us = llama.api.llama.llama_time_us();

        tools_common.io.printf("\n", .{});
        tools_common.io.printf("%s: quantize time = %8.2f ms\n", .{ func, @as(f64, @floatFromInt(t_quantize_us)) / 1000.0 });
        tools_common.io.printf("%s:    total time = %8.2f ms\n", .{ func, @as(f64, @floatFromInt(t_main_end_us - t_main_start_us)) / 1000.0 });
    }

    llama.api.llama.llama_backend_free();

    return 0;
}

/// Ports `main` (tools/quantize/main.cpp:3 @1579b0254).
pub fn main(init: std.process.Init) !u8 {
    stdlib.stdio.bufferAsC();
    stdlib.env.set(init.environ_map);
    defer stdlib.stdio.flushAll();
    const arena = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(arena);
    return quantize(arena, init.io, argv);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
