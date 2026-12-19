//! The Vulkan backend's shader generator: enumerates every SPIR-V variant
//! the host layer loads, compiles one GLSL source's variants with `glslc`,
//! and writes the header and the per-source `.cpp` that embed them.
//!
//! # Provenance
//!
//! Ported from
//! `llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`
//! at v1.1.1 (`1579b0254`). A host tool the build runs (`build/llamacpp.zig`'s
//! `vulkanShaders`), once for the header and once per `.comp` file, as
//! upstream's CMake does; not library code.
//!
//! The `GGML_VULKAN_*_GLSLC_SUPPORT` macros the C++ is compiled with are the
//! `config` options of the same features (`vulkan_glslc_features`), so the
//! `#if` arms are comptime branches. `GGML_VULKAN_SHADER_DEBUG_INFO` is never
//! defined by the build, so its `-g` is not ported.
//!
//! What it reproduces: the variant names and every define of each, in
//! `std::map` order (sorted by key; `merge_maps` and an initializer list
//! keep a key's first value, `operator[]` replaces it); the `glslc` command
//! lines; at most `min(16, hardware_concurrency)` compiles at once; the
//! header and `.cpp` text byte for byte; the flags and the exit codes.
//! `testing/scripts/vk-gen-diff` holds it to the C++ on all of that.
//!
//! On Windows the C++ quotes the two paths itself, because it joins the
//! command into one `CreateProcessA` line; `std.process.run` quotes every
//! argument, so the paths go unquoted and the child sees the same `argv`.

const std = @import("std");
const builtin = @import("builtin");
const stdlib = @import("stdlib");
const config = @import("config");

/// The `GGML_VULKAN_*_GLSLC_SUPPORT` macros.
const coopmat_glslc = config.vk_coopmat_glslc;
const coopmat2_glslc = config.vk_coopmat2_glslc;
const coopmat2_decode_vector_glslc = config.vk_coopmat2_decode_vector_glslc;
const coopmat_maintenance1_glslc = config.vk_coopmat_maintenance1_glslc;
const integer_dot_glslc = config.vk_integer_dot_glslc;
const bfloat16_glslc = config.vk_bfloat16_glslc;
const float_e2m1_glslc = config.vk_float_e2m1_glslc;
const float_e4m3_glslc = config.vk_float_e4m3_glslc;

/// Every allocation the generator makes lives until it exits, as the C++'s
/// globals do: thread-safe, never freed.
const gpa = std.heap.smp_allocator;

/// The process's `Io`, from `main`.
var io: std.Io = undefined;

/// Ports `lock` and `shader_fnames` (vulkan-shaders-gen.cpp:36, 37 @1579b0254).
var lock: stdlib.sync.Mutex = .{};
var shader_fnames: std.ArrayList(Fname) = .empty;

/// One `std::pair<std::string, std::string>`: a variant's name and its
/// SPIR-V path.
const Fname = struct {
    name: []const u8,
    path: []const u8,

    /// `operator<` on the pair: name, then path, by byte.
    fn lessThan(_: void, a: Fname, b: Fname) bool {
        return switch (std.mem.order(u8, a.name, b.name)) {
            .lt => true,
            .gt => false,
            .eq => std.mem.lessThan(u8, a.path, b.path),
        };
    }
};

/// Ports `compile_failed` (vulkan-shaders-gen.cpp:40 @1579b0254): set when a
/// shader fails, so the build stops instead of embedding a broken set.
var compile_failed: std.atomic.Value(bool) = .init(false);

/// Ports `GLSLC`, `input_filepath`, `output_dir`, `target_hpp`, `target_cpp`
/// (vulkan-shaders-gen.cpp:43, 44, 45, 46, 47 @1579b0254).
var GLSLC: []const u8 = "glslc";
var input_filepath: []const u8 = "";
var output_dir: []const u8 = "/tmp";
var target_hpp: []const u8 = "";
var target_cpp: []const u8 = "";

/// Ports `type_names` (vulkan-shaders-gen.cpp:49 @1579b0254).
const type_names = [_][]const u8{
    "f32",     "f16",    "q1_0",  "q2_0",    "q4_0",    "q4_1",   "q5_0",   "q5_1",
    "q8_0",    "q2_k",   "q3_k",  "q4_k",    "q5_k",    "q6_k",   "iq1_s",  "iq1_m",
    "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s",   "iq4_xs", "iq4_nl", "mxfp4",
    "nvfp4",   "tq1_0",  "tq2_0", "bf16",    "f8_e4m3",
};

/// Ports `MatMulIdType` (vulkan-shaders-gen.cpp:81 @1579b0254).
const MatMulIdType = enum { NONE, DEFAULT, SUBGROUP };

// -----------------------------------------------------------------------------
// std::map<std::string, std::string>

/// A `std::map<std::string, std::string>`: keys sorted by byte, each once.
/// Immutable; every operation returns a new map.
const Map = struct {
    keys: []const []const u8 = &.{},
    vals: []const []const u8 = &.{},

    /// Construction from an initializer list: a repeated key keeps its first
    /// value, as `std::map`'s range insert does.
    fn of(pairs: []const [2][]const u8) Map {
        var m: Map = .{};
        for (pairs) |p| m = m.insert(p[0], p[1]);
        return m;
    }

    fn find(m: Map, k: []const u8) struct { found: bool, at: usize } {
        var lo: usize = 0;
        var hi: usize = m.keys.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            switch (std.mem.order(u8, m.keys[mid], k)) {
                .lt => lo = mid + 1,
                .gt => hi = mid,
                .eq => return .{ .found = true, .at = mid },
            }
        }
        return .{ .found = false, .at = lo };
    }

    fn with(m: Map, pos: usize, k: []const u8, v: []const u8, replace: bool) Map {
        const n = m.keys.len + @intFromBool(!replace);
        const keys = gpa.alloc([]const u8, n) catch oom();
        const vals = gpa.alloc([]const u8, n) catch oom();
        @memcpy(keys[0..pos], m.keys[0..pos]);
        @memcpy(vals[0..pos], m.vals[0..pos]);
        keys[pos] = k;
        vals[pos] = v;
        const rest = if (replace) pos + 1 else pos;
        @memcpy(keys[pos + 1 ..], m.keys[rest..]);
        @memcpy(vals[pos + 1 ..], m.vals[rest..]);
        return .{ .keys = keys, .vals = vals };
    }

    /// `map.insert({k, v})`: nothing when `k` is present.
    fn insert(m: Map, k: []const u8, v: []const u8) Map {
        const f = m.find(k);
        return if (f.found) m else m.with(f.at, k, v, false);
    }

    /// `map[k] = v`.
    fn set(m: Map, k: []const u8, v: []const u8) Map {
        const f = m.find(k);
        return m.with(f.at, k, v, f.found);
    }

    /// `map.erase(k)`.
    fn erase(m: Map, k: []const u8) Map {
        const f = m.find(k);
        if (!f.found) return m;
        const keys = gpa.alloc([]const u8, m.keys.len - 1) catch oom();
        const vals = gpa.alloc([]const u8, m.keys.len - 1) catch oom();
        @memcpy(keys[0..f.at], m.keys[0..f.at]);
        @memcpy(vals[0..f.at], m.vals[0..f.at]);
        @memcpy(keys[f.at..], m.keys[f.at + 1 ..]);
        @memcpy(vals[f.at..], m.vals[f.at + 1 ..]);
        return .{ .keys = keys, .vals = vals };
    }

    /// `map.at(k)`.
    fn at(m: Map, k: []const u8) []const u8 {
        const f = m.find(k);
        if (!f.found) fatal("std::map::at: key not found", .{});
        return m.vals[f.at];
    }
};

/// Ports `merge_maps` (vulkan-shaders-gen.cpp:433 @1579b0254): `a`, then the
/// keys of `b` that `a` lacks.
fn mergeMaps(a: Map, b: Map) Map {
    var r = a;
    for (b.keys, b.vals) |k, v| r = r.insert(k, v);
    return r;
}

/// `merge_maps(a, {...})`.
fn mm(a: Map, pairs: []const [2][]const u8) Map {
    return mergeMaps(a, Map.of(pairs));
}

fn oom() noreturn {
    fatal("out of memory", .{});
}

/// Prints to stderr and exits 1: an uncaught C++ exception's effect.
fn fatal(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print(fmt ++ "\n", args);
    std.process.exit(1);
}

/// `std::string` concatenation.
fn cat(parts: []const []const u8) []const u8 {
    return std.mem.concat(gpa, u8, parts) catch oom();
}

// -----------------------------------------------------------------------------
// Helpers

/// Ports `execute_command` (vulkan-shaders-gen.cpp:89 @1579b0254): runs
/// `command`, collecting its output.
///
/// Return: its exit code, -1 when it did not exit normally; the C++'s
/// exceptions as errors.
fn executeCommand(command: []const []const u8, stdout_str: *[]const u8, stderr_str: *[]const u8) !i32 {
    const res = try std.process.run(gpa, io, .{ .argv = command });
    stdout_str.* = res.stdout;
    stderr_str.* = res.stderr;
    return switch (res.term) {
        .exited => |code| code,
        else => -1,
    };
}

/// Ports `directory_exists` (vulkan-shaders-gen.cpp:196 @1579b0254).
fn directoryExists(path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    d.close(io);
    return true;
}

/// Ports `create_directory` (vulkan-shaders-gen.cpp:204 @1579b0254): one
/// level, an existing one accepted.
fn createDirectory(path: []const u8) bool {
    std.Io.Dir.cwd().createDir(io, path, .default_dir) catch |err| switch (err) {
        error.PathAlreadyExists => return true,
        else => return false,
    };
    return true;
}

/// Ports `to_uppercase` (vulkan-shaders-gen.cpp:212 @1579b0254): the C
/// locale's `toupper`, ASCII.
fn toUppercase(input: []const u8) []const u8 {
    const r = gpa.alloc(u8, input.len) catch oom();
    return std.ascii.upperString(r, input);
}

/// Ports `string_starts_with`, `string_ends_with` (vulkan-shaders-gen.cpp:220,
/// 227 @1579b0254).
fn stringStartsWith(str: []const u8, prefix: []const u8) bool {
    return std.mem.startsWith(u8, str, prefix);
}
fn stringEndsWith(str: []const u8, suffix: []const u8) bool {
    return std.mem.endsWith(u8, str, suffix);
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

/// `str.find(sub) != std::string::npos`.
fn contains(str: []const u8, sub: []const u8) bool {
    return std.mem.find(u8, str, sub) != null;
}

/// Ports `is_quantized_type`, `is_legacy_quant`, `is_k_quant`,
/// `is_iq_quant`, `is_lut_quant`, `lut_load_vec_a` (vulkan-shaders-gen.cpp:234,
/// 238, 242, 246, 250, 254 @1579b0254).
fn isQuantizedType(t: []const u8) bool {
    return !eql(t, "f32") and !eql(t, "f16") and !eql(t, "bf16");
}
fn isLegacyQuant(t: []const u8) bool {
    return eql(t, "q2_0") or eql(t, "q4_0") or eql(t, "q4_1") or eql(t, "q5_0") or eql(t, "q5_1") or eql(t, "q8_0");
}
fn isKQuant(t: []const u8) bool {
    return stringEndsWith(t, "_k");
}
fn isIqQuant(t: []const u8) bool {
    return stringStartsWith(t, "iq");
}
fn isLutQuant(t: []const u8) bool {
    return isIqQuant(t) or eql(t, "mxfp4") or eql(t, "nvfp4");
}
fn lutLoadVecA(t: []const u8) []const u8 {
    if (eql(t, "iq1_s") or eql(t, "iq1_m") or eql(t, "iq2_xxs") or eql(t, "iq2_xs") or eql(t, "iq2_s") or eql(t, "iq4_xs")) {
        return "8";
    }
    return "4";
}

/// Ports `path_separator`, `join_paths`, `basename` (vulkan-shaders-gen.cpp:261,
/// 263, 267 @1579b0254).
const path_separator = "/";
fn joinPaths(path1: []const u8, path2: []const u8) []const u8 {
    return cat(&.{ path1, path_separator, path2 });
}
fn basename(path: []const u8) []const u8 {
    // `find_last_of` gives npos without a separator, and npos + 1 is 0.
    var start: usize = 0;
    for (path, 0..) |c, k| if (c == '/' or c == '\\') {
        start = k + 1;
    };
    return path[start..];
}

/// Ports `read_binary_file` (vulkan-shaders-gen.cpp:277 @1579b0254).
///
/// Return: the file's bytes; empty, with a message unless `may_not_exist`,
/// when it cannot be read.
fn readBinaryFile(path: []const u8, may_not_exist: bool) []const u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |err| {
        if (!may_not_exist) {
            std.debug.print("Error opening file: {s} ({s})\n", .{ path, @errorName(err) });
        }
        return "";
    };
}

/// Ports `write_binary_file` (vulkan-shaders-gen.cpp:301 @1579b0254).
fn writeBinaryFile(path: []const u8, content: []const u8) void {
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = content }) catch |err| {
        std.debug.print("Error opening file for writing: {s} ({s})\n", .{ path, @errorName(err) });
    };
}

/// Ports `write_file_if_changed` (vulkan-shaders-gen.cpp:316 @1579b0254).
fn writeFileIfChanged(path: []const u8, content: []const u8) void {
    const existing = readBinaryFile(path, true);
    if (!eql(existing, content)) {
        writeBinaryFile(path, content);
    }
}

// -----------------------------------------------------------------------------
// Compiles

/// Ports `compile_count`, `compile_count_mutex`, `compile_count_cond`,
/// `generate_dep_file` (vulkan-shaders-gen.cpp:325, 326, 327, 328 @1579b0254).
var compile_count: u32 = 0;
var compile_count_mutex: stdlib.sync.Mutex = .{};
var compile_count_cond: stdlib.sync.Condition = .{};
var generate_dep_file: bool = true;

/// Ports `decrement_compile_count` (vulkan-shaders-gen.cpp:330 @1579b0254):
/// the compile slot's release.
fn decrementCompileCount() void {
    compile_count_mutex.lock();
    defer compile_count_mutex.unlock();
    compile_count -= 1;
    compile_count_cond.broadcast();
}

/// Ports `acquire_compile_slot` (vulkan-shaders-gen.cpp:341 @1579b0254): waits
/// until fewer than N compiles run. 16 is an arbitrary limit that avoids
/// "failed to create pipe" errors.
fn acquireCompileSlot() void {
    const n: u32 = @max(1, @min(16, stdlib.thread.hardwareConcurrency()));
    compile_count_mutex.lock();
    defer compile_count_mutex.unlock();
    while (!(compile_count < n)) compile_count_cond.wait(&compile_count_mutex);
    compile_count += 1;
}

/// Waits until every compile has released its slot: the end of
/// `process_shaders`, `for (auto &c : compiles) c.wait();`.
fn waitAllCompiles() void {
    compile_count_mutex.lock();
    defer compile_count_mutex.unlock();
    while (compile_count != 0) compile_count_cond.wait(&compile_count_mutex);
}

/// One compile's arguments, as `std::async` copies them.
const Job = struct {
    name: []const u8,
    in_path: []const u8,
    out_path: []const u8,
    defines: Map,
    coopmat: bool,
    dep_file: bool,
};

/// Ports `string_to_spv_func` (vulkan-shaders-gen.cpp:351 @1579b0254): one
/// `glslc` run, the dependency file's output path rewritten, the variant
/// recorded. Releases its compile slot on return.
fn stringToSpvFunc(job: Job) void {
    defer decrementCompileCount();

    // coopmat2 and the maintenance1 GDN coopmat1 variants need SPIR-V 1.6 (vulkan1.3)
    const needs_spv16 = contains(job.name, "_cm2") or contains(job.name, "gated_delta_net_f32_cm1");
    const target_env = if (needs_spv16) "--target-env=vulkan1.3" else "--target-env=vulkan1.2";

    var cmd: std.ArrayList([]const u8) = .empty;
    cmd.appendSlice(gpa, &.{ GLSLC, "-fshader-stage=compute", target_env, job.in_path, "-o", job.out_path }) catch oom();

    // disable spirv-opt for coopmat shaders for https://github.com/ggml-org/llama.cpp/issues/10734
    // disable spirv-opt for bf16 shaders for https://github.com/ggml-org/llama.cpp/issues/15344
    // disable spirv-opt for rope shaders for https://github.com/ggml-org/llama.cpp/issues/16860
    // disable spirv-opt for dot2 shaders (spirv-opt doesn't recognize SPV_VALVE_mixed_float_dot_product capability)
    if (!job.coopmat and !contains(job.name, "bf16") and !contains(job.name, "rope") and !contains(job.name, "_dot2")) {
        cmd.append(gpa, "-O") catch oom();
    }

    if (job.dep_file) {
        cmd.append(gpa, "-MD") catch oom();
        cmd.append(gpa, "-MF") catch oom();
        cmd.append(gpa, cat(&.{ target_cpp, ".d" })) catch oom();
    }

    for (job.defines.keys, job.defines.vals) |k, v| {
        cmd.append(gpa, cat(&.{ "-D", k, "=", v })) catch oom();
    }

    var stdout_str: []const u8 = "";
    var stderr_str: []const u8 = "";
    const exit_code = executeCommand(cmd.items, &stdout_str, &stderr_str) catch |err| {
        std.debug.print("Error executing command for {s}: {s}\n", .{ job.name, @errorName(err) });
        compile_failed.store(true, .seq_cst);
        return;
    };
    if (exit_code != 0 or stderr_str.len != 0) {
        var msg: std.ArrayList(u8) = .empty;
        msg.print(gpa, "cannot compile {s} (exit code {d})\n\n", .{ job.name, exit_code }) catch oom();
        for (cmd.items) |part| msg.print(gpa, "{s} ", .{part}) catch oom();
        msg.print(gpa, "\n\n{s}\n", .{stderr_str}) catch oom();
        std.debug.print("{s}", .{msg.items});
        compile_failed.store(true, .seq_cst);
        return;
    }

    if (job.dep_file) {
        // replace .spv output path with the embed .cpp path which is used as output in CMakeLists.txt
        const dep_path = cat(&.{ target_cpp, ".d" });
        const dep = readBinaryFile(dep_path, true);
        if (dep.len != 0) {
            var rewritten = dep;
            if (std.mem.find(u8, dep, job.out_path)) |pos| {
                rewritten = cat(&.{ dep[0..pos], target_cpp, dep[pos + job.out_path.len ..] });
            }
            writeBinaryFile(dep_path, rewritten);
        }
    }

    lock.lock();
    defer lock.unlock();
    shader_fnames.append(gpa, .{ .name = job.name, .path = job.out_path }) catch oom();
}

/// `string_to_spv`'s optional arguments.
const Spv = struct {
    fp16: bool = true,
    coopmat: bool = false,
    coopmat2: bool = false,
    f16acc: bool = false,
    suffix: []const u8 = "",
};

/// Ports `string_to_spv` (vulkan-shaders-gen.cpp:440 @1579b0254): names one
/// variant and, when `source` is the file being compiled, starts its compile.
fn stringToSpv(name_in: []const u8, source: []const u8, defines: Map, o: Spv) void {
    const name = cat(&.{
        name_in,
        if (o.f16acc) "_f16acc" else "",
        if (o.coopmat) "_cm1" else "",
        if (o.coopmat2) "_cm2" else if (o.fp16) "" else "_fp32",
        o.suffix,
    });
    const out_path = joinPaths(output_dir, cat(&.{ name, ".spv" }));

    if (input_filepath.len == 0) {
        // No input source to compile, only generate header for all shaders
        shader_fnames.append(gpa, .{ .name = name, .path = out_path }) catch oom();
        return;
    } else if (!eql(basename(input_filepath), source)) {
        // Only compile shader variants matching the input filename
        return;
    }

    acquireCompileSlot();
    const job: Job = .{
        .name = name,
        .in_path = input_filepath,
        .out_path = out_path,
        .defines = defines,
        .coopmat = o.coopmat,
        .dep_file = generate_dep_file,
    };
    const t = std.Thread.spawn(.{}, stringToSpvFunc, .{job}) catch |err| fatal("std::async: {s}", .{@errorName(err)});
    t.detach();
    // Don't write the same dep file from multiple processes
    generate_dep_file = false;
}

/// `string_to_spv` with its defaults.
fn spv(name: []const u8, source: []const u8, defines: Map) void {
    stringToSpv(name, source, defines, .{});
}

// -----------------------------------------------------------------------------
// The variants

/// Ports the lambda `FLOAT_TYPE` (vulkan-shaders-gen.cpp:510 @1579b0254)
/// of `matmul_shaders`.
fn floatType(vec: u32, t: []const u8, fp16: bool, coopmat: bool, coopmat2: bool) []const u8 {
    const bf16 = eql(t, "bf16");
    // scalar path promotes to float
    const promote = !coopmat and !coopmat2;
    const half = coopmat2 or fp16;
    return switch (vec) {
        1 => if (bf16) (if (promote) "float" else "bfloat16_t") else if (half) "float16_t" else "float",
        2 => if (bf16) (if (promote) "vec2" else "bf16vec2") else if (half) "f16vec2" else "vec2",
        4 => if (bf16) (if (promote) "vec4" else "bf16vec4") else if (half) "f16vec4" else "vec4",
        8 => if (bf16) (if (promote) "mat2x4" else fatal("bf16 vec8 not supported", .{})) else if (half) "f16mat2x4" else "mat2x4",
        else => fatal("invalid vector size", .{}),
    };
}

/// `{"FLOAT_TYPE", ...}` .. `{"FLOAT_TYPEV8", ...}` for `t`.
fn floatTypeDict(t: []const u8, fp16: bool, coopmat: bool, coopmat2: bool) Map {
    return Map.of(&.{
        .{ "FLOAT_TYPE", floatType(1, t, fp16, coopmat, coopmat2) },
        .{ "FLOAT_TYPEV2", floatType(2, t, fp16, coopmat, coopmat2) },
        .{ "FLOAT_TYPEV4", floatType(4, t, fp16, coopmat, coopmat2) },
        .{ "FLOAT_TYPEV8", floatType(8, t, fp16, coopmat, coopmat2) },
    });
}

/// Ports `matmul_shaders` (vulkan-shaders-gen.cpp:465 @1579b0254).
fn matmulShaders(fp16: bool, matmul_id_type: MatMulIdType, coopmat: bool, coopmat2: bool, f16acc: bool, dot2: bool) void {
    const load_vec: []const u8 = if (coopmat2) "1" else if (fp16) "8" else "4";
    const aligned_b_type_f32: []const u8 = if (coopmat2) "float" else if (fp16) "mat2x4" else "vec4";
    const aligned_b_type_f16: []const u8 = if (coopmat2) "float16_t" else if (fp16) "f16mat2x4" else "f16vec4";
    const dot2_sfx: []const u8 = if (dot2) "_dot2" else "";

    var base_dict: Map = .{};
    var shader_name: []const u8 = "matmul";

    if (matmul_id_type == .DEFAULT) {
        base_dict = base_dict.set("MUL_MAT_ID", "1");
        shader_name = "matmul_id";
    } else if (matmul_id_type == .SUBGROUP) {
        base_dict = base_dict.set("MUL_MAT_ID", "1");
        base_dict = base_dict.set("MUL_MAT_ID_USE_SUBGROUPS", "1");
        shader_name = "matmul_id_subgroup";
    }

    if (fp16) {
        base_dict = base_dict.set("FLOAT16", "1");
    }

    base_dict = base_dict.set("ACC_TYPE", if (f16acc) "float16_t" else "float");
    base_dict = base_dict.set("ACC_TYPEV2", if (f16acc) "f16vec2" else "vec2");
    base_dict = base_dict.set("ACC_TYPE_VEC4", if (f16acc) "f16vec4" else "vec4");
    if (f16acc) {
        base_dict = base_dict.set("ACC_TYPE_MAX", "float16_t(65504.0)");
        base_dict = base_dict.set("ACC_F16", "1");
    }

    if (coopmat) {
        base_dict = base_dict.set("COOPMAT", "1");
    }
    if (coopmat2_decode_vector_glslc) {
        if (coopmat2) {
            base_dict = base_dict.set("GGML_VULKAN_COOPMAT2_DECODE_VECTOR", "1");
        }
    }

    if (dot2) {
        base_dict = base_dict.set("DOT2_F16", "1");
    }

    const source_name: []const u8 = if (coopmat2) "mul_mm_cm2.comp" else "mul_mm.comp";
    const o: Spv = .{ .fp16 = fp16, .coopmat = coopmat, .coopmat2 = coopmat2, .f16acc = f16acc };

    const float_type_dict_f16 = floatTypeDict("f16", fp16, coopmat, coopmat2);

    // Shaders with f16 B_TYPE
    stringToSpv(cat(&.{ shader_name, "_f32_f16", dot2_sfx }), source_name, mm(mergeMaps(base_dict, float_type_dict_f16), &.{ .{ "DATA_A_F32", "1" }, .{ "LOAD_VEC_A", load_vec }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f16 }, .{ "B_TYPE_SCALAR", "float16_t" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" } }), o);

    stringToSpv(cat(&.{ shader_name, "_f16", dot2_sfx }), source_name, mm(mergeMaps(base_dict, float_type_dict_f16), &.{ .{ "DATA_A_F16", "1" }, .{ "LOAD_VEC_A", load_vec }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f16 }, .{ "B_TYPE_SCALAR", "float16_t" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" } }), o);

    // bf16
    {
        // For aligned matmul loads
        const load_vec_a: []const u8 = if (coopmat2) "1" else "4";

        // scalar path promotes to float
        const to_float_type: []const u8 = if (coopmat or coopmat2) "uintBitsToBFloat16EXT" else "bf16_to_fp32";

        const float_type_dict_bf16 = Map.of(&.{
            .{ "FLOAT_TYPE", floatType(1, "bf16", fp16, coopmat, coopmat2) },
            .{ "FLOAT_TYPEV2", floatType(2, "bf16", fp16, coopmat, coopmat2) },
            .{ "FLOAT_TYPEV4", floatType(4, "bf16", fp16, coopmat, coopmat2) },
        });

        // If bfloat16 is not supported, then only compile the scalar (promote to fp32) shader
        if (bfloat16_glslc or !(coopmat or coopmat2)) {
            if (!dot2) {
                stringToSpv(cat(&.{ shader_name, "_bf16" }), source_name, mm(mergeMaps(base_dict, float_type_dict_bf16), &.{ .{ "TO_FLOAT_TYPE", to_float_type }, .{ "DATA_A_BF16", "1" }, .{ "LOAD_VEC_A", load_vec_a }, .{ "LOAD_VEC_B", "4" }, .{ "B_TYPE", if (coopmat2) "bfloat16_t" else "u16vec4" }, .{ "B_TYPE_SCALAR", if (coopmat2) "bfloat16_t" else "uint16_t" }, .{ "B_TYPEV4", "bf16vec4" }, .{ "D_TYPE", "float" }, .{ "B_IS_FLOAT", "1" }, .{ "DATA_B_BF16", "1" } }), o);
            }
        }
    }

    for (type_names) |tname| {
        if (eql(tname, "bf16")) {
            continue;
        }

        // Float types keep per-type compilation (different accumulation loop structure)
        if (eql(tname, "f32") or eql(tname, "f16")) {
            const data_a_key = cat(&.{ "DATA_A_", toUppercase(tname) });

            const ftd = floatTypeDict(tname, fp16, coopmat, coopmat2);

            if (!coopmat2) {
                stringToSpv(cat(&.{ shader_name, "_", tname, "_f32", dot2_sfx }), source_name, mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "LOAD_VEC_A", load_vec }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f32 }, .{ "B_TYPE_SCALAR", "float" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }), o);
            }
            continue;
        }

        const data_a_key = cat(&.{ "DATA_A_", toUppercase(tname) });
        const ftd = floatTypeDict(tname, fp16, coopmat, coopmat2);

        if (eql(tname, "f8_e4m3")) {
            const load_vec_a: []const u8 = if (coopmat2) "1" else "4";
            if (!coopmat2) {
                stringToSpv(cat(&.{ shader_name, "_f8_e4m3_f32", dot2_sfx }), source_name, mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "LOAD_VEC_A", load_vec_a }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f32 }, .{ "B_TYPE_SCALAR", "float" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }), o);
            }
            stringToSpv(cat(&.{ shader_name, "_f8_e4m3_f16", dot2_sfx }), source_name, mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "LOAD_VEC_A", load_vec_a }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f16 }, .{ "B_TYPE_SCALAR", "float16_t" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" } }), o);
            continue;
        }

        if (integer_dot_glslc) {
            if (!f16acc and !coopmat and !coopmat2 and !dot2 and (isLegacyQuant(tname) or isKQuant(tname) or eql(tname, "mxfp4") or eql(tname, "iq3_s") or eql(tname, "iq4_xs"))) {
                stringToSpv(cat(&.{ shader_name, "_", tname, "_q8_1" }), "mul_mmq.comp", mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "D_TYPE", "float" } }), o);
            }
        }

        if (!f16acc and coopmat and (eql(tname, "q4_0") or eql(tname, "q4_1") or eql(tname, "q5_0") or eql(tname, "q5_1") or eql(tname, "q8_0") or eql(tname, "iq4_nl") or eql(tname, "iq4_xs") or eql(tname, "mxfp4") or
            eql(tname, "q3_k") or eql(tname, "q4_k") or eql(tname, "q5_k") or eql(tname, "q6_k") or eql(tname, "nvfp4")))
        {
            stringToSpv(cat(&.{ shader_name, "_", tname, "_q8_1" }), "mul_mmq_cm1.comp", mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "D_TYPE", "float" }, .{ "D_TYPE_VEC4", "vec4" } }), o);
        }

        if (isLutQuant(tname)) {
            const lva = lutLoadVecA(tname);

            stringToSpv(cat(&.{ shader_name, "_", tname, "_f16", dot2_sfx }), source_name, mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "LOAD_VEC_A", lva }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f16 }, .{ "B_TYPE_SCALAR", "float16_t" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" } }), o);

            if (!coopmat2) {
                stringToSpv(cat(&.{ shader_name, "_", tname, "_f32", dot2_sfx }), source_name, mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "LOAD_VEC_A", lva }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f32 }, .{ "B_TYPE_SCALAR", "float" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }), o);
            }

            if (float_e2m1_glslc and float_e4m3_glslc) {
                if ((eql(tname, "mxfp4") or eql(tname, "nvfp4")) and (coopmat or coopmat2)) {
                    stringToSpv(cat(&.{ shader_name, "_", tname, "_f16_ocp", dot2_sfx }), source_name, mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "LOAD_VEC_A", lva }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f16 }, .{ "B_TYPE_SCALAR", "float16_t" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" } }), o);
                    if (!coopmat2) {
                        stringToSpv(cat(&.{ shader_name, "_", tname, "_f32_ocp", dot2_sfx }), source_name, mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "LOAD_VEC_A", lva }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f32 }, .{ "B_TYPE_SCALAR", "float" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }), o);
                    }
                }
            }
            continue;
        }

        // dedicated shader needed due to regression on Ampere
        if (coopmat2 and (eql(tname, "q4_k") or eql(tname, "q5_k"))) {
            stringToSpv(cat(&.{ shader_name, "_", tname, "_f16", dot2_sfx }), source_name, mm(mergeMaps(base_dict, ftd), &.{ .{ data_a_key, "1" }, .{ "LOAD_VEC_A", load_vec }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f16 }, .{ "B_TYPE_SCALAR", "float16_t" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" } }), o);
        }
    }

    // Quant shader: one SPIR-V for all quant types, selected via MmTypeA spec constant
    {
        const quant_float_type_dict = floatTypeDict("q4_0", fp16, coopmat, coopmat2);

        stringToSpv(cat(&.{ shader_name, "_quant_f16", dot2_sfx }), source_name, mm(mergeMaps(base_dict, quant_float_type_dict), &.{ .{ "MULMAT_QUANT", "1" }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f16 }, .{ "B_TYPE_SCALAR", "float16_t" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" } }), o);

        if (!coopmat2) {
            stringToSpv(cat(&.{ shader_name, "_quant_f32", dot2_sfx }), source_name, mm(mergeMaps(base_dict, quant_float_type_dict), &.{ .{ "MULMAT_QUANT", "1" }, .{ "LOAD_VEC_B", load_vec }, .{ "B_TYPE", aligned_b_type_f32 }, .{ "B_TYPE_SCALAR", "float" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }), o);
        }
    }
}

/// `"_f16"` / `"_f32"`.
fn f16sfx(is_f16: bool) []const u8 {
    return if (is_f16) "_f16" else "_f32";
}

/// Ports `process_shaders` (vulkan-shaders-gen.cpp:695 @1579b0254): every
/// variant, in the C++'s order.
fn processShaders() void {
    // matmul
    for ([_]MatMulIdType{ .NONE, .DEFAULT, .SUBGROUP }) |matmul_id_type| {
        // No coopmats
        // fp32
        matmulShaders(false, matmul_id_type, false, false, false, false);

        // fp16, fp32acc and fp16acc
        matmulShaders(true, matmul_id_type, false, false, false, false);
        matmulShaders(true, matmul_id_type, false, false, true, false);

        // dot2 variants (scalar fp16 only)
        matmulShaders(true, matmul_id_type, false, false, false, true);
        matmulShaders(true, matmul_id_type, false, false, true, true);

        if (matmul_id_type != .DEFAULT) {
            if (coopmat_glslc) {
                // Coopmat, fp32acc and fp16acc
                matmulShaders(true, matmul_id_type, true, false, false, false);
                matmulShaders(true, matmul_id_type, true, false, true, false);
            }

            if (coopmat2_glslc) {
                // Coopmat2, fp32acc and fp16acc
                matmulShaders(true, matmul_id_type, false, true, false, false);
                matmulShaders(true, matmul_id_type, false, true, true, false);
            }
        }
    }

    for ([_]bool{ false, true }) |fp16| {
        const base_dict = if (fp16)
            Map.of(&.{ .{ "FLOAT_TYPE", "float16_t" }, .{ "FLOAT_TYPEV2", "f16vec2" }, .{ "FLOAT_TYPEV4", "f16vec4" }, .{ "FLOAT16", "1" }, .{ "FLOAT_TYPE_MAX", "float16_t(65504.0)" } })
        else
            Map.of(&.{ .{ "FLOAT_TYPE", "float" }, .{ "FLOAT_TYPEV2", "vec2" }, .{ "FLOAT_TYPEV4", "vec4" } });

        // flash attention
        for ([_]bool{ false, true }) |f16acc| {
            var fa_base_dict = base_dict;
            fa_base_dict = fa_base_dict.set("ACC_TYPE", if (fp16 and f16acc) "float16_t" else "float");
            fa_base_dict = fa_base_dict.set("ACC_TYPEV2", if (fp16 and f16acc) "f16vec2" else "vec2");
            fa_base_dict = fa_base_dict.set("ACC_TYPEV4", if (fp16 and f16acc) "f16vec4" else "vec4");
            // Compile IQ4_NL support into all FA variants so its shared LUT is available when K or V uses it.
            fa_base_dict = fa_base_dict.set("DATA_A_IQ4_NL", "1");
            if (fp16 and f16acc) {
                fa_base_dict = fa_base_dict.set("ACC_TYPE_MAX", "float16_t(65504.0)");
            }

            if (fp16) {
                if (coopmat2_glslc) {
                    stringToSpv("flash_attn_f32_f16", "flash_attn_cm2.comp", mm(fa_base_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" } }), .{ .fp16 = fp16, .coopmat2 = true, .f16acc = f16acc });
                    stringToSpv("flash_attn_f32_f16", "flash_attn_cm2.comp", mm(fa_base_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "FA_BIAS_STAGE", "1" } }), .{ .fp16 = fp16, .coopmat2 = true, .f16acc = f16acc, .suffix = "_bias" });
                    stringToSpv("flash_attn_f32_f16", "flash_attn_cm2.comp", mm(fa_base_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "FA_KV_ROWS_SHMEM", "1" } }), .{ .fp16 = fp16, .coopmat2 = true, .f16acc = f16acc, .suffix = "_rows" });
                }

                if (coopmat_glslc) {
                    stringToSpv("flash_attn_f32_f16", "flash_attn_cm1.comp", mm(fa_base_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "COOPMAT", "1" } }), .{ .fp16 = fp16, .coopmat = true, .f16acc = f16acc });

                    const fa_flip_dict = fa_base_dict.erase("DATA_A_IQ4_NL");
                    stringToSpv("flash_attn_f32_f16_flip", "flash_attn_cm1_flip.comp", mm(fa_flip_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "COOPMAT", "1" } }), .{ .fp16 = fp16, .coopmat = true, .f16acc = f16acc });
                }
            }

            stringToSpv("flash_attn_f32_f16", "flash_attn.comp", mm(fa_base_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" } }), .{ .fp16 = fp16, .f16acc = f16acc });

            if (fp16) {
                stringToSpv("flash_attn_f32_f16_dot2", "flash_attn.comp", mm(fa_base_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "DOT2_F16", "1" } }), .{ .fp16 = fp16, .f16acc = f16acc });
            }

            if (integer_dot_glslc) {
                stringToSpv("flash_attn_f32_f16", "flash_attn.comp", mm(fa_base_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "MMQ", "1" }, .{ "FA_MMQ_MIXED", "1" } }), .{ .fp16 = fp16, .f16acc = f16acc, .suffix = "_int8" });
            }
        }
    }

    const fa_bf16_dict = Map.of(&.{
        .{ "FLOAT_TYPE", "bfloat16_t" },
        .{ "FLOAT_TYPEV2", "bf16vec2" },
        .{ "FLOAT_TYPEV4", "bf16vec4" },
        .{ "ACC_TYPE", "float" },
        .{ "ACC_TYPEV2", "vec2" },
        .{ "ACC_TYPEV4", "vec4" },
        .{ "BFLOAT16", "1" },
    });

    if (bfloat16_glslc and coopmat_glslc) {
        stringToSpv("flash_attn_f32_f16_bf16", "flash_attn_cm1.comp", mm(fa_bf16_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "COOPMAT", "1" } }), .{ .fp16 = true, .coopmat = true });
        stringToSpv("flash_attn_f32_f16_bf16_flip", "flash_attn_cm1_flip.comp", mm(fa_bf16_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "COOPMAT", "1" } }), .{ .fp16 = true, .coopmat = true });
    }

    if (bfloat16_glslc and coopmat2_glslc) {
        stringToSpv("flash_attn_f32_f16_bf16", "flash_attn_cm2.comp", mm(fa_bf16_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" } }), .{ .fp16 = true, .coopmat2 = true });
        stringToSpv("flash_attn_f32_f16_bf16", "flash_attn_cm2.comp", mm(fa_bf16_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "FA_BIAS_STAGE", "1" } }), .{ .fp16 = true, .coopmat2 = true, .suffix = "_bias" });
        stringToSpv("flash_attn_f32_f16_bf16", "flash_attn_cm2.comp", mm(fa_bf16_dict, &.{ .{ "Q_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_TYPEV4", "vec4" }, .{ "FA_KV_ROWS_SHMEM", "1" } }), .{ .fp16 = true, .coopmat2 = true, .suffix = "_rows" });
    }

    const base_dict = Map.of(&.{ .{ "FLOAT_TYPE", "float" }, .{ "FLOAT_TYPEV2", "vec2" } });

    for (type_names) |tname| {
        // mul mat vec
        const data_a_key = cat(&.{ "DATA_A_", toUppercase(tname) });
        var shader: []const u8 = if (stringEndsWith(tname, "_k") or stringStartsWith(tname, "iq1_") or stringStartsWith(tname, "iq2_") or stringStartsWith(tname, "iq3_") or eql(tname, "iq4_xs") or eql(tname, "tq2_0") or eql(tname, "tq1_0")) cat(&.{ "mul_mat_vec_", tname, ".comp" }) else "mul_mat_vec.comp";

        spv(cat(&.{ "mul_mat_vec_", tname, "_f32_f32" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }));
        spv(cat(&.{ "mul_mat_vec_", tname, "_f16_f32" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "B_TYPE", "float16_t" }, .{ "B_TYPEV2", "f16vec2" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" } }));

        spv(cat(&.{ "mul_mat_vec_", tname, "_f32_f32_subgroup" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));
        spv(cat(&.{ "mul_mat_vec_", tname, "_f16_f32_subgroup" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "B_TYPE", "float16_t" }, .{ "B_TYPEV2", "f16vec2" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));

        spv(cat(&.{ "mul_mat_vec_", tname, "_f32_f32_subgroup_no_shmem" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD_NO_SHMEM", "1" } }));
        spv(cat(&.{ "mul_mat_vec_", tname, "_f16_f32_subgroup_no_shmem" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "B_TYPE", "float16_t" }, .{ "B_TYPEV2", "f16vec2" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD_NO_SHMEM", "1" } }));

        if (float_e2m1_glslc and float_e4m3_glslc) {
            if (eql(tname, "mxfp4") or eql(tname, "nvfp4")) {
                spv(cat(&.{ "mul_mat_vec_", tname, "_f32_f32_ocp" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }));
                spv(cat(&.{ "mul_mat_vec_", tname, "_f16_f32_ocp" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "B_TYPE", "float16_t" }, .{ "B_TYPEV2", "f16vec2" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" } }));
                spv(cat(&.{ "mul_mat_vec_", tname, "_f32_f32_ocp_subgroup" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));
                spv(cat(&.{ "mul_mat_vec_", tname, "_f16_f32_ocp_subgroup" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "B_TYPE", "float16_t" }, .{ "B_TYPEV2", "f16vec2" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));
                spv(cat(&.{ "mul_mat_vec_", tname, "_f32_f32_ocp_subgroup_no_shmem" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD_NO_SHMEM", "1" } }));
                spv(cat(&.{ "mul_mat_vec_", tname, "_f16_f32_ocp_subgroup_no_shmem" }), shader, mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "B_TYPE", "float16_t" }, .{ "B_TYPEV2", "f16vec2" }, .{ "B_TYPEV4", "f16vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD_NO_SHMEM", "1" } }));
                spv(cat(&.{ "mul_mat_vec_id_", tname, "_f32_f32_ocp" }), shader, mm(base_dict, &.{ .{ "MUL_MAT_ID", "1" }, .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }));
                spv(cat(&.{ "mul_mat_vec_id_", tname, "_f32_f32_ocp_subgroup" }), shader, mm(base_dict, &.{ .{ "MUL_MAT_ID", "1" }, .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));
                spv(cat(&.{ "mul_mat_vec_id_", tname, "_f32_f32_ocp_subgroup_no_shmem" }), shader, mm(base_dict, &.{ .{ "MUL_MAT_ID", "1" }, .{ data_a_key, "1" }, .{ "USE_OCP_FP4", "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD_NO_SHMEM", "1" } }));
            }
        }

        spv(cat(&.{ "mul_mat_vec_id_", tname, "_f32_f32" }), shader, mm(base_dict, &.{ .{ "MUL_MAT_ID", "1" }, .{ data_a_key, "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }));
        spv(cat(&.{ "mul_mat_vec_id_", tname, "_f32_f32_subgroup" }), shader, mm(base_dict, &.{ .{ "MUL_MAT_ID", "1" }, .{ data_a_key, "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));
        spv(cat(&.{ "mul_mat_vec_id_", tname, "_f32_f32_subgroup_no_shmem" }), shader, mm(base_dict, &.{ .{ "MUL_MAT_ID", "1" }, .{ data_a_key, "1" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV2", "vec2" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD_NO_SHMEM", "1" } }));

        // mul mat vec with integer dot product
        if (integer_dot_glslc) {
            if (isLegacyQuant(tname) or eql(tname, "mxfp4") or isKQuant(tname) or eql(tname, "iq1_s") or eql(tname, "iq1_m") or eql(tname, "iq4_xs")) {
                spv(cat(&.{ "mul_mat_vec_", tname, "_q8_1_f32" }), "mul_mat_vecq.comp", mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" }, .{ "FLOAT_TYPEV2", "vec2" }, .{ "ACC_TYPE", "float" } }));
                spv(cat(&.{ "mul_mat_vec_", tname, "_q8_1_f32_subgroup" }), "mul_mat_vecq.comp", mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" }, .{ "FLOAT_TYPEV2", "vec2" }, .{ "ACC_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));
                spv(cat(&.{ "mul_mat_vec_", tname, "_q8_1_f32_subgroup_no_shmem" }), "mul_mat_vecq.comp", mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" }, .{ "FLOAT_TYPEV2", "vec2" }, .{ "ACC_TYPE", "float" }, .{ "USE_SUBGROUP_ADD_NO_SHMEM", "1" } }));

                spv(cat(&.{ "mul_mat_vec_id_", tname, "_q8_1_f32" }), "mul_mat_vecq.comp", mm(base_dict, &.{ .{ "MUL_MAT_ID", "1" }, .{ data_a_key, "1" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" }, .{ "FLOAT_TYPEV2", "vec2" }, .{ "ACC_TYPE", "float" } }));
                spv(cat(&.{ "mul_mat_vec_id_", tname, "_q8_1_f32_subgroup" }), "mul_mat_vecq.comp", mm(base_dict, &.{ .{ "MUL_MAT_ID", "1" }, .{ data_a_key, "1" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" }, .{ "FLOAT_TYPEV2", "vec2" }, .{ "ACC_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));
                spv(cat(&.{ "mul_mat_vec_id_", tname, "_q8_1_f32_subgroup_no_shmem" }), "mul_mat_vecq.comp", mm(base_dict, &.{ .{ "MUL_MAT_ID", "1" }, .{ data_a_key, "1" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" }, .{ "FLOAT_TYPEV2", "vec2" }, .{ "ACC_TYPE", "float" }, .{ "USE_SUBGROUP_ADD_NO_SHMEM", "1" } }));
            }
        }

        // Dequant shaders
        if (!eql(tname, "f16") and !eql(tname, "bf16")) {
            spv(cat(&.{ "dequant_", tname }), cat(&.{ "dequant_", tname, ".comp" }), mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "D_TYPE", "float16_t" } }));
        }
        // Fused dequant+transpose variant for FA quant-KV (per-head-contiguous f16 scratch).
        if (eql(tname, "q8_0")) {
            spv(cat(&.{ "dequant_", tname, "_transpose" }), cat(&.{ "dequant_", tname, ".comp" }), mm(base_dict, &.{ .{ data_a_key, "1" }, .{ "D_TYPE", "float16_t" }, .{ "DEQUANT_TRANSPOSE", "1" } }));
        }

        shader = if (eql(tname, "f32") or eql(tname, "f16") or eql(tname, "bf16") or eql(tname, "f8_e4m3")) "get_rows.comp" else "get_rows_quant.comp";

        if (eql(tname, "f16")) {
            spv(cat(&.{ "get_rows_", tname }), shader, mm(base_dict, &.{ .{ "TEMP_TYPE", "FLOAT_TYPE" }, .{ data_a_key, "1" }, .{ "B_TYPE", "int" }, .{ "D_TYPE", "float16_t" }, .{ "OPTIMIZATION_ERROR_WORKAROUND", "1" } }));
        } else {
            spv(cat(&.{ "get_rows_", tname }), shader, mm(base_dict, &.{ .{ "TEMP_TYPE", "FLOAT_TYPE" }, .{ data_a_key, "1" }, .{ "B_TYPE", "int" }, .{ "D_TYPE", "float16_t" } }));
        }
        spv(cat(&.{ "get_rows_", tname, "_f32" }), shader, mm(base_dict, &.{ .{ "TEMP_TYPE", "FLOAT_TYPE" }, .{ data_a_key, "1" }, .{ "B_TYPE", "int" }, .{ "D_TYPE", "float" } }));
    }

    spv("get_rows_i32", "get_rows.comp", Map.of(&.{ .{ "TEMP_TYPE", "uint" }, .{ "A_TYPE", "uint" }, .{ "B_TYPE", "int" }, .{ "D_TYPE", "uint" } }));

    spv("mul_mat_vec_p021_f16_f32_subgroup_add", "mul_mat_vec_p021.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "A_TYPEV4", "f16vec4" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));
    spv("mul_mat_vec_p021_f16_f32", "mul_mat_vec_p021.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "A_TYPEV4", "f16vec4" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }));
    spv("mul_mat_vec_nc_f16_f32", "mul_mat_vec_nc.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "A_TYPEV4", "f16vec4" }, .{ "B_TYPE", "float" }, .{ "B_TYPEV4", "vec4" }, .{ "D_TYPE", "float" } }));

    // Norms
    spv("norm_f32", "norm.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("group_norm_f32", "group_norm.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    for ([_]bool{ false, true }) |use_subgroups| {
        const suffix: []const u8 = if (use_subgroups) "_subgroup" else "";
        const rms_dict = mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "C_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", if (use_subgroups) "1" else "0" } });
        const rms_bf16_dict = mm(base_dict, &.{ .{ "A_TYPE", "uint16_t" }, .{ "B_TYPE", "float" }, .{ "C_TYPE", "float" }, .{ "D_TYPE", "uint16_t" }, .{ "DATA_A_BF16", "1" }, .{ "DATA_D_BF16", "1" }, .{ "USE_SUBGROUP_ADD", if (use_subgroups) "1" else "0" } });
        spv(cat(&.{ "rms_norm_f32", suffix }), "rms_norm.comp", rms_dict);
        spv(cat(&.{ "rms_norm_bf16", suffix }), "rms_norm.comp", rms_bf16_dict);
        spv(cat(&.{ "rms_norm_mul_add_f32", suffix }), "rms_norm.comp", mm(rms_dict, &.{.{ "RMS_NORM_ADD_FUSION", "1" }}));
        spv(cat(&.{ "rms_norm_mul_add_bf16_f32", suffix }), "rms_norm.comp", mm(rms_bf16_dict, &.{.{ "RMS_NORM_ADD_FUSION", "1" }}));
        spv(cat(&.{ "rms_norm_mul_add_bf16_bf16", suffix }), "rms_norm.comp", mergeMaps(Map.of(&.{ .{ "C_TYPE", "uint16_t" }, .{ "DATA_C_BF16", "1" }, .{ "RMS_NORM_ADD_FUSION", "1" } }), rms_bf16_dict));
        spv(cat(&.{ "rms_norm_set_rows_f32_f32", suffix }), "rms_norm.comp", mm(rms_dict, &.{.{ "RMS_NORM_SET_ROWS_FUSION", "1" }}));
        spv(cat(&.{ "rms_norm_set_rows_f32_f16", suffix }), "rms_norm.comp", mergeMaps(Map.of(&.{ .{ "D_TYPE", "float16_t" }, .{ "RMS_NORM_SET_ROWS_FUSION", "1" } }), rms_dict)); // keep rms_dict last so 'mergeMaps' overwrites the value for key 'D_TYPE'
        spv(cat(&.{ "rms_norm_mul_rope_f32_f32", suffix }), "rms_norm.comp", mm(rms_dict, &.{ .{ "ROPE_D_TYPE", "float" }, .{ "RMS_NORM_ROPE_FUSION", "1" } }));
        spv(cat(&.{ "rms_norm_mul_rope_f32_f16", suffix }), "rms_norm.comp", mm(rms_dict, &.{ .{ "ROPE_D_TYPE", "float16_t" }, .{ "RMS_NORM_ROPE_FUSION", "1" } }));
    }
    spv("rms_norm_mul_add_partials_f32", "rms_norm_partials.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "RMS_NORM_ADD_FUSION", "1" } }));
    spv("rms_norm_partials_f32", "rms_norm_partials.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("rms_norm_back_f32", "rms_norm_back.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("l2_norm_f32", "l2_norm.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    spv("cpy_32", "copy.comp", Map.of(&.{ .{ "A_TYPE", "uint" }, .{ "D_TYPE", "uint" } }));
    spv("cpy_f32_f16", "copy.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float16_t" } }));
    spv("cpy_16", "copy.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" } }));
    spv("cpy_f16_f32", "copy.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "D_TYPE", "float" }, .{ "OPTIMIZATION_ERROR_WORKAROUND", "1" } }));
    spv("cpy_f32_bf16", "copy.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "uint16_t" }, .{ "DATA_D_BF16", "1" } }));
    spv("cpy_bf16_f32", "copy.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "float" }, .{ "DATA_A_BF16", "1" } }));
    spv("cpy_bf16_f16", "copy.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "float16_t" }, .{ "DATA_A_BF16", "1" } }));
    spv("cpy_8", "copy.comp", Map.of(&.{ .{ "A_TYPE", "uint8_t" }, .{ "D_TYPE", "uint8_t" } }));
    spv("cpy_f8_e4m3_f16", "copy.comp", Map.of(&.{ .{ "A_TYPE", "uint8_t" }, .{ "D_TYPE", "float16_t" }, .{ "DATA_A_F8_E4M3", "1" } }));
    spv("contig_cpy_32", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "uint" }, .{ "D_TYPE", "uint" } }));
    spv("contig_cpy_f32_i32", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "int" } }));
    spv("contig_cpy_i32_f32", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "int" }, .{ "D_TYPE", "float" } }));
    spv("contig_cpy_f32_f16", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float16_t" } }));
    spv("contig_cpy_16", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" } }));
    spv("contig_cpy_f16_f32", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "D_TYPE", "float" }, .{ "OPTIMIZATION_ERROR_WORKAROUND", "1" } }));
    spv("contig_cpy_f32_bf16", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "uint16_t" }, .{ "DATA_D_BF16", "1" } }));
    spv("contig_cpy_bf16_f32", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "float" }, .{ "DATA_A_BF16", "1" } }));
    spv("contig_cpy_bf16_f16", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "float16_t" }, .{ "DATA_A_BF16", "1" } }));
    spv("contig_cpy_8", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "uint8_t" }, .{ "D_TYPE", "uint8_t" } }));
    spv("contig_cpy_f8_e4m3_f16", "contig_copy.comp", Map.of(&.{ .{ "A_TYPE", "uint8_t" }, .{ "D_TYPE", "float16_t" }, .{ "DATA_A_F8_E4M3", "1" } }));
    spv("cpy_f32_i32", "copy.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "int" } }));
    spv("cpy_i32_f32", "copy.comp", Map.of(&.{ .{ "A_TYPE", "int" }, .{ "D_TYPE", "float" } }));

    spv("cpy_transpose_16", "copy_transpose.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" }, .{ "SH_TYPE", "uint" } }));
    spv("cpy_transpose_32", "copy_transpose.comp", Map.of(&.{ .{ "A_TYPE", "uint" }, .{ "D_TYPE", "uint" }, .{ "SH_TYPE", "uint" } }));
    spv("cpy_transpose_f32_f16", "copy_transpose.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float16_t" }, .{ "SH_TYPE", "float" } }));
    spv("cpy_transpose_02_16", "copy_transpose_02.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" } }));
    spv("cpy_transpose_02_32", "copy_transpose_02.comp", Map.of(&.{ .{ "A_TYPE", "uint" }, .{ "D_TYPE", "uint" } }));

    for ([_][]const u8{ "q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl" }) |t| {
        spv(cat(&.{ "cpy_f32_", t }), "copy_to_quant.comp", Map.of(&.{ .{ cat(&.{ "DATA_A_", toUppercase(t) }), "1" }, .{ "S_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));
        spv(cat(&.{ "cpy_", t, "_f32" }), "copy_from_quant.comp", Map.of(&.{ .{ cat(&.{ "DATA_A_", toUppercase(t) }), "1" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));
    }

    for ([_][2][]const u8{ .{ "f32", "float" }, .{ "f16", "float16_t" } }) |src| {
        for ([_][]const u8{ "f32", "f16", "bf16", "q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl" }) |dst| {
            spv(cat(&.{ "set_rows_", src[0], "_", dst, "_i32" }), "copy_to_quant.comp", Map.of(&.{ .{ "SET_ROWS", "1" }, .{ cat(&.{ "DATA_A_", toUppercase(dst) }), "1" }, .{ "B_TYPE", "uint" }, .{ "B_SIZE", "32" }, .{ "S_TYPE", src[1] }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));
            spv(cat(&.{ "set_rows_", src[0], "_", dst, "_i64" }), "copy_to_quant.comp", Map.of(&.{ .{ "SET_ROWS", "1" }, .{ cat(&.{ "DATA_A_", toUppercase(dst) }), "1" }, .{ "B_TYPE", "uvec2" }, .{ "B_SIZE", "64" }, .{ "S_TYPE", src[1] }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));
        }
    }

    const get_type_str = struct {
        fn f(is_f16: bool) []const u8 {
            return if (is_f16) "float16_t" else "float";
        }
    }.f;
    for ([_][]const u8{ "add", "sub", "mul", "div", "add_rms" }) |op| {
        for ([_]bool{ false, true }) |src0_f16| {
            for ([_]bool{ false, true }) |src1_f16| {
                for ([_]bool{ false, true }) |dst_f16| {
                    const source: []const u8 = if (eql(op, "add_rms")) "add" else op;
                    const name = cat(&.{ op, f16sfx(src0_f16), f16sfx(src1_f16), f16sfx(dst_f16) });
                    const add_rms: []const u8 = if (eql(op, "add_rms")) "1" else "0";
                    spv(name, cat(&.{ source, ".comp" }), Map.of(&.{ .{ "A_TYPE", get_type_str(src0_f16) }, .{ "B_TYPE", get_type_str(src1_f16) }, .{ "D_TYPE", get_type_str(dst_f16) }, .{ "FLOAT_TYPE", "float" }, .{ "ADD_RMS", add_rms } }));
                }
            }
        }
    }
    for ([_][]const u8{ "add", "sub", "mul", "div" }) |op| {
        spv(cat(&.{ op, "_bf16_f32_bf16" }), cat(&.{ op, ".comp" }), Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "uint16_t" }, .{ "DATA_A_BF16", "1" }, .{ "DATA_D_BF16", "1" }, .{ "FLOAT_TYPE", "float" }, .{ "ADD_RMS", "0" } }));
        spv(cat(&.{ op, "_bf16_bf16_bf16" }), cat(&.{ op, ".comp" }), Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "B_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" }, .{ "DATA_A_BF16", "1" }, .{ "DATA_B_BF16", "1" }, .{ "DATA_D_BF16", "1" }, .{ "FLOAT_TYPE", "float" }, .{ "ADD_RMS", "0" } }));
    }

    spv("sub_f32", "sub.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));

    spv("acc_f32", "acc.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));

    spv("split_k_reduce", "mul_mat_split_k_reduce.comp", .{});
    spv("stream_k_fixup", "mul_mat_stream_k_fixup.comp", .{});
    spv("fa_split_k_reduce", "flash_attn_split_k_reduce.comp", .{});

    spv("fa_mask_opt", "flash_attn_mask_opt.comp", .{});

    if (coopmat_glslc) {
        stringToSpv("fa_decode_ph1", "flash_attn_decode_phase_1.comp", .{}, .{ .fp16 = true, .coopmat = true });
        stringToSpv("fa_decode_ph2", "flash_attn_decode_phase_2.comp", .{}, .{ .fp16 = true, .coopmat = true });
        stringToSpv("fa_decode_ph1", "flash_attn_decode_phase_1.comp", Map.of(&.{.{ "KV_ROWS", "1" }}), .{ .fp16 = true, .coopmat = true, .suffix = "_rows" });
        stringToSpv("fa_decode_ph2", "flash_attn_decode_phase_2.comp", Map.of(&.{.{ "KV_ROWS", "1" }}), .{ .fp16 = true, .coopmat = true, .suffix = "_rows" });
        stringToSpv("fa_prefill", "flash_attn_prefill.comp", .{}, .{ .fp16 = true, .coopmat = true });
    }

    spv("fa_sparse_compact", "flash_attn_sparse_compact.comp", .{});
    spv("fa_sparse_compact_subgroup", "flash_attn_sparse_compact.comp", Map.of(&.{.{ "USE_SUBGROUPS", "1" }}));
    spv("fa_kv_rows_copy", "flash_attn_kv_rows_copy.comp", .{});

    spv("quantize_q8_1", "quantize_q8_1.comp", .{});
    spv("quantize_q8_1_subgroup", "quantize_q8_1.comp", Map.of(&.{.{ "USE_SUBGROUPS", "1" }}));

    spv("quantize_q8_1_x4", "quantize_q8_1.comp", Map.of(&.{.{ "QBLOCK_X4", "1" }}));
    spv("quantize_q8_1_x4_subgroup", "quantize_q8_1.comp", Map.of(&.{ .{ "QBLOCK_X4", "1" }, .{ "USE_SUBGROUPS", "1" } }));

    spv("mul_f32", "mul.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));

    spv("div_f32", "div.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));

    spv("repeat_i32", "repeat.comp", Map.of(&.{ .{ "A_TYPE", "int32_t" }, .{ "D_TYPE", "int32_t" } }));
    spv("repeat_back_f32", "repeat_back.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("get_rows_back_f32", "get_rows_back.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "int" }, .{ "D_TYPE", "float" } }));

    spv("repeat_i16", "repeat.comp", Map.of(&.{ .{ "A_TYPE", "int16_t" }, .{ "D_TYPE", "int16_t" } }));

    spv("mul_mat_scale_f32", "mul_mat_scale.comp", .{});

    spv("pad_f32", "pad.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("pad_reflect_1d_f32", "pad_reflect_1d.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    spv("concat_i8", "concat.comp", Map.of(&.{ .{ "A_TYPE", "uint8_t" }, .{ "B_TYPE", "uint8_t" }, .{ "D_TYPE", "uint8_t" } }));
    spv("concat_i16", "concat.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "B_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" } }));
    spv("concat_i32", "concat.comp", Map.of(&.{ .{ "A_TYPE", "uint" }, .{ "B_TYPE", "uint" }, .{ "D_TYPE", "uint" } }));
    spv("concat_i64", "concat.comp", Map.of(&.{ .{ "A_TYPE", "uvec2" }, .{ "B_TYPE", "uvec2" }, .{ "D_TYPE", "uvec2" } }));
    spv("concat_transpose_i8", "concat_transpose.comp", Map.of(&.{ .{ "A_TYPE", "uint8_t" }, .{ "B_TYPE", "uint8_t" }, .{ "D_TYPE", "uint8_t" } }));
    spv("concat_transpose_i16", "concat_transpose.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "B_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" } }));
    spv("concat_transpose_i32", "concat_transpose.comp", Map.of(&.{ .{ "A_TYPE", "uint" }, .{ "B_TYPE", "uint" }, .{ "D_TYPE", "uint" } }));

    spv("upscale_f32", "upscale.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    const float_types = [_]struct { t: []const u8, dict: Map }{
        .{ .t = "f32", .dict = Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }) },
        .{ .t = "f16", .dict = Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "D_TYPE", "float16_t" } }) },
        .{ .t = "bf16", .dict = Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" }, .{ "DATA_A_BF16", "1" }, .{ "DATA_D_BF16", "1" } }) },
    };
    for (float_types) |ft| {
        const t = ft.t;
        const dict = ft.dict;
        for ([_][]const u8{ "exp", "expm1", "gelu", "gelu_erf", "gelu_quick", "silu", "relu", "sqr", "sqrt", "sin", "cos", "clamp", "leaky_relu", "neg", "tanh", "sigmoid", "hardsigmoid", "hardswish", "abs", "elu", "xielu", "sgn", "softplus", "step", "round", "ceil", "floor", "trunc" }) |op| {
            spv(cat(&.{ op, "_", t }), "unary.comp", mm(dict, &.{.{ "OP", cat(&.{ "op_", op }) }}));
        }
        for ([_][]const u8{ "geglu", "reglu", "swiglu", "swiglu_oai", "swiglu_clamp", "geglu_erf", "geglu_quick" }) |op| {
            spv(cat(&.{ op, "_", t }), cat(&.{ op, ".comp" }), dict);
        }
        spv(cat(&.{ "log_", t }), "log.comp", dict);
        spv(cat(&.{ "scale_", t }), "scale.comp", mm(dict, &.{.{ "FLOAT_TYPE", "float" }}));

        var mul_dict = mm(dict, &.{ .{ "B_TYPE", dict.at("A_TYPE") }, .{ "FLOAT_TYPE", "float" }, .{ "UNARY_MUL_FUSION", "1" } });
        if (eql(t, "bf16")) {
            mul_dict = mul_dict.set("DATA_B_BF16", "1");
        }
        for ([_][]const u8{ "gelu", "sigmoid", "silu", "softplus" }) |op| {
            spv(cat(&.{ op, "_mul_", t }), "unary.comp", mm(mul_dict, &.{.{ "OP", cat(&.{ "op_", op }) }}));
        }
    }

    spv("tri_16", "tri.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" } }));
    spv("tri_32", "tri.comp", Map.of(&.{ .{ "A_TYPE", "uint" }, .{ "D_TYPE", "uint" } }));
    spv("diag_16", "diag.comp", Map.of(&.{ .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" } }));
    spv("diag_32", "diag.comp", Map.of(&.{ .{ "A_TYPE", "uint" }, .{ "D_TYPE", "uint" } }));

    spv("add1_f16_f16", "add1.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "B_TYPE", "float16_t" }, .{ "D_TYPE", "float16_t" }, .{ "FLOAT_TYPE", "float" } }));
    spv("add1_f16_f32", "add1.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float16_t" }, .{ "FLOAT_TYPE", "float" } }));
    spv("add1_f32_f32", "add1.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));
    spv("arange_f32", "arange.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));
    spv("fill_f32", "fill.comp", Map.of(&.{ .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" } }));
    spv("fill_f16", "fill.comp", Map.of(&.{ .{ "D_TYPE", "float16_t" }, .{ "FLOAT_TYPE", "float" } }));
    spv("sleep", "sleep.comp", .{});

    spv("silu_back_f32", "silu_back.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    spv("soft_max_f32", "soft_max.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("soft_max_f32_f16", "soft_max.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float16_t" }, .{ "D_TYPE", "float" } }));
    spv("soft_max_short_f32", "soft_max_short.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("soft_max_short_f32_f16", "soft_max_short.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float16_t" }, .{ "D_TYPE", "float" } }));
    spv("soft_max_back_f32", "soft_max_back.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    spv("soft_max_large1_f32", "soft_max_large1.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("soft_max_large2_f32", "soft_max_large2.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("soft_max_large3_f32", "soft_max_large3.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("soft_max_large1_f32_f16", "soft_max_large1.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float16_t" }, .{ "D_TYPE", "float" } }));
    spv("soft_max_large2_f32_f16", "soft_max_large2.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float16_t" }, .{ "D_TYPE", "float" } }));
    spv("soft_max_large3_f32_f16", "soft_max_large3.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float16_t" }, .{ "D_TYPE", "float" } }));

    spv("rope_norm_f32", "rope_norm.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "ROPE_D_TYPE", "float" } }));
    spv("rope_norm_f16", "rope_norm.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "ROPE_D_TYPE", "float16_t" } }));
    spv("rope_norm_f32_f16", "rope_norm.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "ROPE_D_TYPE", "float16_t" } }));

    spv("rope_neox_f32", "rope_neox.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "ROPE_D_TYPE", "float" } }));
    spv("rope_neox_f16", "rope_neox.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "ROPE_D_TYPE", "float16_t" } }));
    spv("rope_neox_f32_f16", "rope_neox.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "ROPE_D_TYPE", "float16_t" } }));

    spv("rope_multi_f32", "rope_multi.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "ROPE_D_TYPE", "float" } }));
    spv("rope_multi_f16", "rope_multi.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "ROPE_D_TYPE", "float16_t" } }));
    spv("rope_multi_f32_f16", "rope_multi.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "ROPE_D_TYPE", "float16_t" } }));

    spv("rope_vision_f32", "rope_vision.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "ROPE_D_TYPE", "float" } }));
    spv("rope_vision_f16", "rope_vision.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "ROPE_D_TYPE", "float16_t" } }));

    spv("argsort_f32", "argsort.comp", Map.of(&.{.{ "A_TYPE", "float" }}));
    spv("argsort_large_f32", "argsort_large.comp", Map.of(&.{.{ "A_TYPE", "float" }}));

    spv("topk_argsort_f32", "topk_argsort.comp", Map.of(&.{.{ "A_TYPE", "float" }}));
    spv("topk_nary_search_f32", "topk_nary_search.comp", Map.of(&.{.{ "A_TYPE", "float" }}));
    spv("topk_radix_select_f32", "topk_radix_select.comp", Map.of(&.{.{ "A_TYPE", "float" }}));
    spv("topk_radix_select_f32_subgroup", "topk_radix_select.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "USE_SUBGROUPS", "1" } }));

    spv("argmax_f32", "argmax.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "int" } }));
    spv("sum_rows_f32", "sum_rows.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("sum_rows_short_f32", "sum_rows_short.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("cross_entropy_loss_f32", "cross_entropy_loss.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("cross_entropy_loss_back_f32", "cross_entropy_loss_back.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("fwht_f32", "fwht.comp", Map.of(&.{.{ "A_TYPE", "float" }}));
    spv("fwht_shmem_f32", "fwht.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "FWHT_SHMEM", "1" } }));
    spv("fwht_f16", "fwht.comp", Map.of(&.{.{ "A_TYPE", "float16_t" }}));
    spv("fwht_shmem_f16", "fwht.comp", Map.of(&.{ .{ "A_TYPE", "float16_t" }, .{ "FWHT_SHMEM", "1" } }));
    spv("count_equal_i32", "count_equal.comp", mm(base_dict, &.{ .{ "A_TYPE", "int" }, .{ "B_TYPE", "int" }, .{ "D_TYPE", "int" } }));
    spv("dsv4_hc_comb_f32", "dsv4_hc_comb.comp", .{});
    spv("dsv4_hc_pre_f32", "dsv4_hc_pre.comp", .{});
    spv("dsv4_hc_post_f32", "dsv4_hc_post.comp", .{});
    spv("top_k_mask_f16", "top_k_mask.comp", Map.of(&.{.{ "MASK_TYPE", "uint16_t" }}));
    spv("top_k_mask_f32", "top_k_mask.comp", Map.of(&.{.{ "MASK_TYPE", "uint" }}));
    spv("cumsum_f32", "cumsum.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("cumsum_multipass1_f32", "cumsum_multipass1.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("cumsum_multipass2_f32", "cumsum_multipass2.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    spv("count_experts", "count_experts.comp", mm(base_dict, &.{ .{ "A_TYPE", "uint" }, .{ "D_TYPE", "uint" } }));
    spv("count_experts_subgroup", "count_experts.comp", mm(base_dict, &.{ .{ "A_TYPE", "uint" }, .{ "D_TYPE", "uint" }, .{ "USE_SUBGROUPS", "1" } }));

    for ([_][]const u8{ "", "_3d" }) |dim_str| {
        for ([_]bool{ false, true }) |bda| {
            const bda_str: []const u8 = if (bda) "_bda" else "";
            const bda_def: []const u8 = if (bda) "1" else "0";
            spv(cat(&.{ "im2col", dim_str, "_f32", bda_str }), cat(&.{ "im2col", dim_str, ".comp" }), mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "D_SIZE", "4" }, .{ "BDA", bda_def } }));
            spv(cat(&.{ "im2col", dim_str, "_f32_f16", bda_str }), cat(&.{ "im2col", dim_str, ".comp" }), mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float16_t" }, .{ "D_SIZE", "2" }, .{ "BDA", bda_def } }));
        }
    }

    spv("out_prod_f32", "out_prod.comp", .{});

    spv("timestep_embedding_f32", "timestep_embedding.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    spv("conv_transpose_1d_f32", "conv_transpose_1d.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("col2im_1d_f32", "col2im_1d.comp", Map.of(&.{ .{ "DATA_A_F32", "1" }, .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("col2im_1d_f16", "col2im_1d.comp", Map.of(&.{ .{ "DATA_A_F16", "1" }, .{ "A_TYPE", "float16_t" }, .{ "D_TYPE", "float16_t" } }));
    spv("col2im_1d_bf16", "col2im_1d.comp", Map.of(&.{ .{ "DATA_A_BF16", "1" }, .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" } }));

    spv("snake_f32", "snake.comp", Map.of(&.{ .{ "DATA_A_F32", "1" }, .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("snake_f16", "snake.comp", Map.of(&.{ .{ "DATA_A_F16", "1" }, .{ "A_TYPE", "float16_t" }, .{ "D_TYPE", "float16_t" } }));
    spv("snake_bf16", "snake.comp", Map.of(&.{ .{ "DATA_A_BF16", "1" }, .{ "DATA_D_BF16", "1" }, .{ "A_TYPE", "uint16_t" }, .{ "D_TYPE", "uint16_t" } }));

    spv("pool1d_f32", "pool1d.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("pool1d_subgroup_f32", "pool1d.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP", "1" } }));
    spv("pool2d_f32", "pool2d.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));
    spv("pool2d_subgroup_f32", "pool2d.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "USE_SUBGROUP", "1" } }));

    spv("rwkv_wkv6_f32", "wkv6.comp", mm(base_dict, &.{.{ "A_TYPE", "float" }}));

    spv("gated_linear_attn_f32", "gla.comp", mm(base_dict, &.{.{ "A_TYPE", "float" }}));

    // Compile IQ4_NL support in so its shared LUT is available when K uses it.
    // K quant type is selected at runtime via the FaTypeK spec constant.
    const li_dict = Map.of(&.{ .{ "FLOAT_TYPE", "float" }, .{ "FLOAT_TYPEV4", "vec4" }, .{ "DATA_A_IQ4_NL", "1" } });
    spv("lightning_indexer_f32", "lightning_indexer.comp", li_dict);

    spv("rwkv_wkv7_f32", "wkv7.comp", mm(base_dict, &.{.{ "A_TYPE", "float" }}));

    spv("gated_delta_net_f32", "gated_delta_net.comp", mm(base_dict, &.{ .{ "FLOAT_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" }, .{ "USE_SUBGROUP_CLUSTERED", "1" } }));
    spv("gated_delta_net_f32_nocluster", "gated_delta_net.comp", mm(base_dict, &.{ .{ "FLOAT_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" }, .{ "USE_SUBGROUP_CLUSTERED", "0" } }));
    spv("gated_delta_net_f32_shmem", "gated_delta_net.comp", mm(base_dict, &.{ .{ "FLOAT_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "0" }, .{ "USE_SUBGROUP_CLUSTERED", "0" } }));

    if (bfloat16_glslc and coopmat2_glslc) {
        stringToSpv("gated_delta_net_f32", "gated_delta_net_cm2.comp", base_dict, .{ .fp16 = true, .coopmat2 = true });
        stringToSpv("gated_delta_net_f32", "gated_delta_net_cm2.comp", mm(base_dict, &.{.{ "GDN_REPLAY", "1" }}), .{ .fp16 = true, .coopmat2 = true, .suffix = "_rep" });
    }
    if (bfloat16_glslc and coopmat_glslc and coopmat_maintenance1_glslc) {
        for ([_]bool{ false, true }) |replay| {
            for ([_]bool{ false, true }) |bf16acc| {
                var defines = base_dict;
                if (replay) {
                    defines = defines.set("GDN_REPLAY", "1");
                }
                if (bf16acc) {
                    defines = defines.set("BF16ACC", "1");
                }
                const acc_suffix: []const u8 = if (bf16acc) "_bf16acc" else "";
                const rep_suffix: []const u8 = if (replay) "_rep" else "";
                stringToSpv("gated_delta_net_f32", "gated_delta_net_cm.comp", defines, .{ .fp16 = true, .coopmat = true, .suffix = cat(&.{ acc_suffix, rep_suffix }) });
                stringToSpv("gated_delta_net_f32", "gated_delta_net_cm.comp", mm(defines, &.{.{ "V", "32" }}), .{ .fp16 = true, .coopmat = true, .suffix = cat(&.{ acc_suffix, "_v32", rep_suffix }) });
                // The whole-head state mirror is too large for shared memory.
                stringToSpv("gated_delta_net_f32", "gated_delta_net_cm.comp", mm(defines, &.{ .{ "GMEM_MIRROR", "1" }, .{ "V", "128" } }), .{ .fp16 = true, .coopmat = true, .suffix = cat(&.{ acc_suffix, "_v128", rep_suffix }) });
            }
        }
    }

    spv("opt_step_adamw_f32", "opt_step_adamw.comp", mm(base_dict, &.{.{ "A_TYPE", "float" }}));
    spv("opt_step_sgd_f32", "opt_step_sgd.comp", mm(base_dict, &.{.{ "A_TYPE", "float" }}));

    spv("solve_tri_f32", "solve_tri.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    for ([_]bool{ false, true }) |transpose| {
        for ([_]bool{ false, true }) |unroll| {
            for ([_]bool{ false, true }) |a_f16| {
                var defines = Map.of(&.{
                    .{ "A_TYPE", if (a_f16) "float16_t" else "float" }, .{ "B_TYPE", "float" },                          .{ "D_TYPE", "float" },
                    .{ "USE_COLLECTIVES", "1" },                        .{ "UNROLL", if (unroll) "[[unroll]]" else "" },
                });
                if (transpose) defines = defines.set("TRANSPOSE", "1");
                const name = cat(&.{ if (transpose) "conv_transpose_2d" else "conv2d", if (a_f16) "_f16" else "", "_f32" });
                spv(cat(&.{ name, if (unroll) "_unroll" else "" }), "conv2d_mm.comp", defines);
                if (coopmat2_glslc) {
                    if (unroll) {
                        const cm2_defines = defines.set("COOPMAT2", "1");
                        stringToSpv(name, "conv2d_mm.comp", cm2_defines, .{ .fp16 = true, .coopmat2 = true });
                    }
                }
                if (coopmat_glslc) {
                    if (unroll) {
                        const cm1_defines = defines.set("COOPMAT", "1");
                        stringToSpv(name, "conv2d_mm.comp", cm1_defines, .{ .fp16 = true, .coopmat = true });
                    }
                }
            }
        }
    }
    if (coopmat_glslc) {
        stringToSpv("conv2d_halo_f16_f32", "conv_halo.comp", .{}, .{ .fp16 = true, .coopmat = true });
        stringToSpv("conv3d_halo_f16_f32", "conv_halo.comp", Map.of(&.{.{ "CONV3D", "1" }}), .{ .fp16 = true, .coopmat = true });
        stringToSpv("conv2d_halo_n8_f16_f32", "conv_halo.comp", Map.of(&.{.{ "FRAG_N8", "1" }}), .{ .fp16 = true, .coopmat = true });
        stringToSpv("conv3d_halo_n8_f16_f32", "conv_halo.comp", Map.of(&.{ .{ "CONV3D", "1" }, .{ "FRAG_N8", "1" } }), .{ .fp16 = true, .coopmat = true });
    }

    for ([_]bool{ false, true }) |unroll| {
        for ([_]bool{ false, true }) |a_f16| {
            const defines = Map.of(&.{
                .{ "A_TYPE", if (a_f16) "float16_t" else "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" },
                .{ "UNROLL", if (unroll) "[[unroll]]" else "" },
            });
            const name = cat(&.{ "conv3d", if (a_f16) "_f16" else "", "_f32" });
            spv(cat(&.{ name, if (unroll) "_unroll" else "" }), "conv3d_mm.comp", defines);
            if (coopmat2_glslc) {
                if (unroll) {
                    const cm2_defines = defines.set("COOPMAT2", "1");
                    stringToSpv(name, "conv3d_mm.comp", cm2_defines, .{ .fp16 = true, .coopmat2 = true });
                }
            }
            if (coopmat_glslc) {
                if (unroll) {
                    const cm1_defines = defines.set("COOPMAT", "1");
                    stringToSpv(name, "conv3d_mm.comp", cm1_defines, .{ .fp16 = true, .coopmat = true });
                }
            }
        }
    }

    spv("conv2d_dw_whcn_f32", "conv2d_dw.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "WHCN", "1" } }));
    spv("conv2d_dw_cwhn_f32", "conv2d_dw.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "CWHN", "1" } }));
    spv("conv2d_dw_whcn_f16_f32", "conv2d_dw.comp", mm(base_dict, &.{ .{ "A_TYPE", "float16_t" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "WHCN", "1" } }));
    spv("conv2d_dw_cwhn_f16_f32", "conv2d_dw.comp", mm(base_dict, &.{ .{ "A_TYPE", "float16_t" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "CWHN", "1" } }));

    spv("roll_f32", "roll.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    spv("add_id_f32", "add_id.comp", mm(base_dict, &.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" } }));

    spv("multi_add_f32", "multi_add.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" }, .{ "ADD_RMS", "0" } }));
    spv("multi_add_rms_f32", "multi_add.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "B_TYPE", "float" }, .{ "D_TYPE", "float" }, .{ "FLOAT_TYPE", "float" }, .{ "ADD_RMS", "1" } }));

    spv("ssm_scan_f32", "ssm_scan.comp", Map.of(&.{.{ "A_TYPE", "float" }}));
    spv("ssm_scan_subgroup_f32", "ssm_scan.comp", Map.of(&.{ .{ "A_TYPE", "float" }, .{ "USE_SUBGROUP_ADD", "1" } }));
    spv("ssm_scan_prefill_f32", "ssm_scan_prefill.comp", .{});
    if (coopmat2_glslc) {
        stringToSpv("ssm_scan_f32", "ssm_scan_cm2.comp", .{}, .{ .fp16 = true, .coopmat2 = true });
    }

    spv("ssm_conv_f32", "ssm_conv.comp", Map.of(&.{.{ "A_TYPE", "float" }}));

    spv("topk_moe_f32", "topk_moe.comp", .{});

    waitAllCompiles();
}

// -----------------------------------------------------------------------------
// Output

/// Ports `write_output_files` (vulkan-shaders-gen.cpp:1285 @1579b0254): the
/// header naming every variant, and the `.cpp` holding this source's bytes
/// and, for the files that own them, the variant tables.
fn writeOutputFiles() void {
    var hdr: std.ArrayList(u8) = .empty;
    var src: std.ArrayList(u8) = .empty;

    out(&hdr, "#include <cstdint>\n\n", .{});
    out(&src, "#include \"{s}\"\n\n", .{basename(target_hpp)});

    std.mem.sort(Fname, shader_fnames.items, {}, Fname.lessThan);
    for (shader_fnames.items) |pair| {
        const name = pair.name;
        const path = if (builtin.os.tag == .windows) blk: {
            const p = gpa.dupe(u8, pair.path) catch oom();
            std.mem.replaceScalar(u8, p, '/', '\\');
            break :blk p;
        } else pair.path;

        out(&hdr, "extern const uint64_t {s}_len;\n", .{name});
        out(&hdr, "extern const unsigned char {s}_data[];\n\n", .{name});

        if (input_filepath.len != 0) {
            const data = readBinaryFile(path, false);
            if (data.len == 0) {
                continue;
            }

            out(&src, "const uint64_t {s}_len = {d};\n", .{ name, data.len });
            out(&src, "const unsigned char {s}_data[{d}] = {{\n", .{ name, data.len });
            for (data, 0..) |byte, i| {
                out(&src, "0x{x},", .{byte});
                if ((i + 1) % 12 == 0) out(&src, "\n", .{});
            }
            out(&src, "\n}};\n\n", .{});
        }
    }

    const suffixes = [2][]const u8{ "_f32", "_f16" };
    for ([_][]const u8{ "add", "sub", "mul", "div", "add_rms" }) |op| {
        out(&hdr, "extern const void * {s}_data[2][2][2];\n", .{op});
        out(&hdr, "extern const uint64_t {s}_len[2][2][2];\n", .{op});

        const op_file: []const u8 = if (eql(op, "add_rms")) "add.comp" else cat(&.{ op, ".comp" });
        if (!eql(basename(input_filepath), op_file)) {
            continue;
        }
        var data: std.ArrayList(u8) = .empty;
        var len: std.ArrayList(u8) = .empty;
        out(&data, "const void * {s}_data[2][2][2] = ", .{op});
        out(&len, "const uint64_t {s}_len[2][2][2] = ", .{op});
        for (0..2) |t0| {
            if (t0 == 0) {
                out(&data, "{{", .{});
                out(&len, "{{", .{});
            }
            for (0..2) |t1| {
                if (t1 == 0) {
                    out(&data, "{{", .{});
                    out(&len, "{{", .{});
                }
                for (0..2) |t2| {
                    if (t2 == 0) {
                        out(&data, "{{", .{});
                        out(&len, "{{", .{});
                    }
                    out(&data, "{s}{s}{s}{s}", .{ op, suffixes[t0], suffixes[t1], suffixes[t2] });
                    out(&len, "{s}{s}{s}{s}", .{ op, suffixes[t0], suffixes[t1], suffixes[t2] });
                    out(&data, "_data,", .{});
                    out(&len, "_len,", .{});
                    if (t2 == 1) {
                        out(&data, "}}, ", .{});
                        out(&len, "}}, ", .{});
                    }
                }
                if (t1 == 1) {
                    out(&data, "}}, ", .{});
                    out(&len, "}}, ", .{});
                }
            }
            if (t0 == 1) {
                out(&data, "}};\n", .{});
                out(&len, "}};\n", .{});
            }
        }
        out(&src, "{s}", .{data.items});
        out(&src, "{s}", .{len.items});
    }

    var btypes: std.ArrayList([]const u8) = .empty;
    btypes.appendSlice(gpa, &.{ "f16", "f32" }) catch oom();

    if (integer_dot_glslc) {
        btypes.append(gpa, "q8_1") catch oom();
    }

    const dmmv = eql(basename(input_filepath), "mul_mat_vec.comp");
    for (btypes.items) |btype| {
        for (type_names) |tname| {
            if (eql(btype, "q8_1") and !isLegacyQuant(tname) and !eql(tname, "mxfp4") and !isKQuant(tname) and !eql(tname, "iq1_s") and !eql(tname, "iq1_m") and !eql(tname, "iq4_xs")) {
                continue;
            }
            out(&hdr, "extern const void * arr_dmmv_{s}_{s}_f32_data[3];\n", .{ tname, btype });
            out(&hdr, "extern const uint64_t arr_dmmv_{s}_{s}_f32_len[3];\n", .{ tname, btype });
            if (dmmv) {
                out(&src, "const void * arr_dmmv_{0s}_{1s}_f32_data[3] = {{mul_mat_vec_{0s}_{1s}_f32_data, mul_mat_vec_{0s}_{1s}_f32_subgroup_data, mul_mat_vec_{0s}_{1s}_f32_subgroup_no_shmem_data}};\n", .{ tname, btype });
                out(&src, "const uint64_t arr_dmmv_{0s}_{1s}_f32_len[3] =  {{mul_mat_vec_{0s}_{1s}_f32_len,  mul_mat_vec_{0s}_{1s}_f32_subgroup_len, mul_mat_vec_{0s}_{1s}_f32_subgroup_no_shmem_len}};\n", .{ tname, btype });
            }

            if (eql(btype, "f16")) {
                continue;
            }
            out(&hdr, "extern const void * arr_dmmv_id_{s}_{s}_f32_data[3];\n", .{ tname, btype });
            out(&hdr, "extern const uint64_t arr_dmmv_id_{s}_{s}_f32_len[3];\n", .{ tname, btype });
            if (dmmv) {
                out(&src, "const void * arr_dmmv_id_{0s}_{1s}_f32_data[3] = {{mul_mat_vec_id_{0s}_{1s}_f32_data, mul_mat_vec_id_{0s}_{1s}_f32_subgroup_data, mul_mat_vec_id_{0s}_{1s}_f32_subgroup_no_shmem_data}};\n", .{ tname, btype });
                out(&src, "const uint64_t arr_dmmv_id_{0s}_{1s}_f32_len[3] =  {{mul_mat_vec_id_{0s}_{1s}_f32_len,  mul_mat_vec_id_{0s}_{1s}_f32_subgroup_len, mul_mat_vec_id_{0s}_{1s}_f32_subgroup_no_shmem_len}};\n", .{ tname, btype });
            }
        }
    }

    if (float_e2m1_glslc and float_e4m3_glslc) {
        for ([_][]const u8{ "f16", "f32" }) |btype| {
            for ([_][]const u8{ "mxfp4", "nvfp4" }) |tname| {
                out(&hdr, "extern const void * arr_dmmv_{s}_{s}_f32_ocp_data[3];\n", .{ tname, btype });
                out(&hdr, "extern const uint64_t arr_dmmv_{s}_{s}_f32_ocp_len[3];\n", .{ tname, btype });
                if (dmmv) {
                    out(&src, "const void * arr_dmmv_{0s}_{1s}_f32_ocp_data[3] = {{mul_mat_vec_{0s}_{1s}_f32_ocp_data, mul_mat_vec_{0s}_{1s}_f32_ocp_subgroup_data, mul_mat_vec_{0s}_{1s}_f32_ocp_subgroup_no_shmem_data}};\n", .{ tname, btype });
                    out(&src, "const uint64_t arr_dmmv_{0s}_{1s}_f32_ocp_len[3] =  {{mul_mat_vec_{0s}_{1s}_f32_ocp_len,  mul_mat_vec_{0s}_{1s}_f32_ocp_subgroup_len, mul_mat_vec_{0s}_{1s}_f32_ocp_subgroup_no_shmem_len}};\n", .{ tname, btype });
                }
            }
        }
        for ([_][]const u8{ "mxfp4", "nvfp4" }) |tname| {
            out(&hdr, "extern const void * arr_dmmv_id_{s}_f32_f32_ocp_data[3];\n", .{tname});
            out(&hdr, "extern const uint64_t arr_dmmv_id_{s}_f32_f32_ocp_len[3];\n", .{tname});
            if (dmmv) {
                out(&src, "const void * arr_dmmv_id_{0s}_f32_f32_ocp_data[3] = {{mul_mat_vec_id_{0s}_f32_f32_ocp_data, mul_mat_vec_id_{0s}_f32_f32_ocp_subgroup_data, mul_mat_vec_id_{0s}_f32_f32_ocp_subgroup_no_shmem_data}};\n", .{tname});
                out(&src, "const uint64_t arr_dmmv_id_{0s}_f32_f32_ocp_len[3] =  {{mul_mat_vec_id_{0s}_f32_f32_ocp_len,  mul_mat_vec_id_{0s}_f32_f32_ocp_subgroup_len, mul_mat_vec_id_{0s}_f32_f32_ocp_subgroup_no_shmem_len}};\n", .{tname});
            }
        }
    }

    if (input_filepath.len == 0) {
        writeFileIfChanged(target_hpp, hdr.items);
    }
    if (target_cpp.len != 0) {
        writeBinaryFile(target_cpp, src.items);
    }
}

/// `stream << ...`.
fn out(buf: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) void {
    buf.print(gpa, fmt, args) catch oom();
}

/// Ports `main` (vulkan-shaders-gen.cpp:1434 @1579b0254).
///
/// Parameters:
/// - `init`: process capabilities supplied by the runtime (allocator, IO, args).
///
/// Return: nothing on success; exits 1 when the output directory cannot be
/// created or a shader failed to compile.
pub fn main(init: std.process.Init) !void {
    io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var glslc: ?[]const u8 = null;
    var source: ?[]const u8 = null;
    var outdir: ?[]const u8 = null;
    var hpp: ?[]const u8 = null;
    var cpp: ?[]const u8 = null;
    var i: usize = 1;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (stringStartsWith(arg, "--")) {
            var value: []const u8 = "";
            if (i + 1 < argv.len and (argv[i + 1].len == 0 or argv[i + 1][0] != '-')) {
                value = argv[i + 1];
                i += 1;
            }
            if (eql(arg, "--glslc")) glslc = value;
            if (eql(arg, "--source")) source = value;
            if (eql(arg, "--output-dir")) outdir = value;
            if (eql(arg, "--target-hpp")) hpp = value;
            if (eql(arg, "--target-cpp")) cpp = value;
        }
    }

    if (glslc) |v| GLSLC = v; // Path to glslc
    if (source) |v| input_filepath = v; // The shader source file to compile
    if (outdir) |v| output_dir = v; // Directory for containing SPIR-V output
    if (hpp) |v| target_hpp = v; // Path to generated header file
    if (cpp) |v| target_cpp = v; // Path to generated cpp file

    if (!directoryExists(output_dir)) {
        if (!createDirectory(output_dir)) {
            std.debug.print("Error creating output directory: {s}\n", .{output_dir});
            std.process.exit(1);
        }
    }

    processShaders();

    if (compile_failed.load(.seq_cst)) {
        std.debug.print("vulkan-shaders-gen: one or more shaders failed to compile\n", .{});
        std.process.exit(1);
    }

    writeOutputFiles();
}

// -----------------------------------------------------------------------------
// Unit Tests

test "a map keeps a repeated key's first value, sorted by key" {
    const m = Map.of(&.{ .{ "B", "1" }, .{ "A", "2" }, .{ "B", "3" } });
    try std.testing.expectEqual(@as(usize, 2), m.keys.len);
    try std.testing.expectEqualStrings("A", m.keys[0]);
    try std.testing.expectEqualStrings("1", m.at("B"));
    try std.testing.expectEqualStrings("3", m.set("B", "3").at("B"));
    try std.testing.expectEqualStrings("2", mm(m, &.{.{ "A", "9" }}).at("A"));
    try std.testing.expectEqual(@as(usize, 1), m.erase("A").keys.len);
}

test "basename splits on either separator" {
    try std.testing.expectEqualStrings("add.comp", basename("a/b\\add.comp"));
    try std.testing.expectEqualStrings("add.comp", basename("add.comp"));
}
