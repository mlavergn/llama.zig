//! The references the gates compare the port against, and what their
//! builds add to it: upstream's libllama, CUDA and Vulkan backends compiled
//! unmodified as objects, the push-constant check, ggml's C API for an
//! executable of upstream's C or C++ alone, and ggml's module graph as
//! command-line arguments for the scripts that compile the port by hand.
//!
//! **Not a port.** This is build description, the sync's
//! (`testing/build.zig`). Every function takes the root package's builder
//! (`b`), so its paths are the repository's.

const std = @import("std");
const llamazig = @import("llamazig");

/// The port's modules and the references beside them, for the gates' builds.
pub const Ref = struct {
    /// ggml: the port's module.
    ggml: *std.Build.Module,
    /// libllama, importing `ggml`: the port's module.
    llama: *std.Build.Module,
    /// Upstream's libllama, the stock C++ unmodified, as one object, for the
    /// harnesses that compare the port against it. It calls ggml by its C
    /// names: give the executable the port's ggml (`withPortGgml`).
    llama_ref: *std.Build.Step.Compile,
    /// `testing/harness/ggml_api.zig` over `ggml`: ggml's C API, for an
    /// executable that is upstream's C or C++ alone and calls ggml by name
    /// (`withPortGgml`).
    ggml_api: *std.Build.Module,

    /// The port's two modules, as the root's build code takes them.
    pub fn port(self: Ref) llamazig.llamacpp.Artifacts {
        return .{ .ggml = self.ggml, .llama = self.llama };
    }
};

/// Adds upstream's libllama and ggml's C API beside the port's modules.
///
/// Parameters:
/// - `b`: the root package's builder.
/// - `opts`: the port's options.
/// - `port`: the port's modules.
///
/// Return: the four; propagates errors from reading `src/models/`.
pub fn add(b: *std.Build, opts: llamazig.llamacpp.Options, port: llamazig.llamacpp.Artifacts) !Ref {
    const api = b.createModule(.{
        .root_source_file = b.path("testing/harness/ggml_api.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
    });
    api.addImport("ggml", withoutLibstdcxx(b, port.ggml));
    return .{ .ggml = port.ggml, .llama = port.llama, .llama_ref = try addLlamaRef(b, opts), .ggml_api = api };
}

/// `ggml` as it is, but for the host's `libstdc++.so` that a CUDA build
/// links for `nvcc`'s objects: the module the references of upstream's C++
/// take (`withPortGgml`). Beside them Zig's libc++ supplies what
/// `cub_shim.o` needs, and a libstdc++ on the line would win
/// `__gxx_personality_v0`, so that every throw in upstream's code aborts
/// where it would be caught. Each reference executable holds this module
/// alone, so it is still one ggml per link.
fn withoutLibstdcxx(b: *std.Build, ggml: *std.Build.Module) *std.Build.Module {
    var keep: std.ArrayList(std.Build.Module.LinkObject) = .empty;
    var dropped = false;
    for (ggml.link_objects.items) |lo| switch (lo) {
        .static_path => |p| if (isLibstdcxx(p)) {
            dropped = true;
        } else keep.append(b.allocator, lo) catch @panic("OOM"),
        else => keep.append(b.allocator, lo) catch @panic("OOM"),
    };
    if (!dropped) return ggml;
    const m = b.allocator.create(std.Build.Module) catch @panic("OOM");
    m.* = ggml.*;
    m.link_objects = keep;
    return m;
}

// The stock C++ is still compiled, as `llama-ref.o`, for the in-process
// harnesses (`testing/scripts/*-diff`), which link it beside the port and compare.
// It is the whole of upstream's libllama, the sampler and the grammar
// included, unmodified.
const llama_ref_sources = [_][]const u8{
    "src/llama.cpp",
    "src/llama-adapter.cpp",
    "src/llama-arch.cpp",
    "src/llama-batch.cpp",
    "src/llama-chat.cpp",
    "src/llama-context.cpp",
    "src/llama-cparams.cpp",
    "src/llama-grammar.cpp",
    "src/llama-graph.cpp",
    "src/llama-hparams.cpp",
    "src/llama-impl.cpp",
    "src/llama-io.cpp",
    "src/llama-kv-cache.cpp",
    "src/llama-kv-cache-iswa.cpp",
    "src/llama-kv-cache-dsa.cpp",
    "src/llama-kv-cache-dsa-iswa.cpp",
    "src/llama-kv-cache-msa.cpp",
    "src/llama-kv-cache-dsv4.cpp",
    "src/llama-memory.cpp",
    "src/llama-moe-cache.cpp",
    "src/llama-memory-hybrid.cpp",
    "src/llama-memory-hybrid-iswa.cpp",
    "src/llama-memory-hybrid-idx.cpp",
    "src/llama-memory-recurrent.cpp",
    "src/llama-mmap.cpp",
    "src/llama-model-loader.cpp",
    "src/llama-model-saver.cpp",
    "src/llama-model.cpp",
    "src/llama-quant.cpp",
    "src/llama-sampler.cpp",
    "src/llama-vocab.cpp",
    "src/unicode-data.cpp",
    "src/unicode.cpp",
};

/// Gives an executable of upstream's C or C++ alone the port's ggml, compiled
/// into it from source: the module's Zig root becomes
/// `testing/harness/c_main.zig`, which exports ggml's C API and leaves the
/// program's `main` to the C or C++. The port has no archive and no object of
/// its own (a merged object of it corrupted memory on macOS).
///
/// Parameters:
/// - `mod`: the executable's root module, which has no Zig root yet.
/// - `reference`: the artifacts; `ggml_api` is imported as `port`.
pub fn withPortGgml(b: *std.Build, mod: *std.Build.Module, reference: Ref) void {
    mod.root_source_file = b.path("testing/harness/c_main.zig");
    mod.addImport("port", reference.ggml_api);
}

/// Installs an object (`zig-out/lib/<name>.o`) for the gate scripts that
/// link it: the reference's C++ and the port's C API compiled from source.
/// The build makes no archive but the xcframework's.
///
/// Parameters:
/// - `b`: the build graph.
/// - `obj`: an object compile step.
///
/// Return: the install step.
pub fn installObject(b: *std.Build, obj: *std.Build.Step.Compile) *std.Build.Step.InstallFile {
    return b.addInstallFile(obj.getEmittedBin(), b.fmt("lib/{s}.o", .{obj.name}));
}

/// Writes `top`'s module graph as `zig build-exe` arguments, one per line, so
/// a gate script that declares its modules by hand compiles exactly the
/// module this graph compiles -- generated sources (the CUDA kernel table
/// and fatbins, the Vulkan shaders, the Metal kernels, translated toolkit
/// headers) included.
///
/// Each module's per-module arguments (include paths, C and assembly
/// sources, objects, `--dep`s) come before its own `-M`, as the command line
/// requires; libraries, library paths and frameworks are global. A module
/// named in `external` is not written, only depended on by that name: the
/// script declares it (`stdlib`, which the harness shares).
///
/// Parameters:
/// - `b`: the build graph.
/// - `top`: the module to write, declared as `top_name`.
/// - `top_name`: its name on the command line.
/// - `external`: import names the script declares itself.
///
/// Return: the arguments file, made when a step installs it.
pub fn moduleArgs(b: *std.Build, top: *std.Build.Module, top_name: []const u8, external: []const []const u8) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ "/bin/sh", "-c", "printf '%s\\n' \"$@\"", "sh" });
    var names: std.AutoArrayHashMapUnmanaged(*std.Build.Module, []const u8) = .empty;
    var taken: std.StringHashMapUnmanaged(void) = .empty;
    names.put(b.allocator, top, top_name) catch @panic("OOM");
    taken.put(b.allocator, top_name, {}) catch @panic("OOM");
    for (external) |e| taken.put(b.allocator, e, {}) catch @panic("OOM");
    var libc = false;
    var libcpp = false;
    var i: usize = 0;
    while (i < names.count()) : (i += 1) {
        const m = names.keys()[i];
        const name = names.values()[i];
        for (m.import_table.keys(), m.import_table.values()) |import_name, dep| {
            if (isExternal(external, import_name)) continue;
            if (names.contains(dep)) continue;
            var dep_name = import_name;
            var n: usize = 1;
            while (taken.contains(dep_name)) : (n += 1) dep_name = b.fmt("{s}_{d}", .{ import_name, n });
            taken.put(b.allocator, dep_name, {}) catch @panic("OOM");
            names.put(b.allocator, dep, dep_name) catch @panic("OOM");
        }
        if (m.link_libc == true) libc = true;
        if (m.link_libcpp == true) libcpp = true;
        for (m.include_dirs.items) |dir| switch (dir) {
            .path, .path_after => |p| run.addPrefixedDirectoryArg("-I", p),
            .path_system => |p| run.addPrefixedDirectoryArg("-isystem", p),
            else => {},
        };
        for (m.link_objects.items) |obj| switch (obj) {
            .c_source_file => |c| {
                run.addArg("-cflags");
                run.addArgs(c.flags);
                run.addArg("--");
                run.addFileArg(c.file);
            },
            .c_source_files => |cs| {
                run.addArg("-cflags");
                run.addArgs(cs.flags);
                run.addArg("--");
                for (cs.files) |f| run.addFileArg(cs.root.path(b, f));
            },
            .assembly_file => |p| run.addFileArg(p),
            // Not the host's `libstdc++.so`, which a CUDA build's own
            // executables link for `nvcc`'s objects: a gate links Zig's
            // libc++abi after every input, so a libstdc++ on the line wins
            // `__gxx_personality_v0` and every reference throw aborts.
            // Zig's libc++ supplies what `cub_shim.o` needs, and cuBLAS
            // loads libstdc++ at run time through its own DT_NEEDED
            // (testing/scripts/platform-libs says the same). Zig's libc++
            // in its place, which every gate's link then has.
            .static_path => |p| if (isLibstdcxx(p)) {
                libcpp = true;
            } else run.addFileArg(p),
            .other_step => |c| {
                if (c.kind != .obj) @panic("moduleArgs: a module links a library; the build makes none");
                run.addFileArg(c.getEmittedBin());
            },
            .system_lib => |lib| run.addArg(b.fmt("-l{s}", .{lib.name})),
            else => @panic("moduleArgs: a module links something a command line cannot name"),
        };
        for (m.lib_paths.items) |p| run.addPrefixedDirectoryArg("-L", p);
        for (m.frameworks.keys()) |f| run.addArgs(&.{ "-framework", f });
        for (m.import_table.keys(), m.import_table.values()) |import_name, dep| {
            const dep_name = if (isExternal(external, import_name)) import_name else names.get(dep).?;
            run.addArgs(&.{ "--dep", if (std.mem.eql(u8, import_name, dep_name)) import_name else b.fmt("{s}={s}", .{ import_name, dep_name }) });
        }
        run.addPrefixedFileArg(b.fmt("-M{s}=", .{name}), m.root_source_file.?);
    }
    if (libc) run.addArg("-lc");
    if (libcpp) run.addArg("-lc++");
    return run.captureStdOut(.{ .basename = "module.args" });
}

fn isLibstdcxx(p: std.Build.LazyPath) bool {
    return switch (p) {
        .cwd_relative => |path| std.mem.startsWith(u8, std.fs.path.basename(path), "libstdc++.so"),
        else => false,
    };
}

fn isExternal(external: []const []const u8, name: []const u8) bool {
    for (external) |e| if (std.mem.eql(u8, e, name)) return true;
    return false;
}

/// The `ggml-cuda.h` functions upstream's objects export unmangled --
/// measured with `nm -g --defined-only` over all 192 objects: these ten, all
/// in `ggml-cuda.o`, and nothing else.
pub const cuda_c_exports = [_][]const u8{
    "ggml_backend_cuda_buffer_type",
    "ggml_backend_cuda_get_device_count",
    "ggml_backend_cuda_get_device_description",
    "ggml_backend_cuda_get_device_memory",
    "ggml_backend_cuda_host_buffer_type",
    "ggml_backend_cuda_init",
    "ggml_backend_cuda_reg",
    "ggml_backend_cuda_register_host_buffer",
    "ggml_backend_cuda_unregister_host_buffer",
    "ggml_backend_is_cuda",
};

/// Builds upstream's CUDA backend a second time, with `cuda_c_exports`
/// renamed to `ref_*`, as `ggml-cuda-ref.o`.
///
/// For the in-process gates (`cuda-ops-diff`): the reference and the port
/// are registered side by side in one process and asked the same
/// questions. Renaming on the command line renames the definitions and
/// every internal caller alike, which is what `repack-diff` relies on too.
/// The objects' remaining exports are C++-mangled and the Zig port defines
/// none of them, so nothing else collides.
///
/// Parameters:
/// - `b`: the build graph.
/// - `opts`: target and optimize mode; `opts.cuda` must be set.
///
/// Return: the library; propagates directory errors.
pub fn addCudaRef(b: *std.Build, opts: llamazig.llamacpp.Options) !*std.Build.Step.Compile {
    const cuda = opts.cuda.?;
    const mod = b.createModule(.{ .target = opts.target, .optimize = opts.optimize, .link_libc = true });
    var renames: std.ArrayList([]const u8) = .empty;
    for (cuda_c_exports) |name| try renames.append(b.allocator, b.fmt("-D{s}=ref_{s}", .{ name, name }));
    for (try llamazig.llamacpp.cudaSources(b, cuda)) |file| mod.addObjectFile(llamazig.llamacpp.nvccCompile(b, cuda, file, .object, renames.items));
    return b.addObject(.{ .name = "ggml-cuda-ref", .root_module = mod });
}

/// The functions upstream's `ggml-vulkan.o` exports unmangled, measured with
/// `nm -g --defined-only`:
/// `ggml-vulkan.h`'s eight and `vk_conv_block_sizes`, an internal table
/// missing its `static`.
pub const vulkan_c_exports = [_][]const u8{
    "ggml_backend_is_vk",
    "ggml_backend_vk_buffer_type",
    "ggml_backend_vk_get_device_count",
    "ggml_backend_vk_get_device_description",
    "ggml_backend_vk_get_device_memory",
    "ggml_backend_vk_host_buffer_type",
    "ggml_backend_vk_init",
    "ggml_backend_vk_reg",
    "vk_conv_block_sizes",
};

/// Builds upstream's Vulkan backend a second time, with `vulkan_c_exports`
/// renamed to `ref_*`, as `ggml-vulkan-ref.o`, for the in-process gates
/// that register it beside the port -- `addCudaRef`'s counterpart.
///
/// It carries the shader `.cpp` objects from the build's one generation, so
/// the reference and the port's table hold the same bytes. Their `*_data`
/// symbols are the C++'s; the port's table defines no symbol at all, so
/// nothing collides.
///
/// Parameters:
/// - `b`: the build graph.
/// - `opts`: target and optimize mode; `opts.vulkan` must be set.
///
/// Return: the library; propagates directory errors.
pub fn addVulkanRef(b: *std.Build, opts: llamazig.llamacpp.Options) !*std.Build.Step.Compile {
    const vk = opts.vulkan.?;
    const shaders = try llamazig.llamacpp.vulkanShaders(b, vk);
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .link_libcpp = true,
        .sanitize_c = .off,
    });
    mod.addIncludePath(b.path(llamazig.llamacpp.root ++ "/ggml/include"));
    mod.addIncludePath(b.path(llamazig.llamacpp.root ++ "/ggml/src"));
    mod.addIncludePath(shaders.header_dir);
    var renames: std.ArrayList([]const u8) = .empty;
    for (vulkan_c_exports) |name| try renames.append(b.allocator, b.fmt("-D{s}=ref_{s}", .{ name, name }));
    for (shaders.cpps) |cpp| mod.addCSourceFile(.{ .file = cpp, .flags = &llamazig.llamacpp.cxx_flags });
    mod.addCSourceFiles(.{
        .root = b.path(llamazig.llamacpp.root),
        .files = &llamazig.llamacpp.vulkan_sources,
        .flags = llamazig.llamacpp.vulkanCxxFlags(b, vk, renames.items),
    });
    return b.addObject(.{ .name = "ggml-vulkan-ref", .root_module = mod });
}

/// Compiles `testing/harness/vk_push_layout.cpp`, the `static_assert`s
/// `testing/scripts/gen-vk-push` writes against the push-constant structs of the
/// real `ggml-vulkan.cpp`, which it includes. Compiling it is the check.
///
/// Parameters:
/// - `b`: the build graph.
/// - `opts`: target, optimisation and the Vulkan toolchain.
///
/// Return: the object; depending on its step runs the check.
pub fn addVulkanPushLayout(b: *std.Build, opts: llamazig.llamacpp.Options) !*std.Build.Step.Compile {
    const vk = opts.vulkan.?;
    const shaders = try llamazig.llamacpp.vulkanShaders(b, vk);
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .link_libcpp = true,
        .sanitize_c = .off,
    });
    mod.addIncludePath(b.path(llamazig.llamacpp.root ++ "/ggml/include"));
    mod.addIncludePath(b.path(llamazig.llamacpp.root ++ "/ggml/src"));
    mod.addIncludePath(shaders.header_dir);
    mod.addCSourceFile(.{ .file = b.path("testing/harness/vk_push_layout.cpp"), .flags = llamazig.llamacpp.vulkanCxxFlags(b, vk, &.{}) });
    return b.addObject(.{ .name = "vk_push_layout", .root_module = mod });
}

/// Builds upstream's libllama, every translation unit and every
/// architecture under `src/models/`, as one object, `llama-ref.o`: the
/// reference the in-process harnesses link beside the port. It calls ggml by
/// its C names; the executable supplies ggml.
///
/// Parameters:
/// - `b`: the build graph.
/// - `opts`: target, optimize mode, and SDK.
///
/// Return: the object; propagates errors from reading `src/models/`.
pub fn addLlamaRef(b: *std.Build, opts: llamazig.llamacpp.Options) !*std.Build.Step.Compile {
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .link_libcpp = true,
        // Upstream is not UBSan-clean -- it relies on pointer arithmetic that
        // is technically undefined but universally works, and Zig enables the
        // C sanitizers in Debug by default. This is reference code we compile
        // as shipped, not code we fix, so the checks come off.
        .sanitize_c = .off,
    });

    mod.addIncludePath(b.path(llamazig.llamacpp.root ++ "/include"));
    mod.addIncludePath(b.path(llamazig.llamacpp.root ++ "/src"));
    mod.addIncludePath(b.path(llamazig.llamacpp.root ++ "/ggml/include"));
    mod.addIncludePath(b.path(llamazig.llamacpp.root ++ "/ggml/src"));

    var files: std.ArrayList([]const u8) = .empty;
    try files.appendSlice(b.allocator, &llama_ref_sources);

    // Configure is cached, and this listing is not something Zig can see on
    // its own: a model added or removed upstream must configure again.
    b.dependOnDirectoryMetadata(b.path(llamazig.llamacpp.root ++ "/src/models"));
    var dir = try b.root.openDir(b.graph.io, llamazig.llamacpp.root ++ "/src/models", .{ .iterate = true });
    defer dir.close(b.graph.io);
    var it = dir.iterate();
    while (try it.next(b.graph.io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".cpp")) continue;
        try files.append(b.allocator, b.fmt("src/models/{s}", .{entry.name}));
    }

    // src/CMakeLists.txt:55, configure_file(llama-version.h.in).
    mod.addConfigHeader(b.addConfigHeader(.{
        .style = .{ .cmake = b.path(llamazig.llamacpp.root ++ "/src/llama-version.h.in") },
        .include_path = "llama-version.h",
    }, .{ .LLAMA_VERSION = llamazig.upstream.version, .LLAMA_BUILD_COMMIT = llamazig.upstream.commit }));

    const common_defines = [_][]const u8{"-DGGML_USE_CPU"};
    const apple_defines = [_][]const u8{"-DGGML_USE_METAL"};

    mod.addCSourceFiles(.{
        .root = b.path(llamazig.llamacpp.root),
        .files = files.items,
        .flags = llamazig.llamacpp.flags(b, &.{ &llamazig.llamacpp.cxx_flags, &common_defines, if (llamazig.llamacpp.isApple(opts)) &apple_defines else &.{} }),
    });

    llamazig.llamacpp.addSdkPaths(b, mod, opts.sdk);
    if (opts.vulkan) |vk| for (vk.lib_dirs) |lib_dir| mod.addLibraryPath(.{ .cwd_relative = lib_dir });
    llamazig.llamacpp.addCudaLibraries(b, mod, opts.cuda);

    const obj = b.addObject(.{ .name = "llama-ref", .root_module = mod });
    obj.setLibCFile(opts.libc_file);
    return obj;
}

/// Gives every C and C++ source the gates compile `-fmacro-prefix-map`, so
/// `__FILE__` reads `llama.cpp/common/common.cpp` as when the reference was
/// built from the repository root: through the root package's builder a
/// source's path is absolute (`.../llama.zig/testing/../llama.cpp/...`), and
/// upstream prints `__FILE__` in its logs and aborts, which the gates compare.
/// Call it once the graph is complete.
///
/// Parameters:
/// - `top`: the sync's builder; its top-level steps are walked.
/// - `b`: the root package's builder, whose root is mapped away.
pub fn relativeSourcePaths(top: *std.Build, b: *std.Build) void {
    const root = b.root.joinString(top.allocator, "") catch @panic("OOM");
    const flag = top.fmt("-fmacro-prefix-map={s}/=", .{root});
    var steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
    var modules: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    var stack: std.ArrayList(*std.Build.Step) = .empty;
    for (top.top_level_steps.values()) |tls| stack.append(top.allocator, &tls.step) catch @panic("OOM");
    while (stack.pop()) |step| {
        if ((steps.getOrPut(top.allocator, step) catch @panic("OOM")).found_existing) continue;
        stack.appendSlice(top.allocator, step.dependencies.items) catch @panic("OOM");
        const compile = step.cast(std.Build.Step.Compile) orelse continue;
        var mods: std.ArrayList(*std.Build.Module) = .empty;
        mods.append(top.allocator, compile.root_module) catch @panic("OOM");
        while (mods.pop()) |m| {
            if ((modules.getOrPut(top.allocator, m) catch @panic("OOM")).found_existing) continue;
            mods.appendSlice(top.allocator, m.import_table.values()) catch @panic("OOM");
            for (m.link_objects.items) |lo| switch (lo) {
                .c_source_file => |c| c.flags = appendFlag(top, c.flags, flag),
                .c_source_files => |c| c.flags = appendFlag(top, c.flags, flag),
                else => {},
            };
        }
    }
}

fn appendFlag(b: *std.Build, flags: []const []const u8, flag: []const u8) []const []const u8 {
    const out = b.allocator.alloc([]const u8, flags.len + 1) catch @panic("OOM");
    @memcpy(out[0..flags.len], flags);
    out[flags.len] = flag;
    return out;
}
