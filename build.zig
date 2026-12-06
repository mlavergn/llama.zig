const std = @import("std");
const builtin = @import("builtin");

const zon = @import("build.zig.zon");
const llamacpp = @import("build/llamacpp.zig");
const tools_build = @import("build/tools.zig");
const mtmd_build = @import("build/mtmd.zig");
const server_http_build = @import("testing/build/server_http.zig");
const server_task_build = @import("build/server_task.zig");
const ui_build = @import("build/ui.zig");

const Git = struct {
    const Self = @This();

    /// Clones every missing cloneable dependency and exits 1; returns when none are missing.
    ///
    /// Parameters:
    /// - `b`: the build graph.
    ///
    /// Return: nothing when all are present; otherwise never.
    pub fn cloneDeps(b: *std.Build) if (Self.hasAllDeps()) void else noreturn {
        if (comptime Self.hasAllDeps()) return;
        const io = b.graph.io;
        var missing: usize = 0;
        var cloned: usize = 0;
        inline for (@typeInfo(@TypeOf(zon.dependencies)).@"struct".field_names) |name| {
            if (comptime Self.isCloneable(name) and !Self.isCloned(name)) {
                const dep = @field(zon.dependencies, name);
                const dest = b.root.joinString(b.allocator, dep.path) catch @panic("OOM");
                missing += 1;
                if (std.Io.Dir.cwd().access(io, dest, .{})) |_| {
                    std.log.err("{s} exists but is not a Zig package", .{dep.path});
                } else |err| switch (err) {
                    error.FileNotFound => if (Self.clone(io, dep.clone, dest)) {
                        cloned += 1;
                    } else |clone_err| {
                        std.log.err("git clone {s} {s} failed [{any}]", .{ dep.clone, dep.path, clone_err });
                    },
                    else => std.log.err("cannot check {s} [{any}]", .{ dep.path, err }),
                }
            }
        }
        if (cloned > 0) std.log.err("cloned {d} of {d} missing dependencies; re-run zig build", .{ cloned, missing });
        std.process.exit(1);
    }

    /// Reports whether every cloneable dependency is present.
    ///
    /// Return: `true` when none is missing.
    fn hasAllDeps() bool {
        inline for (@typeInfo(@TypeOf(zon.dependencies)).@"struct".field_names) |name| {
            if (Self.isCloneable(name) and !Self.isCloned(name)) return false;
        }
        return true;
    }

    /// Reports whether dependency `name` was present when the build runner was compiled.
    ///
    /// Parameters:
    /// - `name`: the dependency's field name in `build.zig.zon`.
    ///
    /// Return: `true` when present, or when this package is not the root.
    fn isCloned(comptime name: []const u8) bool {
        const deps = @import("root").dependencies;
        for (deps.root_deps) |dep| {
            if (std.mem.eql(u8, dep[0], name)) return @hasDecl(@field(deps.packages, dep[1]), "build_zig");
        }
        return true;
    }

    /// Reports whether dependency `name` declares both a `.path` and a `.clone`.
    ///
    /// Parameters:
    /// - `name`: the dependency's field name in `build.zig.zon`.
    ///
    /// Return: `true` when both fields are present.
    fn isCloneable(comptime name: []const u8) bool {
        const Dep = @TypeOf(@field(zon.dependencies, name));
        return @hasField(Dep, "path") and @hasField(Dep, "clone");
    }

    /// Clones the repository at `url` into `dest`.
    ///
    /// Parameters:
    /// - `io`: IO the `git` child is spawned on.
    /// - `url`: the repository to clone.
    /// - `dest`: the directory to clone into.
    ///
    /// Return: nothing on success; `error.GitCloneFailed` when `git` fails.
    fn clone(io: std.Io, url: []const u8, dest: []const u8) !void {
        var child = try std.process.spawn(io, .{ .argv = &.{ "git", "clone", url, dest } });
        switch (try child.wait(io)) {
            .exited => |code| if (code != 0) return error.GitCloneFailed,
            else => return error.GitCloneFailed,
        }
    }
};

const Xcode = struct {
    const Self = @This();
    allocator: std.mem.Allocator,
    io: std.Io,
    target: std.Target,
    sdk: []const u8,

    /// Constructs an `Xcode` handle ready to resolve the macOS SDK.
    ///
    /// Bundles the allocator and IO the SDK lookup needs so callers pass a
    /// single value rather than threading both through `resolve`. The returned
    /// handle is inert until `resolve` runs; its target and SDK path are unset
    /// and must not be read before then.
    ///
    /// Parameters:
    /// - `allocator`: allocator used by the later SDK resolution; must outlive the handle.
    /// - `io`: IO interface used to query the host system during resolution.
    ///
    /// Return: an initialized `Xcode` handle; the error union is reserved for
    /// the lifecycle convention and yields no error today.
    pub fn init(allocator: std.mem.Allocator, io: std.Io) !Self {
        return Self{
            .allocator = allocator,
            .io = io,
            // SAFETY: populated by resolve() before either field is read.
            .target = undefined,
            // SAFETY: populated by resolve() before either field is read.
            .sdk = undefined,
        };
    }

    /// Resolves the Apple SDK for the build target and populates the handle.
    ///
    /// Runs during the build on macOS so the library and CLI can be given the
    /// framework search path they need to link against system frameworks.
    /// An Apple target gets its own SDK -- macOS, or the iOS, tvOS or visionOS
    /// device or simulator SDK -- which is what lets `xcframework/` build its
    /// slices. Only an Apple target is resolved: `appleSdk` gives any other
    /// none.
    /// Must be called exactly once after `init` and before `target` or `sdk`
    /// are read; on success both fields are valid for the handle's lifetime.
    ///
    /// Zig 0.17 reuses a configured build graph until something it was told
    /// about changes, and the SDK lookup is not something it can see. The
    /// SDK's path carries its version (`MacOSX27.0.sdk`), so its
    /// `SDKSettings.json` is made a configure input: an Xcode update removes
    /// the path, and the next build configures again.
    ///
    /// Parameters:
    /// - `self`: the handle to populate; mutated in place.
    /// - `b`: the build graph, which records the SDK as a configure input.
    /// - `target`: the build target, an Apple OS; selects which SDK.
    ///
    /// Return: nothing on success; returns `error.FailedToResolveSDK` when no
    /// SDK can be located.
    pub fn resolve(self: *Self, b: *std.Build, target: std.Target) !void {
        self.target = target;
        self.sdk = std.zig.system.darwin.getSdk(
            self.allocator,
            self.io,
            &self.target,
        ) orelse return error.FailedToResolveSDK;
        b.dependOnFileMetadata(b.graph.cwdRelativePath(b.pathJoin(&.{ self.sdk, "SDKSettings.json" })));
    }
};

/// The Apple SDK to search for frameworks and libraries.
///
/// Only a macOS host building for an Apple OS has one: a Windows or Linux
/// target must not link against the macOS SDK's frameworks and libraries.
///
/// Parameters:
/// - `b`: the build graph, which records the SDK as a configure input.
/// - `target`: the build target.
///
/// Return: the SDK root, owned by `b`, or null; propagates
/// `Xcode.resolve`'s errors.
fn appleSdk(b: *std.Build, target: std.Target) !?[]const u8 {
    if (builtin.os.tag != .macos or !target.os.tag.isDarwin()) return null;
    var xcode = try Xcode.init(b.allocator, b.graph.io);
    try xcode.resolve(b, target);
    return xcode.sdk;
}

/// The target the port builds for: `requested`, with an x86_64 CPU below
/// `x86_64_v3` raised to it. x86 below v3 is out of scope (the AVX2-with-FMA
/// arms are the only x86 ones ported), so a host that links the port at the
/// x86_64 baseline, as a consumer's `-Dtarget=x86_64-windows` does, gets the
/// v3 port instead of a compile error. Zig takes the CPU per module, so the
/// host's own modules, and `zigjinja`, stay at what it asked for.
///
/// Parameters:
/// - `b`: the build graph, which resolves the raised query.
/// - `requested`: the target `-Dtarget` and `-Dcpu` gave.
///
/// Return: `requested`, or the same target at `x86_64_v3`.
fn portTarget(b: *std.Build, requested: std.Build.ResolvedTarget) std.Build.ResolvedTarget {
    const cpu = requested.result.cpu;
    if (cpu.arch != .x86_64 or cpu.hasAll(.x86, &.{ .avx2, .fma, .f16c, .bmi2 })) return requested;
    var query = requested.query;
    query.cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 };
    return b.resolveTargetQuery(query);
}

const Config = struct {
    name: []const u8,
    mod_name: []const u8,
    cli_name: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    module_source_file: std.Build.LazyPath,
    cli_source_file: std.Build.LazyPath,
    version: std.SemanticVersion,
};

/// Declares the build graph for the llamazig library, CLI, tests, and docs.
///
/// Serves as the entry point the Zig build runner invokes to wire up every
/// build step consumers rely on — `lib`, `cli`, `run`, `test`, and `docs` —
/// plus the standard target, optimize, and test-filter options. On macOS it
/// adds the resolved SDK framework path so linking succeeds. Called once per
/// build invocation.
///
/// Parameters:
/// - `b`: the build graph the steps and options are registered on.
///
/// Return: nothing on success; propagates errors from option parsing, version
/// parsing, and macOS SDK resolution.
/// Resolves the `-Dcuda`, `-Dcuda-toolkit` and `-Dcuda-arch` options.
///
/// CUDA defaults to on for a Linux target when `<toolkit>/bin/nvcc` exists,
/// so a plain `zig build cli` on a CUDA machine uses the GPU; `-Dcuda=false`
/// turns it off. The architecture defaults to what `nvidia-smi` reports for
/// the first GPU, with a Blackwell `12X` rewritten to `12Xa` exactly as
/// upstream's CMake does (ggml/src/ggml-cuda/CMakeLists.txt).
///
/// Parameters:
/// - `b`: the build graph the options are registered on.
/// - `target`: the resolved target; CUDA is only defaulted on for Linux.
///
/// Return: the toolkit and architecture, or null when CUDA is off.
fn cudaOptions(b: *std.Build, target: std.Build.ResolvedTarget) ?llamacpp.Cuda {
    const toolkit = b.option([]const u8, "cuda-toolkit", "CUDA toolkit root (default /usr/local/cuda)") orelse "/usr/local/cuda";
    const nvcc = b.pathJoin(&.{ toolkit, "bin", "nvcc" });
    const found = if (std.Io.Dir.accessAbsolute(b.graph.io, nvcc, .{})) true else |_| false;
    const default_on = target.result.os.tag == .linux and found;
    const enabled = b.option(bool, "cuda", "Build the CUDA backend (default: on for Linux when nvcc is found)") orelse default_on;
    if (!enabled) return null;

    const arch = b.option([]const u8, "cuda-arch", "GPU architecture to compile for, e.g. 121a (default: from nvidia-smi)") orelse detect: {
        var code: u8 = 0;
        const out = b.runAllowFail(&.{ "nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader" }, &code, .ignore) catch
            std.debug.panic("-Dcuda: nvidia-smi found no GPU; pass -Dcuda-arch=<e.g. 121a>", .{});
        const line = std.mem.trim(u8, std.mem.sliceTo(out, '\n'), " \r\t");
        var digits: std.ArrayList(u8) = .empty;
        for (line) |ch| if (ch != '.') digits.append(b.allocator, ch) catch @panic("OOM");
        // 12X is forward-compatible, 12Xa is not, and the FP4 tensor-core
        // instructions need 12Xa.
        if (digits.items.len == 3 and std.mem.startsWith(u8, digits.items, "12")) digits.append(b.allocator, 'a') catch @panic("OOM");
        break :detect digits.items;
    };
    // nvcc compiles host code with the system g++; ask it where its runtime is.
    const libstdcxx = std.mem.trim(u8, b.run(&.{ "g++", "-print-file-name=libstdc++.so" }), " \r\n\t");
    const libgcc_s = std.mem.trim(u8, b.run(&.{ "g++", "-print-file-name=libgcc_s.so.1" }), " \r\n\t");
    // The swap: the Zig host layer is the CUDA
    // backend. `-Dcuda-port=false` builds upstream's instead, which only the
    // gates want -- `testing/scripts/cuda-node-diff` diffs the two.
    const port = b.option(bool, "cuda-port", "Use the Zig CUDA host layer (default: true; false builds upstream's, for the gates)") orelse true;
    // Upstream's `GGML_CUDA_FA_QUANTS`. "all" is every K/V pair
    // (`GGML_CUDA_FA_ALL_QUANTS`); a shorter list is how the
    // f16 fallback of a K/V pair with no vector instance gets gated.
    const fa_quants = b.option([]const u8, "cuda-fa-quants", "FlashAttention K-V type combinations to compile, \"all\" or e.g. \"q8_0-q8_0;q8_0-q4_0\" (default: all)") orelse "all";
    return .{ .toolkit = toolkit, .arch = arch, .libstdcxx = libstdcxx, .libgcc_s = libgcc_s, .port = port, .fa_quants = fa_quants };
}

/// Resolves `-Dblas`: ggml's BLAS backend over Apple's Accelerate.
///
/// Off unless `-Dblas`, and Apple only: every other
/// BLAS is a vendor library the library may not gain, while Accelerate is
/// already linked on every Darwin target. The port is the default;
/// `-Dblas-port=false` builds upstream's `ggml-blas.cpp` instead, for the
/// gates.
///
/// Parameters:
/// - `b`: the build graph, which owns the options.
/// - `target`: the target being built, which must be Darwin.
///
/// Return: the selection, or null when BLAS is off.
fn blasOptions(b: *std.Build, target: std.Build.ResolvedTarget) ?llamacpp.Blas {
    const enabled = b.option(bool, "blas", "Build ggml's BLAS backend over Apple's Accelerate (Apple targets only)") orelse false;
    const port = b.option(bool, "blas-port", "Use the Zig BLAS backend (default: true; false builds upstream's, for the gates)") orelse true;
    if (!enabled) return null;
    if (!target.result.os.tag.isDarwin()) {
        std.debug.panic("-Dblas: the BLAS backend is built over Apple's Accelerate only; any other BLAS is an external library", .{});
    }
    return .{ .port = port };
}

/// Resolves the `-Dvulkan` options and asks `glslc` which shader extensions
/// it accepts, as `ggml-vulkan/CMakeLists.txt:34-57` and `llama.cpp.zmake`'s
/// `configureVulkan` do.
///
/// Off unless `-Dvulkan`. The toolchain defaults to the pinned one in
/// `.tools/vulkan/` (`testing/scripts/vk-toolchain`) where it
/// exists, else `glslc` on PATH and `/usr/include`: which `glslc` and which
/// headers decide which C++ compiles, so the gates pass the same ones to both
/// sides. A probe counts as supported unless `glslc`'s diagnostics say
/// `extension not supported: <name>`, CMake's rule, so `glslc` must be shown
/// to run first -- otherwise a missing one passes every probe.
///
/// Parameters:
/// - `b`: the build graph the options are registered on.
///
/// Return: the toolchain, or null when Vulkan is off.
fn vulkanOptions(b: *std.Build) ?llamacpp.Vulkan {
    const enabled = b.option(bool, "vulkan", "Build ggml's Vulkan backend (needs glslc, the Vulkan headers and libvulkan; `make vk-toolchain`)") orelse false;
    const glslc_opt = b.option([]const u8, "glslc", "The glslc to compile the Vulkan shaders with (default: .tools/vulkan/bin/glslc, else PATH)");
    const include_opt = b.option([]const []const u8, "vulkan-include", "Directories holding vulkan/ and spirv/ (default: .tools/vulkan/include, else /usr/include)");
    const lib_opt = b.option([]const []const u8, "vulkan-lib", "Extra directories to find libvulkan in (default: .tools/vulkan/lib)");
    // The swap: the Zig host layer is the
    // Vulkan backend. `-Dvulkan-port=false` builds upstream's
    // `ggml-vulkan.cpp` instead, which only the gates want --
    // `testing/scripts/vk-node-diff` and `testing/scripts/vk-parity-cli` diff the two.
    const port = b.option(bool, "vulkan-port", "Use the Zig Vulkan host layer (default: true; false builds upstream's, for the gates)") orelse true;
    if (!enabled) return null;

    const tools = b.root.joinString(b.allocator, ".tools/vulkan") catch @panic("OOM");
    const have_tools = if (std.Io.Dir.accessAbsolute(b.graph.io, b.pathJoin(&.{ tools, "bin", "glslc" }), .{})) true else |_| false;
    const glslc = glslc_opt orelse if (have_tools)
        b.pathJoin(&.{ tools, "bin", "glslc" })
    else
        b.findProgram(.{ .names = &.{"glslc"} }) orelse std.debug.panic("-Dvulkan needs glslc: run `make vk-toolchain` or pass -Dglslc=<path>", .{});
    const include_dirs: []const []const u8 = include_opt orelse if (have_tools)
        b.allocator.dupe([]const u8, &.{b.pathJoin(&.{ tools, "include" })}) catch @panic("OOM")
    else
        &[_][]const u8{"/usr/include"};
    const lib_dirs: []const []const u8 = lib_opt orelse if (have_tools)
        b.allocator.dupe([]const u8, &.{b.pathJoin(&.{ tools, "lib" })}) catch @panic("OOM")
    else
        &[_][]const u8{};

    var code: u8 = 0;
    _ = b.runAllowFail(&.{ glslc, "--version" }, &code, .ignore) catch
        std.debug.panic("-Dvulkan: {s} does not run", .{glslc});

    const probes = [_][3][]const u8{
        .{ "GL_KHR_cooperative_matrix", "coopmat.comp", "GGML_VULKAN_COOPMAT_GLSLC_SUPPORT" },
        .{ "GL_NV_cooperative_matrix2", "coopmat2.comp", "GGML_VULKAN_COOPMAT2_GLSLC_SUPPORT" },
        .{ "GL_NV_cooperative_matrix_decode_vector", "coopmat2_decode_vector.comp", "GGML_VULKAN_COOPMAT2_DECODE_VECTOR_GLSLC_SUPPORT" },
        .{ "GL_EXT_integer_dot_product", "integer_dot.comp", "GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT" },
        .{ "GL_EXT_bfloat16", "bfloat16.comp", "GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT" },
        .{ "GL_EXT_float_e2m1", "float_e2m1.comp", "GGML_VULKAN_FLOAT_E2M1_GLSLC_SUPPORT" },
        .{ "GL_EXT_float_e4m3", "float_e4m3.comp", "GGML_VULKAN_FLOAT_E4M3_GLSLC_SUPPORT" },
    };
    var features: std.ArrayList([]const u8) = .empty;
    for (probes) |probe| {
        const rel = b.fmt("llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/feature-tests/{s}", .{probe[1]});
        // glslc reports a refusal on stderr and exits non-zero, so the shell
        // folds both into a successful stdout.
        const out = b.run(&.{
            "sh",                                                                                       "-c",
            "\"$0\" -o - -fshader-stage=compute --target-env=vulkan1.3 \"$1\" 2>&1 >/dev/null; exit 0", glslc,
            b.root.joinString(b.allocator, rel) catch @panic("OOM"),
        });
        if (std.mem.indexOf(u8, out, b.fmt("extension not supported: {s}", .{probe[0]})) == null) {
            features.append(b.allocator, b.fmt("-D{s}", .{probe[2]})) catch @panic("OOM");
        }
    }
    return .{ .glslc = glslc, .include_dirs = include_dirs, .lib_dirs = lib_dirs, .features = features.items, .port = port };
}

pub fn build(b: *std.Build) !void {
    // Pre-flight: ensure any local dependencies are cloned
    Git.cloneDeps(b);

    // Zig 0.17 recognises the M5 as `apple_m5`, with i8mm and SME, where
    // 0.16 fell back to the macOS baseline (`apple_m1`). The ported ARM
    // kernels are the non-i8mm arms only -- see `has_matmul_int8` in
    // src/ggml/cpu/traits.zig -- so the default stays at the baseline the
    // port was built and gated on. `-Dcpu` overrides it.
    const requested_target = b.standardTargetOptions(.{ .default_target = .{ .cpu_model = .baseline } });

    // Build config
    const cfg = Config{
        .name = @tagName(zon.name),
        .mod_name = @tagName(zon.name),
        .cli_name = "llama-cli",
        .target = portTarget(b, requested_target),
        .optimize = b.standardOptimizeOption(.{}),
        .module_source_file = b.path("src/module.zig"),
        .cli_source_file = b.path("cli/main.zig"),
        .version = try std.SemanticVersion.parse(zon.version),
    };

    // Build options
    const options = b.addOptions();

    const test_filter = b.option([]const u8, "test-filter", "Run unit tests that match filter") orelse "";
    options.addOption([]const u8, "test_filter", test_filter);

    // `addTest` takes a list, and an empty string would match nothing rather
    // than everything, so an unset option has to become an empty list.
    const test_filters: []const []const u8 =
        if (test_filter.len == 0) &.{} else &.{test_filter};

    // -------------------------------------------------------------------------
    // Module

    const module = b.addModule(cfg.name, .{
        .root_source_file = cfg.module_source_file,
        .target = cfg.target,
        .optimize = cfg.optimize,
    });
    module.addOptions("config", options);
    module.addIncludePath(b.path("src"));

    // -------------------------------------------------------------------------
    // Lib

    const lib = b.addLibrary(.{ .name = cfg.name, .root_module = module, .linkage = .static });
    lib.root_module.addOptions("config", options);
    lib.root_module.addIncludePath(b.path("src"));

    llamacpp.addSdkPaths(b, lib.root_module, try appleSdk(b, cfg.target.result));

    const lib_install = b.addInstallArtifact(lib, .{});
    const lib_step = b.step("lib", "Build static library");
    lib_step.dependOn(&lib_install.step);

    // -------------------------------------------------------------------------
    // llama.cpp reference build
    //
    // Builds the vendored tree with the Zig toolchain, replacing its CMake.
    // These are reference artifacts, not the port: nothing under `llama.cpp/`
    // is modified, and the sources compile exactly as upstream ships them.

    const sdk = try appleSdk(b, cfg.target.result);

    // A named Apple `-Dtarget` -- every `xcframework/` slice -- is a cross-compile
    // to Zig and needs the SDK described to it. A native build does not, and
    // gets nothing new. See `llamacpp.writeAppleLibcFile`.
    const libc_file: ?std.Build.LazyPath =
        if (sdk != null and cfg.target.result.os.tag.isDarwin() and !cfg.target.query.isNative())
            llamacpp.writeAppleLibcFile(b, sdk.?)
        else
            null;

    const cuda = cudaOptions(b, cfg.target);
    const vulkan = vulkanOptions(b);
    const blas = blasOptions(b, cfg.target);
    const reference = try llamacpp.add(b, .{
        .target = cfg.target,
        .optimize = cfg.optimize,
        .sdk = sdk,
        .libc_file = libc_file,
        .cuda = cuda,
        .vulkan = vulkan,
        .blas = blas,
    });

    const ggml_install = b.addInstallArtifact(reference.ggml, .{});
    const llama_install = b.addInstallArtifact(reference.llama, .{});
    const llama_ref_install = b.addInstallArtifact(reference.llama_ref, .{});

    // ggml's unit tests, rooted at src/ggml/module.zig with the C-free
    // configuration (no Metal, CUDA, Vulkan or BLAS).
    const ported_tests = b.addTest(.{
        .root_module = llamacpp.portedTestModule(b, .{
            .target = cfg.target,
            .optimize = cfg.optimize,
            .sdk = sdk,
        }),
        .use_llvm = true,
        .filters = test_filters,
    });
    const ported_tests_run = b.addRunArtifact(ported_tests);
    ported_tests_run.has_side_effects = true;

    // ggml's goldens (testing/golden/): the bits the C reference computes for
    // kernels no other gate reaches, held against the port imported as the
    // module `ggml`.
    const golden_mod = b.createModule(.{
        .root_source_file = b.path("testing/golden/module.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
    });
    golden_mod.addImport("ggml", ported_tests.root_module);
    const golden_tests = b.addTest(.{
        .root_module = golden_mod,
        .use_llvm = true,
        .filters = test_filters,
    });
    const golden_tests_run = b.addRunArtifact(golden_tests);
    golden_tests_run.has_side_effects = true;

    const ported_step = b.step("test-port", "Run ggml's unit tests and goldens");
    ported_step.dependOn(&ported_tests_run.step);
    ported_step.dependOn(&golden_tests_run.step);

    // The ported libllama's unit tests. They compile with the library's own
    // module -- rooted at src/llama/module.zig, with the C++ that is still
    // C++ -- because the ported sampler calls into it through llama.h.
    const llama_tests = b.addTest(.{
        .root_module = reference.llama.root_module,
        .filters = test_filters,
    });
    const llama_tests_run = b.addRunArtifact(llama_tests);
    llama_tests_run.has_side_effects = true;
    const llama_tests_step = b.step("test-llama", "Test the ported libllama");
    llama_tests_step.dependOn(&llama_tests_run.step);

    // The ported Zig on its own, so verification can reach it before ggml.c is
    // swapped in. See build/llamacpp.zig.
    const ported_lib = llamacpp.addPortedGgml(b, .{
        .target = cfg.target,
        .optimize = cfg.optimize,
        .sdk = sdk,
    });
    const ported_lib_step = b.step("ported-lib", "Build a library from the ported Zig alone");
    ported_lib_step.dependOn(&b.addInstallArtifact(ported_lib, .{}).step);

    // Upstream's CUDA backend with its C exports renamed `ref_*`, for the
    // in-process gates that run it beside the port. See `addCudaRef`.
    if (cuda) |cu| if (cu.port) {
        const cuda_ref = try llamacpp.addCudaRef(b, .{ .target = cfg.target, .optimize = cfg.optimize, .cuda = cuda });
        const cuda_ref_step = b.step("cuda-ref", "Build upstream's CUDA backend with renamed exports");
        cuda_ref_step.dependOn(&b.addInstallArtifact(cuda_ref, .{}).step);
    };

    // Upstream's Vulkan backend with its C exports renamed `ref_*`, for the
    // in-process gates. See `addVulkanRef`.
    if (vulkan != null) {
        const vk_ref = try llamacpp.addVulkanRef(b, .{ .target = cfg.target, .optimize = cfg.optimize, .vulkan = vulkan });
        const vk_ref_step = b.step("vk-ref", "Build upstream's Vulkan backend with renamed exports");
        vk_ref_step.dependOn(&b.addInstallArtifact(vk_ref, .{}).step);

        // The push-constant layout check: compiling it is the check.
        const vk_push = try llamacpp.addVulkanPushLayout(b, .{ .target = cfg.target, .optimize = cfg.optimize, .vulkan = vulkan });
        const vk_push_step = b.step("vk-push-layout", "Check src/ggml/vulkan/push.zig against ggml-vulkan.cpp's structs");
        vk_push_step.dependOn(&vk_push.step);
    }

    const reference_step = b.step("reference", "Build the llama.cpp reference libraries");
    reference_step.dependOn(&ggml_install.step);
    reference_step.dependOn(&llama_install.step);
    reference_step.dependOn(&llama_ref_install.step);

    // End-to-end check: load a model through libllama's C ABI and generate.
    // Compiling and linking says nothing about whether inference works, and
    // the Metal path in particular can only be proven by running it.

    // `llama.h`, translated once for the CLI and the smoke harness. Zig 0.17
    // has no `@cImport`; see `cli/c_import.h`.
    const llama_h = b.addTranslateC(.{
        .root_source_file = b.path("cli/c_import.h"),
        .target = cfg.target,
        .optimize = cfg.optimize,
    });
    llama_h.addIncludePath(b.path("llama.cpp/include"));
    llama_h.addIncludePath(b.path("llama.cpp/ggml/include"));
    const llama_h_module = llama_h.createModule();

    const smoke_module = b.createModule(.{
        .root_source_file = b.path("testing/harness/smoke.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .link_libc = true,
    });
    smoke_module.addImport("llama_h", llama_h_module);
    smoke_module.linkLibrary(reference.llama);
    smoke_module.linkLibrary(reference.ggml);
    llamacpp.addSdkPaths(b, smoke_module, sdk);
    llamacpp.addCudaLibraries(b, smoke_module, cuda);
    llamacpp.addVulkanLibraries(b, smoke_module, vulkan);

    const smoke = b.addExecutable(.{ .name = "smoke", .root_module = smoke_module });

    const smoke_run = b.addRunArtifact(smoke);
    smoke_run.has_side_effects = true;
    smoke_run.addPassthruArgs();

    const smoke_step = b.step("smoke", "Run inference against the reference build");
    smoke_step.dependOn(&smoke_run.step);

    // -------------------------------------------------------------------------
    // CLI
    //
    // Declared after the reference build because it links against it. The CLI
    // is our own Zig binary talking to libllama's C ABI, not upstream's
    // `llama-cli` relinked. As `ggml.c` and then
    // llama's own sources are ported, the library underneath changes and this
    // does not.

    // Chat templates are Jinja, so the CLI takes the project's one permitted
    // dependency. `b.dependency` runs its `build.zig`, which is what declares
    // the module.
    // Requested at the host's own target, not `portTarget`'s: a host that
    // also takes zigjinja (zigagent, through zigplan) then shares one copy.
    const jinja_module = b.dependency("zigjinja", .{
        .target = requested_target,
        .optimize = cfg.optimize,
    }).module("zigjinja");

    const cli_module = b.createModule(.{
        .root_source_file = cfg.cli_source_file,
        .target = cfg.target,
        .optimize = cfg.optimize,
        .link_libc = true,
    });
    cli_module.addOptions("config", options);
    // The one permitted dependency, and only here: chat templates are Jinja,
    // and `libllamazig` must stay dependency-free.
    cli_module.addImport("zigjinja", jinja_module);
    // libllama's own module, compiled into the CLI rather than linked as
    // `libllama.a`: `cli/fit.zig` ports `common/fit.cpp`, which reads
    // libllama's internal `llama-ext.h`, and calls `api/` as Zig. One
    // compilation, so the `llama.h` calls and the Zig ones reach the same
    // code; the module links `libggml` itself.
    cli_module.addImport("llama", reference.llama.root_module);
    cli_module.addImport("stdlib", llamacpp.stdlibOf(reference.llama.root_module));
    // The chat stack, which the conversation loop renders and parses
    // through (`cli/conversation.zig`). `cli/common_chat/` and `cli/peg/`
    // import `json` by name, and `cli/fit.zig` already compiles `cli/json/`
    // by a relative import, so `fit.zig` is a module of its own here, as the
    // tools have it, and `json` re-exports its `cli/json/`
    // (`cli/json_module.zig` says why).
    const cli_fit_module = b.createModule(.{
        .root_source_file = b.path("cli/fit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .link_libc = true,
    });
    cli_fit_module.addImport("llama", reference.llama.root_module);
    cli_fit_module.addImport("stdlib", llamacpp.stdlibOf(reference.llama.root_module));
    const cli_json_module = b.createModule(.{ .root_source_file = b.path("cli/json_module.zig"), .target = cfg.target, .optimize = cfg.optimize, .link_libc = true });
    cli_json_module.addImport("cli_fit", cli_fit_module);
    cli_json_module.addImport("stdlib", llamacpp.stdlibOf(reference.llama.root_module));
    const cli_peg_module = b.createModule(.{ .root_source_file = b.path("cli/peg/module.zig"), .target = cfg.target, .optimize = cfg.optimize, .link_libc = true });
    cli_peg_module.addImport("json", cli_json_module);
    cli_peg_module.addImport("llama", reference.llama.root_module);
    cli_peg_module.addImport("stdlib", llamacpp.stdlibOf(reference.llama.root_module));
    const cli_chat_module = b.createModule(.{ .root_source_file = b.path("cli/common_chat/module.zig"), .target = cfg.target, .optimize = cfg.optimize, .link_libc = true });
    cli_chat_module.addImport("json", cli_json_module);
    cli_chat_module.addImport("peg", cli_peg_module);
    cli_chat_module.addImport("llama", reference.llama.root_module);
    cli_chat_module.addImport("stdlib", llamacpp.stdlibOf(reference.llama.root_module));
    cli_chat_module.addImport("zigjinja", jinja_module);
    for ([_]*std.Build.Module{cli_module}) |m| {
        m.addImport("cli_fit", cli_fit_module);
        m.addImport("json", cli_json_module);
        m.addImport("peg", cli_peg_module);
        m.addImport("common_chat", cli_chat_module);
    }
    llamacpp.addSdkPaths(b, cli_module, sdk);
    llamacpp.addLibgcc(b, cli_module);
    llamacpp.addCudaLibraries(b, cli_module, cuda);
    llamacpp.addVulkanLibraries(b, cli_module, vulkan);

    // upstream embeds `common/win-app.manifest` (the UTF-8 active code page
    // and long paths) in every executable under `tools/`, `llama-cli`
    // included (cmake/win-app.cmake); Zig ignores it off
    // Windows.
    const cli = b.addExecutable(.{
        .name = cfg.cli_name,
        .root_module = cli_module,
        .win32_manifest = b.path("llama.cpp/common/win-app.manifest"),
    });
    b.installArtifact(cli);

    const cli_install = b.addInstallArtifact(cli, .{});
    const cli_step = b.step("cli", "Build the CLI app");
    cli_step.dependOn(&cli_install.step);

    // -------------------------------------------------------------------------
    // Run

    const cli_run = b.addRunArtifact(cli);

    // Run step depends on the install step to run from the installation directory
    cli_run.step.dependOn(b.getInstallStep());

    // Support arguments like: `zig build run -- argA argB`
    cli_run.addPassthruArgs();

    const run_step = b.step("run", "Run the CLI app");
    run_step.dependOn(&cli_run.step);

    // -------------------------------------------------------------------------
    // Upstream's other tools: our ports, `zig build
    // tools`, and upstream's own over libllama-ref, `zig build tools-ref`.

    // Upstream's libmtmd, the reference for every libmtmd gate.
    const mtmd_ref = tools_build.addMtmdRef(b, .{ .target = cfg.target, .optimize = cfg.optimize, .sdk = sdk });

    // The web UI both llama-servers embed under -Dui (build/ui.zig).
    const ui = try ui_build.add(b);

    const exports = try tools_build.add(b, .{
        .target = cfg.target,
        .optimize = cfg.optimize,
        .sdk = sdk,
        .config = options,
        .reference = reference,
        .cuda = cuda,
        .mtmd_ref = mtmd_ref,
        .jinja = jinja_module,
        .ui = ui,
    });

    // The http-diff harnesses (testing/build/server_http.zig).
    server_http_build.add(b, .{ .target = cfg.target, .optimize = cfg.optimize, .sdk = sdk, .reference = reference, .mtmd_ref = mtmd_ref, .cuda = cuda, .ui = ui });
    // The server's data layer, its tests and the
    // server-task-diff harness (build/server_task.zig).
    server_task_build.add(b, .{ .target = cfg.target, .optimize = cfg.optimize, .sdk = sdk, .reference = reference, .cuda = cuda, .jinja = jinja_module });

    // -------------------------------------------------------------------------
    // Exported modules
    //
    // For a package that takes llama.zig as a dependency and runs inference
    // in-process (zigllm): libllama's module, which links `libggml` itself;
    // `llama.h` translated, the same translation `llama-server-core`'s
    // `tools_common.c` is (two would give incompatible `*llama_model`); and
    // `llama-server-core`, the server minus its HTTP front
    // (`tools/server/core.zig`).
    b.modules.put(b.graph.arena, "llama", reference.llama.root_module) catch @panic("OOM");
    b.modules.put(b.graph.arena, "llama_h", exports.llama_h) catch @panic("OOM");
    b.modules.put(b.graph.arena, "llama-server-core", exports.server_core) catch @panic("OOM");

    // llama-server-core's tests (testing/harness/server_core_test.zig): the entry
    // points a consumer calls, compiled, and a completion on a tiny model,
    // run in-process. They import the exports by name, as a consumer does,
    // so a renamed or dropped export fails here. For a target the host
    // cannot run (-Dtarget=x86_64-windows-gnu) they are compiled only.
    const core_test = b.createModule(.{
        .root_source_file = b.path("testing/harness/server_core_test.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .link_libc = true,
    });
    for ([_][2][]const u8{ .{ "llama_server", "llama-server-core" }, .{ "llama_h", "llama_h" } }) |imp| {
        core_test.addImport(imp[0], b.modules.get(imp[1]) orelse std.debug.panic("test-server-core: no exported module '{s}'", .{imp[1]}));
    }
    const core_run = b.addRunArtifact(b.addTest(.{ .root_module = core_test }));
    core_run.skip_foreign_checks = true;
    const core_test_step = b.step("test-server-core", "Run llama-server-core's tests (testing/harness/server_core_test.zig): its API compiled, a completion run in-process; compile only for a foreign -Dtarget");
    core_test_step.dependOn(&core_run.step);

    const mtmd_module = mtmd_build.add(b, .{
        .target = cfg.target,
        .optimize = cfg.optimize,
        .sdk = sdk,
        .reference = reference,
        .cuda = cuda,
    }, mtmd_ref);

    // One slice of `xcframework/`'s `llama.framework`, the drop-in for
    // upstream's `build-xcframework.sh`: `libggml.a` with the BLAS backend
    // upstream's Apple build turns on, and `libmtmd.a` -- libmtmd's port,
    // which imports libllama's module and so carries libllama, rooted at
    // `xcframework/framework.zig` so both `lib.zig`s export. The two are the
    // whole framework; `libllama.a` beside them would define every `llama_*`
    // twice.
    const framework_module = b.createModule(.{
        .root_source_file = b.path("xcframework/framework.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .link_libc = true,
    });
    framework_module.addImport("mtmd", mtmd_module);
    framework_module.addImport("llama", reference.llama.root_module);
    const mtmd_lib = b.addLibrary(.{ .name = "mtmd", .root_module = framework_module, .linkage = .static });
    mtmd_lib.setLibCFile(libc_file);
    const xcframework_step = b.step("xcframework", "Build one slice of xcframework/'s llama.framework (libggml, libmtmd) for -Dtarget; needs -Dblas");
    if (blas == null) xcframework_step.dependOn(&b.addFail("xcframework: upstream's Apple framework has the BLAS backend; pass -Dblas").step);
    xcframework_step.dependOn(&ggml_install.step);
    xcframework_step.dependOn(&b.addInstallArtifact(mtmd_lib, .{}).step);

    // -------------------------------------------------------------------------
    // Tests

    const tests = b.addTest(.{
        .root_module = module,
        .filters = test_filters,
    });

    const tests_run = b.addRunArtifact(tests);
    // force tests to run on every test run
    tests_run.has_side_effects = true;

    const tests_step = b.step("test", "Run unit tests");
    tests_step.dependOn(&tests_run.step);

    // `stdlib/`, the platform layer every module shares, is a module of its
    // own, so its tests are a compile step too.
    const stdlib_tests = b.addTest(.{
        .root_module = llamacpp.stdlibModule(b, cfg.target, cfg.optimize),
        .filters = test_filters,
    });
    const stdlib_tests_run = b.addRunArtifact(stdlib_tests);
    stdlib_tests_run.has_side_effects = true;
    tests_step.dependOn(&stdlib_tests_run.step);

    // The CLI is its own module, so its tests need their own compile step.
    const cli_tests_module = b.createModule(.{
        .root_source_file = b.path("cli/module.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .link_libc = true,
    });
    cli_tests_module.addOptions("config", options);
    cli_tests_module.addImport("zigjinja", jinja_module);
    cli_tests_module.addImport("llama", reference.llama.root_module);
    cli_tests_module.addImport("stdlib", llamacpp.stdlibOf(reference.llama.root_module));
    cli_tests_module.addImport("cli_fit", cli_fit_module);
    cli_tests_module.addImport("json", cli_json_module);
    cli_tests_module.addImport("peg", cli_peg_module);
    cli_tests_module.addImport("common_chat", cli_chat_module);
    llamacpp.addSdkPaths(b, cli_tests_module, sdk);
    llamacpp.addCudaLibraries(b, cli_tests_module, cuda);
    llamacpp.addVulkanLibraries(b, cli_tests_module, vulkan);

    const cli_tests = b.addTest(.{
        .root_module = cli_tests_module,
        .filters = test_filters,
    });

    const cli_tests_run = b.addRunArtifact(cli_tests);
    cli_tests_run.has_side_effects = true;
    tests_step.dependOn(&cli_tests_run.step);

    // `cli/fit.zig` and the `cli/json/` under it are a module of their own
    // (above), so their tests are a compile step of their own too.
    const cli_fit_tests_module = b.createModule(.{
        .root_source_file = b.path("cli/fit.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .link_libc = true,
    });
    cli_fit_tests_module.addImport("llama", reference.llama.root_module);
    cli_fit_tests_module.addImport("stdlib", llamacpp.stdlibOf(reference.llama.root_module));
    llamacpp.addSdkPaths(b, cli_fit_tests_module, sdk);
    llamacpp.addCudaLibraries(b, cli_fit_tests_module, cuda);
    llamacpp.addVulkanLibraries(b, cli_fit_tests_module, vulkan);
    const cli_fit_tests_run = b.addRunArtifact(b.addTest(.{ .root_module = cli_fit_tests_module, .filters = test_filters }));
    cli_fit_tests_run.has_side_effects = true;
    tests_step.dependOn(&cli_fit_tests_run.step);

    // The CLI's tests on their own. `test` also runs the library's, which take
    // about a minute; this step exists so a change under `cli/` can be
    // iterated on -- and fault-injected -- without paying for that.
    const cli_tests_step = b.step("test-cli", "Run the CLI's unit tests only");
    cli_tests_step.dependOn(&cli_tests_run.step);
    cli_tests_step.dependOn(&cli_fit_tests_run.step);

    // Unit tests for the ported ggml. They compile the whole reference tree,
    // because ported code still calls the parts that have not been ported yet.
    // The ported Vulkan layer's tests link the loader, as an executable does.
    llamacpp.addVulkanLibraries(b, reference.ggml_module, vulkan);
    const ggml_tests = b.addTest(.{
        .root_module = reference.ggml_module,
        .filters = test_filters,
        // LLVM's backend, for the intrinsics the port calls by name; see
        // `addGgml` in build/llamacpp.zig.
        .use_llvm = true,
    });
    const ggml_tests_run = b.addRunArtifact(ggml_tests);
    ggml_tests_run.has_side_effects = true;
    tests_step.dependOn(&ggml_tests_run.step);

    // -------------------------------------------------------------------------
    // Docs

    // Autodoc roots a module at `root.zig`, or failing that at the file whose
    // basename matches the artifact name; with `src/module.zig` it can do
    // neither, and the site roots itself at an arbitrary import instead.
    // ZIGSTYLE requires the barrel to be `module.zig`, so docs build from a
    // sibling `root.zig`. It is the same module — the other sources come along.
    const docs_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
    });
    docs_mod.addOptions("config", options);
    docs_mod.addIncludePath(b.path("src"));

    const docs_lib = b.addLibrary(.{
        .name = cfg.name,
        .root_module = docs_mod,
        .linkage = .static,
    });

    llamacpp.addSdkPaths(b, docs_lib.root_module, try appleSdk(b, cfg.target.result));

    const docs = b.addInstallDirectory(.{
        .source_dir = docs_lib.getEmittedDocs(),
        .install_dir = .prefix,
        .install_subdir = "docs",
    });

    const docs_step = b.step("docs", "Generate documentation");
    docs_step.dependOn(&docs.step);
}
