const std = @import("std");
const builtin = @import("builtin");

const zon = @import("build.zig.zon");

// The port's build code, public for the sync's own build
// (`testing/build.zig`), which takes this package as a dependency and builds
// the gates over the port it declares.
pub const llamacpp = @import("build/llamacpp.zig");
pub const tools_build = @import("build/tools.zig");
pub const mtmd_build = @import("build/mtmd.zig");
pub const server_task_build = @import("build/server_task.zig");
pub const ui_build = @import("build/ui.zig");
pub const upstream = @import("build/upstream.zig");

/// What one configuration of the port is, for the sync's build: the options
/// it resolved and the modules it declared. `build` records one per
/// builder; `portOf` reads it back.
pub const Port = struct {
    /// The target the port is compiled for (`portTarget`'s).
    target: std.Build.ResolvedTarget,
    /// The target `-Dtarget` asked for, which zigjinja is built at.
    requested_target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sdk: ?[]const u8,
    libc_file: ?std.Build.LazyPath,
    cuda: ?llamacpp.Cuda,
    vulkan: ?llamacpp.Vulkan,
    blas: ?llamacpp.Blas,
    /// The `config` options every module of the port takes.
    config: *std.Build.Step.Options,
    /// `-Dtest-filter`, as `addTest` takes it.
    test_filters: []const []const u8,
    /// ggml and libllama.
    modules: llamacpp.Artifacts,
    /// libmtmd.
    mtmd: *std.Build.Module,
    /// zigjinja.
    jinja: *std.Build.Module,
    /// The web UI.
    ui: ui_build.Ui,
    /// `llama-server-core` and the module tree the tools and servers share.
    tools: tools_build.Exports,
    /// The C-free ggml configuration `test-port` runs, for its goldens.
    ported_tests: *std.Build.Module,
};

var ports: std.AutoHashMapUnmanaged(*std.Build, Port) = .empty;

/// The port a builder of this package declared: the sync's build passes its
/// dependency's builder.
///
/// Parameters:
/// - `b`: this package's builder, after its `build` ran.
///
/// Return: the record, owned by the build graph.
pub fn portOf(b: *std.Build) Port {
    return ports.get(b) orelse @panic("portOf: this builder declared no port");
}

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
    // Probed through the build root's own handle: as a dependency the root is
    // relative to the consumer's build, which `accessAbsolute` asserts against.
    const have_tools = if (b.root.access(b.graph.io, ".tools/vulkan/bin/glslc", .{})) true else |_| false;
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
        const rel = b.fmt("{s}/feature-tests/{s}", .{ upstream.vulkan_shaders, probe[1] });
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
    // The package's version, which `llama-cli --version` reports.
    options.addOption([]const u8, "version", zon.version);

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
    // ggml and libllama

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
    const port = try llamacpp.add(b, .{
        .target = cfg.target,
        .optimize = cfg.optimize,
        .sdk = sdk,
        .libc_file = libc_file,
        .cuda = cuda,
        .vulkan = vulkan,
        .blas = blas,
    });

    // ggml's unit tests, rooted at src/ggml/module.zig with the C-free
    // configuration (no Metal, CUDA, Vulkan or BLAS).
    const ported_tests_module = llamacpp.portedTestModule(b, .{
        .target = cfg.target,
        .optimize = cfg.optimize,
        .sdk = sdk,
    });
    const ported_tests = b.addTest(.{
        .root_module = ported_tests_module,
        .use_llvm = true,
        .filters = test_filters,
    });
    const ported_tests_run = b.addRunArtifact(ported_tests);
    ported_tests_run.has_side_effects = true;

    const ported_step = b.step("test-port", "Run ggml's unit tests");
    ported_step.dependOn(&ported_tests_run.step);

    // The ported libllama's unit tests, rooted at src/llama/module.zig.
    const llama_tests = b.addTest(.{
        .root_module = port.llama,
        .filters = test_filters,
    });
    const llama_tests_run = b.addRunArtifact(llama_tests);
    llama_tests_run.has_side_effects = true;
    const llama_tests_step = b.step("test-llama", "Test the ported libllama");
    llama_tests_step.dependOn(&llama_tests_run.step);

    // -------------------------------------------------------------------------
    // CLI
    //
    // Our own Zig binary over libllama's module, not upstream's `llama-cli`
    // relinked.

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
    cli_module.addImport("llama", port.llama);
    cli_module.addImport("ggml", port.ggml);
    cli_module.addImport("stdlib", llamacpp.stdlibOf(port.llama));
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
    cli_fit_module.addImport("llama", port.llama);
    cli_fit_module.addImport("ggml", port.ggml);
    cli_fit_module.addImport("stdlib", llamacpp.stdlibOf(port.llama));
    const cli_json_module = b.createModule(.{ .root_source_file = b.path("cli/json_module.zig"), .target = cfg.target, .optimize = cfg.optimize, .link_libc = true });
    cli_json_module.addImport("cli_fit", cli_fit_module);
    cli_json_module.addImport("stdlib", llamacpp.stdlibOf(port.llama));
    const cli_peg_module = b.createModule(.{ .root_source_file = b.path("cli/peg/module.zig"), .target = cfg.target, .optimize = cfg.optimize, .link_libc = true });
    cli_peg_module.addImport("json", cli_json_module);
    cli_peg_module.addImport("llama", port.llama);
    cli_peg_module.addImport("ggml", port.ggml);
    cli_peg_module.addImport("stdlib", llamacpp.stdlibOf(port.llama));
    const cli_chat_module = b.createModule(.{ .root_source_file = b.path("cli/common_chat/module.zig"), .target = cfg.target, .optimize = cfg.optimize, .link_libc = true });
    cli_chat_module.addImport("json", cli_json_module);
    cli_chat_module.addImport("peg", cli_peg_module);
    cli_chat_module.addImport("llama", port.llama);
    cli_chat_module.addImport("ggml", port.ggml);
    cli_chat_module.addImport("stdlib", llamacpp.stdlibOf(port.llama));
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
        .win32_manifest = b.path(upstream.win_app_manifest),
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
    // Upstream's other tools, ported: `zig build tools`.

    // The web UI both llama-servers embed under -Dui (build/ui.zig).
    const ui = try ui_build.add(b);

    const exports = tools_build.add(b, .{
        .target = cfg.target,
        .optimize = cfg.optimize,
        .sdk = sdk,
        .config = options,
        .reference = port,
        .cuda = cuda,
        .jinja = jinja_module,
        .ui = ui,
    });

    // The server's data layer and its tests (build/server_task.zig).
    server_task_build.add(b, .{ .target = cfg.target, .optimize = cfg.optimize, .sdk = sdk, .reference = port, .cuda = cuda, .jinja = jinja_module });

    // -------------------------------------------------------------------------
    // Exported modules
    //
    // For a package that takes llama.zig as a dependency and runs inference
    // in-process (zigllm): libllama's module, ggml compiled into it, whose
    // `llama.api` is `llama.h` as Zig -- the same module `llama-server-core`
    // compiles against, so one `*llama_context`; and `llama-server-core`,
    // the server minus its HTTP front (`tools/server/core.zig`).
    b.modules.put(b.graph.arena, "llama", port.llama) catch @panic("OOM");
    // ggml's module, the one libllama compiles in, for a consumer that calls
    // ggml directly (writing a GGUF, building a graph).
    b.modules.put(b.graph.arena, "ggml", port.ggml) catch @panic("OOM");
    b.modules.put(b.graph.arena, "llama-server-core", exports.server_core) catch @panic("OOM");

    const mtmd_module = mtmd_build.add(b, .{
        .target = cfg.target,
        .optimize = cfg.optimize,
        .sdk = sdk,
        .reference = port,
        .cuda = cuda,
    });

    // One slice of `xcframework/`'s `llama.framework`, the drop-in for
    // upstream's `build-xcframework.sh`: `llamazig.a`, libmtmd, libllama and
    // ggml (with the BLAS backend upstream's Apple build turns on) compiled
    // together, rooted at `xcframework/framework.zig` so all three `lib.zig`s
    // export. It is the port's only archive: a Zig consumer compiles the
    // modules from source instead.
    const framework_module = b.createModule(.{
        .root_source_file = b.path("xcframework/framework.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .link_libc = true,
    });
    framework_module.addImport("mtmd", mtmd_module);
    framework_module.addImport("llama", port.llama);
    framework_module.addImport("ggml", port.ggml);
    const framework_lib = b.addLibrary(.{ .name = "llamazig", .root_module = framework_module, .linkage = .static });
    framework_lib.setLibCFile(libc_file);
    const xcframework_step = b.step("xcframework", "Build one slice of xcframework/'s llama.framework (lib/llamazig.a) for -Dtarget; needs -Dblas");
    if (blas == null) xcframework_step.dependOn(&b.addFail("xcframework: upstream's Apple framework has the BLAS backend; pass -Dblas").step);
    xcframework_step.dependOn(&b.addInstallArtifact(framework_lib, .{ .dest_sub_path = "llamazig.a" }).step);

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
    cli_tests_module.addImport("llama", port.llama);
    cli_tests_module.addImport("ggml", port.ggml);
    cli_tests_module.addImport("stdlib", llamacpp.stdlibOf(port.llama));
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
    cli_fit_tests_module.addImport("llama", port.llama);
    cli_fit_tests_module.addImport("ggml", port.ggml);
    cli_fit_tests_module.addImport("stdlib", llamacpp.stdlibOf(port.llama));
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

    // ggml's unit tests, in the configuration the options build. The Vulkan
    // layer's tests link the loader, as an executable does.
    llamacpp.addVulkanLibraries(b, port.ggml, vulkan);
    const ggml_tests = b.addTest(.{
        .root_module = port.ggml,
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

    ports.put(b.allocator, b, .{
        .target = cfg.target,
        .requested_target = requested_target,
        .optimize = cfg.optimize,
        .sdk = sdk,
        .libc_file = libc_file,
        .cuda = cuda,
        .vulkan = vulkan,
        .blas = blas,
        .config = options,
        .test_filters = test_filters,
        .modules = port,
        .mtmd = mtmd_module,
        .jinja = jinja_module,
        .ui = ui,
        .tools = exports,
        .ported_tests = ported_tests_module,
    }) catch @panic("OOM");

    llamacpp.useLlvmWithGgml(b);
}
