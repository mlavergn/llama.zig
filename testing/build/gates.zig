//! The gates' builds over the port that the other files here do not own:
//! the goldens, `smoke`, `llama-server-core`'s consumer tests, the
//! `server-task-diff` harness and the libmtmd gates' options.
//!
//! **Not a port.** This is build description, the sync's
//! (`testing/build.zig`): `b` is the root package's builder, `top` the
//! sync's, where the steps are declared.

const std = @import("std");
const llamazig = @import("llamazig");
const reference = @import("reference.zig");

/// What each libmtmd gate's build file receives.
pub const MtmdOptions = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sdk: ?[]const u8,
    reference: reference.Ref,
    /// The port, rooted at `src/mtmd/module.zig`.
    mtmd: *std.Build.Module,
    /// Upstream's libmtmd, compiled unmodified over `llama-ref.o`.
    mtmd_ref: *std.Build.Step.Compile,
    /// As the port's.
    cuda: ?llamazig.llamacpp.Cuda,
};

/// Adds the goldens to the port's `test-port`, `test-llama` and `test-mtmd`,
/// under the same names here.
///
/// Parameters:
/// - `b`: the root package's builder.
/// - `top`: the sync's builder.
/// - `port`: the port.
pub fn addGoldens(b: *std.Build, top: *std.Build, port: llamazig.Port) void {
    // ggml's goldens (testing/golden/): the bits the C reference computes
    // for kernels no other gate reaches, and the ported headers' layout,
    // held against the port's C-free configuration imported as `ggml`.
    const golden_mod = b.createModule(.{
        .root_source_file = b.path("testing/golden/module.zig"),
        .target = port.target,
        .optimize = port.optimize,
    });
    golden_mod.addImport("ggml", port.ported_tests);
    goldenStep(b, top, "test-port", "Run ggml's unit tests and goldens", golden_mod, port, true);

    // `llama.h`'s and `mtmd.h`'s C layout (from
    // testing/scripts/gen-header-golden) against `src/llama/api/types.zig`
    // and `src/mtmd/mtmd.zig`.
    const llama_golden = b.createModule(.{
        .root_source_file = b.path("testing/golden/llama_header_layout_golden.zig"),
        .target = port.target,
        .optimize = port.optimize,
    });
    llama_golden.addImport("llama", port.modules.llama);
    goldenStep(b, top, "test-llama", "Test the ported libllama, and llama.h's layout", llama_golden, port, false);

    const mtmd_golden = b.createModule(.{
        .root_source_file = b.path("testing/golden/mtmd_header_layout_golden.zig"),
        .target = port.target,
        .optimize = port.optimize,
    });
    mtmd_golden.addImport("mtmd", port.mtmd);
    goldenStep(b, top, "test-mtmd", "Run libmtmd's unit tests, and mtmd.h's layout", mtmd_golden, port, false);
}

/// Declares `name` on `top`: the port's step of that name, then `golden`'s
/// tests.
fn goldenStep(b: *std.Build, top: *std.Build, name: []const u8, desc: []const u8, golden: *std.Build.Module, port: llamazig.Port, use_llvm: bool) void {
    const tests = b.addTest(.{ .root_module = golden, .filters = port.test_filters, .use_llvm = if (use_llvm) true else null });
    const run = b.addRunArtifact(tests);
    run.has_side_effects = true;
    const step = top.step(name, desc);
    step.dependOn(&b.top_level_steps.get(name).?.step);
    step.dependOn(&run.step);
}

/// Adds `smoke`: load a model through libllama and generate. Compiling and
/// linking says nothing about whether inference works, and the GPU path in
/// particular can only be proven by running it.
pub fn addSmoke(b: *std.Build, top: *std.Build, port: llamazig.Port) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("testing/harness/smoke.zig"),
        .target = port.target,
        .optimize = port.optimize,
        .link_libc = true,
    });
    mod.addImport("llama", port.modules.llama);
    llamazig.llamacpp.addSdkPaths(b, mod, port.sdk);
    llamazig.llamacpp.addCudaLibraries(b, mod, port.cuda);
    llamazig.llamacpp.addVulkanLibraries(b, mod, port.vulkan);
    const run = b.addRunArtifact(b.addExecutable(.{ .name = "smoke", .root_module = mod }));
    run.has_side_effects = true;
    run.addPassthruArgs();
    top.step("smoke", "Run inference against the port").dependOn(&run.step);
}

/// Adds `test-server-core`: `llama-server-core`'s entry points a consumer
/// calls, compiled, and a completion on a tiny model, run in-process
/// (testing/harness/server_core_test.zig). It imports the root package's
/// exported modules by name, as a consumer does, so a renamed or dropped
/// export fails here. For a target the host cannot run
/// (-Dtarget=x86_64-windows-gnu) it is compiled only.
///
/// Parameters:
/// - `b`: the root package's builder.
/// - `top`: the sync's builder.
/// - `port`: the port.
/// - `dep`: the root package, whose modules are looked up by name.
pub fn addServerCoreTest(b: *std.Build, top: *std.Build, port: llamazig.Port, dep: *std.Build.Dependency) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("testing/harness/server_core_test.zig"),
        .target = port.target,
        .optimize = port.optimize,
        .link_libc = true,
    });
    for ([_][2][]const u8{ .{ "llama_server", "llama-server-core" }, .{ "llama", "llama" }, .{ "ggml", "ggml" } }) |imp| {
        mod.addImport(imp[0], dep.module(imp[1]));
    }
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    run.skip_foreign_checks = true;
    top.step("test-server-core", "Run llama-server-core's tests (testing/harness/server_core_test.zig): its API compiled, a completion run in-process; compile only for a foreign -Dtarget").dependOn(&run.step);
}

/// Adds `server-task-diff-bins`: the port's half of `server-task-diff`,
/// `testing/harness/server_task_diff.zig` over the data layer, into
/// `zig-out/server-task-diff`. The reference half is linked by
/// `testing/scripts/server-task-diff` against what `tools-ref` installs.
pub fn addServerTaskDiff(b: *std.Build, top: *std.Build, port: llamazig.Port) void {
    const opts: llamazig.server_task_build.Options = .{
        .target = port.target,
        .optimize = port.optimize,
        .sdk = port.sdk,
        .reference = port.modules,
        .cuda = port.cuda,
        .jinja = port.jinja,
    };
    // The data layer's own code is built ReleaseSafe whatever the
    // libraries under it are, as the HTTP layer's harness is.
    const safe: std.builtin.OptimizeMode = if (port.optimize == .debug) .debug else .safe;
    const m = llamazig.server_task_build.modules(b, opts, safe);
    const data = llamazig.server_task_build.dataModule(b, opts, m, safe);
    const mod = b.createModule(.{ .root_source_file = b.path("testing/harness/server_task_diff.zig"), .target = port.target, .optimize = safe, .link_libc = true, .link_libcpp = true });
    mod.addImport("server_data", data);
    mod.addImport("tools_common", m.tools_common);
    mod.addImport("llama", port.modules.llama);
    mod.addImport("ggml", port.modules.ggml);
    mod.addImport("stdlib", llamazig.llamacpp.stdlibOf(port.modules.llama));
    mod.addImport("json", m.json);
    mod.addImport("common_chat", m.common_chat);
    mod.addImport("mtmd", m.mtmd);
    llamazig.llamacpp.addSdkPaths(b, mod, port.sdk);
    llamazig.llamacpp.addLibgcc(b, mod);
    llamazig.llamacpp.addCudaRuntime(b, mod, port.cuda);
    const exe = b.addExecutable(.{ .name = "server_task_port", .root_module = mod });
    top.step("server-task-diff-bins", "Build the port's server-task-diff harness into zig-out/server-task-diff")
        .dependOn(&b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "server-task-diff" } } }).step);
}
