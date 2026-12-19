//! Upstream's tools beyond `llama-cli`, ported under `tools/`, with
//! `llama-server` and `llama-server-core`. Upstream's own, the gates'
//! references, are the sync's (`testing/build/tools_ref.zig`).
//!
//! **Not a port.** This is build description.

const std = @import("std");
const llamacpp = @import("llamacpp.zig");
const upstream = @import("upstream.zig");
const server_task = @import("server_task.zig");

/// One upstream tool.
pub const Tool = struct {
    /// Upstream's directory under `tools/`, and the binary's name after
    /// `llama-`.
    name: []const u8,
    /// Our port's root, under `tools/`.
    port: []const u8,
};

/// The tools ported so far, in the order they were ported.
pub const tools = [_]Tool{
    .{ .name = "gguf-split", .port = "tools/gguf_split.zig" },
    .{ .name = "quantize", .port = "tools/quantize.zig" },
    .{ .name = "tokenize", .port = "tools/tokenize.zig" },
    .{ .name = "fit-params", .port = "tools/fit_params.zig" },
    .{ .name = "export-lora", .port = "tools/export_lora.zig" },
    .{ .name = "batched-bench", .port = "tools/batched_bench.zig" },
    .{ .name = "cvector-generator", .port = "tools/cvector_generator.zig" },
    .{ .name = "imatrix", .port = "tools/imatrix.zig" },
    .{ .name = "perplexity", .port = "tools/perplexity.zig" },
    .{ .name = "bench", .port = "tools/llama_bench.zig" },
};

/// The tools over mtmd: ported, and linking the port of libmtmd
/// (`build/mtmd.zig`'s module) as their references link upstream's.
pub const mtmd_tools = [_]Tool{
    .{ .name = "tts", .port = "tools/tts.zig" },
    .{ .name = "mtmd-cli", .port = "tools/mtmd_cli.zig" },
};

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sdk: ?[]const u8,
    config: *std.Build.Step.Options,
    reference: llamacpp.Artifacts,
    /// The CUDA toolkit when ggml has a CUDA backend: upstream's CMake makes
    /// `GGML_USE_CUDA` a public definition of `ggml`, so its tools compile
    /// with it, and `pca.hpp` picks its backend on it. Upstream's tools link
    /// its libraries through `llamacpp.addCudaLibraries`, as every
    /// executable over a CUDA `libggml.a` must.
    cuda: ?llamacpp.Cuda = null,
    /// `jinja`, the CLI's one dependency, for `llama-server`'s
    /// `cli/common_chat/` module: upstream's server parses the chat
    /// template with its Jinja engine at startup, `--no-jinja` or not, for
    /// the capabilities `/props` reports.
    jinja: ?*std.Build.Module = null,
    /// The web UI both servers embed (`build/ui.zig`).
    ui: @import("ui.zig").Ui,
};

/// The modules `add` builds that `build.zig` exports to consumers.
pub const Exports = struct {
    /// `llama-server-core` (`tools/server/core.zig`): the server minus its
    /// HTTP front, over the same module tree as `llama-server`.
    server_core: *std.Build.Module,
    /// The module tree the tools and both servers share, for the gates'
    /// harnesses over it.
    modules: server_task.Modules,
};

/// Adds `tools` (our ports, into `zig-out/bin`), `llama-server` with it, and
/// the tools' and the server host's unit tests.
///
/// Return: the modules `build.zig` exports.
pub fn add(b: *std.Build, opts: Options) Exports {
    // Every upstream executable embeds this manifest on Windows
    // (`cmake/win-app.cmake`): a UTF-8 active code page, which replaced
    // `common_params_parse`'s wide-argv repair, and long paths. Zig ignores
    // it on other targets.
    const win_app_manifest = b.path(upstream.win_app_manifest);

    // The module tree `llama-server` and `llama-server-core` share with the
    // tools: `tools_common`, `cli_fit`, libmtmd's port and the chat modules.
    const server_opts: server_task.Options = .{
        .target = opts.target,
        .optimize = opts.optimize,
        .sdk = opts.sdk,
        .reference = opts.reference,
        .cuda = opts.cuda,
        .jinja = opts.jinja,
    };
    const m = server_task.modules(b, server_opts, opts.optimize);
    const fit_module = m.cli_fit;
    const common_module = m.tools_common;
    const mtmd_module = m.mtmd;
    const chat_module = m.common_chat;

    const tools_step = b.step("tools", "Build the ported upstream tools");
    // The bundle `-Dui` built, for `server-diff`'s `!uiassets`.
    if (opts.ui.install) |s| tools_step.dependOn(s);
    for (tools ++ mtmd_tools, 0..) |t, ti| {
        const mod = b.createModule(.{
            .root_source_file = b.path(t.port),
            .target = opts.target,
            .optimize = opts.optimize,
            .link_libc = true,
        });
        mod.addImport("tools_common", common_module);
        mod.addImport("stdlib", llamacpp.stdlibOf(opts.reference.llama));
        mod.addImport("cli_fit", fit_module);
        mod.addOptions("config", opts.config);
        const backends = b.addOptions();
        backends.addOption(bool, "cuda", opts.cuda != null);
        mod.addOptions("backends", backends);
        // libllama's module, compiled in as the CLI does: referencing it
        // exports `llama.h`, and it links `libggml` itself.
        mod.addImport("llama", opts.reference.llama);
        mod.addImport("ggml", opts.reference.ggml);
        if (ti >= tools.len) {
            mod.addImport("mtmd", mtmd_module);
            mod.addImport("common_chat", chat_module);
        }
        llamacpp.addSdkPaths(b, mod, opts.sdk);
        llamacpp.addLibgcc(b, mod);
        const exe = b.addExecutable(.{ .name = b.fmt("llama-{s}", .{t.name}), .root_module = mod, .win32_manifest = win_app_manifest });
        tools_step.dependOn(&b.addInstallArtifact(exe, .{}).step);
    }
    // Our `llama-server`, over the same modules as
    // the mtmd tools: it takes images and audio once step 8 lands. Not built
    // for Windows: its port there is out of scope.
    if (opts.target.result.os.tag != .windows) {
        const mod = server_task.serverModule(b, server_opts, m, b.path("tools/server/main.zig"), opts.ui.port_module);
        const exe = b.addExecutable(.{ .name = "llama-server", .root_module = mod });
        tools_step.dependOn(&b.addInstallArtifact(exe, .{}).step);
        // The router, the downloader and --connect, which no other step's
        // test root reaches: `tools/server/main.zig`'s test block names them.
        const host_test = b.addTest(.{ .root_module = mod });
        const host_test_step = b.step("test-server-host", "Run the unit tests of the router, the downloader and --connect (tools/server/models*.zig, download.zig, connect.zig)");
        host_test_step.dependOn(&b.addRunArtifact(host_test).step);
    }
    // `tools/common/`'s own tests, which no tool's test root reaches: Zig
    // runs only the root module's tests, so the module is the root here.
    const common_test = b.addTest(.{ .root_module = common_module });
    const common_test_step = b.step("test-tools-common", "Run the unit tests of tools/common/ (num, strings, env, subproc, clock, ...)");
    common_test_step.dependOn(&b.addRunArtifact(common_test).step);
    // `llama-server-core`, for a consumer that drives `ServerContext`
    // in-process: `llama-server`'s module minus its HTTP front. `build.zig`
    // exports it.
    const server_core = server_task.serverModule(b, server_opts, m, b.path("tools/server/core.zig"), opts.ui.port_module);
    llamacpp.addCudaRuntime(b, server_core, opts.cuda);

    return .{ .server_core = server_core, .modules = m };
}
