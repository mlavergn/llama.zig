//! Upstream's tools, `llama-common`, libmtmd and `llama-server`, compiled
//! unmodified as `llama.cpp.zmake` builds them (its `build.zig`, `addCli`),
//! over `llama-ref.o` and the port's ggml, so the only thing that differs
//! between a tool's port and its reference is the tool's own code -- the
//! library under both is gated already. Also the `spec-diff` harnesses.
//!
//! **Not a port.** This is build description, the sync's
//! (`testing/build.zig`): `b` is the root package's builder, `top` the
//! sync's, where the steps are declared.

const std = @import("std");
const builtin = @import("builtin");
const llamazig = @import("llamazig");
const reference = @import("reference.zig");

const root = "llama.cpp";

/// The pin's build number and commit, as `llama.cpp.zmake`'s `build.zig`
/// has them, so a tool's `--version` reads the same from both sides of a gate.
const build_number = llamazig.upstream.build_number;
const commit = llamazig.upstream.commit;

/// `llama.cpp.zmake`'s `mtmd_sources`; the per-architecture files under
/// `models/` are listed by `addMtmdRef`, as zmake globs them.
const mtmd_sources = [_][]const u8{
    "tools/mtmd/mtmd.cpp",
    "tools/mtmd/mtmd-audio.cpp",
    "tools/mtmd/mtmd-image.cpp",
    "tools/mtmd/mtmd-helper.cpp",
    "tools/mtmd/mtmd-helper-gen.cpp",
    "tools/mtmd/mtmd-model.cpp",
    "tools/mtmd/mtmd-subcontext.cpp",
    "tools/mtmd/mtmd-graph.cpp",
};

/// `llama.cpp.zmake`'s `common_sources`: upstream's `llama-common`.
const common_sources = [_][]const u8{
    "common/arg.cpp",                      "common/chat-auto-parser-generator.cpp",
    "common/chat-auto-parser-helpers.cpp", "common/chat-diff-analyzer.cpp",
    "common/chat-peg-parser.cpp",          "common/chat-tts-norm.cpp",
    "common/chat.cpp",                     "common/common.cpp",
    "common/console.cpp",                  "common/debug.cpp",
    "common/download.cpp",                 "common/fit.cpp",
    "common/file-lock.cpp",                "common/hf-cache.cpp",
    "common/imatrix-loader.cpp",           "common/json-schema-to-grammar.cpp",
    "common/json-schema.cpp",              "common/json.cpp",
    "common/llguidance.cpp",               "common/log.cpp",
    "common/ngram-cache.cpp",              "common/ngram-map.cpp",
    "common/ngram-mod.cpp",                "common/peg-parser.cpp",
    "common/preset.cpp",                   "common/reasoning-budget.cpp",
    "common/sampling.cpp",                 "common/speculative.cpp",
    "common/subproc.cpp",                  "common/trie.cpp",
    "common/unicode.cpp",                  "common/jinja/lexer.cpp",
    "common/jinja/parser.cpp",             "common/jinja/runtime.cpp",
    "common/jinja/value.cpp",              "common/jinja/string.cpp",
    "common/jinja/caps.cpp",
    // common/parsers/sources.cmake's LLAMA_CHAT_PARSERS_SOURCES
                  "common/parsers/parsers.cpp",
    "common/parsers/apertus.cpp",          "common/parsers/cohere2moe.cpp",
    "common/parsers/deepseek.cpp",         "common/parsers/functionary-v3-2.cpp",
    "common/parsers/gemma4.cpp",           "common/parsers/gigachat-v3.cpp",
    "common/parsers/gpt-oss.cpp",          "common/parsers/harmony-xml.cpp",
    "common/parsers/k2-horizon.cpp",       "common/parsers/kimi-k2.cpp",
    "common/parsers/kimi-k3.cpp",          "common/parsers/ling3.cpp",
    "common/parsers/lfm2.cpp",             "common/parsers/llm-jp-harmony.cpp",
    "common/parsers/minicpm5.cpp",         "common/parsers/minimax-m3.cpp",
    "common/parsers/ministral3.cpp",       "common/parsers/muse-glimmer.cpp",
    "common/parsers/muse-spark.cpp",       "common/parsers/qwen3-coder.cpp",
    "common/parsers/translate-gemma.cpp",  "common/parsers/inkling.cpp",
    "common/parsers/olala.cpp",
};

/// `llama.cpp.zmake`'s `server_context_sources`, `server_impl_sources` and
/// the executable's `main.cpp`: upstream's `llama-server`
/// (`tools/server/CMakeLists.txt`). `server-context` also links
/// `vendor::hash` (for `server-common.cpp`'s `hash_sha256`); its objects are
/// already in `mtmd_ref` (`addMtmdRef`), which the server links, so they are
/// not compiled a second time here.
const server_sources = [_][]const u8{
    "tools/server/server-chat.cpp",         "tools/server/server-task.cpp",
    "tools/server/server-queue.cpp",        "tools/server/server-common.cpp",
    "tools/server/server-context.cpp",      "tools/server/server-realtime.cpp",
    "tools/server/server-stream.cpp",       "tools/server/server-tools.cpp",
    "tools/server/server-mcp.cpp",          "tools/server/server-schema.cpp",
    "tools/server/server-decision.cpp",     "tools/server/server-slot-sched.cpp",
    "tools/server/server.cpp",              "tools/server/server-connect.cpp",
    "tools/server/server-http.cpp",         "tools/server/server-models.cpp",
    "tools/server/server-models-sched.cpp", "tools/server/main.cpp",
};

/// `llama.cpp.zmake`'s `httplib_defines`.
const httplib_defines = [_][]const u8{
    "-DCPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576",
    "-DCPPHTTPLIB_LISTEN_BACKLOG=512",
    "-DCPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768",
    "-DCPPHTTPLIB_TCP_NODELAY=1",
};

const cxx_flags = [_][]const u8{ "-std=c++17", "-w" };

/// Upstream's sources of each ported tool (`build/tools.zig`'s table),
/// relative to `llama.cpp/`.
const tool_refs = [_]struct { name: []const u8, ref: []const []const u8 }{
    .{ .name = "gguf-split", .ref = &.{"tools/gguf-split/gguf-split.cpp"} },
    .{ .name = "quantize", .ref = &.{ "tools/quantize/quantize.cpp", "tools/quantize/main.cpp" } },
    .{ .name = "tokenize", .ref = &.{"tools/tokenize/tokenize.cpp"} },
    .{ .name = "fit-params", .ref = &.{ "tools/fit-params/fit-params.cpp", "tools/fit-params/main.cpp" } },
    .{ .name = "export-lora", .ref = &.{"tools/export-lora/export-lora.cpp"} },
    .{ .name = "batched-bench", .ref = &.{ "tools/batched-bench/batched-bench.cpp", "tools/batched-bench/main.cpp" } },
    .{ .name = "cvector-generator", .ref = &.{"tools/cvector-generator/cvector-generator.cpp"} },
    .{ .name = "imatrix", .ref = &.{"tools/imatrix/imatrix.cpp"} },
    .{ .name = "perplexity", .ref = &.{ "tools/perplexity/perplexity.cpp", "tools/perplexity/main.cpp" } },
    .{ .name = "bench", .ref = &.{ "tools/llama-bench/llama-bench.cpp", "tools/llama-bench/main.cpp" } },
    .{ .name = "tts", .ref = &.{"tools/tts/tts.cpp"} },
    .{ .name = "mtmd-cli", .ref = &.{"tools/mtmd/mtmd-cli.cpp"} },
};

fn toolRef(name: []const u8) []const []const u8 {
    for (tool_refs) |t| if (std.mem.eql(u8, t.name, name)) return t.ref;
    std.debug.panic("tools-ref: no upstream sources for {s}", .{name});
}

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sdk: ?[]const u8,
    reference: reference.Ref,
    /// As the port's (`build/llamacpp.zig`'s `Cuda`): upstream's CMake makes
    /// `GGML_USE_CUDA` a public definition of `ggml`, so its tools compile
    /// with it, and `pca.hpp` picks its backend on it.
    cuda: ?llamazig.llamacpp.Cuda = null,
    /// Upstream's libmtmd (`addMtmdRef`), built once and shared with the
    /// libmtmd gates.
    mtmd_ref: *std.Build.Step.Compile,
    /// The web UI both servers embed.
    ui: llamazig.ui_build.Ui,
    /// The port's module tree, for the `spec-diff` harness.
    modules: llamazig.server_task_build.Modules,
};

/// The target triple `--version` prints, as `llama.cpp.zmake` formats it.
fn buildTarget(b: *std.Build, target: std.Build.ResolvedTarget) []const u8 {
    return b.fmt("{s}-{s}", .{ @tagName(target.result.cpu.arch), @tagName(target.result.os.tag) });
}

/// The reference `llama-server`'s `ui.h` and `ui.cpp`: upstream's templates
/// filled with the bundle the port embeds, by
/// `llama.cpp.zmake/zig/ui_embed.zig`, as `llama.cpp.zmake` builds its own
/// server; zmake's no-assets stand-in without `-Dui`.
pub const UiRef = struct { include: std.Build.LazyPath, cpp: std.Build.LazyPath };

pub fn uiRef(b: *std.Build, ui: llamazig.ui_build.Ui) UiRef {
    const stub = "llama.cpp.zmake/zig/ui-stub";
    const dist = ui.dist orelse return .{ .include = b.path(stub), .cpp = b.path(stub ++ "/ui.cpp") };
    const embed = b.addExecutable(.{
        .name = "ui_embed",
        .root_module = b.createModule(.{
            .root_source_file = b.path("llama.cpp.zmake/zig/ui_embed.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
        }),
    });
    const run = b.addRunArtifact(embed);
    run.addDirectoryArg(dist);
    run.addFileArg(b.path(root ++ "/ui/apps/chat/ui.h.in"));
    run.addFileArg(b.path(root ++ "/ui/apps/chat/ui.cpp.in"));
    run.addArg(if (ui.gzip) "1" else "0");
    const h = run.addOutputFileArg("ui.h");
    const cpp = run.addOutputFileArg("ui.cpp");
    return .{ .include = h.dirname(), .cpp = cpp };
}

/// Adds `tools-ref`, `common-ref`, `mtmd-ref`, `server-ref` and `spec-diff`.
///
/// Parameters:
/// - `b`: the root package's builder.
/// - `top`: the sync's builder, where the steps are declared.
/// - `opts`: the port and its references.
pub fn add(b: *std.Build, top: *std.Build, opts: Options) void {
    const win_app_manifest = b.path(llamazig.upstream.win_app_manifest);
    const ui_ref = uiRef(b, opts.ui);
    const ref_step = top.step("tools-ref", "Build upstream's tools over llama-ref.o, the tool gates' references");
    const common_ref = addCommonRef(b, opts);
    // Installed for the in-process gates over upstream's `common/`
    // (`testing/scripts/chat-msg-diff`), which link it beside a harness of their own.
    const common_ref_install = reference.installObject(b, common_ref);
    ref_step.dependOn(&common_ref_install.step);
    // That library alone: on Windows `tools-ref` cannot build (its server and
    // multimodal tools have no Windows build yet), and peg-diff and
    // schema-diff need nothing else from it.
    const common_ref_step = top.step("common-ref", "Build upstream's libllama-common over llama-ref.o alone");
    common_ref_step.dependOn(&common_ref_install.step);
    // Upstream's mtmd, and the two tools over it: the multimodal CLI and TTS.
    const mtmd_ref = opts.mtmd_ref;
    const mtmd_ref_step = top.step("mtmd-ref", "Build upstream's libmtmd over llama-ref.o, the mtmd gates' reference");
    mtmd_ref_step.dependOn(&reference.installObject(b, mtmd_ref).step);
    for (llamazig.tools_build.mtmd_tools) |t| {
        const mod = refModule(b, opts);
        mod.addCSourceFiles(.{ .root = b.path(root), .files = toolRef(t.name), .flags = &cxx_flags });
        mod.addObject(common_ref);
        mod.addObject(mtmd_ref);
        mod.addObject(opts.reference.llama_ref);
        reference.withPortGgml(b, mod, opts.reference);
        llamazig.llamacpp.addSdkPaths(b, mod, opts.sdk);
        llamazig.llamacpp.addLibgcc(b, mod);
        llamazig.llamacpp.addCudaRuntime(b, mod, opts.cuda);
        const exe = b.addExecutable(.{ .name = b.fmt("llama-{s}", .{t.name}), .root_module = mod, .win32_manifest = win_app_manifest });
        const install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "tools-ref/bin" } } });
        ref_step.dependOn(&install.step);
        mtmd_ref_step.dependOn(&install.step);
    }
    // Upstream's `llama-server`, as `llama.cpp.zmake`
    // builds it: `server-context` and `llama-server-impl` over common, mtmd
    // and cpp-httplib, with the web UI embedded under -Dui (zmake's stub,
    // and no assets, without it).
    {
        const mod = refModule(b, opts);
        mod.addIncludePath(b.path(root ++ "/tools/server"));
        mod.addIncludePath(b.path(root ++ "/vendor/cpp-httplib"));
        mod.addIncludePath(ui_ref.include);
        const flags = if (opts.cuda != null) &(cxx_flags ++ .{"-DGGML_USE_CUDA"}) else &cxx_flags;
        mod.addCSourceFiles(.{ .root = b.path(root), .files = &server_sources, .flags = flags });
        mod.addCSourceFile(.{ .file = ui_ref.cpp, .flags = &cxx_flags });
        mod.addObject(common_ref);
        mod.addObject(mtmd_ref);
        mod.addObject(opts.reference.llama_ref);
        reference.withPortGgml(b, mod, opts.reference);
        llamazig.llamacpp.addSdkPaths(b, mod, opts.sdk);
        llamazig.llamacpp.addLibgcc(b, mod);
        llamazig.llamacpp.addCudaRuntime(b, mod, opts.cuda);
        const exe = b.addExecutable(.{ .name = "llama-server", .root_module = mod });
        const install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "tools-ref/bin" } } });
        ref_step.dependOn(&install.step);
        const server_ref_step = top.step("server-ref", "Build upstream's llama-server over llama-ref.o, the server gates' reference");
        server_ref_step.dependOn(&install.step);
        if (opts.ui.install) |s| server_ref_step.dependOn(s);
    }
    // `testing/scripts/spec-diff`'s two sides: `testing/harness/spec_diff.zig` over the port's
    // `tools/common/`, `testing/harness/spec_ref.cpp` over upstream's `common/`.
    {
        const spec_step = top.step("spec-diff", "Build the spec-diff harnesses: the port's common/ sampling and speculative decoding, and upstream's");
        const port = b.createModule(.{
            .root_source_file = b.path("testing/harness/spec_diff.zig"),
            .target = opts.target,
            .optimize = opts.optimize,
            .link_libc = true,
            .link_libcpp = true,
        });
        port.addImport("tools_common", opts.modules.tools_common);
        port.addImport("cli_fit", opts.modules.cli_fit);
        port.addImport("llama", opts.reference.llama);
        port.addImport("ggml", opts.reference.ggml);
        port.addImport("stdlib", llamazig.llamacpp.stdlibOf(opts.reference.llama));
        llamazig.llamacpp.addSdkPaths(b, port, opts.sdk);
        llamazig.llamacpp.addLibgcc(b, port);
        const port_exe = b.addExecutable(.{ .name = "spec_diff", .root_module = port });
        spec_step.dependOn(&b.addInstallArtifact(port_exe, .{ .dest_dir = .{ .override = .{ .custom = "spec-diff" } } }).step);

        const ref = refModule(b, opts);
        ref.addCSourceFiles(.{ .root = b.path("testing/harness"), .files = &.{"spec_ref.cpp"}, .flags = &cxx_flags });
        ref.addObject(common_ref);
        ref.addObject(opts.reference.llama_ref);
        reference.withPortGgml(b, ref, opts.reference);
        llamazig.llamacpp.addSdkPaths(b, ref, opts.sdk);
        llamazig.llamacpp.addLibgcc(b, ref);
        llamazig.llamacpp.addCudaRuntime(b, ref, opts.cuda);
        const ref_exe = b.addExecutable(.{ .name = "spec_ref", .root_module = ref });
        spec_step.dependOn(&b.addInstallArtifact(ref_exe, .{ .dest_dir = .{ .override = .{ .custom = "spec-diff" } } }).step);

        // gives the draft fixtures a vocabulary, so DFlash has a mask token
        const fx = b.createModule(.{ .target = opts.target, .optimize = opts.optimize, .link_libc = true, .link_libcpp = true });
        fx.addCSourceFiles(.{ .root = b.path("testing/harness"), .files = &.{"spec_fixtures.c"}, .flags = &.{"-std=c11"} });
        fx.addIncludePath(b.path(root ++ "/ggml/include"));
        reference.withPortGgml(b, fx, opts.reference);
        llamazig.llamacpp.addSdkPaths(b, fx, opts.sdk);
        llamazig.llamacpp.addLibgcc(b, fx);
        // ggml links the CUDA libraries by name on a CUDA build; this
        // says where they are, as for every other reference here
        llamazig.llamacpp.addCudaRuntime(b, fx, opts.cuda);
        const fx_exe = b.addExecutable(.{ .name = "spec_fixtures", .root_module = fx });
        spec_step.dependOn(&b.addInstallArtifact(fx_exe, .{ .dest_dir = .{ .override = .{ .custom = "spec-diff" } } }).step);
    }
    for (llamazig.tools_build.tools) |t| {
        const mod = refModule(b, opts);
        mod.addCSourceFiles(.{ .root = b.path(root), .files = toolRef(t.name), .flags = if (opts.cuda != null) &(cxx_flags ++ .{"-DGGML_USE_CUDA"}) else &cxx_flags });
        if (opts.cuda != null) mod.addIncludePath(b.path("llama.cpp/ggml/include"));
        mod.addObject(common_ref);
        mod.addObject(opts.reference.llama_ref);
        reference.withPortGgml(b, mod, opts.reference);
        llamazig.llamacpp.addSdkPaths(b, mod, opts.sdk);
        llamazig.llamacpp.addLibgcc(b, mod);
        llamazig.llamacpp.addCudaRuntime(b, mod, opts.cuda);
        const exe = b.addExecutable(.{ .name = b.fmt("llama-{s}", .{t.name}), .root_module = mod, .win32_manifest = win_app_manifest });
        ref_step.dependOn(&b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "tools-ref/bin" } } }).step);
    }
}

fn refModule(b: *std.Build, opts: anytype) *std.Build.Module {
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .link_libcpp = true,
        // Reference code compiles as shipped; see `addLlamaRef`.
        .sanitize_c = .off,
    });
    mod.addIncludePath(b.path(root));
    mod.addIncludePath(b.path(root ++ "/include"));
    // `src` stays out: its `unicode.h` shadows `common/unicode.h`.
    mod.addIncludePath(b.path(root ++ "/common"));
    mod.addIncludePath(b.path(root ++ "/ggml/include"));
    mod.addIncludePath(b.path(root ++ "/ggml/src"));
    mod.addIncludePath(b.path(root ++ "/vendor"));
    mod.addIncludePath(b.path(root ++ "/tools/mtmd"));
    // `LLAMA_SUBPROCESS`, a PUBLIC definition of `llama-common` on every
    // platform but iOS, Android and WASM (CMakeLists.txt:104-110,
    // common/CMakeLists.txt:142), as `llama.cpp.zmake`'s `subprocess_defines`
    // gives it: without it upstream's router mode refuses to start ("subprocess
    // is not enabled on this build") and `common_subproc::create` always fails.
    if (opts.target.result.os.tag != .ios) mod.addCMacro("LLAMA_SUBPROCESS", "");
    return mod;
}

/// Upstream's `llama-common` with its `build-info.cpp` and `cpp-httplib`, as
/// `llama.cpp.zmake` builds them.
fn addCommonRef(b: *std.Build, opts: Options) *std.Build.Step.Compile {
    // Configured from upstream's build-info.cpp.in, as common/CMakeLists.txt
    // does, so a change to the template cannot leave this behind.
    const build_info = b.addConfigHeader(.{
        .style = .{ .cmake = b.path(root ++ "/common/build-info.cpp.in") },
        .include_path = "build-info.cpp",
    }, .{
        .LLAMA_BUILD_NUMBER = build_number,
        .LLAMA_BUILD_COMMIT = commit,
        .BUILD_COMPILER = "Zig " ++ builtin.zig_version_string ++ " clang",
        .BUILD_TARGET = buildTarget(b, opts.target),
    }).getOutputFile();

    const mod = refModule(b, opts);
    mod.addCSourceFile(.{ .file = build_info, .flags = &cxx_flags });
    mod.addCSourceFiles(.{ .root = b.path(root), .files = &common_sources, .flags = &cxx_flags });
    mod.addIncludePath(b.path(root ++ "/vendor/cpp-httplib"));
    mod.addCSourceFiles(.{
        .root = b.path(root),
        .files = &.{"vendor/cpp-httplib/httplib.cpp"},
        .flags = &(cxx_flags ++ httplib_defines),
    });
    if (opts.target.result.os.tag == .windows) mod.linkSystemLibrary("ws2_32", .{});
    return b.addObject(.{ .name = "llama-common-ref", .root_module = mod });
}

/// Upstream's `mtmd` with `vendor::hash`, as `llama.cpp.zmake` builds them
/// (its `addCli`): stb_image and miniaudio are header-only and compiled into
/// `mtmd-helper.cpp`; no `MTMD_VIDEO`, as the port's libmtmd is built without
/// it (zmake's own build defines it by default).
pub fn addMtmdRef(b: *std.Build, opts: anytype) *std.Build.Step.Compile {
    const mod = refModule(b, opts);
    mod.addIncludePath(b.path(root ++ "/vendor/hash"));
    mod.addCSourceFiles(.{ .root = b.path(root), .files = &mtmd_sources, .flags = &cxx_flags });
    var models: std.ArrayList([]const u8) = .empty;
    // From the build root, not the working directory, so a consumer's build finds it.
    var dir = b.root.openDir(b.graph.io, root ++ "/tools/mtmd/models", .{ .iterate = true }) catch @panic("cannot open tools/mtmd/models");
    defer dir.close(b.graph.io);
    var it = dir.iterate();
    while (it.next(b.graph.io) catch null) |e| {
        if (std.mem.endsWith(u8, e.name, ".cpp")) models.append(b.allocator, b.fmt("tools/mtmd/models/{s}", .{e.name})) catch @panic("OOM");
    }
    std.mem.sort([]const u8, models.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.lt);
    mod.addCSourceFiles(.{ .root = b.path(root), .files = models.items, .flags = &cxx_flags });
    // vendor::hash (vendor/hash/CMakeLists.txt): sha1.c is C++ despite its
    // extension, as zmake records.
    mod.addCSourceFiles(.{ .root = b.path(root), .files = &.{"vendor/hash/hash.cpp"}, .flags = &cxx_flags });
    mod.addCSourceFiles(.{ .root = b.path(root), .files = &.{"vendor/hash/sha1/sha1.c"}, .flags = &cxx_flags, .language = .cpp });
    mod.addCSourceFiles(.{ .root = b.path(root), .files = &.{ "vendor/hash/xxhash/xxhash.c", "vendor/hash/sha256/sha256.c" }, .flags = &.{ "-std=c11", "-w" } });
    llamazig.llamacpp.addSdkPaths(b, mod, opts.sdk);
    return b.addObject(.{ .name = "mtmd-ref", .root_module = mod });
}
