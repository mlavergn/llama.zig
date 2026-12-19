//! The sync's own build: every reference build, harness and gate step, over
//! the port the root package declares. The root `build.zig` is the port
//! alone and imports nothing from here.
//!
//! **Not a port.** This is build description. It takes the root package as
//! a dependency (`build.zig.zon`, `.path = ".."`), forwarding its options
//! as given, and reads the port that configuration declared (`portOf`).
//! Everything is built through the root package's builder, so paths are the
//! repository's and installs land in the one prefix; the steps are declared
//! here. Every step of the root's is available here under its own name, so
//! a gate names one build. Run it as `testing/scripts/sync-build <step>`,
//! which shares the root's cache and `zig-out`.

const std = @import("std");
const llamazig = @import("llamazig");
const reference = @import("build/reference.zig");
const tools_ref = @import("build/tools_ref.zig");
const gates = @import("build/gates.zig");
const server_http = @import("build/server_http.zig");
const mtmd_image_diff = @import("build/mtmd_image_diff.zig");
const mtmd_audio_diff = @import("build/mtmd_audio_diff.zig");
const mtmd_decode_diff = @import("build/mtmd_decode_diff.zig");
const mtmd_fixtures = @import("build/mtmd_fixtures.zig");

pub fn build(b: *std.Build) !void {
    // The root's options, forwarded as given; an unset one stays unset, so
    // the root's defaults (a `baseline` native target among them) hold.
    const dep = b.dependency("llamazig", .{
        .target = b.option([]const u8, "target", "The CPU architecture, OS, and ABI to build for"),
        .cpu = b.option([]const u8, "cpu", "Target CPU features to add or subtract"),
        .optimize = b.option(std.builtin.OptimizeMode, "optimize", "Prioritize performance, safety, or binary size"),
        .@"test-filter" = b.option([]const u8, "test-filter", "Run unit tests that match filter"),
        .cuda = b.option(bool, "cuda", "Build the CUDA backend (default: on for Linux when nvcc is found)"),
        .@"cuda-toolkit" = b.option([]const u8, "cuda-toolkit", "CUDA toolkit root (default /usr/local/cuda)"),
        .@"cuda-arch" = b.option([]const u8, "cuda-arch", "GPU architecture to compile for, e.g. 121a (default: from nvidia-smi)"),
        .@"cuda-port" = b.option(bool, "cuda-port", "Use the Zig CUDA host layer (default: true; false builds upstream's)"),
        .@"cuda-fa-quants" = b.option([]const u8, "cuda-fa-quants", "FlashAttention K-V type combinations to compile (default: all)"),
        .blas = b.option(bool, "blas", "Build ggml's BLAS backend over Apple's Accelerate (Apple targets only)"),
        .@"blas-port" = b.option(bool, "blas-port", "Use the Zig BLAS backend (default: true; false builds upstream's)"),
        .vulkan = b.option(bool, "vulkan", "Build ggml's Vulkan backend"),
        .glslc = b.option([]const u8, "glslc", "The glslc to compile the Vulkan shaders with"),
        .@"vulkan-include" = b.option([]const []const u8, "vulkan-include", "Directories holding vulkan/ and spirv/"),
        .@"vulkan-lib" = b.option([]const []const u8, "vulkan-lib", "Extra directories to find libvulkan in"),
        .@"vulkan-port" = b.option(bool, "vulkan-port", "Use the Zig Vulkan host layer (default: true; false builds upstream's)"),
        .ui = b.option(bool, "ui", "Build the web UI with npm and embed it in both llama-servers (default false)"),
        .@"ui-gzip" = b.option(bool, "ui-gzip", "gzip-compress the embedded web UI (default true)"),
    });
    const rb = dep.builder;
    const port = llamazig.portOf(rb);
    const opts: llamazig.llamacpp.Options = .{
        .target = port.target,
        .optimize = port.optimize,
        .sdk = port.sdk,
        .libc_file = port.libc_file,
        .cuda = port.cuda,
        .vulkan = port.vulkan,
        .blas = port.blas,
    };
    const ref = try reference.add(rb, opts, port.modules);

    // The gates' inputs: upstream's libllama as one object, for the scripts
    // that link it, and ggml's whole module graph as command-line
    // arguments, for the scripts that compile the port by hand -- options,
    // Metal kernels, CUDA and Vulkan host layers and all
    // (testing/scripts/platform-libs, `ggml_module`). COFF has no
    // relocatable link of several objects into one, and no Windows gate
    // links upstream's libllama: a Windows `reference` is the module graph
    // alone.
    const reference_step = b.step("reference", "Build the gates' inputs: upstream's libllama (llama-ref.o) and ggml's module graph for hand-built harnesses");
    if (port.target.result.ofmt != .coff) reference_step.dependOn(&reference.installObject(rb, ref.llama_ref).step);
    const ggml_args = reference.moduleArgs(rb, port.modules.ggml, "ggml", &.{"stdlib"});
    reference_step.dependOn(&rb.addInstallFile(ggml_args, "harness/ggml-module.args").step);

    // Upstream's CUDA and Vulkan backends with their C exports renamed
    // `ref_*`, for the in-process gates that run them beside the port.
    if (port.cuda) |cu| if (cu.port) {
        const cuda_ref = try reference.addCudaRef(rb, opts);
        b.step("cuda-ref", "Build upstream's CUDA backend with renamed exports").dependOn(&reference.installObject(rb, cuda_ref).step);
    };
    if (port.vulkan != null) {
        const vk_ref = try reference.addVulkanRef(rb, opts);
        b.step("vk-ref", "Build upstream's Vulkan backend with renamed exports").dependOn(&reference.installObject(rb, vk_ref).step);
        // The push-constant layout check: compiling it is the check.
        const vk_push = try reference.addVulkanPushLayout(rb, opts);
        b.step("vk-push-layout", "Check src/ggml/vulkan/push.zig against ggml-vulkan.cpp's structs").dependOn(&vk_push.step);
    }

    gates.addGoldens(rb, b, port);
    gates.addSmoke(rb, b, port);
    gates.addServerCoreTest(rb, b, port, dep);
    gates.addServerTaskDiff(rb, b, port);

    // Upstream's tools, libllama-common, libmtmd and server.
    const mtmd_ref = tools_ref.addMtmdRef(rb, .{ .target = port.target, .optimize = port.optimize, .sdk = port.sdk });
    tools_ref.add(rb, b, .{
        .target = port.target,
        .optimize = port.optimize,
        .sdk = port.sdk,
        .reference = ref,
        .cuda = port.cuda,
        .mtmd_ref = mtmd_ref,
        .ui = port.ui,
        .modules = port.tools.modules,
    });
    server_http.add(rb, b, .{ .target = port.target, .optimize = port.optimize, .sdk = port.sdk, .reference = ref, .mtmd_ref = mtmd_ref, .cuda = port.cuda, .ui = port.ui });

    const mtmd_opts: gates.MtmdOptions = .{
        .target = port.target,
        .optimize = port.optimize,
        .sdk = port.sdk,
        .reference = ref,
        .mtmd = port.mtmd,
        .mtmd_ref = mtmd_ref,
        .cuda = port.cuda,
    };
    mtmd_image_diff.add(rb, b, mtmd_opts);
    mtmd_audio_diff.add(rb, b, mtmd_opts);
    mtmd_decode_diff.add(rb, b, mtmd_opts);
    mtmd_fixtures.add(rb, b, mtmd_opts);

    // The root's own steps, under their names, and its install as this
    // build's default.
    for (rb.top_level_steps.keys(), rb.top_level_steps.values()) |name, tls| {
        if (b.top_level_steps.contains(name)) continue;
        b.step(name, tls.description).dependOn(&tls.step);
    }
    b.getInstallStep().dependOn(rb.getInstallStep());

    llamazig.llamacpp.useLlvmWithGgml(b);
    reference.relativeSourcePaths(b, rb);
}
