//! libmtmd's port: the `mtmd` module rooted at
//! `src/mtmd/module.zig`, and its unit tests.
//!
//! **Not a port.** This is build description.

const std = @import("std");
const llamacpp = @import("llamacpp.zig");

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sdk: ?[]const u8,
    reference: llamacpp.Artifacts,
    /// The CUDA toolkit when ggml has a CUDA backend: the gate executables
    /// link its libraries through `llamacpp.addCudaLibraries`.
    cuda: ?llamacpp.Cuda = null,
};

/// The `mtmd` module, for the tools and harnesses that import it.
pub fn module(b: *std.Build, opts: Options) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("src/mtmd/module.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
    });
    mod.addImport("llama", opts.reference.llama);
    mod.addImport("ggml", opts.reference.ggml);
    mod.addImport("stdlib", llamacpp.stdlibOf(opts.reference.llama));
    return mod;
}

/// Adds `test-mtmd`, the module's unit tests.
pub fn add(b: *std.Build, opts: Options) *std.Build.Module {
    const mod = module(b, opts);
    const tests = b.addTest(.{ .root_module = mod });
    llamacpp.addSdkPaths(b, mod, opts.sdk);
    const step = b.step("test-mtmd", "Run libmtmd's unit tests");
    step.dependOn(&b.addRunArtifact(tests).step);
    return mod;
}
