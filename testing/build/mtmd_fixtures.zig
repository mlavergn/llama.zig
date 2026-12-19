//! Build file for `mtmd_fixtures`, wired into `testing/build.zig`.
//!
//! Adds `mmproj-fixtures`: `testing/harness/mmproj_fixtures.cpp`, which writes a small
//! random mmproj for every projector type and the text models they load
//! against, and validates each through upstream's libmtmd. It links
//! `mtmd-ref.o`, `llama-ref.o` and the port's ggml, the same libraries as the
//! reference tools.
//!
//! **Not a port.** This is build description.

const std = @import("std");
const llamazig = @import("llamazig");
const reference = @import("reference.zig");
const gates = @import("gates.zig");

/// Adds this workstream's steps.
pub fn add(b: *std.Build, top: *std.Build, opts: gates.MtmdOptions) void {
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .link_libcpp = true,
        // reference code and its headers compile as shipped
        .sanitize_c = .off,
    });
    const root = "llama.cpp";
    mod.addIncludePath(b.path(root ++ "/include"));
    mod.addIncludePath(b.path(root ++ "/ggml/include"));
    mod.addIncludePath(b.path(root ++ "/tools/mtmd"));
    mod.addCSourceFiles(.{ .files = &.{"testing/harness/mmproj_fixtures.cpp"}, .flags = &.{ "-std=c++17", "-w" } });
    mod.addObject(opts.mtmd_ref);
    mod.addObject(opts.reference.llama_ref);
    reference.withPortGgml(b, mod, opts.reference);
    llamazig.llamacpp.addSdkPaths(b, mod, opts.sdk);
    llamazig.llamacpp.addCudaRuntime(b, mod, opts.cuda);
    const exe = b.addExecutable(.{ .name = "mmproj-fixtures", .root_module = mod });
    const step = top.step("mmproj-fixtures", "Build the mmproj fixture generator and validator (testing/harness/mmproj_fixtures.cpp)");
    step.dependOn(&b.addInstallArtifact(exe, .{}).step);
}
